"""
farm.py's parts that don't need SSH: reading farm.ini (roles, flags, groups), what a worker is
started with, the settings a new league gets, this PC's trainer, and what goes in the deploy bundle
(the game's files plus farm_league; never farm.ini, a league folder, runs or a .venv).

Run: python tests/test_farm.py   (or pytest)
"""
import io
import os
import sys
import tarfile
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from farm_league import farm  # noqa: E402

FARM_INI = r"""
[league]
server = 192.168.86.10:8765
init = brains/founder.onnx
sizes = 2,3
team_size = 6
local_trainer = desktop
local_device = cuda
local_arch = mlp

[DEFAULT]
user = keith
os = linux

[mini01]
host = 192.168.86.101
role = main
arch = cnn
group = bedroom

[mini02]
host = 192.168.86.102
role = main
train_args = --no-founder --progress 1.0
threads = 3

[tower]
host = 192.168.86.120
role = exploiter
device = cuda
gpus = 0,1

[mini03]
host = 192.168.86.103
os = windows
role = referee
"""


def make_game(founder=True):
    top = tempfile.mkdtemp()
    here = os.path.join(top, "python_toy_league")
    for d in ("toy", "tests", "runs/run1", ".venv/lib", "league/snapshots", "brains", "_dev", "league_old_1"):
        os.makedirs(os.path.join(here, d))
    files = {"farm.ini": FARM_INI, "train.py": "", "toy/__init__.py": "", "toy/game.py": "",
             "tests/test_game.py": "", "runs/run1/log.csv": "update\n", ".venv/lib/x.py": "",
             "league/token.txt": "secret", "league/state.json": "{}", "brains/founder.onnx": "x",
             "_dev/NOTES.md": "", "server.log": "", "STOP": "", "league_old_1/state.json": "{}"}
    for name, text in files.items():
        with open(os.path.join(here, name), "w") as f:
            f.write(text)
    farm.P = farm.Project(os.path.join(here, "farm.py"), "Toy", new_league_keys=("sizes", "team_size"),
                          founder=founder, host_flags={"arch": "--arch"}, local_flags={"local_arch": "--arch"},
                          collect_files=("log.csv", "scorecard.csv"))
    return here


def test_project():
    here = make_game()
    assert farm.P.here == here and farm.P.name == "python_toy_league"
    assert farm.P.config == os.path.join(here, "farm.ini")


def test_hosts_and_workers():
    make_game()
    hosts = farm.load_hosts(None)
    assert [h.name for h in hosts] == ["mini01", "mini02", "tower", "mini03"]
    assert [h.name for h in farm.load_hosts(None, "bedroom")] == ["mini01"]
    assert [h.name for h in farm.load_hosts("MINI02,tower")] == ["mini02", "tower"]
    m1, m2, tower, m3 = hosts
    assert m1.flags == ["--arch cnn"] and m2.flags == [] and m3.win
    w1 = farm.worker_args(m1, "http://s", "tok")
    assert w1 == "train.py --name mini01 --league http://s --token tok --role main --device cpu --arch cnn", w1
    w2 = farm.worker_args(m2, "http://s", "tok", fresh=True)
    assert w2.endswith("--device cpu --no-founder --progress 1.0 --fresh --threads 3"), w2
    assert farm.worker_args(m3, "http://s", "tok").startswith("league_referee.py --server http://s --token tok")
    gpu = farm.linux_workers(tower, "http://s", "tok")
    assert [w[0] for w in gpu] == ["tower-gpu0", "tower-gpu1"] and "ROCR_VISIBLE_DEVICES=1" in gpu[1][1]
    assert "--role exploiter --device cuda" in gpu[0][3]


def test_league_settings():
    here = make_game()
    server, token = farm.league_settings(require_token=False)
    assert server == "http://192.168.86.10:8765"
    assert farm.read_token(farm.league_dir()) == "secret"
    new = farm.new_league_settings()
    assert new == ["--init", os.path.join(here, "brains", "founder.onnx"), "--sizes", "2,3", "--team-size", "6"], new
    lt = farm.local_trainer_settings()
    assert lt == {"name": "desktop", "device": "cuda", "args": ["--arch", "mlp"]}, lt
    make_game(founder=False)
    assert "--init" not in farm.new_league_settings(), "init is ignored when the game has no founder"


def test_bundle():
    here = make_game()
    path = farm.make_bundle()
    try:
        with tarfile.open(path) as tar:
            names = set(tar.getnames())
    finally:
        os.remove(path)
    for want in ("train.py", "toy/game.py", "tests/test_game.py", "brains/founder.onnx",
                 "farm_league/farm.py", "farm_league/server.py", "farm_league/__init__.py"):
        assert want in names, want
    for never in ("farm.ini", "league/token.txt", "league/state.json", "runs/run1/log.csv", ".venv/lib/x.py",
                  "_dev/NOTES.md", "server.log", "STOP", "league_old_1/state.json"):
        assert never not in names, never
    assert not any(n.endswith(".pyc") or "__pycache__" in n for n in names)
    # a game folder with its own farm_league copy (a machine deploying onward) sends that one only
    os.makedirs(os.path.join(here, "farm_league"))
    with open(os.path.join(here, "farm_league", "__init__.py"), "w") as f:
        f.write("# local copy\n")
    path = farm.make_bundle()
    try:
        with tarfile.open(path) as tar:
            names = set(tar.getnames())
            assert tar.extractfile("farm_league/__init__.py").read() == b"# local copy\n"
    finally:
        os.remove(path)
    assert "farm_league/server.py" not in names


def test_remote_commands():
    make_game()
    host = farm.load_hosts("mini03")[0]
    argv = farm.remote_argv(host, "echo linux", "Write-Output win")
    assert argv[:4] == ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand"]
    linux = farm.load_hosts("mini01")[0]
    assert farm.remote_argv(linux, "echo linux", "Write-Output win") == ["echo linux"]


def test_print_table():
    out = io.StringIO()
    old, sys.stdout = sys.stdout, out
    try:
        farm.print_table(["agent", "Elo"], [["mini01", "1012"], ["desktop-long", "987"]])
    finally:
        sys.stdout = old
    lines = out.getvalue().splitlines()
    assert lines[0] == "agent          Elo" and lines[2] == "desktop-long   987", lines


ISLAND_INI = r"""
[league]
server = 192.168.86.10:8765
topology = ring
local_trainer = desktop

[DEFAULT]
user = keith
os = linux

[mini01]
host = 192.168.86.101
role = island
threads = 3

[mini02]
host = 192.168.86.102
role = referee

[mini03]
host = 192.168.86.103
os = windows
role = island
device = cuda
"""


def make_islands(ini=ISLAND_INI):
    here = os.path.join(tempfile.mkdtemp(), "python_toy_forest")
    os.makedirs(here)
    for name, text in {"farm.ini": ini, "evolve.py": "", "island_server.py": ""}.items():
        with open(os.path.join(here, name), "w") as f:
            f.write(text)
    farm.P = farm.Project(os.path.join(here, "farm.py"), "Forest", kind="islands", new_league_keys=("topology",))
    return here


def test_islands_project():
    make_islands()
    assert farm.P.islands and farm.P.server_script == "island_server.py" and farm.P.worker_script == "evolve.py"
    m1, m2, m3 = farm.load_hosts(None)
    assert farm.worker_args(m1, "http://s", "tok", fresh=True) == \
        "evolve.py --name mini01 --server http://s --token tok --fresh --threads 3"
    assert farm.worker_args(m3, "http://s", "tok") == "evolve.py --name mini03 --server http://s --token tok --device cuda"
    # the gradient: this PC first, then the island machines in farm.ini order (not the referee)
    assert farm.island_order() == ["desktop", "mini01", "mini03"]
    assert farm.new_league_settings() == ["--topology", "ring", "--islands", "desktop,mini01,mini03"]
    assert farm.worker_pattern_linux() == "[e]volve.py --name|[l]eague_referee.py"
    assert farm.worker_pattern_win() == r"evolve\.py --name|league_referee\.py"
    assert farm.local_trainer_pattern("desktop") == r"evolve\.py --name desktop "
    make_islands(ISLAND_INI.replace("local_trainer = desktop", "islands = mini03, mini01"))
    assert farm.island_order() == ["mini03", "mini01"]
    try:
        farm.Project(".", "X", kind="arena")
        assert False, "an unknown kind should be refused"
    except ValueError:
        pass
    make_game()   # a league project keeps its old names
    assert farm.worker_pattern_linux() == "[t]rain.py --name|[l]eague_referee.py"
    assert "--islands" not in " ".join(farm.new_league_settings())


TESTS = [test_project, test_hosts_and_workers, test_league_settings, test_bundle, test_remote_commands,
         test_print_table, test_islands_project]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok   " + t.__name__)
    print("all passed")

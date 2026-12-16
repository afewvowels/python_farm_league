r"""
farm.py - run commands on every mini PC at once, over SSH. Shared by the farm league games.

A game repo's farm.py is a few lines: describe the project, then hand over.

    from farm_league.farm import Project, main
    main(Project(__file__, "Soccer", new_league_keys=("sizes", "stall", "idle"), founder=True))

An evolution run spread over islands (islands.py) is the same, with kind="islands": the machines
with role = island each run evolve.py as one island, and island_server.py replaces league_server.py.

    main(Project(__file__, "Forest", kind="islands", new_league_keys=("topology",)))

For an island run the `league` commands below work the same (new, start, update, stop, status).
The island order (the climate gradient) is farm.ini's order of island machines, with this PC's
local_trainer first, unless [league] islands = a,b,c says otherwise.

Machines are listed in farm.ini beside it (copy farm.example.ini to start). No passwords are stored
anywhere: `farm.py keys` sets up SSH keys once, and after that every command logs in with your key.

Commands:
    python farm.py keys               # one time: install your SSH key on each machine
    python farm.py check              # who is reachable, OS, Python version, cores
    python farm.py deploy             # copy this folder (and farm_league) to every machine
    python farm.py setup              # make or repair each machine's .venv (run_setup.sh / .bat)
    python farm.py trainbench         # measure real training speed (2 min each)
    python farm.py collect-logs       # copy every machine's runs/*/log.csv here
                                      #   (then: python tb_export.py for TensorBoard)
    python farm.py league new         # brand-new league: archive the old one, deploy,
                                      #   start the server, this PC's trainer, everyone
    python farm.py league start       # resume: server (if needed), this PC, everyone
    python farm.py league start --only a,b --fresh
                                      # restart some trainers from the beginning (their old runs
                                      #   are moved aside; stop them first with league stop --force)
    python farm.py league update      # after a code change (same game version): stop
                                      #   cleanly, deploy, restart server + everyone
    python farm.py league status      # leaderboard + what every machine is doing
    python farm.py league stop        # finish the current update/match, then exit
    python farm.py league stop --force
    python farm.py run "command"      # run any command on every machine
    python farm.py run --serial "sudo apt install -y python3-venv"

Add --only name1,name2 to any command to target just some machines, or
--group name for every machine with that group in farm.ini (group = bedroom).
Uses the ssh and scp programs built into Windows 10/11 and Linux. Standard library only.

farm.ini machine options: host, user, os (linux / windows), role (main / exploiter / referee / island),
device (cpu / cuda), gpus (Linux: 0,1 = one trainer per card), threads, group, train_args (extra
train.py options), plus any the project maps to train.py flags (host_flags, e.g. arch = cnn).
[league]: server, dir, token, local_trainer, local_device, local_args, the project's
new_league_keys, and init (a founder brain) when the project supports one.
"""

import argparse
import base64
import configparser
import glob
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))   # this farm_league package (bundled on deploy)
SKIP = {".venv", "venv", "results", "logs", "runs", "replays", "_dev", "__pycache__", ".git", "farm.ini",
        "league_cache", "STOP", "tb", "_bundle.tar.gz"}
ROLES = ("main", "exploiter", "referee", "island")
KINDS = ("league", "islands")
SSH_OPTS = ["-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=30",
            "-o", "StrictHostKeyChecking=accept-new"]


class Project:
    """What farm.py needs to know about a game repo.

    here             the game's farm.py (__file__) or its folder; the folder's name is also the folder
                     on every remote machine (~/python_soccer_league)
    title            for window titles, e.g. Soccer
    new_league_keys  [league] keys in farm.ini passed to league_server.py (as --key-name) when a NEW
                     league is created, e.g. ("sizes", "stall", "idle")
    founder          the league supports [league] init = a brain fresh trainers start from
    founder_hint     shown by `league new` when no init is set
    host_flags       machine keys in farm.ini that become train.py options: {"arch": "--arch"}
    local_flags      the same for this PC's trainer, from [league]: {"local_arch": "--arch"}
    collect_files    files collect-logs fetches from each runs/<run>/ folder
    commands         extra farm.py commands: {"bench": fn(hosts, args)}
    skip             more file or folder names to leave out of the deploy bundle
    kind             "league" (trainers, referees, Elo: server.py) or "islands" (an evolution run where
                     every machine is an island: islands.py)
    server_script    the game's server script (default league_server.py, or island_server.py)
    worker_script    what each machine runs (default train.py, or evolve.py for islands)
    """

    def __init__(self, here, title, new_league_keys=(), founder=False, founder_hint="", host_flags=None,
                 local_flags=None, collect_files=("log.csv",), commands=None, skip=(), kind="league",
                 server_script=None, worker_script=None):
        if kind not in KINDS:
            raise ValueError("kind must be one of %s" % ", ".join(KINDS))
        self.kind = kind
        self.islands = kind == "islands"
        self.server_script = server_script or ("island_server.py" if self.islands else "league_server.py")
        self.worker_script = worker_script or ("evolve.py" if self.islands else "train.py")
        here = os.path.abspath(here)
        self.here = here if os.path.isdir(here) else os.path.dirname(here)
        self.name = os.path.basename(self.here)
        self.config = os.path.join(self.here, "farm.ini")
        self.title = title
        self.new_league_keys = tuple(new_league_keys)
        self.founder = founder
        self.founder_hint = founder_hint
        self.host_flags = dict(host_flags or {})
        self.local_flags = dict(local_flags or {})
        self.collect_files = tuple(collect_files)
        self.commands = dict(commands or {})
        self.skip = SKIP | set(skip)


P = None   # the Project being run (set by main)
print_lock = threading.Lock()


def say(name, text):
    with print_lock:
        print("[%s] %s" % (name, text), flush=True)


# ----------------------------------------------------------------- hosts ---
class Host:
    def __init__(self, name, sec):
        self.name = name
        self.addr = sec.get("host")
        self.user = sec.get("user")
        self.os = sec.get("os", "linux").strip().lower()
        self.role = sec.get("role", "").strip().lower()
        # trainers on GPUs: device = cuda (also AMD/ROCm); gpus = 0,1 runs one
        # trainer per card (numbers as rocminfo / nvidia-smi count them), each
        # named <machine>-gpu<N> in the league; threads = CPU threads each
        self.device = sec.get("device", "cpu").strip().lower()
        self.gpus = [g.strip() for g in sec.get("gpus", "").split(",") if g.strip()]
        self.threads = sec.get("threads", "").strip()
        self.groups = [g.strip().lower() for g in sec.get("group", "").split(",") if g.strip()]
        # extra train.py options for this machine's trainer, e.g. a from-scratch one:
        # train_args = --no-founder --progress 1.0
        self.train_args = sec.get("train_args", "").strip()
        # options the project maps from farm.ini keys (arch = cnn -> --arch cnn)
        self.flags = ["%s %s" % (flag, shlex.quote(sec[key].strip()))
                      for key, flag in P.host_flags.items() if sec.get(key, "").strip()]
        if self.gpus and self.os == "windows":
            sys.exit("farm.ini: [%s] gpus = ... is only supported on Linux machines" % name)
        if self.role and self.role not in ROLES + ("none",):
            sys.exit("farm.ini: [%s] role must be main, exploiter, referee, island or none" % name)
        if not self.addr or not self.user:
            sys.exit("farm.ini: [%s] needs both host and user" % name)
        if self.os not in ("linux", "windows"):
            sys.exit("farm.ini: [%s] os must be linux or windows" % name)

    @property
    def target(self):
        return "%s@%s" % (self.user, self.addr)

    @property
    def win(self):
        return self.os == "windows"


def load_hosts(only, group=None):
    if not os.path.exists(P.config):
        sys.exit("No farm.ini yet. Copy farm.example.ini to farm.ini and fill it in.")
    cp = configparser.ConfigParser()
    cp.read(P.config)
    hosts = [Host(n, cp[n]) for n in cp.sections() if n.lower() != "league"]
    if only:
        want = {w.strip().lower() for w in only.split(",") if w.strip()}
        names = {h.name.lower() for h in hosts}
        hosts = [h for h in hosts if h.name.lower() in want]
        missing = want - names
        if missing:
            sys.exit("Not in farm.ini: %s" % ", ".join(sorted(missing)))
    if group:
        g = group.strip().lower()
        hosts = [h for h in hosts if g in h.groups]
        if not hosts:
            sys.exit("No machine in farm.ini has group = %s" % group)
    if not hosts:
        sys.exit("No machines selected.")
    return hosts


# ------------------------------------------------------------------- ssh ---
def remote_argv(host, linux_cmd, win_ps):
    """Windows gets PowerShell via -EncodedCommand, which avoids all quoting
    trouble and works whether the remote default shell is cmd or PowerShell."""
    if host.win:
        script = "$ProgressPreference = 'SilentlyContinue'\n" + win_ps
        enc = base64.b64encode(script.encode("utf-16-le")).decode()
        return ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc]
    return [linux_cmd]


def ssh(host, linux_cmd, win_ps, batch=True, tty=False, log=None, filt=None):
    """Run a command. Streams output to `log` and prints lines `filt` accepts."""
    opts = list(SSH_OPTS)
    if batch:
        opts += ["-o", "BatchMode=yes"]  # fail instead of asking for a password
    if tty:
        opts += ["-t"]
    argv = ["ssh"] + opts + [host.target] + remote_argv(host, linux_cmd, win_ps)
    if not batch or tty:  # interactive: let the user type into ssh directly
        return subprocess.call(argv), ""
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL)
    out = []
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        out.append(line)
        if log:
            log.write(line + "\n")
            log.flush()
        if filt and filt(line):
            say(host.name, line)
    proc.wait()
    return proc.returncode, "\n".join(out)


def scp_to(host, local, remote_name):
    argv = ["scp", "-q"] + SSH_OPTS + ["-o", "BatchMode=yes", local,
                                       "%s:%s" % (host.target, remote_name)]
    return subprocess.call(argv)


def parallel(hosts, fn):
    with ThreadPoolExecutor(max_workers=len(hosts)) as ex:
        return list(ex.map(fn, hosts))


# -------------------------------------------------------------- commands ---
def cmd_keys(hosts, _args):
    """Install your public key on each machine. Asks each password once."""
    ssh_dir = os.path.join(os.path.expanduser("~"), ".ssh")
    pub = None
    for kind in ("id_ed25519", "id_ecdsa", "id_rsa"):
        p = os.path.join(ssh_dir, kind + ".pub")
        if os.path.exists(p):
            pub = p
            break
    if pub is None:
        print("No SSH key on this computer yet, so let's make one.")
        print("Press Enter to accept the defaults (an empty passphrase is fine at home).\n")
        subprocess.call(["ssh-keygen", "-t", "ed25519"])
        pub = os.path.join(ssh_dir, "id_ed25519.pub")
        if not os.path.exists(pub):
            sys.exit("Key wasn't created, so stopping here.")
    with open(pub) as f:
        key = f.read().strip()
    if "'" in key or "\n" in key:
        sys.exit("Unexpected characters in %s" % pub)
    print("Using key %s\n" % pub)
    linux = ("mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && "
             "(grep -qxF '{k}' ~/.ssh/authorized_keys || echo '{k}' >> ~/.ssh/authorized_keys) && "
             "chmod 600 ~/.ssh/authorized_keys && echo KEY-OK").format(k=key)
    # Windows: administrators use a shared key file with strict permissions.
    win = r"""
$k = '%s'
$isAdmin = [bool]((whoami /groups) -match 'S-1-5-32-544')
if ($isAdmin) {
    $f = "$env:ProgramData\ssh\administrators_authorized_keys"
} else {
    New-Item -ItemType Directory -Force "$HOME\.ssh" | Out-Null
    $f = "$HOME\.ssh\authorized_keys"
}
if (-not (Test-Path $f)) { New-Item -ItemType File -Force $f | Out-Null }
if (-not ((Get-Content $f -ErrorAction SilentlyContinue) -contains $k)) {
    Add-Content -Path $f -Value $k -Encoding ascii
}
if ($isAdmin) { icacls $f /inheritance:r /grant '*S-1-5-32-544:F' /grant '*S-1-5-18:F' | Out-Null }
Write-Output 'KEY-OK'
""" % key
    for h in hosts:  # one at a time, so you can type each password
        rc, _ = ssh(h, linux, win, batch=True)
        if rc == 0:
            say(h.name, "key already works")
            continue
        say(h.name, "enter the password for %s when asked" % h.target)
        rc, _ = ssh(h, linux, win, batch=False)
        say(h.name, "key installed" if rc == 0 else "FAILED (exit %d)" % rc)
    print("\nDone. Try: python farm.py check")


def cmd_check(hosts, _args):
    linux = ("echo HOST=$(hostname); echo CORES=$(nproc); "
             "echo PY=$(python3 --version 2>&1); "
             "python3 -c 'import venv, ensurepip' 2>/dev/null && echo VENV=ok || echo VENV=missing")
    win = r"""
Write-Output "HOST=$(hostname)"
Write-Output "CORES=$([Environment]::ProcessorCount)"
$py = 'none'
foreach ($c in 'py', 'python') {
    if (Get-Command $c -ErrorAction SilentlyContinue) {
        $v = & $c --version 2>&1
        if ($v -match 'Python') { $py = "$v"; break }
    }
}
Write-Output "PY=$py"
Write-Output "VENV=ok"
"""

    def one(h):
        t = time.time()
        rc, out = ssh(h, linux, win)
        info = {}
        for l in out.splitlines():
            k, _, v = l.strip().partition("=")
            if k in ("HOST", "CORES", "PY", "VENV"):
                info[k] = v
        return h, rc, info, time.time() - t

    print("%-14s %-8s %-18s %6s  %-16s %s" % ("name", "os", "hostname", "cores", "python", "notes"))
    for h, rc, info, dt in parallel(hosts, one):
        if rc != 0:
            print("%-14s %-8s UNREACHABLE (ssh exit %d). Run `farm.py keys` or check the address."
                  % (h.name, h.os, rc))
            continue
        notes = []
        if info.get("VENV") == "missing":
            notes.append("needs python3-venv (see README)")
        if "none" in info.get("PY", "none"):
            notes.append("Python not installed")
        print("%-14s %-8s %-18s %6s  %-16s %s" % (
            h.name, h.os, info.get("HOST", "?")[:18], info.get("CORES", "?"),
            info.get("PY", "?").replace("Python ", "")[:16], "; ".join(notes)))


def is_league_dir(path):
    return (os.path.exists(os.path.join(path, "token.txt"))
            or os.path.exists(os.path.join(path, "state.json")))


def bundle_files(top, prefix=""):
    """(path, name in the bundle) for every file of `top` that goes to the machines: not the skipped
    names, and no league server folder wherever it lives (it holds the token and every snapshot)."""
    out = []
    for root, dirs, files in os.walk(top):
        dirs[:] = sorted(d for d in dirs if d not in P.skip and not d.startswith("league_old")
                         and not is_league_dir(os.path.join(root, d)))
        for fn in sorted(files):
            if fn in P.skip or fn.endswith((".tar.gz", ".zip", ".log", ".pyc")):
                continue
            full = os.path.join(root, fn)
            out.append((full, prefix + os.path.relpath(full, top).replace(os.sep, "/")))
    return out


def make_bundle():
    """The game's folder, plus this farm_league package (unless the game folder has its own copy),
    so every machine runs the same library as this PC."""
    files = bundle_files(P.here)
    if not os.path.isdir(os.path.join(P.here, "farm_league")):
        files += bundle_files(PACKAGE_DIR, "farm_league/")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for full, name in files:
            tar.add(full, arcname=name)
    path = os.path.join(P.here, "_bundle.tar.gz")
    with open(path, "wb") as f:
        f.write(buf.getvalue())
    return path


def cmd_deploy(hosts, _args):
    bundle = make_bundle()
    remote_tar = "%s_bundle.tar.gz" % P.name
    linux = ("mkdir -p ~/{p} && tar -xzf ~/{t} -C ~/{p} && rm ~/{t} && echo DEPLOYED"
             .format(p=P.name, t=remote_tar))
    win = r"""
$d = "$HOME\%s"
New-Item -ItemType Directory -Force $d | Out-Null
tar -xzf "$HOME\%s" -C $d
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Remove-Item "$HOME\%s"
Write-Output DEPLOYED
""" % (P.name, remote_tar, remote_tar)

    def one(h):
        if scp_to(h, bundle, remote_tar) != 0:
            say(h.name, "copy FAILED")
            return
        rc, _ = ssh(h, linux, win)
        say(h.name, "deployed to ~/%s" % P.name if rc == 0 else "unpack FAILED (exit %d)" % rc)

    try:
        parallel(hosts, one)
    finally:
        os.remove(bundle)


def cmd_setup(hosts, _args):
    """Make (or repair) the .venv on every machine: numpy, numba and CPU-only torch."""
    os.makedirs(os.path.join(P.here, "logs"), exist_ok=True)
    linux = "cd ~/%s && bash run_setup.sh" % P.name
    win = 'Set-Location "$HOME\\%s"; cmd /c run_setup.bat; exit $LASTEXITCODE' % P.name
    print("Setting up %d machines. The first time downloads packages (torch is big), so allow 10-20 minutes."
          % len(hosts))
    print("Full output goes to logs/<name>_setup.log\n")

    def one(h):
        with open(os.path.join(P.here, "logs", h.name + "_setup.log"), "w", encoding="utf-8") as log:
            rc, out = ssh(h, linux, win, log=log,
                          filt=lambda l: l.startswith(("SETUP-OK", "Traceback", "ERROR", "Python's venv")))
        ok = [l for l in out.splitlines() if l.startswith("SETUP-OK")]
        say(h.name, ok[-1][9:] if ok and rc == 0 else "FAILED (exit %d), see logs/%s_setup.log" % (rc, h.name))

    parallel(hosts, one)


def cpu_name(r):
    m = r.get("machine", {})
    return str(m.get("processor") or m.get("cpu") or "?")


def cmd_trainbench(hosts, args):
    """Run `<worker_script> --bench` everywhere (uses the .venv made by setup)."""
    extra = " ".join(args.extra) or "--bench 120"
    if "--bench" not in extra:
        extra += " --bench 120"
    os.makedirs(os.path.join(P.here, "logs"), exist_ok=True)
    out_dir = os.path.join(P.here, "results", "train")
    os.makedirs(out_dir, exist_ok=True)
    print("Measuring training speed on %d machines (about 3 minutes)...\n" % len(hosts))
    rows = []

    def one(h):
        # each machine on its own device; a GPU machine benches one card, as one of its trainers would
        opts = "--device %s%s%s %s" % (h.device, " --threads %s" % h.threads if h.threads else "",
                                        "".join(" " + f for f in h.flags), extra)
        env = ""
        if h.gpus and h.device != "cpu":
            g = h.gpus[0]
            env = ("env $([ -e /dev/kfd ] && echo ROCR_VISIBLE_DEVICES=%s || echo CUDA_VISIBLE_DEVICES=%s) "
                   % (g, g))
        linux = "cd ~/%s && %s.venv/bin/python %s %s" % (P.name, env, P.worker_script, opts)
        win = ('Set-Location "$HOME\\%s"; .venv\\Scripts\\python.exe %s %s; '
               'exit $LASTEXITCODE' % (P.name, P.worker_script, opts))
        with open(os.path.join(P.here, "logs", h.name + "_train.log"), "w", encoding="utf-8") as log:
            rc, out = ssh(h, linux, win, log=log,
                          filt=lambda l: l.startswith(("Training speed", "Traceback", "Error")))
        for line in out.splitlines():
            if line.startswith("TRAIN-BENCH "):
                r = json.loads(line[len("TRAIN-BENCH "):])
                label = "_".join([h.name] + ([str(r["arch"])] if r.get("arch") else []) + [r.get("device", "cpu")])
                with open(os.path.join(out_dir, label + ".json"), "w") as f:
                    json.dump(r, f, indent=2)
                rows.append((r["train_sps"], label, cpu_name(r)))
                return
        say(h.name, "FAILED (exit %d), see logs/%s_train.log" % (rc, h.name))

    parallel(hosts, one)
    for fn in glob.glob(os.path.join(out_dir, "*.json")):  # include earlier/local runs
        name = os.path.splitext(os.path.basename(fn))[0]
        if name not in {r[1] for r in rows}:
            with open(fn) as f:
                r = json.load(f)
            rows.append((r["train_sps"], name, cpu_name(r)))
    if rows:
        rows.sort(reverse=True)
        top = rows[0][0]
        print("\n%-3s %-34s %-36s %10s %7s" % ("#", "machine_device", "cpu",
                                                "train sps", "vs #1"))
        for i, (s, name, cpu) in enumerate(rows, 1):
            print("%-3d %-34s %-36s %10s %6.0f%%" % (i, name[:34], cpu[:36], "%.1fk" % (s / 1e3),
                                                     100 * s / top))
        best = {}
        for sps, label, _ in rows:  # one entry per machine: its fastest setup
            m = label.split("_")[0]
            best[m] = max(best.get(m, 0), sps)
        print("\nWhole farm (fastest setup per machine): %.1fk agent-steps/s of real training"
              % (sum(best.values()) / 1e3))


# ---------------------------------------------------------------- league ---
def worker_pattern_linux():
    """pgrep -f pattern for this project's workers ("[t]rain.py --name|[l]eague_referee.py"): the
    bracket keeps the search from finding its own shell."""
    w = P.worker_script
    return "[%s]%s --name|[l]eague_referee.py" % (w[0], w[1:])


def worker_pattern_win():
    return r"%s --name|league_referee\.py" % re.escape(P.worker_script)


def server_pattern():
    return re.escape(P.server_script)


def league_settings(require_token=True):
    cp = configparser.ConfigParser()
    cp.read(P.config)
    if not cp.has_section("league") or not cp["league"].get("server"):
        sys.exit("Add the league server to farm.ini, for example:\n\n"
                 "[league]\nserver = http://192.168.86.10:8765\n\n"
                 "(the desktop's IP; run %s there first)" % P.server_script)
    server = cp["league"]["server"].strip().rstrip("/")
    if "DESKTOP-IP" in server:
        sys.exit("Put your desktop's IP address in farm.ini under [league] (server = ...).")
    if "://" not in server:
        server = "http://" + server
    token = cp["league"].get("token", "").strip()
    if not token and require_token:
        token = read_token(league_dir(cp))
    return server, token


def league_dir(cp=None):
    if cp is None:
        cp = configparser.ConfigParser()
        cp.read(P.config)
    sub = cp["league"].get("dir", "league") if cp.has_section("league") else "league"
    return os.path.join(P.here, sub)


def read_token(folder, wait=0):
    tp = os.path.join(folder, "token.txt")
    t0 = time.time()
    while not os.path.exists(tp):
        if time.time() - t0 > wait:
            sys.exit("No %s yet: start %s on this computer first." % (tp, P.server_script))
        time.sleep(1)
    with open(tp) as f:
        return f.read().strip()


def new_league_settings():
    """league_server.py options for a NEW league, from [league]: init (the founder brain, when the
    project has one) and the project's new_league_keys. An existing league keeps its own."""
    cp = configparser.ConfigParser()
    cp.read(P.config)
    if not cp.has_section("league"):
        return []
    sec, out = cp["league"], []
    init = sec.get("init", "").strip() if P.founder else ""
    if init:
        path = init if os.path.isabs(init) else os.path.normpath(os.path.join(P.here, init))
        if not os.path.exists(path):
            sys.exit("farm.ini: [league] init = %s, but there's no such file" % init)
        out += ["--init", path]
    for key in P.new_league_keys:
        if sec.get(key, "").strip():
            out += ["--" + key.replace("_", "-"), sec[key].strip()]
    if P.islands:
        out += ["--islands", ",".join(island_order(cp))]
    return out


def island_order(cp=None):
    """The islands of a new island run, in gradient order: [league] islands = a,b,c, or else this PC's
    local_trainer followed by farm.ini's machines with role = island, in file order."""
    if cp is None:
        cp = configparser.ConfigParser()
        cp.read(P.config)
    sec = cp["league"] if cp.has_section("league") else {}
    listed = [n.strip() for n in sec.get("islands", "").split(",") if n.strip()]
    if listed:
        return listed
    out = [sec["local_trainer"].strip()] if sec.get("local_trainer", "").strip() else []
    return out + [n for n in cp.sections() if n.lower() != "league"
                  and cp[n].get("role", "").strip().lower() == "island"]


def local_trainer_settings():
    """Optional trainer on this PC (the one running farm.py), from [league]:
    local_trainer = name, local_device = cuda, and local_args = extra train.py options. Without
    local_args it gets [DEFAULT]'s train_args, like the machines that don't set their own."""
    cp = configparser.ConfigParser()
    cp.read(P.config)
    if not cp.has_section("league"):
        return None
    sec = cp["league"]
    name = sec.get("local_trainer", "").strip()
    if not name:
        return None
    extra = sec.get("local_args", sec.get("train_args", "")).strip()   # [league] sees [DEFAULT]'s keys too
    args = shlex.split(extra)
    for key, flag in P.local_flags.items():
        if sec.get(key, "").strip():
            args += [flag, sec[key].strip()]
    return {"name": name, "device": sec.get("local_device", "cuda").strip(), "args": args}


# ----------------------------------------------- processes on this computer ---
def local_find(pattern):
    """PIDs of python processes on this PC whose command line matches."""
    if sys.platform == "win32":
        ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
              "Where-Object { $_.CommandLine -match '%s' } | "
              "ForEach-Object { $_.ProcessId }" % pattern)
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True).stdout
    else:
        out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout
    return [int(p) for p in out.split() if p.strip().isdigit() and int(p) != os.getpid()]


def local_kill(pattern):
    pids = local_find(pattern)
    for pid in pids:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            subprocess.run(["kill", str(pid)], capture_output=True)
    return len(pids)


def local_launch(args, title):
    """Start a python script here in its own window (Windows; the window stays
    open when it ends, so close it yourself) or in the background with output in
    logs/<title>.log (Linux/Mac)."""
    cmd = [sys.executable, "-u"] + args
    if sys.platform == "win32":
        # cmd /k keeps the window open after the program ends, so an error stays readable
        subprocess.Popen(["cmd", "/c", "start", title, "/D", P.here, "cmd", "/k"] + cmd, cwd=P.here)
    else:
        os.makedirs(os.path.join(P.here, "logs"), exist_ok=True)
        log = open(os.path.join(P.here, "logs", title.replace(" ", "_") + ".log"), "a")
        subprocess.Popen(cmd, cwd=P.here, stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)


def server_up(server):
    import urllib.request
    try:
        with urllib.request.urlopen(server + "/status", timeout=3):
            return True
    except Exception:
        return False


def ensure_server(server):
    if server_up(server):
        print("League server: already running at %s" % server)
        return
    if local_find(server_pattern()):
        print("League server: running here but not answering at %s yet..." % server)
    else:
        rel = os.path.relpath(league_dir(), P.here)
        extra = [] if is_league_dir(league_dir()) else new_league_settings()
        if "--init" in extra:
            print("League server: a new league, with %s as its founder" % os.path.basename(extra[extra.index("--init") + 1]))
        local_launch([P.server_script, "--dir", rel] + extra, "%s %s server" % (P.title, "island" if P.islands else "league"))
        print("League server: starting (in its own window)...", flush=True)
    for _ in range(120):  # a new league converts its founder first (loading torch takes a moment)
        if server_up(server):
            print("League server: up  (leaderboard: %s/)" % server)
            return
        time.sleep(1)
    sys.exit("The league server didn't answer at %s within a minute. Check its window "
             "(and that farm.ini's [league] server is this PC's address)." % server)


def local_trainer_pattern(name):
    return r"%s --name %s " % (re.escape(P.worker_script), re.escape(name))


def start_local_trainer(server, token, fresh):
    lt = local_trainer_settings()
    if lt is None:
        return
    if local_find(local_trainer_pattern(lt["name"])):
        print("This PC's trainer (%s): already running" % lt["name"])
        return
    if P.islands:
        args = [P.worker_script, "--name", lt["name"], "--server", server, "--token", token] + lt["args"]
    else:
        args = [P.worker_script, "--name", lt["name"], "--league", server, "--token", token,
                "--role", "main", "--device", lt["device"]] + lt["args"]
    if fresh:
        args.append("--fresh")
    local_launch(args, "%s trainer %s" % (P.title, lt["name"]))
    print("This PC's %s (%s): started%s (in its own window)%s" %
          ("island" if P.islands else "trainer", lt["name"], "" if P.islands else " on " + lt["device"],
           ", with " + " ".join(lt["args"]) if lt["args"] else ""))


def worker_args(h, server, token, name=None, fresh=False):
    if h.role == "referee":
        return "league_referee.py --server %s --token %s --name %s" % (server, token, h.name)
    extra = "".join(" " + f for f in h.flags) + (" " + h.train_args if h.train_args else "")
    if fresh:
        extra += " --fresh"  # the old run is moved aside to runs/<name>_old_<date>
    if h.threads:
        extra += " --threads %s" % h.threads
    if h.role == "island":
        return ("%s --name %s --server %s --token %s%s%s"
                % (P.worker_script, name or h.name, server, token,
                   "" if h.device == "cpu" else " --device %s" % h.device, extra))
    return ("%s --name %s --league %s --token %s --role %s --device %s%s"
            % (P.worker_script, name or h.name, server, token, h.role, h.device, extra))


def linux_workers(h, server, token, fresh=False):
    """[(name, env prefix, log file, args)] for one Linux machine. With
    gpus = 0,1 each trainer sees only its own card (this also hides any
    other card, like an unsupported one, from that trainer)."""
    if h.gpus and h.role in ("main", "exploiter"):
        out = []
        for g in h.gpus:
            name = "%s-gpu%s" % (h.name, g)
            # AMD (ROCm) and NVIDIA each get only their own setting: ROCm
            # PyTorch obeys both, one after the other, so setting both would
            # hide every card but number 0. /dev/kfd exists on ROCm machines.
            env = ("env $([ -e /dev/kfd ] && echo ROCR_VISIBLE_DEVICES=%s "
                   "|| echo CUDA_VISIBLE_DEVICES=%s) " % (g, g))
            out.append((name, env, "league-%s.log" % name,
                        worker_args(h, server, token, name, fresh)))
        return out
    return [(h.name, "", "league.log", worker_args(h, server, token, fresh=fresh))]


def league_start(hosts, server, token, fresh=False):
    def one(h):
        args = worker_args(h, server, token, fresh=fresh)
        # This shell's own command line contains "train.py --name" (the worker script), so leave
        # its PID ($$) out of the search, or it would find itself. Each worker
        # is checked by its own name, so a machine can run one per GPU.
        parts = ["cd ~/%s && rm -f STOP" % P.name]
        for name, env, logf, wargs in linux_workers(h, server, token, fresh):
            w = P.worker_script
            pat = ("[l]eague_referee.py" if h.role == "referee"
                   else "[%s]%s --name %s " % (w[0], w[1:], name))
            parts.append(
                "if pgrep -f '{pat}' | grep -vqx \"$$\"; then echo ALREADY; "
                "else echo \"===== started $(date) =====\" >> {log}; "
                "{env}nohup .venv/bin/python -u {a} >> {log} 2>&1 < /dev/null & "
                "echo STARTED; fi".format(pat=pat, env=env, a=wargs, log=logf))
        linux = "; ".join(parts)
        # Processes started through WMI live outside the SSH session, so they
        # keep running after we disconnect (plain Start-Process would not).
        win = r"""
$dir = "$HOME\%s"
Remove-Item "$dir\STOP" -ErrorAction SilentlyContinue
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match '%s' }
if ($running) { Write-Output ALREADY; exit 0 }
Add-Content "$dir\league.log" "===== started $(Get-Date) ====="
$cmd = 'cmd /c .venv\Scripts\python.exe -u %s >> league.log 2>&1'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd; CurrentDirectory = $dir}
if ($r.ReturnValue -ne 0) { Write-Output "FAILED $($r.ReturnValue)"; exit 1 }
Write-Output STARTED
""" % (P.name, worker_pattern_win(), args)
        rc, out = ssh(h, linux, win)
        words = [w.strip() for w in out.strip().splitlines() if w.strip()]
        if words and all(w in ("STARTED", "ALREADY") for w in words):
            what = "started" if "STARTED" in words else "already running"
            if len(words) > 1:
                what = "%d trainers (%s)" % (len(words), ", ".join(w.lower() for w in words))
            say(h.name, "%s as %s%s" % (what, h.role, " on GPU" if h.device != "cpu" else ""))
        else:
            say(h.name, "FAILED: %s" % (out.strip()[-300:] or "no answer"))

    parallel(hosts, one)


def league_stop(hosts, force):
    linux = "touch ~/%s/STOP && echo STOP-SENT" % P.name
    win = r'New-Item -Force -ItemType File "$HOME\%s\STOP" | Out-Null; Write-Output STOP-SENT' % P.name
    if force:
        linux = "pkill -f '%s'; %s" % (worker_pattern_linux(), linux)
        win = (r"""Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match '%s' } |
    ForEach-Object { Invoke-CimMethod -InputObject $_ -MethodName Terminate | Out-Null }
""" % worker_pattern_win()) + win

    def one(h):
        rc, out = ssh(h, linux, win)
        say(h.name, ("stopped" if force else "will stop after its current update/match")
            if "STOP-SENT" in out else "FAILED: %s" % out.strip()[-200:])

    parallel(hosts, one)


def islands_status(st, server):
    cols = st.get("columns", [])
    print("%s islands at %s: %d of them, %d emigrant packets sent\n" %
          (st.get("title", ""), server, len(st["islands"]), st.get("packets_sent", 0)))
    heads = ["#", "island", "gen"] + [c["heading"] for c in cols] + ["sent", "taken", "ckpt", "seen"]
    rows = []
    for r in st["islands"]:
        p = r.get("progress") or {}
        gen = p.get("gen", r["generation"]) if r.get("fresh") else r["generation"]
        rows.append([str(r["position"]), r["island"][:22], "-" if gen is None else "%d" % gen]
                    + list(r.get("cells", ["-"] * len(cols)))
                    + [str(r["sent"]), str(r["taken"]), "-" if r["checkpoint"] is None else str(r["checkpoint"]),
                       "never" if r["seen_ago"] is None else "%ss" % r["seen_ago"]])
    print_table(heads, rows, left=2)
    if st.get("island_note"):
        print("(%s)" % st["island_note"])


def league_status(hosts, server):
    import urllib.request
    try:
        with urllib.request.urlopen(server + "/status", timeout=10) as r:
            st = json.loads(r.read())
    except Exception as e:
        st = None
        print("Can't reach the %s server at %s (%s)" % ("island" if P.islands else "league", server, e))
    if st is not None and st.get("kind") == "islands":
        islands_status(st, server)
    elif st is not None:
        print("League at %s: %d snapshots, %d matches refereed\n" %
              (server, st["snapshots"], st["matches"]))
        cols = st.get("columns", [])
        heads = ["agent", "role", "Elo", "snaps", "trained", "speed"] + [c["heading"] for c in cols] + ["seen"]
        rows = []
        for ag in sorted(st["agents"], key=lambda x: -(x["rating"] or 0)):
            p = ag.get("progress") or {}
            rows.append([ag["agent"][:22], ag["role"], "-" if ag["rating"] is None else "%.0f" % ag["rating"],
                         str(ag["snapshots"]), "%.1fM" % (p.get("steps", ag["steps"]) / 1e6),
                         "%.1fk/s" % (p["sps"] / 1e3) if ag.get("fresh") and "sps" in p else "-"]
                        + list(ag.get("cells", ["-"] * len(cols))) + ["%ss" % ag["seen_ago"]])
        print_table(heads, rows, left=2)
        if st.get("trainer_note"):
            print("(%s)" % st["trainer_note"])
    print()
    rows = host_states(hosts)
    print("%-22s %-10s %-9s %s" % ("machine", "role", "state", "last log line"))
    for h in hosts:
        state, last = rows[h.name]
        print("%-22s %-10s %-9s %s" % (h.name[:22], h.role or "-", state, last[:70]))


def print_table(heads, rows, left=1):
    """Plain columns: the first `left` left-aligned, the rest right-aligned."""
    widths = [max(len(str(r[i])) for r in [heads] + rows) for i in range(len(heads))]
    for r in [heads] + rows:
        print("  ".join(("%-*s" if i < left else "%*s") % (w, v) for i, (w, v) in enumerate(zip(widths, r))))


def host_states(hosts):
    """{machine: (running / stopped / unreachable, last log line)}"""
    linux = ("cd ~/{p} 2>/dev/null; if pgrep -f '{pat}' >/dev/null; then echo STATE=running; "
             "else echo STATE=stopped; fi; "
             "echo LAST=$(ls -t league*.log 2>/dev/null | head -n 1 | xargs -r tail -n 1)"
             ).format(p=P.name, pat=worker_pattern_linux())
    win = r"""
$dir = "$HOME\%s"
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match '%s' }
Write-Output ("STATE=" + $(if ($running) { "running" } else { "stopped" }))
$last = Get-Content "$dir\league.log" -Tail 1 -ErrorAction SilentlyContinue
Write-Output "LAST=$last"
""" % (P.name, worker_pattern_win())
    rows = {}

    def one(h):
        rc, out = ssh(h, linux, win)
        info = {}
        for line in out.splitlines():
            k, _, v = line.partition("=")
            if k in ("STATE", "LAST"):
                info[k] = v.strip()
        rows[h.name] = (info.get("STATE", "unreachable" if rc else "?"), info.get("LAST", ""))

    if hosts:
        parallel(hosts, one)
    return rows


def cmd_league(hosts, args):
    sub = args.extra[0] if args.extra else "status"
    server, _ = league_settings(require_token=False)
    workers = [h for h in hosts if h.role in ROLES]
    idle = [h.name for h in hosts if h.role not in ROLES]
    everyone = not args.only and not args.group  # just some mini PCs: leave this PC alone
    lt = local_trainer_settings() if everyone else None
    stop_file = os.path.join(P.here, "STOP")

    if sub == "status":
        print("League server: %s" % ("up" if server_up(server) else "NOT answering"))
        lts = local_trainer_settings()
        if lts:
            running = local_find(local_trainer_pattern(lts["name"]))
            print("This PC's trainer (%s): %s" % (lts["name"], "running" if running else "stopped"))
        print()
        return league_status(hosts, server)

    if sub == "stop":
        force = "--force" in args.extra
        if lt and force:
            local_kill(local_trainer_pattern(lt["name"]))
            print("This PC's trainer: stopped")
        elif lt:
            open(stop_file, "w").close()
            print("This PC's trainer: will stop after its current update")
        if workers:
            league_stop(workers, force)
        print("(The league server keeps running; close its window to stop it.)")
        return

    if sub == "update":
        print("Restarting the league on the new code: everyone finishes their current")
        print("update or match and saves, then the code is sent out and all of it")
        print("restarts where it left off.\n")
        if lt:
            open(stop_file, "w").close()
        if workers:
            league_stop(workers, False)
        print("\nWaiting for everyone to stop (up to 10 minutes)...", flush=True)
        t0 = time.time()
        while True:
            busy = [n for n, (st, _) in host_states(workers).items() if st == "running"]
            if lt and local_find(local_trainer_pattern(lt["name"])):
                busy.append(lt["name"] + " (this PC)")
            if not busy:
                break
            if time.time() - t0 > 600:
                print("Still running after 10 minutes, stopping by force: %s" % ", ".join(busy))
                if workers:
                    league_stop(workers, True)
                if lt:
                    local_kill(local_trainer_pattern(lt["name"]))
                break
            print("  still finishing: %s" % ", ".join(busy), flush=True)
            time.sleep(15)
        if everyone and local_kill(server_pattern()):
            print("League server: stopped (restarting on the new code)")
            time.sleep(2)
        if workers:
            print("\nSending the code to every machine...")
            cmd_deploy(workers, args)
        sub = "start"
        print()

    if sub in ("start", "new"):
        if not workers and not lt:
            sys.exit("No machine has a role yet. Add role = %s to machines in farm.ini."
                     % ("island" if P.islands else "main / exploiter / referee"))
        fresh = sub == "new" or "--fresh" in args.extra
        if fresh and sub == "start":
            if everyone:
                sys.exit("league start --fresh restarts trainers from the beginning: pick them with --only or "
                         "--group (for everyone, use league new).")
            print("Restarting from the beginning (old runs moved aside): %s" % ", ".join(h.name for h in workers))
        if sub == "new":
            names = ([lt["name"] + " (this PC)"] if lt else []) + [h.name for h in workers]
            print("This starts a brand-new league:")
            if everyone:
                print("  - the league folder is renamed to league_old_<date> (kept, not deleted)")
            init = new_league_settings()
            if "--init" in init:
                print("  - every trainer starts from the founder, %s (old runs are moved aside, not deleted)"
                      % os.path.basename(init[init.index("--init") + 1]))
            else:
                print("  - every trainer starts from scratch (old runs are moved aside, not deleted)")
                if P.founder_hint:
                    print("    (%s)" % P.founder_hint)
            print("  - machines: %s" % ", ".join(names))
            if "--yes" not in args.extra and input("Type yes to continue: ").strip().lower() != "yes":
                sys.exit("Cancelled.")
            print("\n1. Stopping everything...")
            if workers:
                league_stop(workers, True)
            if everyone:
                if lt:
                    local_kill(local_trainer_pattern(lt["name"]))
                if local_kill(server_pattern()):
                    time.sleep(2)
                folder = league_dir()
                if os.path.isdir(folder):
                    aside = "%s_old_%s" % (folder, time.strftime("%Y%m%d-%H%M%S"))
                    os.rename(folder, aside)
                    print("Old league moved to %s" % os.path.basename(aside))
            if workers:
                print("\n2. Sending the code to every machine...")
                cmd_deploy(workers, args)
            print("\n3. Starting up...")
        if everyone and os.path.exists(stop_file):
            os.remove(stop_file)
        if everyone:
            ensure_server(server)
        elif not server_up(server):
            sys.exit("The league server isn't answering at %s. Run `python farm.py league "
                     "start` without --only to start it." % server)
        token = read_token(league_dir(), wait=30) if everyone else league_settings()[1]
        if lt:
            start_local_trainer(server, token, fresh)
        if idle:
            print("No role (skipped): %s" % ", ".join(idle))
        if workers:
            print()
            league_start(workers, server, token, fresh)
        print("\nWatch it at %s/   (or: python farm.py league status)" % server)
        return
    sys.exit("league commands: new, start, update, stop [--force], status")


def cmd_collect_logs(hosts, args):
    """Fetch the project's collect_files (runs/*/log.csv, ...) from every machine into logs/runs/<run>/."""
    out_root = os.path.join(P.here, "logs", "runs")
    names = P.collect_files
    linux = ("cd ~/%s/runs 2>/dev/null && for f in %s; do "
             "[ -f \"$f\" ] && echo \"@@@FILE $f\" && cat \"$f\"; done; true"
             % (P.name, " ".join("*/" + n for n in names)))
    win = r"""
Get-ChildItem "$HOME\%s\runs\*\*" -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -in %s } | ForEach-Object {
    Write-Output ("@@@FILE " + $_.Directory.Name + "/" + $_.Name)
    Get-Content $_.FullName
}
""" % (P.name, ", ".join("'%s'" % n for n in names))
    got = []

    def one(h):
        rc, out = ssh(h, linux, win)
        files, cur = {}, None
        for line in out.splitlines():
            if line.startswith("@@@FILE "):
                run, _, fn = line[8:].strip().partition("/")
                cur = (run, fn) if fn in names else None
                if cur:
                    files[cur] = []
            elif cur is not None:
                files[cur].append(line.rstrip("\r"))
        for (run, fn), lines in files.items():
            if not lines:
                continue
            d = os.path.join(out_root, run)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, fn), "w", newline="") as f:
                f.write("\n".join(lines) + "\n")
            if fn == names[0]:
                got.append(run)
        n = sum(1 for r, fn in files if fn == names[0])
        say(h.name, "%d run log(s)" % n if rc == 0 else "FAILED (ssh exit %d)" % rc)

    parallel(hosts, one)
    print("\nSaved %d logs under logs/runs/. Next: python tb_export.py" % len(got))


def cmd_run(hosts, args):
    command = " ".join(args.extra)
    if not command:
        sys.exit('Give a command, e.g. python farm.py run "hostname"')
    # On Windows the command runs in PowerShell, on Linux in the login shell.
    if args.serial:
        for h in hosts:
            say(h.name, "$ " + command)
            ssh(h, command, command, batch=False, tty=True)
        return

    def one(h):
        rc, out = ssh(h, command, command)
        with print_lock:
            print("----- %s (exit %d) -----\n%s" % (h.name, rc, out))

    parallel(hosts, one)


COMMANDS = {"keys": cmd_keys, "check": cmd_check, "deploy": cmd_deploy, "setup": cmd_setup,
            "trainbench": cmd_trainbench, "collect-logs": cmd_collect_logs, "league": cmd_league, "run": cmd_run}


def main(project, argv=None):
    """farm.py's command line for `project` (a Project)."""
    global P
    P = project
    commands = dict(COMMANDS, **P.commands)
    p = argparse.ArgumentParser(description="Run commands across the mini PC farm (%s)" % P.name)
    p.add_argument("command", choices=list(commands))
    p.add_argument("--only", help="comma-separated machine names from farm.ini")
    p.add_argument("--group", help="every machine with this group in farm.ini")
    p.add_argument("--serial", action="store_true",
                   help="run: one machine at a time, interactive (for sudo prompts)")
    args, extra = p.parse_known_args(argv)
    args.extra = extra
    if not shutil.which("ssh"):
        sys.exit("Can't find the ssh program. On Windows: Settings > System > Optional "
                 "features > OpenSSH Client.")
    hosts = load_hosts(args.only, args.group)
    commands[args.command](hosts, args)

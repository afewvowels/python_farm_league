"""
The league server, client and referee loop, over real HTTP on localhost, with the toy game: tokens
and versions, uploads, opponents, matches, reports checked against their assignment, Elo anchored to
the built-in opponent, retries counted once, matches.csv restored after a crash, the founder, and the
page and /status table. Standard library only.

Run: python tests/test_league.py   (or pytest)
"""
import csv
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from farm_league import referee, server  # noqa: E402
from farm_league.client import LeagueClient, LeagueError  # noqa: E402
import toy  # noqa: E402


class Running:
    """A league server on a free localhost port, in a temp folder."""

    def __init__(self, settings=None, init=None, folder=None):
        self.tmp = folder or tempfile.mkdtemp()
        self.league, self.srv = server.start(toy.ToyLeague(), os.path.join(self.tmp, "league"),
                                             0, settings or {"sizes": [2, 3]}, init, host="127.0.0.1")
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def client(self, token=None, version=toy.VERSION):
        return LeagueClient(self.url, self.league.token if token is None else token,
                            os.path.join(self.tmp, "cache"), version, fixed=("random",))

    def snapshot(self, strength):
        path = os.path.join(self.tmp, "brain_%s.pt" % strength)
        with open(path, "w") as f:
            f.write(str(strength))
        return path

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()


def test_tokens_and_versions():
    r = Running()
    try:
        try:
            r.client(token="nope").config(wait=False)
            assert False, "a bad token should be refused"
        except LeagueError as e:
            assert "403" in str(e)
        try:
            r.client(version=toy.VERSION + 1).config(wait=False)
            assert False, "another game version should be refused"
        except LeagueError as e:
            assert "409" in str(e)
        cfg = r.client().config()
        assert cfg["sizes"] == [2, 3] and cfg["game_version"] == toy.VERSION
    finally:
        r.stop()


def test_snapshots_opponents_and_matches():
    r = Running()
    try:
        c = r.client()
        c.config()
        assert c.match("ref1") is None, "no snapshots yet: no match"
        assert c.opponent("mini01", "main", {"sps": 5000, "win": 0.5, "device": "cpu"}) is None
        sid = c.upload(r.snapshot(1.5), "mini01", "abc123", "main", 25, 1000)
        assert sid == "mini01-abc123-000025"
        assert c.upload(r.snapshot(1.5), "mini01", "abc123", "main", 25, 1000) == sid, "same bytes: a no-op"
        try:
            c.upload(r.snapshot(2.5), "mini01", "abc123", "main", 25, 1000)
            assert False, "different bytes under a used id should be refused"
        except LeagueError as e:
            assert "409" in str(e)
        assert c.opponent("mini02", "main") == sid
        path = c.download(sid)
        assert toy.load(path) == 1.5 and path.endswith(sid + ".pt")
        assert c.download("random") == "random", "built-in opponents pass through"

        m = c.match("ref1")
        assert m["a"] == sid and m["b"] == "random", "a new snapshot's first match is against the anchor"
        assert m["sizes"] == [2, 3] and m["pairs"] == 2 and "seed" in m
        # reports must fit the assignment
        for bad in [(5, 2, 2, {}), (-1, 9, 0, {}),
                    (4, 2, 2, {"2v2": [2, 1, 1], "9v9": [2, 1, 1]}),
                    (4, 2, 2, {"2v2": [3, 1, 1], "3v3": [1, 1, 1]}),
                    (5, 2, 1, {"2v2": [2, 1, 1], "3v3": [2, 1, 1]})]:
            try:
                c.result(m["match_id"], bad[0], bad[1], bad[2], "ref1", bad[3])
                assert False, "should refuse %r" % (bad,)
            except LeagueError as e:
                assert "400" in str(e), e
        assert c.result(m["match_id"], 4, 2, 2, "ref1", {"2v2": [2, 1, 1], "3v3": [2, 1, 1]}) == "accepted"
        assert c.result(m["match_id"], 4, 2, 2, "ref1", {"2v2": [2, 1, 1], "3v3": [2, 1, 1]}) == "duplicate"
        try:
            c.result("0123456789abcdef", 4, 2, 2, "ref1")
            assert False
        except LeagueError as e:
            assert "410" in str(e)
        st = c.status()
        snap = st["top"][0]
        assert snap["id"] == sid and snap["games"] == 8
        assert abs(snap["rating"] - (1000 + 4 * 8 * (5 / 8 - 0.5))) < 0.01, "Elo vs the fixed anchor"
        with open(os.path.join(r.league.dir, "matches.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1 and json.loads(rows[0]["by_size"]) == {"2v2": [2, 1, 1], "3v3": [2, 1, 1]}
        assert rows[0]["seed"] == str(m["seed"])
    finally:
        r.stop()


def test_expired_lease_is_refused():
    r = Running()
    try:
        c = r.client()
        c.upload(r.snapshot(1.0), "mini01", "abc123", "main", 1, 10)
        m = c.match("ref1")
        r.league.pending[m["match_id"]]["expires"] = time.time() - 1
        try:
            c.result(m["match_id"], 4, 2, 2, "ref1", {"2v2": [2, 1, 1], "3v3": [2, 1, 1]})
            assert False
        except LeagueError as e:
            assert "410" in str(e)
    finally:
        r.stop()


def test_referee_loop_and_page():
    r = Running()
    try:
        c = r.client()
        c.upload(r.snapshot(1.0), "mini01", "abc123", "main", 1, 10)
        c.upload(r.snapshot(3.0), "mini02", "def456", "exploiter", 1, 10)
        c.opponent("mini01", "main", {"sps": 4200, "upd": 7, "steps": 123456, "win": 0.625,
                                      "warm": 1, "device": "cuda", "arch": "cnn"})
        ref = referee.Referee("Toy", load=toy.load, play=toy.play, fixed={"random": 1.0},
                              describe=lambda cfg: "sizes %s" % cfg["sizes"])
        n = referee.run(ref, lambda s, t: r.client(), r.tmp,
                        ["--server", r.url, "--token", r.league.token, "--name", "ref1"], max_matches=6)
        assert n == 6
        st = c.status()
        assert st["matches"] == 6
        assert st["referees"][0]["name"] == "ref1" and st["referees"][0]["matches"] == 6
        mini01 = next(a for a in st["agents"] if a["agent"] == "mini01")
        assert mini01["cells"] == ["62%", "7"] and mini01["note"] == "warm-up" and mini01["runs_on"] == "cuda cnn"
        assert [col["heading"] for col in st["columns"]] == ["win", "updates"]
        assert st["pills"] == ["1 warming up"]
        with urllib.request.urlopen(r.url + "/") as resp:
            page = resp.read().decode()
        assert "Toy League" in page and "62%" in page and "warm-up" in page and "coin flippers = 1000 Elo" in page
        # the STOP file ends the loop
        open(os.path.join(r.tmp, "STOP"), "w").close()
        assert referee.run(ref, lambda s, t: r.client(), r.tmp,
                           ["--server", r.url, "--token", r.league.token]) == 0
    finally:
        r.stop()


def test_csv_restored_and_version_kept():
    r = Running()
    folder = r.tmp
    try:
        c = r.client()
        c.upload(r.snapshot(1.0), "mini01", "abc123", "main", 1, 10)
        m = c.match()
        c.result(m["match_id"], 4, 2, 2, "ref1", {"2v2": [2, 1, 1], "3v3": [2, 1, 1]})
    finally:
        r.stop()
    os.remove(os.path.join(folder, "league", "matches.csv"))  # as if it crashed before writing the row
    r2 = Running(folder=folder, settings={"sizes": [5]})
    try:
        assert r2.league.config["sizes"] == [2, 3], "an existing league keeps its settings"
        with open(os.path.join(folder, "league", "matches.csv"), newline="") as f:
            assert [row["match_id"] for row in csv.DictReader(f)] == [m["match_id"]]
    finally:
        r2.stop()
    old = toy.VERSION
    try:
        toy.ToyLeague.version = old + 1
        try:
            Running(folder=folder)
            assert False, "a league made with another game version should refuse to open"
        except SystemExit as e:
            assert "game version" in str(e)
    finally:
        toy.ToyLeague.version = old


def test_old_matches_csv_is_upgraded():
    """A league made by an older server (CTF's: no by_size or seed columns) keeps working."""
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "league"))
    with open(os.path.join(tmp, "league", "matches.csv"), "w", newline="") as f:
        f.write("time,match_id,referee,a,b,win_a,win_b,draw,rating_a,rating_b\n"
                "2026-12-08 10:00:00,aaaa,ref1,x-1-000001,random,9,5,2,1010.0,1000\n")
    r = Running(folder=tmp)
    try:
        c = r.client()
        c.upload(r.snapshot(1.0), "mini01", "abc123", "main", 1, 10)
        m = c.match()
        c.result(m["match_id"], 4, 2, 2, "ref1", {"2v2": [2, 1, 1], "3v3": [2, 1, 1]})
        with open(os.path.join(tmp, "league", "matches.csv"), newline="") as f:
            rows = list(csv.reader(f))
        assert rows[0] == server.CSV_COLUMNS and all(len(row) == len(server.CSV_COLUMNS) for row in rows)
        assert rows[1][1] == "aaaa" and rows[1][-2:] == ["", ""] and rows[2][1] == m["match_id"]
    finally:
        r.stop()


def test_founder():
    tmp = tempfile.mkdtemp()
    brain = os.path.join(tmp, "founder.pt")
    with open(brain, "w") as f:
        f.write("2.0")
    r = Running(init=brain, folder=tmp)
    try:
        c = r.client()
        cfg = c.config()
        assert cfg["init"].startswith("founder-") and cfg["init_source"] == "founder.pt"
        assert toy.load(c.download(cfg["init"])) == 2.0
        m = c.match()
        assert m["a"] == cfg["init"], "the founder plays in the league too"
    finally:
        r.stop()


def test_pfsp_weights():
    """With pfsp on, a main trainer's "any snapshot" draws favour snapshots rated above it."""
    import random as _r
    d = tempfile.mkdtemp()
    try:
        game = toy.ToyLeague()
        game.pfsp = True
        lg = server.League(game, d, {"sides": 8})
        ids = [lg.add_snapshot(name, "r", "main", 1, 100, b"x%d" % i) for i, name in enumerate(("weak", "me", "strong"))]
        lg.state["snapshots"][ids[0]]["rating"] = 700.0
        lg.state["snapshots"][ids[1]].update(rating=1000.0, games=10)
        lg.state["snapshots"][ids[2]]["rating"] = 1300.0
        w = lg.pfsp_weights("me", ids)
        assert w[2] > w[1] > w[0], w
        _r.seed(1)
        picks = [lg.pick_opponent("me", "main") for _ in range(400)]
        assert picks.count(ids[2]) > picks.count(ids[0]), (picks.count(ids[2]), picks.count(ids[0]))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_farm_status_table():
    """`farm.py league status` prints the game's columns from /status (farm.py knows nothing of the game)."""
    import contextlib
    import io
    from farm_league import farm
    r = Running()
    try:
        farm.P = farm.Project(r.tmp, "Toy")
        c = r.client()
        c.upload(r.snapshot(1.0), "mini01", "abc123", "main", 1, 10)
        c.opponent("mini01", "main", {"sps": 4200, "upd": 7, "steps": 123456, "win": 0.625, "device": "cpu"})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            farm.league_status([], r.url)
        lines = out.getvalue().splitlines()
        head = next(line for line in lines if line.startswith("agent"))
        row = next(line for line in lines if line.startswith("mini01"))
        assert head.split() == ["agent", "role", "Elo", "snaps", "trained", "speed", "win", "updates", "seen"], head
        assert row.split()[:8] == ["mini01", "main", "1000", "1", "0.1M", "4.2k/s", "62%", "7"], row
    finally:
        r.stop()


TESTS = [test_tokens_and_versions, test_snapshots_opponents_and_matches, test_expired_lease_is_refused,
         test_referee_loop_and_page, test_csv_restored_and_version_kept, test_old_matches_csv_is_upgraded, test_founder, test_farm_status_table]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok   " + t.__name__)
    print("all passed")

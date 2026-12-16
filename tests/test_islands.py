"""
The island server and IslandClient over real HTTP on localhost, with a toy evolution game: tokens
and versions, the island order and climates, neighbors by topology, emigrants going only to
neighbors, old packets pruned, checkpoints kept and served for resuming, an open run that grows as
islands check in, state kept across a restart, the page, /status and farm.py's status table.
Standard library only.

Run: python tests/test_islands.py   (or pytest)
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from farm_league import farm, islands  # noqa: E402
from farm_league.client import IslandClient, LeagueError  # noqa: E402
from farm_league.server import Column, fmt  # noqa: E402

VERSION = 2


class ToyIslands(islands.IslandGame):
    title = "Toy"
    version = VERSION
    island_note = "species = distinct genomes"

    def climate(self, position, count, config):
        t = position / max(1, count - 1)
        return {"t": round(t, 4), "rain": round(1.0 - 0.8 * t, 4)}

    def migration(self, config):
        return {"emigrants": 3}

    def columns(self, config):
        return [Column("species", fmt("species", "%d")), Column("best", fmt("best", "%.1f"))]

    def subtitle(self, config):
        return "toy forest"


class Running:
    """An island server on a free localhost port, in a temp folder."""

    def __init__(self, settings=None, folder=None):
        self.tmp = folder or tempfile.mkdtemp()
        self.run, self.srv = islands.start(ToyIslands(), os.path.join(self.tmp, "league"), 0,
                                           settings if settings is not None else {"islands": ["a", "b", "c", "d"]},
                                           host="127.0.0.1")
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def client(self, token=None, version=VERSION):
        return IslandClient(self.url, self.run.token if token is None else token,
                            os.path.join(self.tmp, "cache"), version)

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()


def refused(fn, code):
    try:
        fn()
    except LeagueError as e:
        assert code in str(e), e
        return
    assert False, "expected a %s" % code


def test_tokens_versions_and_names():
    r = Running()
    try:
        refused(lambda: r.client(token="nope").island("a", wait=False), "403")
        refused(lambda: r.client(version=VERSION + 1).island("a", wait=False), "409")
        refused(lambda: r.client().island("zzz", wait=False), "409")          # not one of the islands
        refused(lambda: r.client().island("bad name!", wait=False), "400")
        refused(lambda: r.client().emigrate("zzz", 1, b"x"), "409")
        assert r.client().config(wait=False)["kind"] == "islands"
    finally:
        r.stop()


def test_assignment_and_neighbors():
    r = Running()
    try:
        c = r.client()
        a = c.island("a", {"gen": 3, "species": 5})
        assert a["position"] == 0 and a["count"] == 4 and a["neighbors"] == ["b"], a
        assert a["climate"] == {"t": 0.0, "rain": 1.0} and a["fields"] == {"emigrants": 3}
        b = c.island("b")
        assert b["neighbors"] == ["a", "c"] and b["climate"]["t"] == 0.3333
        assert c.island("d")["neighbors"] == ["c"]
    finally:
        r.stop()
    game = ToyIslands()
    assert game.neighbors(0, 4, {"topology": "ring"}) == [1, 3]
    assert game.neighbors(2, 4, {"topology": "all"}) == [0, 1, 3]
    assert game.neighbors(0, 1, {}) == [] and game.neighbors(0, 2, {"topology": "ring"}) == [1]


def test_migration_only_between_neighbors():
    r = Running()
    try:
        c = r.client()
        pa = c.emigrate("a", 10, b"seeds from a")
        c.emigrate("c", 10, b"seeds from c")
        c.emigrate("d", 10, b"seeds from d")
        got = c.immigrants("b")
        assert [(p["island"], p["data"]) for p in got] == [("a", b"seeds from a"), ("c", b"seeds from c")], got
        assert got[0]["id"] == pa and got[0]["generation"] == 10
        assert c.immigrants("b", since=got[-1]["id"]) == []            # nothing new since
        assert [p["island"] for p in c.immigrants("a")] == []          # c and d aren't a's neighbors
        assert [p["island"] for p in c.immigrants("d")] == ["c"]
        st = r.run.status()
        b = next(x for x in st["islands"] if x["island"] == "b")
        assert b["taken"] == 2 and st["packets_sent"] == 3
    finally:
        r.stop()


def test_old_packets_pruned():
    r = Running()
    try:
        c = r.client()
        ids = [c.emigrate("a", g, b"gen %d" % g) for g in range(islands.PACKETS_KEPT + 4)]
        got = c.immigrants("b")
        assert len(got) == islands.PACKETS_KEPT and got[0]["id"] == ids[4], [p["id"] for p in got]
        assert not os.path.exists(r.run.packet_path(ids[0]))
        assert len(os.listdir(r.run.packet_dir)) == islands.PACKETS_KEPT
    finally:
        r.stop()


def test_checkpoints():
    r = Running()
    try:
        c = r.client()
        assert c.load_checkpoint("a") is None
        for g in (5, 10, 15, 20):
            c.save_checkpoint("a", g, b"population at %d" % g)
        assert c.load_checkpoint("a") == (20, b"population at 20")
        assert len(os.listdir(os.path.join(r.run.ckpt_dir, "a"))) == islands.CHECKPOINTS_KEPT
    finally:
        r.stop()


def test_open_run_and_restart():
    tmp = tempfile.mkdtemp()
    r = Running(settings={"topology": "ring"}, folder=tmp)
    try:
        c = r.client()
        assert c.island("x")["position"] == 0
        assert c.island("y")["position"] == 1
        z = c.island("z", {"gen": 7})
        assert z["position"] == 2 and z["neighbors"] == ["x", "y"]   # ring of three
        c.emigrate("x", 7, b"x seeds")
        c.save_checkpoint("z", 7, b"z pop")
        token = r.run.token
    finally:
        r.stop()
    r = Running(settings={"islands": ["ignored"]}, folder=tmp)      # an existing run keeps its own settings
    try:
        assert r.run.token == token and r.run.state["order"] == ["x", "y", "z"]
        c = r.client()
        assert [p["data"] for p in c.immigrants("z")] == [b"x seeds"]
        assert c.load_checkpoint("z") == (7, b"z pop")
        assert c.island("w")["position"] == 3                         # still open
    finally:
        r.stop()


def test_page_and_status():
    r = Running()
    try:
        c = r.client()
        c.island("a", {"gen": 42, "species": 9, "best": 3.25, "device": "cpu"})
        c.emigrate("a", 42, b"s")
        page = urllib.request.urlopen(r.url + "/").read().decode()
        assert "Toy Islands" in page and "toy forest" in page and "rain 1.00" in page
        st = json.loads(urllib.request.urlopen(r.url + "/status").read())
        a = st["islands"][0]
        assert a["cells"] == ["9", "3.2"] or a["cells"] == ["9", "3.3"], a["cells"]
        assert a["generation"] == 42 and a["sent"] == 1 and a["runs_on"] == "cpu"
        assert st["islands"][3]["seen_ago"] is None
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            farm.islands_status(st, r.url)
        lines = out.getvalue().splitlines()
        head = next(line for line in lines if line.lstrip().startswith("#"))
        assert head.split() == ["#", "island", "gen", "species", "best", "sent", "taken", "ckpt", "seen"], head
        row = next(line for line in lines if line.split()[:2] == ["0", "a"])
        assert row.split()[2:6] == ["42", "9", "3.2", "1"] or row.split()[2:6] == ["42", "9", "3.3", "1"], row
    finally:
        r.stop()


TESTS = [test_tokens_versions_and_names, test_assignment_and_neighbors, test_migration_only_between_neighbors,
         test_old_packets_pruned, test_checkpoints, test_open_run_and_restart, test_page_and_status]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok   " + t.__name__)
    print("all passed")

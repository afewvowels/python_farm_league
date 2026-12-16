r"""
The island server: home base for an evolution run spread over the farm (run it on the desktop).

A league (server.py) has trainers playing each other's snapshots. An island run has no matches:
each machine is an island that evolves its own population, and now and then sends a few of its
best (emigrants: seeds, genomes, whatever the game packs) to the server. Islands pull what their
neighbors sent (immigrants) and mix them in. Islands sit in a fixed order, so a game can give each
one its own climate along a gradient (rainforest at one end, tundra at the other) and let ideas
travel only one step at a time: the stepping-stone model.

The server also keeps each island's latest checkpoints, so an island can resume on another machine
(or after a disk dies), and shows a page with every island's progress.

A game repo's island_server.py describes its game with an IslandGame and calls serve():

    class ForestIslands(IslandGame):
        title, version = "Forest", GAME_VERSION
        progress_numbers = ("gen", "pop", "species", "best", "gps")
        def climate(self, position, count, config):
            t = position / max(1, count - 1)            # 0 at one end of the gradient, 1 at the other
            return {"t": t, "rain": 1.0 - 0.8 * t, "winter": t}
        def columns(self, config):
            return [Column("species", fmt("species", "%d")), Column("best", fmt("best", "%.1f"))]
    serve(ForestIslands(), "league", 8765, {"islands": ["mini01", "mini02", "mini03"]})

settings["islands"] is the island order (farm.py fills it in from farm.ini). Without it, the run is
"open": islands are added in the order they first check in. Everything lives in the folder
(state.json, packets/, checkpoints/, token.txt). Same token and X-Game-Version rules as the league.
Standard library only.
"""

import hashlib
import html
import json
import os
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

from .server import ID_RE, MAX_UPLOAD, Column, QuietServer, ago, fmt, keep_awake, pct  # noqa: F401

PACKETS_KEPT = 12         # emigrant packets kept per island (older ones are deleted)
CHECKPOINTS_KEPT = 3      # checkpoints kept per island
IDLE_AFTER = 30 * 60      # islands silent this long show as idle
FRESH_PROGRESS = 600      # island numbers older than this show as "-"
SAVE_EVERY = 30           # check-ins save state.json at most this often (seconds)
TOPOLOGIES = ("line", "ring", "all")


class IslandGame:
    """What the island server needs to know about a game. Subclass it and override what differs."""
    title = "Islands"                # shown as "<title> Islands"
    version = 1                      # bump when the game changes: old islands are refused
    ext = ".bin"                     # packet and checkpoint file extension
    topology = "line"                # line: neighbors are the islands either side; ring: the ends meet;
                                     #   all: every island is everyone's neighbor
    progress_numbers = ("gen", "pop", "species", "best", "gps")   # numbers islands may send for the page
    progress_words = ("device",)                                  # short words islands may send
    island_note = ""                 # explains the game's columns, under "Islands"

    def climate(self, position, count, config):
        """The settings an island at `position` (0..count-1) lives under, sent with its assignment.
        Default: t, its place along the gradient from 0 to 1."""
        return {"t": round(position / (count - 1), 4) if count > 1 else 0.0}

    def climate_text(self, climate):
        """Short plain text describing a climate, for the page."""
        return " ".join("%s %s" % (k, ("%.2f" % v) if isinstance(v, float) else v) for k, v in climate.items())

    def neighbors(self, position, count, config):
        """Positions an island takes immigrants from (default: by self.topology)."""
        topo = config.get("topology", self.topology)
        if topo == "all":
            return [i for i in range(count) if i != position]
        out = [position - 1, position + 1]
        if topo == "ring" and count > 2:
            out = [i % count for i in out]
        return sorted({i for i in out if 0 <= i < count and i != position})

    def migration(self, config):
        """Extra fields sent with every assignment (e.g. how many emigrants per generation)."""
        return {}

    def columns(self, config):
        """Game columns of the islands table."""
        return []

    def subtitle(self, config):
        """One line of plain text describing the run's settings, for the page and the console."""
        return ""

    def pills(self, config, active):
        """Extra summary pills (plain text); `active` are the status rows of islands seen recently."""
        return []


class IslandConflict(Exception):
    pass


class Islands:
    def __init__(self, game, folder, settings):
        self.game = game
        self.dir = folder
        self.packet_dir = os.path.join(folder, "packets")
        self.ckpt_dir = os.path.join(folder, "checkpoints")
        os.makedirs(self.packet_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.state_path = os.path.join(folder, "state.json")
        if os.path.exists(self.state_path):
            with open(self.state_path) as f:
                self.state = json.load(f)
            if self.state["config"]["game_version"] != game.version:
                raise SystemExit("This island run was made with game version %d but the code is "
                                 "version %d. Start a new one with --dir."
                                 % (self.state["config"]["game_version"], game.version))
        else:
            settings = dict(settings or {})
            order = settings.pop("islands", None) or []
            if isinstance(order, str):
                order = [n.strip() for n in order.split(",") if n.strip()]
            for n in order:
                if not ID_RE.match(n):
                    raise SystemExit("Bad island name: %r" % n)
            if len(set(order)) != len(order):
                raise SystemExit("An island is listed twice: %s" % ", ".join(order))
            topo = settings.get("topology", game.topology)
            if topo not in TOPOLOGIES:
                raise SystemExit("topology must be one of %s" % ", ".join(TOPOLOGIES))
            self.state = {"config": dict(settings, game_version=game.version, kind="islands",
                                         run_id=secrets.token_hex(4), open=not order,
                                         created=time.strftime("%Y-%m-%d %H:%M:%S")),
                          "order": list(order), "islands": {}, "packets": {}, "next_packet": 1}
            self.save()
        token_path = os.path.join(folder, "token.txt")
        if not os.path.exists(token_path):
            with open(token_path, "w") as f:
                f.write(secrets.token_hex(16))
        with open(token_path) as f:
            self.token = f.read().strip()
        self.recent_events = []
        self.last_save = time.time()

    # ------------------------------------------------------------ storage ---
    def save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=1)
        os.replace(tmp, self.state_path)
        self.last_save = time.time()

    def event(self, text):
        self.recent_events.insert(0, "%s  %s" % (time.strftime("%H:%M:%S"), text))
        del self.recent_events[30:]

    @property
    def config(self):
        return self.state["config"]

    def packet_path(self, pid):
        return os.path.join(self.packet_dir, "%06d%s" % (pid, self.game.ext))

    def ckpt_path(self, name, generation):
        return os.path.join(self.ckpt_dir, name, "%08d%s" % (generation, self.game.ext))

    # ------------------------------------------------------------ islands ---
    def _place(self, name):
        """The island's position, adding it to an open run. Caller holds the lock."""
        order = self.state["order"]
        if name not in order:
            if not self.config.get("open"):
                raise IslandConflict("%s isn't one of this run's islands (%s)" % (name, ", ".join(order)))
            order.append(name)
            self.event("%s joined as island %d" % (name, len(order) - 1))
            self.save()
        isl = self.state["islands"].setdefault(name, {"sent": 0, "taken": 0, "checkpoint": None})
        return order.index(name), isl

    def assignment(self, name):
        """What an island needs to know: its place, climate, neighbors and the migration fields."""
        order = self.state["order"]
        pos, n = order.index(name), len(order)
        return {"island": name, "position": pos, "count": n, "run_id": self.config["run_id"],
                "climate": self.game.climate(pos, n, self.config),
                "neighbors": [order[i] for i in self.game.neighbors(pos, n, self.config)],
                "fields": self.game.migration(self.config)}

    def checkin(self, name, progress=None):
        with self.lock:
            _, isl = self._place(name)
            first = "last_seen" not in isl
            isl["last_seen"] = time.time()
            if progress:
                isl["progress"] = progress
                if "gen" in progress:
                    isl["generation"] = int(progress["gen"])
            if first:
                self.event("%s checked in" % name)
            if time.time() - self.last_save > SAVE_EVERY:
                self.save()
            return self.assignment(name)

    # ------------------------------------------------------------ packets ---
    def add_packet(self, name, generation, data):
        """Store an island's emigrants; returns the packet id. The island's oldest packets beyond
        PACKETS_KEPT are deleted."""
        with self.lock:
            _, isl = self._place(name)
            pid = self.state["next_packet"]
            self.state["next_packet"] = pid + 1
            with open(self.packet_path(pid) + ".tmp", "wb") as f:
                f.write(data)
            os.replace(self.packet_path(pid) + ".tmp", self.packet_path(pid))
            self.state["packets"][str(pid)] = {"island": name, "generation": generation, "time": time.time(),
                                               "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            isl["sent"] = isl.get("sent", 0) + 1
            isl["last_seen"] = time.time()
            mine = sorted(int(k) for k, v in self.state["packets"].items() if v["island"] == name)
            for old in mine[:-PACKETS_KEPT]:
                del self.state["packets"][str(old)]
                try:
                    os.remove(self.packet_path(old))
                except OSError:
                    pass
            self.save()
            self.event("%s sent emigrants (generation %d)" % (name, generation))
            return pid

    def immigrants(self, name, since=0):
        """Packets from this island's neighbors with an id above `since`, oldest first."""
        with self.lock:
            _, isl = self._place(name)
            order = self.state["order"]
            pos = order.index(name)
            near = {order[i] for i in self.game.neighbors(pos, len(order), self.config)}
            out = [dict(v, id=int(k)) for k, v in self.state["packets"].items()
                   if v["island"] in near and int(k) > since]
            out.sort(key=lambda p: p["id"])
            if out:
                isl["taken"] = isl.get("taken", 0) + len(out)
            return out

    # -------------------------------------------------------- checkpoints ---
    def add_checkpoint(self, name, generation, data):
        with self.lock:
            _, isl = self._place(name)
            path = self.ckpt_path(name, generation)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".tmp", "wb") as f:
                f.write(data)
            os.replace(path + ".tmp", path)
            isl["checkpoint"] = {"generation": generation, "time": time.time(), "size": len(data),
                                 "sha256": hashlib.sha256(data).hexdigest()}
            isl["last_seen"] = time.time()
            folder = os.path.dirname(path)
            kept = sorted(f for f in os.listdir(folder) if f.endswith(self.game.ext))
            for old in kept[:-CHECKPOINTS_KEPT]:
                try:
                    os.remove(os.path.join(folder, old))
                except OSError:
                    pass
            self.save()
            self.event("%s saved a checkpoint (generation %d)" % (name, generation))

    def latest_checkpoint(self, name):
        """(path, generation) of an island's newest checkpoint, or None."""
        with self.lock:
            c = (self.state["islands"].get(name) or {}).get("checkpoint")
            if not c:
                return None
            path = self.ckpt_path(name, c["generation"])
            return (path, c["generation"]) if os.path.exists(path) else None

    # ------------------------------------------------------------- status ---
    def status(self):
        with self.lock:
            now = time.time()
            columns = self.game.columns(self.config)
            order = self.state["order"]
            n = len(order)
            rows = []
            for pos, name in enumerate(order):
                isl = self.state["islands"].get(name, {})
                p = isl.get("progress", {})
                fresh = bool(p) and now - p.get("time", 0) < FRESH_PROGRESS
                seen = round(now - isl["last_seen"]) if "last_seen" in isl else None
                ck = isl.get("checkpoint")
                rows.append({
                    "island": name, "position": pos,
                    "climate": self.game.climate_text(self.game.climate(pos, n, self.config)),
                    "neighbors": [order[i] for i in self.game.neighbors(pos, n, self.config)],
                    "generation": isl.get("generation"), "sent": isl.get("sent", 0), "taken": isl.get("taken", 0),
                    "checkpoint": ck["generation"] if ck else None, "seen_ago": seen,
                    "progress": p, "fresh": fresh,
                    "runs_on": " ".join(str(p[k]) for k in self.game.progress_words if p.get(k)) if fresh else "",
                    "cells": [c.text(p) if fresh else "-" for c in columns]})
            active = [r for r in rows if r["seen_ago"] is not None and r["seen_ago"] < IDLE_AFTER]
            return {"kind": "islands", "title": self.game.title, "pills": list(self.game.pills(self.config, active)),
                    "subtitle": self.game.subtitle(self.config), "island_note": self.game.island_note,
                    "columns": [{"heading": c.heading, "num": c.num} for c in columns],
                    "config": self.config, "islands": rows, "packets": len(self.state["packets"]),
                    "packets_sent": self.state["next_packet"] - 1, "events": self.recent_events[:15]}


# ------------------------------------------------------------------ http ---
def read_progress(game, q):
    """Numbers an island sends with each check-in (p_<name>=value)."""
    p = {}
    for k in game.progress_numbers:
        try:
            p[k] = float(q["p_" + k])
        except (KeyError, ValueError):
            pass
    for k in game.progress_words:
        v = q.get("p_" + k, "")
        if re.match(r"^[a-z0-9:]{1,12}$", v):
            p[k] = v
    if p:
        p["time"] = time.time()
    return p


def make_handler(run):
    game = run.game

    class Handler(BaseHTTPRequestHandler):
        server_version = "FarmIslands/1"

        def log_message(self, fmt_, *args):
            pass

        def send(self, code, body, ctype="application/json", headers=None):
            if isinstance(body, (dict, list)) or body is None:
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            try:
                self.send_response(code)
                if code != 204:
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(body)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if code != 204:
                    self.wfile.write(body)
            except (ConnectionError, OSError):
                pass

        def authorized(self):
            if self.headers.get("X-League-Token") != run.token:
                self.send(403, {"error": "bad token"})
                return False
            v = self.headers.get("X-Game-Version")
            if v is not None and v != str(game.version):
                self.send(409, {"error": "game version %s, run is %d" % (v, game.version)})
                return False
            return True

        def island_name(self, q):
            name = q.get("island", "")
            if not ID_RE.match(name):
                self.send(400, {"error": "bad island name"})
                return None
            return name

        def send_file(self, path):
            with open(path, "rb") as f:
                data = f.read()
            return self.send(200, data, "application/octet-stream",
                             {"X-Sha256": hashlib.sha256(data).hexdigest()})

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                return self.send(200, render_page(run.status()), "text/html; charset=utf-8")
            if u.path == "/favicon.ico":
                return self.send(204, b"", "image/x-icon")
            if u.path == "/status":
                return self.send(200, run.status())
            if not self.authorized():
                return
            try:
                if u.path == "/config":
                    return self.send(200, run.config)
                if u.path == "/island":
                    name = self.island_name(q)
                    if name:
                        self.send(200, run.checkin(name, read_progress(game, q)))
                    return
                if u.path == "/immigrants":
                    name = self.island_name(q)
                    if name:
                        try:
                            since = int(q.get("since", 0))
                        except ValueError:
                            return self.send(400, {"error": "bad since"})
                        self.send(200, run.immigrants(name, since))
                    return
                if u.path.startswith("/packet/"):
                    try:
                        pid = int(u.path[len("/packet/"):])
                    except ValueError:
                        return self.send(404, {"error": "no such packet"})
                    if str(pid) not in run.state["packets"] or not os.path.exists(run.packet_path(pid)):
                        return self.send(404, {"error": "no such packet (it may have been replaced by newer ones)"})
                    return self.send_file(run.packet_path(pid))
                if u.path.startswith("/checkpoint/"):
                    name = u.path[len("/checkpoint/"):]
                    got = run.latest_checkpoint(name) if ID_RE.match(name) else None
                    if not got:
                        return self.send(404, {"error": "no checkpoint for that island"})
                    path, gen = got
                    with open(path, "rb") as f:
                        data = f.read()
                    return self.send(200, data, "application/octet-stream",
                                     {"X-Sha256": hashlib.sha256(data).hexdigest(), "X-Generation": str(gen)})
            except IslandConflict as e:
                return self.send(409, {"error": str(e)})
            self.send(404, {"error": "unknown path"})

        def do_POST(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if not self.authorized():
                return
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > MAX_UPLOAD:
                return self.send(413, {"error": "bad size"})
            data = self.rfile.read(n)
            if len(data) != n:
                return self.send(400, {"error": "upload cut short: got %d of %d bytes" % (len(data), n)})
            want = self.headers.get("X-Sha256")
            if want and hashlib.sha256(data).hexdigest() != want.strip().lower():
                return self.send(400, {"error": "upload damaged in transit (checksum doesn't match)"})
            name = self.island_name(q)
            if not name:
                return
            try:
                generation = int(q.get("generation", 0))
            except ValueError:
                return self.send(400, {"error": "bad generation"})
            try:
                if u.path == "/emigrants":
                    return self.send(200, {"id": run.add_packet(name, generation, data)})
                if u.path == "/checkpoint":
                    run.add_checkpoint(name, generation, data)
                    return self.send(200, {"generation": generation})
            except IslandConflict as e:
                return self.send(409, {"error": str(e)})
            self.send(404, {"error": "unknown path"})

    return Handler


# ------------------------------------------------------------------ page ---
def render_page(st):
    esc = html.escape
    cfg = st["config"]
    cols = st["columns"]

    def row(r):
        p = r.get("progress") or {}
        fresh = r.get("fresh")
        cells = "".join("<td%s>%s</td>" % (" class=num" if c["num"] else "", esc(v))
                        for c, v in zip(cols, r["cells"]))
        idle = r["seen_ago"] is None or r["seen_ago"] >= IDLE_AFTER
        return ("<tr%s><td class=num>%d</td><td>%s</td><td class=muted>%s</td><td class=num>%s</td>%s"
                "<td class=num>%d</td><td class=num>%d</td><td class=num>%s</td><td class=muted>%s</td>"
                "<td class=num>%s</td></tr>") % (
            " class=idle" if idle else "", r["position"], esc(r["island"]), esc(r["climate"]),
            "-" if r["generation"] is None else "%d" % (p.get("gen", r["generation"]) if fresh else r["generation"]),
            cells, r["sent"], r["taken"], "-" if r["checkpoint"] is None else "%d" % r["checkpoint"],
            esc(r.get("runs_on") or "-"), "never" if r["seen_ago"] is None else ago(r["seen_ago"]))

    rows = "".join(row(r) for r in st["islands"]) or \
        "<tr><td class=muted colspan=%d>no islands yet</td></tr>" % (9 + len(cols))
    active = [r for r in st["islands"] if r["seen_ago"] is not None and r["seen_ago"] < IDLE_AFTER]
    heads = "".join("<th%s>%s</th>" % (" class=num" if c["num"] else "", esc(c["heading"])) for c in cols)
    pills = ["%d of %d islands active" % (len(active), len(st["islands"])),
             "%d emigrant packets sent" % st["packets_sent"]] + list(st.get("pills", []))
    topo = cfg.get("topology", "line")
    bits = [st.get("subtitle") or "", "game version %d" % cfg["game_version"], "%s topology" % topo,
            "open (islands join as they check in)" if cfg.get("open") else "", "refreshes every 10s"]
    events = "".join("<li>%s</li>" % esc(e) for e in st["events"]) or "<li>waiting...</li>"
    title = esc("%s Islands" % st["title"])
    return """<!DOCTYPE html><html><head><meta charset=utf-8>
<meta http-equiv=refresh content=10><title>%s</title><style>
body{background:#0e1116;color:#e6e8eb;font:14px system-ui,sans-serif;margin:32px}
h1{margin:0 0 4px} h3{margin:24px 0 6px} .muted{color:#8b93a1}
table{border-collapse:collapse;margin:4px 0 12px}
td,th{padding:6px 12px;border-bottom:1px solid #222833;text-align:left;white-space:nowrap}
th{color:#8b93a1;font-weight:500} .num{text-align:right;font-variant-numeric:tabular-nums}
ul{padding-left:18px;color:#b9c0cc;margin:4px 0} .idle td{color:#8b93a1}
.pill{display:inline-block;background:#1b2130;border-radius:6px;padding:4px 10px;margin:8px 8px 0 0}
</style></head><body><h1>%s</h1>
<div class=muted>%s</div>
<div>%s</div>
<h3>Islands</h3>
<div class=muted>%s</div>
<table><tr><th class=num>#</th><th>island</th><th>climate</th><th class=num>generation</th>%s
<th class=num>sent</th><th class=num>taken</th><th class=num>checkpoint</th><th>runs on</th>
<th class=num>seen</th></tr>%s</table>
<h3>Recent activity</h3><ul>%s</ul></body></html>""" % (
        title, title, " &middot; ".join(esc(b) for b in bits if b),
        "".join("<span class=pill>%s</span>" % esc(x) for x in pills),
        esc(st.get("island_note") or ""), heads, rows, events)


# ----------------------------------------------------------------- serve ---
def start(game, folder, port, settings, host="0.0.0.0"):
    """Open (or create) the island run and return (islands, http server), not yet serving."""
    run = Islands(game, folder, settings)
    return run, QuietServer((host, port), make_handler(run))


def serve(game, folder="league", port=8765, settings=None):
    """Run the island server until Ctrl+C. `settings` only apply to a new run."""
    run, srv = start(game, folder, port, settings or {})
    cfg = run.config
    order = run.state["order"]
    print("%s island server on port %d (folder %s)" % (game.title, port, os.path.abspath(folder)))
    print("  %s%sgame version %d, %s topology" % (game.subtitle(cfg), ", " if game.subtitle(cfg) else "",
                                                  cfg["game_version"], cfg.get("topology", game.topology)))
    print("  islands: %s" % (", ".join(order) if order else "open (they join as they check in)"))
    print("  page: http://localhost:%d/   (Ctrl+C to stop)" % port)
    if keep_awake():
        print("  keeping this computer awake while the run goes (screens can still sleep)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")

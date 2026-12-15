r"""
The league server: the league's home base (run it on the desktop).

Stores every snapshot the training machines upload, tells each trainer who to practice against, hands
referees matches to play, and keeps an Elo leaderboard. Open http://<this computer>:8765/ to watch it.

A game repo's league_server.py describes its game with a LeagueGame and calls serve():

    class SoccerLeague(LeagueGame):
        title, version, anchor = "Soccer", GAME_VERSION, "scripted"
        ...
    serve(SoccerLeague(), "league", 8765, {"sizes": [2, 3], "stall": 0.5}, init=path)

Everything lives in the league folder (snapshots, state.json, matches.csv, token.txt). The settings
are fixed when the league is first created; to change them, start a new league in another folder.

Elo is anchored to a built-in opponent (game.anchor, like "random" or "scripted") fixed at 1000.
Only machines that know the token in token.txt can upload or download; farm.py reads it
automatically when it starts the workers. Standard library only.
"""

import csv
import hashlib
import html
import json
import math
import os
import random
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
RUN_RE = re.compile(r"^[a-f0-9]{4,16}$")
ROLES = ("main", "exploiter")
MAX_UPLOAD = 100 * 1024 * 1024
START_RATING = 1000.0
K_PER_GAME = 4.0
RESULTS_KEPT = 2000       # full results kept in state.json, to rebuild matches.csv rows
ACCEPTED_KEPT = 5000      # match ids remembered, so a repeated report is a no-op
LEASE_SECONDS = 30 * 60   # a referee has this long to report a match
IDLE_AFTER = 30 * 60      # trainers silent this long move to "Retired / idle"
FRESH_PROGRESS = 600      # trainer numbers older than this show as "-"
CSV_COLUMNS = ["time", "match_id", "referee", "a", "b", "win_a", "win_b", "draw", "rating_a", "rating_b",
               "by_size", "seed"]


class Column:
    """One game-specific column of the trainers table. `cell(p)` gets a trainer's latest progress
    numbers (what it sent with its last opponent request) and returns text, or None for "-"."""

    def __init__(self, heading, cell, num=True):
        self.heading, self.cell, self.num = heading, cell, num

    def text(self, p):
        try:
            v = self.cell(p)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            v = None
        return "-" if v is None else str(v)


def pct(key, digits=0):
    """A Column cell: p[key] as a percentage."""
    return lambda p: ("%%.%df%%%%" % digits) % (100 * p[key]) if key in p else None


def fmt(key, pattern):
    """A Column cell: p[key] through a % pattern."""
    return lambda p: pattern % p[key] if key in p else None


class LeagueGame:
    """What the league needs to know about a game. Subclass it and override what differs."""
    title = "League"                 # shown as "<title> League"
    version = 1                      # bump when the game changes: old snapshots and workers are refused
    anchor = "random"                # built-in opponent with a fixed 1000 rating (no file)
    anchor_label = "random players"
    ext = ".pt"                      # snapshot file extension
    progress_numbers = ("sps", "upd", "steps")   # numbers trainers may send for the page
    progress_words = ("device",)                 # short words trainers may send (shown as "runs on")
    trainer_note = ""                # explains the game's columns, under "Trainers"
    pfsp = False                     # main trainers' "any snapshot" picks weighted toward ones that beat them

    def match(self, config):
        """One referee assignment: {"games": total games, "groups": {label: games} or None, "fields":
        {...}}. The fields go to the referee (with match_id, a, b and seed) and are kept with the
        lease. With groups, a report must break its results down by those labels (by_size)."""
        return {"games": 16, "groups": None, "fields": {"games_per_side": 8}}

    def columns(self, config):
        """Game columns of the trainers table (after agent, role, Elo, trained and speed)."""
        return []

    def subtitle(self, config):
        """One line of plain text describing the league's settings, for the page and the console."""
        return ""

    def role_note(self, p):
        """Extra plain text after a trainer's role (e.g. "warm-up")."""
        return ""

    def pills(self, config, active):
        """Extra summary pills (plain text) for the page; `active` are the status rows of the agents
        seen recently (each has "progress" and "fresh")."""
        return []

    def make_founder(self, path):
        """Bytes of a snapshot file made from `path` (a brain to start a new league from). Raise
        SystemExit if this game can't."""
        raise SystemExit("%s leagues can't have a founder" % self.title)


class LeagueConflict(Exception):
    pass


class League:
    def __init__(self, game, folder, settings, init_path=None):
        self.game = game
        self.dir = folder
        self.snap_dir = os.path.join(folder, "snapshots")
        os.makedirs(self.snap_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.state_path = os.path.join(folder, "state.json")
        if os.path.exists(self.state_path):
            with open(self.state_path) as f:
                self.state = json.load(f)
            self.state.setdefault("accepted", [])
            if "league_id" not in self.state["config"]:
                self.state["config"]["league_id"] = secrets.token_hex(4)
                self.save()
            if self.state["config"]["game_version"] != game.version:
                raise SystemExit("This league was made with game version %d but the code is "
                                 "version %d. Start a new one with --dir."
                                 % (self.state["config"]["game_version"], game.version))
        else:
            self.state = {"config": dict(settings, game_version=game.version,
                                         league_id=secrets.token_hex(4),
                                         created=time.strftime("%Y-%m-%d %H:%M:%S")),
                          "agents": {}, "snapshots": {}, "matches": 0, "accepted": []}
            if init_path:
                self.add_founder(init_path)
            self.save()
        token_path = os.path.join(folder, "token.txt")
        if not os.path.exists(token_path):
            with open(token_path, "w") as f:
                f.write(secrets.token_hex(16))
        with open(token_path) as f:
            self.token = f.read().strip()
        self.matches_path = os.path.join(folder, "matches.csv")
        self.recent_events = []
        self.pending = {}  # match_id -> {"a", "b", "games", "groups", "seed", "fields", "expires"}
        self.state.setdefault("results", [])  # recent accepted matches in full, so matches.csv can be rebuilt
        self.restore_csv()

    def snap_path(self, sid):
        return os.path.join(self.snap_dir, sid + self.game.ext)

    def add_founder(self, path):
        """Save a brain as the league's first snapshot, for fresh trainers to start from."""
        data = self.game.make_founder(path)
        digest = hashlib.sha256(data).hexdigest()
        sid = "founder-%s-000000" % digest[:6]
        with open(self.snap_path(sid), "wb") as f:
            f.write(data)
        self.state["snapshots"][sid] = {"agent": "founder", "run": digest[:6], "role": "founder", "update": 0,
                                        "steps": 0, "rating": START_RATING, "games": 0, "time": time.time(),
                                        "sha256": digest, "source": os.path.basename(path)}
        self.state["config"]["init"] = sid
        self.state["config"]["init_source"] = os.path.basename(path)

    # ------------------------------------------------------------ storage ---
    def save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=1)
        os.replace(tmp, self.state_path)

    def event(self, text):
        self.recent_events.insert(0, "%s  %s" % (time.strftime("%H:%M:%S"), text))
        del self.recent_events[30:]

    @property
    def config(self):
        return self.state["config"]

    def snaps_of(self, agent, run=None):
        """An agent's snapshots, oldest upload first (optionally one run only)."""
        s = [k for k, v in self.state["snapshots"].items()
             if v["agent"] == agent and (run is None or v.get("run") == run)]
        return sorted(s, key=lambda k: self.state["snapshots"][k]["time"])

    def latest_of(self, agent, count=1):
        return self.snaps_of(agent)[-count:]

    def agents_by_role(self, role):
        return [a for a, v in self.state["agents"].items() if v["role"] == role]

    def rating(self, sid):
        return START_RATING if sid == self.game.anchor else self.state["snapshots"][sid]["rating"]

    # -------------------------------------------------------------- calls ---
    def heartbeat(self, agent, role, progress=None):
        ag = self.state["agents"].setdefault(agent, {"role": role, "first_seen": time.time()})
        ag["role"] = role
        ag["last_seen"] = time.time()
        if progress:
            ag["progress"] = progress  # latest training numbers, shown on the page

    def referee_seen(self, name, finished=None):
        r = self.state.setdefault("referees", {}).setdefault(name, {"matches": 0})
        r["last_seen"] = time.time()
        if finished:
            r["matches"] += 1
            r["last"] = finished

    def add_snapshot(self, agent, run, role, update, steps, data):
        """Snapshot ids are permanent: agent + training run + update. Sending the same bytes again is a
        no-op; different bytes under a used id are refused, so a label always means one set of weights."""
        sid = "%s-%s-%06d" % (agent, run, update)
        digest = hashlib.sha256(data).hexdigest()
        with self.lock:
            old = self.state["snapshots"].get(sid)
            if old is not None:
                if old.get("sha256") == digest:
                    return sid
                raise LeagueConflict("%s already exists with different weights" % sid)
            prev = self.snaps_of(agent, run)  # rating carries over within a run only
            rating = self.state["snapshots"][prev[-1]]["rating"] if prev else START_RATING
            path = self.snap_path(sid)
            with open(path + ".tmp", "wb") as f:
                f.write(data)
            os.replace(path + ".tmp", path)
            self.state["snapshots"][sid] = {
                "agent": agent, "run": run, "role": role, "update": update, "steps": steps,
                "rating": rating, "games": 0, "time": time.time(), "sha256": digest}
            self.heartbeat(agent, role)
            self.save()
            self.event("%s uploaded %s" % (agent, sid))
        return sid

    def pick_opponent(self, agent, role, progress=None):
        """Who a trainer should practice against next (None = self-play)."""
        with self.lock:
            self.heartbeat(agent, role, progress)
            mains = [a for a in self.agents_by_role("main") if self.latest_of(a)]
            exploiters = [a for a in self.agents_by_role("exploiter") if self.latest_of(a)]
            if role == "exploiter":
                # newest versions of the main agents: find their weak spots
                pool = [s for a in mains for s in self.latest_of(a, 2)]
            else:
                r = random.random()
                others = [a for a in mains if a != agent]
                if r < 0.4 and others:
                    pool = self.latest_of(random.choice(others), 3)
                elif r < 0.6 and exploiters:
                    pool = self.latest_of(random.choice(exploiters), 2)
                else:
                    pool = list(self.state["snapshots"])  # anyone, any age
                    if self.game.pfsp and pool:
                        return random.choices(pool, self.pfsp_weights(agent, pool))[0]
            return random.choice(pool) if pool else None

    def pfsp_weights(self, agent, pool):
        """Prioritized fictitious self-play: weight each snapshot by (chance it beats `agent`)^2, from the
        Elo ratings (the agent's newest rated snapshot; 1000 if it has none yet), plus a little so
        nobody is never picked. Snapshots the trainer already beats easily come up rarely."""
        rated = [s for s in self.snaps_of(agent) if self.state["snapshots"][s]["games"] > 0]
        r = self.rating(rated[-1]) if rated else START_RATING
        return [(1.0 / (1.0 + 10 ** ((r - self.rating(s)) / 400.0))) ** 2 + 0.02 for s in pool]

    def pick_match(self, referee=None):
        """A pair for a referee: the least-tested recent snapshot vs someone with a similar rating (or
        the anchor). Each match gets an id, a seed and a lease, and the server accepts one result per id."""
        with self.lock:
            if referee:
                self.referee_seen(referee)
            snaps = self.state["snapshots"]
            if not snaps:
                return None
            now = time.time()
            for mid in [m for m, v in self.pending.items() if v["expires"] < now]:
                del self.pending[mid]
            busy = {}
            for v in self.pending.values():  # games already handed out count too
                for s in (v["a"], v["b"]):
                    busy[s] = busy.get(s, 0) + v["games"]
            recent = [s for a in self.state["agents"] for s in self.latest_of(a, 3)]
            recent += [s for s, v in snaps.items() if v.get("role") == "founder"]
            if not recent:
                return None
            a = min(recent, key=lambda s: (snaps[s]["games"] + busy.get(s, 0), random.random()))
            ra = snaps[a]["rating"]
            cands = [s for s in snaps if s != a] + [self.game.anchor]
            weights = [math.exp(-abs(self.rating(c) - ra) / 150.0) for c in cands]
            if snaps[a]["games"] == 0 and busy.get(a, 0) == 0:  # first match: vs the anchor
                b = self.game.anchor
            else:
                b = random.choices(cands, weights)[0]
            mid = secrets.token_hex(8)
            plan = self.game.match(self.config)
            seed = random.randrange(1 << 30)
            self.pending[mid] = {"a": a, "b": b, "games": plan["games"], "groups": plan.get("groups"),
                                 "seed": seed, "fields": plan.get("fields", {}), "expires": now + LEASE_SECONDS}
            return dict(plan.get("fields", {}), match_id=mid, a=a, b=b, seed=seed)

    @staticmethod
    def check_report(m, win_a, win_b, draw, by_size):
        """Why a report doesn't fit its assignment (None if it does): the counts must add up to the
        games handed out, and the per-group results (when the game has groups) to the totals."""
        if min(win_a, win_b, draw) < 0:
            return "negative counts"
        if win_a + win_b + draw != m["games"]:
            return "%d games reported, %d handed out" % (win_a + win_b + draw, m["games"])
        groups = m.get("groups")
        if groups and by_size:
            if set(by_size) != set(groups):
                return "groups %s reported, %s handed out" % (",".join(sorted(by_size)), ",".join(sorted(groups)))
            for k, v in by_size.items():
                if len(v) != 3 or min(v) < 0 or sum(v) != groups[k]:
                    return "%s should have %d games as [wins, draws, losses]" % (k, groups[k])
            if [sum(v[0] for v in by_size.values()), sum(v[1] for v in by_size.values()),
                    sum(v[2] for v in by_size.values())] != [win_a, draw, win_b]:
                return "the per-group results don't add up to the totals"
        return None

    def add_result(self, match_id, win_a, win_b, draw, referee, by_size=None):
        """Returns "accepted", "duplicate" (already counted), "unknown" (no such match, or its lease
        ran out: someone else may be playing it) or "invalid: ..." (doesn't fit the assignment; the
        lease is kept, so a correct report can still come in)."""
        games = win_a + win_b + draw
        anchor = self.game.anchor
        with self.lock:
            if match_id in self.state["accepted"]:
                return "duplicate"
            m = self.pending.get(match_id)
            if m is None:
                return "unknown"
            if m["expires"] < time.time():  # expired leases are refused whether or not cleanup ran yet
                del self.pending[match_id]
                return "unknown"
            why = self.check_report(m, win_a, win_b, draw, by_size)
            if why:
                return "invalid: " + why
            del self.pending[match_id]
            a, b = m["a"], m["b"]
            snaps = self.state["snapshots"]
            ra, rb = self.rating(a), self.rating(b)
            expected = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
            score = (win_a + 0.5 * draw) / games
            delta = K_PER_GAME * games * (score - expected)
            if a != anchor:
                snaps[a]["rating"] = ra + delta
                snaps[a]["games"] += games
            if b != anchor:
                snaps[b]["rating"] = rb - delta
                snaps[b]["games"] += games
            self.state["matches"] += 1
            self.referee_seen(referee, "%s vs %s  %d-%d-%d" % (a, b, win_a, draw, win_b))
            self.state["accepted"].append(match_id)
            del self.state["accepted"][:-ACCEPTED_KEPT]
            row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "match_id": match_id, "referee": referee,
                   "a": a, "b": b, "win_a": win_a, "win_b": win_b, "draw": draw,
                   "rating_a": round(self.rating(a), 1), "rating_b": round(self.rating(b), 1),
                   "by_size": by_size or {}, "seed": m["seed"]}
            self.state["results"].append(row)
            del self.state["results"][:-RESULTS_KEPT]
            self.save()  # ratings, the accepted id and the full result are saved together
            self.append_csv([row])
            self.event("%s: %s vs %s  %d-%d-%d" % (referee, a, b, win_a, draw, win_b))
        return "accepted"

    def append_csv(self, rows):
        new = not os.path.exists(self.matches_path)
        with open(self.matches_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(CSV_COLUMNS)
            for r in rows:
                w.writerow([json.dumps(r.get(c, {}), separators=(",", ":")) if c == "by_size" else r.get(c, "")
                            for c in CSV_COLUMNS])

    def upgrade_csv(self):
        """A matches.csv from an older league server (fewer columns) is rewritten with today's columns,
        blank where the old rows have nothing, so new rows line up with the header."""
        if not os.path.exists(self.matches_path):
            return
        with open(self.matches_path, newline="") as f:
            rows = list(csv.DictReader(f))
            header = rows and list(rows[0]) or None
        if header is None:
            with open(self.matches_path, newline="") as f:
                header = next(csv.reader(f), [])
        if header == CSV_COLUMNS:
            return
        tmp = self.matches_path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, restval="", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, self.matches_path)
        print("  matches.csv: added the columns %s" % ", ".join(c for c in CSV_COLUMNS if c not in header))

    def restore_csv(self):
        """If the server stopped after saving a result but before writing its matches.csv row, write it
        now (from the full results kept in state.json)."""
        self.upgrade_csv()
        have = set()
        if os.path.exists(self.matches_path):
            with open(self.matches_path, newline="") as f:
                have = {r.get("match_id") for r in csv.DictReader(f)}
        missing = [r for r in self.state.get("results", []) if r["match_id"] not in have]
        if missing:
            self.append_csv(missing)
            print("  restored %d missing row(s) in matches.csv" % len(missing))

    def status(self):
        with self.lock:
            snaps = self.state["snapshots"]
            now = time.time()
            columns = self.game.columns(self.config)
            agents = []
            for name, v in sorted(self.state["agents"].items()):
                latest = self.latest_of(name)
                p = v.get("progress", {})
                fresh = bool(p) and now - p.get("time", 0) < FRESH_PROGRESS
                agents.append({
                    "agent": name, "role": v["role"],
                    "seen_ago": round(now - v.get("last_seen", 0)),
                    "snapshots": len(self.snaps_of(name)),
                    "latest": latest[-1] if latest else None,
                    "rating": round(snaps[latest[-1]]["rating"], 1) if latest else None,
                    "steps": snaps[latest[-1]]["steps"] if latest else 0,
                    "progress": p, "fresh": fresh,
                    "note": self.game.role_note(p) if fresh else "",
                    "runs_on": " ".join(str(p[k]) for k in self.game.progress_words if p.get(k)) if fresh else "",
                    "cells": [c.text(p) if fresh else "-" for c in columns]})
            referees = [{"name": k, "matches": r.get("matches", 0),
                         "seen_ago": round(now - r.get("last_seen", 0)), "last": r.get("last", "")}
                        for k, r in sorted(self.state.get("referees", {}).items())]
            top = sorted(snaps, key=lambda s: -snaps[s]["rating"])[:15]
            active = [a for a in agents if a["seen_ago"] < IDLE_AFTER]
            return {"title": self.game.title, "anchor_label": self.game.anchor_label,
                    "pills": list(self.game.pills(self.config, active)),
                    "subtitle": self.game.subtitle(self.config), "trainer_note": self.game.trainer_note,
                    "columns": [{"heading": c.heading, "num": c.num} for c in columns],
                    "config": self.config, "matches": self.state["matches"],
                    "snapshots": len(snaps), "agents": agents, "referees": referees,
                    "top": [{"id": s, "rating": round(snaps[s]["rating"], 1),
                             "games": snaps[s]["games"]} for s in top],
                    "events": self.recent_events[:15]}


# ------------------------------------------------------------------ http ---
def read_progress(game, q):
    """Training numbers a trainer sends along with each opponent request (p_<name>=value)."""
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


def clean_by_size(raw):
    """A report's per-group results, kept small: {label: [w, d, l]}."""
    if not isinstance(raw, dict):
        return {}
    out = {}
    for k, v in list(raw.items())[:16]:
        if isinstance(v, list):
            try:
                out[str(k)[:12]] = [int(x) for x in v][:3]
            except (TypeError, ValueError):
                pass
    return out


def make_handler(league):
    game = league.game

    class Handler(BaseHTTPRequestHandler):
        server_version = "FarmLeague/1"

        def log_message(self, fmt, *args):  # keep the console quiet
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
                pass  # the other side hung up (e.g. a browser dropping a request)

        def authorized(self):
            if self.headers.get("X-League-Token") != league.token:
                self.send(403, {"error": "bad token"})
                return False
            v = self.headers.get("X-Game-Version")
            if v is not None and v != str(game.version):
                self.send(409, {"error": "game version %s, league is %d" % (v, game.version)})
                return False
            return True

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                return self.send(200, render_page(league.status()), "text/html; charset=utf-8")
            if u.path == "/favicon.ico":
                return self.send(204, b"", "image/x-icon")
            if u.path == "/status":
                return self.send(200, league.status())
            if not self.authorized():
                return
            if u.path == "/config":
                return self.send(200, league.config)
            if u.path == "/opponent":
                agent, role = q.get("agent", ""), q.get("role", "main")
                if not ID_RE.match(agent) or role not in ROLES:
                    return self.send(400, {"error": "bad agent or role"})
                return self.send(200, {"id": league.pick_opponent(agent, role, read_progress(game, q))})
            if u.path == "/match":
                ref = q.get("referee", "")
                return self.send(200, league.pick_match(ref if ID_RE.match(ref) else None))
            if u.path.startswith("/snapshot/"):
                sid = u.path[len("/snapshot/"):]
                path = league.snap_path(sid)
                if not ID_RE.match(sid) or not os.path.exists(path):
                    return self.send(404, {"error": "no such snapshot"})
                with open(path, "rb") as f:
                    data = f.read()
                # the checksum lets the client tell a download that went wrong from the real thing
                return self.send(200, data, "application/octet-stream",
                                 {"X-Sha256": hashlib.sha256(data).hexdigest()})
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
                # the sender hung up partway (a dropped Wi-Fi link): never keep half a snapshot
                return self.send(400, {"error": "upload cut short: got %d of %d bytes" % (len(data), n)})
            want = self.headers.get("X-Sha256")
            if want and hashlib.sha256(data).hexdigest() != want.strip().lower():
                return self.send(400, {"error": "upload damaged in transit (checksum doesn't match)"})
            if u.path == "/snapshot":
                agent, role, run = q.get("agent", ""), q.get("role", "main"), q.get("run", "")
                if not ID_RE.match(agent) or not RUN_RE.match(run) or role not in ROLES:
                    return self.send(400, {"error": "bad agent, run or role"})
                try:
                    sid = league.add_snapshot(agent, run, role, int(q.get("update", 0)),
                                              int(q.get("steps", 0)), data)
                except LeagueConflict as e:
                    return self.send(409, {"error": str(e)})
                return self.send(200, {"id": sid})
            if u.path == "/result":
                try:
                    r = json.loads(data)
                    args = (str(r["match_id"]), int(r["win_a"]), int(r["win_b"]), int(r["draw"]))
                except (ValueError, KeyError, TypeError):
                    return self.send(400, {"status": "invalid: unreadable report"})
                status = league.add_result(*args, str(r.get("referee", "?"))[:40], clean_by_size(r.get("by_size")))
                code = 410 if status == "unknown" else 400 if status.startswith("invalid") else 200
                return self.send(code, {"status": status})
            self.send(404, {"error": "unknown path"})

    return Handler


# ------------------------------------------------------------------ page ---
def ago(seconds):
    if seconds < 90:
        return "%ds ago" % seconds
    if seconds < 5400:
        return "%dm ago" % (seconds // 60)
    return "%dh ago" % (seconds // 3600)


def render_page(st):
    esc = html.escape
    cfg = st["config"]
    cols = st["columns"]

    def agent_row(a):
        p = a.get("progress") or {}
        fresh = a.get("fresh")
        steps = p.get("steps", a["steps"])
        role = esc(a["role"]) + (" <span class=muted>(%s)</span>" % esc(a["note"]) if a.get("note") else "")
        cells = "".join("<td%s>%s</td>" % (" class=num" if c["num"] else "", esc(v))
                        for c, v in zip(cols, a["cells"]))
        return ("<tr><td>%s</td><td>%s</td><td class=num>%s</td><td class=num>%s</td><td class=num>%s</td>"
                "%s<td class=muted>%s</td><td class=num>%s</td></tr>") % (
            esc(a["agent"]), role, "-" if a["rating"] is None else "%.0f" % a["rating"],
            "%.1fM" % (steps / 1e6), "%.1fk/s" % (p["sps"] / 1e3) if fresh and "sps" in p else "-",
            cells, esc(a.get("runs_on") or "-"), ago(a["seen_ago"]))

    everyone = sorted(st["agents"], key=lambda a: -(a["rating"] or 0))
    agents = [a for a in everyone if a["seen_ago"] < IDLE_AFTER]
    idle = [a for a in everyone if a["seen_ago"] >= IDLE_AFTER]
    rows = "".join(agent_row(a) for a in agents) or \
        "<tr><td class=muted colspan=%d>no trainers checked in recently</td></tr>" % (7 + len(cols))
    idle_rows = "".join(
        "<tr><td>%s</td><td>%s</td><td class=num>%s</td><td class=num>%.1fM</td>"
        "<td class=num>%d</td><td class=num>%s</td></tr>" % (
            esc(a["agent"]), esc(a["role"]), "-" if a["rating"] is None else "%.0f" % a["rating"],
            (a.get("progress") or {}).get("steps", a["steps"]) / 1e6, a["snapshots"],
            ago(a["seen_ago"])) for a in idle)
    idle_html = ("<h3>Retired / idle</h3><div class=muted>no word from these for over %d "
                 "minutes; their snapshots stay in the league as opponents</div>"
                 "<table class=idle><tr><th>agent</th><th>role</th><th class=num>Elo</th>"
                 "<th class=num>trained</th><th class=num>snaps</th><th class=num>last seen</th>"
                 "</tr>%s</table>" % (IDLE_AFTER // 60, idle_rows)) if idle else ""
    refs = "".join("<tr><td>%s</td><td class=num>%d</td><td class=num>%s</td><td class=muted>%s</td></tr>"
                   % (esc(r["name"]), r["matches"], ago(r["seen_ago"]), esc(r["last"]))
                   for r in st.get("referees", []))
    top = "".join("<tr><td>%s</td><td class=num>%.0f</td><td class=num>%d</td></tr>" %
                  (esc(t["id"]), t["rating"], t["games"]) for t in st["top"])
    events = "".join("<li>%s</li>" % esc(e) for e in st["events"]) or "<li>waiting...</li>"
    heads = "".join("<th%s>%s</th>" % (" class=num" if c["num"] else "", esc(c["heading"])) for c in cols)
    pills = ["%d snapshots" % st["snapshots"], "%d matches refereed" % st["matches"],
             "%d trainers active" % len(agents)] + list(st.get("pills", []))
    founder = cfg.get("init_source")
    bits = [st.get("subtitle") or "", "game version %d" % cfg["game_version"],
            "%s = 1000 Elo" % st["anchor_label"]]
    if founder:
        bits.append("founder: %s" % founder)
    bits.append("refreshes every 10s")
    title = esc("%s League" % st["title"])
    return """<!DOCTYPE html><html><head><meta charset=utf-8>
<meta http-equiv=refresh content=10><title>%s</title><style>
body{background:#0e1116;color:#e6e8eb;font:14px system-ui,sans-serif;margin:32px}
h1{margin:0 0 4px} h3{margin:24px 0 6px} .muted{color:#8b93a1}
table{border-collapse:collapse;margin:4px 0 12px}
td,th{padding:6px 12px;border-bottom:1px solid #222833;text-align:left;white-space:nowrap}
th{color:#8b93a1;font-weight:500} .num{text-align:right;font-variant-numeric:tabular-nums}
.grid{display:flex;gap:48px;flex-wrap:wrap} ul{padding-left:18px;color:#b9c0cc;margin:4px 0}
.idle td{color:#8b93a1}
.pill{display:inline-block;background:#1b2130;border-radius:6px;padding:4px 10px;margin:8px 8px 0 0}
</style></head><body><h1>%s</h1>
<div class=muted>%s</div>
<div>%s</div>
<h3>Trainers</h3>
<div class=muted>%s</div>
<table><tr><th>agent</th><th>role</th><th class=num>Elo</th><th class=num>trained</th>
<th class=num>speed</th>%s<th>runs on</th><th class=num>seen</th></tr>%s</table>
%s
<div class=grid>
<div><h3>Referees</h3><table><tr><th>referee</th><th class=num>matches</th>
<th class=num>seen</th><th>last result (win-draw-loss)</th></tr>%s</table></div>
<div><h3>Top snapshots</h3><table><tr><th>snapshot</th>
<th class=num>Elo</th><th class=num>games</th></tr>%s</table></div>
<div><h3>Recent activity</h3><ul>%s</ul></div></div></body></html>""" % (
        title, title, " &middot; ".join(esc(b) for b in bits if b),
        "".join("<span class=pill>%s</span>" % esc(x) for x in pills),
        esc(st.get("trainer_note") or ""), heads, rows, idle_html,
        refs or "<tr><td class=muted colspan=4>none yet</td></tr>", top, events)


# ----------------------------------------------------------------- serve ---
def keep_awake():
    """Ask Windows not to sleep while the league server runs (the screens may still turn off). Every
    trainer and referee depends on this server, so the computer sleeping would stall the whole league.
    Released automatically when the server exits. Does nothing on other systems."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    except Exception:
        return False


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return  # dropped connections are normal; don't print a traceback
        super().handle_error(request, client_address)


def start(game, folder, port, settings, init=None, host="0.0.0.0"):
    """Open (or create) the league and return (league, http server), not yet serving. For tests."""
    league = League(game, folder, settings, init)
    return league, QuietServer((host, port), make_handler(league))


def serve(game, folder="league", port=8765, settings=None, init=None):
    """Run the league server until Ctrl+C. `settings` and `init` only apply to a new league."""
    league, srv = start(game, folder, port, settings or {}, init)
    cfg = league.config
    print("%s league server on port %d (folder %s)" % (game.title, port, os.path.abspath(folder)))
    print("  %s%sgame version %d" % (game.subtitle(cfg), ", " if game.subtitle(cfg) else "", cfg["game_version"]))
    if cfg.get("init"):
        print("  founder: %s (%s): fresh trainers start from it" % (cfg["init"], cfg.get("init_source", "")))
    elif init:
        print("  (--init only applies to a new league; this one already exists)")
    print("  leaderboard: http://localhost:%d/   (Ctrl+C to stop)" % port)
    if keep_awake():
        print("  keeping this computer awake while the league runs (screens can still sleep)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")

"""
The referee loop: ask the league server for a match, play it, report the result, repeat. The league
server picks each pair (and keeps the Elo ratings); the referee just plays them, with the server's
seed so any match can be replayed. Stops cleanly when a STOP file appears in the game's folder.

A game repo's league_referee.py supplies how to load a brain and play one match:

    def play(brain_a, brain_b, match, config, args):
        ...  # match has a, b, seed and the game's own fields (LeagueGame.match)
        return win_a, draw, win_b, by_size   # by_size: {label: [w, d, l]} or None

    run(Referee("Soccer", load=load_actor, play=play, fixed={"scripted": "scripted"}), client_factory)
"""

import argparse
import os
import socket
import time
from collections import OrderedDict

from .client import LeagueError


class Referee:
    """`load(path)` turns a downloaded snapshot into a brain; `fixed` maps built-in opponent ids (no
    file) to what play() should get for them; `add_args(parser)` adds the game's own options and
    `setup(args, config)` runs once after connecting (threads, say)."""

    def __init__(self, title, load, play, fixed=None, add_args=None, setup=None, describe=None, cache=16):
        self.title, self.load, self.play = title, load, play
        self.fixed = dict(fixed or {})
        self.add_args, self.setup, self.describe, self.cache = add_args, setup, describe, cache


def report(client, match_id, win_a, win_b, draw, name, by_size=None):
    """Retry a few times: the server counts each match id once, so a retry after an unclear failure
    can't double-count."""
    for attempt in range(5):
        try:
            return client.result(match_id, win_a, win_b, draw, name, by_size)
        except LeagueError as e:
            if "410" in str(e):
                return "discarded (match expired or server restarted)"
            if "400" in str(e):
                return "rejected: %s" % e  # doesn't fit the assignment: a bug, retrying won't help
            print("league: couldn't report result (%s), retrying" % e, flush=True)
            time.sleep(10 * (attempt + 1))
    return "not reported"


def parse_args(ref, argv=None):
    p = argparse.ArgumentParser(description="%s league referee" % ref.title)
    p.add_argument("--server", required=True)
    p.add_argument("--token", required=True)
    p.add_argument("--name", default=socket.gethostname())
    if ref.add_args:
        ref.add_args(p)
    return p.parse_args(argv)


def run(ref, make_client, folder, argv=None, max_matches=None):
    """Referee until the STOP file appears in `folder` (or after max_matches, for tests).
    make_client(server, token) returns a LeagueClient."""
    a = parse_args(ref, argv)
    stop_file = os.path.join(folder, "STOP")
    client = make_client(a.server, a.token)
    cfg = client.config()
    if ref.setup:
        ref.setup(a, cfg)
    print("Referee %s for %s%s" % (a.name, client.url, (": " + ref.describe(cfg)) if ref.describe else ""),
          flush=True)

    brains = OrderedDict()  # small cache of loaded brains

    def brain(sid):
        if sid in ref.fixed:
            return ref.fixed[sid]
        if sid not in brains:
            brains[sid] = ref.load(client.download(sid))
            while len(brains) > ref.cache:
                brains.popitem(last=False)
        brains.move_to_end(sid)
        return brains[sid]

    done = 0
    while not os.path.exists(stop_file):
        if max_matches is not None and done >= max_matches:
            return done
        try:
            m = client.match(a.name)
            if not m:
                time.sleep(20)  # no snapshots yet
                continue
            ba, bb = brain(m["a"]), brain(m["b"])
        except LeagueError as e:
            print("league: %s, retrying in 30s" % e, flush=True)
            time.sleep(30)
            continue
        t0 = time.time()
        win_a, draw, win_b, by_size = ref.play(ba, bb, m, cfg, a)
        status = report(client, m["match_id"], win_a, win_b, draw, a.name, by_size)
        print("%s  %s vs %s: %d-%d-%d (%.0fs, %s)%s" %
              (time.strftime("%H:%M:%S"), m["a"], m["b"], win_a, draw, win_b, time.time() - t0, status,
               "".join("  %s %d-%d-%d" % (k, *v) for k, v in (by_size or {}).items())), flush=True)
        done += 1
    print("Found the STOP file: exiting.")
    return done

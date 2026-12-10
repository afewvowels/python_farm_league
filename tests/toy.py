"""
A toy game for testing the league end to end: a brain is a snapshot file holding one number (its
strength), and a match is coin flips weighted by strength, seeded by the server. "Sizes" are fake
groups like a real game's team sizes, so per-group reports are exercised too.
"""
import random

from farm_league.server import Column, LeagueGame, fmt, pct

VERSION = 3


class ToyLeague(LeagueGame):
    title = "Toy"
    version = VERSION
    anchor = "random"
    anchor_label = "coin flippers"
    progress_numbers = ("sps", "upd", "steps", "win", "warm")
    progress_words = ("device", "arch")
    trainer_note = "win = share of practice games won"
    PAIRS = 2

    def match(self, config):
        sizes = config["sizes"]
        per = 2 * self.PAIRS
        return {"games": per * len(sizes), "groups": {"%dv%d" % (k, k): per for k in sizes},
                "fields": {"sizes": sizes, "pairs": self.PAIRS}}

    def columns(self, config):
        return [Column("win", pct("win")), Column("updates", fmt("upd", "%d"))]

    def subtitle(self, config):
        return "sizes %s" % ",".join(map(str, config["sizes"]))

    def role_note(self, p):
        return "warm-up" if p.get("warm") else ""

    def pills(self, config, active):
        return ["%d warming up" % sum(1 for a in active if a["progress"].get("warm"))]

    def make_founder(self, path):
        with open(path, "rb") as f:
            return f.read()


def load(path):
    with open(path) as f:
        return float(f.read())


def play(a, b, m, config, args):
    """a's (wins, draws, losses) and per size; a brain is a strength (anchor: 1.0)."""
    total, by = [0, 0, 0], {}
    for k in m["sizes"]:
        rng = random.Random(m["seed"] * 10 + k)
        wdl = [0, 0, 0]
        for _ in range(2 * m["pairs"]):
            r = rng.random() * (a + b)
            wdl[0 if r < a * 0.9 else 1 if r < a * 0.9 + (a + b) * 0.1 else 2] += 1
        by["%dv%d" % (k, k)] = wdl
        total = [t + x for t, x in zip(total, wdl)]
    return total[0], total[1], total[2], by

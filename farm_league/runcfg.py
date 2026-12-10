"""
A run's settings, kept with the run so resuming plays the same game (standard library only, so it's
testable anywhere). From python_soccer_league's soccer/runcfg.py.

A game sorts its train.py options into three groups and keeps them in a RunConfig:
  GAME settings define what's being trained (team sizes, rewards, rollout, network). A resumed run
    keeps them; changing one on the command line is refused unless allow_changes says it's on
    purpose (a curriculum step, say), and then the change is recorded.
  TUNING settings (learning rate, entropy bonus, training wheels, ...) may change on resume when
    given explicitly; the change is recorded.
  FIXED settings (a subset of GAME, like the network's width) never change on resume.
Anything not given on the command line comes from the saved run.

explicit_options() tells which options were typed on the command line (parsing a second time with
every default suppressed), so a default never overrides a saved setting.
"""

import argparse


def fmt(v):
    return ",".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)


class RunConfig:
    def __init__(self, game, tuning, fixed=(), fixed_reason="that can't change on resume"):
        self.game, self.tuning, self.fixed = tuple(game), tuple(tuning), tuple(fixed)
        self.fixed_reason = fixed_reason
        bad = set(self.fixed) - set(self.game)
        if bad:
            raise ValueError("fixed settings must be game settings: %s" % ", ".join(sorted(bad)))

    @property
    def names(self):
        return self.game + self.tuning

    def from_args(self, args, convert=None):
        """The settings a fresh run would use, from parsed arguments. `convert` maps names to
        functions that normalize a value (e.g. "2,3" -> [2, 3])."""
        out = {k: getattr(args, k) for k in self.names}
        for k, f in (convert or {}).items():
            out[k] = f(out[k])
        return out

    def merge(self, saved, cli, explicit, allow_changes=False, update=0):
        """saved: the run's settings (or None for a new run). cli: from_args() of this command.
        explicit: names given on the command line. Returns (settings, changes, errors); changes are
        (name, old, new, update) tuples, errors are messages that should stop the run."""
        if not saved:
            return dict(cli), [], []
        out, changes, errors = dict(saved), [], []
        for k in self.names:
            if k not in saved:          # an older run without this setting: take the command's
                out[k] = cli[k]
                continue
            if k in explicit and cli[k] != saved[k]:
                if k in self.fixed:
                    errors.append("--%s is %s in this run, not %s, and %s. Start a new run (--name) instead."
                                  % (k.replace("_", "-"), fmt(saved[k]), fmt(cli[k]), self.fixed_reason))
                    continue
                if k in self.game and not allow_changes:
                    errors.append("--%s is %s in this run, not %s. Resuming keeps the run's settings; add "
                                  "--allow-changes to change it on purpose, or use a new --name."
                                  % (k.replace("_", "-"), fmt(saved[k]), fmt(cli[k])))
                    continue
                out[k] = cli[k]
                changes.append((k, saved[k], cli[k], update))
        return out, changes, errors


def explicit_options(make_parser, argv):
    """Names of the options given on the command line (not just defaults). make_parser() builds a
    fresh argparse parser (its defaults are suppressed here)."""
    bare = make_parser()
    for act in bare._actions:
        act.default = argparse.SUPPRESS
    return set(vars(bare.parse_args(argv)))


def wheel_scale(steps, start, end):
    """How much of a faded reward ("training wheels") is paid at this many agent-steps: 1 until
    `start`, then down to 0 at `end` (end <= 0: never fades)."""
    if end <= 0 or steps <= start:
        return 1.0
    if steps >= end or end <= start:
        return 0.0
    return 1.0 - (steps - start) / (end - start)

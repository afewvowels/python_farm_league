"""
runcfg: resuming keeps a run's game settings, takes explicit tuning changes (and records them),
refuses fixed ones, and fades the training wheels. Run: python tests/test_runcfg.py   (or pytest)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from farm_league.runcfg import RunConfig, explicit_options, fmt, wheel_scale  # noqa: E402

RC = RunConfig(game=("sizes", "hidden", "envs"), tuning=("lr", "ent"), fixed=("hidden",))


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", default="2,3")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--fresh", action="store_true")
    return p


def settings(argv):
    sizes = lambda t: sorted(int(x) for x in str(t).split(","))  # noqa: E731
    return RC.from_args(make_parser().parse_args(argv), {"sizes": sizes}), explicit_options(make_parser, argv)


def test_explicit():
    assert explicit_options(make_parser, []) == set()
    assert explicit_options(make_parser, ["--lr", "1e-3", "--fresh"]) == {"lr", "fresh"}


def test_new_run_and_plain_resume():
    saved, _ = settings(["--sizes", "2,3,4"])
    assert saved["sizes"] == [2, 3, 4]
    s, ch, err = RC.merge(None, saved, set())
    assert s == saved and not ch and not err
    cli, ex = settings([])  # defaults don't override the run's own settings
    s, ch, err = RC.merge(saved, cli, ex, update=10)
    assert s == saved and not ch and not err


def test_changes():
    saved, _ = settings(["--sizes", "2,3,4"])
    cli, ex = settings(["--lr", "1e-3"])
    s, ch, err = RC.merge(saved, cli, ex, update=10)
    assert s["lr"] == 1e-3 and ch == [("lr", 3e-4, 1e-3, 10)] and not err
    cli, ex = settings(["--sizes", "2"])
    s, ch, err = RC.merge(saved, cli, ex, update=10)
    assert s["sizes"] == [2, 3, 4] and err and "--allow-changes" in err[0]
    s, ch, err = RC.merge(saved, cli, ex, allow_changes=True, update=12)
    assert s["sizes"] == [2] and ch == [("sizes", [2, 3, 4], [2], 12)] and not err
    cli, ex = settings(["--hidden", "512"])
    s, ch, err = RC.merge(saved, cli, ex, allow_changes=True)
    assert s["hidden"] == 256 and err and "can't change" in err[0]


def test_older_runs_get_new_settings():
    saved, _ = settings([])
    del saved["ent"]
    cli, ex = settings([])
    s, ch, err = RC.merge(saved, cli, ex)
    assert s["ent"] == 0.01 and not ch and not err


def test_wheels_and_fmt():
    assert wheel_scale(10e6, 30e6, 60e6) == 1.0 and wheel_scale(45e6, 30e6, 60e6) == 0.5
    assert wheel_scale(70e6, 30e6, 60e6) == 0.0 and wheel_scale(99e9, 30e6, 0) == 1.0
    assert fmt([2, 3]) == "2,3" and fmt(0.5) == "0.5"
    try:
        RunConfig(game=("a",), tuning=("b",), fixed=("b",))
        assert False
    except ValueError:
        pass


TESTS = [test_explicit, test_new_run_and_plain_resume, test_changes, test_older_runs_get_new_settings,
         test_wheels_and_fmt]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok   " + t.__name__)
    print("all passed")

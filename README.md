# python_farm_league

A shared library for running a distributed learning server for league style games like capture the
flag and soccer. It's what [python_ctf_league](https://github.com/afewvowels/python_ctf_league) and
[python_soccer_league](https://github.com/afewvowels/python_soccer_league) have in common: the mini PC
farm, the league server and the referees. Each game keeps its own engine, training and evaluation,
and describes itself to the library in a few dozen lines.

| Module | What it does |
|---|---|
| `farm_league/farm.py` | `farm.py`: SSH to every machine, deploy, setup, benchmarks, collect logs, start/stop/update a league |
| `farm_league/server.py` | The league server: snapshots, practice opponents, referee matches, Elo, the web page |
| `farm_league/client.py` | What trainers and referees use to talk to the server |
| `farm_league/referee.py` | The referee loop (the game supplies how to play one match) |
| `farm_league/runcfg.py` | A run's settings kept with the run, so resuming trains the same game |
| `farm_league/onnxlite.py` | Read ONNX files with numpy only (Unity ML-Agents brains) |

Standard library only (onnxlite needs numpy), Python 3.8+.

## Using it from a game repo

Clone it next to the game repos:

    D:\github\python_farm_league
    D:\github\python_ctf_league
    D:\github\python_soccer_league

Then install it into each game's .venv on the desktop, "editable" (`-e`), so the venv points at this
folder and a `git pull` here takes effect right away with no reinstall:

    cd D:\github\python_soccer_league
    .venv\Scripts\activate
    pip install -e ..\python_farm_league

After that `import farm_league` works anywhere in that venv, like numpy. `pip show farm-league` shows
the version and where it points.

Without the install it still works: each game's package (`ctf/__init__.py`, `soccer/__init__.py`)
looks for a copy beside the game's files (that's how the mini PCs get it: `farm.py deploy` puts one in
every bundle), then the `FARM_LEAGUE_PATH` environment variable, then the sibling checkout. Copy that
`__init__.py` into a new game's package to get the same.

After pulling a change here, `python farm.py league update` in a game repo sends it to every machine
(same as a change to the game's own code).

### The three files a game writes

**farm.py** (see python_ctf_league's for an extra command):

```python
import soccer  # finds farm_league
from farm_league.farm import Project, main

PROJECT = Project(__file__, "Soccer",
                  new_league_keys=("sizes", "stall", "idle"),   # [league] keys for a NEW league
                  founder=True,                                 # [league] init = a brain to start from
                  host_flags={"arch": "--arch"},                # farm.ini machine key -> train.py option
                  collect_files=("log.csv", "scorecard.csv"))
if __name__ == "__main__":
    main(PROJECT)
```

**league_server.py**: a `LeagueGame` subclass, then `serve()`:

```python
class SoccerLeague(LeagueGame):
    title, version, anchor = "Soccer", GAME_VERSION, "scripted"   # anchor: built-in, fixed at 1000 Elo
    progress_numbers = ("sps", "upd", "steps", "goal")            # what trainers send for the page
    def match(self, config):       # one referee assignment
        return {"games": 16, "groups": {"2v2": 8, "3v3": 8}, "fields": {"sizes": [2, 3], "pairs": 4}}
    def columns(self, config):     # the game's columns on the page and in `farm.py league status`
        return [Column("goal", pct("goal"))]
    def make_founder(self, path):  # optional: bytes of a first snapshot made from a brain file
        ...
serve(SoccerLeague(), "league", 8765, {"sizes": [2, 3]}, init=None)
```

**league_referee.py**: how to load a brain and play one match:

```python
def play(brain_a, brain_b, match, config, args):
    return win_a, draw, win_b, {"2v2": [w, d, l], "3v3": [w, d, l]}   # or None without groups
referee.run(referee.Referee("Soccer", load=load_actor, play=play, fixed={"scripted": "scripted"}),
            lambda server, token: LeagueClient(server, token, cache_dir), here)
```

Trainers use `LeagueClient(url, token, cache_dir, GAME_VERSION, fixed=("scripted",))`: `config()`,
`opponent(agent, role, progress)`, `download(sid)`, `upload(path, agent, run, role, update, steps)`.

## Tests

    python tests/test_league.py    # server + client + referee over HTTP, with a toy game
    python tests/test_farm.py      # farm.ini, worker commands, the deploy bundle
    python tests/test_runcfg.py
    python -m pytest tests         # or all at once

None need numpy or torch. The games' own tests (`tests/test_league.py` in python_soccer_league) cover
their side.

## Versions

`farm_league.__version__` is in `farm_league/__init__.py`. The league's wire format (HTTP paths,
the `X-Game-Version` check, snapshot ids, result reports) hasn't changed from the two games' own
servers, so a mix of old and new trainers works within one game version.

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
| `farm_league/islands.py` | The island server: evolution runs where every machine is an island, migration between neighbors, checkpoints, the web page |
| `farm_league/client.py` | What trainers and referees use to talk to the league server (`LeagueClient`), and islands to the island server (`IslandClient`) |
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

## Island runs (evolution)

For games that evolve instead of playing matches (like
[python_forest_league](https://github.com/afewvowels/python_forest_league)): every machine with
`role = island` in farm.ini runs `evolve.py` as one island with its own population. Now and then an
island sends a few of its best (emigrants, as bytes the game packs) to the island server, and pulls
what its **neighbors** sent. Islands sit in a fixed order, so each one can get its own climate along
a gradient and ideas travel one step at a time (the stepping-stone model). The server also keeps each
island's last few checkpoints, so an island can resume on another machine.

**farm.py**: `kind="islands"`. The `league` commands work the same (new, start, update, stop, status).

```python
PROJECT = Project(__file__, "Forest", kind="islands", new_league_keys=("topology",))
```

The island order is this PC's `local_trainer` first, then farm.ini's `role = island` machines in file
order, unless `[league] islands = a,b,c` lists them. It's fixed when a run is created.

**island_server.py**: an `IslandGame` subclass, then `serve()`:

```python
class ForestIslands(IslandGame):
    title, version = "Forest", GAME_VERSION
    topology = "line"                                    # or "ring", or "all"
    progress_numbers = ("gen", "pop", "species", "best", "gps")
    def climate(self, position, count, config):          # sent to each island with its assignment
        t = position / max(1, count - 1)
        return {"t": t, "rain": 1.0 - 0.8 * t, "winter": t}
    def migration(self, config):                         # extra fields for every island
        return {"emigrants": 4, "every": 5}
    def columns(self, config):
        return [Column("species", fmt("species", "%d"))]
serve(ForestIslands(), args.dir, 8765, {"islands": args.islands.split(","), "topology": args.topology})
```

**evolve.py** is started as `evolve.py --name <island> --server <url> --token <token>` (plus
`--threads`, `--fresh`, `--device` when not cpu, and train_args). It uses `IslandClient`:

```python
c = IslandClient(server, token, "league_cache", GAME_VERSION)
a = c.island(name, {"gen": gen, "species": n})      # every generation: place, climate, neighbors
c.emigrate(name, gen, pack(best))                   # every few generations
for p in c.immigrants(name, since):                 # neighbors' packets, oldest first
    since = p["id"]; mix_in(unpack(p["data"]))
c.save_checkpoint(name, gen, pack(population))      # and on start: c.load_checkpoint(name)
```

The server keeps the last 12 packets per island and 3 checkpoints per island.

## Tests

    python tests/test_league.py    # server + client + referee over HTTP, with a toy game
    python tests/test_farm.py      # farm.ini, worker commands, the deploy bundle
    python tests/test_runcfg.py
    python tests/test_islands.py   # island server + IslandClient over HTTP, with a toy game
    python -m pytest tests         # or all at once

None need numpy or torch. The games' own tests (`tests/test_league.py` in python_soccer_league) cover
their side.

## Versions

`farm_league.__version__` is in `farm_league/__init__.py`. The league's wire format (HTTP paths,
the `X-Game-Version` check, snapshot ids, result reports) hasn't changed from the two games' own
servers, so a mix of old and new trainers works within one game version.

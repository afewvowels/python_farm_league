"""
python_farm_league: the shared pieces of Keith's mini PC farm leagues (python_ctf_league,
python_soccer_league, and whatever comes next).

    farm_league.farm      farm.py: SSH to every machine, deploy, setup, benchmarks, start/stop a league
    farm_league.server    the league server: snapshots, opponents, referee matches, Elo, the web page
    farm_league.islands   the island server: evolution runs where each machine is an island, with
                          migration between neighbors on a gradient, checkpoints and a web page
    farm_league.client    what trainers, referees and islands use to talk to the servers
    farm_league.referee   the referee loop (the game supplies how to play one match)
    farm_league.runcfg    a run's settings kept with the run, so resuming trains the same game
    farm_league.onnxlite  read ONNX files with numpy only (Unity ML-Agents brains, exports)

Standard library only, except onnxlite (numpy). A game repo finds this package one of three ways:
a copy beside its own files (farm.py deploy puts one there on every machine), FARM_LEAGUE_PATH,
or a sibling checkout (D:\\github\\python_farm_league next to D:\\github\\python_soccer_league).
"""

__version__ = "1.2.0"   # 1.1: LeagueGame.pfsp; 1.2: islands (kind="islands")

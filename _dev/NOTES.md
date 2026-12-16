# Dev notes

## Dec 10, 2026: first version (Claude)

**Why:** python_ctf_league and python_soccer_league had copy-pasted farm and league code (soccer's was
"ported from python_ctf_league" and had moved on: per-machine train_args, setup, GPU trainbench,
report validation, founders, matches.csv recovery). Keith asked for a shared library; name
python_farm_league.

**What came out (from soccer's newer versions):**
- `farm.py` -> `farm_league/farm.py`. Module globals became a `Project` (folder, title, the [league]
  keys for a new league, founder support, farm.ini keys mapped to train.py flags, files collect-logs
  fetches, extra commands, extra bundle skips). `make_bundle` adds the farm_league package itself, so
  the mini PCs never need a separate install. `league status` prints the game's columns from /status
  (cells are computed server-side), so farm.py knows nothing about any game.
- `league_server.py` -> `farm_league/server.py`. The game is a `LeagueGame`: title, version, anchor
  (random / scripted), progress keys, `match(config)` (games, optional per-group counts, fields sent
  to the referee), `columns`, `subtitle`, `role_note`, `pills`, `make_founder`. Report validation is
  soccer's, with "groups" in place of sizes (CTF has none). New: an older matches.csv (CTF's 10
  columns) is rewritten once with today's 12 columns instead of getting misaligned rows.
- `league_client.py` -> `farm_league/client.py` with game_version and the built-in opponents as
  arguments. `league_referee.py`'s loop -> `farm_league/referee.py` (the game passes load and play).
- `soccer/runcfg.py` merge logic -> `farm_league/runcfg.py` (`RunConfig(game, tuning, fixed)`),
  plus `explicit_options(make_parser, argv)`. Soccer keeps its lists, parse_sizes and LOG_COLUMNS.
- `onnxlite.py` (third copy: website, soccer) -> `farm_league/onnxlite.py`.

**Left in the games on purpose:** train.py (PPO loops differ a lot, and the board games planned next
would use search, not PPO), eval/scorecards (game-specific), tb_export (small), CTF's ctf_bench.

**Checked here:** library tests (19, no numpy/torch). Both games' tests pass on their
farm-league-lib branches. End-to-end on localhost for both games: league server + a real trainer
(uploads, opponents, progress) + a referee (matches accepted, Elo, page). A copy of Keith's real CTF
league (4096 snapshots, 61k matches, made by the old server) opens, plays and reports.
**Not checked:** SSH to real machines (farm.py's SSH code is unchanged apart from the Project
plumbing), Windows-side paths.

**Next ideas:** a game template (cookiecutter-style) for Hex / Tilt Four; tb_export with
game-supplied charts; a shared paired-match helper once a third game needs one.

## Dec 15, 2026: PFSP (1.1.0, Claude)

For soccer's game version 4. `LeagueGame.pfsp` (default False, so CTF is unchanged): a main trainer's
"anyone, any age" opponent draw (40% of draws) is weighted by (the snapshot's chance of beating the
trainer)^2 + 0.02, from Elo: the trainer's newest rated snapshot (1000 if none) against each
snapshot's rating. `League.pfsp_weights(agent, pool)`. Test: test_pfsp_weights. 20 tests pass.

## Dec 15, 2026: islands (1.2.0, Claude)

For python_forest_league (evolved plants competing for light; each mini PC is an island with its own
climate along a gradient, seeds migrate only to neighbors). Keith asked for an islands option here.

- **New `farm_league/islands.py`**: `IslandGame` (title, version, topology line/ring/all, `climate(position,
  count, config)`, `neighbors`, `migration`, `columns`, `subtitle`, `pills`, `climate_text`) and the island
  server. State: the fixed island order (or "open": islands added as they check in), per-island progress,
  emigrant packets (12 kept per island, older files deleted), checkpoints (3 per island). HTTP: GET /, /status,
  /config, /island (check-in with p_ numbers, returns the assignment), /immigrants?since=, /packet/<id>,
  /checkpoint/<name>; POST /emigrants, /checkpoint. Same token, X-Game-Version and X-Sha256 rules as the league.
  Reuses server.py's Column/fmt/pct, QuietServer, keep_awake, ago.
- **client.py**: `IslandClient(LeagueClient)`: island(), emigrate(), immigrants() (skips a packet pruned
  between listing and download), save_checkpoint(), load_checkpoint().
- **farm.py**: `Project(kind="islands")` (also `server_script`, `worker_script`, defaulting to
  island_server.py / evolve.py; league projects keep league_server.py / train.py). New role `island`.
  `worker_args` for islands: `evolve.py --name N --server S --token T` (+ --device when not cpu, train_args,
  --fresh, --threads). `league new` passes `--islands` from `island_order()`: [league] islands, or else
  local_trainer then farm.ini's island machines in order. Worker/server process patterns now come from the
  project (`worker_pattern_linux/win`, `server_pattern`), so the league games are unchanged.
  `league status` prints an islands table when the server says kind = islands.
- **Tests**: tests/test_islands.py (7, over HTTP with a toy game), test_farm.py's test_islands_project.
  All suites pass here (Python 3.10, Linux).
- **Not checked**: a real island run on the farm (no forest game yet), Windows-side process patterns for
  evolve.py (same code path as train.py's).

# Triforce: a deep learning agent for The Legend of Zelda (NES)

Triforce trains reinforcement learning agents to play *The Legend of Zelda* on the NES, from the start of the game to
Ganon and Zelda, on two routes through the first quest:

- **`d3first`, the main route (2.0.0.0; the owner's corrected order since round 36)**, the speedrunners' order: the
  wood sword until the magic sword, Dungeons 3, 4, 1, 2, 5, 7, the magic sword under a gravestone, Dungeons 6, 8
  and 9, by screen scrolls, recorder warps, two dock warps (the recorder played in the water beside a raft dock: the
  whirlwind carries Link over the dock and the game sets him down on a screen it never meant to, 0x55 to the meat
  under the Armos, 0x3f into the graveyard), the heart containers of heart rock, the ladder and the raft
  (`docs/routes/d3first.md`). The models play it from console power on to the end of the game.
- **`d2first`**, the first route: Dungeon 2, the white sword, Dungeons 1, 3 and 4, the mountain (two heart
  containers, 100 rupees, the Lost Hills), Dungeon 5, the whirlwind, two shops and a pond to Dungeon 7, the magic
  sword, Dungeons 6, 8 and 9 (`docs/routes/d2first.md`), with a few detours (the bow, the red candle, the red ring,
  the silver arrow).

Most rooms are on both routes and are played by the same models; where `d3first`'s wood sword or a room of its own
needed it, a family has a second run for that route's part (before the magic sword).

![Six runs by the trained models, played back with play-zelda.py](docs/images/play-zelda.png)

## How it works

- **No pixels.** The networks never see the screen. Every observation is built from the game's RAM: Link, the
  enemies, projectiles and items, the room's tiles, and a pointer to the current objective.
- **One model per kind of room.** There are 34 specialist PPO models, grouped by the enemies they face (Goriyas,
  Darknuts, the Moldorm, each boss, and so on). A runner follows a fixed route through the game and hands each
  room to its specialist.
- **Actions that mean something.** Each action is a short move (eight directions), a sword swing, an item, or a
  speedrunner's clip (the screen wrap, a clip into a block, a ladder clip over water), and the agent only acts when
  the game would actually listen. The action mask offers only what the game would really do at that moment, so the
  model never wastes a step on a sword swing the game would ignore. Every action is played with the controller
  alone, as a player would press it.
- **A fast emulator in Rust.** The NES emulator (`crates/zcore`, cut down from TetaNES), the game model, the
  environments and the policy's forward pass are all Rust. Python handles PPO training, evaluation and the tools,
  and talks to the game through the `triforce._native` extension module.

## How well it plays

**`d3first`** (2.0.0.7, the owner's corrected order and his bomb rules: on this route a bomb is a weapon only in
dungeon rooms the route must clear, and the 10th kill's bomb anywhere; 0:0x2d's bomb-wall rupee cave left out;
`docs/experiments/round36.md` "The corrected route", `round37.md` "The owner's bomb rules", `round38.md` "0x2d
dropped"; nothing retrained: 2.0.0.3's 51 networks): a golden path (games race from triforce to triforce, each
segment's first winner continuing, stitched into one replay) from console power on, the models alone, reaches the
ending; three of three races did, in 325 runs together (160,248 frames for the corpus's: about 45 minutes of game,
two wall bombs and one key cheated). No bombs are handed
over: a wall the route must bomb when Link has none is still given one and counted. Single runs are the hard part:
the wood sword makes Dungeons 3, 4, 5 and 7 hard, and two of the new legs lose most runs. Of 1,000 runs started at
each dungeon's entrance (300 for Dungeons 1, 8 and 9), models alone, in the route's order:

| Dungeon (route order) | 3 | 4 | 1 | 2 | 5 | 7 | 6 | 8 | 9 (to the ending) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Link's heart containers there | 3 | 4 | 5 | 7 | 8 | 9 | 13 | 13 | 15 |
| Its triforce taken | 23.2% | 18.5% | 93.3% | 99.8% | 31.2% | 13.1% | 36.4% | 40.0% | 51.3% |

Dungeon 5 now gets the bombs of the legs before it (8 at the median; it was 7.0% in 2.0.0.3's order with 2);
Dungeon 7 is played at 9 containers with the wood sword and usually 2 bombs (42.3% in the old order at 11 with a
bag of 8). Most legs between the dungeons are 99-100%; three are not: Level 5 to Level 7 through the recorder, the
raft and the dock warp at 0x55 **78.9%** (the engine plays the warp; its Zora and Octoroks cost 85 runs a 1000),
Level 7 to Level 6 by the world wrap, 0x2f's heart, the dock warp at 0x3f and the magic sword **22.4%** (the
Lynels of 0x50 and 0x60 send Link back the old route's way), and out of Level 6 to Level 8 **32.0%** (the Lynel
network walks back into Level 6). From the start, 23.5% of single runs take the Dungeon 3 triforce, 4.5% Dungeon
4's, 3.8% Dungeon 1's, 3.0% Dungeon 2's, 6 of 1000 Dungeon 5's and 1 Dungeon 7's; none ends the game yet. In
2.0.0.3's order one single run of 1000 did (`corpus/replays/single-run-d3first-old-order-51-networks.tfreplay`).

**`d2first`**: out of 1,000 runs from the start of the game with the 2.0.0.0 team (round 33's Wizzrobe, Vire and
Like-Like models on 1.9.0.1's team; act mode `temperature:0.5+relax:16`, the speedrunners' clips allowed;
`docs/experiments/round33.md` "The landing"):

| Link reaches | 2.0.0.0 | Rounds 30-31 | Round 29 | Round 27 | Round 26 | Round 25 |
|---|---:|---:|---:|---:|---:|---:|
| Dungeon 1 (after Dungeon 2 and the white sword) | 85% | 85% | 82% | 76% | 75% | 84% |
| Dungeon 3 | 74% | 74% | 73% | 64% | 65% | 74% |
| The Dungeon 3 triforce | 62% | 62% | 59% | 50% | 50% | 57% |
| The Dungeon 4 triforce | 60% | 56% | 54% | 44% | 44% | 51% |
| Dungeon 5 | 60% | 56% | 54% | 44% | 44% | 51% |
| The Dungeon 5 triforce | 35% | 30% | 26% | 23% | 22% | 20% (the end of round 25's route) |
| Dungeon 7 | 34% | 30% | 26% | 23% | 22% | |
| The Dungeon 7 triforce | 13.1% | 12.5% | 9.1% | 6.1% | 6.7% (the end of round 26's route) | |
| Dungeon 6 | 13.1% | 12.5% | 9.0% | 6.0% | | |
| The Dungeon 6 triforce | 4.0% | 3.0% | 1.7% | 1.1% (the end of round 27's route) | | |
| The Dungeon 8 triforce | 1.2% | 1.3% | 0.4% | | | |
| Dungeon 9 | 1.2% | 1.3% | 0.4% | | | |
| The end of the game | **4 of 1,000** | 0 of 1,000 | 0 of 1,000 | | | |

Since round 26 the route runs on from the Dungeon 5 triforce through the whirlwind, two shops and a pond to Dungeon
7 and its triforce. Of 1,000 runs started at Dungeon 7's entrance, 40% take its triforce; its six Blue Goriyas in
one room (7:0x1b) are what loses most of the rest. Dungeon 2 lost eight points since round 25, all in its two Goriya
rooms (the Goriya model was retrained for Dungeon 7), which is why the early rows fell. With the planner switched
on (an act mode that tries each action in the emulator before playing it, on random numbers of its own, and takes
another if Link is hit; `docs/experiments/round25.md` §12), 85% of runs from the start reach the Dungeon 7 triforce;
the models alone are the number the training is judged by. Clips off (the no-clip way) is no longer measured (the
owner, Nov 18).

Round 27 runs the route on from the Dungeon 7 triforce to the magic sword and Dungeon 6 (`docs/routes/d6.md` §15):
of 1,000 runs started at Dungeon 6's entrance, 30% take its triforce, and its two Wizzrobe block rooms (6:0x38 and
6:0x3a) are what loses most of the rest; from the start, 1.1% of runs take all seven pieces. The earlier rows match
round 26's within noise (the same seeds, paired). With the planner on, 38% of 300 runs from the start reach the
Dungeon 6 triforce (`docs/experiments/round27.md` §14).

Rounds 28 and 29 run the route on to the end of the game: a burned tree to Dungeon 8, the leg to Dungeon 9, the red
ring and the silver arrow, Ganon and Zelda's room. Of 1,000 runs started at Dungeon 8's entrance, 25% take its
triforce; of 1,000 started at Dungeon 9's entrance, 31% end the game. One team now plays the whole route, and every
earlier row is as good as round 27's or better (the same seeds, paired). From the start the models alone reach
Dungeon 9 in 4 runs of 1,000 and end the game in none: each dungeon is entered with fewer hearts than its own
segment starts with, and Dungeon 5's 5:0x05 is the first loss. With the planner on, 89 of 300 runs (30%) play from
the start of the game to the ending (`docs/experiments/round29.md` §20).

Rounds 30 and 31 (1.9.0.1) retrain the families that lose the most runs at the hearts the route brings (Dungeon 5's
and Dungeon 8's Darknuts, Manhandla, the Gibdos, Dungeon 7's Goriyas, the Wizzrobes, Patra, a Lynel) and play the
owner's eight changes to the route (Dungeon 1 entered twice so its locked door is open, a bombed wall instead of two
key rooms; a key taken in Dungeon 6 and one left in Dungeon 8; a new way through Dungeon 9). Every row from the start
is as good or better; from their entrances Dungeon 7's triforce is taken in 57% of runs (47%) and Dungeon 8's in 36%
(25%). Dungeon 9's new room 9:0x56 is not yet learned (two runs in three stop there): from Dungeon 9's entrance 14%
end the game (31% before), and with the planner on 27 of 300 runs from the start (9%).

Every round of training is written up in `docs/experiments/` (start with the newest `round*.md`), and
`docs/experiments/backlog.md` has what's next.

## Getting started

Needs Linux, Python 3.12 and stable Rust (`rust-toolchain.toml`).

```bash
uv venv --python 3.12 .venv
uv sync --locked --inexact --no-install-project --extra dev      # exactly uv.lock's libraries
uv pip install --python .venv/bin/python 'maturin>=1.9,<2'
.venv/bin/maturin develop --release                              # builds and installs triforce with triforce._native; again after Rust changes (agents: triforce job build)
(cd video/py && VIRTUAL_ENV=$PWD/../../.venv ../../.venv/bin/maturin develop --release)   # the video's module trivideo (zelda-map's room pictures, video/)
```

Every checkout runs the libraries `uv.lock` names: another torch or numpy gives probabilities that differ in their last
bits, so runs of two checkouts would not compare. `triforce job setup` installs them the same way and refuses a start
whose lock is behind its `pyproject.toml` (`--frozen-lock` installs an old version's as it stands); `triforce job
doctor` and every job start say when a venv is not the lock's, and a run's manifest records what it ran on
(`libraries`). To take a newer one: `uv lock --upgrade-package torch==X`, commit the lock, then the `uv sync` line above
in each checkout no job runs from.

`triforce job build` (and `job setup`, `job test --build`) builds both modules and stamps each with the sources it was
built from (`triforce/build.py`); a module built by hand has no stamp. The queued tools refuse a stale
`triforce._native`; `trivideo` says so on stderr when it is imported, and every job start notes it (`video-stale`).
It then builds the `tf` tool (`target/release/tf`, `--features zelda/zcore`), which the disassembly's C proof runs.

The ROM isn't included. Put an uncompressed *Legend of Zelda (U)* ROM at `roms/zelda.nes` or point
`$TRIFORCE_ROM` at it. The ROM payload (after the 16-byte iNES header) must have SHA-1
`a12d74c73a0481599a5d832361d168f4737bbcf6`. ROM-dependent tests fail without it; `TRIFORCE_ALLOW_NO_ROM=1` makes
them skip instead (both suites).

Trained models aren't checked in either (they're too big), so watching the agent means training a team first:
`scripts/train_round.py` trains and evaluates every specialist, `triforce promote` picks the models to use, and
`play-zelda.py` shows their runs.

## Finding your way around

- Working on the repo (people or agents): `AGENTS.md` (standing rules, workflow, how to resume), then the newest
  `docs/experiments/round*.md` and `docs/experiments/backlog.md`.
- Design and status: `docs/architecture.md` (modules and contracts), `docs/decisions.md` (departures from
  the design), `docs/progress.md` (Phase 0–2 status, historical), `docs/performance.md` (training throughput: benchmarks,
  profiles, `scripts/train_bench.sh` / `scripts/profile_train.sh`), `docs/units.md` (what plays a frame: Zelda's own
  code as generated Rust inside zcore), `docs/rust-actor.md` (the agent acting in
  Rust: rollouts, plays, replay files).
- Game knowledge: `docs/ram-catalog.md` (RAM features), `docs/routes/d3first.md` and `docs/routes/d2first.md` (the
  two routes; `docs/route.md` is the old milestone1 route),
  `docs/specialists.md` (room families), `triforce/game.yaml` (room graph with `specialist:` tags),
  `triforce/routes.yaml` (route data).
- Data: start states in `triforce/states/` (`TFZSTATE` files, `$TRIFORCE_STATES_DIR` overrides), curriculum
  trajectories in `trajectories/<specialist>/<state>/`, checkpoints in `models/` (`$TRIFORCE_MODELS_DIR`), emulator
  test movies in `corpus/`.

## Commands

```bash
cargo test --profile release-tests --workspace --features zelda/zcore --exclude video-render --exclude video-py  # Rust tests ("Testing")
.venv/bin/python -m pytest -q -n 8 tests                       # Python tests (~1 min in 8 processes; 7 in one)
.venv/bin/python -m pytest -q -m e2e                           # only the end-to-end tests (untrained nets, seconds)
.venv/bin/python -m triforce.play --state 1_44w_0               # load a savestate and look at the room
.venv/bin/python -m triforce.play "MOVE E 16" "SWORD E"         # act; the session persists between calls
.venv/bin/python -m triforce.train --specialist ow-start --parallel 8 --iterations 100
.venv/bin/python -m triforce.evaluate --specialist ow-start      # promoted model on its own rooms
.venv/bin/python -m triforce.explore --specialist ow-zora --parallel 16   # Go-Explore: trajectories/ow-zora
.venv/bin/python -m triforce.train --specialist ow-zora --parallel 16   # curriculum: on in ow-zora.yaml
.venv/bin/python scripts/train_round.py --round round1          # train + evaluate every specialist (promotes only with --promote)
uv run training-gui.py                                          # live monitor: every job of the machine's job queue (triforce job, any worktree), else the newest logs/ folder; also serves http://<host>:22222/
uv run training-gui.py --web-only                               # only the web view, no window (no display needed, e.g. over SSH)
.venv/bin/python play-zelda.py 4x3                               # watch replays of the promoted models' runs on the main route (d3first) as they are simulated: the best so far (keys b w k d r g: best/success/stuck/died/random/golden; n next; s sound, click a cell to hear it; u/+/-/p; c clips off/on; --controller, --act argmax|sample|model, --power-on, --stop-at, --clips on|off)
.venv/bin/python play-zelda.py 4x3 --route d2first               # the same on the first route
.venv/bin/python play-zelda.py 3x2 --live                        # the top left cell is a live game: c turns clips off (and on) for the rest of that run, the route re-plans from where Link stands
.venv/bin/python play-zelda.py 2x3 runs/replays                  # or a folder of replay files, round and round (one FILE.tfreplay: on loop)
.venv/bin/python play-zelda.py 1x1 run.tfreplay --thoughts       # over the picture: what the replay says the agent was steered to (objective, targets), could do (the mask) and chose (network, action, probability, danger)
.venv/bin/python scripts/replay_slicer.py RUNS/ --out slices --wins-only --rooms 5 --bosses aquamentus,dodongo   # (a queue job) room visits cut out of whole runs, stripped to what watching needs, each verified: rooms/<room>/v<N>/, bosses/<boss>/, families/<family>/ (--families, --visits SEED:ROOM:vN, --speed slowest|slow|fastest|all, --top N, --seeds, --parallel N; --compile: a run's visits back to back, joined by savestate loads); play-zelda.py plays a folder of them
.venv/bin/python play-zelda.py 1x1 corpus/replays/golden-d3first-single-network.tfreplay   # ONE network in every slot beating the game by a golden path on d3first, from power on (golden-d3first-51-networks: the 51 specialists'; golden-d2first-34-networks: d2first's; single-run-d3first-old-order-51-networks: one unbroken run on 2.0.0.3's order)
uv run emu-zelda.py 5 05 --bombs 0                              # play a room yourself (Dungeon 5's 0x05; level o = overworld) from d3first's start state, PS5 controller or keyboard; DONE on leaving the room or dying; square/S saves a replay to ~/triforce-review/played/ (paused or DONE); L1/F5 saves the machine state there; triangle/R1 start over; -/+ the rate (--entry, --visit, --chain, --route, --hearts, --keys, --rupees, --item bombs|boomerang|..., --enemies N, --seed, --invincible, --bombs infinite, --no-sound, --scale; --help for the keys)
uv run emu-zelda.py --reset 120 --invincible --bombs infinite   # the whole game yourself from console power on (--name NAME, LINK by default, ZELDA the second quest; --reset [DELAY]: RESET after the game starts, DELAY frames on the file-select screen; --keys/--rupees N|infinite); DONE at the ending (Link touches Zelda); replays start_<name>[_reset<delay>]..._<time>.tfreplay
.venv/bin/python scripts/owner_takes.py add NAME...           # (a queue job) file the takes the owner names (file names under ~/triforce-review/ or paths; all or none) into replays/owner/<room>/ under his names: verify, archive, rewrite replays/owner/INDEX.md (sync: nothing new, archive and index only)
triforce solved check                                           # triforce/solved_rooms.yaml: every entry on its route, every take named verifies and scores as solved (list: the entries)
triforce solved compare NEW_REPLAYS,NEW.jsonl OLD_REPLAYS --label new --label old   # (a queue job) whether each team plays the solved rooms the solved way: a table a team, then side by side (--json OUT)
.venv/bin/python scripts/solved_phases.py 5x47-S --seeds 3000  # (a queue job, on a checkout with the round-43 load rule) a solved room's scripted ways over thousands of phases in the route's layout
.venv/bin/python create-video.py wins.mp4 2x3 runs/wins --sound  # film replays on a grid into a video (needs ffmpeg; 1x1 by default; --sound: the middle cell's, else the top left one's; --no-music, --no-sound-effects, --no-heart-beep; --split-audio: music and effects as two audio tracks; --controller; --thoughts)
.venv/bin/python zelda-headless.py runs/wins 3 --wins-only       # no window: play until 3 runs won, keep them as replays (--deaths-only, --stuck-only, --power-on, --stop-at step:N, --clips off, --route d2first)
.venv/bin/python zelda-headless.py runs/golden 1 --golden --power-on   # the golden path on d3first: games race triforce to triforce from each winner's state, stitched into one replay (--route d2first for the other)
.venv/bin/python zelda-map.py                                   # room map + per-room stats by scope: game-start, segment, room only; clips both/on/off (--stats FILE, --route d2first)
.venv/bin/python -m triforce.run --seed 1                      # --render (window) or --video out.mp4 (ffmpeg)
.venv/bin/python -m triforce.entry_states build --chains 0,1,2  # regenerate d2first's start states into target/entry-states/<ts> (start/build/path/install/audit)
.venv/bin/python -m triforce.entry_states walk --route d3first  # d3first's: one state per door, one real walk from power on (round 44; the record triforce/states/d3first_walk.json)
.venv/bin/python -m triforce.entry_states install target/entry-states/<ts>   # then copy the finished build into triforce/states
.venv/bin/python -m triforce.entry_states idle                  # regenerate the power-on idle states (triforce/states/power_on) after a state-format or emulator change
triforce promote <specialist> <run-id>
triforce --models-dir models convert-model --promoted --out target/converted-models   # widen 1.5.0 runs to schema 6's observation (copies; RUN_DIR... for single runs)
triforce eval-chain --runs 20                                   # 7 games at once a processor thread at most (--parallel N); route d3first (the main route; --route d2first for the other); writes runs/eval-chain-<yymmdd-HHMMSS>.jsonl + .meta.json
triforce eval-chain --from 4_71s_0 --runs 20 --clips off       # every run with clips off (the plain way through every stretch); --clips-off-from 4:0x31 turns them off on the way
triforce eval-chain --runs 20 --power-on --stop-at step:24   # from console power on (seed k idles 4k frames: one frame rule a seed) to the overworld with Dungeon 3's triforce (d2first's step 24: Dungeon 2's)
triforce eval-chain --runs 20 --replays runs/replays   # also record every run as runs/replays/<seed>-<ending>.tfreplay (its decisions, targets and masks; --streams rewards,keyframes)
triforce eval-batch r71-1k --chains r71-1k --runs 1000 --act model   # the fourteen chain segments (full, d2, post-d2, d1, post-d1, d3, post-d3, d4, post-d4, d5, post-d5, d7, post-d7, d6) as one batch (one log folder, a GUI bar each) into target/r56-chains/r71-1k-*.jsonl, then yardstick + room-stats
triforce eval-batch r71-families --families all --acts sample,argmax --jobs 4   # every family's promoted run in both act modes, 4 side by side
triforce eval-batch r71-check --chain 'd3: --from 3_7cs_0 --runs 200' --evaluate 'darknut: --specialist darknut --act argmax'   # a mixed batch (rerun: skips what is done)
triforce room-stats r70-1k                                     # per-room stats by scope (game-start, segments, room only) of target/r56-chains/r70-1k-*.jsonl -> r70-1k-room-stats.json
triforce room-stats r72-1k --noclips                           # with r72-1k-noclips-*.jsonl (CLIPS=off TAG=r72-1k-noclips r56_chains.sh): by_clips per room -> r72-1k-both-room-stats.json
cargo run --release -p triforce-tools --bin tf -- replay verify runs/replays/*.tfreplay   # replay them on the emulator alone (replay info FILE prints one)
cargo run --release -p triforce-tools --bin tf -- replay clip runs/replays --room 7:1b --playable --out runs/7x1b   # each visit to Dungeon 7's 0x1b as a replay of its own, <stem>_7x1b_v<N>.tfreplay, only the frames in mode 5 (--visit N; 0:77 an overworld room, 0:77:cave its cave)
cargo run --release -p triforce-tools --bin tf -- --help        # movies, zcore goldens/self-diff, trace, corpus, bench
```

Training GUI charts use the plotted history, each run's first 10 iterations always left out. Success ranges use
10-percentage-point bands and ticks, enclosing every displayed success series and the early-stop/eval reference
lines; any value below 25% restores the full 0–100% range. Health change encloses both real and total series with
±0.2 hearts of padding; the "no change" reference appears only when zero is within that range.

The training GUI also serves a read-only web view of what runs now, for a phone or another machine:
`http://<host>:22222/` (`--web-port N`; `--web-host HOST`, default `0.0.0.0`, every interface: anyone on the network
can watch; `--no-web` turns it off, `--web-only` runs it without a window or display). No picking: one card per
training run, evaluation and eval-chain, what runs now on top (the newest start first; a run that starts pushes the
others down), the runs that just ended below (the newest end first), with the window's row and detail tabs (bar,
steps or episodes, speed, elapsed, time left, success, the charts, a family's rooms, the evaluation, the last 15
console lines), one
line per live plan with its progress and queue, and the machine line. A run that ends stays 60 seconds with its
final figures. The page asks for `/api/state` (JSON) every second; nothing else is served. The web view is on unless
`--no-web` is given; a taken port (a second training-gui) is an error: one line and exit 1 (`--web-port N` for
another port).

Each running job's card (window and web view) shows at its top right what it costs the machine, sampled every 3
seconds by the GUI alone (`triforce/jobload.py`; a job is never asked anything), e.g. `CPU 13.4 cores (67%) · load
21.8 · waiting 38%`; when the card is narrow this text alone is cut (the waiting share first, then the load, then
the CPU's share), never anything else on the card:

- **CPU**: the cores the job uses now, its systemd unit's cgroup's `cpu.stat` `usage_usec` between two samples, and
  that as a share of the machine's 20 threads.
- **load**: what the job adds to the load average (the kernel keeps none per job): its threads that are runnable
  (running or waiting for a CPU, state R in `/proc`), smoothed over a minute as the kernel smooths its own 1-minute
  load average (the kernel's also counts threads waiting on the disk, state D).
- **waiting**: the share of the last 10 seconds in which some of its threads were ready to run and got no CPU (its
  cgroup's `cpu.pressure`, `some avg10`): a starved job, which its cores alone do not show.

An ended job shows its CPU time in all and its mean cores over its run. Over the list, under the queue's line:
`LOAD jobs: 31.2 cores · load 33.0 · machine: 19.4 of 20 cores · load 35.1 · outside the queue: 1.8 cores · load
2.1`, the outside part in the warning colour while more than 3 cores have been busy outside the queue for a minute
(a job that skipped it), with the busiest process there named (and in the tooltip); a job that just ended still
counts in the jobs' load as it fades from the kernel's 1-minute average. A job started without
`--detach` has no unit of its own: it is followed by its wrapper's process tree (no waiting share, no total at its
end). Every rate the GUI prints is a number of one or more (the owner, Nov 25): `4.5 tests/s`, else the time one
takes, `4.0 s/test`, `2.5 min/chain`; a training's steps a second stay `steps/s`.

Evaluations go through `triforce eval-batch NAME` (`triforce/eval_batch.py`): one log folder, every evaluation
listed up front, shown in the training GUI as one group named NAME with a progress bar per evaluation; its Eval tab
gives each outcome its share (`108× (10.8%)` of a chain's runs or of a family evaluation's episodes).

The machine's job queue (the owner, Nov 23; one line with a priority number since Dec 26): everything heavier than a few
seconds on one core runs through `triforce job`, from any checkout. All of it: `docs/job-queue.md`.

```bash
triforce job run --agent A --task T --subtask S --desc "one sentence" [--priority N] [--timeout 40m] [--vram 6G] -- COMMAND...
triforce job golden --agent A --task T --timeout 10m [-- racer options]  # zelda-headless.py --golden --power-on --clips on --act model --parallel 16
triforce job build --agent A --task T                                    # maturin develop --release, the native module then trivideo, each stamped
triforce job test SUITE... --agent A --task T [--build]                 # python, asm, check, rust or all, side by side (--build: build first, one entry)
triforce job setup BRANCH [--from main] [--frozen-lock]                  # worktree ../triforce-<branch>: links, venv (uv.lock's libraries), build
triforce job list [--calibration]                                        # the slots, the load, the card; what runs, what waits and why, what ended
triforce job priority ID N --agent A                                     # another number for a waiting job
triforce job history [--since 24h] [--waits]                             # every job that ended; how long each number waited
triforce job progress DONE [TOTAL] --unit U                              # progress from a shell script running as a job
```

Each verb blocks until the work is done; output and exit code are the command's, and SIGTERM or Ctrl-C stops the job.
The lowest number starts first, then who came first: 0 needed now (the lead and the owner), 1 short and somebody waits
for it (builds and suites), 2 the default, 3 and more when there is room. A job starts when a slot is open (they open by
the load average) and its graphics memory fits (19 GB for all jobs together); a training without `--vram` or a record of
its memory is refused with how to measure it. The numbers are the owner's file, `~/.local/state/triforce/queues.yaml`.
Every job has the share of the processor any program has (a 3 and more a tenth); the owner's player raises itself. The tools
(`triforce train|evaluate|eval-chain|eval-batch|select-checkpoint`, `train_round.py`, `full_runs.py`, the lab's
train, record and bench, every script that plays, trains or crunches) refuse to run outside a job unless a terminal
is attached, so the commands under "Commands" work as typed at a shell. The queue is one SQLite database
(`~/.local/state/triforce/queue.db`) with a kernel lock a job and no server; the training GUI and `triforce job list`
read it. Exempt: `play-zelda.py`, `emu-zelda.py`, `zelda-map.py`, `training-gui.py` and what finishes in seconds.

Each retrain's run plan (`docs/run-plan.md`): its phases in order, the work items in each, who owns them, what each
waits for and the queue jobs doing them, in `~/.local/state/triforce/plan.db` beside the queue. Written only with
main's CLI (`~/git/triforce/.venv/bin/triforce plan ...`), always with `--agent NAME`; items typed as `57` or a key:

```
triforce plan new VERSION --agent A                      # the template's eleven phases (--template none: empty)
triforce plan show [--all] | ready | who | mine --agent A  # where the retrain stands; what can start; who does what
triforce plan blockers ITEM | --phase P                  # what blocks it, as a tree, and what can move now
triforce plan path ITEM | --phase P                      # the long pole, its time, its head and the last leg
triforce plan item ITEM | history [--since 24h]          # one item in full; the history
triforce plan add PHASE "title" --agent A [--after ITEM...] [--estimate 3h] [--manual]
triforce plan start|stop|done|cancel|reopen-item|block|unblock|depend|note|link|ack ITEM ... --agent A
triforce plan phase add|edit|move|gate|remove KEY ... --agent A
triforce plan export [--check]                           # into the version's retrospective document (in git)
triforce plan backup                                     # a full copy to /backup/triforce/plan/
triforce job run|golden ... --item ITEM                  # the job linked to the item when it joins the queue
```

An item linked to jobs checks itself off when they complete (exit 0), unless `--manual`; a failed job shows it
blocked until answered (`ack`, or a relaunch with `--answers N`). Exit 2 is a refusal saying what to run instead,
exit 3 the caller's own identical change already made, exit 4 a `plan.db` this code can't use. The training GUI's
Run plan tab draws it. The rest: AGENTS.md "The run plan".

`zelda-map.py` lays each level's rooms (Overworld, Dungeon 1–9) out as one zoomable map, pictured by the video's
renders (`video/DESIGN.md`, `trivideo`: the rooms drawn from the ROM, dark rooms lit, every room's monsters where the
game places them; `triforce job build` builds the module, else the tiles are dark),
so the overworld is always all 128 rooms; a dungeon's item cellars are
drawn with their entrance room. It overlays per-room statistics (hits taken, hearts ± per visit, death rate, reach)
in a **scope**: Game start, a Segment (To D2 / To D1 / To D3 / To D4, the route cut at the dungeon exits, or a dungeon
alone; the rooms off it dimmed) or Room only. The scopes come from the newest `target/r56-chains/*-room-stats.json`
(`triforce room-stats TAG`, written by `scripts/experiments/r56_chains.sh report`; `--stats FILE` picks one): in
a game-start run or a segment the death rate is the share of the runs started there that died in the room, in Room only
the share of isolated evaluation episodes, each with its own colour scale (legend beside Reload). The sidebar's
"by scope" table puts them side by side (and per route step where a room is visited more than once). The Clips
selector (Both / On / Off) shows the runs and episodes played with the run-time clips switch on, off or both
(`by_clips`; with `--route` On draws the clip way of each route stretch, Off the plain way). Without a
room-stats file it shows Room only from each promoted model's evaluation of its current weights in its act mode
(`eval.json` or `eval-<mode>.json`, `evaluate.read_evaluation`, `visited_rooms`: eval format 2, every room an
evaluation episode visited), merged across specialists weighted by visits; the sidebar always shows those
evaluations too. Click a room for everything known about it; wheel zooms, drag or arrows pan, Home fits, F5 reloads.

`triforce.play` is the debugging tool: it drives the game through the same Rust code path as training
(option executor, interrupts, masks, look-ahead) and prints the room, entities, legal actions and an ASCII
tile map. `--screenshot`, `--ram`, `--set` and `--save-state` help inspect savestates; `--capture` saves post-entry
states with the old v1 naming (not training start states: those come from `triforce.entry_states`).

## Emulator regression suite

zcore is checked against its own per-frame digests (`TFGOLDEN`, all 11 domains: RAM, PRG-RAM, CHR, nametables,
palette, OAM, pixels, CPU, PPU, mapper and APU state) over the corpus movies. Around any zcore change:

```bash
alias tf='cargo run --release -q -p triforce-tools --bin tf --'
tf ladder-golden -o target/ladder/hardware      # before the change: goldens of every corpus movie (~1.2M frames)
# ... change zcore ...
tf ladder-diff target/ladder/hardware           # after: "0 of N movies diverge", or each movie's first bad frame
tf ladder-diff                                  # the committed goldens of the seven short movies (corpus/golden/)
TRIFORCE_ZCORE_TIMING=1 tf ladder-diff corpus/golden_v1   # and those of the console's first timing
```

A change meant to be invisible (refactor, speed-up) must leave `ladder-diff` at 0. A deliberate behaviour change
will diverge: check that the divergence is the intended one (`tf trace MOVIE --frame K` before and after, then
`diff` the outputs), then regenerate the goldens, including the committed ones
(`tf ladder-golden --short -o corpus/golden`), and commit those with the change. A re-recorded movie, or a
re-recorded base movie it starts from (`power_on_to_start`), makes its golden stale (`ladder-diff` says so);
regenerate it the same way.

The corpus (`corpus/movies`, listed in `corpus/manifest.toml` by `tf corpus sync`) is the seven scripted short
movies, five random-input movies and 72 chain runs of the trained team (`chain-<segment>-<seed>`, twelve per
route segment), which start from copies of their start states in `corpus/states/`. To re-record the chain runs
(after a retrain, or when a zcore change is meant to change gameplay):

```bash
.venv/bin/python scripts/record_bench_runs.py target/corpus-runs --runs 12 --first-seed 500
for f in target/corpus-runs/*.tfreplay; do tf movie import "$f" -o "corpus/movies/chain-$(basename "$f" .tfreplay).tfmovie"; done
tf corpus sync && tf corpus check
```

`tf movie import` refuses a recording that no longer plays to the machine states it recorded (`tf replay verify`
checks the same; the recordings are replays, `triforce/replay.py`). `tf corpus check`
replays every movie and requires ≥ 1M frames and ≥ 10,000 gameplay frames in each of the overworld and
Dungeons 1-3.

`corpus/replays/` is the replay compatibility corpus (`AGENTS.md`, Versioning): replays recorded by the trained
team that every later build must still replay (`tf replay verify corpus/replays/*.tfreplay`; a cargo test runs
it). It is not re-recorded for a retrain, only after a deliberate break (then the old files move to
`corpus/replays/retired/` and `REPLAY_VERSION` goes up):

```bash
.venv/bin/python zelda-headless.py target/replays/po 1 --wins-only --power-on --name LINK --delay 100 --stop-at step:3 --streams rewards,keyframes --keyframe-frames 300    # -> v<N>-power-on.tfreplay
.venv/bin/python zelda-headless.py target/replays/state 1 --wins-only --from 0_3cc_0 --stop-at step:27 --streams rewards,keyframes --keyframe-frames 300                    # -> v<N>-state.tfreplay
.venv/bin/python zelda-headless.py target/replays/golden 1 --golden --power-on --parallel 8                                                                                           # -> v<N>-golden.tfreplay
```

## Testing

Two suites: `cargo test --profile release-tests --workspace --features zelda/zcore --exclude video-render --exclude
video-py` (release without link-time optimisation: Cargo.toml; the video's crates are their own suite, `video/DESIGN.md`) and
`.venv/bin/python -m pytest -q` (an agent runs them as `triforce job test rust|python`). Nothing trains a model from
scratch; pipeline tests use untrained networks.

| Layer | Where | What it guards |
|---|---|---|
| Emulator | `crates/zcore` unit tests, the TetaNES test ROMs (`src/common.rs`, `test_roms/`), `tests/machine.rs` | CPU (official and unofficial opcodes), PPU/APU timing, MMC1, iNES parsing, the `ZCore` API (render toggle, snapshot/restore, state files, the pinned power-on state), shipped states load |
| Emulator regression | `tf ladder-diff` (above), `crates/tools/tests/cli.rs` (diffs the committed goldens with the build under test) | every short-movie frame unchanged, corpus coverage; the `tf` CLI end to end |
| Formats | `crates/movie` | `TFMOVIE`/`TFGOLDEN` round trips and refusals |
| Game model | `crates/zelda` (unit tests, `tests/game.rs`, `game_view.rs`, `objectives.rs`) | RAM decoding, masks, the option executor and its interrupts, look-ahead credit, room entry, objectives, hearts, linger |
| Env | `crates/env` (unit tests, `tests/*.rs`) | configs, every reward/penalty term, end-condition precedence, observations, curriculum, chains, explorer |
| Pool | `crates/pool` | rollout and play determinism across thread counts, auto-reset, render toggle, pacing, failures, eval/chain adapters |
| Python | `tests/` (`tests/native` for `triforce._native`) | PPO/buffer/metrics, CLIs (train, evaluate, eval-chain, run, play, entry_states, explore), watch grid, registry, the native wrapper's errors and pickling; `-m e2e` runs the end-to-end pipelines |

Coverage (`cargo llvm-cov --release --workspace --features zelda/zcore --summary-only`,
`pytest --cov=triforce`) guides where behaviour is untested; it is not a target.

## History

This is the third version of the project. The older two are kept on their own branches.
Every version of the model, from v1 to the generation training now, with what each changed and how far it got:
[`docs/model-versions.md`](docs/model-versions.md).

**v1** ([`v1-original-design`](https://github.com/DarkAutumn/triforce/tree/v1-original-design)) was a hand-written
project to learn reinforcement learning, built on stable-retro and stable-baselines3. It used a few models (overworld
and dungeon, with and without sword beams) and could play through the first dungeon. Here it is
[beating Dungeon 1](https://www.youtube.com/watch?v=yERh3IJ54dU).

**v2** ([`v2-stable-retro`](https://github.com/DarkAutumn/triforce/tree/v2-stable-retro)) was still written by hand,
but with my own neural network architectures and a PPO implementation built from scratch from the original paper.
Once I had learned what I wanted from doing it by hand, I started bringing in LLM agents to help.

**v3** (this branch) is agent-driven code to finish the project. I've learned what I set out to learn from the
hand-written versions, so now the point is to test and prototype ideas quickly and actually get through the game.
That started with a fast Rust emulator built for this project, with the game logic and the training environments in
Rust too.

**The goal, reached on December 24, 2026.** The goal set for the project on December 18 was a whole game under 30
minutes with nothing cheated. One network of version 2.0.6.0 played it in **29:58.155**: from console power on to Zelda
in one unbroken run, with no cheated bomb, key or rupee and nothing edited in the game's memory. It is one game of the
3,000 that network had played by then. Two days later version 2.0.6.1 played one in **29:54.644**. Version 2.1.0.0 does it about once in 70
games; the best of its 5,000 official ones took **29:25.410**. They are in the repository:

```
.venv/bin/python play-zelda.py 1x1 replays/2.1.0.0_d3first_single-run_single-network_234003f.tfreplay
.venv/bin/python play-zelda.py 1x1 replays/2.0.6.1_d3first_single-run_single-network_149968f.tfreplay
.venv/bin/python play-zelda.py 1x1 replays/2.0.6.0_d3first_single-run_single-network_135926f.tfreplay
```

**The first 100% run.** 2.1.0.0 has a second network, for the 100% route: every heart container and the full set of items, then
Zelda. It finishes 84% of its 2,500 official games from power on, and its best, nothing cheated, took **37:16.7**:

```
.venv/bin/python play-zelda.py 1x1 replays/2.1.0.0_hundred_single-run_single-network_168397f.tfreplay
```

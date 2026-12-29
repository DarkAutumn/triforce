# Decisions and departures from the design

Format: date — what changed — why — evidence.

## 2026-11-01 — Python 3.12 venv with PyPI stable-retro 1.0.1

- **What:** v2 uses `stable-retro` 1.0.1 from PyPI in `.venv` (uv, Python 3.12), not v1's editable fork
  (`DarkAutumn/stable-retro` with `crop_overscan`).
- **Why:** the repo must be self-contained. The fork only added full-screen (uncropped) rendering, which v2
  doesn't need because no pixels reach a model.
- **Evidence:** all 239 v1 savestates load and decode identically (tests/test_core.py).

## 2026-11-01 — Drive the emulator core directly instead of `RetroEnv.step`

- **What:** `emulator.Emulator` calls `em.step()` and reads RAM blocks on demand. It does not use the gym
  `RetroEnv.step`, which renders the frame and evaluates all 83 `data.json` variables every frame.
- **Why:** throughput.
- **Evidence:** `RetroEnv.step` 582 frames/s; bare `em.step` 4,040 frames/s; `em.step` + RAM read 3,744 frames/s
  (one core, this machine).

## 2026-11-01 — Phase 1 throughput target (≥ 2k steps/s/core) is not reachable; measured ~180

- **What:** the random-policy throughput target in design §11 Phase 1 can't be met with timed options.
- **Why:** the NES core itself tops out near 3.7–4k frames/s per core. A random policy averages ~15 frames per
  step (durations 4–32 plus animation and transition skipping), so the ceiling is ~250 steps/s/core before
  any Python work.
- **Evidence:** `GameSession` random legal policy on `1_44w`: 183 steps/s, 2,790 frames/s, 15.2 frames/step.
  Python overhead (masks, object model, interrupt polling) is about 25% of the time.
- **Consequence:** scale with workers (20 cores here). Proposed replacement target: ≥ 2,500 emulated frames/s
  per core through the full env.

## 2026-11-01 — Push blocks: MOVE into the pending block is legal and exempt from the wall interrupt

- **What:** `ZeldaGame.is_push_block_direction` (block object type $68 in slot 11, state 0) makes MOVE toward
  it legal. The executor doesn't apply the "two still frames = wall" interrupt while pushing.
- **Why:** design §5.3. The NES needs the direction held for $10 frames with the room cleared
  (`asm:PushBlock_State0Idle`); the wall interrupt would cancel every push.
- **Evidence:** `tests/test_core.py::test_push_block_opens` (room 1_22: `BlockPushComplete` becomes 1 after
  `MOVE S 32`). Only the block object's tiles count: rooms also contain plain $B0 statue tiles.

## 2026-11-01 — Cave dweller line blocks MOVE N

- **What:** in caves, `can_link_move(N)` is False while Link's Y < $8E.
- **Why:** the mask offered MOVE N at the old man's line, but the NES stops Link there
  (`asm:Person_BlockLinkMovingUp`). Every such MOVE was a wasted wall step.
- **Evidence:** `tests/test_core.py::test_cave_person_line_blocks_north` (`0_77cave`).

## 2026-11-01 — Dungeon N doorway at the screen edge

- **What:** at Y ≤ $3D in a dungeon, MOVE N is legal when X = $78 and the N door is open.
- **Why:** the ported v1 rule blocked N at the top edge unconditionally, so no legal action could leave a
  dungeon room northward.
- **Evidence:** 1_73e after unlocking: Link at (120, 61) had only MOVE S; a forced MOVE N enters 0x63.

## 2026-11-01 — Families differ from the §3.1 hypothesis

- **What:** `ow-zora` dropped; `d1-goriya` merged into `d1-wallmaster`; `d1-triforce` merged into
  `d1-melee`; `ow-moblin` added; D2 families are `d2-rope` and `d2-goriya`; `boss-dodongo` exists only as a tag
  (`trainable: false`).
- **Why/evidence:** route enemy data, see `docs/specialists.md`. No route room has Zora as its main threat;
  the D2 boss is Dodongo, not Moldorm. The milestone route has no required block push or bomb wall.

## 2026-11-01 — Observation encoding details

- Velocity = Δposition / (frames × 4), clipped to [−1, 1] (pixels per frame, not raw Δ). Zero after reset, on a
  room change, or when a slot's type changes.
- Enemies remaining uses the game's own `Secret_UpdateRoomAllDead` threshold (type < $49), not the catalog's $53,
  and excludes whirlwinds, fairies, people and fires.
- Entry direction is remembered by the builder; at reset it's inferred from the room edge Link stands at.
- No v1 synthetic bomb-wall entities: bombable walls are in the grid and the door features.
- Cave shops: only the first untaken cave item fills the treasure slot; the rest get presence + price in
  `room_state`. Every cave on the route sells one item.
- Final sizes: room_state 84, link 81, entity_features 12×33, grid 22×32 (15 classes), history 34,
  objective 10, action_mask 91. Build cost 0.13–0.23 ms.

## 2026-11-01 — Trainer details

- GAE scales λ by frames like γ: per-step λ^(frames/8), λ = 0.95, so the bias/variance trade covers a fixed
  amount of game time.
- `--iterations` counts PPO updates (rollout + optimize), not env steps.
- Training never writes savestates (`--capture-states` removed, review F164): parallel workers would race on files.
- Demo traces are text files, one action per line (`MOVE N 16`).
- Network: 848,672 parameters with the conv grid encoder, 998,032 with `linear`.

## 2026-11-01 — Episode, ending and reward details

- A correct exit into another room of the same family continues the episode; any wrong exit ends it.
- Ending names have no `success-`/`failure-` prefix. Classification per specialist: listed `success`
  kinds, then per-specialist `endings`, then the central table (soft: `exit-wrong`, `max-steps`; hard:
  `death`, `wallmastered`, `stuck`, `no-progress`). Anything else raises `UnclassifiedEndingError`.
- v1 truncated on stuck/no-progress; v2 ends them as hard failures. `max-steps` truncates with no terminal reward.
- Puzzle rewards: locked door opened 0.5, bomb wall opened 0.75, push block 0.75 (only when the room's
  secret trigger is block→door/stairs), once per room per episode. They replace v1's `reward-used-key`.
- The Wallmaster −20 comes only from the `wallmastered` ending; the wall-tile shaping is kept.
- v1's `OverworldSwordCritic` is gone; the objective covers the sword cave.
- `boss-aquamentus` succeeds on `boss-dead-and-heart` or `exit-correct`. The heart pickup ends its episode,
  so it never practises the E exit; the runner keeps acting with it until the room changes.
- No position jitter in RAM randomization yet (nothing verifies a jittered position is legal).

## 2026-11-01 — Runner observation history across rooms

- **What:** the runner keeps one `ObservationBuilder` per specialist and resets it only when the specialist
  changes. Moving between rooms of the same family uses `build(change)`.
- **Why:** this matches training, where an episode continues through correct exits inside the family.

## 2026-11-03 — Families by enemy, not by dungeon (the owner)

- **What:** `d1-melee` → `stalfos-keese-gel`; every Red Goriya room (D1 0x44, D2 0x5e and 0x1e, off-route D1 0x23)
  → `goriya`; the Wallmaster room → `wallmaster`; `d1-wallmaster` and `d2-goriya` are gone. Off-route D1 0x33
  (Stalfos, key) and 0x23 (Goriyas, key) on the way to the bow are trained too.
- **Why:** a room full of Red Goriyas needs the same skills in any dungeon; only the geometry differs. The D1
  Goriya room was the chain's main death room while two models each learned Goriyas separately.
- **Note:** with 0x33 tagged, D1 pathfinding can use its key again; the route-only exits and route order
  (`objectives._get_map_objective`, `GameMap.route_first`) keep the milestone route's objective unchanged.

## 2026-11-03 — Second route after Dungeon 1 past the fairy pond (the owner)

- **What:** `routes.yaml` route `milestone1-fairy`: milestone1 with the overworld between 0x38 and 0x4c replaced
  by the south road plus a detour to the fairy pond 0x39 (`waypoint: fairy`). Objectives take a route:
  `GameCompletion(route, step)`. Route successors and ranks are per route (`GameMap.route_next_rooms(loc,
  route)`), and a waypoint is the target while it applies (between the triforces the route took before it and
  the next one) until Link is in its room at full health. In the pond room the objective is TREASURE at the pond
  edge with no correct exit.
- **Which route an episode plays:** a chain run names it (`eval-chain --route`). A training reset takes it from the
  start state's name (`<level>_<room><side>_<chain>` → room + entry, `start_states.state_entry`): the routes that
  enter that room from that side, and their step (waypoints before it are done). Where they leave it the same way
  the episode plays milestone1; where they don't (only 0x38 from W after D1), one at random, so ow-zora trains
  both exits. Curriculum snapshots and unnamed states play milestone1. `SpecialistConfig.route` pins one.
- **Why not a shortest-path detour:** the pond is 4 rooms off the shortest path, so Dijkstra alone never goes
  there, and the old milestone1-only successor table even rejected the S exit of 0x38. The observation is
  unchanged (no new objective kind), so every trained model keeps working.
- **Data:** 0x39, 0x49, 0x59, 0x5a, 0x5b, 0x5c, 0x5d are tagged (families by enemy; the enemy-free pond room joins
  `ow-start`). 0x5e and 0x6d were missing from game.yaml and were added with exits only (0x5d leads there).

## 2026-11-03 — Exit openings (`span`) and no off-map wavefront lane (found via the owner's 0x5b/0x5c report)

- **What:** a game.yaml exit can carry `span: [lo, hi]`, the tile range along the edge (rows for E/W, columns for
  N/S) of Link's top-left tile where leaving counts as that exit. The objective's exit targets keep only those
  tiles, and `objectives.exit_is_correct` (end conditions, the progress tracker, the critic's correct-room
  reward, the runner) treats leaving elsewhere on that edge as a wrong exit. Used once: 0x5b E is `[0, 9]`.
- **Why:** 0x5b's east edge has two openings. The lower one opens into a pocket of 0x5c that only leads S, so a
  model that took it "succeeded" in 0x5b and left the chain stuck in 0x5c. A wavefront-greedy walker took
  exactly that opening from the west entry.
- **Wavefront:** `Room.can_move` no longer lets Link's 2×2 top-left tile move along the last row or column
  (feet or right half off the map counted as walkable). That lane ran under every overworld room's bottom tree
  line and joined all south openings, so 0x5c's pocket looked connected to its E exit. An audit of every
  overworld entry state on both routes found no other split entry edge.

## 2026-11-05 — FCEUmm oracle, movies from a registered-game base, corpus contents (Rust port)

- **What:** emulator fidelity is checked against upstream FCEUmm (`../libretro-fceumm` e0f3086) built by
  `oracle/fceumm/build.sh` into a dev-only `libtforacle.so` (instruction-hook patch, minimal libretro
  frontend: NTSC, no overscan crop, `fceumm_up_down_allowed=enabled` so a movie's controller byte reaches the
  game unchanged, battery PRG-RAM zero-filled before the first frame). Movies (`TFMOVIE` v1) carry a `base`:
  every movie but `power_on_to_start` starts from the end of that movie (first gameplay frame after
  registering LINK, mode 5, room 0x77), so nothing replays the title and registration screens per run (the owner).
  `OracleEmulator` caches the base state on disk; `tf` backends play the base once per process.
- **Why:** FCEUmm is the emulator the models were trained on (stable-retro wraps it), and a power-on movie is
  the only artifact every emulator can replay. The base keeps every run starting from the same registered
  game without repeating the menus.
- **Corpus:** 63 movies, 1,361,193 frames: 7 scripted (`power_on_to_start`, `title_idle_3600`,
  `file_select_register_erase`, `sword_cave_in_out`, `die_continue`, `pause_spam`, `item_switch_spam`),
  5 × 30,000-frame random-input movies, and 51 agent chains recorded on the oracle with the promoted
  specialists (400 runs over `milestone1`/`milestone1-fairy` seeds 0–199: 22 reach the Dungeon 2 boss room;
  all 22 are kept, plus one failure per distinct (last room, reason) and the longest remaining runs). The
  planned scripted `screen_transitions_ow`, `take_damage_octorok` and `transition_under_fire` were dropped:
  every agent chain crosses dozens of screens, takes hits and changes rooms under fire, and scripting them
  around live enemies was brittle.
- **Evidence:** `tf corpus check` passes (all 22 `power-on-to-d2` movies end at level 2 room 0x0e when
  replayed); `tf golden` is byte-identical across runs and with instruction tracing on; a chain recorded with
  Python matches `tf movie rebase` of the power-on recording byte for byte (inputs, pokes, metadata).

## 2026-11-05 — `zelda` crate: game model and session ported from Python, checked by env parity fixtures

- **What:** `crates/zelda` ports the game model one module at a time (`vars`, `tables`, `enums`, `game`,
  `room`, `room_state`, `tiles`, `actions`, `executor`, `blocks`, `change` + `ledger`, `room_entry`,
  `game_map`, `objectives`, `hearts`, `linger`, `session`) over the `zelda::Nes` trait. Departures from the
  draft API and the Python shape:
  - `Session::load` takes an `N::State` plus `LoadOptions`; like `GameSession.load` it resets the executor's
    cave flags (a curriculum `controllable` load sets `was_in_cave` from the mode). Exact resumption,
    flags included, goes through `SessionSnapshot`/`restore`. A `TFZSTATE`'s executor flags belong to
    `restore`, not `load`.
  - `GameView` copies the 10,240-byte RAM image once per state and decodes Link, enemies, items and
    projectiles eagerly; the room model and bomb walls are decoded on first use. Setters of `ZeldaGame`/`Link`
    are not ported; writes go through `Session::apply_ram`.
  - The session's frame counter is monotonic and not part of a snapshot. Only frame differences are used
    (ledger expiry, item timers), and the ledger is cleared on every load and restore.
  - `Change::action_mask` is the mask of the resulting state, as `GameSession.act` sets it (only `__str__` read
    it).
  - Not ported: `zelda_game_data.txt`'s `[memory]` (duplicates `data.json`) and `[rooms]` (unused), the
    unused `RoomMemory.exits/locked/barred`, the room/wavefront LRU caches and the `GameMap` route cache (pure
    functions; caches only saved time), and the dead `ReachLocation`, `TreasureObjective`, `RoomWalk`,
    `OBJECTIVES`. `_get_map_objective`'s last-route cache is kept because it changes results: the cached exit
    targets survive door and tile changes until the route key changes.
  - The wavefront is a FIFO breadth-first search. Python's heap pops in the same distance order, so every
    distance is identical.
  - `can_link_move` with a diagonal `doorway_dir` would raise `KeyError` in Python; Rust treats it as
    blocking. No fixture reaches it.
- **Randomness:** `randomize_rng` (12 bytes, 1–255), the pre-entry spawn cycle (0–8) and overworld edge cell
  (`EDGE_CELLS`), and `start_route`'s choice between routes draw from a caller-provided `rand::Rng`
  (`ChaCha8Rng` in the pool). Python's `random` streams are not reproduced, so seeded Python and Rust loads
  differ. Fixtures and parity use `randomize_rng=False`.
- **Parity fixtures:** `scripts/record_env_parity.py` writes `crates/env/tests/fixtures/parity/<room>.npz` for
  14 rooms (0x77 start and cave, 0x67, 0x38, 1:0x73/72/74/44/45/35/36, 2:0x7d/5e from
  `chain-milestone1-97`, 0x39 from `chain-milestone1-fairy-0`; both movies were dropped from the corpus since, review
  F089). At the last pre-entry frame before Link first
  controls the room (the base position for the start room), it stores the oracle state, loads it with
  `GameSession.load(randomize_rng=False, fresh_room=True)` and plays 200 `ZeldaEnv(strict_actions=True)`
  steps: 40 scripted (`scripts/parity_actions.toml`; a masked one is replaced by a random legal action), then
  `random.Random(1000 + index)` legal actions. When an episode ends before step 200, the next episode starts
  from the same position with `env.restore` (`episode_start`); a game over ends the fixture. Because
  `ZeldaEnv.restore` keeps the route `reset` last chose (`milestone1`, step None on a fresh env), the
  recorder sets the route and step with `start_route(location, entry, route)` from the movie's route. The
  fixture stores both, and the env port must use them.
- **Evidence:** `cargo test -p zelda`: 58 unit tests (ported `test_hearts`, `test_linger`, `test_game_map`,
  the action schema, the shield-collision unit tests and the scripted-shield executor tests of `test_core`
  on a scripted `Nes` double) plus two oracle tests. `oracle_game.rs` ports the `test_core`,
  `test_room_state` and `test_room_entry` emulator tests onto the fixtures' entry states (`1_44w` → `1_44`,
  `1_72e` → `1_72`, …); a constructed "remembered as cleared" 0x72 replaces `0_48s`. `parity.rs` matches all
  14 fixtures (2,441 steps) with no differences and an empty `crates/zelda/tests/parity_exceptions.toml`.
  It compares frames, interrupts, control frames, blocks, change fields, masks, per-step RAM, the tile grid,
  objective kind and next rooms, the PBRS wavefront, linger and heart counts. The recorded chains had no
  confirmed shield block, so blocks are covered by the unit tests and the ported real-RAM block tests on
  `1_73`. Not ported, because no FCEUmm state exists for them yet (step 17 regenerates states): the
  `2_2es`, `1_22e`, `0_5fs`, `2_7dn`, `1_36w_2`, `1_42e` room-state cases and the bomb-wall test.
  `test_nearby_items` needs the env crate.

## 2026-11-05 — `env` crate: configs, rewards, observations, envs, chain and explore ported from Python

- **What:** `crates/env` ports `specialist.py` + game data (`config`), `rewards.py`, `critics.py` (`critic`),
  `end_conditions.py`, `observation.py`, `start_states.py`, `curriculum.py`, `env.py` (`specialist_env`),
  `Runner._run` (`chain`) and `explore.py` over the `zelda` session. Term names, order and clamps, ending
  classification, observation schema v1 (feature names, sizes and float arithmetic) are Python's. Departures:
  - **Config.** `serde_yaml_ng` with `deny_unknown_fields`, Python's keys, defaults and validators, plus
    `curriculum.fraction`, `curriculum.threshold`, `harvested_fraction` in [0, 1] and `route` naming a
    routes.yaml route. Errors are `ConfigError` naming the file and key. Since the review fix-up it also requires
    finite reward weights, known `endings` keys (no success kinds or timeout endings), step limits ≤ `u32::MAX`,
    a known `reward_profile` and `enter-room` rooms written with `0x`. `GameData::load` reads game.yaml,
    routes.yaml (with its `families`), `chain_hp.json` and every `specialists/*.yaml` once and cross-checks
    them: configs = game.yaml `specialist:` tags = families, every route step's room is tagged, and a step's
    `specialist:` equals the tag. `reward_profile` is still checked when the critic is built, as in Python.
  - **YAML booleans.** `specialists/*.yaml` now say `true`/`false` instead of `on`/`off` (YAML 1.2 reads
    `on` as a string); `pytest tests/test_specialist.py` still passes (39). The Rust parser also accepts
    PyYAML's `on`/`off`/`yes`/`no` words, so hand-written `{bombs: off}` keeps loading.
  - **States are opaque.** A `StateStore` trait loads named or path states and writes captures and
    trajectory states (`SessionSnapshot`, so a future TFZSTATE writer can keep the executor flags). Tests use
    a gzip store over the legacy states: their bodies are FCEUmm savestates and load into the oracle as they
    are (`1_44w_0` → level 1, room 0x44, mode 4).
  - **Randomness.** Every draw (load RNG bytes and spawn, start-state selection, RAM randomization,
    `start_route`, curriculum, explore) comes from a caller-seeded `ChaCha8Rng`; Python's `random` streams
    are not reproduced. Weighted draws walk cumulative weights; Python's `round` (half to even) is kept.
  - **Curriculum.** Progress lives in one `Arc<parking_lot::Mutex<Curriculum>>` per run instead of a file
    re-read under `flock` by every worker process; it is rewritten atomically to the same `curriculum.json`
    schema (indent 1) whenever an attempt counts, and an existing file is resumed.
  - **SpecialistEnv.** Owns its session (there is no borrowed-session `close`); `EnvOptions` replaces the
    constructor arguments (`lenient_actions` = `strict_actions=False`; `explicit_starts` skips the start-state
    pool, which the explorer never uses, so a specialist without start states can be explored). Infos are a
    typed `StepInfo`/`TerminalInfo` with `to_json()` producing Python's dict. New terminal keys:
    `episode_steps`, `episode_frames`, `reward_total` and per-term episode totals under `episode_rewards`
    (the plan's draft named them `rewards`, but `rewards` already holds the step's terms in every info).
  - **Critic and PBRS.** The previous state's objective and wavefront are passed explicitly instead of being
    read from attributes attached to the state objects.
  - **ChainEnv.** Owns no models: `reset`/`step` return `Act { specialist, obs, new_room }` or
    `Done(RunResult)`, and the caller chooses the action. `fail(reason)` ends a run as `error` (a specialist
    without a promoted model, as `FileNotFoundError` did); a missing start state and a masked action end it as
    `error` the same way `run()` caught `RunnerError`. One observation builder is rebuilt on every
    specialist switch and continued otherwise, as the per-specialist builders behaved. `min_room_steps`
    (default 2000) is a field so tests can lower it.
  - **Explorer.** `AcceptSpec { target, min_keys, item_taken_room }` replaces the `accepted` closure of
    `entry_states.cross_room`.
- **Evidence:** `cargo test -p env`, 94 tests: 23 unit tests; `tests/parity.rs` replays all 14 fixtures (2,441 steps,
  ~1.5M compared values: observations, masks, rewards and reward terms, terminated/truncated, endings,
  outcomes, linger and every key of the Python terminal info) with no differences and an empty
  `crates/env/tests/parity_exceptions.toml`; `tests/pure.rs` ports the pure parts of `test_rewards`,
  `test_curriculum` and `test_specialist`; `tests/chain_explore.rs` ports `test_runner` (scripted policies in
  place of networks) and `test_explore`; `tests/oracle_env.rs` ports the game parts of `test_env`,
  `test_nearby_items`, `test_rewards` and `test_specialist` on the legacy states.

## 2026-11-05 — TetaNES matches FCEUmm on the whole corpus (S1, plan step 8)

- **What:** `../tetanes` branch `bugs` at `98542624` (from `a0a6b17f`), with `Config::fceumm_compat`
  on, reproduces FCEUmm frame for frame on all 63 corpus movies (1,361,193 frames): CPU instruction
  traces with cycle timing, RAM, PRG-RAM, CHR, CIRAM, palette, OAM, and every pixel outside
  `corpus/pixel-allowlist.toml`.
- **Changes on `bugs`:** two `fix:` commits for real TetaNES bugs (sprites from line 239's evaluation
  drawn on line 0; sprite pixels never drawn at x = 255), each with a unit test; and FCEUmm quirks
  FQ-01..FQ-12 behind `fceumm_compat`, documented in `crates/zcore/FCEUMM_QUIRKS.md` with tests in
  `fceumm_compat_tests.rs`.
- **Pixel allowlist:** rows 63-64 everywhere (the status-bar split: mid-line `$2006/$2005` writes
  around line 63 dot 230, which FCEUmm's line-granular renderer applies at the instruction's timestamp),
  and row 49 of record 121 in `power_on_to_start`/`file_select_register_erase` (a mid-line `$2001 = 0`
  write; FCEUmm composes a line's sprites at its end). Goldens are keyed on the movie plus the allowlist,
  and the listed rows are blanked in both emulators before hashing.
- **Comparison conventions (not quirks):** OAM attribute bytes are read as `$2004` returns them
  (`& 0xE3`); battery PRG-RAM starts zeroed.
- **Evidence:** `tf diff --all --backend tetanes` → `0 of 63 movies diverge`; `cargo test -p
  tetanes-core` (stable, `RUSTFLAGS=""`) 553 + 16 passed.

## 2026-11-05 — `pool` crate: threaded env pool and Zelda adapters (plan step 14)

- **What:** `crates/pool` has a generic core (`Pool<E: PoolEnv>`; nothing about Zelda) and, behind the default
  `zelda` feature, adapters from `env::SpecialistEnv`/`env::ChainEnv` over any `zelda::Nes`. Departures from
  the draft:
  - **Env trait.** `PoolEnv { layout, reset, step }`: `reset` writes the first observation and returns the acting
    `policy` (or `None`: the env's job list ran out, it is finished); `step` writes the next observation and
    returns reward, frames, interrupt code, terminated/truncated/bootstrap and policy. Envs are built on the
    caller's thread by a factory that gets `EnvInit { index, rng, control }`; env `i` lives on thread
    `i % threads`.
  - **Same-row auto-reset.** After a terminal step the env resets at once: the row's `obs` is the next
    episode's first observation, `final_obs`/`final_valid` keep the terminal one (gymnasium's same-step reset,
    matching `RolloutBuffer.collect`, which stores the reset observation and uses the terminal one only for the
    bootstrap value). No step is spent on a reset.
  - **Buffers.** Caller-owned `Batch` of C-contiguous columns: one per observation key (`[rows, *shape]`,
    int64/float32/bool) for `obs` and `final_obs`, plus `env_ids`, `reward` (f32), `frames`, `interrupt`,
    `terminated`, `truncated`, `bootstrap`, `final_valid`, `policy`, `finished`. The mask is the `action_mask`
    observation key, not a separate column. The chain's specialist is the generic `policy` column (index into the
    chain env's policy list). Rows are written in ascending env id; with more ready envs than rows the oldest are
    taken.
  - **recv/wait.** `recv(out, min_ready, timeout)` waits for `min(min_ready, rows, ready + running)` rows, so
    finished or failed envs and envs still awaiting `send` can't deadlock it; a timeout returns what is ready
    (maybe 0). `wait(min_ready, timeout)` blocks without copying, for the PyO3 layer's release-the-GIL loop
    with signal checks. Every method takes `&self` (one `recv` at a time), so `frame`, `set_render` and
    `poll_events` work while another thread blocks in `recv`; `close()` wakes it with `Closed`.
  - **Failures.** An env error or panic (caught on the worker) takes that env out and is returned once by the
    next `recv`/`wait` as `PoolError::Env { env, error }` (typed, so the PyO3 layer maps `EnvError` variants to
    exception classes) or `PoolError::Panic`; the other envs keep going.
  - **Seeding.** Env `i`'s generator is `ChaCha8Rng::seed_from_u64(seed)` on stream `i`. Lockstep runs are
    reproducible across thread counts. Eval jobs and chain seeds come from a shared `Jobs` queue (an env takes
    the next job when it resets), so which env plays a job depends on timing, but each job reseeds from its own
    seed.
  - **Rendering.** `zelda::Nes` has no RGB method and the zelda crate stays untouched: envs run on `PoolNes<N>`,
    which renders a frame only while the pool's per-env flag is set (read as each frame starts, so
    `set_render` takes effect from the next frame). The session renders every real frame; look-ahead frames
    (`run_frame(_, false)`) never render. The session's frame sink (real frames only) publishes rendered frames
    into the env's double buffer through an `RgbFn<N>` (zcore will pass `ZCore::rgb`) and paces.
  - **Pacing** sleeps the env's worker per real frame (`FramePacer` semantics), so an env holds its rate only
    with a thread to itself (`threads == num_envs`, as `GameGrid` plans). Closing the pool stops pacing sleeps
    (threads are unparked), so shutdown doesn't wait out a paced step.
  - **Recording.** `set_record(env, on)` takes effect at the env's next episode. `PoolNes` logs every real
    frame's buttons and every poke; restoring one of the log's own snapshots (look-ahead) truncates it, the
    `OracleEmulator.load_state` rule, and loading a start state begins a new log. `PoolStore` tags loaded states
    with their name, the log's `origin`. The log arrives as `ZeldaEvent::Movie(InputLog)`; building the
    `TFMOVIE` (the origin state's power-on prefix) is the writer's job.
  - **Events.** `ZeldaEvent::{Episode(StepInfo), Eval(EvalRecord), Run(RunResult), Room(RoomEvent),
    Movie(InputLog)}` with the env id. Room events (play_grid's `room` message: specialist, level, room,
    health, max health, on change) are on for chains and opt-in for training/eval; each episode reports its first
    room.
  - **Chains.** A specialist without a model is listed in the env's `missing` map (specialist → reason) and its
    run ends as `error` with that reason via `ChainEnv::fail`, in Rust, so the pool never hands Python a row it
    can't act on. Chain rows have reward 0, `terminated` at the run's end and no interrupt code (`ChainEnv` keeps
    its last change private).
  - **`TaskEnv`** (`Train`/`Eval`/`Chain`) lets one concrete pool type serve every task.
- **Evidence:** `CARGO_TARGET_DIR=target/agent-pool cargo test -p pool`: 25 tests. Fake-env tests: lockstep
  buffers and events identical with 1, 3 and 8 threads (with timing jitter); `recv(min_ready=1)` returns the
  fast env in < 300 ms while another takes 600 ms; auto-reset rows; `set_render` turned on and off mid-step
  takes effect at the next frame; `frame(env, since)` returns only newer frames; 60 frames at 100 fps take 0.5–3
  s; `close()` mid-step at 10 fps returns in < 2 s and wakes a blocked `recv`; a panic and an error fail only
  their env; finished envs leave the pool. Oracle tests: a pooled `TrainEnv` matches the same `SpecialistEnv`
  played directly row for row (observations, final observations, rewards, frames, interrupts, endings over
  40 steps with `max_steps` 12, so several auto-resets); pooled chain runs equal direct runs; frames are
  published for exactly the real frames of each step while beams run the look-ahead; a recorded Goriya episode
  with beam look-ahead replays on the oracle from its origin state to identical RAM and PRG-RAM.

## 2026-11-05 — `triforce._native`: the PyO3 module (plan step 15)

- **What:** `crates/triforce-py` (lib `_native`, cdylib + rlib) on PyO3 0.30 and `numpy` 0.30 with
  `abi3-py312`; `pyproject.toml` builds with maturin (`python-source = "."`, `module-name = "triforce._native"`,
  `features = ["pyo3/extension-module"]`), dependencies `numpy torch gymnasium tensorboard pillow`. maturin 1.16
  was installed into `.venv` with `uv pip`; `stable-retro`, `pydantic` and `pyyaml` stay installed there until
  the step-16 cutover deletes their importers. Departures from the draft:
  - **Locations.** The repo root is the parent of the directory `_native` was loaded from. The ROM is
    `$TRIFORCE_ROM`, else `<root>/roms/zelda.nes`, validated once per process (`RomError`). Start states are
    `TFZSTATE` files under `$TRIFORCE_STATES_DIR`, else `triforce/states` once it exists (step 16), else the
    legacy integration directory; every constructor also takes `states_dir=` (tests use a tmp dir). Bare names
    resolve as `emulator.state_path` did. `paths()` reports what is in use.
  - **Game.** `Game(seed=0, render=False, states_dir=None, look_ahead=True)`. `load` takes a name, a path,
    `TFZSTATE` bytes or a `Snapshot`, plus `seed=` to reseed its ChaCha8 load randomization. Added beyond the
    draft: `play_movie(path)` (a `TFMOVIE` with its `base` chain, on the current machine: the base state for
    step 17 and the tests), `save_state()` (bytes), `legal`, `is_allowed`, `set_disabled_kinds`,
    `render_grid()`, `look_ahead`. `press` takes `'UP+A'`, `['UP', 'A']` or a controller byte and runs through
    the new `Session::press` (counted frames, frame sink). `ram()` is a uint8 array; `describe_change` is a
    static method taking a `Change`. `GameState` exposes scalars plus `link`/`enemies`/`items`/`projectiles`/
    `treasure` as dicts (frozen copies, not live objects); `Change` exposes the step-12 fields, `enemies_hit` as
    `(slot, damage)` pairs. `describe.py` is ported into the crate (text identical in shape, Python enum names).
  - **Snapshot** pickles as `u64 total_frames, u64 steps` + the `TFZSTATE` file; `Snapshot.state_file()` gives
    the bare file (pre-entry captures for `entry_states`).
  - **SpecialistConfig.** Built from keyword fields (`SpecialistConfig(name=..., rooms=[(1, 0x73)], ...)`, what
    `entry_states.step_config` does), `load`, `names`, `replace(**fields)` (re-validated through
    `from_json`), `to_dict`, `disabled_kinds()`, `rooms` as `(level, room, in_cave)`; every other field through
    `__getattr__`, nested blocks as `types.SimpleNamespace` (`config.curriculum.enabled` keeps working).
    Pickles via JSON. `GameData` gained `Clone` for per-`states_dir` copies.
  - **Tasks.** `TrainTask(config, run_dir, start_state=None, curriculum=None, states_dir=None,
    room_events=False)` with `curriculum` a `CurriculumSpec(trajectories, state_path=None, fraction, stages,
    window, threshold)` (state path defaults to `<run_dir>/curriculum.json`). `EvalTask(config, jobs)` with
    `jobs` a list of `(start_state, seed)`. `ChainTask(configs, route, seeds, stop_at=None, start_from=None,
    max_steps=50000, missing=None, states_dir=None)`: `configs` (names or configs) are the specialists that have
    policies, in policy-index order; `missing` maps specialists without models to the `error` reason; any other
    specialist a run needs also ends it as `error`.
  - **EnvPool.** `EnvPool(task, num_envs, threads=None, seed=0, fps=0.0)` (`threads` defaults to
    `min(num_envs, cpus)`). `make_buffers(rows=None)` returns `{'obs': {key: array}, 'final_obs': {...}, <the
    pool's scalar columns>, 'mask': obs['action_mask']}`; the chain's specialist is the pool's generic `policy`
    column (not `specialist`), and `finished` marks envs whose job list ran out. `recv(out, min_ready=None,
    timeout=None)` waits in 50 ms GIL-released slices (checking signals between them), then copies rows with
    the GIL released. `poll_events()` returns dicts with `env` and `type`: `episode` (`info`), `eval`
    (`record`), `run` (`result`), `room` (flat fields) and `movie` (`origin`, `buttons`, `pokes`). Eval records
    arrive in completion order; `evaluate.py` sorts by seed. Also `set_fps`, `set_record`, `frame_counter`,
    `frame(env, since=0, out=None)`, `curriculum_progress()`, `active`, `policies`, context manager.
  - **Errors.** `EnvError` variants map to their classes; `EnvError::State` (any unreadable state, also a
    missing file reached through an env) is `StateFormatError`; a missing file in `Game.load` is `OSError`;
    `ZeldaError` is `RuntimeError`; pool misuse is `ValueError`; an env's error from a pool keeps its class with
    an `env N:` prefix.
  - **Explore.** `Explorer(config, seed=0, states_dir=None)` with `explore`/`write`/`replay` (`replay` returns
    the final info and a `Snapshot`), `AcceptSpec(target, min_keys=0, item_taken_room=None)`, `ExploreResult`.
    `explore_states(...)` runs states on threads with a fresh explorer per state (seeded with `seed`), so results
    don't depend on `parallel`; Python reused one explorer per worker process, so its results did.
  - **Routes.** `route_steps(route)` (dicts with the tagged specialist filled in), `route_alternates()` (needs
    the new `GameMap::alternates`), `routes()`, `families()`, `specialist_for(location)`.
  - **Constants** also include `ROOM_VOCAB`, `ENTITY_VOCAB`, `NUM_TILE_CLASSES`, `NUM_ENTITY_SLOTS`, `OUTCOMES`,
    `ACTION_KINDS`, `DIRECTIONS`, `DURATIONS`, `SCALAR_COLUMNS`; `INTERRUPTS[code]` names the batch's interrupt
    codes (0 = none).
- **Evidence:** `.venv/bin/python -m pytest -q tests/native`: 36 tests on zcore and the corpus movie
  `power_on_to_start` (states made in a tmp dir); among them a train pool's lockstep rows identical with 1 and
  4 threads over 60 rounds with auto-resets, eval records for every job, chain runs ending `error` for missing
  models, per-env render toggling, pickled snapshots replaying to identical RAM, render on/off giving identical
  emulation, legacy gzip states rejected with `StateFormatError`. `cargo test -p triforce-py`: store and
  describe unit tests. Raw zcore speed at this point (Z1) is about 490 frames/s per core, release build.

## 2026-11-05 — Python cutover onto `triforce._native` (plan step 16)

- **What:** the Python package drives the native module only. Deleted: the Python game stack (`emulator`,
  `session`, `env`, `ppo_worker`, `frame_skip`, `state_change`, `zelda_game*`, `room*`, `link`, `enemy`,
  `zelda_objects`, `tiles`, `wavefront`, `projectile_blocks`, `objectives`, `critics`, `rewards`,
  `end_conditions`, `hearts`, `linger`, `start_states`, `curriculum`, `describe`, `game_map`), the oracle-era
  scripts (`oracle_emulator`, `record_corpus`, `record_env_parity`, `tfmovie`), `custom_integrations/` (old
  FCEUmm states, `data.json`, `scenario.json`, `rom.sha`) and the game-logic Python tests (ported to Rust in
  `crates/env/tests/ported_*.rs`, or already covered by Rust tests named in the commit). Thin modules remain:
  `paths.py` (`STATES_DIR = triforce/states` or `$TRIFORCE_STATES_DIR`), `specialist.py` (native
  `SpecialistConfig`), `observation.py` (gym space from `OBS_SPEC`), `actions.py` (schema + flat `ActionMask`),
  `zelda_enums.py` (`ActionKind`, `Direction`, `MapLocation`).
- **Training.** `ppo.Collector` runs the lockstep loop over `EnvPool(TrainTask)`; `PPO.train(network, pool,
  iterations, callback, start_steps, seed)`; bootstrap rows add `gamma**(frames/8)·V(final_obs)`.
  `RolloutMetrics.add_steps/add_episode` read the pool's `episode` events (`episode_rewards`, not the last
  step's `rewards`); metric names unchanged. `train.py`: `--parallel` = envs, `--threads`, `--states-dir`,
  `--start-state` takes a path. Same seed → identical first-iteration metrics with 1 vs 4 threads.
- **Evaluation and chains.** One `EvalTask`/`ChainTask` pool with batched inference (`evaluate --threads
  --device`, `eval-chain --threads --device`); eval records sorted by seed; output formats unchanged. A run
  without `--from` starts from `start.state` in the states directory. Jobs go to whichever env is free, so a run
  with *sampled* actions is reproducible only with `threads=1`; `--deterministic` runs always are.
- **Watching.** `run.py --fps` is now real frames per second (was decisions per second); `run.py --video PATH`
  records the run's inputs (`EnvPool(..., record=True)`, new: recording from the pool's first episode) and
  renders the recording frame by frame through a `Game` restored with the new `Snapshot.from_state_file`.
  `play_grid.GameGrid` is one paced chain pool; seeds go to the next free game, so the start message has no
  seed (the end message does); a finished game holds its next run for 3 s so the result stays visible.
- **States and exploration.** `entry_states` keeps its subcommands, manifest and names (`convert` deleted; new
  `start` writes `start.state` at the base movie's first mode-5 frame), runs chains on threads, and reads room
  data from the new native `game_rooms()`. **On-route build steps must now succeed on the room's own objective**
  (`exit-correct`/`triforce-collected`) and then pass the `AcceptSpec`: with the `AcceptSpec` alone a rebuilt
  `0_77c_0` left the sword cave without the sword (the old builder had the same hole). Alternates and `path`
  still use the `AcceptSpec` alone.
- **Legacy states as Rust test fixtures.** The Rust oracle tests load the old gzip FCEUmm states; they moved to
  `crates/env/tests/fixtures/legacy-states/` (one loader per crate) until those tests switch to zcore and the
  regenerated states (step 17). `env::config::STATES_DIR` is `triforce/states`. The `zelda::vars` table is now
  the source of truth for named RAM variables (its data.json cross-check went with data.json).
- **Waiting on step 17:** `tests/test_entry_states.py::{test_every_trainable_specialist_has_start_states,
  test_configured_start_states_are_clean}` and `env` `pure::trainable_specialists_have_start_states` fail until
  the start states are regenerated.

## 2026-11-05 — Rust game/env/pool tests on zcore and the regenerated states

- **What:** every `zelda`, `env` and `pool` test that plays the game runs on `zcore::ZCore` (state
  `zcore::MachineState`) instead of the FCEUmm oracle. The named-state loaders (`env` `common::load_named_state`
  / `TfzStore`, `zelda` `common::load_named_state`, the pool test's `TfzStore`) decode `triforce/states/<name>.state`
  with `zcore::state_file::decode` (ROM `$TRIFORCE_ROM` or `roms/zelda.nes`); `env` `common::game_data()` is the
  repo's `GameData` with the real `triforce/states`. Tests that count emulated frames (look-ahead checks) wrap zcore
  in a counting `Nes` (`Counted`). `crates/env/tests/fixtures/legacy-states/` and every gzip/flate2 read are gone.
- **Parity fixtures without the oracle.** `zelda`/`env` `parity.rs` rebuild each fixture's room entry by
  replaying its corpus movie (base, then `entry_frame` inputs with the pokes tagged before it) in zcore instead of
  restoring the fixture's FCEUmm `oracle_state`; the fixtures' `ram0`/step checks still pass on all 14 rooms with no
  exceptions.
- **Name remaps:** `1_44w`→`1_44w_0`, `1_73e`→`1_73e_0`, `1_72e`→`1_72e_0`, `1_36w`→`1_36w_0`,
  `1_22e`→`1_22e_0`, `0_38s`→`0_38s_0`, `0_48s`→`0_48s_0`; the zelda game tests' parity-fixture names
  `1_44`/`1_72`/`1_74`/`1_73`/`0_77_cave`/`0_77_start`/`1_35` → `1_44w_0`/`1_72e_0`/`1_74w_0`/`1_73s_0`/
  `0_77cave_0`/`start`/`1_35s_0`. No regenerated equivalent: `0_77n`, `0_77w` → `0_77c_0` with Link moved to the
  start-screen spawn (0x78, 0x8D), so the sworded N exit and the wrong W exit are both a straight walk; `2_7dn` →
  `2_7ds_0` (same room); `1_42e` (D1 with the map) → `1_44w_0` (after the 0x43 map pickup); `0_5fs` (outdoor heart
  container in 0x5f, off every route) → `0_77cave_0`, the overworld-level room with a floor item.
- **Re-derived assertions** (old → new, read from the new states): `1_44w_0` bombs 4 → 0, plus `2_0es_0` (Dodongo
  entry) bombs 4 so a non-zero count still decodes; D1 room flags after `1_36w_2` W into 0x35: `$74` 0x70 → 0xF0,
  `$43` 0x71 → 0xB1 (`$53` 0xF0, `$35` 0xF4, `$52` 0xA8 unchanged); 0x58 re-entered from `0_48s_0` spawns 2 (chain 0
  killed 2 of 4; the legacy route had cleared it) → the test asserts 2 remembered, 4 with `fresh_room` (the fully
  cleared case stays in `zelda` `oracle_game.rs` `pre_entry_loads` on poked flags); bombing the 0x44 S wall gets
  `bombs = 4` through `apply_ram` (the regenerated state has none); the frame-sink pixel check turns rendering on
  (zcore only keeps pixels of rendered frames).
- **Still on the oracle:** only `zelda` `tests/zcore_session.rs` `zcore_matches_oracle_over_random_play`, the
  zcore-vs-FCEUmm session comparison (its `OracleNes` now lives in that file). `zelda` keeps the `oracle`
  dev-dependency for it; `env` and `pool` dropped `oracle` and `flate2`. Goes with the oracle in step 18c.
- **Evidence:** `CARGO_TARGET_DIR=target/agent-tests2 cargo test --release -p zelda --features zcore -p env -p pool`
  all green, including `pure::trainable_specialists_have_start_states`.

## 2026-11-05 — Entry-state builder fixes during regeneration (plan step 17)

- **Key guard only in dungeons.** `cross_room` required a room's 'key' treasure to be taken before leaving it;
  game.yaml also lists 'key' for overworld 0x5a (its room-item byte), so every `milestone1-fairy` build stopped
  there. The guard now applies to `level != 0` only.
- **Manifest.** Concurrent `build`/`path` runs into one directory lock `entry_states.json` while merging; new
  entries record the exact `python -m triforce.entry_states ...` command (plan step 17.9). Since the review
  fix-up each file's entry is merged as soon as the file is written, and the manifest is written atomically.
- **FQ-13 and two TetaNES fixes** (open-bus latch) landed in zcore before regeneration; see the FCEUmm quirk
  history entry below and `crates/zcore/UPSTREAM.md`.
- Results so far and the open chain-2 0x5c dead-end entry: `docs/experiments/round8.md`.

## 2026-11-05 — Plan step 18a: FCEUmm quirks restored to hardware behaviour

One line per quirk; numbers and reasoning in `docs/experiments/round9.md`, mechanics in the FCEUmm quirk history
entry below and `crates/zcore/UPSTREAM.md`.

- 2026-11-05 FQ-13 restored: the PPU I/O latch decays per bit after 36 frames without a refresh (a model of the
  ~600 ms capacitor decay, not TetaNES' clear-every-VBlank); `TFZSTATE` v2 with a v1 decode path; gate kept it
  (chain total 26 vs baselines 32/24).
- 2026-11-05 FQ-09 restored: the odd-frame dot skip happens only with rendering on (hardware); gate kept it
  (chain total 27 vs 32/24).
- 2026-11-05 FQ-10 restored: OAM DMA halts the CPU at its next read for 513/514 cycles (hardware, TetaNES'
  timing); gate kept it (chain total 28 vs 32/24).
- 2026-11-05 FQ-11 + FQ-12 restored together: the hardware DMC timer/reader, its DMA (3-4 cycles, merged with OAM
  DMA) and IRQ; `TFZSTATE` v3; gate kept it (chain total 32 vs 32/24).
- 2026-11-05 FQ-02..FQ-05 restored together: live `$2002` flags with the read-before-VBlank race, /NMI = VBlank AND
  enable (dropped by a `$2002` read or by clearing the bit) through the CPU's edge detector; the lazy PPU is
  caught up in `end_cycle` when a VBlank edge falls due; `TFZSTATE` v4; gate kept it (chain totals 30 and 35 at
  seeds 0/1 vs 32/24); the FCEUmm parity-fixture replay test is ignored (desyncs).
- 2026-11-05 FQ-01 + FQ-06 + FQ-07 + FQ-08 restored together: 7-cycle reset, PPU from line 0 dot 0, VBlank from
  the first frame, and the frame boundary at the start of VBlank (line 241 dot 1, the hardware-natural point:
  the NMI handler runs in the next frame with its inputs); `TFZSTATE` v5; gate kept it (chain totals 30 and 31
  at seeds 0/1 vs 32/24). No `FQ-` test ignore is left; 12 ROMs need zero-filled power-on RAM (not a quirk).

## 2026-11-05 — FCEUmm quirks: history (the `FCEUMM_QUIRKS.md` registry, retired in plan step 18c)

- **What:** until step 18, zcore reproduced FCEUmm (libretro `fceumm` `e0f3086`, the core the promoted models were
  trained on through stable-retro) wherever it differed from the hardware and the difference showed in the corpus.
  Each difference was a numbered quirk, added behind TetaNES' `Config::fceumm_compat` (branch `bugs`), hard-wired
  at ladder stage Z3 (`a2cc12d`), and listed in `crates/zcore/FCEUMM_QUIRKS.md` with FCEUmm file/line, hardware
  behaviour and removal recipe, so the FCEUmm oracle corpus diffed at zero. Step 18a restored the hardware
  behaviour for every one; step 18c deleted the registry with the oracle. The 13 quirks:

  | ID | FCEUmm behaviour | Restored in |
  |---|---|---|
  | FQ-01 | Two dead PPU frames after reset (no VBlank/NMI) | `82d9666` |
  | FQ-02 | No `$2002` read-before-VBlank suppression race | `403f09c` |
  | FQ-03 | PPUSTATUS flags visible only at instruction boundaries | `403f09c` |
  | FQ-04 | A `$2002` read never cancels an NMI; enabling NMI in VBlank gives a delayed NMI | `403f09c` |
  | FQ-05 | NMI requested 12 dots after VBlank, taken at the next instruction start | `403f09c` |
  | FQ-06 | 0-cycle CPU reset | `82d9666` |
  | FQ-07 | PPU starts at scanline 240, one dot ahead | `82d9666` |
  | FQ-08 | Frame boundary at line 240 dot 1 (now the start of VBlank, line 241 dot 1) | `82d9666` |
  | FQ-09 | Odd-frame dot skip even with rendering off | `1d896d9` |
  | FQ-10 | 512-cycle OAM DMA run inside `STA $4014` | `590328f` |
  | FQ-11 | 4-read DMC DMA | `4b3a71b` |
  | FQ-12 | DMC fetch timed by FCEUmm's per-instruction sound hook | `4b3a71b` |
  | FQ-13 | The PPU I/O latch never decays | `fa207a5` |

- **Gate (round 9):** each restore ran `scripts/port_gate.sh` (every promoted specialist at 20 episodes per start
  state, five chain segments at 40 runs) against two runs of the FCEUmm-faithful build (chain totals 32 and 24,
  floor 12). Chain totals after each restore: FQ-13 26, FQ-09 27, FQ-10 28, FQ-11+12 32, FQ-02..05 30/35 (seeds
  0/1), FQ-01+06..08 30/31. Every restore met the keep rule; the dips (goriya's success at FQ-09 and FQ-11+12,
  ow-zora and d2-rope at FQ-02..05 seed 0, ow-leever-peahat and stalfos-keese-gel damage at FQ-01+06..08) were
  within or next to the baselines' spread (round9.md has every table). All 13 were kept: zcore has no FCEUmm
  compat code left and no test ROM is ignored for a quirk.
- **Upstream TetaNES bugs fixed along the way** (`aae5fa9`, found by `tf trace-diff` against FCEUmm at
  `sword_cave_in_out` frame 300): the PPU's internal OAMADDR reset during sprite fetches went through
  `write_oamaddr` and cleared the I/O latch; a `$2002` read OR-ed its status bits into the latch instead of driving
  them. Both bugs are still in upstream TetaNES `a0a6b17f`; the fixes are hardware fixes, suitable for upstream.
- **Open decision for the owner: power-on RAM fill.** zcore powers on work RAM, PRG-RAM and CHR-RAM filled with `$FF`
  (`State::POWER_ON_RAM`), FCEUmm's fill and the one every corpus movie and start state was recorded with; real RAM
  powers on unspecified, so it is not a quirk. Twelve test-ROM snapshots (`instr_timing` and eleven blargg 2005 APU
  ROMs) were captured by TetaNES with zero-filled RAM: they pass with `$00` and stay `#[ignore]`d ("power-on RAM:
  the snapshot needs zero-filled RAM; zcore powers on with $FF"). Switching to `$00` would un-ignore them but
  changes the boot RAM, so the base movie, start states and trajectories would have to be regenerated again.

## 2026-11-05 — Plan step 18c/18d: FCEUmm oracle retired; zcore self-diffs are the regression suite

- **What (18c):** deleted `oracle/` (the patched FCEUmm build and `tforacle.c`) and `crates/oracle`; `tf`'s FCEUmm
  backend and every command that compared against it (`golden`, `diff`, `show`, `frame-lens`, `trace-diff`, the
  hidden `diff-one`/`golden-one`/`pixel-rows`/`end-room`); the oracle goldens in `corpus/golden/` and
  `corpus/pixel-allowlist.toml`; the FCEUmm-fixture parity tests (`crates/{env,zelda}/tests/parity.rs`, their
  `parity_exceptions.toml`, `crates/env/tests/fixtures/parity/`, `scripts/parity_actions.toml`) and
  `zcore_matches_oracle_over_random_play`. The zcore RGB test no longer compares frame 600 of `title_idle_3600` with
  the oracle golden; it checks the full 256x240 frame, the palette mapping and a non-backdrop pixel in row 0 or
  239. Tests that ran on zcore under oracle-era names were renamed (`zelda` `tests/game.rs`, `env`
  `tests/specialist_env.rs`, `pool` `tests/zelda.rs`). `tf corpus check` keeps the manifest, frame-count and
  `power-on-to-d2` presence checks but no longer replays the D2 movies (recorded on FCEUmm timing, they no
  longer reach Dungeon 2 on zcore). `tf trace` prints one zcore build's instructions per frame for diffing
  two builds.
- **What (18d):** `tf ladder-golden`/`ladder-diff` (all 11 digest domains, zcore only) are zcore's regression
  suite: goldens of the whole corpus in `target/ladder/hardware` before a zcore change, `ladder-diff` after
  (README "Emulator regression suite"). The seven `short` scripted movies' zcore goldens are committed in
  `corpus/golden/` (~1.2 MB) so a fresh clone has a reference; `tf ladder-diff` with no argument uses them.
- **Why:** every quirk is gone (entry above) and the promoted models passed the gates on hardware behaviour, so
  FCEUmm is no longer the reference.

## 2026-11-05 — Asynchronous training collection; per-(env, step) sampling noise; CUDA-graph rollout forward

- **What:** `ppo.Collector` no longer steps the pool in lockstep. It hands every ready env its next action at once
  (`recv(min_ready=1)`), each env fills its own rows of the env-major `RolloutBuffer`, and a rollout ends when every
  env has its `T` steps. The forward runs in `RolloutPolicy`: a private eval copy of the network (weights copied in
  place before each rollout) over a fixed batch of one row per env, captured once as a CUDA graph on CUDA. Bootstrap
  values `V(final_obs)` are computed in one batch after the rollout; GAE is vectorized over envs.
- **Determinism mechanism:** actions are sampled by Gumbel-max (`argmax(log_probs + noise)`) with noise drawn per
  rollout as an `[n, T, NOISE_SIZE]` block from the collector's own `torch.Generator` (seeded from the torch RNG,
  so `--seed` still fixes it), indexed by (env, step); the forward shape never changes, so a row's numbers don't
  depend on which other envs are ready. Episode events are folded into the metrics in env order after the rollout.
  Same seed ⇒ same gameplay and metrics whatever `--threads` or scheduling (tests: `test_train_cli` threads 1 vs N
  on CPU and CUDA, `test_ppo::test_async_schedule_does_not_change_training` with a randomly scheduled pool). The
  CUDA PPO update itself was never bit-reproducible (atomic-add backward kernels), so long CUDA runs still drift
  apart after a number of iterations; CPU runs repeat exactly.
  `ZeldaPolicy.evaluate(..., noise=)` is the new sampling path; without noise it still uses `torch.multinomial`.
- **Not changed:** per-env trajectories, rewards, bootstrap rule, frame-aware GAE and the PPO update. A seeded run
  draws different random actions than before this change (Gumbel noise instead of `multinomial`), so old seeded
  runs don't replay bit for bit.
- **Why:** the lockstep barrier left each env thread on-CPU ~25% of the time; ow-zora p16 went from 304 to
  ~1,500 steps/s (old stable-retro stack: ~920). Numbers and profiles: `docs/performance.md`.

## 2026-11-05 — Asynchronous evaluation and chain runs; job-keyed sampling noise

- **What:** `evaluate.py` and `runner.ChainPool` (behind `eval-chain`, `run.py`, `play_grid.py`) step their pools
  asynchronously like training: each ready env acts at once (`recv(min_ready=1)`), through a fixed-shape forward
  per policy over one row per env (`inference.PoolInference` → `RolloutPolicy`; a CUDA graph per specialist on
  CUDA). `RolloutPolicy` moved from `ppo.py` to the new `triforce/inference.py`. Records and run results are
  still sorted by seed; output formats are unchanged.
- **Pool rows:** two new scalar columns, `job` (the episode's job key: an eval job's or chain run's seed, 0 for
  training, -1 once finished; `pool::Start::job`) and `step` (decisions the episode took before the row's
  observation).
- **Determinism:** sampled actions use Gumbel noise from `inference.keyed_noise(job, step)` (a counter-based
  SplitMix64 function), so a seed plays the same episode or run whichever env or thread picks it up. This replaces
  the Python-cutover caveat (plan step 16) that sampled runs were reproducible only with `threads=1`.
  `--deterministic` is zero noise (each head's argmax). Seeded sampled evaluations and chains draw different
  random actions than before this change, so they don't replay older outputs.
- **Why:** `scripts/port_gate.sh` went from 660 s to 304 s (10 evaluations 291 → 113 s, 5 chain segments
  368 → 190 s); with `--device cuda` 179 s. Details in `docs/performance.md`.

## 2026-11-06 — Finite stall escape: a no-damage counter for training and the watch player

- **What:** one counter, actions in a room since entry or the last damage dealt or taken. Training/eval:
  `no_damage_steps` (default 600, `null` = off) ends the episode `no-damage`, a bootstrapped soft-failure
  truncation. Watch player: `play-zelda.py --stall-steps N` (default 300) makes a game N actions in without
  damage eligible to give its cell to a game further along (the existing replacement/fade path), and ends its run
  `stuck` at 2N, replacement or not. Chains record `no_damage_max` per visit; `eval-chain` keeps no stall budget.
- **Why:** the owner (Nov 4) watched Goriya runs attack while standing still indefinitely (half a heart, clock or
  stunned enemies) and required a finite timeout in training and the player, counting real damage either way,
  not attack commands and not `LingerTracker`'s progress (which ignores damage taken).
- **Evidence:** round 10 §6. 480 chains of the current team: 16 of 9,033 successful room visits had a 300-action
  no-damage stretch and 10 had 600; all 18 `stuck` visits had ≥ 638. Goriya eval at 600: 12 of 480 episodes end
  earlier (2 slow successes at 1,186/1,200 actions), success 78.1% → 77.7%, mean episode 134 → 117 actions.

## 2026-11-07 — zcore speed under a perfect-accuracy gate; `--parallel 16` for training

- **What:** the emulator optimizations of Nov 7 (`bd71234`…`76272ea`: idle-loop skip, per-opcode dispatch,
  sprite-range cache, byte-lane background tiles) are kept because each passed an exact gate: corpus goldens
  0/63 diverging in every digest domain, the 481-state walk 0 of 18,728 digests differing, and an identical
  seeded training digest. Training uses `--parallel 16` when a run has the machine to itself (`train_round.py`'s
  default), 8 each when two rounds share it.
- **Why:** the owner (Nov 7) asked for faster emulation with nothing about the game changing, and for the env count to
  come out of both throughput and convergence. Changes that would alter state that's never observed (skipping
  dead sprite-slot fetches) were left out on purpose.
- **Evidence:** `docs/performance.md` "zcore speed" and "How many envs": env benchmark 1.60× (2,832 → 4,526
  frames/s, same frames and steps); throughput flattens at 16–20 envs; steps to 90% success from scratch don't
  depend on the env count (30/30 runs reached), so wall time is lowest at 12–16.

## 2026-11-07 — Observation schema 2 (the target block); dropped items as shaping targets

- **What:** observation schema 2 adds `target[8]` behind `obs.target` (walking direction to the nearest PBRS target,
  its wavefront distance and pixel offset, whether it is a dropped item). `reward.item_targets` makes every dropped
  item a PBRS target, hearts and fairies only below max health. Both are on for d2-rope and goriya, whose promoted
  models (`r40-obs-s41`, `r40-goriya-obs-s41`) trained with them. Schema-1 checkpoints keep loading (their layout is
  a subset; a network reads only its own keys) and `--load` with `obs.target` widens them, the new inputs starting
  at zero, so families migrate one at a time instead of all retraining at once. `reward.fixed_pickup_reward` stays
  off (no gain on top of item targets).
- **Why:** the owner's heart series (Nov 7): health gained from pickups is the metric. The owner expected the pointer to be "a
  little bit cheating, but almost certainly a big difference"; it was, and it also cut damage roughly tenfold.
- **Evidence:** round 10 §8 (r40): d2-rope from scratch, 2 seeds per arm; D2 chain Dodongo arrivals 44 → 74–87 of
  120, healed per D2 run 0.45 → 1.2, Goriya arrival health 2.1 → 3.0; team full routes 3/6 → 16/29 of 120.

## 2026-11-08 — Every route family on schema 2; item targets only in the dungeons

- **What:** all promoted route specialists are schema-2 models with `obs.target` (widened from their schema-1
  runs and continued 1M steps, or trained from scratch for d2-rope). `reward.item_targets` is on only for the
  dungeon families (d2-rope, goriya, stalfos-keese-gel, wallmaster, boss-aquamentus); the overworld families and
  ow-start use the pointer alone.
- **Why:** in the overworld, drops are mostly rupees and bombs and enemies respawn; item targets there pulled Link
  into fights (more damage after the fairy pond), while the pointer alone improved every overworld family.
- **Evidence:** round 10 §9–§10: hearts healed per chain run 0.45–0.59 → 1.2–2.0; Dodongo arrivals per 120 runs
  D2 44 → 74, post-D1 12/18 → 43/61, full 3/6 → 27/46.

## 2026-11-08 — Power-on RAM $00; fresh retrain of the whole team

- **What:** zcore powers console and cart RAM on with $00 (was $FF, FCEUmm's fill). State files bump to version 6;
  every start state and curriculum trajectory was regenerated, and the whole team retrains from scratch (round 11,
  `r44-fresh`: 8M steps per family, `--parallel 16`, early stop only at 0.99 balanced success).
- **Why:** the owner's call (Nov 8). The hardware leaves the fill unspecified; Zelda never reads RAM it hasn't written,
  and twelve TetaNES test ROMs only pass with $00 (now un-ignored).
- **Evidence:** round 11 §1: the old goldens diverge only in RAM/CHR at frame 0; the scripted movies re-record
  byte-identical; the old team on the regenerated states reproduces its chain results exactly (74/43/61/27/46 of
  120).

## 2026-11-08 — The d2-first route; route-order triforces, heart waypoints, three new overworld families

- **What:** `routes.yaml` gains `d2first` (the owner): wood sword, east along row 5 to Dungeon 2 at 3 hearts, Dodongo
  and the D2 triforce, the 0x2c take-any cave's heart container (bomb the rock wall), the white sword at 0x0a, then
  Dungeon 1 with the boomerang through the D1 triforce, where the route ends. Objectives take a route's triforce
  steps in route order (milestone1 is unchanged: its only triforce step is D1's). `waypoint: heart` makes a cave's
  heart container a stop; leaving its room without it, or taking the potion, is `missed` (no correct exit; a chain
  run fails). game.yaml gains `bomb_secret` (the rock wall's tiles are the cave entrance) and `treasure_tile` (a
  cave ware off the middle). 0x2c is `requires_bombs`. New families `ow-lynel` (0x0a and its cave), `ow-tektite`
  (0x1a) and `ow-boulder` (0x17–0x19), not trained yet.
- **Why:** the owner (Nov 8): a route that takes Dungeon 2 first, never the fairy, and reaches Dungeon 1 with the white
  sword. The white sword needs 5 heart containers, hence the required heart; Lynels, Tektites and boulders need
  their own skills.
- **Evidence:** `docs/routes/d2first.md` (route table, emulator checks of every new room, the 0x2c secret, states).

## 2026-11-08 — Reset onto d2first: one route, route-step objectives, `retreat`

- **What:** `d2first` is the only route (the owner). `milestone1`, `milestone1-fairy`, spliced routes (`base`/`replace`),
  the fairy waypoint, `terminal` exits and the `ow-leever-peahat` family (0x29–0x2b, milestone1 only) are gone;
  0x39, 0x48, 0x49 and 2:0x6d are untagged; 0x2c and its heart cave moved to `ow-tektite` (with bombs). Dungeon 1
  follows milestone1's key-room path (0x73 W, 0x72 back, 0x73 E, 0x74 back, 0x73 N) although Link carries D2's
  keys. `GameCompletion` now follows the route step by step: the step entering Link's room from the side he came
  in, with the route's progress there (triforce pieces and sword), decides the correct exit (plus alternates
  replacing its next room); off the route (or on cave/stairs/triforce steps) the key-aware shortest path to the
  target still applies. `start_route` picks the step the same way. A route step may name a `retreat` exit: 0x0a
  before the white sword may leave S (the owner) — a one-room episode ends `retreat`, whose outcome each specialist sets
  in `endings:` (default the new `neutral` outcome: no terminal reward or penalty; `ow-lynel` ships with
  `soft-failure`, like a wrong exit, for the first baseline); a chain records the room as `retreat` and goes on
  (0x1a without the white sword is off the route, so its objective sends Link back N), up to 3 retreats per run
  (the 4th ends it `retreat-limit`). Every start state was rebuilt on
  d2first as chains 0–2 (plus D1's bow-side rooms 0x33/0x23/0x22 via `entry_states path` from `1_43w_N`), and every
  curriculum re-explored. The heart waypoint reads the overworld room flags directly, so a Dungeon 1 state knows the
  heart was taken.
- **Why:** the owner (Nov 8): reset onto the d2-first route and retrain every family from scratch on it — first a baseline
  with the current training setup, then his training ideas. One route means no route-only machinery to keep.
- **Evidence:** `docs/routes/d2first.md` (the owner's answers, states, explore results); tests
  `objectives::dungeon_1_entrance_follows_the_route_steps`, `lynel_room_retreat_and_return`,
  `specialist_env::the_d1_entrance_follows_the_route_steps`, `leaving_the_lynel_room_south_is_a_neutral_retreat`,
  `chain_explore::lynel_retreat_continues_the_run`.

## 2026-11-09 — The bow detour on d2first; underworld cellars as sub-rooms; `trap-room` and `equipment-room`

- **What:** d2first's Dungeon 1 now detours for the bow (the owner): 0x43 from W goes N (was E) through 0x33 and 0x23 to
  the blade-trap room 0x22, pushes its west block N or S, takes the stairs down to the item cellar 0x7f for the bow
  (`waypoint: bow`), climbs out and goes back 0x22 E → 0x23 S → 0x33 S → 0x43 E → 0x44 (steps 55–63). A cellar is
  modelled as a sub-room like a cave: `MapLocation.in_cave` under the cellar's own room id (`GameView::in_cellar`,
  mode 9; game.yaml/routes.yaml `in_cave: true`), entered `S`, left `cave`, exit N up its ladder (`Room` exit: the
  top row). The executor skips mode 9's entry (until IsUpdatingMode turns on); `can_link_move` skips the doorway and
  room-bound rules in a cellar (as the game does); a cellar's room state now carries its attr-E item, so the bow
  fills the treasure slot. `StepProgress` tracks the bow, so the detour's rooms without it are off the route and lead
  back to the cellar. game.yaml `push_block: [N, S]` on 0x22: while the block is pending the objective points at the
  push spots instead of the walled-in stairs; `reward-pushed-block` pays for a push in a listed direction (0x22 has
  no block secret trigger: its stairs are there from the start). New families `trap-room` (0x22) and
  `equipment-room` (the cellar); 0x33/0x23 stay in stalfos-keese-gel/goriya, now on the route twice each.
- **Why:** the owner (Nov 9): add the bow to the route; blade-trap rooms and item cellars ("all equipment rooms are
  pretty much the same") get their own families. A sub-room flag reuses every cave rule (entries, exits, state
  names `1_7fcave_N`, Python `:cave` keys) instead of a second location kind.
- **Evidence:** `docs/routes/d2first.md` "The bow detour" (emulator and disassembly checks); tests
  `objectives::bow_detour_block_stairs_cellar_and_back`, `ported_observation::bow_cellar_observation`,
  `game_map::tests::bow_cellar_hangs_under_0x22`, `objectives::tests::route_progress_takes_the_bow_in_the_cellar`,
  `specialist_env::route_room_only_offers_its_route_exit`,
  `tests/test_game_map.py::test_the_bow_detour_goes_north_from_0x43_and_back`.

## 2026-11-09 — Whole overworld, the mazes and Dungeon 3 mapped (data only)

- **What:** game.yaml now holds every overworld room 0x00–0x7f (exits walked in the emulator, ROM monster lists,
  `entrance:` cave/secret blocks, `edge_spawn`, `raft_exits`) and Dungeon 3 (18 rooms + the raft cellar 3:0x0f, bomb
  walls as exits, `trigger`). The mazes 0x1b (N×4 → 0x0b) and 0x61 (N W S W → 0x60) live in code
  (`game_map::MAZES`), mirrored by game.yaml `maze:` blocks checked at load; a synthetic `maze` exit and
  `GameMap::exit_direction` (MazeStep $52F) let objectives and the observation point at the sequence's next
  direction; a routes.yaml step through a maze's sequence is a load error. 3:0x4c and 3:0x4d are `requires_bombs`
  (the owner). No route, family or tag changed; existing entries kept verbatim.
- **Why:** the owner (Nov 9): map the world before the D3 route; the mazes never change, so code owns them.
- **Evidence:** `docs/routes/overworld.md`, `docs/routes/d3.md` (the owner's D3 directions walked end to end in the
  emulator), tests `game_map::tests::{mazes_load_with_their_loops, maze_sequences_follow_check_mazes,
  maze_exit_direction_follows_maze_step, maze_yaml_and_routes_are_checked, whole_overworld_is_mapped,
  d3_boss_room_and_lees_route}`.

## 2026-11-09 — Cheated items: one ledger for bombs, keys and rupees

- **What:** `env::bombs::BombLedger` became `zelda::cheats::CheatLedger` over a closed set of items (`CheatItem`:
  bombs, keys, rupees), one rule for all: where the room needs an item (`cheats::needs`: a bomb in `requires_bombs`
  rooms; a key when the route step's edge exit is a still-locked door and no key treasure of the room is left to
  take first; the new game.yaml `requires_rupees: N`, which no room sets yet) a count below the need is topped up
  and the top-up is granted; falls use the grant first (cheated uses), natural rises repay it, leaving the room takes
  back what is still granted. Metrics renamed to one scheme, no aliases: training `cheated/<item>` (`bombs/used`
  stays), eval `cheated: {…}` records, per-visit `cheated_<item>`, `mean_cheated_<item>`,
  `cheated_<item>_per_visit`, chain `RoomRecord.cheated_<item>`, `chain_summary` `cheated_<item>` /
  `runs_with_cheated_<item>`, room events `cheated`; the watch player's footer reads `cheated: 2 bombs, 1 key`.
  Chain `keys_in/keys_out` and visit `keys_gained` count natural keys only.
- **Why:** the owner (Nov 9): the route always has enough keys, but a model can spend one on the wrong locked door (D3's
  0x4b) and strand the run; shops on later routes need rupees. "Well designed, not ad hoc": one mechanism, not a
  copy per item. Bomb behaviour is unchanged.
- **Decisions made while the owner was away:** the key need asks the route step (`GameCompletion::route_edge_exit`, the
  step the objective will pick for the state), so off-route rooms get no key; the magic key needs none; a door whose
  opening animation runs (`$54` 6–8, `$55` bit) is no longer locked, since the game spends the key a few frames
  before the tiles change (measured on 1:0x33: without it a second key was granted and taken back on leaving); the
  rupee need waits while a rupee change is pending (`$67D`/`$67E`); a natural rise repays the grant unit for unit
  (bombs: a pickup over the cheated bomb makes it natural, as before); `used` is tracked per item but only bombs
  used is reported; zelda-map shows a cheated row only when non-zero.
- **Evidence:** tests `cheats::tests` (grant, use, natural gain, take-back, the key-treasure-first rule, rupees,
  independence), `specialist_env::locked_route_exit_cheats_a_key_once_the_rooms_key_is_taken` (1:0x33 on zcore:
  no key while the treasure key is left, one after, the N door takes it as one cheated key, leaving S takes an
  unused one back), `specialist_env::requires_bombs_room_cheats_one_bomb_and_counts_it_when_placed`,
  `game_map::tests::requires_rupees_is_an_optional_byte`, Python tests for the renamed metrics, aggregates,
  `chain_summary` and the footer.

## 2026-11-09 — d2first goes on to Dungeon 3 and ends on its triforce; route-step treasure rules; bomb-wall exits

- **What:** after the D1 triforce (which warps Link to 0:0x37) the route walks 0x37 E, 0x38 S, 0x48 S, 0x58 W, 0x57
  W, 0x56 W, 0x55 S, 0x65 W, 0x64 W, 0x63 S, 0x73 E to 0x74 and into Dungeon 3, then the owner's directions (`W N N W W N
  S S`, the raft cellar 3:0x0f, `N E E N E E` with 0x4c's E wall bombed, N): steps 68–97, ending on the D3 triforce
  (`chain::Route::final_triforce` = 3). routes.yaml steps take `treasure: skip` or `treasure: {if_bombs_below: N}`
  (`game_map::TreasureRule`, read live by `GameCompletion::dungeon_room_objective`; absent = take the treasure, as
  before): 0x69 skips its bombs on both visits, 0x5b on its first, and on its last takes them only below 4 bombs.
  `StepProgress` tracks the raft (`waypoint: raft` on the cellar step). A step leaving through an intact game.yaml
  bomb wall targets its bomb spot (`objectives::bomb_spot`: 16 px short of the wall's entry in
  `asm:Bomb_WallHotspotsX` and `asm:Bomb_WallHotspotsY`, so the bomb Link places 16 px ahead lands on it; the
  game wants it within $18 px); the map objective's cache key holds the intact walls, so the doorway becomes the
  target once it opens. New families
  `ow-leever` (0:0x48), `zol` (3:0x7c, 7b, 6b, 49, 4b, 3d), `darknut` (3:0x5b, 59, 69), `boss-manhandla` (3:0x4d);
  `trap-room` gains 3:0x5a and 3:0x4c (and bombs, for 0x4c), `equipment-room` the raft cellar, the overworld families
  0x57/0x64 (ow-octorok), 0x55/0x56/0x65 (ow-zora), 0x63/0x73 (ow-moblin), 0x74 (ow-tektite).
- **Why:** the owner (Nov 9): route on to D3 after D1 and beat it; skip the Darknut room above the raft cellar's treasure;
  take the central Darknut room's bombs only on its last visit and only below 4 bombs (D4 needs 2); Manhandla with
  bombs. The default stays "take the room's treasure", so every earlier room behaves as before.
- **Decisions made while the owner was away:**
  - The overworld walk: every shortest way (11 rooms) passes 0x48 (0x37 leads only E, 0x38 only S toward D3) and
    0x64 (its potion shop's mouth is open: walking in is a wrong exit). 0x55's W third is cut off from its E part
    (tile columns 10–13 impassable in every row; found when Go-Explore stalled there), which rules out the ways
    through 0x54/0x53; of the two left, the one through 0x57/0x56/0x55/0x65 meets one open cave (0x64), the one
    through 0x68/0x67/0x66 two (0x66's shop too).
  - Families by enemy: 0x48 (Red Leevers ×4 and a Zora) is a new `ow-leever` (Leevers burrow and surface by Link;
    nothing else on the route does); Zol rooms are a new `zol` rather than `stalfos-keese-gel` (Zols are not D1's
    Gels, and the trained D1 model stays untouched); D3's empty entrance hall and triforce room join `zol`, as D1's
    and D2's join their dungeon's main family; the Darknut rooms are `darknut`; 0x5a (traps + Keese) and 0x4c (traps
    + Zols + the bomb wall) are `trap-room`, which therefore has bombs on (0x22 and 0x5a get them too).
  - `darknut` draws bombs 0–8 at reset (bombs stay unusable there), so 0x5b's last visit trains both sides of its
    rule; route-true states reach it with 5 or 8 bombs, i.e. leaving N.
  - `ow-tektite` succeeds on `enter-room:3:0x7c` like ow-octorok's dungeon stairs; `zol` on `triforce-collected`.
  - `skip` ignores the treasure entirely (no fight, no pickup target) even when it shows; the stairs and exits are
    the objective.
- **Evidence:** `docs/routes/d3.md` "The route", `docs/routes/d2first.md`; tests
  `objectives::d3_treasure_rules_skip_and_take_below_four_bombs`,
  `objectives::d3_bomb_wall_exit_targets_its_bomb_spot_then_the_doorway` (zcore: one bomb from the spot opens
  0x4c's wall, Link walks through into 0x4d), `objectives::tests::{route_progress_takes_the_raft_in_the_d3_cellar,
  waypoints_apply_between_their_triforces}`, `game_map::tests::{d2first_route_connects,
  treasure_rules_parse_and_reject_typos}`, `chain::tests::routes_load`,
  `tests/test_game_map.py::test_dungeon_3_follows_lees_directions_with_the_treasure_rules`.

## 2026-11-09 — Inference moves to Rust; rollouts in one call; search only for training

- **What:** a Rust CPU forward pass of the policy (`crates/policy`, current model config only), run by the pool's
  workers: training collects a whole rollout per call, eval/chains/the watch player use the same in-pool policy.
  The learner, GUIs and scripting stay in Python (`docs/all-rust.md`). The look-ahead's credit settles off the step
  loop on idle workers (the owner's continuation queue) once the endings use observed effects only. Plays can be stored
  as seed + actions and replayed with the probabilities shown at the time. Search (better-play §2) is a training
  job only; the agent always acts from the policy. Design: `docs/rust-actor.md`.
- **Why (the owner):** one call per rollout instead of per step; search needs many inferences per real step; plays must
  replay exactly (play-zelda recording results and actions, not observations).
- **Determinism:** Rust ↔ Rust bit for bit (batch- and thread-invariant), Python ↔ Rust within tolerance; episodes
  and plays reproduce, whole training runs don't (non-goal). The learner recomputes `logp_old`/values itself.
- **Rejected:** checking `stuck`/`no-damage` only at rollout ends (episodes would depend on rollout length; eval
  and chains have no rollouts); GPU inference from Rust (cross-worker batching and kernel-launch overhead for a
  ~5 MFLOP network; the CPU forward is small next to a ~1.9 ms env step); loading old checkpoints (fresh retrain).

## 2026-11-09 — The Rust actor as built: one acting path, replay files, observed endings

- **What:**
  - The pool acts only through an in-pool actor: `rollout` for training, `play` for evaluation, chains and the
    watch player. The per-step `recv`/`send` path, `triforce/inference.py` and the `--device`/`--cpu` options of
    evaluate, run, eval-chain and play-zelda are gone (no caller left).
  - The `linear` grid encoder is gone: Rust runs the current conv architecture only.
  - Replay files (`triforce/replay.py`; `evaluate --plays`, `eval-chain --plays`, `play-zelda.py --plays`): the
    task, model checkpoints and hashes, backend, `git describe`, a game/route data hash, and per episode its key
    and base64 actions. A replay recomputes every decision's log-prob, entropy and value bit for bit.
  - Endings, linger, the chain stall counter and visit metrics count observed effects only (`Change.observed`); the
    look-ahead feeds rewards and nothing else, so evaluation and chains skip it.
- **Why:** one way to act (the owner: inference in Rust, no per-step round trips); plays that replay exactly; the
  look-ahead costs 12–35% of step time in beam/bomb rooms under attack-heavy play and only rewards need it.
- **Deferred look-ahead in training (the owner, Nov 9):** "profile first, then decide". Moving the training look-ahead
  off the step loop needs a deferred critic, separate emulators and helper threads; it is decided from the VII.7
  profile (`docs/rust-actor.md` item 4).
- **Evidence:** tests: thread-invariant rollouts and plays, replays bit for bit (also in a fresh process), the same
  game, endings, linger and visits with the look-ahead on or off.

## 2026-11-09 — Training overlaps the update with the next rollout; the deferred look-ahead is not built

- **What:** `PPO.train` runs the next rollout during the PPO update, with the pre-update weights (one update of
  policy lag). The learner recomputes `logp_old` with its current network (the acting policy's log-prob made the KL
  early stop spend its budget on the lag). The policy forward got AVX kernels (0.77 → 0.31 ms/observation).
- **Why (the owner):** a ~1.5× estimate; "yes, overlap rollout with ppo update. It only becomes a question sub-20%
  speedup. It only becomes iffy sub 15% speedup." Measured +20–45% (`docs/performance.md`, Nov 9).
- **Deferred look-ahead (VII.5b), decided by that rule:** not built. It only fills idle worker time (the rollout
  barrier, 13–32% of a p16 rollout) with look-ahead work (12–35% of step time in beam/bomb rooms, little
  elsewhere), and the overlapped update now uses spare cores too; expected well under 15% for a deferred critic,
  settlement queue, separate emulators and helper threads. Backlog, with the barrier's other fix (more envs than
  threads, work-stealing).

## 2026-11-09 — Inference stays on the CPU (no GPU backend)

- **What:** the Rust CPU forward (`crates/policy`) is the only backend for training, evaluation, chains and the
  watch player.
- **Why (the owner's rule: GPU better for both → GPU; for mass play only → both; CPU better for both → CPU):** the forward
  is ~10% of CPU in uncapped 128-game play (zcore 86%) and ~8% of rollout CPU in training, so a GPU could at most
  win that back, by making workers wait on cross-worker batches with a second set of numerics. 128 games at 60 fps
  use about a tenth of the machine. Evidence: `docs/rust-actor.md` "GPU vs CPU inference".

## 2026-11-10 — Fresh team r56 promoted; act mode per model (better-play §6b)

- **What:** the r56 team (every family from scratch on the Rust-actor stack) is promoted. Each run dir may carry an
  `act` file (`sample`/`argmax`, `promote --act`), which evaluation, chains, `run` and the watch player follow;
  15 families act by argmax, goriya, moldorm, stalfos-keese-gel, zol and darknut sample.
- **Why:** argmax loses 5–28% fewer hearts per room in every family with damage, but loops (`stuck`) where the policy
  has no good answer; the chosen mix wins D2 arrivals 102 → 115 and D3 arrivals 11 → 21 of 120 from the start
  (round16.md §3). goriya was argmax in the first mix and looped in D1's 0x23 in chains, so a mode is only kept after
  a chain check.
- **Better-play tooling merged** (`55ef7ab`): yardstick, act mode, entropy annealing, outcome fine-tuning, best-of-N,
  SIL, Gumbel search + expert iteration, PLR, PPG, chain harvesting, `exit_health_weight`; all off by default.

## 2026-11-10 — Self-imitation learning in the team (better-play §3); the other better-play ideas not kept

- **What:** 11 families (ow-octorok, ow-zora, ow-moblin, ow-lynel, ow-boulder, equipment-room, d2-rope, goriya,
  stalfos-keese-gel, darknut, zol) are promoted as `r57-sil-s60`: their r56 run continued 1M steps with
  `--sil-coeff 0.1`, each kept only where its paired evaluation was not worse in success and lost fewer hearts.
- **Why:** SIL was the only one of the one-family arms better than the control over three training seeds (goriya,
  moldorm). The team with it reaches Dungeon 3 in 34/120 runs from the start and completes the route 4/120 (with the
  act mix alone: 21 and 1; round16.md §7).
- **Not kept** (round16.md §4–§6): entropy annealing, outcome fine-tuning, best-of-N, PLR, PPG, the exit-health
  weight, harvested handoff states, Gumbel expert iteration. The flags stay (all off by default).

## 2026-11-10 — Review fix-up decisions (the owner)

A whole-repo review (`target/review-ledger.md`, 192 findings) is being worked through (round17.md). The owner's decisions:

- **Retrain:** one full retrain of every family from scratch after all fixes; no continuation of current models.
- **SIL:** on from the start of that retrain (`--sil-coeff 0.1` in every family).
- **F016:** bombs are legal only in game.yaml `requires_bombs` rooms, in `SpecialistEnv` and in chains.
- **F038 + F067:** a Hazard class (boulders $20/$1F, traps $49/$4A, Bubbles $2B–$2D): not enemies, not fight
  targets; true non-entities leave the enemy and projectile lists; one jump-table classifier shared by the game
  model, executor, `room_state` and observation; an emptied hazard or diving-Zora slot is not a kill.
- **F132:** `descend()` picks only legal steps (the first via `can_link_move`); no schema bump; `Wavefront::compute`
  unchanged.
- **F160:** walk to the grid first; an off-grid perpendicular attack holds `ObjDir` until `$394 == 0` (≤ 6 frames).
- **F182:** mask every attack option the game ignores (busy weapon slot, sword blocked, outside `Link_BorderBounds`,
  Link in an item/catch state).
- **F187:** zero the observation's selected-B-item slice; layout and size unchanged.
- **F094:** carry `just_exited_cave` through loads; extend it to dungeon mouths (0_37c, 0_3cc), cleared once Link
  leaves the mouth tile.
- **F105:** decode `$4C`/`$52E` and mask SWORD and BEAMS while the sword is blocked; no observation bit.
- **F040 (+F101):** reset the observation builder on one_room entries in chains; training unchanged.
- **F078:** the no-progress timeout follows `max_steps`.
- **F092:** bomb pickups pay like other item pickups (bombs in the equipment value); cheat grants don't count.
- **F111:** no code change; the fight-room PBRS term is documented as an approach reward, plus a backlog experiment.
- **F157:** a chain run ends as a failure on its 20th wrong exit into a tagged room.
- **F173:** a cheat grant is used first; a natural pickup leaves the grant alone.
- **F185:** start-state draws: 0.15/N uniform floor + 0.85 · decayed mean badness / Σ; round-robin warm-up kept.
- **F158:** every selector starts at a random offset from the env's rng; the >128-state case is fixed.
- **F069:** `harvested_fraction` defaults to 0.0; training logs the harvested dir, count and fraction and warns
  when the count is non-zero.
- **F140:** the early stop balances over seed start states only; harvested results are logged separately.
- **F071:** in-flight metrics, per-start cohort rates for the early stop, guards, and every candidate stop
  confirmed by an evaluation (50 sampled episodes per seed state); no `best.pt`, no time-based window.
- **F088:** a `--load` continuation resumes the loaded run's curriculum when the trajectories match.
- **F172:** training into an existing run dir sets the old files aside; a same-dir `--load` appends metrics.
- **F084:** the PPO update is all-or-nothing (snapshot, restore on `BaseException`).
- **F130:** exact per-state counts over whole recent cohorts covering at least the window.
- **F167:** minibatches by `torch.tensor_split`; the KL rollback stays on the last minibatch.
- **F180:** search simulations act by argmax.
- **F025:** no promotion by default (`--promote`); the round summary keeps the previous promoted ids.
- **F027 + F125 (+F126):** every reader checks the act mode; `eval.json` only for a canonical run, else
  `eval-<...>.json`; `set_act_mode` renames a mismatching `eval.json`; all writes atomic.
- **F007:** `entry_states build` defaults to `--chains 0,1,2`.
- **F011:** a missing ROM fails tests by default; `TRIFORCE_ALLOW_NO_ROM=1` skips; one ROM helper per language.
- **F066:** pre-r56 checkpoints load again (`grid_encoder: 'conv'` accepted and dropped).
- **Deletions:** `specialists/arms/` (F033), `scripts/old_stack_sps.py` (F044), `--capture-states` and its
  machinery (F164; `set_capture_pre_entry` stays for `--harvest`), `--demo*`, `triforce/demo.py` and
  `scripts/behavior_clone.py` (F192; `PPO.demo_batch` stays), the round-10 scripts (F049–F053, F060).
- **Accepted as recommended:** F017 (golden staleness covers the base-movie chain), F089 (desynced milestone1
  movies dropped, chain recordings replayed as goldens), F152 (only still-playing hidden games take a cell), F178
  (cellars drawn with their entrance), F018 (doc edits as written).

## 2026-11-11 — Fresh team r61 promoted (review fix-up, round 17)

- **What:** every family retrained from scratch on the review-fixed code, rebuilt states and re-explored curricula,
  with SIL (`--sil-coeff 0.1`) and `--stop-success 0.99` (early stops confirmed by an evaluation), and promoted.
  Act modes: argmax for 16 families; sampling for stalfos-keese-gel and zol (argmax 3–6 points worse in single
  rooms) and for darknut and d2-rope (argmax looped in chains: more than 5 `stuck` endings across the six
  segments). The replaced team is listed in `target/r61/promoted-before-r61.txt`.
- **Why:** the fixes change what a model observes and may do (object classes, attack masks, bombs per room, the
  cave-mouth flag, target directions, the zeroed selected-item slice), so the old models no longer matched the code.
  Against the old team on the fixed measurement code (B1): D2 89 → 100, after D2 34 → 92 (the 0x0a bounce is gone),
  from the start to D1 14 → 55 arrivals of 120; D1 115 → 80 is the one regression (round17.md §5).

## 2026-11-11 — Versioning, power-on starts, TFREPLAY replays, headless play, the golden path (the owner)

- **Version `1.3.1.0`** (`VERSION`; MAJOR.dungeons.model-breaking.revision; AGENTS.md "Versioning"). Every run
  dir carries the version that saved it; a model whose first three numbers differ from the code's (or with no
  stamp) is refused unless `--allow-incompatible-models`. Models are not checked in (too large; a backup
  strategy comes later).
- **A run can start from console power on** (`zelda::power_on`, `--power-on --name --delay`): the title screen,
  an idle on the file-select screen, the name entry, the game start, by controller inputs alone. The idle
  (0..=32766 frames, the period of the game's random numbers minus one) is the run's only randomness; the game's
  random numbers are never written. Fifteen saved machine states (`triforce/states/power_on`) skip most of the
  idle; a run is the same with or without them.
- **New replays replace both old recorders** (the `--plays` action files and the pool's `movie` event):
  `TFREPLAY`, one binary file per run that replays bit for bit on the emulator alone, with its own integer
  version (0). `TFMOVIE` stays for the scripted corpus and the goldens. Chosen by the owner: the decision stream is the
  whole factored joint (91 × f32); state blobs are zstd `TFZSTATE` files (a keyframe is a loadable state);
  streams are not compressed; chain rewards are scored by the code training uses; `play-zelda.py` gets flags
  only (no golden mode, no playback UI).
- **Play is stochastic by default** (`play-zelda.py`, `zelda-headless.py`, the golden path: `--act sample`;
  `--act argmax|model` are options); evaluation keeps following each model's registered act mode.
- **Golden path:** games race to the next triforce; the first to stand on the overworld with it is the
  checkpoint every game restarts from. The games of a segment differ only by policy sampling: no memory write
  and no inserted frame at a checkpoint.
- **The action executor keeps writing memory for attacks** (the owner, Nov 11): Link's facing (`$98`) and the selected
  B item (`$656`) are set directly instead of through the d-pad and the inventory screen, and a replay records
  those writes as edits (184–217 in a golden path). Runs made of controller inputs alone are not a goal.
- **Decided while building (not the owner's; say so if they should change):**
  - `--stop-at step:N` ends a run only when the step's room is entered by the route's own exit. A wrong exit can
    land in that room with the step's progress (measured: 8 of the 15 one-move segments from shipped states that
    reach their next step's room do it through a wrong exit, e.g. leaving Dungeon 1's
    0x72 at once without its key reads as step 48); counting that would make "wins" of runs that skipped a room's
    objective.
  - `zelda-headless.py` exits 1 when a run ended in an error (as `eval-chain` does), even if COUNT replays were
    saved; a golden path that fails a segment is still saved, under the failed run's ending.
  - `replay_stitch` renumbers reward terms instead of requiring equal term tables (terms are numbered by first
    use, so two segments rarely agree).

## 2026-11-11 — play-zelda plays replays from queues, not live games (the owner)

- **What the owner asked for:** the GUI driven by queues of replays that a background thread in Rust fills: `success`,
  `stuck`, `died`, `random` (a copy of any run, so it is not skewed by what the others take) and `best` (a heap
  like the old "best on screen": furthest, most hearts, shortest), about 32 entries each; taking a `best` run
  queues `parallelism × missing` runs and keeps the best of them; the simulations pause once every queue is
  full; a single replay file plays on loop; a folder's top-level replays go round, as many as there are cells;
  a golden-route mode; argmax or random acting chosen at startup, with the game's random numbers perturbed when
  a start state is loaded so that argmax runs differ. "Don't ask, build it, freestyle."
- **Built:** `crates/theater` (queues, feed thread, playback screen), `play_grid.ReplayGrid`, `play-zelda.py`
  (`docs/architecture.md` "Watching"). The live-game grid (`GameGrid`, `--games`, the swap-to-a-better-game
  logic) is gone.
- **Choices made while building (say so if they should change):**
  - `best` ranks a win first, then the furthest route step reached (not rooms entered: wandering and retreats
    inflate those), then hearts at the end, then frames counted from the moment the models took over (a
    power-on run's idle doesn't count).
  - `best` hands out runs once it was half full (16 of 32), not full, so the first picture comes sooner (with
    the trained team from the start state, 8 games, the round training: 11 runs had finished after 9 s and 32
    after 18 s); the heap only gets better from there.
  - **Patience** (`--patience`, default 64): a queue for an ending that hardly happens (a full-route win is 5–9%
    of runs, `stuck` rarer) would keep `--parallel` cores simulating for good, next to a training round. After
    64 finished runs in a row that no queue took, the simulations wait for the next run to be taken.
    `--patience 0` is the literal rule (run until every queue is full).
  - A cell's next replay loads behind the result of the one that just ended, so a power-on run's idle (up to
    32,766 frames to skip) doesn't show as a blank cell.
  - Golden paths are a source like the queues (`--show golden`, key `g`): made in the background while fewer
    than one per cell wait, failed paths dropped, the strip showing the leg.
  - Argmax: a start state's load already redrew the random numbers per seed (measured: 4 of 4 argmax runs from
    `start` differ). New: the same redraw at a golden path's checkpoints unless every model samples
    (`Route::redrawing_rng`), so `--golden --act argmax` works (16 runs, 9 s, verifies); from power on the idle
    delay is the only randomness, so `play-zelda.py --act argmax --power-on --delay N` is refused.
  - `play-zelda.py` sets torch to one thread: the models act in Rust, and torch's default thread pool made
    loading the team take about 20 s next to a training round (backlog, Driver).

## 2026-11-11 — The early stop waits for hearts too; chains measured with 1000 runs (round 18)

- **What:** a confirmed early stop also needs the hearts lost per episode in its confirmation evaluation to have
  stopped improving (`--stop-hearts-delta 0.02`, `--stop-hearts-gap 50`, both defaults; 0 turns it off). The team
  was continued under that rule and promoted where better (round18.md §2); chains are measured with 1000 runs per
  segment (the owner). `triforce.train --device` defaults to `cuda`; CPU training is opt-in (`--device cpu`, the owner).
- **Why:** stalfos-keese-gel stopped after 4 minutes at a confirmed 99% success while still losing hearts it went
  on to stop losing (+0.10 → −0.07 per episode), and that cost Dungeon 1 115 → 80 of 120 in chains. Success alone
  can't see it. With the rule and the continuations every chain segment is back at or above the previous team.
  120-run chains have ±8-point intervals; the differences that matter here are a few points.

## 2026-11-11 — Sound, videos and the controller overlay (the owner)

- **What the owner asked for:** sound when watching replays: in `play-zelda.py` one cell is heard, the top left one
  at first, with a yellow frame; `S` turns sound off and on; a click on another cell moves the sound there.
  `create-video.py`: a grid (1x1 by default) and a list of replays, at least one per cell, rendered as
  `play-zelda.py` shows them but finite, the last screens held until every replay is done; `--sound` adds the
  sound of the middle cell, or of the top left one when the grid has no middle. A controller overlay in the top
  right of the picture, over `-LIFE-`: a translucent grey pad whose buttons light up opaque white while held.
- **The owner's answers and later instructions:** `S` is sound and the success queue moves to `W`. Extra replays of a
  video play next in whichever cell is free. Sound is muted unless the cells play at the console's speed. The
  heard cell is framed in videos too. The controller is off unless `--controller`. No frame around a lone cell
  (1x1), in the viewer or a video; while sound is muted or off the frame is hidden. The strip under a cell
  loses the golden path's leg and Link's hearts (they are on screen).
- **Built:** `crates/zcore/src/sound.rs` (the synthesizer and the bus tap), `replay::Player` sound and buttons,
  `theater::{speaker, overlay}` and the heard cell of `theater::Screen`, `triforce/play_view.py` (the window,
  moved out of `play-zelda.py` so the video uses the same one), `triforce/video.py`, `create-video.py`
  (`docs/architecture.md` "Sound", "Videos", "Watching").
- **Choices made while building (say so if they should change):**
  - **Sound is computed beside the emulator, from the APU register writes, and no sound state enters
    `MachineState`.** zcore dropped its synthesizer at ladder stage Z4; putting channel state back into the
    machine would change the state format, every state file and every replay's embedded states. The price: a
    replay that starts from a savestate has no sound registers to start from, so each voice comes in with its
    next note (backlog: record the registers with a replay's states). A power-on replay has everything.
  - The sound device is opened in Rust (`cpal`), not through Qt: the cell's thread makes the samples, and the
    venv's `pyside6-essentials` has no QtMultimedia. Building the module now needs the ALSA headers.
  - The device and the frame clock drift apart, so the heard cell makes its samples at the device's rate ± 0.5%
    to stay about 60 ms ahead of it; that is the added latency.
  - Moving the sound to another cell starts from the registers that cell's game last wrote and the machine's
    own length counters, so its music is there at once rather than voice by voice.
  - `--no-sound` starts the viewer silent; `--benchmark` is always silent.
  - The controller is drawn into the frame at the console's resolution (62 x 24 pixels at x 182, y 14), in
    Rust, so it scales with the picture, is the same in the viewer and in a video, and can't be a frame late.
  - Videos: `OUT` is the first argument (as in `zelda-headless.py`); H.264 CRF 18 yuv420p at the console's
    exact frame rate, AAC 192 kbit mono 48 kHz; the container follows the file name; default scale 2 as in the
    viewer; a result is held 3 s as in the viewer, the last one too, then the video ends.

## 2026-11-11 — The endless 0x4c/0x4d bounce: off-route objectives and a bounce limit (the owner)

- **What the owner asked for:** walking back and forward once or twice is fine; the infinite bounce is not.
- **Cause:** off the route, when no shortest way to the target left through a route exit, the objective took the
  route's exits of every step in the room, whatever Link held. A run that left 0x77 without the sword was led
  along the whole route to 0x4d, then sent W there and E back from 0x4c, every crossing a correct exit (backlog,
  Driver: 3 and 5 million frames).
- **What:** (1) off the route the objective prefers only the route exits of the steps Link plays with his
  progress (triforce pieces, sword, bow, raft); none, and the shortest way decides. (2) Chains end `stuck` on the
  5th return in a row into the room before the last (`bounce-limit`, `MAX_BOUNCES`), whatever the exits are
  judged; `retreat` crossings don't count (their own cap stays 3). REV bump to `1.3.1.1`: off-route objectives
  (rewards, the target observation) change; models stay loadable.

## 2026-11-11 — Dungeon 4 scouted: map, the route d2first-d4, start states; no training (the owner)

- **What the owner asked for:** map Dungeon 4; the route is a direct path to the ladder; the room with the stairs to the
  ladder is the "Breakfast Room", and the yaml and its parser allow "fun" room names; from the Breakfast Room all
  the way west back to the Vire room already crossed, north 1, east 1, bomb N into the rupee room, bomb E into the
  Vire room, then E to the boss. Mapping, save states and the rest of the scouting work only: no training yet.
- **Done** (`docs/routes/d4.md`): the 20 rooms and the ladder cellar in game.yaml (ROM tables, each room loaded in
  the emulator); the owner's directions match the layout and were walked end to end; `name: Breakfast Room` on 4:0x32
  (`GameRoom::name`); the way there by raft; the route; chains 0–2 of start states for every new step.
- **Choices made while building (say so if they should change):**
  - **A second route, `d2first-d4`, not a longer `d2first`.** routes.yaml gained `{extends: d2first, steps: [...]}`.
    If `d2first` itself ran on into Dungeon 4, every tool's "the route's end" would become a triforce no model can
    reach yet: chain success, the golden path, the viewer's `success` queue. `d2first` is untouched; Dungeon 4 is
    one flag away (`--route d2first-d4`) and one edit away from being the default.
  - **The start states live in `triforce/states/d4/`.** The overworld leg re-enters rooms of trained families
    (`0_74c`, `0_55s`, …); in the states folder itself their `start_states` globs would pick those up and train
    from states the default route has no step for. `entry_states install --to DIR` puts them in the subfolder.
  - **Families by enemy, without touching what is trained.** New: `vire`, `like-like`, `boss-gleeok`, `ow-peahat`
    (`trainable: false`). Existing families list their Dungeon 4 rooms in `rooms` only: `zol` (0x40),
    `stalfos-keese-gel` (0x51, 0x21), `equipment-room` (the cellar), `trap-room` (the rupee room 0x11, which has
    neither monsters nor traps: the nearest fit). `stalfos-keese-gel` is `items: {bombs: true}` now for 0x21's
    wall; BOMB stays masked in its other rooms (none is `requires_bombs`).
  - **The keys of 0x51 and 0x40 are left** (`treasure: skip`): "a direct path", and Link brings 5 keys for 2 doors.
  - **Raft crossings are graph exits** (`RoomExit::raft`, `dock:`), passable in path searches only with the raft.
    0x65's N exit got a `span` so the objective leads into 0x55's dock side.
  - **Push blocks.** `push_block_opens` is read now (0x12's shutter); `push_block` also covers stairs that appear
    only after the push (the Breakfast Room); while a monster lives the objective fights first, since the block
    doesn't move. The explorer's cell key includes the block's state: without it a cell reached after the push
    lost to the same spot reached sooner before it, and 0x12 (kill five Vires, push, leave) was never solved in
    8,000 iterations x 3; with it, in 14,577.
  - **Version:** `1.3.1.2` (the objective and the explorer changed; trained models are unaffected). MINOR stays 3:
    the route everything plays still ends at three dungeons.

## 2026-11-11 — Bombs as a weapon, a bomb reserve and the 10th kill's forced bomb drop (the owner; version 1.3.2.0)

- **What the owner asked for** (his list was suggestions, not rules): bombs where enemies take more than 3 hits (goriya,
  darknut), moldorm too, not Aquamentus, not on the overworld; save bombs for what the route needs (D2: none, the 4
  before Dodongo are enough; D1: none; D3: 3 for the bomb wall, 2 for Manhandla, and the central Darknut room's bombs
  taken at 4 or fewer); machinery for "from here to there never drop below X"; train every family to bomb the 10th
  damage-free kill (a bomb kill there arms a forced drop of 4 bombs), even below the reserve, rewarded for arming
  and for the pickup; a miss penalty that doesn't put the models off bombs; track hits, misses, 10th-kill
  opportunities and tries; retrain everything regardless (this is the new baseline).
- **Choices:**
  - `items.bombs` is a mode (`env::config::BombUse`): `never`, `tenth` (default), `required`, `free`. `free`:
    goriya, darknut, moldorm (Red/Blue Goriya 3/5 wood-sword hits, Darknut 4/8, Moldorm a 10-segment chain), and
    Dodongo/Manhandla; `required`: ow-tektite and trap-room (their bomb walls only); `tenth`: the other 13
    families, Aquamentus included (3 white-sword hits against 2 bombs; low-health bombing left for later), zol and
    wallmaster (1 white-sword hit each), the overworld.
  - The reserve is a route-step key (`bomb_reserve: N`, in force until a later step sets another); only D3 sets it
    (5 from its entrance). It doesn't apply in `requires_bombs` rooms (that's what the bombs are kept for) or to
    the 10th kill's bomb.
  - The mask is recomputed every step (the 10th kill and the bomb count change within a room).
  - Observation schema 3: `link`'s always-zero `selected_*` slice became `bomb_usable` (the mask is no network
    input), `bomb_reserve`, `bombs_spare`, `help_count`, `next_kill_arms`, `drop_armed`, `drop_is_bombs`,
    `fairy_next` (a fairy at `$627` = 16 overrides an armed drop). COMPAT bump to 1.3.2.0: no older model loads.
  - Rewards: `penalty-bomb-used` (−0.25, unchanged) is the miss cost, `reward-bomb-hit` (+0.5 per credited hit)
    unchanged; new `reward-armed-bomb-drop` (+0.75) on the step the arming kill happens; `reward-gained-bombs` (+0.5)
    pays the pickup. No penalty for a 10th kill made without a bomb (the owner: they may choose not to).
  - Training resets draw `bombs: [0, 8]` and `help_count: [0, 9]` (a damage-free streak) in every family.
  - Every session looks ahead for bombs (`zelda::LookAhead::Bombs` in evaluation, chains and exploration; `All` in
    training), so bomb hits are counted everywhere (`zelda::bombs::BombStats`).
  - The early stop waits for bombs too (the owner): a confirmed check also needs the bomb value per episode in its
    confirmation evaluation (the bomb reward terms: 0.5 per hit, 0.75 per drop armed, 0.5 per pickup, −0.25 per
    bomb; `train.BOMB_VALUE`) to have stopped improving, like the hearts lost: not above every earlier check's by
    more than max(`--stop-bombs-delta` 0.05, 2 SE). `--stop-hearts-gap` became `--stop-check-gap` (both rules).
- **Checked:** the ASM (`asm:Damage_KillMonster`, `asm:Drop_SetUpItem`) and the emulator: a bomb kill on the 9th→10th
  damage-free kill sets `$51` and the next drop is a bombs item (test
  `a_bomb_on_the_tenth_kill_arms_a_forced_bomb_drop`). The owner's Darknut claim holds and is broader: the front-shield
  check (`asm:Damage_HandleWeaponHit`) compares only directions, so a bomb never hurts a Darknut facing opposite
  to Link's facing when he placed it, wherever it stands (measured over 6 seeds in 3:0x5b: 434 such cases, 0 hits;
  951 of 1478 others hit). No special handling: the observation has each Darknut's direction.

## 2026-11-12 — Dungeon 4 joins d2first: the ladder, Gleeok's heads, uncounted kills (the owner)

- **What the owner asked for:** finish Dungeon 4: merge it into the one route (delete `d2first-d4`), train its families,
  measure them in single rooms and in chains, promote. Vires may be bombed (0x31 and 0x12 are good places, a Vire
  killed outright can drop bombs; in 0x61 the model should learn to walk past). Take the keys of 0x51 and 0x40
  (they lie on the floor from the start). Families stay as scouted (`vire`, `like-like`, `ow-peahat`,
  `boss-gleeok`; the rupee room 0x11 stays in `trap-room`).
- **Route:** the 25 steps follow the D3 triforce in `d2first` (steps 98–122); the route ends on the D4 triforce;
  `bomb_reserve: 2` from 4:0x71 (the walls of 0x21 and 0x11; the owner named no number). The states moved from
  `triforce/states/d4/` into `triforce/states/` (manifest route `d2first`). `extends:` stays for later scouting.
- **What the scouting got wrong** (zelda-asm `docs/level-4.md`): the route does need the ladder (0x30's water row
  before its N door, step 116), and the env had no idea water can be crossed. Gleeok's heads were invisible (slots
  2–6 are type 0; the heads live in per-neck arrays) and his body and flying heads paid boss-hit rewards though
  they can't die. A Vire split into Red Keese: their kills don't count in `RoomKills` ($34F), so the stall penalty
  ramped up mid-fight.
- **Engine fixes (no version change: no observation layout, action or network change; nothing trained sees the
  changed cases but Dungeon 4):**
  - **The ladder** (`zelda::room`, `Room::ladder_axes`): with the ladder, in an underworld room, a run of water
    tiles exactly one square (2 tiles) long between two walkable tiles is passable along its axis
    (asm:Link_EndMoveAndAnimate@CheckLadder, asm:Ladder_CheckAndDraw: perpendicular moves stop, two squares can't be
    crossed). The wavefronts (PBRS, the target, linger, the explorer) and `can_link_move` follow it. The overworld
    ladder rooms are not modelled. The executor is unchanged: holding a direction into the water lays the ladder.
  - **Gleeok** (`zelda::game::gleeok_heads`): the neck base (slot 1) is a hazard (not killable in the
    observation), the flying head ($46) a hazard and no longer a boss kind; one synthetic enemy per living attached
    head (id $42, slot 2 + neck) at its neck-array position with slot 5's shared HP; a hit on the shared HP is
    credited once. Only head damage pays `reward-boss-hit`.
  - **Uncounted kills** (`Change.observed.enemies_killed`): a monster that dies (starts its death sparkle or
    leaves its slot; a dived Zora is no kill) restarts the room-stall count even when `RoomKills` doesn't count it
    (a Vire's Red Keese, Gleeok's heads). Look-ahead predictions don't record kills.
- **Doorway attacks** (found by the Dungeon 4 explorer: `BOMB E` from 4:0x11's S doorway landed Link in 0x12). In an
  underworld doorway (outside the room's bounds) the game never turns Link sideways: a perpendicular press does
  nothing (W doorway of 1:0x44, S doorway of 4:0x30) or walks him back into the room first (4:0x11). The executor
  turned him by writing ObjDir, which the game then followed without a tile test, through the wall. The mask now
  offers only attacks along the doorway's axis there (`GameView::attack_directions`); N006's measured bounds were
  taken with the facing poked. **Superseded in round 21:** the mask was one pixel too strict (entry 2026-11-12/13
  "The doorway attack mask as the game does it") and the wall walk came from the executor's facing write, which is
  gone (2026-11-12 "Attacks by buttons"): the mask is now what the buttons can do.

## 2026-11-12 — The grid-point skip in the agent: the wrap and the block clip, every design behind config (version 1.3.3.0)

- **Asked for:** the agent should use the frame-exact grid-point skip (`zelda-asm/docs/mechanics.md`, "Screen wrap
  (overworld)" and "Grid-point skip"): the overworld screen wrap and the dungeon block clip. The agent's MOVE can't do
  it (4-32 frames; the trick is one perpendicular frame at one pixel in one sub-pixel cadence), so the executor plays
  it as a macro, and several ways of offering it to the policy are built side by side, picked per specialist. Which
  one stays is decided after the round 21 experiments; nothing is stripped before that.
- **Built:**
  - `zelda::clips`: `skip_target`/`skip_available` (state only; the mask, the executor and the observation share it),
    the per-frame decision table (`Controller`: back off to G' when too close or in the wrong cadence, walk to the
    trick state heading toward T, press one perpendicular frame, hold the heading) run by `Executor::run_skip`
    without RAM writes or the sword; `ClipOutcome` in `OptionResult`/`Change`; `ClipStats`; `ClipSettings` on the
    session (`set_clip_settings`) next to the disabled kinds.
  - The action schema's 8th kind `CLIP` (directional, cardinal, untimed; action schema 2), always present; config
    gates it. Observation schema 4: `history` one-hots 8 kinds, `link` gains `clip_usable_{N,S,W,E}` (the skip is
    available and `clips.action` is not `none`; the mask is no network input). COMPAT bump to 1.3.3.0: no older model
    loads. Old replays still verify and read (their META `actions` describes 7 kinds).
  - Specialist YAML `clips: {action: none|kind|long|edge, shaping: jump|walk}` (defaults `none`, `jump`: every
    specialist under `specialists/` behaves as before). `kind`: CLIP legal where the skip is available. `long`: a
    MOVE of duration 32 performs it there (shorter MOVEs are plain; the mask makes MOVE legal in such a direction
    even where the plain walk is blocked, so `MOVE N 4` into a block-clip square is a 1-frame wall). `edge`: a MOVE
    of any duration performs it where it is available and the direction is not a correct exit of the objective (the
    `next_room_*` bits; a block clip, which has no exit side, from any MOVE into the square). `shaping: walk` caps
    the PBRS of a step whose skip completed at what walking its frames could earn (frames × 1.5 / 8 / 20, either
    sign); `jump` leaves it as for any position change.
  - Counters `clips/done`, `clips/aborted`, `clips/done_<dir>` (training metrics, evaluation, visits, chain room
    records). Evaluation records carry the route step's `target` exit and `entry`; `eval.json` `by_state_target`
    groups by both, for one room trained toward two exits.
  - The MOVE mask follows the game where a wrap or an aborted one leaves Link (X `$F8`: E reads the tile under him,
    N/S read past the tile map, as the game).
- **The block clip, proven in the real game** (level 1 room `$22`, traps alive; `crates/zelda/tests/clips.rs`):
  from every start of each zone reached by walking, CLIP completes with one press and no damage, 8 pixels into the
  square, and a walk sideways takes the stairs: the east and west blocks and the lower diagonal blocks from below,
  the east and west blocks from above (the reverse clip). The clip into the west block (the push block) starts no
  push. `long` clips with MOVE 32 only, `edge` with every MOVE into the square; the push spots of that block lie in
  its zones, so under `edge` it can't be pushed from them, and under `long` only MOVE 16 still pushes. The way
  through `$22` by MOVEs and one CLIP (or MOVE N 32 under `long`) reaches cellar `$7F` in 218 frames. The env side
  (`crates/env/tests/clips.rs`): `clip_usable_N`/`_S` there for every design but `none`, the design's own action
  clips, and the episode ends `exit-correct` on the stairs with the clip counted. A smoke training of a throwaway
  `trap-room`-like YAML on `1_22e_*` with `kind` (6 iterations) ran end to end: `clips/done_n` and `_s` counted,
  `_w`/`_e` 0, and every success of its evaluation came through a clip.
- **"Useful" made stricter:** a block clip is offered only where the sideways move from T -+ 8 enters a tile that
  the same move from T can't (the tile is walled off from T). The first rule (the sideways move possible at all)
  offered 24 more grid points in `$22`, half a column off a square, whose clip leads only back out; the statues of
  level 2 room `$7D` stand alone and would be offered under the first rule if they had room for the back-off. The
  rule stays local (two tile reads). Also new: no stairs spot at G', G or T, since the warp takes Link down in the
  middle of the macro (a random policy in `$22` had 5 of 63 clips end that way, from inside the diamond toward the
  south block). In `$22` 27 grid points are offered, in `$7D` none. The zone still needs G' inside the room bounds
  (the back-off always has room); in `$22` that leaves out only the south block from below, which leads back out
  anyway. Both rule changes narrow the mask and `clip_usable_*` without changing the layout: REV bump to 1.3.3.1
  (models stamped 1.3.3.0 still load).
- **Pending:** the choice between `kind`, `long` and `edge`, and between `jump` and `walk` (round 21 experiments).
  Not built (asked not to): the sword variant, the ladder clip, the N/S wraps. **Decided Nov 12** (entries below):
  the CLIP kind with `jump` shaping, and the ladder clip built after all.
- **Merged with Dungeon 4 (version 1.4.1.0):** `main`'s 1.4.0.0 (round 20) plus this COMPAT bump (action schema 2,
  observation schema 4, one above main's 3). Checked against round 20's engine in the real game
  (`crates/zelda/tests/clips.rs`, `crates/zelda/src/clips.rs` tests): no skip in a doorway (every door entry of
  levels 1-9 walked in frame by frame) nor with the ladder out (4:0x30's water row); after a clip the MOVE mask
  matches the game and the attack masks are `GameView::attack_directions`'. New rule: no block clip into water
  (`$F4`), which was never traced; with the ladder, one square of water is no stop (`Room::ladder_axes`) and the walk
  toward wider water lays the ladder (the ladder clip, not built). It changes nothing in Dungeon 4's rooms, where
  the other rules already leave the water out. Dungeon 4 offers the block clip in rooms 0x03 (6 grid points, into
  the side pockets of the triforce's enclosure, of no use to the route) and 0x50 (60 grid points, 20 squares of its
  diagonals), every one right in the game; in 0x50 one `CLIP N` from where `MOVE W` stops Link after the E door
  takes him to the N door in 318 frames against 424 for the plain way (monsters cleared). The experiment route
  `clips-gauntlet` still draws both targets and changes no family's resets (`crates/env/tests/clips.rs`).

## 2026-11-12 — Round 21: one change set, one retrain (the owner)

- **What the owner decided** (Nov 12, final for the round): round 21 becomes one change set followed by one full retrain
  of every family, under one COMPAT bump over `main`'s 1.4.0.0 (1.4.1.0; action schema 2, observation schema 4).
  1. **Clips:** the CLIP action kind is the design; the `long`/`edge` MOVE triggers and `walk` shaping go; each
     specialist keeps an on/off switch (next entry).
  2. **The ladder clip** is built and Dungeon 4 takes the shortcut 0x31 N → 0x21 (in by the S door onto the island,
     the ladder clip N, bomb the N wall) → 0x11 instead of 0x31 W → 0x30 → 0x20 → 0x21 (next entry).
  3. **The movement cleanup, planned as round 22, is folded into round 21:** no facing write for an attack, no
     selected-item write; attacks turn with the d-pad; an unselected B item is chosen on the item sub-screen, and
     **those paused frames don't count against the action** (only the random numbers advance while the game is
     paused): reported separately, left out of discounting, frame penalties and the observation's history. Start-state
     RAM randomisation and the cheat ledger stay; any other RAM write during play is listed and removed unless needed
     (entry "Attacks by buttons").
  4. **Round 20's doorway problem:** the wall walk came from the facing write; with item 3 the cause is gone, and the
     mask must offer exactly the attacks the game can do (round 20's mask was also one pixel too strict: entry
     "The doorway attack mask as the game does it").
  5. **After the retrain:** measure with 1000-run chains, then fix only what is needed among round 20's open items
     (Gleeok at low health, deaths in 4:0x12 and 4:0x30, real bombs into Dungeon 4); the rest goes to the backlog.
- **The round's document:** `docs/experiments/round21.md` (the experiments: `round21-gauntlet.md`,
  `round21-trap-room.md`, `round21-vire-50.md`; the cleanup's gate: `round21-gate.md`).

## 2026-11-12 — One clip design (the CLIP kind); the ladder clip; Dungeon 4's shortcut through 0x21 (the owner)

- **The design: the CLIP action kind**, legal only where the skip is available (`zelda::clips::skip_target`), the path
  search's skips as jumps (PBRS pays the whole wavefront difference). A specialist's YAML keeps one switch, `clips:
  true|false` (default false; the old `{action, shaping}` block is refused). **Why:** in the round 21 experiments every
  arm that could clip learned it (`docs/experiments/round21-gauntlet.md`: the overworld wrap gauntlet, 98.6-99.6% for
  every clip arm against 96.2-96.4% without; `docs/experiments/round21-trap-room.md`: 1:0x22's block clip, 18 of 18
  runs), `walk` shaping made no measurable difference against `jump`, and the MOVE triggers each had a bad seed (`long`
  seed 1 never wrapped W→E: a short MOVE at the entry bound is a wrong exit; `edge`'s every MOVE into the square clips,
  so the push block can't be pushed from its zone). The 4:0x50 test (the block clip through the Vire room's diagonal,
  `docs/experiments/round21-vire-50.md`, merged afterwards) agrees: with clips every episode clips N into the block
  above (`$B0`, `$8D`), 99-100% success and 0.07-0.17 hearts lost per episode against 95-99% and 0.48-0.61 on the zigzag
  without. Removed: the `long`/`edge` MOVE triggers, `ClipSettings`, `walk` shaping (`critic::walk_cap`); MOVE never
  skips. The removed arms' YAMLs are in `experiments/r21/removed/`.
- **Clips on** for `vire` (0x50's diagonal, 0x03), `stalfos-keese-gel` (0x21), `trap-room` (1:0x22) and every
  overworld family (the wrap). Route rooms that offer a wrap at all (Link at rest on every grid point of the edge
  zones): 0x77, 0x67, 0x68, 0x58, 0x59, 0x5a, 0x5b, 0x5d, 0x4d, 0x2d, 0x2c, 0x1c, 0x1b, 0x1a, 0x19, 0x18, 0x17, 0x27,
  0x28, 0x57, 0x56, 0x55, 0x65, 0x64, 0x63 (both edges, on 2-14 rows each); none in 0x5c, 0x4c, 0x3c, 0x3d, 0x0a,
  0x38, 0x37, 0x48, 0x73, 0x74, 0x45. A wrap ends at the opposite edge, so it helps a W→E or E→W crossing: the entry
  spot itself offers it in 0x5a, 0x5b, 0x64 (W→E) and 0x19, 0x18, 0x57, 0x64 (E→W); 0x59, 0x1b and 0x56 have wrap
  rows elsewhere on the entry edge (a row change first); 0x5c has none. A step that enters N or S and leaves W or E
  (0x67, 0x58, 0x4d, 0x2d, 0x1c, 0x27, 0x65) gains only when Link is near the opposite edge.
- **The ladder clip** (`zelda-asm/docs/mechanics.md` "Ladder clip"; `docs/architecture.md` "Grid-point skip"): a third
  skip kind for dungeons, offered while Link holds the ladder where water two (up) or two to three (left, right,
  down) squares wide stops the plain ladder, with land beyond; the macro relays a second ladder where needed and puts
  the last one away. The MOVE mask models a laid ladder. Every offer in Dungeon 4 completes in the game (0x21, 0x20,
  a few in 0x31); hits abort it and Link can always go on. The overworld ladder clip (0x5f, 0x4f) is not built.
- **The route shortcut** (the owner): `d2first` goes 0x32 → 0x31 (E → N, its locked door, key 2) → 0x21 (S → N: onto the
  island, `CLIP N` to Y `$55`, a step down, BOMB N from (`$78`, `$5D`); from `$55` the bomb is spent and the wall
  stays shut) → 0x11, instead of 0x31 W → 0x30 N → 0x20 E → 0x21 from W. Two room entries fewer, the same 2 keys
  (0x30 E, 0x31 N) and 2 bombs (`bomb_reserve: 2`). The route step by actions: 419 frames, 10 actions, the scroll into
  0x11 included (`crates/env/tests/clips.rs`). States: `4_30e_*`, `4_20s_*`, `4_21w_*` deleted; `4_21s_*` new;
  `4_11s_*` to `4_03s_*` built again from `4_31e_*` (`docs/routes/d4.md` "Start states"; the explorer now plays each
  step with its family's `clips:` switch). Needs the retrain: stalfos-keese-gel has never seen 0x21 from S.
- **Curricula** (`scripts/experiments/r21_states_curricula.sh curricula`; `trajectories/` is gitignored): explored
  again for vire `4_31e_*` (now N), `4_12w_*`, `4_03s_*` and `4_50e_*`, trap-room `4_11s_*`, `1_22e_*` and `1_22c_*`,
  new for stalfos-keese-gel `4_21s_*` (62-84 actions, 8-17 thousand env steps, each through `CLIP N`); the rest
  copied from round 20's. With clips on, every 1:0x22 track (`1_22e_*`, `1_22c_*`) and `4_50e_0`/`_1` clip;
  `4_50e_2` walks round. stalfos-keese-gel keeps no curriculum (round 20 learned 0x21's wall without one); its
  tracks are ready for `curriculum: {enabled: true}` if the retrain fails that room.

## 2026-11-12/13 — The doorway attack mask as the game does it; two reward fixes from round 21

- **Asked for:** round 20's doorway fix (`c222323`, 2026-11-12 "Doorway attacks") cost the old D2 models 82.1% →
  68.6% on the D2 segment, and its bounds were one pixel too tight (`backlog.md`, the doorway regression): find the
  game's rule, fix it, measure what the too-tight mask cost; and two reward oddities of the round 21 gauntlet
  (`round21-gauntlet.md` Observations 1-2).
- **The game** (traced in zcore on the N door of 1:0x33, S of 1:0x53, W of 1:0x44, E of 1:0x72 and 4:0x11's open S
  bomb wall; `zelda-asm/docs/mechanics.md` "Doorway movement"): Link turns sideways only on a room position (X $20..$D0,
  Y $5D..$BD); while `DoorwayDir` ($53) is set his input is forced onto the axis he faces. `DoorwayDir` alone is not
  the rule: it is set on a room position (the E door's floor spot X $D0 reached facing E, whose door is touched
  from $CF; a room's entry spot on the first frame) and clear in a doorway (4:0x11: one frame of S from the entry
  spot puts Link on Y $BF with it clear, since the room bound is skipped on the frame it is still set). The
  executor's facing write then breaks the game: in a doorway it pushes Link 1-2 px sideways into the door frame;
  from 4:0x11's Y $BF its walk ahead onto the grid point passes the bomb wall and the written facing steers the
  room change E into 0x12 (round 20's wall walk). The room's edge row and column (Y $5D, X $20) turn normally.
- **Built** (`GameView::attack_directions`, `compute_action_mask`'s own `DoorwayDir` filter removed): an attack
  across a doorway's axis is masked iff the executor's turn point (Link's position on his line's grid, else the
  next grid point ahead along his facing, where `run_attack` turns him) is outside the room, or Link stands on it
  with `DoorwayDir` set and the game's forced step ahead leaves the room. `doorway_turns_match_the_game`
  (`crates/zelda/tests/zcore_session.rs`) checks every position walked in and out on all five doors: offered iff
  the game turns Link on a room position and the executor's turn leaves him on one. **Superseded on the merge with
  `moves`** (next entry, "Attacks by buttons"): the mask is the buttons' (`attack::plan`) and this position rule is
  gone; the test keeps its game half (offered iff holding the direction turns Link on a room position, every spot on
  all five doors) and checks the button-played SWORD leaves him facing that way in the room. 4:0x11's bomb wall has
  no spot deep enough for the game to refuse.
- **Measured** on main's round 20 models with only this fix (branch `doorfix`): goriya `r68-clear5e` (sample, seed
  0, 100 per state) 2:0x1e 92.0%, 2:0x5e 86.3%, 1:0x44 99.3%, exactly its numbers before `c222323` (2:0x1e
  identical in every field); the D2 segment (1000 runs, act per model) 82.7% against 82.1% (round 19) and 68.6%
  (round 20). The whole regression was the one-pixel error; closing the wall walk cost nothing measurable.
- **Rewards:** `CLIP` is exempt from `penalty-attack-miss` like MOVE, WAIT and BOMB. PBRS pays from the first step
  that moves Link: `critique_movement`'s baseline tile started unset at an episode's start and after a room change
  or a hit, and once set it always equalled the previous state's tile, so the step now measures from that tile;
  the room-changing or damaging step itself stays unshaped (no cross-room distance, no credit for knockback).
  Sound for every family: the wavefront is the previous state's, in the same room; doorway tiles outside it pay
  nothing as before.
- **Version:** part of round 21's one COMPAT bump (1.4.1.0, entry "Round 21: one change set"); alone, both would
  be a REV bump (reward and mask changes).

## 2026-11-12 — Attacks by buttons: no facing or selected-item writes (round 21, movement cleanup)

- **What changed:** the executor no longer writes Link's facing (`$98`) to aim an attack nor the selected B item
  (`$656`) to use one (backlog "Fewer writes to memory", the owner, Nov 12; round 21 decision 3, planned as round 22 and
  folded in). An attack is the button sequence a player presses (`crates/zelda/src/attack.rs`, `submenu.rs`;
  architecture.md "Attacks by buttons"), and the mask offers exactly the strikes those buttons can make from where
  Link stands (`GameView::attack_directions(kind)` = `attack::plan`); the round 20 position rule (Link_BorderBounds
  ranges per strike direction, "in a doorway" by position, the `DoorwayDir` `across` filter) is gone. **This
  supersedes** round 20's doorway mask (2026-11-12 "Dungeon 4 joins d2first", "Doorway attacks") and its one-pixel
  correction (the entry above).
- **Why:** the facing write was the cause of round 20's wall walk (round20.md §2): the game moves Link along `$98`
  without a tile test between grid points, so a written sideways facing in 4:0x11's S doorway walked him through
  the wall into 0x12 (`BOMB E`). Round 20 masked the symptom; with no write the game turns Link only by its own
  rules and the walk can't happen (`objectives::no_sideways_attack_in_a_doorway` plays every sideways strike at every
  spot of a walk out through 4:0x11's and 1:0x73's S doorways: Link stays in the room). The item write made combat
  easier than the game: any B item at once, for free.
- **The input sequences** (turn frames before the press; traced in `crates/zelda/tests/attacks.rs`):
  - Sword on a grid point: direction+A on one frame (A is read before the direction rules turn Link, and the sword
    takes his facing every frame): 0, no step. The border band tested is the facing Link has when A is pressed.
  - Sword off the grid across the strike: hold the direction; the game walks Link on to the grid point or back to
    the one he left (asm:Link_ModifyDirOnGridLine), then direction+A: 1-3 (4 where a lag frame repeats one).
  - Bomb, arrow (they take the facing when B is read): one frame of the direction (Link turns; 1-2 px step if the
    way is open), then B: 1 (+1-3 off the grid).
  - Boomerang: direction+B on one frame, diagonals too: 0.
  - The facing's border band drops the button: turn first, +1; where the strike's own facing is in the band, refused
    (only a MOVE out would do).
  - Dungeon doorway (`DoorwayDir` set): facing into the room, the held sideways direction walks Link onto the room's
    edge, where he turns (up to ~22); facing out of the room, refused (the forced step would take him through the
    door; the buttons can't do it either).
  - Held by a Like-Like or knocked back: only the facing. Input that would leave the room (cave edge, cellar stairs,
    screen edge on a turn, a door it would unlock or pass) is refused.
  - A returning boomerang caught during the turn puts Link in the catch pose, in which the game ignores A and B
    (asm:Link_HandleInput): the executor waits it out (at most 32 frames) before pressing. Found when the rewritten
    F182 test (`every_legal_attack_starts_its_weapon_*`) saw a legal `BOMB N` place nothing in 3:0x49 and 3:0x4d.
- **The sub-screen:** a BOMB, BOOMERANG or ARROW whose item is not selected opens the item sub-screen (START, 64 frames
  in a dungeon / 65 overworld to the first active frame, one cursor step per frame, START, 59 frames out): 123 + steps
  frames in a dungeon, 124 + steps overworld (1 step between boomerang and bombs, 2 to the arrow). The game is paused
  throughout (only the random numbers, the frame counter and sound run): nothing moves and Link can't be hit. So those
  frames don't count against the action (the owner's decision 3, entry "Round 21: one change set"): `Change.menu_frames`,
  outside `Change.frames`. Discounting (`StepInfo.frames`, the pool's rollout rows, `rollout_buffer.py`), the frame
  penalty, the observation's history, heart timers and linger don't see them; every total of frames played does
  (`episode_frames`, visits, chain rooms and runs, the pool's emulated frames, replays;
  `tests/native/test_menu_frames.py`). The game selects a lone B item by itself (measured: bombs drawn into a goriya
  state with nothing selected are selected two frames later), so the sub-screen is paid only by a switch between two
  held B items.
- **Kept:** start-state RAM randomisation (RNG bytes, spawn cycle, edge cell, fresh room flags,
  `ram_randomization`), the chain's RNG redraw at a checkpoint, the cheat ledger (bombs, keys, rupees a room needs),
  the look-ahead's pokes (inside a snapshot that is restored; they never reach the played game) and `perturb_rng`
  (search only). No other RAM write happens during play.
- **Checked in the game:** `TRIFORCE_ATTACK_SCAN=15` (ten states, walks through their doorways and a random walk):
  5,760 strikes, every offered one struck that way with no memory write and no room change; the refused ones the
  buttons can make are all `Band` (148: the strike's own facing in a border band at a doorway's entry spot or the
  screen edge, where only a MOVE out would do). The explorer still solves goriya's 1_44w_0 (149 steps, 17 sword or
  beam strikes and a bomb).
- **Cost** (a throwaway measurement: the old executor replayed with its `$98` write against `Session::act`, over the
  start states of goriya (15) and ow-moblin (30) and 30 random-walk positions each). SWORD, mean frames of the
  attack itself (`control_frames`):

  | Family, positions | Direction | n | Old | New | Slower / faster |
  |---|---|---|---|---|---|
  | goriya, start | N, S | 3 each | 16.00 | 16.00 | 0 / 0 |
  | goriya, walk | E, W | 246 each | 16.76 | 16.42 | 0 / 31 |
  | goriya, walk | N, S | 188 each | 17.21 | 16.69 | 0 / 36 |
  | ow-moblin, start | all | 60 | 16.00 | 17.00 | 60 / 0 |
  | ow-moblin, walk | E, W | 667 each | 17.11-17.13 | 16.74-16.76 | 12 / 89 |
  | ow-moblin, walk | N, S | 686 each | 16.97 | 16.66 | 19 / 80-81 |

  Off the grid the game's own turn back to the nearer grid point beats the old walk on to the next one; at the
  overworld entry spots (on the screen edge) the facing's band drops A, so every strike there turns first (+1).
  Walk positions' turn frames: goriya 0: 600, 1: 112, 2: 114, 3: 42; ow-moblin 0: 1836, 1: 356, 2: 336, 3: 158,
  4: 20. The mask, over (position, direction) pairs at the walk positions (direction rule only):

  | Family | Kind | Old offered | New offered | Old offers now refused | New offers the old refused |
  |---|---|---|---|---|---|
  | goriya | SWORD | 868 | 1046 | 0 | 178 (17.0%) |
  | goriya | BOMB, ARROW | 835 | 987 | 26 (3.1%) | 178 (18.0%) |
  | goriya | BOOMERANG | 1557 | 2080 | 0 | 523 (25.1%) |
  | ow-moblin | SWORD | 2706 | 3054 | 0 | 348 (11.4%) |
  | ow-moblin | BOMB, ARROW | 2277 | 2254 | 31 (1.4%) | 8 (0.4%) |
  | ow-moblin | BOOMERANG | 4747 | 5979 | 0 | 1232 (20.6%) |

  At the start states goriya gains 6 SWORD, 6 BOOMERANG and 6 B-item offers and loses 3 B-item ones; ow-moblin's are
  unchanged. Every old offer refused now is a `Band` refusal (the turn before B carries Link into the strike's band,
  or a dungeon's outer band drops the turn's input): only a MOVE out would make it. The new offers: in goriya 168 of
  178 per kind (BOOMERANG 448 of 523; all 6 at the start) were refused by the old doorway rule (by position, a pixel
  too strict, and blanket on entry spots facing into the room), the rest and all of ow-moblin's by the old band
  ranges, which tested the strike's direction where the game tests Link's facing when A (or the boomerang's B) is
  pressed.
- **Who pays the sub-screen:** goriya's states hold bombs only (5 of 15; 6 a bow without arrows; no boomerang), so
  a goriya BOMB never does. ow-moblin: 8 of 30 states hold the boomerang and bombs with the boomerang selected, 4 the
  boomerang alone; its bombs are `tenth`, so the 10th kill's BOMB pays 125 frames and the next BOOMERANG 125 again.
  No route state holds arrows, so ARROW is never legal yet. Dungeon 3 and 4 states hold both with the boomerang
  selected: a fight alternating them (3:0x5b, 0x59, 0x4b; 8 B actions) costs 12-14 counted frames per action and
  124 paused frames per switch: 868 paused frames against 219-328 counted (waits included), three to four times the
  fight's game time in real time.
- **The retrain:** every model is retrained (round 21 is one COMPAT bump). Expect sword strikes as fast or faster
  off the grid, one frame slower from the overworld edges, bombs one turn frame (and a 1-2 px step) slower when Link
  faces elsewhere, no sideways attack deep in a doorway facing out, new sideways strikes on the room's edge rows,
  more boomerang throws, and a B-item switch that is free to the critic but costs about 2 s of real time in chains
  and replays.
- **The gate before the merge** (`docs/experiments/round21-gate.md`; goriya with two seeds, darknut and ow-moblin,
  from scratch on the old executor and on this one): no blocker. The same overall success, hearts and training speed;
  no avoidance of B items; sub-screen frames add 4% to darknut rooms' emulated frames. One cost on both goriya seeds:
  2:0x1e by argmax −5.5 points (by sample −1.7), confounded by the reward fixes of `e1fea65` that only the old build
  had. Kept; the merged code has both.

## 2026-11-13 — Round 21 merged on `clips`: the clip design, attacks by buttons, the ladder clip

- **Merged** into `clips`: `moves` (attacks by buttons), `ladder` (the CLIP kind as the one design, the ladder clip,
  Dungeon 4's shortcut, its states) and `clips-run` (the 4:0x50 experiment, its YAMLs on the `clips:` switch). No
  further version or schema bump: the round is 1.4.1.0 (action schema 2, observation schema 4).
- **Reconciled:** the attack mask is `moves`' (`GameView::attack_directions(kind)` = `attack::plan`,
  `compute_action_mask` without a `DoorwayDir` filter); the position rule of the doorway-mask entry (2026-11-12/13) and
  its turn point are gone, its test `doorway_turns_match_the_game` keeps the game half and checks the button-played
  SWORD instead of the facing write (4:0x11's bomb wall has no spot deep enough for the game to refuse a turn).
  `Executor::execute`: `ladder`'s CLIP arm (`ActionKind::Clip`, `skip_target`) beside `moves`' `run_attack` returning
  the sub-screen frames; `FrameWatch.ladder` is used by MOVE's stall check only. The CLIP attack-miss exemption and the
  first-step PBRS stay.
- **Two models of a laid ladder, kept apart:** `attack::step` predicts one frame of input for the turn before an
  attack, `GameView::can_link_move` (`ladder_move`, `lays_ladder`) whether a MOVE is legal; they answer different
  questions (a sideways press on the ladder goes on along it: movement for the first, an illegal MOVE for the
  second), so they share no code. `the_ladder_models_agree_on_the_ladder_clip_traces`
  (`crates/zelda/tests/attacks.rs`) checks both against the game on every frame of 4:0x21's ladder clips where Link
  is on the laid ladder (N and S from 11 columns, W and E on 3 rows: 773 frames): each one-frame prediction is the
  game's, and on the grid each MOVE is legal iff holding it moves Link that way (356 checks). The upward case E
  that `attack::step` leaves unmodelled never occurs there.
- **Fixed: CLIP in the catch pose.** The 4:0x50 experiment saw `CLIP N` abort `stalled` when a returning boomerang
  was caught during the macro (`$AC` `$2x`, which zeroes Link's move: asm:Walker_Move@SetMovingDir). The macro now
  presses nothing while Link's state is not 0 (at most `MAX_POSE_FRAMES`, outside the decision table and the
  stand-still count), as `run_attack` does; CLIP stays masked while the pose is on (`skip_target`).
  `a_boomerang_caught_around_a_clip` stalled before the fix (the wrap W, a catch 4 frames into the macro); now a
  catch 1-4 frames into the macro completes every time (20 of 20) and in the pose CLIP is refused.
- **Interactions checked in the game** (`crates/zelda/tests/attacks.rs`, `crates/env/tests/clips.rs`): at the end
  of every clip (wrap W/E at X `$F0`/`$00`, block clip 8 px into 1:0x22's and 4:0x50's blocks, ladder clip at Y `$55`
  in 4:0x21) and 1 or 3 frames of any direction after it, every offered attack is struck the way asked by buttons
  alone and every refused one is one the buttons can't make but by walking out of a border band first (1,180
  strikes; 40 such `Band` refusals); the same holds, with the MOVE mask, on every frame a clip
  can be cut short (243 frames, 199 of them off the grid). A CLIP right after an attack (the sword out, the catch
  pose) is refused. A BOMB with the boomerang selected at each clip's end opens the sub-screen (`menu_frames` over
  100), places the bomb the way asked and writes no memory. BOMB N at the ladder clip's end places the bomb at Y
  `$45`, `$18` from the wall's hotspot, so the wall stays shut; from (`$78`, `$5D`) it opens and MOVE N reaches
  0x11. On the route step 0x21 S → N with the boomerang selected, the BOMB's sub-screen frames and the clip both
  reach the terminal info (`episode_frames` = `frames` + `menu_frames`, `clips.done` 1). The explorer solves goriya
  `1_44w_0` (149 steps), trap-room `1_22e_0` with clips (41 steps, one `CLIP S`) and stalfos-keese-gel `4_21s_0`
  (71 steps, `CLIP N`).
- **States and curricula:** `entry_states audit`: 364 states, 0 problems. All 15 rebuilt Dungeon 4 states and 50
  older ones load to a playable frame and play. Curricula store a state per step and the curriculum starts
  episodes from those states (`curriculum.rs` `load_tracks` reads only `NNNN.state`; `trajectory.json`'s actions
  are a record, and best-of-N demonstrations come from live runs): every one of the 3,435 states of the 45 tracks
  of `ladder`'s explore loads in play. Their actions no longer replay (explored with the facing writes): from
  `0000.state` 13 of 45 tracks still leave the room with the merged executor against 38 with `ladder`'s own (in the
  7 others `Game`, which has no cheat ledger, masks a BOMB), Link leaving the stored path 4-56 steps in. No track
  depends on replaying them; re-exploring under the new executor only refreshes the record.

## 2026-11-13 — The r71 retrain: act modes, darknut on sample; room statistics, batched and niced evaluations

- **Act mode per family, on evidence** (`docs/experiments/round21.md` §7-§8): success first, then hearts (within
  about 0.5 points hearts decide), argmax avoided where it loops more. Argmax: the nine overworld families, moldorm,
  wallmaster, trap-room, equipment-room, boss-manhandla, boss-gleeok. Sample: goriya, d2-rope, boss-dodongo,
  stalfos-keese-gel, boss-aquamentus, zol, vire, like-like, darknut.
- **darknut plays sample.** Its argmax won the single room (98.3% −0.36 against 97.8% −0.39) but ended 180 of 1000
  D3-segment runs `stuck` in 3:0x59: the D3 start state's bombs are within the reserve of 5, so bombs are masked
  and argmax loops (round 19's finding again). Sample: 24 stuck, D3 arrivals 46.5% against 41.0%. In the full route
  (Link above the reserve) the two are equal there. The real fix, a darknut trained more often at or below the
  reserve, is in the backlog.
- **stalfos-keese-gel needs no curriculum for 4:0x21:** from scratch without one it wins the room from the S door
  100%, ladder clip included; its `4_21s` tracks stay unused.
- **Room statistics by scope** (`triforce room-stats`, `zelda-map.py`): the route is cut at the dungeon exits, and
  a segment's runs are counted up to their first entry into the next segment's start step (the chain files play
  on to the route's end), death rates per run started on the segment.
- **Evaluations are batched:** several evaluations or the chains of a tag go through `triforce eval-batch NAME` as
  one log folder and one GUI group, not as separate commands; `r56_chains.sh` is a batch.
- **Nice 15 for training and evaluation only:** `train_round.py`, `triforce train|evaluate|eval-chain|eval-batch`
  lower their own CPU priority (`--nice`, `$TRIFORCE_NICE`; children inherit it); play and replay tools keep
  normal priority.

## 2026-11-13 — Natural RNG at every start; spawn and fresh-room writes the game can hold (round 22, the owner)

- **What:** a start from a saved state (training resets, evaluation, a chain's start state), a chain checkpoint
  with `redraw_rng` and a search future (`perturb_rng`) write the RNG register (`$18-$24`) as a natural state: the
  register `phase` steps after reset (`zelda::rng::natural`, the game's rule from the reset seed), the phase drawn
  uniformly from the cycle's 32,767 states (88..=32854) by the caller's seeded generator. It replaced 13
  independent bytes 1-255, which the game never holds. The write happens right after the restore, before any frame
  runs (it already did), so the entry frames, spawn clouds and first monster decisions run on natural values. The
  edge spawn cell is drawn from the 41 values the game holds (never the corners `$E0`/`$4F`) in every level, and a
  fresh room clears only its saved kills, no longer writing `$FF` into the room history.
- **Why:** the owner (Nov 13): "Set it with a natural state, including that second and a half where they are spawning
  ... make it play for real with RNG." A corner edge cell sends asm:EdgeSpawn_FindNextCell off the ring (from `$E0`:
  `$F0`, `$00`, ..., `$3F`, ...): a monster placed off the screen or a search that never ends; 120 of the 364
  stored start states hold such a cell, left by the old draw.
- **Computing, not a table:** the longest `natural` (32,854 steps of a `u128`) takes ~45 µs against ~1 ms for a
  start state's load (1_44w, 300 loads), so no table file.
- **Replays:** the bytes were and are frame-0 EDITS (corpus replays verify unchanged); META `rng_phase` now keeps
  the phase (a stitch keeps each segment's), and `tf replay info` reads it back from the edits.
- **Evidence:** `crates/zelda/tests/rng.rs` (the function equals the game's register on every frame from power on,
  steps 0, 87, 88, 32854 and 32855 at frames 10, 119, 120, 32886, 32887; a randomized load's register on the cycle
  on every frame from the restore through 120 frames of play), `room_entry` tests (the 41 cells derived from
  zelda-asm/docs), `chain_explore.rs`, `specialist_env.rs`, `pool/tests/zelda.rs` (recorded runs from a start state
  and a redrawn checkpoint verify and carry the phase). The round 21 models under it (seed 0, 100 episodes per
  state, act modes; old → new): goriya 95.2% → 95.8%, −0.15 → −0.19 hearts; ow-moblin 99.0% → 98.8%, −0.07 →
  −0.07; boss-gleeok 99.7% → 99.7%, +0.29 → +0.11: every difference within two standard errors.

## 2026-11-13 — The run-time clips switch and route stretches (round 22, the owner)

- **Context:** the owner wants to turn clips off at any moment ("rest of the run no clips") and to run with and without
  them; where the clip way and the plain way go through different rooms the route needs both.
- **Decision:** one run-time switch `clips_allowed` (default on) beside the family's `clips: true`: CLIP is offered
  only when both are on (`Session::set_clips_allowed`, `GameCompletion::set_clips_allowed`,
  `SpecialistEnv::set_clips_allowed(Option<bool>)`, `ChainEnv::set_clips_allowed`, `Route::with_clips` with
  `clips_off_from` a step or room; Python `Game.set_clips_allowed`, `Env.set_clips_allowed`). A flip takes effect at
  the next decision the env or chain builds (the observation and mask already handed out stay valid); the mask, the
  `clip_usable_*` bits (now read from the mask: no layout change), the objective and the path search follow it. Chain
  records carry `clips_allowed` per visit (at its first decision) and `clips_flips` (`{step, clips}`, step 0 = at
  the entry), runs `clips`.
- **Route stretches:** routes.yaml `- stretch: NAME` with `parts`, `rejoins`, `clips:` and `plain:` step lists,
  flattened into one numbered route (the clip way's steps first), each step tagged with its way. Checked at load
  (parts/rejoin claims, each way a walk of game.yaml exits, same progress and bomb reserve at the rejoin, no waypoint
  or triforce inside). First stretch: `d4-island` (clips 0x31 E→N, 0x21 S→N; plain 0x31 E→W, 0x30 E→N, 0x20 S→E,
  0x21 W→N; rejoin 0x11), so D4's steps after it moved by 4 (`entry_states.json` renumbered; states 4_30e, 4_20s,
  4_21w rebuilt with `entry_states path`).
- **Re-planning:** off on the clip way, the plain step of Link's room entered from his side takes over (0x31 from E:
  W); without one the objective leads to the walkable exit nearest (map path) to a room of the plain way or the rejoin
  (0x21's island: its S door; 0x76 or 0x75's E part: back to 0x66), adopting a plain step whose exit he can walk to
  as soon as he is in its room. No walkable exit leads there: the ordinary off-route objective. On while on the plain
  way: the plain way holds to the rejoin (predictable; no turning back mid-stretch); elsewhere the clip way at once.
  A start the route enters on one way only fixes the switch (`objectives::start_clips`: 4_21s on, 4_30e/4_20s/4_21w
  off); a chain `--from` such a state with the other switch starts as a flip there.
- **Clip counters:** a block or ladder clip whose crossing runs on into the next room counts as done; an aborted clip
  that a later MOVE along its line carries past the clip's end point counts once in `finished_by_move` (kept in
  `aborted`, not in `done`).
- **Wrap veto:** a wrap is not offered when the objective leaves by the landing edge only within its game.yaml
  `span` and the landing row is outside it (0x5b rows `$B5`, `$BD`); wraps toward other uses stay.
- **Evidence:** `crates/env/tests/clips_switch.rs`, `crates/env/tests/chain_clips.rs`, `game_map` stretch tests.

## 2026-11-13 — The wrap exit: CLIP E out of 0x75's solid W edge into 0x74 (round 22)

- **What:** a fourth skip kind, `SkipKind::WrapExit` (`crates/zelda/src/clips.rs`). `CLIP E` where the E wrap's
  zone, row and run-up hold but the landing columns 0-1 are solid plays the E wrap, then Left on the landing frame
  (X `$00`): the overworld makes the W edge test whatever the tile, and Link enters the room to the W at X `$F0`. It
  is offered only on the rows of a game.yaml W exit marked `wrap: true` with a `span`: room 0x75 into 0x74, Link's
  tile rows 5-14 (Y `$65`-`$AD`). It completes with the room change and counts as done. The path search gets jumps
  from the zone on those rows to the W exit, so PBRS and `target` point at the E edge on a safe row when the step
  leaves W, and only with clips on. The veto removes it when the objective does not leave W. The room-to-room
  search never takes a `wrap` exit.
- **Why:** the owner's Dungeon 3 approach with clips (0x77 → 0x76 → 0x75, wrap, → 0x74). Round 22's route scout
  found that the wrap is an E wrap followed by Left. The round-21 CLIP refused it because the landing is solid.
- **Rule per row, played** (`zelda-asm/docs/mechanics.md` "After the wrap, edge by edge"):
  - Y `$65`-`$AD`: Link arrives in 0x74 and walks on, because 0x74's column 29 is open.
  - Y `$55`, `$5D`, `$B5`, `$BD`: a softlock. 0x74's column 29 and 0x75's column 2 are solid, so Link goes back
    and forth between the two rooms. These rows are never offered.
  - Y `$3D`-`$4D` and `$C5`-`$DD`: trees, no wrap.
  - Timing: Left on the landing frame, or within the 5 frames after it while X <= `$07`. Later than that, Link is
    in 0x75's W part, which is not a softlock.
- **Whitelist, not a derived rule:** the zelda crate reads tiles only from RAM and has no overworld layout decoder
  (`zelda-asm/tools/romdata.py` is Python over the ROM). The session therefore can't see 0x74's column 29 from 0x75.
  The safe rows are game.yaml data, and `crates/zelda/tests/wrap_exit.rs` plays every one of them, plus the
  softlock rows by buttons.
- **Hits:** a hit ends the macro, as for the wrap. Before the bound Link is knocked back into the zone. Past it he
  stays on the row at X `$F1`-`$00`. In every case MOVE and CLIP go on, and he is never stuck (tested on every
  frame from both sides). From X `$00`, MOVE W leaves at once and counts as finishing the cut skip.
- **Not offered:** the mirrored shape, a W wrap onto a solid right edge followed by Right (0x60 into 0x5F, a
  softlock without the ladder). No route needs it.
- **Evidence:** from 0x76's E edge into Dungeon 3 (monsters removed) takes 51 actions and 779 frames; the CLIP
  itself takes 130.

## 2026-11-13 — Clips in training, evaluation and watching: the mix, the combined figure, the key (round 22, the owner)

- **Context:** the owner: "The models need to be trained with clips enabled, and also with the clip action masked so it
  has to traverse as normal. Keep track of stats of rooms on how well the model does with and without clipping",
  and "imagine I'm watching live, not a replay, and want to just say: ok, rest of the run no clips". The switch
  itself is the entry above.
- **Decision, training:** a clip family's `clips: true` is `{enabled: true, off_share: 0.5}`
  (`env::config::ClipsConfig`, `DEFAULT_CLIPS_OFF_SHARE`): each episode draws its switch from the env's seeded
  generator, off with probability `off_share`, unless its start state fixes it (a room the route enters on one way
  only) or `Env.set_clips_allowed` does; curriculum starts and exploration keep it on (their tracks were explored
  with it on). Half and half because a model that never trains the plain way can't take it when the owner turns clips
  off mid-run, and the clip way still needs its practice; `off_share` is there to move it by experiment. Metrics
  `clips/enabled_share` and `clips/on|off/{episodes, success_rate, health_change, hearts_at_exit}`; the early stop
  counts `<state>:clips-off` as a start state of its own, so both switch states must clear the bar.
- **Decision, evaluation:** `--clips both` is the default for a clip family (`on` for the others) and the
  canonical `eval.json`. Its headline figure (`success_rate`, `mean_health_change`, every group) is over both
  switch states together: a model weak without clips can't hide behind its clip runs, and
  comparisons stay one number. `by_clips` keeps the full summary per switch state; the switch-on half is exactly
  the `--clips on` evaluation (same seeds), so older single-state numbers compare with it. Room statistics split
  the same way (`room-stats` `by_clips`, `--noclips` for a second tag; `zelda-map.py`'s Clips selector).
- **Decision, watching:** `play-zelda.py --clips on|off` sets the switch the simulations start with; key `c` turns
  it off and on for every run started afterwards (`EnvPool.set_clips_allowed`; queued runs keep theirs, each feed
  entry carries its switch and a cell's strip says "no clips"). `--live` makes the top left cell a live game (a
  one-env chain pool paced at the cells' frame rate, `ChainTask(clips_live=True)`), where `c` acts on the run in
  progress from its next decision and the route re-plans from where Link stands; the finished live run is filed
  into the queues like a simulated one (`ReplayFeed.file`). Golden paths stay on clips.
- **Evidence:** `crates/env/tests/clips_switch.rs` (the per-episode draw), `tests/test_evaluate.py`,
  `tests/test_train_cli.py`, `tests/test_room_stats.py`, `crates/theater/tests/theater.rs`
  (`a_run_played_elsewhere_is_filed_like_the_producers`), `tests/test_play_zelda.py`
  (`test_a_live_cell_plays_while_watched_takes_the_clips_key_and_files_its_runs`); offscreen with the round 21 team
  from `4_31e_0`: `c` in 0x31 and the live run turned W into 0x30 ("no clips from L4 0x31").

## 2026-11-13 — Round 22 route: 0x67's secret, both ways to Dungeon 3, 0x5b E → 0x5c → 0x4c, 0x01's key (the owner)

- **What** (`triforce/routes.yaml` `d2first`, `docs/routes/overworld.md`, `d3.md`, `d4.md`): after Dungeon 1 the
  route goes S from 0x58 to 0x68 and 0x67, bombs 0x67's rock wall and takes the secret cave's 30 rupees (`waypoint:
  rupees`), then parts in the stretch `d3-approach`: with clips S to 0x77, W through 0x76 into 0x75's E part and
  `CLIP E` (the wrap exit) into 0x74; without clips W along row 6 (0x66, 0x65 by its ford, 0x64), S at 0x63, E
  through 0x73 into 0x74 from W. Both rejoin at 3:0x7c. Dungeon 3's last pass through 0x5b leaves E through its
  bomb wall into 0x5c, N into 0x4c from S, E through 0x4c's bomb wall to Manhandla; 0x4b leaves the route. Dungeon 4
  goes N from 0x11 (its N bomb wall) into 0x01 (its key, on the water: the ladder), E into 0x02, S into 0x12 (from
  N). Steps: 0x58 S is 71, the cave 74, the clip way 75–79, the plain way 80–86, Dungeon 3 87–104, Dungeon 4's
  entrance 112, 0x11 128, 0x01 129, 0x02 130, 0x12 131, the end 133.
- **The owner's words and the lead's reading:** "0x11 north to 0x10 -> 0x20 -> 0x12" is read as 0x11 N → 0x01 → 0x02 →
  0x12: 0x10 and 0x20 are not on a way to 0x12 and hold no key; north of 0x11 is 0x01, the key's room. The overworld
  "wrap" is an E-edge wrap in 0x75 followed by Left (decisions "The wrap exit"); the plain way is not a straight
  line (0x65's one ford, 0x63 S to 0x73).
- **Bombs:** `bomb_reserve: 6` from Dungeon 3's entrance (one bomb per wall, a spare each, two for Manhandla; was 5
  for one wall); 0x5b's last visit takes its bombs below 6 (`if_bombs_below: 6`), and 0x5b is `requires_bombs`
  (darknut bombs `free`). 0x67's wall takes the bomb Link used to bring into Dungeon 3. Dungeon 4 keeps 2.
- **BOMB only at the wall** (the owner: "Try to fix the 0x21 bombs thing"): a `required` family (ow-tektite, ow-octorok,
  trap-room, stalfos-keese-gel) in a `requires_bombs` room is offered BOMB only where the bomb lands within the game's
  reach of the wall the objective leaves through (16 px ahead after any turn; a dungeon wall within `$18` px of its
  hotspot on both axes, a rock wall within `$10`), else only on the 10th damage-free kill; `free` families are
  untouched. Played around every such wall on the route (`crates/zelda/tests/bomb_mask.rs`): every offered BOMB opens
  the wall, every refused one the game would place leaves it shut.
- **`waypoint: rupees`:** the cave's middle ware, which the game pays only to Link walking up at X `$78`; leaving
  0x67 without it is `missed`, like the 0x2c heart. The rupees buy nothing on the route yet.
- **What skipping 0x4b loses:** its key (spent at once on its own E door before: none on balance), 3 Zols (about
  1.8 drops when killed outright) and 3 kills toward the help streak; it saves about 900 frames and costs a bomb.
- **Two fixes the state build needed:**
  - *The alternate 0x78 at 0x68.* `step_next_rooms` added any alternate replacing the step's next room that borders
    the current room; 0x78 replaces 0x67 for 0x77 at the game start, and borders 0x68 too, so leaving 0x68 S into
    0x78 counted as correct on step 72. The explorer took it in two of three chains. The alternate now counts only
    from the room its first step is entered from (`crates/zelda/tests/objectives.rs`
    `an_alternate_is_a_way_out_only_of_the_room_it_is_entered_from`).
  - *Go-Explore's cells and the rupees.* The cell key (`env::explore::cell_key`) did not change when the rupees were
    taken, so the cave's way out was one cell before and after, and the shorter path (without them, `missed`) kept
    it: 52 cells, no success in 3000 iterations. The key now holds the room's item-taken flag and the pickup counts
    as progress; the cave is solved in about 400 iterations (`crates/env/tests/explore_cells.rs`).
- **States and curricula** (`scripts/experiments/r22_states_curricula.sh`): the states from 0x58 leaving S (step 71)
  to the D4 triforce were built again, both ways of both stretches (the clip way by `build`, the plain ways by
  `path`), every crossing on its first attempt; audit 397 states, 0 problems. The curricula were explored again on
  the merged tree (round 22's per-episode switch: a state the route enters on one way only is explored with that
  way's switch, every other with it on): 267 tracks in 18 families, 156 new and 111 copied from round 21's
  (unchanged state files), every state solved; 15 explored with the switch off (ow-moblin `0_63e`, `0_73n`, ow-zora
  `0_65e`, vire `4_30e`, `4_20s`), none of them clipping. Tracks that clip: ow-leever `0_75e_*` (the wrap exit,
  `CLIP E`), ow-moblin `0_63s_0`, ow-zora `0_65w_*` (wraps), trap-room's six 1:0x22 tracks and vire `4_50e_*` (block
  clips).

## 2026-11-13 — Round 22 merged: the clips switch and training mix with the new route; 1.4.1.1

- **What:** `r22` (natural RNG, the run-time clips switch, `clips: {enabled, off_share}`, the evaluation and
  room-statistics split, `play-zelda.py --clips/--live`) merged into `r22-route` (the wrap exit, the route changes,
  the BOMB mask, the rebuilt states). Both stretches (`d3-approach`, `d4-island`) are in the one route; Dungeon 4 is
  steps 112-133.
- **Proven on the merged tree:** a training reset of each changed family draws the switch and takes the way and next
  room that fit it (ow-octorok `0_67c`: S with clips, W without; ow-leever `0_75e`: fixed on; vire `4_31e`: N or W;
  stalfos-keese-gel `4_21s` on, `4_21w` off; `crates/env/tests/clips_switch.rs`); `evaluate --clips both` plays each
  state in the switch states it allows (`tests/test_evaluate.py`); `room-stats` keeps the recorded step on both ways
  of both stretches (`tests/test_room_stats.py`, and on the chain checks below); `zelda-map.py --route d2first`
  draws both ways; `play-zelda.py --live` starts; a smoke training of ow-octorok and stalfos-keese-gel logs both
  switch states.
- **Chain checks** (round 21 models, 20 runs each, one `eval-batch`): `--from 0_67c_0 --stop-at 3:0x7c` with clips
  11/20 (the clip way through 0x77, 0x76, 0x75; 8 stuck bouncing between 0x75 and 0x76: ow-leever never learned the
  wrap exit), without 20/20 (the plain way, 0x66-0x74 from W); `--from 4_71s_0` with clips 0/20 (17 stuck in 0x11:
  trap-room bombs its old E wall), without 0/20 (deaths in 0x20, 0x31, 0x32; 3 stuck in 0x11). Every run started
  on its switch and every room record carries it and its step.
- **Fixes on the way:** a boomerang press in a doorway is filtered as the game filters it before the leave check
  (`attack::press_leaves`): round 22's `4_11s_0` starts deeper in the doorway (78,C4) and a diagonal throw walked Link
  back out. 4:0x02's blocks offer the block clip (4 squares, played in `the_block_clip_in_dungeon_4`).
- **Version:** REV, 1.4.1.1: the RNG at starts, the switch and its training mix, the BOMB mask and the route change
  behaviour, not the observation, the actions or the network. Round 21's boss-aquamentus and goriya load and play
  as before (100% +0.87 hearts; 96.7% -0.17).

## 2026-11-13 — Act modes: rules over the joint action, and the play default (pending the lead's decision)

- **What:** act modes beyond `sample`/`argmax`: `temperature:T`, `floor:P`, `minp:R`, `topp:P`, `escape:N` and `+`
  combinations, applied to the joint action (256 actions), not per head; `escape` reads the env's linger count.
  Every evaluation and chain record counts low-probability moves and what followed them, and the actions (variety).
  Proposed: evaluation, chains and training-time evaluation one global `escape:16`; play default `temperature:0.75`.
- **Why:** the owner wants variety in play without rare bad moves. Joint, because "this action is unlikely" is a
  joint statement (two 20% heads make a 4% action). Linger, because it already defines progress for the project.
- **Evidence:** `docs/experiments/round23.md`: 36,400 single-room episodes per mode; every sharpened mode has
  317-352 failures against sample 397 and argmax 402 (92 loops); rare moves are followed by a hit 1.4× as often as
  any move. Chains (1000 runs): full route 12.8% (r71 per family) → 20.5% with `escape:16` for all; sample 8.7%,
  argmax 14.0% (179 stuck), temperature:0.75 15.0%. Status: **pending**; `registry.PLAY_ACT` and the promoted `act`
  files are unchanged.

## 2026-11-13 — Round 23 merged with round 22: act modes beside the clips switch; `relax`, the other stall reading

- **What:** `r23` merged with `main` (1.4.1.1; no version change, the lead sets round 23's). Every tool that plays
  takes `--act MODE` and `--clips` side by side (evaluate, eval-chain, eval-batch, `r56_chains.sh`, the chain pool
  with `clips_live`, the theater feed, `play-zelda.py` and its live cell, `zelda-headless.py`, the golden path);
  records carry the switch fields and `decisions`; `room-stats` and evaluations split the decision statistics by
  the switch (`by_clips[*].risk`); the training GUI titles an evaluation with its act mode and shows its decisions.
  A chain's milestone record now carries the switch the run ended with (it said on whatever the switch).
- **`relax:N`:** `temperature:T+escape:N` is argmax until Link has made no progress for N decisions, then a
  temperature draw: mostly argmax, so it can't give the owner's "not the same every time". `temperature:T+relax:N`
  is the other reading: a temperature draw at every decision, a plain `sample` while stalled (from N decisions
  without progress until progress). At most one of `escape` and `relax`; `relax` needs another rule. Measured on
  nothing yet: it is in the rerun's `CHAIN_MODES`.
- **Also:** `train --confirm-act MODE` (early-stop confirmation; `train_round.py --eval-act` passes its mode; PPO's
  rollouts always sample); hearts at arrival (the pilot report and the yardstick, `eval_batch.arrival_hearts`) are
  Link's health entering the triforce room when the arrival is out of a dungeon (they read the max hearts the
  triforce refills: D1 6.00 against 5.22 in the merge check); `r23_act_pilot.sh` takes `CLIPS=on|off`;
  `registry.PLAY_ACT` stays `sample`, the one constant every play tool reads.
- **Evidence:** `tests/test_evaluate.py` (`--act escape:16 --clips both`: argmax's first 16 decisions, draws once
  stalled, recordings verify), `tests/test_cli.py` (`eval-chain --act temperature:0.75 --clips off`),
  `tests/test_runner.py` (a `temperature:0.75+relax:4` run flipped mid-room by `clips_live` replays bit for bit),
  `tests/test_play_zelda.py` (the live cell in a `relax` mode), `round23.md` §7 (the 20-run merge check).

## 2026-11-14 — The r72 retrain: act modes, more plain-way practice for ow-moblin and ow-zora, second passes at 0.995 (round 22)

- **Which families** (`docs/experiments/round22.md` §7): every family whose rooms, entries, exits or masks changed in
  round 22, ow-octorok from scratch (its task changed most: bomb 0x67's wall, the cave, both ways; round 21's model
  never bombs), the others continued from their round 21 runs (1.4.1.1 is compatible); like-like too, because its
  round 21 run lost 0.90 hearts per episode on the rebuilt states and natural RNG (0.53 in its own evaluation). The
  other 12 families keep their round 21 runs: re-evaluated on the new states and RNG in both act modes, all within
  noise, act modes unchanged.
- **Act mode per family, on evidence** (as in round 21: success first, then hearts within about 0.5 points, argmax
  avoided where it loops more): argmax for ow-octorok, ow-start, ow-leever, ow-tektite, ow-boulder, ow-zora,
  ow-moblin, trap-room and like-like (from sample: equal success and hearts, linger worst 98 steps against 539);
  sample for stalfos-keese-gel (1 loop against 16 by argmax), darknut (0 against 16) and vire (6 against 38, 19 of
  them in 4:0x12 from N). The kept families keep theirs.
- **`off_share: 0.75` for ow-moblin and ow-zora** (`5efba1c`): after the first pass both crossed a D2-approach room
  clearly worse without clips (ow-moblin 0x5b W→E 89-91%, ow-zora 0x5a 96-98%, against 100% with the wrap), so three
  of four episodes play the plain way. It brought ow-moblin's 0x5b to 92% (−0.23) and ow-zora's 0x59 to 100%, not
  0x5a (96%). Kept: with clips both stay at 98.7-99.9% overall (0x5b with the wrap 99.3%, 0x5a 100%).
- **Second passes at `--stop-success 0.995`:** the balanced early stop at 0.99 passed vire (4:0x50 without clips
  95.7%) and ow-zora (0x5a 96%) after about 0.55M steps. vire (4M more), like-like (3.75M) and the `off_share` runs
  continued at 0.995: vire's 4:0x50 off went to 99.0%.
- **ow-moblin from scratch (r72-moblin-new, 8M steps at `off_share: 0.75`) not promoted:** 0x5b W→E without clips
  92.3% at −0.35..−0.37 hearts, no better than the continued r72-moblin-off (91.7% −0.22) and worse in hearts; the
  plain 0x5b stays about 3 points under round 20's pre-clip model (94-96%).
- **Chains with both switch states as the round's measure:** `r72-1k` (clips on) and `r72-1k-noclips`, 1000 runs
  per segment, and `room-stats --noclips` for the per-room split; full route 13.6% and 4.8% (round 21 12.8%).

## 2026-11-14 — One bomb per wall: no BOMB while a live bomb already reaches the wall (round 23)

- **What:** round 22's BOMB mask for `required` families (`ItemsConfig::bomb_targets`, `Session::set_bomb_targets`)
  also leaves out a target one of Link's bombs already lies in reach of (`zelda::bombs::live_bombs`: slots `$10`/`$11`
  in state `$11` placed, `$12` fuse, `$13` blast or `$14` fading; `BombTarget::awaits_bomb`), until that bomb is gone
  or the wall is open. A bomb out of reach blocks nothing; `free` families and the 10th damage-free kill are
  untouched (no limit there).
- **Why:** the wall test runs once per bomb, when its blast ends (`asm:Bomb_TryOpenWall`; a rock wall opens during
  the blast, `asm:RockWall_Update`), and the game accepts a second bomb from the first one's blast on, so a second
  bomb in reach only spends a bomb. stalfos-keese-gel did it at 4:0x21 (1.6-1.8 bombs per visit; r72 problem 2:
  BOMB N on the island, CLIP N, BOMB S at Y `$57`; from W BOMB at Y `$5D` twice). Dungeon 4 keeps 2 bombs for its two
  walls.
- **Evidence:** `crates/zelda/tests/bomb_mask.rs` `one_bomb`, played in 0:0x2c, 0:0x67, 3:0x4c, 4:0x11 and 4:0x21
  from W and from S: after the first bomb the mask offers, no BOMB in any direction until the bomb is gone, and the
  target is then open (at a wall the game itself would have taken a second bomb in the blast); a live bomb out of
  reach leaves the good BOMB offered and it opens the wall; a bomb gone unexploded frees the target. Without the rule
  the test fails at the three dungeon walls in the blast (step 7, slot `$13`). Evaluation (round 22 models, 100
  episodes per state, seed 0, eval-batch, the models' act modes): stalfos-keese-gel (sample) 4:0x21 from S 1.68-1.81
  → 1.18-1.27 bombs per episode, from W 1.73-1.80 → 1.17-1.27, success 99.7% both, 10th-kill tries 0.26-0.28 per
  episode (they keep their bomb); argmax after 1.06-1.24. trap-room (argmax) 3:0x4c 1.04-1.08 → 1.02-1.06, 4:0x11
  1.08-1.12 both (its extra bombs are 10th-kill bombs). The rock walls can't take a second bomb in time (the game
  refuses one in the fuse, and the rock opens as the blast starts).

## 2026-11-14 — 0x5b's last pass: fight first whatever Link holds (round 23)

- **What:** `d2first` step 100 (3:0x5b W → E) drops `treasure: {if_bombs_below: 6}`: the objective kills the three
  Darknuts, takes their bombs and then leaves through the E bomb wall, whatever Link holds. The owner's Nov 9 plan took the
  bombs only below 4 (round 22: below 6, the reserve). `TreasureRule::IfBombsBelow` stays in the route language; no
  step uses it.
- **Why** (r72 problem 1: 145 of 404 full-route visits died there): the rule is read live, so at 6 bombs the
  objective was the wall, and the first bomb Link placed (at the wall or a Darknut; darknut bombs `free` in
  `requires_bombs` 0x5b) left 5 and turned it into the fight. From the D3 segment's replays (r72, 851 last passes):
  below 6 bombs Link cleared the room first in 577 of 603 openings (2.94 kills at the opening), 12% died, survivors
  lost 0.43 hearts; at 6 or more he opened the wall at 0.34 kills, mostly with 4-5 bombs left, stayed 647 frames
  more (against 222) fighting beside the open wall, 41% died (26 of them after the opening), survivors lost 1.62
  hearts. Link reached the room with the same health either way (2.75 / 2.99 hearts).
- **Evidence** (round 22 promoted team, the models' act modes, clips on, the same seeds before and after,
  `target/r23prep/chains/`): D3 segment `--from 3_7cs_0 --stop-at 0:0x74`, 1000 runs: 0x5b last-pass deaths 149 →
  93 of 851 (at 6+ bombs 70 → 16 of 170; below 6 79 → 77), survivors' hearts lost 0.60 → 0.42, frames 1123 → 1080,
  out of Dungeon 3 50.6% → 54.7% (61 runs gained, 20 lost). Full route `--stop-at 4:0x71`, 1000 runs: 0x5b deaths
  145 → 59 of 404, out of Dungeon 3 19.5% → 27.5% (89 gained, 9 lost); Manhandla 64/259 → 69/345 visits. From
  `3_5bw_0` with N bombs and H hearts set (500 runs each, to 0:0x74; deaths in 0x5b, arrivals): 6 bombs 3 hearts
  27.0% → 5.0%, 42.6% → 69.0%; 8 bombs 3 hearts 5.2% → 5.2%, 60.2% → 68.6% (Link no longer leaves at once: 0.84 →
  0.22 hearts lost, Manhandla deaths 157 → 120); 6 bombs 6 hearts 91.2% → 97.4%; 8 bombs 6 hearts 96.8% → 97.0%; 3
  bombs (the rule unchanged) 96.0% / 96.2% and 73.2% / 73.0%. No retraining: darknut's 3_5bw resets now train the
  fight at every bomb count, which a retrain would sharpen.

## 2026-11-14 — One act mode: `temperature:0.5+relax:16` for play, evaluation, chains and training (round 23)

- **What:** every model acts by `temperature:0.5+relax:16` (a temperature-0.5 draw over the joint action at every
  decision; a plain `sample` from the whole policy once Link has made no progress for 16 decisions, until progress):
  `registry.ACT_RULE`, which is `PLAY_ACT` (play-zelda and its live cell, zelda-headless, the golden path) and
  `DEFAULT_ACT` (a run without an `act` file, `train --confirm-act`, `train_round.py --eval-act`); every promoted
  run's `act` file and canonical `eval.json` (eval-batch `r73-canonical`; the old ones kept as
  `eval-<old mode>.json`). `ACT=model` (now the default of `r56_chains.sh` and `eval-batch --chains`) resolves to it.
  Replaces the per-family `sample`/`argmax` choice (rounds 21-22) and the pending 2026-11-13 proposal.
- **Who:** the play default is the owner's choice among the options of `round23.md` §10; evaluation, chains and
  training were left to the lead, who chose the same rule (option A).
- **Why:** on the round 22 team, clips on, 1000 runs per segment (`round23.md` §8): full route 28.7 ± 1.4% against
  30.2 ± 1.5% for the best evaluation rule `escape:16` (within noise), 19.6% for the per-family act files, 14.1% for
  `sample`; it draws every action (67.0% distinct action sequences per start state in single rooms against argmax's
  51.8% and sample's 77.4%), 0.86 moves under 1% per full run (sample 13.6), 3 stuck full runs (plain
  `temperature:0.5` 11: small but real loops, the failure a watcher sees as broken). One rule: what is measured is
  what is watched, and per-family tuning lost (the best mode per family, 24.7%).
- **Version:** 1.4.1.2 (the round's REV): models load unchanged.

## 2026-11-13 — The rest of the first quest: a draft route, drawn on the map before anything is built (the owner)

- **What:** `triforce/draft_routes.yaml` `first-quest` extends `d2first` with the owner's overworld legs and a path
  through Dungeons 5, 7, 6, 8 and 9 to Zelda (`docs/routes/first-quest.md`). A draft is read only by
  `zelda-map.py`; `routes.yaml`, the objective, the chain runner and training are untouched, and no version number
  moves. `game.yaml` got every room of levels 5-9 from the ROM (`scripts/level_rooms.py`), four overworld wrap
  exits, and `shutter: true` on shutter sides (for display).
- **The owner's decisions:** the order 5, 7, the magic sword (after Dungeon 7's heart makes twelve), 6, 8, 9; the
  overworld legs room for room, with screen wraps (0x51, 0x60 round the world into 0x5f, 0x3e, 0x0c) and the
  recorder's whirlwind (0x0b to 0x45, 0x22 to 0x3c, 0x6d to 0x37); the heart containers of 0x5f, 0x2f and 0x47;
  arrows at 0x44 and food at 0x34; carried keys are used for the shorter dungeon ways; the red ring is taken in
  level 9; 0x17 is crossed with the ladder, not a wrap. "I think those routes are solvable for you without me
  needing to walk you through every room. I will make some adjustments then": the agent routes the dungeons and
  presents them on the map.
- **The agent's choices, open to the owner's adjustment:** the shortest path through each level's room graph that takes
  what the game needs; without level 6's wand and level 8's book and magic key; level 9's three key doors paid with
  carried keys (6:0x2d's and 8:0x4c's keys are picked up for them); level 9's bombs from the Patra of 0x16.
- **Why a draft and not a route:** a routes.yaml route needs every room tagged with a family that has a config,
  and its steps feed the objective; five dungeons with unbuilt mechanics (the recorder, food, the candle, shops,
  the whirlwind) cannot meet that, and the owner wanted to see and correct the route first.
- **Evidence:** every draft step was walked in the emulator, one continuous game per dungeon and for the
  overworld, fights skipped (monsters put into the game's own death state), level 9 to the end of the game.
  `game.yaml`'s door kinds equal the level blocks in RAM for all 236 dungeon rooms
  (`tests/test_draft_routes.py`). The level documents carry the traces.
- **Open:** `first-quest.md` "Open questions for the owner" (bombs, rupees, keys or the magic key, the overworld ladder
  clip, clips off on the wrap exits, rings).

## 2026-11-14 — The first-quest draft, the owner's first review: bombs, keys, plain ways (the owner)

- **Bombs:** the speedrun route buys none. Room bombs on the way only: 5:0x65's Gibdo, 7:0x1b's Blue Goriyas
  (fought when the bag isn't full; not 7:0x0c's Dodongos), 9:0x16's Patra (no extra rooms for bombs); otherwise
  drops, conserving bombs, or a cheated bomb. 5:0x56's Dodongos maybe later. No rupee detours.
- **Keys:** a cheated key ends no run, but the aim is a clean run with no cheats: the route takes the keys it has
  (6:0x2d's, 8:0x4c's for level 9). No magic key.
- **Clips off:** every overworld leg has a plain way through the same heart containers (0x5f, 0x2f, Dungeon 5); the
  recorder is allowed with clips off. 0x51 without its wrap exit: S into the Lost Woods, N W S W, out in 0x60, N.
  The draft holds them as `stretch:` blocks like `d2first` (`triforce/draft_routes.py`, `exit: maze` for a maze's
  sequence); `zelda-map.py`'s Clips selector shows either way whenever the route has a stretch.
- **The overworld ladder clip and the rest of the movement** are the next phase; this one ends with the draft.
- **No blue ring:** a different route. No wand, no book.

## 2026-11-14 — Three item kinds and the model conversion (round 24, 1.4.2.0)

- **What:** RECORDER (8), FOOD (9), CANDLE (10) after CLIP, every older head index kept. Each a B item chosen on
  the sub-screen by buttons and used with B, no memory written. RECORDER takes no direction and is offered only
  where `actions::recorder_wanted` (a dungeon room holding a big Digdogger that hasn't heard it; never on the
  overworld yet); FOOD and CANDLE are cardinal, placed ahead like BOMB, tested in the game and masked for every
  family (`items: {recorder|food|candle}` default off). `penalty-attack-miss` charges none of them.
- **The tune's freeze counts as menu frames:** after the recorder's B, 151 frames have no play update (no input,
  no movement, no hit; only the NMI's frame timers run); like the sub-screen they are out of discounting and frame
  penalties, in every total of frames played. The split comes on the first play frame (B+152).
- **Observation:** `history`'s kind one-hot grows to 11; `link` ends in `recorder_usable`, `food_usable`,
  `candle_usable` (the mask bit, as `bomb_usable`: whether the room heard the recorder or a blue candle burned is
  visible nowhere else). Schemas: observation 5, action 3; mask 143, joint 352.
- **Conversion, not retraining:** `triforce convert-model` widens 1.4.1 checkpoints (zero columns by feature name;
  new kind rows = WAIT's with bias −5, so never preferred while WAIT is legal and drawn at most e^-5 as often when
  first unmasked; embeddings from BOMB/WAIT; Adam moments zero-padded). The Rust policy drops all-zero first-layer
  columns and keeps the plain draw's noise columns fixed when kinds are added, so a converted model is bit-identical.
- **Proof:** the 24 promoted runs, 20 episodes per state, seed 0, original on 1.4.1.2 vs converted on 1.4.2.0, in
  argmax and `temperature:0.5+relax:16`: every compared pair per-episode identical (outcome, steps, frames, hearts,
  whole records); the table is in the branch's final report (`target/proof/`).
## 2026-11-14 — State names for later visits; hearts counted along each way (round 24)

- **What:** a route may enter a room from the same side more than once. Each visit has its own start states,
  `<level>_<room><side>_v<visit>_<chain>` (`_v2`, `_v3`, ...; the first visit keeps the bare name), its own curriculum
  tracks (the trajectory directory is the state's name) and its own audit rule. The visit is
  `zelda::game_map::route_visits`: 1 + the earlier steps entering the room from that side, not counting the other way
  of the step's own stretch (both `parts` steps are one visit, one name) nor a step right after one entering the room
  the same way (clips-gauntlet's second target of a visit). A state starts the step its name spells: single-room
  training and evaluation (`start_route`/`start_clips` take the name's visit, then Link's progress), a chain's
  `--from` (`chain.rs` `start_step`, `runner._start_step`), room statistics (`room_stats.state_step`), harvested
  handoffs (named for the visit of the step Link plays). `path` names each room by the next step entering it that
  way after its source's step. The audit's HEARTS rule counts heart-container rooms along the way a step is on: a
  stretch lists its clip way first, so the plain way's steps no longer count the clip way's heart room (the leg's
  coast-heart: 0x5f on both ways). Max hearts: 8 after Dungeon 4, 9 after 0x5f, 10 after 0x2f's cave, 11 after
  Digdogger.
- **Why:** the leg to Dungeon 5 enters nine `d2first` (room, side) pairs again (`0_59w`, `0_5aw`, `0_5bw`, `0_5cw`,
  `0_5dw`, `0_2ds`, `0_2ce`, `0_1cs`, `0_1be`) and Dungeon 5's tunnel cellar 0x07 is entered from S twice; the old
  names wrote both visits to one file and the audit took the first step of a name. A number by visit, not by step,
  stays the same when steps are added earlier on the route, reads as what it is, and is safe in file names and in
  the families' room globs (`<level>_<room>*_[0-9]` takes every visit, so no specialist yaml changes). Every
  existing name is a first visit. A cellar's entry stays `S`: the two tunnel visits differ by visit (which ladder Link
  came down follows from the route), so no new entry letter.
- **Evidence:** the audit of the 397 shipped states, text and JSON (route step and expected hearts of every state),
  is identical before and after; every specialist's start states start the same (route, step) on six seeds each
  (2382 resets, identical); `crates/env/tests/state_visits.rs` (a test route `revisit` from the D4 triforce:
  `0_5dw_v2_0` with that visit's progress starts the second visit and its objective leads S to 0x6d, `0_5dw_0` N to
  0x4d, a plain copy named `_v2` starts the second visit by its name; `--from 0_5dw_v2_0` starts after the first);
  `game_map` `route_visits_name_each_visit_once` (every route: one name per visit); `start_states`
  `state_names_round_trip`; `tests/test_entry_states.py` (the audit on `revisit`: 8 hearts up to 0x5f on either
  way, 9 after the rejoin; `path` names `_v2` files after the D4 triforce).
## 2026-11-14 — Dungeon 5 as route steps (round 24, slice `r24-d5`)

- **Route `d5`** (`{extends: d2first}`; docs/routes/d5.md): the draft's 23 steps with the owner's notes. The leg
  joins it later; until then a development state from `triforce.probe.write_entry_state` (written inventory, never
  installed).
- **The recorder is route progress** (`waypoint: recorder`, `StepProgress::recorder`, `GameView::recorder`): it
  tells the tunnel cellar 0x07's two visits apart and sends a Link who left the Olive Garden's cellar without it back
  down. **A tunnel cellar is left by the step's ladder** (game.yaml exits E/W of an in_cave room: X ≥ $80 or not).
- **`treasure: refuse`** (0x65 westbound, the owner's "never westbound"): no objective, and the pickup (the room's
  item-taken flag rising) costs `penalty-refused-treasure` (−0.75) instead of paying. `Objective::treasure_refused`
  carries it to the critic. A new reward term (REWARD_TERMS 56).
- **Bombed-open walls are open to the path searches** (`seed_from_room_flags` and `update_opened_doors` record bomb
  walls by their room flag as they did key doors): 0x06's way back down to the tunnel needs 0x64's E wall, bombed
  from 0x65. Before, a bomb wall outside a `requires_bombs` room was never passable for the Dijkstra though its
  `bomb_wall` doc said "or once it is open". Changes only an off-route or stairs-step objective behind such a wall.
- **Bombs room by room:** gibdo `required` (0x66 W and 0x65 W, `requires_bombs`), darknut and boss-digdogger `free`
  with `bomb_reserve` 8 (Link holds at most 8) except 0 on the Olive Garden's first visit and on Digdogger; zol,
  pols-voice, dodongo-crossing, equipment-room `tenth`. The 10th kill's bomb stays everywhere.
- **Families:** darknut (+0x64, 0x05, 0x06, 0x37; `clips: true`, measured: no clip site in its Dungeon 3 rooms, so
  nothing changes there), gibdo (0x76, 0x66, 0x65, 0x47, 0x26, 0x14: the empty rooms by the dungeon's main family),
  pols-voice (0x25 and 0x27: its Pols Voices are what 0x27 asks Link to get past), dodongo-crossing (0x56; no `boss-`
  prefix), boss-digdogger (0x24), zol (+0x57), equipment-room (+0x04, 0x07). The Olive Garden is game.yaml's second
  room `name:`.
- **Digdogger:** the big body is 4x4 tiles (`Enemy::dims`) and not killable in the observation; no new feature: its
  type ($38 → $18) and the killable bit tell the model the room heard the recorder. Its rewards wait for the recorder
  kind (second pass).
- **Sword-through needs no reward change:** a hit pays `reward-hit`, walking into the flashing monster costs nothing
  (tested in 0x47); a parried Darknut hit is a miss, as it gives no flash.
## 2026-11-14 — Digdogger's recorder and rewards (round 24, integration)

- **boss-digdogger plays the recorder:** `items: {recorder: true}`; the mask offers RECORDER where a big Digdogger
  hasn't heard it (`recorder_wanted`, out of the doorway: no B item is offered there).
- **The split pays once:** the RECORDER step on which FluteUsedState ($51B) rises from 0 with a big Digdogger in the
  room pays `reward-recorder-split` (0.75, as a Dodongo stun), once per room and episode (REWARD_TERMS 57). A recorder
  use was already never `penalty-attack-miss` (`r24-kinds`).
- **The small Digdogger ($18) is a boss** (`enemy::BOSS_KINDS`): its hits pay `reward-boss-hit` instead of
  `reward-hit` (it is the only form a weapon hurts, so the boss fight's hits are its hits), and linger's boss kill is
  its death, not the split. $18 appears only from a split (Dungeon 5's 0x24, Dungeon 7's three), so nothing else
  changes. No version bump: the round's COMPAT change (1.4.2.0) is not released yet.
- **Evidence:** `crates/env/tests/critic.rs` `digdogger_recorder_split_pays_once_and_the_small_one_is_the_boss`;
  `tests/test_d5.py::test_the_boss_family_plays_the_recorder` (the family's env in 5:0x24: offered, played, split,
  paid once, masked after, a sword hit on the small one pays `reward-boss-hit`).
## 2026-11-14 — The leg to Dungeon 5: its clip way (round 24, branch `r24-leg`)

The overworld leg from the Dungeon 4 triforce to Dungeon 5's entrance, the clip way, as the scouting route `d5leg`
(`{extends: d2first}`, the Dungeon 4 precedent; no stretches, no plain ways: the full route comes with the Lost
Hills). Decided by the agent building it (the owner away):

- **Round the world is a neighbour.** `MapLocation::direction_to` (and Python `get_direction_to`) follow the game's
  next-room rule (asm:Room_CalcNextRoomForDoor): out of column 0 W is room id - 1, out of column 15 E id + 1. 0x60's
  wrap exit into 0x5f is then an ordinary W exit for `route_entry` (entry E), `exit_direction`, `OpenClip`, the
  harvest names and the stretch check, with no second rule beside it.
- **0x55's W part is a game.yaml exit key, `wrap_in: [9, 10]`** (an overworld W/E exit reached only by the screen
  wrap toward it on those rows): the path search gets the wrap as a jump there alone. Elsewhere the overworld wrap
  stays no jump (round 21).
- **The overworld ladder** in the game's ladder rooms (asm:Ladder_RoomIdsOW): overworld water (`$8D`-`$98` but the
  walkable `$8D`/`$91`), crossings and MOVE onto water as in a dungeon, and the ladder clip W/E with the screen
  bounds, no border band and a lay point allowed on water (0x5f's arrival at X `$F0`).
- **An overworld room's own item is an objective** (0x5f's heart container, the only one the game makes): taken by
  default, `treasure: skip` leaves it, the room's item flag says it is gone; `treasure_tile` stands in for the few
  frames before the game makes it. Not a waypoint: a stretch may not hold one, and both ways take it.
- **A step leaving through its cave makes the cave the objective** (0x0b into Dungeon 5 on a route with no later
  triforce step), whatever the milestone target says.
- **The heart waypoint's baseline resets** when a waypoint is done, so 0x2f's take-any cave is judged on its own.
- **The clips switch holds where Link would be stranded** (`objectives::stranded`: an overworld room with no exit he
  can walk to and one he can reach with the skips: 0x5f's water from the wrap exit to the heart's platform). A switch
  off there waits until he can walk on; the envs' CLIP mask follows `GameCompletion::clips_allowed`. Anywhere else
  it takes effect at once, as before.
- **Families by enemy** for the clip way's new rooms (Zoras ow-zora, Moblins ow-moblin, Lynels ow-lynel, Peahats
  ow-peahat, Tektites ow-tektite, 0x0b's Leever ow-leever, 0x2f/0x0f and their caves ow-start); no start_states
  until the leg's states are installed.

## 2026-11-14 — A maze loop is a room transition; routes leave a maze by `exit: maze` (round 24, slice r24-maze)

- **Decision:** a routes.yaml step leaves the Lost Hills (0x1b) or the Lost Woods (0x61) by `exit: maze`, its
  sequence into the maze's destination; leaving by an edge that loops back is a load error. A loop back into the
  maze room (`zelda::MazeLoop`, `Change::maze_loop`) is a room transition everywhere a run is followed (endings,
  rewards, linger, the observation's history, visits, chain records, the heart tracker), though the room id doesn't
  change. A loop is **correct** when it advanced `MazeStep` ($52F) and the objective leads toward the maze's
  destination; every other loop is a wrong exit of the room (a training episode ends `exit-wrong`, a chain counts
  it among the run's wrong exits). Correct loops pay `reward-new-location` once per maze step and count as
  progress. `RoomRecord.maze_loops` / `maze_wrong_loops` count them; a chain visit goes on through loops (one
  record per visit, no bounce).
- **Detection:** same maze room before and after the step, and either `MazeStep` rose (only a matching loop raises
  it) or the step ended on a room transition (the scroll); the loop's edge is Link's facing, the direction
  asm:Maze_CheckStep tests. Random play in 0x1b found no other step that matches (`crates/env/tests/maze.rs`).
- **What a model sees of the maze:** `room_changed` and `entered_from` on each loop, and the room_state feature
  `maze_step` (the last one: `MazeStep` / the sequence's length in a maze room, 0, 1/4, 2/4, 3/4 through the Lost
  Hills; 0 elsewhere, also in 0x0b where `MazeStep` stays 3). It rides on the action kinds' schema 5: `convert.ADDED`
  gives it a zero column, so a converted 1.4.1 model acts as before (`tests/test_convert.py` drops the column with
  the other added ones and gets bit-identical outputs).
- **Changed for `d2first`:** its 0x1b step leaves W, so an N loop there is now a wrong exit (it was invisible
  before: the episode went on). Nothing changes outside maze rooms: 20 runs `eval-chain --from 0_3cc_0` with the
  promoted models give the same jsonl as `main` (the two new record keys dropped), and that segment crosses 0x1b.
- **Scouting route `d5maze`** (`{extends: d2first}`): 0x2d N→W, 0x2c E→N, 0x1c S→W, 0x1b E→maze, 0x0b S→cave,
  ending on entering 5:0x76 (`exit: terminal`, which needs no family). 0x0b is tagged `ow-leever` (success
  `enter-room:5:0x76`, the same line as the leg slice). Its tests start from `0_1be_0` with the D4-end progress
  written in: no played state of the leg exists yet, and `d2first`'s own 0x1b step is picked for the state as it is.
- **Tooling:** Go-Explore's cell key holds the maze step and a loop that advances it is progress; `entry_states path
  --route R` now explores under R's objective (so a maze step on R is followed).

## 2026-11-14 — Dungeon 5's states and curricula: staged starts, skipped fights (round 24, `r24-d5b`)

- **Staged starts by the game's room history:** `ram_randomization: {room_kills: {'(5, 0x05)': [1, 5]},
  room_kills_share: 0.5}` banks k kills in `LevelKillCounts` before a dungeon room's entry
  (asm:RoomHistory_ModifyObjCountUW), so the game itself makes k fewer monsters, and clearing the rest clears the
  room (its push block moves, the Olive Garden's stairs appear; tested with a real sword kill). Training envs only
  (`EnvOptions::staged_kills`, set by the training pool): evaluation, chains, exploration, state builds and play
  meet the room as the game has it. darknut stages the Olive Garden 1-5 and 0x64 1-5 (5 = 0x64's plain way back,
  whose kills stay in the room history), half the resets each. Chosen over a share of hand-made states: the game's
  own mechanism, no file per count, and the full room stays half the resets.
- **The explorer on staged starts:** `python -m triforce.explore --room-kills 5:0x05=K` (track `<state>~k<K>`),
  `--clips off` (track `<state>~plain`: 0x64's fight and push, a room whose one step both ways share). Measured on
  the Olive Garden (3000 iterations; 8000 for 4-6 alive): with no bombs it clears 1-2 Darknuts (3 not), with 4
  bombs 1-5 (6 not), with 8 bombs all 6 (178 steps, 4 hearts left).
- **Skipped fights in state builds:** `entry_states build --skip-fights 5:0x05:E` crosses that step's room with
  every monster put into its death sparkle as it comes out (ObjMetastate `$10`, asm:Obj_EndMetastate: the game counts
  the kills and drops what it drops), so the rooms after it get states now; their manifest entries say
  `fight_skipped: true` and they are to be replaced by states harvested from chain runs once a model clears the
  Olive Garden.
- **Builds keep the route's rules:** a step's skipped key is not required (`treasure: skip`, 0x47, 0x26), a
  refused treasure taken fails the crossing (0x65 westbound), and the step task gives the family's recorder, food
  and candle (Digdogger).

## 2026-11-14 — The leg and Dungeon 5 in `d2first` (round 24, integration)

- **One route:** `d2first` goes on from the D4 triforce (step 133) through the leg (134-185: stretches
  `coast-heart`, `lake-3e`, `mountain`, each with a clip way and a plain way) and Dungeon 5 (186-208, ending on its
  triforce); the scouting routes `d5`, `d5leg`, `d5maze` are gone and `draft_routes.yaml` starts at Dungeon 5's exit
  (docs/routes/d5-leg.md, d5.md).
- **The coast stretch's switch off waits for the rejoin** once Link is past 0x55's river: on its clip way after the
  `wrap_in` step, and on that step itself once he stands where he can walk to its W exit (0x55's W part).
  Measured in the running game for every clip-way room (0x55's W part, 0x54, 0x53, 0x52, 0x51, 0x50, 0x60, 0x5f):
  each reaches 0x4f by the clip way, the switch off there, and goes on by the shared steps into the lake's plain
  way; turned off in 0x55 on the dock side, the plain way takes over at once. Without the W-part rule a switch off
  there left Link stuck in the W part (the plain way's E exit, which he can't walk to); with it, but the hold asked
  with the step of the room before, it let go on entering 0x54 and he bounced between 0x55 and 0x54. Now the step
  of a room just entered is picked before the hold is asked, so the switch is also off from the rejoin's first frame.
- **No cheated bomb where the wall is open** (`cheats::bomb_need`): 0x2c on the plain mountain way, 5:0x66 and
  5:0x65 on the way back. The F148 harvest test moved to 3:0x5b's first visit (its E wall still closed).
- **`--stop-at` a room only the other way plays** is refused up front (exit 2), as the native route already refused
  it (with clips on, 0:0x59 is the coast plain way's).
- **zelda-map's route plan** follows each way: a stretch's plain way starts from what Link carried where the
  stretch parts (0x5f's container, on both ways, counted once: 11 hearts at the D5 triforce, not 12).
- **The audit lists the new steps' states as MISSING (216 lines, 72 names x 3 chains, steps 134-208) until they are
  built:** round 22 built its states on the route branch before merging (`7e2a865` before `90c5d13`), so there is
  no precedent for hiding them; the route goes into `r24` now because the state builds and Dungeon 5's second pass
  build on it. Every other audit line is clean (397 states, 0 problems), and no test needs a new state.

## 2026-11-14 — The leg's states and curricula (round 24, branch `r24-legstates`)

- **Chain `c` of the leg is played from `4_03s_<c>`**, not all three chains from `4_03s_0` as the leg slice's
  scouting build did: the three Dungeon 4 runs carry different rupees (68/57/63) and bombs (0/2/6), and Dungeon 5
  spends bombs (two walls, the Olive Garden, Digdogger), so its entrance states should keep the three histories
  (`docs/routes/d5-leg.md` ledger). Three builds, one chain each; chain 0 is bit-identical to the single-source build.
- **A stretch's rejoin keeps the clip way's states** (`0_4fs`, `0_1ds` are reached on both ways under one name;
  `path` builds the plain way's copies, which stay staged). Dungeon 5's entrance `5_76s_0..2` is `r24`'s (Dungeon
  5's second pass built its 66 later states from it, all three chains descending from `4_03s_0`); this build's
  `5_76s_0` is bit-identical, its `_1`/`_2` stay staged. The plain way's entrance from `0_0bs` was played the same
  way (into 5:0x76 in 12-78 steps).
- **ow-start plays one room per episode** (`one_room: true`, `max_steps` 1000 → 600), the last family whose
  episodes ran on across its rooms. A curriculum frame starts the step its track's seed state enters by, and an
  explored cell restarts its route step at the seed's: a track that leaves a cave back into its room (0x2f, 0x0f,
  0x77) is judged as if Link were walking in. The first explore of `0_0fs` showed it: the explorer scored a second
  walk into 0x0f's cave as correct, and the replay ended there as a wrong exit (`REPLAY MISMATCH`, no track). Every
  room entry of the family has its own start state, so nothing is lost.
- **Curricula:** ow-start (0x2f's take-any cave and its pier, 0x0f's rupees, the Lost Hills' four Ns) and ow-lynel
  (0x60's wrap exit on two rows only) get `curriculum: {enabled: true}`, explored on every state of the family so
  the curriculum's half of the resets covers all of it; ow-zora, ow-moblin, ow-peahat and ow-leever had one and got
  tracks for their new states. ow-tektite and ow-octorok stay without: their leg rooms are walks (0x0c's wrap is one
  CLIP from the arrival).
- **ow-lynel `clips: {enabled: true, off_share: 0.5}`** written out: its leg rooms (0x50, 0x60) are on the clip way
  only, so their states fix the switch on; 0x0a has no CLIP to mask. ow-zora keeps `off_share: 0.75` (0x55 from N,
  0x3f, 0x4f draw the switch; 0x5f has a state per way).

## 2026-11-15 — Round 24's training and promotions (round 24, `r74`)

- **Continue, don't retrain:** every family that gained rooms (darknut, zol, equipment-room and the eight overworld
  families of the leg) continued its converted promoted run (`--load`, `--stop-success 0.99 --sil-coeff 0.1`), 4M
  steps a run at most; the four new families (gibdo, pols-voice, boss-digdogger, dodongo-crossing) from scratch. None
  failed to learn its new rooms, so none was restarted from scratch.
- **Three streams of `--parallel 6`** (18 of the 20 threads, evaluations beside them) instead of one round of 16:
  darknut alone needed most of the night, and the other families could finish beside it.
- **darknut five times, with staged curriculum tracks added between runs:** the explorer cleared the Olive Garden
  with 3 Darknuts alive (3 of 3 states), 4 (3 of 3) and 5 (1 of 3), never with 6; each solved track went into
  `trajectories/darknut` at the next run's start. The Garden rose 39 → 73% with no bombs held, 59 → 87% with 8.
- **Promoted by the standing rule** (success, then hearts, over the old rooms on today's states and over the new
  ones; act `temperature:0.5+relax:16`): 15 families at 02:30, every continued family equal or better on its old
  rooms but ow-moblin `0_3ds` with clips off (94.3% against 97.7%, 1.4 standard errors), accepted for the leg's
  rooms it gained. The chains were measured on this team (darknut r74-darknut4).
- **Not used:** `ow-tektite/r74-leg` (a duplicate trained by a stream stopped by hand) and the interrupted
  `ow-leever/r74-leg`.

## 2026-11-15 — darknut r74-darknut5 promoted on the Olive Garden's hearts (round 24)

- **What:** r74-darknut5 (r74-darknut4 + 4M) replaces r74-darknut4 after the 1000-run chains were measured.
- **Why:** in the Olive Garden by bombs held (0 / 2 / 4 / 8, 300 episodes each, 1200 pooled) it wins 80.9 ± 1.1%
  against 78.6 ± 1.2% (within noise) and loses 2.92 ± 0.08 hearts a fight against 3.54 ± 0.08 (about 5 standard
  errors); its canonical evaluation is no worse anywhere (97.3% −0.55 against 97.0% −0.62; old rooms 99.5% −0.20
  against −0.21; 0x64's plain way 69.7% against 67.0%). The rule ranks by success, then hearts, and the hearts Link
  carries out of the Garden are what the way back lacks (round24.md §11).
- The Dungeon 5 segment was measured again under it, clips on and off (tag `r74b-1k`, round24.md §9).

## 2026-11-15 — The played states after the Olive Garden (round 24)

- **What:** the 48 `fight_skipped` states (`5_04cave` to `5_14s`, chains 0-2) are replaced by played ones. Chain
  runs from `5_76s_<c>` (40 a chain, `--stop-at step:194 --harvest`, darknut r74-darknut3) gave 99 harvested
  `5_04cave` states; the source of each chain is a run whose hearts out of the Garden were about the chain's median
  (5 / 6 / 7 hearts: seeds 2, 11, 17; chain 2's median run, seed 10, failed the build at 0x66 W→N's fight), and the
  rest of each chain was built from it (`entry_states build --start-step 193 --chains c`).
- **Hearts refilled** in the three `5_04cave_<c>` the way every entry state is written (`write_entry_state`:
  `refill_hearts`, `make_snapshot_fresh`, the load check): entry states are full-health and training draws the hp;
  the manifest's `health` keeps the walk's own value, as in every built entry.
- Installed with nothing running; the manifest entries are the played builds' (no `fight_skipped` left); audit 613
  states, 0 problems. The curricula of the seven families whose states changed were explored again.

## 2026-11-15 — 1.5.0.0 (round 24)

- MINOR 5: the route completes five dungeons. The version carries round 24's model-incompatible change (the action
  kinds, 1.4.2.0), so COMPAT and REV are 0. The promoted runs (stamped 1.4.2.0, the same observation, action space
  and network) are stamped 1.5.0.0 by `triforce stamp --force` (a different stamp is only overwritten with
  `--force`); other 1.4.2 runs need the same or `--allow-incompatible-models`.

## 2026-11-15 — Trainings and evaluations wait their turn, two at a time (the owner)

- **At most two trainings or evaluations run at once on the machine** (`$TRIFORCE_MAX_JOBS`, default 2): two side by
  side is a bit more efficient than one, more are not (a load average of 120 when they piled up). A third waits,
  first come first served, and says so (`triforce: NAME is paused until resources are available: ... It starts by
  itself; next update in 5 minutes.`); the training GUI lists it as waiting with its place in line.
- **No controller:** the per-user job registry (`triforce/jobs.py`) is the queue; each job checks its turn under a
  `flock` on the registry, and liveness comes from `/proc` (pid and process start time), never from a job
  reporting in, so a crashed job stops counting by itself. The GUI only reads.
- **Nothing for the caller to do:** every training and evaluation command waits its turn and lowers its own
  priority (nice 15) by default; a round or batch waits once as one job, its children don't. The only knobs are
  the opt-outs: `--no-wait` (start now, still counted; `$TRIFORCE_NO_WAIT=1`) and `--nice N`. `--no-log` jobs wait
  and count too. Play, replay and build tools never wait.
- Jobs already running when this came in are counted (their entries say `running`) but didn't wait themselves.

## 2026-11-15 — Manhandla's dropped bombs first; his drop forced to bombs in training (round 25, `r25-manhandla`)

- **What:** `reward.drops_first` (once the objective is no fight, the wanted drops, bombs below the maximum and a
  heart or fairy below max health, are the only PBRS and `target` destinations; chains build the `target` wavefront
  the same way), `reward.left_drop_penalty` (`penalty-left-drop` per wanted drop left on the floor, REWARD_TERMS 58)
  and `ram_randomization.drop_bombs` (training envs only, `EnvOptions::forced_drops`: the game's help drop armed as
  bombs, `$50` = $0A and `$51` = 1, at reset and after every step while a monster is in the room). boss-manhandla sets
  all three (0.75, 3.0) and draws bombs 2-8. `BombStats` counts dropped bombs (`dropped`, `drop_taken`, `drop_left`,
  `drop_expired`); chain records carry `bombs_in` / `bombs_out`.
- **Why:** the owner: "the agent often leaves without taking bombs if dropped ... force manhandla to always drop
  bombs in training and make it a primary objective to pick them up on win". The game's own mechanism, not a written
  item id: the last hand's group has no bombs, only the help drop gives them. Measured before: 15 of 344 dropped
  bombs left in the d3 segment, 23 of 246 on the full route; after: none.
- **Models:** r75-mh-drop (r71-e + 1M) and r75-mh-fight (+1M, bombs 2-8). r75-mh-fight is the run to promote: d3
  segment arrivals 62.9% → 75.8% (+12.9 ± 1.7, paired seeds), full route D3 exit 36.9% → 45.4% (+8.5 ± 1.4), out of
  Dungeon 4 49.7 → 60.2% clips on, 44.2 → 51.9% clips off (docs/routes/d3.md "Manhandla's drop"). It enters Dungeon 4
  with fewer bombs (3.64 against 4.15: sword kills arm no bomb drop).

## 2026-11-15 — The line drains the fastest jobs first; an express place for short ones (the owner)

The first-come line (above) let long jobs hog it: a three-minute chain queued behind two waiting rounds waited for
hours. The owner: "fast jobs run sooner than later ... the time waited check will EVENTUALLY bring them to the front."

- **Every job estimates its run time.** It names its work in three coarse units (training steps asked for,
  evaluation episodes, chain route steps: runs x the steps from its start to its stop, so a full-route run counts ~9x
  a Dungeon 5 run); a batch sums its entries not measured yet. The estimate is work x rates, a rate the median of the
  last 20 completed jobs that did that work (each records the seconds it ran), defaults measured from this
  machine's logs. A mixed job (a round: training and evaluation) teaches a rate with its other work taken off at the
  other units' rates; without that no round would ever teach the training rate (no job trains without evaluating).
  Estimates are coarse and may be wrong (early stops, load, envs); the ordering only needs short vs long right, and
  the history corrects the rates.
- **Why a score, `estimate - 0.5 x waited`.** Shortest-first alone starves long jobs; first-come alone lets them hog
  the line. The score is the owner's rule: a short job goes first, and a long one gains half a second per second waited,
  so it passes fresh short jobs after waiting about twice its own length. Long jobs may wait long; they always start.
- **Why an express place.** Ordering the line does little when both places are held by hour-long trainings: the
  short job is first in line and still waits an hour. So one more place exists for a job estimated at most 10
  minutes (one at a time; it never holds a regular place): two regular jobs and one short one at most. The machine
  takes a third, short job; it can't take a third round.
- **Why the fallback to first come first served.** Jobs of the previous code (no estimate) wait by join order and
  can't be changed. If new jobs used the score while such a job waits, three jobs could wait for each other in a
  cycle (old waits for an earlier new job, which waits for a later shorter one, which waits for the old one). So
  while any job without an estimate waits, everyone uses the old rule; the score and the express place apply from
  the moment none waits. More than two may run in that transition (an express job beside two old ones); nothing
  hangs, and once the old jobs have drained the line is fully scored. Tested with real processes running a copy of
  the old rule in every join order.
- Still no controller, no new knob: `--no-wait` and `--nice` are the only opt-outs; `$TRIFORCE_MAX_JOBS` keeps
  meaning the regular places.

## 2026-11-15 — Checkpoints are chosen by the chain and confirmed on fresh seeds (round 25, `r25-ckpt`)

- **What:** `train --checkpoint-every N` (`train_round.py --checkpoint-every N`) keeps numbered checkpoints in the
  run dir (`checkpoints/it<N>/`, each loadable like the run); `triforce select-checkpoint FAMILY RUN --segment NAME`
  plays every one, the run's last and the promoted run on the same chain seeds as one batch job, ranks them by
  arrivals then hearts on arrival, and plays the winner, the next best, the last and the promoted again on fresh
  seeds; `--apply` makes the choice the run's `ckpt.pt` (architecture.md "Numbered checkpoints", eval-batch list).
- **Why:** single-room evaluations can't see what the route needs (round 24: r74-darknut4 and r74-darknut5 both 97%
  in single rooms, 34.9% and 46.4% on the Dungeon 5 segment), and the best of N noisy chain measurements is biased
  up, so the number reported is the confirmation's.
- **The darknut curve** (`r75-ck-darknut`: r74-darknut5 + 977 iterations with `--sil-coeff 0.1`, a checkpoint every
  61; D5 segment, clips on, 1000 runs each): the 17 checkpoints span 42.4-47.7% (SD 1.6 points, the binomial
  standard error 1.6), the promoted run 46.4%; on 1000 fresh seeds the screen's winner (it009831, 61 iterations in)
  47.4%, the promoted 47.0%, the last 43.7%. Selection gains nothing over the promoted run (+0.4 ± 2.2 points
  paired); the run's last checkpoint is the worst of the three (−3.3 ± 2.2). What does vary beyond noise is the
  hearts Link carries out of the Olive Garden (6.43 promoted, 5.9-6.4 across the run; SD 0.17 against a standard
  error of 0.08), and it moves the arrivals (correlation 0.69 across checkpoints). Training success, value loss and
  entropy say nothing about it; the Garden alone (300 episodes, 2 bombs) follows it weakly (0.5). Clips off (the
  same fresh seeds): it009831 36.9%, it010014 36.4%, the last 35.6%, it010746 34.1%, the promoted 34.3% (all
  within 2.1 points of noise of each other).
- **Outcome:** darknut stays r74-darknut5; nothing of `r75-ck-darknut` is to be promoted, and gibdo was not run (the
  selection's condition, a confirmed gain, was not met). A model change is judged by 1000-run chains on fresh seeds:
  the paired difference of two models on the same 1000 seeds has a standard error of 2.2 points (the same seeds
  don't make two different models' runs alike), so one arm against another needs about 5 points to be a result,
  3 points need about 2200 runs an arm and 2 points 5000; for darknut, the hearts out of the Garden (step 194's
  `health_in`) is the sharper secondary.

## 2026-11-15 — Hearts priced by what they are worth to the run: `reward.heart_value` (round 25, `r25-value`)

- **What:** `triforce/heart_value.json` ships beside `routes.yaml`: V(step, hearts), the chance that a run entering a
  route step's room with that many hearts is alive when it takes the next triforce, per way (clips on / off), at
  every half heart. `python -m triforce.heart_value <chain jsonl>...` fits it (round 24's `r74-1k` and `r74b-1k-d5`,
  clips on and off, the full route with the segments). A family's `reward.heart_value` turns on `exit` (the success
  terminal's health part V(next step, h) / V(next step, max) instead of h / max), `potential: S` (every change of
  hearts in a room pays S × ΔV at the room's step, beside the flat hit and pickup terms, outside the step's ±1 clamp)
  and `low_health: F` (the hit penalty × 1 + F × (1 − h / max)). All off by default: today's reward bit for bit
  (tested); a family that reads the table refuses to load when its steps no longer match the route.
- **Why:** the reward paid about 2 per heart anywhere (20 × w × h / max and 0.25 per half heart) while a heart's worth
  is steep and local: Gleeok 1 / 2 / 3 / 4 hearts V = 0.22 / 0.59 / 0.86 / 0.95, 5:0x37 0.00 / 0.58 / 0.81 / 0.93, flat
  above 3 at Manhandla and after any boss (the triforce refills). The fit agrees with `Hearts`' independent table
  (round 25) within 0.01-0.04. A potential term gives the price at the hit, not 100 steps later at a discounted exit.
- **The table is data, not a model:** refit it after a round that changes the team or the route (the route check
  enforces the second).
- **Results:** round25.md (the darknut screen: base continued against `{exit: true, potential: 20}`, three seeds,
  1000 paired D5 runs each). Continuations of a round 24 model must pass `--sil-coeff 0.1` as round 24 did (the
  train.py default is 0; the first screen without it lost 12 points of D5 in both arms).

## 2026-11-16 — The honest planner beside the models (the owner, round 25)

The owner, Nov 16, from the round 25 foresight screens: "the honest planner (`plan:K:S`, redrawn random numbers)
runs beside the models. Models alone stay the primary number and what training optimises; the honest planner is a
second, labelled act mode: reported beside it in every chain report, used for the golden path and for play, and to
be tried as a teacher. The full guard (real future) was not chosen: keep its numbers as the comparison, but it is
not to become a default anywhere."

- **The setting: `temperature:0.5+relax:16+plan:16:1`** (`registry.PLAN_ACT`; docs/rust-actor.md "Foresight"). Before
  each decision the env tries the drawn action against one future whose random numbers are redrawn (a natural RNG
  phase keyed by the run, the decision and the future), and when Link would lose health takes the first of the
  rule's 16 best that wouldn't. On the 300-run screens (clips on, the rule's seeds) it matched the full guard within
  noise (D5 91.0 vs 92.0%, D3 78.7 vs 77.3%, D4 99.7 vs 99.3%, D2 98.7 vs 99.7%; the rule alone 47.7, 64.7, 83.3,
  88.3); more futures (S = 4, 8) or refusing only on more than half of them changed nothing beyond noise, at 5-9x the
  emulation, and K = 16 beat K = 4 and 8. Cost: one extra emulation of each decision's action (about 2x the frames of
  a run, 1.7-2.4x the wall time measured).
- **Exact.** A trial comes back to exactly where the run stood (machine, random numbers, every counter of the env
  and the chain, the recording cut back), so a run with the planner is a sequence of button presses like any other
  and its replay verifies on the emulator alone; `guard:1`, a trial before every decision that never replaces, plays
  every one of 1200 screen runs record for record as the rule alone.
- **Where.** Any `--act` (`eval-chain`, `eval-batch`, `r56_chains.sh ACT=`, `zelda-headless.py` and its `--golden`
  path, `play-zelda.py` and its Options menu); never a default: `ACT_RULE`, `DEFAULT_ACT`, `PLAY_ACT` and every
  model's `act` file stay the rule alone, and training never tries actions. Chain reports give the models alone
  first and the planner beside them, labelled.
- **Not chosen: `guard:K`** (the game's real future): a valid run of button presses chosen with knowledge a player
  doesn't have. It stays a spelling for comparison only.

## 2026-11-16 — Round 25's team: eleven families priced by heart value, darknut by a cloned rule (round 25)

- **What:** `reward.heart_value: {exit: true, potential: 20}` in the yaml of darknut, gibdo, goriya, vire,
  stalfos-keese-gel, moldorm, zol, like-like, d2-rope, trap-room and equipment-room; each continued 244 iterations
  from its promoted run (`--sil-coeff 0.1`, `--stop-success 1.01`, seed 75; rounds `r75-f-a`, `-b`, `-c`, darknut
  `r75-f-dk-s75`) and promoted with act mode `temperature:0.5+relax:16`. Darknut is `r75-d537-c5`: 60 more
  iterations from `r75-f-dk-s75` with the scripted 5:0x37 rule's clean runs cloned at weight 0.05 (`train --demos`).
  With them `boss-manhandla/r75-mh-fight` and `ow-peahat/r75-bow-ow` (the 0x1f path costs).
- **Why the whole team at once:** the families were judged as a team on each segment against the team before
  (1000 paired runs, round25.md §11): Dungeon 5 +13.5 ± 2.2, Dungeon 4 +11.0 ± 1.5, Dungeon 3 +5.2 ± 1.8, Dungeon 1
  0.0, Dungeon 2 −1.7 ± 1.4 (its per-room deaths moved both ways between two pairs of files). No segment lost beyond
  noise, so no family was bisected out. The bosses, the wallmaster, pols-voice, dodongo-crossing and the overworld
  families were not retrained.
- **Why cloning for 0x37:** the room's objective was moved to the X `$70` column by `path_costs` and six hand-made
  tracks were put in the curriculum; three retrained seeds still walked X `$78` (1.19 hearts a visit). The straight
  walk already leaves the room 85% of the time, so the curriculum completes at once, and past the door the policy's
  probability of a step west is 0.0000: nothing in PPO makes it try. Cloning the rule's own actions did (0.20 hearts
  a visit, deaths 91 → 28 per 1000 Dungeon 5 runs), at weight 0.05 so the Olive Garden did not pay for it.
- **Measured:** chains `r75-1k` | `r75-1k-noclips`, round25.md §13.

## 2026-11-16 — Not landed: the spawn rule, the clear landing, the 0x1a wrap, the low-health act rules (round 25)

Each was built, measured and left on its branch (`r25-spawns`, `r25-bleedow-tr`, `r25-act`); the numbers are in
round25.md §4 and §10 and in the backlog ("Left open by round 25").

- **`reward.spawn_cost`** (the game's spawn spots as costs in the path search, for every room at once) failed its
  own check: it does not reproduce the hand-placed 0x27 gain, hurts or does nothing untrained, and of three trained
  ow-peahat seeds one helped. Hand-placed `path_costs` with a retrain are the tool that worked. A general mechanism
  that needs per-room judgment anyway is not worth its code.
- **The ladder clip's clear landing** gains 0.05 hearts before Gleeok for 32 frames and a new mask rule; too small
  to carry a rule models were not trained with.
- **The 0x1a wrap** saves hearts in 0x1a and doubles its deaths.
- **Low-health act rules** change nothing: hits per decision at 2 hearts or fewer never drop under any of them.

## 2026-11-16 — 1.5.0.1 (round 25)

REV +1: reward terms, objective data, training options, the planner act mode and thirteen promoted runs. Nothing a
loaded model reads changed, so COMPAT stays 0 and the Cargo workspace stays 1.5.0.

## 2026-11-16 — The rest of the game: order, the planner, cheats, clips off, breaking models (the owner)

The owner, Nov 16, after round 25: "After all of these are done, go for the rest. You beat d5. Now d7 d6 d8 d9. You have
the scouting runs for the route, to get the magic sword." And on its size: "It's going to be harder than you think";
the plan is to come from deeply mining the disassembly and the level documents (`docs/routes/rest-of-game.md` and
the documents it indexes), treated as a project nobody is sure can be finished. Asked before starting, the owner decided:

1. **The planner:** the honest planner runs beside the models (the entry above).
2. **Order:** breadth first to Ganon. Each dungeon and leg gets rooms, states, families and a first trained team
   that completes its own segment at a working rate (about 30% or better), then the next; one optimisation round
   over the whole route after the first complete run.
3. **Check-ins:** run through; a report, a tag and a push at the end of each dungeon; stop only for a decision that
   is the owner's (route, cheats, rules).
4. **Clips off:** built and measured, not tuned: every new stretch has its plain way in the route, states and
   tracks and a clips-off number in each report; no training effort on raising it until the game is finished with
   clips on.
5. **Bombs, rupees, keys a run lacks:** cheated and counted per room (today's rule, extended to rupees at the two
   shops), reported, aim zero. No route change.
6. **Breaking models:** allowed when a family cannot be trained without it; converted where the models stay
   identical, otherwise every family retrained; reported with the COMPAT bump.

The route's order stays the owner's of Nov 13: 5, 7, the magic sword, 6, 8, 9 (`docs/routes/first-quest.md`).

## 2026-11-16 — Schema 6: the one input change for Dungeon 7 to Ganon, every model converted (round 26, 1.5.1.0)

The owner, Nov 16 (decision 6): "A change that breaks trained models is allowed when a family cannot be trained
without it: convert where the models stay identical, else retrain; reported with the COMPAT bump. All input changes
are to be made in ONE break." Design: `docs/observation-next.md` (its §9 is what was built and walked); the tables
as built: `docs/architecture.md` "Observation".

- **What changed.** `OBS_SCHEMA_VERSION` 6, version 1.5.1.0 (COMPAT +1). Columns added at the end of three blocks,
  nothing else: 8 entity features (33 → 41: `touch_harms`, `weapon_target`, `touch_damage`, `visible`, `phase`,
  `phase_time`, `in_line`, `ringleader`), 6 `link` (87 → 93: `sword_blocked`, `sword_blocked_time`,
  `arrow_usable`, `rupee_reserve`, `rupees_spare`, `rupees_few`), 4 `room_state` (85 → 89: `frame_phase_32`,
  `frame_phase_64`, `wallmaster_cooldown`, `wallmaster_lure`). The per-type rules are one function,
  `zelda::object_rules`. A per-family switch `obs.hidden_positions: ram | last_seen | zero` (default `ram`, today's)
  decides what a hidden Red Wizzrobe's or Ganon's position shows: the owner's later answer is a yaml value, not a
  second break. No schema 5 column changes meaning or value: the corrections the late monsters need (a boomerang
  coming home harms nothing, Patra's body can't be hit while a child lives, Manhandla's base never dies, a
  Wallmaster in the wall is not on the floor) are new columns beside the frozen `hurts_on_touch`, `killable`,
  `active`, `hidden`; `tests/test_obs_legacy.py` pins every schema 5 column (hashes over every family's start states
  and 50 seeded steps each, recorded on 1.5.0.0) and passes on 1.5.1.0.
- **Why one break, and why now.** Every input Dungeons 7-9 and Ganon need (`docs/routes/rest-of-game.md` (a), (b),
  (d), `late-monsters.md` §2-§6) is in this one layout, so rounds 26-29 add families and rules, never another
  layout. Correcting the old columns in place instead would have forced goriya (Red Goriyas' boomerangs coming
  home), boss-manhandla (the base) and wallmaster (hands in the wall) to retrain; new columns force none.
- **Plan A (chosen) against plan B.** A: extend `triforce convert-model` to the entity features (zero
  `input_proj` columns by feature name, beside round 24's tower widening) and make the Rust policy drop
  `input_proj`'s all-zero columns as it drops the towers' (`Policy::entity_live`): a zero column adds nothing, but
  it moves the later columns into other lanes of the fixed-order dot product (without the drop one extra column
  changed the last bits in 224 of 240 decisions). About a day of one builder, no training. B: retrain all 28
  families from scratch: their summed lineage is 178.2M env steps (darknut 41.2M, ow-moblin 20.0M, goriya 13.0M,
  boss-manhandla 10.0M, ...), 66 stream-hours, about 33 hours in the machine's two training places before
  evaluations, act checks and chains, with no assurance of getting back to the chain numbers rounds 15-25 reached
  (round 22's ow-moblin from scratch was no better than continuing; the Olive Garden needed 20M of continuation).
  A's cost: four redundant legacy columns, which the optimisation round after the first complete run can drop
  when every family retrains anyway.
- **The conversion.** `triforce --models-dir MODELS convert-model --promoted --out DIR` converted the 28 promoted
  1.5.0 runs of the current families (copies; the sources untouched), stamped 1.5.1.0, `act` files re-bound to the
  new sha1s. The four retired families that still have a promoted run but no yaml (d1-melee, d1-wallmaster,
  d2-goriya, ow-leever-peahat) were skipped.
- **The proof.** Every promoted run, 20 episodes per state, seed 0, in both act modes: the originals on 1.5.0.0
  (`triforce eval-batch --families all --acts argmax,temperature:0.5+relax:16 --episodes-per-state 20 --seed 0
  --parallel 10 --jobs 2 --eval-parallel 5`, branch `r26-obsref` at 34acf55) against the converted copies on
  1.5.1.0 (the same command with `--models-dir` the converted copies, branch `r26-obsbuild`), compared episode by
  episode by `scripts/experiments/r26_obs_proof_compare.py` (matched by start state and seed; the whole record:
  outcome, ending, steps, frames, health, hearts, linger, bombs, visits; and every summary field but the model's
  path, sha1, hash, version and the code's git description; the new config key `obs.hidden_positions` must be
  `ram`). **38,360 of 38,360 episodes identical, every summary equal:**

| Family | Episodes per act | `argmax` identical | `temperature:0.5+relax:16` identical | Success (argmax / temperature) |
|---|---:|---:|---:|---|
| boss-aquamentus | 60 | 60 | 60 | 100.0% / 100.0% |
| boss-digdogger | 60 | 60 | 60 | 100.0% / 100.0% |
| boss-dodongo | 60 | 60 | 60 | 100.0% / 100.0% |
| boss-gleeok | 60 | 60 | 60 | 98.3% / 100.0% |
| boss-manhandla | 60 | 60 | 60 | 91.7% / 95.0% |
| d2-rope | 360 | 360 | 360 | 97.8% / 98.1% |
| darknut | 1800 | 1800 | 1800 | 97.4% / 97.8% |
| dodongo-crossing | 60 | 60 | 60 | 100.0% / 100.0% |
| equipment-room | 360 | 360 | 360 | 99.7% / 100.0% |
| gibdo | 480 | 480 | 480 | 98.8% / 99.6% |
| goriya | 300 | 300 | 300 | 94.7% / 95.0% |
| like-like | 120 | 120 | 120 | 100.0% / 99.2% |
| moldorm | 60 | 60 | 60 | 93.3% / 91.7% |
| ow-boulder | 360 | 360 | 360 | 100.0% / 100.0% |
| ow-leever | 300 | 300 | 300 | 100.0% / 100.0% |
| ow-lynel | 480 | 480 | 480 | 98.5% / 99.4% |
| ow-moblin | 1620 | 1620 | 1620 | 99.2% / 99.1% |
| ow-octorok | 2160 | 2160 | 2160 | 98.8% / 98.9% |
| ow-peahat | 720 | 720 | 720 | 97.2% / 97.2% |
| ow-start | 1420 | 1420 | 1420 | 97.9% / 99.9% |
| ow-tektite | 1320 | 1320 | 1320 | 99.5% / 99.8% |
| ow-zora | 2400 | 2400 | 2400 | 99.6% / 99.6% |
| pols-voice | 120 | 120 | 120 | 100.0% / 100.0% |
| stalfos-keese-gel | 2040 | 2040 | 2040 | 99.8% / 100.0% |
| trap-room | 840 | 840 | 840 | 99.8% / 99.9% |
| vire | 1080 | 1080 | 1080 | 98.5% / 99.5% |
| wallmaster | 60 | 60 | 60 | 100.0% / 100.0% |
| zol | 420 | 420 | 420 | 99.8% / 100.0% |

- **What a model meets now.** A converted model reads exactly its schema 5 inputs; the new columns carry values from
  the first step but weigh nothing until a family trains on (a continuation from the converted run, as each round
  extends a family). Training on them changes those models' behaviour: a REV bump and a re-measure, not this break.
- **Outside this break: the opened bomb holes (branch `r26-steps`, a2c8f4f).** `Room::with_open_doorways` makes an
  opened N or W bomb hole a doorway of the room view, so after a bomb the `target` block and the PBRS change in
  4:0x21 N, 4:0x11 N, 5:0x25 N and 7:0x69 N: an input-meaning change in those rooms, which this proof (run without
  it) does not cover. Measured by its builder on `d2first` (300 runs, the models' act modes): the round 25 models
  play it the same (172 of 177 differing runs differ only in action probabilities, with identical moves; arrivals
  at D4 160 against 160, at D5 68 against 67). Counted as a behaviour change of the merge (REV, re-measure), not a
  COMPAT break.
- **Walked, and still to walk.** The probes of the build (Wizzrobes, Ganon's death, the ringleader, the Bubble's
  block, Patra's children, Lanmola's waiting segments, the Wallmaster lure one pixel off the wall) confirmed every
  row they reached (`docs/observation-next.md` §9); Gohma's eye with real arrows, Ganon's phases with real hits,
  `in_line` against each shooter's own test and a Red Wizzrobe's `phase_time` with retries are code only until
  their rounds walk them.

## 2026-11-17 — One line, one rule: the fallback for older code is gone (the owner)

The machine was restarted on Nov 17 with every job stopped, so no process of the code from before the scored line
was left. The owner: "make sure all worktrees including the main branch have the cooperative scheduling/queueing now, and
no leftover 'in case the old version of the code' is running."

- **Removed:** the first-come-first-served fallback while an entry without an estimate waits (`jobs.turn`'s
  `legacy` mode, the `mode` field of a turn, the plan's `queue` object and `queue.jsonl`), its tests (the copy of
  the old rule run as real processes in every join order), the training GUI's copy of it, and the GUI's scan of
  `/proc` for the logs roots of processes that never registered (`process_log_roots`: it existed for code from
  before the registry). An entry without an estimate, which no code writes any more, counts as estimate 0.
- **Every checkout carries the line:** `main` was merged into every worktree that had commits of its own, and the
  worktrees that were behind `main` with nothing of their own were fast-forwarded to it.
- **Rule from here:** a new worktree branches from a branch that has this commit; a branch from before it is
  merged with `main` before anything is trained or evaluated in its worktree.

## 2026-11-17 — The leg to Dungeon 7 and Dungeon 7 are `d2first` (round 26)

Round 26 first carried the stretch as a scouting route `d7` (`{extends: d2first}`, steps 209-247), as round 24 had
scouted the leg and Dungeon 5. Before any state was built it was merged into the trained route, for the reason round
24 gave: the route is the owner's and fixed, and two routes mean two sets of states, chains and step numbers.

- **`d2first` has 248 steps** and ends on taking the D7 triforce in 7:0x2b (steps 0-208 unchanged: the game start to
  the D5 triforce; 209-247 the leg from 0:0x0b and Dungeon 7). The route `d7` is gone; the draft `first-quest`
  starts at Dungeon 7's exit.
- **Comparing with round 25.** A full run now plays on after the D5 triforce, so "the full route" of round 25 is
  `--stop-at step:209` (the first step after the triforce, reached only by the route's own exit) or the yardstick's
  milestone `full→post-d5`; the segment `d5` arrives at 0:0x0b entered after 5:0x14 (`eval_batch.TARGETS`). The new
  segments are `post-d5` (from `0_0bc_0`) and `d7` (from `7_79s_0`); room-stats has the scopes `to-d7` and `d7`.
- **`heart_value.json`** has a row per route step, so the merge made the table stale and `GameData::load` failed in
  every tool, the fitter included. The length is now checked where a specialist is handed out
  (`GameData::specialist`, the Python config build); the fitter gives the steps up to a triforce that no chain has
  played no curve at all (not the prior's flat 1), and the env prices hearts there by the plain health terms. The
  table was refit from its own r74 chains: rows 0-208 are identical, 209-247 have no curve. So the eleven
  `heart_value` families train Dungeon 7's rooms without the heart price until a team reaches the D7 triforce
  often enough to fit one (`python -m triforce.heart_value <chain jsonl>...`).
- **No version bump:** no trained model reads the route's length; on steps 0-208 the chains play as before
  (round26.md §5).

## 2026-11-17 — 7:0x1b is fought only at 4 bombs or fewer; clips off is not a concern (the owner)

The owner, on the room the explorer could not clear: "as long as you bomb into it, that room IS clearable. You do so to
grab the bombs. Only grab bombs at 4 or less, otherwise traverse the room and get out asap." And: "Clips-off is not
a problem. We might even drop it in the future."

- **7:0x1b** (six Blue Goriyas; the four bombs appear when all are dead; E is a key door, so the room can be
  crossed with the Goriyas alive): the route step is `treasure: {if_bombs_below: 5}` (it was `8`, "when the bag
  isn't full", 2026-11-14). By the ledger a run arrives with 0-1 bombs (three walls before it), so the fight stays
  the usual case and it is the room's bombs that open 0x0c's and 0x29's walls; a run that cannot win it and leaves
  has those two bombs cheated and counted.
- **What stays open in the room** (not rules, work): no full-fight track (the explorer's search does not find 18
  white-sword hits under six boomerangs; staged starts with 2-5 kills banked exist on all chains); today's goriya
  model wins 4%, the honest planner 5 of 10; the rule is read live, so a Link crossing with 5 who throws a bomb as a
  weapon turns the crossing into the fight (round 23's 3:0x5b problem); the N key door spends a key if touched (to
  be vetoed with round 27's `keep_out` doorways when that branch is merged).
- **Clips off:** still built (a plain way for every stretch) and measured in the chains of record, but no work is
  spent on it: no tuning, no scoping of a clip family's switch to single rooms, and its numbers gate nothing.

## 2026-11-17 — A granted bomb opens the wall and does nothing else; the reserve holds inside bomb-wall rooms (round 26)

The owner's standing decision is that bombs a run lacks are cheated and counted, aim zero. The first 1000-run chain of
Dungeon 7 counted 7.7 cheated bombs a run. They were no need of the route: a `requires_bombs` room tops Link up to
one bomb whenever he holds none, and the Nov 11 rule let a `free` family bomb anywhere in such a room whatever the
reserve ("It doesn't apply in `requires_bombs` rooms"). goriya threw the granted bomb at a Goriya and was handed the
next (3.9 bombs a visit of 7:0x19 with none of its own); darknut did the same in 3:0x5b.

- **Rule A.** While the cheat ledger holds a granted bomb in a room whose bomb is for something it opens
  (`zelda::cheats::bomb_opens`: every `requires_bombs` room but Dodongo's), BOMB is offered only in reach of what
  the objective leaves through (`ItemsConfig::bomb_targets` with `CheatLedger::granted`, both envs), in every mode
  but `never`. So a cheated bomb in such a room is a bomb laid at the route's wall.
  - *The criterion is the outstanding grant*, not "Link holds none of his own": F173 uses the grant first, so after
    a pickup the next bomb laid would still be the cheated one wherever it lands.
  - *The 10th kill* did let a grant be spent as a weapon (BOMB anywhere, a forced drop of four for one cheated bomb):
    with a granted bomb outstanding it no longer lifts the limit. With bombs of his own it stays as it was.
  - *Dodongo's room 2:0x0e* is `requires_bombs` without a wall: there the granted bomb is the weapon (the owner, Nov 8),
    unchanged. Manhandla's room grants none once Link is in (its only bomb wall is his way in).
- **Rule B (replaces the Nov 11 sentence).** The reserve means the same inside a bomb-wall room as outside: a
  `free` family at or below it is kept to the route's wall there, the wall open or shut. A fight the bombs are kept
  for says so on its own route step, as Digdogger, the Olive Garden and Dungeon 7's Aquamentus already did:
  `bomb_reserve: 0` on 3:0x5b's last pass (Link's own bombs are the fight's; the room's four, taken after it, pay
  for both walls and Manhandla) and in Manhandla's room; 6 again on 0x5c and from 0x3d on.
  - *Measured first as "only while a wall is still shut"* (so Manhandla needed no route data): Dungeon 7 kept 0.18
    cheated bombs a run, because in 7:0x19 Link threw his second bomb at a Goriya once the wall was open (68 of 250
    visits) and paid for 0x1a's wall with a granted one; and Dungeon 3 lost 16.3 points (3:0x5b's last pass without
    bombs: deaths 3 → 20 of 294, hearts lost 0.13 → 0.74, Manhandla 35 → 62). Rejected in that form.
  - *B2* (keep only the last bomb for the room's wall) was not built: it would leave Dungeon 7 two granted bombs a
    run (0x19, 0x1a) where B leaves none, and the route's reserve already says what 3:0x5b needs.
  - *The reserve is an observation input* (`bomb_reserve`, `bombs_spare`): darknut on that pass and boss-manhandla
    read 0 where they read 6. Measured: they play as under rule A alone (below). No COMPAT bump (no layout or
    meaning changed); a REV bump is due at the merge (the mask and a route's data changed what trained models may
    do).
- **Measured** (300 runs a segment, seeds 0-299, models alone, clips on, round 25's models with the first team's
  goriya `r76-goriya2`; paired differences with their standard error; `scripts/experiments/r26_bomb_table.py`):

  | | out of Dungeon 3 | D3 and D4 (step 134) | cheated bombs, D3+D4 | Dungeon 5 | Dungeon 7 cheated bombs a run | D7 runs reaching 0x1b / 0x0d |
  |---|---:|---:|---:|---:|---:|---:|
  | before | 84.7% | 75.0% | 1.79 | 66.0%, 0 cheated | 7.77 | 179 / 33 |
  | rule A | 79.3% (−5.3 ± 1.8) | 69.0% (−6.0 ± 1.9) | 1.01 | the same 300 runs | 1.57 | 176 / 28 |
  | A + B, first form | 68.3% (−16.3 ± 3.2) | 58.7% | 0.49 | the same 300 runs | 0.18 | 167 / 36 |
  | **A + B as built** | 79.3% (−5.3 ± 3.2) | 72.3% (−2.7 ± 3.8) | 1.00 | the same 300 runs | **0.00** | 170 / 37 |

  - *Dungeon 7:* 7.77 → 0.00 cheated bombs a run, and the Blue Goriya wall rooms do not fall apart without the
    bombs: 0x69 costs 1.07 → 1.66 hearts a visit, 0x19 kills 33 → 36 of 281, 0x1a 49 → 56 of two visits, and as many
    runs reach 0x1b and the Wallmaster room as before; one of 300 took the triforce.
  - *Dungeon 5:* untouched (gibdo is `required`; the 300 runs are the same room for room).
  - *Dungeon 3:* about 5 points lost, all of it rule A: the 95 of 294 last passes of 3:0x5b that arrive with 0-1
    bombs had used 3.1 cheated bombs each as their weapon; without them they lose 0.61 hearts there (it was −0.09)
    and Manhandla kills 27 of them (14). The other 199 play as before. Not weakened to save the number: darknut
    needs a continuation under the rule (the fight by sword at 0-1 bombs).
  - *What is still counted:* 3:0x5b 131 per 300 runs, F173's accounting (the granted bomb is used first at the wall
    although Link then holds the room's four); Dungeon 4's walls 169 per 300 (runs that arrive with none: honest).
- **Left as it is:** F173; `cheats::bomb_need` (a room keeps its need while any of its bomb walls is shut, also one
  the route never opens: 7:0x69's W, 4:0x11's E and W; the bomb in hand is unusable and taken back on leaving).

## 2026-11-17 — Round 27's working answers: the magic sword and Dungeon 6 (the lead; the owner may overrule any of them)

`docs/routes/d6-walks.md` §10 ends with nine questions that are the owner's. Round 27's route vocabulary (the scouting
route `d6`, `docs/routes/d6.md` §14) had to be built before he answered, so the lead gave each a **working answer**.
They are not the owner's decisions: each is the cheapest thing to undo that the walks support, and each names what
changes if he says otherwise.

1. **0x38 and 0x3a, and the 30% bar.** Keep the aim (a first team at about 30% on its segment, decision 2 of Nov
   16) and report honestly. The walks' best plays of the two rooms multiply to 20% from full hearts before any other
   room is counted, and the stretch's survival budget does not close (`docs/experiments/round27.md` §3): if the
   first trained team stays under the bar, the report says so with the rooms' numbers, and the bar is the owner's to move.
2. **Hidden positions for Red Wizzrobes.** The wizzrobe family trains on `obs.hidden_positions: ram` (today's
   default). The walk shows `ram`, `last_seen` and `zero` tell a model the same about where a Red will appear
   (nothing: the spot is drawn on the frame it starts to fade in). The question stays open for Ganon, whose hidden
   position is live in RAM.
3. **The phase counter.** `phase` and `phase_time` stay (schema 6): a Red's frames to its shot are what a player
   reads from the fade. Removing them would be a second model-breaking change, which the owner ruled out.
4. **Bombs in Dungeon 6.** `required` at 0x28's door spot (the room is `requires_bombs`; BOMB only in reach of its
   E wall) and `tenth` everywhere else for the wizzrobe family; no counted cheats for bombs as weapons. vire keeps
   `free`, held by the route's reserve (2 until 0x28, 1 after: Link holds exactly the reserve, so only a dropped
   bomb is free). If the owner prefers `free` with counted cheats, it is one line of the family's yaml.
5. **The doorways into 0x18 and 0x3c, and 0x29's key door.** Masked: game.yaml `keep_out: true` on 6:0x28 N, 6:0x29
   N and 6:0x2c S; no MOVE into them is offered while the route does not leave through them, and a MOVE toward one
   ends at its mouth. By the precedent that a mask offers only what the route step uses (the BOMB mask of `required`
   families). Only doorways game.yaml names are masked: wrong exits elsewhere stay endings.
6. **Rupees and Gohma's arrow.** ARROW is offered in Gohma's room facing N while Link holds more rupees than the
   reserve (1 there), **not** only when the shot would kill: a miss costs a rupee, and the model learns the eye's
   window from schema 6's columns. Runs arrive with 28-40 rupees; a purse at or under the reserve is topped up to 2
   while Gohma lives (cheated and counted). The aimed mask (a miss impossible) remains the alternative if a trained
   boss-gohma wastes the purse.
7. **The gravestone.** Pushed from below (the walk: 40 of 40 at 0.07 hearts, no flying Ghini; the draft said from
   above), and Link stops on the stairs square. The cave's refusal under 12 containers ends the run as `missed`:
   on this route Link has 12 after Dungeon 7, and a run that went on with the white sword has no measurable chance
   in 0x38 and 0x3a.
8. **The graveyard's family.** `ow-ghini`, its own (families are by enemy), initialised from ow-moblin's promoted
   run, which crossed all four rooms 100% zero-shot.
9. **ow-lynel's 0x50.** Retrained for the corridor N from both entries (the wrap's E and the plain way's S), with
   0x60 E → N, 0x32 and 0x22; the clip way keeps its own 0x50 step. Neither way is played today (0 of 40).

## 2026-11-17 — Round 28's working answers: the leg to Dungeon 8 and Dungeon 8 (the lead; the owner may overrule any of them)

`docs/routes/d8-walks.md` §10 ends with nine questions that are the owner's. Round 28's route vocabulary (the scouting
route `d8`, `docs/routes/d8.md` §15) had to be built before he answered, so the lead gave each a **working answer**,
as round 27 did. They are not the owner's decisions: each is the cheapest thing to undo that the walks support, and each
names what changes if he says otherwise.

1. **The leg.** Out of Dungeon 6 the recorder twice from the spot the game sets Link down on in 0x22 (the whirlwind
   was built in round 26; the room's family, ow-lynel, gets `items: {recorder: true}`), then on foot: 0x3c S, 0x4c E,
   0x4d S, 0x5d S by its right opening, 0x6d. Rooms go to families by enemy and were theirs already: 0x22 ow-lynel,
   0x3c and 0x4c ow-octorok, 0x4d, 0x5d and 0x6d ow-moblin. The leg has no clip: `d8` has one way and no stretch.
2. **The burned tree of 0:0x6d** is a secret kind, `burn` (game.yaml's `entrance: {how: burn}`, which nothing read):
   the objective targets the stand tiles of the tree's row (the three E of it, facing W, which is where the route's
   N entry comes down; the three W of it, facing E, for a Link who came by 0x5d's left opening), the model plays its
   own `CANDLE` there, and the stairs are the target once they show. No macro. CANDLE is on for ow-moblin (`items:
   {candle: true}`) and offered on the overworld only where a fire made on the spot burns the route's tree, toward
   it, while it stands and no fire of Link's burns: never beside 0x4d's shop tree, two rooms before in the same
   family. The plain way is the same step (clips change nothing here).
3. **Dungeon 8's steps** are the draft's ten, checked against the walked trace: 0x7e N, 0x6e's N bomb wall, 0x5e
   fought for its key and the N shutter, 0x4e's N key door, 0x3e fought for the E shutter, the one-way 0x3f to its
   stairs, the tunnel 0x2f out by its left ladder (`exit: W`; the right one leads back into 0x3f), 0x4c with its
   corner key and N bomb wall, Gleeok, the piece. Both keys are taken (0x5e's pays 0x4e's door, 0x4c's corner key
   is Dungeon 9's third). game.yaml's wrong note on 0:0x5d ("only the right opening counts") is corrected in this
   step: the file's bytes are in every run's data stamp, which is why the walk left it alone, and a vocabulary step
   changes the file anyway.
4. **Bombs.** BOMB in 0x6e and 0x4c only at their walls (both rooms `requires_bombs`, both played by the BOMB mask of
   `required`). 0x3f's four bombs by the owner's rule for 7:0x1b (Nov 17: a room is fought for its bombs only at 4 bombs
   or fewer, else crossed): `treasure: {if_bombs_below: 5}`. A run arrives there with 0 (one bomb in, 0x6e's wall),
   so the fight is the usual case, and its bombs pay 0x4c's wall and 0:0x05's rock wall on the way to Dungeon 9; a
   run that cannot win it and leaves by the stairs has 0x4c's bomb cheated and counted. Reserves: 1 to 0x6e's wall,
   2 from 0x5e (the two walls still ahead), 1 after 0x4c's. `rupee_reserve: 8` from 8:0x4c: its arrows (the walk: 2.8
   a crossing, 5 at most) are paid from what Link holds above 8 (runs arrive with 25-40), and 8 shots stay for
   Ganon's silver arrow. The 8 is the lead's number, not a measured need.
5. **Masks.** `keep_out: true` on 8:0x5e E and 8:0x4e W (key doors off the route: each takes a key on the first frame
   of pressing into it). ARROW is on for 0x4c's family (`arrows: true` on pols-voice), **not** narrowed to "a Pols
   Voice on Link's line": a miss costs a rupee and the model learns the line from the positions it sees, as with
   Gohma's eye (round 27's answer 6). The aimed mask stays the alternative if a trained pols-voice wastes the purse.
6. **Families, by enemy.** darknut: 0x5e and 0x3e (fought), and the two rooms that are only crossed, 0x4e and 0x3f
   (a Blue and two Red Darknuts, three Gibdos, two Bubbles: half Darknuts, and today's darknut model is the one that
   crosses 0x3f 40 of 40). pols-voice: 0x4c. boss-gleeok: the four-headed fight. **0x6e stays boss-manhandla** (a
   Manhandla is in it) though it is crossed, not fought: a route step may now name its own bomb mode (`bombs:
   required` on the step replaces the family's `items.bombs` there), which was the smallest mechanism that keeps the
   room with its monster's family. If the owner would rather have it in a crossing family (trap-room and gibdo crossed it
   60 of 60 zero-shot), it is the step's `specialist:` and one line of game.yaml. Fighting a Darknut room in parts is
   dropped from the plan (the walk: no gain); `MAX_RETREATS` stays as it is.
7. **The `stuck` rule against a hold** (found by the Dungeon 9 walk, needed from Dungeon 6 on: 6:0x38 and 0x3a hold
   three Like-Likes each). A one-room episode ended `stuck` after 50 decisions in one place, and a Link held by a
   Like-Like cannot move. Decisions made or ended while he is held (`IsLinkParalyzed` `$512`) no longer count toward
   the 50; the count neither grows nor starts anew, and `max-steps` still ends a hold that never does. The rule lives
   in the single-room env (`env::end_conditions`, the `Timeout` condition); a chain run has no such limit (it ends a
   room by its step count or its family's no-progress limit), so chains play as before.
8. **Demonstrations.** The walks' winning scripts are rules over the env's own actions in
   `scripts/experiments/r28_demos.py` (one rule a room: the whirlwind, the tree, 0x5e, 0x3e, 0x4c, Gleeok), each with
   the share of runs it wins through the env from staged states (`docs/experiments/round28.md` §5). They are for
   `train --demos` beside the planner, not instead of it; which teacher a family gets is decided when it is trained.
9. **Proof.** `crates/zelda/tests/d8.rs` walks the stretch by the objective and the masks from Dungeon 6's triforce
   to Dungeon 8's, and the round 25 team plays 300 full-route `d2first` runs on the build before and after the
   change, compared field by field (round28.md §4).

Not answered here, still the owner's (round28.md §7): the bar for the stretch (the best plays leave about four hearts
after Gleeok), and whether 0x5e and 0x3e are trained with hearts-at-exit priced above everything else.

## 2026-11-17 — Round 29's working answers: the leg to Dungeon 9, Dungeon 9, Ganon and the end (the lead; the owner may overrule any of them)

`docs/routes/d9-walks.md` ends with six questions and `docs/routes/d9-fights-walks.md` §9 with seven that are the owner's.
Round 29's route vocabulary (the scouting route `d9`, `docs/routes/d9.md` §13) had to be built before he answered,
so the lead gave each a **working answer**, as rounds 27 and 28 did. They are not the owner's decisions: each is the
cheapest thing to undo that the walks support, and each names what changes if he says otherwise.

1. **The red ring detour is taken.** On the crossings alone it loses 1.4 hearts and costs three bombs
   (`d9-walks.md` §4); it pays through the fights: by the best play seen the fights cost 41 hearts without the ring
   and 26 with it (`d9-fights-walks.md` §6). So `d9` has the detour's nine steps (0x26 E wall, 0x27 N wall, 0x17 N
   wall, 0x07 emptied, cellar 0x00 with `waypoint: ring`, and back). Without the ring the route would be the same
   steps less 321-328, and 0x16 left N on its first visit.
2. **0x16's Patra is fought for its four bombs, after the ring** (step 329, the second visit, from S). On the first
   visit (step 319, W to S) it is passed: `treasure: skip`. By rule the fight costs 8.65 hearts without the ring and
   2.33 with it, so its place after the detour is the walk's.
3. **Missing bombs are cheated and counted.** A run with no drops reaches 0:0x6d with none and meets five walls
   before 0x16's four (the rock wall of 0:0x05, 9:0x65 N, 0x26 E, 0x27 N, 0x17 N): each is one bomb written and
   counted in the run's ledger, by the standing rule (the owner, Nov 14: bombs only from rooms on the way and drops, else
   cheated). `bomb_reserve` is the walls ahead before the next bombs (5 from 0x6d, one fewer after each; 4 again
   from 0x06, down to 0 after 0x04's). A full bag out of Dungeon 8 is not made a goal of the earlier rounds.
4. **9:0x14 is cleared** (`treasure: clear` on step 317): walking its spiral a Like-Like holds Link in 20 of 20
   runs (4.4 hearts), killing what stands in the lane costs 0.05. The room's exit counts only when its five
   Like-Likes are dead. The same key on 0x20's first visit (step 337): its five Wizzrobes are fought on arrival, so
   the second visit finds the room empty and the block moves at once.
5. **0x47's potion ends the step as `missed`.** The take-any cave's left ware takes the fifteenth heart container
   for good; nothing masks the walk onto it. The step's `waypoint: heart` is satisfied by the container alone, and a
   Link who leaves with the potion has missed it: the run ends there, as a refused sword cave does.
6. **The silver arrow is a masked action, not a learned one.** ARROW is offered in Ganon's room only while he is
   brown, only facing him, only from his row or column (Link's Y − his in 0..20, or Link's X − his in −3..17), and
   never in Zelda's room. `requires_rupees: 1` in 9:0x42 while he lives (topped up to 1, cheated and counted, when
   Link has none); `rupee_reserve: 1` through level 9. The walk: one arrow kills in 20 of 20, a wooden arrow or a
   shot at the blue Ganon only burns the rupee the kill needs.
7. **The walks' fighters are demonstrations.** `scripts/experiments/r29_demos.py` asks each of them once per
   environment action and plays its choice by MOVE, WAIT, SWORD, BEAMS, BOMB, CANDLE, RECORDER and ARROW; the rows of
   the runs that win are for `train --demos`, beside the planner, for the new families (lanmola, patra, ganon) and
   the widened wizzrobe. The shares each rule wins through the env are in `docs/experiments/round29.md` §6. The
   Patra rule kills the child in slot 3 first while the first pattern runs (the pattern then never changes): that
   quirk is in the demonstrations and in no reward. The one-worm re-entry of 0x55 is not used (it is a wrong exit
   and no cheaper).
8. **The first frame of game mode `$13` is the route's last step**: 9:0x32 `exit: end`, the ending
   `game-completed`, a chain run's success "the game ended in ...". The credits are not played.
9. **Ganon's hidden position stays on `ram`** (`obs.hidden_positions`, the default; the ganon family names
   nothing) **until the owner decides.** The walk's table, 20 runs each from 15 hearts
   (`d9-fights-walks.md` §4.6):

   | Eyes | no ring | red ring |
   |---|---|---|
   | `ram` (his true position every frame) | 20 of 20, 1.25 hearts lost | 20 of 20, 0.31 |
   | the screen, "tells" (the last flash, a fireball's birth, the two jump spots) | 14 of 20, 6.25 | 20 of 20, 1.79 |
   | the screen, "sweep" (no births) | 10 of 20, 10.1 | 20 of 20, 3.68 |

   With `last_seen` or `zero` the fight objective's target, which follows his RAM position, would leak it through
   the `target` input and would have to change with the key.
10. **`keep_out` on 9:0x26 S and W** is the vocabulary step's own addition, beside the walk's 0x63 N and S: 0x26
    is crossed twice with exactly the keys the route needs, and both are key doors off the way.
11. **The block clips of the ring rooms are the clips way** (the lead's working answer to the owner's question 3,
    round 29's states step; clips on is the owner's primary way): with the run-time clips switch on 0x55, 0x07, 0x20
    (from N) and 0x03 are left by `CLIP` to their stairs with their monsters alive; 0x61 is fought (its clip and the
    return past the live Patra cost 1.40 hearts against 0.63); every fight stays the clips-off way. Built as three
    one-step stretches of `d9` (`ring-07`, `arrow-20`, `arrow-20n`: the return visits find 0x07 and 0x20 full on the
    clip way, holding the kills of their fights on the plain way; 0x20's first visit is crossed, not emptied, with
    clips), a stretch whose two ways leave a room by the same exit as different steps (`routes.yaml` header),
    `clips: true` for wizzrobe, lanmola and like-like (half their episodes with CLIP masked, the standing rule; not
    scoped to rooms, the owner's word: on the clip way the objective also takes a skip through 9:0x51's blocks and
    out of 0x04's ring), and a start's kept kills that follow the switch (`objectives::start_banked_kills`; the env
    decides the switch before loading such a state). If the owner says no, the stretches and the three `clips:` lines go.

Not answered here, still the owner's (round29.md §8): the survival gap (the best plays seen cost about 23 hearts on the
route and 26 in the fights with the ring, of 15 containers and no refill; with the block clips of 0x55, 0x07, 0x20
and 0x03 the fights cost 15), and the clips way above.

## 2026-11-17 — Every completed stretch lands in the main checkout, pushed and playable (the owner)

The owner: "I want to add a directive, that after each completion (like d6 done, d8 -> d9 etc) gets merged back into
triforce and pushed. I really want to be able to do play-zelda and see the progress as you work."

- **What lands:** each stretch of the rest of the game when its first team takes it at a working rate (decision 2
  of 2026-11-16): Dungeon 7 with its leg, the magic sword and Dungeon 6, Dungeon 8, Dungeon 9 with Ganon. It sharpens
  decision 3 ("a report, a tag and a push per dungeon"): the push is of `main`, and the main checkout itself is left
  able to play the stretch.
- **How:** the checklist in `AGENTS.md` "The owner's standing rules": `main` merged into the line and the suites green,
  `main` fast-forwarded, the module rebuilt in the main checkout, the promoted runs copied into its `models/` with
  their `promoted`, `act`, `version` and `eval.json`, trajectories copied, a short chain from the main checkout as
  the proof, the tag, the push, the report.
- **Not held back:** a stretch is landed when it is complete, not together with a later one. The optimisation round
  after the first complete game lands the same way.
- **In between:** work in progress is watched from the line's worktree with its own models
  (`TRIFORCE_MODELS_DIR=$PWD/models .venv/bin/python play-zelda.py`).

## 2026-11-17 — The remaining dungeons are prepared in parallel; training is the serial resource (the owner)

The owner: "You KNOW we are doing d7 d6 d8 d9. Why do it sequentially when you could do it in parallel? Do your best to
parallelize this, and at the end you can always clean up, refine, like you would have done anyway. I mean look at
the retraining you would do... that all can be front loaded looking at the dungeons first anyway."

- **Lanes.** Each stretch (Dungeon 7, the magic sword and Dungeon 6, Dungeon 8, Dungeon 9 with Ganon) has its own
  lane of work that needs no job place: walk the running game, build the route vocabulary (steps, masks, objectives,
  families), build start states and curricula (fights the explorer cannot clear are skipped or staged; inventories
  staged from the ledgers, rebuilt from chain runs' harvested states later), write the family files. The lanes run
  at once, one worktree each; a lane's next step starts when its previous one reports.
- **The serial resource** is the job line's two places (trainings, evaluations, chains): preparation exists to keep
  it fed. Order: the next landing's families first (Dungeon 7), then whichever lane has states ready.
- **A family is trained once on all its rooms.** A family whose monsters are in several of the remaining dungeons
  (Wizzrobes in 6 and 9, Blue Darknuts in 8 beside Dungeon 5's, Like-Likes, Zols, Gibdos, Pols Voices) waits for
  those rooms' states and trains on them together, instead of being continued once per dungeon. A scripted rule
  that wins a room in the walks becomes demonstration rows (`train --demos`) during preparation.
- **Integration.** The vocabulary branches of Dungeons 8 and 9 start from Dungeon 6's and are merged in route order
  by one integration step with the suites and a full-route identity chain, as round 26's three branches were.
- **Landing is unchanged:** each stretch lands on `main` when its team takes its segment (the entry above); the
  clean-up and tuning round comes after the first complete game.
- **Given up for it:** the honest planner's 1000-run chains with clips off for round 25 (the clips-on set is in
  round25.md §13); they are measured when the line is idle.
- **The CPU is the scarce resource, not the GPU** (the owner, the same day: "the CPU load is the problem not the gpu
  load... You are constantly overloading the cpu. Optimize for that. But really, just let the cpu queueing handle
  most of this... Just make sure training and evals go into the queue (as they already do!)"). The job line stays
  as it is and carries everything that plays models. What agents start outside it is capped: one heavy thing at a
  time per agent (an explorer, a state build, cargo, pytest or a many-trial walk script), explorers on 4 threads,
  `CARGO_BUILD_JOBS=4`, all under `nice -n 10`, full suites once at the end of a task, and nothing heavy started
  while the load average is above 30. The GPU has not been a limit in any round.

## 2026-11-18 — Clips only: the no-clip way is dropped; the Lanmola room is clipped (the owner)

The owner: "The lanmola room should be bypassed with a block clip. From here on, you can drop the no-clip runs. They
were an interesting spot of comparison, but should be dropped in favor of just clipping through blocks when needed."
(Nov 17 already: "Clips-off is not a problem. We might even drop it in the future.")

- **Supersedes** the Nov 13 rule (round 22) that clip families train half their episodes with CLIP masked and that
  every chain and evaluation is measured both ways, and decision 4 of 2026-11-16 ("clips off built and measured,
  not tuned").
- **From here on:** chains, checkpoint selection and evaluations with clips on only; no `-noclips` tags; a clip
  family's new rounds train with `off_share: 0`; no new plain way is built; a room the route clips is not fought,
  staged or demonstrated (Dungeon 9: 0x55's Lanmolas, 0x07 before the ring, 0x20 from N, 0x03); where a hard room
  can be passed by a block clip, that is the way (the remaining hard rooms of Dungeons 6-8 are scanned for it).
- **Kept as it is:** the route's existing plain ways and forks, the run-time switch and `play-zelda.py`'s key `c`
  (from Dungeon 7 onward a run with clips off plays ways no model is trained on), the clips-off numbers already in
  the round documents.
- **What it buys:** half of every clip family's training episodes, half of the chain measurements, and in Dungeon 9
  the worst fight of the stretch (0x07 before the red ring: 9.35 hearts by the rule against 1.3 by the clip).

## 2026-11-18 — goriya `r76-goriya4-s78` at its checkpoint it004511, ow-zora `r76-zora-arrows`; boss-digdogger and wallmaster kept (round 26)

- **What:** three continuations of `r76-goriya3` (seeds 76, 77, 78; 488 iterations, `--sil-coeff 0.1`, the food
  demos at 0.05, a checkpoint every 30) on the code with the bomb rule and `heart_value.json`'s curves for steps
  209-247; one of boss-digdogger `r76-b` (`r76-digdogger2`). Each run's checkpoint chosen by the `d7` segment
  (`select-checkpoint`, 1000 screen seeds, the best and the last again on 1000 fresh ones).
- **Chosen:** `r76-goriya4-s78` it004511, 40.0% on the fresh seeds against 25.4% for `r76-goriya3` (+14.6 ± 2.0;
  `s77`'s last 36.2%, `s76`'s it004601 33.4%). The rooms it also plays before Dungeon 7 were checked on 1000 paired
  runs: Dungeon 1 −0.2 ± 0.4, Dungeon 2 −2.1 ± 1.7, both within two standard errors. The best of three seeds on
  fresh seeds, not the run with the best old segments (`s77`: +0.6 and +0.9): Dungeon 7 is what the stretch needs,
  and the 3.8 points between them is more than either old segment moved.
- **ow-zora `r76-zora-arrows`** (244 iterations from `r76-b` with the 75 harvested starts of 0:0x44 entered at X 128,
  round26.md §15): the leg's arrivals at Dungeon 7 98.4% against 90.9% on fresh seeds. ow-zora plays every
  overworld stretch, so a run is promoted only if none of the four earlier stretches is worse beyond two standard
  errors of the paired difference (1000 runs each, the same seeds for both): after Dungeon 2 +1.4 ± 1.0, after
  Dungeons 1 and 3 equal (100%), the leg to Dungeon 5 −0.1 ± 0.1. The harvested states are not committed (as every
  harvested state); the yaml's `harvested_fraction` finds none in a fresh clone and trains on the seed states.
- **Kept:** boss-digdogger `r76-b` (`r76-digdogger2` led the screen by 1.7 points and lost it on fresh seeds, 25.2
  against 25.4%); wallmaster `r76-wall-1` (round26.md §14).
- **Measured:** the chain of record `r76-1k` (round26.md §16).

## 2026-11-18 — 1.6.0.0: six dungeons (round 26)

MINOR +1: the route completes Dungeon 7, from its entrance in 40.0% of 1000 runs with the models alone (`r76-1k-d7`),
above the working rate the owner set for a first team (about 30%, decisions 2026-11-16). COMPAT 0, REV 0: nothing a
loaded model reads changed since 1.5.1.0, so the 1.5.1 runs are stamped 1.6.0.0 (`triforce stamp`), not converted.
The Cargo workspace is 1.6.0.

## 2026-11-18 — The no-clip runs are dropped; the Lanmola room is bypassed by its block clip (the owner)

The owner, Nov 18: "From here on, you can drop the no-clip runs. They were an interesting spot of comparison, but should
be dropped in favor of just clipping through blocks when needed." And: "The lanmola room should be bypassed with a
block clip." As the lead passed it on, and as the first Dungeon 9 team applied it (round29.md §16):

- **No clips-off measurement**: no `CLIPS=off` chain, no `-noclips` tag, no `--clips both` evaluation. Chains,
  checkpoint selection and evaluations play with the run-time clips switch on.
- **No episode with CLIP masked**: a clip family's yaml is `clips: {enabled: true, off_share: 0}` from the next
  round that trains it (round 29's first team: wizzrobe, lanmola, like-like, ow-moblin, ow-zora, ow-leever,
  ow-boulder, ow-lynel, stalfos-keese-gel; the others keep their line until they are trained again). A family with
  `off_share: 0` is evaluated with the switch on only (`triforce.clips.default_mode`; it was `both` for every clip
  family). A start state the route enters on its plain way alone still fixes the switch off, so such a state is
  still drawn in training and is left out of a clips-on evaluation.
- **A room the route clips is not fought**: 9:0x55 (the Lanmolas), 0x07 on its first visit, 0x20 from N, 0x03. The
  family's work there is the `CLIP` and the way on; their fights get no demonstration rows, no staged starts
  (wizzrobe's `room_kills` lost 0x07 and 0x20) and no curriculum tracks.
- **No new plain way** is built; the plain ways in the route stay as they are, untrained.

This supersedes Nov 13's "the models need to be trained with clips enabled, and also with the clip action masked"
and round 29's working answer 11 in so far as it kept the fights as the clips-off way.

## 2026-11-18 — Round 29's first two teams: what was kept for the stretch and why (round 29)

- **What:** the second team for steps 297-357 (round29.md §16-17): lanmola `r79b-lanmola`, wizzrobe `r79b-wizz-s80`,
  patra `r79b-patra`, like-like `r79b-like`, zol `r79b-zol`, ow-boulder `r79b-boulder`; ganon, ow-moblin, ow-zora,
  ow-leever, ow-lynel, stalfos-keese-gel the first team's `r79t5-*`. Chains `r79b-1k`: `d9` 143 of 1000 end the game
  (the first team 5; +13.8 ± 1.1 paired), `post-d8` 39 of 1000 (997 reach Dungeon 9).
- **Two heart fits taken from the Dungeon 8 team's branch** (`d6`, `d8`) before the first round: the wizzrobe run
  continued was trained with Dungeon 6's hearts priced, and without the table its Dungeon 6 episodes would have been
  priced by the plain health terms. Then **`heart_value.json` fitted on `d9`** (rows 0-296 equal to the `d8` table's
  field by field), so one table prices `d2first`, `d6`, `d8` and `d9`.
- **wizzrobe is kept for this stretch only.** Every wizzrobe run trained here learns level 9 and pays in Dungeon 6
  (`r79t5-wizz` 6:0x38 78.0% → 70.7%, past the three-point bar; `r79b-wizz-s80` 72.0%, 0x3a 79.0% against 72.0%).
  Nothing else plays level 9's Wizzrobe rooms, so the stretch's chains use it; the run for the whole route is the
  Dungeon 6 lane's call. Of three seeds, s80 was chosen by the dear rooms before the ring (0x07, 0x65, 0x30).
- **A room not learned is looked at before a second round**, and the cause decided the fix: 0:0x17 from S had no
  curriculum (its explorer tracks never loaded) and no demonstrations, so `curriculum: {enabled: true}` and the
  ladder rule's rows (`r29_demos.py ladder-17`); 9:0x55's clip worked but the lane to it wandered, so the explorer's
  three wandering tracks were set aside for the clip rule's, the demonstration rows tripled at twice the weight and
  the round doubled. Both rooms went to 300 of 300.
- **A mask was tried and not used**: `keep_out` on 9:0x55's S doorway does not hold at the entry square (backlog);
  reverted rather than changing the executor in the middle of a round.
- **Unconfirmed starting runs**: `r78-skg` and `r76-zora-arrows` were continued as their families' newest before
  their own teams' chains confirmed them; `r79t5-base` (the continued runs under this code, same states and seeds)
  judged every continued run on equal terms.

## 2026-11-19 — No potions, no CONTINUE (the owner)

Asked what closes the survival budget of the last stretches (Dungeon 9's rooms cost 18.6 hearts against 15
containers in the second team's chain, with no refill but drops; arriving with 12 hearts instead of 15 cuts the share
of runs that end the game from 14.3% to 3.9%), with the potion and the game's CONTINUE as the two route-level
answers. The owner: "We aren't doing potions or continues, that's the call."

- A run is one life from its start to the ending. A death ends it; CONTINUE is not modelled, measured or trained.
- No potion is bought or taken: 0x47's take-any stays the heart container, no medicine shop joins the route.
- The budget is closed by play: hearts carried into the dear rooms (heart value, starts at the hearts runs really
  bring), block clips where one exists, drops, and the planner as a teacher (it wins 73% of Dungeon 9 and 69% of
  Dungeon 6 with the same inputs, by losing about half the hearts).
- The other open items (Dungeon 2's loss with the Dungeon 7 Goriya, Dungeon 8's landing, the leg's hearts, a complete
  run from power on) are the lead's to schedule.

## 2026-11-19 — The magic sword and Dungeon 6 are `d2first` (round 27)

Round 27 carried the stretch as the scouting route `d6` (`{extends: d2first}`, steps 248-280) while its states,
families and first team were built; with a team over the working rate on Dungeon 6 it was merged into the trained
route, as round 26 merged `d7`.

- **`d2first` has 281 steps** and ends on taking the D6 triforce in 6:0x0c (steps 0-247 unchanged: the game start to
  the D7 triforce; 248-280 the leg to the magic sword and Dungeon 6). The route `d6` is gone; the draft
  `first-quest` starts at Dungeon 6's exit.
- **Comparing with round 26:** its full route is `--stop-at step:248` or the yardstick's milestone `full→post-d7`;
  the segment `d7` arrives at 0:0x42 entered after 7:0x2b. The new segments are `post-d7` (from `0_42c_0`) and `d6`
  (from `6_79s_0`).
- **`heart_value.json`** is refit under `d2first` from the same 26 chain files; the table came out byte-identical
  to the one composed from `d2first`'s rows 0-247 and `d6`'s 248-280 (round27.md §13.2).

## 2026-11-19 — One team from two lanes; the landing held for ow-lynel, then landed (round 27)

- **One team:** no family changed on both `main` (round 26) and the Dungeon 6 lane from different bases, so each
  family takes the side that changed it: wizzrobe `r80-wplan-s78`, ow-ghini `r77-ghini`, boss-gohma `r77-gohma` and
  `r77-b` for ow-lynel, ow-moblin, like-like, stalfos-keese-gel, trap-room, vire and zol from the lane; goriya
  `r76-goriya4-s78`, ow-zora `r76-zora-arrows`, wallmaster `r76-wall-1`, dodongo-crossing `r76-c` and
  equipment-room `r76-c` from `main` (equipment-room also plays the tunnel 6:0x08: 99.9% against the lane's
  `r75-f-c` 99.5% of 2700 single-room episodes). Round27.md §14.1.
- **Measured** (`r77-1k`, round27.md §14.2): `d6` 30.0%, `post-d7` 14.4%; every earlier segment within noise of
  `r76-1k` but after Dungeon 2, 90.1% against 95.7% (−5.6 ± 1.2), lost to ow-lynel `r77-b` in 0:0x0a. On the full
  route (300 runs, the same seeds) that is the D5 triforce 14.3% against 27.0% (−12.7 ± 3.3).
- **Held** (the lead, Nov 18): round 26 landed with Dungeon 2's goriya loss, and this stretch was to land the same
  way, but halving the runs that reach the D5 triforce is not a price for a stretch the full route finishes in 1 of
  300, and the owner watches runs from the start. `main`'s ow-lynel `r74-lynel` plays 0x0a and cannot play the leg's
  0x50, the lane's the other way round, so one joint continuation trains both. It lands when the stretches ow-lynel
  plays are measured again (after Dungeon 2 and the leg to Dungeon 5 paired with `r76-1k`, `post-d7`, the full
  route at 1000 runs paired with `r76-1k-full`) and the full route's D5 and D7 triforce rates are within noise of
  `main`'s.
- **Landed** (Nov 19) with the joint continuation `r27l-lynel-s81` (from `r79t5-lynel`, 0x0a's harvested handoffs at
  `harvested_fraction: 0.2` and `r74-lynel`'s clean 0x0a runs as demonstrations; round27.md §14.4), stamped 1.7.0.0.
  `r77b-1k`: after Dungeon 2 94.0% (−1.7 ± 1.0 against `r76-1k`), the leg to Dungeon 5 1000 of 1000, `post-d7` 99.7%
  to Dungeon 6 and 12.9% to its triforce; the full route of 1000 runs, paired with `r76-1k-full`, the D5 triforce
  23.3% against 22.4% (+0.9 ± 1.9) and the D7 triforce 6.1% against 6.7% (−0.6 ± 1.1): within noise, so the gate
  is met. The D6 triforce 1.1% from the start. The run's training-only yaml and script changes stay on the ow-lynel
  lane's branch for the later integration.

## 2026-11-19 — 1.7.0.0: seven dungeons (round 27)

MINOR +1: the route completes Dungeon 6, from its entrance in 30.0% of 1000 runs with the models alone (`r77-1k-d6`),
the working rate the owner set for a first team (about 30%, decisions 2026-11-16). COMPAT 0, REV 0: nothing a
loaded model reads changed since 1.5.1.0, so the 1.6.0 runs are stamped 1.7.0.0 (`triforce stamp`), not converted.
The Cargo workspace is 1.7.0.

## 2026-11-19 — Dungeons 8 and 9 are `d2first`; one landing for the last three stretches; 1.9.0.0 (rounds 28-29)

Rounds 28 and 29 carried their stretches as the scouting routes `d8` (`{extends: d6}`, steps 281-296) and `d9`
(`{extends: d8}`, steps 297-357) while their states, families and teams were built, each lane on the one before it
(round 28 on round 27's branch, round 29 on round 28's). With each stretch taken by a team at a working rate, the
lanes are merged (`r29-land`: `r27-land`, round 28's `r26-steps27-walks28-team4` and round 29's line) and both
routes are folded into the trained route, as rounds 26 and 27 folded `d7` and `d6`.

- **`d2first` has 358 steps and ends with the game**: Zelda's room 9:0x32, `exit: end` (the first frame of game
  mode `$13`). Steps 0-280 are unchanged (the game start to the D6 triforce), 281-296 the leg to Dungeon 8 and
  Dungeon 8, 297-357 the leg to Dungeon 9, Dungeon 9, Ganon and Zelda's room. The routes `d8` and `d9` are gone
  (`_native.routes()` is `d2first` and `clips-gauntlet`); the 222 manifest entries of their states name `d2first`.
- **The draft `first-quest` is removed**: every step it held is now in the route (`draft_routes.yaml` keeps its
  header and says so).
- **Comparing with the lanes:** round 28's segments end on the D8 triforce at `--stop-at step:297`, round 27's full
  route at `--stop-at step:281` (`full→post-d6`). The new segments are `post-d6` (`0_22c_0`), `d8` (`8_7es_0`),
  `post-d8` (`0_6dc_0`) and `d9` (`9_76s_0`), eighteen with the earlier ones; `d6` now arrives at 0:0x22 after 6:0x0c
  and `d8` at 0:0x6d after 8:0x2c.
- **`heart_value.json`** names `d2first`; refit on it from the same 30 chain files, it is byte-identical.
- **One landing for the last three stretches** (the lead): Dungeon 6 was held for ow-lynel (2026-11-19 above), and
  the Dungeon 9 team differs from the Dungeon 6 and Dungeon 8 lanes' promoted runs in ten families, judged in none
  of those lanes but wizzrobe. So the three stretches land together, with one team for the whole route chosen
  family by family and its chains measured on the merged line, rather than three landings that would each decide
  the same families again.
- **1.9.0.0:** MINOR +2, the route completes Dungeons 8 and 9 and the game: the D8 triforce from Dungeon 8's
  entrance in 27.2% of 1000 runs (`r78-dark-1k-d8`; the landed team 24.8%, `r29land-1k-d8`, −2.4 ± 1.9 paired), the
  end of the game from Dungeon 9's entrance in 31.0% of 1000 (`r79c-1k-d9`; `r29land-1k-d9` the same runs), the
  working rate for a first team (about 30%, 2026-11-16). COMPAT 0, REV 0: nothing a loaded model reads changed
  since 1.5.1.0, so the earlier runs are stamped 1.9.0.0 (`triforce stamp`), not converted. The Cargo workspace is
  1.9.0. **There is no 1.8.0.0**: Dungeons 8 and 9 land together (one landing, above), so MINOR goes from 7 to 9.

## 2026-11-19 — One team for the whole route (1.9.0.0)

The lanes trained some families lane after lane, each lane judging them only on its own stretch. The landed team
is one run per family for all 358 steps, chosen this way:

- **The census** (`docs/experiments/route-team.md`): the newest run of every family's lineage, played as one team
  on one code line over every segment of the route, 1000 runs a segment, paired by seed with the chain that segment
  was accepted with (worse or better beyond noise = more than two standard errors of the paired difference). Every
  family that lost a segment got one swap test (the segment again with only its run swapped back) and a
  single-room evaluation of the swapped-in run on the later stretches' states. A family whose newest run lost an
  earlier segment and whose older run could not play the later stretches was owed a joint continuation.
- **Three joint continuations**, one per family the census (or round 26) found torn between stretches: ow-lynel
  `r27l-lynel-s81` (round27.md §15: `r79t5-lynel` lost 0:0x0a's second visit after Dungeon 2, −11.8 points),
  goriya `r77-goriya5-s80` (round26.md §17: `r76-goriya4-s78`, trained for Dungeon 7, lost Dungeon 2's Goriya
  rooms), ow-zora `r29z-zora-s91` (round29.md §19: `r79t5-zora` lost the arrow shop after Dungeon 5, −14.7 points;
  `r76-zora-arrows` cannot play 0:0x27 and 0x47 from E on the leg to Dungeon 9).
- **The recipe they share:** a continuation trained for new rooms dilutes the old ones (goriya: Dungeon 2's rooms
  fell from 40% to 11% of the resets; ow-zora: an unfinishable cave curriculum took half of them), and the old
  rooms drift where single-room evaluation does not look (the chain enters them with fewer hearts than the seed
  states). Handoff states harvested from the chain's own runs at the chain's hearts (`eval-chain --harvest`, or cut
  from chain replays), drawn at `harvested_fraction` 0.2-0.33, restore them. Each continuation is chosen on the
  segments of every stretch the family plays, not only its own.
- **The bar:** every one of the 18 segments within noise of its reference or better, 1000 runs each
  (`r29land-1k`, round29.md §20). Met: none is worse beyond noise; Dungeon 2 +10.1, Dungeon 3 +4.5, `d7` +6.6 and
  the full route's milestones to Dungeon 5 +7 to +10 points better. From the start the models alone end the game
  in 0 of 1000 runs, the planner in 89 of 300.

## 2026-11-19 — Two routes, version 2.0, old worktrees (the owner)

After watching the first complete game (`corpus/replays/v1-golden-ending.tfreplay`):

- **`d2first` gets eight changes and is then complete.** Dungeon 1: leave and re-enter at the entrance so the locked
  N door is open; skip the key rooms 0x72 and 0x74; bomb 0x53's N wall into 0x43, skipping 0x52 and 0x42 ("You may
  check the keys if you want, and they might not add up, but my d1 route is correct"). Dungeon 6: 0x78 is a
  ringleader room: opportunistic kills for a bomb pack, not a fight; take 0x29's key ("we need that key since we
  are skipping an extra in d1"); no bombs on Vires in 0x2d once Link has the magic sword. Dungeon 8: do not take
  0x4c's key. Dungeon 9: from 0x66 N into 0x56 and bomb its W wall into 0x55, skipping 0x65.
- **`d3first` is built and both routes are kept.** The wood sword until the magic sword; Dungeons 3, 4, 1, 5, 2, 7,
  the magic sword, 6, 8, 9; the start by 0x76, 0x75 and the forced screen scroll into Level 3; heart rock and its
  30 secret; the blue candle E of Level 5; recorder warps to Levels 3, 4, 2 and 1; the dead woods' 100 secret; the
  world wrap to the ladder heart; the raft heart; the Armos 30 secret E of Level 2; meat and arrows by Level 4; the
  burned-tree heart S of Level 1 before Level 9; the red ring kept. Dungeon 3: 0x7b, 0x4b (key), 0x4a (cleared for
  its bombs), 0x49, 0x59, 0x69, 0x59, then 0x5a and 0x5b only on the way back, 0x5c, 0x4c, 0x4d, 0x3d. The models
  are shared where they can be; a family may get a run of its own for this route. When a golden path on `d3first`
  reaches the ending it becomes the main route and `d2first` the secondary.
- **Version:** MINOR no longer counts dungeons: a MINOR bump is a big change, MAJOR stays the owner's. `d3first`'s work is
  2.0.0.0 from the start of its implementation and lands as 2.0.0.0.
- **Old worktrees** are deleted once their work is on `main`.
- The owner is away after this; the lead's defaults while he is: where his words and the game disagree, the closest way
  that works is walked and logged in a "For the owner" section; trainings in the shared queue in the order
  optimisation round, the `d2first` changes, `d3first`; finished pieces land and are pushed without asking.

## 2026-11-19 — A second route beside `d2first`: state namespaces, per-route promotion (phase X plumbing)

- **States per route by a name prefix, not a folder:** a route with routes.yaml `states: NS` has its start states
  as `NS_<name>` in the same states dir and manifest. A folder would have kept the file names alike and made every
  label (trajectories, `by_state`, curriculum tracks, GUI names) collide between the routes; the prefix keeps them
  apart with no change for `d2first`, whose bare names, files and manifest stay exactly as they were.
- **A family draws every route's states by default** (`state_routes:` narrows it): the sword and hearts are inputs,
  so one model may serve both routes ("the models should overlap in most cases"). A family that prices hearts or
  draws chain hearts needs its tables per namespace (`heart_value.<NS>.json`, `chain_hp.<NS>.json`) once it has
  states there; it is refused, not silently mispriced, until one exists or `state_routes:` leaves the route out.
- **`promoted.<route>` overrides `promoted` on that route**, optional; everything that plays resolves it by the
  route it plays.
- **Two constants:** `registry.MAIN_ROUTE` (the route tools play when none is named; flipped to `d3first` when its
  golden path reaches the ending) and the engine's `DEFAULT_ROUTE` (the route of bare names; `d2first` for good).
- **Segment and room-stats tables keyed by route** (`eval_batch.ROUTE_SEGMENTS`, `room_stats.ROUTE_SCOPES`);
  `d2first`'s unchanged.
- No model input changed: no COMPAT bump; 2.0.0.0 is the owner's MAJOR for `d3first`.

## 2026-11-19 — `d3first` as route data: shared blocks, its own legs (phase X)

The lead's decisions while the owner is away (`docs/routes/d3first.md`):

- **Dungeon insides are written once:** routes.yaml `blocks:` with `{include: NAME}` in both routes; every dungeon
  but Dungeon 3's way in, and the legs both routes take (to Level 4 after Dungeon 3, everything from the whirlwind's
  landing on 0x45 to the end). `d2first` is pinned field for field by a golden list; phase IX's changes go into the
  blocks and reach both routes. What differs between the routes inside a block (sword, hearts, items, the bag) is
  their states', not route data.
- **Where the walks corrected the lead's guesses, the walked way is the route:** Level 4 to Level 1 by 0x55, 0x56,
  0x46, 0x47, 0x48, 0x38; 0x2d to the candle shop by 0x2c, 0x1c, 0x0c; Level 3's landing to the world wrap by 0x73,
  0x63, 0x62, 0x52, 0x51's wrap exit, 0x50, 0x60's wrap exit.
- **Screen scrolls are the families' CLIP**, not route data; the wrap exits of 0x75, 0x0c, 0x51, 0x60, 0x3e are
  d3first's only ways (no plain way, no stretch).
- **Dungeon 1 is the shared block** although this route needs neither 0x23's nor 0x53's key (noted for the owner).
- **Bombs for the Olive Garden with the wood sword: no new cheat.** A reserve of 8 from Level 4's exit to Dungeon 5
  keeps what Link finds; walls are cheated as before. A reserve of 1 through Dungeon 2 keeps Dodongo's bomb from the
  goriya and moldorm families.
- **Rupees:** no reserve of its own (its own steps hold no arrows); the shared reserves from the arrows on are where
  the ledger says it runs dry; Ganon's and 8:0x4c's arrows have no cheat (noted for the owner).
- **Rooms both routes cross keep d2first's play:** what d3first knows of a room that d2first never played (the caves
  it enters, 0x2d's rock wall, the tags of the rooms only it crosses) is its own game.yaml entry (`routes:
  [d3first]`) in its own map; d2first plays the shared rooms, its observations and masks bit for bit those of
  before (one shared map had changed four schema 5 traces: off-route paths through the new tags, 0x2d's bomb).
- **New vocabulary:** `blocks:`/`include:`, `waypoint: blue-candle` (a purchase). The recorder's facings out of
  Levels 5 and 2 need none (the engine computes them; ow-octorok gets `items: {recorder: true}`). No model input
  changed: no COMPAT bump.

## 2026-11-20 — `d3first`'s bag and the arrow rooms' rupees are cheated (round 32)

The owner's list for `d3first` says Link needs "at or around 30 rupees leaving Level 1 and 5-8 bombs" and then: "The 'you
need x bombs and rupees' can be ignored since we have the ability to cheat them to the character in game". The
lead's decisions (supersede 2026-11-19's "Bombs for the Olive Garden with the wood sword: no new cheat" and "Ganon's
and 8:0x4c's arrows have no cheat"):

- **A route grant** (routes.yaml `grant: {bombs: N}`, `zelda::cheats`): the first time a run reaches the step the
  bag is topped up to N; the units added stay granted until used, in whichever room, cheated and counted there;
  what is still granted when a run ends counts nothing. `d3first` only: Dungeon 5's entrance (step 97) grants 8
  bombs; the entrance step moved out of the shared `dungeon-5` block into each route (`d2first`'s steps unchanged).
- **The two kinds are two tallies of the ledger**: a room's grant (`granted`: taken back on leaving, the only one
  that keeps BOMB to the wall) and the route's (`route`: never taken back, bound to no wall, the Olive Garden's
  weapon, kept there by the reserve of 8 from Level 4's exit; 0 in the Garden). A use takes the room's first, then
  the route's, then Link's own. While a route grant is outstanding a room's need is met by the room's own grant
  alone, so 5:0x66's and 5:0x65's walls grant and take their own bomb and the bag reaches the Garden whole.
- **8:0x4c needs the reserve and a shot** (`requires_rupees: 9`) while a Pols Voice lives, on both routes, as
  Gohma's room; Ganon's room has needed its rupee while he lives since round 29 (ARROW only in his brown phase).
  `d2first` arrives with 22-38 rupees: never topped up.
- **A state's context carries both kinds** (replay STATES, chain checkpoints `route_granted`): `REPLAY_VERSION` 1
  (version 0 still reads), so a golden path's next segment continues the bag. No model input changed: no COMPAT bump.

## 2026-11-20 — A route's own runs play up to its cutoff (round 32)

A run trained for `d3first`'s wood-sword rooms (darknut `r32d3-dark-s32`, boss-manhandla `r32d3-manh`, promoted for
`d3first`) lost the magic-sword rooms of the same families later on the route: Dungeon 8 5.3% against 26.2% with
the route's default darknut and manhandla.  The lead's design, built as given:

- **The route says where its own runs stop** (routes.yaml `own_models_until: {waypoint: NAME}`): before that step a
  family plays its `promoted.<route>` run if it has one, from it on its default `promoted` run.  `d3first`'s marker
  is the magic sword's step (`waypoint: sword`, 0:0x21's cave), by its waypoint rather than a step number, which
  moves whenever the route changes; the waypoint must mark exactly one step of the route, on no stretch.  A route
  without the key plays its route runs everywhere (phase X's rule, unchanged).
- **One place resolves which run plays a step**: the engine's policy key per step (`GameMap::step_policy`:
  `family@route` before the cutoff, `family` after) and the registry's run of a key (`registry.policy_run`).
  Every tool that plays loads its policies through `runner.Policies` and its chain picks the key by the step, so
  `eval-chain`, `eval-batch`, `select-checkpoint`, `play-zelda.py`, the golden path and `zelda-headless.py` agree.
- **Overrides name the part:** `--checkpoint FAMILY=PATH` plays both parts (it is the family's model for the
  chain), `FAMILY@ROUTE=PATH` the route's part only; a selection whose start is before the cutoff is a selection of
  the route's run (its candidates replace `FAMILY@ROUTE`, its reference is the route's promoted run).
- **Records name what played:** a room record carries `policy` only where a route's run played it, so `d2first`'s
  chain files are as before; provenance and replay headers list both runs of a family.
- **A change of part is no handoff:** harvesting (`--harvest`) still saves states only where the family changes.
- **Training is not touched:** a round trains one run; which states it draws is the family yaml's `state_routes`.

## 2026-11-20 — Rounds 30 and 31 land as one (1.9.0.1)

The optimisation round (round 30: five lanes, one family at a time, each run confirmed on fresh seeds in its own
worktree) and the owner's eight changes to `d2first` (round 31, phase IX) land together: one team on the changed
route, measured once (`r31land-1k`, round30.md "The landing"), rather than measuring the team on the old route and
then again on the new one.

- **The team.** Qualified in round 30: wizzrobe `r30w-wj-s89`, patra `r30w-patra`, boss-manhandla `r30-manh-s90`,
  gibdo `r30-gibdo-s91`, goriya `r30-goriya6-s31`; ow-octorok `r31-oct-s97` (round 31, the trip). darknut
  `r30-dark69-s94` by the lead's decision on the round's rule (the target better beyond noise, no other segment the
  family plays worse beyond noise: `d8` +14.8 ± 2.1, Dungeon 3 +0.4 ± 1.1 over 2000 runs, Dungeon 5 at the route's
  hearts +1.4 ± 2.2); the repair round's own bar (Dungeon 5's gain kept) was stricter; it joined after the chains
  were queued, and the chains it plays were measured with it.
- **The candidates, each in the measured team and kept only if its own gate passed:** ow-lynel `r30e-lynel-s84`
  (gate: the legs it plays not worse beyond noise): **kept** (after Dungeon 2 +1.7 ± 1.1, `post-d8` −0.2 ± 0.1, the
  rest equal); wallmaster `r30-wall-s30` (gate: `d7` on 1000 more seeds, pooled over 2000 better beyond noise):
  **failed** (−0.6 ± 1.1 on the new seeds, +0.7 ± 0.8 pooled), `r76-wall-1` stays. moldorm and boss-gleeok's round 30
  runs changed nothing beyond noise and were not measured.
- **The gates of the whole team:** no segment, leg or full-route milestone worse than main's record beyond noise,
  except `d9` (−17.3 ± 1.8), which is the route's: 1.9.0.0's team on the new route loses 20.1 there, all in 9:0x56
  (a room new to like-like); the landed team is +2.8 ± 1.2 against it. The full route's two cheated keys (6:0x79)
  come from 5:0x66's key left and 7:0x1b's second key spent, both as often with main's gibdo and goriya; no family
  to swap back for either.
- **1.9.0.1:** REV +1 (promoted models replaced; a route and reward-vocabulary change the models play; no input
  change). The models are stamped 1.9.0.0 and load as they are.

## 2026-11-20 — 2.0.0.0: `d3first` is the main route (rounds 32 and 33 land)

The owner's condition (Nov 19): `d3first` "becomes the main route when it works, 'works as defined as "a golden path
eventually succeeds"'". With the route's team three golden paths from console power on, the models alone, ended
the game (176, 135 and 91 runs; round32.md §11). The lead's decisions for the landing, the owner being away:

- **One landing, 2.0.0.0** (the owner's MAJOR for `d3first`; no input changed, so no COMPAT bump and every 1.9 run is
  stamped 2.0.0.0): both routes, the route's team, the flip, round 33's qualified `d2first` runs.
- **The flip:** `registry.MAIN_ROUTE = 'd3first'`: `play-zelda.py`, `zelda-headless.py` and the golden path,
  `eval-chain`, `eval-batch --chains` and the chains script play `d3first` when no route is named; `d2first` by
  `--route d2first`. The engine's `DEFAULT_ROUTE` (the route of bare start-state names) stays `d2first`, so every
  state name, harvested file and chain record of `d2first` keeps its meaning.
- **The route's team is what the race ended the game with:** fifteen `promoted.d3first` runs (steps 0-205) beside
  every family's default. Three were landed before their trainers' other-segment checks ended (goriya
  `r32d1-goriya`, stalfos-keese-gel `r32d1-skg`, ow-octorok `r32turn-oct-s34`); those checks and the chains of record
  have measured them since (the Dungeon 1 trainer's final batch; ow-octorok confirmed on seeds 0-999: `post-d2`
  99.9%, 0:0x37's trip in 1000 of 1000 runs). ow-leever stays `r32d1-leever`: `r32turn-leever` was +0.5 ± 0.5 on
  `post-d5`, not better beyond noise. There is no rate bar for `d3first`'s segments: they are reported (round32.md
  §12). Not checked: only that `d3first_4_71s_*` hold fewer bombs than runs bring (4.3), so the `d4` segment cheats
  1.27 wall bombs a run.
- **`d2first` must not be worse:** the segments whose default runs changed (round 33's wizzrobe `r33w-s93`, vire
  `r33-vire-s95` and like-like `r33-like-s83`: Dungeon 6, Dungeon 4 for vire and like-like, Dungeon 9, `post-d7`)
  paired with 1.9.0.1's chains of record, the full route's milestones (1000 runs) not worse beyond noise, and two
  unchanged segments run for run against them (300 runs each) to show that the landing's code plays `d2first` as
  1.9.0.1 did. All passed (round33.md "The landing": `d6` +8.2 ± 2.0, `d4` +2.2 ± 1.2, `d9` +40.6 ± 2.0, `post-d7`
  and the two unchanged segments run for run; the full route ends the game in 4 of 1000): no run swapped back.
- **Like-like for 9:0x56** (round 33's second lane): its line came in minutes after the landing was assembled and
  before any chain of record had started with the team; taken (`r33-like-s83`, `d9` +35.8 ± 1.9 on fresh seeds,
  `d4` and `d6` not worse) and the one `d2first` chain already measured without it played again.
- **The corpus** gains `d3first`'s golden path from power on to the ending (`corpus/replays/v2-golden-ending.tfreplay`,
  `REPLAY_VERSION` 1, 149,758 bytes).

## 2026-11-21 — `d3first`'s Dungeon 4 entrance states hold what runs bring (round 34)

2.0.0.0 left one thing unmeasured: `d3first_4_71s_*` held fewer bombs than chains bring to Level 4, so the `d4`
segment cheated 1.27 wall bombs a run. Round 34 rebuilt the three from chain arrivals (1000 runs from Dungeon 3's
entrance to step 31 on seeds 10000-10999, 134 arrive; bombs 0-8, mean 4.2; two keys in all): state 0 the median
arrival (5 bombs), 1 the low tenth (1), 2 the high tenth (7), full hearts as runs arrive
(`scripts/experiments/r32c_models.py --goal-step 31 --bombs-quantiles 0.5,0.1,0.9`; `python -m
triforce.entry_states install`; the audit finds no problem). The cheated wall bombs fall to 0.22 a run on today's
team; `d4` on the new states 7.2% (the record's 6.2% was on the old ones). `d2first`'s `4_71s_*` are untouched (100
of 100 runs identical).

## 2026-11-21 — A training config may end a stall as a failure (round 34)

Gleeok's model stalled: runs that neither hit nor were hit until the room's budget, which a truncation
(`no-damage`, `max-steps`, `no-room-progress`) bootstraps as survival. A family yaml's `endings:` may now name a
truncation as a failure (`hard-failure` and the like): the episode terminates as that failure, terminal penalty, no
bootstrap (`crates/env/src/config.rs`, `rewards.rs`, `specialist_env.rs`; `crates/env/tests/critic.rs`). Training only:
no specialist yaml on `main` names one, so play and every chain are unchanged. The window matters: at 300 steps the
failure is 0.99^300 = 0.05 of its weight away and the stall stayed (15-36% of episodes); at 120 (0.3) it went, and
that run (`r34d4-gleeok-b1-it2697`, then its continuation `r34d4-gleeok4-s1-it2877`) is Gleeok's route run.

## 2026-11-21 — `d3first` keeps the bag for Dungeon 7's 0x1b (round 34, the lead)

The owner's rule for 7:0x1b (Nov 17: fought only for its bombs, at 4 or fewer, `treasure: {if_bombs_below: 5}`)
met a route that threw the bag down to the reserve of 3 before it: `d3first`'s runs entered 0x1b with 1 bomb, so its
six Blue Goriyas were a wood-sword fight (460 of 874 died; the 31 that kept 5 crossed, 5 died). The lead, the owner
being away, approved the arm measured before any training (Nov 21): on `d3first` only, a reserve of **8 from Level
7's entrance** (the three walls before 0x1b take theirs) and 0x1b fought **only below 2 bombs** (the 2 that 0x0c's
and 0x29's walls need), so a run with 2 or more crosses to the key door. routes.yaml writes Dungeon 7's entrance and
0x1b in each route around the blocks `dungeon-7` and `dungeon-7-east`; `d2first` keeps 3 and `if_bombs_below: 5` (its
354 steps identical). On today's team `d7` 9.4% → 18.4% (+9.0 ± 1.5, seeds 0-999); it also closes goriya's key leak
(the fight's 2-key visits). A route data change on `d3first`: the corpus replays replay inputs and still verify.

## 2026-11-21 — 2.0.0.1: round 34 lands (the lead, the owner being away)

- **A `REV`**: route data (Dungeon 7's bag on `d3first`), three entrance states, a training-only ending and eight
  route runs; no input changed, so runs stamped 2.0.0.0 load as they are and none is restamped.
- **The gate:** the three worktrees' teams measured together on 2.0.0.0's seeds (0-999), each segment paired with
  its chain of record: none worse beyond noise, `d3`, `d4` and `d7` better beyond it; unchanged segments (`post-d1`,
  `d8`, `d2first`'s `d7` and `d4`) identical run for run. The first assembly failed it: darknut's last-pass run
  `r34d3-dlp-s353` lost `d5` (-4.8 ± 1.8, the Olive Garden). The rule was to take the family back to `main`'s run;
  the joint check's darknut `r34d3-dark-s341` was measured beside main's `r32d3-dark2-s44` and taken instead (`d3`
  +5.4 ± 1.6 and `d5` +3.4 ± 1.9 against the record; main's with the new zol and stalfos-keese-gel +2.9 and -0.9).
- **Late runs wait:** a run that qualifies after the chains of record have played its segments goes into the next
  release, so no chain is played twice: darknut `r34d5-dg-s362` and boss-digdogger `r34d7b-dig-s1`.
- The numbers: round34.md "The chains of record" and "The landing".

## 2026-11-21 — 2.0.0.2: the two late runs land (the lead, the owner being away)

- **A `REV`**: two route runs (`promoted.d3first`), darknut `r34d5-dg-s362` (it012716, the Olive Garden) and
  boss-digdogger `r34d7b-dig-s1` (Digdogger at the route's hearts), the two that qualified after 2.0.0.1's chains
  had played. No code, route data or state changed (`VERSION` and `pyproject.toml` only), so no identity check;
  both runs carry 2.0.0.0 and load as they are.
- **The gate:** the two runs together beside the 2.0.0.1 team on the record's seeds (0-999), each segment they play
  paired with `r34land-1k`: `d3` and `d5` not worse beyond noise and one better, `d7` not worse. Passed: `d3` +5.2 ±
  1.8, `d5` +5.6 ± 2.0, `d7` +3.6 ± 2.0.
- The numbers: round34.md "2.0.0.2".

## 2026-11-21 — 2.0.0.3: no bag of bombs; the guard waits; a checkpoint and a stop (the owner)

- **The owner:** "Don't blindly add 8 bombs. The goal is a win without a cheated bomb. Not to just blindly add them."
  Round 32's route grant at `d3first`'s Dungeon 5 entrance (`grant: {bombs: 8}`, the lead's reading of "can be
  ignored since we have the ability to cheat them") is removed; no route grants anything. A `REV` (route data
  changes play). The mechanism stays unused, because recorded replays carry its fields; whether it goes is open.
  The wall-bomb rule (a required wall, no bomb in hand: one bomb, counted) stands, and is what a cheat-free win now
  has to get rid of: six walls are cheated in every golden path (round35.md "The checkpoint").
- **The owner on the learned guard:** "I like that idea of a neural network that predicts if link will get hit. I want to
  make sure that look-ahead is only done in training (which is fine) but not in inference time (meaning when we
  PLAY the game). If that's the case, it could be used for the whole game." Then: "I think the guard is a good
  idea, but I want to dig into a bigger picture thought about model construction." The experiment was stopped
  before its first chain; the condition is built and tested on branch `r35-guard`; nothing of it is on `main`
  (backlog "The learned guard").
- **The corpus's `d3first` golden path is one without the bag** (`v2-golden-ending.tfreplay` replaced: the earlier
  file still verified, but it showed a run the route no longer allows; no `REPLAY_VERSION` change). A single run
  from the start to the ending joins it (`v2-single-ending.tfreplay`).
- **A stop:** every training, selection and experiment was ended, every worktree removed (their data under
  `target/worktrees/`), and the work waits for the owner's direction.

## 2026-11-21 — The program: the corrected d3 route, played by one network (the owner)

- **The route was wrong** (the owner: "it's what I told you to do, but I realized it is wrong"). The d3 route is: "d3,
  d4, d1, [heart in 2c], [bomb rupee secret in 2d], d2, [100 rupee secret in 0xf], d5, [warp to d4], go south to
  0x55, in 0x55 ladder wrong warp to the location with the meat under armos, buy meat, south to buy arrows, d7,
  [world wrap at 0x60], [heart at 0x5f], [heart at 0x2f], [wrong warp on 0x3f, clip into water west of dock,
  whistle north ONCE, you land in the graveyard], magic sword, d6, d8, d9." It replaces `d3first` ("This is the d3
  route"). The red candle instead of the blue; Dungeon 7 with the wood sword; 0x47's heart and the red ring kept
  ("not things done in speedruns, but might as well do it to get more completions for now").
- **The wrong warps:** "These glitches work, I use them. The only question is if I described them accurately
  enough"; the counts and facings are to be found "from tests and emu, not my faulty memory"; at 0x3f Link clips
  "right beside the dock"; the ROM is the one we have. How they are offered to a model: "Do whatever you do with
  the current warp whistle code [...] This is just warp whistling again, with a block clip in front of it"; the
  engine performing the whole sequence once Link clips at the right spot is acceptable for now.
- **Bombs and rupees:** "No, never buy bombs. We are drops only." The shortfall: "Leave it to drops, that's what
  speedrunning does. Cheated bombs are fine (for now) to make up the shortfall... but only as a way to progress
  going to rooms." 0x3d's rupees and the way to Level 2: the lead's choice.
- **Fewer networks:** "my goal for you was going to be reducing the number of neural networks as low as
  possible... maybe even down to 1! (even if that model is super complicated)." A shared trunk with heads chosen
  by a deterministic mechanism counts as one model; a learned selector is "overkill". "You should consider this a
  reset of expectations [...] The end goal is to beat the d3 route with a single model (or handful of models,
  likely a handful to start)." The room identity input: "Keep it, but experiment with that too. Generalization is
  not the goal." On the guard: "that should be a piece of the network right? Which leads its logits to an input
  into deciding what action to take? That's an idea not a directive."
- **An experiment, not one attempt:** "Treat this as an experimentation and not a one-shot attempt at this. You may
  change the observation drastically, you may try multiple neural network architectures, you could try many
  different techniques (lstm, rnn, graph networks, etc), or not try those things if you don't think they would
  help. You have full access to the game's ram, you could normalize some of the data with embeddings or small
  calculations so the model doesn't have to. [...] This is going to be multiple rounds of experiments, this is NOT
  a single round."
- **The scale:** "the world record holder's attempts at the game is 252 completions against 13135 attempts [...]
  when we talk about the golden path, or hopefully someday just beating gannon from start to finish on d3 without
  golden path segmenting... that's the kind of scale you are looking at."
- **The route and the models go together** ("you might as well do both of these together. In any order you
  pick"). The backlog was set aside as `backlog.old.md` and a new one started on the owner's word; the lead plans the
  rounds and asks for steering at check-ins.

## 2026-11-22 — 2.0.0.5: the corrected `d3first` is the route (the lead, the owner being away)

- **A `REV`**: route data, 127 steps' entry states and the engine's dock warp change play; no network was
  retrained (today's 51). `d3first` is replaced under its name by the owner's order (292 steps; round36.md "The
  corrected route"); `d2first` is untouched (its 354 steps field by field and a 100-run chain run for run).
- **The recorder's plays are one chain, found by search** (`scripts/experiments/r36_recorder_search.py`): every play
  steps the whirlwind's index (`$523`, asm:Whirlwind_StepLevelIndex), so Level 5's exit sets what 0x55 starts
  from, 0x55 sets 0x3f's, 0x3f sets Level 6's exit. Chosen by the fewest turns between plays, then the fewest plays,
  then the widest window: out of Level 5 two facing S; 0x55 N, a one-frame turn W, play; 0x3f N twice; out of
  Level 6 a turn up, then two; out of Level 8 one S. **The owner's remembered counts cannot be right for any index
  history of this order:** a whirlwind into 0x45 always leaves the index on Level 4, from which "twice north" at
  0x55 lands at 0x26 and "once" at 0x3f on Level 5's screen; they would be right only from indexes no way into
  0x45 gives (the owner had asked for the emulator's answer over his memory).
- **The warps are a macro the engine plays** (the owner: "warp whistling again, with a block clip in front of it"; the
  engine performing the sequence accepted for now): on a dock-warp step the mask leaves MOVE S on the dock, CLIP N
  where the block clip is legal, RECORDER on the water spot, and RECORDER plays the whole sequence and waits for
  the pickup; the network only walks from the dock to the clip's column. Offering the plays one by one would need
  ow-zora trained on the recorder and a turn inside a 50-frame window. A whirlwind out of a dock room into any
  other room ends the run `stuck` (`dock-warp-missed`; never seen, so no re-planning was built).
- **The dock strikes and waits:** with the monsters live, 0x55 lost 633 runs of 1000 (an Octorok's touch on the
  step off knocks Link onto the dock's trigger and the raft takes him back). The mask now gives SWORD S on the dock
  while a monster stands below it and WAIT on the water spot while a shot is in the air: the leg 31.7% → 78.9%,
  no network changed (round36.md "The dock warps with the monsters live").
- **The corpus's `d3first` golden path is the corrected route's** (`v2-golden-ending.tfreplay` replaced by the
  shortest of the three golden races, 152,051 frames; no `REPLAY_VERSION` change); `v2-single-ending.tfreplay`
  stays, a single run on 2.0.0.3's order.
- **The lab's yardstick moves with the route:** `triforce/lab/bench.json` and `reference.json` were made again on
  the corrected route's entries (the first order's after Dungeon 1 left out, the new legs and Dungeons 2, 5, 7 at
  their new hearts harvested from its chains): 6,120 episodes, success 92.9%, hearts lost 0.249, hits 0.677 a visit.
  Experiments compare with the reference of the manifest they were played on (`docs/lab.md` "The yardstick").

## 2026-11-22 — The target is one unbroken run in 10,000; combat that looks skilled; the corpus's names (the owner)

- **A golden path with one network does not count as the goal** (it was reached on Nov 22: one network of 4.01
  million parameters, copied from the 51, in every slot; three of three from power on in 966 runs). The owner: "No, it
  doesn't count. I want to hit 1 run in 10,000 tries completes the game without restarting, this is a fine target."
  That is the only stopping point; the lead does not stop without the owner naming one.
- **Combat:** "I do want to prioritize getting the golden replay so I can see, but also your goal should be
  stronger combat. it's ok if combat is weaker compared to the old model, but the gameplay should be 'fun' to watch,
  and look like skilled combat, not just completing a run because it accidentally got lucky."
- **Contact features** (arithmetic on the current state, no emulator step): "This is fine, hopefully you do this
  with projectiles too."
- **`d2first`:** "Once d3 is completely, completely done, I MAY want a single (separate) model that does d2 first.
  The d3 first winning model shouldn't be trained on d2 routes."
- **The corpus's replays are named for what they are** ("Rename the golden replays to be more meaningful than v3.
  this one is golden-d3-first-single-network, or some such"): `golden-d3first-single-network`,
  `golden-d3first-51-networks` (was `v2-golden-ending`), `golden-d2first-34-networks` (`v1-golden-ending`),
  `golden-d2first-to-dungeon3-triforce` (`v0-golden`), `single-run-d3first-old-order-51-networks`
  (`v2-single-ending`), `planner-d2first` (`v0-plan-ending`); the two format fixtures keep `v0-power-on` and
  `v0-state`. Older documents name the old files.

## 2026-11-22 — Bombs: where they are a weapon (the owner, from watching the one-network golden replay)

- **Only in dungeon rooms the route must clear:** "The agent wastes bombs in rooms I wish it didn't. For example d3
  0x69. In dungeons, link should only use bombs in rooms it somehow needs to clear. For example, it's fine to use
  bombs in 0x59 because we have to clear the room to open the south door, in 0x69 it needs to slide past the
  darknuts to get the raft, then out of the room (I use sword-hit an enemy to make them pass-through in this room,
  not kills with bombs)."
- **Rooms the owner names: no bomb but the wall's:** "some rooms I want to explicitly say 'don't use bombs in this room
  just because the owner says so' (well there's good reasons). 0x5b is a great example, the point of fighting the
  darknuts in that room is to get the bomb drop, wasting the bombs to kill them is not the right play. BUT link
  still needs to bomb the wall to get through there. So no bombs except the 1 to blow up the wall. [...] I may have
  other rooms I see that I want to throw into this category."
- **The floor for fighting a room for its bombs is 7 or fewer in hand, everywhere:** "I want to raise the 'get
  bombs from this room' floor, so in 0x5b he should fight the darknuts if he has 7 or less bombs, up from whatever
  it was. This is a blanket rule not for this room."
- **The 10th kill's bomb, always:** "we must ALWAYS allow bombs and deeply encourage them if we are on the 10th
  kill force drop, no matter the room or enemies, that remains true."
- The lead applies them to `d3first` (`d2first` stays as it is, by the owner's word of the same day); built on branch
  `r37-rules` with their cost to today's networks measured before they land.

## 2026-11-22 — 2.0.0.6: the owner's three bomb rules on `d3first` (the lead builds them, the owner being away)

- **What:** routes.yaml's top-level `bomb_rules:` (by route; `d3first` only) with three keys, each the owner's words
  (AGENTS.md "The owner's three bomb rules", docs/routes/d3first.md "Bombs"): `fights_only: true` (bombs as a weapon
  in a dungeon only while the objective fights the room: 3:0x59 yes, 3:0x69 no), `wall_only: [3:0x5b]` (no weapon
  bomb there at all, the wall's one bomb only), `treasure_below: 8` (every room the route takes the bombs of is a
  fight when Link comes in with 7 or fewer). Over all three, the owner: "we must ALWAYS allow bombs and deeply encourage
  them if we are on the 10th kill force drop, no matter the room or enemies, that remains true": the 10th
  damage-free kill's bomb stays offered in every mode but `never`, in every room.
- **How (the lead's choices):** the rules cap a `free` family's mode at `required` where they take the weapon away
  (no new mode: `required` is already "the wall the step leaves through and the 10th kill", which is what the owner asked
  for 3:0x5b; a second name for it would be a second convention). Rule 1 reads the objective's own kind every
  step, so a room stops offering BOMB the step its fight ends. Rule 3 is a floor over the steps' own
  `{if_bombs_below: M}` (8:0x3f's 5 is a shared block's, for `d2first`) with a per-room override
  (`treasure_below_rooms`) for the room the owner allows to be skipped (7:0x1b); it is judged on entering the room, so a
  bomb Link spends there (3:0x5b's wall with a full bag) does not turn the crossing into a fight (round 23's trouble
  with a live floor). The keys are route-level so the shared blocks stay `d2first`'s: `d2first` unchanged until its
  own work ("Don't waste time on d2 first until we've completed this work on d3-first, entirely"; one entry under its
  name then).
- **Reward:** what pays for the 10th kill's bomb was already there in every family (`reward-armed-bomb-drop` 0.75 on
  the bomb kill that arms the drop, `reward-gained-bombs` 0.5 on the pickup); not using it costs nothing. No term
  was added.
- **8:0x3f (the owner, the same day, from the golden replay: in with 2, a drop to 6, the room's bombs ignored):** the
  shared step's `{if_bombs_below: 5}` read live made the stairs the objective at 6; under the floor the decision
  made on entering now holds for the visit (taken below the bag's maximum), a treasure lying in the room is wanted
  below the maximum whatever Link came in with, and dropped bombs below the maximum are the targets once the fight
  is over (every family on `d3first`, reachable ones only; none at 8). Rare in the record: 2 of 211 visits of
  8:0x3f left its bombs (300 runs, `r36base-300-d8`), none since; packs left on the floor under 8: 2 of 1651 visits
  of 3:0x5b, none elsewhere.
- **Evidence:** docs/experiments/round37.md "The owner's bomb rules" (today's 51 networks, `r37fix-1k` against
  `r36base-1k`, paired by seed, arrivals): d3 23.2% → 21.7% (−1.5 ± 1.2), d4 18.5% → 21.1% (+2.6 ± 1.7), d2 99.8%
  → 98.4% (−1.4 ± 0.4, 0x5e crossed), d7 13.1% → 12.6% (−0.5 ± 0.4), post-d1, d5, d6, d8, d9 unchanged within
  noise; weapon bombs in crossings 1.94 → 0 a run from the start; cheated wall bombs 0.66 → 0.30 a run (3:0x5b
  0.51 → 0.20). 7:0x1b both ways (d7): the floor 12.6%, the crossing override 12.7% (runs bring 0.21 bombs, so
  nearly every visit fights either way); the floor lands, the override commented beside it.

## 2026-11-22 — 2.0.0.7: 0:0x2d's rupee cave leaves `d3first` (the owner; the lead lands it, the owner being away)

- **What:** the owner, from watching: "Overworld: drop the bomb for rupees in 0xd2, keep the armos rupees in 3d [...] we
  may have to cheat rupees more, but that 1 30 secret + the 100 secret + drops is the intended route"; asked, he
  confirmed "0x2d is indeed what I meant". `d3first` crosses 0:0x2d W → S (its rock wall is no longer bombed, its
  cave's 30 rupees no longer taken); 0x3d's Armos cave stays. 290 steps (every step after 90 two lower); `game.yaml`
  keeps no `d3first`-only 0x2d entries; `ow-zora` loses the cave room. `d2first` unchanged (a 100-run chain the
  same as before).
- **States:** steps 89-153 rebuilt by the explorer, the Dungeon 5, out-of-Level-5 and Dungeon 7 entries cut from the
  new chains' arrivals (855 states, audit clean); the other states after step 153 were not, and hold about 30
  rupees more than runs bring (they matter only in the arrow rooms, which top the purse up).
- **Rupees:** the shortfall at the shops is cheated and counted as the owner allowed. Before, no run was short; now 137 of
  196 runs that carry their own purse from after Dungeon 2 are short at the arrows (80, 0x44), about 3 rupees each
  (2.2 a run); the meat is never short.
- **Evidence:** round38.md "0x2d dropped" (1000 runs a segment, paired by seed): to Level 2 99.1% → 98.3% (−0.8 ±
  0.5; 620 frames shorter), `d2` 98.4% → 99.3% (+0.9 ± 0.5; 3.07 bombs in, 2.02 before), to Level 5 100% both,
  Level 5 to Level 7 78.9% → 83.1% (the new state's; 2.0.0.6's state on the new code 78.9%); from the start 28 of
  1000 take Dungeon 2's triforce (21). The golden race from power on: three of three; the corpus's
  `golden-d3first-51-networks` replaced by the path with the fewest cheated bombs (two), then frames (160,248).


## 2026-11-22 — 2.0.0.8: hit heads play eight `d3first` families (the lead promotes them, the owner being away)

A supervised hit network shifting each family's action logits (round 38) cut the runs lost in Dungeons 4, 3 and 5 by
a third to four fifths on 1000-run paired chains. Promoted for `d3first` only (`promoted.d3first`): boss-gleeok,
like-like, vire, stalfos-keese-gel, darknut (w8), boss-manhandla, zol, gibdo (w4). `d2first` plays as before.
Dungeon 8's bare-key runs wait for a `d3first`-only pointer; goriya's for its chains on today's code. REV bump:
promoted models replaced. Table and the replaced runs: round38.md "2.0.0.8".

## 2026-11-22 — 2.0.0.9: goriya's hit head and Dungeon 8's three, through a `d3first`-only late pointer (the lead, the owner being away)

goriya `r38ppo-aux-s38` promoted for `d3first` (Dungeon 7 15.2% -> 76.9%, Dungeon 1 92.8% -> 97.7%). Dungeon 8's
darknut, boss-gleeok and boss-manhandla hit-head runs play the bare keys, whose `promoted` `d2first` reads: a new
pointer `late.<route>` names a route's own run for the steps after `own_models_until`, so they are promoted for
`d3first` alone and `d2first` stays as it is (the owner's rule). REV bump: promoted models replaced.

## 2026-11-23 — 2.0.0.10: the opening and 8:0x4c retrained from the owner's diagnosis (the lead lands them, the owner being away)

The owner, watching the golden replays: the opening's back-and-forth comes from a network trained on another route's
opening, and 8:0x4c's from training when the key was still taken. Both confirmed (round38.md "The owner's three
causes"): `ow-start`'s `r74-leg2` learned only `d2first`'s opening; `pols-voice`'s `r78t4-pols` learned to take the
key. Promoted for `d3first` only: `ow-start r38t-start-fresh2 --route d3first` (a fresh run: opening aimless frames
661 -> 4 a visit) and `pols-voice r38t-pols --route d3first --late` (8:0x4c 92.2% -> 100%, 5,267 -> 2 aimless frames).
3:0x5b's walk between the wall and the bombs is darknut@d3first trained before the bomb rules; the objective is
right (a test pins the owner's order); retraining it is next. REV bump: promoted models replaced.

## 2026-11-23 — 2.0.0.11: ow-lynel for `d3first`'s leg after Dungeon 7; rupees once a pickup; beam terms (the lead, the owner being away)

The leg after Dungeon 7 was played at 0:0x50 by a `d2first` network that left by the wrong exit in 663 of 763 visits;
`ow-lynel r38rw-lynel --route d3first`, trained on this route's rooms, takes the leg from 24.0% to 99.0% (300 runs
paired). The owner's rupee note: rupees now pay once a pickup, sized by the amount, nothing while the counter runs (the
opening's network still carries the old reward until retrained). The owner's beam note: a range-kill bonus, credit for a
beam that would meet a monster on its projected course, and a cost for a lined-up shot not taken are in, but at
these weights continued wizzrobe and patra runs did not fight differently (beam share unchanged, both lost: not
promoted); the next try raises the weights. REV bump: promoted models replaced, rewards changed.

## 2026-11-23 — Versioning: the third number is the retrain generation; models load by their schemas (the owner)

The owner's rule: the version is `MAJOR.MINOR.GEN.REV`. MAJOR and MINOR are as before. The third number, `COMPAT`
until now, is the retrain generation: +1 (`REV` back to 0) when 90% or more of the promoted models are retrained
from scratch (2.0.0.123 -> 2.0.1.0), nothing else. `REV` +1 for every other change that bumped `REV` or `COMPAT`,
including an observation or action change whose old models `triforce convert-model` widens (no retrain). Whether a
model loads moves off the version onto the checkpoint: its action schema, its network architecture
(`model_config['arch']`) and its observation schema (from `OLDEST_OBS_SCHEMA`, a new constant beside
`OBS_SCHEMA_VERSION`, 6 today, to 7, an older one's layout a subset of today's) decide (`registry.schema_problem`,
in `load_checkpoint`, which every load goes through). The agents built it: `require_compatible` (the version's
first three numbers), `triforce stamp` and `--allow-incompatible-models` / `TRIFORCE_ALLOW_INCOMPATIBLE_MODELS`
are gone, `convert-model` no longer reads its source's `version`; the run dir's `version` stays as provenance.
`OLDEST_OBS_SCHEMA` keeps the old `COMPAT` bump's other half: a change to what an existing column means raises it,
so older models are refused until converted or retrained. Every one of the 1,771 checkpoints under `models/` records
its schema numbers, so no run-dir fallback is needed; all 57 promoted runs of today's families load (the 4
promoted runs of retired families, action schema 1, were refused before and are refused still). `VERSION` stays
2.0.0.11 (no generation yet).

## 2026-11-23 — The next generation's teachers are trained fresh, not continued (the owner)

The owner, on which upcoming work needs a complete retrain: "I think the models the main model learns from will
need to also be retrained and not continued from previous training to get new behaviors." A student that imitates
today's 51 copies today's behaviour (melee at full hearts, objectives learned before a route change), whatever its
own weights start from. So the next generation (observation v7, the bomb-carrier input, firing-line targets if the
zol experiment holds, the Link-token architecture with its hit head) is built in two stages: first every teacher
family is trained from scratch on the new inputs, targets and rewards (no `--load`, no warm start, no conversion),
measured on its chains like any family; then the one network (or the handful of groups) learns from those fresh
teachers and continues with PPO. Imitating the current 51 stays useful only as an experiment on capacity (Track M,
experiment 3), not as the path to the next generation. The input and reward changes are gathered into that one
generation so the families are retrained once (the lead's recommendation, the owner's rule).

The owner, the same day: "This also helps us understand if our approach is repeatable or we are building the ship
of Theseus." The lineage of today's networks says why (the lead, from every `run.json`'s `args.load`, Nov 23): of the
76 promoted pointers (`promoted`, `promoted.<route>`, `late.<route>`), 3 were trained from scratch; 73 are
continuations, up to 5 deep (wizzrobe: r33w-s93 <- r30w-wj-s89 <- r79c-wj-s85 <- r80-wplan-s78 <- r78-wizz-s78 <-
?), and for 69 of them the chain ends in a parent that is no longer kept or in a load of "that family's promoted run"
with no run id: their recipe cannot be replayed. A generation trained from scratch is the test of repeatability: the
same pipeline (route data, states, curricula, rewards, recipe) must reach today's chains from nothing, family by
family, and where it does not, the gap names what the lineage carried that the recipe does not. From here a run
records its parent by family, run id and checkpoint SHA-1 (no path), so lineage stays traceable.

## 2026-11-23 — A version's first three numbers each mean a fresh generation (the owner)

The owner: "let's define that third version number, eg 2.0.0.0 -> 2.0.1.0 as a retrain like this, breaking the ship
of theseus. [...] Major and Minor version numbers also require breaking the ship of theseus." This replaces the 90%
rule of the versioning entry above: a `GEN` bump (and any `MAJOR` or `MINOR` bump) means every network the version
plays was trained from scratch by that version's pipeline, with no weights carried from an earlier generation by
continuation, warm start, conversion or imitation of its networks; a student may learn from the same generation's
fresh teachers. Everything else, networks continued or replaced inside a generation included, is a `REV`. No version
through 2.0.0.11 was a fresh generation (73 of 76 pointers are continuations, the entry above); none is renumbered.
The next fresh generation is 2.0.1.0 unless the owner names it a bigger change. AGENTS.md "Versioning".

## 2026-11-23 — 2.0.0.12: a late ow-lynel for `d3first`'s leg after Dungeon 6 (the lead, the owner being away)

The best of 100 single runs on 2.0.0.11 died after Dungeon 6's triforce at 0:0x22 (walked back into the dungeon).
One38d continued ow-lynel from `r30e-lynel-s84` on `d3first`'s late ow-lynel rooms (0_22c, 0_22s, 0_32w, 0_07s,
0_06e, 0_05e; PPO with SIL, `target/r38/yaml/ow-lynel-late.yaml` in the r38-one worktree) and promoted it through
`late.d3first` only (`r38d-lynel-late-s1`, the measured snapshot; `promoted` and `promoted.d3first` unchanged, so
`d2first` and `d3first`'s steps before 192 play as before). On the frozen 2.0.0.11 team, 1000 runs paired by seed:
the leg after Dungeon 6 33.3 -> **100.0%**, after Dungeon 7 98.7 -> 98.7%, after Dungeon 8 99.9 -> 99.9%. An earlier
measurement (11% after Dungeon 7) swapped the network with `--checkpoint ow-lynel=`, which also replaced
`ow-lynel@d3first`: a measuring mistake, not the network. 2.0.0.11's records: `target/r56-chains/r39-2011-1k-*`
(post-d6, post-d7, post-d8, d4, d9). A `REV`: a continuation within the generation.

## 2026-11-23 — The fresh generation's design calls (the owner)

On the lead's four proposals for the fresh generation (2.0.1.0):

1. **The whirlwinds out of Level 5 (0x0b) and Level 6 (0x22) may be engine macros, with a caveat:** "The model needs
   to smartly choose to use a macro, not that the macro performs dodging for it. [...] if the macro is trying to dodge
   stuff, then no, it needs to learn how to dodge while playing the flute, that's a real skill it can't get around
   learning." So a macro is a fixed button sequence (the turn, the plays at the search's timing), offered as a choice
   the network makes when it judges the moment safe; it never looks at monsters, shots or spawn spots. The lead found
   that today's dock warp breaks this rule (`session.rs` `dock_warp_mask`: SWORD S forced while a monster stands below
   the dock, WAIT forced while a shot flies): in the fresh generation those two give-ways go, the network is offered
   the plays and its other actions and chooses the moment.
2. **Teachers by group: "Give it a try [...] Don't be afraid to split off specialized pieces if you have to. [...]
   Be persistent, but don't be completely married to the idea. The answer to groups, families or groups with
   exceptions is yes to all. Try what you like, find what works. Record what works and what doesn't (though stop when
   you find what works [...] start with your idea)."** Start with about five group teachers trained from scratch
   (overworld, dungeon rooms, bosses with a head each, item cellars, the rest), splitting off a family where a group
   can't learn it.
3. **Room identity:** "I'm fine with room-level memorization in theory, or overfitting to a room, it's exactly what a
   human does! [...] If it's cheap, just test it. Take what you think works better." An arm without it, kept only if
   it plays better.
4. **The planner as a teacher in training:** the lead's call.

The owner confirmed the dock warp the same evening: "I want the docks to stay for current version, but in the next
team gets no help from swords or dodging. The model needs to learn where and when to use it (it's ok to mask it if it
wouldn't perform the trick correctly, the model doesn't need to learn to move west of the dock to use it, unless you
think it should). That's just masking though which we already do for screen wrapping, not smarts about the monsters
and dodging." So the fresh generation's macros are masked by Link's position only (offered where the sequence would
work), never by where a monster or shot is.

## 2026-11-23 — 2.0.0.13: `d3first` crosses Moldorm's room and takes 9:0x56's key (the owner; landed by the lead)

The owner, Nov 22, after the scout's key ledger (Moldorm's key is needed only at 9:0x63's west door): "drop the
moldorm fight (it's now passthrough) and fight in d9 0x56 to get the missing key"; Nov 23: "This key is the correct
route, other keys are not." `d3first` crosses 2:0x3e with the Moldorm alive and clears 9:0x56 for its key (the key
count never below 0; 425 states set to the ledger; `d2first` unchanged). The two networks that play the new steps
were fine-tuned on `d3first`'s states: moldorm `r39t-moldorm` (from `r75-f-b`, the crossing; `promoted.d3first`) and
like-like `r39t-like` (from `r33-like-s83`, the family's late `d3first` rooms with explored tracks that take the key
over the water with the ladder; `late.d3first`). 1000 runs paired with 2.0.0.8's record: 2:0x3e crossed at 0.35
hearts and 1 death in 1000 (fought: 0.52, 1), `d2` 99.3 -> 99.4%, 9:0x56's key in 999 of 1000 runs, Dungeon 9 53.0 ->
51.2% (−1.8 ± 2.2, the deaths in the rooms the change does not touch). The lead accepted Dungeon 9 within the noise
of its old rate. round39.md "Moldorm crossed, 9:0x56's key: the two fine-tunes". A `REV`: continuations within the
generation.

## 2026-11-23 — The fresh generation plays without the closing no-button frame (the owner)

Every action of the executor ends with one frame of no buttons (`Executor::skip_uncontrollable`, carried over from the
v2 Python `skip_uncontrollable_states`; no reason written down). Peahat40 found it while measuring the 0x1e -> 0x1f
line (0 hits with E held, 1 hit every time as env actions, because of that frame) and counted it in the 2.0.0.13
win's inputs: 2,851 frames (1.78%, 47.5 s) where Link stands still between two moves in the same direction, 2,130
more at turns, 598 before an A or B press. The owner: "I think you should drop the one-frame delay without keeping a
backup when we do the brand new training run. You of course need to test the side effects of this and confirm things
not from memory, but I think since we are doing a brand new training run from scratch it's the perfect time to cut
over to remove the frame and don't look back."

So: 2.0.1.0's executor has no such frame and no switch for it (the measurement switch `HoldMoves` on branch
`r40-peahat` is for the tests before the cut-over only; today's team keeps today's timing until then). Before the
generation's code is fixed: the game's input reading confirmed from the disassembly (which buttons are read as held
and which as new presses, so where a release frame is truly needed, if anywhere); every piece of the engine tuned
at today's timing found and re-proven or re-searched (the dock warps' plays, the whirlwind sequences, clips, block
and gravestone pushes, attacks' turn frames, the planner's trials, anything that counts frames per action); and the
chains with the frame removed on today's team, for what breaks.

As built (Peahat40, branch `r40-noclose`; measured on today's team in `docs/experiments/round40.md` of `r40-peahat`):
a MOVE that leaves Link in play ends on its last frame, and the next decision comes on the next frame. Every other
action, a MOVE that ends in a transition (a scroll, stairs, a cave, a stun) and a MOVE that played no frame keep the
one frame of no buttons after it. A press of a button the game still holds as down (`ButtonsDown`,
asm:Input_ReadOneController) gets one released frame before it, as the game reads A, B, Start and Select only as new
presses. Dropping the frame after every action instead lost the docks (a WAIT cut short by the raft's landing, then
MOVE N on the next frame, sails it back: post-d7 22.0% against 99.0%), so the measured rule keeps it there. On
today's team (200 runs, paired by seed with today's executor): post-d7 99.5% against 99.0% (+0.5 ± 0.9), 139 ± 65
frames shorter (2.4%); post-d5 89.0% against 91.0% (-2.0 ± 3.0, the same rooms lost: 0x45/0x55's raft bounce,
0x34), 270 ± 90 frames shorter (4.6%), hearts +0.14 ± 0.15. The frame had hidden seven engine faults, each fixed in
the executor: the 0x21 gravestone stairs (asm:Warp_CheckUnderLink, tested after Link moves: a MOVE stopping on the
uncovered stairs gets a released frame), a MOVE started during a shove (asm:Shove_Update: shove frames do not count
toward its duration), the raft landings at 0x55 and 0x3f (asm:Dock_Update: the frame kept after a WAIT), the secret
Armos (asm:Spawn_CheckTouchedArmosOrGravestone: a MOVE into it holds its press), decisions during play's own init
(asm:Nmi_Isr, IsUpdatingMode: a MOVE ending in a transition keeps the frame), a Start on a lag frame (asm:Nmi_Isr:
the item sub-screen's Start held a second frame when unread, as the attacks' press already was) and a MOVE that
stops before its first frame (no game frame at all: such MOVEs repeated to the 2000-step limit in 0x3f; it keeps
the frame).

## 2026-11-23 — 2.0.1.0's team is the one network; no 51-network team is built or tested (the owner)

The owner, after the one network `r38c/d2b-all-w8` won the golden path (37:56.351) and ended the game unbroken in 6 of
1000 runs from the start (the 51-network team: 1 of 250): "We are dropping 51 networks on the next training run,
right? All in on the single network now that we know it can win the golden path." Clarified: "I do not mean no
teachers, I only mean having a 51-networks 'model' that we test on and evaluate. [...] Teachers are still fine."

So the fresh generation's product, the thing that is versioned, raced on the golden path, put through the 250 test,
chained on every segment and compared with 2.0.0.x, is ONE network. Its teachers (about five group teachers trained
from scratch, a family split off where its group can't learn it) are a means: each is judged on its own chains as a
teacher, none is promoted into a team of record, and no per-family team is assembled, raced or kept current beside
the one network. The 51-against-one comparison ends with 2.0.0.x (its last table: One38d's ten segments of
`d2b-all-w8` against the 2.0.0.13 team).

## 2026-11-23 — 2.0.0.14: the engine plays `d3first`'s two whirlwinds as macros (the lead, the owner being away)

Gen40eng's branch `r40-gen-eng` (the `Warp` enum, `macro_facing`, `run_warp`, routes.yaml `macros:`, run lineage in
`run.json`; reviewed by the lead) measured the fresh generation's macros on TODAY's team, 1000 runs paired by seed
with main: with `whirlwinds: [0x0b, 0x22]` the leg out of Dungeon 5 is 82.3% -> 89.3% (+7.0 ± 1.5) and 163 frames
faster, the leg out of Dungeon 6 100% -> 100% and 48 frames faster; in 0:0x0b the networks' own recorder play left by
the right exit in 88.8% of visits (they walked out N or back into Level 5 in 120 of 1073), the macro in all, at 0.024
hits a visit against 0.151. With `unaided_docks: true` today's networks take the docks in 0 of 1000 runs (they were
always handed the recorder as a forced choice), so the docks stay helped on today's team, as the owner ruled; the
unaided dock is the fresh generation's, where ow-zora trains with it (the baseline to beat: 82.3% and 99.3%).

The lead turned the whirlwind macros on for `d3first` as a `REV` (no network changed; `d2first` has no macro entry and
plays as before), told the owner beforehand in the check-in file ("my plan unless you say no"), and landed it with
the golden race and the 250 test. It is a change to how today's team plays that the owner had ruled on only for the
fresh generation: his to overrule.

## 2026-11-23 — 2.0.0.15: Manhandla and Dodongo are never fought without a bomb (the owner)

The owner, watching Dungeon 3: "we always kill Manhandla with bombs [...] I don't ever want to fight them with a wood
sword"; when Link runs out there he is to be handed a bomb, counted as cheated, as in Dodongo's room. He was not: the
round 24 rule ("a room's bomb need ends when its bomb walls are open", decisions 2026-11-17 "A granted bomb opens the
wall and does nothing else") read Manhandla's room 3:0x4d as a wall room, because Link comes into it through its own W
bomb wall, already open. So the room's need was over before the fight began, and since round 24 no run was ever handed
a bomb there: 0 cheated bombs in 638 visits of a 1000-run Dungeon 3 chain, 246 deaths. Dodongo's 2:0x0e has no bomb
wall and was never affected.

The rule now: game.yaml marks the two rooms `bomb_weapon: true` (`GameMap::bomb_weapon`). In a weapon room
`cheats::bomb_need` is 1 whenever the bag is empty, whatever the walls' state, and `cheats::bomb_opens` is false, so
the granted bomb is bound to no wall and BOMB is offered wherever the family's mode offers it. Every other
`requires_bombs` room keeps the round 24 rule. Tests: `crates/env/tests/boss_bombs.rs` (both rooms on both routes:
an empty bag is topped up on entering, three bombs laid in a row are each replaced and counted as cheated; the data
names exactly these two rooms), the unit test `every_requires_bombs_room_but_the_weapon_rooms_has_something_to_open`,
and one recorded legacy trace (`3_4dw_2`, which lays its last bomb at step 16) with its new hash.

Measured on today's team, no network retrained (the owner: "fix and tests, no retrain"), Dungeon 3, 1000 runs paired
by seed (`triforce stats compare`): 39.2% -> 45.7%, +6.5 ± 0.8 points; the runs are identical up to Manhandla's room.
In the room: 638 visits both, deaths 246 -> 181, 307 bombs handed out in 122 visits, bombs used a visit 2.54 -> 3.02.
Manhandla's network was trained without ever being topped up there (its training hands bombs through
`ram_randomization`), so the fresh generation's will be the first to learn the room as the owner plays it. 181 deaths
in 638 visits remain: the room is still the dungeon's largest single loss, with 3:0x69.

## 2026-11-23 — Firing-line targets: not merged, not in the fresh generation (the owner)

The experiment (branch `r40-fireline`, round40.md "Firing-line targets"): at full hearts a fight's targets become
tiles in line with a monster at range, so the movement reward and the target input stop pulling Link into melee.
Measured on zol@d3first as continuations (1000 Dungeon 3 runs an arm, paired; the from-scratch arms were never run):
Link shoots far more, the rate to Manhandla's door does not move (53.3% against 55.0%, -1.7 ± 2.2; with the monsters'
own tiles kept as targets too 50.4%, -4.6 ± 2.2), and the way there takes 9-12 seconds longer, three quarters of it in
the Zol room 3:0x6b (+544 ± 29 frames) and the rest in 3:0x4b; hearts lost in the crossing room 3:0x49 triple (0.09 ->
0.33 a visit at full hearts) and its deaths go 14 -> 46 -> 58.

The owner, having watched the replays: "the changes we made to the beams DID work, but zol are a particularly bad
target, because they split. If link quickly swords from afar into gel, they scatter, and he was splitting too many
without being up close to finish them off quickly, bleeding time and health. Beams are far more effective against
darknuts, but that didn't show up here because 0x59 is mostly a 'use bombs' room and in 0x5b is first passthrough and
second we rarely have beams by the time we make it to the second pass. Overall d3 is particularly bad for sword
beams like this." His ruling: "this experiment shouldn't be merged and shouldn't be used at first in the new
training run. Over the whole game, this might have panned out, or some other technique of doing more damage from
afar might have made a difference rather than just the fightline idea, but for now we can conclude this isn't what
we want in the next training run. We will revisit this in the future long after the retrain."

So: the branch is kept unmerged as `archive/r40-fireline` (the reward switch `reward.firing_lines`, the two task
variants, the experiment script), the fresh generation's fights keep the monsters' own tiles as targets, and the
question that stays open for a later round is damage from range as such (against monsters that do not split, with
beams actually held when the room is reached), not this target rule.

## 2026-11-23 — The fresh generation's Dungeon 3: two rooms crossed, one Darknut, the Moldorm's key (the owner)

The owner, after watching the firing-line replays and looking up what speedrunners do in Dungeon 3: "in d3, skip
0x6b. in 0x5b kill ONE darknut then skip the other two, doesn't matter which. Because we shouldn't kill any zols on
the way, it's two bypass rooms (with a treasure key in 0x7b we pick up), that first darknut is on a bomb drop number.
You'll need to find a way to train that, because we only kill the rest of the room on the way back through. The
extra key comes from killing the moldorm, which we have to add back." And: "We aren't retraining any of this now.
This all goes into the upcoming retrain."

So, for 2.0.1.0's `d3first` and nothing before it (today's team and route are not touched):
- 3:0x7b is crossed without a fight, taking its key (visible on entry); 3:0x6b is crossed without a fight, its key
  (which appears only when its five Zols are dead) left behind.
- 3:0x5b's first pass kills exactly one of its three Darknuts, whichever, for its drop: with no kill made in the two
  rooms before it, that kill falls on a number of the game's drop cycle that gives bombs. The other two are left;
  the room is cleared on the last pass (W -> E), as today.
- The key 0x6b no longer gives comes from the Moldorm room 2:0x3e, which is fought again (2.0.0.13 crossed it and
  took 9:0x56's key instead; that pair of changes is re-decided when the route's key count is redone).
- The lead's notes for whoever builds it: (1) "kill one, take what it drops, leave" is what the generation's
  bomb-carrier input and targets are for (a carrier in a pass-through room: the exit and the nearest eligible
  carrier are both targets); 0x5b's first pass is its first required use, so the carrier rule must be exact about
  the drop cycle (`asm:Drop_SetUpItem`, the kill counters) and about what Link has killed since the game began on
  THIS route (the overworld walk to Dungeon 3 must leave the cycle where the first Darknut gives bombs: count it,
  and fix the walk's kills if it does not). (2) The room's start states for training need both passes: three alive
  on the first, two alive on the last. (3) The route's key and bomb budget is recomputed from the start
  (docs/routes/rest-of-game.md "the survival budget") before any state is built.
- The speedrunners' full Dungeon 3 path beyond these rooms was not looked up; only what the owner gave is decided.

## 2026-11-23 — The fresh generation's list, as the owner confirmed it

Observation v7 (range-aware contact columns and the threat lane in front of shooters); the bomb-carrier input and its
targets in pass-through rooms; the whirlwinds played by the engine and the docks without the monster give-ways; no
closing no-button frame (branch `r40-gen`); an item's target tiles exactly the tiles it can be taken from; the
0x1e -> 0x1f row; the Link-token architecture with the hit head; Dungeon 3 as above. Not in it: firing-line targets.
A red Goriya's lane never warns (its throw is a 2-in-256 draw a frame once it is ready, `asm:Walker_SetInputDirAndTryThrowBoomerang`);
the owner: "this is fine for now [...] we can tackle this later if the new models struggle on red goriyas".
The shared store is cut over before the generation's trainings start, so it trains into the store (the owner:
"acceptable").

## 2026-11-23 — The fresh generation's Dungeon 3, continued: no kills before the Darknut room, and the bomb plan (the owner)

The owner, on the lead's note that the first Darknut gives bombs only when the drop cycle stands right: "This is
correct but the meta point here is that a well trained model will not kill anything before hitting the darknut room,
including the overworld and the two zol rooms. In 0x76 and 0x75 BOTH should be screen wrapped (0x76 was walking across
the screen in the replays I checked [...]) to avoid needing to kill anything. The zols in 7b 6b could be annoying and
get in the way, we won't always land on the darknut room with 0 kills. But maybe even a 50-50 split training the 0x5b
south entry to north should have the kill count at 0 or 1 to teach bypass or kill." And: "You may even want to start
tracking goals of screen wrap and 'no kills'."

The bombs: "Going 4a means we get possibly 8 total bombs. I want to cap the bomb usage in 0x59 so we never drop below
4 when clearing it. That means when we transition from 0x49 -> 0x59 we should literally train with 4 or 8 bombs in
0x59 because those are the exact states we will have. At 8 the agent can use up to 4, at 4 it can use none. Then in
0x5b on the second pass, the training is as it was before. [...] it's important to not run out of bombs for
manhandla. We should leave 0x5b with 8 bombs if all goes well, hit manhandla with 7 due to the 0x4c wall, and if we
get lucky with our hits and counts bombing manhandla, we shouldn't need to cheat bombs."

For 2.0.1.0's `d3first` (the retrain; nothing before it):
- **No kill before 3:0x5b.** The overworld walk wraps the screen in 0:0x76 as well as 0:0x75; 3:0x7b (its key taken)
  and 3:0x6b are crossed. The game's drop cycle (`WorldKillCycle`, zero at power on, `asm:Drop_SetUpItem`) then
  stands at 0 in 3:0x5b, and the first Red Darknut killed uses column 1 of its group: bombs.
- **3:0x5b's first pass (S -> N) is trained half with the cycle at 0 (kill one Darknut, take its bombs, leave) and half
  at 1 (a kill was made on the way: nothing to gain, cross).** The bomb-carrier input says which it is.
- **The bombs**: 3:0x4a's room bombs (4) and the first Darknut's (4) make 4 or 8 on entering 3:0x59 from 3:0x49, and
  its training starts hold exactly 4 or 8. `bomb_reserve: 4` from 3:0x59 (today 0): at 8 Link may use up to 4 there,
  at 4 none. The reserve holds to 3:0x5b's last pass, which is trained as today and whose room bombs bring him to 8;
  the 0x4c wall takes one; Manhandla is met with 7.
- **Tracked as goals** (run statistics, a route step's own expectation beside what happened): the screen wrap taken
  where the route asks for it (0:0x76, 0:0x75), and no kill made where the route crosses (the overworld walk, 3:0x7b,
  3:0x6b; the cycle's value on entering 3:0x5b).
- The lead's notes: the Darknut's bombs are not certain even at the right count. A table drop appears only when the
  dead monster's random byte is below its group's rate, `$68` of 256 for a Red Darknut: 41% (`asm:Drop_GroupRates`),
  so 3:0x59 is entered with 8 in about two runs of five that arrive with the cycle at 0, and with 4 otherwise. And
  the cycle counts Gels (`$15`) but not child Gels (`$14`): a Zol split on the way and finished moves it.

## 2026-11-23 — 3:0x69 is crossed by a line, with the sword, without a hit (the owner)

The owner confirmed the lead's four readings of the Dungeon 3 plan (the 41% drop; count 0 kill one, count 1 cross;
the reserve of 4 holding from 3:0x59 to 3:0x5b's last pass; the wrap in 0:0x76 as the route's way) and added, on
3:0x69 (eight Red Darknuts, crossed to the stairs and back; 170-190 deaths in 1000 Dungeon 3 runs today, the largest
loss after Manhandla): "0x69 is traversed with a sword. There's actually a golden route through the room. Going in
the door, immediate east until you can't, south to line up the stairs, then east to stairs. The one catch is that
sometimes the darknut paths in your way and sometimes it doesn't. If you time it right, you can sword the darknut to
safely pass through him. No matter which way the room plays out, a speedrunner will NEVER take damage there, ever. If
that's a high death room, planning that route and teaching the teacher network is probably a good idea."

For the retrain: the line is planned in the emulator (in by the N door, E along the top to the wall, S to the stairs'
row, E to the stairs at tiles (26-27, 10-11); and the way back out), given to the objective as the room's path
(`path_costs`, as 5:0x37's column in round 25) and taught by a scripted rule's clean runs cloned during training
(`train --demos`), the sword-through included (a Darknut flashing from a hit cannot hurt Link: the rule swords the
one in the way and walks through it). The room's goal, tracked like the wrap and the no-kill goals: hits taken in
3:0x69 a visit, on each pass, toward zero. No bomb is used there (the reserve of 4).

## 2026-11-24 — 2.0.1.0: an item's target tiles are the tiles Link takes it from (the lead)

Peahat40 found it in the d9 walk on the cut-over timing: in Ganon's room the objective's targets for the Triforce of
Power were the tiles Link's sprite overlaps it from, and a MOVE stopped Link on one of them at X $6C, 11 pixels from
the Triforce at $77, where the game never hands it over (asm:Item_TryTake: |dX| < 9). The lead's ruling for the
fresh generation's branch: "an item's target tiles are the tiles Link can take it from, nothing wider".

So `zelda::game::take_tiles` gives every item target (room items, drops, items a monster carries, the Triforces, the
Triforce of Power, 0x5f's heart container, cellar items, cave wares; the observation's "item on this target" flag and
the supply tracker's drops too): axis by axis, the tiles all of whose positions within Link's bounds pass the game's
take test (asm:Item_TryTake: |dX| < 9 and |Y + 3 - item Y| < 9; a cave ware, asm:Cave_State2TalkOrShopOrDoorCharge:
X equal, Y within 5 of $98); on an axis where no tile does (a ware's single X; Ganon's ashes low in his room, whose
bottom row Link fills only to $BD), the tiles whose grid point passes it. A clock that brings out a Wallmaster keeps
the wider avoidance set (`touch_tiles`: every tile some position of which takes it). Tested against the game per item
kind (`crates/zelda/tests/take_tiles.rs`); the d9 walk takes the Triforce of Power without the walker aid it needed.
The audit (old targets against the take test): every room item's lower row lay 2 pixels outside it, a drop's or the
ashes' tiles up to 11, a cave ware's tile 7 (its X must be exact).

## 2026-11-24 — Dungeon 3's bombs: the reserve in 3:0x59 is 5; 6 at Manhandla is fine (the owner)

States40 measured the last pass through 3:0x5b in the emulator (round40.md): today's objective leaves it with 7 and
meets Manhandla with 6, coming in with 8 or with 4. The owner: "Leave that room with 7 isn't a hard rule. 6 is fine.
7 is if we didn't drop to 4, and had a bomb to use on the wall THEN pick up the treasure bomb drop. I should have
set the limit of don't go below 5 bombs in the d3 0x59 to get to manhandla with 7."

So for the generation's `d3first`: `bomb_reserve: 5` from 3:0x59 (the lead's reading of "I should have set": it
replaces the 4 of the day before). Coming into 3:0x59 with 8 Link may use 3; with 4 none, as before. On 3:0x5b's
last pass the E wall is bombed BEFORE the room's four bombs are taken whenever taking them first would overflow the
bag (5 or more held): 5 -> 4 at the wall, 8 with the room's four, 7 after 3:0x4c's wall, Manhandla met with 7.
Arriving with 4: the four first or the wall first, 7 out, 6 at Manhandla, which is fine. Not a hard rule: nothing
is forced or cheated to reach 7.

Measured the same day (States40): a Red Darknut killed with the drop cycle at 0 drops bombs in 1219 of 3000 kills,
40.6% ± 0.9% (the disassembly's 104/256), so about two runs in five reach 3:0x59 with 8. Open, for the owner: a
scripted sword-only fight won 3:0x59 at 4 bombs in about half its tries and the explorer never solved it; how
today's Darknut network does there with 4 and none usable is being measured.

## 2026-11-24 — How the owner names a room

"From now on I may use that [`dN 0x??`], but if I say 3x59, that's dungeon 3 room 0x59. If say ox1f, that's
overworld 1f. If I say 0x12, that's likely a mistake or you should get it from previous context in the sentence. We
may need to start naming more rooms too." In AGENTS.md "The owner's standing rules"; reports to the owner use his
notation and the rooms' names, code and data keep `level:0xNN`.

## 2026-11-24 — 2.0.0.16: a reset writes Link's hearts as the game holds them (the owner's find)

The owner, playing the Olive Garden in `emu-zelda.py` with `--hearts 2`: a Blue Darknut's touch (two hearts) did not
kill Link; "I think you set the fractional heart field incorrectly." Emu40 traced it past the tool to
`env::start_states::hearts_encoding`, the function every training reset's `ram_randomization.hp` (and `full_hp`,
`chain_hp`) and every single-room evaluation uses. The game holds hearts as two bytes: the low nibble of
`HeartValues` counts the full hearts BESIDES the partial one, and `HeartPartial` says how full that one is; a hit
kills when its whole hearts EXCEED the nibble (`asm:Link_BeHarmed`). The function wrote a whole number H of hearts
below full as (nibble H, partial $00): the HUD draws H hearts, but a hit of exactly H leaves Link alive at none. The
game's own 2 hearts are (1, $FF). Half-heart values and full health were right.

Proved in the game (`tests/test_hearts.py`): from (1, $FF) a Blue Darknut's touch kills, from the old (2, $00) Link
stands at zero; and play never makes (H, $00) by itself (from 3 full hearts down by half-heart and whole-heart hits
the partial byte is $00 only at death). Size: 21.97% of zol's and 15.22% of darknut's resets on `d3first` got it
(10,000 resets each, their own task settings): those episodes began with one hit more than their hearts showed.
Chains and replays are unaffected (`ChainEnv` never calls it; they carry the game's own bytes), as are the tracked
start states (0 of 1,903 hold it); 70 of the 66,438 harvested states do (ow-lynel's `0_0ac_h*`, written by a round 27
script's copy of the formula): to rebuild for the fresh generation.

The fix is the one function (n half hearts: (n - 1) / 2 full hearts and a partial of $FF or $7F), exposed to Python
for the tool; six recorded observation traces that drew a whole-heart reset move (five now die of a hit they stood
at none before) and are recorded with this reason. `REV` +1: training resets and single-room evaluations with
randomised hearts change for today's team (they read lower, truthfully); no network changed and no chain can.
For the fresh generation it means every network trains on hearts that mean what they show.

## 2026-11-24 — Darknuts as the owner fights them, into the fresh generation (the owner)

The owner showed how Darknuts are fought (three takes of the Olive Garden in `emu-zelda.py`, his rules and his
answers quoted whole in `docs/owner/darknuts.md`): never follow one on its own line; shadow it at 90 degrees, 1.25
to 1.5 tiles off and a little ahead, sword its side and keep walking the way it was going; with bombs, stand where
the monsters clump and lay a bomb only where it catches two or more. The game's code gives one cause for all of it
(`asm:Wanderer_MoveAndTurn`: a turn toward the chase target at a grid point when the target is within 8 pixels on
an axis; the chase target flips between Link and his mirror point, which coincide near (128, 128)).

Decided for 2.0.1.0:
- **Two inputs** ("Yes that's fine. Do that in this upcoming 2.0.1"): where the monsters are sent (the flip and the
  target), and per monster that it may turn toward Link at its next grid point and when.
- **The movement code of every monster is read for the chase target** (which follow it, the exceptions, "red
  wizzrobes right?") and the hotspot's bounds measured in tiles; the network is to learn the hotspot indirectly
  ("It would be good to indirectly teach this to the model"): clump them where bombs are wanted, and in kill-all
  rooms so Link does not chase them down.
- **A scripted Darknut fighter from his rules, and demonstrations from it** for the teachers, with direct following
  discouraged and a bomb laid where it hits two or more ("if you can figure out how it's a huge win").
- Gibdos: likely the same as Darknuts once their movement code is read; Stalfos are not worth the care.

## 2026-11-24 — 2.0.1.0's stage 1 starts: the network, the teachers and what seed 1 holds (the owner and the lead)

**The network is 768 wide everywhere** (the owner: "So the wider model is better (we think)? Go with the better
one"). The lead had pinned the code's default of 256 for the generation without saying it was smaller than round
38's one network (768 wide, which copied every family better than today's shape: held-out KL 0.089 against 0.125,
+1.4 ± 0.3 points on the bench); the owner asked ("Did we reduce the network size?"). The measurement is for one
network holding every family; for group teachers and single bosses 768 is a judgement, one shape throughout. So
that no run takes a default again, the network lives in `triforce/groups.yaml` (`hitnet`, tokens `type, features,
rel, threat, chase`, `feed`, the room identity, `hidden_dim` 768; `--aux hit=hit:0.5`, `--try-others 4:0.25`),
`--group NAME` alone trains it, an override on the command line is printed in the run's log, and the manifest says
where each setting came from.

**The teachers** (the lead, on the owner's "groups with exceptions is yes to all [...] start with your idea"):
four groups (overworld, walkers, others, rooms) and each of the seven bosses its own teacher, since "a head each"
would need a network that does not exist. The walkers are the families the owner's Darknut rules are about.

**Seed 1 of all eleven first** (the lead, the owner not having ruled on one seed against three): it is the first
step either way. Baked into it at the lead's defaults, each a retrain of the teachers it touches if the owner
changes it: `reward.aimless_penalty` 0.002 (on round 38's one-seed pair alone); `items.bomb_catch` 2 on the Darknut
task (the owner's "you always want to hit 2+ darknuts with one bomb"; measured as a mask on today's network);
`reward.chase_penalty` 0 (a later arm, not a default); 7:0x1b a fight; no tracked goal is also a reward term
(the wraps, the crossings without a kill, the hit-free lines and the carriers are tracked and read on the chains).

**A chain gives each slot the rules of the network in it** (the lead): a slot whose network reads the generation's
inputs plays under the route's task (inputs, masks, clips, step budgets); a slot with one of today's networks
plays as before. A teacher is judged in its families' slots beside today's networks in the others
(`triforce eval-batch NAME --teacher GROUP=RUN`), on the dungeons those families play, from the previous triforce
and from the entrance, against the baseline `r40-2015-1k`.

**The queue** (the owner): its places are one file he edits, `~/.local/state/triforce/queues.yaml` (express 1 with
a job length of 10 minutes, regular 2, a spare place while the load average is at or under 15, tools 2). Agents do
not edit it.

## 2026-11-24 — The owner's answers to the stage 1 check-in (the owner)

- **Seed 1's settings stand** ("fine" to all nine): the aimless penalty 0.002, the two-Darknut bomb mask, no
  following cost (a later test arm), 7:0x1b a fight, the 50-50 drop cycle at 3:0x5b's first pass, the reserve of 5
  in 3:0x59, the four groups and seven boss teachers, 768 wide, 3 million steps a family.
- **Seeds: one to evaluate, then two more** ("1 to evaluate, then 2 more is the right path"): each teacher's seed 1
  is judged first; a teacher that learns well gets seeds 2 and 3 without more work; one that does not is fixed
  before more CPU time is spent on it.
- **The generation is judged from the previous triforce** (the leg and the dungeon), not from each entrance.
- **The hotspot is tracked only** for now; teaching it (demonstrations, a side task) is for later.
- **The queue stays as it is** ("load average 30+. That's plenty"): one express place, two regular, a spare at
  load 15 or less, tools; more places buy nothing.
- **Main moves onto the store** (yes): round40.md "The removal plan".
- The agents' request budget of 600 is saved for good.

## 2026-11-24 — 2.0.1.0 trains with clips on only; clips are decided before a retrain (the owner)

The owner: "Turn off no clips for the rest of the training runs from here on. We always want to train with clips on
for 2.0.1.0. Mark down somewhere that this is a decision to make before starting a retrain, and we shouldn't go
forward without knowing [...] We may still train noclips models in the future, but the default choice is going to
be clips=yes for all for 99% of the models unless I specify otherwise."

- **What happened:** his Nov 18 decision ("drop the no-clip runs") set `off_share: 0` for each clip family "from the
  next round that trains it". The generation trains every family again, but five `d3first` task files kept round
  22's bare `clips: true` (half the episodes with CLIP masked): ow-start, ow-tektite, ow-octorok, ow-peahat
  (inherited from `specialists/ow-peahat.yaml`) and trap-room (from `specialists/trap-room.yaml`). The lead missed
  it in review; it was never put to the owner as a choice. The overworld teacher trained about 24% of its episodes
  with clips off until iteration 986 (16.2 million steps).
- **Done:** the five files `clips: {enabled: true, off_share: 0}` (`254a34a4`, also in the stage 1 worktree); the
  overworld teacher stopped at iteration 986 and resumed with them (`--except code,clips,effective_sha256,
  yaml_sha256`; job #1324); the rooms teacher starts with them; the lab trainer refuses a task with `off_share` above
  0 unless `--allow-clips-off` (`40a7ca8d`); AGENTS.md "Clips only" says clips are confirmed for every task before
  a retrain's first training.
- **Left as it is:** start states that the route enters only on its plain way still fix the switch off (a stray 2
  of 370 walkers' episodes); the GUI shows the on/off split only when clips off is 10% or more of a run's episodes.

## 2026-11-25 — Darknuts are their own teacher; stage 1 restarts on a fixed start-state draw (the owner's question, the lead's decision)

The owner, Nov 24, watching the walkers' teacher: "I'm starting to wonder if darknuts might should just be a solo
class like a boss is [...] Their shield is also truly a unique property [...] Be sure of your choice and confidently
make it. Do what's best for the resulting speedruns", without regard to training time or the cost already sunk.

- **What had happened** (round40.md "What the teachers train on", "Darknuts their own teacher"): Darknut did not
  collapse. On its seed states its success rose 0.64 → 0.78 between iterations 114 and 912. The training curve fell
  because the pool walked its harvested states in file-name order and one env entered a block harvested under
  `d3first`'s first order (Dungeon 5 before Dungeon 2), where a step that leaves by stairs has no target and every
  exit is wrong. 10,853 of the 55,489 harvested states the teachers could draw were such stale states.
- **The decision: split.** `triforce/groups.yaml` has a teacher `darknut` (Darknut alone, 20 games, 30M steps) and
  the walkers are nine families (18 games, 27M). In the group Darknut's eighteen room entries shared two games of
  twenty: 3:0x59 from N got 787 room starts, the Olive Garden from E 862 and 3:0x5b's last pass 636 in 15.6M steps,
  and those rooms stayed at 0.23, 0.08 and 0.36. The other nine families were at 0.92-1.00 early and need nothing
  from Darknuts; a boss shows a family learns alone; stage 2's one network learns from every teacher either way.
  The Darknut task keeps its rooms as they are, those with other monsters too.
- **The restart:** the harvested snapshot `261124-gen2` (the stale states out) is current; the draw is fixed
  (random order, shares by room entry, stale states refused at reset, entries under 20 states not drawn,
  plain-way-only seed states left out of a clips-on task); every teacher that drew harvested states or had not
  started runs again from scratch from `triforce-gen2` (`3e085d3d`): `gen1-darknut/s1`, `gen1-walkers/s1b`,
  `gen1-overworld/s1b`, others, rooms, Ganon, Aquamentus, Manhandla, Digdogger. Kept: Dodongo, Gohma (no harvested
  draws) and Gleeok (279 valid states). `gen1-walkers/s1` (stopped at 950) and `gen1-overworld/s1` (986: a quarter
  of its episodes clips-off, 5% of ow-tektite's a step back out of the room) stay in the store as the record.
- **Before a retrain** (with the clips rule of Nov 24): `python -m triforce.harvest_audit audit --snapshot NAME`
  must find nothing invalid.

## 2026-11-25 — Only real starts: the spawn layouts the project served were mostly ones the game never shows (the owner's find)

**The find is the owner's.** Playing rooms on `emu-zelda.py` he saw monster patterns he had never met in years of
playing the game: "sometimes the patterns of the enemies aren't familiar at all [...] 5x47 [...] The fast path
through this room is just hold north and never let go. 0-3 gibdos may path through your way in the room's topmost
(door adjacent) row, and the one under that... never in the third tile from the top [...] That 4th replay above
does NOT fit that pattern and I've never seen it before", and asked whether the seeds served in the emulator "and
also for training!" are ever reachable by playing the game.

- **What was served** (Seeds43, round40.md "Real starts"). A dungeon room's monsters stand where the spawn cycle
  `$524` puts them (nine spots walked from it, asm:Spawn_AssignPositions); the random numbers only decide how they
  walk. The game zeroes `$524` at power on and reset and moves it by a fixed map at each room entry, so real play
  on the route brings one value to almost every door (5x47 from S: 6 in 331 of 331 power-on runs). Every start the
  project served, in `emu-zelda.py` and at every training reset, redrew it uniformly from nine. **Two measures,
  kept apart:** against "what this route brings to that door", 78-89% of the resets of 5x47, the Olive Garden,
  3x59, 3x5b and 3x69 were in another layout: the route's own layout got a ninth of the practice. Against "any game
  of Zelda could reach it" (the owner's definition for 2.0.1.0, below; proven by searching the game's door maps
  over every order of rooms and every clear pattern), 97% of the uniform draws were reachable and 3.0% were not:
  of 140 dungeon doors with monsters 132 have four or more reachable layouts. The owner's rule for 5x47 is exactly
  the route's layout's: with it a Gibdo stands in Link's column on the third row in 0.0% of the random phases, with
  the other served layouts in 55-68%. His odd take had `$524` = 7, which the game gives a player who first clears
  5x64's Blue Darknuts: reachable, by a play nobody makes.
- **What it reached:** the seed states (each built from loads with a drawn value: 80% of the dungeon ones hold a
  `$524` that is not the route's, and each one fixed chase state where real play has both), the `d3first` dungeon
  curriculum tracks (172: 25 in the route's layout, 132 in another reachable one, 15 in an unreachable one), the
  Darknut fighter's demonstrations (the route's layout in 16-34 of 150 visits a case), the harvested states, and
  every dungeon segment chain started from an entrance (a drawn value lasts 13-16 rooms; the 1000-run baseline's
  entrance draws were outside the values power-on runs hold there in 44-89% of runs). Full runs from power on and
  the golden race were never affected. zcore against Mesen over the golden run's 153,136 frames: identical game
  state on 152,988, one 15-frame stretch at frame 120,480 a frame-interrupt ahead, nothing near 5x47.
- **The owner's rule from here on** (his "north star", in spirit): one save state per door; the layout real, never
  written; "We should never train on an un-real state. And the pool of states we train on should be pulled from
  ALL possible VALID states, with none being a 'surprise' for the model"; `emu-zelda.py` "Never serve an unreal
  room". **For 2.0.1.0, valid means "any game of zelda not just this route could reach them"**: the generic model
  first ("Memorizing the rooms and route are for later"; a later retrain may train on the route's layouts alone).
  The route's own layout may weigh more: the lead set it at one half of a door's resets, the rest spread evenly
  over the door's other reachable values. Chase state 50/50 and the random phase uniform, as real play has them.
  Hearts keep their range; harvested states are retired; failed states are still drawn more often in training and
  evaluation uses the plain distribution. `emu-zelda.py` defaults to the route's layout.
- **All training stopped** (Nov 25, 08:40) and **every teacher restarts from scratch** on the combined fixes (real
  starts; the trainer's network served with CUDA graphs, Perf43; `carriers: fight` on 3x5b's first pass,
  Carrier43), the Darknut teacher first in the queue (the owner: "if it doesn't go well, you can inspect and
  retrain"). No trained weights are carried over. The route gets `clear: true|false` on every step (the owner:
  "There's nothing sacred about the route file").
- **Clips, settled the same morning:** on in every episode of every task, the overworld's screen wrap on every
  overworld family (ow-ghini too), Patra's rooms included ("9x61 is VERY clippable with a patra in it"); the one
  exception "I definitely don't want clipping in the equipment rooms".
- **Power-on memory** (the owner's second question): no value a real console holds at power on in the bytes
  asm:Reset_ClearRam skips can change the random sequence, the spawn cycle or anything a run sees
  (asm:Reset_RunGame writes or hides each before use); zcore's all-zero power-on RAM is equivalent.

## 2026-11-25 — The drop counters at a reset: real triples, between real play and uniform (the owner's directive, the lead's shares)

The owner, on finding that 13 tasks kept the start state's own forced-drop counter and every task its drop cycle:
"Everything else needs to not take in the state's streak count, fairy count, OR global kill count which affects
drop tables. It should be a distribution of those things and nothing 'unreal'", then: "something closer to real
values than uniform [...] somewhere between uniform and what we see in practice [...] make the decision, record the
reasoning behind it and go", from runs "from power on or 0x77 only".

- **The game** (asm:Drop_SetUpItem, asm:Link_BeHarmed): `$627` counts kills since Link was last hit, uncapped, and
  a death that ends while it reads 16 gives a fairy; `$50` counts the same kills capped at 10, forces a drop at 10
  (a bomb if that kill was a bomb kill, `$51`) and is zeroed by each forced drop or fairy; `$52A`, the drop cycle
  0-9, steps with every death and is untouched by a hit. So "fairy count = streak + a random 0-5" (the owner's
  first thought) is not a pair the game holds.
- **Measured**: 507 power-on runs, 77,465 room entries (Seeds43's scan). Kills since the last hit at a room entry:
  dungeons 0: 23.0%, 1-3: 34.4%, 4-9: 23.4%, 10-15: 9.2%, 16+: 10.0%; overworld 0: 53.7%, 1-3: 29.9%, 4-9: 6.9%,
  10-15: 2.8%, 16+: 6.6%; by level from Dungeon 3's 25.7% at 16+ to Dungeon 7's 61.2% at 0. The drop cycle is
  close to even. 9% of real entries do not fit a simple formula between `$50` and `$627`.
- **The rule**: a reset draws the triple (`$627`, `$50`, `$51`) from the triples real play held, never computed;
  the kills value with probability 2/3 from the real distribution of its kind of door (dungeon or overworld) and
  1/3 uniform over 0-15; the drop cycle uniform 0-9. For dungeons: 0: 17%, 1-3: 29%, 4-9: 28%, 10-15: 19%, 16+: 7%.
- **Why these shares**: closer to real than to uniform, as asked; the band where a fairy is one to six unhurt kills
  away at twice real play's share (and half of uniform's) because a better network goes unhurt longer than the old
  ones did, and should not meet its first fairy in a chain; pooled by kind of door and not per door, since a door's
  own distribution is the old networks' habit there (Dungeon 7: hit on entry six times in ten).
- **Exceptions, the owner's**: 3:0x5b's first pass keeps its draw (cycle 0 or 1: "to train what to do");
  Manhandla's and Dodongo's rooms get rules of their own so bombs are never left on the floor ("we need to teach
  it to not skip the bombs [...] and we need to make sure training runs see manhandla drop bombs"): leaving with
  bombs on the floor and room in the bag fails the training episode, and the armed bomb drop stays frequent there.

## 2026-11-26 — The version at the 1000-run check is 2.0.1.0; the next retrain is 2.0.2.0 (the owner)

The owner: "The next retrain will be x.0.2.0 [...] When we do the 1000-chain check, THAT is officially x.0.1.0, and
any subsequent changes will up the far right number." So the generation being trained now is stamped 2.0.1.0 when
its finished network is measured on the 1000-run chains; every change after that is 2.0.1.1, 2.0.1.2, ...; the next
fresh retrain (WAIT with a direction, statues as entities and the rest of the backlog's "next retrain" entries) is
2.0.2.0. The 1000-run chains of that check are recorded as replays and kept on local disk (not archived to
`/backup`; they may be deleted early) to be watched and mined (backlog, "The fresh generation (2.0.1.0)").

## 2026-11-27 — The north star: 37 minutes (the owner)

The owner, Nov 27: "We have a new goal for the project: 37 minutes or less from the time link is controllable to the
time the game completes standing next to zelda. That's our north star."

- **Measured** from the first frame Link can be controlled (after the file select and the name) to the frame he
  stands beside Zelda: 37 minutes = 133,419 frames at 60.0988 frames a second. A run's time is read from its replay.
- **It sits on top of the program** (backlog "The program": one network, one unbroken run, skilled-looking play).
  Every experiment reports what it does to a finished run's time beside its success; a route, an action or a reward
  is also judged by the frames it costs or saves.
- **For scale:** the first golden path of 2.0.0.0 took 153,308 frames from power on (42.5 minutes, name entry
  included).

## 2026-11-27 — `gen1-one/c1-768` is 2.0.1.0; an improvement on it is 2.0.1.1 (the owner)

The owner, Nov 27 (after the fading PPO lost Dungeon 3): "c1-768 is [2.0].1.0. If you find a way to improve it,
it's [2.0].1.1." The one network after imitation and one correction round (whole route 46 of 300, 15.3%; the
teachers' team 14.0%; 4 runs inside the north star) is the generation's network. Its 1000-run chains (every segment
and the whole route, replays kept on local disk: decisions 2026-11-26) are the official 2.0.1.0 measurement. The PPO
experiments go on from it (round40.md §7); an arm that beats it on the chains without losing elsewhere becomes
2.0.1.1.

## 2026-11-27 — Power-on runs start on the frame rule: delays 0, 4, 8, ... by run seed (the owner)

The owner, Nov 27: "stop randomizing the start windows. It makes no sense to wait 5+ minutes on the starting
screen... Instead figure out the frame rule for the game. How many frames in a 'chunk' to change behavior. Then I
want you to start runs deterministically from that frames. From power on 0 frames delayed. Then N frames (the frame
rule that changes the RNG), then 2*N and so on. That makes things much more repeatable and more 'natural' in terms of
how people play it."

- **The frame rule is 4 frames** (`zelda::power_on::FRAME_RULE`; zelda-asm/docs/mechanics.md "Random numbers"). At the
  first controllable frame every delay is another machine (the random bytes `$18-$24` and `FrameCounter` `$15`
  move every frame). But the start room `$77` has no monster, and the first thing every route does (`d2first`'s and
  `d3first`'s step 0: the sword cave) is a walk down a cave entrance that moves Link 1 pixel only on frames with
  `FrameCounter AND 3 = 0` (asm:Mode10Stairs_Update_Full): it ends on such a frame, so four consecutive delays reach
  the cave on the same frame since power on, with the same random bytes and `FrameCounter`, and the next four 4
  frames later.
- **Measured** (the d3first golden replay's start-room inputs, then its inputs from the cave on, compared per
  delay; delays 0-239 and 4000-4007, 16608-16613, 32760-32766): 68 timing classes, every whole one exactly 4 delays
  wide (`{0,1,2}`, `{3,...,6}`, `{7,...,10}`, ...; where the boundaries fall depends on the frames Link takes to the
  entrance), no game shared by two classes, and each class holds exactly one multiple of 4. Inside a class the
  game is the same except for the chase timer (`ChaseLongTimer` `$4A`, `IsChasingOtherTarget` `$60`, the target
  `$61-$62`), which the start room reloads from `Random+1` every few tens of frames: 58 of the 68 classes split into
  2 or 3 variants by it (126 distinct plays over 261 delays). So a step of 4 always changes the game; a step of 1
  sometimes does not. `cargo test -p zelda --test power_on` (`the_frame_rule_is_four_frames`) checks the classes
  at the cycle's start, middle and end.
- **A run's delay is its run seed in frame rules**: seed k waits 4k frames (`zelda::power_on::run_delay`,
  `_native.power_on_delay`; `env::chain` without a fixed delay). Every power-on tool numbers its runs by seed, from
  `--first-seed` (default 0): a golden race's first segment plays seeds 0, 1, 2, ... (its first run waits 0 frames,
  then 4, then 8); `eval-chain --power-on` run i is seed FIRST_SEED + i; the 250 test is seeds 0-249 (0 to 996
  frames); `zelda-headless.py --power-on` COUNT runs are seeds FIRST_SEED...; `play-zelda.py`'s simulations seeds
  FIRST_SEED... (its live cell counted down from FIRST_SEED + 2 × 999,424 − 1, Nov 28: other frame rules than the
  simulations'). Seeds reach the first 8192 frame rules (delays 0..32764, capped by `MAX_DELAY`, one short of the
  RNG's 32767-frame period): from seed 8192 on the delays start again at 0 (seed 8192 is seed 0's game; with
  argmax the same run, with drawing acts the same start and other draws; `eval-chain` refuses a power-on chain
  without `--delay` whose models don't all draw when it holds two such seeds, Nov 28). The 8192 is the cap's, not
  the game's (FableFrameRule, Nov 28): delay 4k reaches the cave on RNG phase F0 + 4k mod 32767, so k = 0..32766
  are 32767 games, and delay 32768 is none of the first frame rules' (`tests/power_on.rs`,
  `delay_32768_is_another_game_than_the_first_frame_rules`); lifting the cap means waits of up to 9 minutes, the
  owner's call. `--delay N` still fixes one delay for every run. The random draw over 0..=32766 (and `max_delay`)
  is gone; nothing brings it back unless the owner asks. Runs from a route's saved start state are unchanged.
- **What it costs**: the 250 test idles 0 to 996 frames (at most 17 s of game time) instead of up to 9 minutes; the
  idle states (`triforce/states/power_on`) are unchanged and still match.

## 2026-11-28 — 2.0.1.1 lands when an arm clears the bar; late dungeons first; a grant never used is no cheat (the owner)

- **The bar for 2.0.1.1, and landing on it**: better than 2.0.1.0 on Dungeon 3 beyond noise, no segment below noise
  (pooled over 600 runs), and the 1000-run whole route at least level with 2.0.1.0's on the same seeds. An arm that
  clears it is landed as 2.0.1.1 without waiting for a check-in ("We still have .0 around and I'll run tests on .1
  too").
- **Late dungeons before early ones**: "It's more important to have the late dungeons/rooms better than early rooms.
  Far more important to optimize d9 than d4. [...] It wastes more time getting to d9 and dying to something we could
  train the agent out of than it does to die in d4 2-3 times." Within reason: "If gleeok was a 90% death rate, it
  would be far more important to optimize it." PPO after Dungeon 3 goes to Dungeon 9 first.
- **A cheated item granted and taken back unused is no cheat**: seed 817's whole run (36:49.578), whose bag was
  topped up to one bomb for about a second in 9x17 and 9x20 and taken back unused, is a zero-cheat run: "That extra
  bomb doesn't count. This is a successful run." (The top-ups themselves go away in 2.0.2.0: backlog, "Bombs: no
  priming".)

## 2026-11-28 — At parity in games finished, speed decides the best model; land what we built anyway (the owner)

- **The next metric is speed**: with 2.0.1.1 level with 2.0.1.0 on whole games finished, "the next metric is 'how
  fast'": a version's 1000-run whole route reports its fastest win and its fastest win with zero cheated items
  beside its success, and the median frames of its wins, paired with the previous version on the same seeds.
- **Landing is not "best"**: a model we spent a lot of time on is landed and tagged even if it is slower, for
  comparison ("Some experiments won't be successful, but we still want to persist the model we built to compare
  against"), unless it loses more games (outside noise). Which model is **the best** is recorded separately and may
  not be the newest: better on games finished beyond noise wins; at parity, faster wins. `docs/model-versions.md`
  names the best model at its top; the store's current team (what `play-zelda.py` plays) is the best model.

## 2026-11-28 — Official evals from power on on the early frame rules; training may start anywhere real (the owner)

- **Evals and tests that judge a version start the game the way people do**: "the real evals and tests (for the 1000
  run, for example) should be the early frame rules, because that's how people play the game." The whole route of a
  version's 1000-run measurement runs from console power on, seeds 0-999 (waits 0, 4, ..., 3996 frames;
  `eval-chain --power-on`), as the 250 test (seeds 0-249) and the golden race (from seed 0) already do. A segment
  that starts at a dungeon's entrance still starts from its saved state (no power-on run starts there). Compared
  versions are measured the same way: 2.0.1.2's measurement plays 2.0.1.0's whole route from power on beside it.
  Measurements before 2.0.1.2 (2.0.1.0's and 2.0.1.1's 1000-run whole routes) started from the route's start state.
- **Training and seed selection may use any legitimate, real start**: "Using a wait for the beginning is fine for
  these training runs and selecting seeds [...] For training states, etc, you can use any legitimate, real state, so
  you can remove that cap yes." The 8192-seed cap of the frame rule (`MAX_DELAY`, decisions 2026-11-27) is lifted so
  that every frame-rule game is reachable by its seed (FrameCap's branch).

## 2026-11-28 — No cap on the power-on wait: one start per phase of the random numbers (the owner)

The owner, Nov 28: "Using a wait for the beginning is fine for these training runs and selecting seeds, but the real
evals and tests (for the 1000 run, for example) should be the early frame rules, because that's how people play the
game. For training states, etc, you can use any legitimate, real state, so you can remove that cap yes."

- **The cap is gone**: `zelda::power_on::MAX_DELAY` (32766) and `_native.MAX_POWER_ON_DELAY` are removed; a fixed
  `--delay` is any frame count (the file-select screen waits forever: asm:Mode1Menu_Update_Sub0Choose has no
  timer), and without one seed k waits 4k frames for every k in 0..32767 (`run_delay`), waits 0 to 131,064 frames
  (36 minutes). Seeds 8192 and on, which waited seed k − 8192's frames, now play their own games (8191, 8192, 8193
  wait 32764, 32768, 32772: three other register phases at the first controllable frame and the first cave).
- **The seeds' cycle is 32767 frame rules** (`power_on::FRAME_RULES`, `_native.POWER_ON_FRAME_RULES`): delay 4k
  reaches the first cave on register phase F0 + 4k (mod 32767), so seeds 0..32766 reach it on every phase once, and
  seed 32767 waits 0 again (seed 0's run, machine for machine). That is the register's cycle, not the game's own:
  on the file-select screen the register, `FrameCounter` (`$15`, period 256) and `LongTimerCycle` (`$26`, period 10)
  step every frame, and besides them only the menu's sprite rotation (`RollingSpriteIndex`, `$341`, which every
  gameplay frame sets anew) moves (measured), so a wait 4 × 32767 frames longer starts the game with the same
  memory but `FrameCounter` 4 lower and `LongTimerCycle` 2 higher; the long timers then tick on other frames and Link
  reaches the cave with the same register but another chase state (`$60-$62`): another game (`tests/power_on.rs`,
  `a_wait_one_register_period_longer_is_another_game`). The waits 4k repeat the whole game
  only after lcm(32767, 64, 5) = 10,485,440 frame rules (41.9 million frames, 8 days of waiting); no run waits that
  long.
- **What stays**: evals and tests keep seeds 0..N, the early frame rules (the 250 test 0..996 frames, a 1000-run
  chain 0..3996). `eval-chain` still refuses a power-on chain without `--delay` whose models don't all draw when it
  holds two seeds a cycle apart, now 32767 (was 8192); `play-zelda.py`'s live cell still counts its seeds down from
  2 × `SEEDS` − 1 with `SEEDS` = 31 × 32767 (was 122 × 8192), so it plays other frame rules than the simulations.
- **What it costs**: the saved idle states (`triforce/states/power_on`, `python -m triforce.entry_states idle`)
  run to 130,000 frames (65 files, one every 2000 frames; 15 before), so no start idles more than 1999 frames
  itself, as before (the old worst was 2764, seed 8191 from `idle_30000`). A replay records the delay its run
  waited and verifies from power on (`tf replay verify`: every frame, 131,064 idle ones for seed 32766).

## 2026-11-28 — What goes into 2.0.2.0 (the owner's answers to the discussion draft)

The lead's draft (`~/zelda/2.0.2.0-discussion.md`, sections 0-7) with the owner's inline answers, Nov 28 evening.
"The performance work takes precedence."

- **In, memory edited only when it matters** (backlog "Bombs: no priming"):
  - **Bombs**: no priming; BOMB offered at zero bombs only where a bomb is required to progress, the bomb added when
    it is chosen (as drafted).
  - **Keys: in this release, and not like bombs.** "If the agent accidently taps a locked door, that's a lost key. [...]
    with keys it's 'touch the door' which doesn't have an associated action." The grant stays a grant on need, but
    it waits: "If a key is dropped in the room from an enemy or a treasure, wait. If no key drops in this room and
    the door is locked and we are at 0 keys, we should grant the key", so memory is edited only when no key of the
    room's own can still come.
  - **Arrows' rupees: Gohma and Ganon, not 8x4c.** ARROW offered at 0 rupees while the monster lives, the rupee added
    when it is chosen. 8x4c's Pols Voices are not killed: "the solved route through this is place a bomb north, move
    around the blocks, sword through the 2-3 that are in your way, leave north. No damage is needed. Arrows aren't
    needed in that room. [...] You could even disable them and train that way." So ARROW is masked there and its
    rupee top-up goes; the owner may provide the solved take.
  - **The observation's rupees read the purse** ("use the purse in almost every case, except when it truly matters
    (buying items, arrows)"), with the schema bump. *Built (Obs58, branch `obs58`): schema 11.*
- **In, the bomb caps** as drafted (First Factor floor 2, cap 2, fought at 6 or fewer on entry / 5 after the doorway
  bomb; Breakfast Room cap 2, floor 5; 7x2a cap 1, floor 3), except **1x35: cap 1, floor 3** ("only use a bomb if we
  are at 4 or more [...] we do need to save more bombs for the run. Leaving us with 3+ on the way through is a good
  amount"), replacing the lead's floor of 1.
  **Corrected Nov 29 (the owner):** "This was supposed to be SECOND Factor. Not first. That 5 darknut fight was where
  we can spend 0, 1, or 2 bombs (as long as over the minimum). It's a hard fight and we have the chance of bomb drops
  anyway." The cap 2, floor 2 budget is Second Factor's (3x59, the five Red Darknuts and the S shutter); First Factor
  (3x5b) uses no weapon bomb (`treasure_wall_only`: the wall's and the 10th kill's only) and keeps its fight threshold
  (6 or fewer on entry, 5 after the doorway bomb). And: "Disable bombs in the Belfry too": 6x58, Belphry, joins
  9x62 in `tenth_off` (no wall, no budget, a `required` family: no BOMB there at all).
  **Breakfast Room floor lowered to 3 (the owner, Dec 2):** 4x32 stays cap 2, its floor 3 (was 5).
- **The clump spot: an experiment, not a rule.** "I don't know what 'nudging it' means. Perhaps even start from the
  trainers already done for 2.0.1.* and see what happens if you start adding rewards for fighting in the hot zone.
  You might find it's not worth it. [...] be creative here. Speedrunners fight in the hot zone, but that doesn't mean
  it's optimal for play here. [...] Probably doesn't help a ton for hearts, might help for time." Rooms: Blue Lagoon 1
  and 2, the Olive Garden, 5x64, Second Factor. It goes in only if it measures better (time at equal games).
- **In, the off-grid press** (decided earlier), with a check for unintended consequences ("probably would manifest as
  stuck rooms or similar"). Built (Act58, action schema 4; backlog "Off the grid", with the census: no decision left
  without a real MOVE).
- **In, WAIT with a direction, the lengths shifted down** (0, 4, 8, 16). Built (Act58, action schema 4; backlog
  "WAIT with a direction").
- **Knockback: today's mask stays.** The owner's reading ("masking all but move in the direction of where we are
  shoved, and attack") is what 2.0.1.x already does (Noops52). The lead adds idea (a), where the shove lands and the
  frames it has left, as an input under the observation rule below (a player sees the shove). *Built (Obs58): `link`
  `shove_land_dx`, `shove_land_dy`, `shove_frames`.*
- **Inputs: as much as a player could learn, never the game's hidden values.** "Give as much info as possible, but
  don't cheat. A player doesn't know what the internal values are for where it will turn or teleport. It's definitely
  ok to give hints about behavior that a player could learn. [...] the 'could throw now, with an increasing heat of
  they could throw but didn't' isn't cheating. You need to find the right balance with blue wizzrobes. You don't need
  my permission here, but you will have to justify what we put into the obs afterwards."
  - **The Goriyas' throw inputs become full members of the observation** ("it's time to promote that to a real full
    member of the obs for goriyas"): blue Goriyas' known pattern, red Goriyas' "may throw now" with a heat that grows
    while they could have thrown and did not.
  - **Blue Wizzrobes: hints a player could learn**, not the turn counter or the teleport target as RAM holds them.
  - *Built (Obs58, branch `obs58`, observation schema 11; every column justified in `docs/observation-2.0.2.0.md`):
    `entity_shooter` always filled, the Goriyas' and Aquamentus's drawn timers replaced by what the frames since the
    catch/volley tell (`zelda::watch`), `may_throw` and a `heat` reaching 1.0 at the register's longest run (905
    frames for a red Goriya, 435 for a red walking shooter); `entity_wizzrobe`; the other inputs that read a hidden
    draw replaced by their fair versions: the chase target is a belief updated only by the turns a player sees
    (`zelda::belief`; `chase` `other`, `target_dx/dy`, `flip_time`, new `target_belief`, and every reader downstream),
    "wants to shoot" is what the decisions seen show, `entity_chase` `timer_turn` counts the updates that count it,
    `phase_time` of a walking blue Wizzrobe (0) and of Gohma's closed eye; hidden positions (Ganon, red Wizzrobes)
    default to `last_seen` (the lead's call after the fable review, Nov 28); `history` durations named by slot.*
- **Not in 2.0.2.0:** statues as entities (backlog, "not big enough of a threat yet"); 9x16 northbound Patra (set
  aside for the retrain without the red ring); no measure at no-ring damage ("It's impossible to predict how the agent
  will play when it has to relearn those fights"); no more 10th-kill exemptions until he sees one.
- **9x61's key skipped**: yes (decided earlier).
- **Process:** fable reviews grouped by area (similar work in one agent and one review); training speed: "If there's a
  perf problem, measure it, try to fix it, fable review your thought process/fix/lack of fix before the next training
  round"; teacher seeds and the PPO stage are the lead's call.

## 2026-11-28 — 2.0.1.x is closed; 2.0.2.0's yardstick is speed (the owner)

The owner, Nov 28 evening: "We have a great baseline right? 20%+ completed runs? That's crazy and way beyond my
expectations. [...] time to stamp it and move on. [...] Actually it's not [the yardstick], it's getting runs finishing
faster, a 12% is still acceptable if faster, but it's an interesting number to compare against. Don't keep polishing
2.0.1.* unless you still have to land that 20%+ model with fast runs."

- **2.0.1.2 is the generation's final model**: 222 of 1000 whole games from power on (its official 1000-run
  measurement), golden race 34:39.093. Nothing more lands as 2.0.1.x: the Aquamentus arm (a1 out on Dungeon 9, a2 not
  run) and Dungeon 7's arm 14 (+7.7 ± 1.8 on the D7 leg, 1000 runs) are written up, not landed.
- **2.0.2.0 is judged by speed first**: finished runs' times (the north star, 37:00); the rate of finished games is
  the comparison beside it, 2.0.1.2's 22.2% the number to compare against, not a bar it must clear ("a 12% is still
  acceptable if faster").

## 2026-11-28 — A teacher's checkpoint is judged on its health, not success alone (the owner's question; built)

The owner, Nov 28: "Should we also be checking teachers for random walks (aimless walking) before training the full
models? I.e. not just success rate, but wasted movement may need to be a secondary metric we check when accepting
which iteration to use for a teacher." Two of 2.0.1.0's fourteen teachers had shipped a final checkpoint taken after a
late collapse that success hid (round40.md §7d: `gen1-boss-aquamentus/s1r`'s 1x35, `gen1-ganon/s1r`'s 9x42).

- **Built for 2.0.2.0** (TeacherCheck58; docs/lab.md "A teacher's health"; fixed after FableHealth's review): training
  logs, per start room, success and the shares of long episodes (the linger tail, a boss's kill to the episode's end,
  the aimless frames an episode by `zelda::aimless`, the chains' definition); `python -m triforce.lab.health RUN`
  judges each saved checkpoint's window (the last 100 episodes of a room, at most 30 iterations, widened to 100 for a
  sparse room, else listed as not judged) against the room's best so far after the run's first 30% (the rates by
  Wilson bounds at z 2.5, 0.15 past the level; gen1's means at 4 × their median + 10 s) and names the last healthy
  checkpoint. Judged at every iteration, the 12 healthy gen1 teachers are flagged only in real dips (0-0.2% of the
  late iterations for nine of them; others 11%, gohma 8%, rooms 7%: a room's success fell to 0-50% and recovered).
- **Automatic**: `lab.train` writes the verdict into every run it finishes (`health.json`, before the store seals
  it); the teacher term, the rehearsal of a cache, `lab.record`, stage 2's recording and imitation, `r40_hit_data` and
  `eval-batch --teacher` refuse a flagged checkpoint unless `--allow-unhealthy-teacher` names it (the teacher term,
  the rehearsal and stage 2 an unjudged one too: no training metrics), print a line a teacher and record every
  teacher's health beside their manifests.
- **Aimless frames are one of three measures, not the only one**: they caught Aquamentus (the room is calm after the
  kill) but not Ganon (never calm while he lives: 0 frames), whose collapse the tail and success caught. On gen1 the
  judge flags exactly the two collapsed finals (Aquamentus from it684, Ganon from it727), passes their it675 / it720
  and the other twelve shipped teachers.

## 2026-12-03 — 2.0.3.0: the scouting starts; the owner's first answers

The owner, Dec 3: "We need to start working on 2.0.3.0 [...] It should make some code changes, but we should NOT
train yet." His answers to the lead's questions (`~/zelda/2.0.3.0-questions.md`):

- **The hard rule: 2.0.3.0 takes no place in the job queue until 2.0.2.0 has landed.** "Tools are fine, compiles and
  tests are fine. The training means don't walk or train until 2 is done. Hear the point and not the rule: the POINT
  is that we should be spending your thinking time and building up the code, but NOT delaying landing 2. [...] Full
  walks and training is a huge time investment and doesn't start until I say go." So: builds, suites and worktree
  setups only; no walk, exploration, recording, chain, evaluation, refit or training for 2.0.3.0. Work for 2.0.2.0
  may still use the queue. "This is STARTING the work, not COMPLETING the work": the list is not final; he adds or
  removes after 2.0.2.0 lands and he has watched its replays.
- **No red ring** (decided Nov 28). The route: the walk south for 0x47's heart container between Dungeons 8 and 9 is
  skipped ("skip the walk south for the extra heart between d8 and d9, the route lines up"), so Dungeon 9 is entered
  with 14 containers; Dungeon 9 without the ring stretch. Nothing else changes; no blue ring. The lead's reading of
  the cut-off sentence, to be confirmed with the route proposal before any walk.
- **Patra 1 (9x16) northbound** is fought or skipped by the bag: "If less than the minimum number to complete the
  game, kill; if we have them, skip."
- **The slot-1 carrier rule** covers Gibdos and Stalfos only ("Like likes don't drop items so there's nothing to
  cover").
- **A wider audit of what the network knows that a player might not**: "Yes, list, but don't act until I see it."
- **Bomb-wall fight rooms**: the agent lists the rooms of this kind for his takes; scripted demonstrations of his
  line are allowed for these rooms.
- **Training starts match real play** (all three as the lead recommended): teachers may also start from arrivals
  harvested from the previous model's whole games (real states from real play), the share a task setting, and
  segment measurements are also reported from typical whole-game arrivals; staged kills are off by default, kept
  only where a from-scratch teacher can't learn the room otherwise, with the evidence written down; the hearts and
  bombs draws are refitted from 2.0.2.0's whole games by default, a task differing only for a stated reason.
- **The observation's per-frame memory is saved in state files** (a format bump; every state is re-walked for the
  new route anyway).
- **Out:** statues as entities; the items skipped in the 2.0.2.0 discussion (beams at range, the red candle in Bubble
  rooms, memory in the network, boomerang pickups).
- **His 8x4c take**: yes, later.

## 2026-12-03 — 2.0.3.0: the route without the red ring is approved; the audit is ruled (the owner)

The owner's answers, Dec 3, to the scout's file (`~/zelda/2.0.3.0-scout.md`: the route proposal, the audit of what
the network is told that a player might not know, the open questions). Still nothing is walked or trained: builds
and tests only until 2.0.2.0 has landed and he says go.

- **The route is as read** (built on `route65`): between Dungeons 8 and 9 `d3first` crosses 0x38 W → N once (no 0x48,
  no 0x47's cave: 14 containers into Level 9), and 9x16 is one visit, W → N (9x26, 9x27, 9x17, 9x07 and the ring cellar
  are off the route). 275 steps (292); every step before 0x38 is the same step; `d2first` keeps the ring and 0x47's
  heart (its steps compare equal, `tests/fixtures/d2first_steps.json`).
- **Patra 1 (9x16): the minimum is the walls only, 4** (9x06 W, 9x20 N, 9x31 W, 9x04 W). With 3 of his own bombs or
  fewer as he enters, Link kills the Patra for the room's four; with 4 or more he passes him, and with 4 to 7 the
  Patra's bombs are left, "as long as 4 bombs is enough to complete the run" (`bomb_rules: treasure_below_rooms`
  9x16 below 4; `tests/test_game_map.py::test_d3first_plays_dungeon_9_without_the_red_ring` recounts the walls from
  the route). The decision is made on entering and holds for the visit.
- **The bomb reserve covers every wall still ahead and goes down by one as each wall is bombed**: 6 leaving 0x6d, 5 in
  9x56, 4 from 9x55 through 9x16, then the blocks' 4, 3, 2, 1, 0. "We don't have forced drops other than Patra 1, we
  can count on Patra 1 to drop bombs, otherwise has to reserve": he is the one certain refill and so the fallback
  when Link arrives short; everywhere else the walls are reserved.
- **The no-clips way keeps its shape.**
- **The audit** (23 items; Audit65's list is part (b) of the scout's file):
  - **The ringleader mark is removed** (`entity_features` `ringleader`: the monster in object slot 1 of a ringleader
    room): "we are removing the ringleader mark, that's too much hidden knowledge."
  - **A Blue Leever under ground is hidden, "zora too. He gets position when they surface."**
  - **A Red Wizzrobe's heading, speed and touch forecasts are hidden while it is not drawn.**
  - **The frame counter is replaced by the beat since a shot was seen**, but nothing changes in Ganon's room: the
    true phase stays available there (its parity with his phase time is what tells the side he jumps to).
  - **Ganon's hidden position and heading: not in 2.0.3.0.** "It's a big problem but that fight is going to be so
    annoying without it." His fight keeps the target at his true position and his heading; the findings go to the
    backlog for a later retrain.
  - **The slot-1 Gibdo or Stalfos**: as decided Nov 30. **The drop cycle behind the carrier marks: keep.** "The rest
    is as you say": every other line keeps what it has.
  - One observation schema bump covers these (11 → 12, `OLDEST_OBS_SCHEMA` 12): branches `hidden65` (the four
    observation rulings) and `carrier65` (the carrier rule).

## 2026-12-03 — A room's fight is considered when its lying treasure is not taken (route65; its review)

Built on `route65` for 9x61 on `d3first`'s plain way, recorded after FableRoute70's review: the route's other claim
("the engine needed no change", in `docs/routes/d3first.md` and the scout's file, both corrected) was wrong.

- **The change** (`crates/zelda/src/objectives.rs`, the room objective): before, any treasure lying in the room kept
  the objective from considering a fight at all. Now a lying treasure the step does not take (`treasure: skip`, or a
  map or compass) leaves the room's other reasons standing: a combat shutter, a push block that moves only once the
  room is clear, `treasure: clear`. A treasure the step takes is still the target first. 9x61's key is skipped since
  2.0.2.0 and lies there from the start, and its block to the stairs moves only once the Patra is dead: the objective
  sent Link to push the block with the Patra alive, for ever.
- **It applies on every route and step**, `d2first` included. The review counted the candidate steps (a skipped
  treasure lying while monsters live): about 29 on `d3first` and 32 on `d2first` (3x6b key and Zols, 5x47, 5x26,
  5x37, 6x68 compass and Zols, 8x4c key and Pols Voice, 9x61, 9x27 map and Patra on `d2first`, ...). Which of them
  have a combat shutter or a wanted block, and so change kind, the data alone does not tell.
- **Pinned**: `crates/zelda/tests/d9.rs` `a_skipped_key_lying_in_9_61_does_not_keep_the_plain_way_from_fighting_the_patra`
  (step 252, key lying, Patra alive: Fight).
- **Not done (the hard rule: no queue job but builds and tests until 2.0.2.0 lands)**: an objective digest over every
  walked `d2first` and `d3first` state, at ea0045af against `route65`, listing the rooms whose objective kind changes.
  It runs when 2.0.3.0 has queue time; any changed room other than 9x61 is a behaviour change to review then.

## 2026-12-04 — 2.0.3.0's change document: what goes in before the teachers train (the owner)

The owner, Dec 4: "I think we are ready to go on 2.0.3 training [...] The major timesave in the game is coming with
the red ring/heart skip, so further refining .2.0 is likely out." His answers to the lead's list (A: rewards and
objectives, B: open questions; "The rest looks good, no comments from me"). The room-by-room record is
`~/zelda/2.0.3.0-feedback.md`; the investigations' write-ups are named there.

- **Look-ahead settled when the weapon ends** (Bombs68): a weapon's look-ahead credits only its own weapon's hits;
  the 200-frame expiry no longer counts the item sub-screen (no double payment); every predicted hit that does not
  land is taken back exactly (outside the per-step cap); a bomb whose credited hit is spoiled ends net negative
  (−0.25 on top of the take-back: a spoiled bomb nets −0.50); a swing on a pending bomb's target is held until the
  blast resolves. **The wall's bomb** (the owner): "Taking back the hits in the bomb-wall case is fine, but make sure
  it's not a negative reward there. If we push enemies out of the way when bombing the wall... don't reward for that
  push, zero out both the sword swing and the bomb hit on the enemy, but link still gets a reward for hitting the
  wall. It wasn't a wasted bomb. [...] Bomb -> push enemies away -> miss = net negative. Bomb -> push enemies away ->
  hits wall = same reward for hitting the wall with a bomb with no enemies nearby. Perhaps slightly lower to
  penalize the push-away, but not negative or 0." The take-back also covers `reward.wall_bomb_kill`.
- **Carrier targets end with the step's goal** (Fort Gibdo 5x65 eastbound: only the exit once the bombs are
  taken); **no carrier targets on 6x2c's crossing**.
- **Bombs need two targets** in the NSU Room 4x31 and the Breakfast Room 4x32: BOMB as a weapon only while 2 or more
  enemies are alive (`min_enemies: 2`); in 4x31 only Vires count. The 10th-kill bomb is untouched. **No bomb-hit
  reward for Keese** in 4x31. **Both Blue Lagoons** (8x5e, 8x3e): cap 2, floor 2 (built Dec 4).
- **Bubbles**: no walking reward toward monsters while the sword is cursed.
- **Clocks**: under the clock the observation shows frozen monsters as frozen (velocities and touch forecasts zero,
  Goriyas not ready to throw, a frozen Wizzrobe's timer held); a clock planted in 5-10% of episodes in the rooms the
  route must clear. **Open, to discuss: 7x0d** (the Wallmaster room): the owner, "We need to practice with clock drops
  in that room, but the agent must be explicitly pushed away from it. IE grabbing the clock ends the room with a
  penalty. I worry this will push the agent away from other clocks in the run, as they are universally one of the
  best drops in any other room. You may want to flag that clock 'hurts to touch' and 'unkillable' from the
  sword/boomerang so it doesn't try to grab it? This warrants some discussion." **Decided the same day: "Fence it.
  But also disable the boomerang in the room (red candle is the right secondary weapon). But keep in mind being hit
  by a bubble and shoved into one, or swording it from a small distance will still pick it up, so the fence needs to
  be far enough a sword swing won't reach it. The bubble shove is fine, that's sufficiently rare that we won't bother
  with it."** While a Wallmaster is still to come, the moves that would bring Link or his sword onto a lying clock in
  7x0d are not offered and the fenced squares are obstacles in the observation; no penalty (nothing to spread to
  other clocks); BOOMERANG off in 7x0d; 7x0d joins the planted-clock share. In the Goriya scout run too.
- **7x1b's bomb floor 5** (the owner, Dec 4: "Lower 7x1b's floor to 5. Don't fight with 6+. We still need bombs
  desperately, but fighting with 6 or 7 seems wasteful"; Cycle74, `~/zelda/brainstorm-7x1a-drops.md`: at the blanket
  floor of 8, 60 of 63 runs that left 7x1a with more bombs fought 7x1b anyway): its treasure fight only with 5 or
  fewer bombs. "We'll deal with the 'not killing for bombs' after 2.0.3.0" (the backlog's "Kills timed to the drop
  cycle").
- **The walking reward in fights** (fix 7, the 7x1b finding): a true potential (balanced), everywhere. **First a
  scout run** (the owner: "I like the idea of training goriya with that change and see how it reacts before we do the
  full training run. I think we'd want to just have all of the changes in this goriya scout run"): one Goriya
  teacher by `gen2-goriya/t61e-s1`'s recipe with every change of this entry, then 1000 replays of 7x1b (the Blue
  Goriya bomb room) on it and on 2.0.2.0 from the same starts, for him to watch. Top priority; the full stage 1 waits
  for it.
- **Digdogger 7x1c, the owner's line**: exploration paths that close in and lay the bomb before the recorder;
  RECORDER held until Link is near the big Digdogger.
- **Aquamentus at 1 heart** (7x2a): the owner, "Are we over-tuning this for a rare situation? Perhaps we add a step to
  training to test whether the first teacher learns this behavior, then we decide to try to teach out of it [...]
  Or do you think we should teach low-health fighting aquamentus?" Decision deferred to the check: the Aquamentus
  teacher's health includes Boss71's 1-heart probe (`~/zelda/2.0.3.0-one-heart.md`); low-heart starts only if it hides.
- **Manhandla**: the bomb pays per hand killed.
- **B**: the share of resets drawn from real arrivals 0.5 (question 28); tracks that are no seed of the task are
  filtered out; every track is rebuilt for the new route and state format; the saved memory carries across a family
  switch inside one room; staged kills off everywhere unless a teacher fails without them (question 27); Manhandla's
  bomb draw from real arrivals (question 26).
- **The plan**: build, fable reviews, the Goriya scout run; then the walk (40 doors), the harvest and refit from
  2.0.2.0's games, every track rebuilt, stage 1 (14 teachers, arrival starts from the first training, each judged on
  whole games), stage 2, PPO arms by arm 4's recipe (the Wizzrobes first). Judged against 2.0.2.0 up to Dungeon 9's
  entrance, both completion rates, speed first. 1x53's bomb-wall fight on as arm A (his take is the reference).

## 2026-12-05 — The Goriya scout ships fix 7 everywhere (the owner)

The scout run (`gen3-goriya-scout/s1`, from `gen33` at e46a3912; `~/zelda/slices/7x1b-scout/README.md`): against
2.0.2.0 from the same 774 arrivals at 7x1b, passed 96.0% (94.8%), hearts lost 0.43 (0.65; paired −0.17), median pass
22.2 s (25.6), slowest 33.9 s (60.7), boomerang 0.29 a visit (4.98), the sword landing 25.4 of 26.3 swings; the walking
reward +0.48 a visit (2.0.2.0 under the old formula +3.81). The owner: "It's not a loss, this is actually fantastic
play. The boomerang use I saw was good, just rare. We don't walk into them, we are blocking and waiting on enemy
boomerangs appropriately. This all was a complete and total success. Ship this, entirely. Time to move on [...] this
actually gives me a ton of confidence we found the right formula here." Every change of the document stands as built
for stage 1; next, the walk, every track rebuilt, and the teachers.

## 2026-12-05 — Stage 1's open choices (the owner; check-in of Dec 5)

- **Heart values from Dungeon 8's exit on: off for stage 1** (Stage78's `--unfit-from 229`), refitted from 2.0.3.0's
  own no-ring games before the PPO stage. The owner: "Don't be afraid to use more training (or restart if you have to)
  if the model hasn't learned enough when updating the table. I know this is important because after the red ring, the
  agent fights like hearts don't matter."
- **Dungeon 9's unfitted doors: the generation's wide draw** until 2.0.3.0's own arrivals exist.
- **Ganon's own draw** (`hp [0.07, 0.6]`, no full-health starts; M23). The owner: "Gannon's fight doesn't change
  depending on the number of hearts (sword beams don't affect him), it's just how many hits link can take before dying.
  Feel free to tune this however makes sense."
- **1x53's bomb-wall fight on in stage 1** (`wall_fight_rooms`; the owner: "definitely on now, don't let teachers
  learn bad habits then try to train it out of them"). Its track was not rebuilt: stalfos-keese-gel@d3first trains
  with its curriculum off, so 1x53 has no track; instead the 14 doors from `1_43s` to Dungeon 1's exit were walked
  again with the wall first and installed (Fix81, `docs/experiments/wall-fights.md` §9, 3).
- **The Vire's and the Zol's splits priced as one kill** (the owner: "Fix it now. But a vire -> 2x keese should pay
  less than killing a vire in one bomb [...] When link has bombs and when we should use them, bombing vire shouldn't pay
  less than killing vire->2xkeese. This is because using the bomb is safer (kills outright, no keese to hunt down) and
  possibly pays drops whereas keese do not. Bombs also cost a resource though. [...] make a bomb kill of a vire roughly
  the same or slightly more value than swording it down, and the extra swings shouldn't count for extra reward. Same
  with zol/gel really, but that really only matters in the breakfast room ...which is still important. Long story
  short, make sure the price is right, and make sure Zol/Gel get the same treatment"): the split pays nothing on
  whatever step sees it; a Vire (with its Keese) and a Zol (with its Gels) is worth one price however it dies, the bomb
  kill net of the bomb's cost the same or slightly more than the sword's way.
- **"No bomb-hit reward for Keese in 4x31" under the split pricing** (the Dec 4 line above, kept by the lead on Dec 5
  after the split pricing first replaced it): in the NSU Room a Keese a bomb hurts pays nothing at all, neither
  `reward-bomb-hit` nor the split child's share (`reward-split-child`), whether the bomb's look-ahead predicted it
  (the BOMB step) or not (the step its blast lands); a swing on a Keese there still pays the child's share, and a
  bombed Keese elsewhere its share. The Vire in the same blast pays as any bomb kill (`env::critic::NO_KEESE_BOMB_PAY`).
  The split pricing's far shot pays no `reward-beam-timed` on a split or a split's child (FableFix81), so the bomb's
  outright kill of a Vire or a Zol still pays at least the shot's or the sword's way, every term summed.

## 2026-12-07 — Dungeon 9 without the red ring: the bar for 2.0.3.0 (the owner)

The owner, Dec 7: "You are allowed to workshop d9 if needed. Dropping the red ring makes d9 incredibly difficult (even
for me, a speedrunner) [...] be flexible, all up in this [...] if you have ideas to make d9 go better, you can try them
out. Perhaps don't spend an entire week here, an extra day or two experimenting is fine [...] a lot of this run is just
getting to d9 on a fast pace with a decent bomb count and high hearts [...] if we are back at the same success rate
for ENTERING d9, and we do clear the dungeon (it's not a 95%+ failure rate from entry to do d9 to win), then this is
probably good enough for 2.0.3. [...] Keep high standards for entering d9. Expect to clear the dungeon at LEAST 1 in 20
times, hopefully far more than that. Experiment if you think you have something of value. Land the whole thing without
wasting cycles if you run out of ideas...dropping the red ring and winning a few times is the minimum bar for 2.0.3.
Losing all runs and never completing is the red line. (NOT maintaining 15-22% game clearance rate). But again, don't
accept mediocrity when we can do better this round, if you have ideas or see the problem."

- **The bar:** whole games from power on reach Dungeon 9's entrance at least as often as 2.0.2.0's (480 of 1000),
  with hearts and bombs as good. Dungeon 9 from its entrance: 1 in 20 or better is acceptable, hoping for far more.
  The 15-22% whole-game rate of 2.x is not the bar.
- **Corrected the same day** (the owner): "If nothing moves D9 meaningfully AFTER TRYING and EVEN IF that is no
  clears, land the model and we will work on it. The minimum bar isn't 1 in 20, it's '(1 in 20)+ would be acceptable,
  landing the model with no wins is acceptable if there's no reasonable forward progress from simple fixes alone',
  and we'll pick it up there." So no Dungeon 9 result blocks the landing once the simple fixes have been tried.
- **Time for Dungeon 9 experiments:** a day or two, where there is an idea with a reason behind it.

## 2026-12-07 — Wallmaster gets a teacher of its own (the owner)

Stage 1's `others` teacher (`gen3-others/s1b`, 7x0d without its exploration path) still hid in 7x0d after 1,062 of
its episodes there, more than the Wallmaster-only arm B needed to learn to fight (963), while its other rooms were at
0.89-1.00: in the group, 7x0d is about 14% of each update, in B most of it. A Wallmaster-only teacher
(`gen3-wallmaster/s1`, B's setup, 1,500 iterations) fills both of the family's slots (`wallmaster@d3first` and
`wallmaster@d3first:late`, after `@others` in the team spec). The owner: "Good plan. A standalone wallmaster teacher
seems the correct thing to do. Wallmasters are sufficiently different from other enemies I'm surprised we haven't
split it before." For the next generation: Wallmaster as its own group in `triforce/groups.yaml`, as the Wizzrobes
were split out (round 40).

## 2026-12-07 — 7x0d's lessons made standing: the plan (the owner)

The standalone Wallmaster teacher kills in 7x0d (19 of 40 clears at it900) but finishes 1 (the block push W and the
stairs), and plays 1x45 like 7x0d's fight (0 of 40 crossed; `others` crosses 39 of 40). The owner: "Cleared-room path.
In fact we should probably do this every time for this room. Do the recommended for both. This leads me to think we
need to anticipate this problem in future runs and have a plan to fix them. [...] Do we need pre-staged fights to learn
from at first? What would the right long term fix be here [...] so we don't re-fight this battle every new model." On
the lead's plan: "YEs, that scope is fine, but keep a close eye on unintended consequences of this change."

- **Now (2.0.3.0):** 7x0d's only curriculum track starts at the clear (real states) and runs to the block push and the
  stairs, from now on every generation; a room-level team slot (`Slot87`) so 1x45 comes from `others` and 7x0d from
  the standalone teacher.
- **Built while stage 2 and PPO run, for the next generation's teachers, each off unless a task turns it on, each
  measured before it becomes a default:** a stuck curriculum detected by the health check (a track point that hasn't
  moved for N iterations at near-zero success) with the fall-back to the door's seeds, and the track probe's mid-track
  refusals a preflight failure to answer; phase starts from the walk (the state at each room's clear, for rooms with
  something to do after it: a block, stairs, a key, a shutter) as extra seeds; a preflight check of each room's share
  of an update's steps, flagging a room for its own group; pre-staged fights as a scaffold that fades to none by
  mid-training, per room, only where the room's own measurement shows it helps (never constant: M21); Wallmaster its
  own group in `groups.yaml`.
- **An experiment first, rewards:** a steady small cost for time in a fight room with monsters alive and no progress,
  in place of the free run-out (hiding was the cheap ending for Aquamentus and 7x0d; making it a hard failure made
  7x0d worse).
- **Unintended consequences** (the owner's warning): every piece gets an arm against its absence on the rooms it
  touches and the families beside them, judged on the full P11 read (every start, hearts, time), before it is a
  default.

## 2026-12-13 — 2.0.5.0: the no-boomerang run, its scope (the owner, Dec 8-13; the lead)

The next fresh generation after 2.0.4.0. The owner: "Don't pause for me on the next retrain, I think we've talked it
through enough" (Dec 13). In it:

- **The boomerang off**: BOOMERANG masked on every `d3first` task; Dungeon 1's boomerang never taken (the owner, Dec
  8: "a run where the only thing we do is remove the boomerang"; the item-screen trips, 1:30 of 2.0.3.0's fastest
  clean win; the pickup's removal is the entry "No boomerang means it is never picked up" below).
- **The split swing** (the owner, Dec 8 and Dec 13; `docs/split-swing-design.md`): SWORD and BEAMS with a SPLIT form,
  the turn on the frame after the first hit on the starting side or on the last frame that still hits the other side
  (11); 0.85 a side as the lead's starting price, tuned on the teachers' reads; offered wherever it works, as the
  emulator audit measured (ladders along the ladder away from its ends, cellars); `tf split-audit taken` on the
  first teachers' replays.
- **The heart price's scale for every task** (2.0.4's regressions: too cheap where survival looks safe, too steep in
  Dungeon 9's middle), and `reward.heart_value` on the overworld families (the owner, Dec 10).
- **The overworld's hit rooms**: every overworld step hit in 30% of visits or more by 2.0.4.0, ox17 and both dock warps,
  taught better play (the owner, Dec 10).
- **2.0.4's fixes carried** into the fresh tasks: 9x16's price, the 9x04 track, 6x78's `left_drop_penalty`, 6x38 in
  `tenth_off`, ox27/28 with ow-peahat, goriya's `key_waste`.
- **The process**: the health watch in every lab training, the teacher exit check after each teacher's read.

Not in it (the next run, "bombs"): bomb proximity and the spoil, Bubbles in the danger output and a touch's price
(0.15 × the room's half-heart price), Manhandla's one bomb, Dodongo, the drop cycle; the beams price (not pursued);
the 100% wiring.

## 2026-12-13 — The split swing: action schema 5, replay version 8, off by default (the owner)

The owner (Dec 8, Dec 13): melee one way, then turn so the blade sweeps the other side and the beam leaves the new way;
"be sure that the turn always happens [...] and that it was offered in the right places." docs/split-swing-design.md
holds the research, the design and the proof.

- **What:** SWORD and BEAMS take a form on the third head, `SPLIT` (action schema 5; schema 4 networks load and act
  unchanged with the switch off). A split's direction d is the side it ends on: pressed facing `opposite(d)`, turned to
  d on the frame after the first side's hit (from 5), else on 11, only while Link's use state locks him
  (`zelda::split`). Offered for a kind where its plain swing is and the turn can't move Link: not at a dungeon door's
  bound, near the laid ladder's ends or beside water where the step-ladder would be laid, in the shortcut cave, held
  or knocked back. On the ladder 2-13 pixels from its point and in cellars it is offered (the lead, Dec 13: the
  ladder's 1-2 pixel step is harmless; 12,161 of 12,164 cellar pairs worked, the other 3 the plain swing hit). Priced
  `SPLIT_SWING_SHARE` (0.85) of the plain swing's V per side hit, the second side outside the clamp; switch
  `items: {split_swing}`, off by default. Replays version 8 (META `actions.forms`). A family with the switch on
  refuses any network never trained with the split offered (`registry.check_split`, from the checkpoint's
  `split_swing` stamp): the next run is a fresh generation, nothing converted.
- **Why:** two-sided fights (the Magic Breakfast's Wizzrobes) want both sides hit in one swing; a proportional price
  makes the split worth choosing only where both sides can be hit.
- **Evidence:** the turn in every direction and case, emulator tests (`split_directions.rs`); every place class
  measured (`split_places.rs`); a counterfactual audit of 147,976 (decision, direction) pairs from six complete 2.0.4.0
  games (`tf split-audit`, docs/split-swing-design.md 5.4); the play-identity check: 32 complete games of team 2.0.4.0
  with the switch off, every input, mask, target, reward, state and chosen action identical to the reference build's.

## 2026-12-13 — A wasted key costs 5 in every task

- **What:** `reward.key_waste` (`penalty-key-wasted`) is 5.0 in `specialists/d3first/_generation.yaml`, so every
  d3first task (and every experiment overlay extending one) prices a key spent on a locked door that is not the
  route's way out at 5; goriya's own 1.5 (2.0.4.0's arm G) is gone. Goes into 2.0.5.0 before stage 1's teachers.
- **Why:** the owner (Dec 13): "Key waste should be more, it effectively is a game over for a speedrunner. Not so
  extreme that it throws off the training run". Any dungeon room can waste a key, so one rule covers every task. 5 is
  about a quarter of a death (terminal 20 plus at most 1) and about 8 half hearts in a safe dungeon at the new heart
  price: below every ordinary hit, within the range a heavy hit already reaches, so it doesn't swamp the value function.
- **Evidence:** KeyCause (`~/zelda/research/key-cause/README.md`): 2.0.4.0 lost keys at 5x66's E door (gibdo, 36 of
  44), 7x1b's N door (goriya, 7) and 3x4b's E door (zol, 1); 2.0.3.0 lost 16 at 3x4b.

## 2026-12-13 — No boomerang means it is never picked up; everything from 1x45 on rebuilt from real play (the owner)

- **What:** every route (d3first and d2first, through the shared `dungeon-1` block, and the 100% route, whose draft
  already leaves it) crosses Dungeon 1's 1:0x44 without fighting its three Red Goriyas and never takes the regular
  boomerang (the owner: "No boomerang means DONT pick it up. That room needs to bypass the goriyas and don't get the
  boomerang"; "for both 100 and any%, the regular boomerang is never touched"; the magic boomerang comes later, 100%).
  The boomerang-off B rule (`zelda::Session::set_boomerang_off`, a memory write every step) goes: nothing is ever
  held for it to move.
- **The data: rebuilt, not fixed** (the owner, the same day, after the first plan to edit the boomerang out of the
  saved states: "I think this has been bad all the way down, fruit of a poisoned tree. Keep the code, restart
  everything that from 1x45 and beyond. Let's just get it right."). Nothing after 1x44 is edited. Everything from
  1x45 on is rebuilt from real play of the new route: the walk from 1x44's entry on; 2.0.4.0's team's whole games
  from power on (the two official sets, seeds 0-999 and 1000-1999), BOOMERANG masked and the split swing off; the
  harvest from those games (`harvested/261214-gen6h`: 79,734 arrivals at 266 doors, 2.0.4's cleaning dropped 4
  candle states); `chain_hp` from those games; every d3first track for a door from
  1x45 on explored again from the new walk (the overworld's r59 teachers' and the 7x0d flush starts made again
  too); every demonstration whose states come after 1x44 recorded again. What lies before 1x45 is kept.
- **The tables** (the lead, Dec 14). `chain_hp.d3first.json` is refitted from the two new sets (352,316 arrivals at
  266 doors, none unfitted), as 2.0.4's was from its own sets. The sets won 304 and 302 of 1000, where 2.0.4.0's
  own official sets won 591 and 623. Most of the losses come before or far from Dungeon 1 (Digdogger 5x24 160 of
  the 696 losses, Manhandla, Gleeok), because masking the boomerang changes the team's play everywhere. Their hearts
  and bombs are still the new route's economy, and the reset rule's draws and full-hearts share keep good hearts in
  view. `heart_value.d3first.json` stays HeartScale's table (fitted from 2.0.4.0's own chains). It loads on the new
  route unchanged, since only 1x44's `clear` changed and its steps are the same, so no re-key was needed. It is not
  refitted: it prices every hit by survival, and a fit on a 30%-win player would price hearts by a team that loses
  at Digdogger. A comparison fit from the two new sets (not installed) differs by more than 30% at 85 of 267 steps.
  It is higher in 76, where the weaker player dies more: the overworld legs after D5 at 2-3x, D5, D7 and D9. It is
  lower in 9: D4's six are before 1x44 (a difference of data, as the fit had no D4 chains), and D9 has three. Its
  Dungeon 9 steps hold 811 visits at 9x76, falling to 606 at 9x32. The 18 segment chains were stopped: with the
  table kept, their main use was gone, the six before 1x45 measure an unchanged route, and they would have held the
  queue for most of a day.
- **The rule for such fixes** (the owner, the same day, a standing rule): "If you think there's a significant chance
  this will affect the RESULTING model (not the intermediate steps) then roll back to square one, keep everything
  before that room, rewalk and restart [...] If you think you can edit this down but the final model really wouldn't
  be any different other than random chance, then it's fine." Editing a saved state to correct what the route holds
  "doesn't count as memory editing to cheat, that's only fixing the savestates"; take the spirit of a preference, not
  its letter; talk before acting when a fix raises more problems. Here the restart was chosen: the old states held
  more than the boomerang (the Goriyas' kills and drops, about 1.5 bombs a game more at Dungeon 1's later doors, and
  148 tracks that threw the boomerang).
- **As built** (NoPickup): the step is `treasure: refuse, carriers: false, clear: false` (the default treasure rule
  would fight for a boomerang that appears on the kills; `refuse` costs its pickup should a fight make it appear; no
  Goriya is a bomb-carrier target). Its E door is open (asm: no shutter; zelda-asm docs/level-1.md), and the
  boomerang appears only when all three are dead (asm:Secret_CheckUnderworld, trigger 7). The chain record's
  `b_slot_writes` goes with the B rule (old records still read). `d3first`'s walked doors from 1:0x45 on wait for the
  walk (`entry_states.pending_walk`: a door at or after one reached through a crossing the route has changed). The
  fix tool (`python -m triforce.boomerang_fix`: the boomerang out, B by the owner's preference; `check` proves a
  snapshot holds none) exists but is not used for this data.
- **The tracks and demonstrations** (NoPickup, Dec 14), pinned as `261214-gen14` (`triforce/data_pins.yaml`), with
  demos snapshot `261214-gen10`.
  - **Kept:** gen13's 1245 tracks from before 1x44.
  - **Explored again from the new walk:** every d3first seed, variant and layout track from 1x44 on (177). The 40
    doors whose first track lost much more than gen13's (mostly where gen13 had thrown the boomerang) were searched
    again at patience 3000. The explorer's own rule (most health, then fewest steps) kept the longer search's track at
    32 of them; at 5x05e the longer search found no win. The seed tracks now lose 2.17 hearts on average against
    gen13's 1.71.
  - **Built again by the original builders:** the rule tracks, the Olive Garden fighter tracks and r59's tracks and
    demonstrations (ox17-owner, both docks, safe-5d; safe-38 and safe-55 are before 1x44 and kept). They were made on
    a tree with the new `chain_hp`, since anything drawn from the old route's table is the same poisoned tree (the lead).
  - **Phase starts:** the clear starts were made again from the composed tracks. The 7x0d flush starts come from the
    new harvest. The 6x39 game starts come from both new sets (122, against gen13's 131 from 2.0.3.0's stronger
    team).
  - **Checks:** the exact replay passes 386 of 386 curriculum tracks; the proof refuses none. None of the new tracks
    throws the boomerang; gen13 threw it in 142.
  - **The Olive Garden pair** (b0, b8) was recorded again. The fighter now counts a hit hidden by a heart picked up in
    the same decision (`r40_darknut_fighter.Tally`, as r59's `hurt` does), since the first b8 kept one such visit.
  - **The hit rule with the clock** (the owner, Dec 14: "go fix that hit counter. Otherwise we won't learn how to use
    the clock"): with the clock taken the game raises Link's invincibility timer every frame (SecondFactor), so in
    both tools a rise of the timer counts as a hit only with no clock running, and a fall of health always does. All
    eight darknut files and every r59 file and track were made again under it (`261214-gen10`). 3x59's two files keep
    their clock lines now; the r59 tracks came out byte-identical, so `261214-gen14` stands. `scripts/demo_hits.py`
    checks every file and counts the clock's rows apart.
  - **The reset rule's table** was brought onto the walk (M25 again; `r43_seeds.py walk`). The three overworld doors
    it moved had their tracks explored again on it.

## 2026-12-13 — No golden race at a landing (the owner)

- **What:** a landing no longer races the golden path (`triforce land` plays none by default; `--golden` still
  adopts one, `--golden-timeout` is gone); `best/` files the best whole run from power on alone (fewest cheated
  items, then fewest frames). The run plan's landing phase has no golden item. 2.0.4.0 was the last version raced.
- **Why:** the golden race stitched segments no game plays; the best whole run is a real game from power on.

## 2026-12-14 — Demonstrations mined from real play, beside the scripted ones (the owner)

- **What:** demonstrations come from the best real room visits of earlier versions' whole games where a room has
  enough, and from the scripted builders where it doesn't; both are built this run and compared before choosing per
  room. The first source: 2.0.4.0's team's 2,000 games on the new route (the boomerang never picked up). A durable
  visit index (`triforce.visit_index`, VisitIndex) records only the visits that pass the criteria, with each room's
  time distribution over all its visits; criteria changed means the index is rebuilt. 2.0.6 mines 2.0.4's and 2.0.5's
  games the same way.
- **The criteria** (the owner, Dec 14): no damage taken (a Bubble's touch is not damage: "we determine bubble hits
  simply by how fast or slow the room is"; a hit hidden by a heal still counts); no door unlocked that the route
  doesn't open; the route's key taken and the room cleared where the route clears it; every reachable bomb drop taken
  below 8 bombs (reach by the room's walkable distance against the drop's life); every reachable heart and every fairy
  taken below full health (a heart may be skipped when a fairy fills him); the route's exit, the route's way, nothing
  cheated, no boomerang. The clock is allowed but at most about 5% of a group's sample, with one at least where any
  exist (only 7x0d's is the route's own).
- **The sampling** (the owner): a room needs N visits; its 10th and 20th percentile cuts are taken over ALL visits'
  times through the room, hits included. N sampled from the qualifying visits under the top-10% cut if there are
  enough, else under the top-20% cut, else all of them and the gap filled by scripted or manual demonstrations.
  Within it: groups by hearts and bombs on entry, caps per game and per seed, ties by fewer waits and reversals.
- **Scripted against mined:** before choosing, every room with scripted demonstrations is compared; the owner: "I
  think what I want is to keep scripted ones which are faster than the slowest mined ones. But I want to see the
  breakdown before deciding."
- **The fresh-generation rule stands, with this carve-out** (the owner: "The rule still stands, but I'm carving this
  out due to how curated we are being"; and Dec 14: "we could presumably have generated that play without the
  network [...] The best runs of a room will look the same if a model or expert player plays them. Something that
  stalls, skips bombs, misses keys would never look like an expert player, so if we can filter those out we reduce
  model weirdness and we don't carry forward quirks"): demonstrations mined from an earlier generation's play under
  these criteria are not imitation of its networks; teachers still train from scratch.
- **The scripted builders stay** (the owner: "we still need these for when we do 100%, and have brand new rooms, we
  may just skip doing demonstrations if we beat it out").
- **Chosen for 2.0.5.0** (the owner, Dec 14, on VisitIndex's report `~/zelda/research/visit-index/README.md`):
  mined demonstrations for every room, 150 a room by the sampling rule, except ox5d (0:0x5d from N), which keeps the
  scripted r59 rule's (its line beats 141-142 of the 150 mined visits); the other scripted files are dropped for this
  run. No gap is filled (8x5e 51, 7x1a 59, 8x3e 93, 8x3c 93, 7x2a 109 qualifying visits: each room takes what it has).
  The index stays criteria v2 (a cheated bomb fails the visit); **from the next mining (2.0.6, on 2.0.4's and 2.0.5's
  games) a cheated bomb is allowed** (the owner: "No on cheated bombs for this run, it took forever to build that
  index. Yes for the next time").
- **More games to mine from** (the owner, Dec 14): the final accepted model's two whole-game sets from power on are
  2,500 games each instead of 1,000 ("ONLY for the final accepted model. This should help us get more replays to
  mine from"); candidates before the pick keep 1,000.

## 2026-12-17 — 2.0.5.0's PPO: D goes forward, D0 out; K out (the lead)

- **What:** of the two Digdogger arms, D (every arrival at 5x24, 7x1c, 7x39) goes into the union, not D0 (5x24's
  arrivals with 0-3 bombs). Arm K (darknut free) is not unioned. The owner's rules behind both: the whole game first,
  then speed; "the whole game from power on is the judge".
- **Why D over D0:** both won their target against the student (5x24 at 0-3 bombs: D +20.1 / +20.7, D0 +23.4 /
  +21.7), but D0 against its twin D was only +2.2 ± 1.2 pooled (1.8 SE, under the +2 SE rule) and its d5 from the
  fresh arrivals −3.0 ± 1.9 (−1.6 SE) on seed 2, past the twin guard (no fresh-arrival scope worse than D by more than
  1 SE). `~/zelda/research/ppo-205/README.md`.
- **Why K out:** its target, 8x3e's wrong exits down, moved 1.8% → 0.6 / 0.8% (−1.2 ± 0.5 / −1.0 ± 0.5): about a
  point of upside, against post-d8 −4.3 on seed 2, Dungeon 3 (whose Darknuts gen5's teacher plays far better than
  2.0.4's) unread, and the 5x05 half-heart guard at 15 of 16 on both seeds. Its chains were skipped.

## 2026-12-18 — A landing is measured by its two official sets alone: no 250 test, no segment chains (the owner)

- **What:** the owner: "I want you to drop the 250 runs and the 18x1000 segmented runs. With 5000 total games, you
  should be able to pull room/route statistics from those, and the extra 250 runs are not needed...you can pull the
  games and data from the 5000." A landed version's official measurement is only its two sets of whole games from
  power on, 2,500 games each, seeds 0-2499 and 2500-4999 (`triforce land replays VERSION --runs 2500`). The 250-run
  test (`scripts/full_runs.py runs250`, the landing's `--runs250`, removed) and the 18 segment chains of 1000 runs
  (`target/r56-chains/VERSION-*`) are no longer played at a landing; as with the golden race (Dec 13) their code
  stays and works (`full_runs.py runs250`, `triforce eval-batch --chains`, `land.segment_chains` for `triforce
  arrivals`), run only when asked. 2.0.5.0 is the first version landed this way.
- **What the landing reports now, all from the 5,000 games** (`triforce land products`, filed as the store's
  `replays/VERSION/stats/`): the dungeon-by-dungeon table (`dungeons.md`: each dungeon and leg, entered → finished,
  where the others end, deaths, stucks and hits per room); zelda-map's room statistics (`room-stats.json`, the map's
  default); the 250 test's record over every game (`record.json`, committed as `docs/runs250/VERSION.json` with
  `test: official-sets`: endings, triforce rates, deaths and stucks per room and step, hits and hearts per visit,
  cheated items, median frames to each triforce; no bomb metrics); the best run (fewest cheated items, then fewest
  frames: the one `best/` files), the worst and up to 3 stuck runs in different rooms (`kept/`); the speed card.
- **A dungeon's rate from whole games** is conditional on entering it, as a whole game plays it: over the games that
  reached the dungeon's entrance step, those that reached the next segment's start (Dungeon 9: won), each arriving
  with the health, items, time and frame rule its own game gave it. The segment chains' rate was over 1000 runs
  started from one saved state at the entrance, so every run arrived the same way. The new number is over fewer
  games for the later dungeons (Dungeon 9's are only the games that survived eight dungeons, about 70% of them) and
  measures the dungeon as the game reaches it; the comparison on 2.0.4.0's two 1000-game sets is in
  `docs/retrospectives/2.0.4.md` "Dungeon by dungeon".
- **Why:** 5,000 recorded games hold every room and route statistic the segment chains and the 250 test gave, from
  the play that counts (power on, whole games), with every game's replay to mine; the extra 18,250 runs a landing
  cost queue time and gave numbers from start states no game plays.

## 2026-12-18 — 2.0.5.0 is `gen5-one/u2-s1` (the lead)

- **What:** the union of goriya, Digdogger (D's pool) and the Wizzrobes freed together from n-s2 (U2), seed 1, is
  2.0.5.0. U (the same union from g-s2) lost N's Dungeon 9 (d9 from the fresh arrivals −6.3 / −6.0 against c1-768):
  G's training had drifted the held wizzrobe and U's shared steps did not relearn it. U2 failed its mirrored D9 guard
  narrowly (d9 −6.0 ± 2.3 / −5.7 ± 2.3 against n-s2) but led the whole game on both seeds (300 games on seeds
  1000-1299: 210 and 213 against c1-768's 173, n-s2 192, u-s1 201).
- **Why u2-s1 over u2-s2**, by the rule the lead set before the sets were read: wins on the seeds no arm was chosen on
  (1300-1999) decide first; within noise, the speed card decides (uncheated wins, then the median win, then wins
  inside 34:00).
  - Wins on 1300-1999: u2-s1 470, u2-s2 481 of 700, within noise (about 1.6 points, a standard error of about 2.5).
  - Uncheated wins: u2-s1 16 against 11 on 1000-1999, 10 against 5 on 1300-1999. The median win 31:43.0 against
    31:44.9. Supporting: u2-s2 had twice the 8x3e wrong-exit stalls (21 against 11).
  - u2-s2 was better, within noise, in slightly more wins (694 against 680 on 1000-1999) and the faster best runs
    (30:59.1 uncheated against 31:11.8).
- **Against the student**, fresh seeds 1000-1999: u2-s1 680 of 1000, c1-768 580 (+10.0 ± 2.2 paired), −12.6 ± 2.1 s
  on the games both won. Its landing: `docs/model-versions.md` "2.0.5.0".

## 2026-12-18 — The goal: an uncheated win under 30:00 (the owner)

- **What:** the owner: "Our new and final goal is under 30 minutes for an uncheated win." AGENTS.md "Goal". It
  replaces the #50 target of 30:45 (Dec 15), which 2.0.5.0 reached (its best uncheated win 30:43.714). The speed
  card's default thresholds are 30:00 and 30:45 (`run_stats.SPEED_THRESHOLDS`).

## 2026-12-18 — 2.0.5.1: the owner's directive ("take the time to get this one right")

- **What:** 2.0.5.1 is a fresh generation by 2.0.5.0's pipeline plus its fixes, landed without a time limit, with
  every teacher and the student held to wins and speed, and a ledger of what is settled.
- **The owner's rulings (Dec 18):**
  1. **Every network trained from scratch.** "We have to start fresh because the 2.0.5.0's models don't use split
     swings and bombs correctly [...] we are going so far as to build demonstration replays to eliminate the bad
     behavior. I don't want to poison that work starting from a model that does the wrong thing." It keeps the number
     2.0.5.1 (the owner, Dec 15: the intent of the build is unchanged; the versioning rules stand).
  2. **A teacher that isn't winning and fast is worked until it is:** "continue training or train a model for just a
     specific problem room, or free the arm when teaching the resulting model. With the resulting model you can also
     pause and find places where it's slower than 2.0.5.0 and work that issue." The yardstick is 2.0.5.0's 5,000
     official games, room by room (`~/triforce-shared/replays/2.0.5.0/`).
  3. **Wins may be traded for speed, not a run killer.** "If a model is significantly faster but occasionally loses
     more, that's a good trade. If it makes a non-difficult room where we are 98% win rate and drops it to 50%, making
     it a clear run killer, that's going to hurt our chances."
  4. **The bomb economy is fixed through play, not the route.** "The route modification WILL cost more time, and time
     is the key metric now, with wins right behind it. You can't outsmart this with another route, it's all about
     better play."
  5. **0x3f's recorder timing is taught:** a missed dock warp is a failure in ow-zora's task, with more starts on the
     dock spot across the Zora's phases (CaveEntry's proposal 2).
  6. **The Bubble touch price stays as it is** (the default 0.05; "the current model is pretty good at dodging").
  7. **The reset's bombs draw follows 2.0.5.0's real arrivals more closely.**
  8. **No time limit; check-ins once or twice a day, and a ledger.** "It would be helpful if you 'settled' some of
     the models and closed them as we go [...] Having a solid list of 'these are done, these are left and here's why
     these aren't closed yet' is super helpful." The ledger is `docs/retrospectives/2.0.6.0-ledger.md`, kept current
     by the lead and opened in every check-in.
- **The goal:** an uncheated win under 30:00 (decisions above; AGENTS.md "Goal"). 2.0.5.0's best is 30:43.714.

## 2026-12-19 — 2.0.5.1 becomes 2.0.6.0: the bomb proximity in the observation

- **What:** 2.0.5.1 is cancelled as a number; the version being built is 2.0.6.0. Its one big change is the owner's
  bomb-proximity design (backlog "Bombs spoiled by the sword in Darknut rooms: show the bomb, not the future"):
  per monster a proximity to the live bomb's blast (0 for a Darknut whose shield parries it) and the bomb's position,
  an observation change (a new observation schema), so a new GEN. Everything built for 2.0.5.1 is kept: the
  rewritten demonstrations (`261218-gen12`), the split price, the Burn Unit, the dock warps taught, the play and
  route fixes, the bombs draw, the data line, and the directive of 2026-12-18 (wins and speed, the ledger). Nothing
  else is pulled in.
- **Why:** 2.0.5.1's first teacher (Goriya) showed the rewritten demonstrations did not move the spoiled-bomb habit:
  weapon bombs spoiled 33% against 2.0.5.0's teacher's 36% (49% from real arrivals). The reward pays a spoiling
  swing as a hit at once and takes the bomb's credit back only when it settles, and the observation shows only that
  a bomb is live, not where or what it will catch; so the network cannot connect the two. The owner (Dec 19): "THe
  big change is the bomb proximity change. Note we are KEEPING all of the prework for this, but the change in the
  proximity/obs just warrants a .6 instead of .5.1"; "Keeping the rewritten replays too."
- **Ledger:** `docs/retrospectives/2.0.6.0-ledger.md` (was 2.0.5.1's).

## 2026-12-20 — 2.0.6.0: the spoiling swing charged on its own step wherever its target stands

- **Found:** the first teacher of 2.0.6.0 (`gen7-goriya/r1`) spoiled fewer weapon bombs than 2.0.5.1's without the
  proximity (35% against 49% of real arrivals) but no fewer than 2.0.5.0's (33%), and still swung at a target in the
  blast as often. The spoiling swing's total was clearly negative (`~/zelda/research/spoil-net/README.md`), but the
  code review's gate (the target inside the blast box at the swing step's start) left a target still walking into
  the box to be charged at the bomb's end, 2-5 steps later: on the swing step itself the swing was free or paid
  (2x1e +0.55 at full hearts).
- **Decided (the lead, on the owner's intent "don't spoil bombs"):** the swing step is charged for any target the
  bomb would have caught had Link waited (`change::unswung_catches`, played before the step) and misses after it;
  a target both plays miss is left to the settlement. Totals over a bomb's life are unchanged (230 of 230 plays).
  `docs/bomb-proximity.md` §8.2, §8.4, §15. Merged as r45-int `6d8a23b0`.
- **What it cost:** teachers not yet started moved to a new frozen worktree, `gen70`; `gen7-goriya` and
  `gen7-walkers` are trained again there (r2), `gen7-overworld` starts fresh as r2; Gleeok, the Patra continuation,
  Pols Voice and Lanmola (no weapon bombs) keep gen69's runs.
- **Also:** the lanes split by GPU memory (the owner, Dec 20): the heavy groups (walkers, overworld, goriya,
  wizzrobe, darknut, 8-9.5 GB) one after another, the rest in the other lane.

## 2026-12-20 — The owner's answers: the spoil charge's reading, the heart price, the early doors

- **The spoil charge** (the owner, Dec 20: "Yes, what you have is what I wanted. If we would have hit the enemy
  penalize the swing that stops it. Not whether it was within range when the bomb dropped."): the swing step is
  charged for a target the bomb would have caught had Link waited, as merged in `6d8a23b0`.
- **The heart price's survival table** (the owner: "you may change this whenever. It's likely too late for this
  training?"): yes, too late for 2.0.6.0's teachers (half trained or queued on today's table; a refit now would mean a
  third worktree and mixed tables across teachers). Stage 2 learns from teachers, not rewards, so the next place
  the price acts is PPO: the refit from 2.0.5.0's games (a hit at full hearts in Dungeons 3 and 4 from 0.7-0.9 to
  about 0.3, 74 of 94 fight rooms unchanged) is a PPO arm there, measured against the current table.
- **The 20 early doors** (the owner: "Rewalk if you think they need to be"): not for 2.0.6.0. The 20 of 74 states
  walked in November that no longer reproduce byte for byte differ only in timing and small counts that every reset
  redraws, and re-walking now would change start states under half-trained teachers. They are re-walked at the start
  of the next generation, before its preflight.

## 2026-12-20 — Room teachers for the rooms that hold a group back

- **Found** (the lead, from every teacher's training curves, `/tmp/doorcurves.py` over 2.0.5.0's teachers and
  2.0.6.0's so far): in some groups one room is still learning when the run ends while the rest settled in its first
  tenth or third, on an equal share of the episodes. Goriya's 7x1b W (the Blue Goriyas): its hits a visit fall from
  5.7 to 1.0 over all 2,564 iterations, the other 17 doors settled by about 256; the 42M steps are its.
- **Decided** (the owner, Dec 20: "From now on, let's give 7x1b it's own teacher [...] Both pass through and fight
  for bombs. It's silly to keep training the whole group for this problem"; "any future run it's own teacher"; "Yes
  split olive garden this run, and I agree with your other recommendations"):
  - **7x1b W** is a room teacher (fight and crossing) from the next generation; this generation only if neither
    goriya run holds it at 2.0.5.0's level.
  - **The Olive Garden 5x05** is a room teacher from THIS generation (darknut had not started); darknut's group
    trains without it, from a new frozen worktree.
  - **Patra** leaves the `others` group and is its own teacher from the next generation (it needed a continuation in
    2.0.5.0 and 2.0.6.0); `others` becomes Pols Voice and Lanmola.
  - Watched, not split: Zol's 3x4b S (only 2.0.6.0's walkers final), the Wizzrobes (the hard rooms are most of the
    group), Gleeok's 4x13 and Manhandla's 3x4d (two-door teachers: a split doubles their episodes at most), the
    dock warp at ox3f (2.0.6.0 adds dock starts).
- **How** (Goriya7x1b, Dec 20): a room member may sit beside its whole family in another teacher and takes its room
  from it (`lab.groups`: `Group.rooms_elsewhere`, recorded in the manifest; `lab.train --group` hands it to
  `collect.room_task`, which cuts the family's task to its other rooms: seed states and their tracks; the
  demonstrations stay the task's, as every room teacher's). The harvest now splits by room as the seed states do
  (`env::start_states::harvested_file_drawn`: a task draws the harvested arrivals of its rooms alone); on 261219-gen7h
  every other teacher draws exactly the files it drew before, and darknut's 600 5x05 arrivals (300 from E, 300 up the
  stairs) go whole to `darknut-5x05` (`tests/test_lab_groups.py`). The Olive Garden trains darknut's own task (its
  bombs from the real arrivals, `bomb_reserve: 0`); 8 games, 4,096 steps an update, 2,000 iterations, a checkpoint
  every 100, `--same-recipe-as gen5-darknut/r1` with the scale keys excepted. In gen5-darknut/r1 its fight from E won
  0.01 -> 0.94 with hits a visit 3.3 -> 1.0 over 16,524 episodes (6.1%), the other 17 doors settled by iteration
  1,089.
- **7x1b W and Patra, for the next generation** (Goriya7x1b, Dec 20): `goriya-7x1b` (`goriya@d3first[7x1b]`, beside
  `goriya`, which trains its other 17 doors) trains `experiments/r45/goriya-7x1b.yaml`: goriya's task with its seed
  state, 300 harvested arrivals (261219-gen7h) and tracks cut to 7x1b W, the generation's hearts, clips on. Its bombs:
  the route fights for the room's four with 5 or fewer and crosses with 6 or more (`treasure_below_rooms`), and real
  arrivals almost never cross (2.0.5.0's 4,133: 0 bombs 3,237, 1 145, 2 108, 3 509, 4 100, 5 15, 6 6, 7 10, 8 3; the
  300 harvested: 2 with 7), so the generation's draw crosses on 6.5% of seed resets and 0.7% of harvested ones. A
  quarter of every reset into the room holds 6-8 bombs instead (`room_bombs`, with its reasons): 27% of the resets
  cross (measured, seed and harvested), the rest fight on the real bags. Recipe: 8 games, 4,096 steps an update, 3,000
  iterations (12.3M steps, about 75,000 visits against gen7-goriya/r1's 44,509 of 7x1b), a checkpoint every 100,
  `--same-recipe-as` the last goriya run with the scale keys excepted. `patra` is a group of its own and `others` is
  Pols Voice and Lanmola.
- **Dec 21, the Olive Garden from scratch alone failed; a room teacher continues the group's network instead.**
  `gen7-darknut-5x05/5x05` (8 games, 4,096 steps an update, from scratch on 5x05 alone) learned far less per fight than
  2.0.5.0's darknut group did (0.06 against 0.78 after 1,700 fights from E), stalled in 30-45% of its fights (the
  group 7-11%, episodes 500-600 steps against 110-130) and fell from 0.32 to 0 at it550-642 (explained variance 0.80
  -> 0.50). The group learns Darknut fighting in the easier Darknut rooms and carries it into the Olive Garden; alone
  from scratch the room never gets it. So the room teacher is `gen7-darknut-5x05/c1`, loading the same generation's
  `gen7-darknut/r2` (trained without 5x05) with darknut's batch shape, on 5x05 alone. **For the next generation's
  7x1b and the Olive Garden: a hard room's teacher continues its group's network (trained without the room) rather
  than starting from scratch alone.**

## 2026-12-22 — A teacher slot can be filled from two runs, room group by room group

- **The owner** (Dec 22, on walkers' two runs): "Perhaps you should keep both the original and retrain and pull the
  best rooms from each? [...] we have them, so we could just use the best for the student, right?" Yes: the student
  copies a teacher per slot, and the team already names slots by family and by room.
- **How:** by family first, a room slot only where the difference is clear, each split confirmed on seeds that played
  no part in choosing it (six candidates over 67 doors would otherwise mostly pick luck). Walkers' r1 is about 500
  frames faster summed and spoils fewer bombs; r2 cures 3x4b S's stall.
- **Heart drops left behind are accepted for 2.0.6.0** (the owner, Dec 22: "This is fine"); the sampler fix is the
  next generation's (backlog, HeartDrops).

## 2026-12-22 — The spoil charge: what r1 against r2 did and did not test (a correction)

- **The lead's reading of Dec 22 morning was wrong.** "Trained before and after the spoil fix" compared almost
  nothing: gen69 already charged a spoiling swing on its own step when the target stood in the blast box, which is
  where the teachers swing (SpoilWhy, `~/zelda/research/spoil-why/README.md`: r1 was charged on the swing step for 81%
  of its reward-spoiled bombs, r2 for 86%; the first charged step is the same on both codes for 90-93% of bombs).
  gen70's fix added only the target still walking in. One run a code cannot say whether it helps.
- **What holds the habit:** the charge is right in size and step but rare (about 4 a 14,742-step iteration); the
  observation only partly says which swing will spoil (it is a rule for Vires and Zols, the split); stepping away
  beats the swing in 83-88% of first swings. The Vire rooms were still improving when the teachers ended.
- **The tables' "spoiled" mixed two things:** a target the sword killed first (117 of walkers r1's 278), and a bomb
  the reward charges (161). Reported apart from now on.
- **Tried next (the lead; within the owner's rule of Dec 12 that teachers may have aids and the full model is offered
  every valid play):** a teacher aid at labelling time for stage 2. The recorder zeroes, in the teacher's own
  distribution, the swings the spoil check says would spoil a live weapon bomb; the student's observation and mask
  are unchanged. Used only if the aided teachers play as well from real arrivals, and then as a second student beside
  the first, whole games deciding (BombProx).

## 2026-12-22 — A run frozen on the KL rollback is flagged and stopped (GenFixes)

- 10 updates in a row rolled back (`health.ROLLBACK_STREAK`) is `FROZEN (KL rollback)`; a checkpoint at or after the
  streak's tenth iteration is not healthy. Why 10: the longest streak is 0 or 1 in 245 of the store's 256 runs and 3-5
  in 5; the six with 10 or more froze, collapsed or lost the iterations.
- `lab.train` ends the run there (status `frozen`, exit 4, the last checkpoint before the streak named; continue with
  `--load`). `--no-frozen-stop` trains on and is not recipe. `triforce train` is unchanged. Exit 4 stays non-zero
  (the lead): a read chained `--after-ok` behind a frozen run should not read its final.
- `health.SCHEMA` 3 to 4. Verdicts judged again for an ended run are kept in `store.db`'s `derived` table, keyed by
  the run folder, its metrics' SHA-256, its checkpoints, the settings and the SHA-256 of `lab/health.py`.
- Not decided: the learning rate after a rollback. `--rollback-lr-factor` is on branch `genfixes` (`6e806808`), off
  and recipe; it is left out of 2.0.6.0's PPO worktree and merged after it is cut. No run uses it until measured.
  (Dec 24: on `main` after `v2.0.6.0`, off; its two settings are written into a recipe only when set, so an older run needs no
  `--except`.)

## 2026-12-22 — The demonstration sample is taken by strata (GenFixes; for the next generation)

- A door's visits are split by the route's objective (fight or cross) and by whether a heart or a fairy lay in reach
  while Link was hurt. N is shared as all arrivals split, and each stratum gives its own fastest.
- The share is the situation's, not what the games did in it (the lead). A stratum short of qualifying visits is
  taken whole, the rest goes to the door's others, and it is marked short. A drop Link took counts as in reach.
- No criteria version change; an older index reads its strata from the set's records.

## 2026-12-22 — Stage 1's judging is a tool, and its rules are the tool's (TeacherTools)

- `python -m triforce.lab.teacher` (docs/lab.md "Judging a teacher"). (1) A row is an episode; errors are over
  arrivals. (2) Wins are quoted as counts and a total is the exact sum of unrounded door figures. (3) The exit check
  plays both sides on one side's reset draws or refuses. (4) "Spoiled" is two columns, target killed first and
  wasted, told apart by the first touch (checked against the env's verdict on 3,179 bombs). (5) A habit is an effect
  only on three checkpoints or two seeds a run, with the checkpoint-to-checkpoint spread printed beside it.

## 2026-12-22 — The walking potential is held through a gap (the lead; PbrsFix)

- A state with no potential of its own reads as the room's last defined one, so every step pays
  γ^(f/8)·Φ(s') − Φ(s) and none is larger than a potential. Still an exact potential: the same present value as
  2.0.3.0's settlement, paid as it accrues instead of in one lump with the gap's interest (+293,031,584 on one step
  at 7x0d). Rejected: starting afresh (the Bubble's free walk), a cap (arbitrary, breaks the telescoping), paying
  nothing in a gap (a gap would cost more than waiting in the open).
- The plain sum over a long gap can pass the held potential (5.17 over 16,622 frames at 7x0d): it is the standing
  rate a WAIT beside a target has always paid, and the stalling penalty outweighs it. Kept (the lead).
- A step reward beyond 100 is refused in debug builds and the Rust suite; the trainer charts
  `charts/reward_abs_max`. Of 93,699 real steps compared, the 88,661 outside any gap pay bit for bit what they did.


## 2026-12-22 — The 100% route's standing answers (the owner, Dec 11 and Dec 15, filed late)

- **What 100% means** (Dec 11): all heart containers and Triforce pieces, the Magical Sword and Magical Boomerang,
  both bomb upgrades, the Bow and Silver Arrows, the Red Candle, the Recorder, the Letter, the Magical Rod and Book,
  the Raft and Ladder, the Red Ring, the Magical Key, the Power Bracelet. No magic shield; potions optional and not
  routed; "We never farm rupees."
- **His route** (Dec 11), verbatim in `docs/routes/hundred.md`.
- **Rupees** (Dec 15): "Add 0x28's tree. We take that one. For now we don't add the 10 rupee other ones. [...] For
  the 100% route, we rely on some rupee drops." 21 rupees of drops are needed by Level 6's Gohma.
- **The barrier** (Dec 15): the status bar's edge in ox6d, passed by a block clip, not ox6d's tree.
- **3x4b's key** (Dec 15): left on the 100% route, taken on any% ("in the 100% route we should skip the 4b key").
- **Potions** (Dec 11): no POTION action now ("only if we decide to add it later").
- **The line** (the lead, Dec 22): branch `hundred2` (`43ba9547`), carried onto r45-int's code by cherry-pick with `d3first`
  proven unchanged (275 route steps byte-identical; 40 power-on games identical run for run). It stays on its branch
  until 2.0.6.0 has landed, then becomes the next version's base. The next version is both a 100% run and an any%
  run; any% is today's `d3first` (the owner, Dec 22). The questions two routes raise:
  `~/zelda/research/hundred/TWO-ROUTES.md` §5.

## 2026-12-22 — The spoil aid, a teacher aid at recording time (BombProx; `docs/spoil-aid.md`; on `main` since Dec 24)

- **What it is:** where a teacher has a live weapon bomb, the swings that would spoil it are taken out of the
  teacher's distribution in stage 2's recordings, and not played when the teacher acts. A swing is refused when the
  bomb would end spoiled by it and a WAIT would not, or when its own step carries the reward's swing-step charge.
  The student's observation and mask are unchanged (the owner's rule of Dec 12: teachers may have aids, the full
  model is offered every valid play). Refused outright in chains and whole games.
- **Measured on the settled teachers, 300 real arrivals a door, same seeds** (swings the reward charges, plain to
  aided): 4x31 W 15 to 0, 4x12 N 16 to 0, 5x66 W 25 to 0, 5x05 E 58 to 0, 3x59 N 41 to 0, with wins, deaths, hits and
  time unchanged. A bomb's own misses (no swing involved) are untouched. Recording costs about 1.4 times plain at
  the Olive Garden.
- **How it is used:** an aided twin of the first student, identical but for its recordings (from `gen75`,
  `6d5323e0`), beside a seed-2 plain student as the measure of student-to-student spread. Whole games decide. A probe
  set on unseen seeds reads each student's probability on the refused swings. The signal is thin (about 1% of the
  Olive Garden's rows edited): a trainer flag that weights the edited rows is prepared (`stage2-weight`,
  `66c9ad0d`; on `main` since Dec 24, `--edited-weight`) and used only if the twin does not learn it.

## 2026-12-22 — The owner's answers: the stall arm, the reward shortlist, any% and 100%

- **A stall is a failure, tried as a PPO arm in 2.0.6.0** (the owner: "Yes."): goriya, wallmaster, like-like and lanmola,
  with its twin as control; whole games decide (plan item #312).
- **Three rewards from RewardHunt, for the next generation** (the owner: "Fine for these. The blocked shot could come
  down, but if there's no reason to change it... The block is super valuable, so learning it is important."):
  - ~~a wall opened with a cheated bomb pays nothing for the wall~~ **Withdrawn the same evening.** The owner: "Why does a
    wall opened with a cheated bomb not pay? No matter what, the wall has to be opened if it's on the route, so you
    should pay because its' what has to happen right?" He is right, and the lead's proposal was wrong: at the wall with
    an empty bag, opening it is the only right play, the choice that emptied the bag was made rooms earlier, and each
    room is its own episode in training, so the lost pay could teach nothing about it. The wall pays 0.75 whoever's
    bomb opens it, and stays so. What is to be looked at is upstream: the bombs that miss before Link gets there
    (backlog);
  - the long-range beam terms pay only where the room has to be fought, not in rooms the route only crosses;
  - the blocked shot stays as it is.
- **Any% and 100% are two networks** (the owner, answering `~/zelda/research/hundred/TWO-ROUTES.md` §5):
  - *Question 1:* "No, one network for any%, one for 100%."
  - *Question 2:* "Well we train them together because we'd need to land them at the same time for that version.
    Training together means we land two models at the same time, not that we have to overlap the rooms and models. We
    will overlap when the rooms have the same items, because there's no reason to train d3 separately when they have
    the exact same items, but later stages shouldn't have the wand+sword item when that never happens for any%".
    So: one version, two models landed together; a teacher is shared where both routes reach a room with the same
    items, and is each route's own where the items differ.
  - *Question 3:* "Winning then time at first. We'll eventually be time as long as we win."
  - *Question 5, the wand as an action:* "For 100% absolutely. But again, 100% is its own thing. We aren't
    \"polluting\" any% with 100%'s items, code, network shape. We are fully committed to finishing any%, then 100% will
    come along...and we wills hare what we can and nto what we can't".
- **What follows** (the lead): any% comes first and its network keeps its shape: 100%'s action kinds (the wand) and
  item inputs belong to 100%'s network alone, so the code must carry a network shape and an action set per route
  before `hundred2` is merged. A shared teacher that serves both routes has any%'s shape. `hundred2` as it stands adds a
  record field and shared code to any%'s path (proven to change no play); it is reviewed against this rule before it
  becomes anyone's base. Questions 4 and 6-11 stay open.

## 2026-12-23 — A higher Bubble price, tried once in 2.0.6.0 (the owner)

"You may try a higher bubble penalty in 2.0.6.0. Try it once, and see if it helps." His Dec 18 ruling (0.05 a touch, "the
current model is pretty good at dodging") stands for every other run. What was new: the time ledger's estimate that Bubble
touches cost a win about 18 s (17.2 a win, 9x10 6.0 s and 7x49 3.1 s first). One arm on two seeds, a third combined arm's
recipe with that price alone changed, the price set from what about 100 frames are worth in the recipe's own rewards. It
helps if touches fall and the rooms get faster on both seeds with deaths and hits no worse.

**Result (Dec 23): no, on both seeds; 0.05 stays.** At 0.20, against the same runs at 0.05, 1,500 visits a door: 7x49 touches
+0.24 ± 0.05 and +0.47 ± 0.05 a visit, hits +0.08 ± 0.03 and +0.20 ± 0.03, frames -17 ± 8 and +60 ± 9; 9x10 touches level
(+0.02, -0.07 ± 0.07), frames +12 ± 10 and +46 ± 11; seed 2 also dies more at 3x69 N and 9x04. Why touches rise with their
price isn't known. What does lower them is practice: 4.4 to about 3.2 a visit at 9x10 in every arm that trains the door.

## 2026-12-24 — 2.0.6.0's landing: which games count, and what stays out (the lead)

- **The official games** are seeds 0-2499 and 2500-4999, as the tool plays them and paired with 2.0.5.0's 5,000. **The
  headline is the second set, 2500-4999:** no candidate was trained on it or chosen by it. In the first, 0-999 gave the
  PPO its starts, 1000-1299 were the arms' first whole games and 1300-2299 chose the network.
- **The bomb rules stay as they are** (backlog, "The bomb ledger of the route": three sets of limits played with the
  student; the owner's to change).
- **Not in this landing:** the spoil aid, the weighted loss and the reward scorer (branches `spoil-aid`, `stage2-weight`,
  `reward-hunt`), and the 100% route (`hundred2`). (The first three are on `main` since Dec 24, after the tag, each off unless
  asked for, brought over by cherry-pick.)

## 2026-12-24 — 2.0.6.0 is `gen7-one/r3c1-s1` (the lead)

- **What:** `r3` (Manhandla 3x4d, Reverse C 9x10 and 3x69 given games of their own beside the base's twenty) trained to 400
  iterations, seed 1.
- **How it was picked:** nine sets of 1,000 fresh games (seeds 1300-2299) left two: `r3c1-s1`, first in wins (905), and
  `r2c2-s2`, 875 but 3.9 ± 1.3 s faster and with more clean wins. Both then played 2,000 untouched games, seeds 5000-6999, under
  a rule written before them: `r3c1-s1` if it leads in wins by more than two standard errors; otherwise `r2c2-s2`, if it is
  still faster where both won with no fewer clean wins; else `r3c1-s1`.
- **What came of it:** 1,746 won against `r2c2-s2`'s 1,777 (-1.6 ± 1.0 points), 4.1 ± 0.9 s slower where both won, clean wins 124
  against 105 (+0.9 ± 0.7 points). The first clause fails, the second fails on clean wins alone, so the last picks `r3c1-s1`.
- **How close it is:** the clean-wins clause had no margin and the gap is 1.3 standard errors. Over all 3,000 games both played
  the two are level in wins (2,651 and 2,652) and in clean wins (176 and 172), and `r2c2-s2` is about 4 s faster. The rule stands
  as written; the owner can swap them.
- **Checked before the landing:** each of the four last candidates plays the same on the landing's tree as where it was trained
  (20 whole games each, seeds 1300-1319, every decision equal).

## 2026-12-24 — The first win under 30:00 with nothing cheated

- **What:** 2.0.6.0's network, seed 6799 of the run-off: 29:58.155 on the board's clock (108,067 frames; 30:00 is 108,177), no
  cheated bomb, key or rupee, no wrong exit. The owner's goal of Dec 18.
- **What it is not:** a rate. It is one game of the 3,000 this network played before the landing, and it is outside the official
  sets (seeds 0-4999), so it is filed beside them as the version's record run and not as their best:
  `~/triforce-shared/replays/2.0.6.0/best/record-uncheated-under-30/`, and in `replays/`.

## 2026-12-24 — Finished side work lands between versions (the owner)

"I think we are going to wrap up this side work before the NEXT version, which we haven't even started, so it doesn't need to
wait on that landing. I do want you to review and make sure the result is sensical and committed/pushed in a good place."
2.0.6.0 was landed and tagged first (`v2.0.6.0`, `24848f2b`); what follows it on main is outside the version. A piece lands when the
lead has reviewed it and its suites pass; tools and options that are off by default bump nothing. First, the same day: the spoil
aid, the weighted loss, the lower learning rate after a rollback, a chain's stop at the first cheat with its room limit, the reward
scorer and the bomb read over whole games. With every option off, whole games are what they were, and so is training: `gen7-one/r3c1-s1` trained on
goriya and darknut for 3 iterations, no update rolled back, ends with the same weights at `v2.0.6.0`, on `r46-int` and on `hundred3`
(CPU; Hundred2). An earlier check of the same thing had every update rolled back, so its equal networks proved nothing. To come,
each on its own review: the disassembly's C (`asmc-4`), the 100% route (`hundred3`, which must leave any% untouched), the reward
hunt's tool.

## 2026-12-24 — "A stall is a failure" is harmless and buys nothing in PPO (the arm the owner approved Dec 22)

Four groups with a stall cutoff ending as a failure, against the same runs with the cutoff as it is, two seeds each, 100
iterations from 2.0.6.0's student. 1,500 visits a door: 9x14 and 7x28 are played the same by every run, and 7x0d's standing
still falls by 19 ± 12 frames, no more than chance; visits over a minute (about 0.5% at 7x0d, none elsewhere) and wins (-0.13 ±
0.22 points) are level. Over 600 whole games a side +2.7 ± 2.5 points; no game of any of the four ended stuck or passed 34:00. The
networks PPO starts from hardly stall any more, so there was nothing to cut. (Nine of 298 harvested 7x28 arrivals hold no food for
the Grumble, so no run can pass them: they are out of the figures; a first reading had taken them for stalls.) Not used in
PPO. It says nothing about stage 1, where a teacher from scratch still finds a stall nearly free in 29 of 34 tasks (the reward
hunt's list): that is a question for the next generation's recipe.

## 2026-12-25 — The 100% route's first part is on main, reviewed against "any% never carries 100%'s items, code or network shape" (the lead)

- **The review** (`~/zelda/research/hundred/REVIEW-ANY.md`; branch `hundred3`, tag `archive/hundred3`): network shape, schema numbers, action kinds and
  `OBS_SPEC` untouched; the wand is no action kind. Four things any% carried that were not inert engine code, and the
  ruling on each: **R1** the fourth cheated item in every record: the items a run counts are the route's own, so a
  `d3first` record, replay META and metric are the landed version's; **R2** five any% task hashes changed by two
  100% rooms in the families' files: the rooms go into the route's own task files and a test pins every `d3first`
  task; **R3** any%'s executor and attack code cut into pieces the wand shares: fine as engine code, proven, not
  argued; **R4** and the rules without a switch: a route switch for anything that could change a mask any% is
  offered (the band's MOVE rule, mode `$C`'s entry), a test from `d3first`'s walked doors for the rest.
- **Proven on the landed version, r46-int and the branch:** 40 whole games equal to the official set's in the raw
  records and in every replay stream; the reward scorer equal on 8 games, 32,159 steps; a real network's three PPO
  iterations ending on the same weights on all three trees (`gen7-one/r3c1-s1`, CPU), which also settles the six
  pieces landed on r46-int on Dec 24.
- **Left as it is:** a replay's META `tables.routes` names every route the build knows, so an any% replay names
  `hundred-a` in that list (a list of names carries nothing of 100% into play; the indexes do not move).
- **Start states:** a task that names no `state_routes` draws every namespace's states. Every `d3first` task names
  its own; the families' own files would draw `hundred_*` states as they draw `d3first`'s. A test holds the first.
- **Not in it:** the walk's 95 door states (whole, from power on): the audit reads only the families' files and calls the route's two
  own rooms' states orphans. They wait in `~/zelda/research/hundred/walk-states/` for the owner's answers on the two networks
  (`~/zelda/research/hundred/TWO-NETWORKS.md`).

## 2026-12-25 — The two networks, any% and 100%: the owner's nine answers

Asked in the check-in of Dec 25, from `~/zelda/research/hundred/TWO-NETWORKS.md`; "we are still building out the 100% code, not
training a 100% run yet".

1. **"The same items"** is the items in Link's hands at the door, "ignoring how many bombs/keys/hearts. Though do of course make sure
   the room has the same entrance from link and exit target": a teacher is shared at a route step only where the kit, the entry and
   the exit (and what the step is there for) are the same.
2. Once 100% holds something any% never does, every later room is its own teachers' (accepted).
3. A shared room uses any%'s teacher as it is (accepted).
4. **A 100% teacher starts from the settled any% teacher of the same generation:** "We may eventually need to start 100% as its own
   thing, but a version where we try this first is the right approach."
5. **The wand is extra forms of the sword swing** (both buttons; both with the split), "but the reward signal needs to be CLEAR.
   Similar to how we did the split swing, where we make SURE that spoiling a sword attack using the wand is correctly discouraged by
   ensuring the sword swing is more value there. In short, make sure every scenario is covered and that the rewards are always higher
   when we do more damage than times we would do lower damage." The scenarios: docs/split-swing-design.md §1.1-1.6 (facing up within
   about 24 pixels the rod's wind-up hits first and the blade's hit is lost; at full hearts the magic shot replaces the beam; the
   monsters the wand can't hurt; the split's two sides).
6. A 100% win holds every item, "but it should be impossible to get that far and not have all of the items": the route enforces it
   (a step whose item was not taken does not go on), and the check at the end is an assertion, not a statistic.
7. One set of 2,500 official games on unseen seeds (accepted).
8. 100%'s teachers may train beside any%'s PPO, any%'s jobs first (accepted).
9. No bar on 100%'s win rate for the landing: it lands with what it wins, said plainly (accepted).

## 2026-12-25 — A hit from range pays the damage it does, nothing more

The owner, on the 100% network's swing pay (docs/wand-swing-study.md): "No from farther should pay just the damage it inflicts. I
think we'll drop that from any% too for the next retrain." It supersedes his range rewards of round 38 for both networks from the
next generation on: a beam pays for the damage it lands, whatever the distance. 2.0.6.0's tasks stay as they are.

## 2026-12-25 — Zelda's code as generated Rust inside zcore

The owner: "I don't want to wait. I'm going to go ahead and approve the zelda-as-rust as you've suggested [...] I think especially
for the lookaheads this will be important to build." The C stays for reading ("The C was for readability for me, not as something
to run"). What is built (agent RustZelda, branch `rust-zelda`, spec `~/zelda/rust-zelda.md`): Rust generated from the original game
code with each instruction's exact timing, run by zcore wherever it can; the interpreter stays as the fallback and the judge; every
frame of every test game equal, so training and official games can both use it. No hand-written port: it would have no cycle counts
(lag frames, and so luck, depend on them) and 31,000 more lines to keep right. A senior review of the spec, of the first slice and of
the whole before it lands. ratnes itself is not adopted (`~/zelda/ratnes.md`); two checks it suggested run beside this (a published
movie on zcore, our record on another emulator: agent MovieCheck).

## 2026-12-25 — The generated engine plays by default

Built, proven and reviewed the day it was approved (agent RustZelda; the spec and its two senior reviews: `~/zelda/rust-zelda.md`).
A headless frame of recorded play costs 106,000 host instructions, 1,452,000 this morning. The lead turned it on with its landing,
not a version later: the 5,000 official games of 2.0.6.0 replay to the same machine, 54 of them compared whole at every frame, and
what no recording ever ran (165 of 4,309 units) is held by drawn states around every unit. The interpreter stays, one switch away.
Beside it: ratnes is not adopted (`~/zelda/banked-bench.md`: its simulator is x27 but misses lag frames); a published movie and our
record were played across emulators (`~/zelda/movie-check.md`) with no fault found in zcore.

## 2026-12-25 — zcore and the TetaNES fork are kept in step

The owner: "I'd like matching code in tetanes and this project, more or less. Ours is trimmed down, and even if it doesn't matter to
zelda it would be good to just not have too much code drift between parts that are still overlapping." The rule: a correctness fix in
a part both still have (CPU, PPU, bus, DMA, APU timing, MMC1, controllers) goes to both, each with its test; what we deleted, our speed
work and the generated code stay here, TetaNES's features and its FCEUmm flag stay there. First use: the PPU address `v` kept to 15
bits (`Scroll::increment`), found by the Contra project.

## 2026-12-25 — The lean PPO update is the default

FastUpdate's gate asked for deaths and hits within two standard errors at every door. Deaths passed; hits differ at four of ten
doors, three with fewer and 7x1a with more (0.35 and 0.33 a visit against 0.31 and 0.32), so the rule as written was missed. The lead
turned it on all the same: the gradient is the same to 2.5e-15, the rule counted rooms and not trainings (the two old twins fail it
against each other), and the signs point both ways. 7x1a is read again with the drops arm. Two planners who didn't see each other's
work wrote the plan (`~/zelda/fast-update.md` section 10): they agreed on every large gain.

## 2026-12-25 — Two planners: fable's plan beside our own agent's

The first trial, on the lean PPO update (`~/zelda/fast-update.md` section 10, fable's plan `~/zelda/research/fast-update/fable-plan.md`,
the measurements both worked from `~/zelda/research/fast-update/measurements.md`). The owner asked for it and asked that the result be
kept: it will come up again.

| | Fable | Our agent |
|---|---|---|
| Time | 12 minutes, ran nothing | about 2 hours, the measuring and trials included |
| The large gains (rehearsal on the card, no weight-0 teacher, one upload, each grid once, Link's token only) | all | all |
| Found alone | the OpenMP helpers (27-30 CPU-seconds an iteration), the hit head read twice, the log on the learner's path, deterministic kernels in production: four things in the agent's own measurements, all right once built | the trials that dropped two small gains and bfloat16 (6.7% off), the 64-bit proof, unmeasured networks left alone |
| Forecast of 20 minibatches alone (built: 1.7 s for 19) | 1.6 s | 1.2 to 1.5 s |

Both together were better than either. As a reviewer the same day fable read five pieces of work (the wand's design and its code, the
generated engine's spec, slice and whole) in 10 to 15 minutes each; every one had real faults to fix, none was sent back. The working
rule is in AGENTS.md, "A big project gets two independent plans".

## 2026-12-25 — Where the evidence doesn't decide, zcore follows Mesen

The owner: "If we really cannot determine it, then use Mesen's behavior and NOT ours. Mesen is the accepted emulator for zelda
speedrunning, so whether it's literally actually truly accurate or not, we will default to mesen's emulation as a tiebreaker. If you
can find real evidence [...] that mesen is wrong, I'd accept a mesen difference." Real evidence: a test ROM verified on consoles, the
chips' netlists, a console's measurement; not opinion, not another emulator. It covers the power-on phase too. The first question is
why our record needs one empty line on Mesen 2.1.1 (`~/zelda/movie-check.md`; agent MovieCheck, with a second plan by fable). What
changes how games play lands with the version that remakes the start states; old replays keep the old timing.

## 2026-12-25 — The rod and the book are inputs of the next version's 100% network

The owner: "make sure that the rod + fire (ie has the book) is part of the observation for the next version, because if it doesn't have
that it won't learn properly." The `link` block holds `rod` and `book` today; agent SwingStudy proves they are filled and trained, and
adds what else the choice needs (a standing fire and its time, the magic shot in flight, that both buttons would light a fire).

## 2026-12-25 — Going on without the owner tonight

"If something is close enough to what we talk about just do it (we will discuss later), if something is blockingly different/off the
rails compared to what we talked about THEN wait for me." The if-this-then-that tables are in the check-in of the evening
(`target/owner-review/CHECKIN.md`, sections 3 to 5). In short, for Mesen: a START value follows Mesen's in every case, the evidence
written down (the lead's default; the owner may overrule until the next version trains); a RULE follows a console-verified test, else
Mesen's. What waits for him: his route, items and bomb rules; a version landing; the first long trainings of the next version; a
replay that would stop playing; an any% change nobody can explain; anything that leaves this computer beyond our repository.

## 2026-12-25 — The owner's answers of the evening: bombs lying in the room, ox1e, 2.0.6.1, Mesen

Asked in the check-in (sections 3 to 6).

1. **A bomb drop is picked up, live Goriyas or not.** On the five clips (1x44, 1x23, 7x1a, 7x1c, 7x29; 0 to 2 bombs in hand): "yes no
   question" for every one; 7x29 at 0 bombs "even with low health [...] Even if I had half a heart, you HAVE to pick that up with 0
   bombs." In general: "I would turn to pick up bombs unless 1. The bomb drop is a result of a sword or wand shot that's *literally*
   across the room. Most kills with bombs or up close are always either yes or maybe [...] never a 'no'. 2. If I happen to be a bit out of
   position [...] Less than 6 I'm ALWAYS headed back to pick it up, 6 I'm PROBABLY headed back, 7 PROBABLY not. Not hard rules." At 6 it
   also depends on health and whether the dungeon can still be finished. "I'll stress these aren't ABSOLUTE rules." So: 0 to 5 in hand,
   go back, and a heart is a fair price; 6 a lean, 7 leave it; a drop from a shot across the room may lie.
2. **Route: ox1e from W to E.** "Link doesn't screen wrap. That doesn't waste more than a second but may lead to more tektite hits [...] He
   should screen wrap to the W wall, walk north until his head touches the rocks (IE could still walk half a tile higher, but doesn't)
   then go E. It's odd he didn't learn to screen wrap this time." More may follow from another look at the 29:58; routing is minor now.
3. **2.0.6.1 may land without him, this time only:** "I'm trying to burn through tokens right now, so go ahead this time. We can always do
   .2 if we have to." The rule that a version landing is his word stands.
4. **Mesen's start value wins:** "I want the inputs to perfectly replay on mesen if possible."
5. **If 2.0.6.0 wins clearly less on the new timing:** investigate at once, wait for him only before going on.
6. **100%'s bomb numbers with a bag of 12 and 16 are the lead's to set:** what the route needs ahead decides; "do something sensible without
   my input and we'll see how it plays out."
7. **What leaves this computer:** this repository, and the DarkAutumn fork of TetaNES. No push, pull request or comment anywhere else.
8. An any% change nobody can explain waits for him, but chance is an explanation, and there are ways to see whether it is one.

## 2026-12-26 — The console's timing, version 2: what it is and one place where Mesen fails a console's test

2.0.6.0 won 882 of 1,000 on V2 and 880 on V1 with the same seeds, the same median, the same rooms lost: another cut of the deck, as
expected. V2 starts as Mesen 2.2.1 starts and is the next version's timing; everything up to then, and every old replay, stays V1.
**`$4010` written in the cycle the sample timer reloads:** a console-verified test says the console does otherwise than Mesen (2.2.1 and
master fail it). It comes up in 242 of 300 games. V2 keeps MESEN's behaviour: the owner wants "the inputs to perfectly replay on mesen if
possible", and with the console's rule 150 of 264 won games would no longer reach Zelda there as plain movies. One named switch
(`Dmc::RELOAD_TAKES_NEW_RATE`); the note for Mesen's authors is written and not sent. The owner may overrule until the version trains.

## 2026-12-26 — The bomb-drop rule is accepted: 2.0.6.1 (the owner, overruling the lead's bar)

"That's a success. We maintained or slightly improved everything. [...] if we aren't losing more and we have less cheated bombs, and it's the right
behavior, why wouldn't we accept it?" Two networks, 1,000 games each against 2.0.6.0 on the same seeds: clean wins 74 and 80 (60), wins 868 and 879
(883), granted bombs 3.46 and 3.45 a game (4.07), 90% of the drops taken in 7x1a and 7x29 (8 to 10%). The lead had asked for clean wins up by two
standard errors (+1.7 ± 1.0 in 100) and had not landed it. What holds from now on: a change that makes him play the way the owner asked for is
accepted when it does that and nothing gets clearly worse; it doesn't also have to prove a gain. Network drops-l2-s2, with ox1e's wrap.

## 2026-12-26 — ox31's screen wrap, N to E, on `d3first` (the owner: "Yes.")

On the condition the lead put to him: 1,000 whole games as ox1e had, first. If he takes it untrained it goes in the version after 2.0.6.1, else into
the next version's practice.

## 2026-12-26 — `d3first`'s route is settled for the next version (the owner: "No changes, things are settled.")

Changes in: the screen wraps at ox1e (2.0.6.1) and ox31 (if its test passes). The new walks may start once both are fixed and the new timing is on main.

## 2026-12-26 — The next version learns from 2.0.6.1's games and is measured against it (the owner asked why from 2.0.6.0)

The plan was written before 2.0.6.1 existed. Its official 5,000 games give the arrivals, tables and demonstrations.

## 2026-12-26 — The next version is 2.1.0.0; before it, less open work and one more look at speed (the owner)

"This will be 2.1.0.0 not 2.0.7.0. Adding 100% route is a major change." Before any long training: "quiesce down the work to a managable bit first", then
one more round of optimisation: measure what is still the bottleneck in running games, and whether any other part of the game is worth turning into Rust
instead of emulating it. It needn't be long, and "nothing worthwhile" is an answer; 10 to 25% would be "unexpected but incredible". Then his go.

## 2026-12-26 — No weapon bombs in the Blue Lagoons (2.0.6.1); 8x3f stays as it is

The owner's question of Dec 25 (docs/owner/route-notes-261225.md): are the bombs in Blue Lagoon 1 and 2 worth fighting 8x3f for? Measured
with 2.0.6.0's network from its own arrivals at 8x5e, played to the end of the game, 1,600 games each way, paired by seed:

| Against today | A win | Won, in 100 | Bombs cheated a game |
|---|---|---|---|
| no weapon bombs in 8x5e and 8x3e | 2.0 ± 0.5 s faster | +1.3 ± 0.6 | +0.02 ± 0.02 |
| and 8x3f fought at 6 bombs or fewer, not 7 | 3.0 ± 0.4 s faster | +0.9 ± 0.6 | +0.04 ± 0.02 |

The bombs save 1.2 s in the two rooms and cost more afterwards: with them kept, Patra 1 is fought in 15% of the games instead of 33%, and
that fight takes 13 s. The wins are the wrong exit of 8x3e, which needs the hole of his own bomb.

1. **No weapon bombs in the Blue Lagoons:** "Yes turn it on." It supersedes his two a room of Dec 4. In force from 2.0.6.1, whose
   networks were trained with two; the 10th kill's bomb stays.
2. **8x3f is still fought at 7 or fewer:** "Leave it."
3. **`hundred` has the same rule** (the lead): it plays by `d3first`'s bomb rules (Dec 25), and its bombs are the scarcer ones.

## 2026-12-26 — Go for 2.1.0.0, the long training included (the owner)

"You have a go for all of that. Including starting the long training. You can pause before the long training and ask if something comes up that I
should respond to, but if all goes well with this prep work, just go." The plan: `~/zelda/next-version.md` (learns from 2.0.6.1's games, measured against
2.0.6.1). Order: 2.0.6.1 and the speed work land; the learning trials (the 9x10 planner student, the hit aid's); the second timing, both walks, the data,
the 100% relay; then the training. Three or four agents at a time. He says when it lands.
1. **Two additions from the backlog** ("Yep"): a stall costs the teachers from scratch (standing still for ever is nearly free in 29 of 34 tasks); the
   planner is aimed at 3x4d and 4x13 (75 and 74 of 2.0.6.1's 542 lost games) if the 9x10 trial works.
2. **Waiting:** kills counted toward a bomb drop, a path distance beyond 32 tiles: both change what the network sees, and its inputs stay 2.0.6.1's so that
   the two can be compared. Ganon has been hidden since 2.0.4.0 but for his room's frame counter.
3. **The Contra project shares the machine again:** slow trainings are not looked into until the owner says Contra is finished.
4. The graphics card's link stays at 2 lanes for now ("We'll just ignore it for now").

## 2026-12-26 — TF32 goes off everywhere, with the switch to the second timing (the owner)

He doesn't like rough math at inference and asked what it costs to turn it off "so we don't forget again". Measured on 2.0.6.1's network against 64-bit math:
by PyTorch's default (`torch.backends.cudnn.allow_tf32`) cuDNN computes the second and third tile convolutions in TF32 at every batch size to 64 (errors of
1e-3; 2e-6 without it), and changes method at the largest sizes, which is what made 36 of 500 games differ. Off, every size agrees and the three layers take
0.23 to 0.25 ms a batch against 0.27 to 0.31: **no cost in speed.** The one cost: his choice changes where two moves are nearly tied, so games played before
can't be used to prove code played after. So it goes off for play together with `zcore::Timing::V2`, which changes every game anyway, with a test that fails
if it is on; the cap of 64 rows a batch may go then.
**In training too** (the owner: "if it doesn't cost anything why leave it for training?"): our three tile layers forward and backward take 2.95 ms against
4.92 at 1,024 rows and 10.8 against 18.9 at 4,096 (`~/zelda/research/speed-pass/`). PyTorch allows it for convolutions by default; nobody had chosen it.

## 2026-12-26 — One job queue: a priority number, the load and the card's memory (the owner's design)

His: every job says how much graphics memory it needs and the queue passes over what doesn't fit; then the priority number (0 "we need this immediately",
1 today's express, builds and tests, 2 normal, 3 and up "get to it when you get to it"), which replaces the express, regular, spare and tools queues and the
training limit; slots that open by load average; 19 GB of the card for our jobs. The lead's: the loads (regular 2, 3, 4 under 50, 35, 20; a second fast slot
under 45), because today's Goriya twins ran at 2,900 steps a second each at loads of 29 to 51; a training holds itself to its memory instead of being killed;
a smaller job passes a big one only if it ends before the big one could start; CPU shares by cgroup weight (50, 30, 10, 1 against his programs' 100), since
nice does nothing between groups. `--after` means only "I need that job's result". Cutover without backward compatibility: every agent takes the change in,
cancels its waiting jobs and queues them anew; what runs drains. Built by agent QueueThree, reviewed by fable, in force before 2.1.0.0's long training.
The last 14 days played through the rules showed the jobs of priority 2 waiting four times as long as in the lanes, three quarters of it for the third and
fourth regular slot; the owner left the loads to the lead, who took 50, 45, 35 and a start every 20 seconds (`docs/job-queue.md` "Measured").

**The shares were changed before it went in** (the lead, on QueueThree's measurements). Jobs below every program would have starved the trainings: the programs
at 100 are also what agents run in their terminals. The full-size Goriya teacher beside a program that wants the same 8 processors, seconds a round:

| Its weight | 100, nothing beside | 100 | 50 | 30 | 10 |
|---|---|---|---|---|---|
| Seconds a round | 6.7 | 7.4 | 11.5 | 17 | not one in 200 s |

A program of 60 frames a second beside four jobs that want its processors, 99 of 100 frames done within (a frame has 16.7 ms):

| Jobs at / the program at | 10 / 100 | 30 / 100 | 50 / 100 | 100 / 100 | 100 / 1000 |
|---|---|---|---|---|---|
| | 9.8 ms | 11.8 ms | 15.7 ms | 126 ms | 15.9 ms |

So: jobs 100, 100, 100 and 10, nothing of ours above the owner's own programs, and his players and the training GUI raise themselves to 1000 when they start.
Until then every job had 100: the `CPUWeight=10` that docs/reward-play.md named was never in the code.

## 2026-12-26 — The 100% route played from power on, and three of its rules (the lead's; `~/zelda/research/next-version/relay/whole.md`)

2.0.6.1's repaired network played `hundred` as a relay from power on to Zelda (each leg from real arrivals; ox1e, ox7b, ox6d with the planner, ox52 with
evenly drawn choices): 597 of 1,000 finish the last leg, Ganon in all of them. 303 of its steps pass at 98% or better or share any%'s teacher; 37 need their
own training, mostly any%'s habits (ox1e W, 2x4e N) and Dungeon 8's 8x1e. Its arrivals are 100%'s start table.
1. **ox0f passed without its rupees ends the game** by name, as an item left out does (before, he went in and out of the candle shop until he was stuck).
2. **The whistle's target is the nearest place where the recorder can be played**, on `hundred` only (ox52 from N: 0 of 1,000 before, 60 of 60 after).
3. **Pay by damage only from the rod on** (`swing_damage_with_rod`, `hundred` only). Trial T6, goriya with the wooden sword on any%: more hits in both seeds
   (+0.48, +0.28 a round of its 18 doors), wins and time without a common sign. So any% keeps the settled pay; with the rod in hand he chooses between weapons
   and the pay has something to say. A trial of four short trainings at Dungeon 7's Goriya doors settles it before 100%'s teachers train.

## 2026-12-26 — The planner's choices are not learned: 9x10's teaching trial failed (`~/zelda/reverse-c-trial.md`)

300 visits of 9x10, a planner's choices as labels (it plays the room in 18.2 s with 0.18 hits), four twins of a student on two seeds each, judged on 32
unused arrivals. The taught student was **1.66 ± 0.35 s slower** than the plain one and hit more (1.68 against 1.39). In the fight it matched the planner in
4% of the unseen decisions where he left the student's move; with the room clear in 75%: it took over the push from the east (74% of visits, 3% before), not
the fighting. So: no planner's labels in 2.1.0.0's data, and none recorded for 3x4d and 4x13. The push from the east is taught in Wizzrobe's own training
(its starts and objective, already in the tasks). Touches of the Bubbles fell only with labels that refuse a touch (0.34 ± 0.13 a visit), which is the hit
aid's way; its trial goes on. Not known: whether near-equal moves, hidden memory or too few visits are the cause.

## 2026-12-26 — Students learn from teachers that get hit less: on in 2.1.0.0's recording (`~/zelda/research/hit-aid/t2/README.md`)

The hit aid (it refuses a teacher's move that costs a hit in copies of the game, and teaches a clean one in its place) while the demonstrations of twelve
keys are recorded. Two students a side, 30 doors, 300 unseen arrivals each, 16,800 visits a side: hits **-13.9 ± 1.2%** (the rule asked for 10), Bubble
touches -22.6%, hearts lost -11.8%, wins +0.02 ± 0.06 points, time -0.09 ± 0.24%; each aided student beats each plain one. So 2.1.0.0's any% recording runs
with `--hit-aid --hit-aid-plain 7x0d 7x2a --hit-aid-sure-plain 1x35 6x3a 6x58 8x5e 9x04 5x04c 9x4fc` for those keys; the room lists are checked again on the
new teachers. It costs about 0.7 hours. It is a teacher's aid alone: nothing of it acts when the network plays.

## 2026-12-26 — 100% trains on the settled pay, the wand too: trial T7 (the lead's; `~/zelda/research/next-version/t7`)

Its rule 3 of the relay's entry above ("pay by damage only from the rod on") is taken back. T7: 100%'s Goriyas at Level 7's 14 doors, magic sword and rod in
hand, 300 rounds on from 2.0.6.0's Goriya teacher, hearts at the flat price, two seeds, 12,600 visits each from the relay's arrivals.

| Damage less settled, over the 14 doors | Seed 4101 | Seed 4102 |
|---|---:|---:|
| Wins, points summed | +0.1 ± 0.2 | -0.2 ± 0.2 |
| Hits | +0.12 ± 0.07 | +0.12 ± 0.07 |
| Hits at 7x1b | +0.17 ± 0.04 | +0.39 ± 0.04 |
| Hearts | -0.19 ± 0.11 | +0.46 ± 0.10 |
| Frames | +228 ± 13 | +282 ± 12 |

- **By the trial's own rule the damage pay would have stayed** (hits not worse by 2 SE in both seeds, no door's wins by 2.5 SE); the rule had not asked about
  time. Wins are level and the owner judges by wins, then time: 4 to 5 seconds slower in both seeds, at two doors. At 7x49 he throws 3.1 and 2.1 bombs
  instead of 0.9 and 0.7, before the walls that need them; at 7x1a, a clip room, he swings the wand (about 80 frames) where the sword does (15).
- The settled arm swings the wand where it pays, six times a visit at 7x49. So a task may offer the wand on the settled pay; the damage pay stays in the
  code, off everywhere.
- Two seeds, Goriyas only: Darknuts and Wizzrobes were not tried.
- **Hearts on `hundred`:** 1.0 each, lost, gained or carried out (`heart_value.hundred.json`; the lead, Dec 27, after a review: the first table charged a hit 0.6 and
  paid nothing for a heart won back or carried out), until its own network has games to fit a table from; for the Gohmas too, whose any%
  task prices none: 8x1e costs 3.5 hearts, for want of which the rooms behind it are lost. Watched at 100 and 300 rounds: that he still shoots.

## 2026-12-27 — 100%'s teachers start from this version's one any% network, and play the shared steps too (the owner)

"Yes to both. This is our first attempt so whatever seems sensible is fine and we'll refine from there." Two of his answers of Dec 25 change:
1. Answer 4 (each from the settled any% teacher of its group): a group's teacher has seen its own rooms alone and fails where any% never goes (four training
   rounds from gen7's, a measurement: 8x1e S 0% against 71%, 8x7d 0% against 91%, 8x2e N 10% against 98%, 5x24 44% against 87%). They start from 2.1.0.0's
   own one any% network, never from an earlier generation's.
2. Answer 3 (a shared room uses any%'s teacher as it is): 100%'s teacher plays the 45 shared steps, if it is not behind any%'s there in wins or time by 2 SE.
For the 100% route's first attempt the lead decides what is sensible; it is refined from there.

## 2026-12-28 — Any%'s pick for 2.1.0.0, and the rules it was made by (the lead's, but for the first)

1. **No hurry** (the owner, Dec 27, with another project on the machine): "Stop trying to rush. Just let the cpu queue play out." So the big training ran 800
   rounds in place of 400, and teachers trained longer. Longer training paid: the checkpoints that came through were at 600 and 800 rounds.
2. **The pick: `gen8-one/b-s3`, round 600.** One recipe-B seed of four seeds, two of each recipe. 2,000 whole games on seeds 53000-54999 beside 2.0.6.1 on the same
   seeds: 90.8% won against 89.2%, 39.7 ± 0.8 s faster where both won, 42 clean wins under 30:00 against none.
3. **The official games are played once, by the code that ships.** About half had played on seeds 60000-64999 when rules were still being mended; they were
   set aside unread and played again at the end.
4. **Three rules were mended after the pick's games,** none a mask that steers him and none that cuts a running action short: a ladder clip in the
   overworld ends on the screen (ox5f, ox4f); the dock warp at ox3f is exact to the frame after a hit; in 7x0d, Link under the clock with a hand still
   alive is sent out by the way he came in and back in again, since no hand can come out then.
5. **The bar for a teacher trained longer:** over all its doors none of wins, time and hits worse by 2 SE and one of them better by 2 SE; no single door losing
   wins by 2.5 SE. Patra's failed the first wording (each door by itself) and passed this one: the bar was changed after a result was read. Those teachers are not in
   2.1.0.0's network.
6. **A way out taught as a success teaches the way in.** 7x0d's teacher, trained from states under the clock, left the room 2,050 times of 2,050 at round 600, and took the
   clock too early 9.2 times in 1,000 visits against 4.0. Round 400 leaves as well and takes it 4.0 times. Counted because a review had foreseen it.

## 2026-12-28 — 2.1.0.0 lands with what exists; the rest is 2.1.0.1's (the owner)

"I want to wind this down. Not in terms of rushing, but no more extra training. I have another higher priority project I need to get done this week, so we are going to
land this version, whatever the state, even if 100% doesn't beat gannon. I want to do the minimum left to land this project, and we are committing that
anything we would have done will go into a .1 so nothing will really be lost."

- **Any%** is the pick above. The second student (its teachers alone won 89.1% of 1,000 whole games, before any PPO; its first copy 85.5% of 400) stops before its second copy.
- **100%** is one network copied from its twenty teachers, corrected once, with no PPO of its own. Three teachers' second tries were stopped, and the student any% started from
  plays Stalfos and Like Like, where the walkers' teacher had lost 3x4a.
- **Where each stopped,** with the next command: the top of `~/zelda/research/handoff/Tasks210.md` (any%) and `Relay210.md` (100%). The trees `gen86` and `gen87` and the
  team `gen8-teachers-2` stay for it.
- **Old worktrees go** (the owner, the same night: "worktrees for old stuff need to be cleaned up"): 46 of them, their data to `/backup/triforce/worktree-data/` first.

## 2026-12-29 — 2.1.0.0 landed; only `main` and `video` stay (the owner)

"Land it. There shouldn't be any worktrees or branches left other than `video`." Landed as `v2.1.0.0`: any% `gen8-one/b-s3-it000600` (4,529 of 5,000), 100% `gen8-hundred-one/c1-768`
(2,097 of 2,500). Every other worktree and branch is removed, their data and one bundle of all branches in `/backup/triforce` first. `rattle-nes/triforce` is his other project's: "don't touch
rattle's triforce". `v1-original-design` and `v2-stable-retro` stay on GitHub: the README links them as the project's first two versions.

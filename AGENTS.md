# Agent instructions (triforce)

Read this first, then `README.md` (setup, commands), `docs/architecture.md` (modules), the record of the version in work
(`docs/retrospectives/`: its ledger while it trains, its retrospective once it has landed; the round documents
`docs/experiments/round*.md` end with round 41 and 2.0.2.0) and `docs/experiments/backlog.md` (the long-term plan since
Nov 21: the program, the experiment queue, what to try next, in order; everything before that is in
`docs/experiments/backlog.old.md`, called `todo.md` before Nov 8: a "backlog" section named in an older document is
there).

What came before today, block by block and round by round, is in `docs/history.md`, with the long form of every bullet
shortened here: a bullet ending `[+]` kept its rules and the owner's words and lost detail, which is in
`docs/history.md` as it stood on Dec 22 (part 2, under the same title; part 1 for a bullet from an older block). The
old words of the rules reworded on Dec 22 are its part 3.

## Where things stand (Dec 24)

Written at 2.0.6.0's landing. When this block is replaced, move it whole to the top of `docs/history.md`.

- **The best model is 2.0.6.0, landed Dec 24** (tag `v2.0.6.0`; `docs/model-versions.md` "2.0.6.0" and
  `docs/retrospectives/2.0.6.md`; its ledger, `docs/retrospectives/2.0.6.0-ledger.md`): the sixth fresh generation's
  one network, `gen7-one/r3c1-s1`, the store's current team. The bomb proximity in the observation (observation
  schema 14, the only one this code reads; `docs/bomb-proximity.md`); action schema 5 and replay version 8 as before.
  The whole game from power on, two official sets of 2,500: **4,400 of 5,000 (88.0%)**; the headline is the second, seeds
  2500-4999, which no candidate was trained on or chosen by: **2,200 of 2,500** (2.0.5.0 1,615). The first, 2,200 too
  (1,718), holds the seeds that gave the training its starts (0-999) and that the network was chosen on (1300-2299). The
  median win 31:06.1; 264 uncheated wins, the best 30:21.0 (seed 4603). Its lost games end at 8x3e (96, 91 of them by the
  wrong door into 8x2e), Manhandla 3x4d (89), Gleeok's 4x13 (68, more than 2.0.5.0's 31), 9x30 (35), 9x04 (27), 9x10 (24).
  **The record run is the first uncheated win under 30:00: 29:58.155**, seed 6799, from the run-off that picked the
  network (seeds 5000-6999), outside the official sets (`replays/`, and the store's `best/record-uncheated-under-30/`).
  The pick was close: `gen7-one/r2c2-s2` is level over 3,000 games and about 4 s faster (decisions 2026-12-24).
- **Branches.** `main` holds everything of `r45-int` up to the landing. `land-206` is the landing's reference: `r45-int`
  with main's own commits since Dec 18 brought in. The integration branch is `r46-int`, cut from `main` after the
  landing. Main got the landing as themed commits, so its history shares none with `r45-int`: a branch cut from
  `r45-int` or a frozen worktree is never merged, its work comes over by cherry-pick or by paths.
- **The frozen worktrees of 2.0.6.0:** `../triforce-gen69` (`af6c8e7d`), `gen70` (`6d8a23b0`) and `gen71` (`74b0651f`)
  trained the teachers, `gen72` (`6daafebb`) the student, `gen73` (`1e7dbd40`) the PPO networks; the official sets were
  played from `../triforce-land-206`. 2.0.6.0 is played from main. 2.0.5.0 is played from a worktree at `v2.0.5.0`
  (`--team 2.0.5.0`).
- **What main no longer plays:** every network of observation schema 13 or older (2.0.5.0 and before); every older
  replay still verifies and plays.
- **The store team** `2.0.6.0` is 2.0.2.0's team with the one network in every `d3first` slot, the room slots included
  (Wallmaster's two, the Olive Garden, 7x1b); the default slots keep the old `d2first` networks. The teachers are
  `gen7-teachers`.
- **For the next generation, built and not used in 2.0.6.0:** 7x1b W and Patra as teachers of their own (`groups.yaml`);
  the demonstration sample by strata; the 7x0d teacher on the walking potential that is held through a gap. On
  `main` since Dec 24, after the tag (so not in `v2.0.6.0`), each off unless asked for: the spoil aid (`docs/spoil-aid.md`, `--spoil-aid`) and the
  weighted loss (`--edited-weight`), the lower learning rate after a rollback (`--rollback-lr-factor`), a chain's stop
  at the first cheat and its room limit (`scripts/clean_games.py`); and two tools, the reward scorer
  (`crates/pool/examples/reward_score.rs`) and the bomb read over whole games (`teacher bombs --games`).
- **Next** (the owner, Dec 22; "Any% and 100% are two networks" below): the version after 2.0.6.0 lands two networks
  together, one for any% (today's `d3first`) and one for 100%. Any% is finished first. The 100% route's first
  part is on `main` since Dec 25, reviewed against that rule.

## Goal

**An uncheated win under 30:00 (the owner, Dec 18: "Our new and final goal is under 30 minutes for an uncheated
win").** The measure is the board time of uncheated wins from power on (no cheated bomb, key or rupee), from the
first frame Link can be controlled to the frame he stands beside Zelda (at the NES's 60.0988 frames a second:
30:00 is 108,177 frames), with a floor on wins: their best and median, and the wins inside 35:00 and 34:00
(`triforce stats speed`). It replaces the north star of 37:00 (Nov 27) and the #50 target of 30:45 (Dec 15), which
2.0.5.0 reached (its best uncheated win 30:43.714, its median win 31:44.4). First reached on Dec 24 by 2.0.6.0's
network, once: 29:58.155 (seed 6799). It sits on top of the program's goals
(one network, one unbroken run, skilled-looking play): every change is judged also by what it does to the time of
a finished run.

One network plays `d3first`, the any% route, from console power on to the end of the game (`docs/routes/d3first.md`);
100% gets its own network in the next version (the owner, Dec 22: "Any% and 100% are two networks" below). `d2first`'s
data is kept and unplayed (`docs/routes/d2first.md`). The owner owns the direction; the standing invitation is to come
up with ideas, test them, keep what helps, and log everything. [+]

## The owner's standing rules

### Working with the owner

- **Talking with the owner:** when he says "talk first" or "not a directive", make no edits and send no instructions
  to agents until he is satisfied; talk big changes through with him before creating agents.
- **How the owner names a room** (Nov 24: "I'm also getting tired of dN 0x?? notation"): `3x59` is Dungeon 3's
  room 0x59; `ox1f` is the overworld's room 0x1f; a bare `0x12` is most likely a slip: take the level from the
  sentence before it or ask. A room with a name is called by its name (game.yaml `name:`: the Breakfast Room 4x32,
  the Olive Garden 5x05); more rooms will get names. Reports and messages TO the owner use his notation and the
  names; code, data, logs and file names keep `level:0xNN` (`3:0x59`) unchanged.
- **The owner's takes are filed only when he names them** (the owner, Nov 25: "Place these somewhere durable (along
  with the other replays I make for you, this may be an ongoing thing)", and the same day: "not all save states I
  play need saving, only the ones I tell you about. I might save a few by accident, I might save some but make
  better ones and not use the others"): what he plays on `emu-zelda.py` is saved into `~/triforce-review/played/`
  (his; read and copy, never move, rename or delete there). The lead files the ones he names, and only those:
  `scripts/owner_takes.py add NAME...` (a queue job; a file name under `~/triforce-review/` or a path, all or none)
  checks each is his and verifies, copies it under his file name into `replays/owner/<room>/` (a whole game:
  `replays/owner/game/`), archives it (`archive_replays.py --kind owner --keep-names`) and rewrites
  `replays/owner/INDEX.md`; commit what it filed. `owner_takes.py sync` files nothing new (it archives what is
  filed and rewrites the index). A take the yaml of solved rooms uses must be filed.
- **Long jobs:** check a build/explore/chain hunt every couple of hours; 12 hours on one such hunt is a hard stop. That
  is one long job hunt's limit, not a version's: 2.0.6.0's directive is no time limit (the owner, Dec 18; decisions
  2026-12-18).
- The owner's experiment mode stands: the run plan tracks a version's work ("The run plan"); the omp todo is the lead's
  own session list (the owner's numbered phases, e.g. I./II.); reconcile them with `backlog.md` between experiments, log
  every result, check off completed backlog entries, commit each finished item and keep going.
- **VRAM (the owner, Nov 3):** leave his running `play-zelda.py` alone unless an experiment crashes from CUDA memory
  exhaustion. If it does, kill the player without asking, then resume the experiment.
- **The training GUI is for a colorblind user:** never red vs green. Good = blue, bad = red, purple in between.
- Deferred by the owner: mapper (explore / entry_states) JSONL logs with their own GUI view (`backlog.md`, Driver section).

### Review and records

- **The lead reviews before anything merges or runs at length** (the owner, Nov 23, until he says otherwise: "Treat
  yourself as the arbiter of quality and correctness and clean up when needed, delegate to a subagent to clean up
  if it's going to be a lot of work (but then re-review)"; and the order of work: "build this, then tell me, then I
  review it, then I delegate back to you or a new subagent to actually run the code"). So a piece of work has three
  steps with a stop between them: **build** (code, tests, a smoke of a few runs; the agent reports and stops, it
  starts no training, chain or batch on unreviewed code), **review** (the lead reads the diff: the design, the edge
  cases, what the tests really prove, dead code and shims left behind; fixes small things itself, sends large
  clean-ups back with a list and reads the result again), **run** (the lead hands the experiments to the same
  agent or a new one, on the reviewed commit). A branch marked `LANDABLE` is a proposal; suites passing is
  necessary, never sufficient. Agents: say in the report where the risky parts are and what was not tested.
- **Commit after each finished item.** If an experiment makes no forward progress, ask whether to commit the code or
  only update the experiment ledger.
- **Log every experiment** in the version's document (setup, numbers, what was promoted, what wasn't and why) and every
  idea or problem found along the way in `docs/experiments/backlog.md`. The version's document is its ledger while it
  trains and its retrospective after (`docs/retrospectives/`); through 2.0.2.0 it was a round document,
  `docs/experiments/roundN.md`.
- **Note where each idea came from** in the version's document: the owner's (from his own messages only), the agents',
  or joint (who did which part), and what came of it; the ledger is `docs/credits.md`.
- **The job queue is the machine's capacity, not a fault** (the owner, Nov 22: "We have only one computer and we are at
  full capacity [...] The queue is working as intended, and we can't go any faster unless we further optimize the
  runs"). **Watch the speed instead:** "You should occasionally check steps per second, episodes per second, etc to make
  sure they haven't greatly dropped. If they have check why and perhaps fix the perf problem." Reference numbers on this
  machine, busy (Nov 22, the per-family networks; a training of today's is judged against its own normal, `triforce job
  speed`, "The job queue"): the Rust actor about 830 decisions a second on 10 envs (`python -m triforce.lab.bench
  speed`), a lab training about 690 decisions a second with 8 parts, the generic torch path 1.6 to 2.9 times slower, one
  step about 17.5 frames, a full-route chain of 1000 runs about 6 minutes at today's run lengths; `docs/performance.md`
  has the quiet machine's. Every agent that trains or chains reports its decisions a second; a drop of a third or more
  against these is looked into before more work is queued.

### Play, routes and training

- **Two routes (the owner, Nov 19).** Today (Dec 22): one network plays `d3first`, the any% route; `d2first`'s data is
  kept and it is not played; 100% gets its own network in the next version ("Any% and 100% are two networks" below).
  `d2first` is complete once the owner's changes from watching the first complete game are in (Dungeon 1's entrance door
  trick, its skipped key rooms and its bombed wall; Dungeon 6's 0x78, 0x29 and 0x2d; Dungeon 8's 0x4c; Dungeon 9's
  0x56). **`d3first` is built beside it and both are kept**: the wood sword until the magic sword (no white sword),
  Dungeons 3, 4, 1, 5, 2, 7, the magic sword, 6, 8, 9, by screen scrolls, recorder warps, the blue candle, three secrets
  and the heart containers of heart rock, the ladder, the raft and 0x47; Dungeon 3 by 0x4b, 0x4a and 0x49 on the way in
  (0x5a only on the way back); the dungeons otherwise as on `d2first`. "The models should overlap in most cases, but you
  are allowed to train specific ones if this route needs specific training." **`d3first` becomes the main route when it
  works, "works as defined as 'a golden path eventually succeeds'"; `d2first` is then the secondary** ("d3 is the faster
  route, and it's what is used by speedrunners"): **met and landed in 2.0.0.0** (Nov 20: `registry.MAIN_ROUTE =
  'd3first'`; `--route d2first` plays the other). Missing bombs, keys and rupees are cheated and counted on both. Route
  data: `docs/routes/d3first.md`; the dungeons and shared legs are routes.yaml `blocks:` both routes `include:`, so a
  change to one is a change to both (decisions 2026-11-19 "`d3first` as route data"). [+]
- **A feature switched off for the route stays working: a 100% run is coming** (the owner, Dec 8: "a 100% run is in
  the cards in the future, so when we disable boomerangs here, the underlying rust code has to still work and be
  maintained because we DO get a boomerang in a 100% run. This may be a theme."). Turning an item, action or rule off
  for `d3first` is a mask, a route setting or a task switch, never a deletion: the code behind it (the boomerang's
  action and executor, its look-ahead, its observation, its tests) stays built, tested and maintained, and a change
  elsewhere that breaks it is a bug even while no route uses it.
- **Any% and 100% are two networks, landed together in one version** (the owner, Dec 22; decisions 2026-12-22 "The
  owner's answers: the stall arm, the reward shortlist, any% and 100%"): "No, one network for any%, one for 100%." And:
  "Well we train them together because we'd need to land them at the same time for that version. Training together
  means we land two models at the same time, not that we have to overlap the rooms and models. We will overlap when the
  rooms have the same items, because there's no reason to train d3 separately when they have the exact same items, but
  later stages shouldn't have the wand+sword item when that never happens for any%". So a teacher is shared only where
  both routes reach a room with the same items, and is each route's own where the items differ. **Any% is finished
  first and never carries 100%'s items, code or network shape** (on the wand as an action): "For 100% absolutely. But
  again, 100% is its own thing. We aren't \"polluting\" any% with 100%'s items, code, network shape. We are fully
  committed to finishing any%, then 100% will come along...and we wills hare what we can and nto what we can't". How
  each is judged: "Winning then time at first. We'll eventually be time as long as we win." What follows (the lead):
  100%'s action kinds (the wand) and item inputs belong to 100%'s network alone, so the code carries a network shape
  and an action set per route before 100%'s line is merged; a teacher that serves both routes has any%'s shape.
- **The 100% route's first part is on `main`** (Dec 25; branch `hundred3`, tag `archive/hundred3`; decisions 2026-12-25): the
  items' rules (`zelda::{wand,shops,potion,rocks,locks,shield}`), the vertical wrap, the candle cheat, the draft `hundred`
  (`triforce/draft_routes.yaml`, `docs/routes/hundred.md`) and its first part as a route, `hundred-a` (start to Level 2's
  triforce, namespace `hundred`). No network plays it and none of its states is installed. **What another route adds lives in
  that route's own files, and any%'s are pinned:** a route's own rooms are listed by its own tasks
  (`specialists/hundred-a/<family>.yaml`: the family's rooms and its own), never by a family's shared file; the cheated items
  a record names are the route's (`zelda::cheats::Counted`); the band's MOVE rule and the shortcut cave's entry are behind
  route switches (`GameMap::plays_band`, `Executor::rock_pushes`); `crates/zelda/tests/any_percent.rs` proves from
  `d3first`'s walked doors that it reaches none of the rules without a switch; `tests/test_inputs.py` pins every `d3first`
  task to its hash (a deliberate change to an any% task updates its row and says so) and proves none draws another route's
  states. The older `hundred*` and `vwrap` branches are superseded; `hundred-wire` is a reference only.
- **A branch that must not change any% is proven against the landed version three ways** (Dec 24-25): (a) whole games from
  power on, the store's team on the official set's seeds, equal in the raw records and in every replay stream (the
  network's floats differ in their last bits between two runs of one build: compare against that); (b) the reward scorer
  over recorded games, wins and losses, every step line equal; (c) a training whose updates **stand**: a real network
  through `lab.train` on the CPU, its weights changed and equal across the trees. Equal hashes after updates the KL guard
  rolled back prove nothing.
- **Families are by enemy, not by dungeon** (`docs/specialists.md`, `docs/decisions.md` 2026-11-03): a Red Goriya room
  needs the same skills anywhere. Group rooms by the enemies in them, but don't boil it down to one model per enemy type
  or per room beyond what the owner asks for. Since 2.0.1.0 teachers are trained by group (`triforce/groups.yaml`), and
  a room has a teacher of its own on the owner's word (Wallmaster's two rooms, Dec 13; the Olive Garden and 7x1b W, Dec
  20); the families and their rooms are `routes.yaml` `families`. [+]
- Rejected ideas stay rejected (marked in `backlog.md`). Dungeon 1's wooden boomerang, once kept as a rejected skip,
  is never taken on any route (the owner, Dec 13: "the regular boomerang is never touched"; 1:0x44 crossed W to E,
  `docs/decisions.md` 2026-12-13).
- **Start states** (`triforce/states/`, `TFZSTATE` files) must be clean pre-entry states: delete bad ones rather than
  keep them (originals are on the `v2-stable-retro` branch). No 16-heart states: max hearts follow the route, counted
  along the stretch way a step is on (a plain-way step doesn't count the clip way's heart room). States are named
  `<level>_<room><entry>[_v<visit>]_<chain>`: a later visit of the route to a room from the same side adds `_v2`, `_v3`,
  ... (`0_1be_v2_0`; the first visit keeps the bare name; `docs/architecture.md` "State names"). Boss rooms keep only
  the fight entry.
  **`d3first` (a route with its own start states): one state per door, real, from one walk** (round 44, the owner, Nov
  25: "We should only need 1 save state per 'door/entry' to a room to do all of our work", "The layout that spawns
  should be real, not fake", "We should never train on an un-real state"): chain 0 only, every state from `python -m
  triforce.entry_states walk --route d3first` (power on by controller inputs, the machine carried from door to door with
  no redraw, no fresh room, no refill; each room's kills by routes.yaml `clear:`; since 2.0.5.0 one walk carried from
  power on to Ganon's room, resumed where the route changed (`walk --start-step N --source <carry>`), a fight the
  explorer can't end played by a rule or a won game as the record's own segment; docs/routes/d3first.md "The states as
  built"), its record `triforce/states/d3first_walk.json` (each walk's commit and start, every door's walk, bytes and
  file sha256). A state no walk made, or a walked file edited afterwards, is UNWALKED to the audit; `build` and `path`
  refuse the route. Its rooms hold the memory real play leaves (3x5b's last pass makes 2 Darknuts; 3x59 from S, 1x23
  from W, the Olive Garden out of its cellar make none). `d2first` keeps chains 0–2 built by `entry_states build|path`
  (staged under `target/entry-states/<ts>`, then `entry_states install <dir>`). Check every state with `... audit` (it
  enforces these rules and exits 1 on a problem). [+]
- **The start rules of a generation (the owner, Dec 3, for 2.0.3.0; built by Starts65):** every `d3first` task draws its
  hearts and bombs as `specialists/d3first/_generation.yaml` says or gives the reason in `ram_randomization.reasons`;
  the generation draws half the seed resets' hearts and bombs from the table refitted from `arrivals_from`'s whole games
  (`chain_hp`, `chain_bombs` 0.5: the owner, Dec 4, question 28; for 2.0.6.0 `arrivals_from: 2.0.5.0`, `chain_bombs:
  0.8` and `bombs_share: 1.0`, Dec 19), and until that table exists **a training of any `d3first` task is refused at
  launch** (`inputs.check_arrival_table`; an arm that must train sooner states `chain_hp: 0`, `chain_bombs: 0` with
  reasons in its overlay); a seed door the refitted table falls back at is declared by the table (after a route change)
  or the task (`fallback_doors`); staged kills (`room_kills`) are off, and the loader refuses one without its
  `room_kills_evidence` (what was staged: `_staged_kills_off.yaml`; goriya's staged 7x49 track is untracked);
  `scripts/training_starts.py` exits 1 on either (`tests/test_starts.py` too). docs/lab.md "What a generation's tasks
  start from". [+]
- **Training mixes full health (sword beams) and partial health** (`full_hp: 0.5`; partial down to `hp: [0.15, max]`;
  the owner, Nov 12: boss-gleeok `[0.5, max]`); since 2.0.3.0 half the seed resets take a real arrival's hearts instead
  (`chain_hp: 0.5`, the start rules above). The beam look-ahead must credit the firing step.
- **Clips only: the no-clip way is dropped** (the owner, Nov 18; supersedes "clip families train with clips on and with
  CLIP masked" of Nov 13, round 22): "From here on, you can drop the no-clip runs. They were an interesting spot of
  comparison, but should be dropped in favor of just clipping through blocks when needed." From here on: no
  clips-off chains, tags or evaluations (`CLIPS=off`, `-noclips`, `--clips both`); a clip family's new rounds train
  with `clips: {enabled: true, off_share: 0}` (no episode with CLIP masked); a room the route clips is not fought
  and gets no demonstrations or staging for its fight (9:0x55, the Lanmolas: "should be bypassed with a block
  clip"; 9:0x07's first visit, 0x20 from N, 0x03); no new plain way is built; where a hard room can be passed by a
  block clip, that is the way. What exists stays: the route's plain ways and `stretch:` forks, the run-time switch
  and `play-zelda.py`'s key `c` (turning clips off now plays ways no model is trained on from Dungeon 7 onward),
  the clips-off numbers of rounds 22-26 in their documents.
  **Clips are a decision to make before any retrain starts** (the owner, Nov 24: "We always want to train with clips
  on for 2.0.1.0 [...] the default choice is going to be clips=yes for all for 99% of the models unless I specify
  otherwise"): every task trains with `clips: {enabled: true, off_share: 0}` unless the owner has named clips-off
  training for it, and the lead confirms it for every task before the first training of a retrain (2.0.1.0's
  first teachers inherited round 22's bare `clips: true`, half the episodes with CLIP masked, in five task files).
  The lab trainer refuses a task with `off_share` above 0 unless `--allow-clips-off` (`lab.recipe.check_clips_off`).
- **No potions, no CONTINUE** (the owner, Nov 19: "We aren't doing potions or continues, that's the call"): a run is one
  life from where it starts to the ending, and it never buys or takes a potion (0x47's take-any gives the heart
  container; the medicine shops are not on the route). A death ends the run; the game's CONTINUE is not modelled,
  measured or trained. The survival budget of Dungeons 6, 8 and 9 (more hearts lost by the rooms than the
  containers hold, no refill but drops) is closed by play: hearts carried into the dear rooms (`reward.heart_value`,
  starts at the hearts runs bring), block clips, drops, the planner as a teacher.
- **Bombs (the owner, Nov 11; supersedes "bombs only where the route needs them"; round 26: granted bombs and the
  reserve inside bomb-wall rooms)**: a family's `items: {bombs: MODE}` (`env::config::BombUse`, checked every step in
  training and chains): `free` (goriya, darknut, moldorm, Dodongo, Manhandla, Digdogger, vire: bombs as a weapon while
  Link holds more of his own than the route's `bomb_reserve`), `required` (ow-tektite, ow-octorok since round 22,
  trap-room, stalfos-keese-gel, gibdo, dodongo-crossing: their `requires_bombs` rooms, the 0x2c and 0x67 rock walls,
  D3's 0x4c wall and D4's 0x21/0x11 walls; 0x21 from S since round 21: `CLIP N` off the island, one step down, then
  `BOMB N`; round 22: BOMB is offered there only where the bomb opens the wall the objective leaves through, else only
  on the 10th kill), `never` (boss-gleeok: only the sword hurts him), `tenth` (the rest: only the 10th damage-free kill,
  `$50` = 9, whose bomb kill arms a forced drop of 4 bombs; allowed in every mode but `never`, below any reserve). **A
  granted bomb opens the wall and does nothing else** (round 26, decisions 2026-11-17): while the cheat ledger holds a
  granted bomb in a bomb-wall room, BOMB is offered only in reach of the wall the objective leaves through, in every
  mode and on the 10th kill too; Dodongo's room has no wall, there the granted bomb is the weapon. **No route hands
  items over** (the owner, Nov 21: "Don't blindly add 8 bombs. The goal is a win without a cheated bomb."): round 32's
  route grant (routes.yaml `grant:`, 8 bombs at `d3first`'s Dungeon 5 entrance) is removed in 2.0.0.3 and must not come
  back in another form; what a route lacks is a problem of its bomb economy to solve, and the wall bombs still cheated
  are counted and reported in every result until they are gone. **The reserve means the same inside a `requires_bombs`
  room as outside**: a `free` family at or below it bombs only the route's wall there (before, such a room was free
  ground whatever the reserve). Every family trains with the generation's draw (`specialists/d3first/_generation.yaml`
  `ram_randomization`; for 2.0.6.0 `bombs: [0, 8]`, `bombs_share: 1.0`, `chain_bombs: 0.8`, `help_count: [0, 9]`: four
  seed resets in five hold the bombs of one of 2.0.5.0's arrivals at the door, the fifth 0-8; through 2.0.5.0
  `bombs_share: 0.5`, half the resets keeping the start state's own bombs, round 19). A Darknut facing opposite to
  Link's facing when he placed a bomb takes no damage from it (ASM and measured, round 19). Overworld families don't
  bomb but for the 10th kill and the rock walls of 0x2c (ow-tektite) and 0x67 (ow-octorok). [+]
- **The owner's three bomb rules (Nov 22, round 37, 2.0.0.6; routes.yaml's top-level `bomb_rules:`, on `d3first` only:
  `d2first` is in scope "when we go back and work on that single-model", one entry under its name; its table and the
  reading in docs/routes/d3first.md "Bombs")**:
  1. "In dungeons, link should only use bombs in rooms it somehow needs to clear. For example, it's fine to use bombs in
     0x59 because we have to clear the room to open the south door, in 0x69 it needs to slide past the darknuts to get
     the raft, then out of the room (I use sword-hit an enemy to make them pass-through in this room, not kills with
     bombs)." `fights_only: true`: in a dungeon room the objective does not fight (a crossing, or a fight that is over)
     a `free` family's mode is capped at `required` (the wall the step leaves through, the 10th kill); in a fight the
     family's mode and the reserve stand; the overworld is untouched.
  2. "0x5b is a great example, the point of fighting the darknuts in that room is to get the bomb drop, wasting the
     bombs to kill them is not the right play. BUT link still needs to bomb the wall to get through there. So no bombs
     except the 1 to blow up the wall." `wall_only: [3:0x5b]`: no weapon bomb there, a fight or not. Made a blanket rule
     on Nov 26 ("we should NOT be using bombs in rooms we fight for bombs, other than 10th streak to get more bombs or
     to open wall-doors"): `treasure_wall_only: true`, every step taking its room's bombs plays as a `wall_only` room
     (2:0x1e, 3:0x4a, 3:0x5b's last pass, 5:0x65 E, 7:0x1b, 8:0x3f, 9:0x16 N).
  3. "I want to raise the 'get bombs from this room' floor, so in 0x5b he should fight the darknuts if he has 7 or less
     bombs, up from whatever it was. This is a blanket rule not for this room." `treasure_below: 8`: every step taking a
     room's bombs fights for them when Link comes in with 7 or fewer (a step's own `if_bombs_below` gives way), and that
     decision holds for the visit: the treasure is taken while he holds fewer than the bag's maximum, a drop lifting him
     over 7 mid-fight notwithstanding; a treasure lying in the room is wanted below the maximum whatever he came in with
     (the owner on 8:0x3f, Nov 22: in with 2, a drop to 6, the room's bombs left). Under a floor, dropped bombs below
     the maximum are shaping targets in every family and, once the fight is over, the only targets while reachable (none
     at 8). A room's own floor is `treasure_below_rooms`, the override the owner allows for 7:0x1b ("you have the
     ability to skip that fight for bombs if it kills too many runs"): measured both ways in round 37 (12.6% / 12.7% on
     `d7`) and in force since (routes.yaml `treasure_below_rooms`): 7x1b 6 (the owner, Dec 4: "Lower 7x1b's floor to 5.
     Don't fight with 6+."), 3x5b's last pass 7 (the owner, Nov 28), 9x16 4. routes.yaml's `bomb_rules` holds more than
     this bullet names (`bomb_budgets`, `wall_first_rooms`, `wall_fight_rooms`, `min_enemies`, `carrier_targets`): its
     comments say what each is.
  Over all three: "we must ALWAYS allow bombs and deeply encourage them if we are on the 10th kill force drop, no matter
  the room or enemies, that remains true." Every mode but `never` (boss-gleeok's) offers BOMB on the 10th damage-free
  kill in every room (a granted bomb still opens only its wall); the bomb kill pays `reward-armed-bomb-drop`, the drop's
  pickup `reward-gained-bombs`, in every family. **The one exception** (the owner, Nov 28: "the 10th streak is
  unimpeachable [...] However we need a way to disable the '10th bomb slot' in rooms where no human would choose to do
  it"): `bomb_rules: {tenth_off: [rooms]}`, where a streak of 9 offers no BOMB (the mask's reason `tenth-off`; the
  room's other rules stand); on `d3first` 9:0x62, the Keese room on the way to Patra 2 (its drop is kept only by perfect
  play to a Wizzrobe rooms later: seed 817 spent 2 bombs there and lost it at the next room's first hit), 6:0x58,
  Belphry (the owner, Nov 29), and 6:0x38 (2.0.4.0, from the owner's review of the slow rooms: every bomb laid there was
  a 10th-kill try, and the empty bag then cheated 6:0x28's wall). Add a room only on the owner's word.
- **The full model is offered valid plays and must choose correctly; no engine-side corrections of its habits**
  (the owner, Dec 12: "I'm not a big fan of engine-side corrections no. It would be fine for teachers to have
  something like that but the full model should be offered valid plays and choose correctly"). A habit the student
  shows (3x7b's walk past the door window, bombs laid facing a Darknut) is fixed by training (a teacher retrained, a
  PPO arm), never by cutting an action short, playing it for the network or masking a valid play away for it.
  Teachers may have such aids. Route policy stays route data (which rooms take a 10th-kill bomb, bomb rules), and
  the engine's macros for things a player does by rote (the dock warps, the whirlwinds) stay.
- **Solved rooms are recorded and compared, never trained on** (the owner, Nov 25: "We aren't going to change the
  trainers or this run. However, we are going to compare at the end of this full retraining if the agents learned the
  'Solved' route or not."): a room he calls solved (a human-perfect way through that works every time) is an entry of
  `triforce/solved_rooms.yaml` (the way in the lead's words beside his, the takes, the conditions, the phase test's
  rates, the criteria; `docs/owner/solved-rooms.md`). **No cellar is ever solved** (the Keese move). At the end of a
  retrain `triforce solved compare` reads the new team's chain replays beside the last team's and the table goes into
  the version's retrospective. Nothing in the file reaches a reward, a task, a demonstration or the route unless he says
  so.
- **0x0a before the white sword:** leaving S is a `retreat` (routes.yaml `retreat: S`; neutral by default, ow-lynel
  ships `endings: {retreat: soft-failure}` for the baseline), and a chain run goes on (0x1a sends Link back N).
  Whether a model learns to use it is open.
- A damage penalty for rooms Link only has to cross was tried twice (round 6) and dropped: it didn't help the
  chains, and a penalty like that could also discourage required bombing later.

### For the lead: landing, check-ins, the replay archive

Other agents can skip this section: these rules are the lead's own duties.

- **Nothing waits on the owner being at the keyboard; things wait on the lead** (the owner, Dec 10: "I don't want
  things to pause and wait on me [...] dont' PAUSE. Instead keep rolling where you would pause but realize we might
  need to cancel and change course with a big problem, or finish and fine tune if there's any kind of problem but
  almost done with the model"; then: "Things can wait on YOU. You should pause and review. That turnaround is
  instant [...] Waiting on me to be at the keyboard is the problem. You shouldn't remove yourself from the chain, you
  should review and course correct, that's the point of the lead"). Where a step would wait for the owner's review
  (his watching of the student), the next step starts on what the numbers and the lead's review give, and his
  review runs beside it: a big problem pauses or cancels early work, a small one late in the run becomes a `.1`
  after the landing. The lead's own reviews stay in the chain (teacher picks, the team before its chains, the arms):
  agents stop and report, the lead answers at once and course-corrects. In the run plan, PPO waits on stage 2, not
  on the owner's review. **The lead may shell out to a fable review for any of these** (the owner, Dec 10: "don't
  forget to shell out to a fable review if you want it. It's a more capable model that can be used for more than just
  code review, reviewing data and suggesting directions, fixes, improvements should be used too"): the `fable-reviewer`
  agent reads results, picks, reads and plans as well as diffs, and suggests directions; the lead weighs what it says
  and decides.
- **Check-ins are a document** (the owner, Nov 23): the lead keeps `target/owner-review/CHECKIN.md` as the check-in
  itself, written as it goes (decisions owed, results, the best whole runs with their paths and a golden run only when
  one was asked for, newest first). When the owner asks for a check-in the lead opens it in the editor without asking
  (`code-insiders target/owner-review/CHECKIN.md`) and gives only a brief console summary with the tables; heavy text
  and decisions stay in the document. After the owner answers, the answered parts move to a dated "answered" section.
  **Every check-in opens with "How it's going"** (the owner, Nov 26: "I can't course correct from raw numbers, I need
  them, but I desperately need a qualitative assessment too"): a plain verdict (going well / mixed / off the rails) on
  whether training is working and whether the model being built is on track to match or beat the previous team, with the
  reasons, what worries the lead, what he is doing about it and what he would change; then the numbers, each table
  saying in a line whether it is good or bad and against what (the previous team on its own route, and on the same
  starts). When something looks off and enough has trained to show it, the lead may record replays for the owner to
  watch (paths in the check-in, what to look for) and ask what he sees: he often spots what is going on or points
  somewhere the lead didn't look.
  **A quick read the moment a training finishes** (the owner, Nov 26: "when something completes a SMALL benchmark should
  be run to get a read [...] a couple of minutes [...] up to 10 [...] I want a read, not certainty"): the lab trainer
  does not evaluate at the end of a run, so the lead queues, as soon as a training ends, a few minutes of express chains
  of the rooms it plays (from each dungeon's entrance, about 100 runs) beside the previous team on the same starts, and
  writes the read into the check-in before the owner asks (2.0.6.0's read of a teacher is its exit check and its rooms
  from 2.0.5.0's arrivals: "Judging a teacher"). No evaluations along the way while a training runs, unless the owner
  asks for a check-in mid-run: then measure its latest checkpoint at once.
- **A fable review for every large piece of work** (the owner, Nov 28): the `fable-reviewer` agent (read-only senior
  review; it builds and tests nothing, so the lead runs whatever checks its findings call for) reviews (1) a large
  piece of work after it is tested and validated, before it merges toward `main`, and (2) unreviewed changes about to
  start a multi-hour training they have never run in. Give it the base, the commits and the intent. **Where the change
  models the game** (masks, executor frames, enemy or item features, RAM reads, timers, doors, warps), tell it to
  validate the code against the disassembly in `zelda-asm/` (each cited `asm:` routine does what the code assumes);
  as appropriate, not for pure tooling. Fix its findings unless shown wrong, then validate with tests and, if
  needed, a self-review; **no second fable review of the fixes unless major changes were made and their size and
  scope demand another review**, and none again for a change already reviewed before its training when it later
  merges. Small changes don't need one. Several related commits go in one review; unrelated ones in separate
  reviews (a handful at most at once).
- **A big project gets two independent plans, one of them fable's** (the owner, Dec 25: "try using fable to write a plan",
  and of the result: "Record that somewhere durable since I'm sure it will come up again (using both)"). For work whose
  design is open and whose build takes hours (an engine, a trainer, a generation's recipe), not for a fix whose shape is
  known. The recipe, from the lean PPO update (decisions 2026-12-25 "Two planners"):
  1. One agent **measures first** and writes the measurements alone (what was run, tables, raw files, how to rerun; no
     candidates, no opinions).
  2. **Two plans from the same measurements and code:** that agent's, and one by a `fable-reviewer` agent asked to plan
     and not to review. Neither sees the other's: name to each the files it must not open, and check fable's transcript.
  3. **The lead compares:** what both found is built first; what only one found is taken on its merits; where they
     disagree, the smallest trial decides. The measuring agent then builds, with fable code reviews as usual (another
     fable agent, not the planner).
  4. At the end a table says what each found and who was right once it was built.
  What to expect: fable sees causes across the whole system and forecasts well, but runs nothing; the agent that can run
  things knows which ideas aren't worth building. A fable review of one plan (10 to 15 minutes) stays the rule for the rest.
- **Landing on main is a few commits by theme, never a branch merged in** (the owner, Dec 10: "merging into main means
  commiting a sensible set of checkins with grouped changes, rather than just merging that branch into main"). Branches
  keep their fine-grained history; main gets the themes. The steps, done by the lead:
  0. Resolve every conflict and failure on the branch first (the integration branch is green).
  1. Leave that branch untouched as the reference; build the landing on a fresh branch from main.
  2. Group the changes by theme and make one commit per theme (`git checkout <branch> -- <paths>` for the theme's
     paths), each with a subject that says what it is. A generation's Rust and Python are one commit (splitting them
     means a build and a test per piece); the usual set is: the generation's code; its data (walks, tables, pins); the
     landing (VERSION, best whole run, records: the official sets' record in `docs/runs250/`); docs (decisions,
     retrospectives, lessons); the backlog and the owner's filed takes; and one commit per independent tool or format
     change (a replay version, the video tooling, small tool fixes). The zelda-asm C lands as one unit.
  3. Compare: `git diff <landing> <branch>` must be empty, then the suites on the landing, then fast-forward main and
     push. Tag the integration branch `archive/<name>` (pushed) so its history stays findable.
  **Work stays on work branches; main gets only themed landings** (the owner, Dec 10: "I want work to be isolated to
  work branches/worktrees and smartly put back on main. You can push main after integrating themed commits, not these
  tiny commits though"): docs, backlog, AGENTS.md and plan edits are committed on the integration branch (or the work's
  own branch) and reach main with the next themed landing. **Finished side work between versions doesn't wait for the next
  version** (the owner, Dec 24): reviewed by the lead, its suites green, it lands on main as its own themed commits after
  the last version's tag; while nothing else is on the integration branch, main is fast-forwarded to it, so the work
  branches cut from it keep a shared history. An edit to main the lead truly has to make (for a subagent to
  read, say) is never pushed and is taken out again when the themes are integrated; even that is to be avoided.
  **Until everything outstanding is coalesced onto main** (the owner, Dec 10, "over the next week or so"), the lead does
  all merging and integrating: agents commit on their own branch and report; nobody else merges into the integration
  branch (`r44-int` then, `r46-int` today), main or any shared branch. Main's history was rewritten on Dec 10 (old main:
  tag `archive/main-before-rewrite`), so a branch cut before then is never merged with main in either direction; its
  work reaches main by paths.
- **Every completed stretch lands in the main checkout and is pushed, playable** (the owner, Nov 17: "after each
  completion (like d6 done, d8 -> d9 etc) gets merged back into triforce and pushed. I really want to be able to do
  play-zelda and see the progress as you work"). A stretch is a dungeon with its leg (the D7 triforce, the magic sword
  and the D6 triforce, D8, D9 and Ganon), complete when its first team takes it at a working rate. Landing means all of:
  the landing built by themes on a fresh branch from `main` ("Landing on main" above: never a branch merged into main),
  the four suites (python, rust, asm, check) green on it and `main` fast-forwarded to it; the module rebuilt in the main
  checkout (`triforce job build`); the landed team made in the shared store and set current (`triforce-lead team`; since
  Nov 24 main has no `models/` of its own and reads the store's current team like every worktree), its data snapshots
  installed and set current (`triforce-lead data`), the start states as committed; a short chain run from the main
  checkout as the proof that `play-zelda.py` there plays the new stretch; **the version's replays landed in the store**
  (`triforce land replays VERSION --team TEAM --agent A --runs 2500`: the two official sets of whole games from power
  on, 2,500 a set on seeds 0-2499 and 2500-4999, then their products, then the filing, into
  `~/triforce-shared/replays/VERSION/`; nothing else is played: no 250 test and no segment chains since Dec 18; commit
  the best run it adds to `replays/` and the record it adds to `docs/runs250/`; `triforce replays VERSION` prints where
  each is); the tag `v<VERSION>`; `git push` of `main` and the tag; the report. Nothing else waits on the next stretch:
  a stretch is never held back to be landed together with a later one. Work in progress is watched from its worktree in
  the meantime (`cd ../triforce-<line> && TRIFORCE_TEAM=<team spec> .venv/bin/python play-zelda.py 3x2`).
- **No golden race in the process** (the owner, Dec 13: "From here on we are dropping a golden race. Those were used
  when our winrate was so low that we had to stitch together a fake win to see what it could look like. We now win so
  often it's no longer relevant."): the code stays (`triforce job golden`, `zelda-headless.py --golden`), run only
  when asked; a landing keeps the best whole run from power on.
- **Every replay is kept** (the owner, Nov 22: "I want these golden run replays of particular model versions saved
  somewhere. Possibly checked in. I want to go back to previous runs and say 'see this was a problem' [...] You are
  welcome to use /backups [...] Keep 2tb free there"). **A landed version's replays live in the shared store** (the
  owner, Nov 29: "Instead of ~/triforce-runs, shouldn't these replays be in the same folder structure we use for the
  rest?"): `~/triforce-shared/replays/<version>/` holds `best/`, `1000/`, `stats/` and, for a version landed before Dec
  18, `250/`, filed once and read-only by `triforce land replays VERSION` (it names the version: never read it from a
  replay's META, which says the version of the code that played; `docs/data-layout.md`); `triforce replays [VERSION]`
  prints where each is. Never a measurement kept in a folder of its own outside the store. `scripts/archive_replays.py
  PATH... [--version VERSION]` names each replay from its META (`<version>_<route>_<kind>_<networks>_<frames>f`), checks
  golden and single runs into `replays/` as plain `.tfreplay` files (committed; never compressed in a checkout: the
  owner, Nov 23, "hard to watch") and keeps every replay in `/backup/triforce/replays/<version>/<kind>/`. `triforce
  land` and `triforce job golden` run it on what they keep.
  **`/backup/triforce` is an organised archive, by version** (the owner, Nov 23; layout: `/backup/triforce/README.md`,
  contents: `INDEX.md`): run dirs once under `models/runs/` (`scripts/backup_models.py store`), the team each version
  played in `models/teams/<version>.json` (**at every landing:** `scripts/backup_models.py manifest VERSION <a chain of
  the landed team>.meta.json`, then `triforce-lead backup --apply` through the queue and `index`), worktree data under
  `worktree-data/<date>_<branch>/`. Remove a finished worktree with `scripts/tidy_worktrees.sh NAME...` (replays, models
  and data kept that way first). `/backup` (a separate 8 TB disk) keeps at least 2 TB free. **What must be kept** (the
  owner, Nov 22): "a golden replay saved per model version (and if there's a reason to collect more than one, like
  51-networks vs single-network do that too). If you also happen to get a run from the start to the end (no golden run,
  no segmenting) save the best one of those too per version of the model [...] Best is defined as 'fewest cheated items,
  completed in the fewest frames' in that order." (The golden replay per version was dropped on Dec 13, above; the best
  whole run is still kept.) Other replays (deaths included) may be kept to peek at later, within reason. Near the 2 TB
  floor: **ask the owner what to trim; never trim without asking.** [+]
- **The 250-run test of every versioned build, now from the official sets** (the owner, Nov 23: "When you build a
  new model that looks 'interesting' [...] I want you do 250 runs and record the best and worst [...] save up to 3
  runs that end 'stuck', with each [...] having a different room [...] capture detailed statistics about these runs
  [...] a .json that goes along with each run of this test that we persist long term [...] from power on, not a save
  state"; and Dec 18: "I want you to drop the 250 runs and the 18x1000 segmented runs. With 5000 total games, you
  should be able to pull room/route statistics from those, and the extra 250 runs are not needed...you can pull the
  games and data from the 5000"). A landing plays no 250 test: `triforce land products` (a job of the landing)
  reads the two official sets and writes what the test gave, from every game: the record (`full_runs.py`'s, `test`
  `official-sets`: endings by kind, triforce rates, deaths and stucks per room and step, hits and hearts lost per
  visit, cheated items per game, median frames to each triforce; no bomb metrics), the best run (the landing's rule,
  the one in `best/`), the worst and up to 3 stuck runs in different rooms (`kept/`, archived to the backup with
  `archive_replays.py --kind kept`), the dungeon table, zelda-map's room statistics and the speed card, filed as the
  store's `replays/<version>/stats/`; the record is committed as `docs/runs250/<version>.json` beside the 250 tests of
  the versions before. `full_runs.py analyze OLD.json NEW.json` compares records (binomial standard errors; a record
  of 5,000 games against one of 250 has the smaller error on its side). `scripts/full_runs.py runs250` stays a tool,
  run only when asked (the golden race's precedent).
- **Old worktrees are deleted once their work is on `main`** (the owner, Nov 19: "you can always delete old worktrees.
  Once things are merged into main, delete them and keep stuff tidy"): `git worktree remove` (the branch stays); first
  copy out what is not in git and still wanted into the shared store (runs, demonstration snapshots: every `--demos`
  file a lineage used must stay findable there), harvested states, chains of record. (Dec 22: `git worktree list` shows
  95, `gen47`-`gen68` of landed versions among them.)
- **Experiment data is cleaned up as it stops being needed** (the owner, Nov 22: "Yes please clean up experiment data
  occasionally. When we don't need it remove it, but you can run all the way down to 30gb free and we are ok... I still
  want it cleaned up before then"): recorded datasets and their caches, finished rounds' worktree data under
  `target/worktrees/`, candidate run dirs nothing names; never the promoted runs, the demonstration files a lineage
  used, the chains of record of the last two landings, the owner's `trajectories.prev-*` and videos.

## How work is done

### Branches, worktrees and review

- **Branches and worktrees** (Nov 28; the review itself is "The lead reviews" above). A piece of work is a branch from
  the integration branch (`r46-int` today) in its own worktree: `triforce job setup NAME --from origin/r46-int --agent
  NAME` (`../triforce-NAME`, venv and build included). Order: build → the lead's review (a reviewer agent for anything
  large) → merge by exact commit hash into the integration branch → `triforce job build` (if Rust changed) → `triforce
  job test python rust asm check` → push → then run. **Trainings and long judgements run from frozen worktrees** cut at
  a reviewed commit (`triforce job setup genN --from <commit>`, `../triforce-gen69` … `gen75` for 2.0.6.0): never merge,
  rebuild or edit a worktree while a job runs from it. Only the lead merges. [+]
- **Playing an old version** (the schemas decide, never the version). An old version is played from its own code: a
  worktree at its tag (`triforce job setup v2012 --from v2.0.1.2`, or `../triforce-gen25`) with `--team 2.0.1.2`
  (`TRIFORCE_TEAM=2.0.1.2` for `play-zelda.py`), or `triforce store view 2.0.1.2 --into DIR` and `--models-dir DIR`. [+]
- **Pitfall found Nov 28: edits landing in the main checkout.** A subagent's tools start in the lead's directory, the
  main checkout, so a relative path (`crates/zelda/src/executor.rs`) and every path a review or doc names under the main
  checkout (`../triforce/` from a worktree) is main's copy, and the eval `commit` helper commits to the repository of
  that directory: four agents edited main by mistake on Nov 28, one of them committing on main. Edit only by absolute
  path under your own worktree (`../triforce-<branch>/...`, written out in full) and commit with
  `commit.draft(repo=...)` naming that worktree; if an edit lands in main anyway, undo exactly your lines with the edit
  tool and tell the lead: never run `git checkout`, `restore` or `reset` in main (its uncommitted files, such as
  `uv.lock`, are the owner's). Suites on a merge run with `--build` (a module older than its sources refuses every tool,
  and the suite fails by the dozens with `SystemExit: 2`).
- **Never change `triforce/` code, rebuild `triforce._native`, or change a running specialist's yaml in the main
  checkout while a training round is running.** Training and the background evaluation import the code fresh; a
  mid-round change broke two evaluations (round 6). Code changes go in your own worktree (`triforce job setup NAME`,
  with its own venv and module): commit and test there. Only the lead lands work on main, by themes ("Landing on main").
  A worktree finds the ROM, data and team in the shared store (main too, since its own folders went aside on Nov 24 into
  `../triforce.aside-261124` beside the checkout, put back with `python -m triforce.reconcile back`).
- **After merging a main that has round 40's refusals, run `triforce job build` in the worktree before any tool.**
  The tools refuse a module without a build stamp (`triforce/_native.build.json`, written by every building verb of
  `triforce job`, `--detach` too) or one older than its sources. A chain that plays a bare policy in place of a team
  network with a hit head (a continued or experimental checkpoint without its head) needs `--headless KEY` for that
  network, or it is refused: two arms must differ only in the factor under test (round 40).

### Before and after a training

- **Before every training stage, the preflight (Dec 2):** `docs/training-preflight.md` is the checklist consulted
  before every teacher, stage-2 step, PPO arm and landing measurement: its card gives the commands per stage (the
  read-only `scripts/training_starts.py`, `training_inputs.py`, `track_probe.py`, `room_arrivals.py`, run from the
  worktree that trains), and each item the reference tables of 2.0.1.0's and 2.0.2.0's runs to compare with
  (differing from them is fine when you know why). `docs/training-mistakes.md` is the ledger behind it: a hindsight
  mistake in what a training consumed or how it was judged that cost a run, hours of training or a version's numbers
  (not an experiment result; see its header) goes there the day it is found, and, if a check would have caught it,
  into the checklist too.
- **Several runs of one teacher: the team takes the best of each** (the owner, Dec 22): when a teacher was retrained or
  continued, its slots are filled by monster group, or by room, from whichever run plays it best, not by one run for
  all. The recipe: `docs/training-preflight.md` P11, "More than one run of a teacher".
- **Judging a teacher is `python -m triforce.lab.teacher`** (docs/lab.md "Judging a teacher"; Dec 22): `play` from
  the previous model's arrivals, `table` against named references, `sweep` and `confirm`, `bombs`, `drops`, `waits`,
  `slots`, `launch`, `ledger`. Not a script of your own: every episode counts, wins are counts, a total is the exact
  sum of its doors, every column names its code, and a pick is confirmed on seeds that did not choose it. The exit
  check refuses unlike starts (`teacher_check --plan` shows the draws).
- **Pitfall found Nov 28: a teacher that collapsed at the end of its run** (Aqua57). Since TeacherCheck58 the check is
  automatic (docs/lab.md "A teacher's health"): `lab.train` writes `health.json` into every run it finishes, `python -m
  triforce.lab.health RUN` prints each checkpoint's verdict (each room's success and long tails, after-kill times and
  aimless frames against its best so far) and the last healthy checkpoint, and every teacher consumer refuses a flagged
  checkpoint unless `--allow-unhealthy-teacher` names it. Ship the last healthy checkpoint (its file,
  `<run>/checkpoints/itNNNNNN/ckpt.pt`; `eval-batch`: `FAMILY/RUN@itN`), never override to ship a flagged one. [+]
- **Pitfall found Nov 28: rehearsal undoes freed keys** (Aqua57). `lab.train`'s default rehearses every key outside
  `--families` toward the cache's stored teacher labels at ×3, so a narrow PPO arm pulls keys that an earlier arm freed
  and improved past their teachers back to them (and to a collapsed teacher's labels). Keep a freed key as a free family
  on its task, or leave it out of `--rehearse-keys`; never rehearse a key whose teacher collapsed. [+]
- **Pitfalls that still hold** (Dec 3 below, and training-mistakes M25-M29 from this generation): read a chain's
  `provenance.models` before its numbers, and fill both slots of a family (`+@GROUP=`, M29); read every checkpoint
  of a run, not the last (M26); judge an arm on fresh seeds when its starts were harvested from seeds 0-999.
- **Pitfalls that still hold** (Dec 3; its summary of the Nov 27 and Nov 28 pitfalls is the bullets below in full).
  **New from 2.0.2.0:** the whole game from power on is the judge, since the Dungeon 7 and 6 saved states carry bags the
  game never brings (training-mistakes M24); a network picked on seeds 0-999 is confirmed on fresh seeds 1000-1999
  before it is quoted; a freed key needs about a third of the games and starts harvested from whole games (round41.md
  §7); a commit that changes `VERSION`, `pyproject.toml` or `Cargo.*` makes the built module stale, so build again after
  the commit (every tool refuses until then). [+]
- **Pitfalls found Nov 27:** give every `eval-batch` job its own NAME (one name over several jobs is refused as a
  duplicate entry); `eval-batch --teacher` adds its own scope entries, so don't combine it with a `--chain` of the same
  scope (use `--team`); read a detached job's log the moment it starts (a refused job only says so there); after
  merging Rust changes run `triforce job build` before `triforce job test`. A numbered checkpoint is a store run
  (`NAME/RUN-itNNNNNN`) only once a `--teacher` or `--with ...@itN` has made it: naming it in `--team` before that
  fails at once with only the team line in the job's log (make it with a 2-run `eval-batch --teacher
  GROUP=NAME/RUN@itN --scopes dN --runs 2` through the queue).
- **Trajectories (curriculum) must stay inside the family's rooms.** Re-explore (`python -m triforce.explore
  --specialist NAME --states ...`) whenever a family's rooms change; a trajectory that runs into another family's
  room crashes training. `--out` is the trajectories *root* (explore appends `<specialist>/<state>`; it refuses
  `--out <trajectories>/<specialist>`, prints each track it writes and exits 1 on an unsolved or mismatched state).
  Every seed state of a task with the curriculum on has a track, or the task declares it in `curriculum.untracked`
  (globs of state names): `triforce train` refuses otherwise and prints the declaration to add (round 40, the
  owner: missing is an error, never "none"; `docs/architecture.md` "Missing is an error"). The same rule stops a run
  whose start-state glob matches no file, a task drawing harvested states from an empty folder, a `--load` that names
  nothing, a chain whose runs reach a family with no network, a `--checkpoint` that drops a team network's hit head
  without `--headless KEY`, and a bare `eval-chain --harvest` (it takes a DIR).
- `max_steps` sets how many episodes finish per iteration. A curriculum specialist whose failures are slow
  (fleeing, waiting) needs `max_steps` near its explored path length (Aquamentus: 2000 → 400 took it from 0% to 93%).
- Continuing a trained model with `--stop-success 0.99` (`--train-args "--load <run dir> --stop-success 0.99"`)
  often fixes the weak room the 95% early stop left behind.
- **Continuing a trained model** (round 25; `train.CONTINUATION_SIL`, which cites this file): continuations of round
  24-25 models pass `--sil-coeff 0.1`. [+]
- Training at a narrow low-hp range alone can collapse a model (round 5, r11); keep the full-health share.
- Throwaway scripts live in `/tmp`. A `/tmp` script imports the installed (main) `triforce`.
- **Entry states are saved mid-scroll** (pre-entry: the frame before the room entry, game mode `$12` = 4, scroll
  complete). For one-off investigations (screenshots, ASCII tile maps, objective/wavefront checks) never read the
  screen or the room's tile map from a raw machine restore or during a transition: load through `Game.load` (it
  runs to the first playable frame) and check `$12 == 5` before capturing. Round 6: a mid-scroll screenshot of
  0x5c looked like a different room.
- **Running a round** of specialists (`scripts/train_round.py`, `triforce select-checkpoint`, `triforce promote`:
  the tools of the 51-network teams): `docs/history.md` part 2, "Running a round".

### The job queue and the run plan

- **The job queue: everything heavier than a build or a test runs through `triforce job`** (the owner, Nov 23, after 17
  chains loaded their teams outside the old per-tool line and held the machine for 25-48 minutes at load 200). One
  command, main's (`../triforce/.venv/bin/triforce` from a worktree, or a worktree's own when it was cut after queue v2
  of Dec 18; never a frozen worktree's own `triforce job`, whose older code reckons by older rules: nothing refuses it,
  so run its work under main's CLI from the tree's folder), blocks until the work is done; stdout and stderr pass
  through, the exit code is the command's; stopping it (SIGTERM, Ctrl-C) stops the job (your harness's background jobs
  cover "start it and come back"):
  - `triforce job run --agent A --task T --subtask S --desc "one sentence" [--express] [--timeout 40m] [--training]
    [--after JOB[,JOB] [--after-ok]] -- COMMAND...`: trainings, evaluations, chains, batches, rounds, 250 tests, lab
    trainings, recordings, benches, explorers, `entry_states`, experiment scripts, replay crunching, archiving and
    backups. `--agent` is your name or your worktree/branch, whichever says more, the same for all your work; `--task`
    the major task (`Retraining`), `--subtask` the part (`d3`); `--desc` one sentence of at most 120 characters. The job
    takes its place in line **before** the command starts, at nice 15; our tools are asked their work first and
    estimated from the queue's history; any other command (a script, an old version's tool) needs `--timeout`, its
    duration and its estimate. `--timeout` stops the command (SIGTERM, then SIGKILL) and the job ends `timeout`.
    **Trainings** (`triforce train`, `triforce.lab.train`, a command naming one, or a script with `--training`) are a
    kind the queue knows (Dec 18): at most two run at once (`max-trainings`), a waiting one takes a freed place before
    any other job, no load line holds one, and they never hold every regular place (one always runs the other long
    jobs). Never start a training inside a job (refused): queue it with `--detach`.
    **`--after JOB[,JOB]`**: the job waits in line, taking no place, until those jobs have ended, however they ended;
    with `--after-ok` each must have completed, else it ends `skipped` (exit 3) without running. Queue a pipeline up
    front with `--detach`, which prints the job's id: `set -e; T=$(triforce job run --detach ... -- TRAINING); triforce
    job run --detach --after-ok $T ... -- READ`; no watcher scripts. **`--express`** lets a job take express whatever
    its estimate, and one estimated over 10 minutes (or not at all) is stopped there at 10 minutes (`timeout`).
  - `triforce job build --agent A --task T` (`maturin develop --release`, then the module's stamp) and `triforce job
    test python|rust|asm|check|all --agent A --task T [--build]` (`--build`: build, then test, as one entry): the tools
    queue, two at once on the machine, first come first served; one full suite (python or rust) at a time
    (`max-suites`), and above load 45 (`busy-load`) they wait for the load, never more than 15 minutes; nice 10 and
    `CARGO_BUILD_JOBS=4`. Every build and every suite goes through them (`--timeout 60m` replaces `timeout 3600`).
  - `triforce job setup BRANCH [--from main]`: the worktree `../triforce-<branch>` with `roms` and `trajectories` linked
    (never `models`: a worktree's runs and pointers are its own), its venv with exactly `uv.lock`'s libraries and its
    build. A start whose lock is behind its `pyproject.toml` is refused; `--frozen-lock` installs it as it stands (the
    tags before 2.0.2.0).
  - `triforce job history [--since 24h] [--agent A] [--metrics] [--json]`: **every job's row is kept for good** (the
    owner, Nov 23): when it queued, started and ended, its place, estimate, exit and command.
  - **Every training's steps a second is on record, and SLOW is reported at once** (the owner, Nov 25: "I want the
    resulting steps per second to be visible to the agent that started the training and waits on it [...] you should
    immediately know if something is outside of bounds from the output of training"; round40.md "Steps a second on
    record"). **SLOW**: more than a quarter below its normal for more than ten minutes; `triforce job wait` (a report
    every 5 minutes) and `triforce job list` print a `SLOW:` line (how far below, since when, what runs beside it), the
    GUI's card shows it in the warning colour, the job's log gets a notice (the job goes on). The **last line** of every
    training is its verdict: mean steps a second (a game), normal, IN BOUNDS or OUT OF BOUNDS (how far below, for how
    long, what ran beside it), for a completed, failed or interrupted run alike. `triforce job speed [JOB...] [--last N]
    [--since 24h]` answers from the db alone for any training past or running. **The lead's standing instruction: an
    agent that waits on a training and sees SLOW or OUT OF BOUNDS reports it to the lead at once, with the line; the
    lead starts an investigation agent.** Don't kill or restart the training for it.
  - **`--detach` on `run`, `golden`, `build`, `test`, and `triforce job wait UNIT...`** (Nov 23): a job can wait in line
    for hours, and a wrapper started from a shell call or an agent's background job dies when that call's own time limit
    or the agent ends. With `--detach` the same command starts as a systemd user unit outside the caller's process tree
    and returns once the job has joined the line, printing its id on stdout (exit 124 and no id when it hasn't within 2
    minutes; the unit goes on); its output goes to `~/.local/state/triforce/detached/<unit>.log`. `triforce job wait
    UNIT... [--timeout 30m]` follows it and exits with the job's own exit code; stopping `wait` stops nothing and it can
    be run again. **Use `--detach` for every job that may wait or run longer than your shell call lives**; stop one with
    `systemctl --user stop UNIT`.
  **The queues are one file, the owner's** (Nov 24: "configurable from a yaml file [...] we just edit/save the file and
  the queue can work a bit differently"): `~/.local/state/triforce/queues.yaml`, beside `queue.db`; agents do NOT edit
  it. In force (the default, without a file):
  **express** 1 place, jobs of 10 minutes or less; **regular** 2; **spare** 1, while the load average is at or under 15
  (a training at any load); **tools** 2, builds and test suites and nothing else. A waiting job is only its wrapper: no
  model, no GPU memory, a check a second. It prints `triforce job: #12 A-T-S (run) waits for a place in regular (2 of 2
  running); spare is closed: load 22.4 above 15; estimated 40 minutes; 2 jobs are running (...)` at once, every 5
  minutes and when what holds it changes, and `... starts (regular-1, nice 15, ...)` when it starts. **Seeing that line,
  wait**: don't kill jobs to get ahead, don't split or stagger them by hand. **A side agent looks for a waiting job of
  the version in training before it queues anything, and yields to it** (the lead, Dec 22; `triforce job list` shows
  what waits). **The owner can move a waiting job to the top of its line** (the GUI's right click, `triforce job top ID
  [--undo]`); agents do NOT use `job top` on their own work. **A job there is no reason to run any more is ended** (the
  owner, Nov 18): end your own with one SIGTERM to its wrapper, never another agent's or the owner's without asking.
  Priority, time limits and the cargo job count are the queue's: `nice`, `ionice`, `timeout` or `CARGO_BUILD_JOBS=`
  after `--` are refused. **Our tools refuse to run outside the queue** (they print the `triforce job run` form of the
  same command) unless a terminal is attached (the owner at a shell) or they are the child of a job (a batch's chains, a
  round's trainings); the switch is `jobs.ENFORCE`. **Every new script that plays, trains, collects or crunches calls
  `triforce.jobs.require_job()` first** and reports its movement with `jobs.progress(done, total, unit)` (a shell
  script: `triforce job progress DONE [TOTAL] --unit U`; any command: `run --progress-lines FILE --total N`). A command
  from an old version's tree runs under main's `triforce job run ... --timeout D -- <that tree's command>` like any
  other; the wrapper switches the old tree's own queue code off (`TRIFORCE_NO_WAIT=1`). Exempt: the owner's interactive
  tools (`play-zelda.py`, `zelda-map.py`, `training-gui.py`) and what finishes in a few seconds on one core (`tf replay
  info`, `triforce list`, `git`). When unsure: heavier than a build or a test goes through the queue. **The CPU, not the
  GPU, is what runs out** (the owner, Nov 17): the owner's player comes first (`play-zelda.py` simulates on 8 threads at
  the priority it was started with; jobs run at 15 and builds and suites at 10 below it). [+]
- **Every job is in the queue, shown with its progress** (the owner, Nov 13, Nov 18, Nov 23). The queue
  (`$XDG_STATE_HOME/triforce/queue.db`, else `~/.local/state/triforce/queue.db`; `triforce/jobqueue.py`) holds every job
  of every worktree: who (`Agent: A Task: T Sub-task: S`), the description, its state, its progress, and its log folder,
  named for the job: `<yymmdd>_<NNN>_<agent>-<task>-<subtask>`. `training-gui.py`'s Jobs list and `triforce job list`
  read it; the jobs that ended in the last 60 minutes are listed under "finished" and then leave by themselves. **The
  GUI draws a job's progress with widgets, never as text** (the owner, Nov 23: "the gui+you launching is 99% of my
  workflow"): a progress bar a counter, a build's and a test's steps with their states; the ASCII bar is `triforce job
  list`'s alone. Output meant only for a person at a shell may go (the owner accepts a plainer terminal). [+]
- Launch long jobs with `triforce job run --detach` ("The job queue"): a wrapper in a shell call or in your harness's
  background dies with the call or with you, and `( cmd & )` from a shell call gets killed.
- **Evaluations go through the batch runner, as one named group** (the owner, Nov 13): never a string of separate
  `triforce evaluate` / `eval-chain` calls. `triforce eval-batch NAME ...` (`triforce/eval_batch.py`) lists every
  evaluation up front in one log folder (`training.json` kind `eval-batch`), runs them one after another (or family
  evaluations side by side with `--jobs N` within `--parallel` cores) and the training GUI shows one group named NAME
  with a progress bar per evaluation. A failed entry is marked and the batch goes on (exit 1); SIGTERM marks the rest
  `interrupted`; running the same batch again skips what is done (an existing chain output, an evaluation file holding
  the same measurement; `--redo` measures again). **A chain plays 40 games at once by default, each on its own thread**
  (`cli.CHAIN_GAMES`; `eval-chain`, `eval-batch`, `triforce land`, `clean_games.py`): leave `--parallel` out. A served
  network's games mostly wait for its answer, so 20 play a third slower (`docs/performance.md` "What a chain costs"). [+]
- **The run plan: every retrain's work, phase by phase, and you keep it current** (the owner, Dec 8: "I should be able
  to tab over to that page and see 'here's what we are doing before the ppo phase can begin'"; `docs/run-plan.md`). Each
  version's plan (phases in order, work items, owners, dependencies, the queue jobs doing the work) is in `plan.db`
  beside `queue.db`; the training GUI's **Run plan** tab and the web view draw it, and `triforce plan export` writes it
  into the version's retrospective document. Write with **main's** CLI, `../triforce/.venv/bin/triforce plan ...` from a
  worktree (a worktree's own refuses to write), always with `--agent NAME` (your name, as for `triforce job`). Type an
  item as its number or key, never `#57` (the shell drops it). Read `triforce plan mine --agent NAME` when you start and
  `triforce plan show` for where the retrain stands.
  **Your duties:** `start ITEM` before you work on it; link every queue job of it (`triforce job run --item ITEM ...`,
  or `triforce plan link ITEM --job ID`); `note ITEM "..."` for what the lead should know (a finding, a changed plan, a
  number); `depend ITEM --on OTHER` when your work needs another item (another agent's fix too); `block ITEM --reason`
  the moment you wait on something outside the plan (the owner's ruling) and `unblock` when it clears; a job of yours
  that failed shows your item blocked until you answer it: `ack ITEM --job N --note "what you did"`, or link its
  relaunch with `--answers N`; an item whose linked jobs all complete (exit 0) checks itself off; `done ITEM --note
  "what came of it"` for work without a job, and for an item marked `--manual` (`add ... --manual` or `link ...
  --manual`: its result must be read first) once you have read it; `add PHASE "title" --after ITEM` for work you
  discover; `stop ITEM --reason` for work you put aside. Exit 2 is a refusal that says what to run instead; exit 3 means
  your own identical change was already made (someone else's is exit 2, naming them). Never use `--anyway` without the
  reason in it; act on another agent's item only on the lead's word, with `--for OWNER`. The lead owns the phases (add,
  move, gate, remove), cancels items, exports and backs up at every phase finished and at landing, and runs `triforce
  plan migrate` after a merge that changes its schema. The text the lead pastes into every agent brief:
  `docs/run-plan.md` "The brief snippet". [+]

### Comparing models

- **Compare models fairly:** re-evaluate the old model under the *current* yaml (hp distribution, one_room) before
  comparing, and rank by success **and** `mean_health_change` (per-room numbers are in `eval.json` `by_room`). A model
  that wins 3% more but takes twice the damage loses in a chain. **Single rooms don't decide a promotion; the chain
  does** (round 25). Measure the segments the family plays (1000 runs, clips on first), and report a number measured on
  seeds that were not used to choose it: the best of several noisy chains is biased up (`triforce select-checkpoint`
  does both). Two models on the same 1000 seeds differ by 2.2 points of noise (standard error of the paired difference;
  same seeds don't make different models' runs alike): about 5 points is a result, 2-3 points need 2000-5000 runs an
  arm; secondaries such as the hearts on entering a room are sharper.
  **What decides, in order (the owner, Nov 23):** the main metric is the segment's rate (the dungeon cleared, the game
  won). When two arms' rates are within noise of each other, the others decide, and each of them better is better (no
  fixed weighting yet): the hearts kept, how long Link holds his beams (the frame he first drops below full hearts),
  whether his shots hit and how many kills he makes from range, and the time taken (frames to ENTER each route step over
  the runs that entered it in both arms, so a death counts up to its last room; "we are competing with speedrunners so
  time matters, and not walking back around to enemies matters"). They never redeem a worse rate: "it doesn't matter if
  we run faster and die quicker". Report them beside the rate for every arm. [+]
- **Read results with `triforce stats`, not a script of your own** (the owner, Nov 23: one standard set of
  statistics for every agent's runs, in one place). Every chain, evaluation and training writes `<output>.stats.json`
  (a run dir's `train.stats.json`) and registers it under its job (docs/architecture.md "Run statistics"):
  `triforce stats list --agent A --since 24h`, `triforce stats show ID|PATH [--family F]`, and for an experiment
  `triforce stats compare BASE ARM...` (paired by seed, in the order above: the rate, hearts, beams held, shots that
  hit and kills from range, time to each step). An older output: `triforce stats ingest FILE --agent A --task T`
  (a job). **Read its flags first**: a red flag (a step or family never played, a network that made no decision,
  harvested states never drawn, runs short or ended in errors) voids the numbers until explained. A measure the
  file lacks is added to `run_stats.py` for everyone, not computed on the side.
- **An arm is "that run, except X", and the tool checks it** (the owner, Nov 23: two results were void because an
  arm silently differed from its base). Every training, chain and evaluation records a manifest of everything it
  consumed (`run.json` / `.meta.json` / the stats file: code and module, ROM, task with its `extends` chain, each
  data set with its file count and content hash, every network with its checksum and whether it has a hit head,
  arguments, seeds; docs/architecture.md "Manifests"). Start an experiment's arm with `triforce train ...
  --same-recipe-as BASE_RUN --except KEY,...` (a chain: `eval-chain --same-team-as BASE.jsonl --except FAMILY`): it
  refuses to start and prints every difference you did not name. Before reporting a comparison run `triforce
  manifest diff BASE ARM` and put what it prints in the report. An experiment's task file is its family's file plus
  the lines it changes (`extends: ../zol.yaml`), never a copy. `triforce job doctor [PATH]` says what is wrong with
  a worktree (a stale module, missing data links, behind main; red when the MAIN checkout's tracked files are
  edited). A job's **red flag** (in `triforce job list`, `history` and the GUI) means its numbers may not be what
  they claim: explain it before using them.
- **Chain segments** (20–40 runs each; several at once go in one batch: `triforce eval-batch NAME --chain 'd3: --from
  3_7cs_0 --runs 40' --chain ...`, or every segment of a route with `--chains TAG [--route R]`). **`d3first` (the main
  route, no `--route` needed; `eval_batch.D3FIRST_SEGMENTS`, its states `d3first_*` named bare):** `game-start` (the
  whole game from the start state; outputs from before Dec 2026 call it `full`, read as `game-start` by
  `eval_batch.scope_name` / `chain_file`, the only reader of the old name): `triforce eval-chain --runs 20`; the other
  segments' names and start states are `eval_batch.D3FIRST_SEGMENTS` (the list with 2.0.0.7's step numbers, and
  `d2first`'s, is in the long form). `--from`/`--stop-at` are checked before any run. Step numbers move
  whenever the route changes: list them (with each step's `way` and `stretch`) with `.venv/bin/python -c "from triforce
  import _native; [print(s) for s in _native.route_steps('d2first')]"` rather than trusting a number in a doc.
  `--power-on` starts from console power on instead of the `start` state (Game mechanics). A run ends `stuck`
  (`wrong-exit-limit`) on its 20th wrong exit into a tagged room, or (`bounce-limit`) on its 5th return in a row into
  the room before the last (back and forth between two rooms). [+]

## Environment

- Setup (README "Getting started"): `uv venv --python 3.12 .venv`, then `uv sync --locked --inexact
  --no-install-project --extra dev` (exactly `uv.lock`'s libraries, pytest and PySide6 among them; never `uv pip install
  -e`, which takes the newest of each) and maturin's build. **Every checkout runs the lock's torch, numpy and CUDA
  libraries** (Dec 26: another version's probabilities differ in their last bits): a venv that doesn't is the note
  `libraries` at job starts and in `triforce job doctor`, a manifest records them, and a new version comes in by a
  commit of the lock (`uv lock --upgrade-package`), never into one venv. Python 3.12; RTX 4090, 10 cores / 20 threads.
  ROM at `roms/zelda.nes`, `$TRIFORCE_ROM` or the shared store's `rom/zelda.nes`; `triforce job setup BRANCH` makes a
  worktree that reads the store. After changing
  any crate, rebuild the module: `triforce job build --agent A --task T` (`maturin develop --release`, niced; then
  the video's module `trivideo` in `video/py`, which zelda-map's room pictures and `video/`'s tools need; then
  `tf`, `cargo build --release -p triforce-tools --features zelda/zcore`, which the C proof of `zelda-asm/c` runs). The
  build stamps each module with the sources it was built from; the queued tools refuse a module without that stamp
  or older than its sources (round 40, `triforce.build`): rebuild with `triforce job build`. A stale `trivideo` is
  said on stderr when it is imported and as the note `video-stale` at job starts.
- **What plays the emulator (Dec 25): Zelda's own code as generated Rust** (`crates/zcore/src/units/`, written by
  `cargo run --release -p units -- write`, never by hand; the runtime is `zcore::units`), with the interpreter as the
  fallback and the judge: the same machine, every byte and cycle, at a fourteenth of the work.
  `TRIFORCE_ZCORE_UNITS=0|1|check` picks the interpreter, the units (default) or both with every frame compared; a
  manifest and a replay's META say which (`zcore`). A change to a chip in zcore is judged by the goldens on both engines; a
  change to the counters or deadlines changes `units.rs` too. Once a version, play some of its official games in `check`
  (docs/performance.md "Zelda's own code as Rust").
- **The console's timing (Dec 25): `V1` is every default; `V2` is built and off** (`zcore::Timing`,
  `TRIFORCE_ZCORE_TIMING=1|2`; docs/architecture.md, "The console's timing"). `V2` starts and runs as MesenCE 2.2.1, so
  a run plays there as the plain movie it is (`tf replay to-mmo`). A replay names its timing (version 9; older ones are
  `V1`) and plays on that console; a state holds none. The next generation turns the default, with the steps listed
  there. A change to a chip is judged on both timings and both engines.
- Tests: `triforce job test SUITE... --agent A --task T [--build] [--timeout 60m]`, the suites `python` (`pytest -q -n 8
  --dist worksteal tests`: eight processes, pytest-xdist; about a minute on a quiet machine, 7 minutes in one process:
  `-- -n 0`), `asm` (`pytest -q zelda-asm/tools`), `check` (`asm.py check`), `rust` (`cargo test --profile release-tests
  --workspace --features zelda/zcore`), `all` = the four; several run side by side as one entry, each one's output shown
  whole at the end (`test python asm check` leaves Rust out). **Every test run writes a timing log, not a printout**
  (the owner, Nov 23): `<yymmdd>_<NNN>_tests-<suite>[-<job>]/tests.jsonl` in the main checkout's `logs/`. `triforce
  test-times [--suite S] [--last N] [--json]` reads them together: the wall time run by run, each test's median and
  worst, the slowest, what grew. A test runs beside seven others: never a fixed port, a shared file outside its
  `tmp_path`, or a time bound that only an idle machine meets; session fixtures run once per worker. Every Python test
  fails after 15 minutes (`$TRIFORCE_TEST_TIMEOUT` seconds, `tests/conftest.py`), so a hang ends as a failure with its
  traceback; the queue's `--timeout` bounds a whole suite. Keep them green. Emulator changes: `tf ladder-golden` before,
  `tf ladder-diff` after (README); behaviour gate for emulator changes: `scripts/port_gate.sh LABEL`. [+]
- Training GUI: `uv run training-gui.py` (PEP 723 script; it also serves a read-only web view of the current runs on
  port 22222, every interface: `--web-port`, `--web-host`, `--no-web`, `--web-only` without a window or display;
  `play-zelda.py`, `create-video.py` and `zelda-map.py` run from the venv, which has PySide6 through the `dev` extra).
- **Shared things live in the shared store, `~/triforce-shared/`, outside every checkout; nobody writes there by hand**
  (the owner, Nov 23; `docs/data-layout.md`): the ROM, the data sets as named read-only snapshots, every network run
  (allocated by `triforce train`, sealed read-only when it ends), the teams, what each job filed, and each landed
  version's replays (`triforce land`). Look with `triforce store paths|data|runs|teams|summaries|outputs|log` and
  `triforce replays [VERSION]`. Play a team with `--team NAME` (default the current one), an experiment with `--team
  NAME+zol@d3first=RUN`; train with `--load family@route` or `--load FAMILY/RUN` (a continuation is a new run with a
  parent; an interrupted one continues with `--resume FAMILY/RUN`); read data by name with `--data KIND=NAME`. A tool
  files its outputs by job; a sealed run or a snapshot is never written. An old version's tree gets its `models/` with
  `triforce store view TEAM --into DIR`. [+]
- **Teams and teachers in the store** (`docs/data-layout.md`, `docs/store-paths.md`, `docs/lab.md`): runs as
  `<name>/<run>` with numbered checkpoints addressable as `<name>/<run>-itNNNNNN`; a team spec is `current` (the store's
  current team: 2.0.6.0's today) plus slots: `current+@GROUP=genN-GROUP/RUN` fills every member family of a group
  (`groups.yaml`; after the Wizzrobe split `@others` no longer covers `wizzrobe`: add `+@wizzrobe=...`); a later
  `+family@route=RUN` or `+@GROUP=` wins over an earlier one; `'+wallmaster@d3first[7x0d]=RUN'` (quoted: `[`) is a
  **room slot**, that one room by its own run over the family's and group's slots whatever the order written, a room the
  family doesn't play there refused; a base team's room slot must be named again or dropped (`=-`) when the spec sets
  its family's slot on that route; frozen worktrees refuse a stored team with one ("bad slot") (Dec 7;
  `docs/data-layout.md` "A team", `docs/lab.md` "A room slot"). Teachers train with `python -m triforce.lab.train --name
  genN-GROUP --run-id RUN --group GROUP [--load NAME/RUN or path]` (a `--load` of a network without a newer token group
  widens it with zero weights). [+]
- **The repository:** public on GitHub, `DarkAutumn/triforce`. Never commit the ROM, models or local paths (`/home/...`,
  `~/...`; a checkout is named relative, `../triforce`, and the machine's own places are named as they are:
  `~/triforce-shared`, `~/triforce-review`, `~/.local/state/triforce`, `/backup/triforce`): docs link to public repos or
  branches, scripts find the checkout through git, and provenance and replays record a checkpoint as
  `<specialist>/<run>/ckpt.pt`. [+]

## Game mechanics that matter for training

- **The annotated Zelda 1 disassembly is in the repo: `zelda-asm/`.** Start at `zelda-asm/README.md`. Look up a
  monster (`zelda-asm/docs/enemies.md`), an item (`docs/items.md`), a mechanic (`docs/mechanics.md`: movement,
  collision, screen edges and the screen wrap, doors, secrets, spawning, combat, saved state), a dungeon
  (`docs/level-N.md`: what to bring, the items and what they change, e.g. the level 4 ladder needed at once in room
  0x30, monsters, boss, route), a RAM byte (`docs/ram.md`) or a room's data (`docs/rom-data.md` and its listings)
  there before investigating from scratch. Levels 5-9 were written from the ROM only: check them in the game and
  update them when that level is worked on. Cite it as
  `asm:Name` (a label or RAM symbol;
  `python zelda-asm/tools/asm.py where Name` finds it, and translates an old upstream name or `file:line`;
  `asm.py check` verifies every `asm:` citation in the repo). Edit it only by its README's rules (never the code;
  renames through `asm.py rename`; `asm.py gen` and `asm.py check --final` afterwards).
  The same code as C (complete since Dec 25, all the code the game runs: `zelda-asm/c/STATUS.md`): `zelda-asm/c/` renders
  every routine as C, each proven against the original by `scripts/asmc/prove.py` (played, swept and forced calls
  recorded by `tf asmc-record` with `ZCore::step_instruction` / `ZCore::redirect`; mutation score with `--mutate`: a
  mutant is never killed by the clock alone); `scripts/asmc/protos.py` generates `c/zelda.h`; a change to a file is
  proven again by `scripts/asmc/BRIEF.md`. [+]
- **Monsters don't always chase Link; they often chase "shadow Link"** (the owner; `docs/ram-catalog.md` `$60–$62`,
  `asm:Mode5Play_UpdateWorld`). The actual instruction order copies current Link X/Y before flipping to the alternate
  mode, so normally it mirrors the current position even if Link moved (the upstream "last frame" comment was wrong).
  So a Link who stands still in a corner can send the whole room to the opposite corner for a long time. The owner watched
  the goriya model do exactly that in the Red Goriya room: Link in the top left not fighting, the Goriyas chasing
  shadow Link in the bottom right, no hits either way, "for ages". In training the room-stalling penalty does fire
  then (after 150 steps without a kill, item or damage taken: −0.01 to −0.02 per step), but it may be too weak;
  in a chain nothing stops it short of the runner's room budget (max(`max_steps`, 2000) steps).
- **Track how long Link lingers in a room, in every training run** (the owner, Nov 3). A long stretch without progress
  (kill, hit, pickup, getting closer to the objective, leaving) is a problem to investigate and fix, even when the
  success rate looks fine (Aquamentus: high success, yet Link walks back and forth after the kill). Watch
  `linger/max_steps`, `linger/tail_steps`, `linger/worst_steps` (and frames), eval's per-room summaries and chain
  `RoomRecord.linger`, alongside success, health and selected replays. Metric semantics are in architecture.md.
- **Natural RNG at every start** (round 22; decisions 2026-11-13): every start writes a natural RNG state (a phase of
  the game's cycle; the edge cell and fresh-room writes holdable; replays keep the phase). [+]
- **A run can start from console power on, and its only randomness is then one number** (Nov 11; `zelda::power_on`,
  `eval-chain --power-on [--name NAME] [--delay N]`). The game's random numbers (`$18–$24`) shift once per frame in
  every game mode and depend on nothing else, with a period of 32767 frames. So the run idles `delay` frames on the
  file-select screen before entering the name: **any delay**, and no memory is written (no RNG poke, no spawn-cycle or
  edge-cell draw). **Without `--delay` a run's delay is its seed in frame rules of 4 frames** (the owner, Nov 27: no
  random start windows; decisions 2026-11-27 and zelda-asm/docs/mechanics.md "The frame rule"): seed k waits 4k frames
  (`zelda::power_on::run_delay`), so the golden race's first run waits 0, then 4, 8, ...; the 250 test waits 0..996 and
  a 1000-run chain 0..3996 (evals and tests keep the early frame rules, "because that's how people play the game": the
  owner, Nov 28). **No cap below the register's period** (the owner, Nov 28; decisions 2026-11-28 "No cap on the
  power-on wait"): seeds 0..32766 wait 0 to 131,064 frames (36 minutes), one start per phase of the register at the
  first cave, and seed 32767 waits 0 again (`power_on::FRAME_RULES`), so `eval-chain` refuses a power-on chain that
  would play two seeds 32767 apart with models that don't draw. The frame rule: the sword cave's walk down moves Link
  only when `FrameCounter AND 3 = 0` (asm:Mode10Stairs_Update_Full). The idle frames are skipped through saved machine
  states (`triforce/states/power_on/idle_<frames>.state`, one every 2000 frames up to 130000: a run idles at most 1999
  frames itself); the run is the same with or without them. **Regenerate them with `python -m triforce.entry_states
  idle` whenever the state format or the emulator's behaviour changes** (`cargo test -p env --test power_on_idle` fails
  until then). The name is 1 to 8 of A–Z, 0–9 and space; a run refuses `ZELDA` (it starts the second quest;
  `emu-zelda.py --name ZELDA` plays it). [+]

## Versioning and replays (the owner, Nov 11; the third number and model compatibility redefined Nov 23)

- **One version, `MAJOR.MINOR.GEN.REV`, in the `VERSION` file** (2.0.6.0 since its landing; the bump is part of a
  landing; every version since 2.0.1.0 is in `docs/model-versions.md`). It
  is the single source: `triforce.__version__` and `_native.VERSION` read it, `pyproject.toml` and `uv.lock`'s entry for
  the project repeat it (a bump updates both: uv rewrites a stale lock in any checkout that runs `uv run`) and the Cargo
  workspace version is its first three numbers (`tests/test_version.py` checks all of them).
  - **A fresh generation breaks the ship of Theseus** (the owner, Nov 23): every network the version plays is trained
    from scratch by today's pipeline (route data, states, curricula, rewards, recipe): no weights carried from an
    earlier generation by continuing, warm-starting, converting or imitating its networks (a student may learn from the
    same generation's fresh teachers). It shows the approach is repeatable, not a hull rebuilt plank by plank. `MAJOR`,
    `MINOR` and `GEN` bumps all require one.
  - `MAJOR` changes only when the owner says so, with a fresh generation. **2.0 is said (Nov 19): the `d3first` route**
    (above, "Two routes"), landed Nov 20 as 2.0.0.0 (before this rule: its networks were carried over).
  - `MINOR` +1 for a big change (the owner, Nov 19: "We are going to drop the 'dungeon # is the minor version'. From
    here on, minor version bumps are big changes"), with a fresh generation. Through 1.9 it counted the dungeons the
    route completes (1.3 = three).
  - `GEN`, the **retrain generation** (the owner, Nov 23): +1, `REV` back to 0, for a fresh generation without a bigger
    change, e.g. 2.0.0.123 -> 2.0.1.0. Nothing else bumps it. (On record, decisions 2026-12-18 and 2026-12-19: 2.0.5.1
    was planned as a fresh generation under its own number, and became 2.0.6.0 when the bomb proximity changed the
    observation.) Until Nov 23 the third number was `COMPAT` (+1 on a change old models could not load); every version
    through 2.0.0.11 was numbered by that rule, none is renumbered, and none was a fresh generation.
  - `REV` +1 for every other change to what plays or how it trains: rewards, env or training code, networks continued or
    replaced within the generation, and an observation or action change, including one whose old models `triforce
    convert-model` widens instead of retraining them.
  - Doc, GUI and tool-only changes bump nothing. A bump is its own line in the commit that causes it. [+]
- **Whether a model loads is decided by its checkpoint's schemas, never by a version** (the owner, Nov 23).
  `registry.load_checkpoint` (every load: chains, evaluation, play, `--load` and warm starts, promote) refuses a model
  with `SchemaMismatchError`, naming its path, what differs and the version that trained it, unless its
  `action_schema_version` is `ACTION_SCHEMA_VERSION`, its network architecture (`model_config['arch']`, absent: `zelda`)
  is one `triforce.nets` builds, and its `obs_schema_version` is from `OLDEST_OBS_SCHEMA` to `OBS_SCHEMA_VERSION`, an
  older one's `model_config.obs_spec` a subset of today's `OBS_SPEC` (`registry.schema_problem`). An input change so
  bumps the schema it changes (`OBS_SCHEMA_VERSION` in `crates/env/src/observation.rs`, `ACTION_SCHEMA_VERSION` in
  `crates/zelda/src/actions.rs`); one that changes what an existing observation column means also raises
  `OLDEST_OBS_SCHEMA` (beside `OBS_SCHEMA_VERSION`) to the new schema; a new network is a new `arch`. Models of a schema
  no longer read are widened by `triforce --models-dir MODELS convert-model --promoted --out DIR` (or `convert-model
  RUN_DIR... --out DIR`; `triforce/convert.py`, extended for the change), which writes widened copies (source untouched)
  that act bit for bit as their sources (round 26's proof, decisions 2026-11-16), or retrained. There is no override: a
  model of another schema would misread its inputs. Today (2.0.6.0's code): action schema 5, observation schema 14 and
  no older one read (`OLDEST_OBS_SCHEMA` 14), `REPLAY_VERSION` 8, `TFZSTATE` version 7.
- **Every run dir carries a `version` file**, written when the checkpoint is saved: provenance (which code trained it),
  carried into numbered checkpoints, chain metadata, replays and `convert.json`; it decides nothing about loading, and a
  run without one loads like any other. `triforce stamp` and `--allow-incompatible-models`
  (`TRIFORCE_ALLOW_INCOMPATIBLE_MODELS`) went with the old rule (Nov 23).
- Tag releases `vX.Y.Z.R` on `main`. **Models are not checked in** (too large; kept in `/backup/triforce`, "Backups").
- **Replays are `TFREPLAY` files** (`crates/replay`, `triforce/replay.py`) with their own integer `REPLAY_VERSION`,
  independent of the repo version. Every format change bumps it (the owner, Nov 23: replays never need to be readable by
  older readers; today's is version 8, the split swing's of 2.0.5.0, and what each version added is in the long form); a
  reader refuses a newer replay by name and keeps reading every earlier version it can. `corpus/replays/` must keep
  verifying (`tf replay verify`, a cargo test): a deliberate break moves those files to `corpus/replays/retired/`, bumps
  `REPLAY_VERSION` and records new ones. Replacing a corpus file pins new facts: `crates/tools/tests/cli.rs`
  `the_replay_corpus_still_verifies` checks each named file's frames and version, so update it and run `cargo test
  --release -p triforce-tools --features zelda/zcore --test cli` with the swap. From 1.3.1.0 a `MachineState` layout
  change adds a decoder for the previous `TFZSTATE` version instead of refusing it (replays embed states). **`TFZSTATE`
  version 7 (2.0.3.0; the owner, Dec 3: "The observation's per-frame memory is saved in state files") changes no byte of
  the machine**: it adds sections beside it, of which the watch (`zelda::watch`, section `WTCH` with its own
  `SECTION_VERSION`) is the first; version 6 files load bit for bit and unwatched, a state the emulator alone writes
  carries no section, and nothing derived ever goes into `MachineState` (the rule sound follows, below;
  `docs/architecture.md` "State files": what a load keeps of a saved watch, what a new field of the watch must do, `tf
  state info`). Play (play-zelda with its live cell, zelda-headless, the golden path) is stochastic by default (one
  constant, `registry.PLAY_ACT`, since round 23 `temperature:0.5+relax:16`, the same rule as every `act` file). [+]
- **Recording and replaying** (`docs/architecture.md` "Replays", "Headless play and the golden path", "Watching"):
  `triforce eval-chain|evaluate --replays DIR`, `zelda-headless.py OUT [COUNT] [--wins-only|--deaths-only|--stuck-only]
  [--golden] [--clips on|off]`; optional streams `--streams rewards,keyframes`. **A replay says on its own what the
  agent was steered to, what it could do and what it chose** (the owner, Nov 23; version 2): every replay carries the
  objective and its role-labelled targets (TARGETS, `obs` or `reward-only`), the action mask with the rule behind each
  block (MASKS) and every decision (DECISIONS: the network, the action, the quantized distribution, the hit head's
  danger, the act mode's draw, the planner's vetoes), all named by its own META, which also describes each network that
  made a decision in it (family, run, checkpoint SHA-1, architecture, outputs; the rest of the team by name, run and
  checkpoint SHA-1) and a chain run's record. Keep it that way: a new target kind, role or network output is a new META
  name, never a filesystem path (`test_a_replay_holds_no_filesystem_path`), and what is computable from RAM is not
  recorded again. A chain's report and runs-250 record must be computable from its replays alone
  (`replay.chain_records`, `scripts/full_runs.py report --from-replays`, `stats --from-replays`). `play-zelda.py` plays
  replays: of runs it simulates in the background and files into queues (`best`, `success`, `stuck`, `died`, `random`,
  `golden`; `crates/theater`), or of the files of a PATH. Its simulations run unpaced on `--parallel` (8) cores until
  the queues are full: mind that next to a training round. [+]
- **Sound is computed beside the emulator, never inside it** (`crates/zcore/src/sound.rs`, `tracks.rs`,
  `docs/architecture.md` "Sound"): a `Synth` replays the APU register writes the bus notes. `MachineState`, state
  files, replays and training don't change with it, and must not: no sound state goes into `MachineState`. A
  replay that starts from a savestate therefore starts silent, each voice coming in with its next note. Music and
  sound effects apart (the owner, Nov 23: the songs vs everything else, the item fanfare and the end-of-level tune
  with the effects, the low-hearts beep on its own switch) come from the game's own sound driver run again beside
  the machine (`zcore::tracks`: its own 6502, one driver copy per track fed only its requests), never from the
  machine; with everything on the sound is the machine's writes through one synth, as it always was. `tf replay
  sound FILE --check` proves the tracks against the machine's driver. Building `triforce._native` now needs the
  ALSA headers (`alsa-lib`; `cpal`).

# Agent instructions (triforce)

Read this first, then `README.md` (setup, commands), `docs/architecture.md` (modules), and the newest
`docs/experiments/round*.md` (start with its Summary) plus `docs/experiments/backlog.md` (the long-term plan since
Nov 21: the program, the experiment queue, what to try next, in order; everything before that is in
`docs/experiments/backlog.old.md`, called `todo.md` before Nov 8: a "backlog" section named in an older document is
there).

## Where things stand (Dec 18)

- **Now: 2.0.5.0 landed (Dec 18): the fifth fresh generation's one network, `gen5-one/u2-s1`, the best model and
  the store's current team** (`docs/model-versions.md` "2.0.5.0"; `docs/retrospectives/2.0.5.md`). The regular
  boomerang never picked up, the split swing on (action schema 5, replay version 8), observation schema 13. The
  whole game from power on, two official sets of 2,500: **1,718 on seeds 0-2499 (68.7%), 1,615 on fresh seeds
  2500-4999 (64.6%), 3,333 of 5,000 (66.7%)**; the median win 31:44.4 (2.0.4.0 34:11.7), 3,313 wins inside 34:00, 75
  uncheated wins. **The best uncheated win 30:43.714 (seed 3138), under the owner's #50 target of 30:45**; the best
  win 30:20.9. **The goal is now an uncheated win under 30:00** ("Goal"). Dungeons from their entrance: 3 92.4%, 4
  99.3%, 5 91.8%, 7 94.6%, 6 98.8%, 8 97.8%, 9 86.6%. Where games end: Manhandla 3x4d 270, the Wizzrobes 9x10 159 and
  9x30 117, 7x28 96 (stuck), 8x3e 80 (Darknut wrong exits). Uncheated wins are few: the bomb economy without the
  boomerang, wall bombs cheated at 7x1a, 1x53, ox2c, 6x28, 7x19, 4x11 (the backlog).
- **Branches.** `main` is the r45 line at `f119adcc` since the landing (action schema 5, observation schema 13,
  replay version 8); r45-int's 2.0.5.1 work after it (the cave wait, the whirlwind return, the dock facing, Ganon's
  opening, the demonstration rewrite) is not on main.
- **Frozen worktrees.** 2.0.5.0's teachers trained from `../triforce-gen61` (stage 1), its PPO arms from
  `../triforce-gen63` (r45-int `f119adcc`); its official sets were played from `../triforce-land205` (the landing).
  2.0.4.0's is `../triforce-gen51`, the place to play 2.0.4.0 (`--team 2.0.4.0`), or a worktree at `v2.0.4.0`.
- **What main no longer plays:** every network not trained with the split swing offered (every 2.0.4.x and older
  network) on `d3first`; every older replay still verifies and plays.
- **The store team** `2.0.5.0` is 2.0.2.0's team with `gen5-one/u2-s1` in all 68 `d3first` slots (`--base 2.0.2.0`
  and every group's `@GROUP=` slot, Wallmaster's two room slots included; the default slots keep the old `d2first`
  networks). The teachers are `gen5-teachers`. Its replays: `triforce replays 2.0.5.0`; its statistics (the dungeon
  table, room statistics, record, speed card, kept runs) in `~/triforce-shared/replays/2.0.5.0/stats/`.

## Where things stood (Dec 13)

- **Now: 2.0.4.0 landed (Dec 13): the fourth fresh generation's one network, `gen4-one/u-s1`, the best model and
  the store's current team** (`docs/model-versions.md` "2.0.4.0"; `docs/retrospectives/2.0.4.md`). Observation
  schema 13, replay version 7. The whole game from power on: **623 of 1000 on fresh seeds 1000-1999 (2.0.3.0: 441,
  +18.2 ± 2.2 paired), 591 on seeds 0-999 (467, +12.4 ± 2.2)**; 9x76 reached by 709 (655), Dungeon 9 won by 87.9%
  of them (67.3%); 617 wins inside 37:00 (439), the median win 34:11.7 (33:56.1: about 15 s slower where both win),
  27 with nothing cheated (29). The golden race 31:45.162 with 5 cheated bombs (32:03.199 clean); the 250 test 152
  of 250 (123). Where games end: Manhandla 3x4d, Gleeok 4x13, the Darknuts' 3x69 and 3x59, Digdogger 5x24; in
  Dungeon 9, 9x10 and 9x52.
- **Branches.** `main` is the r44 line since the landing (action schema 4, observation schema 13, state format 7,
  replay version 7).
- **Frozen worktrees.** 2.0.4.0's PPO arms trained and it was measured from `../triforce-gen51` (r44-int
  `b2e4d2de`), its student from `../triforce-gen49` (`b3403cef`); 2.0.3.0's is `../triforce-gen46`, the place to
  play 2.0.3.0 (`--team 2.0.3.0`), or a worktree at `v2.0.3.0`.
- **What main no longer plays:** every network before 2.0.4.0 (observation schemas below 13); every older replay
  still verifies and plays.
- **The store team** `2.0.4.0` is 2.0.2.0's team with `gen4-one/u-s1` in all 68 `d3first` slots (`--base 2.0.2.0`
  and the fourteen `@GROUP=` slots, as 2.0.3.0's; the 38 default slots keep the old `d2first` networks). The
  teachers are `gen4-teachers`. Its replays: `triforce replays 2.0.4.0`; its segment chains of 1000 runs a scope
  (the dungeon-by-dungeon table, zelda-map's room statistics): the main checkout's `target/r56-chains/2.0.4.0-*`.

## Where things stood (Dec 8)

- **Now: 2.0.3.0 landed (Dec 8): the third fresh generation's one network, `gen3-one/a3-mwg-s1`, the best model and
  the store's current team** (`docs/model-versions.md` "2.0.3.0"; `docs/retrospectives/2.0.3.md`). The route has no
  red ring and no 0x47 heart; observation schema 12. The whole game from power on: **441 of 1000 on fresh seeds
  1000-1999 (2.0.2.0: 315, +12.6 ± 2.1 paired), 467 on seeds 0-999**; 9x76 reached by 655 (482); the median win
  33:56.1 (36:29.1), 439 wins inside 37:00 (248), 29 with nothing cheated (7). The golden race 32:03.199 with nothing
  cheated (35:47.447); the 250 test 123 of 250 (71). Where games end: Manhandla 3x4d, the Dungeon 9 Wizzrobes (9x30,
  9x10, 9x04), Ganon, Gleeok 4x13.
- **Branches.** `main` is the r42 line since the landing (action schema 4, observation schema 12, state format 7,
  replay version 6): `r42-int` is merged into it. `triforce/data_pins.yaml` is gone: trajectories `261205-gen11` and
  demonstrations `261204-gen6` are the store's current.
- **Frozen worktrees.** 2.0.3.0 trained and was measured from `../triforce-gen46` (r42-int `6b2b6273`); 2.0.2.0's is
  `../triforce-gen31`, the place to play 2.0.2.0 (`--team 2.0.2.0`), or a worktree at `v2.0.2.0`.
- **What main no longer plays:** every network before 2.0.3.0 (observation schemas below 12), so no older team
  loads and `--route d2first` does not play; every older replay still verifies and plays.
- **The store team** `2.0.3.0` is 2.0.2.0's team with `gen3-one/a3-mwg-s1` in all 68 `d3first` slots (made by
  `--base 2.0.2.0` and the fourteen `@GROUP=` slots; the 38 default slots keep the old `d2first` networks). The
  teachers are `gen3-teachers-d9`. A student's spec: `scripts/experiments/r52_one_team.py gen3-one/RUN --base
  2.0.2.0`. Its replays: `triforce replays 2.0.3.0` (the official sets are the whole game from power on only:
  `route-po-fresh` seeds 1000-1999, `route-po` seeds 0-999).
- **Pitfalls that still hold** (Dec 3 below, and training-mistakes M25-M29 from this generation): read a chain's
  `provenance.models` before its numbers, and fill both slots of a family (`+@GROUP=`, M29); read every checkpoint
  of a run, not the last (M26); judge an arm on fresh seeds when its starts were harvested from seeds 0-999.

## Where things stood (Dec 3)

- **Now: 2.0.2.0 landed (Dec 3): the second fresh generation's one network, `gen2-one/a4-dig-s2`, the best model and
  the store's current team** (`docs/model-versions.md` "2.0.2.0"; `docs/experiments/round41.md` "Summary"). The whole
  game from power on: **315 of 1000 on fresh seeds 1000-1999, 317 on seeds 0-999 (2.0.1.2: 222, +9.5 ± 2.0 paired)**,
  the median win 36:39.4 (37:32.4), 225 wins inside 37:00 (41). Behind 2.0.1.2 on one scope: Dungeon 6 from its
  entrance (the Wizzrobes). **Next:** 2.0.2.1 candidates by arm 4's recipe (`docs/experiments/backlog.md` "2.0.2.1
  candidates": the Wizzrobes free, then Gleeok, the Goriyas' 7x1b, Patra; the Dungeon 7 and 6 saved states' bags), and
  2.0.3.0 (decisions 2026-12-03).
- **Branches.** `main` is the r41 line since the landing (action schema 4, observation schema 11, replay version 5):
  the generation's code and the tools are one checkout again. **2.0.3.0's work is on `r42-int`** (worktree
  `../triforce-r42-int`): a piece of work is `triforce job setup NAME --from r42-int --agent NAME`, merged back by
  exact commit hash by the lead only, suites with `--build`. A 2.0.2.x arm branches from `main`. `r40-int` and
  `r41-int` are finished lines: nothing new goes there.
- **Frozen worktrees.** Trainings and measurements run from a worktree cut at a reviewed commit and never touched
  while a job runs from it (`triforce job setup genN --from <commit>`): 2.0.2.0 trained and was measured from
  `../triforce-gen31` (r41-int `173bb44d`); 2.0.1.2's is `../triforce-gen25` (`e5a97227`), the place to play 2.0.1.2.
- **What main no longer plays** (the schemas decide, never the version): every network before 2.0.2.0 is refused
  (action schema 3; observation schemas below 11), so **`--route d2first` does not play** (the team's 38 default
  slots are 2.0.0.x's: 34 networks on action schema 3, four on schema 1) and no older team loads (`--team 2.0.1.2`:
  refused at
  the first network). Every older replay still verifies and plays (`tf replay verify`, `play-zelda.py FILE`,
  `create-video.py`). An old version is played from its own code: a worktree at its tag (`triforce job setup
  v2012 --from v2.0.1.2`, or `../triforce-gen25`) with `--team 2.0.1.2` (`TRIFORCE_TEAM=2.0.1.2` for `play-zelda.py`),
  or `triforce store view 2.0.1.2 --into DIR` and `--models-dir DIR`.
- **The store team** `2.0.2.0` is 2.0.1.2's team with `gen2-one/a4-dig-s2` in all 68 `d3first` slots; the 38 default
  slots keep the old `d2first` networks, kept and unplayable. The stage-1 teachers are `gen2-teachers-b`. A student's
  spec: `scripts/experiments/r52_one_team.py gen2-one/RUN --base 2.0.2.0`. Its replays: `triforce replays 2.0.2.0`.
- **Pitfalls that still hold** (the Nov 28 block below has each in full): edit only by absolute path under your own
  worktree and commit with `commit.draft(repo=...)`, never in main; every `eval-batch` job its own NAME, `--desc` ≤
  120 characters, read a detached job's log the moment it starts; `triforce job build` after merging Rust changes
  and suites on a merge with `--build`; ship a teacher's last healthy checkpoint (`python -m triforce.lab.health`);
  rehearsal undoes freed keys (carry a freed key as a free family, out of `--rehearse-keys`); the preflight before
  every training stage (`docs/training-preflight.md`). **New from 2.0.2.0:** the whole game from power on is the
  judge, since the Dungeon 7 and 6 saved states carry bags the game never brings (training-mistakes M24); a network
  picked on seeds 0-999 is confirmed on fresh seeds 1000-1999 before it is quoted; a freed key needs about a third
  of the games and starts harvested from whole games (round41.md §7); a commit that changes `VERSION`,
  `pyproject.toml` or `Cargo.*` makes the built module stale, so build again after the commit (every tool refuses
  until then).

## Where things stood (Nov 28)

- **Now: 2.0.1.0 landed (Nov 27): the fresh generation's one network, `gen1-one/c1-768`**, a 768-wide `hitnet`
  copied from the fourteen stage-1 group teachers (trained from scratch, `triforce/groups.yaml`) and corrected once on
  its own states (decisions 2026-11-27; `docs/experiments/round40.md` "Summary" and "Stage 2";
  `docs/model-versions.md` "2.0.1.0"). Its 1000-run chains against 2.0.0.15, paired: every dungeon better or level
  from both starts (from the previous triforce D3 43.2 → 73.5%, D4 45.8 → 79.9%, D6 18.2 → 73.6%, D9 22.6 → 41.6%);
  **the whole route 133 of 1000 (13.3%; 2.0.0.15: 3), 18 inside the north star of 37:00, the best without a
  cheated item 36:49.578.**
  **2.0.1.1 landed Nov 28 for comparison, not best** (`gen1-one/ppo-d3all-man0-reh3`: PPO on Dungeon 3 with the
  critic at 0.05, the teachers held but on Manhandla, the network's own arrivals, rehearsal ×3; round40.md §7b,
  `docs/model-versions.md` "2.0.1.1"): D3 +11, the whole route 132 of 1000, level.
  **2.0.1.2 landed Nov 28: the best model and the store's current team** (`gen1-one/ppo-d9-a8-free3`, PPO on Dungeon 9
  from 2.0.1.1, round40.md §7c): Dungeon 9 +20 from the leg; **the whole game from power on 222 of 1000 (2.0.1.0: 139,
  +8.3 ± 1.7)**, golden race 34:39.093, fastest zero-cheat win 36:47.348; the leg from Dungeon 5 to Dungeon 7 down
  (−6.5 against 2.0.1.0, 7:0x1b and 7:0x1c). Official measurements run the whole game from power on, on the early
  frame rules (decisions 2026-11-28).
  **Next:** Ppo55's arm 12 (a second Dungeon 9 round, trained), then the Dungeon 7 leg (two seeds an arm), then the
  Aquamentus fights (Link wanders after the kill: a narrow 2.0.1.3 if it is learned behaviour). The owner's check-in
  file is `target/owner-review/CHECKIN.md` in the main checkout (only what's new since he last read it; older ones
  beside it).
- **Branches and worktrees for the generation.** `main` holds the 2.0.0.16 team and the tools; **all generation work
  is on `r40-int`** (worktree `../triforce-r40-int`, the integration branch; `r40-gen` points at its last green
  commit). A piece of work is a branch from r40-int in its own worktree: `triforce job setup NAME --from r40-int
  --agent NAME` (`../triforce-NAME`, venv and build included). r40-based branches keep `triforce/data_pins.yaml`
  **deleted** (main has it, pinning `trajectories: 261124-gen2`; never bring it into r40-int). Order: build → the
  lead's review (a reviewer agent for anything large) → merge by exact commit hash into r40-int → `triforce job
  build` (if Rust changed) → `triforce job test python rust check` → push → then run. **Trainings and long
  judgements run from frozen worktrees** cut at a reviewed commit (`triforce job setup genN --from <commit>`,
  `../triforce-gen7` … `gen14`): never merge, rebuild or edit a worktree while a job runs from it. Only the lead
  merges. Run the generation's tools (`triforce judge`, `--team` with `@GROUP` slots, `triforce.lab.train` with
  groups) from an r40-based worktree: main's copy is older.
- **The shared store** (`~/triforce-shared/`; `docs/data-layout.md`, `docs/store-paths.md`, `docs/lab.md`): runs as
  `<name>/<run>` with numbered checkpoints addressable as `<name>/<run>-itNNNNNN`; a team spec is `current` (2.0.0.15's
  store team) plus slots: `current+@GROUP=gen1-GROUP/RUN` fills every member family of a group (`groups.yaml`; after
  the Wizzrobe split `@others` no longer covers `wizzrobe`: add `+@wizzrobe=...`); a later `+family@route=RUN` or
  `+@GROUP=` wins over an earlier one; `'+wallmaster@d3first[7x0d]=RUN'` (quoted: `[`) is a **room slot**, that one
  room by its own run over the family's and group's slots whatever the order written, a room the family doesn't play
  there refused; a base team's room slot must be named again or dropped (`=-`) when the spec sets its family's slot
  on that route; frozen worktrees refuse a stored team with one ("bad slot") (Dec 7; `docs/data-layout.md` "A team",
  `docs/lab.md` "A room slot"). Teachers train with `python -m
  triforce.lab.train --name gen1-GROUP --run-id RUN --group GROUP [--load NAME/RUN or path]` (a `--load` of a network
  without a newer token group widens it with zero weights). Chains of a team: `triforce eval-batch NAME --team SPEC
  --chain 'SEG: --runs N --act model --route d3first --from STATE --stop-at step:N'`, through `triforce job run
  --express --detach` (`--desc` ≤ 120 characters: r40-int's tool refuses a longer one loudly, main's `--detach`
  only in the unit's log), then `triforce job wait UNIT`.
- **Before every training stage, the preflight (Dec 2):** `docs/training-preflight.md` is the checklist consulted
  before every teacher, stage-2 step, PPO arm and landing measurement: its card gives the commands per stage (the
  read-only `scripts/training_starts.py`, `training_inputs.py`, `track_probe.py`, `room_arrivals.py`, run from the
  worktree that trains), and each item the reference tables of 2.0.1.0's and 2.0.2.0's runs to compare with
  (differing from them is fine when you know why). `docs/training-mistakes.md` is the ledger behind it: a hindsight
  mistake in what a training consumed or how it was judged that cost a run, hours of training or a version's numbers
  (not an experiment result; see its header) goes there the day it is found, and, if a check would have caught it,
  into the checklist too.
- **The start rules for 2.0.3.0 (the owner, Dec 3; built by Starts65, nothing run):** every `d3first` task draws its
  hearts and bombs as `specialists/d3first/_generation.yaml` says or gives the reason in
  `ram_randomization.reasons`; the generation draws half the seed resets' hearts and bombs from the table refitted
  from `arrivals_from: 2.0.2.0`'s whole games (`chain_hp`, `chain_bombs` 0.5: the owner, Dec 4, question 28), and
  until that table exists **a training of any `d3first` task is refused at launch** (`inputs.check_arrival_table`;
  an arm that must train sooner states `chain_hp: 0`, `chain_bombs: 0` with reasons in its overlay); a seed door the
  refitted table falls back at is declared by the table (after a route change) or the task (`fallback_doors`);
  staged kills (`room_kills`) are off, and the loader refuses one without its `room_kills_evidence` (what was
  staged: `_staged_kills_off.yaml`; goriya's staged 7x49 track is untracked); `scripts/training_starts.py` exits 1
  on either (`tests/test_starts.py` too). Once 2.0.2.0 has landed, as queue jobs: `python -m triforce.arrivals
  harvest --model 2.0.2.0 --out DIR` (its whole games' arrival states, from the replays; a task draws them at its
  own `harvested_fraction`), `python -m triforce.chain_hp --model 2.0.2.0` (the hearts and bombs table by door,
  each arrival placed by its own record on today's route, never by step number: run it after route65 is merged;
  committed, it is the generation's draw with no other edit); a segment is measured both ways with `eval-chain
  --from STATE --arrivals SET` (`python -m triforce.arrivals plan`, `compare`).
  docs/lab.md "What a generation's tasks start from".
- **Pitfalls found Nov 27:** give every `eval-batch` job its own NAME (one name over several jobs is refused as a
  duplicate entry); `eval-batch --teacher` adds its own scope entries, so don't combine it with a `--chain` of the same
  scope (use `--team`); read a detached job's log the moment it starts (a refused job only says so there); after
  merging Rust changes run `triforce job build` before `triforce job test`. A numbered checkpoint is a store run
  (`NAME/RUN-itNNNNNN`) only once a `--teacher` or `--with ...@itN` has made it: naming it in `--team` before that
  fails at once with only the team line in the job's log (make it with a 2-run `eval-batch --teacher
  GROUP=NAME/RUN@itN --scopes dN --runs 2` through the queue).
- **Pitfall found Nov 28: edits landing in the main checkout.** A subagent's tools start in the lead's directory,
  the main checkout, so a relative path (`crates/zelda/src/executor.rs`) and every path a review or doc names under
  `/home/leculver/git/triforce/` is main's copy, and the eval `commit` helper commits to the repository of that
  directory: four agents edited main by mistake on Nov 28, one of them committing on main. Edit only by absolute path
  under your own worktree (`/home/leculver/git/triforce-<branch>/...`) and commit with
  `commit.draft(repo="/home/leculver/git/triforce-<branch>")`; if an edit lands in main anyway, undo exactly your
  lines with the edit tool and tell the lead: never run `git checkout`, `restore` or `reset` in main (its uncommitted
  files, such as `uv.lock`, are the owner's). Suites on a merge run with `--build` (a module older than its sources
  refuses every tool, and the suite fails by the dozens with `SystemExit: 2`).
- **Pitfall found Nov 28: a teacher that collapsed at the end of its run** (Aqua57). Two of the fourteen gen1 teachers
  shipped a final checkpoint that had collapsed in its last 5-8% of iterations, and success alone hid it (Link still
  finished the room, slowly): `gen1-boss-aquamentus/s1r` (1x35 at it678: Link wanders ~10 s after the kill in every
  network since) and `gen1-ganon/s1r` (9x42 in its last 12 iterations; healthy: `gen1-ganon/s1r-it720`; 2.0.1.2 freed
  Ganon from it). Since TeacherCheck58 the check is automatic (docs/lab.md "A teacher's health"): `lab.train` writes
  `health.json` into every run it finishes, `python -m triforce.lab.health RUN` prints each checkpoint's verdict (each
  room's success and long tails, after-kill times and aimless frames against its best so far) and the last healthy
  checkpoint, and every teacher consumer refuses a flagged checkpoint unless `--allow-unhealthy-teacher` names it.
  Ship the last healthy checkpoint (its file, `<run>/checkpoints/itNNNNNN/ckpt.pt`; `eval-batch`: `FAMILY/RUN@itN`),
  never override to ship a flagged one.
- **Pitfall found Nov 28: rehearsal undoes freed keys** (Aqua57). `lab.train`'s default rehearses every key outside
  `--families` toward the cache's stored teacher labels at ×3, so a narrow PPO arm pulls keys that an earlier arm
  freed and improved past their teachers back to them (and to a collapsed teacher's labels): the Aquamentus arm a1
  gave back all of 2.0.1.2's Dungeon 9 gain (D8 triforce to the end 40.0% against 62.7%) and its 6x3a gain. Keep a
  freed key as a free family on its task, or leave it out of `--rehearse-keys`; never rehearse a key whose teacher
  collapsed.
- **2.0.1.x is closed (the owner, Nov 28 evening)**: 2.0.1.2 is the generation's final model (22.2% of whole games
  from power on); the Aquamentus arm and Dungeon 7's arm 14 were measured, not landed (round40.md §7c, §7d). Work
  moves to 2.0.2.0 on `r41-int` (decisions 2026-11-28 "What goes into 2.0.2.0").
- **Talking with the owner:** when he says "talk first" or "not a directive", make no edits and send no instructions
  to agents until he is satisfied; talk big changes through with him before creating agents.

## Where things stood (Nov 22)

- **The program since Nov 21 (the owner; `docs/experiments/backlog.md`, decisions 2026-11-21 "The program"): the
  corrected d3 route, played by one network.** Two things at once, both needing retraining, in many rounds of
  experiments and not one attempt. **(1) The route `d3first` is replaced** by the owner's corrected order:
  Dungeons 3, 4, 1, 0x2c's heart, 0x2d's rupees, Dungeon 2, 0x0f's 100 rupees, Dungeon 5, the recorder to Level
  4's screen, the raft to 0x55, a wrong warp there to the meat under the Armos (0x34), the arrows, Dungeon 7 (wood
  sword, 9 containers), the world wrap at 0x60, the hearts at 0x5f and 0x2f, a wrong warp at 0x3f into the
  graveyard, the magic sword, Dungeons 6, 8, 9 (0x47's heart and the red ring kept; no blue candle). Both wrong
  warps are a whirlwind carrying Link over a dock (found in the disassembly and reproduced in the emulator, Nov
  21). **(2) Fewer networks, toward one:** the end goal is the game beaten on that route by a single network (a
  handful is acceptable; one body with heads chosen by the route step is one model); the observation, the
  architecture and the training method are all open to experiment ("You may change the observation drastically
  [...] you have full access to the game's ram"), with a hit-prediction head inside the network as the first
  design idea (the guard of round 35, made a piece of the network; look-ahead in training only). The scale to
  think in: the world-record holder's 252 completions in 13,135 attempts. Bombs are never bought (drops only); a
  required wall's missing bomb is still cheated and counted, for now; what the game can answer is found in the
  emulator, not asked. The route landed in 2.0.0.5 (next bullet); retraining has not started.

- **2.0.0.7 (Nov 22; round38.md "0x2d dropped"; decisions 2026-11-22 "2.0.0.7"): 0:0x2d's bomb-wall rupee cave left
  `d3first`** (the owner's second route change): 0x2d is crossed W → S, 0x3d's Armos cave stays; 290 steps, every
  step after 90 two lower than 2.0.0.6's; steps 89-153 and the D5 / out-of-Level-5 / D7 entries rebuilt (855
  states, audit clean); `d2first` identical (100 runs). Today's 51 networks, not retrained, 1000 runs a segment:
  to Level 2 99.1% → 98.3% (620 frames shorter), `d2` 98.4% → 99.3%, Level 5 to Level 7 78.9% → 83.1% (the new
  state's purse and bombs, not the code); Dungeon 2 entered with 3.07 bombs (2.02); from the start 28 of 1000 take
  Dungeon 2's triforce (21). Rupees cheated at the shops: none before; now 137 of 196 runs carrying their own purse
  are a few rupees short at the arrows (2.2 a run). The golden race wins three of three (325 runs); the corpus's
  `golden-d3first-51-networks` is replaced (160,248 frames, two wall bombs and one key cheated).

- **2.0.0.6 (Nov 22; round37.md "The owner's bomb rules"; decisions 2026-11-22): the owner's bomb rules on
  `d3first`** (`bomb_rules:` in routes.yaml: bombs a weapon only in dungeon rooms the route fights, none but the
  wall's in 3:0x5b, a room's bombs fought for with 7 or fewer and then taken for the visit, dropped bombs the
  targets below the bag, the 10th kill's bomb always), and 2:0x5e crossed on `d3first`. Today's 51 networks, not
  retrained: weapon bombs in crossings 1.94 → 0 a run, cheated wall bombs 0.66 → 0.30 a run; `d3` −1.5, `d4` +2.6,
  `d2` −1.4 points, the rest unchanged within noise. 7:0x1b measured both ways (the floor lands; the crossing
  override commented). `d2first` identical. 0:0x2d's rupee cave (the owner's second route change) came in 2.0.0.7.

- **2.0.0.5 (Nov 22; round36.md "The corrected route"; decisions 2026-11-22 "2.0.0.5"): the corrected `d3first` is
  the route.** 292 steps in the owner's order (above), `d2first` untouched (its step list and a 100-run chain
  identical to `main`'s before the landing). **Nothing retrained: today's 51 networks.** Hearts 7 / 8 / 9 at Levels 2 / 5 / 7 and 12
  at the magic sword; 861 entry states (steps 90-216 rebuilt on three chains, `entry_states audit` clean). **The
  recorder's plays were found by search** (the whirlwind's index, `$523`, is one chain over the route; out of Level
  5: two facing S; 0x55 in the water: N, a one-frame turn W, play; 0x3f beside the dock: N twice; out of Level 6:
  turn up, then two; out of Level 8: one S); the owner's remembered counts ("twice" at 0x55, "once" at 0x3f) fit no
  index history of this order. **The two dock warps are a macro the engine plays once Link is on the dock step**
  (`zelda::session::dock_warp_mask`: MOVE S off the dock, CLIP N where the block clip is legal, RECORDER on the
  water spot, which plays the whole sequence; SWORD S from the dock while a monster stands below, WAIT on the spot
  while a shot flies; a wrong landing ends the run `dock-warp-missed`). Baseline, models alone, 1000 runs a segment
  from its entry state (300 where marked): D3 23.2%, D4 18.5%, D1 93.3% (300), the leg to Level 2 99.1%, D2
  99.8%, to Level 5 100%, **D5 31.2%** (8 bombs brought; 7.0% in 2.0.0.3's order), **Level 5 to Level 7 78.9%**
  (the 0x55 warp; 31.7% before the dock's sword strike and wait), **D7 13.1%** (9 containers, 2 bombs: goriya at
  7:0x1b loses 689 a 1000), **Level 7 to Level 6 22.4%** (ow-lynel at 0x50 and 0x60), D6 36.4%, **out of Level 6
  32.0%** (300; ow-lynel walks back into Level 6), D8 40.0% (300), D9 51.3% (300); from the start the D3, D4, D1
  triforces as before (23.5%, 4.5%, 3.8%), 30 take Dungeon 2's, 6 Dungeon 5's, none ends the game. **The golden
  race from power on wins three of three** (411 runs together; tries per segment D3 6/9/4, D4 4/38/7, D1 1/3/4, D2
  1/2/2, D5 12/3/7, D7 with the 0x55 warp 29/64/42, D6 with the 0x3f warp and the sword 39/15/38, D8 16/13/16, D9
  25/6/5); the shortest (152,051 frames) was the corpus's `golden-d3first-51-networks` until 2.0.0.6 replaced it
  (180,118 frames, under the bomb rules; 2.0.0.7's, 160,248 frames, without 0x2d's cave, replaced that one;
  `single-run-d3first-old-order-51-networks` stays: a single run on
  2.0.0.3's order). The lab's yardstick was re-made on the corrected route's states and harvested
  entries (`docs/lab.md` "The yardstick"). What the baseline leaves open, in the order it costs the route:
  backlog Track R.

- **2.0.0.3 (Nov 21; round35.md "The checkpoint"; decisions 2026-11-21 "2.0.0.3"): the owner's checkpoint. Nothing
  runs; the work waits for his direction** (backlog.old.md "Where the work stopped"). Two calls of his: **no bag of bombs**
  ("Don't blindly add 8 bombs. The goal is a win without a cheated bomb."): `d3first`'s Dungeon 5 entrance grants
  nothing any more and no route grants anything (the wall-bomb rule stands: a required wall with no bomb in hand is
  given one, counted); and **the learned guard waits** (a second network that predicts from the observation
  whether an action gets Link hit and vetoes it at play, with no look-ahead when the game is played: "a good idea,
  but I want to dig into a bigger picture thought about model construction"; branch `r35-guard`, stopped before
  its first chain, nothing on `main`). Without the bag (`r35nobag-1k`, seeds 0-999): Dungeon 5 from its entrance
  33.0% → **7.0%** (-26.0 ± 1.7; the Olive Garden 811 per 1000 entering, fought with no bombs; the planner beside
  58.0%); from the start the route is run for run 2.0.0.2's to Level 5, 6 runs take Dungeon 5's triforce (12), and
  **one single run of 1000 ends the game**, the route's first (`corpus/replays/single-run-d3first-old-order-51-networks.tfreplay`). The
  golden path from power on still ends the game, three of three, 161 runs together (Dungeon 5's segment in 7, 11,
  13 runs); the corpus's `d3first` golden replay was then one of them (172,188 frames; 6 cheated wall bombs, 2
  rupees, nothing from a bag). No golden path is free of cheated bombs: six walls are cheated in every one (3:0x5b's
  last pass, 1:0x53, 0:0x2c, 0:0x2d, 5:0x66, 5:0x65). Round 35's Dungeon 3 trainings were stopped unmeasured (run
  dirs in `models/`, not promoted). Every worktree is removed (data under `target/worktrees/`).

- **2.0.0.2 (Nov 21; round34.md "2.0.0.2"; decisions 2026-11-21): the two late round-34 runs.** darknut
  `r34d5-dg-s362` (the Olive Garden) and boss-digdogger `r34d7b-dig-s1` (Digdogger at the route's hearts) promoted
  `--route d3first` on the 2.0.0.1 team; no code or route data changed. The chains of record `r35land-1k` (seeds
  0-999, paired with 2.0.0.1's): Dungeon 3 18.0% → 23.2% (+5.2 ± 1.8; the last pass 3:0x5b 255 → 117 per 1000
  entering), 5 27.4% → 33.0% (+5.6 ± 2.0; the Garden 360 → 343, 5:0x24 170 → 101), 7 38.7% → 42.3% (+3.6 ± 2.0;
  7:0x1c 212 → 154). From the start, single runs take Dungeon 3's triforce in 23.5% (22.7%, within noise: Manhandla
  takes the runs the last pass saves), Dungeon 4's in 4.5% (2.8%), Dungeon 1's 3.8% (2.3%), Dungeon 5's 12 of 1000
  (3), one Dungeon 6's; none ends the game. The golden path from power on ends the game three of three in 50, 105,
  53 runs (51, 71, 60). The planner beside ends it in 20.3% of 300 (25.0%, -4.7 ± 3.5, within noise), its Dungeon 5
  worse (59.0% → 47.7%, -11.3 ± 4.1: 5:0x37 stalls and deaths over the new darknut). Still open: Manhandla (527 per
  1000 entering at 1.62 hearts), the Garden (343; the planner 33-50), Gleeok (736), 7:0x1b and 0x1c (148, 154).

- **2.0.0.1 (Nov 21; round 34, `docs/experiments/round34.md`; decisions 2026-11-21): `d3first`'s wood-sword
  dungeons, segment by segment.** Eight new route runs (`promoted.d3first`): zol `r34d3-zol-s341`, stalfos-keese-gel
  `r34d3-skg-s341`, darknut `r34d3-dark-s341` (Dungeon 3), vire `r34d4-vire-s1`, like-like `r34d4-like`, boss-gleeok
  `r34d4-gleeok4-s1-it2877` (Dungeon 4), wallmaster `r34d7-wall-s3`, boss-aquamentus `r34d7-aqua-s1` (Dungeon 7 and
  Dungeon 1's boss); `d3first_4_71s_*` rebuilt from chain arrivals (bombs 5/1/7, 2 keys); Dungeon 7 keeps the bag
  (`d3first`: reserve 8 from its entrance; 7:0x1b's floor 2 then, 8 since round 37); a training config may end a
  truncation (`no-damage`, `max-steps`, `no-room-progress`) as a failure (training only). The chains of record
  `r34land-1k` (seeds 0-999, paired with 2.0.0.0's): Dungeon 3 12.6% → 18.0% (+5.4 ± 1.6), 4 6.2% → 18.5% (+12.3 ±
  1.4), 1 89.6% → 92.7% (+3.1 ± 1.3), 5 24.0% → 27.4% (+3.4 ± 1.9), 7 9.4% → 38.7% (+29.3 ± 1.8); `post-d1`, `d8`
  and `d2first`'s `d7`/`d4` run for run as 2.0.0.0. From the start, single runs take Dungeon 3's triforce in 22.7%
  (13.6%), Dungeon 4's in 2.8% (0.4%), and three pass Dungeon 5. The golden path from power on ends the game three
  of three in 51, 71, 60 runs (88, 95, 64). Darknut's last-pass run `r34d3-dlp-s353` was taken back at the landing
  (`d5` -4.8 ± 1.8: the Olive Garden); darknut `r34d5-dg-s362` and boss-digdogger `r34d7b-dig-s1` qualified after the
  chains had played and wait for the next release. Still open: the Olive Garden (360 runs lost per 1000 entering),
  Manhandla (553 at 1.56 hearts), Gleeok (736, reached 1.45 hearts poorer than the planner), Digdogger's 7:0x1c.
  The planner beside ends the game in 25.0% of 300 runs from the start (2.0.0.0: 17.7%).

- **2.0.0.0 (Nov 20; rounds 32 and 33, `docs/experiments/round32.md`, `round33.md`; decisions 2026-11-20 "2.0.0.0:
  `d3first` is the main route"): two routes, `d3first` the main one.** `d3first` (304 steps, `docs/routes/d3first.md`)
  is the speedrunners' order: the wood sword until the magic sword (no white sword), Dungeons 3, 4, 1, 5, 2, 7, the
  magic sword (0:0x21's cave, step 206), 6, 8, 9, by screen scrolls, recorder warps, the blue candle, three
  secrets, heart rock's containers, the ladder, the raft and 0x47; the dungeons are `d2first`'s (routes.yaml
  `blocks:`). **The owner's condition is met: a golden path from console power on, the models alone, reaches the
  ending** (three races of three, 176, 135 and 91 runs; on the landed code and team, no `--route`, three of three
  again, 88, 95 and 64 runs, round32.md §13; the first of §11 was the corpus's `d3first` golden replay then,
  153,308 frames). `registry.MAIN_ROUTE = 'd3first'`: `play-zelda.py`, `zelda-headless.py`, the golden path,
  `eval-chain`, `eval-batch --chains` and `r56_chains.sh` play it when no route is named; `d2first` by `--route
  d2first` (the engine's `DEFAULT_ROUTE`, the route of bare state names, stays `d2first`). **The team:** every
  family's default `promoted` run plays both routes (`d3first`'s steps from the magic sword on by its `late.d3first`
  where it has one, round 38); fifteen families have a route run, `promoted.d3first`, that
  plays only `d3first`'s steps 0-205 (the wood sword's half, routes.yaml `own_models_until: {waypoint: sword}`;
  `triforce list` shows them): zol `r32d3-zol`, darknut `r32d3-dark2-s44`, boss-manhandla `r32d3-manh`, vire
  `r32d4-vire2-s1`, like-like `r32d4-like2`, boss-gleeok `r32d4-gleeok2-s1-it2517`, boss-digdogger `r32late-dig`,
  gibdo `r32late-gibdo`, ow-moblin `r32late-moblin`, ow-leever `r32d1-leever`, ow-zora `r32d1-zora`, ow-tektite
  `r32d1-tektite`, goriya `r32d1-goriya`, stalfos-keese-gel `r32d1-skg`, ow-octorok `r32turn-oct-s34` (the
  recorder's turn out of Level 2). **Cheated and counted** (no key ever): bomb walls (a room's grant, BOMB only toward
  the wall), until 2.0.0.3 the bag topped up to 8 at Dungeon 5's entrance (`grant: {bombs: 8}`, step 97: the Olive Garden's
  weapon), rupees at the candle shop and for the arrows while 8:0x4c's Pols Voice or Ganon lives. **Measured** (the
  chains of record `r32land-1k`, round32.md §12, seeds 0-999, models alone; no rate bar): the legs 98.7-100%,
  Dungeon 3 12.6%, 4 6.2% (Gleeok), 1 89.6%, 5 24.0% (the Olive Garden), 2 100%, 7 9.4% (7:0x1b), 6 35.2%, 8 37.8%,
  9 48.9%; single runs from the start take Dungeon 3's triforce in 13.6% and none passes Dungeon 5; the planner ends
  the game in 17.7% of 300. A run of every segment cheats 5.94 bag bombs, 4.96 wall bombs, 28.3 rupees, no key.
  **Not measured:** only that `d3first_4_71s_*` hold fewer bombs than runs bring (4.3), so the `d4` segment cheats
  1.27 wall bombs a run. `d2first` (round 33): wizzrobe `r33w-s93`, vire `r33-vire-s95` and like-like `r33-like-s83`
  are the defaults (Dungeon 6 +8.2 ± 2.0, Dungeon 9 +40.6 ± 2.0 against 1.9.0.1; the full route ends the game in 4
  of 1000 runs, its first; lanmola `r33-lanmola-s80` not better, `r79b-lanmola` stays).

- **Rounds 30 and 31 (Nov 19-20; landed together as 1.9.0.1, `docs/experiments/round30.md` "The landing",
  `round31.md`):** the owner's eight phase IX changes to `d2first` (now **354 steps**): Dungeon 1 out of 1:0x73 by
  its S door and back in (steps 46-48, the trip; 0:0x37 `cave → cave`), 0x72, 0x74, 0x52, 0x42 left out, 0x53's N
  wall bombed into 0x43 (steps 49-51), the D1 triforce step 63, 0:0x37 after it step 64 (`0_37c_v2`); every later
  step is 4 lower (the D7 triforce 243, Dungeon 6 261-276, Dungeon 8 283-292, Dungeon 9 308-351); Dungeon 6's 0x78
  `drops: first`, 0x29's key taken, 0x39 and 0x2d `bombs: tenth`; Dungeon 8's 0x4c key left; Dungeon 9 0x66 N into
  0x56 and its W wall into 0x55 from E. **The team** (round 30, one family at a time, each by its own gate):
  wizzrobe `r30w-wj-s89`, patra `r30w-patra`, boss-manhandla `r30-manh-s90`, gibdo `r30-gibdo-s91`, goriya
  `r30-goriya6-s31`, darknut `r30-dark69-s94`, ow-lynel `r30e-lynel-s84`, ow-octorok `r31-oct-s97` (the trip: `d1`
  +32.6 ± 1.5 against `r74-leg2`); wallmaster `r30-wall-s30` failed its gate (+0.7 ± 0.8 over 2000 `d7` runs) and
  `r76-wall-1` stays; moldorm and boss-gleeok unchanged. The chains of record `r31land-1k` (1000 runs a segment,
  seeds 0-999, clips on, models alone; paired with `r29land-1k`, in brackets with `r31-1k`, 1.9.0.0's team on the
  new route):
  <!-- r31 chains of record -->
  - Dungeon 2 (`2_7ds_0` → step 24): 91.6% (+0.0 ± 1.2).
  - after Dungeon 2 (`0_3cc_0` → step 46): 94.9% (+1.7 ± 1.1; [+2.6 ± 1.1]), 3.25 hearts.
  - Dungeon 1 (`1_73s_0` → step 64): 99.3% (−0.5 ± 0.3; [+0.2 ± 0.3]); the trip in 1000 of 1000.
  - after Dungeon 1 (`0_37c_v2_0` → step 83): 100.0%.
  - Dungeon 3 (`3_7cs_0` → step 101): 85.3% (+2.6 ± 1.7).
  - after Dungeon 3 (`0_74c_0` → step 108): 100.0%.
  - Dungeon 4 (`4_71s_0` → step 130): 91.7% (run for run).
  - after Dungeon 4 (`0_45c_0` → step 182): 100.0%, 7.69 hearts.
  - Dungeon 5 (`5_76s_0` → step 205): 76.3% (+4.1 ± 2.0).
  - `post-d5` (`0_0bc_0` → step 224): 98.0% (run for run).
  - `d7` (`7_79s_0` → step 244): 56.9% (+10.3 ± 2.2).
  - `post-d7` (`0_42c_0` → step 261): 99.4% (+0.3 ± 0.3).
  - `d6` (`6_79s_0` → step 277): 28.5% (−2.9 ± 2.0; [+7.4 ± 1.9]: the route costs 10.3).
  - `post-d6` (`0_22c_0` → step 283): 100.0%.
  - `d8` (`8_7es_0` → step 293): 36.3% (+11.5 ± 2.0).
  - `post-d8` (`0_6dc_0` → step 308): 99.8% (−0.2 ± 0.1), 11.87 hearts (−0.42: ow-lynel's 0:0x05).
  - `d9` (`9_76s_0` → the ending): 13.7% (−17.3 ± 1.8; [+2.8 ± 1.2]): the route's 9:0x56, a room new to like-like,
    holds 616 runs `stuck`.
  - **the full route** (`r31land-1k-full`): Dungeon 1 left 74.4% (+1.4 ± 2.0), **the D5 triforce 30.4% (+4.2 ± 2.0)**,
    **the D7 triforce 12.5% (+3.4 ± 1.4)**, the D6 triforce 3.0% (+1.3 ± 0.7), the D8 triforce and Dungeon 9 entered
    1.3% (+0.9 ± 0.4), the red ring 0.2%, **the game ended 0 of 1000**; no milestone worse; 2.36 cheated bombs a run,
    2 cheated keys (6:0x79: 5:0x66's key left and 7:0x1b's two keys spent, as often as with main's families).
    **The honest planner beside** (300): the D6 triforce 47.0%, Dungeon 9 entered 42.3%, **the game ended 9.0%**
    (1.9.0.0 29.7%): 9:0x56 again.
  Owed by the new route (round31.md "Owed"): like-like 9:0x56, wizzrobe 6:0x29's key and 6:0x78 (0 kills in 1000
  visits: `drops: first` gives nothing untrained), vire 6:0x39/0x2d, lanmola 9:0x55 from E, pols-voice 8:0x4c.
  **Next: `d3first`** (2.0.0.0, "Two routes" below; its walks are on `main`).

- **Round 29 (Nov 17-19; landed with round 28 as 1.9.0.0, `docs/experiments/round29.md`):** the leg to Dungeon 9,
  Dungeon 9, Ganon and the end of the game, on round 28's branch. **The game is ended by the models** (round29.md §16-18): the third
  team (`r79c-*`, §18: wizzrobe `r79c-wj-s85`, the route's one wizzrobe, a joint training on Dungeon 6's and level
  9's rooms holding `d6` at 314 against 316 of 1000; ganon `r79c-ganon`, patra `r79c-patra`, like-like `r79c-like`
  with the planner's demonstrations and starts at the chain's hearts; lanmola's clip of 9:0x55 at no heart and
  ow-boulder's 0:0x17 from S of the second team) ends the game in **310 of 1000 runs from Dungeon 9's entrance at
  15 hearts (`d9`, +16.7 ± 1.8 paired against the second team's 143; the first team 5) and 105 of 1000 from
  Dungeon 8's triforce (`post-d8`, 997 arrive with 12.06 hearts; the second team 39)**; the honest planner beside
  85.3% and 75.3% of 300. Runs from Dungeon 8's triforce and from Dungeon 9's entrance to the ending are recorded
  and verified (§17.5, §18.2). **Landed: the whole game** (round29.md §20; decisions 2026-11-19 "One team for the
  whole route"): `d2first` has 358 steps from the game start to the ending (`exit: end`), the Dungeon 6, 8 and 9
  lanes merged into one line, and one team plays every room: the census (`docs/experiments/route-team.md`) chose
  each family's run on every segment, and three joint continuations serve the stretches their lineages split
  (ow-lynel `r27l-lynel-s81`, goriya `r77-goriya5-s80`, ow-zora `r29z-zora-s91`: harvested handoff states at the
  chain's hearts give the old rooms back). The chains of record `r29land-1k` (1000 runs a segment, seeds 0-999,
  clips on, models alone; paired against the record each segment was accepted with, none worse beyond noise):
  <!-- r29 chains of record -->
  - Dungeon 2 (`2_7ds_0` → 0:0x3c): 91.6% (+10.1 ± 1.5 against `main`'s `r76-1k`).
  - after Dungeon 2 (`0_3cc_0` → 1:0x73): 93.2% (−0.8 ± 1.0 against `r77b-1k`), 3.35 hearts.
  - Dungeon 1 (`1_73s_0` → 0:0x37): 99.8% (+0.8 ± 0.3).
  - after Dungeon 1 (`0_37c_0` → 3:0x7c): 100.0%.
  - Dungeon 3 (`3_7cs_0` → 0:0x74): 82.7% (+4.5 ± 1.7).
  - after Dungeon 3 (`0_74c_0` → 4:0x71): 100.0%.
  - Dungeon 4 (`4_71s_0` → 0:0x45): 91.7% (−0.4 ± 1.2).
  - after Dungeon 4, the leg (`0_45c_0` → 5:0x76): 100.0%, 7.77 hearts (−0.20 ± 0.05 against `r77b-1k`).
  - Dungeon 5 (`5_76s_0` → 0:0x0b): 72.2% (+3.5 ± 2.0).
  - `post-d5` (`0_0bc_0` → 7:0x79): 98.0% (−0.7 ± 0.5), 8.91 hearts (+0.70).
  - `d7` (`7_79s_0` → the D7 triforce): 46.6% (+6.6 ± 2.1).
  - `post-d7` (`0_42c_0` → 6:0x79): 99.1% (−0.6 ± 0.3 against `r77b-1k`).
  - `d6` (`6_79s_0` → the D6 triforce): 31.4% (+1.4 ± 2.0 against `r77-1k`).
  - `post-d6` (`0_22c_0` → 8:0x7e): 100.0% (the Dungeon 8 lane's `r78-dark-1k` 100.0%).
  - `d8` (`8_7es_0` → the D8 triforce): 24.8% (−2.4 ± 1.9 against `r78-dark-1k`).
  - `post-d8` (`0_6dc_0` → 9:0x76): 100.0% (+0.3 ± 0.2 against the Dungeon 9 lane's `r79c-1k`), 12.29 hearts.
  - `d9` (`9_76s_0` → the ending): 31.0% (`r79c-1k`'s runs, run for run).
  - **the full route** (`r29land-1k-full`, from the game start): Dungeon 1 left 73.0% (+8.8 ± 2.1 against
    `r77b-1k-full`), the D5 triforce 26.2% (+2.9 ± 1.9), the D7 triforce 9.1% (+3.0 ± 1.2), the D6 triforce 1.7%
    (+0.6 ± 0.5), the D8 triforce 0.4%, Dungeon 9 entered 0.4%, the red ring 0.3%, Ganon reached 0, **the game
    ended 0 of 1000**; 2.27 cheated bombs a run, no key, no rupee. **The honest planner beside**
    (`temperature:0.5+relax:16+plan:16:1`, 300 runs): the D6 triforce 43.0%, Dungeon 9 entered 42.0%, the red
    ring 39.7%, Ganon reached 30.0%, **the game ended 29.7% (89 runs)**; seed 6, played again alone, is
    `corpus/replays/planner-d2first.tfreplay` (146,427 frames, `tf replay verify` ok).
  What loses the full route is the hearts each dungeon is entered with (Dungeon 5 7.74 of 10, Dungeon 9 12.25 of
  15): 5:0x05 (darknut, 141 deaths against `main`'s 80 at the route's hearts), 7:0x1b, 3:0x4d, Dungeon 2's Goriya
  rooms, 6:0x3a; in Dungeon 9 wizzrobe's 0x10, 0x30 and 0x05 entered with four to seven hearts. No potions, no
  CONTINUE (the owner). **Next: the optimisation round over the whole route** (backlog "The whole game").
  Built before the training: (1) **the walks** (`docs/routes/d9-walks.md`,
  `d9-fights-walks.md`: no model clears any fight of level 9; a rule reading positions wins each); (2) **the route
  vocabulary** (`docs/routes/d9.md` §13, `docs/architecture.md` "The leg to Dungeon 9, Dungeon 9 and the end"): the
  scouting route `d9` = `d8` plus steps 297-354 (one way), **`exit: end` (the first frame of game mode `$13`; the
  ending `game-completed`)**, waypoints `ring` and `silver-arrow`, **`banked_kills` (a start in a room the route
  comes back to keeps the kills the game keeps)**, `sword: false`, exits that `never_opens`, `requires_pieces`,
  Ganon's phases with **ARROW only at the brown Ganon from his row or column**, families lanmola, patra, ganon
  (`trainable: false`), the scripted walk `crates/zelda/tests/d9.rs`; (3) the block clips of the ring rooms
  (`scripts/experiments/r29_clips.py`: offered in 0x55, 0x07, 0x61, 0x20, 0x03; not used by the route yet) and the
  walks' fighters as rules over env actions (`scripts/experiments/r29_demos.py`). The lead's working answers are in
  `docs/decisions.md` 2026-11-17 ("Round 29's working answers"). **The main finding** (round29.md §3): the best
  plays seen cost about 23 hearts on the route and 26 in the fights, of 15 containers with no refill; 37.9 with
  the clips. (4) **The states step** (round29.md §9-14): the clips way (`d9` = steps 297-357, stretches `ring-07`,
  `arrow-20`, `arrow-20n`; wizzrobe, lanmola, like-like `clips: true`), 174 start states of steps 297-357 on chains
  0-2 (no fight skipped: a fight's next state is harvested from its rule's won run, `r29_demos.py ROOM --harvest`),
  ganon `trainable: true`, tracks (`scripts/experiments/r29_d9_curricula.sh`, rule tracks `~rule<seed>`), the rules
  from the real states and 16 demonstration files (`target/r29-demos/ROOM.npz`, rebuilt by `r29_demos.py ROOM
  --runs 100 --hearts family --out ...`), the segments `post-d8` (`0_6dc_0`) and `d9` (`9_76s_0`), the baseline
  `r79-base` (`scripts/experiments/r29_d9_baseline.sh`): 0 of 100 on both.
- **Round 28, trained (Nov 17-18, 1.5.1.0; `docs/experiments/round28.md`):** the leg from Dungeon 6 and Dungeon 8, on
  round 27's branch (Dungeons 6, 8 and 9 are prepared side by side). Built first: (1) **the
  walks** (`docs/routes/d8-walks.md`: today's models cannot play the whirlwind out of 0x22, the tree of 0x6d, the
  Blue Darknut rooms 8:0x5e and 0x3e, 8:0x4c or the four-headed Gleeok; a script wins each); (2) **the route
  vocabulary** (`docs/routes/d8.md` §15, `docs/architecture.md` "The leg to Dungeon 8 and Dungeon 8"): the scouting
  route `d8` = `d6` plus steps 281-296 (one way, no stretch), 0x6d's tree as a burned secret (game.yaml `entrance:
  {how: burn}`: the stand tiles of its row are the target, **CANDLE is offered on the overworld only where a fire
  burns the route's tree**), a route step's own bomb mode (`bombs: required` on 8:0x6e: boss-manhandla's room,
  crossed by the BOMB mask of `required`), `keep_out` on 8:0x5e E and 8:0x4e W, pols-voice with `bombs: required`
  and `arrows: true`, 0x3f's bombs at 4 or fewer (`treasure: {if_bombs_below: 5}`), **decisions made while a
  Like-Like holds Link no longer count toward `stuck`** (single-room episodes), the scripted walk
  `crates/zelda/tests/d8.rs` to the D8 triforce, the walks' scripts as rules over env actions
  (`scripts/experiments/r28_demos.py`, for `train --demos`), and 300 paired full-route `d2first` runs (round28.md
  §4). The lead's working answers are in `docs/decisions.md` 2026-11-17 ("Round 28's working answers"), the owner's
  to overrule. **The main risk** (round28.md §3): the best plays seen leave about four hearts after Gleeok, and
  Dungeon 8's piece is the last refill of the game. (3) **The states step** (round28.md §6-12): 48 start states of
  steps 281-296 on chains 0-2 (no fight skipped: where the explorer failed, 0x3e on one chain, 0x4c and Gleeok, the
  room's scripted rule played it and its won run gives the next state, `r28_demos.py ROOM --harvest`), family
  `start_states` and darknut's `room_kills` staging of 8:0x5e and 0x3e, chain segments `post-d6` (`0_22c_0`) and
  `d8` (`8_7es_0`), a track for every state (`scripts/experiments/r28_d8_curricula.sh`, rule tracks `~rule<seed>`),
  Gleeok's rule rebuilt for the env's grain (267 of 300 from 6 hearts; it was 17 of 30), and the baseline
  `r78-base` (`scripts/experiments/r28_d8_baseline.sh`): 0 of 100 on both segments. (4) **The first team**
  (round28.md §14-15; every demonstration file trains): pols-voice `r78t4-pols`, boss-gleeok `r78t4-gleeok`,
  boss-manhandla `r78t4-manhandla2`, ow-lynel `r78t4-lynel` (the whirlwind out of 0x22, 600 of 600), ow-moblin
  `r78t4-moblin` (the tree, 599 of 600) and darknut `r78-dark37-s85` (Dungeon 8's hearts priced, the 0x37 rule's
  rows kept: `d5` +6.8 ± 2.0 and `d3` +1.4 ± 2.0 over round 25's darknut) take **the D8 triforce in 272 of 1000 runs
  from Dungeon 8's entrance and 263 of 1000 from the D6 triforce** (`r78-dark-1k`, +20.9 ± 1.6 and +20.3 ± 1.6
  paired against the first darknut's `r78t4-1k`). Not done: the explorer's fight and staged tracks of 0x5e and
  0x3e.
- **Round 27, landed (Nov 16-19, 1.7.0.0; `docs/experiments/round27.md`, the
  stretch `docs/routes/d6.md` §14-15):** the magic sword and Dungeon 6. **`d2first` has 281 steps and ends on the
  D6 triforce** (steps 248-280: out of 0:0x42, the wrap exit of 0x51 or the Lost Woods, 0x50, the graveyard,
  0x21's gravestone and the magic sword cave, 0x32 and 0x22, Dungeon 6 with 0x38's and 0x3a's blocks, 0x28's bomb
  wall, the tunnel 0x08 and Gohma; decisions 2026-11-19). New in the engine and the route: the gravestone as a
  pushed secret (`entrance: {how: push}`; a MOVE ends before any gravestone square), `waypoint: sword`, doorways
  with `keep_out: true`, Gohma's ARROW facing and stand tile, the scripted walk `crates/zelda/tests/d6.rs`, 96 start
  states, three scripted rules (`r27_d6_rules.py`), `heart_value.json` refit to step 280, the segments `post-d7`
  (`0_42c_0`) and `d6` (`6_79s_0`). New families ow-ghini, wizzrobe, boss-gohma (31 in all). **One team from two
  lanes** (round27.md §14.1): wizzrobe `r80-wplan-s78` (priced by the heart value, trained longer, and taught by the
  honest planner's play of 0x38 and 0x3a), ow-ghini `r77-ghini`, boss-gohma `r77-gohma`, ow-lynel `r27l-lynel-s81`
  (a joint continuation that plays 0:0x0a after Dungeon 2 and the leg's 0x50, 0x60, 0x32, 0x22; round27.md §14.4),
  `r77-b` for ow-moblin, like-like, stalfos-keese-gel, trap-room, vire and zol; round 26's goriya, ow-zora,
  wallmaster, dodongo-crossing and equipment-room. Chains of record `r77-1k` and, for the stretches ow-lynel plays,
  `r77b-1k` (1000 runs a segment, models alone, clips on; `r76-1k` in brackets): after D2 94.0 (95.7; −1.7 ± 1.0),
  D1 98.7 (99.0), after D1 100, D3 78.6 (78.2), after D3 100, D4 91.1 (92.1), the leg 100 (99.9), D5 69.1 (68.7),
  `post-d5` 98.7, `post-d7` 99.7% reach Dungeon 6 and 12.9% its triforce, **`d6` 30.0%** (killers 6:0x3a 376 of
  824 entered with 6.1 hearts, 0x38 128, 0x2c 81, Gohma 32); the full route (1000, paired with `r76-1k-full`) Dungeon
  1 left 64.2% (64.6), the D5 triforce **23.3% (22.4; +0.9 ± 1.9)**, Dungeon 7 entered 22.8% (21.9), the D7
  triforce **6.1% (6.7; −0.6 ± 1.1)**, **the D6 triforce 1.1%**. The planner beside: `d6` 67.3%, `post-d7` 43.7%,
  the full route 37.7%. The landing was first held for ow-lynel (`r77-b` lost 0:0x0a: the full route's D5
  triforce 14.3% against 27.0% of 300 paired runs; decisions 2026-11-19). **Next:** Dungeon 6's 0x38 and 0x3a at
  the hearts runs bring, 0x0a's second visit (backlog), Dungeons 8 and 9 in their lanes.
- **Round 26, landed (Nov 16-18, 1.6.0.0; `docs/experiments/round26.md`; the plan for the rest of the game:
  `docs/routes/rest-of-game.md`):** the leg from Dungeon 5 to Dungeon 7 and Dungeon 7. **`d2first` has 248 steps
  and ends on the D7 triforce** (steps 209-247: 0x0b's recorder and the whirlwind to 0x45, 0x44's arrows, 0x34's
  Armos and the food, 0x42's pond, Dungeon 7 with the Grumble, the red candle, two Digdoggers, the Wallmaster room
  and Aquamentus; `docs/routes/d7.md`, decisions 2026-11-17). New in the engine and the route: `exit`/`entry:
  recorder`, `waypoint: arrows|food|candle`, overworld secrets as targets (`entrance: {how: armos|recorder}`),
  `rupee_reserve` and shop caves with `requires_rupees`, ARROW off in every family unless its `items: {arrows:
  true}`, RECORDER/FOOD/BOOMERANG masks by the route step, opened bomb holes as doorways of the room view, the
  scripted walk `crates/zelda/tests/d7.rs`; **observation schema 6** (the one input change for Dungeon 7 to Ganon,
  `docs/observation-next.md`; the 1.5.0 runs converted, proven identical); 114 start states for the stretch and
  their curriculum tracks; the granted-bomb rule (a granted bomb opens the wall and nothing else, round26.md §13);
  7:0x0d's Wallmaster objective and clock fixes with demonstrations (§14); 75 harvested arrow-shop states for ow-zora
  (`triforce/states/harvested/ow-zora/`, not in git). **Two teams** (§15-16): the first (goriya `r76-goriya3`,
  wallmaster `r76-wall-1`, the overworld families, boss-digdogger and boss-aquamentus `r76-b`, dodongo-crossing and
  equipment-room `r76-c`) took `d7` in 26.3%; the second adds goriya `r76-goriya4-s78` (it004511) and ow-zora
  `r76-zora-arrows`. Chains of record, 1000 runs a segment, models alone, clips on (`r76-1k`; round 25's `r75-1k` in
  brackets): D2 81.5 (88.2; −6.7 ± 1.6, goriya's 2:0x5e and 2:0x1e), after D2 95.7 (96.2), D1 99.0 (99.7), after D1
  100, D3 78.2 (81.0), after D3 100, D4 92.1 (92.3), the leg 99.9, D5 68.7 (68.0), `post-d5` 98.7% arrive at
  Dungeon 7, **`d7` 40.0%** to its triforce (killers 7:0x1b 324 of 872, 0x1c 79, 0x1a from the cellar 48, 0x19 31);
  from the start the D5 triforce 22.4% (19.7; +2.7 ± 1.8) and **the D7 triforce 6.7%**. The planner beside (300
  runs): the full route 85.0%, `d7` 95.3%. The owner's decisions of Nov 17-18 (in the rules below): every completed
  stretch lands on `main`, pushed and playable; the remaining dungeons are prepared in parallel lanes, training is
  the serial resource and the CPU the scarce one; clips only from here on (no `-noclips` chains, `off_share: 0`);
  7:0x1b fought only at 4 bombs or fewer; one line, one rule (no fallback for older code). **Next:** Dungeons 6
  (with the magic sword), 8 and 9 are prepared and trained in their lanes and land in route order; Dungeon 2's
  goriya rooms are a backlog item.
- **Round 25 (Nov 16, 1.5.0.1):** the route is unchanged (`d2first`, game start to the D5 triforce, 209 steps);
  the round was "leave rooms with more hearts" (`docs/experiments/round25.md`, decisions 2026-11-15 and 2026-11-16).
  Chains, 1000 runs per segment, models alone, clips on (`r75-1k`) | off (`r75-1k-noclips`), round 24 → 25: D2 89.9 →
  88.2 | 89.9 → 88.2%, D3 67.3 → 81.0 | 67.3 → 81.0%, D4 81.3 → 92.3 | 59.7 → 79.9%, the leg 99.8 → 99.9 | 92.0 →
  97.0%, D5 34.9 → **68.0** | 22.0 → 47.5%, from the start to the D5 triforce 4.8 → **19.7** | 0.3 → 2.6%. What did
  it: `reward.heart_value` (hearts priced by V(route step, hearts) = the chance to reach the next triforce alive,
  `triforce/heart_value.json`, fitted by `python -m triforce.heart_value <chain jsonl>...`; on for eleven dungeon
  families: darknut, gibdo, goriya, vire, stalfos-keese-gel, moldorm, zol, like-like, d2-rope, trap-room,
  equipment-room, continued 244 iterations with `--sil-coeff 0.1`); Manhandla (`ram_randomization.drop_bombs`,
  `reward.drops_first`, `left_drop_penalty`); `path_costs` in game.yaml (the objective's path off the monsters' spawn
  spots: 0:0x27, 0:0x1f, 5:0x37); `train --demos` (a scripted rule's clean runs cloned during PPO: 5:0x37's column,
  `scripts/experiments/r25_d5_37_tracks.py --demos`); `reward.heal_targets` on ow-tektite, ow-octorok, ow-zora.
  **The honest planner** (the owner, Nov 16): act mode `temperature:0.5+relax:16+plan:16:1` (`registry.PLAN_ACT`;
  before each action the emulator tries it on redrawn random numbers and takes another if Link is hit) runs BESIDE
  the models, never as a default: models alone are the primary number and what training optimises; the planner is
  reported beside them (the full route 82.6% with clips on), and is for the golden path, play and as a teacher.
  **Measuring** (round25.md §7, §9): a 1000-run chain has a standard error of 1.6 points; separate trainings of one
  family differ by more than checkpoints of one training, so an arm needs seeds (three) and a comparison with the
  promoted model on the chain; continuations of round 24-25 models pass `--sil-coeff 0.1`; `train
  --checkpoint-every N` and `triforce select-checkpoint` choose a checkpoint by a chain segment with fresh-seed
  confirmation. **Jobs** (trainings, evaluations, chains, races, scripts) go through `triforce job` (one line for
  the machine, its queues the owner's file: two regular places, shortest estimate first with waiting counted, an
  express place for jobs under ten minutes and a spare place while the load average is at or under 15; builds and
  tests have two places of their own); never kill a job only to get ahead (one nobody needs
  any more is ended). **Next**
  (the owner, Nov 16): the rest of the game, Dungeons
  7, 6, 8, 9 with the magic sword after 7, breadth first to Ganon (`docs/routes/rest-of-game.md`: the survival
  budget, everything the engine lacks, the gap list of what must be walked, the order of work; `d7.md`, `d6.md`,
  `d8.md`, `d9.md`, `late-monsters.md`, `late-mechanics.md`). Left open by round 25 (backlog): the Olive Garden (143
  of 1000 full runs), Manhandla (16% of his visits), Dungeon 2 (no gain), clips off (the plain 0x64), the planner's
  stuck runs, the planner as a teacher.
- **Round 24 (Nov 15, 1.5.0.0):** `d2first` runs from the game start to the **D5 triforce** (209 steps;
  `docs/experiments/round24.md`, decisions 2026-11-14 and 2026-11-15). After the D4 triforce comes the leg (steps
  134-185, `docs/routes/d5-leg.md`): the raft back to 0x55, the stretches `coast-heart` (0x5f's heart container,
  round the world and the overworld ladder clip, or the plain coast), `lake-3e` and `mountain` (the plain way through
  the Lost Hills, `exit: maze`), 0x2f's take-any cave (10 hearts) and 0x0f's 100 rupees. Then Dungeon 5 (steps
  186-208, `docs/routes/d5.md`): 0x64 by the block clip (with clips off its five Blue Darknuts and the push), the
  Olive Garden 5:0x05 for the recorder, the way back, Digdogger by bomb, recorder and sword, the triforce. New:
  RECORDER, FOOD, CANDLE kinds (1.4.2.0; the 1.4.1 models widened by `triforce convert-model`, proven identical),
  `_v<N>` state names for later visits, staged starts (`room_kills`), states after a fight the explorer can't clear
  harvested from chain runs, families gibdo, pols-voice, dodongo-crossing, boss-digdogger. Chains, 1000 runs per
  segment, clips on (`r74-1k`) | off (`r74-1k-noclips`): D2 89.9 | 89.9%, D3 67.3 | 67.3%, D4 81.3 | 59.7%, the leg
  99.8 | 92.0% to Dungeon 5, Dungeon 5 34.9 | 22.0% to its triforce with darknut r74-darknut4 and **46.4 | 34.0%
  with the promoted r74-darknut5** (`r74b-1k`); from the start the D4 triforce 33.3 | 19.2%, Dungeon 5's entrance
  33.3 | 17.5%, the D5 triforce
  4.8 | 0.3%. Next (backlog "Next projects"): leave rooms with more hearts, the way back after the Olive Garden at low
  hearts (most of Dungeon 5's deaths), the Olive Garden itself (80% in single rooms), 0x65's westbound bombs (taken in
  16% of runs), 0x37's column, the plain 0x64.
- **Round 22-23 (Nov 13-14, 1.4.1.2):** the emulator (`crates/zcore`), game, env and pool are Rust and Python drives
  them through `triforce._native`; inference runs in Rust too (`docs/rust-actor.md`). `d2first` is the only trained
  route (`docs/routes/d2first.md`, `overworld.md`, `d3.md`, `d4.md`): game start → Dungeon 2 → the 0x2c heart cave →
  the white sword → Dungeon 1 (with the bow detour) → S to 0x67 (bomb its rock wall, the secret cave's 30 rupees) →
  the stretch `d3-approach` (clips: 0x77, 0x76, 0x75 and the wrap exit `CLIP E` into 0x74; plain: 0x66, 0x65, 0x64,
  0x63, 0x73, 0x74 from W) → Dungeon 3 (the raft; 0x5b E through its bomb wall → 0x5c → 0x4c from S,
  Manhandla) → by raft to Dungeon 4 (the ladder; the stretch `d4-island`: clips 0x31 N and the ladder clip off
  0x21's island, plain 0x31 W – 0x30 – 0x20 – 0x21; then 0x11 N → 0x01's key → 0x02 → 0x12 from N, Gleeok) → the D4
  triforce → (round 24, `docs/routes/d5-leg.md`, steps 134-185) the leg: the raft back to 0x55, the stretches
  `coast-heart` (0x5f's heart container), `lake-3e` and `mountain` (plain way through the Lost Hills), 0x2f's heart
  cave, 0x0f's 100 rupees → Dungeon 5 (`docs/routes/d5.md`, steps 186-208: the recorder, Digdogger), ending on the
  D5 triforce. The actions are MOVE, WAIT, SWORD, BEAMS, BOMB, BOOMERANG, ARROW and `CLIP <N|S|W|E>` (round
  21: the speedrunners' grid-point skip, played by the executor as a macro; round 22 adds the wrap exit), on per
  family with `clips`, and (round 24, 1.4.2.0) `RECORDER`, `FOOD <N|S|W|E>`, `CANDLE <N|S|W|E>` (B items chosen on
  the sub-screen and used with B; masked unless a family's `items:` turns `recorder`, `food`, `candle` on; RECORDER
  only where a big Digdogger hasn't heard it, its tune's 151 frozen frames are `menu_frames`); attacks are played by
  buttons (no facing or selected-item writes, `menu_frames`). 1.4.1 checkpoints are widened, not retrained:
  `triforce convert-model` (decisions 2026-11-14 "Three item kinds and the model conversion"). Round 22
  (`docs/experiments/round22.md`; decisions 2026-11-13 "Natural RNG at every start", "The run-time clips switch and
  route stretches", "The wrap exit", "Clips in training, evaluation and watching", "Round 22 route", "Round 22
  merged", 2026-11-14 "The r72 retrain"): every start writes a natural RNG state (a phase of the game's cycle; the
  edge cell and fresh-room writes holdable; replays keep the phase); a run-time clips switch (`clips_allowed`, any
  decision; the route re-plans from where Link stands) with clip families training half their episodes with CLIP
  masked and evaluating both (`--clips both`, one combined figure, `by_clips`); the BOMB mask for `required`
  families (BOMB only where it opens the route's wall); states rebuilt from 0x58; 12 families retrained (`r72-*`),
  12 kept on round 21 runs. Chains, 1000 runs per segment, clips on (`r72-1k`) | off (`r72-1k-noclips`): D2 87.2 |
  87.2%, after D2 91.0 | 89.5%, D1 98.9 | 99.5%, after D1 99.9 | 98.9%, D3 50.4 | 50.4%, after D3 100 | 100%, D4
  73.6 | 56.8%; from the start to Dungeon 3 59.5 | 41.0%, to the D3 triforce 19.5 | 10.2%, to the D4 triforce
  13.6 | 4.8% (round 21 `r71-1k-dks`: D4 56.4%, to the D3 triforce 24.8%, full 12.8%; within noise of 13.6%).
  Promoted runs and the ones they replaced: round22.md §10. **One act mode since round 23** (decisions 2026-11-14
  "One act mode"): every model plays `temperature:0.5+relax:16` (`registry.ACT_RULE`: play default `PLAY_ACT`,
  every promoted run's `act` file and `eval.json`, `DEFAULT_ACT` for new runs, the early-stop confirmation and
  `train_round.py --eval-act`); before it argmax for the overworld families, moldorm, wallmaster, trap-room,
  equipment-room, boss-manhandla, boss-gleeok and like-like, sample for the rest. Measure chains with 1000 runs per segment as one batch, both switch
  states: `RUNS=1000 ACT=model TAG=<tag> scripts/experiments/r56_chains.sh` and `CLIPS=off TAG=<tag>-noclips ...`
  (`triforce eval-batch TAG --chains TAG`: the eight segments into `target/r56-chains/<TAG>-<segment>.jsonl`, then
  the yardstick and `<TAG>-room-stats.json`; `triforce room-stats <tag> --noclips` for both). Tags are `<run
  prefix>-1k` (`r72-1k`); a variant team adds a suffix (`r71-1k-dks`) and may measure only some segments
  (`SEGMENTS=...`), the rest linked from the base tag. Round 23 (1.4.1.2; `docs/experiments/round23.md`): act modes, one bomb per wall, 3:0x5b's last pass fights
  first, one act mode for everything. Chains under it, 1000 runs per segment, clips on (`r73-1k`) | off
  (`r73-1k-noclips`): D2 89.9 | 89.9%, D3 60.1 | 60.1%, D4 78.6 | 64.7%; from the start to Dungeon 3 63.8 | 48.1%,
  to the D3 triforce 33.5 | 22.7%, to the D4 triforce 28.7 | 15.3% (`r72-1k` 13.6 | 4.8%; the team's old act modes
  on this code 19.6% clips on, the 3:0x5b fix's gain). <!-- r23 --> Then (backlog "Next projects", by what the r72
  chains lose): 3:0x5b's last pass at 6 or more bombs (darknut; 145 deaths per 1000 full runs), Gleeok below 3.5
  hearts (192 per 1000 D4 runs), the rest of Dungeon 3 (Manhandla 168 per 1000 D3 runs, 3:0x59 80), the plain
  way's heart cost (clips off), Dungeon 2. A new checkpoint acts by the one rule; re-measure it in single rooms and chains like any change.
- **Round 23 (act modes, Nov 13-14; `docs/experiments/round23.md`, decisions 2026-11-13 "Act modes", 2026-11-14
  "One act mode"):** act modes over the joint action (`temperature:T`, `floor:P`, `minp:R`, `topp:P`, the stall rules
  `escape:N` and `relax:N`, `+` combinations) in every tool that plays, beside `--clips`; every evaluation and chain
  room record counts its decisions; a replay names its mode (`tf replay info` `act:`, play-zelda's strip). On the
  round 22 team (clips on, full route): `escape:16` 30.2%, `temperature:0.5+relax:16` 28.7% (within noise; draws
  every action, 3 stuck runs), per-family act files 19.6%, `sample` 14.1%, argmax 24.3% (140 stuck); the owner chose
  `temperature:0.5+relax:16` for play, the lead the same rule for evaluation and training. Act-mode chains with
  clips off were not run per mode (cut for time).
- **The rest of the first quest is drafted (Nov 13; `docs/routes/first-quest.md`); round 24 built its first part:**
  `game.yaml` holds every room of Dungeons 5-9 (written by `scripts/level_rooms.py` from the ROM's level data; door
  kinds checked against the running game), and `triforce/draft_routes.yaml` holds `first-quest`, which since round
  24 starts at Dungeon 5's exit (the leg and Dungeon 5 moved into `d2first`): the overworld legs and a path through
  Dungeons 7, (the magic sword), 6, 8 and 9 to Zelda. A draft is read only by `zelda-map.py --route first-quest`
  (Route selector; the Labels overlay shows each step's note; door marks on every dungeon level); `routes.yaml`, the
  objective and training know nothing of it. Every draft step was walked in the emulator with the fights skipped
  (`triforce/probe.py` puts Link into any dungeon room without a savestate). The owner's first review (Nov 14): bombs only
  from rooms on the way (5:0x65, 7:0x1b when not full, 9:0x16) and drops, else cheated; take the route's keys; no
  magic key, wand or book; every overworld leg has a plain way (`stretch:` blocks, the Lost Woods and Lost Hills by
  `exit: maze`).
- **The repository (Nov 12):** public on GitHub, `DarkAutumn/triforce`. `main` is this project (v3), developed as
  `triforce2` until Nov 12 and merged in with its whole history (commit hashes cited in the docs resolve). The two
  earlier Python versions are on `v1-original-design` (stable-retro and stable-baselines3) and `v2-stable-retro`
  (own networks and PPO); `README.md` "History" has the short version. Tags: a release `v<VERSION>` each (`v1.3.1.0`
  .. `v1.5.0.0`), `archive/r36-schema2` (round 7's unmerged schema-2 observation), `video1`. Never commit the ROM,
  models or local paths (`/home/...`, `~/...`):
  docs link to public repos or branches, scripts find the checkout through git, and provenance and replays record a
  checkpoint as `<specialist>/<run>/ckpt.pt`. A fresh clone has no `models/` or `trajectories/` (gitignored):
  curricula come back with `python -m triforce.explore`, models only from training.
- **The annotated disassembly (merged Nov 12): `zelda-asm/`.** The Zelda 1 disassembly (PRG0) split into 182
  topic files (`asm/`), every label renamed and summarised, with documents in `docs/`: `enemies.md`, `items.md`,
  `mechanics.md`, the decoded room and level data (`rom-data.md` and its listings) and one document per dungeon
  (`level-1.md` .. `level-9.md`, Q1, indexed by `levels.md`; levels 5-9 from the ROM only).
  `zelda-asm/tools/asm.py check` proves no edit changed the code and resolves every `asm:Name` citation in the repo;
  its tests and machine indexes are in `zelda-asm/tools`. See "Game mechanics that matter for training" for how to
  use it.
  Pseudo-C (owner approved Dec 7; phase 0 tooling done, fan-out per `zelda-asm/c/PLAN.md`): `zelda-asm/c/`
  renders routines as C, each proven against the original by `scripts/asmc/prove.py` (played, swept and forced
  calls recorded by `tf asmc-record` with `ZCore::step_instruction` / `ZCore::redirect`; mutation score with
  `--mutate`); `scripts/asmc/protos.py` generates `c/zelda.h`; the agent brief is `scripts/asmc/BRIEF.md`.
- **Replays (merged Nov 11):** versioning (`VERSION` 1.3.1.0, model stamps), starts from console power on,
  `TFREPLAY` replays (`--replays DIR`; they replaced `--plays` and the `movie` event), `zelda-headless.py` and
  the golden path (`--golden`), and `play-zelda.py` playing replays from queues (`crates/theater`). With the
  r61–r63 team the golden path from power on to the D3 triforce took 15–19 runs and 22 s on 8 games
  (`corpus/replays/golden-d2first-to-dungeon3-triforce.tfreplay`, 61,551 frames).
- **Dungeon 4 (scouted Nov 11, trained Nov 12, the shortcut Nov 12, the key detour Nov 13; `docs/routes/d4.md`):**
  all 20 rooms and the ladder cellar are in `game.yaml`; `d2first` goes by raft from 0x55 to the island 0x45, takes
  the keys of 0x51 and 0x40, the ladder under the Breakfast Room 4:0x32, back W to 0x31, then (round 22: the stretch
  `d4-island`, both ways in the route) with clips N through its locked door onto 0x21's island and off it by the
  ladder clip (round 21, `CLIP N`, then one step down: from the clip's end a bomb doesn't open the wall), without
  clips 0x31 W – 0x30 N – 0x20 E – 0x21 (the route before round 21; `4_30e_*`, `4_20s_*`, `4_21w_*` built again),
  N through 0x21's bomb wall into 0x11, and (round 22) N through 0x11's bomb wall into 0x01 (its key, on the water:
  the ladder), E into 0x02 (traps), S into 0x12 (from N) to Gleeok and the triforce (`bomb_reserve: 2`, the two
  walls; the 0x01 key is a spare, D4 needs none). routes.yaml keeps `{extends: <route>, steps: [...]}` for scouting
  the next dungeon. game.yaml rooms can carry a `name:` (the Breakfast Room).
- **Dungeon 5 (round 24, Nov 14-15; `docs/routes/d5.md`, the owner's notes in round24.md):** 23 steps from 5:0x76.
  0x66 is crossed on entry (`treasure: skip`, one bomb at its W wall) and fought on the way back (its key, the N
  shutter); 0x65's four bombs are refused westbound (`treasure: refuse`) and taken eastbound; one cheated bomb a
  wall when the bag is empty. 0x64: the block clip `CLIP N` to the stairs (clips off: the five Blue Darknuts, then
  the push). The tunnel cellar 5:0x07 is left by the step's own ladder (the recorder tells the two visits apart:
  `waypoint: recorder`, `5_07cave_v2_*`). The Olive Garden 5:0x05 (the room's `name:`): six Blue Darknuts, bombs
  free down to 0 (`bomb_reserve: 0`; 8 elsewhere in the dungeon, so free families never bomb but in 0x05 and
  Digdogger), the push, the stairs to 0x04's recorder. 0x56, 0x57, 0x47, 0x37 (X `$70`), 0x26 are crossed
  (`treasure: skip`), 0x25 without a fight; sword-through (a monster flashing from a hit can't hurt Link) is left to
  the models. Digdogger 5:0x24: RECORDER (offered while a big one hasn't heard it; `reward-recorder-split`), the
  split at B+152, a small one at HP `$80` (bomb `$40`, white sword `$20`). Training's darknut stages the Olive
  Garden and 0x64 (`room_kills`: the game makes 1-5 Darknuts fewer, half the resets).
- **Long jobs:** check a build/explore/chain hunt every couple of hours; 12 hours on one task is a hard stop.
- The owner's experiment mode stands: keep the omp todo updated (the owner's numbered phases, e.g. I./II.), reconcile it
  with `backlog.md` between experiments, log every result, check off completed backlog entries, commit each
  finished item and keep going.
- **VRAM (the owner, Nov 3):** leave his running `play-zelda.py` alone unless an experiment crashes from CUDA memory
  exhaustion. If it does, kill the player without asking, then resume the experiment.

## Goal

**An uncheated win under 30:00 (the owner, Dec 18: "Our new and final goal is under 30 minutes for an uncheated
win").** The measure is the board time of uncheated wins from power on (no cheated bomb, key or rupee), from the
first frame Link can be controlled to the frame he stands beside Zelda (at the NES's 60.0988 frames a second:
30:00 is 108,177 frames), with a floor on wins: their best and median, and the wins inside 35:00 and 34:00
(`triforce stats speed`). It replaces the north star of 37:00 (Nov 27) and the #50 target of 30:45 (Dec 15), which
2.0.5.0 reached (its best uncheated win 30:43.714, its median win 31:44.4). It sits on top of the program's goals
(one network, one unbroken run, skilled-looking play): every change is judged also by what it does to the time of
a finished run.

Specialist PPO models (one per room family) that carry the two routes of `triforce/routes.yaml` from the game start
(console power on) to the end of the game: **`d3first`, the main route since 2.0.0.0, in the owner's corrected
order since round 36** (`docs/routes/d3first.md`, walks `d3first-walks-c.md`: the wood sword through Dungeons 3, 4,
1, 2, 5 and 7, Dungeon 3 by its W rooms 0x4b, 0x4a, 0x49, the raft and the ladder for Dungeon 4, heart rock, 0x2d's
and 0x0f's rupees, the recorder's warp out of Level 5 to 0x45, the raft to 0x55 and **two dock warps** (a block clip
north into the water beside a raft dock and the recorder: the whirlwind carries Link over the dock and the game sets
him down one row above the level's stand-in room; 0x55 to the meat's screen 0x34 on the way to Dungeon 7, 0x3f
into the graveyard 0x31) to the magic sword, then Dungeons 6, 8 and 9 as on `d2first`), and **`d2first`**: the
chain from the game
start through Dungeon 2, the 0x2c heart cave, the white sword and Dungeon 1 (the bow), then S to 0x67's secret
cave (bomb its wall, 30 rupees) and on to Dungeon 3 by the wrap exit through 0x75 (clips on) or along row 6 (clips
off) (the raft; 0x5b E → 0x5c → 0x4c S, Manhandla), then by raft to Dungeon 4 (the ladder, 0x21's island by the
ladder clip or round by 0x30 and 0x20, 0x01's key, Gleeok) and its triforce, then (round 24) the leg to Dungeon 5
(by raft to 0x55, the coast's heart containers 0x5f and 0x2f's cave, 0x0f's 100 rupees, the mountain or the Lost
Hills) and Dungeon 5 (0x64's block clip, the Olive Garden and the recorder, the way back, Digdogger) and its
triforce, then (round 26, 1.6.0.0) the leg to Dungeon 7 (the whirlwind from 0x0b to 0x45, the arrows
of 0x44's shop, the food behind 0x34's Armos, 0x42's pond) and Dungeon 7 (`docs/routes/d7.md`: Blue Goriyas, the
Grumble, the red candle, two Digdoggers, the Wallmaster room, Aquamentus) and its triforce, then (round 27, 1.7.0.0)
the leg to the magic sword (the Lost Woods or the wrap exit out of 0x51, the graveyard, 0x21's gravestone and the
sword cave) and Dungeon 6 (`docs/routes/d6.md`: Wizzrobes, 0x38's and 0x3a's blocks, 0x28's bomb wall, the tunnel,
Gohma by arrows) and its triforce, then (round 28) the leg to Dungeon 8 (the whirlwind out of 0x22, 0x6d's burned
tree) and Dungeon 8 (`docs/routes/d8.md`: Manhandla crossed with a bomb, two Blue Darknut rooms, the Pols Voices,
Gleeok) and its triforce, then (round 29, 1.9.0.0) the leg to Dungeon 9 (the whirlwind to 0x37, 0x47's heart
container, 0x05's rock wall) and Dungeon 9 (`docs/routes/d9.md`: the red ring, the silver arrow, Wizzrobes, Lanmolas,
Patras, Ganon) to Zelda's room, where the route ends with the end of the game (`exit: end`). The owner owns the direction;
the standing invitation is to come up with ideas, test them, keep what helps, and log everything.

## The owner's standing rules

- **How the owner names a room** (Nov 24: "I'm also getting tired of dN 0x?? notation"): `3x59` is Dungeon 3's
  room 0x59; `ox1f` is the overworld's room 0x1f; a bare `0x12` is most likely a slip: take the level from the
  sentence before it or ask. A room with a name is called by its name (game.yaml `name:`: the Breakfast Room 4x32,
  the Olive Garden 5x05); more rooms will get names. Reports and messages TO the owner use his notation and the
  names; code, data, logs and file names keep `level:0xNN` (`3:0x59`) unchanged.
- **Landing on main is a few commits by theme, never a branch merged in** (the owner, Dec 10: "merging into main
  means commiting a sensible set of checkins with grouped changes, rather than just merging that branch into main").
  Branches keep their fine-grained history; main gets the themes. The steps, done by the lead:
  0. Resolve every conflict and failure on the branch first (the integration branch is green).
  1. Leave that branch untouched as the reference; build the landing on a fresh branch from main.
  2. Group the changes by theme and make one commit per theme (`git checkout <branch> -- <paths>` for the theme's
     paths), each with a subject that says what it is. A generation's Rust and Python are one commit (splitting them
     means a build and a test per piece); the usual set is: the generation's code; its data (walks, tables, pins);
     the landing (VERSION, best whole run, records: the official sets' record in `docs/runs250/`); docs (decisions,
     retrospectives, lessons); the backlog and the owner's filed takes; and one commit per independent tool or
     format change (a replay version, the video tooling, small tool fixes). The zelda-asm C lands as one unit.
  3. Compare: `git diff <landing> <branch>` must be empty, then the suites on the landing, then fast-forward main
     and push. Tag the integration branch `archive/<name>` (pushed) so its history stays findable.
  **Work stays on work branches; main gets only themed landings** (the owner, Dec 10: "I want work to be isolated to
  work branches/worktrees and smartly put back on main. You can push main after integrating themed commits, not
  these tiny commits though"): docs, backlog, AGENTS.md and plan edits are committed on the integration branch (or
  the work's own branch) and reach main with the next themed landing. An edit to main the lead truly has to make (for
  a subagent to read, say) is never pushed and is taken out again when the themes are integrated; even that is to be
  avoided.
  **Until everything outstanding is coalesced onto main** (the owner, Dec 10, "over the next week or so"), the lead
  does all merging and integrating: agents commit on their own branch and report; nobody else merges into r44-int,
  main or any shared branch. Main's history was rewritten on Dec 10 (old main: tag `archive/main-before-rewrite`),
  so a branch cut before then is never merged with main in either direction; its work reaches main by paths.
- **Commit after each finished item.** If an experiment makes no forward progress, ask whether to commit the code or
  only update the experiment ledger.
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
- **Every completed stretch lands in the main checkout and is pushed, playable** (the owner, Nov 17: "after each
  completion (like d6 done, d8 -> d9 etc) gets merged back into triforce and pushed. I really want to be able to do
  play-zelda and see the progress as you work"). A stretch is a dungeon with its leg (the D7 triforce, the magic
  sword and the D6 triforce, D8, D9 and Ganon), complete when its first team takes it at a working rate. Landing
  means all of: `main` merged into the line of work and the five suites green there; `main` fast-forwarded; the
  module rebuilt in the main checkout (`.venv/bin/maturin develop --release`); the landed team made in the shared
  store and set current (`triforce-lead team`; since Nov 24 main has no `models/` of its own and reads the store's
  current team like every worktree), its data snapshots installed and set current (`triforce-lead data`), the start
  states as committed; a short chain run from the main checkout as the proof
  that `play-zelda.py` there plays the new stretch; **the version's replays landed in the store** (`triforce land
  replays VERSION --team TEAM --agent A --runs 2500`: the two official sets of whole games from power on, 2,500 a
  set on seeds 0-2499 and 2500-4999, then their products, then the filing, into `~/triforce-shared/replays/VERSION/`;
  nothing else is played: no 250 test and no segment chains since Dec 18; commit the best run it adds to `replays/`
  and the record it adds to `docs/runs250/`; `triforce replays VERSION` prints where each is); the tag `v<VERSION>`;
  `git push` of `main` and the tag; the report. Nothing else waits on the next stretch: a stretch is never held back
  to be landed together with a later one. Work in progress is watched from its worktree in the meantime (`cd
  ../triforce-<line> &&
  TRIFORCE_TEAM=<team spec> .venv/bin/python play-zelda.py 3x2`).
- **Log every experiment** in `docs/experiments/roundN.md` (setup, numbers, what was promoted, what wasn't and why)
  and every idea or problem found along the way in `docs/experiments/backlog.md`.
- **Note where each idea came from** in the round doc: the owner's (from his own messages only), the agents', or
  joint (who did which part), and what came of it; the ledger is `docs/credits.md`.
- **Families are by enemy, not by dungeon** (`docs/specialists.md`, `docs/decisions.md` 2026-11-03): a Red Goriya
  room needs the same skills anywhere. Group rooms by the enemies in them, but don't boil it down to one model per
  enemy type or per room beyond what the owner asks for. Families are the d2first route's rooms (`routes.yaml`
  `families`): ow-start, ow-octorok (0x66, 0x67 and its secret cave since round 22), ow-zora, ow-moblin, ow-leever
  (0x48, 0x75), ow-tektite (0x1a, 0x2c and its heart cave, 0x74, 0x76), ow-lynel, ow-boulder, stalfos-keese-gel
  (4:0x01 since round 22), goriya, trap-room (1:0x22, 3:0x5a, 3:0x4c, the rupee room 4:0x11, 4:0x02), equipment-room
  (the item cellars 1:0x7f, 3:0x0f, 4:0x60), wallmaster, boss-aquamentus, d2-rope, moldorm (2:0x3e), boss-dodongo,
  zol, darknut (3:0x5c since round 22), boss-manhandla, vire, like-like (4:0x32), boss-gleeok, ow-peahat (0x45).
  Round 24 adds the leg's rooms to the overworld families (ow-zora 0x54, 0x5f, 0x4f, 0x3f, 0x3e, 0x2e, 0x6f; ow-moblin
  0x53, 0x52, 0x51, 0x6d, 0x6e; ow-lynel 0x50, 0x60; ow-peahat 0x1d, 0x1f; ow-tektite 0x1e, 0x0d, 0x0c; ow-leever
  0x0b; ow-start 0x2f, 0x0f and their caves, 0x1b's Lost Hills) and Dungeon 5's rooms: darknut (its Blue Darknuts:
  0x64, 0x05 the Olive Garden, 0x06, 0x37), gibdo (0x76, 0x66, 0x65, 0x47, 0x26, 0x14), pols-voice (0x27, 0x25),
  dodongo-crossing (0x56), boss-digdogger (0x24), zol (0x57), equipment-room (the cellars 0x04, 0x07)
  (`routes.yaml` `families`). Round 26 adds the leg to Dungeon 7 (ow-leever 0x0b out of Dungeon 5, 0x34 and its
  cave; ow-peahat 0x45 by the whirlwind; ow-zora 0x55, 0x54, 0x65, 0x44 and its cave; ow-octorok 0x64 from E to N;
  ow-moblin 0x53, 0x52, 0x42) and Dungeon 7's rooms: goriya (0x79, 0x69, 0x59, 0x49, 0x38, 0x28, 0x18, 0x19, 0x1a,
  0x1b, 0x29, 0x2b), boss-digdogger (0x39, 0x1c), equipment-room (the cellars 0x4a, 0x7b), dodongo-crossing (0x0c),
  wallmaster (0x0d), boss-aquamentus (0x2a). Round 27 adds the leg to the magic sword (ow-moblin 0x42 from the cave,
  0x52 from N, 0x51, the Lost Woods 0x61; ow-lynel 0x50, 0x60, 0x32, 0x22; the new ow-ghini: the graveyard 0x40,
  0x41, 0x31, 0x21 and its sword cave) and Dungeon 6's rooms: the new wizzrobe (0x78, 0x38, 0x28, 0x29, 0x3a, 0x2c),
  stalfos-keese-gel (0x79, 0x58, the triforce room 0x0c), zol (0x68), trap-room (0x48), vire (0x39, 0x2d), like-like
  (0x1d), equipment-room (the tunnel 0x08), the new boss-gohma (0x1c). Round 28 adds the leg to Dungeon 8 (ow-lynel
  0x22 by the whirlwind; ow-octorok 0x3c, 0x4c; ow-moblin 0x4d, 0x5d, 0x6d and its burned tree) and Dungeon 8's
  rooms: stalfos-keese-gel (0x7e, the triforce room 0x2c), boss-manhandla (0x6e, crossed with one bomb), darknut (its
  Blue Darknuts: 0x5e, 0x4e, 0x3e, 0x3f), equipment-room (the tunnel 0x2f), pols-voice (0x4c), boss-gleeok (0x3c).
  Round 29 adds the leg to Dungeon 9 (ow-octorok 0x37 by the whirlwind; ow-zora 0x38, 0x47 and its heart cave, 0x28,
  0x27; ow-leever 0x48; ow-boulder 0x17; ow-lynel 0x07, 0x06, 0x05) and Dungeon 9's rooms: the new lanmola (0x55),
  patra (0x16, 0x27, 0x61, 0x52) and ganon (Ganon 0x42, Zelda's room 0x32); wizzrobe (0x65, 0x15, 0x17, 0x07, 0x05,
  0x20, 0x10, 0x31, 0x30, 0x04), stalfos-keese-gel (0x76, 0x66, 0x26, 0x06, 0x62), like-like (0x14, 0x51, 0x41,
  0x03), zol (0x63), equipment-room (the cellars 0x60, 0x00, 0x70, 0x75, 0x4f, 0x67, 0x77). 3:0x4b left the route in
  round 22 but stays tagged (no start states); 0:0x56 and 0:0x57 are back on the route (the coast stretch's plain way).
  Round 32 (`d3first`) adds the rooms only that route crosses: zol 3:0x4b, stalfos-keese-gel 3:0x4a, ow-zora 0:0x46
  and 0x2d's secret cave, ow-leever 0:0x29, 0x2a, 0x2b (screen scrolls), ow-tektite 0x0c's cave (the blue candle),
  ow-moblin 0:0x62 and its cave, 0x3d's cave; the families keep their rooms on both routes, and fifteen have a
  route run for `d3first`'s wood-sword half (Where things stand).
- Rejected ideas stay rejected (marked in `backlog.md`). Dungeon 1's wooden boomerang, once kept as a rejected skip,
  is never taken on any route (the owner, Dec 13: "the regular boomerang is never touched"; 1:0x44 crossed W to E,
  `docs/decisions.md` 2026-12-13).
- **Start states** (`triforce/states/`, `TFZSTATE` files) must be clean pre-entry states: delete bad ones
  rather than keep them (originals are on the `v2-stable-retro` branch). No 16-heart states: max hearts follow
  the route (3 through Dungeon 2, 4 after Dodongo, 5 after the 0x2c heart cave, 6 after Aquamentus, 7 after
  Manhandla, 8 after Gleeok, 9 after 0x5f's heart container, 10 after 0x2f's cave, 11 after Digdogger, 12 after
  Dungeon 7's Aquamentus, 13 after Gohma, 14 after Gleeok of Dungeon 8, 15 after 0x47's heart container), counted
  along the stretch way a step is on (a plain-way step doesn't count the clip way's heart room).
  States are named `<level>_<room><entry>[_v<visit>]_<chain>`: a later visit of the route to a room from the same
  side adds `_v2`, `_v3`, ... (`0_1be_v2_0`; the first visit keeps the bare name; `docs/architecture.md` "State
  names"). Boss rooms keep only the fight entry.
  **`d3first` (a route with its own start states): one state per door, real, from one walk** (round 44, the owner,
  Nov 25: "We should only need 1 save state per 'door/entry' to a room to do all of our work", "The layout that
  spawns should be real, not fake", "We should never train on an un-real state"): chain 0 only, every state from
  `python -m triforce.entry_states walk --route d3first` (power on by controller inputs, the machine carried from door
  to door with no redraw, no fresh room, no refill; each room's kills by routes.yaml `clear:`; since 2.0.5.0 one walk
  carried from power on to Ganon's room, resumed where the route changed (`walk --start-step N --source <carry>`), a
  fight the explorer can't end played by a rule or a won game as the record's own segment; docs/routes/d3first.md
  "The states as built"), its record
  `triforce/states/d3first_walk.json` (each walk's commit and start, every door's walk, bytes and file sha256). A
  state no walk made, or a walked file edited afterwards, is UNWALKED to the audit; `build` and `path` refuse the
  route.
  Its rooms hold the memory real play leaves (3x5b's last pass makes 2 Darknuts; 3x59 from S, 1x23 from W, the
  Olive Garden out of its cellar make none). `d2first` keeps chains 0–2 built by `entry_states build|path`
  (staged under `target/entry-states/<ts>`, then `entry_states install <dir>`). Check every state with `...
  audit` (it enforces these rules and exits 1 on a problem). On `d2first` a room whose fight the explorer can't
  clear (round 24: the Olive Garden) is crossed by `build --skip-fights` (the states after it marked
  `fight_skipped`) until a model clears it; then those states are rebuilt from chain runs' harvested states
  (`eval-chain --harvest`), their hearts refilled as every entry state's (`write_entry_state`).
- **Training mixes full health (sword beams) and partial health** (`full_hp: 0.5`; partial down to
  `hp: [0.15, max]`; the owner, Nov 12: boss-gleeok `[0.5, max]`). The beam look-ahead must credit the firing step.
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
- **A feature switched off for the route stays working: a 100% run is coming** (the owner, Dec 8: "a 100% run is in
  the cards in the future, so when we disable boomerangs here, the underlying rust code has to still work and be
  maintained because we DO get a boomerang in a 100% run. This may be a theme."). Turning an item, action or rule off
  for `d3first` is a mask, a route setting or a task switch, never a deletion: the code behind it (the boomerang's
  action and executor, its look-ahead, its observation, its tests) stays built, tested and maintained, and a change
  elsewhere that breaks it is a bug even while no route uses it.
- **No potions, no CONTINUE** (the owner, Nov 19: "We aren't doing potions or continues, that's the call"): a run is one
  life from where it starts to the ending, and it never buys or takes a potion (0x47's take-any gives the heart
  container; the medicine shops are not on the route). A death ends the run; the game's CONTINUE is not modelled,
  measured or trained. The survival budget of Dungeons 6, 8 and 9 (more hearts lost by the rooms than the
  containers hold, no refill but drops) is closed by play: hearts carried into the dear rooms (`reward.heart_value`,
  starts at the hearts runs bring), block clips, drops, the planner as a teacher.
- **Bombs (the owner, Nov 11; supersedes "bombs only where the route needs them"; round 26: granted bombs and the reserve
  inside bomb-wall rooms)**: a family's `items: {bombs: MODE}`
  (`env::config::BombUse`, checked every step in training and chains): `free` (goriya, darknut, moldorm, Dodongo,
  Manhandla, Digdogger, vire: bombs as a weapon while Link holds more of his own than the route's `bomb_reserve`),
  `required` (ow-tektite, ow-octorok since round 22, trap-room, stalfos-keese-gel, gibdo, dodongo-crossing: their
  `requires_bombs` rooms, the 0x2c and
  0x67 rock walls, D3's 0x4c wall and D4's 0x21/0x11 walls; 0x21 from S since round 21: `CLIP N` off the island, one
  step down, then `BOMB N`; round 22: BOMB is offered there only where the bomb opens the wall the objective
  leaves through, else only on the 10th kill),
  `never` (boss-gleeok: only the sword hurts him), `tenth` (the rest:
  only the 10th damage-free kill, `$50` = 9, whose bomb kill arms a forced drop of 4 bombs; allowed in every mode
  but `never`, below any reserve). **A granted bomb opens the wall and does nothing else** (round 26, decisions
  2026-11-17): while the cheat ledger holds a granted bomb in a bomb-wall room, BOMB is offered only in reach of the
  wall the objective leaves through, in every mode and on the 10th kill too (before, a `free` family threw it at a
  monster and was handed the next: 7.8 cheated bombs a Dungeon 7 run, 1.1 a Dungeon 3 run in 3:0x5b); Dodongo's
  room has no wall, there the granted bomb is the weapon. **No route hands items over** (the owner, Nov 21: "Don't
  blindly add 8 bombs. The goal is a win without a cheated bomb."): round 32's route grant (routes.yaml `grant:`,
  8 bombs at `d3first`'s Dungeon 5 entrance) is removed in 2.0.0.3 and must not come back in another form; what a
  route lacks is a problem of its bomb economy to solve, and the wall bombs still cheated are counted and
  reported in every result until they are gone. **The reserve means the same inside a `requires_bombs`
  room as outside**: a `free` family at or below it bombs only the route's wall there (before, such a room was free
  ground whatever the reserve). A fight the bombs are kept for says so on its own route step: `bomb_reserve: 0` on
  3:0x5b's last pass (the room's own four bombs pay for what follows), in Manhandla's room, the Olive Garden, on
  Digdogger and on Dungeon 7's Aquamentus. routes.yaml `bomb_reserve: 6` from Dungeon 3's entrance (round 22: the
  walls of 0x5b and 0x4c, a spare each, 2 for Manhandla), 2 from Dungeon 4's (its two walls), 8 in Dungeon 5, 3 from
  Dungeon 7's (the walls of 0x69, 0x19, 0x1a) and 2 from 7:0x1b (0x0c, 0x29); D3's central Darknut room fights first
  and takes its bombs on its last pass whatever Link holds (round 23; W → E through its own bomb wall). A model
  trained before the rule used granted bombs as its weapon where it had none: darknut in 3:0x5b (Dungeon 3 loses
  about 5 points until it is continued under the rule), goriya in Dungeon 7's wall rooms.
  Every family trains with
  `ram_randomization: {bombs: [0, 8], bombs_share: 0.5, help_count: [0, 9]}` (`bombs_share`: half the resets keep
  the start state's own bombs, round 19). A Darknut facing opposite to Link's facing when he placed
  a bomb takes no damage from it (ASM and measured, round 19). Overworld families don't bomb but for the 10th kill
  and the rock walls of 0x2c (ow-tektite) and 0x67 (ow-octorok).
- **The owner's three bomb rules (Nov 22, round 37, 2.0.0.6; routes.yaml's top-level `bomb_rules:`, on `d3first`
  only: `d2first` is in scope "when we go back and work on that single-model", one entry under its name; its
  table and the reading in docs/routes/d3first.md "Bombs")**:
  1. "In dungeons, link should only use bombs in rooms it somehow needs to clear. For example, it's fine to use
     bombs in 0x59 because we have to clear the room to open the south door, in 0x69 it needs to slide past the
     darknuts to get the raft, then out of the room (I use sword-hit an enemy to make them pass-through in this room,
     not kills with bombs)." `fights_only: true`: in a dungeon room the objective does not fight (a crossing, or a
     fight that is over) a `free` family's mode is capped at `required` (the wall the step leaves through, the 10th
     kill); in a fight the family's mode and the reserve stand; the overworld is untouched.
  2. "0x5b is a great example, the point of fighting the darknuts in that room is to get the bomb drop, wasting the
     bombs to kill them is not the right play. BUT link still needs to bomb the wall to get through there. So no
     bombs except the 1 to blow up the wall." `wall_only: [3:0x5b]`: no weapon bomb there, a fight or not. Made a
     blanket rule on Nov 26 ("we should NOT be using bombs in rooms we fight for bombs, other than 10th streak to get
     more bombs or to open wall-doors"): `treasure_wall_only: true`, every step taking its room's bombs plays as a
     `wall_only` room (2:0x1e, 3:0x4a, 3:0x5b's last pass, 5:0x65 E, 7:0x1b, 8:0x3f, 9:0x16 N).
  3. "I want to raise the 'get bombs from this room' floor, so in 0x5b he should fight the darknuts if he has 7 or
     less bombs, up from whatever it was. This is a blanket rule not for this room." `treasure_below: 8`: every
     step taking a room's bombs fights for them when Link comes in with 7 or fewer (a step's own `if_bombs_below`
     gives way), and that decision holds for the visit: the treasure is taken while he holds fewer than the bag's
     maximum, a drop lifting him over 7 mid-fight notwithstanding; a treasure lying in the room is wanted below the
     maximum whatever he came in with (the owner on 8:0x3f, Nov 22: in with 2, a drop to 6, the room's bombs left).
     Under a floor, dropped bombs below the maximum are shaping targets in every family and, once the fight is over,
     the only targets while reachable (none at 8). A room's own floor is `treasure_below_rooms`, the override the
     owner allows for 7:0x1b ("you have the ability to skip that fight for bombs if it kills too many runs"):
     measured both ways in round 37 (12.6% / 12.7% on `d7`), left commented in routes.yaml for the lead's decision.
  Over all three: "we must ALWAYS allow bombs and deeply encourage them if we are on the 10th kill force drop, no
  matter the room or enemies, that remains true." Every mode but `never` (boss-gleeok's) offers BOMB on the 10th
  damage-free kill in every room (a granted bomb still opens only its wall); the bomb kill pays
  `reward-armed-bomb-drop`, the drop's pickup `reward-gained-bombs`, in every family. **The one exception**
  (the owner, Nov 28: "the 10th streak is unimpeachable [...] However we need a way to disable the '10th bomb slot'
  in rooms where no human would choose to do it"): `bomb_rules: {tenth_off: [rooms]}`, where a streak of 9 offers
  no BOMB (the mask's reason `tenth-off`; the room's other rules stand); on `d3first` 9:0x62, the Keese room on the
  way to Patra 2 (its drop is kept only by perfect play to a Wizzrobe rooms later: seed 817 spent 2 bombs there and
  lost it at the next room's first hit), 6:0x58, Belphry (the owner, Nov 29), and 6:0x38 (2.0.4.0, from the owner's
  review of the slow rooms: every bomb laid there was a 10th-kill try, and the empty bag then cheated 6:0x28's wall).
  Add a room only on the owner's word.
- **No golden race in the process** (the owner, Dec 13: "From here on we are dropping a golden race. Those were used
  when our winrate was so low that we had to stitch together a fake win to see what it could look like. We now win so
  often it's no longer relevant."): the code stays (`triforce job golden`, `zelda-headless.py --golden`), run only
  when asked; a landing keeps the best whole run from power on.
- **Every replay is kept** (the owner, Nov 22: "I want these golden run replays of particular model versions saved
  somewhere. Possibly checked in. I want to go back to previous runs and say 'see this was a problem' [...] You are
  welcome to use /backups [...] Keep 2tb free there"). **A landed version's replays live in the shared store**
  (the owner, Nov 29: "Instead of ~/triforce-runs, shouldn't these replays be in the same folder structure we use for
  the rest?"): `~/triforce-shared/replays/<version>/` holds `best/` (the best whole run from power on, and the golden
  run of a version landed before Dec 13 or adopted with `--golden`; each with a JSON: seed, board time, cheated
  items, source), `1000/` (the official measurement whatever its size: the two sets of whole games from power on,
  every game's replay and the records; before Dec 18 also segment chains), `stats/` (since Dec 18, what the landing
  reports, from the two sets alone: the dungeon table, zelda-map's room statistics, the record, the speed card and
  `kept/`, the best, the worst and up to 3 stuck runs in different rooms) and, for a version landed before Dec 18,
  `250/` (the 250-run test's record and kept replays), filed once and read-only by `triforce land replays VERSION`
  (it names the version: never read it from a replay's META, which says the version of the code that played;
  `docs/data-layout.md`); `triforce replays [VERSION]` prints where each is. Never a measurement kept in a folder of
  its own outside the store.
  `scripts/archive_replays.py PATH... [--version VERSION]` names each replay from its META
  (`<version>_<route>_<kind>_<networks>_<frames>f`), checks golden and single runs into `replays/` as plain
  `.tfreplay` files (committed; never compressed under `~/git`: the owner, Nov 23, "hard to watch") and keeps every
  replay in `/backup/triforce/replays/<version>/<kind>/` (one `.tfreplay.bz2` each; segments one 7z per directory;
  `--kind runs-250 --label best` for a backup-only kind; `index.jsonl`: each replay's SHA-1, META summary, path and
  where it was found). `triforce land` and `triforce job golden` run it on what they keep.
  **`/backup/triforce` is an organised archive, by
  version** (the owner, Nov 23; layout: `/backup/triforce/README.md`, contents: `INDEX.md`): run dirs once under
  `models/runs/` (`scripts/backup_models.py store`), the team each version played in `models/teams/<version>.json`
  (**at every landing:** `scripts/backup_models.py manifest VERSION <a chain of the landed team>.meta.json`, then
  `triforce-lead backup --apply` through the queue and `index`), worktree data under
  `worktree-data/<date>_<branch>/`. Remove a finished worktree with `scripts/tidy_worktrees.sh NAME...` (replays,
  models and data kept that way first). `/backup` (a separate 8 TB disk) keeps
  at least 2 TB free. **What must be kept** (the owner, Nov 22): "a golden replay saved per model version (and if
  there's a reason to collect more than one, like 51-networks vs single-network do that too). If you also happen to
  get a run from the start to the end (no golden run, no segmenting) save the best one of those too per version of
  the model [...] Best is defined as 'fewest cheated items, completed in the fewest frames' in that order." (The
  golden replay per version was dropped on Dec 13, above; the best whole run is still kept.) Other
  replays (deaths included) may be kept to peek at later, within reason. Near the 2 TB floor: **ask the owner what
  to trim; never trim without asking.**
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
- **Solved rooms are recorded and compared, never trained on** (the owner, Nov 25: "We aren't going to change the
  trainers or this run. However, we are going to compare at the end of this full retraining if the agents learned
  the 'Solved' route or not."): a room he calls solved (a human-perfect way through that works every time) is an
  entry of `triforce/solved_rooms.yaml` (the way in the lead's words beside his, the takes, the conditions, the
  phase test's rates, the criteria; `docs/owner/solved-rooms.md`). **No cellar is ever solved** (the Keese move).
  At the end of a retrain `triforce solved compare` reads the new team's chain replays beside the last team's and
  the table goes into the round's document. Nothing in the file reaches a reward, a task, a demonstration or the
  route unless he says so.
- **The full model is offered valid plays and must choose correctly; no engine-side corrections of its habits**
  (the owner, Dec 12: "I'm not a big fan of engine-side corrections no. It would be fine for teachers to have
  something like that but the full model should be offered valid plays and choose correctly"). A habit the student
  shows (3x7b's walk past the door window, bombs laid facing a Darknut) is fixed by training (a teacher retrained, a
  PPO arm), never by cutting an action short, playing it for the network or masking a valid play away for it.
  Teachers may have such aids. Route policy stays route data (which rooms take a 10th-kill bomb, bomb rules), and
  the engine's macros for things a player does by rote (the dock warps, the whirlwinds) stay.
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
  itself, written as it goes (decisions owed, results, golden and single runs with their paths, newest first). When
  the owner asks for a check-in the lead opens it in the editor without asking (`code-insiders
  target/owner-review/CHECKIN.md`) and gives only a brief console summary with the tables; heavy text and decisions
  stay in the document. After the owner answers, the answered parts move to a dated "answered" section.
  **Every check-in opens with "How it's going"** (the owner, Nov 26: "I can't course correct from raw numbers, I need
  them, but I desperately need a qualitative assessment too"): a plain verdict (going well / mixed / off the rails)
  on whether training is working and whether the model being built is on track to match or beat the previous team,
  with the reasons, what worries the lead, what he is doing about it and what he would change; then the numbers,
  each table saying in a line whether it is good or bad and against what (the previous team on its own route, and
  on the same starts). When something looks off and enough has trained to show it, the lead may record replays for
  the owner to watch (paths in the check-in, what to look for) and ask what he sees: he often spots what is going on
  or points somewhere the lead didn't look.
  **A quick read the moment a training finishes** (the owner, Nov 26: "when something completes a SMALL benchmark
  should be run to get a read [...] a couple of minutes [...] up to 10 [...] I want a read, not certainty"): the lab
  trainer does not evaluate at the end of a run, so the lead queues, as soon as a training ends, a few minutes of
  express chains of the rooms it plays (from each dungeon's entrance, about 100 runs) beside the previous team on the
  same starts, and writes the read into the check-in before the owner asks. No evaluations along the way while a
  training runs, unless the owner asks for a check-in mid-run: then measure its latest checkpoint at once.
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
- **0x0a before the white sword:** leaving S is a `retreat` (routes.yaml `retreat: S`; neutral by default, ow-lynel
  ships `endings: {retreat: soft-failure}` for the baseline), and a chain run goes on (0x1a sends Link back N).
  Whether a model learns to use it is open.
- **The training GUI is for a colorblind user:** never red vs green. Good = blue, bad = red, purple in between.
- A damage penalty for rooms Link only has to cross was tried twice (round 6) and dropped: it didn't help the
  chains, and a penalty like that could also discourage required bombing later.
- Deferred by the owner: mapper (explore / entry_states) JSONL logs with their own GUI view (`backlog.md`, Driver section).
- **Two routes (the owner, Nov 19).** `d2first` is complete once the owner's changes from watching the first complete
  game are in (Dungeon 1's entrance door trick, its skipped key rooms and its bombed wall; Dungeon 6's 0x78, 0x29
  and 0x2d; Dungeon 8's 0x4c; Dungeon 9's 0x56). **`d3first` is built beside it and both are kept**: the wood sword
  until the magic sword (no white sword), Dungeons 3, 4, 1, 5, 2, 7, the magic sword, 6, 8, 9, by screen scrolls,
  recorder warps, the blue candle, three secrets and the heart containers of heart rock, the ladder, the raft and
  0x47; Dungeon 3 by 0x4b, 0x4a and 0x49 on the way in (0x5a only on the way back); the dungeons otherwise as on
  `d2first`. "The models should overlap in most cases, but you are allowed to train specific ones if this route
  needs specific training." **`d3first` becomes the main route when it works, "works as defined as 'a golden path
  eventually succeeds'"; `d2first` is then the secondary** ("d3 is the faster route, and it's what is used by
  speedrunners"): **met and landed in 2.0.0.0** (Nov 20: `registry.MAIN_ROUTE = 'd3first'`; `--route d2first` plays
  the other). Missing bombs, keys and rupees are cheated and counted on both. Route data:
  `docs/routes/d3first.md`; the dungeons and shared legs are routes.yaml `blocks:` both routes `include:`, so a
  change to one is a change to both (decisions 2026-11-19 "`d3first` as route data"). A route run
  (`triforce promote FAMILY RUN --route d3first`) plays only `d3first`'s steps before the magic sword; a late run
  (`triforce promote FAMILY RUN --route d3first --late`, `models/<family>/late.d3first`, round 38) plays only its
  steps from the magic sword on, in the family default's place: the way to change `d3first`'s later rooms without
  touching `d2first` (no `promoted.*` name; `triforce list` shows it). A change to a family's default run changes
  both routes and is measured on both.
- **Old worktrees are deleted once their work is on `main`** (the owner, Nov 19: "you can always delete old worktrees.
  Once things are merged into main, delete them and keep stuff tidy"): `git worktree remove` (the branch stays);
  first copy out what is not in git and still wanted into the shared store (runs, demonstration snapshots: every
  `--demos` file a lineage used must stay findable there), harvested states, chains of record.
- **Experiment data is cleaned up as it stops being needed** (the owner, Nov 22: "Yes please clean up experiment data
  occasionally. When we don't need it remove it, but you can run all the way down to 30gb free and we are ok... I
  still want it cleaned up before then"): recorded datasets and their caches, finished rounds' worktree data under
  `target/worktrees/`, candidate run dirs nothing names; never the promoted runs, the demonstration files a lineage
  used, the chains of record of the last two landings, the owner's `trajectories.prev-*` and videos.
- **The job queue is the machine's capacity, not a fault** (the owner, Nov 22: "We have only one computer and we are at
  full capacity [...] The queue is working as intended, and we can't go any faster unless we further optimize the
  runs"). **Watch the speed instead:** "You should occasionally check steps per second, episodes per second, etc to
  make sure they haven't greatly dropped. If they have check why and perhaps fix the perf problem." Reference
  numbers on this machine, busy (Nov 22): the Rust actor about 830 decisions a second on 10 envs (`python -m
  triforce.lab.bench speed`), a lab training about 690 decisions a second with 8 parts, the generic torch path 1.6
  to 2.9 times slower, one step about 17.5 frames, a full-route chain of 1000 runs about 6 minutes at today's run
  lengths; `docs/performance.md` has the quiet machine's. Every agent that trains or chains reports its decisions a
  second; a drop of a third or more against these is looked into before more work is queued.

## Versioning (the owner, Nov 11; the third number and model compatibility redefined Nov 23)

- **One version, `MAJOR.MINOR.GEN.REV`, in the `VERSION` file** (now `2.0.4.0`, the fourth fresh generation's one
  network; every version since 2.0.1.0 is in
  `docs/model-versions.md`; 2.0.0.16: a training reset writes Link's hearts as the game holds them
  (`env::start_states::hearts_encoding`: a whole number of hearts below full was written with an empty partial heart,
  which the HUD draws the same but which survives one hit more: 22% of zol's and 15% of darknut's resets on `d3first`;
  found by the owner playing `emu-zelda.py`; chains and replays carry the game's own hearts and are unchanged, single-room
  evaluations with randomised hearts read lower); 2.0.0.15: Manhandla's 3:0x4d and Dodongo's 2:0x0e are `bomb_weapon` rooms
  (game.yaml): Link is never left without a bomb there, whatever the state of the room's walls (the owner, Nov 23;
  round 24's "the need ends when the room's bomb walls are open" had given Manhandla's room no bomb since: Dungeon 3
  39.2% -> 45.7% of 1000 runs paired, no network changed); 2.0.0.14: the engine plays `d3first`'s two
  whirlwinds, 0:0x0b out of Level 5 and 0:0x22 out of Level 6, as macros (routes.yaml `macros:`; the leg out of
  Dungeon 5 82.3% -> 89.3% of 1000 runs paired, round40.md "Engine macros"; no network changed); 2.0.0.13: `d3first` crosses 2:0x3e (the
  Moldorm left) and takes 9:0x56's key instead, moldorm `r39t-moldorm` through `promoted.d3first` and like-like
  `r39t-like` through `late.d3first` (Dungeon 9 6.7% -> 51.2% against 53.0% fighting the Moldorm, 1000 runs paired;
  round39.md "Moldorm crossed, 9:0x56's key: the two fine-tunes"); 2.0.0.12 was `ow-lynel`'s `late.d3first` run for the leg
  after Dungeon 6 (33.3% -> 100.0%, 1000 runs; decisions 2026-11-23); 2.0.0.11 was `ow-lynel@d3first` for the leg
  after Dungeon 7 (24% -> 99%), rupees rewarded once a pickup and the beam terms, round38.md "Beams at range; rupees
  per pickup"; 2.0.0.10 was a fresh `ow-start@d3first` for
  the opening and a `pols-voice` for 8:0x4c that leaves the key, round38.md "The owner's three causes"; 2.0.0.9 was
  goriya's head and Dungeon 8's
  three through `late.d3first`, round38.md "2.0.0.9"; 2.0.0.8 was hit heads playing eight `d3first` families,
  round38.md "2.0.0.8"; 2.0.0.7 was 0:0x2d's rupee cave leaving
  `d3first`, its states after 0x2d rebuilt; 2.0.0.6 was the owner's bomb rules; 2.0.0.5 was the owner's corrected
  `d3first`, the two dock warps as engine macros, its rebuilt states, the lab's yardstick on them; no network retrained;
  2.0.0.4 was the lab, `docs/lab.md`: runs over several families, teachers, networks of any shape beside today's,
  the yardstick; no network's play changed; 2.0.0.3 was `d3first`'s bag of 8 bombs at
  Dungeon 5 removed, the owner's checkpoint; 2.0.0.2 was round 34's two late `d3first`
  route runs, darknut `r34d5-dg-s362` and boss-digdogger `r34d7b-dig-s1`; 2.0.0.1 was round 34's other `d3first`
  route runs, Dungeon 4's entrance states, Dungeon 7's bag reserve and the training-only stall ending; runs stamped
  2.0.0.0 load as they are, the first three numbers being equal (the rule then); 2.0.0.0 was the `d3first` route,
  the main route since its golden path reached the ending, with round 33's `d2first` runs; 1.9.0.1 was rounds 30
  and 31 on `d2first` as phase IX changed it; 1.9.0.0 nine dungeons, rounds 28 and 29's Dungeons 8 and 9 to the
  end of the game; it carries round 26's schema 6 observation of 1.5.1.0, the one input change for Dungeon 7 to Ganon,
  decisions 2026-11-16; earlier runs are stamped 1.9.0.0, not converted; 2.0.0.0 changes no input, so a 1.9 run was
  stamped 2.0.0.0). It is the
  single source: `triforce.__version__` and `_native.VERSION` read it, `pyproject.toml` and `uv.lock`'s entry for
  the project repeat it (a bump updates both: uv rewrites a stale lock in any checkout that runs `uv run`) and the
  Cargo workspace version is its first three numbers (`tests/test_version.py` checks all of them).
  - **A fresh generation breaks the ship of Theseus** (the owner, Nov 23): every network the version plays is trained
    from scratch by today's pipeline (route data, states, curricula, rewards, recipe): no weights carried from an
    earlier generation by continuing, warm-starting, converting or imitating its networks (a student may learn from
    the same generation's fresh teachers). It shows the approach is repeatable, not a hull rebuilt plank by plank.
    `MAJOR`, `MINOR` and `GEN` bumps all require one.
  - `MAJOR` changes only when the owner says so, with a fresh generation. **2.0 is said (Nov 19): the `d3first`
    route** (above, "Two routes"), landed Nov 20 as 2.0.0.0 (before this rule: its networks were carried over).
  - `MINOR` +1 for a big change (the owner, Nov 19: "We are going to drop the 'dungeon # is the minor version'.
    From here on, minor version bumps are big changes"), with a fresh generation. Through 1.9 it counted the
    dungeons the route completes (1.3 = three).
  - `GEN`, the **retrain generation** (the owner, Nov 23): +1, `REV` back to 0, for a fresh generation without a
    bigger change, e.g. 2.0.0.123 -> 2.0.1.0. Nothing else bumps it. Until Nov 23 the third number was `COMPAT` (+1 on
    a change old models could not load); every version through 2.0.0.11 was numbered by that rule, none is
    renumbered, and none was a fresh generation.
  - `REV` +1 for every other change to what plays or how it trains: rewards, env or training code, networks
    continued or replaced within the generation, and an observation or action change, including one whose old models
    `triforce convert-model` widens instead of retraining them.
  - Doc, GUI and tool-only changes bump nothing. A bump is its own line in the commit that causes it.
- **Whether a model loads is decided by its checkpoint's schemas, never by a version** (the owner, Nov 23).
  `registry.load_checkpoint` (every load: chains, evaluation, play, `--load` and warm starts, promote) refuses a
  model with `SchemaMismatchError`, naming its path, what differs and the version that trained it, unless its
  `action_schema_version` is `ACTION_SCHEMA_VERSION`, its network architecture (`model_config['arch']`, absent:
  `zelda`) is one `triforce.nets` builds, and its `obs_schema_version` is from `OLDEST_OBS_SCHEMA` to
  `OBS_SCHEMA_VERSION`, an older one's `model_config.obs_spec` a subset of today's `OBS_SPEC`
  (`registry.schema_problem`). An input change so bumps the schema it changes (`OBS_SCHEMA_VERSION` in
  `crates/env/src/observation.rs`, `ACTION_SCHEMA_VERSION` in `crates/zelda/src/actions.rs`); one that changes what
  an existing observation column means also raises `OLDEST_OBS_SCHEMA` (beside `OBS_SCHEMA_VERSION`) to the new
  schema; a new network is a new
  `arch`. Models of a schema no longer read are widened by `triforce --models-dir MODELS convert-model --promoted
  --out DIR` (or `convert-model RUN_DIR... --out DIR`; `triforce/convert.py`, extended for the change), which writes
  widened copies (source untouched) that act bit for bit as their sources (round 26's proof, decisions
  2026-11-16), or retrained. There is no override: a model of another schema would misread its inputs.
- **Every run dir carries a `version` file**, written when the checkpoint is saved: provenance (which code trained
  it), carried into numbered checkpoints, chain metadata, replays and `convert.json`; it decides nothing about
  loading, and a run without one loads like any other. `triforce stamp` and `--allow-incompatible-models`
  (`TRIFORCE_ALLOW_INCOMPATIBLE_MODELS`) went with the old rule (Nov 23).
- Tag releases `vX.Y.Z.R` on `main`. **Models are not checked in** (too large; kept in `/backup/triforce`, "Backups").
- **Replays are `TFREPLAY` files** (`crates/replay`, `triforce/replay.py`) with their own integer `REPLAY_VERSION`,
  independent of the repo version. Every format change bumps it (the owner, Nov 23: replays never need to be
  readable by older readers; version 2 added TARGETS, MASKS and the always-on DECISIONS, version 3 (Nov 25) the RESET
  event, the console's RESET button `zcore::ZCore::reset` pressed by `emu-zelda.py --reset`, version 4 (Nov 28) the
  LOAD event and LOADED state, a savestate loaded mid-replay, stored once, version 6 (2.0.3.0) the embedded states are
  `TFZSTATE` version 7, version 7 (Dec 8) controller 2's buttons, the INPUTS2 section, written only when one was
  pressed (the Up+A trick), so a replay without it is version 6's size); a reader refuses a newer replay by name and
  keeps reading every earlier version it can. `corpus/replays/` must keep verifying (`tf replay verify`, a cargo
  test): a deliberate break moves those files to `corpus/replays/retired/`, bumps `REPLAY_VERSION` and records new
  ones. Replacing a corpus file pins new facts: `crates/tools/tests/cli.rs` `the_replay_corpus_still_verifies`
  checks each named file's frames and version, so update it and run `cargo test --release -p triforce-tools
  --features zelda/zcore --test cli` with the swap (Nov 22: a swap without it failed the suite; the core was
  sound). From 1.3.1.0 a `MachineState` layout change adds a decoder for the previous `TFZSTATE` version instead of
  refusing it (replays embed states). **`TFZSTATE` version 7 (2.0.3.0; the owner, Dec 3: "The observation's per-frame
  memory is saved in state files") changes no byte of the machine**: it adds sections beside it, of which the watch
  (`zelda::watch`, section `WTCH` with its own `SECTION_VERSION`) is the first; version 6 files load bit for bit and
  unwatched, a state the emulator alone writes carries no section, and nothing derived ever goes into `MachineState`
  (the rule sound follows, below; `docs/architecture.md` "State files": what a load keeps of a saved watch, what a
  new field of the watch must do, `tf state info`). Play (play-zelda with its live cell, zelda-headless, the golden path) is
  stochastic by default (one constant, `registry.PLAY_ACT`, since round 23 `temperature:0.5+relax:16`, the same
  rule as every `act` file); `--act model` or any act mode
  (`argmax`, `floor:0.1`, `temperature:0.75`, `escape:16`, `temperature:0.75+relax:16`, ...: `docs/rust-actor.md`
  "Act modes", round 23) beside `--clips on|off`; evaluation follows each model's act mode (the same rule). `escape:N` plays argmax
  until Link has made no progress for N decisions, then draws; `relax:N` draws by the other rules until then, then
  from the plain policy (so `temperature:T+escape:N` is mostly argmax, `temperature:T+relax:N` draws every action).
- **Recording and replaying** (`docs/architecture.md` "Replays", "Headless play and the golden path",
  "Watching"): `triforce eval-chain|evaluate --replays DIR`, `zelda-headless.py OUT [COUNT]
  [--wins-only|--deaths-only|--stuck-only] [--golden] [--clips on|off]`; optional streams `--streams
  rewards,keyframes`. **A replay says on its own what the agent was steered to, what it could do and what it
  chose** (the owner, Nov 23; version 2): every replay carries the objective and its role-labelled targets
  (TARGETS, `obs` or `reward-only`), the action mask with the rule behind each block (MASKS) and every decision
  (DECISIONS: the network, the action, the quantized distribution, the hit head's danger, the act mode's draw,
  the planner's vetoes), all named by its own META, which also describes each network that made a decision in it
  (family, run, checkpoint SHA-1, architecture, outputs; the rest of the team by name, run and checkpoint SHA-1)
  and a chain run's record. Keep it that way: a new target kind, role or network
  output is a new META name, never a filesystem path (`test_a_replay_holds_no_filesystem_path`), and what is
  computable from RAM is not recorded again. A chain's report and runs-250 record must be computable from its
  replays alone (`replay.chain_records`, `scripts/full_runs.py report --from-replays`, `stats --from-replays`).
  People read them with `tf replay
  targets FILE [--room L:RR] [--masks] [--decisions]`, `play-zelda.py --thoughts` and `create-video.py
  --thoughts`.
  `tf replay info FILE`, `tf replay verify FILE... [--jobs N]` (the emulator alone, the files side by side on every
  core unless `--jobs`, reported in name order; exit 1 on a divergence). The golden path
  is a race, so which seed wins a segment can differ between two invocations; each saved replay is exact.
  `tf replay clip FILE|DIR... --room 7:1b [--visit N|all] [--playable] --out DIR`: each visit to one room as a
  replay of its own from the machine state there (`--playable`: mode 5 only; docs/architecture.md "Replays").
  Cutting replays down is `replay::rewrite` (`_native.replay_rewrite`): only some streams (`watch=True`: what
  watching needs), only some stretches (each from the machine there, `replay_cut_states`; several joined by LOAD
  events). `scripts/replay_slicer.py` (a queue job) cuts whole runs into room visits by room, boss and family and
  by speed bucket against each room+visit's marks over the runs, or `--compile`s a run's visits back to back.
  `play-zelda.py` plays replays: of runs it simulates in the background and files into queues
  (`best`, `success`, `stuck`, `died`, `random`, `golden`; `crates/theater`), or of the files of a PATH. Its
  simulations run unpaced on `--parallel` (8) cores until the queues are full: mind that next to a training
  round. One cell is heard (yellow frame; key `s`, click to move; `--no-sound`; keys `m`, `e`, `h` and
  `--no-music`, `--no-sound-effects`, `--no-heart-beep` switch the music, the sound effects and the low-hearts
  beep), `--controller` draws the held
  buttons. Clips (round 22): `--clips on|off` starts the runs with the run-time clips switch on or off, key `c`
  turns it off and on for every run started afterwards (the title says where it stands; a cell's strip says "no
  clips" for a run played without). `--live` makes the top left cell a live game the models play while it is
  watched (in the `--act` mode, as the simulations): `c` acts on that run from its next decision and the route
  re-plans from where Link stands ("rest of the run no clips"); its finished runs join the queues. The keys are
  in `--help`. `--thoughts` draws over each cell what its replay says the agent was thinking (objective and
  targets, the mask, the decision). `create-video.py OUT [GRID]
  REPLAY... [--sound [--no-music] [--no-sound-effects] [--no-heart-beep] [--split-audio]] [--controller]
  [--thoughts]` films replays the same way into a video file (`ffmpeg`; `--split-audio`: two audio tracks, music
  and effects).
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
- **A run can start from console power on, and its only randomness is then one number** (Nov 11; `zelda::power_on`,
  `eval-chain --power-on [--name NAME] [--delay N]`). The game's random numbers (`$18–$24`) shift once per
  frame in every game mode and depend on nothing else, with a period of 32767 frames. So the run idles `delay`
  frames on the file-select screen before entering the name: **any delay**, and no memory is written (no RNG poke,
  no spawn-cycle or edge-cell draw). **Without `--delay` a run's delay is its seed in frame rules of 4 frames** (the
  owner, Nov 27: no random start windows; decisions 2026-11-27 and zelda-asm/docs/mechanics.md "The frame rule"): seed k
  waits 4k frames (`zelda::power_on::run_delay`), so the golden race's first run waits 0, then 4, 8, ...; the 250
  test waits 0..996 and a 1000-run chain 0..3996 (evals and tests keep the early frame rules, "because that's how
  people play the game": the owner, Nov 28). **No cap below the register's period** (the owner, Nov 28; decisions
  2026-11-28 "No cap on the power-on wait"): seeds 0..32766 wait 0 to 131,064 frames (36 minutes), one start per
  phase of the register at the first cave, and seed 32767 waits 0 again (`power_on::FRAME_RULES`), so `eval-chain`
  refuses a power-on chain that would play two seeds 32767 apart with models that don't draw. (The game's own
  frame-rule games run longer: `FrameCounter` and `LongTimerCycle` also step on the file-select screen; no run
  waits that long.) The frame rule: the sword cave's walk down moves Link only when `FrameCounter AND 3 = 0`
  (asm:Mode10Stairs_Update_Full). The idle frames are skipped through saved machine states
  (`triforce/states/power_on/idle_<frames>.state`, one every 2000 frames up to 130000: a run idles at most 1999
  frames itself); the run is the same with or without
  them. **Regenerate them with `python -m triforce.entry_states idle` whenever the state format or the emulator's
  behaviour changes** (`cargo test -p env --test power_on_idle` fails until then). The name is 1 to 8 of A–Z, 0–9
  and space; a run refuses `ZELDA` (it starts the second quest; `emu-zelda.py --name ZELDA` plays it).

## Environment

- Setup (README "Getting started"): `uv venv --python 3.12 .venv`, then `uv pip install --python .venv/bin/python -e
  '.[dev]'` (pytest, pytest-xdist, pyyaml, PySide6, pygame). Python 3.12; RTX 4090, 10 cores / 20 threads. ROM at
  `roms/zelda.nes`, `$TRIFORCE_ROM` or the shared store's `rom/zelda.nes`; `triforce job setup BRANCH` makes a
  worktree that reads the store. After changing
  any crate, rebuild the module: `triforce job build --agent A --task T` (`maturin develop --release`, niced; then
  the video's module `trivideo` in `video/py`, which zelda-map's room pictures and `video/`'s tools need; then
  `tf`, `cargo build --release -p triforce-tools --features zelda/zcore`, which the C proof of `zelda-asm/c` runs). The
  build stamps each module with the sources it was built from; the queued tools refuse a module without that stamp
  or older than its sources (round 40, `triforce.build`): rebuild with `triforce job build`. A stale `trivideo` is
  said on stderr when it is imported and as the note `video-stale` at job starts.
- Tests: `triforce job test SUITE... --agent A --task T [--build] [--timeout 60m]`, the suites `python`
  (`pytest -q -n 8 --dist worksteal tests`: eight processes, pytest-xdist; about a minute on a quiet machine, 7
  minutes in one process: `-- -n 0`), `asm` (`pytest -q zelda-asm/tools`), `check` (`asm.py check`), `rust`
  (`cargo test --profile release-tests --workspace --features zelda/zcore`: release without link-time
  optimisation, Cargo.toml; its test programs run 6 at a time, the longest first,
  by `triforce.cargo_tests`: every program runs whatever another did, a failing one's output is shown whole and
  named at the end with its rerun command; the job's progress is "Rust tests" done of the programs' `--list`), `all`
  = the four; several run side by side as one entry, each one's output shown whole at the end (`test python asm
  check` leaves Rust out). **Every test run writes a timing log, not a printout** (the owner, Nov 23):
  `<yymmdd>_<NNN>_tests-<suite>[-<job>]/tests.jsonl` in the main checkout's `logs/` (every pytest run of the repo
  through `pyproject.toml`'s `-p triforce.testlog`; the Rust suite a line per test program, `<package>
  tests/cli.rs`): a line per test (id, outcome, setup / call / teardown
  seconds, worker) and a summary (suite, commit, branch, the job, wall seconds, counts, the load average at the
  start). `triforce test-times [--suite S] [--last N] [--json]` reads them together: the wall time run by run, each
  test's median and worst, the slowest, what grew. A test runs beside seven others: never a fixed port, a shared
  file outside its `tmp_path`, or a time bound that only an idle machine meets; session fixtures run once per
  worker. Every Python test fails after 15 minutes (`$TRIFORCE_TEST_TIMEOUT` seconds,
  `tests/conftest.py`), so a hang ends as a failure with its traceback; the queue's `--timeout` bounds a whole suite.
  Keep them green. Emulator changes: `tf ladder-golden` before, `tf ladder-diff` after (README);
  behaviour gate for emulator changes: `scripts/port_gate.sh LABEL`.
- Training GUI: `uv run training-gui.py` (PEP 723 script; it also serves a read-only web view of the current runs on
  port 22222, every interface: `--web-port`, `--web-host`, `--no-web`, `--web-only` without a window or display;
  `play-zelda.py`, `create-video.py` and `zelda-map.py` run from the venv, which has PySide6 through the `dev` extra).
- **Shared things live in the shared store, `~/triforce-shared/`, outside every checkout; nobody writes there by
  hand** (the owner, Nov 23; `docs/data-layout.md`): the ROM, the data sets as named read-only snapshots, every
  network run (allocated by `triforce train`, sealed read-only when it ends), the teams, what each job filed, and each
  landed version's replays (`triforce land`). Look with `triforce store paths|data|runs|teams|summaries|outputs|log`
  and `triforce replays [VERSION]`. Play a team with `--team NAME` (default the
  current one), an experiment with `--team NAME+zol@d3first=RUN`; train with `--load family@route` or
  `--load FAMILY/RUN` (a continuation is a new run with a parent; an interrupted one continues with
  `--resume FAMILY/RUN`); read data by name with `--data KIND=NAME`. A tool files its outputs by job; a sealed run or
  a snapshot is never written. An old version's tree gets its `models/` with `triforce store view TEAM --into DIR`.
  Until the lead's cutover, the layout below (`--models-dir`, a checkout's own `models/`, `roms`, `trajectories`,
  harvested links) keeps working exactly as before.
- `logs/`, `models/`, `trajectories/` are gitignored. `models/<specialist>/<run-id>/` holds `ckpt.pt`,
  `metrics.jsonl`, `run.json`, `train.log`, `act` (`<mode> <ckpt.pt sha1>`) and `eval.json`, the canonical
  evaluation (the model's act mode, 100 episodes per state, seed 0); other evaluations are
  `eval[-<specialist>][-<act>][-e<N>][-s<seed>].json`. `models/<specialist>/promoted` names the promoted run.
  `triforce list` shows them.

## Working rules learned the hard way

- **Never change `triforce/` code, rebuild `triforce._native`, or change a running specialist's yaml in the main
  checkout while a training round is running.** Training and the background evaluation import the code fresh; a
  mid-round change broke two evaluations (round 6). Code changes go in a worktree (e.g. `../triforce-dev`):
  fast-forward it from `main` first, commit and test there (build its own module with maturin into a separate
  venv, or test the Rust side with `cargo test`), then merge into main once no round is running. A worktree finds the
  ROM, data and team in the shared store (main too, since its own folders went aside on Nov 24 into
  `../triforce.aside-261124` beside the checkout, put back with `python -m triforce.reconcile back`).
- Throwaway scripts live in `/tmp`. A `/tmp` script imports the installed (main) `triforce`.
- **Entry states are saved mid-scroll** (pre-entry: the frame before the room entry, game mode `$12` = 4, scroll
  complete). For one-off investigations (screenshots, ASCII tile maps, objective/wavefront checks) never read the
  screen or the room's tile map from a raw machine restore or during a transition: load through `Game.load` (it
  runs to the first playable frame) and check `$12 == 5` before capturing. Round 6: a mid-scroll screenshot of
  0x5c looked like a different room.
- Launch long jobs through the tool's async/background mode; `( cmd & )` from a shell call gets killed.
- **Evaluations go through the batch runner, as one named group** (the owner, Nov 13): never a string of separate
  `triforce evaluate` / `eval-chain` calls. `triforce eval-batch NAME ...` (`triforce/eval_batch.py`) lists every
  evaluation up front in one log folder (`training.json` kind `eval-batch`), runs them one after another (or family
  evaluations side by side with `--jobs N` within `--parallel` cores) and the training GUI shows one group named
  NAME with a progress bar per evaluation. The chains of a tag: `triforce eval-batch r71-1k --chains r71-1k --runs
  1000 --act model` (what `scripts/experiments/r56_chains.sh` runs); every family's promoted run in both act modes:
  `triforce eval-batch r71-families --families all --acts sample,argmax --jobs 4`; a mixed batch: `triforce
  eval-batch r71-check --chain 'd3: --from 3_7cs_0 --runs 200' --evaluate 'darknut: --specialist darknut --act
  argmax'`. A failed entry is marked and the batch goes on (exit 1); SIGTERM marks the rest `interrupted`; running
  the same batch again skips what is done (an existing chain output, an evaluation file holding the same
  measurement; `--redo` measures again).
- **The job queue: everything heavier than a build or a test runs through `triforce job`** (the owner, Nov 23,
  after 17 chains loaded their teams outside the old per-tool line and held the machine for 25-48 minutes at load
  200). One command, main's (`~/git/triforce/.venv/bin/triforce`, or a worktree's cut after queue v2 of Dec 18;
  never a frozen worktree's own `triforce job`, whose older code reckons by older rules: nothing refuses it, so run
  its work under main's CLI from the tree's folder), blocks until the work
  is done; stdout and stderr pass through, the exit code is the command's; stopping it (SIGTERM, Ctrl-C) stops the
  job (your harness's background jobs cover "start it and come back"):
  - `triforce job run --agent A --task T --subtask S --desc "one sentence" [--express] [--timeout 40m] [--training]
    [--after JOB[,JOB] [--after-ok]] -- COMMAND...`:
    trainings, evaluations, chains, batches, rounds, 250 tests, lab trainings, recordings, benches, explorers,
    `entry_states`, experiment scripts, replay crunching, archiving and backups. `--agent` is your name or your
    worktree/branch, whichever says more, the same for all your work; `--task` the major task (`Retraining`),
    `--subtask` the part (`d3`); `--desc` one sentence of at most 120 characters. The job takes its place in line
    **before** the command starts, at nice 15; our tools (`triforce train|evaluate|eval-chain|eval-batch|
    select-checkpoint`, `scripts/train_round.py`, `scripts/full_runs.py run|runs250`, `triforce.lab.train|record|
    bench`) are asked their work first (training steps, episodes, route steps: an argument error fails at once) and
    estimated from the queue's history (a chain by its segment: seconds per run from the last three chains of that
    segment, else its route steps at the learned rate; Nov 23); any other command (a script, an old version's tool)
    needs `--timeout`, its duration and its estimate. `--timeout` stops the command (SIGTERM, then SIGKILL) and the
    job ends `timeout`. **Trainings** (`triforce train`, `triforce.lab.train`, a command naming one, or a script with
    `--training`) are a kind the queue knows (Dec 18): at most two run at once (`max-trainings`), a waiting one
    takes a freed place before any other job, no load line holds one, and they never hold every regular place (one
    always runs the other long jobs). Never start a training inside a job (refused): queue it with `--detach`.
    **`--after JOB[,JOB]`**: the job waits in line, taking no place, until those jobs have ended, however they
    ended; with `--after-ok` each must have completed, else it ends `skipped` (exit 3) without running. Queue a
    pipeline up front with `--detach`, which prints the job's id: `set -e; T=$(triforce job run --detach ... --
    TRAINING); triforce job run --detach --after-ok $T ... -- READ`; no watcher scripts. **`--express`** lets a job
    take express whatever its estimate, and one estimated over 10 minutes (or not at all) is stopped there at 10
    minutes (`timeout`).
  - `triforce job golden --agent A --task T --timeout 10m [--subtask S] [--version V] [-- racer options]`: a golden
    race (`zelda-headless.py --golden --power-on --clips on --act model --parallel 16`), at most `--timeout`, which is
    its estimate; running out of time is a result ("no golden path in 10 minutes", exit 0); its replays are archived
    (as version `--version`'s, default the checkout's VERSION).
  - `triforce job build --agent A --task T` (`maturin develop --release`, then the module's stamp) and `triforce job
    test python|rust|asm|all --agent A --task T [--build]` (`--build`: build, then test, as one entry): the tools
    queue, two at once on the machine, first come first served; one full suite (python or rust) at a time
    (`max-suites`), and above load 45 (`busy-load`) they wait for the load, never more than 15 minutes; nice 10 and
    `CARGO_BUILD_JOBS=4`. Every build and every suite goes through them (`--timeout 60m` replaces `timeout 3600`).
  - `triforce job setup BRANCH [--from main]`: the worktree `../triforce-<branch>` with `roms` and `trajectories`
    linked (never `models`: a worktree's runs and pointers are its own), its venv and its build. `triforce job list
    [--calibration]`: what runs, what waits and in which order (each waiting job with what it waits for), what ended
    in the last hour, under a line of the queues; `--calibration` compares estimates with actual times per kind.
    `triforce job queues`: the queues in force, each open or closed (and why), what runs in it and waits for it.
  - `triforce job history [--since 24h] [--agent A] [--metrics] [--json]`: **every job's row is kept for good**
    (the owner, Nov 23): when it queued, started and ended, its place, estimate, exit and command. `--metrics`:
    the jobs that ran in a queue with a `max-job-length` (express) longer than it, those in another that took that
    long or less, and the kinds of job always out of the queue within 2 minutes of joining it. Numbers to look at;
    nothing acts on them.
  - **Every training's steps a second is on record, and SLOW is reported at once** (the owner, Nov 25: "I want the
    resulting steps per second to be visible to the agent that started the training and waits on it [...] you
    should immediately know if something is outside of bounds from the output of training"; round40.md "Steps a
    second on record"). A training (`triforce train`, `triforce.lab.train`) reports its steps, the last
    iteration's, the run's mean and the rollout's steps a second and its shape (network and width, games, look-ahead)
    to its job; the wrapper keeps a sample every 2 minutes (time, steps, rates, load average, the jobs running
    beside it) in the queue's db. Its **normal**: the median steps a second a game of the ended trainings of the same
    shape at the same load (bands of 15, 3 runs or more with 10 minutes each, the line between two bands' medians;
    Dec 18: every SLOW before it was the load), else none ("no normal" at that load: not judged). **SLOW**: more
    than a quarter below its normal for more than ten minutes; `triforce job wait` (a report every 5 minutes) and
    `triforce job list` print a `SLOW:` line (how far below, since when, what runs beside it), the GUI's card shows
    it in the warning colour, the job's log gets a notice (the job goes on). The **last line** of every training
    (the wrapper's, and again `triforce job wait`'s)
    is its verdict: mean steps a second (a game), normal, IN BOUNDS or OUT OF BOUNDS (how far below, for how long,
    what ran beside it), for a completed, failed or interrupted run alike. `triforce job speed [JOB...] [--last N]
    [--since 24h]` answers from the db alone for any training past or running (`--series JOB`: its samples;
    `--backfill`: trainings of older code, from their run folders). **The lead's standing instruction: an agent that
    waits on a training and sees SLOW or OUT OF BOUNDS reports it to the lead at once, with the line; the lead
    starts an investigation agent.** Don't kill or restart the training for it.
  - **`--detach` on `run`, `golden`, `build`, `test`, and `triforce job wait UNIT...`** (Nov 23): a job can wait in
    line for hours, and a wrapper started from a shell call or an agent's background job dies when that call's own
    time limit or the agent ends (it happened to the lead twice and to two agents in one afternoon: a chain cut
    three minutes after it finally started). With `--detach` the same command starts as a systemd user unit
    outside the caller's process tree and returns once the job has joined the line, printing its id on stdout (exit
    124 and no id when it hasn't within 2 minutes; the unit goes on); its output goes to
    `~/.local/state/triforce/detached/<unit>.log`. `triforce job wait UNIT... [--timeout 30m]` follows it and exits
    with the job's own exit code; stopping `wait` stops nothing and it can be run again. **Use `--detach` for every
    job that may wait or run longer than your shell call lives**; stop one with `systemctl --user stop UNIT`.
  **The queues are one file, the owner's** (Nov 24: "configurable from a yaml file [...] we just edit/save the file
  and the queue can work a bit differently"): `~/.local/state/triforce/queues.yaml`, beside `queue.db`; agents do
  NOT edit it. Each queue a `name`, `max-parallel` (its places, `<name>-1`...) and optionally `max-job-length` (only
  jobs estimated at or under it, or `--express`) and `load-average-max` (a place, but to a training, only while the
  machine's 1-minute load average is at or under it; read once a minute, one reading for every wrapper; above it
  nothing new but a training starts there, running work goes on); one entry without a name holds the machine's
  rules, each optional (Dec 18): `max-trainings` (2), `busy-load` (45: above it only trainings start in tools or a
  queue with a limit, under it one job a minute there) and `max-suites` (1). In force (the default, without a file):
  **express** 1 place, jobs of 10 minutes or less; **regular** 2; **spare** 1, while the load average is at or under
  15 (a training at any load); **tools** 2, builds and test suites and nothing else. A job takes the first free
  place of the queues it may take, in the file's order (10 minutes or less: express, regular, spare; longer:
  regular, spare; a training: spare, regular); the waiting trainings first, then the others, the shortest estimate
  first, a long one moving up as it waits (estimate minus half the time waited). Every waiting job reads the file at
  each check, so an edit counts within a second; a file that can't be read or breaks a limit (1 to 4 places a queue,
  8 in all; a job length of 1m to 24h; a load line of 1 to 60; known keys, distinct names, a `tools` queue, one
  queue without either limit) is ignored, the configuration last in force stays, and the waiting jobs, `job list`,
  `job queues` and the GUI say so. A waiting job is only its wrapper: no model, no GPU memory, a check a second. It
  prints `triforce job: #12 A-T-S (run) waits for a place in regular (2 of 2 running); spare is closed: load 22.4
  above 15; estimated 40 minutes; 2 jobs are running (...)` (or `waits for a training slot (...)`, `waits for #8401
  (running) to end (--after)`) at once, every 5 minutes and when what holds it changes, and
  `... starts (regular-1, nice 15, ...)` when it starts. **Seeing that line, wait**: don't kill jobs to get ahead,
  don't split or stagger them by hand. **The owner can move a waiting job to the top of its line** (the GUI's right
  click, `triforce job top ID [--undo]`); agents do NOT use `job top` on their own work. **A job there is no reason
  to run any more is ended** (the owner, Nov 18):
  end your own with one SIGTERM to its wrapper, never another agent's or the owner's without asking. Priority, time
  limits and the cargo job count are the queue's: `nice`, `ionice`, `timeout` or `CARGO_BUILD_JOBS=` after `--` are
  refused. **Our tools refuse to run outside the queue** (they print the `triforce job run` form of the same command)
  unless a terminal is attached (the owner at a shell) or they are the child of a job (a batch's chains, a round's
  trainings); the switch is `jobs.ENFORCE`. **Every new script that plays, trains, collects or crunches calls
  `triforce.jobs.require_job()` first** and reports its movement with `jobs.progress(done, total, unit)` (a shell
  script: `triforce job progress DONE [TOTAL] --unit U`; any command: `run --progress-lines FILE --total N`).
  A command from an old version's tree runs under main's `triforce job run ... --timeout D -- <that tree's
  command>` like any other; the wrapper switches the old tree's own queue code off (`TRIFORCE_NO_WAIT=1`). Exempt:
  the owner's interactive tools (`play-zelda.py`, `zelda-map.py`, `training-gui.py`) and what finishes in a few
  seconds on one core (`tf replay info`, `triforce list`, `git`). When unsure: heavier than a build or a test goes
  through the queue. **The CPU, not the GPU, is what runs out** (the owner, Nov 17): the owner's player comes first
  (`play-zelda.py` simulates on 8 threads at the priority it was started with; jobs run at 15 and builds and suites
  at 10 below it). For the fastest start of the player: `.venv/bin/python play-zelda.py 3x3` in the foreground or
  with `&!` after `setopt nobgnice`; `uv run play-zelda.py` also works but rebuilds the module (40 s or more) the
  first time after `pyproject.toml` changed, which is every landing.
- **The run plan: every retrain's work, phase by phase, and you keep it current** (the owner, Dec 8: "I should be
  able to tab over to that page and see 'here's what we are doing before the ppo phase can begin'";
  `docs/run-plan.md`). Each version's plan (phases in order, work items, owners, dependencies, the queue jobs doing
  the work) is in `plan.db` beside `queue.db`; the training GUI's **Run plan** tab and the web view draw it, and
  `triforce plan export` writes it into the version's retrospective document. Write with **main's** CLI from
  anywhere, `~/git/triforce/.venv/bin/triforce plan ...` (a worktree's refuses to write), always with `--agent
  NAME` (your name, as for `triforce job`). Type an item as its number or key, never `#57` (the shell drops it).
  Read `triforce plan mine --agent NAME` when you start and `triforce plan show` for where the retrain stands.
  **Your duties:** `start ITEM` before you work on it; link every queue job of it (`triforce job run --item ITEM
  ...`, or `triforce plan link ITEM --job ID`); `note ITEM "..."` for what the lead should know (a finding, a
  changed plan, a number); `depend ITEM --on OTHER` when your work needs another item (another agent's fix too);
  `block ITEM --reason` the moment you wait on something outside the plan (the owner's ruling) and `unblock` when it
  clears; a job of yours that failed shows your item blocked until you answer it: `ack ITEM --job N --note "what
  you did"`, or link its relaunch with `--answers N`; an item whose linked jobs all complete (exit 0) checks
  itself off; `done ITEM --note "what came of it"` for work without a job, and for an item marked `--manual`
  (`add ... --manual` or `link ... --manual`: its result must be read first) once you have read it; `add PHASE
  "title" --after ITEM` for work you discover; `stop ITEM --reason` for work you put aside. Exit 2 is a refusal
  that says what to run instead; exit 3 means your own identical change was already made (someone else's is exit
  2, naming them). Never use `--anyway` without the reason in it; act on another agent's item only on the lead's
  word, with `--for OWNER`.
  The lead owns the phases (add, move, gate, remove), cancels items, exports and backs up at every phase finished
  and at landing, and runs `triforce plan migrate` after a merge that changes its schema. The lead pastes this into
  every agent brief:

  > **Run plan.** Your items in plan VERSION: 57 "title" (and any others the lead names). Use main's CLI, typing
  > items as numbers or keys (never `#57`): `~/git/triforce/.venv/bin/triforce plan start 57 --agent YOURNAME`. Link
  > each queue job: `triforce job run --item 57 ...` (or `triforce plan link 57 --job ID --agent YOURNAME`). As you
  > go: `note`, `depend` on what you need, `block --reason` when waiting on something outside the plan, `ack` (or
  > relaunch with `--answers N`) a failed job. An item checks itself off when its linked jobs complete; check off by
  > hand what has no job, and `--manual` items after you have read the result: `triforce plan done 57 --note "what
  > came of it" --agent YOURNAME`. New work you find: `triforce plan add PHASE "title" --after 57 --agent
  > YOURNAME`, and tell the lead.
- **Compare models fairly:** re-evaluate the old model under the *current* yaml (hp distribution, one_room) before
  comparing, and rank by success **and** `mean_health_change` (per-room numbers are in `eval.json` `by_room`). A model
  that wins 3% more but takes twice the damage loses in a chain. When a schema change refuses the old model:
  compare with its own `eval.json`, knowing the code under it differs (round 21). **Single rooms don't decide a
  promotion; the chain does** (round 25): r74-darknut4 and r74-darknut5 were both 97% in single rooms and 34.9 /
  46.4% on the Dungeon 5 segment. Measure the segments the family plays (1000 runs, clips on first), and report a
  number measured on seeds that were not used to choose it: the best of several noisy chains is biased up
  (`triforce select-checkpoint` does both). Two models on the same 1000 seeds differ by 2.2 points of noise
  (standard error of the paired difference; same seeds don't make different models' runs alike): about 5 points is
  a result, 2-3 points need 2000-5000 runs an arm; secondaries such as the hearts on entering a room are sharper.
  **What decides, in order (the owner, Nov 23):** the main metric is the segment's rate (the dungeon cleared, the
  game won). When two arms' rates are within noise of each other, the others decide, and each of them better is
  better (no fixed weighting yet): the hearts kept, how long Link holds his beams (the frame he first drops below
  full hearts), whether his shots hit and how many kills he makes from range, and the time taken (frames to ENTER
  each route step over the runs that entered it in both arms, so a death counts up to its last room; "we are
  competing with speedrunners so time matters, and not walking back around to enemies matters"). They never redeem
  a worse rate: "it doesn't matter if we run faster and die quicker". Report them beside the rate for every arm.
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
- **Every job is in the queue, shown with its progress** (the owner, Nov 13, Nov 18, Nov 23). The queue
  (`$XDG_STATE_HOME/triforce/queue.db`, else `~/.local/state/triforce/queue.db`; `triforce/jobqueue.py`) holds every
  job of every worktree: who (`Agent: A   Task: T   Sub-task: S`), the description, its state (`RUNNING regular 10m
  of ~40m`, `queued #2 ~5m waited 2m`, `OVERRUN` past twice its estimate), its progress (a bar with the rate and the
  time left when the total is known, else a counter with its rate and the elapsed time against the estimate; "no
  progress data" for a command that reports none), and its log folder, named for the job:
  `<yymmdd>_<NNN>_<agent>-<task>-<subtask>`. `training-gui.py`'s Jobs list and `triforce job list` read it;
  the jobs that ended in the last 60 minutes are listed under "finished" and then leave by themselves. **The GUI
  draws a job's progress with widgets, never as text** (the owner, Nov 23: "the gui+you launching is 99% of my
  workflow"): a progress bar a counter, a build's and a test's steps with their states; the ASCII bar is `triforce
  job list`'s alone. A tool's log folder still has its plan (`training.json`) with its runs, which the GUI draws
  under the job (a chain, the 250-run test's: its wins, deaths and stuck runs, the runs that took each triforce and
  the furthest step, from each `chain_progress`); `--events FILE` into a folder without a plan writes one there (a
  driver's folder keeps owning the stream). Output meant only for a person at a shell may go (the owner accepts a
  plainer terminal).
- **Chain segments** (20–40 runs each; several at once go in one batch: `triforce eval-batch NAME --chain 'd3:
  --from 3_7cs_0 --runs 40' --chain ...`, or every segment of a route with `--chains TAG [--route R]`). **`d3first`
  (the main route, no `--route` needed; `eval_batch.D3FIRST_SEGMENTS`, its states `d3first_*` named bare):**
  `game-start` (the whole game from the start state; outputs from before Dec 2026 call it `full`, read as `game-start`
  by `eval_batch.scope_name` / `chain_file`, the only reader of the old name):
  `triforce eval-chain --runs 20 --parallel 10`; Dungeon 3 `--from 3_7cs_0` (to `step:24`); after Dungeon 3 `--from
  0_74c_0` (`step:31`); Dungeon 4 `--from 4_71s_0` (`step:53`); after Dungeon 4 `--from 0_45c_0` (`step:61`); Dungeon
  1 `--from 1_73s_0` (`step:79`); after Dungeon 1 `--from 0_37c_v2_0` (`step:95`: 0x2c's heart, 0x3d's rupees, to
  Level 2); Dungeon 2 `--from 2_7ds_0` (`step:105`); after Dungeon 2 `--from 0_3cc_0` (`step:122`: 0x0f's rupees, to
  Level 5); Dungeon 5 `--from 5_76s_0` (`step:145`); after Dungeon 5 `--from 0_0bc_0` (`step:158`: the recorder to
  0x45, the raft, the dock warp at 0x55, the meat, the arrows); Dungeon 7 `--from 7_79s_0` (`step:178`); after
  Dungeon 7 `--from 0_42c_0` (`step:197`: the wrap at 0x60, 0x5f's and 0x2f's hearts, the dock warp at 0x3f, the
  magic sword); Dungeon 6 `--from 6_79s_0` (`step:213`); after Dungeon 6 `--from 0_22c_0` (`step:219`); Dungeon 8
  `--from 8_7es_0` (`step:229`); after Dungeon 8 `--from 0_6dc_0` (`step:244`); Dungeon 9 `--from 9_76s_0` (to the
  ending). (2.0.0.7's numbers: 0x2d's cave left the route, every step after 90 two lower than 2.0.0.6's.)
  **`d2first` (`--route d2first`):** `game-start` `triforce eval-chain --route d2first --runs 20
  --parallel 10`; Dungeon 2 `--from 2_7ds_0`; after Dungeon 2 `--from 0_3cc_0`;
  Dungeon 1 `--from 1_73s_0` (round 31: to its triforce's exit, `step:64`; the door trick leaves by 0:0x37 first);
  after Dungeon 1 `--from 0_37c_v2_0` (round 31: 0:0x37's second entry from its mouth); Dungeon 3 `--from
  3_7cs_0`; after Dungeon 3 `--from 0_74c_0`; Dungeon 4 `--from 4_71s_0` (round 22: the same names; `3_7cs`,
  `0_74c` and `4_71s` rebuilt);
  after Dungeon 4 (the leg) `--from 0_45c_0`; Dungeon 5 `--from 5_76s_0` (round 24); after Dungeon 5 (the leg to
  Dungeon 7) `--from 0_0bc_0`; Dungeon 7 `--from 7_79s_0` (round 26); after Dungeon 7 (the leg to the magic sword,
  `post-d7`) `--from 0_42c_0`; Dungeon 6 `--from 6_79s_0` (round 27); after Dungeon 6 (the leg to Dungeon 8,
  `post-d6`) `--from 0_22c_0`; Dungeon 8 `--from 8_7es_0` (round 28); after Dungeon 8 (the leg to Dungeon 9,
  `post-d8`) `--from 0_6dc_0`; Dungeon 9 to the end of the game `--from 9_76s_0` (round 29). The route ends with the
  game (Zelda's room, `exit: end`) since 1.9.0.0: round 28's segments end on the D8 triforce at `--stop-at step:293`
  (`d8`'s arrival 0:0x6d), round 27's full route is `--stop-at step:277` (or the yardstick's milestone
  `full→post-d6`), round 26's `--stop-at step:244` (`full→post-d7`), round 25's `--stop-at step:205`
  (`full→post-d5`) (round 31's numbers: Dungeon 1 is four steps shorter).
  The ten stretches (`d3-approach` after Dungeon 1, `d4-island` in Dungeon 4, `coast-heart`, `lake-3e`, `mountain`
  on the leg to Dungeon 5, `dock-44` on the leg to Dungeon 7, `woods` on the leg to the magic sword, `ring-07`,
  `arrow-20`, `arrow-20n` in Dungeon 9) follow the
  run-time switch: `--clips
  on|off` measures each way (`--clips-off-from ROOM|step:N` flips it mid-run). `--from`/`--stop-at` are checked
  before any run
  (`--stop-at` must be a route room after the start step on the way the run plays, or `step:N`, a later route step,
  reached only by the route's own exit: `step:24` is back on the overworld with Dungeon 2's triforce; with clips on
  0:0x59, a room of the coast plain way only, is refused; exit 2 otherwise). Step numbers
  move whenever the route changes: list them (with each step's `way` and `stretch`) with `.venv/bin/python -c
  "from triforce import _native; [print(s) for s in _native.route_steps('d2first')]"` rather than trusting a
  number in a doc. `--clips on|off` starts every run with the run-time clips switch on or off (off: the plain way
  through every stretch), `--clips-off-from ROOM|step:N` turns it off on the way; `CLIPS=off
  TAG=<tag>-noclips scripts/experiments/r56_chains.sh` measures the segments without clips and `triforce
  room-stats <tag> --noclips` reads both tags into `<tag>-both-room-stats.json` (per room `by_clips`). `--power-on`
  starts from console power on instead of the `start` state (Game mechanics). Each call writes a fresh
  `runs/eval-chain-<yymmdd-HHMMSS>.jsonl` (or `--output`, refused if it exists unless `--append` with the same
  provenance) plus `<output>.meta.json`; exit 1 if any run ends `error`. A run ends `stuck` (`wrong-exit-limit`)
  on its 20th wrong exit into a tagged room, or (`bounce-limit`) on its 5th return in a row into the room before
  the last (back and forth between two rooms). Per-room hp loss and deaths come from the chain jsonl (`RoomRecord`
  also has `hearts_dropped/taken/left/...`, `clips_allowed` and `clips_flips`).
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
- **After merging a main that has round 40's refusals, run `triforce job build` in the worktree before any tool.**
  The tools refuse a module without a build stamp (`triforce/_native.build.json`, written by every building verb of
  `triforce job`, `--detach` too) or one older than its sources. A chain that plays a bare policy in place of a team
  network with a hit head (a continued or experimental checkpoint without its head) needs `--headless KEY` for that
  network, or it is refused: two arms must differ only in the factor under test (round 40).
- Training at a narrow low-hp range alone can collapse a model (round 5, r11); keep the full-health share.

## Running a round

```bash
.venv/bin/python scripts/train_round.py --round r20-name --specialists goriya,wallmaster \
    --chain-runs 0 --parallel 16 --eval-parallel 3 --train-args "--load $PWD/models/goriya/r19-goriya-more"
```

Nothing is promoted unless `--promote` is given (then only after a successful evaluation; `<round>-summary.json`
`previous_promoted` keeps the replaced run ids and act modes). Exit 0 completed, 1 failed (any specialist not ok,
or a chain error), 2 unknown or untrainable `--specialists`. One SIGTERM stops training and evaluations and ends
open runs `interrupted`. `--train-args` expands only `{name}`; `--models-dir` defaults
to `$TRIFORCE_MODELS_DIR` or `<repo>/models`. Event logs go to `logs/<yymmdd>_<NNN>_<agent>-<task>-<subtask>/` (the
GUI's input). The round is one job: `triforce job run --agent A --task T --subtask S --desc ... --
.venv/bin/python scripts/train_round.py ...` (Working rules, "The job queue"). `--parallel 16` is the
measured best for a run alone; two rounds at once take `--parallel 8` each (20 hardware threads;
`docs/performance.md` "How many envs"). For a family whose rooms the chains can score, train with `--checkpoint-every
N` (about 16 checkpoints a run) and choose the checkpoint by its segment: `triforce select-checkpoint FAMILY RUN
--segment d5 --runs 1000 --confirm 1000 [--confirm-top 3]` (one batch job: every checkpoint, the run's last and the
promoted run on seeds 0-999, the best again on 1000-1999; `selection.json` in the run dir; `--apply` makes the choice
the run's `ckpt.pt`, which then needs a new evaluation). Then compare, `triforce promote <specialist> <run-id>`, run
the chain segments, write the results into the round doc, commit.

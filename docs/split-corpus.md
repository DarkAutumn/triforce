# The corrected split-swing corpus (2.0.5.1)

The owner (Dec 15): a corpus of demonstrations in which every sword swing is the right one, built from a version's
own official whole games and its finished student, so the next student learns the split from its own play put right.

> "take a replay where we find the wrong swing happened, you'll load it up, play the right swing, spin forward 8-16
> (whatever) more threads to play that forward differently. Any that get hit, discard and restart. Keep going until
> you hit another enemy (in a fight room) or reach the exit. check the swing, etc. [...] No hits, fastest run, no
> mistakes on swing choice. [...] we can't spend 10 minutes per run. [...] just picking the first that finishes (and
> that being slower than the original) isn't acceptable. Remember we have a baseline speed, we need to match or beat
> that speed."
>
> "The thing you build that does all of these replays MUST produce an item in the GUI with a progress bar and
> completion time. [...] I need to be able to interject and stop things if it's going to take longer than expected."
>
> "This may be done multiple times, so this should be durable artifacts."

The decisions behind it are the backlog's ("For 2.0.5.1 ... the split swing taught by a corrected corpus"): a swing
is judged by trying both from the saved state, never by positions; the finished student plays between the corrected
swings; only rooms where two-sided chances occur, with no false negatives; the source is only the version's 5,000
official games, indexed and sampled by `triforce.visit_index` as the mined demonstrations are; the corrected visits
replace the mined ones in the rooms that needed a fix; once.

**In short.** One permanent command, `python -m triforce.split_corpus`, in two queued passes and a finish:

1. `scan`: every visit of the sample played again through today's env from its entry state with its recorded
   actions, every recorded swing judged exactly. Progress: replays inspected.
2. `rewalk`: every visit with a wrong swing played to its first wrong swing, the right swing played, then a
   segment-wise beam search with the student to the exit: no damage, every later swing judged and put right, at or
   under the visit's own frames, the fastest found in about a minute. Progress: visits rewalked.
3. `finish`: the base mined corpus with each fixed room's file rebuilt (its right visits and its fixed ones), a
   manifest beside it, installed as a demos snapshot.

Its measured cost and the projection for 5,000 games are in "Measurements" and "The cost on 5,000 games"; the
commands for 2.0.5.0 in "The commands".

## 1. What a wrong swing is, exactly

`zelda::swing_check` (`crates/zelda/src/swing_check.rs`), called as `Session::judge_swing` (`Env.judge_swing` in
Python). At a decision whose action is a swing (SWORD or BEAMS, plain or split):

- **Every swing is played, not guessed.** `Session::try_swing` plays it from the decision's exact checkpoint
  (`Session::checkpoint`/`resume`, as `Session::trial` does for the guard) through the real executor, the split's
  hit-then-turn rule included, and comes back bit for bit (the tests check the RAM is unchanged).
- **What a swing hits** (`SwingTry::of`): the monsters its own blade (slot `$0D`) hurt, killed or split in the step,
  plus its own beam's (slot `$0E`): seen in the step's frames and predicted by the look-ahead after it, exactly as the
  training's critic credits a beam (`LookAhead::All`). A beam already in flight when the swing is pressed belongs to
  an earlier swing and is not counted. A new field on `Change`, `swing: SwingHits`, carries the step's per-weapon hits
  (slot and frame) from the frame log the critic already keeps.
- **Which monsters count**: not a boss (a boss hit pays the boss price whatever the swing: the split design 2.5) and
  not a split child (a Vire's Red Keese, a Zol's Gel: their own share whatever hit them). Manhandla, Gleeok, Aquamentus
  and the rest are bosses, so a boss room never needs a split.
- **Sides** are the critic's (`docs/split-swing-design.md` 2.4): a blade hit before the turn for the side the split
  started on, on or after it for the side it ended on, the beam's for the side it left toward. A split is
  **two-sided** when both sides have a counted hit, on two different monsters.

**The rule** (`swing_check::judge`, its version `swing_check::VERSION`, 2):

| Taken | Right when | Else the right swing |
|---|---|---|
| a split | it is two-sided, or no plain swing of its kind hits as many monsters as it did | the best two-sided split, else the plain swing of its kind that hits the most |
| a plain swing | no two-sided split of its kind hits more monsters than it does | that split |

- **Never a hit for a clean swing:** a swing that costs Link health is never the right one in place of a taken swing
  that cost none (the split's own risk, `docs/split-swing-design.md` 5.4: 155 pairs where only the split was hit). A
  plain swing whose only better splits are hit is right (`split-would-be-hit`, counted per room).
- "Its kind" is the owner's "a split of the same kind". Beside a SWORD swing the BEAMS splits count too (the owner's
  "with beams ready, also check whether a beams split would hit two"): where the mask offers BEAMS the beam is ready.
  A BEAMS swing is held against BEAMS splits only (a SWORD split would throw its beam away).
- Ties: the taken kind, then the taken direction (the beam's way, what the network chose), then its opposite, then
  N, S, W, E.
- The candidates are exactly the mask's: the env's own mask (`Session::mask`, the task's rules applied as disabled
  kinds), so the right swing is always one the network could have chosen, and its row is legal. "No false negatives"
  is within the mask: a split the mask refuses (a door strip, the ladder's ends: design 5.4's refused-but-would-work
  pairs) can't be the right swing, since its row would be illegal.
- **The only shortcut is exact:** a plain swing with fewer than two counted monsters in the room (`countable`: every
  monster object, spawning ones included, not dying, counted: it can only over-count) can't be beaten by a two-sided
  split, so it is right without a try. A split is always played.
- The swings are played lazily: the taken one; then the splits (at most 8); the plain swings only for a split that
  isn't two-sided where no split is. A swing the executor refuses is left out and counted (`refused`); a recorded
  swing that can't be played at all is counted `unjudged` per room (the one path that could hide a wrong swing:
  reported, not silent).
- A known edge, accepted: when a beam in flight at the press ends during the swing and a new one is made on frame
  12, the new beam's hits seen inside the step are not counted (its look-ahead's are). Rare, and the critic credits it
  the same way.

The existing `tf split-audit` (`counterfactual`, `taken`) checks something else: that the mask offers the split where
it works and that the executor's turn lands where the rule says. It stays the mask's audit; this is the choice's.

**How the student's own swings are overridden** (pass 2): whenever the student picks a swing, `judge_swing` judges it
from the branch's state; a wrong one is replaced by the right one before it is played, and the row records the right
one. So every swing in a corrected visit, the first one and every later one, is judged the same way.

**BEAMS and BeamSplit.** A reward fix changes what the student does, not what is right; **a mask fix changes what is
right** (the candidates and the stored rows' masks are the mask's). So the scan runs on the code that has BeamSplit's
verdict, and a scan's work folder records the rule's version and the code's commit: a resume or a finish across
versions is refused.

## 2. Pass 1: the scan

`python -m triforce.split_corpus scan SAMPLE --name NAME --jobs 8`

- **The source**: the `visit_index sample` of the version's official sets (2.0.5.0: its two 2,500-game sets from
  power on, seeds 0-4,999, `visit_index build`/`merge` per set, then `sample` over both at N=150), the same sample the
  mined demonstrations are converted from (`visit_index demos`). Only that version's visits: the corrected visits
  replace that sample's mined ones.
- **Every sampled visit is played**, grouped by game (one task, one ledger line a replay): today's env and family task
  reset from the index's entry state exactly (`visit_index.play_recorded`, the converter's play, refactored out of
  `convert_visit`), the recorded actions fed in, the decision frames and the ending checked as the converter checks
  them; every recorded swing judged. The converter's RAM comparison against the replay is skipped (it would play every
  whole replay once: ~30 CPU-seconds a game); a visit whose play leaves its decision frames or ending is dropped as the
  converter drops it.
- **Why the play is the replay's**: BeamSplit's decision replay (single-room teacher episodes) drifted until the
  episode's start edits (hearts, bombs, room values made before the first decision) were applied. A whole game's
  visit has none: its entry state is the game's own machine with the record's bombs and keys, loaded exactly
  (`exact_starts`, no `ram_randomization`), and the converter found today's env byte for byte the replay's at every
  decision of 39,296 of 39,705 sampled visits of 2.0.4.0's games (the drops: the take-any cave 0x2f and two others,
  no sword room). The finish's parity check catches a drift the frame checks miss.
- **No false negatives**: no room and no visit is left out on a cheap guess. A visit with no swing judges nothing and
  costs only its play; the one shortcut is the exact one above. Rooms needing a fix are found, not chosen: a room
  needs one when any of its sampled visits has a wrong swing.
- **Per visit** the ledger keeps: status (`ok` or the converter's drop reason), rows, its frames to the exit in today's
  env (the **baseline**), swings, swing tries, two-sided chances, and every wrong swing (decision, frame, taken, why,
  the right swing, monsters hit by each). Its rows (today's observations and masks, the recorded actions) are saved
  beside it (`scan/rows/`), so finish can rebuild a fixed room's file without converting again.

## 3. Pass 2: the rewalk

`python -m triforce.split_corpus rewalk --name NAME --student TEAM --jobs 8`

For each visit with a wrong swing (`rewalk_visit`):

1. The recorded actions are played to the first wrong swing (exactly as in the scan), the swing judged again, and the
   right one played. A right swing that ends the visit or is hit drops it (`right-swing`; rare now that a hit split
   is never right in place of a clean swing).
2. **The search** (`Search`), within a budget of `--budget-frames` frames emulated (branches, swing judgements and
   verifications: reproducible whatever the machine's load) and `--wall` seconds at most:
   - **The recorded tail first**: one branch plays the visit's own recorded actions after the corrected swing while
     the mask allows them (each swing judged and put right), then the student's argmax, to the exit. Where the
     correction changed little this is a finisher at the visit's own speed for one line's cost.
   - **Passes**: each pass is a beam from the corrected state, segment by segment.
   - **A segment** is a branch played by the student from a frontier node to its next swing (judged, put right,
     closing the segment: the owner's "until you hit another enemy (in a fight room)"), to the exit, or for at most
     `--segment-frames` (480) frames.
   - **Branching**: `--branches` (12) branches spread over the frontier, each drawing the student's actions by
     `--act` (default `student`: each slot's own act mode, as the version's official games drew, e.g. 2.0.4.0's
     `temperature:0.5+relax:16`) with its own random stream; siblings' first actions are all different while the
     mask has others. The first pass's first branch at every segment is the student's argmax, so its own line is
     always a candidate.
   - **Discards**: a branch whose health falls is dropped (`hit`), one whose episode ends anywhere but the exit
     (`failed`), and one past the bound (`pruned`).
   - **Verified as found**: a branch at the exit is played again from the entry state in a fresh episode with every
     frame recorded (`Env.record_frames`). The replay must observe each row's state exactly as the search did, allow
     each action and end on the same frame (which makes `Env.save`/`load`'s exactness a tested invariant on every
     fixed visit); then the visit index's own criteria judge it: the record's (`visit_index.record_failures`: the
     right exit, nothing cheated, no clip on a plain way, no health lost) and every frame's (`VisitJudge`: no damage,
     the hidden hits the health check misses included, no drop or key left, the room cleared where the step says).
     Only a verified finisher counts, and its rows are the replay's; the rest are `unqualified` (by reason).
   - **The bound**: the visit's baseline, and once a verified finisher exists one frame under the fastest: branch and
     bound, so a slow line is cut the moment it can no longer win.
   - **Keeping**: the best `--keep` (4) survivors of a segment by the reward so far plus the student's value of the
     state (its estimate of the rest of the visit's return, per-frame price included), then fewest frames; two
     branches at the same machine (frames and RAM) are one.
   - **Restarts**: a segment all of whose branches were hit or failed is played again from the same nodes with new
     draws, at most `--restarts` (4) times a visit.
   - **Fastest**: passes go on past the first finisher, each bounded by the best so far, until, once a finisher
     exists, `--patience` (2) passes in a row find nothing faster. With no finisher the budget is used, unless 3
     passes in a row see no branch survive a segment (every line hit, failed or cut at once: hopeless).
     Each judgement is remembered by machine and action, and each node's forward is kept for the branches that start
     there, so a later pass pays nothing for the states it meets again. The fewest-frames verified finisher wins.
3. **The result**: `fixed` with its frames (at or under the baseline by construction), or dropped: `over-budget`
   (the budget ran out with no verified finisher at or under the baseline), `no-safe-branch` (hopeless),
   `unqualified` (finishers, none meeting the criteria, budget left). **A visit that can't meet its baseline with no
   damage inside its budget is not used**: its room keeps its other visits, and the room's count of drops is
   reported. Never a slower or hit visit.
4. **Retries**: `rewalk --retry over-budget no-safe-branch unqualified [--budget-frames N]` rewalks the visits that
   ended so with the new knobs; their new lines supersede the old (each line records its knobs). The intended use is
   two sweeps: a short budget for all, then a long one for the drops, where the time is needed. An `exception` line
   (an unexpected exception, its traceback kept) is always rewalked again. A slot whose checkpoint moved since the
   name was rewalked (a team spec like `current+...`) is refused.

**The baseline** is the visit's own frames in today's env, played with its recorded actions from the same entry state
(the scan measures it). That's the fair one: the same arrival, the same RNG, the same room. A stricter one exists:
the step's speed cut the sample drew it under (its tier: the room's 10th or 20th percentile of all its visits'
frames), which would keep the corrected visits inside the tier the sampling asked for. Reported, not used: the
visit's own frames are what the owner named, and a corrected visit faster than its own original is already as fast
as the sample allowed it to be.

## 4. The job shape

- **Two queued jobs**, one a pass, each reporting `jobs.progress`: `scan` `(replays inspected, of all)`, label
  `scan`; `rewalk` `(visits rewalked, of all)`, label `rewalk`. The GUI shows each as a bar with its rate and time
  left. Each pass is one job over everything, so the owner sees one bar a pass (parts would make many): on the
  regular queue, detached, `--jobs 8` processes (the rule while two trainings run).
- **Express** fits the dry runs: `--limit N` (replays for scan, visits for rewalk) and `--rooms ROOM ...`.
- **Stopping**: one SIGTERM to the job (`triforce job` forwards it), or `systemctl --user stop UNIT`: the parent
  stops its workers and exits 143. Each finished replay (scan) or visit (rewalk) is in the ledger, appended and
  synced as it finishes (a line torn by the stop is cut off on the next open); the rows files are written atomically
  before their line. **A stop loses at most the replays or visits in flight**, and the same command goes on from the
  ledger, days later if need be.
- **Durable**: the work folder is `<store>/jobs/<job>-<label>/split-corpus/<NAME>/` of the job that first scanned
  the name (the job's filed outputs, not `/tmp`), found again by name by every later job (`--work DIR` puts it
  elsewhere): `plan.json` (the sample and its SHA-1, the rule's version, the code's commit at each scan, the
  rewalk's student, each run's knobs and each slot's checkpoint, SHA-1 and act mode), `scan.jsonl` and `scan/rows/`,
  `rewalk.jsonl` and `rewalk/rows/`, and finish's `corpus/`. Another sample, another student or another rule version
  on the same name is refused: a new run is a new name.
- **The estimate before pass 2**: `rewalk` prints it before anything loads: the worst case (every visit its whole
  wall cap) and the mean from what's rewalked so far (a dry run's). `rewalk ... --estimate` prints it alone, outside
  the queue.
- **Failures**: every network the visits need is loaded and its split check passed before the first visit
  (`student_policy`: the team's view and slots as a chain's, `runner.Policies`), so a refused network stops the job at
  its start. An unexpected exception in one visit is that visit's `exception` line (with its traceback; the game's
  other visits keep theirs), done again on the next run, and blocks `finish` until it is gone (a converter drop,
  `error` among them, is a drop like any other). A killed worker (the OOM killer) fails the pass at once
  (`ProcessPoolExecutor`'s `BrokenProcessPool`) instead of freezing its bar; a second SIGTERM during the stop is
  ignored.

## 5. The output

`python -m triforce.split_corpus finish --name NAME --base DEMOS [--install] [--min-fixed 0.5] [--force]`

- **The files**: a copy of the base demonstrations (`--base`: the mined demos snapshot made from the same sample, or
  its folder; a snapshot's read-only modes are lifted on the copy) with, for every route step where a wrong swing
  was found, its `mined-<door>.npz` rebuilt: the step's right visits' rows (the scan's) and its fixed visits' rows (the
  rewalk's), in (set, seed, frame) order, with the task's obs switches (`demos.write_demos`), the mined format the
  converter writes. Steps without a wrong swing keep their file byte for byte. A fixed visit's rows: the recorded
  decisions before its first wrong swing, the right swing, then the search's decisions (every swing in them right).
  The copied `mined-demos.json` stays the base's tally; `split-corpus.json` says what was replaced.
- **Parity with the base**: the scan skips the converter's RAM check, so finish checks it the other way: for every
  step scanned whole, the fixed ones included, the scan's rows of all its visits (the wrong ones' recorded rows too)
  must equal the base's file, array for array. A difference (a base converted at another commit, a visit the
  converter dropped as diverged and the scan kept) refuses the finish. (The reviewer's alternative, scanning only the
  visits the converter converted, needs the converter's per-visit parts, which a demos snapshot doesn't keep.)
- **Gates**: refused while visits wait to be rewalked (`--allow-pending` leaves them out), and, without `--force`,
  when the scan doesn't hold the whole sample (a dry run's), when scanned visits raised, on a parity difference, or
  when fewer than `--min-fixed` (0.5) of the visits with a wrong swing were fixed (the fixed visits are the corpus's
  split demonstrations: a low share means `rewalk --retry` first). Forced, the problems are written into the
  manifest.
- **The manifest**, `split-corpus.json` beside the files: the sample and its SHA-1; every source game's replay and its
  SHA-1; the rule's version and the code's commit (each scan's and the rewalk's); the student's team spec and each
  slot's checkpoint, SHA-1 and act mode; every run's knobs; the parity check; and per route step: visits sampled,
  scanned, dropped by the scan (by reason), with a wrong swing, fixed, dropped by the rewalk (by reason), the fixed
  visits' frames against their baselines, swings by verdict, unjudged and refused swings, two-sided chances; `hits: 0`
  (every fixed visit passed the criteria frame by frame).
- **The snapshot**: `--install` makes it the demos snapshot `NAME` (`store.install_snapshot`: a copy, read-only,
  hashed; immutable). Making it current is the lead's (`triforce-lead data set-current demos NAME`). A later run is a
  new name, compared with this one by their manifests. A task picks the files up as it picks the mined ones: the
  file names are the mined ones.

## Measurements: the smoke (Dec 15, 2.0.4.0's games)

Both passes through the queue, express, `--jobs 8`, while two trainings held the machine (load 25-38). The source:
2.0.4.0's no-pickup N=150 sample (`~/git/triforce-gen55/target/nopickup/sets/route-po+fresh.sample-150.jsonl`,
39,705 visits over its 2,000 new-route games), its first 50 games. 2.0.4.0 never split (the switch was off), so every
wrong swing it holds is a plain one; 2.0.5.0's games will hold its splits too.

**Pass 1** (`scan ... --limit 50`, job #7751, work folder `~/triforce-shared/jobs/7751-SplitCorpus-smoke-split-scan/
split-corpus/smoke-204/`):

| | |
|---|---|
| replays, visits | 50, 1,044 (every one played: 0 dropped, 0 errors) |
| wall | 40 s; 276 CPU-s summed: **0.26 s a visit**, 5.5 s a game |
| visits holding a swing (the cheap prefilter's keep: a visit with no swing judges nothing) | 360 (34%) |
| swings a visit, in those | 6.7 |
| swings judged | 2,404: 675 by the exact shortcut (28%: fewer than two monsters), 1,704 right, **25 wrong** |
| swings played to judge them | 8,703 (3.6 a swing, 4.6 a swing past the shortcut) |
| a two-way check | ~10 ms a judgement in isolation (11 in 0.11 s, the profile below); at most 32 ms a played swing under load (the whole scan's time over its tries) |
| visits with a wrong swing | **22 (2.1% of visits, 6.1% of the visits holding a swing)**, in 18 route steps; every one a plain swing where a split hits two (21 a SWORD split, 4 a BEAMS split) |
| unjudged, refused | 0, 0 |
| rows kept | 12 MB (about 460 MB for a 40,000-visit sample) |

**Pass 2** (`rewalk --families <walkers' and overworld's>`, job #7755): only the visits whose family a gen5 teacher
plays could be rewalked (2.0.4.0's own networks are refused by the split check, as they must be: they never trained
with the split): 10 of the 22 (the 12 others, Darknuts, Goriyas, Wizzrobes and an equipment room, wait for 2.0.5.0's
student). The student `2.0.4.0+@walkers=gen5-walkers/r1+@overworld=gen5-overworld/r1`, each slot at its act mode
(`temperature:0.5+relax:16`).

| room | baseline | fixed at | saved | seconds | frames emulated | passes | branches | the recorded tail finished |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0x54 | 248 | 248 | 0 | 57 | 4,478 | 2 | 24 | yes |
| 9x51 | 387 | 376 | 11 | 63 | 27,056 | 3 | 168 | no |
| 6x58 | 530 | 519 | 11 | 64 | 13,932 | 3 | 120 | yes |
| 5x26 | 386 | 386 | 0 | 70 | 21,970 | 2 | 108 | yes |
| 1x43 | 294 | 292 | 2 | 70 | 40,108 | 3 | 252 | yes |
| 1x53 | 522 | 464 | 58 | 14 | 21,693 | 4 | 96 | yes |
| 9x56 | 794 | 579 | 215 | 72 | 22,336 | 3 | 108 | yes |
| 2x3e | 603 | 529 | 74 | 83 | 50,726 | 4 | 456 | no |
| 5x26 | 386 | 386 | 0 | 23 | 44,641 | 2 | 192 | yes |
| 3x4a | 530 | 522 | 8 | 106 | 74,458 | 14 | 504 | no |

- **10 of 10 fixed, none slower than its baseline, no hit** (each verified by the visit criteria frame by frame); 379
  frames saved in all, 0-215 a visit; three at exactly their baseline (the recorded tail after the corrected swing).
  **Again after the implementation review's fixes** (rule version 2, verify replaying the rows; job #7761, both
  passes in one express job, `smoke-204b`): the same 2,404 swings, 25 wrong in 22 visits, the same 10 fixed with the
  same 379 frames saved, each replay observing every row exactly as its search did; 62 s a visit, the scan 270
  CPU-s. `finish --base 261214-gen11 --force --allow-pending` on it (job #7762, 5 s) copied the installed, read-only
  snapshot and rebuilt the 18 steps' files (forced: a partial scan's files hold only the scanned visits; deleted).
- **One room whole, end to end** (job #7763, `room-5x26`: `scan --rooms 5x26`, every one of its 150 sampled visits,
  then `rewalk` and `finish --force` on 261214-gen11; 91 s in all): 179 swings, 9 wrong in 8 visits, **8 of 8 fixed**
  (57 s a visit; every one at exactly its baseline, 386 frames: the room's visits all take 386); **parity on real
  data: the scan's rows of all 150 visits equal the base's `mined-5_26e.npz` array for array**, and the rebuilt file
  has the base's keys and its 3,415 rows (the 8 fixed visits' rows the same count as the ones they replace).
- **A visit: 62 s on average** (14-106 s) at 8 processes on the loaded machine; the first visit of a process pays the
  network's and the env's loading.
- **A branch segment**: 158 frames and 0.31 s on average (2,028 branches, 321,398 frames, 622 s).
- **Where the time goes** (one 5x26 visit profiled alone, 16.7 s): the env's steps 6.8 s (1,487 steps, 4.6 ms
  each: the executor, the look-ahead, the observation), the student's forward 7.6 s (5.2 ms a decision on one CPU
  core: hitnet has no Rust copy), the swing judgements 0.1 s, and a routes.yaml read per verification 0.8 s (now
  read once a process).

**The beams judge against BeamSplit's** (`~/zelda/research/beam-split/branches.jsonl`: every BEAMS d SPLIT played at
1,733 decisions of the gen5 walkers' Gibdo reads, the critic's pay recorded; each decision reached as BeamSplit
reached it, RAM equal at all 1,733): of 6,894 BEAMS splits, the judge and the critic agree on 6,892 (205 two-sided,
6,687 not). The two others are one decision's neighbours (`00002563-win`, decisions 11 and 12, BEAMS S SPLIT) where the
critic paid both sides for one monster (slot 2: a first-side hit by a weapon other than the blade or the beam, then
the beam): the rule wants two monsters, so it calls them one-sided. A question for the critic, not this tool.

## The cost on 5,000 games

2.0.5.0's sample at N=150 is about 40,000 visits whatever the games (2.0.4.0's: 39,705 from 2,000), so the cost
follows the visits, not the games.

- **Pass 1**: 40,000 x 0.26 s = 2.9 CPU-hours: **about 25 minutes at 8 processes**. The progress bar counts the
  ~5,000 replays.
- **Pass 2**, visits to rewalk: at 2.0.4.0's rate (2.1%) about 840; at the lead's sizing (Stage1Run205's chances: about
  30% of the visits holding a swing, 34% of all) about 4,100. 2.0.5.0 splits, so its one-sided splits add to the
  plain swings 2.0.4.0 got wrong: plan for the high end.
  - at the smoke's 62 s a visit and 8 processes: **840: 1.8 h; 4,100: 8.8 h**;
  - the worst case, every visit its 120 s cap: 4,100: 17 h;
  - a retry sweep of the drops at `--budget-frames 450000 --wall 300`: 20% of 4,100 dropped would be 8.5 h more.
- **Finish**: minutes (copies and npz writes).
- **The target: inside a day**, two at the very worst. Nothing here costs weeks.

**The knobs that trade speed for quality** (pass 2): `--budget-frames` (150,000) and `--wall` (120 s) the budget a
visit; `--patience` (2) how long it keeps looking past a finisher; `--branches` (12) and `--keep` (4) the beam's
width; `--restarts` (4); `--segment-frames` (480); `--act` how branches draw (default the slot's own); `--jobs`
processes (8 while two trainings run; 16 on a quiet machine about halves the wall); and `--retry` sweeps for the drops
only. Pass 1 has no quality knob: it is exact.

## The commands (2.0.5.0's sets, the day it lands)

From a frozen worktree cut at the reviewed commit of this branch's merge (r45-int), so every job reads one code. Set
`A` and `B` to 2.0.5.0's two official 2,500-game sets from power on (the eval-chain records with their replays and
`.meta.json`, as the visit index reads a set) and `NAME` to the snapshot's name (`2612DD-split1`, a demos name).

```bash
A=.../2.0.5.0-po-a.jsonl; B=.../2.0.5.0-po-b.jsonl; NAME=2612DD-split1; T=".venv/bin/triforce job run --agent AGENT"

# 0. The visit index and the sample, as the mined demonstrations are made (docs/lab.md "Mined demonstrations"):
#    build + merge each set, sample both at N=150; the base demos from the same sample (demos + demos-merge).
$T --task 2.0.5.1 --subtask index-a --express --timeout 15m --desc "visit index of 2.0.5.0 set A, part I of 32" -- \
   .venv/bin/python -m triforce.visit_index build $A --part I/32 --jobs 7          # ... each part, then merge
.venv/bin/python -m triforce.visit_index sample ${A%.jsonl}.visits.jsonl.gz ${B%.jsonl}.visits.jsonl.gz \
   --n 150 --out SAMPLE.jsonl
$T ... -- .venv/bin/python -m triforce.visit_index demos SAMPLE.jsonl --out BASE --part I/8 --jobs 8   # each part
$T ... -- .venv/bin/python -m triforce.visit_index demos-merge SAMPLE.jsonl --out BASE

# 1. Pass 1, the scan: one detached regular job, its bar "replays" (label scan).
$T --task 2.0.5.1 --subtask split-scan --detach --timeout 8h \
   --desc "split corpus pass 1: judge every recorded swing of 2.0.5.0's sampled visits" -- \
   .venv/bin/python -m triforce.split_corpus scan SAMPLE.jsonl --name $NAME --jobs 8

# 2. The estimate, then pass 2, the rewalk: one detached regular job, its bar "visits" (label rewalk).
.venv/bin/python -m triforce.split_corpus rewalk --name $NAME --student 2.0.5.0 --jobs 8 --estimate
$T --task 2.0.5.1 --subtask split-rewalk --detach --timeout 48h \
   --desc "split corpus pass 2: rewalk 2.0.5.0's visits with a wrong swing with its student" -- \
   .venv/bin/python -m triforce.split_corpus rewalk --name $NAME --student 2.0.5.0 --jobs 8
#    the drops again with a bigger budget (a second sweep, same bar label):
$T --task 2.0.5.1 --subtask split-retry --detach --timeout 24h --desc "split corpus pass 2: the drops again" -- \
   .venv/bin/python -m triforce.split_corpus rewalk --name $NAME --student 2.0.5.0 --jobs 8 \
   --retry over-budget no-safe-branch unqualified --budget-frames 450000 --wall 300

# 3. The corpus and its snapshot.
$T --task 2.0.5.1 --subtask split-finish --express --timeout 30m --desc "split corpus: write and install $NAME" -- \
   .venv/bin/python -m triforce.split_corpus finish --name $NAME --base BASE --install
.venv/bin/python -m triforce.split_corpus status --name $NAME          # the room table, any time
```

Stopping either pass: `systemctl --user stop UNIT` (the unit `triforce job run --detach` printed), or one SIGTERM to
the job; the same command goes on from the ledger. A dry run first: `scan ... --limit 50` and `rewalk ... --limit
40` under another name.

## Reviews

### The plan's (fable, Dec 15)

Verdict: ship after fixes; the two-pass shape, the played-not-guessed judge, the own-frames baseline and the
ledger/resume shape right, nothing here costing weeks; the search would lose valid fast finishers and give up early,
and there was no way to retry drops. What was done with each finding:

- **Fixed** (P1) finishers bounded the search before they were checked against the criteria: now each is verified
  as it is found, and only verified ones bound (`Search.finish`; test
  `test_a_finisher_that_fails_the_criteria_never_bounds_the_search`).
- **Fixed** (P1) the judge ignored damage: a swing that costs health is never right in place of one that didn't
  (`split-would-be-hit`; Rust test `a_split_that_would_be_hit_is_not_right_in_place_of_a_clean_swing`).
- **Fixed** (P1) drops could never be retried: `rewalk --retry REASON ...` with per-line knobs, two sweeps planned;
  `finish` refuses below `--min-fixed` without `--force`.
- **Fixed** (P1) patience gave up on visits with no finisher, and an off-by-one: patience counts only once a
  finisher exists, `idle >= patience` stops.
- **Fixed** (P2) judgements re-paid on every pass: remembered by machine and action. Siblings' first actions are
  drawn without replacement. **Not done**: keeping the tree across passes (best-first from retained nodes); the memo,
  the recorded tail and the argmax line cover the cheap part, and the measured passes per visit decide whether it is
  needed (Measurements).
- **Fixed** (P2) ranking by reward alone: now reward so far plus the student's value of the state.
- **Fixed** (P2) only the first segment was the student's argmax: the argmax line runs through every segment of the
  first pass, and the recorded tail after the corrected swing is played as one branch first.
- **Fixed differently** (P2) the skipped RAM check could make a rebuilt file differ from the base: `finish` checks
  the scan's rows of every step without a wrong swing against the base, array for array, and refuses on a difference.
  Scanning only the converter's converted visits needs its per-visit parts, which a snapshot doesn't keep.
- **Fixed** (P2) the doc's claim about a mask fix was wrong: corrected (§1), the rule versioned
  (`swing_check::VERSION`), resume and finish refused across versions, the scan to run after BeamSplit's verdict
  (BeamSplit then found no mask or reward bug).
- **Fixed** (P2) a wall-clock budget made results load-dependent: the budget is frames emulated (`--budget-frames`),
  `--wall` a hard cap.
- **Fixed** (P2) one exception stopped the pass and every resume: per-item lines with the traceback (now
  `exception`), done again next run, blocking finish; `ProcessPoolExecutor` so a killed worker fails loudly.
- **Fixed** (P3) a one-sided split replaced by a plain swing that hits fewer: it stays right (`split-best`); unjudged
  and refused swings counted per room. **Accepted** (P3): a beam in flight ending mid-swing and a new one made on
  frame 12 (rare; the critic credits it the same way; §1).
- **Open questions**, answered or left: the official games' act mode is the slot's own (2.0.4.0's
  `temperature:0.5+relax:16`), now the branches' default (`--act student`); off-mask chances are out by design (§1);
  keeping the prefix and the right swing's row of a visit that is dropped is the owner's call (not done: whole visits
  only).

### The implementation's (fable, Dec 15)

Verdict: ship after fixes; the judge, the baseline and bound accounting and verify-before-bound hold, no path keeps
a slower or hit visit; two failures would have landed at the end of the day-long pipeline, and the exactness claims
for `Env.load` and verify's criteria were not fully true. What was done with each finding:

- **Fixed** (P1) `finish` on an installed snapshot: its read-only modes came with the copy, so writing failed and the
  next `finish` couldn't delete the half-written corpus. The copy is made writable, and an old corpus before it is
  deleted (test `test_finish_copies_a_read_only_snapshot_and_runs_again`, the base read-only, twice).
- **Fixed** (P1) the converter's `error` drop shared its word with an unexpected exception, so it was rescanned
  forever and blocked `finish`; and one raising visit cost its whole game's rows. Unexpected exceptions are now
  `exception`, caught per visit (the game's other visits keep theirs); `error` is a drop like any other, in the
  rewalk too (test `test_a_visit_that_raises_costs_only_itself`).
- **Fixed** (P2) `Env.load` left the aimless tracker (`aimless`, `aimless_at`, `episode_aimless`, `left_with`) at the
  previous branch's, so the first step after a load priced `penalty-aimless` wrong and the beam's ranking depended on
  branch order: the four are in `EnvSnapshot` now (test `test_load_undoes_real_steps_exactly`: a detour of real steps,
  a load, then the recorded step equals it played straight, observation, reward, rewards and frames).
- **Fixed** (P2) verify skipped the record's criteria (cheated bombs, keys or rupees, a clip on a plain way, the
  outcome): filled from the replay's final info and judged by `visit_index.record_failures` before the frames.
  **Better approach taken**: verify's replay now checks each row's observation against the search's and its action
  against the mask, and the fixed visit's rows are the replay's (test `test_a_finisher_is_verified_by_its_replay`:
  the fixture's own visit passes with the scan's rows; another frame count, or an observation the replay doesn't
  see, fails).
- **Fixed** (P2) parity skipped exactly the rebuilt steps: every step scanned whole is checked now, its wrong visits'
  recorded rows included, and a visit missing from its rows file is an error instead of an empty part.
- **Fixed** (P2) drop statuses: `no-safe-branch` was unreachable and `unqualified` hid `over-budget` from the retry
  sweep. `over-budget` whenever the budget ran out; a visit with no finisher stops after 3 passes in a row in which
  no branch survives a segment (`no-safe-branch`, `HOPELESS`), so a hopeless visit no longer burns its budget
  (tests updated: the all-hit and all-too-slow searches stop hopeless, budget left).
- **Fixed** (P3) the judge's fallback could name a health-costing plain swing right for a clean one-sided split:
  removed, that split is `split-best` (Rust test
  `a_clean_one_sided_split_is_not_traded_for_a_plain_swing_that_is_hit`). Also from §5 of the review: candidates are
  filtered by `mask.is_allowed`, so the judge never names a swing the observation's mask refuses. The rule's
  version is 2: work folders scanned under 1 are refused.
- **Fixed** (P3) a partial rescan's rows file could overwrite another line's: named by a hash of its visits' indices.
- **Fixed** (P3) duplicate forwards: a node's log-probs and value are computed once and kept for its branches.
- **Fixed** (P3, smaller) `rewalk` and `finish` recheck the sample's SHA-1; a slot whose checkpoint moved since the
  name was rewalked is refused; a missing base snapshot is a clean error; a second SIGTERM during the stop is
  ignored; a step that raises costs a segment's frames, so a run of them ends the search. **Documented**: the copied
  `mined-demos.json` stays the base's tally (§5).
- **Not done**: the review's test of `judge_swing` then a real step against the real step alone on the ledger and
  watch: verify's replay comparing every row's observation covers it on every fixed visit. The review's open
  question on monsters spawning during a swing (the `countable < 2` shortcut) is left as the review left it.

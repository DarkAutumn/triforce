# The demonstration rewrite (2.0.5.1)

The tool that was the split corpus (Dec 15, `triforce.split_corpus`) grew into this: a version's own demonstrations
put right in three ways, built from its official whole games with its finished student. One command, `python -m
triforce.demo_rewrite`; the split corpus's name is gone (one convention: this module, this document, its tests
`tests/test_demo_rewrite.py`, its work folders `demo-rewrite/<NAME>/`, its manifest `demo-rewrite.json`).

The owner (Dec 15), on the split swing:

> "take a replay where we find the wrong swing happened, you'll load it up, play the right swing, spin forward 8-16
> (whatever) more threads to play that forward differently. Any that get hit, discard and restart. Keep going until
> you hit another enemy (in a fight room) or reach the exit. check the swing, etc. [...] No hits, fastest run, no
> mistakes on swing choice. [...] we can't spend 10 minutes per run."
>
> "The thing you build that does all of these replays MUST produce an item in the GUI with a progress bar and
> completion time. [...] I need to be able to interject and stop things if it's going to take longer than expected."
>
> "This may be done multiple times, so this should be durable artifacts."

The owner (Dec 17), on bombs (his direction; the details are ours):

> "When we have spoiled bombs, have the gameplay rewrite that save by NOT using the sword on that step [...] if the
> swing would spoil the bomb, disable sword + that direction for the step, and make the agent repick (also make sure
> THAT pick also doesn't spoil it, and so on, this should loop until we pick something that doesn't spoil the
> bomb...so you might have all 4 attack directions disabled for a step if the agent tried them all, be sure to
> smartly disable the sweep attack too, we don't need to retest that if we know a direction will hit with regular
> attack)."
>
> "when we detect a bomb that doesn't hit anything [...] When the agents use a bomb, do a lookahead to see if it hits
> anything as we would for rewarding, and if it doesn't disable that bomb+direction action (not the bombs entirely)
> and make the agent rechoose an action for the replay (bomb + another direction fine...if it hits, or something
> else)."
>
> "We are basically ensuring that the demonstrations we give the agent 1) doesn't spoil bombs, 2) does the correct
> sword vs bidirectional sword, 3) doesn't completely miss bombs. We don't have to hit more than 1 thing with bombs,
> but missing is the problem."

And (Dec 17, after the implementation review): "Of course, our resulting replay MAY be slower than the original,
but we need to make it as fast as we could get to with those threads." A branch is no longer cut for being slower
than the original visit; only against the best finisher so far. The original's frames stay the reference, reported.

**What every kept visit holds** (each one checked again when `finish` replays it):

1. **No bomb spoiled by a swing** (§1.2).
2. **The right swing at every swing:** a split where a split of its kind hits two, a plain swing where it hits one
   (§1.1).
3. **No bomb that hits nothing:** each bomb Link lays hurts a monster, opens a route wall, or is swallowed by a
   Dodongo or stuns him (§1.3).
4. **No damage**, and every other visit criterion (`visit_index`, version 3: a refused treasure taken fails, §5).
5. **The median finish of those the search found** (until 2.1.0.0 the fastest); its frames against the original's recorded (at, under or over).

**Aids for demonstrations only.** The masks and corrections here build demonstrations; the full model never sees
them (no mask, no engine correction at play or in training). The rows a corrected visit writes are the env's own
observation and mask (the task's), with the action the aids let through.

**In short:**

1. `scan`: every visit of the sample played again through today's env from its entry state with its recorded
   actions; every recorded swing judged, every bomb followed to its end. A visit needs a rewrite when it holds a wrong
   swing, a missed bomb or a swing that spoiled a bomb. Progress: replays inspected.
2. `rewalk`: every visit needing a rewrite played to its first defect, then a segment-wise beam search with the
   student from there, every decision of every branch put through the aids (§2), no damage, the median finish kept (until 2.1.0.0 the fastest).
   Progress: visits rewalked.
3. `finish`: every fixed visit replayed and checked again; the base mined corpus with each such room's file rebuilt
   (its clean visits and its fixed ones), a manifest beside it, installed as a demos snapshot. Progress: visits
   rechecked.

## 1. The three defects, exactly

### 1.1 A wrong swing

`zelda::swing_check` (`crates/zelda/src/swing_check.rs`), called as `Session::judge_swing` (`Env.judge_swing` in
Python). At a decision whose action is a swing (SWORD or BEAMS, plain or split):

- **Every swing is played, not guessed.** `Session::try_swing` plays it from the decision's exact checkpoint
  (`Session::checkpoint`/`resume`, as `Session::trial` does for the guard) through the real executor, the split's
  hit-then-turn rule included, and comes back bit for bit (the tests check the RAM is unchanged).
- **What a swing hits** (`SwingTry::of`): the monsters its own blade (slot `$0D`) hurt, killed or split in the step,
  plus its own beam's (slot `$0E`): seen in the step's frames and predicted by the look-ahead after it, exactly as the
  training's critic credits a beam (`LookAhead::All`). A beam already in flight when the swing is pressed belongs to
  an earlier swing and is not counted.
- **Which monsters count**: not a boss (a boss hit pays the boss price whatever the swing: the split design 2.5) and
  not a split child (a Vire's Red Keese, a Zol's Gel). A boss room never needs a split.
- **Sides** are the critic's (`docs/split-swing-design.md` 2.4): a blade hit before the turn for the side the split
  started on, on or after it for the side it ended on, the beam's for the side it left toward. A split is
  **two-sided** when both sides have a counted hit, on two different monsters.

**The rule** (`swing_check::judge`, its version `swing_check::VERSION`, **3**):

| Taken | Right when | Else the right swing |
|---|---|---|
| a split | it is two-sided, or no plain swing of its kind hits as many monsters as it did | the best two-sided split, else the plain swing of its kind that hits the most |
| a plain swing | no two-sided split of its kind hits more monsters than it does | that split |

- **The candidates are the mask's less the swings that would spoil a live bomb** (version 3, new): `judge` takes the
  decision's excluded swings (`exclude`, §2.3); an excluded swing is never the right one. Without a live bomb nothing
  is excluded and the rule is version 2's. So "right" is "right among the swings that spoil nothing": where the only
  split that hits two would spoil the bomb, the plain swing is right. Never spoiling comes first (the owner's 1).
- **Never a hit for a clean swing:** a swing that costs Link health is never the right one in place of a taken swing
  that cost none (`split-would-be-hit`).
- "Its kind": beside a SWORD swing the BEAMS splits count too (the beam ready); a BEAMS swing is held against BEAMS
  splits only.
- Ties: the taken kind, then the taken direction, its opposite, then N, S, W, E.
- **The only shortcut is exact:** a plain swing with fewer than two counted monsters in the room can't be beaten by a
  two-sided split, so it is right without a try. A split is always played.
- The swings are played lazily; a swing the executor refuses is left out (`refused`); a recorded swing that can't be
  played is `unjudged` per room (reported, not silent).
- A known edge, accepted: a beam in flight at the press that ends during the swing and a new one made on frame 12:
  the new beam's in-step hits are not counted (its look-ahead's are), as the critic credits it.

### 1.2 A bomb spoiled by a swing

**The critic's definition, not a new one.** The look-ahead credits a bomb's laying step with the hits its blast will
land (`Change::predict`, `LookAhead::All`); the ledger (`zelda::ledger`) settles that prediction when the bomb ends.
A swing's hit on a bomb's pending target is held for the blast (`Prediction::held`); the hit makes the monster flash
(`ObjInvincibilityTimer`), and a flashing monster is tested by no weapon (asm:Collision_CheckMonsterVsWeaponsAndLink,
asm:Shove_Begin), so the blast passes it. The settlement is then **spoiled** (`Settlement::spoiled`: a predicted target
the bomb never landed on, not killed first by another weapon, not cut short by leaving the room or dying), and the
critic charges `penalty-bomb-spoiled` (`BOMB_SPOILED_PENALTY`; a quarter of the wall's pay, `WALL_BOMB_SPOILED_PENALTY`,
where the bomb opened its wall) on top of taking the credit back (`penalty-unlanded-credit`). A swing that splits a
pending Vire or Zol drops what was still to land on it: spoiled the same way. A swing that **kills** the target first
is not a spoil (`killed_first`: the credit taken back, no penalty); if that leaves the bomb hurting nothing it is a
missed bomb (§1.3).

**Which swing spoiled it** (new, exact): the ledger records on each bomb prediction every pending target a swing
touched (`Prediction::swung`: (target, weapon slots) of a hit by the blade, a shot or an arrow, the ledger's
`SWING_BITS`, that is no kill: held, paid by the swing's own prediction, or a split; every bomb pending on that
target, independent of the credit arithmetic, FableDemoDesign P1), and each step's `Change::credit.swung` names them
(prediction, target, weapons). A bomb is **spoiled by a swing** (`Settlement::spoiled_by_swing`) when it settles
spoiled and one of its unlanded targets not killed first was touched by a swing. **Its spoilers** are the decisions
that pressed those swings: the blade's own step, and for a shot or an arrow the step that fired it (a beam in flight
touches on a later step, often a MOVE; `BombAudit` keeps the firing step of the shot and the arrow in flight).

A critic's spoil with no swing in it (the target walked off, a second bomb's flash) is neither a spoil here nor a
miss when the bomb hurt another monster: a kept visit can still carry `penalty-bomb-spoiled` from one, as the owner's
words are about the sword.

### 1.3 A bomb that hits nothing (a missed bomb)

A bomb Link laid (`bombs::new_bomb_slots` on a BOMB step) is followed to its end (`zelda::bomb_check::BombAudit`,
from the steps' `Change`s; its record in the env's save and load) and **hits something** when, by the frames played:

- its blast **hurt** a monster (`Observed::blast_bombs`, the frame log's blast hits by that bomb's slot: HP lost or a
  death; a Darknut's parry is none; read on the step that leaves the room too);
- or it **opened a route wall**: a route wall (below) in reach when it was laid, shut then, that opened while it was
  the earliest bomb pending at it (the game tests a wall once, on the frame the blast ends, for the bomb within `$18`
  of the wall's hotspot on both axes, asm:Bomb_TryOpenWall, and starts the door 8 frames later; a second bomb at the
  same wall opens nothing, nor does one at a wall another bomb opened: FableDemoDesign P1). The bomb's end waits for
  its clouds (`$0C` frames after the blast) so the opening is seen. **On the step that leaves the room** the state
  after it is the next room's, so a wall shut as the step began that Link left through (the step ends in the room
  behind that wall, or in its cave for a rock wall) opened during it: nobody walks through a shut bomb wall, and the
  hole opens 8 frames after the blast while the clouds last 12, so Link can be through it in the same step (the
  smoke's first scan read 4x21's and 9x06's wall bombs as missed for want of this: fixture `wall-exit`);
- or it was the **Dodongo's**: the game tests only the bomb in slot `$10` against a walking Dodongo
  (asm:Dodongo_CheckBombHit): in its fuse he swallows it (his `ObjState` 0 → 1, the bomb gone on that frame,
  asm:Dodongo_TryEatBomb), and its blast **or clouds** (`$13`, `$14`) within 12 px stun him (`ObjState` → 2). So a
  Dodongo event (state → 1 or → 2, a restarted stun, `$437 + slot` up) in a step that began with a bomb in slot `$10`
  is that bomb's, and a BOMB step whose bomb is swallowed before the step ends (the bag down, no bomb in a slot) is
  recorded laid and ended there, his. Neither is a blast hit; the critic prices them (`critique_dodongo`).
  (FableDemoImpl P1: the first record gave the event to unspent bombs only, so a stun by the clouds and an eat whose
  `$437` rose a frame into the next step read as misses: 15 in 2x0e in the smoke.)

A bomb that did none of the three **missed**, including one still burning when Link left the room or died, and one
still pending when the episode ends another way (a triforce taken: `BombAudit::unfinished`, `Env.bombs['pending']`,
judged by what it did so far).

**A route wall** (`wall_fights::route_walls`): a wall the route leaves a room through, a dungeon bomb wall or an
overworld rock wall (`wall_fights::wall_of` over every step of the route, either way; `bombs: required` among them).
That covers the wall-fight rooms (`bomb_rules: wall_fight_rooms`, 1x53 and 9x56): a bomb that opens their wall is a
hit even when it catches no monster. A bomb opening a wall the route never uses is no hit.

**The Darknut rule** needs nothing of its own: a Darknut blocks a hit whose direction and its own are exactly
opposite (asm:Damage_HandleWeaponHit: `ObjDir` of the weapon `|` the Darknut's is up + down or left + right); a bomb's
`ObjDir` is Link's facing when he laid it. The blast still shoves it (asm:Bomb_CheckBombOrFireVsMonster) but takes no
HP, so the frame log sees no hit and the look-ahead credits none: a bomb whose only target is a Darknut facing it is a
miss, both in the look-ahead (§2.2) and in the record (here).

## 2. The aids at a decision

At every decision of every branch of the search (§4), the student's chosen action (drawn, or the recorded tail's)
is checked before it is played. Both checks are plays from the decision's exact checkpoint, undone after (the session
comes back bit for bit, as `try_swing` does; the env's bomb record too).

### 2.1 The loop

```
masked := {}           (joint action indices: what the student may not draw at this decision)
loop:
    a := the recorded tail's action if it is still on and not masked, else a draw from the student without masked
    if a is BOMB d and the bomb check fails:                             masked += {a};                 again
    if a is a swing (SWORD, BEAMS, ARROW), a bomb is live and the spoil check fails a:
                                                                         masked += sweep(a) (§2.3);     again
    if a is SWORD or BEAMS:  (j, r) := right_swing(a)
        right_swing: excluded := {}; loop: judge a, its candidates less excluded;
                     right r named, a bomb live and r fails its own spoil check: excluded += {r}; again
        r named:  a := r
    play a
```

- **Two sets, on purpose** (FableDemoDesign P1): `masked` restricts the draw only, and holds the sweeps inferred from
  a failed swing untested; the judge's `excluded` holds only swings that failed their own spoil check, tested when the
  judge names them. So "the right swing" is a function of the state alone (the judge remembered by machine and
  action stays valid), and the scan, the rewalk and the verification all reach the same verdict
  (`Aids.right_swing`): a split the draw mask inferred to spoil, named right by the judge, is tested, and played if it
  passes (a tested pass beats an inferred mask). The audit of a replayed visit uses the realised bomb record and this
  judge, never the counterfactual on taken swings.

- **MOVE and WAIT are never checked**, so they are always left: the loop ends. Each round masks at least one more
  action of the 352 (each failed check masks the action checked), so it ends after at most as many rounds as the
  mask offers checked actions; in practice one or two. The judge's own loop ends the same way: each round excludes
  the right swing it named, and with nothing left to name it calls `a` right. `a` itself passed the spoil check before
  the judge was asked, and a right swing is played only once it passed its own, so what is played never spoils by the
  check.
- **Every attack direction masked** (all four spoil, the owner's case) leaves MOVE, WAIT and what else the mask
  offers; the student draws among them.
- **Nothing carries over:** `masked` is the decision's; the next decision starts empty and checks afresh until the
  bomb settles (a swing that spoiled at the fuse's start may be safe once the target has moved, or after the blast).
- **The draws are the student's act mode** (`--act student`: the slot's own, as the version's official games drew,
  e.g. 2.0.4.0's `temperature:0.5+relax:16`): its joint log-probs at the decision (one forward, kept), the masked
  joint indices set to −∞ (probability zero), then `_native.act_probabilities(act, ...)` renormalises over what is
  left. The greedy line (the student's argmax, the first branch of a pass) takes the argmax of what is left. If the
  student's mask leaves nothing at all (no MOVE or WAIT offered, every other action masked), the branch ends
  (`stuck`, counted). The aids' mask is hard; the siblings' exclusion (a branch's first action unlike its siblings')
  stays soft (FableDemoDesign P3).
- **The recorded tail** (the visit's own actions from its first defect, one branch a visit) plays its action while
  the checks pass; the first one masked ends the script, and the student draws from there. A miss rooted at a BOMB
  whose check passes (its target walked off, or a sword killed it first) is not masked there: the tail replays it,
  is discarded at the bomb's end, and the student's branches find the other lines (FableDemoDesign P3).
- The checks' frames count against the visit's budget (`--budget-frames`), and each check is remembered by machine
  and action like the judge (a later pass pays nothing for a state it meets again).

### 2.2 The bomb check (`Env.check_bomb`, `SpecialistEnv::check_bomb`, `Session::try_bomb`)

BOMB d played from the checkpoint with the look-ahead on (`LookAhead::All`), exactly the step training would play:
its bomb's prediction is what rewarding pays (`reward-bomb-hit` from the predicted hits; `rewards::price_predictions`),
including the marginal rule (a hit another pending weapon already promises in full is not credited again: a second
bomb on a monster the first will kill hits nothing). The check **passes** when the prediction credits a monster hit
(or stun), or the bomb lies in reach of a shut route wall (§1.3). No look-ahead credits a Dodongo's swallow or stun
(the critic prices them after the fact), so with a Dodongo in the room and nothing else credited the bomb is played
on to its end with no input after the BOMB (at most 160 frames) and judged as the record judges it (§1.3). A
prediction, not a certainty: a walking Dodongo turns toward Link at random moments (asm:Wanderer_MoveAndTurn, the
chase target), so Link's later moves can change his path; the record has the last word, and a bomb the check passed
that he then never takes discards its branch (§4). (The first form passed any bomb with a Dodongo in the room: the
smoke's 2x0e 1001/99 discarded 1,652 branches that way and ran out of budget.) It fails
otherwise, and BOMB d alone is masked (BOMB in another direction stays). A BOMB that lays no bomb (the executor
refuses, the bag empty, the Dodongo swallowed it within the step) passes: nothing to miss. One BOMB step and its
look-ahead to the blast's end (up to `$30 + $18` frames, the fuse and blast) a check; it runs only when BOMB is
drawn. Known gap, caught by the record (§4's discards): the look-ahead zeroes the other weapon slots, so a beam
already in flight that will flash or kill the bomb's target is not seen.

### 2.3 The spoil check (`Env.check_spoil`, `SpecialistEnv::check_spoil`, `Session::try_steps`)

Only while one of Link's bombs can still hurt (`bombs::bomb_unspent`: placed, fuse or blast; not its clouds) and only
for a drawn swing. The swing is played from the checkpoint, then no input (WAIT 8 steps) until every bomb live at the
decision has ended (its clouds and its settlement included: up to 84 frames from its laying, plus the swing's 13) or
160 frames have passed, room left or Link dead: the critic's own steps, a copy of the env's bomb record following
them. The check **fails** when, in that window:

- a bomb settles **spoiled by a swing** (§1.2) whose spoiler is this decision (a shot fired on an earlier step and
  landing in the window is that step's, not this swing's: FableDemoDesign P2); or
- a bomb ends **missed** (§1.3) that the same window **without the swing** (no input from the decision, the
  counterfactual, played only in this case) does not end missed: the swing killed the bomb's target first, or knocked
  it out of the blast, and the bomb hits nothing.

A miss the no-input window also shows is not the swing's (the target walked off already): the swing is left, and the
branch is discarded at the bomb's end if it really misses (§4). The flash a sword hit starts lasts `$10` timer ticks
(about 32 frames, asm `shove-knockback`), so only a hit in roughly the last 30 frames of the fuse spoils by flash; an
earlier one can still spoil by its shove (`$40` px), which the window plays too.

**The smart mask** (the owner's "smartly disable the sweep attack too"), from the executor's sides
(`docs/split-swing-design.md` 2.1-2.2: `K d SPLIT` presses facing `opposite(d)`, turns to d, its beam leaves toward d;
the blade's hitting frames are 4-11):

| Fails | Masked without a test |
|---|---|
| `SWORD d` | `SWORD d`, `SWORD d SPLIT` (ends on d), `SWORD opposite(d) SPLIT` (starts on d); `BEAMS d`, `BEAMS d SPLIT`, `BEAMS opposite(d) SPLIT` (the same blade, and a beam) |
| `BEAMS d` | `BEAMS d`, `BEAMS d SPLIT`, `BEAMS opposite(d) SPLIT` (the spoil may be the beam's alone, so `SWORD d` is still tried when drawn) |
| a split, an ARROW | itself only (which side spoiled is not known) |

The sweeps through d may differ from the plain swing at the edges (a split that starts on d turns away on frame 5
after a first-side hit, or on 11; one that ends on d faces it from its turn): the mask is the conservative side, a
few swings that might not have spoiled are not offered at that decision, never one that would be played and spoil.

A spoil check costs the swing's step and the rest of the bomb's life (≤ 84 frames) in WAIT steps; the counterfactual
window only when the swing's window shows a miss.

## 3. Pass 1: the scan

`python -m triforce.demo_rewrite scan SAMPLE --name NAME --jobs 8`

- **The source**: the `visit_index sample` of the version's official sets (2.0.5.0: its two 2,500-game sets from
  power on, seeds 0-4,999, `visit_index build`/`merge` per set, then `sample` over both at N=150), the same sample the
  mined demonstrations are converted from (`visit_index demos`). **The sample's criteria version must be 3** (§5):
  a sample of a version-2 index is refused.
- **Every sampled visit is played**, grouped by game: today's env and family task reset from the index's entry state
  exactly (`visit_index.play_recorded`), the recorded actions fed in, the decision frames, the ending **and the
  machine at every decision and at the end** checked as the converter checks them (its RAM check on, as `visit_index
  demos` has it): a visit that leaves the recording is dropped (`diverged`) as the base demos drop it, never a rewrite
  candidate. (The smoke's first scans skipped the RAM check; `finish`'s parity caught two steps, 187 and 196, holding
  visits the base had dropped as diverged: issue 1, below.)
- **A step rewalked whole** (`scan --rewalk-left STEP ...`, 2.0.5.1, DemoRun205, Dec 18): where today's play has
  changed since the games were played, every visit of a step can leave its recording, so the base drops them all
  (9x42, step 273, under r45-int's Ganon opening macro 8da54d77: the games' opening is not today's). On such a step a
  visit that leaves the recording (a decision at another frame, another machine, another ending: `LEFT_REASONS`) is
  kept with no rows and one defect, `left-recording` at decision 0: the rewalk plays it whole from its entry state
  with the student, through the aids, as any other visit from its first defect (the recorded tail first, then the
  passes). Its baseline is the recording's frames from its first decision to its end. The base never held it, so
  `finish`'s parity reads the step's other visits only, and the step's file is its clean visits' rows and its
  rewalked ones. A visit of such a step that stays on its recording is scanned as any other. The steps are the
  plan's (`rewalk_left`): a scan goes on only with the same ones.
- **At each recorded swing** it is judged (§1.1) by `Aids.right_swing`, the swings that fail their own spoil check
  while a bomb is live excluded: the scan's "right" is the rewalk's and the verification's.
- **Every bomb is followed** by the env's bomb record (§1.3) through the play; at the end the record holds each bomb
  Link laid in the visit: missed or not, spoiled by a swing or not, and the decisions that laid and spoiled it.
- **A visit needs a rewrite** when it holds a wrong swing, a missed bomb or a bomb spoiled by a swing; its **first
  defect** is the earliest decision among them: the wrong swing's, the missed bomb's laying BOMB, the spoiling
  swing's. No false negatives: every swing judged (the one exact shortcut), every bomb followed from the record of
  the very play whose rows are kept; nothing guessed from positions or room names.
- **Per visit** the ledger keeps its status, frames (the **original's**, the reference), swings, tries, chances, bombs
  laid, and every defect (`defects`: kind, decision, frame, what). Its rows are saved beside it (`scan/rows/`).

## 4. Pass 2: the rewalk

`python -m triforce.demo_rewrite rewalk --name NAME --student TEAM --jobs 8`

For each visit needing a rewrite (`rewalk_visit`):

1. The recorded actions are played to its first defect's decision k (the rows before k are the visit's own; none of
   them holds a defect). The **root** is the state at decision k, before its action.
2. **The search** (`Search`), within `--budget-frames` (150,000) frames emulated (branches, checks, judgements,
   verifications) and `--wall` (240) seconds from the visit's start (the student's load and the prefix count), the
   line recording which cap ended it (`over_wall`; the smoke's first rewalk at 120 s stopped on the wall at 63-94k
   frames under load: FableDemoImpl P2). The wall is tested before every decision of every branch (a branch it stops
   ends `out-of-time`), so a visit overruns it by at most one decision's aids, one finisher's verification (a replay
   of the visit) and the write of its rows; under load the wall buys fewer frames, so the budget, not the wall, is
   the reproducible cap:
   - **The recorded tail first**: one branch plays the visit's own actions from k through the aids (§2.1: a wrong
     swing is put right, a missed BOMB whose check fails and a spoiling swing the check catches are masked and the
     script ends there), then the student's argmax, to the exit.
   - **Passes**: beams from the root, segment by segment. A segment is a branch from a frontier node to its next swing
     (judged, put right, closing the segment), to the exit, or `--segment-frames` (480) frames. `--branches` (12)
     branches spread over the frontier, siblings' first actions all different; the first branch of the first pass at
     every segment is the student's argmax. **Every decision of every branch goes through the aids.**
   - **Discards**: a branch whose health falls (`hit`); whose episode ends anywhere but the exit (`failed`); **a bomb
     of its that ends missed (`bomb-missed`) or spoiled by a swing (`bomb-spoiled`)** (read from the env's bomb record
     after every step: the aids make both rare, the realised record decides); **on a step that refuses its treasure,
     the room's item-taken flag rising (`refused-taken`**, FableDemoDesign P2: else each such finisher would be paid in
     full and then rejected by the verification); whose mask leaves nothing (`stuck`); past the bound (`pruned`).
   - **The bound**: twice the frames of the fastest verified finisher (a line that lost its way). Never the original's
     frames (the owner, Dec 17): a bomb or spoil correction can change the whole fight, and the original's time may not
     be reachable. Before a finisher exists a branch runs to its segment's end; the env's own episode limit is the cap.
   - **Verified as found**: a branch at the exit is played again from the entry state in a fresh episode with every
     frame recorded (`replay_rows`); the replay must observe each row's state as the search did, allow each action,
     end on the same frame; every swing is judged as it is played (`Aids.right_swing`, a wrong one fails); then the
     defects of the bomb record (`audit_rows`: no missed bomb, no bomb spoiled by a swing) and the visit criteria
     (`record_failures` and `VisitJudge`, version 3). Only a verified finisher counts.
   - **Keeping**: the best `--keep` (4) survivors of a segment by reward so far plus the student's value, then fewest
     frames; two branches at the same machine are one. **Restarts**: a segment whose branches were all discarded
     (none pruned, none finished) is played again from the same nodes with new draws (the student's argmax line not
     again), at most `--restarts` (4) times a visit.
   - **The median**: passes go on until `--finishers` (8) lines are verified, and the one at the median of their frames
     is kept (2.1.0.0, the lead, Dec 26). Until then the fastest of all lines was (each pass bounded by the best so
     far, two passes in a row without a faster one the end): at 6x38 the best of some 500 branches a visit, on
     the exact machine whose luck the search could see. With no finisher until the budget is spent, `HOPELESS` (3) passes in a
     row in which no branch survives a segment, or `--unqualified-stop` (8) finishers that all failed the criteria (a
     drop left, say: the student's habit there, each paid with a replay; FableDemoImpl P2). A retry round raises it:
     2.0.5.0's first rewalk left 11 visits so, 8 of them for a bomb drop left (7x29, 7x1a, 1x23, 5x65), and a bigger
     frame budget alone changed nothing, the stop coming first (DemoRun205, Dec 18).
3. **The result**: `fixed` with its frames and the original's (`frames`, `baseline`, `over` = frames − baseline: at
   or under is ≤ 0), the corrections on its line (`corrections`: by kind, `bomb-masked`, `spoil-masked`,
   `sweep-masked`, `swing-put-right`, `judge-spoiler`); else dropped: `over-budget`, `no-safe-branch` (hopeless),
   `unqualified`. **A visit with no unhit, all-correct finish inside its budget is not used.**
4. **Retries** (`--retry REASON ...`) and `exception` lines as before; **`--trace`** writes every branch's end (pass,
   segment, how, frames, detail) and the chosen line's decisions (drawn, masked, played) to `rewalk/trace/<key>.json`
   (the proof's README reads it; off by default: a full run's traces are large).

## 5. Visit criteria version 3: a refused treasure taken

`visit_index.CRITERIA_VERSION = 3`, criterion `treasure`, reason `refused-taken`: on a step whose `treasure:` is
`refuse` (routes.yaml; on d3first 5x65 heading W, its four bombs, and 1x44 W→E, the wooden boomerang), the visit fails
when the room's item-taken flag (asm:Item_TryTake sets it when the item enters Link's inventory or bag;
`GameState.room['item_taken']`) is clear on the visit's first frame in the room and set on its last: the item was
taken in that room on that step. This is the critic's own reading (`critique_equipment_pickup`,
`penalty-refused-treasure`). Such visits are never sampled, so neither kept nor rewritten. A flag already set as Link
comes in (taken on an earlier pass) fails nothing.

**Version 2 indexes** are refused by every reader (`load_index`: another criteria version, "build the index again");
`--criteria-version 2` reads one as it is, but its sample records version 2 and the rewrite's `scan` refuses a sample
of any version but 3. 2.0.5.0's sets are indexed by this code (version 3) from the start; an older set is built again
(`visit_index build` + `merge`, about 30 CPU-s a game).

## 6. The job shape

- **Three queued jobs**, one a pass, each reporting `jobs.progress`: `scan` (replays inspected), `rewalk` (visits
  rewalked), `finish` (visits rechecked). Each pass is one job over everything, so the owner sees one bar a pass:
  detached, `--jobs 8` processes (the rule while two trainings run). Priority 1 fits the dry runs:
  `--limit N` and `--rooms ROOM ...`.
- **Stopping**: one SIGTERM to the job, or `systemctl --user stop UNIT`: the parent stops its workers and exits 143.
  Each finished replay or visit is in the ledger, appended and synced as it finishes; the rows files are written
  atomically before their line. A stop loses at most what was in flight; the same command goes on from the ledger.
- **Durable**: the work folder is `<store>/jobs/<job>-<label>/demo-rewrite/<NAME>/` of the job that first scanned the
  name, found again by name (`--work DIR` puts it elsewhere): `plan.json` (the sample and its SHA-1, its criteria
  version, the swing rule's version, the code's commit at each scan, the student, each run's knobs, each slot's
  checkpoint), `scan.jsonl` and `scan/rows/`, `rewalk.jsonl`, `rewalk/rows/`, `rewalk/trace/`, finish's `corpus/`.
  Another sample, student or rule version on the same name is refused.
- **The estimate before pass 2**: `rewalk ... --estimate` prints the worst case and the mean from what is rewalked.
- **Failures**: every network the visits need is loaded and checked before the first visit; an unexpected exception
  is its visit's `exception` line, done again next run, blocking `finish`; a killed worker fails the pass at once.

## 7. The output

`python -m triforce.demo_rewrite finish --name NAME --base DEMOS [--install] [--min-fixed 0.5] [--force] [--jobs 8]`

- **Every fixed visit replayed and checked again** (`recheck`, the pass's progress): its rows' actions played from
  the entry state in a fresh episode, the replay's rows equal to the stored rows array for array, every action
  allowed, the visit criteria, and the defects (`audit_rows`: no missed bomb, no spoiled bomb, every swing right).
  A visit that fails is left out and named in the manifest (`recheck-failed`); none should. The scanned visits kept
  as they were are the scan's own play of the very rows kept, already audited there (and parity-checked against the
  base, below).
- **The files**: a copy of the base demonstrations with, for every route step where a visit needed a rewrite, its
  `mined-<door>.npz` rebuilt: the step's clean visits' rows (the scan's) and its fixed visits' rows (the rewalk's),
  in (set, seed, frame) order. Steps without a defect keep their file byte for byte.
- **Parity with the base**: for every step scanned whole, the scan's rows of all its visits must equal the base's
  file, array for array; a difference refuses the finish.
- **Gates**: refused while visits wait to be rewalked (`--allow-pending`), and, without `--force`, when the scan
  doesn't hold the whole sample, when scanned visits raised, on a parity difference, or when fewer than `--min-fixed`
  of the visits needing a rewrite were fixed.
- **The manifest**, `demo-rewrite.json`: the sample and its SHA-1 and criteria version; every source game's replay
  and SHA-1; the rule's version and the code's commits; the student's team, checkpoints and act modes; every run's
  knobs; the parity check; the recheck; per route step: visits sampled, scanned, dropped by the scan, needing a
  rewrite **by defect** (wrong swing, missed bomb, spoiled bomb), fixed, dropped by reason, the corrections by kind,
  and **the fixed visits' frames against their originals: how many at or under, and the distribution above**
  (`over`: count, median, p90, max); `hits: 0`.
- **The snapshot**: `--install` makes it the demos snapshot `NAME` (immutable). Making it current is the lead's.
- **A new observation** (2.0.6.0, `docs/bomb-proximity.md` §9): `finish ... --rerender [--parity-only] [--as NAME2]`
  builds the corpus again under today's observation, every visit's choices kept, from a base the converter wrote on
  this code (refused unless its files hold `OBS_SPEC`'s widths): parity and the recheck compare `actions` and `mask`
  alone, a fixed visit's rows are its replay's (`rerender/rows`), a clean visit's are its rows of the base's file (cut
  by the scan's row counts), and the corpus goes to `corpus-NAME2` and the snapshot `NAME2`, its manifest naming the
  observation schema and the rewrite it came from. `--parity-only` checks the steps a base of a few doors holds and
  writes nothing: the first check before converting the whole sample. **A mask that only allows more** (Dec 20: the
  Burn Unit's BOMB columns 4, 43-46 at 5x66, on in today's masks, off when the scan ran on gen65's code) passes both
  checks when the actions are the same and no stored column is off today (`choices_differ`); its rows and columns are
  counted by step in the manifest's `mask_widened` (and parity's `widened`). A changed action, frame or a column
  turned off still fails.

## 8. The cost

The scan's cost per visit barely moves: bombs are followed from the steps the play makes anyway (a few comparisons a
step), and the judge's spoil checks run only for a right swing named while a bomb is live. The rewalk adds, per
decision of a branch:

- **BOMB drawn:** one bomb check, a BOMB step and its look-ahead (≈ 14 frames played, the look-ahead's ≤ 72 more).
- **A swing drawn while a bomb can hurt:** one spoil check, the swing (≈ 13 frames) and WAIT steps to the bombs'
  ends (≤ 84 frames); the no-input window too only when the swing's shows a miss.
- Nothing else: MOVE and WAIT, and every swing with no bomb live, cost what they cost before.

The visits that need it are bomb fights, so the checks are not a few percent there: in the smoke they were **27% of
the frames the rewalk emulated** (20-45% on bomb visits), each check remembered by machine so a later pass or the
verification pays nothing for it again. The time a visit is still the search's (branches and the student's forwards);
the projection is below.

## Measurements

### The smoke (Dec 17, 2.0.4.0's games, student gen5-teachers)

The source: 2.0.4.0's no-pickup official sets (`../triforce-gen55/target/nopickup/sets/`), the first 25 games of
`route-po` and of `route-po-fresh`, indexed under criteria version 3 by this code (`visit_index build` + `merge`,
jobs #8067 and #8079: 2 and 3 minutes), sampled at N=150 (every qualifying visit: 7,392 of 50 games), the base demos
converted from the sample (`demos` + `demos-merge`, #8084, 12 minutes). Work folder
`~/git/triforce-demo-rewrite/target/demo-rewrite-smoke/work/`. Every pass through the queue, express, `--jobs 8`,
while stage 2's chains and other agents' jobs held the machine (load 22-60). The student `gen5-teachers` (2.0.5.0's
stage-1 teachers, all trained with the split; every slot `temperature:0.5+relax:16`; all 85 steps' networks load and
pass the split check).

**Pass 1** (`scan`, `smoke-205b`, job #8099, 4 minutes; the bar "replays", 50 of 50):

| | |
|---|---|
| replays, visits | 50, 7,392 (none dropped, no error) |
| CPU | 1,693 s: **0.23 s a visit** (the first scan, #8087 under heavier load: 0.36) |
| swings judged | 14,856: 3,416 by the exact shortcut, 11,146 right, **294 wrong** (all plain where a split hits two) |
| bombs laid | 943 |
| visits to rewrite | **402 (5.4%)**: a wrong swing 257 (294 swings), a missed bomb 152 (219 bombs), a bomb spoiled by a swing 59 (64) |
| missed bombs by room | 4x31 47, 3x4d 21, 3x5b 19, 5x05 19, 3x59 16, 2x0e 15, 9x06 14, 3x4a 13, 4x32 7, ... |
| spoiled bombs by room | 4x31 18, 5x05 12, 3x59 11, 4x32 7, 4x12 4, ... (the Darknut and Goriya-Keese rooms, as SpoiledBombs found) |

The first scan (`smoke-205`, before eb997dce) read 4x21's 15 wall bombs as missed: Link walks through the hole in the
step its wall opens. Fixed (§1.3; fixture `wall-exit`); the rescan reads none.

**Pass 2** (`rewalk`, `smoke-205b`, job #8101, **52 minutes**; the bar "visits", 402 of 402; the code before the
implementation review's fixes, `--wall 120`):

| | |
|---|---|
| fixed | **382 of 402 (95.0%)**: a wrong swing alone 225 of 236, a missed bomb alone 86 of 95, a missed and a spoiled bomb 40 of 40, the mixed ones 31 of 31 |
| dropped | no-safe-branch 6, over-budget 5 (2x0e's Dodongo visits among them: FableDemoImpl P1, fixed since), exception 9 (the refused-treasure steps 5x65 W and 1x44: the item-taken read raised; fixed since) |
| a visit | **59.9 s** mean, 50.5 median, 128.6 max; 34,823 frames emulated a visit, 27% of them the aids' checks; 235 branches and 3.4 passes a visit |
| against the original | **367 at or under its frames, 15 over** (by 1, 2, 2, 2, 11, 13, 17, 17, 18, 26, 27, 35, 37, 40, 77 frames); 59,952 frames saved in all, the median visit 51 frames faster |
| finishers | 3.3 verified a fixed visit; the recorded tail finished in 301 visits |
| the aids on the chosen lines | **440 BOMBs masked** (hit nothing), **248 swings masked** (would spoil; their sweeps with them), **248 swings put right** |
| branch ends | 62,852 segments survived, 23,326 pruned (slower than the best finisher), 2,745 hit, 2,014 a missed bomb, 1,291 finished, 327 unqualified, 95 a spoiled bomb, 21 failed |

**`finish`** on that rewalk (job #8144): every one of the 382 fixed visits replayed from its stored rows and checked
again, **0 failed the recheck**; the parity of the scan's rows with the base demos: 266 steps checked, 2 differ
(named in the log since; below). The write of the corpus ran past the job's 30 minutes under load 60.

**The fixes since, measured again** (the implementation review's: the Dodongo record, every touch, the wall at 240 s,
the given-up rule, the refused-treasure read). Pass 1 again (`smoke-205c`, job #8147, 17 minutes at load 60): the
same 7,392 visits, **389 to rewrite** (402 before): the missed bombs 139 visits (152), all 13 fewer in 2x0e (14
visits to rewrite there before, 1 now); 963 bombs laid (943: the 20 the Dodongo swallowed within their own BOMB step
are recorded now); the swings unchanged (294 wrong). Pass 2 again on the 11 rooms the first rewalk dropped visits in
(job #8150, 7 minutes, 33 visits): **25 fixed**, 8 dropped. The refused-treasure steps, 5x65 both ways and 1x44,
**15 of 15 fixed**, none taking the treasure (the 9 exceptions before). The drops: 9x06's missed bombs (4,
no-safe-branch: every branch hit or missed a bomb), 7x0c (no-safe-branch), 9x20 and 8x4e (unqualified: their
finishers failed a visit criterion) and 2x0e 1001/99 (over budget: the bomb check passed every bomb on the Dodongo
in the room, the record discarded 1,652 branches; the check now plays such a bomb to its end, §2.2). The 25 against
the original: 20 at or under, 5 over (2, 14, 27, 35, 37 frames), 2,860 frames saved in all; 48.6 s a visit (229.6 the
most); the aids' checks 27.8% of the frames emulated.

**2x0e 1001/99 again with the Dodongo bomb check** (job #8165): **fixed, 632 frames against the original's 1,313**
(5 finishers, 632 to 639), in 3 passes and 27,663 frames (150,006 and 1,652 bomb-missed discards before), no branch
discarded for a missed bomb; the check masked 368 bombs he would not have taken. 468 s at load 60, past the 240 s
wall: the wall was tested only between branches (a branch to the exit and its aids' bomb plays ran on past it) and
from the search's start, not the visit's. Issue 3, fixed since: the wall is tested before every decision and counts
from the visit's start (§4). The window's frames were not in that run's aid count; they are now.

**Issue 1: the rescan with the converter's RAM check** (`smoke-205d`, job #8189, 15 minutes at load ~40, on the
branch with r45-int merged at fd0998ea). The first `finish` (#8144) found two steps whose scan rows differed from the
base demos, 187 (0x2f's take-any cave) and 196 (0x22): the scan, without the RAM check, kept visits the converter
dropped as diverged (`1003/187` at decision 0). With the check on, the scan drops **14 visits as `diverged`**, none of
them a rewrite candidate (still **389 to rewrite**): 196's two (the end, `$066E`), 147's one (0x55, the end) and 11 at
step 273, Ganon's 9x42 (decision 1; 0 of 11 convert now, all did before the merge: most likely r45-int's new Ganon
opening macro, 8da54d77/89e07731, which no longer plays 2.0.4.0's recorded opening; not traced). 187 now drops none:
r45-int's CaveEntry fix (c7811bf5) makes the cave decide on the chain's frame,
and the base rebuilt from the same code converts all 23 (it dropped 7 before). **Parity against that base
(`base-r45`, #8200): 265 steps checked, 0 differ.** The base and the scan drop the same 14 visits.

### The projection on 5,000 games

2.0.5.0's sample at N=150 is about 40,000 visits whatever the game count (2.0.4.0's: 39,705 from 2,000 games; the
smoke's 50 games did not fill N). At the smoke's rates:

- **Pass 1:** 40,000 × 0.23-0.36 s = 2.6-4 CPU-hours: **20-30 minutes at 8 processes.**
- **Pass 2:** 5.4% to rewrite is about 2,150 visits; at 60 s a visit and 8 processes **about 4.5 hours**. 2.0.5.0
  splits, so its one-sided splits add wrong swings: at twice the rate (4,300 visits) about 9 hours. The worst case,
  every visit its whole 240 s wall: 2,150 visits, 18 hours. A retry sweep of the 5% dropped: under an hour.
- **finish:** the recheck replays each fixed visit once (about 1-2 s): 2,000 visits at 8 processes, about 5 minutes.
- **Inside a day**, as the split corpus was; nothing here costs weeks, and the stop and resume hold at every point.

## The commands (2.0.5.0's sets, the day it lands)

From a frozen worktree cut at the reviewed commit of this branch's merge (r45-int), so every job reads one code. Set
`A` and `B` to 2.0.5.0's two official 2,500-game sets from power on (the eval-chain records with their replays and
`.meta.json`, as the visit index reads a set), `NAME` to the snapshot's name (`2612DD-rewrite1`, a demos name) and
`STUDENT` to 2.0.5.0's store team (`2.0.5.0` once promoted; its act modes are the slots' own).

```bash
A=.../2.0.5.0-po-a.jsonl; B=.../2.0.5.0-po-b.jsonl; NAME=2612DD-rewrite1; STUDENT=2.0.5.0
T=".venv/bin/triforce job run --agent AGENT --task 2.0.5.1"

# 0. The visit index (criteria version 3) and the sample, as the mined demonstrations are made (docs/lab.md "Mined
#    demonstrations"): build each set in parts and merge, sample both at N=150; the base demos from the same sample.
for I in $(seq 0 31); do $T --subtask index-a-$I --priority 1 --timeout 15m \
   --desc "visit index (v3) of 2.0.5.0 set A, part $I of 32" -- \
   .venv/bin/python -m triforce.visit_index build $A --part $I/32 --jobs 7; done     # the same for $B
$T --subtask index-merge --priority 1 --timeout 10m --desc "visit index of 2.0.5.0: merge both sets" -- \
   sh -c ".venv/bin/python -m triforce.visit_index merge $A && .venv/bin/python -m triforce.visit_index merge $B"
$T --subtask sample --priority 1 --timeout 10m --desc "visit sample N=150 of 2.0.5.0's 5,000 games" -- \
   .venv/bin/python -m triforce.visit_index sample $A $B --n 150 --out SAMPLE.jsonl
for I in $(seq 0 7); do $T --subtask demos-$I --priority 1 --timeout 15m --desc "base demos of the sample, part $I/8" \
   -- .venv/bin/python -m triforce.visit_index demos SAMPLE.jsonl --out BASE --part $I/8 --jobs 8; done
$T --subtask demos-merge --priority 1 --timeout 10m --desc "base demos: merge" -- \
   .venv/bin/python -m triforce.visit_index demos-merge SAMPLE.jsonl --out BASE

# 1. Pass 1, the scan: one detached regular job, its bar "replays" (label scan).
$T --subtask rewrite-scan --detach --timeout 4h \
   --desc "demo rewrite pass 1: every swing and bomb of 2.0.5.0's sampled visits" -- \
   .venv/bin/python -m triforce.demo_rewrite scan SAMPLE.jsonl --name $NAME --jobs 8 [--rewalk-left STEP ...]
.venv/bin/python -m triforce.demo_rewrite status --name $NAME                      # the room table, any time

# 2. The estimate, then pass 2, the rewalk: one detached regular job, its bar "visits" (label rewalk).
.venv/bin/python -m triforce.demo_rewrite rewalk --name $NAME --student $STUDENT --jobs 8 --estimate
$T --subtask rewrite-rewalk --detach --timeout 48h \
   --desc "demo rewrite pass 2: rewalk 2.0.5.0's visits to rewrite with its student and the aids" -- \
   .venv/bin/python -m triforce.demo_rewrite rewalk --name $NAME --student $STUDENT --jobs 8
#    the drops again with a bigger budget (a second sweep, same bar label):
$T --subtask rewrite-retry --detach --timeout 24h --desc "demo rewrite pass 2: the drops again" -- \
   .venv/bin/python -m triforce.demo_rewrite rewalk --name $NAME --student $STUDENT --jobs 8 \
   --retry over-budget no-safe-branch unqualified --budget-frames 450000 --wall 600

# 3. The recheck, the corpus and its snapshot: one job, its bar "visits" (label finish).
$T --subtask rewrite-finish --timeout 1h --desc "demo rewrite: recheck, write and install $NAME" -- \
   .venv/bin/python -m triforce.demo_rewrite finish --name $NAME --base BASE --install --jobs 8
```

Stopping a pass: `systemctl --user stop UNIT` (the unit `triforce job run --detach` printed), or one SIGTERM to the
job; the same command goes on from the ledger. A dry run first: `scan ... --limit 50` and `rewalk ... --limit 40`
under another name.

## Reviews

### The design's (fable, FableDemoDesign, Dec 17)

Verdict: ship after fixes. The game modelling checks out against zelda-asm (fuse `$30`, blast `$18`, clouds `$0C`;
only state `$13` hurts, within `$18`; a flashing monster is tested by no weapon, `c/bank1/monster-collisions.c`; the
flash `$10` ticks, the shove `$40` px; the Darknut's parry by `ObjDir`, the blast's shove kept; the wall tested once at
the `$13→$14` frame), the critic's spoil, take-back and marginal rule are as described, the smart mask is conservative
against the split design 2.1-2.2, the loop terminates and never plays an untested swing, and the act masking holds.
What was done with each finding:

- **Fixed** (P1) a beam or arrow whose own prediction paid its hit on a bomb's target was not recorded as a swing
  touch, and only the first pending bomb was marked: `Prediction::swung` is now written for every bomb pending on the
  target, before the credit arithmetic, for any non-kill swing hit (ledger tests
  `a_beam_paid_by_its_own_prediction_still_spoils_the_bomb`, `a_blade_hit_touches_every_bomb_pending_on_its_target`).
- **Fixed** (P1) "right" depended on what the student happened to draw (inferred sweeps entered the judge's
  exclusions): two sets now, the draw mask (inferred sweeps) and the judge's exclusions (only swings that failed their
  own check, tested when named); scan, rewalk and verification share `Aids.right_swing` (§2.1; tests
  `test_a_right_swing_that_would_spoil_is_excluded_and_judged_again`, the fixtures').
- **Fixed** (P1) the wall and the Dodongo were proxies: the record now reads the wall opening (the earliest pending
  bomb at it gets it; a second bomb at the same wall misses) and the Dodongo's stun or swallow while the bomb was live;
  the bomb check keeps the stand-ins, the record discards (Rust tests
  `a_bomb_at_the_route_wall_hits_and_a_second_one_there_misses`; fixture `wall-bomb`, 9x56).
- **Fixed** (P2) shots fired on an earlier step: their touches are the firing step's (`BombAudit` keeps the shot's
  and the arrow's firing step), so the root is the press, and the spoil check ignores a shot in flight at its
  checkpoint. The bomb check's blindness to a beam in flight is documented (§2.2), caught by the record.
- **Fixed** (P2) the refused treasure was found only at verification: a branch is discarded the step the flag rises
  (`refused-taken`); §5 names 1x44 too.
- **Fixed** (P2) cost: the window is up to 84 + 13 frames (§2.3); the checks run only while a bomb can hurt
  (`bomb_unspent`, not the clouds). The projection is measured by the smoke (below). **Not done**: caching the
  no-input counterfactual by machine alone (it runs only when a swing's window shows a miss).
- **Fixed** (P3) a blast hit on the step that leaves the room was not seen (`Observed::blast_bombs` now filled from
  the frame log there; the critic's wasted bomb ignores such steps); the aid mask is hard and the siblings' soft.
- **Documented** (P3): a miss rooted at a BOMB whose check passes is replayed by the tail and discarded; a critic's
  spoil with no swing is no defect; `--min-fixed` stays global, the manifest reports each step's to-rewrite and fixed.

### The implementation's (fable, FableDemoImpl, Dec 17)

Verdict: ship after fixes. Nothing traced lets a kept visit hold one of the three defects, and no reward arithmetic
changed (the ledger diff only writes `Prediction::swung`, read by no reward; `blast_bombs` on a room-change step is
read by `critique_wasted_bomb` only after it returns on `entered_room()`); `try_steps` saves and restores what `trial`
does, the input log stays off in simulation, the step numbering matches decisions, the memo by RAM is safe (equal RAM,
frame counter and RNG included, means input-equivalent histories), the loops terminate, v3 reads `taken_in` on the
first in-room frame either way, and the rewalk on 5,000 games takes hours, not days (its own estimate was about 3 h
at the smoke's rates; "The projection" above has 4.5-9). What was done with each finding:

- **Fixed** (P1) a Dodongo stunned by a bomb's clouds, or one that swallowed a bomb with `$437` rising a frame into
  the next step, read as a missed bomb (2x0e: 15 in the smoke's scan, one visit over budget after 623 `bomb-missed`
  discards): the event is the slot-`$10` bomb's while the slot held a bomb as the step began, `ObjState` 0 → 1 is the
  eat, and a bomb swallowed inside its own BOMB step is recorded (§1.3; fixture `dodongo-bomb`).
- **Fixed** (P2) a second hit of the same weapon on the same target was not a touch of its step (the pair was kept
  once and the step's touches were a diff of lengths): `FutureCreditLedger::touched` now holds every touch of the
  last `discount`, which `Change::credit.swung` takes (and the per-step `swung_before` allocation is gone; ledger
  test extended).
- **Fixed** (P2) finishers failing a drop criterion were each replayed and never bounded: `UNQUALIFIED_STOP` (8)
  such finishers with none passing ends the visit `unqualified` (a retry sweep may take them again). A cheap end-state
  pre-check is **not done**: the drop criteria need the frames' reach, which only the replay has.
- **Fixed** (P2) the 120 s wall bound the search under load before its 150,000 frames: the wall is 240 s, and each
  line records `over_wall`.
- **Fixed** (P3) a restart replayed the student's argmax line: it draws again; the restarts cap is a visit's (said
  so). `try_steps` gives the step at its frame cap to the caller too.
- **Fixed** (open question) a bomb still pending when an episode ends without leaving the room was never judged: it
  is judged by what it did so far (`BombAudit::unfinished`, `Env.bombs['pending']`) in the scan, the search's finish
  and the verification.
- **Documented** (P3): §8's "a few percent" was wrong; the measured share is in "Measurements". The remaining test
  gaps (a rock wall entered on the step it opens, a beam fired on step k touching on k + 2, slot reuse at a wall) are
  covered by the code's reading, not by a fixture.

## History: the split corpus (Dec 15)

The tool's first form judged swings only. Its smoke on 2.0.4.0's first 50 games of the no-pickup N=150 sample (job
#7751, #7755, #7761): 1,044 visits, 0.26 s a visit scanned; 2,404 swings judged, 25 wrong in 22 visits (2.1%); 10
of the 10 rewalkable visits fixed, none slower, 379 frames saved, 62 s a visit rewalked (8 processes, load 25-38);
one room whole (5x26, job #7763): parity with the base on real data, 8 of 8 fixed. Its two fable reviews (the plan's
and the implementation's, Dec 15) found the verified-before-bound rule, the judge's damage rule, the retry sweeps,
`Env.load`'s aimless tracker, the verification by replay and the snapshot copy; all fixed then and kept here
(`git log -- docs/split-corpus.md` holds them in full).

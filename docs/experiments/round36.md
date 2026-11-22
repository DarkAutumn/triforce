# Round 36

## What the observation lacks (experiment 2 of the program; branch `r36-hit`)

**The question** (backlog, Track M, queue 2). Round 35's guard (a network of the policy's shape reading the policy's
observation, one hit logit per joint action) predicted the look-ahead's verdict "this action gets Link hit" with AUC
0.95 but only 0.48-0.60 precision = recall at the planner's veto rate, although the verdict is not luck (two redrawn
futures agree on 99.85%). Is the missing piece **information** (something that decides a hit is not in the
observation), **representation** (it is there, in a form the network does not use), **horizon** (decided after the
decision) or **data**?

**The answer, measured on three families: representation first, data and training second; not information, not
horizon. Darknut is the exception: nothing tried moves it.**
- Gradient-boosted trees on the observation alone (no tile grid) reach precision = recall 0.761 / 0.684 on goriya
  (planner's / model's draws), as high as trees on the raw RAM with per-slot offsets (0.749 / 0.659): what decides a
  goriya hit is in the observation. The network given the RAM bytes beside the observation gains little and overfits
  (0.673 / 0.589); the RAM alone is worse than the observation (0.522 / 0.435).
- The network given the observation plus **contact features** (the game's own touch rule, both middles within 9
  pixels on both axes, asm:Link_CheckMonsterTouch_NoReset with asm:Obj_GetMiddle, extrapolated per monster for 32
  frames with Link standing or walking each way) gains +0.10 / +0.15 on goriya and +0.04 / +0.06 on Gleeok; the same
  features computed **from the observation alone** give +0.075 / +0.11 and +0.04 / +0.04. Nothing the network was not
  already shown, only put in the game's terms.
- A shorter label horizon is not easier (hits within the action's first 4 frames: 0.595 / 0.456 against 0.658 / 0.541
  for the whole action): the network misses hits that are already touching. Hits land early: half on frame 0-2 of
  the action, three quarters by frame 3-4, in all three families.
- Data and training matter too: goriya's observation network at 10% / 30% / 100% of the training episodes 0.459 /
  0.550 / 0.658 (planner's draws), and 30 epochs instead of 10 0.717 / 0.628. Contact features at 30% of the data
  match the observation at 100%.

### 1. The data: the label logger with the RAM beside it

`TRIFORCE_PLAN_PROBE=1` (`r35_guard_data.py --probe`; no observation code changed): a recording play keeps the 2 KB RAM
at every decision (`PoolEnv::probe`, `Play.ram`) and every trial reports where Link's health first dropped
(`Session::probe_trials`, `TrialHit`: the frame of the action, the occupied monster slot nearest Link at that frame,
its ObjType, `IsShotCollidingWithLink`). Written as `ram` [N, 2048] and `tried_frames`, `tried_hit_frame`,
`tried_hit_slot`, `tried_hit_type`, `tried_hit_shot`. Goriya's collection is round 35's exact command plus `--probe`
and reproduces round 35's data exactly (513,014 decisions; every action, verdict and entity feature equal): the probe
changes no play.

| Family (today's `promoted.d3first`) | States | Episodes (planner + model) | Decisions | Candidates' base rate | Redraw ceiling (precision / recall) |
|---|---|---:|---:|---:|---|
| goriya `r32d1-goriya` | Dungeon 7's 13 goriya stems (round 35) | 7,800 + 7,800 | 513,014 | 18.8% | 0.997 / 0.994 |
| boss-gleeok `r34d4-gleeok4-s1-it2877` | `4_13w` | 1,350 + 1,350 | 444,068 | 8.2% | 0.992 / 0.990 |
| darknut `r34d5-dg-s362` | `3_5bw` (the last pass), `5_05e` (the Olive Garden) | 1,500 + 1,500 | 454,191 | 6.9% | 0.994 / 0.994 |

Gleeok and darknut use their family yaml with curriculum off and the family's own hp draw (no `chain_hp` profile
exists for their rooms); goriya round 35's copy (`chain_hp: 1.0`). Each collection ran in the job queue (26-54
minutes). Held out: every 7th episode, as round 35.

**How much the action matters.** Where the planner's draw was lost and it tried others, every tried candidate was
lost in only 11% (goriya), 21% (Gleeok), 23% (darknut) of decisions; even with the hit on frame 0 of the action,
29% / 52% / 56%: most hits are avoidable by another action (the shield's facing, the sword, a step), so the label
is per action, not only per state.

### 2. Where round 35's guard is wrong (goriya, held-out draws, `r36_hit_errors.py`)

At the matched rate the guard (`guard-a`, 5 epochs) catches 2,295 of 4,073 hits (P = R 0.563 pooled). The misses:
- **By when the hit lands:** frame 0 of the action 35% missed (675 hits), frames 1-3 43% (1,743), 4-7 41% (937),
  8-15 66% (441), 16+ 44% (268). The guard misses many hits that are all but touching.
- **By what hits:** a blue Goriya's body 47% (1,581), its boomerang `$5C` 31% (1,316), a red Goriya 42% (541), a blue
  Keese 60% (318), type `$5F` 70% (248).
- **By action:** MOVE 4 frames misses 65% of its hits, MOVE 8 27%, MOVE 32 40%, BEAMS 44%, SWORD 65% (few hits).
- **Link's own state:** hits when he is still invincible at the decision (the timer runs out during the action) are
  missed 71% (235); swinging (`ObjState` `$21`/`$31`) 68%.
- **Geometry:** every hit has a live object within 47 px (|dx| + |dy|); 86% of all errors are with one in his row or
  column.
- **Concentration:** diffuse. 418 cells (room × hitter × action × hit frame) hold the misses; the largest 5 hold 17%,
  the largest 50 52%. No handful of situations to special-case.

With contact features (from the observation; 10 epochs) the misses fall where the hit is imminent: frame 0 31% →
17%, frames 1-3 34% → 25%; a Keese 47% → 25%, a blue Goriya's body 41% → 31%; the boomerang barely (27% → 25%), hits
8-15 frames later stay hard (60% → 52%). Pooled P = R 0.625 → 0.710.

### 3. The oracle test (`r36_hit_oracle.py`, `r36_hit_trees.py`; GPU, one process)

The classifier is round 35's (the policy's network with a 352-wide hit head, initialised from the family's
checkpoint, BCE on every judged candidate on future 0, AdamW 4e-4 one-cycle, batch 1024), 10 epochs unless stated.
`obs+ram`: an MLP of the kept RAM bytes (567 for goriya: stack, sprite buffer, sound and constant bytes left out;
each byte as value, signed value and 8 bits) added to the network's features through a zero-initialised projection.
`obs+contact`: the same with the contact features. Trees: XGBoost, 600 rounds of depth 8, on the candidate's action
plus the RAM bytes and per-slot offsets from Link, or the observation's vector blocks. P = R: precision = recall at
the look-ahead's veto rate (± one standard error by resampling held-out episodes); a second training seed moved
every number by at most 0.02.

| goriya | train loss | held-out log loss | planner draws: AUC, P = R | model draws: AUC, P = R |
|---|---:|---:|---|---|
| round 35's guard (5 epochs) | | | 0.948, 0.60 | 0.951, 0.48 |
| obs | 0.128 | 0.160 | 0.960, **0.658** ± 0.008 | 0.962, **0.541** ± 0.013 |
| obs, seed 1 | 0.127 | 0.158 | 0.960, 0.661 | 0.962, 0.545 |
| obs + RAM bytes | 0.077 | 0.212 | 0.959, 0.673 ± 0.009 | 0.962, 0.589 ± 0.012 |
| obs + RAM, smooth encoding (no bits) | 0.081 | 0.215 | 0.955, 0.661 | 0.960, 0.554 |
| RAM alone | 0.077 | 0.314 | 0.907, 0.522 | 0.913, 0.435 |
| obs + contact geometry (from RAM) | 0.055 | 0.154 | 0.973, **0.755** ± 0.008 | 0.975, **0.691** ± 0.011 |
| obs + contact geometry, seed 1 | 0.054 | 0.157 | 0.974, 0.760 | 0.974, 0.689 |
| obs + contact timing (from RAM) | 0.090 | 0.186 | 0.962, 0.675 | 0.963, 0.558 |
| obs + contact, all | 0.052 | 0.159 | 0.973, 0.756 | 0.975, 0.689 |
| obs + contact from the observation | 0.059 | 0.181 | 0.968, **0.733** ± 0.008 | 0.970, **0.650** ± 0.011 |
| contact alone (no observation) | 0.051 | 0.165 | 0.970, 0.743 | 0.969, 0.663 |
| obs, 30 epochs | 0.077 | 0.154 | 0.969, 0.717 ± 0.008 | 0.972, 0.628 ± 0.012 |
| obs, 60 epochs | 0.035 | 0.189 | 0.970, **0.729** ± 0.007 | 0.973, **0.663** ± 0.012 |
| obs + contact geometry (RAM), 30 epochs | 0.007 | 0.251 | 0.968, **0.765** ± 0.008 | 0.972, **0.718** ± 0.011 |
| obs + contact from the observation, 30 epochs | 0.007 | 0.303 | 0.960, 0.743 ± 0.009 | 0.962, 0.671 ± 0.012 |
| obs, a lost candidate weighted 4 | 0.276 | 0.202 | 0.955, 0.611 ± 0.010 | 0.959, 0.513 ± 0.013 |
| obs, 30% of the episodes, 30 epochs | 0.099 | 0.222 | 0.944, 0.613 ± 0.010 | 0.946, 0.495 ± 0.014 |
| obs, a fresh network (not the policy's weights) | 0.115 | 0.153 | 0.959, 0.658 | 0.961, 0.547 |
| obs, 10% / 30% of the training episodes | 0.208 / 0.162 | 0.266 / 0.207 | 0.459 / 0.550 | 0.292 / 0.422 |
| obs + contact, 30% of the episodes | 0.070 | 0.256 | 0.935, 0.655 | 0.939, 0.575 |
| obs, label: hit within 4 / 8 frames | 0.107 / 0.116 | 0.156 / 0.151 | 0.595 / 0.639 | 0.456 / 0.527 |
| trees on RAM + per-slot offsets | | 0.136 | 0.977, **0.749** ± 0.009 | 0.976, 0.659 |
| trees on the observation (no grid) | | 0.132 | 0.978, **0.761** ± 0.008 | 0.978, **0.684** ± 0.011 |
| trees on the observation + RAM + offsets | | 0.117 | 0.982, **0.787** ± 0.008 | 0.983, **0.706** ± 0.010 |

Trained longer, the observation network closes half its gap to the trees (60 epochs 0.729 / 0.663) and the contact
features' gain shrinks to +0.04 / +0.06 against it (contact geometry at 30 epochs 0.765 / 0.718, the best network
number); both long runs overfit (training loss 0.007-0.035, held-out log loss rising from 0.154 to 0.19-0.30) while
the matched precision still rises: the ranking improves as the calibration degrades. Weighting the lost candidates
(the class balance) costs 0.05 / 0.03; 30% of the data for three times the epochs does not make up for the data
(0.613 / 0.495 against 0.658 / 0.541). The trees on the observation, the RAM and the offsets together are the best
of all (0.787 / 0.706); their gain is 27% the per-slot offsets, 21% the entity features, 8% Link's own RAM bytes.

**By RAM group** (obs + one group's bytes; groups `r36_hit_common.RAM_GROUPS`): Link's own bytes (slot 0 of every
object array, `$56`, `$57`, `$512`, `$34B`) 0.692 / 0.598; the ungrouped rest (zero-page scratch, room bytes) 0.690
/ 0.576; object state, HP, type, attributes 0.669 / 0.561; the frame counter `$15` 0.665 / 0.568; positions 0.643 /
0.564, sub-pixel and q-speeds 0.641 / 0.547, directions 0.631 / 0.552, timers 0.636 / 0.525, per-type scratch 0.646
/ 0.563, the random numbers `$18-$24` 0.610 / 0.500. Every group but Link's own and the frame counter lowers the
planner's number and raises the training fit: the extra bytes are memorised (training loss 0.07-0.09 against 0.128),
not used. The trees' attribution on RAM agrees: 43% of the gain in the per-slot offsets from Link, then
`ObjInvincibilityTimer[0]` `$4F0` (5.8%, the top byte), `ObjTimer[0]` `$28`, Link's position; the random numbers 1.7%,
the frame counter 0.2%. On the observation: entity features 49% (`in_line`, `dx`, `hurts_on_touch`), then Link's
`invincibility`, `history.frames`, the target block (a stand-in for where Link is in the room).

**The other two families** (the decisive comparison):

| | goriya planner / model | boss-gleeok planner / model | darknut planner / model |
|---|---|---|---|
| obs | 0.658 / 0.541 | 0.653 / 0.553 (seed 1: 0.645 / 0.557) | 0.727 / 0.664 (seed 1: 0.732 / 0.661) |
| obs + RAM bytes | 0.673 / 0.589 | 0.658 / 0.579 | 0.737 / 0.673 |
| obs + Link's own RAM bytes | 0.692 / 0.598 | 0.650 / 0.557 | 0.737 / 0.693 |
| obs + contact geometry (RAM) | **0.755 / 0.691** | **0.688 / 0.624** (seed 1: 0.692 / 0.606) | 0.738 / 0.646 |
| obs + contact timing (RAM) | 0.675 / 0.558 | 0.664 / 0.571 | 0.737 / 0.664 |
| obs + contact, all (RAM) | 0.756 / 0.689 | **0.707 / 0.628** | 0.725 / 0.637 |
| obs + contact from the observation | 0.733 / 0.650 | 0.688 / 0.596 | 0.728 / 0.655 |
| trees on RAM + offsets | 0.749 / 0.659 | 0.643 / 0.555 | 0.684 / 0.567 |
| trees on the observation | 0.761 / 0.684 | 0.661 / 0.561 | 0.643 / 0.550 |
| standard error (episodes) | 0.008 / 0.012 | 0.013 / 0.017 | 0.014 / 0.022 |

Gleeok's trees rank the fireball's slot (`$0B`, the one slot Gleeok's fireballs take) first: its distance to Link is
22% of the gain, then the flying heads' slots, Link's invincibility timer. Darknut is the exception: its observation
network is already the best of everything tried (trees are worse, nothing added moves it beyond ±0.02); its
remaining gap to the ceiling is not explained here (the darknut walks into Link and turns at grid points by
`Random+1,X`; the data per state is a tenth of goriya's: more data is the untested candidate).

### 4. The proposal: observation v7's danger-relevant part

Every input below is computable from RAM by the env each step; each is per entity unless marked, normalised as
given. Measured gains are the classifier's P = R (planner's / model's draws) over the observation at the same
training; "from obs" means the network could in principle compute it itself.

**Contact block (per entity; the largest gain: goriya +0.10 / +0.15, Gleeok +0.04 / +0.06, darknut 0).**
- `harmful_now`: the object can harm Link on touch this frame: occupied, ObjMetastate 0 (`$405`), ObjStunTimer 0
  (`$3D`), and a shot (`ObjType` ≥ `$53`) only in `ObjState` `$10-$1F` (asm:Link_CheckMonsterTouch_NoReset). The
  existing `touch_harms` is close; keep one of the two.
- `ddx`, `ddy`: the middle-to-middle offset in pixels / 32 (asm:Obj_GetMiddle: ObjX + 8, or + 4 with ObjAttr bit
  `$40`; Y + 8; Link X + 8, Y + 8), signed 8-bit. Replaces today's corner offsets / 255.
- `gap_x`, `gap_y`: max(|ddx| − 8, 0) / 32 and the same for Y: pixels before the 9-pixel touch test passes on that
  axis (both 0 = touching now).
- `vx`, `vy`: the object's velocity from ObjDir (`$98`) and q-speed (`$3BC`) / 64 pixels per frame (a boomerang
  `$A0` = 2.5; Goriyas and Keese `$20`), not the measured position change (which is stale across a turn; the RAM
  velocity gave goriya +0.02 / +0.04 over the measured one).
- `contact_{stand,N,S,W,E}`: with both moving in straight lines (Link still, or walking at 1.5 px per frame), how
  soon they touch within 32 frames, (33 − t) / 33, 0 never; `closest_{stand,N,S,W,E}`: the smallest gap / 32. The
  "time to contact along each axis" and "a shot's lane crosses Link's box within k frames" of the backlog, answered by
  the game's own rule; `aligned` (in his row or column within 8 px) is subsumed.

**Link (global).**
- `invincibility_frames`: `ObjInvincibilityTimer[0]` `$4F0` / 32 is there; the trees rank it first in goriya and
  high in all three: keep it, and add it to the contact rule (no touch is reported while it runs), so
  `contact_*` read 0 until it ends: hits are missed most (71%) exactly when the timer runs out during the action.
- `ObjTimer[0]` `$28` (Link's own lockout: the swing, the item use) and `ObjState[0]` `$AC` (swing phase): in the
  "Link's own bytes" group (+0.03 / +0.06 goriya, darknut model's draws +0.03, Gleeok 0).

**Timing (per entity; small: goriya +0.02 / +0.02, Gleeok +0.01 / +0.02, darknut 0).** Frames to the next grid point
at the object's speed (`ObjGridOffset` `$394`, where a walker turns), `ObjTimer` `$28` (a Goriya's next throw,
asm:Walker_SetInputDirAndTryThrowBoomerang), `Shooter_ObjWantsToShoot` `$412`, a Goriya waiting for its boomerang
(state bit 7), `Wanderer_ObjTurnTimer` `$478`, the object's invincibility timer `$4F0`. Worth carrying only for the
types whose next move they decide (Goriya, Darknut, Lynel, Moblin); the gain is within twice the error.

**Remove or re-express.**
- Raw positions as `x / 255`, `dx / 255`: keep `x`, `y` for the map, but the touch geometry wants pixels on a scale
  where 9 px is a large step (above); the network does not resolve it from 1/255 units.
- The random numbers `$18-$24` and the frame counter: never add (redraws agree 99.85%; added, they are memorised:
  −0.05 / −0.04). `frame_phase_32/64` stay for the shot beats they were added for.
- Raw RAM bytes in general: every byte group but Link's own lowers the held-out number; the RAM is not the place to
  feed a network from.
- The trees put `target_distance`, `target_dx/dy` and `room_state.door_*` high: stand-ins for where Link stands in
  the room. Not a removal: evidence that position in the room matters (walls stop Link's move; the contact block
  extrapolates through walls and is still the largest gain).

### 5. The hit head

**Per entity, with the action composed on top, plus a small per-joint residual.** The numbers say:
- Hits land early (median frame 1-2 of the action in all three families; 75% by frame 3-4), so the duration rarely
  decides whether an action is hit: the 352-way head spends three quarters of its outputs on durations that share
  one outcome. Per kind × direction (44) loses little; MOVE's duration matters only for the 10-25% of hits after
  frame 8, which are the hardest anyway.
- The largest gain came from per-entity features evaluated under each of Link's five motions (stand, N, S, W, E):
  the natural head is "will entity i touch Link within k frames if he stands / walks d" (12 × 5 × a few time bins),
  the action's hit probability composed as 1 − Π(1 − p_i(motion(action), frames(action))), SWORD/BEAMS/items as
  "stand" plus their own effect, and a per-(kind, direction) residual logit for what composition misses (the
  shield's parry by facing, the sword knocking a monster back).
- Which label buys what: the taken action's real outcome is free in training and, with the probe, comes with the hit
  frame and the hitting slot, which is exactly the per-entity label (who touched, when); but it labels one action a
  decision and few of them are hits (3.2% of the model's own draws against 18.8% of the planner's candidates). The
  look-ahead labels for untaken actions are what a veto needs (most hits are avoidable by another action: only
  11-23% of refused draws had every alternative lost) and cost about one action's frames each.
- **Measured** (goriya, obs, 10 epochs, the same held-out candidates; `--train-on`): every judged candidate (530,429
  training rows, 18.7% lost) 0.658 / 0.541; each decision's own draw only, both modes (439,898, 5.5%) 0.659 /
  **0.563**; the model-alone episodes' draws only, the real outcome of the action taken (211,324, 3.2%) 0.506 /
  0.499, and with contact features from the observation 0.601 / 0.596. The look-ahead's verdicts on the candidates
  not taken add nothing to the draws' numbers at 10 epochs (they are what a veto's second and third choices are
  judged on, which the matched P = R does not measure); the action taken alone is worth about 40% of the data
  (between the 30% and the 100% points of the learning curve) and the contact features help it most (+0.10 / +0.10).
  A hit head trained in reinforcement on the actions taken alone starts near 0.50 on the model's draws; with the
  look-ahead's candidates beside them it reaches the numbers of §3.

### 6. Not measured

- 90 epochs and beyond; the label comparison at 30 epochs.
- A label "hit within N frames after the action": not collected (the trial stops at the action's end); the shorter
  horizons tested were not easier.
- Capacity beyond the policy's size; darknut with more data.
- Any play: no chain or veto was run with a new classifier.

Scripts: `r35_guard_data.py --probe` (labels with the RAM), `r36_hit_common.py` (data, RAM groups, contact features,
metrics), `r36_hit_oracle.py` (the classifier), `r36_hit_trees.py` (trees and attribution), `r36_hit_errors.py`
(error tables), `r36_hit_table.py` (the tables above).

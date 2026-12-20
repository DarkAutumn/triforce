# The bomb proximity (2.0.6.0's one big change, observation schema 14)

The owner's design (Dec 12) and rulings (Dec 19), from the backlog's "Bombs spoiled by the sword in Darknut rooms:
show the bomb, not the future" and docs/decisions.md 2026-12-19 "2.0.5.1 becomes 2.0.6.0". The game code is cited
as `asm:Name` (the routine in `zelda-asm/asm`, its C in `zelda-asm/c`); Rust as `crate::module::item`. Reviewed by
a fable design review (§13) before the code.

**Why.** 2.0.5.1's Goriya teacher, on the rewritten demonstrations, still spoiled 33% of its weapon bombs (2.0.5.0's:
36%; 49% from real arrivals). Two reasons:

- **The reward:** the bomb is paid in full on the step that lays it; a swing that later spoils it costs nothing on
  its own step (its hit on the bomb's target is held for the blast, `zelda::ledger::FutureCreditLedger::discount`,
  so the swing step is paid 0, not even the miss penalty), and the bomb's credit is taken back, with
  `penalty-bomb-spoiled`, on the step the bomb's slot ends (usually a WAIT or a MOVE 30-80 frames later). The cost
  lands on the wrong step.
- **The observation:** `link` shows only `bomb_active` and `bomb_exploding`, not where the bomb is, its fuse, or
  which monster stands in its reach.

**The owner's decisions:**

| # | Decision | Here |
|---|---|---|
| 1 | Per monster a bomb proximity, 0 to 1, rising as it nears the live bomb's blast box, 1 inside; 0 for a Darknut whose facing would parry it (read now); never whether it will hit. "Giving it exact knowledge of the future is too much. You could give it a proximity to the bomb and its position [...] Perhaps proximity to a bomb might be enough, and that value gets closer to 1 the closer it is to stepping within the blast radius? And the value is 0 for a darknut who's shield is facing the way that blocks it." | §2, §3 |
| 2 | The live bomb's position relative to Link | §4 |
| 3 | The fuse's frames left (a player counts the fuse; no knowledge of the future) | §4 |
| 4 | A spoiling swing is charged on the swing step itself; the bomb's own take-back stays consistent, no double charge | §8 |
| 5 | The Darknut rooms' two bomb draws follow the real arrivals (3x59 N's 4-or-8, 3x5b W's full bag removed) | §7 |
| 6 | Nothing else (the Bubble touch price and a `blocked` danger output are out) | — |

Everything else of 2.0.5.1 is kept unchanged: the rewritten demonstrations' choices (reconverted under the new
observation, §9), the split price, the Burn Unit, the docks, the play and route fixes, the bombs draw, the data line.

**For the owner:** the blast's frames left (§4, `bomb_blast_frames`) is the fuse's clock continued, the same
constant timing; it is beyond decision 3's words. It is one column, removable without touching the rest.

## 1. The game's bomb

| What | The rule | Code |
|---|---|---|
| Slots | Link's bombs are object slots `$10`, `$11` (state `$BC`/`$BD`, X `$80`/`$81`, Y `$94`/`$95`, direction `$A8`/`$A9`, timer `$38`/`$39`); a candle's fire shares them with states `$2x` | asm:Bomb_UpdateBombOrFire |
| Laying | state `$11`, timer 0; the first slot empty or holding a fire; refused while the other holds a bomb below `$13`: **at most one bomb in its fuse at a time** (one more may be blasting). `ObjDir[bomb] = ObjDir[Link]` (his facing as he lays it); placed `$10` px ahead | asm:Bomb_Wield, asm:Link_PlaceWeaponAhead |
| States | `$12` fuse `$30` frames, `$13` blast `$18` frames (the only state that hurts), `$14` clouds `$0C` frames, then the slot is freed (asm:Bomb_StateTimes `$30, $18, $0C`) | asm:Bomb_Update |
| Fuse | ObjTimer loses 1 every frame (asm:Nmi_Isr@DecTimers; not in the submenu or pause). In state `$12` with timer T read between frames, the blast's first hurting frame is T frames later (weapons update before monsters). In state `$13` with timer t, t − 1 hurting frames are left (the frame the timer reaches 0 turns it to `$14` before the monsters test) | asm:Mode5Play_UpdateWorld |
| Blast box | every frame of state `$13`, each monster tests both bomb slots: its middle (ObjX+8, ObjY+8; ObjX+4 with ObjAttr `$40`, the Gels) against the bomb's (ObjX+8, ObjY+8), **under `$18` px on both axes** (8-bit signed differences, strict) | asm:Bomb_CheckBombOrFireVsMonster, asm:Obj_GetMiddle, asm:Collision_TestPointsWithThresholds |
| Who it skips | ObjAttr `$20` (the big Digdogger) tests no weapon; a nonzero ObjInvincibilityTimer (`$4F0`, a flash) skips every test that frame; ObjInvincibilityMask (`$4B2`) bit `$08` set: no damage, no shove | asm:Collision_CheckMonsterVsWeaponsAndLink, asm:Shove_Begin |
| After a hit | the monster flashes (timer `$10`, down on even frames: about 32 frames, longer than the blast): one bomb hits a monster at most once | asm:Obj_DecInvincibilityTimer |
| Darknut parry | no damage when `ObjDir[bomb] \| ObjDir[Darknut]` is `$03` or `$0C`: exactly opposite directions, the Darknut's read on the blast frame; position plays no part. A parried Darknut is still shoved and flashes; a parried *sword* sets no flash, so it can't spoil a bomb | asm:Damage_HandleWeaponHit@CheckDarknut (`weapon-damage-death.c`) |

The Rust copy of the box is `zelda::ledger::HitFrame::touches`; `zelda::darknut_rules::bomb_catch` has the parry for
a facing it is given. Nothing read a live bomb's direction or fuse until now. Two bombs never blast together (a
second is laid only once the first blasts, and its 48-frame fuse outlasts the first's 24-frame blast).

**Who a blast can hurt** (`zelda-asm/docs/enemies.md`): every monster whose mask lacks bit `$08`: Keese and Gels (any
hit kills), Zols, the walkers (Stalfos, Goriyas, Gibdos, Like-Likes, Vires, Ropes, Wallmasters, Lanmolas, Moldorms),
Wizzrobes (their own test, the same slots), Darknuts unless parried, Aquamentus, Manhandla's segments, the small
Digdoggers. Never: the big Digdogger (attribute `$20`), Gleeok's heads (mask `$FE`), Gohma (`$FB`), Patra and its
orbiters (`$FE`), Pols Voice (`$FE`, rewritten every frame), Dodongo (`$FF` in the shared pass, written by its own
collision code: its own routine eats a fusing bomb in its mouth box or is stunned by a blast within ±12 px,
asm:Dodongo_CheckBombHit), Ganon, Bubbles (never weapon-tested).

## 2. The proximity of one monster to one bomb

For a live bomb b (state `$12` or `$13`; §4) and an object slot s:

- **Not hurtable by rule → 0:** s is not of class `Monster` (shots, items, the Bubbles and other hazards), or is
  dying (metastate `$10`-`$13`), or is a Dodongo (`$31`, `$32`, by type: its mask `$FF` is written by its first
  update), or its ObjAttr has `$20`, or its ObjInvincibilityMask has `$08` (read now: Gleeok's heads, Gohma, Patra,
  Pols Voice), or it is a Darknut (`$0B`, `$0C`) and `ObjDir[b] | ObjDir[s]` is `$03` or `$0C` (the parry, both
  facings read now), or its row is shown hidden (§2.1).
- **Otherwise**, with the game's middles and **plain integer differences** `dx`, `dy` (the game's 8-bit wrap only
  reaches its box beyond 232 px, which no room has; on the integers a monster across the screen is far, not near),
  `gx = max(0, |dx| − $17)`, `gy = max(0, |dy| − $17)` (inside iff both differences are under `$18`), so `gx + gy` is
  the fewest pixels the monster must move, along the axes, to stand where the blast would test it in:

  $$p(s, b) = \max\left(0,\ 1 - \frac{g_x + g_y}{48}\right)$$

  1 inside the box, 47/48 one pixel out, 0 at 48 px or more. **48 px (`$30`)** is the fuse's length in frames: what a
  monster at a pixel a frame covers in a whole fuse (a Darknut, at 0.5-0.625 px a frame, covers 24-30). Manhattan,
  not Euclidean: the walkers move along one axis at a time, so it counts the steps to enter. The range is this
  design's constant, not the owner's.

What it is not: it ignores the flash (a flashing monster reads its geometric value; `invincibility` beside it says
it flashes, the network weighs the two), where the monster is going, and whether the blast will catch it. It is
the owner's "closer to 1 the closer it is to stepping within the blast radius", read from this frame's RAM. A
monster of class `Monster` that is momentarily not weapon-tested (a flying Peahat or Ghini, an Armos fading in, a
Blue Wizzrobe mid-teleport) reads its geometric value: an overstatement a player shares, never a leak.

**Which entities:** NES slots 1-11 alone. Gleeok's synthesized heads (immune) and the room's treasure (not a
monster) are 0. A spawning monster (metastate 1-4) counts by its position: it is there when the blast comes, and a
player sees the cloud.

### 2.1 Hidden positions

A row the observation shows away from its RAM position (`obs.hidden_positions` `last_seen` or `zero`: a Red Wizzrobe
between appearances, a Leever under ground, the Zora before its mound, Ganon invisible) has proximity 0: a value from
RAM would give away where it is. Under `hidden_positions: ram` the row shows the RAM position, and its proximity is
computed like any other's.

## 3. Several bombs live

At most one bomb fuses at a time (asm:Bomb_Wield), but a second may be laid while the first blasts, so two can be
live. **A monster's proximity is the larger of its two** (each with its own parry test: the two bombs may have been
laid facing different ways). The nearest bomb alone would hide the one that is about to blast. The bomb block (§4)
shows both.

## 4. The bomb block: position and clock

Eight columns at `link`'s end: the fusing bomb's four, then the blasting bomb's four. At most one bomb is in each
state at a time (§1), so each column keeps its meaning while a second bomb comes and goes (a bomb moves from the fuse
columns to the blast columns when it blasts).

| Column | Value |
|---|---|
| `bomb_fuse_live` | 1 while a bomb is in its fuse (state `$12`) |
| `bomb_fuse_dx`, `bomb_fuse_dy` | (bomb ObjX − Link ObjX) / 255, (bomb ObjY − Link ObjY) / 176, clamped to [−1, 1]: the entity `dx`/`dy` scale (both are 16-px objects, so the corner difference is the middles') |
| `bomb_fuse_frames` | ObjTimer / 48: the frames to the blast's first hurting frame (1 just laid, 1/48 on the frame before the blast) |
| `bomb_blast_live` | 1 while a bomb blasts (state `$13`) |
| `bomb_blast_dx`, `bomb_blast_dy` | as for the fuse |
| `bomb_blast_frames` | (ObjTimer − 1) / 23: the blast's hurting frames left after this one (1 after its first, 0 on its last) |

**Empty encoding:** a slot that is no live bomb (empty, a fire, a bomb in its clouds `$14`, the one frame of `$11`
nobody sees) fills nothing; with no bomb live the eight columns are 0 and every proximity is 0. A bomb in state
`$12` with timer 0 (the recorder's freeze holds the bomb's update while its timer runs, `zelda::actions` doc) reads
`bomb_fuse_live` 1, `bomb_fuse_frames` 0: it blasts on the first frame of play.

`bomb_blast_frames` is the fuse's clock continued (the same constant timing a player counts): it says when a monster
beside the bomb is safe to strike again. `bomb_active` and `bomb_exploding` keep their meaning (`bomb_exploding`
still includes the clouds).

## 5. Where it goes, the schema

- **`entity_features` column 40, `bomb_proximity`** (40 → 41 wide). An entity's own column, so every network that
  reads entities reads it: the hitnet's `features` token, the `zelda` network's entity encoder.
- **`link` columns 96-103, the bomb block** (96 → 104). In `link`, the bomb is in Link's own token of the hitnet,
  which attends to the entity tokens, and in the trunk's float vectors, with no network code changed. A new key
  would reach the trunk only, or need a new token group.
- **`OBS_SCHEMA_VERSION` 14, `OLDEST_OBS_SCHEMA` 14.** Two existing blocks change width, so no schema 13 layout is
  a subset of schema 14's (`registry.schema_problem` refuses every 2.0.4.x/2.0.5.x checkpoint by name). No old
  network can play schema 14 anyway: 2.0.6.0 is a fresh generation that retrains every network from scratch (AGENTS.md
  "A fresh generation breaks the ship of Theseus"), so `triforce convert-model` is not widened for it
  (`CONVERTIBLE_OBS_SCHEMA` stays 5). `convert.ADDED` lists the new columns only so `tests/test_obs_legacy.py`'s
  name check holds.
- **Cost a step:** two bomb slots against eleven object slots, a few integer comparisons each: nothing beside the
  observation's other blocks.

## 6. The network

- **Hitnet:** the `features` token is 41 columns, Link's projection 104 (+ 8 with `chase`). Both read their widths
  from `obs_spec`, so no code changes. `groups.yaml`'s `arch_config` (`tokens: [type, features, rel, threat, chase,
  shooter, wizzrobe]`, 768 wide) is unchanged: the proximity rides the `features` group every teacher already reads.
- **The `zelda` network and the Rust policy** (`crates/policy`) read `entity_features`' width and every float vector
  key from `model_config.obs_spec`: nothing to change.
- **The parameter pins** (`tests/test_stage2.py`, `tests/test_lab_groups.py`) grow by the new input columns:
  updated with the computed counts.
- **Test:** a schema 14 hitnet on the generation's arch-config builds from `_native.OBS_SPEC`, trains two
  iterations (`train.main`, the existing hitnet smoke) and plays (evaluates) two episodes.

## 7. The Darknut draws

`specialists/d3first/darknut.yaml` loses `room_bomb_counts {(3, 0x59, N): [4, 8]}`, `room_bombs {(3, 0x5b, W): [8, 8]}`,
`room_bombs_share: 0.5` and their reasons; `room_kill_cycle` (3x5b S's drop cycle, no bomb draw) stays. The two doors
then draw as every other: `chain_bombs: 0.8` from 2.0.5.0's arrivals (`triforce/chain_hp.d3first.json`, fitted from
2.0.5.0's 5,000 whole games), else `bombs_share: 1.0` uniform 0-8.

`scripts/experiments/bombs_draw.py --table triforce/chain_hp.d3first.json --doors 3_59n,3_5bw`, before and after:

| Door | Arrivals (4,994 / 4,933) | Arrivals' mean | Before: mean, distance | After: mean, distance |
|---|---|---:|---:|---:|
| 3x59 N | 72% at 4, 12% at 7, 15% at 8 | 4.98 | 6.00, 0.35 (4 or 8, half each) | 4.79, 0.13 |
| 3x5b W | 29% at 2, 35% at 6, 22% at 8, the rest 1-7 | 5.09 | 6.43, 0.40 (half at 8) | 4.87, 0.10 |

Over all 266 doors, the doors drawing a bomb or more off the arrivals' mean go from 2 to 0 (mean distance 0.109 →
0.107). The distance left is the uniform fifth (2% at no bomb, where no arrival had none). Harvested starts keep
their harvested bag, as at every door. Pinned by `tests/test_starts.py` (the task's draw overrides) and
`crates/env/tests/specialist_env.rs` `darknut_d3first_starts_hold_the_dungeon_3_plan` (its 3x59 N part).

## 8. The swing-step charge

### 8.1 Today

On the BOMB step, the look-ahead (`Change::predict`) plays the bomb out with Link standing still and credits its own
blast's hits (`Prediction::credited`); the step pays them (`reward-bomb-hit`, `reward-hit`/`reward-boss-hit`,
`reward.wall_bomb_kill`) and `rewards::price_predictions` prices the prediction (the step's value with and without it,
and every subset of its entries). A later swing (blade, shot, arrow: `ledger::SWING_BITS`) that touches a pending
target without killing it is held (`Prediction::held`) and recorded (`Prediction::swung`, `Credit::swung` on that
step). When the bomb's slot ends, `ledger::Settlement` says what never landed; the critic charges
`penalty-unlanded-credit` (`Price::take_back`: the joint price of the unlanded entries) and, for a bomb with an
unlanded target no other weapon killed first, `penalty-bomb-spoiled` (0.25; 0.1875 where the bomb opened its wall,
`WALL_BOMB_SPOILED_PENALTY`). Both sit outside the step's clamp. The test `a_spoiled_bomb_nets_minus_half_and_its_swing_nothing`
pins it: the swing step 0, the settlement −0.50.

### 8.2 How a swing step knows it spoiled the bomb

On a step whose `Credit::swung` names a pending bomb prediction (a swing touched one of its pending targets and did
not kill it) whose bomb is still pending after the step's settlement, and only under `LookAhead::All` (training;
evaluation and chains score no rewards), each touched target not already charged, wherever it stands, is charged on
the step when **the swing made the bomb miss it**: the bomb would have caught it with no swing, and now it doesn't.
The owner's "a monster inside a live bomb's reach" is read as what the bomb would catch, not where the monster stands
at the swing.

**Why not the box** (the lead, Dec 20; `~/zelda/research/spoil-net/README.md`). From the code review until Dec 20 a
target had to stand inside the blast box at the swing step's start. The first 2.0.6.0 Goriya teacher spoiled fewer
bombs (35% from 2.0.5.0's arrivals, gen6 49%) but swung into the fuse as often (84% against 86%). Spoil-net played,
from 2.0.5.0's real arrivals on 2.0.6.0's code, a bomb with a monster in its predicted catch, then a swing that spoils
it, a WAIT, or a MOVE away:

- **The total was clearly negative:** swing minus wait −0.38 to −1.38. The sword's own hit on the target is held and
  pays 0.
- **A target inside the box at the swing was charged on the swing step:** −0.86 to −1.33.
- **A target still walking into the box was not:** the swing step read about 0, or +0.54 at full hearts in 2x1e
  (`reward-beam-hit`). Its −1.0 came at the settlement, 2-5 steps later.
- **Those spoils were most of the earliest spoiling swings:** 2x1e 52 of 57, 5x05 55 of 61, 3x59 39 of 66, 7x1b 12
  of 46.

The charge now lands on the swing step in both cases. On the same arrivals the swing branch's total over the bomb's
life is the same as with the box (230 of 230 plays); only the step moves. The swing step alone, swing minus wait, on a
target outside the box (full hearts / half): 2x1e −0.45 / −0.97, 7x1b −0.89 / −1.02, 5x05 −0.68 / −0.99, 3x59 −0.97 /
−1.10; with the box +0.55 / +0.03, +0.11 / −0.02, +0.12 / −0.03, +0.02 / −0.11 (§8.7 for the cost).

**The miss must be the swing's** (the lead, Dec 20, on the review's finding 1, §15). Without the box, a replay from
the step's end alone (the swing already in it) charged any touched target the bomb missed, its own misses included:
the BOMB step's look-ahead holds Link still, and the game since went another way. Spoil-net's WAIT branch ended
spoiled where its swing branch spoiled a target outside the box in 2x1e 2 of 52, **5x05 17 of 57**, 3x59 1 of 39, 7x1b
0 of 12: in the room that matters most, a third of those swings would be charged for a miss they didn't cause. So two
plays of the bomb judge the swing:

- **With no swing** (`zelda::change::unswung_catches`, the session at the step's start, before its frames): each bomb
  live there (`$12`/`$13`, `bombs::bomb_live`) whose prediction has a target still to judge, played out as the
  look-ahead plays (`blast_victims`: Link still, so the step's frames as a WAIT, facing kept; hearts held full; the
  other weapon slots zeroed, a shot already out included; to the blast's end). Played only where the step can touch a
  target: it swings (SWORD, BEAMS, ARROW; a step played by hand) or a blade, shot or arrow is already out (`$0D`,
  `$0E`, `$12`: the weapons whose touch `Credit::swung` records). It runs before the step rather than replaying the
  step's start after it: a recording is cut back to a restored snapshot, so going back to the start and then forward to
  the end would lose the step's frames.
- **With the swing** (`Change::relook`, after the step's settlement): a touched target the first play catches is
  **spoiled by this step** when it is split (the swing split a Zol or a Vire: the ledger dropped its pending credit,
  the target is gone) or when the bomb played out again from the step's end (`blast_victims` again: the swing's flash
  and shove in the state; nothing when the step ends past the blast) no longer hurts it (damage or kill by this bomb's
  slot). The critic's own definition (a credited target that won't land, not killed first by another weapon), judged
  by the look-ahead instead of by waiting.

A swing that leaves the bomb's catch alone is never charged: a touched target the second play still hits (the swing
came early in the fuse and the flash ends before the blast) or the first play misses (the bomb would have missed it
anyway) is left to the settlement, as before; so is a touch with no first play (a bomb not live at the step's start).

### 8.3 What it charges

The prediction's charged targets (every target a step judged spoiled so far, this one's included) are written
down in the ledger (`Prediction::charged`, a set that only grows) and reported on the step (`Credit::spoiled`: the
prediction's id, its charged targets, and whether it lay in reach of a shut wall). The critic charges, on the swing
step, in `critique_settlement`'s own accumulators (one outcome per name per step, whatever else settles on it),
outside its clamp:

- `penalty-unlanded-credit`: `Price::of` the charged targets (the joint price of that set of entries, `whole` when it
  is every entry), minus what earlier swing steps of the same bomb charged (for one target: its single price; for a
  second target on a later swing: the pair's joint price less the first's);
- `penalty-bomb-spoiled`: on the first charged swing of the bomb, 0.25, or `WALL_BOMB_SPOILED_PENALTY` when the bomb
  lay in reach of a shut wall (`Prediction::wall`; settlement uses "opened it", which a bomb in reach does).

The critic remembers per prediction what it charged early (`GameplayCritic::charged`; cleared with the prices).

### 8.4 The settlement charges only the rest

At the bomb's settlement the critic computes what it charges today, `Price::of` the unlanded targets and the spoil
penalty, and charges that **minus what the swing steps already charged**, under the same names. So a bomb's charge
is today's, moved earlier; no target is charged twice. The rules where the two can differ:

- **A charged target lands after all** (a later play put it back into the blast): the remainder is negative, the
  settlement pays it back; the penalty too if the bomb ends with nothing spoiled. The one refund, for the outcome the
  owner wants; it is a positive value under the penalty's name (the critic builds the outcome itself, as for every
  settlement term; nothing in Python sums these names).
- **A charged target is then killed by another weapon** (killed first): today's settlement charges no penalty for a
  killed-first target, but the swing spoiled the bomb before the kill: the early penalty stands.
- **Cut short** (Link leaves the room or dies before the blast ends): today charges no penalty and takes back what
  is unlanded; the early charges stand and nothing is paid back; the settlement charges only take-back beyond them.
- **The episode ends otherwise** (truncation, a step cap) between the swing and the settlement: the early charge
  stands where today charged nothing.
- These differences reach a touched target anywhere while the bomb is live (until Dec 20, only one inside the box),
  and only one the swing made the bomb miss (§8.2 "The miss must be the swing's").
- **The shaping dial** moving between the swing step and the settlement (prices are stored over the scale and each
  step applies its own) splits the charge at two scales.

### 8.5 Wall bombs, the 10th kill, `bomb_weapon` rooms

- **Wall bombs:** the wall's pay (`reward-opened-bomb-wall`) comes on the step the door opens and is never part of
  a prediction's price, so a swing step cannot touch it. A spoiled wall bomb costs its spoiled targets' predicted
  credit (their hits and their `reward.wall_bomb_kill`, both in the price) and the wall's reduced penalty, as today:
  it still nets positive with the wall (+0.31, `the_walls_bomb_never_ends_negative_and_its_kill_term_is_taken_back`).
- **The 10th-kill bomb** (`next_kill_arms`): `reward-armed-bomb-drop` is paid on the step the real 10th kill happens
  (`Change::armed_bomb_drop`, from RAM), never from a prediction, so it is not in the price; a spoiled 10th-kill bomb
  charges its targets' credit and the penalty like any bomb, and its drop is simply not armed by the bomb. A swing
  that kills the target first is no spoil (killed first), as today.
- **`bomb_weapon` rooms** (Dodongo 2x0e, Manhandla 3x4d): the rule is generic. Manhandla's hands are priced by their
  kills (`reward-manhandla-hand`), which the take-back covers; Dodongo takes no blast damage (mask `$FF`), so a swing
  on him is never on a pending blast target.

### 8.6 Beams and arrows

A shot touches its target on the step it flies into it (`Credit::swung` is the touch's step): the charge is that
step's, usually the firing step or the next. A beam whose own look-ahead already credits the target is held for the
bomb (`Change::predict` caps it by what the bomb promised), and charged as above when it touches; the beam's own
price, made on its firing step, is unchanged.

### 8.7 Cost

Two plays of a bomb, under `LookAhead::All` alone, each at most `$30 + $18` = 72 frames, no `GameView`, no render
(`blast_victims` reads RAM):

- **The play with no swing** (`unswung_catches`), on every step that starts with a bomb live and a target of its to
  judge and that swings or has a blade, shot or arrow out, whether or not it touches anything.
- **The relook** (`Change::relook`), on a step that touched a pending target the first play catches.

Measured on spoil-net (Dec 20, release module, one process; a swing step on a target outside the box / inside it):
with the box 12.5 / 26.1 ms, without it (relook alone) 21.8 / 23.3 ms, with the play with no swing 34.0 / 41.9 ms.
The relook is about 9 ms, the play with no swing 12-19 ms (more frames: from the step's start); an ordinary step
2.8-3.0 ms.

How often (the teachers' arrivals, `bombsplit.py` and `freq.py` in `~/zelda/research/spoil-net/`): the gen7 Goriya
teacher (5392 arrivals, 241,057 steps) swung 851 times in the fuse of a bomb with a predicted target, 0.35% of its
steps; the gen5 Darknut teacher (5400 arrivals, 291,644 steps) 2617 times, 0.90%. Steps with a shot already out
raise the plays with no swing to at most 1.0% and 2.3% of steps (scaled by the steps with a bomb live that start with
a blade, shot or arrow out, an upper bound: it counts bombs with no predicted target too). So per training step, on
average:

| | play with no swing | relook | per step | of an ordinary step |
|---|---:|---:|---:|---:|
| Goriya | 0.05-0.14 ms | ≤ 0.03 ms | 0.08-0.17 ms | 3-6% |
| Darknut | 0.13-0.33 ms | ≤ 0.08 ms | 0.21-0.41 ms | 7-14% |

Of the env's step (2.8-3.0 ms); a training's iteration also spends the network's time. Every other step costs
nothing new.

## 9. The demonstrations

**The converter** (`triforce.visit_index demos`) replays every visit's recorded actions through today's env
(`play_recorded`) and writes the env's observations (`demos.demo_arrays`): it writes schema 14 rows as it stands, no
width assumed anywhere (`demos.load_demos` checks the action schema and the key set; `lab.recipe.check_demos` refuses
a file whose shapes are not the network's).

**The rewrite** (`triforce.demo_rewrite finish`) builds the corpus from the base demos, replacing the rewritten
route steps' files with the scan's rows (`scan/rows`) of the visits without a defect and the rewalk's rows
(`rewalk/rows`) of the fixed ones: rows stored at schema 13. Its checks (parity of the scan's rows with the base's,
the recheck's rows equal to the stored) compare every array, so at schema 14 it refuses.

**`finish --rerender --as NAME`** (new): the corpus under today's observation, every visit's actions kept:

- refused unless the base's files hold today's observation widths (`OBS_SPEC`);
- the recheck replays each fixed visit from its entry state with its stored actions (`replay_rows`: the visit
  criteria and the three defects judged again) and keeps the replay's rows; the stored rows must agree on `actions`
  and `mask` (the choices, and what was allowed), not on `obs/*`;
- parity compares the scan's `actions` and `mask` with the base's;
- a rewritten step's file is the base's own rows of its visits without a defect (the base is the converter's run
  under today's observation, its file the scan's visits in the same order, which parity proves), cut by the scan's
  row counts, with the fixed visits' replayed rows in their places;
- the corpus is written and installed under `NAME` (the work folder's name stays the rewrite's), its manifest
  recording the observation schema and the source corpus.

**The plan** (no run here):

1. **One route step first** (minutes): `python -m triforce.visit_index demos SAMPLE --out DIR1 --only 3_59n` and
   `demos-merge`, then `finish --rerender --parity-only --base DIR1`: the scan's `actions` and `mask` against the
   steps that base holds, nothing written. It proves today's code reproduces the masks the scan stored at 2.0.5.1's
   commit before the long run.
2. `triforce job run ... -- python -m triforce.visit_index demos ~/git/triforce-gen65/target/demo205/full/sample-150.jsonl
   --out DIR --part I/2 --jobs N` for I = 0, 1, then `demos-merge`: the base, `261219-mined14` (the sample
   `261218-mined12` was built from; 2 parts, 1 h 52 min wall then, 13,224 part-seconds).
3. `python -m triforce.demo_rewrite finish --name 261218-gen12 --base DIR --rerender --as 261219-gen14 --install`:
   1,788 fixed visits replayed (the original finish took about 5 minutes) and the corpus written.
4. `_generation.yaml`'s `demos:` and `tests/test_inputs.py` `GENERATION_DEMOS` name the new snapshot.

About **2 h 15 min** of wall time on two parts of the base, most of it the base.

## 10. Replays

Replays record no observation: a network's META carries its checkpoint's `obs_schema` (`provenance.network_description`),
which says 14 for the new networks. The swing-step charge uses the existing terms `penalty-unlanded-credit` and
`penalty-bomb-spoiled` (REWARDS stream by name). No new target kind, role or network output: **no new META name and
no `REPLAY_VERSION` bump**. `tf replay verify` on `corpus/replays/` must hold (the emulator alone; nothing here
changes the machine).

## 11. Tests

Rust (`crates/env`, `crates/zelda`):

- **Proximity at known distances** (RAM fixtures in `observation.rs`, and the Olive Garden 5x05 from its walked
  state, `demo_aids.rs`' poking): inside the box 1, the box's last pixel 1, 24 px out on one axis 0.5, 48 px 0,
  diagonal (12, 12) 0.5; a Gel's half-width middle; a monster across the screen (bomb X 16, Stalfos X 208) 0; mask
  bit `$08`, a shot, a dying monster, a Dodongo 0; a flashing monster its geometric value; a hidden Red Wizzrobe 0,
  drawn its value, and under `hidden_positions: ram` its value.
- **The parry:** a Darknut facing opposite the bomb's direction reads 0 (E/W and N/S, red and blue); facing the same
  way or across, its geometric value; turning it changes the value at once.
- **No bomb:** the eight block columns and every proximity 0; a bomb in its clouds (`$14`) and a fire read empty.
- **The fuse counts down** (the real game): lay a bomb, WAIT step by step: `bomb_fuse_frames` falls by the step's
  frames / 48, the bomb moves to the blast columns and `bomb_blast_frames` falls by frames / 23, then the block
  empties; `dx`/`dy` are the bomb's offset.
- **Two bombs:** the fusing one in the fuse columns, the blasting one in the blast columns; a monster's proximity the
  larger.
- **The swing-step charge** (the real game, the Olive Garden; every play run beside a `skip_look_ahead` env, the
  machines, observations and frames equal after every step): a swing into the fuse that spoils the bomb is charged
  `penalty-unlanded-credit` + `penalty-bomb-spoiled` on its own step, and the settlement step charges neither; the
  bomb's whole charge equals today's. A Stalfos walking into the box, struck outside it, is charged on the swing step
  the same way, and the same play with a WAIT sees the blast catch it (Dec 20). Synthetic (`tests/critic.rs`): the
  take-back split across two swing steps sums to the joint price; three targets at the clamp spoiled by one swing
  charge `whole`; a charged target that lands
  after all is paid back at settlement; killed first after a charge keeps the penalty; cut short keeps the charge and
  pays nothing back; a swing step that also settles another prediction with unlanded credit emits one outcome a name;
  `clear()` empties the early charges and a settlement removes its entry.
- **A split** by the swing is charged without a relook.
- **A wall bomb** spoiled by a swing: its swing step charges the kill credit and 0.1875; the wall's pay stands.
- **A non-spoiling swing:** a swing early in the fuse whose flash ends before the blast charges nothing, and its
  bomb lands; a red Darknut walking in that parries the swing (no touch) runs no relook and is caught; the relook
  and the play with no swing leave the machine as they found it. `bomb_live`: fuse and blast live, clouds not, two
  bombs each their own.
- **A swing on a target the bomb misses anyway** (Dec 20): a blue Darknut N of the bomb, Link walking N after laying
  it; with a WAIT the blast misses it; struck outside the box by a swing E, nothing on the swing step, the settlement
  charges the bomb, the same as settlement-only play.
- **The Darknut draws:** 3x59 N and 3x5b W draw from the arrivals (`specialist_env.rs`, `tests/test_starts.py`).
- **The schema:** `OBS_SPEC` widths, feature names, the spec fixture, `ported_observation.rs`.

Python: a schema 14 hitnet trains two iterations and plays (`tests/test_hitnet.py`); the converter writes schema 14
rows for a few visits; `finish --rerender` on a toy work folder (`tests/test_demo_rewrite.py`); the parameter pins.

The full suites (`triforce job test python|rust`), and `tf replay verify` on the corpus.

## 12. What could go wrong

- **The network learns to avoid bombs.** The proximity makes a bomb's danger to its own plan visible; the charge
  moves a cost that already existed to an earlier step without making it larger (bar the cases of §8.4). A bomb that
  lands still pays in full on its BOMB step. What changes is that SWORD-in-the-fuse now has a visible, immediate
  price: the spoiling swing step reads about −1.50 in the pinned case (1.25 take-back + 0.25), outside the clamp.
  Watch weapon bombs per visit in the Darknut rooms against 2.0.5.0 (the TeacherCheck's spoiled bombs and swings in
  the fuse).
- **The proximity leaks the future.** It is computed from this frame's RAM alone: positions, facings, the mask, the
  bomb's state and timer, all of which a player sees or counts. It never runs the game forward, never reads a
  flash's end, a monster's next turn or a random byte. The hidden rows are 0 (§2.1). The parry reads the Darknut's
  facing now, not on the blast frame.
- **The charge is wrong.** The relook assumes Link stands still from the swing step on; a later play can change the
  blast's catch either way. The settlement reconciles toward today's total (§8.4), so a wrong early judgement mostly
  moves credit between steps.
- **Cost per step:** the observation's addition is negligible; the relook runs only on training steps whose swing
  touches a pending target (§8.7).
- **The demonstrations.** Their choices were made under schema 13; reconverted, the rows show the bomb they didn't
  see. They were already rewritten to spoil no bomb, so they now teach what the new columns show.

## 13. The design review (fable, Dec 19)

Verdict: ship after fixes; the modelling matches the disassembly (slots, bytes, timing, box, middles, skips, the
parry), no leak found, no double charge in the totals. Its findings and what changed:

| # | Finding | Done |
|---|---|---|
| 1 | The proximity took the game's 8-bit wrapped difference: a monster across the screen read near | Plain integer differences (§2); a far-side test |
| 2 | A second `rewards.add` of a name panics | The early charge goes through `critique_settlement`'s accumulators (§8.3); a test |
| 3 | Refunds under `penalty-*` names on three paths | One refund kept (a charged target that lands after all); killed first and cut short keep the early charge (§8.4) |
| 4 | A split touch should be charged without a relook | Done (§8.2) |
| 5 | A provisional `Settlement` falls into `take_back`'s sum-of-singles branch | `Price::of` the set, `whole` for every entry, used by both (§8.3) |
| 6 | Gate the relook; the cost claim | `LookAhead::All` only, stop at the blast's end, skip charged targets; §8.7 rewritten |
| 7 | "Exactly today's total" fails when the episode ends first | Stated (§8.4) |
| 8 | The shaping dial can move between the steps | Stated (§8.4) |
| 9 | `blast` frames left is beyond decision 3 | Kept, flagged for the owner (top of the document) |
| 10 | The block's columns jumped with two bombs | A fuse block and a blast block (§4) |
| 11 | `blast_left` off by one; Dodongo's mask before its first update; not-tested monsters; Bubbles | (t − 1)/23 (§4); Dodongo 0 by type; stated (§2) |
| 12 | Rerender: parity only after the long run; no schema in the manifest; `--as`; a stale yaml note | One step first (§9); the manifest's schema, the base's widths refused, `--as`; `_staged_kills_off.yaml` fixed |

## 14. The code review (fable, Dec 19)

Verdict: ship after fixes; no double or lost charge, no duplicate-name panic, no leak, the modelling matches the
disassembly, `Price::of` equals the old `take_back` in every case. Its findings and what changed:

| # | Finding | Done |
|---|---|---|
| 1 | The early charge did not test that the bomb was live or the target in its reach (a swing during the clouds on a target the blast missed by itself was charged) | The owner's literal gate, `in_blast_reach` at the step's start (§8.2); a unit test. Dec 20: the box part dropped, the live bomb kept (`bomb_live`; §8.2 "Why not the box") |
| 2 | Nothing proved the relook leaves the machine as it was; no split case | The real-game tests run the training env and a `skip_look_ahead` env in lockstep, the machines, observations and frame counts equal after every step; a Zol the wooden sword splits is charged on its swing step in both (the split leaves the bomb nothing pending, so the ledger settles it there; with another target still pending, `relook` charges the split one outright), and `blast_victims` ignores a split slot's child, as `predict` does |
| 3 | The real-game test never asserted an early swing survives | `lands > 0` (measured: the swing 44 frames before the blast survives, the later five spoil) |
| 4 | The suite is red until the re-conversion | The darknut demos test is a strict `xfail` naming the gate: it flips (and fails as an unexpected pass) once `_generation.yaml` names the schema 14 corpus |
| 5 | `--rerender` cut the base without checking | Each visit's cut must have its row count and the scan's actions; the file's rows must all be used; else refused |
| 6 | Rerender tests missed `base_obs_problem` and a visit rewalked whole | Both tested |
| 7 | `base_obs_problem` checked one file | Every file |
| 8 | Simulated tries (`try_swing`) pay for relooks | Not changed: demo-rewrite tooling only, not the training path |
| 9 | The frame bound in `blast_victims`' doc | Reworded |

Left open (predates this change): a chain's `RewardTrack` restart clears the critic while the ledger may hold a
prediction pending in the room; its settlement (and now its early charge) would find no price.

## 15. The box removed (fable, Dec 20)

The lead's change (§8.2 "Why not the box"), reviewed:

| # | Finding | Done |
|---|---|---|
| 1 | Without the box any touched target the replay misses is charged, the bomb's own misses included; a step starting in the blast's last frames replays nothing and charges every touched target | Fixed (the lead: "fix it properly"): the bomb is also played with no swing from the step's start (`unswung_catches`), and only a target it catches and the swing's play misses is charged (§8.2 "The miss must be the swing's"); a step ending past the blast is judged by the same two plays |
| 2 | The never-charged test didn't show the relook ran | `Play::touched` (the swing took HP): the Darknut struck 44 frames early asserts it; the parried red Darknut asserts no touch |
| 3 | The approaching test had no control | The same play with a WAIT: the blast catches the Stalfos, nothing charged |
| 4 | Garden scenes depend on the monsters' walk | Every scene property asserted (`!inside`, `touched`, `predicted`, `unwrap`) |
| 5 | `bomb_live` built both bombs to read one byte | Reads the state byte; unit test with a fuse and a blast at once |
| 6 | §8.7 and §11 stale | Rewritten |

# The observation for 2.0.2.0 (schema 11)

The owner's rule for inputs (Nov 28, decisions 2026-11-28 "What goes into 2.0.2.0"): *"Give as much info as possible,
but don't cheat. A player doesn't know what the internal values are for where it will turn or teleport. It's
definitely ok to give hints about behavior that a player could learn. [...] the 'could throw now, with an increasing
heat of they could throw but didn't' isn't cheating. [...] you will have to justify what we put into the obs
afterwards."* This is that justification: every new or changed column, what it is, why a player could know it, and the
game code it rests on (`asm:Name` = the routine in `zelda-asm/asm`).

One schema bump for all of it: `OBS_SCHEMA_VERSION` 11, `OLDEST_OBS_SCHEMA` 11 (existing columns change meaning, so
every 2.0.1.x checkpoint, schema 10, is refused by name: `registry.schema_problem`, `tests/test_registry.py`
`test_an_earlier_generations_checkpoint_is_refused`). Schema 12 (2.0.3.0) is §7.

**The working rule.** A value is a *hidden random outcome* when a random byte drew it at some moment and nothing on
the screen shows it until it acts. Such a value is never read. What a player can see (positions, facings, the moment a
monster stops, lands, catches, appears) and what he can learn by watching (fixed timers, fixed periods, the chances of
a random draw) is given, with the counting a human does in his head done for him. The counting needs memory across
frames, which RAM does not keep: **`zelda::watch::Watch`**, one per session machine, sees the RAM after every real
frame (`executor::Machine::step`, the same frames the game runs, movie playback included; look-ahead frames are not
watched), and the observation reads it with the RAM (`GameView::watched`, `GameView::watch`). A load (`Session::load`,
a savestate loaded or the console reset under a live game) forgets it; an in-memory snapshot carries it
(`Session::snapshot`/`restore`, `checkpoint`/`resume`: search trials, `SpecialistEnv::save`/`load`, the explorer's
cells); a state decoded from bytes (`TFZSTATE` files, replay keyframes, a chain's checkpoint) has none, the format holds
the machine only (§6). **Since 2.0.3.0's code (the owner, Dec 3) the state files carry it too**: `TFZSTATE` version 7
saves the watch beside the machine, a load keeps it for a state inside a room and a savestate loaded under a live
game brings its own (docs/architecture.md "State files"); 2.0.2.0's states are version 6 and start as described here.

## 1. Rupees read the purse (`link` `rupees`, `rupees_spare`, `rupees_few`)

**What.** `InvRupees` (`$66D`) + `InvRupeesToAdd` (`$67D`) − `InvRupeesToSubtract` (`$67E`), capped at 255
(`GameView::purse`): what Link holds once a count settles. Before, the columns read `InvRupees`, which climbs or falls
one rupee every second frame while a count runs (asm:Inv_ChangeRupees; 0x0f's 100 rupees take 200 frames).

**Why a player knows it.** He sees the rupee he picked up, the cave's gift, the price he paid; the counter's animation
is cosmetic. The owner: "use the purse in almost every case, except when it truly matters (buying items, arrows)". The
game's own tests of `InvRupees` (a purchase, asm:Arrow_Wield's refusal at 0) are the mask's, not the observation's.

## 2. The shooters (`entity_shooter`, `[12, 5]`, always filled)

The block existed since schema 10 behind `obs.shooter`; it is now always filled (the switch is gone from
`env::config::ObsConfig`, `_generation.yaml`, `lab.recipe.SWITCH_KEYS`), with two columns at its end and the Goriya's and
Aquamentus's timers read as a player knows them. Columns: `loaded`, `throw_time`, `will_throw`, `may_throw` (new),
`heat` (new). `zelda::shooter`.

### The Goriyas (`$05` blue, `$06` red)

The rule (asm:Goriya_Update, asm:Walker_SetInputDirAndTryThrowBoomerang): every frame a Goriya not waiting for its
boomerang throws when its ObjTimer (`$28`) is 0, it "wants to shoot" (set at each grid point when the longer axis to the
chase target is under `$51` px), no clock, no stun, a free slot and fewer than 4 counted shots; a red one besides only
on a frame whose `Random,X` is `$23` or `$77`. The test runs **every frame**, not only on grid points. The catch sets the
timer to `$30`, `$50` or `$70` by the boomerang slot's `Random,X` below `$30`, below `$70`, else
(asm:Boomerang_UpdateSlowAndReturn@MonsterCatches): 48, 64 and 144 chances in 256. The spawn cloud leaves 6
(asm:Obj_AnimateMetastate).

**Audit of schema 10's columns.** `loaded` (live, boomerang home, not stunned, no clock) is all seen: kept.
`throw_time` and `will_throw` read ObjTimer, **the catch's random draw**: a player sees the catch but not which of
48/80/112 frames it drew. Replaced. A red Goriya's `will_throw` never read the roll itself (it was a fair byte's chance
over the frames the rest of the rule allowed): kept in spirit, now with the register's own chance (below).

**What replaces the draw.** The watch counts the frames since the catch (or since the cloud ended: timer 6, seen) and,
for each of the three timers the catch could have drawn, the frames in a row the Goriya could have thrown under it
(`watch::goriya_able`: every condition but the timer and the roll, as the frame left them) and the chance it would have
thrown in none of those frames. Each timer is weighed by its chance times that no-throw chance:

- a **blue** Goriya throws on the first frame it may (no roll), so a timer under which it could have thrown and did not
  is ruled out: after 48 able frames without a throw it is not `$30`, after 80 not `$50`. This is exactly what a player
  who counts frames since the catch knows ("it would have thrown by now if it were the short wait");
- a **red** one's no-throw chance under a timer is the register's chance of no pass over each such run
  (`Gate::survival`, below).

`throw_time`, `will_throw` and `may_throw` are their expectation over the weighed timers (`shooter::goriya`, each timer
walked through the unchanged rule `shooter::goriya_rule`). Were every timer ruled out (the watch missed the event:
it started mid-room), the timer reads as run out.

**"Wants to shoot" (`$412`) is not read either.** A Goriya sets it at each grid point when the longer axis to the chase
target is under `$51` px, and faces the target then (asm:Goriya_Update): a turn seen there shows it set; a grid point
passed facing as before leaves it set only if the target lay that way within reach, which hangs on the chase target,
itself hidden (§5). The watch keeps a chance per slot (`watch::Slot::wish`): 1 after a turn seen at a grid point, 0
after its throw (asm:Shooter_ShootIfWanted clears it) and at its spawn (room entry zeroes `$0300-$051F`,
asm:Room_EnterCommon), and after a grid point passed facing as before the belief's chance that the target lay that way
within `$51` (`watch::decide`). `goriya_rule` takes the expectation over it. A blue one throws on the first frame it
may, so each able frame it does not throw weighs the catch's timers and the wish together (`watch::goriya_frame`: a
timer out keeps 1 − the wish of its weight; the wish keeps the chance it was clear or no timer still possible was out
yet): a wish seen set rules a timer out at once, as before, and one in doubt is shown clear as the frames pass. A red
one's run counts a frame able when its wish is more likely set than not.

| Column | Value | Why a player could know it |
|---|---|---|
| `loaded` | live, boomerang home, not stunned, no clock | all on screen |
| `throw_time` | expected 1 − (frames to ObjTimer 0) / 112 over the weighed timers | the catch is seen; the three waits and their odds are learnable; the count since is what he counts |
| `will_throw` | expected chance of a throw in the next 16 frames | as above; the grid-point rule (`$51` px on the longer axis) and the room's free slots are seen |
| `may_throw` | the chance every condition but a red one's roll holds on the next frame | as above: for a blue one 1 once every shorter wait is ruled out |
| `heat` | red only: expected 1 − `Gate::RedGoriya.survival(run)` over the weighed timers, `run` = the frames in a row it could have thrown and did not; 0 on a throw (it waits) and when it stops being able | the owner's "could throw now, with an increasing heat of they could throw but didn't": a count of frames a watcher sees it hold its boomerang while in reach |

**The heat, and "up to a certain limit, right?"** The owner asked whether the red Goriya's throw is forced after some
limit. There is no forced throw in the code: only `Random,X` = `$23`/`$77` on each eligible frame
(asm:Walker_SetInputDirAndTryThrowBoomerang). But `Random,X` is byte X of the game's 13-byte shift register
(`$18-$24`, asm:Nmi_Isr@ScrambleRandom; `zelda::rng`), which steps one bit a frame along a single cycle of 32,767
states. Byte X is byte 1 eight frames later per slot, so **every slot reads the same bit stream and has the same runs**
(computed for every slot 1-11 over the whole cycle: identical). Over the cycle `$23`/`$77` comes 256 times and **never
more than 905 frames apart: a red Goriya able to throw on 905 frames in a row has thrown** (the longest run without a
pass is 904 frames, from one phase of the cycle only). So yes, there is a limit, and it is the register's, not the
code's. `Gate::survival(n)` is the share of the cycle's phases from which n frames hold no pass (a player does not know
the register's phase: every phase alike); `heat` = 1 − survival, so it **reaches exactly 1.0 at 905** frames and is above
0.99997 from 904. Its first steps are a fair byte's (register / fair 1 − (254/256)^n: 0.118 / 0.118 at 16 frames,
0.401 / 0.395 at 64, 0.638 / 0.634 at 128, 0.866 / 0.866 at 256); later the register's runs part from a fair coin's
(0.987 / 0.991 at 600, 0.997 / 0.998 at 800) and end where a fair coin never does, at 1.0 on frame 905: computed from
the cycle, not approximated. `will_throw` for a red Goriya uses the same table's hazard (the chance the next
able frame passes after a run of n), so it too reaches 1 at the end of the longest run. The heat was checked monotone
while the Goriya stays able (the weighed mixture over the three timers too; `tests/test_obs_shooter.py`).

The red walking shooters' stand gate (`$F8` or more, below) passes 1,024 times in the cycle, never more than 435 frames
apart (longest run without a pass 434).

### The walking shooters (Lynels `$01/$02`, Moblins `$03/$04`, Octoroks `$07-$0A`)

Rule: asm:Shooter_RunShootTimer: with the shoot timer (`$451`) at 0 and "wants to shoot" set (a turn toward the target,
asm:Wanderer_MoveAndTurn, or the Goriya rule for a Lynel) the shooter stands, `$30` frames counted down by its update,
the shot at `$10`. Red types (`$02`, `$04`, `$07`, `$08`) start the stand only on a frame whose `Random,X` is `$F8` or
more.

**Audit.** `will_throw`/`may_throw` are 1 only inside a stand (it stopped: seen; the stand's length is fixed), and
`throw_time` counts the stand: nothing hidden. Kept; "wants to shoot" is no longer read there: a stand starts only with
it set and nothing clears it before the shot (the stand's q-speed is 0, so no grid-point decision runs). **New:** `heat`
for a red one, 1 − `Gate::RedWalker.survival(run)` over the frames in a row it could have started its stand (timer 0,
no invincibility, and the wish as its decisions show it: set after a turn seen at a grid point, which every turn
of a wanderer sets, asm:Wanderer_Return@SetDirTowardTarget; after a grid point passed facing as before, set only
if a homing turn onto its own facing was drawn, `(rate + 1) / 256` with the target within 8 px on an axis under the
belief, counted when more likely than not), and did not; 0 in the stand. A blue one starts at once (no heat).
`watch::tests::a_red_walkers_heat_does_not_read_its_wish_byte`: two games alike but for `$412` read the same.

### Zora, Aquamentus, Gohma, the red Wizzrobe

- **Zora** (`$11`): its states' timers are fixed (asm:Burrower_StateTimes: mound `$20`, surfacing `$0F`, the fireball
  on the third surfaced frame, asm:Zora_Update), from the mound's appearance, seen. Kept.
- **Aquamentus** (`$3D`): the volley reloads ObjTimer with `Random,X OR $70` (`$70-$7F` or `$F0-$FF`, 32 alike,
  asm:Aquamentus_Shoot): **a hidden draw**. But the mouth is drawn open while the timer is below `$20`
  (asm:Aquamentus_Draw): the last 32 frames before a volley are seen. `will_throw` and `may_throw` (16 frames ahead)
  fall inside that seen window: kept. `throw_time` now reads the timer only with the mouth open or from the spawn cloud
  (6, seen); with the mouth shut it is the expectation over the reloads still possible after the frames since the last
  volley (the watch's), each alike.
- **Gohma** (`$33/$34`): a fireball every `$41` = 65 frames from its init on entering the room
  (asm:Gohma_Update@ShootAnimateCollide, asm:Gohma_Init): a fixed beat a player learns. Kept.
- **Red Wizzrobe** (`$24`): its cycle counts ObjState down from its appearance (seen) and shoots at `$B0`
  (asm:Wizzrobe_Red_State2Solid): fixed. Kept.

## 3. The blue Wizzrobe (`entity_wizzrobe`, `[12, 16]`, new key)

`zelda::wizzrobe::blue`, `env::observation::wizzrobe_block`; the hitnet token group `wizzrobe` (the generation's
network reads it, `triforce/groups.yaml`). A row only for a live blue Wizzrobe (`$23`); everything else 0. Its rule
(zelda-asm enemies.md "Wizzrobe"):

- **Walking phase**: ObjTimer = `Random,X OR $70` (asm:Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer), set when
  it lands from a teleport or gives one up; it steps a pixel on even frames while the timer reads `$10` or more
  (asm:Wizzrobe_Blue_WalkEveryOtherFrame), stands 14 frames (`$0F-$02`), and at 1 tries a teleport
  (asm:Wizzrobe_Blue_WalkOrTeleport). **The drawn length is hidden** (short ~97-112 or long ~225-240 walking frames,
  even odds, 16 values each).
- **Teleport**: one of four diagonals `$20` px away on both axes by `Random,X AND 3` (**hidden**), taken only if the tile
  at the target is walkable, else another walking phase (asm:Wizzrobe_Blue_ChooseTeleportTarget); `$20` frames at a
  pixel a frame per axis, flickering (asm:Wizzrobe_Blue_BeginTeleporting); walking into a block or water tile teleports
  `$20` px straight on (asm:Wizzrobe_Blue_MoveAndCheckTile).
- **Turn toward Link** every `$40` walking steps (128 walking frames) of `Wizzrobe_ObjBlueTurnCounter` (`$412`), on the
  axis bit 6 says (alternating), each teleport flipping it (asm:Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded,
  asm:Wizzrobe_Blue_TurnTowardLink): **no random byte**, a fixed period; the new direction from Link's position then.

**The balance.** Not given: the walking phase's drawn length, the teleport's drawn diagonal, the turn counter before a
turn was seen. Given: what a watcher sees and the regularities he can learn.

| Columns | Value | Why a player could know it |
|---|---|---|
| `blue` | 1 | it is there |
| `walking`, `standing`, `teleporting` | its phase (timer `$10`+, `$02-$0F`, 0 with distance left) | it walks, stops, or flickers along a diagonal |
| `walked` | frames since its walking phase began / 256 | the phase starts at a landing or when it stood and walked on: seen; counting is what a watcher does |
| `stop_soon` | while walking, the chance its stand begins within 16 frames over the 32 lengths still possible after `walked` (`wizzrobe::stop_chance`) | the two kinds of walk ("about 2 or about 4 seconds") are learnable; the draw is not read: two rooms differing only in it read alike (unit test) |
| `try_time` | while standing, frames to the teleport try / 14 | the stand's start is seen and its length fixed |
| `land_NW`, `land_NE`, `land_SW`, `land_SE` | that diagonal's target tile walkable, by the game's own test (asm:Wizzrobe_GetCollidableTileForDir at the target) | the tiles are on screen; each diagonal is drawn 1 in 4, an unwalkable one means it walks on |
| `land_dx`, `land_dy` | while teleporting, its landing corner (the distance walked on, then squared, asm:Wizzrobe_Blue_AlignWithNearestSquare) minus Link's / 128 | it moves in a straight line from a seen start for a fixed `$20` frames |
| `turn_known` | the watch saw a turn of its step counter change its facing mid-walk | from then on a watcher who counts its steps knows the period's phase |
| `turn_time` | with `turn_known`, walking frames to its next turn / 128 | the period is fixed (64 steps, a step on even frames) and its phase seen |
| `turn_vertical` | with `turn_known`, that turn's axis (bit 6 there; a teleport first flips it) | the axes alternate and every teleport flips them: seen |

`turn_known` is the hinge: before a turn is seen the counter's phase is the game's internal value (the owner: "A player
doesn't know what the internal values are for where it will turn"); after one, the phase is what a counting watcher
knows, so the counter's bits are read only then. The landing's own turn (toward Link on landing) needs no column: Link's
position and the landing are given. A wall met mid-teleport (a reversal) is not walked: the landing is where the
teleport would end without one.

## 4. The knockback's landing (`link` `shove_land_dx`, `shove_land_dy`, `shove_frames`)

**What.** While Link's shove runs (`ObjShoveDir` `$C0` set): where it leaves him minus where he is, / 32 per axis, and
the frames until it is over / 10 (`GameView::link_shove_landing`, the walk `GameView::link_shove` always did, now with
the landing). The walk is asm:Shove_MovePixels': `ObjShoveDistance` (`$D3`, `$20` from asm:Shove_Begin) pixels at 4 a
frame, one at a time; on a grid point he is snapped to it and the shove stops if the tile ahead is unwalkable; it stops at
a room bound, and shoved up under a person's line while his Y is below `$8E`. The frames: the first (bit 7 set) only
validates it (asm:Shove_Update, turning one across his facing axis off the grid to the opposite of his facing), then 4
pixels a frame, then, unless a wall or bound stopped it within a frame's 4 pixels, one frame more that clears it (no
pixel left, or the first pixel blocked). The mask during a shove is unchanged (decisions 2026-11-28: "today's mask
stays").

**Why a player knows it.** He sees the hit, the direction he is thrown and the wall behind him; the distance is fixed.
Test: `observation::tests::the_shove_landing_is_cut_at_a_wall` (mid-room, the full `$20`; 8 px from a wall on the
shove's first frame, cut at the grid point there; against the wall, nothing left).

## 5. The other hidden-value inputs: audited and replaced

The audit found more inputs that read a hidden draw. r41-int is a fresh generation (every older schema is refused), so
each now gives its fair version, from the same watch:

- **The chase target** (`chase` `other`, `target_dx`, `target_dy`, `flip_time`; `entity_chase` `toward*`, `chance`,
  `reverse`; a Goriya's `will_throw`/`may_throw` and its wish; a red walker's wish). The game: while
  `IsChasingOtherTarget` (`$60`) is 0 the target (`ChaseTargetX/Y`, `$61/$62`) is Link's corner, copied every frame;
  each world update that finds `ChaseLongTimer` (`$4A`) at 0 reloads it with `Random+1 AND 7` and toggles the flag; on
  0 -> 1 the target becomes Link's corner mirrored (X EOR $FF, Y EOR $FF) unless the food moved it first, and stays
  until the flag returns to 0 (asm:Mode5Play_UpdateWorld@CheckChaseTarget, the only code that writes `$4A`/`$60`); the
  timer ticks on the frames LongTimerCycle (`$26`) wraps (asm:Nmi_Isr@UpdateTimers); food on the ground in a room
  whose first monster it attracts is the target every frame (asm:Boomerang_UpdateOrFood@CheckMonsterType). **Nothing
  on screen shows a toggle** until a monster decides at a grid point: schema 9-10 read `$60-$62` and `$4A`, the drawn
  timer and its hidden expiry. **Now** (`zelda::belief::Belief`, in the watch): a weight for every (flag, timer) a
  player cannot rule out, and for flag 1 the point of the flip it came from. Each frame runs the game's own process on
  it: a tick (`$26` wrapped: the game's clock, a fixed count from power on, not a draw) moves every timer down, each
  world update flips the weight at timer 0 to the other flag split over the 8 reloads alike (but a flip on the frame
  right after a reload of 0 reloads 0 or 4 alike: the register shifts one bit a frame, asm:Nmi_Isr@ScrambleRandom, so
  `Random+1`'s low bits are the frame before's bits 1-3, two of them 0; the golden `d3first` replay's 2,903 flips drew
  0 and 4 about twice as often as each other value, 571 and 605 against 273-309, for that reason), a flip to 1 takes
  the mirror of Link's corner (or the food) as it stands on that frame. Each decision a player sees weighs it
  (`watch::decide`): a monster under the wanderer rule or the Goriya rule (`chase::rule`) arriving at a grid point,
  turning or keeping its facing, weighs every target by the chance its rule gives what it did there (a wanderer:
  `(rate + 1) / 256` homing when the target is within 8 px on an axis, else the perpendicular turn toward it if its
  turn timer is out, with the watch's chance of that, else its facing kept; asm:Wanderer_MoveAndTurn; the Goriya rule:
  toward the target along the longer axis when under `$51`, else kept; asm:Goriya_Update), each target keeping at
  least 2% of its weight (a decision read wrongly, a turn the rules do not model, must not settle the flag for good);
  a decision no target explains changes nothing. The columns: `other` the chance of flag 1; `target_dx/dy` the target
  the belief favours
  (Link, the food, or the flip's point with the most weight; Link on a tie) minus Link; `target_belief` (new, the
  last column) that target's weight; `flip_time` the expected frames to the next toggle over the belief, / 70. Every
  reader downstream takes the same favoured target: `entity_chase` (`chase::turn_toward`), a Goriya's rule
  (`shooter::goriya_rule`), and through the wishes the watch keeps (§2) the heat and the threat lane. The flips no
  monster shows are a player's guess, as they are a player's: with no decision seen the belief drifts back to even
  odds within about 70 frames. `crates/env/tests/chase.rs` (a turn only flag 0 explains, one only flag 1 explains,
  the flag's bytes changed alike), `zelda::belief` and `zelda::watch` tests; calibration below (§6).
- **`entity_chase` `timer_turn`** (schema 9). A wanderer reloads `Wanderer_ObjTurnTimer` (`$478`) with `Random,X`
  (0-255 frames) at every turn it takes at a grid point and counts it down once an update of its own; with it at 0 a
  grid point without the homing turn turns it perpendicular (asm:Wanderer_Return@TurnIfTime). Schema 9-10 read the
  drawn timer. **Now** (`zelda::chase::timer_turn_chance`): the watch sees each turn and counts the updates since,
  and remembers the last grid point it passed without turning (its timer was not out there); the column is the share
  of the reloads still possible that are out by the next grid point. What counts: an update that counts the timer
  down (none in the spawn cloud; for the types asm:Wanderer_Update runs, Darknuts, Gibdo, Stalfos, Like-Like, Vire,
  Bubbles, Ghini, none while shoved, stunned or under the clock: that routine returns first; the Moblins, Octoroks
  and the blue Leever enter asm:Wanderer_MoveAndTurn directly, which counts first). What is a turn: a facing changed on
  the frame it arrives at a grid point, or on a later frame there when the way it faced was open; a facing changed
  where the way was blocked is the tile test's (asm:Walker_CheckTileCollision runs only on a frame that starts on a
  grid point and turns a blocked monster without a reload: `watch::blocked`, the room's bounds and the tile ahead read
  from PRG-RAM as asm:Tile_GetAheadOfObj reads them) and counts as nothing (so does one the watch has no tiles for).
  A monster spawned since the room was entered starts with the timer at 0 (asm:Room_EnterCommon zeroes
  `$0300-$051F`; 829 of 829 spawns on the golden replays read 0): its first decision reloads it whatever it does, so
  the column reads 1 until then. A grid point passed facing as before where the homing turn onto its own facing is more
  likely than not under the belief (the target in line ahead) is read as a reload too; otherwise as a grid point
  passed without one. Calibration in §6.
- **Schema 6 `phase_time`** (entity 38) of a **blue Wizzrobe** read ObjTimer while it walks: the walking phase's drawn
  length. **Now 0 while it walks** (dropped: `entity_wizzrobe`'s `walked` and `stop_soon` are its fair version, no
  duplicate); its stand (14 frames) and its teleport (`$20`) run from a start that is seen and keep their frames. One
  spawned since the room was entered has its step counter at 0 (asm:Room_EnterCommon zeroes `$0412`; 89 of 89 spawns
  on the golden replays read 0): `entity_wizzrobe` `turn_known` from its first frame, as a player counting its steps.
- **Schema 6 `phase_time` of Gohma with its eye closed** read `Gohma_ObjNextOpenEyeCounter` (`$42C`), reloaded with
  `$C0 OR Random,X` when an opening begins and counted down every second frame (asm:Gohma_Update@DecNextOpenEyeCounter:
  openings 384 to 510 frames apart): a drawn wait the lead's list missed. **Now**
  (`zelda::object_rules::gohma_next_open`): the watch counts the updates since its eye last began to open (seen); the
  column is the expected frames to the next opening over the 64 reloads still to run out. With the eye open it reads
  the `$80`-frame opening's frames left, seen. One spawned since the room was entered has the counter at 0 (room entry
  zeroes `$042C`, asm:Room_EnterCommon) and opens on its first update: the watch reads it as past every reload (0).
- **`entity_threat` `lane_wait`, `lane_soon`** (schema 8, `zelda::threat::lane`) read a Goriya's ObjTimer, the catch's
  draw, and its "wants to shoot": now the expectation over the weighed catch timers (`shooter::goriya_timer`) and over
  the wish the watch keeps (§2). The walking shooters' lane reads their stand (seen): kept.
- **Hidden positions** (`obs.hidden_positions`, schema 6): the default was `ram`, the position the game keeps for a Red
  Wizzrobe between appearances and Ganon while invisible, which nothing on screen shows. **Now `last_seen`** by
  default (`env::config::ObsConfig`, `ObservationBuilder`: where it was last drawn in the room, its velocity 0 while
  hidden), for every family (Ganon's `specialists/ganon.yaml` named the question open); `ram` stays a value a task may
  name.
- **`history` `duration_0..3`** (renamed from `duration_4`, `_8`, `_16`, `_32`): the duration head's slot of the last
  action, by index; a slot's length depends on the action kind (2.0.2.0's action schema gives WAIT and MOVE different
  lengths).

Read no draw (kept): `entity_chase` `chance` and the red Goriya's lane wait (128 frames) are chances, never the byte;
`entity_contact`, `entity_rel`, `entity_threat` `soon_*`/`near_*` are positions, velocities and the touch rule;
`room_state` `wallmaster_cooldown` is ObjTimer of slot 1, loaded `$60` per hand (asm:Wallmaster_Update), fixed; the other
rows of `phase_time` (the red Wizzrobe's cycle, Ganon's hit flash and brown phase, Gohma's open eye) run from seen
starts with fixed lengths.

**The red Goriya's heat and `will_throw` never read the register.** `Gate::survival` and `Gate::hazard` are tables
computed once over the register's whole cycle from its reset seed (`zelda::rng::natural`, `rng::step`): the share of
the cycle's 32,767 phases, all alike, from which a run of n frames holds no pass. Nothing in `zelda::shooter` or
`zelda::watch` reads `$18-$24`: the columns are functions of the frames the Goriya could have thrown (the watch) and
those tables only. `shooter::tests::a_red_goriyas_heat_and_will_throw_never_read_the_register` plays two games alike
but for the register (one with the Goriya's byte at `$23`, a throw, on every frame; one running the real cycle) for
400 frames: the watch and every column are equal on every frame.

## 6. What the watch does not see, and the tests

- **Where the watch starts.** It counts from its first frame as if each event had just happened (a Goriya just caught,
  Aquamentus's volley just come) and holds the chase target at its resting odds; a monster first seen on that frame is
  not "spawned" (nothing known of its turn timer, its wish at even odds). The start states are pre-entry states, so a
  training episode loaded from one watches every monster from its spawn. Mid-room starts do occur: the backward
  curriculum's per-decision states (`env::explore`) when a track is trained on, `ChainEnv::start_from_checkpoint` (a
  replay keyframe), a `SpecialistEnv::restore` of a decoded state. An in-memory snapshot carries the watch
  (`SessionSnapshot::watch`: `Session::snapshot`/`restore`, the pre-entry captures, the pool's snapshots); bytes do
  not: `TFZSTATE` holds the machine only (adding the watch is a format version, which stales every state), so those
  starts begin unwatched. (The format version came with 2.0.3.0's code, the owner, Dec 3: "The observation's per-frame
  memory is saved in state files (a format bump; every state is re-walked for the new route anyway)". `TFZSTATE` 7
  holds the watch beside the machine and still reads version 6, so no state went stale: these three starts keep
  their watch once their states are saved by that code, and a door state starts unwatched as before;
  docs/architecture.md "State files".)
- **The decisions read.** A slot starts afresh on a new object type and on a spawn cloud beginning (metastate 1 from
  0: asm:Obj_SetTypeAndClear; the same type in the next room's slot, which the room's entry cleared, read as a
  spawn). A monster's own update, and so its decision, runs only from the frame after its cloud ends
  (asm:Obj_AnimateMetastate runs instead until then). A facing changed while its input direction was 0 (its first
  update after the init: asm:Walker_CheckTileCollision's alternate direction search turns it whatever the tiles) is
  read as a blocked monster's turn. On the golden `d3first` replay these three brought a blue Goriya's "sure" frames
  that did not throw from 338 to none.
- **The frames counted are the game's.** A lag frame (the frame counter unmoved: the NMI did not run) changes nothing;
  the frames after a pause or the item submenu tick no timer (asm:Nmi_Isr@UpdateTimers). The world update (the
  monsters, the chase target) is decided per cause, as asm:Mode5Play_Update reads them: it runs when the flute timer
  reads 0 after the NMI's tick (the frame the flute is played runs, its tune's frames do not), when the room was not
  brightening as the frame began (the frame a candle starts it runs), when no pause is set as the update reads it (the
  unpause frame runs, the pause frame does not), with the submenu closed before and after (Start opens it instead), and
  in a play mode not being left (`GameMode` 5, 9, `$A`-`$C`, `IsUpdatingMode` set).
- `goriya_able` reads the frame's end; the room for a shot must hold at the frame before's end and this one's (a slot
  freed, or a counted shot ended, later in the frame than the Goriya's own update does not count for it). A stun
  landed after the Goriya's update reads as unable for that frame (the cautious side: no timer ruled out wrongly).
  `tests/test_obs_shooter.py` measures what is left on the golden replay (at most 10 excused frames).
- Tests on constructed RAM: `zelda::shooter` (the gates' longest runs 904/434; a blue Goriya's drawn timer not read,
  each wait ruled out in turn; a red Goriya's heat rising from the 48th frame, 1.0 past 905, 0 on the throw, 0 when it
  stops being able; a red walker's heat; Aquamentus's reload not read until the mouth opens), `zelda::watch` (the
  freeze edges per cause, turns and grid points passed, a stunned, shoved or clocked wanderer not counting, a blocked
  turn not a reload, the timer out from a spawn, the chase target learned from a decision and the flag's bytes not
  read, a red walker's heat alike whatever `$412` holds), `zelda::belief` (the flips run forward; a decision settles
  the flag; food), `zelda::wizzrobe` (stop chances, the drawn timer not read, landings and their tile test, the turn
  known once seen or from a spawn), `crates/env/tests/shooter.rs` (the blocks through a fed watch, the wish from a turn
  seen), `crates/env/tests/chase.rs` (the belief through decisions, `$4A`/`$60-$62` not read; `timer_turn` whatever
  `$478` holds), `env::observation::tests` (the purse during a count, the shove cut at a wall). Through the session
  (`crates/env/tests/watch_session.rs`): the env's watch equals a watch fed every real frame since the load (a frame
  sink) and its chase, shooter and Wizzrobe blocks read alike, over 150 decisions in a Goriya room; a save/load and a
  trial mid-room leave the next observation bit-identical; a restore takes the snapshot's watch, none from bytes, and
  a reset of the watch forgets it. Against recorded games (`tests/test_obs_shooter.py`, golden `d3first` and
  `d2first`): no Goriya throws where the rule said it could not; a blue one always throws where it said it surely would;
  its doubtful frames' throws match their chances; a red one throws about 2 in 256 of its sure frames; its heat never
  falls while it stays able; every other shooter's shot on the frame before and through the 16 frames before as before;
  a blue Wizzrobe's stands, turns and landings as its row said.

**Calibration** (`tests/test_obs_belief.py`, a watch fed every frame of the golden replays with the room's tiles,
against what the game did next; d3first / d2first):

- **The chase flag.** On ~84,000 world frames each, the belief's chance of flag 1 against the flag, by tenths: 0.03 /
  0.03 said, 0.03 / 0.02 true; 0.16 / 0.16 said, 0.16 / 0.19 true; ... 0.48 / 0.48 said, 0.46 / 0.49 true; 0.97 /
  0.97 said, 0.93 / 0.91 true. Sure (under 1% or over 99%) and wrong on 32 frames of each. About 12% of the frames
  are outside 0.3-0.7: most of the time no decision has shown the flag and the belief sits near even odds, as a
  player's would.
- **`flip_time`.** Over the waits the world ran through (74,000-76,000 frames each), expected frames to the next flip
  24.8 / 24.9 against 23.5 / 23.6 real; by tenth of the prediction 18.3 against 18.0, 24.8 against 23.4, 32.4 against
  30.5. The flips' own law is the game's: 2,532 of the 2,567 gaps between flips in uninterrupted play matched
  `flip_frames` of the reload and the cycle exactly.
- **`timer_turn`.** By tenths of the column (every 8th frame, each wanderer): 0.07 said, 0.13 true; 0.14 said, 0.22
  true; 0.24, 0.27 / 0.25; 0.33, 0.29 / 0.33; the 1.0s (a long count with no reload seen) 0.53 / 0.40 true. The 1.0s
  read high where a reload went unseen (a homing turn onto its own facing judged less likely than not, a decision turn
  the watch cannot tell from a blocked one: the timer is then longer than the count). It reads low early after a
  turn, which is not settled: the watch counts the timer's own steps down exactly (99.6% of the byte's), and the
  reloads seen spread a little low (0-15 on 9% of 865 seen turns against 6% alike), which explains part of it. The test
  bounds it at 0.12 a tenth.
- **Gohma's next opening.** The golden replays kill both Gohmas in their first opening, so a run of 12,000 frames
  in its room (6x1C, Link standing, his hearts kept full): 27 openings, every gap within 384-510 (as
  `$C0 OR Random,X` two frames a step says), the expected wait 160 frames on average against 166 real.

**Cost.** One process, the golden `d3first` replay's first 30,000 frames (load average ~45-60): the watch, with the
belief, takes 0.82 µs a frame against the emulator's 190 µs (0.43%); per decision, `entity_shooter` 0.15 µs and both
chase keys 14 µs (the belief's favoured target, every row against every row), against ~15 emulated frames (~2.9 ms
at that load). Schema 11's first round, without the belief: 0.22 µs against 89.6 µs (0.25%), load ~30-40. The env's
decisions a second (random legal actions, five families) were within the noise of a machine at load 30-50 (r41-int
184 and 165 a second, obs58 167 and 159, interleaved; the same tree swung by half per family between repeats).

## 2.0.3.0 (schema 12)

The owner's rulings (Dec 3) on the audit of what the network is told that a player might not know
(`/home/leculver/zelda/2.0.3.0-scout.md` part (b); "item" below is the audit's number). 2.0.2.0's audit replaced every
timer a random byte drew and the chase flag; this one is about objects a player does not see and counters nothing
shows. With them, the carrier rule (the slot-1 Gibdo or Stalfos, item 6, the owner's Nov 30 ruling: §6 below).
`OBS_SCHEMA_VERSION` 12, `OLDEST_OBS_SCHEMA` 12, one bump for all of it: an entity column is removed and existing
columns change meaning, so every 2.0.2.x checkpoint (schema 11) is refused by name (`registry.schema_problem`,
`tests/test_registry.py` `test_an_earlier_generations_checkpoint_is_refused`) and 2.0.3.0 retrains, as a fresh
generation does; `triforce convert-model` still widens schema 5 only. Built on `hidden65` (Hidden65) and `carrier65`
(Carrier65); nothing was trained or walked for it.

| Block | Column | Schema 11 | Schema 12 |
|---|---|---|---|
| `entity_features` `[12, 40]` | `ringleader` | 1 on the monster in object slot 1 of a ringleader room | removed |
| `entity_features` | `visible` | a Leever or the Zora: 1 only out of the ground | 1 from its mound's first frame to its last |
| `entity_features` | `x`, `y`, `dx`, `dy`, `vx`, `vy` | a Leever, the Zora: RAM's, drawn or not | not drawn: where it was last drawn (nowhere before the first time), velocity 0 |
| `entity_features` | `facing_N/S/W/E` | ObjDir, drawn or not | 0 for a Red Wizzrobe, a Leever, the Zora while not drawn |
| `entity_features` | `weapon_target` | the Zora under the clock: 1 while out | 0 (its update does not run) |
| `entity_contact` `[12, 23]` | `vx`, `vy`, `harms`, the four forecast groups | RAM's velocity from the last-seen place | the same three types while not drawn: 0, 0, 0, no contact, far |
| `entity_threat` `[12, 15]` | `soon_*`, `near_*` | as `entity_contact` | the same: 0 and 1 |
| `entity_threat` | `bomb_carrier` | a monster whose death may drop bombs, the Gibdo in slot 1 left out | the slot-1 Gibdo too, unless the room's treasure was seen on it in this visit (§6) |
| `entity_chase` `[12, 12]` | the row | a Blue Leever's next grid point from RAM, under ground too | no row under ground |
| `chase`, `entity_chase` `timer_turn` | the belief, a Blue Leever's turn memory | weighed by its turns under ground | not weighed by them; its memory starts over at each mound |
| `room_state` `[91]` | `frame_phase_32`, `frame_phase_64` | the frame counter's phase, every room | Ganon's room only; 0 elsewhere |
| `room_state` | `shot_beat_known`, `shot_beat_time` (new, at its end) | | the Blue Wizzrobes' beat since a shot was seen |
| `entity_wizzrobe` | `turn_time` | walking frames to the next turn, odd or even by the frame counter's lowest bit | in 2-frame steps (the next whole step's frames) |
| `entity_contact` | `vx`, `vy`, `harms`, the four forecast groups, under the clock | the RAM velocity and touch rule: frozen monsters "walking at Link" | a monster the clock stops: 0, 0, 0, no contact, far; nothing harms (the clock section below) |
| `entity_threat` | `soon_*`, `near_*`, `lane_*`, under the clock | as `entity_contact`; a frozen Goriya "ready to throw" | 0, 1, no lane |
| `entity_wizzrobe`, entity `phase`, `phase_time` (Blue) | under the clock | walking, standing, teleporting by its running timer; `walked` counting | none of them, 0; `walked` held |
| `grid` | a lying clock's fence in a Wallmaster room | the room's tiles | walls while a Wallmaster is still to come |

Nothing else moves: for an object that is drawn, every column but `bomb_carrier` and `turn_time` reads as in schema
11 outside the clock. Ganon's room reads as in schema 11 altogether (§5 below).

**The clock (2.0.3.0, decisions 2026-12-04, the owner: "Does the movement vectors for enemies still show they are
moving in their direction? That should STOP with the clock, so the agent knows the enemy has paused (this is what a
human would know too)"; `~/zelda/2.0.3.0-clocks.md` §1 option A).** Values only, inside schema 12's bump (no key or
column moves). With `InvClock` (`$66C`) held no touch is tested against Link (asm:Link_CheckMonsterTouch's first
entry), so `zelda::contact::harms_on_touch` is false for every object, and a monster the clock stops
(`zelda::contact::frozen`: below the shots, not Gohma, Manhandla, Gleeok, Patra and its children, Ganon or a blade
trap, whose updates have no clock test) has velocity 0 though its direction and q-speed bytes keep their values: its
`entity_contact` row reads 0, 0, 0, no contact, far, its `entity_threat` row no touch soon, `near_*` 1. No shooter's
lane is ready (`zelda::threat::lane`; as `entity_shooter` already said). A Blue Wizzrobe neither walks, stands nor
teleports (`zelda::wizzrobe::blue`), the watch holds its `walked`, and its entity `phase` and `phase_time` are 0
(`object_rules`), as a Red one's time was. `facing_*` stays (it is what the player sees). The numpy twin
(`scripts/experiments/r36_hit_bench.py`) applies the same rule (`tests/test_obs_v7.py`, `tests/test_obs_threat.py`).
The 7:0x0d fence's grid walls: docs/architecture.md "The clock fence".

**The wavefront's vertical rule (2.0.3.0, Stage85, Dec 7; training-mistakes M28).** Values only, inside schema 12 (the
column's meaning is unchanged; its values are corrected where two rules disagreed). The wavefront's N and S steps
(`zelda::room::Room::can_move`) needed both tiles of the pair walkable on their own, where the mask
(`Room::can_link_move_from`) and the game read the larger tile value with the overworld override: at 0:0x4c's E edge
($DD beside the override $DF, row 9) Link entering on row $75 could step S, yet his tile was off the wavefront, so
`target` was blank (no direction, distance 1) and the PBRS potential missing there. Both now call
`Room::is_vertical_walkable`. The horizontal steps already shared `Room::passable`. Two more differences from the old
wavefront rule: a doorway corridor now passes on either tile of the pair (it needed both), so the wall columns beside
an N or S doorway (14 and 17, rows 0-2 and 18-21) take N/S steps, at the distances they already had sideways; and
`$8D`/`$91` beside a higher-valued ladder-crossing water tile is now blocked (the mask's existing reading). A scan of
every room's ROM layout (overworld with and without its secret, dungeons with doors shut and open, ladder on and off;
Dec 7) found no such narrowing pair anywhere; the widenings are 409 pairs in 77 overworld rooms (an override with the
larger value beside a wall or water: $DD/$DF 191, $D0/$D2 142, $AA/$AC and $AB/$AD 25 each, $9A/$9C 13, $8F/$91 6,
and 7 beside water) and the dungeon doorway columns. Wherever such a pair lies, the wavefront, `target` and the
shaping change with it.

### 1. The ringleader mark is gone (item 3)

The owner: *"we are removing the ringleader mark, that's too much hidden knowledge."*

**What was told.** `entity_features` `ringleader` (schema 6): 1 on the living monster in object slot 1 of a room whose
secret trigger is 2. Once slot 1 is empty the game kills every other monster of the room
(asm:Secret_Trigger2Ringleader); first quest: 2x5E (Red Goriyas), 6x78 (Red Wizzrobes), 7x6A.

**Why a player does not know it.** The monsters of such a room are of one kind and nothing drawn tells which holds
slot 1 (the precedent, Nov 30: the slot-1 Gibdo, "hidden knowledge to the player and should be hidden knowledge to the
agent"). What a veteran does know stays: the room is a ringleader room (`room_state` `trigger_ringleader`), so killing
*some* monster there ends the fight.

**Every reader of "slot 1 of a ringleader room" was looked for.** The column was the only one: `env::observation`
built it and nothing else in `crates/` or `triforce/` read it or computed its condition.

- **Objectives and targets** (`zelda::objectives`): `SecretTrigger::Ringleader` is read once, in
  `COMBAT_SHUTTER_TRIGGERS`: a shut shutter of such a room needs a fight. A FIGHT's targets are every active monster's
  tiles alike (`dungeon_room_objective`), never slot 1's alone, so the `target` block and the replay's TARGETS point at
  the nearest monster, whichever it is. The route crosses its ringleader rooms (6x78 E to N is a MOVE with `drops:
  first`, which means "the wanted drops before the door", not "the first monster"): no monster is a target there at
  all.
- **Rewards, critic, goals, the video and the thoughts overlay**: none names the ringleader. The reward pays each kill
  as the game makes it (the ringleader's death kills the rest: paid as kills when the game counts them).
- **`triforce/convert.py`** listed `ringleader` among schema 6's added columns: taken out.

Tests: `env::observation::tests::no_column_tells_slot_one_in_a_ringleader_room` (two Red Wizzrobes with their slots
exchanged read as the same rows exchanged, in every per-entity block) and, on the walked 6x78,
`crates/env/tests/hidden.rs` `the_ringleader_room_tells_no_slot`: no feature is named for a slot or a ringleader; the
route's objective has no monster target; and with every byte of slots 1 and 3 exchanged in the machine the observation
is the same with rows 1 and 3 exchanged and the objective's targets unchanged.

### 2. A Leever under ground and the Zora before its mound (item 5)

The owner: *"zora too. He gets position when they surface."*

**What was told.** A Leever's and the Zora's RAM position, facing and velocity on every frame; only the Red Wizzrobe and
Ganon were hidden-position types (`zelda::object_rules::HIDDEN_POSITION_TYPES`). What each of them is in the game, read
in the disassembly (asm:Leever_UpdateBlue, asm:Leever_UpdateRed, asm:Zora_Update, asm:Zora_TrySpawn,
asm:Burrower_Update with asm:Burrower_StateTimes and asm:Burrower_StateQSpeeds; all three end their update in
asm:Burrower_AnimateDrawAndCheckCollisions, which draws nothing in ObjState 0 and tests Link and his weapons only when
the monster is out) and walked frame by frame on 0x75 (two Blue Leevers, a Red one, the Zora) and 0x29 (four Red
Leevers), the sprite buffer counted at each object's place:

| Blue Leever `$0F`, ObjState | Frames | Drawn | Moves, pixels a frame | Touch and weapons |
|---|---|---|---|---|
| 0 under ground | 128; its first time (slot + 1) × 16 (asm:Leever_Init) | nothing | 0.125; its first time 0.5 | none |
| 1 mound | 32 | the mound | 0.156 | none |
| 2 half out | 15 | half its body | 0.25 | none |
| 3 out | 255 | its body | 0.5 | tested |
| 4 half out | 16 | half its body | 0.25 | none |
| 5 mound | 96 | the mound | 0.156 | none |

It walks toward the chase target in every state, under ground too (asm:Wanderer_MoveAndTurn, turn rate `$A0`): on 0x75
slot 1's Leever went 15 pixels in its first 32 frames before any mound showed, and 10 during a later dive.

| Red Leever `$10`, ObjState | Frames | Drawn | Moves | Touch and weapons |
|---|---|---|---|---|
| 0 under ground | until `RedLeeverLongTimer` is 0 and fewer than two are out | nothing | no; ObjX/ObjY hold its old place, or a place beside Link it tried that frame and gave up | none |
| 1 mound, 2 half out | 16, 8 | the mound, half its body | no | none |
| 3 out | until a tile or the room's edge stops it | its body | 0.5 | tested |
| 4 half out, 5 mound | 8, 16 | half its body, the mound | no | none |

It surfaces `$28` pixels from Link along his facing (1 time in 4 behind him) and picks the place on the frame its mound
appears: nothing of the *next* place is in RAM before, but RAM's position under ground is no place a player was shown
either, so it is treated as the Blue one.

| Zora `$11` | Frames | Drawn | Touch and weapons |
|---|---|---|---|
| no object | from its dive until asm:Zora_TrySpawn draws a water square (the same frame, or later) | | |
| ObjState 0 | 2: the object made on its square, then its init | nothing | none |
| 1 mound | 32 | the ripple | none |
| 2, 3, 4 out | 15, 34 (its fireball on the third frame of 3), 16 | its body | tested |
| 5 mound | 96 | the ripple | none |

Reaching state 0 again destroys it. It never moves. Under the clock its update does not run at all (asm:Zora_Update):
not drawn, not hit, no harm.

**"Surfaced" is the first frame anything of it is drawn: the mound.** A player has the position from then on, and
keeps it until the mound is gone. `visible` was 1 only where the monster is out (its `active`: state 3, the Zora 2-4),
so it now reads "the game draws it" for these types too, as for every other (`object_rules::burrower_drawn`: ObjState
not 0, the Zora not under the clock; a dying one is its death cloud). `active`, `touch_harms` and `weapon_target` still
say when it is out and can be hit. (Open, for the owner: if "when they surface" means fully out, the Blue Leever would
be shown 47 frames later and hidden 112 frames sooner each cycle, a Red one 24 and 24, the Zora 32 and 96.)

**What the network gets now** (`obs.hidden_positions: last_seen`, the default; the three join the Red Wizzrobe's rule
as it stood): while nothing of it is drawn the row is at the position of its last observation with `visible` not 0 in
this room, `dx`/`dy` from Link now, measured velocity 0 (and on its first visible observation after); before its
first appearance in the room the position columns are 0, the row saying only that it is there (so every Leever on
entering a room, and a Zora made in a slot that was empty the frame before; a Zora made on the frame the last one
dived is shown where that one sank for its two frames). On the mound's first frame the row is at RAM's position.
`ram` remains a value a task may name. 700 frames of 0x75: a Blue Leever was hidden with RAM's position off the shown
one on more than 200 frames, and every Zora for exactly the 2 frames before its mound.

**The watch does not see under ground either** (`zelda::watch::decide`): a Blue Leever is the one hidden type that
decides at grid points by the wanderer rule, and what it does there weighed the belief over the chase target and its
own turn memory (§5 of 2.0.2.0). Under ground, and on the frame its mound shows (a turn from a facing not seen), it
now weighs nothing; its turn timer and wish are as a monster's first seen (`TurnMemory::default()`, wish 0.5) until it
is watched again. `entity_chase` has no row for it under ground (`object_rules::unseen`).

Tests: `zelda::object_rules::tests::burrowers_are_visible_from_the_mound_and_unseen_under_ground` (the state tables,
the clock, a dying one; `unseen` is `visible` 0), `zelda::watch::tests::a_blue_leever_under_ground_decides_unseen`,
and on the walked states `crates/env/tests/hidden.rs`
`a_leever_under_ground_and_the_zora_before_its_mound_are_where_they_were_last_drawn`: on every frame `visible` is 0
exactly in ObjState 0 and a drawn one has a sprite at its place; a hidden row does not move while RAM's position does;
the row is at RAM's position on the first drawn frame, with velocity 0.

### 3. No heading while not drawn (item 2, all but Ganon)

**What was told.** For a hidden-position object the position was `last_seen` since 2.0.2.0, but three things still
came from RAM whatever `visible` said: `facing_N/S/W/E` (ObjDir), `entity_contact` `vx`, `vy` (`zelda::contact::velocity`:
ObjDir and the q-speed) and the touch forecasts built on them (`entity_contact` `contact_*`/`closest_*` and their wall
twins, `entity_threat` `soon_*`/`near_*`: RAM's velocity applied to the last-seen position). For a Blue Leever that is
where it is walking under ground; for a Red Wizzrobe the facing it will appear with, a frame early
(asm:Wizzrobe_Red_State3Appear).

**Now.** While `visible` is 0 for a type that hides its heading (`object_rules::hides_heading`: the Red Wizzrobe, both
Leevers, the Zora; every hidden-position type but Ganon), in every `obs.hidden_positions` mode:

- `facing_*` are 0;
- `entity_contact` reads as a slot that does not harm: `vx`, `vy`, `harms` 0, `contact_*` 0, `closest_*` 2 (no contact,
  far), the wall twins alike; `entity_threat` `soon_*` 0 and `near_*` 1;
- `entity_rel` stays geometry from where the observation shows the object (its last-seen place).

**Why "does not harm" and not "velocity 0 from the last-seen place".** Both were on offer. The game runs no touch test
for any of them while it is not drawn: a hidden Red Wizzrobe's update returns before it (asm:Wizzrobe_Red_State0Hidden;
a fading one is tested exactly on the frames it is drawn, asm:Wizzrobe_DrawAndCheckCollisionsIntermittently), a Leever's
and the Zora's in state 0 (asm:Burrower_AnimateDrawAndCheckCollisions), the Zora's under the clock (asm:Zora_Update).
And the place shown is where it was, not where it is. A forecast from there with velocity 0 would say "walk onto its
old spot and be hit", which is false twice over; "no contact, far" is what is true and what a player knows.

Tests: `env::observation::tests::an_object_not_drawn_has_no_heading_and_ganon_keeps_his` (each type drawn, then not
drawn with RAM moved on: the rows above; `obs.hidden_positions: ram` hides the heading too), and on the walked states
`crates/env/tests/hidden.rs` (`a_red_wizzrobe_between_appearances_has_no_heading` on 6x78's five, and the Leever and
Zora test of §2): every hidden frame's facing, velocity, `entity_contact`, `entity_threat` and `entity_chase` rows.

### 4. The frame counter gives way to the beat a player has (item 4)

**What was told.** `room_state` `frame_phase_32` = (`FrameCounter` AND `$1F`) / 32 and `frame_phase_64` = (AND `$3F`) /
64, in every room (schema 6). A Blue Wizzrobe shoots only on a frame whose counter is a multiple of 32
(asm:Wizzrobe_Blue_TryShooting); the counter is the game's own (asm:FrameCounter, one up every frame the NMI runs,
paused or not).

**Why a player does not know it, and what he does know.** Before the first shot of a visit nothing shows the counter's
phase: it is the game's internal value. Once a shot has left, every later one leaves a multiple of 32 frames on: a
player who counts from the shot he saw has the beat. The counter's lowest bit he never has.

**Now.** The watch keeps the count (`zelda::watch::Watch::beat`): the frames since a Blue Wizzrobe's magic shot (`$58`,
made only by asm:Wizzrobe_ShootMagicShot58) was last seen to appear in a monster slot, modulo 32, on every frame the
counter moves; none until one is seen; forgotten as soon as play in the room ends (any game mode but 5: the scroll
out, a cellar, a death) and with a door state's load; kept by a load inside the room from a state file that carries
the watch (`TFZSTATE` 7), unknown on the first frame of a watch that starts with nothing saved (a version 6 state). A shot
refused for want of a slot only sounds (asm:Wizzrobe_ShootMagicShot) and is not counted: the cautious side. Two
columns at `room_state`'s end, filled where it matters, with a Blue Wizzrobe `$23` in a slot:

| Column | Value | Why a player could know it |
|---|---|---|
| `shot_beat_known` | a Blue Wizzrobe's shot was seen leaving in this visit of the room | he saw it |
| `shot_beat_time` | with `shot_beat_known`, the frames to the next frame a shot can leave on / 32, in 2-frame steps: 1 on the beat and the frame after, down to 2/32 on the two frames before the next | the period is fixed (32 frames) and its phase seen; counting is what a watcher does; two frames read alike, so the counter's lowest bit is not told |

`frame_phase_32` and `frame_phase_64` keep their places and are 0 in every room but Ganon's (§5).

Tests: `zelda::watch::tests::the_shot_beat_runs_from_a_shot_seen_and_is_forgotten_on_leaving_the_room` (a shot already
flying when the watch starts, a Red Wizzrobe's shot, a lag frame, a pause, the room left),
`env::observation::tests::the_shot_beat_columns_are_the_watchs_count`, and on the walked 9x15 (three Blue Wizzrobes)
`crates/env/tests/hidden.rs` `the_shot_beat_is_unknown_until_a_shot_is_seen_then_tells_the_next`: both columns and both
frame phase columns 0 until the first shot; from then on `shot_beat_time` equals (32 − (`FrameCounter` AND `$1E`)) / 32
read from RAM on every frame; every later shot leaves on a frame whose counter is a multiple of 32, and the frame
before it read 2/32.

### 5. Ganon's fight keeps what it had (items 1, 2 and 4 as far as they are his)

The owner: *"it's a big problem but that fight is going to be so annoying without it."* Nothing of Ganon's is in
2.0.3.0, and nothing in 2.0.3.0 may change his fight. He keeps: the fight objective's target at his RAM position while
he is invisible (`zelda::objectives::ganon_tiles`), his `facing_*`, RAM velocity and touch forecasts while invisible
(`object_rules::hides_heading` leaves him out), and the frame counter's phase: `frame_phase_32` and `frame_phase_64`
are filled by schema 11's formula in his room, 9:0x42, by Link's location (the whole room: before he is made, through
the scene and the fight, after his ashes) (`frame_phase_64` is his fireball's beat, asm:Ganon_MoveAndShoot, and with
his `phase_time` its parity gives the side he jumps to after a hit, asm:Ganon_RandomizeLocation, asm:Ganon_StartXs).
What a later retrain would give instead is in backlog.md, "Ganon's hidden position and heading reach the network".

**His room is pinned against schema 11** (until 2.0.4.0: GanonScout's MASK replaced this pin with one recorded on
2.0.4.0's code, `tests/fixtures/ganon_schema13.json`, docs/observation-2.0.4.0.md §2). `tests/fixtures/ganon_schema11.json` was recorded on the schema 11 code
(`r42-int` at `ea0045af`): an episode of the `ganon` task from the walked `d3first_9_42s_0`, 147 decisions down the
target's wavefront with a swing every third (Ganon blue for 76 of them, the scene and the fight invisible, shown after
a hit for 17, brown for 54, an arrow shot at him), each observation hashed over every schema 11 column but
`ringleader`. `tests/test_obs_schema12.py` `test_ganons_room_reads_as_schema_11_read_it` replays the actions on this
code and hashes the same columns by name: bit for bit, every step in his room; the two new columns are 0. The record's
last observation is 9:0x32 (after the kill Link walks out north): its frame phase is 0 on this code, as in every room
but his, and with schema 11's formula put back from RAM's counter it hashes as recorded. On the same state
frame by frame, `crates/env/tests/hidden.rs` `ganons_room_is_observed_as_schema_11_observed_it`: 900 frames, the frame
phase columns against schema 11's formula from RAM, his facing against ObjDir and his `entity_contact` velocity against
`contact::velocity` drawn or not, and on every invisible frame the route's FIGHT objective aiming at the tiles around
his RAM position.

### 6. The monster that cannot drop is told only where a player saw it (item 6)

The owner (Nov 30), on the Gibdo or Stalfos in object slot 1, which 2.0.2.0's `bomb_carrier` left out everywhere:
*"That's actually hidden knowledge to the player and should be hidden knowledge to the agent."* And of the video
(the same day): *"make sure the 'knows vs doesn't know' properly reflects with the golden highlight."* Like-Likes are
not covered (the owner, Dec 3: "Like likes don't drop items so there's nothing to cover": Gibdos and Stalfos only).
No key, shape or name changes for it, but `entity_threat`'s `bomb_carrier` changes meaning (a `ZeldaPolicy` never
reads `entity_threat`, so a converted schema 5 model is not touched by it).

**The game (what is true).** asm:Drop_SetUpItem@Found: a death in object slot 1 (`CPX #$01`) of a Stalfos (`$2A`) or
a Gibdo (`$30`) frees the slot before the drop table, the fairy at 16 kills and the forced 10th-kill drop are looked
at. Nothing else is read: not the room's item, its flags or its secret. So that monster drops nothing in every room,
whether its room has a treasure or not, and a forced drop it would have taken stays armed for the next death. The
death still moves the kill cycle (asm:Obj_EndMetastate). Separately, asm:Item_MoveAndDrawRoomItem draws the room's
item on the monster in slot 1 when that slot holds a Stalfos, a Gibdo or a Like-Like (`$17`) and the item is there:
the room's item-taken flag (`$10`, asm:RoomFlags_GetItemTaken) clear, ObjState+$13 not negative and RoomItemId not
`$3F`. asm:Room_SetUpItemAndPushBlock leaves ObjState+$13 negative where the room has no item (attribute 3), where
the item was taken, and where the room's secret trigger is 3 or 7 (the item appears when the room is cleared). On
`d3first`: 5x66's key and 5x65's bombs ride the slot-1 Gibdo, 1x33's key the slot-1 Stalfos; 5x47's, 5x26's and
1x53's keys are hidden until the clear; 1x63 has no item.

**What a player knows.** He sees a treasure on a monster or he sees none. Where one rides a monster he knows that
monster is the room's treasure carrier, which never drops; where none does, the Gibdos look alike and he cannot tell
which one is in slot 1. The owner's rule (backlog, "The slot-1 Gibdo or Stalfos is a hidden non-carrier"):

- The room has no carried treasure when Link enters (the monsters carried none, or Link took the treasure on an
  earlier visit without killing them): every Gibdo or Stalfos is treated the same, the slot-1 one included.
- One is carrying a treasure when Link enters: that monster is known not to be a drop carrier for the whole visit,
  even after the treasure is taken, because a player saw it carry it.

**How it is built.** `zelda::watch::treasure_on_monster(ram)` is the game's own draw test for a Stalfos or Gibdo in
slot 1 (game mode 5, a dungeon). The watch keeps one more thing a frame's RAM does not hold:
`Watch::treasure_carrier_seen(ram)`, true once that test held on a frame of this visit (or holds on the frame at
hand) and until the first frame outside game mode 5: a scroll, the stairs or Link's death ends the visit, and the
room entered again decides anew. It lives in the watch and not in the route's visit state because it is exactly what
the watch is for (what a player watching the frames remembers), the watch already sees every real frame of every
session (training, chains, play, movie playback), `GameView::watch` hands it to every consumer with the RAM, and an
in-memory snapshot already carries it (`SessionSnapshot::watch`); the route's visit state exists only where a route
is played. It is one `bool` (`Watch::treasure_carrier`), plain data for a state file that carries the watch.

- **A training reset into the room and a chain's room change** come through the room's entry (the start states are
  pre-entry states; a chain scrolls in), so the entering frames decide, as the owner's rule says.
- **A state loaded mid-room without a watch** (a version 6 file, a state the emulator alone wrote: a replay's cut,
  `tf`'s states): the first look counts as the entry. A treasure on the monster then is seen. One taken earlier in
  the same visit is not, and the slot-1 monster is then told like the others: nothing hidden is told, and the only
  cost is that a player who had watched from the door would know more. A state file a session wrote (`TFZSTATE` 7,
  the watch beside the machine) and a replay's states a live session recorded carry the watch and have no such gap.

`zelda::bomb_windows` keeps the two apart by name: `never_drops(kind, slot)` is the game's truth; `known_no_drop` is
that and `treasure_carrier_seen`; `is_bomb_carrier` (a group-2 type, a Vire only where it can die outright) leaves
out only the known one. A Stalfos is drop group 1 (asm:Drop_Group1Types), whose row of asm:Drop_ItemTable has no
bomb: no Stalfos is a bomb carrier, in slot 1 or not, seen carrying or not, so the rule changes nothing the agent is
told about a Stalfos room; the watch still remembers the Stalfos seen carrying, for whatever later speaks of drops in
general.

**Who reads which answer.**

| Reader | Answer | |
|---|---|---|
| `entity_threat` `bomb_carrier` (`env::observation::bomb_carriers`) | told | lit for every Gibdo of a room entered with none carrying; not for the one seen carrying |
| The route's carrier targets (`GameCompletion::objectives`, `Objective::carriers`, a step's `carriers: fight`) | told | the same list (`zelda::bomb_windows::bomb_carriers`) |
| The visit's goals record (`zelda::goals`: carrier seen, killed, bombs dropped and taken) | told, then the drops in RAM | it follows the objective's targets; the bombs are counted from the slots |
| Metric B (`bomb_carrier_window`, `BombWindows`): the window, the other side of a FIGHT's choice, `hit` and `miss` | told | the death of a monster told a carrier is a `hit`; the slot-1 Gibdo's then brings `drop: none` |
| Metric B over a replay (`env::bomb_windows::BombFrames`, `_native.replay_bomb_windows`) | told | its own watch, fed the replay's frames as the env's was |
| The video's gold ring (`video_render::highlight`) | told | drawn from the replay's TARGETS, which record the objective's targets at each decision: no RAM is read to choose who is lit |
| What a death drops, the kill cycle, the forced 10th-kill drop (`cycle_deaths`, `DropFate`, Metric A, the reward's drops, the cheat ledger, `drop_state`) | true | read from RAM as the game leaves it; none of them asks who is a carrier |

**What it costs.** In a Gibdo room entered with no treasure on a monster, one of the Gibdos lit can never pay: with
n Gibdos and the first kill taken among them alike, the chance it drops bombs is 41% × (n − 1) / n and no longer 41%
(arithmetic, not measured), and Metric B's bombs per `hit` fall with it (a `hit` whose `killed` is type `$30` in
slot 1 is that one). On `d3first` those rooms are 5x47 and 5x26, five Gibdos each. In a room of Gibdos alone that
must be cleared, the column is now dark where 2.0.2.0 lit all but the slot-1 one: every monster looks like a carrier,
so there is no choice to show.

**Tests.** `zelda::watch` (the draw test's conditions one by one; remembered after the pickup, over a lag frame and a
pause, forgotten on leaving and by a reset) and `zelda::bomb_windows` (the three ways a room shows no treasure, the
pickup within the visit, the next visit, the Stalfos, `hit` and `miss`) on constructed RAM.
`crates/env/tests/hidden_carrier.rs` on `d3first`'s own states, the cycle at 0: 5x66 with the key carried (slots 2
and 3 told, before and after Link takes the key; the slot-1 Gibdo's death a `miss` that leaves nothing, slot 2's a
`hit` that leaves bombs), 5x66 with the key taken on an earlier visit and 5x47 (every Gibdo told; the slot-1 one's
death a `hit` with no bombs), the Stalfos rooms 1x33 from both sides, 1x63 and 1x53 (none told), and a snapshot
against the same machine's bytes; at each decision the column, the carrier targets and Metric B's window agree. The
same file plays every frame of the corpus's golden `d3first` run: a treasure is on the slot-1 monster on a visit's
first frame or on none of its frames (five visits begin with one: 1x33 from S, 5x66 and 5x65 both ways), so "the
entering state decides" and "a player saw it" are one rule on a whole game.
`crates/pool/tests/zelda.rs` records the run and reads the replay back: its TARGETS, the rings
`video_render::highlight` finds in the picture, and Metric B over its frames name the monsters the column lit.

### 7. Kept as they are (items 7-23), and what was found on the way

The owner: *"The rest is as you say."* Items 7-23 stay: the drop cycle behind `bomb_carrier` and the carrier targets
(item 7: kept), the 10-kill streak columns, a room's treasure before it appears, bomb walls and the push block, the
overworld's secret tile object as an entity, the secret trigger, monsters not yet on screen, the counted and watched
values, the mask echoed into `link`, the route's targets, the MOVE into a secret Armos, the whirlwind's index.

Found while building, not changed, listed for the owner in backlog.md ("What the network is told that a player might
not know"): the engine's `enemy-near` interrupt reads RAM positions, hidden ones too; before its first appearance a
hidden object's `entity_rel` is geometry from the screen's corner; a FIGHT's targets in a Red Wizzrobe room are RAM
positions; the Zora's and a drawn Red Wizzrobe's RAM "velocity" is no motion.

### 8. The watch's new state, the schema 5 record, and what is stale

- **`Watch`** has three new fields, `beat: Option<u8>` (the count of §4; None until a shot is seen),
  `treasure_carrier: bool` (§6) and `last_seen: LastSeen` (the observation builder's memory of where each
  hidden-position object was last drawn, handed to the session after every observation and taken back by the next
  reset in the same room, so a state file saved inside a room carries it: the owner's E1), plain values like the
  rest; nothing else of its layout changed (the Blue Leever's rule of §2 reuses `TurnMemory` and `Slot::wish`). A
  watch saved by other code has to carry them.
- **`tests/fixtures/obs_schema5.json`** (`tests/test_obs_legacy.py`: every schema 5 column over every family's
  `d2first` start states and 50 seeded steps) was recorded again after a step-by-step comparison of the same traces on
  schema 11 (`r42-int`) and this code, 13,646 observations of 592 traces: the actions drawn, the game and every key
  but `entity_features` were equal; 108 traces moved, in 1,291 values, each a position, velocity or facing column of a
  Leever or Zora that is not drawn (1,272) or the velocity of one on its first drawn observation after (19). No Red
  Wizzrobe's facing differed on those traces.
- **Every stored observation is schema 11's.** Demonstration files, distillation caches and the hit bench's
  collections hold 41 entity columns and the old meanings; they are recorded again with the generation.
  `lab.recipe.check_demos` checks that a file holds the keys a network reads, not their shapes or schema.

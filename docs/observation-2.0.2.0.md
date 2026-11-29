# The observation for 2.0.2.0 (schema 11)

The owner's rule for inputs (Nov 28, decisions 2026-11-28 "What goes into 2.0.2.0"): *"Give as much info as possible,
but don't cheat. A player doesn't know what the internal values are for where it will turn or teleport. It's
definitely ok to give hints about behavior that a player could learn. [...] the 'could throw now, with an increasing
heat of they could throw but didn't' isn't cheating. [...] you will have to justify what we put into the obs
afterwards."* This is that justification: every new or changed column, what it is, why a player could know it, and the
game code it rests on (`asm:Name` = the routine in `zelda-asm/src`).

One schema bump for all of it: `OBS_SCHEMA_VERSION` 11, `OLDEST_OBS_SCHEMA` 11 (existing columns change meaning, so
every 2.0.1.x checkpoint, schema 10, is refused by name: `registry.schema_problem`, `tests/test_registry.py`
`test_a_2_0_1_checkpoint_is_refused`).

**The working rule.** A value is a *hidden random outcome* when a random byte drew it at some moment and nothing on
the screen shows it until it acts. Such a value is never read. What a player can see (positions, facings, the moment a
monster stops, lands, catches, appears) and what he can learn by watching (fixed timers, fixed periods, the chances of
a random draw) is given, with the counting a human does in his head done for him. The counting needs memory across
frames, which RAM does not keep: **`zelda::watch::Watch`**, one per session machine, sees the RAM after every real
frame (`executor::Machine::step`, the same frames the game runs; look-ahead frames are not watched), and the
observation reads it with the RAM (`GameView::watch`). A load or `Session::restore` forgets it (the start states are
saved before a room entry, where every monster is then seen from its spawn); a `Session::checkpoint`/`resume` (search
trials) keeps it exactly.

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
`throw_time` counts the stand: nothing hidden. Kept. **New:** `heat` for a red one, 1 − `Gate::RedWalker.survival(run)`
over the frames in a row it could have started its stand (timer 0, the wish set, no invincibility) and did not; 0 in
the stand. A blue one starts at once (no heat).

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

The audit found four more inputs that read a timer a random byte drew. r41-int is a fresh generation (every older
schema is refused), so each now gives its fair version, from the same watch:

- **`chase` `flip_time`** (schema 9). Each time `ChaseLongTimer` (`$4A`) is found at 0 the play update reloads it with
  `Random+1 AND 7` and toggles `IsChasingOtherTarget` (`$60`; asm:Mode5Play_UpdateWorld@UpdateWeapons, the only code
  that writes either); the timer ticks once every 10 frames with `LongTimerCycle` (`$26`, asm:Nmi_Isr@UpdateTimers).
  Schema 9-10 read the drawn reload. **Now** (`zelda::chase::flip_expected`): the watch sees the flip (the monsters
  turn to the mirror point or back to Link) and counts the frames since; the column is the expected frames to the next
  flip over the reloads 0-7 (alike) whose flip is still to come, / 70. Where the 10-frame ticks fall is the game's
  clock (`$26`, a fixed count from power on, as the frame counter's beats in `frame_phase_32`), not a draw.
- **`entity_chase` `timer_turn`** (schema 9). A wanderer reloads `Wanderer_ObjTurnTimer` (`$478`) with `Random,X`
  (0-255 frames) at every turn it takes at a grid point and counts it down once an update; with it at 0 a grid point
  without the homing turn turns it perpendicular (asm:Wanderer_Return@TurnIfTime). Schema 9-10 read the drawn
  timer (1 when it is out by the next grid point). **Now** (`zelda::chase::timer_turn_chance`): the watch sees each
  turn (its facing changing on a grid point, not shoved) and counts the updates since, and remembers the last grid
  point it passed without turning (its timer was not out there); the column is the share of the reloads still
  possible that are out by the next grid point. A homing turn that keeps its facing reloads the timer unseen: the
  column then counts from the turn a player saw, as he would.
- **Schema 6 `phase_time`** (entity 38) of a **blue Wizzrobe** read ObjTimer while it walks: the walking phase's drawn
  length. **Now 0 while it walks** (dropped: `entity_wizzrobe`'s `walked` and `stop_soon` are its fair version, no
  duplicate); its stand (14 frames) and its teleport (`$20`) run from a start that is seen and keep their frames.
- **Schema 6 `phase_time` of Gohma with its eye closed** read `Gohma_ObjNextOpenEyeCounter` (`$42C`), reloaded with
  `$C0 OR Random,X` when an opening begins and counted down every second frame (asm:Gohma_Update@DecNextOpenEyeCounter:
  openings 384 to 510 frames apart): a drawn wait the lead's list missed. **Now**
  (`zelda::object_rules::gohma_next_open`): the watch counts the updates since its eye last began to open (seen); the
  column is the expected frames to the next opening over the 64 reloads still to run out. With the eye open it reads
  the `$80`-frame opening's frames left, seen.
- **`entity_threat` `lane_wait`, `lane_soon`** (schema 8, `zelda::threat::lane`) read a Goriya's ObjTimer, the catch's
  draw: changed with item 2 (`shooter::goriya_timer`, the expectation over the weighed catch timers). The walking
  shooters' lane reads their stand (seen): kept.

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

- A watch that starts mid-room (a load not before a room entry, a `restore`) counts from its first frame as if the
  event had just happened; the start states are pre-entry states, so in training every Goriya, Aquamentus and Wizzrobe
  is watched from its spawn.
- **The frames counted are the game's.** A lag frame (the frame counter unmoved: the NMI did not run) changes nothing;
  the frames after a pause or the item submenu tick no timer (asm:Nmi_Isr@UpdateTimers), so they add no frame since
  the event; the flute's tune and a dark room brightening tick the timers but freeze the room (asm:Mode5Play_Update),
  so no monster could act then: a run of able frames neither grows nor ends on them.
- `goriya_able` reads the frame's end; the room for a shot must hold at the frame before's end and this one's (a slot
  freed, or a counted shot ended, later in the frame than the Goriya's own update does not count for it). A stun
  landed after the Goriya's update reads as unable for that frame (the cautious side: no timer ruled out wrongly).
  `tests/test_obs_shooter.py` measures what is left on the golden replay (at most 10 excused frames).
- Tests on constructed RAM: `zelda::shooter` (the gates' longest runs 904/434; a blue Goriya's drawn timer not read,
  each wait ruled out in turn; a red Goriya's heat rising from the 48th frame, 1.0 past 905, 0 on the throw, 0 when it
  stops being able; a red walker's heat; Aquamentus's reload not read until the mouth opens), `zelda::watch`,
  `zelda::wizzrobe` (stop chances, the drawn timer not read, landings and their tile test, the turn known only after
  one is seen), `crates/env/tests/shooter.rs` (the blocks through a fed watch), `env::observation::tests` (the purse
  during a count, the shove cut at a wall). Against recorded games (`tests/test_obs_shooter.py`, golden `d3first` and
  `d2first`): no Goriya throws where the rule said it could not; a blue one always throws where it said it surely would;
  its doubtful frames' throws match their chances; a red one throws about 2 in 256 of its sure frames; its heat never
  falls while it stays able; every other shooter's shot on the frame before and through the 16 frames before as before;
  a blue Wizzrobe's stands, turns and landings as its row said.
- `crates/env/tests/chase.rs`: `flip_time` 20 frames after a watched flip (25 / 70 whatever `ChaseLongTimer` holds)
  and past every reload (1 / 70); a Darknut's `timer_turn` the same whatever `$478` holds; `zelda::chase` and
  `zelda::object_rules` (Gohma's next opening counted from the last, not `$42C`; a walking blue Wizzrobe's 0).

**Cost.** One process, the golden `d3first` replay's first 30,000 frames (load average ~30-40): the watch takes 0.22 µs
a frame against the emulator's 89.6 µs (0.25%); per decision, `entity_shooter` 0.05 µs, `entity_wizzrobe` 0.09 µs and
both chase keys 0.18 µs, against ~15 emulated frames (~1.3 ms). The env's decisions a second (random legal actions,
five families) were within the noise of a machine at load 30-50 (r41-int 184 and 165 a second, obs58 167 and 159,
interleaved; the same tree swung by half per family between repeats).

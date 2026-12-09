# The observation for 2.0.4.0 (schema 13)

The plan (docs/retrospectives/2.0.4.md "What the network sees and may do", items O1-O3, T2's input, and Patra's
orbiters from W2) changes what four kinds of rows say and adds one column. Every change is the game's own rule, read
from what a player sees: nothing below reads a byte a random draw set and the screen does not show. The game code is
cited as `asm:Name` (the routine in `zelda-asm/asm`, its C in `zelda-asm/c`).

One schema bump for all of it: `OBS_SCHEMA_VERSION` 13, `OLDEST_OBS_SCHEMA` 13. Existing columns change meaning
(the lane columns of a blue Wizzrobe, the velocity and forecasts of fireballs and Patra's orbiters, `harms` and the
forecasts of a flashing monster), so every 2.0.3.x checkpoint, schema 12, is refused by name
(`registry.schema_problem`). The one new column is at `room_state`'s end (92 wide).

| | Item | Key, columns | Code |
|---|---|---|---|
| §1 | The blue Wizzrobe's cast lane (O1, encoding A) | `entity_threat` `lane_ready`, `lane_wait`, `lane_in`, `lane_soon` | `zelda::threat::wizzrobe_lane` |
| §2 | Fireball speeds (O2) | `entity_contact` `vx`, `vy` and every touch forecast | `zelda::contact::fireball_velocity` |
| §3 | A flashing monster cannot touch Link (O3) | `entity_contact` `harms` and every touch forecast | `zelda::contact::harms_on_touch`, `touches_while_flashing` |
| §4 | Patra's orbiters move on their orbit (W2) | `entity_contact` `vx`, `vy` and every touch forecast | `zelda::threat::orbit_path` |
| §5 | The Wallmasters' flush pixel (T2's input) | `room_state` `wallmaster_flush` (new) | `zelda::object_rules::wallmaster_lets_one_out` |

"Every touch forecast" is `entity_contact` `contact_*`, `closest_*`, `wall_contact_*`, `wall_closest_*` and
`entity_threat` `soon_*`, `near_*`: they all run on the same velocity and `harms` (`env::observation::EntityMotion`).

## 1. The blue Wizzrobe's cast lane (`entity_threat` `lane_*` for type `$23`)

**What.** The four lane columns Lynels, Moblins, Goriyas and Octoroks have had since schema 8, filled for the blue
Wizzrobe with its own cast test (`~/zelda/research/wizzrobe-lane.md`, encoding A; no new columns). Before, they were 0
for it. The red Wizzrobe keeps `entity_shooter`'s `will_throw`/`throw_time` and has no lane: it casts once per cycle
whatever Link does.

**The rule** (asm:Wizzrobe_Blue_TryShooting, asm:Wizzrobe_Blue_TryShooting_CheckColumn, asm:Wizzrobe_ShootMagicShot):
it casts magic `$58` (2 hearts before rings, 3 px a frame along its facing, over every tile) only

- on a frame whose asm:FrameCounter is a multiple of 32, every blue Wizzrobe of the room on the same frame;
- when it is not teleporting (asm:ObjRemDistance `$394` 0) and no clock is held;
- at Link in its **row** (the high nibbles of the two Y values equal: Link from 13 px above its Y to 2 below, its Y
  being 16n − 3) facing him (left if its X ≥ Link's, else right), or, only when the row test fails, in its **column**
  (Link's X exactly its X AND `$F0`) facing him (up if its Y ≥ Link's, else down). In the row band but facing away, it
  does not cast and the column is not tested.

So the half square below its row and the half square beside its column are cast-free, while the half square above is
not: `entity_rel` `in_row` and `in_column`, symmetric, cannot say it.

**The columns.**

| Column | For a blue Wizzrobe |
|---|---|
| `lane_ready` | live (ObjMetastate 0), not teleporting, no clock. The cast also needs a free object slot and fewer than 4 counted shots (asm:Shooter_ShootLimited), not read. |
| `lane_wait` | frames to the next beat / 32, from the watch's beat (`zelda::watch::Watch::beat`, in 2-frame steps: `room_state` `shot_beat_time` exactly); 0 before a shot was seen leaving in the visit (the cautious "may be now"). |
| `lane_in` | the game's test with Link and the Wizzrobe where they stand. |
| `lane_soon` | the spell's arrival on Link standing (`wait` + 1 + (the gap along its line − 8) / 3; the spell leaves from the Wizzrobe's corner and is 8 px wide, its middle X + 4) as `soon`, while Link cannot get away first: out of the cast lane if he can before the beat (`wait` is rounded up to 2 frames, so strictly sooner) (to the next 16-pixel row band, or one pixel off the column; 2 frames down from on its row, 8 down or 4 up from half a square above), else out of the spell's 9-pixel band sideways. Walls as for the other shooters. A row cast at Link 9 to 13 px above its Y passes him by: `lane_in` 1, `lane_soon` 0. |

**Why a player knows it.** Where it stands and faces, where Link stands, and the 32-frame beat (the schema 12 column
the owner approved, counted from a shot seen) are on screen; the test is the game's arithmetic on them. No random byte
and no hidden timer.

**Tests.** `zelda::threat` `the_blue_wizzrobes_lane_is_the_games_test` (every pixel edge: Y `$80`-`$8F` in for a
Wizzrobe at `$8D`, `$7F`, `$90`, `$95` out; the column exactly, its X rounded down; facing away; teleporting, the
clock, dying), `the_blue_wizzrobes_wait_arrival_and_way_out`; `crates/env/tests/threat.rs`
`a_blue_wizzrobe_has_its_cast_lane` (the columns through `threat_block`); `crates/env/tests/wizzrobe_lane.rs` on three
of the corpus's whole d3first games, frame by frame: every cast left on the frame counter's beat, and on the 1,182
beats with a live blue Wizzrobe the lane said "in" 70 times and 70 casts left, each from one it said "in" for (the
corpus's two other d3first games: 850 beats, 31 and 31 alike). The research's scan of 9,000 replays found the rule
exact to 2 casts in 1,439,457 beats (`~/zelda/research/wizzrobe-lane.md` §4).

## 2. Fireball speeds (`entity_contact` `vx`, `vy` of `$55`, `$56`)

**What.** A fireball's velocity was read like every object's, ObjDir and asm:ObjQSpeedFrac (`$3BC`) / 64. A fireball
does not move that way (asm:Fireball_Update): it aims once on its first update (asm:Fireball_ObjDirToTargetX `$412`,
1 right or 2 left; asm:Fireball_ObjDirToTargetY `$437`, 4 down or 8 up; one of 9 speed pairs into
asm:Fireball_ObjQSpeedX `$41F` and asm:Fireball_ObjQSpeedY `$444`), holds still for its ObjTimer (`$10`), drawn and
already harmful, then moves each axis by its own speed (asm:Fireball_MoveOneAxis, which leaves `$3BC` holding the
vertical speed only). So the old reading said a sideways fireball stood still, and the hold moved at whatever `$3BC`
held from its shooter.

**Now** (`zelda::contact::fireball_velocity`): (0, 0) on the frame it was made (ObjState 0) and while ObjTimer is above
1 (the timer runs down before the update that moves it: 17 still frames in all, seen in the replay below); then
(± `$41F` / 64, ± `$444` / 64), the signs from `$412`/`$437`. The clock does not stop it.

**Aquamentus's fan** (`zelda::contact::aquamentus_fan`; found by the review, not in the plan's row): while a live
Aquamentus waits for its next volley (its ObjTimer above 1) and no clock is held, asm:Aquamentus_Shoot@SpreadOutFireballs
moves every `$55` object of the room by its asm:Aquamentus_ObjFireballOffset (`$478` + slot: 0, 1 or −1) on every
second frame, which fans a volley out. So a `$55` drifts ±0.5 px a frame on Y on top of its pair, in its hold too. On
the first three of 2.0.3.0's whole games (seeds 1000-1002), Aquamentus's room, 868 fireball frames, the mean miss k
frames ahead without and with the fan: k = 1 0.59 → 0.49, k = 4 1.49 → 0.54, k = 8 3.08 → 0.96, k = 16 7.02 → 2.76.

**Measured** (before building, 2.0.3.0's whole game of seed 1000, `route-po-fresh/00001000-win.tfreplay`, rooms 5:0x24
and 8:0x5e, 2,617 fireball frames, frames that freeze every update excluded: the flute, a pause, the submenu): the
mean distance (the larger axis) between where the velocity puts the fireball k frames on and where the game put it.

| k frames ahead | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| schema 12 (ObjDir, `$3BC`) | 1.37 | 2.69 | 5.37 | 10.74 | 21.45 |
| schema 13 | 0.51 | 0.63 | 1.00 | 1.94 | 4.94 |

What is left is mostly the end of the hold: velocity 0 forecasts a holding fireball still for all k frames. Counting
the hold out (still for the frames left, then the pair) would give 3.43 at k = 16; the observation keeps one velocity
per row, as the plan decided.

**Why a player knows it.** He sees the fireball appear, wait and fly; its direction and speed are fixed when it
leaves. The pair is chosen from Link's position then, which he saw.

**Tests.** `zelda::contact` `a_fireball_holds_then_flies_on_its_own_pair` (that replay's slot-8 fireball's bytes:
still through ObjTimer 16-2, then (1.625, −0.25), its real track 26 px right and 4 up in 16 frames);
`crates/env/tests/threat.rs` `a_fireball_touches_on_its_own_pair_after_the_hold`.

**Ganon's room.** His fireballs are `$56` and change with every other (the lead, Dec 8: the "nothing changes his
fight" pin was 2.0.3.0's rule, and reading fireballs right is this item's point). `tests/test_obs_schema12.py`'s
schema 11 pin of 9:0x42 now leaves the fireball slots' `entity_contact` and `entity_threat` rows out of the hash on
both sides (the fixture re-recorded on the schema 11 code with that mask); every other column of his room is still
pinned bit for bit until GanonScout's ruling: MASK went in (the owner, Dec 9), so the pin is now 2.0.4.0's own
(`tests/fixtures/ganon_schema13.json`, recorded on this code with the generation's task: `ganon_masked` on, the
opening macro, the efficacy mask), every observation hashed whole.

**Ganon hidden while invisible** (`obs.ganon_masked`, `specialists/d3first/ganon.yaml`; GanonScout, the owner's ruling
Dec 9). While Ganon is invisible his row reads as any object that hides its heading (`hides` in
`crates/env/src/observation.rs`): no facing, velocity, touch or threat forecast from RAM, shown where he was last
drawn. His target is the spot the watch's predictor names (`zelda::watch::GanonMemory`: his last place drawn, his
turn rule, his fireballs and the jump spot's parity; `env::objective::observed`), which matched RAM to the pixel over
46 of 2.0.3.0's real fights and 300 of the MASK teacher's; the executor's enemy-near interrupt leaves invisible Ganon
out (`zelda::Session::set_ganon_masked`, `zelda::object_rules::ganon_unseen`: an interrupt would tell where he is).
No column is added or removed; the switch is off everywhere but the generation's ganon task, and every d3first chain
reads it from that task for whatever network plays Ganon (`env::config::CHAIN_FROM_ROUTE_TASK`); a schema 13 network
trained with it off needs its own config (`--specialist-config`). 2.0.3.0's networks are schema 12 and load on this
code no more. The reward's shaping still reads his true position (training only). `ganon_masked` with
`hidden_positions: ram` is refused.

## 3. A flashing monster cannot touch Link (`entity_contact` `harms`)

**What.** A weapon hit that does not kill sets the monster's asm:ObjInvincibilityTimer (`$4F0`) to `$10`, about 32
frames of flashing, during which the shared collision pass tests nothing, Link's touch included
(asm:Collision_CheckMonsterVsWeaponsAndLink returns before asm:Link_CheckMonsterTouch). `harms` ignored the timer, so
a just-hit monster read harmful for those frames.

**Now** (`zelda::contact::harms_on_touch`): a monster flashing does not harm, unless its touch test does not read the
timer (`zelda::contact::touches_while_flashing`, zelda-asm enemies.md "Order and gates", Exceptions):

- the Ghini `$21` (asm:Ghini_DrawAndCheckLinkCollision) and the flying Ghini `$22`;
- the Wizzrobes `$23`, `$24` (asm:Wizzrobe_DrawAndCheckCollisions: the timer skips the weapons only);
- Ganon `$3E` (asm:Ganon_CheckCollisions);
- a Peahat `$1A` in flight, any flight state but the stop (asm:Peahat_Update@DrawAndCheckCollisions: stopped, the
  shared pass; flying, its own touch test);
- Patra `$47`/`$48` while a child is left in slots 2-9 (asm:Patra_Update: its own touch test then);
- every shot (asm:MonsterShot_CheckLinkCollision) and any object Link's weapons cannot touch (ObjAttr `$20`: the shared
  pass reads no timer for it).

And a Patra child (`$25`/`$26`) harms only while it orbits and once the last child has appeared (Patra's ObjState in
slot 1): asm:Patra_UpdateChild_State1Orbit tests no collision before.

**Measured** (before building; the first 20 of 2.0.3.0's whole games, `route-po-fresh` seeds 1000-1019, 1,070,182
play frames): a flashing monster read `harms` 1 on 123,341 frames (11.5%; decisions sample play frames alike), most of
them Darknuts (`$0B`/`$0C` 35,753), Like-Likes (`$17` 20,484), Goriyas (`$05`/`$06` 28,982), `$30` (15,100), `$18`
(10,271) and `$41` (10,140); on 1,964 of them it overlapped Link while he was not invincible, where the game tests no
touch. The exceptions kept `harms` on 10,139 frames (the blue Wizzrobe 9,419, Ganon 1,419). Since the flash lasts
about 32 frames, a just-hit monster now reads harmless over the whole horizon of the forecasts, as a stunned one
does; when it can touch again is not forecast.

**Why a player knows it.** The flashing is on screen.

**Tests.** `zelda::contact` `a_flashing_monster_cannot_touch_link_but_the_exceptions_can`,
`a_patra_child_touches_only_once_every_child_is_out`; `crates/env/tests/threat.rs`
`a_flashing_monster_forecasts_no_touch`.

## 4. Patra's orbiters move on their orbit (`entity_contact` `vx`, `vy` of `$25`, `$26`)

**What.** A Patra child's ObjDir is `$80` (asm:Patra_UpdateChild: unused), so the velocity read it as standing,
though it moves 2-4 px a frame. `zelda::threat::orbit_path` (W2) steps the child's orbit as the game does
(asm:Patra_UpdateChild_State1Orbit, then Patra's flight); its velocity is now its move to the next frame, and both
touch forecasts (straight and walled) follow the path over their horizon, with no wall stop (it flies over every
tile). Exact while Patra keeps its facing; Patra's turns are the only unknown (1.1 px off on average, at most 6, at
16 frames, against 46 and 64 for the child read as standing).

**Why a player knows it.** The orbit is on screen, and its shape and speed are fixed by the child's type and Patra's
pattern, both seen.

**Tests.** `crates/env/tests/orbiters.rs` `the_observation_moves_each_child_on_its_orbit` (two of 2.0.3.0's Patra
crossings: `vx`, `vy` are the child's real next move on every frame the game moved it). The hit bench
(`scripts/experiments/r36_hit_bench.py`) mirrors §2 and §3, not the orbit.

## 5. The Wallmasters' flush pixel (`room_state` `wallmaster_flush`, new, index 91)

**What.** With a Wallmaster in the room, 1 while Link's corner is on a pixel a hand comes out at: X `$20` or `$D0`, or
Y `$5D` or `$BD`, and not in a corner square (X outside `$29`-`$C7` and Y outside `$6D`-`$B4`)
(asm:Wallmaster_Update, `zelda::object_rules::wallmaster_lets_one_out`). `wallmaster_lure` (schema 6) is the same
with a hand waiting in the wall; `wallmaster_flush` says it whether or not one waits, beside `wallmaster_cooldown`
(the shared 96-frame wait). The pixel is exact: half a square off the wall no hand ever came
(`~/zelda/verify/tests/P93-wallmasters.py`). T2's shaping (`critique_wallmaster`) uses the same function.

**Why a player knows it.** Where Link stands against the wall is on screen.

**Tests.** `env::observation` `room_state_wallmaster_flush`.

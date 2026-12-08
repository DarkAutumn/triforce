# Bomb-wall rooms that are also fights: the wall's bomb as a weapon (2.0.3.0, design)

Wall65, Dec 3, branch `wall65`. The owner's item 5 of 2.0.3.0 (backlog "Bomb-wall rooms that are also fights",
Nov 30):

> Rooms where we need to bomb a wall to go through AND kill enemies we should try to train the bomb drop to kill more
> enemies instead of clearing the room then dropping the bomb. Best example is 1x53 but there are others too. The
> right way to fight that room is to push hard north, drop the bomb to open the wall (hopefully kill stalphos with the
> bomb too) and fight stalphos while waiting for the bomb to go off.

And for this run (Dec 3, on 1x53):

> a reminder this run we want to try to get the agent to bomb the wall while enemies are alive, bonus if they hit
> enemies.

So the goal of 2.0.3.0's work is the wall's bomb laid while monsters live, 1x53 first; hits and kills by it are the
bonus (the measures: §7 "The goal"; the arms: §9).

This starts the work; it does not finish it ("This is STARTING the work, not COMPLETING the work", Dec 3). Nothing
here was trained, walked or measured in the queue (decisions 2026-12-03: 2.0.3.0 takes no place in the queue until
2.0.2.0 lands). What exists: the scout of today's code (§2), the room finder (§1), the game's rules from the
disassembly (§3), the designs weighed (§5), one recommended and built switched off (§6), the measures (§7), the
questions for the owner (§8) and the order of experiments once the queue opens (§9). File and line numbers are this
branch's.

## 1. The rooms

`python -m triforce.wall_fights rooms` (route data alone, a second; `zelda::wall_fights::wall_steps`): the steps of
`d3first` that leave through a bomb wall they have to open on that visit and whose plan fights the room (`clear:
true|N` with monsters there). Four, the four of the owner's sheet (`~/zelda/2.0.3.0-takes.md`):

| room | in, wall | monsters (hits a bomb takes off, asm:Obj_TypeHpPairs) | the fight is for | walked state |
|---|---|---|---|---|
| 3x5b, First Factor, last pass | W, E wall | Red Darknuts, `$40`: one bomb unless parried (three in the list, two after the first pass) | the room's four bombs (under its floor of 7) | `d3first_3_5bw_0`: 3/3 hearts, 4 bombs |
| 1x53 | S, N wall | 5 Stalfos, `$20`: one bomb | the room's key, which appears when all five are dead | `d3first_1_53s_0`: 5/5 hearts, 0 bombs |
| 9x56 | S, W wall | 2 Zols, `$20`: one bomb, no split; 2 Like-Likes, `$90`: three bombs; 2 Bubbles, nothing hurts them | the room's key (appears on the clear) | `d3first_9_56s_0`: 15/15 hearts, 6 bombs |
| 9x20, plain way | stairs, N wall | 3 Blue Wizzrobes, `$A0`: three bombs; 2 Red, `$40`: one | `treasure: clear` | `d3first_9_20c_0`: 15/15 hearts, 5 bombs |

Today, 2.0.2.0's candidate over 1000 whole-route chains with clips on (`a4-dig-s2-1k`'s `route-po.jsonl`; `python -m
triforce.wall_fights records FILE`, which reproduces the sheet's numbers):

| room | visits | out by the wall | median frames (s) | hearts lost a visit | hurt | bombs a visit | cheated | a bomb hit a monster | empty bag on entering |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3x5b W→E | 985 | 974 | 795 (13.2) | 0.09 | 9% | 1.50 | 0.00 | 31% | 0% |
| 1x53 S→N | 858 | 858 | 803 (13.4) | 0.04 | 7% | 1.03 | 0.60 | 2% | 59% |
| 9x56 S→W | 480 | 480 | 1086 (18.1) | 0.52 | 43% | 1.04 | 0.01 | 1% | 1% |
| 9x20, plain way | 0 | | | | | | | | |

The candidate plays 9x20 on the clips way, a crossing (the sheet: 465 frames, 0.31 hearts lost, a bomb hits a
Wizzrobe on 46% of visits); the plain way's fight has no chain yet.

The near misses (`rooms --all` lists every step through a wall a bomb opens, 35 rows on `d3first` with the two rock
walls, each with what it is):

- **The wall is open already** (asm:Door_Update saves an opened bomb wall in this room and, the opposite side, in the
  room behind it): 9x10 out S after its cellar (9x20's bomb opened it from the other side), 9x07 out S after the ring
  cellar (9x17's), 9x17 N→S and 9x27 N→W on the way back from the ring, 5x64 out E and 5x65 W→E (opened westbound).
- **No monster on the visit**: 9x06 out W (`clear: true`, but its one object is the old man), 4x11 out N (the rupee
  room).
- **A crossing** (`clear: false`): 8x6e, Manhandla, out N with a required bomb (the nearest thing to the idea today:
  473 frames, the bomb hits him on 42% of visits); 8x4c, the Pols Voice room (the owner's other take; a bomb does
  nothing to a Pols Voice); 9x20 on the clips way; and 3x4c, 4x21, 5x66, 5x65 E→W, 7x69, 7x19, 7x1a, 7x0c, 7x29,
  6x28, 9x26, 9x27 W→N, 9x17 S→N, 9x31, 9x04, with the rock walls of 0x2c and 0x05.

The ring stretch (9x16 S, 26, 27, 17, 07) leaves the route in 2.0.3.0 (no red ring); none of the four is in it.

## 2. How it works today

**The order.** A dungeon room's objective is made in `GameCompletion::dungeon_room_objective`
(crates/zelda/src/objectives.rs:2164): TREASURE when the room's treasure lies there and the step wants it, else FIGHT
while monsters live and the step takes a treasure that waits on the kills, has `treasure: clear`, or leaves by a
shutter or needs a push the monsters hold (:2204-2210). Only when the room objective is none does
`GameCompletion::objectives` add the way out (:1583: no exit aims while the kind is FIGHT, TREASURE or CAVE), and the
way out through an intact bomb wall is the spot it is bombed from, 16 pixels in from the wall's hotspot
(`exit_targets` :2378, `bomb_spot` :2514). So today: FIGHT, then the treasure, then MOVE to the wall's spot, the
bomb, 80 frames of waiting, out. In a FIGHT the objective names no next room, so leaving by any door, the opened
wall too, is a wrong exit (`exit_is_correct_at` :2568).

**The one exception** is `bomb_rules: {wall_first_rooms: [3:0x5b]}` (crates/zelda/src/game_map.rs:1137,
`GameCompletion::wall_first` objectives.rs:1148; the owner's ordering, decisions 2026-11-24 "Dungeon 3's bombs"): on
3x5b's last pass the wall is bombed before the room's four bombs are a target, but only when taking them first would
overflow the bag (5 or more of Link's own). It defers the fight for the bombs, not a fight asked for another reason.

**The other bomb rules in these rooms** (game_map.rs:1086, `BombRules`): `fights_only` (:1093) makes BOMB a weapon
only while the objective is FIGHT (`weapon_bombs_off`, objectives.rs:1356); `treasure_wall_only` (:1120) takes the
weapon bomb away on a step that fights for the room's own bombs (3x5b's last pass); `bomb_budgets` (:1157) gives no
budget to any of the four. With the families' modes (stalfos-keese-gel and wizzrobe `required`, 9x56's step `bombs:
required`, darknut `free` capped to `required` on 3x5b's last pass) all four rooms play BOMB as `required`.

**The mask.** `ItemsConfig::bomb_targets` (crates/env/src/config.rs:863) keeps a `required` family's BOMB to what the
objective leaves through (`route_bomb_targets`, objectives.rs:2826, from the objective's next rooms): a direction is
offered only where the bomb would land in the wall's reach and no live bomb reaches it already
(crates/zelda/src/session.rs:799, `BombTarget::in_reach` and `awaits_bomb`, crates/zelda/src/bombs.rs:29, :40).
In a FIGHT there is no next room, so there is no target and **BOMB is not offered at all while the room is fought**,
at the wall or elsewhere, but for the 10th damage-free kill's bomb (`BombUse::allows`, config.rs:597).
`crates/env/tests/wall_fights.rs` (`off_the_fight_comes_first_and_the_wall_has_no_bomb_in_it`) pins this on the four
walked states.

**The bomb Link doesn't have.** With an empty bag BOMB is offered on demand where a bomb is required to progress
(`CheatLedger::on_demand`, crates/zelda/src/cheats.rs:482; `bomb_required` :233): in a wall room only while the
wall is shut and the objective's target is the wall (`env::objective::wall_is_next`, crates/env/src/objective.rs:233).
Never in a FIGHT ("no 10th-kill bomb and no weapon bomb is ever offered on demand", cheats.rs:17). 1x53 is entered
with no bomb on 59% of visits; its wall's bomb is cheated after the fight (0.60 a visit).

**The rewards** (crates/env/src/critic.rs, values crates/env/src/rewards.rs:14-19). A bomb laid costs
`penalty-bomb-used` 0.25 (:667) and pays `reward-bomb-hit` 0.5 a monster the look-ahead credits it with, clamped at
1.0 (:669), on the step that lays it (`Change::predict`, crates/zelda/src/change.rs:319: the blast played ahead on a
copy of the machine with no input); its hits pay the room's decaying `reward-hit` too (:573). A kill is not paid
apart from the hit that makes it. The wall opening pays `reward-opened-bomb-wall` 0.75 once (:388); the 10th
damage-free kill made by a bomb pays `reward-armed-bomb-drop` 0.75. Nothing pays a bomb for being the wall's and a
weapon at once, and nothing needs to: the order and the mask are what keep it from happening.

**The bomb measures.** A chain's room record counts the visit's bombs (`BombStats`, bombs.rs:101: placed, hits,
misses, damage, the 10th kills; chain.rs:389, JSON `bomb_*`) and the two bomb windows are a calculation over a
replay (`crates/zelda/src/bomb_windows.rs`, `triforce/bomb_metrics.py`: the 10th-kill bomb, the bomb carrier).
Neither said which bomb was the wall's, when it went down, or when the wall opened. §7 adds that.

**Demonstrations.** `triforce/demos.py`: a rule's decisions as (observation, mask, action) rows (`DemoRecorder` :123,
which refuses a masked action), written with their action schema (`save_demos` :158) and refused on another
(`load_demos` :175); `lab.train` clones a task's `demos:` files and `--demos` (triforce/lab/train.py:190, :884) after
`recipe.check_demos` (triforce/lab/recipe.py:138: every key the network reads, no block recorded with its switch
off). The rules are scripts over the env's own actions: `scripts/experiments/r29_demos.py` (`play` :799: the
family's env from the door's state, a rule asked once a decision, only successes kept, BOMB rows written 40 times,
MOVE and WAIT rows without their duration; its 9x20 rule is the old order, the Wizzrobe fighter then `wall_way`
:563), and `scripts/experiments/r27_plan_demos.py` (a network's own decisions under the planner).

**The solved-rooms rule and the takes.** `triforce/solved_rooms.yaml` is "read by the comparison [...] and by
nothing that trains: no reward, task, demonstration or route step reads it unless the owner says so" (its header);
`triforce solved compare` scores passes against an entry's criteria. The owner's takes are filed by
`scripts/owner_takes.py add NAME...` (a queue job) into `replays/owner/<room>/`. For these rooms he allowed more
(decisions 2026-12-03, the lead's record of his answer): scripted demonstrations of his line. A take itself is
compared against, not trained on, unless he says so (backlog).

## 3. The game's rules (zelda-asm)

Frame 0 is the frame B is read.

- **The bomb.** It is put `$10` pixels ahead of Link, facing as he faces (asm:Link_PlaceWeaponAhead), and costs one
  (asm:Bomb_Wield). Fuse `$30` frames (0-47), blast `$18` frames (48-71), clouds `$0C` (72-83) (asm:Bomb_StateTimes,
  asm:Bomb_Update). Link stands still for the first 7 frames and swings again from frame 13
  (asm:Link_UseItem_SetAnimCounter1); one fuse at a time, a second bomb from frame 49 (asm:Bomb_Wield).
- **The blast** is the only state that hurts: `$40`, four wooden-sword hits, to every monster whose middle is under
  `$18` pixels from the bomb's on both axes (asm:Bomb_CheckBombOrFireVsMonster): a square of 47 by 47 pixels of
  monster positions round the bomb's. A monster hit is knocked back and untouchable for about 32 frames. Nothing in
  the bomb harms Link (asm:Bomb_Update): he can stand in his own blast.
- **A Red Darknut** takes no damage from a bomb laid facing exactly against the way it faces at the blast
  (asm:Damage_HandleWeaponHit): a wall bomb laid facing E does nothing to a Darknut walking W at Link. The mask
  offers every facing whose bomb lands in the wall's reach, so the facing is a choice.
- **The wall** is tested once, on the frame the blast ends (frame 72), for a bomb under `$18` pixels from the wall's
  hotspot on both axes: N (`$78`, `$5D`), S (`$78`, `$BD`), W (`$20`, `$8D`), E (`$D0`, `$8D`) (asm:Bomb_TryOpenWall,
  asm:Bomb_WallHotspotsX, asm:Bomb_WallHotspotsY). The door command it starts opens the wall 8 frames later
  (asm:Door_Update): **the hole is there 80 frames after the bomb**, and Link passes it from frame 81. Passing an
  opened wall starts the room change on that frame (asm:Doorway_CheckLink). A knockback ends at the room's bound
  (asm:Shove_MovePixels), so it is a step of his own that takes him through.
- **The streak.** A bomb kill that is the 10th damage-free one arms a forced drop of bombs (asm:Damage_KillMonster),
  whatever the bomb was laid for.

So from the press Link has 73 frames to move in before the wall opens, 41 of them before the blast: time for two or
three sword swings beside the bomb, or to draw a monster into the square.

## 4. The four rooms

Link walks 1.5 pixels a frame; a Stalfos, a Like-Like and a Red Darknut half a pixel. Positions are as the walked
states load them (the route's layout for each door).

- **1x53.** In at (120, 205); the N wall's spot is (120, 109), 96 pixels straight up: 64 frames. The bomb lands on
  (120, 93). The Stalfos start at (128, 141), (144, 125), (160, 93), (160, 157), (192, 109), all east of his line but
  the first, which stands on it. None is in the bomb's square (monster X 97-143, Y 70-116) at the start; the three
  nearest are 9, 17 and 25 pixels outside it, and a Stalfos walks 24 pixels in a fuse, turning toward the chase
  target about half the time when level with it (asm:Wanderer_MoveAndTurn). The earliest wall: bomb at about frame
  70, blast 118-141, open at 150, against today's 803 frames a visit. The five must still die for the key.
- **9x56.** In at (120, 205); the W wall's spot is (48, 141): 72 pixels W and 64 N, about 90 frames on open floor
  (the water rows are not measured here). The bomb lands on (32, 141). Like-Likes at (128, 141) and (144, 125), Zols
  at (80, 157) and (96, 125); the nearer Zol is 25 pixels outside the square. A Like-Like's hold is the room's cost
  today (hurt on 43% of visits).
- **3x5b, last pass.** In at (16, 141); the E wall's spot is (192, 141), 176 pixels along the row: about 117 frames.
  The bomb lands on (208, 141). The two Darknuts start at (208, 141), on the hotspot itself, and (192, 173), 9
  pixels under the square: they are where the bomb goes, which is why a bomb already hits one on 31% of visits. The
  parry rule decides what it does.
- **9x20.** Out of the stairs at (96, 157); the N wall's spot is (120, 109): 24 pixels E, 48 N, about 48 frames. Blue
  Wizzrobes at (48, 173), (160, 125), (160, 189); the red ones appear two to five squares from Link
  (asm:Wizzrobe_Red_AppearOffsetsX), so a Link standing at the wall draws them to it.

## 5. The designs

**(a) The order: the wall first.** Generalise `wall_first_rooms` from "only when the bag would overflow" to "in
these rooms": on a step that leaves a listed room through its own bomb wall, the room is no fight and its treasure no
target until a bomb is laid at the wall; then today's order. Everything else follows from the objective with code
that exists: the target is the wall's spot (the observation's target, the PBRS), BOMB is kept to the wall, the fight
is the FIGHT it was the moment the bomb is down, and the way out is the hole by the time the fight is over.

- *The empty bag.* The objective's target is the wall, so `wall_is_next` holds and the wall's bomb comes on demand,
  one cheated bomb as today (1x53: 0.60 a visit; no more than today, earlier). What changes: that cheated bomb can
  now kill, and a kill by it can be the 10th of a streak and arm four real bombs. It still cannot be laid anywhere
  but in the wall's reach. The alternative is today's order whenever the bag is empty, which leaves 59% of 1x53's
  visits as they are. For the owner (§8, Q2).
- *3x5b's bag logic.* Its floor (fight under 7 of his own, the wall's bomb counted back in) and `wall_first_rooms`
  stand. Listed, the order changes only for 1 to 4 bombs on entering: the wall (one bomb), the fight, the room's
  four, out, with the same count as today's fight, four, wall (in with 4, out with 7 both ways). With 5 to 8 it is
  the wall first already. With an empty bag the order stays today's: the fight's four open the wall and nothing is
  cheated; the rule is general (no wall first on an empty bag where the step takes the room's own bombs).
- *9x56's key.* It appears when the room is clear, so the order is wall, fight, key, out W. The key is the reason
  for the fight; nothing about it changes.
- *Cost and risk.* The push to the wall goes through living monsters that are not targets yet (hits on the way: the
  measure is hearts lost at equal success). After the bomb Link fights beside a wall that opens beside him: a step
  into the hole while a monster lives is a wrong exit (a failed episode in training; in a chain the run goes on and
  the room is not cleared), and the monsters shove him toward it (in this branch's test a Stalfos shoved him N at
  the wall while the fuse ran). The walk (`entry_states walk`) and the explorer play these rooms by the objective
  too: a listed room needs its door walked again. A listed room's step must be one whose BOMB is offered at the wall
  with bombs in the bag (a `required` or `free` family, or the step's `bombs: required`, as all four are): a `tenth`
  family would stand at the wall with monsters alive. The loader cannot check it (the mode is the task's).

**(b) The wall's spot as a second target during the FIGHT.** The kind stays FIGHT and the spot joins the monsters.
As an `obs` target the wavefront leads to the nearest of them, so with a Stalfos between Link and the wall the
observation points at the Stalfos and the wall is never "next"; the push north is not said. As `reward-only` the
network is told nothing about the wall and has only the mask (BOMB lighting up at the spot) and the room's
embedding. Either way the mask and the on-demand rule need exceptions written for a FIGHT with a wall (today both
read the objective's next rooms), and a FIGHT with two goals is a new thing in the observation's meaning. More code,
a weaker signal, and it does not say the owner's line, which is a sequence.

**(c) Rewards.** Today's terms already pay a wall bomb that hits: 0.5 a monster, 0.75 for the wall, 0.25 off for the
bomb. Three candidates, each default off:

- *Kills by the wall's bomb* (`reward.wall_bomb_kill`, built, §6): a value per monster the look-ahead credits the
  wall's bomb with killing, on the step that lays it. It pays waiting for a Stalfos to walk into the square rather
  than bombing on arrival. Risk: Link idles at the wall for a better catch; the look-ahead plays the blast with no
  input, so what his fight draws into the square later is not paid; a kill it predicts that his swing then spoils is
  taken back since 2.0.3.0's settlement (§9, 5).
- *Monsters inside the square at the blast.* The same idea paid 48 frames later, on a step that did not choose it:
  worse credit, and the blast's own hits are what (a) already pays.
- *Time saved.* The frames are already in the discount; `reward.frame_penalty` exists (0). No new term.

The critic's value learns whichever term is on from the returns; the hit head (`hit`, whether an action gets Link
hit) is defined as before and sees new states: the push through live monsters.

**(d) Scripted demonstrations of the owner's line.** A rule in the style of `r29_demos.py`, from the door's walked
state through the family's env with the switch on (without it BOMB at the wall is masked in a FIGHT and
`DemoRecorder` refuses the row): the walk to the wall's spot (the fighter's own planner, a swing where a monster
stands on the line), BOMB toward the wall where the mask offers it (at once, or held until a try on a snapshot
shows a hit: `Env.snapshot`/`restore`), the room's fighter beside the wall but off the doorway's column until the
room is clear, the treasure, out. What it needs: the take, to set the line and the timing; a fighter for Stalfos
(the walks' `Bot` is the base; `RoomBot` plays Wizzrobes, Zols and Like-Likes, `r40_darknut_fighter.py` Darknuts);
2.0.3.0's final observation schema (files are refused across schemas).
How many: the darknut precedent, 150 kept visits a case, cases by bag (none, own) and hearts (the task's draw, full),
seeds 1000 up, the route's layout, only unhit successes kept, cloned at 0.05. They are a third step, if the order
alone does not teach the line.

## 6. Recommended, and what is built

**Recommend (a), the wall first, as route data, tried in 1x53 first; (c)'s kill term as the second arm; (d) only if
those leave the line unlearned.** It is the owner's sentence as an order of objectives, it reuses the machinery of
`wall_first_rooms` and of every crossing to a wall (mask, on-demand bomb, observation: nothing new for the network
to read), and its cost is one question for the owner (the cheated bomb as a weapon). (d) is cleared by his ruling
(§8, 7): scripted demonstrations of his line may be cloned; they stay third because they need his takes and a
Stalfos fighter, and an order that teaches the line alone costs neither.

Built on `wall65`, all off. Since Dec 5 (decisions 2026-12-05 "Stage 1's open choices", the owner: "definitely on
now, don't let teachers learn bad habits then try to train it out of them") routes.yaml lists 1x53 on `d3first`,
and no other room: the first switch is on there.

| switch | default | on |
|---|---|---|
| routes.yaml `bomb_rules: d3first: wall_fight_rooms: [{level, room}, ...]` | absent: no room (shipped since Dec 5: `[{level: 1, room: '0x53'}]`) | the wall first on the listed rooms' steps through their own bomb wall (`GameCompletion::wall_before_fight`, objectives.rs:1166) |
| task `reward: {wall_bomb_kill: V}` | 0, absent from the task's JSON | `reward-wall-bomb-kill`: V a monster the wall's bomb kills (`rewards::add_wall_bomb_kill`), taken back with the bomb's other credit when the kill doesn't land (2.0.3.0) |

and, always on because they change no play: the chain record's `wall_bomb_*` fields and the tools of §7.

Tests: `crates/env/tests/wall_fights.rs` plays the four walked states in chains both ways (off: FIGHT from the
door, no BOMB at the wall, no on-demand bomb, the record empty, the wall after the fight; on: the wall's spot from
the door, BOMB there, cheated only from 1x53's empty bag, FIGHT the moment it is down, no second bomb, the wall open
about 80 frames after its bomb, the record; 3x5b's empty and full bags and 9x20's clips way the same listed or not);
`crates/zelda/src/game_map.rs` (the key loads, 1x53 alone is listed, without the line none is, a room without such a step is refused);
`crates/zelda/src/wall_fights.rs` (the four rooms, the near misses); `crates/env/tests/critic.rs` and
`crates/env/src/config.rs` (the term and the record); `tests/test_wall_fights.py` (the finder, the tasks' JSON, the
tools). No schema changes: no observation column, action or state byte means something else with the switch off,
and with it on the objective only takes values it already takes in a crossing. A seeded legal-action play of the
four rooms and 8x6e (40 seeds, 14,536 decisions, 44 bombs laid: masks, observations, rewards, endings) gives the
same digest on this branch as on its base (`fd6991c5...`).

Not built: the demonstration rule (it needs the take and the switch on in the route data it runs with), any reward
weight. Listed: 1x53 alone (Dec 5).

## 7. What is measured

At equal success (the room left by the wall, the segment's games finished), per room: frames a visit, hearts lost a
visit and the share of visits hurt, bombs used and cheated, the share of visits where the wall's bomb hits a
monster, its kills a visit, the frame it goes down and the frame the wall opens, monsters alive on leaving.

**The goal (the owner, Dec 3) and the fields that measure it**, per 1x53 visit of the chain record:

- *The wall bombed while monsters live* (the goal): `wall_bomb_laid >= 1` and `wall_bomb_laid_alive >= 1` (the
  living monsters when the step that laid the first wall bomb began). Read as the share of visits with both, over
  the visits that hold the fields; `wall_bomb_laid_frame` says how early. Today's order lays it after the fight, so
  `laid_alive` is 0 there (the off arm's baseline). `wall_fights records` prints it as the first wall bomb column,
  `live` (`wall_goal` in `record_rows`), beside `alive`, the mean living monsters over the visits that laid one.
  With the room listed the order all but guarantees it (the wall is the objective until a bomb is down, and the
  bomb comes on demand on the empty bag of about 6 visits of 10), so in an arm with the switch on `live` says the
  order ran, not that the network chose the line: a diagnostic, not the pass (§9, 4).
- *The bonus*: `wall_bomb_hits` (monsters those bombs hit) and `wall_bomb_kills` (those they killed), the table's
  `hit` (share of visits with a hit) and `kills` (a visit). They are the look-ahead's credit on the laying step,
  so a Stalfos that walks into the blast later is missed; `wall_fights passes` on the arm's replays counts those
  as they happen (`wall_bomb_caught`, `_hurt`, `_killed`).
- *The cost, held level*: success out N, frames a visit, hearts lost, `wall_bomb_opened` and `wall_bomb_open_frame`.

- **Chains** (`python -m triforce.wall_fights records RUNS.jsonl`): the table of §1 with the wall bomb's columns
  from the room record's new fields, `wall_bomb_laid`, `_laid_frame`, `_laid_alive`, `_hits`, `_kills`, `_opened`,
  `_open_frame` (`zelda::wall_fights::WallBombStats`, fed by `GameCompletion::wall_event`: a bomb in reach of the
  wall the visit's step leaves through while it is shut). Hits and kills are the look-ahead's own credit on the
  laying step (`look_ahead_hits`: a beam's or a sword's hit landing on that step is left out, which `bomb_hits`
  counts). Records made before this branch show the old columns only.
- **Replays** (`python -m triforce.wall_fights passes FILE|DIR...`, a queue job for many): any replay frame by
  frame, from RAM alone, so a take of the owner's and a chain are measured alike: each bomb of a visit, the wall it
  reaches, the monsters inside its blast and those it hurt and killed as it happened, the frame the wall opened,
  hearts lost. On the owner's Darknut lesson (`replays/owner/darknut/blue_darknut-bombs_with_melee.tfreplay`, 5x05)
  it reads six bombs, their ten hits on Blue Darknuts and the five they killed.
- **Against today**: the table of §1. **Against his takes**: `passes` on each take beside `passes` on the arm's
  replays of the same room; `scripts/owner_takes.py` files and indexes them.

## 8. What waits for the owner

His takes come first ("I want to create a replay of this for you before we do that one, so remind me"): 1x53 with
`emu-zelda.py 1 53 --bombs 1`, then 9x56, 3x5b `--entry W`, 9x20 (the sheet has the commands). To copy into his
scout file:

1. **1x53's key.** The route takes the room's key, and it appears only when all five Stalfos are dead, so leaving N
   with one alive leaves the key. Keep the key (all five die, as today) or give it up there? Without it 1x53 is a
   crossing: push north, bomb, leave, about 3 seconds instead of 13; the route would need its key elsewhere.
2. **The cheated bomb.** Link comes to 1x53 without a bomb on 6 visits of 10 and the wall's bomb is cheated when he
   lays it. Laid first, that same cheated bomb can kill Stalfos (and a 10th kill by it arms four real bombs). Is
   that allowed, or should an empty bag keep today's order (fight, then the wall)?
3. **The hole beside him.** Once the wall is open, a step through it while a monster lives is a wrong exit today (a
   failed episode in training). Should it stay one in these rooms?
4. **9x56.** The wall, the fight, then the key, or the key before the wall's bomb? And is the wall's bomb worth
   holding for the Zols (a Like-Like takes three)?
5. **3x5b.** The wall first with 1 to 4 bombs (same bombs out as today), today's order with none. Right?
6. **9x20.** It fights only on the plain way and the candidate plays the clips way. A take, or leave it out?
7. **Training on his line. Answered** (the owner, 2.0.3.0's rulings): scripted demonstrations of his bomb-wall
   lines are allowed, so (d) may clone a rule written from his takes in these four rooms; the takes themselves stay
   compared against, not trained on (backlog), unless he says otherwise.

## 9. Once the queue opens

All from a frozen worktree per arm (the switch is route data, so an arm is a worktree whose routes.yaml lists the
room). The costs are estimates from round 41's runs and today's queue.

1. **The takes filed** (`scripts/owner_takes.py add NAME...`, express, minutes) and read (`wall_fights passes
   replays/owner/1x53`, seconds): his frames, where and when the bomb went down, what it caught. Done Dec 4: §10.
2. **Today's replays read the same way**: `wall_fights passes` on the candidate's 1000 chain replays, the four
   rooms' windows (one job, one to two hours: Deaths66's like pass over the same replays): the wall bomb's frame and
   catch as they happen, beside the records'.
3. **The door walked with the switch on** (1x53 listed): `entry_states walk` to the doors after 1x53, to see the
   scripted walk plays the new order (minutes). **Done Dec 5** (Fix81Wall, 1x53 listed in routes.yaml, commit
   `40f2b881`): `entry_states walk --route d3first --start-step 65 --source <walk58's carry>/d3first_1_53s_0.state
   --last-step 79` (Walk58's settings: 4 attempts, 6000 iterations, patience 300), 14 doors from `1_43s` to Dungeon
   1's exit `0_37c_v2`, 17 minutes. The explorer's way through 1x53 (114 decisions, replayed): BOMB N at decision 23
   with all five Stalfos alive and an empty bag (the on-demand bomb, cheated), then the fight, out N. At `1_43s`
   against the installed door: bombs 0, keys 3, `$52A` 3, `$50` 2, `$51` 0, `$627` 2, 0x53's kills 15, `$524` 4
   the same; Link's carried hearts `[67, 253]` against `[66, 252]` (4 hearts against 3; the state file is filled
   either way), rupees 9 against 13, and the timers (the frame counter, the long timer, the chase state) differ.
   Dungeon 1's exit `0_37c_v2` against the installed one: bombs 0, keys 2, hearts `[85, 255]`, `$52A` 0, `$50` 1,
   `$51` 0, `$627` 1, `$524` 8 the same; rupees 9 against 13 and the timers differ. The segments after it (from step
   79 on, each started by `r44_segments.py start`, which sets `$524`, `$525`, `$52A`, `$50`, `$627` and the room
   history and reports the bombs and rupees) were not walked again: what they set is the same, and four rupees play
   no part (the shops and arrows top the purse up). Installed with `install --partial` (the 14 doors, the walk
   record's resumption); the audit clean. Between the two, the kills since the last hit differ at some doors (`$50`
   and `$627`: `1_33s` 2 against 0; `1_22c`, `1_23w`, `1_33n`, `1_43n`, `1_44w` 0 against 1): Link was hit in other
   rooms than on the old walk. The curriculum tracks of 261204-gen8 on these doors (goriya's `1_23w` and `1_44w`,
   trap-room's `1_22c`) were explored from the old doors' counts; Stage78 explored them again from the new doors
   (`261205-gen9`). The walk record's resumption
   (`walks."261129-104750".resumed[0]` in `triforce/states/d3first_walk.json`) says `dirty: true` at `40f2b881`: the
   two uncommitted files then were docs alone (Fix81Wall), so the code that walked is the commit's.
4. **Arm A, 1x53 first and alone**: 1x53 listed in `wall_fight_rooms` and no other room, a PPO arm from 2.0.2.0's
   network on the Dungeon 1 keys (round 41's recipe: 100 iterations of 16,384 decisions, about 40 minutes at 700
   decisions a second), then 1000 chains of the Dungeon 1 segment with it and without (minutes each) and
   `wall_fights records` on both. Passing leads with what the run is judged on (§7): 1x53's visits succeed (out N,
   the segment's games finished) no less often and lose no more hearts a visit than without the switch, and their
   frames a visit are compared (fewer is the gain the order is for; more is its cost, reported as such). `live`
   (the owner's goal, §7) is a diagnostic beside them: the switch all but guarantees it, so it shows the order
   ran; hits and kills by the wall's bomb (`wall_bomb_hits`, `_kills`) are the bonus, the part of his goal the
   network has to find for itself.
5. **Arm B**: arm A with `reward.wall_bomb_kill` on stalfos-keese-gel (one more arm, the same cost), if A's wall
   bombs go down with monsters alive but catch none (`wall_bomb_hits` 0), or A fails its pass. It waited for the
   look-ahead's take-back (wall65's review, Dec 3: a swing knocks a Stalfos out of the blast, 5x24's problem, Bombs68,
   `~/zelda/2.0.3.0-bomb-lookahead.md`). 2.0.3.0 built it (Bombs68's option C, the owner, Dec 4): the laying step's
   value with the bomb's prediction less without it, `reward-wall-bomb-kill` included, is taken back when the kill
   doesn't land (`penalty-unlanded-credit`; `crates/env/tests/critic.rs`
   `the_walls_bomb_never_ends_negative_and_its_kill_term_is_taken_back`), and a bomb that opened its wall is never
   net negative. The loader's refusal is lifted.
6. **The other three rooms** listed in the arm that won (one arm on Dungeons 3 and 9's keys).
7. **Demonstrations**, if the line is not learned: the rule written from the take, its files recorded (about 30
   minutes a room), one arm with them cloned.
8. **The generation.** What passed goes into 2.0.3.0's route data and tasks before its teachers train (the walkers'
   group holds stalfos-keese-gel and like-like, darknut and wizzrobe their own: about 6 hours a teacher, trained
   anyway).

## 10. His take of 1x53 (Dec 4): the reference

`replays/owner/1x53/1x53_S_bombs1_seed57007_261204-095614.tfreplay` (filed Dec 4; `emu-zelda.py 1 53 --bombs 1` on
the frozen 2.0.2.0 worktree, replay version 5; the route's layout, `$524` = 4, chase state 0; 5/5 hearts, wood
sword, the one bomb written over the walked state). His words with it: "bomb the wall and the stalfos [...] the
stalfos room isn't 'solved' but you can see the damage done by a well placed bomb. Sometimes the bomb will be more
or less effective on the stalfos, sometimes we have to fight in the middle of the room to get to the top, but the
goal is the same: Hit the wall with a bomb early in the fight and try to catch a few stalfos in the blast."

Read frame by frame (`wall_fights passes`, a queue job, and the RAM; frames counted from his first frame in play):

| | his take | 2.0.2.0 |
|---|---|---|
| frames, in to the scroll N | **252** | 655 median, 535 the fastest tenth, 461 the fastest (200 chains of `~/triforce-shared/replays/2.0.2.0/1000/d1`, the same measure); 803 a visit in `2.0.3.0-takes.md` (the chain records' visit) |
| hearts lost | 0 | 11 hits in those 200 passes; 0.04 hearts a visit (records) |
| bombs | 1 | 1.03 a visit (records) |
| the wall's bomb laid | frame **75**, all five alive | frame 560 median (after the fight) |
| what the bomb caught | **3 Stalfos, all killed** | a Stalfos on 2% of visits |
| the wall open | frame 155 | |
| swings | 3 | 13 a pass |

The line: N up X $78 from the door, one swing at Y $8C (frame 51) into the Stalfos on his column (2 to 1); on N
to Y $7D, the bomb N at frame 75 (laid from (120, 125), it sits at (120, 109): a tile short of §4's, laid from
(120, 109) onto (120, 93); it opens the wall all the same: the blast at frame 123, the wall open at 155). Then off
the bomb's column while the fuse runs: back W to X $61, then E to X $71 facing E beside the bomb's square, where
the three Stalfos converging on him walk into it; a swing at frame 117 kills the hurt one in front of him and its
beam flies on E to hit the fifth at the far wall (frame 150). The blast kills the three. He walks E and beams the
fifth (swing at frame 172, dead at 188), then W to X $7F, N to the top row and out at X $78 through the hole: 252.
All five dead (the key kept), never touched.

**How arm A's measure reads it.** `live` (§7: `wall_bomb_laid` 1, `wall_bomb_laid_alive` 5) holds; `alive` 5;
`wall_bomb_hits` and `_kills` 3 (`wall_fights passes`: `wall_bomb_caught` 3, `_hurt` 3, `_killed` 3). Arm A's pass
(success, hearts, frames) compares to it in frames: his 252 against today's 655. `live` is the order running; his
take says what the bonus looks like when it works: the bomb laid with all five up, the wall's blast catching three.

**How a scripted demonstration (§5 (d)) would follow his line.** From the door's walked state with the switch on:
N on X $78 with a swing where a Stalfos stands on the line; BOMB N as soon as the mask offers it (he laid it at Y
$7D, 75 frames in, all five alive); then not the fight in the doorway's column but a step aside (W, off the bomb's
square) and back facing the bomb, swinging at whatever comes in reach and letting the ones that chase him walk into
the blast; after it the fighter for the rest, beams with full hearts; out N through the hole once the five are dead
(the key). The take sets the line and its timing; the case for a bomb held until a try on a snapshot shows a hit
is his "sometimes the bomb will be more or less effective": he did not wait, he laid it early and fought beside
it. Nothing of this is built (§6); the take is compared against, not trained on.

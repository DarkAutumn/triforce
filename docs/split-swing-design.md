# The split swing, and the sword and wand together: research and action design

The owner (Dec 8, backlog "The split swing: melee one way, beam the other"): a turn after A and before frame 12
swings the blade one way and then the other, the beam leaving in the new facing; the no-boomerang run adds it, and
its reward must be proportional. The owner (Dec 13): "There's a way to swing both the sword and the wand together
[...] Is there any downside to that? [...] the design you choose for sword split swings should be forward looking
enough to understand there might also be the wand involved. What happens with a wand split swing?"

This is the research, in the game, and the action design for the no-boomerang run: the split swing of the sword now,
made so the wand's swing, its split, and the two weapons on one press slot in later without redoing it.

**In short.**

- **A and B on one frame** start both swings, in step: Link is held 13 frames and his shield is off 13 frames, the
  same as a sword or a wand swing alone, and the damage stacks on one frame (the sword's `$10`, `$20` or `$40` plus
  the rod's `$20`). But the magic shot always overwrites the beam on frame 12, so at full hearts A+B trades the beam
  for the magic shot. It is a choice, not something to do every time: the beam lost, the monsters the wand can't hurt
  (the Wizzrobes take nothing from any of its three parts), the book's fire (it burned Link half a heart 4 frames
  after it stood, as he walked on toward the wall he had shot; 31 frozen frames lighting a dark room), the magic shot
  blocking the next beam, and the item screen (124-129 frames a trip) when the wand isn't on B.
- **The split's window** is exact: the blade (frames 4-11) and the rod (frames 0-14) take Link's facing every frame
  and a turn on frame t takes effect on frame t. A turn on 5-11 hits the first side on frame 4 and the second on
  frame t; on 1-4 it is a plain swing the other way; from 12 on the blade stays on the first side. The beam or the
  magic shot takes the facing of frame 12. On the open floor the turn costs nothing: Link's state, his standing still
  and his shield are those of a plain swing, and a reversal turns him off the grid too. At a dungeon door it does
  not: the turn toward the door moves Link mid-swing (a 1-2 pixel step on a one-frame tap, a walk while held).
- **The design:** the swing kinds gain a *form* on the third action head (the per-kind head MOVE and WAIT use for
  their lengths, unused by the swings): SWORD and BEAMS take `PLAIN` or `SPLIT`; WAND, when it comes, takes `PLAIN`,
  `SPLIT`, `+SWORD` (A and B together) and `+SWORD SPLIT`. A split's direction is the side it **ends** on: the way
  the beam leaves and Link faces after; it starts facing the opposite way. No head, mask or joint shape changes (143
  and 352 now; 156 and 384 with WAND, as `docs/hundred-wiring.md` has them). The executor turns on the frame after
  the swing's first hit on the side it starts on (no earlier than frame 5), and with nothing hit there, on the last
  frame a turn still hits the other side (11 for the sword, 12 for the wand). A split pays, by default, 0.85 of a
  plain swing's hit value for each side it hits (1.7 for both, 0.85 for one) and a plain miss's penalty for none; 0.85
  is the lead's starting price, tuned on the run's teacher reads (2.0.5.1's, 0.6 and 2.0, are task settings: 2.5).

The emulator evidence is `crates/zelda/tests/split_swing.rs` (the lab: a named state run into play; the wand, the
book and full hearts given by RAM writes; monsters pinned beside Link every frame (place and knockback written back,
HP set to `$F0` before the run) with the clock on; raw buttons frame by frame; frame 0 is the frame the press is
read, each record the RAM at its end). The numbers in section 1 are its asserts unless marked otherwise
(`cargo test -p zelda --features zcore --test split_swing -- --nocapture`; `split_tables`, ignored, prints the
whole turn-frame table). zelda-asm's `items.md` ("Animation and state values", "Sword", "Magic Rod and Book") had
most of the mechanics already; the lab measures what it did not. Its two rooms: level 2 room `$1E` (red Goriyas,
blocks left, right and above Link's lab place) for the hits, level 2 room `$7D` (no monsters, the floor above Link
open) for the walking.

## 1. The research

### 1.1 A and B on the same frame, the wand on B

asm:Link_HandleInput tests Link's state once, before both buttons: A starts the sword (asm:Sword_Wield), then B the
wand (asm:Rod_Wield), each in its own slot (`$0D`, `$12`), and neither wield tests the other's slot. Both run the
same state machine (asm:Sword_UpdateSwordOrRod) on the same timetable, so they run in step.

Frame by frame (`a_and_b_on_one_frame_start_both_in_step_and_hold_link_no_longer` asserts every state below, for A,
B and A+B alike):

| Frame | Link `$AC` | Sword `$B9` | Rod `$BE` | What happens |
|---|---|---|---|---|
| 0 | `$11` | 1 | `$31` | both placed; the rod already hits (over Link's head, see 1.5), the sword not |
| 1-3 | `$11` | 1 | `$31` | |
| 4-11 | `$11` | 2 | `$32` | the blade's only hitting frames; the rod hits too |
| 12 | `$31` | 3 | `$33` | the beam is made (slot `$0D` first), then the magic shot overwrites it (slot `$12` later) |
| 13 | 0 | 4 | `$34` | Link moves again; the rod still hits |
| 14 | 0 | 5 | `$35` | Link's buttons are read again, but both slots are busy: a new A or B starts from 16 (`a_and_b_apart_...`); the rod hits where state 4 left it |
| 15 | 0 | 0 | 0 | both slots free |

- **Who wins:** both swing. Both slots are busy 15 frames; Link's state is the single swing's (`$11` 0-11, `$31` on
  12, 0 from 13), since both weapons write the same counts to his animation counter on the same frames.
- **The shots:** slot `$0E` ends frame 12 as `$80` (the magic shot) every time, at full hearts too: the sword's beam
  is made first and overwritten in the same frame (asm:Sword_UpdateSwordOrRod@MakeMagicShot overwrites a sword
  shot). There is never a beam with A+B. The book's fire follows the magic shot where it ends, as after a wand swing
  alone.
- **Held:** Link moves on frame 13 holding the way he faces, the same as A alone and B alone: 13 frames standing.
- **The shield** (`exposed.rs`'s lockout; the hundred branches' `shield::down_frames`): Link's state is `$10` or
  more on frames 0-12, 13 frames, the same as a sword or a wand swing alone. (The wand alone is 13 too, not 14-15:
  its frames 13-14 come after Link's state is 0.)
- **Damage on one monster in one frame stacks** (`a_and_b_damage_stacks_on_one_frame`; a Goriya 16 pixels to the
  right, outside the rod's frame-0 area): wooden `$10` / `$20` / `$30` (A, B, A+B), white `$20` / `$20` / `$40`,
  magic `$40` / `$20` / `$60`, all on frame 4. The invincibility timer is tested once before the weapons
  (asm:Collision_CheckMonsterVsWeaponsAndLink), so both land. The exception: a monster inside the rod's frame-0 area
  (zelda-asm `items.md` "Magic Rod and Book") is hit by the rod on frame 0 and is flashing when the blade comes out on
  frame 4: A+B does the rod's `$20` there, where A alone does the sword's damage (`the_split_window`, up then down: the
  monster above takes `$20` on frame 0 and nothing more). That area covers 97% of the blade's facing up, and a strip
  of it facing any other way: 25% left, 15% right, 13% down (docs/wand-swing-study.md 3.1).

### 1.2 The two presses a frame or more apart

`a_and_b_apart_lose_the_second_press`, up held throughout (the way Link faces), the second button pressed once on
frame g:

| Second press on frame | Starts? | Frames Link stands (of 40) | Shield off | Slot `$0E` (printed) |
|---|---|---|---|---|
| 1-13 | no: Link's state is not 0 when it is read | 13 | 13 | as the first weapon alone |
| 14 (the other button) | yes | 15 | 15 | A first: beam on 12, magic shot over it on 26. B first: no beam (the magic shot flies to frame 32) |
| 15 (the other button) | yes | 15 | 25 | the same, one frame later |
| 16 or later (either button; after A+B, either) | yes | 26 | 26 | two full uses |

- The same button again starts only from frame 16 (its slot is busy to 15), the other button from frame 14, and
  after A+B on one frame either button from 16.
- **Frame 14 or 15 is a strange case:** the first weapon's last state changes (frames 13, 14, 15) write Link's
  animation counter 1, so the second use's Link state ends early (0 from frame 16 after a press on 14; `$31`, walking
  but the shield off, from 16 to 26 after a press on 15). The second weapon swings on, about Link, while he walks:
  two swings for 15 frames standing. zelda-asm saw it for A then B; the lab shows it both ways. It is no part of this
  design (it is two presses 14 frames apart, not one action), but it is a question for the owner (section 4).
- In either order a magic shot replaces a beam that still flies or spreads, and a magic shot in flight stops the
  sword's next beam (asm:SwordShot_Make refuses while slot `$0E` is busy).

### 1.3 The downsides of A+B, measured

| Downside | Measured | Evidence |
|---|---|---|
| Frames Link is held | none extra: 13, as A alone or B alone | `a_and_b_on_one_frame_...` |
| The shield down longer | none extra: 13 | same |
| The beam | always lost at full hearts: the magic shot (`$20`, 2.5 pixels a frame, no spread) replaces the beam (`$10`/`$20`/`$40` by sword, 3 pixels a frame) | same; asm:Sword_UpdateSwordOrRod@MakeMagicShot |
| The next beam | a magic shot in flight blocks it: B then A on frame 14 makes no beam on 26 (the shot ends on 32) | `a_and_b_apart_...` (printed) |
| The fire burns Link | half a heart when he walks into it: a swing at a near wall (Link at X `$C0` facing right), then walking on: the fire stands from frame 18 and burns him on frame 22 (`HeartPartial` `$FF` to `$7F`, the full hearts unchanged: beams lost). A point-blank shot leaves the fire 16 pixels from Link, one step away | `the_book_fire_burns_link_walking_after_his_shot`; `split_tables` (t = 12, printed) |
| The fire in a dark room | the book's first fire lights the room: the fade runs 31 frames (frames 32-62 of the swing) and Link, holding a direction, stands frames 33-63; the room is lit after (level 4 room `$30`) | `the_book_fire_in_a_dark_room_freezes_play` |
| The fire and items | it takes and destroys nothing: only slots `$12`, `$0D`, `$0F` and Link take a drop (asm:Drop_UpdateItem); the rod takes drops as the sword does | zelda-asm `items.md` (not measured) |
| The fire's slot | `$10` or `$11` for 79 frames: a bomb replaces a fire, a candle fire needs a free slot, so the book's fire can refuse a second candle fire | zelda-asm `items.md` "Weapon object slots" (not measured) |
| The item screen | the wand must be on B: 64-65 frames to open, 1-4 to step, 59 to close, 124-129 a trip, and as many back to bombs or the candle | `crate::submenu`; zelda-asm `level-7.md` (125-129 frames a choice) |
| Monsters the wand can't hurt | the Wizzrobes (rod untested, shot and fire masked: A+B there is the sword with its beam lost), Ganon (rod untested), the Dodongos (all masked), the Darknut's front, Gohma (all but the arrow) | `wand::hurts` on `hundred` (not measured here) |

So "sword and wand together" is a real option, not a default: it costs no frames and no shield, adds the rod's `$20`
per hit and a shot and a fire where Link has no beam, and loses the beam where he has one. A monster in the rod's
frame-0 area (1.1) loses the blade's hit instead, whichever way Link faces.

### 1.4 The sword's split: the window

asm:Link_HandleInput turns Link during a use (the directions are processed in every state); Link's update runs
before slot `$0D`'s, and the blade takes his facing each frame (asm:Sword_UpdateSwordOrRod), so a turn pressed on
frame t puts the blade on the new side on frame t, before the monsters test it. The beam is made on frame 12 in the
facing of that frame (asm:Link_PlaceWeaponAhead).

`the_split_window` (left then right, and up then down: a Goriya pinned 16 pixels off each side; the opposite way
tapped on frame t; wooden sword; every t from 1 to 15; with and without beams):

| Turn on frame t | The side faced at the press | The side turned to | Beam (full hearts) |
|---|---|---|---|
| 1-4 | nothing | frame 4: a plain swing the other way | the side turned to |
| 5-11 | frame 4 | frame t | the side turned to |
| 12 | frame 4 | no blade; at full hearts the beam, made point-blank, hits it on frame 12 | the side turned to |
| 13-15 | frame 4 | nothing | the side faced at the press |

- **Both sides with the blade: a turn on frames 5-11.** The first side gets frames 4 to t-1, the second t to 11.
- **What the turn costs on the open floor: nothing.** For every t up to 12, Link's state timeline is the plain
  swing's (`$11` 0-11, `$31` 12, 0 from 13), he stands through it, and he faces the new way after. A tap from frame
  13 on is a step: up then down, where the floor below is open, it walks him (left and right are blocked in the
  lab room).
- **Off the grid:** a reversal turns Link between grid points too (asm:Link_ModifyDirOnGridLine case 3), so a split
  needs no grid point (`the_split_works_off_the_grid`: grid offset 2, the turn on frame 8, both sides hit). A
  perpendicular turn would need one (case 5 refuses it 4 pixels or more past it).
- During a use asm:Link_FilterInput does not run (it is inside the state-0 test), so the border bands never drop the
  turn.
- **At a dungeon door the turn moves Link** (`the_turn_at_a_door_walks_link`; level 2 room `$7D`'s south door, on its
  column, the sword facing up into the room, down pressed on frame 5): from Y 197 to 189 (`DoorwayDir` set down to Y
  191; 189 is the bottom floor row) the swing runs, and a one-frame tap (as the executor presses it) steps Link 1-2
  pixels down on frame 5, in state `$11`; held on frames 5-12 it walks him down 1.5 pixels a frame
  (asm:Link_ModifyDirInDoorway runs during a use; zelda-asm `items.md`: "a doorway or the laid ladder can still move
  him"). Deeper in the door's band (Y 198 on) A itself is dropped. From Y 188, and on the open floor, held or tapped,
  he stands. Measured: the south door, the sword, Y 188-205 on the door's column. The other doors, Y 181-187, the
  laid ladder and a cellar's stairs (attack.rs `input_leaves`: Up at Y below `$40` leaves the cellar whatever Link's
  state) are not measured; they are covered by the mask's rule (2.3), not by evidence.

### 1.5 The wand's split

The rod runs the sword's timetable but is tested in every state (asm:Arrow_CheckArrowOrRodVsMonster), frames 0-14,
and in state 5 (frame 14) it stays where state 4 left it. `the_split_window` (the wand and the book; left then right
shown; up then down the same but for the first side, below):

| Turn on frame t | The side faced at the press | The side turned to | Magic shot, the book's fire |
|---|---|---|---|
| 1-4 | nothing (facing left or right) | frame 4 | the side turned to; the fire where it ends (the far wall here) |
| 5-11 | frame 4 | frame t | the side turned to |
| 12 | frame 4 | the shot, made point-blank, hits on frame 12 and ends at once; its fire stands 16 pixels from Link (the pinned monster, held in it, is burned on frames 44 and 76, `$10` each) | the side turned to |
| 13 | frame 4 | frame 13 (state 4 on the new side) | the side faced at the press (that side's monster is flashing: the shot flies through to the wall) |
| 14-15 | frame 4 | nothing | the side faced at the press |

- **The rod sweeps both sides for a turn on 5-13**, two frames longer than the blade.
- **The rod's frame-0 place is over Link's head** (asm:Sword_LinkToWeaponOffsetsX/Y, state 1), whichever way he faces:
  facing up it hits the monster ahead on frame 0 (`the_split_window`, up then down: `$20` on frame 0 for every t);
  facing down it hits the monster *behind* Link on frame 0, before any turn (`the_split_works_off_the_grid`: the wand
  facing down hits the monster above on frame 0); facing left or right it hits one above him, and the high edge of the
  square ahead.
- **The shot goes the way Link faces on frame 12**, so a split's shot goes the way it turned; the book's fire stands
  where the shot ends. A split whose shot is made point-blank leaves the fire one step from Link.

### 1.6 The double split: both weapons and a turn

Both on the same frame and a turn on t (`the_split_window`, "both"): left then right, each side gets the blade and the
rod on the same frames, `$30` on one frame with the wooden sword (frame 4 on the first side, frame t on the second,
for t 5-11); up then down, the side above gets the rod's frame-0 `$20` alone (1.1's exception) and the side below the
`$30`. The magic shot (never a beam) and its fire go the way Link turned; on t = 12 the second side gets only the
shot (`$20`) and the fire, on t = 13 only the rod.

**Is it ever better than the simpler options?** Than the sword's split: yes on the horizontal axis where Link has no
beam and both monsters take the rod (`$20` more on each side, a shot and a fire, no frame or shield cost); not on the
side ahead when he faces up at the press, nor for a monster ahead and 2 pixels or more higher to a side (the rod's
frame-0 hit spoils the blade's, a loss with the white or the magic sword); no at full hearts with a strong sword (the
magic sword's `$40` beam becomes a `$20` magic shot) or against the Wizzrobes (the owner's Magic Breakfast case:
nothing of the wand hurts them, so the double split there is the sword's split with its beam lost). Than A+B without a
turn: where monsters stand on both sides. It is a choice,
like A+B.

## 2. The design (chosen)

### 2.1 The action: a form on the third head, the direction where the swing ends

The policy has three heads per kind: kind, direction given kind (`[B, K, D]`), and a third head given kind
(`[B, K, U]`, `triforce/nets/base.py`), which MOVE and WAIT use for their lengths and every other kind leaves out
(its mask row all false: the head doesn't apply). The swings use it for their **form**:

| Kind | Third head: forms (index) | Buttons |
|---|---|---|
| SWORD, BEAMS (now) | `PLAIN` (0), `SPLIT` (1) | A; SPLIT starts facing the opposite way and turns |
| WAND (later) | `PLAIN` (0), `SPLIT` (1), `+SWORD` (2), `+SWORD SPLIT` (3) | B; `+SWORD` is A and B on one frame |

- **A split's direction d is the side it ends on:** the press faces `opposite(d)` (the first side), the turn faces d
  (the second): the beam or the shot leaves toward d, and Link faces d after. So everything that reads an attack's
  direction as the beam's way keeps reading `action.direction` unchanged: the W7 rule (`beams::shot_dropped`),
  `beams::lined_up_at` and `reward-beam-timed`, `exposed::aimed`, the shield's forecast of Link's facing after. A
  converted network whose PLAIN logits are copied to SPLIT still sends the beam where it chose.
- **Only the opposite:** the owner's case, the one turn the game makes anywhere on the floor (1.4), and the one that
  sweeps two sides of an axis.
- **Why the third head:** a split is the same kind of press with a different ending, so the kind and direction rows
  stay the swing's and only the form is added. The third head is per kind and already exists, so no head, mask or
  joint shape changes: the flat mask stays 143 (`[kind 11 | direction 11×8 | third 11×4]`), the joint 352
  (`kind×32 + direction×4 + third`), and a SWORD split has its joint index already ((2×8 + d)×4 + 1). WAND's four
  forms fill its row of 4 exactly.
- **The mask row:** where SPLIT is offered the kind's third-head row is `[PLAIN, SPLIT]` (indices 0 and 1 true);
  where it isn't, the row stays all false, today's "the head doesn't apply", so a mask without a split is bit for bit
  today's.
- **"Both buttons" belongs to WAND**, not to SWORD: its shot is always the wand's (1.1), its conditions are the wand's
  (on B or the item screen, slot `$12` free) plus the sword's, and its credit is the wand's (`Prediction::rod` on
  `hundred`). SWORD and BEAMS keep two forms; their indices 2-3 stay masked.
- **Rust:** `Action` gains `form: Form` (`Plain`, `Split`; WAND adds `WithSword`, `WithSwordSplit`), `forms(kind)`
  lists a kind's forms in head order, `to_indices`/`from_indices` map the third index to the form for the swing kinds
  as they map it to a length for MOVE and WAIT. Text: `SWORD E SPLIT`, `BEAMS W SPLIT`, later `WAND N +SWORD SPLIT`;
  `Action::parse` reads them. Python's `triforce/actions.py` mirrors it (`FORM_KINDS` beside `TIMED_KINDS`).

### 2.2 The turn: hit, then turn, else at the last moment

The executor plays the press facing `opposite(d)` (`attack::next(kind, opposite(d))`, as PLAIN plays d), then **turns
to d on the frame after the swing's first hit on the side it started on, no earlier than frame 5; with no hit there,
on the last frame a turn still hits the side it turns to: frame 11 for the sword** (the owner, Dec 13: "He should
still turn on the last possible frame to turn if nothing is hit [...] With the last second turn, we would still hit
once making it still a correct choice, just less correct than attacking once the other way would"):

- A first-side hit on frame 4 (the common case: a monster already in reach) turns on 5, giving the second side
  frames 5-11, the most the window allows (1.4).
- No first-side hit by frame 10 turns on 11 (`the_last_turn_frame`): the blade's last hitting frame is 11, and the
  beam made on 12 still leaves toward d, so a near monster on the second side is hit by the blade on 11 and a far one
  by the beam. A turn on 12 would still send the beam, but the blade is out of its hitting state then, so a near
  monster with no beam would be missed; from 13 the beam leaves the first way too.
- **The trade-off:** a second side reached only at the last moment gets one blade frame (11), where the earlier
  draft's cap at frame 8 gave it four (8-11). The cap kept a balance for a monster walking into reach on the second
  side; the owner's rule gives the first side every frame it can have (4-10) before giving up on it, so a split that
  barely misses one side still lands the other: a hit, paid 0.85 V by default, less than the plain swing the other
  way would have paid. That is the right ordering, and the rule here.
- The wand's rod may hit on frames 0-3; the turn still waits for frame 5, so the second side gets the full blade
  frames when both weapons swing.
- Every turn frame 5-11 leaves the beam or the shot toward d (it is made on frame 12).

This is how a player does it ("you hit the attack button, then you press the opposite dpad"): the hit is seen, then
the turn. **The clock is the game's, not the wall's:** the swing frame is read from slot `$0D`'s (or `$12`'s) state
and animation counter, and the first-side hit from the step's frame log (`ledger::FrameLog`, the drops the executor
logs on every real frame, by weapon slot), so a lag frame (the game skips input on one) shifts nothing. The turn's
direction is held from the turn frame until Link's facing is d (one frame unless a lag frame eats it), and never past
frame 12: on the floor Link can't move while his state is `$11` (asm:Walker_Move; `the_turn_at_a_door_walks_link`'s
open-floor case: 8 frames held, no step), and holding it into frame 13 would walk him. **The turn frame** the step
records is the first frame Link's facing is d. A knockback during the swing (asm:Link_HandleInput skips the
directions while Link is shoved) can keep the turn from landing by frame 12: the executor stops pressing at 12, no
turn frame is recorded, every hit counts for the first side, and the beam leaves the first way (what reads the
beam's way after the step reads slot `$0E`'s direction, not the action's: 2.4).

### 2.3 The mask

- **SPLIT is offered for a kind where PLAIN is, where every direction PLAIN offers can also be pressed facing the
  other way** (`attack::plan(kind, opposite(d))` for each offered d: the kind's third head can't drop one direction's
  split, so the rule is all or none), **and where the turn can't move Link:**
  - not held by a Like-Like (`IsLinkParalyzed`) or knocked back (`ObjShoveDir`): the game ignores the turn;
  - not at a dungeon door: `DoorwayDir` set, or Link at the room's bound on a door's side within 7 pixels of its line
    (N: Y `$5D` or less, S: `$BD` or more, X within 7 of `$78`; W: X `$20` or less, E: `$CF` or more, Y within 7 of
    `$8D`), where the turn toward the door steps him into it, spends a key, or leaves by a bombed hole (5.3);
  - on the laid ladder only at 2-13 pixels from its point (`split::LADDER_SPLIT`; the owner's Dec 13 call: the turn's
    1-2 pixel step along it is harmless, the ends lose the ladder), and with an across direction offered only within
    a pixel of the ladder's grid line (farther off that turn reverses; the rule is all or none, so the offer covers
    about a third of the band: 5.3); never where the press or the turn lays the step-ladder beside water;
  - not in the shortcut cave (mode `$C`, not measured); an ordinary cave and the cellars are offered (5.3, 5.4).
- **No monster rule:** a split that can't hit both sides pays less than the plain swing (2.5), so the reward teaches
  when; and the third head is per kind, so a rule by direction (monsters on both sides of *this* axis) can't be written
  in the factored mask anyway.
- **The clock fence** (`fence_clocks`): a split's blade also sweeps the side it starts on, so a lying clock within
  the blade's reach on `opposite(d)` for an offered d masks SPLIT for that kind (clock rooms are few).
- **The beam's drop rule** (W7, `beams::shot_dropped`) needs nothing new: a BEAMS d split's beam leaves toward d, as a
  plain BEAMS d's, so where W7 moves BEAMS W to SWORD W it moves the split with it.
- **The efficacy mask** judges d as today; a split also sweeps `opposite(d)`, which can only add hits. A Darknut's
  parry tests the blade's own direction on the frame of the hit (zelda-asm `items.md` "Animation and state values"),
  so each side is parried or not as a plain swing that way would be.
- **WAND, later:** `PLAIN` and `SPLIT` as `docs/hundred-wiring.md` §3 (the family switch, `wand::ready`,
  `attack::plan_wand`, the item screen able to open, the efficacy mask), SPLIT with the rules above. `+SWORD` and
  `+SWORD SPLIT` also need the sword ready (`weapon_ready(Sword)`: held, no Bubble block, slot `$0D` free) and the
  pressed A to survive the border bands (it does wherever B does: the inner band drops B, the outer both), behind
  their own switch (`items: {wand_with_sword}`), so the 100% run can turn the double press on after the wand.

### 2.4 The look-ahead and the hit credit: sides

The step plays the whole swing (13 frames and the wait to its end), so the blade's and the rod's hits land inside the
step and are seen there; the beam, the magic shot and the book's fire are credited by the look-ahead as today
(`change::LOOK_AHEAD_WEAPONS` has `Beams` and `Magic`; their direction is whatever the game gave them). What a split
adds is **which side each hit counts for**, by time, not by place:

- **A hit before the turn frame** (the blade's or the rod's) counts for the side the swing started on,
  `opposite(d)`; **a hit on or after it, and every hit of the shot and of the book's fire the shot makes**, count for
  the side it ended on, d (the first frame Link faces d, 2.2; none: every hit counts for the first side).
- By time, because the side is what the turn adds: the rod's frame-0 hit lands behind Link when he faces down
  (1.5), which a plain swing gets too; by place it would count as the second side and pay a split 1.7 V for what PLAIN
  gets V for.
- A beam that left the first way (no turn by frame 12): its hits count for the first side, and `reward-beam-timed`
  and `exposed::aimed` read slot `$0E`'s direction after the step.
- **Each credited hit carries its side**, not the step: every `enemies_hit` entry and every look-ahead prediction's
  entries (`Prediction::credited`) are tagged first or second, so `Change::without` (the take-back's rescoring of a
  step without a prediction) drops a side with the hit that made it. The critic counts the sides of the paid hits
  (its `counted` filter).

### 2.5 The reward: proportional

Today a swing that hits pays once per step, whatever it hits (`env::critic::critique_attack`): `reward-beam-hit` =
`REWARD_MEDIUM` × the room's combat decay (0.5 × decay) when beams were available before the step and the beam slot
is active after it, else `reward-hit` = `REWARD_SMALL` × decay (0.25). Call the value that branch pays this step V
(the critic's branch, not the kind: a SWORD whose beam flies pays the beam's V, a BEAMS whose beam was dropped pays
the sword's). A split pays

    one side:   reward-split-swing-hit = split_one_side × V
    both sides: reward-split-swing-hit = split_one_side × V,  reward-split-swing-second = (split_both − split_one_side) × V

`reward.split_one_side` and `reward.split_both` are task settings (2.0.5.1; `env::critic::SPLIT_ONE_SIDE` 0.85 and
`SPLIT_BOTH` 1.7 by default, unwritten in a task's JSON at those values, so 2.0.5.0's tasks are unchanged;
`split_both` is refused below `split_one_side`). 2.0.5.0 trains at the defaults:

| Split | Pays | Against a plain hit (V) |
|---|---|---|
| hits both sides | 1.7 V | more (0.425 against 0.25 without a beam; 0.85 against 0.5 with one) |
| hits one side | 0.85 V | a little less |
| hits nothing | `penalty-attack-miss`, as a plain miss | no more than a miss |

The 2.0.5.1 price (the owner, Dec 15: "Lower the benefit down to .6 instead of .85 for a single sided hit [...] make
it 2x a single hit of the appropriate kind"), ready and commented in `specialists/d3first/_generation.yaml`: one side
0.6 V (0.15 without a beam, 0.3 with one), both sides 2.0 V (0.6 V inside the clamp and 1.4 V outside it: 0.5 and
1.0). A one-sided split now pays clearly less than a plain hit, a two-sided one twice it.

- **The price is the lead's choice, a starting point:** the owner gave 0.8-0.9 as an example ("You are free to price
  this however makes the best play"). It is tuned on the run's teacher reads: how often the teacher splits where a
  split can hit both sides and where it can't, and its hit rates by side (first side, second side, both). A teacher
  that splits where only one side can be hit says the one-side price is too high; one that never splits where both
  can says the both-sides price is too low.
- **The clamp:** a step's rewards are clamped to ±1.0, and a plain BEAMS step with a far kill already reaches it
  (0.5 + `reward-beam-kill` 0.5 + timed 0.1 + distance 0.05), where a both-sides split would clamp to the same 1.0.
  So the second side's share is its own term, `reward-split-swing-second` ((split_both − split_one_side) × V: 0.85 V
  at the defaults, 1.4 V at 2.0.5.1's), added after the clamp
  (`rewards::is_unclamped`, as Manhandla's hands are: "four hands must pay more than one"); the first side's share
  replaces `reward-hit` / `reward-beam-hit` inside the clamp.
- **The take-back:** a second side paid on a predicted beam hit that never lands is taken back whole:
  `rewards::price_predictions` prices a prediction as the step's value minus its value rescored without it, and the
  step's value (`StepRewards::value`) includes the unclamped terms, `reward-split-swing-second` among them, while the
  rescored step, its hit's side gone with it (2.4), pays the second side nothing. A critic test pins it: a BEAMS split
  with a first-side melee hit and a predicted beam hit that never lands is taken back 0.85 V (1.4 V at 2.0.5.1's
  price, `the_split_swings_price_is_the_tasks`).
- The decay is taken once for the step (one combat event, `combat_decay` counts a call), not once per side.
- A side counts when it has a paid hit. A Vire's or a Zol's splitting hit counts (a plain step pays V for it, "the
  hit that splits it pays `reward-hit` whatever weapon"); a split child's hit doesn't: it keeps its own
  `reward-split-child` whatever swing hit it, so a split never pays more for a child than a plain swing.
- Boss hits keep `reward-boss-hit` per hit (a boss is no split's target; the boss branch comes first, as today).
- `reward-beam-kill`, `reward-beam-timed` and `reward-beam-distance` are unchanged: d is the beam's way.
- **WAND later:** the same rule on WAND's V, all four forms; what WAND's V is (the critic's beam branch reads slot
  `$0E` as a sword shot only, so a magic shot's hit falls to `reward-hit`) is `docs/hundred-wiring.md`'s to settle
  (section 4).

### 2.6 The observation

- **Whether a beam would fire is there already:** `link.beams_ready` (index 30: full hearts by the game's test, slot
  `$0E` empty, the sword not locked) and `link.beam_active` (32), and the kind itself: the mask offers BEAMS exactly
  where `has_beams()`, SWORD elsewhere, so a BEAMS split is the split with a beam toward d. Nothing new for the sword.
- **The last action's form** goes in `history`'s third-head one-hot (`h::DURATION`, today set only for MOVE and WAIT):
  PLAIN sets nothing, SPLIT sets index 1 beside `kind_SWORD` or `kind_BEAMS`. Every action a schema 4 network can take
  encodes as today, so the observation schema stays 13 for the sword's split.
- **WAND later:** `docs/hundred-wiring.md` §2's columns (`shot_magic`, `fire_*`, `*_hurts`, `wand_usable`): the
  network must see that `+SWORD` has no beam at full hearts, and it does, the form being WAND's.

### 2.7 The schema and the count of actions

- **Action schema 5** (`ACTION_SCHEMA_VERSION`): the swings' third head has a meaning. No shape changes: 11 kinds,
  the flat mask 143, the joint 352. Legal actions: SWORD and BEAMS each from 4 to 8 (4 directions × 2 forms), 8 more
  in all.
- **WAND later:** one more kind, as `docs/hundred-wiring.md` §4: 12 kinds, the mask 156, the joint 384; WAND 4
  directions × 4 forms = 16 actions. That branch numbers its bump 5; whichever lands second takes 6 (section 4).
- **No conversion (corrected, Dec 13):** the third head is one linear layer over each kind's conditioned features
  (`triforce/model.py`: `duration_head(relu(kind_condition(x) + kind_embedding[k]))`), shared by MOVE's and WAIT's
  lengths, so SPLIT's logit for SWORD can't be given its own prior without moving MOVE's and WAIT's (the first
  draft's "PLAIN's weights with the bias lowered" was wrong). A schema 4 network loads unchanged
  (`OLDEST_ACTION_SCHEMA` 4: identical shapes, SPLIT masked while the switch is off). **A family with the switch on
  refuses at load any network never trained with the split offered** (the lead, Dec 13: the next run is a fresh
  generation): `registry.check_split`, from the checkpoint's `split_swing` stamp (`save_checkpoint`: the saving run
  offered the split), not its schema number, since this code stamps schema 5 on every save. Evaluation, a training
  run's warm start, the lab's `--load`, `--resume`, teachers and record student, and every team slot check it. The
  hit head's SPLIT entries (`u = 1`) start untrained with the rest of a fresh network. WAND, later, the same.

### 2.8 Replays (META)

- `crates/replay/src/format.rs` `mod actions` gains `FORMS`, the third head's names for the kinds that have forms
  (`SWORD`: `["", "SPLIT"]`, `BEAMS` the same; later `WAND`: `["", "SPLIT", "+SWORD", "+SWORD SPLIT"]`), carried in
  each replay's META `actions` beside `DURATIONS`; the `pool` test that checks the arrays against `zelda` checks it.
  `TIMED` keeps its meaning (the kinds whose third head is a length); the third head applies to a kind that is
  `TIMED` or has `FORMS` (`Names::action_text` and the mask listing, which gate the third index on `timed` today).
- DECISIONS store the third byte as they do today: a length for MOVE and WAIT, the form's index for a swing; readers
  print `SWORD E SPLIT`. A replay without `FORMS` has plain swings.
- **`REPLAY_VERSION` 8:** the format bumps on every change so an older reader refuses what it can't read (format.rs's
  rule, and version 5's precedent for WAIT's lengths); an older reader would print a split as `SWORD E` and drop its
  mask bits without a word.
- The MASKS record's `kinds: u16` is unchanged, and it records the split's offer (the third-head row). Why a split
  was refused is not recorded (the refusal is the session's, `split::Refusal`; replays record only env rules that
  block a kind): `tf split-audit` names the reason where it matters (5.4).

### 2.9 The hit head

`aux['hit']` has one logit per joint action (`(k×8 + d)×4 + u`, `triforce/lab/auxiliary.py` `joint_index`): the
SPLIT's are the `u = 1` entries of SWORD's and BEAMS' rows, already in the 352. The danger of a split is the plain
swing's for the frames held (13) and the shield (13); after it Link faces d, as after a plain swing in d. Its labels
come as today (the taken action's health lost; `--try-others` trials can play the split).

### 2.10 Everything else a split touches

- `exposed::lockout` (13) and, on the hundred branches, `shield::down_frames` (13): unchanged for every form,
  measured (1.1, 1.4). `exposed::aimed` and the shield's forecast read d (the beam's way, Link's facing after).
- `fence_clocks` and `swing_takes`: the first side too (2.3).
- `beams::fired` and the critic's beam branch: a BEAMS split fires as a BEAMS does, toward d.
- The critic's miss list: unchanged (a split with no hit is a SWORD or BEAMS miss).
- `VERSION` `REV` + 1, `docs/decisions.md`, the observation and action docs.

### 2.11 How WAND slots in later

Nothing above is redone: WAND is a kind whose third-head row holds its four forms; the executor's press is
`attack::next_wand` (with A added for `+SWORD`) facing `opposite(d)` for a split, its turn the same rule (2.2) on slot
`$12`'s clock, **its last-moment turn on frame 12**: the last turn that sends the magic shot (and so the book's fire)
toward d, the rod being on the new side that frame too (asm:Sword_UpdateSwordOrRod places it by the facing in every state but 5; `the_last_turn_frame`: a far monster turned to on 12 is hit
by the shot; on 13 the shot leaves the first way and only the rod, in its state 4, still hits the new side; from 14
nothing). `+SWORD SPLIT` takes the sword's frame, 11: the blade's last hitting frame, the rod and the shot still
going the new way. The mask is 2.3's; the sides are by time, the magic shot and the book's fire counting for d
(2.4); the reward is 2.5's on WAND's V. The A+B press needs one more care in the executor: both buttons on the same
frame, and on a lag frame both held again (the game reads them only on a frame Link's state is 0, 1.1).

## 3. The designs discarded

- **The direction as the side the swing starts on** (the press's way, the beam the opposite way). It reads naturally
  ("swing E, then turn"), but every beam consumer (W7, `lined_up_at`, `reward-beam-timed`, `exposed::aimed`, the
  shield's forecast) would have to read `opposite(d)` for a split, and W7's per-direction rule could not follow it:
  on a room's left column, a SWORD W split would fire a real beam east and a BEAMS E split would drop its beam west,
  with no per-direction third head to mask either. The end side keeps all of them as they are.
- **New kinds (SPLIT, BEAMS SPLIT, later WAND SPLIT, WAND+SWORD, WAND+SWORD SPLIT).** Five kinds for what is a form
  of three: 17 kinds with WAND, past `policy::MAX_HEAD`'s and the MASKS record's limit of 16; each a kind-head row and
  a direction row copied from the swing's; the mask and the joint growing with each (17 × 32 = 544). The form head
  says the same with no growth.
- **The turn frame as a parameter** (t = 5-11, 7 values). The network can't see a frame's difference coming; the
  outcomes are the same but for a monster arriving mid-swing; 7 times the joint entries and the look-ahead trials.
  The hit-then-turn rule takes the best frame from the game itself.
- **A fixed turn frame** (5, 8 or 11). Frame 5 leaves the first side one blade frame (a monster arriving on frames
  5-11 there is missed); 11 leaves the second side one when the first side was hit on frame 4; 8 splits the blade
  frames four and four but misses a first side that comes into reach on 8-10.
- **A cap at frame 8 on the turn with nothing hit** (this doc's first draft): four blade frames for the second side,
  but a first-side monster arriving on frames 8-10 is missed, and a split that misses the first side by a frame then
  gets the second side's four frames when it could have tried the first side longer. Replaced by the owner's
  last-moment turn (2.2).
- **Any second facing** (the three others, perpendicular included). A perpendicular turn is refused off a grid point
  (asm:Link_ModifyDirOnGridLine case 5), so the action would fail by position; three times the forms; and the owner's
  case is two sides of one axis.
- **The split in SWORD's unused diagonal directions** (NW for "N then S" ...). It would allow a per-direction mask,
  but it gives four directions two meanings in one head row, the mapping is arbitrary, and WAND would need the same
  trick.
- **A fourth head (a split flag).** A new head is network surgery (`policy`, the samplers, the joint ×2) for what the
  existing per-kind third head holds.
- **Two decisions (SWORD, then a turn decision mid-swing).** A step is the whole swing (the executor runs it to its
  end, `run_attack`): a decision inside it breaks the step, the frames, the credit and the hit head's one-action
  danger.
- **Sides by place** (the monster ahead of or behind Link on the hit's frame). The rod's frame-0 hit behind a
  down-facing Link would make a split pay 1.7 V for what a plain swing gets V for (2.4).
- **A+B on every swing (no choice).** 1.3: the beam always lost at full hearts, nothing gained against the Wizzrobes,
  the fire's burn and the dark-room freeze, the item screen. A form the network chooses.
- **"Both buttons" as a SWORD form.** Its shot, its conditions and its credit are the wand's (2.1), and at full
  hearts it would make BEAMS mean "no beam".
- **A separate observation column for the split** (`history.split`). The third-head one-hot says it, scales to WAND's
  four forms, and needs no observation schema bump.

## 4. Open questions for the owner

1. **The price, 0.85 V a side**, the lead's starting price: both sides 1.7 V, one side 0.85 V, then tuned on the
   teacher reads (2.5). Answered Dec 15 for 2.0.5.1: one side 0.6 V, both 2.0 V (`reward.split_one_side`,
   `reward.split_both`).
2. **The turn rule:** hit, then turn (from frame 5), else on the last frame that still hits the other side (11; 12 for
   the wand), as you asked. Anything else?
3. **The mask:** SPLIT offered wherever the plain swing is (the reward teaches when), or only with monsters on both
   sides of some axis (fewer wasted tries early, but by kind, not by direction)?
4. **The schema numbers:** the split is action schema 5 here; `hundred-wire` names WAND's bump 5 too. If the 100% run
   lands next, one bump and one conversion could carry both (WAND masked off for the no-boomerang run). Which order?
5. **The starting odds** for SPLIT: decided Dec 13, no per-kind prior; the next run is a fresh generation (2.7).
6. **The "walking swing"** (1.2): the other button 14 frames after the first swings a second weapon while Link walks,
   for 2 more frames standing, not 13. A WAND form for it later, or leave it?
7. **Perpendicular splits** (up then left), only on a grid point: wanted ever?
8. **The book's fire on Link** is priced already (a hit's penalty, and the beams lost); the dark-room freeze (31
   frames) is counted in the run's frames. Anything more for the double press?
9. **WAND's V** (2.5): what a wand hit pays is the wiring's to decide; the split's share applies to it either way.
10. **The split along the laid ladder**: decided Dec 13, offered away from its ends (2.3, 5.3).
11. **Cellars**: decided Dec 13, offered (5.4).
12. **A network that never trained with the split, with the switch on**: decided Dec 13, refused at load (2.7). This
    includes a warm start from such a network and a teacher that is one, so the run's first generation trains from
    scratch or from split-trained parents.

## 5. Built and proven (Dec 13)

The owner (Dec 13): "be sure that the turn always happens. IE that we nailed the correct frame in every direction. And
that it was offered in the right places." Built on this branch, off by default (`items: {split_swing}`); proven by the
emulator tests below, a counterfactual audit on complete 2.0.4.0 games, and a play-identity check.

### 5.1 What is built

- **The action** (`crates/zelda/src/actions.rs`): `Form` (`Plain`, `Split`) on the third head of SWORD and BEAMS,
  `Action::split(kind, d)`, `ActionMask::allow_split`/`allows_split`; text `SWORD E SPLIT`. Action schema 5, with
  `OLDEST_ACTION_SCHEMA` 4: a schema 4 network loads and acts unchanged (identical shapes; its SPLIT entries are
  masked while the switch is off). Python mirrors it (`triforce/actions.py`, `registry.schema_problem`); a family with
  the switch on refuses a network never trained with it (`registry.check_split`, 2.7).
- **The rule and the mask** (`crates/zelda/src/split.rs`): `swing_frame` (the swing's frame from slot `$0D`'s state
  and counter: the game's clock, so a lag frame shifts nothing), `turn_now` (2.2: after the first side's hit, from 5;
  else 11), `refusal`/`allow_splits` (2.3, with 5.3's evidence), `SplitPlay`.
- **The executor** (`Executor::run_attack`): a split presses facing `opposite(d)` and turns by `turn_now`, holding the
  turn until Link faces d (never past frame 12); the step records the turn (`OptionResult::split`).
- **The credit** (`Change::split`, `Change::split_sides_hit`): sides by time (2.4); a predicted shot's side goes with
  its prediction, so the take-back (`rewards::price_predictions`) prices `reward-split-swing-second`.
- **The switch** (`env::config::ItemsConfig::split_swing`, `Session::set_split_swings`), the critic's price
  (`reward-split-swing-hit`, `reward-split-swing-second` unclamped, `reward.split_one_side` 0.85 and
  `reward.split_both` 1.7 by default), the history's
  third-head column (SPLIT sets index 1; PLAIN nothing).
- **Replays**: version 8, META `actions.forms`, `SWORD E SPLIT` in names and mask listings.

### 5.2 The turn in every direction (`crates/zelda/tests/split_directions.rs`)

Played by the executor (`Session::act` with `Action::split`), the clock on so monsters stand where they are put:

| Case | N | S | W | E |
|---|---|---|---|---|
| A monster in reach on each side: the turn (frame), the hits (frame) | 5; first 4, second 5 | 5; 4, 5 | 5; 4, 5 | 5; 4, 5 |
| Nothing on the first side, a monster in reach on the second | 11; second 11 | 11; 11 | 11; 11 | 11; 11 |
| Full hearts, nothing near, a monster 48 pixels out on the second side | 11; the beam leaves the second way, its predicted hit credited to the second side | same | same | same |
| A Darknut on the second side facing Link / facing away | 11; parried / hit on 11 | same | same | same |

Off the grid (grid offset 2, N and S) and beside the W wall (pressed into the wall and away): turn on 5, hits on 4 and
5. With the switch on the mask offers the split on the open floor for whichever of SWORD and BEAMS is offered, every
direction; off, never. In each case Link faces d after.

### 5.3 Ladders, doors, caves, cellars and edges (`crates/zelda/tests/split_places.rs`)

Measured, not assumed (the owner: "Are you sure no ladders and door is the right approach?"). Every spot reached by
walking; at each, a plain swing and four splits (the turn tapped on frame 5, held 5-12, tapped on 11, held 11-12),
each compared with the plain swing from the same spot. No hearts were lost and nothing wrapped in any run.

| Place | What the split does | Verdict, and the mask |
|---|---|---|
| **The laid ladder, along it** (4:0x30's water row crossed N and S; 4:0x01's and 1:0x33's pools crossed W and E; the overworld river in 0:0x17) | It swings, turns on the pressed frame, and the blade sweeps both sides: yes, he can double swing along the ladder. But the ladder hands back the movement the swing freezes: every tapped turn steps Link 1-2 pixels toward d (held, up to 12), in 160-204 of 164-212 tries per crossing; within a pixel of either end the step puts the ladder away or lays it again | **offered at 2-13 pixels from the ladder's point** (the owner, Dec 13: the step is harmless); refused near the ends. `split_directions.rs` `the_split_along_the_laid_ladder_away_from_its_ends` walks six crossings (laid N, S, W, E, dungeon and overworld): wherever the mask offers it, the executor's split in every offered direction turns, keeps the ladder out and moves Link at most 2 pixels |
| The ladder, across it | On a grid point (or 1 pixel off) it works; farther off a grid point the turn across the line is a reversal and steps Link back along the ladder | offered within a pixel of the grid line; farther off refused, and with it the along-split at that spot (all or none per kind) |
| **An open door**, on its line at the room's bound or past it (N Y up to `$5D`, S from `$BD`, W X up to `$20`, E from `$CF`) | The turn toward the door steps Link into the doorway (tapped 1-2 pixels; held, through it) and sets `DoorwayDir`; away from it, it works | **misbehaves: refused** at the bound |
| An open door, 1-24 pixels into the room on its line, and lines 8 pixels beside it | works in all four directions | **offered** (the design's first 8-pixel strip refused these: now offered) |
| A locked door at its bound | the turn toward it spends a key and opens the door (the plain swing doesn't) | refused (the same bound rule) |
| A bombed hole at its bound | the turn toward it leaves the room on the turn's frame | refused (the same rule) |
| A shut shutter, any distance | works | at the bound refused by the door rule (harmless spots), elsewhere offered |
| Deep in a doorway (the outer border band) | A is dropped: no swing, plain or split | nothing to offer |
| **A cave** (0:0x2f: under the person, under a fire, to Y `$D5`) | works in all four directions; past Y `$D6` A is dropped | **offered** |
| A cellar (1:0x7f: the stairs from Y `$54`, the column, the floor) | works top-down; in the side-view item cellars the audit's no-turn spots (3:0x0f) are the lock case (no turn, no step: harmless) | **offered** (Dec 13; the audit's 12,164 cellar pairs: 5.4) |
| The shortcut cave (mode `$C`, its stairs a warp on a grid point) | not measured: no audited game swung a sword in any cave | refused |
| **Overworld edges** (the start screen's W, E and N exits, 0:0x67's S exit) | inside the outer band works and leaves on the same frame as the plain swing; in the band A is dropped | **offered**: no rule needed |
| The screen wrap | the turn is a reversal, not the sideways press the wrap needs: it never wraps | **offered** |
| Held by a Like-Like, or knocked back | the game reads no direction: no turn | refused |
| Off a grid point, a direction across Link's line | Link can't face it (the plain swing's own limit) | refused by the press check (all or none) |

The door rule's width came from the audit (5.4): faults with Link up to 4 pixels off the door's line at the bound,
none from 5 pixels off; on the line, none from 1 pixel in from the bound. The rule refuses within 7 (a grid step).

### 5.4 The counterfactual audit on real games (`tf split-audit`)

Six complete wins of the 2.0.4.0 official set (`u-s1-1000-r` 1001, 1013, 1025, 1033, 1043, 1058: every level, the
ladder rooms 4:0x30, 1:0x33 and 4:0x01, every door-heavy dungeon). At each of their 36,994 decisions with the sword
held and Link in play (13,420 more had no swing at all), the machine is taken into a session with the split on; for
each ending direction it records the mask's offer and plays the split and the plain swing toward `opposite(d)` from
the same state, whatever the mask says. A split **works** when it starts facing `opposite(d)`, turns on the rule's
frame (2.2, with Link's lock: no turn and no step when the lock ends first is right), and its blade faces d from the
turn to frame 11, with nothing the plain swing didn't do: no mode or room change, the same end position, the ladder
and `DoorwayDir` as they were, no hearts, keys or bombs lost beyond the plain swing's (positions from the press, so
the executor's own grid walk before it, the same for both, counts for neither). On the laid ladder a 1-2 pixel step
that keeps the ladder is accepted (the owner's call, 2.3). A fault that is the fight's (knocked back, hurt, held by a
Like-Like) with the plain swing knocked back, hurt or held too is **hit (both)**; where only the plain swing was hit
the split dodged, no fault (216 pairs). 147,976 pairs; run 7, the final mask on branch `swing`
(`~/zelda/research/split-audit/run7/summary.md`):

| Place | Pairs | Offered and worked | Offered and misbehaved (FP) | of them not the fight's | Refused, would work (FN) | Refused, would misbehave | Hit (both) | Neither swung |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Open floor | 114,152 | 107,477 | 182 | 43 | 2,821 (ladder-laying 2,515; direction 306) | 106 | 3,186 | 380 |
| Door strip | 13,928 | 7,088 | 8 | 3 | 4,875 (door 4,407; ladder-laying 451; direction 17) | 1,032 | 319 | 606 |
| The laid ladder | 4,460 | 1,187 | 9 | 0 | 2,648 | 482 | 80 | 54 |
| Cave or cellar | 12,176 | 12,162 | 0 | 0 | 2 (direction) | 0 | 12 | 0 |
| Overworld edge | 1,308 | 979 | 1 | 0 | 150 | 0 | 0 | 178 |
| Screen wrap | 892 | 604 | 1 | 0 | 133 | 0 | 3 | 151 |
| Held or shoved | 1,060 | 0 | 0 | 0 | 167 | 1 | 97 | 795 |
| **All** | **147,976** | **129,497** | **201** | **46** | 10,796 | 1,621 | 3,697 | 2,164 |

**What the audit drove** (run 1, the first mask, to run 7):

| Run | Fix | FP | FP not the fight's |
|---|---|---:|---:|
| 1 | the first mask (an 8-pixel strip on a door's line, all caves and cellars refused) | 4,612 | 1,629 |
| 3 | the door rule from the evidence: at the bound, within 7 of the line (frees ~4,000 pairs 1-24 px into the room); caves offered, cellars and the shortcut cave refused; the judge splits the fight's faults out | 1,030 | 675 |
| 4 | the turn only while Link's use state locks him (415 pairs had him out of the lock on frame 11, the turn walking him 1-2 pixels); refused where the press or the turn lays the step-ladder (97 pairs stepped him onto it) | 436 | 96 |
| 5 | the ladder test at the grid points beside an off-grid Link (4:0x31, X 135); a Like-Like's hold judged as the fight's | 387 | 49 |
| 6 | Dec 13: the ladder offered at 2-13 from its point, the cellars offered; the judge: a dodge is no fault, a hold's late turn (`held-late`) the fight's | 346 | 191 |
| 7 | no door rule in a cellar (660 cellar pairs on the floor line Y `$BD` read as a S door); the judge measures from the press (run 6's 145 "position" faults were the executor's grid walk before it, the same in both swings) | 201 | 46 |

**The 46 left are none of the mask's:** a death mid-swing or both swings carried off the same way (0:0x3c and 0:0x3f,
the plain swing too: 29 with start-facing, 5 more as the carry-aways' turn records), and fewer bombs after the split
than after the plain swing with no fight (12; [INFERENCE] a drop the plain swing's blade picked up). The 3 frame-12
turns of run 5 were traced: a Like-Like grabbed Link on frame 10 (`$512` set), the game ignored the press on 11 and
took the held turn on 12; the plain swing was grabbed alike (the fight's, `held-late`). **The 155 fight-only FP** are
the split's own risk: Link hit while the plain swing wasn't, its shield turned the other way; the hit's penalty and
the hit head price it.

**The laid ladder:** offered at 1,187 pairs, all within a pixel of the grid line (distance 7-9 either side of the
point: the across rule refuses the rest, 2.3), and all worked; its 9 FP are fights. 5 offered pairs lost the ladder,
as the plain swing did; 10 moved Link more than 2 pixels, all knocked back. Refused and would misbehave: 482 (Link
stepped at distance 0-1 and 14-15, the ladder lost 46, a doorway or room change 8). **Cellars:** 12,173 of 12,188
offered, 12,162 worked, the rest fights.

**The FN, explained:** the door rule refuses the kind at the bound whatever d (toward the door 898 of 1,549 pairs
faulted, away 91 of 1,284, across 4 of 2,785: the factored mask can't offer the split only away from the door); the
ladder's across rule (2,648: the along-split works there, but an across direction is offered and would reverse) and
the ladder-laying test beside water (conservative: about 3,000 FN for about 100 faults); "direction" (about 520): the
plain swing itself isn't offered that way; can't turn (167) and press (27) as the design says.

### 5.5 The play-identity check (`scripts/experiments/split_identity_compare.py`)

Team 2.0.4.0 (`gen4-one/u-s1`), `triforce eval-chain --runs 32 --parallel 16 --first-seed 0`, each model's act mode
(`temperature:0.5+relax:16`), twice on the reference build (r44-int at `817423cd`, worktree `swing-ref`) and once on
this branch with the switch off. 32 complete runs, 3,120,783 frames:

- **every replay's INPUTS (every button of every frame), MASKS, TARGETS, REWARDS, STATES, EDITS and CHEATS byte for
  byte, every decision's chosen action, and every other per-run record field identical;**
- the network's floats (DECISIONS' values and distributions, EVENTS, the run records' `surprisal` and `act_entropy`
  sums) differ in their last bits, exactly as the reference differs from its own second run (the same sections and
  fields: the machine's run-to-run noise, not the branch's).

So today's networks play as before with the switch off: the same 17 of 32 games won, every frame the same.

Again on main's line (branch `swing`, from main `51accda5`, Dec 13), the reference main itself: 8 runs from seed 0,
547,053 frames, the same verdict, identical (the reference against its own second run: floats only); 3 of 8 won on
each build (`~/zelda/research/split-identity-swing/`).

### 5.6 The post-training audit (for the no-boomerang run)

After the run's first teachers train, scan their replays for every SPLIT decision where Link didn't swing the second
way, or the turn frame differed from the rule's:

    tf split-audit taken REPLAY... --out ~/zelda/research/split-audit/<run>.json

It plays each replay and judges each recorded SPLIT from its own frames (the press facing the opposite of d, the turn
to d, its swing frame against 2.2's rule, the blade facing d from the turn to frame 11), with counts by room and
examples. A clean run reads 0 failures; any failure is a mask or executor bug to fix before the next generation.

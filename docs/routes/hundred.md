# hundred: the owner's 100% route of the first quest

## The owner's definition (Dec 11)

**100% means these items only; nothing else is required** (the owner, Dec 11, through the lead):

- all heart containers;
- all Triforce pieces;
- the Magical Sword and the Magical Boomerang;
- both bomb upgrades;
- the Bow and the Silver Arrows;
- the Red Candle;
- the Recorder;
- the Letter;
- the Magical Rod and the Book of Magic;
- the Raft and the Ladder;
- the Red Ring;
- the Magical Key;
- the Power Bracelet.

- **No magic shield** ("No magic shield required!"); the blue ring and the blue candle are not required either.
- **Potions are optional and not routed.** They may be bought, never taken in place of a heart container (the owner:
  "If you have the letter, we can go a screen west of d9 (or something [...]) and buy a potion if we have extra
  rupees, but it's not normal to route that, and with the red ring on the d9 route it's not needed"). The letter is
  still got.
- **Rupees:** "We never farm rupees. We expect a certain amount to drop per route, but if they are needed to buy things
  they are always routed via rooms that provide them, like caves."

## The owner's route (Dec 11)

His words: "100% route. Ish. I might have skipped things, but let me know and I'll go look in a bit. Dungeons share
deviations from the norm other than the items [...] The routes are obvious within the dungeons for them." His order,
verbatim:

> d3 · d4: 0x11 go E to 0x12, not north to 0x01 · world wrap for heart · north for dock heart · rupees in 3d ·
> d2: 4e -> 4f -> 3f -> 3e kill moldorm · ox2c heart · 0x2d rupees · letter · 0x0f rupees · blue candle · d5 ·
> Whistle to d4 · grab heart continaer on way to d1 · rupees ox48 · d1 - no boomerang (already have magic) ·
> screen wrap ox27-> ox26 -> ox25, buy arrows · grab bracelet · grab magic sword · d6 · ox23 warp - middle to ox79 ·
> ox7b heart · ox6b rupees -> screen wrap S to N (puts you in the top of the screen with your items and life) ->
> ox6c (walking up in the top of the scren) -> ox6d, clip through the barrier · d8 (book and key, though I shouldn't
> have to remind) · oxd4 buy meat · whistle to d3 · ox62 rupees · d7 · go one screen south (can't warp whistle from
> d7 entrance on overworld) · warp whistle to d1 · d9.

"oxd4 buy meat" is 0x4d (the owner, Dec 11: "There's a shop in ox4d, under the bottom right burned tree (trees not
lining the walls)").

## The route

`triforce/routes.yaml` `hundred` ("The route as data" below), 362 steps; `python zelda-map.py --route hundred` draws
it. It is d3first's steps wherever his line says nothing, his lines where he gives them (the leg from Level 4 to Level
2 is d2first's: the wrap inside 0x55, 0x51's and 0x60's wrap exits, 0x5f, the raft to 0x2f, 0x3e's wrap exit into
0x3d), and inside the dungeons the item rooms: the magic boomerang (2:0x4f, his 4e → 4f → 3f → 3e), the bomb upgrades
(5:0x17 by 0x06 S and 0x16's E wall; 7:0x48 by 0x59 W and 0x58 N), the rod (6:0x75 under 0x09), the book (8:0x6f
under 0x7c) and the magic key (8:0x0f under 0x1f), the red ring (9:0x00 under 0x07) and the silver arrow (d3first's),
Level 1 without the boomerang.

The step numbers of the sections from here to "The route as data" are the old draft's (338 steps, in
`draft_routes.yaml` until Dec 25). Their claims about the game are `scripts/experiments/hundred_walks.py`'s walks
("walked") or arithmetic; the walk of the route itself is under "The route to the end".

| Leg (steps) | His line | Rooms |
|---|---|---|
| 0-30 | d3 | d3first's start, Level 3, the walk to Level 4 |
| 31-50 | d4: 0x11 E to 0x12 | d3first's Level 4 to 0x11, then 0x11's E bomb wall, 0x12 (5 Vires, the E shutter), Gleeok, the piece. 0x01's key is left |
| 51-87 | world wrap for heart; north for dock heart; rupees in 3d | 0x45 raft, 0x55 (wrap) W to 0x51's wrap exit, 0x50, 0x60's wrap exit round the world into 0x5f (the ladder clip, the heart); 0x4f, 0x3f, the raft to 0x2f (the take-any heart), back; 0x3e's wrap exit into 0x3d (the Armos: 30); 0x4d, 0x4c, Level 2 |
| 88-99 | d2: 4e -> 4f -> 3f -> 3e kill moldorm | 4e E, 4f (3 Blue Goriyas: the magic boomerang; the N bomb wall), 3f (4 bombs), 3e (the Moldorm for its key), then d3first's 2e, 1e, 0e, 0d |
| 100-122 | ox2c heart; 0x2d rupees; letter; 0x0f rupees; blue candle | 0x4c, 0x4d, 0x3d, 0x2d W, 0x2c (bomb wall, take-any heart), 0x2d (bomb wall: 30), 0x1d, 0x1e N to 0x0e (the letter), 0x1e, 0x1f, 0x0f (100), back, 0x0d, 0x0c (the shop: the blue candle, 60; the wrap exit), 0x0b |
| 123-149 | d5 | d3first's Level 5 with 0x06 S, 0x16, 0x17's old man (12 bombs), back |
| 150-160 | Whistle to d4; heart on way to d1; rupees ox48 | the recorder to 0x45, the raft, 0x55, 0x56, 0x46, 0x47 (the burned tree's take-any heart), 0x48 (the burned tree: 30), 0x38, 0x37 |
| 161-178 | d1 - no boomerang | d3first's Level 1; 0x44's 3 Red Goriyas need not die |
| 179-195 | screen wrap 0x27 -> 0x26 -> 0x25, buy arrows; bracelet; magic sword | 0x38, 0x28, 0x27 (wrap W), 0x26 (wrap out of its solid W edge), 0x25 (the shop: arrows, 80), 0x24 (the Armos: the bracelet), 0x23's E part S, 0x33, 0x32, 0x31, the gravestone of 0x21 (the magic sword), 0x31, 0x32, 0x22 |
| 196-217 | d6 | d3first's Level 6 with 0x29 N, 0x19, 0x09 (fight, block), the rod, back |
| 218-227 | ox23 warp; ox7b heart; ox6b rupees, wrap S to N, ox6c along the top, ox6d through the barrier | 0x22 S, 0x32 E, 0x33 N by the left opening, 0x23's W part (the rock, the shortcut cave's middle stairs), 0x79, 0x7a, 0x7b (bomb wall, take-any heart), 0x6b (the burned tree: 100; the wrap S to N), 0x6c, 0x6d (Level 8) |
| 228-251 | d8 (book and key) | 0x7e W, 0x7d (Manhandla), 0x7c (fight, block), the book, back; d3first's 0x6e, 0x5e, 0x4e; 0x3e N (wall), 0x2e, 0x1e (Gohma), 0x1f (fight, block), the magic key, back to 0x3e; d3first's 0x3f, the tunnel, 0x4c, Gleeok, the piece |
| 252-260 | buy meat (0x4d); whistle to d3; ox62 rupees | 0x6d N, 0x5d, 0x4d (the bottom right tree: the shop, the food, 100), the recorder to 0x74, 0x73, 0x63, 0x62 (the burned tree: 100), 0x52, 0x42 (the pond) |
| 261-284 | d7 | d3first's Level 7 with 0x59 W, 0x58 N, 0x48's old man (16 bombs), back; every key door opens with the magic key |
| 285-294 | one screen south; warp whistle to d1 | 0x42 S to 0x52, the recorder to 0x37, d3first's 0x38, 0x28, 0x27, 0x17, 0x07, 0x06, 0x05 (rock wall) |
| 295-337 | d9 | d3first's Level 9 with the red ring (0x16 S, 0x26, 0x27, 0x17, 0x07, the cellar 0x00, back); 0x56 crossed, not fought (the magic key) |

## Against his item list

**Every required item is on the route**, from the ROM data (zelda-asm/docs/levelblock-ow.md, the level documents):

| Item | Where | Step |
|---|---|---|
| Raft, Ladder | 3:0x0f, 4:0x60 cellars | 15, 39 |
| Magical Boomerang | 2:0x4f, when its 3 Blue Goriyas die | 93 |
| Letter | 0:0x0e's open cave (cave `$18`, first quest) | 111 |
| Bomb upgrade 1 | 5:0x17's old man, 100 | 130 |
| Recorder | 5:0x04 cellar | 134 |
| Bow | 1:0x7f cellar | 170 |
| Power Bracelet | 0:0x24, under the Armos at (E0,80) | 185 |
| Magical Sword | 0:0x21's gravestone cave (cave `$13`, 12 containers) | 191 |
| Magical Rod | 6:0x75 cellar | 206 |
| Book of Magic, Magical Key | 8:0x6f, 8:0x0f cellars | 231, 242 |
| Bomb upgrade 2 | 7:0x48's old man, 100 | 265 |
| Red Candle | 7:0x4a cellar | 275 |
| Red Ring, Silver Arrows | 9:0x00, 9:0x4f cellars | 307, 322 |
| Triforce pieces | Levels 3, 4, 2, 5, 1, 6, 8, 7 | |

Not required but bought for the route: the blue candle (0x0c: the trees of 0x47, 0x48, 0x6b, 0x4d, 0x62 before the
red candle), the wood arrows (0x25: Level 6's and Level 8's Gohmas), the food (0x4d: Level 7's hungry Goriya). The
boomerang of 1:0x44 is not taken (his line), though the map's item count lists 0x44's treasure for any route that
crosses the room.

**All 16 heart containers.** The first quest's overworld has five (the ROM's take-any caves of quest 1, cave `$11`:
0x2c, 0x2f, 0x47, 0x7b; and the room item of 0x5f at (C0,90); 0x06, 0x20 and 0x3a are quest 2 only). His five lines
take exactly them:

| His line | Room | How | Step |
|---|---|---|---|
| world wrap for heart | 0x5f | 0x60's wrap exit round the world, the ladder clip to (C0,90) | 59 (plain way 72) |
| north for dock heart | 0x2f | the raft N from 0x3f's dock, take-any cave | 76 |
| ox2c heart | 0x2c | bomb wall, take-any cave | 106 |
| on way to d1 | 0x47 | burned tree (the blue candle), take-any cave | 156 |
| ox7b heart | 0x7b | bomb wall, take-any cave | 224 |

With the eight bosses' (Levels 1-8) and the 3 Link starts with: 16. Nothing is missing.

**Hearts at the magic sword cave: 12, exactly the 12 it needs.** 3 + Level 3 + Level 4 (5) + 0x5f + 0x2f (7) + Level 2
(8) + 0x2c (9) + Level 5 (10) + 0x47 (11) + Level 1 (12). The map's count agrees (`tests/test_zelda_map.py`).
Entering each level: Level 3 with 3, Level 4 with 4, Level 2 with 7, Level 5 with 9, Level 1 with 11, Level 6 with 12,
Level 8 with 14, Level 7 with 15, Level 9 with 16 (d3first: 3, 4, 5, 7, 8, 9, 12, 13, 14 in its order 3, 4, 1, 2,
5, 7, 6, 8, 9).

**"oxd4 buy meat" is 0x4d** (the owner's answer): the ROM's room 0x4d has a tree tile object at (D0,A0), the bottom
right one, hiding cave `$1F` (person `$79`: magic shield 90, food 100, heart 10). Walked: the blue candle's fire from
(D0,BD) facing N burned it, its stairs led into the shop, and the middle ware was the food for 100 (101 → 1 rupees).
It lies two rooms N of Level 8's door (0x6d N, 0x5d N) and the recorder is played there to Level 3. The other food
shops: 0x34 (cave `$20`, 60, an Armos; reached by d3first's dock warp, not on his route), 0x46 and 0x12 (100).

## The rupee budget

**The owner's decision (Dec 15):** "Add 0x28's tree. We take that one. For now we don't add the 10 rupee other
ones. 10 rupees aren't worth the time. For the 100% route, we rely on some rupee drops." So 0x28's tree (30, walked)
is on the route at its crossing after Level 1; 0x56's tree (10) and 0x4e's Armos (10) are not; **the rest comes from
the rupees Link picks up in play.**

Purchases his route forces, from the ROM's cave wares (levelblock-ow.md "Caves"): the blue candle at 0x0c (cave
`$1E`: 60), the first bomb upgrade (100), the wood arrows at 0x25 (cave `$1D`: 80), the food at 0x4d (`$1F`: 100), the
second bomb upgrade (100): **440**, and one rupee an arrow (Level 6's Gohma 1, Level 8's Gohma 3, Ganon 1). His rupee
rooms and 0x28: 0x3d (cave `$21`, Armos: 30), 0x2d (`$21`, bomb: 30), 0x0f (`$22`, open: 100), 0x48 (`$21`, tree: 30),
0x28 (`$21`, tree: 30), 0x6b (`$22`, tree: 100), 0x62 (`$22`, tree: 100): **420**, and Level 8's Manhandla in 0x7d
leaves 5 (a forced fight).

| Event | Rupees | Purse, no pickups | Pickups needed by then |
|---|---:|---:|---:|
| 0x3d Armos | +30 | 30 | |
| 0x2d rock wall | +30 | 60 | |
| 0x0f | +100 | 160 | |
| **0x0c blue candle** | −60 | 100 | 0 |
| **5:0x17 bomb upgrade** | −100 | 0 | 0 |
| 0x48 tree | +30 | 30 | |
| 0x28 tree | +30 | 60 | |
| **0x25 arrows** | −80 | **short 20** | **20** |
| Level 6's Gohma, 1 arrow | −1 | **short 21** | **21** |
| 0x6b tree | +100 | 79 (with 21: 100) | |
| Level 8: 0x7d's 5, the Gohma's 3 arrows | +2 | 81 (102) | |
| **0x4d food** | −100 | short 19 (2) | 21 |
| 0x62 tree | +100 | 81 (102) | |
| **7:0x48 bomb upgrade** | −100 | short 19 (2) | 21 |
| Ganon, 1 arrow | −1 | short 20 (1) | 21 |

**21 rupees picked up by Level 6's Gohma, 20 of them by 0x25, close the whole route** (the owner's "about 22");
nothing after needs more (the purse then runs 0 → 100 → 102 → 2 → 102 → 2 → 1, never near its cap of 255). The
purchases before 0x25 never run short. Each arrow shot on a Pols Voice (his reminder: 8:0x4c, 8:0x1f) needs one
more.

**How often real play has them (a rough read, Dec 15, `hundred_walks.py drop_rupees`, job #7617):** 2.0.4.0's games
on the new route (harvest `261214-gen6h`, 300 arrivals a door), d3first's purse before its first purchase less the cave
rupees its flags show taken (0x3d's 30, 0x0f's 100): what it picked up in play (drops, and any rupees lying in
rooms) over Levels 3, 4, 1, 2 and 5 and their legs, the dungeons his route has done by 0x25.

| Where (d3first) | Arrivals | Min | Quartiles | Median | Max | 20 or more | 21 or more | 30 or more |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0x0b, out of Level 5 | 300 | 17 | 32, 44 | 38 | 61 | 98% | 98% | 84% |
| 0x34, set down by the dock warp | 300 | 12 | 32, 44 | 38 | 61 | 97% | 97% | 81% |

So **about 2-3% of runs would reach 0x25 short** (by a few rupees: the lowest had 12-17) and have the rest cheated
there (`requires_rupees` tops a short purse up, counted). Rough: d3first's overworld legs differ from his, his route
adds Level 2's 0x4f and 0x3e and Level 4's 0x12 fights, and only runs that got that far are counted.

Not taken (walked, for a later change): 0x56's tree 10, 0x4e's Armos 10, 0x13's rock wall 30 (+4 rooms, a bomb),
0x67's 30, 5:0x57's 5. Food at 0x34 (60) would save 40 but is off his route; 0x26, crossed by his wrap, sells food
(cave `$1F` behind a bomb wall at (30,50)) at the same 100, before Level 6, where the purse is shortest.

An option some runs use (outside our one-life rule, so only noted): the money-making game at the start (0x1f's cave,
and others of cave `$16`), resetting the console when it does not pay.

## Keys

**3:0x4b's key is left on this route** (the owner, Dec 15: "For the extra key, the extra key is 3x4b. [...] We go the
north route to grab bombs in 3x4a. This leaves an extra key. [...] in the 100% route we should skip the 4b key.
[...] The any% route is still using that key, the 100% route isn't."). The route's own 3:0x4b step says `treasure:
skip`; d3first's steps, its shared Dungeon 3 block and its ledger are unchanged (d3first's 3:0x4b step was never in a
block: each route writes its own way into Dungeon 3). 3:0x4b's W key door stays on the way (0x4b W → 0x4a for its four
bombs): **0x7b's
key pays it**, so Link enters 0x4a with none and leaves Dungeon 3 one key lower than before all the way to the magic
key. 9:0x56 is crossed, not fought: its step says `treasure: skip` too (after the magic key, no count changes).

`scripts/experiments/r40_route.py hundred-ledger` (the `key_events` logic of d3first's ledger) counts the keys over
the route's own steps and map; `tests/test_game_map.py` pins it. A key door costs one the first time it is passed from
either side; 1:0x73 N opens free by the door trick; from the magic key (step 257) no door costs one. The lowest count
in each level: 2 in Level 1, 2 in Level 5, 1 in Level 6, 0 in the others; none runs short.

| Step | Room | Event | Keys after |
|---:|---|---|---:|
| 7 | 3:0x7b | its key | 1 |
| 10 | 3:0x4b | the W key door (its key left) | **0** |
| 12 | 3:0x49 | its key | 1 |
| 17 | 3:0x59 | the E key door | **0** |
| 33, 35 | 4:0x51, 0x40 | their keys | 2 |
| 36 | 4:0x30 | the E key door | 1 |
| 41 | 4:0x31 | the N key door (plain way: 0x30 N) | **0** (0x01's key left by his 0x11 E) |
| 89, 92, 95 | 2:0x7e, 0x4e, 0x3e | their keys (0x4e by his 4e E, the Moldorm's) | 3 |
| 128, 129 | 5:0x06, 0x16 | the S key door, 0x16's key | 3 |
| 132 | 5:0x06 | the W key door | **2** |
| 140 | 5:0x66 | its key (the way back) | 3 |
| 145, 147 | 5:0x27, 0x25 | 0x27's key and W key door, 0x25's W key door | 2 |
| 163 | 1:0x73 | the N key door: the door trick | 2 |
| 165-168 | 1:0x53, 0x33, 0x23 | their keys; 0x33 N and 0x23 W key doors | 3 |
| 174, 176 | 1:0x43, 0x45 | 0x43 E key door; 0x45's key and N key door | **2** |
| 196 | 6:0x79 | the W key door | **1** (0x7a's key, and its fight, still not needed) |
| 199, 203 | 6:0x58, 0x29 | their keys; 0x29's N key door | 2 |
| 204 | 6:0x19 | the N key door | 1 |
| 214, 215 | 6:0x2d, 0x2c | 0x2d's key; 0x2c N | 1 |
| 236 | 8:0x5e | its key | 2 |
| 237, 239 | 8:0x4e, 0x2e | the N key doors | **0** |
| 242 | 8:0x0f | the magic key | 0 |
| 264-277 | 7:0x58, 0x38, 0x18, 0x1b | key doors: the magic key | 0 |
| 297 | 9:0x56 | its key left (`treasure: skip`) | 0 |
| 300-316 | 9:0x14, 0x16, 0x63 | key doors: the magic key | 0 |

**No dungeon runs short before the magic key, with no key to spare.** The lowest count in each level: 0 in Levels 3,
4, 2 (on entry) and 8, 2 in Levels 5 and 1, 1 in Level 6. **Level 8's spare key is gone**: 0x2e's N door takes the
last one, and the magic key is two rooms later (0x1e, 0x1f's cellar). Every key the route takes is needed; a key
wasted on a wrong door anywhere from 3:0x4b to 8:0x2e (the price of 5, decisions 2026-12-13) leaves Link a door short
before the magic key. The plain way of Level 4's island spends the same key as the clip way.

## The tricks

- **0x27 → 0x26 → 0x25.** Walked Dec 15 by buttons (the E wrap's frame table): see "Walked".
- **0x6b's wrap S → N, the top of the screen to 0x6c, 0x6d through the barrier.** Walked by buttons and by the engine
  (Dec 15, branch `vwrap`; zelda-asm/docs/mechanics.md "The vertical wrap and the status bar"; `vwrap_probe.py`,
  `crates/zelda/tests/vwrap.rs`). **The barrier is the edge of the status bar in 0x6d, as the owner remembered: Link
  cannot walk S out of it; a block clip S gets him back onto the play area.** Step by step:
  - **0x6b, the S wrap:** only from X `$B8` of the bottom opening (X `$B0`-`$D0`): Down onto Y `$D5`, two more frames
    (Y `$D8`, offset 3, fraction `$00`), Right one frame, then Down: Link passes the bottom bound and stops at Y `$2D`
    on the 63rd Down frame, over the status bar ("puts you in the top of the screen with your items and life": he is
    drawn over the hearts). From `$B0`, `$C0`, `$C8`, `$D0` he stops at `$E5`, below the screen. There he plays: the
    sword and the candle work facing E or W, not facing N or S (the border mask); no monster reached him in 1200
    frames.
  - **E along the top into 0x6c:** on Y `$2D` he walks E to 0x6b's E edge and on into 0x6c at X `$00`. 0x6c's wall
    (columns 10-11) stops him at X `$38` on every row of the band, so the top of 0x6c is crossed by a second wrap:
    from X `$10`, the W wrap (Left to X `$05`, Up one frame, Left) puts him at X `$F8`; up that column to Y `$0D`
    ("walking up in the top of the screen"), W one step to X `$F0`, E into 0x6d at (`$00`, `$0D`).
  - **0x6d, the barrier:** over the status bar he reaches X `$00`-`$88` and the columns X `$18`-`$28` down to Y `$2D`,
    where walking S stops on every column (120 frames of Down move nothing: the tree line above the play area). **The
    block clip S at X `$28`** (Up to Y `$1D`, Down to `$25`, two frames, Right one frame, Down) puts him 8 pixels in, at
    Y `$35`; E one step to X `$30` and S walks into the play area at the N opening's corridor (X `$30`), down to row 4
    (Y `$5D`), W of the tree. The clip also works at X `$20` (then E twice), not at `$18`; a skip E across X `$28` on
    Y `$2D` works as well. From (80,5D) the fire facing E burns the tree (the stairs show about 100 frames after B).
    A second way out of 0x6d's band, found by the route's objective in the engine (`crates/zelda/tests/vwrap.rs`):
    the band's own W wrap from its W edge (X `$00`-`$10` on Y `$05`/`$0D`) lands at X `$F8`, and from there the
    band reaches the N opening at X `$C0` and the play area E of the tree, d3first's burn spot (the walk ended there;
    the steps between are the path search's, by the game's lookup, not traced frame by frame).
  The engine: game.yaml's `hundred` entries of 0x6b, 0x6c, 0x6d (`hud: true`, the E exits of 0x6b and 0x6c left over
  the status bar); `CLIP S` at 0x6b's X `$B8`, `CLIP W` in 0x6c's band, `CLIP S` at 0x6d's edge at X `$28` only (from
  `$20` E is open on Y `$2D` already, so a clip there leads nowhere new, the dungeon block clip's rule), offered there
  only; the path search walks the band (`zelda::room::BAND_ROW`), so the route's objective leads the way.
- **0x23's middle stairs to 0x79.** Walked (Dec 11, earlier draft): 0x23 is two parts that do not join; from 0x33's
  left opening into the W part, the rock at (30,90) pushed up from (30,9D) with the bracelet, the stairs at (40,90),
  the shortcut cave's stairs at X `$50`, `$80`, `$B0` lead to 0x49, **0x79**, 0x1d.
- **"Whistle to d4"** (out of Level 5, pieces of Levels 2-5, the index on Level 1): walked, two plays facing down
  (SS) land in 0x45 (window 63 frames), as d3first's.
- **"whistle to d3"** (0x4d after Level 8, every piece but Level 7's, the index on Level 4): walked, one play facing
  S lands in 0x74.
- **"go one screen south ... warp whistle to d1"** (0x52 after Level 7, all eight, the index on Level 3): walked, two
  plays facing W (WW, a turn first) land in 0x37 (window 70 frames). N and E step the index up, S and W down. He comes
  in by the N edge, where the game drops the press; with his own tile as the target no game of the relay's 1,000 took the
  one step S (Dec 26), so the target there is the nearest place where the recorder plays (`macros: {whirlwind_spots}`).

## Walked

`scripts/experiments/hundred_walks.py`, queue jobs #6232, #6263, #6275, #6281 (Dec 11, the earlier draft), #6310
(this route), and the scout's #7583-#7586 and #7596 (Dec 15, `scout_shops`, `scout_wraps`, `scout_coast`,
`scout_d2`; `~/zelda/research/hundred-scout/README.md`). From d3first's route states or the dungeon probe, with what
the route holds there written by RAM; monsters emptied every frame while Link walks (the tile objects kept): **no
fight, crossing or heart is measured.**

| What | Walked |
|---|---|
| 0x47's tree from above, (B0,8D) facing S: the take-any heart (5 → 6) | yes (#6281) |
| 0x48's tree from the W, (B0,5D) facing E: 30 | yes (#6281) |
| 0x56's tree from (A0,BD) facing N: 10 | yes (#6281) |
| 5:0x16's E wall, 0x17's old man: 100, 12 bombs | yes (#6263) |
| 7:0x48's old man: 100, 16 bombs | yes (#6263, entered by the probe) |
| 0x24's Armos from the W side: the bracelet | yes (#6281) |
| 0x23's two parts, the rock, the shortcut cave to 0x79 | yes (#6281) |
| 0x7b's rock wall from (90,5D): the heart (13 → 14) | yes (#6281) |
| 0x6b's tree from (80,BD) facing N: 100 | yes (#6281) |
| 0x6b's S wrap at X `$B8`, E over the status bar, 0x6c's band wrap, 0x6d's barrier and its block clip S, 0x6d's tree from the W (80,5D) facing E, into Level 8 | yes (Dec 15, `vwrap_probe.py`, `hundred_walks.py bracelet`; `crates/zelda/tests/vwrap.rs`) |
| 0x4d's bottom right tree from (D0,BD) facing N, the shop's food (100) | yes (#6310) |
| The recorder out of 0x0b, at 0x4d, at 0x52 | yes (#6310) |
| 0x0c's shop: the blue candle (60 → 0, `InvCandle` 1); then CLIP E from (E0,65), the wrap exit into 0x0b at (F0,65) | yes (#7583) |
| 0x0e from 0x1e N: the letter cave, the middle ware (`InvLetter` 1), back S | yes (#7583) |
| 0x2d's rock wall from (50,5D) facing N (4 → 3 bombs): 30; N into 0x1d | yes (#7583) |
| 0x28's tree from (D0,BD) facing N: 30 | yes (#7583) |
| 0x62's tree from the E, (A0,5D) facing W (its N side is not walkable from 0x63): 100; N into 0x52 | yes (#7583) |
| 0x4e's Armos from below, (A0,8D) facing N: 10 | yes (#7583) |
| 0x27's E wrap by buttons (rest at X `$E0`, Right to `$EB`, Up one frame, Right to `$00`, Left): wraps on every row it can reach, Y `$55`-`$8D`; the W part's X `$00`, Left into 0x26 at X `$F0`. **Rows `$75`-`$8D` (tile rows 7-10) land on 0x26's open middle; `$55`-`$65` land in a closed pocket of 0x26 (only N free), `$6D` on a cell with N and S only** | yes (#7584, #7596) |
| 0x26's E wrap onto its solid W edge, Left into 0x25 at X `$F0`: rows `$75`-`$8D` (tile rows 7-10), the only rows from which X `$E0` is reached | yes (#7596) |
| 0x25's shop: the wood arrows, the right ware (80 → 0, `InvArrow` 1); W into 0x24 | yes (#7596) |
| 0x24's Armos from the E side, (F0,7D) facing W: the bracelet (`InvBracelet` 1); W into 0x23's E part | yes (#7596) |
| The coast leg on this route's state (5 containers, the raft, the ladder, 1 key, no boomerang): the raft to 0x55, CLIP E inside 0x55 to X `$00` on row `$85`, W through 0x54, 0x53, 0x52, 0x51's wrap exit (CLIP E from (E0,75)) into 0x50, S, 0x60's wrap exit (CLIP E from (E0,85)) into 0x5f at (F0,85), CLIP W (the ladder clip, 38 frames): the heart container (5 → 6) | yes (#7585, #7596) |
| 0x5f N, 0x4f, 0x3f, the raft to 0x2f's take-any heart and back | d3first's own steps (its trained play); the scout's walker did not find the dock's spot |
| The lake leg: 0x3f W, 0x3e's wrap exit (CLIP E from (E0,85)) into 0x3d at (F0,85), its Armos from below, (90,8D) facing N, the cave; S 0x4d, W 0x4c, N 0x3c | yes (#7596; the 30 was not paid, d3first's state had already taken 0x3d's secret, which d3first's own play takes) |
| Level 2 by his line (the probe into 4e from S): 4e's key on the way, E into 4f, the magic boomerang at (78,8D) (`InvMagicBoomerang` 1, `IsRoomAllDead` set once the Goriyas were emptied), the N wall from (78,6D) (2 → 1 bombs), 3f from S, its bombs at the centre (1 → 5), W into 3e, the Moldorm's key at the centre (3 → 4), N into 2e | yes (#7586) |
| Level 4's 0x11 E wall, 0x12 (the Vires, then the block for the E shutter), Gleeok's 0x13, 0x03 | the level document's route (level-4.md "Route" steps 15-18, trace; no fight) |
| The rod (6:0x09's block, cellar 0x75), the book (8:0x7c, cellar 0x6f), the magic key (8:0x1f, cellar 0x0f), the red ring (9:0x07, cellar 0x00) | the level documents' whole-level walks (level-6.md, level-8.md, level-9.md, trace, Nov 13; fights skipped) |

## Which section's support each step needs

| Steps | What | Section |
|---|---|---|
| 121, 184, 254 | the blue candle (0x0c), the arrows (0x25), the food (0x4d's shop under a tree) | HundredShop |
| 80 (plain way 84), 108, 115, 158, 225, 258 | the rupee caves (Armos, bomb walls, open, trees) | HundredShop (the economy: game.yaml cave rooms for 0x48, 0x6b, 0x62, 0x0c, 0x25; 0x3d's is d3first's own) |
| 111 | the letter | HundredShop |
| 130, 265 | the bomb-capacity men | HundredShop |
| 206, 231 | the rod; the book | HundredWand |
| 185, 221 | the bracelet under 0x24's Armos (from the E); 0x23's rock and the shortcut cave | HundredBracelet |
| 242 on, Levels 7 and 9 | the magic key; every key door after it | HundredKey |
| — | no magic shield on this route | HundredShield: nothing |
| 93 | the magic boomerang | none of the five: the boomerang's own action |
| 182-183 | 0x27's and 0x26's wraps (walked): game.yaml's 0x26 W `wrap: true, span: [7, 10]` and 0x27 W `wrap_in: [7, 10]` | none of the five: game.yaml (the engine's `zelda::clips` has both kinds) |
| 225-227 | 0x6b's vertical wrap, the top of 0x6c, 0x6d's barrier | built (VWrap, Dec 15): game.yaml `hud`, `zelda::clips` (the vertical wrap, the band's wrap and block clip), the band in the path search |
| 150, 254, 286 | the recorder chain of this order (0x0b SS, 0x4d S, 0x52 WW) | none of the five: the whirlwind macros |

## Fights and time (estimates)

Fights his route adds to d3first's: Level 2's 0x4f (3 Blue Goriyas) and 0x3e's Moldorm, Level 6's 0x09 (3 Blue, 2 Red
Wizzrobes), Level 8's 0x7d (Manhandla), 0x7c (Darknuts, Gibdos), 0x1e (Gohma, 3 arrows), 0x1f (Pols Voices,
Darknuts), Level 9's 0x07 (Wizzrobes) and the bomb waits of the ring detour; it drops 9:0x56's fight. Level 7 comes
with 15 containers, the magic sword and the magic key (d3first: 9, the wood sword). No white sword: his route does
not take it (it is not on the list).

**Time [estimate]:** d3first's golden race is 32:03 and its median win 33:56, about 420 frames a step. His route is
317 steps on the clip way (+42), its wraps replacing d3first's two dock warps and one whirlwind, and the added fights
above: about 5-7 minutes more, **a golden run near 38 minutes, a median near 41**. Unmeasured.

## The route as data (Dec 22)

**The route is `hundred` in `routes.yaml`**: 362 steps with its stretches' plain ways, from the game start to Zelda.
(Until Dec 25 its first part was `hundred-a` beside a draft in `draft_routes.yaml`; both names are gone.) Its start
states are its own (`states: hundred`), from `python -m triforce.entry_states walk --route hundred`. What the first
part needed:

- **3:0x4b's key left** was refused by the loader (a step leaving a key room by its locked door with the key
  skipped: the key cheat would have waited for the room's key for ever at 0 keys). The cheat now waits only for a
  key the step takes (`zelda::cheats::key_need`); `d3first` and `d2first` have no such step, and their step lists
  are byte for byte what they were.
- Level 4's block was split so that the three routes share what they play alike: `dungeon-4` (to the island),
  `dungeon-4-key` (0x11 N for 0x01's key: `d2first`, `d3first`), `dungeon-4-gleeok` (every route).
- game.yaml: `hundred` joins `d3first`'s own entries of 0x76 (the wrap), 3:0x4a, 3:0x69 (the line) and 0x3d (the
  Armos cave); its own entries tag the rooms only it plays (2:0x4f goriya and 2:0x3f trap-room first), and its own
  tasks list them (`specialists/hundred/`, "The states' home" below; the loader's cross-check lets a route's own
  task list the rooms only that route tags). The families' own files, which every `d3first` task reads, do not name
  them: no any% task changes for a 100% room. Each tag is the lead's or the owner's to change.
- No plain way for the lake (0x3e's wrap exit into 0x3d only): none is built any more (the owner, Nov 18). Its
  `bomb_rules:` are d3first's (the lead, Dec 25, as the default until the owner says otherwise) but for the numbers
  ("The bomb numbers" below): the general rules,
  and the room exceptions of the rooms it plays for d3first's purpose (3:0x5b, 3:0x59, 4:0x31, 4:0x32); a later
  room's exception joins with its step, only where its purpose here is d3first's (9:0x56's wall fight is not: the
  magic key leaves its key).
- **2:0x4f's N wall is a route wall** (Dec 25): `requires_bombs: true` on the route's own game.yaml entry, as every
  room whose wall a route leaves through has it. Without it the path search had no way N (a bomb wall is passed only
  in a `requires_bombs` room) and the walk's task offered no BOMB, so the walk failed there; with it the wall is
  opened by Link's own bomb where he holds one and by a granted, counted one where he doesn't.

### The route to the end (Dec 25, branch `hundred4`)

The owner (Dec 25, "The two networks"): the 100% code is built now, nothing trains for it yet. The legs, and what each
needed beyond d3first's data:

| Leg | Steps | What it needed |
|---|---|---|
| Level 2 out, 0x2c's heart, 0x2d's rupees | 98-109 | 0x2d's rock wall, its bomb need and its cave, as the route's own entries |
| the letter, 0x0f's rupees, the blue candle | 110-125 | `waypoint: letter`; the caves of 0x0e and 0x0c; d3first's line through 0x1e and 0x1f |
| Level 5: the recorder, the first bomb upgrade | 126-153 | `waypoint: bomb-upgrade`; the block `dungeon-5` in three; 5:0x16 and 5:0x17 |
| 0x47's heart, 0x48's rupees, Level 1 (the bow) | 154-184 | the whirlwind out of 0x0b; 0x48's cave; the cheated blue candle on for the route |
| 0x28's tree, the wraps of 0x27 and 0x26, the arrows, the bracelet, the magic sword | 185-205 | 0x27's `wrap_in` and 0x26's wrap exit; the caves of 0x28 and 0x25; the item under 0x24's Armos as an objective |
| Level 6 with the rod | 206-227 | `waypoint: wand` on cellar 6:0x75; the block `dungeon-6` in three; 6:0x19 and 6:0x09 |
| the shortcut from 0x23 to 0x79, 0x7b's heart, 0x6b's rupees, 0x6c along the status bar | 228-242 | the shortcut cave's three stairs (`zelda::rocks`) and the rock's push; the caves of 0x7b and 0x6b |
| Level 8 with the book and the magic key | 243-266 | `waypoint: book`, `magic-key`; the block `dungeon-8` in four; 8:0x7d, 0x7c, 0x2e, 0x1e, 0x1f |
| the food at 0x4d, the whistle to Level 3, 0x62's rupees | 267-279 | the shop of 0x4d and its whirlwind; 0x62's cave |
| Level 7 with the second bomb upgrade and the red candle | 280-303 | 7:0x58 and 7:0x48; the block `dungeon-7` in three |
| 0x42 S to 0x52, the whistle to Level 1, the way to Level 9 | 304-313 | 0x52's whirlwind |
| Level 9: the red ring, the silver arrow, Ganon, Zelda | 314-361 | d2first's ring detour, d3first's way to Ganon |

**Walked from power on to Zelda's room** (`python -m triforce.entry_states walk --route hundred`; first Dec 22-25, the
installed walk Dec 26, on the console's second timing): all 354 doors of the clip way and of the plain ways, each
entered from the machine the walk itself carried there. At all of them Link held exactly what the route's data gives
the step. From 8:0x7c on (step 245) it was walked again the same evening, when five steps of Level 8 stopped being
fights. What the explorer did not play by itself:

| Where | How |
|---|---|
| 3:0x59 (step 13), 4:0x32 (38), 2:0x4f (91), 5:0x05 (137), 5:0x66 (144) | the fight ended by the game's own deaths (the sparkle), then crossed by the explorer |
| 0x21 out of the cave (step 202) | a script: S on the W side, where any%'s games leave (docs/routes/d3first.md) |
| 9:0x61 to its stairs (step 338) | the block clip by `scripts/experiments/r44_clip61.py`'s way, unhurt |
| 9:0x42, Ganon (step 360) | a scripted fighter, unhurt from the half heart the walk had left; its actions are in the walk's record |

What the walk found wrong and what was fixed: 0x24's Armos hid the bracelet from the objective (the side it may be
touched from was asked only of an entrance); the families of 0x48 and 0x28 never held the candle, so their trees could
not be burned (`triforce.route_tasks` turns it on in the tasks of the families whose trees the route burns).

**The walk proves the route and its states, not that a network can play them**: its search is given the bomb and the
candle a step needs whatever the family's task says (`entry_states.step_config`). So it opened 0x2d's and 0x7b's rock
walls, whose families bomb for the 10th kill alone, and a network's games stood before them (the relay, Dec 26: 1 of
1,000 through and 0 of 1,000; since then `bombs: required` on both steps). What a network is offered is
`crates/env/tests/route_actions.rs`: every step of this route and of any% that needs a bomb, a fire, the recorder, an
arrow, food or a push has it on its spot under its family's own task.

**The route enforces its items** (the owner, answer 6: "it should be impossible to get that far and not have all of
the items"). `items: all` on the route (`zelda::route_items`): on entering each step Link must hold exactly
what the steps before it give of the 100% list beyond the progress every route keeps (triforce pieces, sword, bow,
raft, ladder, recorder, red ring, silver arrow): the heart containers, the bomb bag's size, the candle, the letter,
the magic boomerang, the power bracelet, the rod, the book, the magic key. They come from the route's data alone: a
cave's or a cellar's treasure on its step, a room's treasure on the first step there that takes it, four bombs of
bag on a `waypoint: bomb-upgrade` step. A room entered holding anything else is off the route. An item with a waypoint
(the caves' and cellars', the more-bombs men's) stays the objective, or is missed where it can't be had any more; one
that lies in a room of the route (the eight bosses' heart containers, 0x5f's, 2:0x4f's magic boomerang, 0x24's
bracelet) is missed the moment Link leaves the room without it, and the game ends there: `left (1, 0x35) without the
heart container` (the lead, Dec 26). So it does when he goes past such a room and enters one the route reaches after it:
`went past (2, 0x4f) without the magic boomerang` (359 of the relay's 596 games at 2:0x4e left it by N, any%'s way, and
played on off the route to the end). So it does past a cave whose rupees the route counts on, though no step counts his
rupees: `went past (0, 0x0f) without the rupees` (Dec 26: 268 of the relay's 277 games left 0x1e by W and were on the
route again at 0x1d; with 0x0f's rupees still the waypoint, the candle's shop led them out and its door back in to the
end). In the cave's own room nothing is missed yet: out of the cave without them he is led back in. It ends the same way
for a Link who comes to a more-bombs man with fewer than his
100 rupees. The loader refuses
the route if its steps end short of the list, and a chain that reaches the end without the whole list ends as an error
(`missing_at_the_end`). (`items: enforced` is the same without the two checks at the end, for a route still being
built.) No other route has the key, and their matching is what it was.

**New in the step grammar:** the shortcut cave as a step's entry and exit; `waypoint: letter` (the cave step of the
cave whose treasure is the letter; done once Link holds it), `waypoint: bomb-upgrade` (a dungeon room's step: the
objective is the spot the more-bombs man sells from, (X `$78`, Y `$98`), until the room's item flag says it is
bought; 100 rupees of the route's own, no cheat tops them up there), and an overworld room's treasure under a secret
Armos (`entrance: {how: armos, tile}` on a room with a `treasure`: the statue's sides are the objective until the item
shows).

**The rupees**, as his rule has it, come from the route's caves. On the walk: 0x3d's 30, 0x2d's 30 and 0x0f's 100 paid
the candle (60) and the first bomb upgrade (100, from 122 held); 0x48's 30 and 0x28's 30 with 22 in hand paid the
arrows (80), 2 left; 0x6b's 100 the food (100), 0x62's 100 the second upgrade (100), 12 left; 20 at Ganon. No purse was
topped up. The shops would top a short one up by a counted cheat (`requires_rupees`, as every route's shops); the
more-bombs man does not. So that the arrows of 8:0x1e never eat the food's or the second man's 100, the route keeps
rupee reserves: 103 from 0x22, 0 at 8:0x1e, 100 from 8:0x1f, 1 after 7:0x48.

**Chosen for the route, the lead's or the owner's to change:** the bomb rules are d3first's but for 9:0x56's wall
fight and the numbers (next); the families of the rooms only this route plays are pinned in `tests/test_inputs.py`.

### The bomb numbers (Dec 25)

The owner, on bags of 12 and 16: "Tell me if the changed route needs more bombs reserved, that should change the
numbers automatically [...] do something sensible without my input and we'll see how it plays out." So no number is
written for this route: `bomb_rules: {by_need: true}` counts them from its steps (`zelda::bomb_needs`), and a change to
the route changes them. A starting point: how it plays is not measured yet. Any%'s numbers are untouched.

Counted backwards from Zelda, along each way of a stretch:

- **What a step uses:** 1 bomb for a wall it opens (once; an open wall stays open), 2 for a Dodongo or a Manhandla it
  fights (docs/decisions.md: "2 before Dodongo are enough", "2 for Manhandla"), and 1 to spare for each dungeon that
  uses any, charged at the last step there that does.
- **What pays it back:** a room whose four bombs the step takes, where they lie in the open or the plan kills the room
  anyway, and the two more-bombs men, who fill the bag. Never counted on: monsters' drops, and Patra 1 (9:0x16), fought
  only when Link is short.
- **The need** is what Link must come in with so that every later bomb is there when it is due; the bag caps it. Once
  the route needs more than the bag holds: 9 with a bag of 8 at Dodongo, so the spare there hangs on a drop.
- **The reserve** is the need: no bomb is a weapon at or below it; once a room's own four are taken, the need without
  them. Where the step fights the Dodongo or the Manhandla
  the bombs were kept for, it is what the steps after need. A room's budget keeps the owner's cap ("at most 2"); its
  floor is the reserve.
- **The floor** of a room's four bombs is the need without them: he fights for them with fewer.
- **A drop within reach** is always fetched with fewer than 6 in hand (the owner: "Less than 6 I'm ALWAYS headed back to
  pick it up"), or with fewer than the need where that is more. The objective already goes for every drop it can reach
  while the bag has room, so nothing plays by this number yet; it is for a task that ends or pays by a drop left behind.

His other rules stand: a bomb is a weapon only where the room is fought, a room's bombs are fought for with none but the
wall's, the 10th kill's bomb is always allowed.

`scripts/experiments/r40_route.py hundred-bombs` prints the table ("was": the numbers carried over from any% until Dec
25):

| Step | Room | Bag | Uses | Need | Reserve | Fights for its bombs below | Fetches a drop below |
|---:|---|---:|---|---:|---:|---:|---:|
| 11 | 3:0x4a E → W | 8 | its four counted on | 1 | 1 (was 6) | 5 (was 8) | 6 |
| 13, 17 | 3:0x59 | 8 | at most 2 as weapons | 5 | 5 (was 2) | | 6 |
| 19 | 3:0x5b W → E | 8 | 1; its four counted on | 5 | 5 (was 0) | 8 (was 7) | 8 |
| 21 | 3:0x4c S → E | 8 | 1 | 8 | 8 (was 6) | | 8 |
| 22 | 3:0x4d, Manhandla | 8 | 2 + 1 to spare | 7 | 4 (was 0) | | 7 |
| 38, 40 | 4:0x32 | 8 | at most 2 as weapons | 4 | 4 (was 3) | | 6 |
| 42, 46 | 4:0x21 → N | 8 | 1 | 4 | 4 (was 2) | | 6 |
| 47 | 4:0x11 S → E | 8 | 1 + 1 to spare | 3 | 3 (was 2) | | 6 |
| 91 | 2:0x4f W → N | 8 | 1 | 1 | 1 (was 8) | | 6 |
| 92 | 2:0x3f S → W | 8 | its four counted on | 0 | 0 (was 8) | 4 (was 8) | 6 |
| 95 | 2:0x1e S → N | 8 | its four counted on | 4 | 4 (was 8) | 8 (was 8) | 8 |
| 96 | 2:0x0e, Dodongo | 8 | 2 + 1 to spare | 8 (1 more than the bag holds) | 6 (was 8) | | 8 |
| 103 | 0:0x2c E → cave | 8 | 1 | 6 | 6 (was 8) | | 6 |
| 106 | 0:0x2d W → cave | 8 | 1 | 5 | 5 (was 8) | | 6 |
| 128 | 5:0x66 S → W | 8 | 1; at most 1 as a weapon | 4 | 4 (was 3) | | 6 |
| 129 | 5:0x65 E → W | 8 | 1 | 3 | 3 (was 8) | | 6 |
| 133 | 5:0x16 N → E | 8 | 1 + 1 to spare | 2 | 2 (was 8) | | 6 |
| 134 | 5:0x17, the first man | 8 → 12 | he fills the bag | 0 | 0 (was 8) | | 6 |
| 143 | 5:0x65 W → E | 12 | its four counted on | 5 | 5 (was 8) | 9 (was 8) | 9 |
| 144 | 5:0x66 W → N | 12 | at most 1 as a weapon | 9 | 9 (was 3) | | 9 |
| 171 | 1:0x53 S → N | 12 | 1 + 1 to spare | 9 | 9 (was 0) | | 9 |
| 183 | 1:0x35, Aquamentus | 12 | at most 1 as a weapon | 7 | 7 (was 3) | | 7 |
| 212 | 6:0x28 S → E | 12 | 1 + 1 to spare | 7 | 7 (was 0) | | 7 |
| 235 | 0:0x7b W → cave | 12 | 1 | 5 | 5 (was 4) | | 6 |
| 244 | 8:0x7d, Manhandla | 12 | 2 | 4 | 2 (was 3) | | 6 |
| 250 | 8:0x6e S → N | 12 | 1 | 2 | 2 (was 3) | | 6 |
| 251 | 8:0x5e S → N | 12 | at most 2 as weapons | 1 | 1 (was 2) | | 6 |
| 253 | 8:0x3e S → N | 12 | 1; at most 2 as weapons | 1 | 1 (was 2) | | 6 |
| 261 | 8:0x3e N → E | 12 | at most 2 as weapons | 0 | 0 (was 2) | | 6 |
| 262 | 8:0x3f W → cave | 12 | its four counted on | 0 | 0 (was 1) | 3 (was 8) | 6 |
| 264 | 8:0x4c cave → N | 12 | 1 + 1 to spare | 3 | 3 (was 1) | | 6 |
| 281 | 7:0x69 S → N | 12 | 1 | 1 | 1 (was 8) | | 6 |
| 284 | 7:0x48, the second man | 12 → 16 | he fills the bag | 0 | 0 (was 8) | | 6 |
| 292 | 7:0x19 W → E | 16 | 1 | 11 | 11 (was 8) | | 11 |
| 295 | 7:0x1a cave → E | 16 | 1 | 10 | 10 (was 8) | | 10 |
| 296 | 7:0x1b W → E | 16 | its four counted on | 9 | 9 (was 2) | 13 (was 6) | 13 |
| 298 | 7:0x0c S → E | 16 | 1 | 13 | 13 (was 2) | | 13 |
| 301 | 7:0x29 cave → E | 16 | 1 + 1 to spare | 12 | 12 (was 2) | | 12 |
| 302 | 7:0x2a, Aquamentus | 16 | at most 1 as a weapon | 10 | 10 (was 3) | | 10 |
| 313 | 0:0x05 E → cave | 16 | 1 | 10 | 10 (was 9) | | 10 |
| 316 | 9:0x56 S → W | 16 | 1 | 9 | 9 (was 8) | | 9 |
| 322 | 9:0x26 N → E | 16 | 1 | 8 | 8 (was 7) | | 8 |
| 323 | 9:0x27 W → N | 16 | 1 | 7 | 7 (was 6) | | 7 |
| 324 | 9:0x17 S → N | 16 | 1 | 6 | 6 (was 5) | | 6 |
| 332 | 9:0x16 S → N, Patra 1 | 16 | not counted on | 5 | 5 (was 4) | 5 (was 4) | 6 |
| 333 | 9:0x06 S → W | 16 | 1 | 5 | 5 (was 4) | | 6 |
| 341, 342 | 9:0x20 cave → N | 16 | 1 | 4 | 4 (was 3) | | 6 |
| 353 | 9:0x31 S → W | 16 | 1 | 3 | 3 (was 2) | | 6 |
| 356 | 9:0x04 cave → W | 16 | 1 + 1 to spare | 2 | 2 (was 1) | | 6 |

The walk (one run, by a planner, not a network) held 14 before 7:0x1b and 13 before Level 9, never less than the need
from Level 4's end on; before that it came one short (4 of 5 at 3:0x59, 7 of 8 at 3:0x5c). The tightest place is
3:0x59's five Darknuts with the wood sword: any%'s floor lets him throw bombs down to 2, this one down to 5.

### The fights (Dec 26)

The owner, of 8:0x1f: "Why do you need to clear 1f? You just block clip?" So every dungeon step the plan leaves with its
monsters dead (`clear: true` or a count) was asked what the kill opens, on the console from its walked door: whether the
way out is there with the monsters alive, on foot or by a clip. Five kills opened nothing and are gone. `clear` is what
the walk plays and what the bomb numbers and the wall fights count; no network reads it, and 2.0.6.1's, in the relay,
clipped 0x7c and 0x1f all along. The plain ways of 9:0x07, 0x20 and 0x61, which no clip game plays, keep theirs.

| Step | Room | What the kill opens | |
|---:|---|---|---|
| 9 | 3:0x5b S → N | one Darknut for its key, as any% | stays |
| 11 | 3:0x4a E → W | four bombs | stays |
| 13 | 3:0x59 N → S | the S shutter | stays |
| 17 | 3:0x59 S → E | nothing: the first visit emptied it | stays |
| 19 | 3:0x5b W → E | four bombs for its own wall and the next ones | stays |
| 22 | 3:0x4d W → N | the N shutter, the heart container | stays |
| 37 | 4:0x31 W → E | the E shutter | stays |
| 38 | 4:0x32 W → cave | the stairs: there are none until the block moves | stays |
| 48 | 4:0x12 W → E | the E shutter, by the block | stays, 100% alone |
| 49 | 4:0x13 W → N | the N shutter, the heart container | stays |
| 87 | 2:0x7e W → N | its key: every key up to the magic key is spent | stays |
| 90 | 2:0x4e S → E | its key: every key up to the magic key is spent | stays, 100% alone |
| 91 | 2:0x4f W → N | the magic boomerang | stays, 100% alone |
| 93 | 2:0x3e E → N | its key: every key up to the magic key is spent | stays, 100% alone |
| 94 | 2:0x2e S → N | the N shutter | stays |
| 95 | 2:0x1e S → N | the N shutter, four bombs | stays |
| 96 | 2:0x0e S → W | the W shutter, the heart container | stays |
| 137 | 5:0x05 E → cave | the stairs: there are none until the block moves | stays |
| 139 | 5:0x05 cave → E | nothing: emptied on the way in | stays |
| 144 | 5:0x66 W → N | the N shutter, its key | stays |
| 152 | 5:0x24 E → N | the N shutter, the heart container | stays |
| 171 | 1:0x53 S → N | its key: every key up to the magic key is spent | stays |
| 174 | 1:0x23 S → W | its key: every key up to the magic key is spent | stays |
| 178 | 1:0x23 W → S | nothing: emptied before | stays |
| 183 | 1:0x35 S → E | the E shutter, the heart container | stays |
| 209 | 6:0x58 S → N | the N shutter, its key | stays |
| 211 | 6:0x38 S → N | the N shutter | stays |
| 215 | 6:0x09 S → cave | the stairs: there are none until the block moves | stays, 100% alone |
| 217 | 6:0x09 cave → S | nothing: emptied on the way in | stays, 100% alone |
| 220 | 6:0x39 N → E | the E shutter | stays |
| 221 | 6:0x3a W → cave | the stairs: there are none until the block moves | stays |
| 224 | 6:0x2d N → W | its key: every key up to the magic key is spent | stays |
| 226 | 6:0x1c S → N | the N shutter, the heart container | stays |
| 244 | 8:0x7d E → W | the W shutter | stays, 100% alone |
| 245 | 8:0x7c E → cave | nothing: the clip N from ($A0,$9D) reaches the stairs | **gone (Dec 26)** |
| 247 | 8:0x7c cave → E | nothing: the cellar sets him down outside the diamond | **gone (Dec 26)** |
| 248 | 8:0x7d W → E | nothing: the Manhandla is dead | stays, 100% alone |
| 251 | 8:0x5e S → N | the N shutter, its key | stays |
| 253 | 8:0x3e S → N | nothing: the N wall is bombed; the six Darknuts are fought at 261, for the E shutter | **gone (Dec 26)** |
| 255 | 8:0x1e S → E | the E shutter | stays, 100% alone |
| 256 | 8:0x1f W → cave | nothing: the clip, as 0x7c | **gone (Dec 26)** |
| 258 | 8:0x1f cave → W | nothing: as 0x7c | **gone (Dec 26)** |
| 259 | 8:0x1e E → S | nothing: the Gohma is dead (the two statues still shoot) | stays, 100% alone |
| 261 | 8:0x3e N → E | the E shutter | stays, 100% alone |
| 262 | 8:0x3f W → cave | four bombs, wanted with fewer than 3 | stays |
| 265 | 8:0x3c S → N | the N shutter, the heart container | stays |
| 287 | 7:0x49 S → N | the N shutter | stays |
| 296 | 7:0x1b W → E | four bombs, wanted with fewer than 13 (Dungeon 9's walls) | stays |
| 297 | 7:0x1c W → N | the N shutter | stays |
| 299 | 7:0x0d W → cave | the stairs: there are none until the block moves | stays |
| 302 | 7:0x2a W → E | the E shutter, the heart container | stays |
| 319 | 9:0x14 cave → E | nothing, but the Like-Likes fill the one-square spiral to the E door | stays |
| 334 | 9:0x05 E → cave | the stairs: there are none until the block moves | stays |
| 343 | 9:0x10 S → cave | the stairs: there are none until the block moves | stays |
| 345 | 9:0x10 cave → S | nothing: emptied on the way in | stays |
| 354 | 9:0x30 E → cave | the stairs: there are none until the block moves | stays |
| 359 | 9:0x52 cave → N | the N shutter | stays |
| 360 | 9:0x42 S → N | the N shutter: Ganon | stays |
| 361 | 9:0x32 S → end | nothing: Zelda | stays |

### The states' home (Dec 25)

The route's start states are `hundred_*` files in the one states folder, and only its own tasks draw them:

- **The rule** (routes.yaml `default_states`): a task that names no `state_routes` draws the bare names and the
  states of the routes marked `default_states: true`, which is `d3first` alone (the families' base tasks were built
  for those two). A route with its own states and no mark, this one, is drawn only by a task that names it. So
  installing the walk changes no other task's list of start states, file for file, and brings none to need a
  `hundred` table (`tests/test_inputs.py::test_no_other_routes_task_draws_the_hundred_routes_states`: every base
  task and every `d3first` task, with `hundred_*` states present and absent, in the states folder, the harvested
  folders and the curriculum's tracks).
- **The tasks** are `specialists/hundred/<family>.yaml`, one for every family the route's steps name, written by
  `python -m triforce.route_tasks` (run it after any change to the route's steps or own rooms; a test holds the
  folder to it). Each extends `d3first`'s task of the family, so a change to a family reaches both routes and a
  chain of the route reads the switches `d3first`'s teachers trained with; names `state_routes: [hundred]`; lists
  the rooms the route's map tags with the family, its own among them with their start-state globs; draws the hearts,
  bombs and harvested arrivals of the relay (`arrivals_from: relay-2.0.6.1`, in `d3first`'s shares); and prices
  hearts as any%'s, from `triforce/heart_value.hundred.json`: 1.0 a heart in every room, lost, gained or carried out, until the route's own
  network has whole games to fit it from (the lead, Dec 26 and 27: another network's survival would misprice its rooms).
- **No arrival table, no training**: `inputs.check_route_tables`, one of the checks every training makes before it
  starts, refuses a task that draws a namespace without `triforce/chain_hp.<namespace>.json`, whatever shares the
  task draws. The table comes from the relay (`triforce/relay.py`; Dec 26): 2.0.6.1's any% network, repaired, played the
  route in nine legs, each from the games that finished the leg before, and 597 of 1,000 games of the last reached Zelda;
  every arrival goes back to power on. It holds 339 doors; the 15 of the plain way, which no clip game enters, are declared
  in it. The games were played on the console's first timing and the table and the harvest say so (`relay.timing: V1`); it
  was taken over onto the second timing's walk by `chain_hp --stamp`, for hearts and bombs on arrival don't depend on it.
- **No reset rule, no training** either: `triforce/entry_rule.hundred.json`, the monster layouts a door may be entered with
  (307 doors). In the dungeons they are every value the game's maps bring there (`scripts/experiments/r43_seeds.py reach
  --harvest`), on the overworld those the relay's games and the walk brought (`harvested`); `python -m triforce.start_audit
  --route hundred` reads every start against it.
- **The audit** (`python -m triforce.entry_states audit [--route hundred]`) reads each route's own tasks for
  the states they configure, so a `hundred_*` state is no orphan.

## Which steps any%'s teachers may play (`triforce sharing`, Dec 25)

The owner (Dec 25, docs/decisions.md "The two networks", answer 1): a teacher is shared at a route step only where
"the items in Link's hands at the door, ignoring how many bombs/keys/hearts" are the same, and "the room has the
same entrance from link and exit target". `python -m triforce.sharing [--route hundred] [--teachers d3first]`
(`triforce/sharing.py`; `--walk DIR` reads a walk not installed yet; `--json`) pairs each step of the route with a
step of the teachers' route in the same room, and with that step's team slot (`family@d3first`,
`family@d3first:late`), **only where all of these are the same**, and names each one that is not with both values:

| Compared | From |
|---|---|
| `family` | the two steps' `specialist:` |
| `entry`, `exit`, `treasure` (the treasure rule), `clear` | the steps (`clear: 1` is not `clear: true`) |
| `objective` | `waypoint:`, what the step expects of a visit (`zelda::goals::step_goals`: `no-hit`, `carriers`, `wrap`), `carriers: fight`, `drops: first`, `retreat:` |
| `rules` | the step's own `bombs:`, `sword:`, `arrows:`, `carriers:`, `banked_kills:` |
| `route rules` | the two routes' `bomb_rules:` for the room (its lists, a budget's cap, `min_enemies`, the general switches) and the `macros:` and `cheats:` that reach the step |
| `room data` | the two routes' own game.yaml entries of the room |
| `kit` | the 18 inventory bytes that say what Link can do (`sharing.KIT`: the sword's grade, bow, arrows, candle, recorder, food, potion, rod, book, raft, ladder, magic key, bracelet, letter, ring, both boomerangs, magic shield), read from each route's **walked state** of that door; a step no walk reached has no known kit and is paired with nothing |
| `room` | the room as the walk finds it (the walk record's door facts; a cave's or cellar's flags from the state): a dungeon room's doors opened, item taken, kill state and banked kills; an overworld room's secret found and item taken |

Never read, and listed beside each pairing where they differ: heart containers, keys, bombs, rupees, and the bomb and
rupee reserves in force. A room's bomb floors count as numbers too, though one can turn a crossing into a fight
(3:0x4a: below 5 here, below 8 on any%). The two ways of a stretch part at one door, so one walked door serves both
first steps.
`rules` and `room` are more than the owner's words name; they are there because a step with ARROW masked, or a room
whose door is already open, is not the task the teacher learned (`sharing.STEP_KEYS` and `differences` are the
places to drop them).

**`hundred` against `d3first`** (the whole walk): **50 of 362 steps are shared**, all of them before step 61: the
start, Level 3, the way to Level 4, Level 4 but for 0x11 and 0x12, and 0x55 from N on the plain way. After that no
door has Link holding any%'s kit: at 0x54 any% holds the bow, the arrows, the recorder and the food and this route
none of them, and later this route holds the magic boomerang and the letter, then the bracelet, the rod, the book and
the magic key, which any% never does.

| Kept apart by | Steps |
|---|---:|
| the room any% never enters | 75 |
| `kit` | 232 |
| `exit` | 30 |
| `entry` | 30 |
| `room data` (0x1e and 0x31: any%'s screen wraps among them) | 23 |
| `room` | 12 |
| `route rules` | 11 |
| `treasure` | 3 |
| `objective` | 3 |
| `clear` | 3 |
| `rules` (0x2d's `bombs: required`: any% bombs no wall there) | 1 |

A step is counted under each thing that keeps it apart.

Tested (`tests/test_sharing.py`): each compared key is a named difference; counts never are; an unknown kit pairs
with nothing; `d3first` against itself shares all 275 steps, each with its own family's slot; the numbers above are
the installed walk's; every pairing the tool makes holds the rule key by key.

## Open for the owner

1. The rupees: answered (the owner, Dec 15): 0x28's tree on the route, the 10-rupee rooms off, the rest from drops:
   21 picked up by Level 6's Gohma (20 by 0x25); 97-98% of 2.0.4.0's runs had that many ("The rupee budget").
2. The barrier: answered and built (the tricks above): the edge of the status bar in 0x6d, not its tree; the top of
   0x6c also takes a wrap (its wall stops the walk along the top).
3. Keys: answered (3:0x4b's key left). No dungeon runs short; no key spare before the magic key (above).

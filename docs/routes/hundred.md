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

## The draft

`triforce/draft_routes.yaml` `hundred`, read only by `zelda-map.py`; nothing is trained on it, `routes.yaml` is
unchanged. It is d3first's steps wherever his line says nothing (d3first's skeleton), his lines where he gives them
(the leg from Level 4 to Level 2 is d2first's: the wrap inside 0x55, 0x51's and 0x60's wrap exits, 0x5f, the raft to
0x2f, 0x3e's wrap exit into 0x3d, with d2first's plain ways as `stretch:` blocks), and inside the dungeons the item
rooms: the magic boomerang (2:0x4f, his 4e → 4f → 3f → 3e), the bomb upgrades (5:0x17 by 0x06 S and 0x16's E wall;
7:0x48 by 0x59 W and 0x58 N), the rod (6:0x75 under 0x09), the book (8:0x6f under 0x7c) and the magic key (8:0x0f
under 0x1f), the red ring (9:0x00 under 0x07) and the silver arrow (d3first's), Level 1 without the boomerang. 338
steps, 317 on the clip way (d3first: 275).

    .venv/bin/python zelda-map.py --route hundred                          # the window; Route and Labels on the bars
    QT_QPA_PLATFORM=offscreen .venv/bin/python zelda-map.py --route hundred --level 0 --overlay labels --screenshot ow.png

**Every claim about the game below is unchecked unless it says walked** ("Walked",
`scripts/experiments/hundred_walks.py`) or cites a document that walked it (`first-quest.md`, `d3first*.md`, the level
documents' `(trace)` lines). Ledgers are arithmetic over the route.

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

## The rupee budget (no drops)

Purchases his route forces, from the ROM's cave wares (levelblock-ow.md "Caves"): the blue candle at 0x0c (cave
`$1E`: 60), the first bomb upgrade (100), the wood arrows at 0x25 (cave `$1D`: 80), the food at 0x4d (`$1F`: 100), the
second bomb upgrade (100): **440**, and one rupee an arrow (Level 6's Gohma 1, Level 8's Gohma 3, Ganon 1). His rupee
rooms: 0x3d (cave `$21`, Armos: 30), 0x2d (`$21`, bomb: 30), 0x0f (`$22`, open: 100), 0x48 (`$21`, tree: 30), 0x6b
(`$22`, tree: 100), 0x62 (`$22`, tree: 100): **390**, and Level 8's Manhandla in 0x7d leaves 5 (a forced fight).

| Event | Rupees | Purse |
|---|---:|---:|
| 0x3d Armos | +30 | 30 |
| 0x2d rock wall | +30 | 60 |
| 0x0f | +100 | 160 |
| **0x0c blue candle** | −60 | 100 |
| **5:0x17 bomb upgrade** | −100 | 0 |
| 0x48 tree | +30 | 30 |
| **0x25 arrows** | −80 | **short 50** |
| Level 6's Gohma, 1 arrow | −1 | short 1 more |
| 0x6b tree | +100 | |
| Level 8: 0x7d's 5, the Gohma's 3 arrows | +2 | |
| **0x4d food** | −100 | |
| 0x62 tree | +100 | |
| **7:0x48 bomb upgrade** | −100 | |
| Ganon, 1 arrow | −1 | |

**Short by 50 at 0x25's arrows, and by one more rupee for Level 6's Gohma.** Everything after closes: with 51 more
before 0x25 the purse runs 1 → 100 → 102 → 2 → 102 → 2 → 1. (The purse never nears its cap of 255.) Rooms that
provide them, on or beside his way before 0x25 (none of them in his list, so the draft only notes the first two):

- **0x56's tree, 10** (walked with the blue candle): the route crosses 0x56 (W → N) on the way to Level 1; a burn
  and a cave, no extra room.
- **0x28's tree, 30** (unchecked): crossed (S → W) after Level 1, before 0x27's wrap; no extra room.
- **0x4e's Armos, 10** (unchecked): beside 0x4d, which the route crosses twice before Level 5; +2 rooms.
- 5:0x57's 5 (its 5 Zols killed, on the way) or Level 6's 0x28 (its Wizzrobes killed) for the Gohma's arrow; 0x67's
  30 (bomb wall, walked) or 0x13's 30 (bomb wall beside 0x24, walked) for more room.

0x56 + 0x28 + 0x4e give exactly the 50; the arrow for Level 6's Gohma then needs one rupee from 5:0x57, Level 6's
0x28 or a drop. Food at 0x34 (60) would save 40 but is off his route.

An option some runs use (outside our one-life rule, so only noted): the money-making game at the start (0x1f's cave,
and others of cave `$16`), resetting the console when it does not pay.

## Keys

The ledger of `scripts/experiments/r40_route.py` (its `key_events` logic) run over this draft's clip way on d3first's
map (`game_rooms('d3first')`): a key is taken the first time the route steps through a room whose game.yaml treasure
is a key, unless d3first's step for that room leaves it (`treasure: skip`); the steps this route adds (2:0x4e E,
0x3e, 5:0x16, 6:0x29 N) take theirs. A key door costs one the first time it is passed from either side; 1:0x73 N
opens free by the door trick (round 31, as d3first); after the magic key (step 242) no door costs one. The plain way
of Level 4's island (0x31 W, 0x30 N) spends the one key the clip way's 0x31 N does, so both ways leave Level 4 with
one. Arithmetic over the route data, not walked.

| Step | Room | Event | Keys after |
|---:|---|---|---:|
| 7 | 3:0x7b | its key | 1 |
| 10 | 3:0x4b | its key; the W key door | 1 |
| 12 | 3:0x49 | its key | 2 |
| 17 | 3:0x59 | the E key door | 1 |
| 33, 35 | 4:0x51, 0x40 | their keys | 3 |
| 36 | 4:0x30 | the E key door | 2 |
| 41 | 4:0x31 | the N key door (plain way: 0x30 N) | **1** (d3first: 2 after 0x01's key, which his 0x11 E leaves) |
| 89 | 2:0x7e | its key | 2 |
| 92 | 2:0x4e | its key (his 4e E) | 3 |
| 95 | 2:0x3e | the Moldorm's key | 4 |
| 128, 129 | 5:0x06, 0x16 | the S key door, 0x16's key | 4 |
| 132 | 5:0x06 | the W key door | 3 |
| 140 | 5:0x66 | its key (the way back) | 4 |
| 145 | 5:0x27 | its key; the W key door | 4 |
| 147 | 5:0x25 | the W key door | **3** (Level 5's lowest) |
| 163 | 1:0x73 | the N key door: the door trick | 3 |
| 165 | 1:0x53 | its key | 4 |
| 167, 168 | 1:0x33, 0x23 | their keys; their N and W key doors | 4 |
| 174 | 1:0x43 | the E key door | 3 |
| 176 | 1:0x45 | its key; the N key door | **3** (Level 1's lowest) |
| 196 | 6:0x79 | the W key door | **2** (Level 6's lowest; 0x7a's key, and its fight, not needed) |
| 199 | 6:0x58 | its key | 3 |
| 203, 204 | 6:0x29, 0x19 | 0x29's key; their N key doors | 2 |
| 214, 215 | 6:0x2d, 0x2c | 0x2d's key; 0x2c N (0x1c S) | 2 |
| 236 | 8:0x5e | its key | 3 |
| 237, 239 | 8:0x4e, 0x2e | the N key doors | **1** |
| 242 | 8:0x0f | the magic key | 1 |
| 264-277 | 7:0x58, 0x38, 0x18, 0x1b | key doors: the magic key | 1 |
| 300-316 | 9:0x14, 0x16, 0x63 | key doors: the magic key | 1 |

**No dungeon runs short before the magic key.** The lowest counts: 1 leaving Level 4 and at Level 8's 0x2e, 3 in
Levels 5 and 1, 2 in Level 6. Leaving 0x01's key puts Link one key below d3first from Level 4 to Level 8 (d3first
also takes 2:0x4e's and the Moldorm's, round 40); the margins hold. The rod's two extra key doors in Level 6 (0x29 N,
0x19 N) are paid by the keys carried in and 0x58's and 0x29's, and 0x7a's key (with its fight) stays unneeded. Level 8
is left with one key spare; 9:0x56's key is not needed (the magic key).

## The tricks

- **0x27 → 0x26 → 0x25.** Walked (the grid): entered from 0x28 (E), 0x27's W edge cannot be walked to: the room is
  cut by a wall at columns 12-13; hence his wrap. 0x26 has no W exit in game.yaml: the step is a wrap out of a solid
  edge (the draft checker now allows an overworld wrap step out of a side with no exit, into the room beside it).
  The wraps themselves are unchecked: the walk stopped in 0x27.
- **0x6b's wrap S → N, the top of the screen to 0x6c, 0x6d through the barrier.** Unchecked: the engine's
  `zelda::clips` has screen wraps W and E only (no vertical overworld wrap), and the walk could not reach 0x6b from
  0x6d's N entry. Walked (the grid): 0x6d's W part (where Link comes in from 0x6c) is cut from its E part (d3first's
  burn spot, X `$B8`-`$CF`, Y `$5D`) by the tree at (A0,60) itself on the open row 4; from the W a fire from (80,5D)
  facing E would reach the tree (unchecked).
- **0x23's middle stairs to 0x79.** Walked (Dec 11, earlier draft): 0x23 is two parts that do not join; from 0x33's
  left opening into the W part, the rock at (30,90) pushed up from (30,9D) with the bracelet, the stairs at (40,90),
  the shortcut cave's stairs at X `$50`, `$80`, `$B0` lead to 0x49, **0x79**, 0x1d.
- **"Whistle to d4"** (out of Level 5, pieces of Levels 2-5, the index on Level 1): walked, two plays facing down
  (SS) land in 0x45 (window 63 frames), as d3first's.
- **"whistle to d3"** (0x4d after Level 8, every piece but Level 7's, the index on Level 4): walked, one play facing
  S lands in 0x74.
- **"go one screen south ... warp whistle to d1"** (0x52 after Level 7, all eight, the index on Level 3): walked, two
  plays facing W (WW, a turn first) land in 0x37 (window 70 frames). N and E step the index up, S and W down.

## Walked

`scripts/experiments/hundred_walks.py`, queue jobs #6232, #6263, #6275, #6281 (Dec 11, the earlier draft) and #6310
(this route). From d3first's route states or the dungeon probe, with what the route holds there written by RAM;
monsters emptied every frame while Link walks (the tile objects kept): **no fight, crossing or heart is measured.**

| What | Walked |
|---|---|
| 0x47's tree from above, (B0,8D) facing S: the take-any heart (5 → 6) | yes (#6281) |
| 0x48's tree from the W, (B0,5D) facing E: 30 | yes (#6281) |
| 0x56's tree from (A0,BD) facing N: 10 | yes (#6281) |
| 5:0x16's E wall, 0x17's old man: 100, 12 bombs | yes (#6263) |
| 7:0x48's old man: 100, 16 bombs | yes (#6263, entered by the probe) |
| 0x24's Armos from the W side: the bracelet | yes (#6281); from the E side (his way) no |
| 0x23's two parts, the rock, the shortcut cave to 0x79 | yes (#6281) |
| 0x7b's rock wall from (90,5D): the heart (13 → 14) | yes (#6281) |
| 0x6b's tree from (80,BD) facing N: 100 | yes (#6281) |
| 0x4d's bottom right tree from (D0,BD) facing N, the shop's food (100) | yes (#6310) |
| The recorder out of 0x0b, at 0x4d, at 0x52 | yes (#6310) |
| 0x27's W edge unreachable from E | yes (#6310, the grid) |
| 0x0c's blue candle, 0x25's arrows, 0x0e's letter, 0x2d's and 0x3d's caves, 0x28's tree, 0x62's tree, the wraps of 0x27, 0x26, 0x6b, the top of 0x6c, 0x6d's barrier, the coast and lake leg (d2first's, walked Nov 14), Level 4's 0x11 E, Level 2's 4f/3f/3e, every dungeon item room (the level documents' traces, fights skipped), the red ring (first-quest.md) | no |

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
| 182-183, 225-227 | 0x27's and 0x26's wraps (0x26's W wrap exit is not in game.yaml), 0x6b's vertical wrap and the top-of-screen walk, 0x6d's barrier | none of the five: `zelda::clips` (no vertical overworld wrap) and game.yaml |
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

## Open for the owner

1. The rupees: 50 short at 0x25 (and 1 for Level 6's Gohma) with no drop; 0x56's and 0x28's trees on the way and
   0x4e's Armos close it (above). Which does he take?
2. 0x6b's wrap S → N and the walk along the top into 0x6d: the engine has no vertical wrap; the trick needs building
   and walking. Does the "barrier" mean 0x6d's tree, or something in 0x6c?
3. Keys: no dungeon runs short (above); Link leaves Level 8 with one key spare.

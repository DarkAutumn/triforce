# hundred: a 100% draft of the first quest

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

**The draft below is superseded pending the owner's route (Dec 11).** The owner is researching the 100% route
himself. The draft (and the `hundred` entry of `triforce/draft_routes.yaml`, left as it is) was written to the
earlier, stricter definition: it buys the blue candle, the magic shield, the blue ring and a potion, takes the white
sword, and depends on about 250 rupees of drops. Its walks ("Walked") still hold as facts about the game.

# The superseded draft

Dec 11, 2026. A **draft**: `triforce/draft_routes.yaml` `hundred`, read only by `zelda-map.py`. Nothing is trained on
it, `routes.yaml` is unchanged, no model plays any of it. It is the groundwork for a future 100% run (AGENTS.md: "A
feature switched off for the route stays working: a 100% run is coming"), beside the five agents building the items'
game-side support on branch `hundred` (HundredWand, HundredShield, HundredBracelet, HundredKey, HundredShop).

    .venv/bin/python zelda-map.py --route hundred                          # the window; Route and Labels on the bars
    QT_QPA_PLATFORM=offscreen .venv/bin/python zelda-map.py --route hundred --level 0 --overlay labels --screenshot ow.png

**Every claim about the game below is unchecked unless it says walked** ("Walked" below,
`scripts/experiments/hundred_walks.py`) or cites a document that walked it (`first-quest.md`, `d3first*.md`, the level
documents' `(trace)` lines). The rupee, bomb, key and heart ledgers are arithmetic over the route, not measured runs.

## What 100% means here

Every item the first quest hands out, including the ones a later item supersedes, every heart container (16), and all
nine triforces (the eight pieces and the Triforce of Power, which Ganon's room gives):

- **Weapons:** wood sword, white sword, magic sword; boomerang, magic boomerang; bow, wood arrows, silver arrow; bombs
  and both bomb upgrades (8 → 12 → 16); blue candle, red candle; the magic rod and the book.
- **Tools:** raft, ladder, recorder, power bracelet, magic key; food; the letter and a potion.
- **Protection:** the small shield (Link starts with it), the magic shield; blue ring, red ring.
- **Not counted:** maps and compasses (dungeon-local; 10 of the 18 lie in rooms the draft crosses), keys (consumed),
  hearts and fairies, the clock, rupees. Open question 1.

The draft follows the assignment's list: "the bomb upgrades, the shields, rings, potions as needed". Under the owner's
standing rule (no potions, no CONTINUE, Nov 19) the potion is bought, never drunk (open question 2).

## The items: where, and what each needs

Steps are `zelda-map.py`'s for `hundred` (348 steps; 344 on the clip way). Section: which of the five builds the
game-side support ("exists": the engine plays it today for d2first or d3first).

| Item | Where | Needs | Step | Section | Checked |
|---|---|---|---|---|---|
| wood sword | 0:0x77 cave | nothing | 1 | exists | d3first |
| raft | 3:0x0f cellar | Dungeon 3 | 15 | exists | d3first |
| ladder | 4:0x60 cellar | Dungeon 4 (the raft to its island) | 39 | exists | d3first |
| blue candle | 0:0x66 shop, right ware, 60 | 60 rupees (0x67's 30 and 30 from Dungeons 3-4) | 60 | HundredShop | walked |
| bow | 1:0x7f cellar | Dungeon 1 | | exists | d3first |
| boomerang | 1:0x44's room item when its 3 Red Goriyas die | Dungeon 1 | 85 | exists (the boomerang's action: off for d3first, kept working per AGENTS.md) | level-1.md |
| magic shield | 0:0x4d's shop (a tree: the candle), left ware, 90 | candle, 90 rupees | 100 | HundredShop (buying), HundredShield (holding it) | unchecked |
| magic boomerang | 2:0x4f, when its 3 Blue Goriyas die | a fight | 108 | exists (the boomerang) | level-2.md |
| letter | 0:0x0e's open cave, middle ware | nothing | 128 | HundredShop | unchecked |
| white sword | 0:0x0a's open cave, middle ware | 5 containers (Link has 9) | 137 | exists (d2first takes it) | walked |
| bomb upgrade 1 | 5:0x17's old man, 100 | 0x06's S key door, the ladder in 0x16, a bomb on 0x16's E wall, 100 rupees | 149 | HundredShop | walked (0x16's E wall, the man; not 0x06's door or the ladder) |
| recorder | 5:0x04 cellar | Dungeon 5 | | exists | d3first |
| food | 0:0x34's Armos shop, 60 | 0x55's dock warp | 173 | exists | d3first |
| wood arrows | 0:0x44's shop, 80 | 80 rupees | 176 | exists | d3first |
| bomb upgrade 2 | 7:0x48's old man, 100 | 0x58's N key door (1 key), 100 rupees | 188 | HundredShop | walked (the man; entered by the probe) |
| red candle | 7:0x4a cellar | Dungeon 7 | | exists | d3first |
| magic sword | 0:0x21's gravestone cave | 12 containers (Link has 13) | | exists | d3first |
| magic rod | 6:0x75, the cellar under 0x09 | 0x29's and 0x19's key doors, 0x09's fight (3 Blue, 2 Red Wizzrobes) and block | 237 | HundredWand | level-6.md (trace, fights skipped) |
| potion | 0:0x33's medicine shop (rock wall), blue, 40 | the letter shown (B in the shop), a bomb | 251 | HundredShop | the wall and the shop walked; the purchase unchecked (the walk's B did not show the letter) |
| power bracelet | 0:0x24, under the Armos at (E0,80) | wake that Armos | 253 | HundredBracelet | walked |
| book | 8:0x6f, the cellar under 0x7c | 0x7d's Manhandla, 0x7c's fight and block | 270 | HundredWand | level-8.md (trace, fights skipped) |
| magic key | 8:0x0f, the cellar under 0x1f | 0x3e's N wall, 0x2e's key door, 0x1e's Gohma (3 wood arrows), 0x1f's fight and block | 281 | HundredKey | level-8.md (trace, fights skipped) |
| blue ring | 0:0x34's Armos shop, middle ware, 250 | 250 rupees (the purse's cap is 255) | 295 | HundredShop | the way there walked (the recorder, the dock warp); the purchase unchecked |
| red ring | 9:0x00, the cellar under 0x07 | 3 bomb walls (0x26 E, 0x27 N, 0x17 N), 0x07's fight and block | 317 | exists (d2first's `ring-07`) | first-quest.md (trace) |
| silver arrow | 9:0x4f cellar | Dungeon 9 | | exists | d3first |
| bombs | rooms and drops; the bag 8 → 16 | | | exists | |

**Heart containers (16):** the eight bosses of Levels 1-8 (exists); 0x2c (bomb wall, take-any), 0x5f (the ladder
clip), 0x2f (the raft, take-any), all d3first's; 0x47 (burned tree, take-any; d2first's before 2.0.3.0), step 66,
walked; **0x7b** (bomb wall, take-any), step 263, new, walked. Link holds 6 entering Level 1, 8 Level 2, 9 Level 5,
10 Level 7, 13 Level 6, 15 Level 8 and all 16 entering Level 9.

**Triforces:** Levels 1-8 as d3first; the Triforce of Power in Ganon's room.

## The order, and why

The backbone is d3first's (Dungeons 3, 4, 1, 2, 5, 7, 6, 8, 9; d3first.md says why: bombs and hearts), kept step for
step with its walls, keys, recorder chain and dock warps, which are walked and built. One step differs where d3first
is the same: 0x3d's Armos cave is one step `N → S` with the cave in its note (d3first's `N → cave`, the cave,
`cave → S` use its own game.yaml room, which the shared map the drafts are checked on lacks). The 100% run adds 73
steps (348 against 275). Each detour sits where the route already passes, or where it pays for itself:

| Leg (steps) | Added | What it unlocks or speeds up |
|---|---|---|
| D4 → D1 (53-70) | 0x55 S, 0x65, 0x66, 0x67's rock wall (30), back by 0x66 (the blue candle), 0x65, 0x55; then d3first's 0x56, 0x46, 0x47, 0x48 with three trees burned: 10, the heart container, 30. +6 rooms, 4 caves | The candle as early as the purse allows: d3first's own leg then gives 40 rupees and a heart container before Level 1, and every later tree (0x28, 0x4d's shop, 0x62, 0x51) lies on the way. 0x66 is the nearest of the three shops that sell it (0x0c, 0x5e, 0x66) |
| D1 → D2 (89-102) | 0x28's tree (30), 0x2d's rock wall (30, the cave round 38 dropped), 0x4d's tree: the magic shield (90) | The shield before Level 2 and long before Level 6, where the Wizzrobes' magic (2 and 4 hearts a shot) is blocked by it alone. 0x4d is d3first's own room: no detour |
| D2 (103-114) | 0x4e E into 0x4f and back (+2 entries, 3 Blue Goriyas) | The magic boomerang: its flight to the room's bound; nothing on the route needs it |
| D2 → D5 (115-141) | 0x1e N to 0x0e's letter and back (+2); 0x0b S into the Lost Hills, 0x1a, 0x0a's white sword, 0x1a, the Lost Hills N N N N into 0x0b (+6) | The white sword before Level 5 (d3first keeps the wood sword to the magic sword): two wood-sword hits a stab in Levels 5 and 7 (d3first.md "For the owner" 10: the Olive Garden and 7:0x1c are where scripted fighters with the wood sword die). From Level 5's door 0x0a is 3 rooms away (8 from Level 1's) |
| D5 (142-168) | 0x06 S (key door) into 0x16, its E wall, 0x17's old man, back (+4 entries) | 12 bombs, the bag filled before the Olive Garden (0x05): d3first's scripted fighter wins it 17-18 of 20 with eight bombs against 9-10 without. On the first pass through 0x06, before 0x05's fight |
| D5 → D7 (169-183) | 0x52 S to 0x62's tree (100) and back (+2) | The second bomb upgrade's 100 before Level 7 |
| D7 (184-207) | 0x59 W into 0x58, its N key door, 0x48's old man, back (+4) | 16 bombs, filled in Level 7's third room: no wall from there to Ganon needs a cheated bomb (bombs, below) |
| D7 → D6 (208-226) | 0x51's tree (10) before its wrap exit | on the way |
| D6 (227-248) | 0x29 N, 0x19, 0x09 (fight, block), the cellar 0x75, back (+6 entries) | The rod: a white-sword stab and a magic shot that cost nothing; with the book (Level 8) the shot burns and lights dark rooms. Level 6's Wizzrobes ignore it (level-6.md); Level 9's Like-Likes, Vires, Zols and Keese take it |
| D6 → D8 (249-266) | No recorder at 0x22: S, E (0x33's rock wall: the potion), N by 0x33's right opening into 0x23's E part, 0x24's Armos (the bracelet), 0x14, 0x13's rock wall (30), back to 0x23's E part, S to 0x33, N by its left opening into 0x23's W part (the two parts do not join), its rock pushed, the shortcut cave's middle stairs to 0x79, 0x7a, 0x7b's rock wall (the heart container), 0x6b's tree (100), 0x6c, 0x6d | Replaces d3first's whirlwind to 0x3c and its walk by 0x4c, 0x4d, 0x5d: the bracelet's shortcut carries Link across the map to the south-east, past the last overworld heart and a 100-rupee tree, into Level 8 |
| D8 (267-290) | 0x7e W, 0x7d (Manhandla), 0x7c (fight, block), the book, back; 0x3e N (wall), 0x2e (key door), 0x1e (Gohma), 0x1f (fight, block), the magic key, back to 0x3e (+14 entries) | The book and the magic key: no key door of Level 9 costs a key, and 9:0x56's fight for its key goes |
| D8 → D9 (291-304) | The whirlwind to 0x45 instead of 0x37 (three plays facing down), the raft, 0x55's dock warp to 0x34 (the Armos woken again; the blue ring), the whirlwind to 0x37 (three plays facing down) | The ring before Level 9: every hit halved until the red ring, 12 rooms in |
| D9 (305-347) | d2first's ring detour from 0x16: 0x26, 0x27, 0x17, 0x07 (fight, block), the cellar 0x00, back (+10 entries, 3 bomb walls) | The red ring: a quarter of every hit, Ganon's included |

**Not taken:** the 30-rupee cave of 0x71 (far south-west), the 10s of 0x4e (an Armos beside 0x4d) and 0x5b (a tree):
+2 to +8 rooms each for 10-30. Level 8's rupee stash (8:0x2d, 10; level-8.md "Second key, alternative 2") costs the
same room entries as its key-door way and 2 bombs: a candidate if the purse is short.

## Survival budget by hearts

No refill on the route but the triforce pieces and drops (d3first's rule; no potion is drunk). Against d3first:

| Entering | Containers (d3first) | Sword (d3first) | What else protects | Fights added by 100% |
|---|---|---|---|---|
| Level 3 | 3 (3) | wood (wood) | | |
| Level 4 | 4 (4) | wood | | |
| Level 1 | 6 (5) | wood | | |
| Level 2 | 8 (7) | wood | magic shield | 2:0x4f, 3 Blue Goriyas |
| Level 5 | 9 (8) | **white** (wood) | magic shield; 12 bombs from 0x17 | none (0x16's Keese need not die) |
| Level 7 | 10 (9) | **white** (wood) | 16 bombs from 0x48 | none (0x58's Dodongos need not die) |
| Level 6 | 13 (12) | magic | magic shield against the Wizzrobes' magic | 6:0x09, 3 Blue + 2 Red Wizzrobes; 0x19 crossed beside 2 Like-Likes |
| Level 8 | 15 (13) | magic | the rod | 8:0x7d Manhandla, 0x7c (1 Blue, 2 Red Darknuts, 3 Gibdos), 0x1e Gohma (3 wood arrows), 0x1f (2 Pols Voices, 2 Blue, 2 Red Darknuts) |
| Level 9 | 16 (14) | magic | blue ring, then the red ring 12 rooms in | 9:0x07, 3 Blue + 2 Red Wizzrobes; the bomb waits of 0x26, 0x27, 0x17 among a Patra, Like-Likes and Wizzrobes (d9-walks.md: 4.1 and 2.8 hearts in 0x27 and 0x17 without a ring, scripted); 9:0x56's fight goes (the magic key) |

Where a run will be lost: Level 8's four added fights (two of them with Blue Darknuts) come after d3first's own two
Darknut rooms, and Level 6's 0x09 is a fifth Wizzrobe fight. Every dungeon from Level 1 on is entered with one
container more than d3first (two in Levels 8 and 9), the white sword covers Levels 5 and 7, the magic shield Levels 6
and 9, and the bomb upgrades end the bomb shortage d3first closes with cheats. **The magic shield and the
Like-Likes:** a Like-Like that holds Link 95 frames eats it (items.md "Shield"); the route crosses or fights
Like-Likes in 6:0x19, 0x38, 0x3a and 9:0x17, 0x56, 0x03. An eaten shield is 90 rupees more (0x46 or 0x4d) and a
detour; whether a 100% run must end with it is open question 3.

## The rupee budget against the shops

The purse holds 255. Prices: blue candle 60, magic shield 90, blue ring 250, food 60, wood arrows 80, two bomb
upgrades 100 each, a blue potion 40: **780**, and about 5 arrows (1 rupee a shot: Level 6's Gohma 1, Level 8's Gohma
3, Ganon 1). The route's fixed sources: the secret caves of 0x67, 0x56, 0x48, 0x28, 0x2d, 0x3d, 0x0f, 0x62, 0x51, 0x13
and 0x6b (**500**) and the room rupees on the way (4:0x11's 10; 5 each in 5:0x57, 7:0x38, 8:0x7d, 0x6e, 0x4e, 9:0x15,
0x62: 45). The rest, **about 250 rupees, must come from drops** (or a farm). The ledger with no drop at all (`purse`),
and what the drops must have brought by each purchase:

| Event | Rupees | Purse | Drops needed so far |
|---|---:|---:|---:|
| Dungeons 3-4 (4:0x11) | +10 | 10 | 0 |
| 0x67 rock wall | +30 | 40 | 0 |
| **0x66 blue candle** | −60 | 0 | 20 |
| 0x56, 0x48 trees | +40 | 40 | 20 |
| 0x28 tree, 0x2d wall, 0x3d Armos | +90 | 130 | 20 |
| **0x4d magic shield** | −90 | 40 | 20 |
| 0x0f | +100 | 140 | 20 |
| 5:0x57 | +5 | 145 | 20 |
| **5:0x17 bomb upgrade** | −100 | 45 | 20 |
| **0x34 food** | −60 | 0 | 35 |
| **0x44 wood arrows** | −80 | 0 | 115 |
| 0x62 tree | +100 | 100 | 115 |
| 7:0x38 | +5 | 105 | 115 |
| **7:0x48 bomb upgrade** | −100 | 5 | 115 |
| 0x51 tree; Level 6's Gohma (1 arrow) | +9 | 14 | 115 |
| **0x33 blue potion** | −40 | 0 | 141 |
| 0x13 wall, 0x6b tree | +130 | 130 | 141 |
| Level 8 (0x7d, 0x4e, 0x6e; the Gohma's 3 arrows) | +12 | 142 | 141 |
| **0x34 blue ring** | −250 | 0 | 249 |
| Level 9 (0x15, 0x62; Ganon's arrow) | +9 | 9 | 249 |

The drops must bring 20 rupees by 0x66 (Dungeons 3 and 4), 115 before Level 7, 141 by 0x33 and about 250 in all.
The potion is bought before the ring because the ring empties a full purse (cap 255) and nothing lies between 0x34
and Level 9. The drop table (enemies.md "Drop tables") gives a rupee or five on one kill in six to one in two by
monster group, and every tenth kill in a row without a hit 5 rupees; what today's runs pick up is not measured
(d3first's shops are topped up by cheats, d3first.md "Rupees"): **open question 4**. Levers if it falls short: the
arrows at 0x6f instead (on the coast below 0x5f, after 0x62's 100; moves 80 of the 115 past Level 7), Level 8's
rupee stash (10), 0x4e (10), 0x71 (30), and a farm in a room of group-1 monsters (Zols, blue Tektites, Red Leevers:
0x7b's six Red Leevers are on the route). Nothing may be bought between 0x6b's 100 and the ring.

## Bombs

The bag is 8 until 5:0x17 (12, filled), 16 from 7:0x48 (filled). Walls the 100% route adds to d3first's: 0x67, 0x2d
(before Level 2's refill: d3first already cheats 1:0x53's and 0x2c's when the bag is empty), 5:0x16 E (paid back at
once by the refill), 0x33, 0x13, 0x7b, 8:0x3e N, 9:0x26 E, 0x27 N, 0x17 N. After the fill at 7:0x48 (16) the route
needs Level 7's four walls left (0x19, 0x1a, 0x0c, 0x29), Level 6 one (0x28), 0x33, 0x13 and 0x7b one each, Level 8
three, 0x05 one, Level 9 eight (d3first's five inside, the ring's three): 20, against the 16 and 7:0x1b's 4 (d3first
fights for them when the bag isn't full). Link reaches 9:0x16 with 7, Patra 1's 4 (fought) make 11, and 4 are left
after Level 9's last wall; 8:0x3f's 4 (its 3 Darknuts and 3 Gibdos need not die) are slack. With no drop at all no
wall from 7:0x48 on needs a cheated bomb, where d3first plans Level 9 by Patra 1 and a reserve.

## Keys

d3first's ledger (d3first.md "Ledgers": 6 keys entering Level 5, 5 entering Level 7, 2 entering Level 6), with: 5:0x06
S −1 and 0x16's key +1; 7:0x58 N −1; Level 6 with the rod opens 0x79 W, 0x29 N, 0x19 N and 0x1c S against 0x58's,
0x29's and 0x2d's keys (one key carried in spares 0x7a's fight, level-6.md); Level 8 skips 0x7f with a key carried in
and pays 0x4e N and 0x2e N with 0x5e's key and the carried one; from the magic key on, nothing. Unchecked: it holds if
d3first's counts do.

## The recorder chain

d3first's plays stand to Level 6: out of Level 5 (0x0b, two facing down: 0x45), 0x55's dock warp (N, a turn W, N:
0x34), 0x3f's dock warp (N N: 0x31; the index on Level 7). Out of Level 6 the hundred route walks (the bracelet), so
the index is still on Level 7 out of Level 8, where d3first's is on Level 2. Walked (below): N and E step the index
up, S and W down, over the levels whose piece Link holds; out of 0x6d three plays facing down land in 0x45, 0x55's
dock warp is d3first's (N, a turn W, N, or W then N), and out of 0x34 three plays facing down land in 0x37.

## Estimated time

d3first's golden race is 32:03 (2.0.3.0, nothing cheated) and its median win 33:56: 275 steps, about 420 frames a
step with the fights. The 100% draft adds 73 steps (about 30,700 frames at that rate), the rupee count-downs of 780
rupees spent and 545 earned (2 frames a rupee, about 2,650, partly under the hold-ups), about 20 more items held up
(`$7F` frames each, about 2,500), and the fights added in Levels 2, 6, 8 and 9. **Estimate [INFERENCE]: 10 to 12
minutes more than d3first, a golden run near 43 minutes, a median near 46**, before any rupee farm the drops make
necessary.

## Walked

`scripts/experiments/hundred_walks.py`, four runs of the queue (jobs #6232, #6263, #6275, #6281). Each starts from a
d3first route state (`triforce/states/d3first_*`) or the dungeon probe (`triforce/probe.py`), with what the hundred
route holds there written by RAM. Monsters are emptied every frame while Link walks (staging; the overworld's tile
objects, the dock and the whirlwind kept), so **nothing here measures a fight, a crossing or a heart**. Link walks
by buttons over the room's tile grid (a BFS for his 2x2 body); items are used by pressing B with the item selected
and the facing written by RAM.

| Where (steps) | What the game did |
|---|---|
| D4 → D1 (53-70), from `d3first_0_45c_0` with 30 rupees and 4 bombs | the raft to 0x55; S to 0x65, E to 0x66 and 0x67; a bomb from (70,5D) facing N opened 0x67's rock wall; its cave gave 30 (60 rupees); back W in 0x66's shop the right ware was the blue candle (60 → 0 rupees, `InvCandle` 1); W 0x65, N 0x55, E 0x56: the blue candle from (A0,BD) facing N burned its tree, the stairs led to 10 rupees; N 0x46, E 0x47: the candle from above, (B0,8D) facing S, burned its tree, the take-any's right ware was the heart container (5 → 6); E 0x48: the candle from the W, (B0,5D) facing E, burned its tree, 30 rupees (40); N 0x38, W 0x37 |
| D2 → D5 (133-141), from `d3first_0_0be_0` with 9 containers | 0x0b S into the Lost Hills, W 0x1a, N 0x0a; the cave's middle ware was the white sword (`InvSword` 1 → 2); S 0x1a, E 0x1b, then N three times back into 0x1b and the fourth into 0x0b |
| D5 (148-150), the probe in 5:0x16 with the route's Level 5 holdings, 150 rupees | a bomb from (C0,8D) facing E opened 0x16's E wall; in 0x17 at (78,98) the old man took 100 (150 → 50) and the bag went 3/8 → 12/12 |
| D7 (188), the probe in 7:0x48 from S, 150 rupees, the bag 12 | at (78,98): 150 → 50 rupees, the bag 2/12 → 16/16 |
| D6 → D8 (249-266), from `d3first_0_22c_0` with the red candle, 16 bombs, 60 rupees and the letter | 0x22 S, 0x32 E, 0x33: a bomb from (A0,5D) facing N opened its rock wall into a medicine shop; **B with the letter selected on arrival left it unshown and no potion was bought** (unchecked: when B counts is HundredShop's); N by the right opening into 0x23, E 0x24: touching the Armos at (E0,80) from (D0,7D) and walking onto its spot gave the bracelet (`InvBracelet` 1); N 0x14, W 0x13: a bomb from (20,5D) facing N, 30 rupees; back E, S, W into 0x23, **whose E part does not join its W part** (the grid; the first walk found no way to the rock from 0x33's right opening): S to 0x33 by the right opening, N by the left one into the W part; pushing Up from (30,9D) moved the rock (0x23's flag `$20`); the stairs at (40,90) led into the shortcut cave, whose stairs at X `$50`, `$80`, `$B0` led to 0x49, **0x79** and 0x1d; from 0x79 E, E: 0x7b's rock wall from (90,5D) facing N, the take-any's right ware was the heart container (13 → 14); N 0x6b: the red candle from (80,BD) facing N burned its tree, 100 rupees (90 → 190). Leaving 0x6b E the walker stepped back onto the stairs: 0x6b E, 0x6c and 0x6d from the W are unchecked |
| D8 → D9 (291-297), from `d3first_0_6dc_0` with the index on Level 7 (written) and all eight pieces | every sequence of 1-3 plays (the r36 search): SSS (and SSW, SWW, WWW) land in 0x45, the last play's window 49 frames; NN and EE land in 0x37; at 0x55 after the raft and the clip into the water, NW and WN land in 0x34 (window 62); out of 0x34 SSS and WWW land in 0x37 (window 65, a one-frame turn first) |

Not walked: the letter (0x0e), the magic shield (0x4d), the potion and the blue ring purchases, 0x28's, 0x2d's,
0x62's and 0x51's caves, the magic boomerang, the rod, the book and the magic key (the level documents' traces walked
those dungeon ways with the fights skipped), 0x06's key door and 0x16's ladder in Level 5, 0x58's door in Level 7,
Level 9's ring detour (first-quest.md walked it on Nov 13), and every fight.

## Which section's support each step needs

| Steps | What | Section |
|---|---|---|
| 60, 251, 295 | the blue candle (0x66), the potion with the letter shown (0x33), the blue ring (0x34) | HundredShop |
| 57-58, 63, 65-68, 91, 98, 99, 181, 210, 255, 264 | the secret rupee caves (bomb, burn, Armos), the take-any of 0x47; the trees burned with the **blue** candle (one fire a room visit) until Level 7's red one | HundredShop (the economy: the caves' rupees as waypoints and game.yaml cave rooms); the candle's action exists (d3first's 0x6d) |
| 100 | 0x4d's shop: the magic shield | HundredShop (buying), HundredShield (the blocks; the Like-Likes) |
| 108 | the magic boomerang | none of the five: the boomerang's own action (off for d3first, kept working) |
| 128 | 0x0e's letter | HundredShop |
| 133-141 | the white sword, the Lost Hills | exists (d2first: the sword's waypoint, `exit: maze`) |
| 147-151, 186-190 | the bomb-capacity men | HundredShop |
| 234-240, 267-273 | the rod; the book | HundredWand |
| 235; 6:0x38, 0x3a; 9:0x17, 0x56, 0x03 | Like-Likes with the magic shield held | HundredShield |
| 252-260 | the bracelet under 0x24's Armos; 0x23's rock and the shortcut cave | HundredBracelet |
| 277-285, 305-347 | the magic key; Level 9's doors with it | HundredKey |
| 291-297 | the recorder out of 0x6d and 0x34 with this chain, 0x55's dock warp again | none of the five: the whirlwind macros and the dock warp (d3first's engine) |
| 312-322 | the red ring detour | exists (d2first's `ring-07`, before 2.0.3.0) |

On the map the two bomb upgrades show as one `bomb-upgrade` item (the sidebar lists an item once).

## Open questions

1. **What counts as 100%.** The draft takes every item including the superseded ones (blue candle, blue ring, wood
   sword, white sword, boomerang, wood arrows). If 100% is the final inventory only, the blue ring (250, the ring trip
   of steps 291-297) drops out and the rupee budget closes with drops of about 0 instead of 250; the blue candle
   stays (it pays for itself before Level 1: 40 rupees and 0x47's heart). Maps and compasses are not counted.
2. **Potions.** The owner's rule (Nov 19: no potions, no CONTINUE) stands for the run; the draft buys one blue potion
   as the item and never drinks it. Should a 100% run drink potions (the survival budget changes), and is the item
   the blue potion (40) or the red (68)?
3. **The magic shield at the end.** Six Like-Like rooms come after it is bought. Must the run end holding it (a
   rebuy: 90-160 rupees and a detour), or is having bought it enough?
4. **The drops.** About 250 rupees must come from drops (115 before Level 7). Measure what today's networks pick up
   per segment on the 2.0.3.0 replays before choosing between a farm and a cheaper order.
5. **The blue candle's first purchase** needs 20 rupees from Dungeons 3-4's drops at 0x66; if short, the candle is
   bought at 0x0c on the way to Level 5 (no detour) and 0x56, 0x47, 0x48 and 0x28 move to the leg after Level 8
   (d2first's loop 0x38 S, 0x48, 0x47, back: +4 rooms; 0x56's 10 lost).
6. **The bracelet loop replaces the whirlwind to Level 2's screen.** Another way: the recorder to 0x3c as d3first,
   then 0x6d W to 0x6b and 0x7b and back (+6 rooms), the bracelet fetched elsewhere. Frames decide.

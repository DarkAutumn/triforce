# d3first: Dungeon 3 first, the wood sword to the grave — the route as built

The owner's second route (Nov 19; `docs/decisions.md` 2026-11-19 "Two routes"), the main route since 2.0.0.0
(`triforce/registry.py` `MAIN_ROUTE`), **corrected by the owner on Nov 21** (decisions 2026-11-21 "The program";
round 36): Dungeons 3, 4, 1, 0x2c's heart, Dungeon 2, 0x0f's 100 rupees, Dungeon 5, the whirlwind
to Level 4's screen, the raft to 0x55, **a dock warp there** to the meat under the Armos (0x34), the arrows (0x44),
Dungeon 7 (wood sword, 9 containers), the world wrap at 0x60, the hearts at 0x5f and 0x2f, **a dock warp at 0x3f**
into the graveyard (0x31), the magic sword (12), Dungeons 6, 8, 9 (0x47's heart and the red ring kept; no blue
candle: the red one from Dungeon 7). The wood sword until the magic sword (no white sword). The first walks
(`docs/routes/d3first-walks-a.md`, `d3first-walks-b.md`, scripts `scripts/experiments/r32_*.py`, `r32b_*.py`) were of
the first order; the corrected middle is walked in `d3first-walks-c.md`. **Round 38 (2.0.0.7, the owner): 0x2d's
bomb-wall rupee cave left the route** (0x2d crossed W → S; 0x3d's Armos cave stays; round38.md "0x2d dropped").
**2.0.3.0 (the owner, Nov 28 and Dec 3): no red ring and no heart at 0x47** ("The red ring is a simple snip of the
route, as we hit Patra 1 both times"; "skip the walk south for the extra heart between d8 and d9, the route lines
up"): 0x38 crossed W → N once after Dungeon 8, 9:0x16 once, W → N; Level 9 is entered with 14 containers; see
"2.0.3.0: without the red ring" below, which also lists the states that wait for the walk.
Data: `triforce/routes.yaml` `d3first` (275 steps), rooms in `triforce/game.yaml`; its start states are
`d3first_<name>` (`states: d3first`, `docs/architecture.md` "Routes").

```bash
.venv/bin/python zelda-map.py --route d3first
.venv/bin/python -c "from triforce import _native as n; print(len(n.route_steps('d3first')))"
```

## How it is written: shared blocks

Every dungeon's inside but Dungeon 3's way in, and the legs both routes take, are written once in routes.yaml's
top-level `blocks:` and spliced into both routes by `{include: NAME}` (`zelda::game_map` `parse_element`; the lead's
decision, Nov 19: "dungeon insides are written once"). `d2first` parses to exactly the steps it had before the
blocks (`tests/fixtures/d2first_steps.json`, every field of every step: `tests/test_game_map.py::
test_d2first_is_its_golden_list`). A change to a block reaches both routes. What differs between the routes inside
a block (the sword, heart containers, items, pieces, the bag) is in their start states, not in route data; a route
sets its own reserves on its own steps before a block, and a block's own reserve steps hold on both.

| Block | Steps on d3first | Rooms |
|---|---|---|
| `dungeon-3` | 14-23 | 3:0x69 from 0x59 (whose fight from N, step 13, is each route's own: d3first's reserve is 0 there) to the triforce: the raft cellar, back E by 0x59 and 0x5a, 0x5b's last pass, 0x5c, 0x4c, Manhandla, 0x3d |
| `to-level-4` | 24-30 | 0:0x74 cave → W to 0x45's mouth (the raft from 0x55) |
| `dungeon-4` | 31-52 | 4:0x71 to 0x03, the stretch `d4-island` |
| `dungeon-1` | 61-78 | 1:0x73 out S to 0:0x37 and back in, N by 0x63, 0x53's wall, the bow, to 0x36 (phase IX's) |
| `dungeon-2`, `dungeon-2-north` | 95-97, 101-104 | 2:0x7d to 0x6e; 0x2e to 0x0d. 0x5e, 0x4e and 0x3e (98-100) are each route's own (rounds 37 and 39): d3first crosses 0x5e and the Moldorm, d2first fights both |
| `dungeon-5` | 123-144 | 5:0x66 to 0x14 (the entrance, step 122, is each route's own) |
| `pond-42` | 154-157 | 0:0x54 to 0x42's pond (round 36: split from `to-level-7`, whose head d2first alone plays) |
| `dungeon-7`, `dungeon-7-east` | 159-177 | 7:0x79 to 0x2b; the entrance (158) and 0x1b (170) are each route's own (round 34): d3first keeps the bag for 0x1b |
| `graveyard` | 191-196 | 0:0x21's gravestone, the magic sword (12 containers), 0x31, 0x32, 0x22 (round 36: split from `to-level-6`) |
| `dungeon-6` | 197-212 | 6:0x79 to 0x0c |
| `to-level-8` | 213-218 | 0:0x22 (two plays facing up: Link turns first) to 0x6d's burned tree |
| `dungeon-8` | 219-228 | 8:0x7e to 0x2c |
| (own, 2.0.3.0), `to-level-9` | 229-231, 232-237 | 0:0x6d (one play facing down), 0x37, 0x38 W → N are d3first's own (d2first goes S from 0x38 for 0x47's heart); the block is 0x28 to 0x05: the ladder at 0x17, the rock wall |
| `dungeon-9`, `dungeon-9-from-60`, `dungeon-9-from-06`, `dungeon-9-tunnel`, `dungeon-9-to-ganon` | 238-239, 242-244, 246-250, 253-261, 264-274 | 9:0x76, 0x66; the tunnel to 0x14 and 0x15; the old man's 0x06 to 0x62; the tunnel, 0x20, 0x10 and the silver arrow; 0x51 to Zelda's room (`exit: end`). Each route's own between them: 0x56 (240; round 39: d3first fights it for its key), 0x55 (241; 2.0.3.0: the reserves differ), 0x16 (245; 2.0.3.0: d3first's one visit W → N, d2first's ring stretch), 0x61 (251-252, 262-263; round 44) |

## The route

Containers are Link's heart containers on entering the step (as the audit counts them, `entry_states.RouteIndex`:
3, and one per heart-container room the route went through before it); W = the wood sword, Ma = the magic sword.
Its own steps in full; the blocks by their rooms.

| Step | State | Room | Entry → exit | Family | Taken, done | Containers / sword |
|---|---|---|---|---|---|---|
| 0 | `start` | 0:0x77 | start → cave | ow-start | | 3 / none |
| 1 | `0_77cave` | 0:0x77 cave | S → S | ow-start | the wood sword | 3 / none |
| 2 | `0_77c` | 0:0x77 | cave → W | ow-start | | 3 / W |
| 3 | `0_76e` | 0:0x76 | E → W | ow-tektite | walked, or scrolled (CLIP E, then W) | 3 / W |
| 4 | `0_75e` | 0:0x75 | E → W | ow-leever | the wrap exit (CLIP E) into 0x74 | 3 / W |
| 5 | `0_74e` | 0:0x74 | E → cave | ow-tektite | Level 3 | 3 / W |
| 6 | `3_7cs` | 3:0x7c | S → W | zol | `bomb_reserve: 6` | 3 / W |
| 7 | `3_7be` | 3:0x7b | E → N | zol | the key | 3 / W |
| 8 | `3_6bs` | 3:0x6b | S → N | zol | kill all (10 Gels), the key | 3 / W |
| 9 | `3_5bs` | 3:0x5b | S → N | darknut | crossed (`treasure: skip`) | 3 / W |
| 10 | `3_4bs` | 3:0x4b | S → W | zol | kill all, the key, the W key door | 3 / W |
| 11 | `3_4ae` | 3:0x4a | E → W | stalfos-keese-gel | kill all (5 Keese), 4 bombs | 3 / W |
| 12 | `3_49e` | 3:0x49 | E → S | zol | the key | 3 / W |
| 13 | `3_59n` | 3:0x59 | N → S | darknut | emptied (five Red Darknuts); `bomb_reserve: 0` (round 32: 0x4a's bombs are the fight's) | 3 / W |
| 14-23 | | `dungeon-3` | | darknut, equipment-room, trap-room, boss-manhandla, zol | the raft, 0x5b's 4 bombs and E wall, 0x4c's E wall, Manhandla's heart, the piece | 3 → 4 / W |
| 24-30 | | `to-level-4` | | ow-tektite, ow-moblin, ow-octorok, ow-zora, ow-peahat | 0x64 scrollable; the raft from 0x55 | 4 / W |
| 31-52 | | `dungeon-4` | | (d2first's) | the ladder, 0x01's key, Gleeok's heart, the piece | 4 → 5 / W |
| 53 | `0_45c` | 0:0x45 | cave → S | ow-peahat | `bomb_reserve: 8` (the Olive Garden) | 5 / W |
| 54 | `0_55n` | 0:0x55 | N → E | ow-zora | off the dock, E | 5 / W |
| 55 | `0_56w` | 0:0x56 | W → N | ow-zora | | 5 / W |
| 56 | `0_46s` | 0:0x46 | S → E | ow-zora | new room (a Zora) | 5 / W |
| 57 | `0_47w` | 0:0x47 | W → E | ow-zora | scrollable | 5 / W |
| 58 | `0_48w` | 0:0x48 | W → N | ow-leever | | 5 / W |
| 59 | `0_38s` | 0:0x38 | S → W | ow-zora | | 5 / W |
| 60 | `0_37e` | 0:0x37 | E → cave | ow-octorok | Level 1 | 5 / W |
| 61-78 | | `dungeon-1` | | (d2first's) | out S and back in (0:0x37 cave → cave), 0x53's key and N wall, the bow, Aquamentus's heart, the piece | 5 → 6 / W |
| 79 | `0_37c_v2` | 0:0x37 | cave → E | ow-octorok | `bomb_reserve: 8` | 6 / W |
| 80 | `0_38w` | 0:0x38 | W → N | ow-zora | | 6 / W |
| 81 | `0_28s` | 0:0x28 | S → E | ow-zora | | 6 / W |
| 82-84 | `0_29w`, `0_2aw`, `0_2bw` | 0:0x29, 0x2a, 0x2b | W → E | ow-leever | new rooms; each scrollable | 6 / W |
| 85 | `0_2cw` | 0:0x2c | W → cave | ow-tektite | the heart rock's wall (one bomb facing N from (`$90`,`$A5`)) | 6 / W |
| 86 | `0_2ccave` | 0:0x2c cave | S → S | ow-tektite | `waypoint: heart` (the right ware) | 6 / W |
| 87 | `0_2cc` | 0:0x2c | cave → E | ow-tektite | | 7 / W |
| 88 | `0_2dw` | 0:0x2d | W → S | ow-zora | crossed (round 38: its rock wall's rupee cave dropped) | 7 / W |
| 89 | `0_3dn` | 0:0x3d | N → cave | ow-moblin | the Armos woken (`how: armos`) | 7 / W |
| 90 | `0_3dcave` | 0:0x3d cave | S → S | ow-moblin | `waypoint: rupees`: 30 | 7 / W |
| 91 | `0_3dc` | 0:0x3d | cave → S | ow-moblin | | 7 / W |
| 92 | `0_4dn` | 0:0x4d | N → W | ow-moblin | | 7 / W |
| 93 | `0_4ce` | 0:0x4c | E → N | ow-octorok | | 7 / W |
| 94 | `0_3cs` | 0:0x3c | S → cave | ow-octorok | Level 2 (the reserve of 8 holds: D5's walls) | 7 / W |
| 95-104 | | `dungeon-2`, 0x5e, 0x4e, 0x3e, `dungeon-2-north` | | (d2first's; 0x5e and 0x3e own) | 0x5e crossed (round 37); 0x3e crossed, the Moldorm left and its key with it (round 39); 0x1e's 4 bombs, Dodongo's heart, the piece | 7 → 8 / W |
| 105 | `0_3cc` | 0:0x3c | cave → S | ow-octorok | | 8 / W |
| 106 | `0_4cn` | 0:0x4c | N → E | ow-octorok | | 8 / W |
| 107 | `0_4dw` | 0:0x4d | W → N | ow-moblin | | 8 / W |
| 108 | `0_3ds` | 0:0x3d | S → N | ow-moblin | | 8 / W |
| 109 | `0_2ds` | 0:0x2d | S → N | ow-zora | | 8 / W |
| 110-112 | `0_1ds`, `0_1ew`, `0_1fw` | 0:0x1d, 0x1e, 0x1f | S → E, W → E, W → N | ow-peahat, ow-tektite, ow-peahat | 0x1e by the screen wrap: CLIP W, N along the E edge to Y `$5D`, E (the owner, Dec 25; "Clips" below); 0x1f's wall gap at X `$80` | 8 / W |
| 113-115 | `0_0fs`, `0_0fcave`, `0_0fc` | 0:0x0f | S → cave → S | ow-start | `waypoint: rupees`: 100 (open cave) | 8 / W |
| 116-118 | `0_1fn`, `0_1ee`, `0_1de` | 0:0x1f, 0x1e, 0x1d | N → W, E → W, E → N | ow-peahat, ow-tektite, ow-peahat | | 8 / W |
| 119 | `0_0ds` | 0:0x0d | S → W | ow-tektite | | 8 / W |
| 120 | `0_0ce` | 0:0x0c | E → W | ow-tektite | the wrap exit (CLIP E) onto the mountain top | 8 / W |
| 121 | `0_0be` | 0:0x0b | E → cave | ow-leever | Level 5 | 8 / W |
| 122 | `5_76s` | 5:0x76 | S → N | gibdo | `bomb_reserve: 8` | 8 / W |
| 123-144 | | `dungeon-5` | | (d2first's) | the Olive Garden, the recorder, Digdogger's heart, the piece | 8 → 9 / W |
| 145 | `0_0bc` | 0:0x0b | cave → recorder | ow-leever | two plays facing down, as he comes out | 9 / W |
| 146 | `0_45r` | 0:0x45 | recorder → S | ow-peahat | the raft S | 9 / W |
| 147 | `0_55n_v2` | 0:0x55 | N → recorder | ow-zora | **the dock warp** (the engine's): MOVE S, CLIP N into the water at X `$78`, RECORDER: N, a turn W, again | 9 / W |
| 148 | `0_34r` | 0:0x34 | recorder → cave | ow-leever | set down at (`$80`,`$8D`); the Armos | 9 / W |
| 149 | `0_34cave` | 0:0x34 cave | S → S | ow-leever | `waypoint: food` (60) | 9 / W |
| 150 | `0_34c` | 0:0x34 | cave → S | ow-leever | | 9 / W |
| 151 | `0_44n` | 0:0x44 | N → cave | ow-zora | | 9 / W |
| 152 | `0_44cave` | 0:0x44 cave | S → S | ow-zora | `waypoint: arrows` (80), `rupee_reserve: 2` | 9 / W |
| 153 | `0_44c` | 0:0x44 | cave → S | ow-zora | | 9 / W |
| 154-157 | | `pond-42` | | ow-zora, ow-moblin | the pond (the recorder, no index step) | 9 / W |
| 158-177 | | 7:0x79, `dungeon-7`, 7:0x1b, `dungeon-7-east` | | (d2first's, the entrance and 0x1b own) | the red candle, the meat given, Aquamentus's heart, the piece | 9 → 10 / W |
| 178 | `0_42c` | 0:0x42 | cave → S | ow-moblin | `bomb_reserve: 8` (every bomb for the walls) | 10 / W |
| 179 | `0_52n` | 0:0x52 | N → W | ow-moblin | | 10 / W |
| 180 | `0_51e` | 0:0x51 | E → W | ow-moblin | the wrap exit into 0x50 | 10 / W |
| 181 | `0_50e` | 0:0x50 | E → S | ow-lynel | | 10 / W |
| 182 | `0_60n` | 0:0x60 | N → W | ow-lynel | the wrap exit round the world into 0x5f | 10 / W |
| 183 | `0_5fe` | 0:0x5f | E → N | ow-zora | the ladder clip, the ladder heart | 10 / W |
| 184 | `0_4fs` | 0:0x4f | S → N | ow-zora | | 11 / W |
| 185 | `0_3fs` | 0:0x3f | S → N | ow-zora | the raft | 11 / W |
| 186-188 | `0_2fs`, `0_2fcave`, `0_2fc` | 0:0x2f | S → cave → S | ow-start | `waypoint: heart`; the raft back | 11 → 12 / W |
| 189 | `0_3fn` | 0:0x3f | N → recorder | ow-zora | **the dock warp** (the engine's): MOVE S, CLIP N into the water at X `$58`, RECORDER: N twice | 12 / W |
| 190 | `0_31r` | 0:0x31 | recorder → N | ow-ghini | set down at (`$80`,`$AD`) | 12 / W |
| 191-196 | | `graveyard` | | ow-ghini, ow-lynel | the magic sword (12) | 12 / W → Ma |
| 197-212 | | `dungeon-6` | | (d2first's) | Gohma's heart, the piece | 12 → 13 / Ma |
| 213-218 | | `to-level-8` | | (d2first's) | two plays facing up (index on Level 7: Link turns first): 0x3c; 0x6d's tree | 13 / Ma |
| 219-228 | | `dungeon-8` | | (d2first's) | Gleeok's heart, the piece | 13 → 14 / Ma |
| 229-231 | `0_6dc`, `0_37r`, `0_38w_v2` | 0:0x6d, 0x37, 0x38 | cave → recorder; recorder → E; W → N | ow-moblin, ow-octorok, ow-zora | one play facing down: 0x37; 0x38 crossed once (2.0.3.0: 0x47's heart left); bomb reserve 6 | 14 / Ma |
| 232-237 | | `to-level-9` | | (d2first's) | 0x28, 0x27, the ladder at 0x17, 0x07, 0x06, 0x05's wall | 14 / Ma |
| 238-274 | | `dungeon-9`, 0x56, 0x55, `dungeon-9-from-60`, 0x16, `dungeon-9-from-06`, 0x61, `dungeon-9-tunnel`, 0x61, `dungeon-9-to-ganon` | | (d2first's; 0x56, 0x55, 0x16, 0x61 own) | 0x56's key (round 39: its 2 Zols and 2 Like-Likes killed, the ladder to the key), Patra 1 passed or fought by the bag (2.0.3.0), no red ring, the silver arrow, Ganon, Zelda (`exit: end`) | 14 / Ma |

Dungeon entrances (`crates/zelda/tests/d3first.rs`, `tests/test_game_map.py`): Level 3 with 3 containers and no
piece; Level 4 with 4, the raft, piece 3; Level 1 with 5, the raft and the ladder, pieces 3 and 4; Level 2 with 7,
the bow too, pieces 1, 3, 4; Level 5 with 8, pieces 1-4; Level 7 with 9, the recorder, the food and the arrows,
pieces 1-5; Level 6 with 12 and the magic sword, pieces 1-5 and 7; Level 8 with 13, pieces 1-7; Level 9 with 15,
all eight.

**The recorder chain** (round 36, `scripts/experiments/r36_recorder_search.py`: every sequence of one to three
plays, each facing, the one-frame turn before a later play, played in the emulator from the route's states with the
chain's index carried; the game's index `$523` is stepped by every overworld play, so the plays are one chain):

| Where | Index in (level) | The plays | Second play's window (staging) | Lands |
|---|---|---|---|---|
| 0:0x0b out of Level 5 | 0 (L1), pieces 1-5 | 2 facing down, as Link comes out | 63 frames | 0x45 (`$80`,`$8D`), index on L4 |
| 0:0x55, in the water | L4 | N, a one-frame turn W, again | 62 | 0x34 (dock warp) |
| 0:0x3f, in the water | L4, pieces 1-5, 7 | 2 facing N | 51 (X `$58`) | 0x31 (dock warp), index on L7 |
| 0:0x22 out of Level 6 | L7, pieces 1-7 | Link turns up (N or E), then 2 facing up | 64 | 0x3c, index on L2 |
| 0:0x6d out of Level 8 | L2, all | 1 facing down | - | 0x37 |

The search's tie-breaks: fewest turns between plays, fewest plays, fewest turns before the first, the widest window.
Out of Level 5 three plays up also land in 0x45 (57 frames, a turn first); every landing in 0x45 leaves the index on
Level 4, so no way to Level 4's screen changes 0x55's or 0x3f's plays. In the water only N and W turn Link in place
(S and E move him). The owner's memory ("twice north" at 0x55, "once" at 0x3f): by the arriving index, two N plays at
0x55 land in 0x34 only from Level 2's index and one N play at 0x3f lands in 0x31 only from Level 5's or Level 6's;
no history of this order gives either (the 0x34 landing needs Level 4 at the pickup). Misses: at 0x55 a late
second play lands in 0x77, N N in 0x26, W W in 0x2b; at 0x3f a late second play lands in 0x77, N W in 0x34.

**The dock warps** are played by the engine (`zelda::Session::set_warp`, the step's level from
`GameCompletion::warp`): on the dock below its trigger after the raft's ride down the mask is MOVE S only (any
other step boards the raft back up); where the block clip N into the water is legal (`zelda::clips::dock_clip_at`:
X on the grid W of the dock, T = the dock's row + 8 and the row stopped by water, G and G' land) CLIP N only, and a
MOVE along the land stops on the clip's column (`dock_spot`, the nearest the dock: 0x55 `$78`, 0x3f `$58`); in the
water on the row RECORDER only, which plays every play the index needs (`Executor::run_warp`: N for a step up,
W for a step down, the turn one frame before the B on the first free frame) and waits for the pickup. The landing
is `Whirlwind_PrevRoomIds[level] - $10` (`zelda::game_map::dock_landing`; route entry `recorder`). A whirlwind out of
a dock room into any other room ends a chain run `stuck` (`dock-warp-missed`).

**No dock clip near the screen's W edge** (the owner, Dec 3, 2.0.3.0: "don't allow the clip when link is too close
to the screen edge [...] 1.5 tiles (or closer) to the west edge"). 0x3f's clip is legal by its tiles from X `$00` to
`$58`; 14 of 2.0.2.0's 1000 runs ended stuck in 0x3e. In the watch pack's (seed 42,
`~/zelda/slices/2.0.2.0-candidate/stuck/00000042-ox3e-*`), back in 0x3f from the W at X `$00`, Link clipped there
with the index already on Level 7 (two plays: N, then one stepping down), and the turn W before the second play, on
the screen edge's bound, scrolled him into 0x3e (asm:Link_CheckScreenEdge: X `$00` and W held, even with water
ahead), back and forth until `bounce-limit`. Both dock masks now leave CLIP N off below X `$1F`
(`zelda::clips::DOCK_CLIP_WEST_BOUND`: asm:Link_BorderBounds' inner left bound, below which facing W drops the play's
B, so the clip's grid X `$00`-`$18`, a tile and a half or closer); the helped dock offers MOVE E alone there (on to
`$20`, its westmost clip), the unaided one the family's own actions. 0x55's westmost clip is `$20`: only 0x3f's
reaches the band. The route's spots (`$78`, `$58`) are unchanged.

**The engine's macros** (round 40, for the fresh generation 2.0.1.0; routes.yaml's top-level `macros:`; decisions
2026-11-23 "The fresh generation's design calls"). The owner's rule: a macro is a fixed button sequence the network
chooses as one of its actions, "not that the macro performs dodging for it"; it is masked by Link's position only (as
the screen wrap's CLIP is), never by where a monster or a shot is. Both switches are off as landed: today's networks
(2.0.0.12) play the whirlwinds by hand and the docks with their give-ways ("I want the docks to stay for current
version, but in the next team gets no help from swords or dodging").

- `whirlwinds: [{level: 0, room: '0x0b'}, {level: 0, room: '0x22'}]`: out of Level 5 and out of Level 6 RECORDER is
  the whole whirlwind: offered wherever the sequence plays from Link's position (`zelda::whirlwind::macro_facing`:
  plays still to make, the recorder playable, a facing that starts the sequence reached by the input model, Link's own
  facing first, else a turn left or right, which keeps the whirlwind's row and never walks into the level's mouth),
  whatever he faces; it turns him, plays every play the index needs on the first free frame after the last freeze
  (0x0b: two facing down, as he comes out; 0x22: a turn E, two facing up: the search's sequences above) and waits for
  the pickup. Off, the network turns and plays each RECORDER itself, masked by facing (as since round 26).
- `unaided_docks: true`: the two give-ways of the dock warps go (SWORD S forced while a monster stands below the dock,
  WAIT forced while a shot flies); the plays (MOVE S off the dock, CLIP N where the clip is legal and X is `$1F` or
  more, RECORDER on the water spot) are offered beside the family's own actions where Link's position lets them work,
  and MOVE N, W and E stay off the dock below its trigger (each boards the raft back up). The network times the plays.

Measured in round40.md "Engine macros": the macros played blind from the route's states over many seeds (how often a
fixed sequence lands and how often Link is hit while it plays: what a network choosing the moment must learn to
avoid), and today's networks with the docks unaided (the baseline the fresh networks must beat).

**Clips.** The screen scrolls the walks found cheaper (0x76, 0x64, 0x47, 0x29-0x2b: the plain wrap W/E) are CLIP
actions the families choose (`clips: true`), nothing in the steps. **0x1e from W to E is wrapped too** (the owner, Dec 25,
of the 29:58 record: "He should screen wrap to the W wall, walk north until his head touches the rocks (IE could still
walk half a tile higher, but doesn't) then go E"): ow-tektite's `clips: {wrap_ways: true}` offers CLIP W on the W edge's
rows and makes it the objective's way (game.yaml `wrap_way`), and the exit is judged by the row he comes out on, Y `$5D`,
0x1f's row. From 2.0.1.0 to 2.0.6.0 that row's `span` had vetoed the wrap. 1,000 whole games of 2.0.6.0 with it against
the same seeds without: 879 won against 883, 3.35 s sooner at Dungeon 5's door. **0x31 from N to E** (step 194) is wrapped the same way from 2.1.0.0 on (ow-ghini's
`clips`): S along the W side to Y `$75`, CLIP W, out E. The wrap exits of 0x75, 0x0c, 0x51 and 0x60, and
both dock clips, are the only ways through those rooms on this route (no `stretch:`, clips only, the owner's Nov 18
rule): a run with the run-time switch off has no way past them. The shared blocks keep their stretches
(`d4-island`, `arrow-20`, `arrow-20n`; `ring-07` is d2first's alone since 2.0.3.0).

## New vocabulary and game data

- routes.yaml `blocks:` and `{include: NAME}` (above).
- `waypoint: blue-candle`: a purchase as `arrows`/`food` (`zelda::objectives` `WAYPOINT_BLUE_CANDLE`, done once Link
  holds a candle; game.yaml `PURCHASES`): 0:0x0c's shop cave (`treasure: blue-candle`, `treasure_tile: [19, 11]`,
  `requires_rupees: 60`, the other wares' squares kept off by `path_costs` as 0x44's). Dungeon 7's red candle stays
  `waypoint: candle` (a cellar's item, taken whatever candle Link holds).
- game.yaml room entries with `routes: [d3first]`: the room as d3first plays it (`zelda::game_map` `parse_rooms`,
  `GameMap::route_map`): over a shared entry its keys replace the shared ones and its `exits:` are added; without one
  it is a room only d3first has. The envs, the chain and the state builder play the map of the episode's route
  (`Session::set_map`; `_native.Game(route=)`, `game_rooms(route)`, `specialist_for(room, route)`). d3first's own:
  0x0c's, 0x2d's, 0x62's and 0x3d's caves (the `cave` exits and the in-cave rooms: 30, 100 and 30 rupees), 0x2d's
  rock wall (`requires_bombs`, `bomb_secret: [10, 2]`, the 30 secret; round 38 dropped 0x2d's wall and cave), the tags 0x29, 0x2a, 0x2b ow-leever, 0x46
  ow-zora (its one monster a Zora, as 0x47's), 0x62 ow-moblin, 3:0x4a stalfos-keese-gel. Walk A proposed ow-octorok
  for 0x46; its monsters are one Zora. d2first plays the shared rooms, the data its models were trained on: in a
  first form (one map for both) the new tags opened paths for d2first's off-route objective (ow-lynel's wrong exit
  from 0x60 into 0x50 then pointed S), 0x2d's wall offered BOMB and a granted bomb on d2first's crossings, and the
  rule written against that (no bomb on a step crossing a rock-wall room) took d2first's granted bomb at 0x67 S -> E
  (the schema 5 traces of ow-lynel, ow-zora, ow-tektite and ow-octorok, `tests/test_obs_legacy.py`); with the route maps
  they are what they were (`game_map::tests::a_routes_own_rooms_leave_the_shared_map_alone`, `crates/zelda/tests/
  d3first.rs` from d2first's `0_2ds_0` and `0_3ds_0`).
- Families gain rooms (routes.yaml `families`, `specialists/*.yaml` `rooms:`): ow-zora 0x46 and 0x2d's cave (gone in round 38);
  ow-leever 0x29, 0x2a, 0x2b; ow-moblin 0x62, its cave and 0x3d's cave; ow-tektite 0x0c's cave; stalfos-keese-gel
  3:0x4a. Their `start_states` globs (`0_46*`, `0_29*`, `0_2a*`, `0_2b*`, `0_62*`, `3_4a*`) come with the first
  states (a glob matching no state is refused: `tests/test_entry_states.py`).
- Segments and scopes: `eval_batch.ROUTE_SEGMENTS['d3first']` (`D3FIRST_SEGMENTS`, `_TARGETS`, `_MILESTONES`),
  `room_stats.ROUTE_SCOPES['d3first']`; `ROUTE=d3first TAG=... scripts/experiments/r56_chains.sh`.

## Bombs: the owner's three rules (round 37, 2.0.0.6)

The owner watched a golden replay (Nov 22). His words:

1. "In dungeons, link should only use bombs in rooms it somehow needs to clear. For example, it's fine to use bombs
   in 0x59 because we have to clear the room to open the south door, in 0x69 it needs to slide past the darknuts to
   get the raft, then out of the room (I use sword-hit an enemy to make them pass-through in this room, not kills
   with bombs)."
2. "Some rooms I want to explicitly say 'don't use bombs in this room' [...] 0x5b is a great example, the point of
   fighting the darknuts in that room is to get the bomb drop, wasting the bombs to kill them is not the right play.
   BUT link still needs to bomb the wall to get through there. So no bombs except the 1 to blow up the wall."
3. "I want to raise the 'get bombs from this room' floor, so in 0x5b he should fight the darknuts if he has 7 or
   less bombs, up from whatever it was. This is a blanket rule not for this room."

And over all three: "we must ALWAYS allow bombs and deeply encourage them if we are on the 10th kill force drop, no
matter the room or enemies, that remains true." With one exception (Nov 28, the last item below): "the 10th streak
is unimpeachable [...] However we need a way to disable the '10th bomb slot' in rooms where no human would choose to
do it [...] only PERFECT play will kill a wizzrobe several rooms later to get the bombs, so we simply shouldn't bomb
for the 10th in that room."

They are routes.yaml's top-level `bomb_rules:` under `d3first` (`zelda::game_map::BombRules`; `d2first` names none
and is unchanged: the owner puts it in scope "when we go back and work on that single-model", and the same entry
under its name switches them on there):

- `fights_only: true` (rule 1). In a dungeon room BOMB is a weapon only while the objective fights the room
  (`zelda::objectives::GameCompletion::weapon_bombs_off`, from the objective's own kind every step: a shutter the
  monsters hold on the step's exit, a treasure or a block that waits on the kills and the step takes, a boss). Where
  the route only crosses, or once the fight is over, a `free` family's mode is capped at `required`: BOMB only at
  the intact wall the step leaves through, and the 10th damage-free kill's bomb. `tenth`, `required` and `never`
  place no weapon bomb already; in a fight the family's mode and the reserve stand as before. The overworld is
  untouched. 3:0x59 (from N: five Red Darknuts, the S shutter) is a fight; 3:0x69 both ways is a crossing.
- `wall_only: [...]` (rule 2). "Rooms where the owner forbids bombs but for the wall": in these BOMB is never a
  weapon, a fight or not (the cap at `required` whatever the family's mode or the step's). It named 3:0x5b until
  2.0.2.0, whose own budget replaced it (`bomb_budgets`, below); the list is empty on `d3first` now.
- `treasure_below: 8` (rule 3). Every step that takes a room's game.yaml bombs (no `treasure:`, or a step's own
  `{if_bombs_below: M}`, which gives way) fights for them when Link comes in with 7 or fewer and crosses with 8 (the
  bag); judged on entering (`GameCompletion::step_treasure`), so the wall bomb Link spends in 3:0x5b with a full bag
  turns no crossing into a fight beside the opened wall (round 23's trouble), and the decision holds for the visit:
  the treasure is taken while Link holds fewer than the bag's maximum (the owner on 8:0x3f: in with 2, a drop to 6,
  the room's bombs left on the floor by the shared step's live `{if_bombs_below: 5}`); a treasure lying in the room
  is wanted below the maximum whatever he came in with. Under the floor, dropped bombs below the maximum are targets
  in every family and, once the fight is over, the only targets while Link can reach them (`Objective::bag_drops`;
  none at 8). On `d3first`: 3:0x4a, 2:0x1e, 5:0x65 eastbound (its four lie in the open: a pickup, no fight), 7:0x1b
  (its own floor, below), 8:0x3f (the shared step's 5 gives way), 9:0x16 northbound. A room's own floor is
  `treasure_below_rooms: [{level, room, below: N}]`: 3:0x5b's last pass has 7 (2.0.2.0, the owner, Nov 28: "only
  fight the room if at 6 or fewer bombs on entry, 5 or fewer after dropping the bomb for the doorway"); 7:0x1b, the
  Blue Goriyas, has 6 (2.0.3.0, the owner, Dec 4: "Lower 7x1b's floor to 5. Don't fight with 6+.": fought with 5 or
  fewer, crossed with 6 or more; the blanket 8 before); its full crossing would be `below: 2` (the owner: "you have
  the ability to skip that fight for bombs if it kills too many runs"; measured both ways in round37.md, `d7` 12.6%
  with the floor, 12.7% crossing: the runs bring 0.21 bombs, so nearly every visit fights either way).
- `treasure_wall_only: true` (round 40; the owner, Nov 26: "we should NOT be using bombs in rooms we fight for bombs,
  other than 10th streak to get more bombs or to open wall-doors"). Every step that takes its room's bombs (the
  floor's steps above) plays as a `wall_only` room, a fight for them or a crossing with a full bag alike: BOMB only
  at the wall the step leaves through and on the 10th damage-free kill. One rule over the route, not a room list or a
  `bombs:` per step: it follows the steps that take a room's bombs as the route changes, and the steps that leave
  them (3:0x5b's first pass, 9:0x16 southbound) are untouched. Play changes at one step: 8:0x3f's Darknuts (`free`,
  above the reserve of 2) lose their weapon bomb. 7:0x1b's Blue Goriyas had it off already by the step's `bombs:
  tenth` (the same, replaced by the rule); 2:0x1e's Red Goriyas by the reserve of 8 there; 3:0x4a, 5:0x65 eastbound
  and 9:0x16 northbound are `required` families'; 3:0x5b's last pass plays its own budget (below).
- `wall_first_rooms: [3:0x5b]` (round 40, the fresh generation; the owner's ordering, decisions 2026-11-24 "Dungeon
  3's bombs": "Leave that room with 7 isn't a hard rule. 6 is fine. 7 is if we didn't drop to 4, and had a bomb to use
  on the wall THEN pick up the treasure bomb drop"). On the last pass (W to E, through the room's own bomb wall) the
  wall is bombed before the room's four are a target whenever taking them first would overflow the bag (5 or more of
  his own), and the floor above is judged on Link's own bombs at every decision there, the wall's bomb counted back
  in once it is laid (2.0.2.0): under 3:0x5b's floor of 7, in with 7 or 8 the wall and out (6, 7), in with 5 or 6
  the wall, the fight, the four, out with 8; with 4 or fewer the order as before (in with 4, out with 7).
  Every bag test of these rules counts Link's own bombs, never a cheated wall bomb in the bag (docs/architecture.md
  "Link's own bombs").
- `wall_fight_rooms: [{level: 1, room: '0x53'}]` (2.0.3.0; 1:0x53 alone, on in stage 1: decisions 2026-12-05
  "Stage 1's open choices", the owner: "definitely on now, don't let teachers learn bad habits then try to train it
  out of them"; the owner, Nov 30: "push hard north, drop the bomb to open the wall (hopefully kill stalphos with the
  bomb too) and fight stalphos while waiting for the bomb to go off";
  docs/experiments/wall-fights.md). Listed, on a step leaving the room through its own bomb wall the wall comes
  before the room's fight and its treasure: the objective is the spot the wall is bombed from until a bomb is laid
  there (on demand with an empty bag), then today's order while the fuse runs. With an empty bag a step that takes
  the room's own bombs keeps today's order (3:0x5b: nothing cheated). The rooms it is for are the four steps that
  open a bomb wall and fight on the same visit (`python -m triforce.wall_fights rooms`): 3:0x5b W→E, 1:0x53 S→N,
  9:0x56 S→W and 9:0x20 out of the stairs N on the plain way.
- `bomb_budgets: [{level, room, cap, floor}]` (2.0.2.0; the owner, Nov 28: "We have a bomb minimum, which is fine,
  but I also want to add a 'use at most x bombs'"). The owner's own bomb budget for a room: BOMB is a weapon there
  (the family's `tenth`/`required` mode, or the step's, is `free` in the room) for at most `cap` bombs a visit,
  never with `floor` or fewer of Link's own (the floor replaces the route's `bomb_reserve` in the room); `wall_only`
  and `treasure_wall_only` give way to it, `fights_only` does not. The wall's bomb and the 10th kill's are neither
  counted nor held back by the cap (the wall's is progress, the 10th kill's pays itself back); once the cap is spent
  BOMB is kept to those (`bomb-cap` in a replay's mask). Second Factor 3:0x59 cap 2, floor 2 (the owner, Nov 29,
  correcting Nov 28's First Factor: "This was supposed to be SECOND Factor. Not first. That 5 darknut fight was where
  we can spend 0, 1, or 2 bombs (as long as over the minimum). It's a hard fight and we have the chance of bomb drops
  anyway"; its floor replaces the step's `bomb_reserve: 5` in the room; First Factor 3:0x5b is back under
  `treasure_wall_only`: the wall's bomb and the 10th kill's only); the Breakfast Room 4:0x32 cap 2, floor 3 ("allow up
  to 2 bombs to be used in the breakfast room, not dropping below 5 bombs"; the owner lowered the floor to 3, Dec 2);
  Aquamentus 1:0x35 cap 1, floor 3 ("only use a bomb if we are at...4 or more"), 7:0x2a cap 1, floor 3; both Blue
  Lagoons, 8:0x5e and 8:0x3e, cap 0, floor 2: no weapon bomb, the 10th kill's only (2.0.6.1, the owner, Dec 26: "Yes
  turn it on"; cap 2 from 2.0.3.0; the floor stays because the network reads it as its reserve). Played with 2.0.6.0's
  network from its own arrivals at 8:0x5e to the end, 1,600 games a way, paired by seed, against cap 2: wins 2.0 ± 0.5 s
  faster, +1.3 ± 0.6 games won in 100 (the wrong exits of 8:0x3e, which need the hole of a weapon bomb), bombs cheated
  +0.02 ± 0.02 a game (decisions 2026-12-26 "No weapon bombs in the Blue Lagoons"). A list under the route's name, not a
  step field: the steps are in blocks `d2first` shares.
- 2.0.2.0, no priming (the owner, Nov 28: "I want to stop editing memory to 'prime' bombs"): a wall's bomb is never
  written into the bag up front; with an empty bag BOMB is offered on demand while the wall the step leaves through
  is the objective, and the one bomb is written in when it is chosen (`zelda::cheats`, docs/architecture.md "Cheated
  items"). Round 40's `wall_grant: objective` went with it.
- The 10th kill: every mode but `never` offers BOMB when the next kill is the 10th damage-free one (`$50` = 9; its
  bomb kill arms a forced drop of four), in a crossing, in 3:0x5b and on the overworld, below any reserve, as before
  (`never` is boss-gleeok's: only the sword hurts Gleeok; the `never` steps 0:0x07 and the state builders'). A
  cheated bomb still opens only its wall, the 10th kill too (round 26). The bomb kill is paid
  `reward-armed-bomb-drop` (0.75) and the drop's pickup `reward-gained-bombs` (0.5), in every family; not using
  the bomb costs nothing.
- `tenth_off: [9:0x62, 6:0x58, 6:0x38]` (the owner, Nov 28; 6:0x58, Belphry, Nov 29: "Disable bombs in the Belfry
  too"; 6:0x38, 2.0.4.0):
  the 10th kill's one exception. In these rooms a streak of 9 offers no
  BOMB (`zelda::objectives::GameCompletion::tenth_bomb`, `env::config::ItemsConfig::tenth`; a replay's mask names
  it `tenth-off`, which the bomb metrics read as `never`'s: no 10th-kill window); the room's other rules stand (a
  wall the step leaves through, a `free` family above the reserve). 9:0x62 is the Keese room on the way to Patra 2
  (one visit, E → W, stalfos-keese-gel: `required`, no wall, so no BOMB there at all): its Keese make the 10th kill
  cheap, but the drop it arms is kept only by perfect play to a Wizzrobe rooms later; seed 817 spent 2 bombs there
  and lost the drop at the next room's first hit. 6:0x58 (Keese and statues, stalfos-keese-gel: `required`, no wall,
  no budget) likewise offers no BOMB at all now. 6:0x38 (2.0.4.0; wizzrobe: `required`, no wall, no budget) too: the
  2.0.4.0 candidate's 51 bombs there in 1000 games were all 10th-kill tries, 9 visits left with an empty bag, and 8 of
  those cheated 6:0x28's wall bomb. A room list under the route's name, not a step field: the steps are in blocks
  `d2first` shares.
- 8:0x3f stays fought at 7 bombs or fewer (the owner, Dec 26: "Leave it."). Measured beside the Blue Lagoons' rule, in the same games:
  fought at 6 or fewer a win is 1.05 ± 0.22 s faster, wins −0.4 ± 0.3 in 100, bombs cheated +0.02 ± 0.01 a game.

The dungeon steps of `d3first` by what the rules make of them (step numbers of 2.0.0.7; the engine's objective as
the scout read it every 30 frames of the golden replay, round37.md; cellars left out). **Clear**: BOMB by the
family's mode above the reserve while the fight lasts. **Clear < 8**: a fight only when Link comes in with 7 or
fewer; since round 40's `treasure_wall_only` with no weapon bomb, as **Owner's**. **Wall**: a crossing whose exit is a
bomb wall (one bomb). **Owner's**: no weapon bomb, the wall's and the 10th kill's only. **Cross**: no bomb but the
10th kill's.

| Level | Clear | Clear < 8 | Clear + wall | Wall | Owner's | Cross |
|---|---|---|---|---|---|---|
| 3 | 0x6b S→N (8); 0x4b S→W (10); 0x59 N→S (13); 0x4d W→N (22) | 0x4a E→W (11) | — | 0x4c S→E (21) | 0x5b S→N (9); 0x5b W→E (19, < 8, wall; round 40: the wall first at 5 or more, `wall_first_rooms`) | 0x7c S→W (6); 0x7b E→N (7); 0x49 E→S (12); 0x69 N→cave (14); 0x69 cave→N (16); 0x59 S→E (17); 0x5a W→E (18); 0x5c W→N (20); 0x3d S→triforce (23) |
| 4 | 0x31 W→E (37); 0x32 W→cave (38); 0x12 N→E (50); 0x13 W→N (51) | — | — | 0x21 S→N (42); 0x21 W→N (46); 0x11 S→N (47) | — | 0x71 S→N (31); 0x61 S→N (32); 0x51 S→W (33); 0x50 E→N (34); 0x40 S→N (35); 0x30 S→E (36); 0x32 cave→W (40); 0x31 E→N (41); 0x31 E→W (43); 0x30 E→N (44); 0x20 S→E (45); 0x01 S→E (48); 0x02 W→S (49); 0x03 S→triforce (52) |
| 1 | 0x23 S→W (68); 0x35 S→E (77) | — | 0x53 S→N (65) | — | — | 0x73 S→S (61); 0x73 S→N (63); 0x63 S→N (64); 0x43 S→N (66); 0x33 S→N (67); 0x22 E→cave (69); 0x22 cave→E (71); 0x23 W→S (72); 0x33 N→S (73); 0x43 N→E (74); 0x44 W→E (75: crossed since Dec 13, the owner: the boomerang never taken); 0x45 W→N (76); 0x36 W→triforce (78) |
| 2 | 0x7e W→N (96); 0x4e S→N (99); 0x2e S→N (101); 0x0e S→W (103) | 0x1e S→N (102) | — | — | — | 0x7d S→E (95); 0x6e S→N (97); 0x5e S→N (98: crossed since round 37, the owner); 0x3e S→N (100: crossed since round 39, the owner); 0x0d E→triforce (104) |
| 5 | 0x05 E→cave (128); 0x66 W→N (135); 0x24 E→N (143) | — | — | 0x66 S→W (123); 0x65 E→W (124) | — | 0x76 S→N (122); 0x64 E→cave (125); 0x06 cave→W (127); 0x05 cave→E (130); 0x06 W→cave (131); 0x64 cave→E (133); 0x65 W→E (134, its bombs a pickup < 8); 0x56 S→E (136); 0x57 W→N (137); 0x47 S→N (138); 0x37 S→N (139); 0x27 S→W (140); 0x26 E→W (141); 0x25 E→W (142); 0x14 S→triforce (144) |
| 7 | 0x49 S→N (161); 0x1c W→N (171); 0x0d W→cave (173); 0x2a W→E (176) | 0x1b W→E (170) | — | 0x69 S→N (159); 0x19 W→E (166); 0x1a cave→E (169); 0x0c S→E (172); 0x29 cave→E (175) | — | 0x79 S→N (158); 0x59 S→N (160); 0x39 S→W (162); 0x38 E→N (163); 0x28 S→N (164); 0x18 S→E (165); 0x1a W→cave (167); 0x2b W→triforce (177) |
| 6 | 0x58 S→N (200); 0x38 S→N (202); 0x39 N→E (205); 0x3a W→cave (206); 0x2d N→W (209); 0x1c S→N (211) | — | — | 0x28 S→E (203) | — | 0x79 S→W (197); 0x78 E→N (198); 0x68 S→N (199); 0x48 S→N (201); 0x29 W→S (204); 0x1d cave→S (208); 0x2c E→N (210); 0x0c S→triforce (212) |
| 8 | 0x3c S→N (227) | 0x3f W→cave (224) | — | 0x6e S→N (220); 0x4c cave→N (226) | 0x5e S→N (221), 0x3e S→E (223): fights without a weapon bomb since 2.0.6.1 (the owner, Dec 26) | 0x7e S→N (219); 0x4e S→N (222); 0x2c S→triforce (228) |
| 9 | 0x14 cave→E (249); 0x05 E→cave (264); 0x61 E→cave (269, plain way; round 44: the clip way, 268, clips past its Patra); 0x10 S→cave (273); 0x30 E→cave (284); 0x52 cave→N (289); 0x42 S→N (290) | 0x16 S→N (262) | 0x56 S→W (246: its key, round 39); 0x20 cave→N (272, plain way) | 0x26 N→E (252); 0x27 W→N (253); 0x17 S→N (254); 0x06 S→W (263); 0x20 cave→N (271); 0x31 S→W (283); 0x04 cave→W (286) | — | 0x76 S→N (244); 0x66 S→N (245); 0x55 E→cave (247); 0x15 W→E (250); 0x16 W→S (251); 0x07 S→cave (255); 0x07 cave→S (257, 258); 0x17 N→S (259); 0x27 N→W (260); 0x26 E→N (261); 0x63 cave→W (266); 0x62 E→W (267); 0x61 E→cave (268, clip way); 0x10 cave→S (275); 0x20 N→cave (276, 277); 0x61 cave→N (279, 280); 0x51 S→N (281); 0x41 S→N (282); 0x03 E→cave (287); 0x32 S→end (291) |

A clear room becomes a crossing once its fight is over (3:0x59's Darknuts dead, a treasure taken, a shutter open):
the mask follows the objective every step. 8:0x6e's step `bombs: required` (the shared block's, for `d2first`) is
what `fights_only` gives it on `d3first` anyway; 9:0x56's `required` is like-like's only way to bomb its wall (a
fight for its key since round 39: like-like's `tenth` mode places no weapon bomb, the wall's and the 10th kill's only).

## Reserves

- **Bombs** (routes.yaml; a step's `bomb_reserve` holds until the next one names another). 6 from Dungeon 3's
  entrance to 0x49 as d2first's; **0 from 0x59's fight (step 13, d3first's own; the lead, Nov 20) through 0x5b's
  last pass**: 0x4a's four bombs are 0x59's (five Red Darknuts, all to die: the BombFighter rule wins 60 of 60 with
  them, the sword alone 11 of 20), and 0x5b's four, taken on its last pass, pay for the two walls and Manhandla; 6 at
  0x5c and 0x4c, 0 at Manhandla, 6 after him (the block's). 2 from Dungeon 4's entrance (the block's). **8 from Level
  4's exit (step 53) and again from Level 1's (79) through Dungeon 2 to Dungeon 5** (round 36: the first order's 1
  through Dungeon 2 is gone): every bomb Link has is kept for Dungeon 5's walls and the Olive Garden; the walls on
  the way (1:0x53, 0x2c; 0x2d's until round 38) are bombed as any wall, cheated where Link has none, and Dodongo's room offers BOMB
  whatever the reserve. **Dungeon 5's entrance grants nothing** (2.0.0.3; the owner, Nov 21: "don't blindly add 8
  bombs: the goal is a win without a cheated bomb"): Link opens 5:0x66's and 5:0x65's walls with the bombs he brings
  and fights the Garden with what is left (0 in 0x05: thrown freely, 8 after it, 0 at Digdogger). In the corrected
  order Dungeon 2 comes first and fills the bag: runs from Dungeon 2's entrance with 2 bombs reach Level 5 with 8 in
  231 of 296 arrivals (round 36's harvest of the `5_76s` states, round36.md "States"). **8 from Level 7's entrance to 0x1b**
  (step 158, round 34, the lead): the reserve keeps the bag for the walls (0x69, 0x19, 0x1a); **0x1b wants its bombs
  below 8** (round 37, the owner's floor; round 34's `{if_bombs_below: 2}` is gone, step 170); 2 from 0x1b as d2first's, 0 at Aquamentus. **8 from
  Level 7's exit (0x42, step 178) to Dungeon 6** (round 36): every bomb for 6:0x28's wall; then the blocks' (1 from
  6:0x29, 1 out of Level 6, 2 into Dungeon 8). **From Level 8's exit every wall still ahead** (2.0.3.0; the owner,
  Dec 3: "We don't have forced drops other than Patra 1, we can count on Patra 1 to drop bombs, otherwise has to
  reserve"): 6 leaving 0x6d (0x05's rock wall, 9:0x56 W, 0x06 W, 0x20 N, 0x31 W, 0x04 W), 5 in 9:0x56, 4 from 0x55
  through Patra 1's room, then the blocks' 4 at 0x06, 3 at 0x05, 2 at 0x10, 1 at 0x30, 0 at 0x03.
- **Rupees.** The route's own: 0x3d's 30, 0x0f's 100 (Dungeon 2 and its drops between; 0x2d's 30 dropped in round
  38, the owner: 10 + 30 + 100 against 140, the shortfall cheated and counted) against the meat (60, 0x34's cave)
  and the arrows (80, 0x44's cave, `rupee_reserve: 2` from there); 4:0x11's 10. The blocks'
  reserves after: 1 in Gohma's room, 8 from 8:0x4c, 1 through Level 9, 0 at Ganon. A reserve keeps rupees from
  ARROW; it cannot keep what was never there, so the arrow rooms' needs top the purse up (cheated, counted): Gohma's
  (round 27), Ganon's (round 29), 8:0x4c's while a Pols Voice lives (round 32).

## Ledgers (round 36: today's networks from the game start, `r36base-1k-full`, 1000 runs)

What the runs that get there hold on entering (means over the runs; the walks' staged ledgers of the first order are
in `d3first-walks-a.md` §7 and `-b.md`):

| Entering | Runs | Containers | Hearts | Bombs (none) | Keys |
|---|---:|---:|---:|---|---:|
| Level 3 | 1000 | 3 | 2.94 | 0.00 (1000) | 0 |
| Level 4 | 235 | 4 | 3.77 | 4.28 (22) | 2 |
| Level 1 | 45 | 5 | 4.58 | 0.56 (34) | 3 |
| Level 2 | 36 | 7 | 3.49 | 2.11 (14) | 3 |
| Level 5 | 30 | 8 | 6.97 | 7.07 (0) | 6 |
| Level 7 | 5 | 9 | 7.30 | 0.80 (3) | 5 |
| Level 6 | 1 | 12 | 11.50 | 0 | 2 |

Rupees in all (2.0.0.7): 30 (0x3d) + 100 (0x0f) + 10 (4:0x11) and the dungeons' drops, against 60 + 80 for the
wares and 3-5 for arrows: the corrected order buys both wares with the 100 already in hand (Dungeon 2 before them);
round 38 dropped 0x2d's 30, the purse's cushion (round38.md "0x2d dropped" for the rupees cheated at the shops).

## For the owner

From the corrected order (round 36, `d3first-walks-c.md`, round36.md "The corrected route"):

1. **The counts of the wrong warps.** "Twice north" at 0x55 and "once" at 0x3f land where the route needs only
   from indices this order never gives (above, "The recorder chain"): the route plays N, a one-frame turn W, and N
   again at 0x55, and N twice at 0x3f, both found by search in the emulator.
2. **The warps are an engine macro** after the block clip, as the recorder warps are: on the dock the mask leaves
   MOVE S, then CLIP N on the column, then RECORDER, which plays every play. Today's ow-zora crosses both from the
   route's states; with the monsters live the scripted rule lands 6 of 20 at 0x55 and 13 of 20 at 0x3f, every miss
   a Zora's hit (walks-c §2).
3. **Bombs.** Dungeon 2 before Dungeon 5 fills the bag: runs reach Level 5 with 8 bombs in most runs (7.07 on
   average from the game start), where the first order brought 2.03.
4. **0x3d's 30 rupees are taken** (the lead's choice: the route crosses the screen anyway), and 0x2d to Level 2 goes
   by 0x3d, 0x4d and 0x4c (0x3d has no W edge). Round 38 (the owner): 0x2d's bomb-wall cave is dropped.

From the first walks (`d3first-walks-a.md`, `-b.md`), still standing:

5. **Level 4 → Level 1.** 0x57 has no N edge and 0x47 none to 0x37; built as walked: 0x55 E, 0x56 N, 0x46 E, 0x47 E,
   0x48 N, 0x38 W, 0x37 (0x46 new; about 0.8 hearts by the rule).
6. **Dungeon 3 at 3 hearts with the wood sword** is the hardest stretch of the first half for a scripted rule (0x59's
   five Darknuts, Manhandla by bombs only); nothing was changed in the route for it.
7. **Dungeon 1's key rooms.** With phase IX's door trick 0x23's Goriya key and 0x53's key are not needed on this
   route (one key left at Level 1's exit). Built as the shared block.
8. **0x76**: both walked; the scroll costs nothing and saves 246 frames (a CLIP the family may choose).
9. **The warps out of Levels 5, 6 and 8** need the facings of the recorder chain; the engine computes them and masks
   RECORDER until Link faces a way that works; out of Level 6 Link turns up first.
10. **The wood sword in the Olive Garden** (9-10 of 20 by the scripted fighter without bombs, 17-18 with eight) and
    **in Dungeon 7** (0x1c's small Digdoggers kill the fighter 7 of 20 from full hearts).
11. **Rupees**: Gohma's and Ganon's arrows come on demand at 0 rupees (2.0.2.0: the rupee written in when ARROW is
    chosen, cheated and counted); 8:0x4c gets no arrow (`arrows: false`); the shops top up their price.
12. **0x3d's secret lives in a room d2first crosses**; an engine rule keeps d2first's crossing what it was (no MOVE
    into the Armos in 0x3d). 0x2d's wall (round 38) is in neither route.
13. **Clips only** at 0x75, 0x0c, 0x51, 0x60, 0x3e and both docks: `CLIPS=off` chains cannot pass them.

## For the agents that build its states

**Round 44 (the owner, Nov 25): one state per door, from one real walk.** Every `d3first` state is now chain 0 and
comes from `python -m triforce.entry_states walk --route d3first` (power on, the machine carried door to door, no
redraw, no fresh room, no refill; each room's kills by the step's routes.yaml `clear:`; `docs/architecture.md`
"Entry states", "The real walk"), recorded in `triforce/states/d3first_walk.json`. Everything below this paragraph
describes the three-chain states it replaced (chains 1 and 2 are gone; `build` and `path` refuse the route), kept
for the history of the fights the explorer could not end.

Numbers of 2.0.0.7 (round 38: 290 steps). Steps 0-88 and 215-289 are the first order's states (round 32, below; the
to-level-8 visits of 0x4c from N and 0x4d from W renamed `_v2`, the corrected order visiting both first on the way to
Level 2; 0x2d's step 88 now leaves S). Steps 89-153 were rebuilt in round 38 by the explorer from
`d3first_0_2dw_<chain>`, steps 154-214 are round 36's (rebuilt then from `d3first_0_2dc_<chain>`), both with the
fights the explorer cannot clear skipped (`entry_states build --skip-fights`; their states are marked
`fight_skipped`), and Dungeon 5's entrance, Dungeon 5's exit and Dungeon 7's entrance (`5_76s`, `0_0bc`, `7_79s`)
were then cut from the promoted models' chain arrivals by their bombs (`scripts/experiments/r32c_models.py
--bombs-quantiles 0.5,0.1,0.9`: chain 0 the median, 1 the low tenth, 2 the high tenth), so the segments start with
what runs bring. The states after 0x44's cave not rebuilt in round 38 (steps 154-157 and 159-289) hold about 30
rupees more than runs bring there (0x2d's 30: 33 against the 7 of `7_79s_0`); rupees matter there only in the arrow
rooms, which top the purse up anyway. The fights the walks crossed only by a rule (a fight to the end with the wood
sword, a bomb fight; the first order's and round 36's step numbers):

| Stretch | Room (step) | The rule that crossed it | Its state after |
|---|---|---|---|
| Dungeon 3 | 3:0x6b (8): 5 Zols → 10 Gels for the key | the rule, 19/20 | `3_5bs` |
| Dungeon 3 | 3:0x4b (10): 3 Zols for the key, the W key door | 19/20 | `3_4ae` |
| Dungeon 3 | 3:0x4a (11): 5 Keese for the bombs | 19/20 | `3_49e` |
| Dungeon 3 | 3:0x59 (13): 5 Red Darknuts for the S shutter | `BombFighter` with 0x4a's bombs, 17/20 (sword 11/20) | `3_69n` |
| Dungeon 3 | 3:0x5b (19): 3 Red Darknuts for the bombs, the E wall | the sword, 20/20 | `3_5cw` |
| Dungeon 3 | 3:0x4d (22): Manhandla | `ManhandlaFighter` (bombs), 11/20; the sword 0/20 | `3_3ds` |
| Dungeon 4 | 4:0x13 (51): Gleeok, 16 wood hits | `r28_gleeok.GleeokFighter`, 6/20 at 4 containers | `4_03s` |
| Dungeon 4 | 4:0x32 (38): 2 Like-Likes (9 wood hits each), 2 Zols, the push | 20/20 | `4_60cave` |
| Dungeon 1 | 1:0x35 (77): Aquamentus, 6 wood hits | 19/20 | `1_36w` |
| Dungeon 5 | 5:0x05 (130): the Olive Garden, six Blue Darknuts | skipped (round 36) | `5_04cave` |
| Dungeon 5 | 5:0x24 (145): Digdogger, the small one 8 wood hits | skipped (round 36) | `5_14s` |
| Dungeon 7 | 7:0x49 (163): 3 Blue Goriyas for the N shutter | skipped (round 36) | `7_39s` |
| Dungeon 7 | 7:0x1b (172): 6 Blue Goriyas | skipped (round 36) | `7_1cw` |
| Dungeon 7 | 7:0x1c (173): the small Digdogger by the recorder | skipped (round 36) | `7_0cs` |
| Dungeon 7 | 7:0x2a (178): Aquamentus | skipped (round 36) | `7_2bw` |

Also skipped in round 36: 2:0x1e (104), Dodongo 2:0x0e (105), 5:0x66 from W (137), 6:0x38 (204), 6:0x3a (208) and
Gohma 6:0x1c (213). The explorer needed 8 attempts at 5:0x65 from E (chains 0, 2) and 2:0x3e (chain 1).

## The states as built

**2.1.0.0, Dec 26 (SecondTiming): the whole route in one walk from power on, on the console's second timing.** 269 doors
(275 steps, both ways of every stretch) from commit `6393290a`, `LINK` with 16610 idle frames, with no segment
start, no state set up and no network's game in it: the first walk that is one game from power on to Zelda's room.
Installed whole; both audits clean (`entry_states audit`, `start_audit`: 270 seed states, 0 fail). What the explorer
did not play by itself:

| Where (step) | How |
|---|---|
| 4:0x32 (38), 5:0x05 (128), 5:0x66 (135), 7:0x49 (161), 7:0x1b (170), 7:0x1c (171) | the fight ended by the game's own deaths (the sparkle), then crossed by the explorer. The old walk had 3:0x59 and not 4:0x32 |
| 9:0x61 from the cave (262) | the explorer with Link's hearts filled |
| 0x21 out of the cave (193) | a script: he leaves S at X 32 to 48, where real games do (all of 120 arrivals of 2.0.6.1 enter 0x31 at X 40). The explorer had left at X 144, from where the wrap is no shortcut |
| 0x31 N to E (194) | a script: down the W side, CLIP W, E: the wrap the owner said yes to on Dec 26. Left to itself the explorer walks across |
| 9:0x61's block clip (251) | `r44_clip61.py`'s way, made from this walk's machine, unhurt |
| Ganon (273) | a scripted fighter with the sword and the silver arrow, unhurt from the one heart the walk had left |

0x1e (111) the explorer crossed by the wrap of itself. Link carries fewer bombs than in the walk before from Dodongo
(2:0x0e) on, 3 instead of 7, and none into Dungeon 9's last part; keys as before. A reset draws hearts and bombs from the
arrivals anyway. The tools: `~/zelda/research/second-timing/` (`window.sh`, one resumable window of a walk; the scripts'
makers; the walk itself with its carried machines, `walk-d3first/`).

**2.0.5.0, Dec 13-14 (NoPickup; the owner: 1:0x44 crossed, the boomerang never taken, "restart everything that
from 1x45 and beyond")**: every door from 1:0x45 (step 76) to Zelda's room 9_32s (274), 195 doors, walked again in
one walk from the frozen `../triforce-gen55` (no-pickup `60357934`): Walk58's walk resumed at 1x44 from its carried
`1_44w` (`--start-step 75`; the carried machine is the installed file with the hearts the record names, `[64, 249]`:
one heart), every leg and dungeon carried on with no segment start (the old walk's seven segments, each from a door
state set to the route, are gone); 9x61's block clip by a script made again from the new `9_61e` (`r44_clip61.py`,
take 3, unhit); Ganon (273 -> 274) not ended by the explorer at 6000 or 20000 iterations and refused to round 29's
rule by the opening mask, so 9_32s is the first won game of 2.0.4.0's team (split off) from the walk's own `9_42s`
(20 of 20 won, seed 0), written as the walk writes a door, its own segment in the record (`ganon-nopickup-s273`, the
lead, Dec 14). 1x44 crossed with no kill and no heart lost. Installed `--partial`; `entry_states audit` clean (269
states, 0 problems); `pending_walk` empty.

**2.0.3.0, Dec 5** (1x53's wall before its fight, `wall_fight_rooms`): the 14 doors after 1x53, `1_43s` (step 66)
to Dungeon 1's exit `0_37c_v2` (79), walked again with 1x53 listed, resuming Walk58's walk from its carried
`1_53s` (`entry_states walk --start-step 65 --last-step 79`), installed `--partial`. Link leaves 1x53 with the same
bombs, keys, kills and drop counters, one heart more and four rupees fewer; Dungeon 1's exit differs from the old
one in rupees and timers alone, so the segments after it stand. docs/experiments/wall-fights.md §9, 3.

**Round 44** (the real walk): `walk --route d3first` from commit `d1cdfdd8` (the record names it, the power-on `LINK`
with 16610 idle frames, the corpus golden's), one state per door of both ways (the d4-island plain way walked as a
branch from 4x31's E door); `install` replaced the 855 three-chain states. Each door's bytes against real power-on
runs: `scripts/experiments/r44_states_proof.py table`; the placement check: `... placement` (round40.md, "The real
walk").

**Round 38** (2.0.0.7, 0x2d's cave dropped): steps 89-153 (`0_3dn` to `0_44c`) rebuilt by `python -m
triforce.entry_states build --route d3first --start-step 88 --source 'd3first_0_2dw_{chain}' --last-step 153
--chains 0,1,2 --skip-fights 2:0x1e:S,2:0x0e:S,5:0x05:E,5:0x66:W,5:0x24:E` (chain 1 resumed at 5:0x66 S→W with
`--attempts 8`); then `r32c_models.py 2_7ds --goal-step 122` (`5_76s`: 295 of 300 arrived, 225 with 8 bombs),
`5_76s --goal-step 145` (`0_0bc`: 83 arrived) and `5_76s --goal-step 158` (`7_79s`: 65 arrived), each `--bombs-quantiles
0.5,0.1,0.9 --chains 0 --runs 300 --seed0 10000 --parallel 10`; `0_2dcave` and `0_2dc` removed; 855 states, the
audit clean.

**Round 36** (the corrected order): steps 90-216 (`0_3dn` to `0_3cr`, 126 a chain) rebuilt by `python -m
triforce.entry_states build --route d3first --start-step 90 --source 'd3first_0_2dc_{chain}' --last-step 216
--skip-fights 2:0x1e:S,2:0x0e:S,5:0x05:E,5:0x66:W,5:0x24:E,7:0x49:S,7:0x1b:W,7:0x1c:W,7:0x2a:W,6:0x38:S,6:0x3a:W,6:0x1c:S`
(resumed with `--attempts 8` at 5:0x65 for chains 0 and 2 and at 2:0x3e for chain 1); `5_76s` and `7_79s` cut from
chain arrivals by `r32c_models.py` (above); the first order's 84 states off the corrected route removed (0x0c's
shop and wrap, 0x62's tree, 0x1c, 0x2c E, 0x74's warp landing, the leg to Level 7 by 0x73, 0x63, 0x52, 0x51, 0x50,
0x40, 0x41, 0x31 from S, 0x34 and 0x44 from S, 0x54, 0x64, 0x65, 0x3d and 0x3e from E). What follows is round 32's
build of the first order, whose states 0-89 and 217-291 are kept.

`d3first_*` (`triforce/states/`, chains 0-2, steps 0-303 of the first order, the game start to Ganon's room) were
built stretch by stretch by `scripts/experiments/r32c_states.py --first N --last M --rules ... --tag T` (one job a
stretch): each step of the clip way crossed per chain by the explorer (`entry_states build`, one step), a step named
in `--rules` by the walks' rule (`r32c_harvest.py`: the first won seed of a chain gives the next state, every seed
played for the rate) or by round 28's/29's rule (`STEM=ROOM`, `r28_demos.py`/`r29_demos.py ROOM --route d3first
--harvest`); where the explorer fails, the walks' actions or fight for the step (`r32_d3first.LEGS`,
`r32c_harvest.FIGHTS`/`tallies()`), round 28's/29's rule of the room, and with `--models` the promoted models
(`r32c_models.py`: `eval-chain --route d3first --from STEM_<chain> --stop-at step:<next> --replays`, the won replays'
pre-entry frame of the next room cut out). Every harvested state is written by `write_entry_state` (hearts
refilled, the room fresh); its manifest entry's `played_by` names the rule. No fight is skipped. Wins over runs,
per chain (0, 1, 2; the first order's step numbers):

| Stretch (steps) | Room (step) | How | Won |
|---|---|---|---|
| 1 (0-31) | 3:0x6b (8) -> `3_5bs` | the walks' rule | 56/60 |
| | 3:0x4b (10) -> `3_4ae` | the walks' rule | 60/60 |
| | 3:0x4a (11) -> `3_49e` | the walks' rule | 60/60 |
| | 3:0x59 (13) -> `3_69n` | `BombFighter` (BEST 'bombs') | 60/60 |
| | 3:0x5b (19) -> `3_5cw` | the sword | 56/60 |
| | 3:0x4d Manhandla (22) -> `3_3ds` | `ManhandlaFighter` by bombs | 37/60 |
| 2 (31-97) | 4:0x32 (38) -> `4_60cave` | the walks' rule | 59/60 |
| | 4:0x13 Gleeok (51) -> `4_03s` | `GleeokFighter` at 4 hearts, the heart and N door by `straight` moves | 10/90 (4, 3, 3) |
| | 1:0x35 Aquamentus (81) -> `1_36w` | the walks' rule | 90/90 |
| | 4:0x31 W->E (chains 0, 2), 4:0x12 N->E | the walks' actions (explorer failed) | 10/10 each |
| 3 (97-155) | 5:0x05 Olive Garden (107) -> `5_04cave` | `r32b_d5` BombFighter, then the explorer out | 9, 10, 12 /20 |
| | 5:0x66 W->N (110) -> `5_56s` | `r32b_d7.Fight` on the Gibdos, then the explorer | 17, 18, 17 /20 |
| | 5:0x24 Digdogger (122) -> `5_14s` | the recorder + `DigFighter` | 19, 20, 19 /20 |
| 4 (152-211) | 7:0x49 (181) -> `7_39s` | `r32b_d7` fight + explorer | 9, 12, 10 /20 |
| | 7:0x1b (190) -> `7_1cw` | `r32b_d7` fight + explorer | 20, 20, 20 /20 |
| | 7:0x1c (191) -> `7_0cs` | `r32b_d7` fight (the small Digdogger) | 15, 15, 12 /20 |
| | 7:0x2a Aquamentus (196) -> `7_2bw` | `r32b_d7` fight | 20, 19, 20 /20 |
| 5-7 (211-303) | 8:0x3c Gleeok (241) -> `8_2cs` | `r28_demos.py gleeok --route d3first` | 20, 19, 20 /20 |
| | 9:0x14 (263) -> `9_15w` | `r29_demos.py like-like-14` | 20, 20, 20 /20 |
| | 9:0x16 (276) -> `9_06s` | `r29_demos.py patra-16` | 20, 20, 20 /20 |
| | 9:0x05 (278) -> `9_70cave` | `r29_demos.py wizzrobe-05` (losses: exit-wrong) | 10, 9, 10 /20 |
| | 9:0x61 (282) -> `9_75cave` | `r29_demos.py patra-61` | 20, 20, 20 /20 |
| | 9:0x10 (286) -> `9_4fcave` | `r29_demos.py wizzrobe-10` (losses: deaths; 6.4-7.6 hearts lost in wins) | 17, 14, 19 /20 |
| | 9:0x30 (296) -> `9_67cave` | `r29_demos.py wizzrobe-30` (losses: exit-wrong) | 13, 12, 13 /20 |
| | 9:0x52 (301) -> `9_42s` | `r29_demos.py patra-52` | 20, 20, 20 /20 |
| | 9:0x42 Ganon (302) -> `9_32s` | `r29_demos.py ganon` | 20, 20, 20 /20 |

Rooms the explorer did not solve at its default settings (3 attempts of 3000 iterations, patience 200): 5:0x65 E->W
chain 2 (passed with 8 attempts), 2:0x1e S->N chain 0, and Dungeon 6's two fights: 6:0x38 S->N chains 0 and 2 and
6:0x3a W->stairs chain 1 (chain 1 crossed 0x38 at the defaults, 151k env steps; chains 0 and 2 met 0x3a only at the
new settings). At 8000 iterations, patience 400, 6 attempts the explorer crossed all of them: 0x38 in 380k and 674k
env steps (1421 s, 2415 s), 0x3a in 552k, 546k and 229k (chains 0-2). Everything else, Gohma and the triforce of
Dungeon 6, the recorder warps, 0x6d's tree by the blue candle, Dungeon 8's Darknut rooms (8:0x3e 927 s), 0x47's
heart, the ladder at 0x17 and the rock wall at 0x05, Dungeon 9's crossings (0x66 N, 0x56, the bomb, 0x55 from E and
its clip, the ring), the explorer crossed. The promoted models (copied into the worktree, stamped 2.0.0.0; wizzrobe
`r30w-wj-s89`) won 6:0x38 28/30 and 27/30 (chains 0, 2) and 6:0x3a 27/30 (chain 1) with `r32c_models.py`, run beside
the explorer as a fallback; the explorer's states were kept, so no shipped state is model-won. The stretch forks'
plain ways (4:0x30-0x21, 0:0x65-0x54, 0:0x61-0x50) were walked by `entry_states path --route d3first`, as d2first's.

## 2.0.3.0: without the red ring

The owner, Nov 28: "I think we are covering up real problems getting the red ring. It's counter to our speedrun goals
(no speedrunner gets it), and it allows sloppy play from then on." Dec 3: "The red ring is a simple snip of the route,
as we hit Patra 1 both times"; "skip the walk south for the extra heart between d8 and d9, the route lines up". The
route was approved the same day (decisions 2026-12-03 "the route without the red ring is approved"). It is route data
and one engine change: the fight check of a room whose treasure lies untaken (9x61 on the plain way, below; it
applies on every route, decisions 2026-12-03 "A room's fight is considered when its lying treasure is not taken").

**The two snips** (275 steps; 292 before):

- **0x38 once, W → N** (step 231). Out of Level 8 the whirlwind sets Link down at 0x37 as before; d2first then leaves
  0x38 S for 0x48, 0x47's burned tree and its heart, and comes back; d3first crosses it as it did on the way out of
  Level 1 (step 80, the same crossing). Level 9 is entered with 14 containers, and without the heart 0x47's cave
  gave back.
- **9:0x16 once, W → N** (step 245). The stretch between d2first's two visits is gone: 0x26 (E wall), 0x27 (N wall,
  its Patra passed twice), 0x17 (N wall), 0x07 (emptied or clipped for its block), the ring cellar 0x00 and back.
  33 room visits in Level 9 on the clip way (43), five bomb walls (eight).

**Patra 1 by the bag** (the owner, Dec 3: "If less than the minimum number to complete the game, kill; if we have
them, skip"). The minimum is the walls left after his room, 4 (0x06 W, 0x20 N, 0x31 W, 0x04 W). It is the room's own
floor (`bomb_rules: treasure_below_rooms: {9:0x16, below: 4}`, the vocabulary 3:0x5b and 7:0x1b's crossing already
use): judged on Link's own bombs as he enters, held for the visit. With 3 or fewer the objective is the fight, then
the room's four bombs, then the N key door; with 4 or more it is the door, and his bombs are left ("as long as 4
bombs is enough to complete the run"). `tests/test_game_map.py::test_d3first_plays_dungeon_9_without_the_red_ring`
recounts the walls from the route (`scripts/experiments/r40_route.py` `walls_ahead`), so the number cannot go stale;
the step is `clear: false`, the plan of a run with no drop, which brings 5.

**The reserve** covers every wall still ahead and goes down by one as each is bombed (the owner, Dec 3: "We don't
have forced drops other than Patra 1, we can count on Patra 1 to drop bombs, otherwise has to reserve"): 6 from
0x6d, 5 in 9:0x56, 4 from 0x55 through 0x16, then the blocks' (4, 3, 2, 1, 0). The entrance block's 4 at 9:0x76 is
d2first's too and holds in two rooms where nothing is fought.

**The ledger** (`python scripts/experiments/r40_route.py ledger`; a run with no drop): 8 bombs out of 8:0x3f, 7
after 8:0x4c's wall, 6 after 0x05's rock wall, 5 after 9:0x56's; Patra 1 passed with 5; 4, 3, 2, 1 after 0x06, 0x20,
0x31 and 0x04. No wall cheated. Keys as before: 2 in, 0x56's key 3, 0x14 E 2, 0x16 N 1, 0x63 W 0.

**Walked in the real game** (`crates/zelda/tests/d9.rs`, round 29's walker on d3first's own map, tasks and bomb
rules, from `d3first_0_6dc_0`, the route's walked door out of Level 8, to the first frame of game mode `$13`; the
fights staged as that walker stages them): the clip way with the state's 7 bombs (Patra 1 passed with 5, 1 left at
the end), the plain way with 5 (Patra 1 fought with 3: the fight, the bombs, the door; 3 left), and the floor's edge
(in with exactly 4: passed). `crates/env/tests/specialist_env.rs`
`the_route_fights_for_a_rooms_bombs_below_its_floor` holds the env's objective at 0, 3, 4, 7 and 8 bombs.

**The walk without the red ring** (Stage78, Dec 4, from the frozen `triforce-gen34` at r42-int `a07fc69c`; its
driver `~/git/triforce-stage78/target/s78/walk/drive.py`, Walk58's last segment again):

- Every door through 0x37 from the recorder (steps 0-228) is the door Walk58 made: kept.
- **41 doors walked again** from `d3first_0_6dc_0` at step 229 (`r44_segments.py start 229`, then `entry_states walk
  --route d3first --start-step 229 --source ... --segment ...`, 49 minutes): `0_37r` (230, the same machine),
  `0_38w_v2` (231, now walked to N, its exit recorded), then 0x28 from S to Zelda's room: `0_28s_v2`, `0_27e`,
  `0_17s`, `0_07s`, `0_06e`, `0_05e`, `9_76s`, `9_66s`, `9_56s`, `9_55e`, `9_60cave`, `9_14c`, `9_15w`, `9_16w`,
  `9_06s`, `9_05e`, `9_70cave`, `9_63c`, `9_62e`, `9_61e`, `9_75cave`, `9_20c`, `9_10s`, `9_4fcave`, `9_10c`, `9_20n`,
  `9_75cave_v2`, `9_61c`, `9_51s`, `9_41s`, `9_31s`, `9_30e`, `9_67cave`, `9_04c`, `9_03e`, `9_77cave`, `9_52c`,
  `9_42s` by the explorer, 9x61's block clip by its script at step 251 (`r44_clip61.py` on the walked `9_61e`: the
  take with four waits reaches the stairs unhit, `target/s78/walk/clip61.json`), and `9_32s` (274) from the walk's own
  `9_42s` by `r29_demos.py ganon` (20 of 20 won from 14 hearts, 4.75 lost on average), staged with a walk record as
  Walk58's `stage_ganon.py` did. Link enters Level 9 with 14 containers and 6 bombs, passes Patra 1 at 9:0x16 with 5
  (`clear: false`, the plan), holds 8 from 9:0x70's cellar to 9:0x20 (four taken in 9:0x05), and reaches Ganon with
  5.
- **16 doors are no door of the route any more** and left with the install (`install --partial`: the states dir,
  the walk record, the manifest): `0_38s_v2`, `0_47e`, `0_47cave`, `0_47c`, `0_48n`, `0_48w_v2`, `9_26n`, `9_26e`,
  `9_27w`, `9_27n`, `9_17s`, `9_17n`, `9_07s`, `9_07c`, `9_00cave`, `9_16s`. Their rooms stay tagged for a Link who
  strays (routes.yaml `families:`). `entry_states.pending_walk('d3first')` is empty; `check_pending_walk` stays for
  the next route change.
- **Their curriculum tracks** are in no new snapshot: they stay in `261129-gen7`, which no task reads once it is not
  current (patra's `d3first_9_16s_0` and its three `~rule100x`, `9_27w`, `9_27n`; wizzrobe's `9_07s`, `9_07c`,
  `9_17s`, `9_17n`; equipment-room's `9_00cave`; ow-zora's `0_47e`, `0_47cave`, `0_47c`, `0_38s_v2`; ow-leever's
  `0_48n`, `0_48w_v2`). Every other `d3first` track was built again for 2.0.3.0 (state format 7, schema 12, this
  walk): docs/retrospectives/2.0.3.md "The data for stage 1".
- `tests/fixtures/ganon_schema11.json` re-recorded on schema 11 code from the walk's `9_42s` (tests/test_obs_schema12.py).
- **The hearts and bombs table** (`chain_hp.d3first.json`) refitted from 2.0.2.0's whole games on this walk; its
  doors from 0x28 on stay unfitted (2.0.2.0's chains part from the route at step 232) and draw the generation's
  fallback, Ganon's door its own (`specialists/d3first/ganon.yaml`, M23).
- **The reset rule's table** (`entry_rule.d3first.json`): rebuilt on this walk on Dec 5 (`r43_seeds.py reach` and
  `rule`; FableData82's P1, M25). Until then 13 re-walked doors (`0_27e`, `0_17s`, `0_07s`, `0_06e`, `0_05e`, `9_06s`,
  `9_05e`, `9_63c`, `9_62e`, `9_61e`, `9_20c`, `9_10s`, `9_10c`) planned the old walk's `$524`, and the tracks of
  `261204-gen8` there were explored in those layouts; their tracks were built again (`261205-gen9`). The five
  overworld doors keep the old walk's values among their others. `python -m triforce.start_audit` flags a walked door
  whose recorded `$524` is not its planned value (`PLANNED`).
- **The heart-value table** (`heart_value.d3first.json`): rows 0-228 as fitted; from 229 no curves at first
  (`--unfit-from 229`, its `unfitted`): no heart priced in Level 9 and on the leg to it. The realigned rows had been
  fitted from 2.0.0.0's chains with 15 containers and the ring's quarter damage from 9:0x06 on. **Refit Dec 7**
  (D9x86, `--from-step 229`, rows 0-228 untouched) from `gen3-teachers`' chains on this walk (the whole route, Dungeon
  9 from its entrance and from Dungeon 8's triforce, 300 runs each, seeds 1000-1299, clips on): V at 14 hearts 0.23
  out of Level 8 (the ring's rows: 0.35), 0.28 at 9:0x76 (0.47), 0.48 at 9:0x06 (0.99); Patra 3's 9:0x52 0.52 at 4
  hearts (0.98), Ganon's 9:0x42 0.80 (1.00). Each bin within noise of the chains' own win rate from it.
- **Chain segments**: the route's segments are cut at rooms (`eval_batch.D3FIRST_SEGMENTS`, `D3FIRST_TARGETS`), and
  no live script stops a `d3first` chain at a step after 228 (the old ones, `r28_d8_baseline.sh` and `r56_chains.sh`'s
  comment, are `d2first`'s or history).
- **Not yet: the lab's yardstick** (`triforce/lab/bench*.json`, `reference*.json`): 2.0.0.3's, its entries harvested
  on the route with the ring (40 and 84 of them at retired doors), its references played by networks no code since
  schema 11 loads. A rebuild needs a harvest by a network that plays today's code, so stage 2's student at the
  earliest; stage 1 is judged on whole routes and does not use it.

**How 2.0.3.0 is measured against 2.0.2.0** (the owner, Dec 3): "We are expecting a pretty big dropoff in d9
completions with dropping the heart and red ring, this is expected. You should compare the success rate up to the
entry of d9, and after entering d9 we will reset our criteria for good and bad play there." So the comparison with
2.0.2.0 is the whole game from power on (the landing's `route-po`) up to Dungeon 9's entrance, the yardstick's `d9`
milestone (9:0x76 after every earlier milestone, `eval_batch.D3FIRST_MILESTONES`); the leg from 0x6d is shorter by
0x48/0x47, nothing before it changed. Dungeon 9 itself (the `d9` segment, the whole game's wins, hearts in Level 9)
is not judged against 2.0.2.0: 2.0.3.0's own numbers there are the new baseline. The command, on each version's filed
chains (`~/triforce-shared/replays/<VERSION>/1000/chains/route-po.jsonl`):

    python scripts/yardstick.py report --run chains-only --output OUT.json \
      --chain "route-po→d9=PATH@3:0x7c,3:0x3d,0:0x74,4:0x71,4:0x03,0:0x45,1:0x73,1:0x36,0:0x37,2:0x7d,2:0x0d,0:0x3c,5:0x76,5:0x14,0:0x0b,7:0x79,7:0x2b,0:0x42,6:0x79,6:0x0c,0:0x22,8:0x7e,8:0x2c,0:0x6d,9:0x76"

(`--run` names no specialist run, so only the chain row is made) then `yardstick.py compare` (arrivals with Wilson
intervals, hearts at arrival, cheats up to it). 2.0.2.0's
baseline, read from its filed `route-po` (Dec 3, `yardstick.chain_row`): **480 of 1000 reach 9:0x76 (48.0%, 95%
44.9-51.1%)**, with 13.7 hearts; 317 of 1000 win (31.7%), 66% of those that entered Dungeon 9.

## Phase IX

`d3first`'s Dungeons 1, 6, 8 and 9 are d2first's after phase IX (round 31, branch `r31-steps`): the blocks
`dungeon-1`, `dungeon-6`, `dungeon-8` and `dungeon-9` take its changes when it is merged, for both routes at once.

# Round 41: the 2.0.2.0 generation

The fresh generation 2.0.2.0 trained on r41-int's code (d3a96425: cheated items on demand and the bomb budgets,
action schema 4 with WAIT D and the off-grid mask, observation schema 11, the teacher health check, the training
speed work, all 285 `d3first` states re-walked; decisions 2026-11-28 "What goes into 2.0.2.0").

## Summary

- **The result: `gen2-one/a4-dig-s2` is 2.0.2.0** (landed Dec 3; `docs/model-versions.md` "2.0.2.0"). The whole game
  from console power on: **315 of 1000 on fresh seeds 1000-1999** (c1-768, the generation's network before any PPO,
  236 there: +7.9 ± 2.0 paired) and **317 of 1000 on seeds 0-999 (2.0.1.2: 222, +9.5 ± 2.0 paired)**, the seeds its
  ancestors were chosen on. Faster too, the generation's yardstick: the median win 36:39.4 (2.0.1.2 37:32.4), 225
  wins inside 37:00 (41), the fastest win with nothing cheated 35:44.369 (36:47.348). One scope is behind 2.0.1.2:
  Dungeon 6 from its entrance, −5.8 ± 1.4 (the Wizzrobes). "The best network" (§8) has the tables. Golden race
  35:47.447 (2.0.1.2 34:39.093, slower); the best whole run seed 680, 35:44.202, nothing cheated; **250 test 71 of
  250 (49)**, stucks 17 (7). Replays in `~/triforce-shared/replays/2.0.2.0/` (`best/`, `1000/`, `250/`); the fresh
  seeds' in `~/git/triforce-ppo64/target/p64/a4-dig-s2-fresh/`.
- **Built before it trained (Nov 28-29):** action schema 4 (WAIT with a direction, the off-grid press), observation
  schema 11 (only what a player could learn), cheated items on demand, the bomb budgets, the teacher health check,
  the training speed work, all 285 `d3first` states re-walked; every curriculum track and the Darknut
  demonstrations made again ("The data the new code invalidated").
- **Stage 1 (Nov 29-Dec 2):** fourteen teachers by gen1's recipes, each shipped checkpoint judged healthy. The
  overworld was rerun after two dead cave tracks. The first fourteen were worse than gen1's in the whole route (10.0%
  of 300 against 14.0%), so five were trained again with the room's real conditions (Teach61: Gleeok, the walkers,
  Manhandla, the Goriyas, Digdogger); the team `gen2-teachers-b` ends 23.7% ("The teachers", "The fourteen ships").
- **Stage 2 (Dec 2-3):** everything recorded again; `gen2-one/im768` (18.7% of 300) and one correction round,
  `gen2-one/c1-768` (20.7%; within two standard errors of the teachers on every scope, a little under them nearly
  everywhere). Its official measurement: 224 of 1000 whole games from power on, level with 2.0.1.2's 222 before any
  PPO, and already faster (154 wins inside 37:00 against 41).
- **The PPO stage (Dec 3):** four arms, two seeds each. Arm 1 (Dungeon 9, Ganon free) cleared on its target and is
  worth about a point of whole games on fresh seeds; arm 2 (Dungeon 7, every key held) is out; arm 3 (Dungeon 3,
  Manhandla free) worked on one seed of two (+5 on Dungeon 3 on fresh seeds); arm 4 (Digdogger free, alone, on
  arrivals harvested from whole games) cleared on both seeds: 315 fresh whole games each. The line is c1-768 → a1-d9-s2
  → a3-d3-s2 → a4-dig-s2.
- **What it taught:** the saved states of Dungeons 7 and 6 carry bags the game never brings, so their scopes
  overstate and their harvests mislead (§5, training-mistakes M24): the whole game from power on is the judge. Free
  a key whose teacher is the loss at what runs bring, give it a third of the games, harvest its starts from whole
  games, rehearse the rest; holding a key on its teacher did nothing in two arms; a pick made on seeds 0-999 is
  confirmed on fresh seeds.
- **Next:** 2.0.2.1 candidates by arm 4's recipe (the Wizzrobes first, then Gleeok, the Goriyas' 7x1b, Patra;
  `backlog.md` "2.0.2.1 candidates"); 2.0.3.0's code on `r42-int`.

## Stage 1: the group teachers (Stage59)

### The data the new code invalidated

- **Clips.** Every stage-1 member trains with `clips: {enabled: true, off_share: 0}` (`_generation.yaml`) but
  equipment-room@d3first, `clips: false` (the owner, Nov 25: no clipping in the equipment rooms).
- **Curricula: trajectories `261129-gen7`.** Every `d3first` track of `261126-gen6` (389, all 33 families) began
  in a state of the old walk and played schema 3's actions (`WAIT 32`), so all were built again on d3a96425 from the
  re-walked states, as they were made: 250 by the explorer (`--iterations 20000 --patience 3000 --parallel 8`, the
  track's layout, variant seed or staged kills), 63 by the Darknut fighter (`r41_tracks.py fighter`, Tracks45's cases),
  76 by the rules (`r29_demos`, `r28_demos`, `r32p_rules`, `r33_d9_demos`, round 45's flags; 9x61's clip script by
  Tracks45's `track_61e.py`). None unsolved. Composed over gen6 by `r45_tracks.py compose` (389 dropped, 389 added;
  1,491 tracks, 144,633 files). Rule rates now: goriya-1b 77 of 80 (round 40: 120 of 120), gleeok-13 9 of 12 (73%),
  digdogger-1c 11 of 12, the 9x61 clip 3 of 12 (11 of 20 on the old walk), wizzrobe-10 19 of 24, the rest 11-12 of 12.
- **Demonstrations: demos `261129-gen5`.** Only darknut@d3first declares any: its eight files, recorded again on
  schema 4 and observation 11 with Tracks45's builders, cases, visits, seeds and groups as `r46-*`
  (`specialists/d3first/darknut.yaml`).

| file | kept / played | rows | r45's |
|---|---:|---:|---:|
| r46-darknut-5b-low | 149 / 150 | 15,684 | 150 / 150 |
| r46-darknut-5b-full | 150 / 150 | 14,071 | 150 / 150 |
| r46-darknut-59-b4 | 149 / 150 | 58,215 | 146 / 150 |
| r46-darknut-59-b8 | 145 / 150 | 48,517 | 146 / 150 |
| r46-darknut-garden-b0 | 149 / 150 | 127,751 | 148 / 150 |
| r46-darknut-garden-b8 | 146 / 150 | 83,927 | - |
| r46-d3-69-out | 480 / 480 | 9,824 | 480 / 480 |
| r46-d3-69-in | 318 / 320 | 13,108 | 319 / 320 |

- **Harvested states: none.** Every member has `harvested_fraction: 0` (`_generation.yaml`, round 43).
- **Script fixes** (branch `stage59`): `WAIT 32` played as two `WAIT 16` (1daf7243); `r28_demos`' mask check gives a
  plain WAIT Link's facing (50b5fe60).

### The teachers

Each as its gen1 run's recipe (the run that shipped), seeds 4101 and (second seeds) 4102; the differences are the
code, the data and the `wizzrobe` token group (`groups.yaml`).

| teacher | run | recipe as | steps/s verdict | health (last healthy) | notes |
|---|---|---|---|---|---|
| goriya | gen2-goriya/s1 | gen1-goriya/s1 | 1,405 steps/s (normal 780): IN BOUNDS; 5 h 57 min | all judged healthy (it1831, final) | its 1750-1831: 0.98 (gen1 0.99); 7x1b 0.87 (0.92), 7x49 0.96 (0.95), 7x49 tail 3.8 steps (0.4); evaluation of it1831, 100 a state: 1780 of 1800, 7x1b 88%, the rest 98-100%. No chain: every other network is action schema 3 (eval-chain refuses the team) |
| boss-gleeok | gen2-boss-gleeok/s1 | gen1-boss-gleeok/s1r | 512 steps/s (normal 559): IN BOUNDS | all healthy (it733, final) | its 680-733: 4x13 0.44 (gen1 0.30), 8x3c 0.99; 4x13 tail 18.8 steps (gen1 78.1) |
| boss-aquamentus | gen2-boss-aquamentus/s1 | gen1-boss-aquamentus/s1r | 540 steps/s (normal 548): IN BOUNDS | it733 (final) healthy; it450, it495 flagged (1x35 long tail 0.35) | its 680-733: 1x35 0.83 (gen1 0.13), 7x2a 0.98 (0.95); 1x35 tail 29.3 steps (gen1 202.4) |
| boss-gleeok | gen2-boss-gleeok/s1-c3 | gen1-boss-gleeok/s1r-c3 | 726 steps/s (normal 594): IN BOUNDS | it1500 (final) healthy; it900, it1300 FLAGGED (8x3c success 0.08 and 0.00, long tail 0.68-0.69; recovered by the next checkpoint) | +1500 from s1's it733, seed 4114; its 1400-1500: 4x13 0.87 (gen1 c3 0.86), 8x3c 0.98 (1.00); both dips caught by the health check, as intended; evaluation of it1500, 100 a state: 8x3c 100%, 4x13 95%. **Shipped: it1500** |
| boss-manhandla | gen2-boss-manhandla/s1 | gen1-boss-manhandla/s1r | 576 steps/s (normal 544): IN BOUNDS | all healthy (it733, final) | its 680-733: 3x4d 0.62 (gen1 0.74), 8x6e 0.99 (0.99); 3x4d tail 10.4 steps (gen1 4.0) |
| boss-dodongo | gen2-boss-dodongo/s1 | gen1-boss-dodongo/s1r2 | 668 steps/s (normal 467): IN BOUNDS | all healthy (it733, final) | its 680-733: 2x0e 0.99 (gen1 0.99), tail 0.4 steps (0.4) |
| boss-gohma | gen2-boss-gohma/s1 | gen1-boss-gohma/s1r | 715 steps/s (normal 494): IN BOUNDS | all healthy (it733, final) | its 680-733: 6x1c 1.00 (gen1 1.00), tail 2.9 steps (0.8) |
| boss-digdogger | gen2-boss-digdogger/s1 | gen1-boss-digdogger/s1r3 | 531 steps/s (normal 599): OUT OF BOUNDS, 28% below for 12 min (beside dodongo and gohma, load 23.4) | all healthy (it733, final) | its 680-733: 5x24 0.72 (gen1 0.77), 7x1c 0.63 (0.72), 7x39 0.99 (0.99) |
| ganon | gen2-ganon/s1 | gen1-ganon/s1r | 608 steps/s (normal 520): IN BOUNDS | all healthy (it733, final) | its 680-733: 9x42 0.93 (gen1 0.89), 9x32 1.00 (1.00); 9x42 tail 0.8 steps (gen1 54.3: its collapse) |
| boss-digdogger | gen2-boss-digdogger/s1-c1 | gen2-boss-digdogger/s1 | 608 steps/s (normal 557): IN BOUNDS | all judged healthy (it733, final) | +733 from s1's it733, seed 4116; its c1 680-733 against s1's 680-733: 5x24 0.79 (0.72), 7x1c 0.70 (0.63), 7x39 0.98 (0.99); gen1 s1r3: 0.77, 0.72, 0.99. **Shipped: it733** (the lead: no further continuation; 7x1c is a PPO-stage target) |
| rooms | gen2-rooms/s1 | gen1-rooms/s1r3 | 570 steps/s (normal 601): OUT OF BOUNDS, 47% below for 10 min (01:42-01:52, beside two trainings and two test jobs, load 40.1) | it1465 (final) healthy; it546 FLAGGED (trap-room 1x22 0.02, 3x4c 0.00; healthy again at it637) | its 1400-1465: 3x4c 0.71 (gen1 0.71), 4x02 0.98 (0.02), 3x5a 0.98 (0.88), the rest 0.94-1.00 |
| boss-manhandla | gen2-boss-manhandla/s1-c1 | gen2-boss-manhandla/s1 | 643 steps/s (normal 590): IN BOUNDS | all judged healthy (it733, final) | +733 from s1's it733, seed 4115; its 680-733: 3x4d 0.65 (s1 0.62, gen1 0.74), 8x6e 0.99; evaluation of it733, 100 a state: 3x4d 68% (s1 70%): 41/50 at full hearts, 26/30 at 1.5-2.5, 1/20 at 1 or less; 29 deaths. Equal to s1 within noise: **shipped: gen2-boss-manhandla/s1 it733**; 3x4d to the PPO stage |
| rooms | gen2-rooms/s1-c1 (result) | | 506 steps/s (normal 601): OUT OF BOUNDS, 28% below for 16 min (04:55-05:11) | it733 (final) healthy; it315, it405, it450 FLAGGED (equipment-room caves 5x04, 4x60 success 0.41-0.56; healthy from it495) | evaluation, 100 a state, s1 it1465 vs c1 it733: 3x4c 92% vs 90%, 1x22 100% vs 85%, trap-room 691/700 vs 660/700, equipment-room 1794/1800 vs 1792/1800. Training's 3x4c 0.71 (s1's 1400-1465) was the training draw, not the room: the evaluation has it at 92%. **Shipped: gen2-rooms/s1 it1465** (the lead) |
| others | gen2-others/s1 | gen1-others/s1r4 | 586 steps/s: NO NORMAL (no ended run of its shape yet) | it1831 (final) healthy; it1596 FLAGGED (patra 9x27 W 0.41; healthy from it1710) | its 1750-1831: 9x27 W 0.80 (gen1 0.96), 9x52 cave 0.88 (0.90), 7x0d 0.95 (0.92), the rest 0.97-1.00; evaluation of it1831 on patra's rooms, 100 a state: 661/700 (9x52 88%, 9x27 92%, 9x16 97%, 9x61 98%). gen1 s1r4 also held wizzrobe (its 6x and 9x0x/1x/3x rows) |
| walkers | gen2-walkers/s1 | gen1-walkers/s1r | 1,013 steps/s: NO NORMAL (18 games: first of its shape) | all judged healthy (it1831, final) | its 1750-1831: 0.99 (gen1 0.99; gen1's s1r still held goriya's rooms); 4x32 W 0.80 (0.77), 4x12 N 0.95 (0.92), 5x66 W 0.97 (0.94), every other entry 0.95-1.00. The comparison leaves out the goriya rooms (gen1's s1r trained them; gen2's goriya is its own teacher). **Shipped: it1831** (no continuation; gen1 needed c2) |
| darknut | gen2-darknut/s1 | gen1-darknut/s1r | 997 steps/s (normal 768): OUT OF BOUNDS, 70% below for 20 min (15:24-15:44; SLOW from 14:38) beside the owner's video renders (outside the queue, load 57) | all judged healthy (it1831, final) | gen27 (the r46 demos); its 1750-1831: 0.98 (gen1 0.98), every entry within 0.02 of gen1: 3x59 N 0.94 (0.92), 3x69 N 0.95 (0.94), 5x05 E 0.90 (0.91). Ship decided against s2 by evaluation (the lead) |
| others | gen2-others/s1-c1 | gen2-others/s1 | 548 steps/s: NO NORMAL | all judged healthy (it733, final) | +733 from s1's it1831, `--shares patra@d3first=2`, seed 4117; evaluation, 100 a state, s1 vs c1: patra 9x27 W 83% vs 98%, 9x52 88% vs 89%, 9x16 S 97/96, 9x16 W 97/99, 9x27 N 100/100, 9x61 98/96 and 98/99; pols-voice 300/300 both; wallmaster 7x0d 93% vs 96%, 1x45 100% both. **Shipped: gen2-others/s1-c1 it733** |
| darknut | gen2-darknut/s2 | gen1-darknut/s1r (seed 4102) | 942 steps/s (normal 774): OUT OF BOUNDS, 74% below for 22 min (15:22-15:44, the owner's renders) | it1831 (final) healthy | evaluation, 100 a state, s1 vs s2: 1782/1800 (0.990) vs 1774/1800 (0.986); 3x5b W 99/96, 5x64 from cellar 100/97, 3x5b S 97/99, others within 0.02. **Shipped: gen2-darknut/s1 it1831** (the better evaluation; the lead) |
| overworld | gen2-overworld/s2 | gen1-overworld/s1r2 (seed 4102) | 963 steps/s (normal 777): IN BOUNDS | it1831 (final) healthy; it1368, it1482, it1596 FLAGGED (lynel 0x07 0.00, octorok 0x4c 0.68, ghini 0x21 0.16; healthy from it1710) | its 1750-1831: 1.00 (gen1 1.00); 0x55 N 0.65 (0.71), 0x3f N 0.78 (0.75), every other entry 0.96-1.00. **Two dead tracks** (gen7): ow-start 0:0x2f:cave/S and ow-zora 0:0x47:cave/S, curriculum success 0.00 from it300 to the end at start fraction 0.89, each episode lingering to `max_steps`. They took ~89% of the two families' env time: 211 zora and 223 ow-start episodes in 1750-1831 against gen1's 6,626 and 8,358, and the zora rooms got 5-30 room starts each. The health check skips curriculum starts. No other gen2 run has a track under 0.30 |
| overworld | gen2-overworld/s1 | | interrupted after 8 min (the lead's stop: the dead tracks) | | not shipped; neither is s2. Both rerun on gen28 (r41-int 1fd20685: the cave-waypoint fix, the health check's track and starvation rows) as **gen2-overworld/s1b** (seed 4101) and **s2b** (4102), gen1-overworld/s1r2's recipe. The fix is the only difference |
| goriya | gen2-goriya/s2 | gen1-goriya/s1 (seed 4102) | 1,071 steps/s (normal 780): IN BOUNDS | all judged healthy (it1831, final) | its 1750-1831 vs s1's: 0.98 both; 7x1b W 0.89 (s1 0.87), 7x49 0.98 (0.96), 2x1e 0.98 (0.96); 7x1b tail 5.6 steps (1.6). Evaluation, 100 a state, s1 vs s2: 1780/1800 vs 1782/1800, 7x1b 88% vs 89%, a tie within noise. Hearts lost a visit 0.329 vs 0.396 (7x1b 2.20 vs 2.51, 7x49 0.62 vs 1.04) decide it: **Shipped: gen2-goriya/s1 it1831** |
| wizzrobe | gen2-wizzrobe/s1 | gen1-wizzrobe/s1 | 1,146 steps/s (normal 786): IN BOUNDS | all judged healthy (it1831, final; it114-456 unjudged) | its 1750-1831 against gen1 s1's: 0.96 (0.97). 6x3a W 0.83 (0.85), 9x10 S 0.91 (0.91), 9x17 S 0.89 (0.95), 9x17 N 0.95 (1.00), 6x38 S 0.92 (0.93), 9x30 E 0.93 (0.94). The linger tails grew: 9x17 13.1 steps (0.2), 6x3a 11.2 (1.3), 6x38 7.9 (0.5). gen1 shipped its continuation `s1c1368`. Evaluation waits for s2 |
| wizzrobe | gen2-wizzrobe/s2 | gen1-wizzrobe/s1 (seed 4102) | 1,169 steps/s (normal 793): IN BOUNDS | all judged healthy (it1831, final) | its 1750-1831 vs s1's: 0.97 (0.96); 6x3a 0.86 (0.83), 9x17 S 0.95 (0.89), 9x17 N 1.00 (0.95), 9x30 0.96 (0.93); tails 6x3a 3.9 (11.2), 9x17 1.3 (13.1), 6x38 0.9 (7.9). Evaluation, 100 a state, s1 vs s2: 1841/1900 vs 1848/1900; 6x3a 79% vs 91%, 6x2c 97% vs 92%, the rest within 0.03; hearts lost a visit 0.90 vs 0.72 (6x3a 3.31/2.34, 6x38 3.31/2.62). The long visits are fights, not lingering: the calm frames (no object can hurt Link: `zelda::aimless`) are 0 in every Wizzrobe room. 6x38 and 6x3a take 1,240-1,320 frames at the median, all of it with Wizzrobes alive, and 9x05's 130 and 6x78's 55 calm frames are the same in both seeds. **Shipped: gen2-wizzrobe/s2 it1831** (equal success, fewer hearts lost, 6x3a +12 points) |
| overworld | gen2-overworld/s1b | gen1-overworld/s1r2 (seed 4101), gen28 | 916 steps/s (normal 808): IN BOUNDS | all judged healthy (it684-it1831, final); no track flagged, no family starved (the lowest, ow-boulder, 48-57 episodes an iteration against a floor of 16-19) | Both cave tracks passed every stage. In 1750-1831 ow-zora played 5,116 episodes and ow-start 11,580 (old s2: 211 and 223); its 1750-1831 against gen1 s1r2: 1.00 (1.00); 0x55 N 0.72 (0.71), 0x3f N 0.86 (0.75), 0x55 S 0.96 (1.00), every other entry 0.97-1.00 |
| overworld | gen2-overworld/s2b | gen1-overworld/s1r2 (seed 4102), gen28 | 1,144 steps/s (normal 839): IN BOUNDS | all judged healthy (it1831, final); no track flagged, no family starved | its 1750-1831 vs s1b's: 1.00 both; 0x55 N 0.67 (0.72), 0x3f N 0.80 (0.86). Evaluation, 100 a state on each of the 10 families' states, s1b vs s2b: 10,744/10,800 vs 10,718/10,800; zora 2,646 vs 2,619 (0x55 N v2 55% vs 39%, 0x3f N 92% vs 82%); hearts lost a visit 0.050 vs 0.068; 292 vs 289 frames an episode. **Shipped: gen2-overworld/s1b it1831** |
| boss-gleeok | gen2-boss-gleeok/t61a-s1 | gen2-boss-gleeok/s1-c3, hp [0.15, max], full_hp 0.25 (Teach61, gen29) | 648 steps/s (normal 594): OUT OF BOUNDS, 34% below for 14 min (07:34-07:48, load 28.9, beside s2 and walkers t61b-s1) | all judged healthy (it1500, final) | +1500 from s1-c3's it1500, seed 4161; 8x3c fell to 0 at it80-200 and recovered (as c3's dips). Chains (300 runs, seeds 1000-1299, `gen2-teachers+@boss-gleeok=RUN`): D4 from D3's triforce 76.3% (gen2 48.3%, gen1 82.7%), from the entrance 75.3% (58.7%, 87.7%); 4x13 from D3's triforce by whole hearts 0:20/36 1:73/86 2:67/71 3:45/46 4:24/24 (gen2 0:0/37 1:28/87; gen1 0:4/16 1:40/55), hearts lost 0.21 (gen1 0.40); D8 100.0% / from D6's triforce 99.0%, 8x3c hearts lost 0.32/0.40 (gen2 0.60/0.64). **Shipped: it1500** |
| boss-gleeok | gen2-boss-gleeok/t61a-s2 | the same (seed 4162) | 635 steps/s (normal 601): IN BOUNDS | it1500 (final) healthy; it700, it800 FLAGGED (4x13; recovered) | D4 from D3's triforce 70.3%, from the entrance 72.0%; 4x13 hearts lost 0.38/0.44 |
| boss-manhandla | gen2-boss-manhandla/t61c-s1 | gen2-boss-manhandla/s1 from scratch, 1500 iterations, reward.exit_health_weight 1.0 (Teach61, gen30) | 675 steps/s (normal 566): IN BOUNDS | all judged healthy (it1500, final) | seed 4161; training's last iterations 3x4d 0.76, 1.0 hits an episode (s1 0.64/1.35, gen1 0.74/1.17). Chains: D3 from its entrance 80.3% (gen2 65.0%, gen1 77.0%), from the start 82.0% (66.7%, 73.3%); 3x4d hearts lost 0.36 (gen2 0.76, gen1 0.46), by whole hearts 0:11/18 1:46/59 2:72/87 3:112/123 (gen2 0:9/18 1:32/59 2:59/87 3:95/123); D8 99.3% / 99.3%, 8x6e 300/300 both. 3x4d leaves the PPO stage's list. **Shipped: it1500** |
| boss-manhandla | gen2-boss-manhandla/t61c-s2 | the same (seed 4162) | 583 steps/s (normal 576): IN BOUNDS | all judged healthy (it1500, final) | D3 from its entrance 79.0%, from the start 73.7%; 3x4d hearts lost 0.38; D8 from D6's triforce 99.3% |
| walkers | gen2-walkers/t61b-s1 | +733 from gen2-walkers/s1, `--shares like-like@d3first=2`, the Breakfast Room's floor 3 (Teach61, gen29) | 1,066 steps/s: NO NORMAL | all judged healthy (it733, final) | seed 4161. Stage60's 4x32 loss (1.03 hearts a visit, gen1 0.42) was the room's play, not its arrivals: gen2-walkers/s1 from the walked state at 0-1 bombs lost 0.89 at full hearts and 1.24 at 2.5-3.5; t61b-s1 0.28 and 0.59. Training 4x32 W 0.80 -> 0.91, hits 1.13 -> 0.49 (3.9 -> 7.1 episodes an iteration). Chains, all 18 scopes against gen2: D4 from D3's triforce 83.3% (+35.0 ± 3.5; gen1 82.7%), from the entrance 86.0% (+27.3 ± 3.5; gen1 87.7%), D3 +6.3/+4.3, D5 +12.0/+6.3, D9 +3.0/+3.3, nothing below noise (D2 entrance -0.3 ± 0.3). 4x32 from D3's triforce hearts lost 0.42, 298/300; over every 4x32 visit lost 0.56 -> 0.20, deaths 26 -> 2; 4x12 vire deaths 17 -> 3, 5x47 gibdo 12 -> 0. With Gleeok t61a-s1: D4 95.0% / 94.7% (gen1 82.7% / 87.7%). **Shipped: it733** |
| walkers | gen2-walkers/t61b-s2 | the same (seed 4162) | 818 steps/s: NO NORMAL | all judged healthy (it733, final) | D4 77.3% / 81.0% (paired vs s1 -6.0 ± 3.3 / -5.0 ± 2.9), D9 +2.0/+3.7 vs s1, the rest within ±2; 4x32 hearts lost 0.40, 300/300; with Gleeok t61a-s1 D4 92.3% / 97.7% |
| goriya | gen2-goriya/t61e-s1 | +733 from gen2-goriya/s1, (7, 0x1b) out of `room_kills` (Teach61, gen30) | 979 steps/s (normal 807): IN BOUNDS | all judged healthy (it733, final) | seed 4161. The route meets 7x1b once with all six Blue Goriyas; half its training starts had 1-5 banked as kills. 7x49 and 7x1a stay staged: they lose no more than gen1 in the chains (0.38 vs 0.50 and 0.21 vs 0.18 hearts a visit). Chains: D7 from D5's triforce 74.3% (gen2 56.0%, gen1 78.3%), from the entrance 91.3% (77.3%, 83.3%); 7x1b hearts lost 0.59 from the leg (gen2 1.58, gen1 0.80) and 0.45 from the entrance (1.14, 0.67), passed 274/290 and 300/300; D1 and D2 100%. With Digdogger t61d-s1: D7 77.3% / 89.3%. **Shipped: it733** |
| goriya | gen2-goriya/t61e-s2 | the same (seed 4162) | 1,169 steps/s (normal 887): IN BOUNDS | all judged healthy (it733, final) | D7 67.3% / 84.7% (paired vs s1 -7.0 ± 3.3 / -6.7 ± 2.5); 7x1b hearts lost 0.84 from the entrance, 293/300 |
| boss-digdogger | gen2-boss-digdogger/t61d-s1 | +733 from gen2-boss-digdogger/s1-c1, `chain_hp` 0.5 (was 1.0) and the other half hp [0.15, 0.45] (Teach61, gen30) | 612 steps/s (normal 579): IN BOUNDS | all judged healthy (it733, final) | seed 4161. From the leg 7x1c met 2-3.5 hearts in 38 of 244 arrivals and passed 13 (gen1 34 of 38); this draws 2-3.5 hearts on 42% of its resets (the table 17%). D7 from D5's triforce 64.7% (gen2 56.0%, gen1 78.3%), from the entrance 82.3% (77.3%, 83.3%), D5 90.3% (88.0%); 7x1c from the leg passed 208/240, hearts lost 1.51 (gen2 2.06, gen1 0.81) |
| boss-digdogger | gen2-boss-digdogger/t61d-s2 | the same (seed 4162) | 637 steps/s (normal 582): IN BOUNDS | all judged healthy (it733, final) | D7 55.7% / 83.3%, D5 92.0%; 7x1c from the leg 189/223, hearts lost 1.78 |
| boss-digdogger | gen2-boss-digdogger/t61f-s1, s2 | +733 more from t61d-s1, the same task (try 2; seeds 4171, 4172) | 479 / 373 steps/s (normal 578 / 577): IN BOUNDS / OUT OF BOUNDS, 39% below for 106 min (15:09-16:55, load 45) | both healthy (it733, final) | no gain: D7 from the leg 61.0% / 64.3%, from the entrance 78.3% / 79.7% |
| boss-digdogger | gen2-boss-digdogger/t61g-s1 | +733 from t61d-s1 on `chain_hp.d3first.json` refit from Stage60's 18 gen2 scopes (training-mistakes M22; 7x1c's draw full 42% -> 21%, mean 7.1 -> 6.2) (try 3, gen31) | 585 steps/s (normal 569): IN BOUNDS | all judged healthy (it733, final) | seed 4181. P1's starts check (gen31): 7_1cw draws ≤½ the containers 63%, full 11%, mean 4.5♥ against the arrivals' 27%, 22%, 6.2♥ (the hurt half's doing, meant). D7 from the leg 65.7%, from the entrance 84.0%, D5 91.0%; with Goriya t61e-s1 (what ships): from the leg 82.7% (gen1 78.3%, +4.3 ± 3.4; t61d-s1 with it 77.3%), from the entrance 94.0% (+10.7 ± 2.6); 7x1c from the leg passed 265/279, hearts lost 1.46, frames median 1,915 (gen2 2,168, gen1 1,287). **Shipped: it733** |
| boss-digdogger | gen2-boss-digdogger/t61g-s2 | the same (seed 4182) | 686 steps/s (normal 573): IN BOUNDS | all judged healthy (it733, final) | D5 92.3%; with Goriya t61e-s1 D7 71.7% / 88.3%, 7x1c from the leg hearts lost 2.43 |

### The fourteen ships

overworld `gen2-overworld/s1b`, walkers `gen2-walkers/s1`, darknut `gen2-darknut/s1`, goriya `gen2-goriya/s1`,
wizzrobe `gen2-wizzrobe/s2`, others `gen2-others/s1-c1`, rooms `gen2-rooms/s1`, boss-manhandla
`gen2-boss-manhandla/s1`, boss-gleeok `gen2-boss-gleeok/s1-c3`, boss-aquamentus `gen2-boss-aquamentus/s1`,
boss-dodongo `gen2-boss-dodongo/s1`, boss-digdogger `gen2-boss-digdogger/s1-c1`, boss-gohma `gen2-boss-gohma/s1`,
ganon `gen2-ganon/s1`: each its run's final checkpoint, each judged healthy there.

Teach61 (Dec 2; the owner: "train in a way that works"): boss-gleeok is now `gen2-boss-gleeok/t61a-s1`,
boss-manhandla `gen2-boss-manhandla/t61c-s1`, walkers `gen2-walkers/t61b-s1`, goriya `gen2-goriya/t61e-s1` and
boss-digdogger `gen2-boss-digdogger/t61g-s1` (the table's last rows), each its final checkpoint, healthy: the store
team `gen2-teachers-b` (base `gen2-teachers`, those five slots replaced).

```
triforce-lead team new gen2-teachers-b --base gen2-teachers \
  --slot @boss-gleeok=gen2-boss-gleeok/t61a-s1 --slot @walkers=gen2-walkers/t61b-s1 \
  --slot @boss-manhandla=gen2-boss-manhandla/t61c-s1 --slot @goriya=gen2-goriya/t61e-s1 \
  --slot @boss-digdogger=gen2-boss-digdogger/t61g-s1 \
  --note "2.0.2.0 stage 1 after Teach61: gen2-teachers with the five replacements (round41.md)"
```

The five together (`gen2-teachers+@boss-gleeok=...+@walkers=...+@boss-manhandla=...+@goriya=...+@boss-digdogger=...`,
gen31, 300 runs a scope, seeds 1000-1299, `~/git/triforce-teach61/target/t61/chains/t61-tb-*`), paired with Stage60's
gen2-teachers and Stage52's gen1 teachers:

| dungeon | from | gen1 | gen2-teachers | five replaced | vs gen2 | vs gen1 | frames of wins (five / gen2 / gen1) |
|---|---|---:|---:|---:|---:|---:|---|
| D3 | start | 73.3% | 66.7% | 82.3% | +15.7 ± 3.4 | +9.0 ± 3.4 | 10,642 / 10,759 / 10,989 |
| D3 | entrance | 77.0% | 65.0% | 83.3% | +18.3 ± 3.5 | +6.3 ± 3.3 | 9,341 / 9,465 / 9,777 |
| D4 | D3 triforce | 82.7% | 48.3% | 95.0% | +46.7 ± 3.1 | +12.3 ± 2.4 | 13,045 / 13,338 / 13,550 |
| D4 | entrance | 87.7% | 58.7% | 94.7% | +36.0 ± 3.0 | +7.0 ± 2.4 | 11,445 / 11,858 / 12,009 |
| D1 | D4 triforce | 99.7% | 98.0% | 99.3% | +1.3 ± 0.9 | -0.3 ± 0.6 | 10,085 / 10,073 / 10,669 |
| D1 | entrance | 100.0% | 99.3% | 100.0% | +0.7 ± 0.5 | 0.0 | 8,071 / 8,039 / 8,775 |
| D2 | D1 triforce | 99.7% | 100.0% | 100.0% | 0.0 | +0.3 ± 0.3 | 9,866 / 10,011 / 10,485 |
| D2 | entrance | 99.7% | 100.0% | 100.0% | 0.0 | +0.3 ± 0.3 | 5,800 / 5,957 / 6,110 |
| D5 | D2 triforce | 77.0% | 80.7% | 94.7% | +14.0 ± 2.5 | +17.7 ± 2.8 | 17,499 / 17,443 / 18,300 |
| D5 | entrance | 87.3% | 88.0% | 96.7% | +8.7 ± 2.1 | +9.3 ± 2.1 | 13,049 / 13,059 / 13,251 |
| D7 | D5 triforce | 78.3% | 56.0% | 83.3% | +27.3 ± 3.4 | +5.0 ± 3.3 | 19,782 / 20,309 / 19,499 |
| D7 | entrance | 83.3% | 77.3% | 93.0% | +15.7 ± 2.9 | +9.7 ± 2.7 | 14,073 / 14,467 / 13,523 |
| D6 | D7 triforce | 78.0% | 77.3% | 79.0% | +1.7 ± 3.0 | +1.0 ± 3.4 | 14,592 / 14,598 / 14,836 |
| D6 | entrance | 92.0% | 83.0% | 87.7% | +4.7 ± 2.9 | -4.3 ± 2.5 | 9,034 / 9,059 / 9,091 |
| D8 | D6 triforce | 100.0% | 98.7% | 99.7% | +1.0 ± 0.7 | -0.3 ± 0.3 | 9,028 / 8,985 / 9,108 |
| D8 | entrance | 99.0% | 99.7% | 100.0% | +0.3 ± 0.3 | +1.0 ± 0.6 | 6,562 / 6,579 / 6,699 |
| D9 | D8 triforce | 47.3% | 62.0% | 65.0% | +3.0 ± 3.7 | +17.7 ± 4.1 | 27,450 / 27,555 / 28,401 |
| D9 | entrance | 55.3% | 77.3% | 80.7% | +3.3 ± 3.3 | +25.3 ± 3.6 | 22,656 / 22,596 / 23,871 |
| route | power on | 14.0% | 10.0% | 23.7% | +13.7 ± 2.8 | +9.7 ± 3.0 | 131,874 / 134,407 / 136,692 |

No scope is below gen2-teachers; against gen1 only D6 from its entrance (-4.3 ± 2.5, 6x3a's Wizzrobes, none of the
five; gen2-teachers there -9.0). Where the whole route's runs end: 3x4d 50, 7x1c 20, 4x13 15 (of 300).

### Did time a room keep falling after success saturated? (the owner's question)

`target/s59/idle.py`: per shipped run, episode-weighted success and frames an episode (`episode_frames`, curriculum
starts included) in 50-iteration windows; saturated = the first window within 0.01 of the last window's success.

| run | saturated at it | success there / end | frames an episode there | at 2/3 of the run | at the end | saturation → end | 2/3 → end |
|---|---:|---|---:|---:|---:|---:|---:|
| gen2-overworld/s1b | 100 | 0.99 / 1.00 | 301 | 284 (it1200) | 284 | -6% | -0% |
| · ow-octorok | 50 | 0.99 / 1.00 | 305 | 265 | 262 | -14% | -1% |
| · ow-boulder | 50 | 1.00 / 1.00 | 369 | 332 | 332 | -10% | -0% |
| · ow-leever | 250 | 0.99 / 1.00 | 328 | 309 | 305 | -7% | -1% |
| · ow-peahat | 100 | 1.00 / 1.00 | 236 | 225 | 225 | -5% | +0% |
| · ow-start, tektite, lynel, ghini, moblin | 50-200 | 0.99-1.00 | 276-336 | | | -2 to -4% | -1 to +0% |
| · ow-zora | 300 | 0.95 / 0.96 | 336 | 330 | 333 | -1% | +1% |
| gen2-walkers/s1 | 950 | 0.98 / 0.99 | 561 | 568 (it1200) | 550 | -2% | -3% |
| gen2-darknut/s1 | 1150 | 0.97 / 0.98 | 613 | 611 (it1200) | 565 | -8% | -7% |
| gen2-goriya/s1 | 600 | 0.97 / 0.98 | 699 | 680 (it1200) | 674 | -4% | -1% |
| gen2-wizzrobe/s2 | 1150 | 0.96 / 0.97 | 634 | 637 (it1200) | 627 | -1% | -2% |
| gen2-others/s1 | 500 | 0.98 / 0.98 | 442 | 443 (it1200) | 453 | +3% | +2% |
| gen2-rooms/s1 | 150 | 0.94 / 0.95 | 475 | 414 (it950) | 427 | -10% | +3% |
| gen2-boss-gohma/s1 | 100 | 0.99 / 1.00 | 493 | 417 (it450) | 411 | -17% | -1% |
| gen2-boss-dodongo/s1 | 350 | 0.98 / 0.99 | 770 | 716 (it450) | 696 | -10% | -3% |
| gen2-boss-manhandla/s1 | 450 | 0.79 / 0.77 | 674 | 674 (it450) | 633 | -6% | -6% |
| gen2-boss-digdogger/s1 | 500 | 0.77 / 0.77 | 1315 | 1437 (it450) | 1360 | +3% | -5% |
| gen2-ganon/s1 | 300 | 0.96 / 0.96 | 969 | 976 (it450) | 976 | +1% | +0% |
| gen2-boss-aquamentus/s1 | 650 | 0.90 / 0.90 | 661 | 1193 (it450) | 661 | +0% | -45% (before saturation) |
| gen2-boss-gleeok/s1-c3 | 1100 | 0.93 / 0.91 | 1174 | 1243 (it1000) | 1260 | +7% | +1% |

Time kept falling after success saturated, then flattened. The overworld saturated by it100-300 and lost another
6% of its frames (octorok 14%, boulder 10%, leever 7%), nearly all of it before two thirds of the run: its last
third moved less than 1%. Gohma (-17%), dodongo and rooms (-10%) did the same. The runs that kept shortening to
their end are darknut (-7% over the last third), manhandla (-6%), digdogger (-5%) and walkers (-3%). Others and
gleeok c3 drifted 2-7% slower; ganon stayed flat. Caveat: `episode_frames` includes curriculum starts, which are
shorter, so a curriculum that retires a track shifts the mix.


## Stage 2: the plan (Stage60; not launched)

2.0.1.0's stage 2 (round40.md "Stage 2", §1-§6) with the fourteen teachers above; then the PPO stage (round40.md
§7c's recipe lesson, §7d's lessons). Everything runs from the frozen `triforce-gen28` (r41-int 1fd20685: gen27's
code and the cave-waypoint fix, the overworld reruns' worktree), through the queue (`cd ~/git/triforce-gen28 &&
~/git/triforce/.venv/bin/triforce job run --detach --desc ... -- <command>`); files under
`~/git/triforce-stage59/target/s60/` (`S=` below).

### 0. The store team of the fourteen (the lead runs it)

```
triforce-lead team new gen2-teachers --base 2.0.1.2 \
  --slot @overworld=gen2-overworld/s1b --slot @walkers=gen2-walkers/s1 --slot @darknut=gen2-darknut/s1 \
  --slot @goriya=gen2-goriya/s1 --slot @wizzrobe=gen2-wizzrobe/s2 --slot @others=gen2-others/s1-c1 \
  --slot @rooms=gen2-rooms/s1 --slot @boss-manhandla=gen2-boss-manhandla/s1 --slot @boss-gleeok=gen2-boss-gleeok/s1-c3 \
  --slot @boss-aquamentus=gen2-boss-aquamentus/s1 --slot @boss-dodongo=gen2-boss-dodongo/s1 \
  --slot @boss-digdogger=gen2-boss-digdogger/s1-c1 --slot @boss-gohma=gen2-boss-gohma/s1 --slot @ganon=gen2-ganon/s1 \
  --note "2.0.2.0 stage 1: the fourteen group teachers (round41.md)"
```

Every ship is its run's final checkpoint, so each slot names the run itself. The `d2first` slots keep 2.0.1.2's
networks (as 2.0.1.0 kept 2.0.0.15's); every `d3first` slot is one of the fourteen, all action schema 4 (eval-chain
refused goriya's chain while any route slot was schema 3). `T=gen2-teachers` below; a student plays as
`$(python scripts/experiments/r52_one_team.py gen2-one/RUN)` (`current+@GROUP=gen2-one/RUN` ×14; the
`current` base only fills `d2first`).

### 1. The teachers measured and harvested (Stage52 §2)

- Chains: the 18 scopes of a judgement and the whole route, 300 runs each, seeds 1000-1299, `--team $T`
  (Stage52's `target/s52/team.sh`, its `SCOPES` and `chains` function: `triforce eval-batch s60-teachers --team $T
  --parallel 10 --no-report --chain <scope>: --runs 300 --first-seed 1000 --act model --route d3first [--from F]
  [--stop-at step:N] --output $S/chains/s60-teachers-<scope>.jsonl ...`, two jobs as #2567/#2568, the route alone
  as #2580).
- The every-room harvest: the same 18 scopes, 120 runs, seeds 400000-400119, `--harvest $S/harvest-teachers
  --harvest-every-room` (as #2569).
- The yardstick: `TRIFORCE_TEAM=$T python -m triforce.lab.bench run --team --parallel 10 --out
  $S/bench/teachers-cheap.json`, and `--manifest triforce/lab/bench-rooms.json` for the rooms tier.

### 2. The record (as #2574, #2603)

```
G="overworld walkers darknut goriya wizzrobe others rooms boss-manhandla boss-gleeok boss-aquamentus boss-dodongo boss-digdogger boss-gohma ganon"
TG="overworld=gen2-overworld/s1b walkers=gen2-walkers/s1 darknut=gen2-darknut/s1 goriya=gen2-goriya/s1 wizzrobe=gen2-wizzrobe/s2 others=gen2-others/s1-c1 rooms=gen2-rooms/s1 boss-manhandla=gen2-boss-manhandla/s1 boss-gleeok=gen2-boss-gleeok/s1-c3 boss-aquamentus=gen2-boss-aquamentus/s1 boss-dodongo=gen2-boss-dodongo/s1 boss-digdogger=gen2-boss-digdogger/s1-c1 boss-gohma=gen2-boss-gohma/s1 ganon=gen2-ganon/s1"
python scripts/experiments/r36_merge_record.py --out $S/data/teach --group $G --teacher-group $TG \
  --try-others 4:0.25 --sources resets --decisions 20480 --parallel 10 --state-route d3first
python scripts/experiments/r36_merge_record.py --out $S/data/teach-rooms --group $G --teacher-group $TG \
  --try-others 4:0.25 --sources rooms --harvest $S/harvest-teachers --decisions 20480 --parallel 10 --state-route d3first
```

First as `--dry-run` (Stage52 §1 did): every key resolved, none refused. The tools now also refuse a teacher whose
checkpoint the health check flags (`lab.health.check_teachers`; none of the fourteen is flagged: no
`--allow-unhealthy-teacher`). **No `entries` source:** it draws `harvested/` (snapshot `261124-gen2`), arrivals of
the walk before the 285 re-walked states, which round 43's rule keeps out of the generation; the teachers' own
every-room harvest (`rooms`) stands in for it.

### 3. The imitation: `gen2-one/im768` (as #2615, #2618)

```
python scripts/experiments/r36_merge_distill.py cache --data $S/data/teach $S/data/teach-rooms --cache $S/data/cache1
NET=$(python -c "import json, yaml; n = yaml.safe_load(open('triforce/groups.yaml'))['network']; print(json.dumps(n['arch_config']))")
python scripts/experiments/r36_merge_distill.py train --cache $S/data/cache1 --name gen2-one --run-id im768 --arch hitnet \
  --arch-config "$NET" --aux hit=hit:0.5
```

Round 38's first pass (20 epochs, lr 1e-3, value 0.02, batch 4,096). Then both tiers (`bench run --network
~/triforce-shared/runs/gen2-one/im768/ckpt.pt`, cheap and rooms, as #2621) and the 18 scopes and the route on seeds
1000-1299 with `--team "$(python scripts/experiments/r52_one_team.py gen2-one/im768)"`, paired by seed with step 1.

### 4. One correction round: `gen2-one/c1-768` (as #2627, #2631, #2635)

```
# the student's every-room harvest: step 1's harvest command with --team "$(r52_one_team.py gen2-one/im768)",
#   tag s60-harvest-im768, --harvest $S/harvest-im768
python scripts/experiments/r36_merge_record.py --out $S/data/dagger1 --group $G --teacher-group $TG \
  --student gen2-one/im768 --try-others 4:0.25 --sources resets rooms --harvest $S/harvest-im768 \
  --decisions 20480 --parallel 10 --state-route d3first
python scripts/experiments/r36_merge_distill.py cache --data $S/data/teach $S/data/teach-rooms $S/data/dagger1 --cache $S/data/cache2
python scripts/experiments/r36_merge_distill.py train --cache $S/data/cache2 --name gen2-one --run-id c1-768 \
  --init gen2-one/im768 --aux hit=hit:0.5
```

(5 epochs, lr 3e-4.) Measured as im768 was: both tiers, the 18 scopes and the route on seeds 1000-1299, paired with
the teachers and im768; then the lead's official 1000-run chains against 2.0.1.2's.

### What differs from 2.0.1.0's stage 2

- **The teachers**: the fourteen `gen2-*` ships, named by a store team (`gen2-teachers`) rather than a
  `current+@GROUP=...` spec; the student `gen2-one/*` (2.0.1.0's was `gen1-one/*`).
- **The code**: gen28 (r41-int 1fd20685: d3a96425's action schema 4 with WAIT D and the off-grid mask, observation
  schema 11, cheated items on demand, the bomb budgets; gen27's r46 darknut demos; the cave-waypoint fix the overworld
  reruns trained on; the health check's track and starvation rows), not gen15-gen19. Nothing of 2.0.1.x is reused
  (its cache2, its harvests, its networks); all data is recorded again. The student's inputs come from
  `groups.yaml`'s `network:` (`tokens: [type, features, rel, threat, chase, shooter, wizzrobe]`, 768, room, feed),
  not written out: 2.0.1.0's list lacked schema 11's `wizzrobe` group. `docs/lab.md`'s "352 joint actions" is schema
  3's count; the dry-run's key list and the first epoch's held-out KL are the check.
- **No harvested `entries`** (above); the yardstick's tiers (`bench.json`, `bench-rooms.json`) are still built from
  harvests of the old walk. They stay valid for pairing the teachers with the student on the same states, but the
  chains on the re-walked route decide.
- **No width arm**: 768 was settled (round40 §4); im256 is not trained.
- **No collapsed teacher**: every ship's final checkpoint passed the health check (per room success, long tail,
  long aimless over its last iterations), the check 2.0.1.0 lacked (Ganon and Aquamentus shipped collapsed then).
  The two flagged dips of gleeok c3 (it900, it1300) and the others' are not shipped checkpoints. So cache2's labels
  are safe to rehearse for every key.
- **Stage 1 harvested nothing** (`harvested_fraction: 0` everywhere, round 43: one save state per door). That rule
  covers the teachers. The student's stages keep its own arrivals: the correction round, and the PPO arms at 0.67
  (the lead, Dec 1). 2.0.1.0's correction round and 2.0.1.1/2.0.1.2 were built that way, and the arrivals are real
  states from the network's own play, not edited ones. They are harvested fresh from the student being trained,
  never taken from the old-walk snapshot `261124-gen2`.
- **Darknut's task demonstrations** are schema 4 / observation 11 now (r46); the PPO stage still passes
  `--no-task-demos` (one change at a time against 2.0.1.x's recipe).

### The PPO stage (after c1-768; not launched)

Each arm from the stage-2 ship (`--load gen2-one/c1-768`), on gen28, **two training seeds** (`--seed 1`, `--seed 2`),
judged paired on seeds 0-299 against the student's official 1000-run files (round40 §7c: arms 13, 14), one change
from the arm before. The common recipe (arm 14's, `triforce-ppo53/target/p53/train_arm.sh` and
`tasks/ppo-d7-a9-hold-s1.cmd`):

```
python -m triforce.lab.train --name gen2-one --run-id <ARM>-s<N> --team $T --load gen2-one/c1-768 \
  --state-route d3first --aux hit=hit:0.5 --try-others 4:0.25 --rehearse $S/data/cache2 --rehearse-coeff 3 \
  --rehearse-keys <cache2's keys minus --families> --iterations 100 --parallel 20 --steps-per-update 16384 \
  --no-task-demos --checkpoint-every 10 --teacher-coeff 1.0 --teacher-hold 100 --teacher-fade 0 --no-curriculum \
  --vf-coeff 0.05 --seed <N> --families <ppo_tasks_levels.py's> --teacher <each key's gen2 ship> [--teacher-weight K=0]
```

The `--families` and `--teacher` lists from `triforce-ppo53/target/p53/ppo_tasks_levels.py ~/git/triforce-gen28
LEVELS OUT TEACHERS_FILE HARVEST_N HARVEST_OTHER 0.67`: the keys that play a level of LEVELS, each on every room it
plays, with c1-768's own every-room arrivals at 0.67 of the resets (HARVEST_N: 300 runs from the leg and 300 from the
entrance, seeds 400000+, as `harvest-a9`; HARVEST_OTHER: step 4's `harvest-im768`), TEACHERS_FILE the `KEY=ckpt.pt`
of the gen2 ships.

- **Arm P1, Dungeon 3 (3x4d Manhandla)**: LEVELS 3 (boss-manhandla, darknut, equipment-room, stalfos-keese-gel,
  trap-room, zol `@d3first`); Manhandla free (`--teacher-weight boss-manhandla@d3first=0`: its teacher is itself
  the loss, 3x4d 68-70% in its evaluation; 2.0.1.x's arm 7 freed it and gained), every other D3 key held at 1.0.
- **Arm P2, Dungeon 7 (7x1c Digdogger)**: from P1's better seed if P1 clears the bar (else c1-768), LEVELS 7 (arm
  14's keys: boss-digdogger, dodongo-crossing, equipment-room, goriya, wallmaster; boss-aquamentus too, its teacher
  healthy now), **every key held at 1.0, Digdogger included** (freed, it collapsed: arm 10); P1's Manhandla carried
  as a free family on its P1 task.
- **The lessons carried**: hold the leg's keys at their teachers, on the network's own arrivals; keep every key an
  earlier arm freed and improved in `--families` as a free family (teacher weight 0, its earlier task), and list
  `--rehearse-keys` without it (the default rehearses every key outside `--families` toward cache2's teacher labels,
  which pulled a1's freed keys back); never rehearse or hold to a collapsed teacher (none of the fourteen is; a
  later one found collapsed leaves `--rehearse-keys`); a teacher far from the student starts at lr 3e-5 (§7d 3).


## Stage 2: the run (Stage63, Dec 2-3)

The plan above with the store team `gen2-teachers-b` (Teach61's five replacements), from the frozen `triforce-gen31`
(r41-int 173bb44d: the refit `chain_hp` table, the Breakfast Room's floor 3, Teach61's task files). Files under
`~/git/triforce-stage63/target/s63/` (`s2.sh` the launcher, `paired.py` the tables); the teachers' chains are
Teach61's `~/git/triforce-teach61/target/t61/chains/t61-tb-*`.

### 1. The preflight, and everything recorded again

- **The card** (training-preflight.md, stage 2): `training_inputs.py --run` for each of the fourteen (job #3470,
  `target/s63/preflight/inputs-*.md`): all `hitnet 768`, tokens `type/features/rel/threat/chase/shooter/wizzrobe`,
  final checkpoint healthy. Thirteen trained on the `chain_hp` table of 2026-11-20 (older than the walk, M22: known);
  `gen2-boss-digdogger/t61g-s1` alone on the refit one. The record's dry-runs (#3471 resets, #3475 rooms, #3483 the
  correction's): 34 keys each, every one resolved, every teacher judged healthy, none refused.
- **Nothing of Stage60's recordings is reused.** Two reasons. (a) The arrivals moved for keys whose teacher did not
  change: in the 18 scopes, Stage60's `gen2-teachers` against `gen2-teachers-b`, the share of room entries at half
  the containers or less went trap-room 26% → 10%, equipment-room 16% → 9%, boss-aquamentus 26% → 19%, wallmaster
  23% → 16%, pols-voice 25% → 19%, darknut 11% → 7% (and boss-gleeok 59% → 16%, like-like 30% → 8%); only the
  overworld keys are unchanged. So the every-room harvest and the `rooms` recording were redone for every key. (b)
  gen31's refit `chain_hp` table and task files change the reset draws of unchanged keys too (28 doors draw from the
  table), so the `resets` recording was redone for all 34 keys, not the five teachers' twelve: 13 minutes.
- The harvest (#3472, 36 min): 18 scopes × 120 runs, seeds 400000-400119, 51,717 room entries. `data/teach` (resets,
  #3473, 13 min) and `data/teach-rooms` (#3476, 24 min): 34 keys × 20,480 rows each, 1,392,640 rows.
- The tiers, `gen2-teachers-b` against Stage60's `gen2-teachers` (#3474): cheap +0.7 ± 0.2 points of success, rooms
  +1.0 ± 0.2, hearts lost -0.06 and -0.09; one losing row, gibdo 5_65w -10.0 ± 3.9.

### 2. The imitation: `gen2-one/im768`

`cache1` and the pass as planned (#3477, 9 minutes; 20 epochs, lr 1e-3, value 0.02, the network from `groups.yaml`):
1,253,376 train rows, 139,264 held out; held-out KL 0.229 after the first epoch → 0.0266 after the twentieth, joint
top-1 0.936 (gen1's im768: 0.0238). A supervised pass has no steps-a-second normal: 22 s an epoch (57,000 rows/s).

Tiers against the teachers (#3482): cheap +0.0 ± 0.2, rooms -0.4 ± 0.3; losing rows boss-digdogger (cheap) -6.1 ±
2.8, darknut 5_37s -11.7 ± 5.4, wizzrobe 6_2ce -10.0 ± 4.6. Chains (#3478-#3480; seeds 1000-1299, paired):

| dungeon | from | teachers | im768 | difference | frames im768 / teachers (median of wins) | where im768's runs end (of 300) |
|---|---|---:|---:|---:|---|---|
| D3 | start | 82.3% | 82.7% | +0.3 ± 3.1 | 10,744 / 10,642 | 3x4d 39 |
| D3 | entrance | 83.3% | 77.0% | -6.3 ± 3.3 | 9,359 / 9,341 | 3x4d 52, 3x4c 6 |
| D4 | D3's triforce | 95.0% | 90.7% | **-4.3 ± 2.0** | 13,009 / 13,045 | 4x13 25 |
| D4 | entrance | 94.7% | 95.3% | +0.7 ± 1.8 | 11,452 / 11,445 | 4x13 14 |
| D1 | D4's triforce | 99.3% | 99.3% | +0.0 ± 0.7 | 10,047 / 10,085 | |
| D1 | entrance | 100.0% | 100.0% | +0.0 ± 0.0 | 8,071 / 8,071 | |
| D2 | D1's triforce | 100.0% | 100.0% | +0.0 ± 0.0 | 9,844 / 9,866 | |
| D2 | entrance | 100.0% | 100.0% | +0.0 ± 0.0 | 5,790 / 5,800 | |
| D5 | D2's triforce | 94.7% | 90.7% | -4.0 ± 2.2 | 17,558 / 17,499 | 5x24 6, 5x05 5, 5x65 4 |
| D5 | entrance | 96.7% | 91.0% | **-5.7 ± 1.9** | 12,990 / 13,049 | 5x24 10, 5x65 8 |
| D7 | D5's triforce | 83.3% | 77.3% | -6.0 ± 3.1 | 20,016 / 19,782 | 7x1c 22, 7x1b 17, 7x2a 15 |
| D7 | entrance | 93.0% | 91.3% | -1.7 ± 2.2 | 13,975 / 14,073 | 7x1c 9, 7x0d 5 |
| D6 | D7's triforce | 79.0% | 72.3% | **-6.7 ± 3.3** | 14,552 / 14,592 | 6x3a 38, 6x2c 20, 6x38 9, 0x3e 8 |
| D6 | entrance | 87.7% | 84.7% | -3.0 ± 2.7 | 9,048 / 9,034 | 6x3a 22, 6x2c 18 |
| D8 | D6's triforce | 99.7% | 99.7% | +0.0 ± 0.5 | 9,045 / 9,028 | |
| D8 | entrance | 100.0% | 99.7% | -0.3 ± 0.3 | 6,657 / 6,562 | |
| D9 | D8's triforce | 65.0% | 58.7% | -6.3 ± 3.8 | 27,569 / 27,450 | 9x42 34, 9x52 24, 9x10 22, 9x30 13 |
| D9 | entrance | 80.7% | 70.3% | **-10.3 ± 3.6** | 22,623 / 22,656 | 9x42 40, 9x52 15, 9x10 10 |
| whole route | start | 23.7% | 18.7% | -5.0 ± 3.4 | 132,527 / 131,874 | 3x4d 39, 7x1c 25, 6x3a 21, 7x1b 15 |

The copy is as fast as the teachers and behind them on success: four scopes beyond two standard errors (bold) and
four more at 1.7-1.9, where gen1's im768 had one. Over the 19 files its extra ends against the teachers are in
6x2c (48 against 21), 9x42 Ganon (84 / 61), 7x1c (56 / 39), 6x3a (81 / 64), 9x10 (39 / 27), 5x65 (17 / 6). The
whole route: 56 of 300, best 127,393 frames, 36 within 133,419 (the teachers 71, 127,432, 50). Against gen1's im768
on the same seeds (another walk, so the states differ): D3 +10.3 / +3.3, D4 +9.3 / +9.7, D5 +10.0 / +4.3, D7 -4.3 /
+9.0, D6 -3.3 / -3.3, D9 +22.0 / +14.0, the route +8.7 ± 2.7.

### 3. The correction round: `gen2-one/c1-768`

im768's every-room harvest (#3481, 25 min: 51,452 room entries), then `--student gen2-one/im768 --sources resets
rooms` (#3484, 33 min: 34 keys × 2 sources, 1,392,640 rows the student played and the fourteen teachers labelled),
`cache2` of the three data dirs (2,785,280 rows) and 5 epochs at lr 3e-4 from im768 (#3485, 7 minutes; 44 s an
epoch). Held-out KL (now with the student's own rows) 0.0288 after the first epoch → 0.0236, joint top-1 0.939
(gen1's c1-768: 0.0267 → 0.0221, 0.943).

Tiers (#3489): against the teachers cheap +0.1 ± 0.2, rooms +0.1 ± 0.3, no losing row on either; against im768
cheap +0.1 ± 0.1, rooms +0.5 ± 0.2, no losing row. Chains (#3486-#3488), paired:

| dungeon | from | teachers | im768 | c1-768 | c1 − im768 | c1 − teachers | frames c1 / teachers | where c1's runs end (of 300) |
|---|---|---:|---:|---:|---:|---:|---|---|
| D3 | start | 82.3% | 82.7% | 80.7% | -2.0 ± 3.3 | -1.7 ± 3.0 | 10,728 / 10,642 | 3x4d 41, 3x4c 6 |
| D3 | entrance | 83.3% | 77.0% | 81.0% | +4.0 ± 3.3 | -2.3 ± 3.2 | 9,353 / 9,341 | 3x4d 43, 3x4c 6 |
| D4 | D3's triforce | 95.0% | 90.7% | 93.3% | +2.7 ± 2.1 | -1.7 ± 2.0 | 13,096 / 13,045 | 4x13 17 |
| D4 | entrance | 94.7% | 95.3% | 91.0% | -4.3 ± 2.1 | -3.7 ± 2.0 | 11,561 / 11,445 | 4x13 25 |
| D1 | D4's triforce | 99.3% | 99.3% | 99.0% | -0.3 ± 0.7 | -0.3 ± 0.7 | 10,063 / 10,085 | |
| D1 | entrance | 100.0% | 100.0% | 100.0% | +0.0 ± 0.0 | +0.0 ± 0.0 | 8,083 / 8,071 | |
| D2 | D1's triforce | 100.0% | 100.0% | 100.0% | +0.0 ± 0.0 | +0.0 ± 0.0 | 9,859 / 9,866 | |
| D2 | entrance | 100.0% | 100.0% | 100.0% | +0.0 ± 0.0 | +0.0 ± 0.0 | 5,748 / 5,800 | |
| D5 | D2's triforce | 94.7% | 90.7% | 92.3% | +1.7 ± 2.1 | -2.3 ± 2.0 | 17,520 / 17,499 | 5x24 9, 5x37 5 |
| D5 | entrance | 96.7% | 91.0% | 94.0% | +3.0 ± 2.2 | -2.7 ± 1.7 | 12,985 / 13,049 | 5x65 5, 5x37 5, 5x24 5 |
| D7 | D5's triforce | 83.3% | 77.3% | 83.0% | +5.7 ± 3.0 | -0.3 ± 3.1 | 19,750 / 19,782 | 7x1c 18, 7x2a 9, 7x1b 7 |
| D7 | entrance | 93.0% | 91.3% | 95.0% | +3.7 ± 2.0 | +2.0 ± 1.9 | 14,094 / 14,073 | 7x0d 7 |
| D6 | D7's triforce | 79.0% | 72.3% | 76.3% | +4.0 ± 3.4 | -2.7 ± 3.2 | 14,452 / 14,592 | 6x2c 22, 0x3e 16, 6x3a 16 |
| D6 | entrance | 87.7% | 84.7% | 85.3% | +0.7 ± 2.9 | -2.3 ± 2.8 | 9,078 / 9,034 | 6x3a 24, 6x2c 9 |
| D8 | D6's triforce | 99.7% | 99.7% | 98.3% | -1.3 ± 0.8 | -1.3 ± 0.8 | 9,054 / 9,028 | 8x3e 3 |
| D8 | entrance | 100.0% | 99.7% | 99.7% | +0.0 ± 0.5 | -0.3 ± 0.3 | 6,590 / 6,562 | |
| D9 | D8's triforce | 65.0% | 58.7% | 58.3% | -0.3 ± 3.9 | -6.7 ± 3.9 | 27,291 / 27,450 | 9x42 25, 9x52 25, 9x10 20, 9x30 16 |
| D9 | entrance | 80.7% | 70.3% | 76.3% | +6.0 ± 3.5 | -4.3 ± 3.3 | 22,522 / 22,656 | 9x42 21, 9x52 15, 9x10 11 |
| whole route | start | 23.7% | 18.7% | 20.7% | +2.0 ± 3.3 | -3.0 ± 3.4 | 131,955 / 131,874 | 3x4d 41, 7x1c 23, 6x3a 14, 9x42 12 |

**The whole route: 62 of 300 end the game (20.7%)**, best 126,312 frames (35:01.7), 48 within 133,419 (the teachers
71 wins, best 127,432, 50 within). Every scope is now within two standard errors of the teachers, and no tier row
loses; but the sign is the same nearly everywhere (15 of the 16 files that differ are below the teachers, by 2.1
points on average), so the copy is a little under its teachers, not level. The round took back im768's worst rooms
(ends over the 19 files, im768 → c1: 6x3a 81 → 54, 9x42 84 → 58, 7x1b 36 → 17, 7x1c 56 → 44, 7x2a 32 → 20) and
left 6x2c (48 → 43, the teachers 21). What c1 has over the teachers' ends: 6x2c +22, 3x4c +14 (18 / 4), 4x13 +12
(51 / 39), 3x5b +10 (10 / 0), 0x3e +10 (the leg to Dungeon 6: 16 `bounce-limit` ends of ow-zora against the
teachers' 8), 5x37 +8.

**Against 2.0.1.0's c1-768 at the same stage** (Stage52's files, the same seeds, the old walk): D3 +7.7 ± 3.3 /
+5.7 ± 3.3, D4 +13.3 ± 2.6 / +5.7 ± 2.5, D5 +11.3 ± 2.7 / +8.0 ± 2.5, D7 -0.7 ± 3.1 / +13.3 ± 2.6, D6 +2.3 ± 3.4 /
-3.7 ± 2.6, D8 level, D9 +17.0 ± 4.0 / +23.7 ± 3.8, D1 and D2 level; the whole route 20.7% against 15.3% (+5.3 ±
3.0), a win's median 131,955 frames against 137,302.

**Against 2.0.1.2's official files** (`~/triforce-shared/replays/2.0.1.2/1000/chains/`: 1000 runs, seeds 0-999,
the old walk; the same 18 scopes by start and end step; unpaired, c1's 300 runs):

| dungeon | from | 2.0.1.2 | c1-768 | difference | frames c1 / 2.0.1.2 (median of wins) |
|---|---|---:|---:|---:|---|
| D3 | start | 86.8% | 80.7% | -6.1 ± 2.5 | 10,728 / 10,958 |
| D3 | entrance | 87.9% | 81.0% | -6.9 ± 2.5 | 9,353 / 9,672 |
| D4 | D3's triforce | 80.7% | 93.3% | +12.6 ± 1.9 | 13,096 / 13,498 |
| D4 | entrance | 87.4% | 91.0% | +3.6 ± 2.0 | 11,561 / 12,091 |
| D1 | D4's triforce | 99.5% | 99.0% | -0.5 ± 0.6 | 10,063 / 10,797 |
| D1 | entrance | 100.0% | 100.0% | +0.0 | 8,083 / 8,787 |
| D2 | D1's triforce | 99.8% | 100.0% | +0.2 ± 0.1 | 9,859 / 10,452 |
| D2 | entrance | 99.8% | 100.0% | +0.2 ± 0.1 | 5,748 / 6,126 |
| D5 | D2's triforce | 81.5% | 92.3% | +10.8 ± 2.0 | 17,520 / 18,183 |
| D5 | entrance | 86.8% | 94.0% | +7.2 ± 1.7 | 12,985 / 13,190 |
| D7 | D5's triforce | 76.7% | 83.0% | +6.3 ± 2.5 | 19,750 / 19,320 |
| D7 | entrance | 81.7% | 95.0% | +13.3 ± 1.8 | 14,094 / 13,560 |
| D6 | D7's triforce | 78.2% | 76.3% | -1.9 ± 2.8 | 14,452 / 14,888 |
| D6 | entrance | 91.2% | 85.3% | -5.9 ± 2.2 | 9,078 / 9,125 |
| D8 | D6's triforce | 99.5% | 98.3% | -1.2 ± 0.8 | 9,054 / 9,090 |
| D8 | entrance | 99.9% | 99.7% | -0.2 ± 0.3 | 6,590 / 6,638 |
| D9 | D8's triforce | 61.9% | 58.3% | -3.6 ± 3.2 | 27,291 / 28,129 |
| D9 | entrance | 69.7% | 76.3% | +6.6 ± 2.9 | 22,522 / 23,397 |

The whole route is not the same scope: 2.0.1.2's official file starts at power on (22.2% of 1000), c1's at the
`start` state (20.7% of 300). Before any PPO, c1-768 is ahead of 2.0.1.2 on D4, D5 and D7 from both starts and D9
from its entrance, behind on D3 (2.0.1.2 is two PPO arms on Dungeon 3 and 9 past its own c1) and on D6 from its
entrance (6x3a, 6x2c). Dungeon 7 takes 430-530 frames longer than 2.0.1.x's; every other dungeon is as fast or
faster.

**Stopped here** (the lead's instruction): no PPO arm, no official 1000-run chains. For the PPO stage: `cache2` is
`target/s63/data/cache2`, im768's every-room harvest `target/s63/harvest-im768` (HARVEST_OTHER), the team
`gen2-teachers-b`. The rooms the copy still loses to its teachers (6x2c, 3x4c, 4x13, 3x5b) and the teachers' own
(3x4d 41 of the route's ends, 7x1c 23, 6x3a, 9x42, 9x52) are the candidates.


## The PPO stage: the run (Ppo64, from Dec 3)

anthropic/claude-fable-5-2 (Ppo64). Everything runs from the frozen `triforce-gen31` (r41-int 173bb44d) through
main's wrapper; files under `~/git/triforce-ppo64/target/p64/` (`P=` below): `measure_1k.sh` (the official
measurement's 19 chains of a network; `RUNS=300` for a screen), `harvest.sh`, `ppo_tasks.py`, `train_arm.sh`,
`card.sh`, `official.py`, `rooms.py`, `byhearts.py`.

### 1. The baseline: c1-768's official measurement

`triforce.land.measurement_chains`, as 2.0.1.2's was made (`~/triforce-shared/replays/2.0.1.2/1000/`): 18 scopes
from their states to the next checkpoint and the whole game from console power on (`route-po`), 1000 runs each,
seeds 0-999, `--act model --clips on`, every run's replay; one job a scope (#3492-#3510), in the store's layout under
`$P/base-1k/` (`chains/<scope>.jsonl`, `<scope>/` replays; 6.2 GB). `python3 official.py base-1k/chains
~/triforce-shared/replays/2.0.1.2/1000/chains`:

| dungeon | from | 2.0.1.2 | c1-768 | difference | frames of a win c1 / 2.0.1.2 (median) | hearts lost a visit c1 / 2.0.1.2 | the start c1 / 2.0.1.2 | where c1's runs end | where 2.0.1.2's end |
|---|---|---:|---:|---:|---|---|---|---|---|
| D3 | start state | 86.8% | 81.3% | -5.5 ± 1.6 | 10,663 / 10,958 | 0.054 / 0.060 | 3/3♥ 0b 0k / the same | 3x4d 159, 3x69 6, 3x5c 6, 3x5b 6 | 3x4d 80, 3x69 22, 3x59 14, 3x4c 7 |
| D3 | entrance | 87.9% | 81.1% | -6.8 ± 1.6 | 9,383 / 9,672 | 0.075 / 0.076 | 3/3♥ 0b 0k / the same | 3x4d 143, 3x4c 18, 3x5b 10, 3x69 7 | 3x4d 76, 3x69 22, 3x59 10, 3x4c 7 |
| D4 | D3 triforce | 80.7% | 94.2% | +13.5 ± 1.5 | 13,023 / 13,498 | 0.051 / 0.076 | 4/4♥ 1b 1k / 4/4♥ 3b 1k | 4x13 53, 4x60 3 | 4x13 172, 4x12 8, 4x60 4, 4x32 4 |
| D4 | entrance | 87.4% | 94.7% | +7.3 ± 1.3 | 11,433 / 12,091 | 0.058 / 0.074 | 4/4♥ 1b 1k / 4/4♥ 3b 1k | 4x13 47 | 4x13 119, 4x12 4 |
| D1 | D4 triforce | 99.5% | 99.4% | -0.1 ± 0.3 | 10,046 / 10,797 | 0.059 / 0.059 | 5/5♥ 0b 2k / 5/5♥ 1b 2k | 1x35 6 | 1x35 3 |
| D1 | entrance | 100.0% | 100.0% | 0.0 | 8,083 / 8,787 | 0.045 / 0.064 | 5/5♥ 0b 2k / 5/5♥ 1b 2k | | |
| D2 | D1 triforce | 99.8% | 100.0% | +0.2 ± 0.1 | 9,857 / 10,452 | 0.061 / 0.108 | 6/6♥ 0b 2k / 6/6♥ 4b 2k | | |
| D2 | entrance | 99.8% | 99.9% | +0.1 ± 0.2 | 5,801 / 6,126 | 0.081 / 0.124 | 7/7♥ 0b 2k / 7/7♥ 3b 2k | | |
| D5 | D2 triforce | 81.5% | 92.7% | +11.2 ± 1.5 | 17,504 / 18,183 | 0.105 / 0.138 | 8/8♥ 8b 5k / 8/8♥ 5b 4k | 5x24 26, 5x65 19, 5x37 12, 5x05 6 | 5x24 99, 5x05 16, 5x47 15, 5x25 11 |
| D5 | entrance | 86.8% | 94.9% | +8.1 ± 1.3 | 12,994 / 13,190 | 0.152 / 0.194 | 8/8♥ 8b 5k / the same | 5x65 16, 5x24 15, 5x37 10, 5x05 6 | 5x24 80, 5x25 12, 5x27 10, 5x65 8 |
| D7 | D5 triforce | 76.7% | 81.3% | +4.6 ± 1.8 | 19,971 / 19,320 | 0.222 / 0.229 | 9/9♥ 8b 4k / 9/9♥ 8b 3k | 7x1c 56, 7x1b 35, 7x2a 32, 0x55 19 | 7x1b 81, 7x1c 46, 7x0d 27, 7x2a 22 |
| D7 | entrance | 81.7% | 93.4% | +11.7 ± 1.5 | 14,098 / 13,560 | 0.285 / 0.377 | 9/9♥ 8b 4k / 9/9♥ 2b 4k | 7x1c 27, 7x2a 18, 7x0d 7, 7x29 6 | 7x1c 73, 7x1b 37, 7x2a 24, 7x0d 19 |
| D6 | D7 triforce | 78.2% | 76.5% | -1.7 ± 1.9 | 14,583 / 14,888 | 0.245 / 0.238 | 10/10♥ 6b 1k / 10/10♥ 2b 0k | 6x3a 81, 6x2c 53, 0x3e 33, 6x38 24 | 6x3a 78, 6x38 42, 0x3f 33, 0x5f 20 |
| D6 | entrance | 91.2% | 85.6% | -5.6 ± 1.4 | 9,044 / 9,125 | 0.490 / 0.419 | 12/12♥ 6b 1k / 12/12♥ 7b 1k | 6x3a 66, 6x2c 45, 6x29 15, 6x38 12 | 6x3a 49, 6x29 12, 6x38 12, 6x2c 9 |
| D8 | D6 triforce | 99.5% | 99.3% | -0.2 ± 0.3 | 9,068 / 9,090 | 0.284 / 0.279 | 13/13♥ 7b 2k / 13/13♥ 6b 2k | 8x3e 6 | 8x3e 3 |
| D8 | entrance | 99.9% | 99.3% | -0.6 ± 0.3 | 6,610 / 6,638 | 0.357 / 0.337 | 13/13♥ 7b 2k / 13/13♥ 6b 2k | 8x3e 4, 8x4c 2 | |
| D9 | D8 triforce | 61.9% | 60.3% | -1.6 ± 2.2 | 27,499 / 28,129 | 0.288 / 0.278 | 14/14♥ 7b 2k / the same | 9x52 89, 9x42 89, 9x10 60, 9x30 44 | 9x10 102, 9x52 89, 9x42 36, 9x30 31 |
| D9 | entrance | 69.7% | 75.2% | +5.5 ± 2.0 | 22,553 / 23,397 | 0.347 / 0.356 | 15/15♥ 6b 2k / 15/15♥ 5b 2k | 9x42 83, 9x52 53, 9x10 32, 9x30 24 | 9x52 104, 9x10 61, 9x42 39, 9x30 20 |
| **whole game** | power on | **22.2%** | **22.4%** | +0.2 ± 1.8 (paired) | 132,439 / 135,365 | 0.141 / 0.145 | power on, both | 3x4d 151, 7x1c 82, 4x13 43, 7x1b 43 | 4x13 163, 5x24 79, 3x4d 70, 9x10 39 |

**Where the starts match and where the walk differs.** Only the whole game is the same start (console power on, the
name LINK, seeds 0-999), so only it is paired by seed. Every one of the 17 saved states is another file than
2.0.1.2's (Walk58's re-walk; all 17 hashes differ between gen25 and gen31), so the 18 scopes are compared as two
rates with their own standard errors. The hearts are the same at every start; the bag and the keys are not (the
"start" column: Dungeon 4 with 1 bomb for 3, Dungeons 1 and 2 with none for 1-4, the leg to Dungeon 5 with 8 bombs and
5 keys for 5 and 4, Dungeon 7's entrance with 8 bombs for 2, the leg to Dungeon 6 with 6 bombs and a key for 2 and
none). The code differs too: gen31 (action schema 4, observation 11, cheated items on demand, the bomb budgets)
against gen25 (e5a97227).

**The whole game: 224 of 1000 (2.0.1.2: 222), before any PPO.** Speed (`speed.py`): the median win 132,439 frames
(36:43.7) against 135,365 (37:32.4); **154 wins inside the north star of 37:00 against 41**; the fastest win
35:18.927 (seed 980, 2 cheated items) against 35:32.305; the fastest with nothing cheated 36:11.225 (seed 559)
against 36:47.349; zero-cheat wins 3 against 8. Through the route (`through.py`: passed / reached; passed = entered
the next dungeon, so a row holds the leg after it):

| | D3 | D4 | D1 | D2 | D5 | D7 | D6 | D8 | D9 | games |
|---|---|---|---|---|---|---|---|---|---|---:|
| c1-768 | 814 / 1000 (81.4%) | 766 / 814 (94.1%) | 756 / 766 | 754 / 756 | 685 / 754 (90.8%) | 464 / 685 (67.7%) | 370 / 464 (79.7%) | 367 / 370 | 224 / 367 (61.0%) | 224 |
| 2.0.1.2 | 877 / 1000 (87.7%) | 703 / 877 (80.2%) | 699 / 703 | 698 / 699 | 564 / 698 (80.8%) | 434 / 564 (77.0%) | 367 / 434 (84.6%) | 364 / 367 | 222 / 364 (61.0%) | 222 |

c1-768 is ahead in Dungeons 4 and 5 (Gleeok 43 ends for 163, Digdogger's 5x24 26 for 79) and behind in Dungeon 3
(Manhandla 151 for 70), Dungeon 7 (67.7% for 77.0%: 7x1c 82 for 33, 7x1b 43 for 30, 7x2a 35 for 17) and Dungeon 6
(6x2c 35 for 2, 6x3a 39 for 29, the leg's 0x3e 16 for 3); Dungeon 9 is level (9x42 28 for 13, 9x30 22 for 10; 9x10
18 for 39, 9x52 25 for 37). **Dungeon 7 costs the whole game far more than its scope from the saved state shows**
(81.3% from Dungeon 5's triforce at 9 full hearts): real runs bring fewer hearts to 7x1c.

**The rooms, a visit** (ends / visits; `rooms.py`, `byhearts.py`; the teachers are `gen2-teachers-b`'s 300 runs on
seeds 1000-1299, Teach61's `t61-tb-*`; 2.0.1.2's keys there were freed by its PPO arms or copied from gen1's
teachers):

| room (key) | scope | c1-768 | its teachers | 2.0.1.2 | hearts lost a visit c1 / teachers / 2.0.1.2 | reading |
|---|---|---:|---:|---:|---|---|
| 9x42 (ganon) | whole game | 28 / 252 (11.1%) | 9 / 80 (11.2%) | 13 / 235 (5.5%) | 1.02 / 1.02 / 0.57 | **the teacher is the loss**: arriving at 1-1.5 hearts c1 passes 24 of 37, the teachers 10 of 14, 2.0.1.2 (Ganon freed) 21 of 29; from D8's triforce 46 of 76 against 83 of 103 |
| | D8 triforce | 89 / 692 (12.9%) | 36 / 231 (15.6%) | 36 / 655 (5.5%) | 1.12 / 1.16 / 0.52 | |
| 9x52 (patra) | D8 triforce | 89 / 782 (11.4%) | 18 / 249 (7.2%) | 89 / 744 (12.0%) | 1.37 / 1.48 / 1.61 | the copy is under its teacher; the teacher above 2.0.1.2's freed Patra: hold |
| 9x30 (wizzrobe) | D8 triforce | 44 / 851 (5.2%) | 8 / 264 (3.0%) | 31 / 806 (3.8%) | 1.24 / 1.17 / 0.86 | the copy's loss: hold |
| 9x10 (wizzrobe) | D8 triforce | 60 / 1843 (3.3%) | 18 / 557 (3.2%) | 102 / 1835 (5.6%) | 1.12 / 1.12 / 1.33 | level with the teacher, above 2.0.1.2's freed Wizzrobe: hold |
| 6x2c (wizzrobe) | D7 triforce | 53 / 818 (6.5%) | 6 / 243 (2.5%) | 15 / 800 (1.9%) | 0.92 / 0.88 / 0.60 | **the copy's loss** (whole game 35 / 405 against the teachers' 6 / 125): hold |
| 6x3a (wizzrobe) | D7 triforce | 81 / 902 (9.0%) | 31 / 274 (11.3%) | 78 / 880 (8.9%) | 2.63 / 2.66 / 2.16 | the teacher's level and 2.0.1.2's: hold |
| 7x1c (boss-digdogger) | whole game | 82 / 634 (12.9%) | 20 / 188 (10.6%) | 33 / 544 (6.1%) | 2.59 / 2.69 / 1.38 | the teacher's level; the teacher loses twice the hearts of gen1's copy and takes 600 frames longer (1,807 / 1,787 / 1,196); freed, gen1's collapsed (arm 10): hold first |
| 7x1b (goriya) | whole game | 43 / 678 (6.3%) | 14 / 202 (6.9%) | 30 / 584 (5.1%) | 1.38 / 1.48 / 1.45 | the teacher's level: hold |
| 7x2a (boss-aquamentus) | whole game | 35 / 586 (6.0%) | 12 / 182 (6.6%) | 17 / 482 (3.5%) | 0.02 / 0.02 / 0.04 | 30 of the 35 `stuck` (Link leaves back into 7x29 five times, or 2,000 steps), all of them arriving at 1.5 hearts or less (73 of 108 passed; every visit at 2 or more passes): 7x1c's hearts |
| 3x4d (boss-manhandla) | whole game | 151 / 965 (15.6%) | 50 / 297 (16.8%) | 70 / 947 (7.4%) | 0.37 / 0.41 / 0.19 | **the teacher is the loss**: at 3 full hearts c1 passes 460 of 508, the teachers 133 of 148, 2.0.1.2 (Manhandla freed by arm 7) 364 of 370 |
| 4x13 (boss-gleeok) | D3 triforce | 53 / 995 (5.3%) | 9 / 294 (3.1%) | 172 / 979 (17.6%) | 0.30 / 0.28 / 0.52 | the copy a little under its teacher: hold |
| 0x3e (ow-zora) | D7 triforce | 33 / 100 | 8 / 25 | 3 / 13 | | a room off the route beside 0x3f's dock; c1 enters it twice as often as the teachers (49 of their 300 seeds against 25), a third of the entries end `bounce-limit` |

### 2. The plan of arms (sent to the lead Dec 3; no training before the go)

The common recipe is round40 §7c's arm 14 as written under "The PPO stage" above, with `--team gen2-teachers-b`,
`--rehearse` Stage63's `cache2` ×3, critic 0.05, 100 iterations, teacher weight 1.0 held for the run, two seeds
(`--seed 1`, `--seed 2`). One difference from that plan, by the lead's rule: **every trained key's harvested starts
(0.67) are the own every-room arrivals of the network being trained, on every level** (`harvest.sh`: the 18 scopes,
300 runs each, seeds 400000+), not im768's on the other levels. c1-768's: `$P/harvest-c1` (#3511, #3512; 129,027
arrivals at 274 doors, all 34 keys). An arm that starts from an earlier arm's seed gets that network's fresh harvest
and its tasks and card again.

The owner's order, late dungeons first. A run saved in Dungeon 9 is a game; one saved in Dungeon 3 is 0.28 of a game
(224 of 814), which is why the largest count of ends (3x4d) is not first.

- **Arm 1, Dungeon 9 (and the Wizzrobes' Dungeon 6 with it)**: the eight keys that play Dungeon 9 (equipment-room,
  ganon, lanmola, like-like, patra, stalfos-keese-gel, wizzrobe, zol), each on every room it plays (the Wizzrobe key
  plays all of Dungeon 6's losing rooms, 6x2c, 6x3a, 6x38, 6x29, so no separate Dungeon 6 arm is planned before this
  one is read). **Ganon free** (`--teacher-weight ganon@d3first=0`): its teacher is the loss (the table: 11-13% of
  visits end at 9x42 for the copy and the teacher alike against 5.5% for 2.0.1.2's freed Ganon, 1.0-1.2 hearts lost
  against 0.5-0.6; the teacher's seed starts draw 8.5 hearts on average and 25% full where the route brings 4.7 and
  never full: the card). **The other seven held**: Patra and the Wizzrobes are the copy's losses or level with
  2.0.1.2's freed keys, and a freed Wizzrobe was a coin flip in 2.0.1.x (arms 10, 11). Target: D9 from D8's triforce
  and from its entrance; D6 from both starts is expected up and may not drop.
- **Arm 2, Dungeon 7**: boss-aquamentus, boss-digdogger, dodongo-crossing, equipment-room, goriya, wallmaster, **all
  held** (arm 14's recipe, which gained on both seeds with gen1's teachers); every key Arm 1 freed and gained with
  (Ganon) carried as a free family on a fresh task. Target: D7 from D5's triforce, and D7 in the whole game (464 of
  685). The copy is at its teachers' level here, so the gain has to come from training on the hearts the route
  brings; if 7x1c does not move, "Digdogger free" is the one-change follow-up (the teacher loses 2.6 hearts a visit).
- **Arm 3, Dungeon 3**: boss-manhandla, darknut, equipment-room, stalfos-keese-gel, trap-room, zol; **Manhandla
  free** (its teacher is the loss, the table; 2.0.1.x's arm 7 freed it and gained 11 points), the rest held (3x4c's
  trap-room is the copy's loss: 18 ends from the entrance against the teachers' 2 of 300); earlier freed keys
  carried. Target: D3 from the start state and its entrance.
- **Arm 4**: chosen from what the three leave: Dungeon 6 again if 6x2c stays (the Wizzrobes at twice the share, held),
  Digdogger free (above), or Dungeon 4 held (4x13: the copy 5.3% of visits against its teacher's 3.1%).

**Judging an arm.** Each seed on seeds 0-299 of all 18 scopes and the whole game from power on (`RUNS=300
measure_1k.sh`), paired by seed with the baseline's files (the same code and states); hearts lost a visit and frames
of a win beside the rates. The bar: the target scopes up beyond two standard errors on both seeds (or beyond noise
on 1000 runs of the target for the better seed where 300 leave it open), no other scope below minus two, no late
collapse in `lab.health`. The better seed of an arm that clears it gets its harvest and becomes the next arm's
start; the final network gets the full 1000-run measurement.

**Arm 1's command** (`$P/tasks/a1-d9-s1.cmd`; seed 2 the same with `--seed 2`, `--run-id a1-d9-s2`; `T=$P/tasks/a1-d9`,
`R=~/triforce-shared/runs`; each `T/<key>.yaml` is `extends: <gen31>/specialists/d3first/<key>.yaml`,
`harvested_states: T/harvested/<key>`, `harvested_fraction: 0.67`):

```
.venv/bin/python -m triforce.lab.train --name gen2-one --run-id a1-d9-s1 --team gen2-teachers-b \
  --load gen2-one/c1-768 --state-route d3first --aux hit=hit:0.5 --try-others 4:0.25 \
  --rehearse ~/git/triforce-stage63/target/s63/data/cache2 --rehearse-coeff 3 --iterations 100 --parallel 20 \
  --steps-per-update 16384 --no-task-demos --checkpoint-every 10 --teacher-coeff 1.0 --teacher-hold 100 \
  --teacher-fade 0 --no-curriculum --vf-coeff 0.05 --seed 1 \
  --families equipment-room@d3first=T/equipment-room.yaml ganon@d3first=T/ganon.yaml lanmola@d3first=T/lanmola.yaml \
    like-like@d3first=T/like-like.yaml patra@d3first=T/patra.yaml stalfos-keese-gel@d3first=T/stalfos-keese-gel.yaml \
    wizzrobe@d3first=T/wizzrobe.yaml zol@d3first=T/zol.yaml \
  --teacher equipment-room@d3first=R/gen2-rooms/s1/ckpt.pt ganon@d3first=R/gen2-ganon/s1/ckpt.pt \
    lanmola@d3first=R/gen2-others/s1-c1/ckpt.pt like-like@d3first=R/gen2-walkers/t61b-s1/ckpt.pt \
    patra@d3first=R/gen2-others/s1-c1/ckpt.pt stalfos-keese-gel@d3first=R/gen2-walkers/t61b-s1/ckpt.pt \
    wizzrobe@d3first=R/gen2-wizzrobe/s2/ckpt.pt zol@d3first=R/gen2-walkers/t61b-s1/ckpt.pt \
  --teacher-weight ganon@d3first=0 \
  --rehearse-keys boss-aquamentus boss-digdogger boss-dodongo boss-gleeok boss-gohma boss-manhandla d2-rope darknut \
    dodongo-crossing gibdo goriya moldorm ow-boulder ow-ghini ow-leever ow-lynel ow-moblin ow-octorok ow-peahat \
    ow-start ow-tektite ow-zora pols-voice trap-room vire wallmaster      # each `@d3first`: cache2's 34 minus the 8
```

Arms 2 and 3 from c1-768 would be `$P/tasks/a2-d7.args` (six families, none free, 28 keys rehearsed) and
`a3-d3.args` (six families, Manhandla at weight 0, 28 rehearsed); started from an earlier arm they are made again
from its harvest, with its freed keys added to `--families` at weight 0 and so left out of `--rehearse-keys`.

**The preflight card** (`card.sh`; `$P/preflight/a1-d9-plays.md`, `-starts.md`, and the same for `a2-d7`, `a3-d3`;
jobs #3514-#3521):

- P7, `training_inputs.py --plays` with each overlay: every key starts in every room the route plays it in
  ("played, never a start": none, all three arms). Arm 1: equipment-room 16 caves, 18 seed states, 10,240 harvested
  (4,409 in Dungeon 9); ganon 9x32 and 9x42, 2 seed, 870; lanmola 9x55, 598; like-like 7 rooms, 4,467; patra 4 rooms,
  3,982; stalfos-keese-gel 20 rooms, 12,966; wizzrobe 15 rooms, 10,752 (3,377 in Dungeon 6); zol 10 rooms, 5,509. No
  earlier arm, so no freed key to keep out of the rehearsal; all fourteen teachers healthy (Stage63's card); Ganon,
  free, is a family and so not rehearsed.
- P1, `training_starts.py report --preset 2.0.2.0 --train new=tree:. --arrivals own=$P/chains/harvest-c1-*.jsonl`:
  the look rows are the seed starts' (a third of an arm's resets; two thirds are the own arrivals themselves), all
  inherited from the teachers' tasks and known (P1's list of Dec 2). Arm 1's 16: staged kills where every arrival
  meets the room full (wizzrobe 6_38s, 6_3aw, 9_05e, 9_10s; like-like 9_14c); `chain_hp` draws 1.1-1.7 hearts from
  the own arrivals (patra 9_16w, 9_27w below them, 9_27n, 9_16s above; wizzrobe 9_17s below, 9_17n above; like-like
  4_32w below); Dungeon 4's 4_01s, 4_21s and the 4_60 cave, where the old teachers' arrivals were lower than the
  draw (not c1's own). Not a look row, but the reason Ganon is freed: 9_42s' seed draw is 8.2 hearts on average, 25%
  full, 11% at 2 or less; the own arrivals 4.7, never full, 19% at 2 or less. Arm 2's: `chain_hp` for
  Aquamentus, Digdogger and Wallmaster is the refit table now (no `new` row flagged); goriya 7_49s, 7_1aw, 7_1ac and
  wallmaster 7_0dw still stage kills. Arm 3's: darknut 5_64e, 5_05e, 5_64c, 8_5es, 8_3es stage kills; Dungeon 4's
  trap-room doors as above.
- P8: the judgement is the chains of every scope and the whole game from power on, with hearts lost a visit; the
  whole game is the one that sees Dungeon 7's loss.

### 3. Arm 1: Dungeon 9, Ganon free (`gen2-one/a1-d9-s1`, `-s2`)

The lead's go (Dec 3): as written. Trained from c1-768 on gen31 (#3522, #3523; 33 minutes each side by side, 848
and 850 steps/s, in bounds). Both final checkpoints healthy (`lab.health`: it40-it100 healthy, it10-it30 unjudged,
nothing flagged). The card after the run (`training_inputs.py --run`, `$P/preflight/a1-d9-run.md`): each rehearsed
26 named keys from cache2 ×3, 0.67 of every family's resets harvested, no key an ancestor freed.

Paired by seed with the baseline's files. All 18 scopes and the whole game on seeds 0-299 (`$P/a1-d9-sN-300/`), then
the scopes that decide on 1000 (`$P/a1-d9-sN-1k/`; `screen.py`; ** = beyond two standard errors):

| scope | runs | c1-768 | s1 | s1 − base | s2 | s2 − base | frames of a win base / s1 / s2 | hearts lost a visit base / s1 / s2 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **D9 from D8's triforce** | 1000 | 60.3% | 63.6% | +3.3 ± 2.1 | 65.4% | **+5.1 ± 2.2** | 27,499 / 27,403 / 27,431 | 0.288 / 0.279 / 0.279 |
| **D9 from its entrance** | 1000 | 75.2% | 78.3% | +3.1 ± 1.8 | 79.9% | **+4.7 ± 1.9** | 22,553 / 22,602 / 22,490 | 0.347 / 0.332 / 0.333 |
| D6 from D7's triforce | 1000 | 76.5% | 78.3% | +1.8 ± 1.8 | 73.9% | -2.6 ± 1.8 | 14,583 / 14,633 / 14,567 | 0.245 / 0.237 / 0.260 |
| D6 from its entrance | 1000 | 85.6% | 87.9% | +2.3 ± 1.5 | 86.9% | +1.3 ± 1.6 | 9,044 / 9,070 / 9,000 | 0.490 / 0.455 / 0.492 |
| D7 from D5's triforce | 1000 | 81.3% | 80.2% | -1.1 ± 1.7 | 78.5% | -2.8 ± 1.7 | 19,971 / 20,063 / 19,928 | 0.222 / 0.223 / 0.226 |
| D7 from its entrance | 1000 | 93.4% | 93.8% | +0.4 ± 1.1 | 93.6% | +0.2 ± 1.1 | 14,098 / 14,104 / 14,096 | 0.285 / 0.281 / 0.296 |
| D3 from its entrance | 1000 | 81.1% | 82.0% | +0.9 ± 1.7 | 81.9% | +0.8 ± 1.7 | 9,383 / 9,387 / 9,399 | 0.075 / 0.069 / 0.071 |
| D3 from the start state | 300 | 79.7% | 81.7% | +2.0 ± 3.4 | 81.0% | +1.3 ± 3.4 | 10,614 / 10,619 / 10,663 | 0.055 / 0.051 / 0.057 |
| D4 from D3's triforce | 300 | 92.0% | 94.0% | +2.0 ± 1.9 | 93.3% | +1.3 ± 1.8 | 13,079 / 13,082 / 13,056 | 0.054 / 0.050 / 0.051 |
| D4 from its entrance | 300 | 92.7% | 96.0% | +3.3 ± 1.9 | 94.3% | +1.7 ± 2.1 | 11,430 / 11,491 / 11,467 | 0.062 / 0.052 / 0.059 |
| D1, D2 (four scopes) | 300 | 99.7-100% | 99.7-100% | 0.0 | 100% | 0.0 to +0.3 | within 80 frames | |
| D5 from D2's triforce | 300 | 92.0% | 92.3% | +0.3 ± 2.2 | 92.7% | +0.7 ± 2.3 | 17,493 / 17,608 / 17,623 | 0.103 / 0.101 / 0.104 |
| D5 from its entrance | 300 | 94.0% | 94.3% | +0.3 ± 1.9 | 94.7% | +0.7 ± 1.9 | 13,002 / 13,030 / 13,009 | 0.155 / 0.162 / 0.151 |
| D8 from D6's triforce | 300 | 99.0% | 99.7% | +0.7 ± 0.7 | 99.0% | 0.0 ± 0.8 | 9,081 / 9,080 / 9,169 | 0.272 / 0.285 / 0.303 |
| D8 from its entrance | 300 | 99.7% | 100.0% | +0.3 ± 0.3 | 99.7% | 0.0 ± 0.5 | 6,636 / 6,675 / 6,618 | 0.365 / 0.398 / 0.410 |
| **the whole game** | 300 | 23.7% | 18.7% | -5.0 ± 3.4 | 27.7% | +4.0 ± 3.6 | 132,921 / 131,974 / 131,833 | 0.141 / 0.134 / 0.139 |
| **the whole game** | 1000 | 22.4% | | | **26.6%** | **+4.2 ± 1.9** | 132,439 / - / 132,046 | 0.141 / - / 0.141 |

On 300 runs the first reading of D3 from its entrance was -4.7 ± 3.2 and -4.7 ± 3.0; on 1000 it is +0.9 and +0.8.

The rooms (ends / visits, hearts lost a visit; both D9 scopes on 1000 runs together, then both D6 scopes):

| room (key) | c1-768 | s1 | s2 |
|---|---|---|---|
| 9x42 (ganon, **free**) | 172 / 1,527 (1.12) | 160 / 1,579 (0.88) | 120 / 1,573 (0.83) |
| 9x52 (patra, held) | 142 / 1,671 (1.44) | 103 / 1,685 (1.39) | 115 / 1,688 (1.45) |
| 9x30 (wizzrobe, held) | 68 / 1,780 (1.26) | 61 / 1,783 (1.23) | 75 / 1,807 (1.11) |
| 9x10 (wizzrobe, held) | 92 / 3,790 (1.12) | 85 / 3,806 (1.07) | 67 / 3,776 (1.15) |
| 6x2c (wizzrobe, held) | 98 / 1,719 (0.90) | 86 / 1,748 (0.88) | 123 / 1,731 (1.11) |
| 6x3a (wizzrobe, held) | 147 / 1,869 (2.65) | 138 / 1,887 (2.55) | 140 / 1,877 (2.71) |
| 6x38 (wizzrobe, held) | 36 / 1,948 (3.03) | 24 / 1,945 (2.77) | 23 / 1,939 (3.04) |

**Reading.** Freed on the hearts the route brings, Ganon loses a quarter fewer hearts on both seeds (1.12 → 0.88 and
0.83; 2.0.1.2's 0.5-0.6 is still ahead) and Dungeon 9 gains from both starts on both seeds: pooled over the two
starts +3.2 ± 1.4 (seed 1) and +4.9 ± 1.5 (seed 2). **The arm clears its bar on Dungeon 9.** The held keys did not
take back the copy's losses: the Wizzrobes' 6x2c and 9x30 are where they were (6x2c worse on seed 2, 123 ends for
98), Patra's 9x52 a little better. Holding a key on its own arrivals keeps it; it does not pull it up to its
teacher in 100 iterations at 2 of 20 games.

**Seed 2 is the better seed** and the next arm's start: the whole game from power on **266 of 1000 (c1-768 224, +4.2
± 1.9 paired; 2.0.1.2 222)**, 181 wins inside 37:00 (154), the median win 132,046 frames (36:37.1), the fastest with
nothing cheated 36:22.323 (seed 359), 8 zero-cheat wins (3). Through the route: D9 266 of 384 (69.3%; c1-768
61.0%), D6 386 of 464 (83.2%; 79.7%), D7 464 of 669 (69.4%; 67.7%), D3 789 of 1000 (78.9%; 81.4%: 3x4d 168 ends for
151, a key the arm only rehearsed). What to watch from it: its two legs from the saved states are 1.5 standard errors
down each (D5's triforce to D7 -2.8 ± 1.7: 7x1c 78 ends for 56, 7x29 and 7x49 25 for 8; D7's triforce to D6 -2.6 ±
1.8: 6x2c). In the whole game the same rooms are level or better (7x1c 71 for 82, 6x2c 31 for 35), and Arm 2 trains
the Digdogger and Goriya keys.

Seed 1's whole game on 1000, run afterwards: 223 of 1000 (-0.1 ± 1.9 against c1-768), D9 223 of 371 (60.1%) of the
runs that reach it, 9x42 39 ends of 262 visits (c1-768 28 of 252; seed 2 17 of 283), 161 wins inside 37:00. So the
arm's two seeds are 223 and 266 whole games: about 2 points above the baseline between them, seed 2's 266 partly
its draw. The later arms' whole games (below) say the same of seed 2's Dungeon 9.

### 4. Arm 2: Dungeon 7, every key held (`gen2-one/a2-d7-s1`, `-s2`): out

From a1-d9-s2 on its own every-room harvest (`$P/harvest-a1`, #3573, #3574): boss-aquamentus, boss-digdogger,
dodongo-crossing, equipment-room, goriya, wallmaster held at 1.0, Ganon carried free (weight 0, a family, not
rehearsed), 27 keys rehearsed (`$P/tasks/a2-d7b.args`, `a2-d7-s1.cmd`). The card (`$P/preflight/a2-d7b-plays.md`,
`-starts.md`): every key starts in every room it plays (ganon 2 seed states and 892 harvested, boss-digdogger 3 and
1,763, goriya 18 and 10,435, ...); the seed starts' look rows are the staged kills of goriya 7_49s, 7_1aw, 7_1ac and
wallmaster 7_0dw and the 4_60 cave's hearts, as before; 7_1cw's seed draw averages 4.5 hearts where the harvest's
arrivals average 7.0 (the saved states start Dungeon 7 at 9 full hearts; the whole game brings 6.6). Trained 41
minutes each (#3580, #3581; 689 and 683 steps/s beside each other and a whole-game chain, in bounds), both healthy at
every judged checkpoint.

| scope | runs | c1-768 | a1-d9-s2 (its start) | s1 | s1 − start | s2 | s2 − start | frames of a win start / s1 / s2 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **D7 from D5's triforce** | 1000 | 81.3% | 78.5% | 81.9% | +3.4 ± 1.7 | 80.9% | +2.4 ± 1.8 | 19,928 / 19,871 / 19,977 |
| **D7 from its entrance** | 1000 | 93.4% | 93.6% | 95.7% | **+2.1 ± 1.0** | 94.2% | +0.6 ± 1.0 | 14,096 / 14,056 / 14,072 |
| **the whole game** | 1000 | 22.4% | 26.6% | 24.2% | -2.4 ± 1.9 | 25.0% | -1.6 ± 2.0 | 132,046 / 132,838 / 132,477 |

Against c1-768 the two D7 scopes are +0.6 ± 1.6 and **+2.3 ± 1.0** (seed 1), -0.4 ± 1.7 and +0.8 ± 1.1 (seed 2); the
whole game +1.8 ± 1.9 and +2.6 ± 1.9. The other scopes on seeds 0-299 against c1-768, seed 1 / seed 2: D3 +4.3 / +5.0
from the start state and -2.7 / -6.0 ± 3.1 from its entrance (a1-d9-s2 there -4.7, and +0.8 on 1000), D4 +1.7 / 0.0
and +2.3 / +3.0, D5 +2.7 / 0.0 and -1.0 / -2.0 ± 2.1, D6 -3.7 / +3.3 ± 3.3 and +1.3 / +3.0, D9 **+9.3 ± 3.9** / +3.3
and +4.0 / +3.0, D1, D2, D8 within 0.7.

The rooms (both D7 scopes on 1000 runs; then the whole game on 1000):

| room (key) | c1-768 | a1-d9-s2 | s1 | s2 | whole game: c1-768 / a1-d9-s2 / s1 / s2 |
|---|---|---|---|---|---|
| 7x1c (boss-digdogger) | 83 / 1,937 (1.70) | 103 / 1,935 (1.74) | 76 / 1,911 (1.68) | 60 / 1,930 (1.72) | 82 / 71 / 73 / 76 |
| 7x1b (goriya) | 40 / 1,978 (1.22) | 47 / 1,983 (1.27) | 75 / 1,986 (1.25) | 63 / 1,994 (1.24) | 43 / 37 / 45 / 33 |
| 7x2a (boss-aquamentus) | 50 / 1,867 | 50 / 1,829 | 11 / 1,789 | 60 / 1,812 | 35 / 34 / 12 / 30 |
| 9x42 (ganon, free) | | | | | 28 of 252 / 17 of 283 / 38 of 280 / 30 of 280 |

Through the whole game, passed / reached: D7 485 of 681 (71.2%) and 487 of 674 (72.3%) against a1-d9-s2's 464 of
669 (69.4%) and c1-768's 67.7%; D9 242 of 390 (62.1%) and 250 of 394 (63.5%) against 69.3% and 61.0%.

**Arm 2 is out.** Held on the network's own arrivals, the Dungeon 7 keys took back the dip a1-d9-s2 had from the
saved states (7x1c 103 ends → 76 and 60) and seed 1 lost most of the `stuck` ends at 7x2a (50 → 11), but Goriya's
7x1b ends more runs on both seeds (47 → 75 and 63; seed 1 arriving at 3-3.5 hearts from D5's triforce passes 38 of
48 where c1-768 passes 65 of 70), the gain is beyond two standard errors on one scope of one seed,
Dungeon 7 in the whole game moves 2-3 points, and the whole game is not above its start on either seed (242 and 250
against 266). Ganon, carried free, went on losing fewer hearts (0.83 → 0.79 and 0.73 a visit) while ending more
runs in the whole game (38 and 30 of 280 against 17 of 283): the hearts are the steadier measure, and a1-d9-s2's 17
was a good draw. What the arm says about the recipe: a held key on its own arrivals stays near where it is; the
teacher is the ceiling, and at 7x1c and 7x1b the teacher is the loss in the whole game.

### 5. What arm 1 is worth on fresh seeds, and what the saved states hide

**Fresh seeds** (the lead: a1-d9-s2 was chosen on seeds 0-999, so its 266 is biased up). The whole game from power on
on seeds 1000-1999, 1000 runs each (`SEED=1000 measure_1k.sh`; `$P/base-fresh/`, `$P/a1-d9-s2-fresh/`): **c1-768 236,
a1-d9-s2 243: +0.7 ± 2.0 paired.** Arm 1 is worth about a point of whole games, inside the noise of 1000 runs. Its
target holds: Dungeon 9 passes 243 of the 358 runs that reach it (67.9%) against 236 of 378 (62.4%), Ganon's 9x42
loses 0.82 hearts a visit against 1.14 (27 ends of 270 and of 263), 9x30 ends 11 runs against 25; the rows before
it are level or a little down inside noise (D3 795 of 1000 both, D7 68.3% against 70.2%, D6 78.8% against 79.9%).
Speed: the median win 132,008 frames (36:36.5) against 132,448 (36:43.8), 169 wins inside 37:00 against 157. Over
its 2000 runs c1-768 ends 460 games (23.0%).

**The saved states against the whole game** (`startgap.py base-1k/chains`: each scope's start state beside what
c1-768's 1000 whole games bring to the same point; the keys agree everywhere):

| scopes | the saved state | whole-game arrivals | hearts, mean (at the state's) | bombs, mean (none) |
|---|---|---:|---|---|
| D4 from D3's triforce, D4 | 4/4♥, 1 bomb | 814 | 4.0, 3.9 | **4.7** (13%) |
| D1 from D4's triforce, D1 | 5/5♥, no bomb | 766 | 5.0, **4.5** | 0.5 (65%) |
| D2 from D1's triforce, D2 | 6/6♥ and 7/7♥, no bomb | 756 | 6.0, **6.6** | **2.2, 1.7** (41%, 40%) |
| D5 from D2's triforce, D5 | 8/8♥, 8 bombs | 755 | 8.0, 7.6 | 6.9 (3%; 62% with 8) |
| **D7 from D5's triforce, D7** | 9/9♥, **8 bombs** | 696, 684 | 9.0, **7.4** | **1.9 (31% none; never 8)** |
| **D6 from D7's triforce, D6** | 10/10♥ and 12/12♥, **6 bombs** | 495, 464 | 10.0, **11.1** | **0.6, 0.8 (75%, 72% none)** |
| D8 from D6's triforce, D8 | 13/13♥, 7 bombs | 370 | 13.0, 12.8 | 5.7 (7%) |
| D9 from D8's triforce, D9 | 14/14♥ 7 bombs, 15/15♥ 6 bombs | 368, 367 | 14.0, **13.6** | 5.8, 4.8 |

Every "from the previous triforce" state has the whole game's hearts (the triforce refills them); the entrance
states are full where the game brings 0.2 to 1.6 hearts less (D7 1.6, D9 1.4, D6 0.9, D1 0.5, D2 0.4). The bag is
the large difference: both Dungeon 7 states carry 8 bombs where the game brings 1.9 and never 8, both Dungeon 6
states 6 where three runs of four bring none, the Dungeon 4 states 1 where the game brings 4.7, the Dungeon 2 states
none where it brings about 2. Every scope chain of those dungeons, and every every-room harvest taken from the
scopes, plays with the state's bag.

Where it costs: **Digdogger's 7x1c.** The route lets Link spend the bombs above a reserve of 2 there. The whole game
arrives with exactly 4 in 427 of 634 visits; the saved states' scopes arrive with 8 in 895 of 929; the teacher drew
`bombs: [0, 8]` (6.0 on average). By bombs on arrival, c1-768 in the whole game (passed / visits, hearts lost,
bombs used, frames): 4 bombs 366 / 427, 2.83, 2.0, 1,788; 5 bombs 42 / 46, 2.95; 6 bombs 54 / 60, 2.04; 7 bombs 32 /
38, 1.99; 8 bombs 55 / 56, 1.75, 4.1, 1,964. 2.0.1.2 at 4 bombs: 359 / 388, 1.52 hearts, 1,371 frames. This is why
Dungeon 7 reads 81.3% and 93.4% from its states and 67.7% in the whole game, why 7x2a's `stuck` ends follow (Link
arrives there at a heart and a half or less), and why arm 2's harvest could not show the room as it is played
(training-mistakes.md M24). 7x1b by bombs on arrival does not move much (no bomb 425 / 456, some 210 / 222).

### 6. Arm 3: Dungeon 3, Manhandla free (`gen2-one/a3-d3-s1`, `-s2`): one seed of two

From a1-d9-s2 (arm 2 did not clear) on its harvest `$P/harvest-a1`: boss-manhandla free, darknut, equipment-room,
stalfos-keese-gel, trap-room, zol held, Ganon carried free; 27 keys rehearsed (`$P/tasks/a3-d3-from-a1.args`,
`a3-d3-s1.cmd`). The card (`$P/preflight/a3-d3-from-a1-plays.md`, `-starts.md`): no key plays a room it never
starts in (boss-manhandla 3x4d and 8x6e, 2 seed states and 1,176 harvested); the look rows are darknut's staged
kills at 5_64e, 5_05e, 5_64c, 8_5es, 8_3es and Dungeon 4's doors, as in the plan; Manhandla's draw at 3_4dw is what
arrives (2.2 hearts on average, 50% full, 40% at 2 or less; the own arrivals 2.4, 54%, 39%): here the teacher is
the loss by its play, not by its starts. Trained 32 and 33 minutes (#3633, #3635: seed 2's first launch, #3634, died
in its first second building the team's model view while seed 1 started; relaunched), 843 and 864 steps/s, in
bounds, both healthy.

| scope | runs | c1-768 | s1 | s1 − base | s2 | s2 − base | frames of a win base / s1 / s2 | hearts lost a visit base / s1 / s2 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **D3 from the start state** | 1000 | 81.3% | 80.6% | -0.7 ± 1.8 | 87.3% | **+6.0 ± 1.6** | 10,663 / 10,771 / 10,686 | 0.054 / 0.051 / 0.047 |
| **D3 from its entrance** | 1000 | 81.1% | 79.7% | -1.4 ± 1.8 | 87.6% | **+6.5 ± 1.6** | 9,383 / 9,453 / 9,415 | 0.075 / 0.071 / 0.066 |
| D4 from D3's triforce, D4 | 300 | 92.0%, 92.7% | 94.7%, 95.0% | +2.7 ± 2.0, +2.3 ± 2.0 | 95.3%, 95.7% | +3.3 ± 2.0, +3.0 ± 1.8 | | |
| D1, D2 (four scopes) | 300 | 99.7-100% | 99.7-100% | 0.0 | 99.7-100% | 0.0 | | |
| D5 from D2's triforce, D5 | 300 | 92.0%, 94.0% | 97.0%, 91.0% | **+5.0 ± 1.7**, -3.0 ± 2.1 | 93.3%, 94.3% | +1.3 ± 2.1, +0.3 ± 2.0 | | |
| D7 from D5's triforce, D7 | 300 | 79.7%, 93.3% | 75.7%, 92.0% | -4.0 ± 3.3, -1.3 ± 2.1 | 76.3%, 90.7% | -3.3 ± 3.2, -2.7 ± 2.2 | | |
| D6 from D7's triforce, D6 | 300 | 76.7%, 84.3% | 77.3%, 88.3% | +0.7 ± 3.3, +4.0 ± 2.8 | 75.0%, 84.3% | -1.7 ± 3.3, 0.0 ± 3.0 | | |
| D8 from D6's triforce, D8 | 300 | 99.0%, 99.7% | 99.3%, 99.0% | +0.3, -0.7 ± 0.7 | 99.3%, 99.7% | +0.3, 0.0 | 6,636 / 6,600 / 6,394 (D8) | |
| D9 from D8's triforce, D9 | 300 | 59.3%, 73.7% | 61.0%, 76.3% | +1.7 ± 3.9, +2.7 ± 3.4 | 65.7%, 77.7% | +6.3 ± 3.9, +4.0 ± 3.6 | | |

3x4d over the two D3 scopes (ends / visits, hearts lost a visit): c1-768 302 / 1,926 (0.39), **seed 1 353 / 1,967
(0.46), seed 2 166 / 1,915 (0.19)**; 2.0.1.2's official files 156 / 1,904 (0.17). Manhandla's other room, 8x6e:
hearts lost 0.40 → 0.34 and 0.28, no end.

**A freed Manhandla is a coin flip at this length.** Seed 2 found 2.0.1.2's fight (the hearts lost halved, Dungeon 3
at 87.3% and 87.6%, 2.0.1.2's 86.8% and 87.9%); seed 1 is level with its start or a little worse. The training's own
numbers told them apart, which they did not for 2.0.1.x's freed keys: Manhandla's hearts lost an episode, in fifths
of the run, -0.34, -0.32, -0.29, -0.24, -0.16 for seed 2 and -0.38, -0.43, -0.37, -0.28, -0.29 for seed 1 (3x4d's
success from the harvested starts 0.80 → 0.84 and 0.77 → 0.79). **By the bar (both seeds) the arm does not clear,
and the recipe is recorded as unreliable at 100 iterations with Manhandla at 3 of 20 games.** The lead's call (Dec
3): seed 2 is the candidate and arm 4's start if fresh seeds confirm it (D3 beyond two standard errors from both
starts, the whole game not down); else arm 4 starts from a1-d9-s2.

**Seed 2 on fresh seeds 1000-1999** (`$P/a3-d3-s2-fresh/` against `$P/base-fresh/`, 1000 runs each): D3 from the
start state 86.4% against 81.0% (**+5.4 ± 1.7**), from its entrance 86.5% against 81.5% (**+5.0 ± 1.7**); 3x4d 191
ends of 1,920 visits against 291 of 1,916, hearts lost 0.22 against 0.37. Confirmed on its target.

**The whole game on seeds 0-999** (the seeds seed 2 was chosen on: biased up for it): seed 1 211 of 1000 (-1.3 ± 1.9
against c1-768), seed 2 **288 of 1000 (+6.4 ± 2.0;** a1-d9-s2 266), 212 wins inside 37:00 (c1-768 154), the median
win 131,953 frames (36:35.6), the fastest with nothing cheated 36:14.037. Seed 2 through the route: D3 861 of 1000
(86.1%; c1-768 81.4%), D4 828 of 861, D5 759 of 826 (91.9%), D7 536 of 759 (70.6%), D6 422 of 536 (78.7%), D9 288
of 419 (68.7%); 3x4d ends 105 runs (151), and with more runs arriving 7x1c ends 97 (82: 13.6% of visits, as before),
6x3a 53 (39), 6x2c 40 (35).

**The whole game on fresh seeds 1000-1999** (the number that is not chosen on its own seeds): **a3-d3-s2 263 of 1000
(26.3%); c1-768 236, a1-d9-s2 243; +2.7 ± 1.9 paired against c1-768.** 187 wins inside 37:00 (c1-768 157), the
median win 132,173 frames (36:39.3), the fastest 35:25.417, the fastest with nothing cheated 36:06.017 (seed 1276), 9
zero-cheat wins. Through the route: D3 879 of 1000 (c1-768 795), D4 825, D5 745 of 819, D7 496 of 745 (66.6%; 70.2%),
D6 389 of 496 (78.4%; 79.9%), D9 263 of 387 (68.0%; 62.4%). 3x4d ends 78 of 957 visits (0.19 hearts lost; c1-768 168
of 963, 0.42); 7x1c 99 of 686 (2.76; 82 of 633, 2.62). **Confirmed: `gen2-one/a3-d3-s2` is the candidate and arm
4's start.**

### 7. Arm 4: Digdogger free, alone, on whole-game arrivals (`gen2-one/a4-dig-s1`, `-s2`)

The lead's go (Dec 3) on the proposal from §5: the teacher is the loss at the bag runs bring (7x1c with 4 bombs), and
a harvest from the saved states cannot show it. From a3-d3-s2. `--families` boss-digdogger (weight 0) with Ganon and
Manhandla carried free; no held family (held keys did not move in arms 1 and 2); the other 31 keys rehearsed ×3;
three families, so 7, 7 and 6 of the 20 games. The harvested starts (0.67): a3-d3-s2's own every-room arrivals in 600
whole games from power on, seeds 400000+ (`$P/harvest-a3po`, #3684: 153 of 600 won; boss-digdogger 1,323 arrivals,
boss-manhandla 808, ganon 324); a harvested start keeps the hearts and items its run handed over
(`specialist_env.rs`). `$P/tasks/a4-dig.args`, `a4-dig-s1.cmd`. The card (`$P/preflight/a4-dig-plays.md`,
`-starts.md`): each key starts in every room it plays; no look row; at `7_1cw` the seed draw is 4.5 hearts and 6.0
bombs on average, the harvested arrivals (406) 6.8 hearts and 4.7 bombs, 1% without a bomb, 2.26 hearts lost a
visit; `7_39s` 441 arrivals, 54% without a bomb; `9_42s` 171 arrivals at 4.4 hearts; `3_4dw` 574.

Trained 27 and 23 minutes (#3687, #3688; 1,030 and 1,243 steps/s, in bounds), both healthy at every judged
checkpoint (it40-it100): the freed Digdogger did not collapse.

**The whole game from power on, seeds 0-999** (`$P/a4-dig-sN-1k/`, paired with a3-d3-s2's file):

| | a3-d3-s2 (its start) | s1 | s2 |
|---|---|---|---|
| whole games | 288 | **315 (+2.7 ± 2.1)** | **317 (+2.9 ± 2.0)** |
| **7x1c**: ends / visits, hearts lost | 97 / 712 (13.6%), 2.60 | **68 / 714 (9.5%), 2.13** | **53 / 734 (7.2%), 2.18** |
| 7x1c arriving with 4 bombs: passed, hearts lost, frames | 411 / 488, 2.75, 1,734 | 434 / 486, 2.31, 1,672 | 475 / 520, 2.26, 1,727 |
| 7x1c with 8 bombs | 61 / 64, 2.05 | 54 / 56, 2.14 | 60 / 61, 1.68 |
| 5x24 (Digdogger's Dungeon 5 room) | 23 / 795, 0.54 | 11 / 796, 0.15 | 9 / 816, 0.30 |
| D7 passed / reached | 536 / 759 (70.6%) | 572 / 775 (73.8%) | 610 / 786 (77.6%) |
| 3x4d (Manhandla, carried free) | 105 / 967, 0.24 | 66 / 967, 0.17 | 56 / 973, 0.17 |
| D3 passed | 861 | 898 | 916 |
| 9x42 (Ganon, carried free) | 35 / 323, 0.87 | 18 / 333, 0.72 | 22 / 339, 0.67 |
| D9 passed / reached | 288 / 419 (68.7%) | 315 / 455 (69.2%) | 317 / 480 (66.0%) |
| 7x1b, 7x2a, 6x2c, 6x3a (rehearsed only) | 36, 22, 40, 53 | 54, 23, 37, 52 | 40, 27, 44, 54 |
| wins inside 37:00; median win | 212; 131,953 | 224; 131,908 (36:34.9) | 225; 132,184 (36:39.4) |
| fastest win; with nothing cheated; zero-cheat wins | 35:22.056; 36:14.037; 4 | 35:15.400; 35:51.025; 8 | 35:15.267; 35:44.369; 15 |

**Arm 4 clears on both seeds.** The room it was aimed at ends 4.1 and 6.4 points fewer of its visits (2.4 and 3.9
standard errors of the difference), with half a heart less lost a visit, and most of it where the game is played:
arriving with 4 bombs Link passes 89% and 91% against 84%. Dungeon 7 passes 3 and 7 points more of the runs that
enter it. The two carried keys, now at 7 and 6 of the 20 games instead of 3, went on gaining on both seeds:
Manhandla's 3x4d ends 66 and 56 runs for 105, Ganon's 9x42 18 and 22 for 35. So the whole game's +2.7 and +2.9 over
its start is the three freed keys together, not Digdogger alone. Freed keys with a third of the games each were
reliable here where Manhandla at 3 of 20 was one seed of two (arm 3).

### 8. The best network: `gen2-one/a4-dig-s2`

c1-768 → arm 1 seed 2 (Ganon free) → arm 3 seed 2 (Manhandla free) → arm 4 seed 2 (Digdogger free). Three keys
freed, each where its teacher was the loss; the rest still the copy of `gen2-teachers-b`. Its official measurement
(`$P/a4-dig-s2-1k/`: the 19 chains, 1000 runs each, seeds 0-999, replays, the store's layout), paired by seed with
c1-768's (`vs-c1-768.md`) and beside 2.0.1.2's (`vs-2.0.1.2.md`: two rates, the old walk's states; the whole game
paired). These are the seeds its three ancestors were chosen on, so the whole game here is biased up; the fresh
seeds are below.

| dungeon | from | 2.0.1.2 | c1-768 | a4-dig-s2 | − c1-768 (paired) | − 2.0.1.2 | frames of a win a4 / c1 / 2.0.1.2 | hearts lost a visit a4 / c1 | where a4-dig-s2's runs end |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| D3 | start state | 86.8% | 81.3% | **91.1%** | **+9.8 ± 1.5** | +4.3 ± 1.4 | 10,582 / 10,663 / 10,958 | 0.043 / 0.054 | 3x4d 53, 3x4c 15, 3x69 8 |
| D3 | entrance | 87.9% | 81.1% | **91.8%** | **+10.7 ± 1.5** | +3.9 ± 1.3 | 9,357 / 9,383 / 9,672 | 0.059 / 0.075 | 3x4d 50, 3x4c 10, 3x5b 7 |
| D4 | D3 triforce | 80.7% | 94.2% | 94.3% | +0.1 ± 1.0 | +13.6 ± 1.4 | 13,070 / 13,023 / 13,498 | 0.050 / 0.051 | 4x13 47 |
| D4 | entrance | 87.4% | 94.7% | 95.9% | +1.2 ± 0.9 | +8.5 ± 1.2 | 11,417 / 11,433 / 12,091 | 0.056 / 0.058 | 4x13 31 |
| D1 | D4 triforce | 99.5% | 99.4% | 99.4% | 0.0 ± 0.3 | -0.1 ± 0.3 | 10,052 / 10,046 / 10,797 | 0.056 / 0.059 | 1x35 5 |
| D1 | entrance | 100.0% | 100.0% | 99.8% | -0.2 ± 0.1 | -0.2 ± 0.1 | 8,055 / 8,083 / 8,787 | 0.045 / 0.045 | 1x44 1, 1x35 1 |
| D2 | D1 triforce | 99.8% | 100.0% | 99.9% | -0.1 ± 0.1 | +0.1 ± 0.2 | 9,849 / 9,857 / 10,452 | 0.062 / 0.061 | 2x0e 1 |
| D2 | entrance | 99.8% | 99.9% | 100.0% | +0.1 ± 0.1 | +0.2 ± 0.1 | 5,795 / 5,801 / 6,126 | 0.083 / 0.081 | |
| D5 | D2 triforce | 81.5% | 92.7% | 93.4% | +0.7 ± 1.2 | +11.9 ± 1.5 | 17,386 / 17,504 / 18,183 | 0.097 / 0.105 | 5x24 26, 5x65 15, 5x37 8 |
| D5 | entrance | 86.8% | 94.9% | 95.8% | +0.9 ± 0.9 | +9.0 ± 1.2 | 12,886 / 12,994 / 13,190 | 0.146 / 0.152 | 5x65 13, 5x24 11 |
| D7 | D5 triforce | 76.7% | 81.3% | 84.2% | +2.9 ± 1.6 | +7.5 ± 1.8 | 19,951 / 19,971 / 19,320 | 0.212 / 0.222 | 7x1b 44, 7x1c 36, 7x2a 28 |
| D7 | entrance | 81.7% | 93.4% | 94.1% | +0.7 ± 1.1 | +12.4 ± 1.4 | 14,168 / 14,098 / 13,560 | 0.285 / 0.285 | 7x1b 14, 7x0d 12, 7x1c 11 |
| D6 | D7 triforce | 78.2% | 76.5% | 77.6% | +1.1 ± 1.9 | -0.6 ± 1.9 | 14,553 / 14,583 / 14,888 | 0.244 / 0.245 | 6x3a 75, 6x2c 56, 0x5f 26, 6x29 25 |
| D6 | entrance | 91.2% | 85.6% | 85.4% | -0.2 ± 1.5 | **-5.8 ± 1.4** | 9,022 / 9,044 / 9,125 | 0.471 / 0.490 | 6x3a 66, 6x2c 49, 6x29 22 |
| D8 | D6 triforce | 99.5% | 99.3% | 99.2% | -0.1 ± 0.4 | -0.3 ± 0.4 | 8,890 / 9,068 / 9,090 | 0.260 / 0.284 | 8x3e 7 |
| D8 | entrance | 99.9% | 99.3% | 99.3% | 0.0 ± 0.4 | -0.6 ± 0.3 | 6,358 / 6,610 / 6,638 | 0.356 / 0.357 | 8x3e 7 |
| D9 | D8 triforce | 61.9% | 60.3% | **66.6%** | **+6.3 ± 2.1** | +4.7 ± 2.1 | 27,413 / 27,499 / 28,129 | 0.279 / 0.288 | 9x52 79, 9x10 53, 9x42 44, 9x30 43 |
| D9 | entrance | 69.7% | 75.2% | **80.9%** | **+5.7 ± 1.8** | +11.2 ± 1.9 | 22,563 / 22,553 / 23,397 | 0.340 / 0.347 | 9x52 53, 9x42 34, 9x10 31 |
| **whole game** | power on | 22.2% | 22.4% | **31.7%** | **+9.3 ± 2.0** | **+9.5 ± 2.0** (paired) | 132,184 / 132,439 / 135,365 | 0.139 / 0.141 | 3x4d 56, 6x3a 54, 7x1c 53, 4x13 50 |

Against c1-768 nothing is down beyond noise but D1 from its entrance, 998 of 1000 for 1000 (one run at 1x44, one at
1x35; -0.2 ± 0.1 is two runs). Dungeon 8 is 180-250 frames faster (Manhandla's 8x6e). Against 2.0.1.2 one scope is
behind: **Dungeon 6 from its entrance, -5.8 ± 1.4** (6x3a 66 ends for 49, 6x2c 49 for 9): the Wizzrobes, which no
arm moved.

**The whole game on fresh seeds 1000-1999** (1000 runs each; `$P/a4-dig-sN-fresh/`, paired with `base-fresh` and
`a3-d3-s2-fresh`): the number to quote.

| | c1-768 | a3-d3-s2 | a4-dig-s1 | **a4-dig-s2** |
|---|---|---|---|---|
| whole games of 1000 | 236 | 263 | 315 | **315 (31.5%)** |
| − c1-768, paired | | +2.7 ± 1.9 | **+7.9 ± 2.0** | **+7.9 ± 2.0** |
| − a3-d3-s2, paired | | | **+5.2 ± 2.0** | **+5.2 ± 2.0** |
| D3 passed | 795 | 879 | 908 | 921 |
| D7 passed / reached | 478 / 681 (70.2%) | 496 / 745 (66.6%) | 553 / 767 (72.1%) | 607 / 791 (76.7%) |
| D6 passed / reached | 382 / 478 (79.9%) | 389 / 496 (78.4%) | 450 / 553 (81.4%) | 485 / 607 (79.9%) |
| D9 passed / reached | 236 / 378 (62.4%) | 263 / 387 (68.0%) | 315 / 446 (70.6%) | 315 / 482 (65.4%) |
| 7x1c: ends / visits, hearts lost | 82 / 633, 2.62 | 99 / 686, 2.76 | 58 / 692, 2.01 | 57 / 745, 1.92 |
| 7x1c arriving with 4 bombs: passed, hearts lost | | 393 / 474, 2.97 | 424 / 464, 2.18 | 487 / 531, 2.03 |
| 3x4d | 168 / 963, 0.42 | 78 / 957, 0.19 | 59 / 968, 0.14 | 44 / 968, 0.14 |
| 9x42 | 27 / 263, 1.14 | 28 / 291, 0.96 | 14 / 329, 0.76 | 29 / 344, 0.69 |
| 5x24 | 20 / 721, 0.52 | 23 / 788, 0.51 | 17 / 802, 0.18 | 12 / 822, 0.28 |
| 7x1b, 7x2a, 6x2c, 6x3a, 9x52, 9x30 (not trained) | 39, 31, 30, 37, 24, 25 | 48, 34, 34, 47, 35, 16 | 63, 22, 27, 49, 25, 16 | 30, 23, 36, 51, 32, 17 |
| wins inside 37:00 | 157 | 187 | 245 | **248** |
| median win | 132,448 (36:43.8) | 132,173 (36:39.3) | 131,798 (36:33.0) | 131,565 (36:29.1) |
| fastest; with nothing cheated; zero-cheat wins | 35:06.847; 36:17.797; 5 | 35:25.417; 36:06.017; 9 | 35:09.127; 35:57.963; 8 | 35:13.387; 36:02.622; 7 |

Both seeds of arm 4 end 315 of 1000 fresh games: arm 4 holds on seeds it was not chosen on, on its room (7x1c 14.4%
of visits → 8.4% and 7.7%, 0.8 hearts fewer lost) and in the whole game (+5.2 ± 2.0 over its start on both seeds).
**`gen2-one/a4-dig-s2`: 31.5% of whole games from power on on fresh seeds (c1-768 23.6% there; 2.0.1.2's official
22.2% is on seeds 0-999, where a4-dig-s2 has 31.7%), a quarter of all games (248 of 1000) inside the north star of
37:00 (2.0.1.2: 41), the median win 36:29.** The 18 scopes on seeds 0-299 for both arm-4 seeds (`$P/a4-dig-sN-300/`)
show nothing below two standard errors against c1-768; seed 1's D8 from its entrance read 98.3% there (-1.3 ± 0.8).

**What is left**, by the whole game's ends on seeds 0-999 (317 won of 1000): 3x4d 56, 6x3a 54, 7x1c 53, 4x13 50,
6x2c 44, 7x1b 40, 9x52 37, 7x2a 27, 9x42 22, 9x30 20.

- **The Wizzrobes' Dungeon 6** (6x3a 54 and 6x2c 44 of 1000 games; D6 passes 79% of the runs that enter it, the
  lowest dungeon but D9 and D7). 6x2c is the copy's loss (2.5% of visits for the teachers, 8% here) and the draw at
  `6_2ce` is 8.1 hearts on average and 29% full where the game brings 6.6 and 7%; 6x3a is the teacher's level. Held,
  the key did not move (arm 1). The arm to try: Wizzrobe free with a third of the games on whole-game arrivals,
  as arm 4 did for Digdogger; it plays 15 rooms in two dungeons, so Dungeon 9's rooms are the ones to watch.
- **Gleeok's 4x13** (50): the copy a little under its teacher; free on whole-game arrivals is the same recipe.
- **Dungeon 7's Goriyas and what follows** (7x1b 40, 7x2a 27): the whole game reaches 7x1b with no bomb in 69% of
  arrivals, the saved states with 5; a Goriya arm needs the whole game's harvest too.
- **Patra's 9x52** (37) and Dungeon 9 generally (66% of the runs that reach it).
- **The saved states' bags** (§5, M24): until the Dungeon 7 and Dungeon 6 states carry what the game brings, their
  scopes overstate Dungeon 7 and cannot judge an arm there; the whole game from power on is the judge.
- **The recipe that worked**: free a key whose teacher is the loss at what runs bring, give it a third of the games,
  harvest its starts from the whole game, rehearse everything else. Holding a key did nothing in two arms.

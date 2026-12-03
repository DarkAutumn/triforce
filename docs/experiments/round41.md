# Round 41: the 2.0.2.0 generation

The fresh generation 2.0.2.0 trained on r41-int's code (d3a96425: cheated items on demand and the bomb budgets,
action schema 4 with WAIT D and the off-grid mask, observation schema 11, the teacher health check, the training
speed work, all 285 `d3first` states re-walked; decisions 2026-11-28 "What goes into 2.0.2.0").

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


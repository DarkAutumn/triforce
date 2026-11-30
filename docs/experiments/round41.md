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
| boss-gleeok | gen2-boss-gleeok/s1-c3 | gen1-boss-gleeok/s1r-c3 | queued | | +1500 from s1's it733, seed 4114 |
| boss-manhandla | gen2-boss-manhandla/s1 | gen1-boss-manhandla/s1r | 576 steps/s (normal 544): IN BOUNDS | all healthy (it733, final) | its 680-733: 3x4d 0.62 (gen1 0.74), 8x6e 0.99 (0.99); 3x4d tail 10.4 steps (gen1 4.0) |

# The reward's three faults and the price of range: what each switch changes

Dec 25, for the generation after 2.0.6.0. Every key below is off by default (absent from a task's JSON then); a
generation's task file names the ones it wants. 2.1.0.0's (`specialists/d3first/_generation.yaml`) names them all. The mechanics: architecture.md "The range prices and
three faults".

| Key (`reward.`) | The fault | With the key |
|---|---|---|
| `beam_first_frame` | the lined-up projection starts the sword shot where it is made, but the shot has moved 3 pixels by the end of its first frame: it is projected a frame late | `reward-beam-timed` and `penalty-beam-unfired` look along the shot's real path |
| `weapon_hits_only` | a monster's lost health is credited to Link whatever took it: one that leaves by itself, or starts over as it was born, pays as a hit or a kill | only the health the frame log saw a weapon take is paid |
| `overworld_walls` | `reward-opened-bomb-wall` pays a dungeon's bomb wall and not the overworld's rock walls (0x05, 0x2c) | both pay, once a room and episode |
| `beam_hit_reward` 0.25, `beam_distance_reward` 0, `beam_kill_reward` 0, `beam_timed_reward` 0, `beam_unfired_penalty` 0 | a shot's hit pays twice the blade's and more from afar: he is paid for range | a shot pays for the damage it lands, as the blade does |

## Before and after, over the 150 scored games

The mistakes ledger's M39: a reward's change is shown on the project's scored games before a run trains on it. The games
are 2.0.6.0's (`~/zelda/research/reward-hunt/v206/`: 150 of the official 5,000 by stratum, 598,656 steps), each scored with
every key off and with one named: the frames and the actions are the same, only the pay differs. Nothing was trained.
`crates/pool/examples/reward_score.rs`, driven by `~/zelda/research/next-build/score_faults.py` (its `faults.md` holds
every room, family and term).

| Key | Steps changed | Games | Sum a game | Where |
|---|---:|---:|---:|---|
| `beam_first_frame` | 735 (0.12%) | 141 | +0.04 (up 0.09, down 0.06) | 83 rooms, thinly |
| `weapon_hits_only` | 93 (0.016%) | 68 | -0.11 | 6x78, 4x12, 4x31, ox5f, ox6d |
| `overworld_walls` | 237 (0.040%) | 131 | +1.15 | ox2c and ox05 alone |
| no pay for range (the five together) | 46,599 (7.8%) | 150 | see below | everywhere he has full hearts |

**The shot's first frame** turns 607 steps' unfired penalty (-0.02 gone on 458, new on 149) and 125 timed swings (+0.10 new
on 64, gone on 61). ox45 has 123 of the steps, 3x6b 95; every other room under 50. With the range terms off it changes
nothing.

**A monster that leaves by itself**, by room, each read in the RAM of one game:

| Room | Steps | Sum | What was paid |
|---|---:|---:|---|
| 6x78 | 28 | -7.00 | the other Wizzrobes die with their ringleader: a hit's 0.25 |
| 4x12, 4x31 | 47 | -5.50 | a Vire is hit and turns to Keese; what health it had left goes with it, paid as a hit on a child, 0.10 |
| ox5f | 10 | -2.50 | the Zora's health is written anew as it comes up: a hit's 0.25 |
| ox6d | 8 | -2.00 | a Moblin walks off the screen's edge: a hit's 0.25 |

3x4d (Manhandla's hands) does not move. Of the 46 steps that paid 0.25 none was a kill.

**The overworld's walls** pay 0.75 in ox2c (131 games) and ox05 (106 steps), as a dungeon's does: +0.75 on 229 steps, less
on 8 where the step's pay was already near its cap of 1.

**No pay for range** is PreFacts' price "Range off" (`~/zelda/research/next-version/pre/3-four-prices.md`): of its 46,599
steps 28,739 only lose the unfired penalty's 0.02, the other 17,860 lose 0.40 on average; swing pay a game falls from 163.7
to 115.8, and the best-paid action changes at 2.0% of the moments looked at. That page used switches patched into a copy;
these five keys give the same pay to the last digit on the 12 games (43,559 steps) scored with both.

**Not covered:** what a network learns under any of these; the hundred route; games where he plays differently because of
the price.

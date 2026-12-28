# 7x0d's teacher for 2.1.0.0's second student (Dec 28)

`wallmaster@d3first[7x0d]`, trained on `experiments/r44/wallmaster-7x0d.yaml`: harvest `261226-gen8h2` (named, none drawn), demonstrations
`261226-gen17` as they were, tracks `261228-gen18` (pinned). New: 410 starts under the clock, and their way out by the W door a success
(docs/lab.md "7x0d: starts under the clock").

## What the resets start from

4,000 resets of the task as its training builds it. The first student's teacher drew 70% door, 15% flush, 15% clear.

| start | share of the resets |
|---|---:|
| the W door | 55.1% |
| `flush`: beside the E, N or W wall, all hands to come (300 tracks) | 15.9% |
| `clear`: the room just cleared (1 track) | 14.4% |
| `clock`: just after the clock (410 tracks) | 14.5% |

The clock starts: from 74 training games' arrivals (seeds 40000-42999), one a run; Wallmasters still in the wall
0: 33, 1: 201, 2: 154, 3: 22. Link holds 8.5 hearts of 9 as played (the reset draws them anew) and 2.6 bombs (kept), 11% of them none.

1x45's own slot draws none of them: all are in 7x0d.

## Its door's draw beside the arrivals

`scripts/training_starts.py report --family wallmaster@d3first`: nothing to look at, no error in the start rules.

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1_45w | train `2.1.0.0b` | – | 5 | 3% | 10% | 13% | 50% | 4.2 | | 40% | 2.5 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 2% | 49% | 4.5 | 0.00 | 47% | 2.1 | alive 8 (8-8) | |
| 7_0dw | train `2.1.0.0b` | – | 9 | 0% | 3% | 14% | 43% | 7.4 | | 9% | 2.8 |  |  |
| | chains `2.0.6.1` | 2839 | 9 | 0% | 0% | 4% | 36% | 7.9 | 0.11 | 9% | 2.5 | alive 5 (5-5) | |

## What it reads

`scripts/training_inputs.py --tree .`:

| run | task | clips | harvested | curriculum | start states by walk | start rules |
|---|---|---|---|---|---|---|
| tree:. | wallmaster@d3first[7x0d] | on, off_share 0.0 | 0.0 of /home/leculver/triforce-shared/data/harvested/261226-gen8h2/wallmaster | /home/leculver/triforce-shared/data/trajectories/261228-gen18/wallmaster (1 untracked; track points TFZSTATE 6 ×1055, TFZSTATE 7+watch ×977) | 261226 ×1; TFZSTATE 7+watch ×1 | arrivals_from 2.0.6.1; harvested_snapshot 261226-gen8h2 |

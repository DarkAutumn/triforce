# Training starts against chain arrivals

`scripts/training_starts.py report --train 2.0.6.0=tree:. --arrivals 2.0.6.1=/home/leculver/zelda/research/lessons/v210/set/route-po.jsonl,/home/leculver/zelda/research/lessons/v210/set/route-po-fresh.jsonl`

- arrivals `2.0.6.1`: 2 chain files, 758535 arrivals at 266 doors; left out: 173 another room or side than most runs entered at its recorded step, 462 entered by no route exit (the visit before ended otherwise: a wrong exit, a retreat), 124 no route step recorded

Hearts: the share of starts (training) or arrivals (chains) at 1 heart or less, 2 or less, half the containers or less, full, and the mean. Training rows are the reset's draw at that door (seed and curriculum starts mixed by the run's own counts; a `tree:` source: a seed start's draw). ♥ lost: the hearts a chain visit lost there (mean). Bombs: the share at 0 and the mean (training: a seed start's; the table's where the task draws `chain_bombs`). Kills: `room_kills` staged (range, share of the door's resets: seed starts only, so the task's share times the seed share); chains: the living monsters on the first decision (median, min-max). Starts: the share of the family's episodes that started at the door (curriculum share in brackets).

## Look here

Every training row whose draw leaves arrivals out (the module docstring's rule), of 268 rows compared with arrivals at their door. A place to ask whether the difference was meant, not a verdict.

- darknut@d3first `8_3fw`, train `2.0.6.0`: 2.0.6.1: arrives with 5.2 bombs on average (9% with none), the draw 2.7 (12%)
- equipment-room@d3first `9_4fcave`, train `2.0.6.0`: 2.0.6.1: 50% of resets from the chain_hp table, whose 3664 entries here average 9.3♥ (13% full); arrivals 10.5♥ (18% full)
- equipment-room@d3first `9_75cave_v2`, train `2.0.6.0`: 2.0.6.1: 50% of resets from the chain_hp table, whose 3656 entries here average 9.1♥ (12% full); arrivals 10.3♥ (14% full)
- equipment-room@d3first `9_67cave`, train `2.0.6.0`: 2.0.6.1: 50% of resets from the chain_hp table, whose 3467 entries here average 7.7♥ (4% full); arrivals 8.7♥ (6% full)
- ganon@d3first `9_32s`, train `2.0.6.0`: 2.0.6.1: 50% of resets from the chain_hp table, whose 3333 entries here average 6.8♥ (2% full); arrivals 7.8♥ (3% full)
- patra@d3first `9_61c`, train `2.0.6.0`: 2.0.6.1: 50% of resets from the chain_hp table, whose 3655 entries here average 9.1♥ (11% full); arrivals 10.2♥ (10% full)
- wizzrobe@d3first `9_10c`, train `2.0.6.0`: 2.0.6.1: 50% of resets from the chain_hp table, whose 3659 entries here average 9.2♥ (12% full); arrivals 10.3♥ (14% full)
- wizzrobe@d3first `9_20n`, train `2.0.6.0`: 2.0.6.1: 50% of resets from the chain_hp table, whose 3661 entries here average 9.2♥ (12% full); arrivals 10.3♥ (14% full)
- wizzrobe@d3first `9_31s`, train `2.0.6.0`: 2.0.6.1: 50% of resets from the chain_hp table, whose 3599 entries here average 8.5♥ (7% full); arrivals 9.5♥ (6% full)
- wizzrobe@d3first `9_30e`, train `2.0.6.0`: 2.0.6.1: 50% of resets from the chain_hp table, whose 3598 entries here average 8.4♥ (7% full); arrivals 9.5♥ (7% full)

## Start rules

The owner's rules of Dec 3 for the task files of this checkout (`tree:`): staged kills only with their evidence, a hearts or bombs draw that differs from the generation's (`_generation.yaml`) only with its reason, harvested states only of the model the task names. **Errors are not questions**: fix the task file, or write the evidence or the reason.

**Errors (35)**

- boss-aquamentus@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- boss-digdogger@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- boss-dodongo@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- boss-gleeok@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- boss-gohma@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- boss-manhandla@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- d2-rope@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- darknut@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- darknut@d3first[5x05]: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- dodongo-crossing@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- equipment-room@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ganon@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- gibdo@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- goriya@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- goriya@d3first[7x1b]: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- lanmola@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- like-like@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- moldorm@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ow-boulder@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ow-ghini@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ow-leever@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ow-lynel@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ow-moblin@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ow-octorok@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ow-peahat@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ow-start@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ow-tektite@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- ow-zora@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- patra@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- pols-voice@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- stalfos-keese-gel@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- trap-room@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- vire@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- wizzrobe@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)
- zol@d3first: harvested_fraction 0.5: /home/leculver/triforce-shared/data/harvested/261124-gen2 has no harvest.json: nothing says which model's games its states are of, and the task names '2.0.5.0' (make it with `python -m triforce.arrivals harvest --model 2.0.5.0 --out DIR`)

**Notes**

- boss-aquamentus@d3first: draws `room_low_hearts: {"(7, 0x2a)": {"share": 0.2, "hearts": [0.5, 1.0], "bombs": 0}}`, the generation `null`; reason: Stage78 (Dec 5): the owner's rule (Dec 4) "low-heart starts only if it hides"; gen3-boss-aquamentus/s1 hid at Boss71's probe (7x2a at 1 heart, no bomb: 95 of 100 stalled to max-steps, 0 won; ~/zelda/2.0.3.0-one-heart.md). The generation's draws put Link there in about 1% of the seed resets into 7x2a: the `hp` draw's floor is 1.5 of its 9 hearts, and 19 of the fitted table's 1397 arrivals at 7_2aw (2.0.3.0's whole games, 2.0.4.0's refit; 56 of 695 in 2.0.2.0's) hold 1 heart or less and no bomb, drawn by half the resets. A fifth of the seed resets into 7x2a now hold 0.5-1 heart and no bomb; 1x35 is unchanged.
- boss-digdogger@d3first: draws `hp: [0.15, 0.45]`, the generation `[0.15, "max"]`; reason: Teach61 (Dec 2): the half of the resets not from the chain table start hurt, 15-45% of max: Stage60's chains from D5's triforce bring Link to 7:0x1c with 2-3.5 hearts in 38 of 244 arrivals and gen2-boss-digdogger/s1-c1 passed 13 of them (gen1 34 of 38); the table draws 2-3.5 hearts in 17% of 7:0x1c's resets, this draw 42%.
- boss-gleeok@d3first: draws `full_hp: 0.25`, the generation `0.5`; reason: Teach61 (Dec 2; M18): a quarter of the resets at full health (was a half, from 2 hearts up): Stage60's chains bring Link to 4:0x13 at 1 heart or less in 106 of 275 arrivals (D4 from its entrance), where gen2-boss-gleeok/s1-c3 (trained from 2 hearts up) passed 25 of 106.
- ganon@d3first: draws `hp: [0.07, 0.6]`, the generation `[0.15, "max"]`; reason: Stage78 (M23), confirmed by 2.0.4.0's refit: 2.0.3.0 brought Link to 9:0x42 (from S) with 5.5 hearts of 14 on average, 72% at half the containers or less, 16% at 2 hearts or less (977 arrivals of its 2000 whole games). The resets that do not draw the table take 1 to 8.4 hearts of 14.
- ganon@d3first: draws `full_hp: 0.0`, the generation `0.5`; reason: Stage78 (M23), 2.0.4.0's refit: 5 of 977 arrivals at 9:0x42 came in at full health.
- goriya@d3first[7x1b]: draws `room_bombs: {"(7, 0x1b, W)": [6, 8]}`, the generation `null`; reason: 7x1b W's room teacher draws its crossing (6-8 bombs, routes.yaml treasure_below_rooms 7:0x1b below 6): 2.0.5.0's arrivals cross on 19 of 4,133 (0.46%), the generation's draw on about 4% of the teacher's episodes (the owner, Dec 20: 'Both pass through and fight for bombs').
- goriya@d3first[7x1b]: draws `room_bombs_share: 0.25`, the generation `null`; reason: A quarter of the resets into 7x1b W hold 6-8 bombs, so about 27-30% of the room teacher's episodes cross and the rest fight on the generation's draw of the real bags (the fight is the room's hard part: hits a visit 5.7 -> 1.0 over gen7-goriya/r1).

## boss-aquamentus@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1_35s | train `2.0.6.0` | – | 5 | 3% | 10% | 14% | 47% | 4.1 | | 55% | 1.9 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 2% | 49% | 4.5 | 0.00 | 47% | 2.1 | alive 1 (1-1) | |
| 7_2aw | train `2.0.6.0` | – | 9 | 20% | 24% | 36% | 26% | 5.6 | | 72% | 1.1 |  |  |
| | chains `2.0.6.1` | 2807 | 9 | 0% | 0% | 6% | 21% | 7.6 | 0.00 | 46% | 2.2 | alive 1 (1-1) | |

## boss-digdogger@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, 0.45], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `free`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 5_24e | train `2.0.6.0` | – | 8 | 10% | 30% | 70% | 5% | 3.5 | | 11% | 4.0 |  |  |
| | chains `2.0.6.1` | 2829 | 8 | 3% | 8% | 35% | 14% | 5.1 | 0.03 | 5% | 4.0 | alive 1 (1-1) | |
| 7_39s | train `2.0.6.0` | – | 9 | 0% | 17% | 51% | 22% | 5.4 | | 21% | 1.9 |  |  |
| | chains `2.0.6.1` | 2844 | 9 | 0% | 0% | 0% | 59% | 8.4 | 0.19 | 60% | 1.3 | alive 1 (1-1) | |
| 7_1cw | train `2.0.6.0` | – | 9 | 0% | 17% | 56% | 18% | 5.0 | | 2% | 4.5 |  |  |
| | chains `2.0.6.1` | 2843 | 9 | 0% | 0% | 4% | 55% | 8.1 | 0.22 | 0% | 5.1 | alive 1 (0-1) | |

## boss-dodongo@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `free`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2_0es | train `2.0.6.0` | – | 7 | 2% | 6% | 13% | 62% | 6.0 | | 2% | 5.9 |  |  |
| | chains `2.0.6.1` | 2884 | 7 | 0% | 0% | 0% | 77% | 6.7 | 0.00 | 0% | 6.5 | alive 1 (1-1) | |

## boss-gleeok@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.25, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `never`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 4_13w | train `2.0.6.0` | – | 4 | 11% | 23% | 23% | 39% | 3.0 | | 55% | 1.3 |  |  |
| | chains `2.0.6.1` | 2922 | 4 | 1% | 7% | 7% | 42% | 3.4 | 0.15 | 44% | 1.3 | alive 2 (2-2) | |
| 8_3cs | train `2.0.6.0` | – | 13 | 0% | 2% | 20% | 31% | 9.8 | | 2% | 5.7 |  |  |
| | chains `2.0.6.1` | 2785 | 13 | 0% | 0% | 9% | 25% | 10.6 | 0.12 | 0% | 6.6 | alive 4 (4-4) | |

## boss-gohma@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 6_1cs | train `2.0.6.0` | – | 12 | 0% | 2% | 19% | 38% | 9.3 | | 12% | 5.1 |  |  |
| | chains `2.0.6.1` | 2788 | 12 | 0% | 1% | 12% | 26% | 9.5 | 0.00 | 8% | 5.8 | alive 1 (1-1) | |

## boss-manhandla@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `free`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_4dw | train `2.0.6.0` | – | 3 | 13% | 34% | 20% | 55% | 2.4 | | 4% | 5.4 |  |  |
| | chains `2.0.6.1` | 2972 | 3 | 4% | 24% | 8% | 61% | 2.6 | 0.05 | 1% | 5.8 | alive 1 (1-1) | |
| 8_6es | train `2.0.6.0` | – | 13 | 0% | 1% | 11% | 64% | 11.5 | | 12% | 5.2 |  |  |
| | chains `2.0.6.1` | 2788 | 13 | 0% | 0% | 0% | 80% | 12.9 | 0.10 | 8% | 5.9 | alive 1 (1-1) | |

## d2-rope@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2_7ds | train `2.0.6.0` | – | 7 | 2% | 6% | 13% | 59% | 6.1 | | 58% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 67% | 6.7 | 0.00 | 58% | 1.2 | alive 0 (0-0) | |
| 2_7ew | train `2.0.6.0` | – | 7 | 2% | 6% | 13% | 59% | 6.1 | | 58% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 67% | 6.7 | 0.03 | 58% | 1.2 | alive 5 (5-5) | |
| 2_6es | train `2.0.6.0` | – | 7 | 2% | 6% | 12% | 63% | 6.1 | | 58% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 71% | 6.7 | 0.00 | 58% | 1.2 | alive 3 (3-3) | |
| 2_4es | train `2.0.6.0` | – | 7 | 2% | 6% | 13% | 51% | 6.0 | | 56% | 1.5 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 53% | 6.6 | 0.01 | 57% | 1.3 | alive 5 (5-5) | |
| 2_2es | train `2.0.6.0` | – | 7 | 2% | 6% | 13% | 56% | 6.0 | | 58% | 1.5 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 60% | 6.6 | 0.02 | 59% | 1.4 | alive 8 (8-8) | |
| 2_0de | train `2.0.6.0` | – | 8 | 2% | 5% | 13% | 62% | 6.9 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 78% | 7.7 | 0.00 | 0% | 7.3 | alive 0 (0-0) | |

## darknut@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `free`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_5bs | train `2.0.6.0` | – | 3 | 10% | 22% | 15% | 72% | 2.6 | | 82% | 0.8 |  |  |
| | chains `2.0.6.1` | 3000 | 3 | 0% | 5% | 0% | 94% | 2.9 | 0.21 | 100% | 0.0 | alive 3 (3-3) | |
| 3_59n | train `2.0.6.0` | – | 3 | 11% | 31% | 17% | 61% | 2.5 | | 2% | 4.8 |  |  |
| | chains `2.0.6.1` | 2997 | 3 | 3% | 23% | 5% | 67% | 2.7 | 0.09 | 0% | 5.3 | alive 5 (1-5) | |
| 3_69n | train `2.0.6.0` | – | 3 | 11% | 28% | 17% | 66% | 2.5 | | 2% | 4.9 |  |  |
| | chains `2.0.6.1` | 2984 | 3 | 2% | 14% | 3% | 82% | 2.8 | 0.01 | 0% | 5.5 | alive 8 (8-8) | |
| 3_69c | train `2.0.6.0` | – | 3 | 12% | 29% | 18% | 60% | 2.5 | | 2% | 4.9 |  |  |
| | chains `2.0.6.1` | 2979 | 3 | 2% | 16% | 6% | 72% | 2.7 | 0.00 | 0% | 5.5 | alive 8 (8-8) | |
| 3_59s | train `2.0.6.0` | – | 3 | 12% | 29% | 18% | 60% | 2.5 | | 2% | 4.9 |  |  |
| | chains `2.0.6.1` | 2979 | 3 | 2% | 16% | 6% | 72% | 2.7 | 0.00 | 0% | 5.5 | alive 0 (0-0) | |
| 3_5bw | train `2.0.6.0` | – | 3 | 12% | 29% | 18% | 60% | 2.5 | | 2% | 4.9 |  |  |
| | chains `2.0.6.1` | 2979 | 3 | 2% | 16% | 6% | 72% | 2.7 | 0.10 | 0% | 5.5 | alive 2 (1-3) | |
| 3_5cw | train `2.0.6.0` | – | 3 | 13% | 33% | 20% | 57% | 2.4 | | 2% | 6.3 |  |  |
| | chains `2.0.6.1` | 2961 | 3 | 3% | 22% | 7% | 68% | 2.7 | 0.02 | 0% | 7.0 | alive 3 (3-3) | |
| 5_64e | train `2.0.6.0` | – | 8 | 2% | 5% | 13% | 48% | 6.7 | | 4% | 5.2 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 1% | 63% | 7.5 | 0.00 | 1% | 5.7 | alive 5 (5-5) | |
| 5_06c | train `2.0.6.0` | – | 8 | 2% | 5% | 13% | 46% | 6.7 | | 4% | 5.2 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 1% | 53% | 7.5 | 0.00 | 1% | 5.7 | alive 0 (0-0) | |
| 5_06w | train `2.0.6.0` | – | 8 | 2% | 6% | 16% | 49% | 6.5 | | 70% | 1.1 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 3% | 63% | 7.4 | 0.00 | 71% | 0.7 | alive 0 (0-0) | |
| 5_64c | train `2.0.6.0` | – | 8 | 2% | 6% | 16% | 48% | 6.5 | | 70% | 1.1 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 3% | 52% | 7.3 | 0.32 | 71% | 0.7 | alive 5 (5-5) | |
| 5_37s | train `2.0.6.0` | – | 8 | 3% | 8% | 25% | 36% | 5.9 | | 11% | 4.0 |  |  |
| | chains `2.0.6.1` | 2853 | 8 | 0% | 4% | 25% | 26% | 5.8 | 0.45 | 5% | 4.0 | alive 3 (3-3) | |
| 8_5es | train `2.0.6.0` | – | 13 | 0% | 1% | 11% | 59% | 11.4 | | 12% | 4.6 |  |  |
| | chains `2.0.6.1` | 2793 | 13 | 0% | 0% | 0% | 72% | 12.8 | 1.22 | 9% | 5.1 | alive 5 (0-5) | |
| 8_4es | train `2.0.6.0` | – | 13 | 0% | 1% | 12% | 46% | 11.0 | | 12% | 3.6 |  |  |
| | chains `2.0.6.1` | 2788 | 13 | 0% | 0% | 1% | 36% | 11.6 | 0.85 | 9% | 5.2 | alive 6 (6-6) | |
| 8_3es | train `2.0.6.0` | – | 13 | 0% | 1% | 13% | 39% | 10.6 | | 12% | 3.7 |  |  |
| | chains `2.0.6.1` | 2787 | 13 | 0% | 0% | 4% | 23% | 10.8 | 0.69 | 9% | 5.2 | alive 6 (6-6) | |
| 8_3fw | train `2.0.6.0` | – | 13 | 0% | 1% | 14% | 44% | 10.6 | | 12% | 2.7 |  | 2.0.6.1: arrives with 5.2 bombs on average (9% with none), the draw 2.7 (12%) |
| | chains `2.0.6.1` | 2786 | 13 | 0% | 0% | 7% | 33% | 10.9 | 0.41 | 9% | 5.2 | alive 6 (6-6) | |

## darknut@d3first[5x05]

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `free`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 5_05e | train `2.0.6.0` | – | 8 | 2% | 5% | 13% | 46% | 6.7 | | 4% | 5.2 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 1% | 53% | 7.5 | 0.31 | 1% | 5.7 | alive 6 (6-6) | |
| 5_05c | train `2.0.6.0` | – | 8 | 2% | 6% | 16% | 49% | 6.5 | | 70% | 1.1 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 3% | 63% | 7.4 | 0.00 | 71% | 0.7 | alive 0 (0-0) | |

## dodongo-crossing@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `required`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 5_56s | train `2.0.6.0` | – | 8 | 2% | 7% | 22% | 38% | 6.1 | | 11% | 4.0 |  |  |
| | chains `2.0.6.1` | 2866 | 8 | 0% | 3% | 22% | 28% | 6.0 | 0.00 | 5% | 4.0 | alive 3 (3-3) | |
| 7_0cs | train `2.0.6.0` | – | 9 | 0% | 4% | 19% | 37% | 7.0 | | 2% | 2.8 |  |  |
| | chains `2.0.6.1` | 2839 | 9 | 0% | 0% | 4% | 37% | 7.9 | 0.02 | 0% | 3.6 | alive 3 (3-3) | |

## equipment-room@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_0fcave | train `2.0.6.0` | – | 3 | 12% | 29% | 17% | 65% | 2.5 | | 2% | 4.9 |  |  |
| | chains `2.0.6.1` | 2981 | 3 | 2% | 14% | 3% | 81% | 2.8 | 0.07 | 0% | 5.5 | alive 4 (4-4) | |
| 4_60cave | train `2.0.6.0` | – | 4 | 7% | 15% | 15% | 62% | 3.4 | | 15% | 2.6 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 3% | 3% | 71% | 3.7 | 0.08 | 8% | 3.2 | alive 4 (4-4) | |
| 1_7fcave | train `2.0.6.0` | – | 5 | 3% | 10% | 13% | 53% | 4.2 | | 56% | 1.8 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 62% | 4.7 | 0.08 | 48% | 2.1 | alive 4 (4-4) | |
| 5_07cave | train `2.0.6.0` | – | 8 | 2% | 5% | 13% | 48% | 6.7 | | 4% | 5.2 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 1% | 63% | 7.5 | 0.07 | 1% | 5.7 | alive 4 (4-4) | |
| 5_04cave | train `2.0.6.0` | – | 8 | 2% | 6% | 16% | 53% | 6.6 | | 70% | 1.1 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 3% | 73% | 7.5 | 0.09 | 71% | 0.8 | alive 4 (4-4) | |
| 5_07cave_v2 | train `2.0.6.0` | – | 8 | 2% | 6% | 16% | 49% | 6.5 | | 70% | 1.1 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 3% | 63% | 7.4 | 0.08 | 71% | 0.7 | alive 4 (4-4) | |
| 7_4acave | train `2.0.6.0` | – | 9 | 0% | 4% | 16% | 33% | 7.0 | | 64% | 1.3 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 2% | 37% | 7.9 | 0.16 | 69% | 0.9 | alive 4 (4-4) | |
| 7_7bcave | train `2.0.6.0` | – | 9 | 0% | 4% | 18% | 38% | 7.1 | | 15% | 1.9 |  |  |
| | chains `2.0.6.1` | 2808 | 9 | 0% | 0% | 5% | 39% | 7.9 | 0.15 | 12% | 2.4 | alive 4 (4-4) | |
| 6_08cave | train `2.0.6.0` | – | 12 | 0% | 2% | 19% | 38% | 9.3 | | 18% | 4.3 |  |  |
| | chains `2.0.6.1` | 2792 | 12 | 0% | 1% | 10% | 34% | 9.7 | 0.25 | 14% | 4.8 | alive 4 (4-4) | |
| 8_2fcave | train `2.0.6.0` | – | 13 | 0% | 1% | 15% | 45% | 10.6 | | 2% | 6.5 |  |  |
| | chains `2.0.6.1` | 2778 | 13 | 0% | 0% | 8% | 34% | 10.8 | 0.17 | 0% | 7.6 | alive 4 (4-4) | |
| 9_60cave | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 51% | 12.1 | | 3% | 4.0 |  |  |
| | chains `2.0.6.1` | 2781 | 14 | 0% | 0% | 0% | 48% | 13.3 | 0.10 | 1% | 4.6 | alive 4 (4-4) | |
| 9_70cave | train `2.0.6.0` | – | 14 | 0% | 1% | 16% | 35% | 10.9 | | 3% | 4.6 |  |  |
| | chains `2.0.6.1` | 2776 | 14 | 0% | 0% | 7% | 24% | 11.2 | 0.13 | 2% | 4.5 | alive 4 (4-4) | |
| 9_75cave | train `2.0.6.0` | – | 14 | 0% | 1% | 16% | 35% | 10.9 | | 3% | 4.6 |  |  |
| | chains `2.0.6.1` | 2776 | 14 | 0% | 0% | 6% | 22% | 11.3 | 0.17 | 2% | 4.5 | alive 4 (4-4) | |
| 9_4fcave | train `2.0.6.0` | – | 14 | 1% | 2% | 26% | 32% | 10.1 | | 7% | 4.1 |  | 2.0.6.1: 50% of resets from the chain_hp table, whose 3664 entries here average 9.3♥ (13% full); arrivals 10.5♥ (18% full) |
| | chains `2.0.6.1` | 2754 | 14 | 0% | 1% | 15% | 18% | 10.5 | 0.16 | 6% | 4.1 | alive 4 (4-4) | |
| 9_75cave_v2 | train `2.0.6.0` | – | 14 | 1% | 3% | 27% | 31% | 10.0 | | 7% | 4.1 |  | 2.0.6.1: 50% of resets from the chain_hp table, whose 3656 entries here average 9.1♥ (12% full); arrivals 10.3♥ (14% full) |
| | chains `2.0.6.1` | 2753 | 14 | 0% | 1% | 16% | 14% | 10.3 | 0.14 | 6% | 4.1 | alive 4 (4-4) | |
| 9_67cave | train `2.0.6.0` | – | 14 | 1% | 4% | 34% | 27% | 9.3 | | 11% | 4.0 |  | 2.0.6.1: 50% of resets from the chain_hp table, whose 3467 entries here average 7.7♥ (4% full); arrivals 8.7♥ (6% full) |
| | chains `2.0.6.1` | 2717 | 14 | 1% | 2% | 32% | 6% | 8.7 | 0.16 | 10% | 4.0 | alive 4 (4-4) | |
| 9_77cave | train `2.0.6.0` | – | 14 | 1% | 5% | 37% | 26% | 9.0 | | 19% | 3.3 |  |  |
| | chains `2.0.6.1` | 2695 | 14 | 1% | 3% | 39% | 3% | 8.1 | 0.09 | 18% | 3.1 | alive 4 (4-4) | |

## ganon@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.07, 0.6], "full_hp": 0.0, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `never`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 9_42s | train `2.0.6.0` | – | 14 | 5% | 13% | 67% | 1% | 5.9 | | 19% | 3.3 |  |  |
| | chains `2.0.6.1` | 2684 | 14 | 1% | 4% | 43% | 3% | 7.9 | 0.05 | 18% | 3.1 | alive 1 (1-1) | |
| 9_32s | train `2.0.6.0` | – | 14 | 5% | 14% | 69% | 1% | 5.8 | | 19% | 3.3 |  | 2.0.6.1: 50% of resets from the chain_hp table, whose 3333 entries here average 6.8♥ (2% full); arrivals 7.8♥ (3% full) |
| | chains `2.0.6.1` | 2684 | 14 | 1% | 4% | 43% | 3% | 7.8 | 0.00 | 18% | 3.1 | alive 0 (0-0) | |

## gibdo@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `required`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 5_76s | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 54% | 6.9 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 71% | 7.8 | 0.00 | 0% | 7.3 | alive 0 (0-0) | |
| 5_66s | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 54% | 6.9 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 71% | 7.8 | 0.02 | 0% | 7.3 | alive 3 (3-3) | |
| 5_65e | train `2.0.6.0` | – | 8 | 2% | 5% | 13% | 53% | 6.9 | | 3% | 5.7 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 71% | 7.8 | 0.26 | 1% | 6.4 | alive 5 (5-5) | |
| 5_65w | train `2.0.6.0` | – | 8 | 2% | 7% | 18% | 44% | 6.3 | | 70% | 1.1 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 1% | 5% | 45% | 7.0 | 1.09 | 71% | 0.7 | alive 4 (1-5) | |
| 5_66w | train `2.0.6.0` | – | 8 | 2% | 7% | 22% | 38% | 6.0 | | 10% | 3.8 |  |  |
| | chains `2.0.6.1` | 2868 | 8 | 0% | 3% | 22% | 27% | 5.9 | 0.04 | 5% | 4.3 | alive 3 (1-3) | |
| 5_47s | train `2.0.6.0` | – | 8 | 2% | 7% | 22% | 38% | 6.1 | | 11% | 4.0 |  |  |
| | chains `2.0.6.1` | 2866 | 8 | 0% | 3% | 22% | 28% | 6.0 | 0.17 | 5% | 4.0 | alive 5 (5-5) | |
| 5_26e | train `2.0.6.0` | – | 8 | 3% | 9% | 27% | 31% | 5.7 | | 11% | 4.0 |  |  |
| | chains `2.0.6.1` | 2850 | 8 | 2% | 6% | 29% | 15% | 5.4 | 0.15 | 5% | 4.0 | alive 5 (5-5) | |
| 5_14s | train `2.0.6.0` | – | 9 | 0% | 5% | 28% | 29% | 6.3 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 3% | 26% | 13% | 6.1 | 0.00 | 12% | 2.1 | alive 0 (0-0) | |

## goriya@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `free`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1_23s | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 56% | 4.3 | | 67% | 1.2 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 65% | 4.8 | 0.12 | 63% | 0.9 | alive 3 (3-3) | |
| 1_23w | train `2.0.6.0` | – | 5 | 3% | 10% | 13% | 50% | 4.2 | | 56% | 1.8 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 1% | 55% | 4.6 | 0.00 | 48% | 2.1 | alive 0 (0-0) | |
| 1_44w | train `2.0.6.0` | – | 5 | 3% | 10% | 13% | 50% | 4.2 | | 56% | 1.8 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 1% | 54% | 4.6 | 0.11 | 48% | 2.1 | alive 3 (3-3) | |
| 2_5es | train `2.0.6.0` | – | 7 | 2% | 6% | 12% | 63% | 6.1 | | 58% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 71% | 6.7 | 0.18 | 58% | 1.2 | alive 5 (5-5) | |
| 2_1es | train `2.0.6.0` | – | 7 | 2% | 6% | 13% | 66% | 6.1 | | 58% | 1.5 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 79% | 6.8 | 0.11 | 59% | 1.4 | alive 5 (5-5) | |
| 7_79s | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 49% | 7.8 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 58% | 8.6 | 0.00 | 12% | 2.1 | alive 0 (0-0) | |
| 7_69s | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 49% | 7.8 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2844 | 9 | 0% | 0% | 0% | 57% | 8.6 | 0.11 | 12% | 2.2 | alive 5 (5-5) | |
| 7_59s | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 42% | 7.7 | | 21% | 1.9 |  |  |
| | chains `2.0.6.1` | 2844 | 9 | 0% | 0% | 0% | 48% | 8.5 | 0.03 | 60% | 1.3 | alive 6 (6-6) | |
| 7_49s | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 40% | 7.6 | | 21% | 2.0 |  |  |
| | chains `2.0.6.1` | 2862 | 9 | 0% | 0% | 0% | 46% | 8.5 | 0.19 | 60% | 1.3 | alive 6 (0-6) | |
| 7_38e | train `2.0.6.0` | – | 9 | 0% | 3% | 13% | 44% | 7.4 | | 21% | 1.9 |  |  |
| | chains `2.0.6.1` | 2844 | 9 | 0% | 0% | 1% | 46% | 8.3 | 0.06 | 60% | 1.3 | alive 6 (6-6) | |
| 7_28s | train `2.0.6.0` | – | 9 | 0% | 3% | 14% | 42% | 7.3 | | 22% | 2.0 |  |  |
| | chains `2.0.6.1` | 2844 | 9 | 0% | 0% | 1% | 46% | 8.2 | 0.00 | 60% | 1.3 | alive 0 (0-0) | |
| 7_18s | train `2.0.6.0` | – | 9 | 0% | 3% | 14% | 43% | 7.3 | | 22% | 1.9 |  |  |
| | chains `2.0.6.1` | 2844 | 9 | 0% | 0% | 1% | 46% | 8.2 | 0.04 | 60% | 1.3 | alive 6 (4-6) | |
| 7_19w | train `2.0.6.0` | – | 9 | 0% | 3% | 14% | 40% | 7.3 | | 22% | 1.9 |  |  |
| | chains `2.0.6.1` | 2844 | 9 | 0% | 0% | 1% | 44% | 8.2 | 0.25 | 60% | 1.3 | alive 6 (4-6) | |
| 7_1aw | train `2.0.6.0` | – | 9 | 0% | 4% | 16% | 36% | 7.1 | | 64% | 1.3 |  |  |
| | chains `2.0.6.1` | 2844 | 9 | 0% | 0% | 2% | 37% | 7.9 | 0.07 | 69% | 0.9 | alive 6 (3-6) | |
| 7_1ac | train `2.0.6.0` | – | 9 | 0% | 4% | 17% | 32% | 6.9 | | 64% | 1.3 |  |  |
| | chains `2.0.6.1` | 2827 | 9 | 0% | 0% | 2% | 28% | 7.7 | 0.27 | 69% | 0.9 | alive 6 (3-6) | |
| 7_29c | train `2.0.6.0` | – | 9 | 0% | 4% | 19% | 37% | 7.0 | | 15% | 1.9 |  |  |
| | chains `2.0.6.1` | 2809 | 9 | 0% | 0% | 5% | 26% | 7.8 | 0.25 | 12% | 2.4 | alive 6 (6-6) | |
| 7_2bw | train `2.0.6.0` | – | 10 | 0% | 3% | 19% | 31% | 7.6 | | 64% | 1.3 |  |  |
| | chains `2.0.6.1` | 2807 | 10 | 0% | 0% | 5% | 15% | 8.3 | 0.00 | 46% | 1.8 | alive 0 (0-0) | |

## goriya@d3first[7x1b]

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0, "room_bombs": {"(7, 0x1b, W)": [6, 8]}}`, items.bombs `free`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 7_1bw | train `2.0.6.0` | – | 9 | 0% | 4% | 20% | 29% | 6.7 | | 49% | 2.7 |  |  |
| | chains `2.0.6.1` | 2847 | 9 | 0% | 0% | 4% | 20% | 7.5 | 0.18 | 60% | 1.3 | alive 6 (5-6) | |

## lanmola@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `free`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 9_55e | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 51% | 12.1 | | 3% | 4.0 |  |  |
| | chains `2.0.6.1` | 2779 | 14 | 0% | 0% | 0% | 48% | 13.3 | 0.00 | 1% | 4.6 | alive 1 (1-1) | |

## like-like@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 4_32w | train `2.0.6.0` | – | 4 | 7% | 15% | 15% | 64% | 3.4 | | 14% | 3.2 |  |  |
| | chains `2.0.6.1` | 2925 | 4 | 0% | 1% | 1% | 75% | 3.8 | 0.10 | 8% | 4.1 | alive 4 (4-4) | |
| 4_32c | train `2.0.6.0` | – | 4 | 7% | 15% | 15% | 58% | 3.3 | | 15% | 2.6 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 4% | 4% | 61% | 3.6 | 0.01 | 8% | 3.2 | alive 2 (1-2) | |
| 6_1dc | train `2.0.6.0` | – | 12 | 0% | 2% | 19% | 37% | 9.2 | | 18% | 4.3 |  |  |
| | chains `2.0.6.1` | 2792 | 12 | 0% | 1% | 12% | 21% | 9.5 | 0.00 | 14% | 4.8 | alive 4 (4-4) | |
| 9_56s | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 49% | 12.1 | | 2% | 5.0 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 44% | 13.4 | 0.16 | 0% | 5.7 | alive 4 (4-4) | |
| 9_14c | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 49% | 12.1 | | 3% | 4.0 |  |  |
| | chains `2.0.6.1` | 2781 | 14 | 0% | 0% | 0% | 40% | 13.2 | 0.02 | 1% | 4.6 | alive 5 (5-5) | |
| 9_51s | train `2.0.6.0` | – | 14 | 1% | 3% | 29% | 29% | 9.8 | | 7% | 4.1 |  |  |
| | chains `2.0.6.1` | 2748 | 14 | 0% | 1% | 22% | 8% | 9.6 | 0.13 | 6% | 4.1 | alive 6 (6-6) | |
| 9_41s | train `2.0.6.0` | – | 14 | 1% | 3% | 29% | 29% | 9.7 | | 7% | 4.1 |  |  |
| | chains `2.0.6.1` | 2747 | 14 | 0% | 1% | 23% | 6% | 9.5 | 0.00 | 6% | 4.1 | alive 4 (4-4) | |
| 9_03e | train `2.0.6.0` | – | 14 | 1% | 5% | 37% | 26% | 9.0 | | 19% | 3.3 |  |  |
| | chains `2.0.6.1` | 2695 | 14 | 1% | 3% | 39% | 3% | 8.1 | 0.00 | 18% | 3.1 | alive 4 (4-4) | |

## moldorm@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `free`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2_3es | train `2.0.6.0` | – | 7 | 2% | 6% | 13% | 56% | 6.0 | | 56% | 1.5 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 62% | 6.6 | 0.10 | 57% | 1.3 | alive 1 (1-1) | |

## ow-boulder@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_17s | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 65% | 12.4 | | 2% | 5.8 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 87% | 13.9 | 0.20 | 0% | 6.7 | alive 0 (0-0) | |

## ow-ghini@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_31r | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 47% | 10.5 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 47% | 11.6 | 0.00 | 44% | 1.9 | alive 1 (1-1) | |
| 0_21s | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 47% | 10.5 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 47% | 11.6 | 0.00 | 44% | 1.9 | alive 1 (1-1) | |
| 0_21cave | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 47% | 10.5 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 47% | 11.6 | 0.00 | 44% | 1.9 | alive 0 (0-0) | |
| 0_21c | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 47% | 10.5 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 47% | 11.6 | 0.00 | 44% | 1.9 | alive 1 (1-1) | |
| 0_31n | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 47% | 10.5 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 47% | 11.6 | 0.00 | 44% | 1.9 | alive 1 (1-1) | |

## ow-leever@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_75e | train `2.0.6.0` | – | 3 | 10% | 20% | 15% | 75% | 2.6 | | 82% | 0.8 |  |  |
| | chains `2.0.6.1` | 3000 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 6 (6-6) | |
| 0_48w | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 69% | 4.4 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 96% | 5.0 | 0.01 | 43% | 1.4 | alive 4 (4-4) | |
| 0_29w | train `2.0.6.0` | – | 6 | 2% | 8% | 12% | 67% | 5.3 | | 55% | 1.7 |  |  |
| | chains `2.0.6.1` | 2880 | 6 | 0% | 0% | 0% | 83% | 5.9 | 0.00 | 47% | 1.7 | alive 4 (4-4) | |
| 0_2aw | train `2.0.6.0` | – | 6 | 2% | 8% | 12% | 67% | 5.3 | | 55% | 1.7 |  |  |
| | chains `2.0.6.1` | 2880 | 6 | 0% | 0% | 0% | 83% | 5.9 | 0.00 | 47% | 1.7 | alive 6 (6-6) | |
| 0_2bw | train `2.0.6.0` | – | 6 | 2% | 8% | 12% | 67% | 5.3 | | 55% | 1.7 |  |  |
| | chains `2.0.6.1` | 2880 | 6 | 0% | 0% | 0% | 83% | 5.9 | 0.00 | 47% | 1.7 | alive 6 (6-6) | |
| 0_0be | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 54% | 6.9 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 71% | 7.8 | 0.00 | 0% | 7.3 | alive 1 (1-1) | |
| 0_0bc | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 75% | 8.0 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 100% | 9.0 | 0.01 | 12% | 2.1 | alive 1 (1-1) | |
| 0_34r | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 69% | 8.0 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 90% | 8.9 | 0.14 | 12% | 2.1 | alive 4 (4-4) | |
| 0_34cave | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 64% | 7.9 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 79% | 8.8 | 0.00 | 12% | 2.1 | alive 0 (0-0) | |
| 0_34c | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 64% | 7.9 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 79% | 8.8 | 0.00 | 12% | 2.1 | alive 4 (2-4) | |

## ow-lynel@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_50e | train `2.0.6.0` | – | 10 | 0% | 3% | 12% | 73% | 8.9 | | 64% | 1.3 |  |  |
| | chains `2.0.6.1` | 2807 | 10 | 0% | 0% | 0% | 96% | 10.0 | 0.00 | 46% | 1.8 | alive 5 (5-5) | |
| 0_60n | train `2.0.6.0` | – | 10 | 0% | 3% | 12% | 73% | 8.9 | | 64% | 1.3 |  |  |
| | chains `2.0.6.1` | 2807 | 10 | 0% | 0% | 0% | 95% | 10.0 | 0.00 | 46% | 1.8 | alive 6 (6-6) | |
| 0_32w | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 47% | 10.5 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 47% | 11.6 | 0.22 | 44% | 1.9 | alive 6 (6-6) | |
| 0_22s | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 41% | 10.3 | | 62% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 34% | 11.3 | 0.00 | 44% | 1.9 | alive 1 (1-1) | |
| 0_22c | train `2.0.6.0` | – | 13 | 0% | 1% | 11% | 75% | 11.6 | | 12% | 5.1 |  |  |
| | chains `2.0.6.1` | 2788 | 13 | 0% | 0% | 0% | 100% | 13.0 | 0.00 | 8% | 5.8 | alive 1 (1-1) | |
| 0_07s | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 54% | 12.3 | | 2% | 5.8 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 55% | 13.7 | 0.03 | 0% | 6.7 | alive 1 (1-1) | |
| 0_06e | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 52% | 12.3 | | 2% | 5.8 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 54% | 13.7 | 0.00 | 0% | 6.7 | alive 6 (6-6) | |
| 0_05e | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 52% | 12.3 | | 2% | 5.8 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 54% | 13.7 | 0.31 | 0% | 6.7 | alive 6 (6-6) | |

## ow-moblin@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_73e | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 75% | 3.5 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 100% | 4.0 | 0.00 | 8% | 5.4 | alive 4 (4-4) | |
| 0_63s | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 75% | 3.5 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 100% | 4.0 | 0.00 | 8% | 5.4 | alive 6 (6-6) | |
| 0_3dn | train `2.0.6.0` | – | 7 | 2% | 6% | 12% | 68% | 6.1 | | 59% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 84% | 6.9 | 0.07 | 59% | 1.2 | alive 4 (4-4) | |
| 0_3dcave | train `2.0.6.0` | – | 7 | 2% | 6% | 12% | 67% | 6.1 | | 59% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 83% | 6.8 | 0.00 | 59% | 1.2 | alive 0 (0-0) | |
| 0_3dc | train `2.0.6.0` | – | 7 | 2% | 6% | 12% | 67% | 6.1 | | 59% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 83% | 6.8 | 0.07 | 59% | 1.2 | alive 4 (4-4) | |
| 0_4dn | train `2.0.6.0` | – | 7 | 2% | 6% | 13% | 63% | 6.1 | | 59% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 71% | 6.7 | 0.00 | 59% | 1.2 | alive 4 (4-4) | |
| 0_4dw | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 69% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 90% | 7.9 | 0.00 | 0% | 7.3 | alive 4 (4-4) | |
| 0_3ds | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 69% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 90% | 7.9 | 0.03 | 0% | 7.3 | alive 4 (4-4) | |
| 0_53e | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 60% | 7.9 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 74% | 8.8 | 0.12 | 12% | 2.1 | alive 5 (5-5) | |
| 0_52e | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 50% | 7.8 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 60% | 8.7 | 0.05 | 12% | 2.1 | alive 4 (4-4) | |
| 0_42s | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 49% | 7.8 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 58% | 8.6 | 0.00 | 12% | 2.1 | alive 1 (1-1) | |
| 0_42c | train `2.0.6.0` | – | 10 | 0% | 3% | 12% | 75% | 8.9 | | 64% | 1.3 |  |  |
| | chains `2.0.6.1` | 2807 | 10 | 0% | 0% | 0% | 100% | 10.0 | 0.01 | 46% | 1.8 | alive 1 (1-1) | |
| 0_52n | train `2.0.6.0` | – | 10 | 0% | 3% | 12% | 74% | 8.9 | | 64% | 1.3 |  |  |
| | chains `2.0.6.1` | 2807 | 10 | 0% | 0% | 0% | 97% | 10.0 | 0.01 | 46% | 1.8 | alive 4 (3-4) | |
| 0_51e | train `2.0.6.0` | – | 10 | 0% | 3% | 12% | 73% | 8.9 | | 64% | 1.3 |  |  |
| | chains `2.0.6.1` | 2807 | 10 | 0% | 0% | 0% | 96% | 10.0 | 0.00 | 46% | 1.8 | alive 5 (5-5) | |
| 0_4dw_v2 | train `2.0.6.0` | – | 13 | 0% | 1% | 11% | 69% | 11.5 | | 12% | 5.2 |  |  |
| | chains `2.0.6.1` | 2788 | 13 | 0% | 0% | 0% | 90% | 12.9 | 0.00 | 8% | 5.8 | alive 4 (4-4) | |
| 0_5dn | train `2.0.6.0` | – | 13 | 0% | 1% | 11% | 69% | 11.5 | | 12% | 5.2 |  |  |
| | chains `2.0.6.1` | 2788 | 13 | 0% | 0% | 0% | 90% | 12.9 | 0.06 | 8% | 5.8 | alive 4 (4-4) | |
| 0_6dn | train `2.0.6.0` | – | 13 | 0% | 1% | 11% | 64% | 11.5 | | 12% | 5.2 |  |  |
| | chains `2.0.6.1` | 2788 | 13 | 0% | 0% | 0% | 80% | 12.9 | 0.00 | 8% | 5.9 | alive 4 (4-4) | |
| 0_6dc | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 75% | 12.4 | | 2% | 5.7 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 100% | 14.0 | 0.00 | 0% | 6.6 | alive 4 (3-4) | |

## ow-octorok@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `required`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_64w | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 75% | 3.5 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 100% | 4.0 | 0.00 | 8% | 5.4 | alive 5 (5-5) | |
| 0_37e | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 53% | 4.3 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 69% | 4.8 | 0.00 | 44% | 1.4 | alive 1 (1-1) | |
| 0_37c | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 54% | 4.3 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 70% | 4.8 | 0.00 | 44% | 1.4 | alive 1 (1-1) | |
| 0_37c_v2 | train `2.0.6.0` | – | 6 | 2% | 8% | 12% | 75% | 5.3 | | 55% | 1.7 |  |  |
| | chains `2.0.6.1` | 2880 | 6 | 0% | 0% | 0% | 100% | 6.0 | 0.06 | 47% | 1.7 | alive 1 (1-1) | |
| 0_4ce | train `2.0.6.0` | – | 7 | 2% | 6% | 13% | 63% | 6.1 | | 59% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 71% | 6.7 | 0.05 | 59% | 1.2 | alive 5 (5-5) | |
| 0_3cs | train `2.0.6.0` | – | 7 | 2% | 6% | 13% | 59% | 6.1 | | 58% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 67% | 6.7 | 0.00 | 58% | 1.2 | alive 1 (1-1) | |
| 0_3cc | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 75% | 7.1 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 100% | 8.0 | 0.00 | 0% | 7.3 | alive 1 (1-1) | |
| 0_4cn | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 75% | 7.1 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 100% | 8.0 | 0.06 | 0% | 7.3 | alive 4 (1-5) | |
| 0_3cr | train `2.0.6.0` | – | 13 | 0% | 1% | 11% | 75% | 11.6 | | 12% | 5.1 |  |  |
| | chains `2.0.6.1` | 2788 | 13 | 0% | 0% | 0% | 100% | 13.0 | 0.06 | 8% | 5.8 | alive 1 (1-1) | |
| 0_4cn_v2 | train `2.0.6.0` | – | 13 | 0% | 1% | 11% | 69% | 11.5 | | 12% | 5.1 |  |  |
| | chains `2.0.6.1` | 2788 | 13 | 0% | 0% | 0% | 89% | 12.9 | 0.01 | 8% | 5.8 | alive 3 (1-5) | |
| 0_37r | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 75% | 12.4 | | 2% | 5.7 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 100% | 14.0 | 0.01 | 0% | 6.6 | alive 1 (1-1) | |

## ow-peahat@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_45s | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 71% | 3.5 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 89% | 3.9 | 0.00 | 8% | 5.4 | alive 1 (1-1) | |
| 0_45c | train `2.0.6.0` | – | 5 | 3% | 9% | 12% | 75% | 4.4 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 100% | 5.0 | 0.00 | 43% | 1.4 | alive 1 (1-1) | |
| 0_28s | train `2.0.6.0` | – | 6 | 2% | 8% | 12% | 67% | 5.3 | | 55% | 1.7 |  |  |
| | chains `2.0.6.1` | 2880 | 6 | 0% | 0% | 0% | 83% | 5.9 | 0.00 | 47% | 1.7 | alive 6 (6-6) | |
| 0_1ds | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 66% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.00 | 0% | 7.3 | alive 6 (6-6) | |
| 0_1fw | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 60% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.00 | 0% | 7.3 | alive 6 (6-6) | |
| 0_1fn | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 60% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.00 | 0% | 7.3 | alive 6 (6-6) | |
| 0_1de | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 60% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.00 | 0% | 7.3 | alive 6 (6-6) | |
| 0_45r | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 74% | 8.0 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 98% | 9.0 | 0.00 | 12% | 2.1 | alive 1 (1-1) | |
| 0_28s_v2 | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 68% | 12.4 | | 2% | 5.8 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 91% | 13.9 | 0.00 | 0% | 6.7 | alive 6 (6-6) | |
| 0_27e | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 68% | 12.4 | | 2% | 5.8 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 91% | 13.9 | 0.02 | 0% | 6.7 | alive 6 (6-6) | |

## ow-start@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_77cave | train `2.0.6.0` | – | 3 | 10% | 20% | 15% | 75% | 2.6 | | 82% | 0.8 |  |  |
| | chains `2.0.6.1` | 3000 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 0 (0-0) | |
| 0_77c | train `2.0.6.0` | – | 3 | 10% | 20% | 15% | 75% | 2.6 | | 82% | 0.8 |  |  |
| | chains `2.0.6.1` | 3000 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 0 (0-0) | |
| 0_0fs | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 60% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.00 | 0% | 7.3 | alive 0 (0-0) | |
| 0_0fcave | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 60% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.00 | 0% | 7.3 | alive 0 (0-0) | |
| 0_0fc | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 60% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.00 | 0% | 7.3 | alive 0 (0-0) | |
| 0_2fs | train `2.0.6.0` | – | 11 | 0% | 3% | 12% | 52% | 9.6 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 11 | 0% | 0% | 0% | 59% | 10.7 | 0.00 | 44% | 1.9 | alive 0 (0-0) | |
| 0_2fcave | train `2.0.6.0` | – | 11 | 0% | 3% | 12% | 52% | 9.6 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 11 | 0% | 0% | 0% | 59% | 10.7 | 0.00 | 44% | 1.9 | alive 0 (0-0) | |
| 0_2fc | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 50% | 10.5 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 59% | 11.7 | 0.00 | 44% | 1.9 | alive 0 (0-0) | |

## ow-tektite@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `required`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_76e | train `2.0.6.0` | – | 3 | 10% | 20% | 15% | 75% | 2.6 | | 82% | 0.8 |  |  |
| | chains `2.0.6.1` | 3000 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 4 (4-4) | |
| 0_74e | train `2.0.6.0` | – | 3 | 10% | 20% | 15% | 75% | 2.6 | | 82% | 0.8 |  |  |
| | chains `2.0.6.1` | 3000 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 1 (1-1) | |
| 0_74c | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 75% | 3.5 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 100% | 4.0 | 0.00 | 8% | 5.4 | alive 1 (1-1) | |
| 0_2cw | train `2.0.6.0` | – | 6 | 2% | 8% | 12% | 67% | 5.3 | | 55% | 1.7 |  |  |
| | chains `2.0.6.1` | 2880 | 6 | 0% | 0% | 0% | 83% | 5.9 | 0.03 | 47% | 1.7 | alive 4 (4-4) | |
| 0_2ccave | train `2.0.6.0` | – | 6 | 2% | 8% | 12% | 67% | 5.3 | | 59% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 6 | 0% | 0% | 0% | 82% | 5.9 | 0.00 | 59% | 1.2 | alive 0 (0-0) | |
| 0_2cc | train `2.0.6.0` | – | 7 | 2% | 6% | 12% | 67% | 6.1 | | 59% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 82% | 6.9 | 0.00 | 59% | 1.2 | alive 3 (0-4) | |
| 0_1ew | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 66% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.00 | 0% | 7.3 | alive 6 (6-6) | |
| 0_1ee | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 60% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.00 | 0% | 7.3 | alive 6 (6-6) | |
| 0_0ds | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 60% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.10 | 0% | 7.3 | alive 6 (6-6) | |
| 0_0ce | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 54% | 6.9 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 71% | 7.8 | 0.00 | 0% | 7.3 | alive 6 (6-6) | |

## ow-zora@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_65w | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 75% | 3.5 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 100% | 4.0 | 0.00 | 8% | 5.4 | alive 4 (4-4) | |
| 0_55s | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 75% | 3.5 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 100% | 4.0 | 0.05 | 8% | 5.4 | alive 1 (1-1) | |
| 0_55n | train `2.0.6.0` | – | 5 | 3% | 9% | 12% | 75% | 4.4 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 100% | 5.0 | 0.01 | 43% | 1.4 | alive 1 (1-1) | |
| 0_56w | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 73% | 4.4 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 98% | 5.0 | 0.01 | 43% | 1.4 | alive 4 (4-4) | |
| 0_46s | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 69% | 4.4 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 96% | 5.0 | 0.00 | 43% | 1.4 | alive 0 (0-0) | |
| 0_47w | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 69% | 4.4 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 96% | 5.0 | 0.00 | 43% | 1.4 | alive 0 (0-0) | |
| 0_38s | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 69% | 4.4 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 94% | 5.0 | 0.14 | 43% | 1.4 | alive 6 (6-6) | |
| 0_38w | train `2.0.6.0` | – | 6 | 2% | 8% | 12% | 72% | 5.3 | | 55% | 1.7 |  |  |
| | chains `2.0.6.1` | 2880 | 6 | 0% | 0% | 0% | 88% | 5.9 | 0.04 | 47% | 1.7 | alive 6 (1-6) | |
| 0_2dw | train `2.0.6.0` | – | 7 | 2% | 6% | 12% | 68% | 6.1 | | 59% | 1.4 |  |  |
| | chains `2.0.6.1` | 2880 | 7 | 0% | 0% | 0% | 84% | 6.9 | 0.01 | 59% | 1.2 | alive 5 (5-5) | |
| 0_2ds | train `2.0.6.0` | – | 8 | 2% | 5% | 12% | 66% | 7.0 | | 3% | 6.6 |  |  |
| | chains `2.0.6.1` | 2880 | 8 | 0% | 0% | 0% | 86% | 7.9 | 0.00 | 0% | 7.3 | alive 5 (3-5) | |
| 0_55n_v2 | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 74% | 8.0 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2821 | 9 | 0% | 0% | 0% | 98% | 9.0 | 0.05 | 12% | 2.1 | alive 1 (0-1) | |
| 0_44n | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 64% | 7.9 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 79% | 8.8 | 0.00 | 12% | 2.1 | alive 4 (4-4) | |
| 0_44cave | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 64% | 7.9 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 79% | 8.8 | 0.00 | 12% | 2.1 | alive 0 (0-0) | |
| 0_44c | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 64% | 7.9 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2821 | 9 | 0% | 0% | 0% | 79% | 8.8 | 0.07 | 12% | 2.1 | alive 4 (0-4) | |
| 0_54n | train `2.0.6.0` | – | 9 | 0% | 3% | 12% | 59% | 7.9 | | 16% | 2.6 |  |  |
| | chains `2.0.6.1` | 2820 | 9 | 0% | 0% | 0% | 71% | 8.7 | 0.01 | 12% | 2.1 | alive 4 (3-4) | |
| 0_5fe | train `2.0.6.0` | – | 10 | 0% | 3% | 12% | 73% | 8.9 | | 64% | 1.3 |  |  |
| | chains `2.0.6.1` | 2807 | 10 | 0% | 0% | 0% | 95% | 10.0 | 0.00 | 46% | 1.8 | alive 5 (5-5) | |
| 0_4fs | train `2.0.6.0` | – | 11 | 0% | 3% | 12% | 59% | 9.7 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 11 | 0% | 0% | 0% | 71% | 10.8 | 0.04 | 44% | 1.9 | alive 5 (5-5) | |
| 0_3fs | train `2.0.6.0` | – | 11 | 0% | 3% | 12% | 57% | 9.6 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 11 | 0% | 0% | 0% | 67% | 10.8 | 0.08 | 44% | 1.9 | alive 1 (1-1) | |
| 0_3fn | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 50% | 10.5 | | 63% | 1.4 |  |  |
| | chains `2.0.6.1` | 2941 | 12 | 0% | 0% | 0% | 56% | 11.7 | 0.12 | 44% | 1.9 | alive 1 (0-1) | |
| 0_38w_v2 | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 74% | 12.4 | | 2% | 5.7 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 98% | 14.0 | 0.04 | 0% | 6.6 | alive 4 (1-6) | |

## patra@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `required`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 9_16w | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 49% | 12.1 | | 3% | 4.0 |  |  |
| | chains `2.0.6.1` | 2781 | 14 | 0% | 0% | 0% | 38% | 13.1 | 1.28 | 1% | 4.6 | alive 1 (1-1) | |
| 9_61e | train `2.0.6.0` | – | 14 | 0% | 1% | 16% | 35% | 10.9 | | 3% | 4.6 |  |  |
| | chains `2.0.6.1` | 2776 | 14 | 0% | 0% | 6% | 22% | 11.3 | 0.03 | 2% | 4.5 | alive 1 (1-1) | |
| 9_61c | train `2.0.6.0` | – | 14 | 1% | 3% | 27% | 30% | 10.0 | | 7% | 4.1 |  | 2.0.6.1: 50% of resets from the chain_hp table, whose 3655 entries here average 9.1♥ (11% full); arrivals 10.2♥ (10% full) |
| | chains `2.0.6.1` | 2752 | 14 | 0% | 1% | 17% | 10% | 10.2 | 0.56 | 6% | 4.1 | alive 1 (1-1) | |
| 9_52c | train `2.0.6.0` | – | 14 | 2% | 5% | 37% | 26% | 9.0 | | 19% | 3.3 |  |  |
| | chains `2.0.6.1` | 2694 | 14 | 1% | 3% | 40% | 2% | 8.0 | 0.32 | 18% | 3.1 | alive 1 (1-1) | |

## pols-voice@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `required`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 5_27s | train `2.0.6.0` | – | 8 | 3% | 9% | 27% | 31% | 5.7 | | 11% | 4.0 |  |  |
| | chains `2.0.6.1` | 2850 | 8 | 2% | 6% | 29% | 15% | 5.4 | 0.00 | 5% | 4.0 | alive 6 (6-6) | |
| 5_25e | train `2.0.6.0` | – | 8 | 3% | 10% | 33% | 30% | 5.5 | | 11% | 4.0 |  |  |
| | chains `2.0.6.1` | 2845 | 8 | 2% | 6% | 32% | 14% | 5.3 | 0.16 | 5% | 4.0 | alive 5 (5-5) | |
| 8_4cc | train `2.0.6.0` | – | 13 | 0% | 1% | 15% | 44% | 10.6 | | 2% | 6.5 |  |  |
| | chains `2.0.6.1` | 2785 | 13 | 0% | 0% | 9% | 25% | 10.7 | 0.01 | 0% | 7.6 | alive 8 (8-8) | |

## stalfos-keese-gel@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `required`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_4ae | train `2.0.6.0` | – | 3 | 11% | 31% | 17% | 62% | 2.5 | | 60% | 1.7 |  |  |
| | chains `2.0.6.1` | 2995 | 3 | 2% | 23% | 4% | 74% | 2.7 | 0.01 | 66% | 1.4 | alive 5 (5-5) | |
| 4_51s | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 70% | 3.5 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 87% | 3.9 | 0.01 | 8% | 5.4 | alive 8 (8-8) | |
| 4_21s | train `2.0.6.0` | – | 4 | 7% | 16% | 16% | 57% | 3.3 | | 15% | 2.6 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 4% | 4% | 60% | 3.6 | 0.05 | 8% | 3.2 | alive 5 (5-5) | |
| 4_01s | train `2.0.6.0` | – | 4 | 7% | 16% | 16% | 54% | 3.3 | | 53% | 1.4 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 1% | 5% | 5% | 52% | 3.5 | 0.03 | 43% | 1.4 | alive 8 (8-8) | |
| 1_73s | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 54% | 4.3 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 70% | 4.8 | 0.00 | 44% | 1.4 | alive 0 (0-0) | |
| 1_73s_v2 | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 54% | 4.3 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 70% | 4.8 | 0.00 | 44% | 1.4 | alive 0 (0-0) | |
| 1_63s | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 54% | 4.3 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 70% | 4.8 | 0.02 | 44% | 1.4 | alive 3 (3-3) | |
| 1_53s | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 53% | 4.3 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 67% | 4.8 | 0.06 | 44% | 1.4 | alive 5 (5-5) | |
| 1_43s | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 57% | 4.3 | | 66% | 1.2 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 68% | 4.8 | 0.02 | 63% | 0.9 | alive 5 (5-5) | |
| 1_33s | train `2.0.6.0` | – | 5 | 3% | 9% | 13% | 57% | 4.3 | | 66% | 1.2 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 67% | 4.8 | 0.02 | 63% | 0.9 | alive 3 (3-3) | |
| 1_33n | train `2.0.6.0` | – | 5 | 3% | 10% | 13% | 50% | 4.2 | | 56% | 1.8 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 1% | 55% | 4.6 | 0.00 | 48% | 2.1 | alive 3 (0-3) | |
| 1_43n | train `2.0.6.0` | – | 5 | 3% | 10% | 13% | 50% | 4.2 | | 56% | 1.8 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 1% | 55% | 4.6 | 0.00 | 48% | 2.1 | alive 2 (0-5) | |
| 1_36w | train `2.0.6.0` | – | 6 | 2% | 8% | 13% | 39% | 4.9 | | 55% | 1.7 |  |  |
| | chains `2.0.6.1` | 2880 | 6 | 0% | 0% | 1% | 24% | 5.2 | 0.00 | 47% | 1.7 | alive 0 (0-0) | |
| 6_79s | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 41% | 10.3 | | 62% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 34% | 11.3 | 0.00 | 44% | 1.9 | alive 0 (0-0) | |
| 6_58s | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 44% | 10.4 | | 47% | 2.3 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 37% | 11.3 | 0.43 | 34% | 2.9 | alive 8 (8-8) | |
| 6_0cs | train `2.0.6.0` | – | 13 | 0% | 1% | 16% | 41% | 10.3 | | 12% | 5.1 |  |  |
| | chains `2.0.6.1` | 2788 | 13 | 0% | 0% | 8% | 32% | 10.8 | 0.00 | 8% | 5.8 | alive 0 (0-0) | |
| 8_7es | train `2.0.6.0` | – | 13 | 0% | 1% | 11% | 64% | 11.5 | | 12% | 5.2 |  |  |
| | chains `2.0.6.1` | 2788 | 13 | 0% | 0% | 0% | 80% | 12.9 | 0.00 | 8% | 5.9 | alive 0 (0-0) | |
| 8_2cs | train `2.0.6.0` | – | 14 | 0% | 1% | 15% | 36% | 11.2 | | 2% | 5.7 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 8% | 16% | 11.2 | 0.00 | 0% | 6.6 | alive 0 (0-0) | |
| 9_76s | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 49% | 12.1 | | 2% | 5.0 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 44% | 13.4 | 0.00 | 0% | 5.7 | alive 0 (0-0) | |
| 9_66s | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 49% | 12.1 | | 2% | 5.0 |  |  |
| | chains `2.0.6.1` | 2782 | 14 | 0% | 0% | 0% | 44% | 13.4 | 0.00 | 0% | 5.7 | alive 0 (0-0) | |
| 9_06s | train `2.0.6.0` | – | 14 | 0% | 1% | 13% | 38% | 11.4 | | 2% | 5.0 |  |  |
| | chains `2.0.6.1` | 2776 | 14 | 0% | 0% | 2% | 24% | 11.9 | 0.00 | 0% | 5.1 | alive 0 (0-0) | |
| 9_62e | train `2.0.6.0` | – | 14 | 0% | 1% | 16% | 36% | 10.9 | | 3% | 4.6 |  |  |
| | chains `2.0.6.1` | 2776 | 14 | 0% | 0% | 6% | 22% | 11.3 | 0.00 | 2% | 4.5 | alive 8 (8-8) | |

## trap-room@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `required`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_5aw | train `2.0.6.0` | – | 3 | 12% | 29% | 18% | 60% | 2.5 | | 2% | 4.9 |  |  |
| | chains `2.0.6.1` | 2979 | 3 | 2% | 16% | 6% | 72% | 2.7 | 0.00 | 0% | 5.5 | alive 4 (4-4) | |
| 3_4cs | train `2.0.6.0` | – | 3 | 13% | 34% | 20% | 57% | 2.4 | | 3% | 6.2 |  |  |
| | chains `2.0.6.1` | 2970 | 3 | 4% | 24% | 8% | 66% | 2.6 | 0.03 | 0% | 7.0 | alive 2 (2-2) | |
| 4_11s | train `2.0.6.0` | – | 4 | 7% | 16% | 16% | 54% | 3.3 | | 25% | 1.9 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 1% | 5% | 5% | 52% | 3.5 | 0.00 | 15% | 2.3 | alive 0 (0-0) | |
| 4_02w | train `2.0.6.0` | – | 4 | 7% | 16% | 16% | 53% | 3.3 | | 53% | 1.4 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 1% | 5% | 5% | 46% | 3.5 | 0.00 | 43% | 1.4 | alive 0 (0-0) | |
| 1_22e | train `2.0.6.0` | – | 5 | 3% | 10% | 13% | 53% | 4.2 | | 56% | 1.8 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 0% | 62% | 4.7 | 0.00 | 48% | 2.1 | alive 0 (0-0) | |
| 1_22c | train `2.0.6.0` | – | 5 | 3% | 10% | 13% | 50% | 4.2 | | 56% | 1.8 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 1% | 55% | 4.6 | 0.00 | 48% | 2.1 | alive 0 (0-0) | |
| 6_48s | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 34% | 10.1 | | 47% | 2.3 |  |  |
| | chains `2.0.6.1` | 2806 | 12 | 0% | 0% | 0% | 18% | 10.9 | 0.00 | 34% | 2.9 | alive 0 (0-0) | |

## vire@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `free`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 4_71s | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 71% | 3.5 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 89% | 3.9 | 0.00 | 8% | 5.4 | alive 0 (0-0) | |
| 4_61s | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 71% | 3.5 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 89% | 3.9 | 0.03 | 8% | 5.4 | alive 3 (3-3) | |
| 4_50e | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 68% | 3.5 | | 13% | 4.6 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 85% | 3.9 | 0.00 | 8% | 5.4 | alive 5 (5-5) | |
| 4_30s | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 66% | 3.4 | | 13% | 4.6 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 82% | 3.9 | 0.00 | 8% | 5.4 | alive 3 (3-3) | |
| 4_31w | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 66% | 3.4 | | 13% | 4.6 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 82% | 3.9 | 0.11 | 8% | 5.4 | alive 5 (5-5) | |
| 4_31e | train `2.0.6.0` | – | 4 | 7% | 15% | 15% | 57% | 3.3 | | 15% | 2.6 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 4% | 4% | 60% | 3.6 | 0.01 | 8% | 3.2 | alive 2 (0-5) | |
| 4_12n | train `2.0.6.0` | – | 4 | 7% | 16% | 16% | 53% | 3.3 | | 53% | 1.4 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 1% | 5% | 5% | 46% | 3.5 | 0.12 | 43% | 1.4 | alive 5 (5-5) | |
| 4_03s | train `2.0.6.0` | – | 5 | 3% | 11% | 16% | 43% | 4.0 | | 53% | 1.3 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 6% | 12% | 28% | 4.0 | 0.00 | 43% | 1.4 | alive 0 (0-0) | |
| 6_39n | train `2.0.6.0` | – | 12 | 0% | 2% | 16% | 36% | 9.4 | | 35% | 2.8 |  |  |
| | chains `2.0.6.1` | 2802 | 12 | 0% | 0% | 8% | 23% | 9.7 | 0.01 | 27% | 3.1 | alive 5 (5-5) | |
| 6_2dn | train `2.0.6.0` | – | 12 | 0% | 2% | 19% | 37% | 9.2 | | 18% | 4.3 |  |  |
| | chains `2.0.6.1` | 2793 | 12 | 0% | 1% | 12% | 21% | 9.5 | 0.04 | 14% | 4.8 | alive 3 (1-3) | |

## wallmaster@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1_45w | train `2.0.6.0` | – | 5 | 3% | 10% | 14% | 47% | 4.1 | | 55% | 1.9 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 2% | 49% | 4.5 | 0.00 | 47% | 2.1 | alive 8 (8-8) | |
| 7_0dw | train `2.0.6.0` | – | 9 | 0% | 4% | 19% | 37% | 7.0 | | 12% | 1.9 |  |  |
| | chains `2.0.6.1` | 2839 | 9 | 0% | 0% | 4% | 36% | 7.9 | 0.11 | 9% | 2.5 | alive 5 (5-5) | |

## wallmaster@d3first[1x45]

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1_45w | train `2.0.6.0` | – | 5 | 3% | 10% | 14% | 47% | 4.1 | | 55% | 1.9 |  |  |
| | chains `2.0.6.1` | 2880 | 5 | 0% | 0% | 2% | 49% | 4.5 | 0.00 | 47% | 2.1 | alive 8 (8-8) | |

## wallmaster@d3first[7x0d]

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 7_0dw | train `2.0.6.0` | – | 9 | 0% | 4% | 19% | 37% | 7.0 | | 12% | 1.9 |  |  |
| | chains `2.0.6.1` | 2839 | 9 | 0% | 0% | 4% | 36% | 7.9 | 0.11 | 9% | 2.5 | alive 5 (5-5) | |

## wizzrobe@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `required`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 6_78e | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 41% | 10.3 | | 62% | 1.4 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 34% | 11.3 | 0.04 | 44% | 1.9 | alive 5 (5-5) | |
| 6_38s | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 34% | 10.1 | | 47% | 2.3 |  |  |
| | chains `2.0.6.1` | 2806 | 12 | 0% | 0% | 0% | 18% | 10.9 | 1.18 | 34% | 2.9 | alive 7 (7-7) | |
| 6_28s | train `2.0.6.0` | – | 12 | 0% | 1% | 15% | 36% | 9.6 | | 39% | 2.8 |  |  |
| | chains `2.0.6.1` | 2806 | 12 | 0% | 0% | 6% | 24% | 9.9 | 0.11 | 28% | 3.4 | alive 5 (5-5) | |
| 6_29w | train `2.0.6.0` | – | 12 | 0% | 2% | 15% | 36% | 9.5 | | 38% | 2.5 |  |  |
| | chains `2.0.6.1` | 2802 | 12 | 0% | 0% | 6% | 23% | 9.8 | 0.19 | 29% | 2.8 | alive 5 (5-5) | |
| 6_3aw | train `2.0.6.0` | – | 12 | 0% | 2% | 15% | 40% | 9.6 | | 21% | 4.0 |  |  |
| | chains `2.0.6.1` | 2821 | 12 | 0% | 0% | 6% | 31% | 10.0 | 0.68 | 15% | 4.6 | alive 7 (3-7) | |
| 6_2ce | train `2.0.6.0` | – | 12 | 0% | 2% | 18% | 39% | 9.4 | | 13% | 4.9 |  |  |
| | chains `2.0.6.1` | 2791 | 12 | 0% | 1% | 11% | 27% | 9.7 | 0.29 | 10% | 5.5 | alive 4 (4-4) | |
| 9_15w | train `2.0.6.0` | – | 14 | 0% | 1% | 11% | 49% | 12.1 | | 3% | 4.0 |  |  |
| | chains `2.0.6.1` | 2781 | 14 | 0% | 0% | 0% | 39% | 13.2 | 0.03 | 1% | 4.6 | alive 3 (3-3) | |
| 9_05e | train `2.0.6.0` | – | 14 | 0% | 1% | 13% | 38% | 11.4 | | 2% | 4.1 |  |  |
| | chains `2.0.6.1` | 2781 | 14 | 0% | 0% | 2% | 24% | 11.9 | 0.92 | 0% | 4.0 | alive 5 (1-5) | |
| 9_20c | train `2.0.6.0` | – | 14 | 0% | 1% | 16% | 34% | 10.9 | | 3% | 4.6 |  |  |
| | chains `2.0.6.1` | 2780 | 14 | 0% | 0% | 7% | 13% | 11.1 | 0.04 | 2% | 4.5 | alive 5 (4-5) | |
| 9_10s | train `2.0.6.0` | – | 14 | 0% | 1% | 17% | 34% | 10.9 | | 6% | 3.7 |  |  |
| | chains `2.0.6.1` | 2779 | 14 | 0% | 0% | 7% | 13% | 11.1 | 1.04 | 4% | 3.5 | alive 5 (3-5) | |
| 9_10c | train `2.0.6.0` | – | 14 | 1% | 3% | 26% | 31% | 10.0 | | 7% | 4.1 |  | 2.0.6.1: 50% of resets from the chain_hp table, whose 3659 entries here average 9.2♥ (12% full); arrivals 10.3♥ (14% full) |
| | chains `2.0.6.1` | 2754 | 14 | 0% | 1% | 16% | 14% | 10.3 | 0.00 | 6% | 4.1 | alive 0 (0-0) | |
| 9_20n | train `2.0.6.0` | – | 14 | 1% | 3% | 26% | 31% | 10.0 | | 7% | 4.1 |  | 2.0.6.1: 50% of resets from the chain_hp table, whose 3661 entries here average 9.2♥ (12% full); arrivals 10.3♥ (14% full) |
| | chains `2.0.6.1` | 2754 | 14 | 0% | 1% | 16% | 14% | 10.3 | 0.04 | 6% | 4.1 | alive 5 (2-5) | |
| 9_31s | train `2.0.6.0` | – | 14 | 1% | 3% | 30% | 28% | 9.7 | | 7% | 4.1 |  | 2.0.6.1: 50% of resets from the chain_hp table, whose 3599 entries here average 8.5♥ (7% full); arrivals 9.5♥ (6% full) |
| | chains `2.0.6.1` | 2747 | 14 | 0% | 1% | 23% | 6% | 9.5 | 0.10 | 6% | 4.1 | alive 7 (7-7) | |
| 9_30e | train `2.0.6.0` | – | 14 | 1% | 3% | 30% | 28% | 9.7 | | 12% | 3.5 |  | 2.0.6.1: 50% of resets from the chain_hp table, whose 3598 entries here average 8.4♥ (7% full); arrivals 9.5♥ (7% full) |
| | chains `2.0.6.1` | 2749 | 14 | 0% | 1% | 23% | 7% | 9.5 | 1.05 | 12% | 3.4 | alive 4 (0-4) | |
| 9_04c | train `2.0.6.0` | – | 14 | 1% | 4% | 34% | 27% | 9.3 | | 11% | 4.0 |  |  |
| | chains `2.0.6.1` | 2715 | 14 | 1% | 2% | 33% | 4% | 8.6 | 0.57 | 10% | 4.0 | alive 4 (3-4) | |

## zol@d3first

- `2.0.6.0` tree:. (checkout): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "chain_bombs": 0.8, "bombs": [0, 8], "bombs_share": 1.0}`, items.bombs `tenth`, harvested_fraction 0.5, arrivals_from `2.0.5.0`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_7cs | train `2.0.6.0` | – | 3 | 10% | 20% | 15% | 74% | 2.6 | | 82% | 0.8 |  |  |
| | chains `2.0.6.1` | 3000 | 3 | 0% | 0% | 0% | 99% | 3.0 | 0.00 | 100% | 0.0 | alive 0 (0-0) | |
| 3_7be | train `2.0.6.0` | – | 3 | 10% | 20% | 15% | 74% | 2.6 | | 82% | 0.8 |  |  |
| | chains `2.0.6.1` | 3000 | 3 | 0% | 0% | 0% | 99% | 3.0 | 0.00 | 100% | 0.0 | alive 6 (6-6) | |
| 3_6bs | train `2.0.6.0` | – | 3 | 10% | 20% | 15% | 74% | 2.6 | | 82% | 0.8 |  |  |
| | chains `2.0.6.1` | 3000 | 3 | 0% | 0% | 0% | 99% | 3.0 | 0.05 | 100% | 0.0 | alive 5 (5-5) | |
| 3_4bs | train `2.0.6.0` | – | 3 | 11% | 31% | 16% | 63% | 2.5 | | 60% | 1.7 |  |  |
| | chains `2.0.6.1` | 2995 | 3 | 2% | 23% | 2% | 76% | 2.7 | 0.02 | 66% | 1.4 | alive 3 (3-3) | |
| 3_49e | train `2.0.6.0` | – | 3 | 11% | 31% | 17% | 62% | 2.5 | | 2% | 4.8 |  |  |
| | chains `2.0.6.1` | 2994 | 3 | 2% | 23% | 4% | 73% | 2.7 | 0.04 | 0% | 5.3 | alive 5 (5-5) | |
| 3_3ds | train `2.0.6.0` | – | 4 | 7% | 22% | 22% | 48% | 3.1 | | 13% | 4.7 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 7% | 7% | 55% | 3.5 | 0.00 | 8% | 5.4 | alive 0 (0-0) | |
| 4_40s | train `2.0.6.0` | – | 4 | 7% | 14% | 14% | 67% | 3.4 | | 13% | 4.6 |  |  |
| | chains `2.0.6.1` | 2923 | 4 | 0% | 0% | 0% | 85% | 3.9 | 0.02 | 8% | 5.4 | alive 5 (5-5) | |
| 5_57w | train `2.0.6.0` | – | 8 | 2% | 7% | 22% | 38% | 6.1 | | 11% | 4.0 |  |  |
| | chains `2.0.6.1` | 2866 | 8 | 0% | 3% | 22% | 28% | 6.0 | 0.00 | 5% | 4.0 | alive 5 (5-5) | |
| 6_68s | train `2.0.6.0` | – | 12 | 0% | 1% | 11% | 44% | 10.4 | | 47% | 2.3 |  |  |
| | chains `2.0.6.1` | 2807 | 12 | 0% | 0% | 0% | 37% | 11.3 | 0.00 | 34% | 2.9 | alive 5 (5-5) | |
| 9_63c | train `2.0.6.0` | – | 14 | 0% | 1% | 17% | 34% | 10.8 | | 3% | 4.6 |  |  |
| | chains `2.0.6.1` | 2776 | 14 | 0% | 0% | 7% | 18% | 11.1 | 0.01 | 2% | 4.5 | alive 5 (5-5) | |


# Training starts against chain arrivals

`scripts/training_starts.py report --preset 2.0.1.0 --preset 2.0.2.0`

- arrivals `2.0.1.0`: 19 chain files, 171200 arrivals at 282 doors; 5112 visits to a room other than their route step's (a retreat, a wrong exit) left out
- arrivals `2.0.2.0`: 19 chain files, 157305 arrivals at 282 doors; 4692 visits to a room other than their route step's (a retreat, a wrong exit) left out

Hearts: the share of starts (training) or arrivals (chains) at 1 heart or less, 2 or less, half the containers or less, full, and the mean. Training rows are the reset's draw at that door (seed and curriculum starts mixed by the run's own counts; a `tree:` source: a seed start's draw). ♥ lost: the hearts a chain visit lost there (mean). Bombs: the share at 0 and the mean (training: a seed start's). Kills: `room_kills` staged (range, share of the door's resets: seed starts only, so the task's share times the seed share); chains: the living monsters on the first decision (median, min-max). Starts: the share of the family's episodes that started at the door (curriculum share in brackets).

## Look here

Every training row whose draw leaves arrivals out (the module docstring's rule), of 564 rows compared with arrivals at their door. A place to ask whether the difference was meant, not a verdict.

- boss-aquamentus@d3first `1_35s`, train `2.0.1.0`: 2.0.1.0: 97% of resets from the chain_hp table, whose 520 entries here average 2.8♥ (12% full); arrivals 4.1♥ (35% full)
- boss-aquamentus@d3first `1_35s`, train `2.0.2.0`: 2.0.2.0: 98% of resets from the chain_hp table, whose 520 entries here average 2.8♥ (12% full); arrivals 4.2♥ (47% full)
- boss-aquamentus@d3first `7_2aw`, train `2.0.1.0`: 2.0.1.0: 98% of resets from the chain_hp table, whose 327 entries here average 7.4♥ (53% full); arrivals 5.4♥ (3% full)
- boss-aquamentus@d3first `7_2aw`, train `2.0.2.0`: 2.0.2.0: 99% of resets from the chain_hp table, whose 327 entries here average 7.4♥ (53% full); arrivals 4.8♥ (2% full)
- boss-digdogger@d3first `5_24e`, train `2.0.1.0`: 2.0.1.0: 98% of resets from the chain_hp table, whose 204 entries here average 3.7♥ (0% full); arrivals 5.1♥ (13% full)
- boss-digdogger@d3first `5_24e`, train `2.0.2.0`: 2.0.2.0: 99% of resets from the chain_hp table, whose 204 entries here average 3.7♥ (0% full); arrivals 5.5♥ (16% full)
- boss-digdogger@d3first `7_1cw`, train `2.0.2.0`: 2.0.2.0: 99% of resets from the chain_hp table, whose 598 entries here average 6.5♥ (42% full); arrivals 6.2♥ (22% full)
- boss-gleeok@d3first `4_13w`, train `2.0.1.0`: 2.0.1.0: 29% arrive at ≤2♥, the draw 12%; 2.0.1.0: 18% arrive under the draw's lowest 2♥
- boss-gleeok@d3first `4_13w`, train `2.0.2.0`: 2.0.2.0: 59% arrive at ≤2♥, the draw 12%; 2.0.2.0: 43% arrive under the draw's lowest 2♥
- darknut@d3first `5_64e`, train `2.0.1.0`: 2.0.1.0: stages kills, but 100% of arrivals meet all 5 alive
- darknut@d3first `5_64e`, train `2.0.2.0`: 2.0.2.0: stages kills, but 100% of arrivals meet all 5 alive
- darknut@d3first `5_05e`, train `2.0.1.0`: 2.0.1.0: stages kills, but 100% of arrivals meet all 6 alive
- darknut@d3first `5_05e`, train `2.0.2.0`: 2.0.2.0: stages kills, but 100% of arrivals meet all 6 alive
- darknut@d3first `5_64c`, train `2.0.1.0`: 2.0.1.0: stages kills, but 100% of arrivals meet all 5 alive
- darknut@d3first `5_64c`, train `2.0.2.0`: 2.0.2.0: stages kills, but 100% of arrivals meet all 5 alive
- darknut@d3first `8_5es`, train `2.0.1.0`: 2.0.1.0: stages kills, but 99% of arrivals meet all 5 alive
- darknut@d3first `8_5es`, train `2.0.2.0`: 2.0.2.0: stages kills, but 100% of arrivals meet all 5 alive
- darknut@d3first `8_3es`, train `2.0.1.0`: 2.0.1.0: stages kills, but 100% of arrivals meet all 6 alive
- darknut@d3first `8_3es`, train `2.0.2.0`: 2.0.2.0: stages kills, but 100% of arrivals meet all 6 alive
- equipment-room@d3first `4_60cave`, train `2.0.2.0`: 2.0.2.0: 47% arrive at ≤2♥, the draw 29%
- equipment-room@d3first `9_67cave`, train `2.0.1.0`: 2.0.1.0: 17% arrive at ≤2♥, the draw 2%; 2.0.1.0: 11% arrive under the draw's lowest 2♥
- equipment-room@d3first `9_77cave`, train `2.0.1.0`: 2.0.1.0: 22% arrive at ≤2♥, the draw 2%; 2.0.1.0: 15% arrive under the draw's lowest 2♥
- ganon@d3first `9_42s`, train `2.0.1.0`: 2.0.1.0: 31% arrive at ≤2♥, the draw 14%; 2.0.1.0: 50% of resets from the chain_hp table, whose 224 entries here average 5.2♥ (0% full); arrivals 4.0♥ (0% full)
- ganon@d3first `9_32s`, train `2.0.1.0`: 2.0.1.0: 32% arrive at ≤2♥, the draw 13%; 2.0.1.0: 50% of resets from the chain_hp table, whose 404 entries here average 5.3♥ (0% full); arrivals 3.8♥ (0% full)
- ganon@d3first `9_32s`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 404 entries here average 5.3♥ (0% full); arrivals 4.0♥ (0% full)
- goriya@d3first `7_49s`, train `2.0.1.0`: 2.0.1.0: stages kills, but 97% of arrivals meet all 6 alive
- goriya@d3first `7_49s`, train `2.0.2.0`: 2.0.2.0: stages kills, but 99% of arrivals meet all 6 alive
- goriya@d3first `7_1aw`, train `2.0.1.0`: 2.0.1.0: stages kills, but 98% of arrivals meet all 6 alive
- goriya@d3first `7_1aw`, train `2.0.2.0`: 2.0.2.0: stages kills, but 100% of arrivals meet all 6 alive
- goriya@d3first `7_1ac`, train `2.0.1.0`: 2.0.1.0: stages kills, but 91% of arrivals meet all 6 alive
- goriya@d3first `7_1ac`, train `2.0.2.0`: 2.0.2.0: stages kills, but 96% of arrivals meet all 6 alive
- goriya@d3first `7_1bw`, train `2.0.1.0`: 2.0.1.0: stages kills, but 99% of arrivals meet all 6 alive
- goriya@d3first `7_1bw`, train `2.0.2.0`: 2.0.2.0: stages kills, but 100% of arrivals meet all 6 alive
- like-like@d3first `4_32w`, train `2.0.1.0`: 2.0.1.0: 47% of resets from the chain_hp table, whose 1745 entries here average 2.3♥ (14% full); arrivals 3.6♥ (54% full)
- like-like@d3first `4_32w`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 1745 entries here average 2.3♥ (14% full); arrivals 3.4♥ (45% full)
- like-like@d3first `4_32c`, train `2.0.1.0`: 2.0.1.0: 46% of resets from the chain_hp table, whose 1745 entries here average 2.3♥ (14% full); arrivals 3.1♥ (37% full)
- like-like@d3first `6_1dc`, train `2.0.1.0`: 2.0.1.0: 45% of resets from the chain_hp table, whose 703 entries here average 5.5♥ (6% full); arrivals 6.7♥ (7% full)
- like-like@d3first `6_1dc`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 703 entries here average 5.5♥ (6% full); arrivals 6.6♥ (6% full)
- like-like@d3first `9_56s`, train `2.0.1.0`: 2.0.1.0: 46% of resets from the chain_hp table, whose 3519 entries here average 15.0♥ (98% full); arrivals 14.4♥ (49% full)
- like-like@d3first `9_56s`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 3519 entries here average 15.0♥ (98% full); arrivals 14.3♥ (52% full)
- like-like@d3first `9_14c`, train `2.0.1.0`: 2.0.1.0: stages kills, but 100% of arrivals meet all 5 alive
- like-like@d3first `9_14c`, train `2.0.2.0`: 2.0.2.0: stages kills, but 100% of arrivals meet all 5 alive
- patra@d3first `9_16w`, train `2.0.1.0`: 2.0.1.0: 49% of resets from the chain_hp table, whose 831 entries here average 11.1♥ (19% full); arrivals 13.8♥ (33% full)
- patra@d3first `9_16w`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 831 entries here average 11.1♥ (19% full); arrivals 13.6♥ (35% full)
- patra@d3first `9_27w`, train `2.0.1.0`: 2.0.1.0: 49% of resets from the chain_hp table, whose 830 entries here average 10.8♥ (13% full); arrivals 12.9♥ (19% full)
- patra@d3first `9_27w`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 830 entries here average 10.8♥ (13% full); arrivals 12.8♥ (25% full)
- patra@d3first `9_27n`, train `2.0.1.0`: 2.0.1.0: 49% of resets from the chain_hp table, whose 830 entries here average 10.8♥ (13% full); arrivals 9.4♥ (3% full)
- patra@d3first `9_27n`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 830 entries here average 10.8♥ (13% full); arrivals 9.7♥ (5% full)
- patra@d3first `9_16s`, train `2.0.1.0`: 2.0.1.0: 48% of resets from the chain_hp table, whose 831 entries here average 11.1♥ (19% full); arrivals 9.4♥ (3% full)
- patra@d3first `9_16s`, train `2.0.2.0`: 2.0.2.0: 48% of resets from the chain_hp table, whose 831 entries here average 11.1♥ (19% full); arrivals 9.7♥ (5% full)
- patra@d3first `9_61e`, train `2.0.1.0`: 2.0.1.0: 48% of resets from the chain_hp table, whose 724 entries here average 6.7♥ (3% full); arrivals 7.8♥ (2% full)
- patra@d3first `9_61e`, train `2.0.2.0`: 2.0.2.0: 47% of resets from the chain_hp table, whose 724 entries here average 6.7♥ (3% full); arrivals 8.5♥ (2% full)
- stalfos-keese-gel@d3first `4_21s`, train `2.0.2.0`: 2.0.2.0: 55% arrive at ≤2♥, the draw 29%
- stalfos-keese-gel@d3first `4_01s`, train `2.0.2.0`: 2.0.2.0: 56% arrive at ≤2♥, the draw 29%
- trap-room@d3first `4_11s`, train `2.0.2.0`: 2.0.2.0: 56% arrive at ≤2♥, the draw 29%
- trap-room@d3first `4_02w`, train `2.0.2.0`: 2.0.2.0: 57% arrive at ≤2♥, the draw 29%
- vire@d3first `4_71s`, train `2.0.2.0`: 2.0.2.0: 50% of resets from the chain_hp table, whose 1277 entries here average 3.6♥ (43% full); arrivals 3.9♥ (74% full)
- vire@d3first `4_61s`, train `2.0.1.0`: 2.0.1.0: 47% of resets from the chain_hp table, whose 1677 entries here average 4.0♥ (99% full); arrivals 3.8♥ (74% full)
- vire@d3first `4_30s`, train `2.0.1.0`: 2.0.1.0: 47% of resets from the chain_hp table, whose 1543 entries here average 2.6♥ (18% full); arrivals 3.6♥ (58% full)
- vire@d3first `4_30s`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 1543 entries here average 2.6♥ (18% full); arrivals 3.6♥ (60% full)
- vire@d3first `4_31w`, train `2.0.1.0`: 2.0.1.0: 47% of resets from the chain_hp table, whose 2177 entries here average 2.5♥ (16% full); arrivals 3.6♥ (57% full)
- vire@d3first `4_31w`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 2177 entries here average 2.5♥ (16% full); arrivals 3.6♥ (60% full)
- vire@d3first `4_31e`, train `2.0.1.0`: 2.0.1.0: 47% of resets from the chain_hp table, whose 2177 entries here average 2.5♥ (16% full); arrivals 3.0♥ (37% full)
- vire@d3first `4_31e`, train `2.0.2.0`: 2.0.2.0: 54% arrive at ≤2♥, the draw 36%
- vire@d3first `4_12n`, train `2.0.1.0`: 2.0.1.0: 47% of resets from the chain_hp table, whose 563 entries here average 2.1♥ (9% full); arrivals 3.0♥ (32% full)
- vire@d3first `6_39n`, train `2.0.1.0`: 2.0.1.0: 47% of resets from the chain_hp table, whose 1072 entries here average 6.3♥ (9% full); arrivals 8.0♥ (11% full)
- vire@d3first `6_39n`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 1072 entries here average 6.3♥ (9% full); arrivals 8.0♥ (8% full)
- vire@d3first `6_2dn`, train `2.0.1.0`: 2.0.1.0: 47% of resets from the chain_hp table, whose 703 entries here average 5.5♥ (6% full); arrivals 6.7♥ (7% full)
- vire@d3first `6_2dn`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 703 entries here average 5.5♥ (6% full); arrivals 6.6♥ (6% full)
- wallmaster@d3first `1_45w`, train `2.0.1.0`: 2.0.1.0: 96% of resets from the chain_hp table, whose 520 entries here average 2.8♥ (12% full); arrivals 4.2♥ (36% full)
- wallmaster@d3first `1_45w`, train `2.0.2.0`: 2.0.2.0: 99% of resets from the chain_hp table, whose 520 entries here average 2.8♥ (12% full); arrivals 4.2♥ (47% full)
- wallmaster@d3first `7_0dw`, train `2.0.1.0`: 2.0.1.0: 92% of resets from the chain_hp table, whose 523 entries here average 6.7♥ (43% full); arrivals 6.0♥ (11% full); 2.0.1.0: stages kills, but 100% of arrivals meet all 5 alive
- wallmaster@d3first `7_0dw`, train `2.0.2.0`: 2.0.2.0: 99% of resets from the chain_hp table, whose 523 entries here average 6.7♥ (43% full); arrivals 5.4♥ (9% full); 2.0.2.0: stages kills, but 100% of arrivals meet all 5 alive
- wizzrobe@d3first `6_78e`, train `2.0.1.0`: 2.0.1.0: 50% of resets from the chain_hp table, whose 1300 entries here average 12.0♥ (100% full); arrivals 10.9♥ (45% full)
- wizzrobe@d3first `6_78e`, train `2.0.2.0`: 2.0.2.0: 50% of resets from the chain_hp table, whose 1300 entries here average 12.0♥ (100% full); arrivals 11.5♥ (60% full)
- wizzrobe@d3first `6_38s`, train `2.0.1.0`: 2.0.1.0: stages kills, but 100% of arrivals meet all 7 alive
- wizzrobe@d3first `6_38s`, train `2.0.2.0`: 2.0.2.0: stages kills, but 100% of arrivals meet all 7 alive
- wizzrobe@d3first `6_3aw`, train `2.0.1.0`: 2.0.1.0: 50% of resets from the chain_hp table, whose 1036 entries here average 6.8♥ (11% full); arrivals 8.4♥ (16% full); 2.0.1.0: stages kills, but 100% of arrivals meet all 7 alive
- wizzrobe@d3first `6_3aw`, train `2.0.2.0`: 2.0.2.0: 48% of resets from the chain_hp table, whose 1036 entries here average 6.8♥ (11% full); arrivals 8.4♥ (12% full); 2.0.2.0: stages kills, but 100% of arrivals meet all 7 alive
- wizzrobe@d3first `6_2ce`, train `2.0.1.0`: 2.0.1.0: 50% of resets from the chain_hp table, whose 668 entries here average 5.7♥ (7% full); arrivals 7.0♥ (9% full)
- wizzrobe@d3first `6_2ce`, train `2.0.2.0`: 2.0.2.0: 50% of resets from the chain_hp table, whose 668 entries here average 5.7♥ (7% full); arrivals 6.8♥ (8% full)
- wizzrobe@d3first `9_17s`, train `2.0.1.0`: 2.0.1.0: 50% of resets from the chain_hp table, whose 830 entries here average 9.8♥ (7% full); arrivals 11.8♥ (13% full)
- wizzrobe@d3first `9_17s`, train `2.0.2.0`: 2.0.2.0: 50% of resets from the chain_hp table, whose 830 entries here average 9.8♥ (7% full); arrivals 12.0♥ (20% full)
- wizzrobe@d3first `9_07s`, train `2.0.1.0`: 2.0.1.0: 50% of resets from the chain_hp table, whose 827 entries here average 8.6♥ (4% full); arrivals 9.9♥ (5% full)
- wizzrobe@d3first `9_07s`, train `2.0.2.0`: 2.0.2.0: 50% of resets from the chain_hp table, whose 827 entries here average 8.6♥ (4% full); arrivals 10.4♥ (9% full)
- wizzrobe@d3first `9_07c`, train `2.0.1.0`: 2.0.1.0: 50% of resets from the chain_hp table, whose 827 entries here average 8.6♥ (4% full); arrivals 9.6♥ (4% full)
- wizzrobe@d3first `9_07c`, train `2.0.2.0`: 2.0.2.0: 50% of resets from the chain_hp table, whose 827 entries here average 8.6♥ (4% full); arrivals 9.8♥ (7% full)
- wizzrobe@d3first `9_05e`, train `2.0.1.0`: 2.0.1.0: stages kills, but 98% of arrivals meet all 5 alive
- wizzrobe@d3first `9_05e`, train `2.0.2.0`: 2.0.2.0: stages kills, but 99% of arrivals meet all 5 alive
- wizzrobe@d3first `9_20c`, train `2.0.2.0`: 2.0.2.0: 50% of resets from the chain_hp table, whose 727 entries here average 6.6♥ (3% full); arrivals 8.5♥ (1% full)
- wizzrobe@d3first `9_10s`, train `2.0.1.0`: 2.0.1.0: stages kills, but 97% of arrivals meet all 5 alive
- wizzrobe@d3first `9_10s`, train `2.0.2.0`: 2.0.2.0: 49% of resets from the chain_hp table, whose 725 entries here average 6.6♥ (3% full); arrivals 8.3♥ (0% full); 2.0.2.0: stages kills, but 98% of arrivals meet all 5 alive

## boss-aquamentus@d3first

- `2.0.1.0` gen1-boss-aquamentus/s1r (commit 8511e429): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 1.0, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-boss-aquamentus/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 1.0, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1_35s | train `2.0.1.0` | 53% (3%) | 5 | 15% | 38% | 49% | 13% | 2.8 | | 6% | 4.0 |  | 2.0.1.0: 97% of resets from the chain_hp table, whose 520 entries here average 2.8♥ (12% full); arrivals 4.1♥ (35% full) |
|  | train `2.0.2.0` | 57% (2%) | 5 | 15% | 38% | 49% | 13% | 2.8 | | 56% | 2.0 |  | 2.0.2.0: 98% of resets from the chain_hp table, whose 520 entries here average 2.8♥ (12% full); arrivals 4.2♥ (47% full) |
| | chains `2.0.1.0` | 777 | 5 | 0% | 3% | 9% | 35% | 4.1 | 0.02 | 44% | 2.7 | alive 1 (0-1) | |
| | chains `2.0.2.0` | 711 | 5 | 1% | 5% | 10% | 47% | 4.2 | 0.09 | 43% | 2.8 | alive 1 (1-1) | |
| 7_2aw | train `2.0.1.0` | 47% (2%) | 9 | 2% | 7% | 17% | 53% | 7.3 | | 6% | 3.0 |  | 2.0.1.0: 98% of resets from the chain_hp table, whose 327 entries here average 7.4♥ (53% full); arrivals 5.4♥ (3% full) |
|  | train `2.0.2.0` | 43% (1%) | 9 | 2% | 7% | 17% | 53% | 7.3 | | 6% | 5.0 |  | 2.0.2.0: 99% of resets from the chain_hp table, whose 327 entries here average 7.4♥ (53% full); arrivals 4.8♥ (2% full) |
| | chains `2.0.1.0` | 620 | 9 | 3% | 10% | 39% | 3% | 5.4 | 0.05 | 53% | 1.5 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 519 | 9 | 13% | 19% | 49% | 2% | 4.8 | 0.01 | 50% | 1.3 | alive 1 (1-1) | |

## boss-digdogger@d3first

- `2.0.1.0` gen1-boss-digdogger/s1r3 (commit 5bd3d3ed): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 1.0, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `free`
- `2.0.2.0` gen2-boss-digdogger/s1-c1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 1.0, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `free`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 5_24e | train `2.0.1.0` | 34% (2%) | 8 | 14% | 29% | 66% | 1% | 3.7 | | 6% | 6.0 |  | 2.0.1.0: 98% of resets from the chain_hp table, whose 204 entries here average 3.7♥ (0% full); arrivals 5.1♥ (13% full) |
|  | train `2.0.2.0` | 33% (1%) | 8 | 14% | 29% | 67% | 0% | 3.7 | | 6% | 6.0 |  | 2.0.2.0: 99% of resets from the chain_hp table, whose 204 entries here average 3.7♥ (0% full); arrivals 5.5♥ (16% full) |
| | chains `2.0.1.0` | 711 | 8 | 4% | 12% | 37% | 13% | 5.1 | 0.60 | 6% | 4.7 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 662 | 8 | 3% | 9% | 27% | 16% | 5.5 | 0.99 | 12% | 4.2 | alive 1 (1-1) | |
| 7_39s | train `2.0.1.0` | 27% (2%) | 9 | 3% | 6% | 17% | 43% | 7.1 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 26% (1%) | 9 | 3% | 6% | 17% | 43% | 7.1 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 763 | 9 | 0% | 1% | 8% | 38% | 7.6 | 0.41 | 9% | 3.4 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 685 | 9 | 0% | 1% | 8% | 38% | 7.6 | 0.35 | 8% | 6.2 | alive 1 (1-1) | |
| 7_1cw | train `2.0.1.0` | 39% (16%) | 9 | 2% | 10% | 30% | 44% | 6.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 40% (1%) | 9 | 2% | 11% | 31% | 42% | 6.5 | | 6% | 6.0 |  | 2.0.2.0: 99% of resets from the chain_hp table, whose 598 entries here average 6.5♥ (42% full); arrivals 6.2♥ (22% full) |
| | chains `2.0.1.0` | 716 | 9 | 1% | 4% | 21% | 26% | 6.5 | 1.23 | 0% | 5.8 | alive 1 (0-1) | |
| | chains `2.0.2.0` | 601 | 9 | 1% | 5% | 27% | 22% | 6.2 | 1.98 | 0% | 7.5 | alive 1 (0-1) | |

## boss-dodongo@d3first

- `2.0.1.0` gen1-boss-dodongo/s1r2 (commit f5b729a1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `free`
- `2.0.2.0` gen2-boss-dodongo/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `free`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2_0es | train `2.0.1.0` | 100% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 100% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 770 | 7 | 0% | 0% | 2% | 66% | 6.6 | 0.06 | 0% | 7.4 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 711 | 7 | 0% | 0% | 1% | 68% | 6.7 | 0.04 | 0% | 6.4 | alive 1 (1-1) | |

## boss-gleeok@d3first

- `2.0.1.0` gen1-boss-gleeok/s1r-c3 (commit ed5ac939): `{"hp": [0.5, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `never`
- `2.0.2.0` gen2-boss-gleeok/s1-c3 (commit d3a96425): `{"hp": [0.5, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `never`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 4_13w | train `2.0.1.0` | 53% (4%) | 4 | 0% | 12% | 12% | 50% | 3.4 | | 6% | 2.5 |  | 2.0.1.0: 29% arrive at ≤2♥, the draw 12%; 2.0.1.0: 18% arrive under the draw's lowest 2♥ |
|  | train `2.0.2.0` | 53% (1%) | 4 | 0% | 12% | 12% | 50% | 3.4 | | 56% | 2.0 |  | 2.0.2.0: 59% arrive at ≤2♥, the draw 12%; 2.0.2.0: 43% arrive under the draw's lowest 2♥ |
| | chains `2.0.1.0` | 799 | 4 | 9% | 29% | 29% | 28% | 2.8 | 0.44 | 88% | 0.2 | alive 2 (2-2) | |
| | chains `2.0.2.0` | 721 | 4 | 25% | 59% | 59% | 11% | 2.1 | 0.67 | 94% | 0.1 | alive 2 (2-2) | |
| 8_3cs | train `2.0.1.0` | 47% (3%) | 13 | 0% | 0% | 4% | 50% | 11.2 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 47% (2%) | 13 | 0% | 0% | 4% | 50% | 11.2 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 693 | 13 | 0% | 0% | 1% | 65% | 12.2 | 0.49 | 0% | 6.1 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 646 | 13 | 0% | 0% | 3% | 49% | 11.7 | 0.62 | 1% | 6.0 | alive 4 (4-4) | |

## boss-gohma@d3first

- `2.0.1.0` gen1-boss-gohma/s1r (commit 8511e429): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-boss-gohma/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 6_1cs | train `2.0.1.0` | 100% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 100% (1%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 607 | 12 | 4% | 9% | 47% | 6% | 6.5 | 0.00 | 3% | 6.7 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 529 | 12 | 4% | 9% | 47% | 6% | 6.6 | 0.00 | 1% | 7.0 | alive 1 (1-1) | |

## boss-manhandla@d3first

- `2.0.1.0` gen1-boss-manhandla/s1r (commit 8511e429): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [2, 8], "bombs_share": 0.5}`, items.bombs `free`
- `2.0.2.0` gen2-boss-manhandla/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [2, 8], "bombs_share": 0.5}`, items.bombs `free`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_4dw | train `2.0.1.0` | 57% (11%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 0% | 5.5 |  |  |
|  | train `2.0.2.0` | 58% (8%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 0% | 5.5 |  |  |
| | chains `2.0.1.0` | 847 | 3 | 14% | 51% | 27% | 37% | 2.2 | 0.44 | 0% | 6.4 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 862 | 3 | 13% | 39% | 20% | 50% | 2.4 | 0.81 | 1% | 5.8 | alive 1 (0-1) | |
| 8_6es | train `2.0.1.0` | 43% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 0% | 5.5 |  |  |
|  | train `2.0.2.0` | 42% (1%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 0% | 6.0 |  |  |
| | chains `2.0.1.0` | 696 | 13 | 0% | 0% | 0% | 67% | 12.7 | 0.30 | 1% | 6.0 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 648 | 13 | 0% | 0% | 0% | 75% | 12.8 | 0.54 | 0% | 7.0 | alive 1 (1-1) | |

## d2-rope@d3first

- `2.0.1.0` gen1-walkers/s1r-c2-it000440 (commit 4147d381): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-walkers/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2_7ds | train `2.0.1.0` | 16% (2%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 16% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 7 | 0% | 0% | 1% | 11% | 5.8 | 0.00 | 18% | 2.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 411 | 7 | 0% | 0% | 0% | 27% | 6.3 | 0.00 | 83% | 0.5 | alive 0 (0-0) | |
| 2_7ew | train `2.0.1.0` | 17% (3%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 17% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 771 | 7 | 0% | 0% | 1% | 46% | 6.3 | 0.01 | 11% | 2.8 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 711 | 7 | 0% | 0% | 0% | 58% | 6.6 | 0.02 | 90% | 0.3 | alive 5 (5-5) | |
| 2_6es | train `2.0.1.0` | 17% (3%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 17% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 771 | 7 | 0% | 0% | 0% | 58% | 6.5 | 0.01 | 11% | 2.8 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 711 | 7 | 0% | 0% | 0% | 73% | 6.8 | 0.00 | 90% | 0.3 | alive 3 (3-3) | |
| 2_4es | train `2.0.1.0` | 17% (3%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 17% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 771 | 7 | 0% | 0% | 1% | 41% | 6.3 | 0.02 | 9% | 3.3 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 711 | 7 | 0% | 0% | 0% | 56% | 6.6 | 0.02 | 87% | 0.4 | alive 5 (5-5) | |
| 2_2es | train `2.0.1.0` | 17% (3%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 16% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 771 | 7 | 0% | 0% | 1% | 50% | 6.4 | 0.02 | 10% | 3.1 | alive 8 (8-8) | |
| | chains `2.0.2.0` | 711 | 7 | 0% | 0% | 0% | 47% | 6.4 | 0.02 | 88% | 0.4 | alive 8 (8-8) | |
| 2_0de | train `2.0.1.0` | 16% (4%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 4.5 |  |  |
|  | train `2.0.2.0` | 16% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 768 | 8 | 0% | 0% | 2% | 56% | 7.4 | 0.00 | 1% | 7.5 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 711 | 8 | 0% | 0% | 1% | 67% | 7.6 | 0.00 | 4% | 6.8 | alive 0 (0-0) | |

## darknut@d3first

- `2.0.1.0` gen1-darknut/s1r (commit d611d444): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(3, 0x5b, W)": [1, 3], "(5, 0x05)": [1, 5], "(5, 0x64)": [1, 5], "(8, 0x3e)": [1, 5], "(8, 0x5e)": [1, 4]}, "room_kills_share": 0.5, "room_bombs": {"(3, 0x5b, W)": [8, 8]}, "room_bomb_counts": {"(3, 0x59, N)": [4, 8]}}`, items.bombs `free`
- `2.0.2.0` gen2-darknut/s1 (commit b1e11ff8): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(3, 0x5b, W)": [1, 3], "(5, 0x05)": [1, 5], "(5, 0x64)": [1, 5], "(8, 0x3e)": [1, 5], "(8, 0x5e)": [1, 4]}, "room_kills_share": 0.5, "room_bombs": {"(3, 0x5b, W)": [8, 8]}, "room_bomb_counts": {"(3, 0x59, N)": [4, 8]}}`, items.bombs `free`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_5bs | train `2.0.1.0` | 6% (13%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 6% (14%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 902 | 3 | 0% | 1% | 0% | 93% | 3.0 | 0.13 | 100% | 0.0 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 902 | 3 | 0% | 5% | 1% | 89% | 2.9 | 0.10 | 100% | 0.0 | alive 3 (3-3) | |
| 3_59n | train `2.0.1.0` | 6% (21%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 0% | 6.0 |  |  |
|  | train `2.0.2.0` | 6% (16%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 0% | 6.0 |  |  |
| | chains `2.0.1.0` | 901 | 3 | 2% | 16% | 5% | 72% | 2.7 | 0.16 | 0% | 5.3 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 898 | 3 | 6% | 27% | 13% | 61% | 2.6 | 0.09 | 0% | 5.3 | alive 5 (5-5) | |
| 3_69n | train `2.0.1.0` | 6% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 891 | 3 | 2% | 18% | 6% | 77% | 2.7 | 0.29 | 0% | 6.3 | alive 8 (8-8) | |
| | chains `2.0.2.0` | 883 | 3 | 3% | 18% | 6% | 74% | 2.7 | 0.14 | 0% | 5.4 | alive 8 (8-8) | |
| 3_69c | train `2.0.1.0` | 5% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 872 | 3 | 10% | 39% | 21% | 52% | 2.4 | 0.00 | 0% | 6.3 | alive 8 (7-8) | |
| | chains `2.0.2.0` | 875 | 3 | 9% | 32% | 18% | 56% | 2.5 | 0.00 | 1% | 5.3 | alive 8 (8-8) | |
| 3_59s | train `2.0.1.0` | 5% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 872 | 3 | 10% | 39% | 21% | 52% | 2.4 | 0.00 | 0% | 6.3 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 875 | 3 | 9% | 32% | 18% | 56% | 2.5 | 0.00 | 1% | 5.3 | alive 0 (0-0) | |
| 3_5bw | train `2.0.1.0` | 5% (9%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 3% | 6.0 | 1-3 in 46% |  |
|  | train `2.0.2.0` | 5% (10%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 3% | 6.0 | 1-3 in 45% |  |
| | chains `2.0.1.0` | 868 | 3 | 10% | 42% | 21% | 47% | 2.4 | 0.14 | 0% | 6.2 | alive 2 (1-3) | |
| | chains `2.0.2.0` | 868 | 3 | 9% | 32% | 18% | 56% | 2.5 | 0.06 | 1% | 5.2 | alive 2 (1-3) | |
| 3_5cw | train `2.0.1.0` | 5% (1%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 851 | 3 | 12% | 44% | 22% | 47% | 2.3 | 0.03 | 0% | 7.6 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 866 | 3 | 9% | 33% | 17% | 55% | 2.5 | 0.02 | 0% | 6.9 | alive 3 (3-3) | |
| 5_64e | train `2.0.1.0` | 5% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 | 1-5 in 50% | 2.0.1.0: stages kills, but 100% of arrivals meet all 5 alive |
|  | train `2.0.2.0` | 5% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 | 1-5 in 50% | 2.0.2.0: stages kills, but 100% of arrivals meet all 5 alive |
| | chains `2.0.1.0` | 770 | 8 | 0% | 0% | 2% | 49% | 7.2 | 0.00 | 1% | 5.1 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 709 | 8 | 0% | 0% | 3% | 54% | 7.2 | 0.07 | 1% | 6.2 | alive 5 (5-5) | |
| 5_06c | train `2.0.1.0` | 5% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 770 | 8 | 0% | 0% | 2% | 48% | 7.2 | 0.00 | 1% | 5.1 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 708 | 8 | 0% | 0% | 4% | 51% | 7.1 | 0.00 | 1% | 6.2 | alive 0 (0-0) | |
| 5_05e | train `2.0.1.0` | 7% (44%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 | 1-5 in 28% | 2.0.1.0: stages kills, but 100% of arrivals meet all 6 alive |
|  | train `2.0.2.0` | 7% (46%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 | 1-5 in 27% | 2.0.2.0: stages kills, but 100% of arrivals meet all 6 alive |
| | chains `2.0.1.0` | 770 | 8 | 0% | 0% | 2% | 48% | 7.2 | 0.62 | 1% | 5.1 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 711 | 8 | 0% | 0% | 4% | 51% | 7.1 | 0.55 | 2% | 6.2 | alive 6 (1-6) | |
| 5_05c | train `2.0.1.0` | 5% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 | 1-5 in 50% |  |
|  | train `2.0.2.0` | 5% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 | 1-5 in 50% |  |
| | chains `2.0.1.0` | 763 | 8 | 1% | 1% | 9% | 44% | 6.8 | 0.00 | 84% | 0.3 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 704 | 8 | 0% | 1% | 8% | 49% | 6.9 | 0.00 | 79% | 0.5 | alive 0 (0-0) | |
| 5_06w | train `2.0.1.0` | 5% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 763 | 8 | 1% | 1% | 9% | 44% | 6.8 | 0.00 | 84% | 0.3 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 704 | 8 | 0% | 1% | 8% | 49% | 6.9 | 0.00 | 79% | 0.5 | alive 0 (0-0) | |
| 5_64c | train `2.0.1.0` | 6% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 | 1-5 in 50% | 2.0.1.0: stages kills, but 100% of arrivals meet all 5 alive |
|  | train `2.0.2.0` | 6% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 | 1-5 in 50% | 2.0.2.0: stages kills, but 100% of arrivals meet all 5 alive |
| | chains `2.0.1.0` | 764 | 8 | 1% | 2% | 9% | 41% | 6.8 | 0.48 | 84% | 0.3 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 704 | 8 | 0% | 1% | 8% | 44% | 6.8 | 0.21 | 79% | 0.5 | alive 5 (5-5) | |
| 5_37s | train `2.0.1.0` | 6% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 730 | 8 | 2% | 8% | 32% | 21% | 5.4 | 0.23 | 6% | 4.7 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 675 | 8 | 2% | 7% | 23% | 28% | 5.9 | 0.36 | 12% | 4.2 | alive 3 (3-3) | |
| 8_5es | train `2.0.1.0` | 6% (4%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 4.5 | 1-4 in 48% | 2.0.1.0: stages kills, but 99% of arrivals meet all 5 alive |
|  | train `2.0.2.0` | 7% (5%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 | 1-4 in 48% | 2.0.2.0: stages kills, but 100% of arrivals meet all 5 alive |
| | chains `2.0.1.0` | 701 | 13 | 0% | 0% | 0% | 52% | 12.4 | 0.46 | 1% | 5.1 | alive 5 (0-5) | |
| | chains `2.0.2.0` | 648 | 13 | 0% | 0% | 0% | 44% | 12.3 | 0.50 | 0% | 6.0 | alive 5 (5-5) | |
| 8_4es | train `2.0.1.0` | 6% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 4.5 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 696 | 13 | 0% | 0% | 0% | 48% | 12.2 | 0.54 | 1% | 2.6 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 648 | 13 | 0% | 0% | 0% | 46% | 12.1 | 0.52 | 0% | 3.3 | alive 6 (6-6) | |
| 8_3es | train `2.0.1.0` | 6% (4%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 4.5 | 1-5 in 48% | 2.0.1.0: stages kills, but 100% of arrivals meet all 6 alive |
|  | train `2.0.2.0` | 6% (5%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 | 1-5 in 48% | 2.0.2.0: stages kills, but 100% of arrivals meet all 6 alive |
| | chains `2.0.1.0` | 696 | 13 | 0% | 0% | 1% | 38% | 11.7 | 0.32 | 1% | 2.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 649 | 13 | 0% | 0% | 1% | 38% | 11.6 | 0.44 | 0% | 3.6 | alive 6 (1-6) | |
| 8_3fw | train `2.0.1.0` | 6% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 4.5 |  |  |
|  | train `2.0.2.0` | 6% (1%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 693 | 13 | 0% | 0% | 3% | 55% | 12.0 | 0.40 | 1% | 2.1 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 646 | 13 | 0% | 0% | 2% | 48% | 11.8 | 0.36 | 2% | 2.2 | alive 6 (6-6) | |

## dodongo-crossing@d3first

- `2.0.1.0` gen1-walkers/s1r-c2-it000440 (commit 4147d381): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`
- `2.0.2.0` gen2-walkers/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 5_56s | train `2.0.1.0` | 49% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 49% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 742 | 8 | 2% | 6% | 27% | 24% | 5.7 | 0.00 | 7% | 4.6 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 694 | 8 | 1% | 5% | 21% | 32% | 6.1 | 0.00 | 12% | 4.2 | alive 3 (3-3) | |
| 7_0cs | train `2.0.1.0` | 51% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 51% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 680 | 9 | 2% | 8% | 32% | 11% | 6.0 | 0.02 | 0% | 3.3 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 509 | 9 | 5% | 13% | 42% | 9% | 5.4 | 0.02 | 0% | 3.4 | alive 3 (3-3) | |

## equipment-room@d3first

- `2.0.1.0` gen1-rooms/s1r3-c1 (commit a2cb9880): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-rooms/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_0fcave | train `2.0.1.0` | 6% (4%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 6% (2%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 875 | 3 | 8% | 37% | 12% | 59% | 2.5 | 0.11 | 0% | 6.3 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 877 | 3 | 5% | 28% | 9% | 66% | 2.6 | 0.14 | 0% | 5.4 | alive 4 (4-4) | |
| 4_60cave | train `2.0.1.0` | 6% (4%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 6% (3%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  | 2.0.2.0: 47% arrive at ≤2♥, the draw 29% |
| | chains `2.0.1.0` | 815 | 4 | 4% | 19% | 19% | 41% | 3.2 | 0.14 | 7% | 2.2 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 780 | 4 | 15% | 47% | 47% | 21% | 2.5 | 0.13 | 37% | 1.0 | alive 4 (4-4) | |
| 1_7fcave | train `2.0.1.0` | 6% (4%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 6% (2%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 770 | 5 | 0% | 0% | 1% | 45% | 4.4 | 0.17 | 67% | 1.3 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 712 | 5 | 0% | 1% | 4% | 57% | 4.5 | 0.19 | 73% | 1.1 | alive 4 (4-4) | |
| 5_07cave | train `2.0.1.0` | 11% (4%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 11% (3%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 770 | 8 | 0% | 0% | 2% | 49% | 7.2 | 0.02 | 1% | 5.1 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 708 | 8 | 0% | 0% | 4% | 53% | 7.1 | 0.02 | 1% | 6.2 | alive 4 (4-4) | |
| 5_04cave | train `2.0.1.0` | 6% (4%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 6% (3%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 763 | 8 | 0% | 1% | 8% | 55% | 7.0 | 0.15 | 84% | 0.3 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 704 | 8 | 0% | 1% | 7% | 57% | 7.0 | 0.08 | 77% | 0.5 | alive 4 (4-4) | |
| 5_07cave_v2 | train `2.0.1.0` | 11% (4%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 11% (3%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 764 | 8 | 1% | 1% | 9% | 44% | 6.8 | 0.05 | 84% | 0.3 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 704 | 8 | 0% | 1% | 8% | 49% | 6.9 | 0.07 | 79% | 0.5 | alive 4 (4-4) | |
| 7_4acave | train `2.0.1.0` | 6% (4%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 6% (3%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 738 | 9 | 1% | 2% | 17% | 14% | 6.7 | 0.13 | 51% | 2.7 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 677 | 9 | 1% | 2% | 16% | 14% | 6.7 | 0.06 | 10% | 5.3 | alive 4 (4-4) | |
| 7_7bcave | train `2.0.1.0` | 6% (4%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 6% (2%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 627 | 9 | 2% | 8% | 34% | 6% | 5.8 | 0.06 | 1% | 2.3 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 492 | 9 | 4% | 12% | 42% | 5% | 5.3 | 0.06 | 0% | 2.4 | alive 4 (4-4) | |
| 6_08cave | train `2.0.1.0` | 5% (5%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 6% (3%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 615 | 12 | 3% | 9% | 44% | 8% | 6.7 | 0.04 | 6% | 5.9 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 572 | 12 | 4% | 9% | 47% | 6% | 6.7 | 0.05 | 2% | 6.6 | alive 4 (4-4) | |
| 8_2fcave | train `2.0.1.0` | 5% (5%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 5% (3%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 693 | 13 | 0% | 0% | 3% | 55% | 11.9 | 0.05 | 0% | 7.1 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 646 | 13 | 0% | 0% | 3% | 54% | 11.8 | 0.05 | 0% | 7.1 | alive 4 (4-4) | |
| 9_60cave | train `2.0.1.0` | 5% (4%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 6% (3%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.5 |  |  |
| | chains `2.0.1.0` | 696 | 15 | 0% | 0% | 0% | 49% | 14.2 | 0.05 | 0% | 4.4 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 648 | 15 | 0% | 0% | 0% | 46% | 14.0 | 0.05 | 0% | 4.9 | alive 4 (4-4) | |
| 9_00cave | train `2.0.1.0` | 6% (5%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 6% (3%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 3.0 |  |  |
| | chains `2.0.1.0` | 689 | 15 | 1% | 2% | 26% | 4% | 9.7 | 0.12 | 29% | 1.6 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 643 | 15 | 1% | 1% | 24% | 7% | 9.8 | 0.04 | 18% | 1.6 | alive 4 (4-4) | |
| 9_70cave | train `2.0.1.0` | 5% (5%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 5% (3%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.5 |  |  |
| | chains `2.0.1.0` | 658 | 15 | 2% | 5% | 51% | 2% | 7.7 | 0.01 | 0% | 5.1 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 615 | 15 | 1% | 4% | 42% | 2% | 8.3 | 0.00 | 1% | 5.0 | alive 4 (4-4) | |
| 9_75cave | train `2.0.1.0` | 11% (4%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 10% (3%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.5 |  |  |
| | chains `2.0.1.0` | 657 | 15 | 3% | 8% | 53% | 2% | 7.3 | 0.06 | 0% | 4.9 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 614 | 15 | 1% | 2% | 39% | 1% | 8.5 | 0.02 | 1% | 5.0 | alive 4 (4-4) | |
| 9_4fcave | train `2.0.1.0` | 6% (5%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 5% (3%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 582 | 15 | 3% | 8% | 66% | 1% | 6.6 | 0.10 | 2% | 4.7 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 590 | 15 | 2% | 6% | 59% | 0% | 7.0 | 0.03 | 5% | 4.7 | alive 4 (4-4) | |
| 9_75cave_v2 | train `2.0.1.0` | 11% (4%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 10% (3%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 580 | 15 | 4% | 8% | 68% | 1% | 6.5 | 0.10 | 2% | 5.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 589 | 15 | 2% | 6% | 59% | 0% | 6.9 | 0.02 | 5% | 4.7 | alive 4 (4-4) | |
| 9_67cave | train `2.0.1.0` | 5% (4%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.0 |  | 2.0.1.0: 17% arrive at ≤2♥, the draw 2%; 2.0.1.0: 11% arrive under the draw's lowest 2♥ |
|  | train `2.0.2.0` | 5% (3%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 3.5 |  |  |
| | chains `2.0.1.0` | 516 | 15 | 7% | 17% | 79% | 0% | 5.2 | 0.06 | 5% | 4.9 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 550 | 15 | 5% | 12% | 74% | 0% | 5.8 | 0.02 | 5% | 4.6 | alive 4 (4-4) | |
| 9_77cave | train `2.0.1.0` | 5% (5%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 3.5 |  | 2.0.1.0: 22% arrive at ≤2♥, the draw 2%; 2.0.1.0: 15% arrive under the draw's lowest 2♥ |
|  | train `2.0.2.0` | 5% (3%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 3.0 |  |  |
| | chains `2.0.1.0` | 504 | 15 | 9% | 22% | 83% | 0% | 4.9 | 0.06 | 13% | 4.1 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 541 | 15 | 7% | 14% | 78% | 0% | 5.5 | 0.05 | 13% | 3.9 | alive 4 (4-4) | |

## ganon@d3first

- `2.0.1.0` gen1-ganon/s1r (commit d611d444): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `never`
- `2.0.2.0` gen2-ganon/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `never`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 9_42s | train `2.0.1.0` | 59% (0%) | 15 | 6% | 14% | 49% | 25% | 8.4 | | 56% | 2.0 |  | 2.0.1.0: 31% arrive at ≤2♥, the draw 14%; 2.0.1.0: 50% of resets from the chain_hp table, whose 224 entries here average 5.2♥ (0% full); arrivals 4.0♥ (0% full) |
|  | train `2.0.2.0` | 60% (2%) | 15 | 5% | 14% | 48% | 25% | 8.5 | | 6% | 3.0 |  |  |
| | chains `2.0.1.0` | 426 | 15 | 13% | 31% | 89% | 0% | 4.0 | 0.82 | 15% | 4.1 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 502 | 15 | 9% | 21% | 85% | 0% | 4.7 | 1.10 | 14% | 3.9 | alive 1 (1-1) | |
| 9_32s | train `2.0.1.0` | 41% (0%) | 15 | 6% | 13% | 48% | 25% | 8.4 | | 56% | 2.0 |  | 2.0.1.0: 32% arrive at ≤2♥, the draw 13%; 2.0.1.0: 50% of resets from the chain_hp table, whose 404 entries here average 5.3♥ (0% full); arrivals 3.8♥ (0% full) |
|  | train `2.0.2.0` | 40% (2%) | 15 | 6% | 13% | 48% | 25% | 8.5 | | 6% | 3.0 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 404 entries here average 5.3♥ (0% full); arrivals 4.0♥ (0% full) |
| | chains `2.0.1.0` | 350 | 15 | 13% | 32% | 94% | 0% | 3.8 | 0.10 | 15% | 4.1 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 448 | 15 | 13% | 27% | 90% | 0% | 4.0 | 0.00 | 13% | 3.9 | alive 0 (0-0) | |

## gibdo@d3first

- `2.0.1.0` gen1-walkers/s1r-c2-it000440 (commit 4147d381): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`
- `2.0.2.0` gen2-walkers/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 5_76s | train `2.0.1.0` | 12% (2%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 11% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 32% | 7.2 | 0.00 | 0% | 5.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 1% | 43% | 7.4 | 0.00 | 1% | 7.7 | alive 0 (0-0) | |
| 5_66s | train `2.0.1.0` | 12% (4%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 12% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 770 | 8 | 0% | 0% | 0% | 59% | 7.5 | 0.02 | 0% | 6.7 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 711 | 8 | 0% | 0% | 0% | 67% | 7.6 | 0.11 | 1% | 7.8 | alive 3 (3-3) | |
| 5_65e | train `2.0.1.0` | 13% (4%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 13% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 771 | 8 | 0% | 0% | 0% | 58% | 7.5 | 0.30 | 1% | 5.7 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 711 | 8 | 0% | 0% | 1% | 67% | 7.5 | 0.38 | 1% | 6.8 | alive 5 (5-5) | |
| 5_65w | train `2.0.1.0` | 13% (4%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 13% (2%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 776 | 8 | 1% | 3% | 14% | 30% | 6.3 | 0.36 | 83% | 0.4 | alive 5 (0-5) | |
| | chains `2.0.2.0` | 703 | 8 | 0% | 2% | 10% | 39% | 6.6 | 0.25 | 79% | 0.5 | alive 5 (1-5) | |
| 5_66w | train `2.0.1.0` | 14% (4%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 15% (2%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 749 | 8 | 1% | 5% | 19% | 26% | 6.0 | 0.48 | 8% | 3.7 | alive 3 (1-3) | |
| | chains `2.0.2.0` | 699 | 8 | 1% | 3% | 13% | 35% | 6.4 | 0.49 | 15% | 3.4 | alive 3 (1-3) | |
| 5_47s | train `2.0.1.0` | 13% (3%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 14% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 742 | 8 | 2% | 6% | 27% | 24% | 5.7 | 0.34 | 7% | 4.6 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 692 | 8 | 2% | 5% | 22% | 32% | 6.0 | 0.28 | 12% | 4.2 | alive 5 (5-5) | |
| 5_26e | train `2.0.1.0` | 12% (4%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 12% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 719 | 8 | 2% | 9% | 33% | 14% | 5.2 | 0.01 | 6% | 4.7 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 663 | 8 | 2% | 8% | 25% | 17% | 5.6 | 0.02 | 12% | 4.2 | alive 5 (5-5) | |
| 5_14s | train `2.0.1.0` | 12% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 11% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 641 | 9 | 0% | 6% | 38% | 4% | 5.5 | 0.00 | 27% | 1.9 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 595 | 9 | 0% | 4% | 41% | 5% | 5.4 | 0.00 | 39% | 1.6 | alive 0 (0-0) | |

## goriya@d3first

- `2.0.1.0` gen1-goriya/s1 (commit b0e67310): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(7, 0x1a)": [1, 5], "(7, 0x1b)": [1, 5], "(7, 0x49)": [1, 5]}, "room_kills_share": 0.5}`, items.bombs `free`
- `2.0.2.0` gen2-goriya/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(7, 0x1a)": [1, 5], "(7, 0x1b)": [1, 5], "(7, 0x49)": [1, 5]}, "room_kills_share": 0.5}`, items.bombs `free`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1_23s | train `2.0.1.0` | 6% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 770 | 5 | 0% | 0% | 0% | 61% | 4.7 | 0.21 | 96% | 0.1 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 713 | 5 | 0% | 0% | 0% | 65% | 4.7 | 0.22 | 98% | 0.0 | alive 3 (3-3) | |
| 1_23w | train `2.0.1.0` | 5% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 770 | 5 | 0% | 1% | 3% | 36% | 4.3 | 0.00 | 67% | 1.3 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 711 | 5 | 0% | 3% | 7% | 47% | 4.3 | 0.00 | 73% | 1.1 | alive 0 (0-0) | |
| 1_44w | train `2.0.1.0` | 6% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 770 | 5 | 0% | 1% | 4% | 36% | 4.3 | 0.24 | 67% | 1.3 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 711 | 5 | 0% | 3% | 6% | 47% | 4.3 | 0.18 | 73% | 1.1 | alive 3 (3-3) | |
| 2_5es | train `2.0.1.0` | 6% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 771 | 7 | 0% | 0% | 0% | 58% | 6.5 | 0.24 | 11% | 2.8 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 711 | 7 | 0% | 0% | 0% | 75% | 6.8 | 0.20 | 90% | 0.3 | alive 5 (5-5) | |
| 2_1es | train `2.0.1.0` | 6% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 771 | 7 | 0% | 0% | 1% | 73% | 6.7 | 0.21 | 10% | 3.1 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 711 | 7 | 0% | 0% | 0% | 73% | 6.7 | 0.17 | 88% | 0.4 | alive 5 (5-5) | |
| 7_79s | train `2.0.1.0` | 5% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 2% | 24% | 7.8 | 0.00 | 9% | 6.0 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 383 | 9 | 0% | 1% | 7% | 23% | 7.5 | 0.00 | 10% | 6.5 | alive 0 (0-0) | |
| 7_69s | train `2.0.1.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 769 | 9 | 0% | 1% | 3% | 53% | 8.2 | 0.35 | 5% | 4.3 | alive 5 (2-5) | |
| | chains `2.0.2.0` | 690 | 9 | 0% | 1% | 5% | 57% | 8.1 | 0.40 | 6% | 7.1 | alive 5 (4-5) | |
| 7_59s | train `2.0.1.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 765 | 9 | 0% | 1% | 3% | 37% | 7.9 | 0.07 | 9% | 3.4 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 690 | 9 | 0% | 1% | 6% | 34% | 7.7 | 0.11 | 8% | 6.2 | alive 6 (5-6) | |
| 7_49s | train `2.0.1.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 2.5 | 1-5 in 50% | 2.0.1.0: stages kills, but 97% of arrivals meet all 6 alive |
|  | train `2.0.2.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.5 | 1-5 in 50% | 2.0.2.0: stages kills, but 99% of arrivals meet all 6 alive |
| | chains `2.0.1.0` | 764 | 9 | 0% | 0% | 4% | 33% | 7.8 | 0.50 | 9% | 3.4 | alive 6 (0-6) | |
| | chains `2.0.2.0` | 690 | 9 | 1% | 2% | 6% | 29% | 7.6 | 0.38 | 8% | 6.2 | alive 6 (0-6) | |
| 7_38e | train `2.0.1.0` | 5% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 762 | 9 | 0% | 1% | 12% | 26% | 7.2 | 0.06 | 9% | 3.4 | alive 6 (5-6) | |
| | chains `2.0.2.0` | 685 | 9 | 0% | 1% | 12% | 27% | 7.3 | 0.04 | 8% | 6.2 | alive 6 (6-6) | |
| 7_28s | train `2.0.1.0` | 5% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 762 | 9 | 0% | 1% | 12% | 25% | 7.1 | 0.00 | 9% | 3.5 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 685 | 9 | 0% | 1% | 12% | 26% | 7.2 | 0.00 | 8% | 6.2 | alive 0 (0-0) | |
| 7_18s | train `2.0.1.0` | 5% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 762 | 9 | 0% | 1% | 12% | 25% | 7.1 | 0.06 | 9% | 3.5 | alive 6 (4-6) | |
| | chains `2.0.2.0` | 685 | 9 | 0% | 1% | 12% | 26% | 7.2 | 0.01 | 8% | 6.2 | alive 6 (5-6) | |
| 7_19w | train `2.0.1.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 762 | 9 | 0% | 2% | 13% | 23% | 7.0 | 0.37 | 10% | 3.5 | alive 6 (4-6) | |
| | chains `2.0.2.0` | 685 | 9 | 0% | 1% | 12% | 26% | 7.2 | 0.42 | 8% | 6.2 | alive 6 (6-6) | |
| 7_1aw | train `2.0.1.0` | 5% (1%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 56% | 2.0 | 1-5 in 50% | 2.0.1.0: stages kills, but 98% of arrivals meet all 6 alive |
|  | train `2.0.2.0` | 5% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.0 | 1-5 in 50% | 2.0.2.0: stages kills, but 100% of arrivals meet all 6 alive |
| | chains `2.0.1.0` | 759 | 9 | 1% | 2% | 16% | 15% | 6.7 | 0.12 | 52% | 2.6 | alive 6 (4-6) | |
| | chains `2.0.2.0` | 683 | 9 | 1% | 2% | 15% | 17% | 6.8 | 0.15 | 10% | 5.3 | alive 6 (5-6) | |
| 7_1ac | train `2.0.1.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 56% | 2.0 | 1-5 in 50% | 2.0.1.0: stages kills, but 91% of arrivals meet all 6 alive |
|  | train `2.0.2.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.0 | 1-5 in 50% | 2.0.2.0: stages kills, but 96% of arrivals meet all 6 alive |
| | chains `2.0.1.0` | 737 | 9 | 1% | 2% | 19% | 10% | 6.5 | 0.24 | 51% | 2.7 | alive 6 (2-6) | |
| | chains `2.0.2.0` | 677 | 9 | 1% | 2% | 17% | 13% | 6.7 | 0.25 | 10% | 5.3 | alive 6 (4-6) | |
| 7_1bw | train `2.0.1.0` | 6% (12%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 56% | 2.0 | 1-5 in 44% | 2.0.1.0: stages kills, but 99% of arrivals meet all 6 alive |
|  | train `2.0.2.0` | 7% (12%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 4.5 | 1-5 in 44% | 2.0.2.0: stages kills, but 100% of arrivals meet all 6 alive |
| | chains `2.0.1.0` | 761 | 9 | 1% | 4% | 23% | 7% | 6.2 | 0.73 | 47% | 2.4 | alive 6 (3-6) | |
| | chains `2.0.2.0` | 681 | 9 | 1% | 3% | 20% | 9% | 6.4 | 1.34 | 11% | 4.4 | alive 6 (0-6) | |
| 7_29c | train `2.0.1.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 6% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 626 | 9 | 2% | 8% | 35% | 6% | 5.8 | 0.38 | 1% | 2.3 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 492 | 9 | 5% | 13% | 43% | 4% | 5.3 | 0.26 | 0% | 2.4 | alive 6 (6-6) | |
| 7_2bw | train `2.0.1.0` | 5% (0%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 607 | 10 | 0% | 5% | 35% | 3% | 6.1 | 0.00 | 52% | 1.5 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 451 | 10 | 0% | 4% | 39% | 2% | 5.9 | 0.00 | 42% | 1.4 | alive 0 (0-0) | |

## lanmola@d3first

- `2.0.1.0` gen1-others/s1r4 (commit ed5ac939): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `free`
- `2.0.2.0` gen2-others/s1-c1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `free`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 9_55e | train `2.0.1.0` | 100% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 100% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.5 |  |  |
| | chains `2.0.1.0` | 696 | 15 | 0% | 0% | 0% | 49% | 14.2 | 0.00 | 0% | 4.4 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 648 | 15 | 0% | 0% | 0% | 46% | 14.0 | 0.00 | 0% | 4.9 | alive 1 (1-1) | |

## like-like@d3first

- `2.0.1.0` gen1-walkers/s1r-c2-it000440 (commit 4147d381): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(9, 0x14)": [1, 4]}, "room_kills_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-walkers/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(9, 0x14)": [1, 4]}, "room_kills_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 4_32w | train `2.0.1.0` | 15% (7%) | 4 | 19% | 38% | 38% | 33% | 2.7 | | 6% | 3.5 |  | 2.0.1.0: 47% of resets from the chain_hp table, whose 1745 entries here average 2.3♥ (14% full); arrivals 3.6♥ (54% full) |
|  | train `2.0.2.0` | 19% (1%) | 4 | 19% | 39% | 39% | 32% | 2.6 | | 6% | 2.5 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 1745 entries here average 2.3♥ (14% full); arrivals 3.4♥ (45% full) |
| | chains `2.0.1.0` | 842 | 4 | 0% | 5% | 5% | 54% | 3.6 | 0.40 | 6% | 2.2 | alive 4 (3-4) | |
| | chains `2.0.2.0` | 799 | 4 | 1% | 9% | 9% | 45% | 3.4 | 0.98 | 37% | 1.0 | alive 4 (4-4) | |
| 4_32c | train `2.0.1.0` | 12% (7%) | 4 | 19% | 38% | 38% | 33% | 2.7 | | 6% | 3.5 |  | 2.0.1.0: 46% of resets from the chain_hp table, whose 1745 entries here average 2.3♥ (14% full); arrivals 3.1♥ (37% full) |
|  | train `2.0.2.0` | 12% (2%) | 4 | 19% | 39% | 39% | 32% | 2.6 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 804 | 4 | 4% | 22% | 22% | 37% | 3.1 | 0.00 | 7% | 2.2 | alive 2 (1-2) | |
| | chains `2.0.2.0` | 771 | 4 | 18% | 50% | 50% | 18% | 2.4 | 0.12 | 37% | 1.0 | alive 2 (1-2) | |
| 6_1dc | train `2.0.1.0` | 11% (9%) | 12 | 3% | 10% | 41% | 30% | 7.6 | | 6% | 5.0 |  | 2.0.1.0: 45% of resets from the chain_hp table, whose 703 entries here average 5.5♥ (6% full); arrivals 6.7♥ (7% full) |
|  | train `2.0.2.0` | 10% (3%) | 12 | 3% | 11% | 42% | 29% | 7.5 | | 6% | 5.5 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 703 entries here average 5.5♥ (6% full); arrivals 6.6♥ (6% full) |
| | chains `2.0.1.0` | 614 | 12 | 3% | 9% | 45% | 7% | 6.7 | 0.00 | 6% | 6.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 572 | 12 | 4% | 9% | 47% | 6% | 6.6 | 0.00 | 2% | 6.6 | alive 4 (4-4) | |
| 9_56s | train `2.0.1.0` | 13% (8%) | 15 | 0% | 1% | 12% | 72% | 13.2 | | 6% | 4.5 |  | 2.0.1.0: 46% of resets from the chain_hp table, whose 3519 entries here average 15.0♥ (98% full); arrivals 14.4♥ (49% full) |
|  | train `2.0.2.0` | 13% (2%) | 15 | 0% | 1% | 12% | 74% | 13.3 | | 6% | 5.0 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 3519 entries here average 15.0♥ (98% full); arrivals 14.3♥ (52% full) |
| | chains `2.0.1.0` | 696 | 15 | 0% | 0% | 0% | 49% | 14.4 | 0.22 | 0% | 5.4 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 648 | 15 | 0% | 0% | 0% | 52% | 14.3 | 0.27 | 0% | 5.9 | alive 4 (4-4) | |
| 9_14c | train `2.0.1.0` | 12% (34%) | 15 | 0% | 1% | 15% | 47% | 12.5 | | 6% | 4.0 | 1-4 in 33% | 2.0.1.0: stages kills, but 100% of arrivals meet all 5 alive |
|  | train `2.0.2.0` | 12% (9%) | 15 | 0% | 1% | 13% | 46% | 12.8 | | 6% | 4.5 | 1-4 in 46% | 2.0.2.0: stages kills, but 100% of arrivals meet all 5 alive |
| | chains `2.0.1.0` | 696 | 15 | 0% | 0% | 0% | 45% | 14.2 | 0.14 | 0% | 4.4 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 648 | 15 | 0% | 0% | 0% | 41% | 14.0 | 0.16 | 0% | 4.9 | alive 5 (5-5) | |
| 9_51s | train `2.0.1.0` | 12% (9%) | 15 | 3% | 9% | 46% | 28% | 9.0 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 12% (2%) | 15 | 4% | 10% | 47% | 27% | 8.8 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 552 | 15 | 6% | 15% | 75% | 0% | 5.7 | 0.30 | 2% | 5.0 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 580 | 15 | 3% | 10% | 64% | 0% | 6.4 | 0.19 | 6% | 4.7 | alive 6 (6-6) | |
| 9_41s | train `2.0.1.0` | 12% (8%) | 15 | 3% | 9% | 46% | 28% | 9.0 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 12% (2%) | 15 | 4% | 9% | 48% | 26% | 8.8 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 547 | 15 | 7% | 15% | 78% | 0% | 5.5 | 0.02 | 2% | 5.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 580 | 15 | 4% | 11% | 68% | 0% | 6.2 | 0.03 | 6% | 4.7 | alive 4 (4-4) | |
| 9_03e | train `2.0.1.0` | 11% (9%) | 15 | 4% | 13% | 47% | 27% | 8.7 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 11% (2%) | 15 | 4% | 14% | 49% | 26% | 8.5 | | 6% | 3.0 |  |  |
| | chains `2.0.1.0` | 501 | 15 | 9% | 22% | 83% | 0% | 4.9 | 0.00 | 14% | 4.1 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 541 | 15 | 7% | 14% | 78% | 0% | 5.5 | 0.00 | 13% | 3.9 | alive 4 (4-4) | |

## moldorm@d3first

- `2.0.1.0` gen1-walkers/s1r-c2-it000440 (commit 4147d381): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `free`
- `2.0.2.0` gen2-walkers/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `free`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2_3es | train `2.0.1.0` | 100% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 100% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 771 | 7 | 0% | 0% | 1% | 60% | 6.5 | 0.32 | 10% | 3.2 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 711 | 7 | 0% | 0% | 0% | 76% | 6.8 | 0.43 | 88% | 0.4 | alive 1 (1-1) | |

## ow-boulder@d3first

- `2.0.1.0` gen1-overworld/s1r2-c2-it000350 (commit b1595df1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-overworld/s1b (commit 1fd20685): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_17s | train `2.0.1.0` | 100% (1%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 100% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 15 | 0% | 0% | 0% | 28% | 14.5 | 0.26 | 0% | 6.7 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 348 | 15 | 0% | 0% | 0% | 31% | 14.5 | 0.24 | 0% | 6.9 | alive 0 (0-0) | |

## ow-ghini@d3first

- `2.0.1.0` gen1-overworld/s1r2-c2-it000350 (commit b1595df1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-overworld/s1b (commit 1fd20685): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_31r | train `2.0.1.0` | 20% (1%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 20% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 402 | 12 | 0% | 0% | 0% | 4% | 10.6 | 0.00 | 19% | 1.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 340 | 12 | 0% | 0% | 0% | 40% | 11.4 | 0.00 | 14% | 5.2 | alive 1 (1-1) | |
| 0_21s | train `2.0.1.0` | 20% (1%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 20% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 402 | 12 | 0% | 0% | 0% | 4% | 10.6 | 0.02 | 19% | 1.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 340 | 12 | 0% | 0% | 0% | 40% | 11.4 | 0.00 | 14% | 5.2 | alive 1 (1-1) | |
| 0_21cave | train `2.0.1.0` | 20% (0%) | 12 | 0% | 3% | 23% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 20% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 402 | 12 | 0% | 0% | 0% | 4% | 10.6 | 0.00 | 19% | 1.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 340 | 12 | 0% | 0% | 0% | 40% | 11.4 | 0.00 | 14% | 5.2 | alive 0 (0-0) | |
| 0_21c | train `2.0.1.0` | 20% (1%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 20% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 402 | 12 | 0% | 0% | 0% | 4% | 10.6 | 0.00 | 19% | 1.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 340 | 12 | 0% | 0% | 0% | 40% | 11.4 | 0.00 | 14% | 5.2 | alive 1 (1-1) | |
| 0_31n | train `2.0.1.0` | 20% (1%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 20% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 402 | 12 | 0% | 0% | 0% | 4% | 10.6 | 0.00 | 19% | 1.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 340 | 12 | 0% | 0% | 0% | 40% | 11.4 | 0.00 | 14% | 5.2 | alive 1 (1-1) | |

## ow-leever@d3first

- `2.0.1.0` gen1-overworld/s1r2-c2-it000350 (commit b1595df1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-overworld/s1b (commit 1fd20685): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_75e | train `2.0.1.0` | 8% (2%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 8% (1%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 600 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 600 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 6 (6-6) | |
| 0_48w | train `2.0.1.0` | 18% (2%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 18% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 472 | 5 | 0% | 0% | 0% | 73% | 4.9 | 0.03 | 24% | 0.8 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 413 | 5 | 0% | 0% | 0% | 66% | 4.8 | 0.15 | 93% | 0.1 | alive 4 (4-4) | |
| 0_29w | train `2.0.1.0` | 8% (1%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 8% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 6 | 0% | 0% | 0% | 75% | 5.9 | 0.00 | 16% | 3.6 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 411 | 6 | 0% | 0% | 0% | 77% | 5.9 | 0.00 | 85% | 0.6 | alive 4 (4-4) | |
| 0_2aw | train `2.0.1.0` | 8% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 8% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 6 | 0% | 0% | 0% | 75% | 5.9 | 0.00 | 16% | 3.6 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 411 | 6 | 0% | 0% | 0% | 77% | 5.9 | 0.00 | 85% | 0.6 | alive 6 (6-6) | |
| 0_2bw | train `2.0.1.0` | 8% (1%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 8% (1%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 6 | 0% | 0% | 0% | 75% | 5.9 | 0.00 | 16% | 3.6 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 411 | 6 | 0% | 0% | 0% | 77% | 5.9 | 0.00 | 85% | 0.6 | alive 6 (6-6) | |
| 0_0be | train `2.0.1.0` | 8% (2%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 8% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 35% | 7.3 | 0.05 | 0% | 5.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 49% | 7.5 | 0.14 | 1% | 7.7 | alive 1 (1-1) | |
| 0_0bc | train `2.0.1.0` | 8% (1%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 8% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 148 | 9 | 0% | 0% | 0% | 100% | 9.0 | 0.01 | 26% | 2.0 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 89 | 9 | 0% | 0% | 0% | 100% | 9.0 | 0.02 | 44% | 1.4 | alive 1 (1-1) | |
| 0_34r | train `2.0.1.0` | 9% (2%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 9% (1%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 1% | 45% | 8.3 | 0.35 | 9% | 6.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 384 | 9 | 0% | 0% | 4% | 49% | 8.1 | 0.30 | 10% | 6.5 | alive 4 (4-4) | |
| 0_34cave | train `2.0.1.0` | 8% (2%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 8% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 2% | 35% | 7.9 | 0.00 | 9% | 6.0 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 384 | 9 | 0% | 1% | 5% | 37% | 7.8 | 0.00 | 10% | 6.5 | alive 0 (0-0) | |
| 0_34c | train `2.0.1.0` | 8% (2%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 8% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 2% | 35% | 7.9 | 0.00 | 9% | 6.0 | alive 4 (3-4) | |
| | chains `2.0.2.0` | 384 | 9 | 0% | 1% | 5% | 37% | 7.8 | 0.00 | 10% | 6.5 | alive 4 (3-4) | |
| 0_48n | train `2.0.1.0` | 9% (2%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 9% (1%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 14 | 0% | 0% | 0% | 88% | 13.9 | 0.08 | 0% | 6.7 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 348 | 14 | 0% | 0% | 0% | 85% | 13.9 | 0.04 | 0% | 6.9 | alive 4 (1-4) | |
| 0_48w_v2 | train `2.0.1.0` | 18% (2%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 18% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 15 | 0% | 0% | 0% | 46% | 14.7 | 0.14 | 0% | 6.7 | alive 4 (1-4) | |
| | chains `2.0.2.0` | 348 | 15 | 0% | 0% | 0% | 42% | 14.6 | 0.16 | 0% | 6.9 | alive 4 (1-4) | |

## ow-lynel@d3first

- `2.0.1.0` gen1-overworld/s1r2-c2-it000350 (commit b1595df1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-overworld/s1b (commit 1fd20685): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_50e | train `2.0.1.0` | 12% (1%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 12% (0%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 422 | 10 | 0% | 0% | 0% | 94% | 10.0 | 0.11 | 20% | 1.7 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 351 | 10 | 0% | 0% | 0% | 97% | 10.0 | 0.07 | 14% | 5.1 | alive 5 (5-5) | |
| 0_60n | train `2.0.1.0` | 12% (1%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 12% (0%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 422 | 10 | 0% | 0% | 0% | 88% | 9.9 | 0.00 | 20% | 1.7 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 351 | 10 | 0% | 0% | 0% | 94% | 9.9 | 0.00 | 14% | 5.1 | alive 6 (6-6) | |
| 0_32w | train `2.0.1.0` | 13% (1%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 13% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 402 | 12 | 0% | 0% | 0% | 4% | 10.6 | 0.55 | 19% | 1.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 340 | 12 | 0% | 0% | 0% | 40% | 11.4 | 0.29 | 14% | 5.2 | alive 6 (6-6) | |
| 0_22s | train `2.0.1.0` | 12% (1%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 12% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 402 | 12 | 0% | 0% | 3% | 3% | 10.1 | 0.00 | 19% | 1.9 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 340 | 12 | 0% | 0% | 1% | 26% | 11.1 | 0.00 | 14% | 5.2 | alive 1 (1-1) | |
| 0_22c | train `2.0.1.0` | 12% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 12% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 96 | 13 | 0% | 0% | 0% | 100% | 13.0 | 0.00 | 8% | 6.1 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 48 | 13 | 0% | 0% | 0% | 100% | 13.0 | 0.00 | 4% | 6.2 | alive 1 (1-1) | |
| 0_07s | train `2.0.1.0` | 12% (1%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 13% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 15 | 0% | 0% | 0% | 15% | 14.2 | 0.03 | 0% | 6.7 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 348 | 15 | 0% | 0% | 0% | 17% | 14.2 | 0.27 | 0% | 6.9 | alive 1 (1-1) | |
| 0_06e | train `2.0.1.0` | 12% (1%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 12% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 15 | 0% | 0% | 0% | 15% | 14.2 | 0.00 | 0% | 6.7 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 348 | 15 | 0% | 0% | 0% | 16% | 13.9 | 0.00 | 0% | 6.9 | alive 6 (6-6) | |
| 0_05e | train `2.0.1.0` | 13% (5%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 14% (2%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 15 | 0% | 0% | 0% | 15% | 14.2 | 0.26 | 0% | 6.7 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 348 | 15 | 0% | 0% | 0% | 16% | 13.9 | 0.33 | 0% | 6.9 | alive 6 (6-6) | |

## ow-moblin@d3first

- `2.0.1.0` gen1-overworld/s1r2-c2-it000350 (commit b1595df1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-overworld/s1b (commit 1fd20685): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_73e | train `2.0.1.0` | 5% (5%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 520 | 4 | 0% | 0% | 0% | 100% | 4.0 | 0.03 | 6% | 3.8 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 500 | 4 | 0% | 0% | 0% | 100% | 4.0 | 0.05 | 8% | 2.2 | alive 4 (4-4) | |
| 0_63s | train `2.0.1.0` | 6% (4%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 6% (1%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 520 | 4 | 0% | 0% | 0% | 94% | 4.0 | 0.00 | 6% | 3.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 500 | 4 | 0% | 0% | 0% | 91% | 4.0 | 0.00 | 8% | 2.2 | alive 6 (6-6) | |
| 0_3dn | train `2.0.1.0` | 6% (4%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 6% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 7 | 0% | 0% | 0% | 75% | 6.9 | 0.46 | 18% | 2.7 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 411 | 7 | 0% | 0% | 0% | 77% | 6.9 | 0.21 | 85% | 0.4 | alive 4 (4-4) | |
| 0_3dcave | train `2.0.1.0` | 5% (5%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 7 | 0% | 0% | 0% | 35% | 6.4 | 0.00 | 18% | 2.7 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 411 | 7 | 0% | 0% | 0% | 57% | 6.6 | 0.00 | 85% | 0.4 | alive 0 (0-0) | |
| 0_3dc | train `2.0.1.0` | 6% (4%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 6% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 7 | 0% | 0% | 0% | 35% | 6.4 | 0.41 | 18% | 2.7 | alive 4 (3-4) | |
| | chains `2.0.2.0` | 411 | 7 | 0% | 0% | 0% | 57% | 6.6 | 0.12 | 85% | 0.4 | alive 4 (4-4) | |
| 0_4dn | train `2.0.1.0` | 5% (5%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 7 | 0% | 0% | 0% | 14% | 6.0 | 0.07 | 18% | 2.7 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 411 | 7 | 0% | 0% | 0% | 45% | 6.5 | 0.06 | 85% | 0.4 | alive 4 (4-4) | |
| 0_4dw | train `2.0.1.0` | 11% (5%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 11% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 84% | 7.9 | 0.01 | 0% | 5.8 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 88% | 7.9 | 0.01 | 1% | 7.7 | alive 4 (4-4) | |
| 0_3ds | train `2.0.1.0` | 6% (4%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 6% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 83% | 7.9 | 0.24 | 0% | 5.8 | alive 4 (3-4) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 85% | 7.9 | 0.14 | 1% | 7.7 | alive 4 (4-4) | |
| 0_53e | train `2.0.1.0` | 6% (5%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 6% (1%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 2% | 26% | 7.8 | 0.04 | 9% | 6.0 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 384 | 9 | 0% | 1% | 6% | 34% | 7.7 | 0.18 | 10% | 6.5 | alive 5 (5-5) | |
| 0_52e | train `2.0.1.0` | 6% (4%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 6% (1%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 2% | 25% | 7.8 | 0.02 | 9% | 6.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 383 | 9 | 0% | 1% | 7% | 24% | 7.5 | 0.01 | 10% | 6.5 | alive 4 (4-4) | |
| 0_42s | train `2.0.1.0` | 5% (5%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 2% | 24% | 7.8 | 0.00 | 9% | 6.0 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 383 | 9 | 0% | 1% | 7% | 23% | 7.5 | 0.00 | 10% | 6.5 | alive 1 (1-1) | |
| 0_42c | train `2.0.1.0` | 6% (5%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 6% (1%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 122 | 10 | 0% | 0% | 0% | 100% | 10.0 | 0.03 | 70% | 0.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 51 | 10 | 0% | 0% | 0% | 100% | 10.0 | 0.02 | 98% | 0.0 | alive 1 (1-1) | |
| 0_52n | train `2.0.1.0` | 5% (5%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 422 | 10 | 0% | 0% | 0% | 96% | 10.0 | 0.01 | 20% | 1.7 | alive 4 (3-4) | |
| | chains `2.0.2.0` | 351 | 10 | 0% | 0% | 0% | 99% | 10.0 | 0.01 | 14% | 5.1 | alive 4 (3-4) | |
| 0_51e | train `2.0.1.0` | 5% (4%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 422 | 10 | 0% | 0% | 0% | 94% | 10.0 | 0.00 | 20% | 1.7 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 351 | 10 | 0% | 0% | 0% | 97% | 10.0 | 0.00 | 14% | 5.1 | alive 5 (5-5) | |
| 0_4dw_v2 | train `2.0.1.0` | 11% (5%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 11% (1%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 13 | 0% | 0% | 0% | 75% | 12.9 | 0.05 | 2% | 6.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 348 | 13 | 0% | 0% | 0% | 82% | 12.9 | 0.05 | 1% | 6.9 | alive 4 (4-4) | |
| 0_5dn | train `2.0.1.0` | 6% (5%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 6% (1%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 13 | 0% | 0% | 0% | 69% | 12.8 | 0.29 | 2% | 6.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 348 | 13 | 0% | 0% | 0% | 77% | 12.8 | 0.18 | 1% | 6.9 | alive 4 (4-4) | |
| 0_6dn | train `2.0.1.0` | 5% (5%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 13 | 0% | 0% | 0% | 42% | 12.5 | 0.01 | 2% | 6.1 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 348 | 13 | 0% | 0% | 0% | 53% | 12.7 | 0.01 | 1% | 6.9 | alive 4 (4-4) | |
| 0_6dc | train `2.0.1.0` | 5% (5%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 96 | 14 | 0% | 0% | 0% | 100% | 14.0 | 0.00 | 1% | 5.8 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 48 | 14 | 0% | 0% | 0% | 100% | 14.0 | 0.00 | 2% | 6.0 | alive 4 (4-4) | |

## ow-octorok@d3first

- `2.0.1.0` gen1-overworld/s1r2-c2-it000350 (commit b1595df1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`
- `2.0.2.0` gen2-overworld/s1b (commit 1fd20685): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_64w | train `2.0.1.0` | 9% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 9% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 520 | 4 | 0% | 0% | 0% | 94% | 4.0 | 0.00 | 6% | 3.8 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 500 | 4 | 0% | 0% | 0% | 91% | 4.0 | 0.00 | 8% | 2.2 | alive 5 (5-5) | |
| 0_37e | train `2.0.1.0` | 9% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 9% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 472 | 5 | 0% | 0% | 0% | 48% | 4.6 | 0.00 | 24% | 0.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 413 | 5 | 0% | 0% | 0% | 24% | 4.4 | 0.00 | 93% | 0.1 | alive 1 (1-1) | |
| 0_37c | train `2.0.1.0` | 18% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 18% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 772 | 5 | 0% | 0% | 0% | 69% | 4.8 | 0.00 | 14% | 0.9 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 713 | 5 | 0% | 0% | 0% | 57% | 4.7 | 0.00 | 96% | 0.1 | alive 1 (1-1) | |
| 0_37c_v2 | train `2.0.1.0` | 18% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 18% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 171 | 6 | 0% | 0% | 0% | 100% | 6.0 | 0.03 | 44% | 2.5 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 111 | 6 | 0% | 0% | 0% | 100% | 6.0 | 0.01 | 47% | 2.1 | alive 1 (1-1) | |
| 0_4ce | train `2.0.1.0` | 10% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 10% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 7 | 0% | 0% | 0% | 13% | 5.9 | 0.11 | 18% | 2.7 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 415 | 7 | 0% | 0% | 0% | 43% | 6.5 | 0.15 | 85% | 0.4 | alive 5 (5-5) | |
| 0_3cs | train `2.0.1.0` | 9% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 9% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 7 | 0% | 0% | 1% | 11% | 5.8 | 0.01 | 18% | 2.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 411 | 7 | 0% | 0% | 0% | 27% | 6.3 | 0.00 | 83% | 0.5 | alive 1 (1-1) | |
| 0_3cc | train `2.0.1.0` | 9% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 4.5 |  |  |
|  | train `2.0.2.0` | 9% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 170 | 8 | 0% | 0% | 0% | 100% | 8.0 | 0.00 | 1% | 7.3 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 111 | 8 | 0% | 0% | 0% | 100% | 8.0 | 0.00 | 5% | 7.0 | alive 1 (1-1) | |
| 0_4cn | train `2.0.1.0` | 19% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 19% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 100% | 8.0 | 0.09 | 0% | 5.8 | alive 5 (1-5) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 100% | 8.0 | 0.06 | 1% | 7.7 | alive 5 (1-5) | |
| 0_3cr | train `2.0.1.0` | 9% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 9% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 13 | 0% | 0% | 0% | 100% | 13.0 | 0.05 | 2% | 6.0 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 348 | 13 | 0% | 0% | 0% | 100% | 13.0 | 0.05 | 1% | 6.9 | alive 1 (1-1) | |
| 0_4cn_v2 | train `2.0.1.0` | 19% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 19% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 13 | 0% | 0% | 0% | 89% | 12.9 | 0.10 | 2% | 6.0 | alive 5 (2-5) | |
| | chains `2.0.2.0` | 348 | 13 | 0% | 0% | 0% | 91% | 13.0 | 0.06 | 1% | 6.9 | alive 5 (1-5) | |
| 0_37r | train `2.0.1.0` | 9% (0%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 9% (0%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 14 | 0% | 0% | 0% | 100% | 14.0 | 0.01 | 0% | 6.7 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 348 | 14 | 0% | 0% | 0% | 100% | 14.0 | 0.01 | 0% | 6.9 | alive 1 (1-1) | |

## ow-peahat@d3first

- `2.0.1.0` gen1-overworld/s1r2-c2-it000350 (commit b1595df1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-overworld/s1b (commit 1fd20685): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_45s | train `2.0.1.0` | 14% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 14% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 520 | 4 | 0% | 0% | 0% | 59% | 3.7 | 0.00 | 6% | 3.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 500 | 4 | 0% | 0% | 0% | 74% | 3.9 | 0.00 | 8% | 2.2 | alive 1 (1-1) | |
| 0_45c | train `2.0.1.0` | 14% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 14% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 172 | 5 | 0% | 0% | 0% | 100% | 5.0 | 0.00 | 65% | 0.6 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 113 | 5 | 0% | 0% | 0% | 100% | 5.0 | 0.00 | 74% | 0.4 | alive 1 (1-1) | |
| 0_1ds | train `2.0.1.0` | 14% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 14% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 45% | 7.5 | 0.04 | 0% | 5.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 67% | 7.8 | 0.00 | 1% | 7.7 | alive 6 (6-6) | |
| 0_1fw | train `2.0.1.0` | 14% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 15% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 43% | 7.4 | 0.01 | 0% | 5.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 57% | 7.6 | 0.00 | 1% | 7.7 | alive 6 (6-6) | |
| 0_1fn | train `2.0.1.0` | 14% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 14% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 42% | 7.4 | 0.00 | 0% | 5.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 57% | 7.6 | 0.00 | 1% | 7.7 | alive 6 (6-6) | |
| 0_1de | train `2.0.1.0` | 15% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 14% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 39% | 7.4 | 0.00 | 0% | 5.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 57% | 7.6 | 0.00 | 1% | 7.7 | alive 6 (6-6) | |
| 0_45r | train `2.0.1.0` | 14% (1%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 14% (0%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 448 | 9 | 0% | 0% | 0% | 97% | 9.0 | 0.08 | 8% | 6.0 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 389 | 9 | 0% | 0% | 0% | 97% | 9.0 | 0.09 | 10% | 6.5 | alive 1 (1-1) | |

## ow-start@d3first

- `2.0.1.0` gen1-overworld/s1r2-c2-it000350 (commit b1595df1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-overworld/s1b (commit 1fd20685): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_77cave | train `2.0.1.0` | 14% (34%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 12% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 600 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 600 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 0 (0-0) | |
| 0_77c | train `2.0.1.0` | 14% (16%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 13% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 600 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 600 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 0 (0-0) | |
| 0_0fs | train `2.0.1.0` | 11% (14%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 12% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 42% | 7.4 | 0.00 | 0% | 5.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 57% | 7.6 | 0.00 | 1% | 7.7 | alive 0 (0-0) | |
| 0_0fcave | train `2.0.1.0` | 13% (54%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 13% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 42% | 7.4 | 0.00 | 0% | 5.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 57% | 7.6 | 0.00 | 1% | 7.7 | alive 0 (0-0) | |
| 0_0fc | train `2.0.1.0` | 11% (64%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 12% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 42% | 7.4 | 0.00 | 0% | 5.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 57% | 7.6 | 0.00 | 1% | 7.7 | alive 0 (0-0) | |
| 0_2fs | train `2.0.1.0` | 13% (12%) | 11 | 0% | 5% | 24% | 50% | 8.5 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 12% (0%) | 11 | 0% | 5% | 24% | 50% | 8.5 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 497 | 11 | 0% | 0% | 0% | 5% | 9.8 | 0.00 | 20% | 1.9 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 368 | 11 | 0% | 0% | 0% | 48% | 10.5 | 0.00 | 14% | 5.3 | alive 0 (0-0) | |
| 0_2fcave | train `2.0.1.0` | 12% (645%) | 11 | 0% | 5% | 24% | 50% | 8.5 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 13% (0%) | 11 | 0% | 5% | 24% | 50% | 8.5 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 497 | 11 | 0% | 0% | 0% | 5% | 9.8 | 0.00 | 20% | 1.9 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 368 | 11 | 0% | 0% | 0% | 48% | 10.5 | 0.00 | 14% | 5.3 | alive 0 (0-0) | |
| 0_2fc | train `2.0.1.0` | 12% (19%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 12% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 497 | 12 | 0% | 0% | 0% | 5% | 10.7 | 0.00 | 20% | 1.9 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 368 | 12 | 0% | 0% | 0% | 48% | 11.4 | 0.00 | 14% | 5.3 | alive 0 (0-0) | |

## ow-tektite@d3first

- `2.0.1.0` gen1-overworld/s1r2-c2-it000350 (commit b1595df1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`
- `2.0.2.0` gen2-overworld/s1b (commit 1fd20685): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_76e | train `2.0.1.0` | 10% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 10% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 600 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 600 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 4 (4-4) | |
| 0_74e | train `2.0.1.0` | 10% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 10% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 600 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 600 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 1 (1-1) | |
| 0_74c | train `2.0.1.0` | 10% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 10% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 220 | 4 | 0% | 0% | 0% | 100% | 4.0 | 0.00 | 14% | 4.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 200 | 4 | 0% | 0% | 0% | 100% | 4.0 | 0.00 | 19% | 4.0 | alive 1 (1-1) | |
| 0_2cw | train `2.0.1.0` | 10% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 10% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 6 | 0% | 0% | 0% | 75% | 5.9 | 0.05 | 16% | 3.6 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 411 | 6 | 0% | 0% | 0% | 77% | 5.9 | 0.02 | 85% | 0.6 | alive 4 (4-4) | |
| 0_2ccave | train `2.0.1.0` | 10% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 10% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 6 | 0% | 0% | 0% | 71% | 5.8 | 0.00 | 18% | 2.7 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 411 | 6 | 0% | 0% | 0% | 76% | 5.9 | 0.00 | 85% | 0.4 | alive 0 (0-0) | |
| 0_2cc | train `2.0.1.0` | 10% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 10% (0%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 7 | 0% | 0% | 0% | 71% | 6.8 | 0.00 | 18% | 2.7 | alive 3 (0-4) | |
| | chains `2.0.2.0` | 411 | 7 | 0% | 0% | 0% | 76% | 6.9 | 0.00 | 85% | 0.4 | alive 3 (1-4) | |
| 0_1ew | train `2.0.1.0` | 11% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 11% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 44% | 7.5 | 0.19 | 0% | 5.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 67% | 7.7 | 0.14 | 1% | 7.7 | alive 6 (6-6) | |
| 0_1ee | train `2.0.1.0` | 10% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 10% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 41% | 7.4 | 0.01 | 0% | 5.8 | alive 4 (1-6) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 57% | 7.6 | 0.01 | 1% | 7.7 | alive 4 (0-6) | |
| 0_0ds | train `2.0.1.0` | 10% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 11% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 39% | 7.4 | 0.07 | 0% | 5.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 57% | 7.6 | 0.11 | 1% | 7.7 | alive 6 (6-6) | |
| 0_0ce | train `2.0.1.0` | 10% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 10% (0%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 35% | 7.3 | 0.00 | 0% | 5.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 49% | 7.5 | 0.00 | 1% | 7.7 | alive 6 (6-6) | |

## ow-zora@d3first

- `2.0.1.0` gen1-overworld/s1r2-c2-it000350 (commit b1595df1): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-overworld/s1b (commit 1fd20685): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0_65w | train `2.0.1.0` | 4% (67%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 3% (2%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 520 | 4 | 0% | 0% | 0% | 94% | 4.0 | 0.10 | 6% | 3.8 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 500 | 4 | 0% | 0% | 0% | 91% | 4.0 | 0.02 | 8% | 2.2 | alive 4 (4-4) | |
| 0_55s | train `2.0.1.0` | 3% (219%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 4% (4%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 520 | 4 | 0% | 0% | 0% | 79% | 3.9 | 0.13 | 6% | 3.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 500 | 4 | 0% | 0% | 0% | 88% | 3.9 | 0.09 | 8% | 2.2 | alive 1 (1-1) | |
| 0_55n | train `2.0.1.0` | 8% (65%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 9% (4%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 474 | 5 | 0% | 0% | 0% | 100% | 5.0 | 0.04 | 23% | 0.8 | alive 1 (0-1) | |
| | chains `2.0.2.0` | 413 | 5 | 0% | 0% | 0% | 100% | 5.0 | 0.07 | 93% | 0.1 | alive 1 (1-1) | |
| 0_56w | train `2.0.1.0` | 5% (64%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 4% (2%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 472 | 5 | 0% | 0% | 0% | 93% | 5.0 | 0.11 | 24% | 0.8 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 413 | 5 | 0% | 0% | 0% | 86% | 4.9 | 0.12 | 93% | 0.1 | alive 4 (4-4) | |
| 0_46s | train `2.0.1.0` | 4% (80%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 3% (1%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 472 | 5 | 0% | 0% | 0% | 73% | 4.9 | 0.00 | 24% | 0.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 413 | 5 | 0% | 0% | 0% | 66% | 4.8 | 0.00 | 93% | 0.1 | alive 0 (0-0) | |
| 0_47w | train `2.0.1.0` | 3% (12%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 3% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 472 | 5 | 0% | 0% | 0% | 73% | 4.9 | 0.00 | 24% | 0.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 413 | 5 | 0% | 0% | 0% | 66% | 4.8 | 0.00 | 93% | 0.1 | alive 0 (0-0) | |
| 0_38s | train `2.0.1.0` | 8% (73%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 8% (2%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 472 | 5 | 0% | 0% | 0% | 72% | 4.8 | 0.18 | 24% | 0.8 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 413 | 5 | 0% | 0% | 0% | 48% | 4.7 | 0.28 | 93% | 0.1 | alive 6 (6-6) | |
| 0_38w | train `2.0.1.0` | 6% (92%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 7% (2%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 6 | 0% | 0% | 0% | 90% | 5.9 | 0.08 | 16% | 3.5 | alive 6 (2-6) | |
| | chains `2.0.2.0` | 411 | 6 | 0% | 0% | 0% | 90% | 5.9 | 0.08 | 86% | 0.6 | alive 6 (5-6) | |
| 0_28s | train `2.0.1.0` | 7% (82%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 7% (2%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 6 | 0% | 0% | 0% | 75% | 5.9 | 0.00 | 16% | 3.6 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 411 | 6 | 0% | 0% | 0% | 77% | 5.9 | 0.00 | 85% | 0.6 | alive 6 (6-6) | |
| 0_2dw | train `2.0.1.0` | 4% (80%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 4% (2%) | 7 | 4% | 12% | 25% | 50% | 5.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 471 | 7 | 0% | 0% | 0% | 75% | 6.8 | 0.01 | 18% | 2.7 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 411 | 7 | 0% | 0% | 0% | 77% | 6.9 | 0.00 | 85% | 0.4 | alive 5 (5-5) | |
| 0_2ds | train `2.0.1.0` | 4% (79%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 3% (2%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 470 | 8 | 0% | 0% | 0% | 55% | 7.7 | 0.12 | 0% | 5.8 | alive 5 (2-5) | |
| | chains `2.0.2.0` | 411 | 8 | 0% | 0% | 0% | 70% | 7.8 | 0.03 | 1% | 7.7 | alive 5 (4-5) | |
| 0_55n_v2 | train `2.0.1.0` | 8% (65%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 9% (4%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 740 | 9 | 0% | 0% | 1% | 53% | 8.4 | 0.40 | 8% | 6.0 | alive 1 (0-1) | |
| | chains `2.0.2.0` | 601 | 9 | 0% | 0% | 3% | 55% | 8.2 | 0.55 | 11% | 6.3 | alive 1 (0-1) | |
| 0_44n | train `2.0.1.0` | 3% (100%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 3% (2%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 2% | 35% | 7.9 | 0.00 | 9% | 6.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 384 | 9 | 0% | 1% | 5% | 37% | 7.8 | 0.00 | 10% | 6.5 | alive 4 (4-4) | |
| 0_44cave | train `2.0.1.0` | 4% (78%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 3% (1%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 2% | 35% | 7.9 | 0.00 | 9% | 6.0 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 384 | 9 | 0% | 1% | 5% | 37% | 7.8 | 0.00 | 10% | 6.5 | alive 0 (0-0) | |
| 0_44c | train `2.0.1.0` | 4% (76%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 4% (1%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 2% | 35% | 7.9 | 0.12 | 9% | 6.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 384 | 9 | 0% | 1% | 5% | 37% | 7.8 | 0.07 | 10% | 6.5 | alive 4 (4-4) | |
| 0_54n | train `2.0.1.0` | 4% (84%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 4% (1%) | 9 | 0% | 7% | 23% | 50% | 7.0 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 443 | 9 | 0% | 0% | 2% | 27% | 7.8 | 0.01 | 9% | 6.0 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 384 | 9 | 0% | 1% | 6% | 34% | 7.7 | 0.00 | 10% | 6.5 | alive 4 (4-4) | |
| 0_5fe | train `2.0.1.0` | 4% (81%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 3% (2%) | 10 | 0% | 6% | 24% | 50% | 7.8 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 422 | 10 | 0% | 0% | 0% | 88% | 9.9 | 0.12 | 20% | 1.7 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 351 | 10 | 0% | 0% | 0% | 94% | 9.9 | 0.07 | 14% | 5.1 | alive 5 (5-5) | |
| 0_4fs | train `2.0.1.0` | 5% (58%) | 11 | 0% | 5% | 24% | 50% | 8.5 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 4% (2%) | 11 | 0% | 5% | 24% | 50% | 8.5 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 414 | 11 | 0% | 0% | 0% | 42% | 10.5 | 0.45 | 20% | 1.9 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 348 | 11 | 0% | 0% | 0% | 72% | 10.8 | 0.14 | 14% | 5.3 | alive 5 (5-5) | |
| 0_3fs | train `2.0.1.0` | 4% (56%) | 11 | 0% | 5% | 24% | 50% | 8.5 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 4% (1%) | 11 | 0% | 5% | 24% | 50% | 8.5 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 414 | 11 | 0% | 0% | 0% | 7% | 10.1 | 0.21 | 20% | 1.9 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 353 | 11 | 0% | 0% | 0% | 61% | 10.6 | 0.10 | 14% | 5.3 | alive 1 (0-1) | |
| 0_3fn | train `2.0.1.0` | 4% (69%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 4% (2%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 514 | 12 | 0% | 0% | 0% | 5% | 10.6 | 0.21 | 20% | 1.9 | alive 1 (0-1) | |
| | chains `2.0.2.0` | 385 | 12 | 0% | 0% | 0% | 46% | 11.4 | 0.16 | 13% | 5.3 | alive 1 (0-1) | |
| 0_38w_v2 | train `2.0.1.0` | 6% (92%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 7% (2%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 14 | 0% | 0% | 0% | 98% | 14.0 | 0.06 | 0% | 6.7 | alive 6 (2-6) | |
| | chains `2.0.2.0` | 348 | 14 | 0% | 0% | 0% | 98% | 14.0 | 0.07 | 0% | 6.9 | alive 6 (4-6) | |
| 0_47e | train `2.0.1.0` | 3% (88%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 4% (2%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 14 | 0% | 0% | 0% | 73% | 13.9 | 0.19 | 0% | 6.7 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 348 | 14 | 0% | 0% | 0% | 79% | 13.9 | 0.23 | 0% | 6.9 | alive 0 (0-0) | |
| 0_47cave | train `2.0.1.0` | 3% (812%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 3% (2%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 14 | 0% | 0% | 0% | 46% | 13.7 | 0.00 | 0% | 6.7 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 348 | 14 | 0% | 0% | 0% | 42% | 13.6 | 0.00 | 0% | 6.9 | alive 0 (0-0) | |
| 0_47c | train `2.0.1.0` | 4% (17%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 3% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 15 | 0% | 0% | 0% | 46% | 14.7 | 0.00 | 0% | 6.7 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 348 | 15 | 0% | 0% | 0% | 42% | 14.6 | 0.00 | 0% | 6.9 | alive 0 (0-0) | |
| 0_38s_v2 | train `2.0.1.0` | 8% (73%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 8% (2%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 15 | 0% | 0% | 0% | 31% | 14.5 | 0.00 | 0% | 6.7 | alive 5 (1-6) | |
| | chains `2.0.2.0` | 348 | 15 | 0% | 0% | 0% | 35% | 14.5 | 0.00 | 0% | 6.9 | alive 5 (2-6) | |
| 0_28s_v2 | train `2.0.1.0` | 7% (82%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 7% (2%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 15 | 0% | 0% | 0% | 31% | 14.5 | 0.01 | 0% | 6.7 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 348 | 15 | 0% | 0% | 0% | 35% | 14.5 | 0.01 | 0% | 6.9 | alive 6 (6-6) | |
| 0_27e | train `2.0.1.0` | 4% (60%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 4% (2%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 15 | 0% | 0% | 0% | 30% | 14.5 | 0.02 | 0% | 6.7 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 348 | 15 | 0% | 0% | 0% | 34% | 14.5 | 0.04 | 0% | 6.9 | alive 6 (6-6) | |

## patra@d3first

- `2.0.1.0` gen1-others/s1r4 (commit ed5ac939): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`
- `2.0.2.0` gen2-others/s1-c1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 9_16w | train `2.0.1.0` | 13% (2%) | 15 | 0% | 2% | 23% | 35% | 11.4 | | 6% | 4.0 |  | 2.0.1.0: 49% of resets from the chain_hp table, whose 831 entries here average 11.1♥ (19% full); arrivals 13.8♥ (33% full) |
|  | train `2.0.2.0` | 13% (1%) | 15 | 0% | 2% | 23% | 35% | 11.4 | | 6% | 4.5 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 831 entries here average 11.1♥ (19% full); arrivals 13.6♥ (35% full) |
| | chains `2.0.1.0` | 696 | 15 | 0% | 0% | 0% | 33% | 13.8 | 0.77 | 1% | 4.0 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 648 | 15 | 0% | 0% | 0% | 35% | 13.6 | 0.69 | 0% | 4.7 | alive 1 (1-1) | |
| 9_27w | train `2.0.1.0` | 16% (2%) | 15 | 0% | 2% | 23% | 32% | 11.2 | | 6% | 3.5 |  | 2.0.1.0: 49% of resets from the chain_hp table, whose 830 entries here average 10.8♥ (13% full); arrivals 12.9♥ (19% full) |
|  | train `2.0.2.0` | 14% (1%) | 15 | 0% | 2% | 23% | 32% | 11.2 | | 6% | 4.0 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 830 entries here average 10.8♥ (13% full); arrivals 12.8♥ (25% full) |
| | chains `2.0.1.0` | 696 | 15 | 0% | 0% | 0% | 19% | 12.9 | 1.10 | 3% | 2.8 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 648 | 15 | 0% | 0% | 1% | 25% | 12.8 | 0.82 | 2% | 3.3 | alive 1 (1-1) | |
| 9_27n | train `2.0.1.0` | 11% (2%) | 15 | 0% | 2% | 23% | 32% | 11.2 | | 6% | 2.5 |  | 2.0.1.0: 49% of resets from the chain_hp table, whose 830 entries here average 10.8♥ (13% full); arrivals 9.4♥ (3% full) |
|  | train `2.0.2.0` | 11% (1%) | 15 | 0% | 2% | 23% | 32% | 11.2 | | 6% | 3.0 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 830 entries here average 10.8♥ (13% full); arrivals 9.7♥ (5% full) |
| | chains `2.0.1.0` | 687 | 15 | 1% | 2% | 29% | 3% | 9.4 | 0.01 | 29% | 1.7 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 641 | 15 | 1% | 2% | 26% | 5% | 9.7 | 0.00 | 18% | 1.7 | alive 1 (0-1) | |
| 9_16s | train `2.0.1.0` | 15% (5%) | 15 | 0% | 2% | 23% | 35% | 11.4 | | 6% | 2.5 |  | 2.0.1.0: 48% of resets from the chain_hp table, whose 831 entries here average 11.1♥ (19% full); arrivals 9.4♥ (3% full) |
|  | train `2.0.2.0` | 16% (5%) | 15 | 0% | 2% | 23% | 35% | 11.4 | | 6% | 3.0 |  | 2.0.2.0: 48% of resets from the chain_hp table, whose 831 entries here average 11.1♥ (19% full); arrivals 9.7♥ (5% full) |
| | chains `2.0.1.0` | 689 | 15 | 1% | 2% | 29% | 3% | 9.4 | 2.21 | 29% | 1.7 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 643 | 15 | 1% | 2% | 26% | 5% | 9.7 | 1.63 | 18% | 1.7 | alive 1 (1-1) | |
| 9_61e | train `2.0.1.0` | 14% (4%) | 15 | 2% | 7% | 43% | 28% | 9.3 | | 6% | 3.0 |  | 2.0.1.0: 48% of resets from the chain_hp table, whose 724 entries here average 6.7♥ (3% full); arrivals 7.8♥ (2% full) |
|  | train `2.0.2.0` | 13% (5%) | 15 | 2% | 7% | 43% | 28% | 9.3 | | 6% | 4.5 |  | 2.0.2.0: 47% of resets from the chain_hp table, whose 724 entries here average 6.7♥ (3% full); arrivals 8.5♥ (2% full) |
| | chains `2.0.1.0` | 658 | 15 | 2% | 5% | 48% | 2% | 7.8 | 0.51 | 0% | 4.9 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 615 | 15 | 1% | 3% | 39% | 2% | 8.5 | 0.03 | 1% | 5.0 | alive 1 (1-1) | |
| 9_61c | train `2.0.1.0` | 15% (1%) | 15 | 2% | 7% | 43% | 27% | 9.2 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 16% (1%) | 15 | 2% | 7% | 43% | 27% | 9.2 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 580 | 15 | 5% | 9% | 69% | 1% | 6.4 | 0.91 | 2% | 5.0 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 589 | 15 | 2% | 6% | 60% | 0% | 6.9 | 0.57 | 5% | 4.7 | alive 1 (1-1) | |
| 9_52c | train `2.0.1.0` | 16% (4%) | 15 | 4% | 14% | 48% | 26% | 8.6 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 16% (5%) | 15 | 4% | 14% | 48% | 26% | 8.6 | | 6% | 3.0 |  |  |
| | chains `2.0.1.0` | 500 | 15 | 9% | 22% | 84% | 0% | 4.8 | 1.46 | 14% | 4.1 | alive 1 (1-1) | |
| | chains `2.0.2.0` | 540 | 15 | 6% | 14% | 78% | 0% | 5.5 | 1.23 | 13% | 3.9 | alive 1 (1-1) | |

## pols-voice@d3first

- `2.0.1.0` gen1-others/s1r4 (commit ed5ac939): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`
- `2.0.2.0` gen2-others/s1-c1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 5_27s | train `2.0.1.0` | 35% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 33% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 725 | 8 | 2% | 9% | 34% | 16% | 5.2 | 0.06 | 6% | 4.7 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 666 | 8 | 3% | 8% | 25% | 19% | 5.6 | 0.08 | 12% | 4.2 | alive 6 (6-6) | |
| 5_25e | train `2.0.1.0` | 34% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 33% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 719 | 8 | 2% | 9% | 33% | 14% | 5.2 | 0.20 | 6% | 4.7 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 663 | 8 | 2% | 8% | 25% | 17% | 5.5 | 0.08 | 12% | 4.2 | alive 5 (5-5) | |
| 8_4cc | train `2.0.1.0` | 32% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 34% (1%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 693 | 13 | 0% | 0% | 3% | 51% | 11.8 | 0.00 | 0% | 7.1 | alive 8 (8-8) | |
| | chains `2.0.2.0` | 646 | 13 | 0% | 0% | 3% | 49% | 11.8 | 0.06 | 0% | 7.1 | alive 8 (8-8) | |

## stalfos-keese-gel@d3first

- `2.0.1.0` gen1-walkers/s1r-c2-it000440 (commit 4147d381): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`
- `2.0.2.0` gen2-walkers/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_4ae | train `2.0.1.0` | 4% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 900 | 3 | 1% | 13% | 3% | 81% | 2.8 | 0.05 | 67% | 1.3 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 901 | 3 | 2% | 16% | 5% | 75% | 2.8 | 0.06 | 64% | 1.4 | alive 5 (1-5) | |
| 4_51s | train `2.0.1.0` | 4% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 820 | 4 | 0% | 0% | 0% | 72% | 3.8 | 0.06 | 4% | 3.5 | alive 8 (8-8) | |
| | chains `2.0.2.0` | 800 | 4 | 0% | 0% | 0% | 80% | 3.9 | 0.06 | 5% | 1.7 | alive 8 (8-8) | |
| 4_21s | train `2.0.1.0` | 4% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  | 2.0.2.0: 55% arrive at ≤2♥, the draw 29% |
| | chains `2.0.1.0` | 803 | 4 | 5% | 23% | 23% | 36% | 3.0 | 0.04 | 7% | 2.1 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 756 | 4 | 20% | 55% | 55% | 15% | 2.3 | 0.05 | 38% | 1.0 | alive 5 (5-5) | |
| 4_01s | train `2.0.1.0` | 4% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 56% | 2.0 |  | 2.0.2.0: 56% arrive at ≤2♥, the draw 29% |
| | chains `2.0.1.0` | 803 | 4 | 6% | 25% | 25% | 32% | 3.0 | 0.02 | 85% | 0.4 | alive 8 (8-8) | |
| | chains `2.0.2.0` | 751 | 4 | 21% | 56% | 56% | 14% | 2.2 | 0.03 | 93% | 0.2 | alive 8 (8-8) | |
| 1_73s | train `2.0.1.0` | 8% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 8% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 472 | 5 | 0% | 0% | 0% | 50% | 4.6 | 0.00 | 24% | 0.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 413 | 5 | 0% | 0% | 0% | 26% | 4.4 | 0.00 | 93% | 0.1 | alive 0 (0-0) | |
| 1_73s_v2 | train `2.0.1.0` | 8% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 8% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 772 | 5 | 0% | 0% | 0% | 69% | 4.8 | 0.00 | 14% | 0.9 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 713 | 5 | 0% | 0% | 0% | 57% | 4.7 | 0.00 | 96% | 0.1 | alive 0 (0-0) | |
| 1_63s | train `2.0.1.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 772 | 5 | 0% | 0% | 0% | 69% | 4.8 | 0.05 | 14% | 0.9 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 713 | 5 | 0% | 0% | 0% | 57% | 4.7 | 0.04 | 96% | 0.1 | alive 3 (3-3) | |
| 1_53s | train `2.0.1.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 772 | 5 | 0% | 0% | 0% | 63% | 4.7 | 0.05 | 14% | 0.9 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 713 | 5 | 0% | 0% | 0% | 56% | 4.6 | 0.07 | 96% | 0.1 | alive 5 (5-5) | |
| 1_43s | train `2.0.1.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 772 | 5 | 0% | 0% | 0% | 74% | 4.8 | 0.00 | 96% | 0.1 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 713 | 5 | 0% | 0% | 0% | 70% | 4.7 | 0.02 | 98% | 0.0 | alive 5 (5-5) | |
| 1_33s | train `2.0.1.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 772 | 5 | 0% | 0% | 0% | 74% | 4.8 | 0.10 | 96% | 0.1 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 713 | 5 | 0% | 0% | 0% | 68% | 4.7 | 0.05 | 98% | 0.0 | alive 3 (3-3) | |
| 1_33n | train `2.0.1.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 770 | 5 | 0% | 1% | 3% | 36% | 4.3 | 0.00 | 67% | 1.3 | alive 2 (0-3) | |
| | chains `2.0.2.0` | 711 | 5 | 0% | 3% | 7% | 47% | 4.3 | 0.00 | 73% | 1.1 | alive 2 (0-3) | |
| 1_43n | train `2.0.1.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 770 | 5 | 0% | 1% | 3% | 36% | 4.3 | 0.01 | 67% | 1.3 | alive 2 (0-5) | |
| | chains `2.0.2.0` | 711 | 5 | 0% | 3% | 6% | 47% | 4.3 | 0.01 | 73% | 1.1 | alive 2 (0-5) | |
| 1_36w | train `2.0.1.0` | 4% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 6 | 5% | 15% | 25% | 50% | 4.6 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 770 | 6 | 0% | 1% | 7% | 14% | 4.7 | 0.00 | 45% | 2.6 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 703 | 6 | 0% | 3% | 13% | 10% | 4.5 | 0.00 | 44% | 2.2 | alive 0 (0-0) | |
| 6_79s | train `2.0.1.0` | 4% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 402 | 12 | 0% | 0% | 3% | 3% | 10.0 | 0.00 | 19% | 1.9 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 340 | 12 | 0% | 0% | 1% | 26% | 11.1 | 0.00 | 14% | 5.2 | alive 0 (0-0) | |
| 6_58s | train `2.0.1.0` | 5% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 5% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 702 | 12 | 0% | 0% | 2% | 53% | 11.0 | 0.69 | 6% | 5.1 | alive 8 (8-8) | |
| | chains `2.0.2.0` | 640 | 12 | 0% | 0% | 0% | 66% | 11.5 | 0.81 | 4% | 6.3 | alive 8 (8-8) | |
| 6_0cs | train `2.0.1.0` | 4% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 606 | 13 | 0% | 2% | 37% | 9% | 8.0 | 0.00 | 3% | 6.7 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 529 | 13 | 0% | 3% | 36% | 9% | 8.0 | 0.00 | 1% | 7.0 | alive 0 (0-0) | |
| 8_7es | train `2.0.1.0` | 4% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 13 | 0% | 2% | 23% | 50% | 10.1 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 396 | 13 | 0% | 0% | 0% | 42% | 12.5 | 0.00 | 2% | 6.1 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 348 | 13 | 0% | 0% | 0% | 53% | 12.7 | 0.00 | 1% | 6.9 | alive 0 (0-0) | |
| 8_2cs | train `2.0.1.0` | 4% (0%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 14 | 0% | 2% | 23% | 50% | 10.9 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 693 | 14 | 0% | 0% | 4% | 27% | 12.1 | 0.00 | 0% | 6.1 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 643 | 14 | 0% | 0% | 6% | 15% | 11.4 | 0.00 | 1% | 6.0 | alive 0 (0-0) | |
| 9_76s | train `2.0.1.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.5 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 396 | 15 | 0% | 0% | 0% | 11% | 13.9 | 0.00 | 0% | 5.7 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 348 | 15 | 0% | 0% | 0% | 11% | 13.6 | 0.00 | 0% | 5.9 | alive 0 (0-0) | |
| 9_66s | train `2.0.1.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.5 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 696 | 15 | 0% | 0% | 0% | 49% | 14.4 | 0.00 | 0% | 5.4 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 648 | 15 | 0% | 0% | 0% | 52% | 14.3 | 0.00 | 0% | 5.9 | alive 0 (0-0) | |
| 9_26n | train `2.0.1.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.5 |  |  |
| | chains `2.0.1.0` | 696 | 15 | 0% | 0% | 0% | 23% | 13.0 | 0.18 | 1% | 4.0 | alive 8 (8-8) | |
| | chains `2.0.2.0` | 648 | 15 | 0% | 0% | 1% | 27% | 12.9 | 0.11 | 0% | 4.6 | alive 8 (8-8) | |
| 9_26e | train `2.0.1.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 3.0 |  |  |
| | chains `2.0.1.0` | 687 | 15 | 1% | 2% | 29% | 3% | 9.4 | 0.01 | 29% | 1.7 | alive 5 (1-8) | |
| | chains `2.0.2.0` | 641 | 15 | 1% | 2% | 26% | 5% | 9.7 | 0.01 | 18% | 1.7 | alive 5 (1-8) | |
| 9_06s | train `2.0.1.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.5 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 667 | 15 | 2% | 7% | 53% | 1% | 7.5 | 0.00 | 0% | 5.5 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 625 | 15 | 2% | 4% | 41% | 0% | 8.3 | 0.00 | 0% | 5.6 | alive 0 (0-0) | |
| 9_62e | train `2.0.1.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 4% (0%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.5 |  |  |
| | chains `2.0.1.0` | 658 | 15 | 2% | 5% | 47% | 2% | 7.9 | 0.03 | 0% | 5.1 | alive 8 (8-8) | |
| | chains `2.0.2.0` | 615 | 15 | 1% | 2% | 39% | 2% | 8.5 | 0.03 | 1% | 5.0 | alive 8 (8-8) | |

## trap-room@d3first

- `2.0.1.0` gen1-rooms/s1r3-c1 (commit a2cb9880): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`
- `2.0.2.0` gen2-rooms/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `required`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_5aw | train `2.0.1.0` | 14% (2%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 15% (1%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 872 | 3 | 10% | 39% | 21% | 52% | 2.4 | 0.06 | 0% | 6.3 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 875 | 3 | 9% | 32% | 18% | 56% | 2.5 | 0.03 | 1% | 5.3 | alive 4 (4-4) | |
| 3_4cs | train `2.0.1.0` | 15% (2%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 16% (1%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 851 | 3 | 12% | 46% | 23% | 45% | 2.3 | 0.12 | 0% | 7.6 | alive 2 (2-2) | |
| | chains `2.0.2.0` | 865 | 3 | 10% | 34% | 18% | 55% | 2.4 | 0.09 | 0% | 6.9 | alive 2 (2-2) | |
| 4_11s | train `2.0.1.0` | 14% (1%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 13% (1%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 56% | 2.0 |  | 2.0.2.0: 56% arrive at ≤2♥, the draw 29% |
| | chains `2.0.1.0` | 803 | 4 | 6% | 25% | 25% | 32% | 3.0 | 0.00 | 21% | 1.2 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 751 | 4 | 21% | 56% | 56% | 14% | 2.2 | 0.00 | 80% | 0.4 | alive 0 (0-0) | |
| 4_02w | train `2.0.1.0` | 16% (76%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 15% (1%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 56% | 2.0 |  | 2.0.2.0: 57% arrive at ≤2♥, the draw 29% |
| | chains `2.0.1.0` | 802 | 4 | 6% | 25% | 25% | 32% | 3.0 | 0.00 | 85% | 0.4 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 745 | 4 | 21% | 57% | 57% | 14% | 2.2 | 0.00 | 93% | 0.2 | alive 0 (0-0) | |
| 1_22e | train `2.0.1.0` | 13% (2%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 14% (0%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 770 | 5 | 0% | 0% | 1% | 57% | 4.6 | 0.13 | 67% | 1.3 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 712 | 5 | 0% | 1% | 4% | 57% | 4.5 | 0.00 | 73% | 1.1 | alive 0 (0-0) | |
| 1_22c | train `2.0.1.0` | 14% (2%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 15% (2%) | 5 | 6% | 19% | 25% | 50% | 3.9 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 770 | 5 | 0% | 1% | 3% | 36% | 4.3 | 0.00 | 67% | 1.3 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 711 | 5 | 0% | 3% | 6% | 49% | 4.3 | 0.03 | 73% | 1.1 | alive 0 (0-0) | |
| 6_48s | train `2.0.1.0` | 13% (1%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 13% (0%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 702 | 12 | 0% | 0% | 4% | 14% | 10.3 | 0.00 | 6% | 4.9 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 640 | 12 | 0% | 0% | 1% | 14% | 10.7 | 0.00 | 4% | 6.3 | alive 0 (0-0) | |

## vire@d3first

- `2.0.1.0` gen1-walkers/s1r-c2-it000440 (commit 4147d381): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `free`
- `2.0.2.0` gen2-walkers/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `free`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 4_71s | train `2.0.1.0` | 9% (2%) | 4 | 7% | 15% | 15% | 46% | 3.3 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 9% (1%) | 4 | 7% | 15% | 15% | 46% | 3.3 | | 6% | 2.5 |  | 2.0.2.0: 50% of resets from the chain_hp table, whose 1277 entries here average 3.6♥ (43% full); arrivals 3.9♥ (74% full) |
| | chains `2.0.1.0` | 520 | 4 | 0% | 0% | 0% | 59% | 3.7 | 0.00 | 6% | 3.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 500 | 4 | 0% | 0% | 0% | 74% | 3.9 | 0.00 | 8% | 2.2 | alive 0 (0-0) | |
| 4_61s | train `2.0.1.0` | 10% (5%) | 4 | 8% | 15% | 15% | 73% | 3.5 | | 6% | 3.5 |  | 2.0.1.0: 47% of resets from the chain_hp table, whose 1677 entries here average 4.0♥ (99% full); arrivals 3.8♥ (74% full) |
|  | train `2.0.2.0` | 10% (2%) | 4 | 7% | 15% | 15% | 74% | 3.5 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 820 | 4 | 0% | 0% | 0% | 74% | 3.8 | 0.03 | 4% | 3.5 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 800 | 4 | 0% | 0% | 0% | 84% | 3.9 | 0.05 | 5% | 1.7 | alive 3 (3-3) | |
| 4_50e | train `2.0.1.0` | 10% (5%) | 4 | 8% | 17% | 17% | 51% | 3.3 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 10% (2%) | 4 | 8% | 17% | 17% | 52% | 3.3 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 820 | 4 | 0% | 0% | 0% | 67% | 3.8 | 0.05 | 4% | 3.3 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 800 | 4 | 0% | 0% | 0% | 72% | 3.8 | 0.04 | 13% | 1.6 | alive 5 (5-5) | |
| 4_30s | train `2.0.1.0` | 10% (6%) | 4 | 15% | 34% | 34% | 35% | 2.8 | | 6% | 3.5 |  | 2.0.1.0: 47% of resets from the chain_hp table, whose 1543 entries here average 2.6♥ (18% full); arrivals 3.6♥ (58% full) |
|  | train `2.0.2.0` | 9% (2%) | 4 | 15% | 34% | 34% | 34% | 2.8 | | 6% | 2.5 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 1543 entries here average 2.6♥ (18% full); arrivals 3.6♥ (60% full) |
| | chains `2.0.1.0` | 820 | 4 | 0% | 3% | 3% | 58% | 3.6 | 0.02 | 5% | 3.1 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 800 | 4 | 0% | 4% | 4% | 60% | 3.6 | 0.00 | 28% | 1.5 | alive 3 (3-3) | |
| 4_31w | train `2.0.1.0` | 10% (6%) | 4 | 16% | 36% | 36% | 34% | 2.7 | | 6% | 3.5 |  | 2.0.1.0: 47% of resets from the chain_hp table, whose 2177 entries here average 2.5♥ (16% full); arrivals 3.6♥ (57% full) |
|  | train `2.0.2.0` | 12% (2%) | 4 | 16% | 36% | 36% | 33% | 2.7 | | 6% | 2.5 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 2177 entries here average 2.5♥ (16% full); arrivals 3.6♥ (60% full) |
| | chains `2.0.1.0` | 819 | 4 | 0% | 3% | 3% | 57% | 3.6 | 0.09 | 5% | 3.1 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 800 | 4 | 0% | 4% | 4% | 60% | 3.6 | 0.20 | 28% | 1.5 | alive 5 (5-5) | |
| 4_31e | train `2.0.1.0` | 10% (6%) | 4 | 16% | 36% | 36% | 34% | 2.7 | | 6% | 3.5 |  | 2.0.1.0: 47% of resets from the chain_hp table, whose 2177 entries here average 2.5♥ (16% full); arrivals 3.0♥ (37% full) |
|  | train `2.0.2.0` | 10% (2%) | 4 | 16% | 36% | 36% | 33% | 2.7 | | 6% | 2.5 |  | 2.0.2.0: 54% arrive at ≤2♥, the draw 36% |
| | chains `2.0.1.0` | 804 | 4 | 5% | 22% | 22% | 37% | 3.0 | 0.04 | 7% | 2.1 | alive 5 (1-5) | |
| | chains `2.0.2.0` | 762 | 4 | 19% | 54% | 54% | 16% | 2.3 | 0.03 | 38% | 1.0 | alive 5 (0-5) | |
| 4_12n | train `2.0.1.0` | 10% (6%) | 4 | 19% | 43% | 43% | 30% | 2.6 | | 6% | 2.5 |  | 2.0.1.0: 47% of resets from the chain_hp table, whose 563 entries here average 2.1♥ (9% full); arrivals 3.0♥ (32% full) |
|  | train `2.0.2.0` | 11% (1%) | 4 | 19% | 43% | 43% | 30% | 2.6 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 802 | 4 | 6% | 25% | 25% | 32% | 3.0 | 0.12 | 85% | 0.4 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 745 | 4 | 21% | 57% | 57% | 14% | 2.2 | 0.18 | 93% | 0.2 | alive 5 (5-5) | |
| 4_03s | train `2.0.1.0` | 10% (1%) | 5 | 3% | 27% | 37% | 31% | 3.4 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 9% (0%) | 5 | 3% | 27% | 37% | 31% | 3.4 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 683 | 5 | 0% | 19% | 31% | 18% | 3.4 | 0.00 | 88% | 0.2 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 434 | 5 | 0% | 34% | 53% | 6% | 2.8 | 0.00 | 92% | 0.1 | alive 0 (0-0) | |
| 6_39n | train `2.0.1.0` | 10% (6%) | 12 | 3% | 7% | 36% | 31% | 7.9 | | 6% | 5.0 |  | 2.0.1.0: 47% of resets from the chain_hp table, whose 1072 entries here average 6.3♥ (9% full); arrivals 8.0♥ (11% full) |
|  | train `2.0.2.0` | 10% (2%) | 12 | 3% | 7% | 36% | 30% | 7.9 | | 6% | 5.5 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 1072 entries here average 6.3♥ (9% full); arrivals 8.0♥ (8% full) |
| | chains `2.0.1.0` | 684 | 12 | 2% | 4% | 26% | 11% | 8.0 | 0.05 | 8% | 4.6 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 622 | 12 | 1% | 3% | 27% | 8% | 8.0 | 0.05 | 3% | 5.9 | alive 5 (5-5) | |
| 6_2dn | train `2.0.1.0` | 10% (6%) | 12 | 3% | 11% | 41% | 29% | 7.6 | | 6% | 5.0 |  | 2.0.1.0: 47% of resets from the chain_hp table, whose 703 entries here average 5.5♥ (6% full); arrivals 6.7♥ (7% full) |
|  | train `2.0.2.0` | 10% (2%) | 12 | 3% | 11% | 42% | 29% | 7.5 | | 6% | 5.5 |  | 2.0.2.0: 49% of resets from the chain_hp table, whose 703 entries here average 5.5♥ (6% full); arrivals 6.6♥ (6% full) |
| | chains `2.0.1.0` | 614 | 12 | 3% | 9% | 45% | 7% | 6.7 | 0.07 | 6% | 6.0 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 572 | 12 | 4% | 9% | 47% | 6% | 6.6 | 0.08 | 2% | 6.6 | alive 3 (3-3) | |

## wallmaster@d3first

- `2.0.1.0` gen1-others/s1r4 (commit ed5ac939): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 1.0, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(7, 0x0d)": [1, 4]}, "room_kills_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-others/s1-c1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 1.0, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(7, 0x0d)": [1, 4]}, "room_kills_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1_45w | train `2.0.1.0` | 44% (4%) | 5 | 15% | 38% | 48% | 14% | 2.8 | | 6% | 4.0 |  | 2.0.1.0: 96% of resets from the chain_hp table, whose 520 entries here average 2.8♥ (12% full); arrivals 4.2♥ (36% full) |
|  | train `2.0.2.0` | 44% (1%) | 5 | 15% | 38% | 49% | 13% | 2.8 | | 56% | 2.0 |  | 2.0.2.0: 99% of resets from the chain_hp table, whose 520 entries here average 2.8♥ (12% full); arrivals 4.2♥ (47% full) |
| | chains `2.0.1.0` | 770 | 5 | 0% | 3% | 8% | 36% | 4.2 | 0.00 | 45% | 2.7 | alive 8 (8-8) | |
| | chains `2.0.2.0` | 711 | 5 | 1% | 5% | 10% | 47% | 4.2 | 0.00 | 43% | 2.8 | alive 8 (8-8) | |
| 7_0dw | train `2.0.1.0` | 56% (8%) | 9 | 5% | 9% | 25% | 44% | 6.7 | | 6% | 3.5 | 1-4 in 46% | 2.0.1.0: 92% of resets from the chain_hp table, whose 523 entries here average 6.7♥ (43% full); arrivals 6.0♥ (11% full); 2.0.1.0: stages kills, but 100% of arrivals meet all 5 alive |
|  | train `2.0.2.0` | 56% (1%) | 9 | 5% | 10% | 25% | 43% | 6.7 | | 6% | 5.5 | 1-4 in 50% | 2.0.2.0: 99% of resets from the chain_hp table, whose 523 entries here average 6.7♥ (43% full); arrivals 5.4♥ (9% full); 2.0.2.0: stages kills, but 100% of arrivals meet all 5 alive |
| | chains `2.0.1.0` | 681 | 9 | 2% | 8% | 33% | 11% | 6.0 | 0.51 | 0% | 2.3 | alive 5 (1-5) | |
| | chains `2.0.2.0` | 509 | 9 | 6% | 13% | 42% | 9% | 5.4 | 0.33 | 0% | 2.4 | alive 5 (5-5) | |

## wizzrobe@d3first

- `2.0.1.0` gen1-wizzrobe/s1c1368 (commit 28337d73): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(6, 0x38)": [1, 6], "(6, 0x3a)": [1, 6], "(9, 0x05)": [1, 4], "(9, 0x10)": [1, 4]}, "room_kills_share": 0.5}`, items.bombs `required`
- `2.0.1.0` gen1-others/s1r4 (commit ed5ac939): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(6, 0x38)": [1, 6], "(6, 0x3a)": [1, 6], "(9, 0x05)": [1, 4], "(9, 0x10)": [1, 4]}, "room_kills_share": 0.5}`, items.bombs `required`
- `2.0.2.0` gen2-wizzrobe/s2 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "chain_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5, "room_kills": {"(6, 0x38)": [1, 6], "(6, 0x3a)": [1, 6], "(9, 0x05)": [1, 4], "(9, 0x10)": [1, 4]}, "room_kills_share": 0.5}`, items.bombs `required`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 6_78e | train `2.0.1.0` | 4% (0%) | 12 | 0% | 1% | 11% | 75% | 10.7 | | 6% | 5.5 |  | 2.0.1.0: 50% of resets from the chain_hp table, whose 1300 entries here average 12.0♥ (100% full); arrivals 10.9♥ (45% full) |
|  | train `2.0.2.0` | 4% (1%) | 12 | 0% | 1% | 11% | 75% | 10.7 | | 6% | 5.0 |  | 2.0.2.0: 50% of resets from the chain_hp table, whose 1300 entries here average 12.0♥ (100% full); arrivals 11.5♥ (60% full) |
| | chains `2.0.1.0` | 702 | 12 | 0% | 0% | 2% | 45% | 10.9 | 0.04 | 11% | 4.1 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 640 | 12 | 0% | 0% | 1% | 60% | 11.5 | 0.05 | 8% | 5.6 | alive 5 (5-5) | |
| 6_38s | train `2.0.1.0` | 6% (0%) | 12 | 0% | 1% | 11% | 34% | 10.2 | | 6% | 5.5 | 1-6 in 50% | 2.0.1.0: stages kills, but 100% of arrivals meet all 7 alive |
|  | train `2.0.2.0` | 6% (5%) | 12 | 0% | 1% | 12% | 35% | 10.2 | | 6% | 5.0 | 1-6 in 47% | 2.0.2.0: stages kills, but 100% of arrivals meet all 7 alive |
| | chains `2.0.1.0` | 702 | 12 | 0% | 0% | 4% | 14% | 10.3 | 2.36 | 6% | 4.9 | alive 7 (7-7) | |
| | chains `2.0.2.0` | 640 | 12 | 0% | 0% | 1% | 14% | 10.7 | 2.69 | 4% | 6.3 | alive 7 (7-7) | |
| 6_28s | train `2.0.1.0` | 5% (0%) | 12 | 2% | 5% | 28% | 30% | 8.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 12 | 2% | 5% | 28% | 31% | 8.5 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 691 | 12 | 1% | 4% | 23% | 11% | 8.2 | 0.05 | 5% | 5.3 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 628 | 12 | 1% | 2% | 23% | 8% | 8.2 | 0.07 | 3% | 6.6 | alive 5 (5-5) | |
| 6_29w | train `2.0.1.0` | 5% (0%) | 12 | 2% | 5% | 30% | 30% | 8.3 | | 6% | 5.0 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 12 | 2% | 5% | 30% | 30% | 8.3 | | 6% | 5.5 |  |  |
| | chains `2.0.1.0` | 689 | 12 | 2% | 4% | 24% | 11% | 8.2 | 0.27 | 9% | 4.5 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 627 | 12 | 0% | 2% | 24% | 7% | 8.2 | 0.35 | 3% | 5.7 | alive 5 (5-5) | |
| 6_3aw | train `2.0.1.0` | 7% (0%) | 12 | 1% | 6% | 34% | 30% | 8.1 | | 6% | 5.0 | 1-6 in 50% | 2.0.1.0: 50% of resets from the chain_hp table, whose 1036 entries here average 6.8♥ (11% full); arrivals 8.4♥ (16% full); 2.0.1.0: stages kills, but 100% of arrivals meet all 7 alive |
|  | train `2.0.2.0` | 7% (3%) | 12 | 1% | 5% | 33% | 31% | 8.1 | | 6% | 5.5 | 1-6 in 48% | 2.0.2.0: 48% of resets from the chain_hp table, whose 1036 entries here average 6.8♥ (11% full); arrivals 8.4♥ (12% full); 2.0.2.0: stages kills, but 100% of arrivals meet all 7 alive |
| | chains `2.0.1.0` | 682 | 12 | 1% | 3% | 23% | 16% | 8.4 | 2.47 | 5% | 5.8 | alive 7 (7-7) | |
| | chains `2.0.2.0` | 622 | 12 | 0% | 2% | 22% | 12% | 8.4 | 2.40 | 2% | 6.6 | alive 7 (7-7) | |
| 6_2ce | train `2.0.1.0` | 6% (0%) | 12 | 3% | 10% | 41% | 28% | 7.5 | | 6% | 5.0 |  | 2.0.1.0: 50% of resets from the chain_hp table, whose 668 entries here average 5.7♥ (7% full); arrivals 7.0♥ (9% full) |
|  | train `2.0.2.0` | 6% (1%) | 12 | 3% | 10% | 41% | 28% | 7.5 | | 6% | 5.5 |  | 2.0.2.0: 50% of resets from the chain_hp table, whose 668 entries here average 5.7♥ (7% full); arrivals 6.8♥ (8% full) |
| | chains `2.0.1.0` | 613 | 12 | 3% | 7% | 43% | 9% | 7.0 | 0.55 | 4% | 6.4 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 571 | 12 | 4% | 8% | 45% | 8% | 6.8 | 0.77 | 1% | 7.0 | alive 4 (4-4) | |
| 9_15w | train `2.0.1.0` | 4% (0%) | 15 | 0% | 1% | 12% | 43% | 12.8 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 4% (1%) | 15 | 0% | 1% | 12% | 43% | 12.8 | | 6% | 4.5 |  |  |
| | chains `2.0.1.0` | 696 | 15 | 0% | 0% | 0% | 38% | 14.0 | 0.25 | 1% | 4.0 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 648 | 15 | 0% | 0% | 0% | 38% | 13.8 | 0.17 | 0% | 4.7 | alive 3 (3-3) | |
| 9_17s | train `2.0.1.0` | 6% (0%) | 15 | 0% | 2% | 24% | 29% | 10.7 | | 6% | 3.0 |  | 2.0.1.0: 50% of resets from the chain_hp table, whose 830 entries here average 9.8♥ (7% full); arrivals 11.8♥ (13% full) |
|  | train `2.0.2.0` | 6% (1%) | 15 | 0% | 2% | 24% | 29% | 10.7 | | 6% | 3.5 |  | 2.0.2.0: 50% of resets from the chain_hp table, whose 830 entries here average 9.8♥ (7% full); arrivals 12.0♥ (20% full) |
| | chains `2.0.1.0` | 695 | 15 | 0% | 0% | 8% | 13% | 11.8 | 1.87 | 14% | 1.8 | alive 7 (7-7) | |
| | chains `2.0.2.0` | 652 | 15 | 0% | 0% | 6% | 20% | 12.0 | 1.58 | 8% | 2.3 | alive 7 (6-7) | |
| 9_07s | train `2.0.1.0` | 5% (0%) | 15 | 0% | 2% | 31% | 27% | 10.1 | | 6% | 2.5 |  | 2.0.1.0: 50% of resets from the chain_hp table, whose 827 entries here average 8.6♥ (4% full); arrivals 9.9♥ (5% full) |
|  | train `2.0.2.0` | 5% (1%) | 15 | 0% | 2% | 31% | 27% | 10.1 | | 6% | 3.0 |  | 2.0.2.0: 50% of resets from the chain_hp table, whose 827 entries here average 8.6♥ (4% full); arrivals 10.4♥ (9% full) |
| | chains `2.0.1.0` | 694 | 15 | 0% | 2% | 23% | 5% | 9.9 | 0.27 | 31% | 1.5 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 655 | 15 | 0% | 1% | 17% | 9% | 10.4 | 0.65 | 18% | 1.5 | alive 5 (4-5) | |
| 9_07c | train `2.0.1.0` | 5% (0%) | 15 | 0% | 2% | 31% | 27% | 10.1 | | 6% | 2.5 |  | 2.0.1.0: 50% of resets from the chain_hp table, whose 827 entries here average 8.6♥ (4% full); arrivals 9.6♥ (4% full) |
|  | train `2.0.2.0` | 5% (1%) | 15 | 0% | 2% | 31% | 27% | 10.1 | | 6% | 3.0 |  | 2.0.2.0: 50% of resets from the chain_hp table, whose 827 entries here average 8.6♥ (4% full); arrivals 9.8♥ (7% full) |
| | chains `2.0.1.0` | 688 | 15 | 0% | 2% | 27% | 4% | 9.6 | 0.08 | 29% | 1.6 | alive 5 (3-5) | |
| | chains `2.0.2.0` | 643 | 15 | 1% | 1% | 25% | 7% | 9.8 | 0.07 | 18% | 1.6 | alive 5 (2-5) | |
| 9_17n | train `2.0.1.0` | 5% (0%) | 15 | 0% | 2% | 24% | 29% | 10.7 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 15 | 0% | 2% | 24% | 29% | 10.7 | | 6% | 3.0 |  |  |
| | chains `2.0.1.0` | 687 | 15 | 0% | 1% | 27% | 3% | 9.5 | 0.12 | 29% | 1.7 | alive 6 (1-7) | |
| | chains `2.0.2.0` | 643 | 15 | 1% | 2% | 26% | 6% | 9.7 | 0.06 | 18% | 1.7 | alive 6 (2-7) | |
| 9_05e | train `2.0.1.0` | 6% (1%) | 15 | 1% | 3% | 37% | 26% | 9.7 | | 6% | 3.0 | 1-4 in 49% | 2.0.1.0: stages kills, but 98% of arrivals meet all 5 alive |
|  | train `2.0.2.0` | 6% (2%) | 15 | 1% | 3% | 37% | 27% | 9.7 | | 6% | 4.5 | 1-4 in 49% | 2.0.2.0: stages kills, but 99% of arrivals meet all 5 alive |
| | chains `2.0.1.0` | 681 | 15 | 2% | 7% | 52% | 1% | 7.5 | 0.37 | 0% | 4.4 | alive 5 (0-5) | |
| | chains `2.0.2.0` | 629 | 15 | 2% | 4% | 41% | 0% | 8.3 | 0.49 | 1% | 4.4 | alive 5 (0-5) | |
| 9_20c | train `2.0.1.0` | 5% (0%) | 15 | 2% | 7% | 44% | 27% | 9.1 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 15 | 2% | 7% | 44% | 27% | 9.1 | | 6% | 4.5 |  | 2.0.2.0: 50% of resets from the chain_hp table, whose 727 entries here average 6.6♥ (3% full); arrivals 8.5♥ (1% full) |
| | chains `2.0.1.0` | 657 | 15 | 4% | 8% | 54% | 2% | 7.3 | 0.05 | 0% | 4.9 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 614 | 15 | 1% | 2% | 39% | 1% | 8.5 | 0.29 | 1% | 5.0 | alive 5 (5-5) | |
| 9_10s | train `2.0.1.0` | 6% (1%) | 15 | 3% | 7% | 44% | 27% | 9.1 | | 6% | 2.5 | 1-4 in 50% | 2.0.1.0: stages kills, but 97% of arrivals meet all 5 alive |
|  | train `2.0.2.0` | 6% (2%) | 15 | 3% | 7% | 44% | 27% | 9.1 | | 6% | 4.0 | 1-4 in 49% | 2.0.2.0: 49% of resets from the chain_hp table, whose 725 entries here average 6.6♥ (3% full); arrivals 8.3♥ (0% full); 2.0.2.0: stages kills, but 98% of arrivals meet all 5 alive |
| | chains `2.0.1.0` | 677 | 15 | 4% | 9% | 55% | 1% | 7.1 | 1.53 | 3% | 4.1 | alive 5 (2-5) | |
| | chains `2.0.2.0` | 621 | 15 | 0% | 3% | 42% | 0% | 8.3 | 1.73 | 5% | 4.2 | alive 5 (2-5) | |
| 9_10c | train `2.0.1.0` | 4% (0%) | 15 | 3% | 7% | 44% | 27% | 9.1 | | 6% | 2.5 | 1-4 in 50% |  |
|  | train `2.0.2.0` | 4% (0%) | 15 | 3% | 7% | 44% | 27% | 9.1 | | 6% | 4.0 | 1-4 in 50% |  |
| | chains `2.0.1.0` | 580 | 15 | 4% | 8% | 68% | 1% | 6.5 | 0.00 | 2% | 4.7 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 590 | 15 | 2% | 6% | 59% | 0% | 6.9 | 0.00 | 5% | 4.6 | alive 0 (0-0) | |
| 9_20n | train `2.0.1.0` | 5% (0%) | 15 | 2% | 7% | 44% | 27% | 9.1 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 15 | 2% | 7% | 44% | 27% | 9.1 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 581 | 15 | 4% | 8% | 68% | 1% | 6.5 | 0.06 | 2% | 4.7 | alive 5 (3-5) | |
| | chains `2.0.2.0` | 590 | 15 | 2% | 6% | 59% | 0% | 6.9 | 0.03 | 5% | 4.6 | alive 4 (0-5) | |
| 9_31s | train `2.0.1.0` | 5% (0%) | 15 | 4% | 10% | 48% | 26% | 8.7 | | 6% | 2.5 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 15 | 4% | 10% | 48% | 26% | 8.7 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 547 | 15 | 7% | 15% | 78% | 0% | 5.5 | 0.10 | 2% | 5.0 | alive 7 (7-7) | |
| | chains `2.0.2.0` | 580 | 15 | 4% | 11% | 68% | 0% | 6.2 | 0.09 | 6% | 4.7 | alive 7 (7-7) | |
| 9_30e | train `2.0.1.0` | 6% (1%) | 15 | 4% | 11% | 48% | 26% | 8.6 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 6% (2%) | 15 | 4% | 11% | 48% | 26% | 8.7 | | 6% | 3.5 |  |  |
| | chains `2.0.1.0` | 545 | 15 | 5% | 14% | 77% | 0% | 5.5 | 0.70 | 6% | 4.3 | alive 4 (1-4) | |
| | chains `2.0.2.0` | 578 | 15 | 5% | 11% | 69% | 0% | 6.2 | 0.85 | 7% | 3.9 | alive 4 (4-4) | |
| 9_04c | train `2.0.1.0` | 5% (0%) | 15 | 5% | 12% | 48% | 25% | 8.5 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 5% (1%) | 15 | 5% | 12% | 48% | 25% | 8.5 | | 6% | 3.5 |  |  |
| | chains `2.0.1.0` | 513 | 15 | 7% | 18% | 79% | 0% | 5.2 | 0.43 | 5% | 4.9 | alive 4 (4-4) | |
| | chains `2.0.2.0` | 550 | 15 | 5% | 12% | 75% | 0% | 5.8 | 0.42 | 5% | 4.6 | alive 4 (4-4) | |

## zol@d3first

- `2.0.1.0` gen1-walkers/s1r-c2-it000440 (commit 4147d381): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`
- `2.0.2.0` gen2-walkers/s1 (commit d3a96425): `{"hp": [0.15, "max"], "full_hp": 0.5, "bombs": [0, 8], "bombs_share": 0.5}`, items.bombs `tenth`

| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | kills | look |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 3_7cs | train `2.0.1.0` | 10% (3%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 9% (1%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 600 | 3 | 0% | 0% | 0% | 99% | 3.0 | 0.00 | 100% | 0.0 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 600 | 3 | 0% | 0% | 0% | 99% | 3.0 | 0.00 | 100% | 0.0 | alive 0 (0-0) | |
| 3_7be | train `2.0.1.0` | 10% (3%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 10% (1%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 900 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.00 | 100% | 0.0 | alive 6 (6-6) | |
| | chains `2.0.2.0` | 900 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.03 | 100% | 0.0 | alive 6 (6-6) | |
| 3_6bs | train `2.0.1.0` | 10% (4%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 11% (1%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 900 | 3 | 0% | 0% | 0% | 100% | 3.0 | 0.04 | 100% | 0.0 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 900 | 3 | 0% | 2% | 0% | 96% | 3.0 | 0.05 | 100% | 0.0 | alive 5 (5-5) | |
| 3_4bs | train `2.0.1.0` | 10% (4%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
|  | train `2.0.2.0` | 10% (1%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 56% | 2.0 |  |  |
| | chains `2.0.1.0` | 900 | 3 | 1% | 13% | 2% | 81% | 2.8 | 0.01 | 67% | 1.3 | alive 3 (3-3) | |
| | chains `2.0.2.0` | 900 | 3 | 1% | 14% | 2% | 80% | 2.8 | 0.05 | 64% | 1.5 | alive 3 (3-3) | |
| 3_49e | train `2.0.1.0` | 10% (4%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
|  | train `2.0.2.0` | 10% (1%) | 3 | 20% | 40% | 30% | 50% | 2.2 | | 6% | 4.0 |  |  |
| | chains `2.0.1.0` | 900 | 3 | 2% | 14% | 4% | 75% | 2.8 | 0.03 | 0% | 5.3 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 900 | 3 | 2% | 18% | 7% | 68% | 2.7 | 0.14 | 0% | 5.3 | alive 5 (5-5) | |
| 3_3ds | train `2.0.1.0` | 10% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 9% (0%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 671 | 4 | 0% | 38% | 38% | 21% | 2.7 | 0.00 | 13% | 4.8 | alive 0 (0-0) | |
| | chains `2.0.2.0` | 595 | 4 | 0% | 41% | 41% | 13% | 2.6 | 0.00 | 18% | 4.1 | alive 0 (0-0) | |
| 4_40s | train `2.0.1.0` | 11% (4%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 3.5 |  |  |
|  | train `2.0.2.0` | 12% (1%) | 4 | 14% | 29% | 29% | 50% | 3.0 | | 6% | 2.5 |  |  |
| | chains `2.0.1.0` | 820 | 4 | 0% | 2% | 2% | 64% | 3.7 | 0.07 | 5% | 3.2 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 800 | 4 | 0% | 1% | 1% | 69% | 3.8 | 0.19 | 17% | 1.6 | alive 5 (5-5) | |
| 5_57w | train `2.0.1.0` | 10% (3%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
|  | train `2.0.2.0` | 10% (1%) | 8 | 4% | 11% | 25% | 50% | 6.1 | | 6% | 6.0 |  |  |
| | chains `2.0.1.0` | 742 | 8 | 2% | 6% | 27% | 24% | 5.7 | 0.00 | 7% | 4.6 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 694 | 8 | 1% | 5% | 21% | 32% | 6.1 | 0.07 | 12% | 4.2 | alive 5 (5-5) | |
| 6_68s | train `2.0.1.0` | 10% (4%) | 12 | 0% | 3% | 23% | 50% | 9.4 | | 6% | 5.5 |  |  |
|  | train `2.0.2.0` | 10% (1%) | 12 | 0% | 2% | 22% | 50% | 9.4 | | 6% | 5.0 |  |  |
| | chains `2.0.1.0` | 702 | 12 | 0% | 0% | 2% | 52% | 11.0 | 0.01 | 6% | 5.1 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 640 | 12 | 0% | 0% | 0% | 68% | 11.5 | 0.07 | 4% | 6.3 | alive 5 (5-5) | |
| 9_63c | train `2.0.1.0` | 10% (4%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 3.0 |  |  |
|  | train `2.0.2.0` | 9% (1%) | 15 | 0% | 2% | 23% | 50% | 11.6 | | 6% | 4.5 |  |  |
| | chains `2.0.1.0` | 658 | 15 | 2% | 6% | 51% | 2% | 7.7 | 0.02 | 0% | 5.1 | alive 5 (5-5) | |
| | chains `2.0.2.0` | 615 | 15 | 1% | 4% | 42% | 2% | 8.3 | 0.04 | 1% | 5.0 | alive 5 (5-5) | |


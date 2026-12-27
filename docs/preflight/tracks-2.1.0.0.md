# Curriculum tracks against their own stages

`scripts/track_probe.py --seeds 3 --parallel 16`

386 tracks, 3 seeds a stage (the module docstring: finished, refused, inconclusive).

| task | tracks | stages | finished | refused | inconclusive |
|---|---:|---:|---:|---:|---:|
| boss-aquamentus@d3first | 2 | 18 | 6 | 1 | 11 |
| boss-digdogger@d3first | 4 | 35 | 13 | 0 | 22 |
| boss-dodongo@d3first | 4 | 35 | 28 | 0 | 7 |
| boss-gleeok@d3first | 5 | 45 | 11 | 0 | 34 |
| boss-gohma@d3first | 1 | 8 | 8 | 0 | 0 |
| boss-manhandla@d3first | 2 | 16 | 9 | 0 | 7 |
| d2-rope@d3first | 6 | 49 | 37 | 1 | 11 |
| darknut@d3first | 91 | 801 | 323 | 2 | 476 |
| dodongo-crossing@d3first | 2 | 16 | 12 | 0 | 4 |
| equipment-room@d3first | 17 | 144 | 83 | 1 | 60 |
| ganon@d3first | 7 | 60 | 51 | 0 | 9 |
| gibdo@d3first | 8 | 53 | 32 | 0 | 21 |
| goriya@d3first | 49 | 429 | 137 | 11 | 281 |
| lanmola@d3first | 3 | 21 | 21 | 0 | 0 |
| like-like@d3first | 11 | 95 | 51 | 0 | 44 |
| moldorm@d3first | 1 | 9 | 3 | 0 | 6 |
| ow-boulder@d3first | 4 | 36 | 33 | 0 | 3 |
| ow-ghini@d3first | 5 | 36 | 34 | 0 | 2 |
| ow-leever@d3first | 11 | 61 | 45 | 0 | 16 |
| ow-lynel@d3first | 14 | 74 | 51 | 0 | 23 |
| ow-moblin@d3first | 21 | 160 | 128 | 0 | 32 |
| ow-octorok@d3first | 0 | 0 | 0 | 0 | 0 |
| ow-peahat@d3first | 10 | 73 | 64 | 0 | 9 |
| ow-start@d3first | 8 | 46 | 46 | 0 | 0 |
| ow-tektite@d3first | 0 | 0 | 0 | 0 | 0 |
| ow-zora@d3first | 34 | 264 | 191 | 0 | 73 |
| patra@d3first | 10 | 86 | 29 | 0 | 57 |
| pols-voice@d3first | 3 | 26 | 17 | 0 | 9 |
| stalfos-keese-gel@d3first | 0 | 0 | 0 | 0 | 0 |
| trap-room@d3first | 7 | 56 | 47 | 0 | 9 |
| vire@d3first | 12 | 92 | 44 | 3 | 45 |
| wallmaster@d3first | 2 | 18 | 11 | 0 | 7 |
| wizzrobe@d3first | 22 | 190 | 99 | 0 | 91 |
| zol@d3first | 10 | 71 | 48 | 1 | 22 |

## Refused stages (and starts that were not the track)

- boss-aquamentus@d3first `d3first_7_2aw_0` (length 117, stride 12): point 33: exit-wrong, exit-wrong, exit-wrong
- d2-rope@d3first `d3first_2_4es_0` (length 65, stride 7): point 37: exit-wrong, exit-wrong, exit-wrong
- darknut@d3first `d3first_3_5bs_0~fighter100000~c8` (length 44, stride 5): point 9: carrier-left, drops-left, drops-left
- darknut@d3first `d3first_3_5bs_0~fighter100000~c8` (length 44, stride 5): point 4: carrier-left, carrier-left, carrier-left
- equipment-room@d3first `d3first_9_4fcave_0` (length 106, stride 11): point 29: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule1001` (length 467, stride 47): point 326: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule1006` (length 349, stride 35): point 279: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule1030` (length 62, stride 7): point 55 (its first stage): exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule1030` (length 62, stride 7): point 48: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule1030` (length 62, stride 7): point 41: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule1030` (length 62, stride 7): point 34: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule1030` (length 62, stride 7): point 27: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule1030` (length 62, stride 7): point 13: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule2500` (length 353, stride 36): point 245: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule2600` (length 303, stride 31): point 241: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule2701` (length 385, stride 39): point 307: exit-wrong, exit-wrong, exit-wrong
- vire@d3first `d3first_6_39n_0` (length 67, stride 7): point 60 (its first stage): drops-left, drops-left, drops-left
- vire@d3first `d3first_6_39n_0` (length 67, stride 7): point 53: drops-left, drops-left, drops-left
- vire@d3first `d3first_6_39n_0` (length 67, stride 7): point 46: drops-left, drops-left, drops-left
- zol@d3first `d3first_3_4bs_0` (length 161, stride 17): point 76: exit-wrong, exit-wrong, exit-wrong


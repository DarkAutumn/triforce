# Curriculum tracks against their own stages

`scripts/track_probe.py --seeds 3 --parallel 16`

386 tracks, 3 seeds a stage (the module docstring: finished, refused, inconclusive).

| task | tracks | stages | finished | refused | inconclusive |
|---|---:|---:|---:|---:|---:|
| boss-aquamentus@d3first | 2 | 18 | 8 | 1 | 9 |
| boss-digdogger@d3first | 4 | 35 | 13 | 0 | 22 |
| boss-dodongo@d3first | 4 | 35 | 28 | 0 | 7 |
| boss-gleeok@d3first | 5 | 45 | 11 | 0 | 34 |
| boss-gohma@d3first | 1 | 8 | 8 | 0 | 0 |
| boss-manhandla@d3first | 2 | 17 | 5 | 0 | 12 |
| d2-rope@d3first | 6 | 49 | 39 | 1 | 9 |
| darknut@d3first | 91 | 803 | 317 | 2 | 484 |
| dodongo-crossing@d3first | 2 | 16 | 13 | 0 | 3 |
| equipment-room@d3first | 17 | 144 | 84 | 0 | 60 |
| ganon@d3first | 7 | 63 | 57 | 0 | 6 |
| gibdo@d3first | 8 | 54 | 29 | 0 | 25 |
| goriya@d3first | 49 | 430 | 149 | 3 | 278 |
| lanmola@d3first | 3 | 21 | 21 | 0 | 0 |
| like-like@d3first | 11 | 97 | 44 | 0 | 53 |
| moldorm@d3first | 1 | 9 | 3 | 0 | 6 |
| ow-boulder@d3first | 4 | 36 | 33 | 0 | 3 |
| ow-ghini@d3first | 5 | 39 | 39 | 0 | 0 |
| ow-leever@d3first | 11 | 64 | 52 | 0 | 12 |
| ow-lynel@d3first | 14 | 82 | 48 | 0 | 34 |
| ow-moblin@d3first | 21 | 168 | 134 | 0 | 34 |
| ow-octorok@d3first | 0 | 0 | 0 | 0 | 0 |
| ow-peahat@d3first | 10 | 75 | 64 | 0 | 11 |
| ow-start@d3first | 8 | 46 | 46 | 0 | 0 |
| ow-tektite@d3first | 0 | 0 | 0 | 0 | 0 |
| ow-zora@d3first | 34 | 267 | 189 | 4 | 74 |
| patra@d3first | 10 | 88 | 26 | 0 | 62 |
| pols-voice@d3first | 3 | 26 | 16 | 0 | 10 |
| stalfos-keese-gel@d3first | 0 | 0 | 0 | 0 | 0 |
| trap-room@d3first | 7 | 59 | 50 | 0 | 9 |
| vire@d3first | 12 | 93 | 47 | 0 | 46 |
| wallmaster@d3first | 2 | 18 | 11 | 0 | 7 |
| wizzrobe@d3first | 22 | 194 | 103 | 0 | 91 |
| zol@d3first | 10 | 72 | 48 | 0 | 24 |

## Refused stages (and starts that were not the track)

- boss-aquamentus@d3first `d3first_7_2aw_0` (length 117, stride 12): point 33: exit-wrong, exit-wrong, exit-wrong
- d2-rope@d3first `d3first_2_7ew_0` (length 97, stride 10): point 47: exit-wrong, exit-wrong, exit-wrong
- darknut@d3first `d3first_3_5bs_0~fighter100000~c8` (length 44, stride 5): point 9: carrier-left, drops-left, drops-left
- darknut@d3first `d3first_3_5bs_0~fighter100000~c8` (length 44, stride 5): point 4: carrier-left, carrier-left, carrier-left
- goriya@d3first `d3first_7_1bw_0~rule1001` (length 467, stride 47): point 326: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule1006` (length 349, stride 35): point 279: exit-wrong, exit-wrong, exit-wrong
- goriya@d3first `d3first_7_1bw_0~rule2500` (length 353, stride 36): point 245: exit-wrong, exit-wrong, exit-wrong
- ow-zora@d3first `d3first_0_38w_0` (length 127, stride 13): point 10: exit-wrong, exit-wrong, exit-wrong
- ow-zora@d3first `d3first_0_38w_v2_0` (length 131, stride 14): point 33: exit-wrong, exit-wrong, exit-wrong
- ow-zora@d3first `d3first_0_38w_v2_0` (length 131, stride 14): point 19: exit-wrong, exit-wrong, exit-wrong
- ow-zora@d3first `d3first_0_38w_v2_0` (length 131, stride 14): point 5: exit-wrong, exit-wrong, exit-wrong


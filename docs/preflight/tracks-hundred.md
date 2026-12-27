# Curriculum tracks against their own stages

`scripts/track_probe.py --trajectories /home/leculver/zelda/research/next-version/hundred-tracks/tracks --family boss-gohma@hundred ow-zora@hundred ow-leever@hundred ow-peahat@hundred ow-moblin@hundred darknut@hundred wizzrobe@hundred patra@hundred d2-rope@hundred goriya@hundred --seeds 3 --parallel 10`

165 tracks, 3 seeds a stage (the module docstring: finished, refused, inconclusive).

| task | tracks | stages | finished | refused | inconclusive |
|---|---:|---:|---:|---:|---:|
| boss-gohma@hundred | 2 | 18 | 9 | 0 | 9 |
| ow-zora@hundred | 27 | 203 | 142 | 5 | 56 |
| ow-leever@hundred | 9 | 55 | 46 | 1 | 8 |
| ow-peahat@hundred | 18 | 121 | 99 | 2 | 20 |
| ow-moblin@hundred | 35 | 259 | 180 | 3 | 76 |
| darknut@hundred | 24 | 188 | 109 | 0 | 79 |
| wizzrobe@hundred | 22 | 189 | 99 | 0 | 90 |
| patra@hundred | 7 | 59 | 23 | 0 | 36 |
| d2-rope@hundred | 6 | 44 | 39 | 0 | 5 |
| goriya@hundred | 15 | 121 | 60 | 0 | 61 |

## Refused stages (and starts that were not the track)

- ow-zora@hundred `hundred_0_2dw_0` (length 141, stride 15): point 81: exit-wrong, exit-wrong, exit-wrong
- ow-zora@hundred `hundred_0_2dw_0` (length 141, stride 15): point 21: exit-wrong, exit-wrong, exit-wrong
- ow-zora@hundred `hundred_0_2dw_0` (length 141, stride 15): point 6: exit-wrong, exit-wrong, exit-wrong
- ow-zora@hundred `hundred_0_38s_0` (length 55, stride 6): point 1: exit-wrong, exit-wrong, exit-wrong
- ow-zora@hundred `hundred_0_6fw_0` (length 28, stride 3): point 1: exit-wrong, exit-wrong, exit-wrong
- ow-leever@hundred `hundred_0_48w_0` (length 96, stride 10): point 36: exit-wrong, exit-wrong, exit-wrong
- ow-peahat@hundred `hundred_0_1de_0` (length 70, stride 7): point 7: exit-wrong, exit-wrong, exit-wrong
- ow-peahat@hundred `hundred_0_28s_v2_0` (length 74, stride 8): point 2: exit-wrong, exit-wrong, exit-wrong
- ow-moblin@hundred `hundred_0_53e_0` (length 54, stride 6): point 12: exit-wrong, exit-wrong, exit-wrong
- ow-moblin@hundred `hundred_0_62e_0` (length 93, stride 10): point 13: exit-wrong, exit-wrong, exit-wrong
- ow-moblin@hundred `hundred_0_6bc_0` (length 127, stride 13): point 23: exit-wrong, exit-wrong, exit-wrong


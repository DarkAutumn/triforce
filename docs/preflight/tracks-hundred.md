# Curriculum tracks against their own stages

`scripts/track_probe.py --trajectories /home/leculver/zelda/research/next-version/hundred-tracks/tracks --family boss-gohma@hundred ow-zora@hundred ow-leever@hundred ow-peahat@hundred ow-moblin@hundred darknut@hundred wizzrobe@hundred patra@hundred d2-rope@hundred goriya@hundred --seeds 3 --parallel 10`

165 tracks, 3 seeds a stage (the module docstring: finished, refused, inconclusive).

| task | tracks | stages | finished | refused | inconclusive |
|---|---:|---:|---:|---:|---:|
| boss-gohma@hundred | 2 | 16 | 9 | 0 | 7 |
| ow-zora@hundred | 27 | 202 | 143 | 2 | 57 |
| ow-leever@hundred | 9 | 55 | 46 | 1 | 8 |
| ow-peahat@hundred | 18 | 121 | 96 | 2 | 23 |
| ow-moblin@hundred | 35 | 256 | 178 | 3 | 75 |
| darknut@hundred | 24 | 190 | 106 | 0 | 84 |
| wizzrobe@hundred | 22 | 190 | 97 | 0 | 93 |
| patra@hundred | 7 | 63 | 36 | 0 | 27 |
| d2-rope@hundred | 6 | 44 | 39 | 0 | 5 |
| goriya@hundred | 15 | 119 | 52 | 0 | 67 |

## Refused stages (and starts that were not the track)

- ow-zora@hundred `hundred_0_38s_0` (length 55, stride 6): point 1: exit-wrong, exit-wrong, exit-wrong
- ow-zora@hundred `hundred_0_6fw_0` (length 28, stride 3): point 1: exit-wrong, exit-wrong, exit-wrong
- ow-leever@hundred `hundred_0_48w_0` (length 96, stride 10): point 36: exit-wrong, exit-wrong, exit-wrong
- ow-peahat@hundred `hundred_0_1de_0` (length 70, stride 7): point 7: exit-wrong, exit-wrong, exit-wrong
- ow-peahat@hundred `hundred_0_27e_v2_0` (length 115, stride 12): point 7: exit-wrong, exit-wrong, exit-wrong
- ow-moblin@hundred `hundred_0_53e_0` (length 54, stride 6): point 12: exit-wrong, exit-wrong, exit-wrong
- ow-moblin@hundred `hundred_0_62e_0` (length 76, stride 8): point 4: exit-wrong, exit-wrong, exit-wrong
- ow-moblin@hundred `hundred_0_6bc_0` (length 127, stride 13): point 23: exit-wrong, exit-wrong, exit-wrong


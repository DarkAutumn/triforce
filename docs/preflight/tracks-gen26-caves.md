# Curriculum tracks against their own stages

`scripts/track_probe.py --family ow-start@d3first ow-zora@d3first --seeds 3`

37 tracks, 3 seeds a stage (the module docstring: finished, refused, inconclusive).

| task | tracks | stages | finished | refused | inconclusive |
|---|---:|---:|---:|---:|---:|
| ow-start@d3first | 8 | 29 | 25 | 4 | 0 |
| ow-zora@d3first | 29 | 216 | 157 | 6 | 53 |

## Refused stages (and starts that were not the track)

- ow-start@d3first `d3first_0_2fcave_0` (length 9, stride 1): point 8 (its first stage): exit-wrong, exit-wrong, exit-wrong
- ow-start@d3first `d3first_0_2fcave_0` (length 9, stride 1): point 7: exit-wrong, exit-wrong, exit-wrong
- ow-start@d3first `d3first_0_2fcave_0` (length 9, stride 1): point 6: exit-wrong, exit-wrong, exit-wrong
- ow-start@d3first `d3first_0_2fcave_0` (length 9, stride 1): point 5: exit-wrong, exit-wrong, exit-wrong
- ow-zora@d3first `d3first_0_2dw_0` (length 44, stride 5): point 4: exit-wrong, exit-wrong, exit-wrong
- ow-zora@d3first `d3first_0_47cave_0` (length 9, stride 1): point 8 (its first stage): exit-wrong, exit-wrong, exit-wrong
- ow-zora@d3first `d3first_0_47cave_0` (length 9, stride 1): point 7: exit-wrong, exit-wrong, exit-wrong
- ow-zora@d3first `d3first_0_47cave_0` (length 9, stride 1): point 6: exit-wrong, exit-wrong, exit-wrong
- ow-zora@d3first `d3first_0_47cave_0` (length 9, stride 1): point 5: exit-wrong, exit-wrong, exit-wrong
- ow-zora@d3first `d3first_0_4fs_0` (length 112, stride 12): point 52: exit-wrong, exit-wrong, exit-wrong


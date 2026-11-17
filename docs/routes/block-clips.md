# Block clips in Dungeons 6, 7 and 8: the scan and the walks (Nov 17)

The owner's rule: "From here on, you can drop the no-clip runs... in favor of just clipping through blocks when
needed." Dungeon 9 was scanned in `docs/experiments/round29.md` §5 (0x55, 0x07, 0x20, 0x03 clip; 0x05, 0x10, 0x30
cannot). This document does the same for every room the route enters in Dungeons 6 (`d6`), 7 (`d2first`) and 8
(`d8`), on the way the route enters and leaves it.

Script: `scripts/experiments/block_clips_d678.py` (`scan`, `doors`, `push`, `walk`), on the installed start states
(`triforce/states/`, three chains a step), monsters alive, the game's own randomness per seed. Every number in the
"Walked" columns was observed, 20 trials each. "Today's model" is the single-room evaluation of the teams' current
runs (`by_room`, `by_clips` and `by_state_target` of each run's `eval.json`; 100 episodes a state): Dungeon 7
`goriya/r76-goriya3`, `wallmaster/r76-wall-1`, `boss-digdogger/r76-b`, `dodongo-crossing/r76-c`,
`boss-aquamentus/r76-b`, `equipment-room/r76-c`; Dungeon 6 `wizzrobe/r78-wizz-s78` (seeds 79 and 80 in brackets
where they differ), `stalfos-keese-gel/r78-skg`, `zol`, `trap-room`, `vire`, `like-like/r77-b`, `boss-gohma/r77-gohma`;
Dungeon 8 `darknut/r78-dark-s81` / `s82` / `s83`, `boss-manhandla/r78t4-manhandla2`, `pols-voice/r78t4-pols`,
`boss-gleeok/r78t4-gleeok`. Hearts are the mean change over the room's episodes. The evaluations have no frame count
per room, so frames are given for the walks only.

## The answer

- **No clip replaces a fight in Dungeons 6, 7 or 8 that the route does not already clip.** The engine's skip search
  (`zelda::clips::skip_target`) offers CLIP in 8 of the 46 steps, and only one of them leads anywhere the route
  wants: 7:0x1a from W to its stairs, which the route clips today.
- **The rooms that lose the most runs cannot be clipped**, for one of three reasons, each observed:
  - *The way out is a shutter* (6:0x38, 8:0x5e, 8:0x3e; also 6:0x58, 6:0x39, 7:0x49, 7:0x1c, 7:0x2a, the bosses). A
    shutter is a door, not a tile: `Door_TouchShutter` passes Link only with the door's bit in `CurOpenedDoors`
    (`zelda-asm/mechanics.md` "Doorways, doors, keys, shutters and bomb walls"). The grid-point skip gets Link past a
    tile test; nothing in it touches the door test. Walked: 0 of 20 through each of seven closed shutters.
  - *The stairs do not exist until the block is pushed, and the block does not move while a monster lives* (6:0x3a,
    7:0x0d: secret trigger 5 makes the stairs at (`$D0`,`$60`) on the push). The same as 9:0x05, 0x10 and 0x30.
    Walked: block moved 0 of 20, stairs tile present on entry 0 of 20.
  - *The push itself is what opens the door* (6:0x38: trigger 4, both shutters). Walked: block moved 0 of 20 with
    the Wizzrobes and Like-Likes alive.
- **What does pay is the owner's rule itself, in 7:0x1a.** With clips on the goriya model reaches the candle cellar
  in 299 of 300 (−0.63 hearts); with CLIP masked, the half of its episodes the standing rule still trains and
  evaluates, 72 of 300 (−3.59 hearts): 371 of 600 (61.8%) over the two. (The room's 79.6% in `by_room` also holds
  its other step, stairs → E.) The walk by the agent's own CLIP action: 20 of 20, 0.68 hearts, 233 frames.

## What a block clip can do

From `docs/architecture.md` "Grid-point skip": the block clip is offered N or S only, out of a doorway, onto a
16-pixel square of blocks, statues or wall, and only where it is useful: from half way into the square a move W or E
goes on into a tile that is walled off from the floor Link came from. It never passes a door, never W or E, and is
not offered onto a block that stands alone (walking round it reaches the same floor). The ladder clip (any heading)
is the other skip in a dungeon; in these three levels it is offered only in 7:0x18.

So a clip can replace a fight only where the thing the route needs is **already in the room behind blocks** (7:0x1a,
5:0x64 and level 9's ring rooms: stairs inside a diamond of blocks). It cannot stand in for a kill-all trigger (a
shutter, a key or bombs that appear when the room is empty) or for a push.

## Dungeon 6 (`d6`, 16 steps)

| Room, entry → exit | What the route needs from the room | CLIP offered | Walked | Today's model | Verdict |
|---|---|---|---|---|---|
| 0x79 S → W | the W key door; no monsters | no | – | 100% | no use |
| 0x78 E → N | the open N door | no (its blocks stand in pairs side by side, each open all round) | – | 100% | no use |
| 0x68 S → N | the open N door (compass skipped) | no | – | 100%, +0.12 | no use |
| 0x58 S → N | the key (appears when all eight Keese are dead) and the N shutter (the same trigger) | no | shutter: 0 of 20 with the Keese alive; emptied: passes | 99.8%, −1.07 | impossible: key and shutter are the fight's |
| 0x48 S → N | the open N door past six Traps | **12 points**: S from (`$30`/`$C0`, `$6D`-`$7D`), N from (`$30`/`$C0`, `$95`-`$A5`) | not walked: no gain | 100%, 0 hearts (clips on and off) | no use: the clips lead into the pockets beside the two inner Traps; the door is straight up X `$78` |
| **0x38** S → N | the N shutter; it and the S one open only by the push (trigger 4); the block moves only with the two Blue and two Red Wizzrobes and three Like-Likes dead (the Bubble does not count) | no (two single blocks) | block: moved 0 of 20 alive (pushed 48-90 frames in a row; 16 are asked); emptied: moves after 17. Shutter: 0 of 20; emptied and pushed: passes | **78.0%** (73.3, 74.7), −4.49; 64 deaths, 2 stuck of 300 | **impossible**: the exit is a shutter and its trigger is the push |
| 0x28 S → E | the E bomb wall (one bomb); rupees skipped | no | – | 100%, −0.29 | no use |
| 0x29 W → S | the open S door, dark, round the moat | no (the moat is not on the way; no ladder clip is offered) | – | 99.7%, −0.54 | no use |
| 0x39 N → E | the E shutter (all five Vires dead) | no | shutter: 0 of 20; emptied: passes | 99.5%, +0.01 | impossible: shutter |
| **0x3a** W → stairs | the stairs, which exist only after the push (trigger 5, at (`$D0`,`$60`)); the block moves only with the room empty | no (one single block) | block: moved 0 of 20 alive (90 frames pushed each); stairs tile on entry 0 of 20; emptied: moves after 17, stairs appear | **72.0%** (75.0, 75.7), −4.10; 67 deaths, 16 wrong exits, 1 stuck of 300 | **impossible**: nothing to clip to until the push |
| 0x08 tunnel → E | its right ladder | no | – | not in the evaluations read | no use |
| 0x1d stairs → S | the open S door | no | – | 100% | no use |
| 0x2d N → W | the key (appears when the three Vires are dead) | no | – | 99.7%, −0.12 | impossible: the key is the fight's |
| 0x2c E → N | the N key door, past four Traps and four Wizzrobes | no (no blocks) | – | 97.7% (97.7, 98.7), −1.50; 7 deaths of 300 | no clip exists |
| 0x1c S → N | Gohma dead for the N shutter (and the heart container) | no | – | 100%, +1.29 | impossible: shutter |
| 0x0c S → triforce | the piece, through the gap of the block ring | **6 points**: N from (`$60`/`$90`, `$85`-`$95`) | not walked: no gain | 100% (clips on and off) | no use: inside the ring, under two statues beside the piece |

## Dungeon 7 (`d2first`, 20 steps)

| Room, entry → exit | What the route needs from the room | CLIP offered | Walked | Today's model | Verdict |
|---|---|---|---|---|---|
| 0x79 S → N | the open N door; no monsters | no | – | 100% | no use |
| 0x69 S → N | the N bomb wall (bombs skipped) | no | – | 95.8%, −1.40 | no clip exists |
| 0x59 S → N | the open N door | no (four single blocks) | – | 99.2%, −1.04 | no use |
| 0x49 S → N | the N shutter (all dead) | no | shutter: 0 of 20; emptied: passes | 96.2%, −0.94 | impossible: shutter |
| 0x39 S → W | the open W door past Digdogger | no | – | 98.7%, −0.30 | no clip exists |
| 0x38 E → N | the N key door (rupees skipped) | no (rows of blocks one square deep, floor on both sides) | – | 98.7%, −0.61; 8 deaths of 600 | no clip exists |
| 0x28 S → N | the Grumble fed | no | – | 100% | no use |
| 0x18 S → E | the E key door, over two squares of water by the ladder | **18 points** (ladder clips): S from (`$40`/`$B0`,`$6D`); E from (`$30`/`$80`, `$75`,`$7D`,`$95`,`$9D`); W from (`$70`/`$C0`, the same rows) | not walked: no gain | 100%, −0.59 (clips on 300 of 300, off 300 of 300) | no use: the model loses nothing on the plain ladder crossing; by the layout no clip shortens it (assumed, not walked) |
| 0x19 W → E | the E bomb wall | no (five pairs of blocks side by side, one square deep) | – | 97.7%, −1.39; 14 deaths of 600 | no clip exists |
| **0x1a** W → stairs | the stairs inside the diamond of blocks (the red candle's cellar) | **27 points** round the diamond | **under the W block, (`$60`,`$9D`) CLIP N, MOVE E: 20 of 20, 0.68 hearts (max 1.00), 233 frames.** Over it, (`$60`,`$7D`) CLIP S, MOVE E, MOVE S: 13 of 20, 1.73 hearts (max 3.00), 290 frames (6 did not reach the grid point, 1 died) | **clips on 299 of 300, −0.63; CLIP masked 72 of 300, −3.59** (77 deaths, 86 wrong exits, 56 `no-damage` endings, 9 timeouts) | **already clipped; the clip replaces the fight** |
| 0x4a cellar | the red candle | no | – | 100% | no use |
| 0x1a stairs → E | the E bomb wall; Link comes up on (`$60`,`$9D`), outside the diamond | the same 27 points | not walked: the clips lead back to the stairs | clips on 290 of 300 (6 wrong exits, 4 deaths); masked 294 of 300 (6 deaths) | no use; CLIP here only offers the way back down |
| 0x1b W → E | the E key door; its four bombs (all six Goriyas dead) below 5 bombs | no (no blocks) | – | 92.7%, −1.16; 44 deaths of 600 | no clip exists; the fight is for the bombs |
| 0x1c W → N | the N shutter (Digdogger dead) | no | shutter: 0 of 20; emptied: passes | 95.3%, −1.21 | impossible: shutter |
| 0x0c S → E | the E bomb wall (bombs skipped) | no | – | 100%, −0.03 | no use |
| **0x0d** W → stairs | the stairs, which exist only after the push (trigger 5, at (`$D0`,`$60`)); the block ((`$C0`,`$8D`), pushed W from the E side) moves only with the five Wallmasters dead | no (the C of blocks is one square thick and open to the W) | block: moved 0 of 20 alive (90 frames pushed each); stairs tile on entry 0 of 20; emptied: moves after 17, stairs appear | **86.3%**, +0.27; 26 carried off by a Wallmaster, 15 `no-damage` endings of 300 | **impossible**: nothing to clip to until the push |
| 0x7b tunnel → W | its left ladder | no | – | 100% | no use |
| 0x29 stairs → E | the E bomb wall; Link comes up on (`$60`,`$9D`), outside the diamond | **27 points** (0x1a's diamond) | not walked: the clips lead back to the stairs | clips on 286 of 300 (12 deaths, 1 wrong exit); masked 293 of 300 (7 deaths) | no use |
| 0x2a W → E | the E shutter (Aquamentus dead) and the heart container | no | – | 100%, +0.94 | impossible: shutter |
| 0x2b W → triforce | the piece | **6 points**, as 6:0x0c | not walked: no gain | 100% (clips on and off) | no use |

## Dungeon 8 (`d8`, 10 steps)

| Room, entry → exit | What the route needs from the room | CLIP offered | Walked | Today's model (s81 / s82 / s83) | Verdict |
|---|---|---|---|---|---|
| 0x7e S → N | the open N door; no monsters | no | – | not in the evaluations read | no use |
| 0x6e S → N | the N bomb wall past Manhandla | no | – | 99.7%, −0.88 | no clip exists |
| **0x5e** S → N | the key (appears when the five Blue Darknuts are dead) and the N shutter (the same trigger) | no (four corner statues) | shutter: 0 of 20; emptied: passes | **85.2 / 87.2 / 84.5%**, −3.22 / −3.19 / −3.40; 84 / 76 / 93 deaths of 600 | **impossible**: key and shutter are the fight's |
| 0x4e S → N | the N key door (rupees skipped) | no (no blocks) | – | 93.5 / 96.5 / 93.5%, −2.94 / −2.82 / −2.83 | no clip exists |
| **0x3e** S → E | the E shutter (all six Blue Darknuts dead) | no (two statues) | shutter: 0 of 20; emptied: passes | **83.2 / 81.8 / 83.8%**, −3.50 / −3.64 / −3.68; 90 / 95 / 91 deaths of 600 | **impossible**: shutter |
| 0x3f W → stairs | the stairs at the end of the open corridor on the door row; its four bombs (all dead) below 5 bombs | no (the stairs are not behind blocks) | – | 94.5 / 92.0 / 94.3%, −2.50 / −2.51 / −2.63 | no clip exists; the fight is for the bombs |
| 0x2f tunnel → W | its left ladder | no | – | not in the evaluations read | no use |
| 0x4c stairs → N | out of the block ring by its opening, the corner key, the N bomb wall | no (the ring is one square thick: by the search's rule no sideways move goes on from inside a block of it; not probed by buttons) | – | 100%, +0.47 | no use |
| 0x3c S → N | Gleeok dead for the N shutter (and the heart container) | no | – | 100%, −1.25 | impossible: shutter |
| 0x2c S → triforce | the piece | **6 points**, as 6:0x0c | not walked: no gain | not in the evaluations read | no use |

## Where CLIP is in the mask today

`clips:` has no room list: a family with `clips: true` is offered CLIP wherever the skip search finds one. In these
levels that is goriya (7:0x18, 0x1a both ways, 0x29, 0x2b), trap-room (6:0x48) and stalfos-keese-gel (6:0x0c,
8:0x2c). wizzrobe, vire, like-like and darknut have `clips: true` for other levels and are offered nothing here.
The route **uses** a clip in one step: 7:0x1a from W.

## The walks

- `scan`: Link on every 8-pixel grid point of the floor on the state's first frame, `DoorwayDir` cleared, one frame,
  `skip_available` in four directions; the three chains' states of each step agree. 8 steps of 46 offer CLIP.
- `doors` (seven shutters): Link on the door spot by a RAM write, hearts filled, the door's direction held 90 frames,
  monsters alive. **0 of 20 at every door**, pushed into it 41-90 frames in a row. Control with the monster slots
  emptied every frame (and 6:0x38's block pushed): Link passes at each.
- `push` (6:0x38, 6:0x3a, 7:0x0d): Link in line with the block by a RAM write, the direction toward it held 90
  frames, monsters alive. **Moved 0 of 20 in each**; the stairs tile at column 26, row 4 is absent on entry in 20 of
  20 (0x3a, 0x0d). Control, emptied: the block moves after 17 frames of pushing and the stairs appear.
- `walk` (7:0x1a from `7_1aw_0..2`, six Goriyas alive): to the grid point by buttons, the agent's `CLIP`, then `MOVE`
  along the half row to X `$80` and onto the stairs. From below 20 of 20; from above 13 of 20 (6 did not reach the
  grid point within the walk's frame limit, 1 died). Round 26's walk of the same clip had 33 of 40 without a second
  try (`d7-walks.md` §9).

## What the lead should change

1. **Route data (`routes.yaml`, `game.yaml`): nothing.** No step's exit, no `treasure: skip` and no stretch in
   Dungeons 6-8 can be bought with a clip. The rooms today's models lose (6:0x38, 6:0x3a, 8:0x5e, 8:0x3e, 7:0x0d) are
   fights by the game's own triggers and stay fights.
2. **goriya: stop training and evaluating 7:0x1a without the clip** (the owner's rule). `clips: true` means
   `{enabled: true, off_share: 0.5}`; `clips: {enabled: true, off_share: 0}` in `specialists/goriya.yaml` and
   `--clips on` in its evaluations takes the step from 61.8% (299 of 300 with the clip, 72 of 300 without) to the
   clip's number, and frees half of the family's 0x1a episodes from a fight the route never plays. 0x1a is one step
   in the route (the switch decides in the room), so no route change goes with it. The same setting is the lead's
   call for the other block-clip families (darknut for 5:0x64; wizzrobe, lanmola, like-like for level 9).
3. **A step that can mask CLIP** (not built; round 26's backlog, raised again in `round29.md` §5): on 7:0x1a
   stairs → E and 7:0x29 stairs → E Link comes up on (`$60`,`$9D`), a grid point whose CLIP N leads only back onto
   the stairs he came from. With clips on the model takes that wrong exit 6 times in 300 in 0x1a (0 with CLIP
   masked) and once in 0x29. Small, and it needs engine vocabulary (a step's `clips: false`), not data.
4. **Not clips, noted in passing:** 7:0x1b and 8:0x3f are fought only for their bombs (`treasure: {if_bombs_below:
   5}`); their exits are open to a Link who crosses. Whether the route can afford `treasure: skip` there is the bomb
   ledger's question, not this scan's.

## Not done

- No other way through a level was searched (a different door order that avoids 0x38 or 0x5e): this is a scan of the
  route's rooms as the route enters them.
- Only what the engine's skip search offers was walked. A block clip the search leaves out (a square whose back-off
  point is outside the room, a wall one square thick) was not tried by buttons: none of the losing rooms has blocks
  between Link and what the route needs.

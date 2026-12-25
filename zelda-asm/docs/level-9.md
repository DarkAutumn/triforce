# Level 9: the silver arrow, the red ring, Ganon and Zelda

Level 9 is the last level of Q1: 57 rooms and 8 cellars behind a rock wall in overworld room `$05` that a bomb
opens. The man in its second room (`$66`) lets Link through only with all eight Triforce pieces. There is no
Triforce piece and no heart container here: Link collects the silver arrow (cellar `$4F` under room `$10`) and,
optionally, the red ring (cellar `$00` under room `$07`), then fights Ganon in room `$42`, takes the Triforce of
Power he leaves, and walks north to Zelda in room `$32`, which ends the game. Link must bring the eight pieces,
a sword, the bow and at least one rupee, six bombs (nine with the red ring, against a bag of eight: see "Route",
bombs), and either the magic key or three keys; the ladder saves two rooms. What makes the level different: the
route runs through four tunnel cellars whose stairs are closed in by blocks (a room must be cleared before its
block moves), several doors are one-way shutters, and Ganon's room cannot be left once entered without the
silver arrow.

> **Walked in the running game on Nov 13.** The route below, with the red ring detour, was walked in one game
> from the entry spot of room `$76` to the end of the game in room `$32` (game mode `$13`), three times: with 8
> bombs, with 7 bombs and the bombs of room `$16`, with 7 bombs and the bombs of room `$23`. Link carried 15
> hearts, the magic sword, the bow, 40 rupees, the ladder and 3 keys, no magic key. Doors, keys, bomb walls, the
> ladder, blocks, stairs, tunnels and items were played; in the rooms that must be cleared the monsters were
> taken out (their deaths counted by the game), in the others they were frozen, so the walk says nothing about
> the fights. Ganon was fought with the sword and the silver arrow. What the walk showed is marked `(trace)`.
> Rooms off these walks (`$01`, `$02`, `$12`, `$13`, `$25`, `$33`-`$37`, `$40`, `$43`-`$47`, `$50`, `$53`,
> `$54`, `$56`, `$57`, `$64`, `$71`, `$73`, `$74`, cellar `$72`) are still described from the level data and
> the code only.

Contents (generated; `L` = line in this file):

<!-- toc -->
- L41 At a glance
- L78 What Link must bring
- L90 What Link gets here
- L129 Map
- L174 Rooms
- L248 Floor plans
- L582 Monsters and boss
- L625 Route
- L688 Optional detours
- L699 Hazards and rules that matter here
- L717 Second quest
<!-- /toc -->

# At a glance

<!-- generated:facts -->
| Field | Value | Read by |
| --- | --- | --- |
| Internal level number | 9 | [`CurLevel`](../asm/Variables.inc#L12) |
| Number shown on screen | LEVEL-9 | [`LevelInfo_LevelNumber`](../asm/Variables.inc#L725) |
| Overworld entrance room (Q1) | $05 (tile object: $63 rock wall at $50,$A0); not in Q1, the secret works in Q2 only: $00 (tile object: $63 rock wall at $A0,$80) | `Warp_HandleOW` [[asm](../asm/bank5/warps-stairs-caves.asm#L178) · [c](../c/bank5/warps-stairs-caves.c#L127)], [`Flute_SecretRoomIdsOW`](../asm/bank7/flute.asm#L36) |
| Start room | $76 | [`LevelInfo_StartRoomId`](../asm/Variables.inc#L722) |
| Compass marker room (the Triforce room field) | $32 (no Triforce piece there; monsters: 1 x Zelda ($37)); the field only places the compass marker | [`LevelInfo_TriforceRoomId`](../asm/Variables.inc#L723), `StatusBar_UpdateTriforceMarker` [[asm](../asm/bank7/next-room-room-flags.asm#L51) · [c](../c/bank7/next-room-room-flags.c#L26)] |
| Boss room | $42 (1 x Ganon ($3E)) | [`LevelInfo_BossRoomId`](../asm/Variables.inc#L728), `Sample_SetBossRoarUW` [[asm](../asm/bank5/boss-sound-door-face.asm#L42) · [c](../c/bank5/boss-sound-door-face.c#L31)] |
| Cellars | $60, $70, $72, $75, $67, $77, $00, $4F | [`LevelInfo_CellarRoomIdArray`](../asm/Variables.inc#L726), `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)] |
| Rooms | 57: 54 on the submenu map, 3 the map does not show ($07, $32, $35) | [`LevelInfo_SubmenuMapMask`](../asm/Variables.inc#L729) |
| Monster counts (index = level block C bits 7-6) | 3, 5, 6, 8 | [`LevelInfo_FoeCounts`](../asm/Variables.inc#L716) |
| Key doors (room and side that has it) | 32 ($01 E, $02 W, $06 S, $16 N, $12 S, $22 N, $12 E, $13 W, $13 S, $23 N, $14 E, $15 W, $22 E, $23 W, $23 S, $33 N, $25 E, $26 W, $26 S, $36 N, $30 S, $40 N, $40 S, $50 N, $53 S, $63 N, $62 E, $63 W, $63 S, $73 N, $73 E, $74 W) | [`Door_Touch_JumpTable`](../asm/bank5/touch-door.asm#L62) |
| Bombable walls (room and side that has it) | 38 ($03 E, $04 W, $05 E, $06 W, $07 S, $17 N, $10 S, $20 N, $15 S, $25 N, $17 S, $27 N, $21 E, $22 W, $23 E, $24 W, $25 S, $35 N, $26 E, $27 W, $27 S, $37 N, $30 E, $31 W, $33 E, $34 W, $36 E, $37 W, $43 S, $53 N, $45 S, $55 N, $54 E, $55 W, $55 S, $65 N, $55 E, $56 W) | [`Door_Touch_JumpTable`](../asm/bank5/touch-door.asm#L62) |
| Shutters (room and side that has it) | 14 ($01 S, $12 N, $11 S, $21 S, $31 S, $32 S, $42 N, $41 S, $42 S, $52 N, $50 E, $51 W, $66 N, $66 W) | [`Door_Touch_JumpTable`](../asm/bank5/touch-door.asm#L62) |
| False walls (room and side that has it) | 0 | [`Door_Touch_JumpTable`](../asm/bank5/touch-door.asm#L62) |
| Doorways whose two sides differ | $01 S shutter / $11 open, $02 S open / $12 shutter, $11 S shutter / $21 open, $21 S shutter / $31 open, $31 S shutter / $41 open, $41 S shutter / $51 open, $56 S open / $66 shutter, $65 E open / $66 shutter | `Door_FindTypeByDirBit` [[asm](../asm/bank5/fill-walls.asm#L55) · [c](../c/bank5/fill-walls.c#L62)] |
| Doors on sides with no room of the level | $76 S open | `Room_CalcNext` [[asm](../asm/bank7/next-room-room-flags.asm#L72) · [c](../c/bank7/next-room-room-flags.c#L42)] |
| Push blocks | 11 ($03, $04, $05, $07, $10, $20, $30, $37, $55, $61, $74) | `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)] |
| Dark rooms | 10 ($01, $13, $15, $24, $33, $41, $42, $50, $57, $65) | `Room_IsDark_Bank5` [[asm](../asm/bank5/door-flags-dark-room.asm#L124) · [c](../c/bank5/door-flags-dark-room.c#L72)] |
| Keys (room item) | 4 ($47, $56, $57, $61) | `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)] |
| Other room items | bomb ($00): $11, $16, $23, $25, $37; silver arrow ($09): $4F (cellar); Triforce of Power ($0E): $42; 5 rupees ($0F): $12, $15, $26, $34, $40, $44, $62; red ring ($13): $00 (cellar); compass ($16): $35; map ($17): $27 | `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)] |

Room by room data: [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md) (rows with `lvl` = `9` or `c9`).
<!-- /generated:facts -->

- Entrance: overworld room `$05` has a rock wall tile object at (`$50`,`$A0`) whose secret works in Q1 only; a bomb in its blast state with its midpoint less than `$10` pixels from the wall's on both axes turns it into a cave mouth, and room flag `$80` keeps it open for good ([`levelblock-ow.md`](levelblock-ow.md) row `$05`). `RockWall_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L214) · [c](../c/bank4/rock-wall-tree-secrets.c#L124)], `Secret_IsForOtherQuest` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L331) · [c](../c/bank4/rock-wall-tree-secrets.c#L218)], `Secret_RevealAndFlagTileObj` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L287) · [c](../c/bank4/rock-wall-tree-secrets.c#L188)]
- Room `$05` makes six monsters (two blue Lynels, two red Lynels, a Blue Leever, a Red Leever); standing on the opened mouth with X = `$50`, Y = `$9D` loads level 9 (cave index 9). `Warp_HandleOW` [[asm](../asm/bank5/warps-stairs-caves.asm#L178) · [c](../c/bank5/warps-stairs-caves.c#L127)], `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)]
- Link starts in room `$76` at X = `$78`, Y = `$DD`, facing up; he is first movable at Y = `$CD` (trace). [`LevelInfo_StartY`](../asm/Variables.inc#L717), `Mode3Unfurl_Init_Sub8_LayOutRoomPlaceLink` [[asm](../asm/bank5/mode3-mode6-init.asm#L129) · [c](../c/bank5/mode3-mode6-init.c#L143)]
- The south door of `$76` leads off the map: walking through it loads the overworld, and Link appears in room `$05` at (`$50`,`$9D`) (trace: 201 frames of holding Down from the door square). `Room_CalcNextRoomForDoor` [[asm](../asm/bank5/next-room-calc.asm#L76) · [c](../c/bank5/next-room-calc.c#L38)], `Mode_LeaveLevelToOW` [[asm](../asm/bank5/next-room-calc.asm#L107) · [c](../c/bank5/next-room-calc.c#L63)]
- Nothing in this level sends Link back out: there is no Triforce piece, so the end-of-level sequence never runs. The game ends in room `$32`: when Link's X is `$70`-`$80` and his Y is exactly `$95`, he is halted and put beside Zelda at (`$88`,`$88`), and the game mode becomes `$13` (win game) on the next frame (trace: Zelda's own timer, loaded with `$80` on the trigger, still read `$7F`). The wait routine reads `ObjTimer,X` after the call that draws Link, which does not preserve X, and the timer it finds there is 0, so nothing is waited. `Zelda_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L42) · [c](../c/bank4/zelda-guard-fire.c#L33)], `Zelda_State1WaitForEnding` [[asm](../asm/bank4/zelda-guard-fire.asm#L93) · [c](../c/bank4/zelda-guard-fire.c#L62)], `Link_EndMoveAndAnimate` [[asm](../asm/bank7/link-animate-ladder.asm#L150) · [c](../c/bank7/link-animate-ladder.c#L163)], `Mode13WinGame_Update` [[asm](../asm/bank2/mode13-win-game.asm#L51) · [c](../c/bank2/mode13-win-game.c#L66)]
- The compass marker points at Zelda's room `$32`, and in level 9 it always blinks. [`StatusBar_UpdatePositionMarker`](../asm/bank1/map-marker-curtain.asm#L72)
- Leaving and coming back: unlocked key doors and bombed walls stay open and taken room items stay taken (room flags); shutters are closed again and every push block is back in place (both are reset on each room entry). (trace) The walls bombed on the way to room `$07` and to room `$10` were open on the way back, from the other side; the block of `$07`, `$10` and `$20` was back in place when Link came up from the cellar or returned. `Door_AddRoomFlagsToOpenedDoors` [[asm](../asm/bank5/door-flags-dark-room.asm#L84) · [c](../c/bank5/door-flags-dark-room.c#L41)], `RoomFlags_SetItemTaken` [[asm](../asm/bank1/take-item.asm#L140) · [c](../c/bank1/take-item.c#L77)], `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- Leaving and coming back, monsters: the per-room kill counts are zeroed when the level is loaded, so every room is full again, except that a killed Patra or Ganon (non-recurring types, flagged "all dead") never returns; details in [mechanics.md](mechanics.md) "Monster spawning, edge spawns and respawn (room history)". (trace) A cleared room stays empty while it is among the last six rooms entered, and cellars take places in that list: `$20` was still empty after `$10`, cellar `$4F` and `$10` again; `$05`, cleared and left, was full again (and its block locked) when Link came back after 25 other room entries; the Patras of `$16` and `$61` stayed dead, and the bombs the dead Patra of `$16` left untaken were still there after the nine room entries of the red ring detour. `Mode2Load_Init` [[asm](../asm/bank7/init-mode-dispatch.asm#L147) · [c](../c/bank7/init-mode-dispatch.c#L109)], `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]

# What Link must bring

- **All eight Triforce pieces**, for room `$66`: the man there (person type `$4B`) opens the room's two shutters and disappears only when [`InvTriforce`](../asm/Variables.inc#L597) = `$FF`; otherwise he stays, the shutters stay shut, and Link cannot walk above Y = `$8D`. `Person_InitUnderworldLevel9` [[asm](../asm/bank1/underworld-person-init.asm#L172) · [c](../c/bank1/underworld-person-init.c#L110)], [`Walker_Move@CheckPersonBlocking`](../asm/bank7/walker-move.asm#L149)
- **Bombs: 6** (one for the overworld rock wall, five for the bombable walls of the route: `$65` N, `$06` W, `$20` N, `$31` W, `$04` W). No monster of the level needs a bomb. A new file holds at most 8; the route passes one bomb pickup (+4) in room `$16` if its Patra is killed. **The red ring detour costs 3 more: 9 in all, one more than the bag of 8**, so with the ring Link must pick bombs up inside the level (see "Route", bombs). (trace) Each wall opened to one bomb placed from the floor square before it, facing it; the wall starts to open about 70 frames after the bomb is placed. `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L91)], [`InvMaxBombs`](../asm/Variables.inc#L607), [items.md](items.md) "Bombs"
- **The magic key, or 3 keys.** The route opens three key doors (`$14` E, `$16` N, `$63` W) before it reaches its first key (room `$61`). With the magic key (level 8, see [level-8.md](level-8.md)) no key is spent. With 2 keys the variant through room `$56` works (it yields a key before the first door). With no key at all the level can still be done with the ladder by a longer way (see "Route", key balance). `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], [`InvMagicKey`](../asm/Variables.inc#L571), [`InvKeys`](../asm/Variables.inc#L584)
- **Bow, and at least 1 rupee per arrow**, for Ganon in room `$42`: the arrow is refused without [`InvBow`](../asm/Variables.inc#L560) or with 0 rupees, and each shot costs 1 rupee. The bow is in level 1 ([level-1.md](level-1.md)); the silver arrow itself is found here. `Arrow_Wield` [[asm](../asm/bank5/wield-items.asm#L187) · [c](../c/bank5/wield-items.c#L127)], [`InvRupees`](../asm/Variables.inc#L583)
- **A sword** (any grade): Ganon must first be hit 15 times with the wooden sword, 8 with the white or 4 with the magic sword; Patras take only sword damage; Wizzrobes take only the sword, the sword beam and bomb blasts. `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](../c/bank4/ganon-draw-collisions.c#L216)], [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182), `Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](../c/bank4/wizzrobe.c#L524)]
- **Ladder: used once, not strictly required.** In room `$65` a full row of water lies between the doors and the north wall; from below the water a bomb lands at Y = `$75`, `$18` pixels from the wall's hotspot at Y = `$5D`, and the test needs less than `$18`. (trace) Without the ladder Link gets no further north than Y = `$85` at X = `$78`; a bomb placed from there lies at (`$78`,`$75`), one from (`$78`,`$8D`) at (`$78`,`$7D`), and neither opens the wall. With the ladder, holding Up from (`$78`,`$8D`) brings him to (`$78`,`$5D`) in 36 frames, and a bomb from there or from (`$78`,`$6D`) opens it. Without the ladder go `$65` -> `$64` -> `$54` and bomb the east wall of `$54` instead (two more rooms; not walked). The ladder is the item of level 4 ([level-4.md](level-4.md)). [`Link_EndMoveAndAnimate@SetUpLadder`](../asm/bank7/link-animate-ladder.asm#L246), [`Bomb_WallHotspotsY`](../asm/bank7/bomb.asm#L64), `Link_PlaceWeaponAhead` [[asm](../asm/bank1/bomb-candle-wield.asm#L154) · [c](../c/bank1/bomb-candle-wield.c#L109)]
- **Candle: not needed.** Ten rooms are dark (on the route `$65`, `$41`, `$42`), but the dark flag is read only by the palette fades of the room change and by the candle's room light; no movement, collision or monster code reads it. Ganon's room is lit by his own entry scene. `Room_IsDark_Bank5` [[asm](../asm/bank5/door-flags-dark-room.asm#L124) · [c](../c/bank5/door-flags-dark-room.c#L72)], `Candle_UpdateRoomLight` [[asm](../asm/bank4/shoot-helpers-candle.asm#L132) · [c](../c/bank4/shoot-helpers-candle.c#L98)], `Ganon_ScenePhase0_LiftInDark` [[asm](../asm/bank4/ganon.asm#L71) · [c](../c/bank4/ganon.c#L62)]
- **Raft, recorder, food: not needed.** The level has no hungry Goriya and no Digdogger, and its room list holds only the monsters of the table under "Monsters and boss". [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)
- **Hearts and protection: no rule demands any, but the damage is the highest in the game** (before rings): Ganon's touch and a Red Wizzrobe's shot 4 hearts; Blue Wizzrobe (touch and shot), Patra and Lanmola 2 hearts. The blue ring halves it, the red ring quarters it; the magic shield blocks Wizzrobe shots while Link faces them and is not attacking, and a Like-Like removes it after holding Link 95 frames. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200), `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)], [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138), [`LikeLike_Update@IncCaptureTime`](../asm/bank4/like-like.asm#L111)

# What Link gets here

## Silver arrow (cellar `$4F`, under room `$10`)

- Where: item id `$09`, the room item of treasure cellar `$4F`, at (`$80`,`$90`); the cellar's stairs are in room `$10`, whose only door is the bombable south wall shared with room `$20`. `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)], `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)]
- How: in `$10` kill the 3 Blue and 2 Red Wizzrobes (the 3 Bubbles do not count), then push the block at X = `$C0`, Y = `$90` (stand at X = `$D0`, Y = `$8D` and hold Left for `$10` frames); stairs appear at (`$D0`,`$60`); stand on them at X = `$D0`, Y = `$5D`. (trace) With the Wizzrobes alive the block does not move; with them dead the stairs are there 47 frames after the push begins. `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)], `Secret_Trigger5BlockStairs` [[asm](../asm/bank5/underworld-secrets.asm#L226) · [c](../c/bank5/underworld-secrets.c#L198)], `Secret_UpdateRoomAllDead` [[asm](../asm/bank5/underworld-secrets.asm#L124) · [c](../c/bank5/underworld-secrets.c#L108)]
- In the cellar (trace; the red ring's cellar `$00` is the same): Link starts on top of the left ladder at (`$30`,`$5D`). Down to the floor at Y = `$BD`, right to X = `$B0`, up the short ladder there to the shelf at Y = `$8D`, left along the shelf to X = `$80`, where the item is taken. Back the same way and up the left ladder: Link stands in room `$10` at (`$60`,`$9D`), inside the C of blocks, which is open to the west; the block is back and the stairs are gone. `Mode9Cellar_Init_Sub8_EnterCellar` [[asm](../asm/bank5/cave-cellar-enter.asm#L276) · [c](../c/bank5/cave-cellar-enter.c#L311)], `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](../c/bank5/cave-cellar-exits.c#L40)]
- **What it changes:** [`InvArrow`](../asm/Variables.inc#L559) becomes 2 and is never lowered again. An arrow now does damage `$40` instead of `$20`, and it is the only thing that kills Ganon: his arrow test runs only in his brown phase and only when `InvArrow` = 2. Shooting still needs the bow and 1 rupee per arrow, with the arrow selected as the B item. See [items.md](items.md) "Arrows and Bow (wooden, silver)". `Item_TakeClass2Grade` [[asm](../asm/bank1/take-item.asm#L536) · [c](../c/bank1/take-item.c#L344)], `Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](../c/bank1/sword-bomb-arrow-collision.c#L170)], `Ganon_CheckCollisions@CheckArrowCollision` [[asm](../asm/bank4/ganon-draw-collisions.asm#L427) · [c](../c/bank4/ganon-draw-collisions.c#L231)]
- First needed: in this level, room `$42` (Ganon). Nothing later in Q1 needs it: the game ends two rooms on. `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](../c/bank4/ganon-draw-collisions.c#L216)]

## Red ring (cellar `$00`, under room `$07`)

- Where: item id `$13`, the room item of treasure cellar `$00`, at (`$80`,`$90`); its stairs are in room `$07` (not shown on the map), reached only through the bombable walls `$26` E, `$27` N and `$17` N. `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)], `Door_TouchBombable` [[asm](../asm/bank5/touch-door.asm#L108) · [c](../c/bank5/touch-door.c#L79)]
- How: in `$07` kill the 3 Blue and 2 Red Wizzrobes (3 Bubbles do not count), push the block at X = `$60`, Y = `$90` up or down (stand at X = `$60`, Y = `$9D`, hold Up), walk in from the left to the stairs at X = `$80`, Y = `$8D` (trace). Coming back up, Link stands at (`$60`,`$9D`) outside the ring, with the block back in place (trace). `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)], `PushBlock_FindAndCreate` [[asm](../asm/bank5/uw-floor-push-block.asm#L234) · [c](../c/bank5/uw-floor-push-block.c#L132)]
- **What it changes:** [`InvRing`](../asm/Variables.inc#L569) becomes 2: every amount of damage to Link is shifted right twice, a quarter of the listed value (Ganon's touch 1 heart instead of 4, a Red Wizzrobe's shot 1 instead of 4, a Patra 1/2 instead of 2). Knockback and the invincibility time are unchanged. (trace) A Like-Like's touch in room `$17` took a whole heart with no ring, half a heart with the blue ring and a quarter with the red one. See [items.md](items.md) "Ring (blue, red)". `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)], `Item_TakeClass2Grade` [[asm](../asm/bank1/take-item.asm#L536) · [c](../c/bank1/take-item.c#L344)]
- First useful: at once, in every room after it. It opens nothing and no code tests for it apart from the damage shift and the tunic colour; the shortest route does not take it (see "Optional detours"). `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]

## Triforce of Power (room `$42`)

- Where: item id `$0E`, the room item of Ganon's room, hidden until Ganon dies; it appears at his ashes `$A0` frames after the silver arrow hits (trace). `Ganon_ActivateRoomItem` [[asm](../asm/bank4/ganon-draw-collisions.asm#L541) · [c](../c/bank4/ganon-draw-collisions.c#L328)], `Ganon_UpdateDying` [[asm](../asm/bank4/ganon.asm#L271) · [c](../c/bank4/ganon.c#L212)]
- **What it changes:** taking it halts Link for `$C0` frames of fanfare; when they end [`InvPowerTriforce`](../asm/Variables.inc#L598) = 1, and the secret trigger of room `$42` (type 3) opens both of its shutters. Only then can Link leave the room, north to Zelda: with Ganon in ashes and the Triforce lying there the north shutter is still shut (trace). It refills no hearts. See [items.md](items.md) "Triforce pieces and the Triforce of Power". `Item_UpdatePowerTriforceFanfare` [[asm](../asm/bank1/tile-block-power-triforce.asm#L99) · [c](../c/bank1/tile-block-power-triforce.c#L72)], `Secret_Trigger3PowerTriforce` [[asm](../asm/bank5/underworld-secrets.asm#L255) · [c](../c/bank5/underworld-secrets.c#L215)]

## Keys (4)

- Room `$61` (on the route): lies in the open at (`$D0`,`$60`), the top right corner; no kill needed (trace: taken with the Patra alive). Room `$47`: the same spot, also in the open. `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)]
- Room `$56`: appears at (`$80`,`$90`) when the 2 Zols and 2 Like-Likes are dead; the spot lies between two water rows (ladder from the north or south door, none from the west wall). Room `$57` (dark): appears at (`$80`,`$90`) inside a ring of water when the 3 Blue and 2 Red Wizzrobes are dead; the ladder is needed. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)], [`Link_EndMoveAndAnimate@SetUpLadder`](../asm/bank7/link-animate-ladder.asm#L246)
- **What it changes:** each key adds 1 to [`InvKeys`](../asm/Variables.inc#L584), which opens one key door (16 doorways in this level); with the magic key they are never spent. See [items.md](items.md) "Keys and Magic Key". `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)], `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)]

## Map (room `$27`) and compass (room `$35`)

- Map: appears at (`$80`,`$90`) in `$27` when its Patra is dead. Compass: appears at (`$80`,`$90`) in `$35` (not shown on the map) when its 3 Blue and 2 Red Wizzrobes are dead. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)]
- **What it changes:** they set [`InvMap9`](../asm/Variables.inc#L577) and [`InvCompass9`](../asm/Variables.inc#L576) (level 9 has its own bytes): the status bar and submenu maps are drawn, and the marker for room `$32` is shown. Nothing else reads them. See [items.md](items.md) "Map and Compass". `Item_TakeClass0PerLevel` [[asm](../asm/bank1/take-item.asm#L421) · [c](../c/bank1/take-item.c#L261)]

## Bombs and rupees

- Bomb room items (+4 each, up to the capacity): `$16` (on the route; appears when the Patra is dead), `$11`, `$25`, `$37` (each appears when the room is cleared), `$23` (in the open at (`$D0`,`$60`)). (trace) `$16`: taken at (`$80`,`$90`) after the Patra's death, 3 bombs -> 7; it waits there if it is not taken at once. `$23`: taken with its 8 Gels alive; the east lane joins the east door to it without the ladder. `$11`: appears with the death of the two blue Lanmolas, which also opens the room's south shutter. `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)]
- 5-rupee room items, all appearing when the room is cleared: `$62` (on the route: 8 Keese) and `$15` (on the route, but inside a ring of water: ladder), `$12`, `$26`, `$34`, `$40`, `$44`. Worth it only for arrows: one rupee is one shot at Ganon. `Arrow_Wield` [[asm](../asm/bank5/wield-items.asm#L187) · [c](../c/bank5/wield-items.c#L127)]
- No heart container lies in level 9, and Ganon drops nothing but the Triforce of Power. `Ganon_UpdateDying` [[asm](../asm/bank4/ganon.asm#L271) · [c](../c/bank4/ganon.c#L212)]

# Map

<!-- generated:map -->
```
         [01  ] K [02  ]   [03  ] X [04  ]   [05  ] X [06  ]   [07h ]
          S/|      |/S                                  K        X
[10  ]   [11i ]   [12i ] K [13  ]   [14  ] K [15i ]---[16i ]   [17  ]
  X       S/|       K        K        |        X        |        X
[20  ]   [21  ] X [22  ] K [23i ] X [24  ]   [25i ] K [26i ] X [27i ]
          S/|                K        |        X        K        X
[30  ] X [31  ]   [32Th]   [33  ] X [34i ]   [35hi]   [36  ] X [37i ]
  K       S/|       S                                            |
[40i ]   [41  ]   [42Bi]   [43  ]   [44i ]---[45  ]---[46  ]   [47k ]
  K       S/|       S        X        |        X        |        |
[50  ] S [51  ]   [52  ]   [53  ]   [54  ] X [55  ] X [56k ]   [57k ]
           |                 K        |        X       |/S
         [61k ]---[62i ] K [63  ]   [64  ]---[65  ]-/S[66  ]
           |                 K                          |
         [71  ]            [73  ] K [74  ]            [76S ]

[73S] = room $73 and its marks: S start room, B boss room, T room the compass marks (no Triforce piece),
        k a key lies here, i another room item lies here, h not shown on the submenu map.
Between two rooms, the door: --- or | open, K key door, S shutter, X bombable wall,
        F false wall (walk-through), nothing = wall. A/B = the two sides differ: the left
        or upper room's side first, . = wall on that side.
Doors on sides with no room of the level: $76 S open.
```

- Cellar `$60` (tunnel cellar): joins `$14` (left exit) and `$55` (right exit), whose stairs lead here; item: none. `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)

- Cellar `$70` (tunnel cellar): joins `$63` (left exit) and `$05` (right exit), whose stairs lead here; item: none. `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)

- Cellar `$72` (tunnel cellar): joins `$71` (left exit) and `$74` (right exit), whose stairs lead here; item: none. `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)

- Cellar `$75` (tunnel cellar): joins `$20` (left exit) and `$61` (right exit), whose stairs lead here; item: none. `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)

- Cellar `$67` (tunnel cellar): joins `$30` (left exit) and `$04` (right exit), whose stairs lead here; item: none. `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)

- Cellar `$77` (tunnel cellar): joins `$52` (left exit) and `$03` (right exit), whose stairs lead here; item: none. `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)

- Cellar `$00` (treasure cellar): both exits lead to `$07`, whose stairs lead here; item: red ring ($13). `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)

- Cellar `$4F` (treasure cellar): both exits lead to `$10`, whose stairs lead here; item: silver arrow ($09). `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)
<!-- /generated:map -->

# Rooms

Generated from the level data by `tools/romdata.py`; do not edit between the markers.

<!-- generated:rooms -->
| room | N | S | W | E | monsters | item | secret | block | dark | layout | floor | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $01 | wall | shutter | wall | key | 3 x Bubble ($2B), 2 x Zol ($13), 3 x Keese blue ($1B) | - | - | - | D | $13 | water | - |
| $02 | wall | open | key | wall | 1 x dungeon person ($4E) | - | - | - | - | $26 | blank | person $4E says: EYES OF SKULL / HAS A SECRET. |
| $03 | wall | wall | wall | bomb | 2 x Bubble ($2B), 2 x Zol ($13), 2 x Like-Like ($17) | - | - | B | - | $1A | blocks, stairs | stairs lead to cellar $77 |
| $04 | wall | wall | bomb | wall | 1 x Trap ($4A), 3 x (empty) ($00), 2 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | B | - | $1A | blocks, stairs | stairs lead to cellar $67 |
| $05 | wall | wall | wall | bomb | 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | push block: stairs appear | B | - | $0A | blocks | stairs lead to cellar $70 |
| $06 | wall | key | bomb | wall | 1 x dungeon person ($4D) | - | - | - | - | $26 | blank | person $4D says: GO TO THE NEXT ROOM. |
| $07 off-map | wall | bomb | wall | wall | 3 x Bubble ($2B), 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | B | - | $1A | blocks, stairs | stairs lead to cellar $00 |
| $10 | wall | bomb | wall | wall | 3 x Bubble ($2B), 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | push block: stairs appear | B | - | $08 | blocks | stairs lead to cellar $4F |
| $11 | open | shutter | wall | wall | 1 x Lanmola ($3B) | bomb ($00) at $80,$90 | all dead: shutters open, room item appears | - | - | $25 | sand | - |
| $12 | shutter | key | wall | key | 1 x Lanmola ($3A) | 5 rupees ($0F) at $80,$90 | all dead: shutters open, room item appears | - | - | $26 | blank | - |
| $13 | wall | key | key | wall | 2 x Bubble ($2B), 2 x Zol ($13), 2 x Like-Like ($17) | - | - | - | D | $00 | plain | - |
| $14 | wall | open | wall | key | 5 x Like-Like ($17) | - | - | - | - | $1C | blocks, stairs | stairs lead to cellar $60 |
| $15 | wall | bomb | key | open | 3 x Blue Wizzrobe ($23) | 5 rupees ($0F) at $80,$90 | all dead: shutters open, room item appears | - | D | $14 | water | - |
| $16 | key | open | open | wall | 1 x Patra ($48) | bomb ($00) at $80,$90 | all dead: shutters open, room item appears | - | - | $0A | blocks | - |
| $17 | bomb | bomb | wall | wall | 1 x Bubble ($2B), 3 x Like-Like ($17), 2 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | - | - | $1F | blocks | - |
| $20 | bomb | wall | wall | wall | 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | B | - | $1A | blocks, stairs | stairs lead to cellar $75 |
| $21 | open | shutter | wall | bomb | 1 x Patra ($47) | - | - | - | - | $25 | sand | - |
| $22 | key | wall | bomb | key | 2 x Bubble ($2B), 2 x Zol ($13), 2 x Like-Like ($17) | - | - | - | - | $1D | blocks | - |
| $23 | key | key | key | bomb | 8 x Gel ($15) | bomb ($00) at $D0,$60 | - | - | - | $12 | water | - |
| $24 | open | open | bomb | wall | 5 x Vire ($12) | - | - | - | D | $17 | water | - |
| $25 | bomb | bomb | wall | key | 2 x Bubble ($2B), 2 x Zol ($13), 2 x Like-Like ($17) | bomb ($00) at $80,$90 | all dead: shutters open, room item appears | - | - | $0E | blocks | - |
| $26 | open | key | key | bomb | 8 x Gel ($15) | 5 rupees ($0F) at $80,$90 | all dead: shutters open, room item appears | - | - | $03 | blocks | - |
| $27 | bomb | bomb | bomb | wall | 1 x Patra ($48) | map ($17) at $80,$90 | all dead: shutters open, room item appears | - | - | $0A | blocks | - |
| $30 | wall | key | wall | bomb | 1 x Trap ($4A), 3 x (empty) ($00), 2 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | push block: stairs appear | B | - | $0A | blocks | stairs lead to cellar $67 |
| $31 | open | shutter | bomb | wall | 1 x Bubble ($2B), 3 x Like-Like ($17), 2 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | - | - | $25 | sand | - |
| $32 compass marker off-map | wall | shutter | wall | wall | 1 x Zelda ($37) | - | all dead: shutters open | - | - | $27 | blocks, statues, blank | - |
| $33 | key | wall | wall | bomb | 8 x Gel ($15) | - | - | - | D | $19 | water | - |
| $34 | open | wall | bomb | wall | 8 x Keese blue ($1B) | 5 rupees ($0F) at $80,$90 | all dead: shutters open, room item appears | - | - | $14 | water | - |
| $35 off-map | bomb | wall | wall | wall | 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | compass ($16) at $80,$90 | all dead: shutters open, room item appears | - | - | $26 | blank | - |
| $36 | key | wall | wall | bomb | 3 x Bubble ($2B), 2 x Zol ($13), 3 x Keese blue ($1B) | - | - | - | - | $00 | plain | - |
| $37 | bomb | open | bomb | wall | 6 x Vire ($12) | bomb ($00) at $80,$90 | all dead: shutters open, room item appears | B | - | $23 | statues | - |
| $40 | key | key | wall | wall | 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | 5 rupees ($0F) at $80,$90 | all dead: shutters open, room item appears | - | - | $16 | water | - |
| $41 | open | shutter | wall | wall | 1 x Trap ($4A), 3 x (empty) ($00), 4 x Like-Like ($17) | - | - | - | D | $00 | plain | boss sound $10 |
| $42 boss | shutter | shutter | wall | wall | 1 x Ganon ($3E) | Triforce of Power ($0E) at $80,$90 | last boss dead: shutters open | - | D | $28 | statues, blank | - |
| $43 | wall | bomb | wall | wall | 1 x dungeon person ($4C) | - | - | - | - | $26 | blank | person $4C says: PATRA HAS THE MAP.; boss sound $10 |
| $44 | wall | open | wall | open | 6 x Red Wizzrobe ($24) | 5 rupees ($0F) at $80,$90 | all dead: shutters open, room item appears | - | - | $00 | plain | - |
| $45 | wall | bomb | open | open | 1 x Bubble ($2B), 3 x Like-Like ($17), 2 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | - | - | $00 | plain | - |
| $46 | wall | open | open | wall | 6 x Blue Wizzrobe ($23) | - | - | - | - | $25 | sand | - |
| $47 | open | open | wall | wall | 3 x Bubble ($2B), 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | key ($19) at $D0,$60 | - | - | - | $1E | blocks | - |
| $50 | key | wall | wall | shutter | 5 x Zol ($13) | - | all dead: shutters open | - | D | $14 | water | - |
| $51 | open | open | shutter | wall | 6 x Like-Like ($17) | - | all dead: shutters open | - | - | $11 | blocks | - |
| $52 | shutter | wall | wall | wall | 1 x Patra ($47) | - | all dead: shutters open | - | - | $1B | blocks, stairs | stairs lead to cellar $77; boss sound $10 |
| $53 | bomb | key | wall | wall | 1 x Bubble ($2B), 3 x Like-Like ($17), 2 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | - | - | $23 | statues | - |
| $54 | open | open | wall | bomb | 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | - | - | $0C | blocks | - |
| $55 | bomb | bomb | bomb | bomb | 1 x Lanmola ($3A) | - | - | B | - | $1A | blocks, stairs | stairs lead to cellar $60 |
| $56 | open | open | bomb | wall | 2 x Bubble ($2B), 2 x Zol ($13), 2 x Like-Like ($17) | key ($19) at $80,$90 | all dead: shutters open, room item appears | - | - | $19 | water | - |
| $57 | open | wall | wall | wall | 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | key ($19) at $80,$90 | all dead: shutters open, room item appears | - | D | $14 | water | - |
| $61 | open | open | wall | open | 1 x Patra ($47) | key ($19) at $D0,$60 | - | B | - | $1A | blocks, stairs | stairs lead to cellar $75 |
| $62 | wall | wall | open | key | 8 x Keese blue ($1B) | 5 rupees ($0F) at $80,$90 | all dead: shutters open, room item appears | - | - | $26 | blank | - |
| $63 | key | key | key | wall | 5 x Zol ($13) | - | - | - | - | $1B | blocks, stairs | stairs lead to cellar $70 |
| $64 | open | wall | wall | open | 1 x Bubble ($2B), 3 x Like-Like ($17), 2 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | - | - | $1F | blocks | - |
| $65 | bomb | wall | open | open | 3 x Bubble ($2B), 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | - | D | $18 | water | - |
| $66 | shutter | open | shutter | wall | 1 x dungeon person ($4B) | - | - | - | - | $26 | blank | person $4B says: ONES WHO DOES NOT HAVE / TRIFORCE CAN'T GO IN. |
| $71 | open | wall | wall | wall | none | - | - | - | - | $1B | blocks, stairs | stairs lead to cellar $72 |
| $73 | key | wall | wall | key | 3 x Bubble ($2B), 3 x Blue Wizzrobe ($23), 2 x Red Wizzrobe ($24) | - | - | - | - | $1F | blocks | - |
| $74 | wall | wall | key | wall | 1 x Lanmola ($3B) | - | - | B | - | $1A | blocks, stairs | stairs lead to cellar $72 |
| $76 start | open | open | wall | wall | none | - | - | - | - | $21 | statues, sand | - |
| $60 cellar | - | - | - | - | 4 x Keese blue ($1B) | - | - | - | - | $3E | tunnel cellar | left exit to $14, right exit to $55; Link comes out at $60,$9D |
| $70 cellar | - | - | - | - | 4 x Keese blue ($1B) | - | - | - | - | $3E | tunnel cellar | left exit to $63, right exit to $05; Link comes out at $A0,$9D |
| $72 cellar | - | - | - | - | 4 x Keese blue ($1B) | - | - | - | - | $3E | tunnel cellar | left exit to $71, right exit to $74; Link comes out at $60,$9D |
| $75 cellar | - | - | - | - | 4 x Keese blue ($1B) | - | - | - | - | $3E | tunnel cellar | left exit to $20, right exit to $61; Link comes out at $60,$9D |
| $67 cellar | - | - | - | - | 4 x Keese blue ($1B) | - | - | - | - | $3E | tunnel cellar | left exit to $30, right exit to $04; Link comes out at $C0,$6D |
| $77 cellar | - | - | - | - | 4 x Keese blue ($1B) | - | - | - | - | $3E | tunnel cellar | left exit to $52, right exit to $03; Link comes out at $60,$9D |
| $00 cellar | - | - | - | - | 4 x Keese blue ($1B) | red ring ($13) at $80,$90 | - | - | - | $3F | treasure cellar | left exit to $07, right exit to $07; Link comes out at $60,$9D |
| $4F cellar | - | - | - | - | 4 x Keese blue ($1B) | silver arrow ($09) at $80,$90 | - | - | - | $3F | treasure cellar | left exit to $10, right exit to $10; Link comes out at $60,$9D |
<!-- /generated:rooms -->

# Floor plans

<!-- generated:floors -->
One character per floor square, 12 columns x 7 rows inside the walls (left column = west, top row =
north): `.` floor (tile `$74`), `B` block (tile `$B0`; a push block object is placed on one in a room
with a push block), `W` water (tile `$F4`), `S` statue (tiles `$94` and `$B4`), `>` stairs (tile `$70`),
`:` sand (tile `$68`), `_` blank square (tile `$24`). [`RoomLayout_UWSquareTiles`](../asm/bank5/uw-floor-push-block.asm#L63), `RoomLayout_LayOutUWFloor` [[asm](../asm/bank5/uw-floor-push-block.asm#L73) · [c](../c/bank5/uw-floor-push-block.c#L63)], `PushBlock_FindAndCreate` [[asm](../asm/bank5/uw-floor-push-block.asm#L234) · [c](../c/bank5/uw-floor-push-block.c#L132)], `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)]
Stairs that a secret makes appear are not part of the layout.

```
layout $00  rooms: $13,$36,$41,$44,$45
............
............
............
............
............
............
............
```

```
layout $03  rooms: $26
............
..B......B..
............
............
............
..B......B..
............
```

```
layout $08  rooms: $10
............
.BBBBBBBBBB.
..........B.
..........B.
..........B.
.BBBBBBBBBB.
............
```

```
layout $0A  rooms: $05,$16,$27,$30
............
............
............
....B..B....
............
............
............
```

```
layout $0C  rooms: $54
.B.B........
.B.BBB.BBB..
.B...B...BBB
.B.B.B...B..
.BBB.B...B..
.....B.B.B.B
..B....B...B
```

```
layout $0E  rooms: $25
....B..B....
....B..B....
....B..B....
....B..B....
....B..B....
....B..B....
....B..B....
```

```
layout $11  rooms: $51
..B........B
.B...B....B.
....B....B..
...B....B...
..B....B....
.B....B...B.
B........B..
```

```
layout $12  rooms: $23
............
.WWWWWWWWWW.
.WWWWWWWWWW.
.WW......WW.
.WW......WW.
.WWWW..WWWW.
.WWWW..WWWW.
```

```
layout $13  rooms: $01
........W...
........W...
........W...
........W...
........W...
........W...
........W...
```

```
layout $14  rooms: $15,$34,$50,$57
............
.WWWWWWWWWW.
.W........W.
.W........W.
.W........W.
.WWWWWWWWWW.
............
```

```
layout $16  rooms: $40
WWWWW..WWWWW
W...WWWW...W
W.WWW..WWW.W
..W......W..
W.WWW..WWW.W
W...WWWW...W
WWWWW..WWWWW
```

```
layout $17  rooms: $24
WWWWW..WWWWW
W...W....W.W
W.W.W.WW.W.W
..W.W..W.W..
W.W.WW.W.W.W
W.W....W...W
WWWWW..WWWWW
```

```
layout $18  rooms: $65
............
............
WWWWWWWWWWWW
............
............
............
............
```

```
layout $19  rooms: $33,$56
............
WWWWWWWWWWWW
............
............
............
WWWWWWWWWWWW
............
```

```
layout $1A  rooms: $03,$04,$07,$20,$55,$61,$74
............
......B.....
.....B.B....
....B.>.B...
.....B.B....
......B.....
............
```

```
layout $1B  rooms: $52,$63,$71
........BBBB
........BBBB
.........BBB
...........>
.........BBB
........BBBB
........BBBB
```

```
layout $1C  rooms: $14
..........B.
.BBBBBBBB.B.
.B.....>B.B.
.B...BBBB.B.
.B........B.
.BBBBBBBBBB.
............
```

```
layout $1D  rooms: $22
............
............
..BB....BB..
..BB....BB..
..BB....BB..
............
............
```

```
layout $1E  rooms: $47
............
............
.....BB.....
.....BB.....
.....BB.....
............
............
```

```
layout $1F  rooms: $17,$64,$73
............
.BB......BB.
............
.....BB.....
............
.BB......BB.
............
```

```
layout $21  rooms: $76
............
.S..S..S..S.
............
.S..S..S..S.
.....::.....
.S.:S::S:.S.
...::::::...
```

```
layout $23  rooms: $37,$53
............
............
............
....S..S....
............
............
............
```

```
layout $25  rooms: $11,$21,$31,$46
::::::::::::
::::::::::::
::::::::::::
::::::::::::
::::::::::::
::::::::::::
::::::::::::
```

```
layout $26  rooms: $02,$06,$12,$35,$43,$62,$66
____________
____________
____________
____________
____________
____________
____________
```

```
layout $27  rooms: $32
BBBBBBBBBBBB
B...B__B...B
B.BB____BB.B
B.BB____BB.B
B...S..S...B
B..........B
B.S......S.B
```

```
layout $28  rooms: $42
S__......__S
__.._.._..__
__.__..__.__
__.__..__.__
__...__...__
____....____
S___....___S
```

```
layout $3E (tunnel cellar)  rooms: $60,$70,$72,$75,$67,$77
     c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 cA cB cC cD cE cF
r0   02 02 02 00 02 02 02 02 02 02 02 02 00 02 02 02
r1   03 03 03 01 03 03 03 03 03 03 03 03 01 03 03 03
r2   03 03 03 01 03 03 03 03 03 03 03 03 01 03 03 03
r3   03 03 03 01 03 03 03 03 03 03 03 03 01 03 03 03
r4   03 03 03 01 03 03 03 03 03 03 03 03 01 03 03 03
r5   03 03 03 01 03 03 03 03 03 03 03 03 01 03 03 03
r6   03 03 03 01 03 03 03 03 03 03 03 03 01 03 03 03
r7   03 03 02 01 02 02 02 02 02 02 02 02 01 02 03 03
r8   03 03 0C 01 0C 0C 0C 0C 0C 0C 0C 0C 01 0C 03 03
r9   03 03 03 03 03 03 03 03 03 03 03 03 03 03 03 03
r10  03 03 03 03 03 03 03 03 03 03 03 03 03 03 03 03
squares (first tile): 00 = $24, 01 = $6F, 02 = $F3, 03 = $FA, 0C = $F3
```

```
layout $3F (treasure cellar)  rooms: $00,$4F
     c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 cA cB cC cD cE cF
r0   02 02 02 00 02 02 02 02 02 02 02 02 02 02 02 02
r1   03 03 03 01 03 03 03 03 03 03 03 03 03 03 03 03
r2   03 03 03 01 03 03 03 03 03 03 03 03 03 03 03 03
r3   03 03 03 01 03 03 03 02 02 02 02 02 02 02 03 03
r4   03 03 03 01 03 03 03 02 02 02 02 02 02 02 03 03
r5   03 03 03 01 03 03 03 0C 0C 0C 0C 0C 0C 0C 03 03
r6   03 03 03 01 03 03 03 03 03 03 03 01 03 03 03 03
r7   03 03 02 01 02 02 02 02 02 02 02 01 02 02 03 03
r8   03 03 0C 01 0C 0C 0C 0C 0C 0C 0C 01 0C 0C 03 03
r9   03 03 03 03 03 03 03 03 03 03 03 03 03 03 03 03
r10  03 03 03 03 03 03 03 03 03 03 03 03 03 03 03 03
squares (first tile): 00 = $24, 01 = $6F, 02 = $F3, 03 = $FA, 0C = $F3
```

A cellar is laid out by the overworld routine: 16 columns x 11 rows of overworld square indexes,
as in [`room-layouts.md`](room-layouts.md) (sections "Cave and cellar layouts" and "Overworld squares").
`Mode9Cellar_Init_LayOutCellar` [[asm](../asm/bank5/layout-room-ow.asm#L418) · [c](../c/bank5/layout-room-ow.c#L249)], [`RoomLayout_SubroomLayoutAddrs`](../asm/bank5/layout-room-ow.asm#L387)
<!-- /generated:floors -->

# Monsters and boss

HP is in the units of weapon damage: wooden sword `$10`, white `$20`, magic `$40`, bomb `$40`, silver arrow `$40`.
Damage to Link is before rings. Sections named are in [enemies.md](enemies.md).

| Monster (type) | Rooms (count) | HP | What kills or stuns it | What it does to Link | Section |
| --- | --- | --- | --- | --- | --- |
| Blue Wizzrobe (`$23`) | `$04` 2, `$05` 3, `$07` 3, `$10` 3, `$15` 3, `$17` 2, `$20` 3, `$30` 2, `$31` 2, `$35` 3, `$40` 3, `$45` 2, `$46` 6, `$47` 3, `$53` 2, `$54` 3, `$57` 3, `$64` 2, `$65` 3, `$73` 3 | `$A0` | sword (10 / 5 / 3 hits), sword beam, bomb blast (3); nothing else, no stun, no knockback | touch 2 hearts; magic shot 2 hearts along its row or column (magic shield blocks) | Wizzrobe (blue, red) |
| Red Wizzrobe (`$24`) | `$04`, `$05`, `$07`, `$10`, `$17`, `$20`, `$30`, `$31`, `$35`, `$40`, `$45`, `$47`, `$53`, `$54`, `$57`, `$64`, `$65`, `$73` 2 each; `$44` 6 | `$40` | sword (4 / 2 / 1), sword beam, bomb blast (1); only while solid or fading | touch 1 heart; magic shot 4 hearts (magic shield blocks); appears 2-5 squares from Link, facing him | Wizzrobe (blue, red) |
| Like-Like (`$17`) | `$03` 2, `$13` 2, `$14` 5, `$17` 3, `$22` 2, `$25` 2, `$31` 3, `$41` 4, `$45` 3, `$51` 6, `$53` 3, `$56` 2, `$64` 3 | `$90` | any weapon (sword 9 / 5 / 3, bomb 3); boomerang stuns | touch 1 heart, then holds Link; magic shield gone after 95 frames held | Like-Like |
| Zol (`$13`) | `$01` 2, `$03` 2, `$13` 2, `$22` 2, `$25` 2, `$36` 2, `$50` 5, `$56` 2, `$63` 5 | `$20` | damage `$20` or more kills; the wooden sword splits it into 2 Gels; boomerang stuns | touch 1 heart | Zol |
| Gel (`$15`) | `$23` 8, `$26` 8, `$33` 8 | 0 | any hit, the boomerang included | touch 1/2 heart | Gel |
| Keese, blue (`$1B`) | `$01` 3, `$34` 8, `$36` 3, `$62` 8; 4 in every cellar | 0 | any hit, the boomerang included | touch 1/2 heart | Keese (blue, red, black) |
| Vire (`$12`) | `$24` 5, `$37` 6 | `$40` | magic sword, bomb or silver arrow kill outright; a weaker hit splits it into 2 red Keese | touch 1 heart | Vire |
| Bubble (`$2B`) | `$01` 3, `$03` 2, `$07` 3, `$10` 3, `$13` 2, `$17` 1, `$22` 2, `$25` 2, `$31` 1, `$36` 3, `$45` 1, `$47` 3, `$53` 1, `$56` 2, `$64` 1, `$65` 3, `$73` 3 | - | nothing | no damage; knockback, and the sword is dead for 151-160 frames | Bubble (flashing, red, blue) |
| Trap (`$4A`: four, one per corner) | `$04`, `$30`, `$41` | - | nothing | touch 1 heart; charges along its row or column when Link lines up | Trap |
| Lanmola, red (`$3A`) | `$12`, `$55` (two worms of 5 segments each) | `$20` per segment | any weapon; 5 segment kills per worm (wooden sword 2 hits each) | touch 2 hearts; 1 pixel per frame | Lanmola (red, blue) |
| Lanmola, blue (`$3B`) | `$11`, `$74` (two worms) | `$20` per segment | as red | touch 2 hearts; 2 pixels per frame | Lanmola (red, blue) |
| Patra (`$47`, children `$25`) | `$21`, `$52`, `$61` | body `$B0`, 8 children `$60` each | sword and sword beam only; body cannot be hit while a child lives | touch of body or child 2 hearts | Patra |
| Patra (`$48`, children `$26`) | `$16`, `$27` | as above | as above | as above; smaller orbit that widens | Patra |
| Statue fireballs (`$55`) | `$37`, `$53` (layout `$23`, two statues) | - | nothing | 1/2 heart; magic shield blocks | Statue fireballs |
| Dungeon persons (`$4B`-`$4E`) | `$66`, `$06`, `$02`, `$43` | - | cannot die; a hit turns on fireballs | none | Old men and shopkeepers |
| Ganon (`$3E`) | `$42` | `$F0` sword count, then the silver arrow | see below | touch 4 hearts; fireball 1 heart, never blocked | Ganon |
| Zelda (`$37`) and the fire prison, 4 fires (`$3F`) | `$32` | fires `$10` | any damaging weapon kills a fire | fire touch 1/2 heart | Zelda, Fire prison |

- Rooms the route must clear (their block does not move until no counted monster is left; Bubbles and Traps are not counted): `$55` (both Lanmola worms), `$05` (3 Blue + 2 Red Wizzrobes), `$61` (Patra), `$20` (3 Blue + 2 Red Wizzrobes), `$10` (3 Blue + 2 Red), `$30` (2 Blue + 2 Red), `$03` (2 Zols and their Gels, 2 Like-Likes), and `$52` (Patra, for its shutter); with the red ring also `$07` (3 Blue + 2 Red). (trace) In each of these rooms the block was pushed for 30 frames with the monsters alive and did not move, and the shutter of `$52` did not let Link out; with them dead the block slid at once and the shutter was open. Every other room of the route was left with its monsters alive. `Secret_UpdateRoomAllDead` [[asm](../asm/bank5/underworld-secrets.asm#L124) · [c](../c/bank5/underworld-secrets.c#L108)], `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)]
- Wizzrobes: arrows, boomerang and the rod pass through them; only the sword, the sword beam (full hearts) and a bomb blast hurt. A Blue Wizzrobe shoots only along the row or column it shares with Link while facing him; a Red one shoots once per appearance, 16 frames after it turns solid, in the direction it faces. Stay off their lines, or face the shot with the magic shield while not swinging the sword or using an item. `Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](../c/bank4/wizzrobe.c#L524)], `Wizzrobe_Blue_TryShooting` [[asm](../asm/bank4/wizzrobe.asm#L469) · [c](../c/bank4/wizzrobe.c#L367)], `Wizzrobe_Red_State2Solid` [[asm](../asm/bank4/wizzrobe.asm#L667) · [c](../c/bank4/wizzrobe.c#L507)], [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)
- Patra (`$61`, `$52`; `$16` and `$27` only passed through): it starts at (`$80`,`$70`); the children appear one at a time and cannot be hit until the last one is out; kill all eight children with the sword, then the body (11 / 6 / 3 hits). A dead Patra never comes back. (trace) `$16` was crossed from its west door to its south door and from its south door to its north key door, and `$27` from its west wall to its north wall with a bomb placed there, with the Patra alive; neither room holds Link. The Patra of `$16` must die only for the bombs it leaves. `Patra_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L42) · [c](../c/bank4/patra-ganon-inits.c#L36)], [`Patra_Update@LoopChildren`](../asm/bank4/patra.asm#L77), `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]
- Lanmola (`$55`): both worms start at (`$40`,`$8D`); every kill removes the tail and the head dies last, so ten segment kills clear the room. The room is never saved as all dead, yet it stays empty: each head's death is banked as a kill against a list count of 1, so after one head has died a later entry makes no worm while the level stays loaded (trace, 20 trials each: one worm killed, out by the south wall and back: no worm, the block moves; both killed: none, also with the room written out of the room history; three segments killed and no head: both worms whole again). `Lanmola_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L75) · [c](../c/bank4/zelda-lanmola-inits.c#L46)], `Lanmola_Update@FindTail` [[asm](../asm/bank4/lanmola.asm#L116) · [c](../c/bank4/lanmola.c#L84)], `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)], [`RoomHistory_ModifyObjCountUW@CalcObjCount`](../asm/bank5/room-history-uw.asm#L86)
- Like-Likes (`$14`, `$51`, `$41`, `$31`, `$03`; with the red ring `$17`): a touch that harms Link also holds him; he can still use the sword and the B item. Kill the holder within 95 frames to keep the magic shield. (trace) Where the route makes Link stand or walk a straight line they reach him: one held him on the square before the north wall of `$17` while his bomb burned, and one caught him at (`$78`,`$69`) on the straight walk north through `$41`; a held Link does not leave the room until the holder is dead. `LikeLike_Update` [[asm](../asm/bank4/like-like.asm#L46) · [c](../c/bank4/like-like.c#L24)], [`LikeLike_Update@IncCaptureTime`](../asm/bank4/like-like.asm#L111)
- Bubbles: a touch costs no hearts but disables the A button for about 160 frames; in the Wizzrobe rooms that leaves only bombs. They never die and do not keep a block from moving. `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)], `Link_HandleInput` [[asm](../asm/bank5/link-handle-input.asm#L68) · [c](../c/bank5/link-handle-input.c#L52)]
- Zols in `$03`: with the wooden sword each Zol becomes two Gels, which also must die before the block moves. `Zol_CheckCollisions` [[asm](../asm/bank4/zol-gel.asm#L170) · [c](../c/bank4/zol-gel.c#L145)]

## Ganon (room `$42`)

- Entry scene: Link is halted for `$40` frames in the dark, the room fades to light, and control returns `$C0` frames later (trace: 272 frames after he is in the room, 20 entries; with seven Triforce pieces written the scene was the same). Ganon stands on the room's spawn spot for its first object: on the route, entering by the S door, that was (`$50`,`$5D`) in 827 of 827 arrivals in play, out of the S-door Link's reach for his 63 still frames, and the fastest hit came about 71 frames after control (trace, in play); in 20 entries with `SpawnCycle` written to a random value he stood on seven spots, (`$50`,`$5D`), (`$A0`,`$5D`), (`$60`,`$7D`) and four others. Both shutters of the room are shut and stay shut until the Triforce of Power is taken. `Ganon_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L96) · [c](../c/bank4/patra-ganon-inits.c#L61)], `Ganon_ScenePhase0_LiftInDark` [[asm](../asm/bank4/ganon.asm#L71) · [c](../c/bank4/ganon.c#L62)], `Ganon_ScenePhase1_LiftInLight` [[asm](../asm/bank4/ganon.asm#L127) · [c](../c/bank4/ganon.c#L90)], `Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](../c/bank5/spawn-positions.c#L44)]
- Sword phase (blue): Ganon is invisible, moves 1 pixel per frame turning toward Link at intervals, and shoots a fireball at Link every 64 frames. The sword hits him only while he is invisible and only at full extension; each hit shows him for `$40` frames, during which he cannot be hurt, then he jumps to Y = `$A0`, X = `$30` or `$B0` and vanishes again. (trace, Link placed) Facing right on the grid row level with his middle, 2 to 16 pixels left of his X, one press of A hits; a hit every 71 frames is possible, each right after he vanishes at his new spot. At the corners (Y `$A0`) a sideways Link stands on row `$9D`, `$A5` or `$AD`, not level with his middle. `Ganon_MoveAndShoot` [[asm](../asm/bank4/ganon.asm#L195) · [c](../c/bank4/ganon.c#L162)], `Ganon_RandomizeLocation` [[asm](../asm/bank4/ganon.asm#L180) · [c](../c/bank4/ganon.c#L148)], [`Ganon_CheckCollisions@CheckHarmed`](../asm/bank4/ganon-draw-collisions.asm#L408)
- Safe spots for the sword phase (trace, in play): facing up against the bottom wall (Y `$B1`-`$BD`) on column X `$30`, `$38` or `$40` (left corner) or `$B0`, `$B8` or `$C0` (right corner; `$C0` is from the code: in play the bottom-right statue blocked the way down to it), a swing at full extension on his first invisible frame there hits him with Link unhurt; at the right corner also facing left on row `$A5` or `$AD` with X `$C2`-`$D0`. After a missed silver arrow he always comes back at the right corner. `Ganon_RandomizeLocation` [[asm](../asm/bank4/ganon.asm#L180) · [c](../c/bank4/ganon.c#L148)], `Ganon_UpdateBrownState` [[asm](../asm/bank4/ganon.asm#L234) · [c](../c/bank4/ganon.c#L183)]
- Hits needed: 15 wooden, 8 white, 4 magic (trace, magic sword: HP `$F0` -> `$B0` -> `$70` -> `$30` -> brown). The sword beam, bombs, the rod and every other weapon are never tested against him. His touch (within 9 pixels of his middle at X + `$10`, Y + `$10`) costs 4 hearts and is tested while he is invisible too. `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](../c/bank4/ganon-draw-collisions.c#L216)], [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182)
- Arrow phase (brown): after the last sword hit he stands still for about 510 frames (flickering for the last 96), does not shoot, and takes no sword hit. An arrow in flight that overlaps him kills him if [`InvArrow`](../asm/Variables.inc#L559) = 2; a wooden arrow passes through. If the time runs out he turns blue again and the whole sword count starts over. (trace) One silver arrow shot along his row from `$30` pixels away started his death 8 frames later and cost 1 rupee; a wooden arrow shot the same way flew through him, and with 0 rupees B shot nothing: both times he turned blue again. `Ganon_UpdateBrownState` [[asm](../asm/bank4/ganon.asm#L234) · [c](../c/bank4/ganon.c#L183)], `Ganon_CheckCollisions@CheckArrowCollision` [[asm](../asm/bank4/ganon-draw-collisions.asm#L427) · [c](../c/bank4/ganon-draw-collisions.c#L231)]
- After the arrow: `$50` frames later he bursts into ashes, at `$A0` frames the Triforce of Power appears there; taking it (`$C0` frames) opens the north and south shutters (trace: 160 frames to the Triforce, Link halted 192 frames, both shutters open after that and not before). He leaves no heart container and no drop. `Ganon_UpdateDying` [[asm](../asm/bank4/ganon.asm#L271) · [c](../c/bank4/ganon.c#L212)], `Ganon_ActivateRoomItem` [[asm](../asm/bank4/ganon-draw-collisions.asm#L541) · [c](../c/bank4/ganon-draw-collisions.c#L328)], `Secret_Trigger3PowerTriforce` [[asm](../asm/bank5/underworld-secrets.asm#L255) · [c](../c/bank5/underworld-secrets.c#L215)]
- Dead end: without the bow, the silver arrow and a rupee, nothing in room `$42` can open its shutters; Link can only die there (or use the controller 2 exit of the submenu). `Arrow_Wield` [[asm](../asm/bank5/wield-items.asm#L187) · [c](../c/bank5/wield-items.c#L127)], `Door_TouchShutter` [[asm](../asm/bank5/touch-door.asm#L126) · [c](../c/bank5/touch-door.c#L93)], `Submenu_UpdateActive` [[asm](../asm/bank5/submenu-states.asm#L301) · [c](../c/bank5/submenu-states.c#L265)]

# Route

How this route was established: from the level data and the code (a search over the room graph: door types, keys,
shutter triggers, stairs and cellar links, floor plans with and without the ladder, for the fewest room entries:
32 entries after the start room, 5 bombs inside the level, 3 key doors), then walked in the running game on Nov
13 together with the red ring detour of "Optional detours", from the entry spot of room `$76` to the end of the
game, with 3 keys and no magic key. The walk had the monsters taken out of the rooms that must be cleared and
frozen in the others, so it shows doors, keys, bombs, blocks, stairs, tunnels and items, not the fights; where a
way inside a room is claimed (round a water ring, out of a ring or spiral of blocks) it was checked on the room's
tile map with and without the ladder. Every step below worked as written; what the walk added is marked
(trace). Positions are Link's X, Y. "Clear" means kill every monster except Bubbles and Traps. The keys column
assumes 3 keys brought and no magic key.

| Step | Room | Entered from | What to do | Leave by | Keys after | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `$76` | start (`$78`,`$DD`) | walk up | N | 3 | no monsters; statues here do not shoot |
| 1 | `$66` | S | the man is gone (eight pieces) and both shutters open; keep clear of the two fires at (`$48`,`$80`) and (`$A8`,`$80`) | W shutter | 3 | without all pieces: dead end |
| 2 | `$65` | E | walk to X = `$78`, go up across the water row with the ladder; from Y = `$6D` or `$5D` face up and place a bomb; the wall opens 8 frames after the blast ends | N bombed wall | 3 | dark; 3 Bubbles, 3 Blue + 2 Red Wizzrobes (no kill needed); bomb 1 |
| 3 | `$55` | S | kill both red Lanmola worms; stand at (`$60`,`$9D`) and hold Up `$10` frames: the block slides up; walk up to Y = `$8D`, then right to the stairs at (`$80`,`$8D`) | stairs | 3 | |
| 4 | cellar `$60` | right ladder (X = `$C0`) | walk left, go up the left ladder (X = `$30`) | left ladder | 3 | 4 blue Keese |
| 5 | `$14` | cellar, at (`$60`,`$9D`) | Link is inside a spiral of blocks: east along Y = `$9D` to X = `$B0`, up to Y = `$5D`, west along the top row to X = `$20`, down the left lane to Y = `$BD`, east along the bottom row to X = `$D0`, up to Y = `$8D`, push east into the key door | E key door | 2 | 5 Like-Likes |
| 6 | `$15` | W | go round the ring of water along the top or bottom lane to the east door; with the ladder simply hold Right from the west door: Link crosses the ring on the door line, laying the ladder twice (trace: 159 frames to room `$16`) | E | 2 | dark; 3 Blue Wizzrobes |
| 7 | `$16` | W | cross to the north door (X = `$78`); the Patra starts just below it at (`$80`,`$70`); killing it makes a bomb pickup appear at (`$80`,`$90`) | N key door | 1 | Patra `$48`; no kill needed (trace) |
| 8 | `$06` | S | the man's text halts Link; then go left below the fire (Y = `$9D`) to X = `$30`, up to Y = `$8D`, face left, place a bomb (trace: from (`$20`,`$8D`) too) | W bombed wall | 1 | Link cannot go above Y = `$8D` here (trace); bomb 2 |
| 9 | `$05` | E | clear (3 Blue + 2 Red Wizzrobes); push the block at (`$60`,`$90`) from (`$60`,`$9D`) holding Up; stairs appear at (`$D0`,`$60`): stand at (`$D0`,`$5D`) | stairs | 1 | |
| 10 | cellar `$70` | right ladder | walk left, up the left ladder | left ladder | 1 | 4 blue Keese |
| 11 | `$63` | cellar, at (`$A0`,`$9D`) | walk to the west door | W key door | 0 | 5 Zols |
| 12 | `$62` | E | walk west; clearing the 8 Keese makes 5 rupees appear at (`$80`,`$90`) | W | 0 | |
| 13 | `$61` | E | take the key at (`$D0`,`$60`) (stand at (`$D0`,`$5D`)); kill the Patra; push the block from (`$60`,`$9D`) holding Up; stairs at (`$80`,`$8D`) | stairs | 1 | Patra `$47` |
| 14 | cellar `$75` | right ladder | walk left, up the left ladder | left ladder | 1 | 4 blue Keese |
| 15 | `$20` | cellar, at (`$60`,`$9D`) | clear now (3 Blue + 2 Red Wizzrobes) so the block moves on the way back; stand at (`$78`,`$5D`), face up, place a bomb | N bombed wall | 1 | bomb 3 |
| 16 | `$10` | S | clear (3 Blue + 2 Red Wizzrobes); go up the right-hand lane to (`$D0`,`$8D`), hold Left `$10` frames: the block at (`$C0`,`$90`) slides; stairs appear at (`$D0`,`$60`): stand at (`$D0`,`$5D`) | stairs | 1 | 3 Bubbles |
| 17 | cellar `$4F` | ladder | take the silver arrow at (`$80`,`$90`) | the left ladder | 1 | 4 blue Keese; the left ladder is the only way up: the short ladder at X = `$B0` ends on the shelf, and Up from the floor at X = `$C0` leads nowhere (trace, Nov 17) |
| 18 | `$10` | cellar, at (`$60`,`$9D`) | Link is inside the C of blocks: leave it by its open west side, go to the south door | S | 1 | |
| 19 | `$20` | N | if the room is clear: stand at (`$60`,`$9D`), hold Up; stairs at (`$80`,`$8D`) | stairs | 1 | |
| 20 | cellar `$75` | left ladder | walk right, up the right ladder | right ladder | 1 | |
| 21 | `$61` | cellar, at (`$60`,`$9D`) | walk to the north door | N | 1 | the Patra stays dead |
| 22 | `$51` | S | walk north between the diagonal rows of blocks | N | 1 | 6 Like-Likes; have 2 bombs before going on |
| 23 | `$41` | S | walk straight north without stopping: the bottom and the top pair of Traps charge toward the middle as Link crosses their rows | N | 1 | dark; 4 Traps, 4 Like-Likes; the south shutter never opens again, cleared room or not (trace); a Like-Like caught Link in the middle lane (trace) |
| 24 | `$31` | S | go to (`$30`,`$8D`), face left, place a bomb | W bombed wall | 1 | Bubble, 3 Like-Likes, 2 Blue + 2 Red Wizzrobes; bomb 4 |
| 25 | `$30` | E | move west at once (the east doorway is in the right-hand Traps' column: both charge as Link comes in (trace)); clear the 2 Blue + 2 Red Wizzrobes; push the block at (`$60`,`$90`) from (`$60`,`$9D`) holding Up; stairs appear at (`$D0`,`$60`), where the top right Trap rests: lure it out and step on at (`$D0`,`$5D`) while it creeps back, or walk onto it along the top row for one Trap touch (trace) | stairs | 1 | 4 Traps |
| 26 | cellar `$67` | left ladder | walk right, up the right ladder | right ladder | 1 | 4 blue Keese |
| 27 | `$04` | cellar, at (`$C0`,`$6D`) | cross to the west half along the top or bottom row (the Traps' rows: let them charge, pass while they creep back), go to (`$30`,`$8D`), face left, place a bomb; the west doorway is in the left-hand Traps' column | W bombed wall | 1 | 4 Traps, 2 Blue + 2 Red Wizzrobes; bomb 5 |
| 28 | `$03` | E | clear (2 Zols, 2 Like-Likes); go round to (`$60`,`$9D`), hold Up; stairs at (`$80`,`$8D`) | stairs | 1 | 2 Bubbles |
| 29 | cellar `$77` | right ladder | walk left, up the left ladder | left ladder | 1 | 4 blue Keese |
| 30 | `$52` | cellar, at (`$60`,`$9D`) | kill the Patra: the north shutter opens | N shutter | 1 | Patra `$47`; the only other way out is the stairs at (`$D0`,`$8D`) |
| 31 | `$42` | S | Ganon (see "Monsters and boss"): sword hits while he is invisible, then one silver arrow; take the Triforce of Power | N shutter | 1 | dark until the scene lights it |
| 32 | `$32` | S | kill the two fires at (`$70`,`$9D`) and (`$80`,`$9D`) (one sword stroke each from the square below, facing up), walk up the middle (X = `$78`) to Y = `$95`; or walk straight up between them without killing them, for one fire touch (trace, both) | - | 1 | the game ends |

- Key balance: 3 doors on the route (`$14` E at step 5, `$16` N at step 7, `$63` W at step 11), 1 key on it (`$61`, step 13, after the last door). With the magic key nothing is spent. An opened door stays open from both sides. `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], `Door_Update` [[asm](../asm/bank5/update-doors.asm#L60) · [c](../c/bank5/update-doors.c#L48)]
- Variant with 2 keys (same length, needs the ladder): from `$66` go north instead of west, cross the water row of `$56`, clear it (2 Zols, 2 Like-Likes) and take the key at (`$80`,`$90`), bomb its west wall from (`$30`,`$8D`), and enter `$55` from the east. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)], `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L91)]
- Variant without the ladder (2 more rooms): `$66` -> `$65` (west door) -> `$64` (north door) -> `$54`; there go round the blocks to (`$C0`,`$8D`), face right, bomb the east wall and enter `$55` from the west. [`Bomb_WallHotspotsX`](../asm/bank7/bomb.asm#L60), `Link_PlaceWeaponAhead` [[asm](../asm/bank1/bomb-candle-wield.asm#L154) · [c](../c/bank1/bomb-candle-wield.c#L109)]
- With no key and no magic key (ladder needed, 42 entries, 7 bombs): take the key of `$56` as above for `$14` E; from `$16` go `$26` -> `$27` (bomb `$26` E) -> `$37` (bomb `$27` S) -> `$47` (key in the open) -> `$57` (clear it, key inside the water ring) and back to `$16`; those two keys open `$16` N and `$63` W. Without the ladder the same search finds no route with 0 keys. [`InvKeys`](../asm/Variables.inc#L584), `Door_TouchBombable` [[asm](../asm/bank5/touch-door.asm#L108) · [c](../c/bank5/touch-door.c#L79)]
- Variant for steps 23-25 with the magic key or 2 spare keys, and the ladder: in `$51` kill the 6 Like-Likes (its west shutter opens), then `$50` -> north key door -> `$40` -> north key door -> `$30`; same length, one bomb less, a water maze in `$40`. `Secret_Trigger1AllDead` [[asm](../asm/bank5/underworld-secrets.asm#L152) · [c](../c/bank5/underworld-secrets.c#L129)], `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)]
- Order matters, silver arrow: steps 15-19 must come before step 31; room `$42` cannot be left without it. `Ganon_CheckCollisions@CheckArrowCollision` [[asm](../asm/bank4/ganon-draw-collisions.asm#L427) · [c](../c/bank4/ganon-draw-collisions.c#L231)]
- Order matters, bombs: from `$41` on there is no way back south (the south shutters of `$41`, `$31`, `$21` and `$01` have no trigger). Have 2 bombs when leaving `$61` north, for `$31` W and `$04` W. (trace) The shutters of `$41`, `$31` and `$21` stayed shut on entry, with the room cleared, and for a Link who came into `$21` from the north. `Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](../c/bank5/shutters-door-flags.c#L48)], `Door_TouchShutter` [[asm](../asm/bank5/touch-door.asm#L126) · [c](../c/bank5/touch-door.c#L93)]
- A Link in `$31` without a bomb is not lost while he has a key (trace, with 0 bombs and the key of `$61`): north to `$21`, north to `$11`, kill its two blue Lanmolas (4 bombs appear at (`$80`,`$90`) and the south shutter opens), back to `$21`, bomb its east wall, in `$22` open the east key door, take the 4 bombs lying in `$23`, bomb its east wall, `$24` north to `$14`, then the route again from step 5 through the doors and walls already open: `$15`, `$16`, `$06`, `$05` (full of Wizzrobes again: clear it and push its block again), tunnel `$70`, `$63`, `$62`, `$61`, `$51`, `$41`, `$31`: 18 room entries, two fights, and he stands in `$31` with 6 bombs. A Link without a bomb in `$04` can reach `$31` by its stairs (clear the room, push the block) and room `$30` (from the level data; not walked). Without a key the loop ends in `$22`, whose other doors are key doors. `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L91)], `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]
- Bombs with the red ring detour: 8 walls inside the level (`$65` N, `$26` E, `$27` N, `$17` N, `$06` W, `$20` N, `$31` W, `$04` W) and the bag holds 8, less the one for the overworld rock wall. (trace) With 8 bombs on entering `$76` Link places his last in `$04`; with 7 he stands in `$04` with none. Two pickups mend it, each walked with 7 bombs on entry: kill the Patra of `$16` and take its 4 bombs on the second visit, after the detour (3 -> 7, 3 left at the end; works from 4 bombs on entry); or from `$14` go south to `$24`, bomb its west wall, take the 4 bombs lying in `$23` and come back (6 -> 5 -> 8, 1 left at the end; works from 5 bombs on entry; 4 more room entries, no fight). `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)], [`InvMaxBombs`](../asm/Variables.inc#L607)
- Order matters, blocks: a block moves only once per room entry and only in a cleared room, and a tunnel's stairs in rooms `$55`, `$61`, `$20`, `$03` (and `$07`, `$04`) are closed in by blocks until the left one is pushed up or down. Pushing it sideways leaves the stairs closed; leave and re-enter the room to try again. (trace, room `$03`) Pushed up from (`$60`,`$9D`) or down from (`$60`,`$7D`) the block leaves a gap and the stairs can be reached; pushed right from (`$50`,`$8D`) it stops at (`$70`,`$90`), still in the way. `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)], `PushBlock_State1Moving` [[asm](../asm/bank4/push-block.asm#L165) · [c](../c/bank4/push-block.c#L130)]
- Room `$20` is entered twice; its kills are banked when Link leaves it and the room is still among the last six rooms entered when he comes back, so clearing it on either visit is enough. (trace) Cleared on the first visit it was empty on the second and the block moved at once; left alone on the first visit it was full on the second and the block waited for the kills. [`LevelKillCounts`](../asm/Variables.inc#L480), `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]
- After a death: CONTINUE puts Link back in room `$76` with 3 hearts; the level is not reloaded, so opened doors, bombed walls, taken items and the silver arrow are kept and dead Patras stay dead, but the room history is cleared: cleared rooms of other monsters refill and every block is back. The Lanmolas of `$55` follow the rule under "Monsters and boss": `LevelKillCounts` is kept, so a head banked before the death stays banked and the room stays empty (code; not walked after a death). From `$76` the way to Ganon is steps 1-13 (leaving `$61` by its north door) and 22-31. [`Mode8Continue_Update_Full@HandleActivated`](../asm/bank5/mode8-continue-mode10-stairs.asm#L143), [`Mode8Continue_ChoiceModes`](../asm/bank5/mode8-continue-mode10-stairs.asm#L49), [`Link_BeHarmed@HandleDied`](../asm/bank1/link-collision-harm.asm#L254), `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]
- Wallmasters: none in this level, so nothing carries Link back to the start. [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)

# Optional detours

- **Red ring** (from `$16`, step 7): `$16` S -> `$26` -> bomb E -> `$27` -> bomb N -> `$17` -> bomb N -> `$07` -> clear, push the block, stairs -> cellar `$00` -> back the same way to `$16`. 10 room entries, 3 bombs, no key; one forced fight (`$07`: 3 Blue + 2 Red Wizzrobes, 3 Bubbles). Worth a quarter of all later damage, Ganon's included. (trace) Walked as written: bombs from (`$D0`,`$8D`) in `$26` and from (`$78`,`$5D`) in `$27` and `$17`; the Patra of `$27` and the monsters of `$26` and `$17` left alive; the three walls open on the way back. With this detour the level needs 8 bombs: see "Route", bombs. `Item_TakeClass2Grade` [[asm](../asm/bank1/take-item.asm#L536) · [c](../c/bank1/take-item.c#L344)], `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- **Map** (room `$27`): on the red ring detour; kill its Patra (`$48`) and take it at (`$80`,`$90`). Alone from `$16`: 4 entries, 1 bomb. [`InvMap9`](../asm/Variables.inc#L577)
- **Compass** (room `$35`): from `$15` bomb the south wall, cross the middle strip of `$25` (two full-height rows of blocks cut that room into three strips; the north and south walls open into the middle one), bomb its south wall, clear `$35` (3 Blue + 2 Red Wizzrobes). 4 entries, 2 bombs. It only marks room `$32`. [`InvCompass9`](../asm/Variables.inc#L576)
- **Key of `$47`** (in the open) and **key of `$57`** (clear the room, ladder): from `$16` go `$26` -> `$27` (bomb `$26` E) -> `$37` (bomb `$27` S; 6 Vires, statues that shoot) -> `$47` -> `$57`. 8 entries and 2 bombs for `$47` and back, 2 more entries for `$57`. Needed only by a Link who came with fewer than 2 keys. `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)]
- **Bomb pickups**: `$16` on the route (kill the Patra); `$37` and `$25` on the detours above; `$23` in the open but behind `$24`'s west wall (trace: `$14` S -> `$24` -> bomb W from (`$20`,`$8D`) -> `$23`, the bombs at (`$D0`,`$60`) up the east lane -> back; 4 room entries, 1 bomb spent, no kill needed among the 5 Vires of `$24` and the 8 Gels of `$23`, no ladder needed); `$11` behind the one-way column north of `$31` (trace). `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)]
- **Hints**: the men in `$02` ("EYES OF SKULL HAS A SECRET."), `$43` ("PATRA HAS THE MAP.", behind `$53`'s north wall) and `$06` (on the route) only talk; texts are in [`person-text.md`](person-text.md). [`Person_TextSelectorsLevel9`](../asm/bank1/underworld-person-init.asm#L162)
- The other tunnel, `$72` (`$71` <-> `$74`), joins a room below `$61` to a room behind the key doors of `$63` and `$73`; it leads to nothing the route needs. `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](../c/bank5/cave-cellar-exits.c#L40)]
- This level has no bomb-capacity man and no money or life-or-money room. `Person_UpdateUnderworld_Full` [[asm](../asm/bank1/underworld-person-update.asm#L44) · [c](../c/bank1/underworld-person-update.c#L36)]

# Hazards and rules that matter here

- **The man of `$66`**: type `$4B` says "ONES WHO DOES NOT HAVE TRIFORCE CAN'T GO IN." unless all eight pieces are held; then he is removed during the room's setup and the shutters open, on every entry. His two fires stay and burn for half a heart. (trace) With all eight the room held only the two fires and both shutters were open when Link could first move; with seven the man stood there, both shutters stayed shut and Link could not walk above Y = `$8D`. `Person_InitUnderworldLevel9` [[asm](../asm/bank1/underworld-person-init.asm#L172) · [c](../c/bank1/underworld-person-init.c#L110)], [enemies.md](enemies.md) "Standing fire"
- **The other men** (`$06`, `$02`, `$43`) only talk: Link is halted until the text is typed (6 frames per character) and cannot walk above Y = `$8D` in their rooms. Hitting one does not kill him; it turns on fireballs from beside the fires until Link leaves the room. (trace, Nov 17, room `$06`) Link was halted 134 frames from his second frame in the room; struck with the sword the man stayed and two fireballs appeared. `Person_UpdateUnderworld_Full` [[asm](../asm/bank1/underworld-person-update.asm#L44) · [c](../c/bank1/underworld-person-update.c#L36)], `Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](../c/bank1/underworld-person-update.c#L76)], `Person_BlockLinkMovingUp` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L289) · [c](../c/bank1/modeb-cave-save-sprites.c#L189)]
- **Shutters with a trigger**: `$11`, `$12`, `$50`, `$51`, `$52`, `$32` open when the room is cleared; `$42` when the Triforce of Power is held; `$66` by the man. An opened shutter is not saved and closes behind Link when he enters through it. `Secret_Trigger1AllDead` [[asm](../asm/bank5/underworld-secrets.asm#L152) · [c](../c/bank5/underworld-secrets.c#L129)], `Secret_Trigger3PowerTriforce` [[asm](../asm/bank5/underworld-secrets.asm#L255) · [c](../c/bank5/underworld-secrets.c#L215)], [`Room_EnterCommon@Method2`](../asm/bank5/enter-room.asm#L211)
- **Shutters without a trigger** (one-way doors): the south sides of `$01`, `$21`, `$31` and `$41`. The rooms below them have an open doorway on that side, so Link passes northward (the side he enters by is opened for him and closes behind him) and never southward. `$11` S, `$12` N and `$66` N and W are also shutters seen from inside only, but have a trigger. `Door_SetEnteringDoorwayOpened` [[asm](../asm/bank5/mode7-scroll-init.asm#L368) · [c](../c/bank5/mode7-scroll-init.c#L276)], `Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](../c/bank5/shutters-door-flags.c#L48)]
- **Bombable walls** look like plain walls. The bomb itself must lie less than `$18` pixels on both axes from the wall's hotspot: N (`$78`,`$5D`), S (`$78`,`$BD`), W (`$20`,`$8D`), E (`$D0`,`$8D`); a bomb appears `$10` pixels ahead of Link. The test is made once, when the blast ends; the wall is passable 8 frames later and stays open from both sides. `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L91)], [`Bomb_WallHotspotsX`](../asm/bank7/bomb.asm#L60), `Door_Update` [[asm](../asm/bank5/update-doors.asm#L60) · [c](../c/bank5/update-doors.c#L48)]
- **Keyless pass** (with 0 keys and no magic key; see [mechanics.md](mechanics.md) "Keys and the magic key"): a closed key door can be walked through while another door's command runs. (trace, two real entries) In `$50`, killing the last Zol beside the N key door while holding Up: the E shutter's command starts 18 frames after the blow, Link passes 5 frames later and is in `$40` with 0 keys. In `$26`, with both keys spent on `$26` W and `$16` N, a bomb set at the E wall from (`$B0`,`$9D`) and Down held toward the S key door 88 pixels away: the wall's command starts 71 frames after B, Link passes on the next frame and is in `$36` with 0 keys. `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], `Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](../c/bank5/shutters-door-flags.c#L48)], `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L91)]
- **Push blocks**: 11 rooms have one, on the first block of the floor row at Y = `$90`: X = `$60` in layouts `$1A` and `$0A`, X = `$C0` in `$10`. Link must be in line with it, at most `$10` pixels away, holding only the direction toward it for `$10` frames, in a cleared room. In `$05`, `$10`, `$30` the push makes stairs appear at (`$D0`,`$60`); in the layout `$1A` rooms it opens the ring of blocks round the stairs. The block of `$37` has no effect. `PushBlock_FindAndCreate` [[asm](../asm/bank5/uw-floor-push-block.asm#L234) · [c](../c/bank5/uw-floor-push-block.c#L132)], `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)], `Secret_Trigger5BlockStairs` [[asm](../asm/bank5/underworld-secrets.asm#L226) · [c](../c/bank5/underworld-secrets.c#L198)]
- **Stairs and tunnels**: stairs take Link when he stands on them on a grid point. A tunnel cellar has two ladders; Link enters at X = `$30` when he comes from the cellar's left-exit room, else at X = `$C0`, and leaves by walking up a ladder: left of X = `$80` to the left-exit room, else to the right-exit room. Bombs open no wall in a cellar. (trace) Link arrives on top of the ladder at Y = `$5D`, walks down it to the floor at Y = `$BD`, along the floor and up the other ladder; all five tunnels of the route behaved so, `$75` in both directions. `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], `Mode9Cellar_Init_Sub8_EnterCellar` [[asm](../asm/bank5/cave-cellar-enter.asm#L276) · [c](../c/bank5/cave-cellar-enter.c#L311)], `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](../c/bank5/cave-cellar-exits.c#L40)]
- **The six tunnels** (left exit <-> right exit): `$60`: `$14` <-> `$55`; `$70`: `$63` <-> `$05`; `$72`: `$71` <-> `$74`; `$75`: `$20` <-> `$61`; `$67`: `$30` <-> `$04`; `$77`: `$52` <-> `$03`. Link comes out at (`$60`,`$9D`), except (`$A0`,`$9D`) from `$70` and (`$C0`,`$6D`) from `$67`; in the layout `$1A` rooms that spot is right under the push block. (trace) Where that leaves him: in `$14` inside the spiral of blocks, which leads out to every door; in `$63` and `$52` on open floor; in `$20`, `$61`, `$07` outside the ring, under its block; in `$04` outside the ring at its north-east; in `$10` (from cellar `$4F`) inside the C of blocks, open to the west. So a room's stairs are never needed to leave it after arriving by them, and the ring matters only for going down. `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](../c/bank5/cave-cellar-exits.c#L40)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)
- **Water and the ladder**: the ladder bridges one square of water in the direction Link faces. Route: `$65` (one row to cross). Elsewhere: `$56` and `$33` (two rows), `$15`, `$34`, `$50`, `$57` (a ring round the middle: the doors are joined by the outer lane without it), `$01` (one column), `$23`, `$24`, `$40` (mazes). (trace, on the rooms' tile maps) `$24`: its north, south and west doors are joined on foot. `$23`: its north, west and east doors and the bombs in the top right corner are joined by the outer lanes on foot; its south door opens into the middle, which water two squares wide cuts off from the rest, ladder or not. `$15`: a Link who comes in by the west door holding Right lays the ladder at once and walks into the ring. See [items.md](items.md) "Ladder". [`Link_EndMoveAndAnimate@SetUpLadder`](../asm/bank7/link-animate-ladder.asm#L246), `Ladder_CheckAndDraw` [[asm](../asm/bank5/ladder.asm#L44) · [c](../c/bank5/ladder.c#L40)]
- **Dark rooms** (`$01`, `$13`, `$15`, `$24`, `$33`, `$41`, `$42`, `$50`, `$57`, `$65`): only the palette is dark; everything behaves as in a lit room. A candle's or the book's standing fire lights the room until Link leaves it. `Room_IsDark_Bank5` [[asm](../asm/bank5/door-flags-dark-room.asm#L124) · [c](../c/bank5/door-flags-dark-room.c#L72)], `Candle_UpdateRoomLight` [[asm](../asm/bank4/shoot-helpers-candle.asm#L132) · [c](../c/bank4/shoot-helpers-candle.c#L98)]
- **Traps** (`$04`, `$30`, `$41`): four, starting at (`$20`,`$5D`), (`$20`,`$BD`), (`$D0`,`$5D`), (`$D0`,`$BD`). One charges when Link is within `$0E` pixels of its row or column, at up to 1.75 pixels per frame toward the room's middle, and creeps back at 0.5; it senses nothing until it is home again. The top and bottom floor rows and the columns of the west and east doorways (X = `$20`, `$D0`) are trap lines; in `$30` the stairs appear on the home square of the top right Trap. (trace) Coming into `$41` by the south door Link stands on the bottom row and both bottom Traps charge at him; coming into `$30` by the east wall both right-hand Traps charge along the wall. In `$04` the ring of blocks leaves only the top and bottom rows to get from the arrival spot to the west wall. `Trap_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L189) · [c](../c/bank1/trap-rupee-stash.c#L115)], [`Trap_StartXs`](../asm/bank1/trap-rupee-stash.asm#L112), [`Trap_StartYs`](../asm/bank1/trap-rupee-stash.asm#L117)
- **Statues**: only layout `$23` (rooms `$37`, `$53`) shoots fireballs; the statues of `$76`, `$32` and `$42` do nothing. [`Statue_RoomLayoutIds`](../asm/bank4/statues.asm#L45), `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)]
- **Boss roar**: rooms `$41`, `$43` and `$52` repeat the roar sample until Ganon's room is flagged cleared. `Sample_SetBossRoarUW` [[asm](../asm/bank5/boss-sound-door-face.asm#L42) · [c](../c/bank5/boss-sound-door-face.c#L31)]
- **Not in this level**: Wallmasters, false walls, a hungry Goriya, a heart container, a Triforce piece. [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)

# Second quest

In Q2 the game loads a different level block for level 9 ([`levelblock-uw-7to9-q2.md`](levelblock-uw-7to9-q2.md), rows with `lvl` = `9`)
and patches the level info (start room `$74`, boss room `$17`, five cellars; [`levelinfo.md`](levelinfo.md) "Level 9, Q2"); its
overworld entrance is the rock wall of room `$00`, whose secret works in Q2 only. This document covers the Q1
level only.

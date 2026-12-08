# Level 8: the magic key, the book and the four-headed Gleeok

Level 8 lies under a tree in overworld room `$6D` that fire burns away. It holds two major items, both in
treasure cellars behind a push block: the book (cellar `$6F` under room `$7C`) and the magic key (cellar `$0F`
under room `$1F`), plus a heart container and the eighth Triforce piece. The boss is a Gleeok with four heads
in room `$3C`, which only the sword hurts. Link must bring a candle to open the entrance, bombs for three
walls, and the bow with arrows and rupees for the Gohma that guards the magic key; no key has to be brought.
What sets it apart: almost every room is a fight against Darknuts, Pols Voices, Gibdos or a Manhandla, the
boss can only be reached through a tunnel cellar, and from the magic key on no door in the game costs a key.

> **Walked in the running game on Nov 13** (marked `(trace)`). Each walk was one continuous game from the entry spot
> of room `$7E` to the overworld: the whole `# Route` table with no key carried in (book, magic key, heart container,
> Triforce piece); the same without the book (steps 0 and 9-25); and the short route without the book and the magic
> key (steps 0, 9-12, 21-25), with 3 keys and with none. Doors were opened with keys from the inventory, walls with
> bombs, blocks were pushed, and stairs, ladders and items were taken by walking. Link was set on his spot inside a
> room by position and kept alive, and ordinary monsters were removed through their death sparkle: the walks prove
> doors, secrets, paths and counts, not fights. Three fights were real: the Gleeok (sword), the Gohma of `$1E`
> (arrows) and the Manhandla of `$7D` (sword). Also walked: the keys of `$5D`, `$4C` and `$4B`, and the way into the
> boss room through `$3B`. Not walked: `$5F`, `$4D` and `$3D`, `$0E`, `$1D` and `$2D`.
>
> **Walked again on Nov 17** (marked `(trace, Nov 17)`), this time with the monsters alive and Link's hearts real
> wherever a number of hearts is given: the entrance tree, the rooms of the short route with 13 heart containers and
> the magic sword, the Darknut rooms fought, the kills a room keeps, the key door of `$5E`, the tunnel's two
> ladders, the Pols Voices of `$4C` and the Gleeok.

Contents (generated; `L` = line in this file):

<!-- toc -->
- L42 At a glance
- L83 What Link must bring
- L99 What Link gets here
- L156 Map
- L191 Rooms
- L228 Floor plans
- L430 Monsters and boss
- L476 Route
- L537 Optional detours
- L552 Hazards and rules that matter here
- L574 Second quest
<!-- /toc -->

# At a glance

<!-- generated:facts -->
| Field | Value | Read by |
| --- | --- | --- |
| Internal level number | 8 | [`CurLevel`](../asm/Variables.inc#L12) |
| Number shown on screen | LEVEL-8 | [`LevelInfo_LevelNumber`](../asm/Variables.inc#L725) |
| Overworld entrance room (Q1) | $6D (tile object: $64 tree at $A0,$60); not in Q1, the secret works in Q2 only: $6C (tile object: $64 tree at $50,$60) | `Warp_HandleOW` [[asm](../asm/bank5/warps-stairs-caves.asm#L178) · [c](../c/bank5/warps-stairs-caves.c#L127)], [`Flute_SecretRoomIdsOW`](../asm/bank7/flute.asm#L36) |
| Start room | $7E | [`LevelInfo_StartRoomId`](../asm/Variables.inc#L722) |
| Triforce room | $2C (room item: Triforce piece ($1B)); the field places the compass marker | [`LevelInfo_TriforceRoomId`](../asm/Variables.inc#L723), `StatusBar_UpdateTriforceMarker` [[asm](../asm/bank7/next-room-room-flags.asm#L51) · [c](../c/bank7/next-room-room-flags.c#L26)] |
| Boss room | $3C (1 x Gleeok ($45)) | [`LevelInfo_BossRoomId`](../asm/Variables.inc#L728), `Sample_SetBossRoarUW` [[asm](../asm/bank5/boss-sound-door-face.asm#L42) · [c](../c/bank5/boss-sound-door-face.c#L31)] |
| Cellars | $2F, $0F, $6F | [`LevelInfo_CellarRoomIdArray`](../asm/Variables.inc#L726), `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)] |
| Rooms | 25: 24 on the submenu map, 1 the map does not show ($2D) | [`LevelInfo_SubmenuMapMask`](../asm/Variables.inc#L729) |
| Monster counts (index = level block C bits 7-6) | 3, 5, 6, 8 | [`LevelInfo_FoeCounts`](../asm/Variables.inc#L716) |
| Key doors (room and side that has it) | 8 ($1E S, $2E N, $3E S, $4E N, $4D E, $4E W, $5E E, $5F W) | [`Door_Touch_JumpTable`](../asm/bank5/touch-door.asm#L62) |
| Bombable walls (room and side that has it) | 12 ($1D E, $1E W, $2D E, $2E W, $2E S, $3E N, $3B E, $3C W, $3C S, $4C N, $5E S, $6E N) | [`Door_Touch_JumpTable`](../asm/bank5/touch-door.asm#L62) |
| Shutters (room and side that has it) | 12 ($0E S, $1E N, $1E E, $3C N, $4D N, $3E E, $3F W, $4B E, $4C W, $5E N, $5E W, $7D W) | [`Door_Touch_JumpTable`](../asm/bank5/touch-door.asm#L62) |
| False walls (room and side that has it) | 0 | [`Door_Touch_JumpTable`](../asm/bank5/touch-door.asm#L62) |
| Doorways whose two sides differ | $1E E shutter / $1F open, $2C S open / $3C shutter, $3D S open / $4D shutter, $4E S open / $5E shutter, $5D E open / $5E shutter, $7C E open / $7D shutter | `Door_FindTypeByDirBit` [[asm](../asm/bank5/fill-walls.asm#L55) · [c](../c/bank5/fill-walls.c#L62)] |
| Doors on sides with no room of the level | $7E S open | `Room_CalcNext` [[asm](../asm/bank7/next-room-room-flags.asm#L72) · [c](../c/bank7/next-room-room-flags.c#L42)] |
| Push blocks | 2 ($1F, $7C) | `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)] |
| Dark rooms | 4 ($4B, $5D, $5F, $7F) | `Room_IsDark_Bank5` [[asm](../asm/bank5/door-flags-dark-room.asm#L124) · [c](../c/bank5/door-flags-dark-room.c#L72)] |
| Keys (room item) | 6 ($4B, $4C, $5C, $5D, $5E, $7F) | `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)] |
| Other room items | bomb ($00): $0E, $1D, $3F; magic key ($0B): $0F (cellar); 5 rupees ($0F): $4E, $6E, $7D; book ($11): $6F (cellar); compass ($16): $5F; map ($17): $2E; heart container ($1A): $3C; Triforce piece ($1B): $2C | `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)] |

Room by room data: [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md) (rows with `lvl` = `8` or `c8`).
<!-- /generated:facts -->

- Entrance, Q1: overworld room `$6D`. Its layout is a wood with a one-square path along the row at Y = `$5D`; the square at X = `$A0` of that path is the tree tile object (type `$64`, at `$A0`,`$60`), listed in [docs/levelblock-ow.md](levelblock-ow.md) (row `$6D`, `qs` = Q1) and drawn in [docs/room-layouts.md](room-layouts.md) (overworld layout `$68`, square `$28`). The path is open at the W edge and joins openings on the N and E edges. `Tree_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L249) · [c](../c/bank4/rock-wall-tree-secrets.c#L153)]
- Opening it: a standing fire must burn out on the tree (its last frames, midpoints less than `$10` pixels apart on both axes). A candle fire comes to rest `$20` pixels ahead of Link, so Link stands on the path at X = `$80` facing right (or X = `$C0` facing left) and uses the candle; the stairs appear about 94 frames later. The blue candle gives one fire per room entry. [items.md](items.md) "Candle (blue, red)". `Candle_Wield` [[asm](../asm/bank1/bomb-candle-wield.asm#L220) · [c](../c/bank1/bomb-candle-wield.c#L165)], `Fire_Update` [[asm](../asm/bank7/fire.asm#L44) · [c](../c/bank7/fire.c#L41)], `Tree_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L249) · [c](../c/bank4/rock-wall-tree-secrets.c#L153)]
- (trace, Nov 17) Link written to every X of the path's row (Y = `$5D`): the tree burns from X = `$B8` to `$CF` facing left and from X = `$78` to `$8F` facing right (24 pixels each, every X between), and facing left from the column X = `$C0` at Y = `$50` to `$6F`. The stairs are there 92 frames after the button and room flag `$80` is set. The fire moves for its first 29 frames and stands from frame 30 at Link's X - `$20`; walking into the moving fire costs half a heart (at frame 15 from X = `$C0`), standing still costs nothing, and from frame 40 on Link can hold Left: the tree stops him at X = `$B0`, out of the fire's reach, until the stairs appear. From X = `$C0` he is on the stairs after 23 frames of Left and can move in `$7E` 122 frames later. The red candle makes a second fire while the first is out (two slots); a third use does nothing. `Tree_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L249) · [c](../c/bank4/rock-wall-tree-secrets.c#L153)], `Fire_Update` [[asm](../asm/bank7/fire.asm#L44) · [c](../c/bank7/fire.c#L41)]
- The recorder during the burn loses it: its freeze stops the play update but not the timers, so a fire standing on the tree with timer 2 or more runs out during the freeze without its last-frame test (trace: the tune played on fire frames 32 to 92: no stairs). [`Nmi_Isr@UpdateTimers`](../asm/bank7/run-game-nmi.asm#L239), `Tree_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L249) · [c](../c/bank4/rock-wall-tree-secrets.c#L153)], [`Fire_Update@StandingFire`](../asm/bank7/fire.asm#L75)
- The burned tree is saved (overworld room flag `$80`): the stairs are there on every later visit, also after a death or a reset. The tree in room `$6C` is the Q2 entrance and does nothing in Q1. `Secret_IsForOtherQuest` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L331) · [c](../c/bank4/rock-wall-tree-secrets.c#L220)], `Warp_HandleOW` [[asm](../asm/bank5/warps-stairs-caves.asm#L178) · [c](../c/bank5/warps-stairs-caves.c#L127)]
- Entry: Link starts in room `$7E` at X = `$78`, Y = `$DD` (just inside the S door) facing up; the room has no monsters and open doors on all four sides. [`LevelInfo_StartY`](../asm/Variables.inc#L717), `Mode3Unfurl_Init_Sub8_LayOutRoomPlaceLink` [[asm](../asm/bank5/mode3-mode6-init.asm#L129) · [c](../c/bank5/mode3-mode6-init.c#L143)]
- Walking out: the S door of `$7E` has no room behind it; going through it loads the overworld, and Link appears in room `$6D` at `$60`,`$5D`, on the path four squares W of the stairs. `Room_CalcNextRoomForDoor` [[asm](../asm/bank5/next-room-calc.asm#L76) · [c](../c/bank5/next-room-calc.c#L38)], `Mode_LeaveLevelToOW` [[asm](../asm/bank5/next-room-calc.asm#L107) · [c](../c/bank5/next-room-calc.c#L63)]
- End of the level: taking the Triforce piece in `$2C` starts mode `$12` (hearts refilled to full), then the overworld is loaded and Link stands at the same spot in `$6D`. [items.md](items.md) "Triforce pieces and the Triforce of Power". `Mode12EndLevel_Init` [[asm](../asm/bank5/mode12-lay-out-room.asm#L56) · [c](../c/bank5/mode12-lay-out-room.c#L62)], `Mode12EndLevel_Update_Sub4LeaveLevel` [[asm](../asm/bank5/mode12-lay-out-room.asm#L156) · [c](../c/bank5/mode12-lay-out-room.c#L196)]
- (trace, Nov 13) Link is first movable in `$7E` at Y = `$CD`. Out by the S door: 12 frames of Down start the room change and he can move in `$6D` at `$60`,`$5D` 184 frames after the first of them. The level's end: 42 frames of Up from the S doorway of `$2C` take the piece (`InvTriforce` `$7F` -> `$FF`); with 10.5 hearts to refill mode `$12` lasted 881 frames, and Link could move in `$6D` at `$60`,`$5D` 1,091 frames after he started to walk. `Mode_LeaveLevelToOW` [[asm](../asm/bank5/next-room-calc.asm#L107) · [c](../c/bank5/next-room-calc.c#L63)], `Mode12EndLevel_StartFillingHearts` [[asm](../asm/bank5/mode12-lay-out-room.asm#L118) · [c](../c/bank5/mode12-lay-out-room.c#L137)], [`InvTriforce`](../asm/Variables.inc#L597)
- What stays when Link leaves the level and comes back: unlocked key doors and bombed walls (room flag bits 0-3, set on both sides), taken room items (bit `$10`), and dead Manhandlas, Gohmas and the Gleeok (non-recurring types). [mechanics.md](mechanics.md) "Room flags and saved state". `RoomFlags_SetDoorOpened` [[asm](../asm/bank5/shutters-door-flags.asm#L41) · [c](../c/bank5/shutters-door-flags.c#L20)], `RoomFlags_SetItemTaken` [[asm](../asm/bank1/take-item.asm#L140) · [c](../c/bank1/take-item.c#L77)], `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]
- What resets: every load of the level zeroes the per-room kill counts and the room history, so rooms of ordinary monsters are full again; shutters are closed on every room entry; a push block is back in its place on every room entry. [mechanics.md](mechanics.md) "Monster spawning, edge spawns and respawn (room history)". `Mode2Load_Init` [[asm](../asm/bank7/init-mode-dispatch.asm#L147) · [c](../c/bank7/init-mode-dispatch.c#L109)], `Door_Update` [[asm](../asm/bank5/update-doors.asm#L60) · [c](../c/bank5/update-doors.c#L48)], `PushBlock_FindAndCreate` [[asm](../asm/bank5/uw-floor-push-block.asm#L234) · [c](../c/bank5/uw-floor-push-block.c#L132)]
- Inside one visit a cleared room stays empty while its id is in the room history, a ring of six ids (cellars count). A room is added on entry only when it is not in the ring, and each addition overwrites the oldest one; being in a room again does not renew its place. So a room refills after six additions, not after six rooms: (trace) `$5E` was cleared, then `$4E` and `$3E` were added; Link went back S through `$5E` and `$6E` to `$7E`, E into `$7F` (added), back, W into `$7D` (added, over `$7E`), back into `$7E` (added again, over `$6E`), N into `$6E` (added again, over `$5E`): `$5E` came up with its five Darknuts although only four other rooms had been entered since he left it. [`RoomHistory`](../asm/Variables.inc#L533), `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)], `Room_RunEntryTasks` [[asm](../asm/bank7/init-mode5-play.asm#L169) · [c](../c/bank7/init-mode5-play.c#L105)]

# What Link must bring

Proved from the rooms table and the door, secret and monster code; the route is in `# Route`.

- **Candle** (blue is enough), on the overworld only: without a fire the tree in `$6D` stays a tree, unless it was burned on an earlier visit. Inside the level nothing needs it (see the dark rooms below). `Tree_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L249) · [c](../c/bank4/rock-wall-tree-secrets.c#L153)], [`InvCandle`](../asm/Variables.inc#L562)
- **Bombs: 3 at least.** The route crosses three bombable walls: `$6E` N (into `$5E`), `$3E` N (into `$2E`) and `$4C` N (into the boss room `$3C`). None can be avoided: `$6E` N is the only way out of the five southern rooms, the magic key's corner is reached only through `$3E` N or other bombable walls, and the boss room's other entry (`$3B` E) is a bombable wall too. A full bag (8, 12 or 16) is better: a blast is also the fastest weapon against Darknuts and Manhandla. [items.md](items.md) "Bombs". `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L93)], [`InvBombs`](../asm/Variables.inc#L558), [`InvMaxBombs`](../asm/Variables.inc#L607)
- **Bow, any arrow, and rupees** (1 per shot; 3 hits with wooden arrows, 2 with silver): the Gohma in `$1E` takes damage from nothing else, and the shutter to `$1F` (the magic key) opens only when it is dead. Bring 20 rupees or more to allow for misses and for shooting Pols Voices. Without the bow the rest of the level, boss and Triforce included, can still be done, but not the magic key. [items.md](items.md) "Arrows and Bow (wooden, silver)". `Arrow_Wield` [[asm](../asm/bank5/wield-items.asm#L187) · [c](../c/bank5/wield-items.c#L129)], `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](../c/bank4/gohma.c#L195)], [`InvBow`](../asm/Variables.inc#L560), [`InvRupees`](../asm/Variables.inc#L583)
- **Sword: any grade is accepted by the code**, but the Gleeok takes `$1C0` damage from the sword class only: 28 wooden, 14 white or 9 magic sword hits; a blue Darknut takes 8, 4 or 2 hits from the side or behind. The white sword is the practical minimum. [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182), `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)], `Darknut_Init` [[asm](../asm/bank4/darknut-gibdo.asm#L44) · [c](../c/bank4/darknut-gibdo.c#L29)]
- **Ladder: only for the key in `$7F`** (one water square at X = `$40` on the row Link walks, Y = `$8D`), which the main route takes as its second key. The alternatives under `# Route` avoid it. [items.md](items.md) "Ladder". `Link_EndMoveAndAnimate` [[asm](../asm/bank7/link-animate-ladder.asm#L150) · [c](../c/bank7/link-animate-ladder.c#L163)], [`InvLadder`](../asm/Variables.inc#L570)
- **Keys: none.** The route opens two key doors before it has the magic key (`$4E` N and `$2E` N) and picks up two keys first (`$7F`, `$5E`). Keys are one counter for all levels, so each key carried in saves one pickup: with one key in hand the `$7F` detour (two room entries, the ladder) is not needed. [`InvKeys`](../asm/Variables.inc#L584), `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)]
- **Hearts and rings: no test in the code**, but the touch of a blue Darknut, Gibdo, Pols Voice or Gohma costs 2 hearts without a ring, 1 with the blue ring, half with the red ring; a red Darknut, Manhandla, the Gleeok's neck base or flying head and every fireball of type `$56` cost 1 heart. [mechanics.md](mechanics.md) "Hearts, rings and death". [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200), `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- **Not needed:** raft, recorder, food, power bracelet, letter or potion. No room of this level holds a Digdogger, a hungry Goriya, a false wall, a Wallmaster, a Like-Like or a trap (see the rooms table). [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)
- **Magic rod** (from level 6): not needed here; it is what makes the book useful. [`InvRod`](../asm/Variables.inc#L566), [`InvBook`](../asm/Variables.inc#L568)
- **Dark rooms** (`$4B`, `$5D`, `$5F`, `$7F`): the dark flag is read only by the palette fades of a room change and by the fire that lights the room. Monsters, collisions, items and doors work as in a lit room; only the picture is black. A standing fire (candle, or the book's fire) fades the room to light in 4 steps of 10 frames, during which nothing else updates. `Room_IsDark_Bank5` [[asm](../asm/bank5/door-flags-dark-room.asm#L124) · [c](../c/bank5/door-flags-dark-room.c#L72)], `Room_IsDark_Bank4` [[asm](../asm/bank4/shoot-helpers-candle.asm#L184) · [c](../c/bank4/shoot-helpers-candle.c#L169)], `Mode4Enter_Init` [[asm](../asm/bank5/enter-room.asm#L65) · [c](../c/bank5/enter-room.c#L67)], `Candle_State0Begin` [[asm](../asm/bank4/shoot-helpers-candle.asm#L147) · [c](../c/bank4/shoot-helpers-candle.c#L114)]
- (trace, Nov 13) Bombs: each of the three walls opened with one bomb laid from the floor spot before its middle (Link at X = `$78`, Y = `$5D`, facing up) and could be walked through 80 frames after the button; without the magic key only `$6E` N and `$4C` N are crossed, 2 bombs. Keys: the whole route was walked with none carried in (count 1 after `$7F`, 2 after `$5E`, 1 after `$4E` N, 0 after `$2E` N); a key is spent on the first frame of Up at the door spot. Ladder: holding Right from the W doorway of `$7F` Link has the key after 110 frames; without the ladder he stops at X = `$30`. `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L93)], `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], `Link_EndMoveAndAnimate` [[asm](../asm/bank7/link-animate-ladder.asm#L150) · [c](../c/bank7/link-animate-ladder.c#L163)]

# What Link gets here

## Book (item `$11`), cellar `$6F` under room `$7C`

- Where: `$7C` is the dead end W of the start room: `$7E` W, then `$7D` W. The W door of `$7D` is a shutter that opens when its Manhandla is dead. `Secret_Trigger1AllDead` [[asm](../asm/bank5/underworld-secrets.asm#L152) · [c](../c/bank5/underworld-secrets.c#L129)], `Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](../c/bank5/shutters-door-flags.c#L48)]
- In `$7C` the stairs (square X = `$80`, Y = `$90`) lie inside a diamond of eight blocks. The push block is the leftmost block of the middle row, at X = `$60`, Y = `$90`. It does not move until the room's 1 blue Darknut, 2 red Darknuts and 3 Gibdos are dead; the 2 Bubbles cannot die and do not count. `PushBlock_FindAndCreate` [[asm](../asm/bank5/uw-floor-push-block.asm#L234) · [c](../c/bank5/uw-floor-push-block.c#L132)], `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)], `Secret_UpdateRoomAllDead` [[asm](../asm/bank5/underworld-secrets.asm#L124) · [c](../c/bank5/underworld-secrets.c#L108)]
- Push it up or down, never right: stand directly below it (X = `$60`, Y = `$9D`) and hold Up, or directly above it (X = `$60`, Y = `$7D`) and hold Down, for `$10` frames. The block slides one square in the direction pushed and becomes a block tile there. Pushed from the W side it lands on the square between the gap and the stairs and closes the diamond again until the room is re-entered. `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)], `PushBlock_State1Moving` [[asm](../asm/bank4/push-block.asm#L165) · [c](../c/bank4/push-block.c#L130)]
- Then walk through the gap (X = `$60`, Y = `$8D`) two squares E onto the stairs (X = `$80`, Y = `$8D`). The room's secret trigger is 0: the push opens nothing else. `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)]
- Cellar `$6F` (layout in `# Floor plans`, treasure cellar): Link arrives on the left ladder at X = `$30`. Go down it to the bottom passage (Y = `$BD`), E to the second ladder at X = `$B0`, up it to the ledge (Y = `$8D`) and W to the book at X = `$80`. Four blue Keese fly here. Leave by the left ladder: Up at its top (Y < `$40`). Link comes out in `$7C` at `$60`,`$9D`, outside the diamond. `Mode9Cellar_Init_Sub8_EnterCellar` [[asm](../asm/bank5/cave-cellar-enter.asm#L276) · [c](../c/bank5/cave-cellar-enter.c#L311)], `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](../c/bank5/cave-cellar-exits.c#L40)], `Item_TryTakeRoomItem` [[asm](../asm/bank1/take-item.asm#L173) · [c](../c/bank1/take-item.c#L105)]
- **What it changes:** with `InvBook` set, every magic shot of the rod leaves a standing fire where it ends (on the first monster it overlaps or at the room bound), for 79 frames. The fire does `$10` damage to monsters that fire can hurt, lights a dark room, burns Link for half a heart if he walks into it, and burns overworld trees like a candle fire. It needs no candle and does not use up the blue candle's one fire per room. [items.md](items.md) "Magic Rod and Book". `SwordShot_HandleBlocked` [[asm](../asm/bank7/sword-shot-magic-shot.asm#L172) · [c](../c/bank7/sword-shot-magic-shot.c#L109)], [`InvBook`](../asm/Variables.inc#L568)
- The book is never selected or used by itself, and without the rod it does nothing. Nothing in this level or later requires it: no door, secret or monster tests `InvBook`. In this level its fire can light `$7F`, `$5D`, `$5F` and `$4B`; it does not hurt Darknuts, Pols Voices, Manhandla, Gohma or the Gleeok (fire is masked for all of them). `SwordShot_HandleBlocked` [[asm](../asm/bank7/sword-shot-magic-shot.asm#L172) · [c](../c/bank7/sword-shot-magic-shot.c#L109)], `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- (trace, Nov 13) With a monster left, 40 frames of Up from (`$60`, `$9D`) move nothing. In the cleared room the same input has the block at (`$60`, `$80`) after 47 frames (48 for Down from (`$60`, `$7D`), block at (`$60`, `$A0`)), with Link in the gap at (`$60`, `$8D`); 23 frames of Right from there he is on the stairs. In the cellar he starts at (`$30`, `$5D`) and has the book when he reaches X = `$88` on the ledge; he comes out at (`$60`, `$9D`), and the two Bubbles are still in the room. `PushBlock_State1Moving` [[asm](../asm/bank4/push-block.asm#L165) · [c](../c/bank4/push-block.c#L130)], `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](../c/bank5/cave-cellar-exits.c#L40)], `Item_TryTakeRoomItem` [[asm](../asm/bank1/take-item.asm#L173) · [c](../c/bank1/take-item.c#L105)]

## Magic key (item `$0B`), cellar `$0F` under room `$1F`

- Where: `$1F` is the dead end in the NE corner, reached only from `$1E` through its E shutter, which opens when the Gohma of `$1E` is dead (arrows). `Secret_Trigger1AllDead` [[asm](../asm/bank5/underworld-secrets.asm#L152) · [c](../c/bank5/underworld-secrets.c#L129)], `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](../c/bank4/gohma.c#L195)]
- `$1F` has the same floor as `$7C` (layout `$1A`): kill its 2 Pols Voices, 2 blue Darknuts and 2 red Darknuts, push the block at X = `$60`, Y = `$90` up or down, walk onto the stairs at X = `$80`, Y = `$8D`. `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)], `Secret_UpdateRoomAllDead` [[asm](../asm/bank5/underworld-secrets.asm#L124) · [c](../c/bank5/underworld-secrets.c#L108)]
- Cellar `$0F` is the same treasure cellar as `$6F`: left ladder down, bottom passage E, second ladder up, W along the ledge to the key at X = `$80`. Link comes out in `$1F` at `$60`,`$9D`. The W door of `$1F` is an open doorway on this side, so the way back needs nothing. `Mode9Cellar_Init_Sub8_EnterCellar` [[asm](../asm/bank5/cave-cellar-enter.asm#L276) · [c](../c/bank5/cave-cellar-enter.c#L311)], `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](../c/bank5/cave-cellar-exits.c#L40)]
- **What it changes:** a key door (door types 5 and 6) tests, in this order: already open; a door command running; `InvMagicKey` nonzero: the door opens and nothing is spent; only then the key count. So from the pickup on every locked door in the game opens on touch, `InvKeys` is never read or lowered again, and keys found later are worth nothing. [items.md](items.md) "Keys and Magic Key". `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], [`InvMagicKey`](../asm/Variables.inc#L571), [`InvKeys`](../asm/Variables.inc#L584)
- The status bar shows "XA" in place of the key count from then on; the count itself is kept but not drawn. `StatusBar_FormatText` [[asm](../asm/bank1/status-bar-rupees.asm#L148) · [c](../c/bank1/status-bar-rupees.c#L85)]
- A door opened with the magic key is still an ordinary opened door: it takes the 8-frame open command, Link's timer `$20`, and its flag is saved for both rooms. Shutters, bombable walls and walls are not key doors and are not affected. `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], `Door_Update` [[asm](../asm/bank5/update-doors.asm#L60) · [c](../c/bank5/update-doors.c#L48)]
- First use in this level: none on the route (its two key doors are already open). Off the route it opens `$4E` W (to the second Gohma and the old man of `$3D`) and `$5E` E (to the compass in `$5F`). `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)]
- Later: level 9 has 16 key doorways and only 4 keys lying in it; with the magic key none of those keys is needed. See the facts table of [level-9.md](level-9.md). `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)]
- (trace, Nov 13) The whole detour was walked: `$3E` N bombed, `$2E` N unlocked with the Manhandla alive, the Gohma shot, `$1F` cleared, block pushed Up (47 frames), stairs, the key taken at X = `$85` to `$88` on the ledge, out at (`$60`, `$9D`), back W, S, S: `$3E` came up empty (history `$1F`, `$0F`, `$4E`, `$3E`, `$2E`, `$1E`) and its E shutter opened. A block pushed from the W stops at (`$70`, `$90`) and shuts the diamond. `PushBlock_State1Moving` [[asm](../asm/bank4/push-block.asm#L165) · [c](../c/bank4/push-block.c#L130)], `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]
- Without the kill (trace, Nov 13): the block clip ([mechanics.md](mechanics.md) "Grid-point skip: block clip, ladder clip and their run-up") takes Link into the diamond with all six monsters alive and the push block untouched. From rest on (`$A0`, `$9D`), under the E block, the skip ends on (`$A0`, `$8D`) 14 frames later; Left from there walks onto the stairs (25 frames; in another run a monster inside the diamond knocked him off the row first and it took 31). The cellar's exit sets him down outside the diamond at (`$60`, `$9D`) and the W door is open: the magic key then costs no fight in `$1F`. `$7C` has the same floor (not walked there). [`Link_SetInputDir@ReverseDir`](../asm/bank5/link-handle-input.asm#L404), `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)]

## Heart container (item `$1A`), boss room `$3C`

- It is the room item of `$3C`, hidden until no monster is left (secret trigger 7), then shown at X = `$20`, Y = `$C0`: the bottom left floor square. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)], `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)]
- **What it changes:** `HeartValues` + `$11`: one more container and one more full heart; the other hearts are not refilled (the Triforce piece does that one room later). [items.md](items.md) "Hearts, Heart Containers and Fairies". `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)], [`HeartValues`](../asm/Variables.inc#L593)
- The container count is what the sword caves test (5 containers for the white sword, 12 for the magic sword); current health matters only for the sword beam, which needs full hearts. `Cave_State2TalkOrShopOrDoorCharge` [[asm](../asm/bank1/cave-shop.asm#L55) · [c](../c/bank1/cave-shop.c#L47)], `SwordShot_Make` [[asm](../asm/bank7/sword-and-rod.asm#L327) · [c](../c/bank7/sword-and-rod.c#L184)]
- (trace, Nov 13) 12 frames after the last head fell the room was flagged empty and the container appeared at `$20`,`$C0`; the N shutter was open 8 frames later. Walking W along the bottom row (Y = `$BD`) Link took it at X = `$28`: `HeartValues` `$CC` -> `$DD`. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)], [`HeartValues`](../asm/Variables.inc#L593)

## Triforce piece (item `$1B`), room `$2C`

- `$2C` is N of the boss room; the boss room's N shutter opens when the Gleeok is dead. The room has no monsters and its statues do not shoot. The piece lies at X = `$78`, Y = `$90`; walk straight up from the S door (X = `$78`) through the gap in the block ring. `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)], [`Statue_RoomLayoutIds`](../asm/bank4/statues.asm#L45)
- **What it changes:** bit `$80` of `InvTriforce` is set, the level ends (mode `$12`: full heart refill, then the overworld at the entrance in `$6D`). [items.md](items.md) "Triforce pieces and the Triforce of Power". `Item_TakeClass0PerLevel` [[asm](../asm/bank1/take-item.asm#L421) · [c](../c/bank1/take-item.c#L261)], `Mode12EndLevel_StartFillingHearts` [[asm](../asm/bank5/mode12-lay-out-room.asm#L118) · [c](../c/bank5/mode12-lay-out-room.c#L137)], [`InvTriforce`](../asm/Variables.inc#L597)
- Later: the first old man of level 9 lets Link pass only with all eight pieces (`InvTriforce` = `$FF`); the recorder's whirlwind can now set Link down beside this level (it scrolls in from room `$6C` to `$6D`). `Person_InitUnderworldLevel9` [[asm](../asm/bank1/underworld-person-init.asm#L172) · [c](../c/bank1/underworld-person-init.c#L110)], [`Whirlwind_PrevRoomIds`](../asm/bank1/whirlwind.asm#L81)

## Keys (item `$19`): six rooms

- `$7F` (lies in the open; dark, water), `$5E` (appears when its 5 blue Darknuts are dead), `$5D` (lies in the open; dark), `$5C` (appears when its 3 red Darknuts are dead), `$4C` (lies in the open at `$D0`,`$60`, the top right corner), `$4B` (lies in the open; dark). All but the `$4C` key are at the room centre `$80`,`$90`. `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)], `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)]
- **What it changes:** `InvKeys` + 1; a key is spent on the first touch of a closed key door while Link has no magic key. The level has four key doorways (`$3E`/`$4E`, `$1E`/`$2E`, `$4D`/`$4E`, `$5E`/`$5F`); the route needs the first two. `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)], `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)]
- Once the magic key is held the remaining keys are useless: do not walk for the `$4C`, `$4B`, `$5C` or `$5D` keys after it. `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)]
- (trace, Nov 13) `$5E`: the key appeared on the frame the room was flagged empty (18 frames after the last death sparkle began); the N shutter was open 8 frames later, the W shutter 9 after that. `$7F`: 110 frames of Right from the W doorway. `$5D`: 13 squares from the E door spot, down round the blocks to the bottom row and up to the centre from below. `$4C`: 44 squares from the tunnel's exit (out of the ring, W along the top row, down the left column, E along the bottom row, up the right column), then 29 squares back to the N door, against 15 squares straight to the door. `$4B`: 7 squares from the E door spot, taken with the six Darknuts alive. `Item_TryTakeRoomItem` [[asm](../asm/bank1/take-item.asm#L173) · [c](../c/bank1/take-item.c#L105)], `Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](../c/bank5/shutters-door-flags.c#L48)]

## Map (item `$17`) in `$2E`, compass (item `$16`) in `$5F`

- The map appears at the centre of `$2E` when its Manhandla is dead; the route passes through `$2E` twice, so it costs only that fight. The compass lies in the open at the centre of `$5F` (dark, 8 Pols Voices), behind the key door `$5E` E. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)], `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)]
- **What it changes:** the map draws the level's rooms on the status bar; the compass puts a marker on room `$2C` there. Neither changes doors, monsters or room contents. Room `$2D` (the rupee stash) is on neither map. [items.md](items.md) "Map and Compass". `Inv_HasMap` [[asm](../asm/bank5/submenu-map.asm#L153) · [c](../c/bank5/submenu-map.c#L110)], `Inv_HasCompass` [[asm](../asm/bank5/submenu-map.asm#L143) · [c](../c/bank5/submenu-map.c#L99)], `StatusBar_UpdateTriforceMarker` [[asm](../asm/bank7/next-room-room-flags.asm#L51) · [c](../c/bank7/next-room-room-flags.c#L26)]

## Bombs and rupees

- Bomb items (4 bombs each, up to the capacity) appear when all monsters are dead in `$0E` (5 red Darknuts), `$1D` (5 Pols Voices) and `$3F` (1 blue and 2 red Darknuts, 3 Gibdos; on the route). `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)], `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)]
- 5-rupee items appear when all monsters are dead in `$7D` (on the route, the kill is required), `$6E` and `$4E` (both on the route, the kill is optional). Room `$2D` is a rupee stash: ten single rupees on the floor. `Item_Take` [[asm](../asm/bank1/take-item.asm#L259) · [c](../c/bank1/take-item.c#L152)], `RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](../c/bank1/trap-rupee-stash.c#L175)]
- Dropped bombs come only from drop group 2: here red Darknuts and Gibdos. [enemies.md](enemies.md) "Drop tables". `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)]

# Map

<!-- generated:map -->
```
                           [0Ei ]
                             S
                  [1Di ] X [1E  ]S/-[1F  ]
                    |        K
         [2CT ]   [2Dh ] X [2Ei ]
          |/S                X
[3B  ] X [3CBi]   [3D  ]   [3E  ] S [3Fi ]
  |        X       |/S       K
[4Bk ] S [4Ck ]   [4D  ] K [4Ei ]
                    |       |/S
         [5Ck ]---[5Dk ]-/S[5Ek ] K [5Fi ]
                             X
                           [6Ei ]
                             |
         [7C  ]-/S[7Di ]---[7ES ]---[7Fk ]

[73S] = room $73 and its marks: S start room, B boss room, T Triforce room,
        k a key lies here, i another room item lies here, h not shown on the submenu map.
Between two rooms, the door: --- or | open, K key door, S shutter, X bombable wall,
        F false wall (walk-through), nothing = wall. A/B = the two sides differ: the left
        or upper room's side first, . = wall on that side.
Doors on sides with no room of the level: $7E S open.
```

- Cellar `$2F` (tunnel cellar): joins `$4C` (left exit) and `$3F` (right exit), whose stairs lead here; item: none. `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)

- Cellar `$0F` (treasure cellar): both exits lead to `$1F`, whose stairs lead here; item: magic key ($0B). `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)

- Cellar `$6F` (treasure cellar): both exits lead to `$7C`, whose stairs lead here; item: book ($11). `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)], [`levelblock-uw-7to9-q1.md`](levelblock-uw-7to9-q1.md)
<!-- /generated:map -->

# Rooms

Generated from the level data by `tools/romdata.py`; do not edit between the markers.

<!-- generated:rooms -->
| room | N | S | W | E | monsters | item | secret | block | dark | layout | floor | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $0E | wall | shutter | wall | wall | 5 x Darknut red ($0B) | bomb ($00) at $80,$90 | all dead: shutters open, room item appears | - | - | $00 | plain | - |
| $1D | wall | open | wall | bomb | 5 x Pols Voice ($16) | bomb ($00) at $80,$90 | all dead: shutters open, room item appears | - | - | $11 | blocks | - |
| $1E | shutter | key | bomb | shutter | 1 x Gohma ($33) | - | all dead: shutters open | - | - | $24 | statues | - |
| $1F | wall | wall | open | wall | 2 x Pols Voice ($16), 2 x Darknut blue ($0C), 2 x Darknut red ($0B) | - | all dead: shutters open | B | - | $1A | blocks, stairs | stairs lead to cellar $0F |
| $2C Triforce | wall | open | wall | wall | none | Triforce piece ($1B) at $80,$90 | - | - | - | $29 | blocks, statues | - |
| $2D off-map | open | wall | wall | bomb | 1 x Rupee stash ($35) | - | - | - | - | $26 | blank | - |
| $2E | key | bomb | bomb | wall | 1 x Manhandla ($3C) | map ($17) at $80,$90 | all dead: shutters open, room item appears | - | - | $00 | plain | - |
| $3B | wall | open | wall | bomb | 1 x dungeon person ($50) | - | - | - | - | $26 | blank | person $50 says: 10TH ENEMY HAS THE BOMB.; boss sound $10 |
| $3C boss | shutter | bomb | bomb | wall | 1 x Gleeok ($45) | heart container ($1A) at $20,$C0 | all dead: shutters open, room item appears | - | - | $05 | blocks | - |
| $3D | wall | open | wall | wall | 1 x dungeon person ($4F) | - | - | - | - | $26 | blank | person $4F says: SPECTACLE ROCK IS / AN ENTRANCE TO DEATH.; boss sound $10 |
| $3E | bomb | key | wall | shutter | 6 x Darknut blue ($0C) | - | all dead: shutters open | - | - | $23 | statues | - |
| $3F | wall | wall | shutter | wall | 2 x Bubble ($2B), 1 x Darknut blue ($0C), 2 x Darknut red ($0B), 3 x Gibdo ($30) | bomb ($00) at $80,$90 | all dead: shutters open, room item appears | - | - | $1B | blocks, stairs | stairs lead to cellar $2F |
| $4B | open | wall | wall | shutter | 6 x Darknut red ($0B) | key ($19) at $80,$90 | all dead: shutters open | - | D | $23 | statues | - |
| $4C | bomb | wall | shutter | wall | 8 x Pols Voice ($16) | key ($19) at $D0,$60 | all dead: shutters open | - | - | $1C | blocks, stairs | stairs lead to cellar $2F; boss sound $10 |
| $4D | shutter | open | wall | key | 1 x Gohma ($33) | - | all dead: shutters open | - | - | $25 | sand | - |
| $4E | key | open | key | wall | 2 x Bubble ($2B), 1 x Darknut blue ($0C), 2 x Darknut red ($0B), 3 x Gibdo ($30) | 5 rupees ($0F) at $80,$90 | all dead: shutters open, room item appears | - | - | $00 | plain | - |
| $5C | wall | wall | wall | open | 3 x Darknut red ($0B) | key ($19) at $80,$90 | all dead: shutters open, room item appears | - | - | $24 | statues | - |
| $5D | open | wall | open | open | 2 x Pols Voice ($16), 2 x Gibdo ($30), 2 x Keese blue ($1B) | key ($19) at $80,$90 | - | - | D | $11 | blocks | - |
| $5E | shutter | bomb | shutter | key | 5 x Darknut blue ($0C) | key ($19) at $80,$90 | all dead: shutters open, room item appears | - | - | $24 | statues | - |
| $5F | wall | wall | key | wall | 8 x Pols Voice ($16) | compass ($16) at $80,$90 | - | - | D | $18 | water | - |
| $6E | bomb | open | wall | wall | 1 x Manhandla ($3C) | 5 rupees ($0F) at $80,$90 | all dead: shutters open, room item appears | - | - | $25 | sand | - |
| $7C | wall | wall | wall | open | 2 x Bubble ($2B), 1 x Darknut blue ($0C), 2 x Darknut red ($0B), 3 x Gibdo ($30) | - | - | B | - | $1A | blocks, stairs | stairs lead to cellar $6F |
| $7D | wall | wall | shutter | open | 1 x Manhandla ($3C) | 5 rupees ($0F) at $80,$90 | all dead: shutters open, room item appears | - | - | $23 | statues | - |
| $7E start | open | open | open | open | none | - | - | - | - | $21 | statues, sand | - |
| $7F | wall | wall | open | wall | 3 x Bubble ($2B), 2 x Zol ($13), 3 x Keese blue ($1B) | key ($19) at $80,$90 | - | - | D | $16 | water | - |
| $2F cellar | - | - | - | - | 4 x Keese blue ($1B) | - | - | - | - | $3E | tunnel cellar | left exit to $4C, right exit to $3F; Link comes out at $70,$7D |
| $0F cellar | - | - | - | - | 4 x Keese blue ($1B) | magic key ($0B) at $80,$90 | - | - | - | $3F | treasure cellar | left exit to $1F, right exit to $1F; Link comes out at $60,$9D |
| $6F cellar | - | - | - | - | 4 x Keese blue ($1B) | book ($11) at $80,$90 | - | - | - | $3F | treasure cellar | left exit to $7C, right exit to $7C; Link comes out at $60,$9D |
<!-- /generated:rooms -->

# Floor plans

<!-- generated:floors -->
One character per floor square, 12 columns x 7 rows inside the walls (left column = west, top row =
north): `.` floor (tile `$74`), `B` block (tile `$B0`; a push block object is placed on one in a room
with a push block), `W` water (tile `$F4`), `S` statue (tiles `$94` and `$B4`), `>` stairs (tile `$70`),
`:` sand (tile `$68`), `_` blank square (tile `$24`). [`RoomLayout_UWSquareTiles`](../asm/bank5/uw-floor-push-block.asm#L63), `RoomLayout_LayOutUWFloor` [[asm](../asm/bank5/uw-floor-push-block.asm#L73) · [c](../c/bank5/uw-floor-push-block.c#L63)], `PushBlock_FindAndCreate` [[asm](../asm/bank5/uw-floor-push-block.asm#L234) · [c](../c/bank5/uw-floor-push-block.c#L132)], `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)]
Stairs that a secret makes appear are not part of the layout.

```
layout $00  rooms: $0E,$2E,$4E
............
............
............
............
............
............
............
```

```
layout $05  rooms: $3C
BBBBB..BBBBB
BBBB....BBBB
BB........BB
............
............
..B......B..
............
```

```
layout $11  rooms: $1D,$5D
..B........B
.B...B....B.
....B....B..
...B....B...
..B....B....
.B....B...B.
B........B..
```

```
layout $16  rooms: $7F
WWWWW..WWWWW
W...WWWW...W
W.WWW..WWW.W
..W......W..
W.WWW..WWW.W
W...WWWW...W
WWWWW..WWWWW
```

```
layout $18  rooms: $5F
............
............
WWWWWWWWWWWW
............
............
............
............
```

```
layout $1A  rooms: $1F,$7C
............
......B.....
.....B.B....
....B.>.B...
.....B.B....
......B.....
............
```

```
layout $1B  rooms: $3F
........BBBB
........BBBB
.........BBB
...........>
.........BBB
........BBBB
........BBBB
```

```
layout $1C  rooms: $4C
..........B.
.BBBBBBBB.B.
.B.....>B.B.
.B...BBBB.B.
.B........B.
.BBBBBBBBBB.
............
```

```
layout $21  rooms: $7E
............
.S..S..S..S.
............
.S..S..S..S.
.....::.....
.S.:S::S:.S.
...::::::...
```

```
layout $23  rooms: $3E,$4B,$7D
............
............
............
....S..S....
............
............
............
```

```
layout $24  rooms: $1E,$5C,$5E
S..........S
............
............
............
............
............
S..........S
```

```
layout $25  rooms: $4D,$6E
::::::::::::
::::::::::::
::::::::::::
::::::::::::
::::::::::::
::::::::::::
::::::::::::
```

```
layout $26  rooms: $2D,$3B,$3D
____________
____________
____________
____________
____________
____________
____________
```

```
layout $29  rooms: $2C
............
.BBBBBBBBBB.
.B..S..S..B.
.B.S....S.B.
.B........B.
.BBBB..BBBB.
............
```

```
layout $3E (tunnel cellar)  rooms: $2F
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
layout $3F (treasure cellar)  rooms: $0F,$6F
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

HP and damage are raw values (`$10` = one wooden sword hit; sword `$10`/`$20`/`$40` by grade, bomb `$40`, arrow `$20`/`$40`);
damage to Link is without a ring. "Route" rooms are in bold.

| Monster (type) | Rooms and count | HP | What hurts it | Touch | Section of [enemies.md](enemies.md) |
| --- | --- | --- | --- | --- | --- |
| Manhandla (`$3C`) | **`$7D`** 1, **`$6E`** 1, **`$2E`** 1 | `$40` per hand, 4 hands | sword, beam, rod, magic shot, arrow, bomb; not boomerang, not fire | 1 heart; fireballs 1 heart, no shield stops them | Manhandla |
| Darknut blue (`$0C`) | **`$5E`** 5, **`$3E`** 6, **`$7C`** 1, **`$1F`** 2, **`$3F`** 1, **`$4E`** 1 | `$80` | sword class and bomb, never from the front; no stun | 2 hearts | Darknut (red, blue) |
| Darknut red (`$0B`) | **`$7C`** 2, **`$1F`** 2, **`$3F`** 2, **`$4E`** 2, `$0E` 5, `$4B` 6, `$5C` 3 | `$40` | as blue | 1 heart | Darknut (red, blue) |
| Gibdo (`$30`) | **`$7C`** 3, **`$3F`** 3, **`$4E`** 3, `$5D` 2 | `$70` | every weapon; boomerang stuns | 2 hearts | Gibdo |
| Pols Voice (`$16`) | **`$1F`** 2, **`$4C`** 8, `$1D` 5, `$5D` 2, `$5F` 8 | `$A0` | sword class; any arrow kills outright and flies on | 2 hearts | Pols Voice |
| Bubble, flashing (`$2B`) | **`$7F`** 3, **`$7C`** 2, **`$3F`** 2, **`$4E`** 2 | cannot die | nothing | no damage; sword disabled 151-160 frames | Bubble (flashing, red, blue) |
| Zol (`$13`) | **`$7F`** 2 | `$20` | every weapon; a `$10` hit splits it into two Gels | 1 heart | Zol |
| Keese blue (`$1B`) | **`$7F`** 3, `$5D` 2, every cellar 4 | 0 | every weapon, boomerang included | half a heart | Keese (blue, red, black) |
| Gohma (`$33`) | **`$1E`** 1, `$4D` 1 | `$60` | an arrow flying up into the fully open eye, nothing else | 2 hearts; fireballs 1 heart | Gohma (blue, red) |
| Gleeok, 4 heads (`$45`) | **`$3C`** 1 (boss) | `$A0`, then `$60` per further head | sword, beam, rod swing only | neck base and flying head 1 heart, attached head 3/8 heart, fireball 1 heart | Gleeok |
| Rupee stash (`$35`) | `$2D` | - | - | - | Rupee stash |
| Old men (`$4F`, `$50`) | `$3D`, `$3B` | - | cannot die; a weapon hit turns on fireballs | no damage; the `$4F` of `$3D` only talks (level 8 sells no bomb capacity) | Old men and shopkeepers |

**Getting through the hard rooms**

- Darknuts (38 of the level's monsters, 16 of them blue): a hit counts only when the weapon's direction is not exactly opposite to the Darknut's facing. Strike from the side or from behind, or place a bomb while Link faces any way but head-on to it; a blast does `$40` (a red Darknut dies, a blue one needs two). The boomerang does not stun them and arrows, fire and the magic shot do nothing. `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)], `Darknut_Init` [[asm](../asm/bank4/darknut-gibdo.asm#L44) · [c](../c/bank4/darknut-gibdo.c#L29)], `Darknut_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L89) · [c](../c/bank4/darknut-gibdo.c#L61)]
- Blue Darknuts walk 0.625 pixels a frame, red ones 0.5; at each grid point they turn toward Link about half the time when he is within 8 pixels of their row or column. They never shoot, so distance is safe. `Darknut_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L89) · [c](../c/bank4/darknut-gibdo.c#L61)]
- Bubbles (`$7C`, `$3F`, `$4E`, `$7F`): a touch does no damage but knocks Link back and disables the A button for 151-160 frames; the B item still works, so bombs and arrows remain. In `$7C` all six other monsters must die with two Bubbles in the room. `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)], [`SwordBlockedLongTimer`](../asm/Variables.inc#L62), `Link_HandleInput` [[asm](../asm/bank5/link-handle-input.asm#L68) · [c](../c/bank5/link-handle-input.c#L54)]
- Pols Voice: sword hits needed are 10 / 5 / 3 by grade, or one arrow each (1 rupee); an arrow goes on through a Pols Voice and can kill a line of them. An arrow does not count during the about 32 frames after a sword hit. Bombs do nothing. `PolsVoice_DrawAndCheckCollisions` [[asm](../asm/bank4/pols-voice.asm#L197) · [c](../c/bank4/pols-voice.c#L113)], `Collision_CheckShotVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L287) · [c](../c/bank1/sword-bomb-arrow-collision.c#L198)]
- Gibdo: `$70` HP, 2 bombs or 4 white / 2 magic sword hits; the boomerang stuns it for about 160 frames, and a stunned Gibdo's touch does not hurt. `Gibdo_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L69) · [c](../c/bank4/darknut-gibdo.c#L45)]
- Manhandla (`$7D` must be killed; `$6E` and `$2E` only crossed): the fight ends when the last of the four hands dies; the middle cannot die. Each dead hand speeds it up by 0.5 pixel a frame. A bomb whose blast catches all four hands at once (bomb within 8 pixels of the middle's position on both axes) ends it in one frame. It moves in 8 directions, ignores blocks and bounces off the room bounds. `Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](../c/bank4/manhandla.c#L124)], `Manhandla_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L155) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L106)]
- Gohma in `$1E` (entered from the S door, Link below it): it stands at X = `$80`, Y = `$70` and paces `$20` pixels right, left or down and back. Only an arrow flying up that meets the eye while it is fully open (96 frames of each opening; openings start 384-510 frames apart, the first on entry) does damage: `$20` wooden, `$40` silver, against `$60` HP. Link's X must be from Gohma's X - `$0A` to Gohma's X + 5 when he shoots; an arrow that touches any other part is lost. It shoots a fireball every 65 frames, and the four corner statues of the room shoot too. `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](../c/bank4/gohma.c#L195)], `Gohma_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L221) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L135)], `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)]
- Statues shoot in the rooms with layout `$24` (`$1E`, `$5C`, `$5E`: four sources in the corners) and `$23` (`$3E`, `$4B`, `$7D`: two sources at the centre statues): fireballs of type `$55`, half a heart, which the magic shield stops when Link stands still facing them. The statues of `$7E` and `$2C` do not shoot. [`Statue_RoomLayoutIds`](../asm/bank4/statues.asm#L45), `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)]
- (trace, Nov 13) Manhandla of `$7D`: one magic sword hit killed each hand; with the fourth the W shutter opened and the 5 rupees appeared. A bomb laid at the N wall of `$6E` took three hands off the Manhandla there in one run. Gohma of `$1E`: three wooden arrows shot up from below it with the eye fully open killed it, two in the first opening (39 frames apart) and one in the next, about 450 frames later; the N and E shutters were open 8 and 17 frames after the room was flagged empty. `Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](../c/bank4/manhandla.c#L124)], `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](../c/bank4/gohma.c#L195)]
- (trace, Nov 13) Statue fireballs (type `$55`) were in flight within the first 90 frames in `$5E` (four), `$3E` (two), `$7D` (two) and `$1E` (four or five), and went on after the rooms were cleared. In `$3E`, `$4B` and `$7D` the two statues stand on the door row (X = `$60` and `$90`): the centre square between them is entered from above or below. `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)]
- (trace, Nov 13) A Darknut room can be fought in parts: the kills are banked when Link leaves, and a partly cleared room comes up with that many fewer until the level is loaded again. In `$5E`, 2 of the 5 killed, out by the bombed S wall and back: 3 Darknuts; 2 more, out and back: 1. The door Link came in by stays open (`$5E` S once bombed, `$3E` S once unlocked), so it is always a way out of the fight. `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)], [`RoomHistory_ModifyObjCountUW@CalcObjCount`](../asm/bank5/room-history-uw.asm#L86)
- (trace, Nov 17) The same in `$3E` (6, then 4, then 2). The banked kills outlast the room history: with 4 banked in `$5E` (4 in `$3E`) eight other rooms were entered, so that the room was no longer among the last six, and it came up with 1 Darknut (2). A room left with all dead comes up empty while it is in the history (its shutters open 11 frames after Link can move) and full again once it is out of it (5 and 6 Darknuts, the banked count back at 0). After Link left the level by `$7E` S and came back, `$5E` with 2 banked held 5 again. On every entry the Darknuts left are made anew at spawn spots, the shutters are shut and the statues shoot from the first frame. `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)], `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)]

**The boss: Gleeok with four heads, room `$3C`**

- Entered from the S side (the bombed wall from `$4C`). The body is drawn at the top centre and is not an object; four necks hang from X = `$7C`, Y = `$6F`, each head swinging at most about `$0B` pixels per neck segment from the one above. `Gleeok_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L59) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L47)], `Gleeok_Update` [[asm](../asm/bank4/gleeok.asm#L175) · [c](../c/bank4/gleeok.c#L120)]
- Only damage type 1 hurts: sword, sword beam, rod swing. Bombs, arrows, fire, the boomerang and the magic shot do nothing. `Gleeok_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L59) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L47)], `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- All attached heads share one HP byte: the first head falls after `$A0` damage, each later one after `$60`, whichever head is struck. In sword hits: 10 + 6 + 6 + 6 wooden, 5 + 3 + 3 + 3 white, 3 + 2 + 2 + 2 magic. After each hit no head can be hit (or hurts) for about 32 frames. `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)], [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182)
- A cut-off head becomes a flying head (type `$46`) that chases Link, shoots and cannot be destroyed; up to three of them fly during the fight. They vanish when the last neck loses its head. One Gleeok fireball exists at a time (1 heart, no shield stops it). `Gleeok_UpdateFlyingHead` [[asm](../asm/bank4/gleeok.asm#L78) · [c](../c/bank4/gleeok.c#L64)], `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]
- When it dies: the heart container appears at `$20`,`$C0` and the N shutter opens (secret trigger 7); the kill may also drop an item of drop group 3. The Gleeok is non-recurring: it stays dead. Its death also ends the boss roar heard in `$3B`, `$3D` and `$4C`. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)], `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)], `Sample_SetBossRoarUW` [[asm](../asm/bank5/boss-sound-door-face.asm#L42) · [c](../c/bank5/boss-sound-door-face.c#L31)]
- The room's S and W sides are bombable walls, not shutters: Link can leave the fight the way he came. `Door_TouchBombable` [[asm](../asm/bank5/touch-door.asm#L108) · [c](../c/bank5/touch-door.c#L79)]
- (trace, Nov 13) Nine magic sword hits killed it, at best 32 frames apart: heads fell with hits 3, 5, 7 and 9 (the shared HP byte went `$A0`, `$60`, `$20`, then back to `$60` with each head), one flying head more after each of the first three, all gone with the last. The S wall could be left by at any time; the N shutter stayed shut until the death. `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)]
- (trace, Nov 17) Fought again, 20 fights with Link held under the lowest head and the button pressed whenever the heads' timer was 0: 3, 2, 2 and 2 hits every time, 36 frames between two hits that landed (the timer runs 32), 293 to 295 frames for the nine. The attached heads swept X = `$5C` to `$A0`, Y = `$77` to `$8F`; at X = `$78` they touched Link on the rows Y = `$8D` and `$95` and never on `$9D`, `$A5`, `$AD` or `$BD`, and from Y = `$9D` the sword still reaches a head at the bottom of its swing. A flying head moved 0.96 pixels a frame, was not harmed by 20 sword swings and cost a heart on touch; three flew at most and none was left on the frame the last head fell. A new fireball was made 41 to 173 frames after the one before (median 61); it waited 18 frames, then flew 1.62 to 1.77 pixels a frame. The room was flagged empty 13 frames after the last head fell and the N shutter was open 8 frames later. Left by the S wall with three heads at HP `$20` and one flying head, and entered again: four heads, HP `$A0`, no flying head; nothing is banked for the room. `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)], `Gleeok_UpdateFlyingHead` [[asm](../asm/bank4/gleeok.asm#L78) · [c](../c/bank4/gleeok.c#L64)], `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)]

# Route

Established from the level data and the code, then walked in the running game (Nov 13, trace): steps 0-25 in one
continuous game from the entry spot of `$7E` to the overworld, with no key carried in, 8 bombs, the magic sword,
the bow and the ladder: 11,195 frames, in which the only fights were the Manhandla of `$7D`, the Gohma and the
Gleeok (the other rooms were emptied through the death sparkle, 160 frames a room). The search (room graph with
door types, keys, secrets and cellar links; cost = room entries, then fights) gives 25 room entries after the
start room.

Positions: W and E doors are on the row Y = `$8D`, N and S doors on the column X = `$78`. "Kill all" never
includes Bubbles.

| Step | Room | Entered from | What to do | Leave by | Keys after | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `$7E` | level entrance (S) | nothing here | E (open) | 0 | no monsters |
| 1 | `$7F` | W | walk E along the row: floor, one water square (ladder), floor; take the key at `$80`,`$90`; walk back the same way | W (open) | 1 | dark; 3 Bubbles, 2 Zols, 3 Keese: nothing has to die; needs the ladder |
| 2 | `$7E` | E | cross the room | W (open) | 1 | |
| 3 | `$7D` | E | kill the Manhandla: the W shutter opens (5 rupees appear at the centre) | W (shutter) | 1 | two centre statues shoot |
| 4 | `$7C` | E | kill 1 blue and 2 red Darknuts and 3 Gibdos; push the block at `$60`,`$90` up (from `$60`,`$9D`) or down (from `$60`,`$7D`); walk onto the stairs at `$80`,`$8D` | stairs | 1 | 2 Bubbles; never push the block from the W |
| 5 | `$6F` | stairs (left ladder) | ladder down, bottom passage E, second ladder up, ledge W: take the book | left ladder, Up at the top | 1 | 4 blue Keese |
| 6 | `$7C` | cellar (at `$60`,`$9D`) | nothing (the room is empty if it was cleared) | E (open on this side) | 1 | |
| 7 | `$7D` | W | cross | E (open) | 1 | Manhandla stays dead |
| 8 | `$7E` | W | cross to the N door | N (open) | 1 | |
| 9 | `$6E` | S | bomb the N wall: stand at the top of the floor at X = `$78` facing up | N (bombed wall) | 1 | Manhandla: need not die |
| 10 | `$5E` | S | kill 5 blue Darknuts: the key appears at `$80`,`$90` and the N shutter opens; take the key | N (shutter) | 2 | four corner statues shoot |
| 11 | `$4E` | S | walk straight up; unlock the N door | N (key door, 1 key) | 1 | 2 Bubbles, 3 Darknuts, 3 Gibdos: need not die |
| 12 | `$3E` | S | kill the 6 blue Darknuts now (needed at step 20); bomb the N wall | N (bombed wall) | 1 | two centre statues shoot |
| 13 | `$2E` | S | walk straight up; unlock the N door (killing the Manhandla gives the map) | N (key door, 1 key) | 0 | Manhandla: need not die |
| 14 | `$1E` | S | kill the Gohma with arrows shot up into the open eye: the E shutter opens | E (shutter) | 0 | four corner statues shoot; needs bow, arrows, rupees |
| 15 | `$1F` | W | kill 2 Pols Voices, 2 blue and 2 red Darknuts; push the block at `$60`,`$90` up or down; stairs at `$80`,`$8D` | stairs | 0 | |
| 16 | `$0F` | stairs (left ladder) | as step 5: take the magic key | left ladder | 0 (magic key) | 4 blue Keese |
| 17 | `$1F` | cellar (at `$60`,`$9D`) | nothing | W (open on this side) | - | |
| 18 | `$1E` | E | cross to the S door | S (key door, already open) | - | Gohma stays dead; statues still shoot |
| 19 | `$2E` | N | walk straight down | S (bombed wall, open) | - | |
| 20 | `$3E` | N | if the Darknuts are dead the E shutter opens at once; else kill them | E (shutter) | - | |
| 21 | `$3F` | W | walk straight E along the row to the stairs at `$D0`,`$8D` (killing all gives 4 bombs) | stairs | - | 2 Bubbles, 3 Darknuts, 3 Gibdos: need not die |
| 22 | `$2F` | stairs (right ladder, X = `$C0`) | ladder down, bottom passage W, left ladder (X = `$30`) up | left ladder, Up at the top | - | 4 blue Keese; tunnel |
| 23 | `$4C` | cellar (at `$70`,`$7D`, inside the block ring) | go W one square, down two squares to the row Y = `$9D`, E along it to X = `$B0`, N up that column to the top row (Y = `$5D`), W to X = `$78`; bomb the N wall facing up | N (bombed wall) | - | 8 Pols Voices: need not die; do not step onto the stairs two squares E of the arrival spot |
| 24 | `$3C` | S | kill the Gleeok (sword only); take the heart container at `$20`,`$C0` | N (shutter) | - | boss |
| 25 | `$2C` | S | walk up the column X = `$78` to the Triforce piece | level ends | - | no monsters |

Room list: `$7E` `$7F` `$7E` `$7D` `$7C` `$6F` `$7C` `$7D` `$7E` `$6E` `$5E` `$4E` `$3E` `$2E` `$1E` `$1F` `$0F`
`$1F` `$1E` `$2E` `$3E` `$3F` `$2F` `$4C` `$3C` `$2C`.

- Key balance: found 2 (`$7F`, `$5E`), used 2 (`$4E` N at step 11, `$2E` N at step 13), 0 left when the magic key is taken; no key door is touched after that. Bombs used on walls: 3 (`$6E` N, `$3E` N, `$4C` N). `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L93)]
- **Without the book and the magic key** (trace, Nov 13): steps 0, 9, 10, 11, 12 (no bomb there: leave by the E shutter as soon as the Darknuts are dead) and 21-25: `$7E` `$6E` `$5E` `$4E` `$3E` `$3F` `$2F` `$4C` `$3C` `$2C`, 9 room entries, the fewest that reach the Triforce piece (same search, with 0 to 3 keys carried in). Fights that cannot be avoided: the 5 blue Darknuts of `$5E`, the 6 of `$3E`, the Gleeok. Bombs: 2 (`$6E` N, `$4C` N). Keys: none needed, the `$5E` key pays `$4E` N, and Link leaves with as many as he brought (one more with the `$4C` key). 4,991 frames of walking and doors. `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L93)]
- **What the magic key adds to that** (trace, Nov 13): steps 12-20, 8 more room entries (`$2E` `$1E` `$1F` `$0F` `$1F` `$1E` `$2E` `$3E`), 1 more bomb (`$3E` N), 1 more key (`$2E` N), 3 rupees at least, and two more fights: the Gohma (three wooden arrows; in the walk two landed in one eye opening and the third in the next) and the six monsters of `$1F` for the push block, which the block clip saves (see the magic key's section). 3,127 more frames of walking and doors with the push, 2,887 with the clip. `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](../c/bank4/gohma.c#L195)], `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)]
- **No way round the two Darknut rooms** (trace, Nov 13): with its Darknuts alive `$5E` lets Link out only S, the way he came, and E through the key door to the dead end `$5F`; N and W are its shutters. `$3E` lets him out only S (and N, once bombed): `$3F` has no door but the one behind `$3E`'s E shutter, and the tunnel under `$3F` is the only way to the boss side. Both rooms' statues shoot throughout. `Door_FindTypeByDirBit` [[asm](../asm/bank5/fill-walls.asm#L55) · [c](../c/bank5/fill-walls.c#L62)], `Secret_Trigger1AllDead` [[asm](../asm/bank5/underworld-secrets.asm#L152) · [c](../c/bank5/underworld-secrets.c#L129)]
- **`$3F` is one-way** (trace, Nov 13): its W shutter shuts behind Link and opens only when the 3 Darknuts and 3 Gibdos are dead; the way on is the stairs at the E end of the door row, behind a corridor one square wide and two long (X = `$B0`, `$C0`). Walking straight E with the monsters alive took 119 to 197 frames from the door, with one or two touches on the way. Coming back up from the tunnel sets Link down at (`$70`, `$7D`), in the open part of the room. `Door_Update` [[asm](../asm/bank5/update-doors.asm#L60) · [c](../c/bank5/update-doors.c#L48)], `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)]
- (trace, Nov 13) Step 23 as written: 15 squares and 180 to 210 frames from the tunnel's exit to X = `$80` on the top row, 6 more frames of Left to X = `$78`, with the eight Pols Voices alive. Right from the arrival spot instead puts Link on the stairs after 25 frames and back in the tunnel. `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)]
- (trace, Nov 17) The eight Pols Voices of `$4C` are made inside the block ring, five or six of them on the row Y = `$9D` that the way out runs along. Walked with them alive and Link's 13 hearts real, 30 games each: the way of step 23 without a weapon lost 2.9 hearts on average; with one arrow shot E along that row (1 rupee) it lost none. By the corner key and back without a weapon 9 of 30 arrived; shooting an arrow whenever a Pols Voice stood ahead on Link's line, 30 of 30 arrived with the key, 0.4 hearts and 2.8 rupees spent on average (5 at most). One arrow killed one, two, three and four Pols Voices standing on a row (20 of 20 each); an arrow 12 frames after a sword hit did nothing. `PolsVoice_DrawAndCheckCollisions` [[asm](../asm/bank4/pols-voice.asm#L197) · [c](../c/bank4/pols-voice.c#L113)], `Collision_CheckShotVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L287) · [c](../c/bank1/sword-bomb-arrow-collision.c#L198)]
- Second key, alternative 1 (same number of room entries, no ladder): skip step 1; in `$5E`, once the Darknuts are dead, also the W shutter is open: go W into `$5D` (dark; 2 Pols Voices, 2 Gibdos, 2 Keese, nothing has to die), take the key lying at the centre and come back E (open on that side). The centre is reached from the E door by going round the diagonal row of blocks along the bottom row. `Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](../c/bank5/shutters-door-flags.c#L48)], `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)]
- Second key, alternative 2 (same number of room entries, no second key, 2 more bombs): from `$2E` bomb the W wall into `$2D` (rupee stash, 10 rupees), go N into `$1D` (5 Pols Voices, need not die) and bomb its E wall into `$1E`. On the way back the `$1E` S key door opens with the magic key. `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L93)], `RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](../c/bank1/trap-rupee-stash.c#L175)]
- With one key carried in from an earlier level, step 1 and the walk back (two room entries) drop out: 23 entries. [`InvKeys`](../asm/Variables.inc#L584)
- Bomb walls: the test is made once, when the blast ends, on the bomb's own position: within `$18` pixels on both axes of (`$78`,`$5D`) for a N wall. A bomb is placed `$10` pixels ahead of Link, so Link at X = `$78` on the top floor row facing up is right. The wall can be walked through 8 frames later and stays open for good, from both sides. `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L93)], [`Bomb_WallHotspotsX`](../asm/bank7/bomb.asm#L60), `Door_Update` [[asm](../asm/bank5/update-doors.asm#L60) · [c](../c/bank5/update-doors.c#L48)]
- Order that matters: the `$5E` key must be taken before `$4E` N; the Gohma must die before `$1F` can be entered; in `$7C` and `$1F` the block is pushed only after the room is cleared, and only up or down; in `$3E` the Darknuts must be dead in the visit in which Link leaves E (or the room still be remembered as cleared: it is, steps 13-19 enter only four other rooms). `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)], `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]
- Shutters are never saved: one that opened closes again when Link next enters the room, and reopens only when the room's trigger is met again (at once in a room that comes up empty). Entering through a shutter closes it behind Link. `Door_Update` [[asm](../asm/bank5/update-doors.asm#L60) · [c](../c/bank5/update-doors.c#L48)], `Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](../c/bank5/shutters-door-flags.c#L48)]
- The book first, then the north: steps 1-8 can also be done after step 20 instead, but then the Triforce cannot be taken before walking back; the order given keeps the level's end at the Triforce. Without the book the route is steps 0-2 and 9-25: 19 room entries. `Item_TakeClass0PerLevel` [[asm](../asm/bank1/take-item.asm#L421) · [c](../c/bank1/take-item.c#L261)]
- After a death: the continue menu puts Link back in `$7E` with 3 hearts (containers kept), without reloading the level. Inventory (book, magic key, keys, bombs left), unlocked doors, bombed walls and taken items are kept; Manhandlas, Gohmas and the Gleeok that died stay dead. The room history is cleared, so cleared rooms of ordinary monsters are full again. [mechanics.md](mechanics.md) "Hearts, rings and death". `Mode8Continue_Update_Full` [[asm](../asm/bank5/mode8-continue-mode10-stairs.asm#L68) · [c](../c/bank5/mode8-continue-mode10-stairs.c#L52)], `Mode8Continue_Init` [[asm](../asm/bank5/mode-inits-obj-lists.asm#L49) · [c](../c/bank5/mode-inits-obj-lists.c#L25)], `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]
- No Wallmaster exists in this level: nothing but death or the S door of `$7E` takes Link back to the start. [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)

# Optional detours

- Map (`$2E`): no extra room; kill the Manhandla there at step 13 or 19 and take the map at the centre. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)]
- Compass (`$5F`): from `$5E` through its E key door (1 key, or free with the magic key) and back: 2 room entries. It lies at `$80`,`$90`, on the row of the W door; the water of that room is one row further N and is not in the way. Dark, 8 Pols Voices, nothing has to die. `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)], `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)]
- Keys `$5D` and `$5C`: W of `$5E` (its W shutter opens with the same kill as the N one). `$5D`: key in the open, +2 entries. `$5C` (one room further W through open doors): kill 3 red Darknuts for the key, +2 more entries. Worth it only before the magic key. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)]
- Key `$4C`: in the room of step 23, at the top right corner (`$D0`,`$60`), outside the block ring; reached by the left column, the bottom row and the right column. No extra room, a long walk, useless with the magic key. `Room_SetUpItemAndPushBlock` [[asm](../asm/bank5/create-room-objects.asm#L51) · [c](../c/bank5/create-room-objects.c#L51)]
- Key `$4B` and the hint of `$3B`: from `$4C` kill the 8 Pols Voices to open its W shutter, enter `$4B` (dark, 6 red Darknuts, two shooting statues, key in the open), go N through the open door to `$3B` (old man: "10TH ENEMY HAS THE BOMB."), then bomb the E wall of `$3B` into the boss room. 2 more room entries than the direct way, 1 bomb either way. `Person_UpdateUnderworld_Full` [[asm](../asm/bank1/underworld-person-update.asm#L44) · [c](../c/bank1/underworld-person-update.c#L36)], `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L93)]
- The hint means the help drop: the tenth kill in a row without Link being hurt, made with a bomb, drops a bomb. [enemies.md](enemies.md) "Drop tables". `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)], `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)]
- Bombs `$0E`: from `$1E` through its N shutter (open once the Gohma is dead) into `$0E`; kill 5 red Darknuts: 4 bombs appear and the S shutter lets Link back. +2 entries. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)]
- Bombs `$1D` and rupee stash `$2D`: on alternative 2 of the route; or from `$1E` bomb the W wall (1 bomb), kill 5 Pols Voices in `$1D` for 4 bombs, S into `$2D` for 10 rupees, and bomb its E wall into `$2E`. Replaces step 19 by 3 entries; 2 bombs spent, 4 gained. `RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](../c/bank1/trap-rupee-stash.c#L175)], `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)]
- Bombs `$3F`: no extra room; kill the 3 Darknuts and 3 Gibdos at step 21 and 4 bombs appear at the centre. Useful before the boss wall if the bag is empty. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)]
- Rupees: 5 each in `$7D` (always, step 3), `$6E` (kill the Manhandla) and `$4E` (kill 3 Darknuts and 3 Gibdos). `Item_Take` [[asm](../asm/bank1/take-item.asm#L259) · [c](../c/bank1/take-item.c#L152)]
- Second Gohma (`$4D`) and the hint of `$3D`: from `$4E` through its W key door (free with the magic key), or from `$5D` N; kill the Gohma to open the N shutter of `$4D`; the old man of `$3D` says "SPECTACLE ROCK IS AN ENTRANCE TO DEATH.". Nothing else is there: 4 entries from `$4E` and back. [`Person_TextSelectorsLevels3468`](../asm/bank1/underworld-person-init.asm#L134), `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](../c/bank4/gohma.c#L195)]
- (trace, Nov 13) Walked: the `$5D` key from the cleared `$5E` and back (the room was still empty and its shutters opened at once); the `$4C` key before the N wall (about 900 frames more than the direct way); the way round by `$4B` and `$3B` (the 8 Pols Voices killed, W shutter, key of `$4B` taken with its Darknuts alive, N, one bomb on the E wall of `$3B` from (`$D0`, `$8D`), into the boss room at (`$20`, `$8D`)). `Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](../c/bank5/shutters-door-flags.c#L48)], `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L93)]

# Hazards and rules that matter here

- Shutters (9 doorways): each opens only while its own room's trigger is met, here always "no monsters left" (triggers 1 and 7); Bubbles and fireballs do not count as monsters. They open one at a time, 8 frames each, in the order N, S, W, E. [mechanics.md](mechanics.md) "Doorways, doors, keys, shutters and bomb walls". `Secret_Trigger1AllDead` [[asm](../asm/bank5/underworld-secrets.asm#L152) · [c](../c/bank5/underworld-secrets.c#L129)], `Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](../c/bank5/shutters-door-flags.c#L48)], `Door_TouchShutter` [[asm](../asm/bank5/touch-door.asm#L126) · [c](../c/bank5/touch-door.c#L93)]
- Six doorways have a shutter on one side and an open doorway on the other (`$1E`/`$1F`, `$2C`/`$3C`, `$3D`/`$4D`, `$4E`/`$5E`, `$5D`/`$5E`, `$7C`/`$7D`): the type is read from the room Link is leaving, so the dead ends `$7C`, `$1F`, `$2C` and `$3D` can always be left. `Door_FindTypeByDirBit` [[asm](../asm/bank5/fill-walls.asm#L55) · [c](../c/bank5/fill-walls.c#L62)]
- Push blocks (`$7C`, `$1F`): no move while a monster is left; Link exactly in line with the block, at most `$10` pixels away, holding only the direction toward it for `$10` frames in a row; one move per room entry, in the direction pushed. Both rooms have secret trigger 0 or 1: the push itself opens nothing, it only clears the way to stairs that are part of the floor. [mechanics.md](mechanics.md) "Push blocks and room secrets". `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)], `PushBlock_State1Moving` [[asm](../asm/bank4/push-block.asm#L165) · [c](../c/bank4/push-block.c#L130)]
- A block pushed E (from the W side) seals the stairs; leave the room and come back to reset it. In `$1F` that means back through `$1E`, whose E shutter then needs the room empty (it is, the Gohma is non-recurring). `PushBlock_FindAndCreate` [[asm](../asm/bank5/uw-floor-push-block.asm#L234) · [c](../c/bank5/uw-floor-push-block.c#L132)], `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]
- Bombable walls (6 doorways): drawn as plain wall until opened; the positions are the middle of each side. No false walls in this level. `Door_TouchBombable` [[asm](../asm/bank5/touch-door.asm#L108) · [c](../c/bank5/touch-door.c#L79)], `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](../c/bank7/bomb.c#L93)]
- Key doors: unlocking sets Link's timer to `$20` and the door opens 8 frames later. Only one door command runs at a time: while a shutter or bombed wall of the same room is opening the key test is skipped, and a touch on a locked door then passes Link through it unopened and unpaid (the keyless pass of [mechanics.md](mechanics.md) "Doorways, doors, keys, shutters and bomb walls"; it can happen in `$5E` at the E door while the shutters open). No route step depends on it. `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], `Door_Update` [[asm](../asm/bank5/update-doors.asm#L60) · [c](../c/bank5/update-doors.c#L48)]
- (trace, Nov 17) The keyless pass of `$5E`, walked with Link on the E door spot holding Right from 0 to 18 frames after the room is flagged empty (10 starts each). The N shutter's command runs 8 frames, then 2 frames with no command, then the W shutter's 9. With keys in hand Link gets 0 to 12 pixels into the doorway unpaid, the key test comes in the 2-frame gap and takes a key (the door then opens as usual): the pass never completes. With no key he is not stopped in the gap, walks on through the closed door during the W shutter's command and can move in `$5F` with the door's flag set on that room's side only; Left from there (also 120 frames later) leads back into `$5E` through the door, which is open on both sides from then on, no key spent. Walking into the same door after the shutters are done takes a key on the frame Link reaches the door spot. `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](../c/bank5/touch-door.c#L116)], `Door_Update` [[asm](../asm/bank5/update-doors.asm#L60) · [c](../c/bank5/update-doors.c#L48)], `RoomFlags_SetDoorOpened` [[asm](../asm/bank5/shutters-door-flags.asm#L41) · [c](../c/bank5/shutters-door-flags.c#L20)]
- Dark rooms (`$7F`, `$5D`, `$5F`, `$4B`): picture only. A standing candle or book fire lights the room until Link leaves it. `Room_IsDark_Bank4` [[asm](../asm/bank4/shoot-helpers-candle.asm#L184) · [c](../c/bank4/shoot-helpers-candle.c#L169)], `Candle_State0Begin` [[asm](../asm/bank4/shoot-helpers-candle.asm#L147) · [c](../c/bank4/shoot-helpers-candle.c#L114)]
- Water: `$7F` (water on both sides of the centre floor where the key lies; one square of it on the row from the W door, crossed with the ladder, which is laid when Link walks into the water tile `$F4` holding the direction he faces) and `$5F` (one full row of water N of the door row; the compass is on the near side). [items.md](items.md) "Ladder". `Link_EndMoveAndAnimate` [[asm](../asm/bank7/link-animate-ladder.asm#L150) · [c](../c/bank7/link-animate-ladder.c#L163)], `Ladder_CheckAndDraw` [[asm](../asm/bank5/ladder.asm#L44) · [c](../c/bank5/ladder.c#L42)]
- Bubbles: sword off for 151-160 frames per touch, and the touch zeroes the kill counters that drive the forced drops. `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)], `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- Statues: see `# Monsters and boss`; they shoot from the first frame in `$1E`, `$5C`, `$5E`, `$3E`, `$4B`, `$7D` and cannot be stopped by killing anything. `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)]
- Old men (`$3B`: "10TH ENEMY HAS THE BOMB."; `$3D`: "SPECTACLE ROCK IS AN ENTRANCE TO DEATH."): in this level they only talk. Link is halted while the text is typed (one character per 6 frames) and cannot walk above Y = `$8D` in their rooms. Hitting one with a weapon does not kill him; it turns on fireballs from beside the two fires until Link leaves the room. `Person_UpdateUnderworld_Full` [[asm](../asm/bank1/underworld-person-update.asm#L44) · [c](../c/bank1/underworld-person-update.c#L36)], `Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](../c/bank1/underworld-person-update.c#L76)], [`Person_TextSelectorsLevels3468`](../asm/bank1/underworld-person-init.asm#L134)
- Stairs: a staircase takes Link down when he stands exactly on it (X a multiple of `$10`, Y ending in `$D`) at the end of a step; after coming up he must finish one grid step before a staircase works again. In `$4C` the stairs are two squares E of where he comes out. [mechanics.md](mechanics.md) "Stairs, cellars and caves". `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](../c/bank5/warps-stairs-caves.c#L42)]
- Cellars: four blue Keese each, whatever the data says; no bomb wall test and no doorways in a cellar; the exit is chosen by Link's X at the top of a ladder (X < `$80`: the left exit's room). The tunnel `$2F` is the only link between the boss side (`$4C`, `$3C`, `$2C`, `$3B`, `$4B`) and the rest of the level. `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](../c/bank5/cave-cellar-exits.c#L40)], `Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](../c/bank5/spawn-positions.c#L44)], [`Mode9Cellar_LinkStartXs`](../asm/bank5/cave-cellar-enter.asm#L262)
- (trace, Nov 13) Tunnel `$2F`: from `$3F` Link starts on top of the right ladder at (`$C0`, `$5D`); down to Y = `$BD`, left to X = `$30`, 95 frames of Up to the top, and 95 frames after that he can move in `$4C` at (`$70`, `$7D`). From `$4C`'s stairs he starts on the left ladder at (`$30`, `$5D`); the right ladder leads to `$3F` at (`$70`, `$7D`). [`Mode9Cellar_LinkStartXs`](../asm/bank5/cave-cellar-enter.asm#L262), `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](../c/bank5/cave-cellar-exits.c#L40)]
- (trace, Nov 17) Up the right ladder at once after coming down it: Link can move in `$3F` at (`$70`, `$7D`) 117 frames later, the W shutter shut and all eight monsters there. With the four Keese alive the way down, W and up the left ladder cost half a heart on average (30 games). `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](../c/bank5/cave-cellar-exits.c#L40)], `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]
- Boss roar: rooms `$3B`, `$3D` and `$4C` repeat sample request `$10` until the Gleeok is dead; it is sound only. `Sample_SetBossRoarUW` [[asm](../asm/bank5/boss-sound-door-face.asm#L42) · [c](../c/bank5/boss-sound-door-face.c#L31)]
- Room refill: an ordinary room refills once six other ids have been added to the room history after its own (see "At a glance": an id already in the ring is not added again, so the count is of additions, not of rooms walked through); Manhandla, Gohma, Gleeok and the rupee stash never come back. `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)], `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)]
- No room id of this level is special-cased by the code; the only tests by value that apply here are the cellar layouts `$3E`/`$3F` and the statue layouts `$23`/`$24`. [mechanics.md](mechanics.md) "Special-cased rooms". `Mode9Cellar_Init_LayOutCellar` [[asm](../asm/bank5/layout-room-ow.asm#L418) · [c](../c/bank5/layout-room-ow.c#L249)], [`Statue_RoomLayoutIds`](../asm/bank4/statues.asm#L45)

# Second quest

- In Q2 the dungeons are loaded from a different level block, so the level entered with `CurLevel` = 8 is another dungeon: its rooms are in [docs/levelblock-uw-7to9-q2.md](levelblock-uw-7to9-q2.md) and its patched level info (shown as LEVEL-7, start room `$79`, Triforce room `$1B`, boss room `$1C`) in [docs/levelinfo.md](levelinfo.md). [`Level_BlockUW7to9Q2`](../asm/bank6/level-blocks-common-data.asm#L82), [`Quest_Q2LevelInfoPatch8`](../asm/bank6/quest2-replacements.asm#L170)
- Its overworld entrance is the tree of room `$6C`, not `$6D`. This document covers the first quest only. `Secret_IsForOtherQuest` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L331) · [c](../c/bank4/rock-wall-tree-secrets.c#L220)]

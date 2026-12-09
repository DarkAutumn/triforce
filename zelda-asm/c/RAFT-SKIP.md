# The raft skip: Dungeon 4 from room $46 without the raft

Dungeon 4's entrance is on the island in overworld room `$45`, reached normally with the raft. The raft skip
gets there from room `$46`, one screen east, by leaving the cave of `$46` and carrying the cave's exit flag
across two screen edges. The game then treats the walk into `$45` as a way out of the ground, and puts Link
on the dungeon entrance.

Credit: the trick was found by Schicksal (Famicom version, October 22, 2025) and shown in the runner's own
video (not linked here). The runner's explanation, summarized in "The runner's explanation, checked", is
from that video. Everything below is for the NES ROM (PRG0). It was reproduced there frame by frame with
block clips only (no damage boosts), with controller input only from the cave exit to Dungeon 4. The RAM
values are from that run (trace). The general rules of the screen wrap and of the grid-point skip are in
[mechanics.md](../docs/mechanics.md#screen-wrap-overworld), `# Screen wrap (overworld)` and
`# Grid-point skip: block clip, ladder clip and their run-up`.

Video of this NES run: <https://youtu.be/YT0e0OXPoH8> (47 seconds; the buttons held are drawn top right).
Before it, the inventory was set to the wooden sword and the blue candle (no raft) and Link was left with
half a heart. The video opens on his death in room `$67` and the CONTINUE, then walks him from room `$77`
to `$46` and does the trick from the cave exit into Dungeon 4, by controller input only.

Contents
- [What the trick does](#what-the-trick-does)
- [Terms](#terms)
- [The inputs](#the-inputs)
- [Why it works](#why-it-works)
  - [1. The flag: `UndergroundExitType`](#1-the-flag-undergroundexittype)
  - [2. Out of the cave: the exit position](#2-out-of-the-cave-the-exit-position)
  - [3. The only clear while walking](#3-the-only-clear-while-walking)
  - [4. How the grid offset counts](#4-how-the-grid-offset-counts)
  - [5. The tap: the reversal rule rewrites the offset](#5-the-tap-the-reversal-rule-rewrites-the-offset)
  - [6. Between grid points nothing is tested](#6-between-grid-points-nothing-is-tested)
  - [7. The wrap past the right edge](#7-the-wrap-past-the-right-edge)
  - [8. The room change with the flag set: the teleport](#8-the-room-change-with-the-flag-set-the-teleport)
  - [9. Into Dungeon 4](#9-into-dungeon-4)
  - [10. Damage boosts work too](#10-damage-boosts-work-too)
- [The runner's explanation, checked](#the-runners-explanation-checked)

## What the trick does

The rooms, from the room attributes (exit position X = attribute A high nibble, Y = (attribute F bits
2-0) * `$10` + `$4D`):

| room | what is there | exit position |
|---|---|---|
| `$46` | The east shore of the lake: land only at X `$70`-`$8F` (all rows from Y `$90` down) and on rows Y `$90`-`$AF` from X `$70` to the east edge. Trees from X `$90` on the rows below. A burnable tree (tile object `$64`) at (`$90`, `$B0`). Its secret is the shop cave (`$1F`). A Zora. | (`$80`, `$AD`): beside the tree |
| `$45` | The island: Dungeon 4's entrance, tile `$24` at (`$80`, `$88`)-(`$8F`, `$8F`) | (`$80`, `$7D`): standing on the entrance |

1. In `$46`, burn the tree with the candle: Link walks to (`$70`, `$AD`), one frame of Right turns him (X
   `$72`), B lights the fire, and the tree becomes stairs when the fire is about to go out
   (`Tree_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L249) · [c](bank4/rock-wall-tree-secrets.c#L151)]).
   Walk onto the stairs: the cave.
2. Leave the cave by its bottom edge as soon as the text lets Link move. He comes back at `$46`'s exit
   position (`$80`, `$AD`) with `UndergroundExitType` = 1.
3. Move without ever completing a grid step: one perpendicular tap per 8-pixel cell. Go up to an open row,
   east along it, past the right edge without the edge test, and on until X wraps to `$00`.
4. Left at X `$00`: the room changes to `$45` with the flag still set. Link is placed at `$45`'s exit
   position, which is the dungeon entrance.
5. One step down (the flag clears), one step up: Dungeon 4.

## Terms

- Grid offset: `ObjGridOffset` (`$394`), the signed count of pixels Link has moved since his last grid point.
  His grid is 8 pixels, half a 16-pixel square.
- Fraction: `ObjPosFrac` (`$3A8`), the sub-pixel byte. Link's q-speed `$60` is 1.5 pixels a frame: the fraction
  alternates `$00`/`$80` and he moves 1, 2, 1, 2 pixels.
- The flag: `UndergroundExitType` (`$5A`).
- Tap: one frame holding only a direction perpendicular to Link's heading, less than 4 pixels from the grid
  point he left (section 5). It is the runner's "block clip": the input that lets Link cross a grid point with
  no frame starting on it, so nothing tested there is tested (a solid block, the screen edge).
- Modes (`GameMode`, `$12`): 2 and 3 load a level, 4 enter a room, 5 play, 6 leave a room, 7 scroll to the next
  room, 8 the continue menu, `$A` leave a cave, `$B` in a cave, `$10` stairs, `$11` death.

## The inputs

From the first play frame after the cave exit (frame 0 below; Link at (`$80`, `$AD`), facing down, offset 0,
fraction 0, `UndergroundExitType` 1). Frames are counted from there. "Tap" is one frame holding only a
direction perpendicular to Link's heading: Right+Up counts as Right. Only one direction may be held when Link
leaves a grid point, or the tap is ignored (`Link_GoStraight`, section 5). RAM after each frame: X `$70`,
Y `$84`, dir `$98`, off = `ObjGridOffset` `$394`, frac = `ObjPosFrac` `$3A8`, UET = `UndergroundExitType`
`$5A`. Room `$46`, mode 5 throughout until frame 147.

| frames | inputs | after: X, Y, off, frac, UET | what it does |
|---|---|---|---|
| 1-7 | Up 2, Left (tap), Up 4 | `$80`, `$A5`, `$00`, `$80`, 1 | One cell up. At frame 3 the tap turns Y `$AA` / off `$FD` (-3) into off `$06` (+5, then +6 after the pixel back). Link then counts down to 0 at Y `$A5`. |
| 8-14 | Right 2, Up (tap), Right 4 | `$88`, `$A5`, `$00`, `$00`, 1 | One cell right (the tap at off +3). |
| 15-21 | Up 2, Left (tap), Up 4 | `$88`, `$9D`, `$00`, `$80`, 1 | One cell up, onto row `$9D`, which is open to the east edge (row `$AD` has trees from X `$A0`). |
| 22-109 | Right 2, Up, then (Right 6, Up, Right 6, Up, Right 7, Up) three times, then Right 6, Up, Right 6, Up, Right 5 | `$E8`, `$9D`, `$00`, `$80`, 1 | East along row `$9D`, one tap per cell. |
| 110-124 | Up 2, Left, Up 6, Left, Up 5 | `$E8`, `$8D`, `$00`, `$00`, 1 | Two cells up. This puts the fraction at `$00` for the wrap (at `$9D` it was `$80`). |
| 125-127 | Right 2, Up (tap) | `$E9`, `$8D`, `$F9`, `$80`, 1 | The wrap tap at X `$EB`, off +3. |
| 128-134 | Right 6, Up (tap) | `$F1`, `$8D`, `$F9`, `$00`, 1 | Frame 132: X `$EF` off -1 to X `$F1` off +1. No frame starts on X `$F0`. Tap at X `$F2`. |
| 135-142 | Right 7, Up (tap) | `$FA`, `$8D`, `$FA`, `$00`, 1 | Frame 139: grid point X `$F8` at off 0 (the tile there is land), no reset. Tap at X `$FB`. |
| 143-146 | Right 4 | `$00`, `$8D`, `$00`, `$00`, 1 | X wraps `$FE` to `$00`, off 0. The tile ahead (X `$10`) is water: more Right stands still. |
| 147 | Left | `$00`, `$8D`, `$00`, `$00`, 1; mode 6 | The left edge test fires: X = `$00` is the left bound. |
| 148-250 | none | room `$45`, mode 4: `$80`, `$7D`, dir 4, off `$00`, UET 1 | The scroll (mode 7). On frame 250 mode 4 places Link at `$45`'s exit position. |
| 251-252 | none | `$80`, `$7D`, `$00`, `$00`, 1; mode 5 | Play: Link stands on the entrance, nothing happens. |
| 253-258 | Down 6 | `$80`, `$85`, `$00`, `$00`, 0 | One full step. On frame 258 the offset reaches +8 and is reset; UET is cleared. |
| 259-263 | Up 5 | `$80`, `$7D`, `$00`, `$80`, 0; mode `$10`, `CurLevel` 4 | One full step back. The reset and the entrance check happen in the same frame. |

The sequence per frame in the row phase, e.g. frames 22-32 (X, off, frac): `$8A` `$02` `$00`, `$8B` `$03`
`$80`, tap: `$8A` `$FA` `$00`, `$8B` `$FB` `$80`, `$8D` `$FD` `$00`, `$8E` `$FE` `$80`, `$90` `$00` `$00`
(a grid point reached at 0), `$91` `$01` `$80`, `$93` `$03` `$00`, tap: `$91` `$F9` `$80`, `$93` `$FB`
`$00` ... From a grid point the offset goes 0, +2, +3 or 0, +1, +3, and after a skipped grid point +1, +2;
the tap turns it into -6 or -7, it counts back up through 0, and it never reaches +8.

Control (trace): without the two-cell climb at X `$E8` (row `$9D`, fraction `$80` there) the same taps land
Link exactly on X `$F0` at offset 0. The right edge test fires, and he is placed at room `$47`'s exit position
(`$B0`, `$9D`), `UndergroundExitType` still 1.

## Why it works

### 1. The flag: `UndergroundExitType`

`UndergroundExitType` (`$5A`) is nonzero while Link is leaving a cave or cellar (1) or a dungeon (2). Inside
an overworld cave it is 1 from the cave's set-up on.

The cave's init (modes `$B` and `$C`, submode 7) lays out the cave room and places Link at the entrance
(`$70`, `$DD`), facing up, with a walk-in of 8 pixels. Its last store sets `UndergroundExitType` to 1. The
flag stays 1 for the whole stay, because the only clear reachable on foot (section 3) is in mode 5 and the
cave is mode `$B` (trace: 1 from the cave's first frame to the exit).

`ModeBCave_Init_Sub7_EnterCave` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L104) · [c](bank1/modeb-cave-save-sprites.c#L59)]
```c
void ModeBCave_Init_Sub7_EnterCave(void)  /* clobbers X */
{
    u8 submode = GameSubmode;
    Room_EnterCommon();
    Obj_ResetWeaponSlotsAndLadder();

    ObjX[Link_Id] = CaveEntranceX;
    ObjY[Link_Id] = CaveEntranceY;
    /* Save_FileBChecksums: the next six code bytes are also save file B's checksums (see below). */
    ObjDir[Link_Id] = Dir_Up;
    Link_EndMoveAndAnimate(Unused);
    Room_RunEntryTasks_SetBounds();

    GameSubmode = submode;
    IsUpdatingMode = false;
    GameSubmode++;
    ObjGridOffset[Link_Id] = CaveWalkInOffset;
    UndergroundExitType = UndergroundExit_Cave;
}
```

### 2. Out of the cave: the exit position

In the cave, Link leaves by its bottom edge. The cave calls the edge test `Link_CheckScreenEdge` (section 7)
directly, without the offset-0 gate of the overworld: when it fires it adds 1 to `GameMode` and clears
`IsUpdatingMode`. The cave's edge check sees that and replaces the mode with `$A`, keeping `RoomId`. Mode
`$A` leads back to the room through mode 4. Nothing on the way touches `UndergroundExitType` (trace: Down
held from the cave's first play frame; Link cannot move while the text is written, walks down as soon as it
is done, and mode `$A` starts 198 frames after the cave's first play frame with the flag 1).

`Warp_CheckCaveEdgeExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L209) · [c](bank5/cave-cellar-exits.c#L145)]
```c
void Warp_CheckCaveEdgeExit(void)
{
    Link_CheckScreenEdge();
    if (!IsUpdatingMode)
        ModeALeaveCellar_GoFromCave();
}
```

`ModeALeaveCellar_GoFromCave` [[asm](../asm/bank5/cave-cellar-exits.asm#L178) · [c](bank5/cave-cellar-exits.c#L106)]
```c
void ModeALeaveCellar_GoFromCave(void)
{
    GameMode = Mode_LeaveCellar;
    Mode_EndPrepareMode();              /* falls in */
}
```

Mode 4's init enters the room in submode 0 through `Room_EnterCommon`. With `UndergroundExitType` nonzero
in the overworld, Link is put at the room's exit position:
- X = attribute A AND `$F0`;
- Y = (attribute F AND 7) * `$10` + `$4D`;
- facing down, grid offset 0.

If he went down by the opening (`UndergroundEntranceTile` = `$24`), he starts `$10` lower and rises. By
stairs (any other tile) he appears there at once.

`Mode4Enter_Init` [[asm](../asm/bank5/enter-room.asm#L65) · [c](bank5/enter-room.c#L67)]
```c
void Mode4Enter_Init(void)
{
    u8 submode = GameSubmode;
    if (submode == EnterInit_Enter) {
        Room_EnterCommon();
        return;
    }
    /* ... submodes 1-3: the dark-room redraw and the fade-in, then back to submode 0 ... */
}
```

`Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](bank5/enter-room.c#L148)]
```c
void Room_EnterCommon(void)
{
    Sprite_DrawBetweenRooms();
    Link_ResetStateAndClock();              /* Link's state = 0; clock off */
    Util_ClearRam0300UpTo(PerRoomRamLastPage, PerRoomRamLastLow);  /* per-room object arrays, room variables */
    TriggeredDoorCmd = DoorCmd_None;
    TriggeredDoorDir = Dir_None;
    RoomAttrsF = LevelBlockAttrsF[RoomId];
    Obj_ResetWeaponSlotsAndLadder();

    u8 grid_offset;
    if (UndergroundExitType != 0) {
        /* Out of a cave, dungeon or cellar. Leaving a cellar inside a dungeon, Link's position is left alone. */
        if (CurLevel == Level_Overworld) {
            ObjX[Link_Id] = LevelBlockAttrsA[RoomId] & ExitColumnMask;
            u8 exit_y = (u8)((LevelBlockAttrsF[RoomId] & ExitRowMask) << ExitRowShift) + ExitRowTopY;
            ObjY[Link_Id] = exit_y;
            /* By stairs Link appears at the exit; by the opening he starts below it and walks up (the mode 4
             * update moves him 1 pixel every 4 frames until ObjY = StairsTargetY). */
            if (UndergroundEntranceTile == EntranceTile) {
                StairsTargetY = exit_y;
                ObjY[Link_Id] = exit_y + WalkOutDistance;
                EffectRequest = Sfx_Stairs;
            }
        }
        ObjDir[Link_Id] = Dir_Down;
        DoorwayDir = Dir_None;
        grid_offset = 0;
    } else {
        /* From the next room: Link's direction is the way he travelled. */
        /* ... the door behind him closes ... */

        if (CurLevel == Level_Overworld) {
            grid_offset = 0;                    /* Link stays where the scroll left him */
        } else {
            /* ... dungeon: the walk-in past the door ... */
        }
    }
    ObjGridOffset[Link_Id] = grid_offset;   /* signed walk-in distance */
    /* ... the room's monsters and tile object ... */
}
```

The test is `UndergroundExitType != 0` and nothing else: the routine does not ask how Link got into the
mode. A walk out of a cave and a room change by the screen edge both come here with the flag set, and both
get the exit position (section 8).

The burned tree is stairs (`Secret_RevealAndFlagStairsObj`, tile `$70`; the tile under Link was `$71`), so
mode 4 ends on its first update.

`Mode4Enter_StepOutside` [[asm](../asm/bank7/update-mode-dispatch.asm#L247) · [c](bank7/update-mode-dispatch.c#L221)]
```c
void Mode4Enter_StepOutside(void)
{
    if (CurLevel != Level_Overworld || UndergroundEntranceTile != Tile_Black) {
        Mode_GoToNext_PlayLevelSong();
        return;
    }
    Link_AnimateAndDrawBehindBackground();
    if ((FrameCounter & RiseFrameMask) != 0)
        return;
    ObjY[Link_Id]--;
    if (ObjY[Link_Id] == StairsTargetY)
        Mode_GoToNext_PlayLevelSong();
}
```

Trace: back in `$46` at (`$80`, `$AD`), offset 0, `UndergroundExitType` 1, `UndergroundEntranceTile` `$71`.

### 3. The only clear while walking

`Link_EndMoveAndAnimate` runs after Link's move every frame. In modes 5 and 7 up, an offset that is a
nonzero multiple of 8 is a finished step: it becomes 0. Only then, and only in mode 5, is
`UndergroundExitType` cleared. An offset that comes back to 0 by counting does not clear it. Note also the
order: the reset comes before `Warp_CheckUnderLink`, in the same frame (section 9).

Two other routines store 0 in the flag; neither runs in this trick:
- the continue menu's init, `Mode8Continue_Init` [[asm](../asm/bank5/mode-inits-obj-lists.asm#L49) · [c](bank5/mode-inits-obj-lists.c#L25)], so a death
  clears it (trace: standing still at `$46`'s exit, the Zora's third shot killed Link; the flag stayed 1 through
  the death and became 0 on mode 8's first init frame);
- the recorder's whirlwind when it picks Link up,
  `Whirlwind_Update_Full` [[asm](../asm/bank1/whirlwind.asm#L99) · [c](bank1/whirlwind.c#L65)].

Between the cave exit and Dungeon 4 Link neither dies nor plays the recorder.

`Link_EndMoveAndAnimate` [[asm](../asm/bank7/link-animate-ladder.asm#L150) · [c](bank7/link-animate-ladder.c#L163)]
```c
u8 Link_EndMoveAndAnimate(u8 caller_x /*X*/)  /* returns X */
{
    if (WhirlwindTeleportingState != 0)
        return caller_x;  /* a branch to an RTS of walker-collision; inlined here: asm:Walker_FaceUnblockedDir_Return */

    /* Modes 0-4 and 6 leave the grid offset alone (modes 4 and 6 walk Link until it reaches 0 or a limit). */
    if (GameMode != Mode_LeaveRoom && GameMode >= Mode_Play) {
        u8 offset = ObjGridOffset[Link_Id];
        if (offset != 0 && (offset & LinkGridStepMask) == 0) {
            /* A finished step: Link is on the next grid point. */
            ObjGridOffset[Link_Id] = 0;
            offset = 0;
            if (GameMode == Mode_Play)
                UndergroundExitType = 0;
        }
        if (offset == 0 && GameMode == Mode_Play)
            CheckLadderRoom();
    }

    /* Mode 5: stairs, a cave or a level entrance under Link. His ObjCollidedTile is kept across it
     * (Warp_CheckUnderLink does its own tile lookup). */
    if (GameMode == Mode_Play) {
        u8 collided_tile = ObjCollidedTile[Link_Id];
        Warp_CheckUnderLink(Link_Id);
        ObjCollidedTile[Link_Id] = collided_tile;
    }
    /* ... animation and drawing ... */
}
```

So the whole trick comes down to one rule: from the cave exit to the left edge of `$46`, Link's walking move
must never leave his offset at +8 or -8.

### 4. How the grid offset counts

Link's grid is 8 pixels (half a 16-pixel square). His q-speed `$60` (1.5 pixels a frame) is added to (right,
down) or subtracted from (left, up) `ObjPosFrac` four times a frame. Each carry or borrow is a pixel, counted in
`ObjGridOffset`: +1 right or down, -1 left or up. At +8 or -8 a pixel is withheld, so a normal step stops
exactly at the limit, and section 3 then resets it. The fraction alternates `$00`/`$80`, so Link moves 1, 2,
1, 2 pixels: 2 when the fraction is `$80` or more going right or down, below `$80` going left or up.

`Obj_AddQSpeedToPosFrac` [[asm](../asm/bank1/qspeed-direction-math.asm#L52) · [c](bank1/qspeed-direction-math.c#L19)]
```c
bool Obj_AddQSpeedToPosFrac(u8 obj_index /*X*/)
{
    u16 sum = ObjPosFrac[obj_index] + ObjQSpeedFrac[obj_index];
    ObjPosFrac[obj_index] = (u8)sum;
    bool pixel = sum > 0xFF;                     /* the carry out of the fraction */

    u8 offset = ObjGridOffset[obj_index];
    if (offset == PositiveGridCellSize || offset == NegativeGridCellSize)
        pixel = false;
    ObjGridOffset[obj_index] = offset + pixel;
    return pixel;
}
```

`Obj_SubQSpeedFromPosFrac` [[asm](../asm/bank1/qspeed-direction-math.asm#L94) · [c](bank1/qspeed-direction-math.c#L39)]
```c
bool Obj_SubQSpeedFromPosFrac(u8 obj_index /*X*/)
{
    u8 frac = ObjPosFrac[obj_index], speed = ObjQSpeedFrac[obj_index];
    ObjPosFrac[obj_index] = frac - speed;
    bool no_borrow = frac >= speed;              /* the carry after SBC */

    u8 offset = ObjGridOffset[obj_index];
    if (offset == PositiveGridCellSize || offset == NegativeGridCellSize)
        no_borrow = true;
    ObjGridOffset[obj_index] = offset - !no_borrow;
    return no_borrow;
}
```

`Obj_MoveByQSpeed` [[asm](../asm/bank7/walker-move.asm#L244) · [c](bank7/walker-move.c#L142)]
```c
void Obj_MoveByQSpeed(u8 obj_index /*X*/)
{
    /* The grid cell sets the offset limits the steps obey: +cell and -cell. */
    u8 cell = (obj_index == Link_Id) ? LinkGridCell : WalkerGridCell;
    PositiveGridCellSize = cell;
    NegativeGridCellSize = (u8)-cell;

    if (MovingDir == Dir_None)
        return;              /* no movement; fraction and grid offset untouched */

    for (int step = 0; step < QSpeedSubSteps; step++)
        ApplyQSpeedToPosition(obj_index);
}
```

### 5. The tap: the reversal rule rewrites the offset

Between grid points the held direction is reduced to one bit and compared with `ObjDir`:
- the opposite direction turns Link round, with the offset **unchanged**;
- a perpendicular direction, while Link is less than 4 pixels out and still heading away from the grid point
  he left, reverses him and **rewrites** the offset for the new heading: negative n becomes 8 + n, positive n
  becomes n - 8.

`Link_ModifyDirOnGridLine` [[asm](../asm/bank5/link-handle-input.asm#L338) · [c](bank5/link-handle-input.c#L208)]
```c
void Link_ModifyDirOnGridLine(void)
{
    if (ObjInputDir[Link_Id] == Dir_None)
        return;     /* a branch to Link_InitSpeed's RTS */

    u8 input_index;
    Dir_GetOpposite(ObjInputDir[Link_Id], &input_index);
    u8 dir = Dir_ReverseIndexToDir[input_index];

    if (dir == ObjDir[Link_Id]) {
        Link_InitSpeed();
        return;
    }
    u8 both = dir | ObjDir[Link_Id];
    if (both == Dir_Horizontal || both == Dir_Vertical) {
        Link_SetDirAndInputDir(Dir_ReverseIndexToDir[input_index]);
        return;
    }

    /* Perpendicular. */
    if (Link_GoStraight != 0) {
        Link_InitSpeed();
        return;
    }
    u8 offset = ObjGridOffset[Link_Id];
    u8 distance = Math_Abs(offset, offset & SignBit);
    u8 facing_index;
    ReversedDir = Dir_GetOpposite(ObjDir[Link_Id], &facing_index);
    if (distance >= HalfLinkGridCell)
        return;

    bool heading_backward = ObjDir[Link_Id] & Dir_Backward;
    bool offset_negative = ObjGridOffset[Link_Id] & SignBit;
    if (heading_backward != offset_negative)
        return;     /* already heading back to the grid point he left */

    ObjDir[Link_Id] = ReversedDir;
    /* The same position seen from the other heading: 8 + n for a negative n, n - 8 for a positive one. */
    offset = ObjGridOffset[Link_Id];
    u8 base = (offset & SignBit) ? LinkGridCell : (u8)-LinkGridCell;
    NegatedOffset = Math_Negate(offset);
    ObjGridOffset[Link_Id] = base - NegatedOffset;
}
```

Walking right from a grid point G, Link is at +3 three pixels later. A perpendicular tap reverses him there.
The offset becomes -5 and he steps back 1 or 2 pixels (-6 or -7). The next frame of Right is "the opposite of
`ObjDir`": he turns back with the offset unchanged. It now counts -6, ... 0, +1, ... It is measured from the
grid point G + 8 ahead of him, which he reaches at offset 0 (or passes from -1 to +1). After the tap the
limit -8 is 1 or 2 pixels behind him and +8 is a whole cell ahead, so another tap at +2 or +3 in the next cell
starts the same again. One tap per cell, and his walking move never ends on +8 or -8. Section 3 never clears
the flag.

Three details from the trace:
- The tap must come at +3, or at +2 when the reversing frame moves only 1 pixel. From +2 a 2-pixel step back
  would reach -8, and from +1 any step back would.
- The tap is one frame. Held a second frame, the perpendicular direction does not turn Link back (at 6 or 7
  pixels the rule returns), so he walks on backward into the -8 limit and the flag is cleared (trace: X `$82`
  off -6, Up again: X `$80` off 0, `UndergroundExitType` 0). Once a frame of the forward direction has
  turned him back, a held perpendicular direction does nothing while the offset is negative (its sign
  disagrees with his heading). From +1 to +3 in the next cell it is the next tap, and at 0 it turns him.
- The tap frame must hold only the perpendicular direction when Link heads left or right: the held bits are
  reduced to one in the order right, left, down, up, so Right+Up reads as Right (trace: at X `$83` off +3,
  Up+Right: X `$85` off +5, no reversal; the flag cleared at X `$88`). Heading up or down, Up or Down may
  stay held. And Link must leave the last grid point with one direction held: a diagonal there sets
  `Link_GoStraight`, and the next perpendicular frame is ignored (trace: at (`$80`, `$A5`), Up+Right for 2
  frames: Link goes up with `Link_GoStraight` 1; Right at off -3 does nothing, and he walks on to -8, flag
  cleared).

### 6. Between grid points nothing is tested

On a frame that starts with offset nonzero, neither the tile ahead nor the screen edge is tested. In this
run the row legs test only these grid points (frames that start at offset 0 with Right held): X `$80`
(row `$A5`), `$88`, `$90`, `$A0`, `$A8`, `$B8`, `$C0`, `$D0`, `$D8` (row `$9D`), `$E8` and `$F8` (row `$8D`).
The tile tested at each is land. With one tap per cell the cadence crosses every third grid point from -1 to
+1 with no frame on it: `$98`, `$B0`, `$C8`, `$E0` and `$F0` are never tested. At X `$00` the frame that
starts at offset 0 holds Left (frame 147).

`Walker_CheckTileCollision` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L89) · [c](bank7/walker-collision-screen-edge.c#L33)]
```c
void Walker_CheckTileCollision(u8 walker_index /*X*/)
{
    if (walker_index == Link_Id) {
        if (DoorwayDir != Dir_None) {
            Walker_AcceptMovingDir(walker_index);
            return;
        }
        if (DoorwayResult & DoorBlocks)
            return;
    }
    if (ObjGridOffset[walker_index] != 0)
        return;

    AltDirStep = 0;
    if (MovingDir != Dir_None) {
        Walker_TestTileAhead(walker_index);
        return;
    }
    /* ... monsters only ... */
}
```

### 7. The wrap past the right edge

The edge test needs Link's coordinate to **equal** the bound (`$F0` right, `$00` left), on a frame that starts
at offset 0. After a tap, Link heading right counts -1 to +1 across X `$F0` if that frame is a 2-pixel frame.
That needs the fraction `$80` there, which a fraction of `$00` at the grid point `$E8` gives (X `$EF` off -1
to X `$F1` off +1). No frame starts on `$F0`, and the overworld has no other bound for Link. X goes on to
`$F8` (a grid point at offset 0, tile under him: land) and wraps from `$FE` to `$00`. Two more taps keep the
offset from reaching +8 on the way. At X `$00` the offset is 0. The tile tested ahead (X `$10`) is water,
so Right holds him there. Left then meets the left bound: X = `$00`.

`Link_CheckScreenEdge` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L243) · [c](bank7/walker-collision-screen-edge.c#L185)]
```c
void Link_CheckScreenEdge(void)
{
    u8 coord = ObjY[Link_Id];
    if (ObjInputDir[Link_Id] == Dir_None)
        return;     /* asm: via Link_CheckScreenEdge_ReturnX0 */
    u8 dir_index;
    Dir_GetOpposite(ObjInputDir[Link_Id], &dir_index);
    if (!(Dir_ReverseIndexToDir[dir_index] & Dir_Vertical))
        coord = ObjX[Link_Id];
    EdgeCoord = coord;
    if (EdgeCoord != Link_ScreenEdgeBounds[dir_index])
        return;
    ObjDir[Link_Id] = Dir_ReverseIndexToDir[dir_index];    /* face the single input direction */
    Mode5Play_GoToNextMode();   /* falls in */
}
```

`Mode5Play_GoToNextMode` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L281) · [c](bank7/walker-collision-screen-edge.c#L209)]
makes mode 5 into mode 6 (leave the room). Nothing in it, or in the scroll, touches `UndergroundExitType`.

The runner's other way into the wrap, "1 frame right, sword clip", does not work at this edge on the NES ROM.
One frame of Right from the grid point X `$E8` leaves Link at X `$E9`, offset +1. That X is in the outer
border band, where new buttons are cleared, so A does nothing and Link does not swing. The Up of Up+A is then
a tap at +1: it reverses him into -8, the offset is reset and the flag cleared. Right then takes him onto X
`$F0` at offset 0 and into `$47` by an ordinary room change (trace: from (`$E8`, `$8D`) with fraction `$00`,
Right 1, Up+A: X `$E8`, offset 0, `ObjState` 0, `UndergroundExitType` 0).

`Link_MaskInputInBorder` [[asm](../asm/bank5/border-input-mask.asm#L119) · [c](bank5/border-input-mask.c#L68)]
clears the new buttons in the band. Its outer overworld bounds are `$D6` (down), `$45` (up), `$E9` (right)
and `$07` (left).

### 8. The room change with the flag set: the teleport

Leaving by the screen edge, mode 6's init draws Link, banks the room's kills, and in the overworld sets the
walk-out distance to 0. It does not look at `UndergroundExitType`.

`Mode6Leave_Init` [[asm](../asm/bank5/mode3-mode6-init.asm#L214) · [c](bank5/mode3-mode6-init.c#L184)]
```c
void Mode6Leave_Init(void)
{
    Link_ResetStateAndClock();
    Sprite_DrawBetweenRooms();
    if (CurLevel != Level_Overworld)
        Sprite_WriteBlankPrioritySprites();
    Link_EndMoveAndAnimateBetweenRooms();   /* draws Link in the overworld; returns at once in a dungeon */
    RoomHistory_SaveKillCount();

    u8 offset_index = NoWalkOut;
    if (CurLevel != Level_Overworld) {
        u8 facing_right_down;
        u8 door_type = Door_GetPassedType(&facing_right_down);
        if ((door_type & DoorType_Mask) == DoorType_FalseWall)
            Tune1Request = Tune_Secret;
        door_type &= DoorType_Mask;
        if (door_type >= DoorType_FalseWall && door_type < DoorType_Locked)
            offset_index = facing_right_down;   /* Link crosses the wall */
    }
    ObjGridOffset[Link_Id] = Mode6Leave_LinkGridOffsets[offset_index];
    Room_RunEntryTasks();
    Obj_ResetWeaponSlotsAndLadder();        /* falls in */
}
```

Modes 6 and 4 share one update. With the flag set it does not walk Link but runs `Mode4Enter_StepOutside`
(section 2). The tree's entrance tile is stairs, so each of the two modes ends at once with the level song
requested: this is the music restart (trace: `SongRequest` = `$01`, the overworld song, on the frame mode 6
ends and again on the first play frame in `$45`).

`Mode4Enter_UpdateEnterOrLeave` [[asm](../asm/bank7/update-mode-dispatch.asm#L197) · [c](bank7/update-mode-dispatch.c#L177)]
```c
void Mode4Enter_UpdateEnterOrLeave(void)
{
    if (UndergroundExitType != 0) {
        Mode4Enter_StepOutside();
        return;
    }
    u8 offset = ObjGridOffset[Link_Id];
    if (offset == 0 || offset == LinkGridLimit || offset == (u8)-LinkGridLimit) {
        Mode_GoToNext_ResetGridOffset();
        return;
    }
    ObjInputDir[Link_Id] = ObjDir[Link_Id];
    MovingDir = ObjDir[Link_Id];
    Obj_MoveByQSpeed(Link_Id);
    Link_EndMoveAndAnimateInRoom();
}
```

`Mode_GoToNext_PlayLevelSong` [[asm](../asm/bank7/update-mode-dispatch.asm#L225) · [c](bank7/update-mode-dispatch.c#L198)]
```c
void Mode_GoToNext_PlayLevelSong(void)
{
    SongRequest = Song_LevelRequests[CurLevel];
    Mode_GoToNext_ResetGridOffset();    /* falls in */
}
```

After the scroll (mode 7), mode 4's init enters `$45` through `Room_EnterCommon` (section 2)
with `UndergroundExitType` still 1. That is the way out of the ground, so Link is put at `$45`'s exit
position, (`$80`, `$7D`), facing down, offset 0, not where the scroll left him (trace: X `$F0`, Y `$8D` at
the end of the scroll, then (`$80`, `$7D`) once mode 4's init has entered the room, the frame before play).

Every overworld room has such a position in its attributes. Of the 36 first-quest rooms with no cave or
level, 34 have it at (`$00`, `$4D`), the top-left corner of the play area (`$31` and `$3B` do not).

### 9. Into Dungeon 4

The entrance check runs from `Link_EndMoveAndAnimate` (section 3) in mode 5. It returns unless:
- `UndergroundExitType` = 0 and the grid offset is 0;
- X is a multiple of `$10` and the low nibble of Y is `$D`.

Then it reads the tile at (X, Y + `$0B`), the lower left tile of the square Link stands on. In the
overworld, `$24` (the black opening), `$88` or the stairs `$70`-`$73` start the stairs mode. The room's
cave index (attribute B bits 7-2) picks the destination: below `$10` it is a level number, 4 for room
`$45`.

`Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](bank5/warps-stairs-caves.c#L42)]
```c
void Warp_CheckUnderLink(u8 link_index /*X*/)
{
    if ((UndergroundExitType | ObjGridOffset[Link_Id]) != 0)
        return;     /* a branch to Warp_CheckUnderLink_Return */

    if (CurLevel == Level_Overworld && RoomId == Room_Level6Entrance) {
        if (ObjX[Link_Id] & HalfSquareMask)
            return;
    } else if (ObjX[Link_Id] & SquareMask) {
        return;
    }
    if ((ObjY[Link_Id] & SquareMask) != SquareRowY)
        return;

    Tile_GetUnderObj(link_index);
    u8 tile = ObjCollidedTile[Link_Id];
    if (CurLevel == Level_Overworld) {
        Warp_HandleOW(tile);
        return;
    }
    /* ... dungeon stairs: the cellar ... */
}
```

`Warp_HandleOW` [[asm](../asm/bank5/warps-stairs-caves.asm#L178) · [c](bank5/warps-stairs-caves.c#L127)]
```c
void Warp_HandleOW(u8 tile /*A*/)
{
    UndergroundEntranceTile = tile;
    if (tile != OpeningTile && tile != WaterfallFootTile) {
        if (tile < StairsFirstTile || tile >= StairsEndTile)
            return;
        ObjCollidedTile[Link_Id] = StairsFirstTile;
    }

    RoomHistory_SaveKillCount();
    u8 cave_index_shifted = LevelBlockAttrsB[RoomId] & CaveIndexMask;
    if (cave_index_shifted < FirstCaveIndexShifted) {
        CurLevel = cave_index_shifted >> CaveIndexShift;
        LevelEntranceRoomId = RoomId;   /* mode 3 puts Link back here when the OW is loaded again */
        Warp_StartStairsMode(Mode_LoadLevel);
        return;
    }
    Warp_StartStairsMode(cave_index_shifted == ShortcutCaveIndexShifted ? Mode_ShortcutStairs : Mode_Cave);
}
```

`Warp_StartStairsMode` [[asm](../asm/bank5/warps-stairs-caves.asm#L131) · [c](bank5/warps-stairs-caves.c#L85)]
```c
void Warp_StartStairsMode(u8 next_mode /*A*/)
{
    ModeAfterStairs = next_mode;
    if (next_mode != Mode_Cellar) {
        u8 zero = Audio_SilenceAll();
        Tune1Request = zero;
        FluteTimer = zero;
    }
    GameMode = Mode_Stairs;
    Ppu_ClearGrayscaleInMask();
    Mode_EndPrepareMode();
}
```

Link arrives standing on the entrance, but the flag is still 1, so nothing happens. One step down to Y `$85`:
the offset reaches +8, section 3 resets it and clears the flag. Y `$85` is not a `$xD` row, so there is no
entrance there. One step up: on the frame the offset reaches -8, `Link_EndMoveAndAnimate` resets it and then
calls `Warp_CheckUnderLink` with offset 0, flag 0, (`$80`, `$7D`) and tile `$24` under him. Mode `$10`
starts, `CurLevel` becomes 4, and Link sinks into Dungeon 4 (trace: on the 11th moving frame in `$45`, 6
Down and 5 Up; play inside level 4, room `$71`, about 180 frames later).

The same code also explains the first half of the trick. In `$46`, Link at (`$90`, `$AD`) on the burned
tree's stairs: `Warp_HandleOW` records the tile (`$71`) in `UndergroundEntranceTile` and starts the cave
(cave index `$1F`). Coming back out, that recorded tile is what makes `Mode4Enter_StepOutside` end at once
(section 2) and later skip the walk in modes 6 and 4 (section 8). In the same room after the exit, the flag
is what stops Link from going straight back down the stairs: `Warp_CheckUnderLink` returns at its first test.

### 10. Damage boosts work too

The runner also uses Zora shots. A knockback moves Link 4 pixels a frame and keeps his offset itself:
`Shove_MovePixels` zeroes it whenever it reaches a multiple of 8, inside its per-pixel loop. So at the end of
a frame the offset of a knockback is never +8 or -8, and section 3 never clears the flag, however many boosts
(trace: standing still at `$46`'s exit, two Zora hits shoved Link 32 pixels up and 32 down, with offsets -4,
0, -4, 0 ... and 4, 0, 4, 0 ..., `UndergroundExitType` 1 after each).

`Shove_MovePixels` [[asm](../asm/bank7/shove.asm#L129) · [c](bank7/shove.c#L90)]
```c
void Shove_MovePixels(u8 obj_index /*X*/)
{
    PixelsLeft = ShovePixelsPerFrame;
    do {
        u8 dir = ObjShoveDir[obj_index] & Dir_Mask;
        if (ObjGridOffset[obj_index] == 0) {
            Obj_SnapToGrid(obj_index);
            ProbeDir = dir;
            if (Tile_GetAheadOfObj(obj_index) >= RoomFirstUnwalkableTile) {
                Shove_Reset(obj_index);
                return;
            }
        }
        /* ... room bound and person checks ... */

        ShoveStep = (ObjShoveDir[obj_index] & (Dir_Right | Dir_Down)) ? 1 : (u8)-1;
        ObjShoveDistance[obj_index]--;

        /* The grid offset moves with it; back on a grid point (a multiple of $10, for Link of 8) it is 0. */
        u8 offset = ObjGridOffset[obj_index] + ShoveStep;
        ObjGridOffset[obj_index] = offset;
        if ((offset & WalkerGridMask) == 0 || (obj_index == Link_Id && (offset & LinkGridMask) == 0))
            ObjGridOffset[obj_index] = 0;

        if (ObjShoveDir[obj_index] & Dir_Horizontal)
            ObjX[obj_index] += ShoveStep;
        else
            ObjY[obj_index] += ShoveStep;
    } while (--PixelsLeft != 0);
}
```

## The runner's explanation, checked

| the runner said (summarized) | on the NES ROM |
|---|---|
| Entering a cave sets a flag. | Right. It is `UndergroundExitType` = 1, set by the cave's init (inside the cave), not by the walk into the entrance. It is still 1 when Link comes back out (section 1). |
| A screen transition made while the flag is set restarts the music and teleports Link to the destination screen's entrance location. | Right. Modes 6 and 4 run `Mode4Enter_StepOutside` instead of the walk and request the level song each time. `Room_EnterCommon` places Link at the destination's exit position (sections 2, 8). Shown twice: into `$45` at (`$80`, `$7D`), and in the control run into `$47` at (`$B0`, `$9D`). |
| Every overworld screen has one, defaulting to the top left if there's no secret. | Right in effect. Every room has an exit position in attributes A and F. In 34 of the 36 rooms with no cave or level it is (`$00`, `$4D`), the top left. It is data, not a default in code. |
| The flag is not cleared after the teleport. It stays set until Link "moves away", i.e. is aligned to the grid. | Partly. It stays set after the teleport, but not until "aligned": Link stood on grid points at offset 0 many times with the flag set (X `$88`, `$90`, `$F8`, `$00`). Apart from a death or the whirlwind (section 3), it is cleared only on the frame his walking move in mode 5 leaves the offset at +8 or -8, a whole step. |
| The grid offset is kept between -7.5 and 7.5; reaching ±8 resets it to 0 and clears the flag. | Right. The offset counts whole pixels and stays within -7 to +7 between steps; the half is the separate fraction byte `ObjPosFrac` (`$00`/`$80`), so offset and fraction together run from -7.5 to +7.5. |
| Block clips (every half tile) or damage boosts move Link without the grid offset ever reaching ±8. | Right, and "every half tile" is exact: one tap per 8-pixel cell, half a 16-pixel square. The block clip is the tap. One tap does not keep the offset short for good: a cell later it reaches ±8 unless the next tap comes, so every cell needs one. What restarts the count is the reversal rule rewriting +3 to -5 (section 5); only every third grid point is actually skipped (section 6). Boosts: the knockback zeroes the offset itself at multiples of 8 (section 10). |
| A cave with a stairs-walk animation loops it on every transition. | Consistent with the code, not traced. With `UndergroundEntranceTile` = `$24`, mode 6 runs `Mode4Enter_StepOutside`: Link rises 1 pixel every 4 frames until `ObjY` equals `StairsTargetY`, the target of the last exit, wrapping through the top of the screen when he is above it. Mode 4 then places him `$10` below the new room's exit and he rises again. |
| Moving north a little clears the treeline. | Right: from the exit row `$AD`, trees start at X `$A0`; row `$9D` is open to the edge. In the run above Link also climbs from `$9D` to `$8D` at X `$E8`, only to put the fraction at `$00` for the wrap. |
| After the boosts: 1 frame right and a sword clip, or 2 frames right and tap up/down; normal screen scroll; 6 frames right, tap; 7 frames right, tap; hold right against the water; left. | "2 frames right, tap up", "6 frames right, tap up", "7 frames right, tap up", right to X `$00` (more right stands against the water), "left" match the frames above exactly. "Normal screen scroll" is most likely the screen wrap itself: section 7, frames 125-132. The sword variant does not work at this edge on the NES ROM: at X `$E9` A is cleared by the border band, and the Up alone clears the flag (section 7). |

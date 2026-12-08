/* bank4/wizzrobe.c: asm/bank4/wizzrobe.asm as pseudo-C.
 *
 * The Blue Wizzrobe (type $23): walks, teleports through blocks and to random diagonal spots, shoots
 * magic shot $58. The Red Wizzrobe (type $24): appears near Link, shoots magic shot $59, vanishes, on a
 * 208-frame cycle counted down in ObjState. Their shared tile test, shooting, weapon collisions and
 * drawing. Ganon reuses the Blue Wizzrobe's move.
 *
 * Wizzrobe_ObjRedAnimCounter and Wizzrobe_ObjBlueTurnCounter are one byte; so are ObjRemDistance and
 * Wizzrobe_ObjRedFadeCounter.
 */
#include "../zelda.h"

/* The Blue Wizzrobe. */
#define BlueWalkTime          0x10    /* ObjTimer at or above this: walk; below: stand still */
#define BlueChooseTime        1       /* ObjTimer at 1: choose a teleport target */
#define TeleportDistance      0x20    /* frames, 1 pixel a frame on each axis */
#define WalkTimeBits          0x70    /* ObjTimer = Random OR this: $70-$7F or $F0-$FF frames */
#define TurnEverySteps        0x3F    /* turns toward Link when the counter's low 6 bits are 0 */
#define TurnAxisBit           0x40    /* the counter's bit 6: 0 horizontal axis, 1 vertical */
#define TeleportIndexMask     0x03
#define ShootFrameMask        0x1F    /* tries to shoot once in 32 frames */
#define RowMask               0xF0    /* a 16-pixel row or column */

/* The tiles a Blue Wizzrobe teleports through instead of reversing. */
#define TileGroupMask         0xFC

/* The Red Wizzrobe: ObjState counts down; its top two bits pick the handler. */
#define RedStateShift         6
#define RedState_FadeOutStart 0x7F    /* jumps to $4F: the fade-out lasts 16 frames */
#define RedState_FadeOutCut   0x4F
#define RedState_Choose       0xFF    /* picks where to appear */
#define RedState_Shoot        0xB0    /* the 16th solid frame */
#define AppearSideMask        0x03    /* above, below, left or right of Link */
#define AppearOffsetMask      0x0F    /* 2, 3, 4 or 5 squares */
#define LinkRowOffsetY        3       /* Link's Y + 3 is a square's top */
#define AppearMinY            0x5D
#define AppearEndY            0xC4

/* The square grid: X a multiple of $10, Y one less than ... minus 3. */
#define SquareHalf            0x08
#define SquareMask            0xF0
#define SquareRowOffsetY      3

/* Weapons. */
#define SwordAndBombMask      0xF6    /* ObjInvincibilityMask: damage types 1 (sword) and 8 (bomb) hurt */
#define SwordShotSlot         0x0E    /* sword shot or magic shot */
#define WeaponSlotA           0x10    /* bomb or fire */
#define WeaponSlotB           0x11
#define SwordSlot             0x0D

/* Drawing. */
#define AnimFrameShift        2       /* frame image = bit 2 of the counter */
#define FacingUpImages        2       /* images 2 and 3, drawn mirrored */

#define Tune0_MagicShot       0x04    /* Tune0Request */

#define Dir_Horizontal        (Dir_Right | Dir_Left)
#define Dir_Vertical          (Dir_Down | Dir_Up)

/* Scratch bytes. */
#define ShotType        Tmp[0x00]   /* Shooter_ShootLimited: the type to make */
#define LinePart        Tmp[0x00]   /* Wizzrobe_Blue_TryShooting: the monster's row or column */
#define FlipHorizontally Tmp[0x0F]

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_Update  bank 4 $9DE3                                         asm:Wizzrobe_Blue_Update
 * Updates a Blue Wizzrobe (type $23): walk or teleport, try to shoot, then draw and check collisions.
 *
 * wizzrobe_index = object slot. Walking: ObjTimer nonzero; teleporting: ObjTimer 0 and ObjRemDistance
 * the pixels left. With the clock it only draws and checks collisions, every frame.
 */
void Wizzrobe_Blue_Update(u8 wizzrobe_index /*X*/)  /* clobbers X */
{
    if (InvClock != 0) {
        Wizzrobe_JumpToDrawAndCheckCollisions(wizzrobe_index);
        return;
    }
    Wizzrobe_Blue_WalkOrTeleport(wizzrobe_index);
    Wizzrobe_Blue_TryShooting(wizzrobe_index);
    Wizzrobe_DrawAndCheckCollisionsIntermittently(wizzrobe_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_DrawAndCheckCollisionsIntermittently  bank 4 $9DEE
 *                                                       asm:Wizzrobe_DrawAndCheckCollisionsIntermittently
 * Draws and checks collisions only on frames where ObjRemDistance,X is even (flicker while fading).
 *
 * A Blue Wizzrobe walking has distance 0 (drawn every frame); teleporting, every other frame is skipped.
 * A Red Wizzrobe enters with its fade counter. A skipped frame has no weapon test and no touch of Link.
 */
void Wizzrobe_DrawAndCheckCollisionsIntermittently(u8 wizzrobe_index /*X*/)  /* clobbers X */
{
    if (ObjRemDistance[wizzrobe_index] & 1)
        return;                         /* inlined here: asm:Wizzrobe_Blue_WalkOrTeleport_Return */
    Wizzrobe_JumpToDrawAndCheckCollisions(wizzrobe_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_JumpToDrawAndCheckCollisions  bank 4 $9DF4         asm:Wizzrobe_JumpToDrawAndCheckCollisions
 * Jumps to Wizzrobe_DrawAndCheckCollisions (out of branch range from above); also the clock path.
 */
void Wizzrobe_JumpToDrawAndCheckCollisions(u8 wizzrobe_index /*X*/)  /* clobbers X */
{
    Wizzrobe_DrawAndCheckCollisions(wizzrobe_index);
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_WalkOrTeleport  bank 4 $9DF7                         asm:Wizzrobe_Blue_WalkOrTeleport
 * Runs one frame of the Blue Wizzrobe's walk, pause or teleport, chosen by ObjTimer and ObjRemDistance.
 *
 * Timer BlueWalkTime and above: walk. $0F-$02: stand still (14 frames). 1: choose a teleport target.
 * 0 with distance left: teleport 1 pixel. 0 with none (the teleport is over, or the first update): a new
 * walking phase, facing Link.
 */
void Wizzrobe_Blue_WalkOrTeleport(u8 wizzrobe_index /*X*/)
{
    u8 timer = ObjTimer[wizzrobe_index];
    if (timer == 0) {
        if (ObjRemDistance[wizzrobe_index] != 0) {
            ObjRemDistance[wizzrobe_index]--;
            Wizzrobe_Blue_MoveAndCheckTile(wizzrobe_index);
            return;
        }
        Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer(wizzrobe_index);
        Wizzrobe_Blue_TurnTowardLink(wizzrobe_index);
        return;
    }
    if (timer >= BlueWalkTime) {
        Wizzrobe_Blue_WalkEveryOtherFrame(wizzrobe_index);
        return;
    }
    if (timer == BlueChooseTime)
        Wizzrobe_Blue_ChooseTeleportTarget(wizzrobe_index);
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_WalkEveryOtherFrame  bank 4 $9E18               asm:Wizzrobe_Blue_WalkEveryOtherFrame
 * Walking step: on even frames count a step, turn if due and move; on odd frames only test the turn.
 */
void Wizzrobe_Blue_WalkEveryOtherFrame(u8 wizzrobe_index /*X*/)
{
    if (FrameCounter & 1) {
        Wizzrobe_Blue_TurnTowardLinkIfNeeded(wizzrobe_index);
        return;
    }
    Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile(wizzrobe_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile  bank 4 $9E1D
 *                                                     asm:Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile
 * Counts a step, turns toward Link if due, moves 1 pixel and handles the tile ahead.
 *
 * Also called every frame by Ganon, with ObjRemDistance forced to 1 (blocks never stop him).
 */
void Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile(u8 wizzrobe_index /*X*/)
{
    Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded(wizzrobe_index);
    Wizzrobe_Blue_MoveAndCheckTile(wizzrobe_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_MoveAndCheckTile  bank 4 $9E20                     asm:Wizzrobe_Blue_MoveAndCheckTile
 * Moves 1 pixel in ObjDir, then reverses at a wall or starts a teleport through a block or water tile.
 *
 * A block ($B0-$B3) or water ($F4 and above) starts a teleport through it when walking, and is ignored
 * when already teleporting. Any other unwalkable tile is a wall: the direction reverses on both axes and
 * the step is taken back the same frame.
 */
void Wizzrobe_Blue_MoveAndCheckTile(u8 wizzrobe_index /*X*/)
{
    Wizzrobe_Blue_Move(wizzrobe_index);
    if (!Wizzrobe_GetCollidableTile(wizzrobe_index))
        return;                                         /* walkable */

    u8 tile_group = Wizzrobe_ObjLastTile[wizzrobe_index] & TileGroupMask;
    if (tile_group == Tile_Block || tile_group >= Tile_Water) {
        if (ObjRemDistance[wizzrobe_index] != 0)
            return;                     /* inlined here: asm:Wizzrobe_Blue_WalkOrTeleport_Return */
        Wizzrobe_Blue_BeginTeleporting(wizzrobe_index);
        return;
    }

    u8 dir = ObjDir[wizzrobe_index];
    if (dir & Dir_Vertical) {
        dir ^= Dir_Vertical;
        ObjDir[wizzrobe_index] = dir;
    }
    if (dir & Dir_Horizontal)
        ObjDir[wizzrobe_index] = dir ^ Dir_Horizontal;
    Wizzrobe_Blue_Move(wizzrobe_index);                 /* step back out of the wall */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded  bank 4 $9E58
 *                                              asm:Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded
 * Adds 1 to the Blue Wizzrobe's turn counter, then turns toward Link if the counter's low 6 bits are 0.
 */
void Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded(u8 wizzrobe_index /*X*/)
{
    Wizzrobe_ObjBlueTurnCounter[wizzrobe_index]++;
    Wizzrobe_Blue_TurnTowardLinkIfNeeded(wizzrobe_index);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_TurnTowardLinkIfNeeded  bank 4 $9E5B         asm:Wizzrobe_Blue_TurnTowardLinkIfNeeded
 * Turns toward Link when the turn counter is a multiple of $40; otherwise returns.
 */
void Wizzrobe_Blue_TurnTowardLinkIfNeeded(u8 wizzrobe_index /*X*/)
{
    if (Wizzrobe_ObjBlueTurnCounter[wizzrobe_index] & TurnEverySteps)
        return;                             /* inlined here: asm:Wizzrobe_Blue_Move_Return */
    Wizzrobe_Blue_TurnTowardLink(wizzrobe_index);          /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_TurnTowardLink  bank 4 $9E62                         asm:Wizzrobe_Blue_TurnTowardLink
 * Faces the Blue Wizzrobe toward Link on one axis and, if the direction changed, aligns it to a square.
 *
 * The axis alternates as the counter passes each multiple of $40; Wizzrobe_Blue_BeginTeleporting also
 * flips it. Left or up when Link is level with it.
 */
void Wizzrobe_Blue_TurnTowardLink(u8 wizzrobe_index /*X*/)
{
    u8 dir;
    if (Wizzrobe_ObjBlueTurnCounter[wizzrobe_index] & TurnAxisBit)
        dir = ObjY[wizzrobe_index] >= ObjY[Link_Id] ? Dir_Up : Dir_Down;
    else
        dir = ObjX[wizzrobe_index] >= ObjX[Link_Id] ? Dir_Left : Dir_Right;
    if (dir == ObjDir[wizzrobe_index])
        return;                             /* inlined here: asm:Wizzrobe_Blue_Move_Return */
    ObjDir[wizzrobe_index] = dir;
    Wizzrobe_Blue_AlignWithNearestSquare(wizzrobe_index);
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_Move  bank 4 $9E9D                                             asm:Wizzrobe_Blue_Move
 * Moves the object 1 pixel in its 8-way direction ObjDir (no fraction, no collision test).
 *
 * The direction value itself indexes the step tables. Also Ganon's move.
 */
void Wizzrobe_Blue_Move(u8 mover_index /*X*/)
{
    u8 dir = ObjDir[mover_index];
    ObjX[mover_index] += Wizzrobe_Blue_DirStepsX[dir];
    ObjY[mover_index] += Wizzrobe_Blue_DirStepsY[dir];
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_ChooseTeleportTarget  bank 4 $9EBC             asm:Wizzrobe_Blue_ChooseTeleportTarget
 * Picks a random diagonal spot 2 squares away; teleports there if its tile is walkable, else walks on.
 *
 * Only the target's tile is tested, not the path. On failure: another walking phase, no retry.
 */
void Wizzrobe_Blue_ChooseTeleportTarget(u8 wizzrobe_index /*X*/)
{
    u8 choice = Random[wizzrobe_index] & TeleportIndexMask;

    /* Test the tile at the target, the object moved there and back. */
    u8 x = ObjX[wizzrobe_index], y = ObjY[wizzrobe_index];
    ObjX[wizzrobe_index] = x + Wizzrobe_Blue_TeleportTargetOffsetsX[choice];
    ObjY[wizzrobe_index] = y + Wizzrobe_Blue_TeleportTargetOffsetsY[choice];
    bool blocked = Wizzrobe_GetCollidableTileForDir(wizzrobe_index, Wizzrobe_Blue_TeleportDirs[choice]);
    ObjY[wizzrobe_index] = y;
    ObjX[wizzrobe_index] = x;

    if (blocked) {
        Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer(wizzrobe_index);
        return;
    }
    ObjDir[wizzrobe_index] = Wizzrobe_Blue_TeleportDirs[choice];
    Wizzrobe_Blue_BeginTeleporting(wizzrobe_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_BeginTeleporting  bank 4 $9EEB                     asm:Wizzrobe_Blue_BeginTeleporting
 * Starts a Blue Wizzrobe teleport of $20 pixels in the current ObjDir and aligns it to a square.
 *
 * ObjDir is the chosen diagonal, or the cardinal direction it walked into a block or water with. The
 * next turn toward Link uses the other axis. No shooting until it ends.
 */
void Wizzrobe_Blue_BeginTeleporting(u8 wizzrobe_index /*X*/)
{
    ObjRemDistance[wizzrobe_index] = TeleportDistance;
    Wizzrobe_ObjBlueTurnCounter[wizzrobe_index] ^= TurnAxisBit;
    ObjTimer[wizzrobe_index] = 0;                           /* teleporting */
    Wizzrobe_Blue_AlignWithNearestSquare(wizzrobe_index);  /* asm: joins the routine below */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer  bank 4 $9EFC
 *                                              asm:Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer
 * Starts a walking phase: ObjTimer = Random,X OR $70, then aligns to the nearest square.
 */
void Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer(u8 wizzrobe_index /*X*/)
{
    ObjTimer[wizzrobe_index] = Random[wizzrobe_index] | WalkTimeBits;
    Wizzrobe_Blue_AlignWithNearestSquare(wizzrobe_index);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_AlignWithNearestSquare  bank 4 $9F02         asm:Wizzrobe_Blue_AlignWithNearestSquare
 * Snaps the object to the nearest 16-pixel square: X to a multiple of $10, Y to a multiple of $10 minus 3.
 */
void Wizzrobe_Blue_AlignWithNearestSquare(u8 wizzrobe_index /*X*/)
{
    ObjX[wizzrobe_index] = (ObjX[wizzrobe_index] + SquareHalf) & SquareMask;
    Wizzrobe_SetYAlignedToSquare(ObjY[wizzrobe_index] + SquareHalf, wizzrobe_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_SetYAlignedToSquare  bank 4 $9F10                         asm:Wizzrobe_SetYAlignedToSquare
 * Second entry: A = a Y coordinate; stores (A AND $F0) - 3 in ObjY,X and returns it in A.
 */
u8 Wizzrobe_SetYAlignedToSquare(u8 y /*A*/, u8 wizzrobe_index /*X*/)
{
    u8 row_y = (y & SquareMask) - SquareRowOffsetY;
    ObjY[wizzrobe_index] = row_y;
    return row_y;
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_GetCollidableTile  bank 4 $9F2C                             asm:Wizzrobe_GetCollidableTile
 * Tests the tile in front of a Wizzrobe (or Ganon) for its facing direction ObjDir.
 *
 * Returns true when it is unwalkable; Wizzrobe_ObjLastTile = the tile.
 */
bool Wizzrobe_GetCollidableTile(u8 wizzrobe_index /*X*/)
{
    return Wizzrobe_GetCollidableTileForDir(wizzrobe_index, ObjDir[wizzrobe_index]);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_GetCollidableTileForDir  bank 4 $9F2E                 asm:Wizzrobe_GetCollidableTileForDir
 * Tests the tile at the object's position plus the test offset of an 8-way direction.
 *
 * The object is moved to the test point and back.
 */
bool Wizzrobe_GetCollidableTileForDir(u8 wizzrobe_index /*X*/, u8 dir /*Y*/)
{
    u8 offset_index = dir - 1;
    u8 x = ObjX[wizzrobe_index], y = ObjY[wizzrobe_index];
    ObjX[wizzrobe_index] = x + Wizzrobe_TileTestOffsetsX[offset_index];
    ObjY[wizzrobe_index] = y + Wizzrobe_TileTestOffsetsY[offset_index];
    bool blocked = Wizzrobe_GetBaseCollidableTile(wizzrobe_index);
    ObjY[wizzrobe_index] = y;
    ObjX[wizzrobe_index] = x;
    return blocked;
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_GetBaseCollidableTile  bank 4 $9F4B                     asm:Wizzrobe_GetBaseCollidableTile
 * Reads the tile at (ObjX, ObjY + $0B) and compares it with the room's first unwalkable tile.
 */
bool Wizzrobe_GetBaseCollidableTile(u8 wizzrobe_index /*X*/)
{
    Tile_GetUnderObj(wizzrobe_index);
    u8 tile = ObjCollidedTile[wizzrobe_index];
    Wizzrobe_ObjLastTile[wizzrobe_index] = tile;
    return tile >= RoomFirstUnwalkableTile;
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_TryShooting  bank 4 $9F58                               asm:Wizzrobe_Blue_TryShooting
 * Lets a Blue Wizzrobe shoot magic shot $58 when it faces Link along its row or column.
 *
 * Only when not teleporting, once in 32 frames (the pause too). Row: the same high nibble of Y, facing
 * Link (left when level).
 */
void Wizzrobe_Blue_TryShooting(u8 wizzrobe_index /*X*/)
{
    if (ObjRemDistance[wizzrobe_index] != 0 || (FrameCounter & ShootFrameMask) != 0)
        return;                     /* inlined here: asm:Wizzrobe_Blue_TryShooting_Return */

    LinePart = ObjY[wizzrobe_index] & RowMask;
    if ((ObjY[Link_Id] & RowMask) != LinePart) {
        Wizzrobe_Blue_TryShooting_CheckColumn(wizzrobe_index);
        return;
    }
    u8 toward_link = ObjX[wizzrobe_index] >= ObjX[Link_Id] ? Dir_Left : Dir_Right;
    if (toward_link == ObjDir[wizzrobe_index])
        Wizzrobe_ShootMagicShot58();
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Blue_TryShooting_CheckColumn  bank 4 $9F7F       asm:Wizzrobe_Blue_TryShooting_CheckColumn
 * Column half of Wizzrobe_Blue_TryShooting: shoots if Link is in the monster's column and it faces him.
 *
 * Quirk kept: Link's X is compared unmasked with the monster's column, so he must stand exactly on it
 * (X a multiple of $10), unlike the row test.
 */
void Wizzrobe_Blue_TryShooting_CheckColumn(u8 wizzrobe_index /*X*/)
{
    LinePart = ObjX[wizzrobe_index] & RowMask;
    if (ObjX[Link_Id] != LinePart)
        return;
    u8 toward_link = ObjY[wizzrobe_index] >= ObjY[Link_Id] ? Dir_Up : Dir_Down;
    if (toward_link != ObjDir[wizzrobe_index])
        return;
    Wizzrobe_ShootMagicShot58();                /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_ShootMagicShot58  bank 4 $9F98                               asm:Wizzrobe_ShootMagicShot58
 * Shoots the Blue Wizzrobe's magic shot (object type $58).
 */
void Wizzrobe_ShootMagicShot58(void)
{
    Wizzrobe_ShootMagicShot(MonsterMagicShot);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_ShootMagicShot  bank 4 $9F9A                                   asm:Wizzrobe_ShootMagicShot
 * Shoots a magic shot of the given object type from the monster, with the magic sound.
 *
 * The shooter is CurObjIndex. Nothing with the clock. The sound plays even when Shooter_ShootLimited
 * refuses the shot (no free slot, or 4 counted shots in flight).
 */
void Wizzrobe_ShootMagicShot(u8 shot_type /*A*/)
{
    ShotType = shot_type;
    if (InvClock != 0)
        return;                     /* inlined here: asm:Wizzrobe_Blue_TryShooting_Return */
    Tune0Request = Tune0_MagicShot;
    u8 shot_index;
    Shooter_ShootLimited(&shot_index);
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Red_Update  bank 4 $9FA9                                           asm:Wizzrobe_Red_Update
 * Updates a Red Wizzrobe (type $24): counts ObjState down and runs the handler for its top two bits.
 *
 * $FF-$C0 appear and fade in, $BF-$80 solid, $7F-$40 fade out (cut to 16 frames), $3F-$00 hidden: 208
 * frames. With the clock the state is frozen and it is drawn and tested every frame, even hidden.
 */
void Wizzrobe_Red_Update(u8 wizzrobe_index /*X*/)  /* clobbers X */
{
    if (InvClock != 0) {
        Wizzrobe_DrawAndCheckCollisions(wizzrobe_index);
        return;
    }
    Wizzrobe_ObjRedAnimCounter[wizzrobe_index]++;
    ObjState[wizzrobe_index]--;

    switch (TableJump(ObjState[wizzrobe_index] >> RedStateShift, Wizzrobe_Red_Update_JumpTable)) {
    case 0: Wizzrobe_Red_State0Hidden();               break;
    case 1: Wizzrobe_Red_State1FadeOut(wizzrobe_index); break;
    case 2: Wizzrobe_Red_State2Solid(wizzrobe_index);  break;
    case 3: Wizzrobe_Red_State3Appear(wizzrobe_index, false);  break;  /* Util_TableJump's ASL leaves C clear */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Red_State1FadeOut  bank 4 $9FED                             asm:Wizzrobe_Red_State1FadeOut
 * Red Wizzrobe state group 1 ($7F-$40), fading out: flickers for 16 frames.
 *
 * Also the fade-in of group 3. Drawn and tested only on frames the fade counter is even.
 */
void Wizzrobe_Red_State1FadeOut(u8 wizzrobe_index /*X*/)  /* clobbers X */
{
    if (ObjState[wizzrobe_index] == RedState_FadeOutStart)
        ObjState[wizzrobe_index] = RedState_FadeOutCut;
    Wizzrobe_ObjRedFadeCounter[wizzrobe_index]++;
    Wizzrobe_DrawAndCheckCollisionsIntermittently(wizzrobe_index);
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Red_State3Appear  bank 4 $9FFD                               asm:Wizzrobe_Red_State3Appear
 * Red Wizzrobe state group 3 ($FF-$C0): at $FF picks where to appear; $FE-$C0 fades in (63 frames).
 *
 * One random byte: the side of Link (and the facing, toward him) and the distance, 2 to 5 squares. The
 * spot is square-aligned; Link on a row keeps it, Link halfway between rows gets the one above. Accepted
 * only with Y in $5D-$C3 and a walkable tile (X is not range-checked); else the state goes back to $00
 * and the choice is made again next frame. carry_in: the asm's ADC on the X has no CLC.
 */
void Wizzrobe_Red_State3Appear(u8 wizzrobe_index /*X*/, bool carry_in /*C*/)  /* clobbers X */
{
    if (ObjState[wizzrobe_index] != RedState_Choose) {
        Wizzrobe_Red_State1FadeOut(wizzrobe_index);     /* fading in is fading out */
        return;
    }

    u8 roll = Random[wizzrobe_index];
    ObjDir[wizzrobe_index] = Wizzrobe_Red_AppearDirs[roll & AppearSideMask];
    u8 spot = roll & AppearOffsetMask;
    ObjX[wizzrobe_index] = (u8)(ObjX[Link_Id] + Wizzrobe_Red_AppearOffsetsX[spot] + carry_in) & SquareMask;

    /* The carry of Link's Y + 3 goes into the next addition. */
    u16 link_row = ObjY[Link_Id] + LinkRowOffsetY;
    u8 y = (u8)link_row + Wizzrobe_Red_AppearOffsetsY[spot] + (link_row > 0xFF);
    y = Wizzrobe_SetYAlignedToSquare(y, wizzrobe_index);

    if (y >= AppearMinY && y < AppearEndY && !Wizzrobe_GetCollidableTile(wizzrobe_index))
        return;     /* kept: the next frame's decrement starts the fade-in (asm:Wizzrobe_Red_State0Hidden) */
    ObjState[wizzrobe_index]++;                         /* $FF -> $00: choose again next frame */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Red_State0Hidden  bank 4 $A034                               asm:Wizzrobe_Red_State0Hidden
 * Red Wizzrobe state group 0 ($3F-$00), hidden: does nothing (not drawn, no collisions) for 64 frames.
 */
void Wizzrobe_Red_State0Hidden(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_Red_State2Solid  bank 4 $A035                                 asm:Wizzrobe_Red_State2Solid
 * Red Wizzrobe state group 2 ($BF-$80), solid for 64 frames: shoots magic shot $59 at state $B0.
 */
void Wizzrobe_Red_State2Solid(u8 wizzrobe_index /*X*/)  /* clobbers X */
{
    if (ObjState[wizzrobe_index] == RedState_Shoot)
        Wizzrobe_ShootMagicShot(MonsterMagicShot2);
    Wizzrobe_DrawAndCheckCollisions(wizzrobe_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wizzrobe_DrawAndCheckCollisions  bank 4 $A040                   asm:Wizzrobe_DrawAndCheckCollisions
 * Tests a Wizzrobe against Link's weapons and against Link, then draws it.
 *
 * Only the sword (and sword shot) and bombs hurt it. The weapon slots tested: the sword shot or magic
 * shot, both bomb or fire slots, the sword; never the boomerang (no stun) nor the arrow or rod. Weapons
 * are skipped while its invincibility timer runs; Link's touch is not. Frame image = bit 2 of the
 * counter (Red every 4 frames, Blue every 4 walking steps); facing up: images 2-3 mirrored, else flipped
 * when facing left.
 */
void Wizzrobe_DrawAndCheckCollisions(u8 wizzrobe_index /*X*/)  /* clobbers X */
{
    ObjInvincibilityMask[wizzrobe_index] = SwordAndBombMask;
    Obj_GetMiddle(wizzrobe_index);
    if (ObjInvincibilityTimer[wizzrobe_index] == 0) {
        wizzrobe_index = SwordShot_CheckMonsterCollision(wizzrobe_index, SwordShotSlot);
        Bomb_CheckBombOrFireVsMonster(wizzrobe_index, WeaponSlotA);
        Bomb_CheckBombOrFireVsMonster(wizzrobe_index, WeaponSlotB);
        Sword_CheckMonsterCollision(wizzrobe_index, SwordSlot);
    }
    Link_CheckMonsterTouch(wizzrobe_index);

    u8 frame = (Wizzrobe_ObjRedAnimCounter[wizzrobe_index] >> AnimFrameShift) & 1;
    Anim_FetchObjPosForSpriteDescriptor(wizzrobe_index);
    if (ObjDir[wizzrobe_index] & Dir_Up) {
        Anim_DrawObjectMirrored(frame + FacingUpImages, wizzrobe_index);
        return;
    }
    FlipHorizontally = (ObjDir[wizzrobe_index] >> 1) & 1;     /* Dir_Left */
    Anim_DrawObjectNotMirrored(frame, wizzrobe_index);
}

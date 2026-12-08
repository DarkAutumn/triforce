/* bank7/walker-collision-screen-edge.c: src/bank7/walker-collision-screen-edge.asm as pseudo-C.
 *
 * The tile test of a grid walker, on a frame that starts on a grid point: Link stops at an unwalkable tile
 * (and gets the screen edge test, which starts a room change when he stands exactly on the edge); a
 * blocked monster searches another way: a random direction across its facing, the opposite of that, its
 * reverse, then it does not move this frame. Walkable: tile < RoomFirstUnwalkableTile ($89 OW, $78 UW).
 *
 * The routines below branch into each other; each branch to another label is a call, the last thing the
 * caller does. The shared RTSs are the early "return"s:
 * inlined here: asm:Walker_CheckTileCollision_Return
 * inlined here: asm:Walker_FaceUnblockedDir_Return
 */
#include "../zelda.h"

/* Scratch bytes. */
#define EdgeCoord      Tmp[0x00]    /* Link's coordinate on the axis of his input direction */
#define DoorwayResult  Tmp[0x0E]    /* in: $FF when Doorway_CheckLink found a door blocking Link */
#define AltDirStep     Tmp[0x0E]    /* then: the step of the alternate direction search, 0-3 */
#define MovingDir      Tmp[0x0F]    /* the direction of this frame's move; 0 = none */

#define DoorBlocks     0x80         /* DoorwayResult's sign bit */

/* ------------------------------------------------------------------------------------------------
 * Walker_CheckTileCollision  bank 7 $F0E3                                   asm:Walker_CheckTileCollision
 * On a grid point, tests the tile ahead: Link stops or gets the screen edge test; a monster turns.
 *
 * Link, in order: in a doorway no tile test (on to Walker_AcceptMovingDir); a door blocks him: nothing;
 * between grid points: nothing (neither the tile nor the edge is tested); no MovingDir: nothing (standing
 * still, using an item, or stopped by an earlier check, Link does not change rooms). A monster between
 * grid points keeps MovingDir untested; on one with no MovingDir (no input, or a room bound zeroed it) it
 * starts the search from its ObjInputDir. For Link X comes back 0 (Link_CheckScreenEdge_ReturnX0).
 */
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
    if (walker_index == Link_Id)
        return;
    if (ObjAttr[walker_index] & ObjAttr_ReverseWhenBlocked) {
        Unused_WalkerReverseWhenBlocked(walker_index);
        return;
    }
    MovingDir = ObjInputDir[walker_index];
    Walker_TryNextAltDir(walker_index);     /* the first step replaces it with a perpendicular direction */
}

/* ------------------------------------------------------------------------------------------------
 * Unused_WalkerReverseWhenBlocked  bank 7 $F110                       asm:Unused_WalkerReverseWhenBlocked
 * Dead code: a blocked monster with object attribute $10 would reverse ObjDir here.
 *
 * No entry of Obj_TypeAttributes for types $01-$5E has the bit, and every other store to ObjAttr writes
 * $81 or a table value.
 */
void Unused_WalkerReverseWhenBlocked(u8 walker_index /*X*/)
{
    Obj_ReverseDirAndMovingDir(walker_index);
    Walker_CheckRoomBound(walker_index);
}

/* ------------------------------------------------------------------------------------------------
 * Walker_TestTileAhead  bank 7 $F116                                             asm:Walker_TestTileAhead
 * Tests the tile ahead in direction [0F]; loop head of the monsters' alternate direction search.
 */
void Walker_TestTileAhead(u8 walker_index /*X*/)
{
    if (Tile_GetAheadOfObj(walker_index) < RoomFirstUnwalkableTile) {
        Walker_AcceptMovingDir(walker_index);
        return;
    }
    if (walker_index == Link_Id) {
        Link_StopAtUnwalkableTile(walker_index);
        return;
    }
    Walker_RejectDirAndTryNext(walker_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Walker_RejectDirAndTryNext  bank 7 $F122                                 asm:Walker_RejectDirAndTryNext
 * Monster's direction rejected (tile or room bound): turn around (attribute $10) or try the next.
 *
 * The attribute is never set: this always goes on to Walker_TryNextAltDir.
 */
void Walker_RejectDirAndTryNext(u8 walker_index /*X*/)
{
    if (ObjAttr[walker_index] & ObjAttr_ReverseWhenBlocked) {
        Unused_WalkerReverseWhenBlocked(walker_index);
        return;
    }
    Walker_TryNextAltDir(walker_index);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Walker_TryNextAltDir  bank 7 $F129                                             asm:Walker_TryNextAltDir
 * Takes the next alternate direction into [0F] and tests it, until the search ends.
 *
 * At the end of the search MovingDir is 0: the monster does not move this frame.
 */
void Walker_TryNextAltDir(u8 walker_index /*X*/)
{
    MovingDir = Walker_GetNextAltDir(walker_index);
    if (AltDirStep != 0)
        Walker_TestTileAhead(walker_index);
}

/* ------------------------------------------------------------------------------------------------
 * Link_StopAtUnwalkableTile  bank 7 $F133                                   asm:Link_StopAtUnwalkableTile
 * Link on a grid point facing an unwalkable tile: stop; in the OW still run the screen edge test.
 *
 * OW: an armos statue or gravestone tile may wake an Armos or a Ghini. Buttons newly pressed on
 * controller 1 are dropped for the rest of the frame. In the OW the edge test runs all the same, so Link
 * on an edge can leave the room though the tile ahead is unwalkable.
 */
void Link_StopAtUnwalkableTile(u8 link_index /*X*/)
{
    if (CurLevel == Level_Overworld)
        link_index = Spawn_CheckTouchedArmosOrGravestone();
    ButtonsPressed[Controller_1] = Obj_ResetMovingDir();
    if (CurLevel == Level_Overworld)
        Walker_AcceptMovingDir(link_index);
}

/* ------------------------------------------------------------------------------------------------
 * Obj_ResetMovingDir  bank 7 $F149                                                 asm:Obj_ResetMovingDir
 * Cancels the move: sets the moving direction [0F] to 0.
 *
 * Returns 0.
 */
u8 Obj_ResetMovingDir(void)
{
    MovingDir = Dir_None;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Walker_AcceptMovingDir  bank 7 $F14E                                         asm:Walker_AcceptMovingDir
 * Accepts direction [0F]: a monster goes to the room bound test, Link to the screen edge test.
 *
 * Link's edge test only in mode 5, with no ladder laid down, on a grid point (only the doorway path can
 * arrive off one).
 */
void Walker_AcceptMovingDir(u8 walker_index /*X*/)
{
    if (walker_index != Link_Id) {
        Walker_CheckRoomBound(walker_index);
        return;
    }
    if (GameMode != Mode_Play) {
        Link_CheckScreenEdge_ReturnX0();
        return;
    }
    if (LadderSlot != 0)
        return;
    if (ObjGridOffset[Link_Id] != 0) {
        Link_CheckScreenEdge_ReturnX0();
        return;
    }
    Link_CheckScreenEdge();     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_CheckScreenEdge  bank 7 $F161                                             asm:Link_CheckScreenEdge
 * Starts a room change when Link stands exactly on the screen edge his input direction points at.
 *
 * Also called by Warp_CheckCaveEdgeExit in caves, without the conditions of Walker_AcceptMovingDir. The
 * direction is the lowest set bit of ObjInputDir (not MovingDir, not ObjDir); the coordinate on its axis
 * must EQUAL Link_ScreenEdgeBounds ($3D up, $DD down, $00 left, $F0 right): beyond it does not count.
 * Quirk kept: the test runs once a frame before the move; a Link whose grid offset counts toward 0 at the
 * edge grid point can step from 1 pixel short to 1 pixel past it in one frame, never start a frame on it,
 * and (in the OW) walk on, his 8-bit coordinate wrapping to the far side of the same room.
 */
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

/* ------------------------------------------------------------------------------------------------
 * Mode5Play_GoToNextMode  bank 7 $F182                                         asm:Mode5Play_GoToNextMode
 * Ends play mode: adds 1 to GameMode (5 -> 6, leave room) and clears Link's movement state.
 *
 * Also reached from Doorway_CheckLink (a false or bombed wall), the whirlwind and the raft; in a cave
 * Warp_CheckCaveEdgeExit then replaces the mode with $A. Leaving a room so drops Link's invincibility,
 * any knockback, and a sword or item state.
 */
void Mode5Play_GoToNextMode(void)
{
    GameMode++;
    GameSubmode = 0;
    IsUpdatingMode = 0;     /* the new mode's init runs next frame */
    MovingDir = Dir_None;
    ObjState[Link_Id] = 0;
    ObjShoveDir[Link_Id] = 0;
    ObjShoveDistance[Link_Id] = 0;
    ObjInvincibilityTimer[Link_Id] = 0;
    Link_CheckScreenEdge_ReturnX0();     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_CheckScreenEdge_ReturnX0  bank 7 $F195                           asm:Link_CheckScreenEdge_ReturnX0
 * Shared exit of Walker_AcceptMovingDir, Link_CheckScreenEdge and Mode5Play_GoToNextMode: returns X = 0
 * (Link).
 *
 * Nothing to do in C: X = Link_Id, which every caller here already had.
 */
void Link_CheckScreenEdge_ReturnX0(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Walker_CheckRoomBound  bank 7 $F198                                           asm:Walker_CheckRoomBound
 * Monster with a walkable tile ahead: accepts [0F] as ObjDir unless it leads across a room bound.
 *
 * Room_BoundDir returns MovingDir, zeroed at a bound it points across. (When the bound rejects the first,
 * perpendicular direction, the second step then yields 0 and the search goes on to the reverse.)
 */
void Walker_CheckRoomBound(u8 walker_index /*X*/)
{
    u8 dir = Room_BoundDir(walker_index);
    if (dir == Dir_None) {
        Walker_RejectDirAndTryNext(walker_index);
        return;
    }
    ObjDir[walker_index] = dir;
}

/* ------------------------------------------------------------------------------------------------
 * Walker_GetNextAltDir  bank 7 $F1A0                                             asm:Walker_GetNextAltDir
 * Gives the next direction to try for a blocked walker and advances the search step [0E].
 *
 * Steps (Walker_GetNextAltDir_JumpTable, a switch here): 0 a random direction across ObjDir; 1 the
 * opposite of MovingDir; 2 the reverse of ObjDir (written to ObjDir); 3 the end (0, and the step back to
 * 0).
 */
u8 Walker_GetNextAltDir(u8 obj_index /*X*/)
{
    u8 step = AltDirStep++;
    switch (TableJump(step, Walker_GetNextAltDir_JumpTable)) {
    case 0:  return Walker_AltDir_GetRandomObjPerpendicularDir(obj_index);
    case 1:  return Walker_AltDir_GetMovingOppositeDir();
    case 2:  return Obj_ReverseDirAndMovingDir(obj_index);
    default: return Walker_AltDir_EndLoop();    /* 3; the step never goes higher */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Walker_AltDir_GetRandomObjPerpendicularDir  bank 7 $F1AF
 *                                                      asm:Walker_AltDir_GetRandomObjPerpendicularDir
 * Search step 0: returns a random direction perpendicular to the object's facing.
 *
 * Facing up or down: left if bit 7 of Random[obj_index] is set, else right; otherwise up or down.
 */
u8 Walker_AltDir_GetRandomObjPerpendicularDir(u8 obj_index /*X*/)
{
    u8 dir_index = ((s8)Random[obj_index] < 0) ? DirIndex_Up : DirIndex_Down;
    if (ObjDir[obj_index] & Dir_Vertical)
        dir_index += DirIndex_Left;     /* the horizontal pair */
    return Dir_ReverseIndexToDir[dir_index];
}

/* ------------------------------------------------------------------------------------------------
 * Walker_AltDir_GetMovingOppositeDir  bank 7 $F1C3                 asm:Walker_AltDir_GetMovingOppositeDir
 * Search step 1: returns the opposite of the direction in [0F] (the one step 0 tried).
 *
 * Left or up shift down (2 -> 1, 8 -> 4), the others up; 0 stays 0.
 */
u8 Walker_AltDir_GetMovingOppositeDir(void)
{
    u8 dir = MovingDir;
    if (dir & (Dir_Left | Dir_Up))
        return dir >> 1;
    return (u8)(dir << 1);
}

/* ------------------------------------------------------------------------------------------------
 * Obj_ReverseDirAndMovingDir  bank 7 $F1D0                                 asm:Obj_ReverseDirAndMovingDir
 * Reverses an object's facing and makes it the moving direction; also search step 2.
 *
 * As a search step it turns the monster before the new direction is tested: it stays turned even if
 * that one is closed too.
 */
u8 Obj_ReverseDirAndMovingDir(u8 obj_index /*X*/)
{
    u8 dir_index;
    u8 reverse = Dir_GetOpposite(ObjDir[obj_index], &dir_index);
    ObjDir[obj_index] = reverse;
    MovingDir = reverse;
    return reverse;
}

/* ------------------------------------------------------------------------------------------------
 * Walker_AltDir_EndLoop  bank 7 $F1DA                                           asm:Walker_AltDir_EndLoop
 * Search step 3: ends the search; returns A = 0 and [0E] = 0.
 */
u8 Walker_AltDir_EndLoop(void)
{
    AltDirStep = 0;
    return Dir_None;
}

/* ------------------------------------------------------------------------------------------------
 * Walker_FaceUnblockedDir  bank 7 $F1DF                                       asm:Walker_FaceUnblockedDir
 * Turns a monster on a grid point to face an open direction, if the search below finds one.
 *
 * Takes the first direction of the search steps whose tile ahead is walkable and that Room_BoundDir
 * allows; gives up at the first step that yields 0 (so when the bound rejects step 0's direction, step 1
 * yields 0 and ObjDir is unchanged). Step 2 reverses ObjDir even if that way is closed. The Rope uses it.
 */
void Walker_FaceUnblockedDir(u8 obj_index /*X*/)
{
    if (ObjGridOffset[obj_index] != 0)
        return;
    AltDirStep = 0;
    for (;;) {
        MovingDir = Walker_GetNextAltDir(obj_index);
        if (MovingDir == Dir_None)
            return;
        if (Tile_GetAheadOfObj(obj_index) >= RoomFirstUnwalkableTile)
            continue;
        u8 open = Room_BoundDir(obj_index);
        if (open == Dir_None)
            continue;
        ObjDir[obj_index] = open;
        return;
    }
}

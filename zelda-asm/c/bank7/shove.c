/* bank7/shove.c: src/bank7/shove.asm as pseudo-C.
 *
 * Knockback ("shove"): an object hit by Link or a monster is pushed 4 pixels a frame in ObjShoveDir until
 * ObjShoveDistance runs out or something blocks it. Shove_Begin (bank 1) starts it with bit 7 set: the
 * first frame only validates the direction and does not move.
 */
#include "../zelda.h"

/* Scratch bytes this file uses. */
#define ShoveStep       Tmp[0x02]    /* +1 (right, down) or -1 (left, up): the change of the coordinate */
#define PixelsLeft      Tmp[0x03]    /* pixels still to move this frame */
#define ProbeDir        Tmp[0x0F]    /* the direction Tile_GetAheadOfObj and Person_BlockLinkMovingUp test */

#define ShoveDir_FirstCall  0x80     /* ObjShoveDir: set by Shove_Begin, cleared by the first Shove_Update */
#define ShovePixelsPerFrame 4
#define WalkerGridMask      0x0F     /* a monster is on a grid point when its offset is a multiple of $10 */
#define LinkGridMask        0x07     /* Link when his is a multiple of 8 */

/* ------------------------------------------------------------------------------------------------
 * Shove_Update  bank 7 $EEB8                                                             asm:Shove_Update
 * Advances an object's knockback by one frame: validate on the first call, then move up to 4 pixels.
 *
 * Called while ObjShoveDir[obj_index] is nonzero. First call: a shove across the axis the object faces is
 * allowed only on a grid point; off it, a monster's shove is cancelled and Link is shoved opposite to his
 * facing instead. Walking cannot reach that replacement for Link (Shove_Begin picks his axis from ObjDir
 * off the grid); the raft can (Dock_Update ends a ride down with ObjDir = 4 and grid offset 2).
 */
void Shove_Update(u8 obj_index /*X*/)
{
    u8 shove = ObjShoveDir[obj_index];
    if (!(shove & ShoveDir_FirstCall)) {
        /* Pixels left: move. Otherwise the shove is over. */
        if (ObjShoveDistance[obj_index] != 0)
            Shove_MovePixels(obj_index);
        else
            Shove_Reset(obj_index);     /* falls in */
        return;
    }

    /* First call: clear bit 7 (bit 6, if set, stays). */
    shove &= (u8)~ShoveDir_FirstCall;
    ObjShoveDir[obj_index] = shove;

    /* ObjDir 1 or 2 (also 0) faces horizontally. */
    bool facing_horizontally = ObjDir[obj_index] <= Dir_Left;
    bool across = facing_horizontally ? (shove & Dir_Vertical) != 0 : (shove & Dir_Horizontal) != 0;
    if (!across || ObjGridOffset[obj_index] == 0)
        return;

    if (obj_index != Link_Id) {
        Shove_Reset(obj_index);
        return;
    }
    u8 dir_index;
    ObjShoveDir[Link_Id] = Dir_GetOpposite(ObjDir[Link_Id], &dir_index);
}

/* ------------------------------------------------------------------------------------------------
 * Shove_Reset  bank 7 $EEE4                                                               asm:Shove_Reset
 * Ends an object's knockback: clears ObjShoveDir,X and ObjShoveDistance,X.
 *
 * Returns 0 (callers store it on).
 */
u8 Shove_Reset(u8 obj_index /*X*/)
{
    Shove_SetDirAndDistance(0, obj_index);    /* falls in */
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Shove_SetDirAndDistance  bank 7 $EEE6                                       asm:Shove_SetDirAndDistance
 * Second entry: stores A (callers pass 0) in ObjShoveDir,X and ObjShoveDistance,X. A is unchanged.
 */
void Shove_SetDirAndDistance(u8 value /*A*/, u8 obj_index /*X*/)
{
    ObjShoveDir[obj_index] = value;
    ObjShoveDistance[obj_index] = value;
}

/* ------------------------------------------------------------------------------------------------
 * Shove_MovePixels  bank 7 $EEEB                                                     asm:Shove_MovePixels
 * Moves a shoved object up to 4 pixels, one at a time, stopping the shove at the first obstacle.
 *
 * Per pixel: on a grid point the object is snapped and the tile ahead tested; the room bounds always;
 * with the Grumble Goriya or a dungeon person in slot 1, the person's line (an upward shove stops while
 * Link's Y < $8E: Link's, even for a monster). Quirk kept: the distance is not tested inside the loop, so
 * with fewer than 4 pixels left it still moves 4 and the distance wraps (Shove_Begin's $20 and $40 are
 * multiples of 4).
 */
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
        if (Room_BoundDirA(dir, obj_index)) {   /* at the bound in that direction */
            Shove_Reset(obj_index);
            return;
        }

        /* The person's line: Person_BlockLinkMovingUp zeroes ProbeDir (as the code above left it). */
        u8 person = ObjType[Person_Id];
        if (person == GrumbleGoriya || (person >= FirstDungeonPerson && person <= LastDungeonPerson)) {
            Person_BlockLinkMovingUp();
            if (ProbeDir == Dir_None) {
                Shove_Reset(obj_index);
                return;
            }
        }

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

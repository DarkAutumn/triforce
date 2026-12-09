/* bank1/room-bounds.c: asm/bank1/room-bounds.asm as pseudo-C (code bank 1, run from RAM).
 *
 * Silencing the sound; drawing Link behind the background inside the left and right dungeon doorways; the
 * room bound test. The bound test never moves a coordinate: it only cancels a move (all of MovingDir, so a
 * diagonal loses its other axis too) that points across a bound already reached. Link's weapons (slots
 * Sword_Id and up) and the monster boomerang get wider bounds; their sums are 8-bit and wrap.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define TestCoord       Tmp[0x00]    /* the coordinate tested */
#define MovingDir       Tmp[0x0F]

#define Silence_Request     0x80     /* Tune0Request, EffectRequest: silence the song, samples and tune 1 */

/* Link's sprites in a dungeon: two records at Sprites + $48 and + $4C; their attributes are byte 2. */
#define LinkSpritesAttr     0x4A     /* attribute byte of the record at Sprites + $48 */
#define RightHalf           0
#define LeftHalf            1
#define DoorwayLeftEdge     0x10     /* a half at X < $10 or >= $E9 is inside a side wall */
#define DoorwayRightEdge    0xE9

/* The wider bounds of weapons and the monster boomerang. */
#define WeaponLeftReach     0x0B
#define WeaponRightReach    0x0C
#define WeaponUpReach       0x0F
#define WeaponDownReach     0x12

/* ------------------------------------------------------------------------------------------------
 * Audio_SilenceAll  bank 1 (RAM) $6EE9                                               asm:Audio_SilenceAll
 * Stops the song, the samples and both tune channels.
 *
 * Returns 0.
 */
u8 Audio_SilenceAll(void)
{
    Tune0Request = Silence_Request;
    EffectRequest = Silence_Request;
    CurTune0 = 0;
    CurTune1 = 0;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Link_PutSpritesBehindSideDoorways  bank 1 (RAM) $6EFB             asm:Link_PutSpritesBehindSideDoorways
 * Puts Link's sprites behind the background where he overlaps a left or right dungeon doorway.
 *
 * The left sprite is tested at ObjX, the right one at ObjX + 8. Nothing tests Y or whether a doorway is
 * there; it runs every frame in a dungeon after Link's sprites are written.
 */
void Link_PutSpritesBehindSideDoorways(void)  /* clobbers X */
{
    u8 attr_offset = LinkSpritesAttr;
    TestCoord = ObjX[Link_Id];
    for (s8 half = LeftHalf; half >= RightHalf; half--) {
        u8 x = TestCoord + Sprite_HalfOffsetsX[half];
        if (x >= DoorwayRightEdge || x < DoorwayLeftEdge)
            Sprites[attr_offset] |= SpriteAttr_BehindBackground;
        attr_offset += SpriteRecordSize;
        /* asm: a wrap of the offset to 0 would restart it at $20: dead, it is only ever $4E or $52 here. */
    }
}

/* Whether an object gets the wider bounds: Link's weapons and the monster boomerang. */
static bool HasWideBounds(u8 obj_index)
{
    return obj_index != Link_Id && (obj_index >= Sword_Id || ObjType[obj_index] == MonsterBoomerang);
}

/* ------------------------------------------------------------------------------------------------
 * Room_BoundDirHorizontally  bank 1 (RAM) $6F29                             asm:Room_BoundDirHorizontally
 * Cancels the move in [0F] when it would take the object past the room's left or right bound.
 *
 * Left fails at X < RoomBoundLeft, right at X >= RoomBoundRight. When the left test fails the right one is
 * skipped, whether or not MovingDir was cancelled.
 */
void Room_BoundDirHorizontally(u8 obj_index /*X*/)
{
    TestCoord = ObjX[obj_index];
    if (HasWideBounds(obj_index))
        TestCoord += WeaponLeftReach;
    if (TestCoord < RoomBoundLeft) {
        Room_BoundDir_Cancel(Dir_Left);
        return;
    }
    if (HasWideBounds(obj_index))
        TestCoord -= WeaponLeftReach + WeaponRightReach;
    if (TestCoord >= RoomBoundRight)
        Room_BoundDir_Cancel(Dir_Right);        /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Room_BoundDir_Cancel  bank 1 (RAM) $6F6B                                       asm:Room_BoundDir_Cancel
 * A bound test failed with Y = that bound's direction bit: zero [0F] if it contains that bit.
 */
void Room_BoundDir_Cancel(u8 bound_dir /*Y*/)
{
    if (bound_dir & MovingDir)
        Obj_ResetMovingDir();                   /* MovingDir = 0 */
}

/* ------------------------------------------------------------------------------------------------
 * Room_BoundDirVertically  bank 1 (RAM) $6F73                                 asm:Room_BoundDirVertically
 * Cancels the move in [0F] when it would take the object past the room's top or bottom bound.
 *
 * Top fails at Y < RoomBoundUp, bottom at Y >= RoomBoundDown. When the top test fails the bottom one is
 * skipped.
 */
void Room_BoundDirVertically(u8 obj_index /*X*/)
{
    TestCoord = ObjY[obj_index];
    if (HasWideBounds(obj_index))
        TestCoord += WeaponUpReach;
    if (TestCoord < RoomBoundUp) {
        Room_BoundDir_Cancel(Dir_Up);
        return;
    }
    if (HasWideBounds(obj_index))
        TestCoord -= WeaponUpReach + WeaponDownReach;
    if (TestCoord >= RoomBoundDown)
        Room_BoundDir_Cancel(Dir_Down);
}

/* ------------------------------------------------------------------------------------------------
 * Room_BoundDir_Return  bank 1 (RAM) $6FB5                                       asm:Room_BoundDir_Return
 * Shared RTS of the bound tests above.
 */
void Room_BoundDir_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Room_BoundDirA  bank 1 (RAM) $6FB6                                                   asm:Room_BoundDirA
 * Stores direction A in [0F], then tests it against the room bounds (falls into Room_BoundDir).
 *
 * Returns true (Z) when no direction is left.
 */
bool Room_BoundDirA(u8 moving_dir /*A*/, u8 obj_index /*X*/)  /* returns Z */
{
    MovingDir = moving_dir;
    return Room_BoundDir(obj_index) == Dir_None;   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Room_BoundDir  bank 1 (RAM) $6FB8                                                     asm:Room_BoundDir
 * Zeroes the moving direction in [0F] if it leads past any of the room's four bounds.
 *
 * Returns MovingDir. An object already outside a bound is not pulled back and may move any way but
 * farther out. For Link, Walker_Move calls this only in a dungeon room outside the doorways.
 */
u8 Room_BoundDir(u8 obj_index /*X*/)
{
    Room_BoundDirHorizontally(obj_index);
    Room_BoundDirVertically(obj_index);
    return MovingDir;
}

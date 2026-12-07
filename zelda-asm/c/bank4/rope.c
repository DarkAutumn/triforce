/* bank4/rope.c: src/bank4/rope.asm as pseudo-C.
 *
 * The Rope (type $28): its HP by quest, and its update: walks slowly, turns at random, and rushes at
 * three times the speed when Link lines up with it.
 */
#include "../zelda.h"

#define RopeHP_Q1           0x10
#define RopeHP_Q2           0x40
#define RopeWalkQSpeed      0x20    /* half a pixel a frame */
#define RopeRushQSpeed      0x60    /* 1.5 pixels a frame */
#define TurnDelayMask       0x3F    /* after a turn: Random AND this, 0-63 frames */
#define InLineDistance      8       /* Link nearer than this on one axis is in line */
#define RopeAnimTime        0x0A
#define RopeSpriteAttr      0x02    /* palette row 6 (red) */
#define FlashPaletteMask    0x03    /* in Q2 the palette changes every frame */
#define GridOffsetFineMask  0x0F    /* a whole square moved: the offset is $10 or $F0 */
#define FlipShift           1       /* Dir_Left >> 1 = 1: flip */

#define FlipHorizontally    Tmp[0x0F]

/* ------------------------------------------------------------------------------------------------
 * Rope_Init  bank 4 $92C2                                                               asm:Rope_Init
 * Initializes a Rope (type $28): HP $10 in Q1 or $40 in Q2, then the common walker init.
 */
void Rope_Init(u8 rope_index /*X*/)
{
    ObjHP[rope_index] = RopeHP_Q1;
    if (QuestNumbers[CurSaveSlot] != 0)
        ObjHP[rope_index] = RopeHP_Q2;
    Walker_Init(rope_index);
}

/* ------------------------------------------------------------------------------------------------
 * Rope_Update  bank 4 $92D6                                                           asm:Rope_Update
 * Updates a Rope: walks at 0.5 px/frame, turns at random, rushes at 1.5 px/frame when Link lines up.
 *
 * rope_index = object slot. A rush starts at walking speed on a grid point when Link's X is within 7
 * pixels of the Rope's (up or down), or else his Y (left or right); it is Link's own position, not the
 * chase target. It lasts until the move changes the Rope's facing (Walker_CheckTileCollision turns a
 * blocked Rope). The clock or a stun stops moving and turning; the rush test still runs.
 */
void Rope_Update(u8 rope_index /*X*/)  /* clobbers X */
{
    u8 facing = ObjDir[rope_index];
    ObjInputDir[rope_index] = facing;

    bool frozen = InvClock != 0 || ObjStunTimer[rope_index] != 0;
    if (!frozen) {
        rope_index = Walker_Move(rope_index);
        if ((ObjGridOffset[rope_index] & GridOffsetFineMask) == 0)
            ObjGridOffset[rope_index] = 0;
        /* Walking: when the timer runs out, a new random delay and a turn to an unblocked direction
         * (Walker_FaceUnblockedDir does nothing off a grid point). */
        if (ObjQSpeedFrac[rope_index] != RopeRushQSpeed && ObjTimer[rope_index] == 0) {
            ObjTimer[rope_index] = Random[rope_index] & TurnDelayMask;
            Walker_FaceUnblockedDir(rope_index);
        }
    }

    if (facing != ObjDir[rope_index])
        ObjQSpeedFrac[rope_index] = RopeWalkQSpeed;     /* this ends a rush */

    if (ObjQSpeedFrac[rope_index] == RopeWalkQSpeed && ObjGridOffset[rope_index] == 0) {
        u8 dx = ObjX[Link_Id] - ObjX[rope_index];
        u8 dy = ObjY[Link_Id] - ObjY[rope_index];
        if (Math_Abs(dx, (s8)dx < 0) < InLineDistance) {
            /* Link is in the Rope's column. */
            ObjDir[rope_index] = Dir_Up;
            if (ObjY[Link_Id] >= ObjY[rope_index])
                ObjDir[rope_index] >>= 1;               /* Dir_Down */
            ObjQSpeedFrac[rope_index] = RopeRushQSpeed;
        } else if (Math_Abs(dy, (s8)dy < 0) < InLineDistance) {
            /* Link is in the Rope's row. */
            ObjDir[rope_index] = Dir_Left;
            if (ObjX[Link_Id] >= ObjX[rope_index])
                ObjDir[rope_index] >>= 1;               /* Dir_Right */
            ObjQSpeedFrac[rope_index] = RopeRushQSpeed;
        }
    }

    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(RopeAnimTime, rope_index);
    FlipHorizontally = (ObjDir[rope_index] & Dir_Left) >> FlipShift;
    Anim_SetSpriteDescriptorAttributes(RopeSpriteAttr);
    if (QuestNumbers[CurSaveSlot] != 0)
        Anim_SetSpriteDescriptorAttributes(FrameCounter & FlashPaletteMask);    /* Q2: it flashes */

    u8 unused_y;
    Anim_DrawObjectNotMirrored(ObjAnimFrame[rope_index], rope_index, &rope_index, &unused_y);
    Collision_CheckMonsterVsWeaponsAndLink(&rope_index, &unused_y);
}

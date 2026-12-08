/* bank7/boomerang-return-draw.c: src/bank7/boomerang-return-draw.asm as pseudo-C.
 *
 * A boomerang's way back: $3x slows down for $10 frames at a pixel a frame, $4x flies at the thrower at
 * half speed for $10 frames, $5x at full speed until caught (within 8 pixels of the thrower on both axes).
 * Then the spin animation, a monster's boomerang touching Link, and the drawing of boomerangs and arrows.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define DrawX          Tmp[0x00]    /* the offset from the object, then the sprite's X */
#define AxesNear       Tmp[0x00]    /* Dir_GetDirsAndDistancesToTarget: axes within 8 pixels of the thrower */
#define DrawY          Tmp[0x01]    /* the offset, then the sprite's Y */
#define LeftAttr       Tmp[0x04]
#define ThrowerDirY    Tmp[0x0A]    /* the vertical direction to the thrower (8 up, 4 down) */
#define ThrowerDirX    Tmp[0x0B]    /* the horizontal one (2 left, 1 right) */
#define WeaponFrame    Tmp[0x0C]
#define MovingDir      Tmp[0x0F]    /* Obj_MoveByQSpeed's direction */

#define SlowingQSpeed      0x40     /* a pixel a frame */
#define LeftEdgeX          2        /* moving left below this X, one more pixel could wrap the screen */
#define ReturnSlowCount    0x20     /* Boomerang_SetReturnSpeed counts it twice a frame: $10 frames */
#define BothAxes           2
#define AimMiddle          4        /* Dir_CalcAimSpeedIndex starts at the diagonal */
#define CatchShortRandom   0x30     /* a monster's catch: its wait by Random, below $30 ... */
#define CatchMediumRandom  0x70     /* ... below $70, or above */
#define CatchWaitShort     0x30
#define CatchWaitMedium    0x50
#define CatchWaitLong      0x70
#define SpinFrames         2
#define SpinStepWrap       0x77     /* the spin step stays 0-7 (and bit 7 clear) */
#define Sfx_Boomerang      2
#define SparkFrames        3
#define SpinStepMask       0x0F
#define ItemSlot_Arrow     0x02
#define ItemSlot_Boomerang 0x1D
#define SparkAttr          1        /* palette row 5, no flipping */

/* ------------------------------------------------------------------------------------------------
 * Boomerang_UpdateSlowAndReturn  bank 7 $F611                           asm:Boomerang_UpdateSlowAndReturn
 * Boomerang states $3x (slow down) and $4x/$5x (return to the thrower and be caught).
 *
 * boomerang_index = $0F Link's, below $0D a monster's; AxesNear = 0. Any state but $30 is a return state.
 * Link's catch: his state is ORed with $20 (idle becomes the catch pose $20; $10 or $11 of the throw
 * become $30 or $31, the last step) and runs on his next update; slot $0F is freed. A monster's catch:
 * the thrower (waiting at $80) goes to state 0 for $30, $50 or $70 frames, and the boomerang is destroyed.
 */
u8 Boomerang_UpdateSlowAndReturn(u8 major_state /*A*/, u8 boomerang_index /*X*/)  /* returns X */
{
    if (major_state == Flight_Slowing) {
        /* The grid offset (the distance flown out) is no longer needed. Obj_MoveByQSpeed moves along
         * one axis only, so a diagonal boomerang drifts horizontally here. */
        ObjGridOffset[boomerang_index] = 0;
        ObjQSpeedFrac[boomerang_index] = SlowingQSpeed;
        MovingDir = ObjDir[boomerang_index];
        bool slowed = true;
        if (!((MovingDir & Dir_Left) && ObjX[boomerang_index] < LeftEdgeX)) {
            Obj_MoveByQSpeed(boomerang_index);
            slowed = --ObjMovingLimit[boomerang_index] == 0;   /* a frame count in this state */
        }
        if (slowed) {
            ObjMovingLimit[boomerang_index] = ReturnSlowCount;
            ObjState[boomerang_index] = Flight_ReturnSlow;
        }
        return Boomerang_AnimateAndCheckCollision(boomerang_index);
    }

    /* Return to the thrower: Link for his boomerang, else the monster that threw it. */
    ObjGridOffset[boomerang_index] = 0;
    u8 thrower = boomerang_index >= Sword_Id ? Link_Id : ObjRefId[boomerang_index];
    Dir_GetDirsAndDistancesToTarget(thrower, boomerang_index);

    if (AxesNear == BothAxes) {
        ObjMovingLimit[boomerang_index] = 0;
        if (boomerang_index >= Sword_Id) {
            ObjState[Link_Id] |= LinkState_UsingItem2;
            ObjAnimCounter[Link_Id] = 1;    /* his state advances on his next update */
            ObjState[Boomerang_Id] = 0;     /* the boomerang or the food can be used again */
            return boomerang_index;
        }
        u8 random = Random[boomerang_index];
        u8 wait = random < CatchShortRandom ? CatchWaitShort : random < CatchMediumRandom ? CatchWaitMedium : CatchWaitLong;
        ObjTimer[ObjRefId[boomerang_index]] = wait;
        ObjState[ObjRefId[boomerang_index]] = 0;
        MonsterShot_DestroyCounted(boomerang_index);
        return boomerang_index;
    }

    /* Toward the thrower: speed index 0 (all horizontal) to 8 (all vertical). Boomerang_SetReturnSpeed
     * halves the q-speed in state $4x and counts down to $50. ObjDir is left horizontal. */
    u8 speed_index = Dir_CalcAimSpeedIndex(AimMiddle);
    Boomerang_SetReturnSpeed(Boomerang_ReturnQSpeedsY[speed_index], boomerang_index);
    MovingDir = ThrowerDirY;
    ObjDir[boomerang_index] = ThrowerDirY;
    Obj_MoveByQSpeed(boomerang_index);
    Boomerang_SetReturnSpeed(Boomerang_ReturnQSpeedsX[speed_index], boomerang_index);
    MovingDir = ThrowerDirX;
    ObjDir[boomerang_index] = ThrowerDirX;
    Obj_MoveByQSpeed(boomerang_index);
    return Boomerang_AnimateAndCheckCollision(boomerang_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_AnimateAndCheckCollision  bank 7 $F6B8                 asm:Boomerang_AnimateAndCheckCollision
 * Advances a boomerang's spin every 2 frames, then draws it (a monster's also tests Link first).
 *
 * On the frame the spin advances a monster's boomerang skips the test: it can touch Link every other
 * frame. Link's plays its sound then (Boomerang_PlaySfx allows it once per $0A frames).
 */
u8 Boomerang_AnimateAndCheckCollision(u8 boomerang_index /*X*/)  /* returns X */
{
    if (--ObjAnimCounter[boomerang_index] != 0)
        return Boomerang_DrawAndCheckCollision(boomerang_index);
    ObjAnimCounter[boomerang_index] = SpinFrames;
    ObjState[boomerang_index]++;
    ObjState[boomerang_index] &= SpinStepWrap;
    if (boomerang_index < Sword_Id)
        return Boomerang_DrawSpinFrame(boomerang_index);
    Boomerang_PlaySfx(Sfx_Boomerang);
    return Boomerang_DrawAndCheckCollision(boomerang_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_DrawAndCheckCollision  bank 7 $F6D3                       asm:Boomerang_DrawAndCheckCollision
 * Draws a boomerang; a monster's boomerang that touches Link first turns into a spark (state $20).
 *
 * Link_CheckMonsterTouch harms Link or lets him parry, and reports a touch only in state $1x. After the
 * spark's 3 frames the boomerang returns in state $50.
 */
u8 Boomerang_DrawAndCheckCollision(u8 boomerang_index /*X*/)  /* returns X */
{
    if (boomerang_index < Sword_Id) {
        Link_CheckMonsterTouch(boomerang_index);
        if (IsShotCollidingWithLink) {
            ObjAnimCounter[boomerang_index] = SparkFrames;
            ObjState[boomerang_index] = Flight_Spark;
        }
    }
    return Boomerang_DrawSpinFrame(boomerang_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_DrawSpinFrame  bank 7 $F6E8                                       asm:Boomerang_DrawSpinFrame
 * Picks the boomerang's frame and sprite attributes for its spin step and draws it.
 *
 * Step 0-7, or 8 for the spark ($28). Every boomerang, a monster's too, takes palette row 4 +
 * InvMagicBoomerang.
 */
u8 Boomerang_DrawSpinFrame(u8 boomerang_index /*X*/)  /* returns X */
{
    DrawX = 0;      /* no offset from the object's position */
    u8 step = ObjState[boomerang_index] & SpinStepMask;
    DrawY = 0;
    WeaponFrame = Boomerang_FrameCycle[step];
    LeftAttr = Boomerang_SpriteAttrCycle[step];
    /* asm: the addition is skipped for an attribute of 8, which no Boomerang_SpriteAttrCycle entry is. */
    LeftAttr += InvMagicBoomerang;
    return Arrow_DrawArrowOrBoomerang(boomerang_index, ItemSlot_Boomerang);
}

/* ------------------------------------------------------------------------------------------------
 * Arrow_OffsetAndDraw  bank 7 $F714                                               asm:Arrow_OffsetAndDraw
 * Draws an arrow, shifted so that the narrow sprite lines up with its flight path.
 *
 * dir_index = the arrow's direction index; the attributes [04] and [05], WeaponFrame and the flip are set. The
 * sprite is 4 pixels left of a vertical arrow, 3 below a horizontal one.
 */
u8 Arrow_OffsetAndDraw(u8 arrow_index /*X*/, u8 dir_index /*Y*/)  /* returns X */
{
    DrawX = Arrow_SpriteOffsetsXByRDir[dir_index];
    DrawY = Arrow_SpriteOffsetsYByRDir[dir_index];
    return Arrow_DrawArrowOrBoomerang(arrow_index, ItemSlot_Arrow);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Arrow_DrawArrowOrBoomerang  bank 7 $F720                                 asm:Arrow_DrawArrowOrBoomerang
 * Draws an arrow or boomerang (item slot in Y) at its position plus [00], [01]; a spark in row 5.
 */
u8 Arrow_DrawArrowOrBoomerang(u8 obj_index /*X*/, u8 item_slot /*Y*/)  /* returns X */
{
    DrawX = ObjX[obj_index] + DrawX;
    DrawY = ObjY[obj_index] + DrawY;
    if ((ObjState[obj_index] & Flight_StateMask) == Flight_Spark)
        Anim_SetSpriteDescriptorAttributes(SparkAttr);
    u8 unused_y;
    Anim_WriteItemSprites(obj_index, item_slot, &obj_index, &unused_y);
    return obj_index;
}

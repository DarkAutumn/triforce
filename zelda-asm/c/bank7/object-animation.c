/* bank7/object-animation.c: src/bank7/object-animation.asm as pseudo-C.
 *
 * The spawn cloud and the death sparkle (metastates), the walking animation (ObjAnimFrame flips every 6
 * frames; sideways frames 0 and 1, down 2, up 3, the vertical ones flipped on alternate frames), the
 * sprite descriptor's position and flip, and the steps of Link's item-use state.
 */
#include "../zelda.h"

/* Scratch bytes: the sprite descriptor. */
#define DrawX          Tmp[0x00]
#define AnimReload     Tmp[0x00]    /* Anim_RollOverCounter: the counter's new value */
#define DrawY          Tmp[0x01]
#define SparkleImage   Tmp[0x0C]
#define DrawFlipped    Tmp[0x0F]

#define MetastateStepMask     0x0F
#define MetastateFrames       6     /* every step begun here lasts 6 frames */
#define SparkleAttr           1     /* sprite palette 1, not flipped */
#define ItemSlot_Sparkle      0x24
#define WalkFrames            6     /* the walking frame flips every 6 frames */
#define WalkFrame_Down        2
#define WalkFrame_Up          3
#define LinkState_UseStepMask 0x0F

/* ------------------------------------------------------------------------------------------------
 * Obj_AnimateMetastate  bank 7 $FA0C                                             asm:Obj_AnimateMetastate
 * Draws an object's spawn cloud or death sparkle and advances ObjMetastate when its timer is 0.
 *
 * Cloud: metastates 1-3 draw cloud images 1-3. Sparkle: $10 is not drawn and advances at once (whatever
 * the timer holds); $11-$13 draw sparkle images 1, 0, 1. The caller (Obj_UpdateMetastate) handles the end
 * values 4 and $14.
 */
u8 Obj_AnimateMetastate(u8 obj_index /*X*/)  /* returns X */
{
    Anim_FetchObjPosForSpriteDescriptor(obj_index);
    u8 metastate = ObjMetastate[obj_index];
    if (metastate < Metastate_Dying) {
        obj_index = Anim_DrawCloud(metastate & MetastateStepMask, obj_index);
        if (ObjTimer[obj_index] != 0)
            return obj_index;
    } else if ((metastate & MetastateStepMask) != 0) {
        SparkleImage = metastate & 1;
        Anim_SetSpriteDescriptorAttributes(SparkleAttr);
        u8 unused_y;
        Anim_WriteItemSprites(obj_index, ItemSlot_Sparkle, &obj_index, &unused_y);
        if (ObjTimer[obj_index] != 0)
            return obj_index;
    }
    ObjTimer[obj_index] = MetastateFrames;
    ObjMetastate[obj_index]++;
    return obj_index;
}

/* ------------------------------------------------------------------------------------------------
 * Link_AnimateWalking  bank 7 $FA3C                                               asm:Link_AnimateWalking
 * Advances Link's walking animation when he is moving or busy, then picks his walking frame.
 *
 * link_index = Link_Id (the caller sets it). The counter runs while Link's state is not 0 (an item in use,
 * halted), in modes 4 and $10, or while a direction is held; otherwise the frame stays. Returns the frame;
 * leaves the position in DrawX, DrawY and the flip in DrawFlipped.
 */
u8 Link_AnimateWalking(u8 link_index /*X*/)  /* returns Y */
{
    if (ObjState[Link_Id] != 0 || GameMode == Mode_EnterRoom || GameMode == Mode_Stairs
        || ObjInputDir[Link_Id] != Dir_None)
        return Anim_AnimateObjWalking(link_index);
    return Anim_SetUpWalkingSprites(link_index);
}

/* ------------------------------------------------------------------------------------------------
 * Anim_AnimateObjWalking  bank 7 $FA4F                                         asm:Anim_AnimateObjWalking
 * Counts down an object's animation counter, flips its walking frame every 6 frames, picks the frame.
 *
 * For Link the counter reaching 0 also steps his item-use state.
 */
u8 Anim_AnimateObjWalking(u8 obj_index /*X*/)  /* returns Y */
{
    if (--ObjAnimCounter[obj_index] == 0) {
        if (obj_index == Link_Id)
            Link_AdvanceItemUseState();
        AnimReload = WalkFrames;
        Anim_RollOverCounter(obj_index);
    }
    return Anim_SetUpWalkingSprites(obj_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_SetUpWalkingSprites  bank 7 $FA62                                     asm:Anim_SetUpWalkingSprites
 * Picks the walking frame and flip for the object's facing direction; entry that skips the counter.
 */
u8 Anim_SetUpWalkingSprites(u8 obj_index /*X*/)  /* returns Y */
{
    Anim_FetchObjPosForSpriteDescriptor(obj_index);
    u8 vertical = ObjDir[obj_index] & Dir_Vertical;
    if (vertical == 0)
        return Anim_SetUpHorizontalWalkingSprites(obj_index);
    u8 frame = (vertical & Dir_Up) ? WalkFrame_Up : WalkFrame_Down;
    Anim_SetObjHFlipForSpriteDescriptor(obj_index);    /* falls in */
    return frame;
}

/* ------------------------------------------------------------------------------------------------
 * Anim_SetObjHFlipForSpriteDescriptor  bank 7 $FA72               asm:Anim_SetObjHFlipForSpriteDescriptor
 * Sets the horizontal flip [0F] from the object's animation frame (0 or 1).
 *
 * The up and down walking frames animate by flipping on alternate animation frames.
 */
void Anim_SetObjHFlipForSpriteDescriptor(u8 obj_index /*X*/)
{
    DrawFlipped = ObjAnimFrame[obj_index];
}

/* ------------------------------------------------------------------------------------------------
 * Anim_SetUpHorizontalWalkingSprites  bank 7 $FA78                 asm:Anim_SetUpHorizontalWalkingSprites
 * Second half of Anim_SetUpWalkingSprites for an object facing left or right.
 *
 * Frame 0 or 1 by ObjAnimFrame; flipped when not facing right.
 */
u8 Anim_SetUpHorizontalWalkingSprites(u8 obj_index /*X*/)  /* returns Y */
{
    u8 frame = ObjAnimFrame[obj_index] != 0 ? 1 : 0;
    if (!(ObjDir[obj_index] & Dir_Right))
        DrawFlipped++;
    return frame;
}

/* ------------------------------------------------------------------------------------------------
 * Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor  bank 7 $FA89
 *                                                 asm:Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor
 * Counts down an object's animation counter with a caller-chosen period, then fetches its position.
 */
void Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(u8 period /*A*/, u8 obj_index /*X*/)
{
    AnimReload = period;
    if (--ObjAnimCounter[obj_index] == 0)
        Anim_RollOverCounter(obj_index);
    Anim_FetchObjPosForSpriteDescriptor(obj_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_FetchObjPosForSpriteDescriptor  bank 7 $FA93               asm:Anim_FetchObjPosForSpriteDescriptor
 * Copies an object's position into the sprite descriptor and clears the horizontal flip.
 *
 * Returns 0.
 */
u8 Anim_FetchObjPosForSpriteDescriptor(u8 obj_index /*X*/)
{
    DrawX = ObjX[obj_index];
    DrawY = ObjY[obj_index];
    DrawFlipped = 0;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Anim_RollOverCounter  bank 7 $FAA0                                             asm:Anim_RollOverCounter
 * Reloads an object's animation counter and toggles its animation frame between 0 and 1.
 */
void Anim_RollOverCounter(u8 obj_index /*X*/)
{
    ObjAnimCounter[obj_index] = AnimReload;
    ObjAnimFrame[obj_index] ^= 1;
}

/* ------------------------------------------------------------------------------------------------
 * Link_AdvanceItemUseState  bank 7 $FAAE                                     asm:Link_AdvanceItemUseState
 * Steps Link's sword/item-use state: $10 -> $11 -> $31 -> idle, $20 -> $21 -> $31 -> idle.
 *
 * Called when Link's ObjAnimCounter reaches 0, so a step lasts what the counter was loaded with (6 frames
 * unless other code sets it). Only bits $30 pick the step; the end keeps bits $C0, so a halted Link stays
 * halted; a state with bits $30 clear is left alone. ObjAnimFrame = 1, which the caller's toggle right
 * after makes 0 for the step that begins.
 */
void Link_AdvanceItemUseState(void)
{
    u8 use = ObjState[Link_Id] & LinkState_UseMask;
    if (use == LinkState_UsingItem || use == LinkState_UsingItem2) {
        if ((ObjState[Link_Id] & LinkState_UseStepMask) == 0)
            ObjState[Link_Id]++;                    /* $10 -> $11, $20 -> $21 */
        else
            ObjState[Link_Id] |= LinkState_UseMask; /* $11 or $21 -> $31 */
        ObjAnimFrame[Link_Id] = 1;
    } else if (use == LinkState_UseLastStep) {
        ObjState[Link_Id] &= LinkState_HaltMask;    /* the use is over */
    }
}

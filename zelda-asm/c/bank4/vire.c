/* bank4/vire.c: src/bank4/vire.asm as pseudo-C.
 *
 * The Vire (type $12): wanders toward Link, hopping while it walks sideways; a hit that does not kill it
 * sends it flying (state 1, the Zol's slide) until something blocks it, and then it splits into two red
 * Keese.
 */
#include "../zelda.h"

#define VireState_Wander      0
#define VireState_Fly         1       /* Zol_State1Slide, the Zol's: flies until blocked, then state 2 */
#define VireState_Split       2
#define VireTurnRate          0x80
#define KeesePerVire          2
#define VireAnimTime          0x0A
#define FacingUpImageShift    2       /* Dir_Up >> 2: frame images 2-3 when facing up */

#define Dir_Horizontal        (Dir_Right | Dir_Left)

#define NewObjectType   Tmp[0x00]   /* Shooter_Shoot: the type to make */

/* ------------------------------------------------------------------------------------------------
 * Vire_Update  bank 4 $9D57                                                           asm:Vire_Update
 * Updates a Vire: runs its state, then checks collisions and draws it, or splits it into two red Keese.
 *
 * vire_index = object slot. The split comes on the frame the state reaches VireState_Split: the Vire is
 * destroyed and each Keese is made (at its position and direction, by the "shoot" routine) only if a slot
 * is free; RoomObjCount goes up by 1 either way. A split Vire drops nothing and counts no kill.
 */
void Vire_Update(u8 vire_index /*X*/)  /* clobbers X */
{
    vire_index = Vire_UpdateState(vire_index);

    if (ObjState[vire_index] < VireState_Split) {
        vire_index = Vire_CheckCollisions(vire_index);
        Vire_Draw(vire_index);
        return;
    }

    RoomObjCount++;                     /* one monster gone, two made */
    Obj_DestroyMonster(vire_index);
    for (int keese = 0; keese < KeesePerVire; keese++) {
        u8 type_seen, free_slot;
        if (!Obj_FindEmptyMonsterSlot(&type_seen, &free_slot))
            continue;
        NewObjectType = RedKeese;
        u8 keese_index;
        Shooter_Shoot(&keese_index);
    }
}

/* ------------------------------------------------------------------------------------------------
 * Vire_UpdateState  bank 4 $9D82                                                 asm:Vire_UpdateState
 * Runs the handler for the Vire's state (0 wander and hop, 1 fly away after a hit).
 *
 * State 2 is never dispatched: it is set inside this call and Vire_Update then destroys the Vire.
 */
u8 Vire_UpdateState(u8 vire_index /*X*/)  /* returns X */
{
    switch (ObjState[vire_index]) {
    case VireState_Wander:
        return Vire_State0Wander(vire_index);
    case VireState_Fly:
        Zol_State1Slide(vire_index);
        break;
    }
    return vire_index;
}

/* ------------------------------------------------------------------------------------------------
 * Vire_State0Wander  bank 4 $9D9B                                               asm:Vire_State0Wander
 * Vire state 0: wanders toward Link (turn rate $80) and hops while facing left or right.
 *
 * The hop adds Vire_HopYOffsets[|grid offset|] to Y every frame (not once per pixel): at the default
 * q-speed $20 it peaks 16 pixels up, once per square. No hop while facing up or down, with the clock or
 * while stunned.
 */
u8 Vire_State0Wander(u8 vire_index /*X*/)  /* returns X */
{
    vire_index = Wanderer_Update(VireTurnRate, vire_index);

    bool frozen = InvClock != 0 || ObjStunTimer[vire_index] != 0;
    if (frozen || (ObjDir[vire_index] & Dir_Horizontal) == 0)
        return vire_index;

    u8 offset = ObjGridOffset[vire_index];
    u8 hop_index = Math_Abs(offset, (s8)offset < 0);
    ObjY[vire_index] += Vire_HopYOffsets[hop_index];
    return vire_index;
}

/* ------------------------------------------------------------------------------------------------
 * Vire_CheckCollisions  bank 4 $9DBD                                         asm:Vire_CheckCollisions
 * Checks a wandering Vire's collisions and starts the split if it was hit and survived.
 *
 * Flying off to split, it checks nothing: it can neither be hit nor hurt Link. A running invincibility
 * timer means a weapon harmed it this frame (the damage code already turned it to face the weapon's
 * way); the boomerang only stuns it and starts no split.
 */
u8 Vire_CheckCollisions(u8 vire_index /*X*/)  /* returns X */
{
    if (ObjState[vire_index] != VireState_Wander)
        return vire_index;
    u8 unused_y;
    Collision_CheckMonsterVsWeaponsAndLink(&vire_index, &unused_y);
    if (ObjMetastate[vire_index] != Metastate_Normal)
        return vire_index;                      /* dying: no split */
    if (ObjInvincibilityTimer[vire_index] != 0)
        ObjState[vire_index]++;                 /* VireState_Fly */
    return vire_index;
}

/* ------------------------------------------------------------------------------------------------
 * Vire_Draw  bank 4 $9DD1                                                               asm:Vire_Draw
 * Animates and draws a Vire: frame images 0-1 normally, 2-3 when it faces up.
 */
void Vire_Draw(u8 vire_index /*X*/)  /* clobbers X */
{
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(VireAnimTime, vire_index);
    u8 frame = ((ObjDir[vire_index] & Dir_Up) >> FacingUpImageShift) + ObjAnimFrame[vire_index];
    u8 unused_x, unused_y;
    Anim_DrawObjectMirrored(frame, vire_index, &unused_x, &unused_y);
}

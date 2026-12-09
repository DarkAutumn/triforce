/* bank4/darknut-gibdo.c: asm/bank4/darknut-gibdo.asm as pseudo-C.
 *
 * The Darknut (RedDarknut, BlueDarknut) and the Gibdo: both walk the grid as wanderers and hurt Link by touch
 * only. The Darknut's shield is not here: the collision code parries a weapon whose direction is the exact
 * opposite of the Darknut's (Damage_HandleWeaponHit, Damage_ParryOrShove in bank 1).
 */
#include "../zelda.h"

#define DarknutInvincibility  0xF6   /* refuses every damage type but $01 (sword class) and $08 (bomb) */
#define RedDarknutQSpeed      0x20   /* 0.5 pixel a frame */
#define BlueDarknutQSpeed     0x28   /* 0.625 pixel a frame */
#define WandererTurnRate      0x80   /* turns toward the target on 129 rolls in 256 */
#define FramesPerAnimFrame    8

/* Frame images: the base image is the direction >> 2 (0 right or left, 1 down, 2 up); +3 on animation
 * frame 1. */
#define DirToImageShift       2
#define WalkImageOffset       3
#define GibdoImage            0

#define FlipHorizontally Tmp[0x0F]   /* the sprite descriptor's horizontal flip, set up by the Anim_ calls */

/* ------------------------------------------------------------------------------------------------
 * Darknut_Init  bank 4 $9B20                                                          asm:Darknut_Init
 * Initializes a Darknut (type $0B red, $0C blue): weapon immunities, speed, facing direction.
 *
 * HP comes from Obj_TypeHpPairs: red $40, blue $80.
 */
void Darknut_Init(u8 darknut_index /*X*/)
{
    ObjInvincibilityMask[darknut_index] = DarknutInvincibility;
    bool red = ObjType[darknut_index] == RedDarknut;
    ObjQSpeedFrac[darknut_index] = red ? RedDarknutQSpeed : BlueDarknutQSpeed;
    Walker_Init(darknut_index);
}

/* ------------------------------------------------------------------------------------------------
 * Gibdo_Update  bank 4 $9B36                                                          asm:Gibdo_Update
 * Updates a Gibdo (type $30): wanders with turn rate $80, checks collisions, draws itself.
 *
 * Its init is Walker_Init alone: it keeps the room entry q-speed $20 and a mask of 0, so every weapon
 * hurts it and the boomerang stuns it. One image, flipped on every other animation frame; the animation
 * runs even when it does not move.
 */
void Gibdo_Update(u8 gibdo_index /*X*/)  /* clobbers X */
{
    gibdo_index = Wanderer_Update(WandererTurnRate, gibdo_index);
    u8 unused_y = Unused;                    /* Y is only handed back */
    Collision_CheckMonsterVsWeaponsAndLink(&gibdo_index, &unused_y);
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(FramesPerAnimFrame, gibdo_index);
    Anim_SetObjHFlipForSpriteDescriptor(gibdo_index);     /* flip on animation frame 1 */
    Anim_DrawObjectNotMirrored(GibdoImage, gibdo_index);
}

/* ------------------------------------------------------------------------------------------------
 * Darknut_Update  bank 4 $9B4B                                                      asm:Darknut_Update
 * Updates a Darknut (types $0B, $0C): wanders with turn rate $80, checks collisions, draws itself.
 *
 * The stun timer is zeroed every frame after the collision check: no stun holds a Darknut.
 */
void Darknut_Update(u8 darknut_index /*X*/)  /* clobbers X */
{
    darknut_index = Wanderer_Update(WandererTurnRate, darknut_index);
    u8 unused_y = Unused;
    Collision_CheckMonsterVsWeaponsAndLink(&darknut_index, &unused_y);
    ObjStunTimer[darknut_index] = 0;
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(FramesPerAnimFrame, darknut_index);

    u8 dir = ObjDir[darknut_index];
    if (dir == Dir_Left)
        FlipHorizontally++;                  /* the call above left it 0 */
    u8 image = dir >> DirToImageShift;
    if (ObjAnimFrame[darknut_index] != 0) {
        image += WalkImageOffset;
        /* Images 2 and 5 are the same tiles: facing up, the flip is what animates the walk. */
        if (dir == Dir_Up)
            FlipHorizontally++;
    }
    Anim_DrawObjectNotMirrored(image, darknut_index);
}

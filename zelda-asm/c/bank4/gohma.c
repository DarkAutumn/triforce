/* bank4/gohma.c: src/bank4/gohma.asm as pseudo-C.
 *
 * Gohma (types $33, $34): it goes $20 pixels out (right, left or down) and $20 back, 1 pixel every 2
 * frames; its eye opens for $80 frames every 384 to 510 frames; it shoots a fireball every $41 frames. Only
 * an arrow flying up into the fully open eye (state 3, $60 frames of each opening) hurts it. Collisions are
 * tested in 5 parts 8 pixels apart; the eye is parts 3 and 4.
 */
#include "../zelda.h"

#define RightRoll             0xB0   /* Random >= this: right (80 in 256) */
#define LeftRoll              0x60   /* >= this: left (80 in 256); else down (96 in 256) */
#define HalfPixelStep         0x80   /* added to the fraction: 1 pixel every second frame */
#define SprintLength          0x20   /* pixels out, then back */

#define EyeOpenTime           0x80
#define NextOpenBase          0xC0   /* NextOpen = $C0 OR Random, counted every second frame */
#define EyeHalfOpen           2
#define EyeFullyOpen          3      /* the only state an arrow hurts */
#define FullyOpenFrom         0x70   /* the open timer, before its decrement: $6F-$10 fully open */
#define FullyOpenTo           0x10
#define ClosedEyeFrameTime    8      /* closed, the image alternates 1, 0 every 8 frames */
#define ClosedEyeImageBit     0x01

#define ShootInterval         0x41

#define LegsFrameTime         0x10
#define RightSide             1
#define LeftSide              0
#define LegImageBit           0x01
#define FirstLegImage         4
#define GohmaPaletteBase      0x32   /* palette row = type - this: 1 for $33, 2 for $34 */

#define FirstPartOffset       0x10   /* parts at ObjX - $10 to ObjX + $10 */
#define PartSpacing           8
#define PartCount             5
#define EyePartA              3      /* the part at ObjX */
#define EyePartB              4      /* at ObjX - 8 */
#define ArrowSparkState       0x28   /* the collision code then stores $20 and counter 3 itself */
#define ArrowSparkTime        4
#define Tune0_Parry           0x01

/* Scratch bytes. */
#define MoveDirBit        Tmp[0x02]   /* the direction bit tested: 1 2 4 8 */
#define SpriteX           Tmp[0x00]
#define SpriteY           Tmp[0x01]
#define Part              Tmp[0x0F]   /* the collision part 5 to 1; read by the weapon code and the shove */

/* ------------------------------------------------------------------------------------------------
 * Gohma_Update  bank 4 $A316                                                          asm:Gohma_Update
 * Updates Gohma: moves it out and back, runs the eye's open/closed cycle, shoots, draws, collides.
 *
 * Movement: a new direction when Gohma_ObjGoStraight is 0 (no move that frame); then $20 pixels, reverse,
 * $20 back, and pick again: it always comes back to its start ($80, $70) and never goes above it. No room
 * bound or tile test. Eye: the next-open counter drops every second frame, also while the eye is open;
 * by the open timer before the frame's decrement: $80-$70 half open, $6F-$10 fully open, $0F-$01 half
 * open; closed, the image alternates 1, 0 (it can stay half open up to 7 frames after closing).
 */
void Gohma_Update(u8 gohma_index /*X*/)  /* clobbers X */
{
    if (Gohma_ObjGoStraight[gohma_index] == 0) {
        u8 roll = Random[gohma_index];
        ObjDir[gohma_index] = roll >= RightRoll ? Dir_Right : roll >= LeftRoll ? Dir_Left : Dir_Down;
        Gohma_ObjGoStraight[gohma_index]++;
    } else {
        /* asm:Gohma_Update@Move */
        u16 fraction = Gohma_ObjPosFrac[gohma_index] + HalfPixelStep;
        Gohma_ObjPosFrac[gohma_index] = (u8)fraction;
        if (fraction > 0xFF) {
            Gohma_ObjDistTraveled[gohma_index]++;
            u8 dir = ObjDir[gohma_index];
            MoveDirBit = Dir_Right;
            if (dir & MoveDirBit)
                ObjX[gohma_index]++;
            MoveDirBit <<= 1;
            if (dir & MoveDirBit)
                ObjX[gohma_index]--;
            MoveDirBit <<= 1;
            if (dir & MoveDirBit)
                ObjY[gohma_index]++;
            MoveDirBit <<= 1;
            if (dir & MoveDirBit)
                ObjY[gohma_index]--;          /* only on the way back from down */

            if (Gohma_ObjDistTraveled[gohma_index] == SprintLength) {
                Gohma_ObjDistTraveled[gohma_index] = 0;
                Dir_ReverseObjDir8(gohma_index);
                u8 sprints_before = Gohma_ObjSprints[gohma_index]++;
                if (sprints_before & 1)
                    Gohma_ObjGoStraight[gohma_index] = 0;    /* that was the way back: pick again */
            }
        }
    }

    /* asm:Gohma_Update@AnimateEye */
    if (Gohma_ObjNextOpenEyeCounter[gohma_index] == 0) {
        Gohma_ObjEyeOpenTimer[gohma_index] = EyeOpenTime;
        Gohma_ObjNextOpenEyeCounter[gohma_index] = NextOpenBase | Random[gohma_index];
    }
    if (FrameCounter & 1)
        Gohma_ObjNextOpenEyeCounter[gohma_index]--;

    u8 open_time = Gohma_ObjEyeOpenTimer[gohma_index];
    if (open_time != 0) {
        Gohma_ObjEyeOpenTimer[gohma_index]--;
        bool fully_open = open_time < FullyOpenFrom && open_time >= FullyOpenTo;
        Gohma_ObjEyeState[gohma_index] = fully_open ? EyeFullyOpen : EyeHalfOpen;
    } else if (++Gohma_ObjEyeAnimCounter[gohma_index] == ClosedEyeFrameTime) {
        /* asm:Gohma_Update@AnimateClosedEye */
        Gohma_ObjEyeAnimCounter[gohma_index] = 0;
        Gohma_ObjEyeState[gohma_index] = (Gohma_ObjEyeState[gohma_index] & ClosedEyeImageBit) ^ ClosedEyeImageBit;
    }

    /* asm:Gohma_Update@ShootAnimateCollide: a fireball whatever the eye does; a full object table stops it. */
    if (--Gohma_ObjShootTimer[gohma_index] == 0) {
        Gohma_ObjShootTimer[gohma_index] = ShootInterval;
        u8 fireball_index;
        Fireball_Shoot(BossFireball, &gohma_index, &fireball_index);
    }
    gohma_index = Gohma_AnimateAndDraw(Gohma_ObjEyeState[gohma_index], gohma_index);
    Gohma_CheckCollisions(gohma_index);
}

/* ------------------------------------------------------------------------------------------------
 * Gohma_AnimateAndDraw  bank 4 $A3E3                                          asm:Gohma_AnimateAndDraw
 * Draws Gohma: the eye at its position with the given frame image, then the legs on both sides.
 *
 * eye_image = Gohma_ObjEyeState: 0 or 1 closed, 2 half open, 3 fully open. The legs change frame every
 * $10 frames.
 */
u8 Gohma_AnimateAndDraw(u8 eye_image /*A*/, u8 gohma_index /*X*/)  /* returns X */
{
    Anim_FetchObjPosForSpriteDescriptor(gohma_index);
    Gohma_SetSpriteAttributes(gohma_index);
    gohma_index = Anim_DrawObjectMirrored(eye_image, gohma_index);
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(LegsFrameTime, gohma_index);
    gohma_index = Gohma_DrawLegsOneSide(gohma_index, RightSide);
    return Gohma_DrawLegsOneSide(gohma_index, LeftSide);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Gohma_DrawLegsOneSide  bank 4 $A3FA                                        asm:Gohma_DrawLegsOneSide
 * Draws the legs on one side of Gohma, $10 pixels left or right of the eye.
 *
 * Two images (4, 5) and two animation frames: frame 0 shows 4 left, 5 right, unflipped; frame 1 shows 5
 * left, 4 right, flipped.
 */
u8 Gohma_DrawLegsOneSide(u8 gohma_index /*X*/, u8 side /*Y*/)  /* returns X */
{
    SpriteX = ObjX[gohma_index] + Gohma_LegOffsetsX[side];
    SpriteY = ObjY[gohma_index];
    Gohma_SetSpriteAttributes(gohma_index);
    Anim_SetObjHFlipForSpriteDescriptor(gohma_index);
    u8 image = ((side + ObjAnimFrame[gohma_index]) & LegImageBit) + FirstLegImage;
    gohma_index = Anim_DrawObjectNotMirrored(image, gohma_index);
    return gohma_index;
}

/* ------------------------------------------------------------------------------------------------
 * Gohma_SetSpriteAttributes  bank 4 $A419                                asm:Gohma_SetSpriteAttributes
 * Sets both sprite attribute bytes to Gohma's palette row: object type - $32 (1 for $33, 2 for $34).
 */
void Gohma_SetSpriteAttributes(u8 gohma_index /*X*/)
{
    Anim_SetSpriteDescriptorAttributes(ObjType[gohma_index] - GohmaPaletteBase);
}

/* ------------------------------------------------------------------------------------------------
 * Gohma_CheckCollisions  bank 4 $A422                                        asm:Gohma_CheckCollisions
 * Checks Gohma's collisions with Link and his weapons in five parts, 8 pixels apart.
 *
 * Part 5 at ObjX - $10 ... part 1 at ObjX + $10, left to right; each runs the whole collision test, so
 * Link is harmed by any part. An arrow sparks on the first part it overlaps: it reaches the eye only with
 * its hit point at ObjX - 1 to ObjX + $0E.
 */
void Gohma_CheckCollisions(u8 gohma_index /*X*/)
{
    u8 saved_x = ObjX[gohma_index];
    ObjX[gohma_index] = saved_x - FirstPartOffset;
    Part = PartCount;
    do {
        u8 unused_y = Unused;                /* Y is only handed back */
        Collision_CheckMonsterVsWeaponsAndLink(&gohma_index, &unused_y);
        ObjX[gohma_index] += PartSpacing;
    } while (--Part != 0);
    ObjX[gohma_index] = saved_x;
}

/* ------------------------------------------------------------------------------------------------
 * Gohma_HandleWeaponCollision  bank 4 $A440                            asm:Gohma_HandleWeaponCollision
 * Decides what a weapon that got past Gohma's invincibility mask does: harm through the eye, or parry.
 *
 * Only the arrow passes the mask. It hurts only on part 3 or 4, with the eye fully open, flying up. A hit
 * that counts still ends with the parry sound, which replaces the "harmed" request.
 */
void Gohma_HandleWeaponCollision(u8 gohma_index /*X*/, u8 weapon_index /*Y*/)
{
    if (weapon_index == Arrow_Id) {
        ObjState[weapon_index] = ArrowSparkState;
        ObjAnimCounter[weapon_index] = ArrowSparkTime;
    }
    bool eye_part = Part == EyePartA || Part == EyePartB;
    if (eye_part && Gohma_ObjEyeState[gohma_index] == EyeFullyOpen && ObjDir[weapon_index] == Dir_Up) {
        SampleRequest = Sample_BossCry;
        Damage_DealToMonster(gohma_index);
        Sample_PlayBossDeathCryIfDying(gohma_index);
    }
    Tune0Request = Tune0_Parry;
}

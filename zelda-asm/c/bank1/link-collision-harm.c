/* bank1/link-collision-harm.c: src/bank1/link-collision-harm.asm as pseudo-C (code bank 1, run from RAM).
 *
 * A monster or monster shot touching Link: the overlap test, the shield's parry, the damage lookup, the
 * rings' halving, the hearts' subtraction and the switch to the death mode. Damage is a 16-bit amount of
 * hearts: whole hearts in the high byte (DamageHearts), 1/256 hearts in the low one (DamageFraction).
 */
#include "../zelda.h"

/* Scratch bytes. */
#define WeaponIndex     Tmp[0x00]    /* 0: Link's slot, for Collision_TestPoints */
#define LinkMiddleX     Tmp[0x04]    /* point 2 of the test; point 1 is the object's middle ([02],[03]) */
#define LinkMiddleY     Tmp[0x05]
#define Collided        Tmp[0x06]    /* 1 when the object overlaps Link and was not parried */
#define DamageType      Tmp[0x09]
#define LinkHarmed      Tmp[0x0C]    /* 1 when Link_HarmByObjType ran */
#define DamageHearts    Tmp[0x0D]
#define DamageFraction  Tmp[0x0E]

#define TouchDistance        9       /* both axis distances under this: a touch */
#define ShotStateMask        0xF0
#define DamageHeartsMask     0x0F    /* Damage_ObjTypeDamageToLink: low nibble whole hearts, */
#define DamageFractionMask   0xF0    /*   high nibble sixteenths of a heart */
#define Hearts_FullMask      0x0F    /* HeartValues: low nibble full hearts, */
#define Hearts_ContainersMask 0xF0   /*   high nibble containers - 1 */
#define FullPartialHeart     0xFF    /* a heart borrowed into HeartPartial: $FF, not $100 */
#define Sample_Hurt          0x08    /* Sample_Play request bit */
#define Tune0_Parry          0x01    /* Tune0Request */
#define Ring_None            0

/* ------------------------------------------------------------------------------------------------
 * Link_CheckMonsterTouch  bank 1 (RAM) $7AA7                                  asm:Link_CheckMonsterTouch
 * Tests whether the monster or shot in slot X touches Link and, unless parried, harms and shoves him.
 *
 * Clears the results first (Collided, DamageType, LinkHarmed, IsShotCollidingWithLink; WeaponIndex = Link).
 * No touch while Link is invincible, the clock is held, or Link or the object is stunned: a stunned monster
 * cannot hurt Link by touch.
 */
u8 Link_CheckMonsterTouch(u8 obj_index /*X*/)  /* returns Y */
{
    Obj_GetMiddle(obj_index);

    IsShotCollidingWithLink = 0;
    Collided = false;
    DamageType = 0;
    LinkHarmed = false;
    u8 y = Link_Id;
    WeaponIndex = Link_Id;

    if ((ObjInvincibilityTimer[Link_Id] | InvClock | ObjStunTimer[Link_Id] | ObjStunTimer[obj_index]) != 0)
        return y;
    return Link_CheckMonsterTouch_NoReset(obj_index, y);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_CheckMonsterTouch_NoReset  bank 1 (RAM) $7AC5                  asm:Link_CheckMonsterTouch_NoReset
 * Second entry: the caller has set [02],[03] (object middle), [00] = 0 and cleared the results itself.
 *
 * Ganon enters here with his own middle point after testing Link's invincibility timer himself. A shot
 * (type FlyingRock and up) touches only while flying, and is parried when Link is not using an item and he
 * and the shot face opposite ways on one axis (a diagonal shot: either of its bits): rocks, $54, arrows and
 * boomerangs by any shield, the others by the magic shield, AimedFireball and MonsterShot5A never.
 * Returns Y: caller_y on the exits before the overlap test.
 */
u8 Link_CheckMonsterTouch_NoReset(u8 obj_index /*X*/, u8 caller_y /*Y*/)  /* returns Y */
{
    if (ObjState[Link_Id] == LinkState_Halted || IsLinkParalyzed != 0)
        return caller_y;

    u8 type = ObjType[obj_index];
    bool is_shot = type >= FlyingRock;
    if (is_shot && (ObjState[obj_index] & ShotStateMask) != ShotState_Flying)
        return caller_y;

    LinkMiddleX = ObjX[Link_Id] + ObjHalfSize;
    LinkMiddleY = ObjY[Link_Id] + ObjHalfSize;
    u8 weapon_index;
    if (!Collision_TestPoints(TouchDistance, &weapon_index))
        return weapon_index;
    if (!is_shot)
        return Link_HarmByObjType(obj_index);

    IsShotCollidingWithLink++;          /* set even when the shot is parried */
    if (type == AimedFireball || type == MonsterShot5A || (ObjState[Link_Id] & LinkState_StepMask) != 0)
        return Link_HarmByObjType(obj_index);

    u8 both_dirs = ObjDir[Link_Id] | ObjDir[obj_index];
    bool facing_opposite = (both_dirs & Dir_Vertical) == Dir_Vertical
                        || (both_dirs & Dir_Horizontal) == Dir_Horizontal;
    if (!facing_opposite)
        return Link_HarmByObjType(obj_index);

    bool any_shield_parries = type < Fireball || type >= MonsterArrow;
    if (!any_shield_parries && InvMagicShield == 0)
        return Link_HarmByObjType(obj_index);

    /* Parried: the collision is cancelled; IsShotCollidingWithLink stays 1. */
    Tune0Request = Tune0_Parry;
    Collided = false;
    return weapon_index;
}

/* ------------------------------------------------------------------------------------------------
 * Link_CheckMonsterTouch_Return  bank 1 (RAM) $7B39                     asm:Link_CheckMonsterTouch_Return
 * Shared exit of Link_CheckMonsterTouch.
 */
void Link_CheckMonsterTouch_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Link_HarmByObjType  bank 1 (RAM) $7B3A                                          asm:Link_HarmByObjType
 * Starts Link's knockback and harms him by the touching object's damage from Damage_ObjTypeDamageToLink.
 */
u8 Link_HarmByObjType(u8 attacker_index /*X*/)  /* returns Y */
{
    Shove_Begin(attacker_index);        /* $20 pixels away; invincibility timer $18 */
    LinkHarmed++;                       /* Wallmaster and Like-Like capture Link on this */

    u8 damage = Damage_ObjTypeDamageToLink[ObjType[attacker_index]];
    DamageHearts = damage & DamageHeartsMask;
    DamageFraction = damage & DamageFractionMask;
    return Link_BeHarmed(attacker_index);                   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_BeHarmed  bank 1 (RAM) $7B4F                                                    asm:Link_BeHarmed
 * Takes damage [0D]:[0E], halved per ring grade, from Link's hearts; starts death mode when he dies.
 *
 * Does not test Link's invincibility timer; the callers do. The help-drop counters are zeroed on every call,
 * even with no damage. Also entered by Link's own candle fire with X = the fire's slot ($10 or $11): ObjType
 * has 13 entries, so the whirlwind test then reads the bytes after it. Quirk kept: a heart borrowed into
 * HeartPartial is $FF, not $100, so a borrow costs 1/256 heart more than a 16-bit subtraction.
 * Returns Y = 0 (the ring loop's count).
 */
u8 Link_BeHarmed(u8 attacker_index /*X*/)  /* returns Y */
{
    if (ObjType[attacker_index] != Whirlwind)
        Sample_Play(Sample_Hurt);

    /* Each ring grade halves the 16-bit damage: blue 1/2, red 1/4. */
    for (u8 ring = InvRing; ring != Ring_None; ring--) {
        u16 damage = (u16)(DamageHearts << 8 | DamageFraction) >> 1;
        DamageHearts = damage >> 8;
        DamageFraction = (u8)damage;
    }

    for (;;) {
        WorldKillCount = 0;
        HelpDropCount = 0;
        IsHelpDropBomb = false;

        if (HeartPartial >= DamageFraction)
            break;
        /* Borrow: take what the partial heart lacks from one full heart. */
        DamageFraction -= HeartPartial;
        if ((HeartValues & Hearts_FullMask) == 0)
            goto died;
        HeartValues--;
        HeartPartial = FullPartialHeart;
    }
    HeartPartial -= DamageFraction;

    if ((HeartValues & Hearts_FullMask) >= DamageHearts) {
        HeartValues -= DamageHearts;
        return 0;
    }

died:
    /* Full hearts 0 (the containers stay), Link's state 0, the death mode, facing down. */
    HeartValues &= Hearts_ContainersMask;
    u8 zero = Mode_End();
    HeartPartial = zero;
    ObjState[Link_Id] = zero;
    GameMode = Mode_Death;
    ObjDir[Link_Id] = Dir_Down;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Link_BeHarmed_Return  bank 1 (RAM) $7BC1                                       asm:Link_BeHarmed_Return
 * Shared exit: the RTS of Link_BeHarmed, also used by Boomerang_CheckMonsterCollision.
 */
void Link_BeHarmed_Return(void)
{
}

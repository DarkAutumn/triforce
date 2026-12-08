/* bank1/weapon-damage-death.c: src/bank1/weapon-damage-death.asm as pseudo-C (code bank 1, run from RAM).
 *
 * A weapon of Link's touching a monster: the boomerang's stun, the invincibility mask, the Gohma, Zol/Vire
 * and Darknut special cases, the HP subtraction, the monster's death and the kill counters. HP is ObjHP (HP
 * x $10); every weapon's damage is a multiple of $10 (the boomerang's is 0).
 */
#include "../zelda.h"

/* Scratch bytes: the collision routines pass everything through them. */
#define WeaponIndex     Tmp[0x00]
#define PointX          Tmp[0x04]    /* the weapon's hit point; the monster's middle is in [02],[03] */
#define PointY          Tmp[0x05]
#define Collided        Tmp[0x06]
#define DamagePoints    Tmp[0x07]
#define DamageType      Tmp[0x09]
#define ThresholdX      Tmp[0x0D]
#define ThresholdY      Tmp[0x0E]

/* The boomerang's hit point (from its top left corner) and box. */
#define BoomerangHitDX           4
#define BoomerangHitDY           8
#define BoomerangHitDistance     0x0A
#define BoomerangState_FoodBit   0x80    /* the slot holds food: never collides */
#define BoomerangState_ReturningFast 0x50
#define BoomerangStunTime        0x10    /* ObjStunTimer, in 10-frame units */

#define Tune0_MonsterHarmed      0x02    /* Tune0Request */
#define HelpDropKills            0x0A    /* HelpDropCount stops here: the forced drop is due */

/* ------------------------------------------------------------------------------------------------
 * Boomerang_CheckMonsterCollision  bank 1 (RAM) $7BC2                  asm:Boomerang_CheckMonsterCollision
 * Tests Link's boomerang (not food) in slot Y against the monster in slot X; a hit stuns the monster.
 *
 * Box: the boomerang's point (X+4, Y+8) nearer than BoomerangHitDistance to the monster's middle on both
 * axes. Food never collides (the branch goes to Link_BeHarmed_Return, another RTS).
 */
void Boomerang_CheckMonsterCollision(u8 monster_index /*X*/, u8 weapon_index /*Y*/)
{
    if (ObjState[weapon_index] & BoomerangState_FoodBit)
        return;                                 /* inlined here: asm:Link_BeHarmed_Return */
    WeaponIndex = weapon_index;
    DamageType = DamageType_Boomerang;
    ThresholdX = BoomerangHitDistance;
    ThresholdY = BoomerangHitDistance;
    PointX = ObjX[weapon_index] + BoomerangHitDX;
    Collision_CheckWeaponPointVsMonster(ObjY[weapon_index] + BoomerangHitDY, monster_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Collision_CheckWeaponPointVsMonster  bank 1 (RAM) $7BE2          asm:Collision_CheckWeaponPointVsMonster
 * Tests a weapon point against a monster and, on overlap, applies the hit (stun, damage or parry).
 *
 * An inactive weapon slot (state 0) never hits. Collided = 1 on overlap, also when the hit is parried or the
 * monster is immune. The boomerang turns back on any overlap; a monster not immune to it is stunned and
 * takes 0 damage. Returns the weapon's slot (Y).
 */
u8 Collision_CheckWeaponPointVsMonster(u8 point_y /*A*/, u8 monster_index /*X*/)  /* returns Y */
{
    PointY = point_y;
    Collided = false;
    u8 weapon_index = WeaponIndex;
    if (ObjState[weapon_index] == 0)
        return weapon_index;
    if (!Collision_TestPointsWithThresholds(&weapon_index))
        return weapon_index;

    if (weapon_index == Boomerang_Id) {
        if (ObjInvincibilityMask[monster_index] & DamageType)
            Damage_PlayParryTune();
        ObjState[weapon_index] = BoomerangState_ReturningFast;
        if (ObjInvincibilityMask[monster_index] & DamageType)
            return weapon_index;
        DamagePoints = 0;
        ObjStunTimer[monster_index] = BoomerangStunTime;
    }
    Damage_HandleWeaponHit(monster_index, weapon_index);     /* falls in */
    return weapon_index;
}

/* ------------------------------------------------------------------------------------------------
 * Damage_HandleWeaponHit  bank 1 (RAM) $7C16                                  asm:Damage_HandleWeaponHit
 * Applies a weapon hit to a monster: immunity mask, Gohma, Zol/Vire turning, Darknut parry, then damage.
 *
 * Gohma has its own handler (only an arrow in the open eye hurts it). A Zol or Vire hit by anything but the
 * boomerang takes the weapon's direction (the Zol's split reads it). A Darknut blocks a hit when its
 * direction and the weapon's together are exactly up + down or left + right: from the front.
 */
void Damage_HandleWeaponHit(u8 monster_index /*X*/, u8 weapon_index /*Y*/)
{
    if (ObjInvincibilityMask[monster_index] & DamageType) {
        Damage_PlayParryTuneUnlessBombOrFire();
        return;
    }

    u8 type = ObjType[monster_index];
    if (type == BlueGohma || type == RedGohma) {
        Gohma_HandleWeaponCollision(monster_index, weapon_index);
        return;
    }
    if (type == Zol || type == Vire) {
        if (weapon_index != Boomerang_Id)
            ObjDir[monster_index] = ObjDir[weapon_index];
    } else if (type == RedDarknut || type == BlueDarknut) {
        u8 both_dirs = ObjDir[weapon_index] | ObjDir[monster_index];
        if (both_dirs == Dir_Vertical || both_dirs == Dir_Horizontal) {
            Damage_PlayParryTuneUnlessBombOrFire();
            return;
        }
    }
    Damage_DealToMonster(monster_index);        /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Damage_DealToMonster  bank 1 (RAM) $7C54                                      asm:Damage_DealToMonster
 * Subtracts the damage points in [07] from the monster's HP and starts its death when none is left.
 *
 * Dies when HP < damage (HP is left as it was) or HP - damage = 0: damage 0 kills a monster whose HP is 0.
 * No immunity test: callers that jump in directly bypass the invincibility mask.
 */
void Damage_DealToMonster(u8 monster_index /*X*/)
{
    Tune0Request = Tune0_MonsterHarmed;
    if (ObjHP[monster_index] < DamagePoints) {
        Damage_KillMonster(monster_index);
        return;
    }
    ObjHP[monster_index] -= DamagePoints;
    if (ObjHP[monster_index] == 0)
        Damage_KillMonster(monster_index);
}

/* ------------------------------------------------------------------------------------------------
 * Collision_CheckWeaponPointVsMonster_Return  bank 1 (RAM) $7C68
 *                                                            asm:Collision_CheckWeaponPointVsMonster_Return
 * Shared exit of the weapon collision routines in this file.
 */
void Collision_CheckWeaponPointVsMonster_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Damage_PlayParryTuneUnlessBombOrFire  bank 1 (RAM) $7C69        asm:Damage_PlayParryTuneUnlessBombOrFire
 * Plays the parry tune for a hit that did no damage, unless the damage type in [09] is bomb or fire.
 */
void Damage_PlayParryTuneUnlessBombOrFire(void)
{
    if (DamageType == DamageType_Fire || DamageType == DamageType_Bomb)
        return;
    Damage_PlayParryTune();
}

/* ------------------------------------------------------------------------------------------------
 * Damage_KillMonster  bank 1 (RAM) $7C76                                          asm:Damage_KillMonster
 * Counts a kill in the drop counters and puts the monster into the dying metastate.
 *
 * WorldKillCount has no cap. HelpDropCount counts up to HelpDropKills; the kill that makes it so sets
 * IsHelpDropBomb when it was a bomb's (the forced drop is then a bomb instead of 5 rupees).
 */
void Damage_KillMonster(u8 monster_index /*X*/)
{
    WorldKillCount++;
    if (HelpDropCount < HelpDropKills) {
        HelpDropCount++;
        if (HelpDropCount == HelpDropKills && DamageType == DamageType_Bomb)
            IsHelpDropBomb++;
    }

    DeadDummy_StartDeathSparkle(monster_index);  /* death tune; ObjMetastate = $10 */
    ObjStunTimer[monster_index] = 0;
    Shove_ResetAndClearInvincibility(0, monster_index);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Shove_ResetAndClearInvincibility  bank 1 (RAM) $7C96                asm:Shove_ResetAndClearInvincibility
 * Clears the slot's knockback direction, knockback distance and invincibility timer.
 *
 * zero = 0 from every caller: it is stored in all three.
 */
void Shove_ResetAndClearInvincibility(u8 zero /*A*/, u8 obj_index /*X*/)
{
    Shove_SetDirAndDistance(zero, obj_index);
    ObjInvincibilityTimer[obj_index] = zero;
}

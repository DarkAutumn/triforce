/* bank1/object-overlap-test.c: src/bank1/object-overlap-test.asm as pseudo-C (code bank 1, run from RAM).
 *
 * The hit point of a thin weapon (sword, rod, arrow, sword shot, magic shot) and the box test between two
 * points that every collision check uses: closer than a threshold on both axes, bounds exclusive. Each
 * distance is the absolute value of an 8-bit difference, so a true distance over $80 reads as 256 minus it.
 */
#include "../zelda.h"

/* Scratch bytes: the collision routines pass everything through them. */
#define WeaponIndex     Tmp[0x00]    /* the weapon's object slot */
#define Point1X         Tmp[0x02]    /* point 1: the monster's middle (Obj_GetMiddle) */
#define Point1Y         Tmp[0x03]
#define Point2X         Tmp[0x04]    /* point 2: the weapon's hit point */
#define Point2Y         Tmp[0x05]
#define Collided        Tmp[0x06]    /* 1 when the points are close enough */
#define DamagePoints    Tmp[0x07]
#define DistanceX       Tmp[0x0A]
#define DistanceY       Tmp[0x0B]
#define ThresholdX      Tmp[0x0D]
#define ThresholdY      Tmp[0x0E]

/* The hit point of a thin weapon, from its top left corner: 8 pixels along Link's facing axis, 6 across. */
#define ThinWeaponHitAlong   8
#define ThinWeaponHitAcross  6
#define SignBit              0x80    /* the sign of a byte taken as signed (the N flag) */

/* ------------------------------------------------------------------------------------------------
 * Collision_CheckThinWeaponVsMonster  bank 1 (RAM) $7DCB                asm:Collision_CheckThinWeaponVsMonster
 * Tests a thin weapon against a monster using one threshold for both axes.
 *
 * WeaponIndex = the weapon's slot; Point1 = the monster's middle; ThresholdX = the threshold. Returns the
 * weapon's slot (Y).
 */
u8 Collision_CheckThinWeaponVsMonster(u8 damage_points /*A*/, u8 monster_index /*X*/)  /* returns Y */
{
    DamagePoints = damage_points;
    ThresholdY = ThresholdX;
    return Collision_CheckThinWeaponVsMonster_Thresholds(monster_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Collision_CheckThinWeaponVsMonster_Thresholds  bank 1 (RAM) $7DD1
 *                                                         asm:Collision_CheckThinWeaponVsMonster_Thresholds
 * Sets the hit point of a thin weapon from Link's facing direction, then tests it against a monster.
 *
 * Quirk kept: the axis is Link's facing (ObjDir of slot 0), not the weapon's own, so an arrow or shot in
 * flight moves its hit point by 2 pixels on each axis when Link turns to the other axis.
 */
u8 Collision_CheckThinWeaponVsMonster_Thresholds(u8 monster_index /*X*/)  /* returns Y */
{
    u8 weapon_index = WeaponIndex;
    u8 point_y;
    if (ObjDir[Link_Id] & Dir_Vertical) {
        Point2X = ObjX[weapon_index] + ThinWeaponHitAcross;
        point_y = ObjY[weapon_index] + ThinWeaponHitAlong;
    } else {
        Point2X = ObjX[weapon_index] + ThinWeaponHitAlong;
        point_y = ObjY[weapon_index] + ThinWeaponHitAcross;
    }
    /* The point's Y goes to Point2Y in the routine jumped to. */
    return Collision_CheckWeaponPointVsMonster(point_y, monster_index);
}

/* ------------------------------------------------------------------------------------------------
 * Collision_TestPoints  bank 1 (RAM) $7DFB                                    asm:Collision_TestPoints
 * Tests whether two points are closer than A pixels on both axes.
 *
 * Returns true when they collide (A = Collided = 1, Z clear); *weapon_index = WeaponIndex (Y).
 */
bool Collision_TestPoints(u8 threshold /*A*/, u8 *weapon_index /*Y*/)  /* returns !Z */
{
    ThresholdX = threshold;
    ThresholdY = threshold;
    return Collision_TestPointsWithThresholds(weapon_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Collision_TestPointsWithThresholds  bank 1 (RAM) $7DFF            asm:Collision_TestPointsWithThresholds
 * Tests whether two points are closer than [0D] pixels horizontally and [0E] pixels vertically.
 *
 * Returns true when they collide (Collided = 1). DistanceY is written only when the horizontal test passed.
 */
bool Collision_TestPointsWithThresholds(u8 *weapon_index /*Y*/)  /* returns !Z */
{
    Collided = false;
    *weapon_index = WeaponIndex;

    u8 dx = Point1X - Point2X;
    DistanceX = Math_Abs(dx, dx & SignBit);
    if (DistanceX >= ThresholdX)
        return Collided;

    u8 dy = Point1Y - Point2Y;
    DistanceY = Math_Abs(dy, dy & SignBit);
    if (DistanceY >= ThresholdY)
        return Collided;

    Collided = true;
    return Collided;
}

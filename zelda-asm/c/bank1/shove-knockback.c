/* bank1/shove-knockback.c: asm/bank1/shove-knockback.asm as pseudo-C (code bank 1, run from
 * RAM).
 *
 * Shove_Begin starts a knockback: Link hit by a monster, shot or fire is pushed away from it; a monster hit
 * by one of Link's weapons is pushed the way the weapon faces. Shove_Update (bank 7) does the moving. Bank 1's
 * copy of the bank switch, Mmc1_SwitchBank_Bank1, is not translated: bank calls are plain calls here.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define WeaponIndex     Tmp[0x00]    /* 0 when Link is the one hit, else the weapon that hit the monster */
#define AttackerCoord   Tmp[0x04]    /* the chosen axis's coordinate of slot X */
#define OtherCoord      Tmp[0x05]    /*   and of slot WeaponIndex */
#define ShoveDir        Tmp[0x08]
#define DamageType      Tmp[0x09]
#define DistanceY       Tmp[0x0B]    /* left by Collision_TestPointsWithThresholds */
#define GohmaPart       Tmp[0x0F]    /* Gohma_CheckCollisions' part counter, 5 down to 1 */

#define ShoveDir_NotStarted     0x80    /* cleared by Shove_Update when it starts */
#define ShoveDir_NoTurnMark     0x40    /* added for ObjAttr_NoTurnAround; nothing reads it */
#define ObjAttr_NoTurnAround    0x80    /* does not turn around after hitting Link */
#define SidewaysDistance        4       /* on the grid, an attacker nearer than this in height pushes sideways */
#define LinkInvincibleTime      0x18    /* ObjInvincibilityTimer drops every second frame: about 48 frames */
#define LinkShoveDistance       0x20
#define MonsterInvincibleTime   0x10    /* about 32 frames */
#define MonsterShoveDistance    0x40
#define GohmaShovablePart1      3       /* the parts at Gohma's ObjX and ObjX - 8 */
#define GohmaShovablePart2      4
#define GohmaEye_Open           3       /* Gohma_ObjEyeState: fully open */


/* ------------------------------------------------------------------------------------------------
 * Shove_Begin  bank 1 (RAM) $7E26                                                        asm:Shove_Begin
 * Starts a knockback: sets the shove direction, distance and invincibility timer of the object hit.
 *
 * attacker_index: the attacker when Link is hit (WeaponIndex = 0), the monster hit when a weapon hit it
 * (WeaponIndex = the weapon); slots Sword_Id and up are Link's own fires burning Link, with no mask and no
 * direction. Nothing happens while the object hit is still invincible, or when the monster's mask holds
 * the damage type. Link is pushed away along one axis: between grid points the axis he faces; on a grid
 * point sideways when the attacker is less than SidewaysDistance away in height, else up or down. Every
 * attacker but a Vire or one with ObjAttr_NoTurnAround then turns around. Gohma is shoved only when hit on
 * its two middle parts with the eye open. Leaves AttackerCoord, OtherCoord and ShoveDir.
 */
void Shove_Begin(u8 attacker_index /*X*/)
{
    u8 other_index = WeaponIndex;
    bool has_mask = attacker_index < Sword_Id;
    if (has_mask && (ObjInvincibilityMask[attacker_index] & DamageType))
        return;

    /* The direction from the attacker toward the other object: up (or left), turned down (or right)
     * when the attacker is above (or left of) it. Used only when Link is the one hit. */
    ShoveDir = Dir_Up;
    AttackerCoord = ObjY[attacker_index];
    OtherCoord = ObjY[other_index];
    bool horizontal;
    if (other_index == Link_Id && ObjGridOffset[Link_Id] != 0)
        horizontal = (ObjDir[Link_Id] & Dir_Horizontal) != 0;
    else
        horizontal = DistanceY < SidewaysDistance;
    if (horizontal) {
        ShoveDir = Dir_Left;
        AttackerCoord = ObjX[attacker_index];
        OtherCoord = ObjX[other_index];
    }
    if (AttackerCoord < OtherCoord)
        ShoveDir >>= 1;                     /* up -> down, left -> right */

    if (other_index == Link_Id) {
        if (ObjInvincibilityTimer[Link_Id] != 0)
            return;
        ObjShoveDir[Link_Id] = ShoveDir | ShoveDir_NotStarted;
        ObjInvincibilityTimer[Link_Id] = LinkInvincibleTime;
        ObjShoveDistance[Link_Id] = LinkShoveDistance;

        if (!has_mask)
            return;                         /* Link's own fire: no direction to reverse */
        if (ObjAttr[attacker_index] & ObjAttr_NoTurnAround)
            return;
        if (ObjType[attacker_index] == Vire)
            return;
        u8 dir_index;
        ObjDir[attacker_index] = Dir_GetOpposite(ObjDir[attacker_index], &dir_index);
        return;
    }

    /* A weapon hit the monster: pushed the way the weapon faces. */
    ShoveDir = ObjDir[other_index];
    if (ObjAttr[attacker_index] & ObjAttr_NoTurnAround)
        ShoveDir |= ShoveDir_NoTurnMark;
    if (ObjInvincibilityTimer[attacker_index] != 0)
        return;
    u8 type = ObjType[attacker_index];
    if (type == BlueGohma || type == RedGohma) {
        if (GohmaPart != GohmaShovablePart1 && GohmaPart != GohmaShovablePart2)
            return;
        if (Gohma_ObjEyeState[attacker_index] != GohmaEye_Open)
            return;
    }
    ObjShoveDir[attacker_index] = ShoveDir | ShoveDir_NotStarted;
    ObjShoveDistance[attacker_index] = MonsterShoveDistance;
    ObjInvincibilityTimer[attacker_index] = MonsterInvincibleTime;
}

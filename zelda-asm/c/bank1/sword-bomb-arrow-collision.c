/* bank1/sword-bomb-arrow-collision.c: src/bank1/sword-bomb-arrow-collision.asm as pseudo-C (code bank 1, run
 * from RAM).
 *
 * The per-weapon entries of the monster-vs-weapon test: sword shot and magic shot, bomb blast and fire,
 * sword, rod, arrow. Each sets the damage type, damage points and hit box; then the Pols Voice arrow kill,
 * the Darknut parry and the knockback.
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

/* Weapon states. */
#define SwordShotState_SpreadingBit 0x01  /* a sword shot spreading out: it hits nothing */
#define SwordShotState_MagicBit     0x80  /* the slot holds a magic shot */
#define BombState_FirstFire         0x20  /* $20 and up: the slot holds a fire */
#define SwordState_Extended         0x02  /* the only sword state that hits */
#define ArrowState_Spark            0x20  /* $20-$2F: the arrow is a spark */
#define ArrowState_FirstRod         0x30  /* $30 and up: slot $12 holds the rod */
#define SparkAnimTime               3

/* Damage points (HP x $10) and boxes (distance under this on both axes, or across x along Link's axis). */
#define MagicShotDamage      0x20
#define MagicSwordDamage     0x40
#define WhiteSwordDamage     0x20
#define WoodenSwordDamage    0x10
#define FireDamage           0x10
#define BombDamage           0x40
#define RodDamage            0x20
#define WoodenArrowDamage    0x20       /* the silver arrow does twice this */
#define ShotHitDistance      0x0C
#define FireHitDistance      0x0E
#define BombHitDistance      0x18
#define ArrowHitDistance     0x0B
#define StabHitAcross        0x0C
#define StabHitAlong         0x10

#define Sword_White   2                 /* InvSword */
#define Sword_Magic   3
#define Arrow_Wooden  1                 /* InvArrow */
#define PolsVoice     0x16
#define Tune0_Parry   0x01              /* Tune0Request */

/* ------------------------------------------------------------------------------------------------
 * SwordShot_CheckMonsterCollision  bank 1 (RAM) $7C9D                  asm:SwordShot_CheckMonsterCollision
 * Tests Link's sword shot or magic shot (slot Y = $0E) against the monster in slot X.
 *
 * Sword shot: damage type sword, damage by the sword held. Magic shot: MagicShotDamage. On any overlap,
 * damage or not, the shot ends (SwordShot_HandleBlocked): a sword shot spreads; a magic shot is removed or,
 * with the book, turns into a fire. Quirk kept: that fire's placement (Link_PlaceWeaponAhead) leaves [02]
 * = $F0, so this monster's remaining weapon tests this frame are made against X = $F0 and mostly miss.
 * Returns the monster's slot (X), kept on the stack across SwordShot_HandleBlocked.
 */
u8 SwordShot_CheckMonsterCollision(u8 monster_index /*X*/, u8 weapon_index /*Y*/)  /* returns X */
{
    WeaponIndex = weapon_index;
    DamageType = DamageType_MagicShot;
    if (ObjState[weapon_index] & SwordShotState_SpreadingBit)
        return monster_index;
    ThresholdX = ShotHitDistance;

    u8 damage;
    if (ObjState[weapon_index] & SwordShotState_MagicBit) {
        damage = MagicShotDamage;
    } else {
        DamageType = DamageType_Sword;
        damage = InvSword == Sword_Magic ? MagicSwordDamage
               : InvSword == Sword_White ? WhiteSwordDamage
               : WoodenSwordDamage;
    }
    Collision_CheckShotVsMonster(damage, monster_index);
    if (Collided)
        SwordShot_HandleBlocked(SwordShot_Id);
    return monster_index;
}

/* ------------------------------------------------------------------------------------------------
 * Bomb_CheckBombOrFireVsMonster  bank 1 (RAM) $7CDC                      asm:Bomb_CheckBombOrFireVsMonster
 * Tests a detonating bomb or a fire in slot Y ($10 or $11) against the monster in slot X.
 *
 * A fire hits in every state; a bomb only in its blast. The point tested is the weapon's middle. After the
 * hit the monster is knocked back unless its mask holds the damage type (a Darknut that blocked the hit is
 * still knocked back).
 */
void Bomb_CheckBombOrFireVsMonster(u8 monster_index /*X*/, u8 weapon_index /*Y*/)
{
    WeaponIndex = weapon_index;
    DamageType = DamageType_Fire;
    DamagePoints = FireDamage;
    ThresholdX = FireHitDistance;

    u8 state = ObjState[weapon_index];
    if (state < BombState_FirstFire) {
        if (state != BombState_Blast)
            return;
        DamageType = DamageType_Bomb;
        DamagePoints = BombDamage;
        ThresholdX = BombHitDistance;
    }

    PointX = ObjX[weapon_index] + ObjHalfSize;
    PointY = ObjY[weapon_index] + ObjHalfSize;
    if (!Collision_TestPoints(ThresholdX, &weapon_index))
        return;
    Damage_HandleWeaponHit(monster_index, weapon_index);

    if (!(ObjInvincibilityMask[monster_index] & DamageType))
        Shove_Begin(monster_index);
}

/* ------------------------------------------------------------------------------------------------
 * Bomb_CheckBombOrFireVsMonster_Return  bank 1 (RAM) $7D25        asm:Bomb_CheckBombOrFireVsMonster_Return
 * Shared exit of the bomb/fire, sword and stabbing tests.
 */
void Bomb_CheckBombOrFireVsMonster_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Sword_CheckMonsterCollision  bank 1 (RAM) $7D29                          asm:Sword_CheckMonsterCollision
 * Tests Link's sword (slot Y = $0D) against the monster in slot X.
 *
 * The sword hits only fully extended; damage by the sword held (Sword_DamagePoints).
 */
void Sword_CheckMonsterCollision(u8 monster_index /*X*/, u8 weapon_index /*Y*/)
{
    WeaponIndex = weapon_index;
    DamageType = DamageType_Sword;
    if (ObjState[weapon_index] != SwordState_Extended)
        return;
    Collision_CheckStabVsMonster(Sword_DamagePoints[InvSword - 1], monster_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Collision_CheckStabVsMonster  bank 1 (RAM) $7D3C                        asm:Collision_CheckStabVsMonster
 * Tests a sword or rod swing against a monster with a box that is longer along Link's facing axis.
 *
 * On overlap: Damage_ParryOrShove (the hit itself is applied in Collision_CheckWeaponPointVsMonster).
 */
void Collision_CheckStabVsMonster(u8 damage_points /*A*/, u8 monster_index /*X*/)
{
    DamagePoints = damage_points;
    if (ObjDir[Link_Id] & Dir_Vertical) {
        ThresholdX = StabHitAcross;
        ThresholdY = StabHitAlong;
    } else {
        ThresholdX = StabHitAlong;
        ThresholdY = StabHitAcross;
    }
    u8 weapon_index = Collision_CheckThinWeaponVsMonster_Thresholds(monster_index);
    if (!Collided)
        return;
    Damage_ParryOrShove(monster_index, weapon_index);
}

/* ------------------------------------------------------------------------------------------------
 * Arrow_CheckArrowOrRodVsMonster  bank 1 (RAM) $7D5F                    asm:Arrow_CheckArrowOrRodVsMonster
 * Tests the rod swing or the flying arrow in slot Y = $12 against the monster in slot X.
 *
 * The rod (state ArrowState_FirstRod and up) is tested like the sword, with damage type sword, in every
 * state of the swing. An arrow in flight: wooden or silver damage; a spark does not hit.
 */
void Arrow_CheckArrowOrRodVsMonster(u8 monster_index /*X*/, u8 weapon_index /*Y*/)
{
    WeaponIndex = weapon_index;
    u8 state = ObjState[weapon_index];
    if (state >= ArrowState_FirstRod) {
        DamageType = DamageType_Sword;
        Collision_CheckStabVsMonster(RodDamage, monster_index);
        return;
    }
    if (state >= ArrowState_Spark)
        return;

    DamageType = DamageType_Arrow;
    u8 damage = WoodenArrowDamage;
    if (InvArrow != Arrow_Wooden)
        damage *= 2;
    ThresholdX = ArrowHitDistance;
    Collision_CheckShotVsMonster(damage, monster_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Collision_CheckShotVsMonster  bank 1 (RAM) $7D86                        asm:Collision_CheckShotVsMonster
 * Tests an arrow, sword shot or magic shot against a monster; handles Pols Voice and the arrow's spark.
 *
 * Slot $12 here is always an arrow. An arrow on a Pols Voice kills it outright (HP 0, then the damage
 * again, past the invincibility mask) and flies on: no spark, no knockback. On any other monster the arrow
 * becomes a spark, immune monster or not.
 */
void Collision_CheckShotVsMonster(u8 damage_points /*A*/, u8 monster_index /*X*/)
{
    u8 weapon_index = Collision_CheckThinWeaponVsMonster(damage_points, monster_index);
    if (!Collided)
        return;

    if (weapon_index == Arrow_Id) {
        if (ObjType[monster_index] == PolsVoice) {
            ObjHP[monster_index] = 0;
            Damage_DealToMonster(monster_index);
            return;
        }
        ObjState[weapon_index] = ArrowState_Spark;
        ObjAnimCounter[weapon_index] = SparkAnimTime;
    }
    Damage_ParryOrShove(monster_index, weapon_index);       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Damage_ParryOrShove  bank 1 (RAM) $7DAA                                          asm:Damage_ParryOrShove
 * Knocks the monster in slot X back in the weapon's direction, or plays the parry tune for a Darknut.
 *
 * A Darknut whose direction and the weapon's together are exactly up + down or left + right parries.
 * Shove_Begin itself does nothing when the mask holds the damage type or the invincibility timer runs.
 */
void Damage_ParryOrShove(u8 monster_index /*X*/, u8 weapon_index /*Y*/)
{
    u8 type = ObjType[monster_index];
    if (type == RedDarknut || type == BlueDarknut) {
        u8 both_dirs = ObjDir[weapon_index] | ObjDir[monster_index];
        if (both_dirs == Dir_Vertical || both_dirs == Dir_Horizontal) {
            Damage_PlayParryTune();
            return;
        }
    }
    Shove_Begin(monster_index);
}

/* ------------------------------------------------------------------------------------------------
 * Damage_PlayParryTune  bank 1 (RAM) $7DC5                                        asm:Damage_PlayParryTune
 * Requests the parry tune (Tune0Request := 1).
 */
void Damage_PlayParryTune(void)
{
    Tune0Request = Tune0_Parry;
}

/* ------------------------------------------------------------------------------------------------
 * Collision_CheckShotVsMonster_Return  bank 1 (RAM) $7DCA          asm:Collision_CheckShotVsMonster_Return
 * Shared exit of the arrow and shot tests.
 */
void Collision_CheckShotVsMonster_Return(void)
{
}

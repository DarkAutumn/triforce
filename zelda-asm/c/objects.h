/* objects.h: object slots, object types and the object states shared by several files.
 * Types are named after enemies.md; a value only one file uses is defined in that file. */
#ifndef ZELDA_OBJECTS_H
#define ZELDA_OBJECTS_H

/* ---- Object slots (the index of every Obj... array) ---- */
#define Link_Id            0x00
#define Person_Id          0x01    /* a cave or dungeon person is always in slot 1 */
#define FirstMonster_Id    0x01
#define LastMonster_Id     0x0B
#define Sword_Id           0x0D
#define SwordShot_Id       0x0E    /* the sword shot or the magic shot */
#define Boomerang_Id       0x0F    /* Link's boomerang, or the food */
#define FirstBomb_Id       0x10    /* $10-$11: bombs or fires */
#define Arrow_Id           0x12    /* the arrow or the rod */

#define ObjHalfSize        8       /* an object is 16 pixels square: its middle is 8 pixels in */

/* ---- Object types (ObjType) ---- */
#define BlueLynel          0x01
#define RedLynel           0x02
#define BlueGoriya         0x05
#define RedGoriya          0x06
#define RedDarknut         0x0B
#define BlueDarknut        0x0C
#define Vire               0x12
#define Zol                0x13
#define LikeLike           0x17
#define Armos              0x1E
#define Wallmaster         0x27
#define Whirlwind          0x2E
#define BlueGohma          0x33
#define RedGohma           0x34
#define GrumbleGoriya      0x36    /* the hungry Goriya of a dungeon */
#define FirstDungeonPerson 0x4B    /* $4B-$52: old men and women of the dungeons */
#define LastDungeonPerson  0x52
#define FlyingRock         0x53    /* the Octorok's rock; the first of the monster shots, which are counted */
#define Fireball           0x55    /* Aquamentus's; parried by the magic shield */
#define AimedFireball      0x56    /* the statues' and bosses' fireball; never parried */
#define MonsterShot5A      0x5A    /* never parried */
#define MonsterArrow       0x5B
#define MonsterBoomerang   0x5C

/* ---- Object states (ObjState), by kind of object ---- */
/* Link: the high nibble says what he is doing. $10 and $20 start the two item-use sequences ($10 -> $11 -> $31
 * and $20 -> $21 -> $31, "the sword or an item is in use"); $31 is the last step. */
#define LinkState_StepMask   0xF0
#define LinkState_UsingItem  0x10
#define LinkState_UsingItem2 0x20
#define LinkState_Halted     0x40    /* exactly $40: no touch harms him */
/* A monster shot (and the monster boomerang) on its way. */
#define ShotState_Flying     0x10

/* ---- Metastates (ObjMetastate) ---- */
#define Metastate_Normal     0x00    /* 1-4 spawn cloud, $10-$14 dying; the object's own update runs only at 0 */

/* ---- Attributes (ObjAttr, from Obj_TypeAttributes) ---- */
#define ObjAttr_Untouchable  0x20    /* Link's weapons cannot touch it */
#define ObjAttr_HalfWidthHit 0x40    /* half width for collisions */

/* ---- Damage types (ObjInvincibilityMask bits; [09] in the collision routines) ---- */
#define DamageType_Sword     0x01    /* also the rod and the sword shot */
#define DamageType_Boomerang 0x02
#define DamageType_Arrow     0x04
#define DamageType_Bomb      0x08
#define DamageType_MagicShot 0x10
#define DamageType_Fire      0x20

#endif

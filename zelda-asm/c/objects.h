/* objects.h: object slots, object types and the object states shared by several files.
 * Types are named after enemies.md; a value only one file uses is defined in that file. */
#ifndef ZELDA_OBJECTS_H
#define ZELDA_OBJECTS_H

/* ---- Object slots (the index of every Obj... array) ---- */
#define Link_Id            0x00
#define Person_Id          0x01    /* a cave or dungeon person is always in slot 1 */
#define FirstMonster_Id    0x01
#define LastMonster_Id     0x0B
#define Sword_Id           0x0D    /* Link's sword swing */
#define Boomerang_Id       0x0F    /* the boomerang, or the food put down */
#define Arrow_Id           0x12    /* the arrow, or the rod swing */

/* ---- Object types (ObjType) ---- */
#define BlueLynel          0x01
#define RedLynel           0x02
#define BlueGoriya         0x05
#define RedGoriya          0x06
#define Armos              0x1E
#define GrumbleGoriya      0x36    /* the hungry Goriya of a dungeon */
#define FirstDungeonPerson 0x4B    /* $4B-$52: old men and women of the dungeons */
#define LastDungeonPerson  0x52
#define FlyingRock         0x53    /* the Octorok's rock; the first of the monster shots, which are counted */
#define MonsterBoomerang   0x5C

/* ---- Object states (ObjState), by kind of object ---- */
/* Link: the high nibble says what he is doing. $10 and $20 start the two item-use sequences ($10 -> $11 -> $31
 * and $20 -> $21 -> $31, "the sword or an item is in use"); $31 is the last step. */
#define LinkState_StepMask   0xF0
#define LinkState_UsingItem  0x10
#define LinkState_UsingItem2 0x20
/* A monster shot (and the monster boomerang) on its way. */
#define ShotState_Flying     0x10

/* ---- Metastates (ObjMetastate) ---- */
#define Metastate_Normal     0x00    /* 1-4 spawn cloud, $10-$14 dying; the object's own update runs only at 0 */

#endif

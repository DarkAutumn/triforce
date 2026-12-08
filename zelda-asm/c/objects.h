/* objects.h: object slots, object types and the object states shared by several files.
 * Types are named after enemies.md; a value only one file uses is defined in that file. */
#ifndef ZELDA_OBJECTS_H
#define ZELDA_OBJECTS_H

/* ---- Object slots (the index of every Obj... array) ---- */
#define Link_Id            0x00
#define Person_Id          0x01    /* a cave or dungeon person is always in slot 1 */
#define FirstMonster_Id    0x01
#define MoldormHeadA_Id    0x05    /* the head of the Moldorm worm in slots 1-5 */
#define MoldormHeadB_Id    0x0A    /* the head of the Moldorm worm in slots 6-$0A */
#define LastMonster_Id     0x0B
<<<<<<< HEAD
#define Sword_Id           0x0D    /* Link's weapon slots: the sword */
#define FirstBomb_Id       0x10    /* $10-$11: bombs or fires */
#define Arrow_Id           0x12    /* the arrow or the rod */
#define RoomItem_Id        0x13    /* the room's item; also the item Link holds up */
=======
#define Sword_Id           0x0D    /* Link's sword swing */
#define Boomerang_Id       0x0F    /* the boomerang, or the food put down */
#define Arrow_Id           0x12    /* the arrow, or the rod swing */
>>>>>>> main

/* ---- Object types (ObjType) ---- */
#define BlueLynel          0x01
#define RedLynel           0x02
#define BlueMoblin         0x03
#define RedMoblin          0x04
#define BlueGoriya         0x05
#define RedGoriya          0x06
#define RedOctorok         0x07
#define RedFastOctorok     0x08
#define BlueOctorok        0x09
#define BlueFastOctorok    0x0A
#define RedDarknut         0x0B
#define BlueDarknut        0x0C
#define BlueTektite        0x0D
#define RedTektite         0x0E
#define BlueLeever         0x0F
#define RedLeever          0x10
#define Zora               0x11
#define Zol                0x13
#define ChildGel           0x14    /* a Gel split from a Zol */
#define Gel                0x15
#define SmallDigdogger     0x18    /* a child of the split; the only Digdogger a weapon can hurt */
#define RedKeese           0x1C
#define Armos              0x1E
#define BoulderSpawner     0x1F
#define Boulder            0x20
#define Ghini              0x21
#define FlyingGhini        0x22    /* from a gravestone; dies only with a Ghini */
#define PatraChild1        0x25    /* the children of Patra1 */
#define PatraChild2        0x26    /* the children of Patra2 */
#define GrumbleGoriya      0x36    /* the hungry Goriya of a dungeon */
#define Zelda              0x37
#define Digdogger          0x38    /* the big Digdogger that splits into 3 */
#define DigdoggerOneChild  0x39    /* the big Digdogger that splits into 1; its init makes it a Digdogger */
#define Manhandla          0x3C    /* all five segments: hands in slots 1-4, the base in slot 5 */
#define GuardFire          0x3F    /* the fires around Zelda */
#define StandingFire       0x40    /* the fire of a cave and of the dungeon rooms with fires */
#define Moldorm            0x41    /* every segment of both worms */
#define Patra1             0x47
#define Patra2             0x48
#define FirstDungeonPerson 0x4B    /* $4B-$52: old men and women of the dungeons */
#define LastDungeonPerson  0x52
#define FlyingRock         0x53    /* the Octorok's rock; the first of the monster shots, which are counted */
#define Fireball           0x55    /* the magic shield blocks it (Aquamentus, Zora, statues) */
#define BossFireball       0x56    /* no shield blocks it (Ganon, Gleeok, Gohma, Manhandla) */
#define MonsterSwordShot   0x57    /* the Lynel's */
#define MonsterMagicShot   0x58    /* the Blue Wizzrobe's */
#define MonsterMagicShot2  0x59    /* the Red Wizzrobe's */
#define MonsterArrow       0x5B    /* the Moblin's */
#define MonsterBoomerang   0x5C
#define DeadDummy          0x5D    /* a dying object that counts no kill and drops nothing */
#define Rock               0x62    /* the overworld rock Link pushes with the bracelet */
#define Gravestone         0x65

/* ---- Object states (ObjState), by kind of object ---- */
/* Link: the high nibble says what he is doing. $10 and $20 start the two item-use sequences ($10 -> $11 -> $31
 * and $20 -> $21 -> $31, "the sword or an item is in use"); $31 is the last step. */
#define LinkState_StepMask   0xF0
#define LinkState_UsingItem  0x10
#define LinkState_UsingItem2 0x20
#define LinkState_Halted     0x40    /* stands still, no input (Ganon's opening scene, a raft ride ...) */
#define LinkState_Impossible 0xFF    /* tested by the monsters' AI, but no code gives Link this state */
/* Link's bomb and fire (slots $10, $11). */
#define BombState_Blast      0x13    /* the explosion, $18 frames */
#define FireState_Standing   0x22    /* the fire stopped and burning */
/* A monster shot (and the monster boomerang): the high nibble is its state. */
#define ShotState_Flying     0x10    /* on its way */
#define ShotState_Spark      0x20    /* stopped at the room bounds: a spark, then gone */
#define ShotState_Bounce     0x30    /* blocked by Link's shield: bounces off, then gone */
#define ShotState_Mask       0xF0
/* A flyer (Flyer_ObjFlyingState): the index of its type's flight routines (Patra, Moldorm ...). */
#define FlyerState_SpeedUp   0x00
#define FlyerState_Decide    0x01    /* the turns ran out: pick chase or wander */
#define FlyerState_Chase     0x02
#define FlyerState_Wander    0x03
#define FlyerState_SlowDown  0x04
#define FlyerState_Delay     0x05

/* ---- Walkers' grid (ObjGridOffset) ---- */
/* On a grid point a walker's offset is 0, $10 or $F0: its low four bits are 0. */
#define GridOffsetFineMask   0x0F

/* ---- Invincibility masks (ObjInvincibilityMask: the damage types that cannot hurt the monster) ---- */
#define SwordOnlyMask      0xFE    /* only damage type 1 (sword, sword shot, rod swing) hurts */

/* ---- Metastates (ObjMetastate) ---- */
#define Metastate_Normal     0x00    /* 1-4 spawn cloud, $10-$14 dying; the object's own update runs only at 0 */
#define Metastate_FirstDeathSparkle 0x10

/* ---- Sound samples the monsters request (SampleRequest bits) ---- */
#define Sample_BossCry       0x02    /* a boss hit or dying */
#define Sample_Roar          0x10    /* Aquamentus, Gleeok, Ganon */
#define Sample_DodongoRoar   0x20    /* Dodongo, Gohma */
#define Sample_BigRoar       0x40    /* Digdogger, Manhandla, Patra */

#endif

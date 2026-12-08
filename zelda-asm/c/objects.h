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
#define Sword_Id           0x0D    /* Link's weapon slots: the sword */
#define SwordShot_Id       0x0E    /* the sword shot or the magic shot */
#define Boomerang_Id       0x0F    /* the boomerang or the food */
#define FirstBomb_Id       0x10    /* a bomb or a fire */
#define SecondBomb_Id      0x11    /* a bomb or a fire */
#define Arrow_Id           0x12    /* the arrow or the rod (they share the slot) */
#define RoomItem_Id        0x13    /* the room's item; also the item Link holds up */

#define ObjHalfSize        8       /* an object is 16 pixels square: its middle is 8 pixels in */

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
#define Vire               0x12
#define Zol                0x13
#define ChildGel           0x14    /* a Gel split from a Zol */
#define Gel                0x15
#define PolsVoice          0x16
#define LikeLike           0x17
#define SmallDigdogger     0x18    /* a child of the split */
#define UnusedType19       0x19    /* no init and no update routine */
#define Peahat             0x1A
#define BlueKeese          0x1B
#define RedKeese           0x1C
#define BlackKeese         0x1D
#define Armos              0x1E
#define BoulderSpawner     0x1F
#define Boulder            0x20
#define Ghini              0x21
#define FlyingGhini        0x22    /* from a gravestone */
#define BlueWizzrobe       0x23
#define RedWizzrobe        0x24
#define PatraChild1        0x25
#define PatraChild2        0x26
#define Wallmaster         0x27
#define Rope               0x28
#define UnusedType29       0x29    /* no init and no update routine */
#define Stalfos            0x2A
#define FlashingBubble     0x2B
#define BlueBubble         0x2C
#define RedBubble          0x2D
#define Whirlwind          0x2E
#define PondFairy          0x2F
#define Gibdo              0x30
#define Dodongo            0x31    /* as many as the room's monster count says */
#define SingleDodongo      0x32    /* always one */
#define BlueGohma          0x33
#define RedGohma           0x34
#define RupeeStash         0x35
#define GrumbleGoriya      0x36    /* the hungry Goriya of a dungeon */
#define Zelda              0x37
#define Digdogger          0x38    /* the big Digdogger that splits into 3 */
#define DigdoggerOneChild  0x39    /* the big Digdogger that splits into 1 */
#define RedLanmola         0x3A
#define BlueLanmola        0x3B
#define Manhandla          0x3C
#define Aquamentus         0x3D
#define Ganon              0x3E
#define GuardFire          0x3F    /* the fires around Zelda */
#define StandingFire       0x40
#define Moldorm            0x41    /* every segment of both worms */
#define Gleeok1            0x42    /* Gleeok with 1 neck ... */
#define Gleeok2            0x43
#define Gleeok3            0x44
#define Gleeok4            0x45    /* ... with 4 */
#define FlyingGleeokHead   0x46
#define Patra1             0x47
#define Patra2             0x48
#define Trap1              0x49
#define Trap2              0x4A
#define FirstDungeonPerson 0x4B    /* $4B-$50 and $52: old men and women of the dungeons */
#define LifeOrMoneyMan     0x51
#define LastDungeonPerson  0x52
#define FlyingRock         0x53    /* the Octorok's rock; the first of the monster shots, which are counted */
#define MonsterShot54      0x54    /* a straight shot with its own init */
#define Fireball           0x55    /* the magic shield blocks it (Aquamentus, Zora, statues) */
#define BossFireball       0x56    /* no shield blocks it */
#define MonsterSwordShot   0x57    /* the Lynel's */
#define MonsterMagicShot   0x58    /* $58 and $59: the Wizzrobes' */
#define MonsterMagicShot2  0x59
#define MonsterShot5A      0x5A
#define MonsterArrow       0x5B    /* the Moblin's */
#define MonsterBoomerang   0x5C    /* the Goriya's */
#define DeadDummy          0x5D    /* a dying object that counts no kill and drops nothing */
#define FluteSecret        0x5E    /* the flute's pond secret: drains the pond, then makes stairs */
#define Ladder             0x5F    /* the ladder Link lays down over water; the first tile object or item */
#define DroppedItem        0x60
#define Dock               0x61
#define Rock               0x62    /* the overworld rock Link pushes with the bracelet */
#define RockWall           0x63
#define Tree               0x64
#define Gravestone         0x65
#define ArmosStatue        0x66    /* pushed like a rock */
#define RockWall2          0x67
#define PushBlock          0x68
#define UnusedType69       0x69    /* no update routine */
#define FirstCavePerson    0x6A    /* $6A up: the persons of the caves (bank 1) */

/* ---- Object states (ObjState), by kind of object ---- */
/* Link: the high nibble says what he is doing. $10 and $20 start the two item-use sequences ($10 -> $11 -> $31
 * and $20 -> $21 -> $31, "the sword or an item is in use"); $31 is the last step. */
#define LinkState_StepMask   0xF0
#define LinkState_UsingItem  0x10
#define LinkState_UsingItem2 0x20
#define LinkState_HaltMask   0xC0
#define LinkState_Halted     0x40    /* (ObjState & LinkState_HaltMask): Link is halted and does not move */
#define LinkState_UseMask    0x30    /* $10 or $20: the sword or an item in use; $30 ($31): the last step */
#define LinkState_UseLastStep 0x30
#define LinkState_Impossible 0xFF    /* tested by the monsters' AI, but no code gives Link this state */
/* A monster shot (and the monster boomerang) on its way. */
#define ShotState_Flying     0x10
/* Link's shot in slot SwordShot_Id. */
#define SwordShotState_Flying    0x10
#define SwordShotState_Spreading 0x11    /* the sword shot bursting into four sparks */
#define MagicShotState_Flying    0x80    /* bit 7: a magic shot (the rod's) */
/* An arrow or boomerang in flight, Link's or a monster's: the high nibble is the step of the flight; a
 * boomerang's low 3 bits are its spin step. */
#define Flight_StateMask     0xF0
#define Flight_Out           0x10
#define Flight_Spark         0x20    /* blocked: 3 frames; also a boomerang at its range, on its way to $30 */
#define Flight_SparkImage    0x28    /* step 8: the spark's image */
#define Flight_Slowing       0x30    /* a boomerang slowing down */
#define Flight_ReturnSlow    0x40
#define Flight_ReturnFast    0x50

/* ---- Metastates (ObjMetastate) ---- */
#define Metastate_Normal     0x00    /* 1-4 spawn cloud, $10-$14 dying; the object's own update runs only at 0 */
#define Metastate_Dying      0x10    /* $10-$13: the death sparkle */

/* ---- Object attributes (ObjAttr, from Obj_TypeAttributes) ---- */
#define ObjAttr_SelfChecked  0x01    /* the object checks its own collisions and draws itself */
#define ObjAttr_DrawsItself  0x04    /* the object draws itself; the play loop still checks its collisions */
#define ObjAttr_ReverseWhenBlocked 0x10  /* turn around when blocked: no type has it */
#define ObjAttr_Untouchable  0x20    /* Link's weapons cannot touch it */
#define ObjAttr_HalfWidthHit 0x40    /* half width for collisions */
#define ObjAttr_KeepsDirOnHit 0x80   /* the object does not turn around after hitting Link */
/* Link's bomb and fire (slots $10, $11). */
#define BombState_Blast      0x13    /* the explosion, $18 frames */
#define FireState_Standing   0x22    /* the fire stopped and burning */
/* A monster shot (and the monster boomerang): the high nibble is its state. */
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

/* ---- Damage types (a weapon's bit in ObjInvincibilityMask) ---- */
#define DamageType_Sword     0x01    /* also the rod and the sword shot */
#define DamageType_Boomerang 0x02
#define DamageType_Arrow     0x04
#define DamageType_Bomb      0x08
#define DamageType_MagicShot 0x10
#define DamageType_Fire      0x20

/* ---- Walkers' grid (ObjGridOffset) ---- */
/* On a grid point a walker's offset is 0, $10 or $F0: its low four bits are 0. */
#define GridOffsetFineMask   0x0F

/* ---- Invincibility masks (ObjInvincibilityMask: the damage types that cannot hurt the monster) ---- */
#define SwordOnlyMask      0xFE    /* only damage type 1 (sword, sword shot, rod swing) hurts */

/* ---- Metastates (ObjMetastate) ---- */
#define Metastate_FirstDeathSparkle 0x10

/* ---- Sound samples the monsters request (SampleRequest bits) ---- */
#define Sample_BossCry       0x02    /* a boss hit or dying */
#define Sample_Roar          0x10    /* Aquamentus, Gleeok, Ganon */
#define Sample_DodongoRoar   0x20    /* Dodongo, Gohma */
#define Sample_BigRoar       0x40    /* Digdogger, Manhandla, Patra */

#endif

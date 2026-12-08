/* bank4/gleeok-manhandla-gohma-inits.c: src/bank4/gleeok-manhandla-gohma-inits.asm as pseudo-C.
 *
 * The init routines of Gleeok (types $42-$45: its necks, HP and head timing), Manhandla (type $3C: four
 * hands and the base in slots 1-5), Gohma (types $33, $34) and the flying Gleeok head (type $46).
 */
#include "../zelda.h"

/* Gleeok: 4 necks of 6 stored segments (slots 1-6 while a neck is loaded); segment 4 (slot 5) is the
 * head, which every neck shares in turn, with one HP. */
#define GleeokLastSegment       5
#define GleeokNeckStartX        0x7C
#define GleeokSegmentHp         0xA0
#define SwordOnly               0xFE   /* invincibility mask: only damage type 1 (sword, sword shot, rod) */
#define StepNegative            0xFF   /* a head step flag: -1 pixel a move (0: +1) */
#define HeadDirCounterVStart    3      /* doubled: the horizontal counter 6; again: neck 1's delay 12 ... */
/* The fields of a neck's head movement block (Gleeok_HeadInfo0-3; ObjVars.inc). */
#define GleeokHead_DirCounterH  0
#define GleeokHead_DirCounterV  1
#define GleeokHead_SpeedFlagX   2
#define GleeokHead_SpeedFlagY   3
#define GleeokHead_Delay        5

/* Manhandla. */
#define ManhandlaLastSegment    4      /* segments 4 (slot 5, the base) down to 0 */
#define Base_Id                 0x05   /* the base keeps the spawn position slot 5 had */
#define ManhandlaInvincibility  0xE2   /* boomerang and fire do nothing; bits $40, $80 match no damage type */
#define ManhandlaStartSpeedFrac 0x80   /* 0.5 pixel a frame while the high byte is 0 */
#define EightWayIndexMask       0x07

/* Gohma. */
#define GohmaInvincibility      0xFB   /* only arrows pass; its weapon code wants the eye open too */
#define GohmaStartX             0x80
#define GohmaStartY             0x70

/* The flying Gleeok head: a fast blue Keese. */
#define FlyingHeadMaxSpeedFrac  0xE0
#define FlyingHeadStartSpeed    0xBF

/* ------------------------------------------------------------------------------------------------
 * Gleeok_Init  bank 4 $A08D                                                            asm:Gleeok_Init
 * Initializes Gleeok (types $42-$45): neck segment positions, HP and mask of slots 1-6, head timing.
 *
 * Gleeok is slot 1; slots 2-6 keep type 0, work slots into which Gleeok_Update loads one neck at a time.
 * All 4 necks are set up whatever the type: each starts at X $7C, Y $6F-$88 from the bottom (slot 1) to
 * the head (slot 5); the heads start moving after 0, 12, 24 and 36 of their moves.
 */
void Gleeok_Init(void)  /* clobbers X */
{
    SampleRequest = Sample_Roar;

    for (s8 segment = GleeokLastSegment; segment >= 0; segment--) {
        Gleeok_NeckXs0[segment] = GleeokNeckStartX;
        Gleeok_NeckXs1[segment] = GleeokNeckStartX;
        Gleeok_NeckXs2[segment] = GleeokNeckStartX;
        Gleeok_NeckXs3[segment] = GleeokNeckStartX;
        ObjX[1 + segment] = GleeokNeckStartX;          /* overwritten before use: the update reloads them */

        u8 y = Gleeok_SegmentStartYs[segment];
        Gleeok_NeckYs0[segment] = y;
        Gleeok_NeckYs1[segment] = y;
        Gleeok_NeckYs2[segment] = y;
        Gleeok_NeckYs3[segment] = y;
        ObjY[1 + segment] = y;

        /* HP stays in the slots, not in the neck arrays; only slots 1 and 5 are ever hit. */
        ObjHP[1 + segment] = GleeokSegmentHp;
        ObjMetastate[1 + segment] = Metastate_Normal;
        ObjUninitialized[2 + segment] = 0;  /* slots 2-7 (Obj_Update already cleared slot 1's) */
        ObjInvincibilityMask[1 + segment] = SwordOnly;
    }

    /* Step flags: necks 0 and 2 step X by -1, necks 1 and 3 step Y by -1; the others stay +1. */
    Gleeok_HeadInfo0[GleeokHead_SpeedFlagX] = StepNegative;
    Gleeok_HeadInfo1[GleeokHead_SpeedFlagY] = StepNegative;
    Gleeok_HeadInfo2[GleeokHead_SpeedFlagX] = StepNegative;
    Gleeok_HeadInfo3[GleeokHead_SpeedFlagY] = StepNegative;

    u8 counter = HeadDirCounterVStart;
    Gleeok_HeadInfo0[GleeokHead_DirCounterV] = counter;
    Gleeok_HeadInfo1[GleeokHead_DirCounterV] = counter;
    Gleeok_HeadInfo2[GleeokHead_DirCounterV] = counter;
    Gleeok_HeadInfo3[GleeokHead_DirCounterV] = counter;
    counter <<= 1;                           /* 6 */
    Gleeok_HeadInfo0[GleeokHead_DirCounterH] = counter;
    Gleeok_HeadInfo1[GleeokHead_DirCounterH] = counter;
    Gleeok_HeadInfo2[GleeokHead_DirCounterH] = counter;
    Gleeok_HeadInfo3[GleeokHead_DirCounterH] = counter;

    /* Start delays, in head moves: neck 0 keeps 0. */
    counter <<= 1;                           /* 12 */
    Gleeok_HeadInfo1[GleeokHead_Delay] = counter;
    counter <<= 1;                           /* 24 */
    Gleeok_HeadInfo2[GleeokHead_Delay] = counter;
    Gleeok_HeadInfo3[GleeokHead_Delay] = counter + Gleeok_HeadInfo1[GleeokHead_Delay];     /* 36 */
}

/* ------------------------------------------------------------------------------------------------
 * Manhandla_Init  bank 4 $A10C                                                      asm:Manhandla_Init
 * Initializes Manhandla (type $3C): makes object slots 1-4 the hands and slot 5 the base.
 *
 * Written for slot 1: all five segments get slot 1's direction (random), attributes and HP ($40). The hands
 * go up, down, left and right of the base, 16 pixels away; the base keeps slot 5's spawn position (every
 * slot 1-9 gets one on room entry). Manhandla_SegmentOffsetsX has 2 bytes: indexes 2-4 read the first 3
 * of Manhandla_SegmentOffsetsY, so the X offsets are 0, 0, -$10, $10, 0.
 */
void Manhandla_Init(u8 manhandla_index /*X*/)
{
    SampleRequest = Sample_BigRoar;
    ObjDir[manhandla_index] = Dir_EightWayDirs[Random[manhandla_index] & EightWayIndexMask];

    for (s8 segment = ManhandlaLastSegment; segment >= 0; segment--) {
        u8 slot = 1 + segment;
        ObjDir[slot] = ObjDir[FirstMonster_Id];      /* slot 1's, chosen above when X = 1 */
        ObjType[slot] = Manhandla;
        ObjInvincibilityMask[slot] = ManhandlaInvincibility;
        Manhandla_ObjFrame[slot] = Manhandla_BaseFrameImagesAndAttrs[segment];
        ObjMetastate[slot] = Metastate_Normal;    /* no spawn cloud */
        ObjUninitialized[slot] = 0;               /* and no init of its own */
        ObjAttr[slot] = ObjAttr[FirstMonster_Id];    /* loaded by Obj_Init for type $3C */
        ObjHP[slot] = ObjHP[FirstMonster_Id];
        /* The base (offset 0) is done first and keeps its place. */
        ObjX[slot] = ObjX[Base_Id] + Manhandla_SegmentOffsetsX[segment];
        ObjY[slot] = ObjY[Base_Id] + Manhandla_SegmentOffsetsY[segment];
        Manhandla_ObjSpeedFrac[slot] = ManhandlaStartSpeedFrac;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Gohma_Init  bank 4 $A161                                                              asm:Gohma_Init
 * Initializes Gohma (types $33, $34): arrow-only mask, shoot timer 1, position ($80, $70).
 *
 * The room entry zeroed the shoot timer: 1 here, and the update decrements it before testing, so the
 * first fireball leaves on the first update. No spawn cloud.
 */
void Gohma_Init(u8 gohma_index /*X*/)
{
    SampleRequest = Sample_DodongoRoar;
    ObjInvincibilityMask[gohma_index] = GohmaInvincibility;
    Gohma_ObjShootTimer[gohma_index]++;
    ObjX[gohma_index] = GohmaStartX;
    ObjY[gohma_index] = GohmaStartY;
    Obj_ResetMetastateAndTimer(gohma_index);
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_InitFlyingHead  bank 4 $A179                                        asm:Gleeok_InitFlyingHead
 * Initializes a flying Gleeok head (type $46) as a fast blue Keese-style flyer.
 *
 * FlyerMaxSpeedFrac is one byte for every flyer of the room.
 */
void Gleeok_InitFlyingHead(u8 head_index /*X*/)
{
    Keese_InitBlue(head_index);
    FlyerMaxSpeedFrac = FlyingHeadMaxSpeedFrac;
    Flyer_ObjSpeed[head_index] = FlyingHeadStartSpeed;
}

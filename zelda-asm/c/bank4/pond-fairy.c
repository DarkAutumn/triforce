/* bank4/pond-fairy.c: src/bank4/pond-fairy.asm as pseudo-C.
 *
 * The pond fairy (type $2F, always slot 1): when Link stands at the pond's edge it halts him and refills
 * his hearts while eight hearts orbit the pond, then $50 more frames, then lets him go; once per room
 * visit. The hearts use slots 2-9 for their state, angle and position without being objects.
 */
#include "../zelda.h"

#define Fairy_Id              0x01    /* the code reads the fairy's state, timer and position here */
#define FirstHeart_Id         0x02
#define HeartsEnd_Id          0x0A    /* hearts in slots 2-9 */
#define HeartAngleWatch_Id    0x03    /* the first slot of PondFairy_HeartStartAngles */

/* Where Link must stand: Y $AD, X $70-$80 (the lower edge of the pond). */
#define PondEdgeY             0xAD
#define PondEdgeMinX          0x70
#define PondEdgeEndX          0x81

#define FairyState_Waiting    0
#define FairyState_Filling    1
#define FairyState_Lingering  2       /* $50 more frames of orbiting hearts */
#define FairyLingerTime       0x50

/* A heart. */
#define HeartStartAngle       0x18    /* the top of the circle */
#define HeartStartAbove       0x1C    /* pixels above the fairy */
#define HeartDirUnused        0x80    /* nothing reads it */
#define HeartAngleStep        0x60    /* 1/256 angle steps a frame: about 85 frames a circle */
#define HeartOrbitBits        6       /* bits of sine and cosine: the size of the circle */

#define AngleStepHi           Tmp[0x0B]   /* Obj_DecreaseOrbitAngle: the step's high byte */

/* ------------------------------------------------------------------------------------------------
 * PondFairy_Update  bank 4 $8D90                                                 asm:PondFairy_Update
 * Updates the pond fairy ($2F): draws it; starts the heart refill when Link stands at the pond's edge.
 *
 * In state 0 (waiting), Link at the edge: state 1, Link halted, the refill starts (World_FillHearts does
 * it). While Link is halted no touch can hurt him.
 */
void PondFairy_Update(u8 fairy_index /*X*/)  /* clobbers X */
{
    Fairy_Draw(fairy_index);

    u8 state = ObjState[Fairy_Id];
    if (state != FairyState_Waiting) {
        PondFairy_UpdateStates1To3(state);
        return;
    }

    if (ObjY[Link_Id] != PondEdgeY)
        return;
    if (ObjX[Link_Id] < PondEdgeMinX || ObjX[Link_Id] >= PondEdgeEndX)
        return;
    ObjState[Fairy_Id]++;                   /* FairyState_Filling */
    ObjState[Link_Id] = LinkState_Halted;
    World_IsFillingHearts = LinkState_Halted;   /* any nonzero value: the same byte as the asm stores */
}

/* ------------------------------------------------------------------------------------------------
 * PondFairy_UpdateStates1To3  bank 4 $8DB0                             asm:PondFairy_UpdateStates1To3
 * Pond fairy states 1-3 (A = state): waits for the refill, then $50 frames, then releases Link.
 *
 * Link and the hearts are drawn while the hearts fill and while the fairy lingers, and once more on the
 * frame Link is released (state 3, which never changes again).
 */
void PondFairy_UpdateStates1To3(u8 state /*A*/)  /* clobbers X */
{
    if (state == FairyState_Filling) {
        if (World_IsFillingHearts == 0) {
            ObjState[Fairy_Id]++;                   /* FairyState_Lingering */
            ObjTimer[Fairy_Id] = FairyLingerTime;
            return;   /* asm: A is now $50, not 2: the lingering starts next frame */
        }
    } else {
        if (state != FairyState_Lingering)
            return;                                 /* done */
        if (ObjTimer[Fairy_Id] == 0) {
            ObjState[Fairy_Id]++;                   /* done: Link is released */
            ObjState[Link_Id] = 0;
        }
    }

    /* Draw Link standing still: no input direction, and drawn with state 0. */
    ObjInputDir[Link_Id] = Dir_None;
    u8 link_state = ObjState[Link_Id];
    ObjState[Link_Id] = 0;
    Link_EndMoveAndAnimate_ReturnToBank4();
    ObjState[Link_Id] = link_state;
    PondFairy_MoveHearts();
}

/* ------------------------------------------------------------------------------------------------
 * PondFairy_MoveHearts  bank 4 $8DEA                                         asm:PondFairy_MoveHearts
 * Starts, moves and draws the eight hearts that orbit the pond while the fairy heals Link.
 *
 * The first heart (slot 2) appears at once; each later one when the first one's angle reaches its entry
 * of PondFairy_HeartStartAngles, so they appear in slot order, 4 angle steps apart. A heart starts
 * HeartStartAbove pixels above the fairy at the top of the circle. The step also scales with the slot's
 * q-speed, which this routine does not set ($20 from room entry). Each heart is drawn as frame 0 of the
 * fairy's own object (CurObjIndex).
 */
void PondFairy_MoveHearts(void)  /* clobbers X */
{
    for (u8 heart = FirstHeart_Id; heart != HeartsEnd_Id; heart++) {
        if (ObjState[heart] == 0) {
            if (heart != FirstHeart_Id) {
                /* Cannot happen: the first heart is handled first and is out from then on. (The asm
                 * branches back to the same heart.) */
                if (ObjState[FirstHeart_Id] == 0)
                    continue;
                if (ObjAngleWhole[FirstHeart_Id] != PondFairy_HeartStartAngles[heart - HeartAngleWatch_Id])
                    continue;
            }
            ObjState[heart]++;
            ObjDir[heart] = HeartDirUnused;
            ObjAngleWhole[heart] = HeartStartAngle;
            ObjX[heart] = ObjX[Fairy_Id];
            ObjY[heart] = ObjY[Fairy_Id] - HeartStartAbove;
        }

        AngleStepHi = 0;
        Obj_DecreaseOrbitAngle(HeartAngleStep, heart);
        ObjY[heart] = Obj_MoveAlongOrbit(HeartOrbitBits, heart, HeartOrbitBits);
        Anim_SetSpriteDescriptorRedPaletteRow();
        u8 frame = Anim_FetchObjPosForSpriteDescriptor(heart);     /* returns 0 */
        u8 unused_x, unused_y;
        Anim_DrawObjectNotMirrored(frame, CurObjIndex, &unused_x, &unused_y);
    }
}

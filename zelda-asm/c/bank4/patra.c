/* bank4/patra.c: src/bank4/patra.asm as pseudo-C.
 *
 * Patra (Patra1, Patra2) in slot 1 and its eight children (PatraChild1, PatraChild2) in slots 2-9. Patra
 * flies as a flyer and can be hurt only when no child is left; the children appear one at a time above
 * it, then orbit it, following its moves. The orbit's shape switches now and then.
 */
#include "../zelda.h"

#define Patra_Id               0x01
#define PatraFirstChild_Id     0x02
#define PatraAngleWatch_Id     0x03    /* the child whose angle 0 allows the orbit-pattern switch */
#define PatraLastChild_Id      0x09
#define PatraAnimTime          2       /* a new animation frame every 2 frames */
#define PatraTurnsPerState     8       /* 7 turns $10 frames apart */
#define ChaseRoll              0x40    /* Patra chases when Random >= this, else wanders */
#define ManeuverToggle         0x01

/* A child. */
#define ChildStartAngle        0x18    /* the top of the circle: straight above Patra */
#define ChildDirUnused         0x80    /* ObjDir of a child: nothing reads it */
#define Child1StartRadius      0x2C
#define Child2StartRadius      0x18
#define Child1AngleStep        0x70    /* 1/256 angle steps a frame: about 73 frames a circle */
#define Child2AngleStep        0x60    /* about 85 frames a circle */

/* Scratch bytes. */
#define StartRadius    Tmp[0x00]
#define AngleStepHi    Tmp[0x0B]   /* Obj_DecreaseOrbitAngle: the step's high byte */

/* ------------------------------------------------------------------------------------------------
 * Patra_Update  bank 4 $AB66                                                         asm:Patra_Update
 * Updates Patra: flies, draws, checks collisions, and switches the children's orbit pattern.
 *
 * patra_index = Patra's slot (1). Flyer_Move leaves in Flyer_ObjOffsetX/Y the pixels moved this frame,
 * which the children add. While any child is left, Patra is tested only against Link, not weapons.
 * Quirk kept: the timer reload reads Patra_ManeuverTimes with whatever Y the collision code left: 0, but
 * ObjMetastate ($10) on the frame Patra is killed, past the table.
 */
void Patra_Update(u8 patra_index /*X*/)  /* clobbers X */
{
    Patra_ControlFlight(patra_index);
    Flyer_ObjOffsetX[patra_index] = 0;
    Flyer_ObjOffsetY[patra_index] = 0;
    Flyer_Move(patra_index);
    patra_index = Obj_AnimateAndDrawCommon(PatraAnimTime, patra_index);

    bool child_left = false;
    for (u8 child = PatraLastChild_Id; child != Patra_Id; child--) {
        if (ObjType[child] == PatraChild1 || ObjType[child] == PatraChild2) {
            child_left = true;
            break;
        }
    }

    u8 leftover_y;
    if (child_left) {
        leftover_y = Link_CheckMonsterTouch(patra_index);
    } else {
        leftover_y = 0;                     /* the child search ended with Y = 0 */
        Collision_CheckMonsterVsWeaponsAndLink(&patra_index, &leftover_y);
        Sample_PlayBossHitCryIfHit(patra_index);
        Sample_PlayBossDeathCryIfDying(patra_index);
    }

    /* The maneuver timer is ObjTimer of the next slot. */
    if ((ObjTimer[patra_index + 1] | ObjAngleWhole[PatraAngleWatch_Id]) == 0) {
        Patra_ObjManeuverIndex[patra_index] ^= ManeuverToggle;
        ObjTimer[patra_index + 1] = Patra_ManeuverTimes[leftover_y];
    }
}

/* ------------------------------------------------------------------------------------------------
 * Patra_ControlFlight  bank 4 $ABAE                                           asm:Patra_ControlFlight
 * Runs Patra's flight state (Flyer_ObjFlyingState,X) through the table below.
 *
 * Nothing returns to FlyerState_SpeedUp: Patra never slows down after its first speed-up.
 */
void Patra_ControlFlight(u8 patra_index /*X*/)
{
    switch (TableJump(Flyer_ObjFlyingState[patra_index], Patra_ControlFlight_JumpTable)) {
    case FlyerState_SpeedUp: Flyer_State0SpeedUp(patra_index);     break;
    case FlyerState_Decide:  Patra_DecideFlightState(patra_index); break;
    case FlyerState_Chase:   Flyer_State2Chase(patra_index);       break;
    case FlyerState_Wander:  Flyer_State3Wander(patra_index);      break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Patra_DecideFlightState  bank 4 $ABBC                                   asm:Patra_DecideFlightState
 * Flight state 1: picks chase (Random,X >= $40) or wander (Random,X < $40) with turn counter 8.
 */
void Patra_DecideFlightState(u8 patra_index /*X*/)
{
    Flyer_ObjFlyingState[patra_index] = Random[patra_index] >= ChaseRoll ? FlyerState_Chase : FlyerState_Wander;
    Flyer_ObjTurns[patra_index] = PatraTurnsPerState;
}

/* ------------------------------------------------------------------------------------------------
 * Patra_UpdateChild  bank 4 $ABDA                                               asm:Patra_UpdateChild
 * Updates a Patra child: state 0 waits for its turn to appear above Patra, state 1 orbits.
 *
 * child_index = slot 2-9. The child in slot 2 appears at once; each later one when slot 2's angle reaches
 * its entry of Patra_ChildStartAngles, so they appear in slot order, 4 angle steps apart. A child in
 * state 0 is not drawn and tests no collisions. The last one (slot 9) also sets Patra's state, after
 * which the children test collisions.
 */
void Patra_UpdateChild(u8 child_index /*X*/)  /* clobbers X */
{
    if (ObjState[child_index] != 0) {
        Patra_UpdateChild_State1Orbit(child_index);
        return;
    }

    if (child_index != PatraFirstChild_Id) {
        /* Slots update from high to low: on the first frame slot 2 is still in state 0. */
        if (ObjState[PatraFirstChild_Id] == 0)
            return;
        if (ObjAngleWhole[PatraFirstChild_Id] != Patra_ChildStartAngles[child_index - PatraAngleWatch_Id])
            return;
    }

    if (child_index == PatraLastChild_Id)
        ObjState[Patra_Id]++;               /* 1: the last child appeared */
    ObjState[child_index]++;                /* 1: orbiting */
    ObjDir[child_index] = ChildDirUnused;

    /* Start at the top of the circle, straight above Patra. */
    ObjAngleWhole[child_index] = ChildStartAngle;
    ObjX[child_index] = ObjX[Patra_Id];
    StartRadius = ObjType[child_index] == PatraChild1 ? Child1StartRadius : Child2StartRadius;
    ObjY[child_index] = ObjY[Patra_Id] - StartRadius;
}

/* ------------------------------------------------------------------------------------------------
 * Patra_UpdateChild_State1Orbit  bank 4 $AC1D                       asm:Patra_UpdateChild_State1Orbit
 * Patra child state 1: follows Patra, steps its orbit angle, moves along the orbit, draws, collides.
 *
 * Patra (slot 1) updates last, so the move a child follows is Patra's of the previous frame. Patra's
 * maneuver index picks the orbit: PatraChild1 a circle, or a ring half as tall; PatraChild2 a small
 * circle, or one twice as wide (the three bit-count tables overlap). A killed child becomes a DeadDummy.
 */
void Patra_UpdateChild_State1Orbit(u8 child_index /*X*/)  /* clobbers X */
{
    ObjX[child_index] += Flyer_ObjOffsetX[Patra_Id];
    ObjY[child_index] += Flyer_ObjOffsetY[Patra_Id];

    AngleStepHi = 0;
    Obj_DecreaseOrbitAngle(ObjType[child_index] == PatraChild1 ? Child1AngleStep : Child2AngleStep, child_index);

    u8 maneuver = Patra_ObjManeuverIndex[Patra_Id];
    u8 cosine_bits, sine_bits;
    if (ObjType[child_index] == PatraChild1) {
        cosine_bits = Patra_Child1RotationCosineBits[maneuver];
        sine_bits = Patra_Child1RotationSineBits[maneuver];
    } else {
        cosine_bits = Patra_Child2RotationBits[maneuver];
        sine_bits = cosine_bits;
    }
    ObjY[child_index] = Obj_MoveAlongOrbit(cosine_bits, child_index, sine_bits);
    child_index = Patra_DrawChild(child_index);

    if (ObjState[Patra_Id] == 0)
        return;                          /* the last child has not appeared: no collisions yet */
    u8 unused_y;
    Collision_CheckMonsterVsWeaponsAndLink(&child_index, &unused_y);
    if (ObjMetastate[child_index] != Metastate_Normal)
        DeadDummy_SetObjType(child_index);
}

/* ------------------------------------------------------------------------------------------------
 * Patra_DrawChild  bank 4 $AC71                                                   asm:Patra_DrawChild
 * Draws a Patra child with sprite palette 2, a new animation frame every 2 frames.
 */
u8 Patra_DrawChild(u8 child_index /*X*/)  /* returns X */
{
    u8 anim_time = Anim_SetSpriteDescriptorRedPaletteRow();     /* returns 2: the reload, passed on */
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(anim_time, child_index);
    u8 unused_y;
    Anim_DrawObjectNotMirrored(ObjAnimFrame[child_index], child_index, &child_index, &unused_y);
    return child_index;
}

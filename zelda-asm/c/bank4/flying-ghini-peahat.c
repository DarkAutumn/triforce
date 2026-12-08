/* bank4/flying-ghini-peahat.c: src/bank4/flying-ghini-peahat.asm as pseudo-C.
 *
 * The flying Ghini (type $22) and the Peahat (type $1A): their updates and flight states, on the shared
 * flyer code of fairy-flyer-common. Each picks chase, wander or slow down in its own "decide" state. A
 * flying Ghini never meets Link's weapons; a Peahat only while stopped (FlyerState_Delay). Also the
 * "secret found" tune request.
 */
#include "../zelda.h"

#define GhiniChaseRoll      0xA0   /* Random >= this: chase (96 in 256) */
#define GhiniWanderRoll     0x08   /* >= this: wander (152 in 256); below: slow down (8 in 256) */
#define PeahatChaseRoll     0xB0   /* chase (80 in 256) */
#define PeahatWanderRoll    0x20   /* wander (144 in 256); below: slow down (32 in 256) */
#define FlightTurns         6      /* the chase and wander states decrement first: 5 turns */
#define FlapImageBit        0x01   /* the image is the low bit of the distance flown */
#define Tune1_SecretFound   0x04

/* ------------------------------------------------------------------------------------------------
 * Ghini_UpdateFlying  bank 4 $8FEF                                              asm:Ghini_UpdateFlying
 * Updates a flying Ghini (type $22): flies unless the clock is held, draws, harms Link on touch.
 *
 * Only the clock stops it, not a stun. Ghini_DrawAndCheckLinkCollision tests Link's touch alone.
 */
void Ghini_UpdateFlying(u8 ghini_index /*X*/)  /* clobbers X */
{
    if (InvClock == 0) {
        Ghini_ControlFlight(ghini_index);
        Flyer_Move(ghini_index);
    }
    Anim_FetchObjPosForSpriteDescriptor(ghini_index);
    /* The asm loads the low bit of the distance flown here, but the routine below overwrites it first. */
    Ghini_DrawAndCheckLinkCollision(ghini_index);
}

/* ------------------------------------------------------------------------------------------------
 * Ghini_ControlFlight  bank 4 $9005                                            asm:Ghini_ControlFlight
 * Runs the flying Ghini's handler for its flight state (Flyer_ObjFlyingState).
 */
void Ghini_ControlFlight(u8 ghini_index /*X*/)
{
    switch (TableJump(Flyer_ObjFlyingState[ghini_index], Ghini_ControlFlight_JumpTable)) {
    case FlyerState_SpeedUp:  Flyer_State0SpeedUp(ghini_index);     break;
    case FlyerState_Decide:   Ghini_DecideFlightState(ghini_index); break;
    case FlyerState_Chase:    Flyer_State2Chase(ghini_index);       break;
    case FlyerState_Wander:   Flyer_State3Wander(ghini_index);      break;
    case FlyerState_SlowDown: Flyer_State4SlowDown(ghini_index);    break;
    case FlyerState_Delay:    Flyer_State5Delay(ghini_index);       break;
    /* No default: the state is 0-5. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Ghini_DecideFlightState  bank 4 $9017                                    asm:Ghini_DecideFlightState
 * Flying Ghini flight state 1: picks the next flight state at random and sets 6 turns.
 */
void Ghini_DecideFlightState(u8 ghini_index /*X*/)
{
    u8 roll = Random[ghini_index];
    u8 state = roll >= GhiniChaseRoll ? FlyerState_Chase
             : roll >= GhiniWanderRoll ? FlyerState_Wander : FlyerState_SlowDown;
    Flyer_SetFlyingStateAnd6Turns(ghini_index, state);
}

/* ------------------------------------------------------------------------------------------------
 * Peahat_Update  bank 4 $9028                                                        asm:Peahat_Update
 * Updates a Peahat (type $1A): knockback or flight, draws, and checks collisions by flight state.
 *
 * Shoved, it moves that way; with the clock or stunned it does not fly. It flaps faster the faster it
 * flies (the image is the low bit of the pixels flown).
 */
void Peahat_Update(u8 peahat_index /*X*/)  /* clobbers X */
{
    if (ObjShoveDir[peahat_index] != Dir_None) {
        Shove_Update(peahat_index);
    } else if (InvClock == 0 && ObjStunTimer[peahat_index] == 0) {
        Peahat_ControlFlight(peahat_index);
        Flyer_Move(peahat_index);
    }

    /* asm:Peahat_Update@DrawAndCheckCollisions */
    Anim_FetchObjPosForSpriteDescriptor(peahat_index);
    peahat_index = Anim_DrawObjectMirrored(Flyer_ObjDistTraveled[peahat_index] & FlapImageBit, peahat_index);

    /* Stopped, the weapons can hurt it; in flight only its touch on Link is tested. */
    if (Flyer_ObjFlyingState[peahat_index] == FlyerState_Delay) {
        u8 unused_y = Unused;                /* Y is only handed back */
        Collision_CheckMonsterVsWeaponsAndLink(&peahat_index, &unused_y);
    } else {
        Link_CheckMonsterTouch(peahat_index);
    }
}

/* ------------------------------------------------------------------------------------------------
 * Peahat_ControlFlight  bank 4 $9057                                          asm:Peahat_ControlFlight
 * Runs the Peahat's handler for its flight state (Flyer_ObjFlyingState).
 */
void Peahat_ControlFlight(u8 peahat_index /*X*/)
{
    switch (TableJump(Flyer_ObjFlyingState[peahat_index], Peahat_ControlFlight_JumpTable)) {
    case FlyerState_SpeedUp:  Flyer_State0SpeedUp(peahat_index);      break;
    case FlyerState_Decide:   Peahat_DecideFlightState(peahat_index); break;
    case FlyerState_Chase:    Flyer_State2Chase(peahat_index);        break;
    case FlyerState_Wander:   Flyer_State3Wander(peahat_index);       break;
    case FlyerState_SlowDown: Flyer_State4SlowDown(peahat_index);     break;
    case FlyerState_Delay:    Flyer_State5Delay(peahat_index);        break;
    /* No default: the state is 0-5. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Peahat_DecideFlightState  bank 4 $9069                                  asm:Peahat_DecideFlightState
 * Peahat flight state 1: picks the next flight state at random and sets 6 turns.
 *
 * Slowing down is the only way to the state where weapons can hurt it.
 */
void Peahat_DecideFlightState(u8 peahat_index /*X*/)
{
    u8 roll = Random[peahat_index];
    u8 state = roll >= PeahatChaseRoll ? FlyerState_Chase
             : roll >= PeahatWanderRoll ? FlyerState_Wander : FlyerState_SlowDown;
    Flyer_SetFlyingStateAnd6Turns(peahat_index, state);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_SetFlyingStateAnd6Turns  bank 4 $9077                        asm:Flyer_SetFlyingStateAnd6Turns
 * Sets a flyer's flight state to Y and its turn counter to 6.
 */
void Flyer_SetFlyingStateAnd6Turns(u8 flyer_index /*X*/, u8 flying_state /*Y*/)
{
    Flyer_ObjFlyingState[flyer_index] = flying_state;
    Flyer_ObjTurns[flyer_index] = FlightTurns;
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_PlaySecretFoundTune  bank 4 $9081                                    asm:Sfx_PlaySecretFoundTune
 * Requests the "secret found" tune (square-1 tune request $04).
 *
 * A caller tests Z as LDA #$04 leaves it: always clear (false).
 */
bool Sfx_PlaySecretFoundTune(void)  /* returns Z */
{
    Tune1Request = Tune1_SecretFound;
    return false;
}

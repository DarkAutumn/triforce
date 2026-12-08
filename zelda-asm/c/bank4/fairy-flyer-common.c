/* bank4/fairy-flyer-common.c: src/bank4/fairy-flyer-common.asm as pseudo-C.
 *
 * The fairy item (item id $23), and the flight code every 8-way flyer shares: the speed-up, slow-down,
 * chase, wander and delay states, the pixel mover, the bounce off the room bounds, and the 8-way turns
 * (toward the chase target, at random, around).
 *
 * Flyer speed is Flyer_ObjSpeed AND $E0, in 1/256 pixel a frame: one pixel is moved on each carry out of
 * Flyer_ObjPosFrac, on both axes for a diagonal. The 8 directions are Dir_EightWayDirs, clockwise from up:
 * index + 1 is 45 degrees clockwise, + 4 the reverse.
 */
#include "../zelda.h"

#define Tune1_ItemJingle      0x08   /* the same request as a taken item's */
#define FairyStartSpeed       0x7F   /* the speed-up adds 1 before the first move: it starts at $80 */
#define FairyMaxSpeedFrac     0xA0   /* 0.625 pixel a frame */
#define FairyItemSlot         0x14   /* Item_IdToSlot[$23] */
#define FlightTurns           6      /* the wander state decrements first: 5 turns */

#define SpeedCountingBits     0xE0
#define DelayTimeMask         0x3F   /* the delay after a slow-down: $40-$7F frames */
#define DelayTimeBase         0x40
#define TurnInterval          0x10   /* frames between turns of the chase and wander states */

#define EightWayIndexMask     0x07
#define ReverseIndexOffset    4
#define CandidateCount        3
#define CandidateRejectedFrom 7      /* (candidate OR target) >= 7: rejected */
#define NoTurnRoll            0xA0   /* Random+1 >= this: no turn (96 in 256) */
#define ClockwiseRoll         0x50   /* >= this: clockwise (80 in 256); below: counter-clockwise */

/* Scratch bytes. */
#define FairyFrame        Tmp[0x0C]   /* the fairy's image 0 or 1 */
#define MoveDirBit        Tmp[0x02]   /* Flyer_Move: the direction bit tested, 1 2 4 8 */
#define MovingDir         Tmp[0x0F]   /* Flyer_BoundByRoom: the direction; the room bound tests zero it */
#define TargetDir         Tmp[0x00]   /* Dir_TurnObjTowardTarget8: direction bits toward the target */
#define CandidatesLeft    Tmp[0x01]

/* ------------------------------------------------------------------------------------------------
 * Fairy_Init  bank 4 $B1F4                                                              asm:Fairy_Init
 * Turns a new item object into a flying fairy: jingle, facing up, speed $7F, top speed $A0.
 *
 * Called from Drop_SetUpItem. FlyerMaxSpeedFrac is one byte for all the flyers of the room: a Keese is
 * held to $A0 after a fairy drop until an init writes the byte again.
 */
void Fairy_Init(u8 fairy_index /*X*/)
{
    Tune1Request = Tune1_ItemJingle;
    Flyer_ResetState(fairy_index);
    ObjDir[fairy_index] = Dir_Up;
    Flyer_ObjSpeed[fairy_index] = FairyStartSpeed;
    FlyerMaxSpeedFrac = FairyMaxSpeedFrac;   /* reached on the $21st frame of the speed-up */
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_ResetState  bank 4 $B20B                                                  asm:Flyer_ResetState
 * Zeroes a flyer's position fraction, turn count, distance, flight state and invincibility timer.
 *
 * The speed and ObjDir are left to the caller.
 */
void Flyer_ResetState(u8 flyer_index /*X*/)
{
    Flyer_ObjPosFrac[flyer_index] = 0;
    Flyer_ObjTurns[flyer_index] = 0;
    Flyer_ObjDistTraveled[flyer_index] = 0;
    Flyer_ObjFlyingState[flyer_index] = FlyerState_SpeedUp;
    ObjInvincibilityTimer[flyer_index] = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Fairy_Update  bank 4 $B21D                                                          asm:Fairy_Update
 * Runs the fairy item for one frame: flight state, movement, then drawing.
 */
void Fairy_Update(u8 fairy_index /*X*/)  /* clobbers X */
{
    Fairy_ControlFlight(fairy_index);
    Flyer_Move(fairy_index);
    Fairy_Draw(fairy_index);                 /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Fairy_Draw  bank 4 $B223                                                              asm:Fairy_Draw
 * Draws a fairy at the object's position, flapping between two frames every 4 frames.
 *
 * Also the pond fairy's drawing (PondFairy_Update).
 */
void Fairy_Draw(u8 fairy_index /*X*/)  /* clobbers X */
{
    Anim_FetchObjPosForSpriteDescriptor(fairy_index);
    u8 red_row = Anim_SetSpriteDescriptorRedPaletteRow();
    /* The red row's attribute is 2: doubled it masks FrameCounter bit 2, the image 0 or 1. */
    FairyFrame = ((u8)(red_row << 1) & FrameCounter) >> 2;
    Anim_WriteItemSprites(fairy_index, FairyItemSlot);
}

/* ------------------------------------------------------------------------------------------------
 * Fairy_ControlFlight  bank 4 $B235                                            asm:Fairy_ControlFlight
 * Dispatches the fairy item's flight state (Flyer_ObjFlyingState,X: 0-3).
 */
void Fairy_ControlFlight(u8 fairy_index /*X*/)
{
    switch (TableJump(Flyer_ObjFlyingState[fairy_index], Fairy_ControlFlight_JumpTable)) {
    case FlyerState_SpeedUp: Flyer_State0SpeedUp(fairy_index);      break;
    case FlyerState_Decide:  Fairy_DecideFlightState(fairy_index);  break;  /* always wander */
    case FlyerState_Chase:   Fairy_DoNothingInFlightState2();       break;  /* never entered by a fairy */
    case FlyerState_Wander:  Flyer_State3Wander(fairy_index);       break;
    /* No default: a fairy's state is 0-3. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Fairy_DecideFlightState  bank 4 $B243                                    asm:Fairy_DecideFlightState
 * Fairy flight state 1: go to state 3 (wander) with the turn counter at 6.
 *
 * No random choice and no slow-down: at top speed the fairy wanders for as long as it exists.
 */
void Fairy_DecideFlightState(u8 fairy_index /*X*/)
{
    Flyer_ObjFlyingState[fairy_index] = FlyerState_Wander;
    Flyer_ObjTurns[fairy_index] = FlightTurns;
}

/* ------------------------------------------------------------------------------------------------
 * Fairy_DoNothingInFlightState2  bank 4 $B24D                        asm:Fairy_DoNothingInFlightState2
 * Fairy flight state 2: returns at once. Also the RTS of Fairy_DecideFlightState.
 */
void Fairy_DoNothingInFlightState2(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_State5Delay  bank 4 $B256                                                asm:Flyer_State5Delay
 * Flight state 5: wait for ObjTimer,X to run out, then go to state 0 (speed up).
 *
 * After a slow-down the speed's counting bits are 0: the flyer stands still while it waits.
 */
void Flyer_State5Delay(u8 flyer_index /*X*/)
{
    if (ObjTimer[flyer_index] == 0)
        Flyer_ObjFlyingState[flyer_index] = FlyerState_SpeedUp;
}

/* The shared tail of the speed states: stopped (no counting bit), a random delay and state Delay; else
 * on to Flyer_CompareMaxSpeed. */
static void AfterSpeedChange(u8 flyer_index)
{
    u8 speed_bits = Flyer_ObjSpeed[flyer_index] & SpeedCountingBits;
    if (speed_bits != 0) {
        Flyer_CompareMaxSpeed(speed_bits, flyer_index);
        return;
    }
    ObjTimer[flyer_index] = (Random[flyer_index] & DelayTimeMask) | DelayTimeBase;
    Flyer_SetFlyingState(FlyerState_Delay, flyer_index);
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_State4SlowDown  bank 4 $B260                                          asm:Flyer_State4SlowDown
 * Flight state 4: lose 1 speed unit per frame; below $20 start a random delay and go to state 5.
 *
 * From top speed $A0 the slow-down takes $81 frames.
 */
void Flyer_State4SlowDown(u8 flyer_index /*X*/)
{
    Flyer_ObjSpeed[flyer_index]--;
    AfterSpeedChange(flyer_index);
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_State0SpeedUp  bank 4 $B266                                            asm:Flyer_State0SpeedUp
 * Flight state 0: gain 1 speed unit per frame; at the room's top speed go to state 1 (decide).
 *
 * A speed still below $20 after the increment takes the slow-down's ending instead (delay, state 5).
 */
void Flyer_State0SpeedUp(u8 flyer_index /*X*/)
{
    Flyer_ObjSpeed[flyer_index]++;
    AfterSpeedChange(flyer_index);
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_SetFlyingState  bank 4 $B27A                                          asm:Flyer_SetFlyingState
 * Stores A as the flight state of slot X and returns. Tail of the speed states; also jumped to.
 */
void Flyer_SetFlyingState(u8 flying_state /*A*/, u8 flyer_index /*X*/)
{
    Flyer_ObjFlyingState[flyer_index] = flying_state;
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_CompareMaxSpeed  bank 4 $B27E                                        asm:Flyer_CompareMaxSpeed
 * Tail of Flyer_State0SpeedUp and Flyer_State4SlowDown: A = speed AND $E0 (nonzero); state 1 once A >=
 * top speed.
 */
void Flyer_CompareMaxSpeed(u8 speed_bits /*A*/, u8 flyer_index /*X*/)
{
    if (speed_bits < FlyerMaxSpeedFrac)
        return;
    Flyer_SetFlyingState(FlyerState_Decide, flyer_index);
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_Move  bank 4 $B288                                                              asm:Flyer_Move
 * Moves a flyer 1 pixel along its 8-way direction whenever its position fraction overflows.
 *
 * The speed is one of 8 steps: $20 = 0.125 pixel a frame ... $E0 = 0.875; below $20 it does not move.
 * Each pixel is counted in Flyer_ObjDistTraveled and in the offsets. No tile test: only the room bounds,
 * after the move, stop a flyer.
 */
void Flyer_Move(u8 flyer_index /*X*/)
{
    u16 fraction = (Flyer_ObjSpeed[flyer_index] & SpeedCountingBits) + Flyer_ObjPosFrac[flyer_index];
    Flyer_ObjPosFrac[flyer_index] = (u8)fraction;
    if (fraction <= 0xFF)
        return;                              /* no carry: no pixel this frame */

    u8 dir = ObjDir[flyer_index];
    MoveDirBit = Dir_Right;
    if (dir & MoveDirBit) {
        ObjX[flyer_index]++;
        Flyer_ObjOffsetX[flyer_index]++;
    }
    MoveDirBit <<= 1;                        /* Dir_Left */
    if (dir & MoveDirBit) {
        ObjX[flyer_index]--;
        Flyer_ObjOffsetX[flyer_index]--;
    }
    MoveDirBit <<= 1;                        /* Dir_Down */
    if (dir & MoveDirBit) {
        ObjY[flyer_index]++;
        Flyer_ObjOffsetY[flyer_index]++;
    }
    MoveDirBit <<= 1;                        /* Dir_Up */
    if (dir & MoveDirBit) {
        ObjY[flyer_index]--;
        Flyer_ObjOffsetY[flyer_index]--;
    }

    Flyer_ObjDistTraveled[flyer_index]++;
    Flyer_BoundByRoom(flyer_index);
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_BoundByRoom  bank 4 $B2CD                                                asm:Flyer_BoundByRoom
 * Tests an 8-way mover against the room bounds and reverses its direction if it crossed one.
 *
 * The room bound tests zero MovingDir when the mover crossed a bound in a direction it faces; the
 * position is not put back. A Boulder is not tested against the top and bottom.
 */
void Flyer_BoundByRoom(u8 flyer_index /*X*/)
{
    MovingDir = ObjDir[flyer_index];
    Room_BoundDirHorizontally(flyer_index);
    if (ObjType[flyer_index] != Boulder)
        Room_BoundDirVertically(flyer_index);
    if (MovingDir != Dir_None)
        return;                              /* inlined here: asm:Flyer_BoundByRoom_Return */
    Dir_ReverseObjDir8(flyer_index);         /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Dir_ReverseObjDir8  bank 4 $B2E2                                              asm:Dir_ReverseObjDir8
 * Turns an 8-way mover around (180 degrees); a Moldorm head defers the turn instead.
 *
 * Gohma calls it directly.
 */
void Dir_ReverseObjDir8(u8 mover_index /*X*/)
{
    u8 reverse_index = (Dir_GetObjDir8Index(mover_index) + ReverseIndexOffset) & EightWayIndexMask;
    if (ObjType[mover_index] == Moldorm) {
        Moldorm_DeferBounce(mover_index, reverse_index);
        return;
    }
    ObjDir[mover_index] = Dir_EightWayDirs[reverse_index];
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_BoundByRoom_Return  bank 4 $B2F8                                  asm:Flyer_BoundByRoom_Return
 * Shared exit of Flyer_BoundByRoom and Dir_ReverseObjDir8.
 */
void Flyer_BoundByRoom_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Moldorm_DeferBounce  bank 4 $B2F9                                            asm:Moldorm_DeferBounce
 * Moldorm part of Dir_ReverseObjDir8: a head stores the reversed direction for its next turn.
 *
 * The other segments do nothing; ObjDir is not changed.
 */
void Moldorm_DeferBounce(u8 segment_index /*X*/, u8 reverse_index /*Y*/)
{
    if (segment_index != MoldormHeadA_Id && segment_index != MoldormHeadB_Id)
        return;                              /* inlined here: asm:Moldorm_DeferBounce_Return */
    Moldorm_ObjBounceDir[segment_index] = Dir_EightWayDirs[reverse_index];
}

/* ------------------------------------------------------------------------------------------------
 * Moldorm_DeferBounce_Return  bank 4 $B307                              asm:Moldorm_DeferBounce_Return
 * Shared exit of Moldorm_DeferBounce and Flyer_State2Chase.
 */
void Moldorm_DeferBounce_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_State2Chase  bank 4 $B308                                                asm:Flyer_State2Chase
 * Flight state 2: every $10 frames turn one step toward the chase target; then state 1.
 *
 * Runs only when ObjTimer is 0. The counter is decremented first: a counter of N gives N - 1 turns.
 */
void Flyer_State2Chase(u8 flyer_index /*X*/)
{
    if (ObjTimer[flyer_index] != 0)
        return;
    if (--Flyer_ObjTurns[flyer_index] != 0) {
        Flyer_State2Chase_DelayAndTurn(flyer_index);
        return;
    }
    Flyer_GoToState1Decide(flyer_index);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_GoToState1Decide  bank 4 $B311                                      asm:Flyer_GoToState1Decide
 * Sets flight state 1 (decide) for slot X. Shared by Flyer_State2Chase and Flyer_State3Wander.
 */
void Flyer_GoToState1Decide(u8 flyer_index /*X*/)
{
    Flyer_SetFlyingState(FlyerState_Decide, flyer_index);
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_State2Chase_DelayAndTurn  bank 4 $B316                      asm:Flyer_State2Chase_DelayAndTurn
 * Part of Flyer_State2Chase: starts the $10-frame delay, then falls into the turn.
 */
void Flyer_State2Chase_DelayAndTurn(u8 flyer_index /*X*/)
{
    ObjTimer[flyer_index] = TurnInterval;
    Dir_TurnObjTowardTarget8(flyer_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Dir_TurnObjTowardTarget8  bank 4 $B31A                                  asm:Dir_TurnObjTowardTarget8
 * Turns an 8-way mover at most one 45-degree step, toward the chase target when a test allows it.
 *
 * 1. The target's direction is the facing or 45 degrees either side: no change.
 * 2. Else the counter-clockwise neighbour, the facing, the clockwise neighbour are tried in that order:
 *    the first that shares a bit with the target's direction and passes the test of
 *    Dir_TurnObjTowardTarget8_TestCandidate becomes the direction.
 * 3. Else one step clockwise, toward the target or not (always so when the target is straight behind,
 *    or at the same position: target direction none).
 * The target is ChaseTargetX/Y, not always Link. Also used by Digdogger, Manhandla, Boulder and Tektite.
 */
void Dir_TurnObjTowardTarget8(u8 mover_index /*X*/)
{
    /* The direction toward the target: none on an axis where the coordinates are equal. */
    TargetDir = Dir_None;
    if (ChaseTargetX != ObjX[mover_index])
        TargetDir = ChaseTargetX > ObjX[mover_index] ? Dir_Right : Dir_Left;
    if (ChaseTargetY != ObjY[mover_index])
        TargetDir |= ChaseTargetY > ObjY[mover_index] ? Dir_Down : Dir_Up;

    /* Step 1: the clockwise neighbour, the facing, the counter-clockwise neighbour. */
    u8 index = Dir_GetObjDir8Index(mover_index) + 1;
    CandidatesLeft = CandidateCount;
    do {
        index &= EightWayIndexMask;
        if (Dir_EightWayDirs[index] == TargetDir)
            return;                          /* inlined here: asm:Dir_TurnObjTowardTarget8_Return */
        index--;
    } while (--CandidatesLeft != 0);

    /* Step 2, from the counter-clockwise neighbour. */
    CandidatesLeft = CandidateCount;
    Dir_TurnObjTowardTarget8_ScanCandidates(mover_index, index + 1);
}

/* ------------------------------------------------------------------------------------------------
 * Dir_TurnObjTowardTarget8_ScanCandidates  bank 4 $B359     asm:Dir_TurnObjTowardTarget8_ScanCandidates
 * Candidate loop of Dir_TurnObjTowardTarget8 (step 2).
 */
void Dir_TurnObjTowardTarget8_ScanCandidates(u8 mover_index /*X*/, u8 index /*Y*/)
{
    index &= EightWayIndexMask;
    u8 candidate = Dir_EightWayDirs[index];
    if (candidate & TargetDir) {
        Dir_TurnObjTowardTarget8_TestCandidate(candidate, mover_index, index);
        return;
    }
    Dir_TurnObjTowardTarget8_NextCandidate(mover_index, index);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Dir_TurnObjTowardTarget8_NextCandidate  bank 4 $B364       asm:Dir_TurnObjTowardTarget8_NextCandidate
 * Advances to the next candidate (one step clockwise); after the third, turns clockwise.
 */
void Dir_TurnObjTowardTarget8_NextCandidate(u8 mover_index /*X*/, u8 index /*Y*/)
{
    index++;
    if (--CandidatesLeft != 0) {
        Dir_TurnObjTowardTarget8_ScanCandidates(mover_index, index);
        return;
    }
    /* Step 3: no candidate passed; index is the facing + 2: back one, a step clockwise. */
    Dir_SetObjDir8FromIndex(mover_index, index - 1);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Dir_SetObjDir8FromIndex  bank 4 $B36A                                    asm:Dir_SetObjDir8FromIndex
 * Sets ObjDir,X to Dir_EightWayDirs[Y]. Also the tail of Dir_TurnObjRandomly8.
 */
void Dir_SetObjDir8FromIndex(u8 mover_index /*X*/, u8 index /*Y*/)
{
    ObjDir[mover_index] = Dir_EightWayDirs[index];
}

/* ------------------------------------------------------------------------------------------------
 * Dir_TurnObjTowardTarget8_Return  bank 4 $B36F                    asm:Dir_TurnObjTowardTarget8_Return
 * Shared exit of Dir_TurnObjTowardTarget8.
 */
void Dir_TurnObjTowardTarget8_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Dir_TurnObjTowardTarget8_TestCandidate  bank 4 $B370       asm:Dir_TurnObjTowardTarget8_TestCandidate
 * Test of step 2 in Dir_TurnObjTowardTarget8: A = candidate direction, [00] = target direction.
 *
 * The candidate is taken only if (candidate OR target) < 7: neither may hold up, and the two may not hold
 * left and right between them. So a flyer never takes this path toward a target above it: it then
 * turns clockwise (step 3).
 */
void Dir_TurnObjTowardTarget8_TestCandidate(u8 candidate /*A*/, u8 mover_index /*X*/, u8 index /*Y*/)
{
    if ((candidate | TargetDir) >= CandidateRejectedFrom) {
        Dir_TurnObjTowardTarget8_NextCandidate(mover_index, index);
        return;
    }
    Dir_SetObjDir8FromIndex(mover_index, index);
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_State3Wander  bank 4 $B378                                              asm:Flyer_State3Wander
 * Flight state 3: every $10 frames turn at random (Dir_TurnObjRandomly8); then state 1.
 *
 * Same timing as Flyer_State2Chase: a counter of N gives N - 1 turns $10 frames apart.
 */
void Flyer_State3Wander(u8 flyer_index /*X*/)
{
    if (ObjTimer[flyer_index] != 0)
        return;                              /* inlined here: asm:Dir_GetObjDir8Index_Return */
    if (--Flyer_ObjTurns[flyer_index] == 0) {
        Flyer_GoToState1Decide(flyer_index);
        return;
    }
    ObjTimer[flyer_index] = TurnInterval;
    Dir_TurnObjRandomly8(flyer_index);       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Dir_TurnObjRandomly8  bank 4 $B388                                          asm:Dir_TurnObjRandomly8
 * Turns an 8-way mover one 45-degree step clockwise, counter-clockwise, or not at all, at random.
 *
 * Also used by Digdogger and Manhandla.
 */
void Dir_TurnObjRandomly8(u8 mover_index /*X*/)
{
    u8 index = Dir_GetObjDir8Index(mover_index);
    u8 roll = Random[mover_index + 1];
    if (roll < NoTurnRoll)
        index += roll >= ClockwiseRoll ? 1 : -1;
    Dir_SetObjDir8FromIndex(mover_index, index & EightWayIndexMask);
}

/* ------------------------------------------------------------------------------------------------
 * Dir_GetObjDir8Index  bank 4 $B39F                                            asm:Dir_GetObjDir8Index
 * Finds the 8-way index (0-7, clockwise from up) of an object's direction in Dir_EightWayDirs.
 *
 * 0 (up) when ObjDir is none or not one of the 8.
 */
u8 Dir_GetObjDir8Index(u8 mover_index /*X*/)  /* returns Y */
{
    for (s8 index = EightWayIndexMask; index >= 0; index--)
        if (ObjDir[mover_index] == Dir_EightWayDirs[index])
            return index;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Dir_GetObjDir8Index_Return  bank 4 $B3AC                              asm:Dir_GetObjDir8Index_Return
 * Shared exit of Dir_GetObjDir8Index and Flyer_State3Wander.
 */
void Dir_GetObjDir8Index_Return(void)
{
}

/* bank4/moldorm.c: src/bank4/moldorm.asm as pseudo-C.
 *
 * The Moldorm: two worms of five segments (slots 1-5, head MoldormHeadA_Id; slots 6-$0A, head
 * MoldormHeadB_Id). Only the heads steer, with the flyer chase and wander routines; each time a head's
 * timer is rearmed (every MoldormStepTime frames), every segment takes the direction of the one ahead, so
 * the body follows the head's path. Killing any segment kills the worm's tail instead.
 */
#include "../zelda.h"

#define MoldormStepTime        0x10    /* a head's ObjTimer at each turn and state change */
#define MoldormSegmentHP       0x20    /* a killed segment lives on with this HP */
#define MoldormTile            0x44    /* every segment is one sprite of this tile */
#define MoldormSpriteAttr      0x02    /* palette row 6 */
#define MoldormTailTimer       0x11    /* given to the dying tail; never read */
#define MoldormTurnsPerState   8       /* 7 turns, a state lasts $80 frames */
#define ChaseRoll              0x40    /* a head chases when Random >= this (3 in 4), else wanders */
#define WormSegmentsBehindHead 4

/* The first slot of the second worm. */
#define MoldormWormB_FirstSlot 0x06

/* Scratch bytes. */
#define SpriteAttr      Tmp[0x03]   /* Anim_WriteSprite: the sprite's attributes */
#define SegmentsLeft    Tmp[0x00]   /* Moldorm_PropagateDirs: the loop's count, 0 at the end */

/* ------------------------------------------------------------------------------------------------
 * Moldorm_Update  bank 4 $9498                                                     asm:Moldorm_Update
 * Updates one Moldorm segment: move, draw, collide; on death hands the death to the worm's tail.
 *
 * segment_index = object slot (1-$0A). A segment with no direction has not left the start point: nothing
 * happens. The clock stops all movement; a stun does not. Collisions never turn or delay a segment. On a
 * kill, the worm's tail (its lowest slot still of type Moldorm) dies instead, as a DeadDummy where the hit
 * landed, and the hit segment lives on with MoldormSegmentHP (the damage the tail had taken is forgotten);
 * when the tail is the head itself, the head dies as a Moldorm.
 */
void Moldorm_Update(u8 segment_index /*X*/)  /* clobbers X */
{
    if (ObjDir[segment_index] == Dir_None)
        return;

    if (InvClock == 0) {
        Moldorm_ControlFlight(segment_index);
        Flyer_Move(segment_index);
    }

    /* Anim_WriteSprite cycles the palette instead while the invincibility timer runs. */
    SpriteAttr = MoldormSpriteAttr;
    Anim_WriteSprite(MoldormTile, segment_index);

    u8 dir = ObjDir[segment_index];
    u8 timer = ObjTimer[segment_index];
    u8 unused_y;
    Collision_CheckMonsterVsWeaponsAndLink(&segment_index, &unused_y);
    ObjTimer[segment_index] = timer;
    ObjDir[segment_index] = dir;

    if (ObjMetastate[segment_index] == Metastate_Normal)
        return;                                          /* still alive */

    ObjHP[segment_index] = MoldormSegmentHP;
    Obj_PlayBossDeathCryAndResetShove(segment_index);

    /* The tail: the lowest slot of this segment's worm still of type Moldorm (this one at the latest). */
    u8 tail = segment_index < MoldormWormB_FirstSlot ? FirstMonster_Id : MoldormWormB_FirstSlot;
    while (ObjType[tail] != Moldorm)
        tail++;

    ObjTimer[tail] = MoldormTailTimer;
    /* The death sparkle appears where the hit landed. */
    ObjInvincibilityTimer[tail] = ObjInvincibilityTimer[segment_index];
    ObjX[tail] = ObjX[segment_index];
    ObjY[tail] = ObjY[segment_index];

    if (tail == MoldormHeadA_Id || tail == MoldormHeadB_Id)
        return;                         /* the worm's last segment: the head dies as a Moldorm */

    ObjType[tail] = DeadDummy;           /* starts its death on its next update */
    Obj_ResetMetastate(segment_index);   /* this segment lives on */
}

/* ------------------------------------------------------------------------------------------------
 * Moldorm_ControlFlight  bank 4 $9502                                       asm:Moldorm_ControlFlight
 * Runs the flight routine for the segment's flying state (0-2 chase, 3 wander).
 *
 * A Moldorm holds only states 1 (left by the flyer routines when the turns run out, replaced in the same
 * update), FlyerState_Chase and FlyerState_Wander.
 */
void Moldorm_ControlFlight(u8 segment_index /*X*/)
{
    switch (TableJump(Flyer_ObjFlyingState[segment_index], Moldorm_ControlFlight_JumpTable)) {
    case FlyerState_SpeedUp:   /* never set for a Moldorm */
    case FlyerState_Decide:
    case FlyerState_Chase:  Moldorm_Chase(segment_index);  break;
    case FlyerState_Wander: Moldorm_Wander(segment_index); break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Moldorm_Chase  bank 4 $9510                                                       asm:Moldorm_Chase
 * Flying states 0-2 of a Moldorm head: turn toward the chase target every $10 frames.
 *
 * Any segment but a head returns. Flyer_State2Chase does nothing while ObjTimer runs; at 0 it uses up a
 * turn: with turns left it rearms the timer and turns, else it sets flying state 1 and leaves the timer 0.
 */
void Moldorm_Chase(u8 segment_index /*X*/)
{
    if (segment_index != MoldormHeadA_Id && segment_index != MoldormHeadB_Id)
        return;                                 /* inlined here: asm:Moldorm_PropagateDirs_Return */
    u8 head_index = segment_index;

    Flyer_State2Chase(head_index);
    if (ObjTimer[head_index] != 0) {
        Moldorm_PropagateDirs(head_index);      /* only when the timer was just rearmed */
        return;
    }
    Moldorm_ChangeFlyingState(head_index);      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Moldorm_ChangeFlyingState  bank 4 $951F                               asm:Moldorm_ChangeFlyingState
 * Timer = 0, so the flying state has ended: picks a new state and rearms the timer to $10 frames.
 *
 * The directions pass down the worm only once the slot below the head has a direction: this holds the
 * body back for the first MoldormStepTime frames after the head's first state choice.
 */
void Moldorm_ChangeFlyingState(u8 head_index /*X*/)
{
    Moldorm_DecideFlightState(head_index);
    ObjTimer[head_index] = MoldormStepTime;
    if (ObjDir[head_index - 1] != Dir_None)
        Moldorm_PropagateDirs(head_index);
}

/* ------------------------------------------------------------------------------------------------
 * Moldorm_Wander  bank 4 $952B                                                     asm:Moldorm_Wander
 * Flying state 3 of a Moldorm head: turn at random every $10 frames.
 *
 * Any segment but a head returns. After Flyer_State3Wander: timer MoldormStepTime = a turn was just made;
 * 0 = the state ended; anything else is the wait between turns.
 */
void Moldorm_Wander(u8 segment_index /*X*/)
{
    if (segment_index != MoldormHeadA_Id && segment_index != MoldormHeadB_Id)
        return;                                 /* inlined here: asm:Moldorm_PropagateDirs_Return */
    u8 head_index = segment_index;

    Flyer_State3Wander(head_index);
    if (ObjTimer[head_index] == 0) {
        Moldorm_ChangeFlyingState(head_index);
        return;
    }
    Moldorm_PropagateDirs(head_index);          /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Moldorm_PropagateDirs  bank 4 $953A                                       asm:Moldorm_PropagateDirs
 * Once per $10 frames (head's timer = $10): each segment takes the direction of the one ahead.
 *
 * A bounce off the room boundary deferred by Moldorm_DeferBounce becomes the head's direction now. Then,
 * from the worm's tail end up, each slot takes the old direction of the slot above it as its old
 * direction and its facing; the head's direction becomes its old direction.
 */
void Moldorm_PropagateDirs(u8 head_index /*X*/)
{
    if (ObjTimer[head_index] != MoldormStepTime)
        return;

    if (Moldorm_ObjBounceDir[head_index] != Dir_None) {
        ObjDir[head_index] = Moldorm_ObjBounceDir[head_index];
        Moldorm_ObjBounceDir[head_index] = Dir_None;
    }

    u8 slot = head_index == MoldormHeadA_Id ? FirstMonster_Id : MoldormWormB_FirstSlot;
    for (SegmentsLeft = WormSegmentsBehindHead; SegmentsLeft != 0; SegmentsLeft--, slot++) {
        u8 dir_ahead = Moldorm_ObjOldDir[slot + 1];
        Moldorm_ObjOldDir[slot] = dir_ahead;
        ObjDir[slot] = dir_ahead;
    }

    Moldorm_ObjOldDir[head_index] = ObjDir[head_index];
}

/* ------------------------------------------------------------------------------------------------
 * Moldorm_DecideFlightState  bank 4 $956C                               asm:Moldorm_DecideFlightState
 * Picks a Moldorm head's next flying state: 2 (chase) if Random,X >= $40, else 3 (wander); 8 turns.
 */
void Moldorm_DecideFlightState(u8 head_index /*X*/)
{
    Flyer_ObjFlyingState[head_index] = Random[head_index] >= ChaseRoll ? FlyerState_Chase : FlyerState_Wander;
    Flyer_ObjTurns[head_index] = MoldormTurnsPerState;
}

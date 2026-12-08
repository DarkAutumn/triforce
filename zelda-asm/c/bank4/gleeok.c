/* bank4/gleeok.c: src/bank4/gleeok.asm as pseudo-C.
 *
 * Gleeok (types $42-$45, 1 to 4 necks; Gleeok itself is slot 1). Every frame each living neck is copied
 * from its arrays into object slots 1-6 (slot 1 the base, slot 5 the head), bent, its head moved and
 * perhaps shooting, drawn and hit-tested, and copied back. ObjHP and ObjInvincibilityTimer of slot 5 are
 * not copied: all attached heads share them. A neck moves only on frames where FrameCounter AND 3 is its
 * index. Also the cut-off flying head (type $46), which cannot be hurt.
 *
 * The neck's bending: spacing limits per axis from a quarter of the head-to-base distance (tier 1 at most
 * 4, tier 2 = tier 1 + 4, tier 3 = tier 2 + 4 at most $B); each segment pulled within tier 3 of the one
 * below it; the middle ones spread or gathered (Gleeok_StretchNeck); stepped toward evenly spaced points;
 * kept between their neighbours vertically.
 */
#include "../zelda.h"

#define FirstGleeokType       0x42   /* the one-necked Gleeok: neck indexes 0 to type - $42 */
#define NeckLength            6      /* bytes of each neck array: segments (slots 1-6), head block */
#define Head_Id               0x05   /* the head of the neck being updated */
#define NeckMoveFrameMask     0x03   /* a neck moves when FrameCounter AND this = its index */
#define ShootRoll             0x20   /* Random below this: a fireball (1 in 8) */
#define FireballSlot_Id       0x0B   /* Fireball_Shoot takes the highest free slot: one Gleeok fireball at a time */
#define FlyingHeadAnimFrames  1      /* its image changes every frame */
#define FlyingHeadChaseRoll   0xD0   /* Random+1 below this: chase (13 in 16), else wander */
#define FlyingHeadEvenPixel   0x01   /* it shoots on frames its distance flown is even */

#define SegmentStep           2      /* pixels a segment moves when pulled, spread or gathered */
#define LimitAxisX            0
#define LimitAxisY            1
#define PrimaryLimitMax       4
#define LimitTierStep         4
#define SecondaryLimitMax     8
#define TertiaryLimitMax      0x0B
#define LastLowerPair         3      /* pairs (slot 1+i, slot 2+i), i = 0-3: the head against slot 4 */
#define MiddleSegments        3      /* slots 2-4 */
#define TopMiddleSegment      2      /* slot 4 */
#define VerticalLimitStep     3      /* Gleeok_StretchNeck's index: + 1 per horizontal tier, + 3 per vertical */
#define RandomVerticalBit     0x80   /* Random[0] bit 7 set: the vertical way, else the horizontal */

/* Gleeok_StretchNeck's handlers, by index. */
#define Stretch_Expand            0
#define Stretch_IgnoreH1          1
#define Stretch_ContractXH2       2
#define Stretch_IgnoreV1          3
#define Stretch_IgnoreH1V1        4
#define Stretch_ContractXH2V1     5
#define Stretch_ContractYV2       6
#define Stretch_ContractYH1V2     7
#define Stretch_ContractXOrY      8

/* Scratch bytes: the current neck's arrays (Gleeok_FetchNeckAddrs). */
#define NeckXsPtr       0x00         /* [00:01] (W16) */
#define NeckYsPtr       0x02         /* [02:03] */
#define HeadInfoPtr     0x04         /* [04:05] */
#define MovingNeck      Tmp[0x00]    /* the neck that moves this frame: FrameCounter AND 3 */

/* ------------------------------------------------------------------------------------------------
 * Gleeok_UpdateFlyingHead  bank 4 $A477                                    asm:Gleeok_UpdateFlyingHead
 * Updates a cut-off flying Gleeok head (type $46): flies, may shoot a fireball, draws, harms Link.
 *
 * head_index = 7 + its neck. It shoots on frames its distance flown is even, on a roll of 1 in 8, when
 * slot $0B is free. It cannot be killed: a hit still lowers ObjHP (and the kill is counted when the HP
 * runs out), but the death, the knockback and the invincibility are undone every frame.
 */
void Gleeok_UpdateFlyingHead(u8 head_index /*X*/)  /* clobbers X */
{
    Gleeok_ControlFlyingHeadFlight(head_index);
    Flyer_Move(head_index);

    bool even_pixel = (Flyer_ObjDistTraveled[head_index] & FlyingHeadEvenPixel) == 0;
    if (even_pixel && Random[head_index + 1] < ShootRoll && ObjType[FireballSlot_Id] == 0) {
        u8 fireball_index;
        Fireball_Shoot(BossFireball, &head_index, &fireball_index);
    }

    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(FlyingHeadAnimFrames, head_index);
    head_index = Anim_DrawObjectMirrored(ObjAnimFrame[head_index], head_index);
    u8 unused_y = Unused;                    /* Y is only handed back */
    Collision_CheckMonsterVsWeaponsAndLink(&head_index, &unused_y);

    /* Undo any hit: alive, no shove, no invincibility (Obj_ResetMetastate hands back 0). */
    u8 zero = Obj_ResetMetastate(head_index);
    Shove_SetDirAndDistance(zero, head_index);
    ObjInvincibilityTimer[head_index] = zero;
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_ControlFlyingHeadFlight  bank 4 $A4AC                      asm:Gleeok_ControlFlyingHeadFlight
 * Runs the flying Gleeok head's current flight state.
 *
 * No slow-down and no rest: speed up, then chase or wander for good.
 */
void Gleeok_ControlFlyingHeadFlight(u8 head_index /*X*/)
{
    switch (TableJump(Flyer_ObjFlyingState[head_index], Gleeok_FlyingHeadFlight_JumpTable)) {
    case FlyerState_SpeedUp: Flyer_State0SpeedUp(head_index);         break;
    case FlyerState_Decide:  Flyer_GleeokHeadDecideState(head_index); break;
    case FlyerState_Chase:   Flyer_State2Chase(head_index);           break;
    case FlyerState_Wander:  Flyer_State3Wander(head_index);          break;
    /* No default: the state is 0-3. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_GleeokHeadDecideState  bank 4 $A4BA                            asm:Flyer_GleeokHeadDecideState
 * Flying Gleeok head flight state 1: picks chase (Random+1,X < $D0) or wander; turn counter 6.
 */
void Flyer_GleeokHeadDecideState(u8 head_index /*X*/)
{
    u8 state = Random[head_index + 1] < FlyingHeadChaseRoll ? FlyerState_Chase : FlyerState_Wander;
    Flyer_SetStateAndTurns(head_index, state);
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_Update  bank 4 $A4DE                                                        asm:Gleeok_Update
 * Updates Gleeok (types $42-$45): draws the body, then moves, draws and hit-tests every living neck.
 *
 * Necks from (type of slot 1 - $42) down to 0; a neck whose bit is set in GleeokDeadNeckMask is skipped.
 * The moving neck's head (slot 5) shoots on a roll of 1 in 8 (Random[5]) when slot $0B is free.
 */
void Gleeok_Update(void)  /* clobbers X */
{
    Gleeok_DrawBody();
    GleeokCurNeck = ObjType[1] - FirstGleeokType;

    do {
        if (Util_BitMasks[GleeokCurNeck] & GleeokDeadNeckMask)
            continue;                        /* its head was cut off */

        /* asm:Gleeok_Update@LoadNeckBytes */
        u8 neck_index, last_byte;
        Gleeok_FetchNeckAddrs(&neck_index, &last_byte);
        for (s8 k = NeckLength - 1; k >= 0; k--) {
            ObjX[1 + k] = MEM[(u16)(W16(NeckXsPtr) + k)];
            ObjY[1 + k] = MEM[(u16)(W16(NeckYsPtr) + k)];
            Gleeok_CurHeadInfo[k] = MEM[(u16)(W16(HeadInfoPtr) + k)];
        }

        MovingNeck = FrameCounter & NeckMoveFrameMask;
        if (neck_index == MovingNeck) {
            Gleeok_MoveNeck();
            Gleeok_MoveHead();
            if (Random[Head_Id] < ShootRoll && ObjType[FireballSlot_Id] == 0) {
                u8 shooter_index = Head_Id, fireball_index;
                Fireball_Shoot(BossFireball, &shooter_index, &fireball_index);   /* from the head */
            }
        }

        /* Every living neck, every frame: slots 5 to 1 drawn, the head and the base hit-tested. */
        Gleeok_DrawNeckAndCheckCollisions();

        /* asm:Gleeok_Update@SaveNeckBytes */
        Gleeok_FetchNeckAddrs(&neck_index, &last_byte);
        for (s8 k = NeckLength - 1; k >= 0; k--) {
            MEM[(u16)(W16(NeckXsPtr) + k)] = ObjX[1 + k];
            MEM[(u16)(W16(NeckYsPtr) + k)] = ObjY[1 + k];
            MEM[(u16)(W16(HeadInfoPtr) + k)] = Gleeok_CurHeadInfo[k];
        }
    } while ((s8)--GleeokCurNeck >= 0);
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_FetchNeckAddrs  bank 4 $A54D                                      asm:Gleeok_FetchNeckAddrs
 * Loads the addresses of the current neck's X, Y and head movement arrays.
 *
 * *neck_index = GleeokCurNeck; *last_byte = 5, where the callers' copies start.
 */
void Gleeok_FetchNeckAddrs(u8 *neck_index /*X*/, u8 *last_byte /*Y*/)
{
    u8 neck = GleeokCurNeck;
    SetW16(NeckXsPtr, Gleeok_NeckXAddrsLo[neck] | Gleeok_NeckXAddrsHi[neck] << 8);
    SetW16(NeckYsPtr, Gleeok_NeckYAddrsLo[neck] | Gleeok_NeckYAddrsHi[neck] << 8);
    SetW16(HeadInfoPtr, Gleeok_NeckHeadInfoAddrsLo[neck] | Gleeok_NeckHeadInfoAddrsHi[neck] << 8);
    *neck_index = neck;
    *last_byte = NeckLength - 1;
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_MoveNeck_DivideBy4Unsigned  bank 4 $A571                  asm:Gleeok_MoveNeck_DivideBy4Unsigned
 * Gleeok_MoveNeck branches here when the head is not left of the base: A = distance / 4.
 */
void Gleeok_MoveNeck_DivideBy4Unsigned(u8 distance /*A*/)  /* clobbers X */
{
    Gleeok_MoveNeck_StoreRefDistance(distance >> 2, false);   /* the shift leaves N clear */
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_MoveNeck  bank 4 $A576                                                    asm:Gleeok_MoveNeck
 * Bends the current neck (object slots 1-5) so its segments follow the head.
 *
 * Runs for the moving neck, before Gleeok_MoveHead. The base (slot 1) never moves.
 */
void Gleeok_MoveNeck(void)  /* clobbers X */
{
    /* The signed horizontal distance from the base to the head, divided by 4 toward 0. */
    u8 distance = ObjX[Head_Id] - ObjX[1];
    if (!(distance & 0x80)) {
        Gleeok_MoveNeck_DivideBy4Unsigned(distance);
        return;
    }
    u8 quarter = Math_Negate(Math_Negate(distance) >> 2);
    Gleeok_MoveNeck_StoreRefDistance(quarter, quarter & 0x80);   /* falls in, N as Math_Negate leaves it */
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_MoveNeck_StoreRefDistance  bank 4 $A585                    asm:Gleeok_MoveNeck_StoreRefDistance
 * Both paths of Gleeok_MoveNeck join here with A = signed (head X - base X) / 4.
 *
 * quarter_x = that signed quarter distance, the spacing of the reference points; negative = its sign.
 */
void Gleeok_MoveNeck_StoreRefDistance(u8 quarter_x /*A*/, bool negative /*N*/)  /* clobbers X */
{
    GleeokSignedRefSegmentDistance = quarter_x;
    Gleeok_CalcSegmentLimits(Math_Abs(quarter_x, negative), LimitAxisX);
    u8 dy = ObjY[Head_Id] - ObjY[1];
    Gleeok_CalcSegmentLimits(Math_Abs(dy, dy & 0x80) >> 2, LimitAxisY);

    /* Each segment (slots 2-5, the head too) within the tier 3 limit of the one below it: else 2 pixels
     * toward it on that axis. */
    for (u8 pair = 0; pair != LastLowerPair + 1; pair++) {
        u8 dx = ObjX[1 + pair] - ObjX[2 + pair];
        if (Math_Abs(dx, dx & 0x80) >= GleeokTertiarySegmentLimits[LimitAxisX]) {
            u8 x = ObjX[2 + pair];
            ObjX[2 + pair] = x < ObjX[1 + pair] ? x + SegmentStep : x - SegmentStep;
        }
        u8 dy_pair = ObjY[1 + pair] - ObjY[2 + pair];
        if (Math_Abs(dy_pair, dy_pair & 0x80) >= GleeokTertiarySegmentLimits[LimitAxisY]) {
            u8 y = ObjY[2 + pair];
            ObjY[2 + pair] = y < ObjY[1 + pair] ? y + SegmentStep : y - SegmentStep;
        }
    }

    /* Spread or gather slots 2-4 against the next one toward the head. */
    for (u8 middle = 0; middle < MiddleSegments; middle++)
        Gleeok_StretchNeck(middle);

    /* X of slots 4 down to 2 one pixel toward its reference point, base X + spacing * (middle + 1).
     * On its point a segment still moves right. */
    for (s8 middle = TopMiddleSegment; middle >= 0; middle--) {
        u8 reference = ObjX[1];
        for (s8 k = middle; k >= 0; k--)
            reference += GleeokSignedRefSegmentDistance;
        u8 x = ObjX[2 + middle];
        ObjX[2 + middle] = reference >= x ? x + 1 : x - 1;
    }

    /* Y of slots 4 and 3: above both neighbours (smaller Y), 1 down; at or below both, 1 up. */
    for (s8 k = 1; k >= 0; k--) {
        u8 y = ObjY[3 + k];
        if (y < ObjY[2 + k]) {
            if (y < ObjY[4 + k])
                ObjY[3 + k]++;
        } else if (y >= ObjY[2 + k] && y >= ObjY[4 + k]) {    /* the first test is always true here */
            ObjY[3 + k]--;
        }
    }
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_CalcSegmentLimits  bank 4 $A621                                  asm:Gleeok_CalcSegmentLimits
 * Derives the three neck segment spacing limits of one axis from a quarter head-to-base distance.
 *
 * The cap of the secondary limit is never reached, since the primary is at most 4.
 */
void Gleeok_CalcSegmentLimits(u8 quarter_distance /*A*/, u8 axis /*X*/)
{
    u8 limit = quarter_distance >= PrimaryLimitMax ? PrimaryLimitMax : quarter_distance;
    GleeokPrimarySegmentLimits[axis] = limit;
    limit += LimitTierStep;
    if (limit >= SecondaryLimitMax)
        limit = SecondaryLimitMax;
    GleeokSecondarySegmentLimits[axis] = limit;
    limit += LimitTierStep;
    if (limit >= TertiaryLimitMax)
        limit = TertiaryLimitMax;
    GleeokTertiarySegmentLimits[axis] = limit;
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_StretchNeck  bank 4 $A643                                              asm:Gleeok_StretchNeck
 * Moves one middle neck segment 2 pixels away from or toward the next segment, or leaves it.
 *
 * middle = 0-2: the segment in slot 2 + middle, against slot 3 + middle. The handler index counts the
 * horizontal limits the horizontal distance reaches (+1 each) and the vertical ones the vertical distance
 * reaches (+3 each). Quirk kept: the horizontal distance is slot 3 + middle's X minus itself, 0: the
 * horizontal count is 1 only when the primary limit is 0, and never 2, so the X contractions never run.
 */
void Gleeok_StretchNeck(u8 middle /*X*/)
{
    u8 index = 0;
    u8 dx = ObjX[3 + middle] - ObjX[3 + middle];
    u8 distance = Math_Abs(dx, dx & 0x80);
    if (distance >= GleeokPrimarySegmentLimits[LimitAxisX])
        index++;
    if (distance >= GleeokSecondarySegmentLimits[LimitAxisX])
        index++;
    u8 dy = ObjY[3 + middle] - ObjY[2 + middle];
    distance = Math_Abs(dy, dy & 0x80);
    if (distance >= GleeokPrimarySegmentLimits[LimitAxisY])
        index += VerticalLimitStep;
    if (distance >= GleeokSecondarySegmentLimits[LimitAxisY])
        index += VerticalLimitStep;

    switch (TableJump(index, Gleeok_StretchNeck_JumpTable)) {
    case Stretch_Expand:        Gleeok_ExpandSegment(middle);       break;   /* close on both axes: apart */
    case Stretch_IgnoreH1:
    case Stretch_IgnoreV1:
    case Stretch_IgnoreH1V1:    Gleeok_IgnoreSegment();             break;
    case Stretch_ContractXH2:
    case Stretch_ContractXH2V1: Gleeok_ContractSegmentX(middle);    break;   /* never */
    case Stretch_ContractYV2:
    case Stretch_ContractYH1V2: Gleeok_ContractSegmentY(middle);    break;   /* too far vertically: closer */
    case Stretch_ContractXOrY:  Gleeok_ContractSegmentXOrY(middle); break;   /* never */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_ExpandSegment  bank 4 $A687                                          asm:Gleeok_ExpandSegment
 * Moves a neck segment 2 pixels away from the next segment, horizontally or vertically at random.
 *
 * Vertically: +2 if this segment's Y is greater than the next one's, else -2 (also when equal).
 */
void Gleeok_ExpandSegment(u8 middle /*X*/)
{
    if (!(Random[0] & RandomVerticalBit)) {
        Gleeok_ExpandSegmentX(middle);
        return;
    }
    u8 y = ObjY[2 + middle];
    u8 plus_two = y + SegmentStep;
    if (y == ObjY[3 + middle] || y < ObjY[3 + middle])
        Gleeok_StepSegmentYMinus2(middle, plus_two);
    else
        Gleeok_StoreSegmentY(middle, plus_two);
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_StepSegmentYMinus2  bank 4 $A696                                asm:Gleeok_StepSegmentYMinus2
 * Shared tail: turns the prepared segment Y + 2 into segment Y - 2.
 */
void Gleeok_StepSegmentYMinus2(u8 middle /*X*/, u8 plus_two /*Y*/)
{
    Gleeok_StoreSegmentY(middle, plus_two - 2 * SegmentStep);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_StoreSegmentY  bank 4 $A69A                                          asm:Gleeok_StoreSegmentY
 * Shared tail: stores the Y register as the Y of the segment in slot 2+X.
 */
void Gleeok_StoreSegmentY(u8 middle /*X*/, u8 y /*Y*/)
{
    ObjY[2 + middle] = y;
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_IgnoreSegment  bank 4 $A69C                                          asm:Gleeok_IgnoreSegment
 * Segment handler that does nothing (also the return of the handlers above).
 */
void Gleeok_IgnoreSegment(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_ContractSegmentY  bank 4 $A69D                                    asm:Gleeok_ContractSegmentY
 * Moves a neck segment 2 pixels toward the next segment vertically.
 *
 * +2 if this segment's Y is less than or equal to the next one's, else -2.
 */
void Gleeok_ContractSegmentY(u8 middle /*X*/)
{
    u8 y = ObjY[2 + middle];
    u8 plus_two = y + SegmentStep;
    if (y <= ObjY[3 + middle])
        Gleeok_StoreSegmentY(middle, plus_two);
    else
        Gleeok_StepSegmentYMinus2(middle, plus_two);
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_ExpandSegmentX  bank 4 $A6AA                                        asm:Gleeok_ExpandSegmentX
 * Horizontal half of Gleeok_ExpandSegment: X + 2 if this segment's X >= the next one's, else - 2.
 */
void Gleeok_ExpandSegmentX(u8 middle /*X*/)
{
    u8 x = ObjX[2 + middle];
    u8 plus_two = x + SegmentStep;
    if (x >= ObjX[3 + middle])
        Gleeok_StoreSegmentX(middle, plus_two);
    else
        Gleeok_StepSegmentXMinus2(middle, plus_two);
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_ContractSegmentX  bank 4 $A6B5                                    asm:Gleeok_ContractSegmentX
 * Moves a neck segment 2 pixels toward the next segment horizontally.
 *
 * +2 if this segment's X is less than the next one's, else -2. Never reached through the stretch table.
 */
void Gleeok_ContractSegmentX(u8 middle /*X*/)
{
    u8 x = ObjX[2 + middle];
    u8 plus_two = x + SegmentStep;
    if (x < ObjX[3 + middle]) {
        Gleeok_StoreSegmentX(middle, plus_two);
        return;
    }
    Gleeok_StepSegmentXMinus2(middle, plus_two);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_StepSegmentXMinus2  bank 4 $A6BE                                asm:Gleeok_StepSegmentXMinus2
 * Shared tail: turns the prepared segment X + 2 into segment X - 2.
 */
void Gleeok_StepSegmentXMinus2(u8 middle /*X*/, u8 plus_two /*Y*/)
{
    Gleeok_StoreSegmentX(middle, plus_two - 2 * SegmentStep);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_StoreSegmentX  bank 4 $A6C2                                          asm:Gleeok_StoreSegmentX
 * Shared tail: stores the Y register as the X of the segment in slot 2+X.
 */
void Gleeok_StoreSegmentX(u8 middle /*X*/, u8 x /*Y*/)
{
    ObjX[2 + middle] = x;
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_ContractSegmentXOrY  bank 4 $A6C5                              asm:Gleeok_ContractSegmentXOrY
 * Moves a neck segment toward the next one, horizontally or vertically at random.
 *
 * Never reached (stretch index 8).
 */
void Gleeok_ContractSegmentXOrY(u8 middle /*X*/)
{
    if (!(Random[0] & RandomVerticalBit))
        Gleeok_ContractSegmentX(middle);
    else
        Gleeok_ContractSegmentY(middle);
}

/* bank4/dodongo.c: asm/bank4/dodongo.asm as pseudo-C.
 *
 * The Dodongo (types $31, $32): it walks as a wanderer, swallows a ticking bomb that lies in its mouth and
 * bloats, is stunned by a blast near it, and dies two ways: the second bomb it swallows, or one touch of
 * the extended sword while stunned. Facing left or right it is 32 pixels wide (ObjX is its left end) and
 * its collisions are checked for two 16-pixel boxes. HP plays no part.
 *
 * ObjState: walking, bloated (Dodongo_ObjBloatedSubstate 0-4), stunned.
 */
#include "../zelda.h"

#define DodongoState_Walking    0
#define DodongoState_Bloated    1
#define DodongoState_Stunned    2

#define Bloated_FirstWait       0     /* $20 frames; counts the bomb */
#define Bloated_SecondWait      1     /* $40 frames, drawn bloated */
#define Bloated_DyingWait       2     /* $40 frames, drawn flickering (second bomb only) */
#define Bloated_Die             3
#define Bloated_End             4     /* back to walking */
#define BombsToKill             2

#define HalfWidth               0x10  /* each of the two boxes, and the walk's shift */
#define WalkShiftDirs           (Dir_Right | Dir_Down | Dir_Up)   /* all but left walk from ObjX + $10 */
#define DodongoTurnRate         0x20  /* 33 chances in 256 */
#define LeftLimitX              0x20  /* found left of this after the walk: face right */
#define StunTime                0x20  /* ObjStunTimer, 10-frame units: 301-310 frames */

/* Collisions: no weapon hurts it, but a stunned Dodongo lets the sword through. */
#define ImmuneToAll             0xFF
#define ImmuneButSword          0xFE
#define ForcedBombDrop          0x0A  /* HelpDropCount at its cap and IsHelpDropBomb: the next drop is a bomb */

/* The bomb in slot FirstBomb_Id (slot $11 is never looked at). */
#define BombState_Fuse          0x12
#define FirstFireState          0x20  /* $20 and up: a candle fire */
#define CentreOffset            8
#define Range_Blast             0     /* the index of Dodongo_Bomb...Limits */
#define Range_Ticking           1
#define MouthVerticalTables     0x0A  /* the Y tables lie $0A bytes after the X ones */

/* Drawing. */
#define WalkFrameBit            0x08  /* the frame changes every 8 frames */
#define StunFrameBit            0x20  /* every $20 frames */
#define FlickerBit              0x02  /* the dying Dodongo is drawn 2 frames in 4 */
#define FrameTableStride        5     /* frame 1's entries follow frame 0's */
#define BloatedTableOffset      0x14  /* Dodongo_BloatedFrameImages and HFlips, from the walking tables */
#define BloatedDownImage        7     /* drawn mirrored */
#define BloatedUpImage          9
#define HorizontalDirs          (Dir_Right | Dir_Left)
#define OtherHalfImageBit       0x01  /* the second half's image: the first's XOR 1 */
#define LevelPaletteRow         0x03  /* sprite palette 3 */

/* Scratch bytes. */
#define DodongoCentre     (&Tmp[0x00])   /* [0] X, [1] Y */
#define BombCentre        (&Tmp[0x02])   /* [0] X, [1] Y */
#define BombDistance      (&Tmp[0x04])   /* Dodongo centre minus bomb centre, [0] X, [1] Y */
#define UpperLimit        Tmp[0x06]      /* exclusive */
#define LowerLimit        Tmp[0x07]      /* inclusive */
#define AxesOutOfRange    Tmp[0x08]      /* 3 shifted right once per axis in range: 0 = both */
#define MouthPassesLeft   Tmp[0x00]      /* Dodongo_TryEatBomb: 1 horizontal, then 0 vertical */
#define DirIndex          Tmp[0x00]      /* Dodongo_Draw: ObjDir >> 1 */
#define SpriteX           Tmp[0x00]
#define FlipHorizontally  Tmp[0x0F]

/* A compare the asm makes signed by the N flag of the subtraction: right for differences within
 * -$80..+$7F, which the distances here are. */
static bool NegativeDifference(u8 a, u8 b)
{
    return (u8)(a - b) & 0x80;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_Update  bank 4 $98A9                                                      asm:Dodongo_Update
 * Updates a Dodongo (types $31, $32) for one frame: state, collisions, bomb test, drawing.
 *
 * The bomb test runs after the state, so a state it sets acts next frame. Both deaths leave state 0 and
 * the bomb test still runs in the death frame, with no further effect.
 */
void Dodongo_Update(u8 dodongo_index /*X*/)  /* clobbers X */
{
    dodongo_index = Dodongo_UpdateState(dodongo_index);
    dodongo_index = Dodongo_CheckCollisions(dodongo_index);
    Dodongo_CheckBombHit(dodongo_index);
    Dodongo_Draw(dodongo_index);
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_UpdateState  bank 4 $98BD                                            asm:Dodongo_UpdateState
 * Runs the handler of the Dodongo's current state.
 */
u8 Dodongo_UpdateState(u8 dodongo_index /*X*/)  /* returns X */
{
    switch (TableJump(ObjState[dodongo_index], Dodongo_UpdateState_JumpTable)) {
    case DodongoState_Walking: return Dodongo_State0Move(dodongo_index);
    case DodongoState_Bloated: Dodongo_State1Bloated(dodongo_index); break;
    case DodongoState_Stunned: Dodongo_State2Stunned(dodongo_index); break;
    /* No default: the state is 0-2. */
    }
    return dodongo_index;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_State0Move  bank 4 $98C8                                              asm:Dodongo_State0Move
 * State 0: walks the Dodongo for one frame as a wanderer with turn rate $20.
 *
 * Unless it faces left, it walks with ObjX + $10 and the $10 is taken off again after: the tile and room
 * bound tests are made for a point $10 pixels right of ObjX. The shift taken off is the one chosen
 * before the walk, even if the walk turned it. Its speed is the room entry q-speed $20.
 */
u8 Dodongo_State0Move(u8 dodongo_index /*X*/)  /* returns X */
{
    u8 undo_shift = 0;
    if (ObjDir[dodongo_index] & WalkShiftDirs) {
        ObjX[dodongo_index] += HalfWidth;
        undo_shift = (u8)-HalfWidth;
    }
    Wanderer_ObjTurnRate[dodongo_index] = DodongoTurnRate;
    dodongo_index = Wanderer_MoveAndTurn(dodongo_index);

    u8 x = undo_shift + ObjX[dodongo_index];
    ObjX[dodongo_index] = x;
    /* Only ObjDir: the next walk copies it to ObjInputDir. */
    if (x < LeftLimitX)
        ObjDir[dodongo_index] = Dir_Right;
    return dodongo_index;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_State2Stunned  bank 4 $98F2                                        asm:Dodongo_State2Stunned
 * State 2: keeps the Dodongo stunned until its stun timer runs down, then returns it to walking.
 *
 * The timer at 0 starts the stun; at 1 it ends (Walker_Move then holds the Dodongo up to 10 frames more,
 * until it reaches 0). While it runs, the touch does not hurt Link and only the sword can kill.
 */
void Dodongo_State2Stunned(u8 dodongo_index /*X*/)
{
    u8 left = ObjStunTimer[dodongo_index] - 1;
    if (left == 0) {
        Dodongo_State1Bloated_End(dodongo_index);
        return;
    }
    if ((s8)left < 0)                        /* timer 0 (or above $80, which it never is) */
        ObjStunTimer[dodongo_index] = StunTime;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_State1Bloated  bank 4 $9900                                        asm:Dodongo_State1Bloated
 * State 1: runs the bloated substate of a Dodongo that swallowed a bomb.
 */
void Dodongo_State1Bloated(u8 dodongo_index /*X*/)
{
    switch (TableJump(Dodongo_ObjBloatedSubstate[dodongo_index], Dodongo_State1Bloated_JumpTable)) {
    case Bloated_FirstWait:
    case Bloated_SecondWait:
    case Bloated_DyingWait: Dodongo_State1Bloated_Wait(dodongo_index); break;
    case Bloated_Die:       Dodongo_State1Bloated_Die(dodongo_index);  break;
    case Bloated_End:       Dodongo_State1Bloated_End(dodongo_index);  break;
    /* No default: the substate is 0-4. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_State1Bloated_Wait  bank 4 $9910                              asm:Dodongo_State1Bloated_Wait
 * Bloated substates 0-2: times the wait, counts the swallowed bomb and picks the next substate.
 *
 * Fewer than 2 bombs: substates 0 ($20 frames) and 1 ($40), then 4, 1 frame back to walking. Two or more:
 * on to substate 2 ($40 frames) and 3, the death. The first frame of substate 0 empties the bomb slot
 * a second time, so a bomb or fire placed there on that frame is lost.
 */
void Dodongo_State1Bloated_Wait(u8 dodongo_index /*X*/)
{
    u8 left = Dodongo_ObjBloatedTimer[dodongo_index] - 1;
    if (left == 0) {
        /* asm:Dodongo_State1Bloated_Wait@AdvanceSubstate */
        Dodongo_ObjBloatedSubstate[dodongo_index]++;
        if (Dodongo_ObjBloatedSubstate[dodongo_index] >= Bloated_DyingWait
            && Dodongo_ObjBombHits[dodongo_index] < BombsToKill)
            Dodongo_ObjBloatedSubstate[dodongo_index] = Bloated_End;
    } else if ((s8)left < 0) {
        /* Timer 0: start this substate's wait. */
        u8 substate = Dodongo_ObjBloatedSubstate[dodongo_index];
        Dodongo_ObjBloatedTimer[dodongo_index] = Dodongo_BloatedWaitTimes[substate];
        if (substate == Bloated_FirstWait) {
            ObjState[FirstBomb_Id] = 0;      /* Dodongo_TryEatBomb already emptied it */
            Dodongo_ObjBombHits[dodongo_index]++;
        }
    }
    Dodongo_State1Bloated_DecTimer(dodongo_index);      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_State1Bloated_DecTimer  bank 4 $994E                      asm:Dodongo_State1Bloated_DecTimer
 * Shared tail of the bloated wait substates: counts the bloated timer down by 1.
 */
void Dodongo_State1Bloated_DecTimer(u8 dodongo_index /*X*/)
{
    Dodongo_ObjBloatedTimer[dodongo_index]--;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_State1Bloated_Die  bank 4 $9952                                asm:Dodongo_State1Bloated_Die
 * Bloated substate 3: starts the Dodongo's death (sparkle, boss death cry) and resets its state.
 *
 * Also the sword death (Dodongo_CheckCollisions). Neither goes through Damage_KillMonster: the kill
 * counts are not incremented; the drop is chosen when the sparkle ends.
 */
void Dodongo_State1Bloated_Die(u8 dodongo_index /*X*/)
{
    DeadDummy_StartDeathSparkle(dodongo_index);   /* the death sparkle and the "monster died" tune */
    Sample_PlayBossDeathCry();
    Dodongo_State1Bloated_End(dodongo_index);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_State1Bloated_End  bank 4 $9958                                asm:Dodongo_State1Bloated_End
 * Bloated substate 4, and the end of the stun: returns the Dodongo to state 0 and substate 0.
 */
void Dodongo_State1Bloated_End(u8 dodongo_index /*X*/)
{
    Dodongo_ObjBloatedSubstate[dodongo_index] = Obj_ResetState(dodongo_index);   /* state 0; returns 0 */
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_CheckCollisions  bank 4 $995F                                    asm:Dodongo_CheckCollisions
 * Checks collisions for one or both 16-pixel halves of the Dodongo and kills it if the sword hit.
 *
 * A nonzero invincibility timer after a check means the knockback accepted a hit: only the sword on a
 * stunned Dodongo gets that far, and it dies at once. The forced bomb drop is normally its own (a fairy
 * instead at WorldKillCount $10; the ordinary drop if Link is harmed before the sparkle ends).
 */
u8 Dodongo_CheckCollisions(u8 dodongo_index /*X*/)  /* returns X */
{
    dodongo_index = Dodongo_CheckCollisionsStandardSize(dodongo_index);   /* the box at ObjX */
    if (ObjInvincibilityTimer[dodongo_index] == 0) {
        if (ObjDir[dodongo_index] >= Dir_Down)
            return dodongo_index;            /* up or down: one box wide */

        /* Left or right: the box at ObjX + $10 too. */
        u8 saved_x = ObjX[dodongo_index];
        ObjX[dodongo_index] = saved_x + HalfWidth;
        dodongo_index = Dodongo_CheckCollisionsStandardSize(dodongo_index);
        ObjX[dodongo_index] = saved_x;
        if (ObjInvincibilityTimer[dodongo_index] == 0)
            return dodongo_index;            /* inlined here: asm:Dodongo_CheckCollisions_Return */
    }
    Dodongo_State1Bloated_Die(dodongo_index);
    HelpDropCount = ForcedBombDrop;
    IsHelpDropBomb = ForcedBombDrop;
    return dodongo_index;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_CheckCollisions_Return  bank 4 $9989                      asm:Dodongo_CheckCollisions_Return
 * Shared exit of Dodongo_CheckCollisions and Dodongo_CheckCollisionsStandardSize.
 */
void Dodongo_CheckCollisions_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_CheckCollisionsStandardSize  bank 4 $998A            asm:Dodongo_CheckCollisionsStandardSize
 * Checks weapons and Link against the 16-pixel box at ObjX; the sword can hit only a stunned Dodongo.
 *
 * The first pass refuses every weapon (all but bomb and fire play the parry tune) and tests Link's
 * touch. Stunned, a second pass tests the sword slot alone, which acts only in its extended step: the
 * rod and the sword shot never get the sword bit cleared.
 */
u8 Dodongo_CheckCollisionsStandardSize(u8 dodongo_index /*X*/)  /* returns X */
{
    ObjInvincibilityMask[dodongo_index] = ImmuneToAll;
    u8 unused_y = Unused;                    /* Y is only handed back */
    Collision_CheckMonsterVsWeaponsAndLink(&dodongo_index, &unused_y);
    if (ObjState[dodongo_index] != DodongoState_Stunned)
        return dodongo_index;
    ObjInvincibilityMask[dodongo_index] = ImmuneButSword;
    Obj_GetMiddle(dodongo_index);
    Sword_CheckMonsterCollision(dodongo_index, Sword_Id);
    return dodongo_index;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_CheckBombHit  bank 4 $99B9                                          asm:Dodongo_CheckBombHit
 * Tests the bomb in slot $10 against a walking Dodongo: a ticking bomb may be eaten, a blast stuns.
 *
 * Bomb states: $12 fuse (only eaten), $13 blast, $14 cloud (stun within -12..+11 pixels on both axes;
 * the branch also takes $11, which lasts only until the bomb's own update), $20 and up a fire (ignored).
 * Dodongo centre: (ObjX + $10, ObjY + 8) facing left or right, (ObjX + 8, ObjY + 9) facing up or down.
 */
void Dodongo_CheckBombHit(u8 dodongo_index /*X*/)
{
    if (ObjState[dodongo_index] != DodongoState_Walking)
        return;

    /* The centres. Only the first sum is made without a carry in: each later one adds the carry out of
     * the sum before it (and facing up or down the carry of the direction test, which is set: the +9). */
    bool carry;
    u16 sum = ObjX[dodongo_index] + CentreOffset;
    if (ObjDir[dodongo_index] >= Dir_Down) {
        carry = true;
    } else {
        sum = (u8)sum + CentreOffset;
        carry = sum > 0xFF;
    }
    DodongoCentre[0] = (u8)sum;
    sum = ObjY[dodongo_index] + CentreOffset + carry;
    DodongoCentre[1] = (u8)sum;
    carry = sum > 0xFF;
    sum = ObjX[FirstBomb_Id] + CentreOffset + carry;
    BombCentre[0] = (u8)sum;
    carry = sum > 0xFF;
    sum = ObjY[FirstBomb_Id] + CentreOffset + carry;
    BombCentre[1] = (u8)sum;

    u8 bomb_state = ObjState[FirstBomb_Id];
    if (bomb_state == 0)
        return;
    if (bomb_state == BombState_Fuse) {
        Dodongo_TryEatBomb(dodongo_index);
        return;
    }
    if (bomb_state >= FirstFireState)
        return;
    if (Dodongo_IsBombInRange(Range_Blast))
        ObjState[dodongo_index] = DodongoState_Stunned;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_TryEatBomb  bank 4 $99FB                                              asm:Dodongo_TryEatBomb
 * Makes the Dodongo swallow the ticking bomb in slot $10 if the bomb lies just ahead of its centre.
 *
 * Two tests on the Dodongo centre minus the bomb centre: within -16..+16 on both axes, then the mouth
 * box of the facing (the half of the body ahead of its centre):
 *   right: dx -16..-1, dy -4..+3        left: dx 0..+15, dy -4..+3
 *   down:  dy -16..-1, dx -8..+7        up:   dy 0..+15, dx -8..+7
 * The swallowed bomb never explodes; it is counted next frame.
 */
void Dodongo_TryEatBomb(u8 dodongo_index /*X*/)
{
    if (!Dodongo_IsBombInRange(Range_Ticking))
        return;

    /* Two passes over the limit tables: horizontal, then vertical ($0A entries further). */
    MouthPassesLeft = 1;
    u8 limit_index = ObjDir[dodongo_index] >> 1;   /* 0 right, 1 left, 2 down, 4 up */
    u8 distance = BombDistance[0];
    do {
        if (NegativeDifference(distance, Dodongo_MouthNegativeLimitsX[limit_index]))
            return;                          /* below the lower limit */
        if (!NegativeDifference(distance, Dodongo_MouthPositiveLimitsX[limit_index]))
            return;                          /* at or above the upper limit */
        limit_index += MouthVerticalTables;
        distance = BombDistance[1];
    } while ((s8)--MouthPassesLeft >= 0);

    ObjState[dodongo_index]++;               /* bloated */
    ObjState[FirstBomb_Id] = 0;
    Dodongo_ObjBloatedSubstate[dodongo_index] = Bloated_FirstWait;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_IsBombInRange  bank 4 $9A32                                        asm:Dodongo_IsBombInRange
 * Tests whether the bomb's centre is within a square range of the Dodongo's centre.
 *
 * range: Range_Blast (-12..+11 pixels) or Range_Ticking (-16..+16). Each axis in range keeps its distance
 * in BombDistance; true (Z set) when both are.
 */
bool Dodongo_IsBombInRange(u8 range /*Y*/)  /* returns Z */
{
    UpperLimit = Dodongo_BombPositiveLimits[range];
    LowerLimit = Dodongo_BombNegativeLimits[range];
    AxesOutOfRange = 3;
    for (s8 axis = 1; axis >= 0; axis--) {          /* vertical, then horizontal */
        u8 distance = DodongoCentre[axis] - BombCentre[axis];
        if (!NegativeDifference(distance, UpperLimit))
            continue;
        if (NegativeDifference(distance, LowerLimit))
            continue;
        BombDistance[axis] = distance;
        AxesOutOfRange >>= 1;
    }
    return AxesOutOfRange == 0;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_Draw  bank 4 $9A84                                                          asm:Dodongo_Draw
 * Draws the Dodongo: one 16-pixel image facing up or down, two side by side facing left or right.
 *
 * The animation frame is FrameCounter bit 3 walking and in bloated substate 0, bit 5 stunned. Bloated
 * substates 1 and 4 use the bloated images; 2 and 3 (the second bomb) frame 0 of the walking ones, drawn
 * 2 frames in 4. The tables are indexed from Dodongo_FrameImages and Dodongo_FrameHFlips: frame 1 is 5
 * entries on, the bloated ones $14.
 */
void Dodongo_Draw(u8 dodongo_index /*X*/)  /* clobbers X */
{
    Anim_SetSpriteDescriptorLevelPaletteRow();
    DirIndex = ObjDir[dodongo_index] >> 1;   /* 0 right, 1 left, 2 down, 4 up */

    u8 frame_bit = WalkFrameBit;
    bool walking_images = true;
    u8 index = DirIndex;
    u8 state = ObjState[dodongo_index];
    if (state == DodongoState_Walking) {
        /* frame on bit 3 */
    } else if (state != DodongoState_Bloated) {
        frame_bit = StunFrameBit;
    } else {
        u8 substate = Dodongo_ObjBloatedSubstate[dodongo_index];
        if (substate == Bloated_FirstWait) {
            /* looks like walking */
        } else if (substate == Bloated_DyingWait || substate == Bloated_Die) {
            if ((FrameCounter & FlickerBit) == 0)
                return;                      /* inlined here: asm:Dodongo_Draw_Return */
            walking_images = false;          /* frame 0 */
        } else {
            index = DirIndex + BloatedTableOffset;
            walking_images = false;
        }
    }
    if (walking_images && (frame_bit & FrameCounter))
        index += FrameTableStride;           /* frame 1 */

    Anim_FetchObjPosForSpriteDescriptor(dodongo_index);
    FlipHorizontally = Dodongo_FrameHFlips[index];
    u8 image = Dodongo_FrameImages[index];
    if (image == BloatedDownImage || image == BloatedUpImage)
        dodongo_index = Anim_DrawObjectMirrored(image, dodongo_index);
    else
        dodongo_index = Anim_DrawObjectNotMirrored(image, dodongo_index);

    if ((ObjDir[dodongo_index] & HorizontalDirs) == 0)
        return;

    /* Left or right: the second half at ObjX + $10, same flip. Facing right image 0 (2) is at ObjX and 1
     * (3) at ObjX + $10; facing left both are flipped and trade places. */
    SpriteX = ObjX[dodongo_index] + HalfWidth;
    Anim_SetSpriteDescriptorLevelPaletteRow();
    Anim_DrawObjectNotMirrored(Dodongo_FrameImages[index] ^ OtherHalfImageBit, dodongo_index);
}

/* ------------------------------------------------------------------------------------------------
 * Anim_SetSpriteDescriptorLevelPaletteRow  bank 4 $9AFB    asm:Anim_SetSpriteDescriptorLevelPaletteRow
 * Sets both sprite attribute bytes of the sprite descriptor to 3 (sprite palette 3).
 *
 * Palette row 7, which the room loads for a Dodongo or Digdogger in slot 1. Also used by Digdogger.
 */
void Anim_SetSpriteDescriptorLevelPaletteRow(void)
{
    Anim_SetSpriteDescriptorAttributes(LevelPaletteRow);
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_Draw_Return  bank 4 $9B00                                            asm:Dodongo_Draw_Return
 * Shared exit of Dodongo_Draw; the routine above also returns through it.
 */
void Dodongo_Draw_Return(void)
{
}

/* bank4/digdogger.c: src/bank4/digdogger.asm as pseudo-C.
 *
 * The Digdogger, big (types $38, $39) and small (type $18): after the flute it shrinks for $40 frames and
 * splits into small ones; its 16-bit speed swings up and down; it moves in 8 directions and turns at
 * most one step every $10 frames. The big body is 32x32: the room bounds and collisions, written for
 * 16x16 objects, run once at each of its four 16x16 corners. No weapon touches the big one (its ObjAttr
 * has bit $20): only the small ones can be harmed.
 *
 * FluteUsedState is one byte for the room: 1 once the flute was played (and its freeze is over), 2 while
 * a Digdogger shrinks.
 */
#include "../zelda.h"

#define FluteState_Played       1
#define ShrinkTime              0x40   /* frames of the shrink before the split */
#define ShrinkToggleMask        0x07   /* the size flag toggles when the timer is a multiple of 8 */
#define TurnInterval            0x10   /* frames between turns */
#define TurnTowardTargetRoll    0x80   /* Random >= this: steer at the chase target, else at random */
#define BigCorners              4
#define LittleCentreOffset      8      /* the small overlay is drawn at the big body's centre */

/* Speed: a 16-bit value in 1/256 pixel a frame, moved 1 a frame toward its target. A small Digdogger's
 * targets have high byte 1. */
#define SpeedFlag_Up            0
#define SpeedFlag_Down          1
#define SlowTargetFrac          0x40   /* $0040 big, $0140 small */
#define FastTargetFrac          0x80   /* $0080 big, $0180 small */
#define SpeedCountingBits       0xE0   /* only bits 5-7 of the low byte move it */
/* Digdogger_Move tests the direction bits with a mask shifted left before each test: its low nibble is the
 * bit tested (right, left, down, up); the bit shifted out of the top is the carry of the next subtraction
 * or addition (set, clear, set: a plain subtraction, addition, subtraction). Its high bits also test
 * ObjDir bits 5-7, which a direction never has. */
#define DirTestMask             0xA1

/* Drawing. */
#define FramesPerAnimFrame      6
#define BigParts                4
#define BigBodyImage            0
#define RightColumnBit          0x01   /* parts 1 and 3 are flipped horizontally */

/* Scratch bytes. */
#define ChildrenLeft      Tmp[0x00]    /* the split's loop counter */
#define PartX             Tmp[0x00]    /* a part's place, for Anim_DrawObjectNotMirrored */
#define PartY             Tmp[0x01]
#define MoveMask          Tmp[0x02]    /* DirTestMask, as shifted by Digdogger_Move */
#define MovePixels        Tmp[0x03]    /* pixels moved on each axis this frame */
#define FlipHorizontally  Tmp[0x0F]

/* ------------------------------------------------------------------------------------------------
 * Digdogger_HandleFlute  bank 4 $9587                                        asm:Digdogger_HandleFlute
 * Runs a Digdogger after the flute was played: shrink for $40 frames, then split into small ones.
 *
 * flute_state = FluteUsedState (1 or 2). At 1 a small Digdogger goes on as usual; a big one starts the
 * shrink. At 2 the size is not tested: every Digdogger of the room shrinks and splits when its own
 * ObjTimer reads 0. The children go in the slots after this one whether they are free or not, at the
 * position of slot 1 (not of this one). A child slot unused since room entry is still flagged
 * uninitialized: it first runs Obj_Init and a spawn cloud; a used one keeps its ObjAttr, ObjHP, metastate.
 */
void Digdogger_HandleFlute(u8 digdogger_index /*X*/, u8 flute_state /*Y*/)  /* clobbers X */
{
    if (flute_state == FluteState_Played) {
        if (Digdogger_ObjIsChild[digdogger_index]) {
            Digdogger_ChangeSpeedAndTurn(digdogger_index);
            return;
        }
        /* Start the shrink: this frame it only checks collisions and is drawn big. */
        ObjTimer[digdogger_index] = ShrinkTime;
        FluteUsedState++;
        Digdogger_CheckBigCollisionsAndDraw(digdogger_index);
        return;
    }

    /* asm:Digdogger_HandleFlute@Shrinking */
    u8 timer = ObjTimer[digdogger_index];
    if (timer != 0) {
        /* Each multiple of 8 toggles the size flag. When it becomes 0 (timer $30, $20, $10) the
         * Digdogger is big for that frame: corner collisions, big drawing. Every other frame it is only
         * drawn small, with no move and no collision test. */
        if ((timer & ShrinkToggleMask) == 0) {
            Digdogger_ObjIsChild[digdogger_index] ^= 1;
            if (Digdogger_ObjIsChild[digdogger_index] == 0) {
                Digdogger_CheckBigCollisionsAndDraw(digdogger_index);
                return;
            }
        }
        Digdogger_DrawAsLittle(digdogger_index);
        return;
    }

    /* asm:Digdogger_HandleFlute@MakeChildren: the children behave as normal small ones. */
    FluteUsedState--;
    ChildrenLeft = ChildDigdoggerCount;
    RoomObjCount = ChildDigdoggerCount;
    u8 child_index = digdogger_index;
    do {
        child_index++;
        /* A random 8-way direction, speed $3F, target low byte $80; it also roars and sets
         * ChildDigdoggerCount to 3 (the loop counts in ChildrenLeft). */
        Digdogger_InitWith3Children(child_index);
        ObjType[child_index] = SmallDigdogger;
        Digdogger_ObjTargetSpeedWhole[child_index]++;     /* $0180 when it was 0 */
        Digdogger_ObjIsChild[child_index] = true;
        Digdogger_ObjSpeedFlag[child_index] = SpeedFlag_Up;
        ObjX[child_index] = ObjX[1];                       /* slot 1, not this one */
        ObjY[child_index] = ObjY[1];
    } while (--ChildrenLeft != 0);

    Sample_PlayBossDeathCry();
    ObjType[digdogger_index] = 0;            /* the big one is gone */
    /* Drawn small once more, so this frame shows something: the drawing sets the type for its while. */
    Digdogger_DrawAsLittle(digdogger_index);
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_TurnTowardTargetAndMove  bank 4 $95EA                asm:Digdogger_TurnTowardTargetAndMove
 * Digdogger turn, Random,X >= $80: Dir_TurnObjTowardTarget8 (at most one 8-way step, steering at the
 * chase target), then move.
 */
void Digdogger_TurnTowardTargetAndMove(u8 digdogger_index /*X*/)  /* clobbers X */
{
    Dir_TurnObjTowardTarget8(digdogger_index);
    Digdogger_MoveAndCheckCollisions(digdogger_index);
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_Update  bank 4 $95F0                                                  asm:Digdogger_Update
 * Updates a Digdogger of either size (object types $18, $38, $39) for one frame.
 *
 * With the clock or stunned it does not move, and the flute handling is skipped too: a big one neither
 * starts nor goes on with its shrink.
 */
void Digdogger_Update(u8 digdogger_index /*X*/)  /* clobbers X */
{
    bool frozen = InvClock != 0 || ObjStunTimer[digdogger_index] != 0;
    if (frozen) {
        Digdogger_CheckCollisionsAndDraw(digdogger_index);
        return;
    }
    if (FluteUsedState != 0) {
        Digdogger_HandleFlute(digdogger_index, FluteUsedState);
        return;
    }
    Digdogger_ChangeSpeedAndTurn(digdogger_index);      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_ChangeSpeedAndTurn  bank 4 $95FC                          asm:Digdogger_ChangeSpeedAndTurn
 * Normal movement of a Digdogger: change speed, turn every $10 frames, move, check collisions, draw.
 *
 * The turn: on half the rolls toward the chase target, else at random (Dir_TurnObjRandomly8: no turn,
 * one step clockwise, or one counterclockwise).
 */
void Digdogger_ChangeSpeedAndTurn(u8 digdogger_index /*X*/)  /* clobbers X */
{
    Digdogger_ChangeSpeed(digdogger_index);
    if (ObjTimer[digdogger_index] == 0) {
        ObjTimer[digdogger_index] = TurnInterval;
        if (Random[digdogger_index] >= TurnTowardTargetRoll) {
            Digdogger_TurnTowardTargetAndMove(digdogger_index);
            return;
        }
        Dir_TurnObjRandomly8(digdogger_index);
    }
    Digdogger_MoveAndCheckCollisions(digdogger_index);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_MoveAndCheckCollisions  bank 4 $9610                  asm:Digdogger_MoveAndCheckCollisions
 * Moves the Digdogger, then checks collisions and draws it.
 */
void Digdogger_MoveAndCheckCollisions(u8 digdogger_index /*X*/)  /* clobbers X */
{
    Digdogger_Move(digdogger_index);
    Digdogger_CheckCollisionsAndDraw(digdogger_index);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_CheckCollisionsAndDraw  bank 4 $9613                  asm:Digdogger_CheckCollisionsAndDraw
 * Checks room bounds and collisions and draws the Digdogger without moving it.
 *
 * A small one is a plain 16x16 object; Flyer_BoundByRoom reverses its direction at a room bound.
 */
void Digdogger_CheckCollisionsAndDraw(u8 digdogger_index /*X*/)  /* clobbers X */
{
    if (Digdogger_ObjIsChild[digdogger_index] == 0) {
        Digdogger_CheckBigCollisionsAndDraw(digdogger_index);
        return;
    }
    Flyer_BoundByRoom(digdogger_index);
    u8 unused_y = Unused;                    /* Y is only handed back */
    Collision_CheckMonsterVsWeaponsAndLink(&digdogger_index, &unused_y);
    Digdogger_Draw(digdogger_index);
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_CheckBigCollisionsAndDraw  bank 4 $9621            asm:Digdogger_CheckBigCollisionsAndDraw
 * Bounds and collision-tests the big Digdogger at its four corners, then draws it.
 *
 * The object is moved to each 16x16 corner in turn: (0,0), ($10,$10), ($10,0), (0,$10) from its
 * position (Digdogger_CornerOffsets are steps from the previous corner). Flyer_BoundByRoom reverses the
 * direction at each blocked corner (two cancel out); the collision code tests only the touch with Link,
 * once per corner. Then the small one is drawn over the centre (falls in).
 */
void Digdogger_CheckBigCollisionsAndDraw(u8 digdogger_index /*X*/)  /* clobbers X */
{
    u8 saved_x = ObjX[digdogger_index], saved_y = ObjY[digdogger_index];

    Digdogger_ObjCurPart[digdogger_index] = 0;
    do {
        u8 corner = Digdogger_ObjCurPart[digdogger_index];
        ObjX[digdogger_index] += Digdogger_CornerOffsetsX[corner];
        ObjY[digdogger_index] += Digdogger_CornerOffsetsY[corner];
        Flyer_BoundByRoom(digdogger_index);
        u8 unused_y = Unused;
        Collision_CheckMonsterVsWeaponsAndLink(&digdogger_index, &unused_y);
        Digdogger_ObjCurPart[digdogger_index]++;
    } while (Digdogger_ObjCurPart[digdogger_index] < BigCorners);

    ObjY[digdogger_index] = saved_y;
    ObjX[digdogger_index] = saved_x;
    digdogger_index = Digdogger_Draw(digdogger_index);
    Digdogger_DrawAsLittle(digdogger_index);            /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_DrawAsLittle  bank 4 $9658                                      asm:Digdogger_DrawAsLittle
 * Draws a small Digdogger 8 pixels right of and below the object's position (the big one's centre).
 *
 * For the drawing the object is made a small Digdogger (type and size flag), then put back as it was.
 * No collision test.
 */
void Digdogger_DrawAsLittle(u8 digdogger_index /*X*/)  /* clobbers X */
{
    u8 saved_x = ObjX[digdogger_index], saved_y = ObjY[digdogger_index];
    ObjY[digdogger_index] = saved_y + LittleCentreOffset;
    ObjX[digdogger_index] = saved_x + LittleCentreOffset;

    u8 saved_is_child = Digdogger_ObjIsChild[digdogger_index];
    u8 saved_type = ObjType[digdogger_index];
    ObjType[digdogger_index] = SmallDigdogger;
    Digdogger_ObjIsChild[digdogger_index] = true;
    digdogger_index = Digdogger_Draw(digdogger_index);

    ObjType[digdogger_index] = saved_type;
    Digdogger_ObjIsChild[digdogger_index] = saved_is_child;
    ObjY[digdogger_index] = saved_y;
    ObjX[digdogger_index] = saved_x;
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_ChangeSpeed  bank 4 $968E                                        asm:Digdogger_ChangeSpeed
 * Moves a Digdogger's 16-bit speed 1 unit toward its target: up when the speed flag is 0, else down.
 */
void Digdogger_ChangeSpeed(u8 digdogger_index /*X*/)
{
    switch (TableJump(Digdogger_ObjSpeedFlag[digdogger_index], Digdogger_ChangeSpeed_JumpTable)) {
    case SpeedFlag_Up:   Digdogger_SpeedUp(digdogger_index);   break;
    case SpeedFlag_Down: Digdogger_SlowDown(digdogger_index);  break;
    /* No default: the flag is 0 or 1. */
    }
}

/* Whether the 16-bit speed equals the 16-bit target. */
static bool AtTargetSpeed(u8 digdogger_index)
{
    return Digdogger_ObjSpeedFrac[digdogger_index] == Digdogger_ObjTargetSpeedFrac[digdogger_index]
        && Digdogger_ObjSpeedWhole[digdogger_index] == Digdogger_ObjTargetSpeedWhole[digdogger_index];
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_SpeedUp  bank 4 $9698                                                asm:Digdogger_SpeedUp
 * Adds 1 to the 16-bit speed; at the target speed, switches to slowing down toward $0040/$0140.
 *
 * The target test is for equality only.
 */
void Digdogger_SpeedUp(u8 digdogger_index /*X*/)
{
    if (++Digdogger_ObjSpeedFrac[digdogger_index] == 0)
        Digdogger_ObjSpeedWhole[digdogger_index]++;
    if (!AtTargetSpeed(digdogger_index))
        return;                              /* inlined here: asm:Digdogger_ChangeSpeed_Return */
    Digdogger_ObjSpeedFlag[digdogger_index]++;           /* SpeedFlag_Down */
    Digdogger_SetTargetSpeed(SlowTargetFrac, digdogger_index);
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_SlowDown  bank 4 $96B8                                              asm:Digdogger_SlowDown
 * Subtracts 1 from the 16-bit speed; at the target speed, switches to speeding up toward $0080/$0180.
 *
 * With the targets of this file ($xx40, $xx80) the low byte never wraps while slowing down.
 */
void Digdogger_SlowDown(u8 digdogger_index /*X*/)
{
    if (--Digdogger_ObjSpeedFrac[digdogger_index] == 0xFF)
        Digdogger_ObjSpeedWhole[digdogger_index]--;
    if (!AtTargetSpeed(digdogger_index))
        return;
    Digdogger_ObjSpeedFlag[digdogger_index]--;           /* SpeedFlag_Up */
    Digdogger_SetTargetSpeed(FastTargetFrac, digdogger_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_SetTargetSpeed  bank 4 $96DA                                  asm:Digdogger_SetTargetSpeed
 * Sets the target speed to A (low byte), with high byte 0 for the big Digdogger and 1 for a small one.
 */
void Digdogger_SetTargetSpeed(u8 target_frac /*A*/, u8 digdogger_index /*X*/)
{
    Digdogger_ObjTargetSpeedFrac[digdogger_index] = target_frac;
    Digdogger_ObjTargetSpeedWhole[digdogger_index] = 0;
    if (Digdogger_ObjIsChild[digdogger_index])
        Digdogger_ObjTargetSpeedWhole[digdogger_index]++;     /* 1 more pixel a frame */
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_ChangeSpeed_Return  bank 4 $96EA                          asm:Digdogger_ChangeSpeed_Return
 * Shared exit of Digdogger_SpeedUp, Digdogger_SlowDown and Digdogger_SetTargetSpeed.
 */
void Digdogger_ChangeSpeed_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_Move  bank 4 $96EB                                                      asm:Digdogger_Move
 * Moves a Digdogger by its 16-bit speed along each axis of its 8-way direction.
 *
 * Only bits 5-7 of the speed's low byte count: the big one steps through $40, $60, $80 (0.25 to 0.5
 * pixel a frame), after $20 while the speed is still $003F. A diagonal moves the full amount on both
 * axes. No tile test: only the room bounds (the callers' Flyer_BoundByRoom) hold it. Manhandla_Move
 * does the same.
 */
void Digdogger_Move(u8 digdogger_index /*X*/)
{
    u16 fraction = (Digdogger_ObjSpeedFrac[digdogger_index] & SpeedCountingBits)
                 + Digdogger_ObjPosFrac[digdogger_index];
    Digdogger_ObjPosFrac[digdogger_index] = (u8)fraction;
    bool carry = fraction > 0xFF;
    MovePixels = Digdogger_ObjSpeedWhole[digdogger_index] + carry;

    u8 dir = ObjDir[digdogger_index];
    MoveMask = DirTestMask;
    if (dir & MoveMask)
        ObjX[digdogger_index] += MovePixels;          /* right */
    MoveMask <<= 1;
    if (dir & MoveMask)
        ObjX[digdogger_index] -= MovePixels;          /* left */
    MoveMask <<= 1;
    if (dir & MoveMask)
        ObjY[digdogger_index] += MovePixels;          /* down */
    MoveMask <<= 1;
    if (dir & MoveMask)
        ObjY[digdogger_index] -= MovePixels;          /* up */

    Anim_FetchObjPosForSpriteDescriptor(digdogger_index);
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_Draw  bank 4 $9748                                                      asm:Digdogger_Draw
 * Draws a Digdogger: four 16x16 parts when big, one mirrored 16x16 image when small.
 *
 * Each call counts ObjAnimCounter down once and flips ObjAnimFrame at 0; the big one is drawn through here
 * twice a frame (the body, then the small overlay). Only the small image uses ObjAnimFrame. The parts:
 * top left, top right, bottom left, bottom right; the bottom ones flipped vertically (their attributes),
 * the right ones horizontally.
 */
u8 Digdogger_Draw(u8 digdogger_index /*X*/)  /* returns X */
{
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(FramesPerAnimFrame, digdogger_index);

    if (Digdogger_ObjIsChild[digdogger_index]) {
        Anim_SetSpriteDescriptorLevelPaletteRow();
        digdogger_index = Anim_DrawObjectMirrored(ObjAnimFrame[digdogger_index], digdogger_index);
        return digdogger_index;
    }

    for (u8 part = 0; part != BigParts; part++) {
        PartX = ObjX[digdogger_index] + Digdogger_SpriteOffsetsX[part];
        PartY = ObjY[digdogger_index] + Digdogger_SpriteOffsetsY[part];
        Anim_SetSpriteDescriptorAttributes(Digdogger_SpriteAttrs[part]);
        FlipHorizontally = part & RightColumnBit;
        digdogger_index = Anim_DrawObjectNotMirrored(BigBodyImage, digdogger_index);
    }
    return digdogger_index;
}

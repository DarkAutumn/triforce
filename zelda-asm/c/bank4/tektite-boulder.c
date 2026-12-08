/* bank4/tektite-boulder.c: asm/bank4/tektite-boulder.asm as pseudo-C.
 *
 * The boulder spawner (type $1F), which drops up to 3 Boulders, and the jumper code shared by the
 * Tektites and the Boulders: wait on the ground (state 0), then hop along a parabola (state 1), 1 pixel a
 * frame sideways. Jumpers ignore tiles; only the room bounds turn them around.
 */
#include "../zelda.h"

/* The spawner. */
#define MaxBoulders           3
#define BoulderStartY         0x40
#define ScreenHalfX           0x80    /* a new Boulder falls in the chase target's half of the screen */
#define LeftHalfMask          0x7F
#define SpawnDelayBase        0x08
#define SpawnDelayMask        0x1F    /* 0-$1F frames after a spawn */

/* The jump. */
#define JumperState_Ground    0
#define FallSpeedCap          2       /* pixels a frame */
#define CornerReversals       2       /* reversed this many frames in a row: flip the horizontal part */
#define LandingDistance       3       /* lands within this many pixels of the aim, not rising */
#define FracHalf              0x80    /* the cap applies once the fraction reaches this */

/* The wait on the ground. */
#define WaitBase              0x10
#define WaitShortLimit        0x20    /* t below this: t - $40 */
#define WaitShortAdjust       0x40
#define RedWaitMask           0x7F
#define QuickJumpRoll         0xA0    /* a red Tektite's roll at or above this: a quick second jump */
#define QuickWaitMask         0x0F

/* Drawing. */
#define TektiteCrouchTime     0x21    /* the last $20 frames on the ground: frame image 0 */
#define TektiteAnimTime       0x10
#define BoulderAnimTime       0x06
#define BoulderBottomY        0xF0    /* a Boulder this low is destroyed */

/* Jumper_GetKind: the index of the jumper tables. */
#define Kind_Boulder          2

#define Dir_Horizontal        (Dir_Right | Dir_Left)

/* Scratch bytes. */
#define FrameImage      Tmp[0x0D]   /* never read: the draw tails store it again */
#define BoundDir        Tmp[0x0F]   /* Flyer_BoundByRoom: 0 when a bound was crossed */
#define Acceleration    Tmp[0x00]   /* Jumper_MoveY */
#define SpeedCap        Tmp[0x02]

/* ------------------------------------------------------------------------------------------------
 * Boulder_UpdateSpawner  bank 4 $8886                                       asm:Boulder_UpdateSpawner
 * Updates the boulder spawner (type $1F): makes a new Boulder whenever its timer runs out.
 *
 * At most MaxBoulders: with that many alive the timer is set to a random 0-$FF frames; with no free slot
 * it retries every frame. A new Boulder starts at BoulderStartY at a random X in the chase target's half;
 * then the spawner (CurObjIndex) waits 0-$1F frames. It draws nothing, has no collisions and ignores the
 * clock.
 */
void Boulder_UpdateSpawner(u8 spawner_index /*X*/)  /* clobbers X */
{
    if (ObjTimer[spawner_index] != 0)
        return;
    if (ActiveBoulderCount == MaxBoulders) {
        ObjTimer[spawner_index] += Random[spawner_index + 1];     /* the timer is 0 */
        return;
    }

    u8 type_seen, free_slot;
    if (!Obj_FindEmptyMonsterSlot(&type_seen, &free_slot))
        return;
    u8 boulder = EmptyMonsterSlot;
    ActiveBoulderCount++;
    Obj_SetTypeAndClear(Boulder, boulder);          /* initialized on its first update */

    u8 x = Random[boulder + 1];
    ObjX[boulder] = ChaseTargetX >= ScreenHalfX ? (x | ScreenHalfX) : (x & LeftHalfMask);
    ObjY[boulder] = BoulderStartY;

    u8 spawner = CurObjIndex;
    ObjTimer[spawner] = (u8)(SpawnDelayBase + Random[spawner + 1]) & SpawnDelayMask;
}

/* Sets up a jump in the current direction, asm:Jumper_Update@SetUpJump: after two reversals in a row the
 * horizontal part flips, so a jumper cannot stick in a corner; the aim is 0, $20 lower or $20 higher. */
static void SetUpJump(u8 jumper_index)
{
    if (Jumper_ObjReversalCount[jumper_index] >= CornerReversals) {
        ObjDir[jumper_index] ^= Dir_Horizontal;
        Jumper_ObjReversalCount[jumper_index] = 0;
    }
    Jumper_PointBoulderDownward(jumper_index);
    Jumper_ObjTargetY[jumper_index] = ObjY[jumper_index] + Jumper_TargetYOffsets[ObjDir[jumper_index]];
    u8 kind = Jumper_GetKind(jumper_index);
    Jumper_ObjSpeedWholeY[jumper_index] = Jumper_StartSpeedsWholeY[kind];
    Jumper_ResetSpeedFracY(jumper_index);
}

/* ------------------------------------------------------------------------------------------------
 * Jumper_Update  bank 4 $88F8                                                       asm:Jumper_Update
 * Updates a Tektite (types $0D, $0E) or a Boulder (type $20): wait on the ground, then jump.
 *
 * jumper_index = object slot. At take-off Dir_TurnObjTowardTarget8 turns it one step at most, and a
 * direction without a horizontal part gets left or right toward the chase target; the take-off frame does
 * not move it. A bound crossed in the air sets up a new jump from there in the reversed direction. The
 * clock or a stun freezes it in place, in the air too. On landing: a Boulder bounces at once; a blue
 * Tektite waits $20-$FF frames, a red one $00-$7F, or $00-$0F on a quick-jump roll.
 */
void Jumper_Update(u8 jumper_index /*X*/)  /* clobbers X */
{
    if (ObjShoveDir[jumper_index] != Dir_None) {
        /* Never taken: a Boulder has no weapon test, and every shoving weapon kills a Tektite. */
        Shove_Update(jumper_index);
        return;
    }
    bool frozen = InvClock != 0 || ObjStunTimer[jumper_index] != 0;
    if (frozen) {
        Jumper_AnimateAndCheckCollisions(jumper_index);
        return;
    }

    if (ObjState[jumper_index] == JumperState_Ground) {
        if (ObjTimer[jumper_index] == 0) {
            Dir_TurnObjTowardTarget8(jumper_index);
            if ((ObjDir[jumper_index] & Dir_Horizontal) == 0)
                ObjDir[jumper_index] |= ChaseTargetX < ObjX[jumper_index] ? Dir_Left : Dir_Right;
            ObjState[jumper_index]++;               /* in the air */
            SetUpJump(jumper_index);
        }
        Jumper_AnimateAndCheckCollisions(jumper_index);
        return;
    }

    /* In the air. The room bounds: horizontal for all, vertical for Tektites only. */
    Flyer_BoundByRoom(jumper_index);
    if (BoundDir == Dir_None) {
        Jumper_ObjReversalCount[jumper_index]++;
        SetUpJump(jumper_index);                    /* it does not move this frame */
        Jumper_AnimateAndCheckCollisions(jumper_index);
        return;
    }
    Jumper_PointBoulderDownward(jumper_index);
    Jumper_ObjReversalCount[jumper_index] = 0;

    /* The Boulder's set of gravities is short; its direction is 5 or 6 here. */
    u8 kind = Jumper_GetKind(jumper_index);
    u8 accel_index = Jumper_YAccelerationBaseOffsets[kind] + ObjDir[jumper_index];
    /* The addition leaves the carry clear (at most $16 + $0A); Jumper_MoveY adds it. */
    Jumper_MoveY(Jumper_YAccelerations[accel_index], jumper_index, FallSpeedCap, false);

    ObjX[jumper_index] += (ObjDir[jumper_index] & Dir_Left) ? -1 : 1;

    if ((s8)Jumper_ObjSpeedWholeY[jumper_index] < 0) {
        Jumper_AnimateAndCheckCollisions(jumper_index);     /* still rising */
        return;
    }
    u8 dy = ObjY[jumper_index] - Jumper_ObjTargetY[jumper_index];
    if (Math_Abs(dy, (s8)dy < 0) >= LandingDistance) {
        Jumper_AnimateAndCheckCollisions(jumper_index);
        return;
    }

    /* Landed: on the ground again. */
    u8 wait = Obj_ResetState(jumper_index);         /* 0: a Boulder bounces on the next frame */
    if (ObjType[jumper_index] != Boulder) {
        wait = WaitBase + Random[jumper_index + 1];
        if (wait < WaitShortLimit)
            wait -= WaitShortAdjust;                /* $C0-$DF */
        if (ObjType[jumper_index] != BlueTektite) {
            wait &= RedWaitMask;
            if (Random[jumper_index + 1] >= QuickJumpRoll)
                wait &= QuickWaitMask;
        }
    }
    ObjTimer[jumper_index] = wait;
    Jumper_AnimateAndCheckCollisions(jumper_index);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Jumper_AnimateAndCheckCollisions  bank 4 $89CB                 asm:Jumper_AnimateAndCheckCollisions
 * Draws a Tektite or a Boulder and checks its collisions; destroys a Boulder at the bottom of the screen.
 *
 * A Tektite is tested against Link and his weapons; it shows frame image 1 in the air (its state), 0 in
 * its last $20 frames on the ground, and alternates before that. A Boulder alternates two images and is
 * tested only against Link, so no weapon touches it.
 */
void Jumper_AnimateAndCheckCollisions(u8 jumper_index /*X*/)  /* clobbers X */
{
    FrameImage = Anim_FetchObjPosForSpriteDescriptor(jumper_index);

    if (ObjType[jumper_index] == Boulder) {
        Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(BoulderAnimTime, jumper_index);
        jumper_index = Obj_DrawNotMirroredAndCheckLinkCollision(ObjAnimFrame[jumper_index], jumper_index);
        if (ObjY[jumper_index] < BoulderBottomY)
            return;                             /* inlined here: asm:Jumper_GetKind_Return */
        ActiveBoulderCount--;
        Obj_DestroyMonster(jumper_index);
        return;
    }

    u8 frame = ObjState[jumper_index];          /* 1 in the air, 0 on the ground */
    if (frame == JumperState_Ground && ObjTimer[jumper_index] >= TektiteCrouchTime) {
        Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(TektiteAnimTime, jumper_index);
        frame = ObjAnimFrame[jumper_index];
    }
    Obj_DrawMirroredAndCheckCollisions(frame, jumper_index);
}

/* ------------------------------------------------------------------------------------------------
 * Jumper_GetKind  bank 4 $8A03                                                     asm:Jumper_GetKind
 * Gets the kind of jumper an object is, which indexes the jumper tables.
 *
 * 0 blue Tektite, 1 red Tektite, Kind_Boulder anything else.
 */
u8 Jumper_GetKind(u8 jumper_index /*X*/)  /* returns Y */
{
    u8 kind = ObjType[jumper_index] - BlueTektite;
    if (kind >= Kind_Boulder)
        kind = Kind_Boulder;
    return kind;
}

/* ------------------------------------------------------------------------------------------------
 * Jumper_PointBoulderDownward  bank 4 $8A11                           asm:Jumper_PointBoulderDownward
 * Makes a Boulder (type $20) point down: keeps the horizontal bits of ObjDir and sets down (4).
 */
void Jumper_PointBoulderDownward(u8 jumper_index /*X*/)
{
    if (ObjType[jumper_index] == Boulder)
        ObjDir[jumper_index] = (ObjDir[jumper_index] & Dir_Horizontal) | Dir_Down;
}

/* ------------------------------------------------------------------------------------------------
 * Jumper_MoveY  bank 4 $8A21                                                         asm:Jumper_MoveY
 * Moves a jumper vertically by its speed, then adds gravity to the speed and caps the falling speed.
 *
 * Only the whole part moves it; the carry in is added too (the asm's ADC has no CLC). The cap applies
 * once the whole speed has reached it (a signed test of the difference's sign only, right near 0) and the
 * fraction is FracHalf or more: the speed becomes exactly the cap, the fraction 0.
 */
void Jumper_MoveY(u8 acceleration /*A*/, u8 jumper_index /*X*/, u8 speed_cap /*Y*/, bool carry_in /*C*/)
{
    Acceleration = acceleration;
    SpeedCap = speed_cap;
    ObjY[jumper_index] += Jumper_ObjSpeedWholeY[jumper_index] + carry_in;

    u16 frac = Jumper_ObjSpeedFracY[jumper_index] + Acceleration;
    Jumper_ObjSpeedFracY[jumper_index] = (u8)frac;
    Jumper_ObjSpeedWholeY[jumper_index] += frac > 0xFF;

    if ((s8)(u8)(Jumper_ObjSpeedWholeY[jumper_index] - SpeedCap) < 0)
        return;                                 /* inlined here: asm:Jumper_MoveY_Return */
    if (Jumper_ObjSpeedFracY[jumper_index] < FracHalf)
        return;
    Jumper_ObjSpeedWholeY[jumper_index] = SpeedCap;
    Jumper_ResetSpeedFracY(jumper_index);       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Jumper_ResetSpeedFracY  bank 4 $8A4D                                     asm:Jumper_ResetSpeedFracY
 * Clears a jumper's vertical speed fraction; also the tail of Jumper_MoveY.
 */
void Jumper_ResetSpeedFracY(u8 jumper_index /*X*/)
{
    Jumper_ObjSpeedFracY[jumper_index] = 0;
}

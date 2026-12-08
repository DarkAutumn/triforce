/* bank4/zol-gel.c: asm/bank4/zol-gel.asm as pseudo-C.
 *
 * The Zol (type $13): walks a square at a time with pauses; a hit that leaves it alive splits it into two
 * child Gels, at once or after sliding away. The Gel (ChildGel, Gel): a child first dashes away from the
 * split, then every Gel walks with pauses like the Zol.
 */
#include "../zelda.h"

/* States. */
#define ZolState_Wander       0
#define ZolState_Slide        1       /* flies until blocked; also the Vire's state 1 */
#define ZolState_Split        2
#define GelState_SetUpDash    0
#define GelState_Dash         1
#define GelState_Wander       2

/* Speeds and times. */
#define ZolQSpeed             0x18    /* 0.375 pixels a frame */
#define GelQSpeed             0x40    /* 1 pixel a frame */
#define SlideQSpeed           0xFF    /* about 4 pixels a frame */
#define DashSetUpQSpeed       0x20    /* replaced by SlideQSpeed before any move */
#define DashTime              5       /* the dash moves on the frames the timer reads 4 to 1 */
#define PauseMoveTime         5       /* the pause's last 4 frames are already movement */
#define WalkTurnRate          0x20
#define PauseIndexMask        0x03
#define GelPauseTimes         4       /* the Gel's set of Zol_PauseTimes starts here */

/* The grid: a square is $10; a row's Y has low nibble $D. */
#define GridFineMask          0x0F
#define GridRowY              0x0D
#define SquareHalf            0x08
#define SquareMask            0xF0

#define Dir_Horizontal        (Dir_Right | Dir_Left)
#define Dir_Vertical          (Dir_Down | Dir_Up)

/* Drawing. */
#define ZolAnimBit            0x08    /* frame image 1 on the frames this bit of FrameCounter is clear */
#define GelAnimBit            0x02
#define GelDrawOffsetX        4       /* a Gel is narrow: drawn 4 pixels right */
#define GelSpriteAttr         0x03    /* palette 3 */

/* Scratch bytes. */
#define NewObjectType   Tmp[0x00]   /* Shooter_ShootLimited: the type to make */
#define RowAlignMask    Tmp[0x00]   /* Zol_CheckCollisions: Dir_Horizontal when on a grid row */
#define MiddleX         Tmp[0x02]   /* Gel_CheckCollisions: overwritten at once by Obj_GetMiddle */
#define MiddleY         Tmp[0x03]
#define MovingDir       Tmp[0x0F]   /* Obj_MoveByQSpeed's and Room_BoundDir's direction */

/* ------------------------------------------------------------------------------------------------
 * Zol_Update  bank 4 $84CB                                                             asm:Zol_Update
 * Updates a Zol (type $13): runs its state, tests collisions (state 0 only) and draws it.
 *
 * zol_index = object slot. Frame images 0 and 1 alternate every 8 frames.
 */
void Zol_Update(u8 zol_index /*X*/)  /* clobbers X */
{
    zol_index = Zol_UpdateState(zol_index);
    zol_index = Zol_CheckCollisions(zol_index);
    Anim_FetchObjPosForSpriteDescriptor(zol_index);
    u8 frame = (FrameCounter & ZolAnimBit) ? 0 : 1;
    Anim_DrawObjectMirrored(frame, zol_index);
}

/* ------------------------------------------------------------------------------------------------
 * Zol_UpdateState  bank 4 $84E1                                                   asm:Zol_UpdateState
 * Runs the Zol's state handler: 0 wander, 1 slide after a hit, 2 split.
 */
u8 Zol_UpdateState(u8 zol_index /*X*/)  /* returns X */
{
    switch (TableJump(ObjState[zol_index], Zol_UpdateState_JumpTable)) {
    case ZolState_Wander: return Zol_State0Wander(zol_index);
    case ZolState_Slide:  Zol_State1Slide(zol_index); break;
    case ZolState_Split:  Zol_State2Split(zol_index); break;
    }
    return zol_index;
}

/* ------------------------------------------------------------------------------------------------
 * Zol_State0Wander  bank 4 $84EC                                                 asm:Zol_State0Wander
 * Zol state 0: walks with pauses at q-speed $18 (0.375 px/frame).
 */
u8 Zol_State0Wander(u8 zol_index /*X*/)  /* returns X */
{
    return Zol_WalkAndPause(ZolQSpeed, zol_index);
}

/* ------------------------------------------------------------------------------------------------
 * Zol_State1Slide  bank 4 $84F1                                                   asm:Zol_State1Slide
 * Zol state 1: slides straight at q-speed $FF until a tile or the room boundary blocks it.
 *
 * The direction is the weapon's (the hit set ObjDir). No collision test in this state. Blocked, it
 * splits on the next frame. Also state 1 of the Vire.
 */
void Zol_State1Slide(u8 zol_index /*X*/)
{
    if (Gel_MoveSplitting(zol_index))
        ObjState[zol_index]++;                  /* ZolState_Split */
}

/* ------------------------------------------------------------------------------------------------
 * Zol_State2Split  bank 4 $84F9                                                   asm:Zol_State2Split
 * Zol state 2: destroys the Zol and creates two child Gels facing opposite ways.
 *
 * A Zol facing up or down gives Gels facing left and right; facing left or right, up and down. The first
 * Gel always finds a slot (the Zol's own was just freed). Quirk kept: when the second finds none, its
 * slot is 0 and Link's ObjState, ObjGridOffset and ObjDir are written; RoomObjCount went up anyway.
 */
void Zol_State2Split(u8 zol_index /*X*/)
{
    RoomObjCount++;                             /* one Zol becomes two Gels */
    Obj_DestroyMonster(zol_index);              /* keeps the slot's position, direction and offset */

    u8 first_gel = Zol_CreateChildGel(zol_index);
    u8 dir = ObjDir[zol_index] >= Dir_Down ? Dir_Left : Dir_Up;
    ObjDir[first_gel] = dir;
    u8 second_gel = Zol_CreateChildGel(zol_index);
    ObjDir[second_gel] = dir >> 1;              /* the opposite: right, or down */
}

/* ------------------------------------------------------------------------------------------------
 * Zol_CreateChildGel  bank 4 $8519                                             asm:Zol_CreateChildGel
 * Creates one child Gel (type $14) at the Zol's position, in state 0.
 *
 * Returns the Gel's slot, or 0 when none was free (the result of Shooter_ShootLimited is not tested).
 * The new slot is uninitialized with the spawn cloud: the Gel is initialized (Walker_Init) and shows the
 * cloud before it moves. A ChildGel is not a counted shot.
 */
u8 Zol_CreateChildGel(u8 zol_index /*X*/)  /* returns Y */
{
    NewObjectType = ChildGel;
    u8 gel_index;
    Shooter_ShootLimited(&gel_index);
    ObjState[gel_index] = GelState_SetUpDash;          /* shots start in ShotState_Flying */
    ObjGridOffset[gel_index] = ObjGridOffset[zol_index];
    return gel_index;
}

/* ------------------------------------------------------------------------------------------------
 * Zol_CheckCollisions  bank 4 $852C                                           asm:Zol_CheckCollisions
 * Tests a wandering Zol against Link and his weapons and starts the split when it was hit.
 *
 * Only in state 0. A hit that leaves it alive and shoved (invincibility timer running: not the
 * boomerang, which only stuns) starts the split. If Link faces along a grid line the Zol stands on (a
 * row for left and right, a column for up and down), it slides first; else it splits where it is. The
 * test uses Link's facing, not the Zol's.
 */
u8 Zol_CheckCollisions(u8 zol_index /*X*/)  /* returns X */
{
    if (ObjState[zol_index] != ZolState_Wander)
        return zol_index;
    zol_index = Gel_CheckCollisions(zol_index);
    if (ObjMetastate[zol_index] != Metastate_Normal || ObjInvincibilityTimer[zol_index] == 0)
        return zol_index;

    RowAlignMask = (ObjY[zol_index] & GridFineMask) == GridRowY ? Dir_Horizontal : Dir_None;
    u8 column_mask = (ObjX[zol_index] & GridFineMask) == 0 ? Dir_Vertical : Dir_None;
    u8 slide_dirs = column_mask | RowAlignMask;
    if (slide_dirs & ObjDir[Link_Id])
        ObjState[zol_index] += ZolState_Slide;
    else
        ObjState[zol_index] += ZolState_Split;
    return zol_index;
}

/* ------------------------------------------------------------------------------------------------
 * Gel_Init  bank 4 $8561                                                                 asm:Gel_Init
 * Initializes a Gel placed by the room (type $15): state 2 (wander), then the walker init.
 *
 * Child Gels use Walker_Init alone and so begin with the dash.
 */
void Gel_Init(u8 gel_index /*X*/)
{
    ObjState[gel_index] = GelState_Wander;
    Walker_Init(gel_index);
}

/* ------------------------------------------------------------------------------------------------
 * Gel_Update  bank 4 $8568                                                             asm:Gel_Update
 * Updates a Gel (types $14, $15): moves, tests collisions in every state, and draws it.
 *
 * A Gel is narrow: its X is moved right for the drawing and put back. Frame images 0 and 1 alternate
 * every 2 frames.
 */
void Gel_Update(u8 gel_index /*X*/)  /* clobbers X */
{
    gel_index = Gel_Move(gel_index);
    gel_index = Gel_CheckCollisions(gel_index);

    u8 x = ObjX[gel_index];
    ObjX[gel_index] = x + GelDrawOffsetX;
    Anim_FetchObjPosForSpriteDescriptor(gel_index);
    u8 frame = (FrameCounter & GelAnimBit) ? 0 : 1;
    Anim_SetSpriteDescriptorAttributes(GelSpriteAttr);
    gel_index = Anim_DrawObjectNotMirrored(frame, gel_index);
    ObjX[gel_index] = x;
}

/* ------------------------------------------------------------------------------------------------
 * Gel_Move  bank 4 $858F                                                                 asm:Gel_Move
 * Moves a Gel by state: 0 set up the dash, 1 dash away from the split, 2 wander with pauses.
 *
 * The dash moves at SlideQSpeed while the timer reads 4 to 1 unless blocked; then the Gel snaps to the
 * nearest grid square and wanders. Quirk kept: the snap of Y adds the carry of the snap of X.
 */
u8 Gel_Move(u8 gel_index /*X*/)  /* returns X */
{
    u8 state = ObjState[gel_index];
    if (state == GelState_SetUpDash) {
        ObjQSpeedFrac[gel_index] = DashSetUpQSpeed;
        ObjTimer[gel_index] = DashTime;
        ObjState[gel_index]++;
        return gel_index;
    }
    if (state != GelState_Dash)
        return Zol_WalkAndPause(GelQSpeed, gel_index);      /* falls in */

    if (ObjTimer[gel_index] != 0 && !Gel_MoveSplitting(gel_index))
        return gel_index;                                   /* moved, not blocked */

    u16 x = ObjX[gel_index] + SquareHalf;
    bool carry = x > 0xFF;
    ObjX[gel_index] = (u8)x & SquareMask;
    ObjY[gel_index] = ((u8)(ObjY[gel_index] + SquareHalf + carry) & SquareMask) | GridRowY;
    ObjGridOffset[gel_index] = 0;
    ObjState[gel_index]++;                                  /* GelState_Wander */
    return gel_index;
}

/* ------------------------------------------------------------------------------------------------
 * Zol_WalkAndPause  bank 4 $85C8                                                 asm:Zol_WalkAndPause
 * Walks a Zol or Gel one grid square at a time as a wanderer, with a random pause at each square.
 *
 * While the timer is PauseMoveTime or more it stands still; below, it moves as a wanderer. On a grid
 * point with the timer at 0 a new pause is drawn from Zol_PauseTimes (the Gel's set is the second half).
 * No knockback here; the clock and a stun stop it inside Walker_Move.
 */
u8 Zol_WalkAndPause(u8 qspeed /*A*/, u8 walker_index /*X*/)  /* returns X */
{
    ObjQSpeedFrac[walker_index] = qspeed;
    if (ObjTimer[walker_index] >= PauseMoveTime)
        return walker_index;
    Wanderer_ObjTurnRate[walker_index] = WalkTurnRate;
    walker_index = Wanderer_MoveAndTurn(walker_index);

    if ((ObjGridOffset[walker_index] | ObjTimer[walker_index]) != 0)
        return walker_index;
    u8 index = Random[walker_index] & PauseIndexMask;
    if (ObjType[walker_index] != Zol)
        index += GelPauseTimes;
    ObjTimer[walker_index] = Zol_PauseTimes[index];
    return walker_index;
}

/* ------------------------------------------------------------------------------------------------
 * Gel_MoveSplitting  bank 4 $85FE                                               asm:Gel_MoveSplitting
 * Moves a struck Zol or a new child Gel straight ahead at q-speed $FF (about 4 px/frame).
 *
 * Returns true (carry) when blocked, nothing moved. The tile ahead is tested only on a grid point; the
 * room boundary every frame.
 */
bool Gel_MoveSplitting(u8 obj_index /*X*/)
{
    ObjQSpeedFrac[obj_index] = SlideQSpeed;
    MovingDir = ObjDir[obj_index];
    if (ObjGridOffset[obj_index] == 0 && Tile_GetAheadOfObj(obj_index) >= RoomFirstUnwalkableTile)
        return true;
    if (Room_BoundDir(obj_index) == Dir_None)
        return true;
    Obj_MoveByQSpeed(obj_index);
    if ((ObjGridOffset[obj_index] & GridFineMask) == 0)
        ObjGridOffset[obj_index] = 0;           /* a whole square */
    return false;
}

/* ------------------------------------------------------------------------------------------------
 * Gel_CheckCollisions  bank 4 $8629                                           asm:Gel_CheckCollisions
 * Runs the common monster collision test (Link's weapons, then Link) for a Zol or Gel.
 *
 * The stores to [02], [03] are overwritten at once by Obj_GetMiddle in the collision code.
 */
u8 Gel_CheckCollisions(u8 obj_index /*X*/)  /* returns X */
{
    MiddleX = ObjX[obj_index];
    MiddleY = ObjY[obj_index];
    u8 unused_y;
    Collision_CheckMonsterVsWeaponsAndLink(&obj_index, &unused_y);
    return obj_index;
}

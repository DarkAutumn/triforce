/* bank4/monster-shots-fireballs.c: src/bank4/monster-shots-fireballs.asm as pseudo-C.
 *
 * Monster projectiles: making a fireball (Fireball, BossFireball), the update of the straight shots
 * (FlyingRock, $54, MonsterSwordShot, the magic shots, $5A), their bounce off Link's shield, their
 * destruction, and the fireball's aimed flight. Fireballs are not counted in MonsterShotCount; every other
 * shot is.
 */
#include "../zelda.h"

#define FireballOffsetX     4       /* a fireball appears 4 pixels right of its shooter */
#define BounceStepDistance  2       /* bounce distance added per frame */
#define BounceEndDistance   0x20    /* the bouncing shot is destroyed at this distance ($10 frames) */
#define FireballWaitTime    0x10    /* a new fireball holds still this many frames (it can already hit) */
#define AimIndexDiagonal    4       /* Dir_CalcAimSpeedIndex starts here and steps toward the longer axis */
#define FlashPaletteMask    0x03    /* a fireball's palette changes every frame */
#define RockSpriteOffsetX   4       /* a flying rock is drawn 4 pixels right */
#define RockSpriteAttr      0x00

/* Scratch bytes. */
#define NewObjectType   Tmp[0x00]   /* Fireball_Shoot: the type to make */
#define SpriteX         Tmp[0x00]   /* MonsterShot_Draw: the sprite's X, from Anim_FetchObjPosForSpriteDescriptor */
#define LinkHarmed      Tmp[0x06]   /* MonsterShot_CheckLinkCollision: 1 = the shot harmed Link */
#define DirToLinkY      Tmp[0x0A]   /* Dir_GetDirsAndDistancesToTarget: Dir_Up or Dir_Down */
#define DirToLinkX      Tmp[0x0B]   /* Dir_GetDirsAndDistancesToTarget: Dir_Left or Dir_Right */
#define FrameImage      Tmp[0x0D]   /* MonsterShot_Draw: the frame image, 0 */
#define MovingDir       Tmp[0x0F]   /* the direction Obj_MoveByQSpeed and Room_BoundDir take */

/* ------------------------------------------------------------------------------------------------
 * Fireball_Shoot  bank 4 $82AF                                                     asm:Fireball_Shoot
 * Creates a fireball object of the given type 4 pixels right of the shooter.
 *
 * shooter_index: kept as it came (the asm switches X to the new slot and back). *new_index = the
 * fireball's slot (the free slot search's answer, 0 when none was free). No limit but a free monster
 * slot. The new object is uninitialized: its next update runs its init, the one after aims it
 * (Fireball_Update, state 0).
 */
void Fireball_Shoot(u8 fireball_type /*A*/, u8 *shooter_index /*X in-out*/, u8 *new_index /*Y*/)
{
    NewObjectType = fireball_type;
    u8 type_seen;
    if (!Obj_FindEmptyMonsterSlot(&type_seen, new_index))
        return;
    u8 shooter = *shooter_index, fireball_index = *new_index;
    Obj_SetTypeAndClear(NewObjectType, fireball_index);
    ObjX[fireball_index] = ObjX[shooter] + FireballOffsetX;
    ObjY[fireball_index] = ObjY[shooter];
}

/* ------------------------------------------------------------------------------------------------
 * MonsterShot_Update  bank 4 $82D7                                             asm:MonsterShot_Update
 * Updates a straight-flying monster shot: types $53, $54, $57, $58, $59 and $5A.
 *
 * Any state but ShotState_Flying bounces. Destroyed at the room boundary or when it harms Link; the
 * FlyingRock and $54 also by an unwalkable tile ahead, and they hold still while their timer runs. A shot
 * the shield blocks starts to bounce instead.
 */
void MonsterShot_Update(u8 shot_index /*X*/)  /* clobbers X */
{
    MovingDir = ObjDir[shot_index];

    if ((ObjState[shot_index] & ShotState_Mask) != ShotState_Flying) {
        MonsterShot_Bounce(shot_index);
        return;
    }

    bool tile_shot = ObjType[shot_index] < Fireball;    /* FlyingRock or $54 */
    if (!tile_shot || ObjTimer[shot_index] == 0) {
        if (tile_shot && Tile_GetAheadOfObj(shot_index) >= RoomFirstUnwalkableTile) {
            MonsterShot_Destroy(shot_index);
            return;
        }
        if (Room_BoundDir(shot_index) == Dir_None) {   /* no shot crosses the room boundary */
            MonsterShot_Destroy(shot_index);
            return;
        }
        Obj_MoveByQSpeed(shot_index);
    }

    MonsterShot_CheckLinkCollision(shot_index);
    if (LinkHarmed) {
        MonsterShot_Destroy(shot_index);
        return;
    }
    MonsterShot_Draw(shot_index);       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * MonsterShot_Draw  bank 4 $8305                                                 asm:MonsterShot_Draw
 * Draws a monster shot according to its type; also the draw step of fireballs and bouncing shots.
 *
 * An arrow, a sword shot and the magic shots have their own drawing; the others are frame image 0, a
 * fireball (and $5A) in a palette that changes every frame, a flying rock 4 pixels right in palette 0.
 */
void MonsterShot_Draw(u8 shot_index /*X*/)  /* clobbers X */
{
    u8 type = ObjType[shot_index];
    if (type == MonsterArrow) {
        Arrow_Draw(shot_index);
        return;
    }
    if (type >= MonsterSwordShot && type <= MonsterMagicShot2) {
        SwordShot_DrawOrMagicShot(shot_index);
        return;
    }

    FrameImage = Anim_FetchObjPosForSpriteDescriptor(shot_index);
    u8 attributes = FrameCounter & FlashPaletteMask;
    if (ObjType[shot_index] < Fireball) {
        SpriteX += RockSpriteOffsetX;
        attributes = RockSpriteAttr;
    }
    Anim_SetSpriteDescriptorAttributes(attributes);
    u8 unused_x, unused_y;
    Anim_DrawObjectNotMirrored(FrameImage, shot_index, &unused_x, &unused_y);
}

/* ------------------------------------------------------------------------------------------------
 * MonsterShot_Destroy  bank 4 $833B                                           asm:MonsterShot_Destroy
 * Destroys a monster shot; MonsterShotCount is decremented unless it is a fireball ($55, $56).
 */
void MonsterShot_Destroy(u8 shot_index /*X*/)
{
    u8 type = ObjType[shot_index];
    if (type == Fireball || type == BossFireball) {
        Obj_DestroyMonster(shot_index);       /* not counted */
        return;
    }
    MonsterShot_DestroyCounted(shot_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * MonsterShot_DestroyCounted  bank 4 $8346                             asm:MonsterShot_DestroyCounted
 * Destroys a counted shot (also monster arrows and boomerangs): decrements MonsterShotCount first.
 */
void MonsterShot_DestroyCounted(u8 shot_index /*X*/)
{
    MonsterShotCount--;
    Obj_DestroyMonster(shot_index);
}

/* ------------------------------------------------------------------------------------------------
 * MonsterShot_Bounce  bank 4 $834C                                             asm:MonsterShot_Bounce
 * Moves a shot that Link's shield blocked: 2 pixels per frame the way Link faced, for $10 frames.
 *
 * The sideways step is 1 pixel a frame. No collision test runs in this state. Quirk kept: the X steps of
 * Link facing left and right are read past the end of MonsterShot_BounceStepsX, from
 * MonsterShot_BounceStepsY ($FE, $02).
 */
void MonsterShot_Bounce(u8 shot_index /*X*/)  /* clobbers X */
{
    u8 dir_index;
    Dir_GetOpposite(MonsterShot_ObjBounceDir[shot_index], &dir_index);   /* the opposite is not used */
    ObjY[shot_index] += MonsterShot_BounceStepsY[dir_index];
    ObjX[shot_index] += MonsterShot_BounceStepsX[dir_index];

    MonsterShot_ObjBounceDist[shot_index] += BounceStepDistance;
    if (MonsterShot_ObjBounceDist[shot_index] >= BounceEndDistance)
        MonsterShot_Destroy(shot_index);
    else
        MonsterShot_Draw(shot_index);
}

/* ------------------------------------------------------------------------------------------------
 * MonsterShot_CheckLinkCollision  bank 4 $8371                     asm:MonsterShot_CheckLinkCollision
 * Tests a shot against Link and starts its bounce (state $30) when it touched him.
 *
 * Link_CheckMonsterTouch sets LinkHarmed and IsShotCollidingWithLink (any touch, blocked or not). The
 * bounce distance is cleared every call; it is also the shot's ObjGridOffset, so the grid limit of
 * Obj_MoveByQSpeed never stops a flying shot. A harmful touch also gets ShotState_Bounce; the callers
 * destroy that shot.
 */
void MonsterShot_CheckLinkCollision(u8 shot_index /*X*/)
{
    MonsterShot_ObjBounceDist[shot_index] = 0;
    Link_CheckMonsterTouch(shot_index);
    if (IsShotCollidingWithLink) {
        MonsterShot_ObjBounceDir[shot_index] = ObjDir[Link_Id];   /* bounces the way Link faces */
        ObjState[shot_index] = ShotState_Bounce;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Fireball_Update  bank 4 $8399                                                   asm:Fireball_Update
 * Updates a fireball (types $55, $56): aims at Link once, holds still, then flies straight.
 *
 * State 0 (its first update): aims at Link's position (not the chase target): the direction on each axis
 * (left or up when equal) and one of 9 speed pairs; nothing is drawn or tested that frame. Then it holds
 * still FireballWaitTime frames, drawn and able to hit Link, and flies on both axes each frame.
 * Destroyed at the room boundary and on any touch of Link, harmful or blocked; no tile test.
 */
void Fireball_Update(u8 fireball_index /*X*/)  /* clobbers X */
{
    if (ObjState[fireball_index] == 0) {
        Fireball_ObjPosFracX[fireball_index] = 0;
        Fireball_ObjPosFracY[fireball_index] = 0;
        Dir_GetDirsAndDistancesToTarget(Link_Id, fireball_index);
        Fireball_ObjDirToTargetX[fireball_index] = DirToLinkX;
        Fireball_ObjDirToTargetY[fireball_index] = DirToLinkY;
        ObjDir[fireball_index] = DirToLinkY | DirToLinkX;    /* always one bit of each axis */

        u8 aim_index = Dir_CalcAimSpeedIndex(AimIndexDiagonal);   /* 0 along X .. 8 along Y */
        Fireball_ObjQSpeedX[fireball_index] = Fireball_QSpeedsX[aim_index];
        Fireball_ObjQSpeedY[fireball_index] = Fireball_QSpeedsY[aim_index];
        ObjState[fireball_index] = ShotState_Flying;
        ObjTimer[fireball_index] = FireballWaitTime;
        return;
    }

    if (ObjTimer[fireball_index] == 0) {
        bool crossed = Room_BoundDirA(ObjDir[fireball_index], fireball_index);   /* Z: the bound zeroed it */
        if (crossed) {
            Obj_DestroyMonster(fireball_index);
            return;
        }
        /* The move works along one axis: once per axis, with that axis's direction, speed and fraction. */
        MovingDir = Fireball_ObjDirToTargetX[fireball_index];
        Fireball_ObjPosFracX[fireball_index] = Fireball_MoveOneAxis(Fireball_ObjQSpeedX[fireball_index],
                                                                    fireball_index, Fireball_ObjPosFracX[fireball_index]);
        MovingDir = Fireball_ObjDirToTargetY[fireball_index];
        Fireball_ObjPosFracY[fireball_index] = Fireball_MoveOneAxis(Fireball_ObjQSpeedY[fireball_index],
                                                                    fireball_index, Fireball_ObjPosFracY[fireball_index]);
    }

    MonsterShot_CheckLinkCollision(fireball_index);
    if (IsShotCollidingWithLink) {
        Obj_DestroyMonster(fireball_index);
        return;
    }
    MonsterShot_Draw(fireball_index);
}

/* ------------------------------------------------------------------------------------------------
 * Fireball_MoveOneAxis  bank 4 $8407                                         asm:Fireball_MoveOneAxis
 * Moves a fireball along one axis with that axis's own q-speed and position fraction.
 *
 * MovingDir = the direction on this axis. Returns the new position fraction; ObjQSpeedFrac and ObjPosFrac
 * keep this axis's values.
 */
u8 Fireball_MoveOneAxis(u8 qspeed /*A*/, u8 fireball_index /*X*/, u8 position_fraction /*Y*/)
{
    ObjQSpeedFrac[fireball_index] = qspeed;
    ObjPosFrac[fireball_index] = position_fraction;
    Obj_MoveByQSpeed(fireball_index);
    return ObjPosFrac[fireball_index];
}

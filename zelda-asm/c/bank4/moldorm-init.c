/* bank4/moldorm-init.c: src/bank4/moldorm-init.asm as pseudo-C.
 *
 * The Moldorm's init: the one Moldorm object of the room becomes ten segments in slots 1-$0A, two worms of
 * five with their heads in slots MoldormHeadA_Id and MoldormHeadB_Id, all at the same start point.
 */
#include "../zelda.h"

#define MoldormSegmentCount   10
#define MoldormStartX         0x80
#define MoldormStartY         0x70
#define MoldormFlyerSpeed     0x80    /* Flyer_Move: one pixel every 2 frames; also the top speed */
#define MoldormFirstTurns     1       /* a head's first state ends at its first update with ObjTimer 0 */
#define MoldormRoomObjCount   8       /* not 10; no effect: one kill clears a room whose first type is Moldorm */
#define EightWayIndexMask     0x07    /* a random index into Dir_EightWayDirs */

/* ------------------------------------------------------------------------------------------------
 * Moldorm_Init  bank 4 $93E2                                                         asm:Moldorm_Init
 * Creates the ten Moldorm segments (two worms of five) in object slots $01-$0A.
 *
 * ObjAttr and ObjHP of slot 1 are already loaded by Obj_Init; every segment copies them. Only the heads
 * get a direction (random, 8-way); a segment with no direction is neither moved, drawn nor hittable until
 * the direction propagation reaches it. Every ObjUninitialized is cleared, so this runs once per room.
 */
void Moldorm_Init(void)
{
    for (int segment = MoldormSegmentCount; segment >= 1; segment--) {
        ObjX[segment] = MoldormStartX;
        ObjY[segment] = MoldormStartY;
        ObjDir[segment] = Dir_None;
        Moldorm_ObjBounceDir[segment] = Dir_None;
        ObjMetastate[segment] = Metastate_Normal;
        ObjUninitialized[segment] = false;
        ObjAttr[segment] = ObjAttr[FirstMonster_Id];
        ObjHP[segment] = ObjHP[FirstMonster_Id];
        Flyer_ObjSpeed[segment] = MoldormFlyerSpeed;
        Flyer_ObjFlyingState[segment] = FlyerState_Chase;
        ObjType[segment] = Moldorm;
    }

    /* Each head's random direction is also its old direction, which the next segment takes over at the
     * first propagation. */
    u8 dir_a = Dir_EightWayDirs[Random[MoldormHeadA_Id] & EightWayIndexMask];
    ObjDir[MoldormHeadA_Id] = dir_a;
    Moldorm_ObjOldDir[MoldormHeadA_Id] = dir_a;
    u8 dir_b = Dir_EightWayDirs[Random[MoldormHeadB_Id] & EightWayIndexMask];
    ObjDir[MoldormHeadB_Id] = dir_b;
    Moldorm_ObjOldDir[MoldormHeadB_Id] = dir_b;

    /* Flyer_State2Chase uses up a turn before turning: with one turn the first state ends at once, and
     * Moldorm_ChangeFlyingState picks a state at random. */
    Flyer_ObjTurns[MoldormHeadA_Id] = MoldormFirstTurns;
    Flyer_ObjTurns[MoldormHeadB_Id] = MoldormFirstTurns;
    FlyerMaxSpeedFrac = MoldormFlyerSpeed;      /* the Moldorm's flight has no speed-up state */
    RoomObjCount = MoldormRoomObjCount;
}

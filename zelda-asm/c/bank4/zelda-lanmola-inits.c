/* bank4/zelda-lanmola-inits.c: asm/bank4/zelda-lanmola-inits.asm as pseudo-C.
 *
 * Two init routines: Zelda (slot 1) with the fire prison (slots 2-5), and the Lanmola, which fills
 * slots 1-$0A with two worms of five segments.
 */
#include "../zelda.h"

/* Zelda's room. */
#define ZeldaRoomLastSlot     0x05    /* Zelda in slot 1, the prison fires in 2-5 */
#define Zelda_Id              0x01

/* The Lanmola. */
#define LanmolaSegmentCount   10
#define LanmolaStartX         0x40
#define LanmolaStartY         0x8D
#define LanmolaHeadA_Id       0x05    /* the heads; the tails are slots 1 and 6 */
#define LanmolaHeadB_Id       0x0A
#define LanmolaSpeedBase      0x39    /* speed = type - $39: 1 or 2 pixels a frame */
#define LanmolaRoomObjCount   8       /* not 10; no effect: only the heads' deaths count */

/* ------------------------------------------------------------------------------------------------
 * Zelda_Init  bank 4 $A8CA                                                             asm:Zelda_Init
 * Places Zelda in object slot 1 and the fire prison's four fires in slots 2-5.
 *
 * The prison fires keep the uninitialized flag of room entry: each is initialized as a FirePrison on its
 * own first update.
 */
void Zelda_Init(void)  /* clobbers X */
{
    for (u8 slot = ZeldaRoomLastSlot; slot != 0; slot--) {
        ObjX[slot] = Zelda_RoomObjXs[slot - 1];
        ObjY[slot] = Zelda_RoomObjYs[slot - 1];
        ObjType[slot] = FirePrison;
    }
    ObjType[Zelda_Id] = Zelda;
}

/* ------------------------------------------------------------------------------------------------
 * Lanmola_Init  bank 4 $A8E4                                                         asm:Lanmola_Init
 * Makes the ten Lanmola segments (two worms of five) in object slots $01-$0A.
 *
 * Slot 1 holds the room's Lanmola with ObjAttr and ObjHP set; every segment copies its attributes, HP
 * and type. Only the heads get a direction (up); the others start moving as Lanmola_Update hands the
 * directions down. Initialized flags cleared: no spawn cloud, no init of their own.
 */
void Lanmola_Init(void)
{
    for (int segment = LanmolaSegmentCount; segment >= 1; segment--) {
        ObjX[segment] = LanmolaStartX;
        ObjY[segment] = LanmolaStartY;
        ObjDir[segment] = Dir_None;
        ObjMetastate[segment] = Metastate_Normal;
        ObjUninitialized[segment] = false;
        ObjAttr[segment] = ObjAttr[FirstMonster_Id];
        ObjHP[segment] = ObjHP[FirstMonster_Id];
        ObjType[segment] = ObjType[FirstMonster_Id];
    }

    /* The same value goes to ObjMovingLimit of the heads, which the Lanmola code does not read. */
    ObjDir[LanmolaHeadA_Id] = Dir_Up;
    ObjMovingLimit[LanmolaHeadA_Id] = Dir_Up;
    ObjDir[LanmolaHeadB_Id] = Dir_Up;
    ObjMovingLimit[LanmolaHeadB_Id] = Dir_Up;

    Lanmola_Type = ObjType[FirstMonster_Id];
    Lanmola_Speed = Lanmola_Type - LanmolaSpeedBase;
    RoomObjCount = LanmolaRoomObjCount;
}

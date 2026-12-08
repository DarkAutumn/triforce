/* bank1/trap-rupee-stash.c: src/bank1/trap-rupee-stash.asm as pseudo-C (code bank 1).
 *
 * The dungeon blade traps (one generator object in slot 1 becomes six or four traps at fixed spots) and
 * the room of ten rupees (one stash object becomes ten rupees in a diamond). Link's weapons cannot touch a
 * trap; it senses and moves even while it cannot hurt Link (clock held, Link invincible).
 */
#include "../zelda.h"

/* Scratch bytes. */
#define InitType        Tmp[0x00]    /* Obj_InitSimpleObject's type */
#define InitAttr        Tmp[0x01]    /*   and attributes */
#define TurnPoint       Tmp[0x00]    /* Trap_Update_Full: the turning point on the moving axis */
#define MovingDir       Tmp[0x0F]

#define RupeeStash          0x35
#define RupeeCount          0x0A     /* slots $0A down to 1 */
#define SixTraps            0x49     /* also the type of every trap */
#define LastOfSixTraps      5        /* trap numbers 0-5, or 0-3 for a $4A generator */
#define LastOfFourTraps     3

#define TrapState_Resting   0
#define TrapState_ChargingBit 0x01   /* odd: charging (1); even: returning (2) */
#define TrapSenseDistance   0x0E     /* Link nearer than this on the other axis triggers the trap */
#define TrapChargeQSpeed    0x70     /* 1.75 pixels a frame */
#define TrapReturnQSpeed    0x20     /* half a pixel a frame */
#define GridOffsetFineMask  0x0F
#define TrapTurnX           0x78     /* the room's middle */
#define TrapTurnY           0x90
#define TrapTurnDistance    5        /* turns round nearer than this to the turning point */

#define RupeeTouchDistance  9
#define Slot_Rupee          0x16     /* item slot: the rupee's tiles and palette rule */
#define SignBit             0x80     /* the sign of a byte taken as signed (the N flag) */

/* |a - b| as the asm computes it: an 8-bit difference through Math_Abs. */
static u8 Distance(u8 a, u8 b)
{
    u8 d = a - b;
    return Math_Abs(d, d & SignBit);
}

/* ------------------------------------------------------------------------------------------------
 * RupeeStash_Init_Full  bank 1 $A2E2                                            asm:RupeeStash_Init_Full
 * Turns the rupee stash object (type $35) into ten rupee objects in object slots $0A-$01.
 *
 * The stash is the room's only object, in slot 1, so it overwrites itself with the first rupee. Every
 * rupee shows the spawn cloud first.
 */
void RupeeStash_Init_Full(u8 stash_index /*X*/)  /* clobbers X */
{
    InitAttr = ObjAttr[stash_index];
    InitType = RupeeStash;
    for (u8 slot = RupeeCount; slot != 0; slot--) {
        Obj_InitSimpleObject(slot);
        ObjX[slot] = RupeeStash_RupeeXs[slot - 1];
        ObjY[slot] = RupeeStash_RupeeYs[slot - 1];
    }
}

/* ------------------------------------------------------------------------------------------------
 * Obj_InitSimpleObject  bank 1 $A2FE                                            asm:Obj_InitSimpleObject
 * Gives object slot X a type and attributes and marks it as already initialized.
 *
 * With ObjUninitialized = 0 the type's init routine is not run for this slot.
 */
void Obj_InitSimpleObject(u8 obj_index /*X*/)
{
    ObjType[obj_index] = InitType;
    ObjUninitialized[obj_index] = 0;
    ObjAttr[obj_index] = InitAttr;
}

/* ------------------------------------------------------------------------------------------------
 * Trap_Init_Full  bank 1 $A31A                                                        asm:Trap_Init_Full
 * Turns the trap generator (type $49 or $4A) into six or four traps of type $49 at fixed spots.
 *
 * Trap number n goes in slot CurObjIndex + n; the generator sits in slot 1, so the traps are slots 1-6 or
 * 1-4 (Trap_AllowedDirs fits only that).
 */
void Trap_Init_Full(u8 generator_index /*X*/)  /* clobbers X */
{
    InitAttr = ObjAttr[generator_index];
    InitType = SixTraps;
    s8 last = ObjType[generator_index] == SixTraps ? LastOfSixTraps : LastOfFourTraps;
    for (s8 trap = last; trap >= 0; trap--) {
        u8 slot = trap + CurObjIndex;
        ObjX[slot] = Trap_StartXs[trap];
        ObjY[slot] = Trap_StartYs[trap];
        Obj_InitSimpleObject(slot);
    }
}

/* A resting trap's charge toward Link, if its slot allows the direction. start_coord and dir are stored
 * even when the charge is refused. asm:Trap_Update_Full@TryCharge */
static void TryCharge(u8 trap_index, u8 start_coord, u8 dir)
{
    ObjMovingLimit[trap_index] = start_coord;
    ObjDir[trap_index] = dir;
    if (dir & Trap_AllowedDirs[trap_index - 1]) {
        ObjState[trap_index]++;
        ObjQSpeedFrac[trap_index] = TrapChargeQSpeed;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Trap_Update_Full  bank 1 $A34A                                                   asm:Trap_Update_Full
 * Updates one blade trap: waits for Link to line up, charges to the room's middle, creeps back.
 *
 * Resting: Link less than TrapSenseDistance from the trap's Y (top-left corners) makes it want to go right
 * or left toward him; else less than that from its X, down or up. It charges only in a direction its slot
 * allows; a refused horizontal wish is not followed by the vertical test. Charging: until nearer than
 * TrapTurnDistance to the room's middle on its axis, then it turns round. Returning: until exactly back at
 * its start, then it rests. The touch on Link is tested twice while it moves.
 */
void Trap_Update_Full(u8 trap_index /*X*/)  /* clobbers X */
{
    if (ObjState[trap_index] == TrapState_Resting) {
        if (Distance(ObjY[Link_Id], ObjY[trap_index]) < TrapSenseDistance && ObjX[Link_Id] != ObjX[trap_index]) {
            u8 dir = ObjX[Link_Id] > ObjX[trap_index] ? Dir_Right : Dir_Left;
            TryCharge(trap_index, ObjX[trap_index], dir);
        } else if (Distance(ObjX[Link_Id], ObjX[trap_index]) < TrapSenseDistance
                   && ObjY[Link_Id] != ObjY[trap_index]) {
            u8 dir = ObjY[Link_Id] > ObjY[trap_index] ? Dir_Down : Dir_Up;
            TryCharge(trap_index, ObjY[trap_index], dir);   /* asm: BNE, always taken (Y is never 0) */
        }
        Trap_DrawAndCheckCollisions(trap_index);
        return;
    }

    /* Charging or returning: Obj_MoveByQSpeed stops at a grid offset of $10 or -$10, so the offset is
     * put back to 0 on every grid point to keep the trap going. */
    MovingDir = ObjDir[trap_index];
    Obj_MoveByQSpeed(trap_index);
    if ((ObjGridOffset[trap_index] & GridOffsetFineMask) == 0)
        ObjGridOffset[trap_index] = 0;
    Link_CheckMonsterTouch(trap_index);

    u8 coord = ObjX[trap_index];
    TurnPoint = TrapTurnX;
    if (ObjDir[trap_index] & Dir_Vertical) {
        coord = ObjY[trap_index];
        TurnPoint = TrapTurnY;
    }

    if (ObjState[trap_index] & TrapState_ChargingBit) {
        if (Distance(coord, TurnPoint) < TrapTurnDistance) {
            u8 dir_index;
            ObjDir[trap_index] = Dir_GetOpposite(ObjDir[trap_index], &dir_index);
            ObjQSpeedFrac[trap_index] = TrapReturnQSpeed;
            ObjState[trap_index]++;
        }
    } else if (coord == ObjMovingLimit[trap_index]) {
        ObjState[trap_index] = TrapState_Resting;
    }
    Trap_DrawAndCheckCollisions(trap_index);
}

/* ------------------------------------------------------------------------------------------------
 * Trap_DrawAndCheckCollisions  bank 1 $A3EB                             asm:Trap_DrawAndCheckCollisions
 * Shared tail of Trap_Update_Full: tests the collision with Link and draws the trap.
 */
void Trap_DrawAndCheckCollisions(u8 trap_index /*X*/)  /* clobbers X */
{
    Person_DrawAndCheckCollisions_Common(trap_index);
}

/* ------------------------------------------------------------------------------------------------
 * RupeeStash_Update_Full  bank 1 $A3EE                                        asm:RupeeStash_Update_Full
 * Updates one rupee of the rupee stash: Link takes it by touching it, otherwise it is drawn.
 *
 * Taken when Link is nearer than RupeeTouchDistance on both axes: +1 rupee, the slot emptied, and
 * RoomObjCount = 0, so the room counts as cleared on leaving and the rupees left behind are lost. X is
 * kept on the stack.
 */
void RupeeStash_Update_Full(u8 rupee_index /*X*/)
{
    if (Distance(ObjY[Link_Id], ObjY[rupee_index]) < RupeeTouchDistance
        && Distance(ObjX[Link_Id], ObjX[rupee_index]) < RupeeTouchDistance) {
        Item_TakeOneRupee();
        Obj_DestroyMonster(rupee_index);
        RoomObjCount = 0;
        return;
    }
    Anim_FetchObjPosForSpriteDescriptor(rupee_index);
    Item_DrawInInventory(Slot_Rupee, Slot_Rupee);   /* X: the palette rule, Y: the tiles */
}

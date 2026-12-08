/* bank1/shot-aim-boomerang-speed.c: asm/bank1/shot-aim-boomerang-speed.asm as pseudo-C (code bank 1, run from
 * RAM).
 *
 * Moving a shot one axis at a time inside the room bounds; the direction and distance from one object to
 * another; one of nine aim angles for fireballs and returning boomerangs; the returning boomerang's speed.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define NearAxes        Tmp[0x00]    /* count of axes nearer than ReachDistance */
#define AimIndex        Tmp[0x00]    /* Dir_CalcAimSpeedIndex: the index being stepped */
#define SmallerCoord    Tmp[0x01]
#define AimStep         Tmp[0x01]    /* Dir_CalcAimSpeedIndex: -1 toward horizontal, +1 toward vertical */
#define LargerCoord     Tmp[0x02]
#define DistanceX       Tmp[0x03]    /* Dir_CalcAimSpeedIndex: the larger distance, worn down */
#define DistanceY       Tmp[0x04]    /*   and the smaller one */
#define AxisDir         Tmp[0x0A]    /* the axis's direction to the target (the vertical one at the end) */
#define DirX            Tmp[0x0B]
#define KeepGridOffset  Tmp[0x0E]    /* Obj_MoveShot: 0 = add the pixels moved to the grid offset */

#define ShotBlocked         0x80     /* Obj_MoveShot's answer in KeepGridOffset */
#define ReachDistance       9        /* an axis nearer than this counts as reached */
#define AimHorizontal       0        /* the nine aim indexes: 0 horizontal .. 4 diagonal .. 8 vertical */
#define AimVertical         8
#define AimDiagonalSpread   8        /* distances differing by less than this keep the diagonal */
#define StepTowardX         0xFF     /* -1 */
#define StepTowardY         1
#define BoomerangState_StepMask      0xF0
#define BoomerangState_ReturningSlow 0x40
#define BoomerangState_ReturningFast 0x50

/* ------------------------------------------------------------------------------------------------
 * Obj_MoveShot  bank 1 (RAM) $7027                                                       asm:Obj_MoveShot
 * Moves a shot or boomerang along one direction unless that would cross a room bound.
 *
 * Blocked: KeepGridOffset = ShotBlocked, [0F] = 0 (no moving direction), nothing moves. The move runs with the grid offset
 * at 0, so its limits never stop a shot; with KeepGridOffset = 0 the offset then gains the signed pixels
 * moved (the boomerang's range counter), else it is put back.
 */
void Obj_MoveShot(u8 dir /*A*/, u8 obj_index /*X*/)
{
    if (Room_BoundDirA(dir, obj_index)) {
        KeepGridOffset = ShotBlocked;
        return;
    }
    u8 offset = ObjGridOffset[obj_index];
    ObjGridOffset[obj_index] = 0;
    Obj_MoveByQSpeed(obj_index);
    if (KeepGridOffset == 0)
        offset += ObjGridOffset[obj_index];
    ObjGridOffset[obj_index] = offset;
}

/* ------------------------------------------------------------------------------------------------
 * Dir_GetDirsAndDistancesToTarget  bank 1 (RAM) $704A                 asm:Dir_GetDirsAndDistancesToTarget
 * Finds the horizontal and vertical direction and distance from one object to another.
 *
 * Coordinates are top-left corners, compared unsigned; equal ones give left and up. NearAxes gains one per
 * axis nearer than ReachDistance (callers that read it clear it first).
 */
void Dir_GetDirsAndDistancesToTarget(u8 target_index /*A*/, u8 origin_index /*X*/)
{
    AxisDir = Dir_Left;
    DistanceX = Dir_GetAxisDirAndDistanceToTarget(ObjX[target_index], ObjX[origin_index]);
    DirX = AxisDir;

    AxisDir = Dir_Up;
    DistanceY = Dir_GetAxisDirAndDistanceToTarget(ObjY[target_index], ObjY[origin_index]);
}

/* ------------------------------------------------------------------------------------------------
 * Dir_CalcAimSpeedIndex  bank 1 (RAM) $706F                                    asm:Dir_CalcAimSpeedIndex
 * Picks one of nine aim angles (speed table index 0-8) from the two axis distances to a target.
 *
 * With g the larger and l the smaller distance: g - l < AimDiagonalSpread keeps the starting index (4,
 * diagonal); else it moves min(4, g / l) steps toward the longer axis (4 when l = 0). Returns the index
 * (Y, also AimIndex).
 */
u8 Dir_CalcAimSpeedIndex(u8 start_index /*Y*/)  /* returns Y */
{
    AimIndex = start_index;
    AimStep = StepTowardX;
    if (DistanceX < DistanceY) {
        u8 smaller = DistanceX;
        DistanceX = DistanceY;
        DistanceY = smaller;
        AimStep = StepTowardY;
    }

    if ((u8)(DistanceX - DistanceY) < AimDiagonalSpread)
        return AimIndex;
    do {
        AimIndex += AimStep;
        if (AimIndex == AimHorizontal || AimIndex == AimVertical)
            break;
        DistanceX -= DistanceY;
    } while (DistanceX >= DistanceY);
    return AimIndex;
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_SetReturnSpeed  bank 1 (RAM) $70AB                               asm:Boomerang_SetReturnSpeed
 * Sets a returning boomerang's q-speed: half in state $4x (which it also times), full otherwise.
 *
 * In the slow state ObjMovingLimit counts the calls down to the fast state. The return code calls this
 * twice a frame, so a limit of $20 lasts $10 frames.
 */
void Boomerang_SetReturnSpeed(u8 qspeed /*A*/, u8 obj_index /*X*/)
{
    ObjQSpeedFrac[obj_index] = qspeed;
    if ((ObjState[obj_index] & BoomerangState_StepMask) != BoomerangState_ReturningSlow)
        return;
    ObjQSpeedFrac[obj_index] >>= 1;
    if (--ObjMovingLimit[obj_index] == 0)
        ObjState[obj_index] = BoomerangState_ReturningFast;
}

/* ------------------------------------------------------------------------------------------------
 * Dir_GetAxisDirAndDistanceToTarget  bank 1 (RAM) $70C3             asm:Dir_GetAxisDirAndDistanceToTarget
 * Finds direction and distance from an origin to a target coordinate on one axis.
 *
 * AxisDir comes in as the axis's decreasing direction (left or up) and is turned (right or down) when the
 * target is greater. Returns the distance; leaves SmallerCoord and LargerCoord.
 */
u8 Dir_GetAxisDirAndDistanceToTarget(u8 target /*A*/, u8 origin /*Y*/)
{
    SmallerCoord = target;
    LargerCoord = origin;
    if (origin < target) {
        LargerCoord = target;
        SmallerCoord = origin;
        AxisDir >>= 1;                      /* left -> right, up -> down */
    }
    u8 distance = LargerCoord - SmallerCoord;
    if (distance < ReachDistance)
        NearAxes++;
    return distance;
}

/* ------------------------------------------------------------------------------------------------
 * Dir_ToTarget_Return  bank 1 (RAM) $70DC                                         asm:Dir_ToTarget_Return
 * Shared RTS; Bomb_Wield (bank1/bomb-candle-wield.asm) also branches here to return.
 */
void Dir_ToTarget_Return(void)
{
}

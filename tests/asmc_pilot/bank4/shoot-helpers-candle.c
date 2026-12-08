/* bank4/shoot-helpers-candle.c: REVIEW ONLY, the shooter routines of src/bank4/shoot-helpers-candle.asm.
 * They show a carry-flag result as bool, a register result as an out-parameter, and a chain of
 * fall-throughs (each routine runs on into the next) as calls.
 *
 * The shared failure exit Shooter_ReturnDidNotShoot (CLC / RTS) is each "return false" below:
 * inlined here: asm:Shooter_ReturnDidNotShoot
 */
#include "../zelda.h"

#define NewObjectType     Tmp[0x00]   /* the type to make, passed down the chain in [00] */
#define MaxMonsterShots   4           /* counted shots (types from FlyingRock up) in flight at once */

/* ------------------------------------------------------------------------------------------------
 * Shooter_ShootIfWanted  bank 4 $B179                                     asm:Shooter_ShootIfWanted
 * Makes a shot of type A for the monster in slot X, if that monster currently wants to shoot.
 *
 * shooter_index must equal CurObjIndex. Returns true (carry set) and *shot_index = the shot's slot when
 * it was made. When the monster does not want to shoot, *shot_index keeps the caller's Y. The "wants to
 * shoot" flag is not cleared here.
 */
bool Shooter_ShootIfWanted(u8 shot_type /*A*/, u8 shooter_index /*X*/, u8 *shot_index /*Y in-out*/)
{
    NewObjectType = shot_type;
    if (!Shooter_ObjWantsToShoot[shooter_index])
        return false;
    return Shooter_ShootLimited(shot_index);          /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Shooter_ShootLimited  bank 4 $B180                                       asm:Shooter_ShootLimited
 * Makes an object of type [00] in a free monster slot, enforcing the limit of 4 counted shots.
 *
 * NewObjectType = the type; CurObjIndex = the shooter's slot. Returns true and *new_index = the new slot
 * when made. Types below FlyingRock (a child Gel) are neither limited nor counted.
 */
bool Shooter_ShootLimited(u8 *new_index /*Y*/)
{
    u8 type_seen;                            /* the type in the last slot looked at; not used here */
    if (!Obj_FindEmptyMonsterSlot(&type_seen, new_index))
        return false;                        /* no free slot among the monster slots */
    bool counted_shot = NewObjectType >= FlyingRock;
    if (counted_shot) {
        if (MonsterShotCount >= MaxMonsterShots)
            return false;
        MonsterShotCount++;
    }
    return Shooter_Shoot(new_index);         /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Shooter_Shoot  bank 4 $B195                                                     asm:Shooter_Shoot
 * Makes an object of type [00] in slot EmptyMonsterSlot at the shooter's position and direction.
 *
 * Tests and counts nothing; the caller has set EmptyMonsterSlot. Always returns true, *new_index = the
 * slot. The new object starts flying with its timer at 0, so it moves at once.
 */
bool Shooter_Shoot(u8 *new_index /*Y*/)
{
    u8 shooter_index = CurObjIndex;
    u8 shot_index = EmptyMonsterSlot;

    Obj_SetTypeAndClear(NewObjectType, shot_index);
    ObjState[shot_index] = ShotState_Flying;
    ObjTimer[shot_index] = 0;
    ObjDir[shot_index] = ObjDir[shooter_index];
    ObjX[shot_index] = ObjX[shooter_index];
    ObjY[shot_index] = ObjY[shooter_index];
    *new_index = shot_index;
    return true;
}

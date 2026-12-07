/* bank4/shoot-helpers-candle.c: REVIEW ONLY, the shooter routines of src/bank4/shoot-helpers-candle.asm.
 * They show a carry-flag result as bool, a register result as an out-parameter, and a chain of
 * fall-throughs (each routine runs on into the next) as calls.
 *
 * The shared failure exit Shooter_ReturnDidNotShoot (CLC / RTS) is each "return false" below:
 * inlined here: asm:Shooter_ReturnDidNotShoot
 */
#include "../zelda.h"

/* ------------------------------------------------------------------------------------------------
 * Shooter_ShootIfWanted  bank 4 $B179                                     asm:Shooter_ShootIfWanted
 * Makes a shot of type A for the monster in slot X, if that monster currently wants to shoot.
 *
 * a = the shot's object type; x = the shooter's slot (must equal CurObjIndex).
 * Returns true (carry set) and *y = the shot's slot when it was made. [00] = the shot type.
 * The "wants to shoot" flag is not cleared here.
 */
bool Shooter_ShootIfWanted(u8 a, u8 x, u8 *y)
{
    Tmp[0x00] = a;
    if (Shooter_ObjWantsToShoot[x] == 0)
        return false;
    return Shooter_ShootLimited(y);          /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Shooter_ShootLimited  bank 4 $B180                                       asm:Shooter_ShootLimited
 * Makes an object of type [00] in a free monster slot, enforcing the limit of 4 counted shots.
 *
 * [00] = the type; CurObjIndex = the shooter's slot. Returns true and *y = the new slot when made.
 * Types below $53 (a child Gel) are neither limited nor counted; projectiles ($53 up) count in
 * MonsterShotCount.
 */
bool Shooter_ShootLimited(u8 *y)
{
    if (!Obj_FindEmptyMonsterSlot(y))
        return false;                        /* no free slot in $01-$0B */
    if (Tmp[0x00] >= 0x53) {
        if (MonsterShotCount >= 4)
            return false;                    /* 4 counted shots already in flight */
        MonsterShotCount++;
    }
    return Shooter_Shoot(y);                 /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Shooter_Shoot  bank 4 $B195                                                     asm:Shooter_Shoot
 * Makes an object of type [00] in slot EmptyMonsterSlot at the shooter's position and direction.
 *
 * Tests and counts nothing; the caller has set EmptyMonsterSlot. Always returns true, *y = the slot.
 * The new object starts in state $10 with timer 0, so it moves at once.
 */
bool Shooter_Shoot(u8 *y)
{
    u8 shooter = CurObjIndex;
    u8 shot = EmptyMonsterSlot;

    Obj_SetTypeAndClear(Tmp[0x00], shot);
    ObjState[shot] = 0x10;
    ObjTimer[shot] = 0;
    ObjDir[shot] = ObjDir[shooter];
    ObjX[shot] = ObjX[shooter];
    ObjY[shot] = ObjY[shooter];
    *y = shot;
    return true;
}

/* bank4/shoot-helpers-candle.c: asm/bank4/shoot-helpers-candle.asm as pseudo-C.
 *
 * How a monster makes a shot or a child object in a free monster slot (at most 4 counted shots at once), and
 * the fade that lights a dark dungeon room when candle fire burns in it. The shooter routines show a carry
 * result as bool, a register result as an out-parameter, and a chain of fall-throughs as calls.
 *
 * The shared failure exit Shooter_ReturnDidNotShoot (CLC / RTS) is each "return false" below:
 * inlined here: asm:Shooter_ReturnDidNotShoot
 */
#include "../zelda.h"

#define NewObjectType     Tmp[0x00]   /* the type to make, passed down the chain in [00] */
#define MaxMonsterShots   4           /* counted shots (types from FlyingRock up) in flight at once */

/* CandleState: the lighting of a dark room. */
#define CandleState_NotLit       0
#define CandleState_Brightening  1
#define CandleState_Lit          2
#define FadeCycle_DarkToLight    0xC0   /* fade series $40 (dark room) run backwards (bit 7): dark to light */
#define RoomAttrE_Dark           0x80   /* LevelBlockAttrsE bit 7: a dark room */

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

/* ------------------------------------------------------------------------------------------------
 * Shooter_ReturnDidNotShoot  bank 4 $B1BC                               asm:Shooter_ReturnDidNotShoot
 * Shared failure exit of the three routines above: returns C = 0.
 */
bool Shooter_ReturnDidNotShoot(void)
{
    return false;
}

/* ------------------------------------------------------------------------------------------------
 * Candle_UpdateRoomLight  bank 4 $B1BE                                     asm:Candle_UpdateRoomLight
 * Runs the dark-room lighting state machine (CandleState): start the fade, run it, or do nothing.
 *
 * Called by a standing candle fire in a dungeon every frame, by the play update on every frame while
 * IsRoomBrightening is set (nothing else of the play update runs then), and by Ganon's opening scene.
 * The room change zeroes CandleState, so a lit room is dark again on the next visit.
 */
void Candle_UpdateRoomLight(void)  /* clobbers X */
{
    switch (TableJump(CandleState, Candle_UpdateRoomLight_JumpTable)) {
    case CandleState_NotLit:      Candle_State0Begin();       break;
    case CandleState_Brightening: Candle_State1Brightening(); break;
    case CandleState_Lit:         Candle_State2Done();        break;
    /* No default: CandleState is never above CandleState_Lit. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Candle_State0Begin  bank 4 $B1CA                                             asm:Candle_State0Begin
 * CandleState 0: in a dark room, starts the fade to light (cycle $C0) and goes to state 1.
 *
 * In a room that is not dark the state stays 0, so it is tested again on every call.
 */
void Candle_State0Begin(void)
{
    if (!Room_IsDark_Bank4(RoomId))
        return;
    FadeCycle = FadeCycle_DarkToLight;
    IsRoomBrightening++;
    Candle_IncState();                       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Candle_IncState  bank 4 $B1D9                                                   asm:Candle_IncState
 * Advances CandleState to the next state (shared by states 0 and 1).
 */
void Candle_IncState(void)
{
    CandleState++;
}

/* ------------------------------------------------------------------------------------------------
 * Candle_State2Done  bank 4 $B1DC                                               asm:Candle_State2Done
 * CandleState 2 (room lit): nothing to do. Also the shared return of the candle states.
 */
void Candle_State2Done(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Candle_StopBrightening  bank 4 $B1DD                                     asm:Candle_StopBrightening
 * End of the fade: clears IsRoomBrightening and goes to CandleState 2.
 */
void Candle_StopBrightening(void)
{
    IsRoomBrightening = false;
    Candle_IncState();
}

/* ------------------------------------------------------------------------------------------------
 * Candle_State1Brightening  bank 4 $B1E4                                 asm:Candle_State1Brightening
 * CandleState 1: steps the fade to light; when it is finished, ends the brightening.
 *
 * Palette_AnimateFade answers true after the 4th palette step; the steps are 10 frames apart.
 */
void Candle_State1Brightening(void)  /* clobbers X */
{
    bool fade_done = Palette_AnimateFade();
    if (fade_done)
        Candle_StopBrightening();
}

/* ------------------------------------------------------------------------------------------------
 * Room_IsDark_Bank4  bank 4 $B1EA                                               asm:Room_IsDark_Bank4
 * Tests whether a room is a dark dungeon room.
 *
 * Bank 4's copy of the test; the overworld is never dark. Returns true (Z clear, A = $80) when dark.
 */
bool Room_IsDark_Bank4(u8 room_id /*Y*/)  /* returns !Z */
{
    if (CurLevel == Level_Overworld)
        return false;
    return (LevelBlockAttrsE[room_id] & RoomAttrE_Dark) != 0;
}

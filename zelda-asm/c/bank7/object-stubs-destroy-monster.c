/* bank7/object-stubs-destroy-monster.c: asm/bank7/object-stubs-destroy-monster.asm as pseudo-C.
 *
 * Trampolines from the object tables to routines of bank 1 (the bank switch is not written in C, and none
 * of them switches back: bank 1 stays selected), the invincibility countdown, the start of a monster's
 * death, freeing a slot, and the search for a free monster slot.
 */
#include "../zelda.h"

#define Tune1_MonsterDeath  0x20

/* ------------------------------------------------------------------------------------------------
 * Whirlwind_Update  bank 7 $FE40                                                     asm:Whirlwind_Update
 * Whirlwind ($2E) update: switches to bank 1 and jumps to Whirlwind_Update_Full.
 */
void Whirlwind_Update(u8 obj_index /*X*/)
{
    Whirlwind_Update_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * RupeeStash_Init  bank 7 $FE48                                                       asm:RupeeStash_Init
 * Rupee stash ($35) init: switches to bank 1 and jumps to RupeeStash_Init_Full.
 */
void RupeeStash_Init(u8 obj_index /*X*/)
{
    RupeeStash_Init_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * RupeeStash_Update  bank 7 $FE50                                                   asm:RupeeStash_Update
 * Rupee stash ($35) update: switches to bank 1 and jumps to RupeeStash_Update_Full.
 */
void RupeeStash_Update(u8 obj_index /*X*/)
{
    RupeeStash_Update_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Trap_Init  bank 7 $FE58                                                                   asm:Trap_Init
 * Trap ($49, $4A) init: switches to bank 1 and jumps to Trap_Init_Full.
 */
void Trap_Init(u8 obj_index /*X*/)
{
    Trap_Init_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Trap_Update  bank 7 $FE60                                                               asm:Trap_Update
 * Trap ($49, $4A) update: switches to bank 1 and jumps to Trap_Update_Full.
 */
void Trap_Update(u8 obj_index /*X*/)
{
    Trap_Update_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Person_InitUnderworld  bank 7 $FE68                                           asm:Person_InitUnderworld
 * Dungeon person ($4B-$50, $52) init: switches to bank 1 and jumps to Person_InitUnderworld_Full.
 */
void Person_InitUnderworld(u8 obj_index /*X*/)
{
    Person_InitUnderworld_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Person_InitLifeOrMoney  bank 7 $FE70                                         asm:Person_InitLifeOrMoney
 * Life-or-money man ($51) init: switches to bank 1, jumps to Person_InitLifeOrMoney_Full.
 */
void Person_InitLifeOrMoney(u8 obj_index /*X*/)
{
    Person_InitLifeOrMoney_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Grumble_Init  bank 7 $FE78                                                             asm:Grumble_Init
 * Grumble Goriya ($36) init: switches to bank 1 and jumps to Grumble_Init_Full.
 */
void Grumble_Init(u8 obj_index /*X*/)
{
    Grumble_Init_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Person_UpdateUnderworld  bank 7 $FE80                                       asm:Person_UpdateUnderworld
 * Dungeon person update: switches to bank 1 and jumps to Person_UpdateUnderworld_Full.
 */
void Person_UpdateUnderworld(u8 obj_index /*X*/)
{
    Person_UpdateUnderworld_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Person_UpdateLifeOrMoney  bank 7 $FE88                                     asm:Person_UpdateLifeOrMoney
 * Life-or-money man update: switches to bank 1, jumps to Person_UpdateLifeOrMoney_Full.
 */
void Person_UpdateLifeOrMoney(u8 obj_index /*X*/)
{
    Person_UpdateLifeOrMoney_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Grumble_Update  bank 7 $FE90                                                         asm:Grumble_Update
 * Grumble Goriya update: switches to bank 1 and jumps to Grumble_Update_Full.
 */
void Grumble_Update(u8 obj_index /*X*/)
{
    Grumble_Update_Full(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Obj_DecInvincibilityTimer  bank 7 $FE98                                   asm:Obj_DecInvincibilityTimer
 * Counts an object's invincibility timer down by 1 on every second frame.
 *
 * A value N lasts about 2N frames. Called for Link at the start of his update and in the death mode's
 * init, and for every slot $0B-$01 in the play loop before the slot's type is tested (empty ones too).
 */
void Obj_DecInvincibilityTimer(u8 obj_index /*X*/)
{
    if (ObjInvincibilityTimer[obj_index] != 0 && !(FrameCounter & 1))
        ObjInvincibilityTimer[obj_index]--;     /* even frames only */
}

/* ------------------------------------------------------------------------------------------------
 * DeadDummy_StartDeathSparkle  bank 7 $FEA6                               asm:DeadDummy_StartDeathSparkle
 * Starts an object's death: requests the death sound and sets the first dying metastate ($10).
 *
 * The init and the update of the dead dummy ($5D); also called when a monster's HP runs out and when
 * Dodongo dies. At the end of the sparkle the slot becomes a dropped item (Obj_EndMetastate).
 */
void DeadDummy_StartDeathSparkle(u8 obj_index /*X*/)
{
    Tune1Request = Tune1_MonsterDeath;
    ObjMetastate[obj_index] = Metastate_Dying;
}

/* ------------------------------------------------------------------------------------------------
 * Obj_DestroyMonster  bank 7 $FEB1                                                 asm:Obj_DestroyMonster
 * Frees an object slot: type 0, then the common per-slot reset (Obj_ResetSlotFields).
 *
 * No death sparkle, no drop, no kill counted. Leaves ObjUninitialized = $FF and ObjMetastate = 1, ready
 * for the next object put in the slot.
 */
void Obj_DestroyMonster(u8 obj_index /*X*/)
{
    Obj_SetTypeAndClear(0, obj_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Obj_SetTypeAndClear  bank 7 $FEB3                                               asm:Obj_SetTypeAndClear
 * Second entry: puts object type A in slot X and resets the slot, so a new object starts there.
 *
 * The new object is uninitialized (its init runs on its next update), with metastate 1 (spawn cloud).
 */
void Obj_SetTypeAndClear(u8 obj_type /*A*/, u8 obj_index /*X*/)
{
    ObjType[obj_index] = obj_type;
    Obj_ResetSlotFields(0, obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Obj_FindEmptyMonsterSlot  bank 7 $FEBB                                     asm:Obj_FindEmptyMonsterSlot
 * Finds the highest free object slot among $0B down to $01.
 *
 * Found: returns true, *free_slot = EmptyMonsterSlot = the slot, *type_seen = 0. None: false,
 * *free_slot = 0, *type_seen = slot 1's type, EmptyMonsterSlot unchanged. Slot 0 and the slots above $0B
 * are never returned.
 */
bool Obj_FindEmptyMonsterSlot(u8 *type_seen /*A*/, u8 *free_slot /*Y*/)  /* returns !Z */
{
    u8 slot = LastMonster_Id + 1;
    u8 type = 0;
    while (--slot != Link_Id) {
        type = ObjType[slot];
        if (type == 0) {
            EmptyMonsterSlot = slot;
            break;
        }
    }
    *type_seen = type;
    *free_slot = slot;
    return slot != Link_Id;
}

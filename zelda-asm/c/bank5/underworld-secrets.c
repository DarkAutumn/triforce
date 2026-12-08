/* bank5/underworld-secrets.c: asm/bank5/underworld-secrets.asm as pseudo-C.
 *
 * Dungeon room secrets, checked every frame of play: the "no monsters left" test, and the eight secret
 * trigger types (room attribute F bits 2-0) that open the shutters, kill a ringleader's followers, turn a
 * pushed block into stairs or make the room item appear. Opening the shutters only sets ShutterTrigger:
 * the doors open in Shutter_OpenTriggered, one at a time.
 */
#include "../zelda.h"

/* RoomAttrsF bits 2-0: the secret trigger type. */
#define SecretTriggerMask       0x07
#define Trigger_None            0
#define Trigger_AllDead         1   /* all monsters dead -> shutters open */
#define Trigger_Ringleader      2   /* ringleader (slot $01) dead -> the other monsters die */
#define Trigger_PowerTriforce   3   /* Triforce of Power taken -> shutters open */
#define Trigger_BlockShutters   4   /* block pushed -> shutters open */
#define Trigger_BlockStairs     5   /* block pushed -> stairs appear */
#define Trigger_LifeOrMoney     6   /* life-or-money man gone -> shutters open */
#define Trigger_AllDeadItem     7   /* all monsters dead -> shutters open, the room item appears */

#define Ringleader_Id           0x01
#define Tune1_ItemAppears       0x02

/* Object types a "no monsters left" test counts: $01-$2A and $2E-$48. Bubbles ($2B-$2D) and types $49 and
 * up (traps, persons, shots, items, tile objects) do not count. */
#define FirstBubble             0x2B
#define LastBubbleEnd           0x2E
#define FirstNonMonster         0x49

/* Secret_Trigger2Ringleader: types $53 and up (shots, the dead dummy, a dropped item) count as gone. */
#define FirstGoneType           0x53
#define Metastate_Dying         0x10    /* the start of the death sparkle */

/* Secret_Trigger5BlockStairs: the stairs made by a block always appear at ($D0, $60), in the tile
 * object's slot. BlockPushComplete is 1 when the block has just finished moving, 2 once the stairs are
 * made. */
#define TileObj_Id              0x0B
#define BlockStairsX            0xD0
#define BlockStairsY            0x60
#define StairsFirstTile         0x70    /* the square uses $70-$73 */
#define BlockPushed_StairsMade  0x01    /* the bit that is 1 before the stairs are made */

/* ------------------------------------------------------------------------------------------------
 * Secret_CheckUnderworld  bank 5 $8BBC                                     asm:Secret_CheckUnderworld
 * Per-frame dungeon check: updates the all-dead flag, runs the room's secret trigger, reveals item.
 *
 * The trigger's handler runs every frame, also after its condition was met. Trigger 7's item appears only
 * if it is still hidden (ObjState of slot $13 nonzero) and the room's item-taken flag is clear.
 */
void Secret_CheckUnderworld(void)
{
    Secret_UpdateRoomAllDead();
    u8 trigger = RoomAttrsF & SecretTriggerMask;
    if (trigger == Trigger_None)
        return;
    if (!Secret_RunTrigger(trigger))
        return;     /* the condition is not met */
    if ((RoomAttrsF & SecretTriggerMask) != Trigger_AllDeadItem)
        return;
    if (ObjState[RoomItem_Id] == 0)
        return;     /* the room item is already active */
    u8 room_id;
    if (!RoomFlags_GetItemTaken(&room_id))
        return;     /* taken before */
    ObjState[RoomItem_Id] = 0;
    Tune1Request = Tune1_ItemAppears;
}

/* ------------------------------------------------------------------------------------------------
 * Secret_Trigger0None  bank 5 $8BE6                                           asm:Secret_Trigger0None
 * Secret trigger 0 (none): returns. Also the shared return of Secret_CheckUnderworld.
 */
void Secret_Trigger0None(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Secret_RunTrigger  bank 5 $8BE7                                               asm:Secret_RunTrigger
 * Jumps to the handler of a secret trigger type.
 *
 * Returns true when the trigger's condition is met.
 */
bool Secret_RunTrigger(u8 trigger /*A*/)
{
    switch (TableJump(trigger, Secret_RunTrigger_JumpTable)) {
    case Trigger_AllDead:       return Secret_Trigger1AllDead();
    case Trigger_Ringleader:    return Secret_Trigger2Ringleader();
    case Trigger_PowerTriforce: return Secret_Trigger3PowerTriforce();
    case Trigger_BlockShutters: return Secret_Trigger4BlockShutters();
    case Trigger_BlockStairs:   return Secret_Trigger5BlockStairs();
    case Trigger_LifeOrMoney:   return Secret_Trigger6LifeOrMoney();
    case Trigger_AllDeadItem:   return Secret_Trigger1AllDead();     /* the same handler as 1 */
    /* No case Trigger_None: its handler, Secret_Trigger0None, returns the carry as Util_TableJump left
     * it, and the only caller returns before for type 0. */
    }
    return false;
}

/* ------------------------------------------------------------------------------------------------
 * Secret_UpdateRoomAllDead  bank 5 $8BFA                                 asm:Secret_UpdateRoomAllDead
 * Flags the room as empty of monsters when no counting monster is left in slots $01-$0C.
 *
 * The scan covers slots CurObjIndex + 1 down to 1: $0C..$01 from the play update. When none is found Link
 * is also freed from a Like-Like's hold. IsRoomAllDead is incremented on each frame the room is empty,
 * not set: it wraps to 0 for one frame after 256 such frames, and readers testing it for zero then see
 * "monsters present".
 */
void Secret_UpdateRoomAllDead(void)
{
    for (int slot = CurObjIndex + 1; slot >= FirstMonster_Id; slot--) {
        u8 type = ObjType[slot];
        if (type == 0)
            continue;   /* empty slot */
        if (type < FirstBubble)
            return;     /* a monster is left */
        if (type < LastBubbleEnd)
            continue;   /* Bubbles do not count */
        if (type < FirstNonMonster)
            return;     /* a monster is left */
    }
    IsLinkParalyzed = 0;
    IsRoomAllDead++;
}

/* ------------------------------------------------------------------------------------------------
 * Secret_Trigger1AllDead  bank 5 $8C1A                                     asm:Secret_Trigger1AllDead
 * Secret triggers 1 and 7: opens the shutters when no monsters are left.
 */
bool Secret_Trigger1AllDead(void)
{
    if (IsRoomAllDead == 0)
        return Secret_ReturnNotMet();   /* monsters are left (Bubbles not counted) */
    return Shutter_SetTrigger();        /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Shutter_SetTrigger  bank 5 $8C1F                                             asm:Shutter_SetTrigger
 * Shared tail of the triggers that open shutters: ShutterTrigger = 1, returns C set.
 */
bool Shutter_SetTrigger(void)
{
    ShutterTrigger = 1;
    return true;
}

/* ------------------------------------------------------------------------------------------------
 * Secret_ReturnNotMet  bank 5 $8C26                                           asm:Secret_ReturnNotMet
 * Shared "condition not met" exit of the trigger handlers: returns C clear.
 */
bool Secret_ReturnNotMet(void)
{
    return false;
}

/* ------------------------------------------------------------------------------------------------
 * Secret_Trigger2Ringleader  bank 5 $8C28                               asm:Secret_Trigger2Ringleader
 * Secret trigger 2: once the ringleader in slot $01 is dead, kills every other monster in the room.
 *
 * Once slot $01 is empty or holds a type $53 or up, every object of type $01-$52 in slots CurObjIndex + 1
 * down to 1 in the normal metastate starts its death sparkle; no shutter is triggered. Objects still in
 * their spawn cloud are skipped until it ends (the handler runs again every frame). Types below $53
 * include Bubbles, traps and persons.
 */
bool Secret_Trigger2Ringleader(void)
{
    u8 leader_type = ObjType[Ringleader_Id];
    if (leader_type != 0 && leader_type < FirstGoneType)
        return Secret_ReturnNotMet();   /* the ringleader lives */

    for (int slot = CurObjIndex + 1; slot >= FirstMonster_Id; slot--) {
        u8 type = ObjType[slot];
        if (type == 0 || type >= FirstGoneType)
            continue;
        if (ObjMetastate[slot] != 0)
            continue;   /* spawning or already dying */
        ObjMetastate[slot] = Metastate_Dying;
    }
    return true;
}

/* ------------------------------------------------------------------------------------------------
 * Secret_Trigger4BlockShutters  bank 5 $8C4C                         asm:Secret_Trigger4BlockShutters
 * Secret trigger 4: opens the shutters once the push block has been pushed all the way.
 */
bool Secret_Trigger4BlockShutters(void)
{
    if (BlockPushComplete == 0)
        return Secret_ReturnNotMet();   /* not pushed, or still moving */
    return Shutter_SetTrigger();
}

/* ------------------------------------------------------------------------------------------------
 * Secret_Trigger5BlockStairs  bank 5 $8C53                             asm:Secret_Trigger5BlockStairs
 * Secret trigger 5: turns the tile object into stairs once the push block has been pushed.
 *
 * Returns true on the one frame the stairs are made, when BlockPushComplete goes from 1 to 2.
 */
bool Secret_Trigger5BlockStairs(void)
{
    if (BlockPushComplete == 0)
        return Secret_ReturnNotMet();   /* not pushed completely */
    if ((BlockPushComplete & BlockPushed_StairsMade) == 0)
        return Secret_ReturnNotMet();   /* 2: the stairs were already made */
    BlockPushComplete++;
    ObjX[TileObj_Id] = BlockStairsX;
    ObjY[TileObj_Id] = BlockStairsY;
    Tile_ChangeTileObjTiles(StairsFirstTile, TileObj_Id);
    return true;
}

/* ------------------------------------------------------------------------------------------------
 * Secret_Trigger3PowerTriforce  bank 5 $8C6F                         asm:Secret_Trigger3PowerTriforce
 * Secret trigger 3: opens the shutters once the Triforce of Power has been taken.
 */
bool Secret_Trigger3PowerTriforce(void)
{
    if (InvPowerTriforce != 0)
        return Shutter_SetTrigger();
    return false;
}

/* ------------------------------------------------------------------------------------------------
 * Secret_Trigger6LifeOrMoney  bank 5 $8C76                             asm:Secret_Trigger6LifeOrMoney
 * Secret trigger 6: opens the shutters once slot $01 (the life-or-money man) is empty.
 */
bool Secret_Trigger6LifeOrMoney(void)
{
    if (ObjType[Person_Id] == 0)
        return Shutter_SetTrigger();
    return false;
}

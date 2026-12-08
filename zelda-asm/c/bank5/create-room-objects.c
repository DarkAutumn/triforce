/* bank5/create-room-objects.c: asm/bank5/create-room-objects.asm as pseudo-C.
 *
 * Room setup of the room item (object slot $13), the dungeon push block and the overworld heart container of
 * room $5F. The rest of the file is bank 5's tail: its copy of the reset handler and the vectors (data), and
 * its copies of the MMC1 writers, Mmc1_SetControl_Bank5 and Mmc1_SwitchBank_Bank5, which are not translated:
 * bank calls are plain calls here.
 */
#include "../zelda.h"

#define RoomItem_Id         0x13    /* the room item's object slot */
#define ItemPresent         0       /* ObjState of the room item; negative = absent */

/* Dungeon room items. */
#define RoomItemMask        0x1F    /* LevelBlockAttrsE bits 4-0 */
#define NoRoomItem          0x03    /* the magic sword's id: $3F does not fit in 5 bits */
#define TriggerMask         0x07    /* LevelBlockAttrsF bits 2-0: the secret trigger */
#define Trigger_PowerTaken  0x03    /* Triforce of Power taken: the shutters open */
#define Trigger_AllDead     0x07    /* all monsters dead: the item appears */
#define HasPushBlock        0x40    /* LevelBlockAttrsD bit 6 */
#define TriforcePiece       0x1B
#define TriforceShiftX      8       /* a Triforce piece lies 8 pixels further left */

/* The overworld heart container. */
#define HeartContainer      0x1A
#define HeartContainerRoom  0x5F
#define HeartContainerX     0xC0
#define HeartContainerY     0x90

/* Puts the room item at (x, y), a Triforce piece 8 pixels further left (asm: @StoreLocation). The test also
 * runs for the overworld heart container, on a byte that holds cave ware data there. */
static void PlaceRoomItem(u8 x, u8 y)
{
    ObjX[RoomItem_Id] = x;
    ObjY[RoomItem_Id] = y;
    if ((LevelBlockAttrsE[RoomId] & RoomItemMask) == TriforcePiece)
        ObjX[RoomItem_Id] -= TriforceShiftX;
}

/* ------------------------------------------------------------------------------------------------
 * Room_SetUpItemAndPushBlock  bank 5 $B83A                                 asm:Room_SetUpItemAndPushBlock
 * Sets up the room item (object slot $13) for the current room, and the push block in a dungeon room.
 *
 * Runs on every room entry task (modes 4, 5, 6, 9, $B, $C), so more than once a visit.
 * Dungeon: item = LevelBlockAttrsE bits 4-0 (3 = none); absent when already taken (room flag $10, and
 * RoomItemId keeps its old value), when 3, or when the secret trigger is 3 or 7 (hidden until revealed:
 * Secret_CheckUnderworld for 7, Ganon_ActivateRoomItem when Ganon dies). Each reason lowers ObjState once
 * ($FF, $FE). The position is the level's (Room_GetShortcutOrItemXY).
 * Overworld: always the heart container, present only in mode 5 in room $5F at ($C0, $90); elsewhere absent
 * and its position is not written. Whether it was taken is tested by those that take and draw it.
 */
void Room_SetUpItemAndPushBlock(void)
{
    ObjState[RoomItem_Id] = ItemPresent;
    if (CurLevel == Level_Overworld) {
        RoomItemId = HeartContainer;
        if (GameMode == Mode_Play && RoomId == HeartContainerRoom) {
            PlaceRoomItem(HeartContainerX, HeartContainerY);
            return;
        }
        ObjState[RoomItem_Id]--;                /* absent */
        return;
    }

    u8 room_id;
    if (!RoomFlags_GetItemTaken(&room_id)) {
        ObjState[RoomItem_Id]--;                /* already taken */
    } else {
        room_id = RoomId;
        u8 item = LevelBlockAttrsE[room_id] & RoomItemMask;
        if (item == NoRoomItem)
            ObjState[RoomItem_Id]--;
        RoomItemId = item;
        u8 trigger = LevelBlockAttrsF[room_id] & TriggerMask;
        if (trigger == Trigger_PowerTaken || trigger == Trigger_AllDead)
            ObjState[RoomItem_Id]--;            /* hidden until revealed */
    }

    if (LevelBlockAttrsD[room_id] & HasPushBlock)
        PushBlock_FindAndCreate();
    u8 y;
    u8 x = Room_GetShortcutOrItemXY(&y);
    PlaceRoomItem(x, y);
}

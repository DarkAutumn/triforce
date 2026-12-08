/* bank5/door-flags-dark-room.c: src/bank5/door-flags-dark-room.asm as pseudo-C.
 *
 * Dungeon door helpers: the mask of a room's sides that can be walked through (for the submenu map),
 * copying a room's saved door flags into CurOpenedDoors, and the dark room test.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define RoomFlagsPtr    0x00        /* [00:01]: the level's room flags (RoomFlags_Get) */

#define DarkRoomBit     0x80        /* bit 7 of LevelBlockAttrsE: the room is dark */

/* ------------------------------------------------------------------------------------------------
 * Door_ShiftOpenDoorwayMask  bank 5 $B641                               asm:Door_ShiftOpenDoorwayMask
 * Shifts one bit into OpenDoorwayMask: 1 if the room's side with this door type can be walked through.
 *
 * door_type = the side's door type; direction_index = 0 right .. 3 up. An open doorway counts; a wall or
 * false wall never does; a bombable wall, locked door or shutter only with the room's saved flag for that
 * side. Called for direction_index 3 down to 0, the four bits end up as direction bits; the caller clears
 * or presets the mask.
 */
void Door_ShiftOpenDoorwayMask(u8 door_type /*A*/, u8 direction_index /*X*/)
{
    bool passable;
    if (door_type >= DoorType_Bombable) {
        u8 room_id;
        passable = (RoomFlags_Get(&room_id) & Util_BitMasks[direction_index]) != 0;
    } else {
        passable = door_type == DoorType_Open;
    }
    OpenDoorwayMask = (u8)((OpenDoorwayMask << 1) | passable) & Dir_Mask;   /* asm: ROL */
}

/* ------------------------------------------------------------------------------------------------
 * Door_AddRoomFlagsToOpenedDoors  bank 5 $B66C                     asm:Door_AddRoomFlagsToOpenedDoors
 * ORs the current room's saved opened-door flags (room flags bits 0-3) into CurOpenedDoors.
 *
 * Doors opened on an earlier visit are open again. Called by RoomLayout_LayOutRoom's dungeon path, before
 * Door_LayOut clears the bits of the sides that are not true doors.
 */
void Door_AddRoomFlagsToOpenedDoors(void)
{
    u8 room_id;
    RoomFlags_Get(&room_id);
    for (int index = DoorIndex_Up; index >= DoorIndex_Right; index--) {
        u8 opened = MEM[(u16)(W16(RoomFlagsPtr) + room_id)] & Util_BitMasks[index];
        if (opened)
            CurOpenedDoors |= opened;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Unused_SplitRoomId  bank 5 $B680                                             asm:Unused_SplitRoomId
 * Unused: splits RoomId into its map column (Y, low nibble) and map row (X, high nibble).
 *
 * No caller: the two results are left in registers nobody reads.
 */
void Unused_SplitRoomId(void)
{
    u8 map_column = RoomId & RoomId_ColumnMask;
    u8 map_row = RoomId >> RoomId_RowShift;
    (void)map_column;
    (void)map_row;
}

/* ------------------------------------------------------------------------------------------------
 * Room_IsDark_Bank5  bank 5 $B68D                                               asm:Room_IsDark_Bank5
 * Tests whether a room is dark (bank 5 copy; Room_IsDark_Bank4 is identical).
 *
 * The room's attribute only, not whether it has been lit since. The overworld is never dark.
 */
bool Room_IsDark_Bank5(u8 room_id /*Y*/)  /* returns !Z */
{
    if (CurLevel == Level_Overworld)
        return false;
    return LevelBlockAttrsE[room_id] & DarkRoomBit;
}

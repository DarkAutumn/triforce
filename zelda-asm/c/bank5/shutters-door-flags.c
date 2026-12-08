/* bank5/shutters-door-flags.c: src/bank5/shutters-door-flags.asm as pseudo-C.
 *
 * The saved "door opened" flags of a dungeon room (bits 0-3 of its flag byte: right, left, down, up), the
 * per-frame check that opens the room's shutters once triggered, and the entry that starts a door opening.
 * One door command runs at a time (TriggeredDoorCmd): several shutters open one after another.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define RoomFlagsPtr    0x00        /* [00:01]: the level's room flags (RoomFlags_Get) */
#define FindDoorDir     Tmp[0x02]   /* Door_FindTypeByDirBit's argument: a direction bit */
#define SideDir         Tmp[0x0E]   /* the side looked at: up, down, left, right */

/* ------------------------------------------------------------------------------------------------
 * RoomFlags_SetDoorOpened  bank 5 $8A97                                   asm:RoomFlags_SetDoorOpened
 * Sets the saved "door opened" flag of one side of the current room.
 *
 * door_direction_index = 0 right, 1 left, 2 down, 3 up. Hands back Y = RoomId.
 */
u8 RoomFlags_SetDoorOpened(u8 door_direction_index /*X*/)  /* returns Y */
{
    u8 room_id;
    u8 flags = RoomFlags_Get(&room_id);
    MEM[(u16)(W16(RoomFlagsPtr) + room_id)] = flags | Util_BitMasks[door_direction_index];
    return room_id;
}

/* ------------------------------------------------------------------------------------------------
 * RoomFlags_ClearDoorOpened  bank 5 $8AA0                               asm:RoomFlags_ClearDoorOpened
 * Clears the saved "door opened" flag of one side of the current room.
 */
void RoomFlags_ClearDoorOpened(u8 door_direction_index /*X*/)
{
    u8 room_id;
    RoomFlags_Get(&room_id);
    u16 flags_addr = (u16)(W16(RoomFlagsPtr) + room_id);
    MEM[flags_addr] &= (u8)~Util_BitMasks[door_direction_index];
}

/* ------------------------------------------------------------------------------------------------
 * Shutter_OpenTriggered  bank 5 $8AAD                                       asm:Shutter_OpenTriggered
 * While ShutterTrigger is set, starts opening the room's next closed shutter door.
 *
 * Sides in the order up, down, left, right: the first shutter not in CurOpenedDoors is opened, unless a
 * door command is running (then it tries again on a later frame). With none left closed, ShutterTrigger
 * is cleared, so a shutter that closes later needs a new trigger.
 */
void Shutter_OpenTriggered(void)
{
    if (ShutterTrigger != 0) {
        for (SideDir = Dir_Up; SideDir != Dir_None; SideDir >>= 1) {
            if (SideDir & CurOpenedDoors)
                continue;
            FindDoorDir = SideDir;
            if (Door_FindTypeByDirBit() != DoorType_Shutter)
                continue;
            if (TriggeredDoorCmd != 0)
                return;
            Door_TriggerOpen(FindDoorDir);      /* falls in */
            return;
        }
    }
    ShutterTrigger = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Door_TriggerOpen  bank 5 $8ADA                                                 asm:Door_TriggerOpen
 * Starts a door's opening animation.
 *
 * door_dir = the door's direction bit; Door_Update carries the command out. No test for a command
 * already running: the callers make it.
 */
void Door_TriggerOpen(u8 door_dir /*A*/)
{
    TriggeredDoorDir = door_dir;
    TriggeredDoorCmd = DoorCmd_Open;
}

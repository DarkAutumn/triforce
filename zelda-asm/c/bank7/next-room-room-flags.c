/* bank7/next-room-room-flags.c: src/bank7/next-room-room-flags.asm as pseudo-C.
 *
 * The compass (Triforce) marker on the status bar map; the room Link scrolls into, picked from the direction
 * he faces and the door type on that side; the room flag byte (read, mark visited). Util_BitMasks, the
 * table of single-bit masks in between, is data.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define RoomFlagsPtr    0x00        /* [00:01]: this level's 128 room flags */
#define MatchedDirBit   Tmp[0x01]   /* left by Door_FindTypeByDirBit */
#define WantedDirs      Tmp[0x02]   /* Door_FindTypeByDirBit's argument */

#define TriforceMarker      4       /* sprite offset of the Triforce marker (0: Link's position marker) */
#define RoomFlag_Visited    0x20    /* bit 5 */

#define DoorType_None       8       /* no side matched the direction (Door_FindTypeByDirBit) */

/* ------------------------------------------------------------------------------------------------
 * StatusBar_UpdateTriforceMarker  bank 7 $E679                         asm:StatusBar_UpdateTriforceMarker
 * In a dungeon with its compass, draws the Triforce room marker on the status bar map.
 *
 * At LevelInfo_TriforceRoomId, in the sprite record at Sprites + $58. Bank 5 stays selected when CurLevel is
 * not 0. Runs every frame of play in a dungeon, and from the submenu scroll, the room entry and the death.
 */
void StatusBar_UpdateTriforceMarker(void)
{
    if (CurLevel == Level_Overworld)
        return;                         /* inlined here: asm:RoomFlags_MarkVisited_Return, as below */
    if (!Inv_HasCompass())
        return;
    StatusBar_UpdatePositionMarker(LevelInfo_TriforceRoomId, TriforceMarker);
}

/* ------------------------------------------------------------------------------------------------
 * Room_CalcNext  bank 7 $E68F                                                           asm:Room_CalcNext
 * Sets NextRoomId to the room on the side Link faces, if the door type there lets him through.
 *
 * The side is the one Link faces (ObjDir), not his position or input. In a dungeon its door type decides
 * (Door_FindTypeByDirBit); in the overworld every side is open. Called once a room scroll, by the mode 7 init.
 */
void Room_CalcNext(void)
{
    if (CurLevel == Level_Overworld) {
        Room_CalcNext_OW();
        return;
    }
    WantedDirs = ObjDir[Link_Id];
    u8 door_type = Door_FindTypeByDirBit();
    Room_CalcNext_Dispatch(door_type, MatchedDirBit);   /* the direction bit, whenever a side matched; falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Room_CalcNext_Dispatch  bank 7 $E6A1                                         asm:Room_CalcNext_Dispatch
 * Second entry: A = door type (table index), Y = direction bit.
 *
 * NextRoomDir = dir_bit (Room_CalcNextRoomForDoor reads it). A wall, or no side matched: no next room
 * (NextRoomId unchanged, NextRoomDir cleared). Any other door: the neighbour, or the overworld reloaded when
 * the step leaves the map.
 */
void Room_CalcNext_Dispatch(u8 door_type /*A*/, u8 dir_bit /*Y*/)
{
    NextRoomDir = dir_bit;
    switch (TableJump(door_type, Room_CalcNext_JumpTable)) {
    case DoorType_Open:
    case DoorType_FalseWall:
    case DoorType_FalseWall2:
    case DoorType_Bombable:
    case DoorType_Locked:
    case DoorType_Locked2:
    case DoorType_Shutter:  Room_CalcNextRoomForDoor();  break;
    case DoorType_Wall:
    case DoorType_None:     Room_CalcNoNextRoom();       break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Room_CalcNext_OW  bank 7 $E6B8                                                     asm:Room_CalcNext_OW
 * OW path of Room_CalcNext: Link's direction with door type 0 (open).
 */
void Room_CalcNext_OW(void)
{
    Room_CalcNext_Dispatch(DoorType_Open, ObjDir[Link_Id]);
}

/* ------------------------------------------------------------------------------------------------
 * RoomFlags_MarkVisited  bank 7 $E6C6                                           asm:RoomFlags_MarkVisited
 * Sets bit 5 ($20) of the current room's flag byte.
 *
 * Dungeon: "visited", shown on the map; set on entering a room and for the room a cellar leads to. Overworld:
 * set (with RoomId for the moment the rock's room) when a pushed rock or gravestone has moved its full $10
 * pixels, and for the room shortcut stairs lead to: Secret_RestoreStairsOW puts the stairs back there.
 */
void RoomFlags_MarkVisited(void)
{
    u8 room_id;
    u8 flags = RoomFlags_Get(&room_id) | RoomFlag_Visited;
    MEM[(u16)(W16(RoomFlagsPtr) + room_id)] = flags;
}

/* ------------------------------------------------------------------------------------------------
 * RoomFlags_MarkVisited_Return  bank 7 $E6CD                             asm:RoomFlags_MarkVisited_Return
 * Shared RTS of RoomFlags_MarkVisited and StatusBar_UpdateTriforceMarker.
 */
void RoomFlags_MarkVisited_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * RoomFlags_Get  bank 7 $E6CE                                                           asm:RoomFlags_Get
 * Reads the current room's flag byte.
 *
 * Leaves [00:01] = the current level's 128 room flags (LevelInfo_WorldFlagsAddr) and *room_id = RoomId, so
 * the caller can store the byte back.
 */
u8 RoomFlags_Get(u8 *room_id /*Y*/)
{
    SetW16(RoomFlagsPtr, W16((u16)(&LevelInfo_WorldFlagsAddr - MEM)));
    *room_id = RoomId;
    return MEM[(u16)(W16(RoomFlagsPtr) + RoomId)];
}

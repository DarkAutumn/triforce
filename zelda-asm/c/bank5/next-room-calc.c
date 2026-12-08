/* bank5/next-room-calc.c: asm/bank5/next-room-calc.asm as pseudo-C.
 *
 * NextRoomId from the direction Link leaves a room by: RoomId + Room_NextRoomIdOffsets (up -$10, down
 * +$10, left -1, right +1, 8 bits, no column test: left from column 0 is the last room of the row above).
 * A result with bit 7 set is no room: the overworld is loaded (mode 2), which is how walking out of a
 * dungeon's entrance works. In the OW Maze_CheckStep may change NextRoomId first. Also the end of the
 * end-level sequence and a PPU mask helper.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define DirBitMask      Tmp[0x00]   /* the single bit tried, right first */

#define NoRoom              0x80    /* NextRoomId bit 7: no such room */
#define UndergroundExit_Dungeon 2   /* UndergroundExitType: leaving a dungeon */
#define Tune0_StopSong      0x80
#define PpuMask_Grayscale   0x01

/* ------------------------------------------------------------------------------------------------
 * Room_CalcNoNextRoom  bank 5 $B517                                           asm:Room_CalcNoNextRoom
 * Door types with no room behind them: clears NextRoomDir and computes nothing.
 *
 * Door type 1 (wall), and the 8 Door_FindTypeByDirBit gives for no direction bit (never reached).
 * NextRoomId keeps its old value.
 */
void Room_CalcNoNextRoom(void)
{
    NextRoomDir = Dir_None;
}

/* ------------------------------------------------------------------------------------------------
 * Room_CalcNextRoomForDoor  bank 5 $B522                                 asm:Room_CalcNextRoomForDoor
 * Sets NextRoomId to the room beyond the side Link is leaving by; loads the OW when there is none.
 *
 * Every door type but the wall (every OW side counts as open). Quirk kept: NextRoomDir without a
 * direction bit loops forever. UnusedUniqueRoomId is never read.
 */
void Room_CalcNextRoomForDoor(void)
{
    /* The reverse direction index of NextRoomDir's lowest bit. */
    DirBitMask = Dir_Right;
    u8 index = DirIndex_Right;
    while ((NextRoomDir & DirBitMask) == 0) {
        DirBitMask <<= 1;
        index--;
    }
    UnusedUniqueRoomId = Room_GetUniqueRoomId();
    NextRoomId = Room_NextRoomIdOffsets[index] + RoomId;
    if (CurLevel == Level_Overworld)
        Maze_CheckStep();           /* the Lost Woods and Lost Hills may keep Link in the room */
    if (NextRoomId & NoRoom)
        Mode_LeaveLevelToOW();      /* falls in */
    else
        Ppu_ClearGrayscaleInMask();
}

/* ------------------------------------------------------------------------------------------------
 * Mode_LeaveLevelToOW  bank 5 $B547                                           asm:Mode_LeaveLevelToOW
 * Leaves the current level for the overworld: mode 2 (load level) with CurLevel = 0.
 *
 * Also how finishing a level (mode $12) ends.
 */
void Mode_LeaveLevelToOW(void)
{
    u8 zero = Mode_End();
    NextRoomDir = zero;
    CurLevel = zero;
    GameMode = Mode_LoadLevel;
    UndergroundExitType = UndergroundExit_Dungeon;
    Tune0Request = Tune0_StopSong;
    Ppu_ClearGrayscaleInMask();     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Ppu_ClearGrayscaleInMask  bank 5 $B559                                 asm:Ppu_ClearGrayscaleInMask
 * Clears bit 0 (grayscale) of the PPU mask copy CurPpuMask.
 *
 * Only the copy; the register is written elsewhere.
 */
void Ppu_ClearGrayscaleInMask(void)
{
    CurPpuMask &= ~PpuMask_Grayscale;
}

/* ------------------------------------------------------------------------------------------------
 * Room_CalcNextRoomByDir  bank 5 $B560                                     asm:Room_CalcNextRoomByDir
 * Computes the id of the room next to the current one in a direction, with no checks.
 *
 * The result may be outside $00-$7F. Quirk kept: direction_bit 0 loops forever.
 */
u8 Room_CalcNextRoomByDir(u8 direction_bit /*A*/)
{
    DirBitMask = Dir_Right;
    u8 index = DirIndex_Right;
    while ((direction_bit & DirBitMask) == 0) {
        DirBitMask <<= 1;
        index--;
    }
    return Room_NextRoomIdOffsets[index] + RoomId;
}

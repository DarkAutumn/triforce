/* bank1/mazes-lost-woods-hills.c: src/bank1/mazes-lost-woods-hills.asm as pseudo-C (code bank 1, run from
 * RAM).
 *
 * The Lost Woods (overworld room $61) and Lost Hills (room $1B) direction puzzles, applied on every
 * overworld room change, and a pixel-to-nametable-address helper.
 */
#include "../zelda.h"

/* Scratch bytes: Ppu_MapScreenPosToAddr's position in and address out (high byte first). */
#define AddrHi          Tmp[0x00]
#define AddrLo          Tmp[0x01]
#define PosY            Tmp[0x02]
#define PosX            Tmp[0x03]

#define LostWoods           0x61     /* RoomId */
#define LostHills           0x1B
#define LastMazeStep        3        /* the fourth correct step lets Link out */
#define LostWoodsFreeExit   Dir_Right
#define LostHillsFreeExit   Dir_Left
#define Tune1_Secret        0x04     /* Tune1Request */

#define Nametable0Hi        0x20     /* $2000 */
#define TileSize            8
#define TilesPerRow         32

/* ------------------------------------------------------------------------------------------------
 * Maze_CheckStep  bank 1 (RAM) $752F                                                   asm:Maze_CheckStep
 * Applies the Lost Woods ($61) and Lost Hills ($1B) rules to an overworld room change.
 *
 * Called with NextRoomId = the neighbour Link faces. Lost Woods: up, left, down, left leaves to room $60;
 * right always leaves to $62. Lost Hills: up four times leaves to $0B; left always leaves to $1A. Any other
 * exit repeats the room (NextRoomId = RoomId) and starts over; a correct step before the last repeats it
 * and counts. In other rooms MazeStep is zeroed. The last step plays the secret tune and leaves MazeStep at 3.
 */
void Maze_CheckStep(void)  /* clobbers X */
{
    u8 step = MazeStep;
    u8 dir = ObjDir[Link_Id];
    u8 room = RoomId;

    const u8 *sequence;
    u8 free_exit;
    if (room == LostWoods) {
        sequence = Maze_LostWoodsDirs;
        free_exit = LostWoodsFreeExit;
    } else if (room == LostHills) {
        sequence = Maze_LostHillsDirs;
        free_exit = LostHillsFreeExit;
    } else {
        MazeStep = 0;
        return;
    }

    if (dir == sequence[step]) {
        if (step == LastMazeStep) {
            Tune1Request = Tune1_Secret;
            return;
        }
        MazeStep++;
    } else {
        if (dir == free_exit)
            return;
        MazeStep = 0;
    }
    NextRoomId = room;
}

/* ------------------------------------------------------------------------------------------------
 * Ppu_MapScreenPosToAddr  bank 1 (RAM) $7570                                 asm:Ppu_MapScreenPosToAddr
 * Converts a screen pixel position to the nametable 0 address of the tile that covers it.
 *
 * Address = $2000 + (Y / 8) * 32 + X / 8 (the asm shifts Y's top bits into AddrHi, which starts at $08).
 */
void Ppu_MapScreenPosToAddr(void)
{
    u16 addr = (Nametable0Hi << 8) + (PosY / TileSize) * TilesPerRow + PosX / TileSize;
    AddrHi = addr >> 8;
    AddrLo = (u8)addr;
}

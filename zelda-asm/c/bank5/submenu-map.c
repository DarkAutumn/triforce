/* bank5/submenu-map.c: src/bank5/submenu-map.asm as pseudo-C.
 *
 * The dungeon map sheet of the item submenu, built one row of 16 room marks per call while the submenu
 * scrolls in: a visited room (room flag bit $20) shows its passable sides, any other room a blank. The sheet
 * does not depend on owning the map. Each row is rotated right by LevelInfo_SubmenuMapRotation columns, then
 * blanked wherever LevelInfo_SubmenuMapMask has no room. Also the tests "does Link have this level's compass /
 * map".
 */
#include "../zelda.h"

/* Scratch bytes. */
#define RoomFlagsPtr        0x00        /* [00:01]: RoomFlags_Get's pointer */
#define FindDoorDir         Tmp[0x02]   /* Door_FindTypeByDirBit's argument: a direction bit */

/* The row's record in DynTileBuf: PPU address (high byte first), tile count, 16 tiles, end marker. */
#define MapRowTiles         0x10
#define MapRowRecordHeader  3
#define SheetRowAddrBase    0x290C      /* + submenu row * $20; the asm adds $20 to $28EC once per row 0-n */
#define TileRowBytes        0x20
#define TransferEnd         0xFF
#define FirstMapRowProgress 0x1A        /* SubmenuScrollProgress of submenu row $0D, map row 0 */
#define RoomsPerRow         0x10

/* Map tiles: $E2 + the mask of passable sides (8 up, 4 down, 2 left, 1 right); $F5 blank. */
#define Tile_MapRoomMarks   0xE2
#define Tile_MapBlank       0xF5
#define UnvisitedMask       0x13        /* $E2 + $13 = $F5 */
#define RoomFlag_Visited    0x20

/* Door_ShiftOpenDoorwayMask's side index: 3 up, 2 down, 1 left, 0 right (direction bit 1 << index). */
#define SideIndex_Up        3

/* InvItems slots of the compasses and maps of levels 1-8 (bit level - 1); level 9's are two slots on. */
#define ItemSlot_Compasses  0x10
#define ItemSlot_Maps       0x11
#define Level9Slots         2
#define LevelsPerByte       8

/* ------------------------------------------------------------------------------------------------
 * Submenu_WriteSheetMapRowTransferRecord  bank 5 $B57F     asm:Submenu_WriteSheetMapRowTransferRecord
 * Builds the PPU transfer record for one row (16 room marks) of the submenu's dungeon map sheet.
 *
 * SubmenuScrollProgress = submenu row * 2 (rows $0D-$14 are map rows 0-7, sent bottom to top);
 * SubmenuScanRoomId = the room of the row's rightmost column, left $10 lower for the row above. The mask
 * byte is indexed by the column after the rotation.
 */
void Submenu_WriteSheetMapRowTransferRecord(void)
{
    u8 submenu_row = SubmenuScrollProgress >> 1;
    DynTileBuf[MapRowRecordHeader + MapRowTiles] = TransferEnd;
    DynTileBuf[2] = MapRowTiles;
    u16 ppu_addr = SheetRowAddrBase + submenu_row * TileRowBytes;
    DynTileBuf[0] = ppu_addr >> 8;
    DynTileBuf[1] = (u8)ppu_addr;

    /* The marks from the right end (column $10, room SubmenuScanRoomId) to the left, one room lower each. */
    u8 first_room = SubmenuScanRoomId;
    for (u8 column = MapRowTiles; column != 0; column--) {
        column = Submenu_WriteScanningMapRoomMark(column);
        SubmenuScanRoomId--;
    }
    SubmenuScanRoomId = first_room - RoomsPerRow;

    /* Rotate the row right by one column, LevelInfo_SubmenuMapRotation times. */
    u8 *tiles = &DynTileBuf[MapRowRecordHeader];
    for (u8 turns = LevelInfo_SubmenuMapRotation; turns != 0; turns--) {
        u8 last = tiles[MapRowTiles - 1];
        for (int i = MapRowTiles - 2; i >= 0; i--)
            tiles[i + 1] = tiles[i];
        tiles[0] = last;
    }

    /* Blank the columns whose mask byte lacks this row's bit. */
    u8 map_row = (u8)(SubmenuScrollProgress - FirstMapRowProgress) >> 1;
    for (int column = MapRowTiles - 1; column >= 0; column--) {
        if ((LevelInfo_SubmenuMapMask[column] & Submenu_MapRowMasks[map_row]) == 0)
            tiles[column] = Tile_MapBlank;
    }
}

/* Inv_HasCompass and Inv_HasMap: bit (level - 1) of the slot; level 9 the slot two on, bit 0. In the
 * overworld 0 (A = CurLevel). */
static u8 HasLevelItem(u8 slot)
{
    if (CurLevel == Level_Overworld)
        return CurLevel;
    u8 level_index = CurLevel - 1;
    if (level_index >= LevelsPerByte)
        slot += Level9Slots;
    return InvItems[slot] & Util_BitMasks[level_index & (LevelsPerByte - 1)];
}

/* ------------------------------------------------------------------------------------------------
 * Inv_HasCompass  bank 5 $B5EB                                                     asm:Inv_HasCompass
 * Tests whether Link has the compass of the current level.
 *
 * Returns 0 in the overworld or without it, nonzero with it. Levels 1-8: InvCompass; level 9: InvCompass9.
 */
u8 Inv_HasCompass(void)
{
    return HasLevelItem(ItemSlot_Compasses);    /* a branch into Inv_HasMap's test */
}

/* ------------------------------------------------------------------------------------------------
 * Inv_HasMap  bank 5 $B5EF                                                             asm:Inv_HasMap
 * Tests whether Link has the map of the current level.
 *
 * Returns 0 in the overworld or without it, nonzero with it. Levels 1-8: InvMap; level 9: InvMap9.
 */
u8 Inv_HasMap(void)
{
    return HasLevelItem(ItemSlot_Maps);
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_WriteScanningMapRoomMark  bank 5 $B608                 asm:Submenu_WriteScanningMapRoomMark
 * Writes the map sheet tile for room SubmenuScanRoomId into the row being built.
 *
 * column = 1-$10: the tile goes to DynTileBuf+2+column. RoomId is the scanned room for the door lookups, then
 * the real one again. OpenDoorwayMask is left as the room's passable sides, $13 if unvisited. A side is
 * passable when its door type is 0 (open), or 4 or more with the room flag bit of that side set
 * (Door_ShiftOpenDoorwayMask).
 */
u8 Submenu_WriteScanningMapRoomMark(u8 column /*Y*/)  /* returns Y */
{
    u8 room_id;
    RoomFlags_Get(&room_id);
    u8 real_room_id = RoomId;
    RoomId = SubmenuScanRoomId;

    OpenDoorwayMask = UnvisitedMask;
    if (MEM[(u16)(W16(RoomFlagsPtr) + RoomId)] & RoomFlag_Visited) {
        /* One bit per side shifted in: up, down, left, right. */
        FindDoorDir = Dir_Up;
        u8 side_index = SideIndex_Up;
        do {
            Door_ShiftOpenDoorwayMask(Door_FindTypeByDirBit(), side_index);
            side_index--;
            FindDoorDir >>= 1;
        } while (FindDoorDir != 0);
    }

    RoomId = real_room_id;
    DynTileBuf[2 + column] = OpenDoorwayMask + Tile_MapRoomMarks;
    return column;
}

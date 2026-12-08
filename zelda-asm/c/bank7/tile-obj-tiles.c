/* bank7/tile-obj-tiles.c: src/bank7/tile-obj-tiles.asm as pseudo-C.
 *
 * The room's unique id (its dungeon layout id), and changing background tiles during play: the 2 x 2 tiles
 * under a tile object (push block, rock, armos, revealed stairs) on screen and in the tile map; the whole tile
 * map filled with one tile.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define PpuAddr         0x00        /* [00] high, [01] low: Ppu_MapScreenPosToAddr's result */
#define Cursor          0x00        /* [00:01]: the play area tile map (Tile_FillTileMap) */
#define PosY            Tmp[0x02]   /* Ppu_MapScreenPosToAddr's arguments */
#define PosX            Tmp[0x03]
#define FirstTile       Tmp[0x05]   /* also read by Tile_ChangePlayAreaSquare */
#define FillTile        Tmp[0x0A]

#define UniqueRoomIdMask    0x3F    /* LevelBlockAttrsD bits 5-0 */

/* Two transfer records of two tiles, one above the other: the left and the right column of the square. */
#define Rec_AddrHi          0
#define Rec_AddrLo          1
#define Rec_Control         2
#define Rec_TopTile         3
#define Rec_BottomTile      4
#define RecordSize          5
#define RecordsSize         10
#define VerticalTwoTiles    0x82    /* bit 7: step 32 (down), count 2 */
#define EndMarker           0xFF
#define FirstRunTile        0x46    /* $46-$F2: four consecutive tiles on screen; others four copies */
#define LastRunTile         0xF2

/* The play area tile map: 32 columns of $16 tiles. */
#define TileMapEnd          ((u16)(PlayAreaTiles - MEM + 32 * 0x16))

/* ------------------------------------------------------------------------------------------------
 * Room_GetUniqueRoomId  bank 7 $E85A                                             asm:Room_GetUniqueRoomId
 * Gets the current room's unique room id (bits 5-0 of its attribute byte D).
 *
 * In a dungeon the room layout id; cellars are $3E (tunnel) and $3F (item cellar). The overworld layout
 * takes bits 6-0 of the same byte itself.
 */
u8 Room_GetUniqueRoomId(void)
{
    return LevelBlockAttrsD[RoomId] & UniqueRoomIdMask;
}

/* ------------------------------------------------------------------------------------------------
 * Tile_ChangeTileObjTiles  bank 7 $E862                                       asm:Tile_ChangeTileObjTiles
 * Replaces the 2x2 background tiles of the square under an object, on screen and in the tile map.
 *
 * On screen (two records appended to DynTileBuf) a tile $46-$F2 is the first of four, t and t+1 in the left
 * column, t+2 and t+3 in the right one; any other tile is written four times. The tile map has its own rule
 * (Tile_ChangePlayAreaSquare); the tiles callers pass come out the same under both. Bank 4 is selected again
 * on return when ReturnToBank4 is set (the bank 4 callers set it), bank 5 stays otherwise; the flag is cleared.
 */
u8 Tile_ChangeTileObjTiles(u8 first_tile /*A*/, u8 obj_index /*X*/)
{
    FirstTile = first_tile;
    PosX = ObjX[obj_index];
    PosY = ObjY[obj_index];
    Ppu_MapScreenPosToAddr();

    u8 *left = &DynTileBuf[DynTileBufLen];
    u8 *right = left + RecordSize;
    left[Rec_AddrHi] = Tmp[PpuAddr];
    right[Rec_AddrHi] = Tmp[PpuAddr];
    left[Rec_AddrLo] = Tmp[PpuAddr + 1];
    right[Rec_AddrLo] = Tmp[PpuAddr + 1];
    right[Rec_AddrLo]++;                            /* the right column */
    left[Rec_TopTile] = FirstTile;
    left[Rec_BottomTile] = FirstTile;
    right[Rec_TopTile] = FirstTile;
    right[Rec_BottomTile] = FirstTile;
    if (FirstTile >= FirstRunTile && FirstTile <= LastRunTile) {
        right[Rec_TopTile] = FirstTile + 2;         /* e.g. stairs: $70, $71 left; $72, $73 right */
        right[Rec_BottomTile] = FirstTile + 2;
        left[Rec_BottomTile]++;
        right[Rec_BottomTile]++;
    }
    left[Rec_Control] = VerticalTwoTiles;
    right[Rec_Control] = VerticalTwoTiles;
    left[RecordsSize] = EndMarker;
    DynTileBufLen += RecordsSize;                   /* on the end marker */

    obj_index = Tile_ChangePlayAreaSquare(obj_index);
    ReturnToBank4 = 0;
    return obj_index;
}

/* ------------------------------------------------------------------------------------------------
 * Tile_FillTileMap  bank 7 $E8D8                                                     asm:Tile_FillTileMap
 * Fills the whole play area tile map ($6530-$67EF) with one tile.
 *
 * Only the map in RAM: nothing goes to the screen. Brick $F6 before any dungeon room is laid out
 * (RoomLayout_LayOutRoom); blank $24 at the end of a level (Mode12EndLevel_Init) and when Zelda's room hands
 * over to mode $13 (Zelda_State1WaitForEnding). Leaves [00:01] = $67F0 and bank 5 selected.
 */
void Tile_FillTileMap(void)
{
    Tile_FetchPlayAreaTilesAddr();
    do {
        MEM[W16(Cursor)] = FillTile;
        Math_Add1ToInt16At0();
    } while (W16(Cursor) != TileMapEnd);
}

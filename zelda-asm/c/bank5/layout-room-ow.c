/* bank5/layout-room-ow.c: asm/bank5/layout-room-ow.asm as pseudo-C.
 *
 * Lays out an overworld room, a cave or a dungeon cellar (16 x 11 squares of 2 x 2 tiles) into the play area
 * tile map. A layout is 16 column bytes (high nibble: column heap, low nibble: column in the heap); a column
 * is 11 square descriptors (bits 5-0 the square, bit 6 written twice, bit 7 first square of a column). While
 * laying out, a found secret turns a tree into stairs and a rock wall into a cave mouth, and the placeholder
 * squares $E5-$EA become the room's tile object.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define Cursor          0x00        /* [00:01]: the play area tile map, top left cell of the square */
#define LayoutPtr       0x02        /* [02:03]: the 16 layout bytes */
#define DescriptorPtr   0x04        /* [04:05]: the square descriptor being laid out */
#define Column          Tmp[0x06]   /* square column 0-15 */
#define Row             Tmp[0x07]   /* square row 0-10 */
#define RoomFlagsPtr    0x08        /* [08:09]: this level's room flags */
#define Placeholder     Tmp[0x0A]   /* the placeholder tile being compared */
#define DoublePending   Tmp[0x0C]   /* $40 between the two copies of a doubled square */
#define SquareIndex     Tmp[0x0D]   /* the square's index: RoomLayout_WriteSquareOW reads it */

/* The 16-bit value stored at a table or variable of MEM. */
#define WordAt(table)   W16((u16)((table) - MEM))

/* Layouts and square descriptors. */
#define LayoutIdMask        0x7F    /* LevelBlockAttrsD bits 6-0 */
#define LayoutSize          0x10    /* 16 columns */
#define HeapShift           4       /* layout byte: high nibble = column heap */
#define ColumnInHeapMask    0x0F    /*   low nibble = column in the heap */
#define ColumnStart         0x80    /* descriptor bit 7 */
#define DoubleSquare        0x40    /* descriptor bit 6: written twice */
#define SquareMask          0x3F    /* descriptor bits 5-0 */
#define RoomColumns         0x10
#define ColumnSquares       0x0B
#define ColumnTiles         0x16    /* a tile column of the map */
#define SquareTiles         2       /* a square is 2 tiles high */

/* The room's secret. */
#define SecretFound         0x80    /* room flags bit 7 */
#define TreeObjTile         0xE7    /* placeholders that become stairs ... */
#define UnusedObjTile       0xEA
#define RockWallObjTile     0xE6    /* ... and a cave mouth */
#define StairsSquare        0x10    /* any index $10 and up: four consecutive tiles */
#define CaveMouthSquare     0x0C    /* a secondary square: two $F3 above two $24 */

/* Tile object placeholders $E5-$EA. */
#define LastPlaceholder     0xEA
#define PlaceholderCount    6
#define PlayAreaTopY        0x40

/* Squares. */
#define FirstPlainSquare    0x10    /* below: RoomLayout_OWSecondarySquareTiles */

/* Cave and cellar layouts: offsets into RoomLayout_SubroomLayoutAddrs. */
#define Subroom_Cave        0
#define Subroom_Shortcut    2
#define Subroom_Tunnel      4       /* cellar layout id $3E */
#define Subroom_ItemCellar  6       /* cellar layout id $3F */

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_LayOutRoomOW  bank 5 $A9F4                                       asm:RoomLayout_LayOutRoomOW
 * Lays out the overworld room RoomId into the play area tile map.
 *
 * The layout id is 7 bits here (bit 7 is shifted out). RoomLayout_RoomsOW holds ids $00-$78; ids $79-$7B fall
 * on the three 16-byte tables after it.
 */
void RoomLayout_LayOutRoomOW(void)
{
    u8 layout_id = LevelBlockAttrsD[RoomId] & LayoutIdMask;
    SetW16(LayoutPtr, WordAt(RoomLayout_RoomsOWAddr) + layout_id * LayoutSize);
    /* [06] holds the high byte of the product: the layout below zeroes it first. */
    RoomLayout_LayOutRoomOrCaveOW();    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_LayOutRoomOrCaveOW  bank 5 $AA1B                           asm:RoomLayout_LayOutRoomOrCaveOW
 * Lays out 16 x 11 squares from a 16-byte layout: overworld room, cave or cellar.
 *
 * Column by column, top to bottom: the column's heap is found through RoomLayout_ColumnDirectoryOW and the
 * column by counting descriptors with bit 7 up to it; then 11 squares are read, a doubled one twice, whatever
 * the bit 7 of the bytes after the first. A found secret (room flags bit 7) writes stairs for a tree ($E7) or
 * placeholder $EA and a cave mouth for a rock wall ($E6): none of them becomes a tile object.
 * RoomTileObjType/X/Y are set by the last placeholder laid out, and not cleared here otherwise.
 */
void RoomLayout_LayOutRoomOrCaveOW(void)
{
    SetW16(RoomFlagsPtr, WordAt(&LevelInfo_WorldFlagsAddr));
    Tile_FetchPlayAreaTilesAddr();
    DoublePending = 0;

    for (Column = 0; Column < RoomColumns; Column++) {
        u8 layout_byte = MEM[(u16)(W16(LayoutPtr) + Column)];
        u8 heap_offset = (layout_byte >> HeapShift) * 2;    /* 2 bytes an address */
        SetW16(DescriptorPtr, W16((u16)(RoomLayout_ColumnDirectoryOW - MEM + heap_offset)));

        /* Walk the heap to the start of the column wanted: the (n+1)-th descriptor with bit 7. */
        u8 offset = 0xFF;
        for (s8 starts = layout_byte & ColumnInHeapMask; starts >= 0; starts--) {
            do
                offset++;
            while (!(MEM[(u16)(W16(DescriptorPtr) + offset)] & ColumnStart));
        }
        Math_AddToInt16At4(offset);

        for (Row = 0; Row != ColumnSquares; Row++) {
            SquareIndex = MEM[W16(DescriptorPtr)] & SquareMask;
            u8 tile = RoomLayout_OWSquareTiles[SquareIndex];
            if (MEM[(u16)(W16(RoomFlagsPtr) + RoomId)] & SecretFound) {
                if (tile == TreeObjTile || tile == UnusedObjTile) {
                    SquareIndex = StairsSquare;
                    tile = Tile_Stairs;
                } else if (tile == RockWallObjTile) {
                    SquareIndex = CaveMouthSquare;
                    tile = CaveMouthSquare;     /* the A the asm leaves: ignored for a secondary square */
                }
            }
            tile = RoomLayout_CheckTileObj(tile);
            RoomLayout_WriteSquareOW(tile, 0);
            Math_AddToInt16At0(SquareTiles);

            /* A doubled square stays on its descriptor for one more row. */
            if (MEM[W16(DescriptorPtr)] & DoubleSquare) {
                DoublePending ^= DoubleSquare;
                if (DoublePending)
                    continue;
            }
            Math_Add1ToInt16At4();
        }

        /* The cursor is at the top of the next tile column, the right half of the squares just written. */
        Math_AddToInt16At0(ColumnTiles);
    }
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_CheckTileObj  bank 5 $AABF                                       asm:RoomLayout_CheckTileObj
 * Turns a tile object placeholder square ($E5-$EA) into the room's tile object and its drawn tile.
 *
 * Not a placeholder: returns the tile unchanged. A placeholder sets RoomTileObjType (RoomLayout_TileObjTypes)
 * at column * $10, row * $10 + $40, and returns the tile to draw (RoomLayout_TileObjSquareTilesOW). One tile
 * object per room: each placeholder overwrites the previous one. Types $66 and $67 never come out: no column
 * heap holds squares $2A and $2B (tiles $E9, $EA).
 */
u8 RoomLayout_CheckTileObj(u8 square_tile /*A*/)
{
    u8 index = PlaceholderCount - 1;
    Placeholder = LastPlaceholder;
    while (square_tile != Placeholder) {
        Placeholder--;
        if (index-- == 0)
            return square_tile;         /* not $E5-$EA; a branch to RoomLayout_CheckTileObj_Return */
    }
    RoomTileObjType = RoomLayout_TileObjTypes[index];
    RoomTileObjX = Column << 4;
    RoomTileObjY = (Row << 4) + PlayAreaTopY;
    return RoomLayout_TileObjSquareTilesOW[index];
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_CheckTileObj_Return  bank 5 $AAF0                         asm:RoomLayout_CheckTileObj_Return
 * Shared return of RoomLayout_LayOutRoomOrCaveOW and RoomLayout_CheckTileObj.
 */
void RoomLayout_CheckTileObj_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_WriteSquareOW  bank 5 $AAF1                                     asm:RoomLayout_WriteSquareOW
 * Writes one 2 x 2 tile overworld square into the play area tile map.
 *
 * The map is stored by column, $16 tiles a column: the cells are at the cursor + offset, + 1, + $16, + $17.
 * Square index $10 and up: tiles T, T+1, T+2, T+3 (top left, bottom left, top right, bottom right). Below
 * $10: the four tiles of RoomLayout_OWSecondarySquareTiles entry SquareIndex; first_tile is ignored.
 */
void RoomLayout_WriteSquareOW(u8 first_tile /*A*/, u8 offset /*Y*/)
{
    u8 top_left, bottom_left, top_right, bottom_right;
    if (SquareIndex >= FirstPlainSquare) {
        top_left = first_tile;
        bottom_left = first_tile + 1;
        top_right = first_tile + 2;
        bottom_right = first_tile + 3;
    } else {
        const u8 *tiles = &RoomLayout_OWSecondarySquareTiles[SquareIndex * 4];
        top_left = tiles[0];
        bottom_left = tiles[1];
        top_right = tiles[2];
        bottom_right = tiles[3];
    }
    u16 cursor = W16(Cursor);
    MEM[(u16)(cursor + offset)] = top_left;
    offset++;
    MEM[(u16)(cursor + offset)] = bottom_left;
    offset += ColumnTiles - 1;
    MEM[(u16)(cursor + offset)] = top_right;
    offset++;
    MEM[(u16)(cursor + offset)] = bottom_right;
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_PatchColumnDirectoryForCellar  bank 5 $AB30     asm:RoomLayout_PatchColumnDirectoryForCellar
 * Points entry 0 of RoomLayout_ColumnDirectoryOW at the overworld heap 0 or, in a dungeon, at the cellar heap.
 *
 * Called for every room, so the directory (a RAM copy) is right for the cellars of the current dungeon, whose
 * layouts use heap 0 only.
 */
void RoomLayout_PatchColumnDirectoryForCellar(void)
{
    u16 heap = WordAt(RoomLayout_ColumnHeapOWAddr);
    if (CurLevel != Level_Overworld)
        heap = (u16)(RoomLayout_ColumnHeapUWCellar - MEM);
    SetW16((u16)(RoomLayout_ColumnDirectoryOW - MEM), heap);
}

/* The common tail of the three init steps below: lays out the cave or cellar at layout_offset in
 * RoomLayout_SubroomLayoutAddrs (the unnamed label after ModeBCave_Init_LayOutCave's LDX). */
static void LayOutSubroom(u8 layout_offset)
{
    SetW16(LayoutPtr, W16((u16)(RoomLayout_SubroomLayoutAddrs - MEM + layout_offset)));
    GameSubmode++;
    RoomLayout_LayOutRoomOrCaveOW();
}

/* ------------------------------------------------------------------------------------------------
 * ModeBCave_Init_LayOutCave  bank 5 $AB4D                                   asm:ModeBCave_Init_LayOutCave
 * Mode $B init step: lays out the ordinary cave room and advances GameSubmode.
 */
void ModeBCave_Init_LayOutCave(void)
{
    LayOutSubroom(Subroom_Cave);
}

/* ------------------------------------------------------------------------------------------------
 * ModeCShortcut_Init_LayOutShortcut  bank 5 $AB5E                   asm:ModeCShortcut_Init_LayOutShortcut
 * Mode $C init step: lays out the shortcut stairs room and advances GameSubmode.
 */
void ModeCShortcut_Init_LayOutShortcut(void)
{
    LayOutSubroom(Subroom_Shortcut);
}

/* ------------------------------------------------------------------------------------------------
 * Mode9Cellar_Init_LayOutCellar  bank 5 $AB62                           asm:Mode9Cellar_Init_LayOutCellar
 * Mode 9 init step: lays out the cellar (tunnel or item cellar) and advances GameSubmode.
 *
 * Bit 0 of the cellar's layout id picks the layout: even ($3E) the tunnel with a ladder at each end, odd
 * ($3F) the item cellar. CurRow = 0: the rows go to the screen from the top afterwards.
 */
void Mode9Cellar_Init_LayOutCellar(void)
{
    CurRow = 0;
    LayOutSubroom((Room_GetUniqueRoomId() & 1) ? Subroom_ItemCellar : Subroom_Tunnel);
}

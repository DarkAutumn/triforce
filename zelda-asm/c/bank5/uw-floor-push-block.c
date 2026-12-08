/* bank5/uw-floor-push-block.c: src/bank5/uw-floor-push-block.asm as pseudo-C.
 *
 * Lays out the floor of a dungeon room (12 x 7 squares of 2 x 2 tiles) from its room layout and the dungeon
 * column heaps, and creates the push block object for rooms flagged with one.
 *
 * A room layout is 12 bytes, one per floor column: high nibble = column heap 0-9, low nibble = the column
 * inside that heap. A square descriptor in a heap: bit 7 = first square of a column, bits 6-4 = extra
 * repeats (the square is written 1-8 times), bits 2-0 = index into RoomLayout_UWSquareTiles; bit 3 is not
 * read. The play area tile map is stored by column, $16 tiles per column.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define CursorPtr       0x00        /* [00:01]: the play area cell of the square's top-left tile */
#define LayoutPtr       0x02        /* [02:03]: the room's 12 layout bytes */
#define SquarePtr       0x04        /* [04:05]: the current square descriptor */
#define LayoutIdTimes4  Tmp[0x00]   /* before [00:01] becomes the cursor */
#define FloorColumn     Tmp[0x06]   /* 0-11 */
#define FloorRow        Tmp[0x07]   /* 0-6 */
#define RepeatsDone     Tmp[0x08]   /* repeats written of the current square */

/* The floor: 12 squares wide, 7 high, from tile column 4, row 4 of the play area ($658C; pixel $20,$60). */
#define FloorColumns        12
#define FloorRows           7
#define FloorTopLeft        0x658C
#define ColumnHeight        0x16
#define SquareHeight        2
#define NextFloorColumn     0x1E    /* from 14 tiles below a column's top to the top two columns right */

#define Descriptor_ColumnStart  0x80
#define Descriptor_RepeatsShift 4       /* bits 6-4 */
#define Descriptor_RepeatsMask  0x07
#define Descriptor_Square       0x07
#define Layout_HeapShift        4       /* the high nibble */
#define Layout_ColumnMask       0x0F

/* RoomLayout_WriteSquareUW: tiles $70-$F2 are the first of four consecutive tiles (top-left, bottom-left,
 * top-right, bottom-right); any other tile fills all four cells. */
#define FirstFourTileSquare     0x70
#define FourTileSquareEnd       0xF3

/* PushBlock_FindAndCreate: the block object always goes in slot $0B. */
#define PushBlock_Id            0x0B
#define PushBlockType           0x68
#define BlockTile               0xB0
#define LayoutId_Entrance       0x21    /* the level entrance room: a fixed position, never used */
#define EntranceBlockX          0x40
#define EntranceBlockY          0x80
#define BlockSearchRow          0x0A    /* the middle floor row, Y = $90 */
#define BlockSearchY            0x90
#define FirstSearchColumnOffset 0x08    /* tile column 4, 2 bytes per column in Tile_PlayAreaColumnAddrs */
#define SearchColumnStep        4       /* one square: 2 tile columns */
#define SearchEndColumnOffset   0x34    /* tile column 26: X = $D0 when nothing is found */
#define ColumnOffsetToX         2       /* X = column offset * 4 (a tile column is 8 pixels) */

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_LayOutUWFloor  bank 5 $A720                                 asm:RoomLayout_LayOutUWFloor
 * Writes the 12 x 7 squares of the current dungeon room's floor into the play area tile map.
 *
 * The layout id is the unique room id (LevelBlockAttrsD bits 5-0); its 12 bytes are at RoomLayout_RoomsUW +
 * id * 12. The walls and doors are already laid out by the caller.
 */
void RoomLayout_LayOutUWFloor(void)
{
    u8 layout_id = Room_GetUniqueRoomId();
    SetW16(LayoutPtr, (u16)(RoomLayout_RoomsUW - MEM));
    LayoutIdTimes4 = layout_id << 2;    /* added three times: 12 bytes a layout */
    Math_AddToInt16At2(LayoutIdTimes4);
    Math_AddToInt16At2(LayoutIdTimes4);
    Math_AddToInt16At2(LayoutIdTimes4);
    SetW16(CursorPtr, FloorTopLeft);

    for (FloorColumn = 0; FloorColumn < FloorColumns; FloorColumn++) {
        u8 layout_byte = MEM[(u16)(W16(LayoutPtr) + FloorColumn)];
        u8 heap_offset = (layout_byte >> Layout_HeapShift) * 2;   /* 2 bytes an address */
        SetW16(SquarePtr, RoomLayout_UWColumnHeapAddrs[heap_offset]
                          | RoomLayout_UWColumnHeapAddrs[heap_offset + 1] << 8);

        /* Walk the heap, counting the column starts, to the start of the column wanted. */
        u8 columns_to_skip = layout_byte & Layout_ColumnMask;
        u8 offset = 0;
        for (;; offset++) {
            if ((MEM[(u16)(W16(SquarePtr) + offset)] & Descriptor_ColumnStart) && columns_to_skip-- == 0)
                break;
        }
        Math_AddToInt16At4(offset);

        RepeatsDone = 0;
        for (FloorRow = 0; FloorRow < FloorRows; FloorRow++) {
            u8 descriptor = MEM[W16(SquarePtr)];
            RoomLayout_WriteSquareUW(RoomLayout_UWSquareTiles[descriptor & Descriptor_Square], 0);
            Math_AddToInt16At0(SquareHeight);   /* the next square of this column */
            u8 repeats = (MEM[W16(SquarePtr)] >> Descriptor_RepeatsShift) & Descriptor_RepeatsMask;
            if (repeats != RepeatsDone) {
                RepeatsDone++;                  /* write the same square again */
            } else {
                RepeatsDone = 0;
                Math_Add1ToInt16At4();          /* the next descriptor */
            }
        }
        Math_AddToInt16At0(NextFloorColumn);
    }
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_WriteSquareUW  bank 5 $A7C1                                 asm:RoomLayout_WriteSquareUW
 * Writes one 2 x 2 tile dungeon square into the play area tile map.
 *
 * offset: from [00:01] to the square's top-left cell (8 bits, as the asm's Y). The map is stored by
 * column: the right cells are $16 further.
 */
void RoomLayout_WriteSquareUW(u8 square_tile /*A*/, u8 offset /*Y*/)
{
    bool four_tiles = square_tile >= FirstFourTileSquare && square_tile < FourTileSquareEnd;
    u8 step = four_tiles ? 1 : 0;
    u16 square = W16(CursorPtr);
    MEM[(u16)(square + offset)] = square_tile;                                     /* top left */
    MEM[(u16)(square + (u8)(offset + 1))] = square_tile + step;                    /* bottom left */
    MEM[(u16)(square + (u8)(offset + ColumnHeight))] = square_tile + 2 * step;     /* top right */
    MEM[(u16)(square + (u8)(offset + ColumnHeight + 1))] = square_tile + 3 * step; /* bottom right */
}

/* ------------------------------------------------------------------------------------------------
 * PushBlock_FindAndCreate  bank 5 $A7F1                                   asm:PushBlock_FindAndCreate
 * Creates the push block object (type $68) in object slot $0B at the room's block tile.
 *
 * Called by Room_SetUpItemAndPushBlock when the room's push block flag is set, after the room is laid out.
 * The block goes at the leftmost block tile of the middle floor row, testing every second tile column from
 * 4 to 24; if none matches it is still created, at X = $D0. No room of the level data has both the
 * entrance layout and the push block flag, so its fixed position is never used.
 */
void PushBlock_FindAndCreate(void)
{
    ObjState[PushBlock_Id] = 0;
    ObjDir[PushBlock_Id] = 0;
    if (Room_GetUniqueRoomId() == LayoutId_Entrance) {
        ObjX[PushBlock_Id] = EntranceBlockX;
        ObjY[PushBlock_Id] = EntranceBlockY;
    } else {
        u8 column_offset = FirstSearchColumnOffset;
        do {
            SetW16(CursorPtr, Tile_PlayAreaColumnAddrs[column_offset]
                              | Tile_PlayAreaColumnAddrs[column_offset + 1] << 8);
            if (MEM[(u16)(W16(CursorPtr) + BlockSearchRow)] == BlockTile)
                break;
            column_offset += SearchColumnStep;
        } while (column_offset != SearchEndColumnOffset);
        ObjX[PushBlock_Id] = column_offset << ColumnOffsetToX;
        ObjY[PushBlock_Id] = BlockSearchY;
    }
    ObjType[PushBlock_Id] = PushBlockType;
}

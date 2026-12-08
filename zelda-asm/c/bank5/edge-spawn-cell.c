/* bank5/edge-spawn-cell.c: src/bank5/edge-spawn-cell.asm as pseudo-C.
 *
 * Picks the next cell on the screen's outer ring where a monster may walk in from the edge (overworld rooms
 * whose monsters come from the edges). Obj_Init, the caller, places the monster at the cell and refuses it
 * when it is too close to Link.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define Cursor          0x00        /* [00:01]: the play area tile map */
#define Cell            Tmp[0x0A]   /* the cell being tested */

/* A cell: row in the high nibble ($4 top .. $E bottom), column in the low nibble ($0 left .. $F right). */
#define CellRowMask     0xF0
#define CellColumnMask  0x0F
#define LeftColumn      0x00
#define RightColumn     0x0F
#define TopRow          0x40
#define BottomRow       0xE0
#define OneRowDown      0x10
#define OneRowUp        0xF0        /* - $10 */
#define CellColumnTiles 0x2C        /* two tile columns of $16 */
#define TileRowShift    3           /* two tile rows a cell row, from row 4 at the top */
#define FirstClosedTile 0x84        /* stricter than walking ($89): tiles $84-$88 are refused */

/* ------------------------------------------------------------------------------------------------
 * EdgeSpawn_FindNextCell  bank 5 $9024                                         asm:EdgeSpawn_FindNextCell
 * Advances CurEdgeSpawnCell counterclockwise around the screen's outer ring to the next open cell.
 *
 * One cell a step: down the left edge, right along the bottom, up the right edge, left along the top. The
 * corners $E0 and $4F are never tested: the step into them also moves along the next edge. Open: the tile at
 * the cell's top left is below $84. When no cell of the ring is open the lap ends on the stored cell, which is
 * kept although it has just failed too. No random numbers.
 */
void EdgeSpawn_FindNextCell(void)
{
    Cell = CurEdgeSpawnCell;
    do {
        u8 column = Cell & CellColumnMask;
        if (column == LeftColumn)
            Cell += OneRowDown;
        else if (column == RightColumn)
            Cell += OneRowUp;

        u8 row = Cell & CellRowMask;
        if (row == BottomRow)
            Cell++;                     /* right along the bottom */
        else if (row == TopRow)
            Cell--;                     /* left along the top */

        Tile_FetchPlayAreaTilesAddr();
        for (u8 n = Cell & CellColumnMask; n != 0; n--)
            Math_AddToInt16At0(CellColumnTiles);
        u8 tile_row = (u8)((Cell & CellRowMask) - TopRow) >> TileRowShift;
        if (MEM[(u16)(W16(Cursor) + tile_row)] < FirstClosedTile)
            break;
    } while (Cell != CurEdgeSpawnCell);
    CurEdgeSpawnCell = Cell;
}

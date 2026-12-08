/* bank5/ow-shortcut-map-square.c: src/bank5/ow-shortcut-map-square.asm as pseudo-C.
 *
 * Overworld stairs put back when a room is laid out (a room whose rock or gravestone was pushed, a room reached
 * by shortcut stairs: room flag bit 5); one 16 x 16 square of the play area tile map rewritten under a tile
 * object; the copy of the tile map to the screen, one row a frame. The 982 bytes of $FF filler after the code
 * are not translated.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define Cursor          0x00        /* [00:01]: the play area tile map */
#define FirstTile       Tmp[0x05]   /* Tile_ChangePlayAreaSquare: the square's first tile */
#define SquareIndex     Tmp[0x0D]   /* RoomLayout_WriteSquareOW reads it */

/* Room flags. */
#define SecretFound         0x80    /* bit 7 */
#define RestoreStairs       0x20    /* bit 5 */

/* Squares. */
#define StairsSquare        0x10    /* any index $10 and up: four consecutive tiles */
#define CaveMouthSquare     0x0C    /* a secondary square: two $F3 above two $24 */
#define RockWallTile        0xD8
#define FirstRunTile        0x27    /* $27-$F2: the first of four consecutive tiles */
#define LastRunTile         0xF2
#define LastSecondarySquare 0x0E    /* RoomLayout_OWSquareTiles is searched from $0E down to 1 */

/* The play area tile map: 32 columns of $16 tiles, column after column, under the status bar. */
#define TileMapAddr         ((u16)(PlayAreaTiles - MEM))
#define SquarePixelMask     0xF0
#define PlayAreaTopY        0x40
#define ColumnAddrShift     2       /* X / 8 tiles, times 2 bytes an address */
#define TileRowShift        3
#define PlayAreaRows        0x16

/* The address of the tile column at pixel x (a multiple of 8) and the tile row at pixel y. */
#define ColumnAddrAt(x)     W16((u16)(Tile_PlayAreaColumnAddrs - MEM + ((x) >> ColumnAddrShift)))
#define TileRowAt(y)        ((u8)((y) - PlayAreaTopY) >> TileRowShift)

/* ------------------------------------------------------------------------------------------------
 * Secret_RestoreStairsOW  bank 5 $AB73                                         asm:Secret_RestoreStairsOW
 * Overworld: after a room is laid out, puts its stairs square back if room flag bit 5 says so.
 *
 * Only while the secret is not found (bit 7). Bit 5 is set by RoomFlags_MarkVisited for the room where a rock
 * or gravestone was pushed its full distance and for the room Link reaches by shortcut stairs. The spot is
 * Room_GetShortcutOrItemXY's; what is there decides: a gravestone stays; a rock wall becomes stairs when the
 * room's tile object is a rock, else a cave mouth and the tile object is removed (the level data never gets
 * there: of the rooms that can have bit 5, only $1D has a rock wall at its spot, and its object is a rock);
 * anything else (tree, rock ...) becomes stairs, tiles $70-$73.
 */
void Secret_RestoreStairsOW(void)
{
    u8 room_id;
    if (RoomFlags_Get(&room_id) & SecretFound)
        return;
    if (!(MEM[(u16)(W16(Cursor) + room_id)] & RestoreStairs))
        return;
    Tile_FetchPlayAreaTilesAddr();      /* not used: the cursor is set again below */

    u8 spot_y;
    u8 spot_x = Room_GetShortcutOrItemXY(&spot_y);
    SetW16(Cursor, ColumnAddrAt(spot_x));
    u8 row = TileRowAt(spot_y);
    u8 tile = MEM[(u16)(W16(Cursor) + row)];

    if (tile == Tile_Gravestone)
        return;
    if (tile == RockWallTile && RoomTileObjType != Rock) {
        RoomTileObjType = 0;
        SquareIndex = CaveMouthSquare;
        RoomLayout_WriteSquareOW(CaveMouthSquare, row);     /* the tile is ignored for this square */
        return;
    }
    SquareIndex = StairsSquare;                             /* a tree, a rock ... */
    RoomLayout_WriteSquareOW(Tile_Stairs, row);
}

/* ------------------------------------------------------------------------------------------------
 * Tile_ChangePlayAreaSquare  bank 5 $ABC4                                   asm:Tile_ChangePlayAreaSquare
 * Rewrites the 16x16 square of the play area tile map under an object, from the tile in [05].
 *
 * The object's position is rounded down to the square. Only the map in RAM changes (what tile collision
 * reads); the caller, Tile_ChangeTileObjTiles, cues the screen. Dungeons use it too (push block, stairs).
 * A tile $27-$F2 is the first of four consecutive tiles; any other is looked for in RoomLayout_OWSquareTiles
 * from $0E down to 1 and its secondary square written ($24 -> four $24, $26 -> four $26); not found, square
 * 0 (four $24).
 */
u8 Tile_ChangePlayAreaSquare(u8 obj_index /*X*/)
{
    SetW16(Cursor, ColumnAddrAt(ObjX[obj_index] & SquarePixelMask));
    Math_AddToInt16At0(TileRowAt(ObjY[obj_index] & SquarePixelMask));

    u8 tile = FirstTile;
    u8 square = StairsSquare;
    if (tile < FirstRunTile || tile > LastRunTile) {
        for (square = LastSecondarySquare; square != 0; square--) {
            if (tile == RoomLayout_OWSquareTiles[square])
                break;
        }
    }
    SquareIndex = square;
    RoomLayout_WriteSquareOW(tile, 0);
    return obj_index;
}

/* ------------------------------------------------------------------------------------------------
 * Tile_FetchPlayAreaTilesAddr  bank 5 $AC07                               asm:Tile_FetchPlayAreaTilesAddr
 * Points [00:01] at the start of the play area tile map, PlayAreaTiles ($6530).
 *
 * The map is 32 columns of 22 ($16) tiles, column after column: a tile is at $6530 + column * $16 + row.
 */
void Tile_FetchPlayAreaTilesAddr(void)
{
    SetW16(Cursor, TileMapAddr);
}

/* ------------------------------------------------------------------------------------------------
 * Mode_CopyNextRowAndAdvanceSubmodeWhenDone  bank 5 $AC10   asm:Mode_CopyNextRowAndAdvanceSubmodeWhenDone
 * Submode step: copies one tile row to the transfer buffer; after the last row, next submode.
 *
 * One row a frame: the play area takes 22 frames. Returns true on the call that copied the last row. A submode
 * of the mode 9, $A, $B and $C inits; the death mode calls it too.
 */
bool Mode_CopyNextRowAndAdvanceSubmodeWhenDone(void)
{
    if (!Transfer_CopyNextPlayAreaRow())
        return false;
    GameSubmode++;                      /* a branch to the INC of ModeALeaveCellar_Init_Sub4_LayOutRoom */
    return true;
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_CopyNextPlayAreaRow  bank 5 $AC16                             asm:Transfer_CopyNextPlayAreaRow
 * Copies tile row CurRow of the play area to the dynamic transfer buffer, then increments CurRow.
 *
 * Returns true when CurRow has reached $16: all 22 rows copied.
 */
bool Transfer_CopyNextPlayAreaRow(void)
{
    Transfer_CopyRowToTileBuf();
    CurRow++;
    return CurRow >= PlayAreaRows;
}

/* ------------------------------------------------------------------------------------------------
 * ModeALeaveCellar_Init_Sub4_LayOutRoom  bank 5 $AC20           asm:ModeALeaveCellar_Init_Sub4_LayOutRoom
 * Submode step: lays out the room's tile map, sets CurRow to 0 and goes to the next submode.
 *
 * Submode 4 of mode $A (leaving a cave or cellar): rebuilds the room Link returns to; in the overworld
 * RoomLayout_LayOutRoom ends in Secret_RestoreStairsOW. The next submode copies the rows from row 0.
 */
void ModeALeaveCellar_Init_Sub4_LayOutRoom(void)
{
    RoomLayout_LayOutRoom();
    CurRow = 0;
    GameSubmode++;
}

/* bank7/tile-collision.c: src/bank7/tile-collision.asm as pseudo-C.
 *
 * The play-area tile under or ahead of an object. Every object's reference point (hotspot) is
 * (ObjX, ObjY + $0B); the play area starts at Y $40, column = X / 8, row = (Y - $40) / 8. Callers compare
 * the result with RoomFirstUnwalkableTile; in the OW the tiles of Tile_WalkableTilesOW come back as $26,
 * so they pass. The result is also left in ObjCollidedTile.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define ColumnPtr       0x00        /* [00:01]: the address of the tested column */
#define TileOffset      Tmp[0x04]   /* the signed offset added to the hotspot */
#define ProbeDir        Tmp[0x0F]   /* the direction looked in; 0 = as left */

#define HotspotDY       0x0B
#define LinkStepBack    0xF8        /* -8: Link's offset up and left */
#define ObjStepBack     0xF0        /* -$10: any other object's */
#define StepDown        0x08
#define StepRight       0x10
#define LastDownHotspotY 0xDD       /* from here down: no offset */
#define LastRightX      0xF0        /* from here right: no offset */
#define FirstLeftX      0x10        /* left of here: no offset */
#define ColumnMask      0xF8        /* 8-pixel columns ... */
#define ColumnToOffset  2           /* ... (X & $F8) / 4 = the offset of the column's 2-byte address */
#define PlayAreaTopY    0x40
#define RowShift        3
#define ColumnRows      0x16        /* 22 tiles a column: the next column is $16 bytes on */
#define WalkableTilesOW 9           /* entries of Tile_WalkableTilesOW */
#define Tile_Walkable   0x26        /* what a listed OW tile comes back as */
#define WallRoomOW      0x1F        /* OW room $1F: Link walks through the wall at X $80, Y < $56 */
#define WallRoomX       0x80
#define WallRoomMaxY    0x56

/* ------------------------------------------------------------------------------------------------
 * Tile_GetUnderObj  bank 7 $EDF4                                                     asm:Tile_GetUnderObj
 * Gets the tile under an object's hotspot (ObjX, ObjY + $0B), with no look-ahead.
 *
 * Leaves ProbeDir = 0 and TileOffset = 0.
 */
u8 Tile_GetUnderObj(u8 obj_index /*X*/)
{
    ProbeDir = Dir_None;
    return Tile_GetAtObjOffset(obj_index, 0);    /* a branch always taken */
}

/* ------------------------------------------------------------------------------------------------
 * Tile_GetAheadOfObj  bank 7 $EDFA                                                 asm:Tile_GetAheadOfObj
 * Gets the tile one step ahead of an object in direction [0F].
 *
 * Up and left -8 for Link, -$10 for any other slot; down +8; right +$10. With ProbeDir 0 the up/left
 * offset goes to X, as for left.
 */
u8 Tile_GetAheadOfObj(u8 obj_index /*X*/)
{
    u8 offset = obj_index == Link_Id ? LinkStepBack : ObjStepBack;
    if (ProbeDir & (Dir_Right | Dir_Down))
        offset = (ProbeDir & Dir_Down) ? StepDown : StepRight;
    return Tile_GetAtObjOffset(obj_index, offset);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Tile_GetAtObjOffset  bank 7 $EE10                                               asm:Tile_GetAtObjOffset
 * Reads the play-area tile at an object's hotspot moved by Y pixels along the axis of [0F].
 *
 * Vertically two tiles are read (columns X / 8 and the next, same row) and the higher number kept: a
 * blocking tile in either wins; sideways one, in the hotspot's row (so a grid-aligned object is tested on
 * the band ObjY + $0B..$12 only). No offset down with the hotspot at $DD or below, right at X $F0 or more,
 * left (or 0) at X below $10. Quirk kept: the row is not range checked; a hotspot above $40 or at $F0 and
 * below reads bytes of the next column. Quirk kept: OW room $1F, Link tested vertically at X $80 with
 * Y < $56 gets $26: a wall he can walk through.
 */
u8 Tile_GetAtObjOffset(u8 obj_index /*X*/, u8 signed_pixel_offset /*Y*/)
{
    TileOffset = signed_pixel_offset;
    u8 hotspot_y = ObjY[obj_index] + HotspotDY;
    u8 test_y = hotspot_y;
    u8 test_x = ObjX[obj_index];
    u8 vertical = ProbeDir & Dir_Vertical;
    if (vertical) {
        if (!(vertical & Dir_Down) || hotspot_y < LastDownHotspotY)
            test_y = hotspot_y + TileOffset;
    } else if (ProbeDir & Dir_Right) {
        if (test_x < LastRightX)
            test_x += TileOffset;
    } else if (test_x >= FirstLeftX) {
        test_x += TileOffset;
    }

    u8 column = (test_x & ColumnMask) >> ColumnToOffset;
    SetW16(ColumnPtr, Tile_PlayAreaColumnAddrs[column] | Tile_PlayAreaColumnAddrs[column + 1] << 8);
    u8 row = (u8)(test_y - PlayAreaTopY) >> RowShift;
    ObjCollidedTile[obj_index] = MEM[(u16)(W16(ColumnPtr) + row)];
    if (vertical) {
        u8 right_tile = MEM[(u16)(W16(ColumnPtr) + (u8)(row + ColumnRows))];
        if (right_tile >= ObjCollidedTile[obj_index])
            ObjCollidedTile[obj_index] = right_tile;
    }
    if (CurLevel != Level_Overworld)
        return ObjCollidedTile[obj_index];

    u8 tile = ObjCollidedTile[obj_index];
    for (int i = WalkableTilesOW - 1; i >= 0; i--) {
        if (tile == Tile_WalkableTilesOW[i]) {
            tile = Tile_Walkable;
            break;
        }
    }
    ObjCollidedTile[obj_index] = tile;
    if (obj_index == Link_Id && RoomId == WallRoomOW && (ProbeDir & Dir_Vertical)
        && ObjX[Link_Id] == WallRoomX && ObjY[Link_Id] < WallRoomMaxY)
        ObjCollidedTile[Link_Id] = Tile_Walkable;
    return ObjCollidedTile[obj_index];
}

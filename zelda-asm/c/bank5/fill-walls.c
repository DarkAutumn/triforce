/* bank5/fill-walls.c: asm/bank5/fill-walls.asm as pseudo-C.
 *
 * The door type of one side of a dungeon room (Door_FindTypeByDirBit), and RoomLayout_FillWalls, which writes
 * the wall outline every dungeon room shares into the play area tile map: the left wall and the left halves of
 * the top and bottom walls from RoomLayout_UWWallTiles (the bottom one mirrored), then the left half of the
 * room turned by 180 degrees into the right half.
 */
#include "../zelda.h"

/* Scratch bytes of Door_FindTypeByDirBit. */
#define DoorBits        Tmp[0x00]   /* the attribute byte, shifted down to the side's type */
#define DirBit          Tmp[0x01]   /* the side under test: 1 right, 2 left, 4 down, 8 up; $10 if none */
#define WantedDirs      Tmp[0x02]   /* the caller's direction bits */
#define ReverseDirIndex Tmp[0x03]   /* 3 right, 2 left, 1 down, 0 up; $FF if none */

/* Door types. */
#define DoorTypeMask        0x07
#define NoDoorType          8       /* no side matched: Room_CalcNext's ninth entry */
#define FirstWestEastIndex  2       /* indexes 3 and 2 read LevelBlockAttrsB */
#define HighTypeShift       3       /* left and up: bits 7-5; right and down: bits 4-2 */
#define TypeShift           2

/* Scratch bytes of RoomLayout_FillWalls. */
#define ListPtr         0x00        /* [00:01]: the next byte of RoomLayout_UWWallTiles */
#define TopPtr          0x02        /* [02:03]: pass 1, the top copy, going down; pass 2, the source */
#define BottomPtr       0x04        /* [04:05]: pass 1, the bottom copy, going up; pass 2, the destination */
#define TilesLeft       Tmp[0x06]   /* tiles left in a left-wall column */

/* The play area tile map: 32 columns of $16 tiles, column after column. */
#define TileMapAddr         ((u16)(PlayAreaTiles - MEM))
#define TopStart            0x17    /* column 1, row 1 */
#define BottomStart         0x2A    /* column 1, row 20 */
#define LeftWallTiles       10      /* rows 1-10, and 20-11 for the bottom copy */
#define NextColumnTop       0x0D    /* from row 10 to row 1 of the next column */
#define NextColumnBottom    0x1F    /* from row 11 to row 20 of the next column */
#define NextTopColumnTop    0x13    /* a 3-tile top-wall column: from row 4 to row 1 of the next column */
#define NextTopColumnBottom 0x19    /*   and from row 17 to row 20 */
#define OneRow              1
#define WallTilesSize       0x4E    /* 78 bytes; the end is found by its low byte */
#define RotateDest          0x2BF   /* column 31, row 21: the last byte of the map */
#define RotateEnd           0x160   /* column 16, row 0 */

/* Wall tiles. */
#define EndOfTopColumn      0x00    /* list byte: end of a 3-tile top-wall column */
#define TopEdgeLine         0xDC    /* the top wall's horizontal edge line; $DD the bottom one's */
#define BottomEdgeLine      0xDD
#define LeftEdgeLine        0xDE    /* the left wall's vertical edge line; $DF the right one's */
#define FirstUnrotatedTile  0xE0    /* corners, wall interior $F5, brick $F6: the same turned */
#define FirstUnflippedTile  0xE2    /* the same flipped top to bottom */

/* ------------------------------------------------------------------------------------------------
 * Door_FindTypeByDirBit  bank 5 $A3F6                                           asm:Door_FindTypeByDirBit
 * Looks up the door type (0-7) of the side of the current dungeon room selected by a direction bit.
 *
 * WantedDirs = direction bits (1 right, 2 left, 4 down, 8 up). Returns 0 open, 1 wall, 2 and 3 false wall,
 * 4 bombable wall, 5 and 6 key door, 7 shutter; 8 when WantedDirs has none of bits 0-3. Leaves DirBit = the
 * bit that matched ($10 if none) and ReverseDirIndex = 3 right, 2 left, 1 down, 0 up ($FF if none). The
 * sides are tested right, left, down, up: the first match wins. The type is the level data's
 * (LevelBlockAttrsA bits 7-5 N, 4-2 S; LevelBlockAttrsB bits 7-5 W, 4-2 E): it does not say whether the
 * door is open.
 */
u8 Door_FindTypeByDirBit(void)
{
    DirBit = Dir_Right;
    ReverseDirIndex = 3;
    do {
        u8 attrs = LevelBlockAttrsA[RoomId];            /* N and S */
        if (ReverseDirIndex >= FirstWestEastIndex)
            attrs = LevelBlockAttrsB[RoomId];           /* W and E */
        DoorBits = attrs;
        if (!(ReverseDirIndex & 1))
            DoorBits >>= HighTypeShift;                 /* left, up: bits 7-5 */
        DoorBits >>= TypeShift;                         /* the bits above 2 are masked off at the end */

        if (WantedDirs & DirBit)
            return DoorBits & DoorTypeMask;
        DirBit <<= 1;
    } while ((s8)--ReverseDirIndex >= 0);
    return NoDoorType;
}

/* Pass 1, one step: the top pointer moves on by top_step; bottom_step 1 moves the bottom pointer up a row, any
 * other value adds it (asm: RoomLayout_FillWalls_MovePtrs to the branch to RoomLayout_FillWalls_DecBottomPtr). */
static void MovePointers(u8 top_step, u8 bottom_step)
{
    Math_AddToInt16At2(top_step);
    if (bottom_step == OneRow)
        Math_Sub1FromInt16At4();
    else
        Math_AddToInt16At4(bottom_step);
}

/* Pass 1: the next list byte; false after the last one (only the low byte of the address is compared). */
static bool NextListByte(void)
{
    return Math_Add1ToInt16At0() != (u8)(RoomLayout_UWWallTiles - MEM + WallTilesSize);
}

/* Pass 2: copies columns 0-15 to columns 31-16 turned by 180 degrees, (c, r) to (31 - c, 21 - r), each
 * tile changed to its turned form (asm: RoomLayout_FillWalls_NextTile after the end of the list). */
static void RotateLeftHalf(u8 offset)
{
    SetW16(TopPtr, TileMapAddr);
    SetW16(BottomPtr, TileMapAddr + RotateDest);
    do {
        u8 tile = MEM[(u16)(W16(TopPtr) + offset)];
        u16 dest = (u16)(W16(BottomPtr) + offset);
        if (tile == BottomEdgeLine)
            tile = TopEdgeLine;
        else if (tile < FirstUnrotatedTile)
            tile += tile >= TopEdgeLine ? 1 : 2;        /* $DC -> $DD, $DE -> $DF; a shape T -> T+2 */
        MEM[dest] = tile;                               /* corners and from $E0: the same turned */
        Math_Sub1FromInt16At4();
        Math_Add1ToInt16At2();
    } while (W16(TopPtr) != TileMapAddr + RotateEnd);
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_FillWalls_EndTopWallColumn  bank 5 $A434           asm:RoomLayout_FillWalls_EndTopWallColumn
 * RoomLayout_FillWalls, part: a $00 in RoomLayout_UWWallTiles ends a 3-tile top-wall column; steps both
 * pointers on.
 *
 * The top pointer is at row 4, the bottom one at row 17: both go to the next column's row 1 and row 20. The
 * tile counter is refilled too ($13), so it cannot run out in a 3-tile column.
 */
void RoomLayout_FillWalls_EndTopWallColumn(u8 offset /*Y*/)
{
    TilesLeft = NextTopColumnTop;
    RoomLayout_FillWalls_MovePtrs(NextTopColumnTop, NextTopColumnBottom, offset);
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_FillWalls_DecBottomPtr  bank 5 $A43C                   asm:RoomLayout_FillWalls_DecBottomPtr
 * RoomLayout_FillWalls, part: moves the bottom pointer up one row after a tile pair.
 */
void RoomLayout_FillWalls_DecBottomPtr(u8 offset /*Y*/)
{
    Math_Sub1FromInt16At4();
    RoomLayout_FillWalls_NextTile(offset);
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_FillWalls  bank 5 $A442                                             asm:RoomLayout_FillWalls
 * Writes the wall outline shared by all dungeon rooms into the play area tile map.
 *
 * The map is already filled with brick $F6 (RoomLayout_LayOutRoom). Writes columns 1-3 and 28-30 (rows 1-20)
 * and rows 1-3 and 18-20 (columns 4-27), without doors; the floor and the outer ring stay brick. Pass 1 walks
 * RoomLayout_UWWallTiles with a top pointer going down from row 1 and a bottom pointer going up from row 20,
 * writing each tile at both, the bottom copy flipped: columns 1-15. Pass 2 turns the left half into the right.
 */
void RoomLayout_FillWalls(void)
{
    SetW16(ListPtr, (u16)(RoomLayout_UWWallTiles - MEM));
    SetW16(TopPtr, TileMapAddr + TopStart);
    SetW16(BottomPtr, TileMapAddr + BottomStart);
    TilesLeft = LeftWallTiles;
    RoomLayout_FillWalls_LoopTile(0);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_FillWalls_LoopTile  bank 5 $A460                           asm:RoomLayout_FillWalls_LoopTile
 * RoomLayout_FillWalls pass 1 loop: writes one tile of RoomLayout_UWWallTiles at the top pointer and at the
 * bottom pointer.
 *
 * The bottom copy is flipped top to bottom: the next tile number ($E0 -> $E1, $DC -> $DD, $C4 -> $C5), but
 * for the left edge line $DE and the tiles from $E2, which look the same flipped. After ten tiles of a
 * left-wall column both pointers go on to the next column. After the list, pass 2.
 */
void RoomLayout_FillWalls_LoopTile(u8 offset /*Y*/)
{
    do {
        u8 tile = MEM[(u16)(W16(ListPtr) + offset)];
        if (tile == EndOfTopColumn) {
            TilesLeft = NextTopColumnTop;               /* asm: RoomLayout_FillWalls_EndTopWallColumn */
            MovePointers(NextTopColumnTop, NextTopColumnBottom);
            continue;
        }
        MEM[(u16)(W16(TopPtr) + offset)] = tile;
        MEM[(u16)(W16(BottomPtr) + offset)] = tile;
        if (tile != LeftEdgeLine && tile < FirstUnflippedTile)
            MEM[(u16)(W16(BottomPtr) + offset)] = tile + 1;

        if (--TilesLeft != 0) {
            MovePointers(OneRow, OneRow);
            continue;
        }
        /* The tenth tile: the top pointer is at row 10, the bottom one at row 11. */
        TilesLeft = LeftWallTiles;
        MovePointers(NextColumnTop, NextColumnBottom);
    } while (NextListByte());
    RotateLeftHalf(offset);
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_FillWalls_MovePtrs  bank 5 $A484                           asm:RoomLayout_FillWalls_MovePtrs
 * RoomLayout_FillWalls, part: adds A to the top pointer; X = 1 moves the bottom pointer up a row, else adds X.
 */
void RoomLayout_FillWalls_MovePtrs(u8 top_step /*A*/, u8 bottom_step /*X*/, u8 offset /*Y*/)
{
    MovePointers(top_step, bottom_step);
    RoomLayout_FillWalls_NextTile(offset);
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_FillWalls_NextTile  bank 5 $A48E                           asm:RoomLayout_FillWalls_NextTile
 * RoomLayout_FillWalls, part: advances the list pointer; after the last list byte, falls into pass 2
 * (rotation).
 */
void RoomLayout_FillWalls_NextTile(u8 offset /*Y*/)
{
    if (NextListByte())
        RoomLayout_FillWalls_LoopTile(offset);
    else
        RotateLeftHalf(offset);
}

/* bank5/lay-out-doors.c: src/bank5/lay-out-doors.asm as pseudo-C.
 *
 * Drawing the four doors of a dungeon room into the play area tile map (PlayAreaTiles, $6530, 22 bytes a
 * column) by door type and open state. The face drawn: an open doorway for type 0; nothing for a wall or
 * false wall (the plain wall stays); a bombable wall is plain-wall tiles, or the hole when open; a locked
 * door or shutter, or an open doorway when open ("open" = its bit in CurOpenedDoors). Each door is drawn
 * in two halves, and the type is looked at again for each half. The door tables are indexed by door
 * direction index (DoorIndex_Right .. DoorIndex_Up).
 */
#include "../zelda.h"

/* Scratch bytes. */
#define TileMapPtr      0x00        /* [00:01]: where the next door tile goes in the tile map */
#define FacePtr         0x02        /* [02:03]: the next tile of the face */
#define FindDoorDir     Tmp[0x02]   /* before that: Door_FindTypeByDirBit's argument, this side's bit */
#define ColumnsLeft     Tmp[0x05]
#define DoorHalf        Tmp[0x06]   /* 1: the first half (top of an E or W door, left of an S or N one); 0: the second */
#define DoorIndex       Tmp[0x0B]   /* the side being drawn */

#define FaceTileCount   0x0C        /* tiles in one face */
#define HalfFaceTileCount 6         /* tiles in one half of a face */
#define FirstHalf       1

/* ------------------------------------------------------------------------------------------------
 * Door_LayOut  bank 5 $A4F6                                                           asm:Door_LayOut
 * Draws the four doors of the dungeon room RoomId into the play area tile map, open or closed.
 *
 * Also: removes from CurOpenedDoors the sides that are not true doors (types 0-3); sets the saved door
 * flag of every locked door and bombable wall drawn open (never a shutter's); rebuilds OpenDoorwayMask.
 * Only the tile map is written, nothing goes to the screen. Called when a dungeon room is laid out, by
 * Door_LayOutWithPrevOpened, and at the end of every door command.
 */
void Door_LayOut(void)
{
    Door_LayOut_LoopDoors(DoorIndex_Up);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Door_LayOut_LoopDoors  bank 5 $A4F8                                       asm:Door_LayOut_LoopDoors
 * Door_LayOut loop over the four sides: X = direction index, 3 (up) down to 0 (right).
 */
void Door_LayOut_LoopDoors(u8 door_index /*X*/)
{
    DoorHalf = FirstHalf;
    Door_LayOut_LoopHalves(door_index);     /* falls in */
}

/* One half of one door: asm:Door_LayOut_LoopHalves up to @NextLoopDoorHalf. */
static void LayOutDoorHalf(u8 door_index)
{
    DoorIndex = door_index;
    FindDoorDir = Door_DirBits[door_index];
    u8 type = Door_FindTypeByDirBit();

    /* The provisional face, closed. */
    u8 face;
    if (type >= DoorType_Locked) {
        face = type;
    } else if (type == DoorType_Bombable) {
        face = DoorPF_Bombable;
    } else {
        /* Open doorways and walls do not open or close: not in CurOpenedDoors. */
        CurOpenedDoors &= ~FindDoorDir;
        face = type >= DoorType_Wall ? type : DoorPF_Open;
    }

    /* Open (only types 4-7 can be now): a locked door or bombable wall gets its saved door flag set. */
    if ((CurOpenedDoors & FindDoorDir) == FindDoorDir) {
        if (face == DoorType_Shutter) {
            face = DoorPF_Open;
        } else {
            RoomFlags_SetDoorOpened(door_index);
            face = face == DoorPF_Bombable ? DoorPF_Hole : DoorPF_Open;
        }
    }

    /* First half only: this side's bit into OpenDoorwayMask (sides up to right: they end up as direction
     * bits). */
    if (DoorHalf != 0)
        Door_ShiftOpenDoorwayMask(Door_FindTypeByDirBit(), DoorIndex);

    if (face < DoorPF_Open)
        return;             /* a wall or false wall: draw nothing */
    u8 face_index = face - DoorPF_FaceBase;
    if (face_index >= DoorFace_Shutter)
        face_index--;
    u8 index = Door_FetchFaceTilesAndPlayAreaAddrs(door_index, face_index);

    if (DoorHalf == 0) {
        Math_AddToInt16At0(Door_SecondHalfOffsets[index]);  /* 2 rows down (E, W) or 2 columns right (S, N) */
        Math_AddToInt16At2(HalfFaceTileCount);
    }

    /* 3 columns of 2 tiles (E, W) or 2 columns of 3 (S, N), each column top to bottom. */
    ColumnsLeft = Door_HalfColumnCounts[index];
    do {
        u8 rows_left = Door_HalfRowCountsMinusOne[door_index];
        do {
            MEM[W16(TileMapPtr)] = MEM[W16(FacePtr)];
            Math_Add1ToInt16At2();
            Math_AddToInt16At0(Door_NextTileOffsets[rows_left]);   /* the next row, or the next column's top */
            /* After a column of an E or W door (2 rows) $14 is one short of the next column's top. */
            if (rows_left == 0 && door_index < DoorIndex_Down)
                Math_Add1ToInt16At0();
            rows_left--;
        } while ((s8)rows_left >= 0);
    } while (--ColumnsLeft != 0);
}

/* ------------------------------------------------------------------------------------------------
 * Door_LayOut_LoopHalves  bank 5 $A4FC                                     asm:Door_LayOut_LoopHalves
 * Door_LayOut loop over the two halves of one door: X = direction index, [06] = 1 then 0.
 */
void Door_LayOut_LoopHalves(u8 door_index /*X*/)
{
    for (;;) {
        LayOutDoorHalf(door_index);
        DoorHalf--;
        if ((s8)DoorHalf >= 0)
            continue;                       /* the second half */
        door_index--;
        if ((s8)door_index < 0)
            return;                         /* a branch to Door_Return */
        DoorHalf = FirstHalf;               /* asm: JMP Door_LayOut_LoopDoors */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Door_FetchFaceTilesAndPlayAreaAddrs  bank 5 $A5B4           asm:Door_FetchFaceTilesAndPlayAreaAddrs
 * Points [02:03] at one door face's 12 tiles and [00:01] at the door's place in the tile map.
 *
 * face_index = 1-5. Quirk kept: 0 is not handled, the loop adds $0C 255 times. Hands back X = the
 * direction index.
 */
u8 Door_FetchFaceTilesAndPlayAreaAddrs(u8 direction_index /*A*/, u8 face_index /*Y*/)  /* returns X */
{
    SetW16(FacePtr, Door_FaceTilesAddrsLo[direction_index] | Door_FaceTilesAddrsHi[direction_index] << 8);
    SetW16(TileMapPtr, Door_PlayAreaAddrsLo[direction_index] | Door_PlayAreaAddrsHi[direction_index] << 8);
    while (--face_index != 0)
        Math_AddToInt16At2(FaceTileCount);
    return direction_index;
}

/* ------------------------------------------------------------------------------------------------
 * Door_Return  bank 5 $A5D4                                                           asm:Door_Return
 * Shared RTS of Door_LayOut, Door_FetchFaceTilesAndPlayAreaAddrs and Door_Update.
 */
void Door_Return(void)
{
}

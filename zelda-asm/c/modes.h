/* modes.h: game modes (GameMode, the index of the Mode_Init and Mode_Update jump tables) and levels (CurLevel). */
#ifndef ZELDA_MODES_H
#define ZELDA_MODES_H

#define Mode_Demo            0x00    /* title and story */
#define Mode_FileMenu        0x01
#define Mode_LoadLevel       0x02
#define Mode_Unfurl          0x03    /* the screen opening on a level */
#define Mode_EnterRoom       0x04
#define Mode_Play            0x05
#define Mode_LeaveRoom       0x06
#define Mode_Scroll          0x07    /* scrolling to the next room */
#define Mode_ContinueMenu    0x08
#define Mode_Cellar          0x09
#define Mode_LeaveCellar     0x0A
#define Mode_Cave            0x0B
#define Mode_ShortcutStairs  0x0C    /* the overworld's warp caves */
#define Mode_Save            0x0D
#define Mode_Register        0x0E
#define Mode_Eliminate       0x0F
#define Mode_Stairs          0x10
#define Mode_Death           0x11
#define Mode_EndLevel        0x12
#define Mode_WinGame         0x13

#define Level_Overworld      0x00    /* CurLevel: 0 = overworld (and its caves), 1-9 = dungeon level */

/* RoomId: $00-$7F, the high nibble the map row, the low nibble the column (16 rooms a row). */
#define RoomId_RowShift      4
#define RoomId_ColumnMask    0x0F

#endif

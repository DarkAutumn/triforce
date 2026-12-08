/* bank5/mode7-scroll-update.c: asm/bank5/mode7-scroll-update.asm as pseudo-C.
 *
 * The update steps of mode 7 (scrolling to the next room): set up the scroll start, scroll one step a frame
 * while the new room's tiles are copied into NT 0, send its attributes, and hand over to mode 4. Order:
 * scrolling up 0, 1, 2, 3, 4, 6 (7); other directions 0, 2, 3, 4, 5, 6 (7). RoomId already holds the new
 * room. The sprite-0 split is on throughout, so controller input is not read during the scroll.
 */
#include "../zelda.h"

/* Mode 7 update steps (GameSubmode). */
#define ScrollUpdate_Start        0   /* scroll start values by direction */
#define ScrollUpdate_AttrsUp      1   /* up only: the attributes' bottom half */
#define ScrollUpdate_Phase        2   /* the vertical scroll's frame phase */
#define ScrollUpdate_Scroll       3   /* scroll, copying rows or columns */
#define ScrollUpdate_AttrsTop     4   /* skipped when going up */
#define ScrollUpdate_AttrsBottom  5
#define ScrollUpdate_DarkTest     6
#define ScrollUpdate_End          7

/* Scroll start. */
#define NT0PlayAreaTopHi    0x21    /* $2100: scrolling down starts at NT 0's play area (the room left) */
#define NT2TopHi            0x28    /* $2800: scrolling up starts at NT 2's top (the room left) */
#define RowBeforeFirstDown  0xFF    /* Mode7Scroll_ScrollWorld steps CurRow before each copy: 0 first */
#define RowBeforeFirstUp    0x16    /*   $15 first */
/* CurColumn passes 1..$20 (the columns copied) during the last 32 frames of a horizontal scroll. */
#define RightStartColumnUW  0xA0    /* counting up through 0 to $20 */
#define RightStartColumnOW  0xE0
#define LeftStartColumnUW   0x81    /* counting down to 1 */
#define LeftStartColumnOW   0x41

/* Attribute records: PPU address low byte, and the last offset of the half in PlayAreaAttrs. */
#define NT0AttrsTop         0xD0    /* $23D0 */
#define AttrsTopHalfLast    0x17
#define AttrsBottomHalfLast 0x2F
#define AttrsHalfBytes      0x18
#define NT0AttrsHi          0x23

/* Vertical step phase, as Mode7Scroll_ScrollWorld masks FrameCounter. */
#define UWStepPhaseMask     0x03
#define OWStepPhaseMask     0x01

/* Rows and columns copied. */
#define NoRow               0xFF
#define PlayAreaRowCount    0x16
#define LastColumn          0x20

/* The end. */
#define EnterRoom_SendRows  1       /* mode 4's init step that sends the play area rows */

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_UpdateSubmodeAndDrawLink  bank 5 $841E         asm:Mode7Scroll_UpdateSubmodeAndDrawLink
 * Mode 7 update entry: runs the current scroll submode, then draws Link (overworld only).
 */
void Mode7Scroll_UpdateSubmodeAndDrawLink(void)
{
    Mode7Scroll_UpdateSubmode();
    Link_EndMoveAndAnimateBetweenRooms();    /* returns at once in a dungeon */
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_UpdateSubmode  bank 5 $8424                               asm:Mode7Scroll_UpdateSubmode
 * Dispatches to the mode 7 update routine for GameSubmode (0-7).
 */
void Mode7Scroll_UpdateSubmode(void)
{
    switch (TableJump(GameSubmode, Mode7Scroll_UpdateSubmode_JumpTable)) {
    case ScrollUpdate_Start:       Mode7Scroll_Update_Sub0(); break;
    case ScrollUpdate_AttrsUp:     Mode7Scroll_Update_Sub1(); break;
    case ScrollUpdate_Phase:       Mode7Scroll_Update_Sub2(); break;
    case ScrollUpdate_Scroll:      Mode7Scroll_Update_Sub3(); break;
    case ScrollUpdate_AttrsTop:    Mode7Scroll_Update_Sub4(); break;
    case ScrollUpdate_AttrsBottom: Mode7Scroll_Update_Sub4And5_TransferAttrs(); break;
    case ScrollUpdate_DarkTest:    Mode7Scroll_Update_Sub6(); break;
    case ScrollUpdate_End:         Mode7Scroll_Update_Sub7(); break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update_Sub0  bank 5 $8439                                   asm:Mode7Scroll_Update_Sub0
 * Submode 0: sets the scroll start position and first row or column for Link's direction.
 *
 * Down, left, right: on to submode 2. Up: the attributes' top half is cued at once (submode 1's code)
 * and the submode becomes 1.
 */
void Mode7Scroll_Update_Sub0(void)
{
    VScrollAddrLo = 0;
    CurHScroll = 0;
    if (ObjDir[Link_Id] & Dir_Up) {
        Mode7Scroll_Update_Sub0_Up();
        return;
    }
    if ((ObjDir[Link_Id] & Dir_Down) == 0) {
        Mode7Scroll_Update_Sub0_Horizontal(Dir_Down);
        return;
    }
    VScrollAddrHi = NT0PlayAreaTopHi;
    CurRow = RowBeforeFirstDown;
    Mode7Scroll_Inc2Submodes();     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Inc2Submodes  bank 5 $8452                                 asm:Mode7Scroll_Inc2Submodes
 * Advances GameSubmode by 2 (0 -> 2 here; 4 -> 6 from Mode7Scroll_Update_Sub4).
 */
void Mode7Scroll_Inc2Submodes(void)
{
    GameSubmode++;
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update_Sub0_Horizontal  bank 5 $8457             asm:Mode7Scroll_Update_Sub0_Horizontal
 * Submode 0, left or right: chooses the first CurColumn value, then goes to submode 2.
 *
 * down_bit = Dir_Down; shifted right it is Dir_Left. The scroll takes 64 frames in the OW and 128 in a
 * dungeon, one column a frame; the start makes the last 32 frames copy columns 1..$20 (right) or $20..1.
 */
void Mode7Scroll_Update_Sub0_Horizontal(u8 down_bit /*A*/)
{
    u8 column = CurLevel != Level_Overworld ? RightStartColumnUW : RightStartColumnOW;
    if (ObjDir[Link_Id] & (down_bit >> 1))
        column = CurLevel != Level_Overworld ? LeftStartColumnUW : LeftStartColumnOW;
    CurColumn = column;
    Mode7Scroll_Inc2Submodes();
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update_Sub0_Up  bank 5 $8471                             asm:Mode7Scroll_Update_Sub0_Up
 * Submode 0, up: sets the scroll start, fills the new room's attributes, falls into submode 1's code.
 */
void Mode7Scroll_Update_Sub0_Up(void)
{
    VScrollAddrHi = NT2TopHi;
    CurRow = RowBeforeFirstUp;
    Room_FillPlayAreaAttrs(RoomId);     /* RoomId is the new room already */
    Mode7Scroll_Update_Sub1();          /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update_Sub1  bank 5 $847E                                   asm:Mode7Scroll_Update_Sub1
 * Submode 1 (up only): cues half of the new room's attributes for NT 0 and advances the submode.
 *
 * Reached twice going up: from submode 0 (top half, $23D0) and on the next frame (bottom half, $23E8).
 */
void Mode7Scroll_Update_Sub1(void)
{
    u8 attrs_last;
    u8 addr_lo = Transfer_ChoosePlayAreaAttrsHalfBySubmode(&attrs_last);
    Transfer_CuePlayAreaAttrsHalfNT0AndAdvanceSubmode(addr_lo, attrs_last);
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_ChoosePlayAreaAttrsHalfBySubmode  bank 5 $8484   asm:Transfer_ChoosePlayAreaAttrsHalfBySubmode
 * Picks the top half of the play-area attributes in submode 0, the bottom half in any other submode.
 *
 * Returns the PPU address's low byte ($D0, $E8); *attrs_last = the half's last offset ($17, $2F). Also
 * used by the death mode.
 */
u8 Transfer_ChoosePlayAreaAttrsHalfBySubmode(u8 *attrs_last /*Y*/)
{
    *attrs_last = AttrsTopHalfLast;
    if (GameSubmode == ScrollUpdate_Start)
        return NT0AttrsTop;
    return Transfer_GetPlayAreaAttrsBottomHalf(NT0AttrsTop, attrs_last);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_GetPlayAreaAttrsBottomHalf  bank 5 $848C           asm:Transfer_GetPlayAreaAttrsBottomHalf
 * Turns a top-half attribute request into the bottom-half one.
 */
u8 Transfer_GetPlayAreaAttrsBottomHalf(u8 addr_lo /*A*/, u8 *attrs_last /*Y*/)
{
    *attrs_last = AttrsBottomHalfLast;
    return addr_lo + AttrsHalfBytes;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update_Sub2  bank 5 $8492                                   asm:Mode7Scroll_Update_Sub2
 * Submode 2: sets VScrollStartFrame so that a vertical scroll moves its first row on the next frame.
 */
void Mode7Scroll_Update_Sub2(void)
{
    GameSubmode++;
    u8 phase = (FrameCounter + 1) & UWStepPhaseMask;    /* the counter as the next frame sees it */
    if (CurLevel == Level_Overworld)
        phase &= OWStepPhaseMask;
    VScrollStartFrame = phase;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update_Sub3  bank 5 $84A4                                   asm:Mode7Scroll_Update_Sub3
 * Submode 3: scrolls one step and copies the row or column that came into view to the transfer buffer.
 *
 * On the frame the scroll ends, no current or previous row and no column are left.
 */
void Mode7Scroll_Update_Sub3(void)
{
    Mode7Scroll_ScrollWorld();
    Transfer_CopyColumnOrRowToTileBuf();
    if (GameSubmode == ScrollUpdate_Scroll)
        return;
    CurRow = NoRow;
    PrevRow = NoRow;
    CurColumn = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update_Sub6  bank 5 $84BA                                   asm:Mode7Scroll_Update_Sub6
 * Submode 6: if the room just entered is a dark dungeon room, sets CurRow = 0 and goes to submode 7.
 *
 * Otherwise straight into submode 7 this frame. CurRow = 0 makes mode 4 send the whole play area again,
 * a row a frame.
 */
void Mode7Scroll_Update_Sub6(void)
{
    if (CurLevel == Level_Overworld || !Room_IsDark_Bank5(RoomId)) {
        Mode7Scroll_Update_Sub7();
        return;
    }
    CurRow = 0;
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update_Sub7  bank 5 $84CC                                   asm:Mode7Scroll_Update_Sub7
 * Submode 7: ends the scroll and switches to mode 4 (enter room), init submode 1.
 *
 * The sprite-0 split goes off; Mode7Scroll_Update (bank 7) then sets the mirroring back.
 */
void Mode7Scroll_Update_Sub7(void)
{
    GameSubmode = EnterRoom_SendRows;
    IsUpdatingMode = 0;                 /* run the next mode's init */
    UnusedScrollEndByte = 0;
    NextRoomDir = Dir_None;
    IsSprite0CheckActive = 0;
    GameMode = Mode_EnterRoom;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update_Sub4  bank 5 $84DF                                   asm:Mode7Scroll_Update_Sub4
 * Submode 4: cues the top half of the new room's attributes for NT 0, unless scrolling up.
 */
void Mode7Scroll_Update_Sub4(void)
{
    if (ObjDir[Link_Id] & Dir_Up)
        Mode7Scroll_Inc2Submodes();     /* both halves went in submodes 0 and 1: on to 6 */
    else
        Mode7Scroll_Update_Sub4And5_TransferAttrs();
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update_Sub4And5_TransferAttrs  bank 5 $84E8     asm:Mode7Scroll_Update_Sub4And5_TransferAttrs
 * Submodes 4 and 5: cue the top half (submode 4) or bottom half (5) of the new room's attributes.
 *
 * Submode 5 of a horizontal scroll bases the split on NT 0 again.
 */
void Mode7Scroll_Update_Sub4And5_TransferAttrs(void)
{
    u8 addr_lo = NT0AttrsTop;
    u8 attrs_last = AttrsTopHalfLast;
    if (GameSubmode != ScrollUpdate_AttrsTop) {
        if (ObjDir[Link_Id] < Dir_Down)
            OddBaseNameTableOverride = 0;
        addr_lo = Transfer_GetPlayAreaAttrsBottomHalf(addr_lo, &attrs_last);
    }
    Transfer_CuePlayAreaAttrsHalfNT0AndAdvanceSubmode(addr_lo, attrs_last);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_CuePlayAreaAttrsHalfNT0AndAdvanceSubmode  bank 5 $8501
 *                                                  asm:Transfer_CuePlayAreaAttrsHalfNT0AndAdvanceSubmode
 * Cues a half of PlayAreaAttrs for transfer to NT 0's attribute table ($23xx); advances GameSubmode.
 */
void Transfer_CuePlayAreaAttrsHalfNT0AndAdvanceSubmode(u8 addr_lo /*A*/, u8 attrs_last /*Y*/)
{
    Transfer_CuePlayAreaAttrsHalfAndAdvanceSubmode(addr_lo, NT0AttrsHi, attrs_last);
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_CopyColumnOrRowToTileBuf  bank 5 $8506               asm:Transfer_CopyColumnOrRowToTileBuf
 * Copies the current tile row, or else the current tile column, of the new room to the transfer buffer.
 *
 * A row when CurRow < $16 and not copied already (a vertical scroll stays on a row 2 or 4 frames);
 * otherwise a column when 1 <= CurColumn <= $20.
 */
void Transfer_CopyColumnOrRowToTileBuf(void)
{
    if (CurRow < PlayAreaRowCount) {
        if (CurRow == PrevRow)
            return;
        PrevRow = CurRow;
        Transfer_CopyRowToTileBuf();
        return;
    }
    if (CurColumn == 0 || CurColumn > LastColumn)
        return;
    Transfer_CopyColumnToTileBuf();
}

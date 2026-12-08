/* bank5/scroll-world.c: src/bank5/scroll-world.asm as pseudo-C.
 *
 * One step of the scroll between rooms (mode 7), in the direction Link faces. Vertical: one tile row (8
 * pixels) on the frames whose FrameCounter phase is VScrollStartFrame, every 2nd frame in the OW, every 4th
 * in a dungeon; down takes 22 steps ($2100 to $23C0), up 23 (22 rows and the step that finds $20E0).
 * Horizontal: 4 pixels a frame in the OW, 2 in a dungeon. Link is carried with the picture; CurRow or
 * CurColumn is stepped for the caller to copy. GameSubmode + 1 when the next room is fully shown.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define ScrollSpeed     Tmp[0x00]   /* pixels a frame, horizontal */
#define FirstLeftScroll Tmp[0x01]   /* CurHScroll after the first step left: from there it is in NT 1 */

/* Vertical steps: the FrameCounter phase. */
#define UWStepPhaseMask 0x03        /* every 4th frame */
#define OWStepPhaseMask 0x01        /* every 2nd frame */

/* The vertical scroll address (VScrollAddrHi, VScrollAddrLo): PPU name table addresses. */
#define RowBytes        0x20        /* one tile row */
#define AboveTopRow     0x20E0      /* one row above the play area's top ($2100) in NT 0: done going up */
#define NT2AboveTop     0x27E0      /* one row above NT 2's top: on to NT 0's last row */
#define NT0LastRow      0x23A0
#define BelowLastRow    0x23C0      /* one row below NT 0's last row: on to NT 2, done going down */
#define NT2TopHi        0x28        /* $2800, the top of NT 2, where the next room was drawn */

/* Link carried with the picture, as far as these. */
#define CarryDownMaxY   0xDD        /* scrolling up he moves down while Y < this */
#define CarryUpMinY     0x3E        /* scrolling down he moves up while Y >= this */
#define CarryRightMaxX  0xF0
#define CarryLeftMinX   0x01
#define TileRowPixels   8

/* Horizontal speeds. */
#define UWScrollSpeed   2
#define UWFirstLeft     0xFE
#define OWFirstLeft     0xFC

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_ScrollWorld  bank 5 $81DD                                   asm:Mode7Scroll_ScrollWorld
 * Advances the room scroll by one step in the direction Link faces (mode 7 update, submode 3).
 */
void Mode7Scroll_ScrollWorld(void)
{
    u8 phase = FrameCounter & UWStepPhaseMask;
    if (CurLevel == Level_Overworld)
        phase &= OWStepPhaseMask;
    if (phase != VScrollStartFrame) {
        Mode7Scroll_ScrollWorldH();     /* not a vertical step frame: only a horizontal scroll moves */
        return;
    }
    if ((ObjDir[Link_Id] & Dir_Up) == 0) {
        Mode7Scroll_ScrollWorldDownOrH(Dir_Up);
        return;
    }

    /* Up one row. It starts from the top of NT 2 ($2800). */
    CurRow--;
    if (ObjY[Link_Id] < CarryDownMaxY)
        ObjY[Link_Id] += TileRowPixels;
    u16 addr = (u16)(VScrollAddrHi << 8 | VScrollAddrLo) - RowBytes;
    VScrollAddrLo = (u8)addr;
    VScrollAddrHi = addr >> 8;
    if (addr == NT2AboveTop) {
        /* Rolled from NT 2's top past NT 0's end: NT 0's true last row. */
        VScrollAddrHi = NT0LastRow >> 8;
        VScrollAddrLo = (u8)NT0LastRow;
    } else if (addr == AboveTopRow) {
        /* One row above the play area: back at $2100, and done. */
        VScrollAddrHi++;
        Mode7Scroll_ResetVScrollLo();
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_ResetVScrollLo  bank 5 $8221                             asm:Mode7Scroll_ResetVScrollLo
 * Clears VScrollAddrLo, then ends the scroll submode (shared by the up and down scrolls).
 */
void Mode7Scroll_ResetVScrollLo(void)
{
    VScrollAddrLo = 0;
    Mode7Scroll_ScrollWorld_IncSubmode();   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_ScrollWorld_IncSubmode  bank 5 $8225             asm:Mode7Scroll_ScrollWorld_IncSubmode
 * Advances GameSubmode: the scroll is complete (vertical or horizontal).
 */
void Mode7Scroll_ScrollWorld_IncSubmode(void)
{
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_ScrollWorldDownOrH  bank 5 $8228                     asm:Mode7Scroll_ScrollWorldDownOrH
 * Vertical step frame, Link not facing up: scrolls down one row if he faces down, else horizontally.
 *
 * up_bit = Dir_Up; shifted right it is Dir_Down.
 */
void Mode7Scroll_ScrollWorldDownOrH(u8 up_bit /*A*/)
{
    if ((ObjDir[Link_Id] & (up_bit >> 1)) == 0) {
        Mode7Scroll_ScrollWorldH();
        return;
    }

    CurRow++;
    if (ObjY[Link_Id] >= CarryUpMinY)
        ObjY[Link_Id] -= TileRowPixels;
    u16 addr = (u16)(VScrollAddrHi << 8 | VScrollAddrLo) + RowBytes;
    VScrollAddrLo = (u8)addr;
    VScrollAddrHi = addr >> 8;
    if (addr != BelowLastRow)
        return;             /* a branch to Mode7Scroll_ScrollWorld_Return */
    /* Past NT 0's last row: on to NT 2's top, where the next room was drawn, and done. */
    VScrollAddrHi = NT2TopHi;
    Mode7Scroll_ResetVScrollLo();
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_ScrollWorldH  bank 5 $8255                                 asm:Mode7Scroll_ScrollWorldH
 * Horizontal part of the scroll step: scrolls left if Link faces left, else tries right.
 *
 * A room is 256 pixels: 64 frames in the OW, 128 in a dungeon.
 */
void Mode7Scroll_ScrollWorldH(void)
{
    ScrollSpeed = UWScrollSpeed;
    FirstLeftScroll = UWFirstLeft;
    if (CurLevel == Level_Overworld) {
        ScrollSpeed = UWScrollSpeed * 2;
        FirstLeftScroll = OWFirstLeft;
    }
    if ((ObjDir[Link_Id] & Dir_Left) == 0) {
        Mode7Scroll_ScrollWorldRight(Dir_Left);
        return;
    }

    CurColumn--;
    if (ObjX[Link_Id] < CarryRightMaxX)
        ObjX[Link_Id] += ScrollSpeed;
    CurHScroll -= ScrollSpeed;
    if (CurHScroll == 0) {
        Mode7Scroll_ScrollWorld_IncSubmode();   /* back to 0: done */
        return;
    }
    /* The first step left shows a little of NT 1 to the left of NT 0: the position is now in NT 1. */
    if (CurHScroll == FirstLeftScroll)
        Mode7Scroll_SwitchToNT1();              /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_SwitchToNT1  bank 5 $8283                                   asm:Mode7Scroll_SwitchToNT1
 * Sets OddBaseNameTableOverride = 1 so that the horizontal scroll position is based on NT 1.
 */
void Mode7Scroll_SwitchToNT1(void)
{
    OddBaseNameTableOverride = 1;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_ScrollWorld_Return  bank 5 $8287                     asm:Mode7Scroll_ScrollWorld_Return
 * Shared exit of the scroll routines in this file.
 */
void Mode7Scroll_ScrollWorld_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_ScrollWorldRight  bank 5 $8288                         asm:Mode7Scroll_ScrollWorldRight
 * Scrolls right by [00] pixels if Link faces right; otherwise does nothing.
 *
 * left_bit = Dir_Left; shifted right it is Dir_Right. When CurHScroll wraps to 0 the new room is shown
 * with the old attributes: NT 1 stays the base until they are copied (Mode7Scroll_Update_Sub4And5).
 */
void Mode7Scroll_ScrollWorldRight(u8 left_bit /*A*/)
{
    if ((ObjDir[Link_Id] & (left_bit >> 1)) == 0)
        return;

    CurColumn++;
    if (ObjX[Link_Id] >= CarryLeftMinX)
        ObjX[Link_Id] -= ScrollSpeed;
    CurHScroll += ScrollSpeed;
    if (CurHScroll != 0)
        return;
    Mode7Scroll_SwitchToNT1();
    Mode7Scroll_ScrollWorld_IncSubmode();
}

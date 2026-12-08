/* bank5/sprite0-split-scroll.c: src/bank5/sprite0-split-scroll.asm as pseudo-C.
 *
 * The sprite-0 split: inside the frame handler, wait for the sprite-0 hit at the bottom of the status bar,
 * then set the scroll (or blank the screen) for the play area below it, so the status bar stays still
 * while the play area scrolls. The delays are cycle-counted loops; in C they are comments.
 */
#include "../zelda.h"

/* ------------------------------------------------------------------------------------------------
 * Scroll_WaitSprite0AndSplit  bank 5 $8521                             asm:Scroll_WaitSprite0AndSplit
 * Waits for the sprite-0 hit, then sets the play area's scroll for this frame (split-screen scroll).
 *
 * Runs once a frame while IsSprite0CheckActive is set. The room scroll (modes below 8): nothing in its
 * submode 0; a horizontal scroll writes the base name table bit (OddBaseNameTableOverride) and CurHScroll;
 * a vertical one points the PPU address at VScrollAddrHi/Lo. Modes 8-$10: video off below the split.
 * Modes $11 and up: base name table bit 0 set. Quirk kept: the wait has no way out: sprite 0 must be on
 * screen over opaque background.
 */
void Scroll_WaitSprite0AndSplit(void)
{
    while ((hw_read(PpuStatus) & PpuStatus_Sprite0Hit) == 0)
        ;
    hw_read(PpuStatus);
    /* about 1005 cycles (4 x 49 passes of DEX / BPL), then 9 NOPs */

    if (GameMode >= Mode_ContinueMenu) {
        if (GameMode < Mode_Death) {
            Ppu_TurnOffAllVideo();
            return;
        }
        CurPpuControl |= PpuCtrl_NameTableOdd;
        hw_write(PpuControl, CurPpuControl);
        return;
    }
    if (GameSubmode == 0)
        return;             /* the scroll as the frame handler set it */

    /* about 666 more cycles ($5F passes of NOP / DEY / BPL) */
    if (ObjDir[Link_Id] < Dir_Down) {
        /* Horizontal: base name table NT 0 or NT 1, X scroll, Y scroll 0. */
        CurPpuControl = (CurPpuControl & ~PpuCtrl_NameTableOdd) | OddBaseNameTableOverride;
        hw_write(PpuControl, CurPpuControl);
        hw_write(PpuScroll, CurHScroll);
        hw_write(PpuScroll, 0);
        return;
    }

    /* Vertical: the PPU address of the row where the play area's picture starts this frame. */
    hw_read(PpuStatus);             /* resets the address latch */
    hw_write(PpuAddr, VScrollAddrHi);
    hw_write(PpuAddr, VScrollAddrLo);
    hw_read(PpuData);               /* two dummy reads */
    hw_read(PpuData);
}

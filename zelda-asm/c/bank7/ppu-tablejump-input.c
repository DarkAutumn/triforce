/* bank7/ppu-tablejump-input.c: REVIEW ONLY, two routines of src/bank7/ppu-tablejump-input.asm.
 * They show hardware access (the controller port) as hw_read / hw_write, and a fall-through into the next
 * routine as a call.
 */
#include "../zelda.h"

/* ------------------------------------------------------------------------------------------------
 * Input_ReadControllers  bank 7 $E62D                                     asm:Input_ReadControllers
 * Reads both controllers into ButtonsDown and ButtonsPressed (index 0 = controller 1, 1 = controller 2).
 *
 * Called once per frame by Nmi_Isr (in the vertical blank, before the mode code), except while
 * IsSprite0CheckActive is set. Uses [00], [02], [03], [04].
 */
void Input_ReadControllers(void)
{
    hw_write(Ctrl1, 1);              /* strobe: both controllers latch their buttons */
    hw_write(Ctrl1, 0);              /* end of the strobe: the reads now shift the buttons out */
    Tmp[0x03] = 0;                   /* matching passes of controller 1 */
    Tmp[0x04] = 0;                   /* ... and of controller 2 */
    u8 first = Input_ReadOneController(0, 0);
    Input_ReadOneController(first, 1);   /* falls in with X = 1, A = controller 1's result */
}

/* ------------------------------------------------------------------------------------------------
 * Input_ReadOneController  bank 7 $E640                                  asm:Input_ReadOneController
 * Reads one controller until a reading repeats, then updates its ButtonsDown and ButtonsPressed.
 *
 * x = 0 for controller 1, 1 for controller 2; a = the reading the first pass is compared with.
 * Returns the accepted reading (= ButtonsDown[x]). Bits: $80 A, $40 B, $20 Select, $10 Start, 8 Up,
 * 4 Down, 2 Left, 1 Right; the first bit read (A) ends up in bit 7.
 * A pass counts when it equals the pass before it; the second counted pass is accepted (a mismatch
 * does not reset the count in [03 + x]).
 */
u8 Input_ReadOneController(u8 a, u8 x)
{
    for (;;) {
        Tmp[0x02] = a;               /* the previous pass */
        hw_write(Ctrl1, 1);          /* strobe again: every pass starts from the first button */
        hw_write(Ctrl1, 0);
        for (u8 bit = 8; bit != 0; bit--) {
            u8 port = hw_read(Ctrl1 + x);   /* $4016 or $4017 */
            /* Bit 0 (standard controller) into ButtonsPressed[x], used as scratch here. */
            ButtonsPressed[x] = (u8)(ButtonsPressed[x] << 1) | (port & 1);
            /* Bit 1 (expansion port controller) into [00]. */
            Tmp[0x00] = (u8)(Tmp[0x00] << 1) | ((port >> 1) & 1);
        }
        a = ButtonsPressed[x];
        if (a != Tmp[0x02])
            continue;                /* differs from the previous pass: read again */
        if (++Tmp[0x03 + x] >= 2)
            break;                   /* second matching pass: accepted */
    }

    u8 held = Tmp[0x00] | ButtonsPressed[x];             /* either device drives the same bits */
    ButtonsPressed[x] = (held ^ ButtonsDown[x]) & held;  /* held now, not held at the last read */
    ButtonsDown[x] = held;
    return held;
}

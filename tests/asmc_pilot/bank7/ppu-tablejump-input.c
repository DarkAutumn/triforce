/* bank7/ppu-tablejump-input.c: REVIEW ONLY, two routines of asm/bank7/ppu-tablejump-input.asm.
 * They show hardware access (the controller port) as hw_read / hw_write, and a fall-through into the next
 * routine as a call.
 */
#include "../zelda.h"

/* Scratch bytes of the controller read. */
#define ExpansionButtons  Tmp[0x00]          /* the expansion port's buttons, shifted in beside the pass */
#define PreviousPass      Tmp[0x02]          /* the reading of the pass before */
#define MatchingPasses    (&Tmp[0x03])       /* per controller: passes that equalled the one before */

#define PassesToAccept    2                  /* the second matching pass is accepted */

/* ------------------------------------------------------------------------------------------------
 * Input_ReadControllers  bank 7 $E62D                                     asm:Input_ReadControllers
 * Reads both controllers into ButtonsDown and ButtonsPressed (index 0 = controller 1, 1 = controller 2).
 *
 * Called once per frame by Nmi_Isr (in the vertical blank, before the mode code), except while
 * IsSprite0CheckActive is set.
 */
void Input_ReadControllers(void)
{
    hw_write(Ctrl1, Strobe_On);      /* both controllers latch their buttons */
    hw_write(Ctrl1, Strobe_Off);     /* end of the strobe: the reads now shift the buttons out */
    MatchingPasses[Controller_1] = 0;
    MatchingPasses[Controller_2] = 0;
    u8 first = Input_ReadOneController(Buttons_None, Controller_1);
    Input_ReadOneController(first, Controller_2);   /* falls in, with controller 1's result to compare */
}

/* ------------------------------------------------------------------------------------------------
 * Input_ReadOneController  bank 7 $E640                                  asm:Input_ReadOneController
 * Reads one controller until a reading repeats, then updates its ButtonsDown and ButtonsPressed.
 *
 * compare_with = the reading the first pass is compared with; controller = Controller_1 or Controller_2.
 * Returns the accepted reading (= ButtonsDown[controller]). A pass counts when it equals the pass before
 * it; the second counted pass is accepted (a mismatch does not reset the count).
 */
u8 Input_ReadOneController(u8 compare_with /*A*/, u8 controller /*X*/)
{
    u8 reading = compare_with;
    for (;;) {
        PreviousPass = reading;
        hw_write(Ctrl1, Strobe_On);  /* strobe again: every pass starts from the first button */
        hw_write(Ctrl1, Strobe_Off);
        for (u8 bits_left = ButtonsPerRead; bits_left != 0; bits_left--) {
            u8 port = hw_read(Ctrl1 + controller);         /* $4016 or $4017 */
            bool standard = port & Port_StandardBit;
            bool expansion = port & Port_ExpansionBit;
            /* ButtonsPressed[] collects the standard controller's pass (used as scratch here). */
            ButtonsPressed[controller] = (u8)(ButtonsPressed[controller] << 1) | standard;
            ExpansionButtons = (u8)(ExpansionButtons << 1) | expansion;
        }
        reading = ButtonsPressed[controller];
        if (reading != PreviousPass)
            continue;                /* differs from the previous pass: read again */
        if (++MatchingPasses[controller] >= PassesToAccept)
            break;
    }

    u8 held = ExpansionButtons | ButtonsPressed[controller];  /* either device drives the same buttons */
    u8 newly_pressed = (held ^ ButtonsDown[controller]) & held;  /* held now, not held at the last read */
    ButtonsPressed[controller] = newly_pressed;
    ButtonsDown[controller] = held;
    return held;
}

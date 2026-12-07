/* bank7/update-mode-dispatch.c: REVIEW ONLY, one routine of src/bank7/update-mode-dispatch.asm.
 * It shows three conventions: a Util_TableJump dispatch as a switch, the stack trick of Util_TableJump
 * (it drops its own return address), and a bank switch as a plain call.
 */
#include "../zelda.h"

/* ------------------------------------------------------------------------------------------------
 * Mode_Update  bank 7 $EB30                                                         asm:Mode_Update
 * Switches to bank 2 and jumps to the update routine of the current game mode.
 *
 * Called by Nmi_Isr once per frame while IsUpdatingMode is nonzero.
 * asm: LDA #$02 / JSR Mmc1_SwitchBank (bank 2 holds the updates of modes 0, 1, $D, $E, $F and $13; the
 * fixed-bank ones switch banks as they need): here the calls are plain calls, so it disappears.
 * asm: LDA GameMode / JSR Util_TableJump / .ADDR ... (Mode_Update_JumpTable): the switch. Util_TableJump
 * pops the return address of its JSR to find the table and jumps to the entry, so the entry's RTS
 * returns from Mode_Update too: each case is the last thing Mode_Update does. Util_TableJump also
 * leaves [00:01] = the popped address and [02:03] = the target, which no mode routine reads.
 */
void Mode_Update(void)
{
    switch (GameMode) {
    case 0x00: Mode0Demo_Update();              break;  /* demo */
    case 0x01: Mode1Menu_Update();              break;  /* file menu */
    case 0x02: Mode2Load_Update();              break;  /* load level */
    case 0x03: Mode3Unfurl_Update();            break;  /* unfurl */
    case 0x04: Mode4Enter_UpdateEnterOrLeave(); break;  /* enter room */
    case 0x05: Mode5Play_Update();              break;  /* play */
    case 0x06: Mode4Enter_UpdateEnterOrLeave(); break;  /* leave room (same routine as $04) */
    case 0x07: Mode7Scroll_Update();            break;  /* scroll */
    case 0x08: Mode8Continue_Update();          break;  /* continue menu */
    case 0x09:                                          /* cellar */
    case 0x0A:                                          /* leave cellar */
    case 0x0B:                                          /* cave */
    case 0x0C: Mode5Play_Update();              break;  /* shortcut stairs: all four use the play update */
    case 0x0D: ModeDSave_Update();              break;  /* save */
    case 0x0E: ModeERegister_Update();          break;  /* register */
    case 0x0F: ModeFEliminate_Update();         break;  /* eliminate */
    case 0x10: Mode10Stairs_Update();           break;  /* stairs */
    case 0x11: Mode11Death_Update();            break;  /* death */
    case 0x12: Mode12EndLevel_Update();         break;  /* end level */
    case 0x13: Mode13WinGame_Update();          break;  /* win game */
    /* No default: GameMode is never above $13; the asm would jump through the bytes after the table. */
    }
}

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
 * asm: LDA #$02 / JSR Mmc1_SwitchBank (bank 2 holds the updates of the menu, save and ending modes; the
 * fixed-bank ones switch banks as they need): here the calls are plain calls, so it disappears.
 * asm: LDA GameMode / JSR Util_TableJump / .ADDR ... (Mode_Update_JumpTable): the switch. Util_TableJump
 * pops the return address of its JSR to find the table and jumps to the entry, so the entry's RTS
 * returns from Mode_Update too: each case is the last thing Mode_Update does. TableJump also leaves its
 * scratch, [00:01] = the popped address and [02:03] = the target, which no mode routine reads.
 */
void Mode_Update(void)
{
    switch (TableJump(GameMode, Mode_Update_JumpTable)) {
    case Mode_Demo:           Mode0Demo_Update();              break;
    case Mode_FileMenu:       Mode1Menu_Update();              break;
    case Mode_LoadLevel:      Mode2Load_Update();              break;
    case Mode_Unfurl:         Mode3Unfurl_Update();            break;
    case Mode_EnterRoom:      Mode4Enter_UpdateEnterOrLeave(); break;
    case Mode_Play:           Mode5Play_Update();              break;
    case Mode_LeaveRoom:      Mode4Enter_UpdateEnterOrLeave(); break;  /* same routine as entering */
    case Mode_Scroll:         Mode7Scroll_Update();            break;
    case Mode_ContinueMenu:   Mode8Continue_Update();          break;
    case Mode_Cellar:
    case Mode_LeaveCellar:
    case Mode_Cave:
    case Mode_ShortcutStairs: Mode5Play_Update();              break;  /* all four use the play update */
    case Mode_Save:           ModeDSave_Update();              break;
    case Mode_Register:       ModeERegister_Update();          break;
    case Mode_Eliminate:      ModeFEliminate_Update();         break;
    case Mode_Stairs:         Mode10Stairs_Update();           break;
    case Mode_Death:          Mode11Death_Update();            break;
    case Mode_EndLevel:       Mode12EndLevel_Update();         break;
    case Mode_WinGame:        Mode13WinGame_Update();          break;
    /* No default: GameMode is never above Mode_WinGame; the asm would jump through the bytes after the table. */
    }
}

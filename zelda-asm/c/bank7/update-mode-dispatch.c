/* bank7/update-mode-dispatch.c: src/bank7/update-mode-dispatch.asm as pseudo-C.
 *
 * The update side of the game modes: the dispatch on GameMode, the trampolines to the bank-5 updates, the
 * end of a mode (the next frame runs the init of the mode then in GameMode), the curtain of mode 3, and
 * modes 4 and 6, which walk Link into or out of a room (or up out of an entrance) without input.
 *
 * The shared RTS Mode_GoToNext_Return is the end of Mode_GoToNext_ResetGridOffset and each early "return"
 * of Mode3Unfurl_Update: inlined here: asm:Mode_GoToNext_Return
 */
#include "../zelda.h"

/* Scratch bytes. */
#define MovingDir             Tmp[0x0F]   /* Obj_MoveByQSpeed's direction */

#define CurtainLeft_Id        0x0C        /* slot $0C: the curtain column moving toward the left edge */

#define Mmc1Ctrl_Horizontal   0x0F        /* MMC1 control: horizontal mirroring, the normal PRG bank mode */
#define LinkGridLimit         0x08        /* Obj_MoveByQSpeed no longer moves Link at +8 or -8 */
#define Tile_Opening          0x24        /* UndergroundEntranceTile: an opening (else stairs) */
#define RiseFrameMask         0x03        /* Link rises a pixel on the frames with FrameCounter & 3 = 0 */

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

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Update  bank 7 $EB62                                                 asm:Mode7Scroll_Update
 * Mode 7 update: runs the scroll step; when the sprite-0 check ends, restores horizontal mirroring.
 *
 * Every frame on which IsSprite0CheckActive is 0 clears IsScrollMirroringSet and writes MMC1 control $0F.
 */
void Mode7Scroll_Update(void)
{
    Mode7Scroll_UpdateSubmodeAndDrawLink();
    if (IsSprite0CheckActive)
        return;
    IsScrollMirroringSet = 0;
    Mmc1_SetControl(Mmc1Ctrl_Horizontal);
}

/* ------------------------------------------------------------------------------------------------
 * Mode8Continue_Update  bank 7 $EB76                                             asm:Mode8Continue_Update
 * Mode 8 update: trampoline to the continue/save/retry menu update in bank 5.
 */
void Mode8Continue_Update(void)
{
    Mode8Continue_Update_Full();
}

/* ------------------------------------------------------------------------------------------------
 * Mode10Stairs_Update  bank 7 $EB7E                                               asm:Mode10Stairs_Update
 * Mode $10 update: trampoline to the stairs walk update in bank 5.
 */
void Mode10Stairs_Update(void)
{
    Mode10Stairs_Update_Full();
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update  bank 7 $EB86                                                 asm:Mode11Death_Update
 * Mode $11 update: trampoline to the death sequence update in bank 5.
 */
void Mode11Death_Update(void)
{
    Mode11Death_Update_Full();
}

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_Update  bank 7 $EB8E                                           asm:Mode12EndLevel_Update
 * Mode $12 update: trampoline to the end-of-level sequence update in bank 5.
 */
void Mode12EndLevel_Update(void)
{
    Mode12EndLevel_Update_Full();
}

/* ------------------------------------------------------------------------------------------------
 * Mode2Load_Update  bank 7 $EB96                                                     asm:Mode2Load_Update
 * Mode 2 update: applies the Q2 patches to the loaded level data, then goes to mode 3.
 *
 * Runs once; the video stays off.
 */
void Mode2Load_Update(void)
{
    Ppu_TurnOffAllVideo();
    Mode2Load_Update_Full();
    Mode_GoToNext();    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode_GoToNext  bank 7 $EBA1                                                           asm:Mode_GoToNext
 * Adds 1 to GameMode and ends the current mode, so the new mode's init runs next frame.
 *
 * Returns 0.
 */
u8 Mode_GoToNext(void)
{
    GameMode++;
    return Mode_End();  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode_End  bank 7 $EBA3                                                                     asm:Mode_End
 * Ends the current mode: clears IsUpdatingMode and GameSubmode.
 *
 * GameMode is not changed: a caller that goes to another mode writes it after the call. Returns 0.
 */
u8 Mode_End(void)
{
    IsUpdatingMode = 0;
    GameSubmode = 0;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Update  bank 7 $EBAA                                                 asm:Mode3Unfurl_Update
 * Mode 3 update: opens the curtain; when it is fully open, goes to mode 4.
 *
 * Done when ObjX of slot $0C (the curtain column moving to the left edge) is 0; the curtain step leaves
 * MMC1 control at $0E. With UndergroundExitType = 0 the level song starts here; otherwise (Link is about
 * to step out of a cave or dungeon entrance) it waits for Mode4Enter_StepOutside.
 */
void Mode3Unfurl_Update(void)
{
    Mode_UpdateCurtainEffect();
    if (ObjX[CurtainLeft_Id] != 0)
        return;
    Mmc1_SetControl(Mmc1Ctrl_Horizontal);
    if (UndergroundExitType != 0)
        Mode_GoToNext_ResetGridOffset();
    else
        Mode_GoToNext_PlayLevelSong();
}

/* ------------------------------------------------------------------------------------------------
 * Mode4Enter_UpdateEnterOrLeave  bank 7 $EBC0                           asm:Mode4Enter_UpdateEnterOrLeave
 * Mode 4 and 6 update: walks Link into or out of a room without input, then goes to the next mode.
 *
 * Link moves in ObjDir (no tile test) until ObjGridOffset is 0, 8 or $F8: the starting offset (set by the
 * mode's init) is the distance to walk, and 8 and $F8 are the limits where Obj_MoveByQSpeed stops him.
 * Mode 4 then goes to 5, mode 6 to 7, with the offset 0.
 */
void Mode4Enter_UpdateEnterOrLeave(void)
{
    if (UndergroundExitType != 0) {
        Mode4Enter_StepOutside();
        return;
    }
    u8 offset = ObjGridOffset[Link_Id];
    if (offset == 0 || offset == LinkGridLimit || offset == (u8)-LinkGridLimit) {
        Mode_GoToNext_ResetGridOffset();
        return;
    }
    ObjInputDir[Link_Id] = ObjDir[Link_Id];
    MovingDir = ObjDir[Link_Id];
    Obj_MoveByQSpeed(Link_Id);
    Link_EndMoveAndAnimateInRoom();
}

/* ------------------------------------------------------------------------------------------------
 * Mode_GoToNext_PlayLevelSong  bank 7 $EBEA                               asm:Mode_GoToNext_PlayLevelSong
 * Requests the current level's song, then goes to the next mode with Link's grid offset reset.
 */
void Mode_GoToNext_PlayLevelSong(void)
{
    SongRequest = Song_LevelRequests[CurLevel];
    Mode_GoToNext_ResetGridOffset();    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode_GoToNext_ResetGridOffset  bank 7 $EBF2                           asm:Mode_GoToNext_ResetGridOffset
 * Second entry: goes to the next mode and sets Link's ObjGridOffset to 0, without a song request.
 */
void Mode_GoToNext_ResetGridOffset(void)
{
    ObjGridOffset[Link_Id] = Mode_GoToNext();  /* 0 */
}

/* ------------------------------------------------------------------------------------------------
 * Mode4Enter_StepOutside  bank 7 $EBF9                                         asm:Mode4Enter_StepOutside
 * Mode 4 update while leaving underground: raises Link out of an entrance, then goes to mode 5.
 *
 * Ends at once (with the level song) in a dungeon (leaving a cellar) and when Link went down by stairs.
 * From an opening Link is drawn behind the background and rises a pixel every 4 frames until ObjY =
 * StairsTargetY; Room_EnterCommon starts him $10 pixels below, so it takes 61 to 64 frames.
 */
void Mode4Enter_StepOutside(void)
{
    if (CurLevel != Level_Overworld || UndergroundEntranceTile != Tile_Opening) {
        Mode_GoToNext_PlayLevelSong();
        return;
    }
    Link_AnimateAndDrawBehindBackground();
    if ((FrameCounter & RiseFrameMask) != 0)
        return;
    ObjY[Link_Id]--;
    if (ObjY[Link_Id] == StairsTargetY)
        Mode_GoToNext_PlayLevelSong();
}

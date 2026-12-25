/* bank2/mode13-ending-init.c: asm/bank2/mode13-ending-init.asm as pseudo-C.
 *
 * The init of mode $13, the ending in Zelda's room: the curtain closes and opens on Link and Zelda,
 * Zelda's thanks are typed one character every 6 frames, a pause, silence, and the update begins. Zelda
 * is object slot 1 throughout: her timer paces the text and her state says when the text is complete.
 * No controller input is read here.
 */
#include "../zelda.h"

#define Zelda_Id            1
#define ZeldaTimer          ObjTimer[Zelda_Id]
#define ZeldaTextDone       ObjState[Zelda_Id]  /* nonzero once the last character is written */
#define CurtainTimer        ObjTimer[Link_Id]
#define CurtainColumn       ObjX[12]            /* the curtain's column index, counting down */

/* Scratch bytes. */
#define TextPtr             0x00                /* [00:01]: Ending_ThanksText */

#define CurtainDoneColumn   0x11                /* below it the curtain is done */
#define AfterCurtainTimer   0x80                /* stored in CurtainTimer and read by nothing */
#define CharRecordSize      5                   /* a one-character transfer record with its end marker */
#define Record_AddrLo       1
#define Record_Tile         3
#define ThanksFirstCharLo   0xA4                /* $21A4: the first line's first character */
#define ThanksCharFrames    6
#define ThanksPauseFrames   0x50
#define Text_TileMask       0x3F                /* Ending_ThanksText: the tile */
#define Text_NextMask       0xC0                /* ... and what follows it: */
#define Text_ToLine2        0x80
#define Text_ToLine3        0x40
#define Text_End            0xC0
#define Text_SkippedSpace   0x25                /* takes room and no time */
#define Tune0_Character     0x10                /* Tune0Request: a character typed (the heart's tune) */
#define LineIndex_End       2                   /* Ending_ThanksLineAddrsLo: 0 line 2, 1 line 3, 2 line 1 */
#define CreditsFirstOffset  8

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Init_Full  bank 2 $A900                                     asm:Mode13WinGame_Init_Full
 * Mode $13 (win game) init: runs the handler of the current GameSubmode (0-4).
 */
void Mode13WinGame_Init_Full(void)  /* clobbers X */
{
    switch (TableJump(GameSubmode, Mode13WinGame_Init_JumpTable)) {
    case 0: Mode13WinGame_Init_Sub0Curtain();       break;
    case 1: Mode13WinGame_Init_Sub1ResetTextbox();  break;
    case 2: Mode13WinGame_Init_Sub2ThanksText();    break;
    case 3: Mode13WinGame_Init_Sub3Silence();       break;
    case 4: Mode13WinGame_Init_Sub4BeginUpdate();   break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Init_Sub0Curtain  bank 2 $A90F                       asm:Mode13WinGame_Init_Sub0Curtain
 * Init submode 0: advances the closing curtain; on the frame it finishes, draws Link and Zelda.
 */
void Mode13WinGame_Init_Sub0Curtain(void)  /* clobbers X */
{
    Mode13WinGame_UpdateCurtain();
    if (GameSubmode == 0)
        return;
    Sprite_HideAll();
    Link_EndMoveAndDraw(Unused);
    Person_Draw(Zelda_Id);
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_UpdateCurtain  bank 2 $A921                             asm:Mode13WinGame_UpdateCurtain
 * Steps the curtain once ObjTimer and the current song have run out; when done, goes to submode 1.
 *
 * The curtain's own routine sets the timer again after each step, which spaces the steps.
 */
void Mode13WinGame_UpdateCurtain(void)  /* clobbers X */
{
    if (CurtainTimer != 0)
        return;
    if (CurSong != 0)
        return;
    Mode_UpdateCurtainEffect_ReturnToBank2();
    if (CurtainColumn >= CurtainDoneColumn)
        return;
    CurtainTimer = AfterCurtainTimer;
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Init_Sub1ResetTextbox  bank 2 $A93F             asm:Mode13WinGame_Init_Sub1ResetTextbox
 * Init submode 1: queues Mode13WinGame_PlayAreaAttrsTransferBuf and resets the textbox position and Zelda's state.
 */
void Mode13WinGame_Init_Sub1ResetTextbox(void)
{
    for (s8 i = CharRecordSize - 1; i >= 0; i--)
        DynTileBuf[i] = Mode13WinGame_PlayAreaAttrsTransferBuf[i];
    TextboxCharVramLo = ThanksFirstCharLo;
    TextboxCharIndex = 0;
    ZeldaTextDone = 0;
    GameSubmode++;
    Mode13WinGame_Init_Sub1_Return();   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Init_Sub1_Return  bank 2 $A958                       asm:Mode13WinGame_Init_Sub1_Return
 * Shared exit of Mode13WinGame_Init_Sub0Curtain and Mode13WinGame_Init_Sub1ResetTextbox.
 */
void Mode13WinGame_Init_Sub1_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Init_Sub2ThanksText  bank 2 $A97F                 asm:Mode13WinGame_Init_Sub2ThanksText
 * Init submode 2: types Zelda's text; when it is complete, starts a $50 frame delay and advances.
 */
void Mode13WinGame_Init_Sub2ThanksText(void)  /* clobbers X */
{
    Ending_UpdateThanksTextbox();
    if (ZeldaTextDone) {
        ZeldaTimer = ThanksPauseFrames;
        GameSubmode++;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Ending_UpdateThanksTextbox  bank 2 $A995                               asm:Ending_UpdateThanksTextbox
 * Draws Link and, every 6 frames, writes the next character of Ending_ThanksText to the screen.
 *
 * "THANKS LINK,YOU'RE" / "THE HERO OF HYRULE.": a byte of the text is a tile and, in its high two bits,
 * the line the next character starts. The skipped space moves the place on and is followed at once by
 * the next character.
 */
void Ending_UpdateThanksTextbox(void)  /* clobbers X */
{
    Link_EndMoveAndDraw(Unused);
    if (ZeldaTimer != 0)
        return;
    ZeldaTimer = ThanksCharFrames;

    for (s8 i = CharRecordSize - 1; i >= 0; i--)
        DynTileBuf[i] = Ending_ThanksCharTransferRecTemplate[i];
    u8 text_byte, tile;
    do {
        DynTileBuf[Record_AddrLo] = TextboxCharVramLo;
        TextboxCharVramLo++;
        SetW16(TextPtr, (u16)(Ending_ThanksText - MEM));
        text_byte = MEM[(u16)(W16(TextPtr) + TextboxCharIndex)];
        TextboxCharIndex++;
        tile = text_byte & Text_TileMask;
    } while (tile == Text_SkippedSpace);
    DynTileBuf[Record_Tile] = tile;
    Tune0Request = Tune0_Character;

    u8 next = text_byte & Text_NextMask;
    if (next == 0)
        return;
    u8 line = next == Text_End ? LineIndex_End : next == Text_ToLine3 ? 1 : 0;
    TextboxCharVramLo = Ending_ThanksLineAddrsLo[line];
    if (line == LineIndex_End) {
        ZeldaTextDone++;
        ObjState[Link_Id] = 0;          /* Link is no longer held */
    }
    Ending_UpdateThanksTextbox_Return();    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Ending_UpdateThanksTextbox_Return  bank 2 $A9F4                 asm:Ending_UpdateThanksTextbox_Return
 * Shared exit of Ending_UpdateThanksTextbox and Mode13WinGame_Init_Sub3Silence.
 */
void Ending_UpdateThanksTextbox_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Init_Sub3Silence  bank 2 $A9F5                       asm:Mode13WinGame_Init_Sub3Silence
 * Init submode 3: when Zelda's timer (the $50 frame delay) expires, silences all sound and advances.
 */
void Mode13WinGame_Init_Sub3Silence(void)
{
    if (ZeldaTimer != 0)
        return;
    Audio_SilenceAll();
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Init_Sub4BeginUpdate  bank 2 $A9FF               asm:Mode13WinGame_Init_Sub4BeginUpdate
 * Init submode 4: presets the credits scroll and text counters, ends init, and hides all sprites.
 *
 * The two counters of the peace text take the 0 that Mode_BeginUpdate hands back.
 */
void Mode13WinGame_Init_Sub4BeginUpdate(void)  /* clobbers X */
{
    CreditsTileOffset = CreditsFirstOffset;
    u8 zero = Mode_BeginUpdate();
    PeaceCharDelayCounter = zero;
    PeaceCharIndex = zero;
    Sprite_HideAll();
}

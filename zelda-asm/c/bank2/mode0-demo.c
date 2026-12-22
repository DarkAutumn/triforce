/* bank2/mode0-demo.c: asm/bank2/mode0-demo.asm as pseudo-C.
 *
 * Mode 0, the title screen and the story demo: the init and the animation, each a table jump by demo phase
 * (0 title, 1 story) and subphase; the wait for Start; and, on the way to the file menu, the copy of the
 * three save files' summaries (in use, deaths, quest, hearts, name) into save slot info.
 */
#include "../zelda.h"

/* Scratch bytes: the address set of save slot 0's file A (Save_FetchFileAAddressSet). The three files'
 * bytes of one kind lie one after another, so each address is also a table indexed by the slot. */
#define ItemsPtr            0x00    /* [00:01]: the items blocks, FileItemsSize bytes a slot */
#define NamesPtr            0x04    /* [04:05]: the names, 8 characters a slot */
#define SlotActivePtr       0x06    /* [06:07] */
#define DeathCountsPtr      0x0A    /* [0A:0B] */
#define QuestNumbersPtr     0x0C    /* [0C:0D] */
#define HeartContainers     Tmp[0x0C]   /* scratch of the hearts loop, over the low byte of QuestNumbersPtr */

#define DemoPhase_Title     0
#define DemoSkipped         0x5A    /* HasSkippedDemo */
#define Song_None           0x00    /* SongRequest */
#define TileBuf_MenuPalettes 0x12   /* Transfer_MenuPalettesBuf */

#define SaveSlotCount       3
#define FileItemsSize       0x28    /* bytes of one slot's items block */
#define FileHeartsOffset    0x18    /* HeartValues in an items block; HeartPartial follows it */
#define HeartContainersMask 0xF0    /* HeartValues: high nibble heart containers - 1, low nibble full hearts */
#define SlotNamesSize       0x18    /* 3 slots x 8 characters */

/* GameSubmode in the update. */
#define Sub_WaitForStart    0
#define Sub_CheckSaveFiles  1
#define Sub_LoadSlotInfo    2

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Init  bank 2 $9000                                                       asm:Mode0Demo_Init
 * Mode 0 init: turns video off and runs the current init subphase of the current demo phase.
 *
 * A phase is set up over three frames, one init subphase a frame: clear, palette, then song or tiles.
 */
void Mode0Demo_Init(void)  /* clobbers X */
{
    Ppu_TurnOffAllVideo();
    if (DemoPhase != DemoPhase_Title) {
        Mode0Demo_Init_Phase1();    /* asm: a branch to it */
        return;
    }
    switch (TableJump(DemoSubphase, Mode0Demo_Init_Phase0_JumpTable)) {
    case 0: Mode0Demo_Init_ClearArtifacts();        break;
    case 1: Mode0Demo_Init_TransferTitlePalette();  break;
    case 2: Mode0Demo_Init_PlayTitleSong();         break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Init_Phase1  bank 2 $9014                                         asm:Mode0Demo_Init_Phase1
 * Second half of Mode0Demo_Init: dispatches the init subphase of demo phase 1 (story).
 */
void Mode0Demo_Init_Phase1(void)  /* clobbers X */
{
    switch (TableJump(DemoSubphase, Mode0Demo_Init_Phase1_JumpTable)) {
    case 0: Mode0Demo_Init_ClearArtifacts();        break;
    case 1: Mode0Demo_Init_TransferStoryPalette();  break;
    case 2: Mode0Demo_Init_TransferStoryTiles();    break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Update  bank 2 $9020                                                   asm:Mode0Demo_Update
 * Mode 0 update: animates the demo while nothing was skipped, then runs the current submode.
 *
 * The animation may clear IsUpdatingMode (a phase ended and the next one must be set up); the submode
 * is then not run this frame.
 */
void Mode0Demo_Update(void)  /* clobbers X */
{
    if (GameSubmode == Sub_WaitForStart && HasSkippedDemo == 0) {
        Mode0Demo_Animate();
        if (!IsUpdatingMode)
            return;
    }
    switch (TableJump(GameSubmode, Mode0Demo_Update_JumpTable)) {
    case Sub_WaitForStart:   Mode0Demo_Update_Sub0();     break;
    case Sub_CheckSaveFiles: Save_CommitOrRepairFiles();  break;
    case Sub_LoadSlotInfo:   Mode0Demo_Update_Sub2();     break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Update_Sub0  bank 2 $903B                                         asm:Mode0Demo_Update_Sub0
 * Submode 0: on a Start press ends the demo, blanks the screen and cues the menu palettes.
 *
 * Only Start leaves the demo. HasDemoPatterns takes the button's bit ($10) for no reason but that it is
 * at hand and is not the "loaded" value: the demo's patterns are sent again the next time mode 0 starts.
 */
void Mode0Demo_Update_Sub0(void)  /* clobbers X */
{
    u8 start = ButtonsPressed[Controller_1] & Button_Start;
    if (!start)
        return;
    HasDemoPatterns = start;
    SongRequest = Song_None;
    Audio_SilenceAll();
    HasSkippedDemo = DemoSkipped;       /* the animation stops */
    GameSubmode++;
    Ppu_TurnOffAllVideo();
    Sprite_HideAll();
    TileBufSelector = TileBuf_MenuPalettes;
    Mode0Demo_Return();                 /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Return  bank 2 $905C                                                   asm:Mode0Demo_Return
 * Shared return of Mode0Demo_Update and Mode0Demo_Update_Sub0.
 */
void Mode0Demo_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Update_Sub2  bank 2 $905D                                         asm:Mode0Demo_Update_Sub2
 * Submode 2: formats inactive file A's, copies save file summaries to save slot info, enters mode 1.
 *
 * The rest of the game reads save slot info, not the files. The file menu always shows full hearts: the
 * saved count of full hearts is replaced by the count of heart containers.
 */
void Mode0Demo_Update_Sub2(void)  /* clobbers X */
{
    Ppu_TurnOffAllVideo();
    CurSaveSlot = 0;
    Save_FetchFileAAddressSet();

    for (s8 slot = SaveSlotCount - 1; slot >= 0; slot--) {
        u8 active = MEM[(u16)(W16(SlotActivePtr) + slot)];
        IsSaveSlotActive[slot] = active;
        if (!active) {
            /* A slot not in use: format its file, so that it is surely clear (it stays not in use). */
            CurSaveSlot = slot;
            Save_FetchFileAAddressSet();
            Save_FormatFileA();
            /* Back to slot 0's addresses, the bases of the tables read here. */
            CurSaveSlot = 0;
            Save_FetchFileAAddressSet();
        }
        DeathCounts[slot] = MEM[(u16)(W16(DeathCountsPtr) + slot)];
        QuestNumbers[slot] = MEM[(u16)(W16(QuestNumbersPtr) + slot)];
    }

    u16 items = W16(ItemsPtr);
    for (u8 slot = 0; slot < SaveSlotCount; slot++) {
        u8 hearts_at = FileHeartsOffset + slot * FileItemsSize;
        HeartContainers = MEM[(u16)(items + hearts_at)] & HeartContainersMask;
        SaveSlotHearts[slot * 2] = HeartContainers | HeartContainers >> 4;   /* all hearts full */
        SaveSlotHearts[slot * 2 + 1] = MEM[(u16)(items + hearts_at + 1)];    /* HeartPartial */
    }

    u16 names = W16(NamesPtr);
    for (s8 i = SlotNamesSize - 1; i >= 0; i--)
        SaveSlotNames[i] = MEM[(u16)(names + i)];

    GameMode++;                 /* Mode_FileMenu */
    IsUpdatingMode = 0;         /* its init runs first */
    GameSubmode = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Animate  bank 2 $90CF                                                 asm:Mode0Demo_Animate
 * Runs the animation handler of the current demo phase and subphase.
 *
 * Title: 0 the wait, 1 the fade to black.
 */
void Mode0Demo_Animate(void)  /* clobbers X */
{
    if (DemoPhase != DemoPhase_Title) {
        Mode0Demo_Animate_Phase1();     /* asm: a branch to it */
        return;
    }
    switch (TableJump(DemoSubphase, Mode0Demo_Animate_Phase0_JumpTable)) {
    case 0: Mode0Demo_Animate_Phase0_Sub0();  break;
    case 1: Mode0Demo_Animate_Phase0_Sub1();  break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Animate_Phase1  bank 2 $90DE                                   asm:Mode0Demo_Animate_Phase1
 * Second half of Mode0Demo_Animate: dispatches the animation subphase of demo phase 1 (story).
 *
 * Story: 0 the screen scrolls in, 1 a wait, 2 the text and the items scroll by, 3 a wait, 4 a short wait
 * and back to the title.
 */
void Mode0Demo_Animate_Phase1(void)  /* clobbers X */
{
    switch (TableJump(DemoSubphase, Mode0Demo_Animate_Phase1_JumpTable)) {
    case 0: Mode0Demo_Animate_Phase1_Sub0();  break;
    case 1: Mode0Demo_Animate_Phase1_Sub1();  break;
    case 2: Mode0Demo_Animate_Phase1_Sub2();  break;
    case 3: Mode0Demo_Animate_Phase1_Sub3();  break;
    case 4: Mode0Demo_Animate_Phase1_Sub4();  break;
    }
}

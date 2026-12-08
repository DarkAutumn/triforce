/* bank7/init-mode-dispatch.c: src/bank7/init-mode-dispatch.asm as pseudo-C.
 *
 * The init side of the game modes. While IsUpdatingMode is 0 the NMI runs the mode's init every frame; an
 * init may take many frames, stepping GameSubmode, until Mode_BeginUpdate starts the update. The first
 * frame after reset only copies the common code and data to RAM. Also the first two steps of mode 3, the
 * room history, Link's tunic colour in the level palettes, and the sprites drawn between rooms.
 */
#include "../zelda.h"

#define SaveRam_BeginMarker    0x5A   /* save RAM initialized: $5A at SaveRamBegin, $A5 at SaveRamEnd */
#define SaveRam_EndMarker      0xA5
#define CommonPatternsLoaded   0x5A   /* HasCommonPatterns */
#define DemoPatternsLoaded     0xA5   /* HasDemoPatterns */
#define LevelRooms             0x80   /* entries of LevelKillCounts */
#define Mmc1Ctrl_Vertical      0x0E   /* MMC1 control: vertical mirroring */
#define Mmc1Ctrl_Horizontal    0x0F   /* MMC1 control: horizontal mirroring */
#define RoomHistoryLength      6
#define RoomId_None            0xFF   /* LevelEntranceRoomId: none */
#define LinkColorByte          20     /* in a palette transfer record: 3 header bytes, rows 0-3, byte 1 of row 4 */
#define TileBuf_LevelPalettes  0x18   /* TileBufSelector of LevelInfo_PalettesTransferBuf */

/* ------------------------------------------------------------------------------------------------
 * Mode_InitGameOrMode  bank 7 $E8F8                                               asm:Mode_InitGameOrMode
 * Per-frame entry while a mode is initializing: sets the game up once, then runs the mode's init.
 *
 * The first call after reset (IsGameInitialized = 0) copies the common code (bank 1) and data (bank 6)
 * to RAM, marks save RAM initialized and runs no mode init.
 */
void Mode_InitGameOrMode(void)
{
    if (IsGameInitialized) {
        Mode_Init();    /* asm: a branch to it */
        return;
    }
    Bank_CopyCommonCodeToRam();
    Bank_CopyCommonDataToRam();
    SaveRamBegin = SaveRam_BeginMarker;     /* recognised after a reset */
    SaveRamEnd = SaveRam_EndMarker;
    IsGameInitialized++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode_Init  bank 7 $E919                                                                   asm:Mode_Init
 * Switches to bank 5 and jumps to the init routine of the current game mode.
 *
 * A switch on GameMode (Mode_Init_JumpTable; each case is the last thing Mode_Init does).
 */
void Mode_Init(void)
{
    switch (TableJump(GameMode, Mode_Init_JumpTable)) {
    case Mode_Demo:           Mode0Demo_InitPatternsOrDemo();  break;
    case Mode_FileMenu:       Mode1Menu_Init();                break;
    case Mode_LoadLevel:      Mode2Load_Init();                break;
    case Mode_Unfurl:         Mode3Unfurl_Init();              break;
    case Mode_EnterRoom:      Mode4Enter_Init();               break;
    case Mode_Play:           Mode5Play_Init();                break;
    case Mode_LeaveRoom:      Mode6Leave_Init();               break;
    case Mode_Scroll:         Mode7Scroll_Init();              break;
    case Mode_ContinueMenu:   Mode8Continue_Init();            break;
    case Mode_Cellar:         Mode9Cellar_Init();              break;
    case Mode_LeaveCellar:    ModeALeaveCellar_Init();         break;
    case Mode_Cave:           ModeBCave_Init();                break;
    case Mode_ShortcutStairs: ModeCShortcut_Init();            break;
    case Mode_Save:           ModeDSave_Init();                break;
    case Mode_Register:
    case Mode_Eliminate:      ModeERegister_Init();            break;  /* one routine for both */
    case Mode_Stairs:         Mode10Stairs_Init();             break;
    case Mode_Death:          Mode11Death_Init();              break;
    case Mode_EndLevel:       Mode12EndLevel_Init();           break;
    case Mode_WinGame:        Mode13WinGame_Init();            break;
    /* No default: GameMode is never above Mode_WinGame. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_InitPatternsOrDemo  bank 7 $E94B                             asm:Mode0Demo_InitPatternsOrDemo
 * Mode 0 init: loads the common and the demo pattern tables if missing, else runs the demo init tasks.
 *
 * One job per frame: the common patterns until HasCommonPatterns = $5A, the demo patterns until
 * HasDemoPatterns = $A5, then Mode0Demo_Init.
 */
void Mode0Demo_InitPatternsOrDemo(void)
{
    if (HasCommonPatterns != CommonPatternsLoaded)
        Chr_TransferCommonPatterns();
    else if (HasDemoPatterns != DemoPatternsLoaded)
        Chr_TransferDemoPatterns();
    else
        Mode0Demo_Init();
}

/* ------------------------------------------------------------------------------------------------
 * Mode1Menu_Init  bank 7 $E96F                                                         asm:Mode1Menu_Init
 * Mode 1 init: trampoline to the file menu init in bank 2.
 */
void Mode1Menu_Init(void)
{
    Mode1Menu_Init_Full();
}

/* ------------------------------------------------------------------------------------------------
 * Mode2Load_Init  bank 7 $E977                                                         asm:Mode2Load_Init
 * Mode 2 init: on submode 0 forgets room history and kill counts and loads the level's patterns.
 *
 * Video off every frame. Submode 0 also copies the common code to RAM again; every frame goes on in
 * Mode2Load_Init_Submodes (bank 6), which copies the level data. No room of the new level remembers
 * banked kills.
 */
void Mode2Load_Init(void)
{
    Ppu_TurnOffAllVideo();
    if (GameSubmode == 0) {
        u8 zero = RoomHistory_Clear();
        for (int room = LevelRooms - 1; room >= 0; room--)
            LevelKillCounts[room] = zero;
        Chr_TransferLevelPatterns();
        Bank_CopyCommonCodeToRam();
    }
    Mode2Load_Init_Submodes();
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Init  bank 7 $E9A1                                                     asm:Mode7Scroll_Init
 * Mode 7 init: runs the scroll init submode, then sets name table mirroring for the scroll direction.
 *
 * Once per scroll, on the first frame with the sprite-0 check on: vertical mirroring when Link faces
 * right or left, horizontal when he faces down or up. Mode7Scroll_Update restores horizontal at the end.
 */
void Mode7Scroll_Init(void)
{
    Mode7Scroll_InitSubmodes();
    if (!IsSprite0CheckActive || IsScrollMirroringSet)
        return;
    IsScrollMirroringSet++;
    Mmc1_SetControl(ObjDir[Link_Id] < Dir_Down ? Mmc1Ctrl_Vertical : Mmc1Ctrl_Horizontal);
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_Init  bank 7 $E9C3                                                 asm:ModeERegister_Init
 * Mode $E and $F init: trampoline to the register/eliminate init in bank 2.
 */
void ModeERegister_Init(void)
{
    ModeERegister_Init_Full();
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Init  bank 7 $E9CB                                                 asm:Mode13WinGame_Init
 * Mode $13 init: sets horizontal mirroring, then runs the ending init in bank 2.
 */
void Mode13WinGame_Init(void)
{
    Mmc1_SetControl(Mmc1Ctrl_Horizontal);
    Mode13WinGame_Init_Full();
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init  bank 7 $E9D8                                                     asm:Mode3Unfurl_Init
 * Mode 3 init: turns video off and runs the unfurl init step selected by GameSubmode (0-8).
 *
 * One step per frame (Mode3Unfurl_Init_JumpTable as a switch).
 */
void Mode3Unfurl_Init(void)
{
    Ppu_TurnOffAllVideo();
    switch (TableJump(GameSubmode, Mode3Unfurl_Init_JumpTable)) {
    case 0: Mode3Unfurl_Init_Sub0();                         break;  /* clear the screen and the room history */
    case 1: Mode3Unfurl_Init_Sub1();                         break;  /* the start room, the level palettes */
    case 2: Mode3Unfurl_Init_Sub2_FillAttrsCuePalettes();    break;
    case 3: Mode3Unfurl_Init_Sub3_TransferTopHalfAttrs();    break;
    case 4: Mode3Unfurl_Init_Sub4_TransferBottomHalfAttrs(); break;
    case 5: Mode3Unfurl_Init_Sub5_CueStatusBar();            break;
    case 6: Mode3Unfurl_Init_Sub6_CueStatusBarMap();         break;
    case 7: Mode3Unfurl_Init_Sub7_CueLevelNumber();          break;
    case 8: Mode3Unfurl_Init_Sub8_LayOutRoomPlaceLink();     break;
    /* No default: the last step begins the update. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_Sub0  bank 7 $E9F7                                           asm:Mode3Unfurl_Init_Sub0
 * Mode 3 init step 0: blanks the screen, then clears the room history (falls through).
 *
 * IsVideoHeldOff keeps the NMI from turning rendering on until step 8 clears it.
 */
void Mode3Unfurl_Init_Sub0(void)
{
    IsVideoHeldOff = 1;
    GameSubmode++;
    Ppu_TurnOffVideoAndClearNameTables();
    RoomHistory_Clear();    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * RoomHistory_Clear  bank 7 $EA00                                                   asm:RoomHistory_Clear
 * Zeroes the six RoomHistory entries and IsSwordShotForced.
 *
 * Called when a level is loaded, at the start of mode 3 and of mode 8. CurRoomHistoryIndex is not reset;
 * a cleared entry holds 0, also the id of room $00. Returns 0.
 */
u8 RoomHistory_Clear(void)
{
    IsSwordShotForced = 0;
    for (int i = RoomHistoryLength - 1; i >= 0; i--)
        RoomHistory[i] = 0;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_Sub1  bank 7 $EA11                                           asm:Mode3Unfurl_Init_Sub1
 * Mode 3 init step 1: chooses the room Link starts in, then cues the level palettes (falls through).
 *
 * Dungeon: LevelInfo_StartRoomId. OW: LevelEntranceRoomId unless it is none, else the start room. A start
 * room equal to LevelEntranceRoomId uses it up (the test is made in a dungeon too).
 */
void Mode3Unfurl_Init_Sub1(void)
{
    u8 room;
    if (CurLevel == Level_Overworld && LevelEntranceRoomId != RoomId_None)
        room = LevelEntranceRoomId;
    else
        room = LevelInfo_StartRoomId;
    RoomId = room;
    if (room == LevelEntranceRoomId)
        LevelEntranceRoomId = RoomId_None;
    Palette_PatchLinkColorAndCueLevelPalettes();     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Palette_PatchLinkColorAndCueLevelPalettes  bank 7 $EA2B   asm:Palette_PatchLinkColorAndCueLevelPalettes
 * Copies Link's tunic colour into the level palettes, cues their transfer and advances the submode.
 *
 * The colour is byte 1 of palette row 4 + save slot of the menu palettes (the slot's ring colour, which
 * Item_Take patches there); it goes to byte 1 of row 4 of the level palettes. Also used by the mode 8
 * init, the mode $A init in the OW and Item_Take.
 */
void Palette_PatchLinkColorAndCueLevelPalettes(void)
{
    u8 row = Palette_SaveSlotRowOffsets[CurSaveSlot];
    LevelInfo_PalettesTransferBuf[LinkColorByte] = Transfer_MenuPalettesBuf[LinkColorByte + row];
    TileBufSelector = TileBuf_LevelPalettes;
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_DrawBetweenRooms  bank 7 $EA3D                                       asm:Sprite_DrawBetweenRooms
 * Redraws the sprites that stay visible between rooms: map markers, Link, status bar items.
 *
 * Called at the start of the inits of modes 4-7 and of the cellar and cave modes.
 */
void Sprite_DrawBetweenRooms(void)
{
    Sprite_HideAll();
    StatusBar_UpdateLinkPositionMarker();
    StatusBar_UpdateTriforceMarker();
    Link_DrawBetweenRooms();
    StatusBar_DrawItemsAndEnsureSelection();
}

/* ------------------------------------------------------------------------------------------------
 * Link_ResetStateAndClock  bank 7 $EA51                                       asm:Link_ResetStateAndClock
 * Makes Link idle (state 0) and turns the clock off.
 *
 * On every room entry and exit and from the continue menu: the clock never lasts beyond its room.
 */
void Link_ResetStateAndClock(void)
{
    ObjState[Link_Id] = 0;
    InvClock = 0;
}

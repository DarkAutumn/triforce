/* bank2/demo-tables-init.c: asm/bank2/demo-tables-init.asm as pseudo-C.
 *
 * The init subphases of mode 0's two demo phases. Title: clear the screen; queue the palette and reset
 * the demo's variables; request the song and the name tables. Story: clear; palette and variables; the
 * name tables, with the scroll at $10 and the base name table switched. The tables of the file (title
 * sprites, line flags, item lists, story text, palettes) are data and are not written here.
 */
#include "../zelda.h"

/* The demo's variables: four blocks of 11 bytes, the object-slot arrays at $0412, $041F, $0437 and $0444
 * as far as slot $0A. Between them they hold every counter of the title (TriforceGlowTimer,
 * IsWaterfallInitialized and the wave Ys, the fade's cycle and timer) and of the story (the scroll's
 * counts and PPU addresses, DemoTimer, DemoItemIds). */
#define DemoVars0412        (&MEM[0x0412])
#define DemoVars041F        (&MEM[0x041F])
#define DemoVars0437        (&MEM[0x0437])
#define DemoVars0444        (&MEM[0x0444])
#define DemoVarsLast        0x0A

#define Unused0300          MEM[0x0300]  /* a byte no code reads */
#define PaletteRecordEnd    0x23    /* offset of the record's end marker: 3 header bytes, 32 colours */
#define ParadeLastSlot      0x0A    /* object slots $01-$0A carry the story's item parade */
#define ObjState_Free       0xFF    /* a parade slot with nothing in it */

#define Song_Demo           0x80    /* SongRequest: the title and story song */
#define TileBuf_StoryTiles  0x02    /* Transfer_StoryTileAttrBuf */
#define TileBuf_GameTitle   0x10    /* Transfer_GameTitleBuf */
#define StoryStartVScroll   0x10

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Init_ClearArtifacts  bank 2 $94E7                         asm:Mode0Demo_Init_ClearArtifacts
 * Init subphase 0 of both demo phases: hides sprites, clears the screen, then advances the subphase.
 */
void Mode0Demo_Init_ClearArtifacts(void)  /* clobbers X */
{
    Ppu_TurnOffVideoAndClearNameTables();
    Mode0Demo_IncSubphase();            /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_IncSubphase  bank 2 $94EA                                         asm:Mode0Demo_IncSubphase
 * Increments DemoSubphase and returns; shared tail of the demo init and animation subphases.
 */
void Mode0Demo_IncSubphase(void)
{
    DemoSubphase++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Init_TransferTitlePalette  bank 2 $9512             asm:Mode0Demo_Init_TransferTitlePalette
 * Title init subphase 1: queues the title palette, zeroes the demo variables, frees slots $01-$0A.
 */
void Mode0Demo_Init_TransferTitlePalette(void)  /* clobbers X */
{
    Unused0300 = PaletteRecordEnd;      /* a dead store */
    DynTileBufLen = PaletteRecordEnd;
    for (s8 i = PaletteRecordEnd; i >= 0; i--)
        DynTileBuf[i] = Title_PaletteTransferRecord[i];

    DemoLineTextIndex = 0;
    DemoItemRow = 0;
    for (s8 i = DemoVarsLast; i >= 0; i--) {
        DemoVars0412[i] = 0;
        DemoVars041F[i] = 0;
        DemoVars0437[i] = 0;
    }
    for (u8 slot = ParadeLastSlot; slot != 0; slot--)
        ObjState[slot] = ObjState_Free;
    Mode0Demo_IncSubphase();
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Init_PlayTitleSong  bank 2 $9545                           asm:Mode0Demo_Init_PlayTitleSong
 * Title init subphase 2: requests the title song ($80) and the title name tables (selector $10).
 */
void Mode0Demo_Init_PlayTitleSong(void)
{
    SongRequest = Song_Demo;
    Mode0Demo_Init_End(TileBuf_GameTitle);
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Init_TransferStoryPalette  bank 2 $9573             asm:Mode0Demo_Init_TransferStoryPalette
 * Story init subphase 1: queues the story palette and zeroes the demo variables.
 */
void Mode0Demo_Init_TransferStoryPalette(void)  /* clobbers X */
{
    Unused0300 = PaletteRecordEnd;      /* a dead store */
    DynTileBufLen = PaletteRecordEnd;
    for (s8 i = PaletteRecordEnd; i >= 0; i--)
        DynTileBuf[i] = Demo_StoryPaletteTransferRecord[i];

    for (s8 i = DemoVarsLast; i >= 0; i--) {
        DemoVars0412[i] = 0;
        DemoVars041F[i] = 0;
        DemoVars0437[i] = 0;
        DemoVars0444[i] = 0;
    }
    Mode0Demo_IncSubphase();
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Init_TransferStoryTiles  bank 2 $959A                 asm:Mode0Demo_Init_TransferStoryTiles
 * Story init subphase 2: switches the base name table, sets CurVScroll = $10, cues the story tiles.
 */
void Mode0Demo_Init_TransferStoryTiles(void)
{
    SwitchNameTablesReq++;
    CurVScroll = StoryStartVScroll;
    Mode0Demo_Init_End(TileBuf_StoryTiles);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Init_End  bank 2 $95A2                                               asm:Mode0Demo_Init_End
 * Shared end of both demo inits: A = TileBufSelector to cue; resets DemoSubphase, sets IsUpdatingMode.
 */
void Mode0Demo_Init_End(u8 selector /*A*/)
{
    TileBufSelector = selector;
    DemoSubphase = 0;
    IsUpdatingMode++;                   /* the update (the animation) runs from the next frame */
}

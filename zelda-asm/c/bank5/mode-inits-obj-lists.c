/* bank5/mode-inits-obj-lists.c: src/bank5/mode-inits-obj-lists.asm as pseudo-C.
 *
 * The init routines of modes 8 (the continue menu), $D (save) and $10 (stairs). The rest of the file is
 * data: the monster spawn position lists, Link's walk-in distances through a dungeon door and the room
 * monster lists (zelda.h declares them).
 */
#include "../zelda.h"

/* TileBufSelector 4: Transfer_Mode8TextBuf, the text and attributes of the mode 8 menu. */
#define TileBuf_Mode8Text       0x04

/* Mode $10: the tile under Link that is a cave or dungeon entrance (the black opening); the walk down
 * into it is $10 pixels. */
#define EntranceTile            0x24
#define StairsWalkLength        0x10
#define Sfx_Stairs              0x08

/* ------------------------------------------------------------------------------------------------
 * Mode8Continue_Init  bank 5 $8600                                             asm:Mode8Continue_Init
 * Mode 8 (continue/save/retry menu) init: blanks the screen, then cues the menu text.
 *
 * Submode 0 clears UndergroundExitType and the name tables, cues the level palettes (which advances the
 * submode) and clears the room history. The next frame cues the menu text and starts the mode's update.
 */
void Mode8Continue_Init(void)
{
    Ppu_TurnOffAllVideo();
    if (GameSubmode == 0) {
        UndergroundExitType = 0;    /* Link is no longer leaving a cave, cellar or dungeon */
        Ppu_TurnOffVideoAndClearNameTables();
        Palette_PatchLinkColorAndCueLevelPalettes();
        RoomHistory_Clear();
        return;
    }
    TileBufSelector = TileBuf_Mode8Text;
    Mode_BeginUpdate();
}

/* ------------------------------------------------------------------------------------------------
 * ModeDSave_Init  bank 5 $861A                                                     asm:ModeDSave_Init
 * Mode $D (save) init: blanks the screen and makes sure save RAM is formatted.
 *
 * When save RAM had to be cleared (its markers were missing) the game restarts through the reset handler
 * instead of saving.
 */
void ModeDSave_Init(void)
{
    Ppu_TurnOffVideoAndClearNameTables();
    if (Save_InitSaveRam()) {
        Reset_Handler();
        return;
    }
    Mode_BeginUpdate();
}

/* ------------------------------------------------------------------------------------------------
 * Mode10Stairs_Init  bank 5 $8628                                               asm:Mode10Stairs_Init
 * Mode $10 (stairs) init: if Link stands on an entrance tile, starts the walk down into it.
 *
 * On any other tile (stairs) nothing is set up and the mode's update ends at once. Clearing
 * SongEnvelopeSelector is heard nowhere: the entrance tile is under Link only in the overworld, where
 * Warp_StartStairsMode has silenced all sound before this mode.
 */
void Mode10Stairs_Init(void)
{
    if (Tile_GetUnderObj(Link_Id) == EntranceTile) {
        SongEnvelopeSelector = 0;
        EffectRequest = Sfx_Stairs;
        StairsTargetY = ObjY[Link_Id] + StairsWalkLength;
    }
    IsUpdatingMode++;
}

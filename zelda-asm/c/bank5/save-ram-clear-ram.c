/* bank5/save-ram-clear-ram.c: asm/bank5/save-ram-clear-ram.asm as pseudo-C.
 *
 * Power-on memory setup: zeroing the working part of save RAM when it carries no valid markers, and
 * clearing the console RAM with the few starting values that are not 0 (the random number seed, the first
 * screen-edge spawn cell, the two menu options).
 */
#include "../zelda.h"

/* Save RAM counts as initialized when both markers hold these values (they are not written here). */
#define SaveRamBeginMarker  0x5A
#define SaveRamEndMarker    0xA5
#define SaveSlotCount       3
#define FileBCommitted      0xFF    /* no copy of file B to file A pending */

/* Save_InitSaveRam clears $6530 (PlayAreaTiles) up to the end of cartridge RAM. */
#define ClearPtr            0x00    /* [00:01]: left at $8000 */
#define SaveRamClearStart   0x6530
#define SaveRamClearEnd     0x8000

/* Reset_ClearRam: $0300-$07FE and $00-$EF are cleared. */
#define ClearLastPage       0x07
#define ClearLastLow        0xFE
#define ZeroPageClearLast   0xEF
#define FirstEdgeSpawnCell  0x40    /* also the seed of the random number register */

/* ------------------------------------------------------------------------------------------------
 * Save_InitSaveRam  bank 5 $B4AC                                                 asm:Save_InitSaveRam
 * Zeroes save RAM from $6530 up when its two validity markers are missing.
 *
 * Returns true when it cleared. The cleared range holds the play area tiles, the level block and level
 * info copies and the RAM copy of the common code; the saved files below $6530 are not zeroed, only their
 * three IsSaveFileBCommitted bytes are set.
 */
bool Save_InitSaveRam(void)
{
    if (SaveRamBegin == SaveRamBeginMarker && SaveRamEnd == SaveRamEndMarker)
        return false;
    for (int slot = 0; slot < SaveSlotCount; slot++)
        IsSaveFileBCommitted[slot] = FileBCommitted;
    for (u16 at = SaveRamClearStart; at != SaveRamClearEnd; at++)
        MEM[at] = 0;
    SetW16(ClearPtr, SaveRamClearEnd);  /* left behind as the asm leaves it */
    return true;
}

/* ------------------------------------------------------------------------------------------------
 * Reset_ClearRam  bank 5 $B4E8                                                     asm:Reset_ClearRam
 * Clears the console RAM at reset and sets the few variables that do not start at 0.
 *
 * Random is the first byte of the 13-byte random shift register; the other 12 are 0 after this, so the
 * random sequence starts from the same state at every reset. Not cleared: $F0-$F2, $F4
 * (IsGameInitialized), $F8-$FF (controller state, scroll values and PPU register copies), pages 1 and 2
 * (stack, sprites) and $07FF.
 */
void Reset_ClearRam(void)
{
    Util_ClearRam0300UpTo(ClearLastPage, ClearLastLow);
    ReturnToBank4 = 0;
    HasCommonPatterns = 0;
    HasDemoPatterns = 0;
    IsScrollMirroringSet = 0;
    u8 at = ZeroPageClearLast;
    do
        MEM[at] = 0;    /* $EF down to $00 */
    while (at-- != 0);

    /* The first search for a screen-edge cell to spawn a monster from starts at this cell. */
    CurEdgeSpawnCell = FirstEdgeSpawnCell;
    Random[0] = FirstEdgeSpawnCell;

    /* The file menu's Register and Eliminate options are always on. */
    IsRegisterSaveFileOptionEnabled = 1;
    IsEliminateSaveFileOptionEnabled = 1;
}

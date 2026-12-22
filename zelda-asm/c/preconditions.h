/* preconditions.h: conditions the game always keeps and some routines rely on, written as C. A routine's
 * preconditions are listed in accepted.tsv (kind `domain`); the proof does not count a swept or forced case
 * that breaks one (a played case that breaks one is a failure: the game left the domain itself).
 */
#ifndef ZELDA_PRECONDITIONS_H
#define ZELDA_PRECONDITIONS_H

#include "zelda.h"

/* The transfer records at `ptr` end (a first byte with bit 7 set) without leaving the memory the buffer is
 * in: page 2 to $07FF of RAM (DynTileBuf is at $0302), cartridge RAM, or the ROM of bank 6. Record: PPU
 * address high, low, control (bit 6 one repeated byte, bits 5-0 count, 0 = 64), then the data. */
static inline bool Transfer_RecordsEndInPlace(u16 ptr)
{
    u16 start = ptr < 0x0800 ? 0x0200 : ptr < 0x6000 ? 0xFFFF : ptr < 0x8000 ? 0x6000 : 0x8000;
    u16 end = ptr < 0x0800 ? 0x0800 : ptr < 0x8000 ? 0x8000 : 0xC000;
    if (ptr < start || ptr >= end)
        return false;
    for (int records = 0; records < 256; records++) {
        if (MEM[ptr] & 0x80)
            return true;
        if (ptr + 3 > end)
            return false;
        u8 control = MEM[(u16)(ptr + 2)];
        u16 count = (control & 0x3F) ? (control & 0x3F) : 64;
        ptr += 3 + ((control & 0x40) ? 1 : count);
        if (ptr >= end)
            return false;
    }
    return false;
}

/* Every entry of RoomLayout_ColumnDirectoryOW (the 16 column heap addresses, a RAM copy of the level data)
 * points into the ROM of bank 5, where the heaps are (RoomLayout_PatchColumnDirectoryForCellar writes entry 0
 * with the overworld heap 0 or the cellar heap). */
static inline bool RoomLayout_ColumnDirectoryInBank5(void)
{
    for (int heap = 0; heap < 16; heap++) {
        u16 addr = W16((u16)(RoomLayout_ColumnDirectoryOW - MEM + 2 * heap));
        if (addr < 0x8000 || addr >= 0xC000)
            return false;
    }
    return true;
}

/* The story demo's item parade has a slot to give: one of object slots $01-$0A is not shown (ObjState not 0).
 * Demo_SpawnLineItems searches down from slot $0A with no end, and the right-hand item takes the slot below the
 * one found (below slot 1, Link's slot 0); the parade's rows scroll off (Demo_FreeScrolledOffObjects) well before
 * ten slots are in use. */
static inline bool Demo_ParadeHasFreeSlot(void)
{
    for (int slot = 0x0A; slot >= 1; slot--) {
        if (ObjState[slot] != 0)
            return true;
    }
    return false;
}

#endif

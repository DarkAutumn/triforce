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

/* The same at the entry of the story's scrolling step, which first frees the objects that have scrolled off
 * (ObjY $F0; Demo_FreeScrolledOffObjects) and then may put a new row in: a slot is free or about to be. */
static inline bool Demo_ParadeWillHaveFreeSlot(void)
{
    for (int slot = 0x0A; slot >= 1; slot--) {
        if (ObjState[slot] != 0 || ObjY[slot] == 0xF0)
            return true;
    }
    return false;
}

/* Save_FileAAddressSets, the table of the save files' addresses in the common code's RAM copy, holds what the ROM
 * holds: per slot the items block ($601A, $28 bytes a slot), the world flags ($6092, $180 a slot), the name
 * ($6002, 8 a slot) and four single bytes ($6512, $6515, $6518, $651B, one a slot). Nothing writes the table
 * after Bank_CopyCommonCodeToRam; with any other address a routine that writes through it writes the stack, the
 * zero page or the code. */
static inline bool Save_FileAAddressSetsIntact(void)
{
    static const u16 first[7] = { 0x601A, 0x6092, 0x6002, 0x6512, 0x6515, 0x6518, 0x651B };
    static const u16 step[7] = { 0x28, 0x180, 8, 1, 1, 1, 1 };
    for (int slot = 0; slot < 3; slot++) {
        for (int i = 0; i < 7; i++) {
            const u8 *entry = &MEM[0x6DC7 + slot * 14 + i * 2];
            if ((entry[0] | entry[1] << 8) != first[i] + slot * step[i])
                return false;
        }
    }
    return true;
}

/* [00]-[0D] hold the address set of CurSaveSlot's file A, as Save_FetchFileAAddressSet leaves it. */
static inline bool Save_FileAAddressSetFetched(void)
{
    if (CurSaveSlot > 2 || !Save_FileAAddressSetsIntact())
        return false;
    for (int i = 0; i < 14; i++) {
        if (MEM[i] != MEM[0x6DC7 + CurSaveSlot * 14 + i])
            return false;
    }
    return true;
}

/* [C0]-[CD] hold the address set of CurSaveSlot's file B, as Save_FetchFileBAddressSet leaves it: the items
 * block ($6898, $28 bytes a slot), the world flags ($6910, $180 a slot), the name ($6880, 8 a slot) and four
 * single bytes ($6D90, $6D93, $6D96, $6D99, one a slot). */
static inline bool Save_FileBAddressSetFetched(void)
{
    static const u16 first[7] = { 0x6898, 0x6910, 0x6880, 0x6D90, 0x6D93, 0x6D96, 0x6D99 };
    static const u16 step[7] = { 0x28, 0x180, 8, 1, 1, 1, 1 };
    if (CurSaveSlot > 2)
        return false;
    for (int i = 0; i < 7; i++) {
        if ((MEM[0xC0 + i * 2] | MEM[0xC1 + i * 2] << 8) != first[i] + CurSaveSlot * step[i])
            return false;
    }
    return true;
}

#endif

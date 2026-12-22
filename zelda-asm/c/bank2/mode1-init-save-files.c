/* bank2/mode1-init-save-files.c: asm/bank2/mode1-init-save-files.asm as pseudo-C.
 *
 * The file menu's init dispatch, and the save files' upkeep. A save slot has two files in cartridge RAM:
 * file A, the one that counts, and file B, the copy a save is first written to. A file is its name
 * (8 bytes), its items block ($28 bytes), its world flags ($180 bytes) and four single bytes (slot in
 * use, a byte with no use, death count, quest number); its checksum is the 16-bit sum of them all. A
 * file B written whole (not yet committed, checksum right) is copied over file A; a file A with a wrong
 * marker or checksum is erased.
 */
#include "../zelda.h"

/* Scratch bytes: the address sets (Save_FetchFileAAddressSet, Save_FetchFileBAddressSet) and the sums.
 * The two bytes of an items pointer serve as the world flags' count once the items are done. */
#define A_ItemsPtr          0x00    /* [00:01] */
#define A_WorldFlagsPtr     0x02    /* [02:03] */
#define A_NamePtr           0x04    /* [04:05] */
#define A_SlotActivePtr     0x06    /* [06:07] */
#define A_UnusedBytePtr     0x08    /* [08:09] */
#define A_DeathCountPtr     0x0A    /* [0A:0B] */
#define A_QuestPtr          0x0C    /* [0C:0D] */
#define A_ChecksumHi        Tmp[0x0E]
#define A_ChecksumLo        Tmp[0x0F]
#define B_ItemsPtr          0xC0    /* [C0:C1] ... as file A's, from $C0 */
#define B_WorldFlagsPtr     0xC2
#define B_NamePtr           0xC4
#define B_SlotActivePtr     0xC6
#define B_UnusedBytePtr     0xC8
#define B_DeathCountPtr     0xCA
#define B_QuestPtr          0xCC
#define B_ChecksumHi        MEM[0x00CE]
#define B_ChecksumLo        MEM[0x00CF]
/* What the count of the world flags leaves in the items pointer: low byte $FF, high byte 0. */
#define CountLeftLo         0xFF
#define CountLeftHi         0x00

/* asm:Save_FileBChecksums: 2 bytes a slot, in RAM that is also code (bank1/modeb-cave-save-sprites.c). */
#define FileBChecksums      (&MEM[0x6D9C])

#define SaveSlotCount       3
#define FileNameSize        8
#define FileItemsSize       0x28
#define FileWorldFlagsSize  0x180
#define FileOpenMarker      0x5A    /* SaveFileOpenMarkers: file A is whole */
#define FileCloseMarker     0xA5    /* SaveFileCloseMarkers */
#define FileBCommitted      0xFF    /* IsSaveFileBCommitted: nothing of file B waits to be copied */
#define FileBPending        0x00

/* ------------------------------------------------------------------------------------------------
 * Mode1Menu_Init_Full  bank 2 $A28A                                             asm:Mode1Menu_Init_Full
 * Mode 1 (file select) init: turns video off and runs the init step selected by GameSubmode.
 *
 * One step a frame: the files' check, the palettes, the menu's tiles, a line for each of the three
 * slots, the death counts.
 */
void Mode1Menu_Init_Full(void)  /* clobbers X */
{
    Ppu_TurnOffAllVideo();
    switch (TableJump(GameSubmode, Mode1Menu_Init_Full_JumpTable)) {
    case 0: Save_CommitOrRepairFiles();         break;
    case 1: Mode1Menu_Init_Sub1Palettes();      break;
    case 2: Mode1Menu_Init_Sub2Tiles();         break;
    case 3:
    case 4:
    case 5: Mode1Menu_Init_Sub3SlotLine();      break;  /* slot 0, 1, 2 */
    case 6: Mode1Menu_Init_Sub6DeathCounts();   break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Save_CommitOrRepairFiles  bank 2 $A2A0                                   asm:Save_CommitOrRepairFiles
 * For each save slot: commits a valid pending file B to file A, else reformats file A if damaged.
 *
 * Mode 0's update submode 1 (after Start on the title, after a save, after registering) and mode 1's
 * init submode 0. This is where a save interrupted by power off is finished or dropped.
 */
void Save_CommitOrRepairFiles(void)  /* clobbers X */
{
    Ppu_TurnOffAllVideo();
    CurSaveSlot = 0;
    do {
        u8 slot = CurSaveSlot;
        bool committed = false;
        if (IsSaveFileBCommitted[slot] == FileBPending) {
            Save_FetchFileBAddressSet();
            Save_CalcFileBChecksum();
            if (FileBChecksums[CurSaveSlot * 2] == B_ChecksumHi && FileBChecksums[CurSaveSlot * 2 + 1] == B_ChecksumLo) {
                Save_CopyFileBToFileA();
                committed = true;
            }
        }
        if (!committed) {
            Save_FetchFileAAddressSet();
            Save_CalcFileAChecksum();
            bool whole = SaveFileOpenMarkers[CurSaveSlot] == FileOpenMarker
                      && SaveFileCloseMarkers[CurSaveSlot] == FileCloseMarker
                      && SaveFileAChecksums[CurSaveSlot * 2] == A_ChecksumHi
                      && SaveFileAChecksums[CurSaveSlot * 2 + 1] == A_ChecksumLo;
            if (!whole) {
                Save_FetchFileAAddressSet();    /* the checksum used the pointers up */
                Save_FormatFileA();
            }
        }
        CurSaveSlot++;
    } while (CurSaveSlot != SaveSlotCount);
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Save_CalcFileAChecksum  bank 2 $A307                                       asm:Save_CalcFileAChecksum
 * Sums every byte of the current slot's file A into a 16-bit checksum.
 *
 * Uses the address set up: the items pointer becomes the count of the world flags and the world flags
 * pointer ends $180 on. Callers fetch the set again.
 */
void Save_CalcFileAChecksum(void)
{
    A_ChecksumHi = 0;
    A_ChecksumLo = 0;
    for (s8 i = FileNameSize - 1; i >= 0; i--)
        Save_AddToFileAChecksum(MEM[(u16)(W16(A_NamePtr) + i)]);
    for (s8 i = FileItemsSize - 1; i >= 0; i--)
        Save_AddToFileAChecksum(MEM[(u16)(W16(A_ItemsPtr) + i)]);
    for (u16 left = FileWorldFlagsSize; left != 0; left--) {
        Save_AddToFileAChecksum(MEM[W16(A_WorldFlagsPtr)]);
        SetW16(A_WorldFlagsPtr, W16(A_WorldFlagsPtr) + 1);
    }
    Tmp[A_ItemsPtr] = CountLeftLo;      /* left behind as the asm leaves them */
    Tmp[A_ItemsPtr + 1] = CountLeftHi;
    Save_AddToFileAChecksum(MEM[W16(A_SlotActivePtr)]);
    Save_AddToFileAChecksum(MEM[W16(A_UnusedBytePtr)]);
    Save_AddToFileAChecksum(MEM[W16(A_DeathCountPtr)]);
    Save_AddToFileAChecksum(MEM[W16(A_QuestPtr)]);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Save_AddToFileAChecksum  bank 2 $A351                                     asm:Save_AddToFileAChecksum
 * Adds A to the 16-bit sum at [0E] (high) and [0F] (low); also the tail of the routine above.
 */
void Save_AddToFileAChecksum(u8 value /*A*/)
{
    u16 sum = (u16)((A_ChecksumHi << 8 | A_ChecksumLo) + value);
    A_ChecksumLo = (u8)sum;
    A_ChecksumHi = sum >> 8;
}

/* ------------------------------------------------------------------------------------------------
 * Save_FormatFileA  bank 2 $A35D                                                   asm:Save_FormatFileA
 * Erases the current slot's file A and its slot info, then stores fresh markers and checksum.
 *
 * The slot's file B is marked committed too: a save of that slot still waiting to be copied is dropped.
 */
void Save_FormatFileA(void)  /* clobbers X */
{
    for (s8 i = FileNameSize - 1; i >= 0; i--)
        MEM[(u16)(W16(A_NamePtr) + i)] = Chr_Blank;
    for (s8 i = FileItemsSize - 1; i >= 0; i--)
        MEM[(u16)(W16(A_ItemsPtr) + i)] = 0;
    for (u16 left = FileWorldFlagsSize; left != 0; left--) {
        MEM[W16(A_WorldFlagsPtr)] = 0;
        SetW16(A_WorldFlagsPtr, W16(A_WorldFlagsPtr) + 1);
    }
    Tmp[A_ItemsPtr] = CountLeftLo;      /* left behind as the asm leaves them */
    Tmp[A_ItemsPtr + 1] = CountLeftHi;
    MEM[W16(A_SlotActivePtr)] = 0;
    MEM[W16(A_UnusedBytePtr)] = 0;
    MEM[W16(A_DeathCountPtr)] = 0;
    MEM[W16(A_QuestPtr)] = 0;
    Save_FetchFileAAddressSet();
    Save_CalcFileAChecksum();

    u8 slot = CurSaveSlot;
    IsSaveSlotActive[slot] = 0;         /* save slot info follows at once */
    QuestNumbers[slot] = 0;
    DeathCounts[slot] = 0;
    IsSaveFileBCommitted[slot] = FileBCommitted;
    SaveFileOpenMarkers[slot] = FileOpenMarker;
    SaveFileCloseMarkers[slot] = FileCloseMarker;
    SaveFileAChecksums[(u8)(slot * 2)] = A_ChecksumHi;
    SaveFileAChecksums[(u8)(slot * 2) + 1] = A_ChecksumLo;
}

/* ------------------------------------------------------------------------------------------------
 * Save_StoreFileBChecksumUncommitted  bank 2 $A3C8               asm:Save_StoreFileBChecksumUncommitted
 * Checksums the current slot's file B, stores the sum in Save_FileBChecksums and marks file B uncommitted.
 *
 * From here on the file B is whole and waits to be copied over file A (Save_CommitOrRepairFiles).
 */
void Save_StoreFileBChecksumUncommitted(void)
{
    Save_CalcFileBChecksum();
    u8 slot = CurSaveSlot;
    IsSaveFileBCommitted[slot] = FileBPending;
    FileBChecksums[(u8)(slot * 2)] = B_ChecksumHi;
    FileBChecksums[(u8)(slot * 2) + 1] = B_ChecksumLo;
}

/* ------------------------------------------------------------------------------------------------
 * Save_CalcFileBChecksum  bank 2 $A3E1                                       asm:Save_CalcFileBChecksum
 * Sums every byte of the current slot's file B into a 16-bit checksum.
 *
 * Uses the address set up, as Save_CalcFileAChecksum does.
 */
void Save_CalcFileBChecksum(void)
{
    B_ChecksumHi = 0;
    B_ChecksumLo = 0;
    for (s8 i = FileNameSize - 1; i >= 0; i--)
        Save_AddToFileBChecksum(MEM[(u16)(W16(B_NamePtr) + i)]);
    for (s8 i = FileItemsSize - 1; i >= 0; i--)
        Save_AddToFileBChecksum(MEM[(u16)(W16(B_ItemsPtr) + i)]);
    for (u16 left = FileWorldFlagsSize; left != 0; left--) {
        Save_AddToFileBChecksum(MEM[W16(B_WorldFlagsPtr)]);
        SetW16(B_WorldFlagsPtr, W16(B_WorldFlagsPtr) + 1);
    }
    MEM[B_ItemsPtr] = CountLeftLo;      /* left behind as the asm leaves them */
    MEM[B_ItemsPtr + 1] = CountLeftHi;
    Save_AddToFileBChecksum(MEM[W16(B_SlotActivePtr)]);
    Save_AddToFileBChecksum(MEM[W16(B_UnusedBytePtr)]);
    Save_AddToFileBChecksum(MEM[W16(B_DeathCountPtr)]);
    Save_AddToFileBChecksum(MEM[W16(B_QuestPtr)]);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Save_AddToFileBChecksum  bank 2 $A42B                                     asm:Save_AddToFileBChecksum
 * Adds A to the 16-bit sum at [CE] (high) and [CF] (low); also the tail of the routine above.
 */
void Save_AddToFileBChecksum(u8 value /*A*/)
{
    u16 sum = (u16)((B_ChecksumHi << 8 | B_ChecksumLo) + value);
    B_ChecksumLo = (u8)sum;
    B_ChecksumHi = sum >> 8;
}

/* ------------------------------------------------------------------------------------------------
 * Save_FormatFileB  bank 2 $A437                                                   asm:Save_FormatFileB
 * Erases the current slot's file B (name to spaces, the rest to 0) and marks it committed.
 *
 * The empty file's checksum is left at [CE:CF] and stored nowhere.
 */
void Save_FormatFileB(void)  /* clobbers X */
{
    for (s8 i = FileNameSize - 1; i >= 0; i--)
        MEM[(u16)(W16(B_NamePtr) + i)] = Chr_Blank;
    for (s8 i = FileItemsSize - 1; i >= 0; i--)
        MEM[(u16)(W16(B_ItemsPtr) + i)] = 0;
    for (u16 left = FileWorldFlagsSize; left != 0; left--) {
        MEM[W16(B_WorldFlagsPtr)] = 0;
        SetW16(B_WorldFlagsPtr, W16(B_WorldFlagsPtr) + 1);
    }
    MEM[B_ItemsPtr] = CountLeftLo;      /* left behind as the asm leaves them */
    MEM[B_ItemsPtr + 1] = CountLeftHi;
    MEM[W16(B_SlotActivePtr)] = 0;
    MEM[W16(B_UnusedBytePtr)] = 0;
    MEM[W16(B_DeathCountPtr)] = 0;
    MEM[W16(B_QuestPtr)] = 0;
    Save_FetchFileBAddressSet();
    Save_CalcFileBChecksum();
    IsSaveFileBCommitted[CurSaveSlot] = FileBCommitted;
}

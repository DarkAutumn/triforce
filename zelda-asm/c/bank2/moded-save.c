/* bank2/moded-save.c: asm/bank2/moded-save.asm as pseudo-C.
 *
 * Mode $D, the save, in three updates: the game's state is written to the slot's file B and its
 * checksum stored; file B is copied over file A; the mode is left for mode 0's check of the files. The
 * copy is guarded: file A's markers and checksum are zeroed first and written again last, so a copy cut
 * short by power off leaves a whole file B still waiting, and the next check of the files copies it
 * again.
 */
#include "../zelda.h"

/* Scratch bytes: the address sets of the slot's two files (Save_FetchFileAAddressSet,
 * Save_FetchFileBAddressSet), and one address into save slot info. */
#define A_ItemsPtr          0x00    /* [00:01] */
#define A_WorldFlagsPtr     0x02
#define A_NamePtr           0x04
#define A_SlotActivePtr     0x06
#define A_UnusedBytePtr     0x08
#define A_DeathCountPtr     0x0A
#define A_QuestPtr          0x0C
#define WorldFlagsPtr       0x0E    /* [0E:0F]: WorldFlags, the game's working copy */
#define B_ItemsPtr          0xC0    /* [C0:C1] ... as file A's, from $C0 */
#define B_WorldFlagsPtr     0xC2
#define B_NamePtr           0xC4
#define B_SlotActivePtr     0xC6
#define B_UnusedBytePtr     0xC8
#define B_DeathCountPtr     0xCA
#define B_QuestPtr          0xCC
#define B_ChecksumHi        MEM[0x00CE]
#define B_ChecksumLo        MEM[0x00CF]
#define SlotInfoPtr         0x0C    /* [0C:0D]: the slot's name or hearts in save slot info */
#define FullHearts          Tmp[0x0A]   /* scratch of the refill, over the low byte of A_DeathCountPtr */

/* asm:Save_FileBChecksums: 2 bytes a slot, in RAM that is also code (bank1/modeb-cave-save-sprites.c). */
#define FileBChecksums      (&MEM[0x6D9C])

#define FileNameSize        8
#define FileItemsSize       0x28
#define WorldFlagsEnd       0x07FF  /* the address after WorldFlags' last byte */
#define FileOpenMarker      0x5A    /* SaveFileOpenMarkers: file A is whole */
#define FileCloseMarker     0xA5    /* SaveFileCloseMarkers */
#define FileBCommitted      0xFF    /* IsSaveFileBCommitted: nothing of file B waits to be copied */
#define FileBPending        0x00
#define HeartContainersMask 0xF0    /* HeartValues: high nibble heart containers - 1, low nibble full hearts */
#define HeartPartial_Full   0xFF

/* ------------------------------------------------------------------------------------------------
 * ModeDSave_Update  bank 2 $A6AD                                                   asm:ModeDSave_Update
 * Mode $D (save) update: runs the handler selected by GameSubmode.
 */
void ModeDSave_Update(void)  /* clobbers X */
{
    switch (TableJump(GameSubmode, ModeDSave_Update_JumpTable)) {
    case 0: ModeDSave_Update_Sub0BuildFileB();  break;
    case 1: ModeDSave_Update_Sub1Commit();      break;
    case 2: ModeDSave_Update_Sub2Leave();       break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * ModeDSave_Update_Sub0BuildFileB  bank 2 $A6B8                     asm:ModeDSave_Update_Sub0BuildFileB
 * Mode $D submode 0: formats file B, copies the profile into it, checksums it, marks it uncommitted.
 *
 * The items block is copied before the hearts are refilled: the file keeps the hearts Link had, and only
 * the game's own state and the menu's SaveSlotHearts get all hearts full.
 */
void ModeDSave_Update_Sub0BuildFileB(void)  /* clobbers X */
{
    Save_FetchFileBAddressSet();
    Save_FormatFileB();
    Save_FetchFileBAddressSet();
    Save_FetchFileAAddressSet();        /* for WorldFlagsPtr alone */

    for (s8 i = FileItemsSize - 1; i >= 0; i--)
        MEM[(u16)(W16(B_ItemsPtr) + i)] = InvItems[i];
    MEM[W16(B_DeathCountPtr)] = DeathCounts[CurSaveSlot];
    MEM[W16(B_SlotActivePtr)] = 1;
    IsSaveSlotActive[CurSaveSlot] = 1;
    MEM[W16(B_QuestPtr)] = QuestNumbers[CurSaveSlot];
    Save_FetchSlotNameAddress();
    for (s8 i = FileNameSize - 1; i >= 0; i--)
        MEM[(u16)(W16(B_NamePtr) + i)] = MEM[(u16)(W16(SlotInfoPtr) + i)];

    /* As many full hearts as heart containers. */
    u8 containers = HeartValues & HeartContainersMask;
    FullHearts = containers >> 4;
    HeartValues = containers | FullHearts;
    HeartPartial = HeartPartial_Full;
    Save_StoreSlotHearts();

    do {
        MEM[W16(B_WorldFlagsPtr)] = MEM[W16(WorldFlagsPtr)];
        SetW16(B_WorldFlagsPtr, W16(B_WorldFlagsPtr) + 1);
        SetW16(WorldFlagsPtr, W16(WorldFlagsPtr) + 1);
    } while (W16(WorldFlagsPtr) != WorldFlagsEnd);
    Save_FetchFileBAddressSet();
    Save_StoreFileBChecksumUncommitted();
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * ModeDSave_Update_Sub1Commit  bank 2 $A734                             asm:ModeDSave_Update_Sub1Commit
 * Mode $D submode 1: if file B is pending and its checksum matches, copies it over file A.
 *
 * A file B whose checksum does not match is dropped: marked committed, not copied. Submode 0 has just
 * stored the checksum, so that needs file B to have changed since.
 */
void ModeDSave_Update_Sub1Commit(void)  /* clobbers X */
{
    if (IsSaveFileBCommitted[CurSaveSlot] == FileBPending) {
        Save_FetchFileBAddressSet();
        Save_CalcFileBChecksum();
        u8 entry = CurSaveSlot * 2;
        if (FileBChecksums[entry] == B_ChecksumHi && FileBChecksums[(u8)(entry + 1)] == B_ChecksumLo)
            Save_CopyFileBToFileA();
        else
            IsSaveFileBCommitted[CurSaveSlot] = FileBCommitted;
    }
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Save_CopyFileBToFileA  bank 2 $A764                                         asm:Save_CopyFileBToFileA
 * Copies the current slot's file B over file A and its slot info, then marks file B committed.
 *
 * The world flags are counted by the pointer to the game's WorldFlags, which runs from its start to
 * its end beside the two files' pointers and is used for nothing else here.
 */
void Save_CopyFileBToFileA(void)  /* clobbers X */
{
    u8 slot = CurSaveSlot;
    u8 entry = slot * 2;
    SaveFileOpenMarkers[slot] = 0;      /* file A is not whole while it is written */
    SaveFileCloseMarkers[slot] = 0;
    SaveFileAChecksums[entry] = 0;
    SaveFileAChecksums[(u8)(entry + 1)] = 0;
    Save_FetchFileBAddressSet();
    Save_FetchFileAAddressSet();

    for (s8 i = FileItemsSize - 1; i >= 0; i--)
        MEM[(u16)(W16(A_ItemsPtr) + i)] = MEM[(u16)(W16(B_ItemsPtr) + i)];
    MEM[W16(A_SlotActivePtr)] = MEM[W16(B_SlotActivePtr)];
    MEM[W16(A_UnusedBytePtr)] = MEM[W16(B_UnusedBytePtr)];
    MEM[W16(A_DeathCountPtr)] = MEM[W16(B_DeathCountPtr)];
    MEM[W16(A_QuestPtr)] = MEM[W16(B_QuestPtr)];

    /* Save slot info takes the three bytes from file A. */
    u8 active = MEM[W16(A_SlotActivePtr)];
    u8 deaths = MEM[W16(A_DeathCountPtr)];
    u8 quest = MEM[W16(A_QuestPtr)];
    QuestNumbers[CurSaveSlot] = quest;
    DeathCounts[CurSaveSlot] = deaths;
    IsSaveSlotActive[CurSaveSlot] = active;

    for (s8 i = FileNameSize - 1; i >= 0; i--)
        MEM[(u16)(W16(A_NamePtr) + i)] = MEM[(u16)(W16(B_NamePtr) + i)];
    do {
        MEM[W16(A_WorldFlagsPtr)] = MEM[W16(B_WorldFlagsPtr)];
        SetW16(A_WorldFlagsPtr, W16(A_WorldFlagsPtr) + 1);
        SetW16(B_WorldFlagsPtr, W16(B_WorldFlagsPtr) + 1);
        SetW16(WorldFlagsPtr, W16(WorldFlagsPtr) + 1);
    } while (W16(WorldFlagsPtr) != WorldFlagsEnd);

    slot = CurSaveSlot;
    entry = slot * 2;
    SaveFileOpenMarkers[slot] = FileOpenMarker;
    SaveFileCloseMarkers[slot] = FileCloseMarker;
    SaveFileAChecksums[entry] = FileBChecksums[entry];
    SaveFileAChecksums[(u8)(entry + 1)] = FileBChecksums[(u8)(entry + 1)];
    IsSaveFileBCommitted[CurSaveSlot] = FileBCommitted;
}

/* ------------------------------------------------------------------------------------------------
 * ModeDSave_Update_Sub2Leave  bank 2 $A803                               asm:ModeDSave_Update_Sub2Leave
 * Mode $D submode 2: goes to mode 0 submode 1 (the save-file validation pass), still updating.
 *
 * Also how mode $E leaves (ModeERegister_Update).
 */
void ModeDSave_Update_Sub2Leave(void)
{
    GameMode = Mode_Demo;
    GameSubmode = 1;                    /* Save_CommitOrRepairFiles */
}

/* ------------------------------------------------------------------------------------------------
 * Save_FetchSlotNameAddress  bank 2 $A80C                                 asm:Save_FetchSlotNameAddress
 * Points [0C:0D] at the current save slot's name in SaveSlotNames.
 */
void Save_FetchSlotNameAddress(void)
{
    Tmp[SlotInfoPtr] = Save_SlotNameAddrsLo[CurSaveSlot];
    Tmp[SlotInfoPtr + 1] = Save_SlotNameAddrsHi[CurSaveSlot];
}

/* ------------------------------------------------------------------------------------------------
 * Save_StoreSlotHearts  bank 2 $A819                                           asm:Save_StoreSlotHearts
 * Copies HeartValues and HeartPartial to the current save slot's entry in SaveSlotHearts.
 */
void Save_StoreSlotHearts(void)
{
    Tmp[SlotInfoPtr] = Save_SlotHeartsAddrsLo[CurSaveSlot];
    Tmp[SlotInfoPtr + 1] = Save_SlotHeartsAddrsHi[CurSaveSlot];
    MEM[(u16)(W16(SlotInfoPtr) + 1)] = HeartPartial;    /* the byte after HeartValues */
    MEM[W16(SlotInfoPtr)] = HeartValues;
}

/* bank2/register-eliminate-update.c: asm/bank2/register-eliminate-update.asm as pseudo-C.
 *
 * The updates of mode $E (register your name) and mode $F (elimination mode). In mode $E nothing is
 * kept until Start is pressed on the end option: then every slot's name goes to its save file B, and a
 * slot that was not in use and now has a name is registered. In mode $F Start on a slot deletes it at
 * once.
 */
#include "../zelda.h"

/* Scratch bytes: the address set of the slot's file B (Save_FetchFileBAddressSet) and one address of
 * Save_FetchSlotNameAddress. */
#define FileBItemsPtr       0xC0    /* [C0:C1] */
#define FileBNamePtr        0xC4    /* [C4:C5] */
#define FileBSlotActivePtr  0xC6    /* [C6:C7] */
#define FileBQuestPtr       0xCC    /* [CC:CD] */
#define SlotNamePtr         0x0C    /* [0C:0D]: the slot's name in SaveSlotNames */

/* asm:Save_FileBChecksums: 2 bytes a slot, in RAM that is also code (bank1/modeb-cave-save-sprites.c). */
#define FileBChecksums      (&MEM[0x6D9C])

#define SaveSlotCount       3
#define Slot_End            3       /* CurSaveSlot: the end option */
#define SlotNameLength      8
#define ZeldaNameLength     5
#define FileBCommitted      0xFF    /* IsSaveFileBCommitted: no copy of file B to file A pending */

/* A new file's items block. */
#define FileHeartsOffset    0x18    /* HeartValues; HeartPartial follows it */
#define FileMaxBombsOffset  0x25
#define NewFileHearts       0x22    /* 3 heart containers, 3 hearts */
#define NewFileHeartPartial 0xFF    /* the last heart full */
#define NewFileMaxBombs     8
#define Quest_Second        1

#define Sample_Hurt         0x08    /* SampleRequest */
#define BlankNameBufSize    5

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_Update  bank 2 $9EF0                                           asm:ModeERegister_Update
 * Mode $E update: Start on "End" writes the new names to the save files; otherwise runs name entry.
 *
 * A slot is registered when it was not in use and its name has a character that is not a space: its
 * file B gets three hearts, room for 8 bombs, the in-use flag and a checksum, and is marked not yet
 * copied to file A. A name that starts with ZELDA (5 characters; the rest are not looked at) starts the
 * second quest. The mode is left through mode 0's submode 1, which copies each such file B to file A.
 */
void ModeERegister_Update(void)  /* clobbers X */
{
    bool start = ButtonsPressed[Controller_1] & Button_Start;
    if (!(start && CurSaveSlot == Slot_End)) {
        if (CurSaveSlot != Slot_End)
            ModeERegister_HandleDirections();
        ModeERegister_CycleSlotOnSelect();
        ModeERegister_WriteNameCursorSprite();
        ModeERegister_WriteCharBoardCursorSprite();
        ModeERegister_HandleAOrB();
        return;
    }

    CurTune1 = 0;                       /* silences the tune on square 1 */
    SaveFileNameOffset = 0;
    SaveSlotNameOffset = 0;
    CurSaveSlot = 0;
    do {
        u8 slot = CurSaveSlot;
        IsSaveFileBCommitted[slot] = FileBCommitted;
        IsFileBReadyToSave = 0;
        FileBChecksums[slot * 2] = 0;
        FileBChecksums[slot * 2 + 1] = 0;
        Save_FetchFileBAddressSet();

        do {
            u8 character = SaveSlotNames[SaveSlotNameOffset];
            MEM[(u16)(W16(FileBNamePtr) + SaveFileNameOffset)] = character;
            if (character != Chr_Blank && !IsSaveSlotActive[slot]) {
                /* A new file (asm: set up again at every character that is not a space). */
                u16 items = W16(FileBItemsPtr);
                MEM[(u16)(items + FileHeartsOffset)] = NewFileHearts;
                MEM[(u16)(items + FileHeartsOffset + 1)] = NewFileHeartPartial;
                MEM[(u16)(items + FileMaxBombsOffset)] = NewFileMaxBombs;

                u8 matched = 0;
                while (matched < ZeldaNameLength
                       && SaveSlotNames[(u8)(slot * SlotNameLength + matched)] == ModeERegister_ZeldaNameChars[matched])
                    matched++;
                if (matched == ZeldaNameLength)
                    MEM[W16(FileBQuestPtr)] = Quest_Second;

                IsFileBReadyToSave = 1;
                MEM[W16(FileBSlotActivePtr)] = 1;
            }
            SaveSlotNameOffset++;
            SaveFileNameOffset++;
        } while (SaveFileNameOffset != SlotNameLength);
        SaveFileNameOffset = 0;

        if (IsFileBReadyToSave)
            Save_StoreFileBChecksumUncommitted();
        CurSaveSlot++;
    } while (CurSaveSlot != SaveSlotCount);

    IsFileBReadyToSave = 0;
    CurSaveSlot = 0;
    ModeERegister_ResetNameInput(0);
    IsUpdatingMode = 1;
    ModeDSave_Update_Sub2Leave();       /* to mode 0, submode 1 */
}

/* ------------------------------------------------------------------------------------------------
 * ModeFEliminate_Update  bank 2 $9FC5                                         asm:ModeFEliminate_Update
 * Mode $F update: Start deletes the chosen slot or, on "End", goes to mode $E; else handles Select.
 *
 * asm: CMP #$10 on all of ButtonsPressed: Start counts only when no other button went down with it.
 */
void ModeFEliminate_Update(void)  /* clobbers X */
{
    if (ButtonsPressed[Controller_1] != Button_Start) {
        ModeERegister_CycleSlotOnSelect();
        return;
    }
    if (CurSaveSlot != Slot_End) {
        ModeFEliminate_DeleteSlot();    /* asm: a branch to it */
        return;
    }
    GameMode = Mode_Register;
    IsUpdatingMode = 0;
    GameSubmode = 0;
    ModeERegister_ResetNameInput(0);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_ResetNameInput  bank 2 $9FDE                           asm:ModeERegister_ResetNameInput
 * Clears the name-entry state (CharBoardIndex, IsNameFieldInitialized, NameCharOffset); IN: A = 0.
 *
 * It stores whatever A holds; every caller comes with 0.
 */
void ModeERegister_ResetNameInput(u8 zero /*A*/)
{
    CharBoardIndex = zero;
    IsNameFieldInitialized = zero;
    NameCharOffset = zero;
}

/* ------------------------------------------------------------------------------------------------
 * ModeFEliminate_DeleteSlot  bank 2 $9FE8                                 asm:ModeFEliminate_DeleteSlot
 * Eliminates the save slot CurSaveSlot: formats file A and blanks the name on screen and in slot info.
 */
void ModeFEliminate_DeleteSlot(void)  /* clobbers X */
{
    SampleRequest = Sample_Hurt;
    u8 from = ModeFEliminate_BlankNameBufEndOffsets[CurSaveSlot];
    for (s8 i = BlankNameBufSize - 1; i >= 0; i--)
        DynTileBuf[i] = ModeFEliminate_BlankNameTransferBufs[from--];
    Save_FetchFileAAddressSet();
    Save_FormatFileA();
    Save_FetchSlotNameAddress();
    for (s8 i = SlotNameLength - 1; i >= 0; i--)
        MEM[(u16)(W16(SlotNamePtr) + i)] = Chr_Blank;
}

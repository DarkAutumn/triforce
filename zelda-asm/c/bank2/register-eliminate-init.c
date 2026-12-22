/* bank2/register-eliminate-init.c: asm/bank2/register-eliminate-init.asm as pseudo-C.
 *
 * The screen of mode $E (register your name) and mode $F (elimination mode), built over five frames, one
 * submode a frame: the title text, the slot names and the end option, the character board, the palettes,
 * the cursors and the three Links. Both modes share the screen; it is laid out with mode $F's texts and
 * mode $E writes its own over them. Also the address set of a slot's save file B.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define FileBAddressSet     (&MEM[0x00C0])  /* [C0]..[CD]: 7 addresses into the slot's file B */
#define LinkSpritesX        Tmp[0x00]       /* Mode1Menu_WriteLinkSprites: X of the three Links */
#define LinkSpritesY        Tmp[0x01]       /* ... and the Y of the first */

#define AddressSetSize      0x0E
#define SaveSlotCount       3
#define Slot_End            3               /* CurSaveSlot: the end option */
#define SlotNameLength      8

#define TitleBufSize        0x1D            /* ModeFEliminate_TitleTransferBuf with its end marker */
#define TitleTextAt         7               /* in the record: 3 header bytes, 4 dashes */
#define TitlePatchSize      0x12
#define SlotTemplateSize    0x34            /* ModeFEliminate_SlotTemplateTransferBuf with its end marker */
#define SlotRecordSize      (3 + SlotNameLength)    /* a name's record: header, 8 tiles */
#define EndOptionPatchSize  0x0B

#define TileBuf_MenuPalettes 0x12           /* Transfer_MenuPalettesBuf */
#define TileBuf_CharBoard   0x16            /* Transfer_ModeEandFCharBoardBuf */
#define CursorColorByte     32              /* in Transfer_MenuPalettesBuf: colour 1 of sprite palette row 3 */
#define CursorColor_Register  0x15
#define CursorColor_Eliminate 0x30
#define HiddenSpriteY       0xF8
#define CharBoardCursorSprite 8             /* offset in Sprites of sprite 2 */
#define MenuLinksX          0x50
#define MenuLinksY          0x30

/* ------------------------------------------------------------------------------------------------
 * Save_FetchFileBAddressSet  bank 2 $9D2A                                 asm:Save_FetchFileBAddressSet
 * Copies the 14-byte file B pointer set of CurSaveSlot to [C0]..[CD].
 *
 * [C0:C1] items, [C2:C3] world flags, [C4:C5] name, [C6:C7] slot-in-use byte, [C8:C9] a byte with no
 * use, [CA:CB] death count, [CC:CD] quest number. No range check: CurSaveSlot is 0-2 here.
 */
void Save_FetchFileBAddressSet(void)  /* clobbers X */
{
    u8 set = AddressSetSize * CurSaveSlot;      /* asm: adds $0E per slot, from $FF + $0E */
    for (s8 i = AddressSetSize - 1; i >= 0; i--)
        FileBAddressSet[i] = Save_FileBAddressSets[(u8)(set + i)];
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_Init_Full  bank 2 $9E11                                     asm:ModeERegister_Init_Full
 * Init of modes $E and $F: builds the register/eliminate screen over 5 frames (GameSubmode 0-4).
 *
 * Entering either mode formats all three file B's (submode 0). Mode $E starts on the first slot not in
 * use, or on the end option when all three are; mode $F starts on slot 0.
 */
void ModeERegister_Init_Full(void)  /* clobbers X */
{
    CurSaveSlot = 0;
    ModeERegister_ResetNameInput(0);
    Ppu_TurnOffAllVideo();

    switch (GameSubmode) {
    case 0:
        Ppu_TurnOffVideoAndClearNameTables();
        do {
            Save_FetchFileBAddressSet();
            Save_FormatFileB();
            CurSaveSlot++;
        } while (CurSaveSlot != SaveSlotCount);
        CurSaveSlot = 0;

        /* The title: "ELIMINATION  MODE", or over it "REGISTER YOUR NAME". */
        for (s8 i = TitleBufSize - 1; i >= 0; i--)
            DynTileBuf[i] = ModeFEliminate_TitleTransferBuf[i];
        if (GameMode == Mode_Register) {
            for (u8 i = 0; i != TitlePatchSize; i++)
                DynTileBuf[TitleTextAt + i] = ModeERegister_TitlePatch[i];
        }
        DynTileBufLen = TitleBufSize;
        GameSubmode++;
        return;

    case 1: {
        /* The three names, each in its record, and "ELIMINATION END" or "REGISTER    END". */
        for (s8 i = SlotTemplateSize - 1; i >= 0; i--)
            DynTileBuf[i] = ModeFEliminate_SlotTemplateTransferBuf[i];
        u8 at = 0;
        for (u8 slot = 0; slot != SaveSlotCount; slot++) {
            for (u8 i = 0; i != SlotNameLength; i++)
                DynTileBuf[3 + at + i] = SaveSlotNames[slot * SlotNameLength + i];
            at += SlotRecordSize;
        }
        if (GameMode == Mode_Register) {
            for (u8 i = 0; i != EndOptionPatchSize; i++)
                DynTileBuf[3 + at + i] = ModeERegister_EndOptionPatch[i];
        }
        DynTileBufLen = SlotTemplateSize;
        GameSubmode++;
        return;
    }

    case 2:
        TileBufSelector = TileBuf_CharBoard;
        GameSubmode++;
        return;

    case 3:
        /* The cursors' colour, written into the palettes' buffer (a RAM copy) before it is sent. */
        Transfer_MenuPalettesBuf[CursorColorByte] =
            GameMode == Mode_Eliminate ? CursorColor_Eliminate : CursorColor_Register;
        TileBufSelector = TileBuf_MenuPalettes;
        GameSubmode++;
        return;
    }

    /* Submode 4 (asm: any other value). */
    if (GameMode != Mode_Eliminate) {
        /* The first slot not in use; IsSaveSlotActive[3] is the Register option's byte, always 1, so
         * with all three in use the search ends on the end option. */
        u8 slot = 0;
        while (slot != Slot_End && IsSaveSlotActive[slot] != 0)
            slot++;
        CurSaveSlot = slot;
    }
    ModeERegister_SetUpCursorSprites();
    if (CurSaveSlot == Slot_End)
        Sprites[CharBoardCursorSprite + Sprite_Y] = HiddenSpriteY;
    LinkSpritesX = MenuLinksX;
    LinkSpritesY = MenuLinksY;
    IsUpdatingMode++;
    Mode1Menu_WriteLinkSprites();
}

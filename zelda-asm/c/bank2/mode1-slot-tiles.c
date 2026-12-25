/* bank2/mode1-slot-tiles.c: asm/bank2/mode1-slot-tiles.asm as pseudo-C.
 *
 * The file menu's screen, built one step a frame after the files' check: the palettes with each slot's
 * tunic colour, the menu's fixed tiles, a line of name and hearts for each of the three slots, and the
 * death counts. The last step puts the cursor on the first slot in use and starts the update.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define ItemsPtr            0x00         /* [00:01]: slot 0's items block in file A; the others follow it */
#define HeartValuesArg      Tmp[0x0E]    /* Text_FormatHeartRows: the hearts byte */
#define HeartPartialArg     Tmp[0x0F]    /* ... and the partial heart */
#define DeathsSlot          Tmp[0x0A]    /* Mode1Menu_Init_Sub6DeathCounts: the slot */
#define DeathsBufOffset     Tmp[0x0B]    /* ... and where its three characters go in DynTileBuf */
#define DecimalChars        (&Tmp[0x01]) /* Text_FormatDecimalByte's three characters */

#define SaveSlotCount       3
#define FileItemsSize       0x28
#define FileRingOffset      0x0B         /* InvRing in an items block */
#define TunicColorByte      20           /* in Transfer_MenuPalettesBuf: colour 1 of sprite palette row 0 */
#define PaletteRowSize      4
#define TileBuf_MenuPalettes 0x12        /* Transfer_MenuPalettesBuf */
#define TileBuf_Mode1Tiles  0x14         /* Transfer_Mode1TilesBuf */
#define RoomHistoryCleared  5            /* entries 0-4 */

#define SlotLineBufSize     0x20         /* Mode1Menu_SlotLineTransferBuf with its end marker */
#define SlotLineStep        0x60         /* three name table rows a slot */
#define Line_Row1AddrHi     0            /* offsets in the buffer: the first record's PPU address, */
#define Line_Row1AddrLo     1
#define Line_Name           3            /* its name tiles, */
#define Line_Hearts         0x0C         /* its heart tiles, */
#define Line_Row2AddrHi     20           /* and the second record's address */
#define Line_Row2AddrLo     21
#define SlotNameLength      8

#define DeathCountsBufSize  0x13         /* Mode1Menu_DeathCountsTransferBuf with its end marker */
#define DeathsFirstOffset   3
#define DeathsRecordSize    6
#define RoomId_None         0xFF         /* LevelEntranceRoomId: start in the level's start room */

/* ------------------------------------------------------------------------------------------------
 * Mode1Menu_Init_Sub1Palettes  bank 2 $A47F                             asm:Mode1Menu_Init_Sub1Palettes
 * Mode 1 init submode 1: puts each slot's tunic colour in the menu palettes and queues their transfer.
 *
 * Each slot's Link wears the colour of the ring in its file. Entering the menu also forgets the room
 * tile object, IsSwordShotForced and five entries of the room history.
 */
void Mode1Menu_Init_Sub1Palettes(void)  /* clobbers X */
{
    CurSaveSlot = 0;                    /* also for the three slot line steps that follow */
    Save_FetchFileAAddressSet();
    u8 ring_at = FileRingOffset;
    for (u8 row = 0; row < SaveSlotCount * PaletteRowSize; row += PaletteRowSize) {
        u8 ring = MEM[(u16)(W16(ItemsPtr) + ring_at)];
        Transfer_MenuPalettesBuf[TunicColorByte + row] = Mode1Menu_LinkTunicColors[ring];
        ring_at += FileItemsSize;
    }
    Room_ResetTileObjInfo();
    TileBufSelector = TileBuf_MenuPalettes;
    GameSubmode++;
    Ppu_TurnOffVideoAndClearNameTables();
    IsSwordShotForced = 0;
    for (s8 i = RoomHistoryCleared - 1; i >= 0; i--)
        RoomHistory[i] = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Mode1Menu_Init_Sub2Tiles  bank 2 $A4BD                                   asm:Mode1Menu_Init_Sub2Tiles
 * Mode 1 init submode 2: queues the transfer of tile buffer $14 (the file menu's static tiles).
 */
void Mode1Menu_Init_Sub2Tiles(void)
{
    TileBufSelector = TileBuf_Mode1Tiles;
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode1Menu_Init_Sub3SlotLine  bank 2 $A4C4                             asm:Mode1Menu_Init_Sub3SlotLine
 * Mode 1 init submodes 3-5: builds the menu line (name, hearts) of save slot CurSaveSlot.
 *
 * The template's two PPU addresses are moved down three rows, once more than the slot's number. The
 * carry into the high byte is the second row's (asm: ADC #$00 after the add of DynTileBuf+21) and both
 * records take that high byte; the two low bytes cross a page on the same step.
 */
void Mode1Menu_Init_Sub3SlotLine(void)  /* clobbers X */
{
    for (s8 i = SlotLineBufSize - 1; i >= 0; i--)
        DynTileBuf[i] = Mode1Menu_SlotLineTransferBuf[i];

    u8 steps_left = CurSaveSlot;
    do {
        DynTileBuf[Line_Row1AddrLo] += SlotLineStep;
        u16 row2 = DynTileBuf[Line_Row2AddrLo] + SlotLineStep;
        DynTileBuf[Line_Row2AddrLo] = (u8)row2;
        DynTileBuf[Line_Row1AddrHi] += row2 > 0xFF;
        DynTileBuf[Line_Row2AddrHi] = DynTileBuf[Line_Row1AddrHi];
        steps_left--;
    } while (!(steps_left & 0x80));

    u8 name = CurSaveSlot * SlotNameLength;
    for (u8 i = 0; i != SlotNameLength; i++)
        DynTileBuf[Line_Name + i] = SaveSlotNames[(u8)(name + i)];

    u8 hearts = CurSaveSlot * 2;
    HeartValuesArg = SaveSlotHearts[hearts];
    HeartPartialArg = SaveSlotHearts[(u8)(hearts + 1)];
    u8 row_counter;
    Text_FormatHeartRows(Line_Hearts, &row_counter);
    CurSaveSlot++;                      /* the next step builds the next slot's line */
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode1Menu_Init_Sub6DeathCounts  bank 2 $A51E                       asm:Mode1Menu_Init_Sub6DeathCounts
 * Mode 1 init submode 6: writes the death counts, selects the first active slot, starts updating.
 *
 * A count is three characters with leading blanks. A count of 0 shows as "0" for a slot in use and as
 * nothing for an empty one. The search for a slot in use ends on Register at the latest: its entry of
 * IsSaveSlotActive is always 1.
 */
void Mode1Menu_Init_Sub6DeathCounts(void)  /* clobbers X */
{
    for (s8 i = DeathCountsBufSize - 1; i >= 0; i--)
        DynTileBuf[i] = Mode1Menu_DeathCountsTransferBuf[i];

    DeathsSlot = 0;
    DeathsBufOffset = DeathsFirstOffset;
    do {
        u8 hundreds;
        Text_FormatDecimalByte(DeathCounts[DeathsSlot], &hundreds);
        u8 at = DeathsBufOffset;
        DynTileBuf[at] = DecimalChars[0];
        DynTileBuf[at + 1] = DecimalChars[1];
        u8 ones = DecimalChars[2];
        if (ones == 0) {
            bool only_digit = DecimalChars[0] == Chr_Blank && DecimalChars[1] == Chr_Blank;
            if (only_digit && !IsSaveSlotActive[DeathsSlot])
                ones = Chr_Blank;       /* an empty slot shows no count */
        }
        DynTileBuf[at + 2] = ones;
        DeathsBufOffset = at + DeathsRecordSize;
        DeathsSlot++;
    } while (DeathsSlot != SaveSlotCount);

    LevelEntranceRoomId = RoomId_None;
    u8 choice = 0;
    while (IsSaveSlotActive[choice] == 0)
        choice++;
    CurSaveSlot = choice;
    GameSubmode = 0;
    IsUpdatingMode++;
}

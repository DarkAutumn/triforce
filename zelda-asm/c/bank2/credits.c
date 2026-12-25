/* bank2/credits.c: asm/bank2/credits.asm as pseudo-C.
 *
 * The credits of the ending: the screen scrolls up half a pixel a frame, and every 8 pixels the next
 * row of tiles is queued for the name table the scroll is about to show: the brick frame, a line of
 * text where the page's mask says so, and every fourth row a row of attributes. The second quest shows
 * other last lines, with the player's name and death count. No controller input is read: the credits
 * cannot be skipped.
 */
#include "../zelda.h"

/* Two bytes of the room scroll serve the credits. */
#define ScrollFraction      VScrollAddrHi    /* +$80 a frame: a pixel every other frame */
#define ScreensScrolled     VScrollAddrLo    /* whole screens scrolled */
#define EndingTimer         ObjTimer[Link_Id]

/* Scratch bytes. */
#define TextPtr             0x00             /* [00:01]: the text line's record: count, column, tiles */
#define TextLeft            Tmp[0x02]        /* characters left to copy */
#define DecimalChars        (&Tmp[0x01])     /* Text_FormatDecimalByte's three characters */

#define RowPixels           8
#define VScrollEnd          0xF0             /* the bottom of a name table: back to 0 in the other one */
#define AfterCreditsTime    0x40             /* frames before Start counts in the last submode */

/* The row's records in DynTileBuf: PPU address, count, 32 tiles, then the attribute record. */
#define RowTiles            (DynTileBuf + 3)
#define RowLength           0x20
#define AttrRecord          (DynTileBuf + 35)
#define AttrRecordEnd       (DynTileBuf + 46)
#define Record_EndMarker    0xFF
#define Tile_Bricks         0xFA
#define FrameLeftColumn     3                /* the frame's side walls */
#define FrameRightColumn    28
#define FrameTopRow         0x01             /* CreditsRow of the frame's top and bottom walls */
#define FrameBottomRow      0x2E

#define TextLineCount       0x17
#define FirstQ2OnlyLine     0x10             /* Q1 shows lines $00-$0F; Q2 shows $00-$0B and $10-$16 */
#define FirstQ1OnlyLine     0x0C
#define PlayerLine          0x11             /* Q2: the line with the player's name and deaths */
#define PlayerNameColumn    9
#define PlayerDeathsColumn  19
#define SlotNameLength      8

#define PageLines           8                /* tile rows a page of the name table */
#define LastPageLines       6                /* pages 3, 7 and $B: a name table has 30 rows */
#define PageCount           0x0C
#define NameTableRows       0x1E             /* CreditsRow skips $1E and $1F of every $20 */
#define AttrsPageLo         0xC0             /* $23C0 / $2BC0 */
#define AttrsNT0Hi          0x23
#define AttrsNT2Hi          0x2B
#define AttrRowSize         8

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Update_Sub3Credits  bank 2 $ABC4                   asm:Mode13WinGame_Update_Sub3Credits
 * Update submode 3: scrolls the credits 0.5 pixel per frame and draws a row per 8 pixels.
 *
 * The scroll ends, by the quest of the save slot: the first after 2 screens and $78 lines, the second
 * after 3 screens.
 */
void Mode13WinGame_Update_Sub3Credits(void)  /* clobbers X */
{
    /* asm: CMP #$08 / BMI: a signed test, so an offset of $88 or more would draw no row either. */
    if (!((u8)(CreditsTileOffset - RowPixels) & 0x80)) {
        CreditsTileOffset -= RowPixels;
        Credits_DrawRow();
    }

    u16 fraction = ScrollFraction + 0x80;
    ScrollFraction = (u8)fraction;
    bool pixel = fraction > 0xFF;
    if (pixel)
        CreditsTileOffset++;
    CurVScroll += pixel;
    bool screen_done = CurVScroll >= VScrollEnd;
    if (screen_done) {
        CurVScroll = 0;
        ScreensScrolled++;
    }
    SwitchNameTablesReq = screen_done;

    u8 quest = QuestNumbers[CurSaveSlot] != 0;
    if (ScreensScrolled < Credits_LastScreens[quest])
        return;
    if (CurVScroll < Credits_LastVScrolls[quest])
        return;
    GameSubmode++;
    EndingTimer = AfterCreditsTime;
}

/* ------------------------------------------------------------------------------------------------
 * Credits_DrawRow  bank 2 $AE13                                                     asm:Credits_DrawRow
 * Builds the transfer records for the next credits tile row: bricks, text line, attributes.
 *
 * A page is 8 tile rows of the name table (6 in the last of each table). Credits_PageTextMasks says
 * which rows of a page take the next text line, bit 7 the first row.
 */
void Credits_DrawRow(void)  /* clobbers X */
{
    for (s8 i = RowLength - 1; i >= 0; i--)
        RowTiles[i] = Chr_Blank;

    /* The brick frame: its top and bottom walls, and between them its two sides. */
    u8 row = CreditsRow;
    if (row == FrameTopRow || row == FrameBottomRow) {
        for (s8 i = FrameRightColumn - FrameLeftColumn; i >= 0; i--)
            RowTiles[FrameLeftColumn + i] = Tile_Bricks;
    }
    if (row >= FrameTopRow && row <= FrameBottomRow) {
        RowTiles[FrameLeftColumn] = Tile_Bricks;
        RowTiles[FrameRightColumn] = Tile_Bricks;
    }

    AttrRecord[0] = Record_EndMarker;       /* ends the buffer when no attributes follow */
    AttrRecordEnd[0] = Record_EndMarker;
    DynTileBuf[2] = RowLength;
    u8 page = CreditsVramPage;
    DynTileBuf[0] = Credits_PageVramAddrsHi[page];
    u8 line = CreditsVramLine;
    DynTileBuf[1] = line << 5;              /* 32 tiles a row */

    bool has_text = (Credits_PageTextMasks[page] << line) & 0x80;
    u8 text_line = CreditsLineIndex;
    if (has_text && text_line < TextLineCount) {
        bool second_quest = QuestNumbers[CurSaveSlot] != 0;
        bool other_quests = second_quest ? (text_line >= FirstQ1OnlyLine && text_line < FirstQ2OnlyLine)
                                         : text_line >= FirstQ2OnlyLine;
        if (!other_quests) {
            Tmp[TextPtr] = Credits_TextAddrsLo[text_line];
            Tmp[TextPtr + 1] = Credits_TextAddrsHi[text_line];
            u16 text = W16(TextPtr);
            u8 count = MEM[text];
            u8 column = MEM[(u16)(text + 1)];
            u8 at = 2;
            do {
                RowTiles[column] = MEM[(u16)(text + at)];
                at++;
                column++;
                count--;
            } while (count != 0);
            TextLeft = 0;                   /* left behind as the asm leaves it */

            if (text_line == PlayerLine) {
                u8 name = CurSaveSlot * SlotNameLength;
                for (u8 i = 0; i < SlotNameLength; i++)
                    RowTiles[PlayerNameColumn + i] = SaveSlotNames[(u8)(name + i)];
                u8 hundreds;
                Text_FormatDecimalByte(DeathCounts[CurSaveSlot], &hundreds);
                for (s8 i = 2; i >= 0; i--)
                    RowTiles[PlayerDeathsColumn + i] = DecimalChars[i];
            }
        }
        CreditsLineIndex++;
    }

    CreditsVramLine++;
    u8 lines = (CreditsVramPage & 3) == 3 ? LastPageLines : PageLines;
    if (CreditsVramLine == lines) {
        CreditsVramLine = 0;
        u8 next_page = CreditsVramPage + 1;
        if (next_page >= PageCount)
            next_page = 0;
        CreditsVramPage = next_page;
    }

    /* Every fourth row: a row of attributes, the same byte under the frame and 0 at both ends. */
    row = CreditsRow;
    if ((row & 3) == 0) {
        AttrRecord[3] = 0;
        AttrRecord[10] = 0;
        u8 attrs = Credits_RowAttrs[row >> 2];
        for (s8 i = 5; i >= 0; i--)
            AttrRecord[4 + i] = attrs;
        AttrRecord[0] = (DynTileBuf[0] & 0x08) ? AttrsNT2Hi : AttrsNT0Hi;   /* the name table the row is in */
        AttrRecord[1] = (u8)((row & 0x1F) * 2 + AttrsPageLo);
        AttrRecord[2] = AttrRowSize;
    }

    u8 next_row = CreditsRow + 1;
    if ((next_row & 0x1F) >= NameTableRows)
        next_row += 2;
    CreditsRow = next_row;
}

/* bank5/submenu-row-transfer.c: asm/bank5/submenu-row-transfer.asm as pseudo-C.
 *
 * Draws the item submenu into name table 2 while it scrolls in, one tile row per frame. SubmenuScrollProgress
 * counts $2B down to 0: bits 7-1 the submenu row ($15 up to 0), bit 0 set for the row's blank pass. Each row
 * is first filled with blank tiles, then gets its fixed piece (a static transfer buffer: text, boxes, the
 * Triforce in the overworld) or, in a dungeon, one row of the map sheet built from the room flags.
 */
#include "../zelda.h"

/* SubmenuScrollProgress: the submenu row above bit 0, which is set for the row's blank pass. */
#define BlankPassBit        0x01
#define AllRowsSent         0x80    /* negative: past row 0 */

/* Dungeon rows: $00-$0C fixed pieces, $0D-$14 the map sheet, $15 the sheet's bottom edge. Overworld rows
 * $00-$14 fixed pieces, $15 nothing. */
#define FirstMapRow         0x0D
#define LastSubmenuRow      0x15
#define TileBuf_MapSheetBottomEdge 0x42    /* Transfer_SubmenuMapSheetBottomEdgeBuf */

/* A row of blank tiles: PPU address $28E0 + row * $20 in name table 2 (high byte first), one tile repeated. */
#define SubmenuRow0Addr     0x28E0
#define TileRowBytes        0x20
#define RepeatedTileRow     0x60    /* control byte: bit 6 = one tile repeated, count $20 */
#define TransferEnd         0xFF

/* ------------------------------------------------------------------------------------------------
 * Submenu_CueTransferRowUW  bank 5 $B23A                                 asm:Submenu_CueTransferRowUW
 * Dungeon: cues the next row of the submenu for transfer and counts SubmenuScrollProgress down.
 *
 * Row = progress / 2. The blank pass writes a row of blank tiles. Otherwise rows $00-$0C take their piece
 * from Submenu_RowTransferSelectorsUW (0 = none: the dynamic buffer), rows $0D-$14 one row of the map
 * sheet, row $15 the sheet's bottom edge.
 */
void Submenu_CueTransferRowUW(void)
{
    if (SubmenuScrollProgress >= AllRowsSent)
        return;                         /* inlined here: asm:Submenu_CueTransferRowUW_Return */
    u8 row = SubmenuScrollProgress >> 1;
    if (SubmenuScrollProgress & BlankPassBit) {
        Submenu_WriteBlankRowTransferRecord(row);
        return;
    }
    if (row < FirstMapRow) {
        Submenu_SelectTransferBufAndDecScrollProgress(Submenu_RowTransferSelectorsUW[row]);
        return;
    }
    if (row == LastSubmenuRow) {
        Submenu_SelectTransferBufAndDecScrollProgress(TileBuf_MapSheetBottomEdge);
        return;
    }
    Submenu_WriteSheetMapRowTransferRecord();
    Submenu_DecScrollProgress();        /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_DecScrollProgress  bank 5 $B258                               asm:Submenu_DecScrollProgress
 * Shared tail of the row routines: counts SubmenuScrollProgress down by one.
 */
void Submenu_DecScrollProgress(void)
{
    SubmenuScrollProgress--;
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_WriteBlankRowTransferRecord  bank 5 $B25B           asm:Submenu_WriteBlankRowTransferRecord
 * Writes a record that fills one submenu row with blank tiles, then counts the progress down.
 *
 * submenu_row = $00-$15. The record goes at the start of DynTileBuf; DynTileBufLen is not updated. The asm
 * adds $20 to $28C0 once for each row from submenu_row down to 0.
 */
void Submenu_WriteBlankRowTransferRecord(u8 submenu_row /*Y*/)
{
    u16 ppu_addr = SubmenuRow0Addr + submenu_row * TileRowBytes;
    DynTileBuf[0] = ppu_addr >> 8;
    DynTileBuf[1] = (u8)ppu_addr;
    DynTileBuf[2] = RepeatedTileRow;
    DynTileBuf[3] = Chr_Blank;
    DynTileBuf[4] = TransferEnd;
    Submenu_DecScrollProgress();
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_CueTransferRowOW  bank 5 $B282                                 asm:Submenu_CueTransferRowOW
 * Overworld: cues the next row of the submenu for transfer and counts SubmenuScrollProgress down.
 *
 * Row = progress / 2. The blank pass writes a row of blank tiles. Otherwise rows $00-$14 take their piece
 * from Submenu_RowTransferSelectorsOW (0 = none); row $15 sends nothing.
 */
void Submenu_CueTransferRowOW(void)
{
    if (SubmenuScrollProgress >= AllRowsSent)
        return;                         /* inlined here: asm:Submenu_CueTransferRowOW_Return */
    u8 row = SubmenuScrollProgress >> 1;
    if (SubmenuScrollProgress & BlankPassBit) {
        Submenu_WriteBlankRowTransferRecord(row);
        return;
    }
    if (row >= LastSubmenuRow) {
        SubmenuScrollProgress--;        /* the count down inside the routine below */
        return;
    }
    Submenu_SelectTransferBufAndDecScrollProgress(Submenu_RowTransferSelectorsOW[row]);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_SelectTransferBufAndDecScrollProgress  bank 5 $B291
 *                                                      asm:Submenu_SelectTransferBufAndDecScrollProgress
 * Cues static transfer buffer A (TileBufSelector) and counts SubmenuScrollProgress down.
 */
void Submenu_SelectTransferBufAndDecScrollProgress(u8 selector /*A*/)
{
    TileBufSelector = selector;
    SubmenuScrollProgress--;
}

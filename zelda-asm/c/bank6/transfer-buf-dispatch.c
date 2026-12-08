/* bank6/transfer-buf-dispatch.c: MINI-PILOT, the transfer of asm/bank6/transfer-buf-dispatch.asm.
 * It shows a pointer read through [00:01] into the ROM of a switched bank (asm: LDA ($00), Y), the PPU
 * written record by record, the pointer advanced as a 16-bit value, and a loop made of a fall-through.
 *
 * A transfer buffer is a list of records ended by a byte with bit 7 set. Record: PPU address high, low,
 * control (bit 7 step 32, bit 6 repeat one byte, bits 5-0 count, 0 = 64), then the data bytes.
 */
#include "../zelda.h"

#define TransferPtr          0x00    /* [00:01]: the address of the next record (W16) */

#define Record_End           0x80    /* bit 7 of a record's first byte: no more records */
#define Record_Step32        0x80    /* control: write down a column */
#define Record_Repeat        0x40    /* control: one data byte, written count times */
#define Record_CountMask     0x3F
#define Record_MaxCount      64      /* a count of 0 */
#define Buffer_EmptyMarker   0xFF    /* DynTileBuf[0] when the dynamic buffer holds nothing */

#define Unused0300           MEM[0x0300]  /* a byte no code reads */
#define Unused0300Value      0x3F

/* ------------------------------------------------------------------------------------------------
 * Transfer_SendCurBuf  bank 6 $A080                                           asm:Transfer_SendCurBuf
 * Sends the transfer buffer chosen by TileBufSelector to the PPU, then resets the transfer state.
 *
 * Called from Nmi_Isr with bank 6 switched in: Transfer_BufAddrs and the static buffers are in its ROM.
 * The dynamic buffer is emptied even when another buffer was sent.
 */
void Transfer_SendCurBuf(void)
{
    u8 selector = TileBufSelector;               /* an even offset into the table of addresses */
    SetW16(TransferPtr, Transfer_BufAddrs[selector] | Transfer_BufAddrs[selector + 1] << 8);
    Transfer_WriteBuf();

    Unused0300 = Unused0300Value;                /* a dead store */
    TileBufSelector = 0;
    SwitchNameTablesReq = 0;
    DynTileBufLen = 0;
    DynTileBuf[0] = Buffer_EmptyMarker;
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_WriteRecord  bank 6 $A0A2                                         asm:Transfer_WriteRecord
 * Writes one transfer record (A = PPU address high byte, Y = 0), then falls into Transfer_WriteBuf.
 *
 * offset is the asm's Y: the record's bytes are read at TransferPtr + offset, offset counting up.
 */
void Transfer_WriteRecord(u8 ppu_addr_hi /*A*/, u8 offset /*Y*/)
{
    u16 record = W16(TransferPtr);
    hw_write(PpuAddr, ppu_addr_hi);
    offset++;
    hw_write(PpuAddr, MEM[(u16)(record + offset)]);   /* PPU address low byte */
    offset++;
    u8 control = MEM[(u16)(record + offset)];

    bool step32 = control & Record_Step32;
    u8 ppu_control = step32 ? (CurPpuControl | PpuCtrl_Step32) : (CurPpuControl & ~PpuCtrl_Step32);
    hw_write(PpuControl, ppu_control);
    CurPpuControl = ppu_control;

    bool repeat = control & Record_Repeat;
    if (repeat)
        offset++;                                /* the one data byte */
    u8 count = control & Record_CountMask;
    if (count == 0)
        count = Record_MaxCount;

    for (u8 left = count; left != 0; left--) {
        if (!repeat)
            offset++;
        hw_write(PpuData, MEM[(u16)(record + offset)]);
    }

    /* After a palette write: set the PPU address to $3F00, then $0000. */
    if (ppu_addr_hi == Ppu_PaletteHi) {
        hw_write(PpuAddr, Ppu_PaletteHi);
        hw_write(PpuAddr, 0);
        hw_write(PpuAddr, 0);
        hw_write(PpuAddr, 0);
    }

    /* The next record starts after the last byte read. asm: SEC / TYA / ADC $00 ... ADC $01: a 16-bit add
     * of offset + 1, the 1 being the carry set first. */
    SetW16(TransferPtr, record + offset + 1);
    Transfer_WriteBuf();                         /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_WriteBuf  bank 6 $A0F6                                               asm:Transfer_WriteBuf
 * Writes the transfer records at [00:01] to the PPU until a byte with bit 7 set is found.
 */
void Transfer_WriteBuf(void)
{
    hw_read(PpuStatus);                          /* reading it resets the PPU address latch */
    u8 first = MEM[W16(TransferPtr)];
    if (first & Record_End)
        return;
    Transfer_WriteRecord(first, 0);
}

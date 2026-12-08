/* ppu.h: values written to the PPU registers (the registers themselves are the enum HwReg in ram.h). */
#ifndef ZELDA_PPU_H
#define ZELDA_PPU_H

/* PpuControl (copy in CurPpuControl). */
#define PpuCtrl_NameTableOdd 0x01  /* base name table bit 0: NT 1 (or 3) instead of NT 0 (or 2) */
#define PpuCtrl_Step32     0x04    /* PpuData steps the address by 32 (down a column) instead of 1 */

/* PpuStatus. */
#define PpuStatus_Sprite0Hit 0x40  /* set when sprite 0's opaque pixel meets the opaque background */

/* PPU addresses. */
#define Ppu_PaletteHi      0x3F    /* high byte of the palette, $3F00-$3F1F */

#endif

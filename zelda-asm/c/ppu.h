/* ppu.h: values written to the PPU registers (the registers themselves are the enum HwReg in ram.h). */
#ifndef ZELDA_PPU_H
#define ZELDA_PPU_H

/* PpuControl (copy in CurPpuControl). */
#define PpuCtrl_Step32     0x04    /* PpuData steps the address by 32 (down a column) instead of 1 */

/* PPU addresses. */
#define Ppu_PaletteHi      0x3F    /* high byte of the palette, $3F00-$3F1F */

#endif

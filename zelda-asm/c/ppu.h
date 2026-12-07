/* ppu.h: values written to the PPU registers (the registers themselves are the enum HwReg in ram.h). */
#ifndef ZELDA_PPU_H
#define ZELDA_PPU_H

/* PpuControl (copy in CurPpuControl). */
#define PpuCtrl_Step32     0x04    /* PpuData steps the address by 32 (down a column) instead of 1 */

/* PpuMask (copy in CurPpuMask). */
#define PpuMask_Grayscale  0x01

/* PPU addresses. */
#define Ppu_PaletteHi      0x3F    /* high byte of the palette, $3F00-$3F1F */

/* Background tiles of the text font: a digit's tile is its value, a letter's is $0A + its place. */
#define Chr_A              0x0A
#define Chr_X              0x21    /* the "X" before a count */
#define Chr_Blank          0x24
#define Chr_Minus          0x62
#define Chr_Plus           0x64
#define Chr_HalfHeart      0x65
#define Chr_EmptyHeart     0x66
#define Chr_FullHeart      0xF2

/* Sprite records (Sprites, 4 bytes each: Y, tile, attributes, X). */
#define SpriteRecordSize   4
#define Sprite_Y           0       /* the fields of a record */
#define Sprite_Tile        1
#define Sprite_Attr        2
#define Sprite_X           3
#define SpriteAttr_BehindBackground 0x20

/* Transfer records (DynTileBuf ...): a first byte with bit 7 set ends the list. */
#define Transfer_EndBit    0x80

#endif

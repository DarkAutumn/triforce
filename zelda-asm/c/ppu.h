/* ppu.h: values written to the PPU registers (the registers themselves are the enum HwReg in ram.h). */
#ifndef ZELDA_PPU_H
#define ZELDA_PPU_H

/* PpuControl (copy in CurPpuControl). */
#define PpuCtrl_NameTableOdd 0x01  /* base name table bit 0: NT 1 (or 3) instead of NT 0 (or 2) */
#define PpuCtrl_NameTableY 0x02    /* base name table bit 1: $2800 instead of $2000 */
#define PpuCtrl_Step32     0x04    /* PpuData steps the address by 32 (down a column) instead of 1 */
#define PpuCtrl_BgPatterns1000 0x10  /* background patterns at $1000 */
#define PpuCtrl_Sprites8x16 0x20
#define PpuCtrl_Nmi        0x80    /* an NMI at the start of vertical blank */

/* PpuMask (copy in CurPpuMask). */
#define PpuMask_LeftColumns 0x06   /* show the background and sprites in the left 8 pixels */
#define PpuMask_ShowAll    0x1E    /* background and sprites on, also in the left 8 pixels */

/* PpuMask (copy in CurPpuMask). */
#define PpuMask_Grayscale  0x01

/* PpuStatus. */
#define PpuStatus_Sprite0Hit 0x40  /* set when sprite 0's opaque pixel meets the opaque background */

/* PPU addresses. */
#define Ppu_NameTable0Hi   0x20    /* high byte of the first name table, $2000 */
#define Ppu_NameTable2Hi   0x28    /* ... of the third, $2800 */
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

/* Background tiles (nametable patterns; a square is 2x2 tiles from its first tile). At or above
 * RoomFirstUnwalkableTile a tile blocks. */
#define Tile_Black         0x24    /* a cave mouth; also the blank tile of a cleared name table */
#define Tile_OWFloor       0x26    /* overworld gray floor */
#define Tile_Stairs        0x70
#define Tile_UWFloor       0x74    /* dungeon floor */
#define Tile_Block         0xB0    /* dungeon block (floor square 0) */
#define Tile_Gravestone    0xBC
#define Tile_Armos         0xC0
#define Tile_Rock          0xC8
#define Tile_Water         0xF4    /* dungeon water (floor square 6), the ladder's */

/* Sprite DMA: the page of the Sprites buffer ($0200). */
#define SpritesPage        0x02

/* A sprite record of the Sprites buffer (OAM): Y, tile, attributes, X. */
#define Sprite_Tile        1
#define Sprite_Attr        2

#endif

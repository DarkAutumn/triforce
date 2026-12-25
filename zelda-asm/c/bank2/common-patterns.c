/* bank2/common-patterns.c: asm/bank2/common-patterns.asm as pseudo-C.
 *
 * The transfer of the three pattern blocks every part of the game shares (sprites, background, misc) to
 * the PPU, once after power-on. The blocks themselves are data and are not written here.
 */
#include "../zelda.h"

/* Scratch bytes: the pointer into the block and the count of bytes left, as the asm keeps them. */
#define SourcePtr             0x00         /* [00:01] */
#define SizeHi                Tmp[0x02]    /* bytes left, high byte first */
#define SizeLo                Tmp[0x03]

#define CommonPatternBlocks   3            /* PatternBlockIndex: 0 sprites, 1 background, 2 misc */
#define CommonPatternsLoaded  0x5A         /* HasCommonPatterns */

/* ------------------------------------------------------------------------------------------------
 * Chr_TransferCommonPatterns  bank 2 $8012                               asm:Chr_TransferCommonPatterns
 * Copies the three common pattern blocks to the PPU with video off and sets HasCommonPatterns = $5A.
 *
 * Called from mode 0 init while HasCommonPatterns is not CommonPatternsLoaded, with PatternBlockIndex = 0:
 * once per power-on. The tables of sizes and PPU addresses hold the high byte first.
 */
void Chr_TransferCommonPatterns(void)  /* clobbers X */
{
    Ppu_TurnOffAllVideo();
    hw_read(PpuStatus);                         /* resets the address latch and the scroll */
    do {
        u8 entry = PatternBlockIndex * 2;
        Tmp[SourcePtr] = Chr_CommonPatternBlockAddrs[entry];
        SizeHi = Chr_CommonPatternBlockSizes[entry];
        hw_write(PpuAddr, Chr_CommonPatternPpuAddrs[entry]);
        entry++;
        Tmp[SourcePtr + 1] = Chr_CommonPatternBlockAddrs[entry];
        SizeLo = Chr_CommonPatternBlockSizes[entry];
        Chr_TransferPatternBlock_Bank2(Chr_CommonPatternPpuAddrs[entry]);
    } while (PatternBlockIndex != CommonPatternBlocks);
    HasCommonPatterns = CommonPatternsLoaded;
    PatternBlockIndex = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Chr_TransferPatternBlock_Bank2  bank 2 $804F                       asm:Chr_TransferPatternBlock_Bank2
 * Writes one pattern block to PPU memory and increments PatternBlockIndex.
 *
 * The PPU address's high byte was written by the caller.
 */
void Chr_TransferPatternBlock_Bank2(u8 ppu_addr_lo /*A*/)
{
    hw_write(PpuAddr, ppu_addr_lo);
    do {
        hw_write(PpuData, MEM[W16(SourcePtr)]);
        SetW16(SourcePtr, W16(SourcePtr) + 1);
        u16 left = (SizeHi << 8 | SizeLo) - 1;
        SizeLo = (u8)left;
        SizeHi = left >> 8;
    } while (SizeHi != 0 || SizeLo != 0);
    PatternBlockIndex++;
}

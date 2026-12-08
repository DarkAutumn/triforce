/* bank1/copy-code-demo-patterns.c: src/bank1/copy-code-demo-patterns.asm as pseudo-C (code bank 1).
 *
 * The copy of the common code block from bank 1 to cartridge RAM, where it runs, and the transfer of the
 * title demo's two pattern blocks to the PPU.
 */
#include "../zelda.h"

/* Scratch bytes: 16-bit pointers and the count, as the asm keeps them. */
#define SourcePtr       0x00         /* [00:01] */
#define DestPtr         0x02         /* [02:03]: Bank_CopyCommonCodeToRam's destination */
#define SizeHi          Tmp[0x02]    /* Chr_TransferPatternBlock_Bank1: bytes left, high byte first */
#define SizeLo          Tmp[0x03]

/* The common code block (segment BANK_01_CODE): stored in bank 1 at $A500, run from $6C90 to $7EFF. */
#define CommonCodeLoad      0xA500
#define CommonCodeRun       0x6C90
#define CommonCodeRunEnd    0x7F00

#define DemoPatternBlocks   2        /* PatternBlockIndex: 0 sprites, 1 background */
#define DemoPatternsLoaded  0xA5     /* HasDemoPatterns */

/* ------------------------------------------------------------------------------------------------
 * Bank_CopyCommonCodeToRam  bank 1 $8D00                                     asm:Bank_CopyCommonCodeToRam
 * Copies the BANK_01_CODE segment (common code) from this bank to RAM, where it runs.
 *
 * Bank 1 must be switched in. Called once after reset and at the start of every level load.
 */
void Bank_CopyCommonCodeToRam(void)
{
    SetW16(SourcePtr, CommonCodeLoad);
    SetW16(DestPtr, CommonCodeRun);
    do {
        MEM[W16(DestPtr)] = MEM[W16(SourcePtr)];
        SetW16(SourcePtr, W16(SourcePtr) + 1);
        SetW16(DestPtr, W16(DestPtr) + 1);
    } while (W16(DestPtr) != CommonCodeRunEnd);
}

/* ------------------------------------------------------------------------------------------------
 * Chr_TransferDemoPatterns  bank 1 $8D47                                     asm:Chr_TransferDemoPatterns
 * Sends both demo pattern blocks to the PPU with video off and marks them loaded.
 *
 * Called from mode 0 init while HasDemoPatterns is not DemoPatternsLoaded; assumes PatternBlockIndex = 0.
 * The tables of sizes and PPU addresses hold the high byte first.
 */
void Chr_TransferDemoPatterns(void)  /* clobbers X */
{
    Ppu_TurnOffAllVideo();
    hw_read(PpuStatus);                         /* resets the address latch */
    do {
        u8 entry = PatternBlockIndex * 2;
        Tmp[SourcePtr] = Chr_DemoPatternBlockAddrs[entry];
        SizeHi = Chr_DemoPatternBlockSizes[entry];
        hw_write(PpuAddr, Chr_DemoPatternPpuAddrs[entry]);
        entry++;
        Tmp[SourcePtr + 1] = Chr_DemoPatternBlockAddrs[entry];
        SizeLo = Chr_DemoPatternBlockSizes[entry];
        Chr_TransferPatternBlock_Bank1(Chr_DemoPatternPpuAddrs[entry]);
    } while (PatternBlockIndex != DemoPatternBlocks);
    HasDemoPatterns = DemoPatternsLoaded;
    PatternBlockIndex = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Chr_TransferPatternBlock_Bank1  bank 1 $8D84                         asm:Chr_TransferPatternBlock_Bank1
 * Writes one pattern block to the PPU and increments PatternBlockIndex.
 *
 * The PPU address's high byte was written by the caller.
 */
void Chr_TransferPatternBlock_Bank1(u8 ppu_addr_lo /*A*/)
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

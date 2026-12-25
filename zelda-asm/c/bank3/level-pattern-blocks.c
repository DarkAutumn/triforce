/* bank3/level-pattern-blocks.c: asm/bank3/level-pattern-blocks.asm as pseudo-C.
 *
 * The copy of a level's pattern blocks (tile graphics) from this bank's ROM into the PPU's pattern RAM when
 * a level is loaded: two blocks on the overworld (background, sprites), four in a dungeon (background,
 * common sprites, the level's monster sprites, the level's boss sprites). The blocks themselves, the reset
 * stub and the vectors at the end of the asm file are data and are not written here.
 */
#include "../zelda.h"

/* Scratch bytes: the pointer into the block and the count of bytes left, as the asm keeps them. */
#define SourcePtr           0x00         /* [00:01] */
#define SizeHi              Tmp[0x02]    /* bytes left, high byte first */
#define SizeLo              Tmp[0x03]

#define PatternBlocksOW         2        /* PatternBlockIndex: 0 background, 1 sprites */
#define CommonPatternBlocksUW   2        /* 0 background, 1 common sprites; then 2 monsters, 3 boss */

/* ------------------------------------------------------------------------------------------------
 * Chr_TransferLevelPatterns  bank 3 $8044                                 asm:Chr_TransferLevelPatterns
 * Copies the current level's pattern blocks into CHR RAM: 2 on the overworld, 4 in a dungeon.
 *
 * Called only from Mode2Load_Init, in the first step of loading a level. Video is turned off first: the
 * blocks are written straight to the PPU.
 */
void Chr_TransferLevelPatterns(void)  /* clobbers X */
{
    Ppu_TurnOffAllVideo();
    hw_read(PpuStatus);                         /* resets the address latch */
    Chr_ResetPatternBlockIndex();
    if (CurLevel != Level_Overworld) {
        Chr_TransferLevelPatternsUW();
        return;
    }
    do {
        Chr_FetchPatternAddrAndSizeOW();
        Chr_TransferPatternBlock_Bank3();
    } while (PatternBlockIndex != PatternBlocksOW);
    Chr_ResetPatternBlockIndex();               /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Chr_ResetPatternBlockIndex  bank 3 $805E                               asm:Chr_ResetPatternBlockIndex
 * Sets PatternBlockIndex to 0; also the end of the overworld loop above and of the dungeon path below.
 */
void Chr_ResetPatternBlockIndex(void)
{
    PatternBlockIndex = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Chr_TransferLevelPatternsUW  bank 3 $8064                             asm:Chr_TransferLevelPatternsUW
 * Dungeon path: copies the two common dungeon blocks, then the level's monster and boss sprite blocks.
 *
 * The monster and boss sets are chosen by CurLevel alone; the quest is not looked at.
 */
void Chr_TransferLevelPatternsUW(void)  /* clobbers X */
{
    do {
        Chr_FetchCommonPatternAddrUW();
        Chr_FetchSizeAndTransferPatternUW();
    } while (PatternBlockIndex != CommonPatternBlocksUW);

    Chr_FetchLevelMonsterPatternAddr();         /* block 2 */
    Chr_FetchSizeAndTransferPatternUW();
    Chr_FetchLevelBossPatternAddr();            /* block 3 */
    Chr_FetchSizeAndTransferPatternUW();
    Chr_ResetPatternBlockIndex();
}

/* ------------------------------------------------------------------------------------------------
 * Chr_FetchCommonPatternAddrUW  bank 3 $8080                           asm:Chr_FetchCommonPatternAddrUW
 * Fetches the address of common dungeon pattern block PatternBlockIndex (0 or 1).
 */
void Chr_FetchCommonPatternAddrUW(void)  /* clobbers X */
{
    u8 entry = PatternBlockIndex * 2;
    Tmp[SourcePtr] = Chr_CommonPatternAddrsUW[entry];
    Tmp[SourcePtr + 1] = Chr_CommonPatternAddrsUW[entry + 1];
}

/* ------------------------------------------------------------------------------------------------
 * Chr_FetchPatternAddrAndSizeOW  bank 3 $8091                         asm:Chr_FetchPatternAddrAndSizeOW
 * Fetches the address and size of overworld pattern block PatternBlockIndex (0 or 1).
 *
 * The table of sizes holds the high byte first.
 */
void Chr_FetchPatternAddrAndSizeOW(void)  /* clobbers X */
{
    u8 entry = PatternBlockIndex * 2;
    Tmp[SourcePtr] = Chr_LevelPatternAddrsOW[entry];
    SizeHi = Chr_LevelPatternSizesOW[entry];
    Tmp[SourcePtr + 1] = Chr_LevelPatternAddrsOW[entry + 1];
    SizeLo = Chr_LevelPatternSizesOW[entry + 1];
}

/* ------------------------------------------------------------------------------------------------
 * Chr_FetchLevelMonsterPatternAddr  bank 3 $80AC                   asm:Chr_FetchLevelMonsterPatternAddr
 * Fetches the address of the current level's monster sprite pattern block.
 *
 * Levels 1, 2 and 7 share one set, 3, 5 and 8 another, 4, 6 and 9 the third.
 */
void Chr_FetchLevelMonsterPatternAddr(void)  /* clobbers X */
{
    u8 entry = CurLevel * 2;
    Tmp[SourcePtr] = Chr_LevelMonsterPatternAddrs[entry];
    Tmp[SourcePtr + 1] = Chr_LevelMonsterPatternAddrs[entry + 1];
}

/* ------------------------------------------------------------------------------------------------
 * Chr_FetchLevelBossPatternAddr  bank 3 $80BC                         asm:Chr_FetchLevelBossPatternAddr
 * Fetches the address of the current level's boss sprite pattern block.
 *
 * Levels 1, 2, 5 and 7 share one set, 3, 4, 6 and 8 another; level 9 has its own.
 */
void Chr_FetchLevelBossPatternAddr(void)  /* clobbers X */
{
    u8 entry = CurLevel * 2;
    Tmp[SourcePtr] = Chr_LevelBossPatternAddrs[entry];
    Tmp[SourcePtr + 1] = Chr_LevelBossPatternAddrs[entry + 1];
}

/* ------------------------------------------------------------------------------------------------
 * Chr_FetchSizeAndTransferPatternUW  bank 3 $80CC                 asm:Chr_FetchSizeAndTransferPatternUW
 * Fetches the size of dungeon pattern block PatternBlockIndex, then falls through to copy it.
 */
void Chr_FetchSizeAndTransferPatternUW(void)  /* clobbers X */
{
    u8 entry = PatternBlockIndex * 2;
    SizeHi = Chr_LevelPatternSizesUW[entry];
    SizeLo = Chr_LevelPatternSizesUW[entry + 1];
    Chr_TransferPatternBlock_Bank3();           /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Chr_TransferPatternBlock_Bank3  bank 3 $80DC                       asm:Chr_TransferPatternBlock_Bank3
 * Copies one pattern block from ROM to the PPU address of entry PatternBlockIndex, then advances it.
 *
 * The table of PPU addresses holds the high byte first, the order the PPU takes them in. A dungeon's
 * blocks 2 and 3 read on past the table's two entries into Chr_LevelPatternPpuAddrsExtra.
 */
void Chr_TransferPatternBlock_Bank3(void)  /* clobbers X */
{
    u8 entry = PatternBlockIndex * 2;
    hw_write(PpuAddr, Chr_LevelPatternPpuAddrs[entry]);
    hw_write(PpuAddr, Chr_LevelPatternPpuAddrs[entry + 1]);
    do {
        hw_write(PpuData, MEM[W16(SourcePtr)]);
        SetW16(SourcePtr, W16(SourcePtr) + 1);
        u16 left = (SizeHi << 8 | SizeLo) - 1;
        SizeLo = (u8)left;
        SizeHi = left >> 8;
    } while (SizeHi != 0 || SizeLo != 0);
    PatternBlockIndex++;
}

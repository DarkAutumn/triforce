/* bank6/level-load-mode2.c: asm/bank6/level-load-mode2.asm as pseudo-C.
 *
 * How level data reaches RAM: the mode 2 routines that copy a level block (768 bytes of room attributes)
 * and a level info block to RAM, the power-on copy of the common data block, and the second-quest patches
 * applied after the copy. The game reads level data only from its RAM copy. Mode 2 takes 3 frames with
 * video off: init submode 0 copies the level block, submode 1 the level info, then one update frame
 * patches them in Q2. The address tables at the top of the asm file are data (zelda.h declares them).
 */
#include "../zelda.h"

/* Scratch bytes: Level_CopyBlockAndIncSubmode's pointers. */
#define CopySrc         0x00    /* [00:01] */
#define CopyDest        0x02    /* [02:03] */
#define CopyLast        0x04    /* [04:05]: the last destination address, written too */
#define PatchPtr        0x00    /* [00:01]: Mode2Load_Update_Full's replacement bytes */

/* The RAM copies: the level block $687E-$6B7D (LevelBlockAttrsA-F), the level info $6B7E-$6C7D, the common
 * data block $67F0-$687D. The level info copy moves 256 bytes though a block is 252: its last 4 bytes
 * receive whatever follows the block in ROM. */
#define LevelBlockFirst     0x687E
#define LevelBlockLast      0x6B7D
#define LevelInfoFirst      0x6B7E
#define LevelInfoLast       0x6C7D
#define CommonDataFirst     0x67F0
#define CommonDataLast      0x687D

/* The mode 2 init submodes: GameSubmode. */
#define Load_Block          0
#define Load_Info           1

/* Mode2Load_Update_Full: the Q2 overworld patch, 8 bytes through the tables, then 7 immediate stores. */
#define OWPatchLast         7
#define OWRoom_0B           0x0B
#define OWRoom_3C           0x3C    /* the level 2 entrance */
#define OWRoom_74           0x74
#define OWLayout_7B         0x7B    /* RoomLayout_RoomOW7B in bank 5 */
#define OWLayout_5A         0x5A
#define OWAttrsA_CaveExitX70Palette2    0x72
#define OWAttrsF_CaveExitRow1           0x01
#define OWAttrsF_CaveExitRow0           0x00

/* ------------------------------------------------------------------------------------------------
 * Mode2Load_Init_Submodes  bank 6 $803E                                   asm:Mode2Load_Init_Submodes
 * Mode 2 (load level) init: runs the submode that copies the level block or the level info to RAM.
 *
 * Called from Mode2Load_Init in bank 7, which on submode 0 has already cleared the room history and the
 * level kill counts, loaded the level's patterns and copied the common code to RAM again.
 */
void Mode2Load_Init_Submodes(void)
{
    switch (TableJump(GameSubmode, Mode2Load_Init_Submodes_JumpTable)) {
    case Load_Block: Mode2Load_Init_Sub0(); break;
    case Load_Info:  Mode2Load_Init_Sub1(); break;
    /* No default: submode 1 starts the update. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode2Load_Init_Sub0  bank 6 $8047                                           asm:Mode2Load_Init_Sub0
 * Mode 2 init submode 0: copies the level block (768 bytes) for CurLevel and the quest to RAM.
 *
 * The overworld has one block in both quests; levels 1-6 share one block and levels 7-9 another, each
 * with a Q1 and a Q2 version. The copy's increment of GameSubmode moves on to submode 1.
 */
void Mode2Load_Init_Sub0(void)
{
    u8 entry = CurLevel << 1;
    const u8 *block_addrs = QuestNumbers[CurSaveSlot] == 0 ? Level_BlockAddrsQ1 : Level_BlockAddrsQ2;
    SetW16(CopySrc, block_addrs[entry] | block_addrs[entry + 1] << 8);
    Level_SetBlockCopyDest();
    Level_CopyBlockAndIncSubmode();
}

/* ------------------------------------------------------------------------------------------------
 * Mode2Load_Init_Sub1  bank 6 $8070                                           asm:Mode2Load_Init_Sub1
 * Mode 2 init submode 1: copies the level info block for CurLevel to RAM and ends mode 2's init.
 *
 * The same block is used in both quests; Mode2Load_Update_Full patches the Q2 differences in next frame.
 */
void Mode2Load_Init_Sub1(void)
{
    u8 entry = CurLevel << 1;
    SetW16(CopySrc, Level_InfoAddrs[entry] | Level_InfoAddrs[entry + 1] << 8);
    Level_SetInfoCopyDest();
    Level_CopyBlockAndIncSubmode();
    GameSubmode = 0;    /* the copy left it at 2; the update starts at 0 */
    IsUpdatingMode++;
}

/* ------------------------------------------------------------------------------------------------
 * Bank_CopyCommonDataToRam  bank 6 $808C                                 asm:Bank_CopyCommonDataToRam
 * Copies the common data block (transfer buffers, column directory) from ROM to $67F0-$687D.
 *
 * Called once per power-on or reset: code patches these buffers in place, and the patches persist until
 * the next reset.
 */
void Bank_CopyCommonDataToRam(void)
{
    SetW16(CopySrc, W16((u16)(Bank_CommonDataBlockAddr - MEM)));
    Bank_SetCommonDataCopyDest();
    Level_CopyBlockAndIncSubmode();
    GameSubmode = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Level_SetBlockCopyDest  bank 6 $80A4                                     asm:Level_SetBlockCopyDest
 * Sets the copy destination for a level block: $687E (LevelBlockAttrsA) through $6B7D, 768 bytes.
 */
void Level_SetBlockCopyDest(void)
{
    SetW16(CopyDest, LevelBlockFirst);
    SetW16(CopyLast, LevelBlockLast);
}

/* ------------------------------------------------------------------------------------------------
 * Level_SetInfoCopyDest  bank 6 $80B5                                       asm:Level_SetInfoCopyDest
 * Sets the copy destination for a level info block: $6B7E through $6C7D (LevelInfo_*).
 *
 * 256 bytes, 4 more than a level info block: the last 4 ($6C7A-$6C7D, covered by no RAM symbol) receive
 * the start of the next level's info, or of the common data block after level 9.
 */
void Level_SetInfoCopyDest(void)
{
    SetW16(CopyDest, LevelInfoFirst);
    SetW16(CopyLast, LevelInfoLast);
}

/* ------------------------------------------------------------------------------------------------
 * Bank_SetCommonDataCopyDest  bank 6 $80C6                             asm:Bank_SetCommonDataCopyDest
 * Sets the copy destination for the common data block: $67F0 through $687D, $8E bytes.
 *
 * $67F0 is where the BANK_06_DATA segment is linked to run; $687D is the byte before LevelBlockAttrsA.
 */
void Bank_SetCommonDataCopyDest(void)
{
    SetW16(CopyDest, CommonDataFirst);
    SetW16(CopyLast, CommonDataLast);
}

/* ------------------------------------------------------------------------------------------------
 * Level_CopyBlockAndIncSubmode  bank 6 $80D7                         asm:Level_CopyBlockAndIncSubmode
 * Copies bytes from [00:01] to [02:03] until the destination reaches [04:05] inclusive.
 *
 * The byte at [04:05] is always written, and at least one byte is copied; both pointers are left at the
 * last byte copied. Increments GameSubmode when done.
 */
void Level_CopyBlockAndIncSubmode(void)
{
    for (;;) {
        MEM[W16(CopyDest)] = MEM[W16(CopySrc)];
        if (W16(CopyDest) == W16(CopyLast))
            break;
        SetW16(CopyDest, W16(CopyDest) + 1);
        SetW16(CopySrc, W16(CopySrc) + 1);
    }
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode2Load_Update_Full  bank 6 $8109                                       asm:Mode2Load_Update_Full
 * Mode 2 update: in Q2, patches the level data just copied to RAM; in Q1 it does nothing.
 *
 * Levels 1-9: the level info from offset $29 (LevelInfo_ShortcutOrItemPosArray) on is replaced from the
 * level's table: item positions, map rotation and X offset, start room, Triforce room, level number,
 * cellars, boss room, map mask, status bar map. The address and size tables have no overworld entry: they
 * are indexed from one entry before their start. Quirk kept: the loop copies indexes size down to 0, one
 * byte more than the table holds; the extra byte lands after the status bar map's end marker, where the
 * transfer never reads it.
 * Overworld: 8 bytes of the level block from the tables (offsets from LevelBlockAttrsB; the last, $8B,
 * reaches room $0B of LevelBlockAttrsC), then 7 immediate stores.
 */
void Mode2Load_Update_Full(void)
{
    if (QuestNumbers[CurSaveSlot] == 0)
        return;     /* Q1: nothing to patch */
    u8 level = CurLevel;
    if (level == Level_Overworld) {
        for (int i = OWPatchLast; i >= 0; i--)
            LevelBlockAttrsB[Quest_Q2OverworldPatchOffsets[i]] = Quest_Q2OverworldPatchValues[i];
        LevelBlockAttrsD[OWRoom_0B] = OWLayout_7B;    /* layout id $0A -> $7B */
        LevelBlockAttrsD[OWRoom_3C] = OWLayout_7B;    /* layout id $0A -> $7B */
        LevelBlockAttrsD[OWRoom_74] = OWLayout_5A;    /* layout id $6F -> $5A */
        LevelBlockAttrsA[OWRoom_3C] = OWAttrsA_CaveExitX70Palette2;   /* the Q1 value */
        LevelBlockAttrsA[OWRoom_74] = OWAttrsA_CaveExitX70Palette2;   /* cave exit X $80 -> $70 */
        LevelBlockAttrsF[OWRoom_3C] = OWAttrsF_CaveExitRow1;          /* cave exit row 3 -> 1 */
        LevelBlockAttrsF[OWRoom_74] = OWAttrsF_CaveExitRow0;          /* cave exit row 3 -> 0 */
        return;
    }

    u8 entry = level << 1;
    SetW16(PatchPtr, Quest_Q2LevelInfoPatchAddrs[entry - 2] | Quest_Q2LevelInfoPatchAddrs[entry - 1] << 8);
    u8 last = Quest_Q2LevelInfoPatchSizes[level - 1];
    for (int i = last; i >= 0; i--)
        LevelInfo_ShortcutOrItemPosArray[i] = MEM[(u16)(W16(PatchPtr) + i)];
}

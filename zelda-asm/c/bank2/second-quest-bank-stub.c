/* bank2/second-quest-bank-stub.c: asm/bank2/second-quest-bank-stub.asm as pseudo-C.
 *
 * The reset of the game's state for the second quest, run once when Start is pressed at the end of the
 * ending. The rest of the asm file is not written here: the bank's copy of the reset handler and of the
 * vectors is data, and Mmc1_SwitchBank_Bank2 (asm:Mmc1_SwitchBank_Bank2) is five writes to the mapper,
 * left as assembly like the fixed bank's Mmc1_SwitchBank.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define BlockPtr            0x00    /* [00:01]: a block of world flags */

#define WorldFlagBlocks     3       /* overworld, levels 1-6, levels 7-9 */
#define WorldFlagBlockSize  0x80
#define ItemsSize           0x28
#define NewGameHearts       0x22    /* 3 heart containers, 2 hearts and the partial one */
#define NewGameMaxBombs     8
#define Quest_Second        1

/* ------------------------------------------------------------------------------------------------
 * Profile_SwitchToSecondQuest  bank 2 $AF5A                             asm:Profile_SwitchToSecondQuest
 * Resets the active profile for a new game in Q2: clears world flags and items, 3 hearts, 8 bombs max.
 *
 * The name and the death count stay. HeartPartial is decremented from the 0 the items' clearing left,
 * to $FF, a full heart. The quest number is set to 1, not counted up: winning the second quest starts
 * the second quest again.
 */
void Profile_SwitchToSecondQuest(void)  /* clobbers X */
{
    for (s8 entry = (WorldFlagBlocks - 1) * 2; entry >= 0; entry -= 2) {
        Tmp[BlockPtr] = Quest_WorldFlagBlockAddrs[entry];
        Tmp[BlockPtr + 1] = Quest_WorldFlagBlockAddrs[entry + 1];
        for (s8 i = WorldFlagBlockSize - 1; i >= 0; i--)
            MEM[(u16)(W16(BlockPtr) + i)] = 0;
    }
    for (s8 i = ItemsSize - 1; i >= 0; i--)
        InvItems[i] = 0;
    HeartValues = NewGameHearts;
    HeartPartial--;
    InvMaxBombs = NewGameMaxBombs;
    QuestNumbers[CurSaveSlot] = Quest_Second;
}

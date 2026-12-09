/* bank5/room-history-uw.c: asm/bank5/room-history-uw.asm as pseudo-C.
 *
 * The dungeon side of the room history. Two stores: LevelKillCounts[RoomId] (per loaded level; $0F = all
 * dead) lowers the monster count on entry; room flags bits 6-7 keep min(kills, 2), or 3 for all dead, and
 * only matter for a room outside the 6-room history: all dead there, a room of non-recurring monsters
 * (list ids $32-$48 but $3A and $3B: bosses and the like) makes nothing ever again, any other refills.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define RoomFlagsPtr    0x00        /* [00:01]: this level's room flags (RoomFlags_Get) */
#define MonsterListId   Tmp[0x02]   /* the room's monster list id (Room_EnterCommon) */
#define MonsterCount    Tmp[0x03]   /* how many monsters the room makes */

#define RoomFlag(room_id)   MEM[(u16)(W16(RoomFlagsPtr) + (room_id))]

/* Room flags bits 6-7: the dungeon kill count. */
#define KillBitsMask        0xC0
#define AllDeadBits         0xC0
#define MaxPartialKills     2
#define AllDeadKills        0x0F    /* LevelKillCounts */
#define HistorySize         6

/* Non-recurring monsters: object types $32-$48 (SingleDodongo .. Patra2) but the Lanmolas. Dodongo ($31) is
 * below the range. */
static bool IsNonRecurring(u8 type)
{
    return type >= SingleDodongo && type != RedLanmola && type != BlueLanmola && type <= Patra2;
}

/* ------------------------------------------------------------------------------------------------
 * RoomHistory_ModifyObjCountUW  bank 5 $9293                             asm:RoomHistory_ModifyObjCountUW
 * Reduces the monster count of the dungeon room being entered by the kills banked for it.
 *
 * In order:
 * - the room in RoomHistory, or its flags not all dead: MonsterCount - LevelKillCounts[RoomId] (nothing when
 *   that is negative: $0F, all dead, empties any room in the history);
 * - else (all dead, out of the history) a non-recurring list id: nothing, ever;
 * - else: flags bits 6-7 and LevelKillCounts[RoomId] are cleared, the full set is made.
 */
void RoomHistory_ModifyObjCountUW(void)
{
    u8 room_id;
    bool in_history = false;
    for (s8 i = HistorySize - 1; i >= 0; i--) {
        if (RoomHistory[i] == RoomId) {
            in_history = true;
            break;
        }
    }
    if (!in_history && (RoomFlags_Get(&room_id) & KillBitsMask) == AllDeadBits) {
        if (!IsNonRecurring(MonsterListId)) {
            RoomFlag(room_id) &= ~KillBitsMask;     /* recurring monsters: forget the kills */
            LevelKillCounts[room_id] = 0;
            return;
        }
    } else {
        u8 left = MonsterCount - LevelKillCounts[RoomId];
        if ((s8)left >= 0) {
            MonsterCount = left;
            return;
        }
    }
    MonsterListId = 0;                              /* no monsters */
    MonsterCount = 0;
}

/* ------------------------------------------------------------------------------------------------
 * RoomHistory_SaveKillCountUW  bank 5 $92D7                               asm:RoomHistory_SaveKillCountUW
 * Banks the kills made in the dungeon room being left: LevelKillCounts and room flags bits 6-7.
 *
 * All dead (LevelKillCounts $0F, flags 3) when the room made no monsters, when at least one kill was made
 * and the first monster's type (RoomObjTemplateType) is non-recurring (one kill clears a boss room), or when
 * RoomKillCount >= RoomObjCount. Otherwise LevelKillCounts[RoomId] += RoomKillCount and the flags keep the
 * sum, at most 2.
 */
void RoomHistory_SaveKillCountUW(void)
{
    u8 room_id;
    u8 flags = RoomFlags_Get(&room_id);
    RoomFlag(room_id) = flags & ~KillBitsMask;

    u8 kill_bits = AllDeadBits;
    if (RoomObjCount == 0
        || (RoomKillCount != 0 && IsNonRecurring(RoomObjTemplateType))
        || RoomKillCount >= RoomObjCount) {
        LevelKillCounts[RoomId] = AllDeadKills;
    } else {
        u8 kills = LevelKillCounts[RoomId] += RoomKillCount;
        if (kills > MaxPartialKills)
            kills = MaxPartialKills;
        kill_bits = kills << 6;                     /* bits 0-1 to bits 6-7 */
    }
    RoomFlag(RoomId) |= kill_bits;
}

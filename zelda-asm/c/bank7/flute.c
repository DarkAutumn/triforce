/* bank7/flute.c: asm/bank7/flute.asm as pseudo-C.
 *
 * The flute: the tune and a freeze of play for $98 frames wherever Link is; then, in a dungeon, the flag
 * Digdogger reads; in the OW (mode 5) a flute secret in the rooms of Flute_SecretRoomIdsOW of the current
 * quest, else the whirlwind.
 *
 * The shared RTS Flute_Wield_Return is the end of Flute_Wield (and Walker_Move's early exit).
 */
#include "../zelda.h"

#define Tune1_Flute          0x10
#define FluteFreezeFrames    0x98     /* 152 frames; the play update does nothing until it runs out */
#define FluteSecretRooms     11       /* entries of Flute_SecretRoomIdsOW: 0 is the Q1 room, 1-10 Q2's */
#define Quest_First          0        /* QuestNumbers: 0 = the first quest, 1 = the second */
#define LastSecretSlot       0x09     /* the secret object goes in the highest empty slot of $09-$01 */

/* ------------------------------------------------------------------------------------------------
 * Flute_Wield  bank 7 $EF71                                                               asm:Flute_Wield
 * Uses the flute: plays the tune, freezes play for $98 frames, then acts by level, room and quest.
 *
 * Dungeon: FluteUsedState 0 -> 1, nothing else. OW outside mode 5 (a cave, the shortcut stairs room):
 * nothing more. OW, mode 5: in a secret room of the current quest a flute secret object, unless the
 * room's secret has started (SecretColorCycle) or no slot is free; anywhere else Whirlwind_Summon (with
 * its own conditions). The object or the whirlwind first update when the freeze ends.
 */
void Flute_Wield(void)
{
    Tune1Request = Tune1_Flute;
    FluteTimer = FluteFreezeFrames;

    if (CurLevel != Level_Overworld) {
        if (FluteUsedState == 0)
            FluteUsedState++;
        return;
    }
    if (GameMode != Mode_Play)
        return;

    /* Entry 0 (room $42) has its secret in Q1 only, entries 1-10 in Q2 only; elsewhere the whirlwind. */
    u8 quest = QuestNumbers[CurSaveSlot];
    int i = FluteSecretRooms - 1;
    while (i >= 0 && Flute_SecretRoomIdsOW[i] != RoomId)
        i--;
    bool secret = i >= 0 && (i == 0 ? quest == Quest_First : quest != Quest_First);
    if (!secret) {
        Whirlwind_Summon();
        return;
    }

    if (SecretColorCycle != 0)
        return;     /* already started or done in this room */
    for (u8 slot = LastSecretSlot; slot >= FirstMonster_Id; slot--) {
        if (ObjType[slot] == 0) {
            ObjType[slot] = FluteSecret;    /* it runs the rest of the secret */
            return;
        }
    }
}

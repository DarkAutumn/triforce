/* bank5/room-history-ow.c: src/bank5/room-history-ow.asm as pseudo-C.
 *
 * The submode dispatch of the inits of modes $B (enter a cave), $C (the shortcut stairs cave) and 9 (enter a
 * cellar); the overworld side of the room history: how many monsters a room makes on entry and how its kills
 * are saved on leaving; and two unused sprite helpers. An overworld room keeps its kill count in room flags
 * bits 0-2, 7 meaning all dead: a room with 7 makes nothing while it is among the 6 rooms of RoomHistory and
 * refills once it has dropped out; a count of 1-6 is taken off on every entry, so a partly cleared room never
 * refills by itself.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define RoomFlagsPtr    0x00        /* [00:01]: this level's room flags (RoomFlags_Get) */
#define MonsterListId   Tmp[0x02]   /* the room's monster list id (Room_EnterCommon) */
#define SavedKills      Tmp[0x02]   /* RoomHistory_SaveKillCountOW: the count saved so far */
#define MonsterCount    Tmp[0x03]   /* how many monsters the room makes */
#define KillsToRemove   Tmp[0x04]
#define DrawMirrored    Tmp[0x0C]   /* the unused sprite helpers */
#define FrameImage      Tmp[0x0D]
#define AnimIndex       Tmp[0x0E]
#define DrawnSlot       Tmp[0x08]

#define RoomFlag(room_id)   MEM[(u16)(W16(RoomFlagsPtr) + (room_id))]

/* Room flags bits 0-2: the overworld kill count. */
#define KillCountMask   0x07
#define AllDead         0x07
#define HistorySize     6

/* The unused sprite helpers: sprites $10 and $11. */
#define OverLinkLeftSprite  0x40
#define OverLinkRightSprite 0x44
#define NotMirrored         0

/* ------------------------------------------------------------------------------------------------
 * ModeBCave_Init  bank 5 $9080                                                         asm:ModeBCave_Init
 * Runs the current submode of the init of mode $B (entering an overworld cave).
 */
void ModeBCave_Init(void)
{
    switch (TableJump(GameSubmode, ModeBCave_Init_JumpTable)) {
    case 0: Mode_InitSubroom_Sub0();                         break;
    case 1: ModeBCave_Init_Sub1_CueCavePalettes();           break;
    case 2: Mode_InitSubroom_AdvanceSubmode();               break;
    case 3: ModeBCave_Init_LayOutCave();                     break;  /* RoomLayout_CaveOW */
    case 4: Mode_CopyNextRowAndAdvanceSubmodeWhenDone();     break;  /* the tile rows to the screen */
    case 5: ModeBCave_Init_Sub5_FillAttrsTransferTopHalf();  break;
    case 6: Mode_InitSubroom_TransferBottomHalfAttrs();      break;
    case 7: ModeBCave_Init_Sub7_EnterCave();                 break;  /* Link at the cave mouth */
    case 8: ModeBCave_Init_Sub8_WalkIn();                    break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * ModeCShortcut_Init  bank 5 $9097                                                 asm:ModeCShortcut_Init
 * Runs the current submode of the init of mode $C (entering the shortcut stairs cave).
 *
 * The same steps as ModeBCave_Init but submode 3, the layout.
 */
void ModeCShortcut_Init(void)
{
    switch (TableJump(GameSubmode, ModeCShortcut_Init_JumpTable)) {
    case 0: Mode_InitSubroom_Sub0();                         break;
    case 1: ModeBCave_Init_Sub1_CueCavePalettes();           break;
    case 2: Mode_InitSubroom_AdvanceSubmode();               break;
    case 3: ModeCShortcut_Init_LayOutShortcut();             break;  /* RoomLayout_ShortcutCaveOW */
    case 4: Mode_CopyNextRowAndAdvanceSubmodeWhenDone();     break;
    case 5: ModeBCave_Init_Sub5_FillAttrsTransferTopHalf();  break;
    case 6: Mode_InitSubroom_TransferBottomHalfAttrs();      break;
    case 7: ModeBCave_Init_Sub7_EnterCave();                 break;
    case 8: ModeBCave_Init_Sub8_WalkIn();                    break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * RoomHistory_ModifyObjCountOW  bank 5 $90AE                             asm:RoomHistory_ModifyObjCountOW
 * Reduces the monster count of the overworld room being entered by its saved kill count.
 *
 * MonsterCount comes from the room's attributes. Saved count (room flags bits 0-2):
 * - 7 and the room not among the 6 of RoomHistory: the count is cleared and the room makes its full set (the
 *   only way an overworld room refills);
 * - 7 and the room in RoomHistory: nothing is made (list id and count 0);
 * - 0: the full set;
 * - 1-6: MonsterCount less the count (nothing when that is negative), in or out of the history.
 */
void RoomHistory_ModifyObjCountOW(void)
{
    u8 room_id;
    bool in_history = false;
    for (s8 i = HistorySize - 1; i >= 0; i--) {
        if (RoomHistory[i] == RoomId) {
            in_history = true;
            break;
        }
    }
    if (!in_history && (RoomFlags_Get(&room_id) & KillCountMask) == AllDead) {
        RoomFlag(room_id) &= ~KillCountMask;    /* forget the kills: the full set */
        return;
    }

    u8 saved_kills = RoomFlags_Get(&room_id) & KillCountMask;
    if (saved_kills == 0)
        return;
    if (saved_kills != AllDead) {
        KillsToRemove = saved_kills;
        u8 left = MonsterCount - KillsToRemove;
        if ((s8)left >= 0) {
            MonsterCount = left;
            return;
        }
    }
    MonsterListId = 0;                          /* no monsters */
    MonsterCount = 0;
}

/* ------------------------------------------------------------------------------------------------
 * RoomHistory_SaveKillCountOW  bank 5 $90E5                               asm:RoomHistory_SaveKillCountOW
 * Adds the kills made in the overworld room being left to the kill count in its room flags.
 *
 * New count = the saved one + RoomKillCount, at most 7; 7 at once when RoomKillCount >= RoomObjCount, which
 * includes a room that made no monsters (RoomObjCount is the count after the history took its share).
 */
void RoomHistory_SaveKillCountOW(void)
{
    u8 room_id;
    SavedKills = RoomFlags_Get(&room_id) & KillCountMask;
    RoomFlag(room_id) &= ~KillCountMask;

    u8 kills = AllDead;                         /* killed everything the room made */
    if (RoomKillCount < RoomObjCount) {
        kills = (RoomKillCount & KillCountMask) + SavedKills;
        if (kills >= AllDead)
            kills = AllDead;
    }
    RoomFlag(room_id) |= kills;
}

/* ------------------------------------------------------------------------------------------------
 * Mode9Cellar_Init  bank 5 $910A                                                     asm:Mode9Cellar_Init
 * Runs the current submode of the init of mode 9 (entering a dungeon cellar).
 */
void Mode9Cellar_Init(void)
{
    switch (TableJump(GameSubmode, Mode9Cellar_Init_JumpTable)) {
    case 0: Mode_InitSubroom_Sub0();                         break;
    case 1: Mode9Cellar_Init_Sub1_FadeOutLevel();            break;
    case 2: Mode_InitSubroom_AnimateFade();                  break;
    case 3: Mode9Cellar_Init_LayOutCellar();                 break;  /* tunnel or item cellar */
    case 4: Mode_CopyNextRowAndAdvanceSubmodeWhenDone();     break;  /* the tile rows to the screen */
    case 5: Mode9Cellar_Init_Sub5_TransferAttrs();           break;
    case 6: Mode9Cellar_Init_Sub6_FadeInCellar();            break;
    case 7: Mode_InitSubroom_AnimateFade();                  break;
    case 8: Mode9Cellar_Init_Sub8_EnterCellar();             break;
    case 9: Mode9Cellar_Init_Sub9_WalkIn();                  break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Unused_DrawObjectNotMirroredOverLink_Bank5  bank 5 $9123   asm:Unused_DrawObjectNotMirroredOverLink_Bank5
 * Unused copy of bank 4's Sprite_DrawObjNotMirroredOverLink: draws object X unmirrored in sprites $10/$11.
 *
 * Nothing refers to it. The LDY #$01 after its branch, the body of the mirrored entry in bank 4, has no label
 * in this copy and cannot run.
 */
void Unused_DrawObjectNotMirroredOverLink_Bank5(u8 frame_image /*A*/, u8 obj_index /*X*/)
{
    Unused_DrawObjectOverLinkTail_Bank5(frame_image, obj_index, NotMirrored);
}

/* ------------------------------------------------------------------------------------------------
 * Unused_DrawObjectOverLinkTail_Bank5  bank 5 $9129                 asm:Unused_DrawObjectOverLinkTail_Bank5
 * Unused shared tail of the copy above (bank 4: Sprite_DrawObjMirroredOverLink after its LDY #$01).
 *
 * mirrored: 1 to mirror, 0 not. The animation index is the object type + 1; the left half goes to sprite $10,
 * the right half to sprite $11.
 */
void Unused_DrawObjectOverLinkTail_Bank5(u8 frame_image /*A*/, u8 obj_index /*X*/, u8 mirrored /*Y*/)
{
    DrawMirrored = mirrored;
    u8 anim_index = ObjType[obj_index] + 1;
    FrameImage = frame_image;
    AnimIndex = anim_index;
    DrawnSlot = obj_index;
    LeftSpriteOffset = OverLinkLeftSprite;
    Anim_DrawObjectWithAnimAndSpecificSprites(OverLinkRightSprite, obj_index);
}

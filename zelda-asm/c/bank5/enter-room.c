/* bank5/enter-room.c: asm/bank5/enter-room.asm as pseudo-C.
 *
 * Mode 4 (enter room) init and the room entry shared by modes 4, 9, $B and $C: clears per-room RAM, places
 * Link, decodes the room's monster list and count (lowered by the kills the room history remembers), fills
 * the object types and sets the overworld tile object. Mode 7 enters mode 4 at submode 1 (redraw rows after
 * a scroll into a dark room), then 2 (fade in after leaving an unlit dark room), 3 (the fade) and 0.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define MonsterListId   Tmp[0x02]   /* the room's monster list id; the room history and Spawn_AssignPositions read it */
#define MonsterCount    Tmp[0x03]   /* how many monsters; the room history lowers it */
#define MonsterListPtr  0x04        /* [04:05]: the list of object types for ids $62 and up */

/* Mode 4 init submodes (GameSubmode). */
#define EnterInit_Enter     0
#define EnterInit_Redraw    1       /* only after a scroll into a dark room */
#define EnterInit_FadeTest  2
#define NoRow               0x80    /* CurRow bit 7: no row to copy */
#define FadeDarkToLight     0xC0    /* FadeCycle: series $C, the reverse of the fade to black */

/* Coming out of a cave, dungeon or cellar onto the overworld. */
#define ExitColumnMask      0xF0    /* LevelBlockAttrsA: X = high nibble * $10 */
#define ExitRowMask         0x07    /* LevelBlockAttrsF bits 2-0: the row, from the second one */
#define ExitRowShift        4
#define ExitRowTopY         0x4D    /* $50, the second square row, less 3 (Link's Y is 3 above the row top) */
#define EntranceTile        0x24    /* the black opening Link walks out of */
#define WalkOutDistance     0x10    /* he starts this far below and walks up */
#define Sfx_Stairs          0x08    /* EffectRequest */

/* Room to room in a dungeon. */
#define RoomLeftX           0x00
#define RoomRightX          0xF0
#define OtherDoorWalkIn     2       /* Mode4Enter_WalkInGridOffsets: $28 / -$28 past a wall or door */

/* The per-room RAM zeroed on entry, $0300-$051F; the default speed of the slots reset after it. */
#define PerRoomRamLastPage  0x05
#define PerRoomRamLastLow   0x1F
#define DefaultQSpeed       0x20    /* 0.5 pixels per frame */

/* The room's monster list. */
#define ListIdMask          0x3F    /* LevelBlockAttrsC bits 5-0 */
#define ListIdHighBit       0x80    /* LevelBlockAttrsD bit 7 ... */
#define ListIdHigh          0x40    /* ... is bit 6 of the id */
#define FoeCountShift       6       /* LevelBlockAttrsC bits 7-6: which LevelInfo_FoeCounts */
#define FirstSingleObject   0x32    /* ids $32-$61: one boss or single object */
#define FirstObjList        0x62    /* ids $62 and up: a list of types */

/* Link after the entry. */
#define LinkEnterAnimCounter 4

/* Overworld rooms with the dock. */
#define DockRoomA           0x3F
#define DockRoomB           0x55

/* ------------------------------------------------------------------------------------------------
 * Mode4Enter_Init  bank 5 $877B                                                   asm:Mode4Enter_Init
 * Mode 4 (enter room) init: runs submode 1, 2 or 3, or (submode 0) the common room entry.
 *
 * Mode 7 enters at submode 1 and the order is 1, 2, (3,) 0; other modes enter at 0. Submode 1 does nothing
 * unless CurRow is a row, which mode 7 arranges only after scrolling into a dark dungeon room: it then sends
 * the $16 play-area rows to NT 0 again, one a frame. The tile map has not changed since the scroll, so the
 * picture stays the same and the room is only entered 21 frames later.
 * Submode 2 finds the room Link came from (one step from here against his direction) and fades in when it
 * was dark, not lit by a candle, and this one is not dark.
 */
void Mode4Enter_Init(void)
{
    u8 submode = GameSubmode;
    if (submode == EnterInit_Enter) {
        Room_EnterCommon();
        return;
    }
    if (submode == EnterInit_Redraw) {
        if (!(CurRow & NoRow) && !Transfer_CopyNextPlayAreaRow())
            return;                         /* more rows to go */
        GameSubmode++;
        return;
    }
    if (submode != EnterInit_FadeTest) {
        Mode4Enter_Init_Sub3();
        return;
    }

    if (Room_IsDark_Bank5(RoomId)) {
        Mode4Enter_Init_GoToSub0();         /* this room is dark: no fade-in */
        return;
    }
    u8 step = Room_CalcNextRoomByDir(ObjDir[Link_Id]) - RoomId;
    u8 prev_room_id = Math_Negate(step) + RoomId;
    if (!Room_IsDark_Bank5(prev_room_id) || CandleState != 0) {
        Mode4Enter_Init_GoToSub0();         /* it was lit, or lit by a candle: the palette is bright */
        return;
    }
    Palette_SetFadeCycleAndAdvanceSubmode(FadeDarkToLight);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Palette_SetFadeCycleAndAdvanceSubmode  bank 5 $87B3           asm:Palette_SetFadeCycleAndAdvanceSubmode
 * Starts a palette fade and advances the submode.
 *
 * fade_cycle: the high nibble is the fade series, the low nibble the step.
 */
void Palette_SetFadeCycleAndAdvanceSubmode(u8 fade_cycle /*A*/)
{
    FadeCycle = fade_cycle;
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode4Enter_Init_Sub3  bank 5 $87B9                                         asm:Mode4Enter_Init_Sub3
 * Mode 4 init submode 3: runs the fade-in each frame; when it is done, falls into the next label.
 */
void Mode4Enter_Init_Sub3(void)
{
    if (!Palette_AnimateFade())
        return;                             /* still fading */
    Mode4Enter_Init_GoToSub0();             /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode4Enter_Init_GoToSub0  bank 5 $87BE                                 asm:Mode4Enter_Init_GoToSub0
 * Sets mode 4's submode to 0 (enter the room next frame) and clears CandleState.
 */
void Mode4Enter_Init_GoToSub0(void)
{
    GameSubmode = EnterInit_Enter;
    CandleState = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Room_EnterCommon  bank 5 $87C6                                                 asm:Room_EnterCommon
 * Common room entry: clears per-room state, places Link, creates the room's monsters and tile object.
 *
 * Used by modes 4 (submode 0), 9 (cellar), $B (cave) and $C (shortcut). Zeroes $0300-$051F, then resets
 * object slots $0B..1 for their spawn cloud. Two ways in:
 * - out of a cave, dungeon or cellar (UndergroundExitType set): in the overworld Link stands at the room's
 *   exit (X = attribute A's high nibble * $10, Y = attribute F bits 2-0 * $10 + $4D), $10 pixels lower when
 *   he went in by the opening and walks up to it; he faces down, no walk-in;
 * - from the next room: Link is in the doorway of his direction, the open door behind him gets the close
 *   command; in a dungeon he starts at the left or right edge and walks in $18 pixels past an open or key
 *   door, $28 past any other.
 * Monster list id = attribute C bits 5-0 plus $40 for attribute D bit 7; count = LevelInfo_FoeCounts[attribute
 * C bits 7-6], 1 for ids $32-$61. The room history lowers the count by remembered kills; a cellar makes none
 * from the list. Ids below $62 put that type in slots 1..count; ids $62 and up copy count types from list
 * id - $62. Ends by falling into Link_DrawBetweenRooms.
 */
void Room_EnterCommon(void)
{
    Sprite_DrawBetweenRooms();
    Link_ResetStateAndClock();              /* Link's state = 0; clock off */
    Util_ClearRam0300UpTo(PerRoomRamLastPage, PerRoomRamLastLow);  /* per-room object arrays, room variables */
    TriggeredDoorCmd = DoorCmd_None;
    TriggeredDoorDir = Dir_None;
    RoomAttrsF = LevelBlockAttrsF[RoomId];
    Obj_ResetWeaponSlotsAndLadder();

    u8 grid_offset;
    if (UndergroundExitType != 0) {
        /* Out of a cave, dungeon or cellar. Leaving a cellar inside a dungeon, Link's position is left alone. */
        if (CurLevel == Level_Overworld) {
            ObjX[Link_Id] = LevelBlockAttrsA[RoomId] & ExitColumnMask;
            u8 exit_y = (u8)((LevelBlockAttrsF[RoomId] & ExitRowMask) << ExitRowShift) + ExitRowTopY;
            ObjY[Link_Id] = exit_y;
            /* By stairs Link appears at the exit; by the opening he starts below it and walks up (the mode 4
             * update moves him 1 pixel every 4 frames until ObjY = StairsTargetY). */
            if (UndergroundEntranceTile == EntranceTile) {
                StairsTargetY = exit_y;
                ObjY[Link_Id] = exit_y + WalkOutDistance;
                EffectRequest = Sfx_Stairs;
            }
        }
        ObjDir[Link_Id] = Dir_Down;
        DoorwayDir = Dir_None;
        grid_offset = 0;
    } else {
        /* From the next room: Link's direction is the way he travelled. */
        DoorwayDir = ObjDir[Link_Id];
        u8 dir_index;
        u8 entry_side = Dir_GetOpposite(ObjDir[Link_Id], &dir_index);
        TriggeredDoorDir = entry_side & CurOpenedDoors;
        if (TriggeredDoorDir != 0)
            TriggeredDoorCmd = DoorCmd_Close;   /* the open door he came through closes */

        if (CurLevel == Level_Overworld) {
            grid_offset = 0;                    /* Link stays where the scroll left him */
        } else {
            /* Facing right he starts at the left edge, facing left at the right edge. */
            if (ObjDir[Link_Id] & Dir_Horizontal)
                ObjX[Link_Id] = (ObjDir[Link_Id] & Dir_Right) ? RoomLeftX : RoomRightX;

            /* Index 0 or 1 (Link faces left or up, right or down): $18 or -$18 past an open or key door. */
            u8 offset_index;
            u8 door_type = Door_GetPassedType(&offset_index) & DoorType_Mask;
            if (door_type != DoorType_Open && door_type != DoorType_Locked && door_type != DoorType_Locked2)
                offset_index += OtherDoorWalkIn;
            grid_offset = Mode4Enter_WalkInGridOffsets[offset_index];
        }
    }
    ObjGridOffset[Link_Id] = grid_offset;   /* signed walk-in distance */
    Room_SetUpObjBounds();

    /* The play update walks the slots from $0B down. */
    CurObjIndex = LastMonster_Id;
    for (u8 slot = LastMonster_Id; slot != 0; slot--) {
        ObjUninitialized[slot]--;           /* 0 -> $FF: the type's init routine has not run */
        u8 zero = Shove_Reset(slot);        /* no knockback */
        ObjState[slot] = zero;
        ObjDir[slot] = zero;
        ObjStunTimer[slot] = zero;
        ObjAnimCounter[slot]++;             /* 1 */
        ObjMetastate[slot]++;               /* 1: the first spawn-cloud state */
        ObjQSpeedFrac[slot] = DefaultQSpeed;
    }

    u8 attrs_c = LevelBlockAttrsC[RoomId];
    MonsterListId = attrs_c & ListIdMask;
    if (LevelBlockAttrsD[RoomId] & ListIdHighBit)
        MonsterListId += ListIdHigh;
    u8 count = LevelInfo_FoeCounts[attrs_c >> FoeCountShift];
    if (MonsterListId < FirstObjList && MonsterListId >= FirstSingleObject)
        count = 1;                          /* a boss or other single object */
    MonsterCount = count;

    /* The room history lowers the count by the kills it remembers, and zeroes the id when none are left. */
    if (CurLevel == Level_Overworld) {
        RoomHistory_ModifyObjCountOW();
    } else {
        RoomHistory_ModifyObjCountUW();
        if (GameMode == Mode_Cellar) {
            MonsterListId = 0;              /* Spawn_AssignPositions makes the cellar's Keese */
            MonsterCount = 0;
        }
    }

    RoomObjCount = MonsterCount;
    if (MonsterCount != 0 && MonsterListId != 0) {
        if (MonsterListId < FirstObjList) {
            /* An object type: in slots 1..count. */
            u8 slot = FirstMonster_Id;
            do {
                ObjType[slot] = MonsterListId;
                slot++;
            } while (--MonsterCount != 0);
        } else {
            /* A list: copy its first count types (a type of 0 leaves a slot empty). */
            u8 list_offset = (u8)((MonsterListId - FirstObjList) << 1);
            SetW16(MonsterListPtr, Spawn_ObjListAddrs[list_offset] | Spawn_ObjListAddrs[(u8)(list_offset + 1)] << 8);
            u8 i = 0;
            do {
                ObjType[FirstMonster_Id + i] = MEM[(u16)(W16(MonsterListPtr) + i)];
                i++;
            } while (i != MonsterCount);
        }
        RoomObjTemplateType = ObjType[FirstMonster_Id];  /* read by the dungeon kill-count save and the food */
    }

    Spawn_AssignPositions();                /* slots 1-9; the cellar's Keese; the cave person */
    if (CurLevel == Level_Overworld)
        Room_SetUpTileObjOW();
    StatusBar_UpdateLinkPositionMarker();

    ObjStunTimer[Link_Id] = 0;
    ObjShoveDir[Link_Id] = Dir_None;
    ObjShoveDistance[Link_Id] = 0;
    ObjAnimCounter[Link_Id] = LinkEnterAnimCounter;
    Link_InitSpeed();
    Room_RunEntryTasks_MarkVisited();
    Link_DrawBetweenRooms();                /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_DrawBetweenRooms  bank 5 $8929                                       asm:Link_DrawBetweenRooms
 * Draws Link for a frame between rooms; behind the background while he is leaving underground.
 *
 * No draw in modes $B and $C; in a dungeon Link_EndMoveAndAnimateBetweenRooms returns without drawing.
 * Leaving a cave, cellar or dungeon, Link's two sprites get background priority.
 */
void Link_DrawBetweenRooms(void)
{
    Sprite_ResetCurIndex();
    if (GameMode != Mode_Cave && GameMode != Mode_ShortcutStairs)
        Link_EndMoveAndAnimateBetweenRooms();
    if (UndergroundExitType != 0)
        Link_PutSpritesBehindBackground();
}

/* ------------------------------------------------------------------------------------------------
 * Room_SetUpTileObjOW  bank 5 $8941                                           asm:Room_SetUpTileObjOW
 * Puts the overworld room's tile object in object slot $0B and activates it.
 *
 * Rooms $3F and $55 always get the dock (its X and Y are not set here). Other rooms get the tile object the
 * layout found (type 0 when there is none); the layout's record of it is cleared.
 */
void Room_SetUpTileObjOW(void)
{
    u8 type;
    if (RoomId == DockRoomA || RoomId == DockRoomB) {
        type = Dock;
    } else {
        ObjX[LastMonster_Id] = RoomTileObjX;
        ObjY[LastMonster_Id] = RoomTileObjY;
        type = RoomTileObjType;
    }
    ObjType[LastMonster_Id] = type;
    ObjState[LastMonster_Id] = Room_ResetTileObjInfo();    /* returns 0: state 0 */
}

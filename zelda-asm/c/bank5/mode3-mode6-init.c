/* bank5/mode3-mode6-init.c: asm/bank5/mode3-mode6-init.asm as pseudo-C.
 *
 * Mode 3 (unfurl) init submodes 2-8: the first room's attributes, the status bar, the "LEVEL-n" text, the
 * first room's layout and Link's start position. The room bounds for objects (overworld and dungeon). Mode 6
 * (leave room) init: how far Link walks through a door. The weapon slot reset, the door Link passes, and the
 * transfer record of half the play area attributes.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define FindDoorDir     Tmp[0x02]   /* Door_FindTypeByDirBit's argument: a direction bit */
#define FacingRightDown Tmp[0x0F]   /* Door_GetPassedType: 1 if Link faces right or down */

/* TileBufSelector: the static transfer buffers. */
#define TileBuf_LevelNumber    0x0C   /* Transfer_LevelNumberBuf: "LEVEL-n" */
#define TileBuf_StatusBar      0x0E   /* Transfer_StatusBarStaticsBuf: the status bar's fixed tiles */
#define TileBuf_LevelPalettes  0x18   /* LevelInfo_PalettesTransferBuf */
#define TileBuf_StatusBarMap   0x44   /* LevelInfo_StatusBarMapTransferBuf */
#define LevelNumberChar        9      /* the n of "LEVEL-n" in Transfer_LevelNumberBuf */

/* PlayAreaAttrs halves for name table 0: the PPU address low byte and the last offset. */
#define NT0AttrsTopLo       0xD0    /* $23D0 */
#define AttrsTopHalfLast    0x17
#define NT0AttrsBottomLo    0xE8    /* $23E8 */
#define AttrsBottomHalfLast 0x2F
#define AttrsHalfSize       0x18    /* 24 bytes */
#define TransferEnd         0xFF

/* Mode 3 submode 8: the curtain columns (tile column + 1) kept in the X bytes of slots $0C and $0D, and
 * where Link starts. */
#define CurtainLeft_Id      0x0C
#define CurtainRight_Id     0x0D
#define CurtainLeftStart    0x10
#define LinkStartX          0x78    /* the middle of the room */

/* Room_ObjBoundsOW: five bounds, the dungeon's five after them. */
#define ObjBoundsCount      5
#define ObjBoundsUWOffset   5

/* Mode 6: Mode6Leave_LinkGridOffsets index 2, no walk; door type 2 requests the "secret found" tune. */
#define NoWalkOut           2
#define Tune_Secret         0x04

/* Obj_ResetWeaponSlotsAndLadder: the six weapon slots $0D-$12. */
#define WeaponSlotsLast     5

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_Sub2_FillAttrsCuePalettes  bank 5 $B000      asm:Mode3Unfurl_Init_Sub2_FillAttrsCuePalettes
 * Mode 3 init, submode 2: builds the first room's attribute bytes and cues the level palettes.
 */
void Mode3Unfurl_Init_Sub2_FillAttrsCuePalettes(void)
{
    Room_FillPlayAreaAttrs(RoomId);
    Mode3Unfurl_Init_SelectTransferBuf(TileBuf_LevelPalettes);
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_Sub3_TransferTopHalfAttrs  bank 5 $B009      asm:Mode3Unfurl_Init_Sub3_TransferTopHalfAttrs
 * Submode step: cues the top half of PlayAreaAttrs (24 bytes) for PPU $23D0; next submode.
 *
 * Mode 3 init submode 3; the attribute steps of modes $A, $B and $C jump here too.
 */
void Mode3Unfurl_Init_Sub3_TransferTopHalfAttrs(void)
{
    Transfer_CuePlayAreaAttrsHalfNT0AndAdvanceSubmode(NT0AttrsTopLo, AttrsTopHalfLast);
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_Sub4_TransferBottomHalfAttrs  bank 5 $B010  asm:Mode3Unfurl_Init_Sub4_TransferBottomHalfAttrs
 * Submode step: cues the bottom half of PlayAreaAttrs (24 bytes) for PPU $23E8; next submode.
 *
 * Mode 3 init submode 4; also called by Mode_InitSubroom_TransferBottomHalfAttrs.
 */
void Mode3Unfurl_Init_Sub4_TransferBottomHalfAttrs(void)
{
    Transfer_CuePlayAreaAttrsHalfNT0AndAdvanceSubmode(NT0AttrsBottomLo, AttrsBottomHalfLast);
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_Sub5_CueStatusBar  bank 5 $B016                asm:Mode3Unfurl_Init_Sub5_CueStatusBar
 * Mode 3 init, submode 5: cues the fixed tiles of the status bar; next submode.
 */
void Mode3Unfurl_Init_Sub5_CueStatusBar(void)
{
    Mode3Unfurl_Init_SelectTransferBuf(TileBuf_StatusBar);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_SelectTransferBuf  bank 5 $B018                asm:Mode3Unfurl_Init_SelectTransferBuf
 * Stores static transfer buffer selector A in TileBufSelector and goes to the next submode.
 */
void Mode3Unfurl_Init_SelectTransferBuf(u8 selector /*A*/)
{
    TileBufSelector = selector;
    Mode3Unfurl_Init_AdvanceSubmode();                          /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_AdvanceSubmode  bank 5 $B01A                      asm:Mode3Unfurl_Init_AdvanceSubmode
 * Shared exit of the mode 3 init submodes in this file: next submode.
 */
void Mode3Unfurl_Init_AdvanceSubmode(void)
{
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_Sub6_CueStatusBarMap  bank 5 $B01D          asm:Mode3Unfurl_Init_Sub6_CueStatusBarMap
 * Mode 3 init, submode 6: cues the status bar map (in a dungeon only if Link has its map).
 */
void Mode3Unfurl_Init_Sub6_CueStatusBarMap(void)
{
    if (CurLevel != Level_Overworld && Inv_HasMap() == 0) {
        Mode3Unfurl_Init_AdvanceSubmode();                      /* no map: nothing to cue */
        return;
    }
    Mode3Unfurl_Init_SelectTransferBuf(TileBuf_StatusBarMap);
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_Sub7_CueLevelNumber  bank 5 $B02A            asm:Mode3Unfurl_Init_Sub7_CueLevelNumber
 * Mode 3 init, submode 7: in a dungeon, cues the "LEVEL-n" text of the status bar; next submode.
 */
void Mode3Unfurl_Init_Sub7_CueLevelNumber(void)
{
    u8 level_number = LevelInfo_LevelNumber;
    if (level_number == 0) {
        Mode3Unfurl_Init_AdvanceSubmode();                      /* the overworld: no text */
        return;
    }
    Transfer_LevelNumberBuf[LevelNumberChar] = level_number;
    Mode3Unfurl_Init_SelectTransferBuf(TileBuf_LevelNumber);
}

/* ------------------------------------------------------------------------------------------------
 * Mode3Unfurl_Init_Sub8_LayOutRoomPlaceLink  bank 5 $B036  asm:Mode3Unfurl_Init_Sub8_LayOutRoomPlaceLink
 * Mode 3 init, submode 8: lays out the first room, arms the curtain, places Link, starts the update.
 *
 * Mode3Unfurl_Update then opens the curtain from the middle outward: each step copies the two columns,
 * takes 1 from ObjX+$0C and adds 1 to ObjX+$0D; mode 3 ends when ObjX+$0C reaches 0. IsVideoHeldOff = 0
 * (submode 0 set it): from now on the NMI turns the video on in any frame without a static transfer.
 */
void Mode3Unfurl_Init_Sub8_LayOutRoomPlaceLink(void)
{
    RoomLayout_LayOutRoom();
    ObjX[CurtainLeft_Id] = CurtainLeftStart;
    ObjX[CurtainRight_Id] = CurtainLeftStart + 1;
    IsVideoHeldOff = 0;
    ObjDir[Link_Id] = Dir_Up;
    ObjX[Link_Id] = LinkStartX;
    ObjY[Link_Id] = LevelInfo_StartY;
    Mode_BeginUpdate();
}

/* ------------------------------------------------------------------------------------------------
 * Room_SetUpObjBounds  bank 5 $B05E                                              asm:Room_SetUpObjBounds
 * Copies the five room bound values of the overworld or of dungeons to RoomBoundLeft onward.
 *
 * RoomBoundLeft, RoomBoundRight, RoomBoundUp, RoomBoundDown, RoomFirstUnwalkableTile; in the overworld
 * also DoorwayDir = 0 (no doorways there). Runs on every room entry, so it puts RoomFirstUnwalkableTile
 * back after a room that raised it (the flute's pond).
 */
void Room_SetUpObjBounds(void)
{
    u8 offset = ObjBoundsUWOffset;
    if (CurLevel == Level_Overworld) {
        offset = 0;
        DoorwayDir = Dir_None;
    }
    for (u8 i = 0; i != ObjBoundsCount; i++)
        (&RoomBoundLeft)[i] = Room_ObjBoundsOW[offset + i];
}

/* ------------------------------------------------------------------------------------------------
 * Mode6Leave_Init  bank 5 $B07A                                                      asm:Mode6Leave_Init
 * Mode 6 (leave room) init: resets Link, banks the kill count, sets how far he walks to the edge.
 *
 * Overworld: offset 0, so the mode 4/6 update goes on to the scroll at once. Dungeon: through a false
 * wall (types 2, 3) or a bombable wall (4) Link starts at +$28 facing left or up, -$28 facing right or
 * down, and walks to +8 or -8 ($20 pixels) before the scroll; any other door, offset 0. Type 2 requests the
 * "secret found" tune, type 3 does not. Link_ResetStateAndClock also stops the clock. Room_RunEntryTasks
 * (in mode 6: the room item and push block, the room history, Mode_BeginUpdate) returns here.
 */
void Mode6Leave_Init(void)
{
    Link_ResetStateAndClock();
    Sprite_DrawBetweenRooms();
    if (CurLevel != Level_Overworld)
        Sprite_WriteBlankPrioritySprites();
    Link_EndMoveAndAnimateBetweenRooms();   /* draws Link in the overworld; returns at once in a dungeon */
    RoomHistory_SaveKillCount();

    u8 offset_index = NoWalkOut;
    if (CurLevel != Level_Overworld) {
        u8 facing_right_down;
        u8 door_type = Door_GetPassedType(&facing_right_down);
        if ((door_type & DoorType_Mask) == DoorType_FalseWall)
            Tune1Request = Tune_Secret;
        door_type &= DoorType_Mask;
        if (door_type >= DoorType_FalseWall && door_type < DoorType_Locked)
            offset_index = facing_right_down;   /* Link crosses the wall */
    }
    ObjGridOffset[Link_Id] = Mode6Leave_LinkGridOffsets[offset_index];
    Room_RunEntryTasks();
    Obj_ResetWeaponSlotsAndLadder();        /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Obj_ResetWeaponSlotsAndLadder  bank 5 $B0B6                          asm:Obj_ResetWeaponSlotsAndLadder
 * Clears the ladder slot and the state of Link's six weapon slots ($0D-$12).
 *
 * Runs on every room change: a sword, shot, boomerang, food, bomb, fire, rod or arrow that is out is gone.
 */
void Obj_ResetWeaponSlotsAndLadder(void)
{
    LadderSlot = 0;
    for (s8 i = WeaponSlotsLast; i >= 0; i--)
        ObjState[Sword_Id + i] = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Door_GetPassedType  bank 5 $B0C3                                                asm:Door_GetPassedType
 * Gets the type of the dungeon door Link passes: ahead of him in mode 6, behind him otherwise.
 *
 * Returns the door type; facing_right_down = [0F] = 1 if Link faces right or down, else 0. In mode 4 Link
 * already faces into the new room, so the door he came through is on the opposite side.
 */
u8 Door_GetPassedType(u8 *facing_right_down /*Y*/)
{
    FacingRightDown = (ObjDir[Link_Id] & (Dir_Right | Dir_Down)) ? 1 : 0;
    u8 door_dir = ObjDir[Link_Id];
    if (GameMode != Mode_LeaveRoom) {
        u8 dir_index;
        door_dir = Dir_GetOpposite(door_dir, &dir_index);
    }
    FindDoorDir = door_dir;
    u8 door_type = Door_FindTypeByDirBit();
    *facing_right_down = FacingRightDown;
    return door_type;
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_CopyPlayAreaAttrsHalf  bank 5 $B0E1                        asm:Transfer_CopyPlayAreaAttrsHalf
 * Writes a transfer record of 24 play area attribute bytes at the start of DynTileBuf.
 *
 * attrs_last = the offset in PlayAreaAttrs of the last byte ($17 top half, $2F bottom half); the bytes go
 * in from the last back to the first. Always at offset 0 of DynTileBuf; DynTileBufLen is not changed.
 */
void Transfer_CopyPlayAreaAttrsHalf(u8 addr_lo /*A*/, u8 addr_hi /*X*/, u8 attrs_last /*Y*/)
{
    DynTileBuf[0] = addr_hi;
    DynTileBuf[1] = addr_lo;
    DynTileBuf[2] = AttrsHalfSize;
    DynTileBuf[3 + AttrsHalfSize] = TransferEnd;
    for (u8 n = AttrsHalfSize; n != 0; n--) {
        DynTileBuf[2 + n] = PlayAreaAttrs[attrs_last];
        attrs_last--;
    }
}

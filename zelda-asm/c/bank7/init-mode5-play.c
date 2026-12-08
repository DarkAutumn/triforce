/* bank7/init-mode5-play.c: src/bank7/init-mode5-play.asm as pseudo-C.
 *
 * The init of mode 5 (one frame): Link drawn, the sprite palette row 7 chosen (a boss's own row in a
 * dungeon; by the tile object in the OW), then the room tasks shared with the other room inits: object
 * bounds, the visited flag, the room's item and push block, the room history, the boss roar or the
 * whirlwind drop-off, and Mode_BeginUpdate.
 */
#include "../zelda.h"

#define TileObj_Id               0x0B   /* the OW room's tile object is in slot $0B */
#define BossPalettes             9      /* entries of Palette_BossObjTypes */
#define SecretTuneRoom           0x0F   /* OW room $0F plays the secret tune when walked into */
#define Tune1_Secret             0x04
#define RoomAttrB_InnerPaletteOdd 0x01  /* LevelBlockAttrsB: bit 0 of the room's inner palette */
#define TileBuf_LevelPaletteRow7 0x06   /* TileBufSelector: Transfer_LevelPaletteRow7Buf */
#define TileBuf_GhostPaletteRow7 0x20
#define TileBuf_GreenPaletteRow7 0x22
#define TileBuf_BrownPaletteRow7 0x24
#define TileBuf_RedArmosRow7     0x7A
#define PaletteRowColors         4
#define RecordHeader             3      /* a transfer record: address high, low, count */
#define LevelRow7Colors          (RecordHeader + 7 * PaletteRowColors)   /* row 7 of the level palettes */
#define RoomHistoryLength        6
#define LoopIndexRunOut          0xFF   /* the X a DEX / BPL loop leaves */

/* ------------------------------------------------------------------------------------------------
 * Mode5Play_Init  bank 7 $EA6B                                                         asm:Mode5Play_Init
 * Mode 5 init: draws Link, cues the palette for sprite palette row 7, then runs the room tasks.
 *
 * Dungeon: Aquamentus, Ganon, Digdogger, Dodongo and Gleeok $43-$45 in slot 1 have their own row; any
 * other (Gleeok $42 too) gets row 7 of the level palettes. OW, by the tile object in slot $0B: the
 * gravestone the ghost row, the armos and the rock by bit 0 of the room's inner palette, anything else the
 * red armos row. OW room $0F plays the secret tune when Link walks in (not out of underground).
 */
void Mode5Play_Init(void)
{
    Sprite_DrawBetweenRooms();
    Link_EndMoveAndAnimate(Unused);

    u8 selector;
    if (CurLevel != Level_Overworld) {
        int i = BossPalettes - 1;
        while (i >= 0 && Palette_BossObjTypes[i] != ObjType[FirstMonster_Id])
            i--;
        if (i >= 0) {
            selector = Palette_BossTransferBufSelectors[i];
        } else {
            for (int color = PaletteRowColors - 1; color >= 0; color--)
                Transfer_LevelPaletteRow7Buf[RecordHeader + color] = LevelInfo_PalettesTransferBuf[LevelRow7Colors + color];
            selector = TileBuf_LevelPaletteRow7;
        }
    } else {
        if (RoomId == SecretTuneRoom && UndergroundExitType == 0)
            Tune1Request = Tune1_Secret;
        u8 tile_obj = ObjType[TileObj_Id];
        if (tile_obj == Gravestone) {
            selector = TileBuf_GhostPaletteRow7;
        } else if (tile_obj == ArmosStatue || tile_obj == Rock) {
            /* An odd inner palette: the ghost row for the armos, brown for the rock; even: green. */
            selector = tile_obj == Rock ? TileBuf_BrownPaletteRow7 : TileBuf_GhostPaletteRow7;
            if (!(LevelBlockAttrsB[RoomId] & RoomAttrB_InnerPaletteOdd))
                selector = TileBuf_GreenPaletteRow7;
        } else {
            selector = TileBuf_RedArmosRow7;    /* any other tile object, or none */
        }
    }
    TileBufSelector = selector;
    Room_RunEntryTasks_SetBounds();     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Room_RunEntryTasks_SetBounds  bank 7 $EACB                             asm:Room_RunEntryTasks_SetBounds
 * Room tasks, entry 1 of 3: sets the object bounds for the overworld or a dungeon (falls through).
 *
 * Also reached from ModeBCave_Init_Sub7_EnterCave.
 */
void Room_RunEntryTasks_SetBounds(void)
{
    Room_SetUpObjBounds();
    Room_RunEntryTasks_MarkVisited();   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Room_RunEntryTasks_MarkVisited  bank 7 $EAD3                         asm:Room_RunEntryTasks_MarkVisited
 * Room tasks, entry 2 of 3: in a dungeon marks the room visited and blanks the priority sprites.
 *
 * Also reached from Room_EnterCommon (modes 4, 9, $B, $C): a dungeon room is visited when entered.
 */
u8 Room_RunEntryTasks_MarkVisited(void)  /* returns X */
{
    if (CurLevel != Level_Overworld) {
        RoomFlags_MarkVisited();
        Sprite_WriteBlankPrioritySprites();
    }
    return Room_RunEntryTasks();    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Room_RunEntryTasks  bank 7 $EADD                                                 asm:Room_RunEntryTasks
 * Room tasks, entry 3 of 3: creates room objects, records the room in RoomHistory, begins updating.
 *
 * Also reached from Mode6Leave_Init and ModeBCave_Init_Sub8_WalkIn, so the room item is set up more than
 * once a visit. The room goes into the ring of six at CurRoomHistoryIndex only if no entry holds it. In
 * mode 5 only: the dungeon's boss roar, or the OW's whirlwind drop-off. Every path begins the update.
 */
u8 Room_RunEntryTasks(void)  /* returns X */
{
    Room_SetUpItemAndPushBlock();

    u8 room = RoomId;
    u8 entries_holding_it = 0;
    for (int i = RoomHistoryLength - 1; i >= 0; i--) {
        if (RoomHistory[i] == room)
            entries_holding_it++;
    }
    u8 x_left = LoopIndexRunOut;
    if (entries_holding_it == 0) {
        x_left = CurRoomHistoryIndex;
        RoomHistory[x_left] = room;
        if (++CurRoomHistoryIndex >= RoomHistoryLength)
            CurRoomHistoryIndex = 0;
    }

    if (GameMode == Mode_Play) {
        if (CurLevel == Level_Overworld)
            return Whirlwind_InitDropOffAndBeginUpdate(x_left);   /* a whirlwind carrying Link lands here */
        x_left = Sample_SetBossRoarUW(x_left);
    }
    Mode_BeginUpdate();
    return x_left;
}

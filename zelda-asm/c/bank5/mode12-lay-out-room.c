/* bank5/mode12-lay-out-room.c: asm/bank5/mode12-lay-out-room.asm as pseudo-C.
 *
 * Mode $12 (end of level, after a Triforce piece is taken): the init and the five update steps (wait,
 * flash, refill the hearts, close the curtain, back to the overworld). RoomLayout_LayOutRoom, which builds
 * the play area tile map of any room, and the copies of one tile column or row of that map into the
 * dynamic transfer buffer.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define FillTile        Tmp[0x0A]   /* Tile_FillTileMap's tile */
#define TileMapPtr      0x00        /* [00:01]: the cell of PlayAreaTiles being copied */
#define TilesCopied     Tmp[0x06]   /* Transfer_CopyColumnToTileBuf: tiles copied so far */

/* Mode $12. ObjTimer of slot 0 times its steps; slots $0C and $0D hold the curtain columns. */
#define EndLevelTimer       ObjTimer[Link_Id]
#define CurtainLeft_Id      0x0C
#define CurtainRight_Id     0x0D
#define CurtainLeftStart    0x20    /* moves left (Mode_UpdateCurtainEffect) */
#define CurtainRightStart   0x01    /* moves right */
#define CurtainClosedBelow  0x11    /* the left column has passed the middle */
#define Song_EndLevel       0x04
#define BlankTile           0x24
#define Item_TriforcePiece  0x1B
#define WaitFrames          0x30    /* step 0's wait, then step 1's flash */
#define LongWaitFrames      0x80    /* before the curtain closes and before leaving */
#define FlashWhiteBit       0x04    /* timer & 7 = 4-7 (the asm compares with 4): white; 0-3: the level's palette */
#define FillingHearts_EndLevel  2   /* any nonzero value starts the refill */

/* The mode $12 steps: GameSubmode. */
#define EndLevel_Wait           0
#define EndLevel_Flash          1
#define EndLevel_FillHearts     2
#define EndLevel_CloseCurtain   3
#define EndLevel_LeaveLevel     4

/* TileBufSelector. */
#define TileBuf_LevelPalettes   0x18    /* LevelInfo_PalettesTransferBuf */
#define TileBuf_WhitePalette    0x78    /* Transfer_WhitePaletteBottomHalfBuf */

/* RoomLayout_LayOutRoom: the dungeon's brick, seen at the margins. */
#define DungeonFillTile         0xF6

/* The play area tile map is stored by column: $16 tiles per column, $20 columns. On screen its top row
 * is at PPU $2100 of nametable 0. */
#define ColumnHeight        0x16
#define RowWidth            0x20
#define PlayAreaPpuAddr     0x2100
#define PlayAreaPpuAddrHi   0x21
#define ColumnStartPtr      0x651A      /* PlayAreaTiles - $16: the loop adds $16 once per column + 1 */
#define Control_Down        0x80        /* a record's control byte: write downward (step 32) */
#define TransferEnd         0xFF
#define RecordHeader        3           /* PPU address high, low, control */
#define RowRecordLength     (RecordHeader + RowWidth)

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_Init  bank 5 $A833                                           asm:Mode12EndLevel_Init
 * Init of mode $12 (end of level): starts the song, blanks the tile map, makes Link lift the Triforce.
 *
 * Only PlayAreaTiles is blanked here: the curtain copies its columns to the screen later.
 */
void Mode12EndLevel_Init(void)
{
    SongRequest = Song_EndLevel;
    ObjX[CurtainLeft_Id] = CurtainLeftStart;
    ObjX[CurtainRight_Id] = CurtainRightStart;
    EndLevelTimer = WaitFrames;
    FillTile = BlankTile;
    Tile_FillTileMap();
    IsUpdatingMode++;
    Sprite_HideObjectSprites();
    ItemTypeToLift = Item_TriforcePiece;
    Link_SetUpAndDrawLiftingItem();
}

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_Update_Full  bank 5 $A858                             asm:Mode12EndLevel_Update_Full
 * Update of mode $12: hides object sprites, draws Link lifting the Triforce, runs the submode.
 */
void Mode12EndLevel_Update_Full(void)
{
    Sprite_HideObjectSprites();
    Link_DrawLiftingItem();
    switch (TableJump(GameSubmode, Mode12EndLevel_Update_Full_JumpTable)) {
    case EndLevel_Wait:         Mode12EndLevel_Update_Sub0Wait();         break;
    case EndLevel_Flash:        Mode12EndLevel_Update_Sub1Flash();        break;
    case EndLevel_FillHearts:   Mode12EndLevel_Update_Sub2FillHearts();   break;
    case EndLevel_CloseCurtain: Mode12EndLevel_Update_Sub3CloseCurtain(); break;
    case EndLevel_LeaveLevel:   Mode12EndLevel_Update_Sub4LeaveLevel();   break;
    /* No default: step 4 leaves the mode. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_Update_Sub0Wait  bank 5 $A86D                     asm:Mode12EndLevel_Update_Sub0Wait
 * Mode $12 submode 0: waits for ObjTimer[0] ($30 from Mode12EndLevel_Init), then arms $30 frames of
 * flashing.
 */
void Mode12EndLevel_Update_Sub0Wait(void)
{
    if (EndLevelTimer != 0)
        return;     /* inlined here: asm:Mode12EndLevel_Return */
    EndLevelTimer = WaitFrames;
    Mode12EndLevel_IncSubmode();
}

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_Update_Sub1Flash  bank 5 $A877                   asm:Mode12EndLevel_Update_Sub1Flash
 * Mode $12 submode 1: flashes the background palette for $30 frames, then starts the heart refill.
 *
 * Each frame selects a palette transfer by the timer: white for 4 frames, the level's palette for 4. On
 * the frame the timer runs out no transfer is selected.
 */
void Mode12EndLevel_Update_Sub1Flash(void)
{
    if (EndLevelTimer == 0) {
        Mode12EndLevel_StartFillingHearts();
        return;
    }
    TileBufSelector = (EndLevelTimer & FlashWhiteBit) ? TileBuf_WhitePalette : TileBuf_LevelPalettes;
}

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_Return  bank 5 $A887                                       asm:Mode12EndLevel_Return
 * Shared return of mode $12 submodes 0 and 1.
 */
void Mode12EndLevel_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_StartFillingHearts  bank 5 $A888               asm:Mode12EndLevel_StartFillingHearts
 * End of mode $12 submode 1: starts refilling Link's hearts and advances the submode.
 *
 * The end of a level always refills the hearts completely; the sequence goes on when the refill ends.
 */
void Mode12EndLevel_StartFillingHearts(void)
{
    World_IsFillingHearts = FillingHearts_EndLevel;
    Mode12EndLevel_IncSubmode();    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_IncSubmode  bank 5 $A88C                               asm:Mode12EndLevel_IncSubmode
 * Advances GameSubmode and returns (shared by mode $12 submodes 0 and 1).
 */
void Mode12EndLevel_IncSubmode(void)
{
    GameSubmode++;
}

/* The unnamed tail inside Mode12EndLevel_Update_Sub3CloseCurtain, shared by submode 2: arms the wait of
 * the next submode and advances. */
static void StartWaitAndAdvance(void)
{
    EndLevelTimer = LongWaitFrames;
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_Update_Sub2FillHearts  bank 5 $A88F         asm:Mode12EndLevel_Update_Sub2FillHearts
 * Mode $12 submode 2: refills hearts each frame; when full, arms a $80 frame wait and advances.
 */
void Mode12EndLevel_Update_Sub2FillHearts(void)
{
    World_UpdateHeartsAndRupees();
    if (World_IsFillingHearts != 0)
        return;
    StartWaitAndAdvance();
}

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_Update_Sub3CloseCurtain  bank 5 $A897     asm:Mode12EndLevel_Update_Sub3CloseCurtain
 * Mode $12 submode 3: after the wait, closes the curtain; once closed, arms a $80 frame wait.
 *
 * Mode_UpdateCurtainEffect copies two (blank) tile columns to the screen every 5 frames: the left column
 * goes $20 down to $10 and the right one 1 up to $11, so 16 steps cover all 32 columns.
 */
void Mode12EndLevel_Update_Sub3CloseCurtain(void)
{
    if (EndLevelTimer != 0)
        return;
    Mode_UpdateCurtainEffect();
    if (ObjX[CurtainLeft_Id] >= CurtainClosedBelow)
        return;
    StartWaitAndAdvance();
}

/* ------------------------------------------------------------------------------------------------
 * Mode12EndLevel_Update_Sub4LeaveLevel  bank 5 $A8AB         asm:Mode12EndLevel_Update_Sub4LeaveLevel
 * Mode $12 submode 4: after the wait, hides all sprites and leaves the level (Mode_LeaveLevelToOW).
 *
 * Mode_LeaveLevelToOW sets CurLevel = 0, GameMode = 2 (load level) and UndergroundExitType = 2, so Link
 * comes out of the level's entrance on the overworld.
 */
void Mode12EndLevel_Update_Sub4LeaveLevel(void)
{
    if (EndLevelTimer != 0)
        return;
    Sprite_HideAll();
    CurPpuControl &= ~PpuCtrl_Step32;   /* the PPU address steps by 1 */
    hw_write(PpuControl, CurPpuControl);
    Mode_LeaveLevelToOW();
}

/* ------------------------------------------------------------------------------------------------
 * RoomLayout_LayOutRoom  bank 5 $A8C4                                       asm:RoomLayout_LayOutRoom
 * Builds the play area tile map of the room RoomId (overworld or dungeon); nothing is drawn yet.
 *
 * A dungeon room: the map filled with the brick tile, then walls, doors and floor on top. Callers copy the
 * map to the screen afterwards, by rows (room entry) or by rows and columns (scrolling, curtain).
 */
void RoomLayout_LayOutRoom(void)
{
    RoomLayout_PatchColumnDirectoryForCellar();
    if (CurLevel == Level_Overworld) {
        /* The asm keeps these two calls above the label, at the end of Mode12EndLevel_Update_Sub4LeaveLevel. */
        RoomLayout_LayOutRoomOW();
        Secret_RestoreStairsOW();   /* the shortcut stairs, if this room shows them */
        return;
    }
    FillTile = DungeonFillTile;
    Tile_FillTileMap();
    Door_AddRoomFlagsToOpenedDoors();
    RoomLayout_FillWalls();
    Door_LayOut();
    RoomLayout_LayOutUWFloor();
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_CopyColumnToTileBuf  bank 5 $A8DE                         asm:Transfer_CopyColumnToTileBuf
 * Queues one tile column (22 tiles) of the play area tile map for transfer to the screen.
 *
 * Appends to DynTileBuf at DynTileBufLen a record for PPU $2100 + column, control $96 (downward, $16
 * tiles), the 22 tiles and the end marker; DynTileBufLen moves on to the end marker.
 */
void Transfer_CopyColumnToTileBuf(void)
{
    u8 column = CurColumn - 1;
    u8 record = DynTileBufLen;
    SetW16(TileMapPtr, ColumnStartPtr);
    DynTileBuf[record + 1] = column;    /* PPU address $21xx: the top play area row, at this column */
    DynTileBuf[record] = PlayAreaPpuAddrHi;
    for (int i = 0; i <= column; i++)   /* [00:01] = PlayAreaTiles + column * $16 */
        Math_AddToInt16At0(ColumnHeight);
    DynTileBuf[record + 2] = Control_Down | ColumnHeight;
    DynTileBuf[record + RecordHeader + ColumnHeight] = TransferEnd;

    u8 at = record;
    TilesCopied = 0;
    do {
        DynTileBuf[RecordHeader + at] = MEM[W16(TileMapPtr)];
        Math_Add1ToInt16At0();
        at++;
        TilesCopied++;
    } while (TilesCopied < ColumnHeight);
    DynTileBufLen = at + RecordHeader;
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_CopyRowToTileBuf  bank 5 $A924                               asm:Transfer_CopyRowToTileBuf
 * Queues one tile row (32 tiles) of the play area tile map for transfer to the screen.
 *
 * DynTileBuf is rewritten from its start: anything queued before is lost. The asm finds the PPU address
 * by adding $20 to $20E0 CurRow + 1 times.
 */
void Transfer_CopyRowToTileBuf(void)
{
    SetW16(TileMapPtr, (u16)(PlayAreaTiles - MEM) + CurRow);
    u16 ppu_addr = PlayAreaPpuAddr + CurRow * RowWidth;
    DynTileBuf[0] = ppu_addr >> 8;
    DynTileBuf[1] = (u8)ppu_addr;
    DynTileBuf[2] = RowWidth;           /* control: $20 tiles, left to right */
    DynTileBuf[RowRecordLength] = TransferEnd;

    for (u8 at = 0; at < RowWidth; at++) {
        DynTileBuf[RecordHeader + at] = MEM[W16(TileMapPtr)];
        Math_AddToInt16At0(ColumnHeight);   /* the same row, next column */
    }
    DynTileBufLen = RowRecordLength;
}

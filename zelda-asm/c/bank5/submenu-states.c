/* bank5/submenu-states.c: src/bank5/submenu-states.asm as pseudo-C.
 *
 * The item submenu's state machine (SubmenuState), run by Mode5Play_Update every frame while it is nonzero
 * instead of the world: set-up states of one frame each, the scroll down over the play area (3 pixels a
 * frame, CurVScroll $EF down to $41), the active state (items, cursor, Start to close), the scroll back up
 * (CurVScroll $41 up to $F2). The overworld has one more set-up state, which builds the Triforce picture
 * from InvTriforce.
 */
#include "../zelda.h"

/* SubmenuState in a dungeon (Submenu_UpdateUW_JumpTable). */
#define SubmenuUW_Closed          0
#define SubmenuUW_Begin           1
#define SubmenuUW_Attrs1          2
#define SubmenuUW_Attrs2          3
#define SubmenuUW_BlankBottomRow  4
#define SubmenuUW_FirstRow        5
#define SubmenuUW_ScrollDown      6
#define SubmenuUW_Active          7
#define SubmenuUW_ScrollUp        8

/* SubmenuState in the overworld (Submenu_UpdateOW_JumpTable). */
#define SubmenuOW_Closed          0
#define SubmenuOW_BuildTriforce   1
#define SubmenuOW_Begin           2
#define SubmenuOW_Attrs1          3
#define SubmenuOW_Attrs2          4
#define SubmenuOW_BlankBottomRow  5
#define SubmenuOW_TriforceText    6
#define SubmenuOW_ScrollDown      7
#define SubmenuOW_Active          8
#define SubmenuOW_ScrollUp        9

/* TileBufSelector: the static transfer buffers of the set-up states. */
#define TileBuf_SubmenuAttrs1     0x48  /* Transfer_SubmenuAttrs1Buf */
#define TileBuf_SubmenuAttrs2     0x4A  /* Transfer_SubmenuAttrs2Buf */
#define TileBuf_BlankBottomRowNT2 0x4C  /* Transfer_BlankBottomRowNT2Buf */
#define TileBuf_TriforceText      0x5C  /* Transfer_TriforceTextBuf: "TRIFORCE" */

/* The scroll. Scrolling up from the top of NT 0 shows the bottom of NT 2: the base name table switches to
 * NT 2 and the scroll starts at its last pixel row. */
#define OpeningVScroll      0xEF
#define OpenVScroll         0x41    /* the submenu fully shown */
#define ClosedVScroll       0xF0    /* closing ends at or past it ($F2) */
#define ScrollStep          3
#define FirstScrollProgress 0x2B    /* SubmenuScrollProgress: row $15, blank pass */
#define LastRoomId          0x7F    /* SubmenuScanRoomId: the map sheet scans rooms $7F down to 0 */

/* The status bar position markers move with the scroll: 1 pixel at the start, 3 a frame each way, then 2
 * more at the end, since closing overshoots to $F2 (down 1 + 58 * 3 = 175, up 59 * 3 = 177). */
#define FirstMarkerStep     1
#define LastMarkerStep      2
#define LinkMarkerY         (0x15 * SpriteRecordSize + Sprite_Y)
#define TriforceMarkerY     (0x16 * SpriteRecordSize + Sprite_Y)
#define SpriteHiddenY       0xF8

/* The dot of Link's room on the dungeon map sheet: sprite record $14, tile $3E, attributes 0 (palette 0,
 * in front). X = $62 + room column * 8 + the map's rotation * 8 (rotation 8 or more: minus (16 - rotation)
 * * 8); Y = $69 + room row * 8. */
#define RoomDot             (0x14 * SpriteRecordSize)
#define RoomDotTile         0x3E
#define RoomDotAttr         0x00
#define RoomDotBaseX        0x62
#define RoomDotBaseY        0x69
#define TileWidthShift      3
#define MapColumns          0x10
#define LeftRotationMin     8

/* Up and A held on controller 2 in the active state leave play for the continue menu. */
#define ExitButtons         (Button_Up | Button_A)

/* The Triforce picture: 8 pieces of 3 tiles; offsets from the first tile of Transfer_TriforceRow0Buf, the
 * four row buffers in a row. A held piece's tile where a neighbour left a half tile ($E5, $E6) becomes
 * full ($F5). */
#define TriforceTileCount   0x18
#define TilesPerPiece       3
#define TriforceFirstTile   4       /* Transfer_TriforceRow0Buf+4 */
#define Tile_TriforceHalfA  0xE5
#define Tile_TriforceHalfB  0xE6
#define Tile_TriforceFull   0xF5

/* Scratch bytes. */
#define MarkerStep          Tmp[0x00]   /* Submenu_MovePositionMarkers: signed pixels */
#define DotColumnX          Tmp[0x00]   /* the room column's part of the dot's X */
#define LevelBit            Tmp[0x06]   /* Submenu_BuildTriforceOW: bit of InvTriforce tested */
#define PieceTilesLeft      Tmp[0x07]

/* ------------------------------------------------------------------------------------------------
 * Submenu_UpdateAndDrawMeters  bank 5 $8000                           asm:Submenu_UpdateAndDrawMeters
 * Runs one frame of the submenu state machine, then updates the heart and rupee meters.
 */
void Submenu_UpdateAndDrawMeters(void)
{
    Submenu_Update();
    World_UpdateHeartsAndRupees();
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_Update  bank 5 $8006                                                     asm:Submenu_Update
 * Dispatches on SubmenuState through the UW table (CurLevel nonzero) or the OW table.
 */
void Submenu_Update(void)
{
    if (CurLevel != Level_Overworld) {
        switch (TableJump(SubmenuState, Submenu_UpdateUW_JumpTable)) {
        case SubmenuUW_Closed:          break;      /* inlined here: asm:Submenu_Update_Return */
        case SubmenuUW_Begin:           Submenu_BeginScrollDown();   break;
        case SubmenuUW_Attrs1:          Submenu_CueAttrs1();         break;
        case SubmenuUW_Attrs2:          Submenu_CueAttrs2();         break;
        case SubmenuUW_BlankBottomRow:  Submenu_CueBlankBottomRow(); break;
        case SubmenuUW_FirstRow:        Submenu_CueFirstRowUW();     break;
        case SubmenuUW_ScrollDown:      Submenu_ScrollDownUW();      break;
        case SubmenuUW_Active:          Submenu_UpdateActive();      break;
        case SubmenuUW_ScrollUp:        Submenu_ScrollUp();          break;
        }
        return;
    }
    switch (TableJump(SubmenuState, Submenu_UpdateOW_JumpTable)) {
    case SubmenuOW_Closed:          break;
    case SubmenuOW_BuildTriforce:   Submenu_BuildTriforceOW();   break;
    case SubmenuOW_Begin:           Submenu_BeginScrollDown();   break;
    case SubmenuOW_Attrs1:          Submenu_CueAttrs1();         break;
    case SubmenuOW_Attrs2:          Submenu_CueAttrs2();         break;
    case SubmenuOW_BlankBottomRow:  Submenu_CueBlankBottomRow(); break;
    case SubmenuOW_TriforceText:    Submenu_CueTriforceText();   break;
    case SubmenuOW_ScrollDown:      Submenu_ScrollDownOW();      break;
    case SubmenuOW_Active:          Submenu_UpdateActive();      break;
    case SubmenuOW_ScrollUp:        Submenu_ScrollUp();          break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_BeginScrollDown  bank 5 $8038                                   asm:Submenu_BeginScrollDown
 * Submenu start state: hides sprites, redraws the map markers and sets up the scroll-in.
 *
 * SubmenuScrollProgress counts the rows sent ($2B: row $15, blank pass first); SubmenuScanRoomId the rooms
 * of the dungeon map sheet.
 */
void Submenu_BeginScrollDown(void)
{
    Sprite_HideAll();
    StatusBar_UpdateLinkPositionMarker();
    StatusBar_UpdateTriforceMarker();

    CurVScroll = OpeningVScroll;
    SwitchNameTablesReq = OpeningVScroll;   /* any nonzero value requests the switch */
    Submenu_MovePositionMarkers(FirstMarkerStep);
    SubmenuState++;
    SubmenuScrollProgress = FirstScrollProgress;
    SubmenuScanRoomId = LastRoomId;
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_CueAttrs1  bank 5 $8057                                               asm:Submenu_CueAttrs1
 * Submenu set-up state: cues the first set of submenu name table attributes for NT 2.
 */
void Submenu_CueAttrs1(void)
{
    Submenu_SelectTransferBufAndIncState(TileBuf_SubmenuAttrs1);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_SelectTransferBufAndIncState  bank 5 $8059         asm:Submenu_SelectTransferBufAndIncState
 * Sets TileBufSelector = A (a static transfer buffer for this frame) and advances SubmenuState.
 */
void Submenu_SelectTransferBufAndIncState(u8 selector /*A*/)
{
    TileBufSelector = selector;
    SubmenuState++;
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_CueAttrs2  bank 5 $805E                                               asm:Submenu_CueAttrs2
 * Submenu set-up state: cues the second set of submenu name table attributes for NT 2.
 */
void Submenu_CueAttrs2(void)
{
    Submenu_SelectTransferBufAndIncState(TileBuf_SubmenuAttrs2);   /* a branch, always taken */
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_CueBlankBottomRow  bank 5 $8062                               asm:Submenu_CueBlankBottomRow
 * Submenu set-up state: cues a blank row of tiles for the bottom row of NT 2 ($2BA0).
 */
void Submenu_CueBlankBottomRow(void)
{
    Submenu_SelectTransferBufAndIncState(TileBuf_BlankBottomRowNT2);   /* a branch, always taken */
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_CueFirstRowUW  bank 5 $8066                                       asm:Submenu_CueFirstRowUW
 * UW state 5: cues one row transfer (first step of SubmenuScrollProgress, $2B) without scrolling.
 */
void Submenu_CueFirstRowUW(void)
{
    Submenu_CueTransferRowUW();
    SubmenuState++;                     /* a jump into Submenu_SelectTransferBufAndIncState */
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_CueTriforceText  bank 5 $806C                                   asm:Submenu_CueTriforceText
 * OW state 6: cues the transfer of the "TRIFORCE" text.
 */
void Submenu_CueTriforceText(void)
{
    Submenu_SelectTransferBufAndIncState(TileBuf_TriforceText);    /* a branch, always taken */
}

/* Submenu_ScrollDownUW after its row: scrolls the submenu in by 3 pixels; once it is fully shown, the active
 * state and, in a dungeon outside a cellar, the dot of Link's room on the map sheet. */
static void ScrollDown(void)
{
    Submenu_MovePositionMarkers(ScrollStep);
    CurVScroll -= ScrollStep;
    if (CurVScroll != OpenVScroll)
        return;

    SubmenuState++;
    if (CurLevel == Level_Overworld || GameMode == Mode_Cellar)
        return;

    /* A rotation of 8 or more is one to the left by 16 - rotation. */
    DotColumnX = (RoomId & RoomId_ColumnMask) << TileWidthShift;
    u8 rotation_x;
    if (LevelInfo_SubmenuMapRotation < LeftRotationMin)
        rotation_x = LevelInfo_SubmenuMapRotation << TileWidthShift;
    else
        rotation_x = Math_Negate((u8)(MapColumns - LevelInfo_SubmenuMapRotation) << TileWidthShift);
    Sprites[RoomDot + Sprite_X] = rotation_x + DotColumnX + RoomDotBaseX;
    Sprites[RoomDot + Sprite_Y] = ((RoomId & ~RoomId_ColumnMask) >> 1) + RoomDotBaseY;
    Sprites[RoomDot + Sprite_Tile] = RoomDotTile;
    Sprites[RoomDot + Sprite_Attr] = RoomDotAttr;
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_ScrollDownOW  bank 5 $8070                                         asm:Submenu_ScrollDownOW
 * OW scroll-down state: transfers one submenu row, then scrolls like the UW state below.
 */
void Submenu_ScrollDownOW(void)
{
    Submenu_CueTransferRowOW();
    ScrollDown();                       /* a jump into Submenu_ScrollDownUW */
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_ScrollDownUW  bank 5 $8076                                         asm:Submenu_ScrollDownUW
 * Scroll-down state: transfers one submenu row and scrolls the submenu in by 3 pixels.
 *
 * 58 frames ($EF down to $41); the active state runs from the next frame.
 */
void Submenu_ScrollDownUW(void)
{
    Submenu_CueTransferRowUW();
    ScrollDown();
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_UpdateActive  bank 5 $80D4                                         asm:Submenu_UpdateActive
 * Active state: draws the items, moves the cursor, and checks for Start or the controller 2 exit.
 *
 * Up and A held on controller 2 end the mode and go to mode 8 (the continue/save/retry menu) with the
 * sound silenced, without dying. Start newly pressed on controller 1 hides every sprite but the two
 * position markers and begins closing.
 */
void Submenu_UpdateActive(void)
{
    Submenu_DrawItems();
    Submenu_UpdateSelection();

    if ((ButtonsDown[Controller_2] & ExitButtons) == ExitButtons) {
        SubmenuState = Mode_End();      /* 0 */
        GameMode = Mode_ContinueMenu;
        SongEnvelopeSelector = 0;
        Audio_SilenceSongTune1AndSample();
        return;
    }

    if ((ButtonsPressed[Controller_1] & Button_Start) == 0)
        return;                         /* inlined here: asm:Submenu_Return */
    u8 link_marker_y = Sprites[LinkMarkerY];
    u8 triforce_marker_y = Sprites[TriforceMarkerY];
    Sprite_HideAll();
    Sprites[TriforceMarkerY] = triforce_marker_y;
    Sprites[LinkMarkerY] = link_marker_y;
    SubmenuState++;
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_ScrollUp  bank 5 $810F                                                 asm:Submenu_ScrollUp
 * Scroll-up state: scrolls the submenu out by 3 pixels a frame, then closes it (SubmenuState = 0).
 *
 * 59 frames ($41 up to $F2); play resumes on the next frame. In a dungeon the doorway masks Sprite_HideAll
 * removed at the opening are written again (Sprite_WriteBlankPrioritySprites).
 */
void Submenu_ScrollUp(void)
{
    Submenu_MovePositionMarkers((u8)-ScrollStep);
    CurVScroll += ScrollStep;
    if (CurVScroll < ClosedVScroll)
        return;                         /* inlined here: asm:Submenu_Return */

    SwitchNameTablesReq = CurVScroll;   /* back to NT 0 */
    if (CurLevel != Level_Overworld)
        Sprite_WriteBlankPrioritySprites();
    CurVScroll = 0;
    SubmenuState = SubmenuUW_Closed;
    Submenu_MovePositionMarkers(LastMarkerStep);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_MovePositionMarkers  bank 5 $8130                           asm:Submenu_MovePositionMarkers
 * Moves the status bar position markers (Link's, and the Triforce's in UW) vertically by A pixels.
 *
 * step: signed, positive = down. Link's marker stays when hidden; the Triforce marker moves only in a
 * dungeon whose compass Link has.
 */
void Submenu_MovePositionMarkers(u8 step /*A*/)
{
    MarkerStep = step;
    if (Sprites[LinkMarkerY] != SpriteHiddenY)
        Sprites[LinkMarkerY] += MarkerStep;
    if (CurLevel == Level_Overworld)
        return;                         /* inlined here: asm:Submenu_Return, as below */
    if (Inv_HasCompass() == 0)
        return;
    Sprites[TriforceMarkerY] += MarkerStep;
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_BuildTriforceOW  bank 5 $819A                                   asm:Submenu_BuildTriforceOW
 * OW state 1: rebuilds the Triforce tiles in the Triforce row transfer buffers from InvTriforce.
 *
 * First the empty outline, then the tiles of each held piece: bit n of InvTriforce is the piece of level
 * n + 1.
 */
void Submenu_BuildTriforceOW(void)
{
    u8 *tiles = &Transfer_TriforceRow0Buf[TriforceFirstTile];
    for (int i = TriforceTileCount - 1; i >= 0; i--)
        tiles[Submenu_TriforceTileOffsets[i]] = Submenu_TriforceEmptyTiles[i];

    u8 tile_index = 0;
    LevelBit = 1;
    do {
        PieceTilesLeft = TilesPerPiece;
        do {
            u8 offset = Submenu_TriforceTileOffsets[tile_index];
            if (LevelBit & InvTriforce) {
                if (tiles[offset] == Tile_TriforceHalfA || tiles[offset] == Tile_TriforceHalfB)
                    tiles[offset] = Tile_TriforceFull;
                else
                    tiles[offset] = Submenu_TriforceHeldTiles[tile_index];
            }
            tile_index++;
        } while (--PieceTilesLeft != 0);
        LevelBit <<= 1;
    } while (LevelBit != 0);
    SubmenuState++;
}

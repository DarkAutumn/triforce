/* bank5/mode7-scroll-init.c: src/bank5/mode7-scroll-init.asm as pseudo-C.
 *
 * The init steps of mode 7 (scrolling to the next room): find the next room, lay it out and send its tiles
 * and attributes to name table 2, fade to black when entering a dark room from a lit one, then arm the
 * sprite-0 split. RoomId becomes NextRoomId only at the end. Scrolling up, the current room goes into NT 2
 * and the next one is laid out only in step 5. The doorway Link comes in by starts out open in the new
 * room; the old room's open doors are kept in PrevOpenedDoors. Also the play area attribute fill.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define SwappedBits     Tmp[0x00]   /* Door_SetEnteringDoorwayOpened: the right-left pair swapped */
#define TopNibble       Tmp[0x00]   /* Room_FillPlayAreaAttrs: the inner palette's upper quadrants */

/* Mode 7 init steps (GameSubmode). */
#define ScrollInit_PrepareRoom    0   /* whirlwind room, undo the pond secret */
#define ScrollInit_LayOut         1   /* next room, attributes, layout */
#define ScrollInit_SendRows       2   /* tile rows to NT 2, one a frame */
#define ScrollInit_SendAttrsTop   3
#define ScrollInit_SendAttrsBottom 4
#define ScrollInit_DarkTest       5   /* lay out the next room (up), test for a dark room */
#define ScrollInit_Fade           6

#define NoNextRoom      0x80        /* NextRoomId bit 7: no such room (Room_CalcNext went on to mode 2) */
#define PlayAreaRows    0x15        /* the last tile row: step 2 sends $15 down to 0 */

/* Step 2: a row record's address $2100 + row * $20 into NT 2: $2800 + row * $20 for a vertical scroll
 * (the two play areas meet), $2900 + row * $20 for a horizontal one (they line up with NT 0's). */
#define RowAddrHiMask   0x0F
#define NT2RowAddrBase  0x27

/* Steps 3 and 4: the attribute record. */
#define NT2AttrsVertical   0xC0     /* $2BC0 */
#define NT2AttrsHorizontal 0xD0     /* $2BD0, 64 pixels lower */
#define AttrsTopHalfLast   0x17     /* offset of the top half's last byte */

/* Step 5. */
#define Buf_BlankRow7NT2  0x4E      /* TileBufSelector: Transfer_BlankRow7NT2Buf, blank tiles at $28E0 */
#define FadeToBlack       0x40      /* FadeCycle: the fade-to-black series */

/* Sprite 0 for the split. */
#define Sprite0RecordLast 3

/* Room_FillPlayAreaAttrs: PlayAreaAttrs, 6 rows of 8 bytes. */
#define PaletteSelectorMask 0x03
#define PlayAreaAttrsLast   0x2F
#define InnerAttrsFirst     0x09    /* row 1, column 1 */
#define InnerAttrsEnd       0x27
#define InnerAttrsHalfRow   0x21    /* row 4: only its upper quadrants are inner */
#define AttrColumnMask      0x07
#define AttrLastColumn      0x07
#define LowNibble           0x0F
#define HighNibble          0xF0

/* Door_SetEnteringDoorwayOpened: the low bit and the high bit of each pair. */
#define Dir_RightDown   (Dir_Right | Dir_Down)
#define Dir_LeftUp      (Dir_Left | Dir_Up)

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_InitSubmodes  bank 5 $82A8                                 asm:Mode7Scroll_InitSubmodes
 * Runs the mode 7 init step selected by GameSubmode.
 */
void Mode7Scroll_InitSubmodes(void)
{
    switch (TableJump(GameSubmode, Mode7Scroll_InitSubmodes_JumpTable)) {
    case ScrollInit_PrepareRoom:     Mode7Scroll_Init_Sub0(); break;
    case ScrollInit_LayOut:          Mode7Scroll_Init_Sub1(); break;
    case ScrollInit_SendRows:        Mode7Scroll_Init_Sub2(); break;
    case ScrollInit_SendAttrsTop:
    case ScrollInit_SendAttrsBottom: Mode7Scroll_Init_Sub3And4_TransferAttrsToNT2(); break;
    case ScrollInit_DarkTest:        Mode7Scroll_Init_Sub5(); break;
    case ScrollInit_Fade:            Mode7Scroll_Init_Sub6(); break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Init_Sub1  bank 5 $82BB                                       asm:Mode7Scroll_Init_Sub1
 * Mode 7 init step 1: finds the next room and lays out the room that goes into name table 2.
 *
 * With no next room (bit 7) nothing more is done: Room_CalcNext has switched to mode 2. In the OW
 * Room_CalcNext also applies the mazes.
 */
void Mode7Scroll_Init_Sub1(void)
{
    Sprite_DrawBetweenRooms();
    Link_EndMoveAndAnimateBetweenRooms();
    PrevOpenedDoors = CurOpenedDoors;
    Door_SetEnteringDoorwayOpened();    /* Door_LayOut clears it if it is no true door */

    /* Never a valid row after this: 0 (power on) becomes $FF, the $FF a scroll leaves $FE. Left at 0,
     * Transfer_CopyColumnOrRowToTileBuf would take row 0, the first of a scroll down, as copied already. */
    PrevRow--;
    GameSubmode++;
    Room_CalcNext();
    if (NextRoomId & NoNextRoom)
        return;

    /* NT 2 gets the next room, or the current one when going up. */
    u8 room_id = RoomId;
    if (ObjDir[Link_Id] != Dir_Up)
        RoomId = NextRoomId;
    Room_FillPlayAreaAttrs(RoomId);
    CurRow = PlayAreaRows;
    if (ObjDir[Link_Id] == Dir_Up)
        Door_LayOutWithPrevOpened();    /* the current room's tiles stay; its doors from PrevOpenedDoors */
    else
        RoomLayout_LayOutRoom();
    RoomId = room_id;
}

/* ------------------------------------------------------------------------------------------------
 * Door_LayOutWithPrevOpened  bank 5 $82FB                               asm:Door_LayOutWithPrevOpened
 * Lays out the doors of the room in RoomId using PrevOpenedDoors as the open doors (UW only).
 */
void Door_LayOutWithPrevOpened(void)
{
    if (CurLevel == Level_Overworld)
        return;
    u8 opened_doors = CurOpenedDoors;
    CurOpenedDoors = PrevOpenedDoors;
    Door_LayOut();
    CurOpenedDoors = opened_doors;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Init_Sub0  bank 5 $830E                                       asm:Mode7Scroll_Init_Sub0
 * Mode 7 init step 0: sets the whirlwind's source room and undoes a flute pond secret.
 *
 * With the whirlwind on, the next room is found from WhirlwindPrevRoomId. The step repeats while the
 * pond's colour cycle runs back to 0 (one step on each frame with FrameCounter bit 2 set).
 */
void Mode7Scroll_Init_Sub0(void)
{
    if (WhirlwindTeleportingState != 0)
        RoomId = WhirlwindPrevRoomId;
    if (SecretColorCycle == 0)
        Mode7Scroll_Init_IncSubmode();
    else
        FluteSecret_ReversePondCycle();
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Init_Sub2  bank 5 $831F                                       asm:Mode7Scroll_Init_Sub2
 * Mode 7 init step 2: sends tile row CurRow of the laid-out room to name table 2; one row a frame.
 *
 * 22 frames, rows $15 down to 0. NT 2 has no status bar: its play area starts at $2800, so the high byte
 * $21-$23 gets 7 added and not 8; for a horizontal scroll one more ($100, 64 pixels), so that the play
 * areas line up when the mirroring becomes vertical at the end of the init.
 */
void Mode7Scroll_Init_Sub2(void)
{
    Transfer_CopyRowToTileBuf();
    DynTileBuf[0] = (DynTileBuf[0] & RowAddrHiMask) + NT2RowAddrBase;
    if (ObjDir[Link_Id] < Dir_Down)
        DynTileBuf[0]++;
    CurRow--;
    if ((s8)CurRow < 0)
        Mode7Scroll_Init_IncSubmode();  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Init_IncSubmode  bank 5 $833A                           asm:Mode7Scroll_Init_IncSubmode
 * Advances GameSubmode (shared by init steps 0 and 2).
 */
void Mode7Scroll_Init_IncSubmode(void)
{
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Init_Sub3And4_TransferAttrsToNT2  bank 5 $833D
 *                                                       asm:Mode7Scroll_Init_Sub3And4_TransferAttrsToNT2
 * Mode 7 init steps 3 and 4: cue the top, then the bottom half of PlayAreaAttrs for name table 2.
 *
 * To $2BC0 for a vertical scroll, $2BD0 for a horizontal one; the bottom half $18 bytes later.
 */
void Mode7Scroll_Init_Sub3And4_TransferAttrsToNT2(void)
{
    bool vertical = (ObjDir[Link_Id] & Dir_Up) || (ObjDir[Link_Id] & Dir_Down);
    u8 addr_lo = vertical ? NT2AttrsVertical : NT2AttrsHorizontal;
    u8 attrs_last = AttrsTopHalfLast;
    if (GameSubmode != ScrollInit_SendAttrsTop)
        addr_lo = Transfer_GetPlayAreaAttrsBottomHalf(addr_lo, &attrs_last);
    Transfer_CuePlayAreaAttrsHalfNT2AndAdvanceSubmode(addr_lo, attrs_last);
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Init_Sub5  bank 5 $835C                                       asm:Mode7Scroll_Init_Sub5
 * Mode 7 init step 5: lays out the next room when going up, then decides on a fade to black.
 *
 * A fade (and CandleState = 0) only when the next room is dark and the current one is not, or was lit
 * by a candle; otherwise the init finishes. No room is dark in the OW.
 * A horizontal scroll cues a blank row at $28E0, just above NT 2's play area, whose last scanline shows
 * during the scroll. It reaches that row only when a fade follows (the mirroring is still horizontal
 * when it is sent); without one it lands on $20E0, the status bar's bottom row, blank already.
 */
void Mode7Scroll_Init_Sub5(void)
{
    FadeCycle = 0;
    u8 dir = ObjDir[Link_Id];
    if (dir < Dir_Down)
        TileBufSelector = Buf_BlankRow7NT2;
    if (dir == Dir_Up) {
        /* The current room went to NT 2 earlier: lay out the next one now. */
        u8 room_id = RoomId;
        RoomId = NextRoomId;
        RoomLayout_LayOutRoom();
        RoomId = room_id;
    }

    if (!Room_IsDark_Bank5(NextRoomId)) {
        Mode7Scroll_Init_Finish();
        return;
    }
    if (Room_IsDark_Bank5(RoomId) && CandleState == 0) {
        Mode7Scroll_Init_Finish();      /* dark to dark: nothing to do */
        return;
    }
    CandleState = 0;                    /* the next room is not lit yet */
    FadeCycle = FadeToBlack;
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Init_Sub6  bank 5 $839E                                       asm:Mode7Scroll_Init_Sub6
 * Mode 7 init step 6: runs the fade to black until it is done, then finishes the init.
 *
 * Palette_AnimateFade makes 4 palette steps, 10 frames apart.
 */
void Mode7Scroll_Init_Sub6(void)
{
    if (!Palette_AnimateFade())
        return;             /* still fading: a branch to Mode7Scroll_Init_Return */
    Mode7Scroll_Init_Finish();      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Init_Finish  bank 5 $83A3                                   asm:Mode7Scroll_Init_Finish
 * Ends mode 7 init: RoomId = NextRoomId, sprite-0 split armed, mode update begins.
 */
void Mode7Scroll_Init_Finish(void)
{
    RoomId = NextRoomId;
    Scroll_WriteAndEnableSprite0();
    Mode_BeginUpdate();
}

/* ------------------------------------------------------------------------------------------------
 * Mode7Scroll_Init_Return  bank 5 $83AD                                   asm:Mode7Scroll_Init_Return
 * Shared exit of the mode 7 init steps above.
 */
void Mode7Scroll_Init_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Scroll_WriteAndEnableSprite0  bank 5 $83B2                         asm:Scroll_WriteAndEnableSprite0
 * Sets IsSprite0CheckActive and writes Scroll_Sprite0Record to sprite record 0.
 *
 * While IsSprite0CheckActive is set the frame handler splits the screen below the status bar. Also
 * called on entering caves and cellars and in the death sequence.
 */
void Scroll_WriteAndEnableSprite0(void)
{
    IsSprite0CheckActive = true;
    for (int offset = Sprite0RecordLast; offset >= 0; offset--)
        Sprites[offset] = Scroll_Sprite0Record[offset];
}

/* ------------------------------------------------------------------------------------------------
 * Door_SetEnteringDoorwayOpened  bank 5 $83C2                       asm:Door_SetEnteringDoorwayOpened
 * Sets CurOpenedDoors to the single direction bit opposite Link's facing.
 *
 * Each pair of bits swapped: right <-> left, down <-> up.
 */
void Door_SetEnteringDoorwayOpened(void)
{
    SwappedBits = (ObjDir[Link_Id] >> 1) & Dir_RightDown;
    CurOpenedDoors = ((u8)(ObjDir[Link_Id] << 1) & Dir_LeftUp) | SwappedBits;
}

/* ------------------------------------------------------------------------------------------------
 * Room_FillPlayAreaAttrs  bank 5 $83D7                                     asm:Room_FillPlayAreaAttrs
 * Fills PlayAreaAttrs (6 rows of 8 attribute bytes) with a room's outer and inner palettes.
 *
 * Outer palette (attribute A bits 1-0) everywhere; inner palette (attribute B bits 1-0) in columns 1-6
 * of rows 1-3 and the upper half of row 4: tile rows 4-17, tile columns 4-27 of the play area.
 */
void Room_FillPlayAreaAttrs(u8 room_id /*A*/)
{
    u8 outer = Room_PaletteSelectorAttrs[LevelBlockAttrsA[room_id] & PaletteSelectorMask];
    for (int offset = PlayAreaAttrsLast; offset >= 0; offset--)
        PlayAreaAttrs[offset] = outer;

    u8 inner = Room_PaletteSelectorAttrs[LevelBlockAttrsB[room_id] & PaletteSelectorMask];
    for (u8 offset = InnerAttrsFirst; offset < InnerAttrsEnd; offset++) {
        u8 column = offset & AttrColumnMask;
        if (column == 0 || column == AttrLastColumn)
            continue;
        if (offset >= InnerAttrsHalfRow) {
            TopNibble = inner & LowNibble;      /* the low nibble holds the two upper quadrants */
            PlayAreaAttrs[offset] = (PlayAreaAttrs[offset] & HighNibble) | TopNibble;
        } else {
            PlayAreaAttrs[offset] = inner;
        }
    }
}

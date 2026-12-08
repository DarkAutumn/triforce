/* bank1/tile-block-power-triforce.c: src/bank1/tile-block-power-triforce.asm as pseudo-C (code bank 1).
 *
 * Link stopped by a sliding push block, rock or gravestone; the Triforce of Power fanfare (level 9, after
 * Ganon); bank 1's copies of Ganon's palette, ashes and room item helpers (three of them never called).
 */
#include "../zelda.h"

/* Scratch bytes. */
#define MovingDir       Tmp[0x0F]

/* Tile objects that block Link while they slide (state TileObjState_Sliding). */
#define ArmosTileObj        0x66     /* updated like a rock; no room layout makes one */
#define PushBlock           0x68
#define TileObjState_Sliding 1
#define LastObj_Id          0x0C     /* the slots tested: $0C down to 1 */
#define SlideBlockDistance  0x10
#define LinkPickupDY        3        /* Link's Y is tested 3 pixels lower */
#define SignBit             0x80     /* the sign of a byte taken as signed (the N flag) */

/* The fanfare. */
#define FanfareTime         0xC0     /* Link's ObjTimer: he is halted that long */
#define FanfareFlashMask    0x07     /* white while (timer & 7) >= 4: every 4 frames */
#define FanfareWhiteFrames  0x04
#define TileBuf_LevelPalettes 0x18   /* TileBufSelector */
#define TileBuf_WhitePalettes 0x78
#define Song_Level9         0x20     /* SongRequest */
#define FillHearts_Start    2        /* World_IsFillingHearts */

/* Palette row 7: the record template is 8 bytes; its last 3 colors are replaced by a triple. */
#define PaletteRecordBytes  8
#define PatchedColors       0x04     /* DynTileBuf offset of the first replaced color (fixed: see below) */
#define ColorsPerTriple     3
#define BrownTripleEnd      2        /* index of a triple's last color in Ganon_ColorTriples_Bank1 */
#define BlueTripleEnd       5
#define AshesTripleEnd      8

#define AshesFrame          0x0B
#define Tune1_RoomItem      0x02     /* Tune1Request */
#define RoomItem_Id         0x13

/* ------------------------------------------------------------------------------------------------
 * Link_CheckSlidingTileObjBlocking  bank 1 $A13E                 asm:Link_CheckSlidingTileObjBlocking
 * Cancels Link's move while a sliding push block, rock or gravestone is within $10 pixels of him.
 *
 * Idle and finished tile objects block through their background tiles instead, not here.
 */
void Link_CheckSlidingTileObjBlocking(void)
{
    for (u8 slot = LastObj_Id; slot != 0; slot--) {
        u8 type = ObjType[slot];
        if (type != PushBlock && type != Rock && type != Gravestone && type != ArmosTileObj)
            continue;
        if (ObjState[slot] != TileObjState_Sliding)
            continue;
        u8 dx = ObjX[Link_Id] - ObjX[slot];
        if (Math_Abs(dx, dx & SignBit) >= SlideBlockDistance)
            continue;
        u8 dy = ObjY[Link_Id] + LinkPickupDY - ObjY[slot];
        if (Math_Abs(dy, dy & SignBit) >= SlideBlockDistance)
            continue;
        MovingDir = Dir_None;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Item_UpdatePowerTriforceFanfare  bank 1 $A17C                  asm:Item_UpdatePowerTriforceFanfare
 * Runs the Triforce of Power fanfare: flashes the palettes, then gives the item and frees Link.
 *
 * Called every frame of play in a dungeon. While Link's timer runs the palettes switch between the level's
 * and white every 4 frames; at 0 Link gets the Triforce of Power and level 9's song plays again.
 */
void Item_UpdatePowerTriforceFanfare(void)  /* clobbers X */
{
    if (!IsTriforceFanfareActive)
        return;
    if (ObjTimer[Link_Id] != 0) {
        u8 selector = TileBuf_LevelPalettes;
        if (ObjTimer[Link_Id] == 0) {
            /* Dead: the timer was just found nonzero. Would start a heart refill. */
            World_IsFillingHearts = FillHearts_Start;
            GameSubmode++;
            return;
        }
        if ((ObjTimer[Link_Id] & FanfareFlashMask) >= FanfareWhiteFrames)
            selector = TileBuf_WhitePalettes;
        TileBufSelector = selector;
        return;
    }

    Ganon_AppendAshesPaletteRow_Bank1();
    SongRequest = Song_Level9;
    InvPowerTriforce = 1;
    ObjState[Link_Id] = 0;
    IsTriforceFanfareActive = false;
}

/* ------------------------------------------------------------------------------------------------
 * Item_BeginPowerTriforceFanfare  bank 1 $A1B1                    asm:Item_BeginPowerTriforceFanfare
 * Starts the Triforce of Power fanfare: halts Link for $C0 frames.
 *
 * The inventory byte is set when the fanfare ends.
 */
void Item_BeginPowerTriforceFanfare(void)
{
    IsTriforceFanfareActive++;
    ObjTimer[Link_Id] = FanfareTime;
    ObjState[Link_Id] = LinkState_Halted;
}

/* The shared body of the three palette row 7 routines: the template record appended at DynTileBufLen,
 * then the triple ending at Ganon_ColorTriples_Bank1[triple_end] patched in. Quirk kept: the colors are
 * patched at the fixed offsets 4-6 (right only when DynTileBufLen was 0), and the new length points past
 * the record's end marker instead of at it. */
static void AppendPaletteRow7(u8 triple_end)
{
    u8 dst = DynTileBufLen;
    for (u8 i = 0; i != PaletteRecordBytes; i++)
        DynTileBuf[dst++] = Ganon_PaletteRow7TransferRecord_Bank1[i];
    DynTileBufLen = dst;
    for (s8 i = ColorsPerTriple - 1; i >= 0; i--)
        DynTileBuf[PatchedColors + i] = Ganon_ColorTriples_Bank1[triple_end--];
}

/* ------------------------------------------------------------------------------------------------
 * Unused_ReplaceGanonBrownPaletteRow_Bank1  bank 1 $A1CE  asm:Unused_ReplaceGanonBrownPaletteRow_Bank1
 * Never referenced: cues palette row 7 with Ganon's brown colors (see Ganon_AppendAshesPaletteRow_Bank1).
 */
void Unused_ReplaceGanonBrownPaletteRow_Bank1(void)  /* clobbers X */
{
    AppendPaletteRow7(BrownTripleEnd);  /* asm: BNE into Ganon_AppendAshesPaletteRow_Bank1 */
}

/* ------------------------------------------------------------------------------------------------
 * Unused_ReplaceGanonBluePaletteRow_Bank1  bank 1 $A1D2    asm:Unused_ReplaceGanonBluePaletteRow_Bank1
 * Never referenced: cues palette row 7 with Ganon's blue colors (see Ganon_AppendAshesPaletteRow_Bank1).
 */
void Unused_ReplaceGanonBluePaletteRow_Bank1(void)  /* clobbers X */
{
    AppendPaletteRow7(BlueTripleEnd);
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_AppendAshesPaletteRow_Bank1  bank 1 $A1D6                asm:Ganon_AppendAshesPaletteRow_Bank1
 * Cues a transfer of sprite palette row 7 with the colors of the ashes and the Triforce of Power.
 *
 * Same code as Ganon_AppendPaletteRowTransferRecord_Triforce in bank 4. Ends with X = CurObjIndex.
 */
void Ganon_AppendAshesPaletteRow_Bank1(void)  /* clobbers X */
{
    AppendPaletteRow7(AshesTripleEnd);
}

/* ------------------------------------------------------------------------------------------------
 * Unused_DrawAshes_Bank1  bank 1 $A200                                  asm:Unused_DrawAshes_Bank1
 * Never referenced: draws the pile of ashes (frame image $0B) at object slot X's position.
 */
void Unused_DrawAshes_Bank1(u8 obj_index /*X*/)  /* clobbers X */
{
    Anim_FetchObjPosForSpriteDescriptor(obj_index);
    Anim_DrawObjectNotMirrored(AshesFrame, obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Unused_ActivateRoomItem_Bank1  bank 1 $A208                    asm:Unused_ActivateRoomItem_Bank1
 * Never referenced: makes the room item appear (state 0) unless it was already taken.
 */
void Unused_ActivateRoomItem_Bank1(void)
{
    if (ObjState[RoomItem_Id] == 0)
        return;
    u8 room_id;
    if (!RoomFlags_GetItemTaken(&room_id))
        return;
    ObjState[RoomItem_Id] = 0;
    Tune1Request = Tune1_RoomItem;
}

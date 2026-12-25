/* bank2/demo-story-scroll.c: asm/bank2/demo-story-scroll.asm as pseudo-C.
 *
 * The title's wait, and the story demo: the story screen scrolls in, waits, then the text and the item
 * parade scroll by one pixel line every other frame. Every 8 lines the next line of tiles is queued for
 * the name table the scroll is about to show, with its text if it has one, and the next row of items is
 * put in free object slots at the bottom of the screen. The parade ends with the closing picture.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define TextPtr             0x00         /* [00:01]: the text field of the line (Sub2) */
#define FinalSpriteY        Tmp[0x00]    /* Demo_DrawStoryFinalItem: the row's Y */
#define FinalSpriteX        Tmp[0x01]    /* ... the X of the next sprite */
#define FinalSpritesLeft    Tmp[0x02]    /* ... sprites left, less one */
#define FairyFrame          Tmp[0x0C]    /* the fairy's image 0 or 1 */

/* The line record in DynTileBuf: PPU address, count, 32 tiles, end marker; then the attribute record. */
#define LineTiles           (DynTileBuf + 3)
#define LineLength          0x20
#define AttrRecord          (DynTileBuf + 35)
#define Record_Repeat8      0x48         /* control: one byte written 8 times */
#define Record_EndMarker    0xFF
#define Text_End            0xFF         /* ends a text field */

/* Demo_LineAttrs: flags of a line. */
#define Line_HasText        0x80
#define Line_ClearAttrs     0x40         /* also zero a row of 8 attribute bytes */
#define Line_SpawnItems     0x20         /* the next row of the item parade */

#define ParadeLastSlot      0x0A         /* the parade's objects are in slots $01-$0A */
#define ObjState_Free       0xFF
#define ObjState_Shown      0x00
#define ParadeStartY        0xEF         /* the bottom of the screen */
#define ParadeGoneY         0xF0         /* scrolled off the top (the Y wrapped) */
#define ParadeCentreX       0x78         /* the Triforce piece, alone in its row */
#define FinalPictureX       0x68
#define ItemId_TriforcePiece 0x1B
#define ItemId_Fairy        0x23
#define ItemId_FirstFinal   0x30         /* $30-$33: the four rows of the closing picture */
#define FairyItemSlot       0x14         /* Item_IdToSlot[$23] */
#define FinalRowSprites     6
#define FinalSpriteSpacing  8

#define VScrollEnd          0xF0         /* the bottom of a name table: back to 0 in the other one */
#define StoryShownVScroll   0x08
#define StoryScreens        5            /* the text and parade scroll 5 screens and half of one more */
#define StoryLastHalfLines  0x80
#define StoryFirstLineTilesHi 0x29       /* $2900 */
#define StoryFirstLineAttrsHi 0x2B       /* $2BE0 */
#define StoryFirstLineAttrsLo 0xE0
#define NT0_LastRowHi       0x23         /* $23C0: the end of name table 0's tiles, the start of its attributes */
#define NT2_LastRowHi       0x2B         /* $2BC0 */
#define NT_LastRowLo        0xC0
#define RestartTime         0x39         /* subphase 4 ends on its 57th frame */

#define Unread0416          MEM[0x0416]  /* counted up here; no code of the bank reads it */
#define Unread0430          MEM[0x0430]  /* zeroed here; no code of the bank reads it */

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Animate_Phase0_Sub0  bank 2 $95AC                         asm:Mode0Demo_Animate_Phase0_Sub0
 * Title subphase 0: animates the title for 512 frames, then advances the subphase.
 */
void Mode0Demo_Animate_Phase0_Sub0(void)  /* clobbers X */
{
    if (FrameCounter & 1) {             /* the timer counts every other frame */
        DemoTimer++;
        if (DemoTimer == 0) {
            Mode0Demo_IncSubphase();
            return;
        }
    }
    Title_AnimateSpritesAndGlow();
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Animate_Phase1_Sub0  bank 2 $95C1                         asm:Mode0Demo_Animate_Phase1_Sub0
 * Story subphase 0: scrolls the story screen up 1 pixel every other frame until it is fully shown.
 *
 * The scroll starts at $10 in name table 2, runs to its bottom, which is the top of name table 0, and
 * ends 8 lines into that one.
 */
void Mode0Demo_Animate_Phase1_Sub0(void)
{
    if (FrameCounter & 1) {
        CurVScroll++;
        if (CurVScroll == VScrollEnd) {
            DemoScrolledScreenCount++;
            CurVScroll = 0;
            SwitchNameTablesReq++;
        }
    }
    if (CurVScroll == StoryShownVScroll && DemoScrolledScreenCount != 0) {
        DemoScrolledScreenCount = 0;
        DemoSubphase++;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Animate_Phase1_Sub1  bank 2 $95EC                         asm:Mode0Demo_Animate_Phase1_Sub1
 * Story subphase 1: waits 256 frames and sets the PPU addresses of the first scrolled text line.
 */
void Mode0Demo_Animate_Phase1_Sub1(void)
{
    DemoTimer++;
    if (DemoTimer == 0)
        DemoSubphase++;
    DemoLineTileVramAddrHi = StoryFirstLineTilesHi;
    DemoLineTileVramAddrLo = 0;
    DemoLineAttrVramAddrHi = StoryFirstLineAttrsHi;
    DemoLineAttrVramAddrLo = StoryFirstLineAttrsLo;
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Animate_Phase1_Sub2  bank 2 $960C                         asm:Mode0Demo_Animate_Phase1_Sub2
 * Story subphase 2: scrolls text and item parade; every 8 pixel lines queues the next line of tiles.
 *
 * Ends after 1408 lines (2816 frames). One entry of Demo_LineAttrs is handled every 8 lines, 175 in all.
 * DynTileBufLen is not written: the line record's own end marker (or the attribute record's) ends the
 * buffer.
 */
void Mode0Demo_Animate_Phase1_Sub2(void)  /* clobbers X */
{
    Sprite_HideAll();
    Demo_FreeScrolledOffObjects();
    Demo_AnimateObjects();
    if (!(FrameCounter & 1))
        return;

    for (u8 slot = ParadeLastSlot; slot != 0; slot--)
        ObjY[slot]--;
    DemoScrolledLineCount++;
    if (DemoScrolledLineCount == 0)
        DemoScrolledScreenCount++;
    if (DemoScrolledScreenCount == StoryScreens && DemoScrolledLineCount == StoryLastHalfLines) {
        DemoSubphase++;
        return;
    }

    CurVScroll++;
    if (CurVScroll == VScrollEnd) {
        SwitchNameTablesReq++;
        CurVScroll = 0;
    }
    if (DemoScrolledLineCount & 7)
        return;

    /* Every 8 lines: new items, and the next line of tiles, blank unless it has text. */
    Demo_SpawnLineItems();
    LineTiles[LineLength] = Record_EndMarker;
    for (s8 i = LineLength - 1; i >= 0; i--)
        LineTiles[i] = Chr_Blank;
    DynTileBuf[2] = LineLength;
    DynTileBuf[0] = DemoLineTileVramAddrHi;
    DynTileBuf[1] = DemoLineTileVramAddrLo;

    /* The next line is 32 bytes on; past a name table's last row it is the first row of the other one
     * ($2BC0 -> $2000, $23C0 -> $2800). */
    DemoLineTileVramAddrLo += LineLength;
    if (DemoLineTileVramAddrLo == 0) {
        DemoLineTileVramAddrHi++;
    } else if (DemoLineTileVramAddrLo == NT_LastRowLo) {
        if (DemoLineTileVramAddrHi == NT2_LastRowHi) {
            DemoLineTileVramAddrHi = Ppu_NameTable0Hi;
            DemoLineTileVramAddrLo = 0;
        } else if (DemoLineTileVramAddrHi == NT0_LastRowHi) {
            DemoLineTileVramAddrHi = Ppu_NameTable2Hi;
            DemoLineTileVramAddrLo = 0;
        }
    }

    if (Demo_LineAttrs[DemoLineIndex] & Line_HasText) {
        /* A text field: the column it starts at, its tiles, the end marker. */
        u8 entry = DemoLineTextIndex * 2;
        Tmp[TextPtr] = Demo_LineTextAddrs[entry];
        Tmp[TextPtr + 1] = Demo_LineTextAddrs[entry + 1];
        u8 column = MEM[W16(TextPtr)];
        u8 at = 0;
        for (;;) {
            at++;
            u8 tile = MEM[(u16)(W16(TextPtr) + at)];
            if (tile == Text_End)
                break;
            LineTiles[column] = tile;
            column++;
        }
        DemoLineTextIndex++;
    }
    Demo_QueueLineAttrs();
    DemoLineIndex++;
}

/* ------------------------------------------------------------------------------------------------
 * Demo_QueueLineAttrs  bank 2 $96DD                                             asm:Demo_QueueLineAttrs
 * If the current line has flag $40, appends a record that zeroes one row of 8 attribute bytes.
 *
 * The record goes right after the 35 bytes of the line record, over its end marker.
 */
void Demo_QueueLineAttrs(void)  /* clobbers X */
{
    if (!(Demo_LineAttrs[DemoLineIndex] & Line_ClearAttrs))
        return;
    AttrRecord[0] = DemoLineAttrVramAddrHi;
    AttrRecord[1] = DemoLineAttrVramAddrLo;
    AttrRecord[2] = Record_Repeat8;
    AttrRecord[3] = 0;
    AttrRecord[4] = Record_EndMarker;
    Unread0416++;

    /* The next row of attributes is 8 bytes on; past a name table's last it is the first of the other
     * one ($2C00 -> $23C0, $2400 -> $2BC0). */
    DemoLineAttrVramAddrLo += 8;
    if (DemoLineAttrVramAddrLo != 0)
        return;
    if (DemoLineAttrVramAddrHi == NT0_LastRowHi)
        DemoLineAttrVramAddrHi = NT2_LastRowHi;
    else
        DemoLineAttrVramAddrHi = NT0_LastRowHi;
    DemoLineAttrVramAddrLo = NT_LastRowLo;
}

/* ------------------------------------------------------------------------------------------------
 * Demo_FreeScrolledOffObjects  bank 2 $972A                             asm:Demo_FreeScrolledOffObjects
 * Frees (ObjState = $FF) every parade object in slots $01-$0A whose Y has reached $F0.
 */
void Demo_FreeScrolledOffObjects(void)  /* clobbers X */
{
    for (u8 slot = ParadeLastSlot; slot != 0; slot--) {
        if (ObjY[slot] == ParadeGoneY)
            ObjState[slot] = ObjState_Free;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Demo_SpawnLineItems  bank 2 $973A                                             asm:Demo_SpawnLineItems
 * If the current line has flag $20, spawns the next item parade row at Y = $EF in free object slots.
 *
 * The search for a free slot runs down from slot $0A with no end: the parade never fills the slots. The
 * right-hand item takes the slot below the left-hand one without a look at its state.
 */
void Demo_SpawnLineItems(void)  /* clobbers X */
{
    if (!(Demo_LineAttrs[DemoLineIndex] & Line_SpawnItems))
        return;

    u8 slot = ParadeLastSlot;
    while (ObjState[slot] == ObjState_Shown)
        slot--;

    u8 row = DemoItemRow;
    DemoItemIds[slot] = Demo_LeftItemIds[row];
    ObjY[slot] = ParadeStartY;
    ObjX[slot] = Demo_LeftItemColumnX[0];
    ObjState[slot] = ObjState_Shown;
    if (DemoItemIds[slot] >= ItemId_FirstFinal) {
        ObjX[slot] = FinalPictureX;     /* a row of the closing picture: centred, nothing to its right */
    } else {
        slot--;
        DemoItemIds[slot] = Demo_RightItemIds[row];
        ObjY[slot] = ParadeStartY;
        ObjX[slot] = Demo_RightItemColumnX[0];
        ObjState[slot] = ObjState_Shown;
        if (Demo_LeftItemIds[row] == ItemId_TriforcePiece) {
            /* The Triforce piece is in both lists: its two objects are drawn at the centre, one on the
             * other. */
            ObjX[slot] = ParadeCentreX;
            ObjX[slot + 1] = ParadeCentreX;
            Unread0430 = 0;
        }
    }
    DemoItemRow++;
}

/* ------------------------------------------------------------------------------------------------
 * Demo_AnimateObjects  bank 2 $979D                                             asm:Demo_AnimateObjects
 * Draws every shown parade object in slots $0A down to $01 according to its DemoItemIds value.
 */
void Demo_AnimateObjects(void)  /* clobbers X */
{
    for (u8 slot = ParadeLastSlot; slot != 0; slot--) {
        if (ObjState[slot] != ObjState_Shown)
            continue;
        u8 item_id = DemoItemIds[slot];
        if (item_id == ItemId_Fairy)
            Demo_DrawFairy(slot);
        else if (item_id < ItemId_FirstFinal)
            Item_DrawObject(item_id, slot);
        else
            Demo_DrawStoryFinalItem(slot);
    }
}

/* ------------------------------------------------------------------------------------------------
 * Unused_DemoDecSpriteYs  bank 2 $97C5                                       asm:Unused_DemoDecSpriteYs
 * Dead code (no reference to it): decrements bytes of Sprites+80 indexed by 4 or $C, then A-4 down.
 */
void Unused_DemoDecSpriteYs(u8 offset /*A*/)  /* clobbers X */
{
    u8 at = offset == 0x14 ? 0x0C : 0x04;
    do {
        Sprites[80 + at]--;
        offset -= SpriteRecordSize;
        at = offset;
    } while (!(offset & 0x80));
}

/* ------------------------------------------------------------------------------------------------
 * Demo_DrawFairy  bank 2 $97D8                                                       asm:Demo_DrawFairy
 * Draws the parade fairy (item id $23) in place, switching between 2 frames every 4 frames.
 */
void Demo_DrawFairy(u8 obj_index /*X*/)  /* clobbers X */
{
    Anim_FetchObjPosForSpriteDescriptor(obj_index);
    u8 red_row = Anim_SetSpriteDescriptorRedPaletteRow();
    /* The red row's attribute is 2: doubled it masks FrameCounter bit 2, the image 0 or 1. */
    FairyFrame = ((u8)(red_row << 1) & FrameCounter) >> 2;
    Anim_WriteItemSprites(obj_index, FairyItemSlot);
}

/* ------------------------------------------------------------------------------------------------
 * Demo_DrawStoryFinalItem  bank 2 $97EA                                     asm:Demo_DrawStoryFinalItem
 * Draws one row (up to 6 sprites, 8 pixels apart) of the closing picture for item ids $30-$33.
 *
 * The row's sprite records start at Sprites + row * 24, whatever else is drawn; a tile of 0 leaves a
 * gap and takes no record.
 */
void Demo_DrawStoryFinalItem(u8 obj_index /*X*/)  /* clobbers X */
{
    u8 row = DemoItemIds[obj_index] & 0x0F;
    u8 entry = row * FinalRowSprites;
    u8 sprite = entry * SpriteRecordSize;       /* an offset into Sprites, modulo $100 */
    u8 sprite_y = ObjY[obj_index];
    u8 sprite_x = ObjX[obj_index];
    for (u8 i = 0; i < FinalRowSprites; i++) {
        u8 tile = Demo_StoryFinalSpriteTiles[entry];
        if (tile != 0) {
            Sprites[sprite + Sprite_Tile] = tile;
            Sprites[sprite + Sprite_Y] = sprite_y;
            Sprites[sprite + Sprite_Attr] = Demo_StoryFinalSpriteAttrs[entry];
            Sprites[sprite + Sprite_X] = sprite_x;
            sprite += SpriteRecordSize;
        }
        sprite_x += FinalSpriteSpacing;
        entry++;
    }
    /* left behind as the asm leaves them */
    FinalSpriteY = sprite_y;
    FinalSpriteX = sprite_x;
    FinalSpritesLeft = 0xFF;
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Animate_Phase1_Sub3  bank 2 $9830                         asm:Mode0Demo_Animate_Phase1_Sub3
 * Story subphase 3: keeps drawing the parade objects for 256 frames, then advances the subphase.
 */
void Mode0Demo_Animate_Phase1_Sub3(void)  /* clobbers X */
{
    DemoTimer++;
    if (DemoTimer != 0) {
        Mode0Demo_Animate_Phase1_DrawObjects();     /* asm: a branch to it */
        return;
    }
    DemoSubphase++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Animate_Phase1_Sub4  bank 2 $983C                         asm:Mode0Demo_Animate_Phase1_Sub4
 * Story subphase 4: draws the objects for 56 more frames, then restarts the demo at phase 0.
 */
void Mode0Demo_Animate_Phase1_Sub4(void)  /* clobbers X */
{
    DemoTimer++;
    if (DemoTimer != RestartTime) {
        Mode0Demo_Animate_Phase1_DrawObjects();     /* asm: a branch to it */
        return;
    }
    IsUpdatingMode = 0;                 /* the title is set up again */
    DemoTimer = 0;
    DemoPhase = 0;
    DemoSubphase = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Animate_Phase1_DrawObjects  bank 2 $9854           asm:Mode0Demo_Animate_Phase1_DrawObjects
 * Shared tail of story subphases 3 and 4: hides all sprites, then draws the parade objects.
 */
void Mode0Demo_Animate_Phase1_DrawObjects(void)  /* clobbers X */
{
    Sprite_HideAll();
    Demo_AnimateObjects();
}

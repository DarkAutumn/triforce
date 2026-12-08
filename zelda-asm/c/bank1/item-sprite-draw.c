/* bank1/item-sprite-draw.c: src/bank1/item-sprite-draw.asm as pseudo-C (code bank 1, run from RAM).
 *
 * Item and weapon sprites: an item frame's left tile also decides its shape (one sprite, a mirrored pair, a
 * flippable pair), and the single-sprite writers used by multi-part monsters. The sprite descriptor in the
 * scratch bytes is the one of bank1/object-animation-draw.c.
 */
#include "../zelda.h"

/* Scratch bytes: the sprite descriptor. */
#define SpriteX         Tmp[0x00]
#define LeftTile        Tmp[0x02]
#define RightTile       Tmp[0x03]
#define SpriteAttrs     Tmp[0x03]    /* the single-sprite writers: the one sprite's attributes */
#define LeftAttr        Tmp[0x04]
#define RightAttr       Tmp[0x05]
#define SpritesLeft     Tmp[0x07]
#define DrawnSlot       Tmp[0x08]
#define SpriteSpacing   Tmp[0x0A]
#define ItemFrame       Tmp[0x0C]
#define FlipH           Tmp[0x0F]

#define HalfSpriteWidth     8
#define NextTilePair        2
#define NarrowItemOffset    4        /* one sprite is centered in the 16-pixel cell */
#define SlimPairSpacing     7        /* the two halves overlap by one pixel column */
#define SpriteAttr_FlipH    0x40
#define SpriteAttr_RedRow   0x02     /* sprite palette row 2 */
#define SpriteAttr_LevelRow 0x03     /* sprite palette row 3, the per-level row */
#define FlashRowMask        0x03

/* The left tile chooses the shape. */
#define Chr_HeartItem       0xF3     /* one sprite */
#define FirstNarrowTile     0x20     /* $20-$61: one sprite */
#define FirstSlimTile       0x62     /* below $20 and $62-$6B: mirrored pair 7 pixels apart */
#define FirstMirroredTile   0x6C     /* $6C-$7B: mirrored pair 8 pixels apart */
#define FirstFlippableTile  0x7C     /* $7C and up: two halves, flippable */

/* ------------------------------------------------------------------------------------------------
 * Anim_WriteStaticItemSpritesWithAttributes  bank 1 (RAM) $790C
 *                                                     asm:Anim_WriteStaticItemSpritesWithAttributes
 * Draws frame 0 of an item, unflipped, with attributes A on both sprites.
 */
void Anim_WriteStaticItemSpritesWithAttributes(u8 attrs /*A*/, u8 obj_index /*X*/, u8 item_slot /*Y*/)  /* clobbers X */
{
    Anim_SetSpriteDescriptorAttributes(attrs);
    FlipH = false;
    ItemFrame = 0;
    u8 sprites;
    Anim_WriteItemSprites(obj_index, item_slot, &obj_index, &sprites);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_WriteItemSprites  bank 1 (RAM) $7915                                    asm:Anim_WriteItemSprites
 * Draws an item frame in the next rolling sprite records.
 */
void Anim_WriteItemSprites(u8 obj_index /*X*/, u8 item_slot /*Y*/, u8 *obj_out /*X*/, u8 *sprites /*Y*/)
{
    IsDrawnItemNarrow = false;
    LeftSpriteOffset = Sprite_RollingOffsets[RollingSpriteIndex];
    RightSpriteOffset = Sprite_RollingOffsets[RollingSpriteIndex + 1];
    Anim_WriteSpecificItemSprites(obj_index, item_slot, obj_out, sprites);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_WriteSpecificItemSprites  bank 1 (RAM) $792C                    asm:Anim_WriteSpecificItemSprites
 * Draws an item frame in the sprite records the caller chose; the tile number selects the shape.
 *
 * One sprite: SpriteX + NarrowItemOffset unless LeftAlignHalfWidthObj (Link lifting an item), and
 * IsDrawnItemNarrow + 1 (not cleared here). Link's lifting pose is drawn through here into his own records.
 */
void Anim_WriteSpecificItemSprites(u8 obj_index /*X*/, u8 item_slot /*Y*/, u8 *obj_out /*X*/, u8 *sprites /*Y*/)
{
    DrawnSlot = obj_index;
    SpritesLeft = 1;
    SpriteSpacing = HalfSpriteWidth;
    u8 frame_index = Anim_ItemFrameOffsets[item_slot] + ItemFrame;
    LeftTile = Anim_ItemFrameTiles[frame_index];
    RightTile = LeftTile + NextTilePair;

    u8 tile = LeftTile;
    if (tile == Chr_HeartItem || (tile >= FirstNarrowTile && tile < FirstSlimTile)) {
        if (!LeftAlignHalfWidthObj)
            SpriteX += NarrowItemOffset;
        IsDrawnItemNarrow++;
        SpritesLeft = 0;
        Anim_WriteSpritePair(obj_index, obj_out, sprites);
        return;
    }
    if (tile >= FirstFlippableTile) {
        Anim_WriteHorizontallyFlippableSpritePair(obj_index, obj_out, sprites);
        return;
    }
    if (tile < FirstMirroredTile)
        SpriteSpacing = SlimPairSpacing;
    Anim_WriteMirroredSpritePair(obj_index, obj_out, sprites);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_WriteMirroredSpritePair  bank 1 (RAM) $7979                      asm:Anim_WriteMirroredSpritePair
 * Writes a sprite pair whose right half is the left tile flipped horizontally.
 */
void Anim_WriteMirroredSpritePair(u8 obj_index /*X*/, u8 *obj_out /*X*/, u8 *sprites /*Y*/)
{
    RightTile = LeftTile;
    RightAttr ^= SpriteAttr_FlipH;
    Anim_WriteSpritePair(obj_index, obj_out, sprites);
}

/* ------------------------------------------------------------------------------------------------
 * Anim_SetSpriteDescriptorRedPaletteRow  bank 1 (RAM) $7986      asm:Anim_SetSpriteDescriptorRedPaletteRow
 * Sets both sprites' attributes to 2: sprite palette row 2 (the red row), no flip, in front.
 */
u8 Anim_SetSpriteDescriptorRedPaletteRow(void)
{
    Anim_SetSpriteDescriptorAttributes(SpriteAttr_RedRow);  /* falls in */
    return SpriteAttr_RedRow;
}

/* ------------------------------------------------------------------------------------------------
 * Anim_SetSpriteDescriptorAttributes  bank 1 (RAM) $7988            asm:Anim_SetSpriteDescriptorAttributes
 * Entry with A = the attribute byte for both sprites: [04] := [05] := A. A is unchanged.
 */
void Anim_SetSpriteDescriptorAttributes(u8 attrs /*A*/)
{
    LeftAttr = attrs;
    RightAttr = attrs;
}

/* ------------------------------------------------------------------------------------------------
 * Anim_WriteLevelPaletteSprite  bank 1 (RAM) $798D                      asm:Anim_WriteLevelPaletteSprite
 * Writes one sprite of tile A at object X's position with sprite palette row 3 (the per-level row).
 */
void Anim_WriteLevelPaletteSprite(u8 tile /*A*/, u8 obj_index /*X*/)
{
    SpriteAttrs = SpriteAttr_LevelRow;
    Anim_WriteSprite(tile, obj_index);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_WriteSprite  bank 1 (RAM) $7991                                              asm:Anim_WriteSprite
 * Writes one sprite of tile A at object X's position in the next rolling sprite record.
 *
 * While the object is invincible the whole attribute byte becomes FrameCounter & 3: another palette row
 * every frame, and any flip or priority bit is lost.
 */
void Anim_WriteSprite(u8 tile /*A*/, u8 obj_index /*X*/)
{
    if (ObjInvincibilityTimer[obj_index] != 0)
        SpriteAttrs = FrameCounter & FlashRowMask;
    Anim_WriteSpecificSprite(tile, obj_index, Sprite_RollingOffsets[RollingSpriteIndex]);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_WriteSpecificSprite  bank 1 (RAM) $79A5                              asm:Anim_WriteSpecificSprite
 * Writes one sprite of tile A at object X's position in the sprite record at offset Y.
 *
 * RollingSpriteIndex advances even though the record was chosen by the caller.
 */
void Anim_WriteSpecificSprite(u8 tile /*A*/, u8 obj_index /*X*/, u8 offset /*Y*/)
{
    Sprites[offset + Sprite_Tile] = tile;
    Sprites[offset + Sprite_X] = ObjX[obj_index];
    Anim_EndWriteSprite(ObjY[obj_index], offset);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_EndWriteSprite  bank 1 (RAM) $79AF                                        asm:Anim_EndWriteSprite
 * Entry with A = the sprite's Y coordinate; tile and X are already in the record at offset Y.
 */
void Anim_EndWriteSprite(u8 sprite_y /*A*/, u8 offset /*Y*/)
{
    Sprites[offset + Sprite_Y] = sprite_y;
    Sprites[offset + Sprite_Attr] = SpriteAttrs;
    Sprite_CycleCurIndex();
}

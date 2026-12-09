/* bank1/object-animation-draw.c: asm/bank1/object-animation-draw.asm as pseudo-C (code bank 1, run from RAM).
 *
 * How Link and room objects become sprites: an object is drawn as one or two 8x16 sprites from a sprite
 * descriptor in the scratch bytes (position, tiles, attributes), looked up in the per-type animation
 * tables, with flipping, mirroring and the hit flash. Link always uses sprite records $12 and $13; every
 * other object takes the next pair of the rolling order (Sprite_RollingOffsets), which moves every frame.
 */
#include "../zelda.h"

/* Scratch bytes: the sprite descriptor. */
#define SpriteX         Tmp[0x00]    /* advanced by SpriteSpacing after each sprite */
#define SpriteY         Tmp[0x01]
#define Tiles           (&Tmp[0x02]) /* [02] left, [03] right */
#define LeftTile        Tmp[0x02]
#define RightTile       Tmp[0x03]
#define Attrs           (&Tmp[0x04]) /* [04] left, [05] right */
#define LeftAttr        Tmp[0x04]
#define RightAttr       Tmp[0x05]
#define SpritesLeft     Tmp[0x07]    /* 1: two sprites, 0: one */
#define DrawnSlot       Tmp[0x08]    /* the object slot; nonzero also advances RollingSpriteIndex */
#define SpriteSpacing   Tmp[0x0A]
#define Mirrored        Tmp[0x0C]
#define Frame           Tmp[0x0D]
#define AnimIndex       Tmp[0x0E]    /* 0 = Link, else object type + 1 */
#define FlipH           Tmp[0x0F]

#define LinkLeftSprite      0x48     /* records $12 and $13 */
#define LinkRightSprite     0x4C
#define HalfSpriteWidth     8
#define NextTilePair        2        /* an 8x16 sprite takes two tiles */
#define ObjAttr_HalfWidth   0x02     /* one sprite only, with the caller's left attribute */
#define ObjAttr_OwnAttrs    0x08     /* keeps the caller's attributes */
#define SpriteAttr_FlipH    0x40
#define SpriteAttr_PaletteMask 0x03
#define FlashPaletteMask    0x03     /* the flash's palette row = invincibility timer & 3 */

/* ------------------------------------------------------------------------------------------------
 * Anim_AnimateAndDrawObjectWalking  bank 1 (RAM) $77D4              asm:Anim_AnimateAndDrawObjectWalking
 * Steps a walking object's animation and draws it by its facing direction (not mirrored).
 *
 * Anim_AnimateObjWalking hands back the frame (0 or 1 sideways, 2 down, 3 up) and sets the position and
 * FlipH. Only types $01-$06 (Lynel, Moblin, Goriya) are drawn by the object loop through here.
 */
void Anim_AnimateAndDrawObjectWalking(u8 obj_index /*X*/)  /* clobbers X */
{
    u8 frame = Anim_AnimateObjWalking(obj_index);
    Anim_DrawObjectNotMirrored(frame, obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Anim_DrawObjectMirrored  bank 1 (RAM) $77DB                                asm:Anim_DrawObjectMirrored
 * Draws object X with frame A as a mirrored pair: the right sprite is the left tile flipped.
 */
u8 Anim_DrawObjectMirrored(u8 frame /*A*/, u8 obj_index /*X*/)  /* returns X */
{
    Mirrored = true;
    return Anim_DrawObjectWithType(frame, obj_index, ObjType[obj_index]);
}

/* ------------------------------------------------------------------------------------------------
 * Anim_DrawObjectNotMirrored  bank 1 (RAM) $77DF                          asm:Anim_DrawObjectNotMirrored
 * Draws object X with frame A as two different halves, flipped horizontally when [0F] is nonzero.
 */
u8 Anim_DrawObjectNotMirrored(u8 frame /*A*/, u8 obj_index /*X*/)  /* returns X */
{
    Mirrored = false;
    return Anim_DrawObjectWithType(frame, obj_index, ObjType[obj_index]);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_DrawObjectWithType  bank 1 (RAM) $77E6                                asm:Anim_DrawObjectWithType
 * Draws an object with the animation of object type Y (animation index Y + 1).
 *
 * Link's candle fire (slots $10, $11) enters here with the standing fire's type.
 */
u8 Anim_DrawObjectWithType(u8 frame /*A*/, u8 obj_index /*X*/, u8 obj_type /*Y*/)  /* returns X */
{
    return Anim_DrawObjectWithAnim(frame, obj_index, obj_type + 1);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_DrawObjectWithAnim  bank 1 (RAM) $77E7                                asm:Anim_DrawObjectWithAnim
 * Draws an object with animation index Y, using Link's own sprite records or the next rolling pair.
 */
u8 Anim_DrawObjectWithAnim(u8 frame /*A*/, u8 obj_index /*X*/, u8 anim_index /*Y*/)  /* returns X */
{
    Frame = frame;
    AnimIndex = anim_index;
    DrawnSlot = obj_index;

    LeftSpriteOffset = Sprite_RollingOffsets[RollingSpriteIndex];
    u8 right_offset = Sprite_RollingOffsets[RollingSpriteIndex + 1];
    if (obj_index == Link_Id) {
        LeftSpriteOffset = LinkLeftSprite;
        right_offset = LinkRightSprite;
    }
    return Anim_DrawObjectWithAnimAndSpecificSprites(right_offset, obj_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_DrawObjectWithAnimAndSpecificSprites  bank 1 (RAM) $7804
 *                                                     asm:Anim_DrawObjectWithAnimAndSpecificSprites
 * Looks up the frame's tile and attributes and writes the object's one or two sprites.
 *
 * Monster slots: ObjAttr_HalfWidth draws one sprite with the caller's LeftAttr, ObjAttr_OwnAttrs two with
 * the caller's attributes. Link and slots Sword_Id and up take theirs from Anim_ObjFrameAttrs. Link is
 * never mirrored. Callers in other banks pass records $10 and $11, drawn over Link.
 */
u8 Anim_DrawObjectWithAnimAndSpecificSprites(u8 right_offset /*A*/, u8 obj_index /*X*/)  /* returns X */
{
    RightSpriteOffset = right_offset;
    SpritesLeft = 1;
    SpriteSpacing = HalfSpriteWidth;
    u8 frame_index = Anim_ObjFrameOffsets[AnimIndex] + Frame;
    LeftTile = Anim_ObjFrameTiles[frame_index];
    RightTile = LeftTile + NextTilePair;

    bool monster_slot = obj_index != Link_Id && obj_index < Sword_Id;
    if (monster_slot && (ObjAttr[obj_index] & ObjAttr_HalfWidth)) {
        SpritesLeft--;
        return Anim_WriteSpritePair(obj_index);
    }
    if (!monster_slot || !(ObjAttr[obj_index] & ObjAttr_OwnAttrs))
        Anim_SetSpriteDescriptorAttributes(Anim_ObjFrameAttrs[frame_index]);

    if (obj_index == Link_Id || !Mirrored)
        return Anim_WriteHorizontallyFlippableSpritePair(obj_index);
    else
        return Anim_WriteMirroredSpritePair(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Anim_WriteHorizontallyFlippableSpritePair  bank 1 (RAM) $784E
 *                                                     asm:Anim_WriteHorizontallyFlippableSpritePair
 * Writes the sprite pair, first swapping the halves and flipping both when [0F] is nonzero.
 */
u8 Anim_WriteHorizontallyFlippableSpritePair(u8 obj_index /*X*/)  /* returns X */
{
    if (FlipH) {
        u8 left = LeftTile;
        LeftTile = RightTile;
        RightTile = left;
        LeftAttr ^= SpriteAttr_FlipH;
        RightAttr ^= SpriteAttr_FlipH;
    }
    return Anim_WriteSpritePair(obj_index);      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_WriteSpritePair  bank 1 (RAM) $7868                                      asm:Anim_WriteSpritePair
 * Writes one or two sprites from the descriptor in [00]-[0A]; a slot with invincibility time flashes.
 *
 * Flash: while ObjInvincibilityTimer is nonzero the palette row of both attributes is the timer's low two
 * bits; the timer drops every second frame, so the row changes every 2 frames.
 */
u8 Anim_WriteSpritePair(u8 obj_index /*X*/)  /* returns X */
{
    if (ObjInvincibilityTimer[obj_index] != 0) {
        for (s8 side = 1; side >= 0; side--) {
            Attrs[side] &= ~SpriteAttr_PaletteMask;
            Attrs[side] |= ObjInvincibilityTimer[obj_index] & FlashPaletteMask;
        }
    }
    u8 drawn_slot;
    Anim_WriteSpritePairNotFlashing(&drawn_slot);         /* falls in */
    return drawn_slot;
}

/* ------------------------------------------------------------------------------------------------
 * Anim_WriteSpritePairNotFlashing  bank 1 (RAM) $7885                 asm:Anim_WriteSpritePairNotFlashing
 * Entry that skips the flash: writes the sprites with [04], [05] as given. X need not be set.
 *
 * SpriteX moves right by SpriteSpacing after each sprite; RollingSpriteIndex advances once per sprite
 * unless DrawnSlot is Link. Hands back DrawnSlot (X); returns A as the asm leaves it (the last rolling
 * index, or 0 for Link).
 */
u8 Anim_WriteSpritePairNotFlashing(u8 *obj_out /*X*/)
{
    u8 offset = LeftSpriteOffset;
    u8 a;
    u8 side = 0;
    do {
        Sprites[offset + Sprite_Tile] = Tiles[side];
        Sprites[offset + Sprite_Y] = SpriteY;
        Sprites[offset + Sprite_X] = SpriteX;
        SpriteX += SpriteSpacing;
        Sprites[offset + Sprite_Attr] = Attrs[side];
        offset = RightSpriteOffset;
        a = DrawnSlot;
        if (DrawnSlot != Link_Id)
            a = Sprite_CycleCurIndex();
        side++;
    } while ((s8)--SpritesLeft >= 0);
    *obj_out = DrawnSlot;
    return a;
}

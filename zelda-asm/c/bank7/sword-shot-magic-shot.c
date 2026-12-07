/* bank7/sword-shot-magic-shot.c: src/bank7/sword-shot-magic-shot.asm as pseudo-C.
 *
 * Link's shot in slot $0E: the sword shot ($10 flying, $11 spreading) and the rod's magic shot ($80). A
 * flying shot stops only at the room bounds (tiles do not stop it) or on a monster (the collision code
 * calls SwordShot_HandleBlocked). A stopped sword shot spreads into four corners for 22 frames; a stopped
 * magic shot vanishes, leaving a standing fire when Link has the book.
 *
 * The shared RTS SwordShot_Return is the end of SwordShot_UpdateSpread here (and is reached by branches
 * from boomerang-arrow-food). Link_EndMoveAndAnimate_Return is the first return of
 * SwordShot_UpdateOrMagicShot: inlined here: asm:Link_EndMoveAndAnimate_Return
 */
#include "../zelda.h"

/* Scratch bytes. */
#define DrawX           Tmp[0x00]    /* the sprite's position, for Anim_WriteItemSprites */
#define DrawY           Tmp[0x01]
#define CornerDX        Tmp[0x02]    /* the spread: offset of this corner from the centre, X and Y */
#define CornerDY        Tmp[0x03]
#define WeaponFrame     Tmp[0x0C]    /* 0 vertical, 1 horizontal, 2 the spread's corner */
#define MovingDir       Tmp[0x0F]    /* Obj_MoveShot: 0 when the shot was at a room bound and did not move */
#define DrawFlipped     Tmp[0x0F]    /* drawing: nonzero flips the image horizontally */

#define ShotState_SpreadingBit  0x01
#define LinkGridMask            0x07     /* a grid offset with these bits clear is set back to 0 */
#define SidewaysDrop            3        /* a sideways shot is drawn 3 pixels lower */
#define PaletteMask             0x03     /* FrameCounter & 3: a new palette every frame */
#define ItemSlot_SwordShot      0x22     /* the images Anim_WriteItemSprites draws */
#define ItemSlot_MagicShot      0x23     /* its third frame is the spread's corner */
#define FireState_Moving        0x21
#define BookFireFrames          0x4F     /* the book's standing fire; a candle's gets $3F in Fire_Update */
#define SpreadStartOffset       0xFE     /* -2: the corners start 2 pixels from the centre */
#define SpreadEndOffset         0xE8     /* -24: the shot ends after the frame drawn at -23 */
#define CornerMaxX              0xFC     /* a corner right of the centre at $FC or more is not drawn */
#define CornerMaxDistance       0x20     /* a corner farther than this has wrapped around the screen */
#define CornerMinYUW            0x3E     /* in a dungeon a corner is drawn only at Y $3E-$E7 */
#define CornerMaxYUW            0xE8
#define SpreadCorners           4

/* ------------------------------------------------------------------------------------------------
 * SwordShot_UpdateOrMagicShot  bank 7 $F36F                               asm:SwordShot_UpdateOrMagicShot
 * Updates Link's sword shot or magic shot each frame: moves it, stops it at the room bounds, draws it.
 *
 * Mode5Play_UpdateWorld calls it for slot $0E. The speed is the ObjQSpeedFrac SwordShot_SetUpWithState
 * gave it. Obj_MoveShot is handed no [0E]: whether it counts the grid offset depends on what earlier code
 * left there.
 */
void SwordShot_UpdateOrMagicShot(u8 shot_index /*X*/)
{
    u8 state = ObjState[shot_index];
    if (state == 0)
        return;
    if (state & ShotState_SpreadingBit) {
        SwordShot_UpdateSpread(shot_index);
        return;
    }

    /* (The asm tests ObjGridOffset here, and both ways go on at the next instruction.) */
    Obj_MoveShot(ObjDir[shot_index], shot_index);
    if (MovingDir == Dir_None) {
        SwordShot_HandleBlocked(shot_index);    /* at a room bound */
        return;
    }
    if ((ObjGridOffset[shot_index] & LinkGridMask) == 0)
        ObjGridOffset[shot_index] = 0;
    SwordShot_DrawOrMagicShot(shot_index);      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * SwordShot_DrawOrMagicShot  bank 7 $F391                                   asm:SwordShot_DrawOrMagicShot
 * Draws a flying sword shot or magic shot, flashing through the four sprite palettes.
 *
 * shot_index = $0E for Link's shot, or a monster slot holding a monster's shot (MonsterSwordShot, or the
 * magic shots $58 and $59, from the monster shot update in bank 4).
 */
void SwordShot_DrawOrMagicShot(u8 shot_index /*X*/)
{
    Anim_FetchObjPosForSpriteDescriptor(shot_index);    /* DrawX, DrawY; DrawFlipped = 0 */
    u8 dir = ObjDir[shot_index];
    if (dir & Dir_Horizontal)
        DrawY += SidewaysDrop;

    u8 dir_index;
    Dir_GetOpposite(dir, &dir_index);
    Anim_SetSpriteDescriptorAttributes((FrameCounter & PaletteMask) | Anim_WeaponBaseAttrsByRDir[dir_index]);
    WeaponFrame = Anim_WeaponFramesByRDir[dir_index];
    if (dir_index == DirIndex_Left)
        DrawFlipped++;      /* the right-facing image, flipped */

    /* A monster's shot (below Link's weapon slots) by its type; Link's by its state. */
    u8 image;
    if (shot_index < Sword_Id)
        image = ObjType[shot_index] == MonsterSwordShot ? ItemSlot_SwordShot : ItemSlot_MagicShot;
    else
        image = (ObjState[shot_index] & MagicShotState_Flying) ? ItemSlot_MagicShot : ItemSlot_SwordShot;
    u8 unused_x, unused_y;
    Anim_WriteItemSprites(shot_index, image, &unused_x, &unused_y);
}

/* ------------------------------------------------------------------------------------------------
 * SwordShot_HandleBlocked  bank 7 $F3D4                                       asm:SwordShot_HandleBlocked
 * Stops Link's shot: a sword shot starts spreading; a magic shot vanishes (leaving a fire with the book).
 *
 * shot_index is always $0E. With the book, Candle_Wield claims fire slot $10 or $11 (with its sound);
 * HasUsedCandle and Link's state are kept across it, so the fire needs no candle, is not refused after the
 * blue candle's use in this room, does not count as that use, and Link does not take the item-use state.
 * Quirk kept: with both fire slots busy Candle_Wield hands back $11, and a moving candle fire there ($21)
 * is turned into the book's fire at the shot. Also: Link_PlaceWeaponAhead, under Candle_Wield, leaves
 * [02] = $F0, which the collision code then takes for the monster's middle X for its remaining weapons.
 */
void SwordShot_HandleBlocked(u8 shot_index /*X*/)
{
    if (!(ObjState[shot_index] & MagicShotState_Flying)) {
        SwordShot_StartSpread(shot_index);
        return;
    }
    if (!InvBook) {
        SwordShot_Deactivate(shot_index);
        return;
    }

    u8 link_state = ObjState[Link_Id];
    u8 has_used_candle = HasUsedCandle;
    HasUsedCandle = 0;
    u8 fire_index = Candle_Wield();
    HasUsedCandle = has_used_candle;
    ObjState[Link_Id] = link_state;

    /* A moving fire in that slot becomes a standing fire ($22) at the shot, facing as it did. */
    if (ObjState[fire_index] == FireState_Moving) {
        ObjState[fire_index]++;
        ObjX[fire_index] = ObjX[SwordShot_Id];
        ObjY[fire_index] = ObjY[SwordShot_Id];
        ObjDir[fire_index] = ObjDir[SwordShot_Id];
        ObjTimer[fire_index] = BookFireFrames;
    }
    SwordShot_DeactivateSlot0E();   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * SwordShot_DeactivateSlot0E  bank 7 $F411                                 asm:SwordShot_DeactivateSlot0E
 * Deactivates Link's shot in slot $0E; second entry of SwordShot_HandleBlocked and the end of
 * SwordShot_UpdateSpread.
 */
void SwordShot_DeactivateSlot0E(void)
{
    SwordShot_Deactivate(SwordShot_Id);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * SwordShot_Deactivate  bank 7 $F413                                             asm:SwordShot_Deactivate
 * Deactivates the shot in slot X (state = 0).
 */
void SwordShot_Deactivate(u8 shot_index /*X*/)
{
    Obj_ResetState(shot_index);
}

/* ------------------------------------------------------------------------------------------------
 * SwordShot_StartSpread  bank 7 $F416                                           asm:SwordShot_StartSpread
 * Puts a stopped sword shot into the spreading state ($10 becomes $11) with corner offset -2.
 *
 * From here on ObjDir is not a direction: it is the offset of the left and top corners from the centre;
 * the right and bottom ones use the same distance with the opposite sign.
 */
void SwordShot_StartSpread(u8 shot_index /*X*/)
{
    ObjState[shot_index]++;     /* bit 0: spreading */
    ObjDir[shot_index] = SpreadStartOffset;
}

/* ------------------------------------------------------------------------------------------------
 * SwordShot_UpdateSpread  bank 7 $F41D                                         asm:SwordShot_UpdateSpread
 * Draws the four corners of a spreading sword shot, moves them 1 pixel outward, and ends the shot.
 *
 * 22 frames, offsets $FE down to $E9 (2 to 23 pixels on each axis); then the slot is free for a new shot.
 * The spread does no damage. A corner is not drawn when its X would wrap around the screen, or in a dungeon
 * when its Y is outside $3E-$E7. Corners: 3 top-left, 2 bottom-left, 1 bottom-right, 0 top-right.
 */
void SwordShot_UpdateSpread(u8 shot_index /*X*/)
{
    CornerDX = ObjDir[shot_index];
    CornerDY = ObjDir[shot_index];
    DrawFlipped = 0;

    for (int corner = SpreadCorners - 1; corner >= 0; corner--) {
        u8 dx = CornerDX, dy = CornerDY;

        /* The flip bits mirror the one corner image; the palette flashes. */
        Anim_SetSpriteDescriptorAttributes((FrameCounter & PaletteMask) | SwordShot_SpreadCornerAttrs[corner]);

        u8 x = ObjX[shot_index] + CornerDX;
        DrawX = x;
        bool drawn;
        if (x >= ObjX[shot_index])
            drawn = x < CornerMaxX && (u8)(x - ObjX[shot_index]) < CornerMaxDistance;
        else
            drawn = (u8)(ObjX[shot_index] - x) < CornerMaxDistance;
        if (drawn) {
            u8 y = ObjY[shot_index] + CornerDY;
            DrawY = y;
            if (CurLevel == Level_Overworld || (y >= CornerMinYUW && y < CornerMaxYUW)) {
                WeaponFrame = 2;
                u8 unused_y;
                Anim_WriteItemSprites(shot_index, ItemSlot_MagicShot, &shot_index, &unused_y);
            }
        }
        CornerDX = dx;
        CornerDY = dy;

        /* Negate one offset in turn for the next corner: Y after corner 3, X after 2, Y after 1. The asm
         * uses the index as the address ([03], [02]; 1 -> [03]), so after corner 0 it negates [00]. */
        u8 *offset = corner == 2 ? &CornerDX : corner == 0 ? &DrawX : &CornerDY;
        *offset = -*offset;
    }

    /* One pixel farther next frame; the end at -24. */
    if (--ObjDir[shot_index] == SpreadEndOffset)
        SwordShot_DeactivateSlot0E();
}

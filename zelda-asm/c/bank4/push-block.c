/* bank4/push-block.c: src/bank4/push-block.asm as pseudo-C.
 *
 * The dungeon push block (type $68, slot $0B): waits for Link to push it $10 frames in a row once the room
 * is clear, slides one square, and becomes a block again, which the room's secret trigger reads. Then the
 * sprite helpers that draw a monster in front of Link (Like-Like, Wallmaster).
 */
#include "../zelda.h"

#define PushBlockState_Mask   0x03
#define PushBlockState_Idle   0
#define PushBlockState_Moving 1
#define PushBlockState_Done   2

#define LinkFeetOffsetY       3       /* Link's Y + 3 lines up with a square's Y */
#define PushReach             0x11    /* Link must be nearer than this on the other axis */
#define PushTime              0x10    /* frames of pushing in a row */
#define SquareSize            0x10    /* the slide: one square */

/* PushBlock_PushDirs index: where Link stands. */
#define Side_Below            0
#define Side_Right            2       /* +1: above, left */

#define Tune_Secret           0x04    /* Tune1Request: the "secret" tune */

/* The two sprite records drawn in front of Link's ($12, $13). */
#define SpriteOverLinkLeft    0x40    /* offset of sprite record $10 */
#define SpriteOverLinkRight   0x44    /* offset of sprite record $11 */
#define SpriteHiddenY         0xF8    /* a sprite Y below the screen */

/* Scratch bytes. */
#define SpriteY         Tmp[0x01]   /* Anim_FetchObjPosForSpriteDescriptor's sprite Y */
#define MovingDir       Tmp[0x0F]   /* Obj_MoveByQSpeed's direction */
#define DrawObjSlot     Tmp[0x08]   /* Anim_DrawObjectWithAnimAndSpecificSprites' parameters */
#define DrawMirrored    Tmp[0x0C]
#define DrawFrameImage  Tmp[0x0D]
#define DrawAnimIndex   Tmp[0x0E]

/* ------------------------------------------------------------------------------------------------
 * PushBlock_Update  bank 4 $81F7                                                 asm:PushBlock_Update
 * Push block (type $68) update: dispatches on the low 2 bits of its state.
 */
void PushBlock_Update(u8 block_index /*X*/)  /* clobbers X */
{
    switch (ObjState[block_index] & PushBlockState_Mask) {
    case PushBlockState_Idle:   PushBlock_State0Idle(block_index);   break;
    case PushBlockState_Moving: PushBlock_State1Moving(block_index); break;
    case PushBlockState_Done:   PushBlock_State2Done();              break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * PushBlock_State0Idle  bank 4 $8204                                         asm:PushBlock_State0Idle
 * Push block state 0: counts the frames Link pushes it and starts it sliding after $10 frames.
 *
 * A frame counts when: the room is clear (IsRoomAllDead; it wraps to 0 one frame in 256, and the count
 * restarts then); Link is in line with the block (same X, or his Y + 3 = its Y) and nearer than
 * PushReach on the other axis; and he holds exactly the one direction toward it. Any other frame
 * restarts the count. On the PushTime-th frame the block takes Link's direction, starts sliding and its
 * square becomes floor.
 */
void PushBlock_State0Idle(u8 block_index /*X*/)  /* clobbers X */
{
    if (IsRoomAllDead == 0) {
        PushBlock_ResetPushTimer(block_index);
        return;
    }

    u8 side, diff;
    if (ObjX[Link_Id] == ObjX[block_index]) {
        side = Side_Below;
        diff = ObjY[Link_Id] + LinkFeetOffsetY - ObjY[block_index];
    } else {
        if ((u8)(ObjY[Link_Id] + LinkFeetOffsetY) != ObjY[block_index]) {
            PushBlock_ResetPushTimer(block_index);
            return;
        }
        side = Side_Right;
        diff = ObjX[Link_Id] - ObjX[block_index];
    }
    if ((s8)diff < 0) {
        side++;                         /* above, or left */
        diff = Math_Negate(diff);
    }
    if (diff >= PushReach || ObjInputDir[Link_Id] != PushBlock_PushDirs[side]) {
        PushBlock_ResetPushTimer(block_index);
        return;
    }

    PushBlock_ObjPushTimer[block_index]++;
    if (PushBlock_ObjPushTimer[block_index] < PushTime)
        return;                         /* inlined here: asm:PushBlock_State0Idle_Return */

    ObjDir[block_index] = ObjInputDir[Link_Id];
    ObjState[block_index]++;            /* PushBlockState_Moving */
    ReturnToBank4++;                    /* back to bank 4 after the call below */
    block_index = Tile_ChangeTileObjTiles(Tile_UWFloor, block_index);
    PushBlock_Draw(block_index);        /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * PushBlock_Draw  bank 4 $8253                                                     asm:PushBlock_Draw
 * Draws the push block as sprites (frame image 0) at the object's X and Y - 1.
 *
 * A sprite shows one line below its Y value.
 */
u8 PushBlock_Draw(u8 block_index /*X*/)  /* returns X */
{
    Anim_FetchObjPosForSpriteDescriptor(block_index);
    SpriteY--;
    u8 unused_y;
    Anim_DrawObjectNotMirrored(0, block_index, &block_index, &unused_y);
    return block_index;
}

/* ------------------------------------------------------------------------------------------------
 * PushBlock_ResetPushTimer  bank 4 $825D                                 asm:PushBlock_ResetPushTimer
 * Sets the push timer to 0: Link is not pushing on this frame.
 */
void PushBlock_ResetPushTimer(u8 block_index /*X*/)
{
    PushBlock_ObjPushTimer[block_index] = 0;
}

/* ------------------------------------------------------------------------------------------------
 * PushBlock_State1Moving  bank 4 $8263                                     asm:PushBlock_State1Moving
 * Push block state 1: slides the block; after $10 pixels turns it back into tiles and flags it.
 *
 * Moves at the slot's q-speed ($20 from room entry): $20 frames for the square. At the end: the "secret"
 * tune, block tiles at the new place, state 2, BlockPushComplete + 1.
 */
void PushBlock_State1Moving(u8 block_index /*X*/)  /* clobbers X */
{
    MovingDir = ObjDir[block_index];
    Obj_MoveByQSpeed(block_index);
    block_index = PushBlock_Draw(block_index);

    u8 offset = ObjGridOffset[block_index];
    if (offset != SquareSize && offset != (u8)-SquareSize)
        return;                         /* inlined here: asm:PushBlock_State2Done */

    Tune1Request = Tune_Secret;
    ReturnToBank4++;
    block_index = Tile_ChangeTileObjTiles(Tile_Block, block_index);
    ObjState[block_index]++;            /* PushBlockState_Done */
    BlockPushComplete++;
}

/* ------------------------------------------------------------------------------------------------
 * PushBlock_State2Done  bank 4 $8289                                         asm:PushBlock_State2Done
 * Push block state 2: finished, nothing to do. Also the exit of PushBlock_State1Moving.
 */
void PushBlock_State2Done(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_HideOverLink  bank 4 $828A                                           asm:Sprite_HideOverLink
 * Hides sprite records $10 and $11, the pair used to draw a monster in front of Link.
 */
void Sprite_HideOverLink(void)
{
    Sprites[SpriteOverLinkLeft] = SpriteHiddenY;    /* the Y bytes */
    Sprites[SpriteOverLinkRight] = SpriteHiddenY;
}

/* The common part, asm:Sprite_DrawObjMirroredOverLink at its unnamed label. The animation index is the
 * object type + 1: Link takes two animation indexes. */
static u8 DrawOverLink(u8 frame_image, u8 obj_index, bool mirrored)
{
    DrawMirrored = mirrored;
    DrawFrameImage = frame_image;
    DrawAnimIndex = ObjType[obj_index] + 1;
    DrawObjSlot = obj_index;
    LeftSpriteOffset = SpriteOverLinkLeft;
    u8 unused_y;
    Anim_DrawObjectWithAnimAndSpecificSprites(SpriteOverLinkRight, obj_index, &obj_index, &unused_y);
    return obj_index;
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_DrawObjNotMirroredOverLink  bank 4 $8293               asm:Sprite_DrawObjNotMirroredOverLink
 * Draws an object into sprite records $10 and $11 (in front of Link), flippable by [0F].
 *
 * The sprite position is in [00] and [01].
 */
void Sprite_DrawObjNotMirroredOverLink(u8 frame_image /*A*/, u8 obj_index /*X*/)  /* clobbers X */
{
    DrawOverLink(frame_image, obj_index, false);
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_DrawObjMirroredOverLink  bank 4 $8297                     asm:Sprite_DrawObjMirroredOverLink
 * Draws an object into sprite records $10 and $11 (in front of Link), right half mirroring the left.
 *
 * Records $10 and $11 come before Link's ($12, $13) in the sprite buffer, so the object shows over him.
 * Used by Like-Like and Wallmaster while they hold Link.
 */
u8 Sprite_DrawObjMirroredOverLink(u8 frame_image /*A*/, u8 obj_index /*X*/)  /* returns X */
{
    return DrawOverLink(frame_image, obj_index, true);
}

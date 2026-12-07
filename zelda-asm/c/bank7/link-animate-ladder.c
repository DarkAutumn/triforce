/* bank7/link-animate-ladder.c: src/bank7/link-animate-ladder.asm as pseudo-C.
 *
 * Link's end-of-frame step, after the move: a finished grid step is set back to 0, the ladder is laid down
 * at water, the warps under Link are checked (stairs, caves, level entrances), then Link is animated and
 * drawn and the shield is patched into his sprite tiles. The four trampolines at the top only call it and
 * switch back to their caller's bank; a bank switch is not written in C (README, "Bank switches").
 *
 * The shared RTS Link_EndMoveAndAnimate_Return is each "return" of the shield code below:
 * inlined here: asm:Link_EndMoveAndAnimate_Return
 */
#include "../zelda.h"

/* Scratch bytes this file uses. */
#define ProbeDir         Tmp[0x0F]    /* the direction Tile_GetAheadOfObj looks in */
#define LinkSpriteY      Tmp[0x01]    /* Link_AnimateWalking's sprite Y, read by Anim_DrawObjectWithAnim */

#define FrozenAnimCounter  6          /* Link_EndMoveAndDraw holds the counter here: it never reaches 0 */
#define LinkGridStepMask   0x07       /* a grid offset with these bits clear is a whole step (+-8) */
#define LadderRoomsOW      6          /* entries of Ladder_RoomIdsOW */
#define WaterTileUW        0xF4       /* the dungeon's water, as the tile lookup returns it */
#define FirstWaterTileOW   0x8D       /* the OW's water tiles; the lookup has turned $8D and $91 into $26 */
#define LastWaterTileOW    0x98
#define LadderState_Laid   1          /* laid down, Link not on it yet (Ladder_CheckAndDraw sets 2) */
#define LinkDrawDrop       2          /* Link is drawn this many pixels below ObjY in the OW and a cellar */
#define ItemUseFrames      4          /* frames 4-7 are frames 0-3 in the item-use pose */
#define Anim_Link          0          /* Link's animation index */

/* Link's two sprite records, $12 (left half) and $13 (right half), as the shield code indexes them. */
#define LinkSprites        (&Sprites[0x48])
#define LeftHalfTile       1          /* LinkSprites[1]: the left half's tile; [2] its attributes */
#define RightHalfTile      5          /* LinkSprites[5]: the right half's tile; [6] its attributes */
#define LastFacingDownTile 0x0A       /* facing down, the walk frame puts $08 or $0A on the left half */
#define ShieldTileOffset   0x50       /* $08 -> $58, $0A -> $5A: the small shield */
#define ShieldHalfTiles    4          /* entries of Link_ShieldHalfTiles */
#define FlippedDownTile    0x0A       /* the facing-down frame drawn flipped: its right half on the left */
#define SpriteAttr_FlipAndPriority 0xF0

/* ------------------------------------------------------------------------------------------------
 * Link_EndMoveAndAnimate_ReturnToBank4  bank 7 $F213             asm:Link_EndMoveAndAnimate_ReturnToBank4
 * Link_EndMoveAndAnimate for callers in bank 4: returns with bank 4 switched in.
 */
void Link_EndMoveAndAnimate_ReturnToBank4(void)
{
    Link_EndMoveAndAnimate(Link_Id);    /* X: whatever, the result is not used */
}

/* ------------------------------------------------------------------------------------------------
 * Link_EndMoveAndDraw_ReturnToBank1  bank 7 $F21B                   asm:Link_EndMoveAndDraw_ReturnToBank1
 * Link_EndMoveAndDraw for callers in bank 1: returns with bank 1 switched in.
 */
void Link_EndMoveAndDraw_ReturnToBank1(void)
{
    Link_EndMoveAndDraw(Link_Id);       /* X: whatever, the result is not used */
}

/* ------------------------------------------------------------------------------------------------
 * Link_EndMoveAndAnimate_ReturnToBank1  bank 7 $F223             asm:Link_EndMoveAndAnimate_ReturnToBank1
 * Link_EndMoveAndAnimate for callers in bank 1: returns with bank 1 switched in.
 *
 * asm: it jumps to the bank switch of Link_EndMoveAndDraw_ReturnToBank1, which is all that is left of it.
 */
void Link_EndMoveAndAnimate_ReturnToBank1(void)
{
    Link_EndMoveAndAnimate(Link_Id);    /* X: whatever, the result is not used */
}

/* ------------------------------------------------------------------------------------------------
 * Link_EndMoveAndDraw_ReturnToBank4  bank 7 $F229                   asm:Link_EndMoveAndDraw_ReturnToBank4
 * Link_EndMoveAndDraw for callers in bank 4: returns with bank 4 switched in.
 */
u8 Link_EndMoveAndDraw_ReturnToBank4(u8 caller_x /*X*/)  /* returns X */
{
    return Link_EndMoveAndDraw(caller_x);
}

/* ------------------------------------------------------------------------------------------------
 * Link_EndMoveAndDraw  bank 7 $F231                                               asm:Link_EndMoveAndDraw
 * Link_EndMoveAndAnimate with the animation frozen: Link is drawn in his current walk frame.
 *
 * The counter set on every call never reaches 0, so neither the walk frame nor a sword or item state
 * ($10, $11 ...) advances. caller_x: see Link_EndMoveAndAnimate.
 */
u8 Link_EndMoveAndDraw(u8 caller_x /*X*/)  /* returns X */
{
    ObjAnimCounter[Link_Id] = FrozenAnimCounter;
    return Link_EndMoveAndAnimate(caller_x);    /* falls in (a BNE always taken) */
}

/* ------------------------------------------------------------------------------------------------
 * Link_EndMoveAndAnimateBetweenRooms  bank 7 $F238                asm:Link_EndMoveAndAnimateBetweenRooms
 * Link_EndMoveAndAnimate for the frames between rooms: OW only; in a dungeon Link is not drawn.
 *
 * Callers: the leave-room init (mode 6), the room scroll (mode 7 init and update) and the between-rooms
 * draw of the room entry code. In a dungeon X comes back as the caller left it.
 */
u8 Link_EndMoveAndAnimateBetweenRooms(u8 caller_x /*X*/)  /* returns X */
{
    if (CurLevel != Level_Overworld)
        return caller_x;  /* a branch to an RTS of walker-collision; inlined here: asm:Walker_FaceUnblockedDir_Return */
    return Link_EndMoveAndAnimate(caller_x);    /* falls in */
}

/* Mode 5 on a grid point, asm:Link_EndMoveAndAnimate@CheckLadderRoom: lays the ladder down when every
 * condition holds. It is tested every frame Link stands on a grid point. */
static void CheckLadderRoom(void)
{
    /* Every dungeon room allows the ladder; in the OW only the rooms of Ladder_RoomIdsOW. */
    if (CurLevel == Level_Overworld) {
        int i = LadderRoomsOW - 1;
        while (i >= 0 && Ladder_RoomIdsOW[i] != RoomId)
            i--;
        if (i < 0)
            return;
    }

    /* Not in a doorway; Link owns the ladder, is not halted, and has not laid it already. */
    if (DoorwayDir != Dir_None || !InvLadder)
        return;
    if ((ObjState[Link_Id] & LinkState_HaltMask) == LinkState_Halted || LadderSlot != 0)
        return;

    /* The tile ahead in his facing direction must be water. The probe leaves ProbeDir and Link's
     * ObjCollidedTile behind. */
    ProbeDir = ObjDir[Link_Id];
    u8 tile = Tile_GetAheadOfObj(Link_Id);
    bool water = CurLevel != Level_Overworld ? tile == WaterTileUW
                                             : tile >= FirstWaterTileOW && tile <= LastWaterTileOW;
    if (!water)
        return;

    /* A free monster slot, and Link pushing the way he faces (ObjInputDir as Link_HandleInput left it). */
    u8 type_seen, free_slot;
    if (!Obj_FindEmptyMonsterSlot(&type_seen, &free_slot))
        return;
    u8 dir = ObjInputDir[Link_Id];
    if (dir == Dir_None || dir != ObjDir[Link_Id])
        return;

    /* The ladder: in that slot, facing as Link does, one cell ahead of him. */
    u8 ladder_index = EmptyMonsterSlot;
    LadderSlot = ladder_index;
    ObjDir[ladder_index] = dir;
    u8 dir_index;
    Dir_GetOpposite(dir, &dir_index);
    ObjX[ladder_index] = ObjX[Link_Id] + Ladder_LinkOffsetsX[dir_index];
    ObjY[ladder_index] = ObjY[Link_Id] + Ladder_LinkOffsetsY[dir_index];
    ObjType[ladder_index] = Ladder;
    ObjInvincibilityTimer[ladder_index] = Shove_Reset(ladder_index);   /* no knockback; it returns 0 */
    ObjState[ladder_index] = LadderState_Laid;
}

/* ------------------------------------------------------------------------------------------------
 * Link_EndMoveAndAnimate  bank 7 $F23C                                         asm:Link_EndMoveAndAnimate
 * Link's end-of-frame step: resets a finished grid step, lays the ladder, checks warps, draws him.
 *
 * Steps: (1) nothing at all while a whirlwind carries Link; (2) in modes 5 and 7 up, a grid offset that is
 * a nonzero multiple of 8 (the limits +8 and -8 where Obj_MoveByQSpeed stopped him) becomes 0, and in
 * mode 5 UndergroundExitType is cleared with it: after coming out of a cave, cellar or level Link walks one
 * whole step before warps work again; (3) mode 5 on a grid point: the ladder; (4) mode 5: the warps;
 * (5) animate and draw Link; (6) patch the shield tile. An offset that passed through 0 during the move is
 * left as it is. Returns X: the caller's X while a whirlwind carries Link, else Link_Id, the offset in
 * LinkSprites of the tile the shield code looked at, or what Anim_DrawObjectWithAnim left.
 */
u8 Link_EndMoveAndAnimate(u8 caller_x /*X*/)  /* returns X */
{
    if (WhirlwindTeleportingState != 0)
        return caller_x;  /* a branch to an RTS of walker-collision; inlined here: asm:Walker_FaceUnblockedDir_Return */

    /* Modes 0-4 and 6 leave the grid offset alone (modes 4 and 6 walk Link until it reaches 0 or a limit). */
    if (GameMode != Mode_LeaveRoom && GameMode >= Mode_Play) {
        u8 offset = ObjGridOffset[Link_Id];
        if (offset != 0 && (offset & LinkGridStepMask) == 0) {
            /* A finished step: Link is on the next grid point. */
            ObjGridOffset[Link_Id] = 0;
            offset = 0;
            if (GameMode == Mode_Play)
                UndergroundExitType = 0;
        }
        if (offset == 0 && GameMode == Mode_Play)
            CheckLadderRoom();
    }

    /* Mode 5: stairs, a cave or a level entrance under Link. His ObjCollidedTile is kept across it
     * (Warp_CheckUnderLink does its own tile lookup). */
    if (GameMode == Mode_Play) {
        u8 collided_tile = ObjCollidedTile[Link_Id];
        Warp_CheckUnderLink(Link_Id);
        ObjCollidedTile[Link_Id] = collided_tile;
    }

    /* The frame: 0, 1 sideways, 2 down, 3 up; 4-7 the same in the item-use pose ($31 walks again). */
    u8 frame = Link_AnimateWalking(Link_Id);
    if (GameMode == Mode_Cellar || CurLevel == Level_Overworld)
        LinkSpriteY += LinkDrawDrop;
    u8 use = ObjState[Link_Id] & LinkState_UseMask;
    if (use == LinkState_UsingItem || use == LinkState_UsingItem2)
        frame += ItemUseFrames;
    u8 x_left, unused_y;
    Anim_DrawObjectWithAnim(frame, Link_Id, Anim_Link, &x_left, &unused_y);  /* sprite records $12 and $13 */

    /* The shield. Without the magic shield: only facing down, and only on the walk tiles. With it: the
     * half that carries it (the right one facing right), if its tile is in Link_ShieldHalfTiles (not
     * facing up, not the item-use frames). */
    u8 tile_at, original;
    if (!InvMagicShield) {
        if (ObjDir[Link_Id] != Dir_Down)
            return x_left;
        tile_at = LeftHalfTile;
        original = LinkSprites[tile_at];
        if (original > LastFacingDownTile)
            return tile_at;
        LinkSprites[tile_at] = original + ShieldTileOffset;
    } else {
        tile_at = (ObjDir[Link_Id] & Dir_Right) ? RightHalfTile : LeftHalfTile;
        original = LinkSprites[tile_at];
        for (int i = ShieldHalfTiles - 1; i >= 0; i--) {
            if (original == Link_ShieldHalfTiles[i]) {
                LinkSprites[tile_at] = Link_MagicShieldHalfTiles[i];
                break;
            }
        }
    }

    /* The flipped facing-down frame: the shield tile is drawn unflipped. */
    if (original == FlippedDownTile)
        LinkSprites[tile_at + 1] &= (u8)~SpriteAttr_FlipAndPriority;
    return tile_at;
}

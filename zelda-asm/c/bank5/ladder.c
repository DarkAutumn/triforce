/* bank5/ladder.c: asm/bank5/ladder.asm as pseudo-C.
 *
 * The laid-down ladder: each frame it is put away, or it is drawn and decides Link's moving direction on
 * it. LadderSlot = its object slot (0: no ladder out). Its ObjState: 1 laid down, Link not on it yet; 2 Link
 * is or has been on it. It has no timer: it stays while Link keeps to its line within $10 pixels.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define Distance        Tmp[0x00]   /* Link's distance from the ladder along its axis */
#define MovingDir       Tmp[0x0F]   /* Link's moving direction, after the tile collision test */

/* Ladder states (ObjState). */
#define LadderState_Gone     0
#define LadderState_LaidDown 1
#define LadderState_Used     2

#define LadderReach          0x10   /* the ladder's length: Link farther than this is off it */
#define LinkFeetOffsetY      3      /* Link's Y + 3 is on the line of a horizontal ladder */
#define TileAboveOffsetY     8      /* case E looks at the tile 8 pixels higher */
#define Ladder_ItemSlot      0x0C   /* drawn with item slot $0C's sprites */
#define Ladder_SpriteAttrs   0      /* palette attribute 0 */
#define SignBit              0x80   /* the N flag of the subtraction: the offset is negative */

#define Dir_Vertical    (Dir_Down | Dir_Up)

/* ------------------------------------------------------------------------------------------------
 * Ladder_CheckAndDraw  bank 5 $8F7B                                           asm:Ladder_CheckAndDraw
 * Maintains the laid-down ladder: puts it away, or draws it and decides Link's moving direction on it.
 *
 * Distance = |Link's Y + 3 - ladder's Y| for a ladder laid up or down, |Link's X - ladder's X| for one
 * laid sideways. Put away: state 0; Link off its line; farther than $10; exactly $10 and facing another
 * way, or in state 2 (he crossed and stepped off). On it with a direction held Link may move:
 * A. in his facing, when it is the ladder's and the distance is not 0;
 * B. in the ladder's direction, when that is his moving direction;
 * C. back the way he came (his facing is the ladder's opposite);
 * E. on a ladder laid upward with exactly Up held: on if the tile 8 pixels higher is walkable;
 * D. else not at all (MovingDir = 0).
 * Hands back X = Link_Id; quirk kept: in the frame the ladder is put away, X = the ladder's slot and
 * MovingDir is left alone, so Walker_Move's last step moves the freed slot and Link stands still.
 */
u8 Ladder_CheckAndDraw(void)  /* returns X */
{
    u8 ladder_index = LadderSlot;
    if (ladder_index == 0)
        return ladder_index;

    bool put_away = ObjState[ladder_index] == LadderState_Gone;
    if (!put_away) {
        u8 offset;
        if (ObjDir[ladder_index] & Dir_Vertical) {
            put_away = ObjX[Link_Id] != ObjX[ladder_index];
            offset = (u8)(ObjY[Link_Id] + LinkFeetOffsetY - ObjY[ladder_index]);
        } else {
            put_away = (u8)(ObjY[Link_Id] + LinkFeetOffsetY) != ObjY[ladder_index];
            offset = (u8)(ObjX[Link_Id] - ObjX[ladder_index]);
        }
        if (!put_away) {
            Distance = Math_Abs(offset, offset & SignBit);
            if (Distance < LadderReach)
                ObjState[ladder_index] = LadderState_Used;
            else
                put_away = Distance != LadderReach || ObjDir[Link_Id] != ObjDir[ladder_index]
                           || ObjState[ladder_index] != LadderState_LaidDown;
        }
    }
    if (put_away) {
        LadderSlot = 0;
        Obj_DestroyMonster(ladder_index);
        return ladder_index;
    }

    /* The moving direction to set. After case E the tests run again with Link's slot in place of the
     * ladder's (asm: the loop back to @HandleInput with X = 0): case A then passes his facing on, case B
     * Up only if he faces up, and else the move ends up 0. */
    u8 slot = ladder_index;
    u8 dir;
    for (;;) {
        if (ObjInputDir[Link_Id] == Dir_None) {
            dir = Dir_None;
            break;
        }
        dir = ObjDir[Link_Id];
        if (Distance != 0 && dir == ObjDir[slot])
            break;                                      /* A */
        dir = ObjDir[slot];
        if (dir == MovingDir)
            break;                                      /* B */
        u8 dir_index;
        dir = Dir_GetOpposite(dir, &dir_index);
        if (dir == ObjDir[Link_Id])
            break;                                      /* C */
        if (dir != Dir_Down || ObjInputDir[Link_Id] != Dir_Up) {
            dir = Dir_None;                             /* D */
            break;
        }
        /* E: the ladder is laid upward and Up is held. The tile test found the water under Link's top
         * half; Link stands on the ladder, so test the tile above that one. */
        slot = Ladder_SetMovingDirAndSelectLink(ObjInputDir[Link_Id]);
        u8 link_y = ObjY[Link_Id];
        ObjY[Link_Id] = link_y - TileAboveOffsetY;
        Tile_GetAheadOfObj(slot);
        ObjY[Link_Id] = link_y;
        if (ObjCollidedTile[Link_Id] >= RoomFirstUnwalkableTile) {
            dir = Dir_None;                             /* D */
            break;
        }
    }

    Anim_FetchObjPosForSpriteDescriptor(LadderSlot);
    Anim_WriteStaticItemSpritesWithAttributes(Ladder_SpriteAttrs, LadderSlot, Ladder_ItemSlot);
    return Ladder_SetMovingDirAndSelectLink(dir);       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Ladder_SetMovingDirAndSelectLink  bank 5 $901F                 asm:Ladder_SetMovingDirAndSelectLink
 * Stores A as the moving direction and selects Link's object slot.
 */
u8 Ladder_SetMovingDirAndSelectLink(u8 direction /*A*/)  /* returns X */
{
    MovingDir = direction;
    return Link_Id;
}

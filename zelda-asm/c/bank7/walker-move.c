/* bank7/walker-move.c: src/bank7/walker-move.asm as pseudo-C.
 *
 * The per-frame move of a grid walker (Link and walking monsters): choose the moving direction, apply every
 * blocker (knockback, item use, tile objects, persons, room bounds, doorways, tiles, ladder), then move by
 * the q-speed. Every test runs before the pixels are added, on the position the previous frame left.
 *
 * Grid alignment in one paragraph: ObjGridOffset[x] counts the pixels moved since the last grid point (+1
 * right or down, -1 left or up). The q-speed steps (Obj_AddQSpeedToPosFrac / Obj_SubQSpeedFromPosFrac) move
 * no pixel while the offset sits at +limit or -limit (8 for Link, $10 for the others), so a walker stops
 * exactly one cell from the grid point it left; its own code then sets the offset back to 0. The tile and
 * screen edge tests (Walker_CheckTileCollision) only run on a frame that starts with offset 0.
 */
#include "../zelda.h"

/* [0F]: the moving direction of this frame. Every blocker below may zero it; the callees read it. */
#define MovingDir Tmp[0x0F]

/* ------------------------------------------------------------------------------------------------
 * Walker_Move  bank 7 $EFD0                                                         asm:Walker_Move
 * Moves Link or a walking monster for one frame: picks the direction, applies every blocker, moves.
 *
 * x = object slot (0 = Link); ObjInputDir[x] = wanted direction bits; ObjDir[x] = facing.
 * Leaves [0F] = the moving direction and [0E] = scratch of the doorway and tile tests.
 * Quirk kept: on the frame Ladder_CheckAndDraw puts the ladder away it hands back the ladder's slot,
 * and the final move runs on that freed slot instead of Link's (Link does not move that frame).
 */
void Walker_Move(u8 x)
{
    u8 dir;

    /* A knocked-back object is moved by Shove_Update instead; nothing below runs. */
    if (ObjShoveDir[x] != 0) {
        Shove_Update(x);
        return;
    }

    /* Choose the moving direction.
     * - Link between grid points: 0 when no direction is held, else ObjDir whichever directions are
     *   held: he can stop between grid points but moves only along the line he is on.
     * - Link on a grid point, and monsters: the lowest set bit of ObjInputDir (right, left, down, up).
     * - A monster does not move at all while the clock is held or it is stunned. */
    if (x == 0 && ObjGridOffset[0] != 0 && ObjInputDir[0] == 0) {
        dir = 0;
    } else if (x == 0 && ObjGridOffset[0] != 0 && ObjDir[0] != 0) {
        dir = ObjDir[0];    /* (with ObjDir = 0 the asm falls through to the rule below) */
    } else {
        if (x != 0 && (InvClock | ObjStunTimer[x]) != 0)
            return;          /* a branch to an RTS of flute.asm; inlined here: asm:Flute_Wield_Return */
        if (ObjInputDir[x] == 0) {
            dir = 0;
        } else {
            u8 index;
            Dir_GetOpposite(ObjInputDir[x], &index);
            dir = Dir_ReverseIndexToDir[index];      /* the single lowest direction bit */
        }
    }
    MovingDir = dir & 0x0F;
    Tmp[0x0E] = 0;   /* Doorway_CheckLink sets it for Link in a dungeon: doorway index, or $FF = door blocks. */

    /* Link's move is zeroed while the sword or an item is in use (states $1x and $2x; $31 does not block).
     * Doorway_CheckLink and Ladder_CheckAndDraw below can set a direction again. */
    if (x == 0 && ((ObjState[0] & 0xF0) == 0x10 || (ObjState[0] & 0xF0) == 0x20))
        MovingDir = 0;

    /* Room bounds hold every monster, but Link only in a dungeon room outside doorways: not in the OW, its
     * caves or a cellar. In the OW only tiles and the screen edge stop him. */
    bool held_in_room = true;
    if (x == 0) {
        /* A push block, rock, gravestone or armos sliding within $10 pixels stops him. */
        Link_CheckSlidingTileObjBlocking();

        /* Slot 1 holds the Grumble Goriya ($36) or a dungeon person ($4B-$52): no moving up above Y $8E. */
        if (ObjType[1] == 0x36 || (ObjType[1] >= 0x4B && ObjType[1] < 0x53))
            Person_BlockLinkMovingUp();

        held_in_room = false;
        if (DoorwayDir == 0) {
            /* Cellar (9), cave ($B), shortcut cave ($C): exits, the cave's person line, the stairs. */
            if (GameMode == 0x09 || GameMode == 0x0B || GameMode == 0x0C)
                Warp_CheckSubroomExit();
            held_in_room = GameMode != 0x09 && CurLevel != 0 && DoorwayDir == 0;
        }
    }
    if (held_in_room)
        Room_BoundDir(x);    /* zeroes [0F] when it points across a bound the object is at or beyond */

    /* Link in a dungeon (not a cellar): the doorway he is in or at; its door may let him through. */
    if (x == 0 && CurLevel != 0 && GameMode != 0x09) {
        Doorway_CheckLink();
    }

    /* On a grid point: the tile ahead. A monster picks another direction when blocked; for Link this
     * holds the screen edge test, which may start a room change. */
    Walker_CheckTileCollision(x);

    /* Link: the ladder may change [0F]; see the quirk above for the slot it hands back. */
    if (x == 0)
        x = Ladder_CheckAndDraw();

    Obj_MoveByQSpeed(x);     /* falls in: the asm runs straight on into it */
}

/* One sub-step, asm:Obj_MoveByQSpeed@ApplyQSpeedToPosition: one axis, one pixel at most.
 * The first set bit of [0F] wins in the order right, left, down; with none of those three it is up. */
static void ApplyQSpeedToPosition(u8 x)
{
    if (MovingDir & 0x01)
        ObjX[x] += Obj_AddQSpeedToPosFrac(x);        /* right: +1 on a carry out of the fraction */
    else if (MovingDir & 0x02)
        ObjX[x] -= !Obj_SubQSpeedFromPosFrac(x);     /* left: -1 on a borrow */
    else if (MovingDir & 0x04)
        ObjY[x] += Obj_AddQSpeedToPosFrac(x);        /* down */
    else
        ObjY[x] -= !Obj_SubQSpeedFromPosFrac(x);     /* up */
}

/* ------------------------------------------------------------------------------------------------
 * Obj_MoveByQSpeed  bank 7 $F08D                                               asm:Obj_MoveByQSpeed
 * Moves an object along one axis by its q-speed: 4 sub-steps per call, 1 pixel per fraction carry.
 *
 * x = object slot; [0F] = direction bits (0 = do not move); ObjQSpeedFrac[x] = q-speed.
 * Pixels per frame = q-speed / 64, at most 4: Link's $60 gives 1, 2, 1, 2 ... pixels per frame.
 * Coordinates are 8 bits and wrap ($00 - 1 = $FF).
 */
void Obj_MoveByQSpeed(u8 x)
{
    /* The grid cell is 8 pixels for Link, $10 for every other slot: the offset limits the steps obey. */
    PositiveGridCellSize = (x == 0) ? 0x08 : 0x10;
    NegativeGridCellSize = (x == 0) ? 0xF8 : 0xF0;    /* -8, -$10 */

    if (MovingDir == 0)
        return;              /* no movement; fraction and grid offset untouched */

    /* ObjQSpeedFrac is a quarter of the per-frame speed: apply it 4 times. */
    for (int i = 0; i < 4; i++)
        ApplyQSpeedToPosition(x);
}

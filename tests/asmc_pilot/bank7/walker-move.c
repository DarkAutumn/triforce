/* bank7/walker-move.c: asm/bank7/walker-move.asm as pseudo-C.
 *
 * The per-frame move of a grid walker (Link and walking monsters): choose the moving direction, apply every
 * blocker (knockback, item use, tile objects, persons, room bounds, doorways, tiles, ladder), then move by
 * the q-speed. Every test runs before the pixels are added, on the position the previous frame left.
 *
 * Grid alignment in one paragraph: ObjGridOffset[i] counts the pixels moved since the last grid point (+1
 * right or down, -1 left or up). The q-speed steps (Obj_AddQSpeedToPosFrac / Obj_SubQSpeedFromPosFrac) move
 * no pixel while the offset sits at +limit or -limit (LinkGridCell for Link, WalkerGridCell for the others),
 * so a walker stops exactly one cell from the grid point it left; its own code then sets the offset back
 * to 0. The tile and screen edge tests (Walker_CheckTileCollision) only run on a frame that starts with
 * offset 0.
 */
#include "../zelda.h"

/* Scratch bytes this file passes to its callees. */
#define MovingDir      Tmp[0x0F]    /* the direction of this frame's move; every blocker below may zero it */
#define DoorwayResult  Tmp[0x0E]    /* Doorway_CheckLink's answer: doorway index, or $FF = its door blocks */

#define LinkGridCell    0x08        /* Link's grid: 8 pixels */
#define WalkerGridCell  0x10        /* every other walker's grid: $10 pixels */
#define QSpeedSubSteps  4           /* ObjQSpeedFrac is a quarter of the speed per frame */

/* ------------------------------------------------------------------------------------------------
 * Walker_Move  bank 7 $EFD0                                                         asm:Walker_Move
 * Moves Link or a walking monster for one frame: picks the direction, applies every blocker, moves.
 *
 * walker_index = object slot (Link_Id = Link); ObjInputDir[] = wanted direction bits; ObjDir[] = facing.
 * Leaves MovingDir and DoorwayResult behind.
 * Quirk kept: on the frame Ladder_CheckAndDraw puts the ladder away it hands back the ladder's slot,
 * and the final move runs on that freed slot instead of Link's (Link does not move that frame). The slot
 * is returned (X) and the caller goes on with it.
 */
u8 Walker_Move(u8 walker_index /*X*/)  /* returns X */
{
    bool is_link = walker_index == Link_Id;
    u8 dir;

    /* A knocked-back object is moved by Shove_Update instead; nothing below runs. */
    if (ObjShoveDir[walker_index] != Dir_None) {
        Shove_Update(walker_index);
        return walker_index;
    }

    /* Choose the moving direction.
     * - Link between grid points: none when no direction is held, else ObjDir whichever directions are
     *   held: he can stop between grid points but moves only along the line he is on.
     * - Link on a grid point, and monsters: the lowest set bit of ObjInputDir (right, left, down, up).
     * - A monster does not move at all while the clock is held or it is stunned. */
    bool link_between_grid_points = is_link && ObjGridOffset[Link_Id] != 0;
    if (link_between_grid_points && ObjInputDir[Link_Id] == Dir_None) {
        dir = Dir_None;
    } else if (link_between_grid_points && ObjDir[Link_Id] != Dir_None) {
        dir = ObjDir[Link_Id];    /* (with no ObjDir the asm falls through to the rule below) */
    } else {
        bool frozen = InvClock != 0 || ObjStunTimer[walker_index] != 0;
        if (!is_link && frozen)
            return walker_index;  /* a branch to an RTS of flute.asm; inlined here: asm:Flute_Wield_Return */
        if (ObjInputDir[walker_index] == Dir_None) {
            dir = Dir_None;
        } else {
            u8 dir_index;
            Dir_GetOpposite(ObjInputDir[walker_index], &dir_index);
            dir = Dir_ReverseIndexToDir[dir_index];      /* the single lowest direction bit */
        }
    }
    MovingDir = dir & Dir_Mask;
    DoorwayResult = 0;              /* only Doorway_CheckLink, for Link in a dungeon, sets it */

    /* Link's move is zeroed while the sword or an item is in use ($1x and $2x; the last step $31 does not
     * block). Doorway_CheckLink and Ladder_CheckAndDraw below can set a direction again. */
    u8 link_step = ObjState[Link_Id] & LinkState_StepMask;
    if (is_link && (link_step == LinkState_UsingItem || link_step == LinkState_UsingItem2))
        MovingDir = Dir_None;

    /* Room bounds hold every monster, but Link only in a dungeon room outside doorways: not in the OW, its
     * caves or a cellar. In the OW only tiles and the screen edge stop him. */
    bool held_in_room = true;
    if (is_link) {
        /* A push block, rock, gravestone or armos sliding within $10 pixels stops him. */
        Link_CheckSlidingTileObjBlocking();

        /* The person's slot holds the Grumble Goriya or a dungeon person: no moving up above their line. */
        u8 person = ObjType[Person_Id];
        if (person == GrumbleGoriya || (person >= FirstDungeonPerson && person <= LastDungeonPerson))
            Person_BlockLinkMovingUp();

        held_in_room = false;
        if (DoorwayDir == Dir_None) {
            /* Exits of a cellar or cave, the cave's person line, the shortcut stairs. */
            if (GameMode == Mode_Cellar || GameMode == Mode_Cave || GameMode == Mode_ShortcutStairs)
                Warp_CheckSubroomExit();
            held_in_room = GameMode != Mode_Cellar && CurLevel != Level_Overworld && DoorwayDir == Dir_None;
        }
    }
    if (held_in_room)
        Room_BoundDir(walker_index);    /* zeroes MovingDir when it points across a bound already reached */

    /* Link in a dungeon (not a cellar): the doorway he is in or at; its door may let him through. */
    if (is_link && CurLevel != Level_Overworld && GameMode != Mode_Cellar)
        Doorway_CheckLink();

    /* On a grid point: the tile ahead. A monster picks another direction when blocked; for Link this
     * holds the screen edge test, which may start a room change. */
    Walker_CheckTileCollision(walker_index);

    /* Link: the ladder may change MovingDir; see the quirk above for the slot it hands back. */
    if (is_link)
        walker_index = Ladder_CheckAndDraw();

    Obj_MoveByQSpeed(walker_index);     /* falls in: the asm runs straight on into it */
    return walker_index;
}

/* One sub-step, asm:Obj_MoveByQSpeed@ApplyQSpeedToPosition: one axis, one pixel at most.
 * The first set bit of MovingDir wins in the order right, left, down; with none of those three it is up. */
static void ApplyQSpeedToPosition(u8 obj_index)
{
    if (MovingDir & Dir_Right) {
        bool carry = Obj_AddQSpeedToPosFrac(obj_index);     /* a carry out of the fraction: one pixel */
        ObjX[obj_index] += carry;
    } else if (MovingDir & Dir_Left) {
        bool borrow = !Obj_SubQSpeedFromPosFrac(obj_index); /* a borrow: one pixel */
        ObjX[obj_index] -= borrow;
    } else if (MovingDir & Dir_Down) {
        bool carry = Obj_AddQSpeedToPosFrac(obj_index);
        ObjY[obj_index] += carry;
    } else {
        bool borrow = !Obj_SubQSpeedFromPosFrac(obj_index);
        ObjY[obj_index] -= borrow;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Obj_MoveByQSpeed  bank 7 $F08D                                               asm:Obj_MoveByQSpeed
 * Moves an object along one axis by its q-speed: 4 sub-steps per call, 1 pixel per fraction carry.
 *
 * obj_index = object slot; MovingDir = direction bits (none = do not move); ObjQSpeedFrac[] = q-speed.
 * Pixels per frame = q-speed / 64, at most 4: Link's $60 gives 1, 2, 1, 2 ... pixels per frame.
 * Coordinates are 8 bits and wrap ($00 - 1 = $FF).
 */
void Obj_MoveByQSpeed(u8 obj_index /*X*/)
{
    /* The grid cell sets the offset limits the steps obey: +cell and -cell. */
    u8 cell = (obj_index == Link_Id) ? LinkGridCell : WalkerGridCell;
    PositiveGridCellSize = cell;
    NegativeGridCellSize = (u8)-cell;

    if (MovingDir == Dir_None)
        return;              /* no movement; fraction and grid offset untouched */

    for (int step = 0; step < QSpeedSubSteps; step++)
        ApplyQSpeedToPosition(obj_index);
}

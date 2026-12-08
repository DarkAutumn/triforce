/* bank5/link-handle-input.c: src/bank5/link-handle-input.asm as pseudo-C.
 *
 * Link's input in play mode: the A (sword) and B (item) presses, then the rules that turn the held
 * directions into his facing (ObjDir) and moving direction (ObjInputDir), and his walking speed.
 *
 * Link's grid is 8 pixels. At a grid point (ObjGridOffset = 0) one held direction always becomes his
 * direction, walkable or not; with two held, the walkable one wins, and with both walkable the OW takes
 * the vertical one while a dungeon alternates (turn once, then go straight). Between grid points he can
 * only go on or back, or, near the start of a step, reverse (and the offset is rewritten for the reversed
 * heading). Quirk kept: reversing and then turning back leaves the offset counting toward 0 with the wrong
 * sign; a 2-pixel frame can step it over 0, and Link crosses that grid point with no frame at offset 0.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define Speed           Tmp[0x00]   /* Link_InitSpeed: the q-speed chosen */
#define ReversedDir     Tmp[0x01]   /* between grid points: the opposite of the facing */
#define NegatedOffset   Tmp[0x01]   /*   then the grid offset negated */
#define HeldCount       Tmp[0x0B]   /* at a grid point: the number of held directions */
#define WalkableCount   Tmp[0x0C]   /*   how many of them are walkable */
#define AxisBits        Tmp[0x0C]   /*   then the held bits on the facing's axis */
#define WalkableDir     Tmp[0x0D]   /*   the last walkable held direction found */
#define HeldDir         Tmp[0x0F]   /*   the last held direction found (also Tile_GetAheadOfObj's direction) */

#define Dir_Horizontal  (Dir_Right | Dir_Left)
#define Dir_Vertical    (Dir_Down | Dir_Up)
#define Dir_Backward    (Dir_Left | Dir_Up)     /* the headings that count the grid offset down */

#define LinkGridCell    0x08        /* Link's grid: 8 pixels */
#define HalfLinkGridCell 0x04       /* a reversal needs Link less than this from the grid point he left */
#define SignBit         0x80        /* a negative grid offset */

/* Link's walking speed. */
#define LinkWalkQSpeed  0x60        /* 1.5 pixels per frame: 1, 2, 1, 2 ... */
#define LinkSlowQSpeed  0x30        /* 0.75: on the stairs drawn on the OW mountain sides */
#define MountainStairsTile1 0x74
#define MountainStairsTile2 0x75

/* Dungeon positions with their own rules for diagonal input. */
#define SideDoorColumnLeftX   0x20  /* the leftmost and rightmost X the room bounds allow outside a */
#define SideDoorColumnRightX  0xD0  /*   doorway: the columns in front of the left and right doors */
#define AboveSideDoorRowY     0x85  /* 8 pixels above the side doors' row ($8D) */
#define TopDoorColumnX        0x78  /* the X the up and down doors require */
#define TopFloorRowY          0x5D  /* the top floor row */

/* ------------------------------------------------------------------------------------------------
 * Link_HandleInput  bank 5 $B29A                                                 asm:Link_HandleInput
 * Handles Link's A and B presses, then turns the held directions into his facing and moving direction.
 *
 * ObjInputDir[Link_Id] = the held direction bits. The buttons count only in state 0 and on the frame they
 * go down (Link_FilterInput may clear them near the room border); A swings the sword unless a Bubble has
 * blocked it. While Link is shoved the directions are not looked at. Hands back X = Link_Id.
 */
u8 Link_HandleInput(void)  /* returns X */
{
    if (ObjState[Link_Id] == 0) {
        Link_FilterInput();
        bool sword_blocked = (SwordBlockedLongTimer | IsSwordBlocked) != 0;
        if (!sword_blocked && (ButtonsPressed[Controller_1] & Button_A))
            Sword_Wield();
        if (ButtonsPressed[Controller_1] & Button_B)
            Link_WieldItem();
    }

    if (ObjShoveDir[Link_Id] != Dir_None)
        return Link_Id;      /* knockback decides the movement */

    if (CurLevel != Level_Overworld)
        Link_ModifyDirInDoorway();

    u8 grid_offset = ObjGridOffset[Link_Id];
    if (grid_offset == 0)
        return Link_ModifyDirAtGridPoint(grid_offset, Link_Id);
    Link_ModifyDirOnGridLine();
    return Link_Id;
}

/* ------------------------------------------------------------------------------------------------
 * Link_ModifyDirAtGridPoint  bank 5 $B2CF                               asm:Link_ModifyDirAtGridPoint
 * Grid-point rules: picks Link's direction from the held directions and which of them are walkable.
 *
 * zero = the grid offset (0), which clears the counts and Link_GoStraight; link_index = Link_Id, the
 * object Tile_GetAheadOfObj looks ahead of. Directions are tried right, left, down, up, so with a
 * horizontal and a vertical one held the "last found" is the vertical one. Walkable = the tile ahead is
 * below RoomFirstUnwalkableTile (doors, bounds and tile objects are not considered here).
 */
u8 Link_ModifyDirAtGridPoint(u8 zero /*A*/, u8 link_index /*X*/)  /* returns X */
{
    HeldCount = zero;
    WalkableCount = zero;
    Link_GoStraight = zero;     /* set again below for diagonal input */

    for (int index = DirIndex_Right; index >= DirIndex_Up; index--) {
        u8 dir = ObjInputDir[Link_Id] & Dir_ReverseIndexToDir[index];
        if (dir == Dir_None)
            continue;
        HeldDir = dir;
        HeldCount++;
        if (Tile_GetAheadOfObj(link_index) < RoomFirstUnwalkableTile) {
            WalkableDir = HeldDir;
            WalkableCount++;
        }
    }

    if (HeldCount == 0)
        return link_index;  /* nothing held: ObjDir, ObjInputDir (0) and the speed stay */
    return Link_ModifyDirAtGridPoint_HaveInput(link_index, HeldCount);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_HandleInput_Return  bank 5 $B2FC                                   asm:Link_HandleInput_Return
 * Shared return of Link_HandleInput and Link_ModifyDirAtGridPoint.
 */
void Link_HandleInput_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Link_ModifyDirAtGridPoint_HaveInput  bank 5 $B2FD           asm:Link_ModifyDirAtGridPoint_HaveInput
 * Grid-point rules, second part: at least one direction is held; Y = their count, X = 0.
 *
 * One held: it becomes ObjDir and ObjInputDir. Several, none walkable: ObjInputDir = 0. Several, one
 * walkable, or the OW: the last walkable found (the vertical one), and Link goes straight to the next grid
 * point. A dungeon with both walkable alternates with Link_GoStraightWhenDiagInput: clear, he turns to
 * the held direction perpendicular to his facing and sets it; set, he keeps his facing. Two places
 * differ: on the columns in front of the side doors he always turns (but keeps facing down 8 pixels above
 * the door row), so diagonal input never goes straight past a side door; at the top door's floor spot
 * facing sideways he turns even with the flag set.
 * Quirk kept: there, with the flag set and ObjDir = 0, the asm loops forever (@SetLinkDirToObjDir and
 * @CheckGoStraightFlag branch to each other); Link always has a facing.
 */
u8 Link_ModifyDirAtGridPoint_HaveInput(u8 link_index /*X*/, u8 held_count /*Y*/)  /* returns X */
{
    u8 dir = HeldDir;
    u8 go_straight_when_diag = link_index;      /* X, the flag's new value: 0 here */

    if (held_count != 1) {
        if (WalkableCount == 0) {
            Link_SetInputDir(Dir_None);
            return link_index;
        }
        Link_GoStraight++;
        go_straight_when_diag = 0;
        dir = WalkableDir;

        if (WalkableCount != 1 && CurLevel != Level_Overworld) {
            /* A dungeon, both walkable. */
            u8 link_x = ObjX[Link_Id], link_y = ObjY[Link_Id];
            bool turn;
            if (link_x == SideDoorColumnLeftX || link_x == SideDoorColumnRightX) {
                turn = !(link_y == AboveSideDoorRowY && (ObjDir[Link_Id] & Dir_Down));
            } else {
                go_straight_when_diag = Link_GoStraightWhenDiagInput;
                bool at_top_door = link_x == TopDoorColumnX && link_y == TopFloorRowY;
                turn = go_straight_when_diag == 0 || (at_top_door && (ObjDir[Link_Id] & Dir_Horizontal));
            }

            if (turn) {
                /* The held direction perpendicular to ObjDir: the input less the bits on its axis. */
                go_straight_when_diag++;
                u8 facing_index;
                Dir_GetOpposite(ObjDir[Link_Id], &facing_index);
                AxisBits = ObjInputDir[Link_Id] & Dir_AxisMasks[facing_index];
                dir = ObjInputDir[Link_Id] ^ AxisBits;
            } else {
                dir = ObjDir[Link_Id];
            }
        }
    }

    Link_GoStraightWhenDiagInput = go_straight_when_diag;
    Link_SetDirAndInputDir(dir);
    Link_InitSpeed();       /* falls in */
    return Link_Id;
}

/* ------------------------------------------------------------------------------------------------
 * Link_InitSpeed  bank 5 $B366                                                     asm:Link_InitSpeed
 * Sets Link's walking q-speed: $60 (1.5 pixels per frame), or $30 (0.75) on OW tiles $74 and $75.
 *
 * ObjCollidedTile = the tile of Link's last lookup: from the grid-point rules, the tile ahead in the last
 * held direction tried, which need not be the one chosen. The position fraction restarts when the speed
 * becomes slow, not when it goes back to $60. Also called when Link enters a room.
 */
void Link_InitSpeed(void)
{
    Speed = LinkWalkQSpeed;
    if (CurLevel == Level_Overworld) {
        u8 tile = ObjCollidedTile[Link_Id];
        if (tile == MountainStairsTile1 || tile == MountainStairsTile2) {
            Speed = LinkSlowQSpeed;
            if (ObjQSpeedFrac[Link_Id] != LinkSlowQSpeed)
                ObjPosFrac[Link_Id] = 0;
        }
    }
    ObjQSpeedFrac[Link_Id] = Speed;
}

/* ------------------------------------------------------------------------------------------------
 * Link_ModifyDirOnGridLine  bank 5 $B38D                                 asm:Link_ModifyDirOnGridLine
 * Between-grid-points rules: Link may only continue, go back, or (near the start of a step) reverse.
 *
 * The input is first reduced to its lowest bit (right, left, down, up). Then:
 * 1. nothing held: Link stops here. 2. his facing: go on. 3. its opposite: ObjDir = ObjInputDir = it, the
 * grid offset unchanged (the quirk in the file's header). 4. perpendicular after diagonal input at the
 * grid point: go on. 5. perpendicular, 4 pixels or more from the grid point: nothing. 6. perpendicular,
 * nearer, and still heading away from the grid point he left: reverse, the offset rewritten for the new
 * heading (-3 -> +5, +3 -> -5). In 4 to 6 ObjInputDir keeps the held bits.
 */
void Link_ModifyDirOnGridLine(void)
{
    if (ObjInputDir[Link_Id] == Dir_None)
        return;     /* a branch to Link_InitSpeed's RTS */

    u8 input_index;
    Dir_GetOpposite(ObjInputDir[Link_Id], &input_index);
    u8 dir = Dir_ReverseIndexToDir[input_index];

    if (dir == ObjDir[Link_Id]) {
        Link_InitSpeed();
        return;
    }
    u8 both = dir | ObjDir[Link_Id];
    if (both == Dir_Horizontal || both == Dir_Vertical) {
        Link_SetDirAndInputDir(Dir_ReverseIndexToDir[input_index]);
        return;
    }

    /* Perpendicular. */
    if (Link_GoStraight != 0) {
        Link_InitSpeed();
        return;
    }
    u8 offset = ObjGridOffset[Link_Id];
    u8 distance = Math_Abs(offset, offset & SignBit);
    u8 facing_index;
    ReversedDir = Dir_GetOpposite(ObjDir[Link_Id], &facing_index);
    if (distance >= HalfLinkGridCell)
        return;

    bool heading_backward = ObjDir[Link_Id] & Dir_Backward;
    bool offset_negative = ObjGridOffset[Link_Id] & SignBit;
    if (heading_backward != offset_negative)
        return;     /* already heading back to the grid point he left */

    ObjDir[Link_Id] = ReversedDir;
    /* The same position seen from the other heading: 8 + n for a negative n, n - 8 for a positive one. */
    offset = ObjGridOffset[Link_Id];
    u8 base = (offset & SignBit) ? LinkGridCell : (u8)-LinkGridCell;
    NegatedOffset = Math_Negate(offset);
    ObjGridOffset[Link_Id] = base - NegatedOffset;
}

/* ------------------------------------------------------------------------------------------------
 * Link_SetDirAndInputDir  bank 5 $B3A9                                     asm:Link_SetDirAndInputDir
 * Sets Link's facing direction and input direction to A.
 */
void Link_SetDirAndInputDir(u8 direction /*A*/)
{
    ObjDir[Link_Id] = direction;
    Link_SetInputDir(direction);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_SetInputDir  bank 5 $B3AB                                                 asm:Link_SetInputDir
 * Sets Link's input direction to A and returns; cases 4-6 of Link_ModifyDirOnGridLine follow.
 */
void Link_SetInputDir(u8 direction /*A*/)
{
    ObjInputDir[Link_Id] = direction;
}

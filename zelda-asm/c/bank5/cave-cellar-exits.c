/* bank5/cave-cellar-exits.c: src/bank5/cave-cellar-exits.asm as pseudo-C.
 *
 * Leaving a cellar (up its stairs), a cave (off a screen edge) or the shortcut cave (down one of its three
 * stairs): picks the destination room and starts mode $A. Every exit clears Link's state, knockback,
 * invincibility and the moving direction (Mode_EndPrepareMode).
 */
#include "../zelda.h"

/* Scratch bytes. */
#define StairsNumber    Tmp[0x00]   /* shortcut cave: the stairs Link stands on, 1-3 */
#define MovingDir       Tmp[0x0F]   /* Link's moving direction */

/* Cellar: Link leaves at the top with Up held; the left and right halves lead to different rooms. */
#define CellarExitY         0x40    /* above this */
#define CellarMiddleX       0x80
/* LevelBlockAttrsC of a cellar: where Link comes out, X = high nibble * $10, Y = low nibble * $10 + $0D. */
#define ExitXMask           0xF0
#define ExitYShift          4
#define SquareRowY          0x0D

/* Shortcut cave: three stairs on one row. */
#define ShortcutStairsY     0x9D
#define ShortcutStairs1X    0x50
#define ShortcutStairs2X    0x80
#define ShortcutStairs3X    0xB0
#define ShortcutRoomMask    0x03    /* the four shortcut rooms are the array's first four entries */
#define NoRoomYet           0xFF    /* the search starts one before the first entry */

/* ------------------------------------------------------------------------------------------------
 * Warp_CheckSubroomExit  bank 5 $8ED7                                       asm:Warp_CheckSubroomExit
 * Tests whether Link is leaving the cellar or cave he is in, and starts mode $A if so.
 *
 * Cellar: Y < $40 with Up held; Link comes out at the spot attribute C gives, the same for both rooms.
 * Cave: Link cannot move up in the upper part (Person_BlockLinkMovingUp, with or without a person); a
 * screen edge leaves. Shortcut cave: on stairs n (grid offset 0, Y = $9D, X = $50, $80, $B0), the room n
 * entries after this one in LevelInfo_CellarRoomIdArray, within the first four.
 * Quirk kept: the shortcut cave's search of the room in LevelInfo_CellarRoomIdArray has no end; it relies
 * on the room being there.
 */
void Warp_CheckSubroomExit(void)
{
    u8 mode = GameMode;
    if (mode == Mode_Cellar) {
        if (ObjY[Link_Id] >= CellarExitY || (ObjInputDir[Link_Id] & Dir_Up) == 0)
            return;         /* a branch to an RTS of wield-items.asm; inlined here: asm:Potion_Wield_Return */

        /* The asm first searches the room in LevelInfo_CellarRoomIdArray, from the sixth entry down, with no
         * end test, and never uses the index it finds: the C leaves the search out. */
        u8 cellar_room_id = RoomId;

        if (ObjX[Link_Id] < CellarMiddleX)
            ModeALeaveCellar_GoFromCellar(LevelBlockAttrsA[cellar_room_id]);
        else
            ModeALeaveCellar_GoFromCellar(LevelBlockAttrsB[cellar_room_id]);
        u8 exit_spot = LevelBlockAttrsC[cellar_room_id];
        ObjX[Link_Id] = exit_spot & ExitXMask;
        ObjY[Link_Id] = (u8)(exit_spot << ExitYShift) | SquareRowY;
        return;
    }

    /* A cave or the shortcut cave. */
    Person_BlockLinkMovingUp();
    if (mode != Mode_ShortcutStairs) {
        Warp_CheckCaveEdgeExit();
        return;
    }
    if (ObjGridOffset[Link_Id] != 0)
        return;             /* a branch to Mode_EndPrepareMode_Return */
    if (ObjY[Link_Id] != ShortcutStairsY) {
        Warp_CheckCaveEdgeExit();
        return;
    }
    u8 link_x = ObjX[Link_Id];
    if (link_x == ShortcutStairs1X)
        StairsNumber = 1;
    else if (link_x == ShortcutStairs2X)
        StairsNumber = 2;
    else if (link_x == ShortcutStairs3X)
        StairsNumber = 3;
    else
        return;

    u8 index = NoRoomYet;
    do
        index++;
    while (RoomId != LevelInfo_CellarRoomIdArray[index]);
    u8 next_index = (index + StairsNumber) & ShortcutRoomMask;
    ModeALeaveCellar_GoFromCellar(LevelInfo_CellarRoomIdArray[next_index]);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * ModeALeaveCellar_GoFromCellar  bank 5 $8F58                       asm:ModeALeaveCellar_GoFromCellar
 * Makes room A the current room, marks it visited and starts mode $A (leave cellar or cave).
 */
void ModeALeaveCellar_GoFromCellar(u8 room_id /*A*/)
{
    RoomId = room_id;
    RoomFlags_MarkVisited();
    ModeALeaveCellar_GoFromCave();      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * ModeALeaveCellar_GoFromCave  bank 5 $8F5D                           asm:ModeALeaveCellar_GoFromCave
 * Starts mode $A without changing RoomId: Link leaves a cave back into the room it belongs to.
 */
void ModeALeaveCellar_GoFromCave(void)
{
    GameMode = Mode_LeaveCellar;
    Mode_EndPrepareMode();              /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode_EndPrepareMode  bank 5 $8F61                                           asm:Mode_EndPrepareMode
 * Ends the current mode's update so the new GameMode starts with its init next frame.
 *
 * Link's invincibility frames and knockback do not survive a mode change made through here.
 */
void Mode_EndPrepareMode(void)
{
    GameSubmode = 0;
    IsUpdatingMode = 0;
    MovingDir = Dir_None;
    ObjState[Link_Id] = 0;
    ObjShoveDir[Link_Id] = Dir_None;
    ObjShoveDistance[Link_Id] = 0;
    ObjInvincibilityTimer[Link_Id] = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Mode_EndPrepareMode_Return  bank 5 $8F72                             asm:Mode_EndPrepareMode_Return
 * Shared exit of Warp_CheckSubroomExit and Mode_EndPrepareMode.
 */
void Mode_EndPrepareMode_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Warp_CheckCaveEdgeExit  bank 5 $8F73                                     asm:Warp_CheckCaveEdgeExit
 * Lets Link leave a cave by walking off a screen edge: turns the edge's mode change into mode $A.
 *
 * Link_CheckScreenEdge, on reaching the edge, adds 1 to GameMode and clears IsUpdatingMode: that is the
 * signal. Called this way, the play mode, ladder and grid offset tests of Walker_CheckTileCollision are
 * skipped.
 */
void Warp_CheckCaveEdgeExit(void)
{
    Link_CheckScreenEdge();
    if (!IsUpdatingMode)
        ModeALeaveCellar_GoFromCave();
}

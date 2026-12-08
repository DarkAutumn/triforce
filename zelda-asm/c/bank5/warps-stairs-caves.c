/* bank5/warps-stairs-caves.c: src/bank5/warps-stairs-caves.asm as pseudo-C.
 *
 * The transitions Link starts by standing on a tile in play mode: dungeon stairs to a cellar, overworld
 * stairs and openings to a cave, a shortcut cave or a dungeon level. Every one goes through the stairs
 * mode ($10) first, ModeAfterStairs holding the mode that follows; the room's kill count is banked first.
 * UndergroundExitType stays set after Link comes out until he completes a grid step, so the entrance he
 * stands on does not take him straight back in.
 */
#include "../zelda.h"

/* Link must stand squarely on a square: X a multiple of $10 (8 in OW room $22), Y = $x D. */
#define SquareMask          0x0F
#define HalfSquareMask      0x07
#define SquareRowY          0x0D
#define Room_Level6Entrance 0x22    /* OW room tested by number: X need only be a multiple of 8 */

/* Tiles under Link. */
#define StairsFirstTile     0x70    /* $70-$73: stairs, both worlds */
#define StairsEndTile       0x74
#define OpeningTile         0x24    /* OW: the black opening */
#define WaterfallFootTile   0x88    /* OW: the foot of the waterfall (room $1A) */

/* LevelBlockAttrsB of an OW room: bits 7-2 the cave index. */
#define CaveIndexMask       0xFC
#define CaveIndexShift      2
#define FirstCaveIndexShifted     (0x10 << CaveIndexShift)  /* below: a level number */
#define ShortcutCaveIndexShifted  (0x14 << CaveIndexShift)

#define NoCellarYet         0xFF    /* the search starts one before the first cellar */

/* ------------------------------------------------------------------------------------------------
 * Warp_CheckUnderLink  bank 5 $B3F4                                           asm:Warp_CheckUnderLink
 * Starts a stairs, cave or level-entrance transition when Link stands on such a tile.
 *
 * link_index = Link_Id (Tile_GetUnderObj's object). The tile tested is at (ObjX, ObjY + $0B): the lower
 * left tile of the square Link stands on. Grid offset 0 is required, so a grid point Link passes with no
 * frame at offset 0 is not tested. Called by Link_EndMoveAndAnimate in mode 5, which saves and restores
 * ObjCollidedTile around it.
 * Dungeon stairs: the first cellar of the level whose attribute A (left stairs) or B (right stairs) names
 * this room becomes RoomId. Quirk kept: the search has no end; it relies on a match.
 */
void Warp_CheckUnderLink(u8 link_index /*X*/)
{
    if ((UndergroundExitType | ObjGridOffset[Link_Id]) != 0)
        return;     /* a branch to Warp_CheckUnderLink_Return */

    if (CurLevel == Level_Overworld && RoomId == Room_Level6Entrance) {
        if (ObjX[Link_Id] & HalfSquareMask)
            return;
    } else if (ObjX[Link_Id] & SquareMask) {
        return;
    }
    if ((ObjY[Link_Id] & SquareMask) != SquareRowY)
        return;

    Tile_GetUnderObj(link_index);
    u8 tile = ObjCollidedTile[Link_Id];
    if (CurLevel == Level_Overworld) {
        Warp_HandleOW(tile);
        return;
    }
    if (tile < StairsFirstTile || tile >= StairsEndTile)
        return;

    RoomHistory_SaveKillCount();
    CellarSourceRoomId = RoomId;    /* picks the cellar's left or right ladder on arrival */

    u8 cellar_index = NoCellarYet;
    u8 cellar_room_id;
    do {
        cellar_index++;
        cellar_room_id = LevelInfo_CellarRoomIdArray[cellar_index];
    } while (RoomId != LevelBlockAttrsA[cellar_room_id] && RoomId != LevelBlockAttrsB[cellar_room_id]);
    RoomId = cellar_room_id;
    Warp_StartStairsMode(Mode_Cellar);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Warp_StartStairsMode  bank 5 $B44C                                         asm:Warp_StartStairsMode
 * Starts mode $10 (stairs) and records the mode to enter when it ends.
 *
 * next_mode = Mode_Cellar, Mode_Cave, Mode_ShortcutStairs or Mode_LoadLevel. All but a cellar silence
 * every sound and clear Tune1Request and FluteTimer: a cellar keeps the dungeon's sound.
 */
void Warp_StartStairsMode(u8 next_mode /*A*/)
{
    ModeAfterStairs = next_mode;
    if (next_mode != Mode_Cellar) {
        u8 zero = Audio_SilenceAll();
        Tune1Request = zero;
        FluteTimer = zero;
    }
    GameMode = Mode_Stairs;
    Ppu_ClearGrayscaleInMask();
    Mode_EndPrepareMode();
}

/* ------------------------------------------------------------------------------------------------
 * RoomHistory_SaveKillCount  bank 5 $B464                               asm:RoomHistory_SaveKillCount
 * Banks the current room's kill count into the room's saved state (OW or UW version).
 */
void RoomHistory_SaveKillCount(void)
{
    if (CurLevel == Level_Overworld)
        RoomHistory_SaveKillCountOW();
    else
        RoomHistory_SaveKillCountUW();
}

/* ------------------------------------------------------------------------------------------------
 * Warp_CheckUnderLink_Return  bank 5 $B46E                             asm:Warp_CheckUnderLink_Return
 * Shared return of Warp_CheckUnderLink, RoomHistory_SaveKillCount and Warp_HandleOW.
 */
void Warp_CheckUnderLink_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Warp_HandleOW  bank 5 $B46F                                                       asm:Warp_HandleOW
 * Overworld part of Warp_CheckUnderLink: enters the cave, shortcut cave or level under Link.
 *
 * tile = the tile under Link, kept in UndergroundEntranceTile even when it is no entrance (the exit later
 * knows whether he walked into an opening or took stairs). The room's cave index: below $10 the level
 * number (0 is not excluded), $14 the shortcut cave, anything else a cave. Only a level entrance sets
 * LevelEntranceRoomId. The $70 written for stairs does not survive (the caller restores ObjCollidedTile).
 */
void Warp_HandleOW(u8 tile /*A*/)
{
    UndergroundEntranceTile = tile;
    if (tile != OpeningTile && tile != WaterfallFootTile) {
        if (tile < StairsFirstTile || tile >= StairsEndTile)
            return;
        ObjCollidedTile[Link_Id] = StairsFirstTile;
    }

    RoomHistory_SaveKillCount();
    u8 cave_index_shifted = LevelBlockAttrsB[RoomId] & CaveIndexMask;
    if (cave_index_shifted < FirstCaveIndexShifted) {
        CurLevel = cave_index_shifted >> CaveIndexShift;
        LevelEntranceRoomId = RoomId;   /* mode 3 puts Link back here when the OW is loaded again */
        Warp_StartStairsMode(Mode_LoadLevel);
        return;
    }
    Warp_StartStairsMode(cave_index_shifted == ShortcutCaveIndexShifted ? Mode_ShortcutStairs : Mode_Cave);
}

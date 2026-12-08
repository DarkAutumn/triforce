/* bank5/doorway.c: asm/bank5/doorway.asm as pseudo-C.
 *
 * Dungeon doorways: finding the doorway Link stands at or in, touching its door, locking his input to the
 * doorway's axis, and leaving the room at once through false and bombed walls.
 *
 * The four doorways are tested by reverse direction index (DirIndex_Up .. DirIndex_Right). Link is in one
 * when his coordinate across it equals Doorway_RequiredCoords (X $78 for up and down, Y $8D for left and
 * right) and his coordinate along it is in its span. Two spans: the wide one (Doorway_BoundsMinOver and
 * MaxOver) to enter and while he faces further in; the narrow one (MinUnder, MaxUnder) otherwise, 2-3
 * pixels shorter on the room's side, so that stepping back clears DoorwayDir a little earlier.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define AcrossCoord     Tmp[0x00]   /* Link's coordinate across the axis: X for up and down, Y for left and right */
#define AlongCoord      Tmp[0x01]   /* his coordinate along it */
#define FindDoorDir     Tmp[0x02]   /* Door_FindTypeByDirBit's argument: a direction bit */
#define TouchDoorDir    Tmp[0x0C]   /* Door_Touch's argument: the door's direction bit */
#define TouchedDoorType Tmp[0x0D]   /* the type of the door touched */
#define DoorwayResult   Tmp[0x0E]   /* the doorway's reverse direction index; Door_Touch sets $FF when it blocks */
#define MovingDir       Tmp[0x0F]   /* the direction of this frame's move */

/* A direction on the left-right axis. */
#define Dir_Horizontal      (Dir_Right | Dir_Left)

/* Sprites $10 and $11 (4 bytes each); a sprite at Y $F8 is below the screen. */
#define Sprite10_Y          (16 * 4)
#define Sprite11_Y          (17 * 4)
#define SpriteY_OffScreen   0xF8

/* ------------------------------------------------------------------------------------------------
 * Link_ModifyDirInDoorway  bank 5 $913F                                   asm:Link_ModifyDirInDoorway
 * Restricts Link's input direction to the axis he faces while he is in a dungeon doorway.
 *
 * Keeps the facing direction if it is held, else its opposite if that is held, else (only a
 * perpendicular direction held) the facing direction: Link walks forward. The axis comes from ObjDir,
 * not DoorwayDir. Nothing changes outside a doorway or with no direction held.
 */
void Link_ModifyDirInDoorway(void)
{
    if (DoorwayDir == Dir_None || ObjInputDir[Link_Id] == Dir_None)
        return;

    u8 kept = ObjDir[Link_Id] & ObjInputDir[Link_Id];
    if (kept == Dir_None) {
        u8 dir_index;
        kept = Dir_GetOpposite(ObjDir[Link_Id], &dir_index) & ObjInputDir[Link_Id];
        if (kept == Dir_None)
            kept = ObjDir[Link_Id];
    }
    ObjInputDir[Link_Id] = kept;
}

/* ------------------------------------------------------------------------------------------------
 * Unused_HideSpritesOverLink_Bank5  bank 5 $915F                  asm:Unused_HideSpritesOverLink_Bank5
 * Unused copy of bank 4's Sprite_HideOverLink: moves sprites $10 and $11 off screen (Y = $F8).
 */
void Unused_HideSpritesOverLink_Bank5(void)
{
    Sprites[Sprite10_Y] = SpriteY_OffScreen;
    Sprites[Sprite11_Y] = SpriteY_OffScreen;
}

/* The doorway (reverse direction index, highest first) whose span holds Link, or DirIndex_None.
 * asm: the loops @LoopWideSpans and @LoopNarrowSpans of Doorway_CheckLink, one with each pair of tables. */
static u8 FindDoorway(const u8 *span_min, const u8 *span_max)
{
    for (int index = DirIndex_Right; index >= DirIndex_Up; index--) {
        if (AcrossCoord == Doorway_RequiredCoords[index]
            && AlongCoord >= span_min[index] && AlongCoord < span_max[index])
            return index;
    }
    return DirIndex_None;
}

/* ------------------------------------------------------------------------------------------------
 * Doorway_CheckLink  bank 5 $917C                                               asm:Doorway_CheckLink
 * Finds the dungeon doorway Link is at or in, touches its door, and tracks DoorwayDir.
 *
 * Out of every doorway: DoorwayDir = 0. In one, with the input direction (low 4 bits) the doorway's:
 * Door_Touch; when the door lets him pass, Link faces and moves that way (ObjDir, MovingDir) and
 * DoorwayDir is set; a false wall or an open bombed wall starts the room change at once. A door that
 * blocks leaves DoorwayResult = $FF and DoorwayDir as it was; it stops Link only while DoorwayDir = 0
 * (Walker_CheckTileCollision tests it). Called by Walker_Move for Link, in dungeons, not in cellars.
 */
void Doorway_CheckLink(void)
{
    u8 doorway = DirIndex_None;
    bool search_wide = true;

    if (DoorwayDir != Dir_None) {
        /* Already in a doorway: the coordinates are split by its axis. Facing further into it inside
         * its wide span, the wide search runs again (on the facing's axis); else the narrow one. */
        Doorway_GetLinkCoordsForDir(DoorwayDir);
        u8 index;
        Dir_GetOpposite(DoorwayDir, &index);
        bool in_wide_span = AlongCoord >= Doorway_BoundsMinOver[index] && AlongCoord < Doorway_BoundsMaxOver[index];
        search_wide = in_wide_span && DoorwayDir == ObjDir[Link_Id];
        if (!search_wide)
            doorway = FindDoorway(Doorway_BoundsMinUnder, Doorway_BoundsMaxUnder);
    }
    if (search_wide) {
        /* The coordinates by Link's facing, for all four doorways. */
        Doorway_GetLinkCoordsForDir(ObjDir[Link_Id]);
        doorway = FindDoorway(Doorway_BoundsMinOver, Doorway_BoundsMaxOver);
    }
    if (doorway == DirIndex_None) {
        DoorwayDir = Dir_None;
        return;
    }

    DoorwayResult = doorway;
    u8 input_dir = ObjInputDir[Link_Id] & Dir_Mask;
    FindDoorDir = input_dir;
    TouchDoorDir = input_dir;
    if (input_dir != Dir_ReverseIndexToDir[doorway])
        return;              /* pushing elsewhere: nothing changes */

    u8 door_type = Door_FindTypeByDirBit();
    TouchedDoorType = door_type;
    Door_Touch(door_type);
    if (DoorwayResult == DoorwayBlocked)    /* asm: BMI, on the index Door_Touch left or $FF */
        return;

    u8 doorway_dir = Dir_ReverseIndexToDir[DoorwayResult];
    ObjDir[Link_Id] = doorway_dir;
    MovingDir = doorway_dir;
    DoorwayDir = doorway_dir;

    /* No frame to walk through in a false or bombed wall: leave the room now. */
    u8 type = TouchedDoorType & DoorType_Mask;
    if (type == DoorType_FalseWall || type == DoorType_FalseWall2 || type == DoorType_Bombable)
        Mode5Play_GoToNextMode();
}

/* ------------------------------------------------------------------------------------------------
 * Doorway_GetLinkCoordsForDir  bank 5 $920F                           asm:Doorway_GetLinkCoordsForDir
 * Splits Link's position into the coordinate across a direction's axis and the one along it.
 *
 * Left or right: AcrossCoord = Y, AlongCoord = X. Up, down (and no direction): AcrossCoord = X,
 * AlongCoord = Y.
 */
void Doorway_GetLinkCoordsForDir(u8 direction /*A*/)
{
    if (direction & Dir_Horizontal) {
        AcrossCoord = ObjY[Link_Id];
        AlongCoord = ObjX[Link_Id];
    } else {
        AcrossCoord = ObjX[Link_Id];
        AlongCoord = ObjY[Link_Id];
    }
}

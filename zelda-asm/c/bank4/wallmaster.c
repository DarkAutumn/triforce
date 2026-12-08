/* bank4/wallmaster.c: src/bank4/wallmaster.asm as pseudo-C.
 *
 * The Wallmaster (type $27): waits inside the wall (state 0) until Link stands against one, then makes a
 * trip of 7 squares (state 1): 2 out of the wall, 3 along it toward Link, 2 back in. A touch that harms
 * Link captures him; a trip that ends with Link captured restarts the level at its start room.
 *
 * Wallmaster_StepsLeft .. StepsBottom are one array of $40 bytes indexed by Wallmaster_ObjStep: each row
 * of 8 is a trip, a step's low nibble its direction and its high nibble its sprite flips.
 */
#include "../zelda.h"

#define SharedTimerSlot       0x01    /* all Wallmasters share ObjTimer of slot 1 */
#define EmergeSpacing         0x60    /* frames before another Wallmaster may emerge */
#define WallmasterQSpeed      0x18    /* 0.375 pixels a frame */
#define WallmasterAnimTime    8
#define TripSquares           7
#define SquareSize            0x10

/* Where Link must stand: against a wall, out of the corners. */
#define LinkAtLeftWallX       0x20
#define LinkAtRightWallX      0xD0
#define LinkAtTopWallY        0x5D
#define LinkAtBottomWallY     0xBD
#define WallBandMinX          0x29    /* along the top and bottom walls: $29 <= X < $C8 */
#define WallBandEndX          0xC8
#define WallBandMinY          0x6D    /* along the side walls: $6D <= Y < $B5 */
#define WallBandEndY          0xB5

/* Trips (Wallmaster_ObjStep). */
#define Steps_SideWalls       0x00
#define Steps_TopBottomWalls  0x20
#define Steps_OtherWay        0x08    /* the trip that runs the other way along the same wall */
#define Steps_FarWall         0x10    /* right or bottom instead of left or top */
#define Step_DirMask          0x0F
#define Step_AttrMask         0xF0

/* The start along the wall, from Link. */
#define StartDistanceStill    0x24    /* Link holds no direction */
#define StartDistanceMoving   0x32

/* Drawing. */
#define WallmasterPalette     0x01
#define Attr_FlipH            0x40
#define Attr_KeepNotFlipH     0x8F    /* clears the horizontal flip: [0F] asks for it instead */
#define Attr_BehindBg         0x20
#define HandClosed            1       /* animation frame 1: frame image 1 */
#define Tile_WrongLeftHand    0x9C    /* image 1's left half is the Keese's second image ... */
#define Tile_HandLeft         0xAC    /* ... patched to the left half both hand images share */
#define SideWallMinX          0x18    /* a sprite left of this or at SideWallEndX and right of it */
#define SideWallEndX          0xE9    /*   goes behind the background, inside the side walls */
#define SpriteOverLinkLeft    0x40    /* sprite records $10 and $11, in front of Link's */
#define SpriteOverLinkRight   0x44
#define Sprite_Tile           1       /* byte offsets in a sprite record */
#define Sprite_Attr           2
#define Sprite_X              3

/* Scratch bytes. */
#define LinkMinor       Tmp[0x00]   /* Wallmaster_CalcStartPosition: Link's coordinate along the wall */
#define LinkMajor       Tmp[0x01]   /* Link's coordinate across the wall */
#define DecreasingDir   Tmp[0x02]   /* the direction along the wall that decreases (Dir_Up or Dir_Left) */
#define NearWallMajor   Tmp[0x03]   /* Link's major coordinate at the near wall */
#define StartMinor      Tmp[0x04]   /* the Wallmaster's start along the wall */
#define LeftRecord      Tmp[0x00]   /* drawing: offsets of the two sprite records */
#define RightRecord     Tmp[0x01]
#define SpriteAttrLeft  Tmp[0x04]   /* the sprite descriptor's attributes */
#define MovingDir       Tmp[0x0F]   /* Obj_MoveByQSpeed's direction */
#define FlipHorizontally Tmp[0x0F]

/* ------------------------------------------------------------------------------------------------
 * Wallmaster_Update  bank 4 $90E4                                               asm:Wallmaster_Update
 * Updates a Wallmaster (type $27): in state 0 waits for Link to touch a wall, then starts a trip.
 *
 * wallmaster_index = object slot. In state 0 it is neither drawn nor tested. It emerges when the shared
 * timer has run out, Link is not halted, and he stands against a side wall in its band or against the top
 * or bottom wall in its band; it starts inside that wall, along it from Link (Wallmaster_CalcStartPosition).
 */
void Wallmaster_Update(u8 wallmaster_index /*X*/)  /* clobbers X */
{
    if (ObjState[wallmaster_index] != 0) {
        Wallmaster_State1Trip(wallmaster_index);
        return;
    }
    if (ObjTimer[SharedTimerSlot] != 0 || ObjState[Link_Id] == LinkState_Halted)
        return;

    u8 link_x = ObjX[Link_Id], link_y = ObjY[Link_Id];
    bool in_band_x = link_x >= WallBandMinX && link_x < WallBandEndX;
    bool in_band_y = link_y >= WallBandMinY && link_y < WallBandEndY;
    if (!in_band_x && !in_band_y)
        return;                                         /* a corner of the room */

    if (link_x == LinkAtLeftWallX || link_x == LinkAtRightWallX) {
        LinkMinor = link_y;
        LinkMajor = link_x;
        DecreasingDir = Dir_Up;
        u8 wall = Wallmaster_CalcStartPosition(Steps_SideWalls, wallmaster_index, LinkAtLeftWallX);
        ObjY[wallmaster_index] = StartMinor;
        ObjX[wallmaster_index] = Wallmaster_StartXs[wall];
    } else if (link_y == LinkAtTopWallY || link_y == LinkAtBottomWallY) {
        LinkMinor = link_x;
        LinkMajor = link_y;
        DecreasingDir = Dir_Left;
        u8 wall = Wallmaster_CalcStartPosition(Steps_TopBottomWalls, wallmaster_index, LinkAtTopWallY);
        ObjY[wallmaster_index] = Wallmaster_StartYs[wall];
        ObjX[wallmaster_index] = StartMinor;
    } else {
        return;
    }

    ObjDir[wallmaster_index] = Wallmaster_StepsLeft[Wallmaster_ObjStep[wallmaster_index]] & Step_DirMask;
    ObjTimer[SharedTimerSlot] = EmergeSpacing;
    ObjQSpeedFrac[wallmaster_index] = WallmasterQSpeed;
    ObjAnimCounter[wallmaster_index] = WallmasterAnimTime;
    ObjGridOffset[wallmaster_index] = 0;
    Wallmaster_ObjTilesCrossed[wallmaster_index] = 0;
    ObjAnimFrame[wallmaster_index] = 0;                 /* the open hand */
    ObjState[wallmaster_index]++;                       /* the trip */
}

/* The end of the drawing, asm:Wallmaster_State1Trip@PatchSprites: puts the two sprite records behind
 * the background near a side wall, and gives the closed hand the right left half. Which record got the
 * wrong tile depends on the flip: the second is patched without a test. */
static void PatchSprites(u8 right_record)
{
    RightRecord = right_record;
    Wallmaster_PutSpritesBehindBgIfNeeded();
    if (ObjAnimFrame[CurObjIndex] == 0)
        return;                                         /* the open hand is right as it is */
    u8 record = Sprites[LeftRecord + Sprite_Tile] == Tile_WrongLeftHand ? LeftRecord : RightRecord;
    Sprites[record + Sprite_Tile] = Tile_HandLeft;
}

/* Draws the Wallmaster and checks its collisions, asm:Wallmaster_State1Trip@CheckCaptureAndDraw. Once
 * Link is captured no collision is checked: he is put where the hand is and drawn in it. */
static void CheckCaptureAndDraw(u8 wallmaster_index)
{
    u8 unused_x, unused_y;
    if (ObjCaptureTimer[wallmaster_index] == 0) {
        Collision_CheckMonsterVsWeaponsAndLink(&wallmaster_index, &unused_y);
        if (ObjCaptureTimer[wallmaster_index] != 0) {
            /* Just captured: Link is halted, and the touch's knockback cancelled. */
            ObjState[Link_Id] = LinkState_Halted;
            ObjShoveDir[Link_Id] = Dir_None;
        }
        u8 first_sprite = RollingSpriteIndex;           /* the draw cycles it */
        Wallmaster_PrepareToDraw(wallmaster_index);
        Anim_DrawObjectNotMirrored(ObjAnimFrame[wallmaster_index], wallmaster_index, &unused_x, &unused_y);
        LeftRecord = Sprite_RollingOffsets[first_sprite];
        PatchSprites(Sprite_RollingOffsets[first_sprite + 1]);
        return;
    }

    ObjX[Link_Id] = ObjX[wallmaster_index];
    ObjY[Link_Id] = ObjY[wallmaster_index];
    Link_EndMoveAndAnimate_ReturnToBank4();
    Link_PutSpritesBehindSideDoorways();
    wallmaster_index = CurObjIndex;
    Wallmaster_PrepareToDraw(wallmaster_index);
    ObjAnimFrame[wallmaster_index] = HandClosed;
    Sprite_DrawObjNotMirroredOverLink(HandClosed, wallmaster_index);
    LeftRecord = SpriteOverLinkLeft;
    PatchSprites(SpriteOverLinkRight);
}

/* ------------------------------------------------------------------------------------------------
 * Wallmaster_State1Trip  bank 4 $917D                                       asm:Wallmaster_State1Trip
 * Wallmaster state 1: makes the 7-square trip, grabs Link on touch, and at its end takes him away.
 *
 * A capture is ObjCaptureTimer set by the collision code when the touch harms Link (not while the
 * Wallmaster's own invincibility timer runs). The clock or a stun freezes the trip; a knockback replaces
 * the step that frame. At the trip's end it waits in the wall again (state 0); with Link captured, mode
 * Mode_Unfurl restarts the level at its start room.
 */
void Wallmaster_State1Trip(u8 wallmaster_index /*X*/)  /* clobbers X */
{
    bool frozen = InvClock != 0 || ObjStunTimer[wallmaster_index] != 0;
    if (ObjShoveDir[wallmaster_index] != Dir_None) {
        Shove_Update(wallmaster_index);
    } else if (!frozen) {
        MovingDir = ObjDir[wallmaster_index];
        Obj_MoveByQSpeed(wallmaster_index);
        u8 offset = ObjGridOffset[wallmaster_index];
        if (offset == SquareSize || offset == (u8)-SquareSize) {
            /* A square crossed: the next step. */
            ObjGridOffset[wallmaster_index] = 0;
            Wallmaster_ObjStep[wallmaster_index]++;
            ObjDir[wallmaster_index] = Wallmaster_StepsLeft[Wallmaster_ObjStep[wallmaster_index]] & Step_DirMask;
            Wallmaster_ObjTilesCrossed[wallmaster_index]++;
            if (Wallmaster_ObjTilesCrossed[wallmaster_index] >= TripSquares) {
                /* Back inside the wall. */
                if (ObjCaptureTimer[wallmaster_index] != 0) {
                    Sprite_HideOverLink();          /* the hand drawn over Link */
                    GameMode = Mode_Unfurl;         /* its init puts Link in the level's start room */
                    ObjState[Link_Id] = 0;
                    IsUpdatingMode = false;
                    GameSubmode = 0;
                }
                ObjState[wallmaster_index] = 0;
                return;
            }
        }
    }
    CheckCaptureAndDraw(wallmaster_index);
}

/* ------------------------------------------------------------------------------------------------
 * Wallmaster_PrepareToDraw  bank 4 $9242                                 asm:Wallmaster_PrepareToDraw
 * Steps the Wallmaster's animation (8 frames per image) and sets its position and attributes.
 *
 * The step's flips with palette 1; a horizontal flip is asked for with FlipHorizontally instead of the
 * attribute bit.
 */
void Wallmaster_PrepareToDraw(u8 wallmaster_index /*X*/)
{
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(WallmasterAnimTime, wallmaster_index);
    u8 attributes = (Wallmaster_StepsLeft[Wallmaster_ObjStep[wallmaster_index]] & Step_AttrMask)
                  | WallmasterPalette;
    Anim_SetSpriteDescriptorAttributes(attributes);
    if (attributes & Attr_FlipH) {
        Anim_SetSpriteDescriptorAttributes(SpriteAttrLeft & Attr_KeepNotFlipH);
        FlipHorizontally++;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Wallmaster_CalcStartPosition  bank 4 $9262                         asm:Wallmaster_CalcStartPosition
 * Picks the Wallmaster's trip (first step index) and where along the wall it starts.
 *
 * base_step = Steps_SideWalls or Steps_TopBottomWalls; near_wall_major = Link's major coordinate at the
 * near wall (left or top). Returns 0 for the near wall, 1 for the far one. The start is
 * StartDistanceStill or StartDistanceMoving from Link along the wall: on the decreasing side if Link
 * faces that way (and the trip that runs the other way), else on the increasing side.
 */
u8 Wallmaster_CalcStartPosition(u8 base_step /*A*/, u8 wallmaster_index /*X*/, u8 near_wall_major /*Y*/)  /* returns Y */
{
    Wallmaster_ObjStep[wallmaster_index] = base_step;
    NearWallMajor = near_wall_major;

    u8 distance = ObjInputDir[Link_Id] == Dir_None ? StartDistanceStill : StartDistanceMoving;
    if (ObjDir[Link_Id] == DecreasingDir) {
        Wallmaster_ObjStep[wallmaster_index] += Steps_OtherWay;
        distance = (u8)-distance;
    }
    StartMinor = LinkMinor + distance;

    if (LinkMajor == NearWallMajor)
        return 0;
    Wallmaster_ObjStep[wallmaster_index] += Steps_FarWall;
    return 1;
}

/* ------------------------------------------------------------------------------------------------
 * Wallmaster_PutSpritesBehindBgIfNeeded  bank 4 $929E       asm:Wallmaster_PutSpritesBehindBgIfNeeded
 * Puts each of the Wallmaster's two sprites behind the background if it is near a screen side.
 */
void Wallmaster_PutSpritesBehindBgIfNeeded(void)  /* clobbers X */
{
    Wallmaster_PutSpriteBehindBgIfNeeded(LeftRecord);
    Wallmaster_PutSpriteBehindBgIfNeeded(RightRecord);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Wallmaster_PutSpriteBehindBgIfNeeded  bank 4 $92A5         asm:Wallmaster_PutSpriteBehindBgIfNeeded
 * Sets a sprite's behind-background bit if its X or X + 8 is below $18 or at least $E9.
 *
 * Both halves' extents are tested (Sprite_HalfOffsetsX), the right one first.
 */
void Wallmaster_PutSpriteBehindBgIfNeeded(u8 record /*Y*/)  /* clobbers X */
{
    for (int half = 1; half >= 0; half--) {
        u8 x = Sprites[record + Sprite_X] + Sprite_HalfOffsetsX[half];
        if (x >= SideWallEndX || x < SideWallMinX)
            Sprites[record + Sprite_Attr] |= Attr_BehindBg;
    }
}

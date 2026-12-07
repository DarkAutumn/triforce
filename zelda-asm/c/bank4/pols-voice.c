/* bank4/pols-voice.c: src/bank4/pols-voice.asm as pseudo-C.
 *
 * The Pols Voice: walks and jumps on even frames only, with its own two-point tile test, never on the
 * grid and never knocked back. Only the sword class hurts it in the normal weapon tests, but any arrow
 * kills it (the arrow code tests its type).
 */
#include "../zelda.h"

#define PolsVoiceAnimTime     8
#define JumpGravity           0x38    /* added to the 16-bit vertical speed per moving frame (1/256 pixel) */
#define JumpDownAboveY        0x78    /* above this Y it always jumps down */
#define JumpUpFromY           0xA8    /* at this Y or below it always jumps up */
#define JumpIndex_Down        3       /* index of Dir_Down - 1 in the jump tables */
#define JumpIndex_Up          7       /* index of Dir_Up - 1 */
#define WalkDistanceBase      0x30    /* $31 or $71 moving frames: the landing's carry adds 1 */
#define WalkDistanceRandomBit 0x40
#define LandingDirMask        0x03
#define SquareHalf            0x08    /* round to the nearest square of $10 */
#define SquareMask            0xF0
#define SquareRowOffsetY      3       /* a monster's Y has low nibble $D */

/* Tiles: block ($B0-$B3) and water and above ($F4-) start a jump instead of turning it around. */
#define TileGroupMask         0xFC

/* The second test point: $0E right of and 6 below the first. */
#define SecondPointDX         0x0E
#define SecondPointDY         0x06

#define Dir_Horizontal        (Dir_Right | Dir_Left)
#define Dir_Vertical          (Dir_Down | Dir_Up)

/* ------------------------------------------------------------------------------------------------
 * PolsVoice_Update  bank 4 $9BA2                                                 asm:PolsVoice_Update
 * Updates a Pols Voice: walks or jumps on even frames, turns at walls, draws it and checks collisions.
 *
 * pols_index = object slot. It moves only on even frames, and not with the clock or while stunned. The
 * tile test runs during a jump too: a wall reverses it in mid-air. ObjRemDistance is 0 after room entry,
 * so it jumps on its first moving frame.
 */
static void StartJump(u8 pols_index);

void PolsVoice_Update(u8 pols_index /*X*/)  /* clobbers X */
{
    /* asm: a leftover test of slot 1 here; both outcomes go on to the same place. */
    bool frozen = InvClock != 0 || ObjStunTimer[pols_index] != 0;
    bool odd_frame = FrameCounter & 1;
    if (frozen || odd_frame) {
        PolsVoice_DrawAndCheckCollisions(pols_index);
        return;
    }

    u8 dir_index = PolsVoice_MoveX(pols_index);
    if (ObjState[pols_index] != 0) {
        PolsVoice_State1Jumping(pols_index);
    } else {
        if (ObjRemDistance[pols_index] == 0) {
            StartJump(pols_index);
            return;
        }
        ObjRemDistance[pols_index]--;
        ObjY[pols_index] += PolsVoice_WalkSpeedsY[dir_index];
    }

    if (!PolsVoice_IsSquareWalkable(pols_index)) {     /* false = both points walkable */
        PolsVoice_DrawAndCheckCollisions(pols_index);
        return;
    }

    /* $B0 and $F4 are the first tiles of dungeon floor squares 0 (block) and 6 (water). */
    u8 tile_group = PolsVoice_ObjLastTile[pols_index] & TileGroupMask;
    if (tile_group == Tile_Block || tile_group >= Tile_Water) {
        StartJump(pols_index);       /* ignored while already jumping */
        return;
    }

    /* Any other tile: reverse; horizontally also step 2 pixels the new way. */
    u8 horizontal = ObjDir[pols_index] & Dir_Horizontal;
    if (horizontal) {
        ObjDir[pols_index] = horizontal ^ Dir_Horizontal;
        PolsVoice_MoveX(pols_index);
        PolsVoice_MoveX(pols_index);
    } else {
        ObjDir[pols_index] ^= Dir_Vertical;
    }
    PolsVoice_DrawAndCheckCollisions(pols_index);
}

/* asm:PolsVoice_Update@StartJump: starts a jump (state 1) unless one is under way, then draws. Its
 * direction is the facing, but always down high in the room and up low in it. */
static void StartJump(u8 pols_index)
{
    if (ObjState[pols_index] == 0) {
        ObjState[pols_index]++;
        u8 jump_index = ObjDir[pols_index] - 1;
        u8 y = ObjY[pols_index];
        if (y < JumpDownAboveY)
            jump_index = JumpIndex_Down;
        if (y >= JumpUpFromY)
            jump_index = JumpIndex_Up;
        PolsVoice_ObjSpeedWhole[pols_index] = PolsVoice_JumpStartSpeeds[jump_index];
        PolsVoice_ObjTargetY[pols_index] = y + PolsVoice_JumpTargetYOffsets[jump_index];
        ObjDir[pols_index] = jump_index + 1;
    }
    PolsVoice_DrawAndCheckCollisions(pols_index);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * PolsVoice_DrawAndCheckCollisions  bank 4 $9C26                 asm:PolsVoice_DrawAndCheckCollisions
 * Shared tail of PolsVoice_Update: animates and draws the Pols Voice, sets its mask, checks collisions.
 *
 * The mask is set every frame; an arrow kills it anyway (the arrow code sets its HP to 0 without the mask).
 */
void PolsVoice_DrawAndCheckCollisions(u8 pols_index /*X*/)  /* clobbers X */
{
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(PolsVoiceAnimTime, pols_index);
    u8 unused_y;
    Anim_DrawObjectMirrored(ObjAnimFrame[pols_index], pols_index, &pols_index, &unused_y);
    ObjInvincibilityMask[pols_index] = SwordOnlyMask;
    Collision_CheckMonsterVsWeaponsAndLink(&pols_index, &unused_y);
}

/* ------------------------------------------------------------------------------------------------
 * PolsVoice_State1Jumping  bank 4 $9C3A                                   asm:PolsVoice_State1Jumping
 * Moves a jumping Pols Voice vertically and, when it lands, picks its next direction and walk distance.
 *
 * Lands when falling at or below the landing height: walks again in a random direction, $31 or $71
 * moving frames, snapped to the nearest square. One random byte: bits 0-1 the direction, bit 6 the
 * distance.
 */
void PolsVoice_State1Jumping(u8 pols_index /*X*/)
{
    u16 speed = PolsVoice_ObjSpeedWhole[pols_index] << 8 | PolsVoice_ObjSpeedFrac[pols_index];
    speed += JumpGravity;
    PolsVoice_ObjSpeedFrac[pols_index] = (u8)speed;
    PolsVoice_ObjSpeedWhole[pols_index] = (u8)(speed >> 8);
    ObjY[pols_index] += PolsVoice_ObjSpeedWhole[pols_index];

    if ((s8)PolsVoice_ObjSpeedWhole[pols_index] < 0)
        return;                                         /* still rising */
    if (ObjY[pols_index] < PolsVoice_ObjTargetY[pols_index])
        return;                                         /* falling, above the landing height */

    ObjState[pols_index] = 0;
    PolsVoice_ObjSpeedFrac[pols_index] = 0;
    PolsVoice_ObjSpeedWhole[pols_index] = 0;
    u8 roll = Random[pols_index];
    ObjDir[pols_index] = PolsVoice_LandingDirs[roll & LandingDirMask];
    bool landed_carry = true;                           /* the carry the landing compare left */
    ObjRemDistance[pols_index] = (roll & WalkDistanceRandomBit) + WalkDistanceBase + landed_carry;

    ObjX[pols_index] = (ObjX[pols_index] + SquareHalf) & SquareMask;
    ObjY[pols_index] = ((ObjY[pols_index] + SquareHalf) & SquareMask) - SquareRowOffsetY;
}

/* ------------------------------------------------------------------------------------------------
 * PolsVoice_IsSquareWalkable  bank 4 $9C8F                             asm:PolsVoice_IsSquareWalkable
 * Tests the tiles under a Pols Voice at two points; C set if either one is unwalkable.
 *
 * The second point is tested only when the first is walkable, by moving the object there and back.
 */
bool PolsVoice_IsSquareWalkable(u8 pols_index /*X*/)
{
    if (PolsVoice_GetCollidingTile(pols_index))
        return true;
    u8 x = ObjX[pols_index], y = ObjY[pols_index];
    ObjX[pols_index] = x + SecondPointDX;
    ObjY[pols_index] = y + SecondPointDY;
    bool blocked = PolsVoice_GetCollidingTile(pols_index);
    ObjY[pols_index] = y;
    ObjX[pols_index] = x;
    return blocked;
}

/* ------------------------------------------------------------------------------------------------
 * PolsVoice_GetCollidingTile  bank 4 $9CAE                             asm:PolsVoice_GetCollidingTile
 * Reads the tile at (ObjX, ObjY+$0B) and compares it with the first unwalkable tile.
 *
 * Returns true when it is unwalkable; PolsVoice_ObjLastTile = the tile. Tile_GetAtObjOffset reads [0F] as
 * a direction: it is 0 here (Obj_Update's "uninitialized" flag of an object being updated).
 */
bool PolsVoice_GetCollidingTile(u8 pols_index /*X*/)
{
    Tile_GetAtObjOffset(pols_index, 0);
    u8 tile = ObjCollidedTile[pols_index];
    PolsVoice_ObjLastTile[pols_index] = tile;
    return tile >= RoomFirstUnwalkableTile;
}

/* ------------------------------------------------------------------------------------------------
 * PolsVoice_MoveX  bank 4 $9CBD                                                   asm:PolsVoice_MoveX
 * Adds the X step for the Pols Voice's facing direction to its X coordinate.
 *
 * Returns ObjDir - 1, the index of the Pols Voice direction tables.
 */
u8 PolsVoice_MoveX(u8 pols_index /*X*/)  /* returns Y */
{
    u8 dir_index = ObjDir[pols_index] - 1;
    ObjX[pols_index] += PolsVoice_WalkSpeedsX[dir_index];
    return dir_index;
}

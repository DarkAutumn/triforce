/* bank4/lanmola.c: src/bank4/lanmola.asm as pseudo-C.
 *
 * The Lanmola (types $3A red, $3B blue): two worms of 5 segments, slots 1-5 and 6-$0A, the heads in 5
 * and $0A, the tails in 1 and 6. Each segment moves 1 or 2 pixels a frame in its direction; the head
 * passes directions down the chain every 8 pixels (the segments trail 8 apart) and picks a new one every
 * 16. Every segment can be hit: a killed segment comes back, and the worm loses its tail instead; only
 * the head, last, really dies.
 */
#include "../zelda.h"

#define HeadA_Id              0x05
#define HeadB_Id              0x0A
#define FirstWormB_Id         0x06
#define SegmentCentreOffset   4      /* a segment is one 8-pixel sprite, drawn at X + 4 */
#define SpeedToPalette        0x03   /* attributes = speed XOR 3: palette 2 red, 1 blue */
#define HeadTile              0x9E
#define BodyTile              0xA0
#define RevivedHp             0x20
#define TailTimer             0x11   /* no effect: the sparkle does not read it */
#define WormATailBefore       0xFF   /* the tail search starts after these (slot = 1 + k) */
#define WormBTailBefore       0x04
#define WormAHeadK            0x04   /* the tail found is the head: k = 4 or 9 */
#define WormBHeadK            0x09

#define GridHalfMask          0x07   /* the chain passes on every 8 pixels */
#define GridMask              0x0F   /* the head decides every 16 */
#define GridYOffset           3      /* object Y sits 3 pixels off the tile grid */
#define ChainPasses           4
#define TowardLinkRoll        0x80   /* Random < this: toward Link */
#define StraightRoll          0x80   /* Random+1 >= this: straight on */
#define FirstTurnRoll         0x40   /* >= this: the first perpendicular direction, else the second */
#define OppositeSwapLow       0x05   /* the opposite: bits 1<->2 and 4<->8 swapped */
#define OppositeSwapHigh      0x0A
#define DirTestMask           0xA1   /* as in Digdogger_Move: the bit tested walks 1 2 4 8 */

/* Scratch bytes. */
#define SpriteAttrs     Tmp[0x03]
#define ChainLeft       Tmp[0x00]
#define OppositeLow     Tmp[0x00]
#define TowardLinkX     Tmp[0x02]
#define TowardLinkY     Tmp[0x03]
#define MoveMask        Tmp[0x02]
#define MovingDir       Tmp[0x0F]   /* Room_BoundDir zeroes it when the direction is blocked */

/* ------------------------------------------------------------------------------------------------
 * Lanmola_Update  bank 4 $A9EB                                                      asm:Lanmola_Update
 * Updates one Lanmola segment: moves it, draws it, takes weapon hits and shortens the worm on a kill.
 *
 * A segment with no direction is not moving yet: not drawn, not hit. With the clock the segments stop
 * but are drawn and can be hit. A kill: the hit segment is revived with HP $20, and the worm's lowest
 * live slot (its tail) moves to the hit place and becomes a dead dummy; every kill counts for the help
 * drop, but only the head's death counts for the room and drops.
 */
void Lanmola_Update(u8 segment_index /*X*/)
{
    if (ObjDir[segment_index] == Dir_None)
        return;                              /* inlined here: asm:FirePrison_Update_Return */

    bool is_head = segment_index == HeadA_Id || segment_index == HeadB_Id;
    if (InvClock == 0) {
        Lanmola_Move(segment_index);
        if (is_head)
            Lanmola_UpdateHead(segment_index);
    }

    /* asm:Lanmola_Update@DrawAndCheckCollisions */
    u8 saved_x = ObjX[segment_index];
    ObjX[segment_index] = saved_x + SegmentCentreOffset;
    SpriteAttrs = Lanmola_Speed ^ SpeedToPalette;
    Anim_WriteSprite(is_head ? HeadTile : BodyTile, segment_index);
    ObjX[segment_index] = saved_x;

    /* The collision code may turn it; the chain needs its direction. */
    u8 saved_dir = ObjDir[segment_index];
    u8 unused_y = Unused;                    /* Y is only handed back */
    Collision_CheckMonsterVsWeaponsAndLink(&segment_index, &unused_y);
    ObjDir[segment_index] = saved_dir;
    if (ObjMetastate[segment_index] == Metastate_Normal)
        return;

    Shove_Reset(segment_index);
    ObjHP[segment_index] = RevivedHp;

    /* asm:Lanmola_Update@FindTail: the lowest slot of this worm still of the Lanmola type. */
    u8 k = segment_index < FirstWormB_Id ? WormATailBefore : WormBTailBefore;
    do
        k++;
    while (ObjType[1 + k] != Lanmola_Type);
    ObjTimer[1 + k] = TailTimer;
    ObjInvincibilityTimer[1 + k] = ObjInvincibilityTimer[segment_index];
    ObjX[1 + k] = ObjX[segment_index];
    ObjY[1 + k] = ObjY[segment_index];
    if (k == WormAHeadK || k == WormBHeadK)
        return;                              /* the head was the last: it dies as an ordinary monster */
    ObjType[1 + k] = DeadDummy;              /* the tail plays the sparkle */
    Obj_ResetMetastate(segment_index);       /* and the hit segment lives on */
}

/* ------------------------------------------------------------------------------------------------
 * Lanmola_UpdateHead_Return  bank 4 $AA6F                                asm:Lanmola_UpdateHead_Return
 * Shared RTS for the early exits of Lanmola_UpdateHead.
 */
void Lanmola_UpdateHead_Return(void)
{
}

/* The next direction bit to the right, around: up, down, left, right, up. */
static u8 RotateDir(u8 dir)
{
    return (dir & 1) ? Dir_Up : dir >> 1;
}

/* ------------------------------------------------------------------------------------------------
 * Lanmola_UpdateHead  bank 4 $AA70                                              asm:Lanmola_UpdateHead
 * Steers a Lanmola head: passes directions down the chain every 8 pixels, picks a new one every 16.
 *
 * On a 16-pixel point: on half the rolls toward Link; else straight on, or a perpendicular turn (up or
 * left on Random+1 $40-$7F, down or right below). It never reverses at random, but the turn toward Link
 * may be vertical even when that reverses it. A direction blocked by the room bounds or a tile is
 * replaced by the next viable one around (up, down, left, right). Quirk kept: with all three viable
 * directions blocked the search never ends; no Lanmola room lets a head into such a square.
 */
void Lanmola_UpdateHead(u8 head_index /*X*/)
{
    if ((ObjX[head_index] & GridHalfMask) != 0 || ((ObjY[head_index] + GridYOffset) & GridHalfMask) != 0)
        return;                              /* inlined here: asm:Lanmola_UpdateHead_Return */

    /* asm:Lanmola_UpdateHead@PropagateDirs: from the tail up, each segment takes the direction of the one
     * ahead; one whose direction becomes nonzero starts moving. */
    ChainLeft = ChainPasses;
    u8 k = head_index == HeadA_Id ? 0 : FirstWormB_Id - 1;
    do {
        ObjDir[1 + k] = ObjDir[2 + k];
        k++;
    } while (--ChainLeft != 0);

    if ((ObjX[head_index] & GridMask) != 0 || ((ObjY[head_index] + GridYOffset) & GridMask) != 0)
        return;

    /* Every direction but the opposite of the facing is viable. */
    u8 facing = ObjDir[head_index];
    OppositeLow = (facing >> 1) & OppositeSwapLow;
    LanmolaViableDirMask = (((u8)(facing << 1) & OppositeSwapHigh) | OppositeLow) ^ Dir_Mask;

    u8 dir;
    if (Random[head_index] < TowardLinkRoll) {
        /* asm:Lanmola_UpdateHead@TurnTowardLink: the horizontal direction toward Link only if viable and
         * one Link is facing; else the vertical one, not tested against the mask. */
        TowardLinkX = ObjX[Link_Id] >= ObjX[head_index] ? Dir_Right : Dir_Left;
        TowardLinkY = ObjY[Link_Id] >= ObjY[head_index] ? Dir_Down : Dir_Up;
        bool horizontal = (TowardLinkX & LanmolaViableDirMask) && (TowardLinkX & ObjDir[Link_Id]);
        dir = horizontal ? TowardLinkX : TowardLinkY;
    } else {
        dir = facing;
        u8 roll = Random[head_index + 1];
        if (roll < StraightRoll) {
            /* asm:Lanmola_UpdateHead@LoopFindPerpendicular */
            for (;;) {
                dir = RotateDir(dir);
                if (!(dir & LanmolaViableDirMask))
                    continue;                /* the opposite */
                if (roll >= FirstTurnRoll)
                    break;
                roll = FirstTurnRoll;        /* the second perpendicular: one more rotation */
            }
        }
    }

    /* asm:Lanmola_UpdateHead@SetDirAndCheckTiles */
    for (;;) {
        ObjDir[head_index] = dir;
        MovingDir = dir;
        Room_BoundDir(head_index);
        if (MovingDir != Dir_None && Tile_GetAheadOfObj(head_index) < RoomFirstUnwalkableTile)
            return;
        /* asm:Lanmola_UpdateHead@FindNonOpposite: blocked, the next viable one after it. */
        dir = ObjDir[head_index];
        do
            dir = RotateDir(dir);
        while (!(dir & LanmolaViableDirMask));
    }
}

/* ------------------------------------------------------------------------------------------------
 * Lanmola_Move  bank 4 $AB24                                                          asm:Lanmola_Move
 * Moves a Lanmola segment Lanmola_Speed pixels (1 or 2) in its direction.
 *
 * No fraction, no tile or bound test: only the head's choices keep the worm in the room. The direction
 * bits are tested with a mask shifted left before each test, as in Digdogger_Move; its high bits also
 * test ObjDir bits 5-7, which a direction never has.
 */
void Lanmola_Move(u8 segment_index /*X*/)
{
    u8 dir = ObjDir[segment_index];
    MoveMask = DirTestMask;
    if (dir & MoveMask)
        ObjX[segment_index] += Lanmola_Speed;    /* right */
    MoveMask <<= 1;
    if (dir & MoveMask)
        ObjX[segment_index] -= Lanmola_Speed;    /* left */
    MoveMask <<= 1;
    if (dir & MoveMask)
        ObjY[segment_index] += Lanmola_Speed;    /* down */
    MoveMask <<= 1;
    if (dir & MoveMask)
        ObjY[segment_index] -= Lanmola_Speed;    /* up */
}

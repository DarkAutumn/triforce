/* bank4/gleeok-head-body.c: src/bank4/gleeok-head-body.asm as pseudo-C.
 *
 * Gleeok (types $42-$45): drawing one neck (loaded in slots 1-5 by Gleeok_Update), the collisions of its
 * head (slot 5) and base (slot 1), a head cut off (it becomes a flying head, type $46), the death of the
 * whole boss, the attached head's weaving, and the body: 6 sprites at a fixed place.
 *
 * All necks share slot 5, so one head HP byte and one invincibility timer: $A0 at first, $60 after each
 * head is cut. The base can be hit, which makes the body writhe, but its death is always cancelled.
 */
#include "../zelda.h"

#define Base_Id               0x01
#define Head_Id               0x05
#define NeckTile              0xDA
#define HeadTile              0xDC
#define HeadBaseAttributes    0x03   /* sprite palette 3: the heads and bases do not flash */
#define BaseRecordsOffset     0x20   /* a neck's head sprite record is neck * 8, its base's that + $20 */
#define HiddenSpriteY         0xF8
#define WrithingSteps         6      /* a hit: 6 fast body frames of 6 */
#define NextHeadHp            0x60   /* the shared head HP after a head is cut */
#define FlyingHead_Id0        0x07   /* the flying head of neck n goes in slot 7 + n */
#define FlyingGleeokHead      0x46
#define GleeokTypeBase        0x41   /* necks = type - this: 1 for $42 to 4 for $45 */
#define NeckCount             4      /* the low 4 bits of GleeokDeadNeckMask */
#define BossDyingMetastate    0x11   /* slot 1's death sparkle: an ordinary monster death */
#define LastClearedSlot_Id    0x0A   /* slots 2-$0A emptied at the death; slot $0B (a fireball) is not */

/* The attached head's weave. */
#define MovesPerDirStep       4
#define DirCounterHReverse    0x0C   /* X reverses every $30 moves */
#define DirCounterVReverse    6      /* Y every $18 */
#define ReverseStep           0xFF

/* The body. */
#define BodyFrameTime         0x10   /* frames per body frame - 1; while writhing: WrithingFrameTime */
#define WrithingFrameTime     6
#define BodyFrameMask         0x03
#define BodyRows              2
#define BodyColumns           3
#define BodyTopY              0x57
#define BodyLeftX             0x74
#define BodyAttributes        0x03   /* sprite palette 3; while the head timer runs, its low bits */

/* Scratch bytes. */
#define SpriteAttrs   Tmp[0x03]
#define DeadNecks     Tmp[0x00]   /* the dead neck mask, then the count of its bits */
#define BodyRow       Tmp[0x06]
#define BodyColumn    Tmp[0x07]

/* ------------------------------------------------------------------------------------------------
 * Gleeok_WriteHeadOrBaseSpriteAndCheckCollisions  bank 4 $A6CB
 *                                                   asm:Gleeok_WriteHeadOrBaseSpriteAndCheckCollisions
 * Draws a Gleeok head or neck base in a fixed front sprite record, then checks its collisions.
 *
 * The records are among the first $10, drawn in front of every other sprite, Link included.
 */
void Gleeok_WriteHeadOrBaseSpriteAndCheckCollisions(u8 tile /*A*/, u8 segment /*X*/)  /* clobbers X */
{
    SpriteAttrs = HeadBaseAttributes;
    u8 record = GleeokCurNeck << 3;
    if (segment != Head_Id)
        record += BaseRecordsOffset;
    Anim_WriteSpecificSprite(tile, segment, record);
    Gleeok_CheckSegmentCollisions(segment);
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_DrawNeckAndCheckCollisions  bank 4 $A6E5                  asm:Gleeok_DrawNeckAndCheckCollisions
 * Draws the current neck from the head (slot 5) down to the base (slot 1) and checks collisions.
 *
 * The loop runs through Gleeok_CheckSegmentCollisions; it stops early when the head is cut off: the rest
 * of the neck is not drawn that frame.
 */
void Gleeok_DrawNeckAndCheckCollisions(void)  /* clobbers X */
{
    Gleeok_DrawSegmentAndCheckCollisions(Head_Id);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_DrawSegmentAndCheckCollisions  bank 4 $A6E7            asm:Gleeok_DrawSegmentAndCheckCollisions
 * Loop entry: draws the segment in slot X (tile $DC for the head, $DA for the others).
 *
 * A middle segment takes a rolling sprite record: behind Link, the heads and the bases.
 */
void Gleeok_DrawSegmentAndCheckCollisions(u8 segment /*X*/)  /* clobbers X */
{
    u8 tile = segment == Head_Id ? HeadTile : NeckTile;
    if (segment == Head_Id || segment == Base_Id) {
        Gleeok_WriteHeadOrBaseSpriteAndCheckCollisions(tile, segment);
        return;
    }
    Anim_WriteLevelPaletteSprite(tile, segment);
    Gleeok_CheckSegmentCollisions(segment);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_CheckSegmentCollisions  bank 4 $A6FA                          asm:Gleeok_CheckSegmentCollisions
 * Checks the head (slot 5) or base (slot 1) against Link and his weapons; handles a cut-off head.
 *
 * The middle segments are neither hit nor harm Link. A shove means a sword-type hit landed (the only type
 * the mask lets through): the body writhes. The head harms Link with type 0's damage ($60/256 of a
 * heart: slot 5's type is 0), the base with 1 heart. Each cut head and each cancelled base death is
 * still counted as a kill by the damage code. The boss dies when as many necks are dead as it had.
 */
void Gleeok_CheckSegmentCollisions(u8 segment /*X*/)  /* clobbers X */
{
    if (segment == Head_Id || segment == Base_Id) {
        u8 unused_y = Unused;                /* Y is only handed back */
        Collision_CheckMonsterVsWeaponsAndLink(&segment, &unused_y);
        if (ObjShoveDir[segment] != Dir_None) {
            GleeokAnimationTimer = WrithingSteps;
            Gleeok_WrithingCounter = WrithingSteps;
        }
        Shove_Reset(segment);                /* no knockback for Gleeok */

        if (segment == Base_Id) {
            /* asm:Gleeok_CheckSegmentCollisions@ResetMetastate: the base cannot die. Its HP stays low,
             * so any later hit as strong "kills" it again. */
            Obj_ResetMetastate(segment);
        } else {
            Sample_PlayBossHitCryIfHit(segment);
            if (ObjMetastate[segment] != Metastate_Normal) {
                /* The head is cut off. The next head hit has this HP. */
                ObjHP[segment] = NextHeadHp;
                if (segment == Head_Id) {    /* always */
                    u8 flying_index = GleeokCurNeck + FlyingHead_Id0;
                    ObjUninitialized[flying_index] = 0xFF;      /* Gleeok_InitFlyingHead runs first */
                    ObjX[flying_index] = ObjX[Head_Id];
                    ObjY[flying_index] = ObjY[Head_Id];
                    ObjType[flying_index] = FlyingGleeokHead;
                }

                /* asm:Gleeok_CheckSegmentCollisions@HideNeckSprites */
                u8 record = GleeokCurNeck << 3;
                Sprites[record] = HiddenSpriteY;
                Sprites[record + BaseRecordsOffset] = HiddenSpriteY;
                GleeokDeadNeckMask |= Util_BitMasks[GleeokCurNeck];
                DeadNecks = GleeokDeadNeckMask;
                u8 dead_count = 0;
                for (u8 k = NeckCount; k != 0; k--) {
                    dead_count += DeadNecks & 1;
                    DeadNecks >>= 1;
                }
                DeadNecks = dead_count;

                if ((u8)(ObjType[1] - GleeokTypeBase) != DeadNecks) {
                    Obj_ResetMetastate(segment);    /* the loop ends here: the rest is not drawn */
                    return;
                }

                /* asm:Gleeok_CheckSegmentCollisions@BossDied: the heads and bases blanked; slot 1 dies,
                 * slots 2-$0A (the flying heads) are emptied. */
                Sprite_WriteBlankPrioritySprites();
                Sample_PlayBossDeathCry();
                ObjMetastate[1] = BossDyingMetastate;
                for (u8 slot = 2; slot <= LastClearedSlot_Id; slot++)
                    ObjType[slot] = 0;
                return;
            }
        }
    }

    /* asm:Gleeok_CheckSegmentCollisions@NextLoopSegment */
    segment--;
    if (segment < Base_Id)
        return;                              /* inlined here: asm:Gleeok_MoveHead_Return */
    Gleeok_DrawSegmentAndCheckCollisions(segment);
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_MoveHead  bank 4 $A7A4                                                    asm:Gleeok_MoveHead
 * Moves the attached head (slot 5) of the current neck one step of its weaving pattern.
 *
 * 1 pixel in X and 1 in Y per move, a move every 4 frames. Every 4th move both direction counters step:
 * X reverses at $0C, Y at 6; they start at 6 and 3, so the first reversals come after half the span.
 */
void Gleeok_MoveHead(void)
{
    if (Gleeok_CurHeadDelay != 0) {
        Gleeok_DecHeadDelay();
        return;
    }
    ObjX[Head_Id] = Gleeok_ChangeCoordinateBySpeedFlag(ObjX[Head_Id], Gleeok_CurHeadSpeedFlagX == 0);
    ObjY[Head_Id] = Gleeok_ChangeCoordinateBySpeedFlag(ObjY[Head_Id], Gleeok_CurHeadSpeedFlagY == 0);

    if (++Gleeok_CurHeadDirChangeCounter < MovesPerDirStep)
        return;
    Gleeok_CurHeadDirChangeCounter = 0;
    if (++Gleeok_CurHeadDirCounterH >= DirCounterHReverse) {
        Gleeok_CurHeadDirCounterH = 0;
        Gleeok_CurHeadSpeedFlagX ^= ReverseStep;
    }
    if (++Gleeok_CurHeadDirCounterV >= DirCounterVReverse) {
        Gleeok_CurHeadDirCounterV = 0;
        Gleeok_CurHeadSpeedFlagY ^= ReverseStep;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_MoveHead_Return  bank 4 $A7FA                                      asm:Gleeok_MoveHead_Return
 * Shared return of Gleeok_MoveHead and of the segment loop in Gleeok_CheckSegmentCollisions.
 */
void Gleeok_MoveHead_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_DecHeadDelay  bank 4 $A7FB                                            asm:Gleeok_DecHeadDelay
 * Counts down the head's start delay by one move instead of moving it (part of Gleeok_MoveHead).
 */
void Gleeok_DecHeadDelay(void)
{
    Gleeok_CurHeadDelay--;
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_ChangeCoordinateBySpeedFlag  bank 4 $A7FF                asm:Gleeok_ChangeCoordinateBySpeedFlag
 * Adds 1 to A or subtracts 1 from it, according to a step flag.
 *
 * step_plus = Z as the caller's load of the flag left it: true (flag 0) adds.
 */
u8 Gleeok_ChangeCoordinateBySpeedFlag(u8 coordinate /*A*/, bool step_plus /*Z*/)
{
    return step_plus ? coordinate + 1 : coordinate - 1;
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_DecAnimTimerAndDrawBody  bank 4 $A81F                      asm:Gleeok_DecAnimTimerAndDrawBody
 * Body animation timer still running: count it down and draw the current frame.
 */
void Gleeok_DecAnimTimerAndDrawBody(void)  /* clobbers X */
{
    GleeokAnimationTimer--;
    Gleeok_WriteBodySprites();
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_DrawBody  bank 4 $A825                                                    asm:Gleeok_DrawBody
 * Animates and draws Gleeok's body: 6 sprites in 2 rows of 3 at a fixed place.
 *
 * A frame lasts $11 frames, 7 while writhing (6 reloads after a hit).
 */
void Gleeok_DrawBody(void)  /* clobbers X */
{
    if (GleeokAnimationTimer != 0) {
        Gleeok_DecAnimTimerAndDrawBody();
        return;
    }
    u8 time = BodyFrameTime;
    if (Gleeok_WrithingCounter != 0) {
        Gleeok_WrithingCounter--;
        time = WrithingFrameTime;
    }
    GleeokAnimationTimer = time;
    GleeokBodyAnimationFrame = (GleeokBodyAnimationFrame + 1) & BodyFrameMask;
    Gleeok_WriteBodySprites();               /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Gleeok_WriteBodySprites  bank 4 $A844                                    asm:Gleeok_WriteBodySprites
 * Writes the six body sprites of the current animation frame (second entry of Gleeok_DrawBody).
 *
 * X $74-$84, Y $57 and $67, in rolling sprite records. The tiles are read from Gleeok_BodyTiles0 on
 * (the three tables as one). While the shared head timer runs, the palette is its low two bits: the body
 * flashes.
 */
void Gleeok_WriteBodySprites(void)  /* clobbers X */
{
    BodyRow = 0;
    u8 tile_index = Gleeok_BodyTileOffsets[GleeokBodyAnimationFrame];
    do {
        BodyColumn = 0;
        do {
            u8 record = Sprite_RollingOffsets[RollingSpriteIndex];
            Sprites[record] = (u8)(BodyRow << 4) + BodyTopY;
            Sprites[record + 1] = Gleeok_BodyTiles0[tile_index];
            u8 head_timer = ObjInvincibilityTimer[Head_Id];
            Sprites[record + 2] = (head_timer != 0 ? head_timer : BodyAttributes) & BodyAttributes;
            Sprites[record + 3] = (u8)(BodyColumn << 3) + BodyLeftX;
            tile_index++;
            Sprite_CycleCurIndex();
        } while (++BodyColumn < BodyColumns);
    } while (++BodyRow < BodyRows);
}

/* bank4/aquamentus.c: asm/bank4/aquamentus.asm as pseudo-C.
 *
 * Aquamentus (type $3D), the dragon at the right of its room: it paces left and right 1 pixel every 8
 * frames between X $87 and $C8, breathes volleys of three fireballs that fan out, and opens its mouth for
 * the last $20 frames before each volley. Also the boss cry and shove reset it shares with Moldorm, and a
 * one-sprite writer for bosses.
 */
#include "../zelda.h"

/* Pacing: ObjGridOffset holds the pixels left in the current leg. */
#define LegLengthMask        0x0F    /* (Random AND $0F) OR 7: a leg of 7 or $F pixels */
#define LegLengthMin         0x07
#define LegDirBit            0x01    /* Random bit 0: 0 right, 1 left (ObjDir = bit + 1) */
#define MoveFrameMask        0x07    /* it moves on frames whose low 3 bits are 0 */
#define PaceLeftLimit        0x88    /* found left of this: put here, facing right */
#define PaceRightLimit       0xC8    /* found here or right: put at PaceRightLimit - 1, facing left */
#define BounceLegLength      7

/* Volleys. */
#define VolleyDelayBits      0x70    /* next volley in Random OR $70 frames: $70-$7F or $F0-$FF */
#define FireballStepNone     0x00
#define FireballStepDown     0x01
#define FireballStepUp       0xFF
#define SpreadFrameBit       0x01    /* the spread moves the fireballs on even frames */
#define FireballYStep        (&Aquamentus_ObjFireballOffset)   /* per fireball slot (ram.h has one byte) */

/* Drawing: six sprites, 3 columns of 8 pixels by 2 rows of 16; 6 tiles per animation frame. */
#define AnimFrameBit         0x10    /* frame 0 while FrameCounter bit 4 is set, else frame 1 */
#define LastTileOfFrame0     5
#define LastTileOfFrame1     0x0B
#define LastSprite           5
#define FlashPaletteMask     0x03    /* attributes (invincibility timer AND 3) XOR 3: palette 3 when 0 */
#define MouthOpenTile        0xC0    /* replaces the face tile (the table's first entry) ... */
#define MouthOpenTime        0x20    /* ... while ObjTimer is below this */

/* Scratch bytes of the drawing. */
#define SpriteX        Tmp[0x00]
#define SpriteY        Tmp[0x01]
#define SpriteAttrs    Tmp[0x03]
#define TileIndex      Tmp[0x0A]    /* the current tile in Aquamentus_Tiles */
#define SpriteIndex    Tmp[0x0B]    /* the sprite 0-5 being written */

/* ------------------------------------------------------------------------------------------------
 * Aquamentus_Update  bank 4 $9786                                                asm:Aquamentus_Update
 * Updates Aquamentus for one frame: move, shoot, draw, check collisions, cry when hit or killed.
 *
 * With the clock it neither moves nor shoots, and the fireballs in flight stop spreading.
 */
void Aquamentus_Update(u8 aquamentus_index /*X*/)  /* clobbers X */
{
    if (InvClock == 0) {
        Aquamentus_Move(aquamentus_index);
        aquamentus_index = Aquamentus_Shoot(aquamentus_index);
    }
    Aquamentus_Draw(aquamentus_index);
    u8 unused_y = Unused;                    /* Y is only handed back */
    Collision_CheckMonsterVsWeaponsAndLink(&aquamentus_index, &unused_y);
    Sample_PlayBossHitCryIfHit(aquamentus_index);
    Obj_PlayBossDeathCryAndResetShove(aquamentus_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Obj_PlayBossDeathCryAndResetShove  bank 4 $979A                 asm:Obj_PlayBossDeathCryAndResetShove
 * Plays the boss death cry if the monster is dying (ObjMetastate <> 0) and cancels any knockback.
 *
 * Also called by Moldorm. Run every frame, it means the boss is never knocked back.
 */
void Obj_PlayBossDeathCryAndResetShove(u8 boss_index /*X*/)
{
    Sample_PlayBossDeathCryIfDying(boss_index);
    Shove_Reset(boss_index);
}

/* ------------------------------------------------------------------------------------------------
 * Aquamentus_Move  bank 4 $97A2                                                    asm:Aquamentus_Move
 * Paces Aquamentus left or right: 1 pixel every 8 frames, in legs of 7 or $F pixels.
 *
 * A new leg takes Random once: its length and direction; nothing moves that frame. On a move frame, found
 * left of PaceLeftLimit or at PaceRightLimit and beyond, it is put back inside, turned, and given a new
 * 7-pixel leg whose first step is taken at once: X $87 and $C8 are reached before the correction.
 */
void Aquamentus_Move(u8 aquamentus_index /*X*/)
{
    u8 pixels_left = ObjGridOffset[aquamentus_index];
    if (pixels_left == 0) {
        u8 roll = Random[aquamentus_index];
        ObjGridOffset[aquamentus_index] = (roll & LegLengthMask) | LegLengthMin;
        ObjDir[aquamentus_index] = (roll & LegDirBit) + 1;     /* Dir_Right or Dir_Left */
        return;
    }

    if ((FrameCounter & MoveFrameMask) != 0)
        return;

    u8 x = ObjX[aquamentus_index];
    if (x < PaceLeftLimit) {
        ObjX[aquamentus_index] = PaceLeftLimit;
        ObjDir[aquamentus_index] = Dir_Right;
        ObjGridOffset[aquamentus_index] = BounceLegLength;
    } else if (x >= PaceRightLimit) {
        ObjX[aquamentus_index] = PaceRightLimit - 1;
        ObjDir[aquamentus_index] = Dir_Left;
        ObjGridOffset[aquamentus_index] = BounceLegLength;
    }

    /* +1 right, -1 left. */
    ObjX[aquamentus_index] += Aquamentus_StepsX[(u8)(ObjDir[aquamentus_index] - 1)];
    ObjGridOffset[aquamentus_index]--;
}

/* ------------------------------------------------------------------------------------------------
 * Aquamentus_Shoot  bank 4 $97EF                                                  asm:Aquamentus_Shoot
 * Fires a volley of three fireballs when ObjTimer runs out; otherwise spreads the fireballs in flight.
 *
 * Each fireball aims at Link by itself (Fireball_Update); here the lower one moves down and the upper
 * one up 1 pixel every second frame, which fans the volley out. With no free slot Fireball_Shoot hands
 * back slot 0, and the step is written for slot 0. The spread moves every type $55 object of the room,
 * whoever shot it.
 */
u8 Aquamentus_Shoot(u8 aquamentus_index /*X*/)  /* returns X */
{
    if (ObjTimer[aquamentus_index] != 0) {
        /* asm:Aquamentus_Shoot@SpreadOutFireballs: every slot from LastMonster_Id down to 0. */
        for (s8 slot = LastMonster_Id; slot >= 0; slot--) {
            if (ObjType[slot] != Fireball)
                continue;
            if (FrameCounter & SpreadFrameBit)
                continue;
            ObjY[slot] += FireballYStep[slot];
        }
        return CurObjIndex;
    }

    ObjTimer[aquamentus_index] = Random[aquamentus_index] | VolleyDelayBits;

    u8 fireball_index;
    Fireball_ShootType55(&aquamentus_index, &fireball_index);    /* the middle one */
    FireballYStep[fireball_index] = FireballStepNone;
    Fireball_ShootType55(&aquamentus_index, &fireball_index);    /* the lower one */
    FireballYStep[fireball_index] = FireballStepDown;
    Fireball_ShootType55(&aquamentus_index, &fireball_index);    /* the upper one */
    FireballYStep[fireball_index] = FireballStepUp;
    return aquamentus_index;
}

/* ------------------------------------------------------------------------------------------------
 * Fireball_ShootType55  bank 4 $982F                                          asm:Fireball_ShootType55
 * Creates a fireball of type $55 at the shooter's position (X+4, Y) if a monster slot is free.
 *
 * *fireball_index = its slot, or 0 when no slot was free.
 */
void Fireball_ShootType55(u8 *shooter_index /*X in-out*/, u8 *fireball_index /*Y*/)
{
    Fireball_Shoot(Fireball, shooter_index, fireball_index);
}

/* ------------------------------------------------------------------------------------------------
 * Aquamentus_Draw  bank 4 $984C                                                    asm:Aquamentus_Draw
 * Draws Aquamentus as six sprites (3 columns of 8 pixels, 2 rows of 16), animated every $10 frames.
 *
 * Sprites 5 down to 0, each at its offset from the object's position. The face tile is drawn with the
 * mouth open while ObjTimer < MouthOpenTime. While the invincibility timer runs, the palette bits cycle
 * with it and the body flashes.
 */
void Aquamentus_Draw(u8 aquamentus_index /*X*/)
{
    TileIndex = (FrameCounter & AnimFrameBit) ? LastTileOfFrame0 : LastTileOfFrame1;
    SpriteIndex = LastSprite;
    do {
        u8 sprite = SpriteIndex;
        SpriteX = ObjX[aquamentus_index] + Aquamentus_SpriteOffsetsX[sprite];
        SpriteY = ObjY[aquamentus_index] + Aquamentus_SpriteOffsetsY[sprite];
        SpriteAttrs = (ObjInvincibilityTimer[aquamentus_index] & FlashPaletteMask) ^ FlashPaletteMask;

        u8 tile = Aquamentus_Tiles[TileIndex];
        bool face_tile = tile == Aquamentus_Tiles[0];
        if (face_tile && ObjTimer[aquamentus_index] < MouthOpenTime)
            tile = MouthOpenTile;
        Sprite_WriteBossSprite(tile);

        TileIndex--;
        SpriteIndex--;
    } while ((s8)SpriteIndex >= 0);
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_WriteBossSprite  bank 4 $9893                                      asm:Sprite_WriteBossSprite
 * Writes one sprite of a boss at the next rolling sprite record and advances the record index.
 *
 * SpriteX, SpriteY, SpriteAttrs: the sprite's place and attributes.
 */
void Sprite_WriteBossSprite(u8 tile /*A*/)
{
    u8 record = Sprite_RollingOffsets[RollingSpriteIndex];
    Sprites[record + 1] = tile;
    Sprites[record + 3] = SpriteX;
    Anim_EndWriteSprite(SpriteY, record);     /* Y coordinate and attributes, then the next record */
}

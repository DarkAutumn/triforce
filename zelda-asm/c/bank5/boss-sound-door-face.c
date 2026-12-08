/* bank5/boss-sound-door-face.c: asm/bank5/boss-sound-door-face.asm as pseudo-C.
 *
 * The looping boss roar heard in dungeon rooms near a living boss, and the helper that copies one door face
 * tile into the dynamic transfer buffer. (The 174 bytes of $FF filler between them are not code.)
 */
#include "../zelda.h"

/* Scratch bytes. */
#define RoomFlagsPtr    0x00        /* [00:01]: the level's room flags (RoomFlags_Get) */
#define FacePtr         0x02        /* [02:03]: the door face's tiles */
#define TilesLeft       Tmp[0x04]   /* tiles left in this record */
#define PassageTile     Tmp[0x07]   /* index of the next passage tile, 0-3 */
#define DoorDirIndex    Tmp[0x09]   /* the door's direction index */

/* The roar. */
#define KillState_Mask      0xC0    /* room flags bits 7-6: the kills state */
#define KillState_AllDead   0xC0
#define RoarIndexMask       0x60    /* LevelBlockAttrsE bits 6-5: the room's roar */
#define RoarIndexShift      5
#define SampleLoop          0x80    /* with the sample bit: loop it */
#define Effect_SilenceSample 0x80   /* EffectRequest bit 7: silence the sample and tune channel 1 */

/* ------------------------------------------------------------------------------------------------
 * Sample_SetBossRoarUW  bank 5 $9328                                         asm:Sample_SetBossRoarUW
 * Starts a dungeon room's looping boss roar, or silences it when the boss is dead or it has none.
 *
 * The boss is dead when the boss room's flags say "all dead" (written when that room is left). A roar
 * index 1-3 in the room's attribute E requests sample $10, $20 or $40, looping, in place of any other
 * sample request of the frame. Called once per room when play mode begins in a dungeon.
 */
void Sample_SetBossRoarUW(void)
{
    u8 room_id;
    RoomFlags_Get(&room_id);
    u8 boss_room_flags = MEM[(u16)(W16(RoomFlagsPtr) + LevelInfo_BossRoomId)];
    if ((boss_room_flags & KillState_Mask) != KillState_AllDead) {
        u8 roar_index = (LevelBlockAttrsE[RoomId] & RoarIndexMask) >> RoarIndexShift;
        u8 sample = Sample_BossRoarRequests[roar_index];
        if (sample != 0) {
            SampleRequest = sample | SampleLoop;
            return;
        }
    }
    Sfx_Play(Effect_SilenceSample);
}

/* ------------------------------------------------------------------------------------------------
 * Door_WriteFaceTileHorizontally  bank 5 $9400                     asm:Door_WriteFaceTileHorizontally
 * Copies one tile of a door face to the dynamic transfer buffer, reading the face row by row.
 *
 * The face's tiles are stored column by column; Door_PassageTileIndexes gives, from the base of the door's
 * side plus PassageTile, the offset of each passage tile in row order. Hands back buf_offset + 1; returns
 * true (Z) when TilesLeft has counted down to 0: the record is complete.
 */
bool Door_WriteFaceTileHorizontally(u8 buf_offset /*X*/, u8 *next_offset /*X*/)  /* returns Z */
{
    u8 index = Door_PassageTileIndexBases[DoorDirIndex] + PassageTile;
    u8 tile_offset = Door_PassageTileIndexes[index];
    DynTileBuf[buf_offset] = MEM[(u16)(W16(FacePtr) + tile_offset)];
    *next_offset = buf_offset + 1;
    PassageTile++;
    TilesLeft--;
    return TilesLeft == 0;
}

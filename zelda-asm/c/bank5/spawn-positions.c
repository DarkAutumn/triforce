/* bank5/spawn-positions.c: src/bank5/spawn-positions.asm as pseudo-C.
 *
 * Where the objects made on room entry start: the nine in-room spawn spots of the monsters, the four cellar
 * Keese, the cave person; and the test that keeps a spawn off blocked tiles and away from Link (monsters
 * walking in from the screen edge take its second half). Nothing here is random: the spots depend on Link's
 * entry direction, SpawnCycle (kept from room to room) and which spots are safe.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define MonsterListId   Tmp[0x02]   /* the room's monster list id (Room_EnterCommon) */
#define SpotListPtr     0x06        /* [06:07]: the spot list for Link's direction */

#define MonstersFromEdges   0x08    /* RoomAttrsF bit 3, overworld */
#define FirstSpawnSlot      1
#define LastSpawnSlot       9
#define SpotCount           9       /* each list has 9 spots */
#define SpotRowMask         0xF0    /* spot byte: high nibble = row, low nibble = column */
#define SpotYOffset         0x0D    /* Y = row * $10 + $0D */

/* Cellars and caves. */
#define CellarKeeseCount    4
#define LastCaveSlot        8       /* slots 1-8 emptied */
#define CaveIndexShift      2       /* LevelBlockAttrsB bits 7-2: the cave index */
#define CaveIndexMask       0x3F
#define FirstPersonCave     0x10    /* the persons' caves are $10 and up */
#define SignBit             0x80

/* Spawn distance. */
#define SpawnDistance       0x22    /* closer than this on both axes: too close to Link */

/* ------------------------------------------------------------------------------------------------
 * Spawn_AssignPositions  bank 5 $896E                                           asm:Spawn_AssignPositions
 * Gives the objects made on room entry their start positions (spawn spots, cellar Keese, cave person).
 *
 * The room's types are in ObjType already. In-room spots, unless the list id is 0 or Zelda, the room makes no
 * monsters, or (overworld) its monsters walk in from the screen edges: one of four 9-spot lists, by the
 * direction Link faces (0 right, 1 left, 2 down, 3 up), walked cyclically from SpawnCycle, which is kept for
 * the next room. Slots 1-9 all get a spot, whatever the count; an unsafe spot (Spawn_IsSafeSpot) is skipped
 * without moving on to the next slot, so slots can share a spot (and the loop would not end if none were
 * safe). Then, in a cellar (mode 9), four blue Keese in slots 1-4; in a cave (modes $B, $C), slots 1-8
 * emptied and the cave person in slot 1: type $6A + cave index - $10.
 */
void Spawn_AssignPositions(void)
{
    u8 spot_index = RoomObjCount;       /* 0 whenever the cellar code below is reached */

    if (MonsterListId != 0 && MonsterListId != Zelda
        && !(CurLevel == Level_Overworld && (RoomAttrsF & MonstersFromEdges))
        && RoomObjCount != 0) {
        u8 dir_index = 0;
        for (u8 dir = ObjDir[Link_Id]; !(dir & 1); dir >>= 1)
            dir_index++;
        Tmp[SpotListPtr] = Spawn_PosListAddrsLo[dir_index];
        Tmp[SpotListPtr + 1] = Spawn_PosListAddrsHi[dir_index];

        /* Slots 1-9, from where the previous room stopped in the list. */
        spot_index = SpawnCycle;
        u8 slot = FirstSpawnSlot;
        do {
            u8 spot = MEM[(u16)(W16(SpotListPtr) + spot_index)];
            ObjX[slot] = spot << 4;
            ObjY[slot] = (spot & SpotRowMask) + SpotYOffset;
            if (!Spawn_IsSafeSpot(slot, spot_index, &spot_index))
                slot++;                 /* safe: on to the next slot; unsafe: this slot tries the next spot */
            if (++spot_index >= SpotCount)
                spot_index = 0;
        } while (slot <= LastSpawnSlot);
        SpawnCycle = spot_index;
    }

    if (GameMode == Mode_Cellar) {
        for (s8 i = CellarKeeseCount - 1; i >= 0; i--) {
            ObjType[FirstSpawnSlot + i] = BlueKeese;
            ObjX[FirstSpawnSlot + i] = Mode9Cellar_KeeseXs[i];
            /* Indexed by the spot index instead of i: the caller zeroes the list id and the count in a
             * cellar, so it is 0 here and every Keese gets $9D. */
            ObjY[FirstSpawnSlot + i] = Mode9Cellar_KeeseYs[spot_index];
        }
        return;
    }
    if (GameMode != Mode_Cave && GameMode != Mode_ShortcutStairs)
        return;

    for (u8 slot = FirstSpawnSlot; slot <= LastCaveSlot; slot++)
        ObjType[slot] = 0;
    u8 person = ((LevelBlockAttrsB[RoomId] >> CaveIndexShift) - FirstPersonCave) & CaveIndexMask;
    ObjType[FirstSpawnSlot] = FirstCavePerson + person;
}

/* ------------------------------------------------------------------------------------------------
 * Spawn_IsSafeSpot  bank 5 $8A04                                                     asm:Spawn_IsSafeSpot
 * Tests whether an object may spawn where it is: walkable tile, and not close to Link.
 *
 * Returns true (C) when not safe: the tile under the object (Tile_GetUnderObj, left in ObjCollidedTile) is
 * RoomFirstUnwalkableTile or above, or Spawn_IsFarFromLink finds it too close. The spot index is kept.
 */
bool Spawn_IsSafeSpot(u8 obj_index /*X*/, u8 spot_index /*Y*/, u8 *kept_spot_index /*Y*/)
{
    *kept_spot_index = spot_index;      /* saved and restored around the call */
    Tile_GetUnderObj(obj_index);
    if (ObjCollidedTile[obj_index] >= RoomFirstUnwalkableTile)
        return true;                    /* inlined here: asm:Spawn_ReturnUnsafe */
    return Spawn_IsFarFromLink(obj_index);      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Spawn_IsFarFromLink  bank 5 $8A13                                               asm:Spawn_IsFarFromLink
 * Tests whether an object is far enough from Link to spawn.
 *
 * Returns true (C) when too close: |Link X - X| < $22 and |Link Y - Y| < $22. Each difference is an 8-bit
 * subtraction made positive, so it wraps: a real distance of $DF or more reads as $21 or less. The entry for
 * monsters walking in from the screen edge.
 */
bool Spawn_IsFarFromLink(u8 obj_index /*X*/)
{
    u8 dx = ObjX[Link_Id] - ObjX[obj_index];
    if (Math_Abs(dx, dx & SignBit) >= SpawnDistance)
        return false;
    u8 dy = ObjY[Link_Id] - ObjY[obj_index];
    if (Math_Abs(dy, dy & SignBit) < SpawnDistance)
        return true;                    /* inlined here: asm:Spawn_ReturnUnsafe */
    return false;
}

/* ------------------------------------------------------------------------------------------------
 * Spawn_ReturnUnsafe  bank 5 $8A2D                                                 asm:Spawn_ReturnUnsafe
 * Shared "not safe" exit of the two tests above: returns C set.
 */
bool Spawn_ReturnUnsafe(void)
{
    return true;
}

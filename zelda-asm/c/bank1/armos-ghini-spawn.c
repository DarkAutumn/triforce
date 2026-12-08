/* bank1/armos-ghini-spawn.c: src/bank1/armos-ghini-spawn.asm as pseudo-C (code bank 1).
 *
 * Overworld: Link walking into an armos statue square wakes an Armos; walking into a gravestone square
 * releases a flying Ghini. No RNG and no count: a gravestone can be touched again once its Ghini has moved.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define SquareX         Tmp[0x00]
#define SquareY         Tmp[0x01]
#define TouchedTile     Tmp[0x02]    /* counts up through the candidates; ends as the matched tile */
#define NewSlot         Tmp[0x03]

#define FirstGravestoneTile 0xBC     /* $BC-$BF: gravestone square (a Ghini) */
#define FirstArmosTile      0xC0     /* $C0-$C3: armos square (an Armos) */
#define SquareTiles         8        /* the two squares' tiles */
#define TileColumnMask      0x03     /* a square's tiles t, t+1 are its left column, t+2, t+3 its right one */
#define RightColumn         2
#define TileRowBit          0x01     /* t+1, t+3: the bottom row */
#define HalfSquare          8
#define SquareMask          0xF0
#define FlyingGhini         0x22
#define FadeInTime          0x3F

/* ------------------------------------------------------------------------------------------------
 * Spawn_CheckTouchedArmosOrGravestone  bank 1 $A223                asm:Spawn_CheckTouchedArmosOrGravestone
 * Wakes an Armos or releases a flying Ghini when Link walks into an armos or gravestone square.
 *
 * Runs on the overworld when Link's move is blocked by the tile in ObjCollidedTile, on a grid point with a
 * direction held. The monster goes exactly on the touched square, in the highest free monster slot, fading
 * in for FadeInTime frames. Nothing is made with no free slot, when that slot is flagged initialized (a slot
 * freed by zeroing only its type), or when another slot holds an object at the same spot (the monster
 * still fading in). The free slot's X and Y are written even then. Returns Link_Id (X).
 */
u8 Spawn_CheckTouchedArmosOrGravestone(void)  /* returns X */
{
    if (ObjGridOffset[Link_Id] != 0 || ObjInputDir[Link_Id] == Dir_None)
        return Link_Id;

    TouchedTile = FirstGravestoneTile - 1;
    bool found = false;
    for (int i = 0; i < SquareTiles && !found; i++)
        found = ObjCollidedTile[Link_Id] == ++TouchedTile;
    if (!found) {
        TouchedTile++;                      /* the asm counts once more before it gives up */
        return Link_Id;
    }

    /* The touched square's corner, from Link's position. */
    SquareX = ObjX[Link_Id];
    SquareY = ObjY[Link_Id];
    if (ObjDir[Link_Id] & Dir_Vertical) {
        u8 x = SquareX;
        if ((TouchedTile & TileColumnMask) < RightColumn)
            x += HalfSquare;
        SquareX = x & SquareMask;
    } else if (!(TouchedTile & TileRowBit)) {
        SquareY += HalfSquare;
    }

    u8 type_seen, free_slot;
    if (!Obj_FindEmptyMonsterSlot(&type_seen, &free_slot))
        return Link_Id;
    u8 slot = EmptyMonsterSlot;

    u8 dir_index;
    Dir_GetOpposite(ObjDir[Link_Id], &dir_index);
    ObjX[slot] = SquareX + Spawn_TouchedSquareOffsetsX[dir_index];
    ObjY[slot] = SquareY + Spawn_TouchedSquareOffsetsY[dir_index];
    if (ObjUninitialized[slot] == 0)
        return Link_Id;

    /* A monster already fading in at that spot. */
    NewSlot = slot;
    for (u8 other = LastMonster_Id; other != 0; other--) {
        if (other == NewSlot || ObjX[other] != ObjX[slot] || ObjY[other] != ObjY[slot])
            continue;
        if (ObjType[other] != 0 || ObjUninitialized[other] == 0)
            return Link_Id;
        break;                              /* an empty, uninitialized slot there: make the monster */
    }

    ObjType[slot] = TouchedTile >= FirstArmosTile ? Armos : FlyingGhini;
    Obj_ResetMetastate(slot);
    ObjTimer[slot] = FadeInTime;
    return Link_Id;
}

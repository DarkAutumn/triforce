/* bank7/flute-secret-pond.c: asm/bank7/flute-secret-pond.asm as pseudo-C.
 *
 * The flute secret object ($5E): once the freeze ends it steps SecretColorCycle every 8 frames, recolouring
 * the water (colour 3 of background palette 3) for steps 1-10, making the water walkable at step 10, and
 * at step 11 putting stairs at ($60, $90). Leaving the room runs the cycle backwards first. Also the init
 * tails shared by the tile objects and several monsters.
 *
 * The shared RTS FluteSecret_Return is each early "return" below: inlined here: asm:FluteSecret_Return
 */
#include "../zelda.h"

#define TileObjAttr          (ObjAttr_KeepsDirOnHit | ObjAttr_SelfChecked)
#define PondCycleDone        0x0C     /* SecretColorCycle from here: nothing to do */
#define PondStepFrameMask    0x07     /* a step on one frame in 8 ... */
#define PondStepFrame        0x04     /* ... the one with FrameCounter & 7 = 4 */
#define PondStep_Stairs      0x0B
#define PondStep_Walkable    0x0A
#define PaletteRecordSize    8        /* FluteSecret_WaterPaletteTransferBuf, with its end marker */
#define PondColorByte        6        /* the record's last colour, colour 3 of the palette */
#define PondFirstUnwalkable  0x99     /* the water tiles below it become walkable */
#define PondStairsX          0x60
#define PondStairsY          0x90
#define PondReverseFrameBit  0x04     /* backwards: a step on each frame with this bit set */

/* ------------------------------------------------------------------------------------------------
 * Obj_InitTileObjOrItem  bank 7 $FECA                                           asm:Obj_InitTileObjOrItem
 * Init of object types $5F-$69 (ladder, dropped item, tile objects): attribute $81, no spawn cloud.
 *
 * The attribute replaces the one Obj_Init copied from Obj_TypeAttributes: the object checks its own
 * collisions and draws itself, and does not turn around after hitting Link.
 */
void Obj_InitTileObjOrItem(u8 obj_index /*X*/)
{
    ObjAttr[obj_index] = TileObjAttr;
    Obj_ResetMetastateAndTimer(obj_index);     /* a branch always taken */
}

/* ------------------------------------------------------------------------------------------------
 * FluteSecret_Init  bank 7 $FED1                                                     asm:FluteSecret_Init
 * Init of the flute secret object ($5E): starts the pond colour cycle at 1.
 *
 * It runs the frame the flute is used (the object loop runs after Link's update); the object's update
 * waits for the end of the freeze.
 */
void FluteSecret_Init(u8 obj_index /*X*/)
{
    SecretColorCycle = 1;
    Obj_ResetMetastateAndTimer(obj_index);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Obj_ResetMetastateAndTimer  bank 7 $FED6                                 asm:Obj_ResetMetastateAndTimer
 * Init tail: clears the object's timer and metastate (no spawn cloud). Also the init routine of Zora, the
 * Wizzrobes, Patra's children and Wallmaster (Obj_Init_JumpTable).
 */
void Obj_ResetMetastateAndTimer(u8 obj_index /*X*/)
{
    ObjTimer[obj_index] = 0;
    Obj_ResetMetastate(obj_index);      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Obj_ResetMetastate  bank 7 $FEDA                                                 asm:Obj_ResetMetastate
 * Init tail: sets ObjMetastate,X = 0, the normal state in which the object's own update routine runs
 * (1-4 are the spawn cloud, $10-$14 the death sparkle).
 *
 * Returns 0.
 */
u8 Obj_ResetMetastate(u8 obj_index /*X*/)
{
    ObjMetastate[obj_index] = Metastate_Normal;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * FluteSecret_Update  bank 7 $FEF4                                                 asm:FluteSecret_Update
 * Update of the flute secret object ($5E): steps the pond cycle every 8 frames, then makes stairs.
 *
 * The stairs appear 81 to 88 frames after the object starts updating; SecretColorCycle is left at $0C.
 * Nothing here depends on the room (Flute_Wield tests it).
 */
void FluteSecret_Update(u8 obj_index /*X*/)
{
    u8 step = SecretColorCycle;
    if (step >= PondCycleDone)
        return;
    if ((FrameCounter & PondStepFrameMask) != PondStepFrame)
        return;
    SecretColorCycle++;
    if (step == PondStep_Stairs) {
        FluteSecret_RevealPondStairs(obj_index);
        return;
    }
    FluteSecret_CuePondPaletteRow(step);   /* falls in, with the step before the increment */
}

/* ------------------------------------------------------------------------------------------------
 * FluteSecret_CuePondPaletteRow  bank 7 $FF0A                           asm:FluteSecret_CuePondPaletteRow
 * Cues the water palette with the colour of cycle step Y; step $0A also makes the water walkable.
 *
 * The record goes at the start of DynTileBuf, over anything cued there this frame. The walkable limit is
 * raised both ways (also backwards through step $0A); nothing here lowers it.
 */
void FluteSecret_CuePondPaletteRow(u8 cycle_step /*Y*/)
{
    for (int i = PaletteRecordSize - 1; i >= 0; i--)
        DynTileBuf[i] = FluteSecret_WaterPaletteTransferBuf[i];
    DynTileBuf[PondColorByte] = FluteSecret_PondCycleColors[cycle_step];
    if (cycle_step == PondStep_Walkable)
        RoomFirstUnwalkableTile = PondFirstUnwalkable;
}

/* ------------------------------------------------------------------------------------------------
 * FluteSecret_RevealPondStairs  bank 7 $FF29                             asm:FluteSecret_RevealPondStairs
 * Moves the flute secret object to X = $60, Y = $90 and turns it into the revealed stairs.
 *
 * Secret_RevealAndFlagStairsObj draws the stairs there, frees the slot, plays the secret tune and flags
 * the room. The place is the same in every room with the secret.
 */
void FluteSecret_RevealPondStairs(u8 obj_index /*X*/)
{
    ObjX[obj_index] = PondStairsX;
    ObjY[obj_index] = PondStairsY;
    Secret_RevealAndFlagStairsObj(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * FluteSecret_ReversePondCycle  bank 7 $FF34                             asm:FluteSecret_ReversePondCycle
 * Runs the pond colour cycle one step backwards; called each frame while leaving the room.
 *
 * SecretColorCycle is nonzero (mode 7 init submode 0 waits here until it is 0). Four steps on, four frames
 * off; the last step (0) restores the original colour.
 */
void FluteSecret_ReversePondCycle(void)
{
    if (!(FrameCounter & PondReverseFrameBit))
        return;
    SecretColorCycle--;
    FluteSecret_CuePondPaletteRow(SecretColorCycle);
}

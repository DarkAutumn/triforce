/* bank1/whirlwind.c: asm/bank1/whirlwind.asm as pseudo-C (code bank 1).
 *
 * The flute's whirlwind on the overworld: summoned toward the next level whose Triforce piece Link has,
 * it crosses the screen left to right at 2 pixels a frame; touching Link it carries him off (the room
 * scrolls right into the level's entrance room), and there another whirlwind sets him down at X = $80.
 * WhirlwindTeleportingState: 0 none, 1 carrying Link away, 2 setting him down.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define LevelMask       Tmp[0x00]    /* the InvTriforce bit of the level being tested */
#define Collided        Tmp[0x06]    /* Link_CheckMonsterTouch's answer */

#define Teleport_None           0
#define Teleport_SettingDown    2
#define WhirlwindSpeed          2    /* pixels a frame */
#define DropOffX                0x80
#define RightEdgeX              0xF0
#define DropOff_Id              0x09 /* the destination room's whirlwind slot, whatever is there */
#define LevelIndexMask          0x07 /* TeleportingLevelIndex & 7 = level - 1 */
#define Dir_Increasing          (Dir_Right | Dir_Up)   /* the flute steps the level up; else down */
#define HiddenSpriteY           0xF8
#define LinkLeftSpriteY         0x48 /* Sprites offsets of Link's records $12 and $13 */
#define LinkRightSpriteY        0x4C
#define WhirlwindAnimTime       1
#define WhirlwindPaletteMask    0x03 /* its palette row is FrameCounter & 3 */
#define WhirlwindFrame          0
#define Uninitialized           0xFF /* ObjUninitialized */
#define Metastate_SpawnCloud    1

/* ------------------------------------------------------------------------------------------------
 * Whirlwind_SetLinkYAndSetUp  bank 1 $A000                                asm:Whirlwind_SetLinkYAndSetUp
 * Moves Link to Y = A, then falls through to set up a whirlwind on that Y in object slot X.
 */
void Whirlwind_SetLinkYAndSetUp(u8 y /*A*/, u8 obj_index /*X*/)
{
    ObjY[Link_Id] = y;
    Whirlwind_SetUp(obj_index);                 /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Whirlwind_SetUp  bank 1 $A002                                                     asm:Whirlwind_SetUp
 * Makes object slot X a whirlwind (type $2E) at the left screen edge on Link's Y.
 *
 * The metastate and ObjUninitialized are left as they are: a slot unused since room entry first plays
 * the spawn cloud.
 */
void Whirlwind_SetUp(u8 obj_index /*X*/)
{
    ObjY[obj_index] = ObjY[Link_Id];
    ObjX[obj_index] = 0;
    ObjType[obj_index] = Whirlwind;
}

/* ------------------------------------------------------------------------------------------------
 * Whirlwind_Update_Full  bank 1 $A018                                         asm:Whirlwind_Update_Full
 * Whirlwind update: moves right 2 pixels per frame, picks Link up, carries him off or drops him.
 *
 * Carrying (Link halted and a teleporting state): Link's X follows; setting down, at DropOffX Link is
 * released and the slot freed on the spot. Otherwise the touch on Link (which fails while he is
 * invincible, stunned, halted, paralyzed or holds the clock) picks him up: no damage, but it passes
 * through Link_HarmByObjType (invincibility timer, help-drop counters zeroed). At RightEdgeX the whirlwind
 * is destroyed, and while it carries Link the game leaves the room (mode 6) for the scroll right.
 */
void Whirlwind_Update_Full(u8 obj_index /*X*/)  /* clobbers X */
{
    bool link_halted = (ObjState[Link_Id] & LinkState_Halted) != 0;
    u8 x = ObjX[obj_index] += WhirlwindSpeed;

    if (link_halted && WhirlwindTeleportingState != Teleport_None) {
        ObjX[Link_Id] = x;
        if (WhirlwindTeleportingState == Teleport_SettingDown && x == DropOffX) {
            ObjState[Link_Id] = 0;
            WhirlwindTeleportingState = Teleport_None;
            ObjType[obj_index] = 0;             /* Whirlwind_Destroy is not called */
            StatusBar_UpdateLinkPositionMarker();
            Whirlwind_Draw(obj_index);
            return;
        }
    } else {
        Link_CheckMonsterTouch(obj_index);
        if (Collided) {
            ObjDir[Link_Id] = Dir_Right;        /* the way the room will scroll */
            ObjShoveDir[Link_Id] = 0;
            ObjShoveDistance[Link_Id] = 0;
            UndergroundExitType = 0;
            ObjState[Link_Id] = LinkState_Halted;
            Sprites[LinkLeftSpriteY] = HiddenSpriteY;
            Sprites[LinkRightSpriteY] = HiddenSpriteY;
            WhirlwindPrevRoomId = Whirlwind_PrevRoomIds[TeleportingLevelIndex & LevelIndexMask];
            WhirlwindTeleportingState++;
        }
    }

    if (ObjX[obj_index] >= RightEdgeX) {
        Whirlwind_Destroy(obj_index);
        if (WhirlwindTeleportingState != Teleport_None)
            Mode5Play_GoToNextMode();
    }
    Whirlwind_Draw(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Whirlwind_Destroy  bank 1 $A08D                                                 asm:Whirlwind_Destroy
 * Frees the whirlwind's object slot and resets its per-slot fields.
 */
void Whirlwind_Destroy(u8 obj_index /*X*/)
{
    ObjType[obj_index] = 0;
    ObjShoveDir[obj_index] = 0;
    ObjShoveDistance[obj_index] = 0;
    ObjTimer[obj_index] = 0;
    ObjState[obj_index] = 0;
    ObjInvincibilityTimer[obj_index] = 0;
    ObjUninitialized[obj_index] = Uninitialized;
    ObjMetastate[obj_index] = Metastate_SpawnCloud;
}

/* ------------------------------------------------------------------------------------------------
 * Whirlwind_Summon  bank 1 $A0A8                                                   asm:Whirlwind_Summon
 * Flute use on the overworld: picks the next destination level and makes a whirlwind.
 *
 * Only in the play mode. The level index steps once, then on the same way until Link has that level's
 * piece (with no piece at all it steps once and nothing comes). It has stepped even when no whirlwind is
 * made: one per room visit, none while one carries Link, and only in a free monster slot.
 */
void Whirlwind_Summon(void)  /* clobbers X */
{
    if (GameMode != Mode_Play)
        return;                                 /* inlined here: asm:Whirlwind_StepLevelIndex_Return */
    Whirlwind_StepLevelIndex();
    LevelMask = Util_BitMasks[TeleportingLevelIndex & LevelIndexMask];

    for (;;) {
        if (InvTriforce == 0)
            return;
        if (InvTriforce & LevelMask)
            break;
        Whirlwind_StepLevelIndex();
        /* The mask rotates with the index: bit 7 wraps to bit 0 going up, bit 0 to bit 7 going down. */
        if (ObjDir[Link_Id] & Dir_Increasing)
            LevelMask = (u8)(LevelMask << 1 | LevelMask >> 7);
        else
            LevelMask = (u8)(LevelMask >> 1 | LevelMask << 7);
    }

    if (IsWhirlwindSummoned || WhirlwindTeleportingState != Teleport_None)
        return;
    u8 type_seen, free_slot;
    if (!Obj_FindEmptyMonsterSlot(&type_seen, &free_slot))
        return;
    IsWhirlwindSummoned++;                      /* room entry clears it with $0300-$051F */
    Whirlwind_SetUp(free_slot);
}

/* ------------------------------------------------------------------------------------------------
 * Whirlwind_StepLevelIndex  bank 1 $A0F5                                   asm:Whirlwind_StepLevelIndex
 * Steps TeleportingLevelIndex: +1 when Link faces right or up, -1 when he faces left or down.
 */
void Whirlwind_StepLevelIndex(void)
{
    TeleportingLevelIndex++;
    if (ObjDir[Link_Id] & Dir_Increasing)
        return;
    TeleportingLevelIndex -= 2;
}

/* ------------------------------------------------------------------------------------------------
 * Whirlwind_StepLevelIndex_Return  bank 1 $A104                     asm:Whirlwind_StepLevelIndex_Return
 * Shared exit of Whirlwind_Summon and Whirlwind_StepLevelIndex.
 */
void Whirlwind_StepLevelIndex_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Whirlwind_Draw  bank 1 $A105                                                       asm:Whirlwind_Draw
 * Draws the whirlwind: one image, palette row cycling every frame.
 */
void Whirlwind_Draw(u8 obj_index /*X*/)  /* clobbers X */
{
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(WhirlwindAnimTime, obj_index);
    Anim_SetSpriteDescriptorAttributes(FrameCounter & WhirlwindPaletteMask);
    Anim_SetObjHFlipForSpriteDescriptor(obj_index);   /* flips with the movement frame */
    Anim_DrawObjectNotMirrored(WhirlwindFrame, obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Whirlwind_InitDropOffAndBeginUpdate  bank 1 $A121              asm:Whirlwind_InitDropOffAndBeginUpdate
 * On starting play in a room: sets up the drop-off if a whirlwind carries Link; then Mode_BeginUpdate.
 *
 * Only the type and position of slot DropOff_Id are written, whatever the room put there; the slot is
 * uninitialized in metastate 1, so the whirlwind plays its spawn cloud first while Link waits at X = 0.
 */
void Whirlwind_InitDropOffAndBeginUpdate(void)  /* clobbers X */
{
    if (WhirlwindTeleportingState != Teleport_None) {
        WhirlwindTeleportingState++;
        ObjState[Link_Id] = LinkState_Halted;
        Whirlwind_SetLinkYAndSetUp(Whirlwind_DropOffYs[TeleportingLevelIndex & LevelIndexMask], DropOff_Id);
    }
    Mode_BeginUpdate();
}

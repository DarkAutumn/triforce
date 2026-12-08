/* bank1/bomb-candle-wield.c: src/bank1/bomb-candle-wield.asm as pseudo-C (code bank 1, run from RAM).
 *
 * Using a bomb or a candle (slots $10 and $11, shared: a bomb's state is $1x, a fire's $2x), the code that
 * puts a new weapon object $10 pixels in front of Link and Link in his item-use state, the room's shortcut
 * or item position, the object slot reset, and the grayscale flash of a bomb blast.
 */
#include "../zelda.h"

/* Scratch bytes: the three offsets Dir_ChooseHorizontalOffset picks from. */
#define Offsets         (&Tmp[0x00]) /* [00] = 0 (neither), [01] right or down, [02] left or up */
#define OffsetAhead     Tmp[0x01]
#define OffsetBack      Tmp[0x02]

#define WeaponStateMask     0xF0
#define BombState_Placed    0x11
#define BombState_Blast     0x13     /* $13 and up: exploding (or a fire): another bomb may be placed */
#define BombState_Major     0x10
#define FireState_Moving    0x21
#define FireQSpeed          0x20     /* half a pixel a frame */
#define FireAnimTime        4
#define Tune0_SetBomb       0x20     /* Tune0Request */
#define Sfx_Flame           0x04     /* Sfx_Play */
#define Candle_Blue         1        /* InvCandle */
#define OffsetBackward      0xF0     /* -$10, whatever the distance */
#define ItemUseAnimTime     1        /* Link's state advances on the next animation tick */

#define PosIndexMask        0x30     /* LevelBlockAttrsF: which of the level's 4 positions */
#define PosIndexShift       4
#define PosYMask            0x0F     /* a position byte: X in the high nibble, Y / $10 in the low one */
#define PosXMask            0xF0
#define NibbleShift         4

#define Uninitialized       0xFF     /* ObjUninitialized */
#define Metastate_SpawnCloud 1

/* The bomb's flash: grayscale on at these ObjTimer values of the blast, off at those. */
#define FlashOn1            0x16
#define FlashOff1           0x12
#define FlashOn2            0x11
#define FlashOff2           0x0D

/* ------------------------------------------------------------------------------------------------
 * Bomb_Wield  bank 1 (RAM) $70DD                                                           asm:Bomb_Wield
 * Places a bomb in front of Link in object slot $10 or $11, if the bomb rules allow it.
 *
 * Slot: the first of $10, $11 that is empty or holds a fire (the bomb replaces the fire); none: two bombs,
 * refused. Then the other slot must be empty or at BombState_Blast and up: at most one unexploded bomb.
 */
void Bomb_Wield(void)  /* clobbers X */
{
    if (InvBombs == 0)
        return;                                 /* inlined here: asm:Dir_ToTarget_Return */

    /* A slot holds a bomb when its state is $1x (an empty slot, state 0, does not). */
    u8 slot = FirstBomb_Id;
    if ((ObjState[slot] & WeaponStateMask) == BombState_Major) {
        slot++;
        if ((ObjState[slot] & WeaponStateMask) == BombState_Major)
            return;                             /* inlined here: asm:Link_PlaceWeaponAhead_Return */
    }

    u8 other = slot ^ 1;
    if (ObjState[other] != 0 && ObjState[other] < BombState_Blast)
        return;

    InvBombs--;
    Tune0Request = Tune0_SetBomb;
    ObjTimer[slot] = 0;                         /* Bomb_Update advances the state on its first run */
    Link_UseItem_SetWeaponState(BombState_Placed, slot);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_UseItem_SetWeaponState  bank 1 (RAM) $7114                       asm:Link_UseItem_SetWeaponState
 * Sets a new weapon object's state, then places it and puts Link in the item-use state.
 */
void Link_UseItem_SetWeaponState(u8 initial_state /*A*/, u8 weapon_index /*X*/)
{
    ObjState[weapon_index] = initial_state;
    Link_UseItem_SetAnimCounter1(weapon_index);             /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_UseItem_SetAnimCounter1  bank 1 (RAM) $7116                     asm:Link_UseItem_SetAnimCounter1
 * Sets Link's animation counter to 1, then places the weapon and sets Link's state to $10.
 *
 * An item use started here lasts 1 + 6 + 6 = 13 animation calls (Link_AdvanceItemUseState).
 */
void Link_UseItem_SetAnimCounter1(u8 weapon_index /*X*/)
{
    ObjAnimCounter[Link_Id] = ItemUseAnimTime;
    Link_UseItem_SetState10(weapon_index);                  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_UseItem_SetState10  bank 1 (RAM) $711B                               asm:Link_UseItem_SetState10
 * Sets Link's state to $10 (using an item), then places weapon object X in front of him.
 */
void Link_UseItem_SetState10(u8 weapon_index /*X*/)
{
    ObjState[Link_Id] = LinkState_UsingItem;
    Link_PlaceWeaponAhead(LinkState_UsingItem, weapon_index);   /* A still holds $10: the distance */
}

/* ------------------------------------------------------------------------------------------------
 * Link_PlaceWeaponAhead  bank 1 (RAM) $711F                                   asm:Link_PlaceWeaponAhead
 * Puts object X at Link's position plus A pixels in the direction Link faces; copies Link's direction.
 *
 * Quirk kept: left and up always use -$10, whatever the distance. Leaves Offsets[] = 0, distance, $F0.
 */
void Link_PlaceWeaponAhead(u8 distance /*A*/, u8 obj_index /*X*/)
{
    OffsetAhead = distance;
    OffsetBack = OffsetBackward;
    ObjDir[obj_index] = ObjDir[Link_Id];

    u8 offset;
    Dir_ChooseHorizontalOffset(ObjDir[Link_Id], &offset);
    ObjX[obj_index] = ObjX[Link_Id] + offset;
    /* Down and up shifted to the right and left bits. */
    Dir_ChooseHorizontalOffset(ObjDir[Link_Id] >> 2, &offset);
    ObjY[obj_index] = ObjY[Link_Id] + offset;
}

/* ------------------------------------------------------------------------------------------------
 * Link_PlaceWeaponAhead_Return  bank 1 (RAM) $713B                     asm:Link_PlaceWeaponAhead_Return
 * Shared RTS of Link_PlaceWeaponAhead; Bomb_Wield also returns through it when a bomb is refused.
 */
void Link_PlaceWeaponAhead_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Dir_ChooseHorizontalOffset  bank 1 (RAM) $713C                         asm:Dir_ChooseHorizontalOffset
 * Chooses one of two values by the horizontal bits of a direction, or 0 if neither is set.
 *
 * *offset = Offsets[1] for right, Offsets[2] for left, Offsets[0] = 0 for neither. Returns the carry,
 * always clear (the caller's ADC adds no carry).
 */
bool Dir_ChooseHorizontalOffset(u8 dir /*A*/, u8 *offset /*A*/)
{
    u8 index = 0;
    Offsets[0] = 0;
    if (dir & Dir_Horizontal)
        index = (dir & Dir_Right) ? 1 : 2;
    *offset = Offsets[index];
    return false;
}

/* ------------------------------------------------------------------------------------------------
 * Dir_ChooseHorizontalOffset_Return  bank 1 (RAM) $714E           asm:Dir_ChooseHorizontalOffset_Return
 * Shared RTS of Dir_ChooseHorizontalOffset; Candle_Wield also returns through it when a fire is refused.
 */
void Dir_ChooseHorizontalOffset_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Candle_Wield  bank 1 (RAM) $714F                                                       asm:Candle_Wield
 * Makes a candle fire in front of Link in object slot $10 or $11, if the slot and candle rules allow.
 *
 * Needs an empty slot; a fire never replaces anything. The blue candle makes one fire per HasUsedCandle
 * (any other InvCandle has no limit; owning a candle is not tested). The book's fire comes through here
 * too and tells success by ObjState = FireState_Moving: so the slot returned (X) is the last one tested,
 * fire made or not.
 */
u8 Candle_Wield(void)  /* returns X */
{
    u8 slot = FirstBomb_Id;
    if (ObjState[slot] != 0) {
        slot++;
        if (ObjState[slot] != 0)
            return slot;                        /* inlined here: asm:Dir_ChooseHorizontalOffset_Return */
    }
    if (InvCandle == Candle_Blue && HasUsedCandle)
        return slot;

    HasUsedCandle = true;
    ObjGridOffset[slot] = 0;
    ObjPosFrac[slot] = 0;
    ObjQSpeedFrac[slot] = FireQSpeed;
    ObjState[slot] = FireState_Moving;
    Sfx_Play(Sfx_Flame);
    ObjAnimCounter[slot] = FireAnimTime;
    Link_UseItem_SetState10(slot);
    return slot;
}

/* ------------------------------------------------------------------------------------------------
 * Room_GetShortcutOrItemXY  bank 1 (RAM) $718A                             asm:Room_GetShortcutOrItemXY
 * Gets the current room's shortcut stairs position (overworld) or room item position (dungeon).
 *
 * Returns X; *y = Y (both multiples of $10).
 */
u8 Room_GetShortcutOrItemXY(u8 *y /*Y*/)
{
    return Room_GetShortcutOrItemXYForRoomId(RoomId, y);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Room_GetShortcutOrItemXYForRoomId  bank 1 (RAM) $718C           asm:Room_GetShortcutOrItemXYForRoomId
 * Gets the shortcut stairs position (overworld) or room item position (dungeon) of room Y.
 *
 * The room's LevelBlockAttrsF picks one of the level's 4 positions in LevelInfo_ShortcutOrItemPosArray.
 */
u8 Room_GetShortcutOrItemXYForRoomId(u8 room_id /*Y*/, u8 *y /*Y*/)
{
    u8 pos_index = (LevelBlockAttrsF[room_id] & PosIndexMask) >> PosIndexShift;
    u8 pos = LevelInfo_ShortcutOrItemPosArray[pos_index];
    *y = (u8)((pos & PosYMask) << NibbleShift);
    return pos & PosXMask;
}

/* ------------------------------------------------------------------------------------------------
 * Obj_ResetSlotFields  bank 1 (RAM) $71A5                                       asm:Obj_ResetSlotFields
 * Clears an object slot's state, timer, knockback and invincibility and marks it uninitialized.
 *
 * zero = 0 from the caller (Obj_SetTypeAndClear, which stores the type first). Metastate 1 is the first
 * spawn-cloud step.
 */
void Obj_ResetSlotFields(u8 zero /*A*/, u8 obj_index /*X*/)
{
    ObjShoveDir[obj_index] = zero;
    ObjShoveDistance[obj_index] = zero;
    ObjTimer[obj_index] = zero;
    ObjState[obj_index] = zero;
    ObjInvincibilityTimer[obj_index] = zero;
    ObjUninitialized[obj_index] = Uninitialized;
    ObjMetastate[obj_index] = Metastate_SpawnCloud;
}

/* ------------------------------------------------------------------------------------------------
 * Bomb_UpdateFlashEffect  bank 1 (RAM) $71BB                                 asm:Bomb_UpdateFlashEffect
 * Flashes the screen during a bomb blast by switching the PPU mask's grayscale bit (bit 0).
 *
 * Only in the blast state, whose timer starts at $18: grayscale for timer values $16-$13 and $11-$0E.
 */
void Bomb_UpdateFlashEffect(u8 bomb_index /*X*/)
{
    if (ObjState[bomb_index] != BombState_Blast)
        return;
    u8 time = ObjTimer[bomb_index];
    if (time == FlashOn1 || time == FlashOn2)
        CurPpuMask |= PpuMask_Grayscale;
    else if (time == FlashOff1 || time == FlashOff2)
        CurPpuMask &= ~PpuMask_Grayscale;
}

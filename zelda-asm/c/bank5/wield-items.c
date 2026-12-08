/* bank5/wield-items.c: src/bank5/wield-items.asm as pseudo-C.
 *
 * Starting a weapon when A or B is pressed: the sword swing, and the B item dispatch with the boomerang,
 * arrow, food, potion and rod (bomb, candle and flute start elsewhere). Link_HandleInput calls these only
 * while Link's state is 0; every weapon but the potion sets it to $10, which stops further use until it is
 * 0 again. A and B in the same frame start the sword and the B item together.
 */
#include "../zelda.h"

/* Item slots on the B button (SelectedItemSlot, the index of Link_WieldItem_JumpTable). */
#define ItemSlot_Boomerang  0x00
#define ItemSlot_Bomb       0x01
#define ItemSlot_Arrow      0x02
#define ItemSlot_Bow        0x03
#define ItemSlot_Candle     0x04
#define ItemSlot_Flute      0x05
#define ItemSlot_Food       0x06
#define ItemSlot_Potion     0x07
#define ItemSlot_Rod        0x08
#define ItemSlot_Letter     0x0F

/* Weapon states (ObjState of the weapon's slot). */
#define SwordState_First    0x01
#define FlyingState         0x10    /* the boomerang and the arrow */
#define FoodState_First     0x80    /* bit 7: food; a boomerang may replace it */
#define RodState_First      0x31
#define FoodStateBit        0x80

/* Timers. */
#define FirstSwingFrames    5       /* the sword's and rod's first state */
#define BoomerangFirstFrames 3      /* the boomerang's first turning frame */
#define LinkAnimFrames      1       /* see Link_UseItem_SetAnimCounter1 */
#define FoodFrames          0xFF

#define WeaponQSpeed        0xC0    /* 3 pixels a frame */
#define VerticalWeaponShiftX 3      /* a weapon thrown up or down sits 3 pixels further right */

/* EffectRequest bits. */
#define Sfx_SwordNoise      0x01
#define Sfx_BoomerangArrow  0x02

/* Potion. */
#define PauseState_FillingHearts 2  /* paused by the game while the hearts refill */

#define Dir_Vertical        (Dir_Down | Dir_Up)

/* ------------------------------------------------------------------------------------------------
 * Sword_Wield  bank 5 $8E00                                                           asm:Sword_Wield
 * Starts a sword swing in object slot $0D when A is pressed.
 *
 * Refused without a sword or while a swing is in progress. Sword_UpdateSwordOrRod then steps the states
 * 1..5 (the counter 5, 8, 1, 1, 1) and frees the slot at 6.
 */
void Sword_Wield(void)
{
    if (InvSword == 0)
        return;             /* a branch to Link_MaskInputInBorder_Return */
    if (ObjState[Sword_Id] != 0)
        return;
    ObjAnimCounter[Sword_Id] = FirstSwingFrames;
    Link_WieldWeapon(SwordState_First, Sword_Id);
    Sfx_Play(Sfx_SwordNoise);
}

/* ------------------------------------------------------------------------------------------------
 * Link_WieldItem  bank 5 $8E1C                                                     asm:Link_WieldItem
 * Starts the item selected for the B button by jumping through Link_WieldItem_JumpTable.
 *
 * The letter does nothing here. Quirk kept: the index is not range-checked (9 entries).
 */
void Link_WieldItem(void)
{
    if (SelectedItemSlot == ItemSlot_Letter)
        return;
    switch (TableJump(SelectedItemSlot, Link_WieldItem_JumpTable)) {
    case ItemSlot_Boomerang: Boomerang_Wield(); break;
    case ItemSlot_Bomb:      Bomb_Wield(); break;
    case ItemSlot_Arrow:     Arrow_Wield(); break;
    case ItemSlot_Bow:       Link_WieldNothing(); break;
    case ItemSlot_Candle:    Candle_Wield(); break;
    case ItemSlot_Flute:     Flute_Wield(); break;
    case ItemSlot_Food:      Food_Wield(); break;
    case ItemSlot_Potion:    Potion_Wield(); break;
    case ItemSlot_Rod:       Rod_Wield(); break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_Wield  bank 5 $8E38                                                   asm:Boomerang_Wield
 * Throws the boomerang from object slot $0F.
 *
 * Refused when neither boomerang is owned or one is out; food lying in the slot is replaced. It flies
 * along the held directions (two when diagonal), else Link's facing. The magic boomerang's range $FF is
 * never reached (Boomerang_RangeLimits): it flies until it is blocked. No cost.
 */
void Boomerang_Wield(void)
{
    if ((InvBoomerang | InvMagicBoomerang) == 0)
        return;
    u8 state = ObjState[Boomerang_Id];
    if (state != 0 && !(state & FoodStateBit))
        return;

    ObjState[Boomerang_Id] = FlyingState;
    ObjMovingLimit[Boomerang_Id] = Boomerang_RangeLimits[InvMagicBoomerang];
    Link_UseItem_SetState10(Boomerang_Id);  /* Link's state $10; placed $10 pixels ahead of him */
    ObjQSpeedFrac[Boomerang_Id] = WeaponQSpeed;
    ObjAnimCounter[Boomerang_Id] = BoomerangFirstFrames;
    ObjAnimCounter[Link_Id] = LinkAnimFrames;
    ObjDir[Boomerang_Id] = ObjInputDir[Link_Id] != Dir_None ? ObjInputDir[Link_Id] : ObjDir[Link_Id];
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_Wield_Return  bank 5 $8E71                                     asm:Boomerang_Wield_Return
 * Shared exit of Link_WieldItem and Boomerang_Wield.
 */
void Boomerang_Wield_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Arrow_Wield  bank 5 $8E72                                                           asm:Arrow_Wield
 * Shoots an arrow from object slot $12 for 1 rupee.
 *
 * Refused without the bow, while the slot is busy (an arrow, or a rod swing), or without a rupee. InvArrow
 * is not tested here. The bit 7 exemption has the boomerang's shape, but no state with bit 7 is ever
 * written to this slot.
 */
void Arrow_Wield(void)
{
    if (InvBow == 0)
        return;             /* a branch to Link_WieldNothing */
    u8 state = ObjState[Arrow_Id];
    if (state != 0 && !(state & FoodStateBit))
        return;
    if (InvRupees == 0)
        return;
    Sfx_Play(Sfx_BoomerangArrow);
    InvRupeesToSubtract++;
    Link_WieldWeapon(FlyingState, Arrow_Id);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_WieldWeapon  bank 5 $8E8F                                                 asm:Link_WieldWeapon
 * Activates the weapon in slot X in front of Link: used for the sword, the arrow and the rod.
 *
 * The weapon faces as Link and sits $10 pixels ahead of him, 3 pixels further right when he faces up or
 * down; Link's state = $10.
 */
void Link_WieldWeapon(u8 initial_state /*A*/, u8 weapon_index /*X*/)
{
    ObjState[weapon_index] = initial_state;
    ObjQSpeedFrac[weapon_index] = WeaponQSpeed;
    Link_UseItem_SetAnimCounter1(weapon_index);
    if (ObjDir[weapon_index] & Dir_Vertical)
        ObjX[weapon_index] += VerticalWeaponShiftX;
}

/* ------------------------------------------------------------------------------------------------
 * Link_WieldNothing  bank 5 $8EA6                                               asm:Link_WieldNothing
 * Handler of B item slot 3 (bow): does nothing. Also the shared exit of Arrow_Wield and Link_WieldWeapon.
 */
void Link_WieldNothing(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Food_Wield  bank 5 $8EA7                                                             asm:Food_Wield
 * Puts the food down in object slot $0F, $10 pixels ahead of Link.
 *
 * Refused while a boomerang is out or food is down already. InvFood is neither tested nor used up.
 */
void Food_Wield(void)
{
    if (ObjState[Boomerang_Id] != 0)
        return;             /* a branch to Potion_Wield_Return */
    ObjTimer[Boomerang_Id] = FoodFrames;
    Link_UseItem_SetWeaponState(FoodState_First, Boomerang_Id);
}

/* ------------------------------------------------------------------------------------------------
 * Potion_Wield  bank 5 $8EB6                                                         asm:Potion_Wield
 * Drinks one potion dose: starts the heart refill and pauses the game.
 *
 * A dose is spent even at full hearts. No object, and Link's state stays 0.
 */
void Potion_Wield(void)
{
    if (InvPotion == 0)
        return;
    InvPotion--;
    World_IsFillingHearts = true;
    PauseState = PauseState_FillingHearts;
}

/* ------------------------------------------------------------------------------------------------
 * Potion_Wield_Return  bank 5 $8EC6                                           asm:Potion_Wield_Return
 * Shared exit of Food_Wield, Potion_Wield, Rod_Wield and Warp_CheckSubroomExit.
 */
void Potion_Wield_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Rod_Wield  bank 5 $8EC7                                                               asm:Rod_Wield
 * Starts a rod swing in object slot $12.
 *
 * Refused while the slot is busy (a swing, or an arrow: they share it). InvRod is not tested. No cost.
 */
void Rod_Wield(void)
{
    if (ObjState[Arrow_Id] != 0)
        return;
    ObjAnimCounter[Arrow_Id] = FirstSwingFrames;
    Link_WieldWeapon(RodState_First, Arrow_Id);
}

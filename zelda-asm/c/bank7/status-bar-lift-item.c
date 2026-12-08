/* bank7/status-bar-lift-item.c: src/bank7/status-bar-lift-item.asm as pseudo-C.
 *
 * The status bar's B item and sword, with the repair of a selection whose slot has become empty; and Link
 * holding up an item he has just taken (the lift).
 *
 * Item slots index InvItems: 0 the sword, 1-8 the B items, $F the letter, $1D and $1E the two boomerangs.
 * SelectedItemSlot 0 means "the boomerangs" (InvItems+0 is the sword).
 *
 * The shared RTSs are the early "return"s below:
 * inlined here: asm:Link_DrawLiftingItem_Return
 * inlined here: asm:Link_EndLiftingItem_Return
 */
#include "../zelda.h"

/* Scratch bytes Item_DrawInInventoryWithX reads. */
#define DrawX        Tmp[0x00]
#define DrawY        Tmp[0x01]
#define ItemValue    Tmp[0x04]     /* written here, but Item_DrawInInventoryWithX reloads it from InvItems */
#define LiftFrame    Tmp[0x0C]     /* the frame Anim_WriteSpecificItemSprites draws */

#define ItemSlot_Sword            0x00   /* in InvItems; as SelectedItemSlot, 0 is the boomerangs */
#define ItemSlot_Boomerangs       0x00
#define ItemSlot_Potion           0x07
#define ItemSlot_Letter           0x0F
#define ItemSlot_WoodenBoomerang  0x1D
#define ItemSlot_MagicBoomerang   0x1E
#define ItemSlot_LinkLifting      0x21   /* pseudo item slot: Link's lifting image */
#define Search_Backward           2      /* Inv_FindAndSelectOccupiedSlot's direction */

#define StatusBarItemY      0x1F
#define StatusBarItemBX     0x7C
#define StatusBarSwordX     0x94
#define LiftHeight          0x10   /* the lifted item is drawn this far above Link */
#define LinkLeftSprite      0x48   /* offsets in Sprites of Link's two records */
#define LinkRightSprite     0x4C
#define LinkArmDownTile     0x08   /* Link's right half without the raised arm */

/* ------------------------------------------------------------------------------------------------
 * StatusBar_SelectAndDrawPotion  bank 7 $E783                           asm:StatusBar_SelectAndDrawPotion
 * Switches the selection from the letter to the potion (item slot 7) and draws the potion as B item.
 */
void StatusBar_SelectAndDrawPotion(u8 item_value /*A*/)
{
    SelectedItemSlot = ItemSlot_Potion;
    StatusBar_DrawItemB(item_value, ItemSlot_Potion);   /* a branch always taken */
}

/* ------------------------------------------------------------------------------------------------
 * StatusBar_DrawItemsAndEnsureSelection  bank 7 $E78A           asm:StatusBar_DrawItemsAndEnsureSelection
 * Draws the B item and the sword in the status bar, first repairing SelectedItemSlot if needed.
 *
 * An empty selected slot is replaced: the potion slot by the letter slot if Link has the letter, any other
 * by a backward search for an occupied slot. On a frame where the selection changes so, only the sword is
 * drawn.
 */
void StatusBar_DrawItemsAndEnsureSelection(void)
{
    u8 item_slot = SelectedItemSlot;
    if (item_slot == ItemSlot_Boomerangs) {
        StatusBar_DrawBoomerang();
        return;
    }
    u8 item_value = InvItems[item_slot];
    if (item_value == 0) {
        StatusBar_CheckMissingItem(item_slot);
        return;
    }
    if (item_slot != ItemSlot_Letter) {
        StatusBar_DrawItemB(item_value, item_slot);
        return;
    }
    /* The letter is selected: a potion bought since takes its place. */
    if (InvPotion != 0) {
        StatusBar_SelectAndDrawPotion(item_value);
        return;
    }
    /* Letter 1 or 2 -> 1; overwritten anyway, Item_DrawInInventoryWithX reloads [04]. */
    StatusBar_DrawItemB((item_value >> 1) | 1, item_slot);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * StatusBar_DrawItemB  bank 7 $E7A0                                               asm:StatusBar_DrawItemB
 * Draws the item of item slot X at the B position of the status bar, then goes on to the sword.
 *
 * item_slot = 1-8, $F, or $1D / $1E for a boomerang.
 */
void StatusBar_DrawItemB(u8 item_value /*A*/, u8 item_slot /*X*/)
{
    ItemValue = item_value;
    DrawY = StatusBarItemY;
    DrawX = StatusBarItemBX;
    Item_DrawInInventoryWithX(item_slot);
    StatusBar_DrawSword();
}

/* ------------------------------------------------------------------------------------------------
 * StatusBar_DrawBoomerang  bank 7 $E7B5                                       asm:StatusBar_DrawBoomerang
 * Selection 0: draws the magic boomerang if owned, else the wooden one; with neither, reselects.
 */
void StatusBar_DrawBoomerang(void)
{
    for (u8 item_slot = ItemSlot_MagicBoomerang; item_slot >= ItemSlot_WoodenBoomerang; item_slot--) {
        if (InvItems[item_slot] != 0) {
            StatusBar_DrawItemB(InvItems[item_slot], item_slot);
            return;
        }
    }
    StatusBar_EnsureSelectedItem(ItemSlot_Boomerangs);     /* search from slot 0 */
}

/* ------------------------------------------------------------------------------------------------
 * StatusBar_FindItemOrDrawSword  bank 7 $E7C6                           asm:StatusBar_FindItemOrDrawSword
 * Draws only the sword if slot X holds an item (the B item follows next frame); else falls into the search.
 */
void StatusBar_FindItemOrDrawSword(u8 item_slot /*X*/)
{
    if (InvItems[item_slot] != 0) {
        StatusBar_DrawSword();
        return;
    }
    StatusBar_EnsureSelectedItem(item_slot);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * StatusBar_EnsureSelectedItem  bank 7 $E7CB                             asm:StatusBar_EnsureSelectedItem
 * Sets SelectedItemSlot to an occupied selectable item slot, searching backward from slot X.
 *
 * The search (Inv_FindAndSelectOccupiedSlot) steps down through slots 8..0 (wrapping), skips the bow,
 * takes slot 0 as the boomerangs and 7 as potion-or-letter, arrows only with the bow, and selects 0 when
 * nothing is found.
 */
void StatusBar_EnsureSelectedItem(u8 start_slot /*X*/)
{
    Inv_FindAndSelectOccupiedSlot(Search_Backward, start_slot);
    StatusBar_DrawSword();     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * StatusBar_DrawSword  bank 7 $E7D7                                               asm:StatusBar_DrawSword
 * Draws Link's sword at the A position of the status bar, if he has one.
 */
void StatusBar_DrawSword(void)
{
    if (InvItems[ItemSlot_Sword] == 0)
        return;
    DrawY = StatusBarItemY;
    DrawX = StatusBarSwordX;
    Item_DrawInInventoryWithX(ItemSlot_Sword);
}

/* ------------------------------------------------------------------------------------------------
 * StatusBar_CheckMissingItem  bank 7 $E7EE                                 asm:StatusBar_CheckMissingItem
 * Handles an empty selected slot: the potion slot falls back to the letter, any other slot is reselected.
 *
 * item_slot = SelectedItemSlot (not 0), whose InvItems value is 0.
 */
void StatusBar_CheckMissingItem(u8 item_slot /*X*/)
{
    if (item_slot != ItemSlot_Potion) {
        StatusBar_FindItemOrDrawSword(item_slot);   /* InvItems is 0 there: reselects */
        return;
    }
    if (!InvLetter) {
        StatusBar_EnsureSelectedItem(item_slot);
        return;
    }
    SelectedItemSlot = ItemSlot_Letter;
    StatusBar_FindItemOrDrawSword(ItemSlot_Letter);  /* only the sword this frame */
}

/* ------------------------------------------------------------------------------------------------
 * Link_CheckLiftItem  bank 7 $E7FE                                                 asm:Link_CheckLiftItem
 * While Link holds up an item: keeps him halted, counts the lift timer down and draws the pose.
 *
 * Nothing while ItemTypeToLift is 0 (item 0, the bomb, is never lifted). The timer counts down first; at 0
 * the lift ends. With the $80 Item_Take sets, Link is halted $7F frames.
 */
void Link_CheckLiftItem(void)
{
    if (ItemTypeToLift == 0)
        return;
    if (--ItemLiftTimer == 0) {
        Link_EndLiftingItem();
        return;
    }
    ObjState[Link_Id] = LinkState_Halted;    /* no input, no movement */
    Link_SetUpAndDrawLiftingItem();          /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_SetUpAndDrawLiftingItem  bank 7 $E80C                             asm:Link_SetUpAndDrawLiftingItem
 * Places the lifted item (object slot $13) at Link's X, $10 pixels above him, then draws both.
 *
 * This overwrites the room item's position. The mode $12 init also calls it, for the Triforce piece ($1B).
 */
void Link_SetUpAndDrawLiftingItem(void)
{
    ObjX[RoomItem_Id] = ObjX[Link_Id];
    ObjY[RoomItem_Id] = ObjY[Link_Id] - LiftHeight;
    Link_DrawLiftingItem();     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_DrawLiftingItem  bank 7 $E817                                             asm:Link_DrawLiftingItem
 * Draws Link in the item-lifting pose and the lifted item at the position of object slot $13.
 *
 * Link is the image of pseudo item slot $21 in his own sprite records, attributes 0. A half-width item is
 * drawn at the left (not centred), and Link's right half then becomes tile $08, his other side with the
 * arm down: he lifts it with one hand.
 */
void Link_DrawLiftingItem(void)
{
    u8 zero = Anim_FetchObjPosForSpriteDescriptor(Link_Id);    /* returns 0 */
    Anim_SetSpriteDescriptorAttributes(zero);                  /* attributes 0 for both halves */
    LiftFrame = zero;
    LeftSpriteOffset = LinkLeftSprite;
    RightSpriteOffset = LinkRightSprite;
    Anim_WriteSpecificItemSprites(Link_Id, ItemSlot_LinkLifting);

    LeftAlignHalfWidthObj++;    /* while the item is drawn: a half-width item is not centred */
    Item_DrawObject(ItemTypeToLift, RoomItem_Id);
    LeftAlignHalfWidthObj--;
    if (IsDrawnItemNarrow)
        Sprites[LinkRightSprite + Sprite_Tile] = LinkArmDownTile;
}

/* ------------------------------------------------------------------------------------------------
 * Link_EndLiftingItem  bank 7 $E848                                               asm:Link_EndLiftingItem
 * Ends the lift: Link's state back to 0 (idle), ItemTypeToLift cleared, dungeon song restarted.
 *
 * In the OW no song is requested.
 */
void Link_EndLiftingItem(void)
{
    ObjState[Link_Id] = 0;
    ItemTypeToLift = 0;
    if (CurLevel != Level_Overworld)
        SongRequest = Song_LevelRequests[CurLevel];
}

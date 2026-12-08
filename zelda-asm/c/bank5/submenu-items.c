/* bank5/submenu-items.c: src/bank5/submenu-items.asm as pseudo-C.
 *
 * The item submenu: the sprites of the inventory items, the selected item and the flashing cursor; the B
 * button selection moved left and right; the search for an occupied selectable slot (also run by the status
 * bar every frame). Selectable slots are 0-8 in a ring: 0 the boomerangs (InvItems+0 is the sword), 1 bombs,
 * 2 arrow, 3 bow, 4 candle, 5 flute, 6 food, 7 potion, 8 rod. The bow is never selected, the arrow only with
 * the bow; the letter (slot $F) stands in for an empty potion slot.
 */
#include "../zelda.h"

/* Scratch bytes Item_DrawInInventory reads. */
#define DrawX           Tmp[0x00]
#define DrawY           Tmp[0x01]
#define ItemValue       Tmp[0x04]   /* written, but Item_DrawInInventory reloads it from InvItems */

/* Item slots (InvItems and SelectedItemSlot). */
#define ItemSlot_Boomerangs       0x00   /* as SelectedItemSlot; InvItems+0 is the sword */
#define ItemSlot_Arrow            0x02
#define ItemSlot_Bow              0x03
#define ItemSlot_Flute            0x05   /* first of the second selectable row */
#define ItemSlot_Potion           0x07
#define ItemSlot_Raft             0x09   /* first of the top row: raft ... bracelet, not selectable */
#define ItemSlot_Letter           0x0F
#define ItemSlot_Compass          0x10   /* this level's: Inv_HasCompass */
#define ItemSlot_Map              0x11   /* this level's: Inv_HasMap */
#define ItemSlot_DrawnEnd         0x12
#define ItemSlot_FiveRupees       0x1C   /* below the boomerangs: their search ends there */
#define ItemSlot_MagicBoomerang   0x1E   /* the wooden one, $1D, below it */
#define SelectableSlots           9

/* Sprite positions in the submenu. */
#define FirstRowY       0x36    /* slots 0-4 */
#define SecondRowY      0x46    /* slots 5-8 and the letter */
#define TopRowY         0x1E    /* slots 9-$E */
#define BoomerangX      0x80
#define MapItemsX       0x2C
#define CompassY        0x9E
#define MapY            0x76
#define SelectedBoxX    0x40
#define SelectedBoxY    0x36

/* The cursor: sprites 7 (left half) and 8 (right half, flipped), tile $1E, sprite palette 1 or 2 by turns
 * every 8 frames. */
#define CursorLeft      (7 * SpriteRecordSize)
#define CursorRight     (8 * SpriteRecordSize)
#define CursorTile      0x1E
#define CursorHalfWidth 8
#define CursorFlashBit  0x08    /* of FrameCounter */
#define CursorFlashShift 3
#define CursorPalette   1
#define SpriteAttr_FlipH 0x40

#define Tune_SelectionMoved 0x01  /* Tune1Request */
#define SearchTries     9       /* X counts 9 down to 0: ten tries */

/* The boomerang drawn for pseudo-slot 0: the magic one, else the wooden one; NoBoomerang when neither. */
#define NoBoomerang     ItemSlot_FiveRupees
static u8 HeldBoomerangSlot(void)
{
    u8 slot = ItemSlot_MagicBoomerang;
    while (InvItems[slot] == 0) {
        slot--;
        if (slot == NoBoomerang)
            break;
    }
    return slot;
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_DrawItems  bank 5 $B6A7                                               asm:Submenu_DrawItems
 * Draws the sprites of every held inventory item in the submenu (item slots 1-$11 and a boomerang).
 *
 * Rows by sprite Y: $36 slots 0-4; $46 slots 5-8 and the letter (at the potion's spot, only without a
 * potion); $1E slots 9-$E. The compass and map are this level's only (none in the overworld). The arrow is
 * drawn with or without the bow.
 */
void Submenu_DrawItems(void)
{
    u8 boomerang = HeldBoomerangSlot();
    if (boomerang != NoBoomerang) {
        DrawY = FirstRowY;
        DrawX = BoomerangX;
        Item_DrawInInventory(boomerang, boomerang);
    }

    /* Slot 0, the sword, is not drawn here. */
    for (u8 slot = 1; slot < ItemSlot_DrawnEnd; slot++) {
        u8 value = InvItems[slot];
        if (slot == ItemSlot_Compass)
            value = Inv_HasCompass();
        if (slot == ItemSlot_Map)
            value = Inv_HasMap();
        if (value == 0)
            continue;
        if (slot == ItemSlot_Letter && InvPotion != 0)
            continue;   /* the potion is drawn at the same spot */

        DrawX = Submenu_ItemXs[slot];
        u8 y;
        if (slot < ItemSlot_Flute) {
            y = FirstRowY;
        } else if (slot == ItemSlot_Letter || slot < ItemSlot_Raft) {
            y = SecondRowY;
        } else if (slot < ItemSlot_Compass) {
            y = TopRowY;
        } else {
            DrawX = MapItemsX;
            y = slot < ItemSlot_Map ? CompassY : MapY;
        }
        DrawY = y;
        Item_DrawInInventoryWithX(slot);
    }
}

/* Submenu_UpdateSelection: the selected item in the box, if held. A selected letter with a potion held
 * draws nothing: the selection moves to the potion. */
static void DrawSelectedItem(u8 slot)
{
    u8 value = InvItems[slot];
    if (value == 0)
        return;
    if (slot == ItemSlot_Letter) {
        if (InvPotion != 0)
            return;
        value = 1;
    }
    ItemValue = value;
    DrawY = SelectedBoxY;
    DrawX = SelectedBoxX;
    Item_DrawInInventoryWithX(slot);
}

/* ------------------------------------------------------------------------------------------------
 * Submenu_UpdateSelection  bank 5 $B726                                   asm:Submenu_UpdateSelection
 * Draws the selected item and the cursor in the submenu, and moves the selection on left/right input.
 *
 * A search runs once per change of ObjInputDir (in the submenu the direction bits held on controller 1)
 * against SubmenuSearchDir: holding a direction does not repeat. Right searches forward, left backward; a
 * change to none, up or down only makes sure the current slot is occupied (else slot 0). A diagonal takes
 * the path without the tune but still steps (Inv_StepItemSlotInSearchDir looks at bits 0-1 only). The tune
 * plays when left or right alone moved the selection to a slot whose InvItems byte is not 0: onto slot 0,
 * that byte is the sword.
 */
void Submenu_UpdateSelection(void)
{
    if (SelectedItemSlot != ItemSlot_Boomerangs) {
        DrawSelectedItem(SelectedItemSlot);
    } else {
        u8 boomerang = HeldBoomerangSlot();
        if (boomerang != NoBoomerang)
            DrawSelectedItem(boomerang);
    }

    /* A selected letter puts the cursor on the potion slot, and a held potion takes the selection. */
    u8 cursor_slot = SelectedItemSlot;
    if (cursor_slot == ItemSlot_Letter) {
        cursor_slot = ItemSlot_Potion;
        if (InvItems[ItemSlot_Potion] != 0)
            SelectedItemSlot = ItemSlot_Potion;
    }

    Sprites[CursorLeft + Sprite_X] = Submenu_CursorXs[cursor_slot];
    Sprites[CursorRight + Sprite_X] = Submenu_CursorXs[cursor_slot] + CursorHalfWidth;
    u8 y = cursor_slot < ItemSlot_Flute ? FirstRowY : SecondRowY;
    Sprites[CursorLeft + Sprite_Y] = y;
    Sprites[CursorRight + Sprite_Y] = y;
    Sprites[CursorLeft + Sprite_Tile] = CursorTile;
    Sprites[CursorRight + Sprite_Tile] = CursorTile;
    u8 attr = ((FrameCounter & CursorFlashBit) >> CursorFlashShift) + CursorPalette;
    Sprites[CursorLeft + Sprite_Attr] = attr;
    Sprites[CursorRight + Sprite_Attr] = attr | SpriteAttr_FlipH;

    u8 input_dir = ObjInputDir[Link_Id];
    if (input_dir == SubmenuSearchDir)
        return;                         /* inlined here: asm:Inv_FindAndSelectOccupiedSlot_Return */
    if (input_dir == Dir_None || input_dir >= Dir_Down) {
        Inv_FindAndSelectOccupiedSlot(input_dir, cursor_slot);     /* a branch: its RTS returns from here */
        return;
    }

    /* Right or left alone: the tune, cancelled when the selection did not change or the new slot is empty
     * (slot 0 because nothing was found, or the boomerangs without a sword). */
    Tune1Request = Tune_SelectionMoved;
    u8 old_slot = SelectedItemSlot;
    Inv_FindAndSelectOccupiedSlot(input_dir, cursor_slot);
    if (old_slot == SelectedItemSlot || InvItems[SelectedItemSlot] == 0)
        Tune1Request >>= 1;
}

/* ------------------------------------------------------------------------------------------------
 * Inv_FindAndSelectOccupiedSlot  bank 5 $B7C8                       asm:Inv_FindAndSelectOccupiedSlot
 * Sets SelectedItemSlot to the first occupied selectable item slot, searching from Y in direction A.
 *
 * search_dir: bit 0 forward, else bit 1 backward, neither = stay (the first slot tested is slot itself),
 * kept in SubmenuSearchDir. Up to ten tries; nothing found selects slot 0. The status bar calls this with
 * search_dir = left whenever the selected slot is empty. Quirk kept: an arrow without the bow goes back to
 * the loop without counting a try, so a search that does not step, started on slot 2 with arrows and no
 * bow, never ends (the callers never do that: this routine never selects slot 2 without the bow).
 */
void Inv_FindAndSelectOccupiedSlot(u8 search_dir /*A*/, u8 slot /*Y*/)
{
    SubmenuSearchDir = search_dir;
    Inv_FindAndSelectOccupiedSlot_Loop(SearchTries, slot);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Inv_FindAndSelectOccupiedSlot_Loop  bank 5 $B7CC             asm:Inv_FindAndSelectOccupiedSlot_Loop
 * Loop of Inv_FindAndSelectOccupiedSlot: step Y to the next slot and test it.
 *
 * tries = the tries left after this one (X).
 */
void Inv_FindAndSelectOccupiedSlot_Loop(u8 tries /*X*/, u8 slot /*Y*/)
{
    slot = Inv_StepItemSlotInSearchDir(slot);
    if (slot == ItemSlot_Boomerangs) {
        Inv_FindAndSelectOccupiedSlot_CheckBoomerangs(tries);
        return;
    }
    if (slot == ItemSlot_Bow) {
        Inv_FindAndSelectOccupiedSlot_Next(tries, slot);
        return;
    }
    if (InvItems[slot] != 0) {
        Inv_FindAndSelectOccupiedSlot_CheckArrowNeedsBow(tries, slot);
        return;
    }
    if (slot == ItemSlot_Potion) {
        Inv_FindAndSelectOccupiedSlot_CheckLetter(tries);
        return;
    }
    Inv_FindAndSelectOccupiedSlot_Next(tries, slot);            /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Inv_FindAndSelectOccupiedSlot_Next  bank 5 $B7E0             asm:Inv_FindAndSelectOccupiedSlot_Next
 * Loop tail of Inv_FindAndSelectOccupiedSlot: count the try; falls through to select slot 0 when out.
 */
void Inv_FindAndSelectOccupiedSlot_Next(u8 tries /*X*/, u8 slot /*Y*/)
{
    if ((s8)--tries >= 0) {             /* tries left */
        Inv_FindAndSelectOccupiedSlot_Loop(tries, slot);
        return;
    }
    Inv_FindAndSelectOccupiedSlot_CheckArrowNeedsBow(tries, ItemSlot_Boomerangs);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Inv_FindAndSelectOccupiedSlot_CheckArrowNeedsBow  bank 5 $B7E5
 *                                                  asm:Inv_FindAndSelectOccupiedSlot_CheckArrowNeedsBow
 * An occupied slot Y was found: an arrow (slot 2) is rejected unless the bow is held.
 *
 * A rejected arrow goes on searching without counting the try.
 */
void Inv_FindAndSelectOccupiedSlot_CheckArrowNeedsBow(u8 tries /*X*/, u8 slot /*Y*/)
{
    if (slot == ItemSlot_Arrow && InvBow == 0) {
        Inv_FindAndSelectOccupiedSlot_Loop(tries, slot);
        return;
    }
    Inv_FindAndSelectOccupiedSlot_Store(slot);                  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Inv_FindAndSelectOccupiedSlot_Store  bank 5 $B7EE           asm:Inv_FindAndSelectOccupiedSlot_Store
 * Stores Y as the selected item slot.
 */
void Inv_FindAndSelectOccupiedSlot_Store(u8 slot /*Y*/)
{
    SelectedItemSlot = slot;
}

/* ------------------------------------------------------------------------------------------------
 * Inv_FindAndSelectOccupiedSlot_CheckBoomerangs  bank 5 $B7F2
 *                                                     asm:Inv_FindAndSelectOccupiedSlot_CheckBoomerangs
 * Slot 0 of the search: counts as occupied if the magic ($1E) or wooden ($1D) boomerang is held.
 */
void Inv_FindAndSelectOccupiedSlot_CheckBoomerangs(u8 tries /*X*/)
{
    if (HeldBoomerangSlot() == NoBoomerang) {
        Inv_FindAndSelectOccupiedSlot_Next(tries, ItemSlot_Boomerangs);
        return;
    }
    Inv_FindAndSelectOccupiedSlot_CheckArrowNeedsBow(tries, ItemSlot_Boomerangs);
}

/* ------------------------------------------------------------------------------------------------
 * Inv_FindAndSelectOccupiedSlot_CheckLetter  bank 5 $B808     asm:Inv_FindAndSelectOccupiedSlot_CheckLetter
 * Potion slot (7) is empty in the search: select the letter slot ($F) if the letter is held.
 *
 * The potion test after it is never true from the loop, which comes here only with InvPotion = 0.
 */
void Inv_FindAndSelectOccupiedSlot_CheckLetter(u8 tries /*X*/)
{
    if (InvItems[ItemSlot_Letter] == 0) {
        Inv_FindAndSelectOccupiedSlot_Next(tries, ItemSlot_Potion);
        return;
    }
    if (InvPotion == 0) {
        Inv_FindAndSelectOccupiedSlot_Store(ItemSlot_Letter);
        return;
    }
    Inv_FindAndSelectOccupiedSlot_Store(ItemSlot_Potion);
}

/* ------------------------------------------------------------------------------------------------
 * Item_DrawInInventoryWithX  bank 5 $B81C                               asm:Item_DrawInInventoryWithX
 * Draws the item of item slot X at ([00], [01]) (copies X to Y, then Item_DrawInInventory).
 *
 * Item_DrawInInventory sets [04] from InvItems, so a value the caller put in [04] is lost.
 */
void Item_DrawInInventoryWithX(u8 item_slot /*X*/)
{
    Item_DrawInInventory(item_slot, item_slot);
}

/* ------------------------------------------------------------------------------------------------
 * Inv_StepItemSlotInSearchDir  bank 5 $B821                           asm:Inv_StepItemSlotInSearchDir
 * Steps the item slot in Y one place around the ring 0-8 in the direction held in SubmenuSearchDir.
 *
 * Bit 0 forward, else bit 1 backward, neither: no step. Only $FF and 9 wrap, so the result is in 0-8 only if
 * slot was.
 */
u8 Inv_StepItemSlotInSearchDir(u8 slot /*Y*/)  /* returns Y */
{
    u8 dir = SubmenuSearchDir & Dir_Horizontal;
    if (dir == Dir_None)
        return slot;
    if (dir & Dir_Right)
        slot++;
    else
        slot--;
    if (slot == (u8)(ItemSlot_Boomerangs - 1))
        slot = SelectableSlots - 1;
    if (slot == SelectableSlots)
        slot = ItemSlot_Boomerangs;
    return slot;
}

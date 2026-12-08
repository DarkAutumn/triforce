/* bank7/room-item-draw.c: asm/bank7/room-item-draw.asm as pseudo-C.
 *
 * Drawing items: the room item (object slot $13), carried by the monster in slot 1 when that is a Like-Like,
 * Stalfos or Gibdo; any item object by item id; an inventory item by item slot; the palette and the flashing.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define ItemValue       Tmp[0x04]   /* the grade or amount: the palette base of some slots */
#define SpriteFrame     Tmp[0x0C]   /* the sprite writer's frame */

#define CarrierSlot         1       /* the only slot tested for a carrier */
#define NoItem              0x3F    /* RoomItemId */

/* Flashing. */
#define FlashLifetime       0xF0    /* from here an item is drawn on odd values only */
#define DescriptorValueMask 0x0F
#define UnusedDescriptor    0x30    /* no Item_IdToDescriptor entry: the value would be $FF */
#define UnusedValue         0xFF

/* Item slots. */
#define Slot_Sword          0x00
#define Slot_Arrow          0x02
#define Slot_Candle         0x04
#define Slot_Potion         0x07
#define Slot_Ring           0x0B
#define Slot_Rupee          0x16
#define Slot_Heart          0x19
#define Slot_TriforcePiece  0x1A
#define Slot_TriforceOfPower 0x1B
#define Slot_MagicSwordImage 0x20   /* a pseudo slot: the magic sword's tile */
#define MagicSwordPalette   2
#define FlashPeriodBit      0x08    /* FrameCounter bit 3: 8 frames each */
#define FlashPaletteA       1
#define FlashPaletteB       2
#define ItemWriterIndex     0x0F    /* nonzero: the writer advances the rolling sprite index */

/* ------------------------------------------------------------------------------------------------
 * Item_DrawRoomItemOnMonster  bank 7 $E6DD                                 asm:Item_DrawRoomItemOnMonster
 * Moves the room item (object slot $13) onto the monster in object slot 1 and draws it there.
 *
 * carrier_index = 1: the position and the lifetime byte used to draw are the monster's (the lifetime byte is
 * its position fraction). The room item keeps the monster's last position: there it lies once slot 1 holds
 * another type.
 */
void Item_DrawRoomItemOnMonster(u8 carrier_index /*X*/)
{
    ObjX[RoomItem_Id] = ObjX[CarrierSlot];
    ObjY[RoomItem_Id] = ObjY[CarrierSlot];
    Item_DrawRoomItemAtSlot(carrier_index);
}

/* ------------------------------------------------------------------------------------------------
 * Item_DrawObject_PopAndReturn  bank 7 $E6E8                             asm:Item_DrawObject_PopAndReturn
 * Exit of Item_DrawObject when the item is not drawn this frame: drops the saved item id, returns.
 */
void Item_DrawObject_PopAndReturn(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Item_MoveAndDrawRoomItem  bank 7 $E6EA                                     asm:Item_MoveAndDrawRoomItem
 * Draws the room item if the room has one that is still there, on the slot 1 monster if it carries it.
 *
 * Not drawn when the room's "item taken" flag is set, when ObjState of slot $13 is negative (not active) or
 * when RoomItemId is $3F (none). A carrier is known by the type in slot 1 only.
 */
void Item_MoveAndDrawRoomItem(void)
{
    u8 room_id;
    if (!RoomFlags_GetItemTaken(&room_id))
        return;                         /* inlined here: the RTS of asm:Item_DrawObject_PopAndReturn, as below */
    if ((s8)ObjState[RoomItem_Id] < 0)
        return;
    if (RoomItemId == NoItem)
        return;

    u8 type = ObjType[CarrierSlot];
    if (type == LikeLike || type == Stalfos || type == Gibdo) {
        Item_DrawRoomItemOnMonster(CarrierSlot);
        return;
    }
    Item_DrawRoomItemAtSlot(RoomItem_Id);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Item_DrawRoomItemAtSlot  bank 7 $E70C                                       asm:Item_DrawRoomItemAtSlot
 * Draws the room item (RoomItemId) at the position of object slot X; falls into Item_DrawObject.
 */
void Item_DrawRoomItemAtSlot(u8 obj_index /*X*/)
{
    Item_DrawObject(RoomItemId, obj_index);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Item_DrawObject  bank 7 $E70E                                                       asm:Item_DrawObject
 * Draws item id A at the position of object slot X, flashing while its lifetime byte is >= $F0.
 *
 * x_in: the object slot whose position and lifetime byte are used.
 * From $F0 the item is drawn only on odd values. The lifetime byte is an alias of the slot's position
 * fraction: for a carried room item (slot 1) it is whatever the monster keeps there. ItemValue = the value
 * nibble of the item's descriptor (grade or amount), the palette base of some slots (Item_DrawBySlot).
 */
void Item_DrawObject(u8 item_id /*A*/, u8 x_in /*X*/)
{
    u8 lifetime = Item_ObjItemLifetime[x_in];
    if (lifetime >= FlashLifetime && !(lifetime & 1))
        return;                         /* asm: Item_DrawObject_PopAndReturn */
    Anim_FetchObjPosForSpriteDescriptor(x_in);

    u8 descriptor = Item_IdToDescriptor[item_id];
    ItemValue = descriptor == UnusedDescriptor ? UnusedValue : descriptor & DescriptorValueMask;
    u8 slot = Item_IdToSlot[item_id];
    Item_DrawBySlot(slot, slot);
}

/* ------------------------------------------------------------------------------------------------
 * Item_DrawInInventory  bank 7 $E735                                             asm:Item_DrawInInventory
 * Draws the item of an item slot as Link owns it: palette base = the inventory value of the slot.
 *
 * [00] and [01] hold the pixel position.
 */
void Item_DrawInInventory(u8 slot /*X*/, u8 image_slot /*Y*/)
{
    ItemValue = InvItems[slot];
    Item_DrawBySlot(slot, image_slot);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Item_DrawBySlot  bank 7 $E73A                                                       asm:Item_DrawBySlot
 * Picks the sprite palette for an item slot and writes its sprites.
 *
 * The palette (the sprite attribute):
 * - rupee, heart, Triforce piece, Triforce of Power: 1 or 2, switching every 8 frames;
 * - sword, arrow, candle, potion, ring: ItemValue plus the table's value ($FF for sword and arrow, 0 for the
 *   others): the grade picks the colour; the sword with palette 2, the magic sword, has its own image;
 * - any other slot: Item_SlotToPaletteOffsetsOrValues itself.
 * image_slot is the slot whose tiles are drawn ([00] and [01] hold the pixel position).
 */
void Item_DrawBySlot(u8 slot /*X*/, u8 image_slot /*Y*/)
{
    u8 palette = Item_SlotToPaletteOffsetsOrValues[slot];
    if (slot == Slot_Rupee || slot == Slot_TriforcePiece || slot == Slot_TriforceOfPower || slot == Slot_Heart)
        palette = (FrameCounter & FlashPeriodBit) ? FlashPaletteB : FlashPaletteA;

    if (slot == Slot_Sword || slot == Slot_Candle || slot == Slot_Arrow || slot == Slot_Potion
        || slot == Slot_Ring) {
        palette += ItemValue;
        if (slot == Slot_Sword && palette == MagicSwordPalette)
            image_slot = Slot_MagicSwordImage;
    }
    SpriteFrame = 0;                    /* frame 0; the writer sets it again */
    Anim_WriteStaticItemSpritesWithAttributes(palette, ItemWriterIndex, image_slot);
}

/* bank1/take-item.c: src/bank1/take-item.asm as pseudo-C (code bank 1, run from RAM).
 *
 * Picking up items: the "item taken" room flag, the pickup range test for the room item and dropped items,
 * and Item_Take, which applies every item's effect on the inventory, hearts and rupees. Item slot n is the
 * byte InvItems[n]; Item_IdToSlot gives an item's slot, Item_IdToDescriptor its class (high nibble) and
 * value (low nibble). Class 0 sets the slot to the value, class 1 adds it, class 2 keeps the higher grade.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define RoomFlagsPtr    0x00         /* [00:01]: RoomFlags_Get's pointer */
#define HeartsLeft      Tmp[0x01]    /* Item_TakeHeartsNoSound: hearts still to add, minus 1 */
#define ItemFlagsPtr    0x08         /* [08:09]: RoomFlags_GetItemTaken's pointer */
#define FullHearts      Tmp[0x00]    /* Inv_CompareHeartsToContainers */
#define TakenItemId     Tmp[0x04]
#define ItemValue       Tmp[0x0A]    /* the descriptor's value nibble */

#define RoomFlag_ItemTaken  0x10
#define LinkState_HaltMask  0xC0     /* Link is halted when ObjState & $C0 = $40 */
#define RoomItem_Id         0x13     /* the room item's object slot */
#define ItemTakeLifetime    0xF0     /* a dropped item can be taken once its lifetime is below this */
#define PickupRange         9
#define LinkPickupDY        3        /* Link's Y is tested 3 pixels lower */
#define ItemTaken           0xFF     /* ObjState and ObjY of a taken item */

/* Descriptors. */
#define Descriptor_ValueMask 0x0F
#define Descriptor_ClassMask 0xF0
#define Class_Set           0x00
#define Class_Amount        0x10
#define Class_Grade         0x20
#define Byte_Max            0xFF

/* Item ids and slots. */
#define Item_TriforceOfPower    0x0E
#define Slot_Bombs          0x01
#define Slot_Potion         0x07
#define Slot_Ring           0x0B
#define Slot_Compass        0x10
#define Slot_Map            0x11
#define Slot_Fairy          0x14
#define Slot_Rupee          0x16
#define Slot_Key            0x17
#define Slot_HeartContainer 0x18     /* = HeartValues */
#define Slot_Heart          0x19
#define Slot_TriforcePiece  0x1A
#define Slot_TriforceOfPower 0x1B
#define Slot_FiveRupees     0x1C
#define Level9SlotShift     2        /* the compass and map of level 9 are two slots further */
#define MaxPotionDoses      2
#define FiveRupees          5

/* Sounds and the lift. */
#define Tune1_ItemTaken     0x08     /* Tune1Request */
#define Tune1_PowerTriforce 0x02
#define Tune1_Rupee         0x01
#define Tune0_KeyTaken      0x08     /* Tune0Request */
#define Song_Item           0x08     /* SongRequest */
#define ItemLiftTime        0x80

#define MaxHeartContainers  0xF0     /* HeartValues: containers - 1 = $F in the high nibble */
#define OneContainerAndHeart 0x11
#define Hearts_FullMask     0x0F
#define NibbleShift         4
#define FullPartialHeart    0xFF
#define LevelIndexMask      0x07     /* level 1-8: bit (level - 1); level 9: bit 0 of the level-9 slot */
#define Level9Index         8
#define MenuPaletteLinkColor 20      /* offset of Link's color in a save slot's menu palette row */
#define SignBit             0x80     /* the sign of a byte taken as signed (the N flag) */

/* ------------------------------------------------------------------------------------------------
 * RoomFlags_SetItemTaken  bank 1 (RAM) $730C                                  asm:RoomFlags_SetItemTaken
 * Sets bit $10 ("item taken") in the current room's flags.
 *
 * The same bit serves dungeon room items and overworld cave items and offers.
 */
void RoomFlags_SetItemTaken(void)
{
    u8 room_id;
    u8 flags = RoomFlags_Get(&room_id);
    MEM[(u16)(W16(RoomFlagsPtr) + room_id)] = flags | RoomFlag_ItemTaken;
}

/* ------------------------------------------------------------------------------------------------
 * RoomFlags_GetItemTaken  bank 1 (RAM) $7314                                  asm:RoomFlags_GetItemTaken
 * Tests bit $10 ("item taken") of the current room's flags.
 *
 * Returns true (Z) when the item was not taken; *room_id = RoomId (Y). Leaves [08:09].
 */
bool RoomFlags_GetItemTaken(u8 *room_id /*Y*/)  /* returns Z */
{
    Tmp[ItemFlagsPtr] = (&LevelInfo_WorldFlagsAddr)[0];
    Tmp[ItemFlagsPtr + 1] = (&LevelInfo_WorldFlagsAddr)[1];
    *room_id = RoomId;
    return !(MEM[(u16)(W16(ItemFlagsPtr) + RoomId)] & RoomFlag_ItemTaken);
}

/* ------------------------------------------------------------------------------------------------
 * Item_TryTakeRoomItem  bank 1 (RAM) $7328                                      asm:Item_TryTakeRoomItem
 * Lets Link take the room item (object slot $13) if he is in range; run every frame in play.
 *
 * Refused while Link is halted, once the room's "item taken" flag is set, or while the item's state is
 * negative (hidden or absent).
 */
void Item_TryTakeRoomItem(void)  /* clobbers X */
{
    if ((ObjState[Link_Id] & LinkState_HaltMask) == LinkState_Halted)
        return;                         /* inlined here: RoomFlags_GetItemTaken's RTS, as all below */
    u8 room_id;
    if (!RoomFlags_GetItemTaken(&room_id))
        return;
    if ((s8)ObjState[RoomItem_Id] < 0)
        return;
    TakenItemId = RoomItemId;              /* ObjRoomItemId[RoomItem_Id] */
    Item_TryTake(RoomItem_Id);          /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Item_TryTake  bank 1 (RAM) $733F                                                     asm:Item_TryTake
 * Takes item object X if Link's position is within range of it, and applies the item.
 *
 * Range: |ObjX - item X| < 9 and |ObjY + 3 - item Y| < 9 (Drop_UpdateItem puts a weapon's position in
 * slot 0's place). A dropped item flashes, untakeable, until its lifetime falls below ItemTakeLifetime.
 * A taken item gets ObjState and ObjY = ItemTaken; the room item also sets the room flag.
 */
void Item_TryTake(u8 item_index /*X*/)  /* clobbers X */
{
    if (Item_ObjItemLifetime[item_index] >= ItemTakeLifetime)
        return;                         /* inlined here: asm:Item_Take_Return, as below */
    u8 dy = ObjY[Link_Id] + LinkPickupDY - ObjY[item_index];
    if (Math_Abs(dy, dy & SignBit) >= PickupRange)
        return;
    u8 dx = ObjX[Link_Id] - ObjX[item_index];
    if (Math_Abs(dx, dx & SignBit) >= PickupRange)
        return;

    ObjState[item_index] = ItemTaken;
    ObjY[item_index] = ItemTaken;
    if (item_index == RoomItem_Id)
        RoomFlags_SetItemTaken();
    Item_Take(TakenItemId);             /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Item_Take  bank 1 (RAM) $7370                                                           asm:Item_Take
 * Gives Link an item: plays its sound, starts the lift outside mode 5, and updates the inventory.
 *
 * Outside the play mode (caves, cellars) Link holds the item up: ItemLiftTimer, the item song,
 * ItemTypeToLift = the id (a bomb, id 0, is then held by nobody, though timer and song start). Class 0 items
 * other than the map, compass and Triforces just get their slot set to 1 (the clock and the letter too).
 */
void Item_Take(u8 item_id /*A*/)  /* clobbers X */
{
    Tune1Request = item_id == Item_TriforceOfPower ? Tune1_PowerTriforce : Tune1_ItemTaken;
    if (GameMode != Mode_Play) {
        ItemLiftTimer = ItemLiftTime;
        SongRequest = Song_Item;
        ItemTypeToLift = item_id;
    }

    u8 slot = Item_IdToSlot[item_id];
    u8 descriptor = Item_IdToDescriptor[item_id];
    ItemValue = descriptor & Descriptor_ValueMask;
    u8 item_class = descriptor & Descriptor_ClassMask;
    if (item_class != Class_Set) {
        Item_Take_CheckClass1(item_class, slot);
        return;
    }
    if (slot == Slot_Map || slot == Slot_Compass || slot == Slot_TriforcePiece || slot == Slot_TriforceOfPower) {
        Item_TakeClass0PerLevel(slot);
        return;
    }
    Item_Take_SetValue(ItemValue, slot);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Item_Take_SetValue  bank 1 (RAM) $73B5                                          asm:Item_Take_SetValue
 * Stores A in item slot Y (InvItems+Y); the class 1 code jumps here with its capped sum.
 */
void Item_Take_SetValue(u8 value /*A*/, u8 slot /*Y*/)
{
    InvItems[slot] = value;
}

/* ------------------------------------------------------------------------------------------------
 * Item_Take_Return  bank 1 (RAM) $73B8                                              asm:Item_Take_Return
 * Shared RTS of Item_TryTake, Item_Take and the heart container code.
 */
void Item_Take_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Item_Take5Rupees  bank 1 (RAM) $73B9                                              asm:Item_Take5Rupees
 * Takes a 5-rupee item: five times Item_TakeOneRupee (InvRupeesToAdd + 5).
 */
void Item_Take5Rupees(void)
{
    for (int i = 0; i < FiveRupees; i++)
        Item_TakeOneRupee();
}

/* ------------------------------------------------------------------------------------------------
 * Item_Take_CheckClass1  bank 1 (RAM) $73C2                                    asm:Item_Take_CheckClass1
 * Second part of Item_Take: handles class 1 (amount) items and passes classes 2 and 3 on.
 *
 * Amounts: rupees go to InvRupeesToAdd; hearts and the fairy to Item_TakeHeartsNoSound; a heart container
 * adds one container and one full heart (none past 16). Keys, bombs and the blue potion add, capped at $FF,
 * the potion at MaxPotionDoses and bombs at InvMaxBombs. Class 3 (no item has it) stores $FF, capped too.
 */
void Item_Take_CheckClass1(u8 item_class /*A*/, u8 slot /*Y*/)  /* clobbers X */
{
    u8 value;
    if (item_class == Class_Amount) {
        switch (slot) {
        case Slot_HeartContainer:
            if (InvItems[slot] >= MaxHeartContainers)
                return;
            Item_Take_SetValue(InvItems[slot] + OneContainerAndHeart, slot);
            return;
        case Slot_FiveRupees:
            Item_Take5Rupees();
            return;
        case Slot_Rupee:
            Item_TakeOneRupee();
            return;
        case Slot_Heart:
            Item_TakeHearts();
            return;
        }
        if (slot == Slot_Key)
            Sfx_PlayKeyTakenTune();
        if (slot == Slot_Fairy) {
            Item_TakeHeartsNoSound();
            return;
        }
        u16 sum = ItemValue + InvItems[slot];
        value = sum > Byte_Max ? Byte_Max : (u8)sum;
    } else if (item_class == Class_Grade) {
        Item_TakeClass2Grade(slot);
        return;
    } else {
        value = Byte_Max;
    }

    if (slot == Slot_Potion && value > MaxPotionDoses)
        value = MaxPotionDoses;
    if (slot == Slot_Bombs && value >= InvMaxBombs)
        value = InvMaxBombs;
    Item_Take_SetValue(value, slot);
}

/* ------------------------------------------------------------------------------------------------
 * Item_TakeClass0PerLevel  bank 1 (RAM) $7419                                asm:Item_TakeClass0PerLevel
 * Class 0 items kept per level: map, compass, Triforce piece; passes the Triforce of Power on.
 *
 * Sets bit (level - 1) of the slot; in level 9 bit 0 of the slot two further (compass and map of level 9).
 * The map also triggers the status bar map; a Triforce piece ends the mode for mode $12. Nothing in the
 * overworld. Quirk kept: a Triforce piece taken in level 9 would set bit 0 of slot $1C and not end the mode.
 */
void Item_TakeClass0PerLevel(u8 slot /*Y*/)  /* clobbers X */
{
    if (CurLevel == Level_Overworld)
        return;
    if (slot == Slot_TriforceOfPower) {
        Item_Take_GoPowerTriforce();
        return;
    }
    if (slot == Slot_Map)
        StatusBarMapTrigger = 1;

    u8 level_index = CurLevel - 1;
    if (level_index >= Level9Index)
        slot += Level9SlotShift;
    InvItems[slot] |= Util_BitMasks[level_index & LevelIndexMask];

    if (slot != Slot_TriforcePiece)
        return;
    Mode_End();
    GameMode = Mode_EndLevel;
}

/* ------------------------------------------------------------------------------------------------
 * Item_TakeHearts  bank 1 (RAM) $744B                                                asm:Item_TakeHearts
 * Takes a heart: plays the heart/key tune, then adds [0A] + 1 hearts.
 */
void Item_TakeHearts(void)  /* clobbers X */
{
    Sfx_PlayKeyTakenTune();
    Item_TakeHeartsNoSound();           /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Item_TakeHeartsNoSound  bank 1 (RAM) $744E                                  asm:Item_TakeHeartsNoSound
 * Adds [0A] + 1 full hearts to Link's health, stopping at his heart containers (fairy: 3 hearts).
 *
 * One full heart per step while full hearts < containers - 1 (the last heart is always the partial one);
 * then HeartPartial is filled and the rest is dropped.
 */
void Item_TakeHeartsNoSound(void)  /* clobbers X */
{
    HeartsLeft = ItemValue;
    for (;;) {
        if (Inv_CompareHeartsToContainers()) {
            if (HeartPartial != FullPartialHeart)
                HeartPartial = FullPartialHeart;
            return;
        }
        HeartValues++;
        if ((s8)--HeartsLeft < 0)
            return;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Inv_CompareHeartsToContainers  bank 1 (RAM) $746C                    asm:Inv_CompareHeartsToContainers
 * Compares Link's full hearts (low nibble of HeartValues) with containers - 1 (high nibble).
 *
 * Returns true (Z) when they are equal: no room for another full heart. Leaves FullHearts.
 */
bool Inv_CompareHeartsToContainers(void)  /* returns Z */
{
    FullHearts = HeartValues & Hearts_FullMask;
    return (HeartValues >> NibbleShift) == FullHearts;
}

/* ------------------------------------------------------------------------------------------------
 * Item_Take_GoPowerTriforce  bank 1 (RAM) $747C                            asm:Item_Take_GoPowerTriforce
 * Triforce of Power taken in a dungeon: switches bank 1 in and jumps to Item_BeginPowerTriforceFanfare
 * (the fanfare).
 */
void Item_Take_GoPowerTriforce(void)
{
    Item_BeginPowerTriforceFanfare();   /* in bank 1, switched in first */
}

/* ------------------------------------------------------------------------------------------------
 * Item_TakeClass2Grade  bank 1 (RAM) $7484                                      asm:Item_TakeClass2Grade
 * Class 2 items (sword, candle, arrow, ring, red potion): keeps the higher grade; a ring recolors Link.
 *
 * A ring stored patches Link's color for InvRing into the save slot's menu palette row, then into the
 * level palette (Palette_PatchLinkColorAndCueLevelPalettes, which also cues the transfer).
 */
void Item_TakeClass2Grade(u8 slot /*Y*/)  /* clobbers X */
{
    if (ItemValue < InvItems[slot])
        return;                         /* inlined here: asm:Item_TakeOneRupee_Return, as below */
    InvItems[slot] = ItemValue;
    if (slot != Slot_Ring)
        return;
    u8 color = Link_TunicColorsByRing[InvRing];
    Transfer_MenuPalettesBuf[MenuPaletteLinkColor + Palette_SaveSlotRowOffsets[CurSaveSlot]] = color;
    Palette_PatchLinkColorAndCueLevelPalettes();
}

/* ------------------------------------------------------------------------------------------------
 * Item_TakeOneRupee  bank 1 (RAM) $74A3                                            asm:Item_TakeOneRupee
 * Takes one rupee: plays the rupee tune and adds 1 to InvRupeesToAdd (credited to InvRupees later).
 */
void Item_TakeOneRupee(void)
{
    Tune1Request = Tune1_Rupee;
    InvRupeesToAdd++;
}

/* ------------------------------------------------------------------------------------------------
 * Item_TakeOneRupee_Return  bank 1 (RAM) $74AB                              asm:Item_TakeOneRupee_Return
 * Shared RTS of Item_TakeOneRupee and Item_TakeClass2Grade.
 */
void Item_TakeOneRupee_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_PlayKeyTakenTune  bank 1 (RAM) $74AC                                      asm:Sfx_PlayKeyTakenTune
 * Plays the tune for taking a key or a heart: cancels the Tune1 request, requests Tune0 8.
 */
void Sfx_PlayKeyTakenTune(void)
{
    Tune1Request = 0;
    Tune0Request = Tune0_KeyTaken;
}

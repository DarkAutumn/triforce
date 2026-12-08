/* bank4/drop-items.c: src/bank4/drop-items.asm as pseudo-C.
 *
 * What a dead monster leaves behind. Its type puts it in one of four drop groups; the item is the group's
 * entry for the kill cycle (0-9), dropped on a random roll under the group's rate. A fairy comes instead
 * at 16 kills without harm, and a forced help drop (5 rupees, or a bomb) at 10. The dropped item object
 * (type $60) ages, flashes for its first frames, and is taken by Link or by his sword, arrow, rod or
 * boomerang. Also the HP nibble extractor, the boss death cry and bank 4's copy of Obj_DestroyMonster.
 */
#include "../zelda.h"

#define HpOddTypeBit        0x01   /* odd types take the low nibble of the pair, even the high one */
#define HpHighNibble        0xF0

#define Effect_BossDeath    0x80   /* EffectRequest: the noise of a boss's death */

#define NoDropTypeCount     7
#define Group0TypeCount     6
#define Group1TypeCount     9
#define Group2TypeCount     9
#define Stalfos             0x2A   /* in slot 1, with Gibdo: carries the room item, drops nothing */
#define Gibdo               0x30
#define RoomItemCarrier_Id  0x01

#define FairyKillCount      0x10   /* WorldKillCount at the death's end: a fairy, always */
#define HelpDropKillCount   0x0A   /* HelpDropCount from this: a forced drop */

/* Item ids. */
#define Item_Bomb           0x00
#define Item_FiveRupees     0x0F
#define Item_Fairy          0x23
#define Item_Taken          0xFF   /* Item_TryTake marks a taken item so */
#define NewItemLifetime     0xFF   /* drops 1 on odd frames: about 510 frames; flashes while >= $F0 */

#define LinkHaltMask        0xC0   /* Link is halted when ObjState AND this = LinkState_Halted */
#define ItemTakerCount      4      /* Drop_ItemTakerObjSlots, tested from the last: arrow, sword, boomerang, Link */
#define InactiveWeaponBit   0x80

/* Scratch bytes. */
#define HpPairType      Tmp[0x00]   /* Obj_ExtractStartHp: the object type */
#define DroppedItem     Tmp[0x00]   /* Drop_SetUpItem: the item id */
#define DropGroup       Tmp[0x01]   /* 0-3 */
#define ItemToTake      Tmp[0x04]   /* Item_TryTake: the item id */
#define TakerNumber     Tmp[0x0D]   /* 1-based index into Drop_ItemTakerObjSlots, 4 down to 1 */

/* ------------------------------------------------------------------------------------------------
 * Obj_ExtractStartHp  bank 4 $B000                                              asm:Obj_ExtractStartHp
 * Extracts one object type's starting HP from a packed byte of Obj_TypeHpPairs.
 *
 * HpPairType = the type. The HP is the type's nibble * $10. Weapon damages are multiples of $10 too.
 */
u8 Obj_ExtractStartHp(u8 hp_pair /*A*/)
{
    if (HpPairType & HpOddTypeBit)
        return hp_pair << 4;                 /* the low nibble, moved up */
    return hp_pair & HpHighNibble;
}

/* ------------------------------------------------------------------------------------------------
 * Sample_PlayBossDeathCry  bank 4 $B010                                    asm:Sample_PlayBossDeathCry
 * Requests the boss death sounds: DMC sample 2 (the boss cry) and noise effect $80.
 */
void Sample_PlayBossDeathCry(void)
{
    SampleRequest = Sample_BossCry;
    EffectRequest = Effect_BossDeath;
}

/* Whether type is one of the count types of a drop table. */
static bool TypeInList(u8 type, const u8 *types, u8 count)
{
    for (s8 k = count - 1; k >= 0; k--)
        if (types[k] == type)
            return true;
    return false;
}

/* ------------------------------------------------------------------------------------------------
 * Drop_SetUpItem  bank 4 $B06A                                                      asm:Drop_SetUpItem
 * Decides what a monster that finished dying drops, and makes the slot that item or frees it.
 *
 * item_index = the slot, already type $60; Item_ObjMonsterType = the dead monster's type. In order:
 * 1. a type of Drop_NoDropTypes drops nothing;
 * 2. a Stalfos or Gibdo in slot 1 (it carried the room item) drops nothing;
 * 3. the table item is Drop_ItemTable[group * 10 + WorldKillCycle] (the cycle was already advanced for
 *    this kill);
 * 4. WorldKillCount = $10: a fairy instead, always;
 * 5. else HelpDropCount >= $0A: a bomb if IsHelpDropBomb, else 5 rupees, always;
 * 6. else the table item, if this slot's Random byte is below the group's rate.
 * 4 and 5 zero both help counters. WorldKillCount is not changed here: every death that ends while it
 * reads $10 gives a fairy.
 */
void Drop_SetUpItem(u8 item_index /*X*/)
{
    DropGroup = 0;
    u8 type = Item_ObjMonsterType[item_index];
    if (TypeInList(type, Drop_NoDropTypes, NoDropTypeCount)) {
        Obj_DestroyMonster_Bank4(item_index);
        return;
    }
    if (!TypeInList(type, Drop_Group0Types, Group0TypeCount)) {
        DropGroup++;
        if (!TypeInList(type, Drop_Group1Types, Group1TypeCount)) {
            DropGroup++;
            if (!TypeInList(type, Drop_Group2Types, Group2TypeCount))
                DropGroup++;                 /* every other type */
        }
    }

    /* asm:Drop_SetUpItem@Found */
    if (item_index == RoomItemCarrier_Id && (type == Stalfos || type == Gibdo)) {
        Obj_DestroyMonster_Bank4(item_index);
        return;
    }

    /* asm:Drop_SetUpItem@LookUpItem */
    DroppedItem = Drop_ItemTable[(u8)(Drop_GroupRowOffsets[DropGroup] + WorldKillCycle)];
    bool forced = true;
    u8 forced_item;
    if (WorldKillCount == FairyKillCount)
        forced_item = Item_Fairy;
    else if (HelpDropCount >= HelpDropKillCount)
        forced_item = IsHelpDropBomb ? Item_Bomb : Item_FiveRupees;
    else
        forced = false;

    if (forced) {
        DroppedItem = forced_item;
        HelpDropCount = 0;
        IsHelpDropBomb = 0;
    } else if (Random[item_index] >= Drop_GroupRates[DropGroup]) {
        Obj_DestroyMonster_Bank4(item_index);     /* the roll failed: no drop */
        return;
    }

    /* asm:Drop_SetUpItem@Commit */
    Item_ObjItemLifetime[item_index] = NewItemLifetime;
    Item_ObjItemId[item_index] = DroppedItem;
    if (DroppedItem == Item_Fairy)
        Fairy_Init(item_index);              /* a fairy flies */
}

/* ------------------------------------------------------------------------------------------------
 * Drop_UpdateItem  bank 4 $B0FC                                                    asm:Drop_UpdateItem
 * Updates a dropped item (type $60): ages it, draws it, and lets Link or his weapons take it.
 *
 * item_index = CurObjIndex. Takers, in
 * order: slot $12 (arrow or rod), $0D (sword), $0F (boomerang or food), then Link. A weapon slot counts
 * while its state is nonzero with bit 7 clear, whatever object is in it; the taker's position stands
 * in for Link's in Item_TryTake. Nothing is taken while Link is halted, but the item keeps aging.
 */
void Drop_UpdateItem(u8 item_index /*X*/)  /* clobbers X */
{
    if (FrameCounter & 1)
        Item_ObjItemLifetime[item_index]--;
    if (Item_ObjItemLifetime[item_index] == 0) {
        Obj_DestroyMonster_Bank4(item_index);
        return;
    }

    u8 item_id = Item_ObjItemId[item_index];
    if (item_id == Item_Fairy)
        Fairy_Update(item_index);            /* a fairy moves and draws itself */
    else
        Item_DrawObject(item_id, item_index);

    if ((ObjState[Link_Id] & LinkHaltMask) == LinkState_Halted)
        return;

    TakerNumber = ItemTakerCount;
    do {
        u8 link_x = ObjX[Link_Id], link_y = ObjY[Link_Id];
        u8 taker = Drop_ItemTakerObjSlots[TakerNumber - 1];
        ObjX[Link_Id] = ObjX[taker];
        ObjY[Link_Id] = ObjY[taker];

        u8 taker_state = ObjState[taker];
        bool can_take = taker == Link_Id || (taker_state != 0 && !(taker_state & InactiveWeaponBit));
        if (can_take) {
            ItemToTake = Item_ObjItemId[CurObjIndex];
            Item_TryTake(CurObjIndex);
        }

        ObjY[Link_Id] = link_y;
        ObjX[Link_Id] = link_x;
        if (Item_ObjItemId[CurObjIndex] == Item_Taken) {
            Obj_DestroyMonster_Bank4(CurObjIndex);
            return;
        }
    } while (--TakerNumber != 0);
}

/* ------------------------------------------------------------------------------------------------
 * Obj_DestroyMonster_Bank4  bank 4 $B15F                                  asm:Obj_DestroyMonster_Bank4
 * Frees an object slot: type 0, no knockback, timer, state and invincibility timer cleared.
 *
 * Bank 4's own copy of Obj_DestroyMonster: the slot is flagged uninitialized, in metastate 1.
 */
void Obj_DestroyMonster_Bank4(u8 obj_index /*X*/)
{
    ObjType[obj_index] = 0;
    Shove_SetDirAndDistance(Dir_None, obj_index);
    ObjTimer[obj_index] = 0;
    ObjState[obj_index] = 0;
    ObjInvincibilityTimer[obj_index] = 0;
    ObjUninitialized[obj_index] = 0xFF;
    ObjMetastate[obj_index] = 1;             /* the spawn cloud's first step, for the next object */
}

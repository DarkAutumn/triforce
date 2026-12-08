/* bank1/cave-init-person-text.c: asm/bank1/cave-init-person-text.asm as pseudo-C (code bank 1).
 *
 * The init of a cave person (object type $6A + cave index, in slot 1, between two standing fires): its
 * text, its three wares and prices from the level data, the cave flags, and the money game's amounts,
 * which are drawn when the person appears, not when Link picks. Link is halted until the text is typed.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define WareFlags       (&Tmp[0x00]) /* the top 2 bits of each ware byte; [00] then gathers CaveFlags */
#define SelectorFlags   Tmp[0x03]    /* the top 2 bits of the cave's selector byte */

#define PersonX                 0x78
#define PersonY                 0x80
#define FirstCavePerson         0x6A
#define FirstAlwaysPerson       0x6E /* $6E-$70 and $73-$7A always appear; the others once only */
#define DoorRepairMan           0x71
#define LetterMan               0x72
#define FirstGiftPerson         0x7B
#define Selector_TextMask       0x3F /* Cave_PersonTextSelectors: text selector, */
#define Selector_FlagsMask      0xC0 /*   $80 pay, $40 pick up */
#define Ware_FlagsMask          0xC0 /* a ware byte's top 2 bits are cave flags */
#define WareBytes               3
#define PricesOffset            60   /* a ware's price is 60 bytes after its ware byte */
#define CaveFlag_MoneyGame      0x20
#define LineStartIndex          2    /* Person_TextboxLineAddrsLo[2]: the front of textbox line 1 */

/* The money game draw. */
#define MoneyGameOrders         6
#define OrderBandStart          0xFF /* Random[1] above this band's start (going down by $2B) picks it */
#define OrderBandWidth          0x2B
#define BigLossBit              0x01 /* Random[2]: 40 instead of 10 */
#define BigWinBit               0x02 /* Random[2]: 50 instead of 20 */
#define FixedLoss               10
#define SmallWin                20
#define BigWin                  50
#define Amount_VariableLoss     0    /* MoneyGameBaseAmounts */
#define Amount_FixedLoss        1
#define Amount_Win              2

/* The person and its fires. */
#define PersonAttr              0x81 /* ObjAttr */
#define StandingFire            0x40
#define LeftFire_Id             0x02
#define RightFire_Id            0x03
#define LeftFireX               0x48
#define RightFireX              0xA8

/* ------------------------------------------------------------------------------------------------
 * Cave_Init  bank 1 $85D0                                                                     asm:Cave_Init
 * Sets up a cave person: places it with its fires, halts Link, removes it if its gift was taken.
 *
 * Once-only persons ($6A-$6D, the door repair man, the letter man, the secret rupee givers): with the
 * room's item-taken flag set the person is removed and Link released in the same frame; the fires stay.
 */
void Cave_Init(u8 person_index /*X*/)  /* clobbers X */
{
    Person_SetUpWithFires(PersonX, person_index, PersonY);
    u8 type = ObjType[Person_Id];
    bool once_only = type == LetterMan || type == DoorRepairMan || type >= FirstGiftPerson
                  || type < FirstAlwaysPerson;
    u8 room_id;
    if (!once_only || RoomFlags_GetItemTaken(&room_id)) {
        Cave_Init_SetUpTextAndWares();
        return;
    }
    ObjType[Person_Id] = 0;
    Link_Unhalt();                              /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_Unhalt  bank 1 $85F4                                                                 asm:Link_Unhalt
 * Releases Link from the halt: ObjState of slot 0 = 0.
 */
void Link_Unhalt(void)
{
    ObjState[Link_Id] = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Cave_Init_SetUpTextAndWares  bank 1 $85F9                              asm:Cave_Init_SetUpTextAndWares
 * Loads the cave's text selector, wares, prices and cave flags; draws the money game amounts.
 *
 * The cave's 3 ware bytes are at LevelBlockAttrsE[3 * index], their prices 60 bytes further. CaveFlags
 * gathers the top 2 bits of the selector byte (pay, pick up) and of each ware byte: ware 0 minus sign
 * and heart requirement, ware 1 money game and hint, ware 2 show prices and show wares. With the money
 * game flag, Random[1] picks one of the 6 orders (order 0 for $00-$28, 1-5 in rising bands of $2B; the
 * band of 6 can never win), Random[2] the big loss and the big win; the third amount always loses 10. The
 * draw also runs for the secret rupee givers, whose update never reads it.
 */
void Cave_Init_SetUpTextAndWares(void)  /* clobbers X */
{
    u8 cave = ObjType[Person_Id] - FirstCavePerson;
    u8 selector = Cave_PersonTextSelectors[cave];
    PersonTextSelector = selector & Selector_TextMask;
    SelectorFlags = selector & Selector_FlagsMask;

    u8 offset = cave * WareBytes;               /* asm: adds 3 (cave + 1) times, from -3 */
    for (u8 ware = 0; ware < WareBytes; ware++, offset++) {
        CaveItemIds[ware] = LevelBlockAttrsE[offset];
        WareFlags[ware] = LevelBlockAttrsE[offset] & Ware_FlagsMask;
        CavePrices[ware] = LevelBlockAttrsE[offset + PricesOffset];
    }

    /* Selector bits 7-6 to 1-0 (asm: ASL / ROL / ROL), ware 2's to 3-2, ware 1's to 5-4. */
    WareFlags[0] |= SelectorFlags >> 6;
    WareFlags[0] |= WareFlags[2] >> 4;
    CaveFlags = WareFlags[0] | WareFlags[1] >> 2;

    if (CaveFlags & CaveFlag_MoneyGame) {
        u8 band = OrderBandStart;
        u8 order = MoneyGameOrders;
        while (band >= Random[1]) {
            band -= OrderBandWidth;
            if (--order == 0)
                break;
        }
        u8 src = Cave_MoneyGamePermutationEndIndexes[order];
        for (s8 i = WareBytes - 1; i >= 0; i--)
            MoneyGameOrder[i] = Cave_MoneyGamePermutations[src--];

        MoneyGameBaseAmounts[Amount_VariableLoss] = Cave_MoneyGameLossAmounts[Random[2] & BigLossBit];
        MoneyGameBaseAmounts[Amount_FixedLoss] = FixedLoss;
        MoneyGameBaseAmounts[Amount_Win] = (Random[2] & BigWinBit) ? BigWin : SmallWin;
        for (s8 i = WareBytes - 1; i >= 0; i--)
            MoneyGameAmounts[i] = MoneyGameBaseAmounts[MoneyGameOrder[i]];
    }

    PersonTextIndex = 0;
    PersonTextVramLo = Person_TextboxLineAddrsLo[LineStartIndex];
}

/* ------------------------------------------------------------------------------------------------
 * Person_SetUpWithFires  bank 1 $86A3                                        asm:Person_SetUpWithFires
 * Places a cave or dungeon person with a standing fire on each side, and halts Link.
 *
 * Quirk kept: the fire types go to the fixed slots 2 and 3, their coordinates to the slots after the
 * person's: they agree only for a person in slot 1, the only slot used.
 */
void Person_SetUpWithFires(u8 x /*A*/, u8 person_index /*X*/, u8 y /*Y*/)
{
    ObjX[person_index] = x;
    ObjY[person_index] = y;
    ObjHP[person_index] = 0;
    ObjAttr[person_index] = PersonAttr;
    ObjState[Link_Id] = LinkState_Halted;
    ObjType[LeftFire_Id] = StandingFire;
    ObjType[RightFire_Id] = StandingFire;
    ObjX[person_index + 1] = LeftFireX;
    ObjX[person_index + 2] = RightFireX;
    ObjY[person_index + 1] = y;
    ObjY[person_index + 2] = y;
}

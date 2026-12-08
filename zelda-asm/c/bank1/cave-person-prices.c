/* bank1/cave-person-prices.c: asm/bank1/cave-person-prices.asm as pseudo-C (code bank 1).
 *
 * The cave person in object slot 1: drawing it and its three wares, its state machine, and the price row
 * under the wares (prices 0-255 right-aligned in three cells, 0 left blank, an optional minus sign).
 * The medicine shop stands idle until Link shows it the letter.
 */
#include "../zelda.h"

/* Scratch bytes: Text_FormatDecimalByte's digits, and the sign put before a price. */
#define Digits          (&Tmp[0x01]) /* hundreds, tens, ones */
#define PricePrefix     Tmp[0x04]

/* CaveFlags bits. */
#define CaveFlag_ShowWares      0x04
#define CaveFlag_ShowPrices     0x08
#define CaveFlag_MinusSign      0x80

/* Cave person states (ObjState of slot 1). */
#define CaveState_WritePrices   0
#define CaveState_Text          1
#define CaveState_TalkOrShop    2
#define CaveState_BlankRows     3
#define CaveState_Vanish        4    /* drawn on even frames only */
#define CaveState_Choice        5
#define CaveState_BlankRows2    6
#define CaveState_HintText      7
#define CaveState_Stay          8

#define MedicineShop            0x74
#define LetterShown             2    /* InvLetter */
#define Slot_Letter             0x0F /* SelectedItemSlot */
#define Slot_Potion             0x07
#define Tune1_Secret            0x04 /* Tune1Request */
#define FirstGiftPerson         0x7B /* the secret rupee givers: drawn unmirrored */

#define RoomItem_Id             0x13
#define Item_Rupee              0x18
#define LastWare                2
#define WareY                   0x98
#define PriceRupeeX             0x30 /* the rupee icon left of the price row */
#define PriceRupeeY             0xAB
#define CaveItem_IdMask         0x3F
#define CaveItem_None           0x3F

/* The price row record in DynTileBuf: the first cell after the icon, then 4 cells per price. */
#define PriceRowFirstCell       3
#define PriceHundreds           5
#define PriceTens               6
#define PriceOnes               7
#define PriceCells              4
#define Wares                   3
#define TextDelay               0x0A
#define PriceRowLastByte        0x10 /* the template is 17 bytes */

/* ------------------------------------------------------------------------------------------------
 * Cave_UpdatePerson  bank 1 $86DB                                                   asm:Cave_UpdatePerson
 * Updates the cave person in object slot 1: draws it and its wares, then runs its state handler.
 *
 * The medicine shop does nothing (and unhalts Link) until the letter is shown: B pressed with the letter
 * selected marks it shown, selects the potion and starts the shop in the same frame, with Link not halted
 * while its text is typed.
 */
void Cave_UpdatePerson(u8 obj_index /*X*/)  /* clobbers X */
{
    if (ObjState[Person_Id] != CaveState_Vanish || !(FrameCounter & 1)) {
        Cave_DrawPerson(obj_index);
        if (ObjType[Person_Id] == MedicineShop && InvLetter != LetterShown) {
            if (SelectedItemSlot != Slot_Letter || !(ButtonsPressed[Controller_1] & Button_B)) {
                if (ObjState[Link_Id] == LinkState_Halted)
                    Link_Unhalt();
                return;
            }
            Tune1Request = Tune1_Secret;
            InvLetter++;
            SelectedItemSlot = Slot_Potion;
        }
        Cave_DrawWares();
    }

    switch (TableJump(ObjState[Person_Id], Cave_UpdatePerson_JumpTable)) {
    case CaveState_WritePrices: Cave_State0TransferPrices();          break;
    case CaveState_Text:        Person_UpdateState_Textbox();         break;
    case CaveState_TalkOrShop:  Cave_State2TalkOrShopOrDoorCharge();  break;
    case CaveState_BlankRows:   Person_UpdateState_BlankPriceRow();   break;
    case CaveState_Vanish:      Cave_State4DelayThenHide();           break;
    case CaveState_Choice:      Cave_State5HintOrMoneyGame();         break;
    case CaveState_BlankRows2:  Person_UpdateState_BlankPriceRow();   break;
    case CaveState_HintText:    Person_UpdateState_Textbox();         break;
    case CaveState_Stay:        Cave_State8DoNothing();               break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Cave_DrawPerson  bank 1 $8736                                                       asm:Cave_DrawPerson
 * Draws the cave person at its position: unmirrored for types >= $7B, mirrored for the others.
 */
void Cave_DrawPerson(u8 person_index /*X*/)  /* clobbers X */
{
    u8 frame = Anim_FetchObjPosForSpriteDescriptor(person_index);   /* frame 0 */
    if (ObjType[Person_Id] < FirstGiftPerson)
        Anim_DrawObjectMirrored(frame, person_index);
    else
        Anim_DrawObjectNotMirrored(frame, person_index);
}

/* ------------------------------------------------------------------------------------------------
 * Cave_DrawWares  bank 1 $8749                                                         asm:Cave_DrawWares
 * Draws the cave's three wares and, when prices are shown, the rupee icon left of the price row.
 *
 * Through the room item's slot. A ware of id CaveItem_None, or taken ($FF), is not drawn.
 */
void Cave_DrawWares(void)  /* clobbers X */
{
    if (CaveFlags & CaveFlag_ShowWares) {
        for (CaveDrawWareIndex = LastWare; (s8)CaveDrawWareIndex >= 0; CaveDrawWareIndex--) {
            u8 ware = CaveDrawWareIndex;
            ObjX[RoomItem_Id] = Cave_WareXs[ware];
            ObjY[RoomItem_Id] = WareY;
            u8 item_id = CaveItemIds[ware] & CaveItem_IdMask;
            if (item_id != CaveItem_None)
                Item_DrawObject(item_id, RoomItem_Id);
        }
    }
    if (!(CaveFlags & CaveFlag_ShowPrices))
        return;
    ObjX[RoomItem_Id] = PriceRupeeX;
    ObjY[RoomItem_Id] = PriceRupeeY;
    Item_DrawObject(Item_Rupee, RoomItem_Id);
}

/* ------------------------------------------------------------------------------------------------
 * Cave_State0TransferPrices  bank 1 $878B                                  asm:Cave_State0TransferPrices
 * Cave person state 0: writes the price list if the cave shows prices, then goes to state 1.
 */
void Cave_State0TransferPrices(void)  /* clobbers X */
{
    if (!(CaveFlags & CaveFlag_ShowPrices)) {
        Person_AdvanceState();
        return;
    }
    Cave_WritePriceList();                      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Cave_WritePriceList  bank 1 $8792                                              asm:Cave_WritePriceList
 * Second entry: writes the price row with "X" after the rupee icon, sets ObjTimer+1 = $0A and
 * advances the person's state (the money game reveal calls it and then overrides the state).
 */
void Cave_WritePriceList(void)  /* clobbers X */
{
    Cave_CopyPriceListTemplate();
    Cave_WritePriceListWithChar(Chr_X);         /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Cave_WritePriceListWithChar  bank 1 $8797                              asm:Cave_WritePriceListWithChar
 * Formats the three CavePrices into the price row already copied to DynTileBuf.
 *
 * With CaveFlag_MinusSign a "-" takes the blank cell just left of the first digit (1- and 2-digit prices
 * only). The cell before each price is never written here. The first text character then waits
 * TextDelay frames.
 */
void Cave_WritePriceListWithChar(u8 first_char /*A*/)  /* clobbers X */
{
    DynTileBuf[PriceRowFirstCell] = first_char;
    CaveCurPriceIndex = 0;
    CaveCurPriceOffset = 0;
    do {
        u8 price = CavePrices[CaveCurPriceIndex];
        if (price == 0) {
            Digits[0] = Chr_Blank;
            Digits[1] = Chr_Blank;
            Digits[2] = Chr_Blank;
            PricePrefix = Chr_Blank;
        } else {
            u8 hundreds;
            Text_FormatDecimalByte(price, &hundreds);
            PricePrefix = (CaveFlags & CaveFlag_MinusSign) ? Chr_Minus : Chr_Blank;
        }
        /* The prefix goes to the rightmost blank leading cell, once at most. */
        u8 offset = CaveCurPriceOffset;
        DynTileBuf[PriceTens + offset] = Cave_SwapSpaceAndSign(Digits[1]);
        DynTileBuf[PriceHundreds + offset] = Cave_SwapSpaceAndSign(Digits[0]);
        DynTileBuf[PriceOnes + offset] = Digits[2];
        CaveCurPriceOffset += PriceCells;
        CaveCurPriceIndex++;
    } while (CaveCurPriceIndex != Wares);

    ObjTimer[Person_Id] = TextDelay;
    Person_AdvanceState();                      /* asm: BNE, always taken */
}

/* ------------------------------------------------------------------------------------------------
 * Person_CueTransferBufAndAdvanceState  bank 1 $87F2             asm:Person_CueTransferBufAndAdvanceState
 * Requests a static PPU transfer buffer and advances the person in slot 1 to its next state.
 */
void Person_CueTransferBufAndAdvanceState(u8 selector /*A*/)
{
    TileBufSelector = selector;
    Person_AdvanceState();                      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Person_AdvanceState  bank 1 $87F4                                              asm:Person_AdvanceState
 * Advances the person in object slot 1 to its next state (ObjState+1 + 1).
 */
void Person_AdvanceState(void)
{
    ObjState[Person_Id]++;
}

/* ------------------------------------------------------------------------------------------------
 * Cave_SwapSpaceAndSign  bank 1 $87F7                                          asm:Cave_SwapSpaceAndSign
 * If the given character is a blank, exchanges it with the prefix character in [04].
 */
u8 Cave_SwapSpaceAndSign(u8 tile /*A*/)  /* clobbers X */
{
    if (tile != Chr_Blank)
        return tile;
    u8 prefix = PricePrefix;
    PricePrefix = tile;
    return prefix;
}

/* ------------------------------------------------------------------------------------------------
 * Cave_CopyPriceListTemplate  bank 1 $8801                                asm:Cave_CopyPriceListTemplate
 * Copies the 17-byte price row template to the start of DynTileBuf.
 */
void Cave_CopyPriceListTemplate(void)
{
    for (s8 i = PriceRowLastByte; i >= 0; i--)
        DynTileBuf[i] = Cave_PriceListTemplateTransferBuf[i];
}

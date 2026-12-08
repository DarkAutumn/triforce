/* bank1/cave-shop.c: src/bank1/cave-shop.asm as pseudo-C (code bank 1).
 *
 * Cave person state 2 and 4: a talk-only person finishes (the door repair man charges 20 rupees); in the
 * other caves Link takes, buys or chooses a ware by standing on it; once one is taken the person and the
 * wares flicker and vanish: one ware per visit.
 */
#include "../zelda.h"

/* CaveFlags bits. */
#define CaveFlag_PickUp         0x01
#define CaveFlag_Pay            0x02
#define CaveFlag_ShowPrices     0x08 /* the rupee icon beside the prices */
#define CaveFlag_Hint           0x10
#define CaveFlag_MoneyGame      0x20
#define CaveFlag_NeedsHearts    0x40

/* Cave person states. */
#define CaveState_Choice        5    /* hint, money game, rupee gift */
#define CaveState_Stay          8

#define DoorRepairMan           0x71
#define DoorRepairCharge        20
#define WhiteSwordMan           0x6C
#define WhiteSwordHearts        0x40 /* HeartValues >= this: 5 containers whatever the health */
#define MagicSwordHearts        0xB0 /* 12 containers */
#define CaveItem_IdMask         0x3F /* CaveItemIds: the item id; the top bits are cave flags */
#define CaveItem_None           0x3F
#define CaveItem_Taken          0xFF
#define LastWare                2
#define WareY                   0x98
#define WareReachY              6    /* Link's Y nearer than this to WareY; his X exactly the ware's */
#define TakenTime               0x40
#define TileBuf_BlankTextLines12 0x1E /* TileBufSelector */
#define SignBit                 0x80 /* the sign of a byte taken as signed (the N flag) */

/* ------------------------------------------------------------------------------------------------
 * Cave_State2TalkOrShopOrDoorCharge  bank 1 $887A                   asm:Cave_State2TalkOrShopOrDoorCharge
 * Cave person state 2: talk-only persons finish (door repair charges 20); else Link may take a ware.
 *
 * The door repair man charges as soon as his text ends, whatever Link has. Wares are tested right to left,
 * and none while InvRupeesToSubtract is nonzero. A hint needs the price and goes to state 5; the money game
 * and the gift go there untested. Buying needs InvRupees >= price (posted, not taken at once). The heart
 * requirement compares the whole HeartValues byte: exactly 5 or 12 containers. Quirk kept: the price is
 * posted before the heart test, so a ware with both flags would charge Link without being taken (no person
 * has both).
 */
void Cave_State2TalkOrShopOrDoorCharge(void)  /* clobbers X */
{
    if (!(CaveFlags & CaveFlag_PickUp)) {
        ObjState[Person_Id] = CaveState_Stay;
        if (ObjType[Person_Id] != DoorRepairMan)
            return;
        InvRupeesToSubtract += DoorRepairCharge;
        RoomFlags_SetItemTaken();               /* gone on the next visit */
        return;
    }

    if (InvRupeesToSubtract != 0)
        return;
    s8 ware;
    for (ware = LastWare; ware >= 0; ware--) {
        if ((CaveItemIds[ware] & CaveItem_IdMask) == CaveItem_None)
            continue;
        if (ObjX[Link_Id] != Cave_WareXs[ware])
            continue;
        u8 dy = ObjY[Link_Id] - WareY;
        if (Math_Abs(dy, dy & SignBit) < WareReachY)
            break;
    }
    if (ware < 0)
        return;
    CaveChosenIndex = ware;

    if (CaveFlags & (CaveFlag_Hint | CaveFlag_MoneyGame)) {
        if (CaveFlags & CaveFlag_Hint) {
            if (InvRupees < CavePrices[ware])
                return;                         /* inlined here: asm:Cave_State2TalkOrShopOrDoorCharge_Return */
            Inv_PostRupeeDebit(CavePrices[ware]);
        }
        ObjState[Person_Id] = CaveState_Choice;
        return;
    }

    if (CaveFlags & CaveFlag_Pay) {
        if (InvRupees < CavePrices[ware])
            return;
        Inv_PostRupeeDebit(CavePrices[ware]);
    }
    if (CaveFlags & CaveFlag_NeedsHearts) {
        u8 needed = ObjType[Person_Id] == WhiteSwordMan ? WhiteSwordHearts : MagicSwordHearts;
        if (needed > HeartValues)
            return;
    }

    RoomFlags_SetItemTaken();                   /* once-only persons are gone on the next visit */
    u8 item_id = CaveItemIds[ware] & CaveItem_IdMask;
    CaveItemIds[ware] = CaveItem_Taken;
    Item_Take(item_id);
    Person_CueTransferBufAndAdvanceState(TileBuf_BlankTextLines12);   /* state 3 */
    ObjTimer[Person_Id] = TakenTime;            /* runs out in state 4, which removes the person */
    Cave_ClearShowPricesFlag();                 /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Cave_ClearShowPricesFlag  bank 1 $892A                                     asm:Cave_ClearShowPricesFlag
 * Clears the "show prices" cave flag ($08), which stops the rupee icon being drawn.
 */
void Cave_ClearShowPricesFlag(void)
{
    CaveFlags &= ~CaveFlag_ShowPrices;
}

/* ------------------------------------------------------------------------------------------------
 * Cave_State2TalkOrShopOrDoorCharge_Return  bank 1 $8932    asm:Cave_State2TalkOrShopOrDoorCharge_Return
 * Shared return of the state 2 handler.
 */
void Cave_State2TalkOrShopOrDoorCharge_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Cave_State4DelayThenHide  bank 1 $8933                                     asm:Cave_State4DelayThenHide
 * Cave person state 4: when the person's timer runs out, removes the person (ObjType+1 = 0).
 *
 * With the person gone its update no longer runs, so the remaining wares are neither drawn nor touchable.
 */
void Cave_State4DelayThenHide(void)
{
    if (ObjTimer[Person_Id] == 0)
        ObjType[Person_Id] = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Cave_State4DelayThenHide_Return  bank 1 $893A                       asm:Cave_State4DelayThenHide_Return
 * Shared return (also used by the money game when Link has fewer than 10 rupees).
 */
void Cave_State4DelayThenHide_Return(void)
{
}

/* bank1/life-or-money.c: src/bank1/life-or-money.asm as pseudo-C (code bank 1).
 *
 * The life-or-money man of the dungeons (type $51, slot 1): a heart container and a rupee lie at
 * OfferY; Link chooses by standing on one once the text has ended. Either payment opens the shutters and
 * sets the room's item-taken flag; the man flickers for $40 frames and is gone for good.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define Containers      Tmp[0x00]    /* the heart containers' nibble, less one */

#define LifeState_ShowCosts     0
#define LifeState_Text          1
#define LifeState_Choose        2
#define LifeState_BlankRows     3
#define LifeState_Quit          4    /* flickers: drawn on even frames only */

#define RoomItem_Id             0x13
#define OfferY                  0x98
#define OfferReachY             6    /* Link's Y nearer than this to OfferY; his X exactly the item's */
#define Choice_Life             0    /* Person_LifeOrMoneyItemXs and ...ItemIds */
#define Choice_Money            1
#define MoneyPrice              50
#define TextDelay               0x0A
#define TileBuf_LifeOrMoneyCosts 0x76 /* TileBufSelector: "-1   -50" */
#define Tune0_KeyTaken          0x08 /* Tune0Request */
#define SignBit                 0x80 /* the sign of a byte taken as signed (the N flag) */

/* HeartValues: containers - 1 in the high nibble, full hearts in the low one. */
#define Hearts_ContainersMask   0xF0
#define Hearts_FullMask         0x0F
#define Hearts_FourContainers   0x30
#define Hearts_OneContainer     0x10

/* ------------------------------------------------------------------------------------------------
 * Person_UpdateLifeOrMoney_Full  bank 1 $8BA6                           asm:Person_UpdateLifeOrMoney_Full
 * Updates the life-or-money man (type $51): draws him and the two items, then runs his state.
 */
void Person_UpdateLifeOrMoney_Full(u8 obj_index /*X*/)  /* clobbers X */
{
    if (ObjState[Person_Id] != LifeState_Quit || !(FrameCounter & 1)) {
        Person_DrawAndCheckCollisions(obj_index);
        Person_DrawLifeOrMoneyItems();
    }
    switch (TableJump(ObjState[Person_Id], Person_UpdateLifeOrMoney_JumpTable)) {
    case LifeState_ShowCosts: Person_LifeOrMoneyState0ShowCosts(); break;
    case LifeState_Text:      Person_UpdateState_Textbox();        break;
    case LifeState_Choose:    Person_LifeOrMoneyState2Choose();    break;
    case LifeState_BlankRows: Person_UpdateState_BlankPriceRow();  break;
    case LifeState_Quit:      Person_State4DelayAndQuit();         break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Person_DrawLifeOrMoneyItems  bank 1 $8BCB                               asm:Person_DrawLifeOrMoneyItems
 * Draws the heart container at ($58, $98) and the rupee at ($98, $98) through object slot $13.
 */
void Person_DrawLifeOrMoneyItems(void)  /* clobbers X */
{
    for (s8 choice = Choice_Money; choice >= Choice_Life; choice--) {
        ObjX[RoomItem_Id] = Person_LifeOrMoneyItemXs[choice];
        ObjY[RoomItem_Id] = OfferY;
        Item_DrawObject(Person_LifeOrMoneyItemIds[choice], RoomItem_Id);
    }
}

/* ------------------------------------------------------------------------------------------------
 * Person_LifeOrMoneyState0ShowCosts  bank 1 $8BE6                   asm:Person_LifeOrMoneyState0ShowCosts
 * Life-or-money state 0: shows the costs "-1" and "-50" and waits $0A frames before the text starts.
 */
void Person_LifeOrMoneyState0ShowCosts(void)
{
    ObjTimer[Person_Id] = TextDelay;
    Person_CueTransferBufAndAdvanceState(TileBuf_LifeOrMoneyCosts);
}

/* ------------------------------------------------------------------------------------------------
 * Person_LifeOrMoneyState2Choose  bank 1 $8BEF                         asm:Person_LifeOrMoneyState2Choose
 * Life-or-money state 2: takes a heart container or 50 rupees when Link stands on one of the items.
 *
 * Life: with 4 containers or more, one container and one full heart go (full hearts stop at 0, the
 * partial heart stays); with 3 or fewer the containers stay and every heart is emptied (this does not
 * start Link's death). Money: needs InvRupees >= 50 (pending debits not counted); below that, standing on
 * the rupee does nothing.
 */
void Person_LifeOrMoneyState2Choose(void)  /* clobbers X */
{
    s8 choice;
    for (choice = Choice_Money; choice >= Choice_Life; choice--) {
        if (ObjX[Link_Id] != Person_LifeOrMoneyItemXs[choice])
            continue;
        u8 dy = ObjY[Link_Id] - OfferY;
        if (Math_Abs(dy, dy & SignBit) < OfferReachY)
            break;
    }
    if (choice < Choice_Life)
        return;

    if (choice == Choice_Money) {
        if (InvRupees < MoneyPrice)
            return;
        InvRupeesToSubtract += MoneyPrice;
    } else if ((HeartValues & Hearts_ContainersMask) < Hearts_FourContainers) {
        HeartValues &= Hearts_ContainersMask;
        HeartPartial = 0;
    } else {
        Containers = (HeartValues & Hearts_ContainersMask) - Hearts_OneContainer;
        u8 full = HeartValues & Hearts_FullMask;
        HeartValues = (full ? full - 1 : 0) | Containers;     /* asm: SBC #1, and 0 when it goes negative */
    }

    Tune0Request = Tune0_KeyTaken;
    ShutterTrigger = 1;
    Person_FlagTakenAndBlankText();
}

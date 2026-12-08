/* bank1/cave-hint-money-game.c: src/bank1/cave-hint-money-game.asm as pseudo-C (code bank 1).
 *
 * Cave person state 5, after Link has touched a ware: a paid hint's answer, the money game's payout, or
 * the secret rupee gift; and the shared helpers that post rupees (never at once: InvRupeesToAdd and
 * InvRupeesToSubtract are counted off later) and blank the price row.
 */
#include "../zelda.h"

#define CaveFlag_Hint           0x10 /* CaveFlags */
#define HintPersonType75        0x75 /* uses Cave_HintTextSelectorsType75 */
#define OtherHintsOffset        3    /* Cave_HintTextSelectorsOther, read through the first table */
#define FirstGiftPerson         0x7B /* types $7B and up give rupees away */
#define LineStartIndex          2    /* Person_TextboxLineAddrsLo[2]: the front of textbox line 1 */
#define TileBuf_BlankTextLines12 0x1E /* TileBufSelector */
#define TileBuf_BlankLine3AndPrices 0x2A
#define CaveState_Stay          8    /* only shows the person */
#define MoneyGameMinRupees      10
#define MoneyGameWins1          20   /* the two amounts that are won; any other is lost */
#define MoneyGameWins2          50
#define Wares                   3
#define Tune0_KeyTaken          0x08 /* Tune0Request */

/* The first (hundreds) cell of each amount in the price record, from DynTileBuf + PriceCells. */
#define PriceCells              4
#define FirstAmountCell         1
#define AmountCellStride        4

/* ------------------------------------------------------------------------------------------------
 * Cave_State5HintOrMoneyGame  bank 1 $8941                                 asm:Cave_State5HintOrMoneyGame
 * Cave person state 5: answers a paid hint, pays out the money game, or gives the secret rupees.
 *
 * Hint caves (CaveFlag_Hint): the text by the ware chosen; its price was already charged, also for the
 * selector that says "THIS AIN'T ENOUGH TO TALK". Gift persons credit the middle price once (room flag).
 * The money game waits while InvRupees < MoneyGameMinRupees, then shows the three amounts with their signs
 * and adds the one chosen when it is 20 or 50, else takes it away.
 */
void Cave_State5HintOrMoneyGame(void)  /* clobbers X */
{
    if (CaveFlags & CaveFlag_Hint) {
        u8 base = ObjType[Person_Id] == HintPersonType75 ? 0 : OtherHintsOffset;
        PersonTextSelector = Cave_HintTextSelectorsType75[(u8)(base + CaveChosenIndex)];
        PersonTextVramLo = Person_TextboxLineAddrsLo[LineStartIndex];
        PersonTextIndex = 0;
        Cave_ClearShowPricesFlag();
        Person_CueTransferBufAndAdvanceState(TileBuf_BlankTextLines12);   /* to 6, then 7 types the text */
        return;
    }

    if (ObjType[Person_Id] >= FirstGiftPerson) {
        Cave_CopyPriceListTemplate();
        Cave_WritePriceListWithChar(Chr_Blank);    /* a blank in place of the "X" */
        Tune0Request = Tune0_KeyTaken;
        RoomFlags_SetItemTaken();
        ObjState[Person_Id] = CaveState_Stay;
        Inv_PostRupeeCredit(CavePrices[1]);
        return;
    }

    if (InvRupees < MoneyGameMinRupees)
        return;                                 /* inlined here: asm:Cave_State4DelayThenHide_Return */
    Tune0Request = Tune0_KeyTaken;
    CavePrices[2] = MoneyGameAmounts[2];        /* reveal the amounts (asm: a loop from 2 down to 0) */
    CavePrices[1] = MoneyGameAmounts[1];
    CavePrices[0] = MoneyGameAmounts[0];
    Cave_WritePriceList();
    ObjState[Person_Id] = CaveState_Stay;
    for (u8 i = 0; i < Wares; i++)
        Cave_PrependSignToPrice(MoneyGameAmounts[i], FirstAmountCell + i * AmountCellStride);

    u8 amount = MoneyGameAmounts[CaveChosenIndex];
    if (amount == MoneyGameWins1 || amount == MoneyGameWins2)
        Inv_PostRupeeCredit(amount);
    else
        Inv_PostRupeeDebit(amount);
}

/* ------------------------------------------------------------------------------------------------
 * Inv_PostRupeeCredit  bank 1 $89D6                                               asm:Inv_PostRupeeCredit
 * Adds A to the rupees still to be credited (InvRupeesToAdd).
 *
 * 8-bit, no overflow check.
 */
void Inv_PostRupeeCredit(u8 amount /*A*/)
{
    InvRupeesToAdd += amount;
}

/* ------------------------------------------------------------------------------------------------
 * Inv_PostRupeeDebit  bank 1 $89DE                                                 asm:Inv_PostRupeeDebit
 * Adds A to the rupees still to be taken away (InvRupeesToSubtract).
 */
void Inv_PostRupeeDebit(u8 amount /*A*/)
{
    InvRupeesToSubtract += amount;
}

/* ------------------------------------------------------------------------------------------------
 * Cave_PrependSignToPrice  bank 1 $89E6                                       asm:Cave_PrependSignToPrice
 * Writes "+" before a money game amount of 20 or 50 and "-" before any other amount.
 */
void Cave_PrependSignToPrice(u8 amount /*A*/, u8 cell /*Y*/)  /* clobbers X */
{
    bool won = amount == MoneyGameWins1 || amount == MoneyGameWins2;
    DynTileBuf[PriceCells + cell] = won ? Chr_Plus : Chr_Minus;
}

/* ------------------------------------------------------------------------------------------------
 * Cave_State8DoNothing  bank 1 $89F6                                             asm:Cave_State8DoNothing
 * Cave person state 8: does nothing (the person stays shown); also the return of the routine above.
 */
void Cave_State8DoNothing(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Person_UpdateState_BlankPriceRow  bank 1 $89F7                     asm:Person_UpdateState_BlankPriceRow
 * Person state shared by caves and dungeon persons: blanks text line 3 and the price row, next state.
 *
 * The wares are sprites; this transfer does not remove them.
 */
void Person_UpdateState_BlankPriceRow(void)
{
    Person_CueTransferBufAndAdvanceState(TileBuf_BlankLine3AndPrices);
}

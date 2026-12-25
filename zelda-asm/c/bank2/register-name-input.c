/* bank2/register-name-input.c: asm/bank2/register-name-input.asm as pseudo-C.
 *
 * Name entry in mode $E: the cursor on the character board (4 rows of 11) moved by the direction
 * buttons, with auto-repeat and wrapping on every side, and A and B, which type the highlighted
 * character or skip one. The board's cursor is kept in object slot 1's ObjX and ObjY, the name's cursor
 * in slot 0's ObjX.
 */
#include "../zelda.h"

#define NameCursorX         ObjX[0]
#define BoardCursorX        ObjX[1]
#define BoardCursorY        ObjY[1]

#define Buttons_Directions  0x0F
#define FirstRepeatDelay    0x10    /* frames counted down before a held direction moves again */
#define NextRepeatDelay     0x08

/* The character board. */
#define BoardColumnStep     0x10
#define BoardLeftX          0x30
#define BoardRightX         0xD0
#define BoardPastRightX     0xE0
#define BoardPastLeftX      0x20
#define BoardRowLength      0x0B
#define BoardSize           0x2C
#define BoardLastIndex      0x2B
#define BoardStep_Down      0       /* offsets of ModeERegister_CharBoardYStepsAndBounds' two triplets: */
#define BoardStep_Up        3       /* the step, the Y past the edge, the Y after the wrap */

#define Slot_End            3       /* CurSaveSlot: the end option */
#define Tune1_Select        0x01    /* Tune1Request: the selection moved (the rupee's tune) */
#define Tune0_Character     0x20    /* Tune0Request: a character typed (the bomb's tune) */
#define Buttons_AB          (Button_A | Button_B)
#define CharHeaderSize      3       /* NameInputCharBuf: PPU address and a count of 1 */
#define NameCharStep        8       /* pixels */
#define NameFieldPastEndLow 0x06    /* low nibble of the PPU address after the 8th character ($xE + 8) */
#define SlotNameLength      8
#define NameCursorPastEndX  0xB0
#define NameCursorFirstX    0x70

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_HandleDirections  bank 2 $A011                       asm:ModeERegister_HandleDirections
 * Reads the held direction buttons for the character board; none held resets the repeat state.
 */
void ModeERegister_HandleDirections(void)  /* clobbers X */
{
    u8 held = ButtonsDown[Controller_1] & Buttons_Directions;
    if (held != 0) {
        ModeERegister_MoveCharBoardCursor(held);    /* asm: a branch to it */
        return;
    }
    ModeERegister_ResetButtonRepeat(0);             /* falls in, A = 0 */
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_ResetButtonRepeat  bank 2 $A017                     asm:ModeERegister_ResetButtonRepeat
 * Clears the button hold/repeat state; IN: A = 0.
 */
void ModeERegister_ResetButtonRepeat(u8 zero /*A*/)
{
    IsHoldingButton = zero;
    IsButtonRepeating = zero;
    ButtonRepeatTimer = zero;
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_MoveCharBoardCursor  bank 2 $A021                 asm:ModeERegister_MoveCharBoardCursor
 * Moves the character-board cursor one step in the held direction, with auto-repeat and wrapping.
 *
 * A held direction moves at once, again $11 frames later, then every 9 frames. Only one direction alone
 * moves the cursor. Right past the last column goes to the first column of the next row, Left the other
 * way; past the last or the first row the cursor comes back at the other end.
 */
void ModeERegister_MoveCharBoardCursor(u8 direction_bits_held /*A*/)  /* clobbers X */
{
    if (!IsHoldingButton) {
        HeldButton = direction_bits_held;
        IsHoldingButton++;
    }
    if ((ButtonsDown[Controller_1] & Buttons_Directions) != HeldButton)
        ModeERegister_ResetButtonRepeat(0);         /* another direction: it moves at once */

    if (ButtonRepeatTimer != 0) {
        ButtonRepeatTimer--;
        return;
    }
    ButtonRepeatTimer = IsButtonRepeating ? NextRepeatDelay : FirstRepeatDelay;

    switch (ButtonsDown[Controller_1] & Buttons_Directions) {
    case Button_Right:
        CharBoardIndex++;
        BoardCursorX += BoardColumnStep;
        if (BoardCursorX == BoardPastRightX) {
            BoardCursorX = BoardLeftX;
            ModeERegister_StepCharBoardCursorY(BoardStep_Down);
            if (ModeE_HasWrappedBoardY)
                CharBoardIndex = 0;
        }
        break;
    case Button_Left:
        CharBoardIndex--;
        BoardCursorX -= BoardColumnStep;
        if (BoardCursorX == BoardPastLeftX) {
            BoardCursorX = BoardRightX;
            ModeERegister_StepCharBoardCursorY(BoardStep_Up);
            if (ModeE_HasWrappedBoardY)
                CharBoardIndex = BoardLastIndex;
        }
        break;
    case Button_Down:
        CharBoardIndex += BoardRowLength;
        ModeERegister_StepCharBoardCursorY(BoardStep_Down);
        if (ModeE_HasWrappedBoardY)
            CharBoardIndex -= BoardSize;
        break;
    case Button_Up:
        CharBoardIndex -= BoardRowLength;
        ModeERegister_StepCharBoardCursorY(BoardStep_Up);
        if (ModeE_HasWrappedBoardY)
            CharBoardIndex += BoardSize;
        break;
    default:
        return;                         /* two directions at once */
    }
    IsButtonRepeating = 1;
    Tune1Request = Tune1_Select;
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_StepCharBoardCursorY  bank 2 $A0F0               asm:ModeERegister_StepCharBoardCursorY
 * Moves the character-board cursor one row down or up, wrapping at the bottom or top.
 */
void ModeERegister_StepCharBoardCursorY(u8 triplet /*X*/)  /* clobbers X */
{
    u8 y = BoardCursorY + ModeERegister_CharBoardYStepsAndBounds[triplet];
    BoardCursorY = y;
    bool wrapped = y == ModeERegister_CharBoardYStepsAndBounds[(u8)(triplet + 1)];
    if (wrapped)
        BoardCursorY = ModeERegister_CharBoardYStepsAndBounds[(u8)(triplet + 2)];
    ModeE_HasWrappedBoardY = wrapped;
    ModeERegister_StepCharBoardCursorY_Return();    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_StepCharBoardCursorY_Return  bank 2 $A10A asm:ModeERegister_StepCharBoardCursorY_Return
 * Shared return of the routines above and below.
 */
void ModeERegister_StepCharBoardCursorY_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_HandleAOrB  bank 2 $A10B                                   asm:ModeERegister_HandleAOrB
 * Sets up the name field for the chosen slot once, then handles A (type a character) and B (skip).
 *
 * A writes the highlighted character into SaveSlotNames and queues it for the screen; both A and B move
 * on to the next character. Nothing deletes: after the 8th character the cursor is back on the first.
 * NameInputCharBuf holds the header of the record that writes one character, its PPU address moving
 * with the cursor.
 */
void ModeERegister_HandleAOrB(void)  /* clobbers X */
{
    if (!IsNameFieldInitialized) {
        u8 slot = CurSaveSlot;
        if (slot == Slot_End)
            return;
        NameCharOffset = ModeERegister_SlotNameOffsets[slot];
        u8 from = ModeERegister_NameCharHeaderEndOffsets[slot];
        for (s8 i = CharHeaderSize - 1; i >= 0; i--)
            NameInputCharBuf[i] = ModeERegister_NameCharTransferHeaders[from--];
        IsNameFieldInitialized++;
    }

    u8 pressed = ButtonsPressed[Controller_1] & Buttons_AB;
    if (pressed != 0) {
        if (pressed == Button_A) {      /* A alone: with B it only moves on */
            Tune0Request = Tune0_Character;
            for (s8 i = CharHeaderSize - 1; i >= 0; i--)
                DynTileBuf[i] = NameInputCharBuf[i];
            DynTileBuf[CharHeaderSize + 1] = 0xFF;      /* the end marker */
            u8 character = ModeERegister_CharMap[CharBoardIndex];
            DynTileBuf[CharHeaderSize] = character;
            SaveSlotNames[NameCharOffset] = character;
        }

        NameCursorX += NameCharStep;
        NameCharOffset++;
        NameInputCharBuf[1]++;          /* the PPU address' low byte */
        /* A name field starts at an address that ends in $E ($20CE): a low nibble of 6 is past its end. */
        if ((NameInputCharBuf[1] & 0x0F) == NameFieldPastEndLow) {
            NameInputCharBuf[1] -= SlotNameLength;
            NameCharOffset = ModeERegister_SlotNameOffsets[CurSaveSlot];
            if (NameCursorX == NameCursorPastEndX)
                NameCursorX = NameCursorFirstX;
        }
    }
    ModeERegister_SetNameCursorSpriteX();
}

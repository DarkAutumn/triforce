/* bank2/register-cursor-sprites.c: asm/bank2/register-cursor-sprites.asm as pseudo-C.
 *
 * The three cursors of modes $E and $F: sprite 0 the slot cursor, sprite 1 the name cursor, sprite 2 the
 * character board's cursor; the two block cursors blink. Select moves the slot cursor on to the next
 * slot or the end option; in mode $E it passes over the slots already in use, so a registered name
 * cannot be changed.
 */
#include "../zelda.h"

#define SlotCursorY         ObjY[0]     /* mode $E: also the name cursor's Y */
#define NameCursorX         ObjX[0]
#define BoardCursorX        ObjX[1]
#define BoardCursorY        ObjY[1]

/* Offsets in Sprites. */
#define SlotCursorSprite    0
#define NameCursorSprite    4
#define BoardCursorSprite   8

#define CursorSpritesSize   0x0B        /* ModeERegister_CursorSprites: 3 records less the first Y */
#define Tile_Heart          0xF3
#define HiddenSpriteY       0xF8
#define BlockCursorRaise    8           /* the block's visible part is the sprite's lower half */
#define BlinkFrameBit       0x08        /* of FrameCounter: shown 8 frames, hidden 8 */
#define NameCursorFirstX    0x70
#define BoardFirstX         0x30
#define BoardFirstY         0x87
#define EndOptionY          0x77        /* SlotCursorY on the end option */
#define SlotCursorStep      0x18
#define SlotCursorPastEndY  0x8F
#define SlotCursorFirstY    0x2F
#define Slot_End            3           /* CurSaveSlot: the end option */
#define SlotChoices         4
#define Tune1_Select        0x01        /* Tune1Request: the selection moved (the rupee's tune) */

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_SetUpCursorSprites  bank 2 $A18E                   asm:ModeERegister_SetUpCursorSprites
 * Writes the three cursor sprites for modes $E and $F and the starting cursor positions for mode $E.
 */
void ModeERegister_SetUpCursorSprites(void)
{
    for (s8 i = CursorSpritesSize - 1; i >= 0; i--)
        Sprites[1 + i] = ModeERegister_CursorSprites[i];
    u8 y = ModeERegister_SlotCursorYs[CurSaveSlot];
    SlotCursorY = y;
    Sprites[SlotCursorSprite + Sprite_Y] = y;
    if (GameMode == Mode_Eliminate)
        return;

    Sprites[SlotCursorSprite + Sprite_Tile] = Tile_Heart;
    Sprites[NameCursorSprite + Sprite_Y] = SlotCursorY - BlockCursorRaise;
    NameCursorX = NameCursorFirstX;
    BoardCursorY = BoardFirstY;
    BoardCursorX = BoardFirstX;
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_WriteNameCursorSprite  bank 2 $A1C3             asm:ModeERegister_WriteNameCursorSprite
 * Writes the name cursor sprite's Y (blinking; hidden on "End") and X.
 */
void ModeERegister_WriteNameCursorSprite(void)
{
    if (SlotCursorY == EndOptionY) {
        Sprites[NameCursorSprite + Sprite_Y] = HiddenSpriteY;
        return;
    }
    Sprites[NameCursorSprite + Sprite_Y] = ModeERegister_FlashCursorY(SlotCursorY);
    ModeERegister_SetNameCursorSpriteX();       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_SetNameCursorSpriteX  bank 2 $A1D7               asm:ModeERegister_SetNameCursorSpriteX
 * Copies the name cursor X (ObjX of object slot 0) to its sprite; also the tail of name entry.
 */
void ModeERegister_SetNameCursorSpriteX(void)
{
    Sprites[NameCursorSprite + Sprite_X] = NameCursorX;
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_WriteCharBoardCursorSprite  bank 2 $A1DD   asm:ModeERegister_WriteCharBoardCursorSprite
 * Writes the character-board cursor sprite's Y (blinking; hidden on "End") and X.
 */
void ModeERegister_WriteCharBoardCursorSprite(void)
{
    if (SlotCursorY == EndOptionY) {
        Sprites[BoardCursorSprite + Sprite_Y] = HiddenSpriteY;
        return;
    }
    Sprites[BoardCursorSprite + Sprite_Y] = ModeERegister_FlashCursorY(BoardCursorY);
    Sprites[BoardCursorSprite + Sprite_X] = BoardCursorX;
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_FlashCursorY  bank 2 $A1F7                               asm:ModeERegister_FlashCursorY
 * Turns a cursor Y into its sprite Y, hiding the sprite on alternate 8-frame periods.
 */
u8 ModeERegister_FlashCursorY(u8 cursor_y /*A*/)  /* returns Y */
{
    if (!(FrameCounter & BlinkFrameBit))
        return HiddenSpriteY;
    return cursor_y - BlockCursorRaise;
}

/* ------------------------------------------------------------------------------------------------
 * ModeERegister_CycleSlotOnSelect  bank 2 $A204                     asm:ModeERegister_CycleSlotOnSelect
 * Modes $E and $F: on Select, moves the slot cursor to the next slot or "End".
 *
 * Mode $E goes on past every slot in use, and name entry starts again at the new slot's first character.
 * Its second write of the slot cursor's sprite Y takes ObjY, moved down by one option, which is the
 * table's value again.
 */
void ModeERegister_CycleSlotOnSelect(void)
{
    if (!(ButtonsPressed[Controller_1] & Button_Select))
        return;
    do {
        Tune1Request = Tune1_Select;
        CurSaveSlot++;
        if (CurSaveSlot == SlotChoices)
            CurSaveSlot = 0;
        Sprites[SlotCursorSprite + Sprite_Y] = ModeERegister_SlotCursorYs[CurSaveSlot];
        if (GameMode == Mode_Eliminate)
            return;

        SlotCursorY += SlotCursorStep;
        if (SlotCursorY == SlotCursorPastEndY)
            SlotCursorY = SlotCursorFirstY;
        Sprites[SlotCursorSprite + Sprite_Y] = SlotCursorY;
        Sprites[NameCursorSprite + Sprite_X] = NameCursorFirstX;
        NameCursorX = NameCursorFirstX;
        IsNameFieldInitialized = 0;
        NameCharOffset = 0;
        if (CurSaveSlot == Slot_End)
            return;
    } while (IsSaveSlotActive[CurSaveSlot]);
}

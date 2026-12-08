/* bank1/format-decimal-hearts.c: src/bank1/format-decimal-hearts.asm as pseudo-C (code bank 1, run from RAM).
 *
 * A byte as three decimal digit tiles (blanks for leading zeros), and the heart bytes as the two rows of
 * eight heart tiles of the status bar and the file menu.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define Digits          (&Tmp[0x01]) /* [01]-[03]: hundreds, tens, ones */
#define FirstFullSlot   Tmp[0x00]    /* Text_FormatHeartRows: $F - full hearts */
#define FirstHeartSlot  Tmp[0x01]    /*   $F - (containers - 1) */
#define TileOffset      Tmp[0x0B]    /*   where the next tile goes, right to left */
#define RowCounter      Tmp[0x0C]    /*   Y saved across the store */
#define FirstTileOffset Tmp[0x0D]
#define HeartsArg       Tmp[0x0E]    /* HeartValues: containers - 1 in the high nibble, full hearts low */
#define HeartPartialArg Tmp[0x0F]    /* 0 empty, $01-$7F half, $80-$FF full */

#define Ten                 10
#define HeartSlots          0x10        /* two rows of eight */
#define HeartsPerRow        8
#define LastHeartNibble     0x0F
#define Hearts_FullMask     0x0F        /* the heart byte: full hearts in the low nibble, */
#define Hearts_ContainersShift 4        /*   containers - 1 in the high one */
#define BottomRowLastTile   0x12        /* 7 tiles + the next record's 3-byte header + 8 tiles */
#define RowDone             0xFF        /* the row counter passed 0 */
#define HalfHeartLimit      0x80        /* a partial byte of $80 and up is a full heart */

/* ------------------------------------------------------------------------------------------------
 * Text_FormatDecimalByte  bank 1 (RAM) $6E55                                 asm:Text_FormatDecimalByte
 * Converts a byte to three decimal digit tiles, with blank tiles ($24) in place of leading zeros.
 *
 * Digit tiles are the digits' values. Returns the tens tile (A); *hundreds = the hundreds tile (Y).
 */
u8 Text_FormatDecimalByte(u8 value /*A*/, u8 *hundreds /*Y*/)  /* clobbers X */
{
    u8 tens_and_hundreds;
    Digits[2] = Math_DivideBy10(value, &tens_and_hundreds);
    u8 tens = Math_DivideBy10(tens_and_hundreds, hundreds);
    if (*hundreds == 0) {
        *hundreds = Chr_Blank;
        if (tens == 0)
            tens = Chr_Blank;
    }
    Digits[1] = tens;
    Digits[0] = *hundreds;
    return tens;
}

/* ------------------------------------------------------------------------------------------------
 * Math_DivideBy10  bank 1 (RAM) $6E6E                                               asm:Math_DivideBy10
 * Divides A by 10 by repeated subtraction.
 *
 * Returns the remainder (A); *quotient (Y). Returns through the RTS of Text_FormatDecimalByte; its
 * BNE always loops (the quotient is at most 25), so it never runs on into Text_FormatHeartRows.
 */
u8 Math_DivideBy10(u8 value /*A*/, u8 *quotient /*Y*/)  /* clobbers X */
{
    *quotient = 0;
    while (value >= Ten) {
        value -= Ten;
        ++*quotient;
    }
    return value;
}

/* ------------------------------------------------------------------------------------------------
 * Text_FormatHeartRows  bank 1 (RAM) $6E79                                     asm:Text_FormatHeartRows
 * Writes the two rows of eight heart tiles for a heart byte and partial byte into DynTileBuf.
 *
 * first_tile: offset in DynTileBuf of the top row's first tile; the bottom row's is $0B further (the
 * template holds both record headers). Slots run from heart 16 down to heart 1, tiles right to left: no
 * container: blank; then empty hearts, the partial heart, full hearts. A heart byte of 0 (an empty save
 * slot) draws only blanks. Drawing a half heart also clears IsSwordShotForced (nothing ever sets it).
 * Returns the last tile written (A); *row_counter: Y at the end, always $0A.
 */
u8 Text_FormatHeartRows(u8 first_tile /*Y*/, u8 *row_counter /*Y*/)  /* clobbers X */
{
    FirstTileOffset = first_tile;
    FirstFullSlot = LastHeartNibble - (HeartsArg & Hearts_FullMask);
    FirstHeartSlot = LastHeartNibble - (HeartsArg >> Hearts_ContainersShift);

    TileOffset = first_tile + HeartsPerRow - 1;
    u8 left_in_row = HeartsPerRow - 1;
    u8 slot = 0, tile;
    do {
        if (left_in_row == RowDone) {
            TileOffset = FirstTileOffset + BottomRowLastTile;
            left_in_row = BottomRowLastTile;    /* any value that does not reach RowDone again */
        }

        if (HeartsArg == 0 || slot < FirstHeartSlot)
            tile = Chr_Blank;
        else if (slot < FirstFullSlot)
            tile = Chr_EmptyHeart;
        else if (slot > FirstFullSlot)
            tile = Chr_FullHeart;
        else if (HeartPartialArg == 0)
            tile = Chr_EmptyHeart;
        else if (HeartPartialArg >= HalfHeartLimit)
            tile = Chr_FullHeart;
        else {
            IsSwordShotForced = false;
            tile = Chr_HalfHeart;
        }

        RowCounter = left_in_row;
        DynTileBuf[TileOffset--] = tile;
        left_in_row--;
    } while (++slot != HeartSlots);
    *row_counter = left_in_row;
    return tile;
}

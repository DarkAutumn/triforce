/* bank1/status-bar-rupees.c: asm/bank1/status-bar-rupees.asm as pseudo-C (code bank 1, run from RAM).
 *
 * The switch from a mode's init to its update, the rupee counter that moves InvRupees one at a time
 * (30 rupees a second, stopping at 0 and 255), and the status bar text (hearts, rupee, key and bomb
 * counts) written to the dynamic transfer buffer. A count reads left-aligned: "123", "X23", "X3 ".
 */
#include "../zelda.h"

/* Scratch bytes: the three tiles of a count, and where the last of them goes. */
#define TripletEnd      Tmp[0x00]    /* offset in DynTileBuf of the third tile */
#define TripletTiles    (&Tmp[0x01]) /* [01]-[03], left to right */
#define HeartsArg       Tmp[0x0E]    /* Text_FormatHeartRows' inputs */
#define HeartPartialArg Tmp[0x0F]

#define Tune0_Blip          0x10     /* Tune0Request: the rupee, heart refill and text blip */
#define TemplateLastByte    0x28     /* StatusBar_TextTransferBufTemplate is $29 bytes */
#define TopHeartRowTiles    0x03     /* offsets in the template */
#define RupeeCountEnd       0x1B
#define KeyCountEnd         0x21
#define BombCountEnd        0x27
#define TripletLast         2

/* ------------------------------------------------------------------------------------------------
 * Mode_BeginUpdate  bank 1 (RAM) $6C90                                               asm:Mode_BeginUpdate
 * Ends a mode's init phase: resets the submode and makes the mode's update routine run from now on.
 *
 * The first update runs on the next frame. Returns 0 (callers store it).
 */
u8 Mode_BeginUpdate(void)
{
    GameSubmode = 0;
    IsUpdatingMode++;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Mode_BeginUpdate_Return  bank 1 (RAM) $6C96                                 asm:Mode_BeginUpdate_Return
 * Shared RTS: end of Mode_BeginUpdate and the early exits of Inv_ChangeRupees.
 */
void Mode_BeginUpdate_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Inv_ChangeRupees  bank 1 (RAM) $6CC0                                               asm:Inv_ChangeRupees
 * Counts pending rupees into or out of InvRupees, 1 per even frame, then rewrites the status bar.
 *
 * Nothing while a PPU transfer is queued (TileBufSelector, or a record in DynTileBuf). Every frame first:
 * with no rupees a pending subtraction is dropped; with 255 a pending addition is. An addition and a
 * subtraction pending together both step in the same frame.
 */
void Inv_ChangeRupees(void)
{
    if (TileBufSelector != 0 || !(DynTileBuf[0] & Transfer_EndBit))
        return;                         /* inlined here: asm:Mode_BeginUpdate_Return */

    if (InvRupees == 0)
        InvRupeesToSubtract = 0;
    else if (InvRupees == 0xFF)
        InvRupeesToAdd = 0;

    if (FrameCounter & 1)
        return;                         /* odd frame */

    if (InvRupeesToAdd != 0) {
        InvRupeesToAdd--;
        InvRupees++;
        Tune0Request = Tune0_Blip;
    }
    if (InvRupeesToSubtract != 0) {
        InvRupeesToSubtract--;
        InvRupees--;
        Tune0Request = Tune0_Blip;
    }
    StatusBar_FormatText();             /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * StatusBar_FormatText  bank 1 (RAM) $6D00                                       asm:StatusBar_FormatText
 * Writes the status bar text (hearts, rupee, key and bomb counts) into the dynamic transfer buffer.
 *
 * Writes from offset 0 without testing whether the buffer is free; DynTileBufLen is not changed. With the
 * magic key the key count reads "XA".
 */
void StatusBar_FormatText(void)
{
    for (s8 i = TemplateLastByte; i >= 0; i--)
        DynTileBuf[i] = StatusBar_TextTransferBufTemplate[i];

    HeartsArg = HeartValues;
    HeartPartialArg = HeartPartial;
    u8 offset;
    Text_FormatHeartRows(TopHeartRowTiles, &offset);

    Text_FormatDecimalCountByteInTextBuf(InvRupees, RupeeCountEnd);

    if (InvMagicKey != 0) {
        TripletEnd = KeyCountEnd;
        TripletTiles[0] = Chr_X;
        Text_FormatCharDoublet(Chr_A);
        Text_CopyTripletToTextBuf();
    } else {
        Text_FormatDecimalCountByteInTextBuf(InvKeys, KeyCountEnd);
    }

    Text_FormatDecimalCountByteInTextBuf(InvBombs, BombCountEnd);
}

/* ------------------------------------------------------------------------------------------------
 * Text_FormatDecimalCountByteInTextBuf  bank 1 (RAM) $6D50        asm:Text_FormatDecimalCountByteInTextBuf
 * Formats a count as three tiles ("X" and digits) and writes them into the dynamic transfer buffer.
 *
 * end_offset: the offset in DynTileBuf of the third (last) tile.
 */
void Text_FormatDecimalCountByteInTextBuf(u8 value /*A*/, u8 end_offset /*Y*/)  /* clobbers X */
{
    TripletEnd = end_offset;
    Text_FormatDecimalCountByte(value);
    Text_CopyTripletToTextBuf();        /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Text_CopyTripletToTextBuf  bank 1 (RAM) $6D55                             asm:Text_CopyTripletToTextBuf
 * Copies the three tiles in [01], [02], [03] into the dynamic transfer buffer.
 */
void Text_CopyTripletToTextBuf(void)  /* clobbers X */
{
    u8 offset = TripletEnd;
    for (s8 i = TripletLast; i >= 0; i--)
        DynTileBuf[offset--] = TripletTiles[i];
}

/* ------------------------------------------------------------------------------------------------
 * Text_FormatDecimalCountByte  bank 1 (RAM) $6D64                         asm:Text_FormatDecimalCountByte
 * Formats a count as three tiles: the number itself if it has three digits, else "X" and digits.
 *
 * 123 -> "123"; 23 -> "X23"; 3 -> "X3" and a blank.
 */
void Text_FormatDecimalCountByte(u8 value /*A*/)  /* clobbers X */
{
    u8 hundreds;
    u8 tens = Text_FormatDecimalByte(value, &hundreds);   /* digits with leading blanks */
    TripletTiles[0] = hundreds == Chr_Blank ? Chr_X : hundreds;
    if (tens != Chr_Blank)
        return;
    Text_FormatCharDoublet(TripletTiles[2]);   /* one digit: move it to the middle; falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Text_FormatCharDoublet  bank 1 (RAM) $6D75                                   asm:Text_FormatCharDoublet
 * Puts one tile in the middle position and a blank in the last position of the tile triplet.
 */
void Text_FormatCharDoublet(u8 tile /*A*/)
{
    TripletTiles[1] = tile;
    TripletTiles[2] = Chr_Blank;
}

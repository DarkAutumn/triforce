/* bank1/person-textbox.c: asm/bank1/person-textbox.asm as pseudo-C (code bank 1).
 *
 * The state handler that types a person's text, one character every 6 frames, into three textbox lines.
 * A character byte holds the tile in its low 6 bits and, in its top 2, what follows: $80 line 2, $40 line
 * 3, $C0 the end of the text. It always uses object slot 1's timer and state.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define TextPtr         0x00         /* [00:01]: the person's text */

#define CharTime            6        /* frames per typed character */
#define CharRecordLast      4        /* Person_TextboxCharTransferRecTemplate is 5 bytes */
#define CharRecordAddrLo    1        /* offsets in the record */
#define CharRecordTile      3
#define Char_TileMask       0x3F
#define Char_ControlMask    0xC0
#define Char_NextLine3      0x40
#define Char_EndOfText      0xC0
#define Chr_FreeBlank       0x25     /* a blank that takes a cell but no time */
#define Tune0_TextChar      0x10     /* Tune0Request */
#define Line2Index          0        /* Person_TextboxLineAddrsLo */
#define Line3Index          1
#define EndIndex            2        /* back to line 1 */

/* ------------------------------------------------------------------------------------------------
 * Person_UpdateState_Textbox  bank 1 $8815                                 asm:Person_UpdateState_Textbox
 * Person state: types the next character of the person's text; at the end, next state and unhalt Link.
 *
 * Link is drawn every frame. Free blanks are skipped in the same frame; the last character advances
 * slot 1's state and unhalts Link (the person's setup halted him).
 */
void Person_UpdateState_Textbox(void)  /* clobbers X */
{
    Link_EndMoveAndDraw_ReturnToBank1();
    if (ObjTimer[Person_Id] != 0)
        return;
    ObjTimer[Person_Id] = CharTime;

    for (s8 i = CharRecordLast; i >= 0; i--)
        DynTileBuf[i] = Person_TextboxCharTransferRecTemplate[i];

    u8 index, tile;
    do {
        DynTileBuf[CharRecordAddrLo] = PersonTextVramLo++;
        Tmp[TextPtr] = Person_TextAddrs[PersonTextSelector];
        Tmp[TextPtr + 1] = Person_TextAddrs[(u8)(PersonTextSelector + 1)];
        index = PersonTextIndex++;
        tile = MEM[(u16)(W16(TextPtr) + index)] & Char_TileMask;
    } while (tile == Chr_FreeBlank);

    DynTileBuf[CharRecordTile] = tile;
    Tune0Request = Tune0_TextChar;

    u8 control = MEM[(u16)(W16(TextPtr) + index)] & Char_ControlMask;
    if (control == 0)
        return;
    u8 line = control == Char_EndOfText ? EndIndex : control == Char_NextLine3 ? Line3Index : Line2Index;
    PersonTextVramLo = Person_TextboxLineAddrsLo[line];
    if (line != EndIndex)
        return;
    ObjState[Person_Id]++;
    Link_Unhalt();
}

/* bank7/ppu-tablejump-input.c: src/bank7/ppu-tablejump-input.asm as pseudo-C.
 *
 * PPU helpers (scroll and control reset, clearing a name table, rendering off), hiding the sprites,
 * clearing RAM from $0300, and the controller read (hardware access as hw_read / hw_write).
 *
 * Util_TableJump has no C function: it pops its caller's return address to find the table that follows
 * the JSR, so each table jump is a switch in its caller (README, "Table jumps"), and the proof absorbs it.
 */
#include "../zelda.h"

/* Scratch bytes of Ppu_ClearNameTable and Util_ClearRam0300UpTo. */
#define ClearHi           Tmp[0x00]          /* the name table's address high byte */
#define ClearTile         Tmp[0x01]
#define ClearAttr         Tmp[0x02]
#define ClearPtr          0x00               /* [00:01]: the page being cleared */
#define ClearPage         Tmp[0x01]

#define PpuCtrl_Reset     (PpuCtrl_Sprites8x16 | PpuCtrl_BgPatterns1000)
#define NameTablePages    4                  /* $400 bytes, the attribute table included */
#define AttrTableHiOffset 3                  /* the attribute table is at (hi + 3) * $100 + $C0 */
#define AttrTableLo       0xC0
#define AttrTableSize     0x40
#define Sprite_HiddenY    0xF8               /* a sprite at Y $F8 is below the screen */
#define SpriteCount       64
#define SpriteSize        4
#define FirstClearedPage  0x03
#define Transfer_End      0xFF               /* the end marker of a transfer buffer */

/* Scratch bytes of the controller read. */
#define ExpansionButtons  Tmp[0x00]          /* the expansion port's buttons, shifted in beside the pass */
#define PreviousPass      Tmp[0x02]          /* the reading of the pass before */
#define MatchingPasses    (&Tmp[0x03])       /* per controller: passes that equalled the one before */

#define PassesToAccept    2                  /* the second matching pass is accepted */

/* ------------------------------------------------------------------------------------------------
 * Ppu_ResetRegisters  bank 7 $E580                                                 asm:Ppu_ResetRegisters
 * Zeroes the PPU scroll and its RAM copies and sets PPU control to $30.
 *
 * $30: 8x16 sprites, background patterns at $1000, name table $2000, the NMI off.
 */
void Ppu_ResetRegisters(void)
{
    hw_write(PpuScroll, 0);
    CurHScroll = 0;
    hw_write(PpuScroll, 0);
    CurVScroll = 0;
    hw_write(PpuControl, PpuCtrl_Reset);
    CurPpuControl = PpuCtrl_Reset;
}

/* ------------------------------------------------------------------------------------------------
 * Ppu_ClearNameTable  bank 7 $E594                                                 asm:Ppu_ClearNameTable
 * Fills one name table with a tile and its attribute table with one attribute byte.
 *
 * name_table_hi = $20, $24, $28 or $2C. Writes $400 tile bytes (the attribute bytes too), then the 64
 * attribute bytes again. Leaves [00]-[02] = the three arguments and the address step at 1. Quirk kept:
 * below $20 the page count would be the attribute byte and no attributes written; the only caller
 * (Ppu_ClearNameTableAtHiAddr) passes $20 or $28.
 */
void Ppu_ClearNameTable(u8 name_table_hi /*A*/, u8 tile /*X*/, u8 attribute_byte /*Y*/)
{
    ClearHi = name_table_hi;
    ClearTile = tile;
    ClearAttr = attribute_byte;
    hw_read(PpuStatus);             /* resets the address latch */
    u8 control = CurPpuControl & (u8)~PpuCtrl_Step32;
    hw_write(PpuControl, control);
    CurPpuControl = control;
    hw_write(PpuAddr, ClearHi);
    hw_write(PpuAddr, 0);

    u8 pages = ClearHi >= Ppu_NameTable0Hi ? NameTablePages : ClearAttr;
    do {
        for (int i = 0; i < 0x100; i++)
            hw_write(PpuData, ClearTile);
    } while (--pages != 0);

    if (ClearHi < Ppu_NameTable0Hi)
        return;
    hw_write(PpuAddr, ClearHi + AttrTableHiOffset);
    hw_write(PpuAddr, AttrTableLo);
    for (int i = 0; i < AttrTableSize; i++)
        hw_write(PpuData, ClearAttr);
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_HideAll  bank 7 $E5F7                                                         asm:Sprite_HideAll
 * Hides all 64 sprites by setting the Y of every record in the sprite buffer to $F8.
 *
 * Returns 0 (the record offset, wrapped).
 */
u8 Sprite_HideAll(void)  /* returns Y */
{
    for (int i = 0; i < SpriteCount; i++)
        Sprites[i * SpriteSize] = Sprite_HiddenY;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Util_ClearRam0300UpTo  bank 7 $E608                                           asm:Util_ClearRam0300UpTo
 * Zeroes RAM from $0300 up to and including byte Y of page A, then marks DynTileBuf empty.
 *
 * Reset_ClearRam passes $07/$FE (clears $0300-$07FE); Room_EnterCommon $05/$1F on every room entry
 * (clears $0300-$051F: the object arrays from ObjType to ObjInvincibilityTimer and the lift; the
 * zero-page arrays are not touched). Leaves [00:01] = $0200.
 */
void Util_ClearRam0300UpTo(u8 last_page /*A*/, u8 last_low /*Y*/)
{
    SetW16(ClearPtr, last_page << 8);
    u8 offset = last_low;
    for (;;) {
        /* From the offset down to 0 in this page; the lower pages whole. */
        do {
            MEM[(u16)(W16(ClearPtr) + offset)] = 0;
        } while (offset-- != 0);
        if (--ClearPage < FirstClearedPage)
            break;
    }
    DynTileBuf[0] = Transfer_End;   /* the loop zeroed it; an empty buffer starts with the end marker */
}

/* ------------------------------------------------------------------------------------------------
 * Ppu_TurnOffAllVideo  bank 7 $E625                                               asm:Ppu_TurnOffAllVideo
 * Turns all rendering off: writes 0 to the PPU mask register and to CurPpuMask.
 */
void Ppu_TurnOffAllVideo(void)
{
    hw_write(PpuMask, 0);
    CurPpuMask = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Input_ReadControllers  bank 7 $E62D                                     asm:Input_ReadControllers
 * Reads both controllers into ButtonsDown and ButtonsPressed (index 0 = controller 1, 1 = controller 2).
 *
 * Called once per frame by Nmi_Isr (in the vertical blank, before the mode code), except while
 * IsSprite0CheckActive is set.
 */
void Input_ReadControllers(void)
{
    hw_write(Ctrl1, Strobe_On);      /* both controllers latch their buttons */
    hw_write(Ctrl1, Strobe_Off);     /* end of the strobe: the reads now shift the buttons out */
    MatchingPasses[Controller_1] = 0;
    MatchingPasses[Controller_2] = 0;
    u8 first = Input_ReadOneController(Buttons_None, Controller_1);
    Input_ReadOneController(first, Controller_2);   /* falls in, with controller 1's result to compare */
}

/* ------------------------------------------------------------------------------------------------
 * Input_ReadOneController  bank 7 $E640                                  asm:Input_ReadOneController
 * Reads one controller until a reading repeats, then updates its ButtonsDown and ButtonsPressed.
 *
 * compare_with = the reading the first pass is compared with; controller = Controller_1 or Controller_2.
 * Returns the accepted reading (= ButtonsDown[controller]). A pass counts when it equals the pass before
 * it; the second counted pass is accepted (a mismatch does not reset the count).
 */
u8 Input_ReadOneController(u8 compare_with /*A*/, u8 controller /*X*/)
{
    u8 reading = compare_with;
    for (;;) {
        PreviousPass = reading;
        hw_write(Ctrl1, Strobe_On);  /* strobe again: every pass starts from the first button */
        hw_write(Ctrl1, Strobe_Off);
        for (u8 bits_left = ButtonsPerRead; bits_left != 0; bits_left--) {
            u8 port = hw_read(Ctrl1 + controller);         /* $4016 or $4017 */
            bool standard = port & Port_StandardBit;
            bool expansion = port & Port_ExpansionBit;
            /* ButtonsPressed[] collects the standard controller's pass (used as scratch here). */
            ButtonsPressed[controller] = (u8)(ButtonsPressed[controller] << 1) | standard;
            ExpansionButtons = (u8)(ExpansionButtons << 1) | expansion;
        }
        reading = ButtonsPressed[controller];
        if (reading != PreviousPass)
            continue;                /* differs from the previous pass: read again */
        if (++MatchingPasses[controller] >= PassesToAccept)
            break;
    }

    u8 held = ExpansionButtons | ButtonsPressed[controller];  /* either device drives the same buttons */
    u8 newly_pressed = (held ^ ButtonsDown[controller]) & held;  /* held now, not held at the last read */
    ButtonsPressed[controller] = newly_pressed;
    ButtonsDown[controller] = held;
    return held;
}

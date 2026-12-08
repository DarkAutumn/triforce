/* bank1/world-fading.c: asm/bank1/world-fading.asm as pseudo-C (code bank 1, run from RAM).
 *
 * The dungeon palette fade (cellar, dark room, death): one 8-byte half palette to the PPU every 10 frames.
 * Also the 16 blank mask sprites that hide Link in a dungeon's top and bottom doorways.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define FadeValue       Tmp[0x00]    /* the step value, then the count of bytes left to copy */

#define FadeTimer           ObjTimer[0x0C]  /* the timer of object slot $0C spaces the steps */
#define FadeStepTime        0x0A
#define Fade_Backwards      0x80     /* FadeCycle bit 7: the steps run 3 down to 0 */
#define Fade_Reverse        0x83     /* clears bit 7 and turns step 0-3 into 3-0 */
#define Fade_StepMask       0x0F
#define Fade_Steps          4
#define FadeIndexFactor     9
#define FadeIndexMask       0xFC     /* (value * 9) & $FC = series + step * 8, for the values used */
#define FadePpuAddrLo       0x08     /* $3F08: background palette rows 2 and 3 */
#define FadeBytes           8
#define TransferEnd         0xFF

#define BlankSpriteBytes    0x40     /* sprite records $00-$0F */
#define TemplateMask        0x07     /* Sprite_BlankPriorityTemplates: two records, 8 bytes */

/* ------------------------------------------------------------------------------------------------
 * Palette_AnimateFade  bank 1 (RAM) $74B7                                        asm:Palette_AnimateFade
 * Sends the next step of the palette fade FadeCycle to the PPU, one step per 10 frames.
 *
 * Series (offsets into LevelInfo_PaletteCycles, 4 steps of 8 bytes): $00 level to dark cellar, $20 cellar,
 * $40 room to dark room, $60 death; bit 7 runs them backwards. A step is written on the first call when the
 * timer is 0, so a fade takes 30 frames. Returns true (Z) when the fourth step has just been written.
 */
bool Palette_AnimateFade(void)  /* returns Z; clobbers X */
{
    if (FadeTimer != 0)
        return false;

    u8 value = FadeCycle;
    if (value & Fade_Backwards)
        value ^= Fade_Reverse;
    FadeValue = value;
    u8 src = (u8)(value * FadeIndexFactor) & FadeIndexMask;

    /* A record for $3F08 at the end of the dynamic transfer buffer. */
    u8 dst = DynTileBufLen;
    DynTileBuf[dst++] = Ppu_PaletteHi;
    DynTileBuf[dst++] = FadePpuAddrLo;
    DynTileBuf[dst] = FadeBytes;
    FadeValue = FadeBytes;
    dst++;
    do {
        DynTileBuf[dst++] = LevelInfo_PaletteCycles[src++];
    } while (--FadeValue != 0);
    DynTileBuf[dst] = TransferEnd;
    DynTileBufLen = dst;

    FadeCycle++;
    if ((FadeCycle & Fade_StepMask) == Fade_Steps)
        return true;
    FadeTimer = FadeStepTime;
    return false;
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_WriteBlankPrioritySprites  bank 1 (RAM) $7512              asm:Sprite_WriteBlankPrioritySprites
 * Fills sprite records $00-$0F with 8 blank sprites at Y=$3D and 8 at Y=$DD (dungeon doorway masks).
 *
 * At most 8 sprites show on a scanline, lowest record first: in the two 16-pixel bands these records
 * come first, so Link and anything else there is hidden. Only dungeon code calls it.
 */
void Sprite_WriteBlankPrioritySprites(void)  /* clobbers X */
{
    u8 template_index = 0;
    for (u8 offset = 0; offset != BlankSpriteBytes; offset++) {
        Sprites[offset] = Sprite_BlankPriorityTemplates[template_index];
        template_index = (template_index + 1) & TemplateMask;
    }
}

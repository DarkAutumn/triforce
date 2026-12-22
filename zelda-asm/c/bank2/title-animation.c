/* bank2/title-animation.c: asm/bank2/title-animation.asm as pseudo-C.
 *
 * The title screen's animation: its sprites copied every frame, the Triforce's glow (one palette byte
 * stepped through 8 colours), the waterfall (three waves that roll down and a crest that flickers), and
 * the fade of the whole palette to black that leads into the story.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define WaveTileOffset      Tmp[0x00]    /* Title_DrawWaterfallWave: added to the wave's tiles */
#define WaveIndex           Tmp[0x02]
#define WaveY               Tmp[0x05]
#define FadePalettePtr      0x00         /* [00:01]: Mode0Demo_Animate_Phase0_Sub1 */

#define TitleSpritesSize    0x70         /* 28 sprite records */
#define GlowRecordSize      8            /* Title_TriforcePaletteTransferRecord with its end marker */
#define GlowColorByte       5            /* the record's byte for $3F06 */
#define GlowSteps           8
#define GlowStepFrames      6
#define GlowLastStepFrames  0x10

#define WaveCount           3
#define WaveSprites         4
#define WaveStep            2            /* pixels a frame */
#define WaveBottomY         0xE3         /* at or past it a wave starts again at the top */
#define WaveTopY            0xB2
#define WaveMiddleY         0xB9         /* from here the second tile set */
#define WaveLowY            0xC2         /* from here the third */
#define WaveTilesMiddle     0x08
#define WaveTilesLow        0x10
#define CrestY              0xA8
#define CrestFirstSprite    0xF0         /* offset in Sprites */
#define CrestFrameBit       0x08         /* of FrameCounter: the other tile set every 8 frames */
#define SpriteAttr_Palette4 0x00

#define FadePaletteSize     0x20
#define FadeSteps           0x0E
#define FadeIndexMask       0x1F         /* the bits of the cycle the address arithmetic keeps */

/* ------------------------------------------------------------------------------------------------
 * Title_AnimateSpritesAndGlow  bank 2 $986B                             asm:Title_AnimateSpritesAndGlow
 * Title subphase 0 per frame: copies the title sprites, animates the waterfall, steps the glow.
 *
 * A glow colour is held 6 frames, the last of the 8 for 16: a cycle of 58 frames.
 */
void Title_AnimateSpritesAndGlow(void)  /* clobbers X */
{
    for (u8 i = TitleSpritesSize; i != 0; i--)
        Sprites[i - 1] = Title_InitialSprites[i - 1];
    Title_UpdateWaterfall();

    if (TriforceGlowTimer == 0) {
        /* Queue the Triforce's palette row with the colour of this step. */
        for (s8 i = GlowRecordSize - 1; i >= 0; i--)
            DynTileBuf[i] = Title_TriforcePaletteTransferRecord[i];
        DynTileBuf[GlowColorByte] = Title_TriforceGlowColors[TriforceGlowCycle];
        TriforceGlowTimer = GlowStepFrames;
        TriforceGlowCycle++;
        if (TriforceGlowCycle == GlowSteps) {
            TriforceGlowTimer = GlowLastStepFrames;
            TriforceGlowCycle = 0;
        }
    }
    TriforceGlowTimer--;
}

/* ------------------------------------------------------------------------------------------------
 * Title_UpdateWaterfall  bank 2 $98C3                                         asm:Title_UpdateWaterfall
 * Sets the waterfall wave Ys on first use, then moves and draws the 3 waves and the crest.
 *
 * Six Ys are set; only waves 0-2 are drawn.
 */
void Title_UpdateWaterfall(void)  /* clobbers X */
{
    if (!IsWaterfallInitialized) {
        TitleWaveYs[0] = 0xB6;
        TitleWaveYs[1] = 0xC8;
        TitleWaveYs[2] = 0xD8;
        TitleWaveYs[3] = 0xC0;          /* never read */
        TitleWaveYs[4] = 0xD0;
        TitleWaveYs[5] = 0xDD;
        IsWaterfallInitialized++;
    }
    bool carry = false;
    for (s8 wave = WaveCount - 1; wave >= 0; wave--)
        carry = Title_DrawWaterfallWave(wave);
    Title_DrawWaterfallCrest(carry);
}

/* ------------------------------------------------------------------------------------------------
 * Title_DrawWaterfallWave  bank 2 $98F5                                     asm:Title_DrawWaterfallWave
 * Moves one waterfall wave down 2 pixels (wrapping to $B2) and writes its 4 sprites.
 *
 * Returns the carry of its last tile addition, which Title_DrawWaterfallCrest adds in (asm: its ADC has
 * no CLC); with the tiles of the tables it is always clear.
 */
bool Title_DrawWaterfallWave(u8 wave /*X*/)
{
    u8 y = TitleWaveYs[wave] + WaveStep;
    if (y >= WaveBottomY)
        y = WaveTopY;
    TitleWaveYs[wave] = y;

    u8 tile_offset = y >= WaveLowY ? WaveTilesLow : y >= WaveMiddleY ? WaveTilesMiddle : 0;
    u8 sprite = Title_WaterfallWaveSpriteOffsets[wave];
    bool carry = false;
    for (s8 i = WaveSprites - 1; i >= 0; i--) {
        u16 tile = Title_WaterfallWaveTiles[i] + tile_offset;
        carry = tile > 0xFF;
        Sprites[sprite + Sprite_Tile] = (u8)tile;
        Sprites[sprite + Sprite_X] = Title_WaterfallSpriteXs[i];
        Sprites[sprite + Sprite_Y] = y;
        Sprites[sprite + Sprite_Attr] = SpriteAttr_Palette4;
        sprite += SpriteRecordSize;
    }
    /* left behind as the asm leaves them */
    WaveY = y;
    WaveTileOffset = tile_offset;
    WaveIndex = wave;
    return carry;
}

/* ------------------------------------------------------------------------------------------------
 * Title_DrawWaterfallCrest  bank 2 $9943                                   asm:Title_DrawWaterfallCrest
 * Writes the 4 sprites of the waterfall crest at Y = $A8, alternating two tile sets every 8 frames.
 *
 * asm: AND #$08 / ADC table,X with no CLC: the carry the caller left is added to the first tile, and
 * each addition's carry to the next.
 */
void Title_DrawWaterfallCrest(bool carry /*C*/)  /* clobbers X */
{
    u8 sprite = CrestFirstSprite;
    for (s8 i = WaveSprites - 1; i >= 0; i--) {
        u16 tile = (FrameCounter & CrestFrameBit) + Title_WaterfallCrestTiles[i] + carry;
        carry = tile > 0xFF;
        Sprites[sprite + Sprite_Tile] = (u8)tile;
        Sprites[sprite + Sprite_Y] = CrestY;
        Sprites[sprite + Sprite_X] = Title_WaterfallSpriteXs[i];
        Sprites[sprite + Sprite_Attr] = SpriteAttr_Palette4;
        sprite += SpriteRecordSize;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode0Demo_Animate_Phase0_Sub1  bank 2 $9B79                         asm:Mode0Demo_Animate_Phase0_Sub1
 * Title subphase 1: fades the title palettes to black in 14 timed steps, then starts the story phase.
 *
 * Each step queues a whole palette of 32 colours and is held Title_FadeDelays frames; with the 14th the
 * story phase begins at once. The waterfall goes on rolling; the title's other sprites stay as they were.
 */
void Mode0Demo_Animate_Phase0_Sub1(void)  /* clobbers X */
{
    if (DemoPhase0Subphase1Timer == 0) {
        /* asm: the cycle shifted left 5 times, two bits kept in the high byte: 5 bits of it count. */
        u16 palette = (u16)((Title_FadePalettes - MEM) + (DemoPhase0Subphase1Cycle & FadeIndexMask) * FadePaletteSize);
        SetW16(FadePalettePtr, palette);
        DynTileBuf[0] = Ppu_PaletteHi;
        DynTileBuf[1] = 0x00;
        DynTileBuf[2] = FadePaletteSize;
        DynTileBuf[3 + FadePaletteSize] = 0xFF;
        for (s8 i = FadePaletteSize - 1; i >= 0; i--)
            DynTileBuf[3 + i] = MEM[(u16)(palette + i)];

        DemoPhase0Subphase1Cycle++;
        u8 cycle = DemoPhase0Subphase1Cycle;
        DemoPhase0Subphase1Timer = Title_FadeDelays[cycle - 1];
        if (cycle >= FadeSteps) {
            DemoPhase++;                /* the story */
            DemoSubphase = 0;
            IsUpdatingMode = 0;         /* its init runs first */
        }
    }
    DemoPhase0Subphase1Timer--;
    Title_UpdateWaterfall();
}

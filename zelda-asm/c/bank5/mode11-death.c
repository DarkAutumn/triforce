/* bank5/mode11-death.c: asm/bank5/mode11-death.asm as pseudo-C.
 *
 * The update half of the death mode ($11), thirteen steps selected by GameSubmode: the room is redrawn in
 * nametable 2 for the death palette, Link spins four times, the room fades, Link turns grey and becomes a
 * spark, GAME OVER is printed, the death is counted and the continue menu (mode 8) follows. No step reads
 * the controller: every wait runs its full length, about 320 frames in all.
 */
#include "../zelda.h"

/* The death steps: GameSubmode. */
#define Death_TopAttrs          0x00
#define Death_BottomAttrs       0x01
#define Death_Tiles             0x02
#define Death_StaticTopAttrs    0x03
#define Death_StaticBottomAttrs 0x04
#define Death_Palette           0x05
#define Death_EvenNameTable     0x06
#define Death_Spin              0x07
#define Death_Fade              0x08
#define Death_GreyLink          0x09
#define Death_Spark             0x0A
#define Death_GameOver          0x0B
#define Death_End               0x0C

/* TileBufSelector: the static transfer buffers of the death sequence. */
#define TileBuf_DeadLinkPalette     0x2C    /* Transfer_Mode11DeadLinkPaletteBuf */
#define TileBuf_GameOver            0x46    /* Transfer_GameOverBuf */
#define TileBuf_DeathBgPalette      0x5E    /* Transfer_Mode11BackgroundPaletteBottomHalfBuf */
#define TileBuf_DeathAttrsTop       0x60    /* Transfer_Mode11PlayAreaAttrsTopHalfBuf */
#define TileBuf_DeathAttrsBottom    0x62    /* Transfer_Mode11PlayAreaAttrsBottomHalfBuf */

/* PPU addresses: the attribute table of nametable 2 ($2Bxx); a row record's high byte + 8 moves it from
 * nametable 0 to nametable 2. */
#define NT2AttrsHi              0x2B
#define NT0ToNT2Hi              0x08
#define PpuCtrl_NameTableOdd    0x01

/* Tunes. */
#define Tune1_Death             0x80    /* also silences the song */
#define Tune1_GameOver          0x40    /* repeats */
#define Tune0_SparkEnd          0x10    /* the tune also used for a heart pickup */

/* The timers of the sequence: ObjTimer[$0B]. */
#define DeathTimer_Id           0x0B
#define SpinTurnFrames          5
#define GreyLinkFrames          0x18
#define SparkFrames             0x0F    /* DeathModeCounter from step 9 on */
#define SparkEndFrames          0x2E
#define GameOverFrames          0x60

/* The spark: Link's two sprite records ($12 and $13), tile $62 while 6 or more frames are left, $64 for
 * the last 5; sprite palette 1, the right half flipped. */
#define LinkLeftSprite          0x48
#define LinkRightSprite         0x4C
#define SmallSparkTile          0x62
#define BigSparkTile            0x64
#define BigSparkFramesLeft      6
#define SparkAttrLeft           0x01
#define SparkAttrRight          0x41
#define HalfSpriteWidth         8
#define HiddenSpriteY           0xF8

#define MaxDeathCount           0xFF

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Full  bank 5 $8C7D                                   asm:Mode11Death_Update_Full
 * Death mode update: runs the step selected by GameSubmode ($00-$0C).
 */
void Mode11Death_Update_Full(void)
{
    switch (TableJump(GameSubmode, Mode11Death_Update_Full_JumpTable)) {
    case Death_TopAttrs:          Mode11Death_Update_Sub0();         break;
    case Death_BottomAttrs:       Mode11Death_Update_Sub1();         break;
    case Death_Tiles:             Mode11Death_Update_Sub2();         break;
    case Death_StaticTopAttrs:    Mode11Death_Update_Sub3();         break;
    case Death_StaticBottomAttrs: Mode11Death_Update_Sub4();         break;
    case Death_Palette:           Mode11Death_Update_Sub5();         break;
    case Death_EvenNameTable:     Mode11Death_Update_Sub6();         break;
    case Death_Spin:              Mode11Death_Update_Sub7Spin();     break;
    case Death_Fade:              Mode11Death_Update_Sub8Fade();     break;
    case Death_GreyLink:          Mode11Death_Update_Sub9GreyLink(); break;
    case Death_Spark:             Mode11Death_Update_SubASpark();    break;
    case Death_GameOver:          Mode11Death_Update_SubBGameOver(); break;
    case Death_End:               Mode11Death_Update_SubCEnd();      break;
    /* No default: the sequence leaves the mode in step $0C. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Sub1  bank 5 $8C9C                                   asm:Mode11Death_Update_Sub1
 * Death step 1: starts the death tune, then cues the bottom half of the play-area attributes.
 *
 * Step 0's code picks the bottom half because GameSubmode is not 0.
 */
void Mode11Death_Update_Sub1(void)
{
    Tune1Request = Tune1_Death;
    Mode11Death_Update_Sub0();     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Sub0  bank 5 $8CA1                                   asm:Mode11Death_Update_Sub0
 * Death step 0: cues the top half of the play-area attributes for nametable 2.
 */
void Mode11Death_Update_Sub0(void)
{
    u8 attrs_last;
    u8 addr_lo = Transfer_ChoosePlayAreaAttrsHalfBySubmode(&attrs_last);
    Transfer_CuePlayAreaAttrsHalfNT2AndAdvanceSubmode(addr_lo, attrs_last);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_CuePlayAreaAttrsHalfNT2AndAdvanceSubmode  bank 5 $8CA4
 *                                                  asm:Transfer_CuePlayAreaAttrsHalfNT2AndAdvanceSubmode
 * Cues a transfer of half the play-area attributes to nametable 2 ($2Bxx), then advances the submode.
 */
void Transfer_CuePlayAreaAttrsHalfNT2AndAdvanceSubmode(u8 addr_lo /*A*/, u8 attrs_last /*Y*/)
{
    Transfer_CuePlayAreaAttrsHalfAndAdvanceSubmode(addr_lo, NT2AttrsHi, attrs_last);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Transfer_CuePlayAreaAttrsHalfAndAdvanceSubmode  bank 5 $8CA6
 *                                                     asm:Transfer_CuePlayAreaAttrsHalfAndAdvanceSubmode
 * Cues a transfer of half the play-area attributes ($18 bytes), then advances the submode.
 */
void Transfer_CuePlayAreaAttrsHalfAndAdvanceSubmode(u8 addr_lo /*A*/, u8 addr_hi /*X*/, u8 attrs_last /*Y*/)
{
    Transfer_CopyPlayAreaAttrsHalf(addr_lo, addr_hi, attrs_last);
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Sub2  bank 5 $8CAC                                   asm:Mode11Death_Update_Sub2
 * Death step 2: copies the play-area tiles to nametable 2, one row per frame (rows 0-$15).
 *
 * 22 frames. After the last row the submode advances and sprite 0 is written and its check enabled.
 */
void Mode11Death_Update_Sub2(void)
{
    if (Mode_CopyNextRowAndAdvanceSubmodeWhenDone())
        Scroll_WriteAndEnableSprite0();     /* that was the last row */
    DynTileBuf[0] += NT0ToNT2Hi;            /* the same row in nametable 2 */
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Sub3  bank 5 $8CBE                                   asm:Mode11Death_Update_Sub3
 * Death step 3: cues the static transfer of the death attributes, top half (selector $60).
 */
void Mode11Death_Update_Sub3(void)
{
    Mode11Death_SelectTransferBufAndAdvanceSubmode(TileBuf_DeathAttrsTop);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_SelectTransferBufAndAdvanceSubmode  bank 5 $8CC0
 *                                                     asm:Mode11Death_SelectTransferBufAndAdvanceSubmode
 * Sets TileBufSelector = A and advances the submode (jump to the shared helper).
 */
void Mode11Death_SelectTransferBufAndAdvanceSubmode(u8 selector /*A*/)
{
    Mode_InitSubroom_SelectTransferBuf(selector);
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Sub4  bank 5 $8CC3                                   asm:Mode11Death_Update_Sub4
 * Death step 4: cues the static transfer of the death attributes, bottom half (selector $62).
 */
void Mode11Death_Update_Sub4(void)
{
    Mode11Death_SelectTransferBufAndAdvanceSubmode(TileBuf_DeathAttrsBottom);
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Sub5  bank 5 $8CC8                                   asm:Mode11Death_Update_Sub5
 * Death step 5: turns the sprite-0 split off and cues the death background palette (selector $5E).
 */
void Mode11Death_Update_Sub5(void)
{
    IsSprite0CheckActive = 0;
    Mode11Death_SelectTransferBufAndAdvanceSubmode(TileBuf_DeathBgPalette);
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Sub6  bank 5 $8CD1                                   asm:Mode11Death_Update_Sub6
 * Death step 6: clears bit 0 of CurPpuControl (selects an even-numbered nametable).
 */
void Mode11Death_Update_Sub6(void)
{
    CurPpuControl &= ~PpuCtrl_NameTableOdd;
    Mode11Death_AdvanceSubmode();   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_AdvanceSubmode  bank 5 $8CD7                             asm:Mode11Death_AdvanceSubmode
 * Shared tail: advances the submode and returns.
 */
void Mode11Death_AdvanceSubmode(void)
{
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Sub7Spin  bank 5 $8CDA                           asm:Mode11Death_Update_Sub7Spin
 * Death step 7: spins Link, one quarter turn every 5 frames, until 4 full spins are done.
 *
 * Turn order: down -> right -> up -> left -> down; each left -> down turn counts one spin, so the step
 * makes 16 turns. The asm shifts the direction right twice: facing down (4) gives right (1), up (8) gives
 * left (2), right gives 0, and the bit shifted out last is the left bit.
 */
void Mode11Death_Update_Sub7Spin(void)
{
    if (DeathModeCounter == 0) {
        Mode11Death_AdvanceSubmode();   /* all spins done */
        return;
    }
    if (ObjTimer[DeathTimer_Id] == 0) {
        ObjTimer[DeathTimer_Id] = SpinTurnFrames;
        u8 dir = ObjDir[Link_Id];
        if (dir & Dir_Left) {
            DeathModeCounter--;         /* one spin is complete */
            ObjDir[Link_Id] = Dir_Down;
        } else {
            u8 next_dir = dir >> 2;
            ObjDir[Link_Id] = next_dir != 0 ? next_dir : Dir_Up;
        }
    }
    Link_EndMoveAndAnimate(Unused);
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Sub8Fade  bank 5 $8CFB                           asm:Mode11Death_Update_Sub8Fade
 * Death step 8: runs the palette fade (FadeCycle, series 6) until its 4 steps are done.
 *
 * One palette step per 10 frames (Palette_AnimateFade). Mode_InitSubroom_AnimateFade jumps here too.
 */
void Mode11Death_Update_Sub8Fade(void)
{
    if (Palette_AnimateFade())
        Mode11Death_AdvanceSubmode();   /* the fade is done */
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Sub9GreyLink  bank 5 $8D01                   asm:Mode11Death_Update_Sub9GreyLink
 * Death step 9: cues the grey palette row for dead Link and starts an $18-frame wait.
 *
 * From here on DeathModeCounter counts the frames the spark is shown.
 */
void Mode11Death_Update_Sub9GreyLink(void)
{
    TileBufSelector = TileBuf_DeadLinkPalette;
    DeathModeCounter = SparkFrames;
    Mode11Death_SetTimerAndAdvanceSubmode(GreyLinkFrames);
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_SubASpark  bank 5 $8D0D                         asm:Mode11Death_Update_SubASpark
 * Death step $0A: after the wait, replaces Link by a spark for $0F frames, then hides it.
 *
 * The spark takes Link's two sprite records at Link's position. When the count reaches 0 the sprites are
 * hidden, tune 0 bit $10 is requested and a $2E-frame wait starts.
 */
void Mode11Death_Update_SubASpark(void)
{
    if (ObjTimer[DeathTimer_Id] != 0)
        return;
    u8 tile = DeathModeCounter >= BigSparkFramesLeft ? SmallSparkTile : BigSparkTile;
    Sprites[LinkLeftSprite + Sprite_Y] = ObjY[Link_Id];
    Sprites[LinkRightSprite + Sprite_Y] = ObjY[Link_Id];
    Sprites[LinkLeftSprite + Sprite_Tile] = tile;
    Sprites[LinkRightSprite + Sprite_Tile] = tile;
    Sprites[LinkLeftSprite + Sprite_Attr] = SparkAttrLeft;
    Sprites[LinkRightSprite + Sprite_Attr] = SparkAttrRight;
    Sprites[LinkLeftSprite + Sprite_X] = ObjX[Link_Id];
    Sprites[LinkRightSprite + Sprite_X] = ObjX[Link_Id] + HalfSpriteWidth;
    if (--DeathModeCounter != 0)
        return;     /* spark frames left */
    Tune0Request = Tune0_SparkEnd;
    Sprites[LinkLeftSprite + Sprite_Y] = HiddenSpriteY;
    Sprites[LinkRightSprite + Sprite_Y] = HiddenSpriteY;
    Mode11Death_SetTimerAndAdvanceSubmode(SparkEndFrames);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_SetTimerAndAdvanceSubmode  bank 5 $8D51           asm:Mode11Death_SetTimerAndAdvanceSubmode
 * Shared tail: ObjTimer[$0B] = A, advances the submode.
 */
void Mode11Death_SetTimerAndAdvanceSubmode(u8 frames /*A*/)
{
    ObjTimer[DeathTimer_Id] = frames;
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_Return  bank 5 $8D55                               asm:Mode11Death_Update_Return
 * Shared return of the death steps.
 */
void Mode11Death_Update_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_SubBGameOver  bank 5 $8D56                   asm:Mode11Death_Update_SubBGameOver
 * Death step $0B: after the wait, cues the GAME OVER text and starts a $60-frame wait.
 */
void Mode11Death_Update_SubBGameOver(void)
{
    if (ObjTimer[DeathTimer_Id] != 0)
        return;     /* inlined here: asm:Mode11Death_Update_Return */
    ObjTimer[DeathTimer_Id] = GameOverFrames;
    Mode11Death_SelectTransferBufAndAdvanceSubmode(TileBuf_GameOver);
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Update_SubCEnd  bank 5 $8D63                             asm:Mode11Death_Update_SubCEnd
 * Death step $0C: after the wait, counts the death and goes to the continue menu (mode 8).
 *
 * The save slot's DeathCounts goes up by 1 and stops at $FF.
 */
void Mode11Death_Update_SubCEnd(void)
{
    if (ObjTimer[DeathTimer_Id] != 0)
        return;
    Mode_End();
    GameMode = Mode_ContinueMenu;
    Tune1Request = Tune1_GameOver;
    if (DeathCounts[CurSaveSlot] != MaxDeathCount)
        DeathCounts[CurSaveSlot]++;
}

/* bank5/mode8-continue-mode10-stairs.c: src/bank5/mode8-continue-mode10-stairs.asm as pseudo-C.
 *
 * The update of mode 8, the CONTINUE / SAVE / RETRY menu shown after death, and of mode $10, Link sinking
 * into a cave or dungeon entrance (or taking stairs) before the next mode. Whatever the menu choice, Link
 * gets 3 full hearts back with his heart containers kept.
 */
#include "../zelda.h"

/* Mode 8: GameSubmode is the choice (0 continue, 1 save, 2 retry); bit 7 is set once Start was pressed.
 * ObjTimer of slot 1 times the flash of the chosen line. */
#define Choice_Continue     0
#define Choice_Retry        2
#define ChoiceCount         3
#define ChoiceMask          0x03
#define Choice_Confirmed    0x80
#define FlashTimer          ObjTimer[1]
#define FlashFrames         0x40
#define FlashPhaseBit       0x04        /* the line's palette switches every 4 frames */
#define FlashAttrsOff       0x00
#define FlashAttrsOn        0x55
#define Tune0_Cursor        0x01

/* The cursor is sprite 0: its Y, then 3 bytes from Mode8Continue_CursorSpriteValues. The flash record is
 * 5 bytes, its PPU address low byte at 1 and its attribute byte at 3. */
#define CursorSprite        0x00
#define CursorValuesLast    2
#define FlashRecordLast     4
#define FlashRecord_AddrLo  1
#define FlashRecord_Attrs   3

/* Hearts after the menu: 2 full hearts (HeartValues low nibble) and a full partial heart. */
#define HeartContainersMask 0xF0
#define FullHeartsAfterDeath 0x02
#define PartialHeartFull    0xFF

/* Mode $10. */
#define EntranceTile        0x24    /* the black cave or dungeon entrance */
#define StairsStepFrames    0x03    /* Link moves on frames with FrameCounter & 3 = 0 */

/* Link's two sprite records, $12 and $13. */
#define LinkLeftSprite      0x48
#define LinkRightSprite     0x4C

/* ------------------------------------------------------------------------------------------------
 * Mode8Continue_Update_Full  bank 5 $8AF4                               asm:Mode8Continue_Update_Full
 * Mode 8 update: moves the cursor with Select, confirms with Start, flashes, then leaves the mode.
 *
 * Select moves the cursor 0 -> 1 -> 2 -> 0; Start confirms, and the chosen line then flashes for $40
 * frames, input ignored. The choices lead to: continue -> mode 3; save -> mode $D; retry -> mode 0,
 * entered in its update half at submode 1.
 */
void Mode8Continue_Update_Full(void)
{
    if (GameSubmode & Choice_Confirmed) {
        /* @AnimateSelection */
        if (FlashTimer == 0) {
            /* @HandleActivated */
            GameSubmode &= ChoiceMask;
            Link_ResetStateAndClock();
            u8 choice = GameSubmode;
            GameMode = Mode8Continue_ChoiceModes[choice];
            HeartValues = (HeartValues & HeartContainersMask) | FullHeartsAfterDeath;
            HeartPartial = PartialHeartFull;
            Mode_End();
            if (choice == Choice_Retry) {
                GameSubmode = choice - 1;   /* mode 0 starts at submode 1, already in its update half */
                IsUpdatingMode++;
            }
            Audio_SilenceAll();
            return;
        }
        for (int i = FlashRecordLast; i >= 0; i--)
            DynTileBuf[i] = Mode8Continue_FlashTransferRecord[i];
        DynTileBuf[FlashRecord_AddrLo] = Mode8Continue_FlashAttrAddrsLo[GameSubmode & ChoiceMask];
        DynTileBuf[FlashRecord_Attrs] = (FlashTimer & FlashPhaseBit) ? FlashAttrsOn : FlashAttrsOff;
        return;
    }

    if (ButtonsPressed[Controller_1] & Button_Start) {
        /* @ActivateOption */
        GameSubmode |= Choice_Confirmed;
        FlashTimer = FlashFrames;
        return;
    }
    if (ButtonsPressed[Controller_1] & Button_Select) {
        Tune0Request = Tune0_Cursor;
        GameSubmode++;
        if (GameSubmode == ChoiceCount)
            GameSubmode = Choice_Continue;
    }

    /* @DrawCursor */
    for (int i = CursorValuesLast; i >= 0; i--)
        Sprites[CursorSprite + Sprite_Tile + i] = Mode8Continue_CursorSpriteValues[i];
    Sprites[CursorSprite + Sprite_Y] = Mode8Continue_CursorYs[GameSubmode];
}

/* ------------------------------------------------------------------------------------------------
 * Mode10Stairs_Update_Full  bank 5 $8B8B                                 asm:Mode10Stairs_Update_Full
 * Mode $10 update: sinks Link into a cave or dungeon entrance, then switches to ModeAfterStairs.
 *
 * On the entrance tile (found by the mode's init) Link moves down 1 pixel every 4 frames until ObjY =
 * StairsTargetY, $10 pixels: 61 to 64 frames by the phase of FrameCounter. On any other tile (stairs)
 * the mode ends on its first update frame.
 */
void Mode10Stairs_Update_Full(void)
{
    bool walk_over;
    if (ObjCollidedTile[Link_Id] != EntranceTile) {
        walk_over = true;           /* stairs: no walk */
    } else if (FrameCounter & StairsStepFrames) {
        walk_over = false;          /* not a moving frame */
    } else {
        ObjY[Link_Id]++;
        walk_over = ObjY[Link_Id] == StairsTargetY;
    }
    if (walk_over) {
        GameMode = ModeAfterStairs;
        Mode_End();
    }
    Link_AnimateAndDrawBehindBackground();  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_AnimateAndDrawBehindBackground  bank 5 $8BA8           asm:Link_AnimateAndDrawBehindBackground
 * Animates and draws Link, then puts his sprites behind the background (falls through).
 */
void Link_AnimateAndDrawBehindBackground(void)
{
    Link_EndMoveAndAnimate(Unused);
    Link_PutSpritesBehindBackground();  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_PutSpritesBehindBackground  bank 5 $8BAB                   asm:Link_PutSpritesBehindBackground
 * Sets the behind-background priority bit ($20) in the attributes of Link's two sprites.
 */
void Link_PutSpritesBehindBackground(void)
{
    Sprites[LinkLeftSprite + Sprite_Attr] |= SpriteAttr_BehindBackground;
    Sprites[LinkRightSprite + Sprite_Attr] |= SpriteAttr_BehindBackground;
}

/* bank2/mode13-win-game.c: asm/bank2/mode13-win-game.asm as pseudo-C.
 *
 * The update of mode $13, the ending: Link and Zelda hold up their Triforce pieces while the background
 * flashes; the ending song starts and the peace text is typed; the credits roll (credits.c); then the
 * Triforce of Power and Ganon's ashes stay on screen until Start, which saves and begins the second
 * quest.
 */
#include "../zelda.h"

#define Zelda_Id            1
#define ZeldaPiece_Id       2           /* the Triforce piece over Zelda; later the Triforce and the ashes */
#define LinkPiece_Id        0x13        /* the Triforce piece over Link: the room item's slot */
#define EndingTimer         ObjTimer[Link_Id]

/* Scratch bytes. */
#define ItemFrame           Tmp[0x0C]   /* Anim_WriteSpecificItemSprites: the frame of the item's image */

#define FlashEndTime        0xC0        /* ItemLiftTimer: the flash's last frame */
#define FlashStartTime      0x40
#define LevelPalettesSize   0x24        /* LevelInfo_PalettesTransferBuf with its end marker */
#define BackgroundColorByte 19          /* in the record: colour 0 of palette row 4 */
#define Song_Ending         0x10        /* SongRequest */
#define PeaceTextDelay      0x40        /* frames before the first character */
#define PeaceLongTime       0x40        /* EndingPeaceLongTimer for submodes 1 and 2 together */
#define PeaceHideTime       4           /* below it Link and Zelda are no longer drawn */
#define TileBuf_EndingPalette 0x6A      /* Transfer_EndingPaletteBuf */

#define PieceRaise          0x10        /* a piece is held this far above its holder */
#define ItemId_TriforcePiece 0x1B
#define ItemId_Triforce     0x0E        /* the Triforce of Power */
#define ItemSlot_LinkLifting 0x21
#define LinkLeftSprite      0x48        /* offsets in Sprites */
#define LinkRightSprite     0x4C

#define CharRecordSize      5           /* a one-character transfer record with its end marker */
#define Record_AddrHi       0
#define Record_AddrLo       1
#define Record_Tile         3
#define PeaceCharPeriodMask 0x07        /* a character every 8 frames, */
#define PeaceCharPhase      0x04        /* on the 4th */
#define Text_End            0xFF
#define Tune0_Character     0x10        /* Tune0Request: a character typed (the heart's tune) */
#define PeaceThirdLineLo    0xA0        /* a low address byte below it is in page $23, not $22 */
#define PeaceThirdLineHi    0x23

#define TriforceX           0x78
#define TriforceY           0x88
#define Frame_Ashes         0x0B

/* asm:Mode13WinGame_Update_Sub0Flash@ChangePalette: from $40 frames on, the level's palettes are queued
 * again every frame with another background colour. */
static void ChangePalette(void)
{
    u8 time = ItemLiftTimer;
    if (time < FlashStartTime)
        return;
    for (s8 i = LevelPalettesSize - 1; i >= 0; i--)
        DynTileBuf[i] = LevelInfo_PalettesTransferBuf[i];
    DynTileBuf[BackgroundColorByte] = Ending_FlashColors[time & 3];
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Update  bank 2 $AA10                                           asm:Mode13WinGame_Update
 * Mode $13 (win game) update: runs the handler of the current GameSubmode (0-4).
 */
void Mode13WinGame_Update(void)  /* clobbers X */
{
    switch (TableJump(GameSubmode, Mode13WinGame_Update_JumpTable)) {
    case 0: Mode13WinGame_Update_Sub0Flash();      break;
    case 1:
    case 2: Mode13WinGame_Update_Sub1PeaceText();  break;  /* 1 the text, 2 the wait after it */
    case 3: Mode13WinGame_Update_Sub3Credits();    break;
    case 4: Mode13WinGame_Update_Sub4WaitStart();  break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Update_Sub0Flash  bank 2 $AA23                       asm:Mode13WinGame_Update_Sub0Flash
 * Update submode 0: Link and Zelda hold Triforce pieces until ItemLiftTimer = $C0; flashes from $40.
 *
 * ItemLiftTimer counts the frames up from 0. On the last frame nobody is drawn, the ending song is
 * requested and the timers of the peace text are set.
 */
void Mode13WinGame_Update_Sub0Flash(void)  /* clobbers X */
{
    Sprite_HideAll();
    ItemLiftTimer++;
    if (ItemLiftTimer == FlashEndTime) {
        SongRequest = Song_Ending;
        EndingTimer = PeaceTextDelay;
        EndingPeaceLongTimer = PeaceLongTime;
        GameSubmode++;
    } else {
        Ending_DrawLinkZeldaTriforces();
    }
    ChangePalette();
}

/* ------------------------------------------------------------------------------------------------
 * Ending_DrawLinkZeldaTriforces  bank 2 $AA62                         asm:Ending_DrawLinkZeldaTriforces
 * Draws Link and Zelda, each with a Triforce piece (item $1B) $10 pixels above.
 *
 * Link is drawn as he is when he lifts an item. Anim_FetchObjPosForSpriteDescriptor hands back 0, which
 * serves as his sprite attributes and as the frame of the image.
 */
void Ending_DrawLinkZeldaTriforces(void)  /* clobbers X */
{
    ObjX[LinkPiece_Id] = ObjX[Link_Id];
    ObjY[LinkPiece_Id] = ObjY[Link_Id] - PieceRaise;

    u8 zero = Anim_FetchObjPosForSpriteDescriptor(Link_Id);
    Anim_SetSpriteDescriptorAttributes(zero);
    ItemFrame = zero;
    LeftSpriteOffset = LinkLeftSprite;
    RightSpriteOffset = LinkRightSprite;
    Anim_WriteSpecificItemSprites(Link_Id, ItemSlot_LinkLifting);
    Item_DrawObject(ItemId_TriforcePiece, LinkPiece_Id);

    Anim_FetchObjPosForSpriteDescriptor(Zelda_Id);
    Anim_DrawObjectMirrored(Zelda_Id, Zelda_Id);    /* asm: TXA: her slot number is her frame, 1 */
    ObjX[ZeldaPiece_Id] = ObjX[Zelda_Id];
    ObjY[ZeldaPiece_Id] = ObjY[Zelda_Id] - PieceRaise;
    Item_DrawObject(ItemId_TriforcePiece, ZeldaPiece_Id);
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Update_Sub1PeaceText  bank 2 $AAA9               asm:Mode13WinGame_Update_Sub1PeaceText
 * Update submodes 1 and 2: draws the pair, types the peace text (submode 1 only), ends on the timer.
 *
 * EndingPeaceLongTimer runs through both submodes; at its end the ending's palette is queued for the
 * credits.
 */
void Mode13WinGame_Update_Sub1PeaceText(void)  /* clobbers X */
{
    if (EndingPeaceLongTimer == 0) {
        TileBufSelector = TileBuf_EndingPalette;
        GameSubmode++;
        return;
    }
    Sprite_HideAll();
    if (EndingPeaceLongTimer < PeaceHideTime)
        return;
    Ending_DrawLinkZeldaTriforces();
    if (GameSubmode != 1)
        return;
    if (EndingTimer != 0)
        return;
    Ending_UpdatePeaceTextbox();
}

/* ------------------------------------------------------------------------------------------------
 * Ending_UpdatePeaceTextbox  bank 2 $AB3C                                 asm:Ending_UpdatePeaceTextbox
 * Every 8th frame writes the next Ending_PeaceText character to the screen; at $FF goes to submode 2.
 *
 * "FINALLY," / "PEACE RETURNS TO HYRULE." / "THIS ENDS THE STORY.": each character has its own
 * name table address. A space takes its time like any character and makes no sound.
 */
void Ending_UpdatePeaceTextbox(void)
{
    PeaceCharDelayCounter++;
    if ((PeaceCharDelayCounter & PeaceCharPeriodMask) != PeaceCharPhase)
        return;

    for (s8 i = CharRecordSize - 1; i >= 0; i--)
        DynTileBuf[i] = Ending_PeaceCharTransferRecTemplate[i];
    u8 index = PeaceCharIndex;
    u8 tile = Ending_PeaceText[index];
    if (tile == Text_End) {
        GameSubmode++;
        return;
    }
    DynTileBuf[Record_Tile] = tile;
    if (tile != Chr_Blank)
        Tune0Request = Tune0_Character;
    PeaceCharIndex++;
    u8 addr_lo = Ending_PeaceCharAddrsLo[index];
    DynTileBuf[Record_AddrLo] = addr_lo;
    if (addr_lo < PeaceThirdLineLo)
        DynTileBuf[Record_AddrHi] = PeaceThirdLineHi;
}

/* ------------------------------------------------------------------------------------------------
 * Ending_UpdatePeaceTextbox_Return  bank 2 $AB7E                   asm:Ending_UpdatePeaceTextbox_Return
 * Shared exit of Ending_UpdatePeaceTextbox and Mode13WinGame_Update_Sub4WaitStart.
 */
void Ending_UpdatePeaceTextbox_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Mode13WinGame_Update_Sub4WaitStart  bank 2 $AB7F               asm:Mode13WinGame_Update_Sub4WaitStart
 * Update submode 4: draws the Triforce of Power and Ganon's ashes; Start saves and begins Q2.
 *
 * The only place of mode $13 that reads the controller, and only once the timer set at the end of the
 * credits has run out. Start always leads to the save mode and the second quest, also when the quest
 * just won was the second.
 */
void Mode13WinGame_Update_Sub4WaitStart(void)  /* clobbers X */
{
    Sprite_HideAll();
    ObjX[ZeldaPiece_Id] = TriforceX;
    ObjY[ZeldaPiece_Id] = TriforceY;
    Item_DrawObject(ItemId_Triforce, ZeldaPiece_Id);
    ObjType[ZeldaPiece_Id] = Ganon;     /* the same slot again, for the ashes */
    Ending_DrawAshPile(ZeldaPiece_Id);

    if (EndingTimer != 0)
        return;
    if (!(ButtonsPressed[Controller_1] & Button_Start))
        return;
    Mode_End();
    GameMode = Mode_Save;
    Ppu_TurnOffAllVideo();
    Ppu_TurnOffVideoAndClearNameTables();
    Audio_SilenceAll();
    Profile_SwitchToSecondQuest();
}

/* ------------------------------------------------------------------------------------------------
 * Ending_DrawAshPile  bank 2 $ABB8                                               asm:Ending_DrawAshPile
 * Draws the ash pile (frame $0B, not mirrored) for the object in slot X.
 */
void Ending_DrawAshPile(u8 obj_index /*X*/)  /* clobbers X */
{
    Anim_FetchObjPosForSpriteDescriptor(obj_index);
    Anim_DrawObjectNotMirrored(Frame_Ashes, obj_index);
}

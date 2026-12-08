/* bank5/cave-cellar-enter.c: src/bank5/cave-cellar-enter.asm as pseudo-C.
 *
 * The init steps shared by the cave and cellar modes (9 enter a cellar, $A leave a cave or cellar, $B enter
 * a cave, $C a shortcut cave): sprites, palette fades, attributes, Link's walk in. Palette fades run only in
 * dungeons (cellars): in the overworld the fade steps only advance. Also the per-frame heart refill (potion,
 * pond fairy, end of level).
 */
#include "../zelda.h"

/* Scratch bytes. */
#define MovingDir           Tmp[0x0F]   /* Obj_MoveByQSpeed's direction */

/* The mode $A init steps: GameSubmode. */
#define LeaveCellar_Sprites         0x00
#define LeaveCellar_LevelPalettes   0x01
#define LeaveCellar_StartFadeOut    0x02
#define LeaveCellar_FadeOut         0x03
#define LeaveCellar_LayOutRoom      0x04
#define LeaveCellar_CopyRows        0x05
#define LeaveCellar_TopAttrs        0x06
#define LeaveCellar_BottomAttrs     0x07
#define LeaveCellar_StartFadeIn     0x08
#define LeaveCellar_FadeIn          0x09
#define LeaveCellar_GoToMode4       0x0A

/* FadeCycle: the series in the high nibble, bit 7 = backward. */
#define FadeCycle_LevelOut      0x00    /* series $00 forward: the level's colours fade out */
#define FadeCycle_CellarOut     0x20    /* series $20 forward */
#define FadeCycle_LevelIn       0x80    /* series $00 backward */
#define FadeCycle_CellarIn      0xA0    /* series $20 backward */

/* TileBufSelector. */
#define TileBuf_CellarAttrs     0x26    /* Transfer_CellarAttrsBuf */
#define TileBuf_CavePalettes    0x3E    /* Transfer_CaveBgPaletteRowsBuf */

/* Every cave takes its palette selectors from overworld room $44. */
#define CavePaletteRoomId       0x44

/* Mode 9: Link at the top of the cellar's stairs, facing down, $1C pixels (grid offset -$1C) above
 * Y = $5D, where the walk ends. */
#define CellarStartY            0x41
#define CellarStartGridOffset   0xE4
#define CellarWalkEndY          0x5D
#define LeftStairs              0
#define RightStairs             1
#define UndergroundExit_Cellar  1       /* Link is in a cave or cellar */

/* World_FillHearts. */
#define Tune0_Tick              0x10    /* also rupee counting and text */
#define PartialHeartComplete    0xF8    /* the next tick completes the heart */
#define PartialHeartStep        6

/* ------------------------------------------------------------------------------------------------
 * ModeALeaveCellar_Init  bank 5 $B0FC                                       asm:ModeALeaveCellar_Init
 * Mode $A (leave a cave or cellar) init: runs the handler of the current submode.
 *
 * RoomId is already the room Link returns to. The last step sets mode 4 with IsUpdatingMode still 0, so
 * the room is then entered through Mode4Enter_Init.
 */
void ModeALeaveCellar_Init(void)
{
    switch (TableJump(GameSubmode, ModeALeaveCellar_Init_JumpTable)) {
    case LeaveCellar_Sprites:       Mode_InitSubroom_Sub0();                                break;
    case LeaveCellar_LevelPalettes: ModeALeaveCellar_Init_Sub1_CueLevelPalettes();         break;
    case LeaveCellar_StartFadeOut:  ModeALeaveCellar_Init_Sub2_FadeOutCellar();            break;
    case LeaveCellar_FadeOut:       Mode_InitSubroom_AnimateFade();                         break;
    case LeaveCellar_LayOutRoom:    ModeALeaveCellar_Init_Sub4_LayOutRoom();               break;
    case LeaveCellar_CopyRows:      Mode_CopyNextRowAndAdvanceSubmodeWhenDone();            break;
    case LeaveCellar_TopAttrs:      ModeALeaveCellar_Init_Sub6_FillAttrsTransferTopHalf(); break;
    case LeaveCellar_BottomAttrs:   Mode_InitSubroom_TransferBottomHalfAttrs();             break;
    case LeaveCellar_StartFadeIn:   ModeALeaveCellar_Init_Sub8_FadeInLevel();              break;
    case LeaveCellar_FadeIn:        Mode_InitSubroom_AnimateFade();                         break;
    case LeaveCellar_GoToMode4:     ModeALeaveCellar_Init_SubA_GoToMode4();                break;
    /* No default: step $A leaves the mode. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode_InitSubroom_Sub0  bank 5 $B117                                       asm:Mode_InitSubroom_Sub0
 * Submode 0 of modes 9, $A, $B and $C: clears CurRow and CurOpenedDoors and redraws the sprites.
 *
 * In the overworld it also turns the sprite-0 split on: while it is on Nmi_Isr splits the screen below the
 * status bar and reads no controller. Mode_InitSubroom_TransferBottomHalfAttrs turns it off again.
 */
void Mode_InitSubroom_Sub0(void)
{
    CurRow = 0;
    CurOpenedDoors = 0;
    Mode_InitSubroom_DrawSpritesAndAdvanceSubmode();
    if (CurLevel == Level_Overworld)
        Scroll_WriteAndEnableSprite0();     /* a cave */
}

/* ------------------------------------------------------------------------------------------------
 * Mode_InitSubroom_DrawSpritesAndAdvanceSubmode  bank 5 $B127
 *                                                      asm:Mode_InitSubroom_DrawSpritesAndAdvanceSubmode
 * Goes to the next submode and redraws Link, the map markers and the status bar items.
 */
void Mode_InitSubroom_DrawSpritesAndAdvanceSubmode(void)
{
    GameSubmode++;
    Sprite_DrawBetweenRooms();
}

/* ------------------------------------------------------------------------------------------------
 * Mode9Cellar_Init_Sub5_TransferAttrs  bank 5 $B12C           asm:Mode9Cellar_Init_Sub5_TransferAttrs
 * Mode 9 init, submode 5: cues the cellar's name table attributes; next submode.
 */
void Mode9Cellar_Init_Sub5_TransferAttrs(void)
{
    Mode_InitSubroom_SelectTransferBuf(TileBuf_CellarAttrs);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode_InitSubroom_SelectTransferBuf  bank 5 $B12E             asm:Mode_InitSubroom_SelectTransferBuf
 * Stores static transfer buffer selector A in TileBufSelector and goes to the next submode.
 */
void Mode_InitSubroom_SelectTransferBuf(u8 selector /*A*/)
{
    TileBufSelector = selector;
    Mode_InitSubroom_AdvanceSubmode();  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode_InitSubroom_AdvanceSubmode  bank 5 $B130                   asm:Mode_InitSubroom_AdvanceSubmode
 * Submode step that only goes to the next submode (submode 2 of modes $B and $C); shared exit.
 */
void Mode_InitSubroom_AdvanceSubmode(void)
{
    GameSubmode++;
}

/* The unnamed entry inside Mode9Cellar_Init_Sub1_FadeOutLevel, shared by the four fade starts: in a
 * dungeon sets FadeCycle, advances and runs the first fade step in the same frame; in the overworld
 * (caves do not fade) only advances. */
static void StartFade(u8 fade_cycle)
{
    if (CurLevel == Level_Overworld) {
        Mode_InitSubroom_AdvanceSubmode();
        return;
    }
    Palette_SetFadeCycleAndAdvanceSubmode(fade_cycle);
    Mode_InitSubroom_AnimateFade();     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Mode9Cellar_Init_Sub1_FadeOutLevel  bank 5 $B133             asm:Mode9Cellar_Init_Sub1_FadeOutLevel
 * Mode 9 init, submode 1: starts fade series $00 (the level's colours fade out); next submode.
 */
void Mode9Cellar_Init_Sub1_FadeOutLevel(void)
{
    StartFade(FadeCycle_LevelOut);
}

/* ------------------------------------------------------------------------------------------------
 * Mode_InitSubroom_AnimateFade  bank 5 $B13C                         asm:Mode_InitSubroom_AnimateFade
 * Submode step: runs the palette fade; goes to the next submode when the fade is done.
 *
 * Dungeon only; in the overworld it just goes to the next submode. A fade is 4 palette steps, one every
 * 10 frames.
 */
void Mode_InitSubroom_AnimateFade(void)
{
    if (CurLevel == Level_Overworld) {
        Mode_InitSubroom_AdvanceSubmode();
        return;
    }
    Mode11Death_Update_Sub8Fade();      /* Palette_AnimateFade; the next submode when done */
}

/* ------------------------------------------------------------------------------------------------
 * Mode9Cellar_Init_Sub6_FadeInCellar  bank 5 $B143             asm:Mode9Cellar_Init_Sub6_FadeInCellar
 * Mode 9 init, submode 6: starts fade series $20 backward (the cellar's colours fade in).
 */
void Mode9Cellar_Init_Sub6_FadeInCellar(void)
{
    StartFade(FadeCycle_CellarIn);
}

/* ------------------------------------------------------------------------------------------------
 * ModeALeaveCellar_Init_Sub2_FadeOutCellar  bank 5 $B147 asm:ModeALeaveCellar_Init_Sub2_FadeOutCellar
 * Mode $A init, submode 2: starts fade series $20 forward (the cellar's colours fade out).
 */
void ModeALeaveCellar_Init_Sub2_FadeOutCellar(void)
{
    StartFade(FadeCycle_CellarOut);
}

/* ------------------------------------------------------------------------------------------------
 * ModeALeaveCellar_Init_Sub8_FadeInLevel  bank 5 $B14B     asm:ModeALeaveCellar_Init_Sub8_FadeInLevel
 * Mode $A init, submode 8: starts fade series $00 backward (the level's colours fade in).
 */
void ModeALeaveCellar_Init_Sub8_FadeInLevel(void)
{
    StartFade(FadeCycle_LevelIn);
}

/* ------------------------------------------------------------------------------------------------
 * ModeBCave_Init_Sub1_CueCavePalettes  bank 5 $B14F           asm:ModeBCave_Init_Sub1_CueCavePalettes
 * Modes $B and $C init, submode 1: cues the cave's background palette rows; next submode.
 */
void ModeBCave_Init_Sub1_CueCavePalettes(void)
{
    Mode_InitSubroom_SelectTransferBuf(TileBuf_CavePalettes);
}

/* ------------------------------------------------------------------------------------------------
 * ModeALeaveCellar_Init_Sub1_CueLevelPalettes  bank 5 $B153
 *                                                        asm:ModeALeaveCellar_Init_Sub1_CueLevelPalettes
 * Mode $A init, submode 1: in the overworld, cues the level palettes again; next submode.
 *
 * The cave replaced background palette rows (ModeBCave_Init_Sub1_CueCavePalettes); this puts the
 * overworld's back. In a dungeon it only goes to the next submode.
 */
void ModeALeaveCellar_Init_Sub1_CueLevelPalettes(void)
{
    if (CurLevel != Level_Overworld) {
        Mode_InitSubroom_AdvanceSubmode();
        return;
    }
    Palette_PatchLinkColorAndCueLevelPalettes();
}

/* ------------------------------------------------------------------------------------------------
 * ModeALeaveCellar_Init_SubA_GoToMode4  bank 5 $B15A         asm:ModeALeaveCellar_Init_SubA_GoToMode4
 * Mode $A init, last submode: clears the weapon slots and switches to mode 4 (enter room).
 *
 * IsUpdatingMode is still 0, so Mode4Enter_Init runs next frame and Room_EnterCommon places Link
 * (UndergroundExitType is nonzero: he comes out of the ground).
 */
void ModeALeaveCellar_Init_SubA_GoToMode4(void)
{
    Obj_ResetWeaponSlotsAndLadder();
    GameSubmode = 0;
    GameMode = Mode_EnterRoom;
}

/* The unnamed label inside ModeBCave_Init_Sub5_FillAttrsTransferTopHalf: builds the attribute bytes of
 * room_id and cues their top half. */
static void FillAttrsAndCueTopHalf(u8 room_id)
{
    Room_FillPlayAreaAttrs(room_id);
    Mode3Unfurl_Init_Sub3_TransferTopHalfAttrs();
}

/* ------------------------------------------------------------------------------------------------
 * ModeALeaveCellar_Init_Sub6_FillAttrsTransferTopHalf  bank 5 $B166
 *                                                asm:ModeALeaveCellar_Init_Sub6_FillAttrsTransferTopHalf
 * Mode $A init, submode 6: builds the room's attribute bytes and cues their top half.
 */
void ModeALeaveCellar_Init_Sub6_FillAttrsTransferTopHalf(void)
{
    FillAttrsAndCueTopHalf(RoomId);
}

/* ------------------------------------------------------------------------------------------------
 * ModeBCave_Init_Sub5_FillAttrsTransferTopHalf  bank 5 $B16B
 *                                                       asm:ModeBCave_Init_Sub5_FillAttrsTransferTopHalf
 * Modes $B and $C init, submode 5: builds the cave's attribute bytes and cues their top half.
 *
 * Every cave uses the palette selectors of overworld room $44 (its attribute bytes A and B, bits 1-0).
 */
void ModeBCave_Init_Sub5_FillAttrsTransferTopHalf(void)
{
    FillAttrsAndCueTopHalf(CavePaletteRoomId);
}

/* ------------------------------------------------------------------------------------------------
 * Mode_InitSubroom_TransferBottomHalfAttrs  bank 5 $B173 asm:Mode_InitSubroom_TransferBottomHalfAttrs
 * Submode step of modes $A, $B and $C: cues the bottom attribute half, ends the sprite-0 split.
 *
 * The called step advances the submode. The asm has an unreachable INC GameSubmode after its JMP.
 */
void Mode_InitSubroom_TransferBottomHalfAttrs(void)
{
    Mode3Unfurl_Init_Sub4_TransferBottomHalfAttrs();
    IsSprite0CheckActive = 0;
}

/* ------------------------------------------------------------------------------------------------
 * ModeBCave_Init_Sub8_WalkIn  bank 5 $B180                             asm:ModeBCave_Init_Sub8_WalkIn
 * Modes $B and $C init, submode 8: walks Link up into the cave, then starts the mode's update.
 *
 * Submode 7 put Link at X = $70, Y = $DD facing up with grid offset $30. In these modes
 * Link_EndMoveAndAnimate zeroes a grid offset that is a multiple of 8, so the walk ends when the offset
 * reaches $28: Link moves 8 pixels, to Y = $D5.
 */
void ModeBCave_Init_Sub8_WalkIn(void)
{
    if (ObjGridOffset[Link_Id] == 0) {
        Room_RunEntryTasks();           /* the walk is over */
        return;
    }
    ObjInputDir[Link_Id] = ObjDir[Link_Id];
    MovingDir = ObjDir[Link_Id];
    Obj_MoveByQSpeed(Link_Id);
    Link_EndMoveAndAnimateInRoom();
}

/* ------------------------------------------------------------------------------------------------
 * Mode9Cellar_Init_Sub8_EnterCellar  bank 5 $B199               asm:Mode9Cellar_Init_Sub8_EnterCellar
 * Mode 9 init, submode 8: sets up the cellar room and puts Link at the top of its stairs.
 *
 * Room_EnterCommon ends in Mode_BeginUpdate, which zeroes GameSubmode and sets IsUpdatingMode; both are
 * put back so that the init goes on with submode 9. Link starts on the left stairs when he came from the
 * room the cellar's attribute A names, else on the right; every treasure cellar of the level data has A
 * and B equal to the one room leading to it, so there he always starts on the left.
 * Grid offset -$1C is the distance to Y = $5D; after 4 pixels it is a multiple of 8, which
 * Link_EndMoveAndAnimate zeroes, and Link goes on in steps of 8 pixels.
 */
void Mode9Cellar_Init_Sub8_EnterCellar(void)
{
    u8 submode = GameSubmode;
    Room_EnterCommon();
    Obj_ResetWeaponSlotsAndLadder();
    GameSubmode = submode;

    u8 stairs = CellarSourceRoomId == LevelBlockAttrsA[RoomId] ? LeftStairs : RightStairs;
    ObjX[Link_Id] = Mode9Cellar_LinkStartXs[stairs];
    ObjY[Link_Id] = CellarStartY;
    ObjDir[Link_Id] = Dir_Down;
    ObjGridOffset[Link_Id] = CellarStartGridOffset;
    IsUpdatingMode = 0;                 /* still initializing */
    DoorwayDir = 0;
    GameSubmode++;
}

/* ------------------------------------------------------------------------------------------------
 * Mode9Cellar_Init_Sub9_WalkIn  bank 5 $B1CD                         asm:Mode9Cellar_Init_Sub9_WalkIn
 * Mode 9 init, submode 9: walks Link down the cellar stairs to Y = $5D, then starts the update.
 *
 * Each frame is a normal Link_Update with the input direction set to Link's facing direction (down).
 */
void Mode9Cellar_Init_Sub9_WalkIn(void)
{
    ObjInputDir[Link_Id] = ObjDir[Link_Id];
    Link_Update();
    if (ObjY[Link_Id] != CellarWalkEndY)
        return;
    ObjState[Link_Id] = 0;
    UndergroundExitType = UndergroundExit_Cellar;
    IsUpdatingMode = 1;
}

/* ------------------------------------------------------------------------------------------------
 * World_FillHearts  bank 5 $B1E6                                                 asm:World_FillHearts
 * One tick of the heart refill: grows the partial heart, completes hearts, stops when full.
 *
 * World_UpdateHeartsAndRupees calls it once per frame. The partial heart grows by 6 per tick; once it is
 * $F8 or more the next tick completes the heart: 43 frames per empty heart. Every tick requests the tick
 * sound. The end of a refill also ends the pause a potion started and clears IsSwordBlocked, whatever
 * started the refill.
 */
void World_FillHearts(void)
{
    if (World_IsFillingHearts == 0)
        return;
    Tune0Request = Tune0_Tick;
    if (HeartPartial < PartialHeartComplete) {
        HeartPartial += PartialHeartStep;
        return;
    }
    HeartPartial = 0;                   /* the next heart starts empty */
    if (!Inv_CompareHeartsToContainers()) {
        HeartValues++;                  /* one more full heart */
        return;
    }
    HeartPartial--;                     /* the last container: full ($FF); the refill ends */
    IsSwordBlocked = 0;
    World_IsFillingHearts = 0;
    PauseState = 0;
}

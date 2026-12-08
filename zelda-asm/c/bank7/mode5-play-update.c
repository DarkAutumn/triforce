/* bank7/mode5-play-update.c: src/bank7/mode5-play-update.asm as pseudo-C.
 *
 * The per-frame update of play (mode 5, and the cellar and cave modes 9, $A, $B, $C): the flute freeze,
 * pause, the submenu, then Link, the monsters' chase target, the weapon slots $0D-$12, the object slots $0B
 * down to $01, the per-room checks, the room item, hearts and rupees. Also Link's own update and the grid
 * alignment helper.
 *
 * The shared RTS Obj_SnapToGrid_Return is each early "return" of Link_Update, Link_EndMoveAndAnimateInRoom
 * and Obj_SnapToGrid: inlined here: asm:Obj_SnapToGrid_Return
 */
#include "../zelda.h"

#define PauseState_Select     1       /* paused with Select; toggled by it */
#define PauseState_ByGame     2       /* paused by the game (the potion refill): Select is ignored */
#define ApuStatus_AllButDmc   0x0F    /* the two squares, the triangle and the noise channel on */
#define ClockInvincibility    0x10    /* added to Link's invincibility timer every frame of the clock */
#define ChaseTimerMask        0x07    /* ChaseLongTimer reloads with 0-7 units of 10 frames */
#define FullHeartsMask        0x0F    /* low nibble of HeartValues: full hearts */
#define Tune0_LowHearts       0x40    /* the low-hearts beep */
#define RoomAttrA_Sea         0x04    /* LevelBlockAttrsA in the OW: the room has the sea sound */
#define Sfx_Sea               0x20
#define TileBuf_StatusBarMap  0x44    /* TileBufSelector of the level's status bar map */
#define GridAlignMask         0xF8    /* positions on a grid point: X a multiple of 8 */
#define GridRowY              0x05    /* ... and Y a multiple of 8, plus 5 */

/* ------------------------------------------------------------------------------------------------
 * Mode5Play_Update  bank 7 $EC1B                                                     asm:Mode5Play_Update
 * Runs one frame of play: flute freeze, room brightening, pause, submenu, else the world update.
 *
 * Mode_Update runs it for modes 5, 9 (cellar), $A, $B (cave) and $C. While FluteTimer is nonzero ($98
 * frames after the flute is used; the NMI handler counts it down) nothing at all is updated. While paused
 * or in the submenu only the hearts and rupees are stepped for the world.
 */
void Mode5Play_Update(void)
{
    if (FluteTimer != 0)
        return;  /* inlined here: asm:Mode_GoToNext_Return */

    /* A candle fire fading a dark room to light: only the fade runs. */
    if (IsRoomBrightening) {
        Candle_UpdateRoomLight();
        return;
    }

    /* Select toggles the pause between 0 and 1, unless the game paused (2). */
    if (SubmenuState == 0) {
        if (PauseState != PauseState_ByGame && (ButtonsPressed[Controller_1] & Button_Select)) {
            PauseState ^= PauseState_Select;
            if (PauseState == 0)
                hw_write(ApuStatus, ApuStatus_AllButDmc);   /* unpaused: the sound comes back */
        }
        if (PauseState != 0) {
            Ppu_ClearGrayscaleInMask();
            World_UpdateHeartsAndRupees();
            return;
        }
    }

    Sprite_HideObjectSprites();
    ObjInputDir[Link_Id] = ButtonsDown[Controller_1] & Dir_Mask;  /* the pad's bits are the direction bits */

    /* The submenu is open or scrolling: it ends with World_UpdateHeartsAndRupees. */
    if (SubmenuState != 0) {
        Ppu_ClearGrayscaleInMask();
        Submenu_UpdateAndDrawMeters();
        return;
    }

    /* Start: the submenu begins scrolling in (state 1); nothing else runs this frame. */
    if (ButtonsPressed[Controller_1] & Button_Start) {
        SubmenuState++;
        return;
    }
    Mode5Play_UpdateWorld();     /* asm: a branch to it */
}

/* ------------------------------------------------------------------------------------------------
 * Mode5Play_UpdateWorld  bank 7 $EC7A                                           asm:Mode5Play_UpdateWorld
 * Updates Link, the chase target, the weapon slots, object slots $0B-$01 and the per-room checks.
 *
 * Order: Link; the weapon slots; slots $0B down to 1 (slot $0C is not updated here). If Link's update
 * left the mode (IsUpdatingMode = 0), all of that after Link is skipped. Leaves CurObjIndex = $0B.
 */
void Mode5Play_UpdateWorld(void)
{
    /* The clock: $10 more invincibility every frame; it drops 1 per 2 frames, so it rises and wraps. */
    if (InvClock)
        ObjInvincibilityTimer[Link_Id] += ClockInvincibility;

    Link_Update();
    if (IsUpdatingMode) {
        /* While monsters chase Link, the chase target is his position. */
        if (!IsChasingOtherTarget) {
            ChaseTargetX = ObjX[Link_Id];
            ChaseTargetY = ObjY[Link_Id];
        }

        Sword_UpdateSwordOrRod(Sword_Id);
        SwordShot_UpdateOrMagicShot(SwordShot_Id);
        Boomerang_UpdateOrFood(Boomerang_Id);
        Bomb_UpdateBombOrFire(FirstBomb_Id);
        Bomb_UpdateBombOrFire(SecondBomb_Id);
        Rod_UpdateRodOrArrow(Arrow_Id);

        /* ChaseLongTimer expired (the NMI handler counts it per 10 frames): reload it with a random 0-7
         * (0 expires again next frame) and flip the flag. On the flip to 1, a target still equal to Link
         * (no food set it in a weapon update above) becomes Link mirrored through the screen's centre. */
        if (ChaseLongTimer == 0) {
            ChaseLongTimer = Random[1] & ChaseTimerMask;
            IsChasingOtherTarget ^= 1;
            if (IsChasingOtherTarget && ChaseTargetX == ObjX[Link_Id]) {
                ChaseTargetX = (u8)~ChaseTargetX;   /* 255 - X */
                ChaseTargetY = (u8)~ChaseTargetY;
            }
        }

        /* Slots CurObjIndex ($0B) down to 1. An object in the spawn cloud or dying, or one that checks its
         * collisions and draws itself, is done after its update. Bit $04 is looked at only when bit $01
         * is clear, so attribute $05 acts like $01. */
        do {
            u8 obj_index = CurObjIndex;
            Obj_DecInvincibilityTimer(obj_index);
            if (ObjType[obj_index] != 0) {
                Obj_Update(ObjType[obj_index], obj_index);
                obj_index = CurObjIndex;
                if (ObjMetastate[obj_index] == Metastate_Normal && !(ObjAttr[obj_index] & ObjAttr_SelfChecked)) {
                    if (!(ObjAttr[obj_index] & ObjAttr_DrawsItself))
                        Anim_AnimateAndDrawObjectWalking(obj_index);
                    u8 collider = CurObjIndex, y_left = Unused;
                    Collision_CheckMonsterVsWeaponsAndLink(&collider, &y_left);
                }
            }
        } while (--CurObjIndex != 0);
        CurObjIndex = LastMonster_Id;   /* ready for the next frame, as room entry leaves it */

        /* At most the partial heart left: the low-hearts beep, every frame. */
        if ((HeartValues & FullHeartsMask) == 0)
            Tune0Request |= Tune0_LowHearts;

        if (CurLevel != Level_Overworld) {
            /* Statues, the Triforce map marker, secrets, shutters, doors, the Triforce of Power fanfare. */
            Statue_Update();
            StatusBar_UpdateTriforceMarker();
            Secret_CheckUnderworld();
            Shutter_OpenTriggered();
            Door_Update();
            Item_UpdatePowerTriforceFanfare();
        } else {
            /* The OW and its caves. In mode 5, the sea sound where the room has it (else effect 0). */
            if (GameMode == Mode_Play)
                Sfx_Play((LevelBlockAttrsA[RoomId] & RoomAttrA_Sea) ? Sfx_Sea : 0);
            Zora_TrySpawn();
        }

        /* The map was picked up: cue the level's status bar map, unless the buffer is in use this frame. */
        if (DynTileBufLen == 0 && StatusBarMapTrigger) {
            StatusBarMapTrigger = 0;
            TileBufSelector = TileBuf_StatusBarMap;
        }
    }

    /* Whether or not the objects ran: the item lift, the room item, the status bar items. */
    Link_CheckLiftItem();
    Item_MoveAndDrawRoomItem();
    Item_TryTakeRoomItem();
    StatusBar_DrawItemsAndEnsureSelection();
    World_UpdateHeartsAndRupees();   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * World_UpdateHeartsAndRupees  bank 7 $ED89                               asm:World_UpdateHeartsAndRupees
 * Steps the heart refill and the rupee count, one tick each (World_FillHearts, Inv_ChangeRupees).
 *
 * Runs every frame play gets past the flute freeze and the brightening, but the frame Start opens the
 * submenu: also while paused and in the submenu. The end-level mode calls it too.
 */
void World_UpdateHeartsAndRupees(void)
{
    World_FillHearts();
    Inv_ChangeRupees();
}

/* ------------------------------------------------------------------------------------------------
 * Link_Update  bank 7 $EDA0                                                               asm:Link_Update
 * Updates Link for one frame: invincibility timer, input, movement, animation, grid alignment.
 *
 * Halted ((ObjState & $C0) = $40), only the timer runs. Paralyzed (a Like-Like holds him), the direction
 * input is dropped but A and B still reach Link_HandleInput. Also called while Link walks into a cellar
 * (mode 9 init), with a forced input direction.
 */
void Link_Update(void)
{
    Obj_DecInvincibilityTimer(Link_Id);
    if ((ObjState[Link_Id] & LinkState_HaltMask) == LinkState_Halted)
        return;

    /* ObjInputDir holds only direction bits here, so this leaves 0. */
    if (IsLinkParalyzed)
        ObjInputDir[Link_Id] &= (u8)~Dir_Mask;

    u8 walker_index = Link_HandleInput();
    Walker_Move(walker_index);
    Link_EndMoveAndAnimateInRoom();   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_EndMoveAndAnimateInRoom  bank 7 $EDC5                             asm:Link_EndMoveAndAnimateInRoom
 * Finishes Link's move in a room: animate, draw behind UW door frames, snap to the grid.
 *
 * Also jumped to after Obj_MoveByQSpeed where Link walks by himself (cave-cellar-enter,
 * update-mode-dispatch). In mode $A it returns at once.
 */
void Link_EndMoveAndAnimateInRoom(void)
{
    if (GameMode == Mode_LeaveCellar)
        return;
    Link_EndMoveAndAnimate(Unused);
    if (CurLevel != Level_Overworld)
        Link_PutSpritesBehindSideDoorways();   /* in horizontal doorways his sprites go behind */
    Obj_SnapToGrid(Link_Id);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Obj_SnapToGrid  bank 7 $EDD7                                                         asm:Obj_SnapToGrid
 * Snaps an object that is on a grid point to X = multiple of 8, Y = (multiple of 8) + 5.
 *
 * Only when ObjGridOffset is 0. Aligned positions: ($30, $7D), ($58, $B5). Also called by Shove_MovePixels
 * for any slot.
 */
void Obj_SnapToGrid(u8 obj_index /*X*/)
{
    if (ObjGridOffset[obj_index] != 0)
        return;
    ObjX[obj_index] &= GridAlignMask;
    ObjY[obj_index] = (ObjY[obj_index] & GridAlignMask) | GridRowY;
}

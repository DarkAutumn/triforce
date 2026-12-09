/* bank5/mode11-death-init.c: asm/bank5/mode11-death-init.asm as pseudo-C.
 *
 * The init half of the death mode ($11), run every frame until it starts the update: step 0 freezes the
 * room and starts Link's 33-frame flash; step 1 waits it out, sets up the death sequence (the death fade
 * series, four spins) and silences all sound.
 */
#include "../zelda.h"

/* Step 0: Link flashes while his invincibility timer runs ($10 steps, one every second frame); the object
 * timer covers them, one per frame. */
#define DeathFlashSteps     0x10
#define DeathFlashFrames    0x21

/* Step 1. Unique room ids $3E and $3F are the cellars: they have no doors. */
#define CellarRoomIdMask    0x3E
#define CellarRoomIds       0x3E
#define FadeCycle_Death     0x60    /* fade series 6, step 0 */
#define DeathSpins          4
#define UnreadTimer_Id      0x0A    /* ObjTimer[$0A] = 2: no death-mode routine reads it */
#define UnreadTimerValue    2

/* Audio_SilenceSongTune1AndSample: a request with bit 7 set stops the song (tune channel 0), and as the
 * effect request the DMC sample and tune channel 1 (Sfx_Drive). */
#define Tune_Silence        0x80
#define Effect_Silence      0x80

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Init  bank 5 $8A2F                                                 asm:Mode11Death_Init
 * Death mode init, run each frame: step 0 freezes the room and starts Link's 33-frame flash.
 *
 * Every frame of both steps Link's invincibility timer counts down and Link is redrawn, so he flashes while
 * it runs. Monsters and the other objects are not updated during the death mode.
 */
void Mode11Death_Init(void)
{
    Obj_DecInvincibilityTimer(Link_Id);
    Link_EndMoveAndAnimate(Unused);
    if (GameSubmode != 0) {
        Mode11Death_Init_Sub1();
        return;
    }

    /* Step 0 (one frame). */
    Sprite_HideAll();
    StatusBar_UpdateTriforceMarker();
    Link_DrawBetweenRooms();
    StatusBar_DrawItemsAndEnsureSelection();
    Ppu_ClearGrayscaleInMask();
    PauseState = 0;
    HeartPartial = 0;
    StatusBar_FormatText();
    GameSubmode++;
    ObjInvincibilityTimer[Link_Id] = DeathFlashSteps;
    ObjTimer[Link_Id] = DeathFlashFrames;
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Init_Sub1  bank 5 $8A60                                       asm:Mode11Death_Init_Sub1
 * Death mode init step 1: waits out the flash, then sets up the death sequence and starts updating.
 *
 * Outside a cellar the room's doors are laid out again from the current open-door mask
 * (Door_LayOutWithPrevOpened lays them out from PrevOpenedDoors; it does nothing in the overworld).
 */
void Mode11Death_Init_Sub1(void)
{
    if (ObjTimer[Link_Id] != 0)
        return;     /* still flashing */
    if ((Room_GetUniqueRoomId() & CellarRoomIdMask) != CellarRoomIds) {
        PrevOpenedDoors = CurOpenedDoors;
        Door_LayOutWithPrevOpened();
    }
    FadeCycle = FadeCycle_Death;
    ObjTimer[UnreadTimer_Id] = UnreadTimerValue;
    GameSubmode = 0;
    CurRow = 0;
    ObjState[Link_Id] = 0;
    DeathModeCounter = DeathSpins;
    ObjDir[Link_Id] = Dir_Down;     /* the spin starts facing down: the same 4 as the count */
    IsUpdatingMode++;               /* from the next frame the update half runs */
    Audio_SilenceSongTune1AndSample();  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Audio_SilenceSongTune1AndSample  bank 5 $8A8E                   asm:Audio_SilenceSongTune1AndSample
 * Requests silence: $80 to tune channel 0 (stops the song) and $80 as the effect request.
 */
void Audio_SilenceSongTune1AndSample(void)
{
    Tune0Request = Tune_Silence;
    EffectRequest = Effect_Silence;
}

/* ------------------------------------------------------------------------------------------------
 * Mode11Death_Init_Return  bank 5 $8A96                                   asm:Mode11Death_Init_Return
 * Shared return of the routines above.
 */
void Mode11Death_Init_Return(void)
{
}

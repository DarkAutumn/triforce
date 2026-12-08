/* bank7/run-game-nmi.c: asm/bank7/run-game-nmi.asm as pseudo-C.
 *
 * Reset and the NMI. The main thread clears everything, enables the NMI and idles forever; every frame of
 * the game is one run of Nmi_Isr: PPU control and mask, sprite DMA, the transfer buffer, the sprite-0
 * split, the scroll, the timers, the controllers, the random register, the sound, then the mode's init or
 * update. A frame that runs past the next vertical blank loses that NMI (the NMI is off until the end).
 */
#include "../zelda.h"

/* Scratch bytes. */
#define TimerFloor        Tmp[0x00]   /* the address below the first timer (LongTimerCycle's) */
#define RandomBit         Tmp[0x00]   /* bit 1 of the first random byte */

/* The zero-page address of a variable, as the timer loop indexes them. */
#define AddrOf(var)       ((u8)(&(var) - MEM))

#define LongTimerPeriod   10          /* LongTimerCycle counts 9 down to 0 */
#define RandomBytes       13
#define RandomTapBit      0x02        /* the new bit: bit 1 of Random[0] xor bit 1 of Random[1] */
#define ApuStatus_AllButDmc 0x0F
#define SignBit           0x80

/* ------------------------------------------------------------------------------------------------
 * Reset_RunGame  bank 7 $E440                                                           asm:Reset_RunGame
 * Boot entry after reset: clears RAM, sound and video, enables the NMI, then idles forever.
 *
 * Clearing IsGameInitialized makes the first NMI copy the common code and data to RAM before any mode
 * runs; Reset_ClearRam zeroes GameMode, so the game starts in mode 0 with its init routine.
 */
void Reset_RunGame(void)
{
    IsGameInitialized = 0;
    Save_InitSaveRam();
    Reset_ClearRam();
    Reset_ClearAudioAndVideo();
    u8 control = CurPpuControl | PpuCtrl_Nmi | PpuCtrl_Sprites8x16;
    hw_write(PpuControl, control);
    CurPpuControl = control;
    Reset_LoopForever();    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Reset_LoopForever  bank 7 $E45B                                                   asm:Reset_LoopForever
 * The main thread idles here forever; every frame is done by Nmi_Isr.
 */
void Reset_LoopForever(void)
{
    for (;;)
        ;
}

/* ------------------------------------------------------------------------------------------------
 * Reset_ClearAudioAndVideo  bank 7 $E45E                                     asm:Reset_ClearAudioAndVideo
 * Resets the DMC level, enables the four tone/noise channels, blanks the screen and both name tables.
 *
 * The mask written here has rendering off (only the left-column bits, which do nothing then); CurPpuMask
 * is not updated (Ppu_TurnOffAllVideo writes 0 to both).
 */
void Reset_ClearAudioAndVideo(void)
{
    hw_write(DmcCounter, 0);
    hw_write(ApuStatus, ApuStatus_AllButDmc);
    hw_write(PpuMask, PpuMask_LeftColumns);
    Ppu_TurnOffVideoAndClearNameTables();   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Ppu_TurnOffVideoAndClearNameTables  bank 7 $E46D                 asm:Ppu_TurnOffVideoAndClearNameTables
 * Hides all sprites, resets scroll and PPU control, turns rendering off, blanks both name tables.
 *
 * Called by the mode inits before a screen is rebuilt.
 */
void Ppu_TurnOffVideoAndClearNameTables(void)
{
    Sprite_HideAll();
    Ppu_ResetRegisters();
    Ppu_TurnOffAllVideo();
    Ppu_ClearNameTableAtHiAddr(Ppu_NameTable0Hi);
    Ppu_ClearNameTableAtHiAddr(Ppu_NameTable2Hi);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Ppu_ClearNameTableAtHiAddr  bank 7 $E47D                                 asm:Ppu_ClearNameTableAtHiAddr
 * Fills the name table at address A * $100 with blank tile $24 and attribute byte 0.
 */
void Ppu_ClearNameTableAtHiAddr(u8 name_table_hi /*A*/)
{
    Ppu_ClearNameTable(name_table_hi, Tile_Black, 0);
}

/* ------------------------------------------------------------------------------------------------
 * Nmi_Isr  bank 7 $E484                                                                       asm:Nmi_Isr
 * NMI handler: runs one complete game frame, once per vertical blank.
 *
 * The NMI stays off from the first write to the last, and PpuStatus is read before it is turned on again,
 * so a frame that takes too long simply loses the next NMI. Registers are not saved: the main thread is
 * the empty loop of Reset_LoopForever.
 */
void Nmi_Isr(void)
{
    /* PPU control: a requested name table switch toggles $2000 <-> $2800; the NMI off for the frame.
     * The register also gets bit 0 clear. */
    u8 control = CurPpuControl;
    if (SwitchNameTablesReq)
        control ^= PpuCtrl_NameTableY;
    control &= (u8)~PpuCtrl_Nmi;
    CurPpuControl = control;
    hw_write(PpuControl, control & (u8)~PpuCtrl_NameTableOdd);

    /* PPU mask: all rendering on with the sprite-0 check, or when the dynamic buffer is sent and the video
     * is not held off (the mode 3 init holds it off through its nine steps); else as it is, so a screen a
     * mode turned off stays off while a static buffer is sent. */
    u8 mask = CurPpuMask;
    if (IsSprite0CheckActive || (TileBufSelector == 0 && !IsVideoHeldOff))
        mask |= PpuMask_ShowAll;
    hw_write(PpuMask, mask);
    CurPpuMask = mask;

    /* Sprite DMA from page 2, then this frame's transfer buffer (which also resets TileBufSelector,
     * SwitchNameTablesReq and the dynamic buffer). */
    hw_write(OamAddr, 0);
    hw_write(SpriteDma, SpritesPage);
    hw_write(PpuScroll, 0);
    hw_write(PpuScroll, 0);
    Transfer_SendCurBuf();

    /* Park the PPU address at $3F00, then $0000. */
    hw_write(PpuAddr, Ppu_PaletteHi);
    hw_write(PpuAddr, 0);
    hw_write(PpuAddr, 0);
    hw_write(PpuAddr, 0);

    /* Wait for the end of vertical blank to clear last frame's sprite-0 hit; then reset the latch. */
    while (hw_read(PpuStatus) & PpuStatus_Sprite0Hit)
        ;
    hw_read(PpuStatus);

    /* The status bar split: wait for the sprite-0 hit and set the scroll below it. */
    if (IsSprite0CheckActive)
        Scroll_WaitSprite0AndSplit();

    /* The scroll, only while a mode updates and only in modes 0, 5, 9, $B, $C and $13. */
    if (IsUpdatingMode) {
        u8 mode = GameMode;
        if (mode == Mode_Demo || mode == Mode_Play || mode == Mode_Cellar || mode == Mode_Cave
            || mode == Mode_ShortcutStairs || mode == Mode_WinGame) {
            hw_read(PpuStatus);
            hw_write(PpuScroll, CurHScroll);
            hw_write(PpuScroll, CurVScroll);
            hw_write(PpuControl, CurPpuControl);
        }
    }

    /* The timers, unless the submenu is open or the game paused. The frame timers DoorTimer ($27) to
     * FluteTimer ($3C) every frame; when LongTimerCycle wraps (every 10th frame) the long timers from
     * ObjStunTimer ($3D) to UnusedLongTimer ($4E) too. A timer at 0 stays at 0. */
    if ((SubmenuState | PauseState) == 0) {
        u8 last = AddrOf(FluteTimer);
        TimerFloor = AddrOf(LongTimerCycle);
        if ((s8)--LongTimerCycle < 0) {
            LongTimerCycle = LongTimerPeriod - 1;
            last = AddrOf(UnusedLongTimer);
        }
        for (u8 timer = last; timer != TimerFloor; timer--) {
            if (MEM[timer] != 0)
                MEM[timer]--;
        }
    }

    /* The controllers, not during the sprite-0 split (they keep their last values). */
    if (!IsSprite0CheckActive)
        Input_ReadControllers();

    /* The random register, every frame: the new bit enters bit 7 of Random[0], each byte's bit 0 the next
     * byte's bit 7. It does not depend on input. */
    RandomBit = Random[0] & RandomTapBit;
    bool carry = ((Random[1] & RandomTapBit) ^ RandomBit) != 0;
    for (int i = 0; i < RandomBytes; i++) {
        bool out = Random[i] & 1;
        Random[i] = (Random[i] >> 1) | (carry ? SignBit : 0);
        carry = out;
    }

    Audio_Drive(RandomBytes + AddrOf(Random[0]));   /* asm: X as the loop left it */
    FrameCounter++;

    /* The mode: its init routine until Mode_BeginUpdate sets IsUpdatingMode, then its update. */
    if (!IsUpdatingMode)
        Mode_InitGameOrMode();
    else
        Mode_Update();

    hw_read(PpuStatus);     /* clears the vertical blank flag, so turning the NMI on cannot fire it */
    control = CurPpuControl | PpuCtrl_Nmi;
    hw_write(PpuControl, control);
    CurPpuControl = control;
}

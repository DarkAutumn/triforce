/* bank0/drive-audio-tune0.c: asm/bank0/drive-audio-tune0.asm as pseudo-C.
 *
 * The sound driver's frame, called once a frame from the NMI handler: the five drivers in the order
 * tune 1, noise effect, sample, song, tune 0, then the five requests are cleared, so a request lasts one
 * frame. And the driver of tune channel 0, the short tunes on square 0 (an item, the low hearts' beep
 * ...): a script read one byte a frame.
 */
#include "../zelda.h"

#define ApuStatus_AllOff        0x00
#define ApuStatus_ToneAndNoise  0x0F    /* the two squares, the triangle and the noise; not the DMC */
#define FrameCounter_Reset      0xFF    /* written to the APU frame counter once a frame */

#define Tune0_SilenceSong       0x80    /* Tune0Request: not a tune, stops the song */
#define Tune0_HeartWarning      0x40    /* starts only when no tune 0 is playing */
#define Script_End              0x00
#define Script_DutyBit          0x80    /* a byte for Sq0Duty; its note follows */
#define Sq_Silent               0x90    /* duty byte: constant volume 0 */
#define Sq_LengthReload         0x18
#define Sq_NoSweep              0x7F

/* The number, from 1, of the lowest bit set in a request (asm: INY / LSR / BCC back). */
static u8 LowestBitNumber(u8 request)
{
    u8 number = 0;
    bool bit;
    do {
        number++;
        bit = request & 1;
        request >>= 1;
    } while (!bit);
    return number;
}

/* ------------------------------------------------------------------------------------------------
 * Audio_Drive  bank 0 $9825                                                             asm:Audio_Drive
 * Runs the sound driver for one frame: all channel drivers, then clears the sound requests.
 *
 * While the game is paused every channel is cut each frame and only tune channel 0 is driven: the song,
 * tune 1, the effect and the sample stand still, and a request for one of them made in such a frame is
 * lost. The X register runs from the caller through tune 1's and the effect's drivers into the sample's,
 * which may write it to the DMC (Sample_Drive).
 */
void Audio_Drive(u8 leaked_x /*X*/)  /* clobbers X */
{
    if (PauseState != 0) {
        hw_write(ApuStatus, ApuStatus_AllOff);
        hw_write(ApuStatus, ApuStatus_ToneAndNoise);
    } else {
        hw_write(Ctrl2FrameCtr, FrameCounter_Reset);    /* the APU's frames in step with the video's */
        leaked_x = Audio_DriveTune1(leaked_x);
        leaked_x = Sfx_Drive(leaked_x);
        Sample_Drive(leaked_x);
        Song_Drive();
    }
    Audio_DriveTune0();

    Tune0Request = 0;
    EffectRequest = 0;
    Tune1Request = 0;
    SampleRequest = 0;
    SongRequest = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Audio_DriveTune0_SilenceSong  bank 0 $98C9                           asm:Audio_DriveTune0_SilenceSong
 * Jump to Song_Silence for tune 0 request $80 (within branch range of Audio_DriveTune0).
 */
void Audio_DriveTune0_SilenceSong(void)
{
    Song_Silence();
}

/* ------------------------------------------------------------------------------------------------
 * Audio_DriveTune0  bank 0 $98CC                                                   asm:Audio_DriveTune0
 * Starts a requested tune on square channel 0 or plays the next script byte of the current one.
 *
 * The lowest bit set in the request picks the tune; CurTune0 keeps the whole request byte. Any request
 * but the heart warning replaces the tune that is playing. While CurTune0 is not 0 the song leaves
 * square 0 alone (Song_ApplySq1Effects).
 */
void Audio_DriveTune0(void)  /* clobbers X */
{
    u8 request = Tune0Request;
    if (request & Tune0_SilenceSong) {
        Audio_DriveTune0_SilenceSong();     /* asm: a branch to it */
        return;
    }
    bool start = request != 0 && (request != Tune0_HeartWarning || CurTune0 == 0);
    if (start) {
        CurTune0 = request;
        Tune0ScriptOffset = (Audio_Tune0Scripts - 1)[LowestBitNumber(request)];
    } else if (CurTune0 == 0) {
        return;
    }

    u8 script_byte = Audio_Tune0Scripts[Tune0ScriptOffset++];
    if (script_byte & Script_DutyBit) {
        hw_write(Sq0Duty, script_byte);
        script_byte = Audio_Tune0Scripts[Tune0ScriptOffset++];
    } else if (script_byte == Script_End) {
        hw_write(Sq0Duty, Sq_Silent);
        hw_write(Sq0Length, Sq_LengthReload);
        hw_write(Sq0Timer, 0);
        CurTune0 = 0;
        return;
    }
    u8 note_id;
    Audio_EmitSquareNote0(script_byte, &note_id);
    hw_write(Sq0Sweep, Sq_NoSweep);
}

/* bank0/tune1-and-samples.c: asm/bank0/tune1-and-samples.asm as pseudo-C.
 *
 * The driver of tune channel 1, the tunes on square 1 (a rupee, the flute, Link dying, Game Over ...):
 * a script of note lengths and notes; and the driver of the DMC samples (the bosses' cries, Link hurt,
 * the low door ...), each timed for $A0 frames, some of them looping.
 */
#include "../zelda.h"

#define Tune1_SilenceSong       0x80    /* Tune1Request: stop the song first, then play tune $80 */
#define Tune1_GameOver          0x40    /* starts again when its script ends */
#define Tune1_Shaped            0x90    /* the flute ($10) and Link dying ($80): envelope and vibrato */
#define Script_End              0x00
#define Script_LengthBit        0x80    /* a note length in frames (low 7 bits); its note follows */
#define Sq_Silent               0x90    /* duty byte: constant volume 0 */
#define Sq_LengthReload         0x18
#define Sq_NoSweep              0x7F
#define Tune1PlainDuty          0x86
#define EnvelopeStart           0x1F    /* Audio_Tune1EnvelopeDuties is read from its end */

#define Sample_ResetBit         0x80    /* a sample that starts the DMC level at $7F, kept as bits $F0 */
#define Sample_LoopingBits      0x70    /* samples that start again when their time is up */
#define Sample_KeptBits         0xF0    /* remembered in BackgroundSample */
#define SampleFrames            0xA0
#define DmcLevel_Low            0x00
#define DmcLevel_Mid            0x7F
#define ApuStatus_ToneAndNoise  0x0F    /* the DMC off */
#define ApuStatus_All           0x1F    /* ... and on again: the sample starts */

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
 * Audio_DriveTune1  bank 0 $9AD5                                                   asm:Audio_DriveTune1
 * Starts a requested tune on square channel 1 or advances the current one by one frame.
 *
 * The lowest bit set in the request picks the tune. While CurTune1 is not 0 the song keeps its time and
 * leaves square 1 alone (Song_PlaySq1Note). Hands back X: 0 after a tune's end, the vibrato's period
 * for a shaped tune, else X as it came.
 */
u8 Audio_DriveTune1(u8 x_kept /*X*/)  /* returns X */
{
    u8 tune = Tune1Request;
    bool start = tune != 0;
    if (tune & Tune1_SilenceSong) {
        Song_Silence();
        tune = Tune1_SilenceSong;
    } else if (tune == 0 && CurTune1 == 0) {
        return x_kept;
    }

    bool new_note = false;
    while (!new_note) {
        if (start) {
            CurTune1 = tune;
            Tune1ScriptOffset = (Audio_Tune1Scripts - 1)[LowestBitNumber(tune)];
            NoteCounterTune1 = 1;
        }
        NoteCounterTune1--;
        if (NoteCounterTune1 != 0)
            break;                          /* the note goes on */

        u8 script_byte = Audio_Tune1Scripts[Tune1ScriptOffset++];
        if (script_byte & Script_LengthBit) {
            NoteLengthTune1 = script_byte & ~Script_LengthBit;
            script_byte = Audio_Tune1Scripts[Tune1ScriptOffset++];
        } else if (script_byte == Script_End) {
            if (CurTune1 == Tune1_GameOver) {
                tune = Tune1_GameOver;      /* from its start again */
                start = true;
                continue;
            }
            hw_write(Sq1Duty, Sq_Silent);
            hw_write(Sq1Length, Sq_LengthReload);
            CurTune1 = 0;
            hw_write(Sq1Timer, 0);
            return 0;
        }
        u8 note_id;
        Audio_EmitSquareNote1(script_byte, &note_id);
        hw_write(Sq1Sweep, Sq_NoSweep);
        hw_write(Sq1Duty, Tune1PlainDuty);
        NoteCounterTune1 = NoteLengthTune1;
        CustomEnvelopeOffsetTune1 = EnvelopeStart;
        new_note = true;
    }

    /* The flute and Link dying: a volume curve over the note, and vibrato until $0F frames before the
     * note's end (the counter passed is the frames left). */
    if (!(CurTune1 & Tune1_Shaped))
        return x_kept;
    u8 envelope = CustomEnvelopeOffsetTune1;
    if (envelope != 0)
        CustomEnvelopeOffsetTune1--;
    hw_write(Sq1Duty, Audio_Tune1EnvelopeDuties[envelope]);
    u8 period = Audio_VibratePitch(NoteCounterTune1, CurNoteLowPeriodSq1);
    hw_write(Sq1Timer, period);
    return period;
}

/* asm:Sample_Drive, its last part: starts the sample `sample` with the DMC level `level`. A looping or
 * resetting sample is remembered as the background sample. */
static void StartSample(u8 sample, u8 level)
{
    hw_write(DmcCounter, level);
    CurSample = sample;
    if (sample & Sample_KeptBits)
        BackgroundSample = sample & Sample_KeptBits;
    u8 number = LowestBitNumber(sample);
    hw_write(DmcFreq, (Sample_DmcRates - 1)[number]);
    hw_write(DmcAddress, (Sample_DmcAddrs - 1)[number]);
    hw_write(DmcLength, (Sample_DmcLengths - 1)[number]);
    SampleCounter = SampleFrames;
    hw_write(ApuStatus, ApuStatus_ToneAndNoise);
    hw_write(ApuStatus, ApuStatus_All);
}

/* ------------------------------------------------------------------------------------------------
 * Sample_Drive  bank 0 $9B85                                                           asm:Sample_Drive
 * Starts a requested DMC sample, times the one playing, and restarts looping or background samples.
 *
 * When a one-shot sample has ended, or none plays, the background sample starts again, and the DMC's
 * level is then written with whatever X holds: no instruction of this routine loads it on that path
 * (asm: BNE to the STX DmcCounter after both LDX), so it is what the drivers run before left there.
 */
void Sample_Drive(u8 leaked_x /*X*/)  /* clobbers X */
{
    u8 request = SampleRequest;
    if (request & Sample_ResetBit) {
        StartSample(request & Sample_KeptBits, DmcLevel_Mid);
        return;
    }
    if (request != 0) {
        StartSample(request, DmcLevel_Low);
        return;
    }

    if (CurSample != 0) {
        SampleCounter--;
        if (SampleCounter != 0)
            return;
        /* Its time is up. */
        if (CurSample & Sample_ResetBit) {
            StartSample(CurSample & Sample_KeptBits, DmcLevel_Mid);
            return;
        }
        if (CurSample & Sample_LoopingBits) {
            StartSample(CurSample & Sample_LoopingBits, DmcLevel_Low);
            return;
        }
        CurSample = 0;
        hw_write(ApuStatus, ApuStatus_ToneAndNoise);
    }
    if (BackgroundSample != 0)
        StartSample(BackgroundSample, leaked_x);
}

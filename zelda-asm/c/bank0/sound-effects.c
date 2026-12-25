/* bank0/sound-effects.c: asm/bank0/sound-effects.asm as pseudo-C.
 *
 * The noise channel's effects: sword, arrow, flame, stairs, bomb, sea. Each frame Sfx_Drive runs the
 * first match of: a request for an effect, or that effect playing, in that order of effects (the sea
 * the other way round). An effect is a count of frames and, for most, a table of notes read from its
 * end; a note is the noise volume in its high nibble and the noise period in its low one.
 *
 * In the asm the effects' entries are one piece of code that runs on from label to label; here each
 * label is a function and "falls in" marks where one runs on into the next. A note of 0 in a table would
 * run on past the branch that every real note takes: the C follows the asm there too.
 */
#include "../zelda.h"

/* EffectRequest and CurEffect, a bit each, from bit 0: sword, arrow, flame, stairs, bomb, sea. A new effect
 * puts the whole request byte in CurEffect. */
#define Effect_SilenceSamples   0x80    /* EffectRequest: not an effect, stops the sample and tune 1 */

/* Lengths in frames. */
#define SwordFrames             0x0A
#define ArrowFrames             0x05
#define FlameFrames             0x20
#define StairsFrames            0x38
#define BombFrames              0x18
#define SeaFrames               0xD0

#define StairsStepFrames        0x0C    /* a step: 6 silent frames, then 6 notes */
#define StairsStepNotes         6
#define SeaSwellEnd             0xBF    /* SeaSfxCounter: from here down the sea falls */
#define SeaQuietVolume          0x10

#define Noise_ConstantVolume    0x10    /* NoiseVolume: constant volume; with volume 0, silence */
#define Noise_Silent            0xF0
#define Noise_LengthReload      0x08
#define FlamePeriod             0x0E
#define SeaPeriod               0x03
#define Tune0_Heart             0x10    /* the tune the arrow's effect cancels */
#define ApuStatus_ToneAndNoise  0x0F    /* the DMC off */

static u8 PlayFlameSfx(u8 request);
static u8 ContinueFlameSfx(void);

/* ------------------------------------------------------------------------------------------------
 * Sample_Silence  bank 0 $9926                                                       asm:Sample_Silence
 * Stops the DMC sample (current and background) and tune channel 1.
 */
void Sample_Silence(void)
{
    hw_write(ApuStatus, ApuStatus_ToneAndNoise);
    CurSample = 0;
    CurTune1 = 0;
    UnusedSound61A = 0;
    BackgroundSample = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_StartArrow  bank 0 $993A                                                       asm:Sfx_StartArrow
 * Starts the arrow effect (5 frames). The effect entry points below share code by falling through.
 *
 * A Tune0Request of the heart's tune alone, made in the same frame, is cancelled.
 */
u8 Sfx_StartArrow(u8 x_kept /*X*/, u8 request /*Y*/)  /* returns X */
{
    CurEffect = request;
    EffectCounter = ArrowFrames;
    if ((Tune0Request & ~Tune0_Heart & 0xFF) == 0)
        Tune0Request = 0;
    return Sfx_ContinueArrow(x_kept);       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_ContinueArrow  bank 0 $994B                                                 asm:Sfx_ContinueArrow
 * Plays the next note of the arrow effect.
 */
u8 Sfx_ContinueArrow(u8 x_kept /*X*/)  /* returns X */
{
    u8 note = (Sfx_ArrowNotes - 1)[EffectCounter];
    if (note != 0)
        return Sfx_PlayNote(note);
    return Sfx_StartStairs(x_kept, EffectCounter);  /* falls in: no note of the table is 0 */
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_StartStairs  bank 0 $9952                                                     asm:Sfx_StartStairs
 * Starts the stairs effect ($38 frames). IN: Y = original EffectRequest.
 */
u8 Sfx_StartStairs(u8 x_kept /*X*/, u8 request /*Y*/)  /* returns X */
{
    CurEffect = request;
    EffectCounter = StairsFrames;
    EffectScratch = StairsStepFrames + 1;
    return Sfx_ContinueStairs(x_kept);      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_ContinueStairs  bank 0 $995D                                               asm:Sfx_ContinueStairs
 * Plays the next frame of the stairs effect; EffectScratch counts $0C..1 within one step.
 */
u8 Sfx_ContinueStairs(u8 x_kept /*X*/)  /* returns X */
{
    EffectScratch--;
    if (EffectScratch == 0)
        EffectScratch = StairsStepFrames;       /* the next step */
    u8 step_frame = EffectScratch;
    if (step_frame > StairsStepNotes) {
        Sfx_SetVolumeAndLength(Noise_ConstantVolume);   /* silence */
        return x_kept;
    }
    return Sfx_PlayNote((Sfx_StairsNotes - 1)[step_frame]);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_PlayNote  bank 0 $996E                                                           asm:Sfx_PlayNote
 * Sets the noise channel from a sound effect note. IN: A = volume (high nibble), period (low nibble).
 *
 * Hands the note back in X.
 */
u8 Sfx_PlayNote(u8 note /*A*/)  /* returns X */
{
    hw_write(NoisePeriod, note & 0x0F);
    Sfx_SetVolumeAndLength(note >> 4 | Noise_ConstantVolume);   /* falls in */
    return note;
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_SetVolumeAndLength  bank 0 $997B                                       asm:Sfx_SetVolumeAndLength
 * Writes A to NoiseVolume, reloads the noise length and counts EffectCounter down.
 */
void Sfx_SetVolumeAndLength(u8 volume_byte /*A*/)
{
    hw_write(NoiseVolume, volume_byte);
    hw_write(NoiseLength, Noise_LengthReload);
    EffectCounter--;
    Sfx_SilenceIfEnded(EffectCounter == 0);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_SilenceIfEnded  bank 0 $9985                                               asm:Sfx_SilenceIfEnded
 * Ends the current effect (mutes noise, clears CurEffect) if the Z flag is set (counter reached 0).
 */
void Sfx_SilenceIfEnded(bool ended /*Z*/)
{
    if (ended) {
        hw_write(NoiseVolume, Noise_Silent);
        CurEffect = 0;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_StartSword  bank 0 $9992                                                       asm:Sfx_StartSword
 * Starts the sword effect ($0A frames). IN: Y = original EffectRequest.
 */
u8 Sfx_StartSword(u8 x_kept /*X*/, u8 request /*Y*/)  /* returns X */
{
    CurEffect = request;
    EffectCounter = SwordFrames;
    return Sfx_ContinueSword(x_kept);       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_ContinueSword  bank 0 $9999                                                 asm:Sfx_ContinueSword
 * Plays the next note of the sword effect.
 */
u8 Sfx_ContinueSword(u8 x_kept /*X*/)  /* returns X */
{
    u8 note = (Sfx_SwordNotes - 1)[EffectCounter];
    if (note != 0)
        return Sfx_PlayNote(note);
    return Sfx_Drive(x_kept);               /* falls in: no note of the table is 0 */
}

/* asm:Sfx_Drive@ContinueBombSfx */
static u8 ContinueBombSfx(void)
{
    u8 note = (Sfx_BombNotes - 1)[EffectCounter];
    if (note != 0)
        return Sfx_PlayNote(note);
    return PlayFlameSfx(EffectCounter);     /* falls in: no note of the table is 0 */
}

/* asm:Sfx_Drive@PlayBombSfx */
static u8 PlayBombSfx(u8 request)
{
    CurEffect = request;
    EffectCounter = BombFrames;
    return ContinueBombSfx();
}

/* asm:Sfx_Drive@PlayFlameSfx */
static u8 PlayFlameSfx(u8 request)
{
    CurEffect = request;
    EffectCounter = FlameFrames;
    return ContinueFlameSfx();
}

/* asm:Sfx_Drive@ContinueFlameSfx: a volume byte for every two frames. On the last frame the index is
 * -1: the byte before the table, the last of Sfx_ArrowNotes. */
static u8 ContinueFlameSfx(void)
{
    u8 volume_index = EffectCounter >> 1;
    hw_write(NoisePeriod, FlamePeriod);
    Sfx_SetVolumeAndLength((Sfx_FlameVolumes - 1)[volume_index]);
    return FlamePeriod;
}

/* asm:Sfx_Drive@ContinueSeaSfx: the volume (in EffectScratch) rises by one a frame for the first $12
 * frames, then falls by one every 8th frame as far as the quiet volume. */
static u8 ContinueSeaSfx(void)
{
    bool swelling = SeaSfxCounter >= SeaSwellEnd;
    if (swelling)
        EffectScratch++;
    /* asm: INC / BNE: a volume byte wrapped to 0 would run on into the falling part. */
    if (!swelling || EffectScratch == 0) {
        if ((SeaSfxCounter & 7) == 7 && EffectScratch != SeaQuietVolume)
            EffectScratch--;
    }
    hw_write(NoiseVolume, EffectScratch);
    hw_write(NoisePeriod, SeaPeriod);
    hw_write(NoiseLength, Noise_LengthReload);
    SeaSfxCounter--;
    Sfx_SilenceIfEnded(SeaSfxCounter == 0);
    return SeaPeriod;
}

/* asm:Sfx_Drive@PlaySeaSfx */
static u8 PlaySeaSfx(u8 request)
{
    CurEffect = request;
    SeaSfxCounter = SeaFrames;
    EffectScratch = SeaQuietVolume;
    return ContinueSeaSfx();
}

/* The next bit of EffectRequest, shifted out of the byte itself (asm: LSR EffectRequest / BCS). */
static bool NextRequestBit(void)
{
    bool bit = EffectRequest & 1;
    EffectRequest >>= 1;
    return bit;
}

/* The next bit of the effect playing, shifted out of a copy of CurEffect (asm: LSR A / BCS). */
static bool NextPlayingBit(u8 *playing)
{
    bool bit = *playing & 1;
    *playing >>= 1;
    return bit;
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_Drive  bank 0 $99A0                                                                 asm:Sfx_Drive
 * Starts a requested noise effect or continues the one playing, for one frame.
 *
 * The request byte is used up as its bits are tested, from bit 0, each effect's request before its bit of
 * the effect playing; the sea alone continues before it starts again. Hands back X: the note or period of
 * the effect played, or X as it came when nothing wrote it.
 */
u8 Sfx_Drive(u8 x_kept /*X*/)  /* returns X */
{
    u8 request = EffectRequest;
    if (request & Effect_SilenceSamples) {
        Sample_Silence();                   /* asm: a branch to it */
        return x_kept;
    }
    u8 playing = CurEffect;
    if (NextRequestBit())           return Sfx_StartSword(x_kept, request);
    if (NextPlayingBit(&playing))   return Sfx_ContinueSword(x_kept);
    if (NextRequestBit())           return Sfx_StartArrow(x_kept, request);
    if (NextPlayingBit(&playing))   return Sfx_ContinueArrow(x_kept);
    if (NextRequestBit())           return PlayFlameSfx(request);
    if (NextPlayingBit(&playing))   return ContinueFlameSfx();
    if (NextRequestBit())           return Sfx_StartStairs(x_kept, request);
    if (NextPlayingBit(&playing))   return Sfx_ContinueStairs(x_kept);
    if (NextRequestBit())           return PlayBombSfx(request);
    if (NextPlayingBit(&playing))   return ContinueBombSfx();
    if (NextPlayingBit(&playing))   return ContinueSeaSfx();
    if (NextRequestBit())           return PlaySeaSfx(request);
    return x_kept;
}

/* bank0/drive-song.c: asm/bank0/drive-song.asm as pseudo-C.
 *
 * The song driver. A song is one phrase or a chain of phrases; a phrase is a header (note length table,
 * script address, where each track starts in the script, envelope) and a script the four tracks read:
 * square 1 from offset 0, then square 0, triangle and noise. Square 1's track leads: its $00 byte ends
 * the phrase for all four. Each frame every track counts its note down, starts the next note when the
 * count runs out, and shapes the note that plays (volume envelope, vibrato).
 *
 * In the asm this is one routine that runs on from Song_Drive to the end of the file; here each label
 * is a function and "falls in" marks where one runs on into the next.
 */
#include "../zelda.h"

/* SongRequest and CurSong. */
#define Song_Overworld          0x01
#define Song_Zelda              0x06    /* two bits: its own phrase, not one picked by its lowest bit */
#define Song_Ending             0x10
#define Song_Underworld         0x40
#define Song_Demo               0x80
#define Songs_Repeating         0xF1    /* a song with one of these bits goes on after a phrase's end */
#define Songs_WithNoise         0x91    /* overworld, ending, demo */

/* Phrase numbers: entries of Song_PhraseHeaderOffsets, from 1. A chained song has a first phrase and a
 * range it then loops through; SongPhraseIndex holds the phrase before the next one. */
#define Phrase_Zelda            0x24
#define Overworld_BeforeFirst   0x08    /* phrase 9 once, */
#define Overworld_BeforeLoop    0x09    /* then 10-15 */
#define Overworld_PastLast      0x10
#define Underworld_BeforeFirst  0x0F    /* 16-17 */
#define Underworld_PastLast     0x12
#define Ending_BeforeFirst      0x11    /* 18-20 once, */
#define Ending_BeforeLoop       0x14    /* then 21-25 */
#define Ending_PastLast         0x1A
#define Demo_BeforeFirst        0x19    /* 26-35 */
#define Demo_PastLast           0x24

/* A phrase header's bytes. */
#define Header_NoteLengthBase   0
#define Header_ScriptLo         1
#define Header_ScriptHi         2
#define Header_TrgOffset        3
#define Header_Sq0Offset        4
#define Header_NoiseOffset      5
#define Header_Envelope         6
#define Header_TrgSustain       7

/* Script bytes. */
#define Script_End              0x00    /* square 1: the phrase ends; noise: back to its first note */
#define Script_LengthBit        0x80    /* a note length (its low 3 bits index the table); a note follows */
#define Trg_EndPassage          0xF0    /* triangle: the end of a repeated passage */
                                        /* triangle: $F1-$FF start a passage played (value - $F0) times */
#define Noise_SoundMask         0x30    /* a noise byte's bits 5-4 are the drum sound (asm: AND #$3E, then */
                                        /* four shifts drop bits 3-1) */

#define Sq_NoSweep              0x7F
#define Trg_LinearNote          0x1F
#define Trg_LinearSustain       0xFF
#define TrgSustain_Short        0x80    /* SongTrgSustainFlag: bit 7 set = linear counter $1F, else $FF */
#define ApuStatus_AllOff        0x00
#define ApuStatus_ToneAndNoise  0x0F

/* The next byte of a track: the script's byte at the track's offset, which moves on. */
static u8 NextScriptByte(u8 *track_offset)
{
    u8 offset = (*track_offset)++;
    return MEM[(u16)(W16((u16)(&SongScriptPtrLo - MEM)) + offset)];
}

/* ------------------------------------------------------------------------------------------------
 * Song_Drive_KeepPlaying  bank 0 $9C68                                       asm:Song_Drive_KeepPlaying
 * Jump to Song_PlayFrame (within branch range of Song_Drive).
 */
void Song_Drive_KeepPlaying(void)  /* clobbers X */
{
    Song_PlayFrame();
}

/* ------------------------------------------------------------------------------------------------
 * Song_Drive  bank 0 $9C6B                                                               asm:Song_Drive
 * Starts the song in SongRequest, or plays one frame of the current song.
 *
 * A request replaces the song that plays. The overworld, underworld, ending and demo songs are chains
 * of phrases; Zelda's song has its own phrase; any other request is one phrase, picked by its lowest
 * bit.
 */
void Song_Drive(void)  /* clobbers X */
{
    u8 song = SongRequest;
    if (song == 0) {
        if (CurSong != 0)
            Song_Drive_KeepPlaying();       /* asm: a branch to it */
        return;
    }
    CurSong = song;
    if (song & Song_Demo)
        Song_SetPrevPhraseIndex(song, Demo_BeforeFirst);
    else if (song == Song_Zelda)
        Song_PrepPhrase(Phrase_Zelda);
    else if (song == Song_Overworld)
        Song_SetPrevPhraseIndex(song, Overworld_BeforeFirst);   /* falls in */
    else if (song == Song_Underworld)
        Song_SetPrevPhraseIndex(song, Underworld_BeforeFirst);
    else if (song == Song_Ending)
        Song_SetPrevPhraseIndex(song, Ending_BeforeFirst);
    else
        Song_PlayNextPhrase(song);
}

/* ------------------------------------------------------------------------------------------------
 * Song_SetPrevPhraseIndex  bank 0 $9C9D                                     asm:Song_SetPrevPhraseIndex
 * Stores Y as the phrase index before the first phrase of a multi-phrase song (or its loop point).
 */
void Song_SetPrevPhraseIndex(u8 song /*A*/, u8 phrase_before /*Y*/)  /* clobbers X */
{
    SongPhraseIndex = phrase_before;
    Song_PlayNextPhrase(song);              /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Song_PlayNextPhrase  bank 0 $9C9F                                             asm:Song_PlayNextPhrase
 * Picks the next phrase of the song in A: advances SongPhraseIndex, wrapping to the song's loop point.
 */
void Song_PlayNextPhrase(u8 song /*A*/)  /* clobbers X */
{
    u8 past_last, before_loop;
    if (song & Song_Demo) {
        past_last = Demo_PastLast;
        before_loop = Demo_BeforeFirst;
    } else if (song == Song_Overworld) {
        past_last = Overworld_PastLast;
        before_loop = Overworld_BeforeLoop;
    } else if (song == Song_Underworld) {
        past_last = Underworld_PastLast;
        before_loop = Underworld_BeforeFirst;
    } else if (song == Song_Ending) {
        past_last = Ending_PastLast;
        before_loop = Ending_BeforeLoop;
    } else {
        /* A song of one phrase: the number, from 1, of its lowest bit (asm: INY / LSR / BCC back). */
        u8 phrase = 0;
        bool bit;
        do {
            phrase++;
            bit = song & 1;
            song >>= 1;
        } while (!bit);
        Song_PrepPhrase(phrase);            /* falls in */
        return;
    }
    SongPhraseIndex++;
    if (SongPhraseIndex != past_last)
        Song_PrepPhrase(SongPhraseIndex);
    else
        Song_SetPrevPhraseIndex(song, before_loop);     /* round to the loop's first phrase */
}

/* ------------------------------------------------------------------------------------------------
 * Song_PrepPhrase  bank 0 $9CE5                                                     asm:Song_PrepPhrase
 * Loads the phrase header for Song_PhraseHeaderOffsets entry Y (1-based) and resets all track positions and counters.
 *
 * The table's entry is the offset of the header from the table itself. Every track's next note is due
 * at once.
 */
void Song_PrepPhrase(u8 phrase /*Y*/)  /* clobbers X */
{
    const u8 *header = Song_PhraseHeaderOffsets + (Song_PhraseHeaderOffsets - 1)[phrase];
    NoteLengthTableBase = header[Header_NoteLengthBase];
    SongScriptPtrLo = header[Header_ScriptLo];
    SongScriptPtrHi = header[Header_ScriptHi];
    NoteOffsetSongTrg = header[Header_TrgOffset];
    NoteOffsetSongSq0 = header[Header_Sq0Offset];
    NoteOffsetSongNoise = header[Header_NoiseOffset];
    FirstNoteIndexSongNoise = header[Header_NoiseOffset];
    SongEnvelopeSelector = header[Header_Envelope];
    SongTrgSustainFlag = header[Header_TrgSustain];
    NoteCounterSongSq1 = 1;
    NoteCounterSongSq0 = 1;
    NoteCounterSongTrg = 1;
    NoteCounterSongNoise = 1;
    NoteOffsetSongSq1 = 0;
    Song_PlayFrame();                       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Song_PlayFrame  bank 0 $9D2C                                                       asm:Song_PlayFrame
 * Plays one frame of the current phrase, starting with the square 1 track.
 *
 * At the phrase's end a repeating song goes on with its next phrase in the same frame; any other song
 * stops.
 */
void Song_PlayFrame(void)  /* clobbers X */
{
    NoteCounterSongSq1--;
    if (NoteCounterSongSq1 != 0) {
        Song_ApplySq1Effects();             /* asm: a branch to it */
        return;
    }
    u8 script_byte = NextScriptByte(&NoteOffsetSongSq1);
    if (script_byte == Script_End) {
        u8 repeating = CurSong & Songs_Repeating;
        if (repeating != 0)
            Song_PlayAgain(repeating);
        else
            Song_Silence();                 /* falls in */
    } else if (script_byte & Script_LengthBit) {
        Song_PrepSq1Note(script_byte);
    } else {
        Song_PlaySq1Note(script_byte);
    }
}

/* ------------------------------------------------------------------------------------------------
 * Song_Silence  bank 0 $9D46                                                           asm:Song_Silence
 * Stops the song: clears CurSong and disables, then re-enables, the four tone and noise channels.
 *
 * Also run for Tune0Request $80 and a Tune1Request with bit 7. The write of 0 stops the DMC sample too.
 */
void Song_Silence(void)
{
    CurSong = 0;
    hw_write(ApuStatus, ApuStatus_AllOff);
    hw_write(ApuStatus, ApuStatus_ToneAndNoise);
}

/* ------------------------------------------------------------------------------------------------
 * Song_PlayAgain  bank 0 $9D54                                                       asm:Song_PlayAgain
 * Jump to Song_PlayNextPhrase for a song that repeats or continues.
 *
 * A holds CurSong's repeating bits, which for the songs the game plays is the song itself.
 */
void Song_PlayAgain(u8 song /*A*/)  /* clobbers X */
{
    Song_PlayNextPhrase(song);
}

/* ------------------------------------------------------------------------------------------------
 * Song_PrepSq1Note  bank 0 $9D57                                                   asm:Song_PrepSq1Note
 * Handles a square 1 length control byte: sets the note length, then reads the note that follows.
 */
void Song_PrepSq1Note(u8 control_byte /*A*/)  /* clobbers X */
{
    NoteLengthSongSq1 = Song_GetNoteLength(control_byte);
    Song_PlaySq1Note(NextScriptByte(&NoteOffsetSongSq1));   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Song_PlaySq1Note  bank 0 $9D65                                                   asm:Song_PlaySq1Note
 * Starts the square 1 note in A (unless tune channel 1 is playing) and reloads its note counter.
 *
 * A note gets the envelope's start, duty $82 and no sweep. A rest gets none of them: the three
 * registers hold what the note's emit routine left, envelope offset 0, duty byte 0 (X, the CurTune1
 * just tested) and, as the sweep byte, the rest's note id (Y).
 */
void Song_PlaySq1Note(u8 note_id /*A*/)  /* clobbers X */
{
    if (CurTune1 == 0) {
        u8 duty_byte = 0, sweep_byte;
        u8 envelope = Audio_EmitSquareNote1(note_id, &sweep_byte);
        if (envelope != 0)
            envelope = Song_PrepareEnvelope(&duty_byte, &sweep_byte);
        CustomEnvelopeOffsetSongSq1 = envelope;
        Audio_SetSq1DutyAndSweep(duty_byte, sweep_byte);
        SongVibrationCounterSq1 = 0;
    }
    NoteCounterSongSq1 = NoteLengthSongSq1;
    Song_ApplySq1Effects();                 /* falls in */
}

/* asm:Song_ApplySq1Effects@HandleSq0: the square 0 track, absent when its offset is 0. As square 1's,
 * but its notes come from their own place in the script and tune channel 0 silences it. */
static void HandleSq0(void)
{
    if (NoteOffsetSongSq0 == 0)
        return;
    NoteCounterSongSq0--;
    if (NoteCounterSongSq0 == 0) {
        u8 script_byte = NextScriptByte(&NoteOffsetSongSq0);
        if (script_byte & Script_LengthBit) {
            NoteLengthSongSq0 = Song_GetNoteLength(script_byte);
            script_byte = NextScriptByte(&NoteOffsetSongSq0);
        }
        if (CurTune0 == 0) {
            u8 duty_byte = 0, sweep_byte;
            u8 envelope = Audio_EmitSquareNote0(script_byte, &sweep_byte);
            if (envelope != 0)
                envelope = Song_PrepareEnvelope(&duty_byte, &sweep_byte);
            CustomEnvelopeOffsetSongSq0 = envelope;
            Audio_SetSq0DutyAndSweep(duty_byte, sweep_byte);
            SongVibrationCounterSq0 = 0;
        }
        NoteCounterSongSq0 = NoteLengthSongSq0;
    }

    /* asm:Song_ApplySq1Effects@ApplySq0Effects */
    if (CurTune0 != 0)
        return;
    SongVibrationCounterSq0++;
    u8 envelope = CustomEnvelopeOffsetSongSq0;
    if (envelope != 0)
        CustomEnvelopeOffsetSongSq0--;
    hw_write(Sq0Duty, Song_ShapeVolume(envelope));
    if (CurSong & Song_Demo)
        hw_write(Sq0Timer, Audio_VibratePitch(SongVibrationCounterSq0, CurNoteLowPeriodSq0));
    hw_write(Sq0Sweep, Sq_NoSweep);
}

/* asm:Song_ApplySq1Effects@HandleTrg: the triangle track. Its script has, besides lengths and notes,
 * passages played several times, and a $00 byte that writes 0 to the linear counter (the triangle
 * stops) without a new note: the note counter is then left at 0. */
static void HandleTrg(void)
{
    if (NoteOffsetSongTrg == 0)
        return;                             /* no phrase header has it */
    NoteCounterSongTrg--;
    if (NoteCounterSongTrg == 0) {
        u8 script_byte;
        for (;;) {
            script_byte = NextScriptByte(&NoteOffsetSongTrg);
            if (script_byte == 0) {
                hw_write(TrgLinear, 0);
                return;
            }
            if (!(script_byte & Script_LengthBit))
                break;                      /* a note */
            if (script_byte == Trg_EndPassage) {
                SongRepetitionsTrg--;
                if (SongRepetitionsTrg != 0)
                    NoteOffsetSongTrg = SongRepeatStartOffset;
            } else if (script_byte > Trg_EndPassage) {
                SongRepetitionsTrg = script_byte - Trg_EndPassage;
                SongRepeatStartOffset = NoteOffsetSongTrg;
            } else {
                NoteLengthSongTrg = Song_GetNoteLength(script_byte);
                hw_write(TrgLinear, Trg_LinearNote);
                script_byte = NextScriptByte(&NoteOffsetSongTrg);
                if (script_byte == 0) {
                    hw_write(TrgLinear, 0);
                    return;
                }
                break;                      /* the note after the length */
            }
        }
        Audio_EmitTriangleNote(script_byte);
        SongVibrationCounterTrg = 0;
        NoteCounterSongTrg = NoteLengthSongTrg;
    }

    /* asm:Song_ApplySq1Effects@ApplyTrgEffects: the triangle always has vibrato. */
    SongVibrationCounterTrg++;
    hw_write(TrgTimer, Audio_VibratePitch(SongVibrationCounterTrg, CurNoteLowPeriodTrg));
    hw_write(TrgLinear, (SongTrgSustainFlag & TrgSustain_Short) ? Trg_LinearNote : Trg_LinearSustain);
}

/* asm:Song_ApplySq1Effects@HandleNoise: the noise track, for three songs only. One byte is a drum sound
 * and its length; at its own $00 byte the track starts again from its first note. */
static void HandleNoise(void)
{
    if (!(CurSong & Songs_WithNoise))
        return;
    NoteCounterSongNoise--;
    if (NoteCounterSongNoise != 0)
        return;
    u8 script_byte;
    for (;;) {
        script_byte = NextScriptByte(&NoteOffsetSongNoise);
        if (script_byte != Script_End)
            break;
        NoteOffsetSongNoise = FirstNoteIndexSongNoise;
        if (FirstNoteIndexSongNoise == 0) {
            /* asm: BNE back on the offset just loaded: a first offset of 0 would run on with that 0
             * as the track's byte. No phrase header has it. */
            script_byte = 0;
            break;
        }
    }
    u8 original_byte;
    NoteCounterSongNoise = Song_GetNoiseNoteLength(script_byte, &original_byte);
    u8 sound = (original_byte & Noise_SoundMask) >> 4;
    hw_write(NoiseVolume, Song_NoiseVolumes[sound]);
    hw_write(NoisePeriod, Song_NoisePeriods[sound]);
    hw_write(NoiseLength, Song_NoiseLengths[sound]);
}

/* ------------------------------------------------------------------------------------------------
 * Song_ApplySq1Effects  bank 0 $9D83                                           asm:Song_ApplySq1Effects
 * Per-frame volume envelope and vibrato for square 1; then the square 0, triangle and noise tracks.
 *
 * Only the demo song has vibrato on the squares; the counter passed is the frames since the note began,
 * so it starts $10 frames into a note.
 */
void Song_ApplySq1Effects(void)  /* clobbers X */
{
    if (CurTune1 == 0) {
        SongVibrationCounterSq1++;
        u8 envelope = CustomEnvelopeOffsetSongSq1;
        if (envelope != 0)
            CustomEnvelopeOffsetSongSq1--;
        hw_write(Sq1Duty, Song_ShapeVolume(envelope));
        hw_write(Sq1Sweep, Sq_NoSweep);
        if (CurSong & Song_Demo)
            hw_write(Sq1Timer, Audio_VibratePitch(SongVibrationCounterSq1, CurNoteLowPeriodSq1));
    }
    HandleSq0();
    HandleTrg();
    HandleNoise();
}

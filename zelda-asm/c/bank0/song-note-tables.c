/* bank0/song-note-tables.c: asm/bank0/song-note-tables.asm as pseudo-C.
 *
 * The song driver's small helpers: the length in frames of a note from the phrase's table of note
 * lengths, and the volume envelope of the song's square channels. The tables of the file (drum sounds,
 * note lengths, note periods, envelopes, effect notes) are data and are not written here.
 */
#include "../zelda.h"

#define LengthIndexMask         0x07
#define NoteEnvelopeStart       0x20    /* one past Song_EnvelopeVolumes: a note's first frame reads the */
                                        /* byte after it, the first of Sfx_SwordNotes */
#define SongNoteDuty            0x82
#define Sq_NoSweep              0x7F
#define Selector_LowNibbles     0x80    /* SongEnvelopeSelector: the envelope in the table's low nibbles */
#define Sq_ConstantVolume       0x90    /* duty byte: duty $80, constant volume */

/* ------------------------------------------------------------------------------------------------
 * Song_GetNoiseNoteLength  bank 0 $9EE0                                     asm:Song_GetNoiseNoteLength
 * Gets the length in frames of a noise track byte, then falls into Song_GetNoteLength.
 *
 * The byte's bits 0, 7 and 6 are the length index (asm: rotated round to bits 2, 1, 0); its bits 5 and 4
 * are the drum sound, which the caller takes from the byte handed back.
 */
u8 Song_GetNoiseNoteLength(u8 noise_track_byte /*A*/, u8 *original_byte /*X*/)
{
    *original_byte = noise_track_byte;
    u8 length_index = (noise_track_byte & 0x01) << 2 | noise_track_byte >> 6;
    return Song_GetNoteLength(length_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Song_GetNoteLength  bank 0 $9EE6                                               asm:Song_GetNoteLength
 * Gets the note length in frames for a length control byte, from the phrase's note length table.
 *
 * The five tables of 8 lengths lie one after another; NoteLengthTableBase is the phrase's offset from
 * the first.
 */
u8 Song_GetNoteLength(u8 control_byte /*A*/)
{
    u8 entry = (control_byte & LengthIndexMask) + NoteLengthTableBase;
    return Song_NoteLengths0[entry];
}

/* ------------------------------------------------------------------------------------------------
 * Unused_GetSongNoteLengthWithAbsIndex  bank 0 $9EF1           asm:Unused_GetSongNoteLengthWithAbsIndex
 * Unreferenced routine: note length for the low 3 bits of A from Song_NoteLengths0, ignoring the base.
 */
void Unused_GetSongNoteLengthWithAbsIndex(u8 control_byte /*A*/)
{
    /* The length is left in A; nothing calls this, so nothing takes it. */
    (void)Song_NoteLengths0[control_byte & LengthIndexMask];
}

/* ------------------------------------------------------------------------------------------------
 * Song_PrepareEnvelope  bank 0 $9F72                                           asm:Song_PrepareEnvelope
 * Loads the starting envelope offset and the duty and sweep bytes for a new song note.
 *
 * asm: LDA SongEnvelopeSelector, then LDA #$20 over it: every song gets the same three values.
 */
u8 Song_PrepareEnvelope(u8 *duty_byte /*X*/, u8 *sweep_byte /*Y*/)
{
    *duty_byte = SongNoteDuty;
    *sweep_byte = Sq_NoSweep;
    return NoteEnvelopeStart;
}

/* ------------------------------------------------------------------------------------------------
 * Song_ShapeVolume  bank 0 $9F7C                                                   asm:Song_ShapeVolume
 * Computes the duty/volume byte of a song's square channel for the current envelope offset.
 *
 * A low nibble of 0 is not taken: the asm's BNE falls through and the high nibble is used instead.
 */
u8 Song_ShapeVolume(u8 envelope_offset /*Y*/)
{
    u8 volumes = Song_EnvelopeVolumes[envelope_offset];
    u8 low = volumes & 0x0F;
    if ((SongEnvelopeSelector & Selector_LowNibbles) && low != 0)
        return low | Sq_ConstantVolume;
    return volumes >> 4 | Sq_ConstantVolume;
}

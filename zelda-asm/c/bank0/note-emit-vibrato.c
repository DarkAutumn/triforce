/* bank0/note-emit-vibrato.c: asm/bank0/note-emit-vibrato.asm as pseudo-C.
 *
 * The start of a note on a square channel or the triangle, from the table of note periods, and the
 * vibrato. A note id is an even offset into Audio_NotePeriods (two bytes a note, the high byte first);
 * a note whose period's low byte is 0 is a rest.
 */
#include "../zelda.h"

#define Length_Reload           0x08    /* ORed into the period's high byte: the length counter's index 1 */
#define VibratoStart            0x10    /* no vibrato while the counter is below it */
#define VibratoDownBit          0x04    /* of the counter: 4 frames up, 4 frames down */

/* ------------------------------------------------------------------------------------------------
 * Audio_SetSq0DutyAndSweep  bank 0 $9C03                                   asm:Audio_SetSq0DutyAndSweep
 * Writes square channel 0's duty/volume and sweep registers.
 */
void Audio_SetSq0DutyAndSweep(u8 duty_byte /*X*/, u8 sweep_byte /*Y*/)
{
    hw_write(Sq0Sweep, sweep_byte);
    hw_write(Sq0Duty, duty_byte);
}

/* ------------------------------------------------------------------------------------------------
 * Unused_EmitSquareNoteWithDutyAndSweep0  bank 0 $9C0A       asm:Unused_EmitSquareNoteWithDutyAndSweep0
 * Unreferenced entry: sets square 0 duty (X) and sweep (Y), then falls into Audio_EmitSquareNote0.
 */
void Unused_EmitSquareNoteWithDutyAndSweep0(u8 note_id /*A*/, u8 duty_byte /*X*/, u8 sweep_byte /*Y*/)
{
    Audio_SetSq0DutyAndSweep(duty_byte, sweep_byte);
    u8 note_id_out;
    Audio_EmitSquareNote0(note_id, &note_id_out);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Audio_EmitSquareNote0  bank 0 $9C0D                                         asm:Audio_EmitSquareNote0
 * Starts a note on square channel 0 from its period table entry; does nothing for a rest.
 *
 * Returns 0 for a rest, else the byte written to the length register. The period's low byte is kept
 * for the vibrato.
 */
u8 Audio_EmitSquareNote0(u8 note_id /*A*/, u8 *note_id_out /*Y*/)
{
    *note_id_out = note_id;
    u8 period_lo = Audio_NotePeriods[note_id + 1];
    if (period_lo == 0)
        return 0;
    CurNoteLowPeriodSq0 = period_lo;
    hw_write(Sq0Timer, period_lo);
    u8 length_byte = Audio_NotePeriods[note_id] | Length_Reload;
    hw_write(Sq0Length, length_byte);
    return length_byte;                     /* asm: Audio_EmitNote_Return follows */
}

/* ------------------------------------------------------------------------------------------------
 * Audio_EmitNote_Return  bank 0 $9C20                                         asm:Audio_EmitNote_Return
 * Shared return of the three note emit routines (taken for a rest).
 */
void Audio_EmitNote_Return(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Audio_SetSq1DutyAndSweep  bank 0 $9C21                                   asm:Audio_SetSq1DutyAndSweep
 * Writes square channel 1's duty/volume and sweep registers.
 */
void Audio_SetSq1DutyAndSweep(u8 duty_byte /*X*/, u8 sweep_byte /*Y*/)
{
    hw_write(Sq1Duty, duty_byte);
    hw_write(Sq1Sweep, sweep_byte);
}

/* ------------------------------------------------------------------------------------------------
 * Unused_EmitSquareNoteWithDutyAndSweep1  bank 0 $9C28       asm:Unused_EmitSquareNoteWithDutyAndSweep1
 * Unreferenced entry: sets square 1 duty (X) and sweep (Y), then falls into Audio_EmitSquareNote1.
 */
void Unused_EmitSquareNoteWithDutyAndSweep1(u8 note_id /*A*/, u8 duty_byte /*X*/, u8 sweep_byte /*Y*/)
{
    Audio_SetSq1DutyAndSweep(duty_byte, sweep_byte);
    u8 note_id_out;
    Audio_EmitSquareNote1(note_id, &note_id_out);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Audio_EmitSquareNote1  bank 0 $9C2B                                         asm:Audio_EmitSquareNote1
 * Starts a note on square channel 1 from its period table entry; does nothing for a rest.
 *
 * Returns 0 for a rest, else the byte written to the length register.
 */
u8 Audio_EmitSquareNote1(u8 note_id /*A*/, u8 *note_id_out /*Y*/)
{
    *note_id_out = note_id;
    u8 period_lo = Audio_NotePeriods[note_id + 1];
    if (period_lo == 0)
        return 0;                           /* inlined here: asm:Audio_EmitNote_Return */
    CurNoteLowPeriodSq1 = period_lo;
    hw_write(Sq1Timer, period_lo);
    u8 length_byte = Audio_NotePeriods[note_id] | Length_Reload;
    hw_write(Sq1Length, length_byte);
    return length_byte;
}

/* ------------------------------------------------------------------------------------------------
 * Audio_EmitTriangleNote  bank 0 $9C3F                                       asm:Audio_EmitTriangleNote
 * Starts a note on the triangle channel from its period table entry; does nothing for a rest.
 */
void Audio_EmitTriangleNote(u8 note_id /*A*/)
{
    u8 period_lo = Audio_NotePeriods[note_id + 1];
    if (period_lo == 0)
        return;                             /* inlined here: asm:Audio_EmitNote_Return */
    CurNoteLowPeriodTrg = period_lo;
    hw_write(TrgTimer, period_lo);
    hw_write(TrgLength, Audio_NotePeriods[note_id] | Length_Reload);
}

/* ------------------------------------------------------------------------------------------------
 * Audio_VibratePitch  bank 0 $9C54                                               asm:Audio_VibratePitch
 * Moves a period low byte up or down by 1 for vibrato, by the note's frame counter.
 *
 * Only the low byte moves. A period of $FF plus 1 would be 0: the asm then runs on into the other
 * branch and takes 1 away instead.
 */
u8 Audio_VibratePitch(u8 counter /*A*/, u8 period_low_byte /*X*/)  /* returns X */
{
    if (counter < VibratoStart)
        return period_low_byte;
    if (!(counter & VibratoDownBit)) {
        u8 up = period_low_byte + 1;
        if (up != 0)
            return up;
    }
    return period_low_byte - 1;
}

/* zelda.h: every routine and table of the tree, with its asm label, bank and address and the summary of its
 * header. Read c/README.md first: it explains each convention with a small before/after example.
 *
 * Generated from the ROM; do not edit (names: c/names.tsv). Which registers and flags a routine takes and
 * hands back is computed, not read from its header: an input is read before it is written on some path from
 * the entry, an output is written and then read by some caller after the call. Parameters are named for
 * what they mean; a comment after each names the register or flag that carries it (A, X, Y; C, Z, N, V). A
 * pointer parameter is a register or flag the routine hands back. The return value is A for u8 and the
 * carry flag for bool, unless the line ends with "returns <register or flag>" (!Z: zero clear). X comes
 * back unchanged unless the routine hands it back or the line says "clobbers X".
 * A table is a #define of its first byte in MEM (banked ROM as currently selected).
 */
#ifndef ZELDA_H
#define ZELDA_H

#include <stdbool.h>
#include "ram.h"
#include "objects.h"
#include "directions.h"
#include "modes.h"
#include "input.h"
#include "ppu.h"
#include "doors.h"

/* An argument the callee only hands back unchanged and this caller never reads afterwards: any value is right
 * (the proof compares such an argument only where the caller reads it). */
#define Unused 0

/* Zero page $00-$0F: scratch bytes and parameters, named only by their address in the source ([0F]).
 * A file names the ones it uses: #define MovingDir Tmp[0x0F]. */
#define Tmp (&MEM[0x0000])

/* The 16-bit value at MEM[lo] (low byte) and MEM[lo + 1] (high byte), as ADC/SBC pairs and ($00),Y see it. */
static inline u16 W16(u16 lo) { return (u16)(MEM[lo] | (MEM[(u16)(lo + 1)] << 8)); }
static inline void SetW16(u16 lo, u16 value) { MEM[lo] = (u8)value; MEM[(u16)(lo + 1)] = (u8)(value >> 8); }

/* asm:Util_TableJump, the jump through the table of 2-byte addresses that follows its JSR, as a switch:
 * `switch (TableJump(index, Some_JumpTable))`. It leaves [00:01] = the address it pops (the JSR's last byte, the
 * table's address - 1) and [02:03] = the entry it jumps to, and those writes happen here, in order with the
 * caller's own; returns index. */
static inline u8 TableJump(u8 index, const u8 *table)
{
    u16 at = (u16)(table - MEM);
    SetW16(0x00, (u16)(at - 1));
    SetW16(0x02, W16((u16)(at + 2 * index)));
    return index;
}

/* Hardware registers (the enum HwReg at the end of ram.h). Each call is one bus access, in program order. */
u8   hw_read(u16 reg);
void hw_write(u16 reg, u8 value);

/* ---- bank0/song-data ---- */

#define Song_PhraseHeaderOffsets (&MEM[0x8D60])  /* asm:Song_PhraseHeaderOffsets  bank 0 $8D60; TABLE: offset of a phrase header from Song_PhraseHeaderOffsets; index = song number or phrase index, minus 1. */
#define Song_DemoPhraseHeaders (&MEM[0x8D84])  /* asm:Song_DemoPhraseHeaders  bank 0 $8D84; TABLE: phrase headers of the demo (title and story) song $80; index = phrase 0-7 * 8; 8 bytes each. */
#define Song_ItemTakenPhraseHeader (&MEM[0x8DC7])  /* asm:Song_ItemTakenPhraseHeader  bank 0 $8DC7; DATA: phrase header of the item-taken song $08 (7 bytes; byte 7 is the next header's first byte). */
#define Song_EndLevelPhraseHeader (&MEM[0x8DCE])  /* asm:Song_EndLevelPhraseHeader  bank 0 $8DCE; DATA: phrase header of the end-level song $04 (7 bytes; byte 7 is the next header's first byte). */
#define Song_OverworldPhraseHeaders (&MEM[0x8DD5])  /* asm:Song_OverworldPhraseHeaders  bank 0 $8DD5; TABLE: phrase headers of the overworld song $01; index = phrase 0-4 * 8; 8 bytes each. */
#define Song_UnderworldPhraseHeaders (&MEM[0x8DFD])  /* asm:Song_UnderworldPhraseHeaders  bank 0 $8DFD; TABLE: phrase headers of the underworld song $40; index = phrase 0-1 * 8; 8 bytes each. */
#define Song_LastLevelPhraseHeader (&MEM[0x8E0D])  /* asm:Song_LastLevelPhraseHeader  bank 0 $8E0D; DATA: phrase header of the last-level song $20 (one phrase, repeated). */
#define Song_GanonPhraseHeader (&MEM[0x8E15])  /* asm:Song_GanonPhraseHeader  bank 0 $8E15; DATA: phrase header of the Ganon song $02 (one phrase, played once). */
#define Song_EndingPhraseHeaders (&MEM[0x8E1D])  /* asm:Song_EndingPhraseHeaders  bank 0 $8E1D; TABLE: phrase headers of the ending song $10; index = phrase 0-6 * 8; 8 bytes each. */
#define Song_ZeldaPhraseHeader (&MEM[0x8E55])  /* asm:Song_ZeldaPhraseHeader  bank 0 $8E55; DATA: phrase header of Zelda's song $06 (one phrase, played once). */
#define Song_ItemTakenScript (&MEM[0x8E5D])  /* asm:Song_ItemTakenScript  bank 0 $8E5D; DATA: song script of the item-taken song (19 bytes). */
#define Song_OverworldScript (&MEM[0x8E70])  /* asm:Song_OverworldScript  bank 0 $8E70; DATA: song script shared by the overworld phrases (621 bytes). */
#define Song_UnderworldScript (&MEM[0x90DD])  /* asm:Song_UnderworldScript  bank 0 $90DD; DATA: song script shared by the underworld phrases (199 bytes). */
#define Song_EndLevelScript (&MEM[0x91A4])  /* asm:Song_EndLevelScript  bank 0 $91A4; DATA: song script of the end-level song (89 bytes). */
#define Song_LastLevelScript (&MEM[0x91FD])  /* asm:Song_LastLevelScript  bank 0 $91FD; DATA: song script of the last-level song (207 bytes). */
#define Song_GanonScript (&MEM[0x92CC])  /* asm:Song_GanonScript  bank 0 $92CC; DATA: song script of the Ganon song (43 bytes). */
#define Song_EndingScript (&MEM[0x92F7])  /* asm:Song_EndingScript  bank 0 $92F7; DATA: song script shared by the ending phrases (404 bytes). */
#define Song_DemoScript (&MEM[0x948B])  /* asm:Song_DemoScript  bank 0 $948B; DATA: song script shared by the demo phrases (825 bytes). */
#define Song_ZeldaScript (&MEM[0x97C4])  /* asm:Song_ZeldaScript  bank 0 $97C4; DATA: song script of Zelda's song (97 bytes). */

/* ---- bank0/drive-audio-tune0 ---- */
/* asm:Audio_Drive  bank 0 $9825. Runs the sound driver for one frame: all channel drivers, then clears the
 * sound requests. */
void Audio_Drive(u8 leaked_x /*X*/);  /* clobbers X */
/* asm:Audio_DriveTune0_SilenceSong  bank 0 $98C9. Jump to Song_Silence for tune 0 request $80 (within branch
 * range of Audio_DriveTune0). */
void Audio_DriveTune0_SilenceSong(void);
/* asm:Audio_DriveTune0  bank 0 $98CC. Starts a requested tune on square channel 0 or plays the next script
 * byte of the current one. */
void Audio_DriveTune0(void);  /* clobbers X */

#define Audio_Tune0Scripts (&MEM[0x985B])  /* asm:Audio_Tune0Scripts  bank 0 $985B; TABLE: tune channel 0 scripts. Bytes 0-6 = script offset (from Audio_Tune0Scripts) of tune bit 0-6; the */

/* ---- bank0/sound-effects ---- */
/* asm:Sample_Silence  bank 0 $9926. Stops the DMC sample (current and background) and tune channel 1. */
void Sample_Silence(void);
/* asm:Sfx_StartArrow  bank 0 $993A. Starts the arrow effect (5 frames). The effect entry points below share
 * code by falling through. */
u8   Sfx_StartArrow(u8 x_kept /*X*/, u8 request /*Y*/);  /* returns X */
/* asm:Sfx_ContinueArrow  bank 0 $994B. Plays the next note of the arrow effect. */
u8   Sfx_ContinueArrow(u8 x_kept /*X*/);  /* returns X */
/* asm:Sfx_StartStairs  bank 0 $9952. Starts the stairs effect ($38 frames). IN: Y = original EffectRequest. */
u8   Sfx_StartStairs(u8 x_kept /*X*/, u8 request /*Y*/);  /* returns X */
/* asm:Sfx_ContinueStairs  bank 0 $995D. Plays the next frame of the stairs effect; EffectScratch counts
 * $0C..1 within one step. */
u8   Sfx_ContinueStairs(u8 x_kept /*X*/);  /* returns X */
/* asm:Sfx_PlayNote  bank 0 $996E. Sets the noise channel from a sound effect note. IN: A = volume (high
 * nibble), period (low nibble). */
u8   Sfx_PlayNote(u8 note /*A*/);  /* returns X */
/* asm:Sfx_SetVolumeAndLength  bank 0 $997B. Writes A to NoiseVolume, reloads the noise length and counts
 * EffectCounter down. */
void Sfx_SetVolumeAndLength(u8 volume_byte /*A*/);
/* asm:Sfx_SilenceIfEnded  bank 0 $9985. Ends the current effect (mutes noise, clears CurEffect) if the Z
 * flag is set (counter reached 0). */
void Sfx_SilenceIfEnded(bool ended /*Z*/);
/* asm:Sfx_StartSword  bank 0 $9992. Starts the sword effect ($0A frames). IN: Y = original EffectRequest. */
u8   Sfx_StartSword(u8 x_kept /*X*/, u8 request /*Y*/);  /* returns X */
/* asm:Sfx_ContinueSword  bank 0 $9999. Plays the next note of the sword effect. */
u8   Sfx_ContinueSword(u8 x_kept /*X*/);  /* returns X */
/* asm:Sfx_Drive  bank 0 $99A0. Starts a requested noise effect or continues the one playing, for one frame. */
u8   Sfx_Drive(u8 x_kept /*X*/);  /* returns X */

#define Sfx_BombNotes (&MEM[0x9A3D])  /* asm:Sfx_BombNotes  bank 0 $9A3D; TABLE: bomb effect notes; index = EffectCounter - 1 (read from the end); volume/period nibbles. */

/* ---- bank0/tune1-and-samples ---- */
/* asm:Audio_DriveTune1  bank 0 $9AD5. Starts a requested tune on square channel 1 or advances the current
 * one by one frame. */
u8   Audio_DriveTune1(u8 x_kept /*X*/);  /* returns X */
/* asm:Sample_Drive  bank 0 $9B85. Starts a requested DMC sample, times the one playing, and restarts looping
 * or background samples. */
void Sample_Drive(u8 leaked_x /*X*/);  /* clobbers X */

#define Audio_Tune1Scripts (&MEM[0x9A55])  /* asm:Audio_Tune1Scripts  bank 0 $9A55; TABLE: tune channel 1 scripts. Bytes 0-7 = script offset (from Audio_Tune1Scripts) of tune bit 0-7; the */
#define Audio_Tune1EnvelopeDuties (&MEM[0x9B65])  /* asm:Audio_Tune1EnvelopeDuties  bank 0 $9B65; TABLE: Sq1Duty values (duty $80, constant volume 5-$F) for tunes $10 and $80; index = */
#define Sample_DmcAddrs (&MEM[0x9BEE])  /* asm:Sample_DmcAddrs  bank 0 $9BEE; TABLE: DMC sample address register values; index = sample bit number 0-6. */
#define Sample_DmcLengths (&MEM[0x9BF5])  /* asm:Sample_DmcLengths  bank 0 $9BF5; TABLE: DMC sample length register values; index = sample bit number 0-6; bytes = value * $10 + 1. */
#define Sample_DmcRates (&MEM[0x9BFC])  /* asm:Sample_DmcRates  bank 0 $9BFC; TABLE: DMC rate register values (rate index, no loop, no IRQ); index = sample bit number 0-6. */

/* ---- bank0/note-emit-vibrato ---- */
/* asm:Audio_SetSq0DutyAndSweep  bank 0 $9C03. Writes square channel 0's duty/volume and sweep registers. */
void Audio_SetSq0DutyAndSweep(u8 duty_byte /*X*/, u8 sweep_byte /*Y*/);
/* asm:Unused_EmitSquareNoteWithDutyAndSweep0  bank 0 $9C0A. Unreferenced entry: sets square 0 duty (X) and
 * sweep (Y), then falls into Audio_EmitSquareNote0. */
void Unused_EmitSquareNoteWithDutyAndSweep0(u8 note_id /*A*/, u8 duty_byte /*X*/, u8 sweep_byte /*Y*/);
/* asm:Audio_EmitSquareNote0  bank 0 $9C0D. Starts a note on square channel 0 from its period table entry;
 * does nothing for a rest. */
u8   Audio_EmitSquareNote0(u8 note_id /*A*/, u8 *note_id_out /*Y*/);
/* asm:Audio_EmitNote_Return  bank 0 $9C20. Shared return of the three note emit routines (taken for a rest). */
void Audio_EmitNote_Return(void);
/* asm:Audio_SetSq1DutyAndSweep  bank 0 $9C21. Writes square channel 1's duty/volume and sweep registers. */
void Audio_SetSq1DutyAndSweep(u8 duty_byte /*X*/, u8 sweep_byte /*Y*/);
/* asm:Unused_EmitSquareNoteWithDutyAndSweep1  bank 0 $9C28. Unreferenced entry: sets square 1 duty (X) and
 * sweep (Y), then falls into Audio_EmitSquareNote1. */
void Unused_EmitSquareNoteWithDutyAndSweep1(u8 note_id /*A*/, u8 duty_byte /*X*/, u8 sweep_byte /*Y*/);
/* asm:Audio_EmitSquareNote1  bank 0 $9C2B. Starts a note on square channel 1 from its period table entry;
 * does nothing for a rest. */
u8   Audio_EmitSquareNote1(u8 note_id /*A*/, u8 *note_id_out /*Y*/);
/* asm:Audio_EmitTriangleNote  bank 0 $9C3F. Starts a note on the triangle channel from its period table
 * entry; does nothing for a rest. */
void Audio_EmitTriangleNote(u8 note_id /*A*/);
/* asm:Audio_VibratePitch  bank 0 $9C54. Moves a period low byte up or down by 1 for vibrato, by the note's
 * frame counter. */
u8   Audio_VibratePitch(u8 counter /*A*/, u8 period_low_byte /*X*/);  /* returns X */

/* ---- bank0/drive-song ---- */
/* asm:Song_Drive_KeepPlaying  bank 0 $9C68. Jump to Song_PlayFrame (within branch range of Song_Drive). */
void Song_Drive_KeepPlaying(void);  /* clobbers X */
/* asm:Song_Drive  bank 0 $9C6B. Starts the song in SongRequest, or plays one frame of the current song. */
void Song_Drive(void);  /* clobbers X */
/* asm:Song_SetPrevPhraseIndex  bank 0 $9C9D. Stores Y as the phrase index before the first phrase of a
 * multi-phrase song (or its loop point). */
void Song_SetPrevPhraseIndex(u8 song /*A*/, u8 phrase_before /*Y*/);  /* clobbers X */
/* asm:Song_PlayNextPhrase  bank 0 $9C9F. Picks the next phrase of the song in A: advances SongPhraseIndex,
 * wrapping to the song's loop point. */
void Song_PlayNextPhrase(u8 song /*A*/);  /* clobbers X */
/* asm:Song_PrepPhrase  bank 0 $9CE5. Loads the phrase header for Song_PhraseHeaderOffsets entry Y (1-based)
 * and resets all track positions and counters. */
void Song_PrepPhrase(u8 phrase /*Y*/);  /* clobbers X */
/* asm:Song_PlayFrame  bank 0 $9D2C. Plays one frame of the current phrase, starting with the square 1 track. */
void Song_PlayFrame(void);  /* clobbers X */
/* asm:Song_Silence  bank 0 $9D46. Stops the song: clears CurSong and disables, then re-enables, the four
 * tone and noise channels. */
void Song_Silence(void);
/* asm:Song_PlayAgain  bank 0 $9D54. Jump to Song_PlayNextPhrase for a song that repeats or continues. */
void Song_PlayAgain(u8 song /*A*/);  /* clobbers X */
/* asm:Song_PrepSq1Note  bank 0 $9D57. Handles a square 1 length control byte: sets the note length, then
 * reads the note that follows. */
void Song_PrepSq1Note(u8 control_byte /*A*/);  /* clobbers X */
/* asm:Song_PlaySq1Note  bank 0 $9D65. Starts the square 1 note in A (unless tune channel 1 is playing) and
 * reloads its note counter. */
void Song_PlaySq1Note(u8 note_id /*A*/);  /* clobbers X */
/* asm:Song_ApplySq1Effects  bank 0 $9D83. Per-frame volume envelope and vibrato for square 1; then the
 * square 0, triangle and noise tracks. */
void Song_ApplySq1Effects(void);  /* clobbers X */

/* ---- bank0/song-note-tables ---- */
/* asm:Song_GetNoiseNoteLength  bank 0 $9EE0. Gets the length in frames of a noise track byte, then falls
 * into Song_GetNoteLength. */
u8   Song_GetNoiseNoteLength(u8 noise_track_byte /*A*/, u8 *original_byte /*X*/);
/* asm:Song_GetNoteLength  bank 0 $9EE6. Gets the note length in frames for a length control byte, from the
 * phrase's note length table. */
u8   Song_GetNoteLength(u8 control_byte /*A*/);
/* asm:Unused_GetSongNoteLengthWithAbsIndex  bank 0 $9EF1. Unreferenced routine: note length for the low 3
 * bits of A from Song_NoteLengths0, ignoring the base. */
void Unused_GetSongNoteLengthWithAbsIndex(u8 control_byte /*A*/);
/* asm:Song_PrepareEnvelope  bank 0 $9F72. Loads the starting envelope offset and the duty and sweep bytes
 * for a new song note. */
u8   Song_PrepareEnvelope(u8 *duty_byte /*X*/, u8 *sweep_byte /*Y*/);
/* asm:Song_ShapeVolume  bank 0 $9F7C. Computes the duty/volume byte of a song's square channel for the
 * current envelope offset. */
u8   Song_ShapeVolume(u8 envelope_offset /*Y*/);

#define Song_NoiseVolumes (&MEM[0x9ED4])  /* asm:Song_NoiseVolumes  bank 0 $9ED4; TABLE: noise volume register value of a song drum sound; index = sound 0-3 (0 = silent). */
#define Song_NoisePeriods (&MEM[0x9ED8])  /* asm:Song_NoisePeriods  bank 0 $9ED8; TABLE: noise period register value of a song drum sound; index = sound 0-3. */
#define Song_NoiseLengths (&MEM[0x9EDC])  /* asm:Song_NoiseLengths  bank 0 $9EDC; TABLE: noise length register value of a song drum sound; index = sound 0-3. */
#define Sfx_StairsNotes (&MEM[0x9EF9])  /* asm:Sfx_StairsNotes  bank 0 $9EF9; TABLE: stairs effect notes; index = step counter EffectScratch - 1 (1-6); volume/period nibbles. */
#define Audio_NotePeriods (&MEM[0x9F00])  /* asm:Audio_NotePeriods  bank 0 $9F00; TABLE: note periods (APU timer values); index = note id (even); high byte first; 0 = rest. */
#define Song_EnvelopeVolumes (&MEM[0x9F92])  /* asm:Song_EnvelopeVolumes  bank 0 $9F92; TABLE: song volume envelopes; index = envelope offset (counts down from $20 to 0, then stays at 0). */
#define Sfx_SwordNotes (&MEM[0x9FB2])  /* asm:Sfx_SwordNotes  bank 0 $9FB2; TABLE: sword effect notes; index = EffectCounter - 1 (read from the end); volume/period nibbles. */
#define Sfx_ArrowNotes (&MEM[0x9FBC])  /* asm:Sfx_ArrowNotes  bank 0 $9FBC; TABLE: arrow effect notes; index = EffectCounter - 1 (read from the end); volume/period nibbles. */
#define Sfx_FlameVolumes (&MEM[0x9FC1])  /* asm:Sfx_FlameVolumes  bank 0 $9FC1; TABLE: flame effect noise volume bytes; index = EffectCounter / 2 - 1 (read from the end). */
#define Song_NoteLengths0 (&MEM[0x9FD1])  /* asm:Song_NoteLengths0  bank 0 $9FD1; TABLE: note lengths for base $00 (underworld song); index = low 3 bits of a control byte; frames. */
#define Song_NoteLengths1 (&MEM[0x9FD9])  /* asm:Song_NoteLengths1  bank 0 $9FD9; TABLE: note lengths for base $08 (ending song); index = low 3 bits of a control byte; frames. */
#define Song_NoteLengths2 (&MEM[0x9FE1])  /* asm:Song_NoteLengths2  bank 0 $9FE1; TABLE: note lengths for base $10 (overworld and single-phrase songs); index = low 3 bits; frames. */
#define Song_NoteLengths3 (&MEM[0x9FE9])  /* asm:Song_NoteLengths3  bank 0 $9FE9; TABLE: note lengths for base $18 (no phrase header uses it); index = low 3 bits; frames. */
#define Song_NoteLengths4 (&MEM[0x9FF1])  /* asm:Song_NoteLengths4  bank 0 $9FF1; TABLE: note lengths for base $20 (demo song); index = low 3 bits of a control byte; frames. */

/* ---- bank1/cave-init-person-text ---- */
/* asm:Cave_Init  bank 1 $85D0. Sets up a cave person: places it with its fires, halts Link, removes it if
 * its gift was taken. */
void Cave_Init(u8 person_index /*X*/);  /* clobbers X */
/* asm:Link_Unhalt  bank 1 $85F4. Releases Link from the halt: ObjState of slot 0 = 0. */
void Link_Unhalt(void);
/* asm:Cave_Init_SetUpTextAndWares  bank 1 $85F9. Loads the cave's text selector, wares, prices and cave
 * flags; draws the money game amounts. */
void Cave_Init_SetUpTextAndWares(void);  /* clobbers X */
/* asm:Person_SetUpWithFires  bank 1 $86A3. Places a cave or dungeon person with a standing fire on each
 * side, and halts Link. */
void Person_SetUpWithFires(u8 x /*A*/, u8 person_index /*X*/, u8 y /*Y*/);

#define Person_TextAddrs (&MEM[0x8000])  /* asm:Person_TextAddrs  bank 1 $8000; TABLE: address of each person text string in Person_Text; index = text selector (even, 2 bytes per */
#define Person_Text (&MEM[0x804C])  /* asm:Person_Text  bank 1 $804C; DATA: the text strings of all cave and dungeon persons (1366 bytes). Each byte: bits 0-5 = character */
#define Cave_PersonTextSelectors (&MEM[0x85A2])  /* asm:Cave_PersonTextSelectors  bank 1 $85A2; TABLE: text selector and two cave flags of each cave person; index = object type - $6A; */
#define Cave_MoneyGameLossAmounts (&MEM[0x85B6])  /* asm:Cave_MoneyGameLossAmounts  bank 1 $85B6; TABLE: the variable loss of the money game; index = bit 0 of Random+2; value = rupees (10, 40). */
#define Cave_MoneyGamePermutations (&MEM[0x85B8])  /* asm:Cave_MoneyGamePermutations  bank 1 $85B8; TABLE: the six orders of the three money game amounts, 3 bytes each; value = index of the amount */
#define Cave_MoneyGamePermutationEndIndexes (&MEM[0x85CA])  /* asm:Cave_MoneyGamePermutationEndIndexes  bank 1 $85CA; TABLE: offset of the last byte of each order in Cave_MoneyGamePermutations; index = order 0-5. */

/* ---- bank1/cave-person-prices ---- */
/* asm:Cave_UpdatePerson  bank 1 $86DB. Updates the cave person in object slot 1: draws it and its wares,
 * then runs its state handler. */
void Cave_UpdatePerson(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Cave_DrawPerson  bank 1 $8736. Draws the cave person at its position: unmirrored for types >= $7B,
 * mirrored for the others. */
void Cave_DrawPerson(u8 person_index /*X*/);  /* clobbers X */
/* asm:Cave_DrawWares  bank 1 $8749. Draws the cave's three wares and, when prices are shown, the rupee icon
 * left of the price row. */
void Cave_DrawWares(void);  /* clobbers X */
/* asm:Cave_State0TransferPrices  bank 1 $878B. Cave person state 0: writes the price list if the cave shows
 * prices, then goes to state 1. */
void Cave_State0TransferPrices(void);  /* clobbers X */
/* asm:Cave_WritePriceList  bank 1 $8792. Second entry: writes the price row with "X" after the rupee icon,
 * sets ObjTimer+1 = $0A and */
void Cave_WritePriceList(void);  /* clobbers X */
/* asm:Cave_WritePriceListWithChar  bank 1 $8797. Formats the three CavePrices into the price row already
 * copied to DynTileBuf. */
void Cave_WritePriceListWithChar(u8 first_char /*A*/);  /* clobbers X */
/* asm:Person_CueTransferBufAndAdvanceState  bank 1 $87F2. Requests a static PPU transfer buffer and advances
 * the person in slot 1 to its next state. */
void Person_CueTransferBufAndAdvanceState(u8 selector /*A*/);
/* asm:Person_AdvanceState  bank 1 $87F4. Advances the person in object slot 1 to its next state (ObjState+1
 * + 1). */
void Person_AdvanceState(void);
/* asm:Cave_SwapSpaceAndSign  bank 1 $87F7. If the given character is a blank, exchanges it with the prefix
 * character in [04]. */
u8   Cave_SwapSpaceAndSign(u8 tile /*A*/);  /* clobbers X */
/* asm:Cave_CopyPriceListTemplate  bank 1 $8801. Copies the 17-byte price row template to the start of
 * DynTileBuf. */
void Cave_CopyPriceListTemplate(void);

#define Cave_PriceListTemplateTransferBuf (&MEM[0x86CA])  /* asm:Cave_PriceListTemplateTransferBuf  bank 1 $86CA; DATA: transfer record template for the price row: nametable address $22C8, 13 tiles: $21 ("X", */
#define Cave_UpdatePerson_JumpTable (&MEM[0x8724])  /* asm:Cave_UpdatePerson_JumpTable  bank 1 $8724; TABLE: state handlers of a cave person; index = ObjState+1. */
#define Cave_WareXs (&MEM[0x8746])  /* asm:Cave_WareXs  bank 1 $8746; TABLE: X coordinate of each cave ware; index = ware 0-2 (left to right); value = pixels. */

/* ---- bank1/person-textbox ---- */
/* asm:Person_UpdateState_Textbox  bank 1 $8815. Person state: types the next character of the person's text;
 * at the end, next state and unhalt Link. */
void Person_UpdateState_Textbox(void);  /* clobbers X */

#define Person_TextboxCharTransferRecTemplate (&MEM[0x880D])  /* asm:Person_TextboxCharTransferRecTemplate  bank 1 $880D; DATA: transfer record template for one textbox character: nametable address $21A4 (the low byte is */
#define Person_TextboxLineAddrsLo (&MEM[0x8812])  /* asm:Person_TextboxLineAddrsLo  bank 1 $8812; TABLE: low byte of the nametable address ($21xx) where a textbox line starts; index 0 = line 2 */

/* ---- bank1/cave-shop ---- */
/* asm:Cave_State2TalkOrShopOrDoorCharge  bank 1 $887A. Cave person state 2: talk-only persons finish (door
 * repair charges 20); else Link may take a ware. */
void Cave_State2TalkOrShopOrDoorCharge(void);  /* clobbers X */
/* asm:Cave_ClearShowPricesFlag  bank 1 $892A. Clears the "show prices" cave flag ($08), which stops the
 * rupee icon being drawn. */
void Cave_ClearShowPricesFlag(void);
/* asm:Cave_State2TalkOrShopOrDoorCharge_Return  bank 1 $8932. Shared return of the state 2 handler. */
void Cave_State2TalkOrShopOrDoorCharge_Return(void);
/* asm:Cave_State4DelayThenHide  bank 1 $8933. Cave person state 4: when the person's timer runs out, removes
 * the person (ObjType+1 = 0). */
void Cave_State4DelayThenHide(void);
/* asm:Cave_State4DelayThenHide_Return  bank 1 $893A. Shared return (also used by the money game when Link
 * has fewer than 10 rupees). */
void Cave_State4DelayThenHide_Return(void);

/* ---- bank1/cave-hint-money-game ---- */
/* asm:Cave_State5HintOrMoneyGame  bank 1 $8941. Cave person state 5: answers a paid hint, pays out the money
 * game, or gives the secret rupees. */
void Cave_State5HintOrMoneyGame(void);  /* clobbers X */
/* asm:Inv_PostRupeeCredit  bank 1 $89D6. Adds A to the rupees still to be credited (InvRupeesToAdd). */
void Inv_PostRupeeCredit(u8 amount /*A*/);
/* asm:Inv_PostRupeeDebit  bank 1 $89DE. Adds A to the rupees still to be taken away (InvRupeesToSubtract). */
void Inv_PostRupeeDebit(u8 amount /*A*/);
/* asm:Cave_PrependSignToPrice  bank 1 $89E6. Writes "+" before a money game amount of 20 or 50 and "-"
 * before any other amount. */
void Cave_PrependSignToPrice(u8 amount /*A*/, u8 cell /*Y*/);  /* clobbers X */
/* asm:Cave_State8DoNothing  bank 1 $89F6. Cave person state 8: does nothing (the person stays shown); also
 * the return of the routine above. */
void Cave_State8DoNothing(void);
/* asm:Person_UpdateState_BlankPriceRow  bank 1 $89F7. Person state shared by caves and dungeon persons:
 * blanks text line 3 and the price row, next state. */
void Person_UpdateState_BlankPriceRow(void);

#define Cave_HintTextSelectorsType75 (&MEM[0x893B])  /* asm:Cave_HintTextSelectorsType75  bank 1 $893B; TABLE: text selectors of hint person type $75 after Link pays; index = ware chosen (0-2, left to */
#define Cave_HintTextSelectorsOther (&MEM[0x893E])  /* asm:Cave_HintTextSelectorsOther  bank 1 $893E; TABLE: text selectors of the other hint persons after Link pays; index = ware chosen (0-2); value = */

/* ---- bank1/underworld-person-init ---- */
/* asm:Person_InitUnderworld_Full  bank 1 $89FC. Inits a dungeon person (types $4B-$50, $52): dispatches by
 * level to pick the text selector table. */
void Person_InitUnderworld_Full(u8 obj_index /*X*/);
/* asm:Person_InitUnderworldLevels1257  bank 1 $8A23. Inits a dungeon person of levels 1, 2, 5, 7: places him
 * and sets his text by type. */
void Person_InitUnderworldLevels1257(u8 obj_index /*X*/);
/* asm:Person_InitLifeOrMoney_Full  bank 1 $8A40. Inits the life-or-money man (type $51): places him, sets
 * text $36, removes him if already paid. */
void Person_InitLifeOrMoney_Full(u8 obj_index /*X*/);
/* asm:Person_DestroyIfTaken  bank 1 $8A52. Removes the person in slot X and unhalts Link if the room's
 * item-taken flag is set. */
void Person_DestroyIfTaken(u8 obj_index /*X*/);
/* asm:Person_GoPlayCharacterSfx  bank 1 $8A5E. Branch island: jumps to Person_PlayCharacterSfx. */
void Person_GoPlayCharacterSfx(void);
/* asm:Person_InitUnderworldLevels3468  bank 1 $8A69. Inits a dungeon person of levels 3, 4, 6, 8: places him
 * and sets his text. These only talk. */
void Person_InitUnderworldLevels3468(u8 obj_index /*X*/);
/* asm:Person_InitUnderworldLevel9  bank 1 $8A84. Inits a level 9 person; type $4B opens the shutters and
 * vanishes if Link has all Triforce pieces. */
void Person_InitUnderworldLevel9(u8 obj_index /*X*/);
/* asm:Grumble_Init_Full  bank 1 $8AB4. Inits the Grumble Goriya (type $36): places it, sets text $24,
 * removes it if it was already fed. */
void Grumble_Init_Full(u8 obj_index /*X*/);
/* asm:Person_PlayCharacterSfx  bank 1 $8AD3. Requests the sound played when a person appears (Tune1Request =
 * $08). */
void Person_PlayCharacterSfx(void);

#define Person_InitUnderworld_JumpTable (&MEM[0x8A07])  /* asm:Person_InitUnderworld_JumpTable  bank 1 $8A07; TABLE: dungeon person init routines; index = CurLevel (0-9); value = routine address. */
#define Person_TextSelectorsLevels1257 (&MEM[0x8A1B])  /* asm:Person_TextSelectorsLevels1257  bank 1 $8A1B; TABLE: text selectors of dungeon persons in levels 1, 2, 5, 7; index = object type - $4B; value = */
#define Person_TextSelectorsLevels3468 (&MEM[0x8A61])  /* asm:Person_TextSelectorsLevels3468  bank 1 $8A61; TABLE: text selectors of dungeon persons in levels 3, 4, 6, 8; index = object type - $4B; value = */
#define Person_TextSelectorsLevel9 (&MEM[0x8A80])  /* asm:Person_TextSelectorsLevel9  bank 1 $8A80; TABLE: text selectors of dungeon persons in level 9; index = object type - $4B (only $4B-$4E have */

/* ---- bank1/underworld-person-update ---- */
/* asm:Person_UpdateUnderworld_Full  bank 1 $8AD9. Updates a dungeon person (types $4B-$50, $52): talk-only
 * in levels 3, 4, 6, 8, 9, else complex. */
void Person_UpdateUnderworld_Full(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Person_TalkerState0ResetText  bank 1 $8AF8. Talk-only person state 0: restarts the text at its first
 * character and goes to state 1. */
void Person_TalkerState0ResetText(void);
/* asm:Person_TalkerState2DoNothing  bank 1 $8AFF. Talk-only person state 2: does nothing (the person stays);
 * also the return of the routine above. */
void Person_TalkerState2DoNothing(void);
/* asm:Person_CheckCollisions  bank 1 $8B00. Runs weapon and Link collisions for the person; a hit enables
 * fireballs instead of killing him. */
u8   Person_CheckCollisions(u8 obj_index /*X*/);  /* returns X */
/* asm:Person_UpdateUnderworldComplex  bank 1 $8B11. Updates a dungeon person of levels 1, 2, 5, 7: draws him
 * (and type $4F's rupee), runs his state. */
void Person_UpdateUnderworldComplex(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Person_ComplexState0Begin  bank 1 $8B45. Complex person state 0: type $4F shows its "-100" price;
 * waits $0A frames before the text starts. */
void Person_ComplexState0Begin(void);
/* asm:Person_ComplexState2SellBombCapacity  bank 1 $8B57. Complex person state 2: type $4F sells 4 more bomb
 * capacity for 100 rupees at its rupee. */
void Person_ComplexState2SellBombCapacity(void);
/* asm:Person_State4DelayAndQuit  bank 1 $8B95. Person state 4 (complex persons, life-or-money): frees the
 * person's slot once ObjTimer+1 reaches 0. */
void Person_State4DelayAndQuit(void);
/* asm:Person_DrawAndCheckCollisions  bank 1 $8B9D. Checks the person's collisions (see
 * Person_CheckCollisions), then draws him mirrored. */
void Person_DrawAndCheckCollisions(u8 obj_index /*X*/);  /* clobbers X */

#define Person_UpdateUnderworldTalker_JumpTable (&MEM[0x8AF2])  /* asm:Person_UpdateUnderworldTalker_JumpTable  bank 1 $8AF2; TABLE: states of a talk-only dungeon person; index = ObjState+1; value = routine address. */
#define Person_UpdateUnderworldComplex_JumpTable (&MEM[0x8B3B])  /* asm:Person_UpdateUnderworldComplex_JumpTable  bank 1 $8B3B; TABLE: states of a dungeon person in levels 1, 2, 5, 7; index = ObjState+1; value = routine address. */

/* ---- bank1/life-or-money ---- */
/* asm:Person_UpdateLifeOrMoney_Full  bank 1 $8BA6. Updates the life-or-money man (type $51): draws him and
 * the two items, then runs his state. */
void Person_UpdateLifeOrMoney_Full(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Person_DrawLifeOrMoneyItems  bank 1 $8BCB. Draws the heart container at ($58, $98) and the rupee at
 * ($98, $98) through object slot $13. */
void Person_DrawLifeOrMoneyItems(void);  /* clobbers X */
/* asm:Person_LifeOrMoneyState0ShowCosts  bank 1 $8BE6. Life-or-money state 0: shows the costs "-1" and "-50"
 * and waits $0A frames before the text starts. */
void Person_LifeOrMoneyState0ShowCosts(void);
/* asm:Person_LifeOrMoneyState2Choose  bank 1 $8BEF. Life-or-money state 2: takes a heart container or 50
 * rupees when Link stands on one of the items. */
void Person_LifeOrMoneyState2Choose(void);  /* clobbers X */

#define Person_UpdateLifeOrMoney_JumpTable (&MEM[0x8BBD])  /* asm:Person_UpdateLifeOrMoney_JumpTable  bank 1 $8BBD; TABLE: states of the life-or-money man; index = ObjState+1; value = routine address. */
#define Person_LifeOrMoneyItemXs (&MEM[0x8BC7])  /* asm:Person_LifeOrMoneyItemXs  bank 1 $8BC7; TABLE: X of the two items offered (Y is $98); index = 0 heart container, 1 rupee; value = pixels. */
#define Person_LifeOrMoneyItemIds (&MEM[0x8BC9])  /* asm:Person_LifeOrMoneyItemIds  bank 1 $8BC9; TABLE: item ids drawn for the two choices; index = 0, 1; value = item id. */

/* ---- bank1/grumble-goriya ---- */
/* asm:Grumble_Update_Full  bank 1 $8C5A. Updates the Grumble Goriya (type $36): checks collisions, draws it,
 * then runs its state. */
void Grumble_Update_Full(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Grumble_State1WaitForFood  bank 1 $8C7C. Grumble state 1: waits until the food is out (slot $0F active
 * with bit 7), then halts Link. */
void Grumble_State1WaitForFood(void);
/* asm:Person_FlagTakenAndBlankText  bank 1 $8C8D. Marks the room's offer taken: sets the item-taken room
 * flag, starts a $40-frame timer, blanks text. */
void Person_FlagTakenAndBlankText(void);
/* asm:Grumble_State3TakeFood  bank 1 $8C99. Grumble state 3: when the timer ends, removes the food and the
 * Goriya and releases Link. */
void Grumble_State3TakeFood(void);  /* clobbers X */
/* asm:Person_InitUnderworld_Return  bank 1 $8CAD. Shared return; also the level 0 entry of the dungeon
 * person init table (does nothing). */
void Person_InitUnderworld_Return(void);

#define Grumble_Update_JumpTable (&MEM[0x8C74])  /* asm:Grumble_Update_JumpTable  bank 1 $8C74; TABLE: states of the Grumble Goriya; index = ObjState+1; value = routine address. */

/* ---- bank1/copy-code-demo-patterns ---- */
/* asm:Bank_CopyCommonCodeToRam  bank 1 $8D00. Copies the BANK_01_CODE segment (common code) from this bank
 * to RAM, where it runs. */
void Bank_CopyCommonCodeToRam(void);
/* asm:Chr_TransferDemoPatterns  bank 1 $8D47. Sends both demo pattern blocks to the PPU with video off and
 * marks them loaded. */
void Chr_TransferDemoPatterns(void);  /* clobbers X */
/* asm:Chr_TransferPatternBlock_Bank1  bank 1 $8D84. Writes one pattern block to the PPU and increments
 * PatternBlockIndex. */
void Chr_TransferPatternBlock_Bank1(u8 ppu_addr_lo /*A*/);

#define Chr_DemoPatternBlockAddrs (&MEM[0x8D3B])  /* asm:Chr_DemoPatternBlockAddrs  bank 1 $8D3B; TABLE: addresses of the demo pattern blocks; index = PatternBlockIndex (0 sprites, 1 background); */
#define Chr_DemoPatternBlockSizes (&MEM[0x8D3F])  /* asm:Chr_DemoPatternBlockSizes  bank 1 $8D3F; TABLE: sizes of the demo pattern blocks; index = PatternBlockIndex; value = bytes, high byte first. */
#define Chr_DemoPatternPpuAddrs (&MEM[0x8D43])  /* asm:Chr_DemoPatternPpuAddrs  bank 1 $8D43; TABLE: PPU destination of the demo pattern blocks; index = PatternBlockIndex; value = PPU address, */
#define Chr_DemoSpritePatterns (&MEM[0x8DB4])  /* asm:Chr_DemoSpritePatterns  bank 1 $8DB4; DATA: demo sprite patterns (CHR), $0900 bytes = 144 tiles of 16 bytes, sent to PPU $0700. */
#define Chr_DemoBackgroundPatterns (&MEM[0x96B4])  /* asm:Chr_DemoBackgroundPatterns  bank 1 $96B4; DATA: demo background patterns (CHR), $0820 bytes = 130 tiles of 16 bytes, sent to PPU $1700. */

/* ---- bank1/whirlwind ---- */
/* asm:Whirlwind_SetLinkYAndSetUp  bank 1 $A000. Moves Link to Y = A, then falls through to set up a
 * whirlwind on that Y in object slot X. */
void Whirlwind_SetLinkYAndSetUp(u8 y /*A*/, u8 obj_index /*X*/);
/* asm:Whirlwind_SetUp  bank 1 $A002. Makes object slot X a whirlwind (type $2E) at the left screen edge on
 * Link's Y. */
void Whirlwind_SetUp(u8 obj_index /*X*/);
/* asm:Whirlwind_Update_Full  bank 1 $A018. Whirlwind update: moves right 2 pixels per frame, picks Link up,
 * carries him off or drops him. */
void Whirlwind_Update_Full(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Whirlwind_Destroy  bank 1 $A08D. Frees the whirlwind's object slot and resets its per-slot fields. */
void Whirlwind_Destroy(u8 obj_index /*X*/);
/* asm:Whirlwind_Summon  bank 1 $A0A8. Flute use on the overworld: picks the next destination level and makes
 * a whirlwind. */
void Whirlwind_Summon(void);  /* clobbers X */
/* asm:Whirlwind_StepLevelIndex  bank 1 $A0F5. Steps TeleportingLevelIndex: +1 when Link faces right or up,
 * -1 when he faces left or down. */
void Whirlwind_StepLevelIndex(void);
/* asm:Whirlwind_StepLevelIndex_Return  bank 1 $A104. Shared exit of Whirlwind_Summon and
 * Whirlwind_StepLevelIndex. */
void Whirlwind_StepLevelIndex_Return(void);
/* asm:Whirlwind_Draw  bank 1 $A105. Draws the whirlwind: one image, palette row cycling every frame. */
void Whirlwind_Draw(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Whirlwind_InitDropOffAndBeginUpdate  bank 1 $A121. On starting play in a room: sets up the drop-off if
 * a whirlwind carries Link; then Mode_BeginUpdate. */
void Whirlwind_InitDropOffAndBeginUpdate(void);  /* clobbers X */

#define Whirlwind_PrevRoomIds (&MEM[0xA010])  /* asm:Whirlwind_PrevRoomIds  bank 1 $A010; TABLE: room the screen scrolls in from when the whirlwind delivers Link; index = level - 1 */
#define Whirlwind_DropOffYs (&MEM[0xA119])  /* asm:Whirlwind_DropOffYs  bank 1 $A119; TABLE: Y coordinate of Link and the whirlwind in the destination room; index = level - 1 */

/* ---- bank1/tile-block-power-triforce ---- */
/* asm:Link_CheckSlidingTileObjBlocking  bank 1 $A13E. Cancels Link's move while a sliding push block, rock
 * or gravestone is within $10 pixels of him. */
void Link_CheckSlidingTileObjBlocking(void);
/* asm:Item_UpdatePowerTriforceFanfare  bank 1 $A17C. Runs the Triforce of Power fanfare: flashes the
 * palettes, then gives the item and frees Link. */
void Item_UpdatePowerTriforceFanfare(void);  /* clobbers X */
/* asm:Item_BeginPowerTriforceFanfare  bank 1 $A1B1. Starts the Triforce of Power fanfare: halts Link for $C0
 * frames. */
void Item_BeginPowerTriforceFanfare(void);
/* asm:Unused_ReplaceGanonBrownPaletteRow_Bank1  bank 1 $A1CE. Never referenced: cues palette row 7 with
 * Ganon's brown colors (see Ganon_AppendAshesPaletteRow_Bank1). */
void Unused_ReplaceGanonBrownPaletteRow_Bank1(void);  /* clobbers X */
/* asm:Unused_ReplaceGanonBluePaletteRow_Bank1  bank 1 $A1D2. Never referenced: cues palette row 7 with
 * Ganon's blue colors (see Ganon_AppendAshesPaletteRow_Bank1). */
void Unused_ReplaceGanonBluePaletteRow_Bank1(void);  /* clobbers X */
/* asm:Ganon_AppendAshesPaletteRow_Bank1  bank 1 $A1D6. Cues a transfer of sprite palette row 7 with the
 * colors of the ashes and the Triforce of Power. */
void Ganon_AppendAshesPaletteRow_Bank1(void);  /* clobbers X */
/* asm:Unused_DrawAshes_Bank1  bank 1 $A200. Never referenced: draws the pile of ashes (frame image $0B) at
 * object slot X's position. */
void Unused_DrawAshes_Bank1(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Unused_ActivateRoomItem_Bank1  bank 1 $A208. Never referenced: makes the room item appear (state 0)
 * unless it was already taken. */
void Unused_ActivateRoomItem_Bank1(void);

#define Ganon_PaletteRow7TransferRecord_Bank1 (&MEM[0xA1BD])  /* asm:Ganon_PaletteRow7TransferRecord_Bank1  bank 1 $A1BD; DATA: PPU transfer record template for sprite palette row 7: address $3F1C, 4 bytes */
#define Ganon_ColorTriples_Bank1 (&MEM[0xA1C5])  /* asm:Ganon_ColorTriples_Bank1  bank 1 $A1C5; TABLE: 3 color triples for palette row 7; index = end offset of the triple (2, 5, 8); */

/* ---- bank1/armos-ghini-spawn ---- */
/* asm:Spawn_CheckTouchedArmosOrGravestone  bank 1 $A223. Wakes an Armos or releases a flying Ghini when Link
 * walks into an armos or gravestone square. */
u8   Spawn_CheckTouchedArmosOrGravestone(void);  /* returns X */

#define Spawn_TouchedSquareOffsetsX (&MEM[0xA21B])  /* asm:Spawn_TouchedSquareOffsetsX  bank 1 $A21B; TABLE: X offset from the X computed for Link to the touched square; index = direction index of */
#define Spawn_TouchedSquareOffsetsY (&MEM[0xA21F])  /* asm:Spawn_TouchedSquareOffsetsY  bank 1 $A21F; TABLE: Y offset from the Y computed for Link to the touched square; same index; signed pixels. */

/* ---- bank1/trap-rupee-stash ---- */
/* asm:RupeeStash_Init_Full  bank 1 $A2E2. Turns the rupee stash object (type $35) into ten rupee objects in
 * object slots $0A-$01. */
void RupeeStash_Init_Full(u8 stash_index /*X*/);  /* clobbers X */
/* asm:Obj_InitSimpleObject  bank 1 $A2FE. Gives object slot X a type and attributes and marks it as already
 * initialized. */
void Obj_InitSimpleObject(u8 obj_index /*X*/);
/* asm:Trap_Init_Full  bank 1 $A31A. Turns the trap generator (type $49 or $4A) into six or four traps of
 * type $49 at fixed spots. */
void Trap_Init_Full(u8 generator_index /*X*/);  /* clobbers X */
/* asm:Trap_Update_Full  bank 1 $A34A. Updates one blade trap: waits for Link to line up, charges to the
 * room's middle, creeps back. */
void Trap_Update_Full(u8 trap_index /*X*/);  /* clobbers X */
/* asm:Trap_DrawAndCheckCollisions  bank 1 $A3EB. Shared tail of Trap_Update_Full: tests the collision with
 * Link and draws the trap. */
void Trap_DrawAndCheckCollisions(u8 trap_index /*X*/);  /* clobbers X */
/* asm:RupeeStash_Update_Full  bank 1 $A3EE. Updates one rupee of the rupee stash: Link takes it by touching
 * it, otherwise it is drawn. */
void RupeeStash_Update_Full(u8 rupee_index /*X*/);

#define RupeeStash_RupeeXs (&MEM[0xA2CE])  /* asm:RupeeStash_RupeeXs  bank 1 $A2CE; TABLE: X of each rupee of the rupee stash; index = object slot - 1 (slots $01-$0A); value = ObjX */
#define RupeeStash_RupeeYs (&MEM[0xA2D8])  /* asm:RupeeStash_RupeeYs  bank 1 $A2D8; TABLE: Y of each rupee of the rupee stash; index = object slot - 1 (slots $01-$0A); value = ObjY */
#define Trap_StartXs (&MEM[0xA30E])  /* asm:Trap_StartXs  bank 1 $A30E; TABLE: start X of each trap; index = trap number 0-5 (object slot - 1 with the generator in slot */
#define Trap_StartYs (&MEM[0xA314])  /* asm:Trap_StartYs  bank 1 $A314; TABLE: start Y of each trap; index = trap number 0-5; value = ObjY (pixels): $5D top, $BD bottom, */
#define Trap_AllowedDirs (&MEM[0xA344])  /* asm:Trap_AllowedDirs  bank 1 $A344; TABLE: directions a trap may charge in; index = object slot - 1 (0-5); value = direction bits */

/* ---- bank1/common-code-header ---- */

#define Bank_CommonCodeBlock (&MEM[0xA500])  /* asm:Bank_CommonCodeBlock  bank 1 $A500; DATA: marker without bytes: the ROM address ($A500) where the common code block is stored. */

/* ---- bank1/status-bar-rupees ---- */
/* asm:Mode_BeginUpdate  bank 1 (RAM) $6C90. Ends a mode's init phase: resets the submode and makes the
 * mode's update routine run from now on. */
u8   Mode_BeginUpdate(void);
/* asm:Mode_BeginUpdate_Return  bank 1 (RAM) $6C96. Shared RTS: end of Mode_BeginUpdate and the early exits
 * of Inv_ChangeRupees. */
void Mode_BeginUpdate_Return(void);
/* asm:Inv_ChangeRupees  bank 1 (RAM) $6CC0. Counts pending rupees into or out of InvRupees, 1 per even
 * frame, then rewrites the status bar. */
void Inv_ChangeRupees(void);  /* clobbers X */
/* asm:StatusBar_FormatText  bank 1 (RAM) $6D00. Writes the status bar text (hearts, rupee, key and bomb
 * counts) into the dynamic transfer buffer. */
void StatusBar_FormatText(void);  /* clobbers X */
/* asm:Text_FormatDecimalCountByteInTextBuf  bank 1 (RAM) $6D50. Formats a count as three tiles ("X" and
 * digits) and writes them into the dynamic transfer buffer. */
void Text_FormatDecimalCountByteInTextBuf(u8 value /*A*/, u8 end_offset /*Y*/);  /* clobbers X */
/* asm:Text_CopyTripletToTextBuf  bank 1 (RAM) $6D55. Copies the three tiles in [01], [02], [03] into the
 * dynamic transfer buffer. */
void Text_CopyTripletToTextBuf(void);  /* clobbers X */
/* asm:Text_FormatDecimalCountByte  bank 1 (RAM) $6D64. Formats a count as three tiles: the number itself if
 * it has three digits, else "X" and digits. */
void Text_FormatDecimalCountByte(u8 value /*A*/);  /* clobbers X */
/* asm:Text_FormatCharDoublet  bank 1 (RAM) $6D75. Puts one tile in the middle position and a blank in the
 * last position of the tile triplet. */
void Text_FormatCharDoublet(u8 tile /*A*/);

#define StatusBar_TextTransferBufTemplate (&MEM[0x6C97])  /* asm:StatusBar_TextTransferBufTemplate  bank 1 (RAM) $6C97; TABLE: transfer buffer template for the status bar text, $29 bytes; index = byte offset, as in */

/* ---- bank1/modeb-cave-save-sprites ---- */
/* asm:Sample_Play  bank 1 (RAM) $6D7C. Requests a DMC sample by ORing its bit into SampleRequest. */
void Sample_Play(u8 sample_bit /*A*/);
/* asm:Sfx_Play  bank 1 (RAM) $6D80. Requests a noise-channel sound effect by ORing its bit into
 * EffectRequest. */
void Sfx_Play(u8 effect_bit /*A*/);
/* asm:ModeBCave_Init_Sub7_EnterCave  bank 1 (RAM) $6D89. Init submode 7 of modes $B and $C: sets up the cave
 * room and puts Link at its entrance. */
void ModeBCave_Init_Sub7_EnterCave(void);  /* clobbers X */
/* asm:Save_FileBChecksums  bank 1 (RAM) $6D9C. RAM $6D9C-$6DA1 (6 bytes): save file B's checksums, 2 bytes
 * per save slot; not an entry point. */
void Save_FileBChecksums(void);  /* part of ModeBCave_Init_Sub7_EnterCave: never called */
/* asm:Room_ResetTileObjInfo  bank 1 (RAM) $6DB7. Forgets the tile object found while laying out the room
 * (type, X, Y = 0). */
u8   Room_ResetTileObjInfo(void);
/* asm:Save_FetchFileAAddressSet  bank 1 (RAM) $6DF1. Copies the save file A pointer set of the current save
 * slot to [00]-[0D]. */
void Save_FetchFileAAddressSet(void);  /* clobbers X */
/* asm:Boomerang_PlaySfx  bank 1 (RAM) $6E10. Requests a sound effect, but at most once every 10 frames (the
 * boomerang's repeating whirr). */
void Boomerang_PlaySfx(u8 effect_bit /*Y*/);
/* asm:Sprite_HideObjectSprites  bank 1 (RAM) $6E1D. Hides sprite records $18-$3F and advances the frame's
 * starting sprite index. */
void Sprite_HideObjectSprites(void);  /* clobbers X */
/* asm:Sprite_CycleCurIndex  bank 1 (RAM) $6E36. Advances RollingSpriteIndex by 1, wrapping from $27 to 0. */
u8   Sprite_CycleCurIndex(void);
/* asm:Sprite_CycleIndexInA  bank 1 (RAM) $6E39. Second entry: A = a sprite index; stores (A + 1) wrapped at
 * $28 in RollingSpriteIndex and A. */
u8   Sprite_CycleIndexInA(u8 sprite_index /*A*/);
/* asm:Sprite_ResetCurIndex  bank 1 (RAM) $6E40. Third entry (also the wrap case above): RollingSpriteIndex =
 * 0; A = 0. */
u8   Sprite_ResetCurIndex(void);
/* asm:Person_BlockLinkMovingUp  bank 1 (RAM) $6E46. Stops Link from moving up while his Y is less than $8E:
 * the line in front of a person. */
void Person_BlockLinkMovingUp(void);

#define Dir_ReverseIndexToDir (&MEM[0x6DC3])  /* asm:Dir_ReverseIndexToDir  bank 1 (RAM) $6DC3; TABLE: single direction bits; index = reverse direction index as returned in Y by Dir_GetOpposite */
#define Save_FileAAddressSets (&MEM[0x6DC7])  /* asm:Save_FileAAddressSets  bank 1 (RAM) $6DC7; TABLE: save file A pointer sets, 3 save slots x 7 addresses (low byte first); index = slot * $0E + */
#define Save_FileAAddressSet1 (&MEM[0x6DD5])  /* asm:Save_FileAAddressSet1  bank 1 (RAM) $6DD5; DATA: save file A pointer set of slot 1: $6042, $6212, $600A, $6513, $6516, $6519, $651C. */
#define Save_FileAAddressSet2 (&MEM[0x6DE3])  /* asm:Save_FileAAddressSet2  bank 1 (RAM) $6DE3; DATA: save file A pointer set of slot 2: $606A, $6392, $6012, $6514, $6517, $651A, $651D. */

/* ---- bank1/format-decimal-hearts ---- */
/* asm:Text_FormatDecimalByte  bank 1 (RAM) $6E55. Converts a byte to three decimal digit tiles, with blank
 * tiles ($24) in place of leading zeros. */
u8   Text_FormatDecimalByte(u8 value /*A*/, u8 *hundreds /*Y*/);  /* clobbers X */
/* asm:Math_DivideBy10  bank 1 (RAM) $6E6E. Divides A by 10 by repeated subtraction. */
u8   Math_DivideBy10(u8 value /*A*/, u8 *quotient /*Y*/);  /* clobbers X */
/* asm:Text_FormatHeartRows  bank 1 (RAM) $6E79. Writes the two rows of eight heart tiles for a heart byte
 * and partial byte into DynTileBuf. */
u8   Text_FormatHeartRows(u8 first_tile /*Y*/, u8 *row_counter /*Y*/);  /* clobbers X */

/* ---- bank1/room-bounds ---- */
/* asm:Audio_SilenceAll  bank 1 (RAM) $6EE9. Stops the song, the samples and both tune channels. */
u8   Audio_SilenceAll(void);
/* asm:Link_PutSpritesBehindSideDoorways  bank 1 (RAM) $6EFB. Puts Link's sprites behind the background where
 * he overlaps a left or right dungeon doorway. */
void Link_PutSpritesBehindSideDoorways(void);  /* clobbers X */
/* asm:Room_BoundDirHorizontally  bank 1 (RAM) $6F29. Cancels the move in [0F] when it would take the object
 * past the room's left or right bound. */
void Room_BoundDirHorizontally(u8 obj_index /*X*/);
/* asm:Room_BoundDir_Cancel  bank 1 (RAM) $6F6B. A bound test failed with Y = that bound's direction bit:
 * zero [0F] if it contains that bit. */
void Room_BoundDir_Cancel(u8 bound_dir /*Y*/);
/* asm:Room_BoundDirVertically  bank 1 (RAM) $6F73. Cancels the move in [0F] when it would take the object
 * past the room's top or bottom bound. */
void Room_BoundDirVertically(u8 obj_index /*X*/);
/* asm:Room_BoundDir_Return  bank 1 (RAM) $6FB5. Shared RTS of the bound tests above. */
void Room_BoundDir_Return(void);
/* asm:Room_BoundDirA  bank 1 (RAM) $6FB6. Stores direction A in [0F], then tests it against the room bounds
 * (falls into Room_BoundDir). */
bool Room_BoundDirA(u8 moving_dir /*A*/, u8 obj_index /*X*/);  /* returns Z */
/* asm:Room_BoundDir  bank 1 (RAM) $6FB8. Zeroes the moving direction in [0F] if it leads past any of the
 * room's four bounds. */
u8   Room_BoundDir(u8 obj_index /*X*/);

#define Sprite_HalfOffsetsX (&MEM[0x6EF9])  /* asm:Sprite_HalfOffsetsX  bank 1 (RAM) $6EF9; TABLE: X offset of each half of a 16-pixel-wide object; index 0 = right half, 1 = left half; pixels. */

/* ---- bank1/qspeed-direction-math ---- */
/* asm:Obj_AddQSpeedToPosFrac  bank 1 (RAM) $6FC1. Adds the q-speed to the position fraction for a step right
 * or down; a carry is one pixel. */
bool Obj_AddQSpeedToPosFrac(u8 obj_index /*X*/);
/* asm:Obj_SubQSpeedFromPosFrac  bank 1 (RAM) $6FE8. Subtracts the q-speed from the position fraction for a
 * step left or up; a borrow is one pixel. */
bool Obj_SubQSpeedFromPosFrac(u8 obj_index /*X*/);
/* asm:Dir_GetOpposite  bank 1 (RAM) $7013. Gives the opposite of a direction in A and the direction's index
 * (0 up .. 3 right) in Y. */
u8   Dir_GetOpposite(u8 dir /*A*/, u8 *dir_index /*Y*/);
/* asm:Math_Abs  bank 1 (RAM) $701F. Takes the absolute value of a signed byte (falls into Math_Negate when A
 * is negative). */
u8   Math_Abs(u8 value /*A*/, bool negative /*N*/);
/* asm:Math_Negate  bank 1 (RAM) $7021. Negates a byte (two's complement). */
u8   Math_Negate(u8 value /*A*/);

#define Dir_Opposites (&MEM[0x700F])  /* asm:Dir_Opposites  bank 1 (RAM) $700F; TABLE: opposite of each direction; index = direction index (0 up, 1 down, 2 left, 3 right); */

/* ---- bank1/shot-aim-boomerang-speed ---- */
/* asm:Obj_MoveShot  bank 1 (RAM) $7027. Moves a shot or boomerang along one direction unless that would
 * cross a room bound. */
void Obj_MoveShot(u8 dir /*A*/, u8 obj_index /*X*/);
/* asm:Dir_GetDirsAndDistancesToTarget  bank 1 (RAM) $704A. Finds the horizontal and vertical direction and
 * distance from one object to another. */
void Dir_GetDirsAndDistancesToTarget(u8 target_index /*A*/, u8 origin_index /*X*/);
/* asm:Dir_CalcAimSpeedIndex  bank 1 (RAM) $706F. Picks one of nine aim angles (speed table index 0-8) from
 * the two axis distances to a target. */
u8   Dir_CalcAimSpeedIndex(u8 start_index /*Y*/);  /* returns Y */
/* asm:Boomerang_SetReturnSpeed  bank 1 (RAM) $70AB. Sets a returning boomerang's q-speed: half in state $4x
 * (which it also times), full otherwise. */
void Boomerang_SetReturnSpeed(u8 qspeed /*A*/, u8 obj_index /*X*/);
/* asm:Dir_GetAxisDirAndDistanceToTarget  bank 1 (RAM) $70C3. Finds direction and distance from an origin to
 * a target coordinate on one axis. */
u8   Dir_GetAxisDirAndDistanceToTarget(u8 target /*A*/, u8 origin /*Y*/);
/* asm:Dir_ToTarget_Return  bank 1 (RAM) $70DC. Shared RTS; Bomb_Wield (bank1/bomb-candle-wield.asm) also
 * branches here to return. */
void Dir_ToTarget_Return(void);

/* ---- bank1/bomb-candle-wield ---- */
/* asm:Bomb_Wield  bank 1 (RAM) $70DD. Places a bomb in front of Link in object slot $10 or $11, if the bomb
 * rules allow it. */
void Bomb_Wield(void);  /* clobbers X */
/* asm:Link_UseItem_SetWeaponState  bank 1 (RAM) $7114. Sets a new weapon object's state, then places it and
 * puts Link in the item-use state. */
void Link_UseItem_SetWeaponState(u8 initial_state /*A*/, u8 weapon_index /*X*/);
/* asm:Link_UseItem_SetAnimCounter1  bank 1 (RAM) $7116. Sets Link's animation counter to 1, then places the
 * weapon and sets Link's state to $10. */
void Link_UseItem_SetAnimCounter1(u8 weapon_index /*X*/);
/* asm:Link_UseItem_SetState10  bank 1 (RAM) $711B. Sets Link's state to $10 (using an item), then places
 * weapon object X in front of him. */
void Link_UseItem_SetState10(u8 weapon_index /*X*/);
/* asm:Link_PlaceWeaponAhead  bank 1 (RAM) $711F. Puts object X at Link's position plus A pixels in the
 * direction Link faces; copies Link's direction. */
void Link_PlaceWeaponAhead(u8 distance /*A*/, u8 obj_index /*X*/);
/* asm:Link_PlaceWeaponAhead_Return  bank 1 (RAM) $713B. Shared RTS of Link_PlaceWeaponAhead; Bomb_Wield also
 * returns through it when a bomb is refused. */
void Link_PlaceWeaponAhead_Return(void);
/* asm:Dir_ChooseHorizontalOffset  bank 1 (RAM) $713C. Chooses one of two values by the horizontal bits of a
 * direction, or 0 if neither is set. */
bool Dir_ChooseHorizontalOffset(u8 dir /*A*/, u8 *offset /*A*/);
/* asm:Dir_ChooseHorizontalOffset_Return  bank 1 (RAM) $714E. Shared RTS of Dir_ChooseHorizontalOffset;
 * Candle_Wield also returns through it when a fire is refused. */
void Dir_ChooseHorizontalOffset_Return(void);
/* asm:Candle_Wield  bank 1 (RAM) $714F. Makes a candle fire in front of Link in object slot $10 or $11, if
 * the slot and candle rules allow. */
u8   Candle_Wield(void);  /* returns X */
/* asm:Room_GetShortcutOrItemXY  bank 1 (RAM) $718A. Gets the current room's shortcut stairs position
 * (overworld) or room item position (dungeon). */
u8   Room_GetShortcutOrItemXY(u8 *y /*Y*/);
/* asm:Room_GetShortcutOrItemXYForRoomId  bank 1 (RAM) $718C. Gets the shortcut stairs position (overworld)
 * or room item position (dungeon) of room Y. */
u8   Room_GetShortcutOrItemXYForRoomId(u8 room_id /*Y*/, u8 *y /*Y*/);
/* asm:Obj_ResetSlotFields  bank 1 (RAM) $71A5. Clears an object slot's state, timer, knockback and
 * invincibility and marks it uninitialized. */
void Obj_ResetSlotFields(u8 zero /*A*/, u8 obj_index /*X*/);
/* asm:Bomb_UpdateFlashEffect  bank 1 (RAM) $71BB. Flashes the screen during a bomb blast by switching the
 * PPU mask's grayscale bit (bit 0). */
void Bomb_UpdateFlashEffect(u8 bomb_index /*X*/);

/* ---- bank1/map-marker-curtain ---- */
/* asm:StatusBar_UpdateLinkPositionMarker  bank 1 (RAM) $71DE. Places Link's position marker on the status
 * bar map at the current room. */
void StatusBar_UpdateLinkPositionMarker(void);  /* clobbers X */
/* asm:StatusBar_UpdatePositionMarker  bank 1 (RAM) $71ED. Writes one status bar map marker sprite for a
 * room: Link's (X = 0) or the Triforce room's (X = 4). */
void StatusBar_UpdatePositionMarker(u8 room_id /*A*/, u8 x_in /*X*/);
/* asm:StatusBar_UpdatePositionMarker_Return  bank 1 (RAM) $723F. Shared RTS of the two routines above. */
void StatusBar_UpdatePositionMarker_Return(void);
/* asm:Mode_UpdateCurtainEffect_ReturnToBank2  bank 1 (RAM) $7240. Runs one curtain-effect step for a caller
 * in bank 2, then switches bank 2 back in. */
void Mode_UpdateCurtainEffect_ReturnToBank2(void);  /* clobbers X */
/* asm:Mode_UpdateCurtainEffect  bank 1 (RAM) $7248. Curtain effect step: copies two tile columns of the play
 * area to the transfer buffer, then waits. */
void Mode_UpdateCurtainEffect(void);  /* clobbers X */
/* asm:Math_Add1ToInt16At0  bank 1 (RAM) $7274. Adds 1 to the 16-bit value at [00:01]. */
u8   Math_Add1ToInt16At0(void);
/* asm:Math_AddToInt16At0  bank 1 (RAM) $7276. Adds A (unsigned) to the 16-bit value at [00:01]. */
u8   Math_AddToInt16At0(u8 amount /*A*/);
/* asm:Math_Add1ToInt16At2  bank 1 (RAM) $7280. Adds 1 to the 16-bit value at [02:03]. */
u8   Math_Add1ToInt16At2(void);
/* asm:Math_AddToInt16At2  bank 1 (RAM) $7282. Adds A (unsigned) to the 16-bit value at [02:03]. */
u8   Math_AddToInt16At2(u8 amount /*A*/);
/* asm:Math_Add1ToInt16At4  bank 1 (RAM) $728C. Adds 1 to the 16-bit value at [04:05]. */
void Math_Add1ToInt16At4(void);
/* asm:Math_AddToInt16At4  bank 1 (RAM) $728E. Adds A (unsigned) to the 16-bit value at [04:05]. */
void Math_AddToInt16At4(u8 amount /*A*/);
/* asm:Math_Sub1FromInt16At4  bank 1 (RAM) $7298. Subtracts 1 from the 16-bit value at [04:05]. */
void Math_Sub1FromInt16At4(void);

/* ---- bank1/take-item ---- */
/* asm:RoomFlags_SetItemTaken  bank 1 (RAM) $730C. Sets bit $10 ("item taken") in the current room's flags. */
void RoomFlags_SetItemTaken(void);
/* asm:RoomFlags_GetItemTaken  bank 1 (RAM) $7314. Tests bit $10 ("item taken") of the current room's flags. */
bool RoomFlags_GetItemTaken(u8 *room_id /*Y*/);  /* returns Z */
/* asm:Item_TryTakeRoomItem  bank 1 (RAM) $7328. Lets Link take the room item (object slot $13) if he is in
 * range; run every frame in play. */
void Item_TryTakeRoomItem(void);  /* clobbers X */
/* asm:Item_TryTake  bank 1 (RAM) $733F. Takes item object X if Link's position is within range of it, and
 * applies the item. */
void Item_TryTake(u8 item_index /*X*/);  /* clobbers X */
/* asm:Item_Take  bank 1 (RAM) $7370. Gives Link an item: plays its sound, starts the lift outside mode 5,
 * and updates the inventory. */
void Item_Take(u8 item_id /*A*/);  /* clobbers X */
/* asm:Item_Take_SetValue  bank 1 (RAM) $73B5. Stores A in item slot Y (InvItems+Y); the class 1 code jumps
 * here with its capped sum. */
void Item_Take_SetValue(u8 value /*A*/, u8 slot /*Y*/);
/* asm:Item_Take_Return  bank 1 (RAM) $73B8. Shared RTS of Item_TryTake, Item_Take and the heart container
 * code. */
void Item_Take_Return(void);
/* asm:Item_Take5Rupees  bank 1 (RAM) $73B9. Takes a 5-rupee item: five times Item_TakeOneRupee
 * (InvRupeesToAdd + 5). */
void Item_Take5Rupees(void);
/* asm:Item_Take_CheckClass1  bank 1 (RAM) $73C2. Second part of Item_Take: handles class 1 (amount) items
 * and passes classes 2 and 3 on. */
void Item_Take_CheckClass1(u8 item_class /*A*/, u8 slot /*Y*/);  /* clobbers X */
/* asm:Item_TakeClass0PerLevel  bank 1 (RAM) $7419. Class 0 items kept per level: map, compass, Triforce
 * piece; passes the Triforce of Power on. */
void Item_TakeClass0PerLevel(u8 slot /*Y*/);  /* clobbers X */
/* asm:Item_TakeHearts  bank 1 (RAM) $744B. Takes a heart: plays the heart/key tune, then adds [0A] + 1
 * hearts. */
void Item_TakeHearts(void);  /* clobbers X */
/* asm:Item_TakeHeartsNoSound  bank 1 (RAM) $744E. Adds [0A] + 1 full hearts to Link's health, stopping at
 * his heart containers (fairy: 3 hearts). */
void Item_TakeHeartsNoSound(void);  /* clobbers X */
/* asm:Inv_CompareHeartsToContainers  bank 1 (RAM) $746C. Compares Link's full hearts (low nibble of
 * HeartValues) with containers - 1 (high nibble). */
bool Inv_CompareHeartsToContainers(void);  /* returns Z */
/* asm:Item_Take_GoPowerTriforce  bank 1 (RAM) $747C. Triforce of Power taken in a dungeon: switches bank 1
 * in and jumps to Item_BeginPowerTriforceFanfare (the fanfare). */
void Item_Take_GoPowerTriforce(void);
/* asm:Item_TakeClass2Grade  bank 1 (RAM) $7484. Class 2 items (sword, candle, arrow, ring, red potion):
 * keeps the higher grade; a ring recolors Link. */
void Item_TakeClass2Grade(u8 slot /*Y*/);  /* clobbers X */
/* asm:Item_TakeOneRupee  bank 1 (RAM) $74A3. Takes one rupee: plays the rupee tune and adds 1 to
 * InvRupeesToAdd (credited to InvRupees later). */
void Item_TakeOneRupee(void);
/* asm:Item_TakeOneRupee_Return  bank 1 (RAM) $74AB. Shared RTS of Item_TakeOneRupee and
 * Item_TakeClass2Grade. */
void Item_TakeOneRupee_Return(void);
/* asm:Sfx_PlayKeyTakenTune  bank 1 (RAM) $74AC. Plays the tune for taking a key or a heart: cancels the
 * Tune1 request, requests Tune0 8. */
void Sfx_PlayKeyTakenTune(void);

#define Item_IdToSlot (&MEM[0x72A4])  /* asm:Item_IdToSlot  bank 1 (RAM) $72A4; TABLE: item slot of each item; index = item id ($00-$23); value = item slot n (inventory byte InvItems+n). */
#define Item_IdToDescriptor (&MEM[0x72C8])  /* asm:Item_IdToDescriptor  bank 1 (RAM) $72C8; TABLE: item descriptors; index = item id ($00-$23); value = class (high nibble) and value (low nibble). */
#define Item_SlotToPaletteOffsetsOrValues (&MEM[0x72EC])  /* asm:Item_SlotToPaletteOffsetsOrValues  bank 1 (RAM) $72EC; TABLE: sprite palette value per item slot; index = item slot ($00-$1F); value = sprite attribute */
#define Link_TunicColorsByRing (&MEM[0x7325])  /* asm:Link_TunicColorsByRing  bank 1 (RAM) $7325; TABLE: Link's tunic color; index = InvRing (0 none, 1 blue ring, 2 red ring); value = NES palette color. */

/* ---- bank1/world-fading ---- */
/* asm:Palette_AnimateFade  bank 1 (RAM) $74B7. Sends the next step of the palette fade FadeCycle to the PPU,
 * one step per 10 frames. */
bool Palette_AnimateFade(void);  /* returns Z; clobbers X */
/* asm:Sprite_WriteBlankPrioritySprites  bank 1 (RAM) $7512. Fills sprite records $00-$0F with 8 blank
 * sprites at Y=$3D and 8 at Y=$DD (dungeon doorway masks). */
void Sprite_WriteBlankPrioritySprites(void);  /* clobbers X */

#define Sprite_BlankPriorityTemplates (&MEM[0x750A])  /* asm:Sprite_BlankPriorityTemplates  bank 1 (RAM) $750A; TABLE: the two mask sprite records copied alternately into sprite records $00-$0F; 4 bytes each = */

/* ---- bank1/mazes-lost-woods-hills ---- */
/* asm:Maze_CheckStep  bank 1 (RAM) $752F. Applies the Lost Woods ($61) and Lost Hills ($1B) rules to an
 * overworld room change. */
void Maze_CheckStep(void);  /* clobbers X */
/* asm:Ppu_MapScreenPosToAddr  bank 1 (RAM) $7570. Converts a screen pixel position to the nametable 0
 * address of the tile that covers it. */
void Ppu_MapScreenPosToAddr(void);

#define Maze_LostWoodsDirs (&MEM[0x7527])  /* asm:Maze_LostWoodsDirs  bank 1 (RAM) $7527; TABLE: Lost Woods (room $61) sequence; index = MazeStep 0-3; value = direction bit Link must leave by */
#define Maze_LostHillsDirs (&MEM[0x752B])  /* asm:Maze_LostHillsDirs  bank 1 (RAM) $752B; TABLE: Lost Hills (room $1B) sequence; index = MazeStep 0-3; value = direction bit Link must leave by */
#define Filler_6DFA (&MEM[0x758A])  /* asm:Filler_6DFA  bank 1 (RAM) $758A; DATA: filler ($FF), 10 bytes after the maze and address code. */

/* ---- bank1/object-animation-draw ---- */
/* asm:Anim_AnimateAndDrawObjectWalking  bank 1 (RAM) $77D4. Steps a walking object's animation and draws it
 * by its facing direction (not mirrored). */
void Anim_AnimateAndDrawObjectWalking(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Anim_DrawObjectMirrored  bank 1 (RAM) $77DB. Draws object X with frame A as a mirrored pair: the right
 * sprite is the left tile flipped. */
u8   Anim_DrawObjectMirrored(u8 frame /*A*/, u8 obj_index /*X*/);  /* returns X */
/* asm:Anim_DrawObjectNotMirrored  bank 1 (RAM) $77DF. Draws object X with frame A as two different halves,
 * flipped horizontally when [0F] is nonzero. */
u8   Anim_DrawObjectNotMirrored(u8 frame /*A*/, u8 obj_index /*X*/);  /* returns X */
/* asm:Anim_DrawObjectWithType  bank 1 (RAM) $77E6. Draws an object with the animation of object type Y
 * (animation index Y + 1). */
u8   Anim_DrawObjectWithType(u8 frame /*A*/, u8 obj_index /*X*/, u8 obj_type /*Y*/);  /* returns X */
/* asm:Anim_DrawObjectWithAnim  bank 1 (RAM) $77E7. Draws an object with animation index Y, using Link's own
 * sprite records or the next rolling pair. */
u8   Anim_DrawObjectWithAnim(u8 frame /*A*/, u8 obj_index /*X*/, u8 anim_index /*Y*/);  /* returns X */
/* asm:Anim_DrawObjectWithAnimAndSpecificSprites  bank 1 (RAM) $7804. Looks up the frame's tile and
 * attributes and writes the object's one or two sprites. */
u8   Anim_DrawObjectWithAnimAndSpecificSprites(u8 right_offset /*A*/, u8 obj_index /*X*/);  /* returns X */
/* asm:Anim_WriteHorizontallyFlippableSpritePair  bank 1 (RAM) $784E. Writes the sprite pair, first swapping
 * the halves and flipping both when [0F] is nonzero. */
u8   Anim_WriteHorizontallyFlippableSpritePair(u8 obj_index /*X*/);  /* returns X */
/* asm:Anim_WriteSpritePair  bank 1 (RAM) $7868. Writes one or two sprites from the descriptor in [00]-[0A];
 * a slot with invincibility time flashes. */
u8   Anim_WriteSpritePair(u8 obj_index /*X*/);  /* returns X */
/* asm:Anim_WriteSpritePairNotFlashing  bank 1 (RAM) $7885. Entry that skips the flash: writes the sprites
 * with [04], [05] as given. X need not be set. */
u8   Anim_WriteSpritePairNotFlashing(u8 *obj_out /*X*/);

#define Anim_ObjFrameOffsets (&MEM[0x7594])  /* asm:Anim_ObjFrameOffsets  bank 1 (RAM) $7594; TABLE: where each animation's frames start; index = animation index (0 = Link, else object type + 1); */
#define Anim_ObjFrameTiles (&MEM[0x7613])  /* asm:Anim_ObjFrameTiles  bank 1 (RAM) $7613; TABLE: sprite tile of every animation frame; index = Anim_ObjFrameOffsets[animation index] + frame; value = */
#define Anim_ObjFrameAttrs (&MEM[0x76DF])  /* asm:Anim_ObjFrameAttrs  bank 1 (RAM) $76DF; TABLE: sprite attributes of every animation frame; index as Anim_ObjFrameTiles; value = sprite */
#define Sprite_RollingOffsets (&MEM[0x77AB])  /* asm:Sprite_RollingOffsets  bank 1 (RAM) $77AB; TABLE: sprite record offsets handed to objects in turn; index = RollingSpriteIndex 0-$27 (entry $28 */

/* ---- bank1/item-sprite-draw ---- */
/* asm:Anim_WriteStaticItemSpritesWithAttributes  bank 1 (RAM) $790C. Draws frame 0 of an item, unflipped,
 * with attributes A on both sprites. */
void Anim_WriteStaticItemSpritesWithAttributes(u8 attrs /*A*/, u8 obj_index /*X*/, u8 item_slot /*Y*/);  /* clobbers X */
/* asm:Anim_WriteItemSprites  bank 1 (RAM) $7915. Draws an item frame in the next rolling sprite records. */
u8   Anim_WriteItemSprites(u8 obj_index /*X*/, u8 item_slot /*Y*/);  /* returns X */
/* asm:Anim_WriteSpecificItemSprites  bank 1 (RAM) $792C. Draws an item frame in the sprite records the
 * caller chose; the tile number selects the shape. */
u8   Anim_WriteSpecificItemSprites(u8 obj_index /*X*/, u8 item_slot /*Y*/);  /* returns X */
/* asm:Anim_WriteMirroredSpritePair  bank 1 (RAM) $7979. Writes a sprite pair whose right half is the left
 * tile flipped horizontally. */
u8   Anim_WriteMirroredSpritePair(u8 obj_index /*X*/);  /* returns X */
/* asm:Anim_SetSpriteDescriptorRedPaletteRow  bank 1 (RAM) $7986. Sets both sprites' attributes to 2: sprite
 * palette row 2 (the red row), no flip, in front. */
u8   Anim_SetSpriteDescriptorRedPaletteRow(void);
/* asm:Anim_SetSpriteDescriptorAttributes  bank 1 (RAM) $7988. Entry with A = the attribute byte for both
 * sprites: [04] := [05] := A. A is unchanged. */
void Anim_SetSpriteDescriptorAttributes(u8 attrs /*A*/);
/* asm:Anim_WriteLevelPaletteSprite  bank 1 (RAM) $798D. Writes one sprite of tile A at object X's position
 * with sprite palette row 3 (the per-level row). */
void Anim_WriteLevelPaletteSprite(u8 tile /*A*/, u8 obj_index /*X*/);
/* asm:Anim_WriteSprite  bank 1 (RAM) $7991. Writes one sprite of tile A at object X's position in the next
 * rolling sprite record. */
void Anim_WriteSprite(u8 tile /*A*/, u8 obj_index /*X*/);
/* asm:Anim_WriteSpecificSprite  bank 1 (RAM) $79A5. Writes one sprite of tile A at object X's position in
 * the sprite record at offset Y. */
void Anim_WriteSpecificSprite(u8 tile /*A*/, u8 obj_index /*X*/, u8 offset /*Y*/);
/* asm:Anim_EndWriteSprite  bank 1 (RAM) $79AF. Entry with A = the sprite's Y coordinate; tile and X are
 * already in the record at offset Y. */
void Anim_EndWriteSprite(u8 sprite_y /*A*/, u8 offset /*Y*/);

#define Anim_ItemFrameOffsets (&MEM[0x78B7])  /* asm:Anim_ItemFrameOffsets  bank 1 (RAM) $78B7; TABLE: where each item's frames start; index = item slot (Item_IdToSlot; $20-$24 are image-only */
#define Anim_ItemFrameTiles (&MEM[0x78DC])  /* asm:Anim_ItemFrameTiles  bank 1 (RAM) $78DC; TABLE: left tile of every item frame; index = Anim_ItemFrameOffsets[item slot] + frame; value = tile. */

/* ---- bank1/monster-collisions ---- */
/* asm:Person_DrawAndCheckCollisions_Common  bank 1 (RAM) $79BA. Runs the collision pass for object X, turns
 * a "kill" of the slot-1 person into fireballs, and draws. */
void Person_DrawAndCheckCollisions_Common(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Person_Draw  bank 1 (RAM) $79CA. Draws object X at its position with frame 0 as a mirrored pair. IN: X
 * = object slot. */
u8   Person_Draw(u8 obj_index /*X*/);  /* returns X */
/* asm:Collision_CheckMonsterVsWeaponsAndLink  bank 1 (RAM) $79D0. Tests the monster in slot X against Link's
 * six weapon slots, then against Link himself. */
void Collision_CheckMonsterVsWeaponsAndLink(u8 *monster_index /*X in-out*/, u8 *caller_y /*Y in-out*/);
/* asm:Obj_GetMiddle  bank 1 (RAM) $7A2D. Computes the middle point of object X for the collision tests. */
void Obj_GetMiddle(u8 obj_index /*X*/);

#define Damage_ObjTypeDamageToLink (&MEM[0x7A4A])  /* asm:Damage_ObjTypeDamageToLink  bank 1 (RAM) $7A4A; TABLE: damage an object does to Link when it touches him; index = object type $00-$5C; value: low */

/* ---- bank1/link-collision-harm ---- */
/* asm:Link_CheckMonsterTouch  bank 1 (RAM) $7AA7. Tests whether the monster or shot in slot X touches Link
 * and, unless parried, harms and shoves him. */
u8   Link_CheckMonsterTouch(u8 obj_index /*X*/);  /* returns Y */
/* asm:Link_CheckMonsterTouch_NoReset  bank 1 (RAM) $7AC5. Second entry: the caller has set [02],[03] (object
 * middle), [00] = 0 and cleared the results itself. */
u8   Link_CheckMonsterTouch_NoReset(u8 obj_index /*X*/, u8 caller_y /*Y*/);  /* returns Y */
/* asm:Link_CheckMonsterTouch_Return  bank 1 (RAM) $7B39. Shared exit of Link_CheckMonsterTouch. */
void Link_CheckMonsterTouch_Return(void);
/* asm:Link_HarmByObjType  bank 1 (RAM) $7B3A. Starts Link's knockback and harms him by the touching object's
 * damage from Damage_ObjTypeDamageToLink. */
u8   Link_HarmByObjType(u8 attacker_index /*X*/);  /* returns Y */
/* asm:Link_BeHarmed  bank 1 (RAM) $7B4F. Takes damage [0D]:[0E], halved per ring grade, from Link's hearts;
 * starts death mode when he dies. */
u8   Link_BeHarmed(u8 attacker_index /*X*/);  /* returns Y */
/* asm:Link_BeHarmed_Return  bank 1 (RAM) $7BC1. Shared exit: the RTS of Link_BeHarmed, also used by
 * Boomerang_CheckMonsterCollision. */
void Link_BeHarmed_Return(void);

/* ---- bank1/weapon-damage-death ---- */
/* asm:Boomerang_CheckMonsterCollision  bank 1 (RAM) $7BC2. Tests Link's boomerang (not food) in slot Y
 * against the monster in slot X; a hit stuns the monster. */
void Boomerang_CheckMonsterCollision(u8 monster_index /*X*/, u8 weapon_index /*Y*/);
/* asm:Collision_CheckWeaponPointVsMonster  bank 1 (RAM) $7BE2. Tests a weapon point against a monster and,
 * on overlap, applies the hit (stun, damage or parry). */
u8   Collision_CheckWeaponPointVsMonster(u8 point_y /*A*/, u8 monster_index /*X*/);  /* returns Y */
/* asm:Damage_HandleWeaponHit  bank 1 (RAM) $7C16. Applies a weapon hit to a monster: immunity mask, Gohma,
 * Zol/Vire turning, Darknut parry, then damage. */
void Damage_HandleWeaponHit(u8 monster_index /*X*/, u8 weapon_index /*Y*/);
/* asm:Damage_DealToMonster  bank 1 (RAM) $7C54. Subtracts the damage points in [07] from the monster's HP
 * and starts its death when none is left. */
void Damage_DealToMonster(u8 monster_index /*X*/);
/* asm:Collision_CheckWeaponPointVsMonster_Return  bank 1 (RAM) $7C68. Shared exit of the weapon collision
 * routines in this file. */
void Collision_CheckWeaponPointVsMonster_Return(void);
/* asm:Damage_PlayParryTuneUnlessBombOrFire  bank 1 (RAM) $7C69. Plays the parry tune for a hit that did no
 * damage, unless the damage type in [09] is bomb or fire. */
void Damage_PlayParryTuneUnlessBombOrFire(void);
/* asm:Damage_KillMonster  bank 1 (RAM) $7C76. Counts a kill in the drop counters and puts the monster into
 * the dying metastate. */
void Damage_KillMonster(u8 monster_index /*X*/);
/* asm:Shove_ResetAndClearInvincibility  bank 1 (RAM) $7C96. Clears the slot's knockback direction, knockback
 * distance and invincibility timer. */
void Shove_ResetAndClearInvincibility(u8 zero /*A*/, u8 obj_index /*X*/);

/* ---- bank1/sword-bomb-arrow-collision ---- */
/* asm:SwordShot_CheckMonsterCollision  bank 1 (RAM) $7C9D. Tests Link's sword shot or magic shot (slot Y =
 * $0E) against the monster in slot X. */
u8   SwordShot_CheckMonsterCollision(u8 monster_index /*X*/, u8 weapon_index /*Y*/);  /* returns X */
/* asm:Bomb_CheckBombOrFireVsMonster  bank 1 (RAM) $7CDC. Tests a detonating bomb or a fire in slot Y ($10 or
 * $11) against the monster in slot X. */
void Bomb_CheckBombOrFireVsMonster(u8 monster_index /*X*/, u8 weapon_index /*Y*/);
/* asm:Bomb_CheckBombOrFireVsMonster_Return  bank 1 (RAM) $7D25. Shared exit of the bomb/fire, sword and
 * stabbing tests. */
void Bomb_CheckBombOrFireVsMonster_Return(void);
/* asm:Sword_CheckMonsterCollision  bank 1 (RAM) $7D29. Tests Link's sword (slot Y = $0D) against the monster
 * in slot X. */
void Sword_CheckMonsterCollision(u8 monster_index /*X*/, u8 weapon_index /*Y*/);
/* asm:Collision_CheckStabVsMonster  bank 1 (RAM) $7D3C. Tests a sword or rod swing against a monster with a
 * box that is longer along Link's facing axis. */
void Collision_CheckStabVsMonster(u8 damage_points /*A*/, u8 monster_index /*X*/);
/* asm:Arrow_CheckArrowOrRodVsMonster  bank 1 (RAM) $7D5F. Tests the rod swing or the flying arrow in slot Y
 * = $12 against the monster in slot X. */
void Arrow_CheckArrowOrRodVsMonster(u8 monster_index /*X*/, u8 weapon_index /*Y*/);
/* asm:Collision_CheckShotVsMonster  bank 1 (RAM) $7D86. Tests an arrow, sword shot or magic shot against a
 * monster; handles Pols Voice and the arrow's spark. */
void Collision_CheckShotVsMonster(u8 damage_points /*A*/, u8 monster_index /*X*/);
/* asm:Damage_ParryOrShove  bank 1 (RAM) $7DAA. Knocks the monster in slot X back in the weapon's direction,
 * or plays the parry tune for a Darknut. */
void Damage_ParryOrShove(u8 monster_index /*X*/, u8 weapon_index /*Y*/);
/* asm:Damage_PlayParryTune  bank 1 (RAM) $7DC5. Requests the parry tune (Tune0Request := 1). */
void Damage_PlayParryTune(void);
/* asm:Collision_CheckShotVsMonster_Return  bank 1 (RAM) $7DCA. Shared exit of the arrow and shot tests. */
void Collision_CheckShotVsMonster_Return(void);

#define Sword_DamagePoints (&MEM[0x7D26])  /* asm:Sword_DamagePoints  bank 1 (RAM) $7D26; TABLE: sword damage points; index = InvSword - 1 (0 wooden, 1 white, 2 magic); value = damage in ObjHP */

/* ---- bank1/object-overlap-test ---- */
/* asm:Collision_CheckThinWeaponVsMonster  bank 1 (RAM) $7DCB. Tests a thin weapon against a monster using
 * one threshold for both axes. */
u8   Collision_CheckThinWeaponVsMonster(u8 damage_points /*A*/, u8 monster_index /*X*/);  /* returns Y */
/* asm:Collision_CheckThinWeaponVsMonster_Thresholds  bank 1 (RAM) $7DD1. Sets the hit point of a thin weapon
 * from Link's facing direction, then tests it against a monster. */
u8   Collision_CheckThinWeaponVsMonster_Thresholds(u8 monster_index /*X*/);  /* returns Y */
/* asm:Collision_TestPoints  bank 1 (RAM) $7DFB. Tests whether two points are closer than A pixels on both
 * axes. */
bool Collision_TestPoints(u8 threshold /*A*/, u8 *weapon_index /*Y*/);  /* returns !Z */
/* asm:Collision_TestPointsWithThresholds  bank 1 (RAM) $7DFF. Tests whether two points are closer than [0D]
 * pixels horizontally and [0E] pixels vertically. */
bool Collision_TestPointsWithThresholds(u8 *weapon_index /*Y*/);  /* returns !Z */

/* ---- bank1/shove-knockback ---- */
/* asm:Shove_Begin  bank 1 (RAM) $7E26. Starts a knockback: sets the shove direction, distance and
 * invincibility timer of the object hit. */
void Shove_Begin(u8 attacker_index /*X*/);
/* asm:Mmc1_SwitchBank_Bank1  bank 1 $BFAC. Bank 1's copy of Mmc1_SwitchBank: maps program bank A at
 * $8000-$BFFF through the MMC1. */
void Mmc1_SwitchBank_Bank1(u8 bank_number /*A*/);

#define Filler_Bank1CodeTail (&MEM[0x7EE1])  /* asm:Filler_Bank1CodeTail  bank 1 (RAM) $7EE1; DATA: filler ($FF), 31 bytes: the end of the BANK_01_CODE segment (the code that runs from RAM). */

/* ---- bank2/common-patterns ---- */
/* asm:Chr_TransferCommonPatterns  bank 2 $8012. Copies the three common pattern blocks to the PPU with video
 * off and sets HasCommonPatterns = $5A. */
void Chr_TransferCommonPatterns(void);  /* clobbers X */
/* asm:Chr_TransferPatternBlock_Bank2  bank 2 $804F. Writes one pattern block to PPU memory and increments
 * PatternBlockIndex. */
void Chr_TransferPatternBlock_Bank2(u8 ppu_addr_lo /*A*/);

#define Chr_CommonPatternBlockAddrs (&MEM[0x8000])  /* asm:Chr_CommonPatternBlockAddrs  bank 2 $8000; TABLE: CPU address of each common pattern block; index = PatternBlockIndex (0-2). */
#define Chr_CommonPatternBlockSizes (&MEM[0x8006])  /* asm:Chr_CommonPatternBlockSizes  bank 2 $8006; TABLE: size in bytes of each common pattern block, high byte first; index = PatternBlockIndex. */
#define Chr_CommonPatternPpuAddrs (&MEM[0x800C])  /* asm:Chr_CommonPatternPpuAddrs  bank 2 $800C; TABLE: PPU pattern-table address each common block is written to, high byte first; index as above. */
#define Chr_CommonSpritePatterns (&MEM[0x807F])  /* asm:Chr_CommonSpritePatterns  bank 2 $807F; DATA: common sprite patterns, $0700 bytes of CHR tiles for PPU $0000 (112 tiles of 16 bytes). */
#define Chr_CommonBackgroundPatterns (&MEM[0x877F])  /* asm:Chr_CommonBackgroundPatterns  bank 2 $877F; DATA: common background patterns, $0700 bytes of CHR tiles for PPU $1000. */
#define Chr_CommonMiscPatterns (&MEM[0x8E7F])  /* asm:Chr_CommonMiscPatterns  bank 2 $8E7F; DATA: common misc patterns, $00E0 bytes of CHR tiles for PPU $1F20 (background tiles $F2-$FF). */

/* ---- bank2/mode0-demo ---- */
/* asm:Mode0Demo_Init  bank 2 $9000. Mode 0 init: turns video off and runs the current init subphase of the
 * current demo phase. */
void Mode0Demo_Init(void);  /* clobbers X */
/* asm:Mode0Demo_Init_Phase1  bank 2 $9014. Second half of Mode0Demo_Init: dispatches the init subphase of
 * demo phase 1 (story). */
void Mode0Demo_Init_Phase1(void);  /* clobbers X */
/* asm:Mode0Demo_Update  bank 2 $9020. Mode 0 update: animates the demo while nothing was skipped, then runs
 * the current submode. */
void Mode0Demo_Update(void);  /* clobbers X */
/* asm:Mode0Demo_Update_Sub0  bank 2 $903B. Submode 0: on a Start press ends the demo, blanks the screen and
 * cues the menu palettes. */
void Mode0Demo_Update_Sub0(void);  /* clobbers X */
/* asm:Mode0Demo_Return  bank 2 $905C. Shared return of Mode0Demo_Update and Mode0Demo_Update_Sub0. */
void Mode0Demo_Return(void);
/* asm:Mode0Demo_Update_Sub2  bank 2 $905D. Submode 2: formats inactive file A's, copies save file summaries
 * to save slot info, enters mode 1. */
void Mode0Demo_Update_Sub2(void);  /* clobbers X */
/* asm:Mode0Demo_Animate  bank 2 $90CF. Runs the animation handler of the current demo phase and subphase. */
void Mode0Demo_Animate(void);  /* clobbers X */
/* asm:Mode0Demo_Animate_Phase1  bank 2 $90DE. Second half of Mode0Demo_Animate: dispatches the animation
 * subphase of demo phase 1 (story). */
void Mode0Demo_Animate_Phase1(void);  /* clobbers X */

#define Mode0Demo_Init_Phase0_JumpTable (&MEM[0x900E])  /* asm:Mode0Demo_Init_Phase0_JumpTable  bank 2 $900E; TABLE: init subphase handlers of demo phase 0 (title); index = DemoSubphase. */
#define Mode0Demo_Init_Phase1_JumpTable (&MEM[0x901A])  /* asm:Mode0Demo_Init_Phase1_JumpTable  bank 2 $901A; TABLE: init subphase handlers of demo phase 1 (story); index = DemoSubphase. */
#define Mode0Demo_Update_JumpTable (&MEM[0x9035])  /* asm:Mode0Demo_Update_JumpTable  bank 2 $9035; TABLE: mode 0 update submode handlers; index = GameSubmode (0 wait for Start, 1 check save files, */
#define Mode0Demo_Animate_Phase0_JumpTable (&MEM[0x90DA])  /* asm:Mode0Demo_Animate_Phase0_JumpTable  bank 2 $90DA; TABLE: animation handlers of demo phase 0 (title); index = DemoSubphase (0 wait, 1 palette fade). */
#define Mode0Demo_Animate_Phase1_JumpTable (&MEM[0x90E4])  /* asm:Mode0Demo_Animate_Phase1_JumpTable  bank 2 $90E4; TABLE: animation handlers of demo phase 1 (story); index = DemoSubphase (0 scroll in, 1 wait, */

/* ---- bank2/demo-tables-init ---- */
/* asm:Mode0Demo_Init_ClearArtifacts  bank 2 $94E7. Init subphase 0 of both demo phases: hides sprites,
 * clears the screen, then advances the subphase. */
void Mode0Demo_Init_ClearArtifacts(void);  /* clobbers X */
/* asm:Mode0Demo_IncSubphase  bank 2 $94EA. Increments DemoSubphase and returns; shared tail of the demo init
 * and animation subphases. */
void Mode0Demo_IncSubphase(void);
/* asm:Mode0Demo_Init_TransferTitlePalette  bank 2 $9512. Title init subphase 1: queues the title palette,
 * zeroes the demo variables, frees slots $01-$0A. */
void Mode0Demo_Init_TransferTitlePalette(void);  /* clobbers X */
/* asm:Mode0Demo_Init_PlayTitleSong  bank 2 $9545. Title init subphase 2: requests the title song ($80) and
 * the title name tables (selector $10). */
void Mode0Demo_Init_PlayTitleSong(void);
/* asm:Mode0Demo_Init_TransferStoryPalette  bank 2 $9573. Story init subphase 1: queues the story palette and
 * zeroes the demo variables. */
void Mode0Demo_Init_TransferStoryPalette(void);  /* clobbers X */
/* asm:Mode0Demo_Init_TransferStoryTiles  bank 2 $959A. Story init subphase 2: switches the base name table,
 * sets CurVScroll = $10, cues the story tiles. */
void Mode0Demo_Init_TransferStoryTiles(void);
/* asm:Mode0Demo_Init_End  bank 2 $95A2. Shared end of both demo inits: A = TileBufSelector to cue; resets
 * DemoSubphase, sets IsUpdatingMode. */
void Mode0Demo_Init_End(u8 selector /*A*/);

#define Title_InitialSprites (&MEM[0x90EE])  /* asm:Title_InitialSprites  bank 2 $90EE; TABLE: the 28 title screen sprites as OAM records (Y, tile, attributes, X), copied to Sprites every */
#define Demo_LineAttrs (&MEM[0x915E])  /* asm:Demo_LineAttrs  bank 2 $915E; TABLE: flags of each 8-pixel line of the story scroll; index = DemoLineIndex (0-174); */
#define Demo_LeftItemIds (&MEM[0x9240])  /* asm:Demo_LeftItemIds  bank 2 $9240; TABLE: item shown in the left column of each item parade row; index = DemoItemRow (0-21); */
#define Demo_RightItemIds (&MEM[0x9256])  /* asm:Demo_RightItemIds  bank 2 $9256; TABLE: item shown in the right column of each item parade row; index = DemoItemRow (0-17); */
#define Demo_LeftItemColumnX (&MEM[0x9268])  /* asm:Demo_LeftItemColumnX  bank 2 $9268; DATA: X coordinate ($44) of the left item parade column. */
#define Demo_RightItemColumnX (&MEM[0x9269])  /* asm:Demo_RightItemColumnX  bank 2 $9269; DATA: X coordinate ($AC) of the right item parade column. */
#define Demo_StoryFinalSpriteTiles (&MEM[0x926A])  /* asm:Demo_StoryFinalSpriteTiles  bank 2 $926A; TABLE: sprite tiles of the closing picture; index = (item id - $30) * 6 + sprite 0-5 from the left; */
#define Demo_StoryFinalSpriteAttrs (&MEM[0x9282])  /* asm:Demo_StoryFinalSpriteAttrs  bank 2 $9282; TABLE: sprite attributes of the closing picture; same index as Demo_StoryFinalSpriteTiles. */
#define Demo_TextFields (&MEM[0x929A])  /* asm:Demo_TextFields  bank 2 $929A; DATA: the story text, a list of fields: column offset in the line, tile codes, $FF. */
#define Demo_LineTextAddrs (&MEM[0x94AD])  /* asm:Demo_LineTextAddrs  bank 2 $94AD; TABLE: address of each story text field in Demo_TextFields; index = DemoLineTextIndex (0-28). */
#define Title_PaletteTransferRecord (&MEM[0x94EE])  /* asm:Title_PaletteTransferRecord  bank 2 $94EE; DATA: PPU transfer record with the 32 title screen palette bytes ($3F00, length $20, $FF end). */
#define Demo_StoryPaletteTransferRecord (&MEM[0x954F])  /* asm:Demo_StoryPaletteTransferRecord  bank 2 $954F; DATA: PPU transfer record with the 32 story screen palette bytes ($3F00, length $20, $FF end). */

/* ---- bank2/demo-story-scroll ---- */
/* asm:Mode0Demo_Animate_Phase0_Sub0  bank 2 $95AC. Title subphase 0: animates the title for 512 frames, then
 * advances the subphase. */
void Mode0Demo_Animate_Phase0_Sub0(void);  /* clobbers X */
/* asm:Mode0Demo_Animate_Phase1_Sub0  bank 2 $95C1. Story subphase 0: scrolls the story screen up 1 pixel
 * every other frame until it is fully shown. */
void Mode0Demo_Animate_Phase1_Sub0(void);
/* asm:Mode0Demo_Animate_Phase1_Sub1  bank 2 $95EC. Story subphase 1: waits 256 frames and sets the PPU
 * addresses of the first scrolled text line. */
void Mode0Demo_Animate_Phase1_Sub1(void);
/* asm:Mode0Demo_Animate_Phase1_Sub2  bank 2 $960C. Story subphase 2: scrolls text and item parade; every 8
 * pixel lines queues the next line of tiles. */
void Mode0Demo_Animate_Phase1_Sub2(void);  /* clobbers X */
/* asm:Demo_QueueLineAttrs  bank 2 $96DD. If the current line has flag $40, appends a record that zeroes one
 * row of 8 attribute bytes. */
void Demo_QueueLineAttrs(void);  /* clobbers X */
/* asm:Demo_FreeScrolledOffObjects  bank 2 $972A. Frees (ObjState = $FF) every parade object in slots $01-$0A
 * whose Y has reached $F0. */
void Demo_FreeScrolledOffObjects(void);  /* clobbers X */
/* asm:Demo_SpawnLineItems  bank 2 $973A. If the current line has flag $20, spawns the next item parade row
 * at Y = $EF in free object slots. */
void Demo_SpawnLineItems(void);  /* clobbers X */
/* asm:Demo_AnimateObjects  bank 2 $979D. Draws every shown parade object in slots $0A down to $01 according
 * to its DemoItemIds value. */
void Demo_AnimateObjects(void);  /* clobbers X */
/* asm:Unused_DemoDecSpriteYs  bank 2 $97C5. Dead code (no reference to it): decrements bytes of Sprites+80
 * indexed by 4 or $C, then A-4 down. */
void Unused_DemoDecSpriteYs(u8 offset /*A*/);  /* clobbers X */
/* asm:Demo_DrawFairy  bank 2 $97D8. Draws the parade fairy (item id $23) in place, switching between 2
 * frames every 4 frames. */
void Demo_DrawFairy(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Demo_DrawStoryFinalItem  bank 2 $97EA. Draws one row (up to 6 sprites, 8 pixels apart) of the closing
 * picture for item ids $30-$33. */
void Demo_DrawStoryFinalItem(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Mode0Demo_Animate_Phase1_Sub3  bank 2 $9830. Story subphase 3: keeps drawing the parade objects for
 * 256 frames, then advances the subphase. */
void Mode0Demo_Animate_Phase1_Sub3(void);  /* clobbers X */
/* asm:Mode0Demo_Animate_Phase1_Sub4  bank 2 $983C. Story subphase 4: draws the objects for 56 more frames,
 * then restarts the demo at phase 0. */
void Mode0Demo_Animate_Phase1_Sub4(void);  /* clobbers X */
/* asm:Mode0Demo_Animate_Phase1_DrawObjects  bank 2 $9854. Shared tail of story subphases 3 and 4: hides all
 * sprites, then draws the parade objects. */
void Mode0Demo_Animate_Phase1_DrawObjects(void);  /* clobbers X */

/* ---- bank2/title-animation ---- */
/* asm:Title_AnimateSpritesAndGlow  bank 2 $986B. Title subphase 0 per frame: copies the title sprites,
 * animates the waterfall, steps the glow. */
void Title_AnimateSpritesAndGlow(void);  /* clobbers X */
/* asm:Title_UpdateWaterfall  bank 2 $98C3. Sets the waterfall wave Ys on first use, then moves and draws the
 * 3 waves and the crest. */
void Title_UpdateWaterfall(void);  /* clobbers X */
/* asm:Title_DrawWaterfallWave  bank 2 $98F5. Moves one waterfall wave down 2 pixels (wrapping to $B2) and
 * writes its 4 sprites. */
bool Title_DrawWaterfallWave(u8 wave /*X*/);
/* asm:Title_DrawWaterfallCrest  bank 2 $9943. Writes the 4 sprites of the waterfall crest at Y = $A8,
 * alternating two tile sets every 8 frames. */
void Title_DrawWaterfallCrest(bool carry /*C*/);  /* clobbers X */
/* asm:Mode0Demo_Animate_Phase0_Sub1  bank 2 $9B79. Title subphase 1: fades the title palettes to black in 14
 * timed steps, then starts the story phase. */
void Mode0Demo_Animate_Phase0_Sub1(void);  /* clobbers X */

#define Title_TriforcePaletteTransferRecord (&MEM[0x985B])  /* asm:Title_TriforcePaletteTransferRecord  bank 2 $985B; DATA: PPU transfer record for palette bytes $3F04-$3F07; its byte 5 (for $3F06) is patched per step. */
#define Title_TriforceGlowColors (&MEM[0x9863])  /* asm:Title_TriforceGlowColors  bank 2 $9863; TABLE: Triforce glow colour; index = TriforceGlowCycle (0-7); value = NES colour for $3F06. */
#define Title_WaterfallWaveTiles (&MEM[0x98AF])  /* asm:Title_WaterfallWaveTiles  bank 2 $98AF; TABLE: first-frame tile of each waterfall wave sprite; index = sprite 0-3 (read from 3 down). */
#define Title_WaterfallCrestTiles (&MEM[0x98B3])  /* asm:Title_WaterfallCrestTiles  bank 2 $98B3; TABLE: first-frame tile of each waterfall crest sprite; index = sprite 0-3. */
#define Title_WaterfallSpriteXs (&MEM[0x98B7])  /* asm:Title_WaterfallSpriteXs  bank 2 $98B7; TABLE: X coordinate of the 4 sprites of a waterfall wave or crest; index = sprite 0-3. */
#define Title_WaterfallWaveSpriteOffsets (&MEM[0x98BB])  /* asm:Title_WaterfallWaveSpriteOffsets  bank 2 $98BB; TABLE: offset in Sprites of the first sprite of each waterfall wave; index = wave 0-2. */
#define Title_FadePalettes (&MEM[0x9969])  /* asm:Title_FadePalettes  bank 2 $9969; TABLE: the 14 palettes of the title fade, 32 bytes each; index = DemoPhase0Subphase1Cycle * $20. */
#define Title_FadeDelays (&MEM[0x9B69])  /* asm:Title_FadeDelays  bank 2 $9B69; TABLE: frames each fade palette is held; index = DemoPhase0Subphase1Cycle - 1 after the increment. */

/* ---- bank2/register-eliminate-init ---- */
/* asm:Save_FetchFileBAddressSet  bank 2 $9D2A. Copies the 14-byte file B pointer set of CurSaveSlot to
 * [C0]..[CD]. */
void Save_FetchFileBAddressSet(void);  /* clobbers X */
/* asm:ModeERegister_Init_Full  bank 2 $9E11. Init of modes $E and $F: builds the register/eliminate screen
 * over 5 frames (GameSubmode 0-4). */
void ModeERegister_Init_Full(void);  /* clobbers X */

#define Save_FileBAddressSets (&MEM[0x9D00])  /* asm:Save_FileBAddressSets  bank 2 $9D00; TABLE: file B pointer sets, 3 slots x 7 addresses (low byte first): items, world flags, name, */
#define Save_FileBAddressSet1 (&MEM[0x9D0E])  /* asm:Save_FileBAddressSet1  bank 2 $9D0E; DATA: file B pointer set of save slot 1 (same 7 fields). */
#define Save_FileBAddressSet2 (&MEM[0x9D1C])  /* asm:Save_FileBAddressSet2  bank 2 $9D1C; DATA: file B pointer set of save slot 2 (same 7 fields). */
#define ModeFEliminate_TitleTransferBuf (&MEM[0x9D41])  /* asm:ModeFEliminate_TitleTransferBuf  bank 2 $9D41; DATA: PPU transfer record for the screen title at $2064: "ELIMINATION  MODE" between dashes; $1D */
#define ModeERegister_TitlePatch (&MEM[0x9D5E])  /* asm:ModeERegister_TitlePatch  bank 2 $9D5E; DATA: 18 tiles "REGISTER YOUR NAME", written in mode $E over the 17 tiles "ELIMINATION  MODE" and the */
#define ModeERegister_EndOptionPatch (&MEM[0x9D70])  /* asm:ModeERegister_EndOptionPatch  bank 2 $9D70; DATA: 11 tiles "REGISTER" plus 3 spaces, written over "ELIMINATION" of the end option in mode $E. */
#define ModeFEliminate_SlotTemplateTransferBuf (&MEM[0x9D7B])  /* asm:ModeFEliminate_SlotTemplateTransferBuf  bank 2 $9D7B; DATA: PPU transfer records for the 3 slot names ($20CE, $212E, $218E; 8 tiles each, filled in from */
#define ModeERegister_SlotCursorYs (&MEM[0x9DAF])  /* asm:ModeERegister_SlotCursorYs  bank 2 $9DAF; TABLE: Y of the slot cursor sprite; index = CurSaveSlot (0-2 slots, 3 the end option). */
#define ModeERegister_CharMap (&MEM[0x9DB3])  /* asm:ModeERegister_CharMap  bank 2 $9DB3; TABLE: tile code of each character board position; index = CharBoardIndex ($00-$2B). */
#define ModeERegister_NameCharTransferHeaders (&MEM[0x9DDF])  /* asm:ModeERegister_NameCharTransferHeaders  bank 2 $9DDF; TABLE: 3-byte PPU transfer headers (address, length 1) of the first name character of each slot; */
#define ModeFEliminate_BlankNameTransferBufs (&MEM[0x9DE8])  /* asm:ModeFEliminate_BlankNameTransferBufs  bank 2 $9DE8; TABLE: three 5-byte PPU transfer records that blank a slot's 8 name tiles with $24 (mode $F). */
#define ModeERegister_CursorSprites (&MEM[0x9DF7])  /* asm:ModeERegister_CursorSprites  bank 2 $9DF7; DATA: 11 bytes copied to Sprites+1: the slot cursor (tile $F3, attributes $03, X $43) and two */
#define ModeERegister_CharBoardYStepsAndBounds (&MEM[0x9E02])  /* asm:ModeERegister_CharBoardYStepsAndBounds  bank 2 $9E02; TABLE: character board cursor Y movement, two triplets (step, Y that triggers the wrap, Y after the */
#define ModeFEliminate_BlankNameBufEndOffsets (&MEM[0x9E08])  /* asm:ModeFEliminate_BlankNameBufEndOffsets  bank 2 $9E08; TABLE: offset of the last byte of each slot's record in ModeFEliminate_BlankNameTransferBufs; index = slot. */
#define ModeERegister_SlotNameOffsets (&MEM[0x9E0B])  /* asm:ModeERegister_SlotNameOffsets  bank 2 $9E0B; TABLE: offset in SaveSlotNames of each slot's 8-character name; index = slot. */
#define ModeERegister_NameCharHeaderEndOffsets (&MEM[0x9E0E])  /* asm:ModeERegister_NameCharHeaderEndOffsets  bank 2 $9E0E; TABLE: offset of the last byte of each slot's header in ModeERegister_NameCharTransferHeaders. */

/* ---- bank2/register-eliminate-update ---- */
/* asm:ModeERegister_Update  bank 2 $9EF0. Mode $E update: Start on "End" writes the new names to the save
 * files; otherwise runs name entry. */
void ModeERegister_Update(void);  /* clobbers X */
/* asm:ModeFEliminate_Update  bank 2 $9FC5. Mode $F update: Start deletes the chosen slot or, on "End", goes
 * to mode $E; else handles Select. */
void ModeFEliminate_Update(void);  /* clobbers X */
/* asm:ModeERegister_ResetNameInput  bank 2 $9FDE. Clears the name-entry state (CharBoardIndex,
 * IsNameFieldInitialized, NameCharOffset); IN: A = 0. */
void ModeERegister_ResetNameInput(u8 zero /*A*/);
/* asm:ModeFEliminate_DeleteSlot  bank 2 $9FE8. Eliminates the save slot CurSaveSlot: formats file A and
 * blanks the name on screen and in slot info. */
void ModeFEliminate_DeleteSlot(void);  /* clobbers X */

#define ModeERegister_ZeldaNameChars (&MEM[0x9EEB])  /* asm:ModeERegister_ZeldaNameChars  bank 2 $9EEB; TABLE: the name "ZELDA" as 5 character tile codes; compared with the start of a new slot's name. */

/* ---- bank2/register-name-input ---- */
/* asm:ModeERegister_HandleDirections  bank 2 $A011. Reads the held direction buttons for the character
 * board; none held resets the repeat state. */
void ModeERegister_HandleDirections(void);  /* clobbers X */
/* asm:ModeERegister_ResetButtonRepeat  bank 2 $A017. Clears the button hold/repeat state; IN: A = 0. */
void ModeERegister_ResetButtonRepeat(u8 zero /*A*/);
/* asm:ModeERegister_MoveCharBoardCursor  bank 2 $A021. Moves the character-board cursor one step in the held
 * direction, with auto-repeat and wrapping. */
void ModeERegister_MoveCharBoardCursor(u8 direction_bits_held /*A*/);  /* clobbers X */
/* asm:ModeERegister_StepCharBoardCursorY  bank 2 $A0F0. Moves the character-board cursor one row down or up,
 * wrapping at the bottom or top. */
void ModeERegister_StepCharBoardCursorY(u8 triplet /*X*/);  /* clobbers X */
/* asm:ModeERegister_StepCharBoardCursorY_Return  bank 2 $A10A. Shared return of the routines above and
 * below. */
void ModeERegister_StepCharBoardCursorY_Return(void);
/* asm:ModeERegister_HandleAOrB  bank 2 $A10B. Sets up the name field for the chosen slot once, then handles
 * A (type a character) and B (skip). */
void ModeERegister_HandleAOrB(void);  /* clobbers X */

/* ---- bank2/register-cursor-sprites ---- */
/* asm:ModeERegister_SetUpCursorSprites  bank 2 $A18E. Writes the three cursor sprites for modes $E and $F
 * and the starting cursor positions for mode $E. */
void ModeERegister_SetUpCursorSprites(void);
/* asm:ModeERegister_WriteNameCursorSprite  bank 2 $A1C3. Writes the name cursor sprite's Y (blinking; hidden
 * on "End") and X. */
void ModeERegister_WriteNameCursorSprite(void);
/* asm:ModeERegister_SetNameCursorSpriteX  bank 2 $A1D7. Copies the name cursor X (ObjX of object slot 0) to
 * its sprite; also the tail of name entry. */
void ModeERegister_SetNameCursorSpriteX(void);
/* asm:ModeERegister_WriteCharBoardCursorSprite  bank 2 $A1DD. Writes the character-board cursor sprite's Y
 * (blinking; hidden on "End") and X. */
void ModeERegister_WriteCharBoardCursorSprite(void);
/* asm:ModeERegister_FlashCursorY  bank 2 $A1F7. Turns a cursor Y into its sprite Y, hiding the sprite on
 * alternate 8-frame periods. */
u8   ModeERegister_FlashCursorY(u8 cursor_y /*A*/);  /* returns Y */
/* asm:ModeERegister_CycleSlotOnSelect  bank 2 $A204. Modes $E and $F: on Select, moves the slot cursor to
 * the next slot or "End". */
void ModeERegister_CycleSlotOnSelect(void);

/* ---- bank2/mode1-init-save-files ---- */
/* asm:Mode1Menu_Init_Full  bank 2 $A28A. Mode 1 (file select) init: turns video off and runs the init step
 * selected by GameSubmode. */
void Mode1Menu_Init_Full(void);  /* clobbers X */
/* asm:Save_CommitOrRepairFiles  bank 2 $A2A0. For each save slot: commits a valid pending file B to file A,
 * else reformats file A if damaged. */
void Save_CommitOrRepairFiles(void);  /* clobbers X */
/* asm:Save_CalcFileAChecksum  bank 2 $A307. Sums every byte of the current slot's file A into a 16-bit
 * checksum. */
void Save_CalcFileAChecksum(void);
/* asm:Save_AddToFileAChecksum  bank 2 $A351. Adds A to the 16-bit sum at [0E] (high) and [0F] (low); also
 * the tail of the routine above. */
void Save_AddToFileAChecksum(u8 value /*A*/);
/* asm:Save_FormatFileA  bank 2 $A35D. Erases the current slot's file A and its slot info, then stores fresh
 * markers and checksum. */
void Save_FormatFileA(void);  /* clobbers X */
/* asm:Save_StoreFileBChecksumUncommitted  bank 2 $A3C8. Checksums the current slot's file B, stores the sum
 * in Save_FileBChecksums and marks file B uncommitted. */
void Save_StoreFileBChecksumUncommitted(void);
/* asm:Save_CalcFileBChecksum  bank 2 $A3E1. Sums every byte of the current slot's file B into a 16-bit
 * checksum. */
void Save_CalcFileBChecksum(void);
/* asm:Save_AddToFileBChecksum  bank 2 $A42B. Adds A to the 16-bit sum at [CE] (high) and [CF] (low); also
 * the tail of the routine above. */
void Save_AddToFileBChecksum(u8 value /*A*/);
/* asm:Save_FormatFileB  bank 2 $A437. Erases the current slot's file B (name to spaces, the rest to 0) and
 * marks it committed. */
void Save_FormatFileB(void);  /* clobbers X */

#define Mode1Menu_SlotLineTransferBuf (&MEM[0xA254])  /* asm:Mode1Menu_SlotLineTransferBuf  bank 2 $A254; DATA: transfer buffer template for one save slot's menu line: 8 name tiles, tile $62 and 8 heart */
#define Mode1Menu_DeathCountsTransferBuf (&MEM[0xA274])  /* asm:Mode1Menu_DeathCountsTransferBuf  bank 2 $A274; DATA: transfer buffer template for the three death counts: 3 tiles each at $2189, $21E9, $2249. */
#define Mode1Menu_LinkTunicColors (&MEM[0xA287])  /* asm:Mode1Menu_LinkTunicColors  bank 2 $A287; TABLE: Link's tunic colour on the file menu; index = InvRing value (0 none, 1 blue, 2 red). */
#define Mode1Menu_Init_Full_JumpTable (&MEM[0xA292])  /* asm:Mode1Menu_Init_Full_JumpTable  bank 2 $A292; TABLE: mode 1 init handlers; index = GameSubmode (3-5 build the lines of save slots 0-2). */

/* ---- bank2/mode1-slot-tiles ---- */
/* asm:Mode1Menu_Init_Sub1Palettes  bank 2 $A47F. Mode 1 init submode 1: puts each slot's tunic colour in the
 * menu palettes and queues their transfer. */
void Mode1Menu_Init_Sub1Palettes(void);  /* clobbers X */
/* asm:Mode1Menu_Init_Sub2Tiles  bank 2 $A4BD. Mode 1 init submode 2: queues the transfer of tile buffer $14
 * (the file menu's static tiles). */
void Mode1Menu_Init_Sub2Tiles(void);
/* asm:Mode1Menu_Init_Sub3SlotLine  bank 2 $A4C4. Mode 1 init submodes 3-5: builds the menu line (name,
 * hearts) of save slot CurSaveSlot. */
void Mode1Menu_Init_Sub3SlotLine(void);  /* clobbers X */
/* asm:Mode1Menu_Init_Sub6DeathCounts  bank 2 $A51E. Mode 1 init submode 6: writes the death counts, selects
 * the first active slot, starts updating. */
void Mode1Menu_Init_Sub6DeathCounts(void);  /* clobbers X */

/* ---- bank2/mode1-menu-update ---- */
/* asm:Mode1Menu_Update  bank 2 $A591. Mode 1 (file select) update: runs the handler selected by GameSubmode. */
void Mode1Menu_Update(void);  /* clobbers X */
/* asm:Mode1Menu_Update_Sub0Choose  bank 2 $A59A. Mode 1 submode 0: Select moves the cursor to the next
 * enabled choice; Start goes to submode 1. */
void Mode1Menu_Update_Sub0Choose(void);  /* clobbers X */
/* asm:Mode1Menu_Update_Sub1Load  bank 2 $A5DF. Mode 1 submode 1: loads the chosen save slot into the
 * profile, or enters mode $E or $F. */
void Mode1Menu_Update_Sub1Load(void);  /* clobbers X */
/* asm:Mode1Menu_WriteLinkSprites  bank 2 $A638. Draws one Link per save slot down the menu, and a sword
 * beside each slot that is in Q2. */
void Mode1Menu_WriteLinkSprites(void);  /* clobbers X */

#define Mode1Menu_CursorSpriteTriplet (&MEM[0xA589])  /* asm:Mode1Menu_CursorSpriteTriplet  bank 2 $A589; DATA: tile, attributes and X of the menu cursor sprite (heart tile $F3 at X $28). */
#define Mode1Menu_CursorSpriteYs (&MEM[0xA58C])  /* asm:Mode1Menu_CursorSpriteYs  bank 2 $A58C; TABLE: Y of the menu cursor sprite; index = CurSaveSlot (0-2 save slots, 3 Register, 4 Eliminate). */
#define Mode1Menu_Update_JumpTable (&MEM[0xA596])  /* asm:Mode1Menu_Update_JumpTable  bank 2 $A596; TABLE: mode 1 update handlers; index = GameSubmode (0 choose, 1 act on the choice). */

/* ---- bank2/moded-save ---- */
/* asm:ModeDSave_Update  bank 2 $A6AD. Mode $D (save) update: runs the handler selected by GameSubmode. */
void ModeDSave_Update(void);  /* clobbers X */
/* asm:ModeDSave_Update_Sub0BuildFileB  bank 2 $A6B8. Mode $D submode 0: formats file B, copies the profile
 * into it, checksums it, marks it uncommitted. */
void ModeDSave_Update_Sub0BuildFileB(void);  /* clobbers X */
/* asm:ModeDSave_Update_Sub1Commit  bank 2 $A734. Mode $D submode 1: if file B is pending and its checksum
 * matches, copies it over file A. */
void ModeDSave_Update_Sub1Commit(void);  /* clobbers X */
/* asm:Save_CopyFileBToFileA  bank 2 $A764. Copies the current slot's file B over file A and its slot info,
 * then marks file B committed. */
void Save_CopyFileBToFileA(void);  /* clobbers X */
/* asm:ModeDSave_Update_Sub2Leave  bank 2 $A803. Mode $D submode 2: goes to mode 0 submode 1 (the save-file
 * validation pass), still updating. */
void ModeDSave_Update_Sub2Leave(void);
/* asm:Save_FetchSlotNameAddress  bank 2 $A80C. Points [0C:0D] at the current save slot's name in
 * SaveSlotNames. */
void Save_FetchSlotNameAddress(void);
/* asm:Save_StoreSlotHearts  bank 2 $A819. Copies HeartValues and HeartPartial to the current save slot's
 * entry in SaveSlotHearts. */
void Save_StoreSlotHearts(void);

#define Save_SlotHeartsAddrsLo (&MEM[0xA6A1])  /* asm:Save_SlotHeartsAddrsLo  bank 2 $A6A1; TABLE: low bytes of each save slot's entry in SaveSlotHearts; index = save slot. */
#define Save_SlotHeartsAddrsHi (&MEM[0xA6A4])  /* asm:Save_SlotHeartsAddrsHi  bank 2 $A6A4; TABLE: high bytes of each save slot's entry in SaveSlotHearts; index = save slot. */
#define Save_SlotNameAddrsLo (&MEM[0xA6A7])  /* asm:Save_SlotNameAddrsLo  bank 2 $A6A7; TABLE: low bytes of each save slot's 8-character name in SaveSlotNames; index = save slot. */
#define Save_SlotNameAddrsHi (&MEM[0xA6AA])  /* asm:Save_SlotNameAddrsHi  bank 2 $A6AA; TABLE: high bytes of each save slot's 8-character name in SaveSlotNames; index = save slot. */
#define ModeDSave_Update_JumpTable (&MEM[0xA6B2])  /* asm:ModeDSave_Update_JumpTable  bank 2 $A6B2; TABLE: mode $D handlers; index = GameSubmode (0 build file B, 1 commit to file A, 2 leave). */

/* ---- bank2/mode13-ending-init ---- */
/* asm:Mode13WinGame_Init_Full  bank 2 $A900. Mode $13 (win game) init: runs the handler of the current
 * GameSubmode (0-4). */
void Mode13WinGame_Init_Full(void);  /* clobbers X */
/* asm:Mode13WinGame_Init_Sub0Curtain  bank 2 $A90F. Init submode 0: advances the closing curtain; on the
 * frame it finishes, draws Link and Zelda. */
void Mode13WinGame_Init_Sub0Curtain(void);  /* clobbers X */
/* asm:Mode13WinGame_UpdateCurtain  bank 2 $A921. Steps the curtain once ObjTimer and the current song have
 * run out; when done, goes to submode 1. */
void Mode13WinGame_UpdateCurtain(void);  /* clobbers X */
/* asm:Mode13WinGame_Init_Sub1ResetTextbox  bank 2 $A93F. Init submode 1: queues
 * Mode13WinGame_PlayAreaAttrsTransferBuf and resets the textbox position and Zelda's state. */
void Mode13WinGame_Init_Sub1ResetTextbox(void);
/* asm:Mode13WinGame_Init_Sub1_Return  bank 2 $A958. Shared exit of Mode13WinGame_Init_Sub0Curtain and
 * Mode13WinGame_Init_Sub1ResetTextbox. */
void Mode13WinGame_Init_Sub1_Return(void);
/* asm:Mode13WinGame_Init_Sub2ThanksText  bank 2 $A97F. Init submode 2: types Zelda's text; when it is
 * complete, starts a $50 frame delay and advances. */
void Mode13WinGame_Init_Sub2ThanksText(void);  /* clobbers X */
/* asm:Ending_UpdateThanksTextbox  bank 2 $A995. Draws Link and, every 6 frames, writes the next character of
 * Ending_ThanksText to the screen. */
void Ending_UpdateThanksTextbox(void);  /* clobbers X */
/* asm:Ending_UpdateThanksTextbox_Return  bank 2 $A9F4. Shared exit of Ending_UpdateThanksTextbox and
 * Mode13WinGame_Init_Sub3Silence. */
void Ending_UpdateThanksTextbox_Return(void);
/* asm:Mode13WinGame_Init_Sub3Silence  bank 2 $A9F5. Init submode 3: when Zelda's timer (the $50 frame delay)
 * expires, silences all sound and advances. */
void Mode13WinGame_Init_Sub3Silence(void);
/* asm:Mode13WinGame_Init_Sub4BeginUpdate  bank 2 $A9FF. Init submode 4: presets the credits scroll and text
 * counters, ends init, and hides all sprites. */
void Mode13WinGame_Init_Sub4BeginUpdate(void);  /* clobbers X */

#define Mode13WinGame_Init_JumpTable (&MEM[0xA905])  /* asm:Mode13WinGame_Init_JumpTable  bank 2 $A905; TABLE: mode $13 init handlers; index = GameSubmode; value = routine address. */
#define Mode13WinGame_PlayAreaAttrsTransferBuf (&MEM[0xA93A])  /* asm:Mode13WinGame_PlayAreaAttrsTransferBuf  bank 2 $A93A; DATA: transfer record: $28 bytes of $00 (count byte $68 = repeat flag $40 + $28) to the nametable */
#define Ending_ThanksText (&MEM[0xA959])  /* asm:Ending_ThanksText  bank 2 $A959; DATA: Zelda's text, 38 bytes: low 6 bits = tile code ($00-$09 digits, $0A-$23 letters A-Z, $24 */
#define Ending_ThanksCharTransferRecTemplate (&MEM[0xA98D])  /* asm:Ending_ThanksCharTransferRecTemplate  bank 2 $A98D; DATA: transfer record template for one textbox character: address $21A4, count 1, tile $24, end $FF. */
#define Ending_ThanksLineAddrsLo (&MEM[0xA992])  /* asm:Ending_ThanksLineAddrsLo  bank 2 $A992; TABLE: low nametable address byte of a text line's first character; index = 0 line 2, 1 line 3, */

/* ---- bank2/mode13-win-game ---- */
/* asm:Mode13WinGame_Update  bank 2 $AA10. Mode $13 (win game) update: runs the handler of the current
 * GameSubmode (0-4). */
void Mode13WinGame_Update(void);  /* clobbers X */
/* asm:Mode13WinGame_Update_Sub0Flash  bank 2 $AA23. Update submode 0: Link and Zelda hold Triforce pieces
 * until ItemLiftTimer = $C0; flashes from $40. */
void Mode13WinGame_Update_Sub0Flash(void);  /* clobbers X */
/* asm:Ending_DrawLinkZeldaTriforces  bank 2 $AA62. Draws Link and Zelda, each with a Triforce piece (item
 * $1B) $10 pixels above. */
void Ending_DrawLinkZeldaTriforces(void);  /* clobbers X */
/* asm:Mode13WinGame_Update_Sub1PeaceText  bank 2 $AAA9. Update submodes 1 and 2: draws the pair, types the
 * peace text (submode 1 only), ends on the timer. */
void Mode13WinGame_Update_Sub1PeaceText(void);  /* clobbers X */
/* asm:Ending_UpdatePeaceTextbox  bank 2 $AB3C. Every 8th frame writes the next Ending_PeaceText character to
 * the screen; at $FF goes to submode 2. */
void Ending_UpdatePeaceTextbox(void);
/* asm:Ending_UpdatePeaceTextbox_Return  bank 2 $AB7E. Shared exit of Ending_UpdatePeaceTextbox and
 * Mode13WinGame_Update_Sub4WaitStart. */
void Ending_UpdatePeaceTextbox_Return(void);
/* asm:Mode13WinGame_Update_Sub4WaitStart  bank 2 $AB7F. Update submode 4: draws the Triforce of Power and
 * Ganon's ashes; Start saves and begins Q2. */
void Mode13WinGame_Update_Sub4WaitStart(void);  /* clobbers X */
/* asm:Ending_DrawAshPile  bank 2 $ABB8. Draws the ash pile (frame $0B, not mirrored) for the object in slot
 * X. */
void Ending_DrawAshPile(u8 obj_index /*X*/);  /* clobbers X */

#define Mode13WinGame_Update_JumpTable (&MEM[0xAA15])  /* asm:Mode13WinGame_Update_JumpTable  bank 2 $AA15; TABLE: mode $13 update handlers; index = GameSubmode; value = routine address (1 and 2 share one). */
#define Ending_FlashColors (&MEM[0xAA1F])  /* asm:Ending_FlashColors  bank 2 $AA1F; TABLE: background colours of the ending flash; index = ItemLiftTimer AND 3; value = NES colour. */
#define Ending_PeaceCharTransferRecTemplate (&MEM[0xAACE])  /* asm:Ending_PeaceCharTransferRecTemplate  bank 2 $AACE; DATA: transfer record template for one text character: address $22A4, count 1, tile $24, end $FF. */
#define Ending_PeaceCharAddrsLo (&MEM[0xAAD3])  /* asm:Ending_PeaceCharAddrsLo  bank 2 $AAD3; TABLE: low nametable address byte of each character; index = position in Ending_PeaceText (0-51); the */
#define Ending_PeaceText (&MEM[0xAB07])  /* asm:Ending_PeaceText  bank 2 $AB07; DATA: the peace text, 52 tile codes then $FF: "FINALLY," / "PEACE RETURNS TO HYRULE." / */

/* ---- bank2/credits ---- */
/* asm:Mode13WinGame_Update_Sub3Credits  bank 2 $ABC4. Update submode 3: scrolls the credits 0.5 pixel per
 * frame and draws a row per 8 pixels. */
void Mode13WinGame_Update_Sub3Credits(void);  /* clobbers X */
/* asm:Credits_DrawRow  bank 2 $AE13. Builds the transfer records for the next credits tile row: bricks, text
 * line, attributes. */
void Credits_DrawRow(void);  /* clobbers X */

#define Credits_LastScreens (&MEM[0xABC0])  /* asm:Credits_LastScreens  bank 2 $ABC0; TABLE: count of whole screens scrolled at which the credits end; index = 0 Q1, 1 Q2. */
#define Credits_LastVScrolls (&MEM[0xABC2])  /* asm:Credits_LastVScrolls  bank 2 $ABC2; TABLE: CurVScroll within that last screen at which the credits end; index = 0 Q1, 1 Q2; pixels. */
#define Credits_PageVramAddrsHi (&MEM[0xAC16])  /* asm:Credits_PageVramAddrsHi  bank 2 $AC16; TABLE: high nametable address byte of a page of 8 tile rows; index = CreditsVramPage (0-$B). */
#define Credits_PageTextMasks (&MEM[0xAC22])  /* asm:Credits_PageTextMasks  bank 2 $AC22; TABLE: which rows of a page take a text line; index = CreditsVramPage; bit 7 = row 0 .. bit 0 = row 7. */
#define Credits_TextAddrsLo (&MEM[0xAC2E])  /* asm:Credits_TextAddrsLo  bank 2 $AC2E; TABLE: low address byte of each credits text line record; index = CreditsLineIndex ($00-$16). */
#define Credits_TextAddrsHi (&MEM[0xAC45])  /* asm:Credits_TextAddrsHi  bank 2 $AC45; TABLE: high address byte of each credits text line record; index = CreditsLineIndex ($00-$16). */
#define Credits_TextLines (&MEM[0xAC5C])  /* asm:Credits_TextLines  bank 2 $AC5C; DATA: credits text line records: character count, starting column, then that many tile codes. */
#define Credits_RowAttrs (&MEM[0xADFA])  /* asm:Credits_RowAttrs  bank 2 $ADFA; TABLE: attribute byte for the middle 6 blocks of an attribute row; index = CreditsRow / 4. */

/* ---- bank2/second-quest-bank-stub ---- */
/* asm:Profile_SwitchToSecondQuest  bank 2 $AF5A. Resets the active profile for a new game in Q2: clears
 * world flags and items, 3 hearts, 8 bombs max. */
void Profile_SwitchToSecondQuest(void);  /* clobbers X */
/* asm:Mmc1_SwitchBank_Bank2  bank 2 $BFAC. Switches the PRG bank at $8000-$BFFF to bank A (5 serial writes
 * to MMC1 register $E000). */
void Mmc1_SwitchBank_Bank2(u8 bank_number /*A*/);

#define Quest_WorldFlagBlockAddrs (&MEM[0xAF54])  /* asm:Quest_WorldFlagBlockAddrs  bank 2 $AF54; TABLE: start addresses (low, high) of the three $80-byte world flag blocks: $067F, $06FF, $077F. */

/* ---- bank3/level-pattern-blocks ---- */
/* asm:Chr_TransferLevelPatterns  bank 3 $8044. Copies the current level's pattern blocks into CHR RAM: 2 on
 * the overworld, 4 in a dungeon. */
void Chr_TransferLevelPatterns(void);  /* clobbers X */
/* asm:Chr_ResetPatternBlockIndex  bank 3 $805E. Sets PatternBlockIndex to 0; also the end of the overworld
 * loop above and of the dungeon path below. */
void Chr_ResetPatternBlockIndex(void);
/* asm:Chr_TransferLevelPatternsUW  bank 3 $8064. Dungeon path: copies the two common dungeon blocks, then
 * the level's monster and boss sprite blocks. */
void Chr_TransferLevelPatternsUW(void);  /* clobbers X */
/* asm:Chr_FetchCommonPatternAddrUW  bank 3 $8080. Fetches the address of common dungeon pattern block
 * PatternBlockIndex (0 or 1). */
void Chr_FetchCommonPatternAddrUW(void);  /* clobbers X */
/* asm:Chr_FetchPatternAddrAndSizeOW  bank 3 $8091. Fetches the address and size of overworld pattern block
 * PatternBlockIndex (0 or 1). */
void Chr_FetchPatternAddrAndSizeOW(void);  /* clobbers X */
/* asm:Chr_FetchLevelMonsterPatternAddr  bank 3 $80AC. Fetches the address of the current level's monster
 * sprite pattern block. */
void Chr_FetchLevelMonsterPatternAddr(void);  /* clobbers X */
/* asm:Chr_FetchLevelBossPatternAddr  bank 3 $80BC. Fetches the address of the current level's boss sprite
 * pattern block. */
void Chr_FetchLevelBossPatternAddr(void);  /* clobbers X */
/* asm:Chr_FetchSizeAndTransferPatternUW  bank 3 $80CC. Fetches the size of dungeon pattern block
 * PatternBlockIndex, then falls through to copy it. */
void Chr_FetchSizeAndTransferPatternUW(void);  /* clobbers X */
/* asm:Chr_TransferPatternBlock_Bank3  bank 3 $80DC. Copies one pattern block from ROM to the PPU address of
 * entry PatternBlockIndex, then advances it. */
void Chr_TransferPatternBlock_Bank3(void);  /* clobbers X */

#define Chr_LevelMonsterPatternAddrs (&MEM[0x8000])  /* asm:Chr_LevelMonsterPatternAddrs  bank 3 $8000; TABLE: address of the dungeon monster sprite pattern block ($0220 bytes, PPU $09E0) for each level; */
#define Chr_LevelBossPatternAddrs (&MEM[0x8014])  /* asm:Chr_LevelBossPatternAddrs  bank 3 $8014; TABLE: address of the boss sprite pattern block ($0400 bytes, PPU $0C00) for each level; */
#define Chr_CommonPatternAddrsUW (&MEM[0x8028])  /* asm:Chr_CommonPatternAddrsUW  bank 3 $8028; TABLE: addresses of the two pattern blocks every dungeon uses; index = PatternBlockIndex (0 */
#define Chr_LevelPatternAddrsOW (&MEM[0x802C])  /* asm:Chr_LevelPatternAddrsOW  bank 3 $802C; TABLE: addresses of the two overworld pattern blocks; index = PatternBlockIndex (0 background, */
#define Chr_LevelPatternPpuAddrs (&MEM[0x8030])  /* asm:Chr_LevelPatternPpuAddrs  bank 3 $8030; TABLE: destination PPU address of each pattern block; index = PatternBlockIndex; value = PPU address, */
#define Chr_LevelPatternPpuAddrsExtra (&MEM[0x8034])  /* asm:Chr_LevelPatternPpuAddrsExtra  bank 3 $8034; TABLE: continuation of Chr_LevelPatternPpuAddrs for PatternBlockIndex 2 (level monster sprites) and 3 */
#define Chr_LevelPatternSizesOW (&MEM[0x8038])  /* asm:Chr_LevelPatternSizesOW  bank 3 $8038; TABLE: sizes of the two overworld pattern blocks; index = PatternBlockIndex; value = byte count, */
#define Chr_LevelPatternSizesUW (&MEM[0x803C])  /* asm:Chr_LevelPatternSizesUW  bank 3 $803C; TABLE: sizes of the four dungeon pattern blocks; index = PatternBlockIndex (0 background, 1 common */
#define Chr_PatternsUWBackground (&MEM[0x811B])  /* asm:Chr_PatternsUWBackground  bank 3 $811B; DATA: dungeon background patterns, $0820 bytes (130 tiles of 16 bytes), copied to PPU $1700. */
#define Chr_PatternsOWBackground (&MEM[0x893B])  /* asm:Chr_PatternsOWBackground  bank 3 $893B; DATA: overworld background patterns, $0820 bytes (130 tiles), copied to PPU $1700. */
#define Chr_PatternsOWSprites (&MEM[0x915B])  /* asm:Chr_PatternsOWSprites  bank 3 $915B; DATA: overworld sprite patterns, $0720 bytes (114 tiles), copied to PPU $08E0. */
#define Chr_PatternsUWMonsters358 (&MEM[0x987B])  /* asm:Chr_PatternsUWMonsters358  bank 3 $987B; DATA: dungeon monster sprite patterns for levels 3, 5 and 8, $0220 bytes (34 tiles), copied to $09E0. */
#define Chr_PatternsUWMonsters469 (&MEM[0x9A9B])  /* asm:Chr_PatternsUWMonsters469  bank 3 $9A9B; DATA: dungeon monster sprite patterns for levels 4, 6 and 9, $0220 bytes (34 tiles), copied to $09E0. */
#define Chr_PatternsUWSpritesCommon (&MEM[0x9CBB])  /* asm:Chr_PatternsUWSpritesCommon  bank 3 $9CBB; DATA: sprite patterns common to all dungeons, $0100 bytes (16 tiles), copied to PPU $08E0. */
#define Chr_PatternsUWMonsters127 (&MEM[0x9DBB])  /* asm:Chr_PatternsUWMonsters127  bank 3 $9DBB; DATA: dungeon monster sprite patterns for levels 1, 2 and 7, $0220 bytes (34 tiles), copied to $09E0. */
#define Chr_PatternsUWBoss1257 (&MEM[0x9FDB])  /* asm:Chr_PatternsUWBoss1257  bank 3 $9FDB; DATA: boss sprite patterns for levels 1, 2, 5 and 7, $0400 bytes (64 tiles), copied to PPU $0C00. */
#define Chr_PatternsUWBoss3468 (&MEM[0xA3DB])  /* asm:Chr_PatternsUWBoss3468  bank 3 $A3DB; DATA: boss sprite patterns for levels 3, 4, 6 and 8, $0400 bytes (64 tiles), copied to PPU $0C00. */
#define Chr_PatternsUWBoss9 (&MEM[0xA7DB])  /* asm:Chr_PatternsUWBoss9  bank 3 $A7DB; DATA: boss sprite patterns for level 9, $0400 bytes (64 tiles), copied to PPU $0C00. */

/* ---- bank4/walker-wanderer-common ---- */
/* asm:Sample_PlayBossHitCryIfHit  bank 4 $8000. Starts the boss cry sample on the frame a boss has just been
 * hit. */
void Sample_PlayBossHitCryIfHit(u8 boss_index /*X*/);
/* asm:Sample_PlayBossDeathCryIfDying  bank 4 $800D. Plays the boss death cry when the object is dying
 * (ObjMetastate <> 0). */
void Sample_PlayBossDeathCryIfDying(u8 boss_index /*X*/);
/* asm:MonsterShot_Init  bank 4 $8015. Init for monster shot types $53 and $55-$5A: q-speed $C0, and the shot
 * updates at once. */
void MonsterShot_Init(u8 shot_index /*X*/);
/* asm:MonsterShot_InitType54  bank 4 $8019. Init for shot type $54: as MonsterShot_Init, but q-speed $E0
 * (3.5 pixels a frame). */
void MonsterShot_InitType54(u8 shot_index /*X*/);
/* asm:Unused_Walker_InitWithTimer80  bank 4 $8021. Dead code (nothing refers to it): sets the object timer
 * to $80 frames, then falls into Walker_Init. */
void Unused_Walker_InitWithTimer80(u8 walker_index /*X*/);
/* asm:Walker_Init  bank 4 $8025. Init for walking monsters: chooses the first facing direction, unless one
 * is already set. */
void Walker_Init(u8 walker_index /*X*/);
/* asm:StandingFire_Update  bank 4 $804F. Standing fire (type $40): hurts Link on contact, animates and draws
 * the flame. */
void StandingFire_Update(u8 fire_index /*X*/);  /* clobbers X */
/* asm:Wanderer_Update  bank 4 $806E. Wanderer update: knockback if shoved; nothing with the clock or while
 * stunned; else move and turn. */
u8   Wanderer_Update(u8 turn_rate /*A*/, u8 wanderer_index /*X*/);  /* returns X */
/* asm:Unused_Wanderer_SetTurnRateByType  bank 4 $8082. Dead code (nothing refers to it): a wanderer entry
 * with turn rate $70 for type $05, else $A0. */
void Unused_Wanderer_SetTurnRateByType(u8 wanderer_index /*X*/);  /* clobbers X */
/* asm:Wanderer_MoveAndTurn  bank 4 $8094. Moves a wanderer one frame and, on a grid point, chooses its next
 * facing direction. */
u8   Wanderer_MoveAndTurn(u8 wanderer_index /*X*/);  /* returns X */
/* asm:Wanderer_Return  bank 4 $80A3. Shared exit of the wanderer routines above and below. */
void Wanderer_Return(void);

/* ---- bank4/goriya ---- */
/* asm:Goriya_Update  bank 4 $8119. Moves a Goriya (also Lynel, Armos) and on a grid point turns it toward a
 * near chase target. */
void Goriya_Update(u8 goriya_index /*X*/);
/* asm:Walker_SetInputDirAndTryThrowBoomerang  bank 4 $8190. Sets a walking monster's input direction to its
 * facing; a Goriya may then throw its boomerang. */
void Walker_SetInputDirAndTryThrowBoomerang(u8 walker_index /*X*/);

/* ---- bank4/push-block ---- */
/* asm:PushBlock_Update  bank 4 $81F7. Push block (type $68) update: dispatches on the low 2 bits of its
 * state. */
void PushBlock_Update(u8 block_index /*X*/);  /* clobbers X */
/* asm:PushBlock_State0Idle  bank 4 $8204. Push block state 0: counts the frames Link pushes it and starts it
 * sliding after $10 frames. */
void PushBlock_State0Idle(u8 block_index /*X*/);  /* clobbers X */
/* asm:PushBlock_Draw  bank 4 $8253. Draws the push block as sprites (frame image 0) at the object's X and Y
 * - 1. */
u8   PushBlock_Draw(u8 block_index /*X*/);  /* returns X */
/* asm:PushBlock_ResetPushTimer  bank 4 $825D. Sets the push timer to 0: Link is not pushing on this frame. */
void PushBlock_ResetPushTimer(u8 block_index /*X*/);
/* asm:PushBlock_State0Idle_Return  bank 4 $8262. Shared exit of PushBlock_State0Idle. */
void PushBlock_State0Idle_Return(void);
/* asm:PushBlock_State1Moving  bank 4 $8263. Push block state 1: slides the block; after $10 pixels turns it
 * back into tiles and flags it. */
void PushBlock_State1Moving(u8 block_index /*X*/);  /* clobbers X */
/* asm:PushBlock_State2Done  bank 4 $8289. Push block state 2: finished, nothing to do. Also the exit of
 * PushBlock_State1Moving. */
void PushBlock_State2Done(void);
/* asm:Sprite_HideOverLink  bank 4 $828A. Hides sprite records $10 and $11, the pair used to draw a monster
 * in front of Link. */
void Sprite_HideOverLink(void);
/* asm:Sprite_DrawObjNotMirroredOverLink  bank 4 $8293. Draws an object into sprite records $10 and $11 (in
 * front of Link), flippable by [0F]. */
void Sprite_DrawObjNotMirroredOverLink(u8 frame_image /*A*/, u8 obj_index /*X*/);  /* clobbers X */
/* asm:Sprite_DrawObjMirroredOverLink  bank 4 $8297. Draws an object into sprite records $10 and $11 (in
 * front of Link), right half mirroring the left. */
u8   Sprite_DrawObjMirroredOverLink(u8 frame_image /*A*/, u8 obj_index /*X*/);  /* returns X */

#define PushBlock_PushDirs (&MEM[0x81F3])  /* asm:PushBlock_PushDirs  bank 4 $81F3; TABLE: direction Link must hold to push the block; index = where Link stands relative to the */
#define PushBlock_Update_JumpTable (&MEM[0x81FE])  /* asm:PushBlock_Update_JumpTable  bank 4 $81FE; TABLE: push block state handlers; index = ObjState AND 3; value = routine address. */

/* ---- bank4/monster-shots-fireballs ---- */
/* asm:Fireball_Shoot  bank 4 $82AF. Creates a fireball object of the given type 4 pixels right of the
 * shooter. */
void Fireball_Shoot(u8 fireball_type /*A*/, u8 *shooter_index /*X in-out*/, u8 *new_index /*Y*/);
/* asm:MonsterShot_Update  bank 4 $82D7. Updates a straight-flying monster shot: types $53, $54, $57, $58,
 * $59 and $5A. */
void MonsterShot_Update(u8 shot_index /*X*/);  /* clobbers X */
/* asm:MonsterShot_Draw  bank 4 $8305. Draws a monster shot according to its type; also the draw step of
 * fireballs and bouncing shots. */
void MonsterShot_Draw(u8 shot_index /*X*/);  /* clobbers X */
/* asm:MonsterShot_Destroy  bank 4 $833B. Destroys a monster shot; MonsterShotCount is decremented unless it
 * is a fireball ($55, $56). */
void MonsterShot_Destroy(u8 shot_index /*X*/);
/* asm:MonsterShot_DestroyCounted  bank 4 $8346. Destroys a counted shot (also monster arrows and
 * boomerangs): decrements MonsterShotCount first. */
void MonsterShot_DestroyCounted(u8 shot_index /*X*/);
/* asm:MonsterShot_Bounce  bank 4 $834C. Moves a shot that Link's shield blocked: 2 pixels per frame the way
 * Link faced, for $10 frames. */
void MonsterShot_Bounce(u8 shot_index /*X*/);  /* clobbers X */
/* asm:MonsterShot_CheckLinkCollision  bank 4 $8371. Tests a shot against Link and starts its bounce (state
 * $30) when it touched him. */
void MonsterShot_CheckLinkCollision(u8 shot_index /*X*/);
/* asm:Fireball_Update  bank 4 $8399. Updates a fireball (types $55, $56): aims at Link once, holds still,
 * then flies straight. */
void Fireball_Update(u8 fireball_index /*X*/);  /* clobbers X */
/* asm:Fireball_MoveOneAxis  bank 4 $8407. Moves a fireball along one axis with that axis's own q-speed and
 * position fraction. */
u8   Fireball_MoveOneAxis(u8 qspeed /*A*/, u8 fireball_index /*X*/, u8 position_fraction /*Y*/);

#define MonsterShot_BounceStepsX (&MEM[0x82D1])  /* asm:MonsterShot_BounceStepsX  bank 4 $82D1; TABLE: X step per frame of a bouncing shot; index = reverse direction index of Link's facing */
#define MonsterShot_BounceStepsY (&MEM[0x82D3])  /* asm:MonsterShot_BounceStepsY  bank 4 $82D3; TABLE: Y step per frame of a bouncing shot; same index; value = signed pixels. */
#define Fireball_QSpeedsX (&MEM[0x8388])  /* asm:Fireball_QSpeedsX  bank 4 $8388; TABLE: fireball horizontal q-speed; index = aim index 0-8 from Dir_CalcAimSpeedIndex (0 = along */
#define Fireball_QSpeedsY (&MEM[0x8390])  /* asm:Fireball_QSpeedsY  bank 4 $8390; TABLE: fireball vertical q-speed; same index; value = q-speed ($70 = 1.75, $50 = 1.25 px/frame). */

/* ---- bank4/bubble-keese ---- */
/* asm:Bubble_Init  bank 4 $8415. Initializes a Bubble (types $2B-$2D): q-speed $40 (1 px/frame), then the
 * walker init. */
void Bubble_Init(u8 bubble_index /*X*/);
/* asm:Keese_InitBlue  bank 4 $841D. Initializes a Blue Keese (type $1B): random 8-way direction, speed $1F,
 * top speed $C0. */
void Keese_InitBlue(u8 keese_index /*X*/);
/* asm:Keese_InitRedOrBlack  bank 4 $8435. Initializes a Red or Black Keese (types $1C, $1D): as the blue
 * one, but start speed $7F. */
void Keese_InitRedOrBlack(u8 keese_index /*X*/);
/* asm:Bubble_Update  bank 4 $843E. Updates a Bubble: wanders, draws itself, and blocks or unblocks Link's
 * sword when it touches him. */
void Bubble_Update(u8 bubble_index /*X*/);  /* clobbers X */
/* asm:Obj_AnimateAndDrawCommon  bank 4 $8476. Advances the object's two-frame animation and draws frame
 * image 0, flipped on its second frame. */
u8   Obj_AnimateAndDrawCommon(u8 frames_per_image /*A*/, u8 obj_index /*X*/);  /* returns X */
/* asm:Keese_Update  bank 4 $8481. Updates a Keese (types $1B-$1D): flight state, movement, wing animation,
 * collisions. */
void Keese_Update(u8 keese_index /*X*/);  /* clobbers X */
/* asm:Keese_ControlFlight  bank 4 $84A1. Runs the Keese's current flight state handler. */
void Keese_ControlFlight(u8 keese_index /*X*/);
/* asm:Flyer_KeeseDecideState  bank 4 $84B3. Keese flight state 1: picks the next state from Random+1,X and
 * loads 6 turns. */
void Flyer_KeeseDecideState(u8 keese_index /*X*/);
/* asm:Flyer_SetStateAndTurns  bank 4 $84C1. Sets the flying state from Y and the turn counter to 6 (also
 * used by the flying Gleeok head). */
void Flyer_SetStateAndTurns(u8 flyer_index /*X*/, u8 flying_state /*Y*/);

#define Keese_ControlFlight_JumpTable (&MEM[0x84A7])  /* asm:Keese_ControlFlight_JumpTable  bank 4 $84A7; TABLE: Keese flight state handlers; index = Flyer_ObjFlyingState. */

/* ---- bank4/zol-gel ---- */
/* asm:Zol_Update  bank 4 $84CB. Updates a Zol (type $13): runs its state, tests collisions (state 0 only)
 * and draws it. */
void Zol_Update(u8 zol_index /*X*/);  /* clobbers X */
/* asm:Zol_UpdateState  bank 4 $84E1. Runs the Zol's state handler: 0 wander, 1 slide after a hit, 2 split. */
u8   Zol_UpdateState(u8 zol_index /*X*/);  /* returns X */
/* asm:Zol_State0Wander  bank 4 $84EC. Zol state 0: walks with pauses at q-speed $18 (0.375 px/frame). */
u8   Zol_State0Wander(u8 zol_index /*X*/);  /* returns X */
/* asm:Zol_State1Slide  bank 4 $84F1. Zol state 1: slides straight at q-speed $FF until a tile or the room
 * boundary blocks it. */
void Zol_State1Slide(u8 zol_index /*X*/);
/* asm:Zol_State2Split  bank 4 $84F9. Zol state 2: destroys the Zol and creates two child Gels facing
 * opposite ways. */
void Zol_State2Split(u8 zol_index /*X*/);
/* asm:Zol_CreateChildGel  bank 4 $8519. Creates one child Gel (type $14) at the Zol's position, in state 0. */
u8   Zol_CreateChildGel(u8 zol_index /*X*/);  /* returns Y: gel_index */
/* asm:Zol_CheckCollisions  bank 4 $852C. Tests a wandering Zol against Link and his weapons and starts the
 * split when it was hit. */
u8   Zol_CheckCollisions(u8 zol_index /*X*/);  /* returns X */
/* asm:Gel_Init  bank 4 $8561. Initializes a Gel placed by the room (type $15): state 2 (wander), then the
 * walker init. */
void Gel_Init(u8 gel_index /*X*/);
/* asm:Gel_Update  bank 4 $8568. Updates a Gel (types $14, $15): moves, tests collisions in every state, and
 * draws it. */
void Gel_Update(u8 gel_index /*X*/);  /* clobbers X */
/* asm:Gel_Move  bank 4 $858F. Moves a Gel by state: 0 set up the dash, 1 dash away from the split, 2 wander
 * with pauses. */
u8   Gel_Move(u8 gel_index /*X*/);  /* returns X */
/* asm:Zol_WalkAndPause  bank 4 $85C8. Walks a Zol or Gel one grid square at a time as a wanderer, with a
 * random pause at each square. */
u8   Zol_WalkAndPause(u8 qspeed /*A*/, u8 walker_index /*X*/);  /* returns X */
/* asm:Gel_MoveSplitting  bank 4 $85FE. Moves a struck Zol or a new child Gel straight ahead at q-speed $FF
 * (about 4 px/frame). */
bool Gel_MoveSplitting(u8 obj_index /*X*/);
/* asm:Gel_CheckCollisions  bank 4 $8629. Runs the common monster collision test (Link's weapons, then Link)
 * for a Zol or Gel. */
u8   Gel_CheckCollisions(u8 obj_index /*X*/);  /* returns X */

#define Zol_UpdateState_JumpTable (&MEM[0x84E6])  /* asm:Zol_UpdateState_JumpTable  bank 4 $84E6; TABLE: Zol state handlers; index = ObjState. */
#define Zol_PauseTimes (&MEM[0x85F6])  /* asm:Zol_PauseTimes  bank 4 $85F6; TABLE: pause at a grid point; index = (Random,X AND 3), +4 for a Gel; value = frames in ObjTimer */

/* ---- bank4/statues ---- */
/* asm:Statue_Update  bank 4 $8650. Counts down each statue's timer and shoots a fireball (type $55) at Link
 * from statues that are due. */
void Statue_Update(void);  /* clobbers X */

#define Statue_RoomLayoutIds (&MEM[0x8634])  /* asm:Statue_RoomLayoutIds  bank 4 $8634; TABLE: room layout ids (Room_GetUniqueRoomId) whose statues shoot; index = fireball pattern; value = layout id. */
#define Statue_FireballCountsMinus1 (&MEM[0x8636])  /* asm:Statue_FireballCountsMinus1  bank 4 $8636; TABLE: number of fireball sources minus 1; index = fireball pattern (0, 1, 2); value = last statue number. */
#define Statue_FireballStartTimes (&MEM[0x8639])  /* asm:Statue_FireballStartTimes  bank 4 $8639; TABLE: reload values for Statue_FireballTimers; index = Random,X AND 3; value = frames. */
#define Statue_PatternBasePositionIndexes (&MEM[0x863D])  /* asm:Statue_PatternBasePositionIndexes  bank 4 $863D; TABLE: where each pattern's coordinates start in Statue_FireballXs/StatueYs; index = fireball pattern; value = index. */
#define Statue_FireballXs (&MEM[0x8640])  /* asm:Statue_FireballXs  bank 4 $8640; TABLE: X where a fireball starts; index = pattern base + statue number; value = pixels. */
#define Statue_FireballYs (&MEM[0x8648])  /* asm:Statue_FireballYs  bank 4 $8648; TABLE: Y where a fireball starts; index = pattern base + statue number; value = pixels. */

/* ---- bank4/zora-ow-inits ---- */
/* asm:Zora_TrySpawn  bank 4 $86E0. Creates the room's Zora (type $11) on a random water tile when the room
 * allows one and none exists. */
void Zora_TrySpawn(void);  /* clobbers X */
/* asm:Boulder_InitSpawner  bank 4 $8737. Init of the boulder spawner (type $1F): zeroes the boulder count,
 * then inits like a Boulder. */
void Boulder_InitSpawner(u8 obj_index /*X*/);
/* asm:Boulder_Init  bank 4 $873C. Init of a Boulder (type $20): no spawn cloud, then a random direction and
 * delay as for a Tektite. */
void Boulder_Init(u8 obj_index /*X*/);
/* asm:Tektite_Init  bank 4 $873F. Init of a Tektite (types $0D, $0E): random starting direction and a first
 * delay of 4-$28 frames. */
void Tektite_Init(u8 obj_index /*X*/);
/* asm:Leever_Init  bank 4 $874E. Init of a Leever (types $0F blue, $10 red): no spawn cloud; then as a slow
 * Octorok. */
void Leever_Init(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Octorok_InitSlowOrGhini  bank 4 $8755. Init of a slow Octorok (types $07, $09) or a Ghini (type $21):
 * q-speed $20 (0.5 pixels a frame). */
void Octorok_InitSlowOrGhini(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Octorok_InitFast  bank 4 $8759. Init of a fast Octorok (types $08, $0A): q-speed $30; its tail sets
 * timer, state and facing. */
void Octorok_InitFast(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Peahat_Init  bank 4 $8775. Init of a Peahat (type $1A): no spawn cloud, facing up, flyer state reset,
 * slow start. */
void Peahat_Init(u8 obj_index /*X*/);
/* asm:Flyer_FinishInit  bank 4 $877C. Finishes a flyer's init: clears its flight fields, top speed $A0,
 * starting speed $1F. */
void Flyer_FinishInit(u8 obj_index /*X*/);
/* asm:PondFairy_Init  bank 4 $878A. Init of the pond fairy (type $2F): requests square-1 tune $08 and places
 * it at ($78, $7D). */
void PondFairy_Init(u8 obj_index /*X*/);
/* asm:PondFairy_Init_Return  bank 4 $8797. Shared RTS of PondFairy_Init and Zora_Update. */
void PondFairy_Init_Return(void);
/* asm:Zora_Update  bank 4 $8798. Updates the Zora: runs the burrower state cycle, shoots one fireball per
 * surfacing, removes it on dive. */
void Zora_Update(u8 zora_index /*X*/);  /* clobbers X */

#define Tektite_StartDirs (&MEM[0x8733])  /* asm:Tektite_StartDirs  bank 4 $8733; TABLE: starting directions of a Tektite or Boulder; index = Random+1,X AND 3; value = direction bits. */

/* ---- bank4/moblin-lynel-shooting ---- */
/* asm:Moblin_Update  bank 4 $87BF. Updates a Moblin (types $03, $04): wanders toward Link with turn rate $A0
 * and shoots arrows. */
void Moblin_Update(u8 moblin_index /*X*/);  /* clobbers X */
/* asm:Lynel_Update  bank 4 $87CC. Updates a Lynel (types $01, $02): moves and aims with the Goriya routine
 * and shoots sword shots. */
void Lynel_Update(u8 lynel_index /*X*/);
/* asm:Shooter_RunShootTimer  bank 4 $87D3. Runs a walking shooter's shoot timer: stop for $30 frames, fire
 * at $10, and set its q-speed. */
void Shooter_RunShootTimer(u8 walk_qspeed /*A*/, u8 shooter_index /*X*/, u8 shot_type /*Y*/);
/* asm:Shooter_ShootAndSetTimer  bank 4 $8832. Shoots through Shooter_ShootIfWanted and, on success, sets the
 * shooter's object timer to $80. */
bool Shooter_ShootAndSetTimer(u8 shot_type /*A*/, u8 shooter_index /*X*/);
/* asm:Shooter_ShootAndSetTimer_Return  bank 4 $883E. Shared RTS of Shooter_ShootAndSetTimer and
 * MonsterArrow_Update. */
void Shooter_ShootAndSetTimer_Return(void);
/* asm:MonsterArrow_Update  bank 4 $883F. Updates a monster's arrow (type $5B): flies at 2 pixels a frame,
 * sparks out, or bounces off the shield. */
void MonsterArrow_Update(u8 arrow_index /*X*/);  /* clobbers X */

/* ---- bank4/tektite-boulder ---- */
/* asm:Boulder_UpdateSpawner  bank 4 $8886. Updates the boulder spawner (type $1F): makes a new Boulder
 * whenever its timer runs out. */
void Boulder_UpdateSpawner(u8 spawner_index /*X*/);  /* clobbers X */
/* asm:Jumper_Update  bank 4 $88F8. Updates a Tektite (types $0D, $0E) or a Boulder (type $20): wait on the
 * ground, then jump. */
void Jumper_Update(u8 jumper_index /*X*/);  /* clobbers X */
/* asm:Jumper_AnimateAndCheckCollisions  bank 4 $89CB. Draws a Tektite or a Boulder and checks its
 * collisions; destroys a Boulder at the bottom of the screen. */
void Jumper_AnimateAndCheckCollisions(u8 jumper_index /*X*/);  /* clobbers X */
/* asm:Jumper_GetKind  bank 4 $8A03. Gets the kind of jumper an object is, which indexes the jumper tables. */
u8   Jumper_GetKind(u8 jumper_index /*X*/);  /* returns Y: kind */
/* asm:Jumper_GetKind_Return  bank 4 $8A10. Shared exit of Jumper_AnimateAndCheckCollisions and
 * Jumper_GetKind. */
void Jumper_GetKind_Return(void);
/* asm:Jumper_PointBoulderDownward  bank 4 $8A11. Makes a Boulder (type $20) point down: keeps the horizontal
 * bits of ObjDir and sets down (4). */
void Jumper_PointBoulderDownward(u8 jumper_index /*X*/);
/* asm:Jumper_MoveY  bank 4 $8A21. Moves a jumper vertically by its speed, then adds gravity to the speed and
 * caps the falling speed. */
void Jumper_MoveY(u8 acceleration /*A*/, u8 jumper_index /*X*/, u8 speed_cap /*Y*/, bool carry_in /*C*/);
/* asm:Jumper_ResetSpeedFracY  bank 4 $8A4D. Clears a jumper's vertical speed fraction; also the tail of
 * Jumper_MoveY. */
void Jumper_ResetSpeedFracY(u8 jumper_index /*X*/);
/* asm:Jumper_MoveY_Return  bank 4 $8A52. Shared exit of Jumper_MoveY. */
void Jumper_MoveY_Return(void);

#define Jumper_TargetYOffsets (&MEM[0x88CA])  /* asm:Jumper_TargetYOffsets  bank 4 $88CA; TABLE: Y distance from the start of a jump to its end; index = ObjDir (0-$A); value = signed pixels. */
#define Jumper_YAccelerations (&MEM[0x88D5])  /* asm:Jumper_YAccelerations  bank 4 $88D5; TABLE: gravity of a jump; index = Jumper_YAccelerationBaseOffsets[kind] + ObjDir; value = 1/256 px/frame */
#define Jumper_StartSpeedsWholeY (&MEM[0x88F2])  /* asm:Jumper_StartSpeedsWholeY  bank 4 $88F2; TABLE: whole part of the vertical speed at the start of a jump; index = kind (Jumper_GetKind); */
#define Jumper_YAccelerationBaseOffsets (&MEM[0x88F5])  /* asm:Jumper_YAccelerationBaseOffsets  bank 4 $88F5; TABLE: start of each kind's set in Jumper_YAccelerations; index = kind (Jumper_GetKind). */

/* ---- bank4/leever ---- */
/* asm:Leever_UpdateBlue  bank 4 $8A65. Updates a Blue Leever (type $0F): walks toward the chase target, then
 * runs the burrower cycle. */
void Leever_UpdateBlue(u8 leever_index /*X*/);  /* clobbers X */
/* asm:Burrower_Update  bank 4 $8A6D. Runs the six-state burrower cycle of a Blue Leever or Zora, then draws
 * it and checks collisions. */
u8   Burrower_Update(u8 burrower_index /*X*/);  /* returns X */
/* asm:Burrower_AnimateDrawAndCheckCollisions  bank 4 $8AA6. Animates and draws a burrower (Leever or Zora)
 * and checks its collisions in the states where it is out. */
u8   Burrower_AnimateDrawAndCheckCollisions(u8 frame_time /*A*/, u8 burrower_index /*X*/);  /* returns X */
/* asm:Leever_UpdateRed  bank 4 $8B09. Updates a Red Leever (type $10): surfaces near Link, runs in a
 * straight line, sinks when blocked. */
void Leever_UpdateRed(u8 leever_index /*X*/);  /* clobbers X */
/* asm:Leever_CycleRedStateAndDraw  bank 4 $8BDA. Advances a Red Leever to its next state (5 wraps to 0 and
 * frees its place), then draws it. */
u8   Leever_CycleRedStateAndDraw(u8 leever_index /*X*/);  /* returns X */
/* asm:Leever_AnimateRedAndCheckCollisions  bank 4 $8BF6. Animates and draws a Red Leever with its state's
 * animation time; collisions only in state 3. */
u8   Leever_AnimateRedAndCheckCollisions(u8 leever_index /*X*/);  /* returns X */

#define Burrower_StateQSpeeds (&MEM[0x8A53])  /* asm:Burrower_StateQSpeeds  bank 4 $8A53; TABLE: q-speed of a Blue Leever or Zora in each burrower state; index = ObjState (0-5); value = */
#define Burrower_StateTimes (&MEM[0x8A59])  /* asm:Burrower_StateTimes  bank 4 $8A59; TABLE: length of each burrower state of a Blue Leever or Zora; index = ObjState (0-5); value = frames */
#define Burrower_StateAnimTimes (&MEM[0x8A5F])  /* asm:Burrower_StateAnimTimes  bank 4 $8A5F; TABLE: frames per animation frame of a Blue Leever or Zora; index = ObjState (0-5); value = frames */
#define Leever_RedStateQSpeeds (&MEM[0x8AF7])  /* asm:Leever_RedStateQSpeeds  bank 4 $8AF7; TABLE: q-speed of a Red Leever in each state; index = ObjState (0-5); value = q-speed (pixels per */
#define Leever_RedStateTimes (&MEM[0x8AFD])  /* asm:Leever_RedStateTimes  bank 4 $8AFD; TABLE: length of each Red Leever state; index = ObjState (0-5); value = frames (ObjTimer value set on */
#define Leever_RedStateAnimTimes (&MEM[0x8B03])  /* asm:Leever_RedStateAnimTimes  bank 4 $8B03; TABLE: frames per animation frame of a Red Leever; index = ObjState (0-5); value = frames (reload value */

/* ---- bank4/octorok ---- */
/* asm:Octorok_Update  bank 4 $8BFF. Updates an Octorok: walks and turns toward Link, tries to spit a rock,
 * animates, draws, checks hits. */
void Octorok_Update(u8 octorok_index /*X*/);  /* clobbers X */
/* asm:Obj_DrawMirroredAndCheckCollisions  bank 4 $8C65. Draws the object mirrored, then checks it against
 * Link's weapons and Link (shared tail). */
void Obj_DrawMirroredAndCheckCollisions(u8 frame_image /*A*/, u8 obj_index /*X*/);  /* clobbers X */

/* ---- bank4/ghini-armos ---- */
/* asm:Ghini_Update  bank 4 $8C6B. Updates a Ghini ($21): wanders toward Link, draws, checks hits; its death
 * kills all flying Ghinis. */
void Ghini_Update(u8 ghini_index /*X*/);  /* clobbers X */
/* asm:Ghini_DrawAndCheckLinkCollision  bank 4 $8C8D. Draws a Ghini or flying Ghini facing its direction,
 * then checks its collision with Link only. */
u8   Ghini_DrawAndCheckLinkCollision(u8 ghini_index /*X*/);  /* returns X */
/* asm:Obj_DrawNotMirroredAndCheckLinkCollision  bank 4 $8CAC. Draws the object not mirrored, then checks its
 * collision with Link only (no weapon tests). */
u8   Obj_DrawNotMirroredAndCheckLinkCollision(u8 frame_image /*A*/, u8 obj_index /*X*/);  /* returns X */
/* asm:Armos_InitOrFlyingGhiniFadeIn  bank 4 $8CC0. Fades in an Armos ($1E) or flying Ghini ($22) over
 * ObjTimer frames, then finishes waking it. */
void Armos_InitOrFlyingGhiniFadeIn(u8 statue_index /*X*/);  /* clobbers X */
/* asm:Ghini_FinishFlyingFadeIn  bank 4 $8D42. Flying Ghini tail of the fade-in above: draws it and, once the
 * timer is 0, starts it as a flyer. */
void Ghini_FinishFlyingFadeIn(u8 ghini_index /*X*/);  /* clobbers X */
/* asm:Armos_Update  bank 4 $8D50. Updates a woken Armos ($1E): walks like a Goriya (never shoots), animates,
 * draws, checks hits. */
void Armos_Update(u8 armos_index /*X*/);  /* clobbers X */
/* asm:Armos_DrawAndCheckCollisions  bank 4 $8D69. Draws an Armos and checks collisions: with Link only while
 * it fades in, with weapons too afterwards. */
void Armos_DrawAndCheckCollisions(u8 armos_index /*X*/);  /* clobbers X */

#define Armos_SecretRoomIds (&MEM[0x8CB2])  /* asm:Armos_SecretRoomIds  bank 4 $8CB2; TABLE: overworld rooms with a secret under an Armos; index = secret 0-6; value = RoomId. */
#define Armos_SecretXs (&MEM[0x8CB9])  /* asm:Armos_SecretXs  bank 4 $8CB9; TABLE: X coordinate of the Armos that hides the secret; index = secret 0-6 (as Armos_SecretRoomIds); */

/* ---- bank4/pond-fairy ---- */
/* asm:PondFairy_Update  bank 4 $8D90. Updates the pond fairy ($2F): draws it; starts the heart refill when
 * Link stands at the pond's edge. */
void PondFairy_Update(u8 fairy_index /*X*/);  /* clobbers X */
/* asm:PondFairy_UpdateStates1To3  bank 4 $8DB0. Pond fairy states 1-3 (A = state): waits for the refill,
 * then $50 frames, then releases Link. */
void PondFairy_UpdateStates1To3(u8 state /*A*/);  /* clobbers X */
/* asm:PondFairy_MoveHearts  bank 4 $8DEA. Starts, moves and draws the eight hearts that orbit the pond while
 * the fairy heals Link. */
void PondFairy_MoveHearts(void);  /* clobbers X */

#define PondFairy_HeartStartAngles (&MEM[0x8DE3])  /* asm:PondFairy_HeartStartAngles  bank 4 $8DE3; TABLE: when each later orbiting heart appears; index = heart's object slot - 3 (slots $03-$09); */

/* ---- bank4/rock-wall-tree-secrets ---- */
/* asm:Rock_Update  bank 4 $8E44. Updates a pushable rock ($62) or gravestone ($65): waits for Link's push,
 * slides, reveals stairs. */
void Rock_Update(u8 tile_obj_index /*X*/);  /* clobbers X */
/* asm:Secret_RevealTileObj  bank 4 $8EE0. Puts a secret's tiles at the tile object's position, removes the
 * object and plays the secret tune. */
void Secret_RevealTileObj(u8 first_tile /*A*/, u8 tile_obj_index /*X*/);  /* clobbers X */
/* asm:RockWall_Update  bank 4 $8EEB. Updates a bombable rock wall ($63): opens a cave mouth when a bomb
 * blast touches it. */
void RockWall_Update(u8 tile_obj_index /*X*/);  /* clobbers X */
/* asm:Tree_Update  bank 4 $8F0E. Updates a burnable tree ($64): turns into stairs when one of Link's fires
 * burns out on it. */
void Tree_Update(u8 tile_obj_index /*X*/);  /* clobbers X */
/* asm:Secret_RevealAndFlagStairsObj  bank 4 $8F32. Reveals stairs (tile $70) at the tile object's position
 * and flags the room's secret found. */
void Secret_RevealAndFlagStairsObj(u8 tile_obj_index /*X*/);  /* clobbers X */
/* asm:Secret_RevealAndFlagTileObj  bank 4 $8F34. Second entry: reveals the square starting with tile A, then
 * sets room flag $80 (secret found). */
void Secret_RevealAndFlagTileObj(u8 first_tile /*A*/, u8 tile_obj_index /*X*/);  /* clobbers X */
/* asm:Secret_RevealAndFlag_Return  bank 4 $8F3E. Shared exit of Tree_Update and the reveal routines above. */
void Secret_RevealAndFlag_Return(void);
/* asm:Collision_CheckTileObjWeapon  bank 4 $8F3F. Tests whether a weapon object (bomb or fire) touches a
 * tile object. */
bool Collision_CheckTileObjWeapon(u8 tile_obj_index /*X*/, u8 weapon_index /*Y*/);  /* returns Z */
/* asm:Secret_IsForOtherQuest  bank 4 $8F5A. Tests whether the room's secret belongs to the quest that is not
 * being played. */
bool Secret_IsForOtherQuest(void);

#define Rock_PushDirs (&MEM[0x8E42])  /* asm:Rock_PushDirs  bank 4 $8E42; TABLE: input direction that pushes a rock or gravestone; index = 0 Link below it, 1 Link above it; */
#define Secret_QuestNumbers (&MEM[0x8F57])  /* asm:Secret_QuestNumbers  bank 4 $8F57; TABLE: quest that a room's secret belongs to; index = bits 7-6 of RoomAttrsF (1 or 2; 0 is never */

/* ---- bank4/dock-raft ---- */
/* asm:Dock_Update  bank 4 $8F76. Updates the dock (type $61): starts a raft ride when Link stands on it,
 * then carries him 1 px/frame. */
void Dock_Update(u8 dock_index /*X*/);  /* clobbers X */

#define Dock_RaftLinkDirs (&MEM[0x8F74])  /* asm:Dock_RaftLinkDirs  bank 4 $8F74; TABLE: direction Link faces during a raft ride; index = dock state - 1; value = direction bits. */

/* ---- bank4/flying-ghini-peahat ---- */
/* asm:Ghini_UpdateFlying  bank 4 $8FEF. Updates a flying Ghini (type $22): flies unless the clock is held,
 * draws, harms Link on touch. */
void Ghini_UpdateFlying(u8 ghini_index /*X*/);  /* clobbers X */
/* asm:Ghini_ControlFlight  bank 4 $9005. Runs the flying Ghini's handler for its flight state
 * (Flyer_ObjFlyingState). */
void Ghini_ControlFlight(u8 ghini_index /*X*/);
/* asm:Ghini_DecideFlightState  bank 4 $9017. Flying Ghini flight state 1: picks the next flight state at
 * random and sets 6 turns. */
void Ghini_DecideFlightState(u8 ghini_index /*X*/);
/* asm:Peahat_Update  bank 4 $9028. Updates a Peahat (type $1A): knockback or flight, draws, and checks
 * collisions by flight state. */
void Peahat_Update(u8 peahat_index /*X*/);  /* clobbers X */
/* asm:Peahat_ControlFlight  bank 4 $9057. Runs the Peahat's handler for its flight state
 * (Flyer_ObjFlyingState). */
void Peahat_ControlFlight(u8 peahat_index /*X*/);
/* asm:Peahat_DecideFlightState  bank 4 $9069. Peahat flight state 1: picks the next flight state at random
 * and sets 6 turns. */
void Peahat_DecideFlightState(u8 peahat_index /*X*/);
/* asm:Flyer_SetFlyingStateAnd6Turns  bank 4 $9077. Sets a flyer's flight state to Y and its turn counter to
 * 6. */
void Flyer_SetFlyingStateAnd6Turns(u8 flyer_index /*X*/, u8 flying_state /*Y*/);
/* asm:Sfx_PlaySecretFoundTune  bank 4 $9081. Requests the "secret found" tune (square-1 tune request $04). */
bool Sfx_PlaySecretFoundTune(void);  /* returns Z */

#define Ghini_ControlFlight_JumpTable (&MEM[0x900B])  /* asm:Ghini_ControlFlight_JumpTable  bank 4 $900B; TABLE: flying Ghini flight-state handlers; index = Flyer_ObjFlyingState; value = routine address. */
#define Peahat_ControlFlight_JumpTable (&MEM[0x905D])  /* asm:Peahat_ControlFlight_JumpTable  bank 4 $905D; TABLE: Peahat flight-state handlers; index = Flyer_ObjFlyingState; value = routine address. */

/* ---- bank4/wallmaster ---- */
/* asm:Wallmaster_Update  bank 4 $90E4. Updates a Wallmaster (type $27): in state 0 waits for Link to touch a
 * wall, then starts a trip. */
void Wallmaster_Update(u8 wallmaster_index /*X*/);  /* clobbers X */
/* asm:Wallmaster_State1Trip  bank 4 $917D. Wallmaster state 1: makes the 7-square trip, grabs Link on touch,
 * and at its end takes him away. */
void Wallmaster_State1Trip(u8 wallmaster_index /*X*/);  /* clobbers X */
/* asm:Wallmaster_PrepareToDraw  bank 4 $9242. Steps the Wallmaster's animation (8 frames per image) and sets
 * its position and attributes. */
void Wallmaster_PrepareToDraw(u8 wallmaster_index /*X*/);
/* asm:Wallmaster_CalcStartPosition  bank 4 $9262. Picks the Wallmaster's trip (first step index) and where
 * along the wall it starts. */
u8   Wallmaster_CalcStartPosition(u8 base_step /*A*/, u8 wallmaster_index /*X*/, u8 near_wall_major /*Y*/);  /* returns Y: wall */
/* asm:Wallmaster_PutSpritesBehindBgIfNeeded  bank 4 $929E. Puts each of the Wallmaster's two sprites behind
 * the background if it is near a screen side. */
void Wallmaster_PutSpritesBehindBgIfNeeded(void);  /* clobbers X */
/* asm:Wallmaster_PutSpriteBehindBgIfNeeded  bank 4 $92A5. Sets a sprite's behind-background bit if its X or
 * X + 8 is below $18 or at least $E9. */
void Wallmaster_PutSpriteBehindBgIfNeeded(u8 record /*Y*/);  /* clobbers X */

#define Wallmaster_StepsLeft (&MEM[0x90A0])  /* asm:Wallmaster_StepsLeft  bank 4 $90A0; TABLE: Wallmaster steps from the left wall; index = step; value = attributes (high), direction (low). */
#define Wallmaster_StepsRight (&MEM[0x90B0])  /* asm:Wallmaster_StepsRight  bank 4 $90B0; TABLE: Wallmaster steps from the right wall; index = step - $10; value as above. */
#define Wallmaster_StepsTop (&MEM[0x90C0])  /* asm:Wallmaster_StepsTop  bank 4 $90C0; TABLE: Wallmaster steps from the top wall; index = step - $20; value as above. */
#define Wallmaster_StepsBottom (&MEM[0x90D0])  /* asm:Wallmaster_StepsBottom  bank 4 $90D0; TABLE: Wallmaster steps from the bottom wall; index = step - $30; value as above. */
#define Wallmaster_StartXs (&MEM[0x90E0])  /* asm:Wallmaster_StartXs  bank 4 $90E0; TABLE: Wallmaster start X inside a side wall; index = 0 left wall, 1 right wall; value = X (pixels). */
#define Wallmaster_StartYs (&MEM[0x90E2])  /* asm:Wallmaster_StartYs  bank 4 $90E2; TABLE: Wallmaster start Y inside the top or bottom wall; index = 0 top, 1 bottom; value = Y (pixels). */

/* ---- bank4/rope ---- */
/* asm:Rope_Init  bank 4 $92C2. Initializes a Rope (type $28): HP $10 in Q1 or $40 in Q2, then the common
 * walker init. */
void Rope_Init(u8 rope_index /*X*/);
/* asm:Rope_Update  bank 4 $92D6. Updates a Rope: walks at 0.5 px/frame, turns at random, rushes at 1.5
 * px/frame when Link lines up. */
void Rope_Update(u8 rope_index /*X*/);  /* clobbers X */

/* ---- bank4/stalfos ---- */
/* asm:Stalfos_Update  bank 4 $9377. Updates a Stalfos: wanders, checks collisions, draws; in Q2 also runs
 * its sword-shot timer. */
void Stalfos_Update(u8 stalfos_index /*X*/);  /* clobbers X */

/* ---- bank4/moldorm-init ---- */
/* asm:Moldorm_Init  bank 4 $93E2. Creates the ten Moldorm segments (two worms of five) in object slots
 * $01-$0A. */
void Moldorm_Init(void);

/* ---- bank4/aquamentus-digdogger-dodongo-inits ---- */
/* asm:Aquamentus_Init  bank 4 $9447. Initializes Aquamentus: immunity to boomerang and fire, roar, fixed
 * start position ($B0, $80). */
void Aquamentus_Init(u8 aquamentus_index /*X*/);
/* asm:Digdogger_InitWith3Children  bank 4 $945A. Initializes a Digdogger that splits into 3 (type $38); also
 * the common init of every small one. */
void Digdogger_InitWith3Children(u8 digdogger_index /*X*/);
/* asm:Digdogger_InitWith1Child  bank 4 $9479. Initializes a Digdogger that splits into 1 (type $39), then
 * turns it into type $38. */
void Digdogger_InitWith1Child(u8 digdogger_index /*X*/);
/* asm:Dodongo_Init  bank 4 $9487. Initializes a Dodongo (type $31 or $32): roar, and a random facing
 * direction, right or left. */
void Dodongo_Init(u8 dodongo_index /*X*/);

/* ---- bank4/moldorm ---- */
/* asm:Moldorm_Update  bank 4 $9498. Updates one Moldorm segment: move, draw, collide; on death hands the
 * death to the worm's tail. */
void Moldorm_Update(u8 segment_index /*X*/);  /* clobbers X */
/* asm:Moldorm_ControlFlight  bank 4 $9502. Runs the flight routine for the segment's flying state (0-2
 * chase, 3 wander). */
void Moldorm_ControlFlight(u8 segment_index /*X*/);
/* asm:Moldorm_Chase  bank 4 $9510. Flying states 0-2 of a Moldorm head: turn toward the chase target every
 * $10 frames. */
void Moldorm_Chase(u8 segment_index /*X*/);
/* asm:Moldorm_ChangeFlyingState  bank 4 $951F. Timer = 0, so the flying state has ended: picks a new state
 * and rearms the timer to $10 frames. */
void Moldorm_ChangeFlyingState(u8 head_index /*X*/);
/* asm:Moldorm_Wander  bank 4 $952B. Flying state 3 of a Moldorm head: turn at random every $10 frames. */
void Moldorm_Wander(u8 segment_index /*X*/);
/* asm:Moldorm_PropagateDirs  bank 4 $953A. Once per $10 frames (head's timer = $10): each segment takes the
 * direction of the one ahead. */
void Moldorm_PropagateDirs(u8 head_index /*X*/);
/* asm:Moldorm_PropagateDirs_Return  bank 4 $956B. Shared exit of the Moldorm flight routines above. */
void Moldorm_PropagateDirs_Return(void);
/* asm:Moldorm_DecideFlightState  bank 4 $956C. Picks a Moldorm head's next flying state: 2 (chase) if
 * Random,X >= $40, else 3 (wander); 8 turns. */
void Moldorm_DecideFlightState(u8 head_index /*X*/);

#define Moldorm_ControlFlight_JumpTable (&MEM[0x9508])  /* asm:Moldorm_ControlFlight_JumpTable  bank 4 $9508; TABLE: Moldorm flight routines; index = Flyer_ObjFlyingState; value = routine address. */

/* ---- bank4/digdogger ---- */
/* asm:Digdogger_HandleFlute  bank 4 $9587. Runs a Digdogger after the flute was played: shrink for $40
 * frames, then split into small ones. */
void Digdogger_HandleFlute(u8 digdogger_index /*X*/, u8 flute_state /*Y*/);  /* clobbers X */
/* asm:Digdogger_TurnTowardTargetAndMove  bank 4 $95EA. Digdogger turn, Random,X >= $80:
 * Dir_TurnObjTowardTarget8 (at most one 8-way step, steering at the */
void Digdogger_TurnTowardTargetAndMove(u8 digdogger_index /*X*/);  /* clobbers X */
/* asm:Digdogger_Update  bank 4 $95F0. Updates a Digdogger of either size (object types $18, $38, $39) for
 * one frame. */
void Digdogger_Update(u8 digdogger_index /*X*/);  /* clobbers X */
/* asm:Digdogger_ChangeSpeedAndTurn  bank 4 $95FC. Normal movement of a Digdogger: change speed, turn every
 * $10 frames, move, check collisions, draw. */
void Digdogger_ChangeSpeedAndTurn(u8 digdogger_index /*X*/);  /* clobbers X */
/* asm:Digdogger_MoveAndCheckCollisions  bank 4 $9610. Moves the Digdogger, then checks collisions and draws
 * it. */
void Digdogger_MoveAndCheckCollisions(u8 digdogger_index /*X*/);  /* clobbers X */
/* asm:Digdogger_CheckCollisionsAndDraw  bank 4 $9613. Checks room bounds and collisions and draws the
 * Digdogger without moving it. */
void Digdogger_CheckCollisionsAndDraw(u8 digdogger_index /*X*/);  /* clobbers X */
/* asm:Digdogger_CheckBigCollisionsAndDraw  bank 4 $9621. Bounds and collision-tests the big Digdogger at its
 * four corners, then draws it. */
void Digdogger_CheckBigCollisionsAndDraw(u8 digdogger_index /*X*/);  /* clobbers X */
/* asm:Digdogger_DrawAsLittle  bank 4 $9658. Draws a small Digdogger 8 pixels right of and below the object's
 * position (the big one's centre). */
void Digdogger_DrawAsLittle(u8 digdogger_index /*X*/);  /* clobbers X */
/* asm:Digdogger_ChangeSpeed  bank 4 $968E. Moves a Digdogger's 16-bit speed 1 unit toward its target: up
 * when the speed flag is 0, else down. */
void Digdogger_ChangeSpeed(u8 digdogger_index /*X*/);
/* asm:Digdogger_SpeedUp  bank 4 $9698. Adds 1 to the 16-bit speed; at the target speed, switches to slowing
 * down toward $0040/$0140. */
void Digdogger_SpeedUp(u8 digdogger_index /*X*/);
/* asm:Digdogger_SlowDown  bank 4 $96B8. Subtracts 1 from the 16-bit speed; at the target speed, switches to
 * speeding up toward $0080/$0180. */
void Digdogger_SlowDown(u8 digdogger_index /*X*/);
/* asm:Digdogger_SetTargetSpeed  bank 4 $96DA. Sets the target speed to A (low byte), with high byte 0 for
 * the big Digdogger and 1 for a small one. */
void Digdogger_SetTargetSpeed(u8 target_frac /*A*/, u8 digdogger_index /*X*/);
/* asm:Digdogger_ChangeSpeed_Return  bank 4 $96EA. Shared exit of Digdogger_SpeedUp, Digdogger_SlowDown and
 * Digdogger_SetTargetSpeed. */
void Digdogger_ChangeSpeed_Return(void);
/* asm:Digdogger_Move  bank 4 $96EB. Moves a Digdogger by its 16-bit speed along each axis of its 8-way
 * direction. */
void Digdogger_Move(u8 digdogger_index /*X*/);
/* asm:Digdogger_Draw  bank 4 $9748. Draws a Digdogger: four 16x16 parts when big, one mirrored 16x16 image
 * when small. */
u8   Digdogger_Draw(u8 digdogger_index /*X*/);  /* returns X */

#define Digdogger_CornerOffsetsX (&MEM[0x957F])  /* asm:Digdogger_CornerOffsetsX  bank 4 $957F; TABLE: X steps between the corners of the big Digdogger tested for collisions; index = corner 0-3; */
#define Digdogger_CornerOffsetsY (&MEM[0x9583])  /* asm:Digdogger_CornerOffsetsY  bank 4 $9583; TABLE: Y steps between the tested corners of the big Digdogger; index = corner 0-3; value = signed */
#define Digdogger_ChangeSpeed_JumpTable (&MEM[0x9694])  /* asm:Digdogger_ChangeSpeed_JumpTable  bank 4 $9694; TABLE: speed routines; index = Digdogger_ObjSpeedFlag (0 speeding up, 1 slowing down). */
#define Digdogger_SpriteOffsetsX (&MEM[0x973C])  /* asm:Digdogger_SpriteOffsetsX  bank 4 $973C; TABLE: X offsets of the four 16x16 parts of the big Digdogger's image; index = part 0-3 */
#define Digdogger_SpriteOffsetsY (&MEM[0x9740])  /* asm:Digdogger_SpriteOffsetsY  bank 4 $9740; TABLE: Y offsets of the four parts of the big Digdogger's image; index = part 0-3; value = pixels. */
#define Digdogger_SpriteAttrs (&MEM[0x9744])  /* asm:Digdogger_SpriteAttrs  bank 4 $9744; TABLE: sprite attributes of the four parts of the big Digdogger; index = part 0-3; */

/* ---- bank4/aquamentus ---- */
/* asm:Aquamentus_Update  bank 4 $9786. Updates Aquamentus for one frame: move, shoot, draw, check
 * collisions, cry when hit or killed. */
void Aquamentus_Update(u8 aquamentus_index /*X*/);  /* clobbers X */
/* asm:Obj_PlayBossDeathCryAndResetShove  bank 4 $979A. Plays the boss death cry if the monster is dying
 * (ObjMetastate <> 0) and cancels any knockback. */
void Obj_PlayBossDeathCryAndResetShove(u8 boss_index /*X*/);
/* asm:Aquamentus_Move  bank 4 $97A2. Paces Aquamentus left or right: 1 pixel every 8 frames, in legs of 7 or
 * $F pixels. */
void Aquamentus_Move(u8 aquamentus_index /*X*/);
/* asm:Aquamentus_Shoot  bank 4 $97EF. Fires a volley of three fireballs when ObjTimer runs out; otherwise
 * spreads the fireballs in flight. */
u8   Aquamentus_Shoot(u8 aquamentus_index /*X*/);  /* returns X */
/* asm:Fireball_ShootType55  bank 4 $982F. Creates a fireball of type $55 at the shooter's position (X+4, Y)
 * if a monster slot is free. */
void Fireball_ShootType55(u8 *shooter_index /*X in-out*/, u8 *fireball_index /*Y*/);
/* asm:Aquamentus_Draw  bank 4 $984C. Draws Aquamentus as six sprites (3 columns of 8 pixels, 2 rows of 16),
 * animated every $10 frames. */
void Aquamentus_Draw(u8 aquamentus_index /*X*/);
/* asm:Sprite_WriteBossSprite  bank 4 $9893. Writes one sprite of a boss at the next rolling sprite record
 * and advances the record index. */
void Sprite_WriteBossSprite(u8 tile /*A*/);

#define Aquamentus_StepsX (&MEM[0x97A0])  /* asm:Aquamentus_StepsX  bank 4 $97A0; TABLE: Aquamentus's X step per move; index = ObjDir - 1 (0 right, 1 left); value = signed pixels. */
#define Aquamentus_Tiles (&MEM[0x9834])  /* asm:Aquamentus_Tiles  bank 4 $9834; TABLE: Aquamentus sprite tiles; index = animation frame * 6 + sprite 0-5; value = tile id. */
#define Aquamentus_SpriteOffsetsY (&MEM[0x9840])  /* asm:Aquamentus_SpriteOffsetsY  bank 4 $9840; TABLE: Y offsets of Aquamentus's six sprites; index = sprite 0-5; value = pixels. */
#define Aquamentus_SpriteOffsetsX (&MEM[0x9846])  /* asm:Aquamentus_SpriteOffsetsX  bank 4 $9846; TABLE: X offsets of Aquamentus's six sprites; index = sprite 0-5; value = pixels. */

/* ---- bank4/dodongo ---- */
/* asm:Dodongo_Update  bank 4 $98A9. Updates a Dodongo (types $31, $32) for one frame: state, collisions,
 * bomb test, drawing. */
void Dodongo_Update(u8 dodongo_index /*X*/);  /* clobbers X */
/* asm:Dodongo_UpdateState  bank 4 $98BD. Runs the handler of the Dodongo's current state. */
u8   Dodongo_UpdateState(u8 dodongo_index /*X*/);  /* returns X */
/* asm:Dodongo_State0Move  bank 4 $98C8. State 0: walks the Dodongo for one frame as a wanderer with turn
 * rate $20. */
u8   Dodongo_State0Move(u8 dodongo_index /*X*/);  /* returns X */
/* asm:Dodongo_State2Stunned  bank 4 $98F2. State 2: keeps the Dodongo stunned until its stun timer runs
 * down, then returns it to walking. */
void Dodongo_State2Stunned(u8 dodongo_index /*X*/);
/* asm:Dodongo_State1Bloated  bank 4 $9900. State 1: runs the bloated substate of a Dodongo that swallowed a
 * bomb. */
void Dodongo_State1Bloated(u8 dodongo_index /*X*/);
/* asm:Dodongo_State1Bloated_Wait  bank 4 $9910. Bloated substates 0-2: times the wait, counts the swallowed
 * bomb and picks the next substate. */
void Dodongo_State1Bloated_Wait(u8 dodongo_index /*X*/);
/* asm:Dodongo_State1Bloated_DecTimer  bank 4 $994E. Shared tail of the bloated wait substates: counts the
 * bloated timer down by 1. */
void Dodongo_State1Bloated_DecTimer(u8 dodongo_index /*X*/);
/* asm:Dodongo_State1Bloated_Die  bank 4 $9952. Bloated substate 3: starts the Dodongo's death (sparkle, boss
 * death cry) and resets its state. */
void Dodongo_State1Bloated_Die(u8 dodongo_index /*X*/);
/* asm:Dodongo_State1Bloated_End  bank 4 $9958. Bloated substate 4, and the end of the stun: returns the
 * Dodongo to state 0 and substate 0. */
void Dodongo_State1Bloated_End(u8 dodongo_index /*X*/);
/* asm:Dodongo_CheckCollisions  bank 4 $995F. Checks collisions for one or both 16-pixel halves of the
 * Dodongo and kills it if the sword hit. */
u8   Dodongo_CheckCollisions(u8 dodongo_index /*X*/);  /* returns X */
/* asm:Dodongo_CheckCollisions_Return  bank 4 $9989. Shared exit of Dodongo_CheckCollisions and
 * Dodongo_CheckCollisionsStandardSize. */
void Dodongo_CheckCollisions_Return(void);
/* asm:Dodongo_CheckCollisionsStandardSize  bank 4 $998A. Checks weapons and Link against the 16-pixel box at
 * ObjX; the sword can hit only a stunned Dodongo. */
u8   Dodongo_CheckCollisionsStandardSize(u8 dodongo_index /*X*/);  /* returns X */
/* asm:Dodongo_CheckBombHit  bank 4 $99B9. Tests the bomb in slot $10 against a walking Dodongo: a ticking
 * bomb may be eaten, a blast stuns. */
void Dodongo_CheckBombHit(u8 dodongo_index /*X*/);
/* asm:Dodongo_TryEatBomb  bank 4 $99FB. Makes the Dodongo swallow the ticking bomb in slot $10 if the bomb
 * lies just ahead of its centre. */
void Dodongo_TryEatBomb(u8 dodongo_index /*X*/);
/* asm:Dodongo_IsBombInRange  bank 4 $9A32. Tests whether the bomb's centre is within a square range of the
 * Dodongo's centre. */
bool Dodongo_IsBombInRange(u8 range /*Y*/);  /* returns Z: in_range */
/* asm:Dodongo_Draw  bank 4 $9A84. Draws the Dodongo: one 16-pixel image facing up or down, two side by side
 * facing left or right. */
void Dodongo_Draw(u8 dodongo_index /*X*/);  /* clobbers X */
/* asm:Anim_SetSpriteDescriptorLevelPaletteRow  bank 4 $9AFB. Sets both sprite attribute bytes of the sprite
 * descriptor to 3 (sprite palette 3). */
void Anim_SetSpriteDescriptorLevelPaletteRow(void);
/* asm:Dodongo_Draw_Return  bank 4 $9B00. Shared exit of Dodongo_Draw; the routine above also returns through
 * it. */
void Dodongo_Draw_Return(void);

#define Dodongo_BloatedWaitTimes (&MEM[0x98BA])  /* asm:Dodongo_BloatedWaitTimes  bank 4 $98BA; TABLE: length of each bloated wait substate; index = Dodongo_ObjBloatedSubstate 0-2; value = frames. */
#define Dodongo_UpdateState_JumpTable (&MEM[0x98C2])  /* asm:Dodongo_UpdateState_JumpTable  bank 4 $98C2; TABLE: Dodongo state handlers; index = ObjState; value = routine address. */
#define Dodongo_State1Bloated_JumpTable (&MEM[0x9906])  /* asm:Dodongo_State1Bloated_JumpTable  bank 4 $9906; TABLE: bloated substate handlers; index = Dodongo_ObjBloatedSubstate; value = routine address. */
#define Dodongo_MouthNegativeLimitsX (&MEM[0x99A5])  /* asm:Dodongo_MouthNegativeLimitsX  bank 4 $99A5; TABLE: lower limit (inclusive) of dx for a bomb in the mouth; index = ObjDir >> 1; value = pixels. */
#define Dodongo_MouthPositiveLimitsX (&MEM[0x99AA])  /* asm:Dodongo_MouthPositiveLimitsX  bank 4 $99AA; TABLE: upper limit (exclusive) of dx for a bomb in the mouth; index = ObjDir >> 1; value = pixels. */
#define Dodongo_MouthNegativeLimitsY (&MEM[0x99AF])  /* asm:Dodongo_MouthNegativeLimitsY  bank 4 $99AF; TABLE: lower limit (inclusive) of dy for a bomb in the mouth; index = ObjDir >> 1; value = pixels. */
#define Dodongo_MouthPositiveLimitsY (&MEM[0x99B4])  /* asm:Dodongo_MouthPositiveLimitsY  bank 4 $99B4; TABLE: upper limit (exclusive) of dy for a bomb in the mouth; index = ObjDir >> 1; value = pixels. */
#define Dodongo_BombPositiveLimits (&MEM[0x9A2E])  /* asm:Dodongo_BombPositiveLimits  bank 4 $9A2E; TABLE: upper limit (exclusive) of the centre distance for Dodongo_IsBombInRange; index = range 0-1. */
#define Dodongo_BombNegativeLimits (&MEM[0x9A30])  /* asm:Dodongo_BombNegativeLimits  bank 4 $9A30; TABLE: lower limit (inclusive) of the centre distance for Dodongo_IsBombInRange; index = range 0-1. */
#define Dodongo_FrameImages (&MEM[0x9A5C])  /* asm:Dodongo_FrameImages  bank 4 $9A5C; TABLE: frame image of the half drawn at ObjX, walking or stunned; index = (ObjDir >> 1) + 5 * frame. */
#define Dodongo_FrameHFlips (&MEM[0x9A66])  /* asm:Dodongo_FrameHFlips  bank 4 $9A66; TABLE: horizontal flip for each entry of Dodongo_FrameImages; same index; value = $40 flip, 0 none. */
#define Dodongo_BloatedFrameImages (&MEM[0x9A70])  /* asm:Dodongo_BloatedFrameImages  bank 4 $9A70; TABLE: frame images of the bloated Dodongo; index = ObjDir >> 1; value = frame image number. */
#define Dodongo_BloatedFrameHFlips (&MEM[0x9A7A])  /* asm:Dodongo_BloatedFrameHFlips  bank 4 $9A7A; TABLE: horizontal flip for each entry of Dodongo_BloatedFrameImages; same index; $40 flip, 0 none. */

/* ---- bank4/darknut-gibdo ---- */
/* asm:Darknut_Init  bank 4 $9B20. Initializes a Darknut (type $0B red, $0C blue): weapon immunities, speed,
 * facing direction. */
void Darknut_Init(u8 darknut_index /*X*/);
/* asm:Gibdo_Update  bank 4 $9B36. Updates a Gibdo (type $30): wanders with turn rate $80, checks collisions,
 * draws itself. */
void Gibdo_Update(u8 gibdo_index /*X*/);  /* clobbers X */
/* asm:Darknut_Update  bank 4 $9B4B. Updates a Darknut (types $0B, $0C): wanders with turn rate $80, checks
 * collisions, draws itself. */
void Darknut_Update(u8 darknut_index /*X*/);  /* clobbers X */

/* ---- bank4/pols-voice ---- */
/* asm:PolsVoice_Update  bank 4 $9BA2. Updates a Pols Voice: walks or jumps on even frames, turns at walls,
 * draws it and checks collisions. */
void PolsVoice_Update(u8 pols_index /*X*/);  /* clobbers X */
/* asm:PolsVoice_DrawAndCheckCollisions  bank 4 $9C26. Shared tail of PolsVoice_Update: animates and draws
 * the Pols Voice, sets its mask, checks collisions. */
void PolsVoice_DrawAndCheckCollisions(u8 pols_index /*X*/);  /* clobbers X */
/* asm:PolsVoice_State1Jumping  bank 4 $9C3A. Moves a jumping Pols Voice vertically and, when it lands, picks
 * its next direction and walk distance. */
void PolsVoice_State1Jumping(u8 pols_index /*X*/);
/* asm:PolsVoice_IsSquareWalkable  bank 4 $9C8F. Tests the tiles under a Pols Voice at two points; C set if
 * either one is unwalkable. */
bool PolsVoice_IsSquareWalkable(u8 pols_index /*X*/);
/* asm:PolsVoice_GetCollidingTile  bank 4 $9CAE. Reads the tile at (ObjX, ObjY+$0B) and compares it with the
 * first unwalkable tile. */
bool PolsVoice_GetCollidingTile(u8 pols_index /*X*/);
/* asm:PolsVoice_MoveX  bank 4 $9CBD. Adds the X step for the Pols Voice's facing direction to its X
 * coordinate. */
u8   PolsVoice_MoveX(u8 pols_index /*X*/);  /* returns Y: dir_index */

#define PolsVoice_WalkSpeedsX (&MEM[0x9B7A])  /* asm:PolsVoice_WalkSpeedsX  bank 4 $9B7A; TABLE: Pols Voice X step; index = ObjDir - 1 (0-9); value = signed pixels per moving frame. */
#define PolsVoice_WalkSpeedsY (&MEM[0x9B84])  /* asm:PolsVoice_WalkSpeedsY  bank 4 $9B84; TABLE: Pols Voice Y step while walking (state 0); index = ObjDir - 1 (0-9); value = signed pixels per */
#define PolsVoice_JumpStartSpeeds (&MEM[0x9B8E])  /* asm:PolsVoice_JumpStartSpeeds  bank 4 $9B8E; TABLE: Pols Voice jump start speed; index = jump direction - 1 (0-7); value = signed pixels per moving */
#define PolsVoice_JumpTargetYOffsets (&MEM[0x9B96])  /* asm:PolsVoice_JumpTargetYOffsets  bank 4 $9B96; TABLE: Pols Voice jump landing height; index = jump direction - 1 (0-7); value = signed pixels added */
#define PolsVoice_LandingDirs (&MEM[0x9B9E])  /* asm:PolsVoice_LandingDirs  bank 4 $9B9E; TABLE: direction chosen after a jump; index = Random,X AND 3; value = direction bits. */

/* ---- bank4/like-like ---- */
/* asm:LikeLike_Update  bank 4 $9CC9. Updates a Like-Like: wanders toward Link; once it touches him, holds
 * him and eats the magic shield. */
void LikeLike_Update(u8 likelike_index /*X*/);  /* clobbers X */

/* ---- bank4/vire ---- */
/* asm:Vire_Update  bank 4 $9D57. Updates a Vire: runs its state, then checks collisions and draws it, or
 * splits it into two red Keese. */
void Vire_Update(u8 vire_index /*X*/);  /* clobbers X */
/* asm:Vire_UpdateState  bank 4 $9D82. Runs the handler for the Vire's state (0 wander and hop, 1 fly away
 * after a hit). */
u8   Vire_UpdateState(u8 vire_index /*X*/);  /* returns X */
/* asm:Vire_State0Wander  bank 4 $9D9B. Vire state 0: wanders toward Link (turn rate $80) and hops while
 * facing left or right. */
u8   Vire_State0Wander(u8 vire_index /*X*/);  /* returns X */
/* asm:Vire_CheckCollisions  bank 4 $9DBD. Checks a wandering Vire's collisions and starts the split if it
 * was hit and survived. */
u8   Vire_CheckCollisions(u8 vire_index /*X*/);  /* returns X */
/* asm:Vire_Draw  bank 4 $9DD1. Animates and draws a Vire: frame images 0-1 normally, 2-3 when it faces up. */
void Vire_Draw(u8 vire_index /*X*/);  /* clobbers X */

#define Vire_UpdateState_JumpTable (&MEM[0x9D87])  /* asm:Vire_UpdateState_JumpTable  bank 4 $9D87; TABLE: Vire state handlers; index = ObjState,X (0-1); value = routine address. State 2 is never */
#define Vire_HopYOffsets (&MEM[0x9D8B])  /* asm:Vire_HopYOffsets  bank 4 $9D8B; TABLE: Vire hop; index = abs(ObjGridOffset,X) (0-$F); value = signed pixels added to Y on each frame */

/* ---- bank4/wizzrobe ---- */
/* asm:Wizzrobe_Blue_Update  bank 4 $9DE3. Updates a Blue Wizzrobe (type $23): walk or teleport, try to
 * shoot, then draw and check collisions. */
void Wizzrobe_Blue_Update(u8 wizzrobe_index /*X*/);  /* clobbers X */
/* asm:Wizzrobe_DrawAndCheckCollisionsIntermittently  bank 4 $9DEE. Draws and checks collisions only on
 * frames where ObjRemDistance,X is even (flicker while fading). */
void Wizzrobe_DrawAndCheckCollisionsIntermittently(u8 wizzrobe_index /*X*/);  /* clobbers X */
/* asm:Wizzrobe_JumpToDrawAndCheckCollisions  bank 4 $9DF4. Jumps to Wizzrobe_DrawAndCheckCollisions (out of
 * branch range from above); also the clock path. */
void Wizzrobe_JumpToDrawAndCheckCollisions(u8 wizzrobe_index /*X*/);  /* clobbers X */
/* asm:Wizzrobe_Blue_WalkOrTeleport  bank 4 $9DF7. Runs one frame of the Blue Wizzrobe's walk, pause or
 * teleport, chosen by ObjTimer and ObjRemDistance. */
void Wizzrobe_Blue_WalkOrTeleport(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_WalkOrTeleport_Return  bank 4 $9E17. Shared exit of the routines above. */
void Wizzrobe_Blue_WalkOrTeleport_Return(void);
/* asm:Wizzrobe_Blue_WalkEveryOtherFrame  bank 4 $9E18. Walking step: on even frames count a step, turn if
 * due and move; on odd frames only test the turn. */
void Wizzrobe_Blue_WalkEveryOtherFrame(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile  bank 4 $9E1D. Counts a step, turns toward Link if due,
 * moves 1 pixel and handles the tile ahead. */
void Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_MoveAndCheckTile  bank 4 $9E20. Moves 1 pixel in ObjDir, then reverses at a wall or
 * starts a teleport through a block or water tile. */
void Wizzrobe_Blue_MoveAndCheckTile(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded  bank 4 $9E58. Adds 1 to the Blue Wizzrobe's
 * turn counter, then turns toward Link if the counter's low 6 bits are 0. */
void Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_TurnTowardLinkIfNeeded  bank 4 $9E5B. Turns toward Link when the turn counter is a
 * multiple of $40; otherwise returns. */
void Wizzrobe_Blue_TurnTowardLinkIfNeeded(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_TurnTowardLink  bank 4 $9E62. Faces the Blue Wizzrobe toward Link on one axis and, if
 * the direction changed, aligns it to a square. */
void Wizzrobe_Blue_TurnTowardLink(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_Move  bank 4 $9E9D. Moves the object 1 pixel in its 8-way direction ObjDir (no fraction,
 * no collision test). */
void Wizzrobe_Blue_Move(u8 mover_index /*X*/);
/* asm:Wizzrobe_Blue_Move_Return  bank 4 $9EAF. Shared exit of Wizzrobe_Blue_Move and the turn routines
 * above. */
void Wizzrobe_Blue_Move_Return(void);
/* asm:Wizzrobe_Blue_ChooseTeleportTarget  bank 4 $9EBC. Picks a random diagonal spot 2 squares away;
 * teleports there if its tile is walkable, else walks on. */
void Wizzrobe_Blue_ChooseTeleportTarget(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_BeginTeleporting  bank 4 $9EEB. Starts a Blue Wizzrobe teleport of $20 pixels in the
 * current ObjDir and aligns it to a square. */
void Wizzrobe_Blue_BeginTeleporting(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer  bank 4 $9EFC. Starts a walking phase: ObjTimer
 * = Random,X OR $70, then aligns to the nearest square. */
void Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_AlignWithNearestSquare  bank 4 $9F02. Snaps the object to the nearest 16-pixel square: X
 * to a multiple of $10, Y to a multiple of $10 minus 3. */
void Wizzrobe_Blue_AlignWithNearestSquare(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_SetYAlignedToSquare  bank 4 $9F10. Second entry: A = a Y coordinate; stores (A AND $F0) - 3
 * in ObjY,X and returns it in A. */
u8   Wizzrobe_SetYAlignedToSquare(u8 y /*A*/, u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_GetCollidableTile  bank 4 $9F2C. Tests the tile in front of a Wizzrobe (or Ganon) for its
 * facing direction ObjDir. */
bool Wizzrobe_GetCollidableTile(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_GetCollidableTileForDir  bank 4 $9F2E. Tests the tile at the object's position plus the test
 * offset of an 8-way direction. */
bool Wizzrobe_GetCollidableTileForDir(u8 wizzrobe_index /*X*/, u8 dir /*Y*/);
/* asm:Wizzrobe_GetBaseCollidableTile  bank 4 $9F4B. Reads the tile at (ObjX, ObjY + $0B) and compares it
 * with the room's first unwalkable tile. */
bool Wizzrobe_GetBaseCollidableTile(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_TryShooting  bank 4 $9F58. Lets a Blue Wizzrobe shoot magic shot $58 when it faces Link
 * along its row or column. */
void Wizzrobe_Blue_TryShooting(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_Blue_TryShooting_Return  bank 4 $9F7E. Shared exit of the shooting routines. */
void Wizzrobe_Blue_TryShooting_Return(void);
/* asm:Wizzrobe_Blue_TryShooting_CheckColumn  bank 4 $9F7F. Column half of Wizzrobe_Blue_TryShooting: shoots
 * if Link is in the monster's column and it faces him. */
void Wizzrobe_Blue_TryShooting_CheckColumn(u8 wizzrobe_index /*X*/);
/* asm:Wizzrobe_ShootMagicShot58  bank 4 $9F98. Shoots the Blue Wizzrobe's magic shot (object type $58). */
void Wizzrobe_ShootMagicShot58(void);
/* asm:Wizzrobe_ShootMagicShot  bank 4 $9F9A. Shoots a magic shot of the given object type from the monster,
 * with the magic sound. */
void Wizzrobe_ShootMagicShot(u8 shot_type /*A*/);
/* asm:Wizzrobe_Red_Update  bank 4 $9FA9. Updates a Red Wizzrobe (type $24): counts ObjState down and runs
 * the handler for its top two bits. */
void Wizzrobe_Red_Update(u8 wizzrobe_index /*X*/);  /* clobbers X */
/* asm:Wizzrobe_Red_State1FadeOut  bank 4 $9FED. Red Wizzrobe state group 1 ($7F-$40), fading out: flickers
 * for 16 frames. */
void Wizzrobe_Red_State1FadeOut(u8 wizzrobe_index /*X*/);  /* clobbers X */
/* asm:Wizzrobe_Red_State3Appear  bank 4 $9FFD. Red Wizzrobe state group 3 ($FF-$C0): at $FF picks where to
 * appear; $FE-$C0 fades in (63 frames). */
void Wizzrobe_Red_State3Appear(u8 wizzrobe_index /*X*/, bool carry_in /*C*/);  /* clobbers X */
/* asm:Wizzrobe_Red_State0Hidden  bank 4 $A034. Red Wizzrobe state group 0 ($3F-$00), hidden: does nothing
 * (not drawn, no collisions) for 64 frames. */
void Wizzrobe_Red_State0Hidden(void);
/* asm:Wizzrobe_Red_State2Solid  bank 4 $A035. Red Wizzrobe state group 2 ($BF-$80), solid for 64 frames:
 * shoots magic shot $59 at state $B0. */
void Wizzrobe_Red_State2Solid(u8 wizzrobe_index /*X*/);  /* clobbers X */
/* asm:Wizzrobe_DrawAndCheckCollisions  bank 4 $A040. Tests a Wizzrobe against Link's weapons and against
 * Link, then draws it. */
void Wizzrobe_DrawAndCheckCollisions(u8 wizzrobe_index /*X*/);  /* clobbers X */

#define Wizzrobe_Blue_DirStepsX (&MEM[0x9E87])  /* asm:Wizzrobe_Blue_DirStepsX  bank 4 $9E87; TABLE: X step of Wizzrobe_Blue_Move; index = direction value $00-$0A (8-way); value = signed pixels. */
#define Wizzrobe_Blue_DirStepsY (&MEM[0x9E92])  /* asm:Wizzrobe_Blue_DirStepsY  bank 4 $9E92; TABLE: Y step of Wizzrobe_Blue_Move; index = direction value $00-$0A (8-way); value = signed pixels. */
#define Wizzrobe_Blue_TeleportTargetOffsetsX (&MEM[0x9EB0])  /* asm:Wizzrobe_Blue_TeleportTargetOffsetsX  bank 4 $9EB0; TABLE: X offset of the teleport target; index = random 0-3; value = signed pixels (-$20 or +$20). */
#define Wizzrobe_Blue_TeleportTargetOffsetsY (&MEM[0x9EB4])  /* asm:Wizzrobe_Blue_TeleportTargetOffsetsY  bank 4 $9EB4; TABLE: Y offset of the teleport target; index = random 0-3; value = signed pixels (-$20 or +$20). */
#define Wizzrobe_Blue_TeleportDirs (&MEM[0x9EB8])  /* asm:Wizzrobe_Blue_TeleportDirs  bank 4 $9EB8; TABLE: diagonal direction of the teleport; index = random 0-3; value = direction bits. */
#define Wizzrobe_TileTestOffsetsX (&MEM[0x9F18])  /* asm:Wizzrobe_TileTestOffsetsX  bank 4 $9F18; TABLE: X offset of the Wizzrobe tile test point; index = direction value - 1 ($00-$09); pixels. */
#define Wizzrobe_TileTestOffsetsY (&MEM[0x9F22])  /* asm:Wizzrobe_TileTestOffsetsY  bank 4 $9F22; TABLE: Y offset of the Wizzrobe tile test point; index = direction value - 1 ($00-$09); signed pixels. */
#define Wizzrobe_Red_Update_JumpTable (&MEM[0x9FC1])  /* asm:Wizzrobe_Red_Update_JumpTable  bank 4 $9FC1; TABLE: Red Wizzrobe handlers; index = ObjState >> 6. */
#define Wizzrobe_Red_AppearOffsetsX (&MEM[0x9FC9])  /* asm:Wizzrobe_Red_AppearOffsetsX  bank 4 $9FC9; TABLE: X offset from Link where a Red Wizzrobe appears; index = Random,X AND $0F; signed pixels. */
#define Wizzrobe_Red_AppearOffsetsY (&MEM[0x9FD9])  /* asm:Wizzrobe_Red_AppearOffsetsY  bank 4 $9FD9; TABLE: Y offset from Link where a Red Wizzrobe appears; index = Random,X AND $0F; signed pixels. */
#define Wizzrobe_Red_AppearDirs (&MEM[0x9FE9])  /* asm:Wizzrobe_Red_AppearDirs  bank 4 $9FE9; TABLE: facing direction of an appearing Red Wizzrobe; index = Random,X AND 3; direction bits. */

/* ---- bank4/gleeok-manhandla-gohma-inits ---- */
/* asm:Gleeok_Init  bank 4 $A08D. Initializes Gleeok (types $42-$45): neck segment positions, HP and mask of
 * slots 1-6, head timing. */
void Gleeok_Init(void);  /* clobbers X */
/* asm:Manhandla_Init  bank 4 $A10C. Initializes Manhandla (type $3C): makes object slots 1-4 the hands and
 * slot 5 the base. */
void Manhandla_Init(u8 manhandla_index /*X*/);
/* asm:Gohma_Init  bank 4 $A161. Initializes Gohma (types $33, $34): arrow-only mask, shoot timer 1, position
 * ($80, $70). */
void Gohma_Init(u8 gohma_index /*X*/);
/* asm:Gleeok_InitFlyingHead  bank 4 $A179. Initializes a flying Gleeok head (type $46) as a fast blue
 * Keese-style flyer. */
void Gleeok_InitFlyingHead(u8 head_index /*X*/);

#define Gleeok_SegmentStartYs (&MEM[0xA087])  /* asm:Gleeok_SegmentStartYs  bank 4 $A087; TABLE: start Y of the 6 stored segments of every Gleeok neck; index = segment (object slot - 1); pixels. */
#define Manhandla_BaseFrameImagesAndAttrs (&MEM[0xA100])  /* asm:Manhandla_BaseFrameImagesAndAttrs  bank 4 $A100; TABLE: start value of Manhandla_ObjFrame; index = segment 0-4 (slots 1-5); frame image and sprite bits. */
#define Manhandla_SegmentOffsetsX (&MEM[0xA105])  /* asm:Manhandla_SegmentOffsetsX  bank 4 $A105; TABLE: X offset of a Manhandla segment from the base; index = segment 0-4; signed pixels. */
#define Manhandla_SegmentOffsetsY (&MEM[0xA107])  /* asm:Manhandla_SegmentOffsetsY  bank 4 $A107; TABLE: Y offset of a Manhandla segment from the base; index = segment 0-4; signed pixels. */

/* ---- bank4/manhandla ---- */
/* asm:Manhandla_Update  bank 4 $A187. Updates one Manhandla segment: the base steers and speeds up all, each
 * moves, collides, draws. */
void Manhandla_Update(u8 segment_index /*X*/);  /* clobbers X */
/* asm:Manhandla_CheckCollisions  bank 4 $A225. Checks one segment against Link and his weapons; handles the
 * death of a hand and of the base. */
u8   Manhandla_CheckCollisions(u8 segment_index /*X*/);  /* returns X */
/* asm:Manhandla_SetAllSegmentsDirection  bank 4 $A285. Sets the facing direction of all five segments
 * (object slots 1-5). */
void Manhandla_SetAllSegmentsDirection(u8 direction /*A*/);
/* asm:Manhandla_Move  bank 4 $A28E. Moves a segment by its 16-bit speed along its direction and turns it
 * around at the room boundary. */
void Manhandla_Move(u8 segment_index /*X*/);
/* asm:Manhandla_Draw  bank 4 $A2EF. Draws one segment from its "frame image and sprite attributes" byte
 * (Manhandla_ObjFrame). */
void Manhandla_Draw(u8 segment_index /*X*/);  /* clobbers X */

/* ---- bank4/gohma ---- */
/* asm:Gohma_Update  bank 4 $A316. Updates Gohma: moves it out and back, runs the eye's open/closed cycle,
 * shoots, draws, collides. */
void Gohma_Update(u8 gohma_index /*X*/);  /* clobbers X */
/* asm:Gohma_AnimateAndDraw  bank 4 $A3E3. Draws Gohma: the eye at its position with the given frame image,
 * then the legs on both sides. */
u8   Gohma_AnimateAndDraw(u8 eye_image /*A*/, u8 gohma_index /*X*/);  /* returns X */
/* asm:Gohma_DrawLegsOneSide  bank 4 $A3FA. Draws the legs on one side of Gohma, $10 pixels left or right of
 * the eye. */
u8   Gohma_DrawLegsOneSide(u8 gohma_index /*X*/, u8 side /*Y*/);  /* returns X */
/* asm:Gohma_SetSpriteAttributes  bank 4 $A419. Sets both sprite attribute bytes to Gohma's palette row:
 * object type - $32 (1 for $33, 2 for $34). */
void Gohma_SetSpriteAttributes(u8 gohma_index /*X*/);
/* asm:Gohma_CheckCollisions  bank 4 $A422. Checks Gohma's collisions with Link and his weapons in five
 * parts, 8 pixels apart. */
void Gohma_CheckCollisions(u8 gohma_index /*X*/);  /* clobbers X */
/* asm:Gohma_HandleWeaponCollision  bank 4 $A440. Decides what a weapon that got past Gohma's invincibility
 * mask does: harm through the eye, or parry. */
void Gohma_HandleWeaponCollision(u8 gohma_index /*X*/, u8 weapon_index /*Y*/);

#define Gohma_LegOffsetsX (&MEM[0xA3E1])  /* asm:Gohma_LegOffsetsX  bank 4 $A3E1; TABLE: X offset of Gohma's leg sprites from ObjX; index = side (0 left, 1 right); value = pixels. */

/* ---- bank4/gleeok ---- */
/* asm:Gleeok_UpdateFlyingHead  bank 4 $A477. Updates a cut-off flying Gleeok head (type $46): flies, may
 * shoot a fireball, draws, harms Link. */
void Gleeok_UpdateFlyingHead(u8 head_index /*X*/);  /* clobbers X */
/* asm:Gleeok_ControlFlyingHeadFlight  bank 4 $A4AC. Runs the flying Gleeok head's current flight state. */
void Gleeok_ControlFlyingHeadFlight(u8 head_index /*X*/);
/* asm:Flyer_GleeokHeadDecideState  bank 4 $A4BA. Flying Gleeok head flight state 1: picks chase (Random+1,X
 * < $D0) or wander; turn counter 6. */
void Flyer_GleeokHeadDecideState(u8 head_index /*X*/);
/* asm:Gleeok_Update  bank 4 $A4DE. Updates Gleeok (types $42-$45): draws the body, then moves, draws and
 * hit-tests every living neck. */
void Gleeok_Update(void);  /* clobbers X */
/* asm:Gleeok_FetchNeckAddrs  bank 4 $A54D. Loads the addresses of the current neck's X, Y and head movement
 * arrays. */
void Gleeok_FetchNeckAddrs(u8 *neck_index /*X*/, u8 *last_byte /*Y*/);
/* asm:Gleeok_MoveNeck_DivideBy4Unsigned  bank 4 $A571. Gleeok_MoveNeck branches here when the head is not
 * left of the base: A = distance / 4. */
void Gleeok_MoveNeck_DivideBy4Unsigned(u8 distance /*A*/);  /* clobbers X */
/* asm:Gleeok_MoveNeck  bank 4 $A576. Bends the current neck (object slots 1-5) so its segments follow the
 * head. */
void Gleeok_MoveNeck(void);  /* clobbers X */
/* asm:Gleeok_MoveNeck_StoreRefDistance  bank 4 $A585. Both paths of Gleeok_MoveNeck join here with A =
 * signed (head X - base X) / 4. */
void Gleeok_MoveNeck_StoreRefDistance(u8 quarter_x /*A*/, bool negative /*N*/);  /* clobbers X */
/* asm:Gleeok_CalcSegmentLimits  bank 4 $A621. Derives the three neck segment spacing limits of one axis from
 * a quarter head-to-base distance. */
void Gleeok_CalcSegmentLimits(u8 quarter_distance /*A*/, u8 axis /*X*/);
/* asm:Gleeok_StretchNeck  bank 4 $A643. Moves one middle neck segment 2 pixels away from or toward the next
 * segment, or leaves it. */
void Gleeok_StretchNeck(u8 middle /*X*/);
/* asm:Gleeok_ExpandSegment  bank 4 $A687. Moves a neck segment 2 pixels away from the next segment,
 * horizontally or vertically at random. */
void Gleeok_ExpandSegment(u8 middle /*X*/);
/* asm:Gleeok_StepSegmentYMinus2  bank 4 $A696. Shared tail: turns the prepared segment Y + 2 into segment Y
 * - 2. */
void Gleeok_StepSegmentYMinus2(u8 middle /*X*/, u8 plus_two /*Y*/);
/* asm:Gleeok_StoreSegmentY  bank 4 $A69A. Shared tail: stores the Y register as the Y of the segment in slot
 * 2+X. */
void Gleeok_StoreSegmentY(u8 middle /*X*/, u8 y /*Y*/);
/* asm:Gleeok_IgnoreSegment  bank 4 $A69C. Segment handler that does nothing (also the return of the handlers
 * above). */
void Gleeok_IgnoreSegment(void);
/* asm:Gleeok_ContractSegmentY  bank 4 $A69D. Moves a neck segment 2 pixels toward the next segment
 * vertically. */
void Gleeok_ContractSegmentY(u8 middle /*X*/);
/* asm:Gleeok_ExpandSegmentX  bank 4 $A6AA. Horizontal half of Gleeok_ExpandSegment: X + 2 if this segment's
 * X >= the next one's, else - 2. */
void Gleeok_ExpandSegmentX(u8 middle /*X*/);
/* asm:Gleeok_ContractSegmentX  bank 4 $A6B5. Moves a neck segment 2 pixels toward the next segment
 * horizontally. */
void Gleeok_ContractSegmentX(u8 middle /*X*/);
/* asm:Gleeok_StepSegmentXMinus2  bank 4 $A6BE. Shared tail: turns the prepared segment X + 2 into segment X
 * - 2. */
void Gleeok_StepSegmentXMinus2(u8 middle /*X*/, u8 plus_two /*Y*/);
/* asm:Gleeok_StoreSegmentX  bank 4 $A6C2. Shared tail: stores the Y register as the X of the segment in slot
 * 2+X. */
void Gleeok_StoreSegmentX(u8 middle /*X*/, u8 x /*Y*/);
/* asm:Gleeok_ContractSegmentXOrY  bank 4 $A6C5. Moves a neck segment toward the next one, horizontally or
 * vertically at random. */
void Gleeok_ContractSegmentXOrY(u8 middle /*X*/);

#define Gleeok_FlyingHeadFlight_JumpTable (&MEM[0xA4B2])  /* asm:Gleeok_FlyingHeadFlight_JumpTable  bank 4 $A4B2; TABLE: flight state handlers of the flying Gleeok head; index = Flyer_ObjFlyingState. */
#define Gleeok_NeckXAddrsLo (&MEM[0xA4C6])  /* asm:Gleeok_NeckXAddrsLo  bank 4 $A4C6; TABLE: low address bytes of each neck's segment X array; index = neck 0-3; Gleeok_NeckXs0-3. */
#define Gleeok_NeckXAddrsHi (&MEM[0xA4CA])  /* asm:Gleeok_NeckXAddrsHi  bank 4 $A4CA; TABLE: high address bytes of each neck's segment X array; index = neck 0-3. */
#define Gleeok_NeckYAddrsLo (&MEM[0xA4CE])  /* asm:Gleeok_NeckYAddrsLo  bank 4 $A4CE; TABLE: low address bytes of each neck's segment Y array; index = neck 0-3; Gleeok_NeckYs0-3. */
#define Gleeok_NeckYAddrsHi (&MEM[0xA4D2])  /* asm:Gleeok_NeckYAddrsHi  bank 4 $A4D2; TABLE: high address bytes of each neck's segment Y array; index = neck 0-3. */
#define Gleeok_NeckHeadInfoAddrsLo (&MEM[0xA4D6])  /* asm:Gleeok_NeckHeadInfoAddrsLo  bank 4 $A4D6; TABLE: low address bytes of each neck's head movement block; index = neck 0-3; Gleeok_HeadInfo0-3. */
#define Gleeok_NeckHeadInfoAddrsHi (&MEM[0xA4DA])  /* asm:Gleeok_NeckHeadInfoAddrsHi  bank 4 $A4DA; TABLE: high address bytes of each neck's head movement block; index = neck 0-3. */
#define Gleeok_StretchNeck_JumpTable (&MEM[0xA675])  /* asm:Gleeok_StretchNeck_JumpTable  bank 4 $A675; TABLE: segment handlers of Gleeok_StretchNeck; index = h + 3 * v (h = horizontal limits reached, */

/* ---- bank4/gleeok-head-body ---- */
/* asm:Gleeok_WriteHeadOrBaseSpriteAndCheckCollisions  bank 4 $A6CB. Draws a Gleeok head or neck base in a
 * fixed front sprite record, then checks its collisions. */
void Gleeok_WriteHeadOrBaseSpriteAndCheckCollisions(u8 tile /*A*/, u8 segment /*X*/);  /* clobbers X */
/* asm:Gleeok_DrawNeckAndCheckCollisions  bank 4 $A6E5. Draws the current neck from the head (slot 5) down to
 * the base (slot 1) and checks collisions. */
void Gleeok_DrawNeckAndCheckCollisions(void);  /* clobbers X */
/* asm:Gleeok_DrawSegmentAndCheckCollisions  bank 4 $A6E7. Loop entry: draws the segment in slot X (tile $DC
 * for the head, $DA for the others). */
void Gleeok_DrawSegmentAndCheckCollisions(u8 segment /*X*/);  /* clobbers X */
/* asm:Gleeok_CheckSegmentCollisions  bank 4 $A6FA. Checks the head (slot 5) or base (slot 1) against Link
 * and his weapons; handles a cut-off head. */
void Gleeok_CheckSegmentCollisions(u8 segment /*X*/);  /* clobbers X */
/* asm:Gleeok_MoveHead  bank 4 $A7A4. Moves the attached head (slot 5) of the current neck one step of its
 * weaving pattern. */
void Gleeok_MoveHead(void);
/* asm:Gleeok_MoveHead_Return  bank 4 $A7FA. Shared return of Gleeok_MoveHead and of the segment loop in
 * Gleeok_CheckSegmentCollisions. */
void Gleeok_MoveHead_Return(void);
/* asm:Gleeok_DecHeadDelay  bank 4 $A7FB. Counts down the head's start delay by one move instead of moving it
 * (part of Gleeok_MoveHead). */
void Gleeok_DecHeadDelay(void);
/* asm:Gleeok_ChangeCoordinateBySpeedFlag  bank 4 $A7FF. Adds 1 to A or subtracts 1 from it, according to a
 * step flag. */
u8   Gleeok_ChangeCoordinateBySpeedFlag(u8 coordinate /*A*/, bool step_plus /*Z*/);
/* asm:Gleeok_DecAnimTimerAndDrawBody  bank 4 $A81F. Body animation timer still running: count it down and
 * draw the current frame. */
void Gleeok_DecAnimTimerAndDrawBody(void);  /* clobbers X */
/* asm:Gleeok_DrawBody  bank 4 $A825. Animates and draws Gleeok's body: 6 sprites in 2 rows of 3 at a fixed
 * place. */
void Gleeok_DrawBody(void);  /* clobbers X */
/* asm:Gleeok_WriteBodySprites  bank 4 $A844. Writes the six body sprites of the current animation frame
 * (second entry of Gleeok_DrawBody). */
void Gleeok_WriteBodySprites(void);  /* clobbers X */

#define Gleeok_BodyTiles0 (&MEM[0xA809])  /* asm:Gleeok_BodyTiles0  bank 4 $A809; TABLE: Gleeok body tiles, animation frame 1; index = row * 3 + column (2 rows of 3); value = tile. */
#define Gleeok_BodyTiles1 (&MEM[0xA80F])  /* asm:Gleeok_BodyTiles1  bank 4 $A80F; TABLE: Gleeok body tiles, animation frames 0 and 2; index = row * 3 + column; value = tile. */
#define Gleeok_BodyTiles2 (&MEM[0xA815])  /* asm:Gleeok_BodyTiles2  bank 4 $A815; TABLE: Gleeok body tiles, animation frame 3; index = row * 3 + column; value = tile. */
#define Gleeok_BodyTileOffsets (&MEM[0xA81B])  /* asm:Gleeok_BodyTileOffsets  bank 4 $A81B; TABLE: offset of a frame's six tiles from Gleeok_BodyTiles0; index = GleeokBodyAnimationFrame 0-3; */

/* ---- bank4/zelda-lanmola-inits ---- */
/* asm:Zelda_Init  bank 4 $A8CA. Places Zelda in object slot 1 and the fire prison's four fires in slots 2-5. */
void Zelda_Init(void);  /* clobbers X */
/* asm:Lanmola_Init  bank 4 $A8E4. Makes the ten Lanmola segments (two worms of five) in object slots
 * $01-$0A. */
void Lanmola_Init(void);

#define Zelda_RoomObjXs (&MEM[0xA8C0])  /* asm:Zelda_RoomObjXs  bank 4 $A8C0; TABLE: start X of the objects in Zelda's room; index = object slot - 1 (0 = Zelda, 1-4 = prison */
#define Zelda_RoomObjYs (&MEM[0xA8C5])  /* asm:Zelda_RoomObjYs  bank 4 $A8C5; TABLE: start Y of the objects in Zelda's room; index = object slot - 1 (0 = Zelda, 1-4 = prison */

/* ---- bank4/patra-ganon-inits ---- */
/* asm:Patra_Init  bank 4 $A92E. Sets up Patra and turns object slots $02-$09 into its eight children. */
void Patra_Init(u8 patra_index /*X*/);
/* asm:Ganon_Init  bank 4 $A96F. Sets up Ganon and starts the opening scene of his room by halting Link. */
void Ganon_Init(u8 ganon_index /*X*/);

/* ---- bank4/zelda-guard-fire ---- */
/* asm:Zelda_Update  bank 4 $A987. Draws Zelda and, once Link stands in front of her, halts him and starts
 * the fanfare. */
void Zelda_Update(u8 zelda_index /*X*/);  /* clobbers X */
/* asm:Zelda_Update_Return  bank 4 $A9B7. Shared return of Zelda_Update and Zelda_State1WaitForEnding. */
void Zelda_Update_Return(void);
/* asm:Zelda_State1WaitForEnding  bank 4 $A9B8. Zelda state 1: draws Link once, then switches the game to
 * mode $13. The code reads Zelda's timer after */
void Zelda_State1WaitForEnding(u8 zelda_index /*X*/);  /* clobbers X */
/* asm:FirePrison_Update  bank 4 $A9D8. Animates a prison fire and checks it against Link and his weapons; a
 * killed fire becomes type $5D. */
void FirePrison_Update(u8 fire_index /*X*/);  /* clobbers X */
/* asm:DeadDummy_SetObjType  bank 4 $A9E5. Changes the object in slot X to type $5D (dead dummy); its dying
 * metastate carries on. */
void DeadDummy_SetObjType(u8 obj_index /*X*/);
/* asm:FirePrison_Update_Return  bank 4 $A9EA. Shared return of FirePrison_Update (also used by
 * Lanmola_Update). */
void FirePrison_Update_Return(void);

/* ---- bank4/lanmola ---- */
/* asm:Lanmola_Update  bank 4 $A9EB. Updates one Lanmola segment: moves it, draws it, takes weapon hits and
 * shortens the worm on a kill. */
void Lanmola_Update(u8 segment_index /*X*/);  /* clobbers X */
/* asm:Lanmola_UpdateHead_Return  bank 4 $AA6F. Shared RTS for the early exits of Lanmola_UpdateHead. */
void Lanmola_UpdateHead_Return(void);
/* asm:Lanmola_UpdateHead  bank 4 $AA70. Steers a Lanmola head: passes directions down the chain every 8
 * pixels, picks a new one every 16. */
void Lanmola_UpdateHead(u8 head_index /*X*/);
/* asm:Lanmola_Move  bank 4 $AB24. Moves a Lanmola segment Lanmola_Speed pixels (1 or 2) in its direction. */
void Lanmola_Move(u8 segment_index /*X*/);

/* ---- bank4/patra ---- */
/* asm:Patra_Update  bank 4 $AB66. Updates Patra: flies, draws, checks collisions, and switches the
 * children's orbit pattern. */
void Patra_Update(u8 patra_index /*X*/);  /* clobbers X */
/* asm:Patra_ControlFlight  bank 4 $ABAE. Runs Patra's flight state (Flyer_ObjFlyingState,X) through the
 * table below. */
void Patra_ControlFlight(u8 patra_index /*X*/);
/* asm:Patra_DecideFlightState  bank 4 $ABBC. Flight state 1: picks chase (Random,X >= $40) or wander
 * (Random,X < $40) with turn counter 8. */
void Patra_DecideFlightState(u8 patra_index /*X*/);
/* asm:Patra_UpdateChild  bank 4 $ABDA. Updates a Patra child: state 0 waits for its turn to appear above
 * Patra, state 1 orbits. */
void Patra_UpdateChild(u8 child_index /*X*/);  /* clobbers X */
/* asm:Patra_UpdateChild_State1Orbit  bank 4 $AC1D. Patra child state 1: follows Patra, steps its orbit
 * angle, moves along the orbit, draws, collides. */
void Patra_UpdateChild_State1Orbit(u8 child_index /*X*/);  /* clobbers X */
/* asm:Patra_DrawChild  bank 4 $AC71. Draws a Patra child with sprite palette 2, a new animation frame every
 * 2 frames. */
u8   Patra_DrawChild(u8 child_index /*X*/);  /* returns X */

#define Patra_ManeuverTimes (&MEM[0xAB64])  /* asm:Patra_ManeuverTimes  bank 4 $AB64; TABLE: frames until the next orbit-pattern switch is allowed; index = Y left by the collision */
#define Patra_ControlFlight_JumpTable (&MEM[0xABB4])  /* asm:Patra_ControlFlight_JumpTable  bank 4 $ABB4; TABLE: Patra's flight state handlers; index = Flyer_ObjFlyingState,X. */
#define Patra_ChildStartAngles (&MEM[0xABCF])  /* asm:Patra_ChildStartAngles  bank 4 $ABCF; TABLE: angle the child in slot $02 must have for a later child to appear above Patra; */
#define Patra_Child1RotationCosineBits (&MEM[0xABD6])  /* asm:Patra_Child1RotationCosineBits  bank 4 $ABD6; TABLE: type $25 child: number of high bits of the cosine used for the Y step; index = */
#define Patra_Child2RotationBits (&MEM[0xABD7])  /* asm:Patra_Child2RotationBits  bank 4 $ABD7; TABLE: type $26 child: number of high sine and cosine bits used for both steps; index = */
#define Patra_Child1RotationSineBits (&MEM[0xABD8])  /* asm:Patra_Child1RotationSineBits  bank 4 $ABD8; TABLE: type $25 child: number of high bits of the sine used for the X step; index = */

/* ---- bank4/ganon ---- */
/* asm:Ganon_Update  bank 4 $AC7D. Updates Ganon: runs the handler of the current scene phase
 * (Ganon_ScenePhase). */
void Ganon_Update(u8 ganon_index /*X*/);  /* clobbers X */
/* asm:Ganon_ScenePhase0_LiftInDark  bank 4 $AC89. Scene phase 0: Link holds up a Triforce piece in the dark;
 * then the room fades to light. */
void Ganon_ScenePhase0_LiftInDark(u8 ganon_index /*X*/);  /* clobbers X */
/* asm:Ganon_ScenePhase1_LiftInLight  bank 4 $ACC6. Scene phase 1: Link holds up the Triforce piece in the
 * lit room until his timer ($C0) runs out. */
void Ganon_ScenePhase1_LiftInLight(u8 ganon_index /*X*/);  /* clobbers X */
/* asm:Ganon_DrawBodyFrame0  bank 4 $ACDC. Draws Ganon with animation frame 0 (the pose used during the entry
 * scene). */
void Ganon_DrawBodyFrame0(u8 ganon_index /*X*/);  /* clobbers X */
/* asm:Ganon_ScenePhase2_Fight  bank 4 $ACE4. Scene phase 2, the fight: collisions, then the blue (state 0)
 * or brown state, or the death. */
void Ganon_ScenePhase2_Fight(u8 ganon_index /*X*/);  /* clobbers X */
/* asm:Ganon_RandomizeLocation  bank 4 $ACFB. Puts Ganon at Y = $A0 and X = $30 (FrameCounter even) or $B0
 * (FrameCounter odd). */
void Ganon_RandomizeLocation(u8 ganon_index /*X*/);
/* asm:Ganon_MoveAndShoot  bank 4 $AD0A. Blue Ganon, not visible: steps his animation frame, moves 1 pixel,
 * shoots every $40 frames. */
void Ganon_MoveAndShoot(u8 ganon_index /*X*/);  /* clobbers X */
/* asm:Ganon_UpdateBrownState  bank 4 $AD2F. Brown Ganon: counts ObjState down every other frame; at 0 he
 * turns blue at a new start spot. */
void Ganon_UpdateBrownState(u8 ganon_index /*X*/);  /* clobbers X */
/* asm:Ganon_DrawBodyAndReturn  bank 4 $AD49. Draws Ganon's body and returns; shared by the blue, brown and
 * dying code. */
void Ganon_DrawBodyAndReturn(u8 ganon_index /*X*/);  /* clobbers X */
/* asm:Ganon_UpdateDying  bank 4 $AD4D. Ganon's death: counts Ganon_ObjDyingCount up each frame; body, then
 * ashes and burst, then the item. */
void Ganon_UpdateDying(u8 ganon_index /*X*/);  /* clobbers X */

#define Ganon_Update_JumpTable (&MEM[0xAC83])  /* asm:Ganon_Update_JumpTable  bank 4 $AC83; TABLE: scene phase handlers; index = Ganon_ScenePhase. */
#define Ganon_StartXs (&MEM[0xAD2D])  /* asm:Ganon_StartXs  bank 4 $AD2D; TABLE: Ganon's start X coordinates; index = FrameCounter AND 1; value = pixels. */

/* ---- bank4/ganon-draw-collisions ---- */
/* asm:Ganon_SetUpBurstRays  bank 4 $ADB1. Places the 8 death-burst rays at Ganon's ashes and gives each its
 * direction. */
void Ganon_SetUpBurstRays(u8 ganon_index /*X*/);
/* asm:Ganon_DrawCloud  bank 4 $ADCC. Draws one death-burst cloud at ([00], [01]): frame image $0C at cloud
 * distance >= 6, $0D below. */
u8   Ganon_DrawCloud(u8 ganon_index /*X*/);  /* returns X */
/* asm:Ganon_DrawBurst  bank 4 $ADEB. Draws the death burst: 8 clouds closing in on the ashes and 8 rays
 * flying outward. */
void Ganon_DrawBurst(u8 ganon_index /*X*/);  /* clobbers X */
/* asm:Ganon_GetCurCloudLeft  bank 4 $AE6D. Sets [00] to the X of the burst clouds left of the ashes (ObjX -
 * cloud distance). */
void Ganon_GetCurCloudLeft(u8 ganon_index /*X*/);
/* asm:Ganon_GetCurCloudRight  bank 4 $AE76. Sets [00] to the X of the burst clouds right of the ashes (ObjX
 * + cloud distance). */
void Ganon_GetCurCloudRight(u8 ganon_index /*X*/);
/* asm:Ganon_GetCurCloudTop  bank 4 $AE7F. Sets [01] to the Y of the burst clouds above the ashes (ObjY -
 * cloud distance). */
void Ganon_GetCurCloudTop(u8 ganon_index /*X*/);
/* asm:Ganon_GetCurCloudBottom  bank 4 $AE88. Sets [01] to the Y of the burst clouds below the ashes (ObjY +
 * cloud distance). */
void Ganon_GetCurCloudBottom(u8 ganon_index /*X*/);
/* asm:Ganon_DrawBody  bank 4 $AEB5. Draws Ganon's 32x32 body as four 16x16 quarters for the current
 * animation frame. */
void Ganon_DrawBody(u8 ganon_index /*X*/);  /* clobbers X */
/* asm:Ganon_CheckCollisions  bank 4 $AEE4. Ganon's collision rules: hurts Link on contact, takes sword hits
 * while invisible, arrow when brown. */
u8   Ganon_CheckCollisions(u8 ganon_index /*X*/);  /* returns X */
/* asm:Ganon_AppendPaletteRowTransferRecord_Brown  bank 4 $AF6D. Queues Ganon's brown palette ($07, $17,
 * $30), used while he is vulnerable to the silver arrow. */
u8   Ganon_AppendPaletteRowTransferRecord_Brown(void);  /* returns X */
/* asm:Ganon_AppendPaletteRowTransferRecord_Blue  bank 4 $AF71. Queues Ganon's blue palette ($16, $2C, $3C),
 * used when the brown state ends. */
void Ganon_AppendPaletteRowTransferRecord_Blue(void);  /* clobbers X */
/* asm:Ganon_AppendPaletteRowTransferRecord_Triforce  bank 4 $AF75. Queues the palette for the ashes and the
 * Triforce of Power ($27, $06, $16) when Ganon bursts. */
bool Ganon_AppendPaletteRowTransferRecord_Triforce(u8 *x_out /*X*/);
/* asm:Ganon_DrawAshes  bank 4 $AF9F. Draws Ganon's pile of ashes (frame image $0B) at his position. */
u8   Ganon_DrawAshes(u8 ganon_index /*X*/);  /* returns X */
/* asm:Ganon_ActivateRoomItem  bank 4 $AFA7. Makes the room item (the Triforce of Power in Ganon's room)
 * appear, unless active or already taken. */
void Ganon_ActivateRoomItem(void);

#define Ganon_BurstDirs (&MEM[0xAD95])  /* asm:Ganon_BurstDirs  bank 4 $AD95; TABLE: direction of each death-burst ray; index = ray 0-7 (object slot $02-$09); value = direction */
#define Ganon_BurstSpriteAttrs (&MEM[0xAD9D])  /* asm:Ganon_BurstSpriteAttrs  bank 4 $AD9D; TABLE: sprite attribute bits of each burst ray; index = object slot ($02-$09; entries 0-1 unused); */
#define Ganon_BurstTiles (&MEM[0xADA7])  /* asm:Ganon_BurstTiles  bank 4 $ADA7; TABLE: sprite tile of each burst ray; index = object slot ($02-$09; entries 0-1 unused); */
#define Ganon_FrameImages (&MEM[0xAE91])  /* asm:Ganon_FrameImages  bank 4 $AE91; TABLE: frame images of Ganon's body; index = animation frame (0-5) * 4 + quarter (0 top left, */
#define Ganon_SpriteOffsetsX (&MEM[0xAEA9])  /* asm:Ganon_SpriteOffsetsX  bank 4 $AEA9; TABLE: X offset of each body quarter from ObjX; index = quarter 0-3; value = pixels. */
#define Ganon_SpriteOffsetsY (&MEM[0xAEAD])  /* asm:Ganon_SpriteOffsetsY  bank 4 $AEAD; TABLE: Y offset of each body quarter from ObjY; index = quarter 0-3; value = pixels. */
#define Ganon_SpriteHFlips (&MEM[0xAEB1])  /* asm:Ganon_SpriteHFlips  bank 4 $AEB1; TABLE: horizontal flip flag of each body quarter; index = quarter 0-3; value = 1 flipped (the right */
#define Ganon_PaletteTransferRecord (&MEM[0xAF5C])  /* asm:Ganon_PaletteTransferRecord  bank 4 $AF5C; DATA: template of the PPU transfer record for Ganon's palette: address $3F1C (sprite palette row 3, */
#define Ganon_PaletteColorSets (&MEM[0xAF64])  /* asm:Ganon_PaletteColorSets  bank 4 $AF64; TABLE: three sets of the 3 colours written over the template; index = 0-8, a set ends at index */

/* ---- bank4/drop-items ---- */
/* asm:Obj_ExtractStartHp  bank 4 $B000. Extracts one object type's starting HP from a packed byte of
 * Obj_TypeHpPairs. */
u8   Obj_ExtractStartHp(u8 hp_pair /*A*/);
/* asm:Sample_PlayBossDeathCry  bank 4 $B010. Requests the boss death sounds: DMC sample 2 (the boss cry) and
 * noise effect $80. */
void Sample_PlayBossDeathCry(void);
/* asm:Drop_SetUpItem  bank 4 $B06A. Decides what a monster that finished dying drops, and makes the slot
 * that item or frees it. */
void Drop_SetUpItem(u8 item_index /*X*/);
/* asm:Drop_UpdateItem  bank 4 $B0FC. Updates a dropped item (type $60): ages it, draws it, and lets Link or
 * his weapons take it. */
void Drop_UpdateItem(u8 item_index /*X*/);  /* clobbers X */
/* asm:Obj_DestroyMonster_Bank4  bank 4 $B15F. Frees an object slot: type 0, no knockback, timer, state and
 * invincibility timer cleared. */
void Obj_DestroyMonster_Bank4(u8 obj_index /*X*/);

#define Drop_NoDropTypes (&MEM[0xB01B])  /* asm:Drop_NoDropTypes  bank 4 $B01B; TABLE: object types that never drop an item; index = 0-6; value = object type. */
#define Drop_Group0Types (&MEM[0xB022])  /* asm:Drop_Group0Types  bank 4 $B022; TABLE: object types of drop group 0; index = 0-5; value = object type. */
#define Drop_Group1Types (&MEM[0xB028])  /* asm:Drop_Group1Types  bank 4 $B028; TABLE: object types of drop group 1; index = 0-8; value = object type. */
#define Drop_Group2Types (&MEM[0xB031])  /* asm:Drop_Group2Types  bank 4 $B031; TABLE: object types of drop group 2; index = 0-8; value = object type. */
#define Drop_GroupRowOffsets (&MEM[0xB03A])  /* asm:Drop_GroupRowOffsets  bank 4 $B03A; TABLE: offset of each group's row in Drop_ItemTable; index = drop group 0-3; value = group * 10. */
#define Drop_GroupRates (&MEM[0xB03E])  /* asm:Drop_GroupRates  bank 4 $B03E; TABLE: drop rate; index = drop group 0-3; value = threshold: an unforced drop happens when the */
#define Drop_ItemTable (&MEM[0xB042])  /* asm:Drop_ItemTable  bank 4 $B042; TABLE: dropped item ids; index = drop group * 10 + WorldKillCycle (0-9); value = item id */
#define Drop_ItemTakerObjSlots (&MEM[0xB0F8])  /* asm:Drop_ItemTakerObjSlots  bank 4 $B0F8; TABLE: object slots whose position can pick up a dropped item; index = 0-3 (tested 3 down to 0); */

/* ---- bank4/shoot-helpers-candle ---- */
/* asm:Shooter_ShootIfWanted  bank 4 $B179. Makes a shot of type A for the monster in slot X, if that monster
 * currently wants to shoot. */
bool Shooter_ShootIfWanted(u8 shot_type /*A*/, u8 shooter_index /*X*/, u8 *shot_index /*Y in-out*/);
/* asm:Shooter_ShootLimited  bank 4 $B180. Makes an object of type [00] in a free monster slot, enforcing the
 * limit of 4 counted shots. */
bool Shooter_ShootLimited(u8 *new_index /*Y*/);
/* asm:Shooter_Shoot  bank 4 $B195. Makes an object of type [00] in slot EmptyMonsterSlot at the shooter's
 * position and direction. */
bool Shooter_Shoot(u8 *new_index /*Y*/);
/* asm:Shooter_ReturnDidNotShoot  bank 4 $B1BC. Shared failure exit of the three routines above: returns C =
 * 0. */
bool Shooter_ReturnDidNotShoot(void);
/* asm:Candle_UpdateRoomLight  bank 4 $B1BE. Runs the dark-room lighting state machine (CandleState): start
 * the fade, run it, or do nothing. */
void Candle_UpdateRoomLight(void);  /* clobbers X */
/* asm:Candle_State0Begin  bank 4 $B1CA. CandleState 0: in a dark room, starts the fade to light (cycle $C0)
 * and goes to state 1. */
void Candle_State0Begin(void);
/* asm:Candle_IncState  bank 4 $B1D9. Advances CandleState to the next state (shared by states 0 and 1). */
void Candle_IncState(void);
/* asm:Candle_State2Done  bank 4 $B1DC. CandleState 2 (room lit): nothing to do. Also the shared return of
 * the candle states. */
void Candle_State2Done(void);
/* asm:Candle_StopBrightening  bank 4 $B1DD. End of the fade: clears IsRoomBrightening and goes to
 * CandleState 2. */
void Candle_StopBrightening(void);
/* asm:Candle_State1Brightening  bank 4 $B1E4. CandleState 1: steps the fade to light; when it is finished,
 * ends the brightening. */
void Candle_State1Brightening(void);  /* clobbers X */
/* asm:Room_IsDark_Bank4  bank 4 $B1EA. Tests whether a room is a dark dungeon room. */
bool Room_IsDark_Bank4(u8 room_id /*Y*/);  /* returns !Z */

#define Candle_UpdateRoomLight_JumpTable (&MEM[0xB1C4])  /* asm:Candle_UpdateRoomLight_JumpTable  bank 4 $B1C4; TABLE: handlers of Candle_UpdateRoomLight; index = CandleState 0-2. */

/* ---- bank4/fairy-flyer-common ---- */
/* asm:Fairy_Init  bank 4 $B1F4. Turns a new item object into a flying fairy: jingle, facing up, speed $7F,
 * top speed $A0. */
void Fairy_Init(u8 fairy_index /*X*/);
/* asm:Flyer_ResetState  bank 4 $B20B. Zeroes a flyer's position fraction, turn count, distance, flight state
 * and invincibility timer. */
void Flyer_ResetState(u8 flyer_index /*X*/);
/* asm:Fairy_Update  bank 4 $B21D. Runs the fairy item for one frame: flight state, movement, then drawing. */
void Fairy_Update(u8 fairy_index /*X*/);  /* clobbers X */
/* asm:Fairy_Draw  bank 4 $B223. Draws a fairy at the object's position, flapping between two frames every 4
 * frames. */
void Fairy_Draw(u8 fairy_index /*X*/);  /* clobbers X */
/* asm:Fairy_ControlFlight  bank 4 $B235. Dispatches the fairy item's flight state (Flyer_ObjFlyingState,X:
 * 0-3). */
void Fairy_ControlFlight(u8 fairy_index /*X*/);
/* asm:Fairy_DecideFlightState  bank 4 $B243. Fairy flight state 1: go to state 3 (wander) with the turn
 * counter at 6. */
void Fairy_DecideFlightState(u8 fairy_index /*X*/);
/* asm:Fairy_DoNothingInFlightState2  bank 4 $B24D. Fairy flight state 2: returns at once. Also the RTS of
 * Fairy_DecideFlightState. */
void Fairy_DoNothingInFlightState2(void);
/* asm:Flyer_State5Delay  bank 4 $B256. Flight state 5: wait for ObjTimer,X to run out, then go to state 0
 * (speed up). */
void Flyer_State5Delay(u8 flyer_index /*X*/);
/* asm:Flyer_State4SlowDown  bank 4 $B260. Flight state 4: lose 1 speed unit per frame; below $20 start a
 * random delay and go to state 5. */
void Flyer_State4SlowDown(u8 flyer_index /*X*/);
/* asm:Flyer_State0SpeedUp  bank 4 $B266. Flight state 0: gain 1 speed unit per frame; at the room's top
 * speed go to state 1 (decide). */
void Flyer_State0SpeedUp(u8 flyer_index /*X*/);
/* asm:Flyer_SetFlyingState  bank 4 $B27A. Stores A as the flight state of slot X and returns. Tail of the
 * speed states; also jumped to. */
void Flyer_SetFlyingState(u8 flying_state /*A*/, u8 flyer_index /*X*/);
/* asm:Flyer_CompareMaxSpeed  bank 4 $B27E. Tail of Flyer_State0SpeedUp and Flyer_State4SlowDown: A = speed
 * AND $E0 (nonzero); state 1 once A >= top speed. */
void Flyer_CompareMaxSpeed(u8 speed_bits /*A*/, u8 flyer_index /*X*/);
/* asm:Flyer_Move  bank 4 $B288. Moves a flyer 1 pixel along its 8-way direction whenever its position
 * fraction overflows. */
void Flyer_Move(u8 flyer_index /*X*/);
/* asm:Flyer_BoundByRoom  bank 4 $B2CD. Tests an 8-way mover against the room bounds and reverses its
 * direction if it crossed one. */
void Flyer_BoundByRoom(u8 flyer_index /*X*/);
/* asm:Dir_ReverseObjDir8  bank 4 $B2E2. Turns an 8-way mover around (180 degrees); a Moldorm head defers the
 * turn instead. */
void Dir_ReverseObjDir8(u8 mover_index /*X*/);
/* asm:Flyer_BoundByRoom_Return  bank 4 $B2F8. Shared exit of Flyer_BoundByRoom and Dir_ReverseObjDir8. */
void Flyer_BoundByRoom_Return(void);
/* asm:Moldorm_DeferBounce  bank 4 $B2F9. Moldorm part of Dir_ReverseObjDir8: a head stores the reversed
 * direction for its next turn. */
void Moldorm_DeferBounce(u8 segment_index /*X*/, u8 reverse_index /*Y*/);
/* asm:Moldorm_DeferBounce_Return  bank 4 $B307. Shared exit of Moldorm_DeferBounce and Flyer_State2Chase. */
void Moldorm_DeferBounce_Return(void);
/* asm:Flyer_State2Chase  bank 4 $B308. Flight state 2: every $10 frames turn one step toward the chase
 * target; then state 1. */
void Flyer_State2Chase(u8 flyer_index /*X*/);
/* asm:Flyer_GoToState1Decide  bank 4 $B311. Sets flight state 1 (decide) for slot X. Shared by
 * Flyer_State2Chase and Flyer_State3Wander. */
void Flyer_GoToState1Decide(u8 flyer_index /*X*/);
/* asm:Flyer_State2Chase_DelayAndTurn  bank 4 $B316. Part of Flyer_State2Chase: starts the $10-frame delay,
 * then falls into the turn. */
void Flyer_State2Chase_DelayAndTurn(u8 flyer_index /*X*/);
/* asm:Dir_TurnObjTowardTarget8  bank 4 $B31A. Turns an 8-way mover at most one 45-degree step, toward the
 * chase target when a test allows it. */
void Dir_TurnObjTowardTarget8(u8 mover_index /*X*/);
/* asm:Dir_TurnObjTowardTarget8_ScanCandidates  bank 4 $B359. Candidate loop of Dir_TurnObjTowardTarget8
 * (step 2). */
void Dir_TurnObjTowardTarget8_ScanCandidates(u8 mover_index /*X*/, u8 index /*Y*/);
/* asm:Dir_TurnObjTowardTarget8_NextCandidate  bank 4 $B364. Advances to the next candidate (one step
 * clockwise); after the third, turns clockwise. */
void Dir_TurnObjTowardTarget8_NextCandidate(u8 mover_index /*X*/, u8 index /*Y*/);
/* asm:Dir_SetObjDir8FromIndex  bank 4 $B36A. Sets ObjDir,X to Dir_EightWayDirs[Y]. Also the tail of
 * Dir_TurnObjRandomly8. */
void Dir_SetObjDir8FromIndex(u8 mover_index /*X*/, u8 index /*Y*/);
/* asm:Dir_TurnObjTowardTarget8_Return  bank 4 $B36F. Shared exit of Dir_TurnObjTowardTarget8. */
void Dir_TurnObjTowardTarget8_Return(void);
/* asm:Dir_TurnObjTowardTarget8_TestCandidate  bank 4 $B370. Test of step 2 in Dir_TurnObjTowardTarget8: A =
 * candidate direction, [00] = target direction. */
void Dir_TurnObjTowardTarget8_TestCandidate(u8 candidate /*A*/, u8 mover_index /*X*/, u8 index /*Y*/);
/* asm:Flyer_State3Wander  bank 4 $B378. Flight state 3: every $10 frames turn at random
 * (Dir_TurnObjRandomly8); then state 1. */
void Flyer_State3Wander(u8 flyer_index /*X*/);
/* asm:Dir_TurnObjRandomly8  bank 4 $B388. Turns an 8-way mover one 45-degree step clockwise,
 * counter-clockwise, or not at all, at random. */
void Dir_TurnObjRandomly8(u8 mover_index /*X*/);
/* asm:Dir_GetObjDir8Index  bank 4 $B39F. Finds the 8-way index (0-7, clockwise from up) of an object's
 * direction in Dir_EightWayDirs. */
u8   Dir_GetObjDir8Index(u8 mover_index /*X*/);  /* returns Y */
/* asm:Dir_GetObjDir8Index_Return  bank 4 $B3AC. Shared exit of Dir_GetObjDir8Index and Flyer_State3Wander. */
void Dir_GetObjDir8Index_Return(void);

#define Fairy_ControlFlight_JumpTable (&MEM[0xB23B])  /* asm:Fairy_ControlFlight_JumpTable  bank 4 $B23B; TABLE: fairy item flight handlers; index = Flyer_ObjFlyingState; value = routine address. */
#define Dir_EightWayDirs (&MEM[0xB24E])  /* asm:Dir_EightWayDirs  bank 4 $B24E; TABLE: the 8 directions in clockwise order; index = 8-way direction index 0-7 (+1 = 45 degrees */

/* ---- bank4/orbit-rotation-math ---- */
/* asm:Obj_MoveAlongOrbit  bank 4 $B3BD. Moves an orbiting object one frame along its circle, from its angle
 * and q-speed. */
u8   Obj_MoveAlongOrbit(u8 cosine_bits /*A*/, u8 orbiter_index /*X*/, u8 sine_bits /*Y*/);
/* asm:Math_ShiftMultiply  bank 4 $B43A. Multiplies A by the top Y bits of [00], giving a 16-bit product in
 * [02] (low) and [03] (high). */
void Math_ShiftMultiply(u8 multiplicand /*A*/, u8 bits /*Y*/);
/* asm:Obj_DecreaseOrbitAngle  bank 4 $B459. Subtracts a 16-bit amount from an orbiting object's angle and
 * wraps it to $00-$1F. */
void Obj_DecreaseOrbitAngle(u8 step_lo /*A*/, u8 orbiter_index /*X*/);

#define Math_OrbitSines (&MEM[0xB3AD])  /* asm:Math_OrbitSines  bank 4 $B3AD; TABLE: half sine wave, amplitude $80; index = angle AND $0F (16 steps = 180 degrees); */

/* ---- bank5/submenu-states ---- */
/* asm:Submenu_UpdateAndDrawMeters  bank 5 $8000. Runs one frame of the submenu state machine, then updates
 * the heart and rupee meters. */
void Submenu_UpdateAndDrawMeters(void);  /* clobbers X */
/* asm:Submenu_Update  bank 5 $8006. Dispatches on SubmenuState through the UW table (CurLevel nonzero) or
 * the OW table. */
void Submenu_Update(void);  /* clobbers X */
/* asm:Submenu_BeginScrollDown  bank 5 $8038. Submenu start state: hides sprites, redraws the map markers and
 * sets up the scroll-in. */
void Submenu_BeginScrollDown(void);  /* clobbers X */
/* asm:Submenu_Update_Return  bank 5 $8056. State 0 handler (submenu closed) and exit of the routine above:
 * returns. */
void Submenu_Update_Return(void);
/* asm:Submenu_CueAttrs1  bank 5 $8057. Submenu set-up state: cues the first set of submenu name table
 * attributes for NT 2. */
void Submenu_CueAttrs1(void);
/* asm:Submenu_SelectTransferBufAndIncState  bank 5 $8059. Sets TileBufSelector = A (a static transfer buffer
 * for this frame) and advances SubmenuState. */
void Submenu_SelectTransferBufAndIncState(u8 selector /*A*/);
/* asm:Submenu_CueAttrs2  bank 5 $805E. Submenu set-up state: cues the second set of submenu name table
 * attributes for NT 2. */
void Submenu_CueAttrs2(void);
/* asm:Submenu_CueBlankBottomRow  bank 5 $8062. Submenu set-up state: cues a blank row of tiles for the
 * bottom row of NT 2 ($2BA0). */
void Submenu_CueBlankBottomRow(void);
/* asm:Submenu_CueFirstRowUW  bank 5 $8066. UW state 5: cues one row transfer (first step of
 * SubmenuScrollProgress, $2B) without scrolling. */
void Submenu_CueFirstRowUW(void);  /* clobbers X */
/* asm:Submenu_CueTriforceText  bank 5 $806C. OW state 6: cues the transfer of the "TRIFORCE" text. */
void Submenu_CueTriforceText(void);
/* asm:Submenu_ScrollDownOW  bank 5 $8070. OW scroll-down state: transfers one submenu row, then scrolls like
 * the UW state below. */
void Submenu_ScrollDownOW(void);  /* clobbers X */
/* asm:Submenu_ScrollDownUW  bank 5 $8076. Scroll-down state: transfers one submenu row and scrolls the
 * submenu in by 3 pixels. */
void Submenu_ScrollDownUW(void);  /* clobbers X */
/* asm:Submenu_UpdateActive  bank 5 $80D4. Active state: draws the items, moves the cursor, and checks for
 * Start or the controller 2 exit. */
void Submenu_UpdateActive(void);  /* clobbers X */
/* asm:Submenu_ScrollUp  bank 5 $810F. Scroll-up state: scrolls the submenu out by 3 pixels a frame, then
 * closes it (SubmenuState = 0). */
void Submenu_ScrollUp(void);  /* clobbers X */
/* asm:Submenu_MovePositionMarkers  bank 5 $8130. Moves the status bar position markers (Link's, and the
 * Triforce's in UW) vertically by A pixels. */
void Submenu_MovePositionMarkers(u8 step /*A*/);  /* clobbers X */
/* asm:Submenu_Return  bank 5 $8151. Shared exit of the submenu routines above. */
void Submenu_Return(void);
/* asm:Submenu_BuildTriforceOW  bank 5 $819A. OW state 1: rebuilds the Triforce tiles in the Triforce row
 * transfer buffers from InvTriforce. */
void Submenu_BuildTriforceOW(void);  /* clobbers X */

#define Submenu_UpdateUW_JumpTable (&MEM[0x800F])  /* asm:Submenu_UpdateUW_JumpTable  bank 5 $800F; TABLE: UW submenu state handlers; index = SubmenuState (0-8); value = handler address. */
#define Submenu_UpdateOW_JumpTable (&MEM[0x8024])  /* asm:Submenu_UpdateOW_JumpTable  bank 5 $8024; TABLE: OW submenu state handlers; index = SubmenuState (0-9); value = handler address. */
#define Submenu_TriforceTileOffsets (&MEM[0x8152])  /* asm:Submenu_TriforceTileOffsets  bank 5 $8152; TABLE: where each Triforce piece's tiles go; index = (level - 1) * 3 + 0..2; value = byte offset */
#define Submenu_TriforceHeldTiles (&MEM[0x816A])  /* asm:Submenu_TriforceHeldTiles  bank 5 $816A; TABLE: tiles drawn for a Triforce piece that is held; index as Submenu_TriforceTileOffsets; */
#define Submenu_TriforceEmptyTiles (&MEM[0x8182])  /* asm:Submenu_TriforceEmptyTiles  bank 5 $8182; TABLE: tiles of the empty Triforce outline; index as Submenu_TriforceTileOffsets; value = tile */

/* ---- bank5/scroll-world ---- */
/* asm:Mode7Scroll_ScrollWorld  bank 5 $81DD. Advances the room scroll by one step in the direction Link
 * faces (mode 7 update, submode 3). */
void Mode7Scroll_ScrollWorld(void);  /* clobbers X */
/* asm:Mode7Scroll_ResetVScrollLo  bank 5 $8221. Clears VScrollAddrLo, then ends the scroll submode (shared
 * by the up and down scrolls). */
void Mode7Scroll_ResetVScrollLo(void);
/* asm:Mode7Scroll_ScrollWorld_IncSubmode  bank 5 $8225. Advances GameSubmode: the scroll is complete
 * (vertical or horizontal). */
void Mode7Scroll_ScrollWorld_IncSubmode(void);
/* asm:Mode7Scroll_ScrollWorldDownOrH  bank 5 $8228. Vertical step frame, Link not facing up: scrolls down
 * one row if he faces down, else horizontally. */
void Mode7Scroll_ScrollWorldDownOrH(u8 up_bit /*A*/);  /* clobbers X */
/* asm:Mode7Scroll_ScrollWorldH  bank 5 $8255. Horizontal part of the scroll step: scrolls left if Link faces
 * left, else tries right. */
void Mode7Scroll_ScrollWorldH(void);  /* clobbers X */
/* asm:Mode7Scroll_SwitchToNT1  bank 5 $8283. Sets OddBaseNameTableOverride = 1 so that the horizontal scroll
 * position is based on NT 1. */
void Mode7Scroll_SwitchToNT1(void);
/* asm:Mode7Scroll_ScrollWorld_Return  bank 5 $8287. Shared exit of the scroll routines in this file. */
void Mode7Scroll_ScrollWorld_Return(void);
/* asm:Mode7Scroll_ScrollWorldRight  bank 5 $8288. Scrolls right by [00] pixels if Link faces right;
 * otherwise does nothing. */
void Mode7Scroll_ScrollWorldRight(u8 left_bit /*A*/);

/* ---- bank5/mode7-scroll-init ---- */
/* asm:Mode7Scroll_InitSubmodes  bank 5 $82A8. Runs the mode 7 init step selected by GameSubmode. */
void Mode7Scroll_InitSubmodes(void);  /* clobbers X */
/* asm:Mode7Scroll_Init_Sub1  bank 5 $82BB. Mode 7 init step 1: finds the next room and lays out the room
 * that goes into name table 2. */
void Mode7Scroll_Init_Sub1(void);  /* clobbers X */
/* asm:Door_LayOutWithPrevOpened  bank 5 $82FB. Lays out the doors of the room in RoomId using
 * PrevOpenedDoors as the open doors (UW only). */
void Door_LayOutWithPrevOpened(void);  /* clobbers X */
/* asm:Mode7Scroll_Init_Sub0  bank 5 $830E. Mode 7 init step 0: sets the whirlwind's source room and undoes a
 * flute pond secret. */
void Mode7Scroll_Init_Sub0(void);
/* asm:Mode7Scroll_Init_Sub2  bank 5 $831F. Mode 7 init step 2: sends tile row CurRow of the laid-out room to
 * name table 2; one row a frame. */
void Mode7Scroll_Init_Sub2(void);  /* clobbers X */
/* asm:Mode7Scroll_Init_IncSubmode  bank 5 $833A. Advances GameSubmode (shared by init steps 0 and 2). */
void Mode7Scroll_Init_IncSubmode(void);
/* asm:Mode7Scroll_Init_Sub3And4_TransferAttrsToNT2  bank 5 $833D. Mode 7 init steps 3 and 4: cue the top,
 * then the bottom half of PlayAreaAttrs for name table 2. */
void Mode7Scroll_Init_Sub3And4_TransferAttrsToNT2(void);  /* clobbers X */
/* asm:Mode7Scroll_Init_Sub5  bank 5 $835C. Mode 7 init step 5: lays out the next room when going up, then
 * decides on a fade to black. */
void Mode7Scroll_Init_Sub5(void);  /* clobbers X */
/* asm:Mode7Scroll_Init_Sub6  bank 5 $839E. Mode 7 init step 6: runs the fade to black until it is done, then
 * finishes the init. */
void Mode7Scroll_Init_Sub6(void);  /* clobbers X */
/* asm:Mode7Scroll_Init_Finish  bank 5 $83A3. Ends mode 7 init: RoomId = NextRoomId, sprite-0 split armed,
 * mode update begins. */
void Mode7Scroll_Init_Finish(void);
/* asm:Mode7Scroll_Init_Return  bank 5 $83AD. Shared exit of the mode 7 init steps above. */
void Mode7Scroll_Init_Return(void);
/* asm:Scroll_WriteAndEnableSprite0  bank 5 $83B2. Sets IsSprite0CheckActive and writes Scroll_Sprite0Record
 * to sprite record 0. */
void Scroll_WriteAndEnableSprite0(void);
/* asm:Door_SetEnteringDoorwayOpened  bank 5 $83C2. Sets CurOpenedDoors to the single direction bit opposite
 * Link's facing. */
void Door_SetEnteringDoorwayOpened(void);
/* asm:Room_FillPlayAreaAttrs  bank 5 $83D7. Fills PlayAreaAttrs (6 rows of 8 attribute bytes) with a room's
 * outer and inner palettes. */
void Room_FillPlayAreaAttrs(u8 room_id /*A*/);  /* clobbers X */

#define Mode7Scroll_InitSubmodes_JumpTable (&MEM[0x82AD])  /* asm:Mode7Scroll_InitSubmodes_JumpTable  bank 5 $82AD; TABLE: mode 7 init steps; index = GameSubmode (0-6); value = handler address. */
#define Scroll_Sprite0Record (&MEM[0x83AE])  /* asm:Scroll_Sprite0Record  bank 5 $83AE; DATA: sprite record 0 used for the sprite-0 hit: Y $27, tile $61, attributes $20 (behind the */
#define Room_PaletteSelectorAttrs (&MEM[0x83D3])  /* asm:Room_PaletteSelectorAttrs  bank 5 $83D3; TABLE: name table attribute byte using one palette in all four quadrants; index = palette */

/* ---- bank5/mode7-scroll-update ---- */
/* asm:Mode7Scroll_UpdateSubmodeAndDrawLink  bank 5 $841E. Mode 7 update entry: runs the current scroll
 * submode, then draws Link (overworld only). */
void Mode7Scroll_UpdateSubmodeAndDrawLink(void);  /* clobbers X */
/* asm:Mode7Scroll_UpdateSubmode  bank 5 $8424. Dispatches to the mode 7 update routine for GameSubmode
 * (0-7). */
void Mode7Scroll_UpdateSubmode(void);  /* clobbers X */
/* asm:Mode7Scroll_Update_Sub0  bank 5 $8439. Submode 0: sets the scroll start position and first row or
 * column for Link's direction. */
void Mode7Scroll_Update_Sub0(void);  /* clobbers X */
/* asm:Mode7Scroll_Inc2Submodes  bank 5 $8452. Advances GameSubmode by 2 (0 -> 2 here; 4 -> 6 from
 * Mode7Scroll_Update_Sub4). */
void Mode7Scroll_Inc2Submodes(void);
/* asm:Mode7Scroll_Update_Sub0_Horizontal  bank 5 $8457. Submode 0, left or right: chooses the first
 * CurColumn value, then goes to submode 2. */
void Mode7Scroll_Update_Sub0_Horizontal(u8 down_bit /*A*/);  /* clobbers X */
/* asm:Mode7Scroll_Update_Sub0_Up  bank 5 $8471. Submode 0, up: sets the scroll start, fills the new room's
 * attributes, falls into submode 1's code. */
void Mode7Scroll_Update_Sub0_Up(void);  /* clobbers X */
/* asm:Mode7Scroll_Update_Sub1  bank 5 $847E. Submode 1 (up only): cues half of the new room's attributes for
 * NT 0 and advances the submode. */
void Mode7Scroll_Update_Sub1(void);  /* clobbers X */
/* asm:Transfer_ChoosePlayAreaAttrsHalfBySubmode  bank 5 $8484. Picks the top half of the play-area
 * attributes in submode 0, the bottom half in any other submode. */
u8   Transfer_ChoosePlayAreaAttrsHalfBySubmode(u8 *attrs_last /*Y*/);  /* clobbers X */
/* asm:Transfer_GetPlayAreaAttrsBottomHalf  bank 5 $848C. Turns a top-half attribute request into the
 * bottom-half one. */
u8   Transfer_GetPlayAreaAttrsBottomHalf(u8 addr_lo /*A*/, u8 *attrs_last /*Y*/);
/* asm:Mode7Scroll_Update_Sub2  bank 5 $8492. Submode 2: sets VScrollStartFrame so that a vertical scroll
 * moves its first row on the next frame. */
void Mode7Scroll_Update_Sub2(void);
/* asm:Mode7Scroll_Update_Sub3  bank 5 $84A4. Submode 3: scrolls one step and copies the row or column that
 * came into view to the transfer buffer. */
void Mode7Scroll_Update_Sub3(void);  /* clobbers X */
/* asm:Mode7Scroll_Update_Sub6  bank 5 $84BA. Submode 6: if the room just entered is a dark dungeon room,
 * sets CurRow = 0 and goes to submode 7. */
void Mode7Scroll_Update_Sub6(void);
/* asm:Mode7Scroll_Update_Sub7  bank 5 $84CC. Submode 7: ends the scroll and switches to mode 4 (enter room),
 * init submode 1. */
void Mode7Scroll_Update_Sub7(void);
/* asm:Mode7Scroll_Update_Sub4  bank 5 $84DF. Submode 4: cues the top half of the new room's attributes for
 * NT 0, unless scrolling up. */
void Mode7Scroll_Update_Sub4(void);  /* clobbers X */
/* asm:Mode7Scroll_Update_Sub4And5_TransferAttrs  bank 5 $84E8. Submodes 4 and 5: cue the top half (submode
 * 4) or bottom half (5) of the new room's attributes. */
void Mode7Scroll_Update_Sub4And5_TransferAttrs(void);  /* clobbers X */
/* asm:Transfer_CuePlayAreaAttrsHalfNT0AndAdvanceSubmode  bank 5 $8501. Cues a half of PlayAreaAttrs for
 * transfer to NT 0's attribute table ($23xx); advances GameSubmode. */
void Transfer_CuePlayAreaAttrsHalfNT0AndAdvanceSubmode(u8 addr_lo /*A*/, u8 attrs_last /*Y*/);  /* clobbers X */
/* asm:Transfer_CopyColumnOrRowToTileBuf  bank 5 $8506. Copies the current tile row, or else the current tile
 * column, of the new room to the transfer buffer. */
void Transfer_CopyColumnOrRowToTileBuf(void);  /* clobbers X */

#define Mode7Scroll_UpdateSubmode_JumpTable (&MEM[0x8429])  /* asm:Mode7Scroll_UpdateSubmode_JumpTable  bank 5 $8429; TABLE: mode 7 update submode handlers; index = GameSubmode; value = routine address. */

/* ---- bank5/sprite0-split-scroll ---- */
/* asm:Scroll_WaitSprite0AndSplit  bank 5 $8521. Waits for the sprite-0 hit, then sets the play area's scroll
 * for this frame (split-screen scroll). */
void Scroll_WaitSprite0AndSplit(void);  /* clobbers X */

/* ---- bank5/mode-inits-obj-lists ---- */
/* asm:Mode8Continue_Init  bank 5 $8600. Mode 8 (continue/save/retry menu) init: blanks the screen, then cues
 * the menu text. */
void Mode8Continue_Init(void);  /* clobbers X */
/* asm:ModeDSave_Init  bank 5 $861A. Mode $D (save) init: blanks the screen and makes sure save RAM is
 * formatted. */
void ModeDSave_Init(void);  /* clobbers X */
/* asm:Mode10Stairs_Init  bank 5 $8628. Mode $10 (stairs) init: if Link stands on an entrance tile, starts
 * the walk down into it. */
void Mode10Stairs_Init(void);  /* clobbers X */

#define Spawn_PosListAddrsLo (&MEM[0x8646])  /* asm:Spawn_PosListAddrsLo  bank 5 $8646; TABLE: low address bytes of the spawn position lists; index = bit number of Link's direction */
#define Spawn_PosListAddrsHi (&MEM[0x864A])  /* asm:Spawn_PosListAddrsHi  bank 5 $864A; TABLE: high address bytes of the spawn position lists; index as in Spawn_PosListAddrsLo. */
#define Spawn_PosListFacingRight (&MEM[0x864E])  /* asm:Spawn_PosListFacingRight  bank 5 $864E; TABLE: monster spawn spots when Link enters facing right; index = SpawnCycle 0-8; value = row in */
#define Spawn_PosListFacingLeft (&MEM[0x8657])  /* asm:Spawn_PosListFacingLeft  bank 5 $8657; TABLE: monster spawn spots when Link enters facing left; same format as Spawn_PosListFacingRight. */
#define Spawn_PosListFacingDown (&MEM[0x8660])  /* asm:Spawn_PosListFacingDown  bank 5 $8660; TABLE: monster spawn spots when Link enters facing down; same format as Spawn_PosListFacingRight. */
#define Spawn_PosListFacingUp (&MEM[0x8669])  /* asm:Spawn_PosListFacingUp  bank 5 $8669; TABLE: monster spawn spots when Link enters facing up; same format as Spawn_PosListFacingRight. */
#define Mode4Enter_WalkInGridOffsets (&MEM[0x8672])  /* asm:Mode4Enter_WalkInGridOffsets  bank 5 $8672; TABLE: Link's starting ObjGridOffset (signed pixels) when he enters a dungeon room; index = */
#define Spawn_ObjLists (&MEM[0x8676])  /* asm:Spawn_ObjLists  bank 5 $8676; DATA: the 30 room monster lists, 201 bytes of object types (0 = empty slot), addressed through */
#define Spawn_ObjListAddrs (&MEM[0x873F])  /* asm:Spawn_ObjListAddrs  bank 5 $873F; TABLE: addresses of the monster lists in Spawn_ObjLists; index = monster list id - $62 (0-29); value = */

/* ---- bank5/enter-room ---- */
/* asm:Mode4Enter_Init  bank 5 $877B. Mode 4 (enter room) init: runs submode 1, 2 or 3, or (submode 0) the
 * common room entry. */
void Mode4Enter_Init(void);  /* clobbers X */
/* asm:Palette_SetFadeCycleAndAdvanceSubmode  bank 5 $87B3. Starts a palette fade and advances the submode. */
void Palette_SetFadeCycleAndAdvanceSubmode(u8 fade_cycle /*A*/);
/* asm:Mode4Enter_Init_Sub3  bank 5 $87B9. Mode 4 init submode 3: runs the fade-in each frame; when it is
 * done, falls into the next label. */
void Mode4Enter_Init_Sub3(void);  /* clobbers X */
/* asm:Mode4Enter_Init_GoToSub0  bank 5 $87BE. Sets mode 4's submode to 0 (enter the room next frame) and
 * clears CandleState. */
void Mode4Enter_Init_GoToSub0(void);
/* asm:Room_EnterCommon  bank 5 $87C6. Common room entry: clears per-room state, places Link, creates the
 * room's monsters and tile object. */
void Room_EnterCommon(void);  /* clobbers X */
/* asm:Link_DrawBetweenRooms  bank 5 $8929. Draws Link for a frame between rooms; behind the background while
 * he is leaving underground. */
void Link_DrawBetweenRooms(void);  /* clobbers X */
/* asm:Room_SetUpTileObjOW  bank 5 $8941. Puts the overworld room's tile object in object slot $0B and
 * activates it. */
void Room_SetUpTileObjOW(void);

/* ---- bank5/spawn-positions ---- */
/* asm:Spawn_AssignPositions  bank 5 $896E. Gives the objects made on room entry their start positions (spawn
 * spots, cellar Keese, cave person). */
void Spawn_AssignPositions(void);  /* clobbers X */
/* asm:Spawn_IsSafeSpot  bank 5 $8A04. Tests whether an object may spawn where it is: walkable tile, and not
 * close to Link. */
bool Spawn_IsSafeSpot(u8 obj_index /*X*/, u8 spot_index /*Y*/, u8 *kept_spot_index /*Y*/);
/* asm:Spawn_IsFarFromLink  bank 5 $8A13. Tests whether an object is far enough from Link to spawn. */
bool Spawn_IsFarFromLink(u8 obj_index /*X*/);
/* asm:Spawn_ReturnUnsafe  bank 5 $8A2D. Shared "not safe" exit of the two tests above: returns C set. */
bool Spawn_ReturnUnsafe(void);

#define Mode9Cellar_KeeseXs (&MEM[0x8966])  /* asm:Mode9Cellar_KeeseXs  bank 5 $8966; TABLE: X of the four cellar Keese; index = 0-3 (object slot - 1); value = X in pixels. */
#define Mode9Cellar_KeeseYs (&MEM[0x896A])  /* asm:Mode9Cellar_KeeseYs  bank 5 $896A; TABLE: Y of the cellar Keese, in pixels. Only entry 0 ($9D) is ever read: the reader indexes it */

/* ---- bank5/mode11-death-init ---- */
/* asm:Mode11Death_Init  bank 5 $8A2F. Death mode init, run each frame: step 0 freezes the room and starts
 * Link's 33-frame flash. */
void Mode11Death_Init(void);  /* clobbers X */
/* asm:Mode11Death_Init_Sub1  bank 5 $8A60. Death mode init step 1: waits out the flash, then sets up the
 * death sequence and starts updating. */
void Mode11Death_Init_Sub1(void);  /* clobbers X */
/* asm:Audio_SilenceSongTune1AndSample  bank 5 $8A8E. Requests silence: $80 to tune channel 0 (stops the
 * song) and $80 as the effect request. */
void Audio_SilenceSongTune1AndSample(void);
/* asm:Mode11Death_Init_Return  bank 5 $8A96. Shared return of the routines above. */
void Mode11Death_Init_Return(void);

/* ---- bank5/shutters-door-flags ---- */
/* asm:RoomFlags_SetDoorOpened  bank 5 $8A97. Sets the saved "door opened" flag of one side of the current
 * room. */
u8   RoomFlags_SetDoorOpened(u8 door_direction_index /*X*/);  /* returns Y */
/* asm:RoomFlags_ClearDoorOpened  bank 5 $8AA0. Clears the saved "door opened" flag of one side of the
 * current room. */
void RoomFlags_ClearDoorOpened(u8 door_direction_index /*X*/);
/* asm:Shutter_OpenTriggered  bank 5 $8AAD. While ShutterTrigger is set, starts opening the room's next
 * closed shutter door. */
void Shutter_OpenTriggered(void);
/* asm:Door_TriggerOpen  bank 5 $8ADA. Starts a door's opening animation. */
void Door_TriggerOpen(u8 door_dir /*A*/);

/* ---- bank5/mode8-continue-mode10-stairs ---- */
/* asm:Mode8Continue_Update_Full  bank 5 $8AF4. Mode 8 update: moves the cursor with Select, confirms with
 * Start, flashes, then leaves the mode. */
void Mode8Continue_Update_Full(void);
/* asm:Mode10Stairs_Update_Full  bank 5 $8B8B. Mode $10 update: sinks Link into a cave or dungeon entrance,
 * then switches to ModeAfterStairs. */
void Mode10Stairs_Update_Full(void);  /* clobbers X */
/* asm:Link_AnimateAndDrawBehindBackground  bank 5 $8BA8. Animates and draws Link, then puts his sprites
 * behind the background (falls through). */
void Link_AnimateAndDrawBehindBackground(void);  /* clobbers X */
/* asm:Link_PutSpritesBehindBackground  bank 5 $8BAB. Sets the behind-background priority bit ($20) in the
 * attributes of Link's two sprites. */
void Link_PutSpritesBehindBackground(void);

#define Mode8Continue_CursorSpriteValues (&MEM[0x8AE3])  /* asm:Mode8Continue_CursorSpriteValues  bank 5 $8AE3; DATA: bytes 1-3 of the mode 8 cursor sprite (sprite 0): tile $F3, attributes $02, X $40. */
#define Mode8Continue_CursorYs (&MEM[0x8AE6])  /* asm:Mode8Continue_CursorYs  bank 5 $8AE6; TABLE: Y of the mode 8 cursor sprite; index = choice (0 continue, 1 save, 2 retry); value = pixels. */
#define Mode8Continue_ChoiceModes (&MEM[0x8AE9])  /* asm:Mode8Continue_ChoiceModes  bank 5 $8AE9; TABLE: game mode entered for each mode 8 choice; index = choice; value = GameMode. */
#define Mode8Continue_FlashTransferRecord (&MEM[0x8AEC])  /* asm:Mode8Continue_FlashTransferRecord  bank 5 $8AEC; DATA: transfer record that flashes the chosen line: PPU address $23D2 (patched per choice), control */
#define Mode8Continue_FlashAttrAddrsLo (&MEM[0x8AF1])  /* asm:Mode8Continue_FlashAttrAddrsLo  bank 5 $8AF1; TABLE: low byte of the attribute address ($23xx) of each mode 8 line; index = choice. */

/* ---- bank5/underworld-secrets ---- */
/* asm:Secret_CheckUnderworld  bank 5 $8BBC. Per-frame dungeon check: updates the all-dead flag, runs the
 * room's secret trigger, reveals item. */
void Secret_CheckUnderworld(void);  /* clobbers X */
/* asm:Secret_Trigger0None  bank 5 $8BE6. Secret trigger 0 (none): returns. Also the shared return of
 * Secret_CheckUnderworld. */
void Secret_Trigger0None(void);
/* asm:Secret_RunTrigger  bank 5 $8BE7. Jumps to the handler of a secret trigger type. */
bool Secret_RunTrigger(u8 trigger /*A*/);  /* clobbers X */
/* asm:Secret_UpdateRoomAllDead  bank 5 $8BFA. Flags the room as empty of monsters when no counting monster
 * is left in slots $01-$0C. */
void Secret_UpdateRoomAllDead(void);
/* asm:Secret_Trigger1AllDead  bank 5 $8C1A. Secret triggers 1 and 7: opens the shutters when no monsters are
 * left. */
bool Secret_Trigger1AllDead(void);
/* asm:Shutter_SetTrigger  bank 5 $8C1F. Shared tail of the triggers that open shutters: ShutterTrigger = 1,
 * returns C set. */
bool Shutter_SetTrigger(void);
/* asm:Secret_ReturnNotMet  bank 5 $8C26. Shared "condition not met" exit of the trigger handlers: returns C
 * clear. */
bool Secret_ReturnNotMet(void);
/* asm:Secret_Trigger2Ringleader  bank 5 $8C28. Secret trigger 2: once the ringleader in slot $01 is dead,
 * kills every other monster in the room. */
bool Secret_Trigger2Ringleader(void);
/* asm:Secret_Trigger4BlockShutters  bank 5 $8C4C. Secret trigger 4: opens the shutters once the push block
 * has been pushed all the way. */
bool Secret_Trigger4BlockShutters(void);
/* asm:Secret_Trigger5BlockStairs  bank 5 $8C53. Secret trigger 5: turns the tile object into stairs once the
 * push block has been pushed. */
bool Secret_Trigger5BlockStairs(void);  /* clobbers X */
/* asm:Secret_Trigger3PowerTriforce  bank 5 $8C6F. Secret trigger 3: opens the shutters once the Triforce of
 * Power has been taken. */
bool Secret_Trigger3PowerTriforce(void);
/* asm:Secret_Trigger6LifeOrMoney  bank 5 $8C76. Secret trigger 6: opens the shutters once slot $01 (the
 * life-or-money man) is empty. */
bool Secret_Trigger6LifeOrMoney(void);

#define Secret_RunTrigger_JumpTable (&MEM[0x8BEA])  /* asm:Secret_RunTrigger_JumpTable  bank 5 $8BEA; TABLE: secret trigger handlers; index = RoomAttrsF & 7; value = routine address. */

/* ---- bank5/mode11-death ---- */
/* asm:Mode11Death_Update_Full  bank 5 $8C7D. Death mode update: runs the step selected by GameSubmode
 * ($00-$0C). */
void Mode11Death_Update_Full(void);  /* clobbers X */
/* asm:Mode11Death_Update_Sub1  bank 5 $8C9C. Death step 1: starts the death tune, then cues the bottom half
 * of the play-area attributes. */
void Mode11Death_Update_Sub1(void);  /* clobbers X */
/* asm:Mode11Death_Update_Sub0  bank 5 $8CA1. Death step 0: cues the top half of the play-area attributes for
 * nametable 2. */
void Mode11Death_Update_Sub0(void);  /* clobbers X */
/* asm:Transfer_CuePlayAreaAttrsHalfNT2AndAdvanceSubmode  bank 5 $8CA4. Cues a transfer of half the play-area
 * attributes to nametable 2 ($2Bxx), then advances the submode. */
void Transfer_CuePlayAreaAttrsHalfNT2AndAdvanceSubmode(u8 addr_lo /*A*/, u8 attrs_last /*Y*/);  /* clobbers X */
/* asm:Transfer_CuePlayAreaAttrsHalfAndAdvanceSubmode  bank 5 $8CA6. Cues a transfer of half the play-area
 * attributes ($18 bytes), then advances the submode. */
void Transfer_CuePlayAreaAttrsHalfAndAdvanceSubmode(u8 addr_lo /*A*/, u8 addr_hi /*X*/, u8 attrs_last /*Y*/);  /* clobbers X */
/* asm:Mode11Death_Update_Sub2  bank 5 $8CAC. Death step 2: copies the play-area tiles to nametable 2, one
 * row per frame (rows 0-$15). */
void Mode11Death_Update_Sub2(void);  /* clobbers X */
/* asm:Mode11Death_Update_Sub3  bank 5 $8CBE. Death step 3: cues the static transfer of the death attributes,
 * top half (selector $60). */
void Mode11Death_Update_Sub3(void);
/* asm:Mode11Death_SelectTransferBufAndAdvanceSubmode  bank 5 $8CC0. Sets TileBufSelector = A and advances
 * the submode (jump to the shared helper). */
void Mode11Death_SelectTransferBufAndAdvanceSubmode(u8 selector /*A*/);
/* asm:Mode11Death_Update_Sub4  bank 5 $8CC3. Death step 4: cues the static transfer of the death attributes,
 * bottom half (selector $62). */
void Mode11Death_Update_Sub4(void);
/* asm:Mode11Death_Update_Sub5  bank 5 $8CC8. Death step 5: turns the sprite-0 split off and cues the death
 * background palette (selector $5E). */
void Mode11Death_Update_Sub5(void);
/* asm:Mode11Death_Update_Sub6  bank 5 $8CD1. Death step 6: clears bit 0 of CurPpuControl (selects an
 * even-numbered nametable). */
void Mode11Death_Update_Sub6(void);
/* asm:Mode11Death_AdvanceSubmode  bank 5 $8CD7. Shared tail: advances the submode and returns. */
void Mode11Death_AdvanceSubmode(void);
/* asm:Mode11Death_Update_Sub7Spin  bank 5 $8CDA. Death step 7: spins Link, one quarter turn every 5 frames,
 * until 4 full spins are done. */
void Mode11Death_Update_Sub7Spin(void);  /* clobbers X */
/* asm:Mode11Death_Update_Sub8Fade  bank 5 $8CFB. Death step 8: runs the palette fade (FadeCycle, series 6)
 * until its 4 steps are done. */
void Mode11Death_Update_Sub8Fade(void);  /* clobbers X */
/* asm:Mode11Death_Update_Sub9GreyLink  bank 5 $8D01. Death step 9: cues the grey palette row for dead Link
 * and starts an $18-frame wait. */
void Mode11Death_Update_Sub9GreyLink(void);
/* asm:Mode11Death_Update_SubASpark  bank 5 $8D0D. Death step $0A: after the wait, replaces Link by a spark
 * for $0F frames, then hides it. */
void Mode11Death_Update_SubASpark(void);  /* clobbers X */
/* asm:Mode11Death_SetTimerAndAdvanceSubmode  bank 5 $8D51. Shared tail: ObjTimer[$0B] = A, advances the
 * submode. */
void Mode11Death_SetTimerAndAdvanceSubmode(u8 frames /*A*/);
/* asm:Mode11Death_Update_Return  bank 5 $8D55. Shared return of the death steps. */
void Mode11Death_Update_Return(void);
/* asm:Mode11Death_Update_SubBGameOver  bank 5 $8D56. Death step $0B: after the wait, cues the GAME OVER text
 * and starts a $60-frame wait. */
void Mode11Death_Update_SubBGameOver(void);
/* asm:Mode11Death_Update_SubCEnd  bank 5 $8D63. Death step $0C: after the wait, counts the death and goes to
 * the continue menu (mode 8). */
void Mode11Death_Update_SubCEnd(void);  /* clobbers X */

#define Mode11Death_Update_Full_JumpTable (&MEM[0x8C82])  /* asm:Mode11Death_Update_Full_JumpTable  bank 5 $8C82; TABLE: death mode steps; index = GameSubmode; value = routine address. */

/* ---- bank5/border-input-mask ---- */
/* asm:Link_FilterInput  bank 5 $8D8C. Discards Link's newly pressed buttons (and, in dungeons, sideways
 * input) near the screen edges. */
void Link_FilterInput(void);
/* asm:Link_MaskInputInBorder  bank 5 $8DC5. Tests one coordinate of Link against one border bound and masks
 * ButtonsPressed when it is reached. */
void Link_MaskInputInBorder(u8 mask /*A*/, u8 bound_index /*Y*/);
/* asm:Link_MaskInputInBorder_Return  bank 5 $8DFF. Shared exit: the RTS of Link_MaskInputInBorder, also
 * branched to by Sword_Wield. */
void Link_MaskInputInBorder_Return(void);

#define Link_BorderBounds (&MEM[0x8D80])  /* asm:Link_BorderBounds  bank 5 $8D80; TABLE: border coordinates; index = set * 4 + side; value = X or Y coordinate of Link (pixels). */

/* ---- bank5/wield-items ---- */
/* asm:Sword_Wield  bank 5 $8E00. Starts a sword swing in object slot $0D when A is pressed. */
void Sword_Wield(void);  /* clobbers X */
/* asm:Link_WieldItem  bank 5 $8E1C. Starts the item selected for the B button by jumping through
 * Link_WieldItem_JumpTable. */
void Link_WieldItem(void);  /* clobbers X */
/* asm:Boomerang_Wield  bank 5 $8E38. Throws the boomerang from object slot $0F. */
void Boomerang_Wield(void);  /* clobbers X */
/* asm:Boomerang_Wield_Return  bank 5 $8E71. Shared exit of Link_WieldItem and Boomerang_Wield. */
void Boomerang_Wield_Return(void);
/* asm:Arrow_Wield  bank 5 $8E72. Shoots an arrow from object slot $12 for 1 rupee. */
void Arrow_Wield(void);  /* clobbers X */
/* asm:Link_WieldWeapon  bank 5 $8E8F. Activates the weapon in slot X in front of Link: used for the sword,
 * the arrow and the rod. */
void Link_WieldWeapon(u8 initial_state /*A*/, u8 weapon_index /*X*/);
/* asm:Link_WieldNothing  bank 5 $8EA6. Handler of B item slot 3 (bow): does nothing. Also the shared exit of
 * Arrow_Wield and Link_WieldWeapon. */
void Link_WieldNothing(void);
/* asm:Food_Wield  bank 5 $8EA7. Puts the food down in object slot $0F, $10 pixels ahead of Link. */
void Food_Wield(void);  /* clobbers X */
/* asm:Potion_Wield  bank 5 $8EB6. Drinks one potion dose: starts the heart refill and pauses the game. */
void Potion_Wield(void);
/* asm:Potion_Wield_Return  bank 5 $8EC6. Shared exit of Food_Wield, Potion_Wield, Rod_Wield and
 * Warp_CheckSubroomExit. */
void Potion_Wield_Return(void);
/* asm:Rod_Wield  bank 5 $8EC7. Starts a rod swing in object slot $12. */
void Rod_Wield(void);  /* clobbers X */

#define Boomerang_RangeLimits (&MEM[0x8E1A])  /* asm:Boomerang_RangeLimits  bank 5 $8E1A; TABLE: boomerang turn-back distance; index = InvMagicBoomerang (0 wooden, 1 magic); value = pixels, */
#define Link_WieldItem_JumpTable (&MEM[0x8E26])  /* asm:Link_WieldItem_JumpTable  bank 5 $8E26; TABLE: B item handlers; index = SelectedItemSlot (0-8); value = routine address. */

/* ---- bank5/cave-cellar-exits ---- */
/* asm:Warp_CheckSubroomExit  bank 5 $8ED7. Tests whether Link is leaving the cellar or cave he is in, and
 * starts mode $A if so. */
void Warp_CheckSubroomExit(void);
/* asm:ModeALeaveCellar_GoFromCellar  bank 5 $8F58. Makes room A the current room, marks it visited and
 * starts mode $A (leave cellar or cave). */
void ModeALeaveCellar_GoFromCellar(u8 room_id /*A*/);
/* asm:ModeALeaveCellar_GoFromCave  bank 5 $8F5D. Starts mode $A without changing RoomId: Link leaves a cave
 * back into the room it belongs to. */
void ModeALeaveCellar_GoFromCave(void);
/* asm:Mode_EndPrepareMode  bank 5 $8F61. Ends the current mode's update so the new GameMode starts with its
 * init next frame. */
void Mode_EndPrepareMode(void);
/* asm:Mode_EndPrepareMode_Return  bank 5 $8F72. Shared exit of Warp_CheckSubroomExit and
 * Mode_EndPrepareMode. */
void Mode_EndPrepareMode_Return(void);
/* asm:Warp_CheckCaveEdgeExit  bank 5 $8F73. Lets Link leave a cave by walking off a screen edge: turns the
 * edge's mode change into mode $A. */
void Warp_CheckCaveEdgeExit(void);  /* clobbers X */

/* ---- bank5/ladder ---- */
/* asm:Ladder_CheckAndDraw  bank 5 $8F7B. Maintains the laid-down ladder: puts it away, or draws it and
 * decides Link's moving direction on it. */
u8   Ladder_CheckAndDraw(void);  /* returns X */
/* asm:Ladder_SetMovingDirAndSelectLink  bank 5 $901F. Stores A as the moving direction and selects Link's
 * object slot. */
u8   Ladder_SetMovingDirAndSelectLink(u8 direction /*A*/);  /* returns X */

/* ---- bank5/edge-spawn-cell ---- */
/* asm:EdgeSpawn_FindNextCell  bank 5 $9024. Advances CurEdgeSpawnCell counterclockwise around the screen's
 * outer ring to the next open cell. */
void EdgeSpawn_FindNextCell(void);

/* ---- bank5/room-history-ow ---- */
/* asm:ModeBCave_Init  bank 5 $9080. Runs the current submode of the init of mode $B (entering an overworld
 * cave). */
void ModeBCave_Init(void);  /* clobbers X */
/* asm:ModeCShortcut_Init  bank 5 $9097. Runs the current submode of the init of mode $C (entering the
 * shortcut stairs cave). */
void ModeCShortcut_Init(void);  /* clobbers X */
/* asm:RoomHistory_ModifyObjCountOW  bank 5 $90AE. Reduces the monster count of the overworld room being
 * entered by its saved kill count. */
void RoomHistory_ModifyObjCountOW(void);
/* asm:RoomHistory_SaveKillCountOW  bank 5 $90E5. Adds the kills made in the overworld room being left to the
 * kill count in its room flags. */
void RoomHistory_SaveKillCountOW(void);
/* asm:Mode9Cellar_Init  bank 5 $910A. Runs the current submode of the init of mode 9 (entering a dungeon
 * cellar). */
void Mode9Cellar_Init(void);  /* clobbers X */
/* asm:Unused_DrawObjectNotMirroredOverLink_Bank5  bank 5 $9123. Unused copy of bank 4's
 * Sprite_DrawObjNotMirroredOverLink: draws object X unmirrored in sprites $10/$11. */
void Unused_DrawObjectNotMirroredOverLink_Bank5(u8 frame_image /*A*/, u8 obj_index /*X*/);  /* clobbers X */
/* asm:Unused_DrawObjectOverLinkTail_Bank5  bank 5 $9129. Unused shared tail of the copy above (bank 4:
 * Sprite_DrawObjMirroredOverLink after its LDY #$01). */
void Unused_DrawObjectOverLinkTail_Bank5(u8 frame_image /*A*/, u8 obj_index /*X*/, u8 mirrored /*Y*/);  /* clobbers X */

#define ModeBCave_Init_JumpTable (&MEM[0x9085])  /* asm:ModeBCave_Init_JumpTable  bank 5 $9085; TABLE: mode $B init submode handlers; index = GameSubmode (0-8); value = routine address. */
#define ModeCShortcut_Init_JumpTable (&MEM[0x909C])  /* asm:ModeCShortcut_Init_JumpTable  bank 5 $909C; TABLE: mode $C init submode handlers; index = GameSubmode (0-8); value = routine address. */
#define Mode9Cellar_Init_JumpTable (&MEM[0x910F])  /* asm:Mode9Cellar_Init_JumpTable  bank 5 $910F; TABLE: mode 9 init submode handlers; index = GameSubmode (0-9); value = routine address. */

/* ---- bank5/doorway ---- */
/* asm:Link_ModifyDirInDoorway  bank 5 $913F. Restricts Link's input direction to the axis he faces while he
 * is in a dungeon doorway. */
void Link_ModifyDirInDoorway(void);
/* asm:Unused_HideSpritesOverLink_Bank5  bank 5 $915F. Unused copy of bank 4's Sprite_HideOverLink: moves
 * sprites $10 and $11 off screen (Y = $F8). */
void Unused_HideSpritesOverLink_Bank5(void);
/* asm:Doorway_CheckLink  bank 5 $917C. Finds the dungeon doorway Link is at or in, touches its door, and
 * tracks DoorwayDir. */
void Doorway_CheckLink(void);  /* clobbers X */
/* asm:Doorway_GetLinkCoordsForDir  bank 5 $920F. Splits Link's position into the coordinate across a
 * direction's axis and the one along it. */
void Doorway_GetLinkCoordsForDir(u8 direction /*A*/);  /* clobbers X */

#define Doorway_RequiredCoords (&MEM[0x9168])  /* asm:Doorway_RequiredCoords  bank 5 $9168; TABLE: coordinate Link must have exactly on the axis across a doorway; index = reverse direction */
#define Doorway_BoundsMinOver (&MEM[0x916C])  /* asm:Doorway_BoundsMinOver  bank 5 $916C; TABLE: wide doorway span, lower bound (inclusive); index = reverse direction index; value = Link's */
#define Doorway_BoundsMaxOver (&MEM[0x9170])  /* asm:Doorway_BoundsMaxOver  bank 5 $9170; TABLE: wide doorway span, upper bound (exclusive); index = reverse direction index; value = pixels. */
#define Doorway_BoundsMinUnder (&MEM[0x9174])  /* asm:Doorway_BoundsMinUnder  bank 5 $9174; TABLE: narrow doorway span, lower bound (inclusive); index = reverse direction index; value = Link's */
#define Doorway_BoundsMaxUnder (&MEM[0x9178])  /* asm:Doorway_BoundsMaxUnder  bank 5 $9178; TABLE: narrow doorway span, upper bound (exclusive); index = reverse direction index; value = pixels. */

/* ---- bank5/touch-door ---- */
/* asm:Door_Touch  bank 5 $9220. Runs the handler of the door type Link is pushing against in a dungeon
 * doorway. */
void Door_Touch(u8 door_type /*A*/);
/* asm:Door_TouchWall  bank 5 $9235. Door type 1 (wall), and the shared "blocked" exit of the other handlers:
 * sets [0E] = $FF. */
void Door_TouchWall(void);
/* asm:Door_TouchOpen  bank 5 $9239. Door type 0 (open doorway): lets Link pass. Also the RTS of
 * Door_TouchWall. */
void Door_TouchOpen(void);
/* asm:Door_TouchFalseWall  bank 5 $923A. Door types 2 and 3 (false wall): makes Link push for the length of
 * a $18-frame timer, then pass. */
void Door_TouchFalseWall(void);
/* asm:Door_TouchBombable  bank 5 $924A. Door type 4 (bombable wall): lets Link pass only when the wall has
 * been opened. */
void Door_TouchBombable(void);
/* asm:Door_TouchShutter  bank 5 $9251. Door type 7 (shutter): lets Link pass only when it is open and no
 * door is opening or closing. */
void Door_TouchShutter(void);
/* asm:Door_TouchKey  bank 5 $926B. Door types 5 and 6 (locked door): passes if open; else spends a key (or
 * uses the magic key) to open. */
void Door_TouchKey(void);
/* asm:Door_Touch_BlockAtWall  bank 5 $928B. Blocks Link: jumps to Door_TouchWall. Shared by Door_TouchKey
 * and Door_Touch_BlockWhileTimer. */
void Door_Touch_BlockAtWall(void);
/* asm:Door_Touch_BlockWhileTimer  bank 5 $928E. Blocks Link while his ObjTimer (slot 0) is not 0; lets him
 * pass when it is 0. */
void Door_Touch_BlockWhileTimer(void);
/* asm:Door_Touch_Return  bank 5 $9292. Shared RTS of Door_TouchKey and Door_Touch_BlockWhileTimer: Link
 * passes. */
void Door_Touch_Return(void);

#define Door_Touch_JumpTable (&MEM[0x9225])  /* asm:Door_Touch_JumpTable  bank 5 $9225; TABLE: door type handlers; index = door type (0-7, from room attrs A and B); value = address. */

/* ---- bank5/room-history-uw ---- */
/* asm:RoomHistory_ModifyObjCountUW  bank 5 $9293. Reduces the monster count of the dungeon room being
 * entered by the kills banked for it. */
void RoomHistory_ModifyObjCountUW(void);
/* asm:RoomHistory_SaveKillCountUW  bank 5 $92D7. Banks the kills made in the dungeon room being left:
 * LevelKillCounts and room flags bits 6-7. */
void RoomHistory_SaveKillCountUW(void);

/* ---- bank5/boss-sound-door-face ---- */
/* asm:Sample_SetBossRoarUW  bank 5 $9328. Starts a dungeon room's looping boss roar, or silences it when the
 * boss is dead or it has none. */
void Sample_SetBossRoarUW(void);  /* clobbers X */
/* asm:Door_WriteFaceTileHorizontally  bank 5 $9400. Copies one tile of a door face to the dynamic transfer
 * buffer, reading the face row by row. */
bool Door_WriteFaceTileHorizontally(u8 buf_offset /*X*/, u8 *next_offset /*X*/);  /* returns Z */

#define Sample_BossRoarRequests (&MEM[0x9324])  /* asm:Sample_BossRoarRequests  bank 5 $9324; TABLE: boss roar sample requests; index = roar index (LevelBlockAttrsE bits 6-5); value = */

/* ---- bank5/room-layouts-ow ---- */

#define RoomLayout_RoomsOW (&MEM[0x9418])  /* asm:RoomLayout_RoomsOW  bank 5 $9418; DATA: overworld room layouts, 1936 bytes = 121 layouts ($00-$78) of 16 column descriptors each */
#define RoomLayout_CaveOW (&MEM[0x9BA8])  /* asm:RoomLayout_CaveOW  bank 5 $9BA8; TABLE: layout of an overworld cave (mode $B); index = column 0-15; value = column descriptor */
#define RoomLayout_ShortcutCaveOW (&MEM[0x9BB8])  /* asm:RoomLayout_ShortcutCaveOW  bank 5 $9BB8; TABLE: layout of the shortcut-stairs cave (mode $C); index = column 0-15; value = column */
#define RoomLayout_RoomOW7B (&MEM[0x9BC8])  /* asm:RoomLayout_RoomOW7B  bank 5 $9BC8; TABLE: overworld room layout $7B; index = column 0-15; value = column descriptor. */
#define RoomLayout_ColumnHeapOW0 (&MEM[0x9BD8])  /* asm:RoomLayout_ColumnHeapOW0  bank 5 $9BD8; TABLE: column heap 0 (53 bytes, 9 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOW1 (&MEM[0x9C0D])  /* asm:RoomLayout_ColumnHeapOW1  bank 5 $9C0D; TABLE: column heap 1 (49 bytes, 10 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOW2 (&MEM[0x9C3E])  /* asm:RoomLayout_ColumnHeapOW2  bank 5 $9C3E; TABLE: column heap 2 (66 bytes, 10 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOW3 (&MEM[0x9C80])  /* asm:RoomLayout_ColumnHeapOW3  bank 5 $9C80; TABLE: column heap 3 (68 bytes, 10 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOW4 (&MEM[0x9CC4])  /* asm:RoomLayout_ColumnHeapOW4  bank 5 $9CC4; TABLE: column heap 4 (50 bytes, 10 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOW5 (&MEM[0x9CF6])  /* asm:RoomLayout_ColumnHeapOW5  bank 5 $9CF6; TABLE: column heap 5 (60 bytes, 9 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOW6 (&MEM[0x9D32])  /* asm:RoomLayout_ColumnHeapOW6  bank 5 $9D32; TABLE: column heap 6 (59 bytes, 9 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOW7 (&MEM[0x9D6D])  /* asm:RoomLayout_ColumnHeapOW7  bank 5 $9D6D; TABLE: column heap 7 (59 bytes, 9 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOW8 (&MEM[0x9DA8])  /* asm:RoomLayout_ColumnHeapOW8  bank 5 $9DA8; TABLE: column heap 8 (62 bytes, 9 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOW9 (&MEM[0x9DE6])  /* asm:RoomLayout_ColumnHeapOW9  bank 5 $9DE6; TABLE: column heap 9 (65 bytes, 9 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOWA (&MEM[0x9E27])  /* asm:RoomLayout_ColumnHeapOWA  bank 5 $9E27; TABLE: column heap $A (69 bytes, 10 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOWB (&MEM[0x9E6C])  /* asm:RoomLayout_ColumnHeapOWB  bank 5 $9E6C; TABLE: column heap $B (61 bytes, 9 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOWC (&MEM[0x9EA9])  /* asm:RoomLayout_ColumnHeapOWC  bank 5 $9EA9; TABLE: column heap $C (54 bytes, 9 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOWD (&MEM[0x9EDF])  /* asm:RoomLayout_ColumnHeapOWD  bank 5 $9EDF; TABLE: column heap $D (66 bytes, 9 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOWE (&MEM[0x9F21])  /* asm:RoomLayout_ColumnHeapOWE  bank 5 $9F21; TABLE: column heap $E (52 bytes, 9 column starts); value = square descriptor. */
#define RoomLayout_ColumnHeapOWF (&MEM[0x9F55])  /* asm:RoomLayout_ColumnHeapOWF  bank 5 $9F55; TABLE: column heap $F (71 bytes, 10 column starts); value = square descriptor. */
#define RoomLayout_RoomsOWAddr (&MEM[0x9F9C])  /* asm:RoomLayout_RoomsOWAddr  bank 5 $9F9C; DATA: address of RoomLayout_RoomsOW, read by RoomLayout_LayOutRoomOW as the base of the layout table. */
#define RoomLayout_ColumnHeapOWAddr (&MEM[0x9F9E])  /* asm:RoomLayout_ColumnHeapOWAddr  bank 5 $9F9E; DATA: address of column heap 0, which RoomLayout_PatchColumnDirectoryForCellar writes to entry 0 of */

/* ---- bank5/room-layouts-uw ---- */

#define RoomLayout_UWWallTiles (&MEM[0x9FA0])  /* asm:RoomLayout_UWWallTiles  bank 5 $9FA0; TABLE: dungeon wall outline tiles for play area columns 1-15, stored by column; read by RoomLayout_FillWalls. */
#define Door_FaceTilesE (&MEM[0x9FEE])  /* asm:Door_FaceTilesE  bank 5 $9FEE; TABLE: 5 door faces x 12 tiles for the door in the E (right) wall: play area columns 28-30, rows 9-12 */
#define Door_FaceTilesW (&MEM[0xA02A])  /* asm:Door_FaceTilesW  bank 5 $A02A; TABLE: 5 door faces x 12 tiles for the door in the W (left) wall: play area columns 1-3, rows 9-12. */
#define Door_FaceTilesS (&MEM[0xA066])  /* asm:Door_FaceTilesS  bank 5 $A066; TABLE: 5 door faces x 12 tiles for the door in the S (bottom) wall: tile columns 14-17, rows 18-20. */
#define Door_FaceTilesN (&MEM[0xA0A2])  /* asm:Door_FaceTilesN  bank 5 $A0A2; TABLE: 5 door faces x 12 tiles for the door in the N (top) wall: play area columns 14-17, rows 1-3. */
#define RoomLayout_RoomsUW (&MEM[0xA0DE])  /* asm:RoomLayout_RoomsUW  bank 5 $A0DE; DATA: 42 dungeon floor layouts x 12 column descriptors (504 bytes); index = unique room id * 12. */
#define RoomLayout_ColumnHeapUW0 (&MEM[0xA2D6])  /* asm:RoomLayout_ColumnHeapUW0  bank 5 $A2D6; TABLE: dungeon column heap 0: 8 columns of square descriptors (format above). */
#define RoomLayout_ColumnHeapUW1 (&MEM[0xA2E6])  /* asm:RoomLayout_ColumnHeapUW1  bank 5 $A2E6; TABLE: dungeon column heap 1: 8 columns of square descriptors. */
#define RoomLayout_ColumnHeapUW2 (&MEM[0xA304])  /* asm:RoomLayout_ColumnHeapUW2  bank 5 $A304; TABLE: dungeon column heap 2: 7 columns of square descriptors. */
#define RoomLayout_ColumnHeapUW3 (&MEM[0xA315])  /* asm:RoomLayout_ColumnHeapUW3  bank 5 $A315; TABLE: dungeon column heap 3: 7 columns of square descriptors. */
#define RoomLayout_ColumnHeapUW4 (&MEM[0xA326])  /* asm:RoomLayout_ColumnHeapUW4  bank 5 $A326; TABLE: dungeon column heap 4: 7 columns of square descriptors. */
#define RoomLayout_ColumnHeapUW5 (&MEM[0xA33D])  /* asm:RoomLayout_ColumnHeapUW5  bank 5 $A33D; TABLE: dungeon column heap 5: 8 columns of square descriptors. */
#define RoomLayout_ColumnHeapUW6 (&MEM[0xA354])  /* asm:RoomLayout_ColumnHeapUW6  bank 5 $A354; TABLE: dungeon column heap 6: 8 columns of square descriptors (block column, then water columns). */
#define RoomLayout_ColumnHeapUW7 (&MEM[0xA365])  /* asm:RoomLayout_ColumnHeapUW7  bank 5 $A365; TABLE: dungeon column heap 7: 8 columns of square descriptors. */
#define RoomLayout_ColumnHeapUW8 (&MEM[0xA377])  /* asm:RoomLayout_ColumnHeapUW8  bank 5 $A377; TABLE: dungeon column heap 8: 9 columns of square descriptors. */
#define RoomLayout_ColumnHeapUW9 (&MEM[0xA391])  /* asm:RoomLayout_ColumnHeapUW9  bank 5 $A391; TABLE: dungeon column heap 9: 9 columns of square descriptors. */
#define RoomLayout_CellarUW0 (&MEM[0xA3B4])  /* asm:RoomLayout_CellarUW0  bank 5 $A3B4; TABLE: cellar layout for unique room id $3E (even id): 16 column numbers into RoomLayout_ColumnHeapUWCellar. */
#define RoomLayout_CellarUW1 (&MEM[0xA3C4])  /* asm:RoomLayout_CellarUW1  bank 5 $A3C4; TABLE: cellar layout for unique room id $3F (odd id): 16 column numbers into RoomLayout_ColumnHeapUWCellar. */
#define RoomLayout_ColumnHeapUWCellar (&MEM[0xA3D4])  /* asm:RoomLayout_ColumnHeapUWCellar  bank 5 $A3D4; TABLE: cellar column heap: 5 columns of overworld-format square descriptors, 11 squares per column. */

/* ---- bank5/fill-walls ---- */
/* asm:Door_FindTypeByDirBit  bank 5 $A3F6. Looks up the door type (0-7) of the side of the current dungeon
 * room selected by a direction bit. */
u8   Door_FindTypeByDirBit(void);
/* asm:RoomLayout_FillWalls_EndTopWallColumn  bank 5 $A434. RoomLayout_FillWalls, part: a $00 in
 * RoomLayout_UWWallTiles ends a 3-tile top-wall column; steps both pointers on. */
void RoomLayout_FillWalls_EndTopWallColumn(u8 offset /*Y*/);  /* clobbers X */
/* asm:RoomLayout_FillWalls_DecBottomPtr  bank 5 $A43C. RoomLayout_FillWalls, part: moves the bottom pointer
 * up one row after a tile pair. */
void RoomLayout_FillWalls_DecBottomPtr(u8 offset /*Y*/);  /* clobbers X */
/* asm:RoomLayout_FillWalls  bank 5 $A442. Writes the wall outline shared by all dungeon rooms into the play
 * area tile map. */
void RoomLayout_FillWalls(void);  /* clobbers X */
/* asm:RoomLayout_FillWalls_LoopTile  bank 5 $A460. RoomLayout_FillWalls pass 1 loop: writes one tile of
 * RoomLayout_UWWallTiles at the top pointer and at the bottom pointer. */
void RoomLayout_FillWalls_LoopTile(u8 offset /*Y*/);  /* clobbers X */
/* asm:RoomLayout_FillWalls_MovePtrs  bank 5 $A484. RoomLayout_FillWalls, part: adds A to the top pointer; X
 * = 1 moves the bottom pointer up a row, else adds X. */
void RoomLayout_FillWalls_MovePtrs(u8 top_step /*A*/, u8 bottom_step /*X*/, u8 offset /*Y*/);  /* clobbers X */
/* asm:RoomLayout_FillWalls_NextTile  bank 5 $A48E. RoomLayout_FillWalls, part: advances the list pointer;
 * after the last list byte, falls into pass 2 (rotation). */
void RoomLayout_FillWalls_NextTile(u8 offset /*Y*/);  /* clobbers X */

/* ---- bank5/lay-out-doors ---- */
/* asm:Door_LayOut  bank 5 $A4F6. Draws the four doors of the dungeon room RoomId into the play area tile
 * map, open or closed. */
void Door_LayOut(void);  /* clobbers X */
/* asm:Door_LayOut_LoopDoors  bank 5 $A4F8. Door_LayOut loop over the four sides: X = direction index, 3 (up)
 * down to 0 (right). */
void Door_LayOut_LoopDoors(u8 door_index /*X*/);  /* clobbers X */
/* asm:Door_LayOut_LoopHalves  bank 5 $A4FC. Door_LayOut loop over the two halves of one door: X = direction
 * index, [06] = 1 then 0. */
void Door_LayOut_LoopHalves(u8 door_index /*X*/);  /* clobbers X */
/* asm:Door_FetchFaceTilesAndPlayAreaAddrs  bank 5 $A5B4. Points [02:03] at one door face's 12 tiles and
 * [00:01] at the door's place in the tile map. */
u8   Door_FetchFaceTilesAndPlayAreaAddrs(u8 direction_index /*A*/, u8 face_index /*Y*/);  /* returns X */
/* asm:Door_Return  bank 5 $A5D4. Shared RTS of Door_LayOut, Door_FetchFaceTilesAndPlayAreaAddrs and
 * Door_Update. */
void Door_Return(void);

#define Door_DirBits (&MEM[0xA4D3])  /* asm:Door_DirBits  bank 5 $A4D3; TABLE: direction bit of a door; index = direction index (0 right/E, 1 left/W, 2 down/S, 3 up/N). */
#define Door_FaceTilesAddrsLo (&MEM[0xA4D7])  /* asm:Door_FaceTilesAddrsLo  bank 5 $A4D7; TABLE: low bytes of the door face tile tables; index = direction index (E, W, S, N). */
#define Door_FaceTilesAddrsHi (&MEM[0xA4DB])  /* asm:Door_FaceTilesAddrsHi  bank 5 $A4DB; TABLE: high bytes of the door face tile tables; index = direction index (E, W, S, N). */
#define Door_PlayAreaAddrsLo (&MEM[0xA4DF])  /* asm:Door_PlayAreaAddrsLo  bank 5 $A4DF; TABLE: low bytes of the tile map address of a door's top-left tile; index = direction index. */
#define Door_PlayAreaAddrsHi (&MEM[0xA4E3])  /* asm:Door_PlayAreaAddrsHi  bank 5 $A4E3; TABLE: high bytes of the tile map address of a door's top-left tile; index = direction index. */
#define Door_NextTileOffsets (&MEM[0xA4E7])  /* asm:Door_NextTileOffsets  bank 5 $A4E7; TABLE: step of the tile map pointer after copying a door tile; index = rows left in the column. */
#define Door_SecondHalfOffsets (&MEM[0xA4EA])  /* asm:Door_SecondHalfOffsets  bank 5 $A4EA; TABLE: tile map offset from a door's first half to its second half; index = direction index. */
#define Door_HalfColumnCounts (&MEM[0xA4EE])  /* asm:Door_HalfColumnCounts  bank 5 $A4EE; TABLE: columns in one half of a door face; index = direction index (3 for E and W, 2 for S and N). */
#define Door_HalfRowCountsMinusOne (&MEM[0xA4F2])  /* asm:Door_HalfRowCountsMinusOne  bank 5 $A4F2; TABLE: rows in one half of a door face, minus 1; index = direction index (2 rows E, W; 3 S, N). */
#define Door_PassageTileIndexes (&MEM[0xA5D5])  /* asm:Door_PassageTileIndexes  bank 5 $A5D5; TABLE: face tile indexes of a door's 2x2 passage block; index = base for the wall + 0..3. */
#define Door_PassageTileIndexBases (&MEM[0xA5E3])  /* asm:Door_PassageTileIndexBases  bank 5 $A5E3; TABLE: offset into Door_PassageTileIndexes of a wall's four entries; index = direction index. */
#define Door_PassageVramAddrsHi (&MEM[0xA5E7])  /* asm:Door_PassageVramAddrsHi  bank 5 $A5E7; TABLE: high bytes of the name table address of a door's 2x2 passage block; index = direction index. */
#define Door_PassageVramAddrsLo (&MEM[0xA5EB])  /* asm:Door_PassageVramAddrsLo  bank 5 $A5EB; TABLE: low bytes of the name table address of a door's 2x2 passage block; index = direction index. */
#define Door_NextRoomIdOffsets (&MEM[0xA5EF])  /* asm:Door_NextRoomIdOffsets  bank 5 $A5EF; TABLE: room id offset to the room behind a door; index = direction index. */

/* ---- bank5/update-doors ---- */
/* asm:Door_Update  bank 5 $A5F3. Runs one step of the pending door command: opens or closes the triggered
 * dungeon door. */
void Door_Update(void);  /* clobbers X */
/* asm:Door_Update_SetOpenedMaskAndFinish  bank 5 $A680. Door_Update, end of a command: stores A as
 * CurOpenedDoors, then falls into the reset below. */
void Door_Update_SetOpenedMaskAndFinish(u8 opened_doors /*A*/);  /* clobbers X */
/* asm:Door_Update_ResetCmdAndLayOut  bank 5 $A682. Door_Update, end of a command: clears TriggeredDoorCmd
 * and redraws the doors in the tile map. */
void Door_Update_ResetCmdAndLayOut(void);  /* clobbers X */
/* asm:Door_PrepareTransferRecords  bank 5 $A6B1. Picks the face to show for the triggered door and sets up
 * its two 2-tile transfer records. */
u8   Door_PrepareTransferRecords(void);  /* returns X */

/* ---- bank5/uw-floor-push-block ---- */
/* asm:RoomLayout_LayOutUWFloor  bank 5 $A720. Writes the 12 x 7 squares of the current dungeon room's floor
 * into the play area tile map. */
void RoomLayout_LayOutUWFloor(void);  /* clobbers X */
/* asm:RoomLayout_WriteSquareUW  bank 5 $A7C1. Writes one 2 x 2 tile dungeon square into the play area tile
 * map. */
void RoomLayout_WriteSquareUW(u8 square_tile /*A*/, u8 offset /*Y*/);  /* clobbers X */
/* asm:PushBlock_FindAndCreate  bank 5 $A7F1. Creates the push block object (type $68) in object slot $0B at
 * the room's block tile. */
void PushBlock_FindAndCreate(void);  /* clobbers X */

#define RoomLayout_UWColumnHeapAddrs (&MEM[0xA704])  /* asm:RoomLayout_UWColumnHeapAddrs  bank 5 $A704; TABLE: addresses of the ten dungeon column heaps; index = high nibble of a room layout byte; value = */
#define RoomLayout_UWSquareTiles (&MEM[0xA718])  /* asm:RoomLayout_UWSquareTiles  bank 5 $A718; TABLE: first tile of each dungeon floor square; index = bits 2-0 of a square descriptor; value = tile. */

/* ---- bank5/mode12-lay-out-room ---- */
/* asm:Mode12EndLevel_Init  bank 5 $A833. Init of mode $12 (end of level): starts the song, blanks the tile
 * map, makes Link lift the Triforce. */
void Mode12EndLevel_Init(void);  /* clobbers X */
/* asm:Mode12EndLevel_Update_Full  bank 5 $A858. Update of mode $12: hides object sprites, draws Link lifting
 * the Triforce, runs the submode. */
void Mode12EndLevel_Update_Full(void);  /* clobbers X */
/* asm:Mode12EndLevel_Update_Sub0Wait  bank 5 $A86D. Mode $12 submode 0: waits for ObjTimer[0] ($30 from
 * Mode12EndLevel_Init), then arms $30 frames of flashing. */
void Mode12EndLevel_Update_Sub0Wait(void);
/* asm:Mode12EndLevel_Update_Sub1Flash  bank 5 $A877. Mode $12 submode 1: flashes the background palette for
 * $30 frames, then starts the heart refill. */
void Mode12EndLevel_Update_Sub1Flash(void);
/* asm:Mode12EndLevel_Return  bank 5 $A887. Shared return of mode $12 submodes 0 and 1. */
void Mode12EndLevel_Return(void);
/* asm:Mode12EndLevel_StartFillingHearts  bank 5 $A888. End of mode $12 submode 1: starts refilling Link's
 * hearts and advances the submode. */
void Mode12EndLevel_StartFillingHearts(void);
/* asm:Mode12EndLevel_IncSubmode  bank 5 $A88C. Advances GameSubmode and returns (shared by mode $12 submodes
 * 0 and 1). */
void Mode12EndLevel_IncSubmode(void);
/* asm:Mode12EndLevel_Update_Sub2FillHearts  bank 5 $A88F. Mode $12 submode 2: refills hearts each frame;
 * when full, arms a $80 frame wait and advances. */
void Mode12EndLevel_Update_Sub2FillHearts(void);  /* clobbers X */
/* asm:Mode12EndLevel_Update_Sub3CloseCurtain  bank 5 $A897. Mode $12 submode 3: after the wait, closes the
 * curtain; once closed, arms a $80 frame wait. */
void Mode12EndLevel_Update_Sub3CloseCurtain(void);  /* clobbers X */
/* asm:Mode12EndLevel_Update_Sub4LeaveLevel  bank 5 $A8AB. Mode $12 submode 4: after the wait, hides all
 * sprites and leaves the level (Mode_LeaveLevelToOW). */
void Mode12EndLevel_Update_Sub4LeaveLevel(void);  /* clobbers X */
/* asm:RoomLayout_LayOutRoom  bank 5 $A8C4. Builds the play area tile map of the room RoomId (overworld or
 * dungeon); nothing is drawn yet. */
void RoomLayout_LayOutRoom(void);  /* clobbers X */
/* asm:Transfer_CopyColumnToTileBuf  bank 5 $A8DE. Queues one tile column (22 tiles) of the play area tile
 * map for transfer to the screen. */
void Transfer_CopyColumnToTileBuf(void);  /* clobbers X */
/* asm:Transfer_CopyRowToTileBuf  bank 5 $A924. Queues one tile row (32 tiles) of the play area tile map for
 * transfer to the screen. */
void Transfer_CopyRowToTileBuf(void);  /* clobbers X */

#define Mode12EndLevel_Update_Full_JumpTable (&MEM[0xA863])  /* asm:Mode12EndLevel_Update_Full_JumpTable  bank 5 $A863; TABLE: mode $12 update submode handlers; index = GameSubmode. */

/* ---- bank5/layout-room-ow ---- */
/* asm:RoomLayout_LayOutRoomOW  bank 5 $A9F4. Lays out the overworld room RoomId into the play area tile map. */
void RoomLayout_LayOutRoomOW(void);  /* clobbers X */
/* asm:RoomLayout_LayOutRoomOrCaveOW  bank 5 $AA1B. Lays out 16 x 11 squares from a 16-byte layout: overworld
 * room, cave or cellar. */
void RoomLayout_LayOutRoomOrCaveOW(void);  /* clobbers X */
/* asm:RoomLayout_CheckTileObj  bank 5 $AABF. Turns a tile object placeholder square ($E5-$EA) into the
 * room's tile object and its drawn tile. */
u8   RoomLayout_CheckTileObj(u8 square_tile /*A*/);  /* clobbers X */
/* asm:RoomLayout_CheckTileObj_Return  bank 5 $AAF0. Shared return of RoomLayout_LayOutRoomOrCaveOW and
 * RoomLayout_CheckTileObj. */
void RoomLayout_CheckTileObj_Return(void);
/* asm:RoomLayout_WriteSquareOW  bank 5 $AAF1. Writes one 2 x 2 tile overworld square into the play area tile
 * map. */
void RoomLayout_WriteSquareOW(u8 first_tile /*A*/, u8 offset /*Y*/);  /* clobbers X */
/* asm:RoomLayout_PatchColumnDirectoryForCellar  bank 5 $AB30. Points entry 0 of RoomLayout_ColumnDirectoryOW
 * at the overworld heap 0 or, in a dungeon, at the cellar heap. */
void RoomLayout_PatchColumnDirectoryForCellar(void);  /* clobbers X */
/* asm:ModeBCave_Init_LayOutCave  bank 5 $AB4D. Mode $B init step: lays out the ordinary cave room and
 * advances GameSubmode. */
void ModeBCave_Init_LayOutCave(void);  /* clobbers X */
/* asm:ModeCShortcut_Init_LayOutShortcut  bank 5 $AB5E. Mode $C init step: lays out the shortcut stairs room
 * and advances GameSubmode. */
void ModeCShortcut_Init_LayOutShortcut(void);  /* clobbers X */
/* asm:Mode9Cellar_Init_LayOutCellar  bank 5 $AB62. Mode 9 init step: lays out the cellar (tunnel or item
 * cellar) and advances GameSubmode. */
void Mode9Cellar_Init_LayOutCellar(void);  /* clobbers X */

#define RoomLayout_TileObjTypes (&MEM[0xA970])  /* asm:RoomLayout_TileObjTypes  bank 5 $A970; TABLE: object type of the tile object for placeholder squares $E5-$EA; index = square tile - $E5. */
#define RoomLayout_TileObjSquareTilesOW (&MEM[0xA976])  /* asm:RoomLayout_TileObjSquareTilesOW  bank 5 $A976; TABLE: first tile of the square drawn in place of placeholder squares $E5-$EA; index = square tile - */
#define RoomLayout_OWSquareTiles (&MEM[0xA97C])  /* asm:RoomLayout_OWSquareTiles  bank 5 $A97C; TABLE: overworld squares; index = bits 5-0 of a square descriptor ($00-$37); value = the square's */
#define RoomLayout_OWSecondarySquareTiles (&MEM[0xA9B4])  /* asm:RoomLayout_OWSecondarySquareTiles  bank 5 $A9B4; TABLE: the four tiles of overworld squares $00-$0F; index = square index * 4 + cell; cells in the */
#define RoomLayout_SubroomLayoutAddrs (&MEM[0xAB45])  /* asm:RoomLayout_SubroomLayoutAddrs  bank 5 $AB45; TABLE: layout addresses of caves and cellars; index = 0 ordinary cave, 2 shortcut stairs room, */

/* ---- bank5/ow-shortcut-map-square ---- */
/* asm:Secret_RestoreStairsOW  bank 5 $AB73. Overworld: after a room is laid out, puts its stairs square back
 * if room flag bit 5 says so. */
void Secret_RestoreStairsOW(void);  /* clobbers X */
/* asm:Tile_ChangePlayAreaSquare  bank 5 $ABC4. Rewrites the 16x16 square of the play area tile map under an
 * object, from the tile in [05]. */
u8   Tile_ChangePlayAreaSquare(u8 obj_index /*X*/);  /* returns X */
/* asm:Tile_FetchPlayAreaTilesAddr  bank 5 $AC07. Points [00:01] at the start of the play area tile map,
 * PlayAreaTiles ($6530). */
void Tile_FetchPlayAreaTilesAddr(void);
/* asm:Mode_CopyNextRowAndAdvanceSubmodeWhenDone  bank 5 $AC10. Submode step: copies one tile row to the
 * transfer buffer; after the last row, next submode. */
bool Mode_CopyNextRowAndAdvanceSubmodeWhenDone(void);  /* clobbers X */
/* asm:Transfer_CopyNextPlayAreaRow  bank 5 $AC16. Copies tile row CurRow of the play area to the dynamic
 * transfer buffer, then increments CurRow. */
bool Transfer_CopyNextPlayAreaRow(void);  /* clobbers X */
/* asm:ModeALeaveCellar_Init_Sub4_LayOutRoom  bank 5 $AC20. Submode step: lays out the room's tile map, sets
 * CurRow to 0 and goes to the next submode. */
void ModeALeaveCellar_Init_Sub4_LayOutRoom(void);  /* clobbers X */

/* ---- bank5/mode3-mode6-init ---- */
/* asm:Mode3Unfurl_Init_Sub2_FillAttrsCuePalettes  bank 5 $B000. Mode 3 init, submode 2: builds the first
 * room's attribute bytes and cues the level palettes. */
void Mode3Unfurl_Init_Sub2_FillAttrsCuePalettes(void);  /* clobbers X */
/* asm:Mode3Unfurl_Init_Sub3_TransferTopHalfAttrs  bank 5 $B009. Submode step: cues the top half of
 * PlayAreaAttrs (24 bytes) for PPU $23D0; next submode. */
void Mode3Unfurl_Init_Sub3_TransferTopHalfAttrs(void);  /* clobbers X */
/* asm:Mode3Unfurl_Init_Sub4_TransferBottomHalfAttrs  bank 5 $B010. Submode step: cues the bottom half of
 * PlayAreaAttrs (24 bytes) for PPU $23E8; next submode. */
void Mode3Unfurl_Init_Sub4_TransferBottomHalfAttrs(void);  /* clobbers X */
/* asm:Mode3Unfurl_Init_Sub5_CueStatusBar  bank 5 $B016. Mode 3 init, submode 5: cues the fixed tiles of the
 * status bar; next submode. */
void Mode3Unfurl_Init_Sub5_CueStatusBar(void);
/* asm:Mode3Unfurl_Init_SelectTransferBuf  bank 5 $B018. Stores static transfer buffer selector A in
 * TileBufSelector and goes to the next submode. */
void Mode3Unfurl_Init_SelectTransferBuf(u8 selector /*A*/);
/* asm:Mode3Unfurl_Init_AdvanceSubmode  bank 5 $B01A. Shared exit of the mode 3 init submodes in this file:
 * next submode. */
void Mode3Unfurl_Init_AdvanceSubmode(void);
/* asm:Mode3Unfurl_Init_Sub6_CueStatusBarMap  bank 5 $B01D. Mode 3 init, submode 6: cues the status bar map
 * (in a dungeon only if Link has its map). */
void Mode3Unfurl_Init_Sub6_CueStatusBarMap(void);  /* clobbers X */
/* asm:Mode3Unfurl_Init_Sub7_CueLevelNumber  bank 5 $B02A. Mode 3 init, submode 7: in a dungeon, cues the
 * "LEVEL-n" text of the status bar; next submode. */
void Mode3Unfurl_Init_Sub7_CueLevelNumber(void);
/* asm:Mode3Unfurl_Init_Sub8_LayOutRoomPlaceLink  bank 5 $B036. Mode 3 init, submode 8: lays out the first
 * room, arms the curtain, places Link, starts the update. */
void Mode3Unfurl_Init_Sub8_LayOutRoomPlaceLink(void);  /* clobbers X */
/* asm:Room_SetUpObjBounds  bank 5 $B05E. Copies the five room bound values of the overworld or of dungeons
 * to RoomBoundLeft onward. */
void Room_SetUpObjBounds(void);  /* clobbers X */
/* asm:Mode6Leave_Init  bank 5 $B07A. Mode 6 (leave room) init: resets Link, banks the kill count, sets how
 * far he walks to the edge. */
void Mode6Leave_Init(void);  /* clobbers X */
/* asm:Obj_ResetWeaponSlotsAndLadder  bank 5 $B0B6. Clears the ladder slot and the state of Link's six weapon
 * slots ($0D-$12). */
void Obj_ResetWeaponSlotsAndLadder(void);
/* asm:Door_GetPassedType  bank 5 $B0C3. Gets the type of the dungeon door Link passes: ahead of him in mode
 * 6, behind him otherwise. */
u8   Door_GetPassedType(u8 *facing_right_down /*Y*/);
/* asm:Transfer_CopyPlayAreaAttrsHalf  bank 5 $B0E1. Writes a transfer record of 24 play area attribute bytes
 * at the start of DynTileBuf. */
void Transfer_CopyPlayAreaAttrsHalf(u8 addr_lo /*A*/, u8 addr_hi /*X*/, u8 attrs_last /*Y*/);  /* clobbers X */

#define Room_ObjBoundsOW (&MEM[0xB054])  /* asm:Room_ObjBoundsOW  bank 5 $B054; TABLE: overworld room bounds for objects; index = left, right, up, down, first unwalkable tile. */
#define Room_ObjBoundsUW (&MEM[0xB059])  /* asm:Room_ObjBoundsUW  bank 5 $B059; TABLE: dungeon room bounds for objects; same five entries as Room_ObjBoundsOW. */
#define Mode6Leave_LinkGridOffsets (&MEM[0xB077])  /* asm:Mode6Leave_LinkGridOffsets  bank 5 $B077; TABLE: Link's grid offset at the start of leaving a dungeon room; index = 0 facing left or up, */

/* ---- bank5/cave-cellar-enter ---- */
/* asm:ModeALeaveCellar_Init  bank 5 $B0FC. Mode $A (leave a cave or cellar) init: runs the handler of the
 * current submode. */
void ModeALeaveCellar_Init(void);  /* clobbers X */
/* asm:Mode_InitSubroom_Sub0  bank 5 $B117. Submode 0 of modes 9, $A, $B and $C: clears CurRow and
 * CurOpenedDoors and redraws the sprites. */
void Mode_InitSubroom_Sub0(void);  /* clobbers X */
/* asm:Mode_InitSubroom_DrawSpritesAndAdvanceSubmode  bank 5 $B127. Goes to the next submode and redraws
 * Link, the map markers and the status bar items. */
void Mode_InitSubroom_DrawSpritesAndAdvanceSubmode(void);  /* clobbers X */
/* asm:Mode9Cellar_Init_Sub5_TransferAttrs  bank 5 $B12C. Mode 9 init, submode 5: cues the cellar's name
 * table attributes; next submode. */
void Mode9Cellar_Init_Sub5_TransferAttrs(void);
/* asm:Mode_InitSubroom_SelectTransferBuf  bank 5 $B12E. Stores static transfer buffer selector A in
 * TileBufSelector and goes to the next submode. */
void Mode_InitSubroom_SelectTransferBuf(u8 selector /*A*/);
/* asm:Mode_InitSubroom_AdvanceSubmode  bank 5 $B130. Submode step that only goes to the next submode
 * (submode 2 of modes $B and $C); shared exit. */
void Mode_InitSubroom_AdvanceSubmode(void);
/* asm:Mode9Cellar_Init_Sub1_FadeOutLevel  bank 5 $B133. Mode 9 init, submode 1: starts fade series $00 (the
 * level's colours fade out); next submode. */
void Mode9Cellar_Init_Sub1_FadeOutLevel(void);  /* clobbers X */
/* asm:Mode_InitSubroom_AnimateFade  bank 5 $B13C. Submode step: runs the palette fade; goes to the next
 * submode when the fade is done. */
void Mode_InitSubroom_AnimateFade(void);  /* clobbers X */
/* asm:Mode9Cellar_Init_Sub6_FadeInCellar  bank 5 $B143. Mode 9 init, submode 6: starts fade series $20
 * backward (the cellar's colours fade in). */
void Mode9Cellar_Init_Sub6_FadeInCellar(void);  /* clobbers X */
/* asm:ModeALeaveCellar_Init_Sub2_FadeOutCellar  bank 5 $B147. Mode $A init, submode 2: starts fade series
 * $20 forward (the cellar's colours fade out). */
void ModeALeaveCellar_Init_Sub2_FadeOutCellar(void);  /* clobbers X */
/* asm:ModeALeaveCellar_Init_Sub8_FadeInLevel  bank 5 $B14B. Mode $A init, submode 8: starts fade series $00
 * backward (the level's colours fade in). */
void ModeALeaveCellar_Init_Sub8_FadeInLevel(void);  /* clobbers X */
/* asm:ModeBCave_Init_Sub1_CueCavePalettes  bank 5 $B14F. Modes $B and $C init, submode 1: cues the cave's
 * background palette rows; next submode. */
void ModeBCave_Init_Sub1_CueCavePalettes(void);
/* asm:ModeALeaveCellar_Init_Sub1_CueLevelPalettes  bank 5 $B153. Mode $A init, submode 1: in the overworld,
 * cues the level palettes again; next submode. */
void ModeALeaveCellar_Init_Sub1_CueLevelPalettes(void);  /* clobbers X */
/* asm:ModeALeaveCellar_Init_SubA_GoToMode4  bank 5 $B15A. Mode $A init, last submode: clears the weapon
 * slots and switches to mode 4 (enter room). */
void ModeALeaveCellar_Init_SubA_GoToMode4(void);
/* asm:ModeALeaveCellar_Init_Sub6_FillAttrsTransferTopHalf  bank 5 $B166. Mode $A init, submode 6: builds the
 * room's attribute bytes and cues their top half. */
void ModeALeaveCellar_Init_Sub6_FillAttrsTransferTopHalf(void);  /* clobbers X */
/* asm:ModeBCave_Init_Sub5_FillAttrsTransferTopHalf  bank 5 $B16B. Modes $B and $C init, submode 5: builds
 * the cave's attribute bytes and cues their top half. */
void ModeBCave_Init_Sub5_FillAttrsTransferTopHalf(void);  /* clobbers X */
/* asm:Mode_InitSubroom_TransferBottomHalfAttrs  bank 5 $B173. Submode step of modes $A, $B and $C: cues the
 * bottom attribute half, ends the sprite-0 split. */
void Mode_InitSubroom_TransferBottomHalfAttrs(void);  /* clobbers X */
/* asm:ModeBCave_Init_Sub8_WalkIn  bank 5 $B180. Modes $B and $C init, submode 8: walks Link up into the
 * cave, then starts the mode's update. */
void ModeBCave_Init_Sub8_WalkIn(void);  /* clobbers X */
/* asm:Mode9Cellar_Init_Sub8_EnterCellar  bank 5 $B199. Mode 9 init, submode 8: sets up the cellar room and
 * puts Link at the top of its stairs. */
void Mode9Cellar_Init_Sub8_EnterCellar(void);  /* clobbers X */
/* asm:Mode9Cellar_Init_Sub9_WalkIn  bank 5 $B1CD. Mode 9 init, submode 9: walks Link down the cellar stairs
 * to Y = $5D, then starts the update. */
void Mode9Cellar_Init_Sub9_WalkIn(void);  /* clobbers X */
/* asm:World_FillHearts  bank 5 $B1E6. One tick of the heart refill: grows the partial heart, completes
 * hearts, stops when full. */
void World_FillHearts(void);

#define ModeALeaveCellar_Init_JumpTable (&MEM[0xB101])  /* asm:ModeALeaveCellar_Init_JumpTable  bank 5 $B101; TABLE: mode $A init submode handlers; index = GameSubmode 0-$0A; value = routine address. */
#define Mode9Cellar_LinkStartXs (&MEM[0xB197])  /* asm:Mode9Cellar_LinkStartXs  bank 5 $B197; TABLE: Link's X at the top of a cellar's stairs; index = 0 he came from the room in */

/* ---- bank5/submenu-row-transfer ---- */
/* asm:Submenu_CueTransferRowUW  bank 5 $B23A. Dungeon: cues the next row of the submenu for transfer and
 * counts SubmenuScrollProgress down. */
void Submenu_CueTransferRowUW(void);  /* clobbers X */
/* asm:Submenu_DecScrollProgress  bank 5 $B258. Shared tail of the row routines: counts SubmenuScrollProgress
 * down by one. */
void Submenu_DecScrollProgress(void);
/* asm:Submenu_CueTransferRowUW_Return  bank 5 $B25A. Shared exit of Submenu_CueTransferRowUW. */
void Submenu_CueTransferRowUW_Return(void);
/* asm:Submenu_WriteBlankRowTransferRecord  bank 5 $B25B. Writes a record that fills one submenu row with
 * blank tiles, then counts the progress down. */
void Submenu_WriteBlankRowTransferRecord(u8 submenu_row /*Y*/);
/* asm:Submenu_CueTransferRowOW  bank 5 $B282. Overworld: cues the next row of the submenu for transfer and
 * counts SubmenuScrollProgress down. */
void Submenu_CueTransferRowOW(void);
/* asm:Submenu_SelectTransferBufAndDecScrollProgress  bank 5 $B291. Cues static transfer buffer A
 * (TileBufSelector) and counts SubmenuScrollProgress down. */
void Submenu_SelectTransferBufAndDecScrollProgress(u8 selector /*A*/);
/* asm:Submenu_CueTransferRowOW_Return  bank 5 $B295. Shared exit of Submenu_CueTransferRowOW. */
void Submenu_CueTransferRowOW_Return(void);

#define Submenu_RowTransferSelectorsUW (&MEM[0xB218])  /* asm:Submenu_RowTransferSelectorsUW  bank 5 $B218; TABLE: dungeon submenu pieces; index = submenu row $00-$0C; value = TileBufSelector (0 = none). */
#define Submenu_RowTransferSelectorsOW (&MEM[0xB225])  /* asm:Submenu_RowTransferSelectorsOW  bank 5 $B225; TABLE: overworld submenu pieces; index = submenu row $00-$14; value = TileBufSelector (0 = none). */

/* ---- bank5/link-handle-input ---- */
/* asm:Link_HandleInput  bank 5 $B29A. Handles Link's A and B presses, then turns the held directions into
 * his facing and moving direction. */
u8   Link_HandleInput(void);  /* returns X */
/* asm:Link_ModifyDirAtGridPoint  bank 5 $B2CF. Grid-point rules: picks Link's direction from the held
 * directions and which of them are walkable. */
u8   Link_ModifyDirAtGridPoint(u8 zero /*A*/, u8 link_index /*X*/);  /* returns X */
/* asm:Link_HandleInput_Return  bank 5 $B2FC. Shared return of Link_HandleInput and
 * Link_ModifyDirAtGridPoint. */
void Link_HandleInput_Return(void);
/* asm:Link_ModifyDirAtGridPoint_HaveInput  bank 5 $B2FD. Grid-point rules, second part: at least one
 * direction is held; Y = their count, X = 0. */
u8   Link_ModifyDirAtGridPoint_HaveInput(u8 link_index /*X*/, u8 held_count /*Y*/);  /* returns X */
/* asm:Link_InitSpeed  bank 5 $B366. Sets Link's walking q-speed: $60 (1.5 pixels per frame), or $30 (0.75)
 * on OW tiles $74 and $75. */
void Link_InitSpeed(void);
/* asm:Link_ModifyDirOnGridLine  bank 5 $B38D. Between-grid-points rules: Link may only continue, go back, or
 * (near the start of a step) reverse. */
void Link_ModifyDirOnGridLine(void);
/* asm:Link_SetDirAndInputDir  bank 5 $B3A9. Sets Link's facing direction and input direction to A. */
void Link_SetDirAndInputDir(u8 direction /*A*/);
/* asm:Link_SetInputDir  bank 5 $B3AB. Sets Link's input direction to A and returns; cases 4-6 of
 * Link_ModifyDirOnGridLine follow. */
void Link_SetInputDir(u8 direction /*A*/);

#define Dir_AxisMasks (&MEM[0xB296])  /* asm:Dir_AxisMasks  bank 5 $B296; TABLE: direction bits on the same axis as a direction; index = reverse direction index (0 up, 1 down, */

/* ---- bank5/warps-stairs-caves ---- */
/* asm:Warp_CheckUnderLink  bank 5 $B3F4. Starts a stairs, cave or level-entrance transition when Link stands
 * on such a tile. */
void Warp_CheckUnderLink(u8 link_index /*X*/);  /* clobbers X */
/* asm:Warp_StartStairsMode  bank 5 $B44C. Starts mode $10 (stairs) and records the mode to enter when it
 * ends. */
void Warp_StartStairsMode(u8 next_mode /*A*/);
/* asm:RoomHistory_SaveKillCount  bank 5 $B464. Banks the current room's kill count into the room's saved
 * state (OW or UW version). */
void RoomHistory_SaveKillCount(void);
/* asm:Warp_CheckUnderLink_Return  bank 5 $B46E. Shared return of Warp_CheckUnderLink,
 * RoomHistory_SaveKillCount and Warp_HandleOW. */
void Warp_CheckUnderLink_Return(void);
/* asm:Warp_HandleOW  bank 5 $B46F. Overworld part of Warp_CheckUnderLink: enters the cave, shortcut cave or
 * level under Link. */
void Warp_HandleOW(u8 tile /*A*/);

/* ---- bank5/save-ram-clear-ram ---- */
/* asm:Save_InitSaveRam  bank 5 $B4AC. Zeroes save RAM from $6530 up when its two validity markers are
 * missing. */
bool Save_InitSaveRam(void);
/* asm:Reset_ClearRam  bank 5 $B4E8. Clears the console RAM at reset and sets the few variables that do not
 * start at 0. */
void Reset_ClearRam(void);

/* ---- bank5/next-room-calc ---- */
/* asm:Room_CalcNoNextRoom  bank 5 $B517. Door types with no room behind them: clears NextRoomDir and
 * computes nothing. */
void Room_CalcNoNextRoom(void);
/* asm:Room_CalcNextRoomForDoor  bank 5 $B522. Sets NextRoomId to the room beyond the side Link is leaving
 * by; loads the OW when there is none. */
void Room_CalcNextRoomForDoor(void);  /* clobbers X */
/* asm:Mode_LeaveLevelToOW  bank 5 $B547. Leaves the current level for the overworld: mode 2 (load level)
 * with CurLevel = 0. */
void Mode_LeaveLevelToOW(void);
/* asm:Ppu_ClearGrayscaleInMask  bank 5 $B559. Clears bit 0 (grayscale) of the PPU mask copy CurPpuMask. */
void Ppu_ClearGrayscaleInMask(void);
/* asm:Room_CalcNextRoomByDir  bank 5 $B560. Computes the id of the room next to the current one in a
 * direction, with no checks. */
u8   Room_CalcNextRoomByDir(u8 direction_bit /*A*/);  /* clobbers X */

#define Room_NextRoomIdOffsets (&MEM[0xB513])  /* asm:Room_NextRoomIdOffsets  bank 5 $B513; TABLE: value added to RoomId to get the neighbouring room; index = reverse direction index (0 up, */

/* ---- bank5/submenu-map ---- */
/* asm:Submenu_WriteSheetMapRowTransferRecord  bank 5 $B57F. Builds the PPU transfer record for one row (16
 * room marks) of the submenu's dungeon map sheet. */
void Submenu_WriteSheetMapRowTransferRecord(void);  /* clobbers X */
/* asm:Inv_HasCompass  bank 5 $B5EB. Tests whether Link has the compass of the current level. */
u8   Inv_HasCompass(void);  /* clobbers X */
/* asm:Inv_HasMap  bank 5 $B5EF. Tests whether Link has the map of the current level. */
u8   Inv_HasMap(void);  /* clobbers X */
/* asm:Submenu_WriteScanningMapRoomMark  bank 5 $B608. Writes the map sheet tile for room SubmenuScanRoomId
 * into the row being built. */
u8   Submenu_WriteScanningMapRoomMark(u8 column /*Y*/);  /* returns Y; clobbers X */

#define Submenu_MapRowMasks (&MEM[0xB577])  /* asm:Submenu_MapRowMasks  bank 5 $B577; TABLE: bit of LevelInfo_SubmenuMapMask for a map row; index = map row 0 (top) to 7; value = $80 >> row. */

/* ---- bank5/door-flags-dark-room ---- */
/* asm:Door_ShiftOpenDoorwayMask  bank 5 $B641. Shifts one bit into OpenDoorwayMask: 1 if the room's side
 * with this door type can be walked through. */
void Door_ShiftOpenDoorwayMask(u8 door_type /*A*/, u8 direction_index /*X*/);
/* asm:Door_AddRoomFlagsToOpenedDoors  bank 5 $B66C. ORs the current room's saved opened-door flags (room
 * flags bits 0-3) into CurOpenedDoors. */
void Door_AddRoomFlagsToOpenedDoors(void);  /* clobbers X */
/* asm:Unused_SplitRoomId  bank 5 $B680. Unused: splits RoomId into its map column (Y, low nibble) and map
 * row (X, high nibble). */
void Unused_SplitRoomId(void);  /* clobbers X */
/* asm:Room_IsDark_Bank5  bank 5 $B68D. Tests whether a room is dark (bank 5 copy; Room_IsDark_Bank4 is
 * identical). */
bool Room_IsDark_Bank5(u8 room_id /*Y*/);  /* returns !Z */

/* ---- bank5/submenu-items ---- */
/* asm:Submenu_DrawItems  bank 5 $B6A7. Draws the sprites of every held inventory item in the submenu (item
 * slots 1-$11 and a boomerang). */
void Submenu_DrawItems(void);  /* clobbers X */
/* asm:Submenu_UpdateSelection  bank 5 $B726. Draws the selected item and the cursor in the submenu, and
 * moves the selection on left/right input. */
void Submenu_UpdateSelection(void);  /* clobbers X */
/* asm:Inv_FindAndSelectOccupiedSlot  bank 5 $B7C8. Sets SelectedItemSlot to the first occupied selectable
 * item slot, searching from Y in direction A. */
void Inv_FindAndSelectOccupiedSlot(u8 search_dir /*A*/, u8 slot /*Y*/);  /* clobbers X */
/* asm:Inv_FindAndSelectOccupiedSlot_Loop  bank 5 $B7CC. Loop of Inv_FindAndSelectOccupiedSlot: step Y to the
 * next slot and test it. */
void Inv_FindAndSelectOccupiedSlot_Loop(u8 tries /*X*/, u8 slot /*Y*/);  /* clobbers X */
/* asm:Inv_FindAndSelectOccupiedSlot_Next  bank 5 $B7E0. Loop tail of Inv_FindAndSelectOccupiedSlot: count
 * the try; falls through to select slot 0 when out. */
void Inv_FindAndSelectOccupiedSlot_Next(u8 tries /*X*/, u8 slot /*Y*/);  /* clobbers X */
/* asm:Inv_FindAndSelectOccupiedSlot_CheckArrowNeedsBow  bank 5 $B7E5. An occupied slot Y was found: an arrow
 * (slot 2) is rejected unless the bow is held. */
void Inv_FindAndSelectOccupiedSlot_CheckArrowNeedsBow(u8 tries /*X*/, u8 slot /*Y*/);  /* clobbers X */
/* asm:Inv_FindAndSelectOccupiedSlot_Store  bank 5 $B7EE. Stores Y as the selected item slot. */
void Inv_FindAndSelectOccupiedSlot_Store(u8 slot /*Y*/);
/* asm:Inv_FindAndSelectOccupiedSlot_Return  bank 5 $B7F1. Shared return of Submenu_UpdateSelection and
 * Inv_FindAndSelectOccupiedSlot. */
void Inv_FindAndSelectOccupiedSlot_Return(void);
/* asm:Inv_FindAndSelectOccupiedSlot_CheckBoomerangs  bank 5 $B7F2. Slot 0 of the search: counts as occupied
 * if the magic ($1E) or wooden ($1D) boomerang is held. */
void Inv_FindAndSelectOccupiedSlot_CheckBoomerangs(u8 tries /*X*/);  /* clobbers X */
/* asm:Inv_FindAndSelectOccupiedSlot_CheckLetter  bank 5 $B808. Potion slot (7) is empty in the search:
 * select the letter slot ($F) if the letter is held. */
void Inv_FindAndSelectOccupiedSlot_CheckLetter(u8 tries /*X*/);  /* clobbers X */
/* asm:Item_DrawInInventoryWithX  bank 5 $B81C. Draws the item of item slot X at ([00], [01]) (copies X to Y,
 * then Item_DrawInInventory). */
void Item_DrawInInventoryWithX(u8 item_slot /*X*/);  /* clobbers X */
/* asm:Inv_StepItemSlotInSearchDir  bank 5 $B821. Steps the item slot in Y one place around the ring 0-8 in
 * the direction held in SubmenuSearchDir. */
u8   Inv_StepItemSlotInSearchDir(u8 slot /*Y*/);  /* returns Y */

#define Submenu_ItemXs (&MEM[0xB697])  /* asm:Submenu_ItemXs  bank 5 $B697; TABLE: sprite X of each item in the submenu; index = item slot $00-$0F; value = X (pixels). */
#define Submenu_CursorXs (&MEM[0xB71D])  /* asm:Submenu_CursorXs  bank 5 $B71D; TABLE: sprite X of the selection cursor's left half; index = selectable item slot 0-8; value = X */

/* ---- bank5/create-room-objects ---- */
/* asm:Room_SetUpItemAndPushBlock  bank 5 $B83A. Sets up the room item (object slot $13) for the current
 * room, and the push block in a dungeon room. */
void Room_SetUpItemAndPushBlock(void);  /* clobbers X */
/* asm:Mmc1_SetControl_Bank5  bank 5 $BF98. Writes the low 5 bits of A to the MMC1 control register (bank 5
 * copy of Mmc1_SetControl). */
void Mmc1_SetControl_Bank5(u8 control_value /*A*/);
/* asm:Mmc1_SwitchBank_Bank5  bank 5 $BFAC. Switches the PRG bank at $8000-$BFFF to bank A (bank 5 copy of
 * Mmc1_SwitchBank). */
void Mmc1_SwitchBank_Bank5(u8 bank_number /*A*/);

/* ---- bank6/level-load-mode2 ---- */
/* asm:Mode2Load_Init_Submodes  bank 6 $803E. Mode 2 (load level) init: runs the submode that copies the
 * level block or the level info to RAM. */
void Mode2Load_Init_Submodes(void);  /* clobbers X */
/* asm:Mode2Load_Init_Sub0  bank 6 $8047. Mode 2 init submode 0: copies the level block (768 bytes) for
 * CurLevel and the quest to RAM. */
void Mode2Load_Init_Sub0(void);  /* clobbers X */
/* asm:Mode2Load_Init_Sub1  bank 6 $8070. Mode 2 init submode 1: copies the level info block for CurLevel to
 * RAM and ends mode 2's init. */
void Mode2Load_Init_Sub1(void);  /* clobbers X */
/* asm:Bank_CopyCommonDataToRam  bank 6 $808C. Copies the common data block (transfer buffers, column
 * directory) from ROM to $67F0-$687D. */
void Bank_CopyCommonDataToRam(void);  /* clobbers X */
/* asm:Level_SetBlockCopyDest  bank 6 $80A4. Sets the copy destination for a level block: $687E
 * (LevelBlockAttrsA) through $6B7D, 768 bytes. */
void Level_SetBlockCopyDest(void);
/* asm:Level_SetInfoCopyDest  bank 6 $80B5. Sets the copy destination for a level info block: $6B7E through
 * $6C7D (LevelInfo_*). */
void Level_SetInfoCopyDest(void);
/* asm:Bank_SetCommonDataCopyDest  bank 6 $80C6. Sets the copy destination for the common data block: $67F0
 * through $687D, $8E bytes. */
void Bank_SetCommonDataCopyDest(void);
/* asm:Level_CopyBlockAndIncSubmode  bank 6 $80D7. Copies bytes from [00:01] to [02:03] until the destination
 * reaches [04:05] inclusive. */
void Level_CopyBlockAndIncSubmode(void);
/* asm:Mode2Load_Update_Full  bank 6 $8109. Mode 2 update: in Q2, patches the level data just copied to RAM;
 * in Q1 it does nothing. */
void Mode2Load_Update_Full(void);  /* clobbers X */

#define Level_BlockAddrsQ1 (&MEM[0x8000])  /* asm:Level_BlockAddrsQ1  bank 6 $8000; TABLE: ROM address of the Q1 level block; index = CurLevel (0 overworld, 1-9) * 2; value = address. */
#define Level_InfoAddrs (&MEM[0x8014])  /* asm:Level_InfoAddrs  bank 6 $8014; TABLE: ROM address of each level info block; index = CurLevel (0-9) * 2; value = address. */
#define Bank_CommonDataBlockAddr (&MEM[0x8028])  /* asm:Bank_CommonDataBlockAddr  bank 6 $8028; DATA: ROM address of the common data block that Bank_CopyCommonDataToRam copies to $67F0. */
#define Level_BlockAddrsQ2 (&MEM[0x802A])  /* asm:Level_BlockAddrsQ2  bank 6 $802A; TABLE: ROM address of the Q2 level block; index = CurLevel (0 overworld, 1-9) * 2; value = address. */
#define Mode2Load_Init_Submodes_JumpTable (&MEM[0x8043])  /* asm:Mode2Load_Init_Submodes_JumpTable  bank 6 $8043; TABLE: mode 2 init submode handlers; index = GameSubmode. */

/* ---- bank6/quest2-replacements ---- */

#define Quest_Q2OverworldPatchOffsets (&MEM[0x815F])  /* asm:Quest_Q2OverworldPatchOffsets  bank 6 $815F; TABLE: where the Q2 overworld patch writes; index = 0-7; value = offset from LevelBlockAttrsB. */
#define Quest_Q2OverworldPatchValues (&MEM[0x8167])  /* asm:Quest_Q2OverworldPatchValues  bank 6 $8167; TABLE: what the Q2 overworld patch writes; index = 0-7 (as the offsets table); value = the new byte. */
#define Quest_Q2LevelInfoPatch1 (&MEM[0x816F])  /* asm:Quest_Q2LevelInfoPatch1  bank 6 $816F; TABLE: Q2 level info patch for CurLevel 1; index = offset from level info +$29; 57 bytes. */
#define Quest_Q2LevelInfoPatch2 (&MEM[0x81A8])  /* asm:Quest_Q2LevelInfoPatch2  bank 6 $81A8; TABLE: Q2 level info patch for CurLevel 2; same layout; 55 bytes. */
#define Quest_Q2LevelInfoPatch3 (&MEM[0x81DF])  /* asm:Quest_Q2LevelInfoPatch3  bank 6 $81DF; TABLE: Q2 level info patch for CurLevel 3; same layout; 61 bytes. */
#define Quest_Q2LevelInfoPatch4 (&MEM[0x821C])  /* asm:Quest_Q2LevelInfoPatch4  bank 6 $821C; TABLE: Q2 level info patch for CurLevel 4; same layout; 57 bytes. */
#define Quest_Q2LevelInfoPatch5 (&MEM[0x8255])  /* asm:Quest_Q2LevelInfoPatch5  bank 6 $8255; TABLE: Q2 level info patch for CurLevel 5; same layout; 67 bytes. */
#define Quest_Q2LevelInfoPatch6 (&MEM[0x8298])  /* asm:Quest_Q2LevelInfoPatch6  bank 6 $8298; TABLE: Q2 level info patch for CurLevel 6; same layout; 64 bytes. */
#define Quest_Q2LevelInfoPatch7 (&MEM[0x82D8])  /* asm:Quest_Q2LevelInfoPatch7  bank 6 $82D8; TABLE: Q2 level info patch for CurLevel 7; same layout; 63 bytes. */
#define Quest_Q2LevelInfoPatch8 (&MEM[0x8317])  /* asm:Quest_Q2LevelInfoPatch8  bank 6 $8317; TABLE: Q2 level info patch for CurLevel 8; same layout; 67 bytes. */
#define Quest_Q2LevelInfoPatch9 (&MEM[0x835A])  /* asm:Quest_Q2LevelInfoPatch9  bank 6 $835A; TABLE: Q2 level info patch for CurLevel 9; same layout; 74 bytes. */
#define Quest_Q2LevelInfoPatchAddrs (&MEM[0x83A4])  /* asm:Quest_Q2LevelInfoPatchAddrs  bank 6 $83A4; TABLE: address of each level's Q2 level info patch; index = (CurLevel - 1) * 2; value = address. */
#define Quest_Q2LevelInfoPatchSizes (&MEM[0x83B6])  /* asm:Quest_Q2LevelInfoPatchSizes  bank 6 $83B6; TABLE: length of each level's Q2 level info patch; index = CurLevel - 1; value = bytes (55-74). */

/* ---- bank6/level-blocks-common-data ---- */

#define Level_BlockOW (&MEM[0x8400])  /* asm:Level_BlockOW  bank 6 $8400; DATA: overworld level block, both quests (768 bytes: arrays A-F x 128 rooms). */
#define Level_BlockUW1to6Q1 (&MEM[0x8700])  /* asm:Level_BlockUW1to6Q1  bank 6 $8700; DATA: level block of levels 1-6, Q1 (768 bytes). Listing: docs/levelblock-uw-1to6-q1.md. */
#define Level_BlockUW7to9Q1 (&MEM[0x8A00])  /* asm:Level_BlockUW7to9Q1  bank 6 $8A00; DATA: level block of levels 7-9, Q1 (768 bytes). Listing: docs/levelblock-uw-7to9-q1.md. */
#define Level_BlockUW1to6Q2 (&MEM[0x8D00])  /* asm:Level_BlockUW1to6Q2  bank 6 $8D00; DATA: level block of levels 1-6, Q2 (768 bytes). Listing: docs/levelblock-uw-1to6-q2.md. */
#define Level_BlockUW7to9Q2 (&MEM[0x9000])  /* asm:Level_BlockUW7to9Q2  bank 6 $9000; DATA: level block of levels 7-9, Q2 (768 bytes). Listing: docs/levelblock-uw-7to9-q2.md. */
#define Level_InfoOW (&MEM[0x9300])  /* asm:Level_InfoOW  bank 6 $9300; DATA: level info of the overworld (252 bytes, LevelInfo_* layout). Listing: docs/levelinfo.md. */
#define Level_InfoUW1 (&MEM[0x93FC])  /* asm:Level_InfoUW1  bank 6 $93FC; DATA: level info of level 1 (252 bytes); in Q2 the RAM copy is patched from offset $29 on. */
#define Level_InfoUW2 (&MEM[0x94F8])  /* asm:Level_InfoUW2  bank 6 $94F8; DATA: level info of level 2 (252 bytes); patched in Q2 like level 1. */
#define Level_InfoUW3 (&MEM[0x95F4])  /* asm:Level_InfoUW3  bank 6 $95F4; DATA: level info of level 3 (252 bytes); patched in Q2 like level 1. */
#define Level_InfoUW4 (&MEM[0x96F0])  /* asm:Level_InfoUW4  bank 6 $96F0; DATA: level info of level 4 (252 bytes); patched in Q2 like level 1. */
#define Level_InfoUW5 (&MEM[0x97EC])  /* asm:Level_InfoUW5  bank 6 $97EC; DATA: level info of level 5 (252 bytes); patched in Q2 like level 1. */
#define Level_InfoUW6 (&MEM[0x98E8])  /* asm:Level_InfoUW6  bank 6 $98E8; DATA: level info of level 6 (252 bytes); patched in Q2 like level 1. */
#define Level_InfoUW7 (&MEM[0x99E4])  /* asm:Level_InfoUW7  bank 6 $99E4; DATA: level info of level 7 (252 bytes); patched in Q2 like level 1. */
#define Level_InfoUW8 (&MEM[0x9AE0])  /* asm:Level_InfoUW8  bank 6 $9AE0; DATA: level info of level 8 (252 bytes); patched in Q2 like level 1. */
#define Level_InfoUW9 (&MEM[0x9BDC])  /* asm:Level_InfoUW9  bank 6 $9BDC; DATA: level info of level 9 (252 bytes); patched in Q2 like level 1. */
#define Bank_CommonDataBlock (&MEM[0x9CD8])  /* asm:Bank_CommonDataBlock  bank 6 $9CD8; DATA: start of the common data block in ROM ($8E bytes at $9CD8, right after the level 9 info). */
#define Transfer_MenuPalettesBuf (&MEM[0x67F0])  /* asm:Transfer_MenuPalettesBuf  bank 6 (RAM) $67F0; DATA: transfer buffer (selector $12): all 32 palette bytes to $3F00, as used by the file menus. */
#define Transfer_LevelPaletteRow7Buf (&MEM[0x6814])  /* asm:Transfer_LevelPaletteRow7Buf  bank 6 (RAM) $6814; DATA: transfer buffer (selector $06): 4 bytes to $3F1C, sprite palette row 7. */
#define Transfer_LevelNumberBuf (&MEM[0x681C])  /* asm:Transfer_LevelNumberBuf  bank 6 (RAM) $681C; DATA: transfer buffer (selectors $0C and $2E): the text "LEVEL-n" at $2042 in the status bar. */
#define RoomLayout_ColumnDirectoryOW (&MEM[0x6827])  /* asm:RoomLayout_ColumnDirectoryOW  bank 6 (RAM) $6827; TABLE: overworld column directory; index = heap number 0-15 (* 2); value = heap address (low, high). */
#define Transfer_TriforceRow0Buf (&MEM[0x6847])  /* asm:Transfer_TriforceRow0Buf  bank 6 (RAM) $6847; DATA: transfer buffer (selector $52): row 0 of the submenu Triforce outline, 4 tiles at $2AEE. */
#define Transfer_TriforceRow1Buf (&MEM[0x684F])  /* asm:Transfer_TriforceRow1Buf  bank 6 (RAM) $684F; DATA: transfer buffer (selector $54): row 1 of the Triforce outline, 6 tiles at $2B0D. */
#define Transfer_TriforceRow2Buf (&MEM[0x6859])  /* asm:Transfer_TriforceRow2Buf  bank 6 (RAM) $6859; DATA: transfer buffer (selector $56): row 2 of the Triforce outline, 8 tiles at $2B2C. */
#define Transfer_TriforceRow3Buf (&MEM[0x6865])  /* asm:Transfer_TriforceRow3Buf  bank 6 (RAM) $6865; DATA: transfer buffer (selector $58): row 3 of the Triforce outline, 10 tiles at $2B4B. */
#define Transfer_TriforceTextBuf (&MEM[0x6873])  /* asm:Transfer_TriforceTextBuf  bank 6 (RAM) $6873; DATA: transfer buffer (selector $5C): the text "TRIFORCE" at $2BAC (overworld submenu). */

/* ---- bank6/transfer-buf-dispatch ---- */
/* asm:Transfer_SendCurBuf  bank 6 $A080. Sends the transfer buffer chosen by TileBufSelector to the PPU,
 * then resets the transfer state. */
void Transfer_SendCurBuf(void);  /* clobbers X */
/* asm:Transfer_WriteRecord  bank 6 $A0A2. Writes one transfer record (A = PPU address high byte, Y = 0),
 * then falls into Transfer_WriteBuf. */
void Transfer_WriteRecord(u8 ppu_addr_hi /*A*/, u8 offset /*Y*/);  /* clobbers X */
/* asm:Transfer_WriteBuf  bank 6 $A0F6. Writes the transfer records at [00:01] to the PPU until a byte with
 * bit 7 set is found. */
void Transfer_WriteBuf(void);  /* clobbers X */

#define Transfer_BufAddrs (&MEM[0xA000])  /* asm:Transfer_BufAddrs  bank 6 $A000; TABLE: transfer buffer addresses; index = TileBufSelector (even, $00-$7E); value = buffer address. */

/* ---- bank6/transfer-bufs-static ---- */

#define Transfer_Mode1TilesBuf (&MEM[0xA100])  /* asm:Transfer_Mode1TilesBuf  bank 6 $A100; DATA: transfer buffer (selector $14): the file select screen. */
#define Transfer_ModeEandFCharBoardBuf (&MEM[0xA183])  /* asm:Transfer_ModeEandFCharBoardBuf  bank 6 $A183; DATA: transfer buffer (selector $16): the register/eliminate character board (modes $E and $F). */
#define Transfer_GanonPaletteRow7Buf (&MEM[0xA202])  /* asm:Transfer_GanonPaletteRow7Buf  bank 6 $A202; DATA: transfer buffer (selector $36): sprite palette row 7 ($3F1C) for Ganon: $0F $16 $2C $3C. */
#define Transfer_EndingPaletteBuf (&MEM[0xA20A])  /* asm:Transfer_EndingPaletteBuf  bank 6 $A20A; DATA: transfer buffer (selector $6A): the ending palettes. */
#define Transfer_BlankTextLines12Buf (&MEM[0xA21D])  /* asm:Transfer_BlankTextLines12Buf  bank 6 $A21D; DATA: transfer buffer (selector $1E): 24 blank tiles at $21A4 and at $21C4 (person text lines 1, 2). */
#define Transfer_BlankTextLine3AndPricesBuf (&MEM[0xA226])  /* asm:Transfer_BlankTextLine3AndPricesBuf  bank 6 $A226; DATA: transfer buffer (selector $2A): 24 blank tiles at $21E4 (text line 3), 13 at $22C8 (prices). */
#define Transfer_SubmenuTriforceApexBuf (&MEM[0xA22F])  /* asm:Transfer_SubmenuTriforceApexBuf  bank 6 $A22F; DATA: transfer buffer (selector $50): apex of the submenu Triforce outline, 2 tiles at $2ACF. */
#define Transfer_SubmenuTriforceBottomBuf (&MEM[0xA235])  /* asm:Transfer_SubmenuTriforceBottomBuf  bank 6 $A235; DATA: transfer buffer (selector $5A): bottom of the submenu Triforce outline, 12 tiles at $2B6A. */
#define Transfer_GhostPaletteRow7Buf (&MEM[0xA245])  /* asm:Transfer_GhostPaletteRow7Buf  bank 6 $A245; DATA: transfer buffer (selector $20): sprite palette row 7 = $0F $30 $00 $12. */
#define Transfer_GreenBgPaletteRow7Buf (&MEM[0xA24D])  /* asm:Transfer_GreenBgPaletteRow7Buf  bank 6 $A24D; DATA: transfer buffer (selector $22): sprite palette row 7 = $0F $1A $37 $12. */
#define Transfer_BrownBgPaletteRow7Buf (&MEM[0xA255])  /* asm:Transfer_BrownBgPaletteRow7Buf  bank 6 $A255; DATA: transfer buffer (selector $24): sprite palette row 7 = $0F $17 $37 $12. */
#define Transfer_CaveBgPaletteRowsBuf (&MEM[0xA25D])  /* asm:Transfer_CaveBgPaletteRowsBuf  bank 6 $A25D; DATA: transfer buffer (selector $3E): background palette rows 2-3 ($3F08, 8 bytes) for caves. */
#define Transfer_CellarAttrsBuf (&MEM[0xA269])  /* asm:Transfer_CellarAttrsBuf  bank 6 $A269; DATA: transfer buffer (selector $26): cellar attributes: $AA x 32 at $23D0 and x 16 at $23F0. */
#define Transfer_WhitePaletteBottomHalfBuf (&MEM[0xA272])  /* asm:Transfer_WhitePaletteBottomHalfBuf  bank 6 $A272; DATA: transfer buffer (selector $78): background palette rows 2-3 ($3F08) all white ($30). */
#define Transfer_DefaultOWPaletteRow7Buf (&MEM[0xA27E])  /* asm:Transfer_DefaultOWPaletteRow7Buf  bank 6 $A27E; DATA: transfer buffer (selector $7A): sprite palette row 7 = $0F $0F $1C $16. */
#define Transfer_GleeokPaletteRow7Buf (&MEM[0xA286])  /* asm:Transfer_GleeokPaletteRow7Buf  bank 6 $A286; DATA: transfer buffer (selector $7C): sprite palette row 7 = $0F $2A $1A $0C, for Gleeok ($43-$45). */
#define Transfer_AquamentusPaletteRow7Buf (&MEM[0xA28E])  /* asm:Transfer_AquamentusPaletteRow7Buf  bank 6 $A28E; DATA: transfer buffer (selector $08): sprite palette row 7 = $0F $0A $29 $30, for Aquamentus ($3D). */
#define Transfer_OrangeBossPaletteRow7Buf (&MEM[0xA296])  /* asm:Transfer_OrangeBossPaletteRow7Buf  bank 6 $A296; DATA: transfer buffer (selector $0A): sprite palette row 7 = $0F $17 $27 $30. */
#define Transfer_BombCapacityPriceTextBuf (&MEM[0xA29E])  /* asm:Transfer_BombCapacityPriceTextBuf  bank 6 $A29E; DATA: transfer buffer (selector $6C): the text "-100" at $22CD (price of the more-bombs offer). */
#define Transfer_LifeOrMoneyCostTextBuf (&MEM[0xA2A6])  /* asm:Transfer_LifeOrMoneyCostTextBuf  bank 6 $A2A6; DATA: transfer buffer (selector $76): "-1", five blanks, "-50" at $22CB (life-or-money man). */
#define Transfer_Mode8TextBuf (&MEM[0xA2B4])  /* asm:Transfer_Mode8TextBuf  bank 6 $A2B4; DATA: transfer buffer (selector $04): the continue menu. */
#define Transfer_StatusBarStaticsBuf (&MEM[0xA2D3])  /* asm:Transfer_StatusBarStaticsBuf  bank 6 $A2D3; DATA: transfer buffer (selector $0E): the fixed parts of the status bar. */
#define Transfer_InventoryTextBuf (&MEM[0xA316])  /* asm:Transfer_InventoryTextBuf  bank 6 $A316; DATA: transfer buffer (selector $30): the text "INVENTORY" at $2984. */
#define Transfer_SubmenuBoxesTopsBuf (&MEM[0xA323])  /* asm:Transfer_SubmenuBoxesTopsBuf  bank 6 $A323; DATA: transfer buffer (selector $32): tops of the two submenu boxes. */
#define Transfer_SubmenuBoxesSidesBuf (&MEM[0xA337])  /* asm:Transfer_SubmenuBoxesSidesBuf  bank 6 $A337; DATA: transfer buffer (selector $34): sides of the two submenu boxes. */
#define Transfer_SelectedItemBoxBottomBuf (&MEM[0xA348])  /* asm:Transfer_SelectedItemBoxBottomBuf  bank 6 $A348; DATA: transfer buffer (selector $38): bottom of the selected-item box, 4 tiles at $2A27. */
#define Transfer_UseBButtonTextBuf (&MEM[0xA350])  /* asm:Transfer_UseBButtonTextBuf  bank 6 $A350; DATA: transfer buffer (selector $3A): the text "USE B BUTTON" at $2A42. */
#define Transfer_InventoryBoxBottomBuf (&MEM[0xA360])  /* asm:Transfer_InventoryBoxBottomBuf  bank 6 $A360; DATA: transfer buffer (selector $3C): the text "FOR THIS" at $2A64 and the inventory box bottom. */
#define Transfer_SubmenuMapTextsAndSheetTopBuf (&MEM[0xA378])  /* asm:Transfer_SubmenuMapTextsAndSheetTopBuf  bank 6 $A378; DATA: transfer buffer (selector $40): dungeon submenu texts and the top edge of the map sheet. */
#define Transfer_SubmenuMapSheetBottomEdgeBuf (&MEM[0xA39C])  /* asm:Transfer_SubmenuMapSheetBottomEdgeBuf  bank 6 $A39C; DATA: transfer buffer (selector $42): bottom edge of the dungeon map sheet, 16 tiles at $2BAC. */
#define Transfer_SubmenuAttrs1Buf (&MEM[0xA3B0])  /* asm:Transfer_SubmenuAttrs1Buf  bank 6 $A3B0; DATA: transfer buffer (selector $48): submenu attributes 1: $05 x 3 at $2BD9, $00 x 11 at $2BDC. */
#define Transfer_SubmenuAttrs2Buf (&MEM[0xA3B9])  /* asm:Transfer_SubmenuAttrs2Buf  bank 6 $A3B9; DATA: transfer buffer (selector $4A): submenu attributes, part 2: $55 x 22 at $2BE9. */
#define Transfer_BlankBottomRowNT2Buf (&MEM[0xA3BE])  /* asm:Transfer_BlankBottomRowNT2Buf  bank 6 $A3BE; DATA: transfer buffer (selector $4C): 32 blank tiles at $2BA0 (a row of the second name table). */
#define Transfer_BlankRow7NT2Buf (&MEM[0xA3C3])  /* asm:Transfer_BlankRow7NT2Buf  bank 6 $A3C3; DATA: transfer buffer (selector $4E): 32 blank tiles at $28E0. */
#define Transfer_Mode11DeadLinkPaletteBuf (&MEM[0xA3C8])  /* asm:Transfer_Mode11DeadLinkPaletteBuf  bank 6 $A3C8; DATA: transfer buffer (selector $2C): dead Link's palette (sprite row 4, $3F10) = $0F $10 $30 $00. */
#define Transfer_GameOverBuf (&MEM[0xA3D0])  /* asm:Transfer_GameOverBuf  bank 6 $A3D0; DATA: transfer buffer (selector $46): the death screen's "GAME OVER " text at $224C. */
#define Transfer_Mode11BackgroundPaletteBottomHalfBuf (&MEM[0xA3E8])  /* asm:Transfer_Mode11BackgroundPaletteBottomHalfBuf  bank 6 $A3E8; DATA: transfer buffer (selector $5E): death: background palette rows 2-3 ($3F08). */
#define Transfer_Mode11PlayAreaAttrsTopHalfBuf (&MEM[0xA3F4])  /* asm:Transfer_Mode11PlayAreaAttrsTopHalfBuf  bank 6 $A3F4; DATA: transfer buffer (selector $60): death: attributes $FF x 24 at $23D0 (upper play area). */
#define Transfer_Mode11PlayAreaAttrsBottomHalfBuf (&MEM[0xA3F9])  /* asm:Transfer_Mode11PlayAreaAttrsBottomHalfBuf  bank 6 $A3F9; DATA: transfer buffer (selector $62): death: attributes $FF x 24 at $23E8 (lower play area). */
#define Transfer_StoryTileAttrBuf (&MEM[0xA3FE])  /* asm:Transfer_StoryTileAttrBuf  bank 6 $A3FE; DATA: transfer buffer (selector $02): story screen tiles and attributes (1131-byte blob). */
#define Transfer_GameTitleBuf (&MEM[0xA869])  /* asm:Transfer_GameTitleBuf  bank 6 $A869; DATA: transfer buffer (selector $10): title screen tiles and attributes (1121-byte blob). */

/* ---- bank7/run-game-nmi ---- */
/* asm:Reset_RunGame  bank 7 $E440. Boot entry after reset: clears RAM, sound and video, enables the NMI,
 * then idles forever. */
void Reset_RunGame(void);  /* clobbers X */
/* asm:Reset_LoopForever  bank 7 $E45B. The main thread idles here forever; every frame is done by Nmi_Isr. */
void Reset_LoopForever(void);
/* asm:Reset_ClearAudioAndVideo  bank 7 $E45E. Resets the DMC level, enables the four tone/noise channels,
 * blanks the screen and both name tables. */
void Reset_ClearAudioAndVideo(void);  /* clobbers X */
/* asm:Ppu_TurnOffVideoAndClearNameTables  bank 7 $E46D. Hides all sprites, resets scroll and PPU control,
 * turns rendering off, blanks both name tables. */
void Ppu_TurnOffVideoAndClearNameTables(void);  /* clobbers X */
/* asm:Ppu_ClearNameTableAtHiAddr  bank 7 $E47D. Fills the name table at address A * $100 with blank tile $24
 * and attribute byte 0. */
void Ppu_ClearNameTableAtHiAddr(u8 name_table_hi /*A*/);  /* clobbers X */
/* asm:Nmi_Isr  bank 7 $E484. NMI handler: runs one complete game frame, once per vertical blank. */
void Nmi_Isr(void);  /* clobbers X */

#define Sample_PcmData (&MEM[0xC000])  /* asm:Sample_PcmData  bank 7 $C000; DATA: DMC (delta modulation) sample bytes, $2400 bytes at $C000-$E3FF, for the sound driver in bank 0. */
#define Tile_PlayAreaColumnAddrs (&MEM[0xE400])  /* asm:Tile_PlayAreaColumnAddrs  bank 7 $E400; TABLE: address of each tile column of PlayAreaTiles; index = column 0-$1F (times 2); value = address, lo/hi. */

/* ---- bank7/ppu-tablejump-input ---- */
/* asm:Ppu_ResetRegisters  bank 7 $E580. Zeroes the PPU scroll and its RAM copies and sets PPU control to
 * $30. */
void Ppu_ResetRegisters(void);
/* asm:Ppu_ClearNameTable  bank 7 $E594. Fills one name table with a tile and its attribute table with one
 * attribute byte. */
void Ppu_ClearNameTable(u8 name_table_hi /*A*/, u8 tile /*X*/, u8 attribute_byte /*Y*/);  /* clobbers X */
/* asm:Util_TableJump  bank 7 $E5E2. Jumps to entry A of the address table that directly follows the JSR to
 * this routine. */
bool Util_TableJump(u8 entry_index /*A*/);
/* asm:Sprite_HideAll  bank 7 $E5F7. Hides all 64 sprites by setting the Y of every record in the sprite
 * buffer to $F8. */
void Sprite_HideAll(void);  /* clobbers X */
/* asm:Util_ClearRam0300UpTo  bank 7 $E608. Zeroes RAM from $0300 up to and including byte Y of page A, then
 * marks DynTileBuf empty. */
void Util_ClearRam0300UpTo(u8 last_page /*A*/, u8 last_low /*Y*/);
/* asm:Ppu_TurnOffAllVideo  bank 7 $E625. Turns all rendering off: writes 0 to the PPU mask register and to
 * CurPpuMask. */
void Ppu_TurnOffAllVideo(void);
/* asm:Input_ReadControllers  bank 7 $E62D. Reads both controllers into ButtonsDown and ButtonsPressed (index
 * 0 = controller 1, 1 = controller 2). */
void Input_ReadControllers(void);  /* clobbers X */
/* asm:Input_ReadOneController  bank 7 $E640. Reads one controller until a reading repeats, then updates its
 * ButtonsDown and ButtonsPressed. */
u8   Input_ReadOneController(u8 compare_with /*A*/, u8 controller /*X*/);

/* ---- bank7/next-room-room-flags ---- */
/* asm:StatusBar_UpdateTriforceMarker  bank 7 $E679. In a dungeon with its compass, draws the Triforce room
 * marker on the status bar map. */
void StatusBar_UpdateTriforceMarker(void);  /* clobbers X */
/* asm:Room_CalcNext  bank 7 $E68F. Sets NextRoomId to the room on the side Link faces, if the door type
 * there lets him through. */
void Room_CalcNext(void);  /* clobbers X */
/* asm:Room_CalcNext_Dispatch  bank 7 $E6A1. Second entry: A = door type (table index), Y = direction bit. */
void Room_CalcNext_Dispatch(u8 door_type /*A*/, u8 dir_bit /*Y*/);  /* clobbers X */
/* asm:Room_CalcNext_OW  bank 7 $E6B8. OW path of Room_CalcNext: Link's direction with door type 0 (open). */
void Room_CalcNext_OW(void);  /* clobbers X */
/* asm:RoomFlags_MarkVisited  bank 7 $E6C6. Sets bit 5 ($20) of the current room's flag byte. */
void RoomFlags_MarkVisited(void);
/* asm:RoomFlags_MarkVisited_Return  bank 7 $E6CD. Shared RTS of RoomFlags_MarkVisited and
 * StatusBar_UpdateTriforceMarker. */
void RoomFlags_MarkVisited_Return(void);
/* asm:RoomFlags_Get  bank 7 $E6CE. Reads the current room's flag byte. */
u8   RoomFlags_Get(u8 *room_id /*Y*/);

#define Room_CalcNext_JumpTable (&MEM[0xE6A6])  /* asm:Room_CalcNext_JumpTable  bank 7 $E6A6; TABLE: handler per door type for Room_CalcNext; index = door type; value = routine address. */
#define Util_BitMasks (&MEM[0xE6BE])  /* asm:Util_BitMasks  bank 7 $E6BE; TABLE: single-bit masks; index = bit number 0-7; value = 1 << index. */

/* ---- bank7/room-item-draw ---- */
/* asm:Item_DrawRoomItemOnMonster  bank 7 $E6DD. Moves the room item (object slot $13) onto the monster in
 * object slot 1 and draws it there. */
void Item_DrawRoomItemOnMonster(u8 carrier_index /*X*/);  /* clobbers X */
/* asm:Item_DrawObject_PopAndReturn  bank 7 $E6E8. Exit of Item_DrawObject when the item is not drawn this
 * frame: drops the saved item id, returns. */
void Item_DrawObject_PopAndReturn(void);  /* part of Item_DrawObject: never called */
/* asm:Item_MoveAndDrawRoomItem  bank 7 $E6EA. Draws the room item if the room has one that is still there,
 * on the slot 1 monster if it carries it. */
void Item_MoveAndDrawRoomItem(void);  /* clobbers X */
/* asm:Item_DrawRoomItemAtSlot  bank 7 $E70C. Draws the room item (RoomItemId) at the position of object slot
 * X; falls into Item_DrawObject. */
void Item_DrawRoomItemAtSlot(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Item_DrawObject  bank 7 $E70E. Draws item id A at the position of object slot X, flashing while its
 * lifetime byte is >= $F0. */
void Item_DrawObject(u8 item_id /*A*/, u8 x_in /*X*/);  /* clobbers X */
/* asm:Item_DrawInInventory  bank 7 $E735. Draws the item of an item slot as Link owns it: palette base = the
 * inventory value of the slot. */
void Item_DrawInInventory(u8 slot /*X*/, u8 image_slot /*Y*/);  /* clobbers X */
/* asm:Item_DrawBySlot  bank 7 $E73A. Picks the sprite palette for an item slot and writes its sprites. */
void Item_DrawBySlot(u8 slot /*X*/, u8 image_slot /*Y*/);  /* clobbers X */

/* ---- bank7/status-bar-lift-item ---- */
/* asm:StatusBar_SelectAndDrawPotion  bank 7 $E783. Switches the selection from the letter to the potion
 * (item slot 7) and draws the potion as B item. */
void StatusBar_SelectAndDrawPotion(u8 item_value /*A*/);  /* clobbers X */
/* asm:StatusBar_DrawItemsAndEnsureSelection  bank 7 $E78A. Draws the B item and the sword in the status bar,
 * first repairing SelectedItemSlot if needed. */
void StatusBar_DrawItemsAndEnsureSelection(void);  /* clobbers X */
/* asm:StatusBar_DrawItemB  bank 7 $E7A0. Draws the item of item slot X at the B position of the status bar,
 * then goes on to the sword. */
void StatusBar_DrawItemB(u8 item_value /*A*/, u8 item_slot /*X*/);  /* clobbers X */
/* asm:StatusBar_DrawBoomerang  bank 7 $E7B5. Selection 0: draws the magic boomerang if owned, else the
 * wooden one; with neither, reselects. */
void StatusBar_DrawBoomerang(void);  /* clobbers X */
/* asm:StatusBar_FindItemOrDrawSword  bank 7 $E7C6. Draws only the sword if slot X holds an item (the B item
 * follows next frame); else falls into the search. */
void StatusBar_FindItemOrDrawSword(u8 item_slot /*X*/);  /* clobbers X */
/* asm:StatusBar_EnsureSelectedItem  bank 7 $E7CB. Sets SelectedItemSlot to an occupied selectable item slot,
 * searching backward from slot X. */
void StatusBar_EnsureSelectedItem(u8 start_slot /*X*/);  /* clobbers X */
/* asm:StatusBar_DrawSword  bank 7 $E7D7. Draws Link's sword at the A position of the status bar, if he has
 * one. */
void StatusBar_DrawSword(void);  /* clobbers X */
/* asm:StatusBar_CheckMissingItem  bank 7 $E7EE. Handles an empty selected slot: the potion slot falls back
 * to the letter, any other slot is reselected. */
void StatusBar_CheckMissingItem(u8 item_slot /*X*/);  /* clobbers X */
/* asm:Link_CheckLiftItem  bank 7 $E7FE. While Link holds up an item: keeps him halted, counts the lift timer
 * down and draws the pose. */
void Link_CheckLiftItem(void);  /* clobbers X */
/* asm:Link_SetUpAndDrawLiftingItem  bank 7 $E80C. Places the lifted item (object slot $13) at Link's X, $10
 * pixels above him, then draws both. */
void Link_SetUpAndDrawLiftingItem(void);  /* clobbers X */
/* asm:Link_DrawLiftingItem  bank 7 $E817. Draws Link in the item-lifting pose and the lifted item at the
 * position of object slot $13. */
void Link_DrawLiftingItem(void);  /* clobbers X */
/* asm:Link_DrawLiftingItem_Return  bank 7 $E847. Shared RTS of Link_DrawLiftingItem and StatusBar_DrawSword. */
void Link_DrawLiftingItem_Return(void);
/* asm:Link_EndLiftingItem  bank 7 $E848. Ends the lift: Link's state back to 0 (idle), ItemTypeToLift
 * cleared, dungeon song restarted. */
void Link_EndLiftingItem(void);
/* asm:Link_EndLiftingItem_Return  bank 7 $E859. Shared RTS of Link_EndLiftingItem and Link_CheckLiftItem. */
void Link_EndLiftingItem_Return(void);

/* ---- bank7/tile-obj-tiles ---- */
/* asm:Room_GetUniqueRoomId  bank 7 $E85A. Gets the current room's unique room id (bits 5-0 of its attribute
 * byte D). */
u8   Room_GetUniqueRoomId(void);
/* asm:Tile_ChangeTileObjTiles  bank 7 $E862. Replaces the 2x2 background tiles of the square under an
 * object, on screen and in the tile map. */
u8   Tile_ChangeTileObjTiles(u8 first_tile /*A*/, u8 obj_index /*X*/);  /* returns X */
/* asm:Tile_FillTileMap  bank 7 $E8D8. Fills the whole play area tile map ($6530-$67EF) with one tile. */
void Tile_FillTileMap(void);

/* ---- bank7/init-mode-dispatch ---- */
/* asm:Mode_InitGameOrMode  bank 7 $E8F8. Per-frame entry while a mode is initializing: sets the game up
 * once, then runs the mode's init. */
void Mode_InitGameOrMode(void);  /* clobbers X */
/* asm:Mode_Init  bank 7 $E919. Switches to bank 5 and jumps to the init routine of the current game mode. */
void Mode_Init(void);  /* clobbers X */
/* asm:Mode0Demo_InitPatternsOrDemo  bank 7 $E94B. Mode 0 init: loads the common and the demo pattern tables
 * if missing, else runs the demo init tasks. */
void Mode0Demo_InitPatternsOrDemo(void);  /* clobbers X */
/* asm:Mode1Menu_Init  bank 7 $E96F. Mode 1 init: trampoline to the file menu init in bank 2. */
void Mode1Menu_Init(void);  /* clobbers X */
/* asm:Mode2Load_Init  bank 7 $E977. Mode 2 init: on submode 0 forgets room history and kill counts and loads
 * the level's patterns. */
void Mode2Load_Init(void);  /* clobbers X */
/* asm:Mode7Scroll_Init  bank 7 $E9A1. Mode 7 init: runs the scroll init submode, then sets name table
 * mirroring for the scroll direction. */
void Mode7Scroll_Init(void);  /* clobbers X */
/* asm:ModeERegister_Init  bank 7 $E9C3. Mode $E and $F init: trampoline to the register/eliminate init in
 * bank 2. */
void ModeERegister_Init(void);  /* clobbers X */
/* asm:Mode13WinGame_Init  bank 7 $E9CB. Mode $13 init: sets horizontal mirroring, then runs the ending init
 * in bank 2. */
void Mode13WinGame_Init(void);  /* clobbers X */
/* asm:Mode3Unfurl_Init  bank 7 $E9D8. Mode 3 init: turns video off and runs the unfurl init step selected by
 * GameSubmode (0-8). */
void Mode3Unfurl_Init(void);  /* clobbers X */
/* asm:Mode3Unfurl_Init_Sub0  bank 7 $E9F7. Mode 3 init step 0: blanks the screen, then clears the room
 * history (falls through). */
void Mode3Unfurl_Init_Sub0(void);  /* clobbers X */
/* asm:RoomHistory_Clear  bank 7 $EA00. Zeroes the six RoomHistory entries and IsSwordShotForced. */
u8   RoomHistory_Clear(void);
/* asm:Mode3Unfurl_Init_Sub1  bank 7 $EA11. Mode 3 init step 1: chooses the room Link starts in, then cues
 * the level palettes (falls through). */
void Mode3Unfurl_Init_Sub1(void);  /* clobbers X */
/* asm:Palette_PatchLinkColorAndCueLevelPalettes  bank 7 $EA2B. Copies Link's tunic colour into the level
 * palettes, cues their transfer and advances the submode. */
void Palette_PatchLinkColorAndCueLevelPalettes(void);  /* clobbers X */
/* asm:Sprite_DrawBetweenRooms  bank 7 $EA3D. Redraws the sprites that stay visible between rooms: map
 * markers, Link, status bar items. */
void Sprite_DrawBetweenRooms(void);  /* clobbers X */
/* asm:Link_ResetStateAndClock  bank 7 $EA51. Makes Link idle (state 0) and turns the clock off. */
void Link_ResetStateAndClock(void);

#define Mode_Init_JumpTable (&MEM[0xE923])  /* asm:Mode_Init_JumpTable  bank 7 $E923; TABLE: mode init routines; index = GameMode ($00-$13); value = routine address. */
#define Mode3Unfurl_Init_JumpTable (&MEM[0xE9E5])  /* asm:Mode3Unfurl_Init_JumpTable  bank 7 $E9E5; TABLE: mode 3 init steps; index = GameSubmode; value = routine address. */
#define Palette_SaveSlotRowOffsets (&MEM[0xEA0E])  /* asm:Palette_SaveSlotRowOffsets  bank 7 $EA0E; TABLE: offset of a save slot's palette row within the menu palettes, counted from row 4; */

/* ---- bank7/init-mode5-play ---- */
/* asm:Mode5Play_Init  bank 7 $EA6B. Mode 5 init: draws Link, cues the palette for sprite palette row 7, then
 * runs the room tasks. */
void Mode5Play_Init(void);  /* clobbers X */
/* asm:Room_RunEntryTasks_SetBounds  bank 7 $EACB. Room tasks, entry 1 of 3: sets the object bounds for the
 * overworld or a dungeon (falls through). */
void Room_RunEntryTasks_SetBounds(void);  /* clobbers X */
/* asm:Room_RunEntryTasks_MarkVisited  bank 7 $EAD3. Room tasks, entry 2 of 3: in a dungeon marks the room
 * visited and blanks the priority sprites. */
void Room_RunEntryTasks_MarkVisited(void);  /* clobbers X */
/* asm:Room_RunEntryTasks  bank 7 $EADD. Room tasks, entry 3 of 3: creates room objects, records the room in
 * RoomHistory, begins updating. */
void Room_RunEntryTasks(void);  /* clobbers X */

#define Palette_BossTransferBufSelectors (&MEM[0xEA59])  /* asm:Palette_BossTransferBufSelectors  bank 7 $EA59; TABLE: palette transfer buffer for a boss room; index = same as Palette_BossObjTypes; */
#define Palette_BossObjTypes (&MEM[0xEA62])  /* asm:Palette_BossObjTypes  bank 7 $EA62; TABLE: object types that get their own sprite palette row 7; index 0-8; value = object type. */

/* ---- bank7/update-mode-dispatch ---- */
/* asm:Mode_Update  bank 7 $EB30. Switches to bank 2 and jumps to the update routine of the current game
 * mode. */
void Mode_Update(void);  /* clobbers X */
/* asm:Mode7Scroll_Update  bank 7 $EB62. Mode 7 update: runs the scroll step; when the sprite-0 check ends,
 * restores horizontal mirroring. */
void Mode7Scroll_Update(void);  /* clobbers X */
/* asm:Mode8Continue_Update  bank 7 $EB76. Mode 8 update: trampoline to the continue/save/retry menu update
 * in bank 5. */
void Mode8Continue_Update(void);
/* asm:Mode10Stairs_Update  bank 7 $EB7E. Mode $10 update: trampoline to the stairs walk update in bank 5. */
void Mode10Stairs_Update(void);  /* clobbers X */
/* asm:Mode11Death_Update  bank 7 $EB86. Mode $11 update: trampoline to the death sequence update in bank 5. */
void Mode11Death_Update(void);  /* clobbers X */
/* asm:Mode12EndLevel_Update  bank 7 $EB8E. Mode $12 update: trampoline to the end-of-level sequence update
 * in bank 5. */
void Mode12EndLevel_Update(void);  /* clobbers X */
/* asm:Mode2Load_Update  bank 7 $EB96. Mode 2 update: applies the Q2 patches to the loaded level data, then
 * goes to mode 3. */
void Mode2Load_Update(void);  /* clobbers X */
/* asm:Mode_GoToNext  bank 7 $EBA1. Adds 1 to GameMode and ends the current mode, so the new mode's init runs
 * next frame. */
u8   Mode_GoToNext(void);
/* asm:Mode_End  bank 7 $EBA3. Ends the current mode: clears IsUpdatingMode and GameSubmode. */
u8   Mode_End(void);
/* asm:Mode3Unfurl_Update  bank 7 $EBAA. Mode 3 update: opens the curtain; when it is fully open, goes to
 * mode 4. */
void Mode3Unfurl_Update(void);  /* clobbers X */
/* asm:Mode4Enter_UpdateEnterOrLeave  bank 7 $EBC0. Mode 4 and 6 update: walks Link into or out of a room
 * without input, then goes to the next mode. */
void Mode4Enter_UpdateEnterOrLeave(void);  /* clobbers X */
/* asm:Mode_GoToNext_PlayLevelSong  bank 7 $EBEA. Requests the current level's song, then goes to the next
 * mode with Link's grid offset reset. */
void Mode_GoToNext_PlayLevelSong(void);
/* asm:Mode_GoToNext_ResetGridOffset  bank 7 $EBF2. Second entry: goes to the next mode and sets Link's
 * ObjGridOffset to 0, without a song request. */
void Mode_GoToNext_ResetGridOffset(void);
/* asm:Mode_GoToNext_Return  bank 7 $EBF8. Shared RTS, also used by Mode3Unfurl_Update and Mode5Play_Update. */
void Mode_GoToNext_Return(void);
/* asm:Mode4Enter_StepOutside  bank 7 $EBF9. Mode 4 update while leaving underground: raises Link out of an
 * entrance, then goes to mode 5. */
void Mode4Enter_StepOutside(void);  /* clobbers X */

#define Mode_Update_JumpTable (&MEM[0xEB3A])  /* asm:Mode_Update_JumpTable  bank 7 $EB3A; TABLE: mode update routines; index = GameMode ($00-$13); value = routine address. */
#define Song_LevelRequests (&MEM[0xEBE0])  /* asm:Song_LevelRequests  bank 7 $EBE0; TABLE: song request for a level; index = CurLevel (0 = overworld, 1-9); value = SongRequest bit. */

/* ---- bank7/mode5-play-update ---- */
/* asm:Mode5Play_Update  bank 7 $EC1B. Runs one frame of play: flute freeze, room brightening, pause,
 * submenu, else the world update. */
void Mode5Play_Update(void);  /* clobbers X */
/* asm:Mode5Play_UpdateWorld  bank 7 $EC7A. Updates Link, the chase target, the weapon slots, object slots
 * $0B-$01 and the per-room checks. */
void Mode5Play_UpdateWorld(void);  /* clobbers X */
/* asm:World_UpdateHeartsAndRupees  bank 7 $ED89. Steps the heart refill and the rupee count, one tick each
 * (World_FillHearts, Inv_ChangeRupees). */
void World_UpdateHeartsAndRupees(void);  /* clobbers X */
/* asm:Link_Update  bank 7 $EDA0. Updates Link for one frame: invincibility timer, input, movement,
 * animation, grid alignment. */
void Link_Update(void);  /* clobbers X */
/* asm:Link_EndMoveAndAnimateInRoom  bank 7 $EDC5. Finishes Link's move in a room: animate, draw behind UW
 * door frames, snap to the grid. */
void Link_EndMoveAndAnimateInRoom(void);  /* clobbers X */
/* asm:Obj_SnapToGrid  bank 7 $EDD7. Snaps an object that is on a grid point to X = multiple of 8, Y =
 * (multiple of 8) + 5. */
void Obj_SnapToGrid(u8 obj_index /*X*/);
/* asm:Obj_SnapToGrid_Return  bank 7 $EDEA. Shared return of Link_Update, Link_EndMoveAndAnimateInRoom and
 * Obj_SnapToGrid. */
void Obj_SnapToGrid_Return(void);

/* ---- bank7/tile-collision ---- */
/* asm:Tile_GetUnderObj  bank 7 $EDF4. Gets the tile under an object's hotspot (ObjX, ObjY + $0B), with no
 * look-ahead. */
u8   Tile_GetUnderObj(u8 obj_index /*X*/);
/* asm:Tile_GetAheadOfObj  bank 7 $EDFA. Gets the tile one step ahead of an object in direction [0F]. */
u8   Tile_GetAheadOfObj(u8 obj_index /*X*/);
/* asm:Tile_GetAtObjOffset  bank 7 $EE10. Reads the play-area tile at an object's hotspot moved by Y pixels
 * along the axis of [0F]. */
u8   Tile_GetAtObjOffset(u8 obj_index /*X*/, u8 signed_pixel_offset /*Y*/);

#define Tile_WalkableTilesOW (&MEM[0xEDEB])  /* asm:Tile_WalkableTilesOW  bank 7 $EDEB; TABLE: overworld tiles at or above $89 that are walkable all the same; index = 0-8 (search order 8 */

/* ---- bank7/shove ---- */
/* asm:Shove_Update  bank 7 $EEB8. Advances an object's knockback by one frame: validate on the first call,
 * then move up to 4 pixels. */
void Shove_Update(u8 obj_index /*X*/);
/* asm:Shove_Reset  bank 7 $EEE4. Ends an object's knockback: clears ObjShoveDir,X and ObjShoveDistance,X. */
u8   Shove_Reset(u8 obj_index /*X*/);
/* asm:Shove_SetDirAndDistance  bank 7 $EEE6. Second entry: stores A (callers pass 0) in ObjShoveDir,X and
 * ObjShoveDistance,X. A is unchanged. */
void Shove_SetDirAndDistance(u8 value /*A*/, u8 obj_index /*X*/);
/* asm:Shove_MovePixels  bank 7 $EEEB. Moves a shoved object up to 4 pixels, one at a time, stopping the
 * shove at the first obstacle. */
void Shove_MovePixels(u8 obj_index /*X*/);

/* ---- bank7/flute ---- */
/* asm:Flute_Wield  bank 7 $EF71. Uses the flute: plays the tune, freezes play for $98 frames, then acts by
 * level, room and quest. */
void Flute_Wield(void);  /* clobbers X */
/* asm:Flute_Wield_Return  bank 7 $EFCF. Shared return; also the early exit of Walker_Move
 * (bank7/walker-move.asm). */
void Flute_Wield_Return(void);

#define Flute_SecretRoomIdsOW (&MEM[0xEF66])  /* asm:Flute_SecretRoomIdsOW  bank 7 $EF66; TABLE: overworld rooms where the flute reveals a secret; index = 0-10; value = room id. */

/* ---- bank7/walker-move ---- */
/* asm:Walker_Move  bank 7 $EFD0. Moves Link or a walking monster for one frame: picks the direction, applies
 * every blocker, moves. */
u8   Walker_Move(u8 walker_index /*X*/);  /* returns X */
/* asm:Obj_MoveByQSpeed  bank 7 $F08D. Moves an object along one axis by its q-speed: 4 sub-steps per call, 1
 * pixel per fraction carry. */
void Obj_MoveByQSpeed(u8 obj_index /*X*/);

/* ---- bank7/walker-collision-screen-edge ---- */
/* asm:Walker_CheckTileCollision  bank 7 $F0E3. On a grid point, tests the tile ahead: Link stops or gets the
 * screen edge test; a monster turns. */
void Walker_CheckTileCollision(u8 walker_index /*X*/);
/* asm:Unused_WalkerReverseWhenBlocked  bank 7 $F110. Dead code: a blocked monster with object attribute $10
 * would reverse ObjDir here. */
void Unused_WalkerReverseWhenBlocked(u8 walker_index /*X*/);  /* clobbers X */
/* asm:Walker_TestTileAhead  bank 7 $F116. Tests the tile ahead in direction [0F]; loop head of the monsters'
 * alternate direction search. */
void Walker_TestTileAhead(u8 walker_index /*X*/);  /* clobbers X */
/* asm:Walker_RejectDirAndTryNext  bank 7 $F122. Monster's direction rejected (tile or room bound): turn
 * around (attribute $10) or try the next. */
void Walker_RejectDirAndTryNext(u8 walker_index /*X*/);  /* clobbers X */
/* asm:Walker_TryNextAltDir  bank 7 $F129. Takes the next alternate direction into [0F] and tests it, until
 * the search ends. */
void Walker_TryNextAltDir(u8 walker_index /*X*/);  /* clobbers X */
/* asm:Link_StopAtUnwalkableTile  bank 7 $F133. Link on a grid point facing an unwalkable tile: stop; in the
 * OW still run the screen edge test. */
void Link_StopAtUnwalkableTile(u8 link_index /*X*/);  /* clobbers X */
/* asm:Walker_CheckTileCollision_Return  bank 7 $F148. Shared RTS of Walker_CheckTileCollision and
 * Walker_AcceptMovingDir. */
void Walker_CheckTileCollision_Return(void);
/* asm:Obj_ResetMovingDir  bank 7 $F149. Cancels the move: sets the moving direction [0F] to 0. */
u8   Obj_ResetMovingDir(void);
/* asm:Walker_AcceptMovingDir  bank 7 $F14E. Accepts direction [0F]: a monster goes to the room bound test,
 * Link to the screen edge test. */
void Walker_AcceptMovingDir(u8 walker_index /*X*/);  /* clobbers X */
/* asm:Link_CheckScreenEdge  bank 7 $F161. Starts a room change when Link stands exactly on the screen edge
 * his input direction points at. */
void Link_CheckScreenEdge(void);  /* clobbers X */
/* asm:Mode5Play_GoToNextMode  bank 7 $F182. Ends play mode: adds 1 to GameMode (5 -> 6, leave room) and
 * clears Link's movement state. */
void Mode5Play_GoToNextMode(void);  /* clobbers X */
/* asm:Link_CheckScreenEdge_ReturnX0  bank 7 $F195. Shared exit of Walker_AcceptMovingDir,
 * Link_CheckScreenEdge and Mode5Play_GoToNextMode: returns X = 0 (Link). */
void Link_CheckScreenEdge_ReturnX0(void);  /* clobbers X */
/* asm:Walker_CheckRoomBound  bank 7 $F198. Monster with a walkable tile ahead: accepts [0F] as ObjDir unless
 * it leads across a room bound. */
void Walker_CheckRoomBound(u8 walker_index /*X*/);  /* clobbers X */
/* asm:Walker_GetNextAltDir  bank 7 $F1A0. Gives the next direction to try for a blocked walker and advances
 * the search step [0E]. */
u8   Walker_GetNextAltDir(u8 obj_index /*X*/);
/* asm:Walker_AltDir_GetRandomObjPerpendicularDir  bank 7 $F1AF. Search step 0: returns a random direction
 * perpendicular to the object's facing. */
u8   Walker_AltDir_GetRandomObjPerpendicularDir(u8 obj_index /*X*/);
/* asm:Walker_AltDir_GetMovingOppositeDir  bank 7 $F1C3. Search step 1: returns the opposite of the direction
 * in [0F] (the one step 0 tried). */
u8   Walker_AltDir_GetMovingOppositeDir(void);
/* asm:Obj_ReverseDirAndMovingDir  bank 7 $F1D0. Reverses an object's facing and makes it the moving
 * direction; also search step 2. */
u8   Obj_ReverseDirAndMovingDir(u8 obj_index /*X*/);
/* asm:Walker_AltDir_EndLoop  bank 7 $F1DA. Search step 3: ends the search; returns A = 0 and [0E] = 0. */
u8   Walker_AltDir_EndLoop(void);
/* asm:Walker_FaceUnblockedDir  bank 7 $F1DF. Turns a monster on a grid point to face an open direction, if
 * the search below finds one. */
void Walker_FaceUnblockedDir(u8 obj_index /*X*/);
/* asm:Walker_FaceUnblockedDir_Return  bank 7 $F1FC. Shared RTS of Walker_FaceUnblockedDir; also the early
 * exit of Link_EndMoveAndAnimate. */
void Walker_FaceUnblockedDir_Return(void);

#define Link_ScreenEdgeBounds (&MEM[0xF0DF])  /* asm:Link_ScreenEdgeBounds  bank 7 $F0DF; TABLE: Link's screen edge coordinates; index = 0 up, 1 down, 2 left, 3 right; value = ObjY or ObjX. */
#define Walker_GetNextAltDir_JumpTable (&MEM[0xF1A7])  /* asm:Walker_GetNextAltDir_JumpTable  bank 7 $F1A7; TABLE: alternate direction search steps; index = step in [0E] (0-3); value = routine address. */

/* ---- bank7/link-animate-ladder ---- */
/* asm:Link_EndMoveAndAnimate_ReturnToBank4  bank 7 $F213. Link_EndMoveAndAnimate for callers in bank 4:
 * returns with bank 4 switched in. */
void Link_EndMoveAndAnimate_ReturnToBank4(void);  /* clobbers X */
/* asm:Link_EndMoveAndDraw_ReturnToBank1  bank 7 $F21B. Link_EndMoveAndDraw for callers in bank 1: returns
 * with bank 1 switched in. */
void Link_EndMoveAndDraw_ReturnToBank1(void);  /* clobbers X */
/* asm:Link_EndMoveAndAnimate_ReturnToBank1  bank 7 $F223. Link_EndMoveAndAnimate for callers in bank 1:
 * returns with bank 1 switched in. */
void Link_EndMoveAndAnimate_ReturnToBank1(void);  /* clobbers X */
/* asm:Link_EndMoveAndDraw_ReturnToBank4  bank 7 $F229. Link_EndMoveAndDraw for callers in bank 4: returns
 * with bank 4 switched in. */
u8   Link_EndMoveAndDraw_ReturnToBank4(u8 caller_x /*X*/);  /* returns X */
/* asm:Link_EndMoveAndDraw  bank 7 $F231. Link_EndMoveAndAnimate with the animation frozen: Link is drawn in
 * his current walk frame. */
u8   Link_EndMoveAndDraw(u8 caller_x /*X*/);  /* returns X */
/* asm:Link_EndMoveAndAnimateBetweenRooms  bank 7 $F238. Link_EndMoveAndAnimate for the frames between rooms:
 * OW only; in a dungeon Link is not drawn. */
void Link_EndMoveAndAnimateBetweenRooms(void);  /* clobbers X */
/* asm:Link_EndMoveAndAnimate  bank 7 $F23C. Link's end-of-frame step: resets a finished grid step, lays the
 * ladder, checks warps, draws him. */
u8   Link_EndMoveAndAnimate(u8 caller_x /*X*/);  /* returns X */
/* asm:Link_EndMoveAndAnimate_Return  bank 7 $F36A. Shared RTS of Link_EndMoveAndAnimate; also used by the
 * sword shot code (SwordShot_UpdateOrMagicShot). */
void Link_EndMoveAndAnimate_Return(void);

#define Ladder_LinkOffsetsX (&MEM[0xF1FD])  /* asm:Ladder_LinkOffsetsX  bank 7 $F1FD; TABLE: X offset from Link to the ladder he lays down; index = 0 up, 1 down, 2 left, 3 right; pixels. */
#define Ladder_LinkOffsetsY (&MEM[0xF201])  /* asm:Ladder_LinkOffsetsY  bank 7 $F201; TABLE: Y offset from Link to the ladder he lays down; index = 0 up, 1 down, 2 left, 3 right; pixels. */
#define Link_ShieldHalfTiles (&MEM[0xF205])  /* asm:Link_ShieldHalfTiles  bank 7 $F205; TABLE: tiles of Link's sprite that get the magic shield; index = 0-3; value = sprite tile number. */
#define Link_MagicShieldHalfTiles (&MEM[0xF209])  /* asm:Link_MagicShieldHalfTiles  bank 7 $F209; TABLE: magic shield replacements for Link_ShieldHalfTiles; same index; value = sprite tile number. */
#define Ladder_RoomIdsOW (&MEM[0xF20D])  /* asm:Ladder_RoomIdsOW  bank 7 $F20D; TABLE: OW rooms in which Link can lay the ladder; index = 0-5 (searched); value = room id. */

/* ---- bank7/sword-shot-magic-shot ---- */
/* asm:SwordShot_UpdateOrMagicShot  bank 7 $F36F. Updates Link's sword shot or magic shot each frame: moves
 * it, stops it at the room bounds, draws it. */
void SwordShot_UpdateOrMagicShot(u8 shot_index /*X*/);  /* clobbers X */
/* asm:SwordShot_DrawOrMagicShot  bank 7 $F391. Draws a flying sword shot or magic shot, flashing through the
 * four sprite palettes. */
void SwordShot_DrawOrMagicShot(u8 shot_index /*X*/);  /* clobbers X */
/* asm:SwordShot_HandleBlocked  bank 7 $F3D4. Stops Link's shot: a sword shot starts spreading; a magic shot
 * vanishes (leaving a fire with the book). */
void SwordShot_HandleBlocked(u8 shot_index /*X*/);  /* clobbers X */
/* asm:SwordShot_DeactivateSlot0E  bank 7 $F411. Deactivates Link's shot in slot $0E; second entry of
 * SwordShot_HandleBlocked and the end of SwordShot_UpdateSpread. */
void SwordShot_DeactivateSlot0E(void);  /* clobbers X */
/* asm:SwordShot_Deactivate  bank 7 $F413. Deactivates the shot in slot X (state = 0). */
void SwordShot_Deactivate(u8 shot_index /*X*/);
/* asm:SwordShot_StartSpread  bank 7 $F416. Puts a stopped sword shot into the spreading state ($10 becomes
 * $11) with corner offset -2. */
void SwordShot_StartSpread(u8 shot_index /*X*/);
/* asm:SwordShot_UpdateSpread  bank 7 $F41D. Draws the four corners of a spreading sword shot, moves them 1
 * pixel outward, and ends the shot. */
void SwordShot_UpdateSpread(u8 shot_index /*X*/);  /* clobbers X */
/* asm:SwordShot_Return  bank 7 $F49F. Shared return (RTS) of SwordShot_UpdateSpread, Boomerang_UpdateOrFood
 * and Boomerang_UpdateOrArrow. */
void SwordShot_Return(void);

#define SwordShot_SpreadCornerAttrs (&MEM[0xF36B])  /* asm:SwordShot_SpreadCornerAttrs  bank 7 $F36B; TABLE: sprite attributes of the four corners of a spreading sword shot; index = corner loop index in */

/* ---- bank7/boomerang-arrow-food ---- */
/* asm:Boomerang_UpdateOrFood  bank 7 $F4A0. Updates object slot $0F each frame: the boomerang, or food lying
 * on the ground. */
void Boomerang_UpdateOrFood(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Boomerang_UpdateOrArrow  bank 7 $F519. Updates a flying arrow or boomerang, Link's or a monster's:
 * flight out, spark, boomerang return. */
u8   Boomerang_UpdateOrArrow(u8 obj_index /*X*/);  /* returns X */
/* asm:Arrow_Draw  bank 7 $F57B. Draws a flying arrow (Link's or a monster's) pointing in its direction. */
u8   Arrow_Draw(u8 arrow_index /*X*/);  /* returns X */
/* asm:Arrow_SetAttrAndDraw  bank 7 $F592. Second entry of Arrow_Draw: A = base sprite attribute, Y = reverse
 * direction index, [0C], [0F] set. */
u8   Arrow_SetAttrAndDraw(u8 base_attr /*A*/, u8 arrow_index /*X*/, u8 dir_index /*Y*/);  /* returns X */
/* asm:Boomerang_UpdateOrArrow_State2Spark  bank 7 $F5B6. Handles the spark state ($2x) of an arrow or
 * boomerang; passes other states to Boomerang_UpdateSlowAndReturn. */
u8   Boomerang_UpdateOrArrow_State2Spark(u8 major_state /*A*/, u8 obj_index /*X*/);  /* returns X */
/* asm:Boomerang_HandleBlockedOrArrow  bank 7 $F5E1. Moves a blocked arrow or boomerang to its next major
 * state (adds $10) and draws it. */
u8   Boomerang_HandleBlockedOrArrow(u8 obj_index /*X*/);  /* returns X */
/* asm:Boomerang_DrawOrArrowAndCollide  bank 7 $F5ED. Draws an arrow's spark, or draws a boomerang and (for a
 * monster's) tests it against Link. */
u8   Boomerang_DrawOrArrowAndCollide(u8 obj_index /*X*/);  /* returns X */

#define Boomerang_FrameCycle (&MEM[0xF4E5])  /* asm:Boomerang_FrameCycle  bank 7 $F4E5; TABLE: boomerang sprite frame; index = low nibble of the boomerang's state (0-7 = spin step, 8 = spark); */
#define Boomerang_SpriteAttrCycle (&MEM[0xF4EE])  /* asm:Boomerang_SpriteAttrCycle  bank 7 $F4EE; TABLE: boomerang base sprite attributes; index = low nibble of the boomerang's state (as above); */
#define Boomerang_ReturnQSpeedsY (&MEM[0xF4F7])  /* asm:Boomerang_ReturnQSpeedsY  bank 7 $F4F7; TABLE: vertical q-speed of a returning boomerang; index = speed index 0-8 from Dir_CalcAimSpeedIndex */
#define Boomerang_ReturnQSpeedsX (&MEM[0xF500])  /* asm:Boomerang_ReturnQSpeedsX  bank 7 $F500; TABLE: horizontal q-speed of a returning boomerang; index = the same speed index; value = q-speed. */
#define Anim_WeaponFramesByRDir (&MEM[0xF509])  /* asm:Anim_WeaponFramesByRDir  bank 7 $F509; TABLE: weapon sprite frame by direction; index = reverse direction index (0 up, 1 down, 2 left, */
#define Anim_WeaponBaseAttrsByRDir (&MEM[0xF50D])  /* asm:Anim_WeaponBaseAttrsByRDir  bank 7 $F50D; TABLE: weapon base sprite attributes by direction; index = reverse direction index (0 up, 1 down, */
#define Arrow_SpriteOffsetsXByRDir (&MEM[0xF511])  /* asm:Arrow_SpriteOffsetsXByRDir  bank 7 $F511; TABLE: arrow sprite X offset by direction; index = reverse direction index (0 up, 1 down, 2 left, */
#define Arrow_SpriteOffsetsYByRDir (&MEM[0xF515])  /* asm:Arrow_SpriteOffsetsYByRDir  bank 7 $F515; TABLE: arrow sprite Y offset by direction; index = reverse direction index; value = pixels added */

/* ---- bank7/boomerang-return-draw ---- */
/* asm:Boomerang_UpdateSlowAndReturn  bank 7 $F611. Boomerang states $3x (slow down) and $4x/$5x (return to
 * the thrower and be caught). */
u8   Boomerang_UpdateSlowAndReturn(u8 major_state /*A*/, u8 boomerang_index /*X*/);  /* returns X */
/* asm:Boomerang_AnimateAndCheckCollision  bank 7 $F6B8. Advances a boomerang's spin every 2 frames, then
 * draws it (a monster's also tests Link first). */
u8   Boomerang_AnimateAndCheckCollision(u8 boomerang_index /*X*/);  /* returns X */
/* asm:Boomerang_DrawAndCheckCollision  bank 7 $F6D3. Draws a boomerang; a monster's boomerang that touches
 * Link first turns into a spark (state $20). */
u8   Boomerang_DrawAndCheckCollision(u8 boomerang_index /*X*/);  /* returns X */
/* asm:Boomerang_DrawSpinFrame  bank 7 $F6E8. Picks the boomerang's frame and sprite attributes for its spin
 * step and draws it. */
u8   Boomerang_DrawSpinFrame(u8 boomerang_index /*X*/);  /* returns X */
/* asm:Arrow_OffsetAndDraw  bank 7 $F714. Draws an arrow, shifted so that the narrow sprite lines up with its
 * flight path. */
u8   Arrow_OffsetAndDraw(u8 arrow_index /*X*/, u8 dir_index /*Y*/);  /* returns X */
/* asm:Arrow_DrawArrowOrBoomerang  bank 7 $F720. Draws an arrow or boomerang (item slot in Y) at its position
 * plus [00], [01]; a spark in row 5. */
u8   Arrow_DrawArrowOrBoomerang(u8 obj_index /*X*/, u8 item_slot /*Y*/);  /* returns X */

/* ---- bank7/sword-and-rod ---- */
/* asm:Rod_UpdateRodOrArrow  bank 7 $F73E. Updates object slot $12: a rod (state $3x) goes to the sword
 * routine, an arrow to the arrow one. */
void Rod_UpdateRodOrArrow(u8 weapon_index /*X*/);  /* clobbers X */
/* asm:Sword_UpdateSwordOrRod  bank 7 $F769. Runs the swing of the sword (slot $0D) or rod (slot $12): states
 * 1 to 5, drawing, and the shot. */
void Sword_UpdateSwordOrRod(u8 weapon_index /*X*/);  /* clobbers X */
/* asm:SwordShot_SetUpWithState  bank 7 $F82A. Starts the shot in slot $0E: state from A, $10 pixels ahead of
 * Link, speed by kind of shot. */
void SwordShot_SetUpWithState(u8 state /*A*/, u8 shot_index /*X*/);
/* asm:Sword_UpdateSwordOrRod_Return  bank 7 $F854. Shared return of Sword_UpdateSwordOrRod,
 * SwordShot_SetUpWithState and SwordShot_Make. */
void Sword_UpdateSwordOrRod_Return(void);
/* asm:Obj_ResetState  bank 7 $F855. Sets ObjState,X to 0, which frees a weapon slot or puts a monster back
 * in its state 0. */
u8   Obj_ResetState(u8 obj_index /*X*/);
/* asm:SwordShot_Make  bank 7 $F85A. Makes a sword shot in slot $0E if the slot is empty and Link's health is
 * full. */
void SwordShot_Make(void);  /* clobbers X */

#define Sword_LinkToWeaponOffsetsX (&MEM[0xF749])  /* asm:Sword_LinkToWeaponOffsetsX  bank 7 $F749; TABLE: X offset from Link to the sword or rod; index = (state - 1) * 4 + reverse direction index */
#define Sword_LinkToWeaponOffsetsY (&MEM[0xF759])  /* asm:Sword_LinkToWeaponOffsetsY  bank 7 $F759; TABLE: Y offset from Link to the sword or rod; index = (state - 1) * 4 + reverse direction index */

/* ---- bank7/fire ---- */
/* asm:Fire_Update  bank 7 $F886. Updates one fire of Link's (candle or book): moves it, burns it out, lights
 * the room, hurts Link. */
void Fire_Update(u8 fire_index /*X*/);  /* clobbers X */
/* asm:Obj_GetWideMiddle  bank 7 $F90D. Stores the midpoint of a 16-pixel-wide object: X + 8, Y + 8. */
void Obj_GetWideMiddle(u8 obj_index /*X*/, u8 result_offset /*Y*/);
/* asm:Fire_Update_Return  bank 7 $F91D. Shared return of Fire_Update and Obj_GetWideMiddle. */
void Fire_Update_Return(void);

/* ---- bank7/bomb ---- */
/* asm:Bomb_UpdateBombOrFire  bank 7 $F92A. Updates one bomb-or-fire slot: nothing if empty, Bomb_Update for
 * state $1x, else Fire_Update. */
void Bomb_UpdateBombOrFire(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Bomb_Update  bank 7 $F937. Steps a bomb through fuse, blast and fade when its timer runs out, then
 * draws it. */
void Bomb_Update(u8 bomb_index /*X*/);  /* clobbers X */
/* asm:Bomb_Update_Return  bank 7 $F95F. Shared exit of the bomb routines above and below. */
void Bomb_Update_Return(void);
/* asm:Bomb_TryOpenWall  bank 7 $F960. On the frame a bomb's blast ends (state becomes $14), opens a bombable
 * dungeon wall near it. */
void Bomb_TryOpenWall(u8 step /*A*/, u8 bomb_index /*X*/);  /* clobbers X */
/* asm:Bomb_Draw  bank 7 $F9AE. Draws the bomb (state $12) or its dust clouds (states $13, $14) at the bomb's
 * position. */
void Bomb_Draw(u8 bomb_index /*X*/);  /* clobbers X */
/* asm:Bomb_DrawBombOrCloudAt  bank 7 $F9BF. Runs the blast's screen flash, then draws the bomb or one cloud
 * at ([00], [01]). */
u8   Bomb_DrawBombOrCloudAt(u8 bomb_index /*X*/);  /* returns X */
/* asm:Bomb_DrawBombOrCloudNoFlash  bank 7 $F9C2. Draws the bomb or one cloud at ([00], [01]) with frame
 * image = low nibble of the state - 2. */
u8   Bomb_DrawBombOrCloudNoFlash(u8 bomb_index /*X*/);  /* returns X */
/* asm:Anim_DrawCloud  bank 7 $F9C9. Writes the sprites of one frame image of the bomb item slot (0 bomb, 1-3
 * dust cloud). */
u8   Anim_DrawCloud(u8 frame_image /*A*/, u8 obj_index /*X*/);  /* returns X */
/* asm:Bomb_DrawOuterClouds  bank 7 $F9E5. Draws the three outer dust clouds of a blast, using a different
 * set of positions on odd frames. */
void Bomb_DrawOuterClouds(u8 bomb_index /*X*/);  /* clobbers X */

#define Bomb_StateTimes (&MEM[0xF91E])  /* asm:Bomb_StateTimes  bank 7 $F91E; TABLE: bomb timer loaded when a state begins; index = low nibble of the state being left - 1; */
#define Bomb_WallHotspotsX (&MEM[0xF922])  /* asm:Bomb_WallHotspotsX  bank 7 $F922; TABLE: X of the four bombable-wall hotspots, compared with the bomb's ObjX; index 0 up wall, */
#define Bomb_WallHotspotsY (&MEM[0xF926])  /* asm:Bomb_WallHotspotsY  bank 7 $F926; TABLE: Y of the four bombable-wall hotspots, compared with the bomb's ObjY; same index; pixels. */
#define Bomb_CloudOffsetsY1 (&MEM[0xF9D9])  /* asm:Bomb_CloudOffsetsY1  bank 7 $F9D9; TABLE: outer cloud Y offsets from the bomb, even frames; index = cloud 0-2; value = signed pixels */
#define Bomb_CloudOffsetsX1 (&MEM[0xF9DC])  /* asm:Bomb_CloudOffsetsX1  bank 7 $F9DC; TABLE: outer cloud X offsets from the bomb, even frames; index = cloud 0-2; value = signed pixels */
#define Bomb_CloudOffsetsY2 (&MEM[0xF9DF])  /* asm:Bomb_CloudOffsetsY2  bank 7 $F9DF; TABLE: outer cloud Y offsets, odd frames (reached as Bomb_CloudOffsetsY1 + 6); signed pixels */
#define Bomb_CloudOffsetsX2 (&MEM[0xF9E2])  /* asm:Bomb_CloudOffsetsX2  bank 7 $F9E2; TABLE: outer cloud X offsets, odd frames (reached as Bomb_CloudOffsetsX1 + 6); signed pixels */

/* ---- bank7/object-animation ---- */
/* asm:Obj_AnimateMetastate  bank 7 $FA0C. Draws an object's spawn cloud or death sparkle and advances
 * ObjMetastate when its timer is 0. */
u8   Obj_AnimateMetastate(u8 obj_index /*X*/);  /* returns X */
/* asm:Link_AnimateWalking  bank 7 $FA3C. Advances Link's walking animation when he is moving or busy, then
 * picks his walking frame. */
u8   Link_AnimateWalking(u8 link_index /*X*/);  /* returns Y */
/* asm:Anim_AnimateObjWalking  bank 7 $FA4F. Counts down an object's animation counter, flips its walking
 * frame every 6 frames, picks the frame. */
u8   Anim_AnimateObjWalking(u8 obj_index /*X*/);  /* returns Y */
/* asm:Anim_SetUpWalkingSprites  bank 7 $FA62. Picks the walking frame and flip for the object's facing
 * direction; entry that skips the counter. */
u8   Anim_SetUpWalkingSprites(u8 obj_index /*X*/);  /* returns Y */
/* asm:Anim_SetObjHFlipForSpriteDescriptor  bank 7 $FA72. Sets the horizontal flip [0F] from the object's
 * animation frame (0 or 1). */
void Anim_SetObjHFlipForSpriteDescriptor(u8 obj_index /*X*/);
/* asm:Anim_SetUpHorizontalWalkingSprites  bank 7 $FA78. Second half of Anim_SetUpWalkingSprites for an
 * object facing left or right. */
u8   Anim_SetUpHorizontalWalkingSprites(u8 obj_index /*X*/);  /* returns Y */
/* asm:Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor  bank 7 $FA89. Counts down an object's
 * animation counter with a caller-chosen period, then fetches its position. */
void Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(u8 period /*A*/, u8 obj_index /*X*/);
/* asm:Anim_FetchObjPosForSpriteDescriptor  bank 7 $FA93. Copies an object's position into the sprite
 * descriptor and clears the horizontal flip. */
u8   Anim_FetchObjPosForSpriteDescriptor(u8 obj_index /*X*/);
/* asm:Anim_RollOverCounter  bank 7 $FAA0. Reloads an object's animation counter and toggles its animation
 * frame between 0 and 1. */
void Anim_RollOverCounter(u8 obj_index /*X*/);
/* asm:Link_AdvanceItemUseState  bank 7 $FAAE. Steps Link's sword/item-use state: $10 -> $11 -> $31 -> idle,
 * $20 -> $21 -> $31 -> idle. */
void Link_AdvanceItemUseState(void);

/* ---- bank7/object-update-table ---- */
/* asm:Obj_Update  bank 7 $FB74. Runs one object slot for this frame: its init, its spawn cloud or death
 * sparkle, or its update. */
void Obj_Update(u8 object_type /*A*/, u8 obj_index /*X*/);  /* clobbers X */
/* asm:Obj_UpdateMetastate  bank 7 $FC88. Draws and times an object's spawn cloud or death sparkle; hands the
 * last step to the end routine. */
void Obj_UpdateMetastate(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Obj_DoNothing  bank 7 $FC94. Does nothing (RTS): the update or init routine of object types that have
 * none of their own. */
void Obj_DoNothing(void);
/* asm:Obj_EndMetastate  bank 7 $FC95. Ends a spawn cloud (object starts acting) or a death (kill counters,
 * slot becomes a dropped item). */
void Obj_EndMetastate(u8 obj_index /*X*/);

#define Obj_TypeAttributes (&MEM[0xFAEF])  /* asm:Obj_TypeAttributes  bank 7 $FAEF; TABLE: behaviour attribute bits per object type; index = object type $00-$5E; value = bits, copied */
#define Obj_TypeHpPairs (&MEM[0xFB4E])  /* asm:Obj_TypeHpPairs  bank 7 $FB4E; TABLE: starting HP, two object types per byte; index = object type / 2; value = HP nibble of the */
#define Obj_Update_JumpTable (&MEM[0xFBB4])  /* asm:Obj_Update_JumpTable  bank 7 $FBB4; TABLE: update routine per object type; index = object type $00-$69; value = routine address. */

/* ---- bank7/object-init-table ---- */
/* asm:Obj_Init  bank 7 $FCDA. Initializes the object in slot CurObjIndex: edge entry, start timer,
 * attributes, HP, type's init. */
void Obj_Init(void);  /* clobbers X */

#define Obj_Init_JumpTable (&MEM[0xFD82])  /* asm:Obj_Init_JumpTable  bank 7 $FD82; TABLE: init routine per object type; index = object type $00-$5E; value = routine address, entered */

/* ---- bank7/object-stubs-destroy-monster ---- */
/* asm:Whirlwind_Update  bank 7 $FE40. Whirlwind ($2E) update: switches to bank 1 and jumps to
 * Whirlwind_Update_Full. */
void Whirlwind_Update(u8 obj_index /*X*/);  /* clobbers X */
/* asm:RupeeStash_Init  bank 7 $FE48. Rupee stash ($35) init: switches to bank 1 and jumps to
 * RupeeStash_Init_Full. */
void RupeeStash_Init(u8 obj_index /*X*/);  /* clobbers X */
/* asm:RupeeStash_Update  bank 7 $FE50. Rupee stash ($35) update: switches to bank 1 and jumps to
 * RupeeStash_Update_Full. */
void RupeeStash_Update(u8 obj_index /*X*/);
/* asm:Trap_Init  bank 7 $FE58. Trap ($49, $4A) init: switches to bank 1 and jumps to Trap_Init_Full. */
void Trap_Init(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Trap_Update  bank 7 $FE60. Trap ($49, $4A) update: switches to bank 1 and jumps to Trap_Update_Full. */
void Trap_Update(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Person_InitUnderworld  bank 7 $FE68. Dungeon person ($4B-$50, $52) init: switches to bank 1 and jumps
 * to Person_InitUnderworld_Full. */
void Person_InitUnderworld(u8 obj_index /*X*/);
/* asm:Person_InitLifeOrMoney  bank 7 $FE70. Life-or-money man ($51) init: switches to bank 1, jumps to
 * Person_InitLifeOrMoney_Full. */
void Person_InitLifeOrMoney(u8 obj_index /*X*/);
/* asm:Grumble_Init  bank 7 $FE78. Grumble Goriya ($36) init: switches to bank 1 and jumps to
 * Grumble_Init_Full. */
void Grumble_Init(u8 obj_index /*X*/);
/* asm:Person_UpdateUnderworld  bank 7 $FE80. Dungeon person update: switches to bank 1 and jumps to
 * Person_UpdateUnderworld_Full. */
void Person_UpdateUnderworld(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Person_UpdateLifeOrMoney  bank 7 $FE88. Life-or-money man update: switches to bank 1, jumps to
 * Person_UpdateLifeOrMoney_Full. */
void Person_UpdateLifeOrMoney(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Grumble_Update  bank 7 $FE90. Grumble Goriya update: switches to bank 1 and jumps to
 * Grumble_Update_Full. */
void Grumble_Update(u8 obj_index /*X*/);  /* clobbers X */
/* asm:Obj_DecInvincibilityTimer  bank 7 $FE98. Counts an object's invincibility timer down by 1 on every
 * second frame. */
void Obj_DecInvincibilityTimer(u8 obj_index /*X*/);
/* asm:DeadDummy_StartDeathSparkle  bank 7 $FEA6. Starts an object's death: requests the death sound and sets
 * the first dying metastate ($10). */
void DeadDummy_StartDeathSparkle(u8 obj_index /*X*/);
/* asm:Obj_DestroyMonster  bank 7 $FEB1. Frees an object slot: type 0, then the common per-slot reset
 * (Obj_ResetSlotFields). */
void Obj_DestroyMonster(u8 obj_index /*X*/);
/* asm:Obj_SetTypeAndClear  bank 7 $FEB3. Second entry: puts object type A in slot X and resets the slot, so
 * a new object starts there. */
void Obj_SetTypeAndClear(u8 obj_type /*A*/, u8 obj_index /*X*/);
/* asm:Obj_FindEmptyMonsterSlot  bank 7 $FEBB. Finds the highest free object slot among $0B down to $01. */
bool Obj_FindEmptyMonsterSlot(u8 *type_seen /*A*/, u8 *free_slot /*Y*/);  /* returns !Z */

/* ---- bank7/flute-secret-pond ---- */
/* asm:Obj_InitTileObjOrItem  bank 7 $FECA. Init of object types $5F-$69 (ladder, dropped item, tile
 * objects): attribute $81, no spawn cloud. */
void Obj_InitTileObjOrItem(u8 obj_index /*X*/);
/* asm:FluteSecret_Init  bank 7 $FED1. Init of the flute secret object ($5E): starts the pond colour cycle at
 * 1. */
void FluteSecret_Init(u8 obj_index /*X*/);
/* asm:Obj_ResetMetastateAndTimer  bank 7 $FED6. Init tail: clears the object's timer and metastate (no spawn
 * cloud). Also the init routine of */
void Obj_ResetMetastateAndTimer(u8 obj_index /*X*/);
/* asm:Obj_ResetMetastate  bank 7 $FEDA. Init tail: sets ObjMetastate,X = 0, the normal state in which the
 * object's own update routine */
u8   Obj_ResetMetastate(u8 obj_index /*X*/);
/* asm:FluteSecret_Update  bank 7 $FEF4. Update of the flute secret object ($5E): steps the pond cycle every
 * 8 frames, then makes stairs. */
void FluteSecret_Update(u8 obj_index /*X*/);  /* clobbers X */
/* asm:FluteSecret_CuePondPaletteRow  bank 7 $FF0A. Cues the water palette with the colour of cycle step Y;
 * step $0A also makes the water walkable. */
void FluteSecret_CuePondPaletteRow(u8 cycle_step /*Y*/);
/* asm:FluteSecret_Return  bank 7 $FF28. Shared exit of FluteSecret_Update, FluteSecret_CuePondPaletteRow and
 * FluteSecret_ReversePondCycle. */
void FluteSecret_Return(void);
/* asm:FluteSecret_RevealPondStairs  bank 7 $FF29. Moves the flute secret object to X = $60, Y = $90 and
 * turns it into the revealed stairs. */
void FluteSecret_RevealPondStairs(u8 obj_index /*X*/);  /* clobbers X */
/* asm:FluteSecret_ReversePondCycle  bank 7 $FF34. Runs the pond colour cycle one step backwards; called each
 * frame while leaving the room. */
void FluteSecret_ReversePondCycle(void);

#define FluteSecret_WaterPaletteTransferBuf (&MEM[0xFEE0])  /* asm:FluteSecret_WaterPaletteTransferBuf  bank 7 $FEE0; DATA: PPU transfer record for background palette 3 (the water palette): address $3F0C, count 4, */
#define FluteSecret_PondCycleColors (&MEM[0xFEE8])  /* asm:FluteSecret_PondCycleColors  bank 7 $FEE8; TABLE: colour 3 of the water palette during the pond cycle; index = cycle step 0-$0B; value = NES */

/* ---- bank7/reset-mmc1-vectors ---- */
/* asm:Reset_Handler  bank 7 $FF50. Reset handler: puts the CPU, PPU and mapper in a known state and jumps to
 * Reset_RunGame. */
void Reset_Handler(void);  /* clobbers X */
/* asm:Mmc1_SetControl  bank 7 $FF98. Writes the low 5 bits of A to the MMC1 control register ($8000), lowest
 * bit first. */
void Mmc1_SetControl(u8 control_value /*A*/);
/* asm:Mmc1_SwitchBank  bank 7 $FFAC. Selects the PRG bank at $8000-$BFFF: writes the low 5 bits of A to
 * $E000, lowest bit first. */
void Mmc1_SwitchBank(u8 a_in /*A*/);

#define Isr_Vectors (&MEM[0xFFFA])  /* asm:Isr_Vectors  bank 7 $FFFA; TABLE: the CPU vectors at $FFFA; index = NMI, reset, IRQ/BRK; value = handler address. The IRQ */

#endif

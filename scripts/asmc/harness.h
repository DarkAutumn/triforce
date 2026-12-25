/* The harness's side of the generated files (stubs.c, targets.c; scripts/asmc/prove.py writes them). */
#ifndef ASMC_HARNESS_H
#define ASMC_HARNESS_H

#include "zelda.h"
#include <stdint.h>

typedef uint32_t u32;

/* Registers and flags, as indexes of the arrays below. */
enum { R_A, R_X, R_Y, F_C, F_Z, F_N, F_V, R_COUNT };

/* What a translated routine handed back, to compare with the game's registers after its RTS: has[r] set for
 * each register or flag its prototype declares as an output (a flag as its raw value). */
typedef struct {
    int has[R_COUNT];
    u8 value[R_COUNT];
    int x_clobbered;
} Outcome;

/* A call site of a routine whose `only` inputs (a bit per register, 1 << R_A ...) are inputs only because a path
 * hands them back unchanged: they count at a call whose caller reads them after it, the sites listed with those
 * bits in `live` (ret = the return address the JSR pushed, the JSR's address + 2; bank 255 = fixed or RAM code;
 * bank 254 = every call). Elsewhere the C's value does not matter and is not compared. */
typedef struct { u16 ret; u8 bank, live; } Site;

/* A call of a routine the C does not translate: checks it against the game's next call and puts the game's
 * effect in place. in[r] = the argument register or flag (-1: not an argument); x_out = the prototype hands
 * X back (otherwise X must come back unchanged); only, sites, nsites: as Site says; out = A X Y P after. */
void ext_call(const char *name, u16 pc, int bank, const int in[R_COUNT], int x_out, int only, const Site *sites,
              int nsites, u8 out[4]);

const char *target_name(int target);
/* Runs a target with the entry registers (in = A X Y P). Without an X output, X must come back unchanged
 * unless the prototype says "clobbers X" (x_clobbered). */
void run_target(int target, const u8 in[4], Outcome *o);
/* [first, last] of the runs of bank 1's code in RAM, and the PRG offset minus an address there (targets.c). */
extern const u16 ram_code[][2];
extern const int ram_code_count;
extern const int ram_code_rom;
/* The length of a 6502 instruction by its opcode (prove.py's oplen; targets.c). */
extern const u8 op_len[256];
/* Whether a case's entry (MEM and the registers in = A X Y P) is inside the routine's declared domain (its
 * preconditions; accepted.tsv rows of kind `domain`). A swept or forced case outside it is skipped; a played
 * one fails (the domain is wrong). */
int in_domain(int target, const u8 in[4]);
/* Around a call of a translated routine (prove.py's wraps.c, linked with --wrap): bank_enter gives MEM a
 * switchable-bank routine's bank at $8000-$BFFF for the call, as the asm's `LDA #n / JSR Mmc1_SwitchBank` before it
 * does (the C leaves bank switches out), so the routine reads its own tables; the game having another bank there
 * (mapped, or left by the pending absorbed switches) puts a swept or forced case outside and fails a played one.
 * bank_leave maps the bank the routine leaves selected (its last `JMP Mmc1_SwitchBank`), or the caller's back. */
int bank_enter(const char *name, int bank);
void bank_leave(int bank);
/* At a translated callee's entry (wraps.c): `ok` = its domain (accepted.tsv rows) holds. Outside it, a swept or
 * forced case is counted outside ("enters NAME outside its domain"); a played one fails. */
void callee_domain(const char *name, int ok);

#endif

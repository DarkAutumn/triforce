/* The harness's side of the generated files (stubs.c, targets.c; scripts/asmc/prove.py writes them). */
#ifndef ASMC_HARNESS_H
#define ASMC_HARNESS_H

#include "zelda.h"
#include <stdint.h>

typedef uint32_t u32;

/* What a translated routine handed back, to compare with the game's registers after its RTS. */
typedef struct {
    int has_a;
    u8 a;
    int has_flag;          /* flag 'C' (carry) or 'Z' (zero), inverted for "returns !Z" */
    char flag;
    int flag_inverted;
    int flag_value;
    int has_y;
    u8 y;
} Outcome;

/* A call of a routine the C does not translate: checks it against the game's next call and puts the
 * game's effect in place. a, x, y = the argument registers (-1: not an argument); out = A X Y P SP after. */
void ext_call(const char *name, u16 pc, int bank, int a, int x, int y, u8 out[5]);

const char *target_name(int target);
void run_target(int target, u8 a, u8 x, u8 y, Outcome *o);

#endif

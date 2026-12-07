/* The proof harness of zelda-asm/c: runs the pseudo-C on recorded calls of the real routines.
 *
 *   harness CASES   (CASES from `tf asmc-record`; built and run by scripts/asmc/prove.py)
 *
 * For each case: RAM = the game's RAM at the routine's entry; the C function of the target runs with the
 * entry registers. Each call the C makes to a routine it does not translate (a stub, stubs.c) must be the
 * game's next call: same address, same argument registers, and the C's RAM equal to the game's at that
 * moment; the routine's recorded effect (RAM diff, result registers) is then put in place. hw_read and
 * hw_write must be the game's next hardware accesses (a read returns the recorded value). At the end the
 * RAM must equal the game's RAM after the RTS, and the result (A, carry, Y ...) the game's registers.
 * RAM written by absorbed helpers (Util_TableJump's [00]-[03]) is applied to both sides, and the stack
 * bytes below the entry stack pointer are not compared.
 *
 * One line per case: `case N TARGET STATE FRAME ok PATH` or `... FAIL PATH message`, where PATH is a hash
 * of the external calls and hardware accesses made (how many different paths a target took).
 */
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "harness.h"

u8 RAM[0x8000];
static u8 emu[0x8000];

typedef struct { u8 a, x, y, p, sp; } Regs;
enum { EV_ENTER = 1, EV_LEAVE, EV_HWW, EV_HWR, EV_ABSORB, EV_END };
typedef struct {
    u8 kind, bank, val, min_sp;
    u16 pc, addr;
    Regs r;
    u32 ninstr, ndiff;
    const u8 *diff;
} Event;

static Event *ev;
static int nev, cur, cap;
static u8 stack_lo;           /* compare $0100-$01xx only below this */
static jmp_buf fail_jump;
static char fail_msg[512];
static unsigned long long path;

static void fail(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(fail_msg, sizeof fail_msg, fmt, ap);
    va_end(ap);
    longjmp(fail_jump, 1);
}

static void mix(unsigned v) { path = (path ^ v) * 1099511628211ULL; }

static void apply(u8 *mem, const Event *e)
{
    for (u32 i = 0; i < e->ndiff; i++) {
        const u8 *d = e->diff + 3 * i;
        mem[d[0] | d[1] << 8] = d[2];
    }
}

static void compare(const char *when)
{
    for (int a = 0; a < 0x8000; a++) {
        if (a >= 0x0800 && a < 0x6000) { a = 0x5FFF; continue; }
        if (a >= 0x0100 + stack_lo && a < 0x0200) continue;
        if (RAM[a] != emu[a])
            fail("%s: RAM $%04X is $%02X in C, $%02X in the game", when, a, RAM[a], emu[a]);
    }
}

static const char *describe(const Event *e)
{
    static char s[96];
    switch (e->kind) {
    case EV_ENTER: snprintf(s, sizeof s, "calls $%04X/%d", e->pc, e->bank); break;
    case EV_HWW: snprintf(s, sizeof s, "writes $%02X to $%04X", e->val, e->addr); break;
    case EV_HWR: snprintf(s, sizeof s, "reads $%04X", e->addr); break;
    case EV_END: snprintf(s, sizeof s, "returns"); break;
    default: snprintf(s, sizeof s, "event %d", e->kind);
    }
    return s;
}

/* Absorbed RAM writes, and externals of one instruction (a branch to a shared RTS), need nothing of the C. */
static void skip_quiet(void)
{
    for (;;) {
        Event *e = &ev[cur];
        if (e->kind == EV_ABSORB) {
            apply(emu, e);
            apply(RAM, e);
            cur++;
        } else if (e->kind == EV_ENTER && ev[cur + 1].kind == EV_LEAVE && ev[cur + 1].ninstr == 1) {
            apply(emu, e);
            apply(emu, &ev[cur + 1]);
            apply(RAM, &ev[cur + 1]);
            cur += 2;
        } else {
            return;
        }
    }
}

void ext_call(const char *name, u16 pc, int bank, int a, int x, int y, u8 out[5])
{
    skip_quiet();
    Event *e = &ev[cur];
    if (e->kind != EV_ENTER || e->pc != pc || (pc >= 0x8000 && pc < 0xC000 && e->bank != bank))
        fail("C calls %s ($%04X/%d), the game %s", name, pc, bank, describe(e));
    apply(emu, e);
    char when[128];
    snprintf(when, sizeof when, "at the call of %s", name);
    compare(when);
    if (a >= 0 && a != e->r.a) fail("%s: A = $%02X in C, $%02X in the game", name, a, e->r.a);
    if (x >= 0 && x != e->r.x) fail("%s: X = $%02X in C, $%02X in the game", name, x, e->r.x);
    if (y >= 0 && y != e->r.y) fail("%s: Y = $%02X in C, $%02X in the game", name, y, e->r.y);
    Event *l = &ev[cur + 1];
    apply(emu, l);
    apply(RAM, l);
    out[0] = l->r.a; out[1] = l->r.x; out[2] = l->r.y; out[3] = l->r.p; out[4] = l->r.sp;
    mix(pc);
    cur += 2;
}

void hw_write(u16 reg, u8 value)
{
    skip_quiet();
    Event *e = &ev[cur];
    if (e->kind != EV_HWW || e->addr != reg || e->val != value)
        fail("C writes $%02X to $%04X, the game %s", value, reg, describe(e));
    mix(0x10000u | reg << 8 | value);
    cur++;
}

u8 hw_read(u16 reg)
{
    skip_quiet();
    Event *e = &ev[cur];
    if (e->kind != EV_HWR || e->addr != reg)
        fail("C reads $%04X, the game %s", reg, describe(e));
    mix(0x20000u | reg);
    cur++;
    return e->val;
}

/* ---- the case file ---- */

static const u8 *buf, *end_of_buf;

static u8 rd8(const u8 **p) { return *(*p)++; }
static u16 rd16(const u8 **p) { u16 v = (*p)[0] | (*p)[1] << 8; *p += 2; return v; }
static u32 rd32(const u8 **p) { u32 v = (*p)[0] | (*p)[1] << 8 | (*p)[2] << 16 | (u32)(*p)[3] << 24; *p += 4; return v; }
static void rdregs(const u8 **p, Regs *r, int sp) { r->a = rd8(p); r->x = rd8(p); r->y = rd8(p); r->p = rd8(p); if (sp) r->sp = rd8(p); }
static void rddiff(const u8 **p, Event *e) { e->ndiff = rd32(p); e->diff = *p; *p += 3 * e->ndiff; }

int main(int argc, char **argv)
{
    if (argc != 2) { fprintf(stderr, "usage: harness CASES\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    u8 *data = malloc(size + 1);
    if (fread(data, 1, size, f) != (size_t)size) { perror("read"); return 2; }
    fclose(f);
    buf = data;
    end_of_buf = data + size;

    for (int n = 0; buf < end_of_buf; n++) {
        const u8 *p = buf;
        if (rd8(&p) != 0xCA) { fprintf(stderr, "bad case %d\n", n); return 2; }
        int target = rd16(&p), state = rd16(&p);
        u32 frame = rd32(&p);
        rd8(&p);                                   /* bank */
        Regs in;
        rdregs(&p, &in, 1);
        memset(RAM, 0, sizeof RAM);
        memcpy(RAM, p, 0x800);
        memcpy(RAM + 0x6000, p + 0x800, 0x2000);
        p += 0x2800;
        memcpy(emu, RAM, sizeof RAM);
        nev = 0;
        for (;;) {
            if (nev == cap) { cap = cap ? 2 * cap : 256; ev = realloc(ev, cap * sizeof *ev); }
            Event *e = &ev[nev++];
            memset(e, 0, sizeof *e);
            e->kind = rd8(&p);
            switch (e->kind) {
            case EV_ENTER: e->pc = rd16(&p); e->bank = rd8(&p); rdregs(&p, &e->r, 1); rddiff(&p, e); break;
            case EV_LEAVE: rdregs(&p, &e->r, 1); e->ninstr = rd32(&p); rddiff(&p, e); break;
            case EV_HWW: case EV_HWR: e->addr = rd16(&p); e->val = rd8(&p); break;
            case EV_ABSORB: rddiff(&p, e); break;
            case EV_END: rdregs(&p, &e->r, 0); e->min_sp = rd8(&p); rddiff(&p, e); break;
            default: fprintf(stderr, "bad event %d in case %d\n", e->kind, n); return 2;
            }
            if (e->kind == EV_END) break;
        }
        buf = p;
        stack_lo = ev[nev - 1].min_sp + 1;
        cur = 0;
        path = 1469598103934665603ULL;
        const char *name = target_name(target);
        if (setjmp(fail_jump) == 0) {
            Outcome o;
            memset(&o, 0, sizeof o);
            run_target(target, in.a, in.x, in.y, &o);
            skip_quiet();
            Event *e = &ev[cur];
            if (e->kind != EV_END)
                fail("C returns, the game %s", describe(e));
            apply(emu, e);
            compare("after the return");
            if (o.has_a && o.a != e->r.a) fail("result A = $%02X in C, $%02X in the game", o.a, e->r.a);
            if (o.has_flag) {
                int bit = o.flag == 'C' ? (e->r.p & 1) : ((e->r.p >> 1) & 1);
                if (o.flag_inverted) bit = !bit;
                if (!!o.flag_value != bit) fail("result flag %c = %d in C, %d in the game", o.flag, !!o.flag_value, bit);
            }
            if (o.has_y && o.y != e->r.y) fail("result Y = $%02X in C, $%02X in the game", o.y, e->r.y);
            printf("case %d %s %d %u ok %016llx\n", n, name, state, frame, path);
        } else {
            printf("case %d %s %d %u FAIL %016llx %s\n", n, name, state, frame, path, fail_msg);
        }
    }
    return 0;
}

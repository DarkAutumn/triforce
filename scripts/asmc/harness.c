/* The proof harness of zelda-asm/c: runs the pseudo-C on recorded calls of the real routines.
 *
 *   harness CASES PRG [--first-fail]   (CASES from `tf asmc-record`, PRG the 128 KiB program image; built and
 *                                       run by scripts/asmc/prove.py)
 *
 * MEM is the machine as the code sees it: RAM, cartridge RAM, and the ROM banked as the game had it (the
 * recorded bank at the entry, after each untranslated call and each absorbed bank switch). For each case:
 * MEM's RAM = the game's RAM at the routine's entry; the C function of the target runs with the entry
 * registers and flags. Each call the C makes to a routine it does not translate (a stub, stubs.c) must be
 * the game's next call: same address, same argument registers and flags, the C's RAM equal to the game's at
 * that moment; the routine's recorded effect (RAM diff, result registers) is then put in place, and X must
 * have come back unchanged unless the prototype hands X back. hw_read and hw_write must be the game's next
 * hardware accesses (a read returns the recorded value). At the end the RAM must equal the game's RAM after
 * the RTS, every output the prototype declares must equal the game's register or flag, and X must be the
 * entry X unless declared. RAM written by absorbed helpers (Util_TableJump's [00]-[03]) is applied to both
 * sides; the stack bytes below the entry stack pointer are not compared.
 *
 * One line per case: `case N TARGET TIER STATE FRAME ok PATH` or `... FAIL PATH message`, PATH a hash of the
 * external calls and hardware accesses made, or `... skip 0 outside the domain[: why]` for a swept or forced
 * case whose inputs no game reaches (the domain, or a call made with another bank mapped than its routine's).
 * With --first-fail, stops at the first failing case. With --agreed FILE (one byte per case, 1 for a case the
 * clean C agreed on; prove.py's mutants), runs only those cases, and one the C takes outside the domain (a callee
 * entered outside its domain or bank, a return into another bank) fails: its entry is the clean run's.
 */
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "harness.h"

u8 MEM[0x10000];
static u8 emu[0x10000];
static u8 *prg;

typedef struct { u8 a, x, y, p, sp; } Regs;
enum { EV_ENTER = 1, EV_LEAVE, EV_HWW, EV_HWR, EV_ABSORB, EV_END, EV_COVER };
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
static int case_tier;         /* 0 played, 1 swept, 2 forced */
static int case_outside;      /* the failure shows the case's inputs are outside the domain */
static u8 case_sp;            /* the stack pointer at the routine's entry */
static const char *const reg_names[R_COUNT] = {"A", "X", "Y", "C", "Z", "N", "V"};

static void fail(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(fail_msg, sizeof fail_msg, fmt, ap);
    va_end(ap);
    longjmp(fail_jump, 1);
}

static void mix(unsigned v) { path = (path ^ v) * 1099511628211ULL; }

static int mem_bank;          /* the bank MEM has at $8000-$BFFF */

static void map_mem(int bank)
{
    mem_bank = bank & 7;
    memcpy(MEM + 0x8000, prg + mem_bank * 0x4000, 0x4000);
}

static u8 mirrors[0x1800];    /* $0800-$1FFF as last laid out (the case start sets it) */

/* RAM's mirrors at $0800-$1FFF as the console has them after the C's own stores: a store there lands on
 * $0000-$07FF (save-ram-clear-ram.c's mutant ClearLastPage $07 -> $08 cleared $0800-$08FE, which is $0000-$00FE),
 * and a store to $0000-$07FF shows in them (Transfer_WriteRecord wrote records on past $07FF and read there the
 * pointer it had just moved). Run in every harness function the C calls: a read through a mirror is stale only
 * in the statement that stored the byte. */
static void sync_mirrors(void)
{
    for (int m = 0x0800; m < 0x2000; m++)
        if (MEM[m] != mirrors[m - 0x0800])
            MEM[m & 0x07FF] = MEM[m];
    for (int m = 0x0800; m < 0x2000; m += 0x0800)
        memcpy(MEM + m, MEM, 0x0800);
    memcpy(mirrors, MEM + 0x0800, sizeof mirrors);
}

/* After the game's own changes (case start, an untranslated call, an absorbed stretch): the ROM bank it left
 * at $8000-$BFFF, and RAM's mirrors (code that walks past $07FF, as a transfer through a bad pointer does, reads
 * the mirror). */
static void map_bank(int bank)
{
    map_mem(bank);
    memcpy(emu + 0x8000, prg + (bank & 7) * 0x4000, 0x4000);
    sync_mirrors();
}

/* A translated routine of a switchable bank runs with its bank in MEM (the asm switches to it before the call,
 * a switch the C leaves out); after it, the bank it leaves selected, or the caller's (harness.h). The game has
 * that bank at the call when it is mapped or one of the absorbed switches still pending selects it (`LDA #n / JSR
 * Mmc1_SwitchBank` just before it; a switch back after it may be pending too). Otherwise the game runs another
 * bank's bytes at the routine's address (a swept ObjType making Damage_HandleWeaponHit, bank-1 RAM code, call
 * Gohma_HandleWeaponCollision with another bank than 4 mapped): outside the domain for a swept or forced case, a
 * failure for a played one. */
int bank_enter(const char *name, int bank)
{
    sync_mirrors();
    int there = mem_bank == (bank & 7);
    for (int i = cur; ev[i].kind == EV_ABSORB; i++)
        there |= (ev[i].bank & 7) == (bank & 7);
    if (!there) {
        case_outside = case_tier != 0;
        fail("enters %s (bank %d) with bank %d mapped", name, bank, mem_bank);
    }
    int saved = mem_bank;
    if (bank != mem_bank)
        map_mem(bank);
    return saved;
}

void bank_leave(int bank)
{
    sync_mirrors();
    if (bank != mem_bank)
        map_mem(bank);
}

/* At a translated callee's entry (wraps.c): whether its domain holds. A swept or forced case that enters it
 * outside is outside its own domain too; a played one fails (the callee's domain, or the C, is wrong). */
void callee_domain(const char *name, int ok)
{
    sync_mirrors();
    if (ok)
        return;
    case_outside = case_tier != 0;
    fail("enters %s outside its domain", name);
}

static void apply(u8 *mem, const Event *e)
{
    for (u32 i = 0; i < e->ndiff; i++) {
        const u8 *d = e->diff + 3 * i;
        mem[d[0] | d[1] << 8] = d[2];
    }
}

/* Bank 1's code in RAM (ram_code, prove.py): the game runs those bytes and the C never reads them, so an entry
 * that changes one (a sweep of a byte a routine reads as a table entry $FF past its start: Arrow_Draw's frame
 * table onto Anim_WriteMirroredSpritePair's STA $03 operand) may run other code than the asm. Outside the domain
 * for a swept or forced case. A played case fails only when it ran a changed byte: the game itself writes its
 * save file B ($6880-$6DA1) over the code from $6C90 on and copies the code again at the next level load, and
 * the calls it makes in between run none of it. `cover` is the case's COVER record (the instructions of
 * translated code it ran, each `bank, address`; code inside an untranslated call is not listed, and its effect
 * is the recording's); a changed byte that is the opcode or an operand of a listed instruction fails the case,
 * and so does any changed byte when the case has no COVER record. */
static void check_ram_code(const Event *entry, const u8 *cover)
{
    static u8 is_code[0x2000], changed[0x2000];
    static int built;
    if (!built) {
        for (int r = 0; r < ram_code_count; r++)
            memset(is_code + ram_code[r][0] - 0x6000, 1, ram_code[r][1] - ram_code[r][0] + 1);
        built = 1;
    }
    int any = 0;
    for (u32 i = 0; i < entry->ndiff; i++) {
        const u8 *d = entry->diff + 3 * i;
        u16 addr = d[0] | d[1] << 8;
        if (addr >= 0x6000 && addr < 0x8000 && is_code[addr - 0x6000] && d[2] != prg[addr + ram_code_rom]) {
            if (case_tier != 0 || !cover) {
                case_outside = case_tier != 0;
                fail("$%04X, bank 1's code in RAM, is $%02X, not the ROM's $%02X%s", addr, d[2],
                     prg[addr + ram_code_rom], case_tier != 0 ? "" : " (the case does not say what it ran)");
            }
            if (!any)
                memset(changed, 0, sizeof changed);
            changed[addr - 0x6000] = 1;
            any = 1;
        }
    }
    if (!any)
        return;
    u16 npc = cover[0] | cover[1] << 8;
    for (const u8 *c = cover + 2; npc--; c += 3) {
        u16 pc = c[1] | c[2] << 8;
        if (pc < 0x6000 || pc >= 0x8000)
            continue;
        /* The opcode as the game had it at the entry; changed, it fails here whatever its length. */
        for (u16 a = pc; a < pc + op_len[MEM[pc]] && a < 0x8000; a++)
            if (changed[a - 0x6000])
                fail("$%04X, bank 1's code in RAM, is $%02X, not the ROM's $%02X, and the call runs it (the "
                     "instruction at $%04X)", a, MEM[a], prg[a + ram_code_rom], pc);
    }
}

static void compare(const char *when)
{
    sync_mirrors();
    for (int a = 0; a < 0x8000; a++) {
        if (a >= 0x0800 && a < 0x6000) { a = 0x5FFF; continue; }
        if (a >= 0x0100 + stack_lo && a < 0x0200) continue;
        if (MEM[a] != emu[a])
            fail("%s: RAM $%04X is $%02X in C, $%02X in the game", when, a, MEM[a], emu[a]);
    }
}

static int reg_of(const Regs *r, int i)
{
    switch (i) {
    case R_A: return r->a;
    case R_X: return r->x;
    case R_Y: return r->y;
    case F_C: return r->p & 1;
    case F_Z: return (r->p >> 1) & 1;
    case F_N: return (r->p >> 7) & 1;
    default: return (r->p >> 6) & 1;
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

/* Whether event `e`'s diff lists address `a`. */
static int lists(const Event *e, u16 a)
{
    for (u32 i = 0; i < e->ndiff; i++)
        if ((e->diff[3 * i] | e->diff[3 * i + 1] << 8) == a)
            return 1;
    return 0;
}

/* An absorbed stretch (an interrupt, a table jump, a bank switch) is applied when the C reaches the next event,
 * after the C's code that ran after it in the game. A byte translated code wrote after the stretch is listed in
 * the next diff (the recorder counts the stretch's writes as logged), and the C's own value for it stands: the
 * stretch's value goes to the game's side only. Every other byte it wrote goes to both. */
static void absorb(const Event *e)
{
    const Event *next = e;
    while (next->kind != EV_ENTER && next->kind != EV_END)
        next++;
    for (u32 i = 0; i < e->ndiff; i++) {
        const u8 *d = e->diff + 3 * i;
        u16 a = (u16)(d[0] | d[1] << 8);
        emu[a] = d[2];
        if (!lists(next, a))
            MEM[a] = d[2];
    }
}

/* Absorbed stretches, and externals of one instruction that write nothing (a branch to a shared RTS), need
 * nothing of the C. */
static void skip_quiet(void)
{
    for (;;) {
        Event *e = &ev[cur];
        if (e->kind == EV_ABSORB) {
            absorb(e);
            map_bank(e->bank);
            cur++;
        } else if (e->kind == EV_ENTER && ev[cur + 1].kind == EV_LEAVE && ev[cur + 1].ninstr == 1
                   && ev[cur + 1].ndiff == 0) {
            apply(emu, e);
            cur += 2;
        } else {
            return;
        }
    }
}

void ext_call(const char *name, u16 pc, int bank, const int in[R_COUNT], int x_out, int only, const Site *sites,
              int nsites, u8 out[4])
{
    skip_quiet();
    Event *e = &ev[cur];
    /* The routine the asm names is in bank `bank`; the game reaching its address with another bank mapped runs
     * that bank's bytes, which the asm never meant: a swept or forced entry no game reaches (a metastate swept
     * onto a call made with another bank in place). A played call doing so is a real failure. */
    if (e->kind == EV_ENTER && e->pc == pc && pc >= 0x8000 && pc < 0xC000 && e->bank != bank && case_tier != 0)
        case_outside = 1;
    if (e->kind != EV_ENTER || e->pc != pc || (pc >= 0x8000 && pc < 0xC000 && e->bank != bank))
        fail("C calls %s ($%04X/%d), the game %s", name, pc, bank, describe(e));
    apply(emu, e);
    char when[128];
    snprintf(when, sizeof when, "at the call of %s", name);
    compare(when);
    /* A pass-through-only input counts where the caller reads the register after the call (Site). */
    int skip = 0;
    if (only) {
        u16 ret = emu[0x100 + (u8)(e->r.sp + 1)] | emu[0x100 + (u8)(e->r.sp + 2)] << 8;
        int live = 0;
        for (int i = 0; i < nsites; i++)
            if (sites[i].bank == 254 || (sites[i].ret == ret && (sites[i].bank == 255 || sites[i].bank == e->bank)))
                live |= sites[i].live;
        skip = only & ~live;
    }
    for (int r = 0; r < R_COUNT; r++)
        if (in[r] >= 0 && !(skip >> r & 1) && in[r] != reg_of(&e->r, r))
            fail("%s: %s = $%02X in C, $%02X in the game", name, reg_names[r], in[r], reg_of(&e->r, r));
    Event *l = &ev[cur + 1];
    /* A call from the routine's own code (below its entry stack pointer; a tail jump returns to its caller, at
     * its level) returning into $8000-$BFFF with another bank mapped than at the call: the game goes on in that
     * bank's bytes, not the caller's code (a swept ReturnToBank4 of $FF that the caller's INC makes 0, so
     * Tile_ChangeTileObjTiles leaves bank 5 in place). Outside the domain for a swept or forced call, a failure
     * for a played one. */
    u16 back = (u16)((emu[0x100 + (u8)(e->r.sp + 1)] | emu[0x100 + (u8)(e->r.sp + 2)] << 8) + 1);
    if (e->r.sp < case_sp && back >= 0x8000 && back < 0xC000 && l->bank != e->bank) {
        case_outside = case_tier != 0;
        fail("%s returns to $%04X with bank %d mapped, the caller's code being in bank %d", name, back, l->bank,
             e->bank);
    }
    if (!x_out && l->r.x != e->r.x)
        fail("%s changes X ($%02X -> $%02X) but its prototype keeps X", name, e->r.x, l->r.x);
    apply(emu, l);
    apply(MEM, l);
    map_bank(l->bank);
    out[0] = l->r.a; out[1] = l->r.x; out[2] = l->r.y; out[3] = l->r.p;
    mix(pc);
    cur += 2;
}

void hw_write(u16 reg, u8 value)
{
    sync_mirrors();
    skip_quiet();
    Event *e = &ev[cur];
    if (e->kind != EV_HWW || e->addr != reg || e->val != value)
        fail("C writes $%02X to $%04X, the game %s", value, reg, describe(e));
    mix(0x10000u | reg << 8 | value);
    cur++;
}

u8 hw_read(u16 reg)
{
    sync_mirrors();
    skip_quiet();
    Event *e = &ev[cur];
    if (e->kind != EV_HWR || e->addr != reg)
        fail("C reads $%04X, the game %s", reg, describe(e));
    mix(0x20000u | reg);
    cur++;
    return e->val;
}

/* ---- the case file ---- */

static u8 rd8(const u8 **p) { return *(*p)++; }
static u16 rd16(const u8 **p) { u16 v = (*p)[0] | (*p)[1] << 8; *p += 2; return v; }
static u32 rd32(const u8 **p) { u32 v = (*p)[0] | (*p)[1] << 8 | (*p)[2] << 16 | (u32)(*p)[3] << 24; *p += 4; return v; }
static void rdregs(const u8 **p, Regs *r, int sp) { r->a = rd8(p); r->x = rd8(p); r->y = rd8(p); r->p = rd8(p); if (sp) r->sp = rd8(p); }
static void rddiff(const u8 **p, Event *e) { e->ndiff = rd32(p); e->diff = *p; *p += 3 * e->ndiff; }

static u8 *read_file(const char *name, long *size)
{
    FILE *f = fopen(name, "rb");
    if (!f) { perror(name); exit(2); }
    fseek(f, 0, SEEK_END);
    *size = ftell(f);
    fseek(f, 0, SEEK_SET);
    u8 *data = malloc(*size + 1);
    if (fread(data, 1, *size, f) != (size_t)*size) { perror(name); exit(2); }
    fclose(f);
    return data;
}

/* Coverage of the agreeing cases, per target: bit (kind * 8 + bank) * 0x10000 + pc, kind 0 instruction run,
 * 1 branch not taken, 2 branch taken. */
static u8 **cover_bits;
static int cover_targets;

static void cover_set(int target, int kind, int bank, u16 pc)
{
    if (target >= cover_targets) {
        cover_bits = realloc(cover_bits, (target + 1) * sizeof *cover_bits);
        for (int t = cover_targets; t <= target; t++) cover_bits[t] = NULL;
        cover_targets = target + 1;
    }
    if (!cover_bits[target]) cover_bits[target] = calloc(3 * 8 * 0x10000 / 8, 1);
    u32 bit = (u32)(kind * 8 + (bank & 7)) * 0x10000 + pc;
    cover_bits[target][bit >> 3] |= 1 << (bit & 7);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: harness CASES PRG [--first-fail] [--cover FILE] [--cases N,N,...] "
                        "[--agreed FILE]\n");
        return 2;
    }
    int first_fail = 0;
    const char *cover_file = NULL;
    /* --cases: run only these cases (the others are read and passed over), in file order. */
    static char only[1 << 20];
    int only_set = 0;
    const u8 *agreed = NULL;
    long nagreed = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--first-fail")) first_fail = 1;
        else if (!strcmp(argv[i], "--cover") && i + 1 < argc) cover_file = argv[++i];
        else if (!strcmp(argv[i], "--agreed") && i + 1 < argc) agreed = read_file(argv[++i], &nagreed);
        else if (!strcmp(argv[i], "--cases") && i + 1 < argc) {
            only_set = 1;
            for (char *s = argv[++i], *e; *s; s = *e == ',' ? e + 1 : e) {
                long c = strtol(s, &e, 10);
                if (e == s) break;
                if (c >= 0 && c < (long)sizeof only) only[c] = 1;
            }
        }
    }
    long size, prg_size;
    const u8 *p = read_file(argv[1], &size), *end = p + size;
    prg = read_file(argv[2], &prg_size);
    if (prg_size != 0x20000) { fprintf(stderr, "PRG must be 128 KiB\n"); return 2; }
    const u8 **bases = NULL;
    u32 nbases = 0;
    for (int n = 0; p < end;) {
        u8 tag = rd8(&p);
        if (tag == 0xFB) {
            u32 id = rd32(&p);
            if (id >= nbases) { nbases = id + 1; bases = realloc(bases, nbases * sizeof *bases); }
            bases[id] = p;
            p += 0x2800;
            continue;
        }
        if (tag != 0xCA) { fprintf(stderr, "bad record at case %d\n", n); return 2; }
        volatile int tier = rd8(&p);
        int target = rd16(&p);
        volatile int state = rd16(&p);
        volatile u32 frame = rd32(&p);
        u32 base = rd32(&p);
        int bank = rd8(&p);
        Regs in;
        rdregs(&p, &in, 1);
        memset(MEM, 0, sizeof MEM);
        memset(mirrors, 0, sizeof mirrors);
        memcpy(MEM, bases[base], 0x800);
        memcpy(MEM + 0x6000, bases[base] + 0x800, 0x2000);
        Event entry;
        rddiff(&p, &entry);
        apply(MEM, &entry);
        memcpy(MEM + 0xC000, prg + 7 * 0x4000, 0x4000);
        memcpy(emu, MEM, sizeof MEM);
        map_bank(bank);
        nev = 0;
        const u8 *volatile cover = NULL;
        for (;;) {
            if (nev == cap) { cap = cap ? 2 * cap : 256; ev = realloc(ev, cap * sizeof *ev); }
            Event *e = &ev[nev++];
            memset(e, 0, sizeof *e);
            e->kind = rd8(&p);
            switch (e->kind) {
            case EV_ENTER: e->pc = rd16(&p); e->bank = rd8(&p); rdregs(&p, &e->r, 1); rddiff(&p, e); break;
            case EV_LEAVE: rdregs(&p, &e->r, 1); e->bank = rd8(&p); e->ninstr = rd32(&p); rddiff(&p, e); break;
            case EV_HWW: case EV_HWR: e->addr = rd16(&p); e->val = rd8(&p); break;
            case EV_ABSORB: e->bank = rd8(&p); rddiff(&p, e); break;
            case EV_END: rdregs(&p, &e->r, 0); e->min_sp = rd8(&p); e->bank = rd8(&p); rddiff(&p, e); break;
            case EV_COVER: {
                cover = p;
                u16 npc = rd16(&p);
                p += 3 * npc;
                u16 nbr = rd16(&p);
                p += 4 * nbr;
                nev--;
                continue;
            }
            default: fprintf(stderr, "bad event %d in case %d\n", e->kind, n); return 2;
            }
            if (e->kind == EV_END) break;
        }
        stack_lo = ev[nev - 1].min_sp + 1;
        cur = 0;
        path = 1469598103934665603ULL;
        const char *volatile name = target_name(target);
        volatile int failed = 0;
        const u8 regs_in[4] = {in.a, in.x, in.y, in.p};
        if ((only_set && (n >= (int)sizeof only || !only[n])) || (agreed && (n >= nagreed || !agreed[n]))) {
            n++;
            continue;
        }
        if (tier != 0 && !in_domain(target, regs_in)) {
            printf("case %d %s %d %d %u skip 0 outside the domain\n", n, name, tier, state, frame);
            n++;
            continue;
        }
        case_tier = tier;
        case_sp = in.sp;
        case_outside = 0;
        if (setjmp(fail_jump) == 0) {
            Outcome o;
            memset(&o, 0, sizeof o);
            if (!in_domain(target, regs_in))
                fail("a played call outside the declared domain");
            check_ram_code(&entry, cover);
            run_target(target, regs_in, &o);
            skip_quiet();
            Event *e = &ev[cur];
            if (e->kind != EV_END)
                fail("C returns, the game %s", describe(e));
            apply(emu, e);
            compare("after the return");
            for (int r = 0; r < R_COUNT; r++)
                if (o.has[r] && o.value[r] != reg_of(&e->r, r))
                    fail("result %s = $%02X in C, $%02X in the game", reg_names[r], o.value[r], reg_of(&e->r, r));
            if (!o.has[R_X] && !o.x_clobbered && e->r.x != in.x)
                fail("X comes back $%02X (entry $%02X) but the prototype keeps X", e->r.x, in.x);
            printf("case %d %s %d %d %u ok %016llx\n", n, name, tier, state, frame, path);
            if (cover) {
                const u8 *c = cover;
                u16 npc = rd16(&c);
                for (int i = 0; i < npc; i++, c += 3) cover_set(target, 0, c[0], (u16)(c[1] | c[2] << 8));
                u16 nbr = rd16(&c);
                for (int i = 0; i < nbr; i++, c += 4) cover_set(target, 1 + c[3], c[0], (u16)(c[1] | c[2] << 8));
            }
        } else if (case_outside && !agreed) {
            printf("case %d %s %d %d %u skip 0 outside the domain: %s\n", n, name, tier, state, frame, fail_msg);
        } else {
            failed = 1;
            printf("case %d %s %d %d %u FAIL %016llx %s\n", n, name, tier, state, frame, path, fail_msg);
        }
        n++;
        if (failed && first_fail)
            return 1;
    }
    if (cover_file) {
        FILE *f = fopen(cover_file, "w");
        if (!f) { perror(cover_file); return 2; }
        for (int t = 0; t < cover_targets; t++)
            if (cover_bits[t])
                for (u32 bit = 0; bit < 3 * 8 * 0x10000; bit++)
                    if (cover_bits[t][bit >> 3] & (1 << (bit & 7)))
                        fprintf(f, "%d %u %u %u\n", t, bit / 0x80000, (bit / 0x10000) % 8, bit % 0x10000);
        fclose(f);
    }
    return 0;
}

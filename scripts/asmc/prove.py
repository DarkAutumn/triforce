"""The proof of zelda-asm/c: runs every translated routine's C against the real routine on recorded calls.

    triforce job run --agent A --task T --subtask S --desc '...' --timeout 40m -- \
        .venv/bin/python scripts/asmc/prove.py [--only FILE_OR_LABEL ...] [--cases 500] [--mutate] [--out target/asmc]

1. Reads the C: every function definition in zelda-asm/c/**/*.c named after a global label is a translated
   routine (a target of the proof); `inlined here: asm:Name` marks a label the C writes inline (a shared RTS).
   Every other prototype of zelda-asm/c/zelda.h is an external routine. Addresses: zelda-asm/tools/index/addresses.tsv.
2. Records (`tf asmc-record`, crates/tools/src/asmc.rs) three tiers of calls per target (--only: of those
   targets): played (from the --extra-states folders, then the start states in triforce/states, shuffled, with
   random input; up to --cases, at most --per-state from one state, and on while an instruction not accepted as
   dead code has not run), swept (--sweep kept calls, each RAM byte the routine's own code reads set to every
   other value, a byte only its translated callees read to its edge values) and forced (--forced calls
   started at Mode_Update's entry on start states with `ZCore::redirect`; a routine whose domain has
   `in_x == CurObjIndex` gets CurObjIndex set to its X).
3. Builds the harness (harness.c) with the C files and generated stubs (one per external routine: ext_call with
   its address, argument registers and flags, and whether it hands X back) and target adapters, and runs it.
4. Reports per target: cases by tier, agreements, mismatches, start states, distinct paths, instructions run
   and branches taken both ways; every mismatch grouped by message; the gaps (no cases, an instruction no case
   ran, a branch taken one way only) not in zelda-asm/c/accepted.tsv. --mutate (on recorded cases, with
   --reuse) also mutates each C file (comparisons <, <=, >, >=, ==, != swapped; numbers +-1) and reports the
   share of mutants some case kills: a file's acceptance number (not computed while calls mismatch). A mutant
   stops at its first failing case, the cases that killed the latest mutants tried first; --jobs mutants run
   at a time; one that reaches its time limit there runs again alone with ten times the limit, and counts as
   `loops`, named apart from the killed, only when it still does not end. Writes OUT/report.txt and
   OUT/summary.json.
Exit status 1 on any mismatch or unaccepted gap (or surviving mutant with --mutate).

zelda-asm/c/accepted.tsv: `routine<TAB>kind<TAB>item<TAB>reason`, kind `no-cases`, `instruction` or `branch`
(item `Label@Cheap+offset` as the report prints it), or file name and kind `mutant` (item as the report prints
it: the file, the line's text and the change, so it outlives edits to other lines), or kind `domain`: item a C
condition on the entry (RAM names, constants, `in_a` `in_x` `in_y`), the
routine's precondition. A swept or forced case outside its domain is skipped (counted as outside); a played one
fails, since the game itself left the domain.
"""

import argparse
import collections
import concurrent.futures
import importlib.util
import json
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CDIR = ROOT / "zelda-asm/c"
ADDRESSES = ROOT / "zelda-asm/tools/index/addresses.tsv"
ACCEPTED = CDIR / "accepted.tsv"

TYPE = r"(void|u8|bool)"
DEF = re.compile(rf"^{TYPE}\s+([A-Z]\w*)\(([^)]*)\)\s*(/\*.*\*/)?\s*$")
PROTO = re.compile(rf"^{TYPE}\s+([A-Z]\w*)\(([^)]*)\);(.*)$")
INLINED = re.compile(r"inlined here: asm:([A-Za-z_]\w*)")
RETURNS = re.compile(r"returns (!?)([AXYCZNV])\b")
CLOBBERS_X = re.compile(r"\bclobbers X\b")
REGS = "AXYCZNV"
ABSORBED = ("Util_TableJump",)
ABSORBED_PREFIX = "Mmc1_SwitchBank"
ANCHOR = "Mode_Update"


def rom_path():
    env = os.environ.get("TRIFORCE_ROM")
    if env:
        return Path(env)
    shared = Path(os.environ.get("TRIFORCE_SHARED") or Path.home() / "triforce-shared")
    for p in (shared / "rom/zelda.nes", ROOT / "roms/zelda.nes"):
        if p.is_file():
            return p
    sys.exit("ROM not found (set TRIFORCE_ROM)")


def prg_image():
    return rom_path().read_bytes()[16:16 + 0x20000]


def ram_address(name):
    """The address of a RAM variable of zelda-asm/c/ram.h (`#define Name MEM[0x....]`)."""
    m = re.search(rf"^#define {name}\s+MEM\[0x([0-9A-Fa-f]+)\]", (CDIR / "ram.h").read_text(), re.M)
    if not m:
        sys.exit(f"{name}: not a RAM byte in zelda-asm/c/ram.h")
    return int(m[1], 16)


def poke_writes(text):
    """[[address, value]] of `Name=value ...` (one-byte variables of zelda-asm/c/ram.h, `MEM[0x...]` for others)."""
    writes = []
    for item in text.split():
        name, _, value = item.partition("=")
        if not value:
            sys.exit(f"--poke {item!r}: want Name=value")
        m = re.fullmatch(r"MEM\[(0x[0-9A-Fa-f]+)\]", name)
        writes.append([int(m[1], 16) if m else ram_address(name), int(value, 0) & 0xFF])
    return writes


class Labels:
    def __init__(self):
        self.rows = []
        for line in ADDRESSES.read_text().split("\n")[1:]:
            if line:
                name, bank, addr, offset, parent = line.split("\t")
                self.rows.append((name, int(bank), int(addr[1:], 16), int(offset), parent))
        self.globals = {}
        for r in self.rows:
            if not r[4]:
                self.globals.setdefault(r[0], r)
        self.cheap = {(r[4], r[0][1:]) for r in self.rows if r[4]}

    def get(self, name):
        if name not in self.globals:
            sys.exit(f"{name}: no such label in {ADDRESSES.relative_to(ROOT)}")
        return self.globals[name]

    def label_range(self, name):
        """(first, last) of a label's bytes: up to the next global label in its bank and window (bank 1's RAM
        code $6C90-$7FFF, a switchable bank $8000-$BFFF, the fixed bank $C000-$FFFF)."""
        _, bank, addr, _, _ = self.get(name)
        top = 0x7FFF if addr < 0x8000 else 0xBFFF if addr < 0xC000 else 0xFFFF
        later = sorted(r[2] for r in self.rows if r[1] == bank and not r[4] and addr < r[2] <= top)
        return addr, (later[0] - 1) if later else top

    def code_of(self, name):
        """[(address, length)] of a routine's instructions: what control flow reaches from its entry, or from a
        hidden entry inside its label range (protos.py's graphs), up to the next global code label (a tail call).
        Never the filler, data or other code after it (a bank's last routine is followed by the reset stub and the
        vectors). Code without a global label of its own that a branch or JMP reaches outside the label range (the
        tail after another routine's RTS, a neighbour's RTS) is every reaching routine's: the C inlines it."""
        _, bank, addr, _, _ = self.get(name)
        first, last = self.label_range(name)
        space = bank if 0x8000 <= addr < 0xC000 else "F" if addr >= 0xC000 else "R"
        prog, _ = analysis()
        found = set()
        for r in prog.routines.values():
            if r.space == space and first <= r.entry <= last:
                found.update(k[1] for k, n in r.nodes.items() if len(k) == 2 and k[0] == space and n.kind != "opaque")
        return [(pc, oplen(prog.rom.byte(space, pc))) for pc in sorted(found)]

    def ranges_of(self, name):
        """[[bank or 255, first, last], ...] of a routine: its entry to the end of its last instruction in its label
        range (the label's bytes when no instruction decodes), then each run of its code outside that range
        (`code_of`: shared tails)."""
        _, bank, addr, _, _ = self.get(name)
        first, last = self.label_range(name)
        b = bank if 0x8000 <= addr < 0xC000 else 255
        code = self.code_of(name)
        inside = [pc + n - 1 for pc, n in code if first <= pc <= last]
        ranges = [[b, first, max(inside) if inside else last]]
        for pc, n in code:
            if first <= pc <= last:
                continue
            if len(ranges) > 1 and ranges[-1][2] + 1 == pc:
                ranges[-1][2] = pc + n - 1
            else:
                ranges.append([b, pc, pc + n - 1])
        return ranges

    def where(self, addr, bank):
        """`Label+offset` of an address, cheap labels as `Parent@Name`."""
        best = None
        for name, b, a, _, parent in self.rows:
            if a <= addr and (b == bank or not 0x8000 <= addr < 0xC000) and (not best or a > best[1]):
                best = (f"{parent}{name}" if parent else name, a)
        return f"{best[0]}+{addr - best[1]}" if addr > best[1] else best[0]

    def name_at(self, addr, bank):
        names = [r[0] for r in self.rows if r[2] == addr and not r[4]
                 and (r[1] == bank or not 0x8000 <= addr < 0xC000)]
        return names[0] if names else f"${addr:04X}"


def params(text):
    """[(register or flag, is_pointer, is_in_out)] of a parameter list; each parameter names its register in a
    comment after it: `u8 goriya_index /*X*/`, `bool carry_in /*C*/`, `u8 *shot_index /*Y*/` (a pointer is handed
    back), `u8 *slot /*Y in-out*/` (a pointer that holds the register's entry value and is handed back)."""
    out = []
    for p in (q.strip() for q in text.split(",")):
        if p in ("", "void"):
            continue
        m = re.fullmatch(r"(u8|bool)\s*(\*?)\s*\w+\s*/\*\s*([AXYCZNV])( in-out)?\s*\*/", p)
        if not m or (m[1] == "u8") != (m[3] in "AXY") or (m[4] and not m[2]):
            sys.exit(f"parameter `{p}`: write the register or flag after it (u8 goriya_index /*X*/, bool c /*C*/, "
                     f"u8 *slot /*Y in-out*/)")
        out.append((m[3], bool(m[2]), bool(m[4])))
    return out


def returns(rtype, note):
    """(register or flag, inverted) the return value carries; None for void."""
    m = RETURNS.search(note or "")
    if m:
        return m[2], bool(m[1])
    return {"u8": ("A", False), "bool": ("C", False)}.get(rtype)


def read_c():
    """Translated definitions {name: (rtype, params, note, file)}, inlined labels {name: file}, externals {name:
    (rtype, params, note)}."""
    translated, inlined = {}, {}
    for path in sorted(CDIR.rglob("*.c")):
        for line in path.read_text().split("\n"):
            d = DEF.match(line)
            if d:
                translated[d[2]] = (d[1], params(d[3]), d[4] or "", path)
            inlined.update((m[1], path) for m in INLINED.finditer(line))
    externals = {}
    for line in (CDIR / "zelda.h").read_text().split("\n"):
        p = PROTO.match(line)
        if p and p[2] not in ("hw_read", "hw_write"):
            if p[2] in translated:
                rtype, ps, _, path = translated[p[2]]
                translated[p[2]] = (rtype, ps, p[4], path)    # the prototype's note ("returns X") counts
            else:
                externals[p[2]] = (p[1], params(p[3]), p[4])
    return translated, inlined, externals


def flag_expr(reg, src):
    return {"A": f"{src}[0]", "X": f"{src}[1]", "Y": f"{src}[2]", "C": f"({src}[3] & 1)",
            "Z": f"(({src}[3] >> 1) & 1)", "N": f"(({src}[3] >> 7) & 1)", "V": f"(({src}[3] >> 6) & 1)"}[reg]


_ANALYSIS = []


def analysis():
    """(program, names) of protos.py's analysis of the ROM, the one zelda.h comes from; run once."""
    if not _ANALYSIS:
        spec = importlib.util.spec_from_file_location("asmc_protos", HERE / "protos.py")
        protos = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(protos)
        _, prog, names, _ = protos.analyse()
        _ANALYSIS.append((prog, names))
    return _ANALYSIS[0]


def passthrough_sites():
    """protos.py's pass-through call sites ({name: (only bits, {(bank, return address) or None: live bits})})."""
    prog, names = analysis()
    return prog.passthrough_sites(names)


def owned_labels():
    """The labels execution only passes over inside another routine (protos.py Program.owned): no call, no cases."""
    prog, _ = analysis()
    return {prog.labels.at[k] for k in prog.owned()}


def write_generated(out, labels, translated, externals, targets, domains=(), sites=None):
    """The generated C. `sites` (passthrough_sites) says where an input that is only handed back unchanged is
    compared; without it every call compares it."""
    stubs = ['#include "harness.h"\n']
    for name, (rtype, ps, note) in externals.items():
        _, bank, addr, _, _ = labels.get(name)
        args = []
        ins = ["-1"] * 7
        for i, (r, ptr, inout) in enumerate(ps):
            typ = "u8" if r in "AXY" else "bool"
            args.append(f"{typ} {'*' if ptr else ''}p{i}")
            if not ptr or inout:
                ins[REGS.index(r)] = f"(int){'*' if ptr else ''}p{i}"
        ret = returns(rtype, note)
        x_out = any(r == "X" and ptr for r, ptr, _ in ps) or (ret and ret[0] == "X") or CLOBBERS_X.search(note or "")
        only, table = (sites or {}).get(name, (0, {}))
        rows = [f"{{0x{site[1]:04X}, {site[0]}, {live}}}" if site else f"{{0, 254, {live}}}"
                for site, live in sorted(table.items(), key=lambda kv: kv[0] or (-1, 0)) if live]
        if rows:
            stubs.append(f"static const Site sites_{name}[] = {{{', '.join(rows)}}};")
        where = f"sites_{name}, {len(rows)}" if rows else "0, 0"
        body = [f"    const int in[R_COUNT] = {{{', '.join(ins)}}};", "    u8 r[4];",
                f'    ext_call("{name}", 0x{addr:04X}, {bank}, in, {int(bool(x_out))}, {only}, {where}, r);']
        for i, (r, ptr, _) in enumerate(ps):
            if ptr:
                body.append(f"    *p{i} = {flag_expr(r, 'r')};")
        if ret:
            body.append(f"    return {'!' if ret[1] else ''}{flag_expr(ret[0], 'r')};")
        stubs.append(f"{rtype} {name}({', '.join(args) or 'void'})\n{{\n" + "\n".join(body) + "\n}\n")
    (out / "stubs.c").write_text("\n".join(stubs))

    tg = ['#include "harness.h"\n']
    for i, name in enumerate(targets):
        rtype, ps, note, _ = translated[name]
        lines, args = [], []
        for j, (r, ptr, inout) in enumerate(ps):
            if ptr:
                start = flag_expr(r, "in") if inout else "0"    # an in-out starts at the register's entry value
                lines.append(f"    {'u8' if r in 'AXY' else 'bool'} out{j} = {start};")
                args.append(f"&out{j}")
            else:
                args.append(flag_expr(r, "in"))
        call = f"{name}({', '.join(args)})"
        ret = returns(rtype, note)
        if ret:
            lines.append(f"    {rtype} res = {call};")
            value = f"!res" if ret[1] else "res"
            lines.append(f"    o->has[{REGS.index(ret[0])}] = 1; o->value[{REGS.index(ret[0])}] = (u8)({value});")
        else:
            lines.append(f"    {call};")
        if CLOBBERS_X.search(note or ""):
            lines.append("    o->x_clobbered = 1;")
        for j, (r, ptr, inout) in enumerate(ps):
            if ptr:
                # A plain out-parameter of a routine returning the carry counts only when it returns true (on
                # false the routine may leave anything there); an in-out holds the entry value or the new one.
                guard = "if (res) " if rtype == "bool" and ret and ret[0] == "C" and not inout else ""
                lines.append(f"    {guard}{{ o->has[{REGS.index(r)}] = 1; o->value[{REGS.index(r)}] = (u8)out{j}; }}")
        tg.append(f"static void t{i}(const u8 in[4], Outcome *o)\n{{\n    (void)in; (void)o;\n" + "\n".join(lines) + "\n}\n")
    tg.append("static void (*const run[])(const u8 *, Outcome *) = {" + ", ".join(f"t{i}" for i in range(len(targets)))
              + "};")
    tg.append("static const char *const names[] = {" + ", ".join(f'"{n}"' for n in targets) + "};")
    tg.append("const char *target_name(int t) { return names[t]; }")
    tg.append("void run_target(int t, const u8 in[4], Outcome *o) { run[t](in, o); }\n")
    ranges, rom = ram_code(labels)
    tg.append(f"const u16 ram_code[][2] = {{{', '.join(f'{{0x{a:04X}, 0x{b:04X}}}' for a, b in ranges)}}};")
    tg.append(f"const int ram_code_count = {len(ranges)};\nconst int ram_code_rom = {rom};")
    tg.append(f"const u8 op_len[256] = {{{', '.join(str(oplen(op)) for op in range(256))}}};\n")
    (out / "targets.c").write_text("\n".join(tg))
    dom = ['#include "harness.h"', '#include "preconditions.h"\n', "#define in_a in[0]", "#define in_x in[1]",
           "#define in_y in[2]", "int in_domain(int t, const u8 in[4])", "{", "    (void)in;", "    switch (t) {"]
    for i, name in enumerate(targets):
        conds = [expr for routine, expr in domains if routine == name]
        if conds:
            dom.append(f"    case {i}: return {' && '.join(f'({c})' for c in conds)};")
    dom += ["    default: return 1;", "    }", "}", ""]
    (out / "domains.c").write_text("\n".join(dom))
    (out / "prg.bin").write_bytes(prg_image())
    write_wraps(out, labels, translated, domains)


def ram_code(labels):
    """([(first, last)] of the bytes of bank 1's code in RAM, $6C90-$7EFF, that protos.py's analysis decodes as
    instructions; the PRG offset minus the address of a byte there). The game runs those bytes, the C never
    reads them: a sweep that changes one changes the game's code (Arrow_Draw read a frame table $FF past its
    start, onto Anim_WriteMirroredSpritePair's STA $03 operand)."""
    prog, _ = analysis()
    code = set()
    for r in prog.routines.values():
        if r.space == "R":
            for k, n in r.nodes.items():
                if len(k) == 2 and k[0] == "R" and n.kind != "opaque":
                    code.update(range(k[1], k[1] + oplen(prog.rom.byte("R", k[1]))))
    ranges = []
    for a in sorted(code):
        if ranges and ranges[-1][1] + 1 == a:
            ranges[-1][1] = a
        else:
            ranges.append([a, a])
    rom = {r[3] - r[2] for r in labels.rows if r[1] == 1 and r[2] < 0x8000}
    if len(rom) != 1:
        sys.exit(f"bank 1's RAM code is not one copy of its ROM: offsets {sorted(rom)}")
    return ranges, rom.pop()


def write_wraps(out, labels, translated, domains=()):
    """OUT/wraps.c and OUT/wraps.txt: around a call of a translated routine, what its caller's C cannot show.
    - Banks, as the asm's switches (which the C leaves out) have them. A routine of a switchable bank runs with its
      bank in MEM (bank_enter, harness.h): Walker_Move (fixed bank) does `LDA #$05 / JSR Mmc1_SwitchBank / JSR
      Doorway_CheckLink`, and Doorway_CheckLink reads its bank-5 tables. On return MEM has the bank the routine
      leaves selected (protos.py's exit bank: Link_EndMoveAndDraw_ReturnToBank1 ends `LDA #$01 / JMP
      Mmc1_SwitchBank`, and its bank-1 caller then reads its own tables), else the caller's again. The game
      reaching the routine with another bank mapped (no switch before it) runs that bank's bytes: outside for a
      swept or forced case (Damage_HandleWeaponHit's swept ObjType calling Gohma_HandleWeaponCollision), a
      failure for a played one.
    - Its domain (its accepted.tsv rows) at its entry, its bank in MEM as the game has it there (callee_domain,
      harness.h): a swept or forced case that enters it outside is outside the caller's domain too
      (Mode5Play_Update's swept Vire ObjState $80); a played one fails. Checked when every register the rows name
      is an input the prototype hands it. Transfer_SendCurBuf's rows read Transfer_BufAddrs in bank 6, which its
      caller Nmi_Isr (fixed bank) selects just before the call.
    The linker's --wrap sends every call from another file through the wrapper; a call inside one file is not
    wrapped (one bank, the exit bank the file's own, and no domain check)."""
    protos = {p[2]: p for p in (PROTO.match(line) for line in (CDIR / "zelda.h").read_text().split("\n")) if p}
    prog, _ = analysis()
    wraps = ['#include "harness.h"', '#include "preconditions.h"\n', "#define in_a in[0]", "#define in_x in[1]",
             "#define in_y in[2]\n"]
    names = []
    for name in sorted(translated):
        if name not in protos:
            continue
        _, bank, addr, _, _ = labels.get(name)
        banked = 0x8000 <= addr < 0xC000
        exit_bank = prog.routines[prog.labels.globals[name][:2]].exit_bank
        leave = exit_bank if isinstance(exit_bank, int) and not (banked and exit_bank == bank) else None
        rtype, ps = protos[name][1], protos[name][3]
        args = [re.search(r"(\w+)\s*(/\*.*\*/)?\s*$", p)[1] for p in ps.split(",") if p.strip() not in ("", "void")]
        # The entry registers the domain rows read, from the parameters that hand them in.
        regs = {}
        for arg, (reg, ptr, inout) in zip(args, params(ps)):
            if reg in "AXY" and (not ptr or inout):
                regs[reg] = f"*{arg}" if ptr else arg
        conds = [expr for routine, expr in domains if routine == name]
        if any(re.search(rf"\bin_{r.lower()}\b", c) for c in conds for r in "AXY" if r not in regs):
            conds = []
        if not (banked or leave is not None or conds):
            continue
        check = ""
        if conds:
            ins = ", ".join(regs.get(r, "0") for r in "AXY")
            check = (f"    {{\n        const u8 in[4] = {{{ins}, 0}};\n        (void)in;\n"
                     f"        callee_domain(\"{name}\", {' && '.join(f'({c})' for c in conds)});\n    }}\n")
        call = f"__real_{name}({', '.join(args)})"
        if banked:
            enter = (f"    bank_enter(\"{name}\", {bank});\n" if leave is not None
                     else f"    int saved = bank_enter(\"{name}\", {bank});\n")
            after = f"bank_leave({'saved' if leave is None else leave});"
        else:
            enter, after = "", f"bank_leave({leave});" if leave is not None else ""
        body = (f"    {rtype} r = {call};\n    {after}\n    return r;" if rtype != "void" else f"    {call};\n    {after}")
        wraps.append(f"{rtype} __real_{name}({ps});\n{rtype} __wrap_{name}({ps})\n{{\n{enter}{check}{body}\n}}\n")
        names.append(name)
    (out / "wraps.c").write_text("\n".join(wraps))
    (out / "wraps.txt").write_text("".join(f"{n}\n" for n in names))


def compile_obj(cc, src, obj, cdir, quiet=False):
    subprocess.run([cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-unused-function",
                    "-I", str(cdir), "-I", str(HERE), "-c", str(src), "-o", str(obj)], check=True,
                   capture_output=quiet)


def object_of(out, src, cdir):
    """OUT/obj/<name>.o of a source (a C file of `cdir` named by its path there)."""
    name = src.relative_to(cdir).as_posix().replace("/", "_") if src.is_relative_to(cdir) else src.name
    return (out / "obj" / name).with_suffix(".o")


def build(out, cc, cdir=None, only=None, quiet=False):
    """Compiles every object (or only `only`, a C file of `cdir`) and links OUT/harness, the switchable-bank
    routines wrapped (write_wraps)."""
    cdir = cdir or CDIR
    (out / "obj").mkdir(exist_ok=True)
    sources = [HERE / "harness.c", out / "stubs.c", out / "targets.c", out / "domains.c", out / "wraps.c"]
    sources += sorted(cdir.rglob("*.c"))
    objs = []
    for src in sources:
        o = object_of(out, src, cdir)
        if only is None or src == only:
            compile_obj(cc, src, o, cdir, quiet)
        objs.append(str(o))
    wrap = [f"-Wl,--wrap={n}" for n in (out / "wraps.txt").read_text().split()]
    subprocess.run([cc, "-o", str(out / "harness"), *objs, *wrap], check=True, capture_output=quiet)


def oplen(op):
    """Length of a 6502 instruction (official opcodes; anything else counts 1)."""
    lo, row = op & 0x1F, op >> 5
    if op in (0x00, 0x40, 0x60) or lo in (0x08, 0x18, 0x0A, 0x1A):
        return 1
    if op == 0x20 or lo in (0x0C, 0x0D, 0x0E, 0x19, 0x1C, 0x1D, 0x1E):
        return 3
    if lo in (0x01, 0x05, 0x06, 0x09, 0x10, 0x11, 0x15, 0x16) or (lo in (0x00, 0x02, 0x04, 0x14) and row >= 4):
        return 2
    return 2 if op == 0x24 else 1


def instructions(labels, name, prg):
    """[(address, opcode)] of the instructions of a routine (`Labels.code_of`; when none decode, its label's
    bytes taken as instructions)."""
    first, last = labels.label_range(name)
    offset = labels.get(name)[3]
    code = [pc for pc, _ in labels.code_of(name)]
    if not code:
        pc = first
        while pc <= last:
            code.append(pc)
            pc += oplen(prg[offset + pc - first])
    return [(pc, prg[offset + pc - first]) for pc in code]


def inlined_in_scope(targets, translated, inlined):
    """The shared-return labels a run judges besides its targets: those written inline in its targets' files
    (a run restricted to a file judges that file's labels only)."""
    files = {translated[n][3] for n in targets}
    return sorted(n for n, path in inlined.items() if path in files)


def absorbed_and_own(labels, translated, targets):
    """(absorbed helpers, helpers the C does itself) for a run. Util_TableJump is the C's own (translated: its
    scratch writes, [00:01] and [02:03], are the C's to make, in order with its own) when a file in scope
    dispatches with `TableJump(...)` (zelda.h); otherwise it is absorbed, its writes applied at the next event."""
    uses = any("TableJump(" in blank_comments(translated[t][3].read_text()) for t in targets)
    own = [n for n in ABSORBED if uses]
    absorbed = [n for n in labels.globals if (n in ABSORBED and n not in own) or n.startswith(ABSORBED_PREFIX)]
    return absorbed, own


def absorbed_ranges(labels, names, prg):
    """The recorder's absorbed ranges for `names`. A helper in the switched window ($8000-$BFFF) is called in
    whichever bank is mapped, whatever label the asm names (code in RAM or the fixed bank reaches $BFAC in any
    bank), so each bank holding the same bytes at the same addresses gets the range too."""
    out = []
    for bank, first, last in (r for n in names for r in labels.ranges_of(n)):
        banks = [bank]
        if bank != 255:
            at = lambda b: prg[b * 0x4000 + first - 0x8000:][:last - first + 1]
            banks = [b for b in range(len(prg) // 0x4000) if at(b) == at(bank)]
        out += [[b, first, last] for b in banks if [b, first, last] not in out]
    return out


def load_accepted():
    """(accepted gaps and mutants {(routine, kind, item)}, domains [(routine, C expression)])."""
    accepted, domains = set(), []
    if ACCEPTED.is_file():
        for line in ACCEPTED.read_text().split("\n")[1:]:
            if line.strip():
                routine, kind, item, _reason = line.split("\t", 3)
                if kind == "domain":
                    domains.append((routine, item))
                else:
                    accepted.add((routine, kind, item))
    return accepted, domains


TIMED_OUT = 124         # run_harness's returncode for a run stopped at its time limit


def run_harness(out, cases, first_fail=False, cover=None, only_cases=None, timeout=None, agreed=None):
    """The harness on `cases` (`only_cases`: only those case numbers; `agreed`: a file of one byte per case, only
    the cases it marks, a C-made exit from the domain failing). Past `timeout` seconds the run is stopped:
    returncode TIMED_OUT (not 0, and not a failing case's 1: mutant_verdict)."""
    cmd = [str(out / "harness"), str(cases), str(out / "prg.bin")] + (["--first-fail"] if first_fail else []) \
        + (["--cover", str(cover)] if cover else []) \
        + (["--cases", ",".join(map(str, only_cases))] if only_cases else []) \
        + (["--agreed", str(agreed)] if agreed else [])
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, TIMED_OUT, "", f"timed out after {timeout} s")


# ---- mutation ----------------------------------------------------------------------------------------------

OPS = {"<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "=="}
RE_OP = re.compile(r"(?<![<>=!\-])(<=|>=|==|!=|<|>)(?![<>=])")
RE_NUM = re.compile(r"(?<![\w.])(0x[0-9A-Fa-f]+|\d+)(?![\w.])")


def blank_comments(text):
    """The text with comments replaced by spaces (positions kept)."""
    return re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m[0]), text, flags=re.S)


def mutants(path, text=None):
    """(id, mutated text) of a C file (its text, or `text` in its place): each comparison swapped, each number in
    code or a #define +-1. The id names the line by its text, not its number, so edits elsewhere in the file
    leave accepted ids valid: `file: `line`: old -> new`, with ` #k` on the k-th (k >= 2) same change of the
    same line text."""
    text = path.read_text() if text is None else text
    code = blank_comments(text)
    found = []
    line_start = 0
    for line in code.split("\n"):
        stripped = line.strip()
        if not stripped.startswith("#include"):
            is_define = stripped.startswith("#define")
            if not is_define:
                for m in RE_OP.finditer(line):
                    found.append((line_start + m.start(), stripped, m[1], OPS[m[1]]))
            for m in RE_NUM.finditer(line):
                value = int(m[1], 16) if m[1].lower().startswith("0x") else int(m[1])
                for new in (value - 1, value + 1):
                    if new >= 0:
                        new_text = f"0x{new:02X}" if m[1].lower().startswith("0x") else str(new)
                        found.append((line_start + m.start(), stripped, m[1], new_text))
        line_start += len(line) + 1
    out, seen = [], {}
    for pos, line, old, new in found:
        mid = f"{path.relative_to(CDIR)}: `{' '.join(line.split())}`: {old} -> {new}"
        seen[mid] = seen.get(mid, 0) + 1
        out.append((mid if seen[mid] == 1 else f"{mid} #{seen[mid]}", text[:pos] + new + text[pos + len(old):]))
    return out


KILLERS_TRIED = 32      # the cases that killed the latest mutants, tried first on each mutant
MUTANT_TIMES = 4        # a mutant's run past this many times the clean run's (at least 10 s) is late: run again alone
LOOP_TIMES = 10         # a late mutant alone gets this many times that limit; past it, it loops


def mutant_verdict(run, limit, first=()):
    """A mutant's first verdict, beside the other mutants: 'killed' (a case fails), 'survives' (every case
    passes) or 'late' (a run reached `limit` seconds: on a busy machine a slow run and an endless loop look the
    same, so the clock alone kills nothing; late_verdict settles it). `run(timeout, only_cases)` runs the
    mutant's harness to its first failing case and returns the finished process (run_harness); `first`, the
    cases that killed the latest mutants, are tried before all of them. Returns (verdict, the deciding run)."""
    if first:
        r = run(limit, first)
        if r.returncode == TIMED_OUT:
            return "late", r
        if r.returncode != 0:
            return "killed", r
    r = run(limit, None)
    if r.returncode == TIMED_OUT:
        return "late", r
    return ("survives" if r.returncode == 0 else "killed"), r


def late_verdict(run, limit):
    """A late mutant's verdict, run again with nothing beside it and LOOP_TIMES the limit: 'killed', 'survives',
    or 'loops' when it still does not end (the changed C never returns: counted with the killed, named apart)."""
    r = run(LOOP_TIMES * limit, None)
    if r.returncode == TIMED_OUT:
        return "loops"
    return "survives" if r.returncode == 0 else "killed"


def mutation_scores(out, cc, cases, files, jobs=4, clean_seconds=60.0):
    """{file: {"killed": n, "total": n, "survivors": [ids], "loops": [ids], "late": n}}. A mutant runs the cases
    the clean run agreed on (OUT/agreed.bin), and a case it takes outside the domain fails: the entry did not
    change, the C did (Util_ClearRam0300UpTo entered outside its domain because save-ram-clear-ram.c's mutant
    ClearLastPage $07 -> $08 passed it 8). It is killed by its first failing case: the cases that killed the
    latest mutants are tried first (`--cases`), and only a mutant they all pass runs every case (to its first
    failure). `jobs` mutants at a time, each in its own copy of the C and of the objects. One whose run reaches
    MUTANT_TIMES the clean run (`clean_seconds`) is late ("late": how many) and runs again after the others,
    alone, with LOOP_TIMES that limit: killed or surviving by its cases, or in "loops" (not in "killed") when it
    still does not end. Until Dec 25 the first limit alone counted as a kill: on a loaded machine a mutant that
    cannot change a result was so scored killed (credits.c, jobs #11555 and #11563)."""
    limit = max(10.0, MUTANT_TIMES * clean_seconds)
    with tempfile.TemporaryDirectory() as tmp:
        slots = queue.Queue()
        for i in range(max(1, jobs)):
            cdir, mout = Path(tmp) / f"c{i}", Path(tmp) / f"out{i}"
            shutil.copytree(CDIR, cdir)
            mout.mkdir()
            for name in ("stubs.c", "targets.c", "domains.c", "wraps.c", "wraps.txt", "prg.bin"):
                shutil.copy(out / name, mout / name)
            build(mout, cc, cdir)
            originals = {path: object_of(mout, cdir / path.relative_to(CDIR), cdir).read_bytes() for path in files}
            slots.put((cdir, mout, originals))
        killers, lock = [], threading.Lock()

        def verdict(path, text, late=False):
            cdir, mout, originals = slots.get()
            src = cdir / path.relative_to(CDIR)
            run = lambda timeout, only: run_harness(mout, cases, True, only_cases=only, timeout=timeout,
                                                    agreed=out / "agreed.bin")
            try:
                src.write_text(text)
                try:
                    build(mout, cc, cdir, only=src, quiet=True)
                except subprocess.CalledProcessError:
                    return "killed"           # does not compile: not a behaviour mutant, counts as killed
                if late:
                    return late_verdict(run, limit)
                with lock:
                    first = killers[-KILLERS_TRIED:]
                result, r = mutant_verdict(run, limit, first)
                m = re.search(r"^case (\d+) \S+ \d+ \d+ \d+ FAIL ", r.stdout, re.M)
                if result == "killed" and m:
                    with lock:
                        if int(m[1]) not in killers:
                            killers.append(int(m[1]))
                return result
            finally:
                src.write_text(path.read_text())
                object_of(mout, src, cdir).write_bytes(originals[path])
                slots.put((cdir, mout, originals))

        scores = {}
        for path in files:
            ms = mutants(path)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
                results = list(pool.map(lambda m, path=path: verdict(path, m[1]), ms))
            late = [i for i, r in enumerate(results) if r == "late"]
            for i in late:                    # the pool has ended: nothing runs beside these
                results[i] = verdict(path, ms[i][1], late=True)
            scores[str(path.relative_to(CDIR))] = {
                "killed": results.count("killed"), "total": len(ms), "late": len(late),
                "survivors": [mid for (mid, _), r in zip(ms, results) if r == "survives"],
                "loops": [mid for (mid, _), r in zip(ms, results) if r == "loops"]}
    return scores


# ---- main --------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=[], help="targets: labels, or C files (path or name) whose routines")
    ap.add_argument("--cases", type=int, default=500, help="played calls recorded per target at most")
    ap.add_argument("--per-state", type=int, default=3, help="played calls per target from one start state at most")
    ap.add_argument("--sweep", type=int, default=40,
                    help="played calls per target to sweep at most, each taking a path the ones before did not")
    ap.add_argument("--forced", type=int, default=100, help="forced calls per target")
    ap.add_argument("--frames", type=int, default=240, help="frames played from each start state")
    ap.add_argument("--step-every", type=int, default=3, help="single-step one frame in this many")
    ap.add_argument("--states", type=int, default=0, help="use only this many start states (0: all)")
    ap.add_argument("--extra-states", type=Path, nargs="*", default=[],
                    help="folders of start states cut from real games before rare events (moments.py), played first")
    ap.add_argument("--poke", action="append", default=[],
                    help="RAM writes `Name=value ...` (ram.h names) applied to --poke-states start states, for bytes "
                         "play never gives together; repeatable; their cases are marked poked")
    ap.add_argument("--poke-states", type=int, default=10, help="start states each --poke is applied to (10)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "target/asmc")
    ap.add_argument("--tf", type=Path, default=ROOT / "target/release/tf")
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
    ap.add_argument("--reuse", action="store_true", help="reuse OUT/cases.bin instead of recording")
    ap.add_argument("--mutate", action="store_true", help="also score each C file in scope by mutation")
    ap.add_argument("--jobs", type=int, default=4, help="mutants run at a time (default 4)")
    args = ap.parse_args(argv)

    labels = Labels()
    translated, inlined, externals = read_c()
    targets = sorted(translated, key=lambda n: (labels.get(n)[1], labels.get(n)[2]))
    if args.only:
        keep = set()
        for item in args.only:
            keep.update(n for n in targets if n == item or translated[n][3].name == Path(item).name
                        or str(translated[n][3]).endswith(item))
        targets = [n for n in targets if n in keep]
        if not targets:
            sys.exit(f"--only {' '.join(args.only)}: no translated routine")
    owned = owned_labels()
    targets = [n for n in targets if n not in owned]
    args.out.mkdir(parents=True, exist_ok=True)
    accepted, domains = load_accepted()
    write_generated(args.out, labels, translated, externals, targets, domains, passthrough_sites())
    build(args.out, args.cc)
    prg = prg_image()

    cases = args.out / "cases.bin"
    if not args.reuse:
        states = sorted(str(p) for p in (ROOT / "triforce/states").glob("*.state"))
        random.Random(args.seed).shuffle(states)
        if args.states:
            states = states[:args.states]
        # Moments cut from real games (moments.py) come first: each is a few frames before a rare event. Then the
        # poked states: the first --poke-states start states with each --poke's RAM writes (bytes play never
        # gives together); their cases are marked poked in the report.
        poked = [{"state": s, "poke": poke_writes(text)} for text in args.poke for s in states[:args.poke_states]]
        states = [str(p) for d in args.extra_states for p in sorted(d.glob("*.state"))] + poked + states
        absorbed, own = absorbed_and_own(labels, translated, targets)

        def code(n):
            """The instructions the recorder plays for until each has run: accepted dead code left out."""
            bank = labels.get(n)[1]
            return [pc for pc, _ in instructions(labels, n, prg)
                    if (n, "instruction", labels.where(pc, bank)) not in accepted]

        def x_also_at(n):
            """A routine whose domain has X = CurObjIndex gets CurObjIndex = X on forced calls."""
            on_object = any(r == n and "in_x == CurObjIndex" in expr for r, expr in domains)
            return [ram_address("CurObjIndex")] if on_object else []

        spec = {
            "states": states, "frames": args.frames, "step_every": args.step_every, "seed": args.seed,
            "targets": [{"bank": labels.get(n)[1], "addr": labels.get(n)[2], "max_cases": args.cases,
                         "max_per_state": args.per_state, "code": code(n), "sweep": args.sweep,
                         "forced": args.forced, "x_also_at": x_also_at(n),
                         "own": [r for m in [n] + inlined_in_scope([n], translated, inlined)
                                 for r in labels.ranges_of(m)]}
                        for n in targets],
            "translated": [r for n in sorted(translated) + sorted(inlined) + own for r in labels.ranges_of(n)],
            "absorbed": absorbed_ranges(labels, absorbed, prg),
            "anchor": labels.get(ANCHOR)[2],
        }
        (args.out / "spec.json").write_text(json.dumps(spec, indent=1))
        subprocess.run([str(args.tf), "asmc-record", str(args.out / "spec.json"), "--out", str(cases)], check=True)

    spec_states = json.loads((args.out / "spec.json").read_text())["states"]
    is_poked = lambda state: isinstance(spec_states[int(state)], dict)
    proven = args.out / "proven.cover.txt"
    clean = time.monotonic()
    run = run_harness(args.out, cases, cover=proven)
    clean = time.monotonic() - clean
    if run.returncode != 0:
        sys.exit(f"harness failed: {run.stderr}")
    new_stats = lambda: {"played": 0, "swept": 0, "forced": 0, "poked": 0, "agree": 0, "mismatch": 0, "outside": 0,
                         "states": set(), "paths": set()}
    stats = {n: new_stats() for n in targets}
    fails = collections.defaultdict(list)
    named = lambda s: re.sub(r"\$([0-9A-F]{4})/(\d)", lambda m: labels.name_at(int(m[1], 16), int(m[2])), s)
    tiers = ("played", "swept", "forced")
    agreed = []
    for line in run.stdout.split("\n"):
        parts = line.split(" ", 8)
        if len(parts) < 8:
            continue
        _, n, name, tier, state, frame, status, path = parts[:8]
        s = stats[name]
        if status == "skip":
            s["outside"] += 1
            callee = re.match(r"outside the domain: enters (\w+) outside its domain", (parts[8:] or [""])[0])
            if callee:
                s.setdefault("callee_domain", collections.Counter())[callee[1]] += 1
            continue
        s[tiers[int(tier)]] += 1
        s["poked"] += is_poked(state)
        s["states"].add(state)
        s["paths"].add(path)
        if status == "ok":
            s["agree"] += 1
            agreed.append(int(n))
        else:
            s["mismatch"] += 1
            fails[(name, named(parts[8]))].append(
                f"case {n} ({tiers[int(tier)]}, state {state}{', poked' if is_poked(state) else ''})")
    # The agreeing cases, one byte per case, for the mutants (mutation_scores).
    flags = bytearray(max(agreed, default=-1) + 1)
    for n in agreed:
        flags[n] = 1
    (args.out / "agreed.bin").write_bytes(flags)
    # Coverage of the agreeing cases only (the harness writes it): target, kind (0 run, 1 not taken, 2 taken),
    # bank, address.
    covered, branches = set(), set()
    for line in proven.read_text().split("\n"):
        if line:
            _t, kind, b, pc = map(int, line.split())
            if kind == 0:
                covered.add((b, pc))
            else:
                branches.add((b, pc, kind == 2))
    seen = lambda pc, bank, rest=(): any((b, pc, *rest) in (branches if rest else covered)
                                         for b in ([bank] if 0x8000 <= pc < 0xC000 else range(8)))
    rows = [f"{'routine':40} {'played':>6} {'swept':>6} {'forced':>6} {'poked':>6} {'agree':>7} {'mismatch':>8} "
            f"{'outside':>7} {'states':>6} {'paths':>6} {'instructions':>12} {'branches both ways':>18}"]
    gaps = []
    for n in targets + inlined_in_scope(targets, translated, inlined):
        code = instructions(labels, n, prg)
        bank = labels.get(n)[1]
        ran = [pc for pc, _ in code if seen(pc, bank)]
        brs = [pc for pc, op in code if op & 0x1F == 0x10]
        both = [pc for pc in brs if seen(pc, bank, (True,)) and seen(pc, bank, (False,))]
        s = stats.setdefault(n, new_stats())
        s.update(instructions=len(code), instructions_run=len(ran), branches=len(brs), branches_both_ways=len(both))
        total = s["played"] + s["swept"] + s["forced"]
        rows.append(f"{n:40} {s['played']:6} {s['swept']:6} {s['forced']:6} {s['poked']:6} {s['agree']:7} "
                    f"{s['mismatch']:8} {s['outside']:7} {len(s['states']):6} {len(s['paths']):6} {len(ran):>5} of "
                    f"{len(code):<4} {len(both):>9} of {len(brs):<4}")
        if n in targets and not total:
            gaps.append((n, "no-cases", n))
        gaps += [(n, "instruction", labels.where(pc, bank)) for pc, _ in code if pc not in ran]
        gaps += [(n, "branch", labels.where(pc, bank)) for pc in brs if pc not in both and pc in ran]
    open_gaps = [g for g in gaps if g not in accepted]
    # Calls the recorder left unswept or swept in part (tf asmc-record's caps), per target, from OUT.cover.json.
    recorded = json.loads(cases.with_suffix(".cover.json").read_text())
    unswept = {n: c.get("unswept", {}) for n, c in zip(targets, recorded)}
    for n, u in unswept.items():
        stats[n]["unswept"] = u
    lost = {n: u for n, u in unswept.items() if any(u.values())}
    if lost:
        rows.append("\nNot swept, or swept in part (too long, over the sweep budget, random registers, cut short);"
                    " bytes only callees read (swept at edge values only), calls with no own reads:")
        rows += [f"  {n:40} long {u['long']}, budget {u['budget']}, random {u['random']}, cut short "
                 f"{u['cut_short']}, callee-read bytes {u.get('callee_reads', 0)}, no own reads "
                 f"{u.get('no_own_reads', 0)}" for n, u in lost.items()]
    entered = {n: s["callee_domain"] for n, s in stats.items() if s.get("callee_domain")}
    if entered:
        rows.append("\nOutside a translated callee's domain at its entry (swept or forced; counted outside):")
        rows += [f"  {n:40} " + ", ".join(f"{c} {k}" for c, k in sorted(cs.items())) for n, cs in entered.items()]
    if gaps:
        rows.append("\nGaps (instructions no case ran, branches taken one way only, routines without cases):")
        rows += [f"  {g[0]}  {g[1]}  {g[2]}{'' if g in open_gaps else '  (accepted)'}" for g in gaps]
    for (name, msg), where in sorted(fails.items()):
        rows.append(f"\n{name}: {len(where)} x {msg}\n    {', '.join(where[:8])}")

    surviving = []
    mismatches = sum(s.get("mismatch", 0) for n, s in stats.items() if n != "mutation")
    if args.mutate and mismatches:
        # A mutant is killed when some case fails; with cases already failing every mutant would count as killed.
        rows.append(f"\nmutation score: not computed: {mismatches} calls mismatch")
    elif args.mutate:
        files = sorted({translated[n][3] for n in targets})
        scores = mutation_scores(args.out, args.cc, cases, files, args.jobs, clean)
        rows.append(f"\n{'mutation score':40} {'killed':>6} {'loops':>5} {'accepted':>8} {'of':>6}  "
                    "score (killed, looping or accepted)")
        for f, s in scores.items():
            total, survivors = s["total"], s["survivors"]
            routine = Path(f).name
            open_ones = [mid for mid in survivors if (routine, "mutant", mid) not in accepted]
            settled = total - len(open_ones)
            score = f"{100 * settled / total:.0f}%" if total else "n/a (nothing to mutate)"
            rows.append(f"{f:40} {s['killed']:6} {len(s['loops']):5} {len(survivors) - len(open_ones):8} {total:6}  "
                        f"{score}")
            if s["late"]:
                rows.append(f"    late: {s['late']} reached the time limit beside the others and ran again alone")
            rows += [f"    loops: {mid}" for mid in s["loops"]]
            rows += [f"    survives: {mid}{'  (open)' if mid in open_ones else '  (accepted)'}" for mid in survivors]
            surviving += open_ones
            stats.setdefault("mutation", {})[f] = dict(s, open=open_ones)

    report = "\n".join(rows)
    print(report)
    (args.out / "report.txt").write_text(report + "\n")
    (args.out / "summary.json").write_text(json.dumps(
        {n: {k: (len(v) if isinstance(v, set) else v) for k, v in s.items()} if n != "mutation" else s
         for n, s in stats.items()}, indent=1))
    bad = any(s.get("mismatch") for n, s in stats.items() if n != "mutation")
    return 1 if bad or open_gaps or surviving else 0


if __name__ == "__main__":
    sys.exit(main())

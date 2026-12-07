"""The proof of zelda-asm/c: runs every translated routine's C against the real routine on recorded game states.

    triforce job run --agent A --task T --subtask S --desc '...' --timeout 20m -- \
        .venv/bin/python scripts/asmc/prove.py [--cases 500] [--out target/asmc]

1. Reads the C: every function definition in zelda-asm/c/**/*.c named after a global label is a translated
   routine (and a target of the proof); every prototype in zelda-asm/c/zelda.h that is not is an external
   routine, every `extern const u8 Name[]` a ROM table. Checks each `Name  bank B $ADDR` citation in the folder
   against scripts/asmc/labels.tsv (labels.py: the addresses of the assembled tree).
2. Records: `tf asmc-record` plays the start states in triforce/states (shuffled) with random input and keeps
   up to --cases calls of each target, at most --per-state from one state (crates/tools/src/asmc.rs).
3. Builds the harness (harness.c) with the C files and the generated stubs (one per external routine:
   ext_call with its address and argument registers), target adapters and ROM tables, and runs it.
4. Prints per target: cases, agreements, mismatches, states, distinct paths (external calls and hardware
   accesses made), and every mismatch grouped by message; writes OUT/report.txt and OUT/summary.json.
Exit status 1 if any case mismatches.
"""

import argparse
import collections
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CDIR = ROOT / "zelda-asm/c"

TYPE = r"(void|u8|bool)"
DEF = re.compile(rf"^{TYPE}\s+([A-Z]\w*)\(([^)]*)\)\s*$")
PROTO = re.compile(rf"^{TYPE}\s+([A-Z]\w*)\(([^)]*)\);(.*)$")
TABLE = re.compile(r"^extern const u8 (\w+)\[\];")
CITE = re.compile(r"\b([A-Z]\w*)\s+bank (\d)(?: \(RAM\))? \$([0-9A-F]{4})\b")
ASMREF = re.compile(r"asm:([A-Za-z_]\w*)(?:@(\w+))?")
INLINED = re.compile(r"inlined here: asm:([A-Za-z_]\w*)")
RETURNS = re.compile(r"returns (!?)([ACXYZ])\b")
ABSORBED = ("Util_TableJump",)
ABSORBED_PREFIX = "Mmc1_SwitchBank"


def rom_path():
    env = os.environ.get("TRIFORCE_ROM")
    if env:
        return Path(env)
    shared = Path(os.environ.get("TRIFORCE_SHARED") or Path.home() / "triforce-shared")
    for p in (shared / "rom/zelda.nes", ROOT / "roms/zelda.nes"):
        if p.is_file():
            return p
    sys.exit("ROM not found (set TRIFORCE_ROM)")


class Labels:
    def __init__(self):
        self.rows = []
        for line in (HERE / "labels.tsv").read_text().split("\n")[1:]:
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
            sys.exit(f"{name}: no such label in labels.tsv (run scripts/asmc/labels.py after a rename)")
        return self.globals[name]

    def range_of(self, name):
        """(bank or 255, first, last) of a routine: up to the next global label in its bank and window
        (bank 1's RAM code $6C90-$7FFF, a switchable bank $8000-$BFFF, the fixed bank $C000-$FFFF)."""
        _, bank, addr, _, _ = self.get(name)
        top = 0x7FFF if addr < 0x8000 else 0xBFFF if addr < 0xC000 else 0xFFFF
        later = sorted(r[2] for r in self.rows if r[1] == bank and not r[4] and addr < r[2] <= top)
        last = (later[0] - 1) if later else top
        return [bank if 0x8000 <= addr < 0xC000 else 255, addr, last]

    def size_of(self, name):
        _, bank, _, offset, _ = self.get(name)
        later = sorted(r[3] for r in self.rows if r[1] == bank and not r[4] and r[3] > offset)
        return min((later[0] - offset) if later else 256, 256)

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
    """[(register, is_output)] of a parameter list; each parameter names its register in a comment after it:
    `u8 goriya_index /*X*/`, `u8 *shot_index /*Y*/` (a pointer is a register handed back)."""
    out = []
    for p in (q.strip() for q in text.split(",")):
        if p in ("", "void"):
            continue
        m = re.fullmatch(r"u8\s*(\*?)\s*\w+\s*/\*\s*([AXY])\s*\*/", p)
        if not m:
            sys.exit(f"parameter `{p}`: write the register that carries it after it (u8 goriya_index /*X*/)")
        out.append((m[2].lower(), bool(m[1])))
    return out


def read_c(labels):
    """Translated definitions, labels inlined in them, external prototypes and tables; checks every citation."""
    problems, translated, inlined = [], {}, set()
    files = sorted(CDIR.rglob("*.c")) + sorted(CDIR.glob("*.h"))
    for path in files:
        text = path.read_text()
        for no, line in enumerate(text.split("\n"), 1):
            for m in CITE.finditer(line):
                name, bank, addr = m[1], int(m[2]), int(m[3], 16)
                row = labels.globals.get(name)
                if not row or row[1] != bank or row[2] != addr:
                    problems.append(f"{path.relative_to(ROOT)}:{no}: {name} bank {bank} ${addr:04X} does not match "
                                    f"the label ({'missing' if not row else 'bank %d $%04X' % row[1:3]})")
            for m in ASMREF.finditer(line):
                if m[1] not in labels.globals or (m[2] and (m[1], m[2]) not in labels.cheap):
                    problems.append(f"{path.relative_to(ROOT)}:{no}: asm:{m[0][4:]} does not resolve")
            if path.suffix == ".c":
                d = DEF.match(line)
                if d and d[2] in labels.globals:
                    translated[d[2]] = (d[1], params(d[3]), "")
                inlined.update(m[1] for m in INLINED.finditer(line))
    externals, tables = {}, []
    for line in (CDIR / "zelda.h").read_text().split("\n"):
        p = PROTO.match(line)
        if p and p[2] not in translated and p[2] not in ("hw_read", "hw_write"):
            externals[p[2]] = (p[1], params(p[3]), p[4])
        t = TABLE.match(line)
        if t:
            tables.append(t[1])
    return translated, inlined, externals, tables, problems


def ret_code(rtype, note, outvar):
    """C expression of a stub's result from the registers out[5]."""
    m = RETURNS.search(note)
    if m:
        reg = m[2]
        expr = {"A": "r[0]", "X": "r[1]", "Y": "r[2]", "C": "(r[3] & 1)", "Z": "((r[3] >> 1) & 1)"}[reg]
        return f"!{expr}" if m[1] else expr
    return {"u8": "r[0]", "bool": "(r[3] & 1)"}.get(rtype)


def write_generated(out, labels, translated, externals, tables, targets):
    stubs = ['#include "harness.h"\n']
    for name, (rtype, ps, note) in externals.items():
        _, bank, addr, _, _ = labels.get(name)
        args = ", ".join((f"u8 *{r}" if ptr else f"u8 {r}") for r, ptr in ps) or "void"
        regs = {r: (r if not ptr else "-1") for r, ptr in ps}
        call = f'ext_call("{name}", 0x{addr:04X}, {bank}, {regs.get("a", "-1")}, {regs.get("x", "-1")}, ' \
               f'{regs.get("y", "-1")}, r)'
        body = [f"    u8 r[5];", f"    {call};"]
        for r, ptr in ps:
            if ptr:
                body.append(f"    *{r} = r[{'axy'.index(r)}];")
        if rtype != "void":
            body.append(f"    return {ret_code(rtype, note, None)};")
        stubs.append(f"{rtype} {name}({args})\n{{\n" + "\n".join(body) + "\n}\n")
    (out / "stubs.c").write_text("\n".join(stubs))

    rom = rom_path().read_bytes()[16:]
    tab = ['#include "zelda.h"\n']
    for name in tables:
        _, _, _, offset, _ = labels.get(name)
        data = rom[offset:offset + labels.size_of(name)]
        tab.append(f"const u8 {name}[{len(data)}] = {{{', '.join('0x%02X' % b for b in data)}}};")
    (out / "rom_tables.c").write_text("\n".join(tab) + "\n")

    tg = ['#include "harness.h"\n']
    names = []
    for i, name in enumerate(targets):
        rtype, ps, note = translated[name]
        lines = []
        args = []
        for r, ptr in ps:
            if ptr:
                lines.append(f"    u8 out_{r} = 0;")
                args.append(f"&out_{r}")
            else:
                args.append(r)
        call = f"{name}({', '.join(args)})"
        if rtype == "void":
            lines.append(f"    {call};")
        else:
            lines.append(f"    {rtype} res = {call};")
            if rtype == "u8":
                lines.append("    o->has_a = 1; o->a = res;")
            else:
                lines.append("    o->has_flag = 1; o->flag = 'C'; o->flag_value = res;")
        for r, ptr in ps:
            if ptr and r == "y":
                cond = "if (res) " if rtype == "bool" else ""
                lines.append(f"    {cond}{{ o->has_y = 1; o->y = out_y; }}")
        tg.append(f"static void t{i}(u8 a, u8 x, u8 y, Outcome *o)\n{{\n    (void)a; (void)x; (void)y; (void)o;\n"
                  + "\n".join(lines) + "\n}\n")
        names.append(name)
    tg.append("static void (*const run[])(u8, u8, u8, Outcome *) = {" + ", ".join(f"t{i}" for i in range(len(names)))
              + "};")
    tg.append("static const char *const names[] = {" + ", ".join(f'"{n}"' for n in names) + "};")
    tg.append("const char *target_name(int t) { return names[t]; }")
    tg.append("void run_target(int t, u8 a, u8 x, u8 y, Outcome *o) { run[t](a, x, y, o); }\n")
    (out / "targets.c").write_text("\n".join(tg))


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


def instructions(labels, name):
    """Addresses of the instructions of a routine (its label up to the next global label)."""
    _, first, last = labels.range_of(name)
    offset = labels.get(name)[3]
    rom = rom_path().read_bytes()[16:]
    out, pc = [], first
    while pc <= last:
        out.append(pc)
        pc += oplen(rom[offset + pc - first])
    return out


def build(out, cc):
    sources = [str(p) for p in sorted(CDIR.rglob("*.c"))]
    cmd = [cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Wno-unused-parameter", "-I", str(CDIR), "-I", str(HERE),
           "-o", str(out / "harness"), str(HERE / "harness.c"), str(out / "stubs.c"), str(out / "targets.c"),
           str(out / "rom_tables.c"), *sources]
    subprocess.run(cmd, check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", type=int, default=500, help="calls recorded per target at most")
    ap.add_argument("--per-state", type=int, default=3, help="calls per target from one start state at most")
    ap.add_argument("--frames", type=int, default=240, help="frames played from each start state")
    ap.add_argument("--step-every", type=int, default=3, help="single-step one frame in this many")
    ap.add_argument("--states", type=int, default=0, help="use only this many start states (0: all)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "target/asmc")
    ap.add_argument("--tf", type=Path, default=ROOT / "target/release/tf")
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
    ap.add_argument("--reuse", action="store_true", help="reuse OUT/cases.bin instead of recording")
    args = ap.parse_args(argv)

    labels = Labels()
    translated, inlined, externals, tables, problems = read_c(labels)
    if problems:
        print("\n".join(problems))
        return 1
    targets = sorted(translated, key=lambda n: (labels.get(n)[1], labels.get(n)[2]))
    args.out.mkdir(parents=True, exist_ok=True)
    write_generated(args.out, labels, translated, externals, tables, targets)
    build(args.out, args.cc)

    cases = args.out / "cases.bin"
    if not args.reuse:
        states = sorted(str(p) for p in (ROOT / "triforce/states").glob("*.state"))
        random.Random(args.seed).shuffle(states)
        if args.states:
            states = states[:args.states]
        absorbed = [n for n in labels.globals if n in ABSORBED or n.startswith(ABSORBED_PREFIX)]
        spec = {
            "states": states, "frames": args.frames, "step_every": args.step_every, "seed": args.seed,
            "targets": [{"bank": labels.get(n)[1], "addr": labels.get(n)[2], "max_cases": args.cases,
                         "max_per_state": args.per_state, "code": instructions(labels, n)} for n in targets],
            "translated": [labels.range_of(n) for n in targets + sorted(inlined)],
            "absorbed": [labels.range_of(n) for n in absorbed],
        }
        (args.out / "spec.json").write_text(json.dumps(spec, indent=1))
        subprocess.run([str(args.tf), "asmc-record", str(args.out / "spec.json"), "--out", str(cases)], check=True)

    run = subprocess.run([str(args.out / "harness"), str(cases)], check=True, capture_output=True, text=True)
    stats = {n: {"cases": 0, "agree": 0, "mismatch": 0, "states": set(), "paths": set()} for n in targets}
    fails = collections.defaultdict(list)
    named = lambda s: re.sub(r"\$([0-9A-F]{4})/(\d)", lambda m: labels.name_at(int(m[1], 16), int(m[2])), s)
    for line in run.stdout.split("\n"):
        parts = line.split(" ", 7)
        if len(parts) < 7:
            continue
        _, n, name, state, frame, status, path = parts[:7]
        s = stats[name]
        s["cases"] += 1
        s["states"].add(state)
        s["paths"].add(path)
        if status == "ok":
            s["agree"] += 1
        else:
            s["mismatch"] += 1
            fails[(name, named(parts[7]))].append(f"case {n} (state {state}, frame {frame})")
    covered = set()
    for per_target in json.loads((args.out / "cases.cover.json").read_text()):
        covered.update((b, pc) for b, pc in per_target)
    rows = [f"{'routine':40} {'cases':>6} {'agree':>6} {'mismatch':>8} {'states':>6} {'paths':>6} {'instructions run':>17}"]
    unrun = []
    for n in targets + sorted(inlined):
        code = instructions(labels, n)
        bank = labels.get(n)[1]
        ran = [pc for pc in code if (bank, pc) in covered or (not 0x8000 <= pc < 0xC000 and any(
            (b, pc) in covered for b in range(8)))]
        stats.setdefault(n, {"cases": 0, "agree": 0, "mismatch": 0, "states": set(), "paths": set()})
        stats[n]["instructions"], stats[n]["instructions_run"] = len(code), len(ran)
        s = stats[n]
        rows.append(f"{n:40} {s['cases']:6} {s['agree']:6} {s['mismatch']:8} {len(s['states']):6} {len(s['paths']):6} "
                    f"{len(ran):>8} of {len(code):<5}")
        unrun += [labels.where(pc, bank) for pc in code if pc not in ran]
    if unrun:
        rows.append(f"\nInstructions no case ran: {', '.join(unrun)}")
    for (name, msg), where in sorted(fails.items()):
        rows.append(f"\n{name}: {len(where)} x {msg}\n    {', '.join(where[:8])}")
    report = "\n".join(rows)
    print(report)
    (args.out / "report.txt").write_text(report + "\n")
    (args.out / "summary.json").write_text(json.dumps(
        {n: {k: (len(v) if isinstance(v, set) else v) for k, v in stats[n].items()} for n in stats}, indent=1))
    return 1 if any(s["mismatch"] for s in stats.values()) or any(not stats[n]["cases"] for n in targets) else 0


if __name__ == "__main__":
    sys.exit(main())

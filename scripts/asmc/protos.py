"""Writes zelda-asm/c/zelda.h whole: every routine's prototype from the ROM by register and flag liveness.

    python3 scripts/asmc/protos.py            writes zelda.h and regs.tsv, prints the summary and the pilot report
    python3 scripts/asmc/protos.py --check    writes nothing; exit 1 (first differing line) if zelda.h is not current

Inputs: the ROM ($TRIFORCE_ROM, else ~/triforce-shared/rom/zelda.nes), zelda-asm/tools/index/addresses.tsv (label
addresses and PRG offsets), zelda-asm/tools/index/symbols.tsv (kinds, files, summaries), the routine headers of
zelda-asm/asm (IN:/OUT: lines, for default parameter names) and zelda-asm/c/names.tsv (hand-kept names).
Outputs: zelda-asm/c/zelda.h, scripts/asmc/regs.tsv (name, inputs, outputs, x_preserved, opaque) and a
summary on stdout (opaque routines; the pilot routines' computed prototype beside their hand one).
Run it after a rename, a new label or a names.tsv change.

The analysis. Each global code label is decoded from the ROM into a control flow graph: branches both ways
(except the way a flag known there never takes: LDA #1 / BNE, SEC / BCS, BCC x / BCS y); JMP to the routine's
own code is an edge, to another global label (or a branch or fall into one) a tail call; JSR a call; RTS/RTI
the end. `JSR Util_TableJump` does not return: the table after it (up to the next label) lists tail calls. A
call from fixed or RAM code into $8000-$BFFF goes to the bank selected by `LDA #n / JSR Mmc1_SwitchBank*`
before it, else to the banks its callers run it with, else to every bank with a code label there. A call to an
unlabelled address is analysed as a hidden routine (`Parent@Cheap`). A branch, fall or JMP into another global
label made while the routine has bytes of its own on the stack is no tail call: that code is the routine's own
(Item_DrawObject's `PHA ... BCC Item_DrawObject_PopAndReturn`, which pulls the byte and returns). Such a label
that no call, jump or table reaches is part of that routine: `void Name(void);  /* part of Owner: never called */`
(its C an empty body saying so; the proof gives it no cases). `JMP (ind)`,
BRK, an unofficial opcode, an unbalanced stack (PLA of the return address, a push left at RTS) or a target that
cannot be decoded make a routine opaque: inputs A X Y, writes everything, outputs none.

Per routine, to a fixpoint over all routines: inputs = registers and flags (A X Y C Z N V) read before being
written on some path from the entry (through the callees' inputs; a PHA or PHP reads what it pushes only as
far as the PLA or PLP that pulls it hands it on); may-write; must-write (written on every path to a return).
Then outputs = may-write registers and flags that are live after some call of the routine (backward liveness
in each caller, the caller's own outputs live at its return; a tail call hands its caller's outputs on).
X preserved = X written on no path. A routine reached only through tables or vectors has no outputs.

The prototype: a C output -> `bool` (carry); else Z or N as the only flag output -> `bool ... /* returns Z */`;
else an A output -> `u8`; else a lone X or Y output -> `u8 ... /* returns X */`. Other outputs are pointer
parameters (`u8 *slot /*Y*/`, `bool *zero_out /*Z*/`) after the inputs (A, X, Y, then flags as
`bool carry_in /*C*/`). An output not written on every path to the return (must-write) is handed back
unchanged on some path, so its entry value is an input too: the return value then also takes it as an input
parameter, any other such output is one in-out pointer (`u8 *y /*Y in-out*/`, holding the entry value when the
routine starts). Such an input matters only at a call whose caller reads the register after it; elsewhere the
caller may pass anything (Program.passthrough_sites lists the calls where it matters; the proof compares it
there only). It is not carried back to the earlier writer of the register: making it live at every call would
turn 444 prototypes' left-over registers into outputs no caller reads (Dec 7). Z and N are left out when at
every return they describe a register handed back (LDA x / RTS: a caller's BEQ tests the u8). A routine that
may write X but hands it to no caller ends with
`/* clobbers X */`. Names: c/names.tsv (routine, slot, name; slot A X Y C Z N V for an input, *A *X *Y *C *Z
*N *V for an output, &A &X &Y &C &Z &N &V for an in-out (else its *R or R name), `ret` for the return value:
`!Z` inverts it, another value names it; `x_preserved_by_value` (name: why) = X is written but put back, as LDX
CurObjIndex does, so the routine counts as preserving it; `always_written` (`REG: why`) = REG is written on
every path though the analysis sees a path without the write, so it is no in-out); else the header's IN:/OUT:
line (`X = object slot` -> obj_index, `X = weapon object slot` -> weapon_index, a short lower-case noun -> that
noun); else a_in/x_in/y_in/carry_in, a_out/x_out/y_out/carry_out/zero_out, y_io/carry_io ...
"""

import argparse
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ZA = ROOT / "zelda-asm"
OUT_H = ZA / "c/zelda.h"
NAMES = ZA / "c/names.tsv"
REGS_TSV = HERE / "regs.tsv"

SLOTS = "AXYCZNV"
BIT = {r: 1 << i for i, r in enumerate(SLOTS)}
ALL = (1 << len(SLOTS)) - 1
FLAGS = BIT["C"] | BIT["Z"] | BIT["N"] | BIT["V"]
AXY = BIT["A"] | BIT["X"] | BIT["Y"]
AXY_LETTERS = "AXY"
RAM_CODE = (0x6C90, 0x7EFF)
TABLE_JUMP = "Util_TableJump"
SWITCH_BANK = "Mmc1_SwitchBank"
FLAG_WORD = {"C": "carry", "Z": "zero", "N": "negative", "V": "overflow"}

PILOT = ("Walker_Move", "Obj_MoveByQSpeed", "Goriya_Update", "Walker_SetInputDirAndTryThrowBoomerang", "Mode_Update",
         "Input_ReadControllers", "Input_ReadOneController", "Shooter_ShootIfWanted", "Shooter_ShootLimited",
         "Shooter_Shoot", "Obj_AddQSpeedToPosFrac", "Obj_SubQSpeedFromPosFrac", "Dir_GetOpposite", "Math_Abs",
         "Math_Negate", "Math_Add1ToInt16At0", "Math_AddToInt16At0", "Transfer_SendCurBuf", "Transfer_WriteRecord",
         "Transfer_WriteBuf")

# The hand prototypes of the pilot (zelda.h before this generator, Dec 7, and the mini-pilot's .c files), for the
# comparison report.
HAND = """
void Shove_Update(u8 obj_index /*X*/);
u8   Dir_GetOpposite(u8 dir /*A*/, u8 *dir_index /*Y*/);
void Link_CheckSlidingTileObjBlocking(void);
void Person_BlockLinkMovingUp(void);
void Warp_CheckSubroomExit(void);
u8   Room_BoundDir(u8 obj_index /*X*/);
void Doorway_CheckLink(void);
void Walker_CheckTileCollision(u8 walker_index /*X*/);
u8   Ladder_CheckAndDraw(void);  /* returns X */
bool Obj_AddQSpeedToPosFrac(u8 obj_index /*X*/);
bool Obj_SubQSpeedFromPosFrac(u8 obj_index /*X*/);
bool Obj_FindEmptyMonsterSlot(u8 *free_slot /*Y*/);  /* returns !Z */
void Obj_SetTypeAndClear(u8 obj_type /*A*/, u8 obj_index /*X*/);
void Mode0Demo_Update(void);
void Mode1Menu_Update(void);
void Mode2Load_Update(void);
void Mode3Unfurl_Update(void);
void Mode4Enter_UpdateEnterOrLeave(void);
void Mode5Play_Update(void);
void Mode7Scroll_Update(void);
void Mode8Continue_Update(void);
void ModeDSave_Update(void);
void ModeERegister_Update(void);
void ModeFEliminate_Update(void);
void Mode10Stairs_Update(void);
void Mode11Death_Update(void);
void Mode12EndLevel_Update(void);
void Mode13WinGame_Update(void);
void Walker_Move(u8 walker_index /*X*/);
void Obj_MoveByQSpeed(u8 obj_index /*X*/);
void Goriya_Update(u8 goriya_index /*X*/);
void Walker_SetInputDirAndTryThrowBoomerang(u8 walker_index /*X*/);
void Mode_Update(void);
void Input_ReadControllers(void);
u8   Input_ReadOneController(u8 compare_with /*A*/, u8 controller /*X*/);
bool Shooter_ShootIfWanted(u8 shot_type /*A*/, u8 shooter_index /*X*/, u8 *shot_index /*Y*/);
bool Shooter_ShootLimited(u8 *new_index /*Y*/);
bool Shooter_Shoot(u8 *new_index /*Y*/);
u8   Math_Abs(u8 value /*A*/, bool negative /*N*/);
u8   Math_Negate(u8 value /*A*/);
u8   Math_Add1ToInt16At0(void);
u8   Math_AddToInt16At0(u8 amount /*A*/);
void Transfer_SendCurBuf(void);
void Transfer_WriteRecord(u8 ppu_addr_hi /*A*/, u8 offset /*Y*/);
void Transfer_WriteBuf(void);
"""

HEAD = """\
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
"""

# ---- 6502 ----

OPCODES = """
ADC 69 imm 65 zp 75 zpx 6D abs 7D abx 79 aby 61 izx 71 izy
AND 29 imm 25 zp 35 zpx 2D abs 3D abx 39 aby 21 izx 31 izy
ASL 0A acc 06 zp 16 zpx 0E abs 1E abx
BCC 90 rel
BCS B0 rel
BEQ F0 rel
BIT 24 zp 2C abs
BMI 30 rel
BNE D0 rel
BPL 10 rel
BRK 00 imp
BVC 50 rel
BVS 70 rel
CLC 18 imp
CLD D8 imp
CLI 58 imp
CLV B8 imp
CMP C9 imm C5 zp D5 zpx CD abs DD abx D9 aby C1 izx D1 izy
CPX E0 imm E4 zp EC abs
CPY C0 imm C4 zp CC abs
DEC C6 zp D6 zpx CE abs DE abx
DEX CA imp
DEY 88 imp
EOR 49 imm 45 zp 55 zpx 4D abs 5D abx 59 aby 41 izx 51 izy
INC E6 zp F6 zpx EE abs FE abx
INX E8 imp
INY C8 imp
JMP 4C abs 6C ind
JSR 20 abs
LDA A9 imm A5 zp B5 zpx AD abs BD abx B9 aby A1 izx B1 izy
LDX A2 imm A6 zp B6 zpy AE abs BE aby
LDY A0 imm A4 zp B4 zpx AC abs BC abx
LSR 4A acc 46 zp 56 zpx 4E abs 5E abx
NOP EA imp
ORA 09 imm 05 zp 15 zpx 0D abs 1D abx 19 aby 01 izx 11 izy
PHA 48 imp
PHP 08 imp
PLA 68 imp
PLP 28 imp
ROL 2A acc 26 zp 36 zpx 2E abs 3E abx
ROR 6A acc 66 zp 76 zpx 6E abs 7E abx
RTI 40 imp
RTS 60 imp
SBC E9 imm E5 zp F5 zpx ED abs FD abx F9 aby E1 izx F1 izy
SEC 38 imp
SED F8 imp
SEI 78 imp
STA 85 zp 95 zpx 8D abs 9D abx 99 aby 81 izx 91 izy
STX 86 zp 96 zpy 8E abs
STY 84 zp 94 zpx 8C abs
TAX AA imp
TAY A8 imp
TSX BA imp
TXA 8A imp
TXS 9A imp
TYA 98 imp
"""
LENGTH = {"imp": 1, "acc": 1, "imm": 2, "zp": 2, "zpx": 2, "zpy": 2, "izx": 2, "izy": 2, "rel": 2,
          "abs": 3, "abx": 3, "aby": 3, "ind": 3}
INDEX_READ = {"zpx": "X", "abx": "X", "izx": "X", "zpy": "Y", "aby": "Y", "izy": "Y"}
# (reads, writes) of each mnemonic; the shifts on A ("acc") are below.
EFFECT = {
    "ADC": ("AC", "ACZNV"), "SBC": ("AC", "ACZNV"), "AND": ("A", "AZN"), "ORA": ("A", "AZN"), "EOR": ("A", "AZN"),
    "ASL": ("", "CZN"), "LSR": ("", "CZN"), "ROL": ("C", "CZN"), "ROR": ("C", "CZN"), "BIT": ("A", "ZNV"),
    "CMP": ("A", "CZN"), "CPX": ("X", "CZN"), "CPY": ("Y", "CZN"), "DEC": ("", "ZN"), "INC": ("", "ZN"),
    "DEX": ("X", "XZN"), "INX": ("X", "XZN"), "DEY": ("Y", "YZN"), "INY": ("Y", "YZN"),
    "LDA": ("", "AZN"), "LDX": ("", "XZN"), "LDY": ("", "YZN"), "STA": ("A", ""), "STX": ("X", ""), "STY": ("Y", ""),
    "TAX": ("A", "XZN"), "TAY": ("A", "YZN"), "TXA": ("X", "AZN"), "TYA": ("Y", "AZN"), "TSX": ("", "XZN"),
    "TXS": ("X", ""), "PHA": ("A", ""), "PLA": ("", "AZN"), "PHP": ("CZNV", ""), "PLP": ("", "CZNV"),
    "CLC": ("", "C"), "SEC": ("", "C"), "CLV": ("", "V"),
    "BCC": ("C", ""), "BCS": ("C", ""), "BEQ": ("Z", ""), "BNE": ("Z", ""), "BMI": ("N", ""), "BPL": ("N", ""),
    "BVC": ("V", ""), "BVS": ("V", ""),
}


def mask(regs):
    m = 0
    for r in regs:
        m |= BIT[r]
    return m


def letters(m):
    return "".join(r for r in SLOTS if m & BIT[r])


def opcode_table():
    table = {}
    for line in OPCODES.strip().split("\n"):
        mn, *rest = line.split()
        for code, mode in zip(rest[::2], rest[1::2]):
            table[int(code, 16)] = (mn, mode)
    return table


OPS = opcode_table()


def effect(mn, mode):
    reads, writes = EFFECT.get(mn, ("", ""))
    if mode == "acc":
        reads, writes = reads + "A", writes + "A"
    return mask(reads + INDEX_READ.get(mode, "")), mask(writes)


# ---- inputs ----

def rom_path():
    env = os.environ.get("TRIFORCE_ROM")
    path = Path(env) if env else Path.home() / "triforce-shared/rom/zelda.nes"
    if not path.is_file():
        sys.exit(f"{path}: ROM not found (set TRIFORCE_ROM)")
    return path


def read_tsv(path):
    lines = path.read_text().split("\n")
    head = lines[0].split("\t")
    return [dict(zip(head, line.split("\t"))) for line in lines[1:] if line.strip()]


def space_of(bank, addr):
    """Address space of code: 'F' the fixed bank, 'R' bank 1's code in RAM, a bank number for $8000-$BFFF."""
    if addr >= 0xC000:
        return "F"
    if addr >= 0x8000:
        return bank
    return "R"


class Rom:
    def __init__(self, addresses):
        data = rom_path().read_bytes()
        self.prg = data[16:16 + 8 * 0x4000]
        deltas = {int(r["offset"]) - int(r["address"][1:], 16) for r in addresses
                  if r["bank"] == "1" and RAM_CODE[0] <= int(r["address"][1:], 16) <= RAM_CODE[1]}
        if len(deltas) != 1:
            sys.exit(f"addresses.tsv: bank 1's RAM code has no single ROM offset ({sorted(deltas)})")
        self.ram_delta = deltas.pop()

    def byte(self, space, addr):
        if space == "F" and 0xC000 <= addr <= 0xFFFF:
            return self.prg[7 * 0x4000 + addr - 0xC000]
        if space == "R" and RAM_CODE[0] <= addr <= RAM_CODE[1]:
            return self.prg[self.ram_delta + addr]
        if isinstance(space, int) and 0x8000 <= addr <= 0xBFFF:
            return self.prg[space * 0x4000 + addr - 0x8000]
        return None

    def word(self, space, addr):
        lo, hi = self.byte(space, addr), self.byte(space, addr + 1)
        return None if lo is None or hi is None else lo | hi << 8


class Labels:
    def __init__(self):
        self.addresses = read_tsv(ZA / "tools/index/addresses.tsv")
        self.symbols = {r["name"]: r for r in read_tsv(ZA / "tools/index/symbols.tsv")}
        self.globals = {}      # name -> (space, addr, bank)
        self.at = {}           # (space, addr) -> global name
        self.cheap_at = {}     # (space, addr) -> Parent@Name
        self.label_addrs = {}  # space -> sorted addresses of every label
        for r in self.addresses:
            bank, addr = int(r["bank"]), int(r["address"][1:], 16)
            key = (space_of(bank, addr), addr)
            self.label_addrs.setdefault(key[0], set()).add(addr)
            if r["parent"]:
                self.cheap_at.setdefault(key, f"{r['parent']}{r['name']}")
            else:
                self.globals[r["name"]] = (key[0], addr, bank)
                self.at.setdefault(key, r["name"])
        self.label_addrs = {s: sorted(a) for s, a in self.label_addrs.items()}
        self.code = [n for n, s in self.symbols.items() if s["kind"] == "code"]
        missing = [n for n in self.code if n not in self.globals]
        if missing:
            sys.exit(f"code labels missing from addresses.tsv: {', '.join(missing[:5])}")
        self.code_set = set(self.code)

    def kind_at(self, key):
        name = self.at.get(key)
        return (self.symbols.get(name) or {}).get("kind") if name else None

    def next_label(self, space, addr):
        for a in self.label_addrs.get(space, ()):
            if a > addr:
                return a
        return None

    def name_of(self, key):
        """Name of a code address: its global label, `Parent@Cheap`, or `Parent+$n`."""
        if key in self.at:
            return self.at[key]
        if key in self.cheap_at:
            return self.cheap_at[key]
        space, addr = key
        best = max((a for (s, a) in self.at if s == space and a <= addr), default=None)
        return f"{self.at[(space, best)]}+${addr - best:X}" if best is not None else f"${addr:04X}"


# ---- control flow ----

class Node:
    __slots__ = ("kind", "text", "mn", "imm", "reads", "writes", "zreg", "succ", "raw", "callees", "banks", "push",
                 "note")

    def __init__(self, kind, text="", reads=0, writes=0, succ=(), raw=(), mn="", imm=None):
        self.kind = kind        # op call tail table exit opaque (text: the reason)
        self.text = text
        self.mn = mn
        self.imm = imm          # the operand of an immediate instruction
        self.reads = reads
        self.writes = writes
        self.zreg = zero_mirror(mn, imm) if writes & BIT["Z"] else None
        self.succ = list(succ)
        self.raw = list(raw)    # raw target addresses (call, tail, table: [Util_TableJump, targets...])
        self.callees = []       # resolved routine keys, per raw target: list of keys
        self.banks = []         # the bank selected at this call, per raw target
        self.push = 1 if mn in ("PHA", "PHP") else -1 if mn in ("PLA", "PLP") else 0
        self.note = None


# Registers whose value Z and N describe after an instruction that writes them.
MIRROR = {"LDA": "A", "PLA": "A", "AND": "A", "ORA": "A", "EOR": "A", "ADC": "A", "SBC": "A",
          "LDX": "X", "INX": "X", "DEX": "X", "TSX": "X", "LDY": "Y", "INY": "Y", "DEY": "Y",
          "TAX": "AX", "TXA": "AX", "TAY": "AY", "TYA": "AY"}
COMPARE_ZERO = {"CMP": "A", "CPX": "X", "CPY": "Y"}
BRANCH = {"BCC": ("C", 0), "BCS": ("C", 1), "BEQ": ("Z", 1), "BNE": ("Z", 0), "BMI": ("N", 1), "BPL": ("N", 0),
          "BVC": ("V", 0), "BVS": ("V", 1)}


def zero_mirror(mn, imm):
    if mn in MIRROR:
        return frozenset(MIRROR[mn])
    if mn in ("ASL", "LSR", "ROL", "ROR") and imm == "acc":
        return frozenset("A")
    if mn in COMPARE_ZERO and imm == 0:
        return frozenset(COMPARE_ZERO[mn])
    return frozenset()


def flags_set(n):
    """{flag: value} an instruction leaves known."""
    if n.mn in ("LDA", "LDX", "LDY") and isinstance(n.imm, int):
        return {"Z": int(n.imm == 0), "N": int(n.imm >= 0x80)}
    return {"CLC": {"C": 0}, "SEC": {"C": 1}, "CLV": {"V": 0}}.get(n.mn, {})


class Routine:
    def __init__(self, key, name, is_global):
        self.key, self.name, self.is_global = key, name, is_global
        self.space, self.entry = key
        self.nodes = {}
        self.order = []
        self.opaque = []        # reasons
        self.notes = []
        self.inputs = self.may = self.outputs = 0
        self.must = ALL
        self.mirror = frozenset(AXY_LETTERS)
        self.exit_bank = "E"
        self.entry_banks = set()
        self.stack_anomalies = []
        self.through = set()    # global code labels its flow runs into as its own code (its bytes on the stack)
        self.pulls, self.unsure = {}, set()
        self.out_sites = {}     # slot -> [(caller, address)]


class Program:
    def __init__(self, labels, rom):
        self.labels, self.rom = labels, rom
        self.routines = {}
        utj = labels.globals[TABLE_JUMP]
        self.utj_key = (utj[0], utj[1])
        for name in labels.code:
            space, addr, _ = labels.globals[name]
            self.routine((space, addr), name)

    def routine(self, key, name=None):
        r = self.routines.get(key)
        if r is None:
            r = Routine(key, name or self.labels.name_of(key), key in self.labels.at)
            self.routines[key] = r
            self.build(r)
        return r

    def target(self, r, addr):
        """(space, addr) of a jump or call target from routine r; space None when it needs the selected bank."""
        if 0x8000 <= addr < 0xC000:
            return (r.space if isinstance(r.space, int) else None, addr)
        return ("F" if addr >= 0xC000 else "R", addr)

    def build(self, r):
        rom, labels, table_jump = self.rom, self.labels, r.key == self.utj_key
        work, nodes, runs = [r.key], r.nodes, {}

        def successor(key):
            if key != r.key and labels.kind_at(key) == "code" and key not in r.through:
                tid = ("tail",) + key
                if tid not in nodes:
                    nodes[tid] = Node("tail", f"-> {labels.at[key]}", raw=[key[1]])
                return tid
            if key != r.key and labels.kind_at(key) == "data":
                runs[key] = f"runs into data label {labels.at[key]}"
            work.append(key)
            return key

        while work:
            key = work.pop()
            if key in nodes:
                continue
            space, addr = key
            op = rom.byte(space, addr)
            if op is None:
                nodes[key] = Node("opaque", f"reaches ${addr:04X}, outside decodable code")
                continue
            if op not in OPS:
                nodes[key] = Node("opaque", f"unofficial opcode ${op:02X} at ${addr:04X}")
                continue
            mn, mode = OPS[op]
            size = LENGTH[mode]
            operand = rom.byte(space, addr + 1) if size == 2 else rom.word(space, addr + 1) if size == 3 else 0
            nxt = (space, addr + size)
            text = f"${addr:04X} {mn}"
            if mode == "rel":
                dest = (space, (addr + 2 + (operand - 256 if operand >= 128 else operand)) & 0xFFFF)
                reads, _ = effect(mn, mode)
                nodes[key] = Node("op", text, reads, 0, [successor(nxt), successor(dest)], mn=mn)
            elif mn == "JMP" and mode == "abs":
                dest = self.target(r, operand)
                if dest[0] is None or (dest[0] != space and dest not in labels.at):
                    nodes[key] = Node("tail", text, raw=[operand])
                else:
                    nodes[key] = Node("op", text, succ=[successor(dest)], mn=mn)
            elif mn == "JMP":
                nodes[key] = Node("exit", text) if table_jump else \
                    Node("opaque", f"JMP (${operand:04X}) at ${addr:04X}")
            elif mn == "JSR":
                if self.target(r, operand) == self.utj_key:
                    start = addr + 3
                    end = labels.next_label(space, start) or start
                    raw = [operand]
                    for a in range(start, end - 1, 2):
                        w = rom.word(space, a)
                        if w is None:
                            break
                        spaces = [self.target(r, w)[0]] if self.target(r, w)[0] is not None else range(7)
                        if not any((s, w) in labels.at or (s, w) in labels.cheap_at for s in spaces):
                            # unlabelled code after the table (an anonymous `:` label) ends it
                            runs[key] = f"table after ${addr:04X} ends at ${a:04X} (${w:04X} is no label)"
                            break
                        raw.append(w)
                    nodes[key] = Node("table", text, raw=raw) if len(raw) > 1 else \
                        Node("opaque", f"table after JSR {TABLE_JUMP} at ${addr:04X} not found")
                else:
                    nodes[key] = Node("call", text, succ=[successor(nxt)], raw=[operand])
            elif mn in ("RTS", "RTI"):
                nodes[key] = Node("exit", text)
            elif mn == "BRK":
                nodes[key] = Node("opaque", f"BRK at ${addr:04X}")
            else:
                reads, writes = effect(mn, mode)
                imm = operand if mode == "imm" else mode
                nodes[key] = Node("op", text, reads, writes, [successor(nxt)], mn=mn, imm=imm)
        for key, note in runs.items():
            nodes[key].note = note
        self.prune(r)
        r.order = sorted(nodes, key=lambda k: (k[-1], len(k)))
        r.opaque = sorted({n.text for n in nodes.values() if n.kind == "opaque"})
        r.notes = sorted({n.note for n in nodes.values() if n.note})

    def prune(self, r):
        """Drops the branch direction a known flag never takes (LDA #1 / BNE, SEC / BCS, BCC x / BCS y), then the
        code only that direction reached (often data after an always-taken branch)."""
        nodes = r.nodes
        while True:
            preds = {}
            for k, n in nodes.items():
                for s in n.succ:
                    preds.setdefault(s, []).append(k)

            def known(key, flag, seen):
                p = preds.get(key, [])
                if len(p) != 1 or key == r.key or p[0] in seen:
                    return None
                n = nodes[p[0]]
                if n.kind != "op":
                    return None
                if n.mn in BRANCH and len(set(n.succ)) == 2:
                    f, taken = BRANCH[n.mn]
                    if f == flag:
                        return taken if key == n.succ[1] else 1 - taken
                elif flag in flags_set(n):
                    return flags_set(n)[flag]
                elif n.writes & BIT[flag]:
                    return None
                return known(p[0], flag, seen | {p[0]})

            changed = False
            for k, n in nodes.items():
                if n.kind == "op" and n.mn in BRANCH and len(n.succ) == 2:
                    flag, taken = BRANCH[n.mn]
                    v = known(k, flag, {k})
                    if v is not None:
                        n.succ = [n.succ[1] if v == taken else n.succ[0]]
                        changed = True
            if not changed:
                break
        reach, work = set(), [r.key]
        while work:
            k = work.pop()
            if k not in reach:
                reach.add(k)
                work.extend(nodes[k].succ)
        for k in list(nodes):
            if k not in reach:
                del nodes[k]

    # ---- banks: which bank a call into $8000-$BFFF reaches ----

    def resolve(self, r, raw, bank):
        """Routine keys a raw target reaches with `bank` selected ('E': as at entry, '?': unknown)."""
        space, addr = self.target(r, raw)
        if space is not None:
            return [self.routine((space, addr)).key] if self.rom.byte(space, addr) is not None else []
        if bank == "E":
            banks = sorted(b for b in r.entry_banks if b is not None)
            if not banks or None in r.entry_banks:
                bank = "?"
        else:
            banks = [bank] if isinstance(bank, int) else []
        if bank == "?":
            banks = [b for b in range(7) if (b, addr) in self.labels.at and self.labels.kind_at((b, addr)) == "code"]
            if not banks:
                banks = [b for b in range(7) if (b, addr) in self.labels.cheap_at]
            if len(banks) > 1:
                r.notes.append(f"call to ${addr:04X} with the bank unknown: banks {banks}")
        return [self.routine((b, addr)).key for b in banks]

    def bank_pass(self):
        """Forward pass over each routine: stack depth, the bank selected, A when constant; resolves calls."""
        for rounds in range(60):
            changed = False
            for r in list(self.routines.values()):
                before = ([n.callees for n in r.nodes.values()], r.exit_bank, set(r.entry_banks))
                self.forward(r)
                for n in r.nodes.values():
                    for keys, bank in zip(n.callees, n.banks):
                        for k in keys:
                            c = self.routines[k]
                            if not isinstance(c.space, int):
                                add = ({bank} if isinstance(bank, int) else
                                       set(r.entry_banks) if bank == "E" and not isinstance(r.space, int) else
                                       {r.space} if bank == "E" else {None})
                                if not add <= c.entry_banks:
                                    c.entry_banks |= add
                                    changed = True
                if before != ([n.callees for n in r.nodes.values()], r.exit_bank, r.entry_banks):
                    changed = True
            if not changed:
                return rounds
        print("warning: bank pass did not settle", file=sys.stderr)
        return rounds

    def forward(self, r):
        """Stack contents (which PHA/PHP pushed each byte), the bank selected and A when constant, per instruction;
        resolves calls; pairs each PLA/PLP with the push it pulls (r.pulls: push -> pulls; r.unsure: pushes
        pulled from more than one place or never). Flow into a global label with bytes of its own on the stack
        makes that label's code the routine's own (r.through): the routine is built again and run again."""
        start = ((), r.space if isinstance(r.space, int) else "E", None)
        state = {r.key: start}
        work = [r.key]
        exits = []
        anomalies, into = set(), set()
        pulls, unsure = {}, set()
        while work:
            key = work.pop()
            n = r.nodes[key]
            stack, bank, aval = state[key]
            outs = None
            if n.kind == "op":
                if n.push > 0:
                    stack = stack + (key,)
                elif n.push < 0:
                    if not stack:
                        if r.key != self.utj_key:
                            anomalies.add(f"pulls its return address ({n.text})")
                    elif stack[-1] == "?":
                        stack = stack[:-1]
                    else:
                        pulls.setdefault(stack[-1], set()).add(key)
                        stack = stack[:-1]
                if n.writes & BIT["A"]:
                    aval = n.imm if n.mn == "LDA" and isinstance(n.imm, int) else None
                outs = (stack, bank, aval)
            elif n.kind in ("call", "tail", "table"):
                if n.kind == "table":
                    keys = [[self.utj_key]] + [self.resolve(r, t, bank) for t in n.raw[1:]]
                else:
                    keys = [self.resolve(r, t, bank) for t in n.raw]
                if any(not k for k in keys):
                    anomalies.add(f"call target cannot be resolved ({n.text})")
                n.callees = keys
                n.banks = [bank] * len(keys)
                after = None
                for k in (keys[1:] if n.kind == "table" else keys):
                    for c in k:
                        name = self.routines[c].name
                        e = (aval if aval is not None else "?") if name.startswith(SWITCH_BANK) else \
                            self.routines[c].exit_bank
                        b = bank if e == "E" else e
                        after = b if after in (None, b) else "?"
                after = bank if after is None else after
                if n.kind == "call":
                    outs = (stack, after, None)
                else:
                    if stack and r.key != self.utj_key and key[0] == "tail":
                        into.add(key[1:])
                    elif stack and r.key != self.utj_key:
                        anomalies.add(f"tail call with {len(stack)} byte(s) of its own on the stack ({n.text})")
                    exits.append(after)
            elif n.kind == "exit":
                if stack and r.key != self.utj_key:
                    anomalies.add(f"returns with {len(stack)} byte(s) of its own on the stack ({n.text})")
                exits.append(bank)
            if outs is None:
                continue
            for s in n.succ:
                old = state.get(s)
                if old is None:
                    new = outs
                else:
                    if len(old[0]) != len(outs[0]):
                        anomalies.add(f"stack depth differs where paths join ({r.nodes[s].text})")
                        merged = old[0]
                    else:
                        merged = tuple(a if a == b else "?" for a, b in zip(old[0], outs[0]))
                        unsure.update(x for a, b in zip(old[0], outs[0]) if a != b for x in (a, b) if x != "?")
                    new = (merged, old[1] if old[1] == outs[1] else "?", old[2] if old[2] == outs[2] else None)
                if new != old:
                    state[s] = new
                    work.append(s)
        r.stack_anomalies = sorted(anomalies)
        r.pulls = pulls
        r.unsure = unsure
        e = None
        for b in exits:
            e = b if e in (None, b) else "?"
        if isinstance(r.space, int) and e == r.space:
            e = "E"
        r.exit_bank = e if e is not None else "E"
        if into - r.through:
            r.through |= into
            r.nodes = {}
            self.build(r)
            self.forward(r)

    def finish_opaque(self):
        for r in self.routines.values():
            r.opaque = sorted(set(r.opaque) | set(r.stack_anomalies))

    def owned(self):
        """{label key: owner name}: the global labels no call, jump or table reaches that another routine's flow
        runs through (Routine.through). Execution passing over such a label is no call; the label is part of its
        owner (Save_FileBChecksums: save file B's checksums, inside ModeBCave_Init_Sub7_EnterCave's PHA ... PLA)."""
        reached = set()
        for r in self.routines.values():
            for n in r.nodes.values():
                for keys in n.callees:
                    reached.update(keys)
        return {k: r.name for r in self.routines.values() for k in r.through if k not in reached}

    # ---- registers ----

    def apply_names_override(self, r, x_by_value):
        if r.name in x_by_value:
            r.may &= ~BIT["X"]
            r.must &= ~BIT["X"]

    def liveness(self, r, exit_live):
        """live_in of every node, given what is live at the routine's returns. A PHA or PHP reads what it pushes
        only as far as its PLA or PLP hands it on to something live (PHP / PLP around flags it does not use)."""
        R = self.routines
        live = {k: 0 for k in r.order}
        changed = True
        while changed:
            changed = False
            for k in reversed(r.order):
                n = r.nodes[k]
                out = 0
                for s in n.succ:
                    out |= live[s]
                if n.kind == "op":
                    reads = n.reads
                    if n.imm == "acc" and n.mn in ("ROL", "ROR") and not out & (BIT["A"] | BIT["Z"] | BIT["N"]):
                        reads &= ~BIT["C"]      # the carry goes only into A (TAX / ROR / TXA: a shift into C)
                    if n.push > 0 and k in r.pulls and k not in r.unsure:
                        need, flags_only = 0, True
                        for q in r.pulls[k]:
                            pull = r.nodes[q]
                            for s in pull.succ:
                                need |= live[s] & pull.writes
                            flags_only &= pull.mn == "PLP"
                        reads = (need & FLAGS) if n.mn == "PHP" and flags_only else n.reads if need else 0
                    v = reads | (out & ~n.writes)
                elif n.kind == "call":
                    v = 0
                    for c in n.callees[0]:
                        v |= R[c].inputs | (out & ~R[c].must)
                elif n.kind == "tail":
                    v = 0
                    for c in n.callees[0]:
                        v |= R[c].inputs | (exit_live & ~R[c].must)
                elif n.kind == "table":
                    after = 0
                    for keys in n.callees[1:]:
                        for c in keys:
                            after |= R[c].inputs | (exit_live & ~R[c].must)
                    u = R[self.utj_key]
                    v = u.inputs | (after & ~u.must)
                elif n.kind == "exit":
                    v = exit_live
                else:
                    v = ALL
                if v != live[k]:
                    live[k] = v
                    changed = True
        return live

    def summaries(self, x_by_value):
        R = self.routines
        for r in R.values():
            if r.opaque:
                r.inputs, r.may, r.must = AXY, ALL, 0
            else:
                r.inputs, r.may, r.must = 0, 0, ALL
            self.apply_names_override(r, x_by_value)
        for rounds in range(200):
            changed = False
            for r in R.values():
                if r.opaque:
                    continue
                may, must = 0, ALL
                done = {k: None for k in r.order}
                done[r.key] = 0
                work = [r.key]
                while work:
                    k = work.pop()
                    n, have = r.nodes[k], done[k]
                    if n.kind == "op":
                        may |= n.writes
                        out = have | n.writes
                    elif n.kind == "call":
                        cm = ALL
                        for c in n.callees[0]:
                            may |= R[c].may
                            cm &= R[c].must
                        out = have | cm
                    else:
                        if n.kind in ("tail", "table"):
                            cm = ALL
                            for keys in n.callees[1:] if n.kind == "table" else n.callees:
                                for c in keys:
                                    may |= R[c].may
                                    cm &= R[c].must
                            if n.kind == "table":
                                may |= R[self.utj_key].may
                                cm |= R[self.utj_key].must
                            must &= have | cm
                        elif n.kind == "exit":
                            must &= have
                        continue
                    for s in n.succ:
                        new = out if done[s] is None else done[s] & out
                        if new != done[s]:
                            done[s] = new
                            work.append(s)
                inputs = self.liveness(r, 0)[r.key]
                old = (r.inputs, r.may, r.must)
                r.inputs, r.may, r.must = inputs, may, must
                self.apply_names_override(r, x_by_value)
                if (r.inputs, r.may, r.must) != old:
                    changed = True
            if not changed:
                return rounds
        print("warning: register summaries did not settle", file=sys.stderr)
        return rounds

    def mirrors(self):
        """The registers whose value Z and N describe at every return of each routine (LDA x / RTS: A; CPY #0 /
        RTS: Y), so a caller's BEQ after the call tests that register."""
        R = self.routines
        none = frozenset()
        for r in R.values():
            r.mirror = none if r.opaque else frozenset(AXY_LETTERS)

        def after(c, state):
            c = R[c]
            if c.may & BIT["Z"]:
                return c.mirror
            return frozenset(x for x in state if not c.may & BIT[x])

        for rounds in range(200):
            changed = False
            for r in R.values():
                if r.opaque:
                    continue
                state, work, result = {r.key: none}, [r.key], None
                while work:
                    k = work.pop()
                    n, have = r.nodes[k], state[k]
                    if n.kind == "op":
                        out = have if n.zreg is None else n.zreg
                    elif n.kind == "call":
                        out = frozenset(AXY_LETTERS)
                        for c in n.callees[0]:
                            out &= after(c, have)
                    elif n.kind in ("tail", "table", "exit"):
                        out = have if n.kind == "exit" else frozenset(AXY_LETTERS)
                        if n.kind == "table":
                            have = after(self.utj_key, have)
                        for keys in n.callees[1:] if n.kind == "table" else n.callees:
                            for c in keys:
                                out &= after(c, have)
                        result = out if result is None else result & out
                        continue
                    else:
                        continue
                    for s in n.succ:
                        new = out if s not in state else state[s] & out
                        if new != state.get(s):
                            state[s] = new
                            work.append(s)
                result = frozenset(AXY_LETTERS) if result is None else result
                if result != r.mirror:
                    r.mirror = result
                    changed = True
            if not changed:
                return rounds
        print("warning: mirrors did not settle", file=sys.stderr)
        return rounds

    def outputs(self):
        R = self.routines
        for r in R.values():
            r.outputs, r.out_sites = 0, {}

        def give(c, bits, caller, where):
            c = R[c]
            if c.opaque:
                return False
            bits &= c.may
            for s in letters(bits):
                sites = c.out_sites.setdefault(s, [])
                if len(sites) < 3 and (caller, where) not in sites:
                    sites.append((caller, where))
            if bits & ~c.outputs:
                c.outputs |= bits
                return True
            return False

        for rounds in range(200):
            changed = False
            for r in R.values():
                live = self.liveness(r, r.outputs)
                for k in r.order:
                    n = r.nodes[k]
                    if n.kind == "call":
                        out = 0
                        for s in n.succ:
                            out |= live[s]
                        for c in n.callees[0]:
                            changed |= give(c, out, r.name, n.text)
                    elif n.kind == "tail":
                        for c in n.callees[0]:
                            changed |= give(c, r.outputs, r.name, n.text + " (tail call)")
                    elif n.kind == "table":
                        after = 0
                        for keys in n.callees[1:]:
                            for c in keys:
                                after |= R[c].inputs | (r.outputs & ~R[c].must)
                                changed |= give(c, r.outputs, r.name, n.text + " (table)")
                        changed |= give(self.utj_key, after, r.name, n.text)
            if not changed:
                return rounds
        print("warning: outputs did not settle", file=sys.stderr)
        return rounds

    def passthrough_sites(self, names):
        """{callee name: (only, {(bank or 255, return address): live})} for the routines with inputs that are
        inputs only because a path hands them back unchanged (`only`: passthrough, not read). Such an input
        matters at a call only when the caller reads the register after the call (`live` at that call's return
        address, the JSR's address + 2; bank 255 for fixed and RAM code); elsewhere any value is right, as the
        liveness has it (a register handed back is live before the call only when live after it). A tail call or
        a table entry returns to its caller's caller: its sites are the calls of the routine that jumped (and
        theirs, up a chain of tail calls). A routine no JSR reaches (a vector, the NMI) gives the return address
        None, live as its outputs: every call checks those."""
        R = self.routines
        into = {}        # callee key: [(site or ("via", jumping routine key), live after)]
        for r in R.values():
            if r.opaque:
                continue
            live = self.liveness(r, r.outputs)
            for k in r.order:
                n = r.nodes[k]
                if n.kind == "call":
                    after = 0
                    for s in n.succ:
                        after |= live[s]
                    for c in n.callees[0]:
                        into.setdefault(c, []).append(((k[0] if isinstance(k[0], int) else 255, k[1] + 2), after))
                elif n.kind in ("tail", "table"):
                    for ks in n.callees[1:] if n.kind == "table" else n.callees:
                        for c in ks:
                            into.setdefault(c, []).append((("via", r.key), None))

        def resolve(key, only, seen):
            found = {}
            entries = into.get(key)
            if not entries:
                found[None] = only & R[key].outputs
            for site, after in entries or ():
                if site[0] == "via":
                    if site[1] not in seen:
                        for s, m in resolve(site[1], only, seen | {site[1]}).items():
                            found[s] = found.get(s, 0) | m
                else:
                    found[site] = found.get(site, 0) | (only & after)
            return found

        sites = {}
        for c in R.values():
            only = 0 if c.opaque or not c.is_global else passthrough(c, names) & ~c.inputs
            if only:
                sites[c.name] = (only, resolve(c.key, only, {c.key}))
        return sites

    # ---- explanations ----

    def why_input(self, r, slot):
        """The first instruction or callee that reads `slot` while it still holds the routine's input."""
        b = BIT[slot]
        live = self.liveness(r, 0)
        seen, work = set(), [r.key]
        while work:
            k = work.pop(0)
            if k in seen or not live.get(k, 0) & b:
                continue
            seen.add(k)
            n = r.nodes[k]
            if n.kind == "op" and n.reads & b:
                return f"{self.labels.name_of(k[-2:])}: {n.text} reads it"
            if n.kind in ("call", "tail", "table"):
                for keys in n.callees:
                    for c in keys:
                        if self.routines[c].inputs & b:
                            return f"{n.text}: {self.routines[c].name} reads it"
            if n.kind == "opaque":
                return f"{n.text}: opaque"
            work.extend(n.succ)
        return "?"

    def why_write(self, r, slot):
        b = BIT[slot]
        for k in r.order:
            n = r.nodes[k]
            if n.kind == "op" and n.writes & b:
                return n.text
            for keys in n.callees:
                for c in keys:
                    if self.routines[c].may & b:
                        return f"{n.text} via {self.routines[c].name}"
        return "?"


# ---- names and prototypes ----

C_WORDS = {"auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else", "enum",
           "extern", "float", "for", "goto", "if", "inline", "int", "long", "register", "return", "short",
           "signed", "sizeof", "static", "struct", "switch", "typedef", "union", "unsigned", "void", "volatile",
           "while", "bool", "true", "false", "u8", "u16", "s8"}


def read_names():
    names, x_by_value = {}, set()
    if not NAMES.is_file():
        return names, x_by_value
    for no, line in enumerate(NAMES.read_text().split("\n"), 1):
        if not line.strip() or line.startswith("#") or line.startswith("routine\t"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            sys.exit(f"{NAMES}:{no}: want routine<TAB>slot<TAB>name")
        routine, slot, value = parts
        if slot == "x_preserved_by_value":
            x_by_value.add(routine)
        elif slot == "always_written":
            m = re.match(r"([AXYCZNV]):\s*\S", value)
            if not m:
                sys.exit(f"{NAMES}:{no}: always_written wants `REG: why` (A: the loop loads it at least once)")
            names[(routine, slot)] = names.get((routine, slot), 0) | BIT[m[1]]
        elif slot in ("ret",) or slot.lstrip("*&") in SLOTS and len(slot.lstrip("*&")) == 1:
            names[(routine, slot)] = value
        else:
            sys.exit(f"{NAMES}:{no}: unknown slot `{slot}`")
    return names, x_by_value


HEADER_KEY = re.compile(r"^;\s{0,3}([A-Z]{2,}):\s*(.*)$")
INLINE_IN = re.compile(r"\b(IN|OUT):\s*(.*)$")


def header_regs(labels, name):
    """{'IN': {reg: description}, 'OUT': {...}} from the comment block above a label."""
    sym = labels.symbols[name]
    path = ZA / sym["file"]
    cache = header_regs.cache
    if path not in cache:
        cache[path] = path.read_text().split("\n") if path.is_file() else []
    lines = cache[path]
    i = int(sym["line"]) - 2
    block = []
    while i >= 0 and lines[i].startswith(";"):
        block.append(lines[i])
        i -= 1
    block.reverse()
    found, key = {"IN": "", "OUT": ""}, None
    for line in block:
        m = HEADER_KEY.match(line)
        if m:
            key = m[1] if m[1] in found else None
            if key:
                found[key] += " " + m[2]
            continue
        m = INLINE_IN.search(line)
        if m:
            key = m[1]
            found[key] += " " + m[2]
        elif key and re.match(r"^;\s{4,}\S", line):
            found[key] += " " + line[1:].strip()
        else:
            key = None
    out = {}
    for k, text in found.items():
        regs = {}
        for clause in text.split(";"):
            m = re.match(r"^\s*([AXY])\s*=\s*(.+?)\s*$", clause)
            if m and m[1] not in regs:
                regs[m[1]] = m[2]
        out[k] = regs
    return out


header_regs.cache = {}


def name_from(desc):
    d = re.split(r"[(,:;=.]| or | if | when | for ", desc)[0].strip()
    d = re.sub(r"'s\b", "", d)
    words = d.split()
    while words and words[0].lower() in ("the", "a", "an"):
        words = words[1:]
    if words and words[0][0].isupper() and words[0][1:].islower():
        words[0] = words[0].lower()
    if not words or not all(re.fullmatch(r"[a-z][a-z0-9]*", w) for w in words):
        return None
    if words[-1] == "slot":
        stem = words[:-2] if words[-2:-1] == ["object"] else words[:-1]
        return f"{stem[-1] if stem else 'obj'}_index"
    if len(words) > 3:
        return None
    name = "_".join(words)
    return None if name in C_WORDS else name


def default_name(slot, out, header):
    reg = slot.lstrip("*")
    desc = header["OUT" if out else "IN"].get(reg)
    name = name_from(desc) if desc else None
    if name:
        return name
    if reg in "AXY":
        return f"{reg.lower()}_{'out' if out else 'in'}"
    return f"{FLAG_WORD[reg]}_{'out' if out else 'in'}"


def proto_outputs(r, names):
    """The outputs a prototype shows: Z and N are left out when at every return they describe a register handed
    back (a BEQ after the call tests the register), unless names.tsv names the return value."""
    outputs = r.outputs
    if outputs & (BIT["Z"] | BIT["N"]) and not names.get((r.name, "ret")) and any(outputs & BIT[x] for x in r.mirror):
        outputs &= ~(BIT["Z"] | BIT["N"])
    return outputs


def passthrough(r, names):
    """The outputs a path to the return leaves unwritten (not must-written, not `always_written` in names.tsv):
    handed back unchanged there, so their entry values are inputs of the prototype (in-out, or an input beside
    the return value)."""
    return proto_outputs(r, names) & ~r.must & ~names.get((r.name, "always_written"), 0)


class Proto:
    def __init__(self, r, names, header, part_of=None):
        name, inputs, outputs = r.name, r.inputs, proto_outputs(r, names)
        self.part_of = part_of
        override = names.get((name, "ret"))
        self.name = name
        self.inputs, self.outputs = inputs, outputs
        self.clobbers_x = bool(r.may & BIT["X"]) and not outputs & BIT["X"]
        flags_out = outputs & FLAGS
        ret = ("C" if outputs & BIT["C"] else
               "Z" if flags_out == BIT["Z"] else "N" if flags_out == BIT["N"] else
               "A" if outputs & BIT["A"] else
               "X" if outputs == BIT["X"] else "Y" if outputs == BIT["Y"] else None)
        invert, ret_name = False, None
        if override:
            m = re.fullmatch(r"(!?)([AXYCZNV])", override)
            if m:
                if outputs & BIT[m[2]]:
                    ret, invert = m[2], bool(m[1])
                else:
                    print(f"warning: names.tsv: {name} ret {override}: {m[2]} is not an output", file=sys.stderr)
            else:
                ret_name = override
        self.ret, self.invert, self.ret_name = ret, invert, ret_name
        # An output not written on every path to the return is handed back unchanged on some path: its entry
        # value is an input too. The return value takes it as an input parameter; any other such output is one
        # in-out pointer parameter (`u8 *y /*Y in-out*/`), holding the entry value when the routine starts.
        # names.tsv `always_written` says the analysis missed a write on every path (a loop that runs once).
        passthru = passthrough(r, names)
        if ret and passthru & BIT[ret]:
            inputs |= BIT[ret]
        inout = passthru & ~(BIT[ret] if ret else 0)
        self.inputs = inputs
        used = set()

        def pick(slot, kind):
            reg = slot.lstrip("*&")
            tried = [f"&{reg}", f"*{reg}", reg] if kind == "inout" else [slot]
            n = next((names[(name, s)] for s in tried if (name, s) in names), None)
            if n is None:
                header_out = default_name(reg, True, header)
                n = (default_name(reg, kind == "out", header) if kind != "inout" else
                     header_out if not header_out.endswith("_out") else default_name(reg, False, header))
                if kind == "inout" and n.endswith(("_in", "_out")):
                    n = n.rsplit("_", 1)[0] + "_io"
            if n in used:
                n = f"{n}_out" if kind == "out" and f"{n}_out" not in used else f"{n}_{reg.lower()}"
            used.add(n)
            return n

        for (routine, slot), _ in names.items():
            if routine == name and slot not in ("ret", "always_written"):
                reg = slot.lstrip("*&")
                ok = (inout & BIT[reg] if slot.startswith("&") else
                      outputs & BIT[reg] and reg != ret if slot.startswith("*") else
                      (inputs | inout) & BIT[reg])
                if not ok:
                    what = {"&": "n in-out", "*": "n output"}.get(slot[0], "n input")
                    print(f"warning: names.tsv: {name} {slot} is not a{what} parameter", file=sys.stderr)
        self.params = []
        for s in SLOTS:
            if inputs & BIT[s] and not inout & BIT[s]:
                self.params.append(("u8" if s in "AXY" else "bool", pick(s, "in"), s, "in"))
        for s in SLOTS:
            if outputs & BIT[s] and s != ret:
                kind = "inout" if inout & BIT[s] else "out"
                self.params.append(("u8" if s in "AXY" else "bool", pick(("&" if kind == "inout" else "*") + s, kind),
                                    s, kind))

    def text(self):
        if self.part_of:
            return f"void {self.name}(void);  /* part of {self.part_of}: never called */"
        rtype = "void" if not self.ret else "bool" if self.ret in "CZNV" else "u8"
        ps = ", ".join(f"{t} {'' if kind == 'in' else '*'}{n} /*{r}{' in-out' if kind == 'inout' else ''}*/"
                       for t, n, r, kind in self.params) or "void"
        line = f"{rtype:<4} {self.name}({ps});"
        default = {"u8": "A", "bool": "C"}.get(rtype)
        notes = []
        if self.ret and (self.invert or self.ret != default or self.ret_name):
            notes.append(f"returns {'!' if self.invert else ''}{self.ret}{': ' + self.ret_name if self.ret_name else ''}")
        if self.clobbers_x:
            notes.append("clobbers X")
        return line + (f"  /* {'; '.join(notes)} */" if notes else "")


PROTO = re.compile(r"^(void|u8|bool)\s+([A-Z]\w*)\(([^)]*)\);(.*)$")


def parse_proto(line):
    """(name, inputs, outputs) slot sets of a prototype line, in the Contract format."""
    m = PROTO.match(line.strip())
    if not m:
        return None
    ins, outs = set(), set()
    for p in (q.strip() for q in m[3].split(",")):
        if p in ("", "void"):
            continue
        q = re.fullmatch(r"(u8|bool)\s*(\*?)\s*[a-z_]\w*\s*/\*\s*([AXYCZNV])( in-out)?\s*\*/", p)
        if not q:
            return None
        (outs if q[2] else ins).add(q[3])
        if q[4]:
            ins.add(q[3])
    r = re.search(r"returns (!?)([AXYCZNV])\b", m[4])
    if r:
        outs.add(r[2])
    elif m[1] == "u8":
        outs.add("A")
    elif m[1] == "bool":
        outs.add("C")
    return m[2], ins, outs


def comment(head, text, width=112):
    """A C comment of `head` (kept whole) and `text`, wrapped to `width` columns."""
    lines, line = [], "/* " + head
    for w in text.replace("*/", "* /").split():
        if len(line) + 1 + len(w) > width - 3 and line != " *":
            lines.append(line)
            line = " *"
        line += " " + w
    lines.append(line + " */")
    return lines


# ---- output ----

def topic_files():
    files = []
    for bank in range(8):
        text = (ZA / f"asm/bank{bank}.asm").read_text()
        files += [f"asm/{m}" for m in re.findall(r'^\.INCLUDE\s+"(bank\d/[^"]+\.asm)"', text, re.M)]
    return files


def cite(labels, name):
    space, addr, bank = labels.globals[name]
    return f"asm:{name}  bank {bank}{' (RAM)' if space == 'R' else ''} ${addr:04X}"


def render(labels, prog, protos):
    out = [HEAD]
    by_file = {}
    for name, sym in labels.symbols.items():
        if sym["kind"] in ("code", "data"):
            by_file.setdefault(sym["file"], []).append(name)
    files = topic_files()
    files += sorted(set(by_file) - set(files))
    for f in files:
        names = sorted(by_file.get(f, []), key=lambda n: int(labels.symbols[n]["line"]))
        if not names:
            continue
        out.append(f"\n/* ---- {f[4:-4]} ---- */\n")
        for name in names:
            if labels.symbols[name]["kind"] != "code":
                continue
            out.append("\n".join(comment(f"{cite(labels, name)}.", labels.symbols[name]["summary"])) + "\n")
            out.append(protos[name].text() + "\n")
        data = [n for n in names if labels.symbols[n]["kind"] == "data"]
        if data:
            out.append("\n")
        for name in data:
            _, addr, _ = labels.globals[name]
            summary = labels.symbols[name]["summary"].replace("*/", "* /")
            out.append(f"#define {name} (&MEM[0x{addr:04X}])  /* {cite(labels, name)}; {summary} */\n")
    out.append("\n#endif\n")
    return "".join(out)


def report(labels, prog, protos):
    hand = {}
    for line in HAND.strip().split("\n"):
        p = parse_proto(line)
        hand[p[0]] = (line, p)
    R = prog.routines
    keys = {r.name: r.key for r in R.values() if r.is_global}
    names = []
    for p in PILOT:
        if p not in names:
            names.append(p)
        for n in R[keys[p]].nodes.values():
            for ks in n.callees[1:] if n.kind == "table" else n.callees:
                for k in ks:
                    c = R[k].name
                    if c not in names and R[k].is_global:
                        names.append(c)
    print("\nPilot routines and their callees: computed prototype, hand prototype (zelda.h of Dec 7), differences")
    for name in names:
        r = R[keys[name]]
        computed = protos[name].text()
        print(f"\n  {name}{'  [opaque: ' + '; '.join(r.opaque) + ']' if r.opaque else ''}")
        print(f"    computed: {computed}")
        if name not in hand:
            print("    hand:     (none: not declared before)")
            continue
        print(f"    hand:     {hand[name][0].strip()}")
        _, hin, hout = hand[name][1]
        _, cin, cout = parse_proto(computed)
        for s in sorted(cin - hin, key=SLOTS.index):
            print(f"    + input {s}: {prog.why_input(r, s)}")
        for s in sorted(hin - cin, key=SLOTS.index):
            print(f"    - input {s}: written before any read on every path")
        for s in sorted(cout - hout, key=SLOTS.index):
            sites = "; ".join(f"{c} at {w}" for c, w in r.out_sites.get(s, []))
            print(f"    + output {s}: written ({prog.why_write(r, s)}), live after {sites}")
        for s in sorted(hout - cout, key=SLOTS.index):
            why = ("never written" if not r.may & BIT[s] else
                   f"read after a call but describes {'/'.join(sorted(r.mirror))}, handed back"
                   if r.outputs & BIT[s] else "no caller reads it after the call")
            print(f"    - output {s}: {why}")
        if protos[name].clobbers_x:
            print(f"    clobbers X: written ({prog.why_write(r, 'X')}), read by no caller after the call")
        if hand[name][0].split()[0] != computed.split()[0] and not (cin ^ hin or cout ^ hout):
            print("    (same registers; the return value is chosen differently)")


def analyse():
    """(labels, program, names, rounds): the whole analysis, for main and for the proof (prove.py reads
    `Program.passthrough_sites` from it)."""
    labels = Labels()
    rom = Rom(labels.addresses)
    names, x_by_value = read_names()
    prog = Program(labels, rom)
    rounds = {"banks": prog.bank_pass()}
    prog.finish_opaque()
    rounds["summaries"] = prog.summaries(x_by_value)
    rounds["flags"] = prog.mirrors()
    rounds["outputs"] = prog.outputs()
    return labels, prog, names, rounds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 (showing the first differing line) when c/zelda.h is not current")
    args = ap.parse_args(argv)
    labels, prog, names, rounds = analyse()
    used = set()
    for r in prog.routines.values():
        for n in r.nodes.values():
            for ks in n.callees:
                used.update(ks)

    protos = {}
    owned = prog.owned()
    for name in labels.code:
        space, addr, _ = labels.globals[name]
        protos[name] = Proto(prog.routines[(space, addr)], names, header_regs(labels, name), owned.get((space, addr)))
    text = render(labels, prog, protos)
    if args.check:
        old = OUT_H.read_text().split("\n") if OUT_H.is_file() else []
        new = text.split("\n")
        for no, (a, b) in enumerate(zip(old + [None] * len(new), new + [None] * len(old)), 1):
            if a != b:
                print(f"{OUT_H.relative_to(ROOT)}:{no}: not current (run scripts/asmc/protos.py)\n"
                      f"  file:      {a if a is not None else '(end of file)'}\n"
                      f"  generated: {b if b is not None else '(end of file)'}")
                return 1
        print(f"{OUT_H.relative_to(ROOT)}: current")
        return 0
    OUT_H.write_text(text)

    rows = ["name\tinputs\toutputs\tx_preserved\topaque"]
    for name in labels.code:
        space, addr, _ = labels.globals[name]
        r = prog.routines[(space, addr)]
        rows.append(f"{name}\t{letters(r.inputs) or '-'}\t{letters(r.outputs) or '-'}\t"
                    f"{'no' if r.may & BIT['X'] else 'yes'}\t{'; '.join(r.opaque)}")
    REGS_TSV.write_text("\n".join(rows) + "\n")

    hidden = [r for r in prog.routines.values() if not r.is_global and r.key in used]
    print(f"{OUT_H.relative_to(ROOT)}, {REGS_TSV.relative_to(ROOT)}: written")
    print(f"routines analysed: {len(labels.code)} code labels + {len(hidden)} hidden entries (rounds: "
          f"{', '.join(f'{k} {v}' for k, v in rounds.items())})")
    for kind, rs in (("code labels", [prog.routines[labels.globals[n][:2]] for n in labels.code]),
                     ("hidden entries", hidden)):
        opaque = [r for r in rs if r.opaque]
        print(f"opaque {kind}: {len(opaque)}")
        for r in opaque:
            print(f"  {r.name}: {'; '.join(r.opaque)}")
    notes = sorted({(r.name, n) for r in prog.routines.values() if r.is_global or r.key in used for n in r.notes})
    if notes:
        print(f"notes: {len(notes)}")
        for name, n in notes:
            print(f"  {name}: {n}")
    report(labels, prog, protos)
    return 0


if __name__ == "__main__":
    sys.exit(main())

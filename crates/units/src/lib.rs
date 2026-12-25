//! Writes `crates/zcore/src/units/`, the Rust zcore runs in place of the game's own instructions (`zcore::units`),
//! from the ROM and the disassembly's index of labels. A crate of its own, without zcore, so that it still builds
//! when what it wrote does not.
//!
//! - **What is code** comes from `zelda-asm/tools/index/addresses.tsv` (every code label, the targets of the jump tables
//!   among them) followed through every branch, jump and call. It only decides what gets a unit: a unit is the
//!   translation of the bytes at its address, so a label missing here costs speed and a table taken for code costs a
//!   unit nobody runs, never a wrong result.
//! - **A unit** is the straight run of instructions from an entry (a label, a branch's target, a call's return, the
//!   instruction after one a unit leaves to the interpreter) to the next entry, jump or such an instruction.
//! - **What a unit never holds** is left to the interpreter ([`Work::Leave`]): anything but plain memory and the few
//!   chip accesses `zcore::units` has a helper for.

use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub mod opcodes;

use opcodes::{Instr, Mode, official};

/// The code the game keeps in cartridge RAM: where it runs, and where bank 1 holds it (asm:Bank_CopyCommonCodeToRam).
const RAM_CODE: std::ops::Range<u32> = 0x6C90..0x7F00;
const RAM_CODE_ROM: u32 = 0x6500;
/// Pops its return address and jumps through the table that follows the call: nothing after a call of it is code.
const TABLE_JUMP: &str = "Util_TableJump";

/// Where code lies: a bank switched in at `$8000` (0-6), the fixed bank (7), or cartridge RAM.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Space {
    Bank(u32),
    Fixed,
    Ram,
}

impl Space {
    const ALL: [Space; 9] = [
        Space::Bank(0), Space::Bank(1), Space::Bank(2), Space::Bank(3), Space::Bank(4), Space::Bank(5), Space::Bank(6),
        Space::Fixed, Space::Ram,
    ];

    fn module(self) -> String {
        match self {
            Space::Bank(b) => format!("bank{b}"),
            Space::Fixed => "bank7".into(),
            Space::Ram => "ram".into(),
        }
    }

    fn holds(self, pc: u32) -> bool {
        match self {
            Space::Bank(_) => (0x8000..0xC000).contains(&pc),
            // Up to the vectors.
            Space::Fixed => (0xC000..0xFFFA).contains(&pc),
            Space::Ram => RAM_CODE.contains(&pc),
        }
    }

    /// The byte of the PRG image at `pc`.
    fn offset(self, pc: u32) -> usize {
        (match self {
            Space::Bank(b) => b * 0x4000 + pc - 0x8000,
            Space::Fixed => 7 * 0x4000 + pc - 0xC000,
            Space::Ram => RAM_CODE_ROM + pc - RAM_CODE.start,
        }) as usize
    }

    /// Where a jump from here to `pc` lands, when that is known now: `$8000-$BFFF` from outside is whatever bank is in,
    /// and cartridge RAM from outside holds the code only as long as nobody has written it.
    fn target(self, pc: u32) -> Option<Space> {
        match pc {
            0xC000.. => Some(Space::Fixed),
            0x8000.. => matches!(self, Space::Bank(_)).then_some(self),
            _ => (self == Space::Ram && RAM_CODE.contains(&pc)).then_some(self),
        }
    }
}

type Loc = (Space, u32);

/// What a unit is, for the tests that run it.
#[derive(Clone, Debug)]
pub struct Unit {
    pub space: Space,
    /// The address of its first instruction and the one after its last.
    pub pc: u32,
    pub end: u32,
    /// The cycles it asks for.
    pub need: u32,
    /// Where it goes on: the targets of its branches and jumps, and its end. A return, or a jump through a pointer, is
    /// `None`.
    pub exits: BTreeSet<Option<u32>>,
    /// The instructions it hands over when their address, or where they go on, turns out to be no plain memory, or
    /// their value more than a bank's bit.
    pub refusals: BTreeSet<u32>,
    /// Its instructions.
    pub bytes: Vec<u8>,
}

/// Which memory a run of addresses is, when all of it is one kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mem {
    /// Work RAM and its mirrors.
    Wram,
    PrgRam,
    /// Cartridge RAM, some of it the code's.
    PrgRamCode,
    /// ROM at this offset of the image.
    Rom(u32),
    /// ROM in whatever bank is in.
    RomNow,
    Chip,
    /// More than one of them.
    Mixed,
}

struct Op {
    pc: u32,
    instr: Instr,
    mode: Mode,
    cycles: u32,
    len: u32,
    /// The bytes after the opcode, as a number.
    arg: u32,
}

impl Op {
    fn next(&self) -> u32 {
        self.pc + self.len
    }

    /// A relative branch's target.
    fn branch(&self) -> u32 {
        self.next().wrapping_add_signed(i32::from(self.arg as u8 as i8)) & 0xFFFF
    }

    fn text(&self) -> String {
        let name = format!("{:?}", self.instr);
        let arg = self.arg;
        match self.mode {
            Mode::Imp => name,
            Mode::Acc => format!("{name} A"),
            Mode::Imm => format!("{name} #${arg:02X}"),
            Mode::Rel => format!("{name} ${:04X}", self.branch()),
            Mode::Zp => format!("{name} ${arg:02X}"),
            Mode::ZpX => format!("{name} ${arg:02X},X"),
            Mode::ZpY => format!("{name} ${arg:02X},Y"),
            Mode::IndX => format!("{name} (${arg:02X},X)"),
            Mode::IndY => format!("{name} (${arg:02X}),Y"),
            Mode::Abs => format!("{name} ${arg:04X}"),
            Mode::AbsX => format!("{name} ${arg:04X},X"),
            Mode::AbsY => format!("{name} ${arg:04X},Y"),
            Mode::Ind => format!("{name} (${arg:04X})"),
        }
    }
}

/// What a unit does with an instruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Work {
    /// Its own work, on memory alone.
    Plain,
    /// Its own work through a helper that spends the access's cycle on the machine; the unit ends after it.
    Chip,
    /// A bit for the board's bank register, which the next instruction of the same unit must follow.
    Board,
    /// The interpreter runs it.
    Leave,
}

pub struct Units {
    prg: Vec<u8>,
    names: BTreeMap<Loc, Vec<String>>,
    /// Every address an instruction starts at that a unit may start at.
    entries: BTreeSet<Loc>,
    /// Every instruction the labels reach.
    instructions: BTreeSet<Loc>,
    table_jump: u32,
}

fn stores(i: Instr) -> bool {
    matches!(i, Instr::STA | Instr::STX | Instr::STY)
}

fn modifies(op: &Op) -> bool {
    op.mode != Mode::Acc
        && matches!(op.instr, Instr::ASL | Instr::LSR | Instr::ROL | Instr::ROR | Instr::INC | Instr::DEC)
}

impl Units {
    pub fn read(root: &Path, prg: &[u8]) -> Result<Units> {
        ensure!(prg.len() == 0x2_0000, "a PRG image of {} bytes", prg.len());
        let index = root.join("zelda-asm/tools/index");
        let table = |name: &str| -> Result<Vec<Vec<String>>> {
            let path = index.join(name);
            let text = std::fs::read_to_string(&path).with_context(|| path.display().to_string())?;
            Ok(text.lines().skip(1).map(|l| l.split('\t').map(str::to_owned).collect()).collect())
        };
        let data: BTreeSet<String> =
            table("symbols.tsv")?.into_iter().filter(|r| r[1] == "data").map(|r| r[0].clone()).collect();
        let mut names: BTreeMap<Loc, Vec<String>> = BTreeMap::new();
        let mut table_jump = None;
        for row in table("addresses.tsv")? {
            let [name, bank, address, _, parent] = &row[..] else { bail!("addresses.tsv: {row:?}") };
            let bank: u32 = bank.parse()?;
            let pc = u32::from_str_radix(address.trim_start_matches('$'), 16)?;
            let space = match pc {
                0xC000.. => Space::Fixed,
                0x8000.. => Space::Bank(bank),
                _ => Space::Ram,
            };
            if name == TABLE_JUMP {
                table_jump = Some(pc);
            }
            if !data.contains(name) && space.holds(pc) {
                names.entry((space, pc)).or_default().push(format!("{parent}{name}"));
            }
        }
        let mut units = Units {
            prg: prg.to_vec(),
            entries: BTreeSet::new(),
            instructions: BTreeSet::new(),
            names,
            table_jump: table_jump.context("addresses.tsv has no Util_TableJump")?,
        };
        units.follow();
        Ok(units)
    }

    fn op(&self, (space, pc): Loc) -> Op {
        let at = |i: u32| self.prg.get(space.offset(pc) + i as usize).copied().unwrap_or(0);
        let (instr, mode, cycles) = official(at(0)).unwrap_or((Instr::Other, Mode::Imp, 0));
        let len = match mode {
            Mode::Imp | Mode::Acc => 1,
            Mode::Abs | Mode::Ind | Mode::AbsX | Mode::AbsY => 3,
            _ => 2,
        };
        let arg = match len {
            1 => 0,
            2 => u32::from(at(1)),
            _ => u32::from(at(1)) | u32::from(at(2)) << 8,
        };
        Op { pc, instr, mode, cycles, len, arg }
    }

    /// The kind of memory at `from..=to` (CPU addresses, `to` past `$FFFF` when an index wraps) for code in `space`.
    fn mem(space: Space, from: u32, to: u32) -> Mem {
        if to < 0x2000 {
            Mem::Wram
        } else if from >= 0x2000 && to < 0x6000 {
            Mem::Chip
        } else if from >= 0x6000 && to < 0x8000 {
            if to < RAM_CODE.start || from >= RAM_CODE.end { Mem::PrgRam } else { Mem::PrgRamCode }
        } else if from >= 0x8000 && to < 0xC000 {
            match space {
                Space::Bank(b) => Mem::Rom(b * 0x4000 + from - 0x8000),
                _ => Mem::RomNow,
            }
        } else if from >= 0xC000 && to < 0x1_0000 {
            Mem::Rom(7 * 0x4000 + from - 0xC000)
        } else {
            Mem::Mixed
        }
    }

    /// The memory `op` reaches, over every value of its index register.
    fn reach(space: Space, op: &Op) -> Option<Mem> {
        match op.mode {
            Mode::Abs if !matches!(op.instr, Instr::JMP | Instr::JSR) => Some(Self::mem(space, op.arg, op.arg)),
            Mode::AbsX | Mode::AbsY => Some(Self::mem(space, op.arg, op.arg + 0xFF)),
            _ => None,
        }
    }

    fn work(space: Space, op: &Op) -> Work {
        use Instr::*;
        if matches!(op.instr, Other | BRK | RTI) {
            return Work::Leave;
        }
        if op.instr == JMP {
            // The wait for the next frame is the interpreter's (`Bus::skip_idle_loop`), and a pointer is read from RAM.
            let ok = if op.mode == Mode::Ind { op.arg < 0x2000 } else { op.arg != op.pc };
            return if ok { Work::Plain } else { Work::Leave };
        }
        let writes = stores(op.instr) || modifies(op);
        match Self::reach(space, op) {
            Some(Mem::Chip) if modifies(op) || (writes && op.mode != Mode::Abs) => Work::Leave,
            Some(Mem::Chip) => Work::Chip,
            Some(Mem::Rom(_) | Mem::RomNow) if writes => {
                let bank_register = op.arg >= 0xE000 && op.mode == Mode::Abs && stores(op.instr);
                // A bank that switches itself out would go on in another.
                if bank_register && !matches!(space, Space::Bank(_)) { Work::Board } else { Work::Leave }
            }
            Some(Mem::PrgRamCode) if writes && op.mode == Mode::Abs => Work::Leave,
            Some(Mem::PrgRamCode | Mem::Mixed) if modifies(op) => Work::Leave,
            _ => Work::Plain,
        }
    }

    /// Nothing runs on past it.
    fn ends(&self, op: &Op) -> bool {
        matches!(op.instr, Instr::JMP | Instr::RTS | Instr::RTI | Instr::BRK | Instr::Other)
            || (op.instr == Instr::JSR && op.arg == self.table_jump)
    }

    /// Every instruction the labels reach, and with them the entries.
    fn follow(&mut self) {
        let mut seen: BTreeSet<Loc> = BTreeSet::new();
        let mut todo: Vec<Loc> = self.names.keys().copied().collect();
        self.entries.extend(&todo);
        while let Some((space, mut pc)) = todo.pop() {
            while space.holds(pc) && seen.insert((space, pc)) {
                let op = self.op((space, pc));
                if op.instr == Instr::Other {
                    break;
                }
                assert!(space.holds(op.next() - 1), "${pc:04X} runs over the end of {space:?}");
                let next = self.op((space, op.next()));
                let ends = self.ends(&op);
                let mut to = |pc: u32| {
                    if let Some(s) = space.target(pc).filter(|s| s.holds(pc)) {
                        self.entries.insert((s, pc));
                        todo.push((s, pc));
                    }
                };
                match op.instr {
                    _ if op.mode == Mode::Rel => to(op.branch()),
                    Instr::JSR => {
                        to(op.arg);
                        if op.arg != self.table_jump {
                            to(op.next());
                        }
                    }
                    Instr::JMP if op.mode == Mode::Abs => to(op.arg),
                    _ => (),
                }
                if ends {
                    break;
                }
                match Self::work(space, &op) {
                    Work::Chip | Work::Leave => to(op.next()),
                    // A bit for the board waits for an instruction of its own unit: with none, it is no unit's.
                    Work::Board if !Self::sure(space, &next) => to(op.next()),
                    Work::Board | Work::Plain => (),
                }
                pc = op.next();
            }
        }
        self.instructions = seen;
        self.drop_the_interpreters();
    }

    /// Makes a unit of every instruction instead, for the proof that each is right by itself (`write-each`).
    pub fn each_instruction(&mut self) {
        self.entries = self.instructions.clone();
        self.drop_the_interpreters();
    }

    /// An entry the interpreter has to start with is none.
    fn drop_the_interpreters(&mut self) {
        let entries = std::mem::take(&mut self.entries);
        self.entries = entries.into_iter().filter(|&l| l.0.holds(l.1)).collect();
        let start: Vec<Loc> = self.entries.iter().copied().filter(|&l| self.leaves(l)).collect();
        for l in start {
            self.entries.remove(&l);
        }
    }

    /// The unit at `loc` would start with an instruction for the interpreter.
    fn leaves(&self, loc: Loc) -> bool {
        let op = self.op(loc);
        match Self::work(loc.0, &op) {
            Work::Leave => true,
            Work::Board => !self.board_goes_on(loc.0, &op),
            _ => false,
        }
    }

    /// The instruction after a bit for the board is in the same unit and never handed over.
    fn board_goes_on(&self, space: Space, op: &Op) -> bool {
        let next = (space, op.next());
        space.holds(next.1) && !self.entries.contains(&next) && Self::sure(space, &self.op(next))
    }

    /// A unit that reaches `op` does it, whatever the registers hold.
    fn sure(space: Space, op: &Op) -> bool {
        Self::work(space, op) == Work::Plain
            && !matches!(op.mode, Mode::IndX | Mode::IndY)
            && !matches!(Self::reach(space, op), Some(Mem::Mixed | Mem::PrgRamCode))
    }

    /// Every unit, in the order of their numbers.
    pub fn list(&self) -> Result<Vec<Unit>> {
        self.entries.iter().map(|&(space, pc)| Ok(self.write(space, pc)?.1)).collect()
    }

    /// The files of `crates/zcore/src/units/`, by name.
    pub fn files(&self) -> Result<BTreeMap<String, String>> {
        let mut files = BTreeMap::new();
        for space in Space::ALL {
            files.insert(format!("{}.rs", space.module()), self.module(space)?);
        }
        files.insert("index.rs".into(), self.index());
        Ok(files)
    }

    fn of(&self, space: Space) -> impl Iterator<Item = u32> + '_ {
        self.entries.iter().filter(move |l| l.0 == space).map(|l| l.1)
    }

    fn index(&self) -> String {
        let mut out = String::from(HEADER);
        out.push_str("use super::Unit;\n\n/// Every unit; its number is its place here plus one (0 is none).\n");
        let _ = writeln!(out, "pub(super) const LIST: [Unit; {}] = [", self.entries.len());
        for (space, pc) in &self.entries {
            let _ = writeln!(out, "    super::{}::u{pc:04x},", space.module());
        }
        out.push_str("];\n");
        let mut number = 0;
        for space in Space::ALL {
            let pcs: Vec<u32> = self.of(space).collect();
            let _ = writeln!(out, "\n/// The addresses of units {} to {}, `{}`.", number + 1, number + pcs.len(), space.module());
            let _ = writeln!(out, "pub(super) const {}: (u16, [u16; {}]) = ({number}, [", space.module().to_uppercase(), pcs.len());
            for row in pcs.chunks(16) {
                let row: Vec<String> = row.iter().map(|pc| format!("0x{pc:04X}")).collect();
                let _ = writeln!(out, "    {},", row.join(", "));
            }
            out.push_str("]);\n");
            number += pcs.len();
        }
        out
    }

    fn module(&self, space: Space) -> Result<String> {
        let mut out = String::from(HEADER);
        out.push_str("use super::*;\n");
        for pc in self.of(space) {
            out.push_str(&self.write(space, pc).with_context(|| format!("{} ${pc:04X}", space.module()))?.0);
        }
        Ok(out)
    }

    /// The text of the unit at `start`, and what it is.
    fn write(&self, space: Space, start: u32) -> Result<(String, Unit)> {
        let mut e = Emit {
            units: self,
            space,
            start,
            body: String::new(),
            spent: 0,
            extra: 0,
            need: 0,
            exits: BTreeSet::new(),
            refusals: BTreeSet::new(),
            n: false,
            c: false,
            v: false,
        };
        let mut pc = start;
        loop {
            let op = self.op((space, pc));
            let work = match Self::work(space, &op) {
                Work::Board if !self.board_goes_on(space, &op) => Work::Leave,
                w => w,
            };
            if work == Work::Leave {
                ensure!(pc != start, "a unit that starts with {}", op.text());
                e.leave(pc);
                break;
            }
            let ends = e.op(&op, work)?;
            pc = op.next();
            if ends {
                break;
            }
            if !space.holds(pc) {
                e.leave(pc);
                break;
            }
            if self.entries.contains(&(space, pc)) {
                e.jump(pc, 0);
                break;
            }
        }
        let mut out = String::from("\n");
        if let Some(names) = self.names.get(&(space, start)) {
            let _ = writeln!(out, "/// {}", names.join(", "));
        }
        let _ = writeln!(out, "pub(super) fn u{start:04x}(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {{");
        let _ = writeln!(out, "    if left < {} {{ return out(m, left, a, x, y, f, 0x{start:04X}); }}", e.need);
        let _ = writeln!(out, "    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);");
        out.push_str(&e.body);
        out.push_str("}\n");
        let bytes = self.prg[space.offset(start)..][..(pc - start) as usize].to_vec();
        Ok((out, Unit { space, pc: start, end: pc, need: e.need, exits: e.exits, refusals: e.refusals, bytes }))
    }
}

const HEADER: &str = "// Written by `cargo run -p units -- write` from the ROM and zelda-asm's labels; never edited. See `zcore::units`.\n";

/// The body of one unit.
struct Emit<'a> {
    units: &'a Units,
    space: Space,
    start: u32,
    body: String,
    /// Cycles of the instructions so far, page crossings aside (`left` has those off it already).
    spent: u32,
    /// The page crossings they may add.
    extra: u32,
    /// The most cycles any way through the unit takes.
    need: u32,
    exits: BTreeSet<Option<u32>>,
    refusals: BTreeSet<u32>,
    /// The flags changed since the unit's start.
    n: bool,
    c: bool,
    v: bool,
}

impl Emit<'_> {
    fn line(&mut self, text: &str) {
        self.body.push_str("    ");
        self.body.push_str(text);
        self.body.push('\n');
    }

    /// The flags as a unit takes them.
    fn flags(&self) -> &'static str {
        match (self.n, self.c, self.v) {
            (false, false, false) => "f",
            (true, false, false) => "n | f & !NZ",
            (false, true, false) => "f & !C | c << 16",
            (true, true, false) => "n | c << 16 | f & V",
            (_, _, true) => "n | c << 16 | v",
        }
    }

    fn args(&self, spent: u32) -> String {
        let left = if spent == 0 { "left".into() } else { format!("left - {spent}") };
        format!("m, {left}, a, x, y, {}", self.flags())
    }

    fn reaches(&mut self, spent: u32) {
        self.need = self.need.max(spent + self.extra);
    }

    /// The statement that goes on at `pc`, `cycles` after the instructions so far.
    fn going(&mut self, pc: u32, cycles: u32) -> String {
        let spent = self.spent + cycles;
        self.reaches(spent);
        self.exits.insert(Some(pc));
        let args = self.args(spent);
        match self.space.target(pc) {
            Some(space) if self.units.entries.contains(&(space, pc)) => {
                let module = if space == self.space { String::new() } else { format!("{}::", space.module()) };
                format!("return {module}u{pc:04x}({args});")
            }
            // In a bank or in RAM that is not known until it runs.
            None if pc >= 0x6000 => format!("return to({args}, 0x{pc:04X});"),
            _ => format!("return out({args}, 0x{pc:04X});"),
        }
    }

    fn jump(&mut self, pc: u32, cycles: u32) {
        let go = self.going(pc, cycles);
        self.line(&go);
    }

    /// Hands the instruction at `pc` to the interpreter.
    fn leave(&mut self, pc: u32) {
        self.reaches(self.spent);
        self.exits.insert(Some(pc));
        let line = format!("return out({}, 0x{pc:04X});", self.args(self.spent));
        self.line(&line);
    }

    /// The statement that hands `op` over after a look at its address or value.
    fn refusal(&mut self, op: &Op) -> String {
        self.refusals.insert(op.pc);
        format!("return out({}, 0x{:04X})", self.args(self.spent), op.pc)
    }

    /// The memory operand's read, into `t`. Page crossings are off `left` after it.
    fn load(&mut self, op: &Op) -> Result<()> {
        let arg = op.arg;
        let index = match op.mode {
            Mode::AbsX | Mode::ZpX => "x",
            _ => "y",
        };
        let read = match op.mode {
            Mode::Imm => format!("let t = 0x{arg:02X};"),
            Mode::Zp => format!("let t = m.w(0x{arg:02X});"),
            Mode::ZpX | Mode::ZpY => format!("let t = m.w({index} + 0x{arg:02X} & 0xFF);"),
            Mode::IndX => {
                let out = self.refusal(op);
                format!("let Some(t) = m.read_at(m.pointer(x + 0x{arg:02X} & 0xFF)) else {{ {out} }};")
            }
            Mode::IndY => {
                let out = self.refusal(op);
                self.extra += 1;
                format!(
                    "let p = m.pointer(0x{arg:02X}); let Some(t) = m.read_at(p + y & 0xFFFF) else {{ {out} }}; \
                     left -= ((p & 0xFF) + y >> 8) as i32;"
                )
            }
            Mode::Abs => match Units::mem(self.space, arg, arg) {
                Mem::Wram => format!("let t = m.w(0x{:03X});", arg & 0x7FF),
                Mem::PrgRam | Mem::PrgRamCode => format!("let t = m.s(0x{:04X});", arg - 0x6000),
                Mem::Rom(at) => format!("let t = m.p(0x{at:05X});"),
                Mem::RomNow => format!("let t = m.rom_now(0x{arg:04X});"),
                kind => bail!("{} of {kind:?}", op.text()),
            },
            Mode::AbsX | Mode::AbsY => {
                let low = arg & 0xFF;
                let cross = if low == 0 {
                    String::new()
                } else {
                    self.extra += 1;
                    format!(" left -= ({index} + 0x{low:02X} >> 8) as i32;")
                };
                let read = match Units::mem(self.space, arg, arg + 0xFF) {
                    Mem::Wram => format!("let t = m.w({index} + 0x{arg:04X});"),
                    Mem::PrgRam | Mem::PrgRamCode => format!("let t = m.s({index} + 0x{:04X});", arg - 0x6000),
                    Mem::Rom(at) => format!("let t = m.p({index} + 0x{at:05X});"),
                    Mem::RomNow => format!("let t = m.rom_now({index} + 0x{arg:04X});"),
                    Mem::Mixed => {
                        let out = self.refusal(op);
                        format!("let Some(t) = m.read_at({index} + 0x{arg:04X} & 0xFFFF) else {{ {out} }};")
                    }
                    Mem::Chip => bail!("{} of a chip", op.text()),
                };
                format!("{read}{cross}")
            }
            _ => bail!("{} reads no memory", op.text()),
        };
        self.line(&read);
        Ok(())
    }

    fn store(&mut self, op: &Op, reg: &str) -> Result<()> {
        let arg = op.arg;
        let index = match op.mode {
            Mode::AbsX | Mode::ZpX => "x",
            _ => "y",
        };
        let line = match op.mode {
            Mode::Zp => format!("m.set_w(0x{arg:02X}, {reg});"),
            Mode::ZpX | Mode::ZpY => format!("m.set_w({index} + 0x{arg:02X} & 0xFF, {reg});"),
            Mode::IndX => {
                let out = self.refusal(op);
                format!("if !m.write_at(m.pointer(x + 0x{arg:02X} & 0xFF), {reg}) {{ {out} }}")
            }
            Mode::IndY => {
                let out = self.refusal(op);
                format!("if !m.write_at(m.pointer(0x{arg:02X}) + y & 0xFFFF, {reg}) {{ {out} }}")
            }
            Mode::Abs => match Units::mem(self.space, arg, arg) {
                Mem::Wram => format!("m.set_w(0x{:03X}, {reg});", arg & 0x7FF),
                Mem::PrgRam => format!("m.set_s(0x{:04X}, {reg});", arg - 0x6000),
                kind => bail!("{} of {kind:?}", op.text()),
            },
            Mode::AbsX | Mode::AbsY => match Units::mem(self.space, arg, arg + 0xFF) {
                Mem::Wram => format!("m.set_w({index} + 0x{arg:04X}, {reg});"),
                Mem::PrgRam => format!("m.set_s({index} + 0x{:04X}, {reg});", arg - 0x6000),
                Mem::PrgRamCode | Mem::Mixed => {
                    let out = self.refusal(op);
                    format!("if !m.write_at({index} + 0x{arg:04X} & 0xFFFF, {reg}) {{ {out} }}")
                }
                kind => bail!("{} of {kind:?}", op.text()),
            },
            _ => bail!("{} stores nowhere", op.text()),
        };
        self.line(&line);
        Ok(())
    }

    /// The read and the write of a read-modify-write, around `change` (which turns `t` into its new value).
    fn modify(&mut self, op: &Op, change: &str) -> Result<()> {
        let arg = op.arg;
        let (get, set, at) = match (op.mode, Units::reach(self.space, op)) {
            (Mode::Zp, _) => ("w", "set_w", format!("0x{arg:02X}")),
            (Mode::ZpX, _) => ("w", "set_w", format!("x + 0x{arg:02X} & 0xFF")),
            (Mode::Abs, Some(Mem::Wram)) => ("w", "set_w", format!("0x{:03X}", arg & 0x7FF)),
            (Mode::AbsX, Some(Mem::Wram)) => ("w", "set_w", format!("x + 0x{arg:04X}")),
            (Mode::Abs, Some(Mem::PrgRam)) => ("s", "set_s", format!("0x{:04X}", arg - 0x6000)),
            (Mode::AbsX, Some(Mem::PrgRam)) => ("s", "set_s", format!("x + 0x{:04X}", arg - 0x6000)),
            (_, kind) => bail!("{} of {kind:?}", op.text()),
        };
        let line = format!("let i = {at}; let t = m.{get}(i); {change} m.{set}(i, t); n = t;");
        self.line(&line);
        self.n = true;
        Ok(())
    }

    /// The bits of `$2002` the game waits for, when `op` ends a pass of such a wait: `LDA $2002`, `AND #bits`, and a
    /// branch back to the load, this unit being the last two.
    fn waits_on_the_ppu(&self, op: &Op) -> Option<u32> {
        let at = op.branch();
        let load = self.units.op((self.space, at));
        let and = self.units.op((self.space, load.next()));
        ((load.instr, load.mode, load.arg) == (Instr::LDA, Mode::Abs, 0x2002)
            && (and.instr, and.mode) == (Instr::AND, Mode::Imm)
            && matches!(op.instr, Instr::BEQ | Instr::BNE)
            && and.next() == op.pc
            && self.start == and.pc
            && self.units.entries.contains(&(self.space, at)))
        .then_some(and.arg)
    }

    /// What an instruction that reads memory does with `t`, the byte read.
    fn with_operand(&mut self, op: &Op, reg: &str) {
        use Instr::*;
        let line = match op.instr {
            AND => "a &= t; n = a;".into(),
            ORA => "a |= t; n = a;".into(),
            EOR => "a ^= t; n = a;".into(),
            ADC | SBC => {
                (self.c, self.v) = (true, true);
                let not = if op.instr == SBC { "let t = t ^ 0xFF; " } else { "" };
                format!("{not}let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;")
            }
            CMP | CPX | CPY => {
                self.c = true;
                format!("c = u32::from({reg} >= t); n = {reg}.wrapping_sub(t) & 0xFF;")
            }
            BIT => {
                self.v = true;
                "n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;".into()
            }
            _ => format!("{reg} = t; n = t;"),
        };
        self.n = true;
        self.line(&line);
    }

    /// Writes one instruction; true when the unit ends with it.
    fn op(&mut self, op: &Op, work: Work) -> Result<bool> {
        use Instr::*;
        let text = format!("// {:04X} {}", op.pc, op.text());
        self.line(&text);
        let reg = match op.instr {
            STX | CPX | LDX | INX | DEX => "x",
            STY | CPY | LDY | INY | DEY => "y",
            _ => "a",
        };
        if work == Work::Board {
            self.reaches(self.spent);
            let out = self.refusal(op);
            let line = format!("if !m.board({reg}) {{ {out}; }}");
            self.line(&line);
            self.spent += op.cycles;
            return Ok(false);
        }
        if work == Work::Chip {
            return self.chip(op, reg).map(|()| true);
        }
        let cycles = op.cycles;
        if op.mode == Mode::Rel {
            let crossed = u32::from((op.next() ^ op.branch()) & 0xFF00 != 0);
            let cond = match op.instr {
                BPL => "n & N == 0",
                BMI => "n & N != 0",
                BVC => "v == 0",
                BVS => "v != 0",
                BCC => "c == 0",
                BCS => "c != 0",
                BNE => "n & 0xFF != 0",
                _ => "n & 0xFF == 0",
            };
            let go = self.going(op.branch(), cycles + 1 + crossed);
            let line = if let Some(bits) = self.waits_on_the_ppu(op) {
                let pass = self.spent + cycles + 1 + crossed;
                let args = self.args(0);
                let around = format!("return u{:04x}({args});", op.branch());
                // `LDA $2002` before this unit takes four cycles more.
                format!("if {cond} {{ left = m.pass_over(left - {pass}, {}, 0x{bits:02X}, a); {around} }}", pass + 4)
            } else {
                format!("if {cond} {{ {go} }}")
            };
            self.line(&line);
            self.spent += cycles;
            return Ok(false);
        }
        const ASL_: &str = "c = t >> 7; let t = t << 1 & 0xFF;";
        const LSR_: &str = "c = t & 1; let t = t >> 1;";
        const ROL_: &str = "let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF;";
        const ROR_: &str = "let k = c; c = t & 1; let t = t >> 1 | k << 7;";
        match op.instr {
            LDA | LDX | LDY | AND | ORA | EOR | ADC | SBC | CMP | CPX | CPY | BIT => {
                self.load(op)?;
                self.with_operand(op, reg);
            }
            STA | STX | STY => self.store(op, reg)?,
            ASL | LSR | ROL | ROR => {
                let change = match op.instr {
                    ASL => ASL_,
                    LSR => LSR_,
                    ROL => ROL_,
                    _ => ROR_,
                };
                if op.mode == Mode::Acc {
                    let line = format!("let t = a; {change} a = t; n = t;");
                    self.line(&line);
                    self.n = true;
                } else {
                    self.modify(op, change)?;
                }
                self.c = true;
            }
            INC => self.modify(op, "let t = t + 1 & 0xFF;")?,
            DEC => self.modify(op, "let t = t.wrapping_sub(1) & 0xFF;")?,
            INX | INY | DEX | DEY => {
                let step = if matches!(op.instr, INX | INY) { "wrapping_add" } else { "wrapping_sub" };
                let line = format!("{reg} = {reg}.{step}(1) & 0xFF; n = {reg};");
                self.line(&line);
                self.n = true;
            }
            TAX | TAY | TXA | TYA | TSX => {
                let line = match op.instr {
                    TAX => "x = a; n = x;",
                    TAY => "y = a; n = y;",
                    TXA => "a = x; n = a;",
                    TYA => "a = y; n = a;",
                    _ => "x = m.sp(); n = x;",
                };
                self.line(line);
                self.n = true;
            }
            TXS => self.line("m.set_sp(x);"),
            CLC | SEC => {
                self.line(if op.instr == SEC { "c = 1;" } else { "c = 0;" });
                self.c = true;
            }
            CLV => {
                self.line("v = 0;");
                self.v = true;
            }
            CLD | SED | CLI | SEI => {
                let bit = if matches!(op.instr, CLD | SED) { "D" } else { "I" };
                let line = format!("m.set_status(Status::{bit}, {});", matches!(op.instr, SED | SEI));
                self.line(&line);
            }
            NOP => (),
            PHA => self.line("m.push(a);"),
            PHP => {
                let line = format!("let t = m.status({}); m.push(t | 0x30);", self.flags());
                self.line(&line);
            }
            PLA => {
                self.line("a = m.pull(); n = a;");
                self.n = true;
            }
            PLP => {
                self.line("let t = m.pull(); m.set_mode(t); n = nz_of(t); c = t & 1; v = (t & 0x40) << 11;");
                (self.n, self.c, self.v) = (true, true, true);
            }
            JSR => {
                let back = op.pc + 2;
                let line = format!("m.push(0x{:02X}); m.push(0x{:02X});", back >> 8, back & 0xFF);
                self.line(&line);
                self.jump(op.arg, cycles);
                return Ok(true);
            }
            RTS | JMP if op.mode != Mode::Abs => {
                let to = if op.instr == RTS {
                    "m.pull_return()".to_string()
                } else {
                    // The high byte comes from the pointer's own page (the 6502's bug).
                    let high = op.arg & 0xFF00 | (op.arg + 1) & 0xFF;
                    format!("code_at(m.w(0x{:03X}) | m.w(0x{:03X}) << 8)", op.arg & 0x7FF, high & 0x7FF)
                };
                let out = self.refusal(op);
                self.reaches(self.spent + cycles);
                self.exits.insert(None);
                let line = format!("let Some(t) = {to} else {{ {out} }}; return to({}, t);", self.args(self.spent + cycles));
                self.line(&line);
                return Ok(true);
            }
            JMP => {
                self.jump(op.arg, cycles);
                return Ok(true);
            }
            _ => bail!("no unit does {}", op.text()),
        }
        self.spent += cycles;
        Ok(false)
    }

    /// An access of a chip on the instruction's last cycle, spent as the interpreter spends it; `left` is counted anew
    /// from there, and the next unit takes it.
    fn chip(&mut self, op: &Op, reg: &str) -> Result<()> {
        self.reaches(self.spent + op.cycles);
        // The cycles before the access.
        let before = self.spent + op.cycles - 1;
        if stores(op.instr) {
            let line = format!("left = m.chip_write(left - {before}, 0x{:04X}, {reg});", op.arg);
            self.line(&line);
        } else {
            let at = match op.mode {
                Mode::Abs => format!("0x{:04X}", op.arg),
                _ => {
                    // An index over the page's end reads twice: the interpreter's.
                    let index = if op.mode == Mode::AbsX { "x" } else { "y" };
                    let out = self.refusal(op);
                    let line = format!("if {index} + 0x{:02X} > 0xFF {{ {out}; }}", op.arg & 0xFF);
                    self.line(&line);
                    format!("{index} + 0x{:04X}", op.arg)
                }
            };
            let line = format!("let t; (left, t) = m.chip_read(left - {before}, {at});");
            self.line(&line);
            self.with_operand(op, reg);
        }
        self.spent = 0;
        self.extra = 0;
        let need = self.need;
        self.jump(op.next(), 0);
        self.need = need;
        Ok(())
    }
}

/// Where the units lie in a checkout.
pub fn folder(root: &Path) -> PathBuf {
    root.join("crates/zcore/src/units")
}

/// The files in `folder` that are not `files`' text.
pub fn stale(folder: &Path, files: &BTreeMap<String, String>) -> Vec<String> {
    files.iter().filter(|(name, text)| std::fs::read_to_string(folder.join(name)).ok().as_ref() != Some(*text))
        .map(|(name, _)| name.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The committed units are the ROM's.
    #[test]
    fn the_committed_units_are_what_the_rom_gives() {
        let Some(rom) = test_rom::bytes() else { return };
        let root = test_rom::repo();
        let files = Units::read(&root, &rom[16..]).unwrap().files().unwrap();
        let stale = stale(&folder(&root), &files);
        assert!(stale.is_empty(), "written by hand or out of date, `cargo run -p units -- write`: {stale:?}");
    }
}

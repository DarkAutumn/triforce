//! `tf asmc-record`: records real calls of chosen Zelda routines, for the pseudo-C proof of
//! `zelda-asm/c/` (`scripts/asmc/prove.py` writes the spec, reads the cases and runs the C on them).
//!
//! Three tiers of cases, all recorded the same way:
//! - **played**: the game is played from start states with random input (d-pad directions and diagonals, A, B,
//!   now and then Start or Select); one frame in `step_every` is single-stepped (`ZCore::step_instruction`), and
//!   every call of a target in it is recorded. Of the calls from one start state, `max_per_state` per target are
//!   kept at random (reservoir sampling) until the target has `max_cases`; a call that runs a translated
//!   instruction or branch direction no kept case ran is kept as well, and a target goes on being recorded past
//!   `max_cases` while an instruction of its routine (`code`) has not run.
//! - **swept**: for up to `sweep` played or forced calls per target, from different start states, each running a
//!   translated instruction or branch direction the calls swept before did not, every RAM byte the translated code
//!   read (with the zero-page pointers of its `(zp,X)` and `(zp),Y` accesses) is set to each of its other 255
//!   values in the machine state at the call's entry, and the routine is run again.
//! - **forced**: `forced` calls per target are started on start states at `anchor` (a routine the NMI handler
//!   calls every frame) with `ZCore::redirect`: PC at the target, its bank selected, A, X, Y taken from the
//!   played calls (or random, X and Y below $14), and X also written to the target's `x_also_at` addresses
//!   (the "current object" byte of a routine that runs on it). This reaches routines play does not.
//!
//! A start state is a TFZSTATE file, or `{"state": path, "poke": [[addr, value], ...]}`: the file with RAM bytes
//! written on loading, for combinations play never gives (the C proof marks their cases poked).
//!
//! A case starts at the target's entry (in its bank) and ends at the RTS/RTI that takes the stack pointer above
//! its entry value (a routine that drops a return address ends with its caller's return). In between, the
//! code is split by where the PC is (a lookup table by bank and address):
//! - translated (the routines the C implements) and absorbed (helpers the C idioms replace, `Util_TableJump`,
//!   `Mmc1_SwitchBank`): hardware register accesses ($2000-$401F) are logged in order (reads only from `LDA`,
//!   `LDX`, `LDY`, whose register shows the value read; any other read or a read-modify-write of a register
//!   drops the case); RAM written by absorbed code is logged as one diff per stretch, with the bank it leaves
//!   selected, which the C harness applies;
//! - external (everything else): from the first instruction outside until the PC is back in translated code
//!   with the stack pointer 2 above its value at that first instruction: where the code that led out (by `JSR`,
//!   or by a branch, a `JMP` or a table jump at its own level) gets control back from a return. A callee that
//!   jumps into translated code, and its own calls back into translated or absorbed code, stay inside it. The
//!   C calls an external routine at that point; the harness checks the C's RAM and argument registers against
//!   the entry, then puts the routine's effect in place.
//!
//! Output, little-endian. A base `0xFB, id u32, RAM $0000-$07FF, battery RAM $6000-$7FFF` comes before the
//! cases that use it (one per stepped frame, or per swept call). A case:
//! `0xCA, tier u8 (0 played, 1 swept, 2 forced), target u16, state u16, frame u32, base u32, bank u8,
//! a x y p sp, entry diff` (RAM at entry against the base), then events, the last of them END:
//! - 1 EXT_ENTER `pc u16, bank u8, a x y p sp, diff`
//! - 2 EXT_LEAVE `a x y p sp, bank u8, instructions u32, diff`
//! - 3 HW_WRITE `addr u16, value u8`; 4 HW_READ `addr u16, value u8`
//! - 5 ABSORBED `bank u8, diff`
//! - 7 COVER `count u16, (bank u8, addr u16)` per translated instruction run, `count u16, (bank u8,
//!   addr u16, taken u8)` per branch direction
//! - 6 END `a x y p, lowest sp u8, bank u8, diff`
//!
//! A diff is `count u32` then `addr u16, value u8` per changed byte since the last diff of the case (absorbed:
//! since the stretch began; the bytes it changed then count as logged, so a later diff lists a byte translated
//! code changes back). A case the NMI interrupts, that runs over its instruction limit, or that jams the CPU (an
//! illegal `KIL` opcode) is dropped. Beside OUT, `OUT.cover.json` lists per target the translated instructions
//! (`[bank, address]`) and branch directions (`[bank, address, taken]`) its written cases ran.

use anyhow::{Context, Result, ensure};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use zcore::mapper::Mapper;
use zcore::{MachineState, Rom, ZCore};

const MEM: usize = 0x2800;
const MAX_PLAYED: u64 = 2_000_000;
const MAX_RERUN: u64 = 300_000;

/// A start state: a TFZSTATE file, or one with RAM writes applied on loading (`{"state": path, "poke": [[addr,
/// value], ...]}`): bytes play never gives together, for equivalence rather than realism.
#[derive(Deserialize)]
#[serde(untagged)]
enum StartState {
    File(PathBuf),
    Poked { state: PathBuf, poke: Vec<(u16, u8)> },
}

impl StartState {
    fn path(&self) -> &Path {
        match self {
            StartState::File(path) | StartState::Poked { state: path, .. } => path,
        }
    }

    /// Loads the machine: the file's, then the pokes.
    fn load(&self, nes: &mut ZCore, machine: &MachineState) {
        nes.restore(machine);
        if let StartState::Poked { poke, .. } = self {
            for &(addr, value) in poke {
                nes.poke(addr, value);
            }
        }
    }
}

#[derive(Deserialize)]
pub struct Spec {
    states: Vec<StartState>,
    /// Frames played from each state.
    frames: usize,
    /// Single-step one frame in this many.
    step_every: usize,
    seed: u64,
    targets: Vec<Target>,
    /// `[bank, first, last]` address ranges, bank 255 = any (fixed bank, RAM code).
    translated: Vec<(u8, u16, u16)>,
    absorbed: Vec<(u8, u16, u16)>,
    /// Where forced calls start: the entry of a fixed-bank routine the NMI handler calls every frame.
    anchor: u16,
}

#[derive(Deserialize)]
struct Target {
    bank: u8,
    addr: u16,
    max_cases: usize,
    max_per_state: usize,
    /// The addresses of the target routine's instructions.
    code: Vec<u16>,
    /// Kept calls to sweep, and forced calls to make.
    sweep: usize,
    forced: usize,
    /// RAM addresses a forced call writes X to as well.
    #[serde(default)]
    x_also_at: Vec<u16>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Class {
    External = 0,
    Translated = 1,
    Absorbed = 2,
}

/// The class of every address: the fixed bank and RAM by address, $8000-$BFFF by bank and address.
struct Classes {
    fixed: Vec<u8>,
    banked: Vec<u8>,
}

impl Classes {
    fn new(translated: &[(u8, u16, u16)], absorbed: &[(u8, u16, u16)]) -> Classes {
        let mut c = Classes { fixed: vec![0; 0x10000], banked: vec![0; 8 * 0x4000] };
        for (ranges, class) in [(translated, Class::Translated), (absorbed, Class::Absorbed)] {
            for &(b, lo, hi) in ranges {
                for pc in lo..=hi {
                    if (0x8000..0xC000).contains(&pc) {
                        for bank in 0..8u8 {
                            if b == 255 || b == bank {
                                c.banked[usize::from(bank) * 0x4000 + usize::from(pc - 0x8000)] = class as u8;
                            }
                        }
                    } else {
                        c.fixed[usize::from(pc)] = class as u8;
                    }
                }
            }
        }
        c
    }

    fn of(&self, bank: u8, pc: u16) -> Class {
        let v = if (0x8000..0xC000).contains(&pc) {
            self.banked[usize::from(bank & 7) * 0x4000 + usize::from(pc - 0x8000)]
        } else {
            self.fixed[usize::from(pc)]
        };
        match v {
            1 => Class::Translated,
            2 => Class::Absorbed,
            _ => Class::External,
        }
    }
}

type Mem = Box<[u8; MEM]>;

struct Case {
    target: usize,
    tier: u8,
    frame: u32,
    bank: u8,
    regs: [u8; 5],
    entry: Rc<Mem>,
    /// The base the entry is written against.
    base: Rc<Mem>,
    /// The machine at the entry, kept while the target needs calls to sweep.
    snapshot: Option<Box<MachineState>>,
    entry_sp: u8,
    min_sp: u8,
    instructions: u64,
    limit: u64,
    events: Vec<u8>,
    last: Mem,
    /// Inside an external stretch: the stack pointer at which it ends, and its instruction count.
    ext: Option<(u16, u32)>,
    /// It touched a hardware register in a way the log cannot show: it is not written.
    dropped: bool,
    /// Memory when the current absorbed stretch began.
    absorbed: Option<Mem>,
    covered: HashSet<(u8, u16)>,
    branches: HashSet<(u8, u16, bool)>,
    /// RAM addresses the translated code read.
    reads: HashSet<u16>,
}

fn memory(nes: &ZCore) -> Mem {
    let mut m = Box::new([0u8; MEM]);
    m[..0x800].copy_from_slice(nes.ram());
    m[0x800..].copy_from_slice(nes.prg_ram());
    m
}

fn address(i: usize) -> u16 {
    if i < 0x800 { i as u16 } else { (0x6000 + i - 0x800) as u16 }
}

fn index(addr: u16) -> Option<usize> {
    match addr {
        0x0000..0x0800 => Some(usize::from(addr)),
        0x6000..0x8000 => Some(usize::from(addr) - 0x6000 + 0x800),
        _ => None,
    }
}

fn diff(out: &mut Vec<u8>, old: &[u8; MEM], new: &[u8; MEM]) {
    let at = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut n = 0u32;
    for i in 0..MEM {
        if old[i] != new[i] {
            out.extend_from_slice(&address(i).to_le_bytes());
            out.push(new[i]);
            n += 1;
        }
    }
    out[at..at + 4].copy_from_slice(&n.to_le_bytes());
}

fn regs(nes: &ZCore) -> [u8; 5] {
    let c = &nes.bus().cpu;
    [c.acc, c.x, c.y, c.status.bits(), c.sp]
}

fn bank(nes: &ZCore) -> u8 {
    let Mapper::Sxrom(m) = &nes.bus().mapper else { unreachable!("Zelda is MMC1") };
    m.mmc1.prg & 0x07
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Access {
    /// `LDA`, `LDX`, `LDY`: the value read ends up in the register.
    Load,
    /// A read by any other instruction (ALU, compare, `BIT`): the value read is not kept.
    Read,
    Write,
    Modify,
}

/// One instruction's data access: the address, the kind, the register loaded or stored (0 A, 1 X, 2 Y; 3
/// none), and for `(zp,X)` and `(zp),Y` the zero-page address of the pointer.
#[derive(Clone, Copy, PartialEq, Debug)]
struct DataAccess {
    addr: u16,
    kind: Access,
    reg: u8,
    pointer: Option<u8>,
}

/// The data address instruction `op lo hi` reads or writes with X and Y as given; `zp_byte` reads the pointer
/// bytes of the indirect modes. Official opcodes only: immediates, implied, stack and jumps have none, and the
/// unofficial opcodes (`SHX`, `SHY` and the multi-byte NOPs among them) are not decoded.
fn decode_access(op: u8, lo: u8, hi: u8, x: u8, y: u8, zp_byte: impl Fn(u8) -> u8) -> Option<DataAccess> {
    let abs = u16::from_le_bytes([lo, hi]);
    let zp = u16::from;
    let ind = |a: u8| u16::from_le_bytes([zp_byte(a), zp_byte(a.wrapping_add(1))]);
    let (aaa, bbb, cc) = (op >> 5, (op >> 2) & 7, op & 3);
    let mut pointer = None;
    let (addr, kind, reg) = match cc {
        1 => {
            let addr = match bbb {
                0 => {
                    pointer = Some(lo.wrapping_add(x));
                    ind(lo.wrapping_add(x))
                }
                1 => zp(lo),
                2 => return None,
                3 => abs,
                4 => {
                    pointer = Some(lo);
                    ind(lo).wrapping_add(u16::from(y))
                }
                5 => zp(lo.wrapping_add(x)),
                6 => abs.wrapping_add(u16::from(y)),
                _ => abs.wrapping_add(u16::from(x)),
            };
            let kind = match aaa {
                4 => Access::Write,
                5 => Access::Load,
                _ => Access::Read,
            };
            (addr, kind, 0)
        }
        2 => {
            let indexed_y = aaa == 4 || aaa == 5;
            if aaa == 4 && bbb == 7 {
                return None;
            }
            let addr = match bbb {
                1 => zp(lo),
                3 => abs,
                5 => zp(lo.wrapping_add(if indexed_y { y } else { x })),
                7 => abs.wrapping_add(u16::from(if indexed_y { y } else { x })),
                _ => return None,
            };
            let kind = match aaa {
                4 => Access::Write,
                5 => Access::Load,
                _ => Access::Modify,
            };
            (addr, kind, 1)
        }
        0 => {
            let addr = match bbb {
                1 => zp(lo),
                3 => abs,
                5 => zp(lo.wrapping_add(x)),
                7 => abs.wrapping_add(u16::from(x)),
                _ => return None,
            };
            match (aaa, bbb) {
                (1, 1 | 3) | (6 | 7, 1 | 3) => (addr, Access::Read, 3),
                (4, 1 | 3 | 5) => (addr, Access::Write, 2),
                (5, _) => (addr, Access::Load, 2),
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(DataAccess { addr, kind, reg, pointer })
}

/// The data access of the instruction at `pc` in the machine as it is.
fn data_access(nes: &ZCore, pc: u16) -> Option<DataAccess> {
    let bus = nes.bus();
    let peek = |a: u16| bus.peek(a);
    decode_access(peek(pc), peek(pc.wrapping_add(1)), peek(pc.wrapping_add(2)), bus.cpu.x, bus.cpu.y, |a| {
        peek(u16::from(a))
    })
}

/// Whether a RAM byte read by translated code is swept: RAM and battery RAM, not the stack page.
fn sweepable(addr: u16) -> bool {
    index(addr).is_some() && !(0x0100..0x0200).contains(&addr)
}

/// A finished case, ready to write but for its base's id.
struct Kept {
    case: Case,
}

struct Recorder<'a> {
    spec: &'a Spec,
    classes: Classes,
    /// Target indexes by entry address.
    targets_at: HashMap<u16, Vec<usize>>,
    nmi: u16,
    active: Vec<Case>,
    /// Per target: played cases written, swept origins used, forced cases made, register samples of played calls.
    counts: Vec<usize>,
    swept: Vec<usize>,
    swept_states: Vec<HashSet<u16>>,
    /// Per target: the translated instructions (taken 2) and branch directions the swept calls so far ran.
    swept_cover: Vec<HashSet<(u8, u16, u8)>>,
    forced: Vec<usize>,
    samples: Vec<Vec<[u8; 3]>>,
    /// Per target, this start state: calls finished, the ones kept at random, and the new-coverage ones.
    seen: Vec<usize>,
    kept: Vec<Vec<Kept>>,
    novel: Vec<Vec<Kept>>,
    rng: ChaCha8Rng,
    /// Per target: the translated instructions and branch directions its written cases ran.
    covered: Vec<HashSet<(u8, u16)>>,
    branches: Vec<HashSet<(u8, u16, bool)>>,
    out: std::io::BufWriter<std::fs::File>,
    /// The bases written for this start state, by address; each is held so that its address is not reused.
    bases: HashMap<*const Mem, (u32, Rc<Mem>)>,
    next_base: u32,
    state: u16,
    frame: u32,
    /// The memory at the start of the frame being stepped.
    frame_base: Option<Rc<Mem>>,
}

impl Recorder<'_> {
    fn code_done(&self, t: usize) -> bool {
        self.spec.targets[t].code.iter().all(|&pc| self.covered[t].iter().any(|c| c.1 == pc))
    }

    /// A played call of `t` is recorded until the target has `max_cases` and all its instructions ran.
    fn wanted(&self, t: usize) -> bool {
        self.counts[t] < self.spec.targets[t].max_cases || !self.code_done(t)
    }

    fn needs_sweep(&self, t: usize) -> bool {
        self.swept[t] < self.spec.targets[t].sweep && !self.swept_states[t].contains(&self.state)
    }

    fn open(&self, nes: &ZCore, t: usize, tier: u8, limit: u64, base: Rc<Mem>) -> Case {
        let r = regs(nes);
        let entry = Rc::new(memory(nes));
        let snapshot = (tier != 1 && self.needs_sweep(t)).then(|| Box::new(nes.snapshot()));
        Case {
            target: t,
            tier,
            frame: self.frame,
            bank: bank(nes),
            regs: r,
            last: entry.as_ref().clone(),
            entry,
            base,
            snapshot,
            entry_sp: r[4],
            min_sp: r[4],
            instructions: 0,
            limit,
            events: Vec::new(),
            ext: None,
            absorbed: None,
            dropped: false,
            covered: HashSet::new(),
            branches: HashSet::new(),
            reads: HashSet::new(),
        }
    }

    /// Writes a case (and its base, the first time).
    fn write(&mut self, case: &Case) -> Result<()> {
        let key = Rc::as_ptr(&case.base);
        let id = match self.bases.get(&key) {
            Some(&(id, _)) => id,
            None => {
                let id = self.next_base;
                self.next_base += 1;
                self.out.write_all(&[0xFB])?;
                self.out.write_all(&id.to_le_bytes())?;
                self.out.write_all(&case.base[..])?;
                self.bases.insert(key, (id, case.base.clone()));
                id
            }
        };
        let mut head = vec![0xCA, case.tier];
        head.extend_from_slice(&(case.target as u16).to_le_bytes());
        head.extend_from_slice(&self.state.to_le_bytes());
        head.extend_from_slice(&case.frame.to_le_bytes());
        head.extend_from_slice(&id.to_le_bytes());
        head.push(case.bank);
        head.extend_from_slice(&case.regs);
        diff(&mut head, &case.base, &case.entry);
        self.out.write_all(&head)?;
        self.out.write_all(&case.events)?;
        let t = case.target;
        self.covered[t].extend(case.covered.iter().copied());
        self.branches[t].extend(case.branches.iter().copied());
        if case.tier == 0 {
            self.counts[t] += 1;
        }
        Ok(())
    }

    /// Keeps a finished played call of target `t`: always when it ran a new instruction or branch direction,
    /// else by reservoir sampling of the state's calls (while the target has fewer than `max_cases`).
    fn finish_played(&mut self, case: Case) {
        let t = case.target;
        let regs = [case.regs[0], case.regs[1], case.regs[2]];
        if self.samples[t].len() < 64 && !self.samples[t].contains(&regs) {
            self.samples[t].push(regs);
        }
        let others = || self.kept[t].iter().chain(&self.novel[t]).map(|k| &k.case);
        let new_pc = case.covered.iter().any(|p| !self.covered[t].contains(p) && !others().any(|k| k.covered.contains(p)));
        let new_branch =
            case.branches.iter().any(|p| !self.branches[t].contains(p) && !others().any(|k| k.branches.contains(p)));
        if new_pc || new_branch {
            self.novel[t].push(Kept { case });
            return;
        }
        if self.counts[t] >= self.spec.targets[t].max_cases {
            return;
        }
        let m = self.spec.targets[t].max_per_state;
        self.seen[t] += 1;
        if self.kept[t].len() < m {
            self.kept[t].push(Kept { case });
        } else {
            let j = self.rng.random_range(0..self.seen[t]);
            if j < m {
                self.kept[t][j] = Kept { case };
            }
        }
    }

    /// Writes the cases kept from the state just played.
    fn end_state(&mut self) -> Result<()> {
        for t in 0..self.kept.len() {
            let novel = std::mem::take(&mut self.novel[t]);
            let sampled = std::mem::take(&mut self.kept[t]);
            let room = self.spec.targets[t].max_cases.saturating_sub(self.counts[t] + novel.len());
            for k in novel.into_iter().chain(sampled.into_iter().take(room)) {
                self.write(&k.case)?;
            }
            self.seen[t] = 0;
        }
        self.bases.clear();
        Ok(())
    }

    /// One instruction: open cases at a target entry (when `open_new`), log it, run it, close cases that
    /// returned. Returns the cases that finished, or None when the instruction jammed the CPU (every open case
    /// is dropped). The NMI drops every open case too.
    fn step(&mut self, nes: &mut ZCore, buttons: u8, open_new: bool) -> Option<Vec<Case>> {
        let pc = nes.bus().cpu.pc;
        let b = bank(nes);
        let r = regs(nes);
        let op = nes.bus().peek(pc);
        if pc == self.nmi {
            self.active.clear();
        }
        if open_new && let Some(ts) = self.targets_at.get(&pc) {
            for t in ts.clone() {
                let target = &self.spec.targets[t];
                if ((0x8000..0xC000).contains(&pc) && target.bank != b) || !self.wanted(t) {
                    continue;
                }
                let base = self.frame_base.clone().expect("a stepped frame has a base");
                let case = self.open(nes, t, 0, MAX_PLAYED, base);
                self.active.push(case);
            }
        }
        let class = self.classes.of(b, pc);
        let access = data_access(nes, pc);
        let mut pending_reads = Vec::new();
        for (k, case) in self.active.iter_mut().enumerate() {
            if let Some((stop, n)) = case.ext {
                if class == Class::Translated && u16::from(r[4]) >= stop {
                    let mem = memory(nes);
                    case.events.push(2);
                    case.events.extend_from_slice(&r);
                    case.events.push(b);
                    case.events.extend_from_slice(&n.to_le_bytes());
                    diff(&mut case.events, &case.last, &mem);
                    case.last = mem;
                    case.ext = None;
                } else {
                    case.ext = Some((stop, n + 1));
                    continue;
                }
            }
            if class != Class::Absorbed
                && let Some(start) = case.absorbed.take()
            {
                close_absorbed(&mut case.events, b, &start, &memory(nes), &mut case.last);
            }
            match class {
                Class::External => {
                    let mem = memory(nes);
                    case.events.push(1);
                    case.events.extend_from_slice(&pc.to_le_bytes());
                    case.events.push(b);
                    case.events.extend_from_slice(&r);
                    diff(&mut case.events, &case.last, &mem);
                    case.last = mem;
                    // Entered by JSR, the SP is already 2 below the caller's; entered at the caller's own level
                    // (JMP, branch, a table jump's JMP ($0002)), its return goes 2 above it: either way + 2.
                    case.ext = Some((u16::from(r[4]) + 2, 1));
                    continue;
                }
                Class::Absorbed if case.absorbed.is_none() => case.absorbed = Some(memory(nes)),
                Class::Absorbed => {}
                Class::Translated => {
                    case.covered.insert((b, pc));
                    if let Some(a) = access {
                        if a.kind != Access::Write && sweepable(a.addr) {
                            case.reads.insert(a.addr);
                        }
                        if let Some(p) = a.pointer {
                            case.reads.extend([u16::from(p), u16::from(p.wrapping_add(1))]);
                        }
                    }
                }
            }
            if let Some(a) = access
                && (0x2000..0x4020).contains(&a.addr)
            {
                match a.kind {
                    Access::Write => {
                        case.events.push(3);
                        case.events.extend_from_slice(&a.addr.to_le_bytes());
                        case.events.push(r[usize::from(a.reg)]);
                    }
                    Access::Load => pending_reads.push((k, a.addr, a.reg)),
                    Access::Read | Access::Modify => case.dropped = true,
                }
            }
        }
        if nes.step_instruction(buttons).is_err() {
            self.active.clear();
            return None;
        }
        let after = regs(nes);
        let after_pc = nes.bus().cpu.pc;
        let after_bank = bank(nes);
        for (k, addr, reg) in pending_reads {
            let case = &mut self.active[k];
            case.events.push(4);
            case.events.extend_from_slice(&addr.to_le_bytes());
            case.events.push(after[usize::from(reg)]);
        }
        let is_branch = op & 0x1F == 0x10;
        let mut done = Vec::new();
        let mut k = 0;
        while k < self.active.len() {
            let case = &mut self.active[k];
            if is_branch && class == Class::Translated && case.ext.is_none() {
                case.branches.insert((b, pc, after_pc != pc.wrapping_add(2)));
            }
            case.min_sp = case.min_sp.min(after[4]);
            case.instructions += 1;
            if case.dropped || case.instructions > case.limit {
                self.active.remove(k);
                continue;
            }
            if (op == 0x60 || op == 0x40) && after[4] > case.entry_sp {
                let mut case = self.active.remove(k);
                let mem = memory(nes);
                if let Some(start) = case.absorbed.take() {
                    close_absorbed(&mut case.events, after_bank, &start, &mem, &mut case.last);
                }
                if let Some((_, n)) = case.ext.take() {
                    case.events.push(2);
                    case.events.extend_from_slice(&after);
                    case.events.push(after_bank);
                    case.events.extend_from_slice(&n.to_le_bytes());
                    diff(&mut case.events, &case.last, &mem);
                    case.last = mem.clone();
                }
                let mut pcs: Vec<_> = case.covered.iter().copied().collect();
                pcs.sort_unstable();
                let mut brs: Vec<_> = case.branches.iter().copied().collect();
                brs.sort_unstable();
                case.events.push(7);
                case.events.extend_from_slice(&(pcs.len() as u16).to_le_bytes());
                for (b, pc) in pcs {
                    case.events.push(b);
                    case.events.extend_from_slice(&pc.to_le_bytes());
                }
                case.events.extend_from_slice(&(brs.len() as u16).to_le_bytes());
                for (b, pc, taken) in brs {
                    case.events.push(b);
                    case.events.extend_from_slice(&pc.to_le_bytes());
                    case.events.push(u8::from(taken));
                }
                case.events.push(6);
                case.events.extend_from_slice(&after[..4]);
                case.events.push(case.min_sp);
                case.events.push(after_bank);
                diff(&mut case.events, &case.last, &mem);
                done.push(case);
                continue;
            }
            k += 1;
        }
        Some(done)
    }

    /// Runs one case alone, already open at its entry, to its return; None when it was dropped.
    fn run_alone(&mut self, nes: &mut ZCore, case: Case) -> Option<Case> {
        let outer = std::mem::replace(&mut self.active, vec![case]);
        let mut result = None;
        while !self.active.is_empty() {
            let Some(mut done) = self.step(nes, 0, false) else { break };
            if let Some(done) = done.pop() {
                result = Some(done);
                break;
            }
        }
        self.active = outer;
        result
    }

    /// Sweeps a kept call: each RAM byte its translated code read, set to each other value at the entry.
    fn sweep(&mut self, nes: &mut ZCore, origin: &Case) -> Result<()> {
        let snapshot = origin.snapshot.as_ref().expect("a sweep origin keeps its machine");
        let resume = nes.snapshot();
        let base = origin.entry.clone();
        let mut reads: Vec<u16> = origin.reads.iter().copied().collect();
        reads.sort_unstable();
        for addr in reads {
            let original = origin.entry[index(addr).expect("RAM")];
            for value in 0..=255u8 {
                if value == original {
                    continue;
                }
                nes.restore(snapshot);
                nes.poke(addr, value);
                let mut case = self.open(nes, origin.target, 1, MAX_RERUN, base.clone());
                case.frame = origin.frame;
                if let Some(done) = self.run_alone(nes, case) {
                    self.write(&done)?;
                }
            }
        }
        nes.restore(&resume);
        Ok(())
    }

    /// Plays one stepped frame: every target call in it is recorded; calls that need sweeping are swept.
    fn stepped_frame(&mut self, nes: &mut ZCore, buttons: u8) -> Result<()> {
        let start = nes.snapshot();
        self.frame_base = Some(Rc::new(memory(nes)));
        let ppu_frame = nes.bus().ppu.frame_count;
        let mut guard = 0u32;
        while nes.bus().ppu.frame_count == ppu_frame && guard < 400_000 {
            let Some(done) = self.step(nes, buttons, true) else { break };
            for case in done {
                self.sweep_if_new(nes, &case)?;
                self.finish_played(case);
            }
            guard += 1;
        }
        self.active.clear();
        nes.restore(&start);
        Ok(())
    }

    /// Sweeps a played or forced call when the target still takes sweeps on this start state and the call's path
    /// ran an instruction or branch direction the calls swept so far did not.
    fn sweep_if_new(&mut self, nes: &mut ZCore, case: &Case) -> Result<()> {
        let t = case.target;
        if case.snapshot.is_none() || !self.needs_sweep(t) {
            return Ok(());
        }
        let path: HashSet<(u8, u16, u8)> = case
            .covered
            .iter()
            .map(|&(b, pc)| (b, pc, 2))
            .chain(case.branches.iter().map(|&(b, pc, taken)| (b, pc, u8::from(taken))))
            .collect();
        if !path.is_subset(&self.swept_cover[t]) {
            self.sweep(nes, case)?;
            self.swept[t] += 1;
            self.swept_states[t].insert(self.state);
            self.swept_cover[t].extend(path);
        }
        Ok(())
    }

    /// Forced calls on this start state: at the anchor, each target that still needs them is started once.
    fn forced_calls(&mut self, nes: &mut ZCore) -> Result<()> {
        let pending: Vec<usize> =
            (0..self.spec.targets.len()).filter(|&t| self.forced[t] < self.spec.targets[t].forced).collect();
        if pending.is_empty() {
            return Ok(());
        }
        let mut guard = 0u32;
        while nes.bus().cpu.pc != self.spec.anchor {
            if guard > 200_000 || nes.step_instruction(0).is_err() {
                return Ok(());
            }
            guard += 1;
        }
        let at_anchor = nes.snapshot();
        let base = Rc::new(memory(nes));
        for t in pending {
            nes.restore(&at_anchor);
            let target = &self.spec.targets[t];
            let regs = if self.samples[t].is_empty() || self.rng.random_range(0..4) == 0 {
                [self.rng.random_range(0..=255u8), self.rng.random_range(0..0x14u8), self.rng.random_range(0..0x14u8)]
            } else {
                self.samples[t][self.rng.random_range(0..self.samples[t].len())]
            };
            let prg = if (0x8000..0xC000).contains(&target.addr) { target.bank } else { bank(nes) };
            nes.redirect(target.addr, prg, regs[0], regs[1], regs[2]);
            for &a in &target.x_also_at {
                nes.poke(a, regs[1]);
            }
            let mut case = self.open(nes, t, 2, MAX_RERUN, base.clone());
            case.frame = 0;
            if let Some(done) = self.run_alone(nes, case) {
                self.write(&done)?;
                self.forced[t] += 1;
                self.sweep_if_new(nes, &done)?;
            }
        }
        Ok(())
    }
}

/// Logs an absorbed stretch: the RAM it changed (against its start) and the bank it leaves. Its changes are
/// folded into `last`, the memory the case's next diff is taken against, so that diff lists a byte the
/// translated code then changes back. Only the stretch's bytes are folded: translated writes before it stay
/// in the next diff.
fn close_absorbed(out: &mut Vec<u8>, bank: u8, start: &[u8; MEM], now: &[u8; MEM], last: &mut [u8; MEM]) {
    out.push(5);
    out.push(bank);
    diff(out, start, now);
    for i in 0..MEM {
        if start[i] != now[i] {
            last[i] = now[i];
        }
    }
}

/// Random play: a held direction, a diagonal or none for 8-40 frames, A and B pressed now and then, Start
/// and Select rarely.
struct Player {
    rng: ChaCha8Rng,
    dir: u8,
    left: u32,
}

impl Player {
    fn buttons(&mut self) -> u8 {
        if self.left == 0 {
            // Controller byte: Up $10, Down $20, Left $40, Right $80.
            self.dir = [0, 0x10, 0x20, 0x40, 0x80, 0x90, 0xA0, 0x50, 0x60][self.rng.random_range(0..9usize)];
            self.left = self.rng.random_range(8..41);
        }
        self.left -= 1;
        let mut b = self.dir;
        if self.rng.random_range(0..16) == 0 {
            b |= 0x01;
        }
        if self.rng.random_range(0..24) == 0 {
            b |= 0x02;
        }
        if self.rng.random_range(0..300) == 0 {
            b |= 0x08;
        }
        if self.rng.random_range(0..400) == 0 {
            b |= 0x04;
        }
        b
    }
}

pub fn record(rom_bytes: &[u8], spec_path: &Path, out: &Path) -> Result<i32> {
    for (t, (played, swept, forced)) in record_counts(rom_bytes, spec_path, out)?.into_iter().enumerate() {
        println!("target {t}: {played} played ({swept} swept origins, {forced} forced)");
    }
    Ok(0)
}

/// Records the spec's calls into `out` (and `OUT.cover.json`); per target: played calls written, swept origins
/// (played or forced calls swept), forced calls written.
fn record_counts(rom_bytes: &[u8], spec_path: &Path, out: &Path) -> Result<Vec<(usize, usize, usize)>> {
    let spec: Spec = serde_json::from_str(
        &std::fs::read_to_string(spec_path).with_context(|| format!("reading {}", spec_path.display()))?,
    )?;
    ensure!(spec.step_every > 0, "step_every must be at least 1");
    let rom = Rom::from_ines(rom_bytes).context("zcore ROM")?;
    let mut nes = ZCore::power_on(rom.clone());
    let nmi = u16::from_le_bytes([nes.bus().peek(0xFFFA), nes.bus().peek(0xFFFB)]);
    let n = spec.targets.len();
    let mut targets_at: HashMap<u16, Vec<usize>> = HashMap::new();
    for (t, target) in spec.targets.iter().enumerate() {
        targets_at.entry(target.addr).or_default().push(t);
    }
    let mut rec = Recorder {
        spec: &spec,
        classes: Classes::new(&spec.translated, &spec.absorbed),
        targets_at,
        nmi,
        active: Vec::new(),
        counts: vec![0; n],
        swept: vec![0; n],
        swept_states: vec![HashSet::new(); n],
        swept_cover: vec![HashSet::new(); n],
        forced: vec![0; n],
        samples: vec![Vec::new(); n],
        seen: vec![0; n],
        kept: (0..n).map(|_| Vec::new()).collect(),
        novel: (0..n).map(|_| Vec::new()).collect(),
        rng: ChaCha8Rng::seed_from_u64(spec.seed),
        covered: vec![HashSet::new(); n],
        branches: vec![HashSet::new(); n],
        out: std::io::BufWriter::new(std::fs::File::create(out).with_context(|| format!("creating {}", out.display()))?),
        bases: HashMap::new(),
        next_base: 0,
        state: 0,
        frame: 0,
        frame_base: None,
    };
    for (s, start) in spec.states.iter().enumerate() {
        let playing = (0..n).any(|t| rec.wanted(t));
        let forcing = (0..n).any(|t| rec.forced[t] < spec.targets[t].forced);
        if !playing && !forcing {
            break;
        }
        let path = start.path();
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let file = zcore::state_file::decode(&rom, &bytes).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        rec.state = s as u16;
        if forcing {
            start.load(&mut nes, &file.machine);
            nes.run_frame(0, false);
            rec.forced_calls(&mut nes)?;
        }
        if playing {
            start.load(&mut nes, &file.machine);
            let mut player = Player { rng: ChaCha8Rng::seed_from_u64(spec.seed ^ s as u64), dir: 0, left: 0 };
            for f in 0..spec.frames {
                rec.frame = f as u32;
                let buttons = player.buttons();
                if f % spec.step_every == 0 {
                    rec.stepped_frame(&mut nes, buttons)?;
                }
                nes.run_frame(buttons, false);
            }
        }
        rec.end_state()?;
    }
    rec.out.flush()?;
    let cover: Vec<serde_json::Value> = (0..n)
        .map(|t| {
            let mut pcs: Vec<_> = rec.covered[t].iter().copied().collect();
            pcs.sort_unstable();
            let mut br: Vec<_> = rec.branches[t].iter().copied().collect();
            br.sort_unstable();
            serde_json::json!({ "instructions": pcs, "branches": br })
        })
        .collect();
    let cover_path = out.with_extension("cover.json");
    std::fs::write(&cover_path, serde_json::to_string(&cover)?)
        .with_context(|| format!("writing {}", cover_path.display()))?;
    Ok((0..n).map(|t| (rec.counts[t], rec.swept[t], rec.forced[t])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_access_names_each_modes_address() {
        // X = 2, Y = 3; the pointer at $10-$11 holds $2000.
        let ptr = |a: u8| match a {
            0x11 => 0x20,
            _ => 0,
        };
        let at = |op, lo, hi| decode_access(op, lo, hi, 2, 3, ptr).map(|d| (d.addr, d.kind, d.reg, d.pointer));
        use Access::*;
        type Want = Option<(u16, Access, u8, Option<u8>)>;
        let table: &[(u8, u8, u8, Want)] = &[
            (0xA9, 0x44, 0, None),                                 // LDA #
            (0xA5, 0x44, 0, Some((0x0044, Load, 0, None))),        // LDA zp
            (0xB1, 0x10, 0, Some((0x2003, Load, 0, Some(0x10)))),  // LDA (zp),Y
            (0xA1, 0x0E, 0, Some((0x2000, Load, 0, Some(0x10)))),  // LDA (zp,X)
            (0x91, 0x10, 0, Some((0x2003, Write, 0, Some(0x10)))), // STA (zp),Y
            (0x31, 0x10, 0, Some((0x2003, Read, 0, Some(0x10)))),  // AND (zp),Y
            (0x8D, 0x06, 0x20, Some((0x2006, Write, 0, None))),    // STA abs
            (0x95, 0xFF, 0, Some((0x0001, Write, 0, None))),       // STA zp,X wraps in page 0
            (0x96, 0xF0, 0, Some((0x00F3, Write, 1, None))),       // STX zp,Y
            (0xB6, 0xFF, 0, Some((0x0002, Load, 1, None))),        // LDX zp,Y wraps
            (0xBE, 0x00, 0x03, Some((0x0303, Load, 1, None))),     // LDX abs,Y
            (0xFE, 0x00, 0x03, Some((0x0302, Modify, 1, None))),   // INC abs,X
            (0x2C, 0x02, 0x20, Some((0x2002, Read, 3, None))),     // BIT abs
            (0xCC, 0x00, 0x03, Some((0x0300, Read, 3, None))),     // CPY abs
            (0x8C, 0x00, 0x03, Some((0x0300, Write, 2, None))),    // STY abs
            (0xBC, 0x00, 0x03, Some((0x0302, Load, 2, None))),     // LDY abs,X
            (0x9E, 0x00, 0x03, None),                              // SHX (unofficial)
            (0x9C, 0x00, 0x03, None),                              // SHY (unofficial)
            (0x4C, 0x00, 0x03, None),                              // JMP abs
            (0x6C, 0x00, 0x03, None),                              // JMP (ind)
            (0x20, 0x00, 0x03, None),                              // JSR
            (0x48, 0, 0, None),                                    // PHA
        ];
        for &(op, lo, hi, want) in table {
            assert_eq!(at(op, lo, hi), want, "opcode {op:02X}");
        }
    }

    #[test]
    fn classes_split_banked_fixed_and_any_bank_ranges() {
        let c = Classes::new(
            &[(4, 0x8100, 0x8102), (255, 0x9000, 0x9000), (255, 0xE000, 0xE001), (255, 0x0600, 0x0601)],
            &[(255, 0xE002, 0xE002)],
        );
        assert_eq!(c.of(4, 0x8100), Class::Translated);
        assert_eq!(c.of(4, 0x8102), Class::Translated);
        assert_eq!(c.of(4, 0x8103), Class::External);
        assert_eq!(c.of(5, 0x8100), Class::External, "another bank's bytes at the same address");
        assert!((0..8).all(|b| c.of(b, 0x9000) == Class::Translated), "bank 255: every bank");
        assert!((0..8).all(|b| c.of(b, 0xE001) == Class::Translated), "the fixed bank ignores the selection");
        assert_eq!(c.of(0, 0xE002), Class::Absorbed);
        assert_eq!(c.of(3, 0x0601), Class::Translated, "code in RAM");
        assert_eq!(c.of(3, 0x0602), Class::External);
    }

    fn entries(diff: &[u8]) -> Vec<(u16, u8)> {
        let n = u32::from_le_bytes(diff[..4].try_into().unwrap()) as usize;
        assert_eq!(diff.len(), 4 + 3 * n);
        diff[4..].chunks(3).map(|e| (u16::from_le_bytes([e[0], e[1]]), e[2])).collect()
    }

    /// The event stream around an absorbed stretch: translated code writes $20, the stretch (a table jump, say)
    /// writes $00 and $10, then translated code puts $00 back. The stretch's event lists its own bytes, and the
    /// next diff lists $00 put back and $20 written before the stretch, not $10 the harness already applied.
    #[test]
    fn a_byte_put_back_after_an_absorbed_stretch_is_in_the_next_diff() {
        let mut last: Mem = Box::new([0; MEM]);
        let mut start = last.clone();
        start[0x20] = 3;
        let mut now = start.clone();
        now[0x00] = 7;
        now[0x10] = 1;
        let mut events = Vec::new();
        close_absorbed(&mut events, 4, &start, &now, &mut last);
        assert_eq!(events[..2], [5, 4]);
        assert_eq!(entries(&events[2..]), [(0x00, 7), (0x10, 1)]);
        let mut mem = now.clone();
        mem[0x00] = 0;
        let mut next = Vec::new();
        diff(&mut next, &last, &mem);
        assert_eq!(entries(&next), [(0x00, 0), (0x20, 3)]);
    }

    /// The same spec recorded twice gives the same bytes (cases and coverage).
    #[test]
    fn recording_is_deterministic() {
        let Some(rom) = test_rom::bytes() else { return };
        let mut states: Vec<_> = std::fs::read_dir(test_rom::repo().join("triforce/states"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "state"))
            .collect();
        states.sort();
        states.truncate(2);
        let dir = std::env::temp_dir().join(format!("asmc-determinism-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Walker_Move (fixed bank) and Goriya_Update (bank 4), with sweeps and forced calls.
        let spec = serde_json::json!({
            "states": states, "frames": 40, "step_every": 4, "seed": 7, "anchor": 0xEB30,
            "translated": [[255, 0xEFD0, 0xF08C], [4, 0x8119, 0x81A0]], "absorbed": [],
            "targets": [
                {"bank": 7, "addr": 0xEFD0, "max_cases": 20, "max_per_state": 5, "code": [], "sweep": 1, "forced": 3},
                {"bank": 4, "addr": 0x8119, "max_cases": 20, "max_per_state": 5, "code": [], "sweep": 1, "forced": 3,
                 "x_also_at": [0x340]},
            ],
        });
        let spec_path = dir.join("spec.json");
        std::fs::write(&spec_path, spec.to_string()).unwrap();
        let run = |name: &str| {
            let out = dir.join(name);
            record(&rom, &spec_path, &out).unwrap();
            (std::fs::read(&out).unwrap(), std::fs::read(out.with_extension("cover.json")).unwrap())
        };
        let first = run("a.bin");
        assert!(first.0.len() > 1000, "the spec records cases");
        assert!(first == run("b.bin"), "two recordings of one spec differ");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// With no play (frames 0), the forced calls are swept: Math_Negate (RAM code $7021) gets its forced calls,
    /// one per start state, and the first of them is a swept origin.
    #[test]
    fn forced_calls_are_swept() {
        let Some(rom) = test_rom::bytes() else { return };
        let states: Vec<_> = ["0_05e_0.state", "0_06e_0.state"]
            .iter()
            .map(|s| test_rom::repo().join("triforce/states").join(s))
            .collect();
        let dir = std::env::temp_dir().join(format!("asmc-forced-sweep-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let spec = serde_json::json!({
            "states": states, "frames": 0, "step_every": 1, "seed": 3, "anchor": 0xEB30,
            "translated": [[255, 0x7021, 0x7026]], "absorbed": [],
            "targets": [{"bank": 1, "addr": 0x7021, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 1,
                         "forced": 2}],
        });
        let spec_path = dir.join("spec.json");
        std::fs::write(&spec_path, spec.to_string()).unwrap();
        let counts = record_counts(&rom, &spec_path, &dir.join("cases.bin")).unwrap();
        assert_eq!(counts, vec![(0, 1, 2)], "(played, swept origins, forced)");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The kinds of each case's events, with the PC of each EXT_ENTER (a reader of the output format).
    fn case_events(out: &[u8]) -> Vec<Vec<(u8, u16)>> {
        let (mut p, mut cases) = (0, Vec::new());
        let skip_diff = |p: &mut usize| {
            let n = u32::from_le_bytes(out[*p..*p + 4].try_into().unwrap()) as usize;
            *p += 4 + 3 * n;
        };
        while p < out.len() {
            let tag = out[p];
            p += 1;
            if tag == 0xFB {
                p += 4 + MEM;
                continue;
            }
            assert_eq!(tag, 0xCA);
            p += 13 + 6;
            skip_diff(&mut p);
            let mut events = Vec::new();
            loop {
                let kind = out[p];
                p += 1;
                match kind {
                    1 => {
                        events.push((1, u16::from_le_bytes([out[p], out[p + 1]])));
                        p += 8;
                        skip_diff(&mut p);
                    }
                    2 => {
                        events.push((2, 0));
                        p += 10;
                        skip_diff(&mut p);
                    }
                    3 | 4 => p += 3,
                    5 => {
                        events.push((5, 0));
                        p += 1;
                        skip_diff(&mut p);
                    }
                    7 => {
                        let n = usize::from(u16::from_le_bytes([out[p], out[p + 1]]));
                        p += 2 + 3 * n;
                        let n = usize::from(u16::from_le_bytes([out[p], out[p + 1]]));
                        p += 2 + 4 * n;
                    }
                    6 => {
                        events.push((6, 0));
                        p += 6;
                        skip_diff(&mut p);
                        break;
                    }
                    _ => panic!("event {kind}"),
                }
            }
            cases.push(events);
        }
        cases
    }

    /// Dec 7 (AsmC7): Obj_Update's table jump (Util_TableJump: PLA PLA, JMP ($0002)) went to an external handler
    /// that tail-jumped into translated code; the stretch ended there (its SP was the handler's own), so the
    /// recording went on in "translated" code after the C had returned. The same shape in RAM code: translated T
    /// sets $02/$03 and JSRs the absorbed table jump, which drops its return address and jumps to external E; E
    /// jumps to translated U, which calls external F and returns (from T's caller). One external stretch, E's,
    /// covers E, U and F, and ends with the case.
    #[test]
    fn an_external_reached_by_a_table_jump_keeps_the_translated_code_it_jumps_to() {
        let Some(rom_bytes) = test_rom::bytes() else { return };
        let rom = Rom::from_ines(&rom_bytes).unwrap();
        let mut nes = ZCore::power_on(rom.clone());
        for _ in 0..120 {
            nes.run_frame(0, false);
        }
        for (at, bytes) in TABLE_TAIL_PROGRAM {
            for (i, &b) in bytes.iter().enumerate() {
                nes.poke(at + i as u16, b);
            }
        }
        let dir = std::env::temp_dir().join(format!("asmc-table-tail-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let state = dir.join("ram-code.state");
        std::fs::write(&state, zcore::state_file::encode(&rom, &nes.snapshot(), 0)).unwrap();
        let spec = serde_json::json!({
            "states": [state], "frames": 0, "step_every": 1, "seed": 1, "anchor": 0xEB30,
            "translated": [[255, 0x0700, 0x070A], [255, 0x0730, 0x0733]], "absorbed": [[255, 0x0710, 0x0714]],
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 0,
                         "forced": 1}],
        });
        let spec_path = dir.join("spec.json");
        std::fs::write(&spec_path, spec.to_string()).unwrap();
        let out = dir.join("cases.bin");
        assert_eq!(record_counts(&rom_bytes, &spec_path, &out).unwrap(), vec![(0, 0, 1)]);
        let cases = case_events(&std::fs::read(&out).unwrap());
        // The table jump's diff, E's stretch (entered at $0720, left at the end), the end.
        assert_eq!(cases, vec![vec![(5, 0), (1, 0x0720), (2, 0), (6, 0)]]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A poked start state gets its RAM writes before recording: the same program as above, given as pokes on a
    /// shipped start state (whose $0700-$0740 hold no such code), records the same events.
    #[test]
    fn a_poked_start_state_has_its_writes() {
        let Some(rom_bytes) = test_rom::bytes() else { return };
        let dir = std::env::temp_dir().join(format!("asmc-poked-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let poke: Vec<(u16, u8)> = TABLE_TAIL_PROGRAM
            .iter()
            .flat_map(|(at, bytes)| bytes.iter().enumerate().map(move |(i, &b)| (at + i as u16, b)))
            .collect();
        let state = test_rom::repo().join("triforce/states/0_05e_0.state");
        let spec = serde_json::json!({
            "states": [{"state": state, "poke": poke}], "frames": 0, "step_every": 1, "seed": 1, "anchor": 0xEB30,
            "translated": [[255, 0x0700, 0x070A], [255, 0x0730, 0x0733]], "absorbed": [[255, 0x0710, 0x0714]],
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 0,
                         "forced": 1}],
        });
        let spec_path = dir.join("spec.json");
        std::fs::write(&spec_path, spec.to_string()).unwrap();
        let out = dir.join("cases.bin");
        assert_eq!(record_counts(&rom_bytes, &spec_path, &out).unwrap(), vec![(0, 0, 1)]);
        assert_eq!(case_events(&std::fs::read(&out).unwrap()), vec![vec![(5, 0), (1, 0x0720), (2, 0), (6, 0)]]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// RAM code: translated T ($0700) points $02/$03 at E and JSRs the absorbed table jump ($0710: PLA PLA, JMP
    /// ($0002)); external E ($0720) JMPs to translated U ($0730), which JSRs external F ($0740) and returns.
    #[rustfmt::skip]
    const TABLE_TAIL_PROGRAM: [(u16, &[u8]); 5] = [
        (0x0700, &[0xA9, 0x20, 0x85, 0x02, 0xA9, 0x07, 0x85, 0x03, 0x20, 0x10, 0x07]),
        (0x0710, &[0x68, 0x68, 0x6C, 0x02, 0x00]),
        (0x0720, &[0x4C, 0x30, 0x07]),
        (0x0730, &[0x20, 0x40, 0x07, 0x60]),
        (0x0740, &[0x60]),
    ];
}

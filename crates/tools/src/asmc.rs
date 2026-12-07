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
//! - **swept**: for up to `sweep` played calls per target, from different start states, each running a translated
//!   instruction or branch direction the calls swept before did not, every RAM byte the translated code read is
//!   set to each of its other 255 values in the machine state at the call's entry, and the routine is run again.
//! - **forced**: `forced` calls per target are started on start states at `anchor` (a routine the NMI handler
//!   calls every frame) with `ZCore::redirect`: PC at the target, its bank selected, A, X, Y taken from the
//!   played calls (or random, X and Y below $14). This reaches routines play does not.
//!
//! A case starts at the target's entry (in its bank) and ends at the RTS/RTI that takes the stack pointer above
//! its entry value (a routine that drops a return address ends with its caller's return). In between, the
//! code is split by where the PC is (a lookup table by bank and address):
//! - translated (the routines the C implements) and absorbed (helpers the C idioms replace, `Util_TableJump`,
//!   `Mmc1_SwitchBank`): hardware register accesses ($2000-$401F) are logged in order; RAM written by absorbed
//!   code is logged as one diff per stretch, with the bank it leaves selected, which the C harness applies;
//! - external (everything else): from the first instruction outside until the PC is back in translated code
//!   with the stack pointer at or above its value on the way out (a callee's own calls back into translated
//!   or absorbed code stay inside it). The C calls an external routine at that point; the harness checks the
//!   C's RAM and argument registers against the entry, then puts the routine's effect in place.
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
//! since the stretch began). A case the NMI interrupts, that runs over its instruction limit, or that reaches an
//! illegal `KIL` opcode is dropped. Beside OUT, `OUT.cover.json` lists per target the translated instructions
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

#[derive(Deserialize)]
pub struct Spec {
    states: Vec<PathBuf>,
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
}

#[derive(Clone, Copy, PartialEq)]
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
    /// Inside an external stretch: its stack pointer on the way out and its instruction count.
    ext: Option<(u8, u32)>,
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

/// The illegal opcodes that jam the CPU.
fn is_kil(op: u8) -> bool {
    op & 0x0F == 0x02 && !matches!(op, 0x82 | 0xA2 | 0xC2 | 0xE2)
}

#[derive(Clone, Copy, PartialEq)]
enum Access {
    Read,
    Write,
    Modify,
}

/// The data address the instruction at `pc` reads or writes (official opcodes; stack and jumps excluded), with
/// the register holding a stored value (0 A, 1 X, 2 Y; 3 none).
fn data_access(nes: &ZCore, pc: u16) -> Option<(u16, Access, u8)> {
    let bus = nes.bus();
    let c = &bus.cpu;
    let op = bus.peek(pc);
    let lo = bus.peek(pc.wrapping_add(1));
    let abs = u16::from_le_bytes([lo, bus.peek(pc.wrapping_add(2))]);
    let zp = |a: u8| u16::from(a);
    let ind = |a: u8| u16::from_le_bytes([bus.peek(zp(a)), bus.peek(zp(a.wrapping_add(1)))]);
    let (aaa, bbb, cc) = (op >> 5, (op >> 2) & 7, op & 3);
    let x = u16::from(c.x);
    let y = u16::from(c.y);
    let (addr, access, reg) = match cc {
        1 => {
            let addr = match bbb {
                0 => ind(lo.wrapping_add(c.x)),
                1 => zp(lo),
                2 => return None,
                3 => abs,
                4 => ind(lo).wrapping_add(y),
                5 => zp(lo.wrapping_add(c.x)),
                6 => abs.wrapping_add(y),
                _ => abs.wrapping_add(x),
            };
            (addr, if aaa == 4 { Access::Write } else { Access::Read }, 0)
        }
        2 => {
            let indexed_y = aaa == 4 || aaa == 5;
            let addr = match bbb {
                1 => zp(lo),
                3 => abs,
                5 => zp(lo.wrapping_add(if indexed_y { c.y } else { c.x })),
                7 => abs.wrapping_add(if indexed_y { y } else { x }),
                _ => return None,
            };
            if aaa == 4 && bbb == 7 {
                return None;
            }
            let access = match aaa {
                4 => Access::Write,
                5 => Access::Read,
                _ => Access::Modify,
            };
            (addr, access, 1)
        }
        0 => {
            let addr = match bbb {
                1 => zp(lo),
                3 => abs,
                5 => zp(lo.wrapping_add(c.x)),
                7 => abs.wrapping_add(x),
                _ => return None,
            };
            match (aaa, bbb) {
                (1, 1 | 3) => (addr, Access::Read, 3),
                (4, 1 | 3 | 5) => (addr, Access::Write, 2),
                (5, _) => (addr, Access::Read, 2),
                (6 | 7, 1 | 3) => (addr, Access::Read, 3),
                _ => return None,
            }
        }
        _ => return None,
    };
    Some((addr, access, reg))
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
        let snapshot = (tier == 0 && self.needs_sweep(t)).then(|| Box::new(nes.snapshot()));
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
    /// returned. Returns the cases that finished. A `KIL` opcode or the NMI drops every open case.
    fn step(&mut self, nes: &mut ZCore, buttons: u8, open_new: bool) -> Vec<Case> {
        let pc = nes.bus().cpu.pc;
        let b = bank(nes);
        let r = regs(nes);
        let op = nes.bus().peek(pc);
        if (pc == self.nmi || is_kil(op)) && !self.active.is_empty() {
            self.active.clear();
        }
        if is_kil(op) {
            return Vec::new();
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
            if let Some((sp, n)) = case.ext {
                if class == Class::Translated && r[4] >= sp {
                    let mem = memory(nes);
                    case.events.push(2);
                    case.events.extend_from_slice(&r);
                    case.events.push(b);
                    case.events.extend_from_slice(&n.to_le_bytes());
                    diff(&mut case.events, &case.last, &mem);
                    case.last = mem;
                    case.ext = None;
                } else {
                    case.ext = Some((sp, n + 1));
                    continue;
                }
            }
            if class != Class::Absorbed
                && let Some(start) = case.absorbed.take()
            {
                close_absorbed(&mut case.events, b, &start, &memory(nes));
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
                    case.ext = Some((r[4], 1));
                    continue;
                }
                Class::Absorbed if case.absorbed.is_none() => case.absorbed = Some(memory(nes)),
                Class::Absorbed => {}
                Class::Translated => {
                    case.covered.insert((b, pc));
                    if let Some((addr, Access::Read | Access::Modify, _)) = access
                        && index(addr).is_some()
                        && !(0x0100..0x0200).contains(&addr)
                    {
                        case.reads.insert(addr);
                    }
                }
            }
            if let Some((addr, kind, reg)) = access
                && (0x2000..0x4020).contains(&addr)
            {
                if kind == Access::Write {
                    case.events.push(3);
                    case.events.extend_from_slice(&addr.to_le_bytes());
                    case.events.push(r[usize::from(reg)]);
                } else if reg == 3 {
                    case.events.push(4);
                    case.events.extend_from_slice(&addr.to_le_bytes());
                    case.events.push(nes.bus().peek(addr));
                } else {
                    pending_reads.push((k, addr, reg));
                }
            }
        }
        nes.step_instruction(buttons);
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
            if case.instructions > case.limit {
                self.active.remove(k);
                continue;
            }
            if (op == 0x60 || op == 0x40) && after[4] > case.entry_sp {
                let mut case = self.active.remove(k);
                let mem = memory(nes);
                if let Some(start) = case.absorbed.take() {
                    close_absorbed(&mut case.events, after_bank, &start, &mem);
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
        done
    }

    /// Runs one case alone, already open at its entry, to its return; None when it was dropped.
    fn run_alone(&mut self, nes: &mut ZCore, case: Case) -> Option<Case> {
        let outer = std::mem::replace(&mut self.active, vec![case]);
        let mut result = None;
        while !self.active.is_empty() {
            if let Some(done) = self.step(nes, 0, false).pop() {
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
            let pc = nes.bus().cpu.pc;
            if is_kil(nes.bus().peek(pc)) {
                break;
            }
            for case in self.step(nes, buttons, true) {
                let t = case.target;
                let path: HashSet<(u8, u16, u8)> = case
                    .covered
                    .iter()
                    .map(|&(b, pc)| (b, pc, 2))
                    .chain(case.branches.iter().map(|&(b, pc, taken)| (b, pc, u8::from(taken))))
                    .collect();
                // A call is swept when its path ran something the calls swept so far did not.
                if case.snapshot.is_some() && self.needs_sweep(t) && !path.is_subset(&self.swept_cover[t]) {
                    self.sweep(nes, &case)?;
                    self.swept[t] += 1;
                    self.swept_states[t].insert(self.state);
                    self.swept_cover[t].extend(path);
                }
                self.finish_played(case);
            }
            guard += 1;
        }
        self.active.clear();
        nes.restore(&start);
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
            if guard > 200_000 || is_kil(nes.bus().peek(nes.bus().cpu.pc)) {
                return Ok(());
            }
            nes.step_instruction(0);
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
            let mut case = self.open(nes, t, 2, MAX_RERUN, base.clone());
            case.frame = 0;
            if let Some(done) = self.run_alone(nes, case) {
                self.write(&done)?;
                self.forced[t] += 1;
            }
        }
        Ok(())
    }
}

/// The RAM an absorbed stretch wrote (nothing when it wrote none and left the bank as it was).
fn close_absorbed(out: &mut Vec<u8>, bank: u8, start: &[u8; MEM], now: &[u8; MEM]) {
    out.push(5);
    out.push(bank);
    diff(out, start, now);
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
    for (s, path) in spec.states.iter().enumerate() {
        let playing = (0..n).any(|t| rec.wanted(t));
        let forcing = (0..n).any(|t| rec.forced[t] < spec.targets[t].forced);
        if !playing && !forcing {
            break;
        }
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let file = zcore::state_file::decode(&rom, &bytes).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        rec.state = s as u16;
        if forcing {
            nes.restore(&file.machine);
            nes.run_frame(0, false);
            rec.forced_calls(&mut nes)?;
        }
        if playing {
            nes.restore(&file.machine);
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
    for t in 0..n {
        println!("target {t}: {} played ({} swept origins, {} forced)", rec.counts[t], rec.swept[t], rec.forced[t]);
    }
    Ok(0)
}

//! `tf asmc-record`: records real calls of chosen Zelda routines, for the pseudo-C proof of
//! `zelda-asm/c/` (`scripts/asmc/prove.py` writes the spec, reads the cases and runs the C on them).
//!
//! The game is played from start states with random held directions and A/B presses; on sampled frames it is
//! single-stepped (`ZCore::step_instruction`). When the PC reaches a target routine's entry (in its bank) a case
//! starts: the registers and all of RAM and battery RAM are kept. The case ends at the RTS/RTI that takes the
//! stack pointer above its entry value (a routine that drops a return address ends with its caller's return).
//! Every call in the stepped frames is recorded; of those of one start state, `max_per_state` per target are kept
//! at random (reservoir sampling), so the cases spread over the frames played, until a target has `max_cases`.
//! A call that runs a translated instruction no kept case ran is kept as well, and a target goes on being
//! recorded past `max_cases` while an instruction of its routine (`code` in the spec) has not run.
//!
//! In between, the code is split by where the PC is:
//! - translated (the routines the C implements) and absorbed (helpers the C idioms replace, `Util_TableJump`,
//!   `Mmc1_SwitchBank`): hardware register accesses ($2000-$401F) are logged in order; RAM written by absorbed
//!   code is logged as one diff per stretch, which the C harness applies (the C does not repeat those writes);
//! - external (everything else): from the first instruction outside until the PC is back in translated or
//!   absorbed code with the stack pointer at or above its value on the way out (a callee's own calls back into
//!   translated code stay inside it). The C calls an external routine at that point; the harness checks the
//!   C's RAM and argument registers against the entry, then puts the routine's effect (the RAM diff and its
//!   result registers) in place.
//!
//! Output, little-endian, one record per case:
//! `0xCA, target u16, state u16, frame u32, bank u8, a x y p sp, RAM $0000-$07FF, battery RAM $6000-$7FFF`,
//! then events, the last of them END:
//! - 1 EXT_ENTER `pc u16, bank u8, a x y p sp, diff`
//! - 2 EXT_LEAVE `a x y p sp, instructions u32, diff`
//! - 3 HW_WRITE `addr u16, value u8`; 4 HW_READ `addr u16, value u8`
//! - 5 ABSORBED `diff`
//! - 6 END `a x y p, lowest sp u8, diff`
//!
//! A diff is `count u32` then `addr u16, value u8` per changed byte since the last diff of the case (absorbed:
//! since the stretch began). A case the NMI interrupts, or one that runs over 2,000,000 instructions, is dropped.
//! Beside OUT, `OUT.cover.json` lists per target the translated instructions (`[bank, address]`) its kept cases
//! ran.

use anyhow::{Context, Result, ensure};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use zcore::mapper::Mapper;
use zcore::{Rom, ZCore};

const MEM: usize = 0x2800;
const MAX_INSTRUCTIONS: u64 = 2_000_000;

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
}

#[derive(Deserialize)]
struct Target {
    bank: u8,
    addr: u16,
    max_cases: usize,
    max_per_state: usize,
    /// The addresses of the target routine's instructions.
    code: Vec<u16>,
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Translated,
    Absorbed,
    External,
}

struct Ranges(Vec<(u8, u16, u16)>);

impl Ranges {
    fn has(&self, bank: u8, pc: u16) -> bool {
        self.0.iter().any(|&(b, lo, hi)| pc >= lo && pc <= hi && (b == 255 || !(0x8000..0xC000).contains(&pc) || b == bank))
    }
}

struct Case {
    target: usize,
    entry_sp: u8,
    min_sp: u8,
    instructions: u64,
    out: Vec<u8>,
    last: Box<[u8; MEM]>,
    /// Inside an external stretch: its stack pointer on the way out and its instruction count.
    ext: Option<(u8, u32)>,
    /// Memory when the current absorbed stretch began.
    absorbed: Option<Box<[u8; MEM]>>,
    /// Translated instructions run (bank, address).
    covered: HashSet<(u8, u16)>,
}

/// A finished case: its record and the translated instructions it ran.
type Kept = (Vec<u8>, HashSet<(u8, u16)>);

fn memory(nes: &ZCore) -> Box<[u8; MEM]> {
    let mut m = Box::new([0u8; MEM]);
    m[..0x800].copy_from_slice(nes.ram());
    m[0x800..].copy_from_slice(nes.prg_ram());
    m
}

fn address(i: usize) -> u16 {
    if i < 0x800 { i as u16 } else { (0x6000 + i - 0x800) as u16 }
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

/// A hardware register ($2000-$401F) the instruction at `pc` reads or writes: (address, is_write, register
/// holding the value: 0 A, 1 X, 2 Y, 3 none).
fn hardware_access(nes: &ZCore, pc: u16) -> Option<(u16, bool, u8)> {
    let bus = nes.bus();
    let c = &bus.cpu;
    let op = bus.peek(pc);
    let lo = bus.peek(pc.wrapping_add(1));
    let abs = u16::from_le_bytes([lo, bus.peek(pc.wrapping_add(2))]);
    let ind = |zp: u8| u16::from_le_bytes([bus.peek(u16::from(zp)), bus.peek(u16::from(zp.wrapping_add(1)))]);
    let (addr, write, reg) = match op {
        0x8D => (abs, true, 0),
        0x9D => (abs.wrapping_add(u16::from(c.x)), true, 0),
        0x99 => (abs.wrapping_add(u16::from(c.y)), true, 0),
        0x91 => (ind(lo).wrapping_add(u16::from(c.y)), true, 0),
        0x81 => (ind(lo.wrapping_add(c.x)), true, 0),
        0x8E => (abs, true, 1),
        0x8C => (abs, true, 2),
        0xAD => (abs, false, 0),
        0xBD => (abs.wrapping_add(u16::from(c.x)), false, 0),
        0xB9 => (abs.wrapping_add(u16::from(c.y)), false, 0),
        0xB1 => (ind(lo).wrapping_add(u16::from(c.y)), false, 0),
        0xAE => (abs, false, 1),
        0xBE => (abs.wrapping_add(u16::from(c.y)), false, 1),
        0xAC => (abs, false, 2),
        0xBC => (abs.wrapping_add(u16::from(c.x)), false, 2),
        0x2C => (abs, false, 3),
        _ => return None,
    };
    ((0x2000..0x4020).contains(&addr)).then_some((addr, write, reg))
}

struct Recorder<'a> {
    spec: &'a Spec,
    translated: Ranges,
    absorbed: Ranges,
    nmi: u16,
    active: Vec<Case>,
    /// Per target: cases written.
    counts: Vec<usize>,
    /// Per target, this start state: calls finished, the ones kept at random (at most `max_per_state`), and
    /// the ones kept because they ran a translated instruction no kept or written case had run.
    seen: Vec<usize>,
    kept: Vec<Vec<Kept>>,
    novel: Vec<Vec<Kept>>,
    rng: ChaCha8Rng,
    /// Per target: the translated instructions its written cases ran.
    covered: Vec<HashSet<(u8, u16)>>,
    out: std::io::BufWriter<std::fs::File>,
    state: u16,
    frame: u32,
}

impl Recorder<'_> {
    fn class(&self, bank: u8, pc: u16) -> Class {
        if self.translated.has(bank, pc) {
            Class::Translated
        } else if self.absorbed.has(bank, pc) {
            Class::Absorbed
        } else {
            Class::External
        }
    }

    /// A target is recorded until it has `max_cases`, and after that while some instruction of its routine
    /// (`code`) has not run in a written case.
    fn wanted(&self, t: usize) -> bool {
        let target = &self.spec.targets[t];
        self.counts[t] < target.max_cases || target.code.iter().any(|&pc| !self.covered[t].iter().any(|c| c.1 == pc))
    }

    /// Keeps a finished call of target `t`: always when it ran a new instruction, else by reservoir sampling
    /// of the state's calls (while the target has fewer than `max_cases`).
    fn finish(&mut self, t: usize, kept: Kept) {
        let known = |p: &(u8, u16)| {
            self.covered[t].contains(p) || self.kept[t].iter().chain(&self.novel[t]).any(|k| k.1.contains(p))
        };
        if !kept.1.iter().all(known) {
            self.novel[t].push(kept);
            return;
        }
        if self.counts[t] >= self.spec.targets[t].max_cases {
            return;
        }
        let m = self.spec.targets[t].max_per_state;
        self.seen[t] += 1;
        if self.kept[t].len() < m {
            self.kept[t].push(kept);
        } else {
            let j = self.rng.random_range(0..self.seen[t]);
            if j < m {
                self.kept[t][j] = kept;
            }
        }
    }

    /// Writes the cases kept from the state just played: the new-instruction ones, then the sampled ones while
    /// the target has fewer than `max_cases`.
    fn end_state(&mut self) -> Result<()> {
        for t in 0..self.kept.len() {
            let novel = std::mem::take(&mut self.novel[t]);
            let sampled = std::mem::take(&mut self.kept[t]);
            let room = self.spec.targets[t].max_cases.saturating_sub(self.counts[t] + novel.len());
            for (record, covered) in novel.into_iter().chain(sampled.into_iter().take(room)) {
                self.out.write_all(&record)?;
                self.covered[t].extend(covered);
                self.counts[t] += 1;
            }
            self.seen[t] = 0;
        }
        Ok(())
    }

    /// One instruction: open cases at a target entry, log it, run it, close cases that returned.
    fn step(&mut self, nes: &mut ZCore, buttons: u8) {
        let pc = nes.bus().cpu.pc;
        let b = bank(nes);
        let r = regs(nes);
        if pc == self.nmi && !self.active.is_empty() {
            self.active.clear();
        }
        for t in 0..self.spec.targets.len() {
            let target = &self.spec.targets[t];
            if target.addr == pc && (!(0x8000..0xC000).contains(&pc) || target.bank == b) && self.wanted(t) {
                let mem = memory(nes);
                let mut out = vec![0xCA];
                out.extend_from_slice(&(t as u16).to_le_bytes());
                out.extend_from_slice(&self.state.to_le_bytes());
                out.extend_from_slice(&self.frame.to_le_bytes());
                out.push(b);
                out.extend_from_slice(&r);
                out.extend_from_slice(&mem[..]);
                self.active.push(Case {
                    target: t,
                    entry_sp: r[4],
                    min_sp: r[4],
                    instructions: 0,
                    out,
                    last: mem,
                    ext: None,
                    absorbed: None,
                    covered: HashSet::new(),
                });
            }
        }
        let class = self.class(b, pc);
        let mut pending_reads = Vec::new();
        for (k, case) in self.active.iter_mut().enumerate() {
            if let Some((sp, n)) = case.ext {
                if class != Class::External && r[4] >= sp {
                    let mem = memory(nes);
                    case.out.push(2);
                    case.out.extend_from_slice(&r);
                    case.out.extend_from_slice(&n.to_le_bytes());
                    diff(&mut case.out, &case.last, &mem);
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
                close_absorbed(&mut case.out, &start, &memory(nes));
            }
            match class {
                Class::External => {
                    let mem = memory(nes);
                    case.out.push(1);
                    case.out.extend_from_slice(&pc.to_le_bytes());
                    case.out.push(b);
                    case.out.extend_from_slice(&r);
                    diff(&mut case.out, &case.last, &mem);
                    case.last = mem;
                    case.ext = Some((r[4], 1));
                    continue;
                }
                Class::Absorbed if case.absorbed.is_none() => case.absorbed = Some(memory(nes)),
                Class::Absorbed => {}
                Class::Translated => {
                    case.covered.insert((b, pc));
                }
            }
            if let Some((addr, write, reg)) = hardware_access(nes, pc) {
                if write {
                    case.out.push(3);
                    case.out.extend_from_slice(&addr.to_le_bytes());
                    case.out.push(r[usize::from(reg)]);
                } else if reg == 3 {
                    case.out.push(4);
                    case.out.extend_from_slice(&addr.to_le_bytes());
                    case.out.push(nes.bus().peek(addr));
                } else {
                    pending_reads.push((k, addr, reg));
                }
            }
        }
        let op = nes.bus().peek(pc);
        nes.step_instruction(buttons);
        let after = regs(nes);
        for (k, addr, reg) in pending_reads {
            let case = &mut self.active[k];
            case.out.push(4);
            case.out.extend_from_slice(&addr.to_le_bytes());
            case.out.push(after[usize::from(reg)]);
        }
        let mut k = 0;
        while k < self.active.len() {
            let case = &mut self.active[k];
            case.min_sp = case.min_sp.min(after[4]);
            case.instructions += 1;
            if case.instructions > MAX_INSTRUCTIONS {
                self.active.remove(k);
                continue;
            }
            if (op == 0x60 || op == 0x40) && after[4] > case.entry_sp {
                let mut case = self.active.remove(k);
                let mem = memory(nes);
                if let Some(start) = case.absorbed.take() {
                    close_absorbed(&mut case.out, &start, &mem);
                }
                if let Some((_, n)) = case.ext.take() {
                    case.out.push(2);
                    case.out.extend_from_slice(&after);
                    case.out.extend_from_slice(&n.to_le_bytes());
                    diff(&mut case.out, &case.last, &mem);
                    case.last = mem.clone();
                }
                case.out.push(6);
                case.out.extend_from_slice(&after[..4]);
                case.out.push(case.min_sp);
                diff(&mut case.out, &case.last, &mem);
                self.finish(case.target, (case.out, case.covered));
                continue;
            }
            k += 1;
        }
    }
}

/// The RAM an absorbed stretch wrote (nothing when it wrote none).
fn close_absorbed(out: &mut Vec<u8>, start: &[u8; MEM], now: &[u8; MEM]) {
    if start[..] != now[..] {
        out.push(5);
        diff(out, start, now);
    }
}

/// Random play: a held direction (or none) for 8-40 frames, A and B pressed now and then.
struct Player {
    rng: ChaCha8Rng,
    dir: u8,
    left: u32,
}

impl Player {
    fn buttons(&mut self) -> u8 {
        if self.left == 0 {
            self.dir = [0, 0x10, 0x20, 0x40, 0x80][self.rng.random_range(0..5usize)];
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
    let mut rec = Recorder {
        spec: &spec,
        translated: Ranges(spec.translated.clone()),
        absorbed: Ranges(spec.absorbed.clone()),
        nmi,
        active: Vec::new(),
        counts: vec![0; n],
        seen: vec![0; n],
        kept: (0..n).map(|_| Vec::new()).collect(),
        novel: (0..n).map(|_| Vec::new()).collect(),
        rng: ChaCha8Rng::seed_from_u64(spec.seed),
        covered: vec![HashSet::new(); n],
        out: std::io::BufWriter::new(std::fs::File::create(out).with_context(|| format!("creating {}", out.display()))?),
        state: 0,
        frame: 0,
    };
    for (s, path) in spec.states.iter().enumerate() {
        if (0..n).all(|t| !rec.wanted(t)) {
            break;
        }
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let file = zcore::state_file::decode(&rom, &bytes).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        nes.restore(&file.machine);
        rec.state = s as u16;
        let mut player = Player { rng: ChaCha8Rng::seed_from_u64(spec.seed ^ s as u64), dir: 0, left: 0 };
        for f in 0..spec.frames {
            rec.frame = f as u32;
            let buttons = player.buttons();
            if f % spec.step_every == 0 {
                // The frame is stepped, then run again from the same state with the same buttons, so play goes
                // on as if nothing had been stepped.
                let start = nes.snapshot();
                let ppu_frame = nes.bus().ppu.frame_count;
                let mut guard = 0u32;
                while nes.bus().ppu.frame_count == ppu_frame && guard < 400_000 {
                    rec.step(&mut nes, buttons);
                    guard += 1;
                }
                rec.active.clear();
                nes.restore(&start);
            }
            nes.run_frame(buttons, false);
        }
        rec.end_state()?;
    }
    rec.out.flush()?;
    let cover: Vec<Vec<(u8, u16)>> = rec
        .covered
        .iter()
        .map(|s| {
            let mut v: Vec<_> = s.iter().copied().collect();
            v.sort_unstable();
            v
        })
        .collect();
    let cover_path = out.with_extension("cover.json");
    std::fs::write(&cover_path, serde_json::to_string(&cover)?)
        .with_context(|| format!("writing {}", cover_path.display()))?;
    for (t, n) in rec.counts.iter().enumerate() {
        println!("target {t}: {n} cases");
    }
    Ok(0)
}

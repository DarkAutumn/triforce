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
//!   translated instruction or branch direction the calls swept before did not, every RAM byte the target's own
//!   code (`own`) read (with the zero-page pointers of its `(zp,X)` and `(zp),Y` accesses) is set to each of its
//!   other 255 values in the machine state at the call's entry, and the routine is run again; a byte only its
//!   translated callees read is set to its edge values only (`EDGE_VALUES` and the original ± 1). Sweeps are
//!   capped by size, per target (`max_swept_events`, `max_swept_bytes`); every new-path call left unswept or swept
//!   in part is counted by reason (`Unswept`) and written to `OUT.cover.json`.
//! - **forced**: `forced` calls per target are started on start states at `anchor` (a routine the NMI handler
//!   calls every frame) with `ZCore::redirect`: PC at the target, its bank selected, A, X, Y taken from the
//!   played calls (or random, X and Y below $14), and X also written to the target's `x_also_at` addresses
//!   (the "current object" byte of a routine that runs on it). This reaches routines play does not. A state is
//!   played before its forced calls are made, so played calls claim its sweep and give the forced registers. A
//!   forced call with random registers is swept only when the target has no played calls to take them from.
//!
//! A start state is a TFZSTATE file, or `{"state": path, "poke": [[addr, value], ...]}`: the file with RAM bytes
//! written on loading and again at the anchor before each forced call, for combinations play never gives (the C
//! proof marks their cases poked). A byte the game rewrites in play is the game's again after its first write.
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
//!   the entry, then puts the routine's effect in place. The limit of the rule: translated code that branches
//!   or jumps at its own level into external code which jumps back into it (a detour, not a tail call) has the
//!   rest of its run inside the stretch, uncompared, until a return reaches SP + 2.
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
/// A call whose events take more bytes than this is not swept, and a byte's sweep stops at its
/// `MAX_LONG_RERUNS`th rerun that takes more: each of the 255 reruns per RAM byte read would replay them. Played
/// calls take under 2.5 KiB (33,000 across the slices' runs, Dec 8); forced calls of Door_LayOut_LoopHalves with X
/// out of its domain took 30-300 KB, and their sweeps 1.1 GB in 8 minutes. Caps on size, not time: a rerun past
/// `MAX_RERUN` is dropped, uncounted.
const MAX_SWEPT_EVENTS: usize = 16 * 1024;
/// Long reruns a byte's sweep takes before it stops: a few values out of range (a count-down bound of 0, swept
/// first, is the longest) leave the byte's in-range values swept.
const MAX_LONG_RERUNS: usize = 8;
/// The events of one target's swept cases, past which it takes no more sweeps (a run's total is per target).
const MAX_SWEPT_BYTES: usize = 256 << 20;

/// How a sweep ended.
#[derive(Clone, Copy, PartialEq)]
enum Sweep {
    /// Every value of every byte read was run.
    Whole,
    /// A byte stopped at its `MAX_LONG_RERUNS`th long rerun: the call's path counts as swept, so later calls on it
    /// do not repeat the same cut.
    LongReruns,
    /// The target's budget ran out: the path stays open for a later call (none is swept past the budget).
    Budget,
}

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

    /// Its RAM writes (none for a plain file).
    fn pokes(&self) -> &[(u16, u8)] {
        match self {
            StartState::File(_) => &[],
            StartState::Poked { poke, .. } => poke,
        }
    }

    /// Loads the machine: the file's, then the pokes.
    fn load(&self, nes: &mut ZCore, machine: &MachineState) {
        nes.restore(machine);
        for &(addr, value) in self.pokes() {
            nes.poke(addr, value);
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
    /// The sweep caps; `MAX_SWEPT_EVENTS` and `MAX_SWEPT_BYTES` unless given (the tests set them low).
    #[serde(default = "max_swept_events")]
    max_swept_events: usize,
    #[serde(default = "max_swept_bytes")]
    max_swept_bytes: usize,
}

fn max_swept_events() -> usize {
    MAX_SWEPT_EVENTS
}

fn max_swept_bytes() -> usize {
    MAX_SWEPT_BYTES
}

/// Per target, the calls on a path no sweep had run that were not swept, or swept in part, and why; and what its
/// swept calls swept at edge values only (`callee_reads`, `no_own_reads`; `Target::own`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Unswept {
    /// Its events took more than `max_swept_events`.
    long: usize,
    /// The target's swept cases had taken `max_swept_bytes`.
    budget: usize,
    /// A forced call with random registers while played calls gave the target registers.
    random: usize,
    /// Swept in part: the budget ran out, or a byte stopped at its `MAX_LONG_RERUNS`th rerun over
    /// `max_swept_events` (`Sweep`).
    cut_short: usize,
    /// Bytes, summed over the swept calls, that only the call's translated callees read: swept with the edge
    /// values (`EDGE_VALUES`, the original ± 1) only.
    callee_reads: usize,
    /// Swept calls whose own code read no RAM: swept at their callees' bytes' edge values only.
    no_own_reads: usize,
}

impl Unswept {
    fn json(&self) -> serde_json::Value {
        serde_json::json!({ "long": self.long, "budget": self.budget, "random": self.random,
                            "cut_short": self.cut_short, "callee_reads": self.callee_reads,
                            "no_own_reads": self.no_own_reads })
    }
}

/// The values a byte only translated callees read is swept with (with its original ± 1): zero, sign and
/// carry edges of their results, at about 3% of a full sweep. Callees get full sweeps in their own proofs.
const EDGE_VALUES: [u8; 5] = [0x00, 0x01, 0x7F, 0x80, 0xFF];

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
    /// `[bank, first, last]` ranges of the target routine's own code (bank 255 = any). Only RAM its own
    /// instructions read is swept: its translated callees are proven in their own right, and sweeping their reads
    /// grows with every routine translated. Empty: every translated instruction of the call counts as its own.
    #[serde(default)]
    own: Vec<(u8, u16, u16)>,
}

impl Target {
    fn owns(&self, bank: u8, pc: u16) -> bool {
        self.own.is_empty()
            || self.own.iter().any(|&(b, first, last)| {
                (first..=last).contains(&pc) && (b == 255 || b == bank || !(0x8000..0xC000).contains(&pc))
            })
    }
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
    /// RAM addresses the target's own code read (`Target::own`), and those only its translated callees read.
    reads: HashSet<u16>,
    callee_reads: HashSet<u16>,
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
    /// Per target: played cases written, swept origins used, forced cases made, calls not swept or swept in part
    /// (`Unswept`), register samples of played calls.
    counts: Vec<usize>,
    swept: Vec<usize>,
    swept_states: Vec<HashSet<u16>>,
    /// Per target: the translated instructions (taken 2) and branch directions the swept calls so far ran.
    swept_cover: Vec<HashSet<(u8, u16, u8)>>,
    forced: Vec<usize>,
    unswept: Vec<Unswept>,
    /// Per target: the bytes of events its swept cases took.
    swept_bytes: Vec<usize>,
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

impl<'a> Recorder<'a> {
    /// A recorder of `spec` writing to `out`; `nmi`: the NMI handler's address.
    fn new(spec: &'a Spec, nmi: u16, out: &Path) -> Result<Self> {
        let n = spec.targets.len();
        let mut targets_at: HashMap<u16, Vec<usize>> = HashMap::new();
        for (t, target) in spec.targets.iter().enumerate() {
            targets_at.entry(target.addr).or_default().push(t);
        }
        let file = std::fs::File::create(out).with_context(|| format!("creating {}", out.display()))?;
        Ok(Recorder {
            spec,
            classes: Classes::new(&spec.translated, &spec.absorbed),
            targets_at,
            nmi,
            active: Vec::new(),
            counts: vec![0; n],
            swept: vec![0; n],
            swept_states: vec![HashSet::new(); n],
            swept_cover: vec![HashSet::new(); n],
            forced: vec![0; n],
            unswept: vec![Unswept::default(); n],
            swept_bytes: vec![0; n],
            samples: vec![Vec::new(); n],
            seen: vec![0; n],
            kept: (0..n).map(|_| Vec::new()).collect(),
            novel: (0..n).map(|_| Vec::new()).collect(),
            rng: ChaCha8Rng::seed_from_u64(spec.seed),
            covered: vec![HashSet::new(); n],
            branches: vec![HashSet::new(); n],
            out: std::io::BufWriter::new(file),
            bases: HashMap::new(),
            next_base: 0,
            state: 0,
            frame: 0,
            frame_base: None,
        })
    }
}

impl Recorder<'_> {
    fn code_done(&self, t: usize) -> bool {
        self.spec.targets[t].code.iter().all(|&pc| self.covered[t].iter().any(|c| c.1 == pc))
    }

    /// A played call of `t` is recorded until the target has `max_cases` and all its instructions ran.
    fn wanted(&self, t: usize) -> bool {
        self.counts[t] < self.spec.targets[t].max_cases || !self.code_done(t)
    }

    /// Whether a call of `t` could still take a sweep slot on this start state (its machine is kept for it).
    fn needs_sweep(&self, t: usize) -> bool {
        self.slot_open(t) && self.swept_bytes[t] < self.spec.max_swept_bytes
    }

    fn slot_open(&self, t: usize) -> bool {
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
            callee_reads: HashSet::new(),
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
                        let reads = if self.spec.targets[case.target].owns(b, pc) {
                            &mut case.reads
                        } else {
                            &mut case.callee_reads
                        };
                        if a.kind != Access::Write && sweepable(a.addr) {
                            reads.insert(a.addr);
                        }
                        if let Some(p) = a.pointer {
                            reads.extend([u16::from(p), u16::from(p.wrapping_add(1))]);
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

    /// Sweeps a kept call: each RAM byte its translated code read, set to each other value at the entry, while the
    /// target's swept cases are within `max_swept_bytes`; a byte's values stop at its `MAX_LONG_RERUNS`th rerun over
    /// `max_swept_events`.
    fn sweep(&mut self, nes: &mut ZCore, origin: &Case) -> Result<Sweep> {
        let t = origin.target;
        let snapshot = origin.snapshot.as_ref().expect("a sweep origin keeps its machine");
        let resume = nes.snapshot();
        let base = origin.entry.clone();
        let mut own: Vec<u16> = origin.reads.iter().copied().collect();
        own.sort_unstable();
        let mut callees: Vec<u16> = origin.callee_reads.difference(&origin.reads).copied().collect();
        callees.sort_unstable();
        let mut how = Sweep::Whole;
        for (addr, full) in own.into_iter().map(|a| (a, true)).chain(callees.into_iter().map(|a| (a, false))) {
            if self.swept_bytes[t] >= self.spec.max_swept_bytes {
                how = Sweep::Budget;
                break;
            }
            let original = origin.entry[index(addr).expect("RAM")];
            let mut values: Vec<u8> = if full {
                (0..=255).collect()
            } else {
                EDGE_VALUES.into_iter().chain([original.wrapping_sub(1), original.wrapping_add(1)]).collect()
            };
            values.sort_unstable();
            values.dedup();
            let mut long = 0;
            for value in values {
                if value == original {
                    continue;
                }
                nes.restore(snapshot);
                nes.poke(addr, value);
                let mut case = self.open(nes, t, 1, MAX_RERUN, base.clone());
                case.frame = origin.frame;
                if let Some(done) = self.run_alone(nes, case) {
                    self.swept_bytes[t] += done.events.len();
                    self.write(&done)?;
                    if done.events.len() > self.spec.max_swept_events {
                        long += 1;
                        if long == MAX_LONG_RERUNS {
                            how = Sweep::LongReruns;
                            break;
                        }
                    }
                }
            }
        }
        nes.restore(&resume);
        Ok(how)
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
                self.sweep_if_new(nes, &case, false)?;
                self.finish_played(case);
            }
            guard += 1;
        }
        self.active.clear();
        nes.restore(&start);
        Ok(())
    }

    /// Sweeps a played or forced call when the target still takes sweeps on this start state and the call's path
    /// ran an instruction or branch direction the calls swept so far did not. Such a call left unswept, or swept in
    /// part, is counted by reason (`Unswept`); `random`: a forced call with random registers the rule leaves out.
    fn sweep_if_new(&mut self, nes: &mut ZCore, case: &Case, random: bool) -> Result<()> {
        let t = case.target;
        // A call that read no RAM has nothing to sweep: it keeps no slot. Its target then takes a snapshot on every
        // played call while it is recorded (`open`, `wanted`), as does one whose paths were all swept already;
        // marking the state instead would deny the slot to a later call on it that reads RAM.
        if (case.reads.is_empty() && case.callee_reads.is_empty()) || !self.slot_open(t) {
            return Ok(());
        }
        let path: HashSet<(u8, u16, u8)> = case
            .covered
            .iter()
            .map(|&(b, pc)| (b, pc, 2))
            .chain(case.branches.iter().map(|&(b, pc, taken)| (b, pc, u8::from(taken))))
            .collect();
        if path.is_subset(&self.swept_cover[t]) {
            return Ok(());
        }
        // Left unswept: no slot, no state, no path taken, so another call on the same path still can be swept.
        let skipped = &mut self.unswept[t];
        if random {
            skipped.random += 1;
        } else if case.events.len() > self.spec.max_swept_events {
            skipped.long += 1;
        } else if self.swept_bytes[t] >= self.spec.max_swept_bytes || case.snapshot.is_none() {
            skipped.budget += 1;
        } else {
            let how = self.sweep(nes, case)?;
            self.swept[t] += 1;
            self.swept_states[t].insert(self.state);
            if how != Sweep::Budget {
                self.swept_cover[t].extend(path);
            }
            if how != Sweep::Whole {
                self.unswept[t].cut_short += 1;
            }
            self.unswept[t].callee_reads += case.callee_reads.difference(&case.reads).count();
            self.unswept[t].no_own_reads += usize::from(case.reads.is_empty());
        }
        Ok(())
    }

    /// Forced calls on this start state: at the anchor, each target that still needs them is started once, the
    /// state's pokes written again first (`pokes`).
    fn forced_calls(&mut self, nes: &mut ZCore, pokes: &[(u16, u8)]) -> Result<()> {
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
            for &(addr, value) in pokes {
                nes.poke(addr, value);
            }
            let target = &self.spec.targets[t];
            // Random registers are often outside the routine's domain (an index past its tables, a loop that runs
            // on): such a call is swept only when play gave the target no registers to start from.
            let random = self.samples[t].is_empty() || self.rng.random_range(0..4) == 0;
            let regs = if random {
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
                self.sweep_if_new(nes, &done, random && !self.samples[t].is_empty())?;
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
    for (t, (played, swept, forced, u)) in record_counts(rom_bytes, spec_path, out)?.into_iter().enumerate() {
        let notes: Vec<String> = [(u.long, "too long"), (u.budget, "over budget"), (u.random, "random registers"),
                                  (u.cut_short, "swept in part"), (u.callee_reads, "callee-read bytes at edges"),
                                  (u.no_own_reads, "with no own reads")]
            .iter()
            .filter(|(n, _)| *n > 0)
            .map(|(n, why)| format!("{n} {why}"))
            .collect();
        let unswept = if notes.is_empty() { String::new() } else { format!("; unswept: {}", notes.join(", ")) };
        println!("target {t}: {played} played ({swept} swept origins, {forced} forced{unswept})");
    }
    Ok(0)
}

/// Per target: played calls written, swept origins (played or forced calls swept), forced calls written, the
/// new-path calls not swept or swept in part.
type Counts = (usize, usize, usize, Unswept);

/// Records the spec's calls into `out` (and `OUT.cover.json`); its `Counts` per target.
fn record_counts(rom_bytes: &[u8], spec_path: &Path, out: &Path) -> Result<Vec<Counts>> {
    let spec: Spec = serde_json::from_str(
        &std::fs::read_to_string(spec_path).with_context(|| format!("reading {}", spec_path.display()))?,
    )?;
    ensure!(spec.step_every > 0, "step_every must be at least 1");
    ensure!(spec.states.len() <= 1 << 16, "{} start states: at most 65,536 (the case records' state is u16)",
            spec.states.len());
    for start in &spec.states {
        for &(addr, _) in start.pokes() {
            ensure!(index(addr).is_some(), "{}: poke ${addr:04X} is not RAM or battery RAM", start.path().display());
        }
    }
    let rom = Rom::from_ines(rom_bytes).context("zcore ROM")?;
    let mut nes = ZCore::power_on(rom.clone());
    let nmi = u16::from_le_bytes([nes.bus().peek(0xFFFA), nes.bus().peek(0xFFFB)]);
    let mut rec = Recorder::new(&spec, nmi, out)?;
    let n = spec.targets.len();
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
        // Play first: played calls claim the state's sweep and give the forced calls their registers.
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
        if forcing {
            start.load(&mut nes, &file.machine);
            nes.run_frame(0, false);
            rec.forced_calls(&mut nes, start.pokes())?;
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
            serde_json::json!({ "instructions": pcs, "branches": br, "unswept": rec.unswept[t].json() })
        })
        .collect();
    let cover_path = out.with_extension("cover.json");
    std::fs::write(&cover_path, serde_json::to_string(&cover)?)
        .with_context(|| format!("writing {}", cover_path.display()))?;
    Ok((0..n).map(|t| (rec.counts[t], rec.swept[t], rec.forced[t], rec.unswept[t])).collect())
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

    /// One recorded case as the tests look at it: its header, its RAM at entry (base and entry diff, `MEM`
    /// layout), its events (1 ENTER with the PC, 2 LEAVE with the instruction count, 5 ABSORB, 6 END) and its
    /// COVER lists.
    #[derive(Debug)]
    struct Rec {
        tier: u8,
        state: u16,
        bank: u8,
        regs: [u8; 5],
        entry: Vec<u8>,
        events: Vec<(u8, u32)>,
        cover: Vec<u16>,
        branches: Vec<(u16, bool)>,
    }

    fn parse(out: &[u8]) -> Vec<Rec> {
        let (mut p, mut bases, mut cases) = (0, HashMap::new(), Vec::new());
        let u16_at = |p: usize| u16::from_le_bytes([out[p], out[p + 1]]);
        let u32_at = |p: usize| u32::from_le_bytes(out[p..p + 4].try_into().unwrap());
        let diff = |p: &mut usize, mem: Option<&mut Vec<u8>>| {
            let n = u32_at(*p) as usize;
            if let Some(mem) = mem {
                for e in out[*p + 4..*p + 4 + 3 * n].chunks(3) {
                    mem[index(u16::from_le_bytes([e[0], e[1]])).unwrap()] = e[2];
                }
            }
            *p += 4 + 3 * n;
        };
        while p < out.len() {
            let tag = out[p];
            p += 1;
            if tag == 0xFB {
                bases.insert(u32_at(p), out[p + 4..p + 4 + MEM].to_vec());
                p += 4 + MEM;
                continue;
            }
            assert_eq!(tag, 0xCA);
            let (tier, state, base, bank) = (out[p], u16_at(p + 3), u32_at(p + 9), out[p + 13]);
            let regs: [u8; 5] = out[p + 14..p + 19].try_into().unwrap();
            p += 19;
            let mut entry = bases[&base].clone();
            diff(&mut p, Some(&mut entry));
            let (mut events, mut cover, mut branches) = (Vec::new(), Vec::new(), Vec::new());
            loop {
                let kind = out[p];
                p += 1;
                match kind {
                    1 => {
                        events.push((1, u32::from(u16_at(p))));
                        p += 8;
                        diff(&mut p, None);
                    }
                    2 => {
                        events.push((2, u32_at(p + 6)));
                        p += 10;
                        diff(&mut p, None);
                    }
                    3 | 4 => p += 3,
                    5 => {
                        events.push((5, 0));
                        p += 1;
                        diff(&mut p, None);
                    }
                    7 => {
                        let n = usize::from(u16_at(p));
                        cover.extend((0..n).map(|i| u16_at(p + 3 + 3 * i)));
                        p += 2 + 3 * n;
                        let n = usize::from(u16_at(p));
                        branches.extend((0..n).map(|i| (u16_at(p + 3 + 4 * i), out[p + 5 + 4 * i] != 0)));
                        p += 2 + 4 * n;
                    }
                    6 => {
                        events.push((6, 0));
                        p += 6;
                        diff(&mut p, None);
                        break;
                    }
                    _ => panic!("event {kind}"),
                }
            }
            cases.push(Rec { tier, state, bank, regs, entry, events, cover, branches });
        }
        cases
    }

    const NONE: Unswept = Unswept { long: 0, budget: 0, random: 0, cut_short: 0, callee_reads: 0, no_own_reads: 0 };

    /// Records R ($0700, `own` its first `own_len` bytes or, with 0, none given) calling the translated S ($0740),
    /// forced once and swept: the counts and the swept cases.
    fn record_own(rom: &[u8], name: &str, r: &[u8], s: &[u8], own_len: u16, poke: &[(u16, u8)])
                  -> (Vec<Counts>, Vec<Rec>) {
        let mut bytes = program(&[(0x0700, r), (0x0740, s)]);
        bytes.extend_from_slice(poke);
        let own = if own_len == 0 { vec![] } else { vec![(255, 0x0700, 0x0700 + own_len - 1)] };
        let (counts, cases) = record_spec(rom, name, serde_json::json!({
            "states": [{"state": shipped("0_05e_0.state"), "poke": bytes}],
            "translated": [[255, 0x0700, 0x0700 + r.len() as u16 - 1], [255, 0x0740, 0x0740 + s.len() as u16 - 1]],
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 1,
                         "forced": 1, "own": own}],
        }));
        (counts, cases.into_iter().filter(|c| c.tier == 1).collect())
    }

    /// The values a callee-only byte at `addr` is swept with, given the forced call's entry.
    fn edges(entry: &[u8], addr: u16) -> HashSet<u8> {
        let o = entry[index(addr).unwrap()];
        EDGE_VALUES.into_iter().chain([o.wrapping_sub(1), o.wrapping_add(1)]).filter(|&v| v != o).collect()
    }

    /// The target's own reads are swept in full, its callees' only at edge values: R ($0700: LDA $0710; JSR S;
    /// RTS) calls S ($0740: LDA $0711; RTS). With R's own range, $0710 takes 255 values and $0711, read only by S,
    /// its edges (0, 1, $7F, $80, $FF, the original ± 1), counted; without `own`, both take 255.
    #[test]
    fn a_byte_only_a_callee_reads_is_swept_at_its_edges() {
        let Some(rom) = test_rom::bytes() else { return };
        let (r, s) = ([0xAD, 0x10, 0x07, 0x20, 0x40, 0x07, 0x60], [0xAD, 0x11, 0x07, 0x60]);
        let (counts, swept) = record_own(&rom, "own-callee", &r, &s, 7, &[]);
        assert_eq!(counts, vec![(0, 1, 1, Unswept { callee_reads: 1, ..NONE })]);
        let at = index(0x0711).unwrap();
        let base = swept[0].entry.clone();
        let callee: HashSet<u8> = swept.iter().map(|c| c.entry[at]).filter(|&v| v != base[at]).collect();
        let want = edges(&base, 0x0711);
        assert_eq!((swept.len(), callee), (255 + want.len(), want));
        let (counts, swept) = record_own(&rom, "own-none", &r, &s, 0, &[]);
        assert_eq!((counts, swept.len()), (vec![(0, 1, 1, NONE)], 510));
    }

    /// A byte both the target and a callee read is swept in full, not counted as a callee's: R ($0700: LDA $0710;
    /// JSR S; RTS), S ($0740: LDA $0710; RTS).
    #[test]
    fn a_byte_both_read_is_swept_in_full() {
        let Some(rom) = test_rom::bytes() else { return };
        let (r, s) = ([0xAD, 0x10, 0x07, 0x20, 0x40, 0x07, 0x60], [0xAD, 0x10, 0x07, 0x60]);
        let (counts, swept) = record_own(&rom, "own-both", &r, &s, 7, &[]);
        assert_eq!((counts, swept.len()), (vec![(0, 1, 1, NONE)], 255));
    }

    /// A target whose own code reads no RAM is swept at its callee's bytes' edges and counted: R ($0700: JSR S;
    /// RTS) calls S ($0740: LDA ($20),Y; RTS), whose pointer bytes $20-$21 (= $0750) and target byte are all the
    /// callee's.
    #[test]
    fn a_target_without_own_reads_is_swept_at_its_callees_edges() {
        let Some(rom) = test_rom::bytes() else { return };
        let (counts, swept) = record_own(&rom, "own-empty", &[0x20, 0x40, 0x07, 0x60], &[0xB1, 0x20, 0x60], 4,
                                         &[(0x0020, 0x50), (0x0021, 0x07)]);
        assert_eq!(counts, vec![(0, 1, 1, Unswept { callee_reads: 3, no_own_reads: 1, ..NONE })]);
        assert!(!swept.is_empty() && swept.len() <= 3 * 7, "{} swept cases", swept.len());
    }

    /// A banked `own` range is the target's in its own bank only.
    #[test]
    fn a_banked_own_range_is_not_another_banks() {
        let target: Target = serde_json::from_value(serde_json::json!({
            "bank": 4, "addr": 0x8000, "max_cases": 0, "max_per_state": 0, "code": [], "sweep": 0, "forced": 0,
            "own": [[4, 0x8000, 0x8010], [255, 0xE000, 0xE001]],
        }))
        .unwrap();
        assert!(target.owns(4, 0x8005) && !target.owns(5, 0x8005) && !target.owns(4, 0x8011));
        assert!(target.owns(5, 0xE001), "bank 255: any bank");
    }

    /// Records `spec` (its states, targets and ranges; the rest defaulted) in a temporary folder: the counts and
    /// the cases. The unswept counts in `OUT.cover.json` are the counts returned.
    fn record_spec(rom: &[u8], name: &str, mut spec: serde_json::Value) -> (Vec<Counts>, Vec<Rec>) {
        let dir = std::env::temp_dir().join(format!("asmc-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let defaults = serde_json::json!({"frames": 0, "step_every": 1, "seed": 1, "anchor": 0xEB30, "absorbed": []});
        for (k, v) in defaults.as_object().unwrap() {
            spec.as_object_mut().unwrap().entry(k).or_insert(v.clone());
        }
        let spec_path = dir.join("spec.json");
        std::fs::write(&spec_path, spec.to_string()).unwrap();
        let out = dir.join("cases.bin");
        let counts = record_counts(rom, &spec_path, &out).unwrap();
        let cases = parse(&std::fs::read(&out).unwrap());
        let cover: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.with_extension("cover.json")).unwrap()).unwrap();
        for (t, c) in counts.iter().enumerate() {
            assert_eq!(cover[t]["unswept"], c.3.json(), "cover.json, target {t}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
        (counts, cases)
    }

    /// A shipped start state.
    fn shipped(name: &str) -> PathBuf {
        test_rom::repo().join("triforce/states").join(name)
    }

    /// RAM code as pokes.
    fn program(parts: &[(u16, &[u8])]) -> Vec<(u16, u8)> {
        parts.iter().flat_map(|&(at, bytes)| bytes.iter().enumerate().map(move |(i, &b)| (at + i as u16, b))).collect()
    }

    fn kinds(case: &Rec) -> Vec<u8> {
        case.events.iter().map(|e| e.0).collect()
    }

    /// A forced call that reads RAM is swept: R ($0700: LDA $0710; BEQ +3; INC $0711; RTS) forced once with
    /// $0710 = 1 reads $0710 and $0711, so its sweep makes 255 cases per byte, each with the forced call's bank and
    /// registers; between the forced call and the sweep, R's BEQ goes both ways.
    #[test]
    fn forced_calls_are_swept() {
        let Some(rom) = test_rom::bytes() else { return };
        let mut poke = program(&[(0x0700, &[0xAD, 0x10, 0x07, 0xF0, 0x03, 0xEE, 0x11, 0x07, 0x60])]);
        poke.push((0x0710, 1));
        let (counts, cases) = record_spec(&rom, "forced-sweep", serde_json::json!({
            "states": [{"state": shipped("0_05e_0.state"), "poke": poke}],
            "translated": [[255, 0x0700, 0x0708]],
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 1,
                         "forced": 1}],
        }));
        assert_eq!(counts, vec![(0, 1, 1, NONE)], "(played, swept origins, forced, unswept)");
        let forced: Vec<_> = cases.iter().filter(|c| c.tier == 2).collect();
        let swept: Vec<_> = cases.iter().filter(|c| c.tier == 1).collect();
        assert_eq!((forced.len(), swept.len()), (1, 2 * 255));
        assert!(swept.iter().all(|c| c.bank == forced[0].bank && c.regs == forced[0].regs));
        assert!(cases.iter().any(|c| c.branches.contains(&(0x0703, true))));
        assert!(cases.iter().any(|c| c.branches.contains(&(0x0703, false))));
    }

    /// A call too long to sweep keeps no slot: R ($0700: LDY #n; loop LDX #0; JSR E ($0740: RTS) 256 times; DEY;
    /// BNE loop; LDA $0720; RTS) reads $0720. With n = 10 its 2,560 calls take about 72 KB of events: not swept,
    /// (0, 0, 1, 1). With n = 1 (7 KB) it is: 255 swept cases, (0, 1, 1, 0).
    #[test]
    fn a_call_too_long_to_sweep_is_counted_not_swept() {
        let Some(rom) = test_rom::bytes() else { return };
        let long = Unswept { long: 1, ..NONE };
        for (loops, counts_want, swept_want) in [(10u8, (0, 0, 1, long), 0), (1, (0, 1, 1, NONE), 255)] {
            #[rustfmt::skip]
            let poke = program(&[
                (0x0700, &[0xA0, loops, 0xA2, 0x00, 0x20, 0x40, 0x07, 0xCA, 0xD0, 0xFA, 0x88, 0xD0, 0xF5, 0xAD, 0x20,
                           0x07, 0x60]),
                (0x0740, &[0x60]),
            ]);
            let (counts, cases) = record_spec(&rom, &format!("long-sweep-{loops}"), serde_json::json!({
                "states": [{"state": shipped("0_05e_0.state"), "poke": poke}],
                "translated": [[255, 0x0700, 0x0710]],
                "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 1,
                             "forced": 1}],
            }));
            assert_eq!(counts, vec![counts_want], "{loops} loops: (played, swept origins, forced, unswept)");
            assert_eq!(cases.iter().filter(|c| c.tier == 1).count(), swept_want);
        }
    }

    /// The budget stops a sweep at a byte boundary, and the cut-short origin is counted, its path not marked
    /// swept: R ($0700: LDA $0710; LDA $0711; LDA $0712; RTS) reads 3 bytes; with `max_swept_bytes` 100, the first
    /// byte's 255 reruns pass it and the other two are not swept. The forced call on the second state, a new path
    /// still (the cut-short one was not marked), finds the budget spent: counted, not swept.
    #[test]
    fn the_sweep_budget_stops_at_a_byte_and_counts_what_it_left() {
        let Some(rom) = test_rom::bytes() else { return };
        let poke = program(&[(0x0700, &[0xAD, 0x10, 0x07, 0xAD, 0x11, 0x07, 0xAD, 0x12, 0x07, 0x60])]);
        let state = serde_json::json!({"state": shipped("0_05e_0.state"), "poke": poke});
        let (counts, cases) = record_spec(&rom, "budget", serde_json::json!({
            "states": [state, state], "translated": [[255, 0x0700, 0x0709]], "max_swept_bytes": 100,
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 2,
                         "forced": 2}],
        }));
        assert_eq!(counts, vec![(0, 1, 2, Unswept { budget: 1, cut_short: 1, ..NONE })]);
        assert_eq!(cases.iter().filter(|c| c.tier == 1).count(), 255);
    }

    /// A byte's sweep takes a few long reruns, then stops, and the path counts as swept: R ($0700: LDX $0720; loop
    /// JSR E ($0740: RTS); DEX; BNE loop; RTS) with $0720 = 1 makes one call; swept, $0720 = n makes n calls (0:
    /// 256), about 28 bytes each, so with a cap of 1,024 the values past about 35 are long. The short values 2-20
    /// are all swept; the sweep stops at the 8th long rerun (0, then the 7 just over the cap), the origin counted
    /// as cut short. The forced call on the second state, on the same path, takes no second sweep.
    #[test]
    fn a_long_rerun_stops_its_bytes_sweep() {
        let Some(rom) = test_rom::bytes() else { return };
        let mut poke = program(&[(0x0700, &[0xAE, 0x20, 0x07, 0x20, 0x40, 0x07, 0xCA, 0xD0, 0xFA, 0x60]),
                                 (0x0740, &[0x60])]);
        poke.push((0x0720, 1));
        let state = serde_json::json!({"state": shipped("0_05e_0.state"), "poke": poke});
        let (counts, cases) = record_spec(&rom, "long-rerun", serde_json::json!({
            "states": [state, state], "translated": [[255, 0x0700, 0x0709]], "max_swept_events": 1024,
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 2,
                         "forced": 2}],
        }));
        assert_eq!(counts, vec![(0, 1, 2, Unswept { cut_short: 1, ..NONE })]);
        // The values run are 0 and 2 up to the one where the 8th long rerun stopped the byte, just past the cap.
        let values: Vec<u8> = cases.iter().filter(|c| c.tier == 1).map(|c| c.entry[index(0x0720).unwrap()]).collect();
        let last = *values.last().unwrap();
        let want: Vec<u8> = std::iter::once(0).chain(2..=last).collect();
        assert!(values == want && (30..60).contains(&last), "{values:?}");
    }

    /// A forced call with random registers is not swept once played calls gave the target registers, and is
    /// counted: R ($0700: LDA $0710; CPX #5; BCS +3; INC $0711; RTS) with the played registers X = 1 (set as
    /// samples), forced on 24 start states. Every swept case has X = 1; some forced calls have other X (so the
    /// test can fail), and those of X >= 5, a new path, are counted as random.
    #[test]
    fn a_random_register_forced_call_is_counted_not_swept() {
        let Some(rom_bytes) = test_rom::bytes() else { return };
        let poke = program(&[(0x0700, &[0xAD, 0x10, 0x07, 0xE0, 0x05, 0xB0, 0x03, 0xEE, 0x11, 0x07, 0x60])]);
        let spec: Spec = serde_json::from_value(serde_json::json!({
            "states": [{"state": shipped("0_05e_0.state"), "poke": poke}], "frames": 0, "step_every": 1, "seed": 3,
            "anchor": 0xEB30, "absorbed": [], "translated": [[255, 0x0700, 0x070A]],
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 24,
                         "forced": 24}],
        }))
        .unwrap();
        let rom = Rom::from_ines(&rom_bytes).unwrap();
        let mut nes = ZCore::power_on(rom.clone());
        let nmi = u16::from_le_bytes([nes.bus().peek(0xFFFA), nes.bus().peek(0xFFFB)]);
        let out = std::env::temp_dir().join(format!("asmc-random-{}.bin", std::process::id()));
        let mut rec = Recorder::new(&spec, nmi, &out).unwrap();
        rec.samples[0] = vec![[0, 1, 0]];
        let start = &spec.states[0];
        let file = zcore::state_file::decode(&rom, &std::fs::read(start.path()).unwrap()).unwrap();
        for s in 0..24u16 {
            rec.state = s;
            start.load(&mut nes, &file.machine);
            nes.run_frame(0, false);
            rec.forced_calls(&mut nes, start.pokes()).unwrap();
            rec.end_state().unwrap();
        }
        rec.out.flush().unwrap();
        let random = rec.unswept[0].random;
        drop(rec);
        let cases = parse(&std::fs::read(&out).unwrap());
        std::fs::remove_file(&out).unwrap();
        assert!(cases.iter().filter(|c| c.tier == 1).all(|c| c.regs[1] == 1));
        assert!(cases.iter().any(|c| c.tier == 2 && c.regs[1] >= 5) && random > 0, "random: {random}");
    }

    /// A call that read no RAM keeps no sweep slot: R ($0700: EOR #$FF; RTS) forced on two states with `sweep: 1`
    /// gives (0, 0, 2) and no swept case; without the rule the first call took the slot, (0, 1, 2).
    #[test]
    fn a_call_that_read_no_ram_takes_no_sweep_slot() {
        let Some(rom) = test_rom::bytes() else { return };
        let poke = program(&[(0x0700, &[0x49, 0xFF, 0x60])]);
        let state = serde_json::json!({"state": shipped("0_05e_0.state"), "poke": poke});
        let (counts, cases) = record_spec(&rom, "no-reads", serde_json::json!({
            "states": [state, state],
            "translated": [[255, 0x0700, 0x0702]],
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 1,
                         "forced": 2}],
        }));
        assert_eq!(counts, vec![(0, 0, 2, NONE)], "(played, swept origins, forced, unswept)");
        assert!(cases.iter().all(|c| c.tier == 2));
    }

    /// The pokes hold at the anchor: the game's NMI increments FrameCounter ($15) before it calls Mode_Update (the
    /// anchor), so the poke written on loading is gone by then; the forced call of R ($0700: LDA $15; RTS) still
    /// starts with the poked $5A.
    #[test]
    fn a_poke_holds_at_the_anchor_on_a_byte_the_game_writes_every_frame() {
        let Some(rom) = test_rom::bytes() else { return };
        let mut poke = program(&[(0x0700, &[0xA5, 0x15, 0x60])]);
        poke.push((0x0015, 0x5A));
        let (counts, cases) = record_spec(&rom, "poke-at-anchor", serde_json::json!({
            "states": [{"state": shipped("0_05e_0.state"), "poke": poke}],
            "translated": [[255, 0x0700, 0x0702]],
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 0,
                         "forced": 1}],
        }));
        assert_eq!(counts, vec![(0, 0, 1, NONE)]);
        assert_eq!(cases[0].entry[index(0x0015).unwrap()], 0x5A);
    }

    /// A spec that fails its checks leaves the previous output alone: a poke outside RAM is refused before the
    /// output file is created.
    #[test]
    fn a_refused_spec_keeps_the_previous_output() {
        let Some(rom) = test_rom::bytes() else { return };
        let dir = std::env::temp_dir().join(format!("asmc-refused-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (spec_path, out) = (dir.join("spec.json"), dir.join("cases.bin"));
        std::fs::write(&out, b"previous").unwrap();
        std::fs::write(&spec_path, serde_json::json!({
            "states": [{"state": shipped("0_05e_0.state"), "poke": [[0x2000, 1]]}], "translated": [], "targets": [],
            "frames": 0, "step_every": 1, "seed": 1, "anchor": 0xEB30, "absorbed": [],
        }).to_string()).unwrap();
        let err = record_counts(&rom, &spec_path, &out).unwrap_err();
        assert!(err.to_string().contains("poke $2000"), "{err}");
        assert_eq!(std::fs::read(&out).unwrap(), b"previous");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A stretch entered at its caller's own level ends at SP + 2: target P ($0700: JSR T; STA $0760; RTS) calls
    /// translated T ($0710: JMP E), whose external E ($0740: RTS) returns to P. One instruction in the stretch,
    /// and P's STA is P's own (in COVER). Fails with SP + 200 (the stretch runs to the end) .
    #[test]
    fn a_stretch_entered_by_jmp_ends_at_its_callers_return() {
        let Some(rom) = test_rom::bytes() else { return };
        #[rustfmt::skip]
        let poke = program(&[
            (0x0700, &[0x20, 0x10, 0x07, 0x8D, 0x60, 0x07, 0x60]),
            (0x0710, &[0x4C, 0x40, 0x07]),
            (0x0740, &[0x60]),
        ]);
        let (counts, cases) = record_spec(&rom, "jmp-stretch", serde_json::json!({
            "states": [{"state": shipped("0_05e_0.state"), "poke": poke}],
            "translated": [[255, 0x0700, 0x0706], [255, 0x0710, 0x0712]],
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 0,
                         "forced": 1}],
        }));
        assert_eq!(counts, vec![(0, 0, 1, NONE)]);
        assert_eq!(cases[0].events, vec![(1, 0x0740), (2, 1), (6, 0)]);
        assert!(cases[0].cover.contains(&0x0703));
    }

    /// A stretch entered by JSR ends at SP + 2 above its first instruction, its caller's level: P ($0700: JSR E;
    /// STA $0760; RTS) calls external E ($0740: JMP U), which jumps to translated U ($0750: RTS). E and U are one
    /// stretch of 2 instructions, left at P's STA. Fails with SP + 0 (left at U) and with SP + 200.
    #[test]
    fn a_stretch_entered_by_jsr_keeps_the_translated_code_it_jumps_to() {
        let Some(rom) = test_rom::bytes() else { return };
        #[rustfmt::skip]
        let poke = program(&[
            (0x0700, &[0x20, 0x40, 0x07, 0x8D, 0x60, 0x07, 0x60]),
            (0x0740, &[0x4C, 0x50, 0x07]),
            (0x0750, &[0x60]),
        ]);
        let (counts, cases) = record_spec(&rom, "jsr-stretch", serde_json::json!({
            "states": [{"state": shipped("0_05e_0.state"), "poke": poke}],
            "translated": [[255, 0x0700, 0x0706], [255, 0x0750, 0x0750]],
            "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 0,
                         "forced": 1}],
        }));
        assert_eq!(counts, vec![(0, 0, 1, NONE)]);
        assert_eq!(cases[0].events, vec![(1, 0x0740), (2, 2), (6, 0)]);
        assert!(cases[0].cover.contains(&0x0703) && !cases[0].cover.contains(&0x0750));
    }

    /// Dec 7 (AsmC7): Obj_Update's table jump (Util_TableJump: PLA PLA, JMP ($0002)) went to an external handler
    /// that tail-jumped into translated code; the stretch ended there (its SP was the handler's own), so the
    /// recording went on in "translated" code after the C had returned. The same shape in RAM code (in a state
    /// file, and as pokes): translated T sets $02/$03 and JSRs the absorbed table jump, which drops its return
    /// address and jumps to external E; E jumps to translated U, which calls external F and returns (from T's
    /// caller). One external stretch, E's, covers E, U and F, and ends with the case.
    #[test]
    fn an_external_reached_by_a_table_jump_keeps_the_translated_code_it_jumps_to() {
        let Some(rom_bytes) = test_rom::bytes() else { return };
        let rom = Rom::from_ines(&rom_bytes).unwrap();
        let mut nes = ZCore::power_on(rom.clone());
        for _ in 0..120 {
            nes.run_frame(0, false);
        }
        for (addr, value) in program(&TABLE_TAIL_PROGRAM) {
            nes.poke(addr, value);
        }
        let dir = std::env::temp_dir().join(format!("asmc-table-tail-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let state = dir.join("ram-code.state");
        std::fs::write(&state, zcore::state_file::encode(&rom, &nes.snapshot(), 0)).unwrap();
        let poked = serde_json::json!({"state": shipped("0_05e_0.state"), "poke": program(&TABLE_TAIL_PROGRAM)});
        for start in [serde_json::json!(state), poked] {
            let (counts, cases) = record_spec(&rom_bytes, "table-tail-run", serde_json::json!({
                "states": [start],
                "translated": [[255, 0x0700, 0x070A], [255, 0x0730, 0x0733]], "absorbed": [[255, 0x0710, 0x0714]],
                "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 0,
                             "forced": 1}],
            }));
            assert_eq!(counts, vec![(0, 0, 1, NONE)]);
            // The table jump's diff, E's stretch (entered at $0720, left at the end), the end.
            assert_eq!(kinds(&cases[0]), vec![5, 1, 2, 6]);
            assert_eq!(cases[0].events[1], (1, 0x0720));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A poked state's writes reach the played calls, and only that state's: Mode_Update played on the first two
    /// frames of [S with $07F0 = $AB, S] sees $AB in the first state only.
    #[test]
    fn a_poked_states_writes_reach_its_played_calls_only() {
        let Some(rom) = test_rom::bytes() else { return };
        let state = shipped("0_05e_0.state");
        let (_, cases) = record_spec(&rom, "poked-played", serde_json::json!({
            "states": [{"state": state, "poke": [[0x07F0, 0xAB]]}, state], "frames": 2,
            "translated": [[255, 0xEB30, 0xEB39]],
            "targets": [{"bank": 7, "addr": 0xEB30, "max_cases": 10, "max_per_state": 5, "code": [], "sweep": 0,
                         "forced": 0}],
        }));
        let at = |s: u16| -> Vec<u8> {
            cases.iter().filter(|c| c.tier == 0 && c.state == s).map(|c| c.entry[0x07F0]).collect()
        };
        assert!(!at(0).is_empty() && at(0).iter().all(|&v| v == 0xAB), "{:?}", at(0));
        assert!(!at(1).is_empty() && at(1).iter().all(|&v| v != 0xAB), "{:?}", at(1));
    }

    /// A state is played before its forced calls are made: Mode_Update's sweep is taken by a played call (its
    /// swept cases come before the forced call in the output).
    #[test]
    fn played_calls_are_swept_before_forced_ones() {
        let Some(rom) = test_rom::bytes() else { return };
        let (counts, cases) = record_spec(&rom, "sweep-order", serde_json::json!({
            "states": [shipped("0_05e_0.state")], "frames": 2,
            "translated": [[255, 0xEB30, 0xEB39]],
            "targets": [{"bank": 7, "addr": 0xEB30, "max_cases": 5, "max_per_state": 5, "code": [], "sweep": 1,
                         "forced": 1}],
        }));
        assert_eq!(counts[0].1, 1, "one swept origin");
        let first = |tier| cases.iter().position(|c| c.tier == tier).unwrap();
        assert!(first(1) < first(2), "the sweep comes from play, before the forced call");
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

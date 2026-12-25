//! The game's own code as Rust: what [`Bus::clock_frame`] runs wherever it cannot be told from the interpreter.
//!
//! `tf units write` turns every instruction the disassembly knows into a **unit**, a function that does the work of a
//! straight run of instructions on the machine's own RAM, with the registers in its arguments and the cycles it may
//! still take in `left`. A unit goes on to the next one by a call in tail position. Nothing here is state: the
//! machine between two instructions is the one the interpreter would have left, byte for byte, and
//! [`Bus::set_units`] turns all of it off.
//!
//! **When a unit runs.** The interpreter looks at the console on every cycle: the APU's and the board's deadline
//! (`tick_deadline`), the PPU's (`ppu_deadline`), the interrupt inputs. While the inputs are quiet, no DMA waits and
//! neither deadline comes, a cycle only counts. So a run of cycles that ends before both deadlines, touching nothing
//! but memory, is one addition to the four counters. [`Bus::quiet_cycles`] is the number of such cycles; every unit
//! first checks that its longest way fits, and otherwise hands over at its first instruction.
//!
//! **What a unit may touch.** Work RAM, cartridge RAM and ROM; the stack is the game's, so return addresses are the
//! bytes the game would have pushed. A chip register is reached through [`Bus::chip_read`] and [`Bus::chip_write`],
//! which bring the counters up to the access and then spend its cycle with the interpreter's own `read` and `write`.
//! Everything else (an address worked out at run time that is no memory, a store into the code in cartridge RAM, an
//! interrupt's return, the wait for the next frame) is left to the interpreter: the unit hands over in front of the
//! instruction, with nothing of it done.
//!
//! **What a hand-over leaves stale.** `open_bus`, `cpu.operand` and `cpu.addr_mode` are the last instruction's, and
//! every instruction sets all three. [`Bus::clock_frame`] always interprets one instruction after a run of units, so
//! nobody sees them stale.
//!
//! **Which code.** A unit is the translation of the bytes at one place of the ROM. `$8000-$BFFF` holds the bank that
//! is in, looked up whenever the board changed it. The code the game copies into cartridge RAM (`$6C90-$7EFF`) has
//! units as long as it equals the ROM's copy: compared when a frame starts and after a store into it.
//!
//! **Calls in tail position** are jumps in an optimised build. An unoptimised one nests them, so there a run is cut
//! short ([`MOST_CYCLES`]).

use crate::{
    bus::{Bus, State},
    cpu::{Cpu, Status},
    memory::{Memory, PAGE_SIZE, PRG_ROM_SIZE, ROM_PAGES},
};

pub mod judge;

#[rustfmt::skip]
#[allow(unused_assignments, unused_mut, unused_variables, clippy::all)]
mod bank0;
#[rustfmt::skip]
#[allow(unused_assignments, unused_mut, unused_variables, clippy::all)]
mod bank1;
#[rustfmt::skip]
#[allow(unused_assignments, unused_mut, unused_variables, clippy::all)]
mod bank2;
#[rustfmt::skip]
#[allow(unused_assignments, unused_mut, unused_variables, clippy::all)]
mod bank3;
#[rustfmt::skip]
#[allow(unused_assignments, unused_mut, unused_variables, clippy::all)]
mod bank4;
#[rustfmt::skip]
#[allow(unused_assignments, unused_mut, unused_variables, clippy::all)]
mod bank5;
#[rustfmt::skip]
#[allow(unused_assignments, unused_mut, unused_variables, clippy::all)]
mod bank6;
#[rustfmt::skip]
#[allow(unused_assignments, unused_mut, unused_variables, clippy::all)]
mod bank7;
#[rustfmt::skip]
#[allow(unused_assignments, unused_mut, unused_variables, clippy::all)]
mod index;
#[rustfmt::skip]
#[allow(unused_assignments, unused_mut, unused_variables, clippy::all)]
mod ram;

/// A unit: the machine, the cycles before a deadline can come, A, X, Y (each below `$100`) and the flags.
///
/// The flags: bits 0-8 the value N and Z come from (Z: bits 0-7 are zero; N: bit 7 or 8), bit 16 C, bit 17 V. D and I
/// stay in `cpu.status`, whose other bits are stale while units run, as `cpu.pc` and the counters are.
type Unit = fn(&mut Bus, i32, u32, u32, u32, u32);

const NZ: u32 = 0x1FF;
const N: u32 = 0x180;
const C: u32 = 1 << 16;
const V: u32 = 1 << 17;

/// The code in cartridge RAM, as offsets into it, and where bank 1 holds it.
const RAM_CODE: std::ops::Range<usize> = 0x0C90..0x1F00;
const RAM_CODE_ROM: usize = 0x6500;

/// The longest run of units in cycles.
const MOST_CYCLES: u32 = if cfg!(debug_assertions) { 600 } else { 1 << 20 };

/// Units' numbers by address, for one 8 KiB of the CPU's space.
type Page = [u16; 0x2000];

const fn page((first, pcs): (u16, &[u16]), base: u16) -> Page {
    let mut page = [0; 0x2000];
    let mut i = 0;
    while i < pcs.len() {
        if pcs[i] & 0xE000 == base {
            page[(pcs[i] & 0x1FFF) as usize] = first + i as u16 + 1;
        }
        i += 1;
    }
    page
}

macro_rules! bank {
    ($list:expr, $base:literal) => {
        [page(($list.0, &$list.1), $base), page(($list.0, &$list.1), $base + 0x2000)]
    };
}

static NONE: Page = [0; 0x2000];
static RAM: Page = page((index::RAM.0, &index::RAM.1), 0x6000);
static BANKS: [[Page; 2]; 8] = [
    bank!(index::BANK0, 0x8000),
    bank!(index::BANK1, 0x8000),
    bank!(index::BANK2, 0x8000),
    bank!(index::BANK3, 0x8000),
    bank!(index::BANK4, 0x8000),
    bank!(index::BANK5, 0x8000),
    bank!(index::BANK6, 0x8000),
    bank!(index::BANK7, 0xC000),
];

/// Places for every unit and for number 0: a power of two, so that a number needs no check.
const PLACES: usize = (index::LIST.len() + 1).next_power_of_two();

/// The units by number; 0 and the numbers no unit has hand over.
static UNITS: [Unit; PLACES] = {
    let list = &index::LIST;
    let mut units = [leave as Unit; PLACES];
    let mut i = 0;
    while i < list.len() {
        units[i + 1] = list[i];
        i += 1;
    }
    units
};

/// What a running console keeps for its units; nothing of the machine's.
pub(crate) struct Units {
    /// Units run at all.
    on: bool,
    /// `left` when the counters were last right.
    counted: i32,
    /// `cpu.cycle` at which this run of units ends at the latest.
    until: u32,
    /// The units at each 8 KiB of the CPU's space, as the board has it now.
    pages: [&'static Page; 8],
    /// The board changed what is mapped since `pages` was made.
    pub(crate) remap: bool,
    code: Code,
}

/// What is known of the code in cartridge RAM. It has units only while it is known to be the ROM's.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Code {
    /// Written since it was compared, or the machine was replaced.
    Unknown,
    Same,
    Other,
}

impl Units {
    pub(crate) const fn new() -> Self {
        Self { on: false, counted: 0, until: 0, pages: [&NONE; 8], remap: true, code: Code::Unknown }
    }

    /// The code in cartridge RAM was written: it is interpreted until it is compared again.
    pub(crate) fn code_was_written(&mut self) {
        self.code = Code::Unknown;
        self.pages[3] = &NONE;
    }
}

/// Whether cartridge RAM offset `at` lies in the game's code there.
#[inline(always)]
pub(crate) const fn in_ram_code(at: usize) -> bool {
    at.wrapping_sub(RAM_CODE.start) < RAM_CODE.end - RAM_CODE.start
}

/// Hands over at `cpu.pc`: puts the registers and the counters where the interpreter has them.
#[inline(never)]
fn leave(m: &mut Bus, left: i32, a: u32, x: u32, y: u32, f: u32) {
    m.count(left);
    let status = m.status(f);
    let cpu = &mut m.state.cpu;
    cpu.acc = a as u8;
    cpu.x = x as u8;
    cpu.y = y as u8;
    cpu.status = Status::from_bits_retain(status as u8);
}

/// Hands over at `pc`.
#[inline(always)]
fn out(m: &mut Bus, left: i32, a: u32, x: u32, y: u32, f: u32, pc: u16) {
    m.state.cpu.pc = pc;
    leave(m, left, a, x, y, f)
}

/// `pc`, when memory answers there and one byte before it, where `RTS` reads in passing. Among the chips and where
/// nobody answers, code would read what the bus was left with, which units do not keep.
#[inline(always)]
const fn code_at(pc: u32) -> Option<u32> {
    if pc.wrapping_sub(0x2000) <= 0x4000 { None } else { Some(pc) }
}

/// Goes on at `pc`, wherever that is now.
#[inline(always)]
fn to(m: &mut Bus, left: i32, a: u32, x: u32, y: u32, f: u32, pc: u32) {
    m.state.cpu.pc = pc as u16;
    let page = m.units.pages[(pc >> 13 & 7) as usize];
    let unit = UNITS[usize::from(page[(pc & 0x1FFF) as usize]) & (PLACES - 1)];
    unit(m, left, a, x, y, f)
}

/// N and Z of a status byte, as a unit has them.
#[inline(always)]
const fn nz_of(status: u32) -> u32 {
    (status >> 1 & 1 ^ 1) | (status & 0x80) << 1
}

/// How [`Bus::clock_frame`] uses the units.
impl Bus {
    /// Turns the units on or off. Off, every instruction is interpreted. The ROM must be Zelda's.
    pub(crate) fn set_units(&mut self, on: bool) {
        self.units.on = on;
    }

    /// Whether the units are on.
    pub(crate) const fn units_on(&self) -> bool {
        self.units.on
    }

    /// Anything may have changed since the last frame: a restored state, a write from outside.
    #[inline(always)]
    pub(crate) fn units_start_frame(&mut self) {
        self.units.remap = true;
        self.units.code = Code::Unknown;
    }

    /// [`Bus::clock_frame`] with units only in the frame's first `most` cycles. Gives the last unit that did not run,
    /// for want of cycles or because a deadline was close.
    pub(crate) fn clock_frame_with_units_for(&mut self, most: u32) -> u16 {
        self.start_steps();
        let (from, frame) = (self.cpu.cycle, self.ppu.frame_number());
        let mut stopped = 0;
        while frame == self.ppu.frame_number() {
            let spent = self.cpu.cycle.wrapping_sub(from);
            if spent < most {
                self.run_units_for(most - spent);
                if self.unit_here() != 0 {
                    stopped = self.state.cpu.pc;
                }
            }
            self.step_plain();
        }
        self.clock_sync();
        stopped
    }

    /// [`Bus::clock_frame`] by the interpreter alone, noting every unit's place it comes through ([`judge::unseen`]).
    pub(crate) fn clock_frame_noting_units(&mut self) {
        self.start_steps();
        let frame = self.ppu.frame_number();
        while frame == self.ppu.frame_number() {
            let unit = usize::from(self.unit_here());
            if unit != 0 {
                judge::SEEN[unit / 64].fetch_or(1 << (unit % 64), std::sync::atomic::Ordering::Relaxed);
            }
            self.step_plain();
        }
        self.clock_sync();
    }

    /// The number of the unit at `cpu.pc`, 0 without one.
    #[inline(always)]
    fn unit_here(&mut self) -> u16 {
        let pc = self.state.cpu.pc;
        if self.units.remap || (self.units.code == Code::Unknown && pc >> 13 == 3) {
            self.map_units();
        }
        self.units.pages[usize::from(pc >> 13)][usize::from(pc & 0x1FFF)]
    }

    /// What [`Bus::clock_frame`] does before a frame's first instruction.
    pub(crate) fn start_steps(&mut self) {
        self.set_ppu_deadline();
        self.tick_deadline = 0;
        self.irq_quiet = false;
        self.units_start_frame();
    }

    /// Finds the deadlines and the interrupt inputs' quiet at once, where the next cycles would.
    pub(crate) fn settle_steps(&mut self) {
        if !self.state.mapper.clocking() {
            self.tick_deadline = self.state.apu.next_clock();
        }
        self.irq_quiet = self.interrupts_quiet();
    }

    /// Runs units from the instruction at `cpu.pc` as far as they go, between two instructions of the interpreter.
    #[inline(always)]
    pub(crate) fn run_units(&mut self) {
        self.run_units_for(MOST_CYCLES);
    }

    /// [`Bus::run_units`], stopping in front of the first unit that does not fit into `most` cycles.
    #[inline(always)]
    pub(crate) fn run_units_for(&mut self, most: u32) {
        // The DMA flags are among `irq_flags`; the others are down whenever `irq_quiet` is up.
        if self.irq_quiet && self.state.cpu.irq_flags.is_empty() {
            let unit = self.unit_here();
            if unit != 0 {
                self.enter(UNITS[usize::from(unit) & (PLACES - 1)], most);
            }
        }
    }

    #[inline(always)]
    fn enter(&mut self, unit: Unit, most: u32) {
        let left = self.quiet_cycles().min(most) as i32;
        // The shortest instruction's.
        if left < 2 {
            return;
        }
        self.units.counted = left;
        let cpu = &self.state.cpu;
        self.units.until = cpu.cycle.wrapping_add(most);
        let p = u32::from(cpu.status.bits());
        let f = nz_of(p) | (p & 1) << 16 | (p & 0x40) << 11;
        let (a, x, y) = (u32::from(cpu.acc), u32::from(cpu.x), u32::from(cpu.y));
        unit(self, left, a, x, y, f);
    }

    /// Counts the cycles spent since the counters were last right, `left` being what is left now.
    #[inline(always)]
    fn count(&mut self, left: i32) {
        let n = (self.units.counted - left) as u32;
        self.units.counted = left;
        self.count_cycles(n);
    }

    /// Finds the units of the memory as it is mapped now. The code in cartridge RAM is compared with the ROM's when it
    /// may have been written and is about to run.
    #[cold]
    #[inline(never)]
    fn map_units(&mut self) {
        let memory = &self.state.memory;
        if self.units.code == Code::Unknown && self.state.cpu.pc >> 13 == 3 {
            let same = memory.prg_ram()[RAM_CODE] == self.prg_rom()[RAM_CODE_ROM..RAM_CODE_ROM + RAM_CODE.len()];
            self.units.code = if same { Code::Same } else { Code::Other };
        }
        self.units.remap = false;
        self.units.pages = match memory.zelda_bank() {
            // Units take cartridge RAM to be in and `$C000` to be the last bank.
            Some(bank) => {
                let ram = if self.units.code == Code::Same { &RAM } else { &NONE };
                let [low, high] = &BANKS[bank];
                let [fixed, vectors] = &BANKS[7];
                [&NONE, &NONE, &NONE, ram, low, high, fixed, vectors]
            }
            None => [&NONE; 8],
        };
    }
}

/// Where the last bank lies in the image.
const LAST_BANK: usize = PRG_ROM_SIZE - 0x4000;

impl Memory {
    /// The bank at `$8000`, when the board maps the CPU's space as Zelda plays with it: a 16 KiB bank there, the last
    /// one at `$C000` and cartridge RAM at `$6000`.
    fn zelda_bank(&self) -> Option<usize> {
        let first = self.rom_index(0x8000);
        let rom = (0..ROM_PAGES / 2).all(|i| {
            let at = (i * PAGE_SIZE) as u16;
            self.rom_index(0x8000 + at) == first + usize::from(at) && self.rom_index(0xC000 + at) == LAST_BANK + usize::from(at)
        });
        (rom && first % 0x4000 == 0 && first < LAST_BANK && self.prg_ram_in()).then_some(first / 0x4000)
    }
}

/// What the units' own code calls.
impl Bus {
    /// Work RAM.
    #[inline(always)]
    fn w(&self, at: u32) -> u32 {
        u32::from(self.state.wram[at as usize])
    }

    #[inline(always)]
    fn set_w(&mut self, at: u32, value: u32) {
        self.state.wram[at as usize] = value as u8;
    }

    /// Cartridge RAM.
    #[inline(always)]
    fn s(&self, at: u32) -> u32 {
        u32::from(self.state.memory.prg_ram()[(at & 0x1FFF) as usize])
    }

    /// Cartridge RAM outside the code there.
    #[inline(always)]
    fn set_s(&mut self, at: u32, value: u32) {
        self.state.memory.prg_ram_mut()[(at & 0x1FFF) as usize] = value as u8;
    }

    /// ROM, by its place in the image.
    #[inline(always)]
    fn p(&self, at: u32) -> u32 {
        u32::from(self.prg_rom()[at as usize & (PRG_ROM_SIZE - 1)])
    }

    /// ROM at a CPU address, in the bank that is in.
    #[inline(always)]
    fn rom_now(&self, pc: u32) -> u32 {
        u32::from(self.prg_rom()[self.state.memory.rom_index(pc as u16)])
    }

    /// The pointer at `zp` in the zero page.
    #[inline(always)]
    fn pointer(&self, zp: u32) -> u32 {
        self.w(zp) | self.w((zp + 1) & 0xFF) << 8
    }

    /// The byte at a CPU address, unless a chip answers there (or nothing does).
    #[inline(always)]
    fn read_at(&self, pc: u32) -> Option<u32> {
        if pc < 0x2000 {
            Some(self.w(pc))
        } else if pc >= 0x8000 {
            Some(self.rom_now(pc))
        } else if pc >= 0x6000 {
            Some(self.s(pc))
        } else {
            None
        }
    }

    /// Stores a byte at a CPU address in RAM; false, with nothing stored, anywhere else and in the code in RAM.
    #[inline(always)]
    #[must_use]
    fn write_at(&mut self, pc: u32, value: u32) -> bool {
        if pc < 0x2000 {
            self.set_w(pc, value);
            true
        } else if (0x6000..0x8000).contains(&pc) && !in_ram_code(pc as usize - 0x6000) {
            self.set_s(pc, value);
            true
        } else {
            false
        }
    }

    #[inline(always)]
    fn sp(&self) -> u32 {
        u32::from(self.state.cpu.sp)
    }

    #[inline(always)]
    fn set_sp(&mut self, sp: u32) {
        self.state.cpu.sp = sp as u8;
    }

    #[inline(always)]
    fn push(&mut self, value: u32) {
        self.set_w(0x100 | self.sp(), value);
        self.state.cpu.sp = self.state.cpu.sp.wrapping_sub(1);
    }

    #[inline(always)]
    fn pull(&mut self) -> u32 {
        self.state.cpu.sp = self.state.cpu.sp.wrapping_add(1);
        self.w(0x100 | self.sp())
    }

    /// Where `RTS` goes on. `None`, with nothing pulled, when that is no memory ([`code_at`]).
    #[inline(always)]
    fn pull_return(&mut self) -> Option<u32> {
        let sp = self.state.cpu.sp;
        let low = self.pull();
        let to = code_at((low | self.pull() << 8) + 1 & 0xFFFF);
        if to.is_none() {
            self.state.cpu.sp = sp;
        }
        to
    }

    /// The status byte with a unit's flags `f` in it, as `cpu.status` holds it.
    #[inline(always)]
    fn status(&self, f: u32) -> u32 {
        let kept = u32::from(self.state.cpu.status.bits()) & 0x3C;
        kept | u32::from(f & N != 0) << 7 | u32::from(f & 0xFF == 0) << 1 | f >> 16 & 1 | (f & V) >> 11
    }

    #[inline(always)]
    fn set_status(&mut self, flag: Status, on: bool) {
        self.state.cpu.status.set(flag, on);
    }

    /// D and I of a pulled status byte (`PLP` drops the two bits the processor has no flag for).
    #[inline(always)]
    fn set_mode(&mut self, status: u32) {
        self.state.cpu.status = Status::from_bits_retain(status as u8 & 0x0C);
    }

    /// A store of `value`'s low bit into the board's bank register (`$E000-$FFFF`) with an instruction of the same
    /// unit to follow. The board refuses a second store within two cycles, which that instruction outlasts, so
    /// nothing is left to count down; a PRG bank is nothing to the PPU, so it stays behind. False, with nothing done,
    /// for a store that does more than bring in a bank: the interpreter's.
    #[inline(always)]
    #[must_use]
    fn board(&mut self, value: u32) -> bool {
        let State { mapper, memory, .. } = &mut self.state;
        let Some(latched) = mapper.store_bank_bit(memory, value as u8) else { return false };
        if latched {
            // The rest of the map stands: units are running, so it is Zelda's.
            let first = self.state.memory.rom_index(0x8000);
            let [low, high] = if first < LAST_BANK { BANKS[first / 0x4000].each_ref() } else { [&NONE; 2] };
            (self.units.pages[4], self.units.pages[5]) = (low, high);
        }
        true
    }

    /// A chip's register read on an instruction's last cycle, `left` being what was left before that cycle. Gives what
    /// is left after it, and the byte.
    #[inline(never)]
    fn chip_read(&mut self, left: i32, pc: u32) -> (i32, u32) {
        self.count(left);
        // The byte the CPU fetched last, the address's high one, is what an address nobody answers reads.
        self.open_bus = (pc >> 8) as u8;
        let value = self.read(pc as u16);
        (self.after_chip(), u32::from(value))
    }

    /// A chip's register written on an instruction's last cycle, as [`Bus::chip_read`].
    #[inline(never)]
    fn chip_write(&mut self, left: i32, pc: u16, value: u32) -> i32 {
        self.count(left);
        self.write(pc, value as u8);
        self.after_chip()
    }

    /// The game waits for one of `bits` of `$2002` to change from what they are in `seen`, `pass` cycles a pass, and has
    /// just read them so, `left` being what is left at the head of the next pass. Passes over as many passes as would
    /// read in vain too, and gives what is left after them.
    ///
    /// Of a number of reads in vain in one frame only the last leaves anything: its status bits in the PPU's latch (A
    /// and the flags hold `bits` alone, which did not change). And a sprite 0 hit stays up until a deadline, as vertical
    /// blank's edges are deadlines, so the bits still standing at the last read stood at all of them. The PPU is run to
    /// that read, and put back if they do not.
    #[inline(never)]
    fn pass_over(&mut self, left: i32, pass: i32, bits: u8, seen: u32) -> i32 {
        let stand = |m: &Bus| u32::from(m.state.ppu.read_status_bits() & bits) == seen;
        // Every pass counted here ends before a deadline.
        let most = left / pass - 1;
        // The bits may have changed since the read: a deadline can lie between it and here. They could change back on
        // the way, so the look after it is not enough.
        if most < 2 || !stand(self) {
            return left;
        }
        self.count(left);
        let now = self.state.cpu.master_clock;
        let passes = match self.clocks_without_a_hit() {
            Some(clocks) => {
                let until = (self.state.ppu.master_clock + clocks).saturating_sub(now) / Cpu::MASTER_CLOCKS;
                (until as i32 / pass).min(most)
            }
            None => most,
        };
        if passes < 2 {
            return left;
        }
        // The read of the last of them, on its load's fourth cycle, catches the PPU up to here (`Bus::read`).
        let read = now
            + (pass * (passes - 1) + 3) as u32 * Cpu::MASTER_CLOCKS
            + (u32::from(self.state.cpu.start_cycles) - 1 - Cpu::PPU_OFFSET);
        let ppu = self.state.ppu;
        self.ppu_sync_to(read);
        // A hit may come that nobody foresaw: rendering switched on just now, or evaluation off its place.
        if !stand(self) {
            self.state.ppu = ppu;
            self.set_ppu_deadline();
            return left;
        }
        self.state.ppu.read_status();
        left - passes * pass
    }

    /// Ends an instruction that touched a chip as `Bus::step_instr` does, and counts anew what is left: nothing when
    /// an interrupt input rose or a DMA waits, so that the next unit hands over.
    #[inline(always)]
    fn after_chip(&mut self) -> i32 {
        if !self.irq_quiet {
            self.irq_quiet = self.interrupts_quiet();
        }
        // A sound register's write asks for work on the next cycle; that cycle would only find when there is some.
        if self.tick_deadline == 0 && !self.state.mapper.clocking() {
            self.tick_deadline = self.state.apu.next_clock();
        }
        let quiet = self.irq_quiet && self.state.cpu.irq_flags.is_empty();
        let rest = self.units.until.wrapping_sub(self.state.cpu.cycle);
        let left = if quiet { self.quiet_cycles().min(rest) as i32 } else { 0 };
        self.units.counted = left;
        left
    }
}

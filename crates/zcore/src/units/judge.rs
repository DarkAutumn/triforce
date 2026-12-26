//! One unit at a time against the interpreter, from any state (`tests`, `tf units judge`).

use super::{MOST_CYCLES, PLACES, RAM_CODE, RAM_CODE_ROM, index};
use crate::{
    bus::{Bus, State},
    machine::Rom,
    mapper::Mapper,
    memory::Src,
};
use std::sync::atomic::{AtomicU64, Ordering};

/// Where a unit's code lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Space {
    /// A bank switched in at `$8000`.
    Bank(u8),
    /// The last bank, at `$C000`.
    Fixed,
    /// The code in cartridge RAM.
    Ram,
}

/// Every unit's place, in the order of their numbers.
pub fn places() -> Vec<(Space, u16)> {
    use Space::{Bank, Fixed, Ram};
    let lists: [(Space, &[u16]); 9] = [
        (Bank(0), &index::BANK0.1), (Bank(1), &index::BANK1.1), (Bank(2), &index::BANK2.1),
        (Bank(3), &index::BANK3.1), (Bank(4), &index::BANK4.1), (Bank(5), &index::BANK5.1),
        (Bank(6), &index::BANK6.1), (Fixed, &index::BANK7.1), (Ram, &index::RAM.1),
    ];
    lists.iter().flat_map(|(space, pcs)| pcs.iter().map(|&pc| (*space, pc))).collect()
}

/// The units whose places [`Engine::Check`](crate::Engine::Check) came through in this process, a bit a number.
pub(crate) static SEEN: [AtomicU64; PLACES.div_ceil(64)] = [const { AtomicU64::new(0) }; PLACES.div_ceil(64)];

/// The units no frame played by [`Engine::Check`](crate::Engine::Check) in this process came through: whole games say
/// nothing about those.
pub fn unseen() -> Vec<(Space, u16)> {
    let seen = |unit: usize| SEEN[unit / 64].load(Ordering::Relaxed) >> (unit % 64) & 1 != 0;
    places().into_iter().enumerate().filter(|&(i, _)| !seen(i + 1)).map(|(_, place)| place).collect()
}

/// What to put in the processor before the unit starts.
#[derive(Clone, Copy, Debug)]
pub struct Regs {
    pub a: u8,
    pub x: u8,
    pub y: u8,
    pub sp: u8,
    /// The status byte; its two bits without a flag are dropped.
    pub p: u8,
}

/// Two consoles, one for the units and one for the interpreter.
pub struct Judge {
    units: Bus,
    interpreter: Bus,
}

/// How a run of units ended.
#[derive(Clone, Debug)]
pub struct Ran {
    /// Cycles the units took.
    pub cycles: u32,
    /// Cycles they had: the limit, or what was left to the next deadline.
    pub room: u32,
    /// Where they handed over.
    pub pc: u16,
    /// The addresses of the instructions the interpreter ran over the same cycles, and `pc`.
    pub path: Vec<u16>,
}

impl Judge {
    pub fn new(rom: &Rom) -> Self {
        let bus = || rom.console(crate::Timing::default());
        Self { units: bus(), interpreter: bus() }
    }

    /// Brings `state` (a frame's start) `instructions` into its frame, to an instruction boundary at which units may
    /// run; `None` when the frame has none after there.
    pub fn into_frame(&mut self, state: &State, instructions: u32) -> Option<State> {
        let bus = &mut self.interpreter;
        bus.set_units(false);
        bus.state = *state;
        bus.start_steps();
        let frame = bus.ppu.frame_number();
        let mut n = 0;
        while bus.ppu.frame_number() == frame {
            if n >= instructions && bus.irq_quiet && bus.cpu.irq_flags.is_empty() && bus.quiet_cycles() > 200 {
                bus.ppu_sync();
                return Some(bus.state);
            }
            bus.step_plain();
            n += 1;
        }
        None
    }

    /// Sets both consoles to `state` with the processor as `regs` says at `place`, where units may run at once.
    fn start(&mut self, state: &State, (space, pc): (Space, u16), regs: Regs) -> Result<(), String> {
        let mut start = *state;
        {
            let State { cpu, mapper, memory, .. } = &mut start;
            cpu.acc = regs.a;
            cpu.x = regs.x;
            cpu.y = regs.y;
            cpu.sp = regs.sp;
            cpu.status = crate::cpu::Status::from_bits_retain(regs.p & 0xCF);
            cpu.pc = pc;
            if let Space::Bank(bank) = space {
                let Mapper::Sxrom(board) = mapper else { return Err("no MMC1".into()) };
                board.mmc1.prg = bank;
                mapper.update_banks(memory);
            }
            if space == Space::Ram {
                let code = &self.units.prg_rom()[RAM_CODE_ROM..RAM_CODE_ROM + RAM_CODE.len()];
                memory.prg_ram_mut()[RAM_CODE].copy_from_slice(code);
            }
        }
        for bus in [&mut self.units, &mut self.interpreter] {
            bus.state = start;
            bus.start_steps();
            bus.settle_steps();
        }
        Ok(())
    }

    /// Plays the frame of `state` to its end from `place`, with units and without. `Err`: what differs.
    pub fn frame(&mut self, state: &State, place: (Space, u16), regs: Regs) -> Result<(), String> {
        self.start(state, place, regs)?;
        self.units.set_units(true);
        self.units.finish_frame();
        self.interpreter.finish_frame();
        differs(&self.units.state, &self.interpreter.state, false).map_err(|d| {
            let start = self.start(state, place, regs).map(|()| self.units.state);
            let unit = start.map_or_else(|e| e, |start| blame(&mut self.units, &start));
            format!("a frame from {place:X?} {regs:02X?}: {d}: {unit}")
        })
    }

    /// Runs the unit at `place` from `state` with the processor as `regs` says and at most `limit` cycles (the unit
    /// and those after it, as far as whole ones fit), and the interpreter over the same cycles; then one more
    /// instruction on both, which sets the three fields a hand-over leaves stale. `Err`: what differs.
    pub fn unit(&mut self, state: &State, place: (Space, u16), regs: Regs, limit: u32) -> Result<Ran, String> {
        let pc = place.1;
        self.start(state, place, regs)?;
        let from = self.units.cpu.cycle;
        self.units.set_units(true);
        let room = limit.min(MOST_CYCLES).min(self.units.quiet_cycles());
        self.units.run_units_for(limit.min(MOST_CYCLES));
        let (cycles, end) = (self.units.cpu.cycle.wrapping_sub(from), self.units.cpu.pc);
        let mut path = vec![pc];
        while self.interpreter.cpu.cycle.wrapping_sub(from) < cycles {
            self.interpreter.step_plain();
            path.push(self.interpreter.cpu.pc);
        }
        let ran = Ran { cycles, room, pc: end, path };
        let what = || format!("{place:X?} {regs:02X?} limit {limit}: {ran:04X?}");
        // After an access of a chip the deadlines may have moved out, but never the limit.
        if cycles > limit {
            return Err(format!("{}: over its limit", what()));
        }
        differs(&self.units.state, &self.interpreter.state, true).map_err(|d| format!("{}: {d}", what()))?;
        self.units.step_plain();
        self.interpreter.step_plain();
        self.units.ppu_sync();
        self.interpreter.ppu_sync();
        differs(&self.units.state, &self.interpreter.state, false)
            .map_err(|d| format!("{} and an instruction: {d}", what()))?;
        Ok(ran)
    }
}

/// Which fields of two different states differ, by their names where the parts can name them.
fn fields(u: &State, i: &State) -> String {
    let named = [
        ("ppu", format!("{:?}", u.ppu), format!("{:?}", i.ppu)),
        ("mapper", format!("{:?}", u.mapper), format!("{:?}", i.mapper)),
        ("apu", format!("{:?}", u.apu), format!("{:?}", i.apu)),
        ("input", format!("{:?}", u.input), format!("{:?}", i.input)),
        ("open bus", format!("{:?}", u.open_bus), format!("{:?}", i.open_bus)),
        ("irq_flags", format!("{:?}", u.cpu.irq_flags), format!("{:?}", i.cpu.irq_flags)),
    ];
    let mut out = Vec::new();
    for (part, a, b) in named {
        for (a, b) in a.split(", ").zip(b.split(", ")).filter(|(a, b)| a != b).take(4) {
            out.push(format!("{part}: units {a}, interpreter {b}"));
        }
    }
    let bytes = |s: &[u8]| s.to_vec();
    for (part, a, b) in [
        ("OAM", bytes(&*u.ppu.oamdata), bytes(&*i.ppu.oamdata)),
        ("secondary OAM", bytes(&*u.ppu.secondary_oamdata), bytes(&*i.ppu.secondary_oamdata)),
        ("sprite cover", bytes(&*u.ppu.spr_cover), bytes(&*i.ppu.spr_cover)),
        ("CHR", bytes(u.memory.region_ref(Src::Chr)), bytes(i.memory.region_ref(Src::Chr))),
        ("CIRAM", bytes(u.memory.region_ref(Src::CiRam)), bytes(i.memory.region_ref(Src::CiRam))),
    ] {
        if let Some(at) = a.iter().zip(&b).position(|(a, b)| a != b) {
            out.push(format!("{part} at {at:X}"));
        }
    }
    if out.is_empty() { "state: a part without names (page tables, operand, addressing mode)".into() } else { out.join("; ") }
}

/// Puts `bytes` into OAM entry `sprite` of a state (what the PPU knows of its lines goes with it).
pub fn set_sprite(state: &mut State, sprite: u8, bytes: [u8; 4]) {
    state.ppu.set_sprite(sprite, bytes);
}

/// The first difference between two states; `handed_over`: right after a run of units, when the last instruction's own
/// fields are stale and the PPU may be behind by different amounts.
pub fn differs(units: &State, interpreter: &State, handed_over: bool) -> Result<(), String> {
    let (u, i) = (units, interpreter);
    macro_rules! same {
        ($($field:ident).+) => {
            if u.$($field).+ != i.$($field).+ {
                return Err(format!("{}: units {:?}, interpreter {:?}", stringify!($($field).+), u.$($field).+, i.$($field).+));
            }
        };
    }
    same!(cpu.pc);
    same!(cpu.acc);
    same!(cpu.x);
    same!(cpu.y);
    same!(cpu.sp);
    same!(cpu.status);
    same!(cpu.cycle);
    same!(cpu.master_clock);
    same!(apu.cpu_cycle);
    same!(apu.master_clock);
    for (at, (a, b)) in u.wram.iter().zip(i.wram.iter()).enumerate() {
        if a != b {
            return Err(format!("RAM ${at:04X}: units {a:02X}, interpreter {b:02X}"));
        }
    }
    if u.memory.prg_ram() != i.memory.prg_ram() {
        let at = (0..0x2000).find(|&at| u.memory.prg_ram()[at] != i.memory.prg_ram()[at]).unwrap_or(0);
        return Err(format!("cartridge RAM ${:04X}", 0x6000 + at));
    }
    if !handed_over {
        // Every byte a state file holds.
        let bytes = |s: &State| postcard::to_allocvec(s).expect("State serializes");
        let (a, b) = (bytes(u), bytes(i));
        if a != b {
            return Err(fields(u, i));
        }
    }
    Ok(())
}

/// The first unit that is wrong in the frame that starts at `before` and that units play otherwise than the
/// interpreter: `bus` plays the frame again with units in ever fewer of its cycles.
#[cold]
#[inline(never)]
pub(crate) fn blame(bus: &mut Bus, before: &State) -> String {
    let mut play = |most: u32| {
        bus.state = *before;
        let stopped = bus.clock_frame_with_units_for(most);
        (stopped, bus.state)
    };
    let (_, right) = play(0);
    let (mut good, mut bad) = (0, 40_000);
    if differs(&play(bad).1, &right, false).is_ok() {
        return "no unit, played alone from the frame's start".into();
    }
    while bad - good > 1 {
        let middle = good.midpoint(bad);
        if differs(&play(middle).1, &right, false).is_ok() { good = middle } else { bad = middle }
    }
    let (pc, _) = play(good);
    let what = differs(&play(bad).1, &right, false).expect_err("bad differs");
    format!("the unit at ${pc:04X}, over by cycle {bad} of the frame ({what})")
}

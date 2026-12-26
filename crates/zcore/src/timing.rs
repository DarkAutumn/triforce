//! Which clocks and collision rules a console has ([`Timing`]).

use std::sync::LazyLock;

/// A console's timing: where its clocks stand to each other at power on, and what a DMC sample fetch does in the few
/// cases the first timing had wrong. It is a property of the [`ZCore`](crate::ZCore), not of its
/// [`MachineState`](crate::MachineState): a state of either plays on in either, by the rules of the console it is
/// restored to. A run from power on replays only in the timing it was recorded in, so a replay names it.
///
/// `V2`, the default since 2.1.0.0, starts as MesenCE 2.2.1 does on its defaults (the emulator speedrunners play;
/// docs/decisions.md, 2026-12-25), so a run plays there as the movie it is here. What a console does is in `~/zelda/movie-check.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Timing {
    /// TetaNES' start and rules: every run recorded before version 9 of the replay format.
    V1,
    /// Mesen's start:
    ///
    /// - the picture stands five dots further at the first instruction;
    /// - the first pre-render line keeps its last dot and the second drops it, where `V1`'s first drops it;
    /// - the sample timer ticks two CPU cycles sooner.
    ///
    /// And these rules, each from a test program checked on consoles:
    ///
    /// - a sample byte that comes after an output cycle ended is not taken by that one;
    /// - while the CPU waits on a read of `$4000-$401F`, the fetch also reads the register that the low five bits of
    ///   the sample's address name (nesdev "DMA", "Register conflicts");
    /// - a channel switched off stops two or three cycles later, and a fetch caught in between is given up;
    /// - an output cycle that ends while a channel is starting does not ask for the byte the start will ask for;
    /// - a start is not held up by the end of an [`Apu`](crate::apu::Apu) cycle block.
    ///
    /// One rule is Mesen's alone, so that its cycles are these: the sprite 0 and overflow flags fall on the pre-render
    /// line's first dot, one before the chip drops them (with the vertical blank flag).
    V2,
}

impl Timing {
    /// Names the timing of every console a process powers on without saying which: `1` or `2` (the default).
    pub const ENV: &str = "TRIFORCE_ZCORE_TIMING";

    /// Its name in a replay.
    pub const fn name(self) -> &'static str {
        match self {
            Self::V1 => "V1",
            Self::V2 => "V2",
        }
    }

    /// The timing a replay names.
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::V1, Self::V2].into_iter().find(|t| t.name() == name)
    }
}

impl Default for Timing {
    fn default() -> Self {
        static CHOSEN: LazyLock<Timing> = LazyLock::new(|| match std::env::var(Timing::ENV).as_deref() {
            Ok("1") => Timing::V1,
            Err(_) | Ok("2") => Timing::V2,
            Ok(other) => panic!("{}={other}: 1 or 2", Timing::ENV),
        });
        *CHOSEN
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bus::Bus, cart::Cart, common::ResetKind, mapper::Nrom};

    fn console(timing: Timing) -> Bus {
        let mut bus = Bus::default();
        bus.timing = timing;
        let mut cart = Cart::empty();
        cart.mapper = Nrom::load(&mut cart).unwrap();
        bus.load_cart(cart);
        bus.reset(ResetKind::Hard);
        bus
    }

    /// The lengths of the first four frames (dots), rendering on, from the first vertical blank to the fifth.
    fn frame_lengths(timing: Timing) -> [u32; 4] {
        let mut bus = console(timing);
        let mut lengths = [0; 5];
        for length in &mut lengths {
            let frame = bus.ppu.frame_number();
            while bus.ppu.frame_number() == frame {
                bus.ppu_clock();
                *length += 1;
            }
            bus.ppu.write_mask(0x1E);
        }
        lengths[1..].try_into().unwrap()
    }

    /// The first pre-render line keeps its last dot on the chip (its odd-frame latch is down after a reset): the frame
    /// from the first vertical blank to the second is whole.
    #[test]
    fn the_first_short_frame() {
        assert_eq!(frame_lengths(Timing::V1), [89_341, 89_342, 89_341, 89_342]);
        assert_eq!(frame_lengths(Timing::V2), [89_342, 89_341, 89_342, 89_341]);
    }

    /// What one fetch of a sample byte at `low` (its address's low byte) does to the pads while the CPU waits on
    /// `$4016`: how far each has been read after the one read the program made.
    fn pads_after_a_fetch(timing: Timing, low: u16) -> [u8; 2] {
        let mut bus = console(timing);
        bus.write(0x4016, 0x01);
        bus.write(0x4016, 0x00);
        bus.write(0x4015, 0x10);
        bus.apu.dmc.addr = 0xC000 | low;
        while !bus.cpu.irq_flags(crate::cpu::IrqFlags::DMA_HALT) {
            let _ = bus.read(0x0000);
        }
        let _ = bus.read(0x4016);
        [0, 1].map(|port| bus.input.joypads[port].index)
    }

    /// nesdev "DMA", "Register conflicts", and the 2A03's netlist: a sample at `$xx16` loses no button, one at `$xx17`
    /// clocks the other pad too, any other costs the pad one.
    #[test]
    fn a_fetch_reads_the_register_its_address_names() {
        for (low, v2) in [(0x00, [2, 0]), (0x15, [2, 0]), (0x16, [1, 0]), (0x17, [2, 1]), (0x36, [1, 0]), (0x40, [2, 0])] {
            assert_eq!(pads_after_a_fetch(Timing::V1, low), [2, 0], "${low:02X}");
            assert_eq!(pads_after_a_fetch(Timing::V2, low), v2, "${low:02X}");
        }
    }

    /// Cycles from the write that switches the channel off to the end of the next read, by how many cycles before it
    /// the output cycle that asks for a byte ends (a fetch begins there), on either half of the APU's cycle.
    /// Every other read is `$4016`'s; the second number is how far that pad was read.
    fn switched_off(timing: Timing, before: u16, odd: bool) -> (u32, u8) {
        let mut bus = console(timing);
        bus.write(0x4013, 0x01);
        bus.write(0x4015, 0x10);
        for _ in 0..20 {
            let _ = bus.read(0x0000);
        }
        if (bus.cpu.cycle & 1 != 0) != odd {
            let _ = bus.read(0x0000);
        }
        bus.apu.dmc.bits_remaining = 1;
        bus.apu.dmc.counter = before;
        bus.apu.dmc.cycle = bus.apu.master_clock;
        bus.tick_deadline = 0;
        bus.write(0x4015, 0x00);
        let start = bus.cpu.cycle;
        for read in 0..8 {
            let _ = bus.read([0x4016, 0x0000][read % 2]);
        }
        (bus.cpu.cycle - start - 8, bus.input.joypads[0].index)
    }

    /// A channel switched off stops two or three cycles later: a fetch asked for in time halts the CPU for one cycle
    /// where it was under way, and not at all where it had yet to start. In `V1` it stops at once.
    #[test]
    fn a_fetch_given_up_halts_one_cycle() {
        for odd in [false, true] {
            let v1: Vec<u32> = (0..8).map(|before| switched_off(Timing::V1, before, odd).0).collect();
            let v2: Vec<u32> = (0..8).map(|before| switched_off(Timing::V2, before, odd).0).collect();
            assert!(v1[1..].iter().all(|&halted| halted == 0), "{v1:?}");
            assert!(v2.contains(&1) && v2[4..].iter().all(|&halted| halted == 0), "odd {odd}: {v2:?}");
            // The halted cycle and the read after it are one long read to the pad: four reads, four buttons.
            for (before, &halted) in v2.iter().enumerate().filter(|&(_, &halted)| halted == 1) {
                assert_eq!(switched_off(Timing::V2, before as u16, odd).1, 4, "{before} cycles before, {halted} halted");
            }
        }
    }
}

//! APU DMC (Delta Modulation Channel): the sample reader the console can observe.
//!
//! See: <https://www.nesdev.org/wiki/APU_DMC>

// The APU's internal wiring, whose meaning is the hardware's rather than this crate's. Public for
// tools that digest machine state, not a stable surface - see the module docs on `apu`.
#![allow(missing_docs)]

use crate::{common::ResetKind, timing::Timing};
use serde::{Deserialize, Serialize};

/// The DMC's timer and sample reader: when it asks the CPU for a sample byte (DMA), the bytes
/// left (`$4015` bit 4) and its IRQ.
///
/// The output unit went with audio synthesis (ladder stage Z4): what the reader fetches is not
/// kept here, only when it fetches ([`crate::sound`] plays the bytes). The timer runs whether or
/// not a sample plays; each expiry shifts out one bit, and every eighth starts a new output cycle,
/// which empties the sample buffer into the shifter and asks for the next byte (nesdev "APU DMC",
/// memory reader).
#[derive(Debug, Copy, Clone, Serialize, Deserialize)]
#[must_use]
pub struct Dmc {
    /// APU cycle (within the APU's cycle block) the timer has been run to.
    pub cycle: u32,
    /// Timer counter: cycles left before the next expiry, less one.
    pub counter: u16,
    /// Timer period: the `$4010` rate's CPU cycles, less one.
    pub period: u16,
    /// $4010 bit 7.
    pub irq_enabled: bool,
    /// DMC IRQ asserted (`$4015` bit 7).
    pub irq_pending: bool,
    /// A sample byte fetch the CPU has yet to pick up.
    pub dma_pending: bool,
    /// $4010 bit 6: restart the sample when it ends.
    pub loops: bool,
    /// Address of the next sample byte.
    pub addr: u16,
    /// $4012 sample start address.
    pub sample_addr: u16,
    /// Sample bytes still to fetch (`$4015` bit 4).
    pub bytes_remaining: u16,
    /// $4013 sample length in bytes.
    pub sample_length: u16,
    /// Whether the sample buffer is empty.
    pub buffer_empty: bool,
    /// Cycles until a `$4015` write takes effect (0: none pending): an enable's fetch, or with [`Dmc::STOPS`] a
    /// disable. [`Dmc::HOLDS`] stands beside the count of an enable that keeps an output cycle from asking for a byte.
    pub init: u8,
    /// Bits left in the current output cycle.
    pub bits_remaining: u8,
}

impl Default for Dmc {
    fn default() -> Self {
        Self::new()
    }
}

impl Dmc {
    /// In `init`: the channel stops when the count ends ([`Timing::V2`]).
    pub const STOPS: u8 = 0x80;
    /// In `init`: an output cycle that ends before the count asks for no byte, the count's end will ([`Timing::V2`]).
    pub const HOLDS: u8 = 0x40;
    /// Whether a `$4010` write in the very cycle the timer reloads gives that reload the new rate, in [`Timing::V2`].
    ///
    /// On a console it does (AccuracyCoin, "DMC Reload Timing"). In MesenCE 2.2.1 it doesn't, and `V2` is there so that
    /// a run plays on Mesen as here. Four games of Zelda in five meet it, about twice each, and more than half of the won
    /// ones then no longer play as recorded. So this is the owner's to turn, and turned it is a timing of its own
    /// (`docs/architecture.md`, "The console's timing").
    pub const RELOAD_TAKES_NEW_RATE: bool = false;

    const PERIOD_TABLE_NTSC: [u16; 16] = [
        428, 380, 340, 320, 286, 254, 226, 214, 190, 160, 142, 128, 106, 84, 72, 54,
    ];

    pub const fn new() -> Self {
        Self {
            cycle: 0,
            counter: Self::period(0),
            period: Self::period(0),
            irq_enabled: false,
            irq_pending: false,
            dma_pending: false,
            loops: false,
            addr: 0xC000,
            sample_addr: 0x0000,
            bytes_remaining: 0x0000,
            sample_length: 0x0001,
            buffer_empty: true,
            init: 0,
            bits_remaining: 0x08,
        }
    }

    /// The timer period for a `$4010` rate index.
    pub const fn period(val: u8) -> u16 {
        Self::PERIOD_TABLE_NTSC[(val & 0x0F) as usize] - 1
    }

    /// Where the next sample byte is fetched from.
    #[must_use]
    pub const fn dma_addr(&self) -> u16 {
        self.addr
    }

    const fn init_sample(&mut self) {
        self.addr = self.sample_addr;
        self.bytes_remaining = self.sample_length;
    }

    /// A fetched sample byte reaches the buffer.
    pub const fn load_buffer(&mut self) {
        if self.bytes_remaining > 0 {
            self.buffer_empty = false;
            self.addr = if self.addr == 0xFFFF {
                0x8000
            } else {
                self.addr + 1
            };
            self.bytes_remaining -= 1;
            if self.bytes_remaining == 0 {
                if self.loops {
                    self.init_sample();
                } else if self.irq_enabled {
                    self.irq_pending = true;
                }
            }
        }
    }

    /// $4010 flags and rate.
    pub fn write_timer(&mut self, val: u8, timing: Timing) {
        self.irq_enabled = val & 0x80 == 0x80;
        self.loops = val & 0x40 == 0x40;
        // A full counter was reloaded in this cycle. (Or it came down from a slower rate, the second change of rate within
        // one period: the game writes this register at most once a frame.)
        if Self::RELOAD_TAKES_NEW_RATE && timing == Timing::V2 && self.counter == self.period {
            self.counter = Self::period(val);
        }
        self.period = Self::period(val);
        if !self.irq_enabled {
            self.irq_pending = false;
        }
    }

    /// $4012 sample address.
    pub const fn write_addr(&mut self, val: u8) {
        self.sample_addr = 0xC000 | ((val as u16) << 6);
    }

    /// $4013 sample length.
    pub const fn write_length(&mut self, val: u8) {
        self.sample_length = ((val as u16) << 4) | 1;
    }

    /// $4015 bit 4. `cycle` is the CPU cycle of the write: an enable that has to fetch does so
    /// 2 or 3 cycles later, by its parity. In [`Timing::V2`] a disable too takes that long.
    pub fn set_enabled(&mut self, enabled: bool, cycle: u32, timing: Timing) {
        let delay = if cycle & 0x01 == 0x00 { 2 } else { 3 };
        if !enabled {
            match timing {
                Timing::V1 => self.bytes_remaining = 0,
                Timing::V2 if self.init & Self::STOPS == 0 => self.init = Self::STOPS | delay,
                Timing::V2 => (),
            }
        } else if self.bytes_remaining == 0 {
            self.init_sample();
            self.init = match timing {
                Timing::V1 => delay,
                Timing::V2 => Self::HOLDS | delay,
            };
        }
    }

    /// One cycle of the countdown to a `$4015` write's effect (`init` above zero).
    pub const fn clock_init(&mut self) {
        self.init -= 1;
        if self.init & !(Self::STOPS | Self::HOLDS) > 0 {
            return;
        }
        if self.init & Self::STOPS != 0 {
            self.bytes_remaining = 0;
        } else if self.buffer_empty && self.bytes_remaining > 0 {
            self.dma_pending = true;
        }
        self.init = 0;
    }

    /// Whether a disable has yet to take effect.
    #[must_use]
    pub const fn stopping(&self) -> bool {
        self.init & Self::STOPS != 0
    }

    /// The APU cycle from which the DMC has something to do: every cycle of an enable's
    /// countdown, else the expiry ending the output cycle when it will ask for a byte (a full
    /// buffer to empty and bytes left), else never (`u32::MAX`). Expiries in between only shift.
    #[must_use]
    pub const fn next_event(&self) -> u32 {
        if self.init > 0 {
            return 0;
        }
        if self.buffer_empty || self.bytes_remaining == 0 {
            return u32::MAX;
        }
        let per = self.period as u32 + 1;
        self.cycle + self.counter as u32 + 1 + (self.bits_remaining as u32 - 1) * per
    }

    /// Runs the timer to APU cycle `target`, shifting a bit per expiry.
    pub const fn clock_to(&mut self, target: u32) {
        // The timer can sit ahead of the cycle asked for (`Dmc::reset` parks it a cycle forward);
        // running to a cycle already passed does nothing.
        while target > self.cycle {
            let remaining = target - self.cycle;
            if remaining <= self.counter as u32 {
                self.counter -= remaining as u16;
                self.cycle = target;
                return;
            }
            if self.buffer_empty && self.bits_remaining > 0 {
                // With no byte to start on, the expiries only count bits around: all of them at once.
                let after_first = remaining - self.counter as u32 - 1;
                let more = after_first / (self.period as u32 + 1);
                self.cycle += self.counter as u32 + 1 + more * (self.period as u32 + 1);
                self.counter = self.period;
                let shifted = 8 - self.bits_remaining as u32 + 1 + more;
                self.bits_remaining = 8 - (shifted % 8) as u8;
                continue;
            }
            // `counter + 1` cycles to the expiry: the counter counts down on every cycle but the
            // one it reads zero on, which reloads it.
            self.cycle += self.counter as u32 + 1;
            self.counter = self.period;
            self.step_output();
        }
    }

    const fn step_output(&mut self) {
        if self.bits_remaining > 0 {
            self.bits_remaining -= 1;
        }
        if self.bits_remaining == 0 {
            self.bits_remaining = 8;
            if !self.buffer_empty {
                self.buffer_empty = true;
                if self.bytes_remaining > 0 && self.init & Self::HOLDS == 0 {
                    self.dma_pending = true;
                }
            }
        }
    }

    pub const fn reset(&mut self, kind: ResetKind) {
        self.period = Self::period(0);
        self.counter = self.period;
        // Parked a cycle ahead: TetaNES' start-up alignment, which its DMA test ROMs need.
        self.cycle = 1;
        if let ResetKind::Hard = kind {
            self.sample_addr = 0xC000;
            self.sample_length = 1;
        }
        self.irq_enabled = false;
        self.irq_pending = false;
        self.dma_pending = false;
        self.loops = false;
        self.addr = 0x0000;
        self.bytes_remaining = 0;
        self.buffer_empty = true;
        self.init = 0;
        self.bits_remaining = 0x08;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`Dmc::clock_to`] an expiry at a time, as it was before it counted them at once.
    fn clock_by_expiries(dmc: &mut Dmc, target: u32) {
        while target > dmc.cycle {
            let remaining = target - dmc.cycle;
            if remaining <= u32::from(dmc.counter) {
                dmc.counter -= remaining as u16;
                dmc.cycle = target;
                return;
            }
            dmc.cycle += u32::from(dmc.counter) + 1;
            dmc.counter = dmc.period;
            dmc.step_output();
        }
    }

    /// However many expiries lie between two calls, on one or behind the timer, with a byte buffered or none, with a
    /// `$4010` or `$4015` write between them.
    #[test]
    fn the_timer_run_at_once_is_the_timer_run_by_expiries() {
        let mut seed = 1u32;
        let mut draw = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % n
        };
        for _ in 0..4_000 {
            let mut at_once = Dmc::new();
            at_once.period = Dmc::period(draw(16) as u8);
            at_once.counter = draw(428) as u16;
            at_once.bits_remaining = 1 + draw(8) as u8;
            at_once.buffer_empty = draw(3) != 0;
            at_once.bytes_remaining = draw(3) as u16;
            at_once.cycle = draw(100);
            let mut by_expiries = at_once;
            for _ in 0..6 {
                let per = u32::from(at_once.period) + 1;
                let target = match draw(4) {
                    // On an expiry, and behind the timer.
                    0 => at_once.cycle + u32::from(at_once.counter) + 1 + draw(20) * per,
                    1 => at_once.cycle.saturating_sub(draw(3)),
                    _ => at_once.cycle + draw(3_000),
                };
                at_once.clock_to(target);
                clock_by_expiries(&mut by_expiries, target);
                assert_eq!(format!("{at_once:?}"), format!("{by_expiries:?}"));
                let (rate, enable) = (draw(16) as u8, draw(2) == 0);
                let timing = [Timing::V1, Timing::V2][draw(2) as usize];
                for dmc in [&mut at_once, &mut by_expiries] {
                    dmc.write_timer(rate, timing);
                    dmc.set_enabled(enable, target, timing);
                }
            }
        }
    }
}

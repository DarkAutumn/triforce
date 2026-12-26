//! The game's code as Rust (`zcore::units`) against the interpreter: every unit alone from recorded machines with
//! drawn registers and memory, and whole movies played by both engines from the same state each frame.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicUsize, Ordering};
use zcore::bus::State;
use zcore::units::judge::{Judge, Regs, Space, places, set_sprite};
use zcore::{Engine, Rom, ZCore, state_file};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The ROM; missing panics (`test_rom`), or None with `TRIFORCE_ALLOW_NO_ROM=1`.
fn rom() -> Option<Arc<Rom>> {
    test_rom::bytes().map(|bytes| Rom::from_ines(&bytes).expect("the ROM is Zelda"))
}

struct Draw(u64);

impl Draw {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn byte(&mut self) -> u8 {
        self.next() as u8
    }
    /// An index register's value: a table's index more often than not.
    fn index(&mut self) -> u8 {
        if self.below(3) == 0 { self.byte() } else { self.byte() & 0x0F }
    }
    /// A value a unit may ask for: one of `bytes` (its operands, what its tables hold) or a neighbour of one, or any.
    fn asked_for(&mut self, bytes: &[u8]) -> u8 {
        let near = bytes[self.below(bytes.len())].wrapping_add([0, 0, 1, 0xFF][self.below(4)]);
        if self.below(3) == 0 { self.byte() } else { near }
    }
}

/// Machines somewhere inside a frame: committed start states (rooms of every dungeon and the overworld), each taken a
/// few hundred to a few thousand instructions into its next frame.
fn machines(rom: &Arc<Rom>, judge: &mut Judge) -> Vec<State> {
    // The 100% route's states stand aside: this sample is what `units_not_reached.txt` was written from, and another
    // route's walk would draw a new one.
    let mut paths: Vec<PathBuf> = std::fs::read_dir(repo().join("triforce/states")).unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "state") && !p.file_name().unwrap().to_string_lossy().starts_with("hundred_"))
        .collect();
    paths.sort();
    let mut out = Vec::new();
    let mut draw = Draw(1);
    for path in paths.iter().step_by(paths.len().div_ceil(40)) {
        let file = state_file::decode(rom, &std::fs::read(path).unwrap()).unwrap();
        let mut nes = ZCore::power_on(rom.clone());
        nes.restore(&file.machine);
        // Past the end of the scroll most of them were saved in.
        for _ in 0..draw.below(60) {
            nes.run_frame(0, false);
        }
        let state = nes.bus().state;
        for _ in 0..4 {
            out.extend(judge.into_frame(&state, 50 + draw.below(3000) as u32));
        }
    }
    assert!(out.len() > 60, "{} machines", out.len());
    out
}

/// Rounds a unit in every run of the suite.
const ROUNDS: usize = 32;

/// `TRIFORCE_UNIT_ROUNDS`, or [`ROUNDS`].
fn rounds() -> usize {
    std::env::var("TRIFORCE_UNIT_ROUNDS").map_or(ROUNDS, |n| n.parse().expect("a number"))
}

/// What a round of a unit came to.
enum Way {
    /// It went on at this address.
    Out(u16),
    /// It handed the instruction there over: its address, or where it goes on, was no plain memory, or its value more
    /// than a bank's bit.
    Refused(u16),
    /// Too close to a deadline to start.
    Waited,
}

/// The lines of `tests/units_not_reached.txt`: what [`every_unit_does_what_the_interpreter_does`] says nothing about.
fn not_reached() -> PathBuf {
    repo().join("crates/zcore/tests/units_not_reached.txt")
}

/// Every unit, from machines in the middle of a frame with drawn registers and memory and deadlines close by: with the
/// cycles it asks for it runs and leaves what the interpreter leaves, with one less it does nothing. Every fourth round
/// plays on to the frame's end. A unit with ways out not taken yet gets more rounds.
///
/// The units that never ran, the ways out never taken and the instructions never handed over are listed in
/// `tests/units_not_reached.txt`; the list may shrink, never grow (`TRIFORCE_UNIT_EXITS=1` writes it).
#[test]
fn every_unit_does_what_the_interpreter_does() {
    let Some(rom) = rom() else { return };
    let machines = machines(&rom, &mut Judge::new(&rom));
    let mut units = units::Units::read(&repo(), rom.prg()).unwrap();
    let places = places();
    // A scratch checkout after `units write-each` has none of the committed list's units.
    let committed = places.len() == units.list().unwrap().len();
    if !committed {
        units.each_instruction();
    }
    let list = units.list().unwrap();
    assert_eq!(places.len(), list.len(), "the units built are not the generator's");
    let entries: BTreeSet<(Space, u16)> = places.iter().copied().collect();
    let next = AtomicUsize::new(0);
    let missing = Mutex::new(BTreeSet::new());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let mut judge = Judge::new(&rom);
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&place) = places.get(at) else { break };
                    let unit = &list[at];
                    assert_eq!(u32::from(place.1), unit.pc, "unit {at}");
                    let (mut left, mut refusals) = (unit.exits.clone(), unit.refusals.clone());
                    let mut ran = false;
                    // More rounds, not to the frame's end, for what is still to be reached.
                    for round in 0..20 * rounds() {
                        if round >= rounds() && left.is_empty() && refusals.is_empty() {
                            break;
                        }
                        let mut draw = Draw((at as u64) << 20 | round as u64);
                        match one(&mut judge, &machines, rom.prg(), place, unit, &entries, round % 4 == 0 && round < rounds(), &mut draw) {
                            Way::Out(exit) => {
                                ran = true;
                                if !left.remove(&Some(u32::from(exit))) {
                                    left.remove(&None);
                                }
                            }
                            Way::Refused(pc) => {
                                ran |= pc != place.1;
                                assert!(
                                    unit.refusals.contains(&u32::from(pc)) || unit.exits.contains(&Some(u32::from(pc))),
                                    "{place:X?} handed over at ${pc:04X} for no reason the generator knows"
                                );
                                refusals.remove(&u32::from(pc));
                            }
                            Way::Waited => (),
                        }
                    }
                    let mut missing = missing.lock().unwrap();
                    if !ran {
                        missing.insert(format!("{place:X?} never ran"));
                    }
                    for exit in left {
                        let exit = exit.map_or("a return or a pointer".into(), |pc| format!("${pc:04X}"));
                        missing.insert(format!("{place:X?} never went on at {exit}"));
                    }
                    for pc in refusals {
                        missing.insert(format!("{place:X?} never handed over ${pc:04X}"));
                    }
                }
            });
        }
    });
    let missing = missing.into_inner().unwrap();
    let count = |what: &str| missing.iter().filter(|l| l.contains(what)).count();
    println!(
        "{} units, {} never ran; of {} ways out {} never taken; of {} hand-overs by address {} never",
        places.len(), count("never ran"),
        list.iter().map(|u| u.exits.len()).sum::<usize>(), count("went on"),
        list.iter().map(|u| u.refusals.len()).sum::<usize>(), count("handed over"),
    );
    if !committed || rounds() != ROUNDS {
        return;
    }
    if std::env::var_os("TRIFORCE_UNIT_EXITS").is_some() {
        std::fs::write(not_reached(), missing.iter().map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    }
    let known = std::fs::read_to_string(not_reached()).unwrap();
    let known: BTreeSet<&str> = known.lines().collect();
    let new: Vec<_> = missing.iter().filter(|l| !known.contains(l.as_str())).collect();
    assert!(new.is_empty(), "no longer reached: {new:#?}");
}

/// One unit from one drawn machine, and what came of it.
fn one(
    judge: &mut Judge,
    machines: &[State],
    prg: &[u8],
    place: (Space, u16),
    unit: &units::Unit,
    entries: &BTreeSet<(Space, u16)>,
    to_the_end: bool,
    draw: &mut Draw,
) -> Way {
    let mut state = machines[draw.below(machines.len())];
    if draw.below(2) == 0 {
        for at in 0..0x100 {
            if draw.below(3) == 0 {
                state.wram[at] = draw.byte();
            }
        }
    }
    if draw.below(2) == 0 {
        for at in 0x300..0x700 {
            if draw.below(4) == 0 {
                state.wram[at] = draw.byte() & if draw.below(2) == 0 { 0xFF } else { 0x0F };
            }
        }
    }
    // The stack a return or a pull finds, the rest of the game's variables, and its data in cartridge RAM.
    if draw.below(4) == 0 {
        // Now and then every return leads where no memory is.
        let nowhere = draw.below(3) == 0;
        for at in (0x100..0x200).chain(0x700..0x800) {
            state.wram[at] = if nowhere { 0x20 + draw.below(0x40) as u8 } else { draw.byte() };
        }
        for _ in 0..200 {
            let at = draw.below(0xC90);
            state.memory.prg_ram_mut()[at] = draw.byte();
        }
    }
    // A sample playing, its next byte due any time.
    if draw.below(6) == 0 {
        let dmc = &mut state.apu.dmc;
        (dmc.bytes_remaining, dmc.buffer_empty) = (1 + draw.below(300) as u16, false);
        (dmc.period, dmc.counter, dmc.bits_remaining) = (53, draw.below(54) as u16, 1 + draw.below(8) as u8);
    }
    // A deadline within the unit's reach: the sound unit's next step, or an edge of vertical blank.
    if draw.below(3) == 0 {
        let apu = &mut state.apu;
        let behind = apu.master_clock - apu.clock + draw.below(60) as u32;
        apu.frame_counter.cycle = apu.frame_counter.step_cycles[apu.frame_counter.step].saturating_sub(behind);
    }
    if draw.below(3) == 0 {
        let ppu = &mut state.ppu;
        let after = draw.below(2) == 0;
        ppu.scanline = if after { 260 } else { 240 };
        ppu.cycle = 340 - draw.below(180) as u16;
        ppu.status_in_vblank = after;
        (ppu.is_visible_scanline, ppu.is_prerender_scanline, ppu.is_render_scanline) = (false, false, false);
        // The CPU's clock may stand anywhere against the PPU's.
        state.cpu.master_clock += draw.below(12) as u32;
    }
    let mut regs = Regs {
        a: draw.byte(),
        x: draw.index(),
        y: draw.index(),
        sp: draw.byte() | if draw.below(4) == 0 { 0 } else { 0x80 },
        p: draw.byte(),
    };
    // The values the unit compares with, where it looks for them.
    if draw.below(2) == 0 {
        for reg in [&mut regs.a, &mut regs.x, &mut regs.y] {
            if draw.below(2) == 0 {
                *reg = draw.asked_for(&unit.bytes);
            }
        }
        // What its tables hold for these indexes.
        let mut asked = unit.bytes.clone();
        for word in unit.bytes.windows(2).map(|w| usize::from(w[0]) | usize::from(w[1]) << 8) {
            for index in [0, usize::from(regs.x), usize::from(regs.y)] {
                let at = word + index;
                asked.extend(match (at, place.0) {
                    (0x6000..0x8000, _) => state.memory.prg_ram().get(at - 0x6000),
                    (0x8000..0xC000, Space::Bank(bank)) => prg.get(usize::from(bank) * 0x4000 + at - 0x8000),
                    (0xC000..0x1_0000, _) => prg.get(at - 0xC000 + 7 * 0x4000),
                    _ => None,
                });
            }
        }
        for at in 0..unit.bytes.len() {
            let low = usize::from(unit.bytes[at]);
            let word = unit.bytes.get(at + 1).map_or(low, |&high| low | usize::from(high) << 8);
            for base in [low, word] {
                if base < 0x800 && draw.below(2) == 0 {
                    // The cell for one of its indexes, or all the monsters' alike.
                    let value = draw.asked_for(&asked);
                    let cells = match draw.below(4) {
                        0 => 0..16,
                        1 => 0..1,
                        2 => usize::from(regs.x)..usize::from(regs.x) + 1,
                        _ => usize::from(regs.y)..usize::from(regs.y) + 1,
                    };
                    cells.for_each(|i| state.wram[base + i & 0x7FF] = value);
                }
            }
        }
    }
    let short = judge.unit(&state, place, regs, unit.need - 1).unwrap_or_else(|what| panic!("{what}"));
    assert_eq!(short.cycles, 0, "{place:X?} ran with a cycle less than its {}", unit.need);
    let ran = judge.unit(&state, place, regs, unit.need).unwrap_or_else(|what| panic!("{what}"));
    // As far as units go from there; and to the frame's end, the interpreter taking its turns at every deadline: what a
    // unit got wrong in time shows in the sound unit's counters by then, if nowhere else.
    if draw.below(6) == 0 {
        judge.unit(&state, place, regs, unit.need + draw.below(4000) as u32).unwrap_or_else(|what| panic!("{what}"));
    }
    if to_the_end {
        judge.frame(&state, place, regs).unwrap_or_else(|what| panic!("{what}"));
    }
    // Its way ends at the first place that is an entry, or the end of its instructions.
    let out = |&pc: &u16| {
        let space = match pc {
            0xC000.. => Space::Fixed,
            0x8000.. => match place.0 {
                Space::Bank(_) => place.0,
                _ => return true,
            },
            _ => Space::Ram,
        };
        u32::from(pc) == unit.end || entries.contains(&(space, pc)) || !(unit.pc..unit.end).contains(&u32::from(pc))
    };
    if let Some(pc) = ran.path.iter().skip(1).copied().find(out) {
        Way::Out(pc)
    } else if unit.exits.contains(&None) && !unit.refusals.contains(&u32::from(ran.pc)) && ran.cycles > 0 {
        // A return or a pointer into the middle of the unit itself.
        Way::Out(ran.pc)
    } else if ran.cycles > 0 || ran.room >= unit.need {
        Way::Refused(ran.pc)
    } else {
        Way::Waited
    }
}

/// The game's two waits on the picture chip (`Nmi_Isr` for last frame's sprite 0 hit to clear,
/// `Scroll_WaitSprite0AndSplit` for this one's), from anywhere in a frame, with sprite 0 anywhere and of any tile: the
/// passes a unit skips (`Bus::pass_over`) are those the interpreter reads in vain.
#[test]
fn waits_end_on_the_same_pass() {
    let Some(rom) = rom() else { return };
    let mut judge = Judge::new(&rom);
    let machines = machines(&rom, &mut judge);
    let mut draw = Draw(5);
    let (mut long, mut ended) = (0, 0);
    for _ in 0..4000 {
        let base = &machines[draw.below(machines.len())];
        // Somewhere in the frame: most of it is the wait for the next.
        let Some(mut state) = judge.into_frame(base, draw.below(9000) as u32) else { continue };
        // The split's row and tile, which has pixels, or any; at the start of a line now and then, where the hit comes
        // within a pass of the last line without one.
        let y = if draw.below(2) == 0 { 0x3D } else { draw.byte() };
        let tile = if draw.below(2) == 0 { 0x61 } else { draw.byte() };
        let x = if draw.below(2) == 0 { draw.below(32) as u8 } else { draw.byte() };
        set_sprite(&mut state, 0, [y, tile, draw.byte() & 0xE3, x]);
        // Rendering switched on by the instruction before the wait.
        if draw.below(8) == 0 {
            let ppu = &mut state.ppu;
            (ppu.mask_rendering_enabled, ppu.mask_prev_rendering_enabled) = (false, false);
            ppu.mask_pending_rendering_update = true;
        }
        state.ppu.status_spr_zero_hit = draw.below(3) == 0;
        // The two for sprite 0, or the two for vertical blank at power on (`Reset`).
        let waits = [(Space::Fixed, 0xE4D4), (Space::Bank(5), SPLIT_WAIT), (Space::Fixed, 0xFF5A), (Space::Fixed, 0xFF61)];
        let (space, load) = waits[if draw.below(4) == 0 { 2 + draw.below(2) } else { draw.below(2) }];
        // From the load, or from behind it, with a flag in A that the PPU may have dropped since.
        let behind = draw.below(3) == 0;
        let place = (space, if behind { load + 3 } else { load });
        // Sprite evaluation off its place.
        if draw.below(8) == 0 {
            state.ppu.oamaddr = [1, 3, 8, 0x40][draw.below(4)];
        }
        let a = if behind { [0x00, 0x40, 0x80, 0xC0][draw.below(4)] } else { draw.byte() };
        let regs = Regs { a, x: 0, y: 0, sp: 0xF0, p: 0x04 };
        let limit = 9 * (1 + draw.below(3000) as u32);
        let ran = judge.unit(&state, place, regs, limit).unwrap_or_else(|what| panic!("{what}"));
        // And over every deadline on the way to the frame's end, whatever comes after the wait.
        judge.frame(&state, place, regs).unwrap_or_else(|what| panic!("{what}"));
        long += usize::from(ran.path.len() > 60);
        ended += usize::from(ran.path.iter().any(|&pc| !(load..load + 7).contains(&pc)));
    }
    assert!(long > 500 && ended > 200, "{long} long waits, {ended} that ended");
}

/// asm:Scroll_WaitSprite0AndSplit
const SPLIT_WAIT: u16 = 0x8521;

/// The game's own loop that copies its code into cartridge RAM (asm:Bank_CopyCommonCodeToRam@Loop) writes a changed copy
/// over a routine that has run as a unit in this frame, and returns into it: the changed bytes must run, whoever stores
/// them.
#[test]
fn a_changed_copy_of_the_ram_code_runs() {
    /// asm:Shove_Begin@SetShoveDir and the `RTS` after it, and where bank 1 holds them.
    const ROUTINE: u16 = 0x7ED1;
    const RETURN: u16 = 0x7EE0;
    const IN_ROM: usize = 0x6500 + 0x7ED1 - 0x6C90;
    const COPY_LOOP: u16 = 0x8D12;
    const FROM: usize = 0x0600;
    let Some(rom) = rom() else { return };
    let mut judge = Judge::new(&rom);
    let machines = machines(&rom, &mut judge);
    // The operands of `STA $C0,X`, `LDA #$40`, `STA $D3,X`, `LDA #$10`; an opcode; and nothing changed.
    for (at, byte) in [(5, 0xC1), (7, 0x41), (9, 0xD4), (11, 0x11), (6, 0xA2), (0, rom.prg()[IN_ROM])] {
        let mut state = machines[at];
        let zcore::mapper::Mapper::Sxrom(board) = &mut state.mapper else { unreachable!() };
        board.mmc1.prg = 1;
        state.mapper.update_banks(&mut state.memory);
        let length = 0x7F00 - usize::from(ROUTINE);
        state.wram[FROM..FROM + length].copy_from_slice(&rom.prg()[IN_ROM..IN_ROM + length]);
        state.wram[FROM + at] = byte;
        let word = |state: &mut State, at: usize, word: u16| {
            state.wram[at..at + 2].copy_from_slice(&word.to_le_bytes());
        };
        word(&mut state, 0x00, FROM as u16);
        word(&mut state, 0x02, ROUTINE);
        // Back from the routine's own `RTS` into the loop, from the loop into the routine.
        word(&mut state, 0x1F1, COPY_LOOP - 1);
        word(&mut state, 0x1F3, ROUTINE - 1);
        let regs = Regs { a: 0, x: 1, y: 0, sp: 0xF0, p: 0x04 };
        judge.frame(&state, (Space::Ram, RETURN), regs).unwrap_or_else(|what| panic!("byte {at}: {what}"));
    }
}

/// Whole movies with both engines from the same state each frame ([`Engine::Check`] panics on a difference).
#[test]
fn movies_play_the_same_on_both_engines() {
    let Some(rom) = rom() else { return };
    let movies = repo().join("corpus/movies");
    for name in ["power_on_to_start", "sword_cave_in_out", "die_continue"] {
        let movie = movie::Movie::load(&movies.join(format!("{name}.tfmovie"))).unwrap();
        let mut nes = ZCore::power_on(rom.clone());
        nes.set_engine(Engine::Check);
        movie::play(&mut Both { nes, rom: rom.clone(), frame: 0 }, &movie, &movies).unwrap();
    }
}

/// Units go on into each other by jumps, never by calls: thousands of them run in a frame on a stack that would not
/// hold as many calls. The language does not promise it, the optimiser does it.
#[cfg(not(debug_assertions))]
#[test]
fn units_need_no_stack() {
    let Some(rom) = rom() else { return };
    let mut nes = Box::new(ZCore::power_on(rom));
    nes.set_engine(Engine::Units);
    std::thread::Builder::new().stack_size(24 << 10)
        .spawn(move || (0..1200).for_each(|frame| nes.run_frame(if frame % 60 == 0 { 0x08 } else { 0 }, false)))
        .unwrap().join().unwrap();
}

struct Both {
    nes: ZCore,
    rom: Arc<Rom>,
    frame: usize,
}

impl movie::Playback for Both {
    fn run_frame(&mut self, buttons: u8) {
        self.frame += 1;
        self.nes.run_frame(buttons, self.frame % 16 == 0);
    }

    fn poke(&mut self, addr: u16, value: u8) {
        self.nes.poke(addr, value);
    }

    fn load_state(&mut self, state: &[u8]) -> anyhow::Result<()> {
        self.nes.restore(&state_file::decode(&self.rom, state)?.machine);
        Ok(())
    }
}

/// What a program may do with a console between frames, in any order: the machine is the same with both engines after
/// every call, whatever the units keep beside it (which code is mapped, whether the RAM copy was compared, the
/// deadlines).
#[test]
fn any_calls_between_frames_leave_the_engines_level() {
    let Some(rom) = rom() else { return };
    let mut paths: Vec<PathBuf> = std::fs::read_dir(repo().join("triforce/states")).unwrap()
        .map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "state")).collect();
    paths.sort();
    let states: Vec<_> = paths.iter().step_by(paths.len() / 12)
        .map(|p| state_file::decode(&rom, &std::fs::read(p).unwrap()).unwrap().machine).collect();
    for seed in 0..6 {
        let mut draw = Draw(seed + 77);
        let mut both = [Engine::Interpreter, Engine::Units].map(|engine| {
            let mut nes = ZCore::power_on(rom.clone());
            nes.set_engine(engine);
            nes
        });
        let mut saved = states[draw.below(states.len())];
        for call in 0..500 {
            let (what, a, b) = (draw.below(16), draw.next(), draw.byte());
            for nes in &mut both {
                match what {
                    0 => nes.restore(&saved),
                    1 => nes.restore(&states[a as usize % states.len()]),
                    2 => {
                        let at = (a % 0x100) as u16;
                        nes.poke(at, nes.ram()[usize::from(at)] ^ (b & 1));
                    },
                    // The blank tile's number in an instruction of the code in cartridge RAM (`LDA #$24` at $6EB6, which
                    // the status bar's digits go through): no longer the ROM's code, and then the ROM's again.
                    3 => nes.poke(0x6EB7, b),
                    4 => nes.poke(0x6EB7, rom.prg()[0x6727]),
                    5 => (0..a % 300).for_each(|_| nes.step_instruction(b).expect("no jam")),
                    6 => nes.set_trace(Some(Box::new(|_| ()))),
                    7 => nes.set_trace(None),
                    8 if a % 8 == 0 => nes.reset(),
                    _ => nes.run_frame(b & !0x0C, a % 5 == 0),
                }
            }
            let now = both.each_ref().map(|nes| state_file::encode(&rom, &nes.snapshot(), 0));
            assert!(now[0] == now[1], "seed {seed}, call {call}: {what}");
            if draw.below(12) == 0 {
                saved = both[0].snapshot();
            }
        }
    }
}

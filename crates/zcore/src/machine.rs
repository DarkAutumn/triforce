//! The machine-level API the rest of triforce uses (plan step 11). Everything else in this crate is
//! the emulator behind it, being cut down by the subtraction ladder (`UPSTREAM.md`); this module's
//! interface stays put while that happens.

use crate::{
    bus::{Bus, State},
    cart::Cart,
    common::ResetKind,
    cpu::TraceHook,
    input::Player,
    mapper::Mapper,
    memory::PrgRom,
    timing::Timing,
    units::judge,
};
use std::sync::{Arc, LazyLock};

/// Frame width in pixels (the whole picture, no overscan crop).
pub const WIDTH: usize = 256;
/// Frame height in pixels (the whole picture, no overscan crop).
pub const HEIGHT: usize = 240;

/// SHA-1 of the 128 KiB PRG payload of *The Legend of Zelda* (USA) as triforce uses it.
pub const ZELDA_PAYLOAD_SHA1: [u8; 20] = [
    0xa1, 0x2d, 0x74, 0xc7, 0x3a, 0x04, 0x81, 0x59, 0x9a, 0x5d, 0x83, 0x23, 0x61, 0xd1, 0x68, 0xf4,
    0x73, 0x7b, 0xbc, 0xf6,
];

/// Why a ROM image was refused.
#[derive(Debug)]
pub enum RomError {
    /// No iNES header.
    NotInes,
    /// An iNES image, but not shaped like Zelda's cartridge.
    WrongCart(String),
    /// Zelda-shaped, but not the expected PRG contents.
    WrongPayload(String),
}

impl std::fmt::Display for RomError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotInes => f.write_str("not an iNES file"),
            Self::WrongCart(why) => write!(
                f,
                "not The Legend of Zelda (mapper 1, 8x16 KiB PRG, CHR-RAM): {why}"
            ),
            Self::WrongPayload(sha) => {
                write!(f, "ROM payload SHA-1 {sha} is not The Legend of Zelda's")
            }
        }
    }
}

impl std::error::Error for RomError {}

/// A validated Zelda ROM image.
pub struct Rom {
    bytes: Vec<u8>,
    /// The PRG-ROM image every console of this ROM shares.
    prg: Arc<PrgRom>,
    payload_sha1: [u8; 20],
}

impl std::fmt::Debug for Rom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rom")
            .field("payload_sha1", &self.payload_sha1)
            .finish_non_exhaustive()
    }
}

/// The iNES header of the Zelda image every console is built from (that of the common dump).
const CANONICAL_HEADER: [u8; 16] = [b'N', b'E', b'S', 0x1A, 8, 0, 0x12, 0, 0, 0, 0, 0, 0, 0, 0, 0];

impl Rom {
    /// Validate an iNES image (header, cartridge shape, payload SHA-1).
    pub fn from_ines(bytes: &[u8]) -> Result<Arc<Rom>, RomError> {
        if bytes.len() < 16 || &bytes[..4] != b"NES\x1a" {
            return Err(RomError::NotInes);
        }
        let mapper = (bytes[6] >> 4) | (bytes[7] & 0xF0);
        if mapper != 1 || bytes[4] != 8 || bytes[5] != 0 || bytes.len() != 16 + 8 * 0x4000 {
            return Err(RomError::WrongCart(format!(
                "mapper {mapper}, {} PRG banks, {} CHR banks, {} bytes",
                bytes[4],
                bytes[5],
                bytes.len()
            )));
        }
        let payload_sha1 = sha1_smol::Sha1::from(&bytes[16..]).digest().bytes();
        if payload_sha1 != ZELDA_PAYLOAD_SHA1 {
            let hex: String = payload_sha1.iter().map(|b| format!("{b:02x}")).collect();
            return Err(RomError::WrongPayload(hex));
        }
        let prg: Box<PrgRom> = bytes[16..]
            .to_vec()
            .into_boxed_slice()
            .try_into()
            .expect("128 KiB PRG-ROM");
        // The machine is built from a canonical header (mapper 1, 8 PRG banks, CHR-RAM, battery
        // PRG-RAM, iNES 1.0) plus the validated payload, so header bits the cart loader would refuse
        // or interpret (trainer, four-screen, NES 2.0 sizes, battery) can't fail or change it.
        let mut canonical = CANONICAL_HEADER.to_vec();
        canonical.extend_from_slice(&bytes[16..]);
        Ok(Arc::new(Rom {
            bytes: canonical,
            prg: Arc::from(prg),
            payload_sha1,
        }))
    }

    /// SHA-1 of the bytes after the 16-byte iNES header.
    pub const fn payload_sha1(&self) -> [u8; 20] {
        self.payload_sha1
    }

    /// A console with this cartridge, just powered on.
    pub(crate) fn console(&self, timing: Timing) -> Bus {
        let mut cart = Cart::from_rom("zelda.nes", &mut &self.bytes[..]).expect("a validated Zelda ROM loads");
        // Share the ROM's image rather than keep the copy the cart was parsed into.
        cart.prg_rom = Arc::clone(&self.prg);
        let mut bus = Bus::new();
        bus.timing = timing;
        bus.load_cart(cart);
        bus.reset(ResetKind::Hard);
        // Power-on spec (TFMOVIE v1): an empty, zero-filled battery.
        bus.memory.prg_ram_mut().fill(0);
        bus
    }

    /// The PRG-ROM image (eight 16 KiB banks, the last one fixed at `$C000`).
    pub fn prg(&self) -> &[u8] {
        &self.bytes[16..]
    }
}

/// A complete, restorable machine state: every emulated byte, in fixed arrays, so a snapshot is a
/// plain copy. The PRG-ROM is not part of it (the [`ZCore`] that restores it supplies its own),
/// nor is the frame buffer.
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct MachineState {
    pub(crate) state: State,
    frame: u64,
    cycles: u64,
}

impl MachineState {
    /// Write RAM ($0000-$07FF) or PRG-RAM ($6000-$7FFF) of a saved state, as [`ZCore::poke`] does on a running
    /// machine (a snapshot fixed up before it is written to a file). Panics on any other address.
    pub fn poke(&mut self, addr: u16, value: u8) {
        match addr {
            0x0000..0x0800 => self.state.wram[usize::from(addr)] = value,
            0x6000..0x8000 => self.state.memory.prg_ram_mut()[usize::from(addr) - 0x6000] = value,
            _ => panic!("poke address ${addr:04X} is outside $0000-$07FF/$6000-$7FFF"),
        }
    }

    /// Read RAM or PRG-RAM of a saved state. Panics on any other address.
    pub fn peek(&self, addr: u16) -> u8 {
        match addr {
            0x0000..0x0800 => self.state.wram[usize::from(addr)],
            0x6000..0x8000 => self.state.memory.prg_ram()[usize::from(addr) - 0x6000],
            _ => panic!("peek address ${addr:04X} is outside $0000-$07FF/$6000-$7FFF"),
        }
    }

    /// Releases controller 2's buttons in a saved state about to become a state file (a snapshot taken while the
    /// Up+A trick was held): a build before replay version 7 loads it, and its `run_frame` never writes controller
    /// 2, so a button held in the file would stay held there for the whole run.  This build sets both pads every
    /// frame ([`ZCore::run_frame_pads`]), so playing on from the state is the same either way.
    pub fn release_pad2(&mut self) {
        self.state.input.joypad_mut(Player::Two).buttons = 0;
    }

    /// The checks a decoded state must pass before a [`ZCore`] runs it: the fields that only ever
    /// hold one value, positions in range and indexes that can't leave their tables. A state that
    /// fails them would load a different machine, panic or never finish a frame.
    pub fn validate(&self) -> Result<(), String> {
        let s = &self.state;
        let checks = [
            (s.cpu.start_cycles == 6 && s.cpu.end_cycles == 6, "CPU cycle constants"),
            (s.ppu.clock_divider == 4, "PPU clock divider"),
            (s.ppu.vblank_scanline == 241 && s.ppu.prerender_scanline == 261, "PPU scanline constants"),
            (s.ppu.scanline <= 261 && s.ppu.cycle <= 340, "PPU position"),
            (s.apu.frame_counter.step < s.apu.frame_counter.step_cycles.len(), "APU frame counter step"),
            (s.memory.pages_in_arena(), "memory page outside the arena"),
            ((1..=8).contains(&s.apu.dmc.bits_remaining), "DMC bit count"),
            (s.ppu.derived_fields_hold(), "PPU fields another field decides"),
            ((s.ppu.scroll.v | s.ppu.scroll.t | s.ppu.scroll.delay_v) <= 0x7FFF, "PPU address past 15 bits"),
        ];
        match checks.iter().find(|(ok, _)| !ok) {
            Some((_, what)) => Err(format!("invalid machine state: {what}")),
            None => Ok(()),
        }
    }
}

/// [`ZCore::step_instruction`] ran an illegal `KIL` opcode, which jams the 6502.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuJammed;

/// What plays a frame ([`ZCore::set_engine`]). The machine is the same whichever does, every byte and cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// The interpreter alone.
    Interpreter,
    /// The game's code as Rust ([`crate::units`]) wherever it can't be told from the interpreter.
    Units,
    /// Both, every frame from the same state: a difference panics and names the first wrong unit.
    Check,
}

impl Engine {
    /// Names the engine of every new console of a process: `0` the interpreter, `1` (the default) the units, `check`
    /// both.
    pub const ENV: &str = "TRIFORCE_ZCORE_UNITS";

    /// Its name in a run's records.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Interpreter => "interpreter",
            Self::Units => "units",
            Self::Check => "check",
        }
    }
}

impl Default for Engine {
    fn default() -> Self {
        static CHOSEN: LazyLock<Engine> = LazyLock::new(|| match std::env::var(Engine::ENV).as_deref() {
            Ok("0") => Engine::Interpreter,
            Err(_) | Ok("1") => Engine::Units,
            Ok("check") => Engine::Check,
            Ok(other) => panic!("{}={other}: 0, 1 or check", Engine::ENV),
        });
        *CHOSEN
    }
}

/// One Zelda console.
pub struct ZCore {
    rom: Arc<Rom>,
    bus: Bus,
    frame: u64,
    /// CPU cycles since power-on; the CPU's own counter is 32 bits and wraps after ~144,000
    /// frames, so each frame's advance is accumulated here.
    cycles: u64,
    rendered: bool,
    pixels: Box<[u8; WIDTH * HEIGHT]>,
    engine: Engine,
}

impl ZCore {
    /// Power on: CPU RAM $00, battery PRG-RAM zeroed, no frame run yet. The console has the process's timing
    /// ([`Timing::ENV`]).
    pub fn power_on(rom: Arc<Rom>) -> Self {
        Self::power_on_as(rom, Timing::default())
    }

    /// [`ZCore::power_on`] with this timing.
    pub fn power_on_as(rom: Arc<Rom>, timing: Timing) -> Self {
        let mut bus = rom.console(timing);
        let engine = Engine::default();
        bus.set_units(engine == Engine::Units);
        Self {
            rom,
            cycles: u64::from(bus.cpu.cycle),
            bus,
            engine,
            frame: 0,
            rendered: false,
            pixels: Box::new([0; WIDTH * HEIGHT]),
        }
    }

    /// The console's timing.
    pub const fn timing(&self) -> Timing {
        self.bus.timing
    }

    /// The ROM this console runs.
    pub const fn rom(&self) -> &Arc<Rom> {
        &self.rom
    }

    /// Run one frame with the NES controller byte (A=0x01, B=0x02, Select=0x04, Start=0x08, Up, Down,
    /// Left, Right) on controller 1 and nothing pressed on controller 2. With `render` false no pixel is
    /// produced; emulation is identical either way.
    pub fn run_frame(&mut self, buttons: u8, render: bool) {
        self.run_frame_pads(buttons, 0, render);
    }

    /// [`ZCore::run_frame`] with `buttons2` held on controller 2 (`$4017`; Zelda reads it every frame, and Up+A
    /// held on it in the item sub-screen goes to the continue/save/retry screen, asm:Submenu_UpdateActive). Both
    /// pads are set every frame, so a frame's buttons never depend on the state it starts from.
    pub fn run_frame_pads(&mut self, buttons: u8, buttons2: u8, render: bool) {
        self.bus.render = render;
        self.bus.input.joypad_mut(Player::One).buttons = buttons;
        self.bus.input.joypad_mut(Player::Two).buttons = buttons2;
        let start = self.bus.cpu.cycle;
        let units = (self.engine == Engine::Check).then(|| self.play_with_units());
        self.bus.sound.begin_frame(self.bus.apu.cpu_cycle);
        if units.is_some() {
            self.bus.clock_frame_noting_units();
        } else {
            self.bus.clock_frame();
        }
        if let Some(both) = units
            && let Err(what) = judge::differs(&both.1, &self.bus.state, false)
        {
            panic!("zcore: frame {}: {what}: {}", self.frame, judge::blame(&mut self.bus, &both.0));
        }
        self.bus.sound.end_frame(self.bus.apu.cpu_cycle);
        assert!(!self.bus.cpu.corrupted, "zcore: the CPU jammed");
        self.cycles += u64::from(self.bus.cpu.cycle.wrapping_sub(start));
        self.frame += 1;
        self.rendered = render;
        if render {
            for (dst, &src) in self.pixels.iter_mut().zip(self.bus.frame().iter()) {
                *dst = (src & 0x3F) as u8;
            }
        }
    }

    /// Chooses what plays the frames from here on; a new console has [`Engine::ENV`]'s.
    pub fn set_engine(&mut self, engine: Engine) {
        self.engine = engine;
        self.bus.set_units(engine == Engine::Units);
    }

    /// The coming frame as the units play it: the state before it, which stands again, and the state after.
    #[cold]
    #[inline(never)]
    fn play_with_units(&mut self) -> Box<(State, State)> {
        let before = self.bus.state;
        // A trace is the interpreter's: with one, nothing runs as units.
        let trace = self.bus.trace.take();
        self.bus.set_units(true);
        self.bus.clock_frame();
        self.bus.set_units(false);
        self.bus.trace = trace;
        Box::new((before, std::mem::replace(&mut self.bus.state, before)))
    }

    /// Starts or stops keeping each frame's sound events ([`ZCore::sound`]). Emulation is identical either
    /// way: sound is computed beside the machine ([`crate::sound`]).
    pub fn set_sound(&mut self, on: bool) {
        self.bus.sound.set_logging(on);
    }

    /// The sound events of the last frame run, for [`Synth::run`](crate::sound::Synth::run); `None` unless
    /// [`ZCore::set_sound`] is on.
    pub fn sound(&self) -> Option<crate::sound::Frame<'_>> {
        self.bus.sound.frame()
    }

    /// The tap and the APU a synthesizer resumes from.
    pub(crate) fn sound_source(&self) -> (&crate::sound::Tap, &crate::apu::Apu) {
        (&self.bus.sound, &self.bus.state.apu)
    }

    /// Palette indices (0..=63) of the last frame, row-major, or `None` if it was not rendered.
    pub fn pixels(&self) -> Option<&[u8; WIDTH * HEIGHT]> {
        self.rendered.then_some(&*self.pixels)
    }

    /// The last frame as RGB (FCEUmm's default palette), or false if it was not rendered. Grayscale
    /// is already applied to the palette indices by the PPU.
    pub fn rgb(&self, out: &mut [u8; WIDTH * HEIGHT * 3]) -> bool {
        if !self.rendered {
            return false;
        }
        for (&px, rgb) in self.pixels.iter().zip(out.chunks_exact_mut(3)) {
            rgb.copy_from_slice(&PALETTE[usize::from(px)]);
        }
        true
    }

    /// CPU RAM $0000-$07FF.
    pub fn ram(&self) -> &[u8; 0x800] {
        &self.bus.wram
    }

    /// Cartridge PRG-RAM $6000-$7FFF.
    pub fn prg_ram(&self) -> &[u8; 0x2000] {
        self.bus.memory.prg_ram()
    }

    /// Write RAM ($0000-$07FF) or PRG-RAM ($6000-$7FFF). Panics on any other address.
    pub fn poke(&mut self, addr: u16, value: u8) {
        match addr {
            0x0000..0x0800 => self.bus.wram[usize::from(addr)] = value,
            0x6000..0x8000 => {
                self.bus.memory.prg_ram_mut()[usize::from(addr) - 0x6000] = value;
            }
            _ => panic!("poke address ${addr:04X} is outside $0000-$07FF/$6000-$7FFF"),
        }
    }

    /// The console's RESET button, pressed between two frames (a soft reset, `ResetKind::Soft`, nesdev "CPU
    /// power up state" and "PPU power up state"): the CPU keeps A, X and Y, sets I, lowers SP by 3 and takes the
    /// reset vector (7 cycles, counted); the PPU's control and mask registers are written 0 and its write latch
    /// and fine X cleared (VRAM address, status flags, VRAM, palette RAM and OAM kept), its scanline and dot
    /// restart at 0; the APU's channels are silenced (the triangle's length counter kept); the MMC1's shift
    /// register is cleared and its PRG mode set to "last bank fixed"; **CPU RAM and the battery RAM keep every
    /// byte**.  The frame count goes on.  Not modelled: the NES PPU ignoring $2000/$2001/$2005/$2006 writes until
    /// the first vertical blank after a reset.  What a reset clears in RAM is the game's own reset code's doing,
    /// as on the console (for Zelda `asm:Reset_Handler`, which waits two vertical blanks before it writes the PPU,
    /// then `asm:Reset_ClearRam`).
    pub fn reset(&mut self) {
        self.bus.reset(ResetKind::Soft);
        self.cycles += u64::from(self.bus.cpu.cycle);
    }

    /// A complete copy of the machine state.
    pub fn snapshot(&self) -> MachineState {
        MachineState {
            state: self.bus.state,
            frame: self.frame,
            cycles: self.cycles,
        }
    }

    /// Return to a [`ZCore::snapshot`] (or a decoded state file). The next frame must be rendered
    /// before `pixels` is valid.
    pub fn restore(&mut self, state: &MachineState) {
        self.bus.state = state.state;
        self.frame = state.frame;
        self.cycles = state.cycles;
        self.rendered = false;
        self.bus.sound.forget();
    }

    /// Return to a snapshot taken during this run and set whether the last frame counts as rendered: for a detour
    /// that rendered no frame since the snapshot (a look-ahead; `run_frame(_, false)` leaves `pixels` alone), pass
    /// the flag from before the detour so the frame before it stays the screen.
    pub fn restore_keeping_frame(&mut self, state: &MachineState, rendered: bool) {
        self.bus.state = state.state;
        self.frame = state.frame;
        self.cycles = state.cycles;
        self.rendered = rendered;
        self.bus.sound.forget();
    }

    /// The last frame was rendered (`pixels` is valid).
    pub const fn rendered(&self) -> bool {
        self.rendered
    }

    /// Frames run since power-on (snapshot/restore carry it).
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    /// CPU cycles since power-on.
    pub const fn cycles(&self) -> u64 {
        self.cycles
    }

    /// Call `hook` before every instruction (at the boundary, before the opcode fetch) until it is
    /// replaced or cleared with `None`. Unset, the cost is one branch per instruction; the hook only
    /// observes, so emulation is identical with or without it.
    pub fn set_trace(&mut self, hook: Option<TraceHook>) {
        self.bus.trace = hook;
    }

    /// Run one CPU instruction (and any interrupt it lets in) with the NES controller byte held on controller 1
    /// (nothing on controller 2, as [`ZCore::run_frame`]), keeping the
    /// PPU, APU and board in step: a debugger's single step, for tools that stop the game mid-frame (at a
    /// routine's entry or return). Stepping with the same `buttons` until the PPU starts the next frame runs
    /// the instructions [`ZCore::run_frame`] would run and leaves the same machine and cycle count; only the
    /// frame count does not advance (it is counted by `run_frame`). On the step that starts a frame the clocks
    /// are rebased as `run_frame` rebases them, so any number of frames can be stepped.
    ///
    /// - Without a trace hook ([`ZCore::set_trace`]), a step on the game's idle `JMP` to itself runs as many
    ///   iterations as nothing else can happen in, as `run_frame` does: one step, many identical instructions.
    /// - The PPU draws pixels or not as the last `run_frame` said; [`ZCore::pixels`] keeps the last frame's
    ///   picture (with whatever rows a stepped frame overwrote when rendering was on).
    /// - Do not step with [`ZCore::set_sound`] on: the sound log is kept per `run_frame`, so stepped APU writes
    ///   pile up in it with meaningless cycle offsets and the next `run_frame` drops them.
    ///
    /// `Err(CpuJammed)` when the instruction was an illegal `KIL` opcode: the CPU stays jammed (each further
    /// step does nothing) until a [`ZCore::restore`].
    pub fn step_instruction(&mut self, buttons: u8) -> Result<(), CpuJammed> {
        self.bus.input.joypad_mut(Player::One).buttons = buttons;
        self.bus.input.joypad_mut(Player::Two).buttons = 0;
        let start = self.bus.cpu.cycle;
        let frame = self.bus.ppu.frame_number();
        self.bus.clock_instr();
        if self.bus.ppu.frame_number() != frame {
            self.bus.clock_sync();
        }
        self.cycles += u64::from(self.bus.cpu.cycle.wrapping_sub(start));
        if self.bus.cpu.corrupted { Err(CpuJammed) } else { Ok(()) }
    }

    /// Start a routine from the current state as if it had just been called, for tools that run one routine
    /// on a recorded state: the next instruction is at `pc`, with A, X and Y set and PRG bank `prg_bank` (0-7)
    /// selected at $8000-$BFFF, as five writes to $E000 leave the MMC1 (its serial shift register is emptied).
    /// The stack, the flags, the PPU and APU and the frame and cycle counts are left as they are, so the
    /// routine's return pops whatever return address the stack holds.
    ///
    /// Call it between instructions at a point where no interrupt is pending, e.g. at the entry of a routine
    /// the NMI handler calls (it runs with the NMI held off). Right after `run_frame` the frame's NMI is
    /// pending: the redirected routine would run one instruction and be interrupted.
    pub fn redirect(&mut self, pc: u16, prg_bank: u8, a: u8, x: u8, y: u8) {
        debug_assert!(prg_bank < 8, "Zelda's PRG banks are 0-7, not {prg_bank}");
        let state = &mut self.bus.state;
        let Mapper::Sxrom(board) = &mut state.mapper else { unreachable!("Zelda is MMC1") };
        board.mmc1.prg = prg_bank & 0x0F;
        board.mmc1.shift_count = 0;
        board.mmc1.write_buffer = 0;
        state.mapper.update_banks(&mut state.memory);
        state.cpu.pc = pc;
        state.cpu.acc = a;
        state.cpu.x = x;
        state.cpu.y = y;
    }

    /// The emulator underneath, for tools that read internal state.
    #[doc(hidden)]
    pub const fn bus(&self) -> &Bus {
        &self.bus
    }
}

/// FCEUmm's default NES palette, entries 0-63: libretro-fceumm `src/palettes/palettes.h` `palette[]`
/// at commit e0f3086 (FCEUmm is GPL-2.0-or-later; these 64 colour values are reproduced so that
/// rendered frames look like the stable-retro/FCEUmm frames triforce used before).
pub const PALETTE: [[u8; 3]; 64] = [
    [117, 117, 117],
    [36, 24, 142],
    [0, 0, 170],
    [69, 0, 158],
    [142, 0, 117],
    [170, 0, 16],
    [166, 0, 0],
    [125, 8, 0],
    [65, 44, 0],
    [0, 69, 0],
    [0, 81, 0],
    [0, 60, 20],
    [24, 60, 93],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [190, 190, 190],
    [0, 113, 239],
    [32, 56, 239],
    [130, 0, 243],
    [190, 0, 190],
    [231, 0, 89],
    [219, 40, 0],
    [203, 77, 12],
    [138, 113, 0],
    [0, 150, 0],
    [0, 170, 0],
    [0, 146, 56],
    [0, 130, 138],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [255, 255, 255],
    [60, 190, 255],
    [93, 150, 255],
    [207, 138, 255],
    [247, 121, 255],
    [255, 117, 182],
    [255, 117, 97],
    [255, 154, 56],
    [243, 190, 60],
    [130, 211, 16],
    [77, 223, 73],
    [89, 251, 154],
    [0, 235, 219],
    [121, 121, 121],
    [0, 0, 0],
    [0, 0, 0],
    [255, 255, 255],
    [170, 231, 255],
    [199, 215, 255],
    [215, 203, 255],
    [255, 199, 255],
    [255, 199, 219],
    [255, 190, 178],
    [255, 219, 170],
    [255, 231, 162],
    [227, 255, 162],
    [170, 243, 190],
    [178, 255, 207],
    [158, 255, 243],
    [199, 199, 199],
    [0, 0, 0],
    [0, 0, 0],
];

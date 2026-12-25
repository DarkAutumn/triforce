//! What a headless frame costs on each engine: the same recorded frames from the same states, turn about, in the host's
//! own instructions and cycles (user mode only: a loaded machine changes the cycles somewhat, the instructions not).
//!
//! `cargo run --release -p zcore --example engines -- [--windows N] [--frames N] [--profile KIND] MOVIE...` (corpus
//! movies by name). `--profile play` plays only the units' frames of that kind over and over, for `perf record`.

use std::collections::BTreeMap;
use std::ffi::{c_int, c_long, c_void};
use std::path::Path;
use std::sync::Arc;
use zcore::{Engine, Rom, ZCore};

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
}

/// This thread's instructions and cycles in user mode.
struct Counters([c_int; 2]);

impl Counters {
    fn open() -> Counters {
        const PERF_EVENT_OPEN: c_long = 298;
        // PERF_TYPE_HARDWARE's instructions and cycles.
        Counters([1u64, 0].map(|config| {
            // `perf_event_attr`: type and size, config, and (word 5) the flags `exclude_kernel` and `exclude_hv`.
            let mut attr = [0u64; 16];
            attr[0] = 128 << 32;
            attr[1] = config;
            attr[5] = 1 << 5 | 1 << 6;
            let (this, any, none) = (0 as c_int, -1 as c_int, -1 as c_int);
            let fd = unsafe { syscall(PERF_EVENT_OPEN, attr.as_ptr(), this, any, none, 0 as std::ffi::c_ulong) };
            assert!(fd >= 0, "perf_event_open: {}", std::io::Error::last_os_error());
            fd as c_int
        }))
    }

    fn now(&self) -> [u64; 2] {
        self.0.map(|fd| {
            let mut value = [0u8; 8];
            assert_eq!(unsafe { read(fd, value.as_mut_ptr().cast(), 8) }, 8);
            u64::from_ne_bytes(value)
        })
    }
}

/// What a frame was, by the RAM it left.
fn kind(ram: &[u8; 0x800]) -> &'static str {
    const PLAY: u8 = 5;
    // asm:IsSprite0CheckActive, asm:GameMode, asm:CurSample
    match (ram[0xE3], ram[0x12], ram[0x608]) {
        (1.., _, _) => "split screen",
        (0, PLAY, 0) => "play",
        (0, PLAY, _) => "play, a sample playing",
        _ => "other modes",
    }
}

/// Plays a base movie.
struct Player {
    nes: ZCore,
    rom: Arc<Rom>,
}

impl movie::Playback for Player {
    fn run_frame(&mut self, buttons: u8) {
        self.nes.run_frame(buttons, false);
    }
    fn poke(&mut self, addr: u16, value: u8) {
        self.nes.poke(addr, value);
    }
    fn load_state(&mut self, state: &[u8]) -> anyhow::Result<()> {
        self.nes.restore(&zcore::state_file::decode(&self.rom, state)?.machine);
        Ok(())
    }
}

/// Frames, and instructions and cycles by engine.
type Cost = (u64, [[u64; 2]; 2]);

fn main() -> anyhow::Result<()> {
    let (mut windows, mut frames, mut names, mut profile) = (10, 300, Vec::new(), None);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--windows" => windows = args.next().expect("a number").parse()?,
            "--frames" => frames = args.next().expect("a number").parse()?,
            "--profile" => profile = Some(args.next().expect("a kind of frame")),
            _ => names.push(arg),
        }
    }
    let movies = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/movies");
    let rom = Rom::from_ines(&test_rom::bytes().expect("the ROM"))?;
    let console = |engine| {
        let mut nes = ZCore::power_on(rom.clone());
        nes.set_engine(engine);
        nes
    };
    let mut consoles = [Engine::Interpreter, Engine::Units].map(console);
    let counters = Counters::open();
    let mut costs: BTreeMap<&str, Cost> = BTreeMap::new();
    for name in &names {
        let movie = movie::Movie::load(&movies.join(format!("{name}.tfmovie")))?;
        let mut player = Player { nes: console(Engine::Units), rom: rom.clone() };
        movie::play_base(&mut player, &movie, &movies)?;
        // Plays frames `from..to` on `nes`, handing each to `each` with what it cost.
        let play = |nes: &mut ZCore, from: usize, to: usize, each: &mut dyn FnMut(&ZCore, [u64; 2])| {
            let mut pokes = movie.pokes.iter().skip_while(|p| (p.frame as usize) < from).peekable();
            for k in from..to.min(movie.inputs.len()) {
                while let Some(p) = pokes.next_if(|p| p.frame as usize <= k) {
                    nes.poke(p.addr, p.value);
                }
                let [i, c] = counters.now();
                nes.run_frame(movie.inputs[k], false);
                let [to_i, to_c] = counters.now();
                each(nes, [to_i - i, to_c - c]);
            }
        };
        let mut at = 0;
        for window in 0..windows {
            let start = window * movie.inputs.len().saturating_sub(frames) / windows;
            play(&mut player.nes, at, start, &mut |_, _| ());
            at = start;
            let state = player.nes.snapshot();
            if let Some(wanted) = &profile {
                let mut before = state;
                let mut again = console(Engine::Units);
                let mut k = start;
                player.nes.restore(&state);
                play(&mut player.nes, start, start + frames, &mut |nes, _| {
                    if kind(nes.ram()) == wanted {
                        for _ in 0..50 {
                            again.restore(&before);
                            again.run_frame(movie.inputs[k], false);
                        }
                    }
                    before = nes.snapshot();
                    k += 1;
                });
                player.nes.restore(&state);
                continue;
            }
            for (engine, nes) in consoles.iter_mut().enumerate() {
                // The first round only warms the host's caches.
                for round in 0..2 {
                    nes.restore(&state);
                    play(nes, start, start + frames, &mut |nes, spent| {
                        if round == 1 {
                            let cost = costs.entry(kind(nes.ram())).or_default();
                            cost.0 += u64::from(engine == 0);
                            (0..2).for_each(|i| cost.1[engine][i] += spent[i]);
                        }
                    });
                }
            }
        }
    }
    let mut all = Cost::default();
    for (n, cost) in costs.values() {
        all.0 += n;
        (0..4).for_each(|i| all.1[i / 2][i % 2] += cost[i / 2][i % 2]);
    }
    println!("{:24}{:>8} | instructions a frame: interpreter, units | cycles a frame", "", "frames");
    for (name, (n, [old, new])) in costs.into_iter().chain([("all", all)]) {
        let row = |i: usize| format!("{:>9} {:>8} x{:<5.1}", old[i] / n, new[i] / n, old[i] as f64 / new[i] as f64);
        println!("{name:24}{n:8} | {} | {}", row(0), row(1));
    }
    Ok(())
}

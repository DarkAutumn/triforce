//! The machine API on the real ROM: render toggle, snapshot/restore and the state file.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use zcore::{Rom, Timing, ZCore, state_file};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The ROM; missing panics (`test_rom`), or None with `TRIFORCE_ALLOW_NO_ROM=1`.
fn rom() -> Option<Arc<Rom>> {
    test_rom::bytes().map(|bytes| Rom::from_ines(&bytes).expect("the ROM is Zelda"))
}

/// `power_on_to_start`'s inputs (it has no pokes).
fn inputs() -> Vec<u8> {
    let m = movie::Movie::load(&repo().join("corpus/movies/power_on_to_start.tfmovie")).unwrap();
    assert!(m.pokes.is_empty() && m.base().is_none());
    m.inputs
}

#[test]
fn render_off_emulates_identically() {
    let Some(rom) = rom() else { return };
    let (mut on, mut off) = (ZCore::power_on(rom.clone()), ZCore::power_on(rom));
    for (k, &x) in inputs().iter().enumerate() {
        on.run_frame(x, true);
        off.run_frame(x, k % 7 == 0);
        assert_eq!(on.ram(), off.ram(), "frame {k}");
        assert_eq!(on.cycles(), off.cycles(), "frame {k}");
        assert_eq!(off.pixels().is_some(), k % 7 == 0);
        if k % 7 == 0 {
            assert_eq!(on.pixels(), off.pixels(), "frame {k}");
        }
    }
    assert_eq!(on.prg_ram(), off.prg_ram());
    let mut rgb = vec![0u8; 256 * 240 * 3];
    assert!(on.rgb((&mut rgb[..]).try_into().unwrap()));
    off.run_frame(0, false);
    assert!(!off.rgb((&mut rgb[..]).try_into().unwrap()));
}

#[test]
fn state_file_round_trips() {
    let Some(rom) = rom() else { return };
    let inputs = inputs();
    let mut a = ZCore::power_on(rom.clone());
    for &x in &inputs[..inputs.len() / 2] {
        a.run_frame(x, false);
    }
    let bytes = state_file::encode(&rom, &a.snapshot(), 0b10);
    let f = state_file::decode(&rom, &bytes).unwrap();
    assert_eq!(f.flags, 0b10);
    let mut b = ZCore::power_on(rom);
    b.restore(&f.machine);
    assert_eq!(a.frame(), b.frame());
    for &x in &inputs[inputs.len() / 2..] {
        a.run_frame(x, true);
        b.run_frame(x, true);
    }
    assert_eq!(a.ram(), b.ram());
    assert_eq!(a.prg_ram(), b.prg_ram());
    assert_eq!(a.cycles(), b.cycles());
    assert_eq!(a.pixels(), b.pixels());
}

/// The state is a flat `Copy` value: 19 KiB of cartridge arena (zero page, PRG-RAM, CHR-RAM,
/// CIRAM), 2 KiB of work RAM, 256 bytes of OAM and the PPU's 256-byte sprite cover map, the PPU's
/// ~1.9 KiB per-scanline sprite-range cache, plus a few hundred bytes of registers and page tables.
/// 26 KiB leaves room for that and nothing else: a ROM image (128 KiB) or a frame buffer (120 KiB)
/// creeping back in fails here.
#[test]
fn machine_state_is_small_and_copy() {
    fn copy<T: Copy>() {}
    copy::<zcore::MachineState>();
    let size = std::mem::size_of::<zcore::MachineState>();
    eprintln!("size_of::<MachineState>() = {size}");
    assert!(size <= 26 * 1024, "MachineState is {size} bytes");
}

/// Snapshots are plain copies: restoring one and replaying gives the same frames, RAM and cycles.
#[test]
fn snapshot_restore_replays_identically() {
    let Some(rom) = rom() else { return };
    let inputs = inputs();
    let mut nes = ZCore::power_on(rom);
    for &x in &inputs {
        nes.run_frame(x, false);
    }
    let snap = nes.snapshot();
    let mut seed = 7u64;
    let random: Vec<u8> = (0..600)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8 & !0x0C
        })
        .collect();
    let run = |nes: &mut ZCore| {
        let mut out = Vec::new();
        for &x in &random {
            nes.run_frame(x, false);
            out.extend_from_slice(nes.ram());
            out.extend_from_slice(&nes.cycles().to_le_bytes());
        }
        out
    };
    let first = run(&mut nes);
    let bytes = zcore::state_file::encode(nes.rom(), &nes.snapshot(), 0);
    eprintln!("gameplay TFZSTATE file: {} bytes", bytes.len());
    nes.restore(&snap);
    assert_eq!(run(&mut nes), first);
}

#[test]
fn state_file_errors() {
    let Some(rom) = rom() else { return };
    let z = ZCore::power_on(rom.clone());
    let good = state_file::encode(&rom, &z.snapshot(), 0);
    let msg = |b: &[u8]| {
        state_file::decode(&rom, b)
            .err()
            .expect("refused")
            .to_string()
    };
    assert!(msg(&[0x1f, 0x8b, 8, 0]).contains("legacy stable-retro state"));
    assert!(msg(b"NOTASTATEFILE_________________________").contains("not a TFZSTATE"));
    let mut v = good.clone();
    v[8] = 0x7F;
    assert!(msg(&v).contains("version 127"));
    let mut r = good.clone();
    r[10] ^= 1;
    assert!(msg(&r).contains("different ROM"));
    assert!(msg(&good[..good.len() - 1]).contains("truncated"));
}

#[test]
fn rom_validation() {
    let Some(bytes) = test_rom::bytes() else { return };
    let rom = Rom::from_ines(&bytes).expect("the ROM is Zelda");
    assert_eq!(rom.payload_sha1(), zcore::machine::ZELDA_PAYLOAD_SHA1);
    assert!(matches!(
        Rom::from_ines(&bytes[1..]),
        Err(zcore::RomError::NotInes)
    ));
    let mut wrong = bytes.clone();
    wrong[100] ^= 1;
    assert!(matches!(
        Rom::from_ines(&wrong),
        Err(zcore::RomError::WrongPayload(_))
    ));
    let mut mapper = bytes;
    mapper[6] = 0;
    assert!(matches!(
        Rom::from_ines(&mapper),
        Err(zcore::RomError::WrongCart(_))
    ));
}

/// Header bits outside mapper/bank counts (trainer, four-screen, archaic/NES 2.0 byte 7, NES 2.0
/// RAM sizes, no battery) don't fail or change the machine: it is built from a canonical header.
#[test]
fn header_variants_power_on_like_the_pristine_rom() {
    let Some(bytes) = test_rom::bytes() else { return };
    let pristine = Rom::from_ines(&bytes).unwrap();
    let mut want = ZCore::power_on(pristine.clone());
    want.run_frame(0, false);
    let want = state_file::encode(&pristine, &want.snapshot(), 0);
    let mutations: [&[(usize, u8)]; 5] =
        [&[(6, 0x16)], &[(6, 0x1A)], &[(7, 0x04)], &[(7, 0x08), (10, 0x08)], &[(6, 0x10)]];
    for m in mutations {
        let mut b = bytes.clone();
        for &(i, v) in m {
            b[i] = v;
        }
        let rom = Rom::from_ines(&b).unwrap_or_else(|e| panic!("{m:?}: {e:?}"));
        let mut nes = ZCore::power_on(rom.clone());
        nes.run_frame(0, false);
        assert!(state_file::encode(&rom, &nes.snapshot(), 0) == want, "{m:?}");
    }
}

#[test]
fn poke_outside_ram_panics() {
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| nes.poke(0x2000, 0)));
    let message = result.expect_err("poke outside RAM panics");
    let text = message
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| message.downcast_ref::<&str>().copied())
        .unwrap_or_default();
    assert!(text.contains("outside"), "{text}");
}

/// Poke reaches the last byte of work RAM and both ends of PRG-RAM; the first byte past either
/// window panics (the RAM mirrors at $0800-$1FFF are not pokeable).
#[test]
fn poke_reaches_both_window_edges() {
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom);
    nes.poke(0x0000, 0x11);
    nes.poke(0x07FF, 0x22);
    nes.poke(0x6000, 0x33);
    nes.poke(0x7FFF, 0x44);
    assert_eq!((nes.ram()[0], nes.ram()[0x7FF]), (0x11, 0x22));
    assert_eq!((nes.prg_ram()[0], nes.prg_ram()[0x1FFF]), (0x33, 0x44));
    for addr in [0x0800u16, 0x5FFF, 0x8000] {
        let rom = nes.rom().clone();
        let refused = std::panic::catch_unwind(move || ZCore::power_on(rom).poke(addr, 0));
        assert!(refused.is_err(), "${addr:04X} accepted");
    }
}

/// After a restore there is no frame to show until one is rendered, even if the console had
/// just drawn one; a frame run without rendering keeps reporting none. The cycle count follows
/// the snapshot (back in time on restore) and otherwise only grows.
#[test]
fn restore_drops_the_frame_and_rewinds_the_cycle_count() {
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom);
    let mut rgb = vec![0u8; 256 * 240 * 3];
    let rgb: &mut [u8; 256 * 240 * 3] = (&mut rgb[..]).try_into().unwrap();
    assert!(nes.pixels().is_none() && !nes.rgb(rgb), "nothing drawn at power-on");
    nes.run_frame(0, true);
    let snap = nes.snapshot();
    let (frame, cycles) = (nes.frame(), nes.cycles());
    let mut last = cycles;
    for _ in 0..30 {
        nes.run_frame(0, true);
        assert!(nes.cycles() > last, "cycles only grow");
        last = nes.cycles();
    }
    assert!(nes.pixels().is_some());

    nes.restore(&snap);
    assert_eq!((nes.frame(), nes.cycles()), (frame, cycles));
    assert!(nes.pixels().is_none() && !nes.rgb(rgb), "no frame after restore");
    nes.run_frame(0, false);
    assert!(nes.pixels().is_none(), "a non-rendered frame shows nothing");
    nes.run_frame(0, true);
    assert!(nes.pixels().is_some() && nes.rgb(rgb));
    assert_eq!(nes.frame(), frame + 2);
}

/// The RESET button (`ZCore::reset`) on a game in play (`power_on_to_start`: LINK registered in slot 1, Link in
/// overworld 0x77), against what the console does: CPU RAM and the battery RAM keep every byte through the
/// press; the first instruction after it is the reset vector's target, Zelda's `asm:Reset_Handler`, whose path
/// (`asm:Reset_RunGame`) reaches `asm:Save_InitSaveRam` with both save-RAM markers present ($6001 = $5A, $7FFF =
/// $A5), so the registered file is kept (the warm start; at power on the battery RAM is 0 and is cleared), and
/// `asm:Reset_ClearRam`, which seeds `Random` ($18) with $40 and the other twelve bytes with 0: from then on the
/// thirteen random bytes step once an NMI through the same sequence as after power on (with no button pressed,
/// 8 frames sooner here: measured, Nov 25; a frame whose work overruns the next vertical blank loses that NMI and
/// its step, `asm:Nmi_Isr`, so the offset between two paths depends on what their screens did).  A
/// snapshot taken right after the press plays on frame for frame like the machine that was reset.
#[test]
fn reset_keeps_ram_and_restarts_the_game_as_the_console_does() {
    let Some(rom) = rom() else { return };
    let inputs = inputs();
    let mut nes = ZCore::power_on(rom.clone());
    for &x in &inputs {
        nes.run_frame(x, false);
    }
    assert_eq!((nes.ram()[0x12], nes.ram()[0x10], nes.ram()[0xEB]), (5, 0, 0x77), "in play in 0x77");
    assert_eq!((nes.prg_ram()[0x0001], nes.prg_ram()[0x1FFF]), (0x5A, 0xA5), "save RAM markers written");
    let (ram, prg_ram, frame) = (*nes.ram(), *nes.prg_ram(), nes.frame());
    let cycles = nes.cycles();

    nes.reset();
    assert_eq!(nes.ram(), &ram, "CPU RAM keeps every byte through the press");
    assert_eq!(nes.prg_ram(), &prg_ram, "battery RAM keeps every byte through the press");
    assert_eq!(nes.frame(), frame, "a reset runs no frame");
    assert_eq!(nes.cycles(), cycles + 7, "the reset's 7 cycles count");
    let pressed = nes.snapshot();

    let (tx, rx) = std::sync::mpsc::channel();
    nes.set_trace(Some(Box::new(move |r: &zcore::TraceRow| {
        tx.send(r.pc).unwrap();
    })));
    nes.run_frame(0, false);
    nes.set_trace(None);
    let reset = u16::from_le_bytes([nes.bus().peek(0xFFFC), nes.bus().peek(0xFFFD)]);
    assert_eq!(rx.try_iter().next(), Some(reset), "the first instruction is the reset vector's target");

    let mut after_rng = vec![nes.ram()[0x18..0x25].to_vec()];
    for _ in 1..600 {
        nes.run_frame(0, false);
        after_rng.push(nes.ram()[0x18..0x25].to_vec());
    }
    assert_eq!(after_rng[1], [0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "Random seeded by Reset_ClearRam");
    assert_eq!(nes.ram()[0x12], 0, "back on the title screen (GameMode 0)");
    assert_eq!(nes.prg_ram()[..0x0530], prg_ram[..0x0530], "the saved files are kept (warm start)");
    // Random steps once an NMI, whatever the buttons: frames 300-599 after the press hold the bytes of power on's
    // frames 308-607, both idle on the title screen.
    let mut fresh = ZCore::power_on(rom.clone());
    let power_on_rng: Vec<Vec<u8>> = (0..700)
        .map(|_| {
            fresh.run_frame(0, false);
            fresh.ram()[0x18..0x25].to_vec()
        })
        .collect();
    let apart = (0..=60)
        .find(|&d| (300..600).all(|k| after_rng[k] == power_on_rng[k + d]))
        .expect("the random bytes after a reset follow the power-on sequence");
    assert_eq!(apart, 8, "the random bytes run 8 frames ahead of power on's");

    let mut twin = ZCore::power_on(rom);
    twin.restore(&pressed);
    for _ in 0..600 {
        twin.run_frame(0, false);
    }
    assert_eq!(state_bytes(&twin), state_bytes(&nes), "a snapshot after the press plays on the same");
}

/// The whole machine state, as bytes (`MachineState` has no `PartialEq`).
fn state_bytes(nes: &ZCore) -> Vec<u8> {
    postcard::to_allocvec(&nes.snapshot()).unwrap()
}

/// Two consoles fed the same movie: one draws every frame, the other none.
struct RenderTwins {
    on: ZCore,
    off: ZCore,
    rom: Arc<Rom>,
    frames: usize,
}

impl movie::Playback for RenderTwins {
    fn run_frame(&mut self, buttons: u8) {
        self.on.run_frame(buttons, true);
        self.off.run_frame(buttons, false);
        self.frames += 1;
        assert!(self.on.pixels().is_some() && self.off.pixels().is_none());
        assert_eq!(state_bytes(&self.on), state_bytes(&self.off), "frame {}", self.frames);
        assert_eq!(self.on.cycles(), self.off.cycles(), "frame {}", self.frames);
    }

    fn poke(&mut self, addr: u16, value: u8) {
        self.on.poke(addr, value);
        self.off.poke(addr, value);
    }

    fn load_state(&mut self, state: &[u8]) -> anyhow::Result<()> {
        let file = state_file::decode(&self.rom, state).map_err(|e| anyhow::anyhow!("{e}"))?;
        self.on.restore(&file.machine);
        self.off.restore(&file.machine);
        Ok(())
    }
}

/// Plan step 11, render toggle: the corpus has no scripted `transition_under_fire` (dropped, see
/// `docs/decisions.md`), so this plays the chain run `chain-post-d1-500` from its start state
/// (0:0x37): 20 rooms of agent play across the overworld into Dungeon 3, scrolling between rooms
/// with enemies active and taking hits. Every frame's complete machine state (CPU, PPU, APU,
/// mapper, all memory) and cycle count must match between drawing every frame and drawing none.
#[test]
fn render_off_matches_render_on_through_a_chain() {
    let Some(rom) = rom() else { return };
    let dir = repo().join("corpus/movies");
    let m = movie::Movie::load(&dir.join("chain-post-d1-500.tfmovie")).unwrap();
    let mut twins = RenderTwins {
        on: ZCore::power_on(rom.clone()),
        off: ZCore::power_on(rom.clone()),
        rom,
        frames: 0,
    };
    movie::play(&mut twins, &m, &dir).unwrap();
    assert!(twins.frames > 5_000);
    assert_eq!(twins.on.ram()[0x10], 3, "the run ends in Dungeon 3");
}

/// Plan step 11, RGB output: frame 600 of `title_idle_3600` converts to a full 256x240 RGB frame
/// with every pixel the palette colour of its index, and the picture reaches the top or bottom row
/// (no overscan crop): some pixel of row 0 or row 239 is not the backdrop in the index frame, and
/// not the backdrop colour in the RGB frame.
#[test]
fn title_rgb_frame_is_full_and_follows_the_palette() {
    let Some(rom) = rom() else { return };
    let m = movie::Movie::load(&repo().join("corpus/movies/title_idle_3600.tfmovie")).unwrap();
    assert!(m.base().is_none() && m.pokes.is_empty());

    let mut nes = ZCore::power_on(rom);
    for &x in &m.inputs[..600] {
        nes.run_frame(x, true);
    }
    let px = nes.pixels().expect("rendered");
    assert_eq!(px.len(), 256 * 240);

    let mut rgb = Box::new([0u8; 256 * 240 * 3]);
    assert!(nes.rgb(&mut rgb));
    for (i, &p) in px.iter().enumerate() {
        assert_eq!(rgb[i * 3..i * 3 + 3], zcore::machine::PALETTE[usize::from(p)], "pixel {i}");
    }
    let backdrop = nes.bus().ppu_bus_peek(0x3F00) & 0x3F;
    let backdrop_rgb = zcore::machine::PALETTE[usize::from(backdrop)];
    let edge_pixel = [0usize, 239].into_iter().flat_map(|row| row * 256..row * 256 + 256).find(|&i| {
        px[i] != backdrop && rgb[i * 3..i * 3 + 3] != backdrop_rgb
    });
    assert!(edge_pixel.is_some(), "rows 0 and 239 are all backdrop ({backdrop:#04x})");
}

/// The trace hook sees every instruction, from the boundary, and leaves emulation untouched.
#[test]
fn trace_hook_observes_without_changing_anything() {
    let Some(rom) = rom() else { return };
    let inputs = inputs();
    let (mut traced, mut plain) = (ZCore::power_on(rom.clone()), ZCore::power_on(rom));
    let (tx, rx) = std::sync::mpsc::channel();
    traced.set_trace(Some(Box::new(move |r: &zcore::TraceRow| {
        tx.send(*r).unwrap();
    })));
    for &x in &inputs[..120] {
        traced.run_frame(x, false);
        plain.run_frame(x, false);
    }
    traced.set_trace(None);
    traced.run_frame(0, false);
    plain.run_frame(0, false);
    assert_eq!(state_bytes(&traced), state_bytes(&plain));
    let rows: Vec<zcore::TraceRow> = rx.try_iter().collect();
    // About 1 instruction per 3 cycles; the first is the reset vector's target.
    assert!(rows.len() > 120 * 29_780 / 8, "{} rows", rows.len());
    let reset = u16::from_le_bytes([plain.bus().peek(0xFFFC), plain.bus().peek(0xFFFD)]);
    assert_eq!(rows[0].pc, reset);
    // The fixed bank ($C000-$FFFF) never switches, so its opcodes can be checked afterwards.
    assert!(rows.iter().filter(|r| r.pc >= 0xC000).all(|r| r.opcode == plain.bus().peek(r.pc)));
}

/// Pins the `postcard` body of the power-on state (not the zstd file, whose bytes a zstd upgrade may
/// change): any change to `MachineState`'s layout or to the power-on state changes it and must bump
/// `state_file::VERSION` with a decoder for the version before (then update this digest). Version 7 did not
/// change it (sections beside the machine): `V1`'s digest is version 6's.
#[test]
fn power_on_state_body_is_pinned() {
    let Some(rom) = rom() else { return };
    assert_eq!((state_file::OLDEST_VERSION, state_file::VERSION), (6, 7));
    for (timing, digest) in [
        (Timing::V1, "6d71c4d4481ba5590740e2c14198d3c22694a91ba7a3edc0e4f485b5738ba0d4"),
        (Timing::V2, "dcdf8f10e79b06dc6d16274dad2e34a664dc0f4bca0f73ad44947dd607b386ae"),
    ] {
        let body = postcard::to_allocvec(&ZCore::power_on_as(rom.clone(), timing).snapshot()).unwrap();
        assert_eq!(blake3::hash(&body).to_hex().as_str(), digest, "{timing:?}");
    }
}

/// Mid-game pins, sensitive to field order and meaning where the power-on state is all zeros:
/// shipped states of different kinds (game start, a dungeon entry mid-scroll, an overworld walk, a
/// Dungeon 3 entry) decode, play 120 frames of a fixed input pattern, and hash RAM, PRG-RAM and the
/// cycle count. Regenerate the digests together with the states (a `VERSION` bump or an
/// `entry_states build`).
#[test]
fn shipped_states_replay_to_pinned_digests() {
    let Some(rom) = rom() else { return };
    let pins = [
        ("start", "5b39e90eb7f699a4a2efc605df7b0b118fa16ec2978971203a6404657c5d4945"),
        ("2_7ds_0", "f79fc3c6ea73241a00b7d1592c1c55b4f9ce3afaea64861feb52136bb7efdd86"),
        ("0_3cc_0", "c8f12d0c2942212951568ac6a62805c3555931e5b80c302f6964ac8fa76dfa27"),
        ("3_7cs_0", "3ee28a2ed2e339f160a8c6faf8bc29338e21023441e52fd5bbe2c439785a5132"),
    ];
    let mut got = Vec::new();
    for (name, _) in pins {
        let bytes = std::fs::read(repo().join(format!("triforce/states/{name}.state"))).unwrap();
        let f = state_file::decode(&rom, &bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut nes = ZCore::power_on(rom.clone());
        nes.restore(&f.machine);
        for k in 0..120u32 {
            nes.run_frame([0x80, 0x10, 0x40, 0x20, 0x01, 0][(k / 10 % 6) as usize], false);
        }
        let mut h = blake3::Hasher::new();
        h.update(nes.ram());
        h.update(nes.prg_ram());
        h.update(&nes.cycles().to_le_bytes());
        got.push((name, h.finalize().to_hex().to_string()));
    }
    let want: Vec<_> = pins.iter().map(|&(n, d)| (n, d.to_owned())).collect();
    assert_eq!(got, want);
}

/// The shipped start states are files of a version this build reads (6 until the next walk, which writes 7): each
/// decodes, restores and plays on. A layout change that bumps `state_file::VERSION` without a decoder for their
/// version fails here until the states are regenerated.
#[test]
fn shipped_start_states_decode_and_run() {
    let Some(rom) = rom() else { return };
    let dir = repo().join("triforce/states");
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "state"))
        .collect();
    names.sort();
    assert!(!names.is_empty());
    for path in names.iter().step_by(10) {
        let bytes = std::fs::read(path).unwrap();
        let f = state_file::decode(&rom, &bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut nes = ZCore::power_on(rom.clone());
        nes.restore(&f.machine);
        assert!(nes.frame() > 0, "{}", path.display());
        for _ in 0..120 {
            nes.run_frame(0, false);
        }
    }
}

/// The play state the stepping tests start from: `power_on_to_start`'s inputs, then a few frames of walking.
fn play_state(rom: Arc<Rom>) -> ZCore {
    let mut nes = ZCore::power_on(rom);
    for &x in &inputs() {
        nes.run_frame(x, false);
    }
    for _ in 0..20 {
        nes.run_frame(0x80, false);
    }
    nes
}

fn regs(nes: &ZCore) -> (u16, u8, u8, u8, u8, u8) {
    let cpu = &nes.bus().cpu;
    (cpu.pc, cpu.acc, cpu.x, cpu.y, cpu.sp, cpu.status.bits())
}

fn state(nes: &ZCore) -> String {
    format!("{:?}", nes.bus().state)
}

/// Steps until the PPU starts the next frame.
fn step_frame(nes: &mut ZCore, buttons: u8) {
    let frame = nes.bus().ppu.frame_count;
    while nes.bus().ppu.frame_count == frame {
        nes.step_instruction(buttons).expect("the game does not jam");
    }
}

/// `step_instruction` runs the instructions a frame runs, one at a time. With a trace hook set both ways (a hook
/// turns off the fast-forward of the idle `JMP` loop, so both run every iteration), stepping with a frame's
/// buttons as many instructions as `run_frame` traced visits the same addresses and leaves the same RAM, battery
/// RAM and CPU registers, also across the NMI that starts the frame's game code.
#[test]
fn step_instruction_runs_the_frames_instructions() {
    let Some(rom) = rom() else { return };
    let mut nes = play_state(rom);
    let trace = |nes: &mut ZCore| {
        let (tx, rx) = std::sync::mpsc::channel();
        nes.set_trace(Some(Box::new(move |r: &zcore::TraceRow| tx.send(r.pc).unwrap())));
        rx
    };
    for buttons in [0x01, 0x80, 0x41] {
        let start = nes.snapshot();
        let frame = nes.frame();
        let rx = trace(&mut nes);
        nes.run_frame(buttons, false);
        nes.set_trace(None);
        let traced: Vec<u16> = rx.try_iter().collect();
        let framed = (*nes.ram(), *nes.prg_ram(), regs(&nes));
        assert!(traced.len() > 1000, "a frame runs the NMI handler");

        nes.restore(&start);
        let rx = trace(&mut nes);
        for _ in 0..traced.len() {
            nes.step_instruction(buttons).unwrap();
        }
        nes.set_trace(None);
        let stepped: Vec<u16> = rx.try_iter().collect();
        let first = stepped.iter().zip(&traced).position(|(a, b)| a != b);
        assert!(
            first.is_none() && stepped.len() == traced.len(),
            "stepped {} traced {} first difference {first:?}: {:04X?} vs {:04X?}",
            stepped.len(),
            traced.len(),
            first.map(|i| &stepped[i.saturating_sub(3)..(i + 3).min(stepped.len())]),
            first.map(|i| &traced[i.saturating_sub(3)..(i + 3).min(traced.len())])
        );
        assert_eq!((*nes.ram(), *nes.prg_ram(), regs(&nes)), framed);
        assert_eq!(nes.frame(), frame, "only run_frame counts frames");
        nes.restore(&start);
        nes.run_frame(buttons, false);
    }
}

/// Without a hook, stepping until the PPU starts the next frame leaves exactly the machine `run_frame` leaves:
/// the whole emulated state (CPU with its clocks, PPU, APU, board, memory, input) and the cycle count.
#[test]
fn stepping_to_the_frame_boundary_leaves_run_frames_machine() {
    let Some(rom) = rom() else { return };
    let mut nes = play_state(rom);
    for buttons in [0x01, 0x80, 0x41, 0x00] {
        let start = nes.snapshot();
        nes.run_frame(buttons, false);
        let framed = (state(&nes), nes.cycles());
        nes.restore(&start);
        step_frame(&mut nes, buttons);
        assert!(state(&nes) == framed.0, "the stepped machine differs from run_frame's");
        assert_eq!(nes.cycles(), framed.1);
    }
}

/// Controller 2 is set on every frame: from a machine that ran a frame with Up+A held there (`$FB`, its
/// `ButtonsDown`, holds `$88`; the pad's register keeps `$11` in the state), `run_frame` and stepping each run the
/// next frame with nothing on controller 2, to the same machine; a state written to a file has it released.
#[test]
fn run_frame_and_stepping_clear_controller_2() {
    let Some(rom) = rom() else { return };
    let mut nes = play_state(rom);
    nes.run_frame_pads(0, 0x11, false);
    assert_eq!((nes.ram()[0xFB], nes.bus().state.input.joypads[1].buttons), (0x88, 0x11));
    let held = nes.snapshot();
    nes.run_frame(0, false);
    assert_eq!((nes.ram()[0xFB], nes.bus().state.input.joypads[1].buttons), (0, 0));
    let framed = (state(&nes), nes.cycles());
    nes.restore(&held);
    step_frame(&mut nes, 0);
    assert!(state(&nes) == framed.0, "stepping with controller 2 held in the state differs from run_frame");
    assert_eq!(nes.cycles(), framed.1);

    let mut saved = held;
    saved.release_pad2();
    nes.restore(&saved);
    assert_eq!(nes.bus().state.input.joypads[1].buttons, 0);
    nes.run_frame(0, false);
    assert!(state(&nes) == framed.0, "a released state plays on as the held one");
}

/// Frames can be stepped without end: after 12,100 stepped frames (past the 12,000 at which the u32 master
/// clocks would wrap if nothing rebased them; the step that starts a frame does, and so does the NMI's entry
/// while the game has NMIs on) the machine equals one that ran the same frames.
#[test]
fn stepping_many_frames_matches_run_frame() {
    let Some(rom) = rom() else { return };
    let mut stepped = play_state(rom.clone());
    let mut framed = play_state(rom);
    let ppu_frame = stepped.bus().ppu.frame_count;
    for k in 0..12_100u32 {
        let buttons = [0x00, 0x80, 0x20, 0x40, 0x10][(k / 50 % 5) as usize] | u8::from(k % 37 == 0);
        step_frame(&mut stepped, buttons);
        framed.run_frame(buttons, false);
    }
    assert_eq!(stepped.bus().ppu.frame_count, ppu_frame + 12_100);
    assert!(state(&stepped) == state(&framed), "12,100 stepped frames differ from run_frame's");
    assert_eq!(stepped.cycles(), framed.cycles());
}

/// A snapshot taken mid-frame and restored replays identically: step k instructions, snapshot, step m, then
/// restore and step the same m again: the same machine.
#[test]
fn mid_frame_snapshot_restore_and_step_replays() {
    let Some(rom) = rom() else { return };
    let mut nes = play_state(rom);
    for (k, m) in [(1, 5000), (3000, 40), (7000, 9000)] {
        for _ in 0..k {
            nes.step_instruction(0x80).unwrap();
        }
        let mid = nes.snapshot();
        for _ in 0..m {
            nes.step_instruction(0x80).unwrap();
        }
        let first = (state(&nes), nes.cycles());
        nes.restore(&mid);
        for _ in 0..m {
            nes.step_instruction(0x80).unwrap();
        }
        assert!(state(&nes) == first.0, "a restored mid-frame snapshot steps differently");
        assert_eq!(nes.cycles(), first.1);
    }
}

/// A `KIL` opcode jams the CPU: `step_instruction` says so, and a restore clears it.
#[test]
fn step_instruction_reports_a_jam() {
    let Some(rom) = rom() else { return };
    let mut nes = play_state(rom);
    let kil = (0xC000..=0xFFFFu16).find(|&a| nes.bus().peek(a) == 0x02).expect("a $02 byte in bank 7");
    let before = nes.snapshot();
    nes.redirect(kil, 0, 0, 0, 0);
    assert_eq!(nes.step_instruction(0), Err(zcore::CpuJammed));
    nes.restore(&before);
    assert_eq!(nes.step_instruction(0), Ok(()));
}

/// `redirect` starts a routine as if called. In a play frame, at the entry of asm:Mode_Update (bank 7 $EB30,
/// called by the NMI handler, so no interrupt is pending), it sets PC, A, X and Y and selects the PRG bank (bank
/// 4's bytes are read at $8000, though the target is in the fixed bank) and leaves the rest alone: flags, stack
/// pointer, RAM, frame and cycle counts. Running asm:Mmc1_SwitchBank (bank 7 $FFAC, five writes of A's low bits
/// to $E000) with A = 5 then selects bank 5 through the board, and its RTS returns where Mode_Update would have.
#[test]
fn redirect_starts_a_routine_with_registers_and_bank() {
    let Some(rom) = rom() else { return };
    let mut nes = play_state(rom.clone());
    let mut guard = 0;
    while nes.bus().cpu.pc != 0xEB30 {
        nes.step_instruction(0).unwrap();
        guard += 1;
        assert!(guard < 100_000, "Mode_Update is called once a frame");
    }
    let (_, _, _, _, sp, flags) = regs(&nes);
    let (ram, prg_ram, frame, cycles) = (*nes.ram(), *nes.prg_ram(), nes.frame(), nes.cycles());
    nes.redirect(0xFFAC, 4, 0x05, 0x12, 0x34);
    assert_eq!(regs(&nes), (0xFFAC, 0x05, 0x12, 0x34, sp, flags));
    assert_eq!((*nes.ram(), *nes.prg_ram(), nes.frame(), nes.cycles()), (ram, prg_ram, frame, cycles));
    let bank4 = &rom.prg()[4 * 0x4000..5 * 0x4000];
    assert!((0x8000..0xC000u16).step_by(0x101).all(|a| nes.bus().peek(a) == bank4[usize::from(a - 0x8000)]));
    let ret = u16::from_le_bytes([nes.ram()[0x101 + usize::from(sp)], nes.ram()[0x102 + usize::from(sp)]]);
    while nes.bus().cpu.sp <= sp {
        nes.step_instruction(0).unwrap();
    }
    assert_eq!((nes.bus().cpu.sp, nes.bus().cpu.pc), (sp.wrapping_add(2), ret.wrapping_add(1)));
    let bank5 = &rom.prg()[5 * 0x4000..6 * 0x4000];
    assert!((0x8000..0xC000u16).step_by(0x101).all(|a| nes.bus().peek(a) == bank5[usize::from(a - 0x8000)]));
}

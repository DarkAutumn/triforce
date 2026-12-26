//! Types shared across the emulation components.

use serde::{Deserialize, Serialize};

/// Type of reset for types that have different behavior for reset vs power cycling.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[must_use]
pub enum ResetKind {
    /// Soft reset generally doesn't zero-out most registers or RAM.
    Soft,
    /// Hard reset generally zeros-out most registers and RAM.
    Hard,
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::{
        bus::Bus,
        cart::Cart,
        common::ResetKind,
        control_deck::{Config, ControlDeck},
        input::{JoypadBtn, Player},
        ppu::size,
        timing::Timing,
        video::VideoFilter,
    };
    use anyhow::Context;
    use image::{ImageBuffer, Rgba};
    use serde::{Deserialize, Serialize};
    use std::{
        collections::hash_map::DefaultHasher,
        env,
        fmt::Write,
        fs::{self, File},
        hash::{Hash, Hasher},
        io::{self, BufReader, Read},
        path::{Path, PathBuf},
        sync::OnceLock,
        time::{Duration, Instant},
    };

    /// Screenshots of snapshot frames go under the build's target directory (never the source tree):
    /// `fail/` for a mismatch, `pass/` only with `UPDATE_SNAPSHOT`. The hashes in `test_roms/*.json` are the
    /// reference.
    fn result_dir(kind: &str) -> PathBuf {
        static DIRS: OnceLock<PathBuf> = OnceLock::new();
        let root = DIRS.get_or_init(|| {
            env::var_os("CARGO_TARGET_DIR")
                .map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"), PathBuf::from)
                .join("zcore-test-results")
        });
        let directory = root.join(kind);
        if let Err(err) = fs::create_dir_all(&directory) {
            panic!("created test results dir: {directory:?}. {err}");
        }
        directory
    }

    /// Declares one `#[test]` per named ROM in a `test_roms/` directory.
    ///
    /// Expectations come from that directory's `tests.json`; see the module docs on
    /// [`tests`](self) for what a ROM test asserts and how to add one.
    #[macro_export]
    macro_rules! test_roms {
        ($mod:ident, $directory:expr, $( $(#[ignore = $reason:expr])? $test:ident ),* $(,)?) => {
            mod $mod {$(
                $(#[ignore = $reason])?
                #[test]
                fn $test() -> anyhow::Result<()> {
                    $crate::common::tests::test_rom($directory, stringify!($test))
                }
            )*}
        };
    }
    /// A change to the console a `tests.json` frame applies before it is checked.
    #[derive(Debug, Copy, Clone, Serialize, Deserialize)]
    enum Action {
        Reset(ResetKind),
        Joypad((Player, JoypadBtn)),
        SetVideoFilter(VideoFilter),
    }

    #[derive(Default, Debug, Clone, Serialize, Deserialize)]
    #[serde(default)]
    #[must_use]
    struct TestFrame {
        number: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        hash: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        action: Option<Action>,
        /// Expected [blargg status code](blargg_status) at `$6000`.
        ///
        /// `number` is an upper bound rather than a target for these: the ROM announces when it is
        /// done, so the harness stops as soon as it does.
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<u8>,
        /// Expected number of [report tones](ToneCounter) played by `number`. `1` means passed.
        #[serde(skip_serializing_if = "Option::is_none")]
        tones: Option<u32>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[must_use]
    struct RomTest {
        name: String,
        /// The console it runs on ([`Timing::name`]), when its pictures are that one's; else the process's.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timing: Option<String>,
        frames: Vec<TestFrame>,
    }

    /// The `$DE $B0 $61` marker a blargg test writes to `$6001..=$6003` to say the region is valid.
    const BLARGG_MARKER: [u8; 3] = [0xDE, 0xB0, 0x61];
    /// `$6000` while the test is still running.
    const BLARGG_RUNNING: u8 = 0x80;
    /// `$6000` when the test wants the reset button pressed, delayed by at least 100ms.
    const BLARGG_NEEDS_RESET: u8 = 0x81;

    /// Reads a blargg test's result code from `$6000`, or [`None`] until it publishes
    /// [`BLARGG_MARKER`].
    ///
    /// `$00..=$7F` is a finished run and `0` means passed; see [`BLARGG_RUNNING`] and
    /// [`BLARGG_NEEDS_RESET`] for the two in-progress codes. The marker matters because PRG-RAM
    /// powers on as zeros, which would otherwise read as "finished, passed" before the ROM has run
    /// a single instruction.
    ///
    /// Read through [`Bus::peek`](crate::bus::Bus::peek) rather than off `Src::PrgRam` directly so
    /// it honours whatever the board actually has mapped at `$6000`, and note that
    /// [`ControlDeck::wram`] is `$0000..=$07FF` and does not reach it.
    fn blargg_status(deck: &ControlDeck) -> Option<u8> {
        let bus = deck.bus();
        let marker = [bus.peek(0x6001), bus.peek(0x6002), bus.peek(0x6003)];
        (marker == BLARGG_MARKER).then(|| bus.peek(0x6000))
    }

    /// Reads the NUL-terminated human-readable result a blargg test writes at `$6004`.
    fn blargg_text(deck: &ControlDeck) -> String {
        let bus = deck.bus();
        (0x6004..0x8000)
            .map(|addr| bus.peek(addr))
            .take_while(|&byte| byte != 0)
            .map(char::from)
            .collect()
    }

    /// Counts the result tones a blargg test plays on pulse 1.
    ///
    /// Tests with no PPU output - the `dmc_tests` set renders nothing and ends in a `jmp *` -
    /// report only audibly: the result code in binary, one tone per bit, high for 1 and low for 0,
    /// leading zeroes skipped, and always a leading zero tone. So a pass (code 0) is exactly one
    /// tone and any failure is two or more, which means counting bursts is enough to tell them
    /// apart without knowing which pitch is which.
    #[derive(Default, Debug)]
    struct ToneCounter {
        count: u32,
        playing: bool,
    }

    impl ToneCounter {
        /// Samples pulse 1's length counter once per frame. A report tone runs it down from 253,
        /// i.e. roughly two seconds, so per-frame resolution is far finer than it needs to be.
        fn observe(&mut self, deck: &ControlDeck) {
            let playing = deck.bus().apu.pulse1.counter > 0;
            self.count += u32::from(playing && !self.playing);
            self.playing = playing;
        }
    }

    /// Serializes `UPDATE_SNAPSHOT` writes to one `tests.json` across processes.
    ///
    /// `tests.json` is per *directory* and holds every ROM in the group, and nextest runs each
    /// test in its own process, so two tests in one directory that both need re-snapshotting will
    /// read, mutate and write the same file concurrently. Last writer wins, and the losers still
    /// report `PASS` - they did record their update, seconds before it was overwritten. Updating
    /// four `apu` tests in parallel wrote exactly one of them, silently.
    ///
    /// A lock file rather than `File::lock`, which is stable only from 1.89 against an MSRV of
    /// 1.88, and rather than a mutex, which would not span processes. `create_new` is atomic on
    /// every platform this builds for.
    struct SnapshotLock(PathBuf);

    impl SnapshotLock {
        fn acquire(test_file: &Path) -> anyhow::Result<Self> {
            let path = test_file.with_extension("json.lock");
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                match fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                {
                    Ok(_) => return Ok(Self(path)),
                    Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                        anyhow::ensure!(
                            Instant::now() < deadline,
                            "timed out waiting for {path:?}. If no test run is in progress, a \
                             previous one was killed before it could clean up - delete the file."
                        );
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(err) => {
                        return Err(err).with_context(|| format!("failed to lock {path:?}"));
                    }
                }
            }
        }
    }

    impl Drop for SnapshotLock {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn get_rom_tests(directory: &str) -> anyhow::Result<(PathBuf, Vec<RomTest>)> {
        let file = PathBuf::from(directory)
            .join("tests")
            .with_extension("json");
        let mut content = String::with_capacity(1024);
        File::open(&file)
            .and_then(|mut file| file.read_to_string(&mut content))
            .with_context(|| format!("failed to read rom test data: {file:?}"))?;
        let tests = serde_json::from_str(&content)
            .with_context(|| format!("valid rom test data: {file:?}"))?;
        Ok((file, tests))
    }

    fn load_control_deck<P: AsRef<Path>>(path: P, timing: Option<&str>) -> ControlDeck {
        let path = path.as_ref();
        let mut rom = BufReader::new(File::open(path).expect("failed to open path"));
        let mut deck = ControlDeck::with_config(Config {
            filter: VideoFilter::Pixellate,
            ..Default::default()
        });
        if let Some(name) = timing {
            deck.set_timing(Timing::from_name(name).expect("a timing's name"));
        }
        deck.load_rom(path.to_string_lossy(), &mut rom)
            .expect("failed to load rom");
        deck
    }

    fn on_frame_action(test_frame: &TestFrame, deck: &mut ControlDeck) {
        if let Some(action) = test_frame.action {
            match action {
                Action::Reset(kind) => deck.reset(kind),
                Action::SetVideoFilter(filter) => deck.set_filter(filter),
                Action::Joypad((player, button)) => deck.joypad_mut(player).press(button),
            }
        }
    }

    /// Asserts the [blargg status code](blargg_status) and [tone count](ToneCounter) a frame
    /// expects, if it expects either.
    ///
    /// Unlike a hash these are hand-written and mechanically meaningful, so they are never
    /// rewritten by `UPDATE_SNAPSHOT=1` - a wrong result here is a bug to fix, not a snapshot to
    /// bless.
    fn on_report(test: &str, test_frame: &TestFrame, deck: &ControlDeck, tones: &ToneCounter) {
        if let Some(expected) = test_frame.status {
            let frames = test_frame.number;
            match blargg_status(deck) {
                None => panic!(
                    "{test}: no $DE $B0 $61 marker at $6001-$6003 within {frames} frames - this \
                     ROM does not use the $6000 status protocol"
                ),
                Some(BLARGG_RUNNING) => panic!(
                    "{test}: still running after {frames} frames. Text so far: {:?}",
                    blargg_text(deck)
                ),
                Some(BLARGG_NEEDS_RESET) => panic!(
                    "{test}: asked for a delayed reset after {frames} frames. The harness does not \
                     press reset on its own - add an `Action::Reset` frame to tests.json"
                ),
                Some(actual) => assert!(
                    actual == expected,
                    "{test}: status $6000 = {actual} (expected {expected}). Text: {:?}",
                    blargg_text(deck)
                ),
            }
        }
        if let Some(expected) = test_frame.tones {
            assert!(
                tones.count == expected,
                "{test}: played {} report tone(s) by frame {} (expected {expected}). One tone is \
                 result code 0, i.e. passed; more than one encodes the failing code in binary",
                tones.count,
                test_frame.number,
            );
        }
    }

    fn on_snapshot(
        test: &str,
        test_frame: &TestFrame,
        deck: &mut ControlDeck,
        count: usize,
    ) -> anyhow::Result<Option<(u64, u64, u32, PathBuf)>> {
        match test_frame.hash {
            Some(expected) => {
                let mut hasher = DefaultHasher::new();
                deck.frame_buffer().hash(&mut hasher);
                let actual = hasher.finish();
                let update = env::var("UPDATE_SNAPSHOT").is_ok();
                let mut filename = test.to_owned();
                if let Some(ref name) = test_frame.name {
                    let _ = write!(filename, "_{name}");
                } else if count > 0 {
                    let _ = write!(filename, "_{}", count + 1);
                }
                let filename = PathBuf::from(filename).with_extension("png");
                let screenshot = result_dir(if update || expected == actual { "pass" } else { "fail" }).join(&filename);
                if expected == actual {
                    // A passing frame clears its stale failure screenshot.
                    let _ = fs::remove_file(result_dir("fail").join(&filename));
                }
                if update || expected != actual {
                    ImageBuffer::<Rgba<u8>, &[u8]>::from_raw(
                        u32::from(size::WIDTH),
                        u32::from(size::HEIGHT),
                        deck.frame_buffer(),
                    )
                    .expect("valid frame")
                    .save(&screenshot)
                    .with_context(|| format!("failed to save screenshot: {screenshot:?}"))?;
                }

                Ok(Some((expected, actual, test_frame.number, screenshot)))
            }
            None => Ok(None),
        }
    }

    pub(crate) fn test_rom(directory: &str, test_name: &str) -> anyhow::Result<()> {
        let base_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let (test_file, mut tests) = get_rom_tests(directory)?;
        let mut test = tests.iter_mut().find(|test| test.name.eq(test_name));
        assert!(test.is_some(), "No test found matching {test_name:?}");
        let test = test.as_mut().expect("definitely has a test");

        let rom = base_dir
            .join(directory)
            .join(PathBuf::from(&test.name))
            .with_extension("nes");
        assert!(rom.exists(), "No test rom found for {rom:?}");

        let mut deck = load_control_deck(&rom, test.timing.as_deref());
        let mut results = Vec::new();
        let mut tones = ToneCounter::default();
        assert!(!test.frames.is_empty(), "No test frames found for {rom:?}");
        for test_frame in test.frames.iter() {
            while deck.frame_number() < test_frame.number {
                deck.clock_frame().expect("valid frame clock");
                tones.observe(&deck);
                deck.joypad_mut(Player::One).reset(ResetKind::Soft);
                deck.joypad_mut(Player::Two).reset(ResetKind::Soft);

                // A `status` frame's `number` is a budget, not a target - the ROM says when it is
                // finished, so stop there instead of clocking out the rest. Only for `status`
                // frames: a hash frame has to land on exactly the frame it was snapshotted at.
                if test_frame.status.is_some()
                    && blargg_status(&deck).is_some_and(|code| code < BLARGG_RUNNING)
                {
                    break;
                }
            }

            on_frame_action(test_frame, &mut deck);
            on_report(&test.name, test_frame, &deck, &tones);
            if let Ok(Some(result)) = on_snapshot(&test.name, test_frame, &mut deck, results.len())
            {
                results.push(result);
            }
        }
        let mut update_required = false;
        for (mut expected, actual, frame_number, screenshot) in results {
            if env::var("UPDATE_SNAPSHOT").is_ok() && expected != actual {
                expected = actual;
                update_required = true;
                if let Some(frame) = &mut test
                    .frames
                    .iter_mut()
                    .find(|frame| frame.number == frame_number)
                {
                    frame.hash = Some(actual);
                }
            }
            assert!(
                expected == actual,
                "mismatched snapshot for {rom:?} -> {screenshot:?} (expected: {expected}, actual: {actual})",
            );
        }
        if update_required {
            // Write back only *this* ROM's entry, merged into whatever is on disk now. `tests` was
            // read when this test started, so it is stale by however long the run took: another
            // test in this directory may have recorded its own snapshot in the meantime, and this
            // file holds the whole group. See [`SnapshotLock`] for why the merge is also locked.
            let updated = test.clone();
            let _lock = SnapshotLock::acquire(&test_file)?;
            let (_, mut latest) = get_rom_tests(directory)?;
            match latest.iter_mut().find(|other| other.name == updated.name) {
                Some(entry) => *entry = updated,
                None => latest.push(updated),
            }
            let json =
                serde_json::to_string_pretty(&latest).context("failed to serialize rom data")?;
            fs::write(&test_file, json)
                .with_context(|| format!("failed to update snapshot: {test_file:?}"))?;
        }

        Ok(())
    }

    test_roms!(
        cpu,
        "test_roms/cpu",
        branch_backward, // Tests branches jumping backward
        branch_basics,   // Tests branch instructions, including edge cases
        branch_forward,  // Tests branches jumping forward
        nestest,         // Tests all CPU instructions, including illegal opcodes
        // Verifies ram and registers are set/cleared correctly after reset
        ram_after_reset,
        regs_after_reset,
        dummy_writes_oam,
        dummy_writes_ppumem,
        // Verifies cpu can execute code from any memory location, incl. I/O
        exec_space_apu,
        exec_space_ppuio,
        flag_concurrency,
        // Tests CPU several instruction combinations
        instr_abs,
        instr_abs_xy,
        instr_basics,
        instr_branches,
        instr_brk,
        instr_imm,
        instr_imp,
        instr_ind_x,
        instr_ind_y,
        instr_jmp_jsr,
        instr_misc,
        instr_rti,
        instr_rts,
        instr_special,
        instr_stack,
        instr_timing,
        instr_zp,
        instr_zp_xy,
        // Tests IRQ/NMI timings
        int_branch_delays_irq,
        int_cli_latency,
        int_irq_and_dma,
        int_nmi_and_brk,
        int_nmi_and_irq,
        overclock,
        // Tests cycle stealing behavior of DMC DMA while running sprite DMAs
        sprdma_and_dmc_dma,
        sprdma_and_dmc_dma_512,
        timing_test, // Tests CPU timing
    );
    test_roms!(
        ppu,
        "test_roms/ppu",
        color,        // TODO: Test all color combinations
        ntsc_torture, // Tests PPU NTSC signal artifacts
        oam_read,     // Tests OAM reading ($2004)
        oam_stress,   // Stresses OAM ($2003) reads and writes ($2004)
        open_bus,     // Tests PPU open bus behavior
        palette,      // Tests simple scanline palette changes
        palette_ram,  // Tests palette RAM access
        scanline, // Tests scanline rendering
        spr_hit_alignment, // Tests sprite hit alignment
        spr_hit_basics, // Tests sprite hit basics
        spr_hit_corners, // Tests sprite hit corners
        spr_hit_double_height, // Tests sprite hit in x16 height mode
        spr_hit_edge_timing, // Tests sprite hit edge timing
        spr_hit_flip, // Tests sprite hit with sprite flip
        spr_hit_left_clip, // Tests sprite hit with left edge clipped
        spr_hit_right_edge, // Tests sprite hit right edge
        spr_hit_screen_bottom, // Tests sprite hit bottom
        spr_hit_timing_basics, // Tests sprite hit timing
        spr_hit_timing_order, // Tests sprite hit order
        spr_overflow_basics, // Tests sprite overflow basics
        spr_overflow_details, // Tests more thorough sprite overflow
        spr_overflow_emulator,
        spr_overflow_obscure, // Tests obscure sprite overflow cases
        spr_overflow_timing, // Tests sprite overflow timing
        sprite_ram,           // Tests sprite ram
        tv,                   // Tests NTSC color and NTSC/PAL aspect ratio
        vbl_nmi_basics,       // Tests vblank NMI basics
        vbl_nmi_clear_timing, // Tests vblank NMI clear timing
        vbl_nmi_control,      // Tests vblank NMI control
        vbl_nmi_disable, // Tests vblank NMI disable
        vbl_nmi_even_odd_frames, // Tests vblank NMI on even/odd frames
        // Passes: the ROM reports code 0 and prints "10-even_odd_timing / Passed". Asserted on
        // that $6000 status code rather than a frame hash, so a regression says which sub-test
        // failed instead of only that some pixel moved.
        vbl_nmi_even_odd_timing, // Tests vblank NMI even/odd frame timing
        vbl_nmi_frame_basics,    // Tests vblank NMI frame basics
        vbl_nmi_off_timing, // Tests vblank NMI off timing
        vbl_nmi_on_timing, // Tests vblank NMI on timing
        vbl_nmi_set_time, // Tests vblank NMI set timing
        vbl_nmi_suppression, // Tests vblank NMI suppression
        vbl_nmi_timing, // Tests vblank NMI timing
        vbl_timing, // Tests vblank timing
        vram_access, // Tests video RAM access
    );
    test_roms!(
        apu,
        "test_roms/apu",
        // DMC DMA during $2007 read causes 2-3 extra $2007
        // reads before real read.
        //
        // Number of extra reads depends in CPU-PPU
        // synchronization at reset.
        dmc_dma_2007_read,
        // DMC DMA during $2007 write has no effect.
        // Output:
        // 22 11 22 AA 44 55 66 77
        // 22 11 22 AA 44 55 66 77
        // 22 11 22 AA 44 55 66 77
        // 22 11 22 AA 44 55 66 77
        // 22 11 22 AA 44 55 66 77
        dmc_dma_2007_write,
        //  DMC DMA during $4016 read causes extra $4016
        // read.
        // Output:
        // 08 08 07 08 08
        dmc_dma_4016_read,
        // Double read of $2007 sometimes ignores extra
        //  read, and puts odd things into buffer.
        //
        // Output (depends on CPU-PPU synchronization):
        // 22 33 44 55 66
        // 22 44 55 66 77 or
        // 22 33 44 55 66 or
        // 02 44 55 66 77 or
        // 32 44 55 66 77 or
        // 85CFD627 or F018C287 or 440EF923 or E52F41A5
        dmc_dma_double_2007_read,
        // Read of $2007 just before write behaves normally.
        //
        // Output:
        // 33 11 22 33 09 55 66 77
        // 33 11 22 33 09 55 66 77
        dmc_dma_read_write_2007,
        // This NES program demonstrates abusing the NTSC NES's sampled sound
        // playback hardware as a scanline timer to split the screen twice
        // without needing to use a mapper-generated IRQ.
        dpcmletterbox,
        // Blargg's APU tests
        //
        // Misc
        // ----
        // - The frame IRQ flag is cleared only when $4015 is read or $4017 is
        // written with bit 6 set ($40 or $c0).

        // - The IRQ handler is invoked at minimum 29833 clocks after writing $00
        // to $4017 (assuming the frame IRQ flag isn't already set, and nothing
        // else generates an IRQ during that time).

        // - After reset or power-up, APU acts as if $4017 were written with $00
        // from 9 to 12 clocks before first instruction begins. It is as if this
        // occurs (this generates a 10 clock delay):

        //       lda   #$00
        //       sta   $4017       ; 1
        //       lda   <0          ; 9 delay
        //       nop
        //       nop
        //       nop
        // reset:
        //       ...

        // - As shown, the frame irq flag is set three times in a row. Thus when
        // polling it, always read $4015 an extra time after the flag is found to
        // be set, to be sure it's clear afterwards,

        // wait: bit   $4015       ; V flag reflects frame IRQ flag
        //       bvc   wait
        //       bit   $4015       ; be sure irq flag is clear

        // or better yet, clear it before polling it:

        //       bit   $4015       ; clear flag first
        // wait: bit   $4015       ; V flag reflects frame IRQ flag
        //       bvc   wait
        //
        // See:
        // <https://github.com/christopherpow/nes-test-roms/tree/master/blargg_apu_2005.07.30>
        //
        // Tests basic length counter operation
        // 1) Passed tests
        // 2) Problem with length counter load or $4015
        // 3) Problem with length table, timing, or $4015
        // 4) Writing $80 to $4017 should clock length immediately
        // 5) Writing $00 to $4017 shouldn't clock length immediately
        // 6) Clearing enable bit in $4015 should clear length counter
        // 7) When disabled via $4015, length shouldn't allow reloading
        // 8) Halt bit should suspend length clocking
        len_ctr,
        // Tests all length table entries.
        // 1) Passed
        // 2) Failed. Prints four bytes $II $ee $cc $02 that indicate the length
        // load value written (ll), the value that the emulator uses ($ee), and the
        // correct value ($cc).
        len_table,
        // Tests basic operation of frame irq flag.
        // 1) Tests passed
        // 2) Flag shouldn't be set in $4017 mode $40
        // 3) Flag shouldn't be set in $4017 mode $80
        // 4) Flag should be set in $4017 mode $00
        // 5) Reading flag clears it
        // 6) Writing $00 or $80 to $4017 doesn't affect flag
        // 7) Writing $40 or $c0 to $4017 clears flag
        irq_flag,
        // Clock Jitter
        // ------------
        // Changes to the mode by writing to $4017 only occur on *even* internal
        // APU clocks; if written on an odd clock, the first step of the mode is
        // delayed by one clock. At power-up and reset, the APU is randomly in an
        // odd or even cycle with respect to the first clock of the first
        // instruction executed by the CPU.

        // ; assume even APU and CPU clocks occur together
        // lda   #$00
        // sta   $4017       ; mode begins in one clock
        // sta   <0          ; delay 3 clocks
        // sta   $4017       ; mode begins immediately
        //
        // Tests for APU clock jitter. Also tests basic timing of frame irq flag
        // since it's needed to determine jitter.
        // 1) Passed tests
        // 2) Frame irq is set too soon
        // 3) Frame irq is set too late
        // 4) Even jitter not handled properly
        // 5) Odd jitter not handled properly
        clock_jitter,
        // Mode 0 Timing
        // -------------
        // -5    lda   #$00
        // -3    sta   $4017
        // 0     (write occurs here)
        // 1
        // 2
        // 3
        // ...
        //       Step 1
        // 7459  Clock linear
        // ...
        //       Step 2
        // 14915 Clock linear & length
        // ...
        //       Step 3
        // 22373 Clock linear
        // ...
        //       Step 4
        // 29830 Set frame irq
        // 29831 Clock linear & length and set frame irq
        // 29832 Set frame irq
        // ...
        //       Step 1
        // 37289 Clock linear
        // ...
        // etc.
        //
        // Return current jitter in A. Takes an even number of clocks. Tests length
        // counter timing in mode 0.
        // 1) Passed tests
        // 2) First length is clocked too soon
        // 3) First length is clocked too late
        // 4) Second length is clocked too soon
        // 5) Second length is clocked too late
        // 6) Third length is clocked too soon
        // 7) Third length is clocked too late
        len_timing_mode0,
        // Mode 1 Timing
        // -------------
        // -5    lda   #$80
        // -3    sta   $4017
        // 0     (write occurs here)
        //       Step 0
        // 1     Clock linear & length
        // 2
        // ...
        //       Step 1
        // 7459  Clock linear
        // ...
        //       Step 2
        // 14915 Clock linear & length
        // ...
        //       Step 3
        // 22373 Clock linear
        // ...
        //       Step 4
        // 29829 (do nothing)
        // ...
        //       Step 0
        // 37283 Clock linear & length
        // ...
        // etc.
        //
        // Tests length counter timing in mode 1.
        // 1) Passed tests
        // 2) First length is clocked too soon
        // 3) First length is clocked too late
        // 4) Second length is clocked too soon
        // 5) Second length is clocked too late
        // 6) Third length is clocked too soon
        // 7) Third length is clocked too late
        len_timing_mode1,
        // Frame interrupt flag is set three times in a row 29831 clocks after
        // writing $4017 with $00.
        // 1) Success
        // 2) Flag first set too soon
        // 3) Flag first set too late
        // 4) Flag last set too soon
        // 5) Flag last set too late
        irq_flag_timing,
        // IRQ handler is invoked at minimum 29833 clocks after writing $00 to
        // $4017.
        // 1) Passed tests
        // 2) Too soon
        // 3) Too late
        // 4) Never occurred
        irq_timing,
        // After reset or power-up, APU acts as if $4017 were written with $00 from
        // 9 to 12 clocks before first instruction begins.
        // 1) Success
        // 2) $4015 didn't read back as $00 at power-up
        // 3) Fourth step occurs too soon
        // 4) Fourth step occurs too late
        reset_timing,
        // Changes to length counter halt occur after clocking length, not before.
        // 1) Passed tests
        // 2) Length shouldn't be clocked when halted at 14914
        // 3) Length should be clocked when halted at 14915
        // 4) Length should be clocked when unhalted at 14914
        // 5) Length shouldn't be clocked when unhalted at 14915
        len_halt_timing,
        // Write to length counter reload should be ignored when made during length
        // counter clocking and the length counter is not zero.
        // 1) Passed tests
        // 2) Reload just before length clock should work normally
        // 3) Reload just after length clock should work normally
        // 4) Reload during length clock when ctr = 0 should work normally
        // 5) Reload during length clock when ctr > 0 should be ignored
        len_reload_timing,
        // Verifies timing of length counter clocks in both modes
        // 2) First length of mode 0 is too soon
        // 3) First length of mode 0 is too late
        // 4) Second length of mode 0 is too soon
        // 5) Second length of mode 0 is too late
        // 6) Third length of mode 0 is too soon
        // 7) Third length of mode 0 is too late
        // 8) First length of mode 1 is too soon
        // 9) First length of mode 1 is too late
        // 10) Second length of mode 1 is too soon
        // 11) Second length of mode 1 is too late
        // 12) Third length of mode 1 is too soon
        // 13) Third length of mode 1 is too late
        len_timing,
        // Verifies basic DMC operation
        // 2) DMC isn't working well enough to test further
        // 3) Starting DMC should reload length from $4013
        // 4) Writing $10 to $4015 should restart DMC if previous sample finished
        // 5) Writing $10 to $4015 should not affect DMC if previous sample is
        // still playing
        // 6) Writing $00 to $4015 should stop current sample
        // 7) Changing $4013 shouldn't affect current sample length
        // 8) Shouldn't set DMC IRQ flag when flag is disabled
        // 9) Should set IRQ flag when enabled and sample ends
        // 10) Reading IRQ flag shouldn't clear it
        // 11) Writing to $4015 should clear IRQ flag
        // 12) Disabling IRQ flag should clear it
        // 13) Looped sample shouldn't end until $00 is written to $4015
        // 14) Looped sample shouldn't ever set IRQ flag
        // 15) Clearing loop flag and then setting again shouldn't stop loop
        // 16) Clearing loop flag should end sample once it reaches end
        // 17) Looped sample should reload length from $4013 each time it reaches
        // end
        // 18) $4013=0 should give 1-byte sample
        // 19) There should be a one-byte buffer that's filled immediately if empty
        dmc_basics,
        // Verifies the DMC's 16 rates
        dmc_rates,
        // Reset
        // See: <https://github.com/christopherpow/nes-test-roms/tree/master/apu_reset>
        //
        // At power and reset, $4015 is cleared.
        // 2) At power, $4015 should be cleared
        // 3) At reset, $4015 should be cleared
        reset_4015_cleared,
        // At power, it is as if $00 were written to $4017,
        // then a 9-12 clock delay, then execution from address
        // in reset vector.

        // At reset, same as above, except last value written
        // to $4017 is written again, rather than $00.

        // The delay from when $00 was written to $4017 is
        // printed. Delay after NES being powered off for a
        // minute is usually 9.

        // 2) Frame IRQ flag should be set later after power/reset
        // 3) Frame IRQ flag should be set sooner after power/reset
        reset_4017_timing,
        // At power, $4017 = $00.
        // At reset, $4017 mode is unchanged, but IRQ inhibit
        // flag is sometimes cleared.

        // 2) At power, $4017 should be written with $00
        // 3) At reset, $4017 should should be rewritten with last value written
        reset_4017_written,
        // At power and reset, IRQ flag is clear.

        // 2) At power, flag should be clear
        // 3) At reset, flag should be clear
        reset_irq_flag_cleared,
        // At power and reset, length counters are enabled.

        // 2) At power, length counters should be enabled
        // 3) At reset, length counters should be enabled, triangle unaffected
        reset_len_ctrs_enabled,
        // At power and reset, $4017, $4015, and length counters work
        // immediately.

        // 2) At power, writes should work immediately
        // 3) At reset, writes should work immediately
        reset_works_immediately,
        // 11 tests that verify a number of behaviors with the APU (including the frame counter)
        //
        // See: <https://forums.nesdev.org/viewtopic.php?f=3&t=11174>
        test_1,
        test_2,
        test_3,
        test_4,
        test_5,
        test_6,
        test_7,
        test_8,
        test_9,
        test_10,
        // The `dmc_tests` set (buffer_retained/latency/status/status_irq) renders nothing, leaves
        // nothing at $6000 and nothing in RAM - it ends in a `jmp *` with the result encoded in
        // the tones it played, so these assert a tone count rather than a hash.
        dmc_buffer_retained,
        dmc_latency,
        dmc_status,
        dmc_status_irq,
        // The tone/pitch/envelope ROMs (`apu_env`, `dmc_pitch`, `lin_ctr`, `noise_pitch`,
        // `square_pitch`, `sweep_cutoff`, `sweep_sub`, `triangle_pitch`) went with audio synthesis
        // in ladder stage Z4: they could only be judged by the sound.
        // Mixer
        // The test status is written to $6000. $80 means the test is running, $81
        // means the test needs the reset button pressed, but delayed by at least
        // 100 msec from now. $00-$7F means the test has completed and given that
        // result code.

        // To allow an emulator to know when one of these tests is running and the
        // data at $6000+ is valid, as opposed to some other NES program, $DE $B0
        // $G1 is written to $6001-$6003.
        //
        // A byte is reported as a series of tones. The code is in binary, with a
        // low tone for 0 and a high tone for 1, and with leading zeroes skipped.
        // The first tone is always a zero. A final code of 0 means passed, 1 means
        // failure, and 2 or higher indicates a specific reason. See the source
        // code of the test for more information about the meaning of a test code.
        // They are found after the set_test macro. For example, the cause of test
        // code 3 would be found in a line containing set_test 3. Examples:

        //  Tones         Binary  Decimal  Meaning
        //  - - - - - - - - - - - - - - - - - - - -
        //  low              0      0      passed
        //  low high        01      1      failed
        //  low high low   010      2      error 2
        //
        // See <https://github.com/christopherpow/nes-test-roms/tree/master/apu_mixer>
        dmc,
        noise,
        square,
        triangle,
    );

    /// `AccuracyCoin`'s tests of the DMC, its DMA and the pads, on both timings: the byte each leaves on page 4. The
    /// low two bits are 1 for a pass and 2 for a failure; the rest is the behaviour it found (there are several
    /// right ones, by the chip's revision) or the number of the check that failed.
    ///
    /// The program was made for an RP2A03G and an RP2C02G. Its README names the checks. `DMA + $2002 Read` is left
    /// out: it lines itself up by the frame IRQ flag that a `$4015` read clears an APU cycle later on the chip and at
    /// once here, so whether it passes depends on the cycle it starts on.
    ///
    /// See: <https://github.com/100thCoin/AccuracyCoin> (commit `df7b38b3`; MIT, `AccuracyCoin-LICENSE.txt`)
    #[test]
    fn accuracy_coin() {
        const fn failed(check: u8) -> u8 {
            check << 2 | 2
        }
        // (test, where its result is, V1, V2)
        const RESULTS: [(&str, u16, u8, u8); 15] = [
            ("DMA + Open Bus", 0x046C, 1, 1),
            ("DMA + $2007 Read", 0x044C, 1, 1),
            ("DMA + $2007 Write", 0x044F, 1, 1),
            ("DMA + $4015 Read", 0x045D, 1, 1),
            ("DMA + $4016 Read", 0x045E, 5, 5),
            // The byte a pad and the sample leave on the bus together.
            ("DMC DMA Bus Conflicts", 0x046B, failed(2), 1),
            ("DMC DMA + OAM DMA", 0x0477, 1, 1),
            ("Explicit DMA Abort", 0x0479, failed(2), 1),
            // Samples of one byte. Zelda's shortest is 161.
            ("Implicit DMA Abort", 0x0478, failed(2), failed(2)),
            ("Delta Modulation Channel", 0x046A, failed(21), 1),
            ("Controller Clocking", 0x047A, failed(7), 5),
            ("DMA Landing on Write", 0x0496, 5, 5),
            // A `$4010` write on the cycle the timer reloads: the chip takes the new period. Zelda can meet it, and V2
            // keeps the old one as Mesen does, so that a run plays there as here.
            ("DMC Reload Timing", 0x0497, failed(1), if crate::apu::dmc::Dmc::RELOAD_TAKES_NEW_RATE { 1 } else { failed(1) }),
            // A `$4015` read clears the frame IRQ flag an APU cycle later on the chip. Zelda never reads `$4015`.
            ("Frame Counter IRQ", 0x0467, failed(7), failed(7)),
            ("DMC Playback Rate", 0x0498, 1, 1),
        ];
        /// `RunningAllTests`, and how many have run once it falls.
        const RUNNING: u16 = 0x0035;
        const RUN: u16 = 0x0037;

        let rom = Path::new(env!("CARGO_MANIFEST_DIR")).join("test_roms/apu/AccuracyCoin.nes");
        let rom = fs::read(rom).unwrap();
        for timing in [Timing::V1, Timing::V2] {
            let mut bus = Bus::default();
            bus.timing = timing;
            bus.load_cart(Cart::from_rom("AccuracyCoin", &mut &rom[..]).unwrap());
            bus.reset(ResetKind::Hard);
            // Start, in the menu with the cursor at the top, runs every test.
            for frame in 0..4_600 {
                bus.input.joypads[0].buttons = if (120..123).contains(&frame) { JoypadBtn::Start.bit() } else { 0 };
                bus.clock_frame();
            }
            assert_eq!((bus.peek(RUNNING), bus.peek(RUN)), (0, 147), "{timing:?}: every test ran");
            for (test, at, v1, v2) in RESULTS {
                let want = if timing == Timing::V1 { v1 } else { v2 };
                let got = bus.peek(at);
                assert_eq!(got, want, "{timing:?}, {test}: ${got:02X}, not ${want:02X}");
            }
        }
    }
}

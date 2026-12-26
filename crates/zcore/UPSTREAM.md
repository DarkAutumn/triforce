# zcore upstream

zcore is TetaNES's `tetanes-core` (MIT OR Apache-2.0, <https://github.com/lukexor/tetanes>; licence
files alongside) cut down to what *The Legend of Zelda* needs, one verified subtraction at a time.

## Base

- `../tetanes` commit `a0a6b17f` ("Merge pull request #480 ... release-plz-2026-09-07"), `tetanes-core/`.
- Imported (Z0) from branch `bugs` at `98542624`, which adds on top of the base:

| Commit | Kind | Summary |
|---|---|---|
| `955220a1` | fceumm-compat | `Config::fceumm_compat` with quirks FQ-01..FQ-11 |
| `0eab30a5` | fceumm-compat | FQ-04/FQ-05 NMI serviced after the instruction; tests for FQ-01..FQ-11 |
| `e820ad48` | fceumm-compat | FQ-12 FCEUmm DMC fetch timing; FQ-10 OAM DMA inside `STA $4014` |
| `c719d7b8` | fix | No sprites from line 239's evaluation on line 0 |
| `81b32c70` | fix | Draw sprite pixels at x = 255 |
| `98542624` | fceumm-compat | FQ-03 covers the end-of-VBlank clear of sprite 0 hit and overflow |

The two `fix:` commits are hardware fixes suitable for upstream TetaNES; the `fceumm-compat` commits are
off by default there. Every quirk was removed again in plan step 18a (below); their history is in
`docs/decisions.md` ("FCEUmm quirks: history").

## Kept in step with TetaNES

The owner, Dec 25: "I'd like matching code in tetanes and this project, more or less. Ours is trimmed down, and even
if it doesn't matter to zelda it would be good to just not have too much code drift between parts that are still
overlapping."

**The rule: a correctness fix in a shared part goes to both,** each with its test: here, and to the fork's branch
`bugs` (`../tetanes`, `tetanes-core/`). Compare a part with `git diff --no-index`.

The shared parts, meant to behave the same dot by dot and cycle by cycle with TetaNES's `fceumm_compat` off: the CPU
and its interrupts (`cpu.rs`, `cpu/instr.rs`), OAM and DMC DMA, the PPU's registers, scroll, I/O latch, background and
sprites (`ppu.rs`, `ppu/`), the CPU's address decode and open bus (`bus.rs`), the APU's frame counter, length
counters and DMC reader (`apu.rs`, `apu/`), MMC1B/C (`mapper/mmc1.rs`, `mapper/m001_sxrom.rs`) and the standard
controllers (`input.rs`).

Brought in step on Dec 25:

| Difference | Fixed in |
|---|---|
| `v` wraps in 15 bits | both |
| The I/O latch (`aae5fa9f`, `fa207a55`) and the palette peek at `$2007` (`6a71b4a9`) | TetaNES, from here |
| Reads of `$4016` or `$4017` in consecutive cycles shift an NES-001's pads once | TetaNES (`6c7b5d06`), then here at both timings: Zelda has no such read of its own |

### The two timings beside TetaNES

`Timing::V1` is the console imported from TetaNES: its power-on phase and its DMC rules, plus one fault of our own.
`Timing::V2` is made so that a run plays on MesenCE 2.2.1 as it does here (`src/timing.rs`; docs/architecture.md, "The
console's timing"). A fix for V2 can't go into V1: recorded runs play in V1 and have to stay as they are. TetaNES
holds no runs of ours, so a fix there needs no switch.

| Rule | V1 | V2 | TetaNES `bugs` | For TetaNES |
|---|---|---|---|---|
| A sample byte that comes after an output cycle ended waits for the end of the next | no | yes | yes | Has it, with a test since `5de0236e`. It runs the DMC every cycle while bytes remain. V1's fault is ours: since `4b3a71b4` the timer stands behind while the buffer is empty. |
| An enable's countdown goes on through the last cycle of the APU's block (10,000 cycles) | no | yes | no | To port: the block is the emulator's, not the chip's. `clock_lazy` syncs on that cycle and skips `Dmc::should_clock`. |
| While the CPU waits on a read of `$4000-$401F`, a fetch also reads the register that the low five bits of its address name | no | yes | no | To port: the chip does it (nesdev "DMA", "Register conflicts"). |
| The bus then keeps the byte a pad and the sample made together, and a pad drives only its low five bits | no | yes | no | To port with the one above (AccuracyCoin, "DMC DMA Bus Conflicts"). `input_read` there gives `\| 0x40`, as V1. |
| A channel switched off stops two or three cycles later, and a fetch caught in between is given up | no | yes | no | To port: a console shows it (Fiskbit's explicit stop test; AccuracyCoin, "Explicit DMA Abort"). |
| An output cycle that ends while a channel starts asks for no byte: the start will | no | yes | no | To port (AccuracyCoin, "Delta Modulation Channel"). |
| The start: the picture five dots further, the first pre-render line whole, the sample timer two cycles sooner | no | yes | no | Not to port: it is Mesen's phase at power on, taken so that our runs play there. |
| The sprite 0 and overflow flags fall on the pre-render line's first dot | no | yes | no | Never: this is Mesen's fault. The chip drops them a dot later, with the vertical blank flag, and so does TetaNES. |

None of the five to port is in TetaNES yet. Each goes there with a test; AccuracyCoin (MIT) covers four of them.

Both timings and TetaNES differ from the chip in these, known and left so here:

| What the chip does | Why it isn't here |
|---|---|
| A `$4010` write on the cycle the sample timer reloads gives that reload the new rate (AccuracyCoin, "DMC Reload Timing") | MesenCE keeps the old rate, and V2 follows it. Zelda does meet it, and most games then part. It is one switch, `Dmc::RELOAD_TAKES_NEW_RATE`, and turning it would be a timing of its own. |
| A `$4015` read clears the frame IRQ flag at the start of the next APU cycle, not at once (AccuracyCoin, "Frame Counter IRQ") | Zelda never reads `$4015`, and it would take a byte of state. |
| Samples of one byte have an extra or a cut-off fetch when they end beside an output cycle (AccuracyCoin, "Implicit DMA Abort") | Zelda's shortest sample is 161 bytes. |

V1's fault was found with both cores side by side on an official game, every instruction compared: equal for 20,025
frames, then a fetch an output cycle too early. With that rule alone they are equal through the whole game, 467,741,542
steps. It breaks one of 2,631 recorded replays (official game 00001409 of 2.0.6.0), so V1 keeps the fault.

Differences meant to stay:

| Difference | Why |
|---|---|
| `fceumm_compat` and its FQ paths | There behind a flag, off by default; removed here (plan step 18a). |
| The frame ends at line 241 dot 1 here, at line 240 dot 0 there | Here the NMI handler runs with its own frame's inputs; every replay and golden counts frames so. TetaNES's test snapshots count them its way. |
| A jam opcode sets `Cpu::corrupted` here | Zelda never runs one, so `ZCore::run_frame` reports it. TetaNES goes on, which a test ROM needs. |
| PAL and Dendy, PPU warm-up, power-on RAM settings, the other boards, sound, Zapper, turbo and four players, cheats, debugger, save files | There only: Zelda needs none (the ladder below). |
| The lazy PPU, spans and skipped lines (`ppu/span.rs`), the APU and interrupt deadlines, DMA in one step, one function per opcode, the flat `Copy` state, Zelda's code as Rust (`units.rs`) | Here only: speed. Each gives what the plain loop gives, and tests compare them. |

## Ladder

Each stage was checked with `tf ladder-diff target/ladder/s1-tetanes --backend zcore` (all 11 digest
domains, cycles included, over the whole corpus, against the goldens of the S1 TetaNES backend; since every
stage had to be identical, that one golden set was the baseline for all of them) plus `cargo test -p zcore`.
The `tetanes` backend and `--backend` are gone; the same self-diff is now zcore's regression suite (README,
"Emulator regression suite").

| Stage | Change |
|---|---|
| Z0 | Verbatim import of `tetanes-core` from `bugs` `98542624`; crate renamed `zcore`; `cdylib` and wasm dependencies dropped. Checked against the `tetanes` backend. |
| Z1 | Removed run-ahead, frame speed and `Clocked`, `clock_seconds`/`clock_scanline`, the deprecated shims and crate-wide `Error`, Game Genie (`genie.rs`), patches (`patch.rs`), the debugger (`debug.rs`, `debug/expr.rs`, breakpoints, PC history, code map, call stack, `Disasm`), `action.rs` (the ROM-test harness keeps its own action enum), save-state files and SRAM files/directories (`fs.rs`, `sys/`, `time.rs`), and the `dirs`, `flate2`, `cfg-if` dependencies (`bincode` is test-only now). The game database went with `fs.rs`, one stage early; Zelda's entry matched its header. The TetaNES README/CHANGELOG and multi-ROM bench were replaced by a zcore README and a Zelda `frames` bench. |
| Z2 | Production boards reduced to `Sxrom`/MMC1 (MMC1B/C only: the MMC1A revision, SOROM/SXROM 32K PRG-RAM, 512K PRG and SUROM submapper paths went, and PRG-RAM is the 8K Zelda maps); `Nrom` is `#[cfg(test)]`. Deleted every other board, mapper revisions, the per-board hooks (`MapperOps`: IRQ, DMA, audio, PPU-bus watching, board-served reads, battery staging, registers), ExRAM and `BatteryExt`, the mapper-number board-name table, the `m004`/`m005` ROM groups and the three CPU/PPU ROMs on other boards (`dummy_reads`, `read_buffer`: CNROM; `_240pee`: UxROM). |
| Z3 | NTSC only (`NesRegion`, PAL/Dendy tables and PAL sprite evaluation gone), two raw-byte controllers (no four-player adapter, Zapper, turbo or D-pad rule), no PPU warm-up, no `RamState` (power-on RAM is `Bus::POWER_ON_RAM` = $FF), and `fceumm_compat` hard-wired: every FQ path is unconditional and the hardware alternatives (7-cycle reset, hardware OAM/DMC DMA, $2002 race, edge-detected NMI, frame increment at line 240) are deleted (restore them from Z2 for plan step 18). Dropped the PAL APU and Zapper ROM groups. 51 test ROMs/unit tests that assert hardware timing are `#[ignore]`d with the FQ IDs they trip; the attribution of the boot-alignment group (FQ-01/06/07) was not bisected. |
| Z4 | No audio: deleted the band-limited synthesiser, filter chain, mixer tables, samples, sample rates, speed/rate control, channel muting and `HeadlessMode::NO_AUDIO`, and with them the pulse/triangle/noise timers, sequencers, envelopes, sweeps, the linear counter and the noise shift register, and the hardware DMC timer/reader/output (FQ-12 already dropped its DMA requests, so it never fetched, counted down or raised its IRQ). Kept: every APU register write's frame-counter catch-up, the four length counters (`$4015` bits 0-3, halt/reload timing), the frame counter and its IRQ, the DMC's `$4015` bit and the "clock every cycle while a sample plays" rule, and `FceuDmc` (FQ-11/FQ-12). The eight ROMs judged by sound (`apu_env`, `dmc_pitch`, `lin_ctr`, `noise_pitch`, `square_pitch`, `sweep_cutoff`, `sweep_sub`, `triangle_pitch`) and the audio-hash/profile harness went; the `dmc_tests` tone counters read pulse 1's length counter as before. The ladder's APU domain writes the DMC IRQ byte as a constant 0. |
| Z5 | Flattened the emulated state into `bus::State: Copy` (22,680 bytes; `MachineState` = `State` + frame count): work RAM, OAM, palette and sprite tables inline, and `Memory` a fixed 19 KiB arena (unmapped zero page, 8K PRG-RAM, 8K CHR, 2K CIRAM) addressed by `u16`-offset page tables, plus `u32` PRG-ROM page offsets. The PRG-ROM image (mirrored to 128 KiB) is an `Arc<PrgRom>` outside the state, held by the running `Bus` (= `State` + ROM + frame buffer + render flag, which derefs to its `State`); `Rom` shares one image with every `ZCore`. The frame buffer moved out of `Ppu` into `Bus` and is lent to the pixel path only when rendering; `skip_rendering`, `Frame`/`Buffer`, ROM CRC/`is_same_cart`/`restore_rom_from`, `StateMismatch`, `Bus::load_state`/`swap_state`, `MemoryLayout`, four-screen mirroring, carts larger than 128K PRG/8K PRG-RAM/8K CHR, and every `#[serde(skip)]` derived field (all state is now serialized, so a decoded state needs no rebuild) are gone. `snapshot`/`restore` are plain copies; `ZCore` runs a `Bus` directly (`ControlDeck` is the test harness's). Test changes: memory/mapper/cart tests rewritten for the fixed layout; `loading_a_state_refreshes_the_frame` became `the_frame_after_a_restore_is_the_restored_consoles` (the frame buffer is no longer state); new `machine_state_is_small_and_copy`, `snapshot_restore_replays_identically`. |
| Z6 | Final API (plan step 11). Dropped `tracing`, `thiserror`, `bincode`, `tracing-subscriber` and the unused `rand`: `RomError`, `StateFormatError`, `cart::Error`, `mapper::Error` and the harness's `control_deck::Error` have hand-written `Display`/`Error`; the PPU's three "unexpected PPU memory access" logs became silent (the PPU bus is 14 bits, so they never fire). The `trace` feature and its `println!` are gone: `ZCore::set_trace(Option<TraceHook>)` installs a per-instruction callback handed a `TraceRow` (PC, opcode, A/X/Y/P/SP, CPU cycle, scanline, dot) before the opcode fetch; unset, it costs one branch per instruction. `ControlDeck` and `video` (RGBA/NTSC filters) are `#[cfg(test)]`, kept only for the test-ROM harness (unused methods, `ParseVideoFilterError`, `apply_filter_into` deleted); the `prelude` is gone and the emulator modules are `#[doc(hidden)]`. `ZCore::cycles()` is a `u64` accumulated per frame (carried in `MachineState`), no longer the CPU's wrapping 32-bit counter. `tf`'s zcore backend drives `ZCore` (internals through the hidden `ZCore::bus()`, traces through `set_trace`), and `tf bench` times render on and off. New tests: render on/off over `chain-milestone1-111` (whole `MachineState` per frame; the corpus has no `transition_under_fire`), `title_idle_3600` frame 600 RGB against the oracle golden's index digest with a non-backdrop pixel in row 0 or 239, trace hook observes without changing state, BLAKE3 pin of the encoded power-on `TFZSTATE` (`state_file::VERSION` stays 1). |

## Performance

After Z6 the core ran ~620/700 frames/s per core (render on/off) against FCEUmm's ~3,070. The changes
below keep the emulation bit-identical: each commit passes `tf ladder-diff target/ladder/s1-tetanes`
(all 11 domains), `tf diff --all` against the oracle goldens, `cargo test -p zcore` and the zelda
`zcore_session` test, and the whole `MachineState` (postcard, BLAKE3 per frame) of every corpus movie
matches the Z6 build `99b97b4`, render on and off. Numbers are `tf bench` best of 3 (render on / off).

| Commit | Change | frames/s |
|---|---|---|
| `24fe4b3` | Lazy PPU: the CPU catches it up only before a `$2000-$3FFF` access, a board register write, a trace row or a frame-boundary/NMI-request dot falling due (`Bus::ppu_sync`, `Ppu::next_event_clock`); FQ-03's `status_at_instr` is taken at an instruction's first catch-up, as of its start. Catch-ups run scanline spans (`ppu/span.rs`): rendering lines a tile at a time with sprite evaluation as its own pass, idle lines in O(1); headless lines skip the BG fetches the last three tiles overwrite. `ppu_clock` stays the general dot for settling `$2001`/`$2006` updates. | 623/705 → 1148/2095 |
| `ea6509f` | APU deadline (`Apu::next_clock`; a playing DMC sample no longer forces per-cycle clocking, which changes nothing without the Z4 sample reader); bit-level `handle_interrupts`; sprite evaluation on locals; whole-tile BG-only pixels; live sprite slots and last garbage fetches only; whole-tile prefetch. | → 1727/3155 |
| `657c009` | One per-cycle deadline for the MMC1 write countdown and the APU (`Bus::tick_deadline`); interrupt polling skipped while every input and flag is low (`Bus::irq_quiet`). | → 1849/3631 |
| `c825138` | Sprite evaluation as (odd, even) pairs, skipping runs of out-of-range sprites; render-on colour table for BG-only tiles. | → 2295/4143 |
| (last) | Out-of-range runs found by a direct scan; the evaluation's "done" tail in closed form. | → 2415/4298 |

Tried and dropped: a 256-arm `match` opcode dispatch instead of the function-pointer table (+5%
instructions, +4% cycles), fat LTO (no gain), the colour table on tiles with sprites (+3% cycles).

## After the ladder

| Change | Kind | Check |
|---|---|---|
| The PPU's internal OAMADDR reset during sprite fetches no longer clears the I/O latch (it went through `write_oamaddr`); a $2002 read drives its status bits into the latch instead of OR-ing them (upstream TetaNES bugs, also in `a0a6b17f`). FQ-13: the latch never decays (FCEUmm `PPUGenLatch`). | fix + FQ-13 | `tf trace-diff` agrees where it diverged (`sword_cave_in_out` frame 300, `LDA $2002` at `$E573`); `tf diff --all` 0 of 63; the ladder baseline moves to `target/ladder/z6-fq13`: against `s1-tetanes` only the PPU domain (the latch byte, 1,351,805 frame records) and the CPU domain (2 records: a register loaded from the latch at a frame boundary) changed; the `open_bus` test ROM is `#[ignore]`d under FQ-13 (it passes with the decay restored). |

## Plan step 18a: hardware behaviour restored

Each FCEUmm quirk's hardware behaviour back, one commit per quirk, gated on the promoted models
(`scripts/port_gate.sh`, `docs/experiments/round9.md`). `tf bench` render on / off after each.

| Commit | Quirk | Change | frames/s |
|---|---|---|---|
| `zcore: restore hardware PPU I/O latch decay (FQ-13 removed)` | FQ-13 | Per-bit I/O latch decay after 36 frames without a refresh (`Ppu::open_bus_now`, `drive_open_bus`, `write_open_bus`, `open_bus_refreshed`); `ppu_bus_read`/`ppu_bus_write` no longer touch the latch (the register paths drive it). `TFZSTATE` v2, v1 decoded through `state_file::v1`. `open_bus` passes. | 2,441 / 4,697 |
| `zcore: restore hardware odd-frame skip only while rendering (FQ-09 removed)` | FQ-09 | The rendering-off odd-frame skip in `Bus::ppu_clock` / `Bus::idle_span` deleted. `vbl_nmi_basics`, `vbl_nmi_clear_timing`, `vbl_nmi_frame_basics` pass. | 2,419 / 4,595 |
| `zcore: restore hardware OAM DMA halt and alignment (FQ-10 removed)` | FQ-10 | `Bus::handle_dma`: halt on the next read, alignment on a put cycle, 256 get/put pairs (513/514); `handle_dma_fceumm` and the run-after-`STA` path deleted. `int_irq_and_dma` passes; `spr_hit_timing_order` ignored until FQ-03..05. | 2,456 / 4,577 |
| `zcore: restore hardware DMC reader and DMC DMA (FQ-11, FQ-12 removed)` | FQ-11, FQ-12 | `Dmc` is the hardware timer/reader again (no output unit), with `Dmc::next_event` in the APU deadline so a playing sample stays off the per-cycle path; `Bus::handle_dma` is TetaNES' full OAM+DMC loop; the DMC IRQ and `$4015` bits 4/7 are live. `FceuDmc` deleted; `TFZSTATE` v3. Nine DMC/DMA ROMs pass. | 2,584 / 4,908 |
| `zcore: restore hardware VBlank flag and NMI timing (FQ-02..FQ-05 removed)` | FQ-02..FQ-05 | `Ppu::read_status` reads the live flags (race at line 241 dot 0, drops /NMI); `Bus::write_ctrl` sets /NMI = VBlank AND enable; `Ppu::start_vblank` raises it and the edge detector takes it. `status_at_instr`, `fceu_nmi`, `fceumm_nmi` deleted. Lazy PPU: `Ppu::next_event_clock` names both VBlank edges, `Bus::ppu_deadline` is in CPU master clocks and checked in `Bus::end_cycle` (where /NMI is polled), so the after-instruction catch-ups went. `TFZSTATE` v4. 13 ROMs and 2 unit tests pass. | 2,436-2,592 / 4,738-4,943 |
| `zcore: restore hardware boot timing; frame boundary at VBlank start (FQ-01, FQ-06..FQ-08 removed)` | FQ-01, FQ-06, FQ-07, FQ-08 | `Bus::reset` spends the 7 reset cycles; `Ppu::reset` starts at line 0 dot 0; `dead_frames` deleted; the frame counter advances in `Ppu::start_vblank` (line 241 dot 1, the hardware-natural boundary; TetaNES used line 240 dot 0, FCEUmm line 240 dot 1), `fceumm_events` deleted, `tf`'s `overshoot_dots` measured from 241/1. `fceumm_compat_tests.rs` deleted (empty). `TFZSTATE` v5. 11 ROMs and 2 unit tests pass; the 12 still ignored need zero-filled power-on RAM (not a quirk). | 2,459-2,564 / 4,683-4,976 |

## Plan step 18c: the FCEUmm oracle retired

With every quirk restored, `oracle/`, `crates/oracle`, `tf`'s FCEUmm backend and its commands (`golden`,
`diff`, `show`, `frame-lens`, `trace-diff`), the oracle goldens and the pixel allowlist were deleted
(`docs/decisions.md`). zcore is checked against its own goldens (`tf ladder-golden`/`ladder-diff`, committed
`corpus/golden/` for the short movies), its unit tests and the test ROMs; `tf trace` dumps one build's
instructions per frame for comparing two builds. The default RGB palette in `machine.rs` keeps its FCEUmm
attribution.

## After plan step 18

| Change | Effect |
|---|---|
| Power-on RAM fill $00 (`Bus::POWER_ON_RAM`; the owner, Nov 8; `docs/decisions.md` 2026-11-08) | `TFZSTATE` v6, every state and trajectory regenerated (round 11). The 12 test ROMs that needed zero-filled RAM pass; none is ignored any more. Earlier `TFZSTATE` versions (and the `state_file::v1` decoder named above) are gone: older files are refused. |
| Nov 7 speed work (idle-loop skip `bd71234` … `76272ea`) | Bit-identical under `tf ladder-diff`; see `docs/performance.md` "zcore speed". |
| Review fix-up (Nov 10) | `Rom::from_ines` builds the console from a canonical iNES header; `TFZSTATE` bodies carry the zstd checksum and decoding refuses trailing bytes and states that fail `MachineState::validate`; a jam opcode sets `Cpu::corrupted`; `Bus::peek_data` returns palette entries like `read_data`; the test-ROM harness drives frames through `Bus::clock_frame`; the remaining TetaNES viewer/debugger API and `build.rs` are gone. No emulation change (`tf ladder-diff` 0). The desynced `chain-milestone1-*` movies (Z6's render on/off test used `chain-milestone1-111`) were dropped from the corpus; that test plays `chain-post-d1-500`. |
| Headless lines, DMAs and the sample timer at once (Dec 25) | Bit-identical (`tf ladder-diff` 0). Where nobody looks at the picture and nothing asks the PPU anything, a whole run of lines is worked out from where it starts (`Bus::skip_lines`, `Bus::skip_idle_lines` in `ppu/span.rs`): scroll, sprite slots, the overflow flag; the lines on which sprite 0 could hit are played. A sprite DMA of work RAM in vertical blank is one copy (`Bus::oam_dma_at_once`), a DMC sample fetch one step (`Bus::sample_fetch_at_once`), the DMC's timer runs any number of expiries at once (`Dmc::clock_to`). `MachineState::validate` refuses a state whose derived PPU fields or DMC bit count contradict the rest: these shortcuts count on them. Costs: `docs/performance.md`, "zcore speed (Dec 25)". |
| Zelda's own code as generated Rust (Dec 25) | `crates/units` writes `src/units/*.rs` from the ROM and `zelda-asm`'s labels; `src/units.rs` runs them wherever nothing else in the console can happen, to the cycle. The machine is the interpreter's after every frame (`Engine::Check`, `tests/units.rs`), and the interpreter stays. For Zelda's ROM alone: the test ROMs never see a unit. `docs/performance.md`, "zcore speed (Dec 25)". |

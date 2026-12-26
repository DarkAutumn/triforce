# Zelda's own code as Rust inside zcore

How the emulator plays Zelda since Dec 25, 2026: a program turned the game's instructions into Rust functions,
**units**, with every instruction's exact cycles, and zcore runs them wherever nothing else in the console can happen.
Its interpreter plays the rest and judges the units. What it costs and gains: `docs/performance.md`, "zcore speed (Dec
25)". The code's own docs (`zcore::units`, `crates/units`) say the same closer to the lines.

## The rule

After every frame the machine is the one the interpreter would have left: every byte of `MachineState`, every cycle. So
states, replays, digests and pinned tests know nothing of it. A unit never decides anything the interpreter would decide
otherwise; where it cannot know, it hands over in front of the instruction, with nothing of it done.

| `TRIFORCE_ZCORE_UNITS` | `zcore::Engine` | What plays |
|---|---|---|
| unset, `1` | `Units` | The units, and the interpreter where they hand over |
| `0` | `Interpreter` | The interpreter alone |
| `check` | `Check` | Both, every frame from the same state. The first difference panics and names the frame, the unit, its cycle in the frame and what differs |

**The units know nothing of the console's timing** (`zcore::Timing`, `V1` or `V2`; `docs/architecture.md`, "The console's
timing"): what differs is in the chips, which both engines share, and in where the clocks stand at power on. The one rule
near a unit's work, the dot on which sprite 0's flag falls, sits in the `$2002` read itself; `Bus::pass_over` never counts
a read that late, since the edge of vertical blank a dot on is a deadline. Compare the engines on both timings after a
change: `TRIFORCE_ZCORE_TIMING=1|2`.

`ZCore::set_engine` picks it for one console. A run's manifest and a replay's META name it (`zcore`). `step_instruction`
and a trace always use the interpreter. The test ROMs never see a unit: only the ROM `Rom::from_ines` demands has them.

## What a unit is

A straight run of instructions from an **entry** to the next entry or jump, with conditional branches as side exits. An
entry is a label of the disassembly, a branch's target, the return point of a call, or the instruction after one left to
the interpreter. There are 4,309.

```rust
/// Nmi_Isr@LoopTimer
pub(super) fn ue530(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xE530); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E530 LDA $00,X
    let t = m.w(x + 0x00 & 0xFF);
    a = t; n = t;
    // E532 BEQ $E536
    if n & 0xFF == 0 { return ue536(m, left - 7, a, x, y, n | f & !NZ); }
    // E534 DEC $00,X
    let i = x + 0x00 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ue536(m, left - 12, a, x, y, n | f & !NZ);
}
```

| Question | Answer |
|---|---|
| **What gets a unit** | `zelda-asm/tools/index/addresses.tsv` names every code label, the targets of the jump tables among them; the generator follows every branch, jump and call from there. A unit is the translation of the bytes at its address, so a missing label costs speed and a table taken for code costs a function nobody calls. Neither gives a wrong result |
| **From unit to unit** | A call in tail position, which the optimiser makes a jump. Known targets are called by name; returns, the jump-table routine and jumps between banks look the address up in a table of the memory as it is mapped. Stable Rust does not promise the jump: `units_need_no_stack` plays on a 24 KB stack |
| **Return addresses** | `JSR` pushes the game's two bytes into the game's stack in RAM and `RTS` pulls them. There is no second stack to disagree |
| **Registers and flags** | A, X, Y in arguments; the stack pointer stays in the machine. N and Z as the value they come from, C and V as bits, all in one argument, whole at every unit's edge |
| **Banks** | Each bank's units have their own table. The last of the five bits written to the board changes which are in use. With any other layout than the game's (cartridge RAM off, the last bank not at `$C000`) nothing has a unit |
| **Code in cartridge RAM** (`$6C90-$7EFF`, copied from bank 1) | Compared with the ROM's copy once a frame, when it is first about to run. A unit never stores into it: the interpreter does, and the code has no units until it is compared again. While it differs it is interpreted |

**The units are committed** (`crates/zcore/src/units/*.rs`, 2.7 MB), so a build needs no ROM. They are written by
`cargo run --release -p units -- write`, never by hand; a test of `crates/units` writes them again from the ROM and
fails when a byte differs. The generator is a crate of its own, without zcore, so it builds when its output does not.

## Exact time

The interpreter looks at the rest of the console at fixed points of every cycle: the APU's and the board's deadline
(`Bus::tick_deadline`), the picture chip's (`Bus::ppu_deadline`, the two edges of vertical blank), the interrupt
inputs, and at a read the DMA flags. A cycle that reaches none of them adds one to three counters and 12 to a fourth,
and that is all. With the inputs quiet and no DMA waiting, the number of cycles that only count is
`Bus::quiet_cycles`:

`min(tick_deadline - apu.master_clock - 1, (ppu_deadline - cpu.master_clock - 1) / 12)`

**A unit runs only if its longest way fits into that,** page crossings and a chip access's own cycle included. So no
deadline falls inside a unit, and a frame ends only in the interpreter, which plays through the deadline cycle by cycle.

| What the code does | What happens |
|---|---|
| A chip's register at a fixed address, on the instruction's last cycle | The counters are brought up to the access, then the interpreter's own `read` or `write` spends that cycle. The unit ends there and `left` is counted anew |
| An indexed or indirect address | Tested when it runs. Plain memory is `$0000-$1FFF` and `$6000-$FFFF`; for anything else the unit hands over. The 6502's extra read of a page crossing can then never reach a chip |
| A return or a pointer to where no memory answers (`$2000-$6000`) | Handed over: such code reads what the bus was left with, which units do not keep |
| The board's bank register (`$E000`) | A bit goes in directly when the next instruction of the unit is sure to follow (the board ignores a second write within two cycles). Bit 7, or a fifth bit that takes cartridge RAM away, is the interpreter's; so are the board's other registers |
| Read-modify-write of a chip, a store with an index into chip space, `RTI`, `BRK`, unofficial opcodes, `JMP` to itself | The interpreter's |
| The game's waits on `$2002` | `Bus::pass_over` skips the passes that read in vain: it looks at the flag, works out when sprite 0 can hit, catches the picture chip up to the last pass and looks again. If the flag moved, nothing is skipped |

**Three fields a unit leaves stale:** `open_bus`, `cpu.operand`, `cpu.addr_mode`. Every instruction sets all three, and
after a run of units one instruction is always interpreted before anybody can look. A unit's read of a chip sets
`open_bus` first, to the address's high byte.

**The sample channel** is the expensive case: 42 to 68 stolen reads a frame, a hand-over at each.

## The picture chip when nobody looks

Shared by both engines (`ppu/span.rs`), and worth a third of the interpreter's time by itself. With rendering on, no
drawing, and nothing asked of the chip for a stretch of whole lines (`Bus::skip_lines`):

1. All but the last whole line of the stretch may be skipped; that one fixes every latch and is played.
2. The scroll register is stepped once a line, X comes from its reload value.
3. Each of the eight sprite slots keeps what the last line that filled it left, found from a bitmask of sprites a line.
4. On lines with eight sprites or more, only the overflow flag is worked out, with the hardware's fault.
5. A line on which sprite 0 can hit is played until it has hit, and the line before it too. A row of sprite 0 without a
   pixel cannot hit.
6. The bitmask holds only when evaluation starts at OAMADDR 0; a stretch that starts otherwise plays that line first.

Lines on which nothing is fetched are passed over too (`skip_idle_lines`), and a catch-up inside one is a few
additions (`Ppu::idle_dots`). A sprite DMA of work RAM in vertical blank is one copy, a sample fetch one step, the
sample timer runs any number of expiries at once. These shortcuts count on derived fields agreeing:
`MachineState::validate` refuses a state where they do not.

## How it is kept true

| Test | What runs | What must be equal |
|---|---|---|
| `every_unit_does_what_the_interpreter_does` | Each unit from 32 or more drawn states: recorded machines in the middle of a frame, with registers, RAM, stack and cartridge RAM drawn, a sample playing in some, a deadline close by | Registers, counters, RAM; the whole state after one more instruction, and in every fourth round at the frame's end; no cycle over what it was given |
| The same after `cargo run -p units -- write-each`, in a scratch copy | Every instruction a unit of its own (18,957) | The same |
| `any_calls_between_frames_leave_the_engines_level` | Restore, poke, reset, step and trace in any order | The machine after every call |
| `waits_end_on_the_same_pass`, `a_changed_copy_of_the_ram_code_runs`, `units_need_no_stack` | The waits, the RAM code overwritten, a small stack | The whole state |
| `movies_play_the_same_on_both_engines` | Three movies in `check` | Every frame |
| `lines_passed_over_match_the_dot_loop`, `a_dma_at_once_leaves_what_the_loop_leaves`, `the_timer_run_at_once_is_the_timer_run_by_expiries` | The chips' shortcuts | The loops they replace |

- **What the unit test does not reach** is a list, `crates/zcore/tests/units_not_reached.txt`; the test fails when it
  grows. `TRIFORCE_UNIT_EXITS=1` writes it again.
- **Both engines share the chips,** so comparing them says nothing about a chip. For that the goldens of the engine
  before the change are the judge, on both engines: `tf ladder-golden -o DIR` before,
  `TRIFORCE_ZCORE_UNITS=0|1 tf ladder-diff DIR` after.
- **A change to a chip** needs nothing in the units. **A change to the four counters or the two deadlines** changes
  `units.rs` too. Whoever moves the picture chip's place or clock other than through `Bus::ppu_catch_up` calls
  `set_ppu_deadline`. A new effect of a dot on an idle line belongs in `idle_dots`, `idle_span` and `skip_idle_lines`.
- **Whole games:** `TRIFORCE_ZCORE_UNITS=check tf replay verify --unseen FILE REPLAY...` plays every frame on both and
  writes the units none of the games ran; `tf ladder-diff --unseen` does it for the movies. Once a version, some of its
  official games go through it.

**What stood behind turning it on** (Dec 25): the 5,000 official games of 2.0.6.0 (582 million frames), the 1,346 wins
of the 25,000 uncheated-win games (255 million), 1,400 games of seven older versions (75 million) and every committed
replay ended in the same machine; 54 official games at the final commit (81 more two commits earlier), 28 of older
versions and all 84 movies had every frame compared, the whole state; 48 official games were the same games on both
engines; 30 deliberate breakages each failed a test. The bomb-capacity man's room was played every frame on both
engines too, 20 bargains in 40 walks. 146 units no recording ever ran (the fairy's pond, the money game,
life-or-money, the game's unused routines): for those the first two rows of the table answer.

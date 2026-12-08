# Pilot report: the disassembly as pseudo-C

A trial of writing the routines of `asm/` again as C that reads naturally, approved by the owner on Dec 7
for the whole tree. Conventions and the method of the proof: [README.md](README.md); the plan for the rest:
[PLAN.md](PLAN.md).

## Read first

1. `bank7/walker-move.c` beside [asm/bank7/walker-move.asm](../asm/bank7/walker-move.asm): how Link and every
   walking monster move one frame, with the grid alignment (the grid offset and its limits) explained at the
   top of the file.
2. `bank4/goriya.c` beside [asm/bank4/goriya.asm](../asm/bank4/goriya.asm): one monster whole, the Goriya,
   whose update is also the step of the Lynel and the Armos. It calls `Walker_Move` from the first file.
3. `bank1/qspeed-direction-math.c`: the q-speed steps `Walker_Move` ends with (a fraction that carries into
   whole pixels, held at the limits of the grid offset).
4. `zelda.h` when a call is not defined in the file: every routine of the tree is there with its label,
   address, summary and computed prototype. The constants (`BlueGoriya`, `Dir_Up`, `Mode_Cave`, `Link_Id`
   ...) are in `objects.h`, `directions.h`, `modes.h`, `input.h` and `ppu.h`; a value one file alone uses is
   at the top of that file. `ram.h` for RAM names.

History: the first version (Dec 7) named parameters after registers and wrote values as hex; the second,
after the owner's reading, named everything. Phase 0 (Dec 7) made the tools ready for the whole tree: the
prototypes are computed, the proof sweeps and forces calls and scores the C by mutation, and four more
routines (the mini-pilot) tried the idioms the pilot had not met.

## What each file covers

| File | Covers | Routines |
|---|---|---|
| `bank7/walker-move.c` | all of `asm/bank7/walker-move.asm`: Link's and the walkers' move: direction choice, blockers, grid steps | `Walker_Move` [[asm](../asm/bank7/walker-move.asm#L64) · [c](bank7/walker-move.c#L34)], `Obj_MoveByQSpeed` [[asm](../asm/bank7/walker-move.asm#L244) · [c](bank7/walker-move.c#L142)] |
| `bank4/goriya.c` | all of `asm/bank4/goriya.asm`: the Goriya, turning toward Link, the boomerang throw | `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](bank4/goriya.c#L38)], `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](bank4/goriya.c#L103)] |
| `bank1/qspeed-direction-math.c` | all of `asm/bank1/qspeed-direction-math.asm`: q-speed steps (a carry kept on the stack), direction index, absolute value (reads the caller's N flag) | `Obj_AddQSpeedToPosFrac` [[asm](../asm/bank1/qspeed-direction-math.asm#L52) · [c](bank1/qspeed-direction-math.c#L19)], `Obj_SubQSpeedFromPosFrac` [[asm](../asm/bank1/qspeed-direction-math.asm#L94) · [c](bank1/qspeed-direction-math.c#L39)], `Dir_GetOpposite` [[asm](../asm/bank1/qspeed-direction-math.asm#L137) · [c](bank1/qspeed-direction-math.c#L59)], `Math_Abs` [[asm](../asm/bank1/qspeed-direction-math.asm#L155) · [c](bank1/qspeed-direction-math.c#L83)], `Math_Negate` [[asm](../asm/bank1/qspeed-direction-math.asm#L163) · [c](bank1/qspeed-direction-math.c#L94)] |
| `bank6/transfer-buf-dispatch.c` | mini-pilot: reading records through a pointer into the ROM of a switched bank, the PPU written record by record, a 16-bit pointer advance | `Transfer_SendCurBuf` [[asm](../asm/bank6/transfer-buf-dispatch.asm#L116) · [c](bank6/transfer-buf-dispatch.c#L29)], `Transfer_WriteRecord` [[asm](../asm/bank6/transfer-buf-dispatch.asm#L141) · [c](bank6/transfer-buf-dispatch.c#L48)], `Transfer_WriteBuf` [[asm](../asm/bank6/transfer-buf-dispatch.asm#L217) · [c](bank6/transfer-buf-dispatch.c#L93)] |
| `bank1/map-marker-curtain.c` | mini-pilot: a 16-bit addition | `Math_Add1ToInt16At0` [[asm](../asm/bank1/map-marker-curtain.asm#L181) · [c](bank1/map-marker-curtain.c#L12)], `Math_AddToInt16At0` [[asm](../asm/bank1/map-marker-curtain.asm#L189) · [c](bank1/map-marker-curtain.c#L21)] |
| `bank7/update-mode-dispatch.c` | review only: a table jump as a switch; its stack trick; a bank switch | `Mode_Update` [[asm](../asm/bank7/update-mode-dispatch.asm#L62) · [c](bank7/update-mode-dispatch.c#L33)] |
| `bank7/ppu-tablejump-input.c` | review only: hardware (the controller port), part of the NMI's work | `Input_ReadControllers` [[asm](../asm/bank7/ppu-tablejump-input.asm#L200) · [c](bank7/ppu-tablejump-input.c#L137)], `Input_ReadOneController` [[asm](../asm/bank7/ppu-tablejump-input.asm#L223) · [c](bank7/ppu-tablejump-input.c#L155)] |
| `bank4/shoot-helpers-candle.c` | review only: carry results as bool, a chain of fall-throughs | `Shooter_ShootIfWanted` [[asm](../asm/bank4/shoot-helpers-candle.asm#L56) · [c](bank4/shoot-helpers-candle.c#L30)], `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](bank4/shoot-helpers-candle.c#L45)], `Shooter_Shoot` [[asm](../asm/bank4/shoot-helpers-candle.asm#L94) · [c](bank4/shoot-helpers-candle.c#L66)] |
| `zelda.h` | every routine (1,253 prototypes, computed) and table (576) of the tree | |
| `ram.h` | every RAM symbol of the five `.inc` files and the hardware registers | |

The BIT-skip trick (`.BYTE $2C`) has no instance in the tree, so no file shows it; README.md says how it
would be written.

## The proof

Every routine above was run as C against the original code on 286,235 calls, and **every one agrees**: same
RAM at each call to an untranslated routine and after the return, same argument and result registers and
flags, X unchanged unless handed back, same hardware accesses in the same order.

- 8,826 **played** calls, from 96-239 start positions per routine (overworld, all nine dungeons, caves),
  with random walking and diagonals, sword, items, now and then Start and Select;
- 275,512 **swept** calls: for up to 40 played calls per routine, each taking a path the earlier ones had
  not, every RAM byte the routine reads (and the pointers it reads through) set to each of its 256 values;
- 1,897 **forced** calls, started on start positions with registers taken from the played calls (and, for a
  routine run on the object being updated, `CurObjIndex` set to its X).

5,710 swept or forced calls broke a precondition the game keeps (`accepted.tsv`, kind `domain`: a game mode
above $13, a shooter that is not a monster slot, a transfer buffer without its end ...) and are not counted.

| Routine | Played | Swept | Forced | Agree | Instructions run | Branches both ways |
|---|---:|---:|---:|---:|---:|---:|
| Walker_Move | 500 | 69,105 | 100 | 69,705 | 85 of 85 | 26 of 27 |
| Obj_MoveByQSpeed | 500 | 31,110 | 100 | 31,710 | 40 of 40 | 5 of 5 |
| Goriya_Update | 286 | 74,205 | 90 | 74,581 | 57 of 57 | 10 of 10 |
| Walker_SetInputDirAndTryThrowBoomerang | 500 | 9,945 | 87 | 10,532 | 45 of 45 | 7 of 7 |
| Obj_AddQSpeedToPosFrac | 500 | 6,120 | 100 | 6,720 | 20 of 20 | 2 of 2 |
| Obj_SubQSpeedFromPosFrac | 500 | 6,120 | 100 | 6,720 | 20 of 20 | 2 of 2 |
| Dir_GetOpposite | 500 | 1,275 | 100 | 1,875 | 7 of 7 | 2 of 2 |
| Math_Abs, Math_Negate | 500 each | 0 | 100 each | 600 each | 1 of 1, 4 of 4 | 1 of 1 |
| Math_Add1ToInt16At0, Math_AddToInt16At0 | 500 each | 765 each | 100 each | 1,365 each | 1 of 1, 6 of 6 | 1 of 1 |
| Transfer_SendCurBuf | 500 | 23,261 | 100 | 23,861 | 15 of 15 | none |
| Transfer_WriteRecord | 500 | 20,708 | 73 | 21,281 | 48 of 48 | 6 of 6 |
| Transfer_WriteBuf | 500 | 22,125 | 100 | 22,725 | 5 of 5 | 1 of 1 |
| Mode_Update (modes 4, 5, 6, 7, 9, $B played) | 500 | 19 | 100 | 619 | 4 of 4 | none |
| Input_ReadControllers | 500 | 2,040 | 100 | 2,640 | 9 of 9 | none |
| Input_ReadOneController | 500 | 1,275 | 77 | 1,852 | 30 of 30 | 3 of 3 |
| Shooter_ShootIfWanted | 202 | 2,816 | 90 | 3,108 | 3 of 3 | 1 of 1 |
| Shooter_ShootLimited | 169 | 2,827 | 90 | 3,086 | 9 of 9 | 3 of 3 |
| Shooter_Shoot | 169 | 1,031 | 90 | 1,290 | 17 of 17 | none |

The one branch taken one way only, in `Walker_Move`, cannot go the other way (`accepted.tsv`: DoorwayDir is
still 0 there). Among the calls is the frame on which `Ladder_CheckAndDraw` puts the ladder away and hands
back its slot (3,539 of them, played and swept): `Walker_Move` then returns that slot, and agrees.

**Mutation score** (small changes to the C, each a comparison swapped or a constant moved by one; a mutant is
killed when some call no longer agrees): walker-move.c 40 of 40, goriya.c 54 of 54, qspeed-direction-math.c
13 of 13, map-marker-curtain.c 3 of 3, shoot-helpers-candle.c 6 of 6; transfer-buf-dispatch.c 35 of 36 and
ppu-tablejump-input.c 16 of 17, the survivor of each accepted as equivalent with its reason (a dead store; the
expansion port bit, 0 on every read). The three errors the first proof missed (`< $51` made `<=` in the
Goriya's range test, `>=` made `>` in its tie, the person range ending at $52) are now caught by swept calls.

## What the translation could not express well

- **Scratch bytes.** The asm leaves values in `[00]`-`[0F]` that a callee or caller reads, so the C stores
  them too, under names and grouped ("left behind as the asm leaves them" in `Goriya_Update`; `Subtrahend`
  there is the smaller coordinate of a subtraction, kept only because the asm happens to leave it). Correct,
  but still noise for a reader.
- **Registers that leak.** `Ladder_CheckAndDraw` hands back a slot in X and `Walker_Move` then moves that
  slot and returns it: `walker_index = Ladder_CheckAndDraw();` states the quirk, but a reader of C does not
  expect a callee to change "which object this is".
- **Shared tails.** The asm jumps into one tail from several places; C either repeats the call
  (`Goriya_Update` calls `Walker_SetInputDirAndTryThrowBoomerang` in two places) or needs a `goto`.
- **Fall-through chains.** `Shooter_ShootIfWanted` -> `Shooter_ShootLimited` -> `Shooter_Shoot` read well as
  calls, but the C hides that they are one piece of code with three entries; the transfer's record loop is a
  fall-through back and forth between two routines, which the C writes as two calls.
- **Hidden helper effects.** The switch of `Mode_Update` does not show that Util_TableJump writes
  `[00]`-`[03]`; the bank switch before a far call disappears. Both are said in comments only.
- **Flags as inputs.** `Math_Abs` tests the N flag its caller left, so the C passes it as a parameter;
  correct, but a C reader expects the sign of the value.
- **Preconditions.** The asm relies on conditions the game keeps (X is the object being updated; a transfer
  buffer ends); the C relies on them silently, and only `accepted.tsv` and `preconditions.h` say so.

## Doing the whole tree

See [PLAN.md](PLAN.md): the bank split, one owner per slice, the order (stage 1 is what the owner reads),
the acceptance of a file and the brief each agent gets.

# Pilot report: the disassembly as pseudo-C

A trial of writing the routines of `src/` again as C that reads naturally, to decide whether to do it
for the whole tree. Conventions and the method of the proof: [README.md](README.md).

## Read first

1. `bank7/walker-move.c` beside [src/bank7/walker-move.asm](../src/bank7/walker-move.asm): how Link and every
   walking monster move one frame, with the grid alignment (the grid offset and its limits) explained at the
   top of the file.
2. `bank4/goriya.c` beside [src/bank4/goriya.asm](../src/bank4/goriya.asm): one monster whole, the Goriya,
   whose update is also the step of the Lynel and the Armos. It calls `Walker_Move` from the first file.
3. `zelda.h` when a call is not defined in the file: each routine there has its label, address and summary.
   The constants (`BlueGoriya`, `Dir_Up`, `Mode_Cave`, `Link_Id` ...) are in `objects.h`, `directions.h`,
   `modes.h` and `input.h`; a value one file alone uses is at the top of that file. `ram.h` for RAM names.

Second version (Dec 7), after the owner's reading: parameters and locals are named for what they hold
(`goriya_index`, `dir_toward_target`), no value with a meaning is written as bare hex, scratch bytes have
names, and intermediate values are named where the asm computes them. The proof below is of this version.

## What each file covers

| File | Covers | Routines |
|---|---|---|
| `bank7/walker-move.c` | all of `src/bank7/walker-move.asm`: Link's and the walkers' move: direction choice, blockers, grid steps | [`Walker_Move`](../src/bank7/walker-move.asm#L64), [`Obj_MoveByQSpeed`](../src/bank7/walker-move.asm#L244) |
| `bank4/goriya.c` | all of `src/bank4/goriya.asm`: the Goriya, turning toward Link, the boomerang throw | [`Goriya_Update`](../src/bank4/goriya.asm#L45), [`Walker_SetInputDirAndTryThrowBoomerang`](../src/bank4/goriya.asm#L156) |
| `bank7/update-mode-dispatch.c` | review only: a table jump as a switch; its stack trick; a bank switch | [`Mode_Update`](../src/bank7/update-mode-dispatch.asm#L62) |
| `bank7/ppu-tablejump-input.c` | review only: hardware (the controller port), part of the NMI's work | [`Input_ReadControllers`](../src/bank7/ppu-tablejump-input.asm#L200), [`Input_ReadOneController`](../src/bank7/ppu-tablejump-input.asm#L223) |
| `bank4/shoot-helpers-candle.c` | review only: carry results as bool, a chain of fall-throughs | [`Shooter_ShootIfWanted`](../src/bank4/shoot-helpers-candle.asm#L56), [`Shooter_ShootLimited`](../src/bank4/shoot-helpers-candle.asm#L70), [`Shooter_Shoot`](../src/bank4/shoot-helpers-candle.asm#L94) |
| `ram.h` | every RAM symbol of the five `.inc` files (473 names) and the hardware registers | |
| `zelda.h` | the 28 routines and 1 table the files call or read without defining them | |
| `objects.h`, `directions.h`, `modes.h`, `input.h` | the constants the files share: object slots, types and states; directions; game modes; buttons and the controller port | |

The BIT-skip trick (`.BYTE $2C`) has no instance in the tree, so no file shows it; README.md says how it
would be written.

## The proof

Every routine above was run as C against the original code on recorded calls from real play (430 start
positions in the overworld and all nine dungeons, caves included, with random walking, sword and item use):
4,303 calls in all, **every one agrees**: same RAM at each call to an untranslated routine and after the
return, same argument and result registers, same hardware accesses in the same order.

| Routine | Calls | Agree | Start positions | Distinct call paths | Instructions run |
|---|---:|---:|---:|---:|---:|
| Walker_Move | 500 | 500 | 161 | 32 | 85 of 85 |
| Obj_MoveByQSpeed | 500 | 500 | 162 | 3 | 40 of 40 |
| Goriya_Update (Goriyas $05/$06, Lynels $01/$02, Armos $1E) | 327 | 327 | 105 | 9 | 57 of 57 |
| Walker_SetInputDirAndTryThrowBoomerang | 500 | 500 | 166 | 2 | 45 of 45 |
| Mode_Update (modes 4, 5, 6, 7, 9, $B) | 500 | 500 | 167 | 3 | 4 of 4 |
| Input_ReadControllers | 500 | 500 | 167 | 6 | 9 of 9 |
| Input_ReadOneController | 500 | 500 | 167 | 8 | 30 of 30 |
| Shooter_ShootIfWanted | 335 | 335 | 175 | 3 | 3 of 3 |
| Shooter_ShootLimited | 325 | 325 | 195 | 2 | 9 of 9 |
| Shooter_Shoot | 316 | 316 | 199 | 1 | 17 of 17 |

"Distinct call paths" counts the different sequences of untranslated calls and hardware accesses the calls
made; "instructions run" counts the routine's instructions that at least one recorded call executed (the
shared returns `Flute_Wield_Return` and `Shooter_ReturnDidNotShoot`, written as `return` in the C, ran too).

How strong it is. Deliberate errors put into the C were caught when real play reaches the difference: a
missing scratch write (378 of 500 Walker_Move calls fail), a flipped borrow in the left/up step (93 of 500
Obj_MoveByQSpeed calls), the A button left out of "newly pressed" (24 of 500), the shot limit off by one
(13 of 325), the wrong routine for mode 6 (10 of 500). Errors only at an exact boundary were not caught:
`< $51` changed to `<= $51` in the Goriya's range test, `>=` changed to `>` in its tie between the two axes,
and the dungeon person range ending at $52 instead of $53. No recorded call stood exactly on those values.
Every instruction ran, but not every comparison at its edge: that is the limit of proving on play.

## What the translation could not express well

- **Scratch bytes.** The asm leaves values in `[00]`-`[0F]` that a callee or caller reads, so the C stores
  them too, under names and grouped ("left behind as the asm leaves them" in `Goriya_Update`; `Subtrahend`
  there is the smaller coordinate of a subtraction, kept only because the asm happens to leave it). Correct,
  but still noise for a reader.
- **Registers that leak.** `Ladder_CheckAndDraw` hands back a slot in X and `Walker_Move` then moves that slot:
  `walker_index = Ladder_CheckAndDraw();` states the quirk, but a reader of C does not expect a callee to change "which
  object this is".
- **Shared tails.** The asm jumps into one tail from several places; C either repeats the call
  (`Goriya_Update` calls `Walker_SetInputDirAndTryThrowBoomerang` in two places) or needs a `goto`.
- **Fall-through chains.** `Shooter_ShootIfWanted` -> `Shooter_ShootLimited` -> `Shooter_Shoot` read well as
  calls, but the C hides that they are one piece of code with three entries.
- **Hidden helper effects.** The switch of `Mode_Update` does not show that Util_TableJump writes
  `[00]`-`[03]`; the bank switch before a far call disappears. Both are said in comments only.
- **Branch structure.** `Walker_Move`'s direction choice is a branch that is "always taken unless ObjDir = 0";
  the C needs a three-way `if` to keep the rare case, where the asm has one fall-through.
- **Untranslated callees** are only their one-line summaries in `zelda.h`; following the logic still means
  opening the asm of each callee (Walker_CheckTileCollision, Room_BoundDir ...).

## Doing the whole tree

The tree has 182 topic files and about 19,000 instruction lines; the pilot translated about 300 of them
(two files and three pieces). The tools for the proof are in place and need no change for more files.

- **Translation:** roughly 90-100 hours of agent work at the pilot's pace, most of it in banks 1, 4, 5 and 7;
  it splits by bank, so 6-8 agents in parallel finish in under a week. Tables (data) stay in the asm and are
  declared, not translated.
- **`zelda.h`** grows to most of the tree's 1,250 routines; their prototypes (which registers go in and come
  out) are worth writing from the routine headers once, at the start, as one job.
- **The proof** works as is for everything that runs in play. The title screen, file menu, save, death,
  ending, credits, level loading and the sound driver need start positions or recorded inputs that reach
  them; that is the main extra cost (an estimated 20-30 hours), and the boundary weakness above is best met by
  re-running the original routine from recorded states with one compared byte nudged to its edge.
- **Upkeep:** a rename in `src/` must be followed in the C (the proof reports every citation that no longer
  matches its label and address).

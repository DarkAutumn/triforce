# Pseudo-C of the disassembly

Routines of `asm/` written again as C, to show what the code does in a more natural form. The C is not part
of the game and nothing is built from it; the assembly stays the source of truth. Each function was
nonetheless compiled and run against the original routine on thousands of game states (see "What is
proven"), so it says what the code does, quirks included.

Start with [STATUS.md](STATUS.md): what is translated and proven so far, and what is not. Then [PILOT.md](PILOT.md):
what to read first, what is covered, the proof's numbers. The plan for the rest of the tree, with the acceptance of a
file: [PLAN.md](PLAN.md).

## Layout

```
c/README.md  PILOT.md  PLAN.md   this file; the pilot's report; the plan for the whole tree
c/STATUS.md                    what is translated and proven, bank by bank, and the caveats
c/CURIOSITIES.md               quirks, bugs and oddities of the game, checked against the code and in real play
c/RAFT-SKIP.md                 a trick explained from the code: the raft skip into Dungeon 4, with the C it runs
c/zelda.h                      every routine (its prototype) and every table of the tree, with label, bank and
                               address; generated, do not edit; includes the headers below
c/names.tsv                    the names of routines' parameters and results (zelda.h reads them), hand-kept
c/ram.h                        every RAM symbol of asm/*.inc and the hardware registers; generated
c/objects.h                    object slots (Link_Id), object types (BlueGoriya, Armos ...), shared object states
c/directions.h                 direction bits (Dir_Right ...) and direction indexes
c/modes.h                      game modes (Mode_Play, Mode_Cave ...) and Level_Overworld
c/input.h                      button bits and the controller port
c/ppu.h                        values written to the PPU
c/preconditions.h              conditions the game keeps that some routines rely on, as C
c/accepted.tsv                 the proof's accepted gaps, surviving mutants and preconditions, each with its reason
c/bankN/<topic>.c              one file per asm/bankN/<topic>.asm, same name, routines in the same order
```

A file marked REVIEW ONLY or MINI-PILOT in its first line holds some routines of a topic file, as examples
of the conventions below; any other file holds its whole topic file.

## How to read a function

```c
/* ------------------------------------------------------------------------------------------------
 * Goriya_Update  bank 4 $8119                                                     asm:Goriya_Update
 * Moves a Goriya (also Lynel, Armos) and on a grid point turns it toward a near chase target.
 */
void Goriya_Update(u8 goriya_index /*X*/)
```

- The first line names the asm label, its bank and address and cites it as `asm:Name`
  (`Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](bank4/goriya.c#L38)]); the second is the summary of the routine's header in
  `asm/`. Comments inside follow the asm's comments.
- Parameters are named for what they mean; the comment after each names the register or flag that carries it
  (`/*X*/`, `/*C*/`). A pointer parameter (`u8 *shot_index /*Y*/`) is a register the routine hands back; an
  in-out one (`u8 *shot_index /*Y in-out*/`) holds the register's value at the call and keeps it on the paths
  that do not write it.
- The return value is A (`u8`) or the carry (`bool`), unless the prototype in `zelda.h` ends with `returns X`
  (or Y, Z, `!Z`, N). X comes back unchanged unless the routine hands it back or its prototype says
  `clobbers X` (the caller does not use it after).
- The prototypes are computed from the code: an input is a register or flag the routine reads before it
  writes it, an output one it writes and some caller reads after the call; an output some path leaves as it
  was is an input too (in-out, or an input beside the return value). The names come from `names.tsv`.
- Quirks are kept, not fixed: a comment says where the code does something odd on purpose or by accident.

## Names

- **From `asm/`, unchanged:** routines (`Goriya_Update`), RAM (`ObjState`, `ChaseTargetY`), tables
  (`Dir_ReverseIndexToDir`). Search either name in the asm.
- **Constants, CamelCase:** a value with a meaning is never written bare. A family shares a prefix and an
  underscore (`Dir_Up`, `Mode_Cave`, `Button_A`, `LinkState_UsingItem`, `Link_Id`); an object type is its
  monster's name (`BlueGoriya`, `Armos`, `MonsterBoomerang`). A value several files use goes in the topic
  header (`objects.h` ...); a value only one file uses is `#define`d at the top of that file
  (`GoriyaSightRange`). Left bare: 0 as "cleared" or "none of it", 1 as "the next one", and hex inside
  comments.
- **Scratch bytes, CamelCase:** an alias at the top of the file that uses it (`#define MovingDir Tmp[0x0F]`).
- **Parameters and locals, snake_case:** what the value is (`goriya_index`, `dir_toward_target`, `dy`).
  Intermediate values get names where the asm computes them (`bool target_below = ...`).

## Conventions

Each with a small before (asm) and after (C).

**Memory.** `MEM` is the machine as the code sees it: RAM ($0000-$07FF, mirrored up to $1FFF), cartridge
RAM ($6000-$7FFF), and the ROM ($8000-$FFFF) with the bank selected at the time. `ram.h` names every byte of
`asm/*.inc`; a one-byte variable is its byte, an array is its first byte, indexed by the object slot. The
object fields stay parallel arrays (`ObjX[slot]`, `ObjDir[slot]`) and not a struct: that is the game's
layout, the arrays have different lengths (20, 19 or 13 slots), the per-type aliases of `ObjVars.inc` rename
one array for one object type, and the code reads neighbours. A table of the ROM is an array over `MEM` too
(`Dir_Opposites[index]`), read in whatever bank is selected, as the asm reads it.

```
LDA ObjType+1, X          ->   ObjType[goriya_index + 1] == Armos
LDA Dir_Opposites, Y      ->   Dir_Opposites[index]
```

**Zero page wrap.** `LDA $70, X` reads `$70 + X` modulo $100 in the game: an index that runs off the end of
a zero-page array wraps to $00. `ObjX[i]` does not wrap. No translated routine relies on the wrap; one that
did would write `MEM[(u8)(0x70 + i)]` with a comment.

**Zero page scratch.** `[00]`-`[0F]` have no names in `asm/`; they are `Tmp[0x00]`..`Tmp[0x0F]`, and a file
aliases the ones it uses. Where the C computes in locals, the values the asm leaves in scratch (a callee or
caller may read them) are stored together under one comment, "left behind as the asm leaves them".

```
STA $0F                   ->   MovingDir = dir & Dir_Mask;
```

**Pointers and 16-bit values.** A pair of bytes used as one value is read and written with `W16(lo)` and
`SetW16(lo, value)` (low byte first); `($00),Y` reads `MEM` at the pointer plus the offset; an ADC/SBC pair
on a low and a high byte is one 16-bit operation (`bank6/transfer-buf-dispatch.c`,
`Math_AddToInt16At0` [[asm](../asm/bank1/map-marker-curtain.asm#L189) · [c](bank1/map-marker-curtain.c#L21)]):

```
LDA ($00), Y              ->   MEM[(u16)(W16(TransferPtr) + offset)]
CLC / ADC $00 / STA $00 / BCC :+ / INC $01    ->   SetW16(Int16At0, W16(Int16At0) + amount);
SEC / TYA / ADC $00 / STA $00 / LDA #$00 / ADC $01 / STA $01    ->   SetW16(TransferPtr, record + offset + 1);
```

**Table jumps.** `JSR Util_TableJump` followed by `.ADDR` entries is a `switch` on A through `TableJump`,
cases named after the table's labels and the constants of the index
(`Mode_Update` [[asm](../asm/bank7/update-mode-dispatch.asm#L62) · [c](bank7/update-mode-dispatch.c#L33)], `bank7/update-mode-dispatch.c`).
Util_TableJump pops its caller's return address to find the table, so the entry's RTS returns from the
caller too: every case is the last thing the function does. `TableJump(index, Table)` (zelda.h) makes its
scratch writes where the asm makes them, [00:01] = the popped address and [02:03] = the target, so a caller
that goes on to use [00]-[03] after a switch sees them in the right order.

```
LDA GameMode / JSR Util_TableJump / .ADDR Mode0Demo_Update ...   ->   switch (TableJump(GameMode, Mode_Update_JumpTable)) { case Mode_Demo: Mode0Demo_Update(); break; ... }
```

**Flags.** A routine that answers in the carry returns `bool`; one that answers in Z or N says so
(`returns !Z`). A register result beside it is an out-parameter
(`Shooter_ShootIfWanted` [[asm](../asm/bank4/shoot-helpers-candle.asm#L56) · [c](bank4/shoot-helpers-candle.c#L30)]). A flag a routine reads from its
caller is a parameter (`Math_Abs(value /*A*/, negative /*N*/)`: its BPL tests the caller's N). A carry kept on
the stack (PHP / PLP) and fed into a later ADC is a named `bool` (`bank1/qspeed-direction-math.c`). A carry
added into a coordinate is named first.

```
JSR Shooter_ShootIfWanted / BCC @Exit     ->   if (!Shooter_ShootIfWanted(MonsterBoomerang, goriya_index, &boomerang_index)) return;
JSR Obj_AddQSpeedToPosFrac / LDA ObjX, X / ADC #$00 / STA ObjX, X    ->   bool carry = Obj_AddQSpeedToPosFrac(obj_index);
                                                                         ObjX[obj_index] += carry;
```

**A register handed back.** When a routine hands X back (`returns X`), the caller takes it:
`walker_index = Ladder_CheckAndDraw();` says that the object being moved can change under the caller.

**Falling into the next routine.** When a routine runs on into the next label, the C calls it as its last
statement with a `/* falls in */` comment. A branch into the middle of another routine becomes a call of a
`static` function named after the cheap label (`ApplyQSpeedToPosition`), or a `goto` with a note when a
call would mislead. A branch to a shared `RTS` elsewhere is a `return`, marked `inlined here: asm:Name`.

```
JSR Input_ReadOneController / INX / (falls into Input_ReadOneController)   ->   Input_ReadOneController(first, Controller_2);
```

**Stack tricks.** Code that drops a return address (`PLA / PLA` before an `RTS`) returns from its caller
too: the C writes `return` with the comment "returns from the caller too". Util_TableJump does it (see
"Table jumps"); the few other routines that do are marked opaque in `zelda.h`.

**The BIT skip.** A `.BYTE $2C` that turns the next two-byte instruction into a `BIT` (a second entry that
skips one instruction) would become a parameter or a separate entry function. The tree has none.

**Hardware.** PPU, APU and controller registers are not RAM: `hw_write(Reg, value)` and `hw_read(Reg)`,
one call per bus access, in program order, with a comment on timing where it matters
(`Input_ReadControllers` [[asm](../asm/bank7/ppu-tablejump-input.asm#L200) · [c](bank7/ppu-tablejump-input.c#L137)], `bank7/ppu-tablejump-input.c`).

```
LDA #$01 / STA Ctrl1      ->   hw_write(Ctrl1, Strobe_On);    /* both controllers latch their buttons */
LDA Ctrl1, X              ->   u8 port = hw_read(Ctrl1 + controller);
```

**Bank switches.** `LDA #$05 / JSR Mmc1_SwitchBank` before a call into another bank disappears: calls are
plain calls in C. The function's comment says when the bank matters (a caller that relies on the bank left
selected).

## What "proven" means, in plain words

Every function here compiles, and every function was checked against the game's own code like this:

1. Take a real moment of the game: a copy of the NES's memory just before the game calls the routine.
2. Run the original 6502 routine from that moment and write down everything it does: each byte of memory it
   changes, each other routine it calls (and with what), and each write to the hardware (picture, sound,
   controllers), in order.
3. Run the C function from the same moment.
4. Compare. Any difference (a byte, a call, a hardware write) is a failure.

That is done on many moments, not one: tens of thousands of calls for a typical file, some files hundreds of
thousands. They come from ordinary play across the overworld and all nine dungeons; from the same moments with
one byte the routine reads set to each of its 256 values in turn, so that every comparison is tried at its
edge (`<` against `<=`); and, for code that play rarely reaches, from moments cut out of real games just before
it runs (a boss's last hit, a shopkeeper's wares) or from the routine started directly.

Then the check itself is tested. The C is broken on purpose, one small change at a time (a comparison flipped,
a constant moved by one), and each broken version must fail. A change no call catches is either a gap in the
check, which is closed, or a change that truly makes no difference, which is written down with its reason in
`accepted.tsv` (at most 5% of a file's changes).

So "proven" means: in every situation the check could produce, the C does exactly what the game's code does,
byte for byte. It is strong evidence, not a mathematical proof for every possible input. It does not check
that a name or a comment describes the code well (a function can be proven and still be explained badly), it
says nothing about timing (on which frame something happens, and what runs first within a frame, are only in
the assembly), and code that no moment reaches is listed in `accepted.tsv` as a gap rather than claimed.

The rest of this section is the same thing in full detail.

## What is proven, and how

Each translated function was compared with the original routine, run as machine code, on three kinds of
calls:

- **played:** the game was played from hundreds of saved positions (overworld, all nine dungeons, caves;
  random walking and diagonals, sword, items, now and then Start and Select) one instruction at a time, and
  the real calls of the routine were kept; for code that runs rarely, also from positions cut from real games
  a few frames before it runs (a boss's last hit) or made by putting Link in a cave or room by its wares;
- **swept:** for a few of those calls (and of the forced ones), each RAM byte the routine's own instructions
  read (with the pointers it reads through) was set to each of its 256 values at the entry and the original
  routine run again from there, so every comparison on the routine's own reads meets its edge. A byte only a
  translated routine it calls reads was set to its edge values only (0, 1, $7F, $80, $FF, and one either side
  of its value): that routine is swept in its own proof, and a comparison on what it hands back meets its edge
  only when a real call, or one of those values, gives it. A byte only an untranslated routine reads is not
  swept, nor is a byte written during the call before it is read; sweeps are capped by size, and the report
  names what was left out;
- **forced:** the routine was started from saved positions with chosen registers, as if called, reaching
  code that play rarely runs (a routine run on the object being updated also gets `CurObjIndex` = X).

For each call the machine's RAM and registers at the entry were kept, then everything the routine did until
its RTS: each call it made to an untranslated routine (address, argument registers and flags, RAM at that
moment, what the callee changed and handed back), each hardware register access, and the RAM after. The C
function then ran on a copy of the entry RAM. Each call it makes to an untranslated routine must be the
original's next call, with the same arguments (an argument the callee only hands back, an in-out it does not
always write, counts only where the caller reads it after the call) and all of RAM equal to the original's at
that moment; the callee's recorded effect is then put in place. Each `hw_read` / `hw_write` must be the
original's next access. After the return, all of RAM (but the stack), every result the prototype declares
and X (unless handed back or clobbered) must be equal.

A swept or forced call can break a condition the game always keeps (a game mode above $13, a transfer
buffer without its end); such a call is outside the routine's domain and not counted. Each domain is a
precondition in `accepted.tsv`, with its reason; a played call outside it is a failure.

A file is accepted when every call agrees, every instruction ran and every branch went both ways in
agreeing calls, and its mutation score (the share of small changes to the C, `<` for `<=`, a constant
plus one ..., that some call catches) reaches PLAN.md's threshold; whatever is left is in `accepted.tsv`
with a reason. The numbers of the last run are in [PILOT.md](PILOT.md#the-proof).

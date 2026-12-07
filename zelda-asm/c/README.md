# Pseudo-C of the disassembly (pilot)

Some routines of `src/` written again as C, to show what the code does in a more natural form. The C is
not part of the game and nothing is built from it; the assembly stays the source of truth. Each function
was nonetheless compiled and run against the original routine on hundreds of recorded game states (see
"What is proven"), so it says what the code does, quirks included.

Start with [PILOT.md](PILOT.md): what to read first, what is covered, the proof's numbers.

## Layout

```
c/README.md  PILOT.md          this file; the pilot's report
c/zelda.h                      every routine and table the C files use but do not define, with label and address;
                               includes the headers below
c/ram.h                        every RAM symbol of src/*.inc, by name (one line each), and the hardware registers
c/objects.h                    object slots (Link_Id), object types (BlueGoriya, Armos ...), shared object states
c/directions.h                 direction bits (Dir_Right, Dir_Left, Dir_Down, Dir_Up)
c/modes.h                      game modes (Mode_Play, Mode_Cave ...) and Level_Overworld
c/input.h                      button bits and the controller port
c/bankN/<topic>.c              one file per src/bankN/<topic>.asm, same name, routines in the same order
```

Files marked REVIEW ONLY in their first line hold a few routines of a topic file (Part B of the pilot:
examples of the idioms below), not the whole file.

## How to read a function

```c
/* ------------------------------------------------------------------------------------------------
 * Goriya_Update  bank 4 $8119                                                     asm:Goriya_Update
 * Moves a Goriya (also Lynel, Armos) and on a grid point turns it toward a near chase target.
 */
void Goriya_Update(u8 goriya_index /*X*/)
```

- The first line names the asm label, its bank and address and cites it as `asm:Name`
  ([`Goriya_Update`](../src/bank4/goriya.asm#L45)); the second is the summary of the routine's header in
  `src/`. Comments inside follow the asm's comments.
- Parameters are named for what they mean; the comment after each names the register that carries it
  (`/*X*/`). A pointer parameter (`u8 *shot_index /*Y*/`) is a register the routine hands back. The return
  value is A (`u8`) or the carry (`bool`); `zelda.h` says so where it is another register or flag.
- Quirks are kept, not fixed: a comment says where the code does something odd on purpose or by accident.

## Names

- **From `src/`, unchanged:** routines (`Goriya_Update`), RAM (`ObjState`, `ChaseTargetY`). Search either
  name in the asm.
- **Constants, CamelCase:** a value with a meaning is never written bare. A family shares a prefix and an
  underscore (`Dir_Up`, `Mode_Cave`, `Button_A`, `LinkState_UsingItem`, `Link_Id`); an object type is its
  monster's name (`BlueGoriya`, `Armos`, `MonsterBoomerang`). A value several files use goes in the topic
  header (`objects.h` ...); a value only one file uses is `#define`d at the top of that file
  (`GoriyaSightRange`). Left bare: 0 as "cleared" or "none of it", and hex inside comments.
- **Scratch bytes, CamelCase:** an alias at the top of the file that uses it (`#define MovingDir Tmp[0x0F]`).
- **Parameters and locals, snake_case:** what the value is (`goriya_index`, `dir_toward_target`, `dy`).
  Intermediate values get names where the asm computes them (`bool target_below = ...`).

## Conventions

Each with a small before (asm) and after (C).

**RAM.** `ram.h` names every byte of `src/*.inc`. A one-byte variable is its byte, an array is its first
byte, indexed by the object slot. The object fields stay parallel arrays (`ObjX[slot]`, `ObjDir[slot]`) and
not a struct: that is the game's layout, the arrays have different lengths (20, 19 or 13 slots), the
per-type aliases of `ObjVars.inc` rename one array for one object type, and the code reads neighbours. An
index that runs off the end of a zero-page array wraps at $FF in the game and does not here.

```
LDA ObjType+1, X          ->   ObjType[goriya_index + 1] == Armos
LDA ObjState / CMP #$FF   ->   ObjState[Link_Id] == ImpossibleLinkState
```

**Zero page scratch.** `[00]`-`[0F]` have no names in `src/`; they are `Tmp[0x00]`..`Tmp[0x0F]`, and a file
aliases the ones it uses. Where the C computes in locals, the values the asm leaves in scratch (a callee or
caller may read them) are stored together under one comment, "left behind as the asm leaves them".

```
STA $0F                   ->   MovingDir = dir & Dir_Mask;
```

**Indexing through zero page.** `$0000,Y` and `($00),Y` become named values, indexing or pointers:

```
LDA $0000, Y              ->   u8 distance = use_vertical ? dy : dx;       (Goriya_Update)
LDA ($00), Y              ->   u8 *flags = ...; flags[RoomId]               (RoomFlags_Get; not in the pilot files)
```

**16-bit arithmetic.** An ADC/SBC pair on a low and a high byte is one 16-bit operation on a named pair (not
in the pilot files; [`Math_AddToInt16At0`](../src/bank1/map-marker-curtain.asm#L189) is an example):

```
CLC / ADC $00 / STA $00 / BCC :+ / INC $01    ->   Sum = Sum + amount;   (Sum: the u16 at [00:01], low byte first)
```

**Table jumps.** `JSR Util_TableJump` followed by `.ADDR` entries is a `switch` on A, cases named after the
table's labels and the constants of the index ([`Mode_Update`](../src/bank7/update-mode-dispatch.asm#L62),
`bank7/update-mode-dispatch.c`). Util_TableJump pops its caller's return address to find the table, so the
entry's RTS returns from the caller too: every case is the last thing the function does.

```
LDA GameMode / JSR Util_TableJump / .ADDR Mode0Demo_Update ...   ->   switch (GameMode) { case Mode_Demo: Mode0Demo_Update(); break; ... }
```

**Flags as results.** A routine that answers in the carry returns `bool`; one that answers in Z says
`returns !Z` in `zelda.h`. A register result beside it is an out-parameter
([`Shooter_ShootIfWanted`](../src/bank4/shoot-helpers-candle.asm#L56), `bank4/shoot-helpers-candle.c`). A
carry added into a coordinate is named first.

```
JSR Shooter_ShootIfWanted / BCC @Exit     ->   if (!Shooter_ShootIfWanted(MonsterBoomerang, goriya_index, &boomerang_index)) return;
JSR Obj_AddQSpeedToPosFrac / LDA ObjX, X / ADC #$00 / STA ObjX, X    ->   bool carry = Obj_AddQSpeedToPosFrac(obj_index);
                                                                         ObjX[obj_index] += carry;
```

**Falling into the next routine.** When a routine runs on into the next label, the C calls it as its last
statement with a `/* falls in */` comment. A branch into the middle of another routine becomes a call of a
`static` function named after the cheap label (`ApplyQSpeedToPosition`), or a `goto` with a note when a
call would mislead. A branch to a shared `RTS` elsewhere is a `return`, marked `inlined here: asm:Name`.

```
JSR Input_ReadOneController / INX / (falls into Input_ReadOneController)   ->   Input_ReadOneController(first, Controller_2);
```

**Stack tricks.** Code that drops a return address (`PLA / PLA` before an `RTS`) returns from its caller
too: the C writes `return` with the comment "returns from the caller too". In this tree only
Util_TableJump does it (see "Table jumps").

**The BIT skip.** A `.BYTE $2C` that turns the next two-byte instruction into a `BIT` (a second entry that
skips one instruction) would become a parameter or a separate entry function. The tree has none.

**Hardware.** PPU, APU and controller registers are not RAM: `hw_write(Reg, value)` and `hw_read(Reg)`,
one call per bus access, in program order, with a comment on timing where it matters
([`Input_ReadControllers`](../src/bank7/ppu-tablejump-input.asm#L200), `bank7/ppu-tablejump-input.c`).

```
LDA #$01 / STA Ctrl1      ->   hw_write(Ctrl1, Strobe_On);    /* both controllers latch their buttons */
LDA Ctrl1, X              ->   u8 port = hw_read(Ctrl1 + controller);
```

**Bank switches.** `LDA #$05 / JSR Mmc1_SwitchBank` before a call into another bank disappears: calls are
plain calls in C. The function's comment says when the bank matters (a caller that relies on the bank left
selected).

## What is proven, and how

Each translated function was compared with the original routine on real calls:

- The game was played from several hundred saved positions (overworld, dungeons, caves; random walking, sword
  and item use) and run one instruction at a time. Each time the routine was entered, the machine's RAM and
  registers were kept, then everything it did until its RTS: each call it made to an untranslated routine
  (address, argument registers, RAM at that moment, what the callee changed and returned), each hardware
  register access, and the RAM after.
- The C function was then run on a copy of the entry RAM. Each call it makes to an untranslated routine must
  be the original's next call, with the same arguments and with all of RAM equal to the original's at that
  moment; the callee's recorded effect is then put in place. Each `hw_read` / `hw_write` must be the
  original's next access (a read gets the recorded value). After the return all of RAM (but the stack) and
  the results must be equal.
- A case agrees when all of that holds. The proof also counts which instructions of each routine the
  recorded cases ran: an instruction no case ran is not proven by them (PILOT.md lists them).

The numbers of the last run are in [PILOT.md](PILOT.md#the-proof).

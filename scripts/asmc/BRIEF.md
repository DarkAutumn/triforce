# Brief template: translating a slice of zelda-asm to pseudo-C

The lead fills in `<slice>`, `<files>`, `<branch>`, `<name>` from `zelda-asm/c/PLAN.md` ("Stages and owners")
and sends this to one agent per slice.

```
# Goal
Translate <slice> of zelda-asm/ (the annotated Zelda 1 disassembly) to pseudo-C in zelda-asm/c/, each routine
proven against the original machine code. The owner reads the C to understand the game: it must read naturally.

Read first, whole: zelda-asm/c/README.md (conventions and names), zelda-asm/c/PLAN.md (acceptance of a file),
the pilot files zelda-asm/c/bank7/walker-move.c and zelda-asm/c/bank4/goriya.c, zelda-asm/README.md (the tree's
rules: rule 4, nothing in the tree names this project, its tools or the emulator).

# Where
Branch <branch> from main: `triforce job setup <branch> --from main --agent <name>`; worktree
~/git/triforce-<branch>. Commit with the commit namespace; the lead merges.
Edit only:
- zelda-asm/c/bank<N>/<files>.c (new files, one per topic file);
- your routines' rows of zelda-asm/c/names.tsv (kept sorted by routine), and your rows of zelda-asm/c/accepted.tsv;
- new constants in zelda-asm/c/objects.h, directions.h, modes.h, input.h, ppu.h (README "Names"), and
  preconditions in zelda-asm/c/preconditions.h, in the commit of the file that needs them.
Never: zelda-asm/c/zelda.h or ram.h by hand (generated), zelda-asm/asm/, scripts/asmc/, crates/. Never commit
zelda.h: regenerate it in your worktree to compile and prove; the lead regenerates it at the merge.

# Each file, in order
1. Read zelda-asm/asm/bank<N>/<topic>.asm whole: header, KEY FACTS, every routine and its comments.
2. Write zelda-asm/c/bank<N>/<topic>.c: every global code label of the file, in source order, each with the
   header comment (label, bank, address, asm: citation, summary). Names and constants per README.
3. Prototypes: `python3 scripts/asmc/protos.py` regenerates zelda.h; give your routines' parameters and results
   their names in names.tsv (slot A X Y C Z N V for inputs, *A *X *Y *C *Z *N for outputs, &A &X &Y ... for
   in-out parameters, ret for the return value) and regenerate. A prototype the analysis gets wrong (opaque
   routine, X kept by value, a register it thinks some path leaves unwritten: `always_written`, `REG: why`):
   names.tsv, with the reason in its third column. Changing a prototype that other files' C already calls (a
   flipped flag, another register, a pointer made in-out) leaves those callers wrong while the C still compiles:
   name them in your report; at each merge the lead runs `scripts/asmc/protodiff.py BASE MERGED` and proves
   again every caller it lists.
4. Prove: `triforce job run --agent <name> --task asmc --subtask <file> --desc '...' --timeout 40m --
   .venv/bin/python scripts/asmc/prove.py --only <topic>.c --mutate` (build tf first if needed:
   `triforce job build`, or `cargo build --release -p triforce-tools` in a job).
   - A mismatch is a bug in your C, or a wrong prototype (fix it through names.tsv). Never change the harness.
   - A swept or forced call can break a condition the game keeps; write that precondition as a `domain` row
     of accepted.tsv (a C condition; a helper in preconditions.h when it needs a loop), with the label that
     proves it. A played call outside a domain fails: the domain is wrong. A routine run on the object being
     updated takes `in_x == CurObjIndex` in its domain; its forced calls then set CurObjIndex to their X.
     A swept or forced call in which the game calls a banked routine's address with another bank mapped, or a
     call returns into the routine's banked code with another bank mapped (a swept byte opens a path its entry
     bank never takes, a swept ReturnToBank4), or one whose entry changes bank 1's code in RAM (a table read
     past its end onto code), is counted outside by itself; no domain row needed. A played call whose entry has
     such a changed byte fails only when the call runs it (opcode or operand of an instruction of translated
     code the recording lists): the game writes its save file B ($6880-$6DA1) over that code from $6C90 on and
     copies the code again at the next level load. Until Dec 24 every such played call failed; the change only
     takes failures away, so the proofs made before it stand without a new run. The check looks only at bytes
     written in the call's own frame before its entry, not at code changed in earlier frames or by the call
     itself; neither limit can make a wrong C pass, the comparison being against what the game really did,
     changed code or not: they can only cost a failure that is not the C's.
   - A gap (an instruction no agreeing call ran, a branch taken one way only, a routine without calls) or a
     surviving mutant: make a call reach it (more --forced, --sweep, --cases), or accept it in accepted.tsv
     with a reason (dead code; a value the game never produces; an equivalent mutant), citing the label. Copy
     the item as the report prints it: a mutant is named by its line's text and the change, so it stays valid
     when other lines move; a dead instruction once accepted is no longer searched for by the recording.
   - Live but rare code (a boss's death, a cave's ware or person, an item pickup) is reached from start
     states cut where it runs, kept in the store ($TRIFORCE_SHARED/asmc-states/<name>, ~/triforce-shared by
     default) and given to the proof with `--extra-states DIR ...` (played first; their calls are swept too):
     `scripts/asmc/moments.py` cuts them from the team's replays a few frames before a RAM condition becomes
     true (`--when 'CurLevel == 3 and RoomId == 0x4D and ObjType[5] == 0x5D'`, Manhandla's last hand). Replays:
     ~/git/triforce/replays (D2-first and D3-first runs), ~/git/triforce/corpus/replays (golden runs to the
     ending), the store's replays/ and /backup/triforce/replays/2.0.2.0/ (whole-game wins: late dungeons, Ganon,
     the ending), ~/git/triforce-d9x86/target/d9x86/m/ (Dungeon 9 chains: baseline-*, patra-*);
     `scripts/asmc/places.py` puts Link in any overworld cave (`--caves all`) or dungeon room (`--room 3x4d
     --target X,Y`) with RAM set up (`--setup 'InvRupees=200 InvLetter=1'`) and walks him up to the wares, the
     person or the target. Look in the store for a set before cutting a new one; name new sets after the event.
   - Bytes play never gives together (SelectedItemSlot $0F with InvLetter set): `--poke 'SelectedItemSlot=15
     InvLetter=1'` (repeatable) writes them into the first `--poke-states` start states (10) before recording.
     Their cases are counted in the report's `poked` column and marked `poked` in mismatches: equivalence, not
     play; never cite them as what the game does.
   - `--mutate` runs `--jobs` mutants at a time (4), each to its first failing case. The clock kills nothing: a
     mutant that reaches its time limit beside the others (4 times the clean run) runs again alone with ten
     times that; the report's `late:` line counts them, and `loops:` names one that still does not end (counted
     with the killed). Until Dec 25 the first limit was a kill, so a score taken on a loaded machine before
     then may count a mutant that cannot change a result.
5. `python3 zelda-asm/tools/asm.py gen` and `python3 zelda-asm/tools/asm.py check --final`: ok.
6. Commit the file (with names.tsv, accepted.tsv and header changes; not zelda.h) with its numbers in the message:
   calls per tier, agreements, instructions run, branches both ways, mutation score. One commit per file.

# Acceptance (PLAN.md)
Every call agrees; every routine has calls; every instruction ran and every branch went both ways, or the gap
is accepted with a reason; every mutant killed or accepted as equivalent (at most 5%, or one for a file of fewer
than 20 mutants); check --final ok.

# Report
Per file: the numbers, every accepted gap, domain and mutant, anything the conventions could not express well,
and the time it took.
```

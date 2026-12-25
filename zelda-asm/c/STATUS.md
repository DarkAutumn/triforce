# Status of the C rendering

What is translated, what is proven, and what is not yet. "Proven" is defined in [README.md](README.md) ("What
'proven' means, in plain words"): every call recorded from the game, and the calls the proof adds around them, gives
the same result in the C as in the assembly, and every branch and instruction of the routine was run or is listed in
[accepted.tsv](accepted.tsv) with its reason.

Data tables are never translated: `zelda.h` declares every data label as an array over `MEM`.

## By bank

| Bank | What it holds | Topic files | With C | Not yet in C |
|---|---|---:|---:|---|
| 0 | sound driver, songs, effects | 7 | 6 | `song-data` (data) |
| 1 | caves, persons, whirlwind; status bar, items, collision, damage, knockback | 34 | 33 | `common-code-header` (no code: segment and import declarations) |
| 2 | title, story, file menu, save, ending, credits | 17 | 17 | none; one routine of `second-quest-bank-stub`, `Mmc1_SwitchBank_Bank2`, is left as assembly (mapper writes) |
| 3 | pattern transfer | 1 | 1 | none |
| 4 | monsters, bosses, tile objects, drops | 47 | 47 | none |
| 5 | room entry and layout, doors, scrolling, submenu, input, warps, modes | 43 | 41 | `room-layouts-ow`, `room-layouts-uw` (data) |
| 6 | level data, transfer buffers | 5 | 1 | `quest2-replacements`, `level-blocks-common-data`, `transfer-bufs-static` (data) |
| 7 | reset, NMI, modes, play update, Link, weapons, object tables | 28 | 27 | `reset-mmc1-vectors` (mapper writes; left as assembly) |

Every file with C is proven, with the caveats below: all of the code the game runs while it is played, from the
start of a game to the ending (apart from the reset code in bank 7), the transfer of a level's patterns (bank 3),
the sound driver (bank 0), and the title, the file menus, saving, the ending and the credits (bank 2).

## Banks 0 and 2: how each file is proven

Play reaches little of this code on its own (a recorded game enters a name once and ends once), so more of the
proof here stands on calls started at a routine's entry and on states with bytes written in than in the other
banks; each row says where. "Default sweep" is the same number of swept calls per routine as the other banks
(40). Four files have fewer or none, because their routines read whole save files and a swept call is rerun for
every value of every byte read; the run with the default number is owed for each.

| File | State |
|---|---|
| `bank2/common-patterns.c` | proven (default sweep) |
| `bank2/demo-tables-init.c` | proven (default sweep) |
| `bank2/mode0-demo.c` | proven at sweep 2 (`Mode0Demo_Update_Sub2` reads the save files and formats them; it runs longer than a frame, so it has no recorded calls of its own); the default sweep is owed |
| `bank2/demo-story-scroll.c` | proven (default sweep) |
| `bank2/title-animation.c` | proven (default sweep) |
| `bank2/register-eliminate-init.c` | proven (default sweep) |
| `bank2/register-eliminate-update.c` | proven (default sweep); the End that writes the names (one that starts with ZELDA, one that differs from it at the fifth letter, a blank one), and Start in the eliminate screen, on states with those bytes written in; `ModeFEliminate_DeleteSlot` has no recorded call of its own |
| `bank2/register-name-input.c` | proven (default sweep) |
| `bank2/register-cursor-sprites.c` | proven (default sweep) |
| `bank2/mode1-init-save-files.c` | proven without swept calls (its routines read whole save files: a swept call costs about a thousand million instructions; a run with them is owed); `Save_CommitOrRepairFiles`, `Save_FormatFileA` and `Save_FormatFileB` run longer than a frame and have no recorded calls of their own; the repair of a damaged file on states with one or two save bytes changed |
| `bank2/mode1-slot-tiles.c` | proven (default sweep) |
| `bank2/mode1-menu-update.c` | proven at sweep 4 (`Mode1Menu_Update_Sub1Load` copies a whole save file); the default sweep is owed |
| `bank2/moded-save.c` | proven without swept calls (as `mode1-init-save-files.c`; a run with them is owed); `ModeDSave_Update_Sub0BuildFileB` and `Save_CopyFileBToFileA` run longer than a frame and have no recorded calls of their own; a save of slots 1 and 2 and a pending file on states with those bytes written in (the recorded games save slot 0) |
| `bank2/mode13-ending-init.c` | proven (default sweep) |
| `bank2/mode13-win-game.c` | proven (default sweep) |
| `bank2/credits.c` | proven (default sweep); the second quest's line with the player's name and deaths on states with those bytes written in (the recorded games end the first quest) |
| `bank2/second-quest-bank-stub.c` | proven (default sweep), on added calls only: no recorded call of `Profile_SwitchToSecondQuest` fell on a frame the recording steps; 2 of its 35 changed instructions are accepted as unable to change a result, over the 5% the other files keep to |
| `bank0/drive-audio-tune0.c` | proven (default sweep) |
| `bank0/sound-effects.c` | proven (default sweep) |
| `bank0/tune1-and-samples.c` | proven (default sweep) |
| `bank0/note-emit-vibrato.c` | proven (default sweep) |
| `bank0/drive-song.c` | proven (default sweep); the last phrase of each chained song ending, and each kind of song request, on states with those bytes written in |
| `bank0/song-note-tables.c` | proven (default sweep) |

## Caveats

- **Paths reached only by setting state.** Where no recorded play reaches a path (the letter or the magic shield
  in the item screen, a full set of monster slots at an Armos, the maze rooms, the rod's swing, a Dodongo eating a
  second bomb, the dungeon stairs out of a room the candle lit, false-wall doors, which the first quest does not
  have), the proof starts from states with those values written in. For those paths it shows that the C matches the
  assembly, not that the game reaches them. The commit that proved each file names the states it used.
- **Routines with fewer kinds of case.** `Nmi_Isr` is checked on recorded calls only (a call cannot be started at
  the interrupt vector any other way). `Reset_RunGame` and `Reset_LoopForever` never return, so they have no cases;
  their gaps are in [accepted.tsv](accepted.tsv). `Mode5Play_Update` was proven with half the usual number of swept
  cases per call, the full number not fitting in the time allowed. The room layout routines (`RoomLayout_LayOutRoomOW`,
  `RoomLayout_FillWalls` and its parts, `Tile_FillTileMap`, the cave and cellar layouts) have no recorded calls yet:
  no recorded game lays out a room on a frame the recording steps, so they are proven on added and set-up cases
  only; so are `RoomLayout_LayOutRoom` and `RoomLayout_LayOutUWFloor`, the SAVE choice of the continue menu
  (`ModeDSave_Init`: no recorded game picks it), a death in a cellar, and the power-on routines (`Save_InitSaveRam`,
  `Reset_ClearRam`). In `bank5/ow-shortcut-map-square.c` 3 of 43 changed instructions are accepted as unable to
  change a result, over the 5% the other files keep to. `bank5/save-ram-clear-ram.c` scores 38 killed and 1
  accepted of 39 since the proof compares writes to RAM's mirror (`$0800`-`$1FFF`) at the RAM they land on.
- **Routines longer than a frame.** A recorded call ends at the frame's end, so a routine that runs through several
  frames with the screen off has no recorded calls: the pattern transfers (`Chr_TransferLevelPatterns`,
  `Chr_TransferLevelPatternsUW` and the block copy `Chr_TransferPatternBlock_Bank3` under them, for the overworld
  and every dungeon level; `Chr_TransferCommonPatterns`, with one recorded call of its block copy). They are proven
  on calls started at their entry from recorded positions, and on those calls with each byte they read set to every
  value.
- **Callees that changed after a caller was proven.** When one file's routine changes what it returns (for example
  a test that reported "no touch" now reporting "touching"), a caller in another file that was proven earlier must
  be proven again. Every such caller has been proven again with 0 mismatches.
- **The final sweep (Dec 9).** Every one of the 150 files was proven again on the final tree: 6,557,647 calls, all
  agreeing, 830,311 of them outside a routine's domain. It found mismatches in six files, none in the C's logic:
  five were cases the game never produces (a sweep setting `WhirlwindTeleportingState` above 2, `ReturnToBank4` to
  `$FF`, an arrow with no direction, a record walk past `$07FF`, and reads of RAM's mirror after a write), now
  domain rows or handled by the harness, and one was a harness fault on real calls of `Transfer_SendCurBuf`. Each
  file rechecks to 0 mismatches. The nine files whose code changed since they were scored were scored again with
  their scoring runs' cases and more: `bomb`, `sword-shot-magic-shot`, `boomerang-arrow-food` and
  `object-update-table` reach 100% (killed or accepted); open are 1 changed instruction in `ghini-armos` (the stairs
  reveal), 1 in `init-mode-dispatch` (the title demo's init), 2 in `boomerang-return-draw` (a monster catching its
  boomerang at one exact random value), 4 in `link-animate-ladder` (the overworld water tiles `$8C`, `$98`, `$99` at
  the ladder) and 12 in `rock-wall-tree-secrets` (from real gravestone pushes at ox21 it went from 40 to 45 of 57;
  open are a push from the other side, the bracelet's rock and the exact reach boundary). Each
  is live code no case reaches, so none is accepted.
- **Accepted gaps.** [accepted.tsv](accepted.tsv) lists every branch that always goes one way, every changed
  instruction that cannot change a result, every value the game never produces and every precondition, each with
  its reason. Live code that no case reaches is never accepted; the commit that proved the file lists it as open.
- **Save file B over the common code (bank 2).** The game writes its save file B (`$6880`-`$6DA1`) over the first
  `$112` bytes of the common code's copy in RAM and copies the code again at the next level load
  ([CURIOSITIES.md](CURIOSITIES.md), C213). The proof used to refuse every recorded call made in a frame after such
  a write; since Dec 24 it refuses one only when the call runs a changed byte, so the recorded calls of the save
  routines made after file B is written are compared like any other. None runs a changed byte.
- **States with save bytes written in (bank 2).** The repair of a damaged save file, a save of the second or third
  slot, the second quest's credits line and a name that starts the second quest are proven from states with
  those bytes written in (the commit of each file lists them). The damaged files are what a save cut by power off
  or a weak battery leaves; no recorded game has one.

## Documents

- [CURIOSITIES.md](CURIOSITIES.md): quirks, bugs and oddities of the game, each checked against the code and, where
  possible, in real play.
- [RAFT-SKIP.md](RAFT-SKIP.md): the raft skip into Dungeon 4, explained step by step with the C.

# Triforce v2 architecture and module contracts

Design: `triforce-v2-design.md` (kept outside the repo; decisions that change it go in `docs/decisions.md`).
This file lists the module boundaries and the interfaces between them.

```mermaid
flowchart LR
    PPO[Python: ppo / train / evaluate / runner<br/>PPO update, GAE, drivers] -->|Policy weights, rollout/play calls| POOL[triforce._native.EnvPool<br/>crates/triforce-py]
    POOL --> PL[pool::Pool<br/>env threads, auto-reset, render, events]
    PL --> TE[pool::zelda TrainEnv / EvalEnv / ChainRunEnv]
    TE --> ENV[env::SpecialistEnv / ChainEnv<br/>rewards, end conditions, observation]
    SPEC[env::SpecialistConfig<br/>specialists/*.yaml] --> ENV
    ENV --> SES[zelda::Session<br/>Executor, GameView, Change, ActionMask]
    SES --> CORE[zcore::ZCore<br/>NES core, MachineState]
    POOL -->|rollout buffers, events, plays| PPO
    PL --> POL[policy::Policy<br/>in-pool forward pass, keyed noise]
    SES --> GAME[triforce._native.Game<br/>play CLI, entry_states, tests]
```

## Crates and Python modules

| Crate / module | Owns |
|---|---|
| `crates/zcore` | Zelda-only NES core (MMC1), cut down from TetaNES (`UPSTREAM.md`), hardware timing. `machine.rs`: `Rom::from_ines`, `ZCore` (`power_on`, `reset` (the console's RESET button), `run_frame(buttons, render)` (controller 2 idle) and `run_frame_pads(buttons, buttons2, render)` (both pads set every frame), `pixels`/`rgb`, `ram`/`prg_ram`, `poke`, `snapshot`/`restore` of a `Copy` `MachineState`). `state_file.rs`: `TFZSTATE` `.state` files (version 7: opaque sections beside the machine, version 6 still read; "State files" below; the session's side, the watch's section, is `crates/zelda/src/state_file.rs`); gzip (legacy stable-retro) files raise `StateFormatError`. `units.rs`, `units/`: Zelda's own code as generated Rust, what plays by default ("What plays a frame" below). |
| `crates/units` | Writes `crates/zcore/src/units/` from the ROM and the labels of `zelda-asm` (`cargo run --release -p units -- write`; `write-each` for the proof). No dependency on `zcore`. |
| `crates/zelda` | Game model and session, ported from the old Python stack: `vars`/`tables` (RAM variables, game data), `enums.rs` (object ids and `ObjectClass`, the one classifier), `game.rs` (`GameView`: Link, enemies, items, projectiles, hazards), `room`/`room_state`/`tiles` (wavefront, doors, tile grid), `actions.rs` (`Action`, `ActionMask`, `compute_action_mask`), `executor.rs` (option executor: timed options, interrupts, uncontrollable skip), `blocks.rs` (shield collisions), `change.rs` + `ledger.rs` (`Change`, look-ahead `FutureCreditLedger`), `cheats.rs`, `room_entry.rs`, `game_map.rs` (`game.yaml`/`routes.yaml`), `objectives.rs` (`GameCompletion`), `hearts.rs`, `linger.rs`, `visits.rs`, `session.rs` (`Session`). `wand.rs`: the wand and the book, a 100% run's item no action kind names yet (the swing, the magic shot's course and forecast, the book's fire, what each hurts), played by `Executor::execute_wand` / `Session::swing_wand` and credited by the look-ahead and the ledger (tests `wand.rs`, `wand_damage.rs`, `attacks.rs`). The `Nes` trait (`nes.rs`) abstracts the core so tests can run on zcore or a scripted double. `graphics/` (the video's): rooms, tile maps, palettes, monsters' spawn places and sprite draws decoded from the ROM without the emulator, proven against it by `tests/room_graphics.rs`, `room_monsters.rs`, `room_sprites.rs`. |
| `crates/env` | `config.rs` (`SpecialistConfig`, `GameData`, cross-file validation), `rewards.rs` + `critic.rs`, `end_conditions.rs`, `observation.rs` (`ObservationBuilder`, schema v2), `objective.rs`, `start_states.rs`, `curriculum.rs`, `specialist_env.rs` (`SpecialistEnv`), `chain.rs` (`ChainEnv`, `Route`, `RoomRecord`, `RunResult`), `explore.rs` (`Explorer`, `AcceptSpec`). |
| `crates/pool` | Generic threaded `Pool<E: PoolEnv>` (`pool.rs`), buffer layout (`layout.rs`), frame pacing/render control (`control.rs`); `zelda/` holds the Train/Eval/ChainRun envs and pool events. |
| `crates/triforce-py` | `triforce._native` (PyO3): `Game`, `GameState`, `Change`, `Snapshot`, `Env`, `EnvPool` + `TrainTask`/`EvalTask`/`ChainTask`, `Policy`, `keyed_noise`, `SpecialistConfig`, `CurriculumSpec`, `Explorer`/`AcceptSpec`/`explore_states`, `Replay`/`ReplayPlayer`/`replay_verify|stitch|truncate`, `ReplayFeed`/`ReplayScreen`, `route_steps`, `routes`, `route_alternates`, `game_rooms`, `families`, `specialist_for`, `paths`, `OBS_SPEC` and other constants, exception types. |
| `crates/movie` | `TFMOVIE` input movies and `TFGOLDEN` per-frame digests. |
| `crates/replay` | `TFREPLAY` recordings: the format (`format.rs`), `Recorder`, the reader `Replay`, `stitch`/`truncate` (`edit.rs`) and, with feature `zcore`, `Player`/`verify` (playback on the emulator alone; `Player::mark`/`restore_mark` to come back to a frame played). No dependency on `zelda` or `env`. |
| `crates/theater` | Replays for watching: `queues.rs` (`Queues`: `success`/`stuck`/`died`/`random` first-in-first-out and `best`, the top runs seen), `feed.rs` (`Feed`: the background thread that files every finished run of a `Producer` and pauses it while nothing is wanted), `screen.rs` (`Screen`: one thread per cell playing a replay at a frame rate, one cell heard), `speaker.rs` (`Ring`, `Speaker`: the sound device, `cpal`), `overlay.rs` (the controller drawn into a frame). Knows replays and the emulator only. |
| `crates/policy` | `Policy`: the network's Rust copy that acts inside the pool (forward pass, masked heads, keyed Gumbel noise `noise.rs`). |
| `crates/tools` | The `tf` CLI (below). |
| `triforce/` (Python) | `ppo.py`, `rollout_buffer.py`, `metrics.py`, `model.py`, `train.py`, `evaluate.py`, `runner.py`, `replay.py`, `golden.py`, `provenance.py`, `run.py`, `cli.py`, `play.py`, `play_grid.py`, `play_view.py`, `video.py`, `explore.py`, `entry_states.py`, `chain_hp.py`, `heart_value.py`, `events.py`, `registry.py`, `plr.py`, `best_of_n.py`, `eval_batch.py`, `select_checkpoint.py`, `jobqueue.py` / `job.py` / `jobs.py` (the job queue, `triforce job`), `runplan.py` / `runplan_cli.py` (the run plan, `triforce plan`; Dec 8), `testlog.py` (the test suites' timing logs, `triforce test-times`), `inputs.py` (a task's declared inputs, each checked before a run starts) and `build.py` (the sources the built module was built from), round 40; `visit_index.py` (a set's visits that qualify as demonstrations, and the mined demonstrations: `docs/lab.md` "Mined demonstrations"; 2.0.5.0) and `demo_rewrite.py` (`python -m triforce.demo_rewrite scan|rewalk|finish|status`: the demonstration rewrite, every swing judged by `zelda::swing_check` and every bomb followed by `zelda::bomb_check`, the visits with a wrong swing, a missed bomb or a bomb spoiled by a swing rewalked by the student through the aids, a demos snapshot with its manifest; `docs/demo-rewrite.md`, 2.0.5.1); thin `observation.py` (gym space from `OBS_SPEC`), `actions.py` (`Action`, `ActionMask` flat-mask view), `zelda_enums.py` (`ActionKind`, `Direction`, `MapLocation`), `specialist.py`, `paths.py` (`STATES_DIR`, `TRAJECTORIES_DIR`). |

## Processes and threads

Everything runs in one process. Each env owns its own `ZCore`; `Pool` pins envs round-robin to persistent OS
threads and steps them without the GIL. The agent acts inside the pool (`docs/rust-actor.md`): each worker picks its
envs' actions with the Rust copy of the network (`crates/policy`, one per specialist; `ZeldaPolicy.to_native()`),
by its act mode (`docs/rust-actor.md` "Act modes": `sample`, `argmax`, or a rule over the joint distribution such
as `floor:0.03`, optionally another for low health, `+low:H:MODE`, read from Link's hearts before each decision, and
foresight, `+guard:K` / `+plan:K:S[:R]`: the decision's action tried in the emulator first (`Session::trial`) and
replaced by the next of K when it would lose health; every draw uses Gumbel noise keyed to (episode job,
decision)). A trial judges an action on at least `MIN_TRIAL_FRAMES` (4) frames: a shorter one (WAIT 0 is 1 frame,
WAIT D 0 2) is followed by frames of no buttons up to it, and what they cost counts as its (the lead's decision,
2.0.2.0), for the guard and the planner as for the hit head's `--try-others` labels. The job is an eval job's or
chain run's seed, or a per-episode key in training, so an episode plays the
same on any env or thread.
Training makes one `rollout(policies, T, buffers)` call per rollout: every env steps `T` decisions and the buffers
get, per env, the `T + 1` observations, the actions, the Rust policy's log-prob/entropy/value, rewards, frames,
episode starts and bootstrap values. Evaluation, chains and the watch player's simulations call `play(policies)`:
every env acts
on its own until its jobs run out (`active`, `wait_idle`); with `record='actions'` each finished episode comes
back from `poll_plays()` (actions, per-decision log-prob/entropy/value, optionally the observations), and a pool
built with `record=` reports every finished run as a `replay` event (Replays, below). Envs auto-reset after a
terminal step; terminal infos, eval records,
chain results and room-change events come from `poll_events()`. Env `i` seeds a `ChaCha8Rng` from `(seed, i)`
(seeds < 2**63). A usage error of an actor or planner fails the call, not the env; a `rollout` with no active env is
an error; rollout buffers must be C-contiguous and only known keys are accepted. `close` (or Ctrl-C) stops a
rollout before its next step and a searched rollout between simulations.
Rendering (full 256×240) is off by default and toggled per env with `set_render`; `frame(env, since)` copies the
latest frame. Tools and tests that need a single game use `triforce._native.Game`.

## Core

| Item | Contract |
|---|---|
| `zcore::ZCore` | One NES. `run_frame(buttons, render)` runs one frame with the raw NES button byte; with `render=false` no pixels are written but timing is identical. `ram()` 2 KiB, `prg_ram()` 8 KiB; `poke` only `$0000-$07FF`/`$6000-$7FFF`. `reset()` presses RESET between two frames (a soft reset: CPU RAM and battery RAM kept, the CPU at the reset vector, the PPU's control, mask and latch and the APU's channels cleared; Nov 25, `emu-zelda.py --reset`; `crates/zcore/tests/machine.rs` `reset_keeps_ram_and_restarts_the_game_as_the_console_does`). |
| `zelda::actions` | `ACTION_SCHEMA_VERSION` (4); `ActionKind` = MOVE, WAIT, SWORD, BEAMS, BOMB, BOOMERANG, ARROW, CLIP, RECORDER, FOOD, CANDLE (head indices 0-10; round 24 added the last three after CLIP, every older index kept); `DIRECTIONS` (N,S,W,E,NW,NE,SW,SE); `DURATIONS` (MOVE's: 4,8,16,32) and `WAIT_DURATIONS` (WAIT's: 0,4,8,16; `durations(kind)`, `duration_index(kind, d)`: the one duration head indexes the kind's own lengths). `Action` with index conversion and text parsing (`MOVE N 16`, `WAIT W 0`, `CLIP W`: CLIP is directional, cardinal, untimed; WAIT is cardinal and timed, and `WAIT 8` without a direction is a plain WAIT that `Session::act` plays and reports as the WAIT toward Link's facing, `Action::resolved`; `RECORDER` takes no direction and no duration; `FOOD W`, `CANDLE N` are cardinal, untimed). `ActionMask` with `kind[K]`, `direction[K,8]`, `duration[K,4]`; flat form bool[`MASK_SIZE`=143] = K + K·8 + K·4 (K = 11). A kind whose direction (or duration) row is all False doesn't use that head. Python `triforce.actions` keeps `Action`/`parse`/index helpers (`durations`, `WAIT_DURATIONS`) and a read-only `ActionMask.from_flat`. Schema 4 (2.0.2.0) gave WAIT its direction and shifted its lengths down from 4,8,16,32; a schema 3 network (every 2.0.1.x) is refused, not converted. |
| `zelda::executor` | `Executor::execute(action, state) -> OptionResult(frames, interrupt, control_frames, projectile_blocks, clip, menu_frames)`; blocks count confirmed shield collisions in executed frames, including attack/settling/uncontrollable frames. Attacks are played with the controller alone ("Attacks by buttons" below): no memory is written; an attack the buttons can't make from the state presses nothing. An attack press the game didn't read (a lag frame) is held one more frame. A BOMB, BOOMERANG, ARROW, RECORDER, FOOD or CANDLE whose item isn't the selected one first chooses it on the item sub-screen; those frames are `menu_frames` (inside `frames`). RECORDER then presses B and waits out the tune's freeze (`FluteTimer` `$3C`, 151 frames without a play update after the press: also `menu_frames`; "Item kinds" below). A CLIP runs the grid-point skip macro ("Grid-point skip" below; MOVE never does); `clip` reports its `ClipOutcome`. |
| `zelda::Session` | `load(state, LoadOptions { randomize_rng, fresh_room, controllable, overrides }, rng)`; `randomize_rng` writes a natural RNG state and the spawn draws right after the restore ("Randomness at a start" below), `rng_phase()` reports the phase, `write_rng(phase)` writes one at the current frame (a chain checkpoint's redraw); controllable curriculum frames are not advanced before the first action; normal entries gain control through their transition. `act(action) -> Change`; `state()`, `mask()`, `snapshot()`/`restore()` (restore sets `steps`/`total_frames` from the snapshot and clears the look-ahead ledger; `checkpoint()`/`resume()` also keep the frame counter and the ledger), `set_render`, `set_frame_sink`, `capture_pre_entry`/`last_pre_entry`, `set_disabled_kinds`, `set_clips` (both recompute the mask when they change). `just_exited_cave` is set on any cave or dungeon mouth (live entries and loaded states alike) and clears when Link's tile changes. Python: `triforce._native.Game` (`set_clips(enabled)`, `skip_available(direction)`, `Change.clip`). |
| `zelda::Change` | previous/current `GameView`, action, frames, menu_frames, interrupt, health lost/gained, enemies hit/stunned, items gained, changed location, gained triforce, action mask, executed projectile blocks, the skip's `clip` outcome; `observed.enemies_killed`: slots whose monster died in the step, counted by the game's `RoomKills` or not (a Vire's Red Keese, Gleeok's heads), which restart the room-stall count. `frames` are the frames that count against the action: the option's minus its paused or frozen frames (`menu_frames`: the item sub-screen, the recorder's tune). Discounting (`StepInfo.frames`, the pool's `Outcome.frames`, `rollout_buffer.py`), the frame penalty, the observation's history `frames`, heart timers and linger use `frames`; counts of frames played (`Session.total_frames`, `episode_frames`, visits, chain records, the pool's emulated frames, replays) add `menu_frames` back (`StepInfo.menu_frames`, Python `Change.menu_frames`, info `menu_frames`). Look-ahead credit via `FutureCreditLedger` does not add simulated blocks; a weapon that finishes drops its unused predictions; the look-ahead keeps the action's last rendered frame (`Game.screen()` works right after it). |
| `triforce-py/describe.rs`, `play.py` | Text dumps (`Game.describe_state/describe_change`) and the interactive `python -m triforce.play` tool. |

Objects are classified once (`zelda::enums::ObjectClass::of`, from the game's `Obj_Update` jump table) and
`GameView`, the executor's interrupts, `room_state` and the observation share it: `enemies` are monsters only;
`projectiles` are monster shots ($53–$5C); `hazards` hold boulders and the boulder generator ($20/$1F), traps
($49/$4A), Bubbles ($2B–$2D), standing fire ($40) and Gleeok's flying heads ($46), which hurt but can't be hurt
and are not fight targets; people, dropped items and tile objects are in none of the lists. The observation's
"hurts on touch" flag follows the classifier; HP, stun and killable are monster-only. The executor interrupts on
anything that can hurt Link except standing fire and the boulder generator. A slot that empties because a hazard
destroyed itself or a Zora dived is not a kill. Gleeok (Nov 12, `zelda::game::gleeok_heads`): his neck base in
slot 1 never dies, so `GameView` files it under `hazards` and the observation marks it not killable; his attached
heads have no slot of their own (slots 2–6 are type 0), so `GameView` and the observation add one enemy per living
neck (id $42, slot 2 + neck) at the head's neck-array position, with slot 5's shared HP; a hit on that HP is
credited once.

The action mask (`zelda::actions::compute_action_mask`) offers only what the game would do. An attack is legal
only where the game would start the weapon (Link's state allows it: 0, or the `$31` tail of an item-use or catch
pose, six frames after a caught boomerang, which the executor waits out before the press, FableNoops, Nov 28; the
weapon's slot is free, the sword isn't
blocked: `$4C`/`$52E` mask SWORD and BEAMS) and the buttons can make that strike from where Link stands
(`GameView::attack_directions(kind)`, `sword_directions()`; `zelda::attack::plan`, below). A B item (BOMB, BOOMERANG,
ARROW, RECORDER, FOOD, CANDLE) that isn't the selected item also needs the item sub-screen to open
(`zelda::submenu::can_open`: a play mode, not paused, no flute tune or candle brightening).
Facing W or E where the game deletes a sword shot at once after its sound (its corner `$10` ahead of Link below
`$14` or at `$EC` and up, asm:SwordShot_SetUpWithState: a dungeon's W column facing W), the swing is offered as
SWORD that way, not BEAMS (2.0.4.0, W7: `zelda::beams::shot_dropped`; `crates/env/tests/efficacy.rs` checks it
against the emulator). **The efficacy mask** (2.0.4.0, O4, the owner, Dec 8; `zelda::efficacy`, applied by the env
as `ItemsConfig::efficacy_rules`, mask reason `efficacy`): BOMB and BOOMERANG, and with them the item-screen trip
to them, are offered only while a live monster in the room can be hurt or stunned by them (a table by type from
the game's code; a type it doesn't settle stays offered), BOOMERANG also while a dropped item lies for it to fetch
(never the room item, nor a fenced clock: the fence keeps the boomerang off it); BOMB also while the room's bomb wall
or rock wall is shut, in a `bomb_weapon` boss room and when a bomb is offered on demand. The big Digdogger takes the
bomb from Link's entry (laid before the recorder).
The 10th kill's bomb holds only through the table: a bomb that hurts nothing makes no kill.
MOVE follows `GameView::can_link_move` (asm:Walker_Move), and so does the wavefront target's descent. In a dungeon's
outer border band (in a dungeon room only its doorways reach it), asm:Link_FilterInput keeps only the input on Link's
facing's axis. A press across it is not offered there, off the grid too (`zelda::attack::direction_dropped`; Rooms49,
Nov 26: before this, one step into 1:0x22's E doorway MOVE S was legal, moved nothing, the target pointed S, and the
rooms teacher pressed it for a chain's 2000 steps).
While a Like-Like holds Link (asm:IsLinkParalyzed `$512`, `GameView::link_held`) the game discards every direction:
no MOVE is offered then, not even the all-four fallback of a state with no legal step; WAIT and the strikes in his
facing stay, and the sword frees him (Wizz50, Nov 27: inside the hold no shot or touch reaches Link, and
gen1-others/s1r4 pressed a no-op MOVE there for a chain's 2000 steps in 39 of 100 Dungeon 6 runs).
No CLIP either in a hold (`clips::skip_target`; Noops52, Nov 27: CLIP N was pressed 33 times in 9:0x51's hold, to
death).
While Link's shove (knockback) runs (asm:ObjShoveDir `$C0` set) the game reads no direction (asm:Link_HandleInput)
while A and B still work: the mask offers the attacks it otherwise would and exactly one MOVE, in the shove's
direction, with the duration whose ordinary walk (1.5 pixels a frame) is closest to the pixels the shove will still
carry him (`GameView::link_shove`: asm:ObjShoveDistance `$D3`, 4 a frame, stopped on a grid point facing an
unwalkable tile, at a room bound, or shoved up under a person's line below Y `$8E`, asm:Shove_MovePixels;
`actions::shove_duration`: the whole `$20` is a MOVE 16),
and no WAIT; the executor plays that MOVE until the shove ends (`Executor::run_shove`, below). The owner's rule for
this model (Nov 27): a WAIT that carried Link 32 pixels would teach that WAIT moves him; the MOVE's outcome is what a
MOVE's normally is. A route's vetoed doorway takes nothing from it (the shove stops at the room bound). Since schema 11
the observation says where the shove lands and its frames left (`link` `shove_land_dx`, `shove_land_dy`,
`shove_frames`: `GameView::link_shove_landing`, the same walk; `docs/observation-2.0.2.0.md`).
`GameView::can_link_move` also follows the game where it once offered a MOVE that did nothing (Noops52, Nov 27, from
Noop51's census of 544 runs): no MOVE N past a person's line (`Y` < `$8E`) while object slot 1 holds the Grumble
Goriya (`$36`) or a dungeon person (`$4B`-`$52`), in a dungeon as in a cave (asm:Walker_Move,
asm:Person_BlockLinkMovingUp; 9:0x06), but in the room's N doorway or at its mouth with the door letting him through,
where asm:Doorway_CheckLink sets the move up again (7:0x28 left N past the Grumble; in the doorway with `DoorwayDir`
another way, come in by the N door, its narrow span Y `$3D`-`$5B` does it, FableNoops, Nov 28); no step onto a ladder
crossing without an object slot for the ladder (asm:Obj_FindEmptyMonsterSlot; 7:0x18 with eleven objects); off the
grid, a press past a dungeon room bound only through a doorway that lets him or with the ladder out
(asm:Ladder_CheckAndDraw sets the move again: 4:0x21's ladder clip N; the bounds are tested at any offset,
asm:Walker_Move@CheckBoundary; 8:0x6e below its bombable wall), where a press across his line counts as the move it
makes along it (asm:Link_ModifyDirOnGridLine: back to the grid point he left while under 4 pixels out, else on in his
facing; FableNoops, Nov 28: MOVE E/W there moved nothing). Held on, that press turns him on the grid point it carries
him to and is tested there like any press on the grid (asm:Walker_CheckTileCollision), so since 2.0.2.0 it is offered
only where its direction is open from that grid point (`GameView::can_link_move_at` from the point; outside a doorway
and with no ladder out; Inspect817, Nov 28: MOVE W was offered 3 pixels off the grid where the game walks Link back N
to a grid point with a wall W of it), and the pushes the mask adds (a push block, the secret Armos and gravestone) are
judged from that grid point too (`GameView::press_point`). WAIT (action schema 4) is offered toward Link's facing
always (a plain WAIT: nothing pressed) and toward each other cardinal where one frame of it is a turn the game takes
and nothing more (`actions::wait_turns`: `attack::step`'s frame leaves Link facing it and in no doorway, so not off
the grid across his line, which walks him on or back and is the grid-point skip's priming press; none in a doorway,
where a press across walks him along it and a turn back can take him out of it or, on the screen edge, out of the
room; not dropped by asm:Link_FilterInput, not in a Like-Like's hold; neither leaving the room, entering a doorway
nor opening a door; no ladder laid where the frame ends, `GameView::lays_ladder`; and no overworld Armos or gravestone
square ahead, `GameView::presses_statue`, which one frame wakes or opens, asm:Spawn_CheckTouchedArmosOrGravestone). The
executor presses that direction on the WAIT's first frame (Link turns, and moves a pixel or two where the way is
open), then nothing for its duration, then the closing frame every action but a MOVE keeps: WAIT D 0 is 2 frames,
a plain WAIT 0 one. The dock macro's WAIT is the one toward his facing. A secret Armos's statue push
(`GameView::is_secret_armos_direction`) is offered only where the game would make the Armos: a free object slot
whose `ObjUninitialized` (`$492`) is set, and no object or empty initialized slot on the statue's square (the Armos
fading in for `$3F` frames: a press makes nothing, asm:Spawn_CheckTouchedArmosOrGravestone; 0:0x34, about ten a
run). On a dock-warp step the dock masks wait out a shove (`Session` mask: the shove's MOVE is what runs).

Frames where Link can't act are the executor's, not a decision's (Noops52, Nov 27). The boomerang's catch pose
(Link's state `$20` one frame, `$21` six: asm:Walker_Move@SetMovingDir zeroes his move, asm:Link_HandleInput refuses
A and B) is played inside the running MOVE or WAIT and not counted (a MOVE N or WAIT N runs N frames and the pose's
7, or 8 when its `$20` lasts a lag frame longer; a MOVE holds its direction through it, so Link still turns), and
`skip_uncontrollable` never hands out a decision in it, nor after a catch on the closing frame of no buttons an
attack, a WAIT or a CLIP keeps (the pose is skipped after it; Noops52's first branch census still handed out 105
decisions there, in 259,325). The decision after it comes in the pose's `$31` tail (six frames: Link walks, A and B
are still refused): there the mask offers the attacks as well, and `run_attack` waits the tail out before its press
(FableNoops, Nov 28: masked, a catch held back the sword for up to six frames, past a MOVE 4). A
MOVE (or WAIT) decided while Link is shoved is `Executor::run_shove`: its frames are the shove's, with nothing pressed
(the held bits would stay in `ObjInputDir`, where the ladder, a push block's timer and a gravestone read them: Review46),
it ends on the frame `ObjShoveDir` is cleared (asm:Shove_Reset), with no closing frame, so the next decision is Link's
first free frame and sees where he landed (`$20` pixels: a validation frame, eight of 4 pixels, the clearing frame).
A MOVE after which only the catch pose was waited out keeps no closing frame either (it ends in the `$31` tail). A
halt that lets go
for one frame only (Ganon's entrance, `$40` -> 0 -> `$40`) is no control: after a halt `skip_uncontrollable` looks one
frame ahead (emulated and undone, `halts_next_frame`) and goes on skipping when Link is halted again. Not changed: the
opening of a key door (`TriggeredDoorCmd` `$54` 6, then 7, Link's `ObjTimer` `$20`, asm:Door_TouchKey) blocks only
the press into that door (asm:Door_Touch_BlockWhileTimer, until the door's bit lands in `CurOpenedDoors` about nine
frames later; nothing in Link's own update reads the door command, asm:Link_Update); Link is not frozen: from the
frame after the key is spent (30 doors of 30 runs), a step along the wall moved him on its first frame at all 30, back
from the door wherever that way is open (16), and A swung the sword on its first frame at 29 (the 30th's sword was
blocked by a Bubble, `$4C`); the press into the door went through on frame 9 or 10. The 2-frame wall stop into the
opening door stays a MOVE the network may choose.

### Item kinds: RECORDER, FOOD, CANDLE (round 24, version 1.4.2.0)

Three B items, each chosen on the real sub-screen by buttons (slots 5, 6 and 4) and used with B like a bomb; no
memory is written (decisions 2026-11-14 "Three item kinds and the model conversion"):

- **RECORDER** (no direction, no duration). Offered where `actions::recorder_wanted`: a dungeon room in play that
  holds a big Digdogger (`$38`/`$39`) and hasn't heard the recorder since Link came in (`FluteUsedState` `$51B` = 0),
  with the recorder held (`$65C`), no tune playing, the sub-screen able to open (or the recorder selected) and B
  surviving Link's facing's border band (no turn: in a doorway it isn't offered). The executor selects it, presses
  B and waits while `FluteTimer` runs: the big one starts its shrink inside the freeze and splits on the first play
  frame (B+152, scout D5Boss); the 151 frames without a play update are `menu_frames` (no input, no movement, no
  hit: only the NMI's frame timers run, so a bomb's fuse burns meanwhile). On the overworld it summons the
  whirlwind or drains 0x42's pond: there only a route step offers it (round 26, "The leg to Dungeon 7" below).
- **FOOD** `<N|S|W|E>`: the bait in slot `$0F`, `$10` px ahead of Link once he faces the direction (one turn
  frame, as BOMB). Offered with the food held, slot `$0F` empty (no boomerang out, no bait down) and (round 26) a
  Grumble waiting for it (`actions::food_wanted`: slot 1 type `$36` in its state 1, its text typed); never used up.
  While placed food lies (slot `$0F`'s state bit 7, `actions::food_lies`) BOOMERANG is not offered: the throw would
  take the food away (asm:Boomerang_Wield). Nor in a game.yaml `no_boomerang` room (2.0.3.0, the owner, Dec 4: 7:0x0d,
  "red candle is the right secondary weapon"; `GameMap::no_boomerang`): it would fetch a lying clock.
- **The clock fence** (2.0.3.0, the owner, Dec 4, on 7:0x0d: "Fence it"; `zelda::game::CLOCK_FENCE`,
  `actions::fence_clocks`). While a Wallmaster is still to come (`game::wallmaster_to_come`: out or waiting in the
  wall, not dying), Link keeps out of every place he or his sword could take a lying clock from: Link's corner minus
  the clock's within X −19..+19, Y −24..+19 (asm:Item_TryTake's box, |X| < 9 and |Y + 3| < 9, from Link's corner or
  the sword's, which asm:Sword_LinkToWeaponOffsetsX/Y puts at X −11..+11, Y −14..+13 from his over a swing's
  states). No MOVE whose next frame's walk enters it (or goes deeper into one he stands in; `game::fence_blocks`,
  `game::walk_way`), no SWORD or BEAMS whose swing would take it (`game::swing_takes`, a turn's step or two
  included) and no BOOMERANG or ARROW whose flight line crosses it (`game::flight_takes`; the boomerang's return is
  not judged) is offered; the executor ends a MOVE at its edge; the observation's grid reads its tiles as walls
  (`tiles::build_grid`, `game::clock_fence_tiles`) and the objective's path search goes round them (round 26's
  `clock_is_a_trap`, now the fence's tiles). A shove still carries him in ("The bubble shove is fine"). After the last
  Wallmaster the clock is an ordinary drop.
- **CANDLE** `<N|S|W|E>`: a fire in slot `$10`/`$11` ahead of Link that moves on 16 px and stands (about 94
  frames). Offered with a candle held, a free fire slot and, blue, no fire yet in this room (`HasUsedCandle` `$513`).

Every family has them off: `items: {recorder: true, food: true, candle: true}` (`env::config::ItemsConfig`, default
false) turns one on. `penalty-attack-miss` charges none of them (CANDLE's fire hits later, like a bomb); no
look-ahead or other critic term was added. The observation spells their mask bits out (`link`'s
`recorder_usable`, `food_usable`, `candle_usable`), as `bomb_usable` and `clip_usable_*` do: whether the room heard
the recorder or a blue candle's fire was used, and the family's switch, are visible nowhere else.

**The split swing** (action schema 5, docs/split-swing-design.md): `items: {split_swing: true}` (`ItemsConfig`,
default false and not written then) has `SpecialistEnv` and chains turn on `Session::set_split_swings` for the acting
family, so the mask offers `SWORD d SPLIT` and `BEAMS d SPLIT` where `zelda::split::allow_splits` finds the turn
safe; off, every mask is bit for bit today's. The critic pays a split `reward.split_one_side` (default
`critic::SPLIT_ONE_SIDE`, 0.85) of the plain swing's V for one side hit and `reward.split_both` (default 1.7) for both
(V: `reward-beam-hit`'s 0.5 when that branch pays, else `reward-hit`'s 0.25; decayed once for the step):
`reward-split-swing-hit` inside the clamp, `reward-split-swing-second` (the rest of the two-sided total) outside it;
no side hit is the plain miss. A predicted beam hit counts for the side the beam left toward
(`Change::split_sides_hit`), so its take-back removes that side. `reward-beam-timed`, `BeamStats::shots_lined` and
`penalty-exposed-attack` read the beam's way (`beams::shot_direction`: the action's direction, the opposite when
the turn never landed by frame 12). `history` sets `duration_1` beside `kind_SWORD`/`kind_BEAMS` for a split.

**Swings by their damage** (docs/wand-swing-study.md 5; off in every `d3first` task): `reward: {swing_damage: 0.0625,
burn_in_reach: 1}` pays SWORD, BEAMS and the wand's swings by the health they take, a full hit 0.25 with any sword, four
times that where a boss can be hurt (Patra once her children are gone), never decayed there or with a worm
(`env::swing_pay`: `reward-swing-damage`, outside the clamp, not halved by a hit), in place of `reward-hit` and the
beam's, the split's, the boss's and the split child's hit terms; other weapons pay as before, and a monster that leaves
by itself pays nothing. The env then has its session count by damage (`Session::set_count_by_damage`): `Change::count`
splits the step's hits into the swing's own and the other weapons', a kill counts all the health that was left, and each
swing's shot and fire keep an account in the ledger (`Prediction::swing`), whatever the look-ahead covers, settled when
both are over (`reward-swing-settled`, `penalty-swing-settled`), scaled up by the discount since. `burn_in_reach` is
what a burn on a monster within the blade's reach from where Link fired costs, in blade hits; it has no default. A task
that leaves it out, or that also pays `beam_kill_reward`, `beam_timed_reward`, `beam_unfired_penalty`, `orbiter_hit` or
`clump_spot.kill`, is refused. With `swing_damage_with_rod: true` (the 100% tasks) all of this, and `decay_beyond_health`
with it, holds only in an episode, or a chain's room, that starts with the magic rod held
(`SpecialistConfig::pays_by_damage`); elsewhere the task pays as if it named neither, by those terms, which it may then
name. `Session::swing_wand` plays the wand by itself or with the sword outside the mask's rules:
the studies' control.

**The magic wand in the swing** (100% alone; docs/wand-action.md): `items: {wand: true}` (default false and not written
then; needs `reward.swing_damage`) offers SWORD's and BEAMS' third-head forms WAND and WAND-SPLIT, A and B on one frame
(`Session::set_wand_forms`, `zelda::wand::allow_forms`; every refusal named, `wand::refusal`); while a Bubble's touch
blocks the sword they are offered without the plain forms and swing the wand alone. The task's observations have two more
keys, `wand` and `entity_wand` (`env::wand_obs`, after `OBS_SPEC`'s), and its files are written under action schema 6 and
observation schema 15; every other task keeps 5 and 14, its keys, masks and bytes. A chain has the keys as soon as one of
its families offers the wand (`EnvPool.wand`), and serves its networks on a queue of that layout
(`nets.serve.default_server(wand)`).

BOMB follows the acting family's `items: {bombs: MODE}` (`env::config::BombUse`, the owner Nov 11; in `SpecialistEnv` and
chains, recomputed every step): `never`; `tenth`, only for the 10th damage-free kill (`$50` HelpDropCount = 9: a
bomb kill then arms a forced drop of 4 bombs, `asm:Damage_KillMonster`); `required`, in game.yaml `requires_bombs`
rooms and the 10th kill; `free`, wherever Link holds more bombs of his own than the route's bomb reserve (routes.yaml
`bomb_reserve`, `GameCompletion::bomb_reserve`: 6 from Dungeon 3's entrance, 2 from Dungeon 4's, 3 from Dungeon
7's; 0 on the steps of the fights the bombs are kept for: 3:0x5b's last pass, Manhandla, the Olive Garden,
Digdogger, Dungeon 7's Aquamentus), at the wall of a `requires_bombs` room whatever he holds, in Dodongo's room
(`requires_bombs`, no wall) always, and the 10th kill (whatever the reserve). Families: `free` goriya, darknut,
moldorm, boss-dodongo, boss-manhandla, boss-digdogger, vire; `required` ow-tektite, ow-octorok, trap-room,
stalfos-keese-gel, gibdo, dodongo-crossing; `never` boss-gleeok; `tenth` the rest.

**BOMB kept to the wall** (`ItemsConfig::bomb_targets`, `Session::set_bomb_targets`; round 22): BOMB only where the
bomb lands in reach of what the objective leaves through (`zelda::objectives::route_bomb_targets`: the intact bomb
wall of the route's exit, 0x2c's and 0x67's rock walls; nothing while the objective fights first or leaves another
way; `zelda::bombs::landing`, `BombTarget::in_reach`: a dungeon wall within `$18` px of its hotspot, a rock wall
within `$10`) and, since round 23, not while one of Link's bombs (slot `$10`/`$11` in state `$11`-`$14`,
`zelda::bombs::live_bombs`) already lies in reach of that wall: the wall test comes once, when that bomb's blast ends
(`asm:Bomb_TryOpenWall`), so a second bomb only spends a bomb (`BombTarget::awaits_bomb`). It holds in a
`requires_bombs` room, in every mode but `never`:

- for a `required` family (round 22);
- for a `free` family while Link holds no more bombs of his own than the reserve, in a room whose bomb is for a wall
  (`zelda::cheats::bomb_opens`), the wall open or shut (round 26: the reserve means the same inside a bomb-wall room
  as outside; before, such a room was free ground whatever the reserve);
- for every family while the cheat ledger holds a granted bomb there (`CheatLedger::granted`; round 26, decisions
  2026-11-17 "A granted bomb opens the wall and does nothing else") or offers one on demand (2.0.2.0,
  `ItemsConfig::on_demand`, "Cheated items" below): a cheated bomb opens the wall and does nothing else. Not in the
  `bomb_weapon` rooms (Dodongo's, Manhandla's: the bomb is the weapon, the owner's Nov 8 and Nov 23 rules);
- for a `free` family whose room's bomb budget is spent (2.0.2.0, routes.yaml `bomb_rules: {bomb_budgets}`: at most
  `cap` weapon bombs a visit, counted afresh on every visit, never with `floor` or fewer of Link's own;
  `GameCompletion::bomb_budget` counts the weapon bombs, neither the wall's nor the 10th kill's, judging each bomb
  by where it fell (`bombs::new_bombs`: a weapon bomb laid while the wall's blasts is a weapon bomb); in a room
  without a wall the cap masks BOMB, reason `bomb-cap`, in a wall room it keeps BOMB to the wall, reasons
  `bomb-targets` and `bomb-cap`). The budget's rooms play BOMB as a weapon (`free`, a `never` family's stays
  `never`; a step's own `bombs:` wins, and no budget room's step has one) and its floor as the reserve, the route's
  blanket `wall_only` and `treasure_wall_only` giving way; `fights_only` holds: Second Factor 3:0x59 2/2 (the owner's
  Nov 29 correction of Nov 28's First Factor, 3:0x5b, which keeps no weapon bomb), the Breakfast Room 4:0x32 2/3
  (the owner lowered its floor from 5, Dec 2), Aquamentus 1:0x35 1/3 and 7:0x2a 1/3 (`ItemsConfig::for_room`).
  2.0.5.1 adds the Burn Unit 5:0x66 1/3 with `min_enemies` 2, and one exception to `fights_only` in a budget room:
  while the room's key rides a live monster (object slot 1: a Gibdo, a Stalfos or a Like-Like) the objective is the
  key (TREASURE), and that counts as the room's fight (`GameCompletion::carried_key_fight`), so the Burn Unit's bomb
  is offered from the moment Link comes in. A key lying in the room is no fight, and no other budget room has a
  carried key.

**Bombs need two targets** (2.0.3.0, routes.yaml `bomb_rules: {min_enemies}`; the owner, Dec 4, on the NSU Room
4:0x31 and the Breakfast Room 4:0x32: "Only allow bomb dropping if there are 2+ enemies in the room, not 1 (these
bomb changes do NOT affect the 10th bomb streak)"): in a listed room BOMB is a weapon only while `count` (2 in both)
or more monsters a bomb is for are alive (`zelda::bomb_windows::bomb_worthy_enemies`: out of their cloud, not dying;
no Keese, no Gel: one hit of anything kills them; Bubbles are hazards, never counted). 4:0x31 counts its Vires,
never their Red Keese; 4:0x32 its Like-Likes and Zols. Below the count `GameCompletion::weapon_bombs_off` caps the
mode at `required` (mask reason `required`): the wall the step leaves through and the 10th damage-free kill's bomb
stay offered. The Breakfast Room's budget holds beside it.

The 10th damage-free kill lifts the limits but the cheated bomb's (that bomb pays itself back): a cheated bomb is
not spent on a monster even for a forced drop. The game's own rule comes first (bombs held, a free slot, an enemy or a bomb wall) and BOMB stays legal at an
unopened overworld rock wall. MOVE N at the overworld top edge scrolls; a key works only at the
room bound next to the locked door; a push counts only when Link is aligned with the block and the room is clear;
an opened bomb wall is passable. Off the grid on a cave or dungeon mouth only MOVE S is legal (any other move walks
Link back in). MOVE E past the overworld's right bound (X `$F8`, where a screen wrap or an aborted one leaves Link)
reads the tile under him (no look-ahead at X >= `$F0`), and N/S there read column `$1F` and the bytes after the tile
map (`$67F0` on) as column `$20`, as the game does.

### The leg to Dungeon 7 (round 26; `docs/routes/d7.md` §11; steps 209-247 of `d2first`)

The whirlwind, the shops, the Armos and the pond are no executor macros: the model presses the buttons through its
own actions (MOVE, RECORDER, FOOD), and the rules live in the mask (an action is offered only where and when the
route step wants it) and in the objective (targets, outcomes).

- **Step types** (routes.yaml): `exit: recorder` (0x0b, out of Dungeon 5) and the next step's `entry: recorder`
  (0x45, where the whirlwind sets Link down; `game_map::WHIRLWIND_LANDINGS`, `check_whirlwinds`). Its target is
  Link's own tile on the coming whirlwind's row, the landing room the correct exit; a whirlwind that came and went
  (`zelda::whirlwind::Plan::Missed`) comes again only on a new room entry, so then the room's edges are retreats.
  Until the whirlwind step is played out, no other route step is picked, earlier or later, but the one the whirlwind
  sets Link down on (`GameCompletion::pick_step`). Back in its room from any side it is the whirlwind step again; any
  other room is off the route with the whirlwind's room its target, and the way there ignores the route's own exits
  (`map_objective`: those of Link's progress are the later steps', leading away) and never arrives through the
  target's `wrap_in` side (`GameMap::find_next_rooms`: 0x55's W third, cut off from its dock). Before: d3first's
  missed 0x3f dock warp fell back on 0x2f's step 186 (the take-any cave) or 0x3f-from-S's step 185 (CaveReentry, Dec
  17); a missed 0x55 warp went W through 0x54 into 0x53's step 155, past the meat and the arrows (Inputs2051, Dec 18).
  `waypoint: arrows` / `waypoint: food` on a shop's cave step: buy the cave room's game.yaml `treasure` at its
  `treasure_tile` (the target; `path_costs` keep the path off the other wares' squares, which a walk across buys);
  done once Link holds it (`InvArrow` `$659`, `InvFood` `$65D`), `missed` on leaving the room without it or when the
  shop's flag is set during the visit without it (another ware bought). `waypoint: candle` (7:0x4a's cellar) as the
  bow. game.yaml `entrance: {how: armos|recorder, tile}` is the room's `Secret`: an `exit: cave` there targets the
  Armos statue's W and E stand tiles (tile ± 2 columns), or the pond's shore (`objectives::pond_shore`: its stairs lie
  in the water, out of the path search's reach), until the stairs show, then the stairs.
- **Dock warps** (round 36, `d3first` since 2.0.0.5; round36.md "How the warps are played"): unlike the whirlwind
  above, an executor macro. A step `exit: recorder` in a dock room (`game_map::DOCK_ROOMS`: 0x55, 0x3f) followed by `entry:
  recorder` into its landing (`game_map::dock_landing`: 0x34, 0x31, one row above the level's
  `Whirlwind_PrevRoomIds` stand-in room; `check_whirlwinds` accepts it after a dock room, `objectives::route_entry`
  maps the jump to `recorder`) is a dock-warp step (`GameCompletion::warp` gives `whirlwind::Warp::Dock`;
  `Session::set_warp`, set every step by chain and specialist envs). Its mask (`zelda::session::dock_warp_mask`)
  leaves MOVE S on the dock below its trigger (SWORD S instead while a monster stands on the land below), CLIP N where
  the block clip into the water is legal (`zelda::clips::dock_clip_at`) and Link's X is `clips::DOCK_CLIP_WEST_BOUND`
  (`$1F`) or more (the owner, Dec 3: not a tile and a half or closer to the W edge, where facing W drops the play's B
  and X `$00` scrolls W; MOVE E alone below it), and RECORDER on the water spot
  (`clips::dock_spot`: 0x55 X `$78`, 0x3f X `$58`; WAIT instead while a shot is in the air); elsewhere the family's own
  mask, and a MOVE W/E on the step stops on the clip's column where the clip is offered there (clips on, the whirlwind
  still to be called, `clips::on_dock_column`), and is not offered on that column (it would stop before its first
  frame; Noops52, Nov 27: with the whirlwind gone by the stop held Link facing N there with no clip, every MOVE W/E
  ending at once, 887 decisions in one run). RECORDER there is `Executor::run_warp` (in the water):
  the plays the index needs from `whirlwind::plays` (N for a step up, W for a step down, a one-frame turn before the
  B), then nothing pressed until the pickup (`$522`), the whirlwind gone, or an interrupt. The objective targets the
  clip's G tile. A whirlwind out of a dock room into any other room ends a chain run `stuck` (`dock-warp-missed`).
- **Engine macros by route** (round 40, the fresh generation; routes.yaml's top-level `macros:`, `game_map::Macros`,
  docs/routes/d3first.md "The engine's macros"; the owner's rule: a fixed button sequence offered as one choice,
  masked by Link's position only, never by a monster or a shot). Both off on `d3first` as landed (today's networks
  were trained without them). `whirlwinds: [rooms]`: on those `exit: recorder` steps (not a dock) `GameCompletion::warp`
  gives `Warp::Whirlwind`; the session offers RECORDER wherever `whirlwind::macro_facing` finds the sequence playable
  from where Link stands (plays to make, the recorder playable, a facing that starts the sequence reached by the input
  model `attack::plan`, Link's own first, else the fewest turn frames, left or right first), whatever he faces; the
  executor turns him (`attack::next`'s RECORDER with a direction turns as FOOD), plays, and `Executor::run_warp` (on
  land: no turn while his facing makes the play, else E or W) plays the rest and waits for the pickup.
  `unaided_docks: true`: `Warp::Dock { unaided }` swaps `dock_warp_mask` for `unaided_dock_mask`: the same plays added
  to the family's own mask where Link's position lets them work (MOVE N/W/E taken off the dock below its trigger; no
  CLIP N below `DOCK_CLIP_WEST_BOUND`), no give-way. Tests: `crates/zelda/tests/whirlwind_macro.rs`,
  `crates/zelda/tests/dock_warp.rs`.
  `whirlwind_spots: true` (Dec 26, `hundred` alone): where the border band drops Link's B press the whirlwind step's
  target is the nearest place where the recorder plays (`objectives::playable_spot`), not his own tile.
  `ganon_opening: true` (GanonScout, 2.0.4.0, d3first): at control in 9:0x42 (`objectives::ganon_opening`: his fight
  fresh, on the route's spawn `$50,$5D`, unhit, Link on the opening's column below its row, an uncursed sword the task
  leaves on) the mask is SWORD W alone and `Executor::walk_ganon_opening` walks the line, then stabs: the hit lands
  about 71 frames after control on either frame parity. Tests: `crates/env/tests/ganon_scout.rs`.
- **Masks.** RECORDER (`Session::set_recorder_facings`, set every step from `GameCompletion::recorder_facings`):
  on the whirlwind step only facing the way the next play must step the game's counter (`TeleportingLevelIndex`
  `$523`: +1 facing right or up, -1 left or down, then on past the levels whose piece Link lacks; only the first play
  of a room entry makes a whirlwind, `$508`), while plays remain (`whirlwind::plan`, computed from the counter, never
  assumed: out of Dungeon 5 with the counter at 0, two plays facing down); at the pond while the objective heads for
  its stairs and the pond is full (it fills again on every visit); in a dungeon only while the objective fights a big
  Digdogger that hasn't heard it (5:0x24, 7:0x1c; never 7:0x39, which Link only crosses); on a step that says
  `recorder: near` (2.0.3.0, 7:0x1c; the owner, Dec 4: "don't whistle until link is near the boss") only while
  Link's middle is within 40 px of the big one's on both axes (`actions::near_big_digdogger`,
  `DIGDOGGER_BOMB_REACH`: the bomb 16 px ahead, its blast 24). FOOD and BOOMERANG as in
  "Item kinds" above. MOVE E or W into a secret Armos (`GameView::is_secret_armos_direction`: a room with a `cave`
  exit, the statue's tiles `$C0`-`$C3` still standing, Link on a grid point pressing into it from its side; from
  above it wakes too but costs a heart, and the statue is a wall to `can_link_move`). ARROW is off in every family
  (`items: {arrows: false}` default, `env::config::ItemsConfig`); a family that turns it on shoots only while Link
  holds more rupees than the route's `rupee_reserve`.
- **Reserves.** routes.yaml `rupee_reserve: N` (as `bomb_reserve`; `GameCompletion::rupee_reserve`): rupees kept
  for the route's arrows, 2 from the arrow shop on.
- **The room view** (`GameView::room`): the game's raised walkable limit (`RoomFirstUnwalkableTile` `$34A` = `$99`
  after 0x42's drain, `Room::with_first_unwalkable`; every start state holds the defaults) makes the drained pond
  walkable; an opened bomb hole is a doorway whatever its rim tile (`Room::with_open_doorways`: the game lets Link
  through by its door type, asm:Doorway_CheckLink; the N and W rims are unwalkable tiles). The doorway changes the
  path search and so the `target` input and PBRS after a bomb in every N or W bomb wall (7:0x69 N; on `d2first`
  4:0x21 N, 4:0x11 N). A session's next view takes over the model, with its skips and last path searches, while
  everything it is built from is the same (`game::RoomInputs`: the map, the room, its tiles, the ladder, the walkable
  limit, the opened bomb walls; `GameView::following`). `release-tests` builds work every kept model and search out
  again and compare.
- **States and segments.** The entry side `r` names a state entered by the whirlwind (`0_45r_<chain>`; the dock
  landings `0_34r`, `0_31r`, whose first frame faces N with the whirlwind still in the room: `entry_states.entry_side`
  reads any level-0 entry with a whirlwind in the room as `r`;
  `entry_states.ENTRY_SIDES`, `StateName`). The stretch is part of `d2first` (decisions 2026-11-17: the scouting
  route `d7` was merged before any state was built), so its segments are two more of `eval_batch.SEGMENTS`:
  `post-d5` from `0_0bc_0` (arrival: 7:0x79) and `d7` from `7_79s_0` (the D7 triforce; arrival 0:0x42 entered after
  7:0x2b since round 27 runs on); `d5` arrives
  at 0:0x0b entered after 5:0x14, and a run of round 25's full route is `--stop-at step:209`. Room-stats has the
  scopes `to-d7` and `d7`. The start states of steps 209-247 (114: 38 a chain) come from
  `scripts/experiments/r26_d7_states.py sources` (the D5 triforce-room states with the bombs a run brings: 3, 4
  and none) and `entry_states build --start-step 208 --source ... --skip-fights 7:0x1b:W` (the one fight the
  explorer cannot clear; the 21 states after it are `fight_skipped`), the plain way of `dock-44` by `entry_states
  path`; their curriculum tracks from `scripts/experiments/r26_d7_curricula.sh` (`docs/experiments/round26.md` §7-8).
- **goriya's clips.** `clips: true` on goriya is for 7:0x1a's block clip to the candle cellar's stairs. `clips:`
  has no room list, so CLIP is offered wherever `zelda::clips::skip_target` finds a skip in the family's rooms: by
  `scripts/experiments/r26_clip_scan.py` nowhere in its Dungeon 1 and 2 rooms, and in 7:0x1a, 7:0x29 (the same
  diamond), 7:0x18 (ladder clips over its water) and 7:0x2b (round26.md §9).
- **Walked** (`crates/zelda/tests/d7.rs`, from `5_14s_0`, monsters removed): every step and its rule asserted, to the
  D7 triforce; beside it a wrong ware is `missed`, the rupee top-up, the whirlwind mask for seven counter and piece
  cases, the Armos from either side.

### The magic sword and Dungeon 6 (round 27; `docs/routes/d6.md` §14; steps 248-280 of `d2first`)

The same rule as for the leg to Dungeon 7: no macros. The gravestone, the sword, the doorways and Gohma's arrow are
played by MOVE, BOMB and ARROW; what is new lives in the objective (targets, outcomes), in the mask, and in where a
MOVE ends.

- **Route** (routes.yaml): steps 248-280 of `d2first`, which ended on the D6 triforce until 1.9.0.0 (built as the
  scouting route `d6` = `{extends: d2first}`, merged in round 27; decisions 2026-11-19; segments `post-d7` from
  `0_42c_0`, arrival 6:0x79, and `d6` from `6_79s_0`, arrival 0:0x22). The steps (the stretch `woods`: the wrap
  exit out of 0x51 into 0x50, or 0x51 S, the Lost Woods by `exit: maze`, 0x60, 0x50 from S; the graveyard; 0x21 and
  its cave; 0x31, 0x32, 0x22; Dungeon 6's sixteen steps). `waypoint: sword` on the magic sword's cave step
  (`objectives::WAYPOINT_SWORD`): done once Link holds the cave's sword, `missed` on leaving the overworld room
  without it or on standing in the cave with fewer heart containers than `SWORD_UPGRADES` asks (the old man refuses
  under 12). `GameCompletion::sword_target` (the sword milestone that leads a Link who may take a better sword to its
  cave from anywhere) keeps to sword caves the route enters by a step without a waypoint (`sword_caves`: the wood and
  white swords); a waypoint cave is a stop in route order, and a sword cave the route never enters is no target.
- **The pushed gravestone** (`game_map::Secret::Push(tile)`, game.yaml `entrance: {how: push, tile}` in a room with a
  `cave` exit: 0:0x21). `GameCompletion::cave_tiles`: the stairs once they show, before that Link's tile two rows
  under the stone. `GameView::is_secret_push_direction(N)` (the stone's four tiles `$BC`-`$BF` still there, Link on
  the grid point under it on its column) makes the mask offer MOVE N there. `Executor::run_timed` holds the press as
  for a push block while the stone slides (`GameView::secret_push_sliding`: tile object `$65` in slot `$0B` off its
  square) and **ends the MOVE when Link stands on the uncovered stairs square** (a MOVE N from the stairs presses
  nothing either): two frames later the game takes him down. The stairs are not kept by the game (the stone is back
  on every entry, room flag `$20` notwithstanding), and nothing here remembers them.
- **Where a MOVE ends without another frame of its direction** (`Executor::run_timed`, before every frame of a MOVE):
  (1) on an overworld grid point whose next tiles in that direction are gravestone tiles (`game::is_gravestone_tile`;
  one frame of pressing there releases a flying Ghini, asm:Spawn_CheckTouchedArmosOrGravestone; the secret stone
  from below is the one exception, on the action's first frame); (2) on the stone's stairs; (3) at the mouth of a
  dungeon doorway the session vetoes (`Executor::vetoed_doorways`, `game::at_doorway_mouth`: at the room's bound on
  the doorway's line, on a grid point, not in a doorway). The interrupt is `Wall`. None of the three can happen in a
  room of `d2first` before step 248 (no gravestone tiles, no Push secret, no `keep_out` exit).
- **Masks** (`Session::compute_mask`; the env sets both every step in `update_disabled_kinds`, training and chains):
  `set_vetoed_doorways(objectives::doorways_kept_out(map, state, objective))`: game.yaml exits with `keep_out: true`
  (6:0x28 N into Gleeok's room, 6:0x29 N, a key door that takes a key on one frame of pressing, 6:0x2c S into a room
  of five Wizzrobes that shuts) whose room the objective neither leaves toward nor counts as a retreat: no MOVE into
  them from the mouth. `set_arrow_facings(GameCompletion::arrow_facings(state))`: N while a Gohma lives
  (`objectives::gohma`), None elsewhere; the family switch (`items.arrows`, on for boss-gohma only) and the rupee
  reserve apply as before. Which frame to shoot on is the model's (the eye's state and Gohma's offset are schema 6
  columns); a miss costs its rupee.
- **Gohma's target** (`objectives::gohma_stand`, used by `dungeon_room_objective`'s fight): the tile on the row Y
  `$AD` that holds X = Gohma's X − 3, every X of which is inside the walked kill window (Link's X − Gohma's X in
  [−10, +5]); it follows Gohma. After the kill the heart container and the N shutter by the room's `treasure` rule.
- **Data** (game.yaml): 0:0x21's `cave` exit, its cave room with `treasure: magic-sword`, and `path_costs` (out of
  the cave by row Y `$7D` and column X `$20`: the room's Ghini is made under the exit spot); 6:0x28
  `requires_bombs` (BOMB for the `required` wizzrobe family only in reach of its E wall); 6:0x1c
  `arrow_weapon` (2.0.2.0, `cheats::arrow_required`: ARROW on demand at the reserve or below while its Gohma lives;
  until 2.0.1.x `requires_rupees: 2`, topped up on entering). Reserves
  (routes.yaml): bombs 2 from 0x42, 1 from 6:0x29; rupees 2, 1 from 6:0x1c.
- **Families**: new `ow-ghini` (the graveyard and the sword cave), `wizzrobe` (6:0x78, 0x28, 0x29, 0x2c, 0x38,
  0x3a), `boss-gohma` (6:0x1c), with start states since the states step (round27.md §5-6); the
  stretch's other rooms joined ow-moblin, ow-lynel, stalfos-keese-gel, zol, trap-room, vire, like-like and
  equipment-room.
- **Walked** (`crates/zelda/tests/d6.rs`, from `7_2bw_0`, monsters removed but Gohma): to the D6 triforce by the
  objective and the masks, each step's rule asserted; beside it the plain way of `woods`, the cave's refusal, a
  gravestone never pressed, the three doorways.

### The leg to Dungeon 8 and Dungeon 8 (round 28; `docs/routes/d8.md` §15, scouting route `d8`)

The same rule again: no macros. The whirlwind, the tree and the walls are played by RECORDER, CANDLE and BOMB; what
is new lives in the objective (targets), in the mask, and in which bomb mode a step plays under.

- **Route** (routes.yaml): `d8` = `{extends: d6}` plus steps 281-296, one way (no stretch). A step may carry
  `bombs: never|tenth|required|free` (`game_map::STEP_BOMBS`, `RouteStep::bombs`): its own bomb mode, see below.
- **The burned tree** (`game_map::Secret::Burn(tile)`, game.yaml `entrance: {how: burn, tile}` in a room with a
  `cave` exit: 0:0x6d). `GameCompletion::cave_tiles`: the stairs once they show, before that the three tiles E and
  the three W of the tree on its row. `GameView::secret_burn` is the tree while it stands (no stairs tile in the
  room); `GameView::burn_facings` the facing a fire made where Link stands would burn it from (W from the tree's X
  + `$18`..`$2F`, E from − `$28`..− `$11`, within 8 pixels of its row; walked, `d8-walks.md` §1.3);
  `GameView::link_fire_burning` whether a fire of his is out (slots `$10`/`$11`, state `$2x`). The room flag keeps
  the stairs; nothing here remembers them.
- **Masks** (`Session::compute_mask`; the env sets them every step in `update_disabled_kinds`, training and chains).
  `set_candle_facings(GameCompletion::candle_facings(state))`: on the overworld `burn_facings` while the objective
  heads for the stairs (`ObjectiveKind::Cave`) and no fire of Link's burns, else nothing; in a dungeon None (the
  family's `items.candle` alone). The bomb mode in force is `ItemsConfig::on_step(GameCompletion::step_bombs(state))`:
  the step's `bombs:` while Link is in the step's room, else the family's; `disabled_kinds` and `bomb_targets` read
  that (8:0x6e: boss-manhandla, `free`, plays the room under `required`: BOMB only in reach of the N wall).
  RECORDER at 0x22, ARROW in 8:0x4c and the two `keep_out` key doors (8:0x5e E, 8:0x4e W) are the rules of rounds
  26 and 27 with new data.
- **`stuck` under a hold** (`env::end_conditions::EndCondition::Timeout`, single-room episodes): a decision made or
  ended while a Like-Like holds Link (`GameView::link_held`: `IsLinkParalyzed` `$512`) neither counts toward the 50
  decisions in one place nor starts the count anew. `ChainEnv` has no position limit (a chain room ends by its step
  count or its family's no-progress limit; the stall budget is the player's), so chains are untouched.
- **Data** (game.yaml): level 8's ten rooms tagged; `requires_bombs` on 8:0x6e and 8:0x4c; `keep_out` on 8:0x5e E
  and 8:0x4e W; the note on 0:0x5d's S exit corrected (both openings reach the tree; the `span` stays the right
  one). Reserves (routes.yaml): bombs 1 from 0:0x22, 2 from 8:0x5e, 1 from 8:0x3c; rupees 8 from 8:0x4c.
- **Families**: no new one. darknut +8:0x5e, 0x4e, 0x3e, 0x3f; boss-manhandla +8:0x6e; pols-voice +8:0x4c with
  `items: {bombs: required, arrows: true}`; boss-gleeok +8:0x3c; stalfos-keese-gel +8:0x7e, 0x2c; equipment-room
  +8:0x2f; ow-lynel `recorder: true`; ow-moblin `candle: true`. None of the stretch's rooms has start states yet.
- **Walked** (`crates/zelda/tests/d8.rs`): from the D6 triforce (staged by walking round 27's steps from
  `7_2bw_0`) to the D8 triforce by the objective and the masks, each step's rule asserted, Gleeok's heads cut by
  the walk's own swings; beside it CANDLE at both trees, 0x3f at 5 and 4 bombs, the two key doors, 0x6e's BOMB mask,
  0x4c's ARROW at the rupee reserve.
- **Demonstrations** (`scripts/experiments/r28_demos.py`): the walks' scripts as rules over env actions, with a
  scaffold of staged states under `d8` until the stretch has its own (`docs/experiments/round28.md` §5).

### The leg to Dungeon 9, Dungeon 9 and the end (round 29; `docs/routes/d9.md` §13, scouting route `d9`)

No macros here either: the whirlwind, the tree, the walls and Ganon's arrow are RECORDER, CANDLE, BOMB and ARROW;
the new things are an exit kind, step keys, targets and masks.

- **Route** (routes.yaml): `d9` = `{extends: d8}` plus steps 297-354, one way (no stretch). New step keys
  (`game_map::STEP_KEYS`, `RouteStep`): `exit: end` (`END_EXIT`; `check_ends`: the route's last step, a dungeon
  room, on no stretch), `banked_kills: 1-15` (a dungeon room an earlier step of the route is in), `sword: false`;
  new waypoints `ring` and `silver-arrow` (`WAYPOINTS`).
- **The end of the game** (`objectives::game_ended`: game mode `MODE_END` = `$13`, the first frame after Link stood
  in front of Zelda). `GameCompletion::ends_game` is the step with `exit: end`; its objective (`end_objective`) is
  a move to `zelda_tiles`: the tiles on the row 13 pixels under Zelda (object type `$37`), within 8 pixels of her
  X. After the route's last waypoint the end room is the objective's last target (`end_target`), so a return visit
  with nothing left to fetch still has one. `env::end_conditions::EndCondition::GameCompleted` is the ending
  `game-completed` (a success where the family lists it: ganon); `env::chain::Route::final_end` ends a chain run
  "the game ended in ..." as `final_triforce` ends one on a piece; `triforce/runner.py` accepts a route that ends
  on `end`. A replay of such a run is a `win` (`pool::zelda::envs::chain_ending`: by the run's result).
- **What a step is matched by** (`objectives::StepProgress`): the red ring (`GameView::red_ring`) and the silver
  arrow (`GameView::silver_arrow`) join pieces, sword, bow, raft, ladder and recorder. A state that holds one of
  them where the route does not is off the route, as with any of the others.
- **Kept kills** (`objectives::start_banked_kills`): the `banked_kills` of the step a start state's name spells
  (room, side, visit). `SpecialistEnv::reset` and a chain's `--from` write them into the level's kill count for
  the start room after the fresh-room write, so the room's entry makes what the game makes on that visit; without
  the key a start room is fresh as before. The entry-state audit loads fresh and sees the full room.
- **Doors and rooms** (game.yaml): an exit's `never_opens: true` (a shutter with no trigger: `GameMap`'s path
  search does not leave through it); `keep_out` (round 27) on four more key doors; a room's `requires_pieces: N`
  (9:0x66: with fewer pieces the objective is `missed`, as a refused sword cave).
- **Secrets**: `GameView::burn_facings` answers S from within 8 pixels of the tree's X, one to two squares above
  its row (0:0x47); `GameCompletion::cave_tiles` targets those tiles when the tree is entered from above.
  `objectives::route_bomb_targets` knows a rock wall whose cave is a level's entrance (0:0x05: the next room is
  the level's first, which `MapLocation::direction_to` calls S of every overworld room, so it is asked first).
  0:0x17 carries a `path_costs` row under its top water.
- **Fights** (`objectives`): `patra_children`: while a child lives the children are the targets, then the body.
  `ganon` reads his slot and `GanonPhase` (Hidden, Shown, Brown, Dying; from `ObjState`, `ObjTimer`, the scene
  phase `$445` and the dying count `$42C`); `ganon_tiles`: hidden, the tiles a stab reaches a 16-pixel monster at
  his position + 8 from (under `obs.ganon_masked` the watch's predicted position, `mask_hidden_ganon`); shown, the
  corner camp under the spot he jumps to (`ganon_next_spot`: the frame counter's parity on his timer's last frame,
  `ganon_camp_tiles`; GanonScout, 2.0.4.0); brown, `ganon_stand`: the tiles of his row
  and column two squares clear of him; dying, his ashes. The Triforce of Power is the room's treasure (the
  frozen-frames rule takes the fanfare).
- **Masks** (`Session::compute_mask`, set every step by the env, training and chains):
  `set_arrow_facings(ganon_arrow_facings(...))`: ARROW only while he is brown, toward him, with Link's Y − his in
  0..=20 (sideways) or Link's X − his in −3..=17 (up or down), never in Zelda's room; SWORD and BEAMS off on a
  step with `sword: false` (`GameCompletion::step_sword`); 9:0x42's game.yaml `arrow_weapon` (2.0.2.0; until 2.0.1.x
  `requires_rupees: 1`): ARROW on demand at 0 rupees only while Ganon lives. BOMB by the rules of round 22 and 28 (`requires_bombs` on 0:0x05 and the
  eight wall rooms; 0:0x07 and 0:0x05 name their step's mode).
- **Data** (game.yaml): 39 rooms of level 9 and the leg tagged; `bomb_secret` on 0:0x05; 0:0x47's cave room.
  Reserves (routes.yaml): bombs 5 from 0:0x6d, one fewer after each wall, 4 again from 9:0x06, 0 after 0x04's;
  rupees 1 from 9:0x76, 0 in 9:0x42.
- **Families**: lanmola, patra, ganon (new, `trainable: false`, no start states); wizzrobe, like-like,
  stalfos-keese-gel, zol, equipment-room and six overworld families widened; ow-zora `candle: true`.
- **Walked** (`crates/zelda/tests/d9.rs`): from the D8 triforce to mode `$13` by the objective and the masks, and
  six side tests (kept kills, the potion, seven pieces, 0x63's doors, the arrow mask, the end).
- **Demonstrations** (`scripts/experiments/r29_demos.py`): the walks' fighters asked once per env action, with a
  scaffold of staged states under `d9` (`docs/experiments/round29.md` §6). **Clips**
  (`scripts/experiments/r29_clips.py`): the engine's skip search offers the block clip in the five ring rooms; no
  level 9 family has `clips:` yet (`d9.md` §13.4).

### Randomness at a start (`crates/zelda/src/rng.rs`, `room_entry.rs`; round 22)

The game's only random source is the 13-byte shift register `$18-$24` (`zelda-asm/docs/mechanics.md` "# Random
numbers"): one step per NMI frame, seeded at reset (`$40`, then 12 zeros), so its value is the number of frames
since reset. From the seed it runs an 88-step lead-in and then a cycle of 32,767 states, the only values a game in
play holds. `zelda::rng::natural(n)` is the register `n` steps after reset (a `u128` stepped `n` times, ~45 µs for
the longest, against ~1 ms for a start state's load: no table); `rng::PHASES` = 88..=32854, each state of the cycle
once; `rng::phase_of`, `rng::on_cycle` read a value back. `crates/zelda/tests/rng.rs` boots zcore and finds the
game's register equal to `natural(steps)` on every frame (reset seeds it on frame 10; steps 87, 88, 32854, 32855 on
frames 119, 120, 32886, 32887; 32855 is 88 again).

Every write a start makes for randomness, made right after the restore and before any frame runs, so the entry
frames, the spawn clouds and the first monster decisions all run on values the game can hold
(`crates/zelda/tests/rng.rs` reads the register on every frame from the restore to 120 frames into play):

| Write | When | Value |
|---|---|---|
| `$18-$24` RNG register | `Session::load` with `randomize_rng` (start states: training resets, evaluation, a chain's start state); a chain checkpoint with `redraw_rng` (`Session::write_rng`); search futures (`SpecialistEnv::perturb_rng`, phase from the future's key) | `natural(phase)`, the phase drawn uniformly from `PHASES` by the caller's seeded generator; `Session::rng_phase()` reports a start's phase (a recording keeps it, META `rng_phase`) |
| `$524` SpawnCycle | a pre-entry load with `randomize_rng` | 0-8, every value asm:Spawn_AssignPositions stores |
| `$525` CurEdgeSpawnCell | a pre-entry load with `randomize_rng`, any level (the cell persists through dungeons to the next edge-spawn room) | one of `room_entry::EDGE_SPAWN_CELLS` (41): `$40` (reset's) and the ring cells the search stops on in some edge-spawn room (top left tile below `$84`), derived from zelda-asm/docs in a test; never the corners `$E0`/`$4F`, from which the search leaves the ring and places the monster off the screen or never ends |
| room flags, `$560+room` | a pre-entry load with `fresh_room`: the pending room's saved kills | overworld bits 0-2 and dungeon bits 6-7 cleared, `LevelKillCounts` 0: a room never cleared; the room history (`$621-$626`) is left as it is (with the kills clear it decides nothing) |

Before round 22 the register got 13 independent bytes 1-255 (almost never a state of the cycle), the edge cell
any of the ring's 50 cells (the two corners included) on the overworld only, and a fresh room `$FF` (no room id)
in its history slots. The reset's `ram_randomization` (hp, bombs, `help_count`) is no game randomness: it is written
after the entry frames, once Link is controllable, and round 22 left it alone. A power-on start writes nothing.
Stored start states were built by the old loads: 132 of the 364 hold `$FF` in their room history (only ever
compared with room ids, so inert) and 120 an off-ring or corner edge cell (`$E0` in 109; `$10`, `$1F`, `$3F` in
11): a randomized load replaces the cell, a load without it keeps it. Their own RNG registers are all on the cycle.

Round 44: `EnvOptions::exact_starts` (`SpecialistEnv::set_exact_starts`, `Explorer(exact_starts=True)`) makes a
reset load its state's machine exactly as saved: none of the writes above, no banked kills, no draw of the reset
rule below. Only the real walk (`entry_states walk`, "Entry states") uses it: its explorer searches and replays each
room from the carried machine itself, so the state carried on is the one real play of that room produced.

**The reset rule (round 43; the owner, Nov 25: "never serve an unreal room", "all valid starting positions").** In a
dungeon (and an overworld room with spawn spots) the monsters' positions come from `$524` alone
(asm:Spawn_AssignPositions walks a 9-spot list from it; no random byte); `$524` is zeroed only at reset and moved only
by that routine, by a fixed map per door. A pre-entry start of a door in `triforce/entry_rule.<ns>.json`
(`room_entry::EntryRule`; door = level, room, Link's facing on the pre-entry frame and whether he comes up a stair or
out of a cave, `enters_inside`) writes only values some play of the game can bring there: `$524` the route's planned
value on half the resets (`PLANNED_SHARE`, the owner's words beside it) and the door's other reachable values evenly
on the rest; the chase flag `$60` 50/50 (with a flag set, a target `$61-$62` real entries held there); `$4A` from its
real values (0 at every dungeon door: the scroll outlasts it); the divider `$26` evenly over its ten; `$525` from
the door's real cells; the phase uniform as above. A door the table lacks keeps the uniform draw (`start_audit` fails
such a seed state). Training's unseeded resets deal the few-valued factors from the env's decks (a shuffled deck per
door and factor: exact shares every few resets); a seeded reset (evaluation, a chain run, `LiveGame.load`) draws
from its seed alone, so a seed is the same start in every arm. One rule everywhere: `SpecialistEnv::reset` (training,
`triforce evaluate`), a chain's first room (`ChainEnv::start_from_state`; the game carries `$524` on from there, and a
drawn value persists 13-16 rooms, so the entrance draws by the rule too), `LiveGame.load(..., layout='route'|'valid')`
(the emulator tool: the planned layout by default). The table (`scripts/experiments/r43_seeds.py scan`, `reach`,
`rule`): per dungeon the game's map of every door (`door_map`: a mode-6 state of the level scrolled by the game into
the room, checked equal to the seed states' own maps at all 123 route doors), searched over every order of rooms and
every clear pattern from the values power-on runs bring to the dungeon's entrance (an emptied room passes the value
on, at most five in a row: the six-room history); the overworld's doors, whose maps move with the point Link crosses
an edge, take the values the runs held (`proof: measured`).

Round 45 (curriculum tracks in the route's layout): `room_entry::Layout` is `Valid` (the training draw above),
`Route` (the planned `$524` at every door the rule knows) or `Cycle(v)` (one reachable value; one the door cannot
hold is not written). `SpecialistEnv::set_layout` (default `Valid`), `Explorer::set_layout` (refuses a `Cycle` the
start's door lacks), `Env.set_layout`, `python -m triforce.explore --layout route|valid|N` (default `route`; `N` writes
`<state>~c<N>`). Every pre-entry load reads back what it left for the room entry (`room_entry::EntryValues`,
`Session::entry_values`: `$524` judged planned and reachable against the door's rule, the chase state, `$4A`, `$26`,
`$525`, the source), which a track's `trajectory.json` keeps as `layout` (`env::explore::layout_json`) beside
`start` (`start_json`: the bag, `$52A`, `$50`, `$51`, `$627`, the hearts of its first decision: what a track point
past the first keeps), `Env.entry` gives a script, and a terminal info carries as `route_layout` (training's
`room/<room>/<entry>/route_*` and `other_*`).

### Attacks by buttons (`crates/zelda/src/attack.rs`, `submenu.rs`; round 21)

The executor never writes Link's facing (`$98`) or the selected item (`$656`): an attack is the button sequence a
player would press (decisions 2026-11-12, "Attacks by buttons"). `attack::next` picks each frame's input from
Link's RAM and the executor plays it closed loop; `attack::plan` plays the same policy on a model of Link's input
handling (`attack::step`: asm:Link_FilterInput, asm:Link_ModifyDirInDoorway, the grid-point and six between-grid
cases, room bounds, asm:Doorway_CheckLink and asm:Door_Touch, the tile test, the screen and cave edges, the laid
ladder, the q-speed move and grid fix-up) and returns the turn frames, or `explain` says why not (`Refusal`).

| Situation | Input | Turn frames |
|---|---|---|
| Sword, on a grid point (or the strike on Link's own axis) | direction+A on one frame: A is read before the turn and the sword takes Link's facing every frame | 0, no step |
| Sword, off the grid across the strike | hold the direction: the game walks Link on to the next grid point (4+ px out) or back to the one he left, then direction+A | 1-3 |
| Bomb, arrow (they take the facing when B is read) | one frame of the direction (Link turns; a step of 1-2 px if the way is open, none against a wall or on the laid ladder), then B | 1 (+1-3 off the grid) |
| Boomerang | direction+B on one frame: it flies along the held directions (diagonals too) | 0 |
| Facing's border band drops the button (asm:Link_FilterInput tests the axis Link faces) | turn first (one frame), then the button | +1; refused (`Band`) where the strike's own facing is in the band: only a walk out (a MOVE) would do |
| Dungeon doorway (`DoorwayDir` set: input forced onto the facing's axis) | facing into the room: hold the sideways direction, the forced step walks Link onto the room's edge, where he turns | up to ~22; facing out of the room: refused (`Doorway`) |
| A Like-Like's hold, knockback | no turn: only Link's facing (the boomerang still follows the held direction under knockback) | `Held` |
| Input that would leave the room | a cave's edge or cellar's stairs (they test the input), the screen edge on a turn step, a door the turn or the press would unlock (a key) or pass out through (false wall, opened bomb wall) | refused (`Leaves`); walking into an open doorway is allowed |

The item sub-screen (`zelda::submenu`, asm:Submenu_UpdateActive): START, 64 frames (dungeon; 65 overworld) to the
first active frame, one step per frame toward the item the shorter way round the ring (the search skips empty
slots and the bow; alternating the direction and the direction with Up makes every frame a new input), START on
the frame that reaches it, 59 frames of scrolling out: 123 + steps frames in a dungeon, 124 + steps in the
overworld (1 or 2 steps among boomerang, bombs and arrows). The game is paused throughout (only the random numbers,
the frame counter and sound run), the sub-screen is always closed and the game back in mode 5 when the action
goes on.

A returning boomerang caught on a turn frame puts Link in the catch pose (`$20` -> `$21` -> `$31` -> 0), during which
the game reads neither A nor B (asm:Link_HandleInput); the executor waits it out with nothing pressed (at most 32
frames) so the press that follows is a new one.

`crates/zelda/tests/attacks.rs` checks it in the real game: every offered strike over ten rooms' start states and
the positions of a walk through their doorways is made with no memory write and no room change, and no refused
one is made by any hold-then-press sequence but where a walk out of a border band would be needed.


### Grid-point skip (`crates/zelda/src/clips.rs`, round 21)

One frame of perpendicular input 5 pixels short of a grid point T, in the right sub-pixel cadence, lets Link cross
T with no frame starting on it (`zelda-asm/docs/mechanics.md`, "Screen wrap (overworld)" and "Grid-point skip"). MOVE
can't do it, so the executor plays it as a macro (`Executor::run_skip`, `clips::Controller`): every frame it reads
`$70`/`$84`, `$394`, `$3A8` and `$98` and follows mechanics.md's decision table (walk on toward the trick state;
on G with the wrong fraction, on T or lost between G and T, walk away until on G' with offset 0; in the trick state
heading toward T, press one perpendicular frame, Up for W/E with the heading released, Right for N/S; then hold the
heading). No RAM is written and no sword is used. It ends where it should (`ClipOutcome { direction, kind, abort,
presses }`, `abort` None) or aborts: `Interrupted` by a hit, a room change or game over (the option's interrupt;
spawns, nearby monsters, items and doors don't stop it), `Missed` (a press that ends on T backs off and retries, 3
presses at most; a crossing that ends on T never holds the heading there), `Stalled` (4 still frames), `FrameCap`
(200 frames), `Unavailable` (nothing pressed). Frames count like any option's.

`skip_target(state, dir)` / `skip_available` is the one availability rule (mask, executor, observation): mode 5,
Link's state 0, no knockback, and
- **wrap** (overworld, W or E; no ladder out): Link on a row line (Y a grid point; a nonzero offset only along the
  row); within 32 pixels of the bound (X <= `$20` going W, `$D0`..`$F0` going E; the bound itself included); the
  macro's run-up columns of his hotspot row (0-3 W, `$1C`-`$1F` E) and the landing columns (`$1E`-`$1F` after a W
  wrap, 0-1 after an E wrap) walkable and no slow tiles (`$74`/`$75`). T is `$00` (W) or `$F0` (E); the macro ends
  at X `$F0` offset 0 after a W wrap and X `$00` after an E wrap, where the opposite edge's room change is one MOVE
  away.
- **wrap exit** (overworld, E only; round 22): the E wrap's zone, row line and run-up, but with the landing columns
  0-1 solid, so the plain wrap is not offered, and only on the rows of the room's game.yaml W exit with `wrap:
  true` (its `span`, Link's tile rows; `Room::wrap_exit`, `GameView::room`). The macro is the E wrap's, then Left
  on the landing frame (X `$00`, offset 0, `Phase::Exit`): on the bound the overworld fires the W edge test whatever
  the tile, and the room changes; the skip completes with that room change (`run_skip`'s carried-on rule) and ends
  on the new room's first controllable frame, like any room change. The only one is room 0x75 into 0x74 (Dungeon 3's
  entrance, from E), on rows Y `$65`-`$AD`: 0x74's column 29, which the arrival at X `$F0` reads going W, is open
  there; on Y `$55`, `$5D`, `$B5`, `$BD` it is solid and Link would go back and forth between the two rooms (a
  softlock), so those rows are not in the span (`zelda-asm/docs/mechanics.md` "After the wrap, edge by edge"). The session
  has no tile map of a room it isn't in (the zelda crate reads tiles only from RAM; no overworld layout decoder
  exists in the crates), so the safe rows are game.yaml data, every one played by `crates/zelda/tests/wrap_exit.rs`
  (each start of the zone on each safe row into 0x74 and walking on, the softlock rows by buttons, a hit on every
  frame, the action sequence from 0x76's E edge into Dungeon 3: 779 frames, monsters removed). A hit before the
  bound aborts as for the wrap; past it Link stays on the row (X `$F1`-`$00`), never stuck: MOVE W walks back into
  the zone (or, from X `$00`, leaves by the W edge, which finishes the cut skip: `OpenClip::finished_by`). The
  mirrored shape (a W wrap onto a solid right edge, then Right) is not offered: no route needs it. Round 24: 0x51,
  0x3e, 0x0c and 0x60 have wrap exits too; 0x60's is round the world (room id - 1: `MapLocation::direction_to`
  makes 0x5f its W neighbour, entered from E) and lands on 0x5f's water, on rows 9-10 only.
  `wraps_into_wrong_exits` vetoes the wrap exit unless the room behind the W exit is one of the objective's next
  rooms. The room-to-room search (`GameMap::find_all_routes`) never takes a `wrap` exit; a route step may.
- **wrap in** (overworld, round 24): a game.yaml W or E exit with `wrap_in: [lo, hi]` (0x55's W part, cut off by
  the river) is reached only by the plain wrap toward it on those rows (`Room::wrap_in`): the path search jumps from
  the wrap's zone to the landing tile at the opposite edge (`clips::skip_jumps`), the one plain overworld wrap that
  is a jump.
- **wrap way** (overworld; Dec 25): a game.yaml W or E exit with `wrap_way: [lo, hi]` (on `d3first` 0x1e E, and 0x31 E,
  which waits for the owner): the plain wrap toward it on those rows is shorter than the walk across, though it may land
  off the exit's `span`, a walk along the edge from it. Under a task's `clips: {wrap_ways: true}`
  (`Objective::wrap_ways`) it is a jump of the path search (`room::Skips::Ways`, `Room::way_jumps`),
  `wraps_into_wrong_exits` keeps it (without the switch it vetoes a wrap that lands outside the `span`), the exit is
  judged by the row Link comes out on (`exit_taken_is_correct`: every other exit by the row he chose the action on),
  and the visit's record expects the wrap (`goal_wrap_expected`). Unlike `wrap_in` it says nothing of the room's two
  sides being apart: the room-to-room search is unchanged.
- **overworld ladder clip** (round 24; W, E): in the game's ladder rooms (asm:Ladder_RoomIdsOW, `Room::ladder`), the
  dungeon ladder clip's reach with the screen bounds, no border band and a lay point allowed on water: 0x5f from
  the arrival at X `$F0` (L), T `$E0`, the relay at `$D0` onto the heart's platform, Link ends at `$C0`; 38 frames,
  the heart container taken at `$C8` on the way (`crates/zelda/tests/d5_leg.rs`). The plain overworld ladder works
  as in a dungeon there (overworld water `$8D`-`$98` but `$8D`/`$91`: `Room::is_water`, crossings,
  `GameView::lays_ladder`). Room 0x1f's wall gap (X `$80`, Y < `$56`, asm:Tile_GetAtObjOffset@SetTile) is in the room
  model and the mask. The run-time switch off waits while `objectives::stranded` (no exit walkable, one with the
  skips: 0x5f's water), so the clip way holds there.
- **vertical wrap and the band** (overworld, N, S; the owner's 100% route, Dec 15; zelda-asm/docs/mechanics.md "The
  vertical wrap and the status bar"): only in a room whose game.yaml entry for the route says `hud: true`
  (`Room::with_hud`; the `hundred` entries of 0x6b, 0x6c, 0x6d). Link's Y is 8 bits, so past the top and bottom
  bounds lies a band of 11 grid rows (Y `$E5`-`$FD` below the screen, `$05`-`$35` over the status bar), encoded as
  tile rows `room::BAND_ROW` + 21..31 (`Room::link_tile`, `GameView::path_tile`); there the game's own lookup
  (`Room::game_walkable`, asm:Tile_GetAtObjOffset ported for any position, reads past the tile map included) decides
  the mask and the path search (`Wavefront::compute_hud`; `Wavefront::step` the band's geometry for the target walk).
  The skips (`clips::hud_target`): the vertical wrap from the play area, T the bound, the macro holding the heading
  round the band until the lookup stops Link over the status bar more than one grid point past T or brings him round
  to the opposite bound (`clips::vwrap_at`; 0x6b's X `$B8` ends at Y `$2D`); inside the band its wrap (W, E: 0x6c's
  from X `$10` ends at X `$F8`) and its block clip (N, S: 0x6d's T = Y `$2D` at X `$28`, the way back onto the play
  area); all jumps of the path search. A game.yaml W/E exit with `hud: true` is left over the status bar: the
  objective's targets are the band's edge (`room::band_exit_starts`) and `exit_is_correct` wants Link in the band
  (0x6b's play-area E edge leads into 0x6c's W pocket). The mask's band rule (`GameView::can_link_move`) is the
  route's: it holds only on a route that plays a band (`GameMap::plays_band`: a `hud` room in the route's own map),
  and there in every overworld room, for a Link walked on from a `hud` room's band into its neighbour's; on every
  other route (`d3first`) MOVE's rule and everything else is unchanged (`crates/zelda/tests/vwrap.rs`,
  `crates/env/tests/vwrap.rs`, `crates/zelda/tests/any_percent.rs`).
- **block clip** (dungeon, N or S; no ladder out): not in a doorway, X on the column line and inside the X border
  band, T the first grid point ahead (at most 16 pixels) whose N/S test is blocked by a square that also blocks 8
  pixels further (a 16-pixel square of blocks, statues or wall, never water `$F4`: with the ladder one square of
  water is no stop (`Room::ladder_axes`), and wider water is the ladder clip's), G' inside the room bounds, the
  run-up cells open both ways, and the clip useful: from T -+ 8 a MOVE W or E is possible **and** the same move from
  T is blocked (the tile it enters is walled off from T; where it is open from T too, the clip only leads back out:
  half a column off a square, an isolated statue), and no stairs
  spot at G', G or T (the warp would take Link down in the middle of the macro). The macro ends at T -+ 8, offset 0.
  Never W or E (from the side the clip leads nowhere). The G' condition is conservative (the back-off always has
  room): it leaves out squares whose G' is past a bound or solid, where a Link on G with the good fraction could
  still clip. In level 1 room `$22` that is only the south block from below (Y `$B5`-`$BD`, G' = `$C5`), a clip that
  would lead back out anyway; the north block from above has no G at all.
- What is offered, tested in the real game (`crates/zelda/tests/clips.rs`): in `$22` 27 grid points, each zone G'..T
  of a square whose clip leads into the diamond (from below the west, east and lower diagonal blocks; from above
  the upper diagonal, west and east blocks) or out of it (from inside, toward the north block; toward the south
  block G' is the stairs spot); from every start of those zones reached by walking, CLIP completes with one press,
  without damage from the traps, and a walk sideways (to X `$80`, then N or S where needed) takes the stairs. The
  west block is the push block: the clip never starts a push (holding N or S against it on T for 16 frames does,
  as in the game). Level 2 room `$7D`: nothing (its statues stand alone, 16 pixels apart: G' is inside the next
  statue and the tiles beside each are open from T). The way through `$22` with button-free actions: `MOVE W 32`,
  `MOVE W 32`, `MOVE W 8` (the corner of the east block), `MOVE S 8`, `MOVE W 8` twice (Link turns on the next grid
  point; the lower-right block stops him on G = (`$A0`, `$9D`)), `CLIP N` (14 frames),
  `MOVE W 32`: in cellar `$7F` 218 frames after the room's first frame, the stairs' transition included.
- Dungeon 4 (the start states under `triforce/states/`, Link put on every grid point out of the doorway): room `$03`
  offers 6 grid points (the zones under its two inner blocks at X `$60` and `$90`, into the side pockets of the
  triforce's enclosure, which the floor reaches as well), room `$50` 60 (20 squares of its diagonal rows), no other
  room (the water rooms `$21`, `$30`, `$31` and the cellar `$60` none). Each of them, CLIP from the grid point,
  completes with one press and the sideways walk from T -+ 8 goes where Link on T can't. In `$50` (entered E, left
  N) `MOVE W 32` twice stops Link on (`$B0`, `$8D`), G of the square above; `CLIP N` (14 frames) puts him at
  (`$B0`, `$7D`) beyond the right diagonal, and `MOVE W 8`, `MOVE N 32`, `MOVE W 16` twice, `MOVE N 32` take him
  to room `$40`: 318 frames from the room's first frame against 424 for the plain way round the diagonal's bottom
  (14 MOVEs), monsters cleared. No skip is offered in a doorway (every door entry of levels 1-9 walked in frame by
  frame).
- **ladder clip** (dungeon, any heading; Link holds the ladder, `zelda-asm/docs/mechanics.md` "Ladder clip"): not in a
  doorway, the offset zero or along the heading; either no ladder out and a monster slot free (the first ladder is
  an object), or a ladder laid along the heading with Link on its line; Link within 16 pixels of T (the laid
  ladder's distance-0 point, where water two or three squares wide stops the plain ladder), standing on land at the
  lay point; the press outside the dungeon border band. **Up**: exactly two squares of water ahead with land beyond
  (one square is the plain ladder's, three need a second press), G' 8 pixels behind the lay point L on land; Link
  ends at L - `$30` with the second ladder put away (4:`$21`: Y `$55`, 8 pixels past the top bound). **Left, right,
  down**: two squares of water then land (he ends at L -+ `$30`, the relay walking on inside the room's bounds) or
  three (a second ladder; L -+ `$40`). At the end, if a ladder he crossed is still out, the macro holds nothing for
  one frame, which puts it away (holding the heading would lay another over more water); a ladder freshly laid ahead
  of him on arrival is left, as after any walk toward water. A miss stops Link on T on the ladder, backs off and
  retries (3 presses at most); a hit aborts it (the damage interrupt), and the MOVE mask models a laid ladder (back
  always, on unless at its distance-0 point, never sideways; MOVE toward water where the game lays the ladder is
  legal), so Link is never left unable to move. Tested in the game (`crates/zelda/tests/clips.rs`): `$21` N from
  every column of the island X `$50`-`$A0` and every start of the zone (both cadences, mid-cell, stopped on T after
  a miss), W and E on rows Y `$8D`-`$9D`, S from the top row back onto the island, each with one press; with the
  five Gels alive a hit aborts and a retry or a MOVE across completes; every offer in Dungeon 4 completes (`$21`,
  `$20` (its ring row 1, from X `$60` Left to X `$20`), a few two-square spans of `$31`; none in `$30`, whose single
  water row is the plain ladder's, and none with a ladder out over one square). CLIP N from G' takes about 44
  frames, from T (where a MOVE N stops) 56 (a back-off first).
- **The route through 4:`$21`** (round 21, `d2first`: in from `$31`'s N door onto the island, out by bombing the N
  wall; `crates/env/tests/clips.rs`, the stalfos-keese-gel config, Gels emptied): `MOVE N 4`, `MOVE N 32` twice
  (Link stops on T, Y `$7D`), `CLIP N` (to Y `$55`), `MOVE S 8`, `BOMB N`, `WAIT` for the blast, `MOVE N 16` into
  the rupee room `$11`: `exit-correct`, 419 frames in 10 actions (the scroll into `$11` included). From the clip's
  end (Y `$55`) BOMB N is legal and spends the bomb but the wall stays shut (the bomb lies `$18` from the wall's
  hotspot, asm:Bomb_TryOpenWall); the objective's bomb spot is (`$78`, `$5D`) (`bomb_spot` uses the spot against
  the wall where the usual one is water).

A specialist's `clips: true` (YAML; default false; `Session::set_clips`, set by the env every step and, in a chain,
from the family of the room Link is in) offers the CLIP kind in every direction a skip is available
(`clips::allow_clips`); CLIP is masked otherwise. A CLIP action always runs the macro (the mask gates the policy, not
the executor); MOVE never performs a skip. With clips on, the path search behind PBRS, linger and the `target`
observation (`Room::wavefront(..., clips)`, `clips::skip_jumps`) treats every block clip and ladder clip as a jump
from each rest position of its zone to its end, at its frames converted to tiles (1.5 pixels a frame, 8 a tile); the
search becomes Dijkstra only when a room has jumps or `path_costs` (below), and the `target` direction follows a
jump on the shortest way.
The overworld wrap is no jump (it ends one MOVE from the opposite edge: a jump would point the way to that edge's
exit out of the entry edge; the round-21 policies learned the wrap without one). The wrap exit is one: the wrap
rows' W edge tiles are W exit tiles of the room (`Room::with_wrap_exit`; solid, walking never reaches them) and its
jumps lead from G', G and the bound on those rows to them, so an objective leaving W points PBRS and the `target`
direction at the E edge on a safe row (never a softlock row); with clips off nothing reaches that exit (no PBRS, no
`target` direction; the room-stall penalty runs on, and leaving any other way is a wrong exit). So in 1:`$22` the
objective targets the stairs (reached through the clip under the east block) instead of the push spots; in 4:`$50`
the way to the N door goes through the diagonal (CLIP N at X `$B0`); 4:`$21`'s island, which no walk leaves, leads N
by the ladder clip.

### The run-time clips switch, route stretches and re-planning (round 22)

Beside the family's `clips:` there is one run-time switch, `clips_allowed` (default on): CLIP is offered only when
the family has clips enabled **and** the switch is on (`Session::set_clips_allowed` / `clips_allowed` /
`clips_effective`, `GameCompletion::set_clips_allowed`, `SpecialistEnv::set_clips_allowed(Option<bool>)`: `Some`
fixes it, `None` draws it per episode; `ChainEnv::set_clips_allowed(bool)`; Python `Game.set_clips_allowed`,
`Env.set_clips_allowed(True|False|None)`). A flip in an env or a chain takes effect at the next decision it builds,
so the observation and mask already handed out stay valid; the mask, the `clip_usable_*` bits (read from the mask:
the switch and the wrap veto are in them, the layout is unchanged), the objective, PBRS, `target` and linger follow
it. Off, the objective takes the plain way inside a room too: 1:`$22` targets the push spots (as a `clips: false`
family) instead of the stairs; 4:`$50` keeps its exit, its `target` features differ (no jump). Tests
(`crates/env/tests/clips_switch.rs`): a flip mid-room gives the decisions of a switch fixed from the start (0x77's
wrap zone, 1:`$22` and 4:`$50` before and after the clip).

**Stretches.** Where the clip way and the plain way go through different rooms, routes.yaml has a stretch: one list
element `- stretch: NAME` with `parts` (the step both ways start from), `rejoins` (the shared step right after),
`clips:` and `plain:` step lists. `zelda::game_map` flattens it into the one numbered route (the clip way's steps
first, then the plain way's, then the rejoin), each step tagged with its `way` and `stretch` (Python
`route_steps()` dicts; `route_stretches()`). Checked at load: both ways start at `parts` and leave it by different
exits, each is a walk of game.yaml exits into the next step, both reach the rejoin with the same progress and bomb
reserve, and no waypoint or triforce lies inside. `d3-approach` (0x67 out of its secret cave, round 22): clips
0x67 S, 0x77 N→W, 0x76 E→W, 0x75 E→W (the wrap exit, `CLIP E`), 0x74 E→cave; plain 0x67 W, 0x66, 0x65, 0x64 E→W,
0x63 E→S, 0x73 N→E, 0x74 W→cave; rejoin 3:0x7c from S (`docs/routes/overworld.md`). `d4-island` (4:`$31` E):
clips `$31` E→N, `$21` S→N; plain `$31` E→W, `$30` E→N, `$20` S→E, `$21` W→N; rejoin `$11` from S
(`docs/routes/d4.md`). `Route::with_clips(map, on, Option<ClipsFlip::{Step, Room}>)` picks the way a run starts
on; `--from` picks the step of the run's way first, then any way (`4_31e` leaves N with clips, W without; `0_67c`
S or W); a `--stop-at` room or `step:N` the run's way never reaches is refused unless the switch flips on the way.
A start state the route enters on one way only fixes the switch (`objectives::start_clips`: `0_77n`, `0_76e`,
`0_75e`, `0_74e`, `4_21s` on; `0_66e`, `0_65e`,
`0_64e`, `0_63e`, `0_73n`, `0_74w`, `4_30e`, `4_20s`, `4_21w` off); a chain `--from` such a state with the other
switch starts as a flip there. `entry_states build` follows the clip way; the plain way's states come from
`entry_states path` (the audit expects both). Exploration (curricula) keeps the switch on unless the state fixes
it, so a plain-only state's track is explored, and replayed, with it off.

**Re-planning.** Off while on the clip way: the plain step of Link's room for the side he came in takes over
(`$31` from E turns W). Where no plain step fits, the objective leads through the exits he can walk to without a
skip, choosing the one nearest by map path to a room of the plain way or the rejoin, and adopts a plain step as
soon as he is in its room and can walk to its exit (0x21's island: back through its S door into `$31`, then W).
No walkable exit leads back: the ordinary off-route objective. On while on the plain way: the plain way holds to
the rejoin (no turning back mid-stretch); anywhere else the clip way at once. Chain `RoomRecord`s carry
`clips_allowed` (the switch at the visit's first decision) and `clips_flips` (`{step, clips}`, step 0 = at the
entry); `RunResult.clips` is the switch the run started with (`crates/env/tests/chain_clips.rs`).

**Counters.** A block or ladder clip whose crossing runs on into the next room counts as `done` (4:`$21`'s CLIP N
through the opened wall into `$11`). An aborted clip that a later MOVE along the same line carries past the clip's
end point counts once in `ClipStats::finished_by_move` (it stays in `aborted`, not in `done`; tested in the game: a
ladder clip cut by a Gel or Keese hit, then `MOVE N 16`). `CLIP_STATS` has 7 fields.

**Wrap veto.** `objectives::wraps_into_wrong_exits` drops a wrap when the objective leaves by the landing edge only
within its game.yaml `span` and the landing row is outside it (0x5b: rows `$B5` and `$BD` vetoed, `$55` and `$5D`
kept); a wrap whose landing edge the objective doesn't use (it goes S) stays.

### The power bracelet's rocks (`crates/zelda/src/rocks.rs`; for a 100% run, inert today)

No route takes the power bracelet; `zelda::rocks` holds what a 100% run needs of it, tested in the game
(`crates/zelda/tests/bracelet.rs`) and wired into nothing that today's networks see, are offered or are rewarded.
The rules (asm:Rock_Update; zelda-asm/docs/items.md "Power Bracelet"): a room's rock is its tile object (slot `$0B`,
type `$62`, tile `$C8`); it waits for a push only with `InvBracelet` and in the quest its secret belongs to (room
attribute F bits 7-6). Quest 1's rocks are in overworld rooms 0x1d, 0x23, 0x49 and 0x79 (the four shortcut rooms);
those of 0x09, 0x11 and 0x1b are quest 2's and never move in quest 1. Link pushes on the rock's column within `$10`
pixels (his Y + 3), up from below or down from above, never sideways; a press from rest on a push spot starts the
slide on its third frame, a held one on its first, and a walk up or down the column starts it the frame Link comes
within reach (with the bracelet a walk through that column pushes the rock unasked). The rock slides `$10` pixels at
half a pixel a frame (31 frames up, 32 down from the room entry's fraction; `rocks::slide_frames` follows
asm:Obj_MoveByQSpeed), Link held back while within `$10` of it,
and on its last frame the stairs appear at the room's shortcut spot (0x1d (`$50`, `$70`), 0x23 (`$40`, `$90`), 0x49
(`$50`, `$70`), 0x79 (`$90`, `$90`): never where the rock stood; in 0x23 and 0x79 inside a ring of rocks the push
opens), room flag `$20` is set and the slot empties. The flag puts the stairs back on every later entry; the rock is
laid out again on its own square, where in 0x23 and 0x79 it closes the ring again. The stairs lead to the shortcut
cave (mode `$C`): its stairs 1-3 (X `$50`, `$80`, `$B0`, Y `$9D`) lead 1-3 places on in the shortcut list, where Link
comes out at the room's exit spot facing down.

The module gives the predicates (`movable`, `push_way`, `is_push_direction`, `follows_slide`, `push_spots`), the
forecast (`push_forecast`, `slide_frames_left`, `link_blocked_by_slide`), what appears (`stairs_spot`, `stairs_shown`,
`stairs_flag`), the objective's targets (`targets`, in the shortcut rooms only: the stairs where Link can walk to them,
else the push spots), and the shortcut cave (`in_shortcut_cave`, `shortcut_destination`).
`Session::set_rock_pushes(true)` (off by default; nothing sets it) offers MOVE N/S into the rock where it pushes and
has the executor hold such a MOVE behind the slide until it ends, a walk-in MOVE from the frame it starts the slide;
the executor also waits out the shortcut cave's init like a cave's (mode `$C` with `IsUpdatingMode` clear, a mode no
route reaches). Wiring the bracelet into the action space, the observation and the objective is the later 100% run's
integration step.

## Observation (`crates/env/src/observation.rs`)

`ObservationBuilder::new(objective, target)` (`.with_hidden_positions(mode)`, `obs.hidden_positions`, below),
`reset(state, objective, wavefront, mask)`, `build(change, state, objective, wavefront, mask)` (`state` =
`change.state`, or the state a cheat grant rebuilt); the env sets `bomb_reserve` and `rupee_reserve` (the route
step's) before each. `_native.observe(state, rupee_reserve=0)` is one observation of a probe's state from a fresh
builder (no objective, mask or previous action), for probes and tests.
Python sees the layout as
`triforce._native.OBS_SPEC` (`key → {shape, vocab, dtype}`) plus `OBS_SCHEMA_VERSION`, `OLDEST_OBS_SCHEMA` (the
oldest schema whose checkpoints still load, "Checkpoint" below), `ROOM_VOCAB`,
`ENTITY_VOCAB`, `NUM_TILE_CLASSES`, `NUM_ENTITY_SLOTS = 12` and the feature-name tuples;
`triforce/observation.py` builds the `gymnasium.spaces.Dict` the policy uses.

| Key | dtype / shape | Notes |
|---|---|---|
| `room_id` | int64 [1] | index < `ROOM_VOCAB` |
| `room_state` | float32 [89] | per-room flags from `docs/ram-catalog.md`; schema 5 ends with `maze_step` (`MazeStep` / 4 in a maze room, else 0: which loop of the Lost Hills this is); schema 6 adds 4 at its end (below) |
| `link` | float32 [104] | schema 3 ends with `bomb_usable` (the mask allows BOMB: the mask is no network input), `bomb_reserve`, `bombs_spare` (bombs above it), `help_count` (`$50`/10), `next_kill_arms`, `drop_armed`, `drop_is_bombs`, `fairy_next` (`$627` = 15); schema 4 adds `clip_usable_N/S/W/E` (the skip is available and the specialist has `clips: true`); schema 5 `recorder_usable`, `food_usable`, `candle_usable` (the mask allows the kind); schema 6 adds 6 at its end (below); schema 11 the shove's landing, 3 at its end (below); schema 14 the live bombs, 8 at its end (below) |
| `entity_types` | int64 [12] | 0 = empty slot |
| `entity_features` | float32 [12, 41] | feature 0 = presence; schema 6 adds 33-40 (below; schema 12 removed `ringleader`); schema 14 adds `bomb_proximity` at its end (below) |
| `grid` | int64 [22, 32] | tile class per 8px tile, row-major |
| `history` | float32 [38] | last action kind (11)/dir/duration slot (`duration_0..3`, the duration head's index; its length depends on the kind), frames since |
| `objective` | float32 [10] | all zeros when `objective` is off |
| `target` | float32 [8] | all zeros when `obs.target` is off |
| `action_mask` | bool [143] | flat `ActionMask` |
| `entity_rel` | float32 [12, 10] | schema 7: Link-relative geometry per entity slot (below) |
| `entity_contact` | float32 [12, 23] | schema 7: velocity, the touch rule and its extrapolation per entity slot (below) |
| `entity_threat` | float32 [12, 15] | schema 8: range-aware contact, the shooter's threat lane, the bomb carrier per entity slot; all zero unless `obs.threat` (below) |
| `chase` | float32 [8] | schema 9: where the monsters are sent (schema 11: the watch's belief over the chase target, its flip, its weight; Link from the mirror's fixed point); all zero unless `obs.chase` (below) |
| `entity_chase` | float32 [12, 12] | schema 9: per entity slot, what a grid-point walker may do at its next grid point; all zero unless `obs.chase` (below) |
| `entity_shooter` | float32 [12, 5] | schema 10, always filled since schema 11: per entity slot, when a shooter fires next (below) |
| `entity_wizzrobe` | float32 [12, 16] | schema 11: per entity slot, a blue Wizzrobe's movement as a player could learn it (below) |

When the objective block is on, the env attaches the objective (`crates/env/src/objective.rs`) before calling
the builder.

Schema v2 added `target` (`TARGET_FEATURES`), filled only with `obs.target: true` (default false; the key always
exists, so every specialist shares one layout). It reads the PBRS wavefront, which the env computes whenever
`reward.pbrs` or `obs.target` is on (dropped items are targets as `reward.item_targets`/`nearby_items` say):
`target_N/S/W/E` is a one-hot of the neighbour of Link's tile (off the grid the tile of the grid point a press across
his line takes him to, `GameView::press_tile`, 2.0.2.0; his own tile where that one takes no step) whose distance
plus the step's cost (1, plus the
room's `path_costs` on that tile) is lowest and no more than his own, over legal steps only (the wavefront's steps use
the mask's own tile rules: one vertical rule, `Room::is_vertical_walkable`, M28, under which a doorway corridor passes
on either tile of the pair; `can_move` keeps its own E-column bound and gap test) (ties N, S, W, E; all 0
on a target tile, when unreachable or when no legal step goes lower), `target_distance` is Link's wavefront distance / 32 clamped
to 1 (1 when unreachable or without a wavefront), `target_dx`/`target_dy` are the pixel offset from Link to the
target tile the steepest descent reaches (/256, /176; 0 if none) and `target_is_item` says whether that tile
belongs to a dropped item. Chains rebuild the same wavefront (the acting specialist's `reward` decides the item
targets) only for specialists with `obs.target` on. A chain resets the observation builder on every room entry of
a `one_room` specialist (also from a room of its own family), as at a training episode's start. Schema 3 (version
1.3.2.0, Nov 11) replaced `link`'s always-zero `selected_*` slice with the bomb and forced-drop features (the table),
so schema 1 and 2 checkpoints no longer load (their `link` is 81 wide): every family retrained. Schema 4 (version
1.3.3.0, Nov 12) added the CLIP kind (`history` one-hots 8 kinds, the mask is 104 wide) and `link`'s
`clip_usable_*`: no schema 3 checkpoint loads (action schema 2). Schema 5 (version 1.4.2.0, Nov 14) added RECORDER,
FOOD and CANDLE (`history` one-hots 11 kinds, the new ones after `kind_CLIP`; the mask is 143 wide; action schema 3)
and `link`'s `recorder_usable`, `food_usable`, `candle_usable` at its end, and `room_state`'s `maze_step` at its end
(round 24, the maze slice). Schema 6 (version 1.5.1.0, Nov 16, round 26: the one input change for Dungeon 7 to
Ganon, `docs/observation-next.md`, decisions 2026-11-16) adds columns only, each at the end of its block; no
schema 5 column changes its meaning or its value (`tests/test_obs_legacy.py` hashes every schema 5 column over
every family's start states and 50 seeded steps each, recorded on 1.5.0.0). A 1.5.0 checkpoint is widened by
`triforce convert-model` (`triforce/convert.py`, below), not retrained.

**Schema 6's columns.** The per-type rules are `zelda::object_rules` (one function, beside `ObjectClass`, so that
`GameView`, the objective and the critic can use the same answers); values are 1, 0 or 0.5, 0.5 where the game
tests or draws the object on every other frame only. `hurts_on_touch` (14), `killable` (15), `active` (20) and
`hidden` (24) keep their schema 5 computation, frozen; the corrections are the new columns.

| Block, index | Name | Value |
|---|---|---|
| entity 33 | `touch_harms` | it harms Link when they overlap this frame (Link's own invincibility, halt and Like-Like hold are in `link`); per-type table below |
| entity 34 | `weapon_target` | some weapon can damage it in its current phase (which one: `immune_*`; its post-hit flash is `invincibility`) |
| entity 35 | `touch_damage` | hearts a touch costs after the ring, / 4, clamped: asm:Damage_ObjTypeDamageToLink (low nibble hearts, high nibble sixteenths) halved per ring grade (`$662`); Gleeok's synthesized heads the type-0 entry (3/8 heart); 0 for types `$5D` and up, items, the treasure |
| entity 36 | `visible` | the game draws it every frame 1, every other frame 0.5, not at all 0 |
| entity 37, 38 | `phase`, `phase_time` | the type's phase, normalised, and frames to its next event / 512, clamped (table below; 0 elsewhere) |
| entity 39 | `in_line` | Link's 16×16 box is in the 16-px lane ahead of a shooter (Lynels, Moblins, Goriyas, Octoroks `$01-$0A`, Wizzrobes `$23/$24`) along its cardinal ObjDir, or of a flying straight shot (`$53`, `$57-$59`, `$5B`, `$5C` in ObjState `$10-$1F`) along its direction; 0 when `visible` is 0 |
| (entity 40) | `ringleader`, schema 6-11 | removed in schema 12 (the owner, Dec 3: which monster holds NES slot 1 of a ringleader room is nothing a player sees); `room_state` `trigger_ringleader` still says the room is one |
| link 87, 88 | `sword_blocked`, `sword_blocked_time` | `GameView::is_sword_blocked` (`$4C` ≠ 0 or `$52E` ≠ 0); `$4C` / 16 (a Bubble's touch loads `$10`, one down every 10 frames) |
| link 89 | `arrow_usable` | the mask's ARROW bit |
| link 90-92 | `rupee_reserve`, `rupees_spare`, `rupees_few` | the route step's rupee reserve / 16, the purse above it / 16, min(purse, 16) / 16 (all clamped; the reserve is `GameCompletion::rupee_reserve`, set beside the bomb reserve in both envs' `update_disabled_kinds`: 0 on all of `d2first`, 2 from the arrow shop on along `d7`). Schema 11: the purse (`GameView::purse`), as `rupees` (link 42) too, not `InvRupees` |
| room_state 85, 86 | `frame_phase_32`, `frame_phase_64` | (FrameCounter `$15` & `$1F`) / 32, (& `$3F`) / 64. Schema 12: only in Ganon's room 9:0x42, by Link's location (his fight keeps the game's frame phase, the owner, Dec 3); 0 in every other room, where `shot_beat_known` and `shot_beat_time` (89, 90, below) give the Blue Wizzrobes' beat as a player has it |
| room_state 87 | `wallmaster_cooldown` | with a `$27` in the room: min(ObjTimer of slot 1 `$29` / `$60`, 1) (one hand per `$60` frames, the timer shared whatever slot 1 holds); else 0 |
| room_state 88 | `wallmaster_lure` | a `$27` waits in the wall (state 0) and Link stands where asm:Wallmaster_Update lets one out: X `$20` or `$D0` with Y in `$6D-$B4`, or Y `$5D` or `$BD` with X in `$29-$C7` (the shared timer and Link not halted are the game's other conditions) |
| room_state 91 | `wallmaster_flush` | schema 13: with a `$27` in the room, Link stands where one comes out (as `wallmaster_lure`), whether or not one waits in the wall |

The per-type rows of `touch_harms` / `weapon_target` / `visible` / `phase` / `phase_time` (first match;
`legacy_touch` = `hurts_on_touch`, `legacy_target` = `killable` ∧ `active` ∧ ¬dying ∧ ¬spawning; `s` = ObjState;
walked = seen in the game by `scripts/experiments/r26_obs_probes.py`, Nov 16):

| Types | `touch_harms` | `weapon_target` | `visible` | `phase` | `phase_time` (frames) |
|---|---|---|---|---|---|
| Red Wizzrobe `$24`, clock held | 0 | 1 | 1 | s/255 | 0 |
| Red Wizzrobe `$24` | solid `$80-$BF` 1, fading `$40-$7F`/`$C0-$FE` 0.5, hidden `$00-$3F`/`$FF` 0 (walked) | as `touch_harms` | as `touch_harms` | s/255 | to its shot at `$B0` (a lower bound: a rejected spot repeats `$00`) |
| Blue Wizzrobe `$23` | teleporting (ObjRemDistance `$394` ≠ 0) 0.5, else 1, also flashing (walked); 0 under the clock | teleporting and no clock 0.5, else 1 | as `weapon_target` | teleporting 1, standing (ObjTimer < `$10`) 0.5, walking 0; 0 under the clock (2.0.3.0) | ObjRemDistance, or ObjTimer standing; 0 walking (schema 11: the walk's length is a draw, `entity_wizzrobe` gives its fair version); 0 under the clock (2.0.3.0: it does nothing, its timer runs on unread) |
| Gohma `$33/$34` | `legacy_touch` | eye state (`$46B`) = 3 | 1 | eye / 3 | open timer `$444`; closed, schema 11: the expected frames to the next opening over the reloads (`$C0-$FF`, two frames a step) still possible since the last opening began (`object_rules::gohma_next_open`, the watch's), not 2 × `$42C` |
| Ganon `$3E`, `$445` < 2 (the entry scene) | 0 | 0 | 1 | 0 | 0 |
| Ganon dying (`$42C` ≠ 0) | 0 (walked) | 0 | count < `$50` 1, else 0 | 1 | `$A0` − count |
| Ganon brown (s ≠ 0) | 1 | 1 (silver arrow) | s ≥ `$30` 1, else 0.5 | 0.75 | 2·s |
| Ganon blue, shown after a hit (ObjTimer ≠ 0) | 1 | 0 | 1 | 0.5 | ObjTimer |
| Ganon blue, invisible | 1 | 1 (sword) | 0 | 0.25 | 0 |
| Patra `$47/$48` | `legacy_touch` | 0 while a `$25/$26` is in slots 2-9, else `legacy_target` | 1 | min(s, 1) | 0 |
| Patra child `$25/$26` | `legacy_touch` once Patra's s ≠ 0, else 0 (walked) | the same with `legacy_target` | own s ≠ 0 (walked) | min(s, 1) | 0 |
| Lanmola `$3A/$3B` with ObjDir 0 | 0 (walked) | 0 | 0 | 0 | 0 |
| Wallmaster `$27` | `legacy_touch` | s = 1 | s = 1 | min(s, 1) | 0 |
| Manhandla `$3C` in slot 5 (the base) | `legacy_touch` | 0 | 1 | 0 | 0 |
| Gleeok's neck base (slot 1, `$42-$45`), big Digdogger `$38/$39`, flying Ghini `$22` | `legacy_touch` | 0 | 1 | 0 | 0 |
| Goriya `$05/$06` | `legacy_touch` | `legacy_target` | 1 | 1 while s bit 7 (waiting for its boomerang) | 0 |
| Leever `$0F/$10`, Zora `$11` | `legacy_touch` (out of the ground: s = 3, the Zora 2-4) | `legacy_target`, the Zora 0 under the clock | schema 12: s ≠ 0, the mound too (asm:Burrower_AnimateDrawAndCheckCollisions draws states 1-5; the Zora not under the clock, asm:Zora_Update; a dying one 1); schema 6-11: `active` | 0 | 0 |
| shots `$53-$5C` | s & `$F0` = `$10` and no clock (a boomerang coming home harms nothing) | 0 | 1 | 0 | 0 |
| guard fire `$3F` | `legacy_touch` | `active` ∧ ¬dying ∧ ¬spawning | 1 | 0 | 0 |
| other monsters; Gleeok's synthesized heads (`legacy_target` 1) | `legacy_touch` | `legacy_target` | 1 | 0 | 0 |
| hazards (the boulder spawner `$1F`: `visible` 0) | `legacy_touch` | 0 | 1 | 0 | 0 |
| items, the treasure (`visible` = its `active`), persons, other, tile objects | 0 | 0 | 1 | 0 | 0 |

**Hidden positions** (`obs: {hidden_positions: ram | last_seen | zero}`, default `last_seen` since 2.0.2.0 (`ram`
before), `env::config::HiddenPositions`): for an entity of `zelda::object_rules::HIDDEN_POSITION_TYPES` (a Red
Wizzrobe, Ganon; schema 12: a Leever, the Zora) whose `visible` is 0, `ram` shows the RAM position (more than a player
sees), `last_seen` where it was at its last observation with a nonzero `visible` in this room (0 if never) with
`dx`/`dy` relative to Link now, `zero` nothing; in both, its velocity is 0 while hidden and on its first visible
observation after. Every other type is the same in every mode. The owner's rule (2.0.2.0: never a hidden value) made
`last_seen` the default for every family. **Schema 12** (`object_rules::hides_heading`, every such type but Ganon): in
every mode, while its `visible` is 0 its `facing_*` are 0, its `entity_contact` row is that of a slot that does not
harm (velocity 0, `harms` 0, no contact, far), its `entity_threat` `soon_*` are 0 and `near_*` 1, and it has no
`entity_chase` row; Ganon keeps his facing, RAM velocity and forecasts while invisible
(docs/observation-2.0.2.0.md "2.0.3.0 (schema 12)") unless the task sets `obs: {ganon_masked: true}`
(`ObservationBuilder::with_ganon_masked`; 2.0.4.0's `specialists/d3first/ganon.yaml`, docs/observation-2.0.4.0.md §2):
then he reads as those types do, his target is the watch's predicted position (`env::objective::observed`) and the
executor's `enemy-near` leaves him out. `ganon_masked` with `hidden_positions: ram` is refused.

**Schema 7 (round 36, `docs/experiments/round36.md` "Observation v7 and the hit network").** Two NEW keys, after
`action_mask`; no schema 6 key or column changes (`tests/test_obs_legacy.py` still hashes every schema 5 column, the
new keys left out). A `ZeldaPolicy` and the Rust actor never read them (`model.TOKEN_KEYS`, `model.policy_spec`:
its `obs_spec` leaves them out, so a network built on schema 7 has the layout of one built on schema 6 and today's
checkpoints load and play bit for bit); the token networks (`triforce/nets/hitnet.py`) do. Both are
`env::observation::danger_blocks` (`_native.danger_blocks(ram [N, 2048], grid [N, 22, 32], entity_features [N, 12,
41])` computes them for recorded RAM) with the touch rule's pieces in `zelda::contact`: **arithmetic on the current
state only** (the RAM, the tile grid, the entity block), no emulator step and nothing looked ahead; experiment 2
chose them as the game's own touch test put in Link's terms (whether the owner counts the straight-line
extrapolation as a "small calculation" is asked in round36.md). Observation slot `i` is RAM object slot `i + 1`;
positions are the entity block's (`x`, `y` back in pixels), so the treasure slot and Gleeok's heads have their
observation positions; an empty slot is all 0. `tests/test_obs_v7.py` checks every column against the numpy of
experiment 2's bench (`scripts/experiments/r36_hit_bench.py` `token_features`) on 20,000 recorded decisions of each
of goriya, Gleeok and darknut, bit for bit.

| Key, columns | Names | Value |
|---|---|---|
| `entity_rel` 0, 1 | `dx`, `dy` | middle-to-middle offset / 8, clipped to ±12: the object's middle is asm:Obj_GetMiddle's (x + 8, or + 4 with ObjAttr `$4BF` bit `$40`; y + 8), Link's his corner (`$70`, `$84`) + 8 |
| `entity_rel` 2-4 | `gap_x`, `gap_y`, `gap` | max(\|d\| − 8, 0) / 8 per axis (pixels before the 9-pixel touch test passes on it) and the larger, clipped to 0-12 |
| `entity_rel` 5-7 | `touching`, `in_row`, `in_column` | both \|d\| under 9; \|dy\| under 9; \|dx\| under 9 |
| `entity_rel` 8, 9 | `dx_coarse`, `dy_coarse` | the offset / 64 |
| `entity_contact` 0, 1 | `vx`, `vy` | pixels a frame from ObjDir `$98` (1 right, 2 left, 4 down, 8 up) and ObjQSpeedFrac `$3BC` / 64 (0 for the treasure slot); 0 under the clock (`InvClock` `$66C`, 2.0.3.0) for a monster the clock stops (`zelda::contact::frozen`: not a shot in flight, Gohma, Manhandla, Gleeok, Patra, Ganon or a blade trap). Schema 13: a fireball `$55/$56` by its own pair after its hold, Aquamentus's fan added (`zelda::contact::fireball_velocity`); a Patra child its next move on its orbit (`zelda::threat::orbit_path`) |
| `entity_contact` 2 | `harms` | asm:Link_CheckMonsterTouch's condition: no clock held (2.0.3.0), ObjType `$34F` ≠ 0, ObjMetastate `$405` 0, ObjStunTimer `$3D` 0, a shot (`$53` up) only in ObjState `$10-$1F`; schema 13: ObjInvincibilityTimer `$4F0` 0 unless it tests its own touch (`zelda::contact::touches_while_flashing`), a Patra child only with its and Patra's ObjState set; the treasure slot and Gleeok's heads their `touch_harms` |
| `entity_contact` 3-7 | `contact_{stand,N,S,W,E}` | Link standing or walking that way at 1.5 px a frame, the object moving straight on at its velocity (a Patra child, schema 13: along its orbit): how soon both middles come within 9 px on both axes in frames 0-32, (33 − t) / 33, 0 never; 0 when it does not harm |
| `entity_contact` 8-12 | `closest_{stand,N,S,W,E}` | the smallest gap (max(\|dx\|, \|dy\|) − 9) over those frames, clipped to 0-64, / 32; 2 when it does not harm |
| `entity_contact` 13-22 | `wall_contact_*`, `wall_closest_*` | the same with both stopped at walls: Link where his lower half (rows 8-15 of his 16 × 16 box) meets a tile class he cannot cross (all but walkable, the door corridors, stairs) or the play area's edge, searched up to 48 px; a walking monster likewise along its velocity; shots and fliers (Keese, Gleeok, Peahat) never |

**Schema 8 (round 40, `docs/experiments/round40.md` "Observation v7's danger block"; the fresh generation's).** One NEW
key, `entity_threat`, after `entity_contact`; no schema 7 key or column changes, so `OLDEST_OBS_SCHEMA` stays 6 and
every schema 6 and 7 checkpoint loads and plays as before (a `ZeldaPolicy` and the Rust actor never read it:
`model.TOKEN_KEYS`; `hitnet` reads it with the token group `threat`). It is filled only with **`obs.threat: true`** in
the task's yaml (`env::config::ObsConfig::threat`, default false: zeros, as `target`), so today's teams compute
nothing new. `env::observation::threat_block` computes it from the RAM, the tile grid and the entity block (the same
positions, RAM velocities, touch rule and wall stops as `danger_blocks`, shared through `EntityMotion`) and
`zelda::threat` (the horizon, the shooters, the lane): **arithmetic on the current state only**, no emulator step.
`_native.threat_blocks(ram, grid, entity_features, horizon=, lane_slack=, invincibility=)` computes it for recorded
RAM (the hit bench screens those choices; `bomb_carrier` reads 0 there). **Range-aware** (the owner, Nov 23): a touch
later than the horizon `H` (`zelda::threat::HORIZON`, 16 frames) reads "not soon" (0), never a far-away hit; `H` was
chosen on the hit bench (round40.md). `crates/env/tests/threat.rs` checks the columns on hand-built states (a monster
walking at Link, one across the room, a shot in flight and a bouncing one, a wall between, a shooter facing Link with
and without its shot out, in a corridor, behind a wall, walking, a Goriya waiting for its boomerang, Link's
invincibility); `tests/test_obs_threat.py` that the env's block is `threat_blocks` and that the switch changes nothing
else.

| Key, columns | Names | Value |
|---|---|---|
| `entity_threat` 0-4 | `soon_{stand,N,S,W,E}` | Link standing or walking that way at 1.5 px a frame, the object moving on at its RAM velocity, both stopped at walls (`danger_blocks`' wall rule): the first frame `t` at which both middles are within 9 px on both axes, searched from Link's invincibility timer `$4F0` on (no touch harms him before it runs out) to `H`; `(H + 1 − t) / (H + 1)`, 0 when none or when the object does not harm |
| `entity_threat` 5-9 | `near_{stand,N,S,W,E}` | the smallest gap before the test passes (max(\|dx\|, \|dy\|) − 9, at least 0) over frames 0-`H`, / 16, at most 1; 1 when it does not harm |
| `entity_threat` 10 | `lane_ready` | a shooter whose shot flies straight along its facing (`zelda::threat::shooter`: Lynels `$01/$02` sword shot 3 px a frame, Moblins `$03/$04` arrow 2, Goriyas `$05/$06` boomerang 2.5 for `$51` px, Octoroks `$07-$0A` rock 3, stopped by walls) can fire: live, not stunned, no clock held (2.0.3.0), its shot not flying (a Goriya: ObjState bit 7 clear; the others: ObjShootTimer `$451` 0 or above `$10`) |
| `entity_threat` 11 | `lane_wait` | frames until its next shot can leave, / 32, at most 1: a Goriya's ObjTimer `$28`; a standing shooter's `$451` − `$10`; a walking one 33 (it must stand 32 frames first, asm:Shooter_RunShootTimer); 0 when not ready |
| `entity_threat` 12 | `lane_in` | ready, and Link's middle is ahead along its facing (ObjDir `$98`), within 9 px across, within the shot's reach (the rock's to the first tile it cannot cross) |
| `entity_threat` 13 | `lane_soon` | the owner's threat lane: in the lane, the shot's arrival `t` = wait + 1 + (distance − 8) / speed as `(H + 1 − ⌈t⌉) / (H + 1)`, kept only while `t` ≤ `H` and `t` ≤ the frames Link needs to step 9 px out of the lane sideways (the nearer side a wall leaves open; never where both are walled) + `zelda::threat::LANE_SLACK`; 0 otherwise: where he can still leave, a shot is no threat this decision |
| `entity_threat` 14 | `bomb_carrier` | this monster's death may drop bombs now, as far as a player can tell: while `zelda::bomb_windows::bomb_carrier_window` (the owner's Metric B) is open, each monster `is_bomb_carrier` names; Link's own bombs the bag, the bomb rule the mask's BOMB, kill-all a FIGHT objective (`observation::bomb_carriers`). Schema 12: the Gibdo in object slot 1, which never drops, is left out only where the room's treasure was seen on it in this visit (`Watch::treasure_carrier_seen`) |

Aimed shots (Zora, Aquamentus, Gleeok, Gohma fireballs) and the red Wizzrobe's magic have no lane: their shots are seen
by `soon_*` once they exist. Schema 13: the blue Wizzrobe `$23` has its own lane (`zelda::threat::wizzrobe_lane`, below). The treasure slot and Gleeok's heads have no RAM slot and so no lane.

**Schema 9 (round 40, `docs/experiments/round40.md` "The chase target"; the owner's Darknut lesson,
`docs/owner/darknuts.md`).** Two NEW keys, `chase` and `entity_chase`, after `entity_threat`; no schema 8 key or
column changes (`OLDEST_OBS_SCHEMA` stays 6). Both are `model.TOKEN_KEYS`: a `ZeldaPolicy` and the Rust actor never
read them; `hitnet` reads them with the token group `chase` (`entity_chase` joins the entity tokens, `chase` joins
Link's own token beside `link`). Filled only with **`obs.chase: true`** (`env::config::ObsConfig::chase`, default
false: zeros). `env::observation::chase_blocks` computes both from the RAM and the watch (`zelda::chase`:
asm:Wanderer_MoveAndTurn's and asm:Goriya_Update's grid-point turns, asm:Obj_MoveByQSpeed's motion to the next grid
point; schema 11: the chase target is the watch's belief, `zelda::belief`, asm:Mode5Play_UpdateWorld@CheckChaseTarget's
flips run forward and weighed by the decisions seen, never `$4A` or `$60`-`$62`): no emulator step and no random
byte, so the turn is given as a chance, never as the roll. `_native.chase_blocks(ram, watch)` gives both for recorded
RAM, `_native.chase_probe(ram)` the raw per-slot prediction against `$61/$62` (`scripts/experiments/r40_chase_check.py`).
`zelda::chase`, `zelda::belief` and `zelda::watch`'s unit tests, `tests/test_obs_chase.py` (the switch changes nothing
else), `crates/env/tests/watch_session.rs` (the env's blocks are a fed watch's) and `tests/test_obs_belief.py` (the
belief, `flip_time` and `timer_turn` calibrated on the golden replays) check it; round40.md has it against 250 replays.

| Key, columns | Names | Value |
|---|---|---|
| `chase` 0 | `other` | schema 11: the belief's chance that the monsters are sent to the stored point (Link's mirror, or food), not Link (`zelda::belief`: the game's flips run forward on a weight per flag and timer, weighed by each decision a player sees; never `$4A` or `$60-$62`); schema 9-10 read `$60` |
| `chase` 1-2 | `target_dx`, `target_dy` | the target the belief favours (Link, the food, or a flip's mirror point; Link on a tie) minus Link's corner, / 255: 0 while it is Link |
| `chase` 3 | `flip_time` | schema 11: the expected frames to the next toggle over the belief (`Belief::flip_expected`), / 70; schema 9-10 read the drawn `ChaseLongTimer` |
| `chase` 4-5 | `hotspot_dx`, `hotspot_dy` | Link's corner minus the mirror's fixed point (127.5, 127.5), / 128, clipped to ±1 |
| `chase` 6 | `mirror_gap` | the larger of \|2X − 255\| and \|2Y − 255\| (how far apart Link and his mirror are) / 255 |
| `chase` 7 | `target_belief` | schema 11: the belief's weight on the favoured target |
| `entity_chase` 0 | `turns` | a monster `zelda::chase::rule` covers (wanderers: Darknuts, Gibdo, Stalfos, Like-Like, Vire, Bubbles, Ghini, Moblins, Octoroks, Blue Leever; the Goriya rule: Goriyas, Lynels), live, not knocked back, stunned or frozen by the clock, with a next grid point |
| `entity_chase` 1 | `grid_time` | frames to the frame of its next decision (walking on as asm:Obj_MoveByQSpeed moves it; walls aside) / 64 |
| `entity_chase` 2 | `toward` | the favoured chase target (schema 11; `chase::turn_toward`) is inside its turn window at that point: within 8 px on an axis (a wanderer; \|dX\| as a signed byte), or under $51 px on the longer axis (the Goriya rule) |
| `entity_chase` 3-6 | `toward_{N,S,W,E}` | the direction of that turn |
| `entity_chase` 7 | `chance` | the chance the turn is taken there: 1 − (1 − (rate + 1) / 256)^n over the n decisions it makes at the point (a frame without a pixel decides again), 1 for the Goriya rule; 0 without `toward` |
| `entity_chase` 8 | `reverse` | that turn is a reversal (the target behind it on its line) |
| `entity_chase` 9 | `timer_turn` | schema 11: a wanderer's chance that its turn timer is out by then (without the homing turn it turns perpendicular, toward the target), over the reloads (0-255) still possible since the turn watched last (`zelda::chase::timer_turn_chance`: its own updates counted, a turn seen on arriving at a grid point, 1 from a spawn until it turns); schema 9-10 read the drawn `$478` |
| `entity_chase` 10-11 | `toward_link`, `reverse_link` | the same window test with Link's own corner as the target, and whether that turn reverses onto him (the owner's "don't chase") |

**Schema 10 (round 40, `docs/experiments/round40.md` "The Goriya teacher" and "Every shooter"; the owner's three
columns, Nov 26).** One NEW key, `entity_shooter`, after `entity_chase`; no schema 9 key or column changes
(`OLDEST_OBS_SCHEMA` stays 6). A `model.TOKEN_KEYS` key: a `ZeldaPolicy` and the Rust actor never read it; `hitnet`
reads it with the token group `shooter` (its columns join each entity token after every older group's, so a network
without the group reads the rest where it always did; a trained one is widened to it with zero columns, docs/lab.md
"Continuing with a new input"). Schema 10 filled it only with `obs.shooter: true`; schema 11 removed the switch (below).
`env::observation::shooter_block` computes it from the RAM and the watch (`zelda::shooter::throw`): no emulator step and
no random byte. **The types it fills** (each its own function in `zelda::shooter`, the game's rule walked frame by frame):

- the Goriyas `$05/$06` (`goriya`: asm:Goriya_Update's "wants to shoot" at each grid point,
  asm:Walker_SetInputDirAndTryThrowBoomerang's throw, ObjTimer `$28` counted down by the NMI before the update reads it,
  the stun's long timer, a knockback the game keeps (asm:Shove_Update drops one across the facing axis off a grid point
  on its first frame; one ending on a grid point decides again there), the spawn cloud (asm:Obj_AnimateMetastate: live
  with the timer at 6, deciding on its spawn square), a free monster slot and the 4-shot count `$34C`; a red Goriya's
  2-in-256 roll a frame given as a chance);
- the walking shooters, Lynels `$01/$02` (sword shots), Moblins `$03/$04` (arrows), Octoroks `$07-$0A` (rocks)
  (`walking`: asm:Shooter_RunShootTimer's stand: ObjShootTimer `$451` loads `$30` once "wants to shoot" holds and counts
  down in the update, the shot leaves at `$10`, 32 frames in; a hit's invincibility timer still running at the next
  update cancels it, the clock or a stun on the shot's frame skips it; a red type starts a stand only when `Random,X`
  is `$F8` or more, 33 frames or more before the shot, so no random byte falls in the 16 frames);
- the Zora `$11` (`zora`: its fireball when the update reads ObjTimer `$FD` in surfaced state 3, 17 frames after it
  surfaces; from the mound and the surfacing the frames follow its states' timers), Aquamentus `$3D` (`aquamentus`: the
  volley when ObjTimer reads 0, as the Goriya's timer; the spawn cloud likewise), Gohma `$33/$34` (`gohma`: its own
  shoot timer `$380`, a fireball every 65 frames, no clock test; before its init on entering the room, its first
  fireball 2 frames on) and the red Wizzrobe `$24` (`red_wizzrobe`: ObjState
  counted down, the magic shot at `$B0`, once each appearance). Their shots need a free slot (the Wizzrobe's and the
  walking shooters' also fewer than 4 counted shots).

Not filled: the blue Wizzrobe `$23` (its shot frame is the frame counter's, but whether it fires there depends on its
own walk over the room's tiles, a random teleport and Link in its 16-pixel row band or exactly on its column (Link's X
its X rounded down to 16), asm:Wizzrobe_Blue_TryShooting: round40.md "Every shooter"),
Manhandla, Gleeok's heads, Ganon and the statues (the blue Wizzrobe's movement has its own key, schema 11).
`_native.Watch` (fed every frame) gives the block for recorded RAM (`shooter_block`) and the raw rule (`shooter_probe`,
with `may_throw` and `heat`).
`zelda::shooter`'s unit tests, `crates/env/tests/shooter.rs` and `tests/test_obs_shooter.py` check it, the last
against the corpus's golden `d3first` and `d2first` replays: every shot of every filled type on the frame the rule
says and with `will_throw` = 1 on the 16 frames before it (round40.md "Every shooter" has the numbers and what is
excused), a red Goriya's roll 20 times in 3,252 frames it may (2/256 would be 25), the walking shooters' two random
gates exactly the register's bytes.

| Key, columns | Names | Value |
|---|---|---|
| `entity_shooter` 0 | `loaded` | it holds its next shot and can act: a Goriya live (ObjMetastate 0), not waiting for its boomerang (ObjState bit 7), not stunned, no clock; a walking shooter live, not stunned, no clock; a Zora from the mound to its fireball (states 1-3 before it), no clock; Aquamentus live, no clock; Gohma live; a red Wizzrobe from taking its place to its shot (ObjState above `$B0`), no clock |
| `entity_shooter` 1 | `throw_time` | while loaded, 1 − the frames until its timer lets it shoot / 112, at least 0: a Goriya's and Aquamentus's ObjTimer; a walking shooter's `$451` − `$10` in its stand, 33 at rest, `$451` + 33 standing after a shot; the Zora's frames to its fireball; Gohma's `$380`; a red Wizzrobe's ObjState − `$B0`; 0 otherwise |
| `entity_shooter` 2 | `will_throw` | the chance it shoots within the next 16 frames (`zelda::threat::HORIZON`), the room as it stands: 1 or 0 by the game's rule (a Goriya's flag until its next grid point, then the Goriya rule there against the chase target as it is); a red Goriya's by its gate's hazard (schema 11; schema 10: 1 − (254/256)^n) over the frames the rest of the rule lets it |
| `entity_shooter` 3 | `may_throw` | schema 11: the chance every condition of the shot but a red Goriya's random byte holds on the next frame |
| `entity_shooter` 4 | `heat` | schema 11: a red Goriya's or red walking shooter's 1 − `Gate::survival` of the frames in a row it could have acted and did not (1.0 at 905 / 435 frames, the register's longest runs) |

**Schema 11 (2.0.2.0, the owner's rule for inputs, Nov 28: "as much info as possible, but don't cheat";
`docs/observation-2.0.2.0.md` justifies every column).** `OBS_SCHEMA_VERSION` and `OLDEST_OBS_SCHEMA` 11: existing
columns change meaning, every 2.0.1.x network is refused. What a player watching the room remembers and RAM does not
keep is **`zelda::watch::Watch`**: per monster slot, the frames since the visible event that set a hidden timer (a
Goriya's catch or spawn cloud, Aquamentus's volley, a blue Wizzrobe's walking phase, Gohma's eye), how long a rolling
shooter has been able to act without acting, a grid-point walker's turns and the chance its "wants to shoot" is set,
whether a blue Wizzrobe's periodic turn is known; and the belief over the chase target (`zelda::belief`).
`executor::Machine::step` feeds it with CPU RAM and PRG-RAM (the tiles) after every real frame (look-ahead frames do
not; movie playback does), `Session::build_state` builds `GameView::watched` with it, the console reset under
`LiveGame` forgets it, `SessionSnapshot` carries it (`snapshot`/`restore`, `checkpoint`/`resume`), and from `TFZSTATE`
version 7 (2.0.3.0) so does every state file a session writes ("State files" below: a state decoded from bytes has
its file's watch, none for a version 6 file or one the emulator alone wrote; a load keeps it inside a room and drops
it at a door). The changes:

- `link` `rupees`, `rupees_spare`, `rupees_few` read the purse (`InvRupees` + to add − to subtract), not `InvRupees`
  (the table above); 3 columns at `link`'s end: 93-94 `shove_land_dx`, `shove_land_dy` (where Link's running shove
  leaves him minus where he is, / 32: `GameView::link_shove_landing`, asm:Shove_MovePixels walked as the knockback
  mask walks it), 95 `shove_frames` (frames until it is over / 10).
- `entity_shooter` always filled (no `obs.shooter`); a Goriya's ObjTimer, drawn at random by its catch, and
  Aquamentus's, drawn by its volley until its mouth opens, are no longer read: the columns are their expectation over
  the timers the event could have drawn, weighed by what the watch saw (a blue Goriya's timer is ruled out once it
  could have thrown under it and did not); `may_throw` and `heat` at its end. `entity_threat`'s Goriya `lane_wait`
  and `lane_soon` read the same expectation (`shooter::goriya_timer`).
- The other inputs that read a hidden draw give their fair versions (docs/observation-2.0.2.0.md §5): the chase target
  (`chase` `other`, `target_dx/dy`, `flip_time`, new `target_belief` at its end; `entity_chase`, a Goriya's rule and
  the wishes downstream) is the watch's belief `zelda::belief` updated by the decisions seen; `entity_chase`
  `timer_turn` (`chase::timer_turn_chance`); "wants to shoot" (`$412`) is the watch's `Slot::wish`, not the byte, for
  a Goriya's throw, a red walker's heat and the threat lane; entity `phase_time` of a walking blue Wizzrobe (0) and of
  Gohma's closed eye (`object_rules::gohma_next_open`); `obs.hidden_positions` defaults to `last_seen`; `history`'s
  duration columns are named by slot (`duration_0..3`).
- One NEW key, `entity_wizzrobe` (a `model.TOKEN_KEYS` key, the hitnet token group `wizzrobe`, read by every
  generation network, `triforce/groups.yaml`): `zelda::wizzrobe::blue`, a row for a live blue Wizzrobe only.

| Key, columns | Names | Value |
|---|---|---|
| `entity_wizzrobe` 0 | `blue` | a live blue Wizzrobe `$23` |
| `entity_wizzrobe` 1-3 | `walking`, `walked`, `stop_soon` | ObjTimer `$10`+; frames since its walking phase began / 256; while walking, the chance its stand begins within 16 frames over the phase lengths (`$70-$7F`, `$F0-$FF` alike) still possible. Under the clock (2.0.3.0) not walking, `stop_soon` 0, `walked` held (the watch counts no frame) |
| `entity_wizzrobe` 4-5 | `standing`, `try_time` | ObjTimer `$02-$0F`; frames to its teleport try / 14 |
| `entity_wizzrobe` 6-9 | `land_NW`, `land_NE`, `land_SW`, `land_SE` | that diagonal's target tile (`$20` px on both axes) walkable by asm:Wizzrobe_Blue_ChooseTeleportTarget's own test |
| `entity_wizzrobe` 10-12 | `teleporting`, `land_dx`, `land_dy` | ObjTimer 0 with distance left; its landing corner minus Link's / 128. Under the clock (2.0.3.0) 0, and `standing`, `try_time` 0: frozen where it is for the visit |
| `entity_wizzrobe` 13-15 | `turn_known`, `turn_time`, `turn_vertical` | a turn of its step counter `$412` was seen; then walking frames to the next (every 64 steps) / 128, in 2-frame steps (schema 12), and its axis (bit 6) |

**Schema 12 (2.0.3.0, the owner's rulings on the hidden-knowledge audit, Dec 3, and on the slot-1 carrier, Nov 30;
docs/observation-2.0.2.0.md "2.0.3.0 (schema 12)").** `OLDEST_OBS_SCHEMA` 12: columns are removed and change meaning,
every 2.0.2.x network is refused. The entity column `ringleader` is gone (`entity_features` `[12, 40]`); a Leever and
the Zora are hidden-position types, `visible` from the mound on; an object that hides its heading shows none while it
is not drawn (above); `frame_phase_*` are filled in Ganon's room only; `entity_threat`'s `bomb_carrier` leaves out the
slot-1 Gibdo only where a player saw the room's treasure on it (below); two columns at `room_state`'s end (`[91]`)
give the Blue Wizzrobes' shot beat from the watch (`Watch::beat`: the frames since a shot was seen leaving in this
visit of the room, modulo 32; forgotten when play in the room ends), with a Blue Wizzrobe `$23` in a slot:

| Key, columns | Names | Value |
|---|---|---|
| `room_state` 89 | `shot_beat_known` | a Blue Wizzrobe's shot (`$58`) was seen leaving in this visit |
| `room_state` 90 | `shot_beat_time` | then the frames to the next frame one can shoot on (FrameCounter a multiple of 32, asm:Wizzrobe_Blue_TryShooting) / 32, in 2-frame steps: 1 on the beat and the frame after, 2/32 on the two frames before the next |

The slot-1 carrier (the owner, Nov 30: which Gibdo or Stalfos cannot drop is "hidden knowledge to the player and
should be hidden knowledge to the agent"; docs/observation-2.0.2.0.md "2.0.3.0 (schema 12)" §6). The game gives the
Stalfos or Gibdo in object slot 1 no drop in every room (asm:Drop_SetUpItem; `zelda::bomb_windows::never_drops`, the
truth); a player knows which monster that is only where he saw the room's treasure on it
(asm:Item_MoveAndDrawRoomItem). The watch remembers that for the visit (`Watch::treasure_carrier_seen`: the game's
draw test held on a frame since Link entered; forgotten with the first frame outside game mode 5; a watch never fed
answers by the frame at hand, so a state loaded mid-room takes its first look for the entry), and `is_bomb_carrier`
leaves the slot-1 Gibdo out only then. One definition for the column, the route's carrier targets, Metric B (the
window, `hit` and `miss`) and, through the TARGETS a replay records, the video's gold ring. What a death drops is read
from RAM as before. A Stalfos is drop group 1 (no bomb column): never a carrier.

**Schema 13 (2.0.4.0, docs/observation-2.0.4.0.md).** `OBS_SCHEMA_VERSION` and `OLDEST_OBS_SCHEMA` 13: columns change
meaning, every 2.0.3.x network is refused. Each change is the game's rule on what a player sees:

- the blue Wizzrobe `$23` has a lane (`entity_threat` 10-13, `zelda::threat::wizzrobe_lane`): ready when live, not
  teleporting (`$394` 0), no clock; `lane_wait` its beat from the watch (`shot_beat_time` × 32, 0 before a shot was
  seen); `lane_in` asm:Wizzrobe_Blue_TryShooting's test (Y high nibbles equal and facing Link, or, only when the row
  fails, Link's X exactly its X AND `$F0` and facing him); `lane_soon` the spell's arrival (3 px a frame from the
  Wizzrobe's corner, its middle X + 4) while Link cannot leave the cast lane before the beat or the spell's band after;
- a fireball's `vx`, `vy` (`zelda::contact::fireball_velocity`): 0 through its 17-frame hold (ObjState 0 or ObjTimer
  above 1), then asm:Fireball_ObjQSpeedX/Y (`$41F`/`$444`) / 64 signed by `$412`/`$437`, plus Aquamentus's fan (a `$55`
  drifts its `$478` step / 2 a frame while a live Aquamentus waits for its next volley);
- `harms` (`zelda::contact::harms_on_touch`): not a monster flashing from a weapon hit (ObjInvincibilityTimer `$4F0`
  nonzero) unless it tests its own touch (`touches_while_flashing`: shots, ObjAttr `$20`, the Ghini `$21/$22`, the
  Wizzrobes, Ganon, a Peahat in flight, Patra with a child left), and a Patra child only once it and Patra (slot 1)
  have ObjState set;
- a Patra child `$25/$26` moves on `zelda::threat::orbit_path`: `vx`, `vy` its next frame's move, both touch forecasts
  (`entity_contact` 3-22, `entity_threat` 0-9) along the path, no wall stop;
- `room_state` 91 (`[92]`), `wallmaster_flush`: with a `$27` in the room, Link's corner on a pixel a hand comes out at
  (`object_rules::wallmaster_lets_one_out`), whether or not one waits in the wall.

**Schema 14 (2.0.6.0, docs/bomb-proximity.md; the owner's design, Dec 12 and 19).** `OBS_SCHEMA_VERSION` and
`OLDEST_OBS_SCHEMA` 14: `entity_features` and `link` are wider, so every 2.0.4.x and 2.0.5.x network is refused (a
fresh generation; `convert-model` is not widened for it). What a player sees of a live bomb, from this frame's RAM:

- `entity_features` 40, `bomb_proximity` (`zelda::bombs::blast_proximity`, the larger over the live bombs): 0 for an
  object the blast can't hurt by rule (not of class Monster, dying, a Dodongo, ObjAttr `$20`, ObjInvincibilityMask
  bit `$08`, a Darknut facing against the bomb's direction now: asm:Damage_HandleWeaponHit@CheckDarknut) and for a
  row shown hidden; else `1 − (gx + gy) / 48`, floored at 0, `gx`, `gy` the pixels its middle (asm:Obj_GetMiddle)
  lies outside the blast box (`$18` on both axes from the bomb's middle, asm:Bomb_CheckBombOrFireVsMonster) on each
  axis: 1 inside. Never whether the blast will catch it (no flash, no future);
- `link` 96-103, the bomb in its fuse (state `$12`) then the one blasting (`$13`; `zelda::bombs::live_blasts`, at
  most one of each): `bomb_{fuse,blast}_live`, `_dx`, `_dy` (bomb − Link corners / 255, / 176), `_frames` (the fuse:
  ObjTimer `$28`+slot / 48, the frames to the blast's first hurting frame; the blast: (ObjTimer − 1) / 23, its
  hurting frames left). All 0 with no live bomb (a bomb in its clouds `$14` or a fire is none).

Checkpoints saved before r56 carry `model_config.grid_encoder: 'conv'`; the conv encoder is the only one left, so
`ModelConfig.from_dict` drops that key and refuses any other encoder.

Dungeon objectives fight for pending treasure or when every routed exit is closed by a living-monster shutter
trigger (all-dead, ringleader, last-boss or clear-to-drop). An unrelated shutter or an open route exit does not
force combat. The shutter rule excludes block/money triggers and non-foe-only rooms. Live barred-door
classification covers vertical tiles 0xa8–0xab and horizontal tiles 0xac–0xaf. Routing resumes after clearing.
A room's treasure counts as taken from the room's item-taken flag, and a fresh-room load reads the room flags
through the level's room-flag pointer.
A room whose block the objective needs pushed fights first (the block moves only with the room clear). A fight's
targets are the active monsters (a Wallmaster only while it is out of its wall), else every monster's position;
but where every monster is a Wallmaster in its wall they are the spots that bring one out (round 26, 7:0x0d;
`object_rules::wallmaster_lure_tiles`: Link's tiles against the four walls outside the corners), because a hidden
hand's RAM position is a spawn spot the game never uses, in the middle of the room, and none comes out while Link
stands there.
With the acting family's `reward.keep_fairy` (2.0.4.0, W6; `GameCompletion::set_keep_fairy`, a chain sets it per
room) and the damage-free streak at 15 (`$627`, the next kill is the 16th: the fairy's), the targets leave out the
monsters that never drop (`drops::no_drop_type`: a Keese, a Gel, a Like-Like, an Armos) while one that can drop the
fairy is left; a room of them alone still aims at them.

`game.yaml` and `routes.yaml` are validated strictly: unknown keys, YAML 1.1 booleans such as `yes`, unquoted hex
ids and route steps whose exit isn't an exit of the room are load errors. Dungeon exits follow one convention,
checked against the ROM's door attributes (the comment block at the top of `game.yaml`); bomb walls are exits
everywhere, and path searches pass a bomb-wall exit only in a `requires_bombs` room or once it is open.

## Specialist task and environment (`crates/env/src/specialist_env.rs`)

`specialists/<name>.yaml` follows design §3.3; it is parsed and validated by `env::SpecialistConfig`
(`crates/env/src/config.rs`, unknown keys rejected); Python loads it as `triforce._native.SpecialistConfig.load(name_or_path)`
(`replace(**fields)` re-validates). Training/evaluation CLIs pass that loaded config to the pool tasks.
`config.name` labels checkpoints and logs; it must not be used to reload the default YAML and discard overrides.

A task file may extend others (round 40): `extends: <path>` (relative to its own folder) is that file with this one's
keys over it, mappings merged key by key and anything else replaced; `extends: [<path>, ...]` merges the bases in
order, each over the one before (a base's whole merged task, its own inherited keys too), then this file's keys
over them all. A loop or a missing base is refused naming the file. The manifest's `task.extends` lists every base
in merge order with its SHA-256. The fresh generation's tasks use it (round40.md "The generation's tasks"): each
`specialists/d3first/<family>.yaml` extends `_generation.yaml` (the generation's switches: `obs.threat`,
`obs.chase`, `reward.aimless_penalty` 0.002, no `warm_start`; since 2.0.3.0 the default hearts and bombs draws,
`arrivals_from` and the staged-kill switch) last, after the family's own yaml where it has no
full d3first task of its own. A file named `_*.yaml` is a common block or a record
(`_staged_kills_off.yaml`), no task: no family, never listed as one. A YAML `null` for `room_kills` takes the map
of the files before it away (mappings are otherwise merged key by key).

`SpecialistEnv` runs one specialist on one `Session`: `reset`, `step(action)`, `restore(snapshot)`. Pools wrap it
(`TrainTask`, `EvalTask`); `triforce._native.Env` exposes a single env with gym-like `reset`/`step` for tests.
Action space: `MultiDiscrete([NUM_KINDS, NUM_DIRECTIONS, NUM_DURATIONS])`.

`info` keys every step: `frames` (int, frames this step: used for frame-aware discounting), `interrupt`,
`action` (str), `rewards` (dict name → value), `room` (list [level, room, in_cave]), `health`, `max_health`,
`steps`, `total_frames`, `specialist`, `route`; the reset info also has `start_state`. On the last step: `ending`
(end-condition name) and `outcome` (its class: one of `_native.OUTCOMES` = success, hard-failure, soft-failure,
neutral), plus `blocks`, `bombs` ({used}), `cheated` ({bombs, keys, rupees}), `boss` ({stuns, eats}), `clips`
({done, aborted, done_n, done_s, done_w, done_e}: grid-point skips), `target`/`entry` (the route step's exit and
entry, `-` off the route), `start_state`, `start_health`, `hearts`, `linger`, `linger_room` ([level, room, in_cave] of
the episode's entry room), `bootstrap_truncation`, `curriculum`, `episode_steps`, `episode_frames`, `reward_total` and
`episode_rewards` (per-term episode totals; omitted `bootstrap_truncation`/`curriculum` mean false/none). `blocks`
counts confirmed shield collisions over the episode. An end condition that is
not classified raises. Evaluation reports mean `blocks` overall/per room/per state; training separates `blocks`
and `curriculum/blocks`; runner room records retain the visit's count. Historical absence is not a measured zero.

### Heart drops (`crates/zelda/src/hearts.rs`)

`HeartTracker` follows the hearts enemies drop (item 0x22 in monster slots 1–$B; fairies, triforce pieces and heart
containers don't count) through one room visit: `reset(state)`, `update(change)` every step, `finish(state)`,
`summary()` → `dropped`, `taken`, `healed` (real hearts gained), `wasted` (`taken − healed`), `left` (on the floor
when Link left the room, died or the visit ended) and `expired` (timed out). A heart that vanishes while its
lifetime timer (`Item.timer`, counts down once per 2 frames) is above what the step's frames could count down was
taken (by Link, his sword, arrow or boomerang); one near the end of its lifetime counts as taken only if Link's
health rose. A heart heals `min(1, max_health − health)`, so one picked up at full health wastes a whole heart.
"Total" heart change = real change (`health − start_health`) + `wasted`. `SpecialistEnv` puts the summary in the
terminal `info['hearts']`; metrics log `health_change_total` and `hearts/{dropped,taken,left,wasted}` per
episode; `evaluate` keeps it per episode and reports `mean_health_change_total` and `hearts_dropped/taken/left`
overall, per room and per start state; runner `RoomRecord`s carry `hearts_dropped/taken/healed/wasted/left/expired`
and `keys_in/keys_out` (Link's natural keys carried into and out of the room, cheated keys left out; `runner.chain_summary`'s
`arrival_keys` counts milestone arrivals by keys carried, so full key carriage is reported separately from reaching
Dodongo).

### Supply (`crates/zelda/src/supply.rs`, round 25)

`SupplyTracker` follows the same room visit for the chain's `RoomRecord`: `kills` (increments of `$627`
WorldKillCount; a step whose hit to Link cleared it counts what remains), `streak_in` / `streak_max` (`$627` on
entering and its highest value in the visit; the game drops a fairy for a drop-capable death that ends while it
reads 16, `zelda-asm/docs/enemies.md` "Drop tables"), `fairies_dropped` / `fairies_taken`, and `drops`: one entry per
heart or fairy that fell during the visit (`kind`, `step` into the visit, `deficit` = max − health then,
`to_drop` / `to_objective` = Link's walking distance in tiles to it and to the route objective's targets then, None
when unreachable, `fate` taken | expired | left | death, `after` = actions until then, `hits` = actions in that
time that cost health). Drops already on the floor on entry are not followed. Fates follow the hearts rule above
(lifetime timer, else a health rise).

### Cheated items (`crates/zelda/src/cheats.rs`)

Bombs ($658), keys ($66E) and rupees ($66D) stay natural (never refilled; `items: {bombs: ...}` only masks the
action) except where the room Link is in needs some. **2.0.2.0: memory is edited only when it matters** (the owner,
Nov 28: "I want to stop editing memory to 'prime' bombs"; decisions 2026-11-28 "What goes into 2.0.2.0"):

- **On demand: bombs, the arrows' rupees, the blue candle's flame** (`CheatLedger::on_demand`, `cheats::OnDemand`).
  Where Link must use the item to progress and holds none, the env tells the session (`Session::set_on_demand`,
  every step with the other masks); the mask lifts the game's own refusal for lack of the item
  (`actions::compute_action_mask_on_demand`;
  every other rule of the kind stands), a replay's MASKS names it `on-demand`, and `Session::act` writes the one unit
  in just before the chosen action plays, if the mask allows that action (`Change::on_demand`; `previous` already
  holds it; a lenient caller's masked BOMB is played as the game would, with nothing written). A bomb comes selected
  on B as well (`SelectedItemSlot` $656 = 1, part of the same cheat: the empty bag took bombs off B,
  asm:StatusBar_CheckMissingItem, and every cheated bomb cost a 124-frame trip to the item screen before; the owner,
  Dec 8); the arrows' rupee selects nothing (an empty purse never takes arrows off B). What is written for an action
  that fails is taken out again, the selection with the unit. The ledger counts that unit a room's grant
  (`CheatLedger::after_action`), so the action's own fall makes it one cheated use; nothing is written up front, so
  nothing is taken back unused but a unit whose press the game dropped (2.0.1.x primed a wall's bomb on entering and
  took it back on leaving: seed 817's 9x17 and 9x20 held one for about a second, never used). One unit at a time:
  none while a room's grant of the item is outstanding. What is taken back is reported (`CheatLedger::returned`: the
  env's terminal info `returned`, training metrics `returned/<item>`, eval records, the backtest).
  - BOMB with an empty bag (`cheats::bomb_required`): in a room whose bomb opens something (`cheats::bomb_opens`:
    `requires_bombs` with a dungeon bomb wall or an overworld rock wall: 0x2c, 0x67, 0:0x05, 1:0x53, 3:0x5b, 3:0x4c,
    4:0x21, 4:0x11, 5:0x66, 5:0x65, 6:0x28, 7:0x69, 7:0x19, 7:0x1a, 7:0x0c, 7:0x29, 8:0x6e, 8:0x4c, 9:0x56 and Dungeon
    9's walls) while it is still shut and the objective targets the wall the route leaves through
    (`env::objective::wall_is_next`: the wall among `route_bomb_targets` and its bomb spot among the wavefront's
    targets, so not during a fight, a treasure, a drop that replaces the exit or another exit), BOMB then kept to the
    wall (`ItemsConfig::bomb_targets`); in a `bomb_weapon` room (Dodongo's 2:0x0e, Manhandla's 3:0x4d) while its boss
    lives and his death is not yet certain (not dying; a Dodongo not bloated with his second bomb,
    `Dodongo_ObjBombHits` $437, asm:Dodongo_State1Bloated_Wait), anywhere in the room (the owner, Nov 23: "we always
    kill Manhandla with bombs [...] I'm fine with cheating bombs when needed here": kept for Manhandla too). Never
    for the 10th kill nor as a weapon elsewhere. Round 40's
    `bomb_rules: {wall_grant: objective}` and its `CheatLedger::follow_objective` went with the priming.
  - ARROW with no rupee (`cheats::arrow_required`): in a game.yaml `arrow_weapon` room (Gohma's 6:0x1c, Ganon's
    9:0x42; their `requires_rupees: 2` and `1` gone) while its boss lives (Ganon until he begins to die), with the bow
    and an arrow, at 0 rupees (the owner's "at 0 rupees"; asm:Arrow_Wield refuses there). Both steps'
    `rupee_reserve` is 0 (Gohma's 1, the rupee kept for Ganon, went: Ganon's arrow comes on demand too); ARROW's
    facings (N under Gohma, Ganon's brown phase) stand. 8:0x4c's Pols Voices get no arrow at all (its step's
    `arrows: false`, `GameCompletion::step_arrows`, mask reason `arrows-off`; its `requires_rupees: 9` and
    `rupee_reserve: 8` gone: the owner, "Arrows aren't needed in that room").
  - CANDLE with the blue candle's flame used (the cheated blue candle; the owner, Dec 11, for the 100% route: "If we
    only have the blue candle and accidently waste its flame [...] let the blue candle go again, but it's now a
    cheated +1 of blue candles"). **Off on every route**: a route turns it on with routes.yaml's top-level `cheats:
    {ROUTE: {blue_candle: true}}` (`game_map::Cheats`, `GameCompletion::candle_cheat`); `d3first` doesn't need it
    (the owner, Dec 11). The blue candle makes one fire a room visit: every fire sets `HasUsedCandle` ($513,
    `Var::CandleUsed`), asm:Candle_Wield refuses the blue candle while it is set (the red one never), and every room
    entry zeroes it (asm:Room_EnterCommon). A fire burns a tree only standing, on its last frame (timer 1), its middle
    within $10 pixels of the tree's on both axes: about 94 frames after the press (asm:Tree_Update, asm:Fire_Update).
    The rule: Link holds the blue candle (`InvCandle` 1), its flame of the visit is used (`GameView::blue_flame_used`),
    and a fire made here would burn the tree the objective heads for (`GameCompletion::candle_facings` not 0: the
    route's `Secret::Burn` tree not yet burned, the objective its stairs, no fire of Link's burning, Link in one of its
    windows), for a family that plays the candle. CANDLE is then offered toward the tree only (the route's CANDLE
    facings, the same aim test as the CANDLE mask's), never as a weapon and never in a dungeon. The "unit" is the
    flame: `cheats::CheatItem::Candles`, whose count is the flame still to make (`CheatItem::count`: 1 with a candle
    held and the flag clear), written in as the flag cleared (`CheatItem::byte`) and spent by the fire, one cheated
    candle. A flame given back whose press the game dropped is taken back at once (`CheatLedger::after_action`,
    counted `returned`), and one whose action ended in another room is returned with nothing written (the room entry
    cleared the flag: `CheatItem::room_bound`): the flag is the room's, so no flame is ever outstanding between
    actions and the state contexts and checkpoints carry none. A route step's `grant:` never names candles. Tests:
    `a_cheated_flame_is_one_cheated_candle`, `the_blue_candle_comes_on_demand_only_for_the_routes_burn`,
    `the_cheats_switch_is_off_unless_a_route_names_it`, `crates/env/tests/candle_cheat.rs` (0x6d's tree on `d3first`
    with the switch on for the test: a wasted flame then the cheated one, the stairs, one cheated candle; none off the
    window, while the wasted fire burns, once burned, at 0x4d's shop tree, with the red candle or the switch off; a
    dropped press; a room entry's natural flame; the switch inert while the flame is unused).
  - Backtest: `scripts/on_demand_backtest.py` walks saved replays and checks every decision with BOMB legal at 0
    bombs (ARROW at 0 rupees) against the rule, from the replays alone (to be run at the end of 2.0.2.0's training).
  Tests: the ledger's and the env's unit tests (`an_on_demand_bomb_is_one_cheated_use_and_never_returned`,
  `a_bomb_is_required_only_at_the_route_wall_or_for_the_weapon_rooms_boss`,
  `arrows_come_on_demand_only_for_the_arrow_bosses`, `on_demand_lifts_the_reserve_and_keeps_the_bomb_to_the_wall`),
  `crates/env/tests/bomb_on_demand.rs` (7:0x1a with the candle to take, 3:0x5b's first pass, 7:0x1a out of the
  cellar, 3:0x5b's last pass with an empty bag), `boss_bombs.rs` (the weapon rooms), `specialist_env.rs`
  (Dodongo's, Gohma's at 0 and 1 rupee, 8:0x4c; a masked BOMB on a lenient env, a trial and a save/load round trip,
  a dropped press; 3:0x5b's cap with a weapon bomb during the wall's blast, 4:0x32's and 7:0x2a's budgets),
  d3first_walks.rs (a budget counted afresh per visit), d9.rs (Ganon's silver arrow).
- **On need: keys** (`cheats::needs`): 1 in a dungeon room whose route step leaves through an edge whose door is still
  locked (the game's door tiles, and no opening animation on it: `$54` 6–8 with `$55`'s bit, the game spends the key
  as it starts), unless Link has the magic key or a key of the room's own can still come (`cheats::room_key_pending`:
  the room's item is a key whose item-taken flag isn't set, lying there, appearing on the clear or riding object
  slot 1's Stalfos; no monster drops a key, asm:Drop_ItemTable): that key comes first, and the cheated one only
  appears once it is taken and spent (back to 0). No action spends a key (Link walks into the door), so the key stays
  a grant on need (the owner, Nov 28: "If no key drops in this room and the door is locked and we are at 0 keys, we
  should grant the key"). The step is the one `GameCompletion::route_edge_exit` picks for the state before the
  objective follows it, so one-room training (the start state's step) and chains (the step of every room entered)
  agree; off the route there is no key need. The loader refuses a step that skips a key room's key (`treasure: skip`
  or `refuse`) while leaving by a locked door: that wait would never end. A grant taken back unused is counted
  (`CheatLedger::returned`); the d3first walks assert none (`d3first_walks.rs`). **The magic key** (`$664`; Dec 11,
  for the 100% run) opens every locked door on touch and the game never reads or lowers `InvKeys` for a door again
  (asm:Door_TouchKey): while it is held no key is needed, granted (by a room or a route step's `grant:`) or counted
  (`crates/zelda/tests/magic_key.rs`: Dungeons 3, 7 and 9's route doors at 0 and 2 keys);
- **On need: the shops' rupees:** the game.yaml `requires_rupees: N` amount of a shop's cave the route buys from
  (round 26: 0x44's cave 80 for the wood arrow, 0x34's cave 60 for the food), until a ware is bought there (the
  overworld room's item flag `$10`, set by any purchase) and not while a rupee change is pending (`$67D`/`$67E`: the
  game adds and takes rupees one per frame; `cheats::shop_need`, overworld only: the loader refuses
  `requires_rupees` on a dungeon room). Walked (`crates/zelda/tests/d7.rs`): from 30 rupees the two shops cheat 50
  and 60.

**Route grants** (round 32, routes.yaml `grant: {bombs: N}`, `RouteStep::grant`; **no route has one since 2.0.0.3**:
the owner, Nov 21, "don't blindly add 8 bombs: the goal is a win without a cheated bomb"; the mechanism and the
replay fields stay, since recorded replays carry them): the first time a run
reaches a step with a grant (`CheatLedger::follow_route`, after the objective has followed the action; at a run's or
episode's start for its start step) the item's *bag* (its count without a room's grant) is topped up to N and the
units added are *route-granted*. The ledger keeps the two kinds as two tallies per item, never mixed: `granted` (a
room's need: taken back on leaving the room, reported by `CheatLedger::granted`, the one `ItemsConfig::bomb_targets`
reads, so a room's bomb still only opens the wall) and `route` (`CheatLedger::route_granted`: outlives the room,
outstanding until used, not bound to a wall: it is the weapon the route gives, kept by the route's `bomb_reserve`
until the fight it is for). A fall uses a room's grant first, then the route's, then Link's own; every granted unit
used is cheated in the room where it is used, and what is still route-granted when a run ends counts nothing. While
a route grant of an item is outstanding, a room's need for it is met by the room's own grant alone (the bag is set
aside): round 32's one grant, 8 bombs at `d3first`'s Dungeon 5 entrance (step 97), reached the Olive Garden whole
while 5:0x66's and 5:0x65's walls granted and took their own bomb. Without it Link opens those two walls with the
bombs he brings and enters the Garden with what is left (`crates/env/tests/d3first_d5_bombs.rs`).
Chain records carry `route_bombs_in` (the route's bombs on entering; `bombs_in` + it is the bag), and a state's
context carries both kinds (`cheats::Grants`: `ChainEnv::context`, a replay STATES record, a chain checkpoint's
`granted` and `route_granted`), so a golden path's next segment continues the bag. A state saved from a run (a
harvest's pre-entry, `CheatStep::left_with`) holds the route's units as Link's own.

`CheatLedger`, shared by `SpecialistEnv` and `ChainEnv` (one per episode or run), runs at episode/run start and after
every action with one rule for every item, writes any change with `Session::apply_ram` and carries the rebuilt state
on (mask, observation; the action's `Change` keeps what the action did, so a grant is never a pickup to the critic).
Below the need, the count is topped up to it and the top-up is *granted* (outstanding). Every fall of the count is a
use (`used`; bombs placed); a fall uses the grant first, and those units are *cheated* uses (`cheated`; a grant
merely given never counts); while the need holds the floor re-arms. A natural rise (a pickup) leaves the grant alone:
the granted units are used first, so a pickup over a cheated bomb still counts that bomb as cheated when it is placed
(0x2c: Link leaves with exactly the 4 bombs he picked up, 1 cheated). Leaving the room takes back what the room still
grants, never natural units nor a route's (above); elsewhere counts go up and down
naturally. Visits count `keys_gained` on natural keys (`CheatLedger::natural`), so a cheated key is no gain.
Reports (`_native.CHEAT_ITEMS` = bombs, keys, rupees: what every route counts): terminal
`info['bombs'] = {used}` and `info['cheated'] = {bombs, keys, rupees}` → training `bombs/used` and
`cheated/<item>` per episode (progress events too); eval records `bombs`, `cheated` and per-visit `bombs_used`,
`cheated_<item>` → `mean_bombs_used`, `mean_cheated_<item>` (overall, per room and start state) and `visited_rooms`
`bombs_used_per_visit`, `cheated_<item>_per_visit` (zelda-map's sidebar shows the non-zero ones); chain
`RoomRecord.bombs_used`, `cheated_bombs/keys/rupees` and `runner.chain_summary`'s `cheated_<item>` totals and
`runs_with_cheated_<item>`; `triforce stats` (`run_stats`) per visit; a replay's CHEATS records and
VISIT records; room events carry the run's `cheated` dict, shown in the watch player's footer (`cheated: 2 bombs, 1
key`, when any): such a game wasn't beaten naturally.
**Which items a record names is the route's** (`zelda::cheats::Counted`, Dec 24; the owner, Dec 22: any% never
carries 100%'s items): a route whose routes.yaml `cheats:` turns the blue candle's on counts `candles` beside the
three, and then, only then, its records carry it: `info['cheated']['candles']`, a room record's and a visit's
`cheated_candles`, a replay's META `cheat_items` (the names its CHEATS `item` byte indexes; a reader knows all
four, `replay::CHEAT_ITEMS`), `_native.route_cheat_items(route)`, `runner.ROUTE_CHEAT_ITEMS`. The ledger that made
the counts says which (`ItemCounts::counted`, set from the route when it starts). No route has the cheat, so every
record today is as it was before the candle cheat was built; the statistics that tabulate cheated items
(`run_stats`, `room_stats`, `land`'s rule, `evaluate`) read the three and learn a route's own item when a route has
one.

Bomb use (`zelda::bombs::BombStats`, `_native.BOMB_STATS`, the owner Nov 11): `placed`, `hits` (credited to the placing
step: every session looks ahead for bombs), `misses` (placed, no hit), `damage` (dealt by those hits, in wood-sword
hits: an enemy's HP lost, a kill's remaining HP), `tenth_kills` (`$50` 9 → 10, any weapon),
`tenth_tries` (placed while the next kill was the 10th), `armed` (the 10th kill made with a bomb: a forced bomb drop),
`picked_up` (bomb pickups), and (round 25) the dropped bombs: `dropped` (bomb drops that appeared), `drop_taken`
(gone with lifetime left, or with Link's count up), `drop_left` (on the floor when Link left the room),
`drop_expired`. Terminal `info['bombs']` holds them next to `used` → training `bombs/<stat>` per episode
(progress events too); eval `mean_bomb_<stat>` and per-visit `bomb_<stat>` / `bomb_<stat>_per_visit`; chain
`RoomRecord.bomb_<stat>`. Chain records also carry `bombs_in` / `bombs_out` (natural bombs on entering and leaving)
and `route_bombs_in` (a route grant's bombs on entering).

Boss fights (`crates/env/src/critic.rs` `BossTransitions`): a Dodongo whose ObjState ($AC+slot) enters 2 was
*stunned* by a bomb's smoke (the sword can kill him then; a stun timer that goes up is a new stun); a rise in
Dodongo_ObjBombHits ($437+slot) means he *ate* (swallowed) a bomb. Counted from these, not from the state pair at
the step's ends, since one step can hold a swallow, the bloat and a stun. The critic
pays `reward-boss-stunned` / charges `penalty-boss-ate-bomb` from the same counts, and the envs total them: terminal
`info['boss'] = {stuns, eats}` → training `boss/stuns`, `boss/eats` per episode (progress events too); eval records
`boss` and per-visit `boss_stuns`/`boss_eats` → `mean_boss_stuns`/`mean_boss_eats` and `stun_kill_rate` (share of
successful episodes with a stun and no swallow: stun-and-sword kills, not swallow kills; overall, per room and
start state), `visited_rooms` `boss_stuns_per_visit`/`boss_eats_per_visit` (zelda-map's sidebar, when non-zero);
chain `RoomRecord.boss_stuns/boss_eats`.

Digdogger (round 24): RECORDER is offered only where a big Digdogger ($38/$39) has not heard the tune
(`zelda::actions::recorder_wanted`; the family needs `items: {recorder: true}`, boss-digdogger has it). The play that
starts his split (FluteUsedState $51B rising from 0 with a big one in the room) pays `reward-recorder-split` (0.75)
once per room and episode; a recorder use is never `penalty-attack-miss`. The small Digdogger ($18) is in
`enemy::BOSS_KINDS`: its hits pay `reward-boss-hit`, and its death is the boss kill for linger's `boss_kill_steps`.

### Locked doors and the magic key (`crates/zelda/src/locks.rs`)

asm:Door_TouchKey as one rule (`locks::touch_key_door`: open, a door command running, the magic key, no key, a key
spent, in the game's order) and the predicates the rest asks it: `opens_locked_doors` (the MOVE mask's doorway,
`GameView::can_pass_doorway`), `locked_doors_open`/`unlockable_doors` (the locked doors the wavefronts take for ways
through: `env::objective`'s PBRS and `target` wavefront, `linger::room_wavefront`, the re-planner's `walkable`),
`search_keys` (the key count the key-aware map search plans with: 99 with the magic key) and `key_door_touch` (the
handler's outcome on the next frame; the look-ahead's `attack::door_touch` runs the same rule). Without the magic key
each is exactly the key-count rule it replaced (`keys > 0`, `keys`), and no `d3first` state holds it, so today's
route plans and plays as before. Shutters, bomb walls and false walls never take a key. Emulator-checked in
`crates/zelda/tests/magic_key.rs`: a locked door of each of the nine dungeons, a frame at a time against
`key_door_touch`, opens with the magic key on the frames a key opens it in and spends none (at 0 and 3 keys), and is
saved open in both rooms; with neither it is a wall; the magic key opens no shutter or bomb wall.

### The economy for a 100% run (`crates/zelda/src/shops.rs`, `potion.rs`; Dec 11)

Not on the route and not wired into any action, mask, observation or reward: today's two purchases (0x44's arrows,
0x34's food) stay a MOVE onto the ware with the rupees topped up by `cheats::shop_need`, and no route takes a potion.
What a 100% run needs is here as rules and a controller-only driver, proven in the game by
`crates/zelda/tests/shops.rs` (from the start state each cave is entered through 0x77's cave mouth with the room id
set to a room of that cave, as `triforce/probe.py` does; a dungeon room by the probe's door method):

- `shops::CAVES`: every overworld cave `$10`-`$23` (selector byte, ware bytes, prices, a first-quest room), checked
  against the overworld block and the cave's RAM; `cave_flags` builds `CaveFlags` as asm:Cave_Init_SetUpTextAndWares.
- A purchase: `shops::deal` (asm:Cave_State2TalkOrShopOrDoorCharge: X exact, Y within 5 of `$98`, no debit pending,
  `InvRupees` >= price, the sword caves' container tests, hints, the money game, the gifts) and `Inventory::take`
  (asm:Item_Take's classes and caps); `Inventory::after` is the settled inventory. `RupeeCount` is
  asm:Inv_ChangeRupees frame by frame (one rupee each even frame, the cap of 255 dropping a credit, the floor of 0
  dropping a debit); `credit`/`debit` the settled purse.
- `shops::bomb_offer`: the `$4F` seller of level 5 `$17` and level 7 `$48` (+4 capacity, refill, 100 rupees tested
  on `InvRupees` alone). `shops::money_game`: the order and amounts drawn from `Random+1`/`+2`, the payout.
  `shops::kills_to_fairy`: the kill counter's fairy at exactly 16 kills since Link was hurt.
- `potion.rs`: `Refill` (asm:World_FillHearts, 43 frames an empty heart), `can_drink`, the letter's place on the item
  screen (`letter_selectable`: hidden under a potion) and `selection_after_last_dose`.
- Drivers (buttons only, any `Nes`): `shops::drive::{until_free, walk_to, walk_onto_ware, buy, until_settled}`,
  `potion::drive::{drink, show_letter}`, and `submenu::select` (the item screen, the same procedure as the
  executor's `select_item`, for the items no action uses yet).

### Lingering (`crates/zelda/src/linger.rs`)

`LingerTracker.reset(state)` / `update(change, hearts_taken=0)` measures progress without changing gameplay.
Progress is a hit/kill, pickup, healing (including pond refills), a new best walking distance to the objective,
or leaving a room. Damage alone is not progress. A frozen wavefront prevents enemy movement and Link's round
trips from manufacturing new best approaches; hits/kills/pickups and objective phase changes rebaseline it, and
(outside fights) so do a change of the objective's targets and a frozen wavefront that can't reach Link.
Phase changes alone do not reset the quiet clock. A progress action's frames do not count toward the quiet
interval it closes. `summary()` returns `max_steps/max_frames`, `tail_steps/tail_frames`, elapsed `steps/frames`,
and nullable boss-kill / heart-container-pickup action/frame timestamps.

Terminal env `info['linger']` and `RoomRecord.linger` carry the summary. Training `linger/{max,tail}_{steps,frames}`
are means over completed room-entry episodes; `linger/worst_{steps,frames}` are maxima across the iteration's
envs. `curriculum/linger/*` is separate; `linger/room/<room>/*` groups by episode entry room, and since round 41 adds
`episodes` and `long_tail_episodes` (a tail above 10 s), where a boss died `kill_episodes`, `after_kill_frames` (the
kill to the episode's end), `long_after_kill_episodes` (above 10 s) and `kill_to_item_frames` (to the heart
container), beside `aimless/room/<room>/{frames,episodes,long_episodes}` (the episode's `zelda::aimless` frames,
above 5 s; docs/lab.md "A teacher's health" tests the long shares as rates). These metrics reach
progress events and the GUI. Eval records retain raw summaries and report `linger_{max,tail}_{steps,frames}` means
and `linger_worst_{steps,frames}` maxima overall, per room and per start state. Older absent measurements remain
absent, not zero. Multi-room env episodes reset their tail on each exit and retain the episode's worst gap;
runner records always describe one visit.

### Aimless walking (`crates/zelda/src/aimless.rs`, round 38)

The owner (Nov 22): Link walking back and forth with nothing to fight and nowhere to go but the goal (the opening
screen before the sword, Dungeon 8's 0x4c after its wall is bombed). Measurement only: nothing acts on it but
`reward.aimless_penalty` (default 0, below).

- **Calm decision.** As it is taken: nothing in the room can hurt Link (`aimless::threatened`: no monster, living
  or spawning and not dying, which takes in a Wallmaster in its wall, a Zora under water, a Leever under the sand;
  no monster shot; no hazard but the cave's standing fires, which hurt only on touch, never move and are walked
  round, and the boulders' invisible generator: traps, boulders, Bubbles and Gleeok's flying heads count); the
  objective is a place that does not go away (`aimless::fixed_goal`: kind `MOVE` (an exit side, the stairs out of a
  cellar, Zelda's tiles), `CAVE` (a cave, stairs, a level entrance) or `TREASURE` (a room's treasure, a heart
  container, the triforce, a key, a shop's ware, the sword in its cave), with targets; never `FIGHT`, whose targets
  move); no dropped item pulls him (`env::objective::pulled`: one the family's shaping makes a target, or one he
  wants, a heart or fairy below full health, bombs below his maximum: dropped items vanish, and walking to one is no
  aimless walk: "walking towards a heart that disappears shouldn't count"); and the objective's own wavefront (no
  dropped items; `linger_wavefront` without the PBRS one) reaches him at a distance above 0.
- **Stretch.** Consecutive calm decisions in one room visit and one objective phase (room, kind, targets, next
  rooms, keys); its wavefront is frozen at its first decision. It ends when a decision is not calm (a monster
  appears, a shot flies in, a pickup starts to pull), the phase changes (a bombed wall opens, the treasure is
  taken), Link reaches the goal (distance 0) or leaves the room, or the visit ends.
- **Per stretch.** *Lasted*: the frames Link had control in its decisions (`Change::control_frames` minus the item
  sub-screen's and the recorder's `menu_frames`). *Needed*: the tiles gained (start distance minus end distance,
  never below 0; leaving by the objective's exit or maze loop ends at 0, any other exit gains nothing on the last
  step) at walking speed, `FRAMES_PER_TILE` = 6 (8 pixels at 4/3 a frame, measured on the env's MOVEs: 64 pixels in
  48 frames in the sword's cave, 16 tiles in 96 frames out of it to 0x77's west edge); a stretch cut by a monster is
  scored to that point by the ground it gained. *Aimless frames* = lasted − needed − `STRETCH_ALLOWANCE`, never
  below 0. The allowance (16 frames, under three tiles' walk) covers lining up on the 8-pixel grid to turn and the
  last MOVE's frames past the tile that ends the stretch: a scripted shortest walk scores 0 (`tests/test_aimless.py`).
- **Companions.** `calm_reversals`: MOVEs opposite to the stretch's previous MOVE; `calm_away`: calm decisions that
  ended farther from the goal than they began, beside `calm_decisions`; `calm_stretches`.
- **Not calm, and why** (each a wait the game forces or a frame Link does not control): the frames after a decision's
  control ends (`frames − control_frames`: a room scroll, the stairs, a pickup's fanfare, the cave's text typing,
  Link frozen by the triforce); the item sub-screen and the recorder's tune (`menu_frames`); standing on a goal tile
  (a block's push time, the whirlwind's spot, a dock warp's spot: distance 0); a shutter still opening or a wall not
  yet blown open (the wavefront cannot reach Link); the old man's text before Link may move (inside the cave's entry
  step); fights, and everything while a monster or shot is in the room.

Carried per room visit as `_native.AIMLESS_FIELDS` (`aimless_frames`, `calm_frames`, `calm_needed_frames`,
`calm_stretches`, `calm_decisions`, `calm_away`, `calm_reversals`) in evaluation visits (and `visited_rooms`'
`<field>_per_visit`) and chain `RoomRecord`s (`ChainEnv`: its tracker resets with each room record, the acting
family's shaping decides `pulled`); `triforce room-stats` adds them per visit, `aimless_frames` summed per room and
`aimless_frames_per_run` per scope, and lists the rooms that waste most. Per decision (`StepInfo.aimless`, the pool's
`Outcome`, `EnvPool.rollout`'s `calm`, `progress`, `waste`; the lab's `calm`, `progress`, `waste` targets): calm,
the frames of progress toward the goal (tiles gained × 6, negative when ground is lost) and the frames the decision
added to its stretch's waste (the rise of lasted − needed so far). The bench reports `aimless_frames_per_visit`.
Simulated env steps (`step_sim`) leave the tracker alone; `_native.Env.aimless` reads the visit so far.

### Bomb windows (`crates/zelda/src/bomb_windows.rs`, `crates/env/src/bomb_windows.rs`; the owner, Nov 23)

The owner's two bomb metrics, for every 250 test, measured before the observation learns "next kill may drop bombs"
and after. His principle: "We are testing behavior based on the obs flags we tell the agent, not on magic unknown
knowledge to it." **A calculation over a replay, nothing more** (the owner, Nov 23): no live counting, nothing
written into the replay; the same rules score every version's replays. The game's rules are in zelda-asm
(asm:Drop_SetUpItem, asm:Obj_EndMetastate, asm:Damage_KillMonster): `$50` HelpDropCount counts damage-free kills
when the hit lands (to 10; harm zeroes it, `$51` and `$627`); `$51` is set by the bomb kill that takes `$50` to 10;
`$52A` WorldKillCycle moves on (0-9) when a death sparkle ends, for every type but a child Gel, a Red Keese and the
dead dummy, and that death's drop is then a fairy (`$627` = 16), else the forced drop (`$50` ≥ 10: bombs if `$51`,
else 5 rupees), else `Drop_ItemTable[group × 10 + cycle]` if the slot's random byte is below the group's rate. Drop
group 2 (blue Octoroks, Moblin `$03`, Lynel `$01`, Vire, Goriya `$06`, Darknut `$0B`, Red Wizzrobe, Gibdo) has bombs
in columns 1, 6 and 8 at 41%; a Stalfos or Gibdo in slot 1 drops nothing, whatever its room (the room's item is
drawn on that monster where the room has one to show, asm:Item_MoveAndDrawRoomItem).

- **Metric A, the 10th-kill bomb** (`tenth_bomb_window`): `$50` = 9, a bomb of Link's own in the bag (the bag less
  the cheated wall bombs not yet spent: a replay's EDITS raising `$658`), and the bomb mode is not `never` (every
  other mode allows the 10th kill's bomb). Today's observation shows it (`next_kill_arms`, `help_count`).
  Resolution, the first event wins: the 10th kill by a bomb (`$51` set) → **armed**; a bomb placed in the window
  that ends (explodes, or is in the air when Link leaves the room) with no 10th kill and no wall opened (a dungeon
  bomb door turned open, an overworld secret flag `$80`) → **missed**, and a new window opens if Link is still on 9
  with bombs ("each new chance counts"); a bomb that opened a wall → ignored, the window stays; the 10th kill by any
  other weapon → **other**, whatever it killed (a Keese, a Gel: the record names it). Leaving a room is nothing (the
  streak carries on). No bomb of his own left (the last one spent on a wall) or the mode `never` while still on 9:
  the window **pauses** and resumes as the same window (a 10th kill or harm while paused: `paused-out`). Harm first:
  `lost`. **Full bag** (Metric A): the bag on the frame before the resolving action (before the bomb was placed,
  before the other weapon's 10th kill landed), the bag Link chose with: it answers "was spending a bomb worth
  anything" (the owner, Nov 23): with a full bag a bomb 10th kill goes 8 → 7 → 8 (the forced four capped at the
  bag), nothing gained and the 5 rupees lost. Judged at the close it would never read full after a bomb (8 → 7). The
  forced drop is followed (`drop`: `pending`, `fell`, `taken`, `wasted` (expired or left), `lost` (harm or the
  fairy before it fell)).
- **Metric B, the bomb carrier** (`bomb_carrier_window`: the observation's `bomb_carrier` column and the route's
  carrier targets call it too, one definition): the cycle reads 0, 5 or 7 and no death sparkle that will move it is
  under way (else the cycle speaks for a kill already made; with it a kill streak of 16 and a death pending, a
  forced fairy, is out like 15); no forced drop overrides the table (`$50` < 9 and `$627` ≠ 15); the bag is not
  full; an **eligible carrier** lives (a group-2 type, not the slot-1 Gibdo where the room's treasure was seen on
  it in this visit, schema 12: where none was seen it counts like the others, as the agent is told, and its death
  is a `hit` that brings no bombs; a Vire only with the magic sword or with BOMB allowed by the rule and a bomb of
  his own: else it splits into Keese); and a **choice** exists: the objective Link was given at that moment is not
  FIGHT (MOVE through 3:0x5b or 0x69 on a crossing counts like 6:0x78), or a monster
  whose death moves the cycle and is no carrier lives too. Bubbles, traps, fires and Gleeok's flying heads are no
  monsters on either side. An open window stays open through a pending death. Resolution: the next death that moves
  the cycle (attributed by slot: the slot turned into a dropped item, whose Item_ObjMonsterType `$412` names the
  type, or its sparkle ended) is a carrier's → **hit** (one step killing a carrier and another: hit), anyone else's
  → **miss**; Link leaves the room first (another room, or any transition frame: a maze loop) → **left**, credited
  to the room left; harm changes nothing. A window whose conditions end with no death pending: `closed`. Full bag:
  at the close (the kill does not change the bag; the carrier's drop comes after). `drop` follows a hit's bombs.
  What a player saw is not in one frame's RAM: `env::bomb_windows::BombFrames` keeps a watch of its own, fed every
  frame of the replay as the env's was. One rule scores every version's replays, so a replay of schema 11 or older
  (whose network was told the slot-1 Gibdo is never a carrier) is judged by schema 12's list in a Gibdo room entered
  with no treasure on a monster: its windows there are not what that network was shown (on `d3first`: 5x47, 5x26).
- **Dodongo's rooms** are outside both metrics (his own bomb rules): nothing opens or closes there; a window open
  on entering (or when he appears) is `suspended`, and after Link leaves a new one may open.
- **Frames, not steps.** `zelda::bomb_windows::BombWindows` takes every frame of a replay: play frames (modes 5, 9,
  11, dying, game over) are counted, each pair of consecutive ones a `Step`; transition frames (a dungeon's entry, a
  scroll, stairs, a cave door) end Link's stay in the room; the rest are skipped. Link's death ends the counting; a
  window open at the replay's end is `open-at-end`. What RAM does not hold is what the env told the agent at each
  decision, from the replay's targets stream (`env::bomb_windows::StepFacts`: the objective is FIGHT; BOMB not
  blocked by a bomb-rule reason, `never`, `tenth`, `required` or `reserve`, for a Vire; the mode is `never`, for
  Metric A, since a decision taken on 8 kills holds for the frames on 9 within its action), in force from the
  decision's frame to the next.
- **The output is a list of windows**, one record each (`_native.replay_bomb_windows(data, facts)`,
  `triforce.bomb_metrics.score_replay`): `metric` (`tenth` | `carrier`), `open_frame`, `open_room`, `close_frame`,
  `close_room` (the credit: the room where it closed), `outcome` (`armed`, `missed`, `other`; `hit`, `miss`,
  `left`; not opportunities: `lost`, `paused-out`, `closed`, `suspended`, `open-at-end`), `killed_type` and
  `killed_slot`, `full_bag`, `drop`, and the run's `seed` and `replay`. Counts are sums over the list, per run, per
  room and per batch, always with and without the full-bag windows (`python -m triforce.bomb_metrics REPLAY...
  --out bomb_windows.jsonl`, beside the 250 test's JSON).
- **The carrier targets** (round 40, the fresh generation; routes.yaml `bomb_rules: {carrier_targets: true}` on
  `d3first`, a step's `carriers: false` opts out; decisions 2026-11-23 "The fresh generation's Dungeon 3"): Metric
  B's window is also the observation's `bomb_carrier` column and the route's targets, one list
  (`zelda::bomb_windows::bomb_carriers`). In a dungeon room the route crosses (objective MOVE on a route step, not a
  cellar) every monster it names is a target beside the exit (`GameCompletion::objectives`, role `monster`), with
  the bag as Link's own bombs and no weapon bomb (`fights_only` caps a crossing's mode, so a Vire counts only to the
  magic sword); the dropped bombs are taken as under a floor (`Objective::bag_drops`: once no fight, the only
  targets while reachable). When the kill is made the cycle moves on (with a drop or without: a Red Darknut's
  table drop is a 41% draw), the window closes and the room is a plain crossing; a Zol split by the sword and its
  child Gels move nothing, a Gel does. 3:0x69's two steps opt out (its line, no hit), and 6:0x2c's Wizzrobe
  crossing (2.0.3.0, the owner, Dec 4: "mostly it's a quick left then up"). **The carriers end with the step's
  goal** (2.0.3.0, the owner, Dec 4, 5:0x65 eastbound: "Once the bombs are grabbed from the gibdo, the ONLY reward
  shape should be heading to the exit"; `GameCompletion::step_goal_met`): once the room's treasure is taken in this
  visit on a step that takes it (its item-taken flag clear on entering, set now) or Link's own bombs went up in the
  room, no carrier is a target (no aim, no PBRS) on any step: the exit alone. The `bomb_carrier` column still names
  them. **Dungeon rooms only, on
  purpose**: the overworld's carriers are group 2's Blue Octoroks, Blue Moblins and Blue Lynels; as targets they
  would steer Link into fights the route never asks for, and before Dungeon 3 every such kill moves the drop cycle
  off the 0 that 3:0x5b's first Darknut needs (the owner: no kill before 0x5b).
- **Link's own bombs** (round 40, Carrier40b): every "is the bag full" test of the route's rules counts the bag
  less the cheated bombs in it (`CheatLedger::outstanding`, told to `GameCompletion::set_cheated_bombs` before every
  objective by the specialist env and the chain; `Objective::own_bombs`): the floor's decision on entering and its
  `{if_bombs_below: max}`, the carrier window (`bomb_windows::carrier_window_possible`), the drops wanted and made
  targets (`env::objective`), the critic's `penalty-left-drop`. Before, a cheated wall bomb in a bag of 7 read full
  and closed the carrier window. The observation's `bombs` still reads the bag; a tool without a ledger (the
  bindings' `observe`, replays) counts the bag as Link's own.
- **The last pass's wall first** (round 40, Carrier40b; routes.yaml `bomb_rules: {wall_first_rooms: [3:0x5b]}` on
  `d3first`; the owner's ordering, decisions 2026-11-24 "Dungeon 3's bombs": "7 is if we didn't drop to 4, and had a
  bomb to use on the wall THEN pick up the treasure bomb drop"): on a step that leaves such a room through its own
  bomb wall, while the wall is intact and taking the room's bombs first would overflow the bag (Link's own bombs +
  `ROOM_BOMBS` (4) > the bag's size: 5 or more), the room's bombs are no target, neither the treasure nor a fight for
  it (`GameCompletion::wall_first`); the floor is judged on his own bombs at every decision there
  (`GameCompletion::wall_first_step`), so once the wall's bomb is laid the bombs are fought for and taken. Nothing
  else is forced: in with 5 to 8, the wall, the fight, the bombs, out with 8; in with 4, the fight, the bombs, the
  wall, out with 7; in with 0, the fight (no bomb in the bag), the bombs, the wall by one of them, out with 3. Before
  (2.0.0.6's floor judged on entering) a full bag crossed the room, left its four and came out with 7. `d2first`
  names no such room.
- **The wall before the fight** (2.0.3.0; routes.yaml `bomb_rules: {wall_fight_rooms}` lists 1:0x53 on `d3first`,
  decisions 2026-12-05 "Stage 1's open choices", and 9:0x56 since 2.0.4.0, the owner, Dec 8: "Just like 1x53 we need
  to focus on getting the bomb down first then fighting", its bomb for time, not kills;
  docs/experiments/wall-fights.md; the owner, Nov 30: "push hard north, drop the bomb to open the wall (hopefully
  kill stalphos with the bomb too) and fight stalphos while waiting for the bomb to go off"): on a step that leaves a
  listed room through its own bomb wall, while the wall is intact and no bomb has been laid at it this visit, the
  room objective is none (`GameCompletion::wall_before_fight`): no fight, no treasure, so the objective is the way
  out, the spot the wall is bombed from, with the room behind it the next room. The mask and the cheat ledger follow
  from that as in any room the route crosses to a wall: BOMB is kept to the wall, and with an empty bag it is offered
  on demand (`env::objective::wall_is_next`). A bomb laid in the wall's reach, Link's own or the on-demand one
  (`GameCompletion::laid_at_route_wall`), ends it for the visit and the room is played in today's order while the
  fuse runs (asm:Bomb_StateTimes: the blast 48 frames on; asm:Bomb_TryOpenWall and asm:Door_Update: the wall open 80
  frames on). With no bomb of his own Link keeps today's order on a step that takes the room's own bombs (3:0x5b:
  the fight's four open the wall, nothing cheated); 3:0x5b's floor and its `wall_first_rooms` ordering are judged as
  before. `crates/env/tests/wall_fights.rs` plays the four rooms both ways.
- **The finder and the visit's wall bomb** (`crates/zelda/src/wall_fights.rs`, `triforce/wall_fights.py`):
  `wall_fights::wall_steps` lists every step of a route that leaves through a wall a bomb opens with what it is
  (`fight`: it opens the wall on that visit and the plan fights the room; `open`: an earlier step opened it, from
  either side, asm:Door_Update; `empty`: no monster on the visit; `crossing`), from route data alone
  (`_native.wall_fight_steps`, `python -m triforce.wall_fights rooms [--all]`). A chain's room record holds the
  visit's bombs at the wall its step leaves through for any model (`wall_bomb_laid`, `wall_bomb_laid_frame`,
  `wall_bomb_laid_alive`, `wall_bomb_hits`, `wall_bomb_kills`, `wall_bomb_opened`, `wall_bomb_open_frame`:
  `wall_fights::WallBombStats`, fed by `GameCompletion::wall_event`; hits and kills are the look-ahead's own credit
  on the step that laid the bomb, `wall_fights::look_ahead_hits`: its bomb's prediction (`Change::credit`), so a
  beam's or a sword's hit landing on that step is left out, which `bomb_hits` counts); `python -m triforce.wall_fights records RUNS.jsonl...` prints the
  fight rooms' table from chain records, and `... passes REPLAY...` (a queue job for many) reads any replay frame by
  frame, a take of the owner's as a chain's: each bomb, the wall it reaches, the monsters inside its blast and those
  it hurt and killed, the frame the wall opened (`BombWatch`, RAM alone).

### Route goals (`crates/zelda/src/goals.rs`, `run_stats.py`; round 40)

The owner (Nov 23): "You may even want to start tracking goals of screen wrap and 'no kills'", and "it is a metric to
check later, so tracking is important". One mechanism: what a route step expects of a visit is read from the
route's data (`goals::step_goals`, on the route's own map; `_native.route_steps` lists it as `goals`), what the visit
did is followed beside it (`goals::GoalTracker`, in the chain beside the supply tracker), and both go into the room
record as `goal_*` (`env::chain::RoomRecord::goals`; `runner.RoomRecord`, None in older records).

- **Expected:** `wrap` where the exit the step leaves by is reached only by a screen wrap (game.yaml `wrap: true`,
  a wrap exit: 0:0x75 W; `wrap_in`: 0:0x55 W, and 0:0x76 W through the fresh generation's route patch); `no_hit`
  where the (non-cave) room has a planned path (`path_costs`: 3:0x69's line, 5:0x37's column, 0:0x17, 0x1f, 0x21,
  0x27); `carriers` where the carrier targets apply and the room's data names a carrier type
  (`bomb_windows::BOMB_CARRIER_NAMES`). Every visit whose objective was never FIGHT is one the route crossed: no kill
  is expected there but the carriers aimed at.
- **What happened:** `goal_wraps` (wraps and wrap exits completed), `goal_fought`, `goal_cycle_in` (WorldKillCycle
  on entering), `goal_cycle_kills` (deaths that moved it, `bomb_windows::cycle_deaths`: the kills the drop plan
  counts, unlike the record's `kills`, `$627` increments, which counts a split Zol's Gels), `goal_carrier_in` /
  `goal_carrier_seen` (a carrier aimed at on the first decision / any), `goal_carrier_kills` (deaths of monsters
  aimed at as carriers), `goal_carrier_bombs` and `goal_carrier_bombs_taken` (their bomb drops, followed as
  `bombs::BombStats` follows every bomb drop). Hits are the record's `hits`.
- **The walk and the room (round 46**, the owner, Nov 26, of the new teachers in rooms the route only crosses: "I
  want to see how far out of the way they go [...] Is it clearing the room?"): `goal_alive_in` / `goal_alive_max` /
  `goal_alive_out` (living monsters, not dying, Bubbles and the other hazards aside: on the first decision, at most,
  on the last decision in the room; cleared = 0 out of a room that had one); the way out (`goals::way_targets`: the
  objective's targets that lead out, an exit side, bomb wall, push block, stairs, cave, dock, secret or Zelda, never a
  monster, a dropped item, the room's treasure, Gohma's stand, the Wallmaster's lure, the whirlwind's row or the dock
  warp's spot, which follow Link; without one, as while `carriers: fight` hides the exit, the sides toward its next
  rooms; a decision naming none keeps the last; a new way keeps the visit's start): `goal_way_known` (it was
  reachable from the start), `goal_way_in` (the shortest walk to it in 8-pixel tiles from where Link stood when a way
  was first known: a TREASURE objective names none, so in a room whose treasure the step takes it counts from the
  pickup tile and the walk to the treasure is no detour), `goal_walked` (tiles walked in the room, an in-room screen
  wrap none), `goal_detour` (the most the shortest walk from that spot to the way out through a tile Link stood on
  is longer than the shortest walk);
  `goal_away_frames` (frames of actions that ended farther from the way out than they began) and
  `goal_away_free_frames` (those begun with no bomb reason, `goals::bomb_reason`: no carrier or dropped bombs aimed
  at, the next kill not the 10th with bombs in the bag, no forced bomb drop armed); `goal_reason_kills` (drop-cycle
  deaths in actions begun with a bomb reason).
- **Read:** `triforce stats show` has a "Route goals" table by step (visits, crossed, kills a crossed visit carriers
  aside, the crossed visits that killed, that left the room empty, their detour and frames away without a bomb
  reason, the cycle on entering by value, wraps taken of those expected, visits without a hit where expected,
  carriers in / aimed at / killed, their bombs taken of dropped); `compare` pairs four per-run measures (kills where
  the route crossed, expected wraps not taken, hits in rooms with a planned path, carriers' bombs taken) and puts
  both files' goal tables side by side. Chains only: an evaluation's visits carry no goals.

### Experimental reward and cutoff controls

`reward.block_reward` (nonnegative, default 1) multiplies `REWARD_MEDIUM` for each confirmed shield collision,
advancing combat decay separately at the collision's room; with `reward.block_own_decay` (round 40, "The Goriya
teacher"; default false) the block's value decays on the room's own count of blocks instead of the combat count hits
and kills share (on that count a block late in a long fight pays a sixteenth or less); every block still advances
the combat count, so hits and kills pay the same either way. The detector (`crates/zelda/src/blocks.rs`) checks consecutive executed RAM frames:
projectile transition signature, shield eligibility/facing/proximity and this frame's `$604` parry request.
Delayed `$605` audio, Darknut/immunity clinks, natural boomerang returns and unrelated disappearance are not enough.
The executor does not replace the user's frame callback, change inputs/timing, or collect speculative look-ahead.

`reward.decay_beyond_health` (default off, absent from the JSON then; `env::fight`, docs/wand-swing-study.md 6.4) has
every combat reward of a room decay by the health taken beyond what the first monster of each object slot came in with,
not by the hits made; what splits off a Vire or a Zol adds its own. Parries then decay on their own count, as with `block_own_decay`.

`reward.quiet_enemy_penalty` (nonnegative, default 0) adds that cost per action after the shared quiet tail exceeds
the existing room-stall grace, only while living targetable enemies remain. `critique_gameplay` requires the
caller's measured `quiet_steps`; the env passes its already-updated tracker, without a second progress counter.
Hits/pickups/real approach reset the shared tail; damage and round trips do not. Any living, non-dying monster
counts; there is no cost for post-fight pickup time. This is separate from the existing room-stall ramp and
remains default off.

`reward.nearby_items` (default false) adds heart/clock overlap tiles to the objective's PBRS targets alongside
exits. Multi-source walking distance picks the nearer target; the task, accepted exits and observation schema do
not change. This is not the old heart-only objective.

`reward.item_targets` (default false) makes every dropped item (bombs, rupees, clock, heart, fairy; not the room's
treasure) a PBRS target the same way, hearts and fairies only while Link is below max health (they only heal). A
lying clock is none while a Wallmaster is still to come, and the wavefront goes round its fence (2.0.3.0: every tile
from which Link or his swing would take it, "The clock fence" above; until then the tiles on which he would touch it),
so no lure spot inside it is a target (`objective::clock_is_a_trap`, round 26: under the clock a hand that comes out
stays two squares inside its wall, out of the sword's reach, and the room can't be cleared). 2.0.4.0: nor, while the
objective is a fight, while taking it could strand the fight (`GameView::clock_would_strand`: a live monster a long
walk away, `GameView::monster_beyond_walk`, Link's walk to it in plain steps at least `LONG_WALK` more than the tiles
between them or none; or a Keese in a room with water, which may freeze over it; the 2.0.3.0 review's 4:0x31, a Red
Keese frozen beyond the water that the network never walked round to). Then every lying clock is fenced as a
Wallmaster's is too (`objective::walk_fence`, `Session::set_walk_fence`: the mask, the executor and the path search;
the observation's grid does not draw that fence).
`reward.fixed_pickup_reward` (default false) pays `reward-gained-health` a flat `REWARD_MAXIMUM` for any health
gained instead of 0.25–0.75 scaled by how hurt Link was. Both are the round 10 §8 heart experiments' controls.
`reward.keep_fairy` (2.0.4.0, W6; on in every d3first task through `_generation.yaml`; default false): a kill that
throws the 16th-kill fairy away pays no hit term (`reward-hit`, `reward-beam-hit`, `reward-beam-distance`,
`reward-beam-kill`, `reward-bomb-hit`: withheld, no penalty, no miss): at a damage-free streak of 15 one of two or more
kills in the step, or a type that never drops while one that can drop the fairy is left; at 16 any kill while the
16th's drop is pending (a drop-capable monster in its sparkle: the 17th kill comes before the drop is decided). A
shot lined up on a monster it spares neither pays `reward-beam-timed` nor charges `penalty-beam-unfired`.
`reward-wall-bomb-kill` and `reward-clump-kill` are left as they are (their own switches' plans). Taking a fairy
(seen, not predicted) pays `reward-gained-fairy` once, what a heart heal pays at the step's start (`REWARD_SMALL` at
full health); its healing goes on paying `reward-gained-health`. The fight's targets follow it (above).
`reward.cellar_keese` (2.0.4.0, W3, the cellar stall, `~/zelda/research/cellar-stall.md`; on in
`equipment-room@d3first` with `aimless_penalty` 0.006, `no_damage_steps` 150 and both cuts hard failures; default
false): in an underworld cellar whose objective was the way out as the step began (`aimless::cellar_exit`: the item
taken, or a tunnel) a Keese pays no hit term and no shot lined up on one is paid or charged, and no Keese makes the
decision uncalm for `penalty-aimless` (`AimlessState::of_cellar`; training envs only, the chains' aimless records keep
`AimlessState::of`).
The Wallmaster shaping (`critique_wallmaster`; 2.0.4.0, T2, C93): `penalty-fighting-wallmaster` /
`penalty-moved-onto-wallmaster` (`REWARD_TINY`) for a step that ends where a hand would come out
(`object_rules::wallmaster_lets_one_out`: exactly flush, not in a corner square) with a hand waiting in its wall or
one come out in the step (a hand leaves the wall on the very frame the rule holds, so no step's end shows the shared
`$29` timer at 0 there), `reward-moved-off-wallmaster` for a MOVE off such a spot; Link's tile the objective's is
exempt. `penalty-lost-beams` (2.0.4.0, W7) is paid when a hit takes away `GameView::holds_beams`.
`reward.drops_first` (round 25, boss-manhandla; default false): once the objective is no fight, the wanted drops
(bombs below Link's bomb maximum, a heart or fairy below max health; `objective::wanted_drop`) replace the
objective's PBRS and `target` destinations until they are taken or gone, so Link takes them before the treasure and
the exits (chains build the `target` wavefront the same way); with it, dropped bombs at the maximum are no target.
`reward.left_drop_penalty` (default 0) is `penalty-left-drop` per wanted drop with 16+ lifetime ticks left on the
floor when Link leaves the room (hearts and fairies alone in a task with `drops_left_price`).
`reward.heal_targets` (default false; round 25) makes dropped hearts and fairies alone PBRS targets while Link is
below max health (`item_targets` includes them): for the overworld families, whose rupees and bombs `item_targets`
would chase.
`reward.boss_ate_bomb_penalty` (default 0.5, ≥ 0; 0 drops the term) is `penalty-boss-ate-bomb` per step in which a
Dodongo swallowed a bomb (round 12).
`reward.sword_blocked_penalty` (round 38; default `REWARD_TINY` = 0.05 in every family, ≥ 0; 0 drops the term) is
`penalty-sword-blocked` per step in which a Bubble's touch landed (`zelda::Change::bubble_touched`: the flashing
Bubble's `SwordBlockedLongTimer` `$4C` rose, 0 → `$10` or reloaded to `$10` while it ran down, or the red one's
`IsSwordBlocked` `$52E` was set). A touch costs no health, so `penalty-lost-health` never saw it; it blocks the sword
151-160 frames, shoves Link and makes him invincible `$18` frames (asm:Bubble_Update, asm:Link_HarmByObjType), so
two touches are at least 24 frames apart: one payment a touch, a second touch while blocked pays again (it restarts
the block), two inside one step pay once. Flat, not priced by the heart value: the touch changes no hearts, the
hits it leads to are priced when they land. Counted beside the hits: the visits' and chain records'
`bubble_touches` and `sword_blocked_frames` (frames of the steps begun with the sword blocked), the evaluation's
`bubble_touches_per_visit`, the pool's `Outcome.blocked` (the lab's `blocked`, `tried_blocked`).
`reward.aimless_penalty` (round 38; default 0, ≥ 0) is `penalty-aimless`, per frame a calm decision adds to its
stretch's waste ("Aimless walking" above: lasted − needed so far, never charged while anything in the room can hurt
Link), times the shaping scale; over a stretch it sums to about the stretch's aimless frames before the allowance.
Training envs only (`SpecialistEnv`; a chain's `RewardTrack` does not record it).
The owner's Darknut lesson's two proposals (round 40, Darknut40; `zelda::darknut_rules`; all default 0, off):
`reward.chase_penalty` is `penalty-chase`, the value times the step's frames and the shaping scale, on a step that ends
with some Darknut set to reverse onto Link at its next grid point (`darknut_rules::chasing`: `zelda::chase::TurnAt`'s
`reverse_link`, the condition `entity_chase` shows; asm:Wanderer_MoveAndTurn's homing turn); training envs only.
`reward.bomb_catch_min` withholds `reward-bomb-hit` and the step's `reward-hit` from a bomb whose own look-ahead's hits are
fewer; `items.bomb_catch` offers a `free` family's BOMB only facing where `darknut_rules::bomb_catch` counts that many
monsters (each walked straight on at its q-speed through the blast's frames, out of its flash, not bomb-immune, a
Darknut not facing against the bomb; MASKS reason `bomb-catch`; `Session::set_bomb_catch`, set by the env and the
chain every step). Both are lifted where one bomb is right (`ItemsConfig::bomb_catch_in`,
`GameplayCritic::short_catch`): a boss hit or alive, the 10th damage-free kill's bomb, a `requires_bombs` room, BOMB
kept to bomb targets.
The clump spot (Clump58, round40.md §7e; `zelda::clump`; off by default, absent from the task JSON while off):
`reward.clump_spot: {pull, kill}` (each ≥ 0) on a step that begins with the objective FIGHT and a Darknut in the room
(not dying). The spot is Link's corner in X 120-128, Y 117-141, round the point (127.5, 127.5) where he and his mirror,
the monsters' two chase targets, meet (asm:Mode5Play_UpdateWorld@CheckChaseTarget); held there, the most Darknuts
gather round him in every fight room where it can be reached (`scripts/experiments/r58_clump_map.py`). `pull` is
`reward-clump-spot` / `penalty-clump-spot`, the value times the fall over the step of the 16-pixel squares from Link's
corner to the spot's nearest point (a potential's difference), not on a step that enters a room, loses health or ends
the fight; `kill` is `reward-clump-kill`, the value per Darknut's worth of health the step's credited hits take
(each hit's damage over its full health, red 4, blue 8 wooden-sword hits) when the step begins in the spot. Both times
the shaping scale; training envs only. A chain's room record counts the fight from the spot for any model
(`clump_hits`, `clump_spot_hits`, `clump_kills`, `clump_spot_kills`, `clump_fight_frames`, `clump_spot_frames`:
`zelda::clump::ClumpStats`, a step counted by where it began).
The wall bomb's kills (2.0.3.0, docs/experiments/wall-fights.md; off by default, absent from the task JSON while off):
`reward.wall_bomb_kill` (≥ 0) is `reward-wall-bomb-kill`, the value per monster the bomb laid at the wall the route
leaves the room through kills, as the look-ahead credits the step that lays it (`GameCompletion::wall_event`,
`zelda::wall_fights::look_ahead_kills`: the kills of that bomb's own prediction, `Prediction::kills`), times
the shaping scale, beside what any bomb pays (`penalty-bomb-used`, `reward-bomb-hit`); training envs only. It is part
of what the laying step is paid for the bomb's prediction, so a predicted kill that doesn't land is taken back with the
rest (`penalty-unlanded-credit`, "The look-ahead's settlement" below; until 2.0.3.0 the term was refused at load for
want of that take-back, wall-fights.md §9, arm B).
The sword through Patra's orbiters (2.0.4.0, W2; the owner, Dec 8: "link didn't sword through the 'bees' to avoid
damage when bypassing him"; off by default, absent from the task JSON while off, 0.5 in `patra@d3first`):
`reward.orbiter_hit` (≥ 0) is `reward-orbiter-hit`, the value per Patra child (`$25`/`$26`) a SWORD or BEAMS step hits
while the step's objective is no FIGHT (a crossing: 9x16 passed with 4 bombs or more, 9x61's passes), for the first
`env::critic::ORBITER_HITS_PAID` (4) such hits a room in the episode, beside the hit's own `reward-hit`, inside the
step's clamp (`GameplayCritic::critique_orbiter_hit`; `crates/env/tests/orbiters.rs` on two recorded crossings, one
swing killing a child). A hit child flashes about 32 frames and touches nothing meanwhile.
A wasted key (2.0.4.0, KeyWaste; PPORun1's find in PPO arm G: Link unlocks 7x1b's N door as well as the route's E
door in 39 of 724 visits, reaches 6x79 with no key and the key is cheated there; off by default, absent from the task
JSON while off): `reward.key_waste` (≥ 0) is `penalty-key-wasted`, the value per key a step spends on a locked door
that is not the route's way out of the room, times the shaping scale, outside the step's clamp
(`GameplayCritic::critique_wasted_key`). A key is spent on a door when Link's keys fall in a step inside one dungeon
room and that door goes from shut (`zelda::cheats::door_still_locked`: its tiles locked and no opening command for it)
to opening or open (asm:Door_TouchKey lowers `InvKeys` on the frame it starts the opening). The route's way out is the
door to one of the objective's `next_rooms` (an off-route re-plan's exit too) or the route step's exit
(`Objective::route_exit`, `GameCompletion::route_edge_exit`: a FIGHT's and a TREASURE's `next_rooms` are empty). The
objective the step began with decides, so in a room the route passes twice a door only a later pass leaves by is
charged (1:0x73's N door on the pass out S, `keep_out` there, is the one the door trick opens for free). Never
charged: an open door (the trick's, drawn open and saved on the way back in), the keyless pass (a door command
running lets Link through it shut), the magic key (it opens a locked door and spends none), a step that changes room.
Why a price and not the mask: `keep_out` (game.yaml; the MOVE veto of a doorway the route must not open, 6:0x29 N)
changes the mask and where MOVE ends for every network in the room, and the owner's rule (AGENTS.md, "The full model
is offered valid plays and must choose correctly", Dec 12) leaves a valid play offered: a door the route doesn't take
gets this price, not a new `keep_out`. The price proposed for the union arm's goriya overlay is 1.5: the door pays
`reward-opened-locked-door` (0.5) on the step it finishes opening (8 frames after the spend, a later step), so the
pair nets −1.0, the undoing of a key pickup (`reward-gained-keys`, 1.0) and twice a wasted bomb the route needs (−0.5:
a key is rarer, the room item the only one, asm:Drop_ItemTable drops none) for a key the route's exact ledger misses
later as a cheated one, a twentieth of a death's terminal (20). `crates/env/tests/key_waste.rs` plays it on 2.0.4.0's
arm G in 7x1b (seed 1089's clip in the corpus) and on Dungeon 1's entrance. From 2.0.5.0 the d3first generation prices
it at 5.0 in every task (`_generation.yaml`; goriya's 1.5 gone), pinned by `tests/test_key_waste.py`.
The Goriya teacher's penalty (round 40, "The Goriya teacher"; the owner, Nov 26: "penalize attacking near projectiles
if there's no enemies near the agent, and let the getting-hit penalty do the rest if there are nearby enemies"):
`reward.exposed_attack_penalty` (default 0, off; ≥ 0) is `penalty-exposed-attack`, the value times the shaping scale,
on a decision that drops the shield (`zelda::exposed::lockout`: SWORD and BEAMS 13 frames, BOMB, BOOMERANG and ARROW
12) made with a harmful shot near, no monster near and, for a ranged attack, none aimed at (`zelda::exposed`, read
from the state the decision was made in). A shot is near when, flying straight at Link at its own speed (its
direction not read), it would pass the touch test (middles within 9 px on both axes: Link's box) before the lockout
ends and after his invincibility; a monster (active, not dying) when, walking straight at him at its q-speed, it is
inside the box of a swing in one of the four directions by the swing's last hitting frame (11: the sword's point,
asm:Sword_LinkToWeaponOffsetsX/Y, within `$10` along and `$0C` across, asm:Collision_CheckStabVsMonster); an
attack is aimed when a monster's middle lies along it within the weapon's hit threshold across (sword shot `$0C`,
arrow `$0B`, boomerang `$0A`, the wooden boomerang's reach). Training envs only; `_native.exposed_probe` judges
recorded decisions (`scripts/experiments/r48_exposed_attacks.py`).
The sword-shot terms (round 38, "Beams at range"; `zelda::beams`; each ≥ 0, 0 drops it, defaults in every family):
`reward.beam_kill_reward` (default `REWARD_MEDIUM` = 0.5) is `reward-beam-kill` on a step that fires a sword shot
(`beams::fired`: BEAMS from a state with the beams ready, the shot's slot flying after) when a hit credited to it (the
look-ahead's, on the firing step) kills a monster, not a boss, that stood out of melee range (`beams::MELEE_REACH`,
32 pixels corner to corner: the swing reaches about 29), decayed with the room's combat rewards; beside
`reward-beam-hit`'s 0.5 it fills the step's clamp, where a melee kill pays `reward-hit`'s 0.25.
`reward.beam_timed_reward` (default 0.1) is `reward-beam-timed` on a shot fired in a direction the decision's
projection had meet a monster out of melee range, hit or not (the owner: "reward timing beams that WOULD intersect
even if the enemy turns the other way"), decayed on its own count per room after 8. `reward.beam_unfired_penalty`
(default 0.02) is `penalty-beam-unfired` on a MOVE or WAIT from a decision lined up so with the shot ready: 25 of them
cost what one hit does (`penalty-lost-health` 0.25 a half heart plus `penalty-lost-beams` 0.25), so a dodge always
pays more than a shot that walks into a hit. The projection (`beams::shot_meets`, `lined_up`): per cardinal the
attack's turn frames and Link's place at the press (`attack::press`), the shot made 12 frames later 16 pixels ahead,
3 pixels a frame to the room's weapon bounds (asm:Room_BoundDir), its hit point within 12 pixels of a monster's
middle on both axes (asm:SwordShot_CheckMonsterCollision); each monster carried straight on at its ObjDir and
q-speed (`contact::velocity`), a walker stopped where a wall stops it (`contact::travel`); only monsters the shot can
hurt (active, not dying, sword bit clear in ObjInvincibilityMask `$4B2`, not a Darknut facing the shot, not the big
Digdogger). Counted in the visits and chain records as `beam_<field>` (`beams::BeamStats`: shots, shots lined up,
decisions lined up and those that moved or waited, kills far / near / other with their summed distance, hearts lost,
steps that cost the beams; round 40: `shots_hit`, `held_frames`, `lost_frame`, "Run statistics" below);
`scripts/experiments/r38_beams.py` tabulates them per family or room.
**The range prices and three faults, each a task key left out of the JSON at its default** (Dec 25; no task names one
yet; the steps each changes: docs/reward-faults.md). `reward.beam_hit_reward` (default 0.5) is `reward-beam-hit` and a
split's V while a shot flies; 0.25 pays a shot's hit as the blade's. `reward.beam_distance_reward` (default 0.05; 0 off)
is `reward-beam-distance`. With `beam_kill_reward`, `beam_timed_reward` and `beam_unfired_penalty` at 0 too, nothing pays
for range. `reward.beam_first_frame` starts the lined-up projection where the shot's first frame ends, 3 pixels further
on (`beams::ShotStart`: the shot moves on the frame it is made); without the timed and unfired terms it changes nothing,
and `BeamStats` and `beam_lined` stay on the old projection, comparable with every version's records.
`reward.weapon_hits_only` credits a step only with the health the frame log saw a weapon take
(`Session::set_weapon_hits_only`; chains only where they score rewards): a monster that leaves by itself pays nothing,
and `Change::observed` still holds it. `reward.overworld_walls` pays `reward-opened-bomb-wall` for a rock wall
(`GameView::ow_bomb_secret_closed` turning false) as for a dungeon's bomb wall, once a room and episode.
`reward-gained-rupees` (round 38, the owner: "what should ACTUALLY be awarded for getting rupees is the 'rupees to
add' counter getting set once") pays once per pickup, on the step `InvRupees + InvRupeesToAdd − InvRupeesToSubtract`
rises, by the amount: under 5 `REWARD_MEDIUM`, 5-9 `REWARD_LARGE`, 10 or more `REWARD_MAXIMUM`; nothing while
asm:Inv_ChangeRupees counts it in (1 a second frame). Before, it paid 0.5 on every step `InvRupees` rose, so 0:0x0f's
100-rupee gift paid about a dozen steps and Link waited in the cave for the count.
`clips: true|false` (round 21; default false; "Grid-point skip" above; the removed designs' `{action: ...,
shaping: ...}` block is refused): the CLIP kind where a skip is available, the observation's `clip_usable_*` and the
skips as path-search jumps (PBRS pays the whole wavefront difference of a skip step, as for any position change,
inside the ±1 step clamp). On: `vire`, `stalfos-keese-gel`, `trap-room` and every overworld family. Terminal
`info['clips']` → training `clips/<stat>` per episode (`_native.CLIP_STATS`; progress events too), eval
`mean_clips_<stat>` (overall, per room and state), per-visit `clip_<stat>` / `clip_<stat>_per_visit`, chain
`RoomRecord.clip_<stat>`; eval records carry `target` and `entry`, and `eval.json` `by_state_target` groups by
`<start state>:<target>`.
The round 22 form is `clips: {enabled: BOOL, off_share: SHARE}` (`env::config::ClipsConfig`; `true`/`false` still
mean `{enabled: ...}`): the **training mix**. `off_share` (in [0, 1]; default `DEFAULT_CLIPS_OFF_SHARE` 0.5 for a
clip family, 0 otherwise) is the share of episodes that start with the run-time switch off, so a clip family learns
the plain way as well as the skips. An episode's switch: a start state that fixes it wins, then
`Env.set_clips_allowed`, then a draw from the env's seeded generator (`ClipsConfig::draw`); curriculum starts and
exploration keep it on (their tracks were explored with it on), and the entry-state builder never draws. Terminal
`info['clips_allowed']` / `info['clips_fixed']` → training metrics `clips/enabled_share` and per switch state
`clips/on|off/{episodes, success_rate, health_change, hearts_at_exit}` (`metrics.RolloutMetrics`; the training
GUI draws `clips on` / `clips off` on the success chart and names them in the progress line). The early stop
counts a state played with the switch off as its own start state
(`<state>:clips-off`, `clips.label`), so the balanced rate is the mean over both and one switch state can't carry
the stop while the other fails (`clips_balanced/on|off`: the balanced rate of each switch state's labels alone);
its confirmation evaluation plays both.
`reward.exit_health_weight` w (default 0.5, in [0, 1]; better-play §1b) sets how much of the success terminal rides
on the health Link leaves with: `reward-terminal-success` = 20 × ((1 − w) + w × hp/max_hp) (`success_reward_value`;
0.5 is the long-standing 20 × (0.5 + 0.5 × hp/max_hp), bit for bit; 1.0 pays 20 × hp/max_hp, 0 a flat 20).
`reward.heart_value` (round 25; `crates/env/src/heart_value.rs`; all off by default, today's reward exactly) prices
hearts by what they are worth to the run. `triforce/heart_value.json` holds V(step, hearts) for every route step at
every half heart, per way (`clips`: the run-time clips switch on, `plain`: off; a step on one way only has no curve
on the other): the chance that a run entering the step's room with that many hearts is alive when it takes the next
triforce (which refills him). `python -m triforce.heart_value <chain jsonl>...` fits it from chain runs, clips on and
off, the full route's with the segments' (each arrival bin's own transitions mixed with 20 pseudo-visits of a prior
that assumes the damage a room deals does not depend on the hearts brought, a Kaplan-Meier estimate over the step's
visits; backwards from each triforce; made non-decreasing in hearts); refit it after a round that changes the team
or the route. The table names each step's room, entry, exit and visit, and a family that reads it refuses to load
when they no longer match the route the table names (`GameData::check_heart_values`); a family that doesn't read it
ignores it. A table prices its own route and every route whose steps are its first ones (`HeartValues::prices`;
round 27: a table fitted on a scouting route that extends `d2first` prices both, and its rows 0-247 are the
`d2first` fit's; since `d6` was merged the table is `d2first`'s, 281 rows; round 28: fitted with `--route d8`, which
extends `d2first`, Dungeon 8's steps have curves; round 29: fitted with `--route d9`, rows 0-296 as before, it prices
all three and level 9's steps have curves, V after the route's last step, the ending, being 1); on a route it does
not price the family is paid the plain health reward. The terms: `exit: true` makes the success terminal's health
part V(next step, hearts out) / V(next step, max hearts) instead of hp/max_hp (still weighted by w); `potential: S`
pays S × (V(step, after) − V(step, before)) for every
change of hearts in a room (a hit or a pickup; not the triforce's refill or a heart container) at the room's route
step, as `reward-heart-value` / `penalty-heart-value`, beside the flat `penalty-lost-health` /
`reward-gained-health`; `cap: C` (2.0.4.0; 0 = none) holds that term to at most C in size on the step Link dies
(the killing hit alone: a hit Link lives through and a pickup keep their full price, so a hit and its heals net 0);
`min_per_heart: X` (TrapPrice, Dec 11; 0 = off, and needs `potential`) makes a hit Link lives through cost at least X
a heart lost in that term, cell by cell of the curve (2.0.5.0: each half-heart cell of the fall pays the larger of
its potential term and X × 0.5, `WayCurve::floored_fall`, so a 2-heart hit costs what four half-heart hits over the
same hearts do); the heals back pay the potential alone, so a hit and its heals net the floor's shortfall, at most
0, and the killing blow and the quit term below are untouched. 2.0.5.0's 25 priced d3first tasks (the 15 dungeon
tasks and the 10 overworld families) state one block, `specialists/d3first/_heart_price.yaml`: `{exit: true,
potential: 20, cap: 1, min_per_heart: 0.6}`;
in a task with `potential` set, a failure ending other than a death (a wrong exit, `stuck`, a stall the task's
`endings` name a failure; not a bootstrapped truncation) pays `penalty-heart-value-quit` on its step: the killing
blow's term from the hearts Link ends with, capped the same (2.0.4.0, TrapRoom: without it a death cost the capped
blow + the terminal 20 while giving up cost the terminal 20 alone, and the rooms teacher learned to stand in 4:0x02's
doorway and walk back out of 3:0x4c); `low_health: F` adds F × (1 − hearts after / max) × the step's
`penalty-lost-health` to the same term. The heart-value terms are added after the step's ±1 clamp (so they can
price a heart at more than 1; the
terms outside the clamp are `rewards::is_unclamped`'s), and
scaled by `shaping_scale` like the critic's terms. Training and a chain's reward recording build the same
`HeartContext` (the route step before and after the action, the clips switch) for `score_step`.
`reward.shaping_scale` (default 1.0, in [0, 1]) multiplies every term the critic produces each step, rewards and
penalties alike; the terminal terms (`reward-terminal-success`, already health-scaled, and
`penalty-terminal-failure`) are never scaled. `reward.frame_penalty` (default 0, ≥ 0; e.g. 0.001/8) adds an unscaled
`penalty-frames` of −frame_penalty × the step's emulated frames. A train pool shares one scale across its envs
(`ShapingDial`; `EnvPool.shaping` / `EnvPool.set_shaping`), starting at `reward.shaping_scale`;
`triforce.train --shaping-anneal N` (`PPOConfig.shaping_anneal`) lowers it linearly to 0 over the first N iterations
(iteration k rolls out at start × max(0, 1 − (k−1)/N)) and reports it as `charts/shaping_scale` (better-play §1a
outcome fine-tuning: after normal training, the policy optimizes the true outcome).
`triforce.train --ent-coeff C` sets the entropy bonus (`PPOConfig.ent_coeff`, default 0.01); `--ent-anneal SHARE`
(`PPOConfig.ent_anneal`) lowers it linearly to 0 over the last
SHARE of a run's iterations (`charts/ent_coeff`; §6b). `--best-of-n RUNS` (`best_of_n.collect_best`; §3) replaces the
demo-regularization batch, at the start and every `--best-every` iterations, with the current policy's best
`--best-keep` successful runs per seed start state out of RUNS (ranked by success, hearts lost, frames; played on a
separate `EvalTask` pool), weighted `--best-coeff`; a batch larger than a minibatch is sampled per minibatch.
`--demos FILE... [--demo-coeff C]` (`triforce/demos.py`; not with best-of-N) fills the same term for the whole run
with demonstration rows a scripted rule recorded through the env (`DemoRecorder`: observation, action mask, action;
`.npz`; a rare decision can be written several times to weigh more). A row whose duration is `demos.ANY_DURATION`
(-1) leaves the duration head's term out (`ppo.demo_log_prob`, `PolicyOutput.head_log_prob`): kind and direction are
cloned, the pace stays the policy's. Round 25 §5: `scripts/experiments/r25_d5_37_tracks.py --demos` for 5:0x37.
The rows go to the device once when they fit there (`ppo.DEMO_DEVICE_BYTES`, 4 GiB, and on CUDA a quarter of the
free memory), else they stay in host memory and each minibatch's sample moves as it is drawn (drawn on the device
either way, so a seed's draws are unchanged). `charts/demo_bc_accuracy` reads every row of a batch of at most
`ppo.DEMO_ACCURACY_ROWS` (8192) rows and a sample of that many of a larger one, drawn by a generator of its own.
Round 28: `gleeok.npz`'s 106k rows are 0.87 GiB; the accuracy pass over all of them at once asked for 4.5 GiB more
and died out of memory, and made a minibatch at a time it took most of an update (darknut's 196k rows: 8.7 s an
update against 1-2 s without demonstrations, 460 steps a second against 1100).
`--sil-coeff C` (`PPOConfig.sil_coeff`, self-imitation learning, Oh et al. 2018; §3) is the alternative to best-of-N:
after each rollout `ppo.SilReplay` keeps the rows whose λ = 1 return R (`RolloutBuffer.monte_carlo_returns`:
frame-aware discount to the episode end, bootstrapped exactly like GAE, against the learner's recomputed values)
beat the critic, R > V(s), in a FIFO of `--sil-capacity` rows (default 32768) on the training device. Every PPO
minibatch adds C · (−log π(a|s) · max(0, R − V) + ½ β · max(0, R − V)²) over a minibatch-sized uniform sample (V
from the current network, β = `--sil-value-coeff`, default 0.01; `losses/sil_policy_loss`, `losses/sil_value_loss`,
`charts/sil_rows`, `charts/sil_positive_share` = the rollout's share of rows with R > V). 0 (default) = off.
`--search JSON` (`PPOConfig.search`, Gumbel expert iteration; §2, docs/rust-actor.md "Search") passes the JSON
object to `EnvPool.rollout(search=...)` (e.g. `{"candidates":4,"simulations":8,"futures":2,"depth":3,"fraction":0.25}`):
the pool searches that share of the training decisions, executes the search's choice and writes `search_mask` and
the improved policy `search_policy` π' over the 256 joint actions (`kind * 32 + direction * 4 + duration`), which the
`RolloutBuffer` keeps only with search on. A searched row's action is not a sample of π, so `PPO.optimize` drops it
from the clipped ratio term, its advantage normalization and the KL/clipfrac stats (KL early stop and rollback see
only the sampled rows) and adds `--search-coeff` C (default 1) · CE(π', π_θ) = −Σ_j π'_j log π_θ(j) over the
minibatch's searched rows instead (`ZeldaPolicy.joint_log_probs`: the factorized log-prob of every joint action, the
same as the Rust `Policy.joint_log_probs`). Value loss, entropy bonus and GAE cover every row. Stats after the update,
over the batch's searched rows: `losses/search_ce`, `charts/search_agreement` (argmax π' = argmax π_θ) and
`charts/search_rows` (their share of the batch). Off (default), the update is bit for bit the plain PPO one.
`--plr` (`PPOConfig.plr`, prioritized level replay, Jiang et al. 2021; §5, `triforce/plr.py`) replaces the seed
start-state draw of the start-state pool (`crates/env/src/start_states.rs`: each env's `ProbabilisticSelector`:
every state once in a random order until every state has a result (round 42; before, round-robin from a random
offset in file-name order), then probability 0.15/N + 0.85·w/Σw, w = the
state's decayed mean badness: success 1, failure ×2, damage ×1.5, decay 0.9) with weights shared by the whole
train pool: `StartWeights` (one
`Arc<RwLock<…>>` handed to every env through `EnvOptions::start_weights`), set by `EnvPool.set_start_weights({state:
weight} | None)` over `EnvPool.start_states` (the seed state labels; ValueError on eval/chain pools, unknown states,
negative or all-zero weights). While set, every seed draw is `weighted_index` over them with the env's RNG; the
selector keeps recording results, and unset its draws are exactly today's. Harvested states, backward-curriculum
starts and the per-reset health/item randomization are untouched: a cell is a seed state, not a (state, health,
items) combination. The scorer attributes rows to episodes by job key (`RolloutBuffer.jobs` from the rollout's `job`
column; `poll_events` episode events carry the `job` and the `info['start_state']`), and scores each finished
room-entry episode by its positive value loss, the mean over its steps of max(GAE advantage, 0) from the learner's
recomputed values (an episode spanning rollouts sums its rows from each). A state's score S is an EMA over its
episodes (α = 0.3), and the weights are (1 − u)·((1 − ρ)·P_S + ρ·P_C) + u/|states| with P_S ∝ rank(S)^(−1/β) (rank 1 =
highest; ties share the best rank; unscored states take the top score) and P_C ∝ episodes scored so far − the count
when the state was last scored (uniform while all are 0); `--plr-beta` β, `--plr-rho` ρ, `--plr-uniform` u default to
0.1 each. `PPO.train` sets them after each rollout's `compute_returns`, before the next rollout starts, so there is one
rollout of lag (the first rollout draws as without PLR; an env resetting at a rollout's last step drew under the
previous weights). Stats: `plr/entropy` (nats), `plr/top_state` (largest weight), `plr/weight/<state>`,
`plr/scored_episodes`.
`--ppg` (`PPOConfig.ppg`, phasic policy gradient, Cobbe et al. 2021; §6a, `ppo.PPGStore`, `PPO.auxiliary_phase`)
keeps the PPO update as the policy phase and copies each consumed rollout's observations, masks and value targets
(the GAE returns) to CPU. After every `--ppg-every` N (default 8) iterations an auxiliary phase runs `--ppg-aux-epochs`
(default 6) epochs over those N rollouts, in minibatches the policy phase's size, with its own Adam (the paper's
separate optimizer; not checkpointed, so a resumed run starts it fresh), loss ½(V − R)² + `--ppg-clone-coeff` C
(default 1) · KL(π_old ‖ π_θ), π_old the joint action distributions recorded before the phase (`joint_kl` over
`ZeldaPolicy.joint_log_probs`, exact over the 256 joint actions), then clears the store. The network has separate
policy and value towers on shared encoders (room embedding, entity transformer, grid CNN), so this is the
single-network variant on the existing value head: the extra value epochs train the value tower and the shared
encoders while the clone term holds the policy. A paper-style auxiliary value head on the policy tower was left out:
it would add a weight the Rust `Policy` and old checkpoints don't know. Stats on the iterations that run a phase
(over every stored row): `ppg/value_loss`, `ppg/kl`, `ppg/explained_variance` after the phase, `ppg/value_loss_start`
and `ppg/explained_variance_start` before it, `ppg/rows`, `ppg/seconds` (also inside `charts/optimize_seconds`);
`losses/explained_variance` stays per iteration. Off (default), training is unchanged.

`no_progress_steps` (positive or null, default null) replaces legacy positional/room timeout with the shared
lingering tail. Training ends `no-room-progress` as a soft-failure **truncation** with no terminal penalty;
success/death keep precedence and the absolute episode cap remains enforced. Its terminal info marks
`bootstrap_truncation=True`: the PPO collector (`ppo.Collector`) adds `gamma**(frames/8) * V(final_observation)` to the
learning reward before reset, while done flags still stop the GAE trace. Logged episode rewards stay unchanged.
The legacy timeout's no-progress limit is the specialist's `max_steps`; legacy max-step truncations retain their
existing nonbootstrapping behavior. Runner uses the per-visit tail for
`stuck` instead of the flat room budget, retaining the global run cap; it resets on every room exit.
Nearby-item shaping and the measured cutoff remain disabled in promoted configs until their experiments.

`no_damage_steps` (positive or null, **default 600**) ends an episode `no-damage` after that many actions, and
`no_damage_frames` (default off) after that many frames with Link in control, in one room without damage dealt (an observed enemy hit, on the step it lands) or taken: a soft-failure truncation with
`bootstrap_truncation=True`, like `no-room-progress`, so attack loops that never connect stop without a penalty.
It is checked after the other conditions and coexists with the legacy timeout (50 still non-hitting steps →
`stuck`). Chains use the same counter: `RoomRecord.no_damage_max` is each visit's longest such stretch, and
`ChainEnv.stall_steps = N` (off by default; `ChainTask(stall_steps=)`, `ChainPool(stall_steps=)`, the watch
player's `--stall-steps`, default 300) sets `stalled` on the room event after N actions and ends the run `stuck`
at 2N. `eval-chain` leaves it off.

A training config may name a truncation (`max-steps`, `no-damage`, `no-room-progress`) in `endings:`, and only as a
failure (`hard-failure` or `soft-failure`; anything else is refused): the episode then *terminates* as that failure,
with the terminal failure penalty and no bootstrap (round 34: a boss that waits out the budget is not paid for
surviving). 2.1.0.0's `d3first` tasks but the Wallmasters' end `no-damage` and `max-steps` so, `no_damage_frames` 2,400
(1,800 on the overworld and in the rooms only crossed, 1,440 at Gleeok). Chains and evaluation classify as before.
A task may also name `drops-left` (round 43, Manhandla's and Dodongo's d3first tasks; only as a failure): a correct
exit that leaves wanted bombs lying in the room (`objective::bombs_left_behind`: Link's own bombs below the bag's
size, the drop not about to vanish) ends the episode as that failure, with no exit reward (`rewards::score_step`, the
critic). Leaving a carrier alive where the route step says `carriers: fight` ends it `carrier-left` (a soft failure;
`zelda::objectives::Objective::carriers_first`). Neither is a chain's: a chain goes on along the route.
`drops_left_narrow: true` beside it (Dec 25, off by default and absent from the task's JSON while off; refused without
`drops-left` named) narrows that ending to the packs Link owed a walk to (`env::left_packs`,
`~/zelda/research/reward-hunt/DROPS.md` §6). A pack is judged where it falls: it is owed from the first decision at which he
can walk to it by the target rule's own reach test (`objective::walk_distance`) with ticks for that walk and a margin
(ticks × 2 ≥ tiles × 6 + 30 frames), and until he takes it, also once it has gone by itself (in the middle of the room's fight that
costs the price alone). The ending fires while his own
bombs are 4 or fewer as he leaves, or `drops_left_bag: N` or fewer where the task says so. Live monsters are not read.
A per-task overlay turns it on in one file: `{"endings": {"drops-left": "soft-failure"}, "drops_left_narrow": true}`.
`drops_left_far: N` leaves out a pack that was more than N tiles' walk away when it came to be owed. `drops_left_price` beside
it (0: off) is `penalty-left-bombs`, outside the step's clamp, per owed pack the ending lets by so: with one bomb more in hand
than it takes, or beyond `drops_left_far`. 2.1.0.0's `d3first` tasks (`specialists/d3first/_bomb_drops.yaml`): the ending to 5
in hand and 16 tiles, 3 at 6 or farther away, nothing from 7 on.
A task may name `whirlwind-missed` the same way (2.0.5.1, ow-zora's d3first task, its two dock warps; only as a
failure): the step on which the room's whirlwind has left the screen without Link (`zelda::whirlwind::missed`: summoned
this visit, no whirlwind object left, Link not carried; `rewards::whirlwind_missed`) ends the episode as that failure,
where it used to go on to a neutral `retreat` through one of the room's edges. A truncation on the same step gives
way to it; a death or a room change stays what it is. A chain goes on: the retreat out and the way back are the
route's.

Endings, linger, the chain's stall counter and the visit metrics read `Change.observed` (hits, stuns and pickups
seen in the step itself); only the critic and the bomb counts (`zelda::bombs::BombStats`) read the credited fields,
where the weapon look-ahead credits a beam, bomb, arrow or boomerang hit on its firing step and the ledger keeps the
landing step from crediting it again. So the look-ahead changes rewards and bomb hit counts and nothing else
(tested: the same game, endings, linger and visits with it on or off). It runs only when it can credit something: a
live enemy in the room (for a boomerang or arrow, also an item on the floor); otherwise its prediction would be
empty. `Session.look_ahead` (`zelda::LookAhead`): `All` in training, `Bombs` in evaluation
(`EnvOptions.skip_look_ahead`), chains and exploration (bombs only: their hits are counted, the rest credits only
rewards), `Off` only by request (`Game(look_ahead=False)`).

**The look-ahead's settlement** (2.0.3.0; the owner, Dec 4, "Look-ahead settled when the weapon ends"; Bombs68,
`~/zelda/2.0.3.0-bomb-lookahead.md` §5, per-frame attribution). `zelda::ledger`:

- *Own hits only.* The executor logs every real frame's monster drops with the weapons whose hitting state touched
  the monster by the game's own tests (`ledger::HitFrame`, `Machine::hits`: a bomb only in its blast, state `$13`,
  within `$18` of the monster's middle, asm:Bomb_CheckBombOrFireVsMonster; a fire `$0E`; the shot `$0C` and the arrow
  `$0B` from the thin weapons' point; the boomerang `$0A`; the sword fully out). The look-ahead credits only its
  weapon's own drops and boomerang stuns (until 2.0.2.0 anything in the window: the recorder's split, read as a 15-HP
  boss kill, paid the bomb laid during it); a prediction is consumed only by its own weapon's drops. A slot turning
  into the dead dummy (`$5D`) dies on that frame, by the weapons touching it: Manhandla's hands but the last
  (asm:Manhandla_CheckCollisions@MakeDeadDummy), Patra's eyes, an Armos, Moldorm's and Lanmola's tails (Audit79, Dec 5:
  until then a slot "emptied by no weapon", so a bomb was credited only Manhandla's last hand). Gleeok's attached
  heads, outside the object slots, keep the window's credit and any observed hit. The big Digdogger is no monster a
  step hits (`observe_damage`): the recorder's split clears its type without the death code, and until Audit79 it
  read as a 15-HP boss kill that paid `reward-boss-hit` to whatever step saw it.
- *Settled when the weapon ends*: its slot empties on some frame of a step or is inactive at its end, the room is left
  or Link dies (`Change::credit.settled`; `Settlement::cut_short`: the step's frames before the exit still land their
  hits, and a death step settles all that is pending: until Audit79 a blast inside the step leaving the room was taken
  back, and a credit pending at Link's death stood), or `PREDICTION_EXPIRY_FRAMES` (400, the look-ahead's cap) played
  frames pass, counted in `Change::frames` (until 2.0.2.0, 200 frames of the session's clock, item sub-screen
  included: a 5x24 landing after two BOMB ↔ BOOMERANG trips was paid twice).
- *The take-back.* The env prices each prediction on its firing step (`rewards::price_predictions`): the step's value
  with it minus without it (`Change::without`), after the clamp, the critic re-run on its state before the step, and
  for every proper set of its entries taken out together for a prediction of several (2ⁿ − 2 more scorings); the
  critic keeps the price (`GameplayCritic::set_prices`) and, when the prediction settles with something unlanded, pays
  `penalty-unlanded-credit` (everything when nothing landed, else the unlanded entries' joint price: until Audit79 the
  sum of their single prices, 0 for each where the rest kept the step at its clamp), every weapon alike. A boomerang
  stun taken back is no longer the monster's paid stun. A bomb that landed in part keeps the marginal price of what
  landed: where the landed hits alone reach the step's +1 clamp nothing is taken back, and it pays the spoil if a swing
  spoiled the rest (a 7x1c bomb on three small Digdoggers that lands on two nets +0.75).
- *Bombs.* A swing (sword, shot, arrow) landing on a pending bomb's target is held off its step's credit until the
  blast resolves: paid on the step the bomb lands there, dropped if it never does (the swing's flash timer let the
  blast pass: asm:Shove_Begin, asm:Collision_CheckMonsterVsWeaponsAndLink). A bomb whose own predicted hit didn't land
  pays `penalty-bomb-spoiled` (0.25) on top of the take-back (a spoiled 5x24 bomb nets −0.50, a landed one +1.00);
  not when another weapon killed that target first (the kill is that step's) nor when Link left the room; where the
  bomb opened the shut wall it lay at (`Prediction::wall`, `bombs::wall_in_reach`) the spoil costs a quarter of the
  wall's pay (0.1875), so that bomb nets +0.31 against +0.50 with no monster near, never negative.
- *The swing that spoils, charged on its step* (2.0.6.0, the owner, Dec 19; docs/bomb-proximity.md §8). On a
  training step (`LookAhead::All`) whose swing touched a pending bomb's target (`Credit::swung`) still pending,
  `Change::relook` judges it now (Dec 20: wherever the target stood, "reach" being what the bomb would catch): the
  target is spoiled when the bomb, played with no swing from the step's start (`change::unswung_catches`, run before
  the step's frames where it swings or a blade, shot or arrow is out, the bomb live), catches it, and the swing made it
  miss: split, or no longer hurt by the bomb played out again from the step's end (Link still, the other weapons
  zeroed, to the blast's end). A miss with no swing is the settlement's. The ledger records it
  (`Prediction::charged`) and the step reports it (`Credit::spoiled`); the critic charges `penalty-unlanded-credit`
  (`Price::of` the charged targets, less what earlier swing steps charged)
  and, on the bomb's first charge, `penalty-bomb-spoiled` (the wall's where it lay in reach of a shut wall) on that
  step, in `critique_settlement`'s accumulators. The settlement charges today's terms less what came early: a charged
  target that lands after all is paid back; killed first or cut short, the early charge stands.
- *The step's own pay.* `reward-bomb-hit` counts the placed bomb's own prediction's hits only. A monster a hit left at
  0 HP alive (Manhandla's base) is credited nothing at its death. Manhandla: a BOMB step pays `reward-manhandla-hand`
  (0.75) per hand its look-ahead kills, its hands and base no hit terms; the base pays nothing anywhere.
- *A Vire with its Red Keese, a Zol with its Gels: one price however it dies* (the owner, Dec 5;
  `env::critic::SPLIT_CHILD_REWARD`). The split is no hit and no kill on the step that sees it (`FrameHit::split`,
  `change::observe_damage`; until then its leftover HP paid `reward-hit` there, a MOVE or WAIT as often as not), and
  what was still to land on the split one is dropped: a bomb laid at it is spoiled, the swing held for it unpaid. The
  hit that splits it pays `reward-hit` (0.25, one combat event; a sword shot's too, no `reward-beam-hit`); each child
  (`enemy::is_split_child`: types `$1C`, `$14`, made only by a split) killed by any weapon pays `reward-split-child`
  (0.10, decayed with the room's combat rewards, no event of its own), never `reward-bomb-hit` or a hit term. The
  sword's way pays 0.45; one bomb's outright kill nets 0.50 (`$40` kills either outright: −0.25 + 0.25 + 0.50); a bomb
  that kills only children nets 0.10 each − 0.25. This replaced the NSU Room's "no bomb pay for Keese" (every Keese
  there is a Vire's; Dec 4).
- *A wasted bomb* (2.0.4.0, W1; the owner, Dec 8: a real cost for a wasted bomb, "don't go completely overboard. If
  we find link never uses the bombs we've failed"; `GameplayCritic::critique_wasted_bomb`). A weapon bomb laid while a
  monster a bomb hurts lives in the room (`zelda::efficacy::bomb_useful`, O4's table by type), with no hit predicted,
  whose blast ends having hurt nothing
  (`change::Observed::blast_bombs`: no monster lost HP or died to it; a Darknut's parry is nothing) pays
  `penalty-bomb-wasted` on the step its blast ends: `critic::WASTED_BOMB_SCALE` (a third, the one tunable) of a wall's
  pay (0.25) while Link holds no more of his own bombs than the route still needs (`Objective::bombs_ahead`,
  `wall_fights::bombs_ahead`: the walls not yet open and the `bomb_weapon` rooms from his step to the route's end, per
  way; drops not counted), else nothing. With `penalty-bomb-used` such a bomb nets −0.50, as a spoiled one does. Not
  priced: a bomb in a shut wall's or rock wall's reach (the route's wall bombs, 9:0x56's under its fight), a
  `bomb_weapon` room's unless the task names `reward.weapon_bomb_miss` (that much, whatever the route needs; Manhandla's
  0.25), the 10th damage-free kill's try, a predicted hit that misses (the spoil's), a room with no
  monster a bomb hurts (the efficacy mask's case), a bomb still burning when Link leaves.
- `penalty-unlanded-credit`, `penalty-bomb-spoiled`, `penalty-bomb-wasted`, `reward-manhandla-hand` and
  `reward-split-swing-second` sit outside the step's ±1 clamp.

Bombs (the owner, Nov 11): placing one costs `penalty-bomb-used` (−0.25, also what a bomb that hits nothing costs), each
hit its own look-ahead credits to it pays `reward-bomb-hit` (0.5, plus the usual `reward-hit`), a 10th damage-free kill
made with a bomb (it arms a forced drop of 4 bombs) pays `reward-armed-bomb-drop` (0.75) on the step it happens, and
a bomb pickup pays `reward-gained-bombs` (0.5) like other item
pickups (cheat grants don't count), but the room treasure of a route step with `treasure: refuse` (round 24, 5:0x65
westbound) costs `penalty-refused-treasure` (−0.75) instead (`Objective::treasure_refused`; its item-taken flag
rising); the map/compass reward is not paid on a level change; dropped-item lifetimes
count half-frames; the look-ahead credits only what a prediction adds over the ones still pending. Curriculum
starts take their track's seed state's route step.

PBRS (`critic.rs` `critique_movement`, `pbrs_term`; 2.0.3.0, fix 7, the owner, Dec 4: "a true potential (balanced),
everywhere") is a true potential: Φ(s) = −d(s) / `PBRS_SCALE`, `d` Link's distance on the state's *own* wavefront,
and F = γ^(frames / 8) · Φ(s') − Φ(s) with the trainer's γ (`PBRS_GAMMA` 0.99, `PBRS_FRAMES_PER_DISCOUNT` 8, the
frame-aware GAE's, `Change::frames` without the item sub-screen; `tests/test_rollout_buffer.py` pins them together).
Every step inside a room is shaped, WAIT and steps that take damage included, so the discounted sum over a room
telescopes: walking back and forth nets zero, a target that moves (a monster shoved off Link, one that walks up)
charges or pays what it moved, and a knockback costs what the walk back pays (until 2.0.2.0 both ends were read on
the previous state's wavefront and hurt steps paid nothing: an approach reward that paid again after every shove,
+2.8 a visit in 7x1b's fight). Standing still pays the discount's share, (1 − γ^(f/8)) · d / 20, which the discounted
sum takes back. A step that enters a room pays none (the potential starts again: a training episode ends there).

**A state with no potential holds the room's last one** (2.0.6.0, PbrsFix, Dec 22;
`GameplayCritic::held_potential`, dropped on room entry and at an episode's start). Link has no potential of his own
where his tile is on no way to a target, or there is no wavefront. In twenty of 2.0.5.0's whole games (93,699 steps,
4,805 room visits; `~/zelda/research/pbrs-fix/census.txt`) that is 593 stretches in 410 visits:

| what makes it | stretches | median frames | worst |
|---|---|---|---|
| a fight whose monsters no walk leads to (7x0d's hands in the wall, 3x4a, 9x52, 4x31, 9x16) | 107 | 53 | 16,622 (7x0d) |
| the sword cursed by a Bubble: no monster is a target (`objective::attach_objective`) | 121 | 138 | 421 |
| the fight over and nothing to aim at yet, or any more (5x05, 4x32, 6x3a, 9x05, 9x30, 9x10, 9x55) | 86 | 29 | 8,280 (9x55) |
| the fight over and the way out not walkable yet (a door still shut: 4x12, 3x59, 6x79, ...) | 185 | 24 | 53 |
| the dock-warp rooms 0x55 and 0x3f, on the side the dock spot is not reached from | 58 | 32 | 85 |
| caves and cellars (0x3c's, 7x1c's) | 32 | 8 | 49 |
| the game over (no wavefront): the death's own step | 4 | 15 | 61 |

(a Wallmaster's hands carrying Link off and a whirlwind's ride end in a room change, and the item screen's frames
are not counted: none of them is one). Such a state reads as the last defined potential of the room, so the one
formula holds on every step: a step that ends without a potential pays the standing share of the held one,
(1 − γ^(f/8)) · |Φ(held)| (what a WAIT there paid before the stretch began), and the step where the potential is
defined again pays γ^(f/8) · Φ(now) − Φ(held), a plain difference. The potential is then one of the env's state
(Link's own or the held one) on every step, so the sum telescopes through any stretch, a retreat made under the curse
is charged when the targets return (FableReward82 P1: starting afresh there would pay the walk back after every
Bubble's touch, about +0.5 a loop), a loop out of a no-target state and back is worth exactly what standing still
is, and no term is larger than a potential (the room's longest way / 20: 3.13 at most in those games). Before the
room's first defined potential nothing is paid. **From 2.0.3.0 to 2.0.5.x** those steps paid nothing and the next
defined one paid γ^(f/8) · Φ(now) − γ^(−gap/8) · Φ(last defined), `gap` the frames between: the same present value in
one payment, which grew without bound with the stretch (× 12 after 2,000 frames, × 1.2e9 after 16,622): +293,031,584
on one step of `route-po-fresh/00004441-win` at 7x0d, and in training a mean `reward/reward-pbrs-movement` of
2.1e12 and a value loss of 4e24 in `gen7-wallmaster-7x0d/7x0d`'s iteration 847 (14 of its 1,500 iterations over
1,000; gen5's and gen4's 7x0d teachers the same; the first 5-15 iterations of every overworld teacher). A step with
a potential at both ends pays bit for bit what it did: of those games' 93,699 steps the 88,661 outside any stretch
are the same in every term, 3,837 of the 4,489 inside one now pay their share (the rest held a potential of 0) and
361 of the 549 return steps pay the difference without the interest (`~/zelda/research/pbrs-fix/compare.txt`). What
a stretch's steps pay is never more than the held potential in present value (7x0d's 16,622 frames: 0.25, the
potential held); summed plainly it grows with the stretch as standing still always has, 0.00126 · |Φ(held)| a frame
(7x0d: 5.17 over its 1,145 steps, at most 0.0062 each, where the return step had paid 293,031,584 and now pays
0.15). The terms sit outside the step's ±1 clamp and are not halved on a hurt step.

**The step bound** (2.0.6.0, PbrsFix; `rewards::STEP_REWARD_BOUND`, 100): no real step is paid that much (the
largest of those 93,699 is 21.3: a failure ending, its quit price and a walking term; every term's largest payment
there in one step would be 45), so `StepRewards::value` refuses a larger one, or one that is no number, wherever
debug assertions are on: debug builds and the Rust suite (Cargo.toml turns them on for the `env` crate in the
`release-tests` profile; its other `debug_assert!`s, a term's sign and name and finite hearts, run there too since).
The release module trains without the check; instead **the trainer charts each iteration's largest absolute step
reward**, `charts/reward_abs_max` (`RolloutBuffer.reward_abs_max`, read before a truncation's bootstrapped value joins
its reward; the lab: `family/<key>/reward_abs_max` too), in `metrics.jsonl`: 20.0-22.5 in every iteration of the two
teachers' first twenty on the fixed reward (a failure ending's −20 and its unclamped terms), so a value beyond the
bound is a reward term gone wrong, read the day it appears (`docs/training-preflight.md` P14).

## Learning (`model.py`, `ppo.py`, `train.py`, `registry.py`)

- Action heads: kind (K), direction (8), duration (4). Direction/duration log-probs and entropies count only
  when the sampled kind uses that head (mask row non-empty).
- GAE discount per step: `gamma ** (frames / 8)`, `gamma = 0.99`; `frames` stored in the rollout buffer.
- Checkpoint (`models/<specialist>/<run-id>/ckpt.pt`): `obs_schema_version`, `action_schema_version`,
  `specialist`, `model_config`, `state_dict`, `optimizer`, `iterations`, `steps`, `metrics`.
  Whether a model loads is decided by these alone, never by the run's `version` (AGENTS.md "Versioning", the
  owner's rule of Nov 23; `registry.schema_problem`): loading raises `SchemaMismatchError` (the path, what differs,
  the version that trained it) on a different action schema, a network architecture (`model_config['arch']`) that
  `triforce.nets` doesn't build, an observation schema outside `OLDEST_OBS_SCHEMA` (13) to `OBS_SCHEMA_VERSION` (13;
  both `crates/env/src/observation.rs`), or an older one whose `model_config.obs_spec` isn't a subset of the current
  `OBS_SPEC` (same shape and vocabulary per key); a change to what an existing column means raises
  `OLDEST_OBS_SCHEMA`. The run dir's `version` (the code that saved it) is provenance only. The
  network reads only the keys of its own `obs_spec` (`ZeldaPolicy._batch`). Training a specialist with
  `obs.target` on from an older checkpoint (`--load` or `warm_start`) widens it to the current layout
  (`model.widen_policy` via `registry.load_model(obs_spec=...)`): every weight is copied and the towers' input
  columns for the new keys start at zero, so it acts exactly as before; the optimizer state starts fresh (the
  iteration/step counters still continue for the same specialist) and the saved checkpoint has the new layout.
- **Converting a 1.5.0 checkpoint** (round 26; round 24 converted 1.4.1 runs to its new action kinds the same
  way): `triforce convert-model RUN_DIR... --out DIR` or `triforce --models-dir MODELS convert-model --promoted --out
  DIR` (`triforce/convert.py`) writes `DIR/<specialist>/<run>/`, a full copy of the run dir with the widened
  `ckpt.pt`, the source untouched. Schema 6's added features (`convert.ADDED`, matched by feature name) get zero
  columns in the first tower layers (`link`, `room_state`) and in the entity encoder's `input_proj` (the entity
  features, before the type embedding's columns); the Adam moments are padded with zeros (so `--load` continues as
  from the source). The copy's `version` is this code's, its `act` file re-bound to the new sha1 (same
  mode), `promoted` copied, and `convert.json` names the source sha1 and version and the added features; `eval.json`
  stays the source's (bound to its sha1). Anything but exactly the schema 5 layout is refused; loading an
  unconverted schema 5 run says how to convert it, and `model.widen_policy` (new vector keys only) refuses a changed
  key with the same pointer. The Rust policy drops input columns no weight reads, of the towers' first layers
  (`Policy::live`) and of `input_proj` (`Policy::entity_live`): a zero column changes no output but would move later
  columns into other lanes of the fixed-order dot product, so a widened model computes bit for bit what its source
  did (`zero_input_columns_change_no_bit`, `zero_entity_columns_change_no_bit`, `tests/test_convert.py`).
- `models/<specialist>/promoted` holds the promoted run id; `triforce promote <specialist> <run-id> [--act MODE]`
  sets it. How a run's model acts is `<run dir>/act` (`registry.act_mode`), one line `<mode> <ckpt.pt sha1>`:
  an act mode (`docs/rust-actor.md` "Act modes"; without the file `registry.DEFAULT_ACT`, the project's rule
  `temperature:0.5+relax:16` since round 23), set with `promote --act` (`registry.set_act_mode`, atomic;
  `registry.parse_act` gives the canonical spelling). Since round 23 every promoted run carries the rule
  (`docs/decisions.md` 2026-11-14 "One act mode"; before it a per-family `sample` or `argmax`). The mode is bound to
  the checkpoint: an `act` file of other weights, or one without the hash (old format), means `DEFAULT_ACT` with a
  warning until the run is set again. `set_act_mode` renames an `eval.json` measured in another mode to
  `eval-<that mode>.json`, so `eval.json` stays the evaluation in the model's act mode.
  Evaluation, chains and `run` follow it per model; their `--act MODE` forces one mode for every model (`--act
  model`, their default, follows the registry; `eval-batch --chains` and `r56_chains.sh` too). The play tools
  (`play-zelda.py` with its live cell, `zelda-headless.py`, the golden path) default to the one constant
  `registry.PLAY_ACT` (the same rule), never argmax. `registry.PLAN_ACT` (`temperature:0.5+relax:16+plan:16:1`,
  the honest planner; the owner, Nov 16) is the labelled second mode beside the models alone, for chain reports, the
  golden path, play and teaching, never a default. `train --confirm-act` and `train_round.py --eval-act`
  default to `DEFAULT_ACT`. The act modes and the run-time clips switch (round 22) are independent: every tool
  that takes `--act` takes `--clips` beside it, and a record carries both its switch fields and its decision
  statistics.
- **Numbered checkpoints** (round 25): `train --checkpoint-every N` (`train_round.py --checkpoint-every N`, passed
  to every training; off by default) also keeps the checkpoint of every Nth iteration of the run as
  `<run dir>/checkpoints/it<iteration:06d>/` (`registry.snapshot_checkpoint`, `snapshot_dir`, `list_snapshots`):
  a byte copy of `ckpt.pt` as saved at that iteration, with its own `version` and an `act` bound to the copy's sha1
  (the run's mode), so the dir goes wherever a run dir does (`eval-chain --checkpoint FAMILY=DIR`, `evaluate
  --checkpoint DIR`, `--load DIR`). `--checkpoint-keep K` keeps the newest K. A run without the option trains as
  before; with it the weights, optimizer and metrics are the same for the same seed (tested on the CPU). Provenance
  records a numbered checkpoint as `<family>/<run>/checkpoints/it<N>/ckpt.pt`. A new training into the run dir sets
  `checkpoints/` and `selection.json` aside with the rest (`PREVIOUS_RUN_FILES`).
- Metrics (design §12) go to TensorBoard and `metrics.jsonl` in the run directory; `run.json` records the
  arguments and configs, `parent` (round 40, `triforce.lineage.identity`: the checkpoint the weights came from as
  `{family, run, iterations, sha1}`, never a path; `null` from scratch; a same-dir continuation keeps its first
  training's; the lab's trainer also `teacher_ids`), `harvested` ({dir, states, fraction, drawn}) and
  `curriculum_tracks` (each track loaded, with its trajectory.json time); `triforce lineage [--route R]` prints each
  promoted pointer's chain back to its origin (run dirs in the models dir and `/backup/triforce/models/runs`; older
  runs by their recorded `source` path or `args.load`, a family's name being a promoted run with no run id);
  `train_summary.json`
  records `status` (completed | early_stop | interrupted), total and this run's (`iterations_trained`,
  `steps_trained`) iterations/steps, `stopped_early`, wall time and steps/sec (`train.run_status(run_dir)`). An
  interrupted run (SIGINT, or SIGTERM from `python -m triforce.train` / `triforce train`) saves its checkpoint and
  summary and exits 130 (`train.EXIT_INTERRUPTED`), so it never passes for a finished fixed-budget run. Training
  into an existing run dir first moves the earlier training's files to `<run>.prev-N` (`set_aside_previous`); only
  a same-dir `--load` continuation keeps its checkpoint, curriculum and `metrics.jsonl` (appended to). The PPO
  update runs on the GPU (`--device cuda`, the default; without a GPU that is an error): training on the CPU is
  opt-in, `--device cpu` (the tests use it). Round 18: a CPU update next to a running training took 80–170 s.
- Besides the episode metrics, every iteration logs `in_flight/{episodes,mean_steps,max_steps,over_half_budget}`
  (the episodes still running at the rollout's end), `success_rate_pessimistic` (unfinished episodes past the
  budget counted as failures), `started/{success_rate,episodes,iteration}` (the per-start cohort rate: the
  room-entry episodes that started in one rollout, released once all of them ended), `harvested/{success_rate,
  episodes}` and `charts/recompute_seconds` (the learner's torch recompute of the rollout).
- Training collects from one `EnvPool(TrainTask(...), num_envs=--parallel, threads=--threads)` (`ppo.Collector`):
  one `rollout` call per iteration, every env stepping `T = steps_per_update / parallel` decisions with the
  network's Rust copy on its own worker. The learner then recomputes log-probs, entropies and values with torch
  (`RolloutBuffer.recompute`), so the PPO update never mixes Rust and torch numerics; a bootstrapped truncation uses
  the Rust value of its final observation. See `docs/rust-actor.md`.
- `train --seed S` seeds model initialization and PPO RNGs, and the pool: env `i` draws from a `ChaCha8Rng`
  seeded with `(S, i)`, which also keys its episodes' noise. Without `--seed` the pool seed is random. Rollouts
  don't depend on `--threads` (tested bit for bit). On CUDA the PPO update is not bit-reproducible (atomic-add
  backward kernels), so long CUDA runs drift apart after some iterations even with the same seed. Shared
  curriculum progress depends on env completion order; rerunning a whole training run bit for bit is not a goal.
- Live event logs (`events.py`, watched by `training-gui.py`): each training invocation gets
  `logs/<yymmdd>_<NNN>_<what>/` (gitignored; `--logs-dir` / `$TRIFORCE_LOGS_DIR`). `training.json` lists every
  specialist run in order with its status and is rewritten atomically. `<specialist>.jsonl` is an append-only
  stream (`start`, one `progress` per PPO iteration with steps/target/fraction/sps/eta and headline metrics,
  `checkpoint`, `early_stop`, `error`, `train_end`; the round driver adds `eval_start`, `eval_progress` (≤1/s:
  done/episodes/running success_rate), `eval`) whose last line
  is `end`. `<specialist>.log` (rounds only: `scripts/train_round.py` tees the training console there). The log
  folder's `NNN` may have any width; it is allocated under `<logs>/.lock`. `round.jsonl` / `round.log` cover the round (chain,
  `chain_progress`, errors, `end`). SIGTERM is turned into an interrupt, so a killed run still saves and writes
  `end`. Standalone `triforce.evaluate` and `eval-chain` log a folder of their own (`events.logged_job`: plan kind
  `eval` / `chain`; `--no-log` skips the folder) and end it `interrupted` on SIGTERM. A lab training
  (`triforce.lab.train`) writes `<yymmdd>_<NNN>_lab-<name>`, plan kind `lab-train`, a run entry and a
  `<family>.jsonl` stream a family, all trained at once (docs/lab.md "What a lab job writes"); the lab's bench and
  recorder, and an experiment script running as a job, use `events.progress_job`: a folder whose one
  run's `progress.jsonl` has `eval_start` / `eval_progress` (done of the total in its `unit`, the success so far) /
  `end`, drawn as an evaluation's row. `--events FILE`
  (train, evaluate, eval-chain) writes into a given stream: in a folder with a `training.json` its driver
  (train_round, eval-batch) owns the plan, the stream and its `end`; in a folder without one the job writes its plan
  there
  (`events.has_plan`), so every job has a plan. Every plan names its checkout (`checkout`, `branch`, `commit`), and
  a job's first plan is recorded in its row of the job queue (`jobs.record_plan`, below). An evaluation batch
  (`triforce eval-batch`, below) is one folder, plan kind
  `eval-batch`: every evaluation a plan entry (`name`, `kind` chain / eval / report, `events`, `log`, `output`,
  `total` runs or episodes, `command`; status pending → `evaluating` → `ok` / `failed` / `interrupted` with its
  headline `chain_*` or `eval_*` fields and `wall_seconds`), one `<entry>.jsonl` each (the command's `chain_start`
  / `chain_progress` / `chain` or `eval_start` / `eval_progress` / `eval`, then the batch's `error` and `end`), and
  `round.jsonl` (`start`, `entry_start`, `entry_end`, `end`). Plans record the niceness the job runs at (`nice`).
  `training-gui.py`'s Jobs list shows every job of the machine's job queue, whatever checkout runs it
  (`read_queue`: the live jobs and those that ended in the last 60 minutes, after `jobqueue.sweep` marked the dead):
  each by its card (`job_view`), drawn with widgets (Nov 23, the owner: the 250 test's progress was "essentially a
  tqdm progress bar"; the ASCII bar of `jobqueue.describe` is `triforce job list`'s alone): who, the description,
  its state, a progress bar a counter (`JobCard`/`CounterBar`: done of total, rate, time left; a counter without a
  total its number and rate), its steps each with its state (`StepList`: a build's and a test's), its verb, kind,
  branch and command. A job whose log folder holds its plan (in its row: `jobs.record_plan`) shows that plan's full
  view under its card (its header, its runs' rows, its eval-chain card), and leaves off its card the counters its
  rows show (done, ended, or not reported for 5 minutes: `COUNTER_STALE`); one without (a script, a golden race, a
  `--no-log` evaluation, an old tree's command) is drawn from its row alone, "no progress reported" when it reports
  none: a job in the queue is never invisible (Nov 22, after the lab's trainings ran unseen). An eval-chain's card
  (a standalone chain, the 250-run test's, a round's; a batch's chain rows the same) draws its runs by how they
  ended (`OutcomeBar`: wins blue, stuck purple, deaths red, errors grey, a block a run up to 120), how many took
  each dungeon's triforce in the route's order (`TriforceTiles`) and the furthest route step with its room
  (`ReachBar`), from each `chain_progress`'s `runner.ChainTally` fields; its runs a second and time left. A live log
  folder under the logs root that no job owns (a run the owner started at a terminal) is listed among the running
  ones.
  Folders from another checkout are labelled with its directory and branch. Order (window and web view, Nov 17):
  what runs now is on top, the job that began to run last first (`admitted_ts`; never the folder's name, each
  checkout numbers its own), so a job that starts is added at the top and pushes the others down; then the queued
  ones, each lane's line in the order they will start (`jobqueue.line`) with its place; then what ended, the last
  to end first (`plan_ended`), so a job that ends joins that list at its top and nothing below the running ones
  changes places. Under a "finished" heading below the live ones: the queue's jobs that ended in the last 60
  minutes (`jobqueue.RECENT_SECONDS`, the hour `triforce job list` keeps them too; a `dead` one, whose wrapper is
  gone, shows "process gone") and the folders whose training ended while shown (its plan is no longer `running`, or
  its process is gone: `plan_is_live`). A finished one leaves the list by itself 60 minutes after it ended (after
  the window saw it end, for one that was shown live: `Window._expire_finished`), so the list never piles up. The
  window shows what is going on now and nothing else (the owner, Dec 18): no top bar (no folder picker, no Open,
  no "Clear finished", no "Skip startup": the charts always leave out each run's first iterations); it opens on the
  Jobs / Run plan tabs. The 30-a-second frame timer steps and repaints
  only what moves (`Header.animating`, `RunRow.animating`): a running plan's header and its training or evaluating
  rows every frame, a waiting job's header once a second, a finished folder not at all once its bars have eased to
  their fill (`settled`, cleared when the folder's data changes: `FolderView.poll` repaints it then); the queue is
  read at each scan (`Window._scan`), not in every paint, and a row's sparkline draws a point a pixel. A batch
  folder is one group with its name and one row
  per evaluation: waiting,
  running (the bar is the runs or episodes done of the total, from `chain_progress` / `eval_progress`), done (its
  headline: a chain's arrivals and route-end success, an evaluation's success and health change; `resumed` when an
  earlier run had measured it) or failed. Its Eval tab lists every entry's result and, for a selected entry, the
  outcomes with their share of the evaluation, `108× (10.8%)`: of the chain's runs (where the failed runs ended),
  or of the family evaluation's episodes (start room and ending; `eval` event `by_room_failures`).
- Each job's CPU and load (`triforce/jobload.py`, `JobLoads`; the owner, Nov 25): the GUI's process alone samples
  every running job of this host every 3 s (`INTERVAL`; one sampler shared by the window's timer and the web view's
  thread, rate-limited under a lock). A job's cgroup is read once from its wrapper's `/proc/<pid>/cgroup` (a
  detached job's `tfjob-...service` unit; a job without one is followed by its wrapper's process tree through
  `/proc/*/task/*/children`). **CPU** is the cgroup's `cpu.stat` `usage_usec` between two samples (cores, and their
  share of `os.cpu_count()` threads); **load** is the count of its threads in state R (`cgroup.threads`, each
  `/proc/<tid>/task/<tid>/stat`) smoothed as the kernel smooths its 1-minute average (`load * e + n * (1 - e)`, `e =
  exp(-dt/60)`; first seen, as if it had run that many since its admission); **waiting** is `cpu.pressure` `some
  avg10`. The machine's busy cores (`/proc/stat`) and load average beside the jobs' sums (an ended job's load still
  in it, fading as the kernel's average still holds it) give what is outside the queue; over 3 cores
  (`OUTSIDE_CORES`) for 60 s (`OUTSIDE_SECONDS`) warns, and only while over is `/proc/*/stat`
  read, every 15 s (`OUTSIDE_SCAN`), to name the busiest process outside every job. A unit that ends, a missing
  file, a vanished pid are skipped, never raised; an ended job keeps its last sample (`final`: total CPU time and
  mean cores, when that sample came within 8 s of its end). Cost (Nov 25, at load 60): 3.3 ms of CPU a sample on
  10 jobs of 40 threads (0.11% of a core at one sample in 3 s); the look at every process (650: 6-10 ms) adds under
  0.07% while it runs. The card shows it at its first line's right (`job_load`, `fit_aside`: the longest variant
  that fits beside the headline, so it is cut before anything else; the page's `.jload` shrinks first and
  ellipsizes); the line over the list is `loads_line`.
  Rates: `fmt_rate` is the one formatter of every counter, chain and evaluation rate, never below one (`s/test`,
  `min/chain`, `h/chain` under one a second; `singular`).
- Web view (`training-gui.py`, `WebState`/`WebServer`): beside the window (or alone, `--web-only`, no display
  needed) a stdlib `ThreadingHTTPServer` on `--web-host` (default `0.0.0.0`, every interface) port `--web-port`
  (default 22222; `--no-web` off) answers GET `/` (one page, no external assets, its first snapshot inlined) and
  `/api/state` (JSON), 404 for anything else; nothing reaches the filesystem from a request. Its own thread builds a
  snapshot a second from its own `Training` models, found as [currently running] finds folders, so the window and
  the server never wait for each other; the window's widgets and the page share the Qt-free presentation code
  (`plan_meta`, `row_phase`, `row_badge`, `job_view`, `chain_outcomes`, `chain_tally`, `CHARTS`/`run_chart_data`/`chart_bounds`,
  `run_eval_sections`). No selection: a card per run (training run, batch evaluation, eval-chain), the running
  ones on top (newest start first), the ended ones below them (newest end first); pending runs only in their live
  plan's queue line; a run that ended stays 60 s after its end
  (`WEB_EXPIRE`; a run seen running whose process died, from when that was seen), so runs that ended before the
  server started never show. A taken port (a second training-gui) is an error: one line on stderr and exit 1, with
  or without a window; `--no-web` is the only way to run without the web view.
- The job queue (`jobqueue.py` the scheduler, `job.py` the `triforce job` command, `jobs.py` what a tool does; the
  owner's design, Nov 23; until Nov 23 every tool registered itself in a per-user registry of JSON files and waited
  its own turn after loading, which let 17 chains load their teams outside the line). Every heavy job and every
  build or test suite runs as the child of a `triforce job` wrapper (verbs `run`, `golden`, `build`, `test`,
  `setup`, `list`, `progress`; AGENTS.md "The job queue"), which takes the job's place in line before the command
  starts, waits for a free place, runs it and records how it ended; the tools never wait. No daemon: a server is one
  more thing that can be down while the owner is away; with one database and kernel locks the queue works as long
  as the wrappers do, and a wrapper that dies takes only its own job with it. `triforce job` imports neither
  `triforce._native` nor torch (it works before the first build), and a waiting job is only its wrapper: no model,
  no GPU memory, a check a second (`POLL_SECONDS`).
- State (`jobqueue.py`): one SQLite database, `queue_dir()/queue.db` (`$TRIFORCE_QUEUE_DIR`, else
  `$XDG_STATE_HOME/triforce`, else `$HOME/.local/state/triforce`: per user, outside every checkout, shared by every
  worktree), in WAL mode; every decision (join, sweep, admit, finish) is one `BEGIN IMMEDIATE` transaction, so two
  wrappers never decide at once. `jobs` has a row per job: who (`agent`, `task`, `subtask`, `description`), what
  (`verb`, `kind`, `command`, `work`, `estimate`), where it stands (`status` `queued` → `running` → `completed` /
  `failed` / `interrupted` / `timeout` / `dead`, `place`, `queued_ts` / `admitted_ts` / `finished_ts`, `exit_code`,
  `result`) and its progress (`log_dir`, `plan`, `progress`, `steps`); `history` a row per finished job (kind, work,
  estimate, the seconds it actually ran). The tests run in a session directory with `$TRIFORCE_JOB_ID=0` (a job
  without a row: the tools start, their reports change nothing; `tests/conftest.py`).
- A locked database (Nov 30, 01:09-01:11: the weekly `fstrim.timer` discarded 350 GiB of `/home` in 2m17s and
  stalled the disk; a commit waiting on its sync held the write lock past SQLite's 60 s busy timeout, and five
  waiting wrappers died of `database is locked`, their jobs `dead`). A wrapper's every write (joining, each check
  of its turn, its steps and command's pid, the end of the job) tries `BEGIN IMMEDIATE` again while the database
  stays locked (`jobqueue.begin`, pausing 0.25 s doubling to 8 s between tries), for up to an hour
  (`LOCKED_SECONDS`), saying so in the job's log at once, then once a minute, and when it is free again; a running
  job's steps or pid still locked out after that are said and left unrecorded, so a lock never ends a job.
  A speed sample tries until the next one is due; `triforce job list`, `queues` and `history` wait as a wrapper
  does; the training GUI and `job wait` skip a read that fails. A commit is not synced by itself
  (`synchronous=NORMAL`, WAL's own: a power cut may lose the last commits, never the file; the checkpoints sync), so
  it no longer waits on a stalled disk with the write lock held. Wrappers started by older code keep their old
  behaviour.
- Places are kernel `flock`s in `queue_dir()/locks`: each place is a lock file named for its queue and its number
  (`regular-1`, `regular-2`, `express-1`, `spare-1` in the jobs lane, `tools-1`, `tools-2` in the tools lane), and a
  job runs only while its wrapper holds that place's lock; the lock is handed to the command too (`pass_fds`), so a
  place is never free while anything of its work runs. Each wrapper also holds its job's lock (`job-<id>`) for its
  lifetime: a live job whose lock can be taken has lost its wrapper, and `sweep` marks it `dead` at every decision
  (the kernel freed its place already). No /proc heuristics, no stale entries, nothing to clean up for the line to
  move.
- The queues (the owner, Nov 24: "configurable from a yaml file or something [...] queue: name / max-parallel: n /
  max-job-length: time [...] we just edit/save the file and the queue can work a bit differently"; `jobqueue.py`
  "the queues"). **One file, `queue_dir()/queues.yaml`** (`config_path`), beside `queue.db`: the queue is the
  machine's, shared by every worktree, so its settings live with its state and not in a checkout; a test's queue
  folder (`$TRIFORCE_QUEUE_DIR`, every test and the suite's session) has its own, so no test reads the live one.
  Without the file the default (`DEFAULT_TEXT`, what `triforce job queues --init` writes) is in force. The file is
  a list of queues, each with the keys below and no others (and, since Dec 18, one entry without a name for the
  machine's rules: queue v2, below):
  - `name`: its places are `<name>-1` .. `<name>-N`; lower-case letters, digits and `_`, a letter first, at most
    20, not `job` (a job's own lock is `job-<id>`) nor a word YAML reads as a boolean or null. The queue named
    `tools` runs the builds, test suites and setups (the tools lane) and nothing else; it must be there, and takes
    `name` and `max-parallel` only.
  - `max-parallel`: how many of its jobs run at once, 1 to 4 (`MAX_PARALLEL`); 8 places in all, tools included
    (`MAX_PLACES`; the queues of Nov 23 held 5, the default 6).
  - `max-job-length` (optional): only a job estimated at or under it, or run with `--express`, takes it; a duration
    with its unit (`90s`, `10m`, `1h30m`), 1 minute to 24 hours (`JOB_LENGTHS`). Without it, any job.
  - `load-average-max` (optional): a place of it is given only while the machine's 1-minute load average is at or
    under the line; 1 to 60 (`LOAD_LINES`: three times the 20 threads); since Dec 18 never to a training (queue v2,
    below). The owner's rule: above the line nothing
    new starts there, work already running finishes, and it opens again once a reading is at or under the line. The
    reading (`/proc/loadavg`'s first number, `read_load`) is kept in the database (`settings` 'load',
    `load_reading`) and taken again only once it is a minute old (`LOAD_SECONDS`), by whichever wrapper asks first:
    twenty waiting wrappers read the machine once a minute between them, and agree. A load that can't be read
    keeps the queue closed.
  One queue besides tools must have neither limit (a long job could otherwise wait forever). Nothing else is a key:
  a lane, a priority or a per-queue nice would each be a second way to say what the order of the file and the
  tools queue already say. **A job tries the queues in the file's order and takes the first free place of the first
  open queue it may take** (`options`, `assign`): with the default, a job of 10 minutes or less (or `--express`)
  tries express, then regular, then spare; a longer one regular, then spare; a training spare, then regular (queue
  v2); a build or a suite tools. The file's
  order is the whole rule, so the owner sees it where he edits it. **Read live**: every waiting wrapper reads the file
  at each check of its turn (once a second: a small file, parsed in microseconds), so a save counts within a
  second, nothing restarted. **Refused loudly, never fatal**: a file that can't be read or breaks a rule
  (`parse_config`: the line, the key and what is allowed, e.g. `line 7: max-parallel 9 for queue regular: a whole
  number from 1 to 4`) is ignored and the configuration last in force stays: each read that finds a good file (or
  none: the default) keeps its text in the database (`settings` 'queues'), so every wrapper, one started after the
  bad save too, keeps the same, never a wider one; the waiting jobs' lines (at once, then every 5 minutes), `job
  list`, `job queues` and the GUI say "`<file>` is ignored (`<why>`): the configuration last in force stays".
  YAML read without PyYAML (`read_entries`: the block style `--init` writes, comments, quotes; anything else
  refused with its line): the training GUI imports `jobqueue` with no project packages; a test holds that PyYAML
  reads the same values. Since queue v2 (Dec 18, below) the code reckons every row by its own rules: the older
  code's constants (`LEGACY`, the `queues_aware` mark of Nov 24) are gone, and no wrapper of older code queues beside
  it (the cutover, below). Never two jobs in one place (the locks). `triforce job queues` shows a job running in a place
  the file lacks (an earlier file's) as "outside these queues".
- The command (`job.py`): the wrapper's child, in its own process group, killed when the wrapper dies
  (`PR_SET_PDEATHSIG`; `jobqueue.child_setup`), at niceness 15 (`RUN_NICE`: `run`, `golden`) or 10 (`TOOL_NICE`:
  `build`, `test`, `setup`, with `CARGO_BUILD_JOBS=4`), only ever raised. Its stdout and stderr pass through and the
  exit code is the command's; the wrapper's own lines go to stderr (`triforce job: ...`). SIGTERM, SIGINT and SIGHUP
  to the wrapper are forwarded to the group (a job stopped while it waits ends `interrupted`). `--timeout D` sends
  SIGTERM, then SIGKILL after 30 s (`GRACE_SECONDS`): status `timeout`, exit 124 (a golden race's timeout is its
  result, exit 0). Priority, time limits and the cargo job count are the queue's: `nice`, `ionice`, `renice`,
  `chrt`, `timeout` and `CARGO_BUILD_JOBS=` (and the queue's own variables) after `--` are refused (exit 2). A
  command from an old version's tree runs under `run --timeout D` like any script; the wrapper sets
  `TRIFORCE_NO_WAIT=1` (`OLD_QUEUE_OFF`), which switches that tree's own line off.
- Work and estimates: for a queued tool (`triforce train|evaluate|eval-chain|eval-batch|select-checkpoint`,
  `train_round.py`, `full_runs.py`, `triforce.lab.train|record|bench`, `zelda-headless.py --golden`; `job.tool_of`)
  the wrapper first makes a dry call with `$TRIFORCE_JOB_ESTIMATE` set: the tool checks its arguments and
  `jobs.announce` writes its kind and `work` there and exits 0 before anything loads (an argument error fails before
  the wait, the estimate never needs a loaded model); a script's `jobs.require_job` answers `script` with no work.
  Work is three coarse units (`UNITS`): `train_steps` (a round's specialists x iterations x steps per update,
  `--train-args` winning as in the training's command, `train_round.effective_schedule`; a training's iterations x
  steps per iteration), `eval_episodes` (`evaluate.episode_count`; a round's evaluation of each specialist; a
  batch's evaluation entries) and `chain_steps` (runs x the route steps a run plays, `runner.steps_played`: a
  full-route run is ~200, a Dungeon 5 run 23); a batch sums the entries an earlier run hasn't measured. The
  estimate is work x rates, each rate (seconds per unit, `jobqueue.rates`) refitted from the `history` table over
  the 20 latest completed jobs that did some of that unit (`RATE_WINDOW`; their seconds less their other work at the
  other units' rates, a total over the amounts, so a big job weighs as its size), else `DEFAULT_RATES` (Nov 15:
  0.00044 s per training step, 0.046 s per evaluation episode, 0.0026 s per chain run-step). **A chain is
  estimated by its segment** (the owner, Nov 23: "Fix the estimate [...] It would have been fine if not for
  estimating 37 hours": a batch of the full route and 17 segments at 1000 runs was estimated at 37 hours; one rate
  per asked step can't fit a Dungeon 3 segment's 18 steps of long fights and the full route's 290, most never
  played): a chain tool announces `chains` in its work (`runner.chain_entry`: `shape` = `<route>:<start>-<end
  step>[:power-on]`, runs, parallel, asked steps; a batch one per chain entry, named for it), the wrapper records
  the seconds each took when the job ends (`jobqueue.chain_seconds`: a lone chain's run time, a batch entry's
  `wall_seconds` from its plan, an interrupted batch's finished entries too), and `jobqueue.chain_model` turns
  them into run-seconds per shape, `(seconds - CHAIN_START_SECONDS) x lanes / runs` (`chain_lanes`: the games that
  really play side by side, min(parallel, runs)), the median of the last `SHAPE_WINDOW` = 3 (a short window: the
  machine's load moves a segment's time 2-3x within a day). A chain of fewer than `SHAPE_MIN_RUNS` = 20 runs is a
  smoke and teaches nothing (Nov 24: a 5-run smoke of the 250 test, read as 445 s a run, put the next 250 test at 3
  hours for its 10-22 minutes). A chain of a known shape takes `CHAIN_START_SECONDS` (10) + runs x run-seconds /
  lanes; an unseen one the learned shape nearest in steps asked, of its own route when one is known, by the square
  root of the steps' ratio (a rule of thumb for a shape's first run: typically 4.8x off on the 10 such chains of
  the history, 5.1x at the rate per asked step, against 1.6x for a seen shape), and its asked steps at the
  `chain_steps` rate only while no chain is learned at all. When a job with chains ends, every live job whose work
  names its chains is estimated
  again (`refresh_estimates`); a job an older tool announced keeps its estimate. Measured on the 64 chains and
  batches of the history before this (each estimated from the chains that ended before it): within 2x 39 against
  33, median actual / estimate 1.13 against 1.46, the jobs over 15 minutes 0.19-2.4x against 0.23-9.9x; a segment
  run twice under different loads or teams takes 2-6x apart, which no estimate from the shape can follow. A command
  the queue can't measure (a script, an old version's tool) needs `--timeout`, which is its estimate; a golden race's
  `--timeout` is too. `triforce job list --calibration`: per kind, over its 20 latest completed jobs, the median and
  the worst actual / estimate, and the rates; a running job past twice its estimate is `OVERRUN` (`OVERRUN`,
  `jobqueue.overrun`).
- The lanes (`jobqueue.line`): the jobs lane orders its waiting jobs by score, `estimate − 0.5 × seconds waited`
  (`AGING`; lowest first, ties by join time): a short job goes before a long one and a long one moves up as it
  waits, passing fresh short jobs once it has waited about twice its own estimate, so nothing starves. In that
  order they take the free places of the queues they may take (above), so a short chain or a 250 test doesn't wait
  for the hour-long trainings that usually hold both regular places (two at a time is a bit faster than one, more
  are not: load averages of 120 when they piled up; the spare place adds a third only while the machine has room).
  A job that gets none waits, and one behind it may still take a place it can use. The tools lane (`build`,
  `test`, `setup`) is first come first served in the tools queue (since Dec 18 held by the busy load, never longer
  than 15 minutes, and one full suite at a time; below). A
  waiting wrapper prints `triforce job: #12 A-T-S (run) waits for a place in regular (2 of 2 running); spare is
  closed: load 22.4 above 15; estimated 40 minutes; 2 jobs are running (...)` at first, every 5 minutes
  (`UPDATE_SECONDS`) and when the file's warning or what holds it changes, then `... starts (regular-1, nice 15,
  ...)`. `triforce job queues` prints the queues in force (where from, the load reading, each queue with what it
  runs, open or CLOSED and why, its places taken, what runs in it and waits for it; the machine's rules; each line
  in the order it starts with what each job waits for); `triforce job list` heads its listing with `queues: express
  1/1 · regular 2/2 · spare 0/1 closed: load 22.4 above 15 · tools 1/2 · trainings 0/2 · full suites 0/1` and the
  same warning; the training GUI shows that line over its list (window and web view) and a waiting job's card says
  what it waits for.
- Moving a job up (the owner, Nov 23: "a right click in the gui that goosed something to the top of the fast or slow
  queue"; `jobqueue.move_to_top`, `triforce job top ID [--undo]`, the training GUI's right click on a waiting job's
  box, "Move to the top of its line" / "Back to its own place"): a waiting job goes to the top of its own line (the
  jobs line or the tools line), ahead of every job not moved; several moved: the one moved last first; the rest in
  their usual order. Only the order changes: nothing running stops, the lane, the estimate and whether the job may
  take the express place stay (a long job moved up still waits for a regular place, and an express-sized job behind
  it still takes a free express place). The row's `top_ts` is the mark (cleared by `--undo`), `moved_ts` and
  `history.moved` keep that it was moved; `job list`, `job history` and the GUI say "moved to the top by the
  owner"; the web view shows the mark and offers no control. The owner's move comes before the trainings' place at
  the head of the line; it changes no rule (a moved training still waits for a slot, a moved `--after` job for its
  jobs). Places are one holder each (their file locks). Agents don't move their own jobs.
- **Queue v2: trainings first, `--after`, the busy load, one full suite, `--express`'s length, SLOW at a similar
  load** (the owner, Dec 18, after several weeks of use: "Go ahead and start work on it now"; QueueV2). What the
  queue of Nov 24 cost: a read took the regular place a training ended while the next training waited (stage 1 and
  PPO lost about an hour each; agents scripted trainings ahead of reads); the spare place (open at load 15 or less)
  started goriya as a third training beside two, against the GPU rule of two, so agents stopped queuing ahead; a
  pipeline (training, reads, the next training) needed a hand-written watcher and the machine sat idle about 7
  hours when its agent's session ended overnight; two `pytest -n 8` suites with cargo beside two trainings took the
  load past 100 and both trainings ran at half speed (about 90% of their speed at load 35-50, 50% at 85-100); every
  SLOW / OUT OF BOUNDS of those weeks was the load (Slow205b, backlog); a 40-minute job with `--express` held the
  only express place. The design (`jobqueue.py`'s docstring has the rules in short):
  - **Trainings are a kind the queue knows** (`jobqueue.is_training`: kind `train`, which `triforce train` and
    `triforce.lab.train` announce; `run --training` gives a script that trains the same kind, and so does a command
    that names a training's entry point, `job.trains`: `bash -c '... -m triforce.lab.train ...'`; a job that reports
    a training's speed without being one becomes one at its first speed sample, flagged `undeclared-training`,
    `jobspeed.Watch`). At most `max-trainings` (default 2) run at once, in whatever places: a training over it waits
    "for a training slot" and the places it would take go to the jobs behind it. In the jobs line the waiting
    trainings come first, then the other jobs (each part by score, as before), so a place a training may take goes
    to a waiting training before any other job; a short job still takes the express place a training can't. No load
    line holds a training (neither the busy load nor a queue's `load-average-max`): the cap is what keeps trainings
    from crowding the machine. **A training takes the places no load line holds from it first** (a long-job queue
    with a `load-average-max`: spare), then the open queues (neither `max-job-length` nor `load-average-max`:
    regular), **and never the last place of the open queues without a training** (`keeps_open`): under the owner's
    file two trainings run in spare and one regular place, and the other regular place always runs the long jobs
    that are not trainings, at any load (the design review: two trainings in both regular places, spare closed at
    load 15 to reads, and every long read waited for the whole training backlog). The cost: a second training waits
    for a read in spare to end when one regular place already has a training (a read starts in spare only at load 15
    or less, so it was there first). The cap the places allow is `Config.max_trainings` (`job queues` says when
    `max-trainings` is more). The owner's move to the top (`job top`) still comes before everything. A short smoke
    training is a training: it waits for a slot like any other (it takes the GPU's memory as one).
  - **`run --after JOB[,JOB] [--after-ok]`**: the job joins the line at once and takes no place until every job it
    names has ended, however each ended (`after_states`). With `--after-ok` each must have completed: if one ended
    otherwise (failed, interrupted, timeout, dead, skipped) the job ends `skipped`, exit 3, never run, its result
    naming the job; a pipeline of `--after-ok` jobs is skipped job by job (a run plan item counts `skipped` as
    failed). The ids must exist when the job joins (refused otherwise, exit 2), so a job can only wait for jobs that
    joined before it: no cycle can be made; inside a job, `--after` that job is refused (it would wait for its own
    end). Its wait for a place counts from the end of the last job it waited for (`ready_ts`), not from its join,
    so a pipeline queued up front doesn't pass the line on the aging it earned while blocked. **`--detach` waits for
    the job to join** (at most `DETACH_JOIN_SECONDS`, 2 minutes) **and prints its id on stdout**; a unit that ends
    before its job joins (a tool's argument error) fails at once with the end of its log (exit 2); a job not joined
    in time prints nothing and exits 124, its unit going on. So a whole pipeline is queued up front and survives
    its agent: `set -e; T=$(triforce job run --detach ... -- TRAINING); R=$(triforce job run --detach --after $T
    ... -- READ); triforce job run --detach --after-ok $R ... -- NEXT_TRAINING`. A training inside a job (not
    detached) is refused: it would wait for a slot its own job may hold.
  - **The busy load** (`busy-load`, default 45): above it no job but a training starts in tools or in a queue with
    a `max-job-length` or a `load-average-max` (under the owner's file: express, spare, tools); the open queues
    (regular) still start any job, so every job can run. Under it, **one job a minute** starts in those queues
    (`Gate`: after a start there the others wait `BUSY_GAP_SECONDS`, 60, the time the 1-minute load average takes to
    see it; the review: one reading of 34 would otherwise start a suite, a build and a read together, problem 4's
    shape).
    **A tools job that has waited 15 minutes starts whatever the busy load** (`TOOLS_PATIENCE`, still one a
    minute; the wait counts from its join or its `--after` jobs' end, whatever held it: the load, the suite slot or
    the jobs ahead of it): builds and suites are what every agent needs to land anything, and the record holds a
    stretch of 90 minutes above 45. Why
    45: the speed samples of Nov 27-Dec 18 put two trainings alone at load 32 (median; 90th percentile 39), with one
    other job 34 (47), with two 48 (68): 45 lets two trainings run with one more job of any kind and holds the
    next; 40 would close tools a tenth of the time beside two trainings and nothing else.
  - **One full suite at a time** (`max-suites`, default 1): a `triforce job test` of the python or rust suite is
    kind `suite` (`pytest -n 8`, cargo's test programs; `test asm|check` stays `test`), and at most that many run at
    once; a build, a setup or a light suite still takes the other tools place.
  - **`--express` above `max-job-length`: stopped at the length.** A job that takes a place of a queue with a
    `max-job-length` by `--express` alone (estimated over the length, or not at all) is stopped there at that
    length: SIGTERM, the grace, SIGKILL; status `timeout`, exit 124, its result `stopped at express's 10 minutes
    (--express)`; its start line and its state (`stops at 10m (--express)`) say so, and so does a note when it
    joins. A job whose estimate is within the length is never stopped for it (the estimate was the queue's guess,
    not a promise), nor one that lands in a place without a length. Chosen over refusing: `--express` exists for the
    jobs the queue estimates too long; in the 21 days before, 1,324 scripts ran with `--express` and a `--timeout`
    over 10 minutes, 998 took express and only 87 ran past 10 minutes: refusing would break the 1,237 that behave,
    stopping hits the 87.
  - **The SLOW normal at a similar load** (`jobspeed`): a training's normal for an interval is the median steps a
    second a game, over the ended trainings of its shape, at that interval's 1-minute load, no longer by how many
    trainings ran beside it. The record is cut in load bands of 15 (`LOAD_BAND`: 0-15, 15-30, ...); a band's normal
    needs 3 ended runs with 10 minutes or more in it (as before), and sits at its runs' mean load. A load in a band
    with a normal is judged on the line between it and its neighbour band on that side, when the neighbour has one,
    else against its own; a load in a band without one is not judged. So the normal moves with the load and steps
    nowhere, and outside the record's reach nothing is judged rather than misjudged; an unjudged interval neither
    extends nor breaks a SLOW stretch (a training SLOW when its load leaves the record's reach stays SLOW, and the
    wrapper says "back within bounds" only after an interval judged within them: the code review), and the last
    line says what share of the run was judged. Chosen over
    CPU-seconds per 1000 steps because the samples already hold the load (every one since Nov 25), so the normal is
    there today, and because the load explains what the flags were: on the 20-game graphs shape a game ran 61 steps
    a second at load 15-30, 48 at 30-45, 34 at 45-60, 27 at 60-75 (beside one other training), while at one load
    the trainings beside it changed nothing (30-45: 47.7, 47.7, 47.8 beside 0, 1, 2). CPU-seconds per step would
    need the wrapper to read its job's cgroup (a non-detached job has none) and has no history to be a normal from.
    Perf43's `REFERENCE` (by trainings beside, at unknown loads) is gone with the trainings bucket.
  - **The file** (`queues.yaml`, the owner's): the new keys are the machine's, in one entry without a name (each
    optional; a file without the entry, his of Dec 9, runs the defaults): `max-trainings` 1 to 4, `busy-load` 1 to
    60, `max-suites` 1 to 4 (`RULE_LIMITS`). A queue's keys are unchanged; `load-average-max` now holds every job
    but a training. Refused with the line: a machine's key in a queue, a queue's key in the machine's entry, two
    entries without a name. `--init` writes the entry with the defaults; `triforce job queues` prints the rules in
    force with their keys and the entry's form, since his file's own comments are of Nov 24.
  - **What a waiting job says** (`Survey.annotate`; `triforce job list`, `queues`, the wrapper's line at once, every
    5 minutes and when what holds it changes, the GUI's card in the window and the web view): `waits for a training
    slot (2 of 2 trainings running: #8401, #8402)`, `waits for #8401 (running) to end (--after)`, `waits for a full
    suite slot (1 of 1 full suites running: #8405)`, `... regular keeps its last place without a training for the
    other jobs`, else as before (`waits for a place in regular (2 of 2 running); express is closed: load 52.3 above
    45`). Its state line (`jobqueue.tags`, the card's state) ends with the short form: `waits: training slot`,
    `waits: after #8401`, `waits: load` (a place it may take is free but the load holds it), `waits: suite slot`; a
    job held by `--after` or a slot shows no place in line, and "N jobs ahead" counts only those that may start
    first. The queues' line: `spare 1/1 closed but to trainings: load 32.0 above 15 · ... · trainings 2/2 · full
    suites 0/1`. A `skipped` job is shown as ended, `skipped`.
  - **Changed from the lead's proposal:** the load gate holds no training anywhere, the spare place's own line
    included (a training waiting on spare's 15 while reads hold regular is problem 1 again); the gate covers every
    queue with a limit (not three names), so a queue the owner adds is covered by the same rule; trainings take
    spare first and keep a regular place for the other jobs; `--express` stops rather than refuses (above); SLOW
    drops the trainings-beside bucket for the load (the data above); `--detach` prints the job's id (without it a
    detached pipeline can't name its jobs); an `--after` job's aging starts when it is ready.
  - **One database, no mixed versions** (the owner, Dec 18: "no backward compatibility, no mixed-version
    operation"). The same `queue.db`, its new columns (`after`, `after_ok`, `ready_ts`, nullable) added in place by
    the first wrapper's join, not a fresh file: its history (the rates, the chain shapes, the speed normals), the
    record kept for good and the run plan's links (job ids in `plan.db`) live there, a fresh file would number jobs
    from 1 again, and the place locks are shared either way, so a fresh file would hide the running trainings from
    the cap. Older code ignores the new columns (it reads rows by name and writes its own). **The schema changes at
    a join alone** (`jobqueue.setup`, in `Wrapper.join`; Dec 18: a branch's test suite, connecting to report its
    progress, changed the live `queue.db`'s schema with the branch's code): `connect` makes the schema of a new file
    and never changes an existing one (until a join does, a row reads None for a column the file lacks), and a job's
    command reports into its row, or reads it, through `jobqueue.reporter`: the file as it is, never made, no schema
    statement, a report naming a column the file lacks skipped (`jobs`' reports, a suite's progress, the timing log's
    job). The code reckons every row by
    these rules alone (the older code's `LEGACY` constants, `queues_aware` and `top_aware` are gone), and nothing in
    the database guards against a wrapper of older code: an old wrapper and a new one beside each other would each
    order the line its own way (each could wait for the other) and the old one would ignore the training cap and the
    load, so the cutover (below) is one moment the lead picks, after which every job is queued by this code. Places
    are the same lock files, so a job of older code still running holds its place whatever any wrapper reckons, and
    its row (kind `train`) counts it as a training.
- **The cutover to queue v2 (temporary: this bullet is deleted once the cutover is done).** Nothing of this code
  changes the live queue before step 4 as long as this branch's work is queued by main's CLI: the tests use queues
  of their own (`tests/conftest.py` points `$TRIFORCE_QUEUE_DIR` and `$XDG_STATE_HOME` at the session's own
  folders), and what a test run of this branch sends the machine's queue (its suite's progress, its timing log's
  read of the job) goes through `reporter` (`test_no_test_changes_the_machines_queue`). This branch's own
  `.venv/bin/triforce job` would join the live queue with this code (its join adds the columns, and it would reckon
  by these rules beside the older wrappers): it is not used before step 4. **No job is stopped for the cutover**
  (the owner, Dec 18: "Any cutover weirdness is fine...as long as we don't lose and have to restart work": an odd
  display or too high a load for a while is accepted, a job lost is not). What that rests on is proved with the old
  code itself (`tests/test_queue_cutover.py`, temporary like this bullet: `OLD_COMMIT`'s package from git, run as
  its own wrappers on a database of the test's): an old wrapper's job (its progress and a training's speed
  reported the old way) runs on while this code's wrappers join (the join's `ALTER TABLE ... ADD COLUMN`, in its
  short transaction), run jobs of every new kind and `job list` and the GUI read the line; it reports on, ends
  `completed` with its child's exit code and frees its place; and an old wrapper joining a line of this code kills
  nothing and runs its own job too. The old wrapper's code agrees: while its command runs it writes the row only
  from its speed watch (every failure skipped), `record` (a multi-step job's steps, its child's pid: a locked
  database waited out for an hour, then left unrecorded) and `finish` (after the child ended: its work is done
  whatever happens to the row); a statement fails on a column only if one it names is gone, and this code drops no
  column, rebuilds no table and adds its columns only with `ADD COLUMN` (a schema change the old connections
  re-prepare for by themselves). At a moment the lead picks:
  0. `queue.db` is backed up just before the merge, while the wrappers run (sqlite3's `.backup` copies one
     consistent snapshot without stopping a writer; a plain `cp` of a WAL database may not be one):
     `sqlite3 ~/.local/state/triforce/queue.db ".backup /backup/triforce/queue-before-v2.db"`.
  1. The lead tells every agent to queue nothing until told; `triforce job list` (main's CLI) shows the line.
  2. The line drains by itself: each job waiting starts by the old rules as places free; nothing is stopped.
     Scripts that queue jobs of their own (a pipeline such as `experiments/r45/ppo205/ppo.sh`, a hand-written
     watcher, a `triforce land` in progress) are asked to hold their next job, or let be: one that queues with an
     old CLI after step 4 makes an old wrapper among new ones, which kills nothing (proved above) but reckons the
     line by the old rules (it may start beside two trainings, and the two kinds of wrapper may each wait for the
     other with a place free: time lost, no work). Best before step 4: no old job waiting.
  3. The jobs in flight (running under older code) are left to run, and the new rules see them through throwaway
     holders that are not part of the queue: each one's own row and lock. Its lock holds its place; its row counts
     it among the running (`trainings N/2` for kind `train`: `job list` says `run train`). A training running as a
     script (kind `script`, e.g. `bash -c ... -m triforce.lab.train`) is not counted by its row, so its row is made
     its holder by one statement: `sqlite3 ~/.local/state/triforce/queue.db "UPDATE jobs SET kind = 'train' WHERE
     id = N AND status = 'running'"`; it stops counting when its own wrapper ends it. Not a holding job queued
     beside it: that would take a second place (the design review: with two trainings in flight, the regular place
     the reads keep). A suite running under old code (kind `test`) and an old `--express` job are not held by the
     new rules; both end within minutes.
  4. queue-v2 is merged into r45-int and main (the lead's landing), so main's CLI (`~/git/triforce/.venv/bin/triforce`)
     runs this code. `triforce job queues` from main shows `trainings N/2` with the jobs in flight counted; the first
     job queued (its join) adds the columns.
  5. The training GUI is restarted (it imported the queue's code at its start, and its old code refuses to move a
     row without `top_aware`): `uv run training-gui.py` in the main checkout. Then the lead tells the agents
     queuing is open again: every job from main's CLI or a worktree cut after the merge; a frozen worktree's job runs
     under main's CLI from the tree's folder (`~/git/triforce/.venv/bin/triforce job run ... -- <the tree's
     command>`, `job build`, `job test`; its tools announcing their work to it as before), never under the tree's
     own `triforce job` (older code: nothing refuses it, so this is the rule the agents keep). A wrapper of older
     code since Nov 24 marks its row `queues_aware` and this code doesn't, so one read finds a job queued against the
     rule after the cutover (`T`, the time of step 4): `sqlite3 ~/.local/state/triforce/queue.db "SELECT id, agent,
     checkout FROM jobs WHERE queues_aware = 1 AND queued_ts > T"` (a check in the recipe, not code).
  6. Rollback, if it comes to that: drain the same way and revert the merge (older code ignores `after`: every job
     still waiting on one would start at once, so none may wait; the new columns stay, ignored; rows this code
     ended `skipped` or queued as kind `suite` stay as written: older code's `ENDED` lacks `skipped`, so its `job
     list` leaves such a row out of what ended).
  7. When the jobs in flight of step 3 have ended, this bullet and `tests/test_queue_cutover.py` are deleted (one
     commit on r45-int).
- Progress: a tool's log folder is named for the job, `<yymmdd>_<NNN>_<agent>-<task>-<subtask>` (`jobs.label`, from
  `$TRIFORCE_JOB_LABEL`), and its first plan is recorded in the job's row (`jobs.record_plan`), where `triforce job
  list` and the training GUI draw its runs. A command reports its movement into the row's `progress` JSON (one
  counter per label: done, total, unit, the rate over the last minute) with `jobs.progress(done, total, unit)` (at
  most a write every 2 s), a shell script with `triforce job progress DONE [TOTAL] --unit U`, any command with `run
  --progress-lines FILE --total N` (the wrapper counts the file's lines); `build`, `test` and `setup` show their
  steps (`steps`). `triforce job list [--all]`: what runs, what waits in which order, what ended in the last hour.
- The test suites (`triforce job test`, `job.test_steps`; the owner, Nov 23): the Python suite runs in
  `PYTEST_WORKERS` = 8 processes (pytest-xdist, `--dist worksteal`: a test to whichever is free; 410-433 s in one
  process, about a minute in eight, on a quiet machine; 12 were slower than 8, and the tools lane runs two suites at
  once). `tests/conftest.py` runs in every worker (its own states dir, queue dir, `$XDG_STATE_HOME` and session
  fixtures); the controller runs no test and reports the suite's tests done of collected into the job's row (the
  total from `pytest_xdist_node_collection_finished`, each test's end forwarded by xdist) through a report-only
  connection (`jobqueue.reporter`: since Dec 18 a test session never changes the queue's schema; a branch's suite
  reporting its progress through `connect` once changed the live `queue.db`'s). **Timing logs** (`testlog.py`, a
  pytest plugin that `pyproject.toml` loads for every run of the repo): the reporting process (the controller, or
  the one process) writes `<logs>/<yymmdd>_<NNN>_tests-<suite>[-<job label>]/tests.jsonl` (`events.EventLog`;
  `<logs>` is `$TRIFORCE_LOGS_DIR`, else the main checkout's `logs/`, so a worktree's runs join one history; no
  `training.json`: the training GUI does not list it): `start`, a `test` line per test as it ends (`id`,
  `outcome`, `seconds`, `setup` / `call` / `teardown`, `worker`) and `summary` (checkout, branch, commit, `job`:
  id, label, agent, task, subtask; `workers`, `load` at the start, `wall`, `collected`, `counts`, `test_seconds`,
  `exit`). The Rust suite runs as `python -m triforce.cargo_tests -- cargo test ...` (the owner, Nov 23: "Test rust
  is now the extremely long leg of testing"), built with the `release-tests` profile (Cargo.toml: release without
  link-time optimisation; under `release`'s thin LTO each of the 60 test programs re-optimised the whole crate
  graph, 2459 of the build's 2621 CPU seconds on Nov 23): `cargo test --no-run --message-format=json-render-diagnostics` builds
  and lists the test programs (`compiler-artifact` messages of test profile), each program's `--list` counts its
  tests (the job's progress: `Rust tests` done of that total, a program's counted as it ends, the doc tests added
  when they end), and the programs run `cargo_tests.JOBS` = 6 at a time, the longest first (each one's median
  over the last five whole Rust suites of the timing logs; a program without history first), each with the
  harness's own threads (Nov 23, load 11-30: the test phase is the longest program, 141 s; `--test-threads=3` a
  program made it 170 s: `bomb_mask`'s and `attacks`' ten long tests waited for each other), each as cargo runs
  it (its package's folder, `CARGO_MANIFEST_DIR`, the build scripts' library folders on `LD_LIBRARY_PATH`), the
  doc tests (`cargo test --doc`) as one more entry. Every program runs whatever another did (cargo stops at the
  first failing program); each one's output is printed whole under cargo's `Running` line when it ends, the
  failed ones named again at the end with the `-p PACKAGE --test NAME` that reruns each; the exit code is cargo's
  (101 when a test failed). A `test` line per program (`<package> tests/cli.rs`, `<package> unittests
  src/lib.rs`, `<crate> doctests`; `seconds` its wall time; the counts of its `test result:`; stable Rust has no
  per-test times) and a summary with `compile` (the build's seconds) and `test_wall`. `--no-run` or `--doc` run
  cargo itself, read line by line. `triforce test-times`
  (`testlog.report_main`) reads every folder with a summary: per suite the wall time run by run, each test's median
  and worst over the last `--last` runs, the `--top` slowest, the tests whose newest time is 1.5x and 1 s over the
  median of the runs before; plain text or `--json`.
- Enforcement (`jobs.ENFORCE`, the owner, Nov 23): `announce` and `require_job` return inside a job
  (`$TRIFORCE_JOB_ID`, inherited by every child: a batch's chains, a round's trainings) or with a terminal attached
  (`jobs.attended`: the owner at a shell); otherwise they print the `triforce job run ...` form of the same command
  and exit 2. Every script that plays, trains, collects or crunches calls `jobs.require_job()` first. Library code
  calls neither, so the play, replay and build tools that share the evaluation code (play-zelda, zelda-headless
  without `--golden`, create-video, zelda-map, `tf replay`) are not queued.
- The run plan (`runplan.py` the record and its rules, `runplan_cli.py` the `triforce plan` command; the owner,
  Dec 8; `docs/run-plan.md`): each retrain's phases, work items, owners, dependencies, gates and the queue jobs
  linked to them, in `queue_dir()/plan.db` (SQLite beside `queue.db`, a file of its own so a plan write never holds
  the queue's lock; WAL, `synchronous=FULL`, an append-only `events` table by trigger). Every write is one
  `jobqueue.transaction` (`what='plan.db'`) that re-reads what it checks, writes, rebuilds the graph and refuses a
  cycle (printed), then appends its events; a refusal (`PlanError`, exit 2) writes nothing, the caller's own repeat is
  `AlreadySo` (exit 3). Only the stored decisions are kept (`todo`, `doing`, `done`, `cancelled`, a hold): `derive`
  computes every shown state (planned, ready, in progress, blocked, done, cancelled), the marks (results in, out of
  order, rests on, anyway), the phase states, blockers, the long pole, its head and the last leg, ready, who and the
  ETAs (`jobqueue.time_left`) from the record and the queue's rows on every read; a job that completes shows its item
  done at once and `plan settle` stores it (the owner's rule; `--manual` opts out). `snapshot`/`document` are the
  JSON-safe dict the GUI tab and the web view draw ("The snapshot" in the design); `export_block` renders the record
  alone (no queue, no clock) into the version's document. One code writes: `plan new` records its checkout as the
  writer and every later write from another is refused. `connect` never migrates (`triforce plan migrate` does);
  reads never create `plan.db`. `triforce job run|golden --item` links through main's CLI (`job.PlanLink`):
  `check-link` before the job queues, `link` after it joins, `settle` before the wrapper exits. Standard library only
  (the GUI imports it).
- **Missing is an error, never "none"** (round 40, the owner: two results of Nov 23 were void because a run drew
  nothing from an input that was not there; `docs/data-layout.md` "Silent defaults found"). Every input a run
  declares is checked before the job waits its turn, and a refusal names where it looked (exit 2):
  - `triforce.inputs` (`triforce train`, `triforce evaluate`, the lab's `parse_families`): every `start_states` glob
    matches a state file (`check_start_states`; a glob that matched nothing was dropped); a task with
    `harvested_fraction > 0` finds harvested states of its namespaces (`check_harvested`; the lab's trainings drew
    none silently); with the curriculum on, a track for every seed state except those the task declares in
    `curriculum.untracked` (globs of state names; `check_curriculum`: a seed state without a track trained without
    one, seen only in `run.json`). A training draws only the tracks of the task's seed states that `untracked` does
    not declare (2.0.3.0, the owner, Dec 4: "tracks that are no seed of the task are filtered out"; the train pool's
    `Curriculum::of_seeds`, `inputs.seed_tracks` for the checks): another route's or a retired door's track in the
    family's folder is left out. The refusal prints the declaration to add.
  - The native start-state pool (`crates/env/src/start_states.rs`): a pool that draws harvested states and finds
    none is refused when it is built, and a harvested file removed under a running pool is an error (F159 had the
    resets fall back to the seed states).
  - `train --load` / a task's `warm_start` (`train.resolve_warm_start`): a checkpoint file, a run dir holding one,
    or a family with a promoted run; anything else is named (a mistyped run dir was read as a family name). A
    continuation of a run whose `run.json` does not record its curriculum's trajectories needs
    `--curriculum-unrecorded resume|fresh` (such runs counted as the same trajectories).
  - Chains (`runner.check_team`, `check_configs`, `Policies._check_heads`): a policy key the runs reach with no
    network refuses the chain (until then only the runs that got there ended `error`); a `--specialist-config` of a
    family no step of the run plays is refused; a `--checkpoint KEY=PATH` without a hit head that replaces a team
    network with one needs `--headless KEY` (`select-checkpoint --headless`), and a `--headless` that declares
    nothing is refused. `eval-chain --harvest` takes a DIR (a bare `--harvest` wrote into the shared harvested
    states every training draws).
  - The built module (`triforce.build`): `triforce job build` (and `test --build`, `setup`) stamps
    `triforce/_native.build.json` with the fingerprint of the sources it built (the index entries, working-tree
    changes and untracked files of `crates/`, `Cargo.toml`, `Cargo.lock`, `pyproject.toml`) and the module's
    SHA-1; `jobs.announce` refuses a queued tool when the module has no stamp or the sources changed since (a
    module rebuilt from the same sources, `uv run` after a landing, is fine). About 25 ms a start. The same verbs
    then build the video's module `trivideo._video` in `video/py` (`build.VIDEO`: zelda-map's room pictures and
    `video/`'s tools; Dec 4, main's venv never had it and the map drew no rooms) and stamp it
    (`video/py/trivideo/_video.build.json`, its sources `crates/`, `video/crates/`, `Cargo.toml`, `Cargo.lock`,
    `video/py/pyproject.toml`); no play or training loads it, so a stale one is said, not refused: on stderr when
    `trivideo` is imported and as the note `video-stale` at every job start.
  - The test suites play the store's current team, never a checkout's `models/` (`job.test_steps` names it in
    `$TRIFORCE_TEAM`, `tests/conftest.py` gives the tests a read-only view of it; a worktree's partial `models/` gave
    the tests a partial team, and until round 40's reconciliation the suites read the main checkout's folder).
  Left as declared rules, not refusals: a run dir without an `act` file plays `DEFAULT_ACT` and one whose `act` was
  set for other weights plays it with a warning (F064; the act played is in every chain's provenance); a family
  without `promoted.<route>` plays its `promoted` there (the team rule of phase X; the key that played is in the
  provenance).
- **The manifest** (`triforce.manifest`, round 40, the lead's design): one resolved description of what a run
  consumed, built before it starts and written under `manifest` into a training's `run.json`, a chain's
  `<output>.meta.json` and an evaluation's `<output>.meta.json`: `code` (commit, `describe`, the tracked files that
  differ from HEAD, branch, version, the module's stamp and any `build.problem`), `libraries` (numpy, torch and the
  CUDA libraries the process runs on, by version; since schema 3, Dec 26), `math` (whether the card may round to TF32,
  `model.math_switches`; since schema 4, Dec 26), `rom` (SHA-1), `task` (family, yaml
  label and SHA-256, the effective config after defaults; a chain: its route and every network's config SHA-256),
  `data` (per data set where it came from, how many files and a content hash: the seed states per `start_states`
  glob, the harvested states with the fraction drawn, the curriculum's files with `untracked`, demonstration files;
  a chain's start state and game data), `networks` (per policy key: family, run, iterations, checkpoint SHA-1,
  architecture, hit head, act mode, file), `models` (`legacy`: the models dir, until the store), `arguments` (paths
  labelled), `seeds`, `job`. No absolute path of a checkout: `label` writes a path relative to the checkout of this
  repository it lies in (main or a worktree, so arms in two worktrees compare), else `~/...`. Hashing is by content
  (zol@d3first's 3,396 harvested states 0.17 s, wizzrobe's 17,410 curriculum files 2.1 s, warm cache). A lab run
  (`python -m triforce.lab.train`, kind `lab-train`, `lab.recipe.build`) records `task` as its group, route and
  every task, `data` per task, `networks.student` (architecture, settings, the keys it reads), `networks.teachers`, and
  a `training` part (PPO, auxiliary, look-ahead, teacher and sampling settings); a curriculum folder of links (the
  lab's `--state-route` view) is hashed through its links.
- **Diffs and arms** (`triforce manifest diff A B [--json]`, `show X`): A and B are run dirs, store runs `NAME/RUN`,
  `run.json` files, chain outputs or their `.meta.json`, or statistics files; every difference one line, grouped
  (code, libraries, math, task, data, networks, training, arguments, then the run's own fields). A record from before manifests
  is read for what it holds (`legacy_train`: the args, the harvested count, the curriculum's tracks, the warm start;
  `legacy_chain`: the provenance's networks and route) and lists what it cannot say (`unknown`). `train
  --same-recipe-as RUN [--except KEY,...]` (and the lab's, and the lab's `--resume` against its own record) refuses
  (exit 2) a training whose manifest differs from RUN's but for the run's own fields (seed, run id, a lab run's set
  name, `--resume`, outputs, logs, its module's build time) and the excepted keys (a key names every path whose dotted
  parts it matches: `sil_coeff`, `harvested`, `reward.firing_lines`), printing every difference; what the reference
  never recorded is printed as unknown and does not refuse. `eval-chain --same-team-as OUTPUT [--except FAMILY,...]`
  does the same for a chain's team (every network and task config; a family names its route keys too).
- **Red flags** (`jobs.flag(code, text, level='red'|'note')`): appended to the job's row (`flags`, a JSON list of
  `{'level', 'code', 'text'}`) and printed; `triforce job list` and `history` print them under the job, the training
  GUI draws a badge (red: the bad colour; a note: the in-between purple) with the sentence under it on the job's
  card, its detail pane and the web view. Every job start adds its checkout's (`job.checkout_flags`): the main
  checkout's tracked files differing from HEAD beyond `uv.lock` (red `main-edited`, the files named), and for a
  checkout running this code a worktree behind main (note `behind-main`), a legacy worktree's missing data link (red
  `data-missing`), a venv whose numpy, torch or CUDA libraries are not its `uv.lock`'s (note `libraries`,
  `triforce/libraries.py`), a module that is not the build of its sources (red `module-stale`, note `video-stale` for
  the video's module; not for builds and suites).
  `triforce job doctor [PATH]` prints the same checks for any checkout (exit 1 on a red flag), and every library of its
  venv that is not the lock's.
- `train --stop-success R [--stop-patience 5]` (`EarlyStop`) proposes a stop once the start-state-balanced
  success rate (`balanced_success_rate`: the mean over the seed start states of each state's exact success over
  its most recent whole per-start cohorts that together cover at least 20 room-entry episodes) is ≥ R for that
  many consecutive iterations. Guards: no proposal before `ceil(max_steps / steps per env) + patience`
  iterations; an iteration that finished no room-entry episode, or whose `in_flight/over_half_budget` exceeds
  1 − R, resets the streak. A proposal stops training only if a confirmation evaluation of the current weights
  (`CONFIRM_EPISODES` = 50 episodes per seed start state on an `EvalTask` pool, seed = pool seed + iteration,
  `--parallel` envs, acting by `--confirm-act MODE`, default `sample`; `scripts/train_round.py --eval-act MODE`
  passes its mode) also reaches R; otherwise the streak restarts. The rollouts always sample from the unmodified
  policy (PPO needs it). The evaluation ends as soon as its failures rule R out (same decision; the event says
  `aborted`, with `failures` and `rate_upper_bound`). Every check is an `early_stop_check` event with its rate and
  `act`. Harvested start states never move the rate (they are logged as
  `harvested/*`). The raw `success_rate` is biased toward the states the start-state pool oversamples
  (failures), so it is not used for stopping.
- `python -m triforce.explore --specialist NAME` (Go-Explore phase A; `crates/env/src/explore.rs`, CLI `explore.py`): per seed start state, an
  archive of cells (level, room, in_cave, tile // 2, whole hearts, living enemies, their total health, keys,
  boomerang, the room's push block still unpushed) with the env's exact checkpoints (`SpecialistEnv::save`/`load`:
  a cell continues the episode its path played, as the replay from the start does: the cheat ledger's grants, the
  route step, the critic's and the end conditions' counts; round 32: restarting an episode at a cell made a granted
  bomb Link's own, and d3first's 3:0x5b W -> E, entered with no bombs, got tracks the replay refused); random legal
  actions from cells chosen by progress/closeness/novelty; the best success is replayed
  and written as `trajectories/<specialist>/<state>/NNNN.state` + `trajectory.json`. `SpecialistEnv::restore(snapshot)`
  starts an episode from an exact snapshot.
- Backward curriculum (`crates/env/src/curriculum.rs`): on when the specialist's config has `curriculum: {enabled: on}`
  (trajectories default to `trajectories/<specialist>`; `train --curriculum DIR` overrides, `--no-curriculum`
  disables). Half of the resets start
  on a trajectory near its end; each trajectory's start point moves `ceil(len/10)` steps earlier when, in a block of
  10 episodes started in the current stage, at least 6 succeeded (the counters restart after every block), until
  it reaches the room entry; a start is uniform in [point, point + stride). Progress is kept in memory, shared by all
  envs of the pool, and rewritten atomically to `<run dir>/curriculum.json` on every change. It starts fresh with
  each training, except a `--load` continuation on the same trajectories, which resumes the loaded run's progress
  (tracks that changed length or are new start over). A training's curriculum holds only its task's seed states'
  tracks (`Curriculum::of_seeds`, above). Curriculum episodes are reported as `curriculum/*` and excluded
  from the room-entry metrics.
  Saved curriculum frames are already controllable: resets use `Session::load` with `controllable: true`
  without idle input or a second cave-entry cooldown. RNG/HP randomization still applies. Ordinary entry-state
  resets keep transition/fresh-room handling unchanged.
- Chain-matched health (`chain_hp.py`): `python -m triforce.chain_hp <chain jsonl ...>` writes
  `triforce/chain_hp.json`, the hearts Link entered each room with in chain runs (a run's start room isn't counted).
  The profile shipped is round 29's (the second Dungeon 9 team's `post-d8` and `d9` chains: the leg's and level 9's
  rooms; wizzrobe, patra, ganon and like-like draw from it at `chain_hp: 0.5`). A specialist with
  `ram_randomization: {chain_hp: p}` draws its reset hp from its start room's list in a share `p` of room-entry
  resets (not curriculum starts); the rest keep the `hp` / `full_hp` draw. A config with `chain_hp` and no room
  with at least 5 arrivals is refused.
  With `--model NAME` (2.0.3.0) the table is fitted from the named model's whole games from power on only and has
  format 2 (`env::config::ArrivalTable`): `{"format": 2, "provenance": {"model", "route", "chains", "identity",
  ...}, "doors": {"7_1cw": {"hearts": [...], "bombs": [...]}}}`, keyed by door (a start state's name without its
  chain: the room, the side and the route visit), one hearts and one bombs entry an arrival. A seed reset then
  draws at its own door (`GameData::arrivals`), `chain_hp: p` the hearts and `chain_bombs: p` the bombs of one
  arrival (one share draw for both, `start_states::ram_randomization_values`; without `chain_bombs` the random
  stream is the old one call for call); `chain_bombs` on a table of the old format is refused. A task whose
  `arrivals_from` names a model (every `d3first` task, `_generation.yaml`) draws only from a table keyed by door
  fitted from it: none (the old format) draws nothing, another model's or one that does not say refuses the task
  (`GameData::arrivals`, `GameData::check_chain_hp`).
- **A route no network was trained for** (Dec 25): `python -m triforce.relay` plays it in legs, one a dungeon, each
  leg's games going on from the games that finished the leg before (the module's doc has the rules). What a game hands
  on is `env::kept`: the machine with its watch as a state file, and beside it, as JSON, all the chain knows that the
  rest of the run depends on (the route's memory, the cheat ledger, the run's totals and rooms, the clips switch, the
  last action). A new field of `GameCompletion` or `CheatLedger` doesn't compile until `memory()` says whether it is
  one of these. `ChainEnv::set_keep` writes a run at its stop step, `RunStart::Relay` takes it up; with the luck left
  alone the cut game is the unbroken one (`crates/env/tests/kept.rs`: a whole game cut at every step it reached;
  `relay prove`: the real network). `python -m triforce.chain_hp --relay DIR` fits the route's table from the games
  whose parents go back to console power on, and declares every other door `unfitted`; `relay harvest` gives the same
  arrivals as start states.
- The hp a reset draws is written in the game's own bytes (`start_states::hearts_encoding`, `_native.hearts_encoding`;
  zelda-asm/docs/mechanics.md "Heart bytes"): n half hearts are (n - 1) / 2 full hearts in `HeartValues`' low nibble
  besides the partial heart, `$FF` for a whole number of hearts and `$7F` for a half, full health every container
  with `$FF` (`tests/test_hearts.py` plays it). Until Nov 24 a whole number H below full was written (H, `$00`):
  the HUD and `GameView::health` read H hearts, but a hit of exactly H left Link alive at none
  (`asm:Link_BeHarmed`), a state play never makes (only death writes `$00`); about one reset in five of a family
  with `hp: [0.15, max], full_hp: 0.5` drew one (zol@d3first 2,197 and darknut@d3first 1,522 of 10,000).
- Bombs and the kill streak at reset (the owner, Nov 11; every family): `ram_randomization: {bombs: [0, 8], bombs_share:
  0.5, help_count: [0, 9]}` draws Link's bomb count in half the resets (the other half keep the start state's own
  count, what the route carries there: none in Dungeon 2, round 19 §4) and a damage-free kill streak (`$50` =
  `$627` = n, `$51` = 0), so bomb use and the 10th kill's forced bomb drop come up in every family's training.
  Curriculum starts get them too (like hp); harvested starts don't (they keep what the upstream specialist handed
  over).
- A room's own bombs (round 39; darknut@d3first at 3:0x5b): `ram_randomization: {room_bombs: {'(3, 0x5b)': [8, 8]},
  room_bombs_share: 0.5}` draws the bombs of a reset into a listed room from that room's range in a share of those
  resets (absent: all), in place of the `bombs` draw (`start_states::apply_room_values`); a reset into any other room
  draws nothing more. Like `bombs`, every reset that randomizes RAM gets it (training, evaluation, curriculum
  starts), harvested starts don't. Round 40: a room key may name the side its starts enter by, `'(3, 0x5b, S)'`
  (`config::parse_room_key`; the start state's route entry, a curriculum start's track seed's), read by `room_kills`,
  `room_bombs` and two sets: `room_bomb_counts: {'(3, 0x59, N)': [4, 8]}` holds one of the listed bomb counts, each
  as likely, in place of the `bombs` and `room_bombs` draws; `room_kill_cycle: {'(3, 0x5b, S)': [0, 1]}` holds the
  game's drop cycle (`$52A`, asm:Drop_SetUpItem) at one of the listed values (darknut@d3first's fresh-generation
  starts: 0x5b's first pass at 0, one Darknut's death drops bombs, or 1, it drops none).
- A room's low-heart starts (2.0.3.0; boss-aquamentus@d3first at 7x2a, after its teacher hid at Boss71's probe):
  `ram_randomization: {room_low_hearts: {'(7, 0x2a)': {share: 0.2, hearts: [0.5, 1.0], bombs: 0}}}` puts a `share`
  of the seed resets into a listed room (by side, if the key names one) at `hearts` hearts (half-heart steps, each
  as likely) with exactly `bombs` bombs, together, over every other hearts and bombs draw
  (`start_states::apply_low_hearts`, after `apply_room_values`). Seed starts and a track's first point only:
  harvested starts keep the hearts their run handed over. A reset into any other room draws nothing more. The
  probes (`lab.health`) clear it.
- The drop state as real play brings it (round 43, the fresh generation's `_generation.yaml`; the owner, Nov 25):
  `ram_randomization: {drop_state: real}` replaces the `help_count` streak at a seed reset with a triple (`$627`,
  `$50`, `$51`) real play held at a door of the same kind (dungeon, overworld), from `triforce/drop_state.json`
  (`scripts/experiments/r43_drop_state.py build` over Seeds43's power-on scans: every triple with its count), the
  kill count two thirds by real play's distribution and a third uniform over 0-15
  (`start_states::drop_state_values`, `DROP_STATE_REAL_SHARE`), and draws the drop cycle `$52A` 0-9; after every
  other draw. An entry listed in `room_kill_cycle` (3:0x5b from S) keeps its cycle and its `help_count` streak, draw
  for draw. Without the table a task that names it is refused at its first reset.
- A curriculum start past its track's first point (round 43) keeps its own mid-room state: of the reset's draws only
  the hearts are written (`start_states::track_point_values`): no bag, kill counters, drop cycle, room value
  (`room_kill_cycle`, `room_bomb_counts`, `room_bombs`) or drop state. A track's first point draws as a seed start.
- A forced bomb drop (round 25; boss-manhandla): `ram_randomization: {drop_bombs: P}` arms the game's help drop as
  bombs (`HelpDropCount` $0A, `IsHelpDropBomb` 1, asm:Drop_SetUpItem) in a share P of resets, at the reset and again
  after every step while a monster is in the room (harm to Link clears both), so the room's next drop (Manhandla's
  last hand) is 4 bombs, unless it is the 16th damage-free kill (a fairy). Only a training env draws it
  (`EnvOptions::forced_drops`, set by the training pool; Python `Env(..., forced_drops=True)`, `Env.drop_bombs`).
  Under `drop_state: real` (round 43) each arming writes a real armed triple (`$627`, `$50` = $0A, `$51`) copied from
  `triforce/drop_state.json` (`start_states::armed_drop_values`) instead of the two bytes alone.
- A planted clock (2.0.3.0, the owner, Dec 4: "SOME of our training needs to be explicitly with clocks [...] SMALL
  percentage", "ONLY for rooms we have to clear enemies"): `ram_randomization: {planted_clock: {share: P, rooms:
  [...]}}` (`config::PlantedClock`; dungeon rooms without a side). A training reset into a listed room draws, with
  probability P, a wait of 1-40 decisions (`specialist_env::CLOCK_PLANT_WINDOW`) and a placing draw; after that many
  real decisions (never a simulated one), with Link still in the room and a monster left there, a fresh dropped
  clock goes down (ObjType `$60`, item `$21`, metastate 0, lifetime `$FF`: asm:Drop_SetUpItem@Commit) in a free
  object slot on a grid point Link reaches from where he stands, off the wall lines and two squares or more from him
  (`start_states::clock_spot`, `clock_writes`); tried again each decision while no slot or spot is free, given up
  once he leaves or the room is clear. Only a training env draws it (`EnvOptions::forced_drops`, as `drop_bombs`;
  `SpecialistEnv::clock_plant`, `clock_planted`); a room not listed draws nothing. The d3first generation plants in
  7.5% of the resets into its 22 fight rooms with a clock-dropping monster and 7:0x0d
  (`specialists/d3first/_generation.yaml`; `~/zelda/2.0.3.0-clocks.md` §5).
- Staged starts (round 24; darknut): `ram_randomization: {room_kills: {'(5, 0x05)': [1, 5]}, room_kills_share: 0.5}`
  banks k kills in `LevelKillCounts` before a pre-entry start's dungeon room is entered (`LoadOptions::banked_kills`,
  asm:RoomHistory_ModifyObjCountUW), so the game makes k fewer monsters and clearing the rest clears the room. Only a
  training env draws it (`EnvOptions::staged_kills`, set by the training pool; Python `Env(..., staged_kills=True)`,
  `Env.banked_kills`); evaluation, chains, exploration, state builds and play never stage. The explorer stages by
  request: `python -m triforce.explore --room-kills 5:0x05=K` writes the track `<state>~k<K>`; `--clips off` explores
  with the run-time switch off (`<state>~plain`, 5:0x64's plain way); `--line bomb-recorder-bomb` (2.0.3.0, the
  owner's Digdogger line, `explore::LineSpec`) counts a success only on a path that plays the recorder while a bomb
  of Link's waits on its fuse by the big Digdogger (`zelda::actions::bomb_waits_by_big_digdogger`) and lays a second
  bomb after it, dropping a recorder without one at once (failure `line`; docs/routes/d7.md 7:0x1c). Staged starts
  are off for the `d3first` generation's tasks
  since 2.0.3.0 (the owner, Dec 3): `_generation.yaml` clears the families' entries (`room_kills: null`) and sets
  `room_kills_need_evidence`, under which the loader refuses an entry without a `room_kills_evidence` entry of its
  key citing the run (`NAME/RUN`) or job (`#1234`) that shows a from-scratch teacher failing the room without it;
  the families' own files stage as before.
- `evaluate.evaluate_specialist(specialist, checkpoint, episodes_per_state=100, parallel=1, seed=0,
  act=None, on_episode=None, *, threads=None, states_dir=None, events=None, replays=None, streams=(),
  state='embed', keyframe_frames=600)` plays every seed start state N
  times in one `EnvPool(EvalTask(...))` (episode i seeded `seed + i`; records sorted by seed; `act` None
  follows the run's act mode; `replays`: a folder every episode is recorded into, `--replays DIR`) and
  returns success rate, outcomes/endings and per-room/per-state breakdowns, plus the decision statistics (round
  23, `triforce/variety.py`): `risk` (moves under 1%/5% under the policy per episode, the share followed by a hit
  or death within 4 decisions, the acting entropy per decision), `by_room`/`by_state` `risk` and `variety`
  (distinct action sequences, first diverging decision, frames spread from the same start) and per visited room
  the per-visit decision means and `variety`; `python -m triforce.evaluate
  --specialist NAME [--act model|MODE]` (or `triforce evaluate`) writes `eval.json` next to the checkpoint
  only for a canonical run (the model's act mode, 100 episodes per state, seed 0, the checkpoint's specialist);
  otherwise `eval[-<specialist>][-<act>][-e<N>][-s<seed>][-clips<mode>].json` with each part only where it differs
  (`evaluate.default_output`). Writes are atomic. Results carry `act`, `checkpoint_sha1`, `model_hash`, `config`,
  `code` and `data`, and per-episode records carry `start_max_health` (`mean_start_health_fraction` divides by it).
  `evaluate.read_evaluation(run_dir, mode=None)` is the reader: `eval.json` if it was measured in that mode for the
  current weights, else `eval-<mode>.json`, else LookupError.
  **Clips** (round 22, `triforce.clips`): `--clips on|off|both` (default `both` for a family with clips enabled,
  `on` for the others; `evaluate_specialist(clips=...)`, `eval-batch --families ... --clips`) plays each start
  state in the switch states the mode names and the state allows (`clips.episode_jobs`: a state the route enters on
  one way only, e.g. vire's `4_30e` and `4_20s`, plays only with clips off; the switch-on half of `both` is exactly
  the `on` evaluation). The default mode is the canonical `eval.json`; another is `eval[-…]-clips<mode>.json`. The
  top-level figures and
  every group are over both switch states together, the headline a model weak without clips can't hide behind;
  `by_clips` (`{on: ..., off: ...}`) holds the whole summary per switch state (`by_room`, `by_state`,
  `visited_rooms` and `risk` included), `clips` the mode, and every record `clips_allowed` and `clips_fixed`
  beside its visits' `decisions`. `clips` is part of what makes two evaluations the same measurement
  (`eval_batch`). The `eval` event carries `act`, `risk` (per episode), `clips` and a compact `by_clips`
  (`episodes`, `success_rate`, `health_change`, `by_room`, `by_state` per switch state): the training GUI's Eval
  tab titles the figures with the act mode ("Evaluation · act escape:16"), shows a "Clips switch" section (each
  state's success and heart change, the evaluated mode), each start room's success per state under the combined
  figures, and a "Decisions" section (moves under 1%/5% per episode, the share followed by a hit or a death
  beside every move's, the acting entropy).
- `scripts/train_round.py --round ID` trains every trainable specialist (route order) and evaluates each
  (`evaluate.default_output`; `--eval-act MODE`: in that act mode, and the training's early-stop confirmation
  acts by it too, `train --confirm-act`; default `model`, the run's own, with a sampling confirmation), then runs
  `eval-chain`; summaries go to `models/<round>-summary.json`,
  `models/<round>-chain.jsonl` (written run by run, with its `.meta.json`) and `models/<round>-chain-summary.json`.
  Nothing is promoted unless `--promote` is given: then a run that finished (exit 0, status completed/early_stop)
  and evaluated successfully is promoted, and the summary's `previous_promoted` keeps the replaced run ids and act
  modes. Without `--promote` the chain uses the round's checkpoints for the trained specialists (only finished
  trainings) and the promoted models elsewhere. Exit 0 completed, 1 failed (any specialist not ok, or a chain
  error), 2 unknown or untrainable `--specialists` (before anything runs). One SIGTERM stops training and every
  evaluation and ends open runs `interrupted`. `--train-args` expands only `{name}`; `--models-dir` defaults to
  `$TRIFORCE_MODELS_DIR` or `<repo>/models`. `--skip-existing` skips finished runs only; an unfinished run dir is renamed `<run>.partial-N`
  (`partial_set_aside` event) and the specialist trains fresh.
- `triforce eval-batch NAME [--chains TAG] [--families all|a,b] [--chain '[ENTRY:] ARGS' ...] [--evaluate
  '[ENTRY:] ARGS' ...] [--parallel CORES] [--eval-parallel 4] [--jobs 1] [--redo]`
  (`eval_batch.py`):
  evaluations as one named batch (log layout above), each its own process (`eval-chain` / `evaluate` with
  `--events <batch>/<entry>.jsonl`), one at a time; `--jobs N` runs family evaluations side by side within
  `--parallel` envs, chains and the report alone. `--chain` takes everything `eval-chain` does but `--append`
  (its output is written as `<output>.tmp` and moved into place when it succeeded; a segment start without
  `--stop-at` also counts arrivals at the next segment's start room); `--evaluate` everything `evaluate` does.
  `--chains TAG` is `r56_chains.sh`: the fourteen segments into `target/r56-chains/<TAG>-<segment>.jsonl` (+ `.log`),
  then the report entry (`scripts/yardstick.py report`, `triforce room-stats TAG`); `--families` the evaluation of
  each family's promoted (or `--run-id`) run in each of `--acts` (`model` or act mode spellings; `--clips` for
  every one; `--output-dir DIR` writes `DIR/<family>-<act>[-clips<mode>].json` instead of into the run dir). A
  failed entry is marked and the batch goes on
  (exit 1); SIGTERM / Ctrl-C stops the running ones and marks the rest `interrupted` (exit 130); exit 2 when the
  batch can't run (a bad entry, nothing to run). A rerun skips what is done: a chain whose output exists, an
  evaluation whose result file is the same measurement (`eval_batch.same_measurement`: specialist, act mode,
  episodes per state, seed, checkpoint sha1, code and data versions); `--redo` measures those again.
- `triforce select-checkpoint FAMILY RUN (--segment NAME | --from STATE [--stop-at X] [--target L:0xRR]) [--runs
  1000] [--clips on|off] [--confirm 1000] [--confirm-top K] [--only LABELS] [--apply]` (`select_checkpoint.py`,
  round 25): a run's numbered checkpoints (`it<N>`), its `ckpt.pt` (`last`) and the family's promoted run
  (`promoted`, the reference; the run promoted when the selection starts, played by `--checkpoint` like the others
  so a promotion while the batch waits or plays changes nothing in it, and not needed for the ranking: round 26's
  Dungeon 6 selections failed on a mid-batch promotion) each play the same chain seeds in place of the family's
  promoted model, the rest of
  the team as promoted, as one `eval-batch` job (`run_batch`; entries `screen-<label>`, then `confirm-top<k>`,
  `confirm-last`, `confirm-promoted`, whose candidate is picked from the screen when they start). The screen ranks
  the run's checkpoints by arrivals (a segment's: the next segment's start room, `eval_batch.TARGETS`; the last
  segment's: the route's end), then hearts on arrival, with standard errors and paired differences (same seeds)
  against `last` and `promoted`; the winner, the next K-1 best other than `last`, `last` and `promoted` are played
  again on fresh seeds (`--confirm` runs after the screen's), and that is the number to report (the best of N noisy
  measurements is biased up). `chosen` is the winner if its confirmed paired arrival difference against `last` is
  above zero, else `last`. `<run>/selection.json` holds every candidate's training metrics of its iteration, both
  scores and the differences; chains go to `target/select/<family>-<run>-<segment>[...]-clips<on|off>/` and are
  reused by a rerun when played by the same weights (sha1), act mode, start, clips switch and seeds.
  `--apply` makes `chosen` the run's `ckpt.pt`: the old file and its `eval*.json` move into its own numbered dir,
  the chosen bytes are copied in as a new file (never through a hard link), `version` and `act` (the run's mode)
  follow; the run then needs a new canonical evaluation.

## Runner and CLI (`crates/env/src/chain.rs`, `runner.py`, `run.py`, `cli.py`)

- The route (`triforce/routes.yaml`, `zelda::game_map`; Python `triforce._native.route_steps()`,
  `_native.DEFAULT_ROUTE`): `d2first`, the route everything plays (Dungeon 2 first, the 0x2c heart, the white
  sword, Dungeon 1 with the bow detour, Dungeon 3 with the raft, then by raft to Dungeon 4, the ladder and Gleeok;
  `docs/routes/d2first.md`, `docs/routes/d3.md`, `docs/routes/d4.md`). A route is a list of steps or
  `{extends: <route above>, steps: [...]}` (a scouted continuation; none today).
  `GameCompletion(route, step)` follows it step by step: the step entering Link's room from the side he came in
  with the route's progress there (triforce pieces, sword, bow, raft, ladder) makes its edge exit the correct one (plus
  alternates replacing its next room); off the route and on
  cave, stairs and triforce steps the key-aware shortest path to the target decides (the route's triforce steps in
  route order; ties, or no shortest way through a route exit, go toward the route exits of the steps there that
  Link plays with his progress, so without the sword the way leads back to the sword cave, not along the route),
  and `waypoint:` steps are targets while they apply (`heart`: a cave's
  heart container, game.yaml `treasure_tile`; leaving its room other than into the cave before the heart, or taking
  the other ware, is `missed`: no exit is correct any more; `bow`, `raft`, `ladder`: a cellar's item). A step's `retreat` exit
  (0x0a S before the white sword) is no wrong exit: a one-room episode ends `retreat` (outcome from the specialist's
  `endings:`, default `neutral`: no terminal reward or penalty), a chain records the room as `retreat` and goes on.
  A step's `treasure:` (`game_map::TreasureRule`: absent = take, `skip`, `clear`, `{if_bombs_below: N}` read live)
  says whether the room's treasure is fought for and picked up on that visit (D3's 0x69 and 0x5b); `clear` fights
  until the room is empty even without a treasure (no correct exit until then) and takes the drops (D2's 0x5e). A
  step leaving through an intact game.yaml bomb wall targets `objectives::bomb_spot` (facing the wall 16 px short of its
  hotspot (`asm:Bomb_WallHotspotsX`, `asm:Bomb_WallHotspotsY`), so the bomb lands on it); the map objective's
  cache key holds the intact walls, so the doorway is the target once it opens.
  game.yaml `raft_exits` (the docks of 0x55 and 0x3f, the piers of 0x45 and 0x2f) are exits too (`RoomExit::raft`):
  a step leaving through one targets its `dock:` tile (`asm:Dock_Update` sails from there), and path searches use a
  raft crossing only while Link holds the raft.
  An overworld cave hidden behind a rock wall (game.yaml `bomb_secret`) is entered through that wall's tiles.
  Training episodes take their step from the start state's name (its entry and visit, "Entry states" below) and
  Link's progress (`zelda::objectives::start_route`, `env::start_states::StateName`).
- **Underworld item cellars** (mode 9; Dungeon 1's bow cellar 0x7f under 0x22, Dungeon 3's raft cellar 0x0f under
  0x69) are sub-rooms like caves:
  `GameView::full_location` sets `in_cave` in a cave (mode $B) or a cellar (`in_cellar`, mode 9), whose
  `MapLocation` keeps the cellar's own room id (game.yaml/routes.yaml `in_cave: true`, state files
  `1_7fcave_N`). Entering one is route entry `S`, leaving it `cave`; `direction_to` from a cellar is N (up its
  ladder) and into any sub-room None. The executor treats mode 9 before IsUpdatingMode turns on (the cellar laid out
  over the old room's tiles, Link walking down the ladder) as uncontrollable, so no state is observed mid-entry. A
  cellar is side view, but its walkways ($24) and ladders ($6F) are ordinary walkable tiles, so the grid, wavefront
  and action mask need nothing new; `can_link_move` skips the underworld doorway/bound rules there (the game does).
  With the ladder (`GameView::ladder`), an underworld room's `Room` also marks the water ($F4) the ladder crosses:
  a run exactly one square (2 tiles) long between walkable tiles is passable along its axis only
  (`Room::ladder_axes`, asm:Ladder_CheckAndDraw), for the wavefront and `can_link_move` alike (Dungeon 4's 0x30).
  `Room` gives a cellar one exit, N: the walkable top-row tiles of its ladder. In a sub-room the objective is its
  treasure while the route wants it there (the sword, the heart, the bow, the raft), else that exit (a cellar's game.yaml
  `N` room). Underworld stairs ($70 top-left tiles, `Room::stairs_tiles`) are the targets into a cellar. A pending
  push block the objective needs moved (`GameCompletion::push_wanted`) replaces the targets by the tiles Link
  pushes it from: game.yaml `push_block: [dirs]` for stairs the block walls in (Dungeon 1's 0x22: N or S only) or
  reveals (Dungeon 4's Breakfast Room: any way; the map objective's cache key holds whether the room has stairs),
  `push_block_opens: E` for a shutter on the step's exit side (Dungeon 4's 0x12: any way). A block moves only once
  the room's monsters are dead (`IsRoomAllDead` $34D; Bubbles don't count), so until then the objective is to fight.
  `reward-pushed-block` pays for a push in a listed direction. **The push block's side:** every spot is a target, so the
  nearest leads, whatever the walk after it. Under a task's `reward.push_trip` (2.1.0.0's Wizzrobes;
  `GameCompletion::set_push_trip`, a chain sets it per room) only the spot whose whole trip is shortest is: the walk to
  it, 16 frames of pressing, then the longer of the block's 32 frames of sliding and the walk to the stairs (tile (26,
  4) where the push reveals them) or the shutter with the block a square on (`GameView::room_after_push`). 9:0x10: E from
  inside its C shuts the corridor to the stairs, W from the corridor doesn't. 7:0x0d says the same as data
  (`push_block: [W]`).
- **Path costs** (round 25): game.yaml `path_costs: [{cols: [c0, c1], rows: [r0, r1], cost: N}]` on a room
  (`GameRoom::path_costs`, `Room::with_path_costs` in `GameView::room`) charges every step of the path search onto
  one of those Link tiles (inclusive rectangles, the wavefront's tile grid: X / 8, (Y - `$3D`) / 8, his feet on the
  row below) `1 + N` instead of 1, so the objective's way (PBRS, the `target` observation, linger) goes round them
  when that is cheaper; every tile keeps a distance (a Link standing in the band is led out of it), and walkability,
  the action mask and the executor don't change. Dungeon 5's 0x37 charges columns 15-16 (X `$78`-`$87`) in rows
  6-15: its S-to-N way goes up X `$70` (one ladder crossing, the owner's column) instead of `$78` (two crossings,
  through the middle pocket where the way back's Darknuts spawn; `docs/routes/d5.md`).
- **Room names**: game.yaml `name:` (`GameRoom::name`, `_native.game_rooms()[...]['name']`) is what people call a
  room (4:0x32 is the Breakfast Room); the viewer's strip shows it. `dark: true` (attr E bit 7) is recorded and
  read by nothing.
- **Overworld mazes** (`zelda::game_map::MAZES`, `asm:Maze_CheckStep`; `docs/routes/overworld.md`): 0x1b (N, N, N, N to
  0x0b; W leaves) and 0x61 (N, W, S, W to 0x60; E leaves). They live in code; game.yaml's `maze:` blocks must match
  them (load error otherwise) and list the looping edges as exits back into the room. A maze room gets a synthetic
  exit `maze` to its destination costing the sequence's length in the Dijkstra; `GameMap::exit_direction` turns
  "toward the destination" into the sequence's next direction for `MazeStep` ($52F), used by the objective's exit
  targets (no route cache in a maze room) and the observation's objective direction.
- **Routes through a maze** (round 24): a routes.yaml step leaves a maze room by `exit: maze` (its sequence, into the
  destination: `d2first`'s 0x1b entered from E on the mountain stretch's plain way, then 0x0b entered from S) or by its free edge; a step leaving through a
  looping edge, or `exit: maze` on a room that is no maze, is a load error. A **maze loop** (`zelda::MazeLoop`,
  `Change::maze_loop`: Link stays in the maze room and either `MazeStep` rose or the step ended on a room
  transition; its edge is Link's facing, the direction the game tests) is a room transition though the room id
  doesn't change (`Change::entered_room`). It is correct (`MazeLoop::correct`) when it advanced the sequence and the
  objective leads toward the maze's destination; any other loop (an edge that reset `MazeStep`, or any loop when the
  objective leaves by the free edge, as `d2first`'s 0x1b W) is a wrong exit of the room. Endings: a correct loop goes
  on, a wrong one ends a training episode `exit-wrong`; the no-progress and no-damage counters restart. Rewards: a
  correct loop pays `reward-new-location` once per maze step (`reward-revisit-location` again), a wrong one
  `penalty-wrong-location`; no PBRS or stall penalty on the loop step (Link lands at the far edge). Linger: a correct
  loop is progress, a wrong one only a new baseline. Observation: `room_changed`, `entered_from` the edge Link
  stands at, fresh velocities, and `room_state` `maze_step` (`MazeStep` / 4 in a maze room, else 0; schema 5). Visits and chain records go on through a loop; `RoomRecord.maze_loops` /
  `maze_wrong_loops` count them and each wrong loop is one of the run's wrong exits (`wrong-exit-limit`); the heart
  tracker counts the floor's hearts as left. Go-Explore's cell key holds the maze step (`env::explore::maze_step`)
  and a loop that advances it is progress, so `explore`, `entry_states build --route R` and `path --route R`
  (whose explored objective now follows R) cross the maze. Tests: `crates/env/tests/maze.rs`.
- **Terminal steps**: `exit: terminal` (a scouting route's last room, run with `--stop-at`) is only entered, so its
  room needs no family.
- **The leg's clips switch** (round 24): a switch off on a stretch's clip way past its `wrap_in` exit (0x55's river:
  in 0x55's W part, which Link can walk to the W exit from, and 0x54 .. 0x5f of `coast-heart`) waits for the
  rejoin 0x4f (`GameCompletion::past_wrap_in`): from W of the river no walk leads back to the plain way, and the
  map's room graph, which treats 0x55 as one room, would send Link E into 0x55's W part and back. On entering a
  room the step he plays there is picked before the hold is asked, so the switch is off from the rejoin's first
  frame. Turned off in 0x55 on the dock side (before the wrap) the plain way takes over at once; elsewhere it
  re-plans to the plain way from the nearest room (`crates/zelda/tests/d5_leg.rs` `the_switch_off_in_*`: the coast
  stretch turned off in each of its clip-way rooms). Cheated bombs (`zelda::cheats::bomb_need`): none in a
  `requires_bombs` room once what it is bombed for is open (0x2c's rock wall on the leg, 5:0x66 and 5:0x65 on the
  way back). `eval-chain --stop-at` refuses a room only the other way plays (exit 2; 0:0x59 with clips on).
- `Route.load(name, stop_at=None, start_from=None, states_dir=None, *, stop_step=None, power_on=None,
  checkpoint=None, clips=True, clips_off_from=None)` reads `triforce/routes.yaml` (`clips`: the run-time switch a
  run starts with; `clips_off_from`: a route step (int) or room where it turns off; "The run-time clips switch"
  above). A route starts at the `start` savestate, or at one of:
  `start_from` (a savestate); `power_on` (`{'name', 'delay'}`: console power on, the game booted by controller
  inputs alone, `zelda::power_on`; the delay, the idle frames on the file-select screen, any frame count, is the
  run's only randomness; when None it is the run seed in **frame rules of 4 frames** (`zelda::power_on::run_delay`,
  `_native.power_on_delay`: seed k waits 4k frames, so a golden race's first run, seed 0, waits none, the next 4,
  then 8; seeds 0..32766 wait up to 131,064 frames, one start per phase of the random numbers at the first cave,
  and from seed 32767 (`_native.POWER_ON_FRAME_RULES`) on the delays start again at 0, seed 32767 being seed 0's
  game (decisions 2026-11-28 "No cap on the power-on wait"); `eval-chain` refuses two such seeds in a chain whose
  models don't draw, and `play-zelda.py`'s live cell counts its seeds down so they play other frame rules than the
  simulations'). The frame rule: the
  first cave walk (the sword cave) moves Link only on frames with `FrameCounter AND 3 = 0`
  (asm:Mode10Stairs_Update_Full), so four consecutive delays reach the cave on the same frame with the same random
  numbers and a step of 4 always reaches it on another (zelda-asm/docs/mechanics.md "Random numbers", decisions
  2026-11-27); no memory is written and the load randomization is skipped; the idle is skipped through
  `triforce/states/power_on_v2/idle_<frames>.state`, one every 2000 frames up to 130000, when the files are there);
  `checkpoint` (`{'state': TFZSTATE
  bytes, 'step', 'granted'}`: the state another run ended
  in, restored as is on its route step with the cheat ledger's grants, no frame run and nothing redrawn; an
  entry of a recording's `Replay.states()` is one). It ends on taking its last step's triforce, or on the end of
  the game for a last step `exit: end` (d2first since 1.9.0.0); `stop_at` (`L:0xRR[:cave]`) ends it on entering
  that room instead, `stop_step` (`--stop-at step:N`) on entering route step N's room by the route's own exit from
  the room before it (a wrong exit that lands there with the step's progress doesn't count; reason `reached route
  step N (...)`).
  All are checked up front: `start_from` must exist, the three starts and the two stops are exclusive, and a
  stop must be after the start's route step. A missed `heart` waypoint ends
  the run as a failure (room outcome `missed`); so does a retreat beyond `MAX_RETREATS` (3) per run
  (`retreat-limit`; `RunResult.retreats` counts them). The 20th wrong exit into a tagged room ends the run `stuck`
  (`wrong-exit-limit: ...`; `RunResult.wrong_exits` counts them), and so does the 5th return in a row into the room
  before the last, back and forth between two rooms whatever the exits (`bounce-limit: ...`, `MAX_BOUNCES`;
  crossings through a `retreat` exit don't count).
- **Two more limits, off by default** (Dec 24; `ChainEnv::stop_on_cheat` and `max_room_steps`, `Runner(limits={...})`,
  `ChainPool`; off, a run is byte for byte what it was). `stop_on_cheat` ends a run on the action that spends its first
  cheated item, before any other ending of that action, a win included: `failure`, the last room's outcome `cheated`,
  the reason `cheated: 1 bombs in (level 7, room 0x1a), route step 169, frame 63660` (a grant given and taken back
  unused is no cheat, as in every record). `max_room_steps` ends it `stuck` (`room-limit: ...`) on that many actions in
  one room, every family alike (the family's own budget, 2,000 or more, is a floor the owner found too long). The
  provenance and a replay's META `chain` name the limits that were on. `eval-chain` does not take them.
- **A long run of games that stop at the first cheat** (the owner, Dec 24: 25,000 of them): `scripts/clean_games.py`
  (`start`, `status`, `finish`, `report`; its docstring says what each keeps). Every win is an uncheated one and is kept
  as a replay named by its time; every game leaves a slim record (a few KB: `slim`), of which `scripts/clean_report.py`
  makes the report. `stored` cuts games already played where the limits would have ended them and `prove` compares.
- `env::ChainEnv` plays one route run; `runner.Runner(models_dir=None, checkpoints=None, act=None,
  max_steps=50000, specialist_configs=None, networks=None, parallel=1, threads=None, states_dir=None,
  harvest=None)` lets a `ChainTask` pool play
  (`EnvPool.play` with each specialist's Rust network and its act mode, `Policies.acts`; drawn actions use
  Gumbel noise keyed to (run seed, decision), so a seed's run doesn't depend on `--parallel` or `--threads`;
  `act` forces one mode for all; every room record carries `decisions`, `zelda::decisions`):
  `run(route, seed) -> RunResult`, `run_many(route, seeds, on_result=None, record=None, replays=None)` (`record`:
  `replay.record_options(runner.record_meta(route), ...)`, `replays`: a `replay.ReplayDir`; every run recorded as
  `<seed>-<ending>.tfreplay`). On each
  room entry: `game.yaml` tag → specialist → promoted checkpoint. Untagged room or missing model →
  `result='error'` with the reason. Per-room outcomes:
  `exit-correct`, `exit-wrong`, `retreat`, `retreat-limit`, `missed`, `death`, `stuck` (the room budget:
  `max(specialist max_steps, 2000)` steps in one room, or its `no_progress_steps` quiet tail when set; the opt-in
  stall budget, 2 × `stall_steps`; the run cap `max_steps`, default 50,000; the wrong-exit or bounce limit), `milestone`.
  Taking a triforce (2:0x0d, 1:0x36) is `exit-correct`.
  Finalizing a room captures live ending health together with dropped-heart counts, including room/run budgets
  and measured cutoffs; death remains zero. `health_out` is never left at entry health on a timed-out visit.
- `python -m triforce.run [--route d2first] [--seed N] [--render [--fps F] | --video PATH] [--from STATE]
  [--stop-at L:0xRR] [--checkpoint S=PATH] [--act MODE]` prints one line per room and appends a JSON line to
  `runs/runner.jsonl`; `--from`/`--stop-at` are checked as for `Route.load`. `--render` shows one chain env with
  rendering on; `--video` checks its folder first, records the run's inputs, then renders them through `ffmpeg`
  (`-r 60.0988`, H.264) and fails with `ffmpeg not found on PATH` without it.
- `triforce eval-chain [--route d2first] --runs 20 [--parallel N] [--threads T] [--from STATE | --power-on
  [--name NAME] [--delay N]] [--stop-at L:0xRR | step:N]
  [--act MODE] [--checkpoint S=PATH] [--output PATH [--append]] [--replays DIR [--streams LIST]
  [--keyframe-frames N] [--state embed|path]] [--harvest [DIR]] [--clips on|off] [--clips-off-from ROOM|step:N]
  [--logs-dir DIR | --no-log]` → success
  rate and per-room failure counts (`runner.chain_summary`); `--from` starts mid-route at a route entry state (e.g.
  `2_7ds_0` Dungeon 2, `0_3cc_0` after it, `1_73s_0` Dungeon 1). Runs go to `--output` (default
  `runs/eval-chain-<yymmdd-HHMMSS>.jsonl`) as they finish, with the provenance (models, checkpoints, act modes,
  route, code, data) in `<output>.meta.json` (the batch is marked `finished` at the end), in the summary and in
  the `chain_start` event; an existing `--output` is refused unless `--append` with the same provenance.
  `--clips on|off` is the run-time switch every run starts with, `--clips-off-from ROOM|step:N` turns it off on
  entering that room or route step (round 22; the meta records both; `RunResult.clips`, `RoomRecord.clips_allowed`
  / `clips_flips`); `CLIPS=on|off` passes `--clips` in `scripts/experiments/r56_chains.sh`.
  `--checkpoint` must name a known specialist and an existing checkpoint. Exit 2 on a bad `--from`, `--stop-at` or
  `--checkpoint`; exit 1 if any run ends `error`. `triforce promote <specialist> <run-id>`; `triforce list`;
  `triforce train|run|play|evaluate|eval-batch|room-stats|convert-model|select-checkpoint ...` forward to the module
  CLIs (`triforce --models-dir DIR ...` forwards the models dir to all but `play`). `eval-chain --events FILE` appends its events to a
  caller's stream (no folder of its own).
- `scripts/yardstick.py report --run RUN [--mode sample|argmax] [--chain NAME=PATH[@L:0xRR] ...] --output OUT.json`
  reads each specialist's evaluation in the run's act mode (`evaluate.read_evaluation`; a missing one is an error
  unless `--allow-mode-mismatch`, or unless the run's network plays in several families' slots: round 40, a teacher
  of the generation never evaluated family by family, whose rows are left out with a sentence and listed as
  `unevaluated`) and the chain files, and reports success (Wilson intervals), hearts and chain
  arrivals; it refuses appended chain files and `@` targets that aren't route rooms. `compare BASE NEW` marks rows
  `better`/`worse`/`~`, refuses rows measured in different act modes (unless `--allow-mode-mismatch`) and labels
  one-sided rows `missing`.
- **A teacher of the generation judged in chains** (round 40, `judge.py`): `triforce eval-batch NAME --teacher
  GROUP=FAMILY/RUN [--base TEAM] [--runs N] [--plan]` plays the team `BASE+@GROUP=FAMILY/RUN` (`store.group_slots`:
  the run in every member family's `family@route` and `family@route:late` slot, the bare `d2first` slots kept) on
  every scope of the route's room statistics (below) in which a family of the group plays a step
  (`judge.teacher_plan`), each dungeon both ways: from the previous triforce (`to-dN`: the file of the segment after
  the previous dungeon, `game-start` for the first) and from its entrance (`dN`), each chain stopped at the dungeon's exit
  (`--stop-at step:N`; Dungeon 9 runs to the end), written as `<chains-dir>/<NAME>-<file>.jsonl` and filed by the
  job, then the yardstick report, `room-stats NAME` and `triforce judge compare NAME`. `--plan` prints the scopes,
  the team spec and every command and runs nothing; `--dungeons d4,d5` judges only those dungeons' scopes;
  `triforce judge plan GROUP...` prints the scopes alone.
  `triforce judge compare TAG [--base TAG] [--chains-dir DIR] [--base-dir DIR] [--output JSON] [--markdown FILE]`
  sets any measurement's files beside a base's (default round 40's baseline `r40-2015-1k`, 2.0.0.15's team, 1000
  runs a segment), found in the folder or else through the store's index of filed chain records (`chain`,
  `chain-meta`): per dungeon and start, the base's rate over all its runs and on the measurement's seeds, the
  measurement's, the difference paired by seed with its standard error (unpaired without shared seeds), the three
  rooms where most of the measurement's runs end (the base's share beside), hearts lost a run with its paired
  difference, and the route goals a run (`run_stats.goal_run_values`) where the records carry them.
- **A teacher's numbered checkpoints judged** (round 41, `store.checkpoint_run`, `judge.py`): a run's numbered
  checkpoint (`checkpoints/it<NNNNNN>/`, open run or sealed) becomes a sealed run `FAMILY/RUN-it<NNNNNN>` beside it
  (`triforce store checkpoint FAMILY/RUN@it228|@latest [--plan] [--list]`; docs/data-layout.md rule 2), so a team
  can play it. `triforce eval-batch NAME --teacher GROUP=FAMILY/RUN@it228` (or `@latest`) makes it at the job's turn
  (`--plan` and the queue's dry call only say which run it is) and judges it; `--scopes to-d3` keeps one scope and
  `--no-report` leaves out the report and the comparison. A comparison whose team holds such a run names its
  iteration and steps (the Measured column, a line per run). `triforce judge checkpoints GROUP=FAMILY/RUN [--its
  114,228|all] [--dungeons dN] [--scopes S] --runs N [--plan|--submit]`: one chain a checkpoint and scope on seeds
  0..N-1, each an express job (`--plan` prints `triforce job run --express --timeout 10m --detach -- eval-batch
  <tag>-it<NNNNNN> --teacher GROUP=FAMILY/RUN@itN --scopes S --no-report ...` for every chain not yet played,
  `--submit` queues them); run without either it reads the chains played (its `--chains-dir`, else filed in the
  store), lists the rest and writes one table by iteration (steps, each scope's rate ± its standard error, beside two
  bases on the same seeds, each paired by seed: **today's team on its own route** (`--base`, default `r40-2015-1k`:
  2.0.0.15's code and route) and **today's team on the generation's route** (the control, `--control TAG`, default
  `control-<team>[-w<8 hex>]-r<N>`, the hash of the sorted `--with` runs, whose names its team spec carries: the base
  team on this code, queued by `--plan`/`--submit` like the pieces);
  hearts lost a run, the rooms where most runs end, the tracked goals) and, where the route crosses them, Dungeon 3's
  Darknut rooms (`judge.darknut_rooms`: 3x5b's first pass at drop cycle 0 with the Darknut killed and its bombs
  dropped and taken, 3x59 from N by the bombs brought, 3x69 in and out, the training's 3_59n curriculum point as
  recorded by the checkpoint's run, `store.parent_curricula`), as `<tag>-checkpoints.md` / `.json` (`-vs-<base>` for
  another base), filed in the store (kind `judge`) once every chain is in. The tag defaults to
  `<family>-<run>-r<runs>`, so a second run count is a second set of chains; a default tag past 100 characters keeps
  its start and ends in 8 hex characters of its hash (file names stay well under 255 bytes, `judge.TAG_LIMIT`).
  `--with GROUP=FAMILY/RUN[@itN]` (also `eval-batch --with`) puts another group's run in its slots too, unjudged: a
  teacher other than the walkers judged on
  Dungeon 3 is floored by today's darknut dying in 3x5b's first pass on the generation's route (2.0% from the start,
  1.3% from the entrance, round40.md "A teacher's checkpoints judged"), so its Dungeon 3 scope says little until the
  walkers' best checkpoint plays beside it. By hand, the team spec is `BASE+@overworld=RUN+@walkers=RUN`.
- `triforce room-stats TAG [--noclips [TAG2]] [--chains-dir DIR] [--output FILE] [--route NAME]` (`room_stats.py`)
  writes `<chains-dir>/<TAG>-room-stats.json` (default `target/r56-chains`, beside the chain files it reads;
  `scripts/experiments/r56_chains.sh report` writes it after the yardstick): per-room statistics in every **scope**
  (`room_stats.SCOPES`), one entry per room (`L:0xRR[:cave]`) with the same fields everywhere. `game-start`: the
  `<TAG>-game-start` runs (game start to the end; outputs from before Dec 2026 name the scope, the segment and the
  file `full`, and `eval_batch.scope_name` / `chain_file` read them as `game-start`); `death_rate` = runs that died in
  the room / runs started.
  Segments, the route cut at the dungeon exits: `to-d2` (start → out of Dungeon 2, 0:0x3c; `<TAG>-game-start`), `to-d1`
  (0:0x3c → out of Dungeon 1, 0:0x37; `post-d2`), `to-d3` (0:0x37 → out of Dungeon 3, 0:0x74; `post-d1`), `to-d4`
  (0:0x74 → the triforce; `post-d3`): each file's runs up to their first entry into the next segment's start step
  (the chain files play on to the route's end), `death_rate` per run started on the segment. `d2`..`d4`: the
  dungeon files, cut the same way. `room`: the single-room evaluations (`visited_rooms`) of the models that played
  the chains (the chain meta's checkpoints, each in its chain act mode), merged per room by visits; a run there is
  an isolated episode that entered the room. Fields: `runs`, `entered`, `visits`, `reach_rate`, `deaths`/`death_rate`,
  `stuck`/`stuck_rate`, `endings`/`end_rate`, `death_rate_entered`, `through_rate`, per visit `hearts_lost`
  (chains: net, `max(0, in − out)`), `hearts_gained`, `hearts_change`, `hearts_healed`, `hits` (chains: the
  records' `hits`, round 22; None for older files), `steps`, `frames`, `clips` (`clip_done`), `bombs`, `cheated_bombs`,
  then `wrong_exits`, `outcomes`, `specialists`, `risk` (`variety.risk` per visit: moves under 1%/5% under the
  policy, the share followed by a hit or death within 4 decisions, the acting entropy; the room scope's from the
  evaluations' per-visit means), `variety` (chain scopes: distinct action sequences of the room's visits, mean
  first diverging decision, frames spread) and, in chain scopes, `steps` (the same per route step through the
  room, `off` for visits the route doesn't explain); each chain scope also has `risk` per run (and per switch state
  in its `by_clips`). A chain visit's route step is its record's `step` (round 22; None, or a step that isn't this
  route's for the room: off the route); for older records without the field `assign_steps` infers it, following
  the route from the start state's step (`state_step`, as `chain.rs` `start_step`), a visit taking the step of its
  room nearest the cursor (2 back, 8 ahead) and a correct exit moving the cursor on. The file records `format` (2;
  format-1 files still read, as clips on),
  `tag`, `version`, `route`, `team` (the chains' runs and act modes), `promoted` (the models dir's promoted runs
  when written), the scope definitions (`segments`) and each scope's `source` (file, runs, start, act modes,
  code, data, version). `zelda-map.py` draws the scopes (Game start, Segment: the `to-*` segments and the dungeons
  alone, rooms off the segment dimmed; Room only), each with its own death-rate colour scale (`DEATHS_BAD`), and
  its sidebar tabulates a room's scopes side by side; it reads the newest `*-room-stats.json` by mtime
  (`room_stats.newest()`) or `--stats FILE`, and without one shows Room only from the promoted models' evaluations.
  **Clips** (round 22): every room entry keeps the combined numbers and adds `by_clips: {on: {...}, off: {...}}`
  with the same fields over the visits played with the switch on / off (a chain visit's switch is its record's
  `clips_allowed`, else the run's `clips`, else the file's `.meta.json` `clips`, else on; the room scope uses each
  evaluation's `by_clips[switch]['visited_rooms']`, an evaluation without it counting as on). A chain scope also
  has `by_clips` totals (`runs`: the runs that played a visit with that switch, so a run flipped by
  `--clips-off-from` counts in both; `arrived` / `endings` under the switch of the run's last visit). The switch-off
  runs come from the same files or from a second tag: `--noclips` reads `<TAG>-noclips-*.jsonl` (the
  `CLIPS=off TAG=<TAG>-noclips scripts/experiments/r56_chains.sh` convention; `--noclips TAG2` names another tag;
  put it after `TAG`) with `<TAG>-*.jsonl` and writes `<TAG>-both-room-stats.json` (`tags`, per scope `files`; a
  file linked from both tags counts once). `zelda-map.py` has a Clips selector (Both / On / Off) beside Scope: the
  overlays, the dimming and the scope line show the selected switch state's numbers, the sidebar's by-scope table
  lists the combined row, `· clips on` and `· clips off` under each scope; with `--route`, On draws the clip way of
  each stretch, Off the plain way, Both both (the clip way dashed and offset, step numbers marked `c` / `p`).
  `--clips/--scope/--level/--overlay/--select/--screenshot FILE` render one view to a PNG without a display
  (`QT_QPA_PLATFORM=offscreen`).
- Chain config overrides: repeat `eval-chain --specialist-config /path/to/arm.yaml`. Each YAML's `name` selects
  its family. `Runner` / `eval_chain(..., specialist_configs={name: loaded_config})` accept the same loaded
  objects; the chain pool uses them instead of the family's chain config. Runtime item masks, observations
  and room/cutoff budgets use these configs. Route selection and carried inventory/health remain chain-owned.
  Other families retain their chain configs; checkpoint overrides and promoted pointers are independent.
- **The chain config** (round 40, the fresh generation; `GameData::chain_specialist`, `SpecialistConfig.for_chain`,
  `runner.chain_config`), **per slot, by the network in it**: a chain of route R plays policy key `F` or `F@R` with
  F's own task (`specialists/F.yaml`) except the keys taken from R's task for F (`specialists/R/F.yaml`) where R has
  one. Every slot takes `env::config::CHAIN_FROM_ROUTE_TASK` = `obs` (the observation switches: today's networks
  read neither generation block, so they see what they always saw, and their items, rewards, clips and budgets stay
  F's own, as today's teams are chained). A slot whose network reads the generation's switched blocks (it trained on
  R's task; `runner.switched_reads`) takes `env::config::TRAINED_FROM_ROUTE_TASK`, every key the chain reads from
  the acting family's config, so play matches training: `obs` (the inputs), `items` (every step's masks: BOMB's mode
  and `bomb_catch`, CANDLE, each kind's switch), `clips` (`enabled` offers CLIP every step), `reward` (its terms only
  score a chain that records rewards, but its target switches shape the `target` observation's wavefront, the
  ledger's wall grant and the aimless score), `max_steps` and `no_progress_steps` (the room's budget and quiet
  cutoff), `one_room` (a fresh observation on every room entry). Every other key stays F's own because no chain
  reads it for play: `rooms` (a reward track's alone), `success`, `endings`, `no_damage_steps` (the chain has its
  own stall rule), `start_states`, `state_routes`, `route`, `ram_randomization`, `curriculum`, `harvested_*`,
  `demos`, `warm_start`. `ChainTask` keys its configs by policy key, so `F` and `F@R` may play under different rules
  (`ChainEnv::config_for_policy`); a key without one (a Rust caller, a family without a network) plays the any-slot
  config. `d2first` has no tasks of its own: its chains play every bare task. **The guard** (`runner.check_inputs`):
  a network that reads a block filled only behind a switch (a `hitnet` token group `threat`: `entity_threat` needs
  `obs.threat`; `chase`: `chase` and `entity_chase` need `obs.chase`; `shooter` and `wizzrobe` need none: always
  filled since schema 11; `lab.recipe.SWITCH_KEYS` and `network_reads`, the lab's own reading) is refused where its chain
  config has the switch off, naming the policy, the family, the blocks, the switch and the task file, instead of
  reading zeros.
- Handoff harvesting (better-play §1b): `eval-chain --harvest [DIR]` (`Runner(harvest=)`, `ChainPool(harvest=)`,
  `ChainTask(harvest=)`, `ChainEnv::set_harvest`) turns on the session's pre-entry capture and, at every **handoff**
  (a room entry through a correct exit where the acting specialist changes; not same-family entries, retreats,
  wrong exits or the run's first room), saves the entry's pre-entry snapshot (the same kind of state
  `entry_states` writes: the frame before the room entry, so a load replays the entry and
  redraws the spawn) as `DIR/<new specialist>/<level>_<room><side>[_v<visit>]_h<seed>_<n>.state`
  (`harvest_filename`: `side` is the routes.yaml entry, `zelda::objectives::route_entry`, spelled like the seed
  states: n/s/e/w, `s` down a level's stairs, `c` out of a cave, cellar or level, `cave` a cave or cellar interior;
  `_v<visit>` the visit of the route step Link plays there, "Entry states" below; `n` = the room's index in the
  run; a Wallmaster drag is no entry and isn't saved). Names depend on the run seed and room index only, so the
  files are the same for any `--parallel`/`--threads`; a rerun of a seed overwrites its files. `DIR` defaults to
  `paths.HARVESTED_DIR` (`<states dir>/harvested`), which is where every specialist's `harvested_dir`
  (`harvested_states`, default `<states dir>/harvested/<name>`) reads, so a plain `--harvest` feeds training
  directly; elsewhere, point a config at `DIR/<name>` with `harvested_states:`. Training
  envs draw harvested states only when `harvested_fraction` > 0 (default 0: opt-in) or the specialist has no seed
  states; then that fraction of the resets start from a harvested state, stratified by room entry (round 42): one of
  the harvested entries (namespace, room, side, visit) alike, then a state of it by the entry's own selector, so a
  room's share does not depend on how many files were harvested for it (each entry `harvested_fraction / entries`;
  an entry no seed state has included, e.g. 8:0x3c's Gleeok; without seed states every reset).
  A harvested start whose triforce pieces and items are the route's at no step of its room
  (`zelda::objectives::start_on_route`) is refused at reset, and a chain's harvest does not write one; `python -m
  triforce.harvest_audit` checks a whole snapshot (the lead, before a retrain). The pool rescans the dir every 64
  resets, a harvested file deleted under it is an error (training warns and logs `harvested` when the folder
  holds states; training logs each room's `seed_episodes` and `harvested_episodes` apart), `state_entry` reads the
  `_h<seed>_<n>` names like seed states (route step from the entry side and
  progress), and a harvested start skips `ram_randomization`: it keeps the true health, keys and bombs the upstream
  specialist handed over (positions too; enemies spawn as the entry draws them). Units granted in the previous room
  are taken out of the saved snapshot, as the game takes them back on leaving; entry-state builds do the same.
  Refresh the harvest after promoting an upstream specialist.
- Whole-game arrivals (2.0.3.0, `triforce/arrivals.py`; docs/lab.md "What a generation's tasks start from"):
  `python -m triforce.arrivals harvest --model NAME --out DIR` takes the same pre-entry states from a model's
  recorded whole games without playing them again (`_native.replay_arrivals`: the replay played once on the
  emulator alone, the machine kept on the last frame `zelda::room_entry::is_pre_entry` holds before each ROOM
  event, the bombs and keys of the room's VISIT record written in; bit for bit the state the chain's own
  `--harvest` saved, `tests/test_arrivals.py`, but at a cave: the chain's executor captures no frame of its cave wait,
  so its harvest holds the stairs' last frame (mode `$10`) and the arrival the cave init's last (mode `$B`, 37 frames
  later); both gain control on the chain's frame, `executor::CAVE_COOLDOWN` counting from the init's end, CaveEntry
  Dec 17), in the layout above, with `DIR/harvest.json` (the model, the games,
  the doors, and the route's steps, the walk and the state format the states were last validated against). A
  training that draws the folder (`harvested_fraction`, the task's `arrivals_from` naming the model) and
  `eval-chain --from STATE --arrivals SET` (each run from the arrival at STATE's door that its seed picks,
  `chain::Route::with_arrivals`: the room's memory as saved, no fresh room, no banked kills) refuse a harvest of
  another model or route or one validated against another route, walk or format (`arrivals.harvest_problems`).

## Run statistics (`run_stats.py`; round 40)

The owner (Nov 23): every training and every big evaluation leaves "a robust, standard set of statistics" in one
place, so anyone can look at any agent's runs without that agent's own script; and a run that saw none of an input
its reference saw thousands of is said out loud. One pure function per kind of output turns its records into one
file; the tools write it themselves, nobody runs anything for it.

- **Where.** `<output>.stats.json` beside a chain's jsonl (`cli.ChainOutput.finish`: `eval-chain`, each chain of an
  `eval-batch`, `select-checkpoint`'s, a round's, the 250 test's; a batch's chain is written as `<output>.tmp` and
  its statistics move with it, `run_stats.move_chain`) and an evaluation's json (`evaluate.write_result`, so
  `eval.json.stats.json`), and `<run dir>/train.stats.json` when `triforce train` ends (written again with the
  evaluation's headline when the run's `eval.json` is written; set aside with the run's stale files). Each is also
  put into the store by `run_stats.register(stats, agent=None, task=None) -> Path` as `<job id>-<name>.stats.json`,
  its `job` block (id, agent, task, subtask, description, commit, branch, checkout, command) from the queue row of
  `$TRIFORCE_JOB_ID`. The store's place, `run_stats.store_path()`, is a placeholder (`$XDG_STATE_HOME/triforce/stats`)
  until the shared store files a job's outputs under `jobs/<job id>-<label>/`. A failure to compute is printed, never
  raised: the records stand, and `triforce stats ingest` makes the file later.
- **A chain's file** (`chain_stats(runs, meta, steps, own_until)`): `rate` (n, successes, rate, binomial se);
  `endings` (wins, deaths, stuck, errors; stuck runs by reason: `bounce-limit`, `wrong-exit-limit`, `max-steps`,
  `left-route`...; deaths and stuck runs by room); `triforces` (runs that left each dungeon's triforce step by its
  exit), `game_ended`, `furthest_step`; `all`, `by_step`, `by_room`, `by_family`, each: visits, runs, exits, wrong
  exits, deaths, stuck, other endings, and per visit `{n, sum, sq, mean, se}` (`sq` the sum of squares: a query over
  many files forms any mean and se from the sums; the store's tables take these keys as their column names) of hits,
  hearts lost, health in and out,
  linger (longest quiet stretch, tail), bombs used, keys used, cheated bombs, keys and rupees, shots, shots lined up,
  lined-up decisions and those not fired, kills far / near / other, kill distance, shots that hit, beams lost,
  frames holding the beams and visits that lost them; frames and the frame the beams were lost as `{n, sum, sq, mean,
  se, median, p90}`; a step's group also `enter` (frames from the start to entering it, the same shape) and the
  `network` that played it most (its policy key) with the team's `network_run` and `network_sha1`. `beams`: rooms
  cleared still within half a heart of full and the frames to the entry of the room that
  took them (any record; a won run's arrival counts one room), runs that never lost them, where they were lost
  first, and with round 40's counters the run frame they were lost and the frames held. `time`: frames from the
  start to entering each step and to the end. `runs`: per run, aligned with `seeds`, `result` (one letter: w win, d
  death, s stuck, e error), `furthest` (route step), frames, hearts at the end, hearts lost, hits, shots, shots that
  hit, kills far and near,
  the beams measures, `enter` (step -> frames to entering it, null where not entered) and `end`: what pairing two
  files by seed needs. `records` (the counters the records carry: `round40`, `round38`, `older`; runs played and
  asked; seeds), `provenance` (route, `segment`, start, stop, clips, `overrides`: the chain's `--checkpoint` overrides
  as `KEY = run`, the team by name: run, act, checkpoint SHA-1), `description` (one line: segment, start to end,
  runs, overrides), `manifest`
  (the meta's, else null), `flags`. A number the records lack is null, never zero. Cost: 3.5 s and 0.2 MB for a
  1000-run Dungeon 3 chain (33 MB of records), 4 s and 1.2 MB for the 250 full runs.
- **An evaluation's** (`eval_stats`): the same groups over its episodes' room visits (`by_room`, `by_family`, `all`;
  hearts lost is the visit's `health_lost`), the rate over episodes and `by_state`, `runs` keyed `<start state>#<seed>`.
  **A training's** (`train_stats`): the last 20 iterations' training figures (success, balanced success, health
  change, hearts at exit, hearts taken and dropped, linger, episode frames and steps, harvested success, SPS) with
  their se, the iteration and step each threshold of the early-stop rate (0.5, 0.8, 0.9, 0.95, 0.99, the run's
  `--stop-success`) was first reached, steps a second, harvested states and episodes drawn from them, curriculum
  tracks, the evaluation's rate, hits and hearts.
- **Flags** (`{level, code, text}`, the shape of `jobs.flag`; red: something is wrong with the run's inputs or its
  recording, look before using any number; note: worth knowing): `run-error` (red, any run ending `error`);
  `rate-extreme` (note, exactly 0% or 100% over 100 runs or more); `stuck-share` (red, more than 5% of the runs and at
  least 5 ended stuck: chains of record end stuck in 0-1%, the 250 test in 4 of 250; a route or model fault, a 9:0x56
  with 616 of 1000, shows as stuck; chains only: an evaluation's wrong exits and cutoffs are its task's ordinary
  failures); `runs-short` (red, fewer runs than the meta asked, or a batch never finished);
  `seeds-duplicate` (red) and `seeds-nonstandard` (note: not 0..N-1, pairs only with a file on the same seeds);
  `records-old` (note: records before round 40's counters); `route-renumbered` (note: a visited step's room is not
  this checkout's step of that number, the records come from another route version, and the route canaries below are
  not run); `step-never-entered` (red: a route step on the chain's
  way, between the first step visited and the last before the `--stop-at` step (reached, never played), that no run
  entered though 20 or more visits left the step before
  it by its exit); `family-never-played` (red: a family with route steps there and not one visit);
  `network-no-decisions` (red: a network the team lists for steps the chain played, `family@route` before
  `own_models_until`, else the family's key, that made no decision while its family played 20 visits or more);
  `family-room-never-played` (red, an evaluation of 20 episodes or more: a room of the family's config no episode
  entered); `no-visits` (note: a format 1 evaluation); `harvested-none` (red, a training with `harvested_fraction`
  above 0, no `--start-state`, and not one episode drawn from a harvested state); `curriculum-empty` (red: a
  curriculum with no track); `interrupted` (note); an evaluation's flags inside its training's as `eval-<code>`.
- **Reading.** `triforce stats list [--agent A] [--task T] [--since 24h]` (each row's id, owner, what it is, rate,
  red flags and notes); `triforce stats show ID|PATH [--rooms N]
  [--family F]` (markdown: the headline, the flags, the route steps, families, the N rooms with most deaths);
  `triforce stats compare BASE ARM... [--min-pairs 20]`: paired by seed, a one-screen summary first in the owner's
  order (AGENTS.md "What decides, in order"): the rate, hearts lost, beams held, shots that hit, kills from range and
  the time to the last step both files entered in `--min-pairs` runs, each with its paired difference ± se and
  "better", "worse" or "within noise" (2 standard errors); then one table a metric: the rate, hearts lost a run,
  hearts at the end (runs won in
  both), hits, beams held (rooms, frames to the room that took them, frames held), shots that hit, kills from range,
  shots, the shooting totals, frames to entering each step over the runs that entered it in both (steps with fewer
  than `--min-pairs`). `triforce stats ingest FILE... [--agent A --task T]` computes the file of
  any existing chain jsonl, evaluation json or run dir (a job: it reads the records), registers it with the data's
  owner (default: the agent and task of the queue job whose command wrote the file, whose `--checkpoint` overrides
  also name the arm) and writes nothing beside the source. ID is a store id or a unique part of one; PATH a
  statistics file or an output with one beside it.
- **The speed card** (2.0.5.1; the owner: speed is becoming the primary metric, the median and best times of
  uncheated wins with a floor on wins). `triforce stats speed SET [--base BASE] [--threshold M:SS ...] [--names SET
  [BASE]]` prints, for a chain of whole games from power on (an official set: `~/triforce-shared/replays/<VERSION>/
  1000/chains/route-po-fresh.jsonl`): the wins and their rate ± se; the **uncheated** wins (no cheated bomb, key or
  rupee: the run's `cheated_bombs`, `cheated_keys`, `cheated_rupees` all 0; a win whose records lack them is never
  uncheated, and is counted aside); the board times of the wins and of the uncheated wins, best / p10 / median / p90
  (nearest rank); wins inside 35:00 and 34:00 (the owner, Dec 17; `run_stats.INSIDE`) with the uncheated ones; uncheated wins (and all
  wins) at or under each `--threshold`, default 30:00 (the owner's final goal, Dec 18: an uncheated win under 30
  minutes) and 30:45 (the #50 target 2.0.5.0 reached): a win of F frames is at or under T when F ≤ T × 60.0988 (`board.NES_FPS`, `run_stats.within`);
  and **where the time goes**: each dungeon `dN` (from entering it until Link is on the overworld with its triforce)
  and the leg after it `post-dN`, cut at `eval_batch.route_segments`' milestone rooms (the steps' rooms are the
  file's own), the median over the wins of the frames to entering its end and of the frames it took; Dungeon 9 ends
  at Zelda. With `--base` (the same seeds) it pairs by seed: the win and uncheated-win differences ± se, and over the
  games both won the median win of each, the difference of the medians and the mean paired difference ± se, and each
  dungeon's and leg's medians over those games and their difference. A board time here is the chain record's
  `frames` (power on's first controllable frame to the end); the board's own (`board.board_time`, played from the
  replay: the landing's `best/*.json` `board_frames`) differs by a few frames (2.0.4.0's best, seed 314: 119,555
  against 119,556; 2.0.3.0's, seed 1227: 119,329 against 119,325). SET and BASE are what `show` takes, or a chain's
  jsonl: its statistics beside it when they hold the per-run cheated items, else (files written before 2.0.5.0, every
  official set to 2.0.4.0's) the records are read again (a job: `triforce job run --express`, about a minute for two
  1000-game sets; nothing written or registered). The check (Dec 17), 2.0.4.0 against 2.0.3.0 on both official sets,
  agrees with the landings' figures (`docs/model-versions.md`): fresh 623 (441), +18.2 ± 2.2 points, the median win
  34:11.688 (33:56.080), 617 (439) inside 37:00, 27 (29) uncheated with the best 33:34.233 (33:05.547), +15.7 ± 3.6 s
  in the 274 games both won; seeds 0-999 591 (467), +12.4 ± 2.2, 36 (29) uncheated, the best 33:09.307 (33:05.813).
- **The new counters** (`zelda::beams`, round 40; additive, nothing a network sees or a reward pays): `shots_hit`, a
  step on which Link's flying sword shot stopped (slot $0E left state $10: asm:SwordShot_CheckMonsterCollision ends a
  shot on any monster it overlaps through asm:SwordShot_HandleBlocked, and the room bounds stop it the same way,
  asm:SwordShot_UpdateOrMagicShot) while a monster lost hit points (asm:Damage_DealToMonster, `Change::observed`)
  out of the sword's own reach (`MELEE_REACH`) or on a step that did not swing it, and no other weapon of Link's
  (`beams::OTHER_WEAPONS`: a bomb, a fire, an arrow, the boomerang, the rod's shot) live before or after the step:
  the records know the hit points lost, not the weapon, so such a step counts no hit (an undercount; a weapon live
  only inside one step is still not seen); `held_frames`, the frames of the
  visit's steps begun holding the beams (`GameView::holds_beams`: a sword and the hearts asm:SwordShot_Make needs);
  `lost_frame`, the visit's frame at the end of the first step that began holding them and ended without (null:
  not lost in the visit). The step entering the next room counts nothing (as for the other beam counters).
- **Wallmaster hands against Link's fires** (`zelda::hands::HandStats`, 2.0.4.0 T1; the owner, Dec 8, on 2.0.3.0's
  7x0d: "link always shoots fire south, even when he's been knocked into a position that means the wallmasters are
  coming from the east"; additive, nothing a network sees or a reward pays): a chain record's and an evaluation
  visit's `hand_<field>`, per step from the step's two RAM images, only inside one room and while a Wallmaster lives
  there: `out_{n,s,w,e}`, hands come out (ObjState 0 -> 1, asm:Wallmaster_Update; or a trip begun again inside the
  step, `Wallmaster_ObjTilesCrossed` `$41F` back to 0) by the wall their trip names (`Wallmaster_ObjStep` `$412`
  bits 4-5: left, right, top, bottom; asm:Wallmaster_CalcStartPosition); `from_{n,s,w,e}`, by the side they come at
  Link from (`hands::trip_side`: a side wall's hand from N when its trip runs the other way, `Steps_OtherWay` bit 3,
  Link facing up as it came out, else from S; a top or bottom wall's from W or E alike); `killed_{n,s,w,e}`, hands
  out that died (ObjMetastate `$10` and up, or gone) by wall, on a step ending in play (not Link's death);
  `fires_{n,s,w,e}`, new fires (slot `$10`/`$11` taking ObjState `$21` or `$22`, asm:Candle_Wield) by their ObjDir;
  `fires_hand_out`, those made on a step a hand was out in, `fires_hand_near`, those of them with one near Link, and
  `toward_{n,s,w,e}`, by direction those toward the side a near hand stood on: a hand out as the step began, within
  `hands::REACH` (`$40` pixels on both axes), by the longer axis of its offset (`hands::side_of`; a hand still inside
  its wall taken at the wall's line, so its side is along the wall whatever Link's steps toward it), or one that came
  out during the step, by its trip (the order of a fire and a hand coming out inside one step is not seen). A step
  that enters a room counts nothing; a visit (and a chain room record) starts with the hands already out of the wall
  there (`HandStats::entering`: the one a side door's entry brings out, or those a mid-room start's walk brought
  out). `run_stats` `hands` by room: the sums, the visits with a hand from each wall, the share of the fires with a
  hand near that went toward its side, and the per-visit check (of the visits a hand came out in, those with a fire
  toward a near hand on every side one came at Link from); `runs.hand_toward_share` is paired by `compare`.
  `scripts/experiments/r44_7x0d_hands.py` reads the same rules from replays frame by frame (`scan`) and holds the
  env's counters to them (`verify`, an evaluation's json or a chain's jsonl with their replays).

## State files (`crates/zcore/src/state_file.rs`, `crates/zelda/src/state_file.rs`)

A state file (`TFZSTATE`: the start states, a curriculum track's points, harvested arrivals, a saved game, the states
a replay embeds) is the emulated machine (`zcore::MachineState` as `postcard`, zstd with its checksum), the ROM it was
saved with and the executor's two flags; the layout is in `zcore::state_file`'s header. **Version 7 (2.0.3.0) adds
sections beside the machine, and with them the watch** (the owner, Dec 3: "The observation's per-frame memory is
saved in state files (a format bump; every state is re-walked for the new route anyway)").

- **Beside the machine, never in it** (the decision). After the machine the body may hold sections, each a 4-byte
  tag, a length and that many bytes, under the body's checksum; `zcore` carries them as opaque bytes and knows none
  of them. The watch is the section `WTCH`: a version of its own (`zelda::watch::SECTION_VERSION`), then
  `zelda::watch::Watch` as `serde` derives it (`Watch::encode`/`decode`). `MachineState` is the console byte for
  byte: `machines_equal`, `same_machine` and replay verification compare it, and the emulator alone must reproduce it
  (`tf replay verify`, `tf replay clip`); `zcore` knows nothing of Zelda. The watch is the game model's memory of the
  frames a session saw. In the machine it would make two states of the same console differ by who watched them,
  fail every such comparison and tie the emulator's layout to the observation's. It is the rule sound follows
  (AGENTS.md: "no sound state goes into `MachineState`"); unlike sound the watch is stored, because nothing can
  compute it again from the machine.
- **Version 6 keeps loading, bit for bit.** The machine's bytes did not change: a version 6 file is a version 7 file
  that can hold no section, read by the same code (`OLDEST_VERSION`; bytes after its machine are refused, as they
  always were). The shipped states, tracks, harvests, corpus states and every replay's embedded states stay as they
  are, load unwatched as they always did, and are never converted; this build writes version 7. Decoding refuses a
  bad checksum, bytes after the body, bytes after the machine that are no whole section, a tag twice or not
  printable, sections over 64 KiB and a machine that fails `MachineState::validate`; and a watch section of a
  version this build does not read (`Watch::decode`: by name, never loaded as no watch; missing is an error).
- **Who writes the watch.** Every state a session writes goes through `zelda::state_file::encode` (every
  `StateStore`: `Game.save_state`/`save_state_file`, `Snapshot.state_file`/`to_bytes` (pickles), `LiveGame.state_file`,
  the explorer's track points, the chain's harvests, a recording's END, KEYFRAME and CHECKPOINT states). A state the
  emulator alone writes has none (`zcore::state_file::encode`: the power-on idle states, `tf`'s states, a replay's cut
  states and the END a rewrite plays to), and a watch that never saw a frame is not written. Beside what the frames
  fed it the watch holds the observation's own memory of hidden-position objects (`watch::LastSeen`: where each
  was last drawn), which the env hands the session after every observation it builds (`Session::set_last_seen`) and
  a builder's first observation after a load in the same room takes back (`ObservationBuilder::reset`).
- **Who reads it.** `StateStore::load` and `decode`, `Snapshot.from_state_file`/`from_bytes` give the file's watch
  with the machine (`zelda::state_file::decode`; never watched for a file without the section, refused for one of
  another version). **A restore takes it whole** (`Session::restore`: a chain's checkpoint start, `Game.restore`,
  `SpecialistEnv::restore`, `LiveGame.load_savestate`): play resumed from the file observes, decision for decision and
  frame for frame, what the session that saved it went on to observe, where a version 6 file of the same machine
  does not (`crates/env/tests/watch_session.rs`). **A load keeps it inside a room and drops it at a door**
  (`Session::load_watched`: a training reset, `Game.load`, `LiveGame.load`, the chain's start state):

  | What the reset writes | Where | The saved watch |
  |---|---|---|
  | the spawn draw, the fresh room, the banked (staged) kills, the entry rule's draw | pre-entry states only | dropped whole: a door starts unwatched, as it always did. Its slot memories are of the room before, which the entry clears (asm:Room_EnterCommon zeroes `$300-$51F`); its belief is over the chase state the entry draw rewrites |
  | the random register (`randomize_rng`) | any state | kept: the memories hold what was seen, their chances take the register's phase as unknown |
  | hearts, bombs, keys, the kill and drop counters (`ram_randomization`, a track point's hearts, the armed bomb drop) | after the load | kept: no memory stands for them |
  | an override of a byte a memory stands for (`Watch::remembers`: a monster slot's bytes, the chase state, the mode, the frame counter, and what the treasure carrier was seen by: CurLevel, RoomId, the room item's ObjDir and ObjState, the room flags) | any state | forgotten whole |

  So the door states behave exactly as before; the gain is for states saved inside a room: a curriculum track's
  points (`controllable` starts), a chain resumed from a replay's keyframe or checkpoint, a saved game
  (`emu-zelda.py`'s state key), a pickled `Snapshot`. Harvested arrivals are pre-entry states: they carry the
  watch of the room before, which only a restore reads.
- **Telling.** `_native.state_info(bytes)` (`version`, `sections`, `watch`: the watch's version or None,
  `watch_read`), `Snapshot.watched`, `tf state info FILE...` ("TFZSTATE 7, flags 0, sections WTCH 612, watch 2";
  version 1 is still read), `python -m triforce.entry_states audit` (`v7+watch` or `v6` on each line),
  `scripts/training_inputs.py --tree .`
  (each task's start states and track points by format).
- **A new memory in the watch** (a field of `Watch` or of a struct in it): its type derives `serde`'s traits; bump
  `SECTION_VERSION` and the pin of `zelda::watch`'s test `the_sections_layout_is_pinned`, which fails on any change
  of the bytes (sections of the version before are then refused by name; a decoder for them in `Watch::decode` keeps
  them); name in `Watch::remembers` any byte it stands for that a reset could write; say in
  `Session::load_watched` whether a door's load may keep it. Neither `TFZSTATE`'s version nor `REPLAY_VERSION`
  moves.

## Replays (`crates/replay`, `crates/pool/src/zelda`, `replay.py`)

A replay (`.tfreplay`, `TFREPLAY`, `REPLAY_VERSION` 7; versions 0-6 still read; 5, action schema 4: META `actions` names WAIT's own lengths, `wait_durations`; 6, 2.0.3.0: the STATES blobs are `TFZSTATE` version 7, "State files" above; 7, Dec 8: controller 2, the INPUTS2 section) is one run or episode, exact enough to play back bit for
bit on the emulator alone: no env, reward or model code is needed, so a replay outlives changes to all three.
Since version 2 (the owner, Nov 23) it also says on its own what the agent was steered to, what it could do and
what it chose, named by its own META, so it can be shared and filmed without route data, networks or this code.
The file layout is in `crates/replay/src/lib.rs`. It holds:

| Section | What |
|---|---|
| META | JSON: what played (`triforce` version, `code`, `data`, `commit`, `kind` chain/eval/train, `route`, `stop_at`, `models`: each network described without a path: name, family, run, iterations, steps, act mode, obs/action schema, checkpoint SHA-1, architecture and parameters, and the names of its `outputs` (distribution, value, hit), each described once in META `outputs` (stream, shape, labels, meaning, units)), `seed`, `source`, `ending` (`kind`, `result`, `outcome`, `reason`), `rng_phase` (the natural RNG state a start state or redrawn checkpoint wrote, steps from reset; a stitch keeps each segment's), the tables the streams index (`buttons`, `cheat_items`, `reward_terms`, `actions` with which kinds are directional and timed, `tables`: objective kinds, target roles with their fields, mask reasons, draws, routes, stretches), a chain run's `run` (its chain record without rooms) and `chain` (route, start state by name, max steps, missing families, the route's step count and triforce steps). No filesystem path (`tests/test_replay.py`) |
| SOURCE | where the machine starts: console power on (name, idle delay), a state file by name (and its hash), or the embedded START state |
| INPUTS | the controller byte of every frame, run-length encoded |
| INPUTS2 (version 7, only when used) | controller 2's byte of every frame, encoded as INPUTS, written only when some frame pressed one of its buttons: the Up+A trick (Up+A held on controller 2 while the item screen is active leaves play for GameMode 8, CONTINUE / SAVE / RETRY, without dying; asm:Submenu_UpdateActive; `emu-zelda.py`'s `2` key or R3). A replay that never pressed one has no such section, so it is version 6's bytes but the version number (the same size); a file without it, every earlier version too, plays with nothing on controller 2. Every writer (the recorder, `stitch`, `truncate`, `rewrite`, `tf replay clip`) keeps controller 2's frames where they land and writes the section only when its frames hold a press; a rewrite never strips it (playback needs it). `tf replay info` prints `pad 2:` with the runs held; `tf movie import` refuses such a replay (a TFMOVIE has one controller). Every frame sets both pads (`ZCore::run_frame_pads`; `run_frame` and `step_instruction` hold nothing on controller 2), so a state never carries a held button into the next frame; a state file the state key writes (`LiveGame.state_file`) has controller 2 released (`MachineState::release_pad2`), since a build before version 7 never writes that register. `scripts/record_up_a_demo.py` records the corpus's `v7-up-a-continue` |
| EDITS | every memory write that was not the game's: `(frame, address, previous byte, new byte)` (load randomization, hp draws, cheat grants, anything poked) |
| CHEATS | cheated items spent: `(frame, item, count)` |
| STATES | `TFZSTATE` blobs: START (embedded source), END (always), KEYFRAME (optional, every N frames), CHECKPOINT (a stitch boundary), LOADED (version 4: a savestate a LOAD put in place, stored where it is first loaded); each with its route step and the cheat grants still held, a room's and (version 1, round 32) a route step's, so a chain can continue from it. Version 6: a state a live session recorded carries the session's watch beside the machine (a chain continued from it observes as the run that recorded it went on to); the player compares and restores machines only, and a state the emulator alone writes (a cut, a rewrite's END) carries none |
| EVENTS | CONTROL (the models take over), ROOM (level, room, route step, acting policy), OUTCOME (a room visit's), EPISODE (a training-style episode's ending), SEGMENT (a stitch boundary), VISIT (version 2: a room visit's record as the chain wrote it, at its close), RESET (version 3: the console's RESET button, `ZCore::reset`, pressed before the frame and its edits; `emu-zelda.py --reset`), LOAD (version 4: a savestate loaded, "Loading a savestate" below) |
| REWARDS (optional) | every reward term of every step, scored by the code training uses (`rewards::score_step`, `env::RewardTrack`; chains are cut into the acting specialist's episodes) |
| DECISIONS (always, version 2) | every model decision: policy, action, value, how the act mode drew it (META `tables.draws`), the factored distribution (143 log-probabilities: kind[11], direction[kind][8], duration[kind][4]; version 2 keeps the finite ones, a bitmap and one byte each, -byte/16 nats; META `actions` describes the space, so replays recorded with 7 kinds and 91, or 8 kinds and 104, still read), the hit head's P(Link is hit) per legal action where the network has one, and the planner's vetoes when the act mode plans |
| TARGETS (version 2) | on change: the objective kind, its targets as (role, entity) (exit direction, monster slot and type, floor item slot and id, key, bomb wall tile and direction, push block, stairs, cave mouth, triforce, tile spot), each `obs` (in the observation's target) or `reward-only` (priced by the reward alone: drops, bag drops, heal targets), the rooms Link may leave to and the retreat rooms, the step's flags (treasure refused, drops first, bag drops, clips known), and a provenance label (route, step, way, stretch) no metric may depend on |
| MASKS (version 2) | on change: the legal action kinds with their directions and durations, and the rule behind each blocked kind (e.g. BOMB by `tenth`, `never`, the reserve) |

A record at frame `k` applies after input frame `k - 1` and before input frame `k`.

- **Recording.** `PoolNes` (`crates/pool/src/zelda/nes.rs`) is the one place every real frame and poke of a pool
  env passes; with `EnvPool(record=replay.record_options(meta, streams, state, keyframe_frames))` it feeds a
  `replay::Recorder` (look-ahead frames are cut back out), the envs add cheats, events, keyframes, rewards and
  decisions, and each finished run or episode is reported as a `replay` event (`{'type': 'replay', 'env', 'job',
  'data'}`; a run that ends in an error once its start has loaded, e.g. a room without a model, is recorded
  too, with ending `error`; one whose start can't be loaded records nothing). `state='embed'` carries the start state,
  `'path'` names it. `replay.ReplayDir(path, only=None)` writes them as `<seed:08d>-<ending>.tfreplay`
  (`ending`: `win`, `death`, `stuck`, `other`, `error`; `only` keeps the named endings). Command lines:
  `--replays DIR [--streams rewards,keyframes] [--keyframe-frames N] [--state embed|path]` on
  `triforce eval-chain`, `triforce.evaluate` and `play-zelda.py`; `zelda-headless.py OUT` always records.
  DECISIONS, TARGETS and MASKS are always recorded. Size (Nov 23, the 200-run Dungeon 8 chain from `8_7es_0`,
  1,604,093 frames, 102,208 decisions): 6.80 MB before version 2 (no decisions), 28.4 MB with them: META 9.35 MB
  (47 KB a replay: 54 networks described), DECISIONS 8.48 MB (83 bytes a decision; dense u8 distributions were
  18.5 MB), EVENTS 4.44 MB (the VISIT records a report reads), MASKS 0.78 MB, TARGETS 0.29 MB. Roles are attached
  where targets are made (`zelda::objectives`, `env::objective`) without changing what the observation or reward
  compute: that chain played the same 200 runs before and after (results, frames and steps, and the INPUTS,
  EDITS, CHEATS, STATES and SOURCE sections byte for byte).
  Recording rewards turns the look-ahead on for that run (rewards need it), so its steps are scored as training
  scores them; a chain run's observations, inputs, edits and result are the same with rewards on or off
  (`crates/pool/tests/zelda.rs`).
- **Reading.** `_native.Replay(data)`: `version`, `frames`, `ending`, `meta`, `source`, `inputs()`, `edits()`,
  `cheats()`, `events()`, `rewards()`, `decisions()`, `choices(top)` (each decision's chosen action with its
  probability and danger, the `top` most likely, the vetoed ones, as text), `targets()`, `masks()` (records
  with their `text`), `states()`, `end_ram()`. `tf replay info FILE` prints the same, the models, `act:` how the
  models acted (META `models[].act`: one mode for every model, or each mode with its models; recordings from
  before round 23 say `deterministic`, read as argmax or sample), and `rng:` the start's RNG phase read back from
  the frame-0 edits of `$18-$24` (checked against META `rng_phase`; replays recorded before round 22 show 13 bytes
  the game never holds). `tf replay targets FILE [--room L:RR] [--masks] [--decisions]` lists for people what
  the agent was steered to at each change (`8:0x4c frame 140,213: MOVE {bomb wall N}`), with the masks and every
  decision. `triforce.thoughts.Thoughts(recording).at(frame)` is the overlay `play-zelda.py --thoughts` and
  `create-video.py --thoughts` draw. A chain's records and provenance come from its replays alone:
  `replay.chain_records(files)` gives what `eval-chain` wrote to its JSON lines and `.meta.json`,
  `replay.chain_route(files)` the route facts a report needs, so `scripts/full_runs.py report --from-replays`
  is the same report as from `runs.jsonl`, and `stats --from-replays` the same runs-250 record (the wall times
  and the job line's lane, which no replay knows, from the folder's files when it has them). META `models` describes in full only the networks that made a
  decision in the replay; the others by `replay.BRIEF_MODEL_KEYS` (index, name, family, run, checkpoint SHA-1,
  hash, act mode, version); a stitch keeps the full description either part has.
- **Playing.** `_native.ReplayPlayer(data, states_dir=None)` (`step(frames, render)`, `seek(frame)`: from the
  nearest state before it, `ram()`, `screen()`, `save_state()`); `replay_verify(data)` / `tf replay verify
  FILE...` plays the whole replay and compares the machine with every recorded keyframe, checkpoint and the END
  (`ReplayError` naming the frame where it diverges). `run.write_video` renders a replay to mp4.
- **Loading a savestate** (the owner, Nov 28; version 4). A LOAD event at frame `k` restores the machine to a
  STATES record before input `k`: after the frame's RESET, at its place among the frame's EDITS and the STATES
  records there (the event says how many of each come before it, so every order replays exactly); the inputs
  and edits after it play on top of the loaded machine, and the states recorded there after it are compared with
  it. The state is stored once: a LOADED record where it is first loaded (`Recorder::load_state`; never
  compared, the machine there is it by construction), and a later LOAD of it (`Recorder::reload`, or of a
  keyframe or the START) is the event alone. `LiveGame.load_savestate(bytes)` loads one mid-take (a
  `state_file()` of the same game), recorded so. Verify, seek, play-zelda and every rewrite play it: a stretch cut
  after a state's first load stores it again (a LOADED record) where the stretch first loads it; a stitch moves
  the second replay's loads past the first's states and edits. What keeps its own picture of the machine beside a
  `Player` is told: `Player::step_watched` reports each LOAD (`Watch::Loaded`, before the frame's remaining edits),
  where `tf replay sound`'s own tracks pick up from the loaded machine as the player's do; `tf replay clip` and
  `replay_bomb_windows` refuse a replay that loads (`Replay::has_loads`: the jump would read as play). A
  look-ahead cut back to a `Recorder::mark` must not have loaded (`truncate` panics).
- **Cutting and joining.** `replay_truncate(data, state_index)` ends a replay at one of its keyframes or
  checkpoints; a chain started from that state (`Route.load(checkpoint=replay.states()[i])`) records a replay
  whose embedded START is that state; `replay_stitch(a, b)` joins the two (frames shifted, a SEGMENT event and a
  CHECKPOINT state at the boundary, reward terms renumbered) when `b` starts in the machine `a` ends in and both
  were played by the same models with the same streams.
- **Rewriting: only some streams, only some stretches** (the owner, Nov 28: slicing is done often, e.g. cutting a
  replay down for a stretch of video). `replay::rewrite(replay, &Rewrite { sections, events, keyframes, windows,
  ending })` (`crates/replay/src/edit.rs`) is the building block: it keeps the optional sections named (REWARDS,
  DECISIONS, TARGETS, MASKS), the events named (RESET and LOAD always: playback needs them) and keyframes or not;
  `Rewrite::watching()` keeps what watching needs (inputs, edits, cheats, START, END and LOADED states, CONTROL,
  ROOM, SEGMENT, RESET and LOAD), META `stripped` naming what was left out. Without windows the output is the
  source with those streams left out (a rewrite keeping everything is the file itself, byte for byte). A window
  is the source's input frames `from..to` with the machine before input `from` (after a RESET there, before the
  frame's loads and edits) as its embedded START and the machine before input `to` as its END: it carries those
  frames' records of every kept stream moved back by `from` and the TARGETS, MASKS and ROOM event in force at
  `from` again at frame 0. What the env writes after a step (CHEATS, REWARDS and the OUTCOME, EPISODE and VISIT
  events) is tagged with the frame after it, so a window takes those of `from + 1..=to` (`Window`): cut at room
  entries, a slice holds its own visit's OUTCOME and VISIT at its end and not the room before's at its start, and a
  window to the last frame keeps the run's last ones. Several windows (in order, apart) make one replay of the
  stretches back to back: each after the first is loaded where the one before ends (its START a LOADED state and a
  LOAD event, after the one
  before's END as a KEYFRAME, so verify checks every stretch). META is the source's with `kind` `clip`, `source`
  checkpoint, the ending (given, the source's when the last stretch reaches its end, else `unknown` "clipped") and
  `clip`: the window's `about` with `from`/`to` and the source's `kind` (several: `parts`, one a window, and `ends`
  `keyframes`: the parts' ENDs are KEYFRAMEs whatever `keyframes` says of the source's); no
  `segments` or `rng_phase`. `replay::cut_states(rom, replay, resolve, frames)` gives the machine at each cut in
  one pass (`start` after the frame's RESET, `end` before it); `replay::rewrite_played` finds the ENDs a window
  leaves out by playing the output. Python: `_native.replay_rewrite(data, watch=False, sections=None,
  events=None, keyframes=None, windows=[{'from', 'to', 'start', 'end'?, 'about'?}], ending=None)` (`data` the bytes
  or a parsed `Replay`, parsed once for many rewrites) and `_native.replay_cut_states(data, frames)`.
- **The slicer** (`scripts/replay_slicer.py`, the owner, Nov 28; a queue job): cuts recorded runs down to room
  visits in two passes. Pass 1 reads every replay's ROOM events and VISIT records without the emulator: each visit's
  room (`3x4d`, the overworld `ox55`, a cave `ox77cave`), visit number (the n-th entry into that room in the run;
  in a stitched replay a segment's first ROOM, of the room the segment before ended in, goes on with that visit),
  family, frames (seconds = frames / 60.0988, the chain records' figure) and outcome; per room+visit over the
  completed visits of the selected runs (`--wins-only`, `--losses-only`; neither: both, with a warning; a visit is
  completed unless a run that is no win ended in it) the 10% mark, median, 90% mark, mean and lost (mean − 10%
  mark), a room+visit reached by fewer than 80% of them a detour with no bucket. A completed visit's bucket, D the
  room+visit's minimum drift (10% of its median clamped to 1-5 s, or `--min-drift SECONDS`; the owner, Nov 28: one
  sword swing in a fast, consistent room is no slow visit; shown in every index/compilation `.md`): `slowest` at
  least D over its room+visit's 90% mark, `slow` at least D over the median (not slowest), `fastest` at least D
  under the 10% mark (`all`: every visit). Groupings
  (any together, each its own tree): `--rooms [N|ROOMS]` (`rooms/<room>/v<N>/`; N: the N room+visits losing the
  most), `--bosses [N|NAMES]` (`bosses/<boss>/`: aquamentus, dodongo, manhandla, gleeok, digdogger, gohma, ganon),
  `--families [N|NAMES]` (`families/<family>/`; a group's lost is its room+visits' added up), `--visits
  SEED:ROOM:vN,...` (`--visits-into NAME`), each visit in the `--speed` bucket (`slowest` default, `slow`, `fastest`,
  `all`; `--top N` caps a folder; `--seeds` limits what is written, not the statistics), a file a visit
  (`00000148-9x42-v1-215.3s.tfreplay`) and `index.md` a folder. `--compile` writes instead a replay a run and bucket
  of its visits back to back (`00000817-win.slow.tfreplay`, several windows joined by LOADs) and its list
  (`.slow.md`: each visit with where it starts in the compilation, its seconds and its room+visit's marks).
  Pass 2 walks only the replays with something to write, once each in `--parallel` processes (`replay_cut_states`
  at every visit's first and last frame), parses each once, writes each file stripped for watching
  (`replay_rewrite(watch=True)`) and verifies it (`replay_verify`). A slice of one visit is about 70 KB (two states
  and the source's META). The marks
  are linearly interpolated quantiles (numpy's default, `time-wasters.md`'s); `run_stats.py`'s room statistics
  use the nearest rank. A 0-frame record (the milestone a won run ends on) is no visit; a record whose frames
  don't end at its own event is warned about; an input that is a slice itself (META kind `clip`), has no seed or
  can't be read is skipped; two outputs of different replays under one name, or a `--visits` seed found in two
  replays, stop the run before pass 2; `--compile` takes neither `--visits` nor `--top`; a replay or file that fails
  in pass 2 is reported and left out of the index, and the run exits 1.
- **Clips: one room of a run** (the owner, Nov 26: "show me just one room"). `tf replay clip FILE|DIR... --room
  L:RR [--visit N|all] [--playable] --out DIR [--jobs N]` plays each replay (one that loads savestates is refused)
  and writes each visit to the room as a
  replay of its own, `<stem>_<L>x<RR>_v<N>.tfreplay` (`7:1b` -> `_7x1b_v1`; the room in hex, `0:77` an overworld
  room, `0:77:cave` the cave or cellar under it). A visit runs while `$10` CurLevel and `$EB` RoomId say the room
  (in or out of a cave or cellar by `$12` GameMode `$09-$0C`) and ends at a death there (`$12` = `$11`). The
  dying and game over frames (`$11`, `$08`) count as the room Link died in, so a death in a cave or cellar ends
  that visit as a death; they belong to no visit up to the next playable frame, so a respawn in the same room is
  a visit of its own. A scroll out shows the next room's id for two frames and then this
  one's again until it is done (seen leaving 0:0x77): frames out of the room that Link comes back from without
  having played anywhere stay in the visit. `--playable` keeps from the visit's first frame in mode 5 (in a cave
  or cellar its own mode) to its last, so neither the scroll in nor the scroll out is shown and a death ends the
  clip as the dying starts; a visit never playable is skipped with a line. Each file is a `rewrite` with one
  window keeping every stream, the ending `death`, `other` "left 7:0x1b for 7:0x1c", or the source's when the
  replay ends in the room, and `clip` (source file name, room, visit and the number of visits, the visit's
  frames, `from`/`to` in the source's frames, `playable`, the source's `kind`). A clip verifies and plays the
  source's frames machine for machine (`crates/replay/tests/player.rs`, `crates/tools/tests/cli.rs`); `tf replay
  info` prints its `clip:`. Like any replay from a state it starts silent, and unwatched: its START is cut by the
  emulator alone and carries no watch.
- **FCEUX movies.** `tf replay to-fm2 FILE -o OUT.fm2` writes a run from power on (a TFREPLAY or a TFMOVIE) as an
  `.fm2`, which other emulators read: a line a frame with both controllers and the RESET button. A run with memory
  edits, savestates loaded or another start is refused. `tf replay from-fm2 FILE.fm2 -o OUT` plays a movie of our
  ROM on zcore and writes it as a TFREPLAY that verifies, or as a TFMOVIE when OUT ends in `.tfmovie`
  (`crates/tools/src/fm2.rs`). Both formats start a frame at vertical blank; emulators boot a frame or so apart,
  so a foreign movie may want an input line taken away at its start (TASVideos 3232, made on FCEUX: one). A long
  movie may part later too: the sample channel's fetches disturb controller reads as on a console, the game reads
  again and a full frame then lags where another emulator's does not. `tf replay to-mmo FILE -o OUT.mmo` writes the
  same runs as a movie of Mesen 2's own (`crates/tools/src/mmo.rs`), which plays no `.fm2`: a run recorded in the
  console's second timing is the same there, cycle for cycle (below, "Timing").
- **Compatibility.** `REPLAY_VERSION` is its own integer, bumped by every format change (the owner, Nov 23:
  replays never need to be readable by older readers); a reader refuses a newer version by name and reads every
  older one. `corpus/replays/` holds recorded replays that must keep verifying (`AGENTS.md`, Versioning).

## Headless play and the golden path (`zelda-headless.py`, `golden.py`)

- `zelda-headless.py OUT [COUNT] [--wins-only | --deaths-only | --stuck-only] [--parallel N] [--first-seed S]
  [--max-runs M] [--route R] [--from STATE | --power-on [--name NAME] [--delay N]]
  [--stop-at ROOM|step:N] [--act MODE|model] [--streams LIST] [--keyframe-frames N]
  [--state embed|path] [--golden [--attempts A]] [--clips on|off] [--models-dir DIR]` plays the route in one
  chain pool without a window or rendering and writes
  replays into `OUT`
  (`<seed>-<ending>.tfreplay`). Without a filter it plays seeds `S .. S+COUNT-1` and saves them all; with one
  it plays on (at most `--max-runs`, default 1000 × COUNT) until COUNT runs ended that way and drops the
  others. It prints one line per saved file (`path  ending  frames  seed`) and a JSON summary (`saved`, `runs`,
  `endings`, `out`). Exit 0 when COUNT replays were saved and no run ended in an error, 1 otherwise, 2 on a
  bad command line, route or model set. Play draws its actions by default (`--act`, `registry.PLAY_ACT`), so
  every seed is another game. `--clips off` starts every run with the run-time clips switch off (CLIP masked, the
  plain way through every stretch); golden paths always play with clips on.
- **The golden path** (`--golden`; `golden.golden_path(policies, route, parallel, first_seed, record, ...)`):
  the route is cut at its checkpoints, the overworld rooms Link stands in right after a triforce that is not the
  route's last step (`golden.checkpoints('d2first') == [24, 68, 105, 134, 209, 248, 281, 297]`: outside each of
  the eight dungeons; the ninth segment plays Dungeon 9 to the ending). For each segment
  `parallel` games race from the same state to the segment's stop (`golden.race`: a `ChainPool` of the
  segment's seeds with `stop_step`, every run recorded). The first success seen wins (of several in one poll:
  the fewest cheated items, then the fewest frames, then the lowest seed), the other games are dropped, and the winner's end state is the
  checkpoint every game of the next segment starts from (`Route.load(checkpoint=...)`: no frame run, nothing
  written). The winners are joined with `replay_stitch` into one replay from the start to the route's end (d2first:
  the ending), `OUT/golden-<first seed>-<ending>.tfreplay`; it carries one CHECKPOINT state per boundary (about
  11 KB each: a d2first golden path from power on is about 144 KB). With every model drawing its actions (the default,
  `registry.draws`) the games of a segment differ only by the models' draws (keyed to the run seed). Models that
  act by argmax (or `escape`) could play one game from a checkpoint, so unless all draw (`--act argmax`, `--act
  model`) each game of a later
  segment has the game's random numbers redrawn from its seed when the checkpoint is restored
  (`checkpoint={..., 'randomize_rng': True}`, `Route::redrawing_rng`: the natural RNG state a start state's load
  writes, "Randomness at a start" above), recorded as edits at the checkpoint and META `rng_phase` in the
  segment. A segment without a success in
  `--attempts` runs (default 320) ends the path as a failure: its part is the run that got furthest (most
  rooms, then most frames), and the file is saved under that run's ending. Besides that redraw, a golden
  replay's memory edits are what any chain run's are: the action executor's writes of Link's facing (`$98`) and
  the selected B item (`$656`), and cheat grants; from power on there is no other write.

## Watching (`play-zelda.py`, `play_grid.py`, `play_view.py`, `crates/theater`)

`play-zelda.py [COLUMNSxROWS] [PATH]` shows a grid of cells, and every cell plays a replay; only a `--live` cell
(below) is a live game. `play_grid.ReplayGrid` decides what each cell plays next; `_native.ReplayScreen`
(`theater::Screen`) plays it, one thread per cell on the emulator alone, paced at the frame rate (keys `u`, `+`,
`-`; `p` pauses).
`play_view.Window` is the Qt window (cells, strips, keys), shared with `create-video.py`.
A power-on run is shown from the frame the models took over. When a replay ends its result stays up
`RESULT_PAUSE` (3 s) while the cell's next replay loads behind it (`play(hold=True)`, then `release`).

- **The queues** (no PATH; `--show best|success|stuck|died|random`, keys `b w k d r`). The promoted models play
  the route in a chain pool (`--parallel` games, no picture, unpaced, every run recorded) and
  `_native.ReplayFeed` (`theater::Feed`, a Rust thread) takes every finished run off the pool: into its ending's
  queue, a copy of any run into `random`, and into `best`, which keeps the best runs seen and not yet watched (a
  win, then the furthest route step, then the fewest cheated items (bombs, keys and rupees together, from the
  replay's ledger; Nov 17), then the most hearts at the end, then the fewest frames from the moment the models took
  over). Each queue holds `--capacity` (32) runs. A cell on `best` takes the top one, which owes
  `best` `--parallel` candidate runs per missing entry; `best` hands out runs once it was half full. The feed
  pauses the pool (`Pool::set_paused`) while no queue wants a run and resumes it when a cell takes one. `stuck`
  never asks for a run (stuck runs are rare: it holds those that came by, and its cells wait once they are
  watched), so with `best`, `success`, `died` and `random` full the simulations stop. A queue of the others
  that would never fill (an ending that hardly happens) does not keep them running either: after
  `--patience` (64) finished runs in a row that no queue took they wait for the next take (0: never).
  `--replays DIR` saves every simulated run. `--from`, `--power-on`, `--stop-at`, `--stall-steps` and `--act`
  shape the runs as in `zelda-headless.py`.
- **Acting** (`--act`, Options > Act mode while watching; the simulations and the live cell alike):
  `registry.PLAY_ACT`
  (default, `temperature:0.5+relax:16` since round 23: a sharpened draw at every decision, a plain one while Link
  is stalled) draws every action, an act mode applies to every model (`argmax` takes the most likely one; `sample`
  draws from the whole policy), `model` follows each model's registered mode. Runs
  that don't draw every action differ by the game's random numbers alone: those are redrawn from the run
  seed when a start state is loaded (the game start, `--from`) and at a golden path's checkpoints; from power on
  they come from the idle delay (by default the run seed's frame rules: seed k waits 4k frames), so a mode that
  doesn't draw (`argmax`, `escape`) with a fixed `--delay` is refused.
- **Golden paths** (`--show golden`, key `g`): `play_grid.GoldenSource` makes golden paths one after another
  on a Python thread while fewer than one per cell wait; failed paths are dropped.
- **Replay files** (PATH): one file plays on loop (in one cell unless a grid is given); a folder's top-level
  `*.tfreplay` files go round in name order, each cell taking the next one no other cell shows, and the folder
  is read again each time round. More cells than files leaves the rest dark.
- `n` sends every cell to its next replay. The title shows the source, the queues' stock, the runs simulated
  and how they ended, whether the simulations run, the cells' frame rate and the sound; a cell's strip shows
  the run's seed, the room, the acting specialist and cheated items used. `--benchmark SECONDS` prints
  the frame rate as JSON and quits (silent).
- **Menus** (`Window.add_menus`): Show (the sources, the next replay, the live cell on or off), Playback (pause,
  uncapped, faster, slower), Options (clips, the act mode: `play-zelda.py` `MENU_ACTS` and the one given with
  `--act`), View (sound, the controller drawing: `ReplayGrid.set_controller`, the cells' scale). An item names its
  key and is not a shortcut: the window's key handling stays the only one, and the check marks are read back
  from the window after every change. The act mode and the live cell remake the grid (`Window.remake`: the old
  grid stops, a new one starts on the same source, cap, clips, controller, pause and sound, with empty queues).
- **Clips** (round 22). `--clips on|off` is the run-time switch the simulations start with (default on); key `c`
  turns it off and on (`ReplayGrid.set_clips`: `EnvPool.set_clips_allowed` on the simulations' pool, so every run
  started afterwards; the runs already queued keep theirs). Each feed entry carries the switch its run was played
  with (`theater::Finished::clips`, `Entry::clips`: from the pool's `run` event, `RunResult.clips`; a live run
  counts as without clips if the switch was ever off during it). The title says where the switch stands ("clips
  OFF for new runs (c)") and, per queue, how many runs were played without clips (`ReplayFeed.stats()
  ['without_clips']`); a cell whose run was played without clips says "no clips" at the right of its strip
  (`CellState.clips_text`). Golden paths always play with clips on; replay files know no switch. The keys are also
  in `--help`.
- **The live cell** (`--live`; not with a PATH). The top left cell is `play_grid.LiveCell`: the models play one
  run after another in it while it is watched, on a one-env `ChainPool` (`num_envs=1`, rendering on, paced at the
  cells' frame rate: `u`, `+`, `-` and `p` apply; `hold_finished_frame=True`, so each result stays up
  `RESULT_PAUSE` on the run's last picture while the next run waits; `clips_live=True`). Its runs take seeds in
  order from `--first-seed` + 1,000,000 (`SEEDS`), after the simulations' own. Key `c` reaches the run in
  progress from its next decision (`ChainRunEnv::set_clips_switch`, a `ClipsSwitch` generation per set) and the
  route re-plans from where Link stands ("The run-time clips switch" above): the strip says "no clips from L4
  0x31" (the room it went off in), "clips again (off in L4 0x31)" when turned back on. Each finished live run is
  filed into the queues like a simulated one (`ReplayFeed.file(seed, data, clips)`, `theater::Feed::file`: saved
  with `--replays`, offered to the queues, counted), so the simulations start with the live cell. The live cell
  has no sound and no `--controller` drawing (its frames come from the pool, `EnvPool.frame`, not a
  `ReplayScreen`); the sound starts on the next cell. `n` and the source keys leave it playing.
- **Sound.** One cell is heard: the top left one at first, a click on a cell moves it, `s` turns it off and on
  (`--no-sound` starts off). In a grid of several cells the heard one has a yellow frame while it sounds.
  `ReplayScreen.set_sound(cell)` opens the default sound device (`theater::Speaker`, `cpal`) and the cell's
  thread pushes each frame's samples into its `Ring`; the ring tells the cell what rate to make samples at
  (the device's ± 0.5%) to stay about 60 ms ahead, since the frame clock and the device's drift apart. Sound is
  made as frames are played, so it is on only at the console's frame rate: at any other cap, or uncapped, no
  cell is heard and the frame is hidden. No sound device: the title says why, the picture plays on. Keys `m`,
  `e` and `h` (and `--no-music`, `--no-sound-effects`, `--no-heart-beep`; View menu) switch the music, the
  sound effects and the low-hearts beep ("Sound" below; `play_grid.Mix`, `Window.toggle_part`,
  `ReplayScreen.set_mix`): at once, without a break in what stays on (the heard cell keeps both tracks running,
  `Player::set_split(_, warm=true)`); the title says what is off ("sound on (no music, no beep)").
- **The controller** (`--controller`, off by default): `theater::overlay::draw_controllers` draws the pad into
  each frame at the console's resolution, top right over the HUD's `-LIFE-` (x 182–243, y 14–37; the hearts
  start at y 40): a translucent grey plate, idle buttons dark, the buttons held on that frame opaque white.  On a
  frame that holds a button of controller 2 (a replay's INPUTS2: the Up+A trick) its pad is drawn under it
  (y 40–63, over the hearts), lit the same way; `ReplayPlayer.screen(controller=True)` (`create-video.py`) draws
  both alike.
- **The thoughts** (`--thoughts`, off by default): each replayed cell sends a `thoughts` message whenever its
  `triforce.thoughts.Thoughts.at(frame)` lines change (`Show.thoughts_at`), and `play_view.CellView` draws them on
  a dark band over the bottom of the picture, each cut to the width: the objective with its targets and the rooms
  they lead to (`FIGHT: monster slot 3 type 0x2a -> 8:0x3c`), the legal actions and the rule behind each blocked
  kind (`can: MOVE[N,S,W,E] WAIT SWORD[N,S,W,E] BOMB blocked: tenth`), and the network that acted with the action
  it chose, its probability, the hit head's danger, the act mode's draw and the next most likely actions
  (`boss-gleeok: SWORD N 62% hit 3% (temperature) | MOVE S 16 21%`). All of it comes from the replay alone
  (version 2); an older replay shows none.
- **The picture's clock and `--perf-log`** (Dec 8). Each cell's thread paces itself at the cap
  (`pool::FramePacer`, 60.0988 frames a second at the NES's) and publishes its latest frame; the window takes it
  on its own tick. A 16 ms tick (62.5 a second) beat against the 60.0988: every 0.42 s a tick found nothing new
  (a frame up twice as long) and, on a 60 Hz display, a frame next to it was never shown — the owner's "weird
  skips and stutters" with the sound right (the sound is the cell's own, paced by its frames). Now the window
  ticks every millisecond (`play_view.TICK_MS`) and shows the heard cell's new frame at the first tick after it
  was published. The other cells' new frames are still shown together every 16 ms (`BATCH_MS`), one repaint for
  all of them, so they keep the old beat: a repaint for each cell as its frame came out delayed the heard cell
  behind the others' repaints, and taking theirs with the heard cell's frame made a cell whose frames came out
  just after it show every other frame late. A frame is copied as 32-bit RGB (`CellView.set_frame`), which halves
  the scaled paint and so the time a grid's repaint holds the heard cell up. `create-video.py` ticks once a film
  frame and takes every cell's (`Window(batch_ms=0)`); `--benchmark`'s `tick_ms_p95` and `tick_ms_max` are now
  the 1 ms ticks' (16 ms before). What is left on a 60 Hz display is 60.0988 against 60:
  one frame in about 600 is never shown, and while the two clocks pass each other (a second or two in every ten)
  a frame now and then is shown twice and the next one skipped; only a picture paced by the display (and the
  sound resampled to it) takes that away, and only cells sharing one frame clock take the beat off the others.
  `--perf-log FILE` (`play_view.PerfLog`, off by default) writes a JSON line for every frame the heard cell shows:
  when its paint began, how long the frame before was up (`gap_ms`), the frames played since (`stepped`: 2 or more
  is a skip), the ticks, the copy, the wait for the paint, the paint and the whole repaint (`present_ms`), the
  cell thread's step, render and sound queued for that frame (`ReplayScreen.set_timing(cell)` / `timings(cell)`:
  `theater::FrameTiming`, kept for one cell only) and Python's garbage collections; a `start` line (the platform,
  the screens' refresh rates, the machine's load), `break` lines (a new replay, a pause, a cap or heard-cell
  change: the timing starts afresh) and a `summary` at the end, also on stderr (frames shown, skipped, doubled,
  the worst gaps, every spread).

## Playing by hand: a room or the whole game (`emu-zelda.py`, `emu.py`, `emu_view.py`, `crates/triforce-py/src/emu.rs`)

The owner plays one room himself to show how it is played, or the whole game from console power on to see what the
rooms really do, and the take is kept as a replay the agents read (`uv run emu-zelda.py 5 05 --bombs 0`: the Olive
Garden by the sword alone; `uv run emu-zelda.py --reset 120 --invincible --bombs infinite`: the whole game; `--help`
has every flag and key).

- **The whole game** (no LEVEL and ROOM; `emu.GameSpec`, `emu.GameSession`, Nov 25): `LiveGame.power_on(name)`
  restarts the recording at console power on (TFREPLAY source `power-on`, every frame an input) and runs
  `zelda::power_on::to_file_select` and `register_and_start` (no idle): the name (`--name`, LINK; 1 to 8 of A-Z,
  0-9 and space, `power_on::board_cells`; a name starting with ZELDA is typed too and plays the second quest,
  `QuestNumbers` $062D = 1, which a run's `name_cells` still refuses) in slot 1, the game to its first gameplay
  frame in 0x77. `--reset [DELAY]` then presses RESET there (`LiveGame.reset_console`: `ZCore::reset`, a RESET event)
  and `emu.start_after_reset` plays the title to the game: START on the first frame the title takes it
  (`emu.takes_input`: GameMode 0, IsUpdatingMode set, submode 0, asm:Mode0Demo_Update), DELAY idle frames once the
  file-select screen takes input (GameMode 1 the same, asm:Mode1Menu_Update_Sub0Choose), START on slot 1 (the cursor
  checked), on to GameMode 5. The game's reset code seeds the random bytes again (`Random` $40, the other twelve 0,
  asm:Reset_ClearRam), so the hand-over's thirteen bytes depend on DELAY alone, not the name (the frame does).
  `LiveGame.hand_over()` writes the CONTROL event; the frame and $18-$24 there (`emu.HandOver`) are printed and on
  the status strip. DONE only at the ending (`emu.ended`: the first frame of GameMode $13, one frame after Link
  touches Zelda, asm:Zelda_State1WaitForEnding; the route engine's `exit: end` frame), ending `win`, result
  `game-completed`. Dying is the game's own CONTINUE / SAVE / RETRY menu. Saved as
  `start_<name>[_reset<delay>][_invincible][_bombsinf...]_<yymmdd-HHMMSS>.tfreplay`; META `human` holds the name,
  second quest, reset delay, hand-over, overrides and cheats.
- **Cheats** (`emu.Cheats`, both forms; each write a memory EDIT before the next frame, so the take verifies):
  `--invincible` writes Link back to full whenever he is below it (the filled-hearts nibble of `$66F` = its
  containers nibble, `$670` = `$FF`, as the game holds full health, asm:Item_TakeHeartsNoSound; the knockback and the
  flashing are the game's); a hit larger than his filled hearts starts the death (GameMode $11, asm:Link_BeHarmed)
  and on that frame the mode is put back to play (GameMode 5, IsUpdatingMode 1). `--bombs`, `--keys`, `--rupees`
  take a count or `infinite`: 8, 8, 255 at the start and back to it the frame after one is spent
  (`emu.COUNTS`).
- **The state key** (L1, F5; any state, play goes on): `Played.save_state` writes `LiveGame.state_file()` (the
  machine, the session's flags and its watch, a `TFZSTATE` that `Game.load` reads) into `--out` as
  `<room>[c]_frame<N>_<yymmdd-HHMMSS>.state`, the room Link stands in by the owner's notation.
- **The start** (`emu.Spec`, `emu.find_start`): the route's own start state for the room (`--route`, default
  `d3first`): the side the route first enters it by, its first visit, chain 0 (`--entry N|S|E|W|cave`,
  `--visit`, `--chain`; `cave` is out of a cave or a dungeon's stairs, a state name's `c`). The route's steps
  give the entries in order, the namespace's state files (read by `_native.state_name`) the visits and chains.
  A room the route never enters is refused, naming the rooms it does enter; `triforce.probe` is not used (a
  route state is what a run brings into the room). `--bombs`, `--hearts` (halves; the containers grow to hold
  them; the game's own bytes through `_native.hearts_encoding`, the training resets' function: 2 hearts die to a
  two-heart hit), `--keys` and `--item` are `Game.set_value` writes. `--item` selects the B item
  (`SelectedItemSlot`; `emu.ITEMS`: boomerang, bombs, bow, candle, recorder, food, potion, wand) only if Link
  holds it there (`GameState.b_slots`, `zelda::submenu::holds`; the bombs by the count after `--bombs`): the game
  moves the selection off an empty slot on its next status-bar frame (`asm:StatusBar_CheckMissingItem`), so bombs
  selected with none cannot be shown. The HUD draws hearts, counts and the B item from the second frame (the first
  frame's picture comes before the game rewrites the status bar).
- **`--enemies N`** (dungeon rooms): the room's monsters (game.yaml, `_native.game_rooms`) less N are banked as
  kills the game keeps for the room (`LoadOptions::banked_kills`, a staged training reset's `room_kills` way:
  `LiveGame.load(..., banked_kills)`), so the game itself makes N. Which N and where are the game's: its spawn
  draw from the seed (the same seed the same monsters in the same places, another seed others), not a choice of
  this tool; the room's kill count and "cleared" logic are the game's own, so a kill-all room opens when the N
  die (3x59's S shutter, `tests/test_emu.py`). The banked count is a frame-0 EDIT. The status line says `enemies N
  of M`. The overworld keeps no kills for a screen: refused there.
- **The recording** (`_native.LiveGame`): a `Session` over `pool::zelda::PoolNes<ZCore>`, the wrapper every pool
  env records through. `load(state, seed, overrides)` loads the start as a chain start loads it (the natural RNG
  phase drawn from the seed, "Randomness at a start"; the overrides written before control is gained) and begins
  a new recording: the start state embedded by name, the RNG bytes and the overrides as frame-0 EDITS, META
  `rng_phase`, the frames to control as the first INPUTS, a CONTROL event where the player takes over. `step(b,
  b2=0)` runs one frame with controller byte `b` and controller 2's `b2` (`emu.UP_A`: the Up+A trick; INPUTS2 once
  a button of it is pressed), rendered. `replay(meta, ending)` finishes a copy (the END state is
  the machine as it stands), so saving goes on recording. META `kind` is `human`; META `human` holds the room,
  state, entry, visit, chain, overrides and the DONE rule and its reason; the ending is `death`, `other` (left
  the room) or `unknown` (saved while paused). `tf replay verify` passes and `play-zelda.py FILE` plays it.
- **The session** (`emu.Session`, no window): `reset(seed)` (None draws a new one), `step(buttons)` returns
  why the take is DONE or None, `save(folder)` writes `<room>_<entry>[_v<visit>][_chain<c>][_<route>][_bombsN]
  [_heartsH][_keysK]_seed<seed>_<yymmdd-HHMMSS>.tfreplay` (the room in the owner's notation, `3x59`, `ox1f`;
  a name already there gets `-2`, ...) into `~/triforce-review/played/` (`--out`).
- **DONE is a rule** (`emu.DONE_RULES`, `--done`): given each frame where Link was at the load and where he is
  (`emu.Where`: level, room, in a cave or cellar, in play, dead). `room`, the only one so far: Link dies, or
  stands in play (GameMode 5) outside a cave or cellar in another room. A cellar has its own room id, and the
  stairs' transition mode shows it before the cellar's mode does, so only a room in play counts: 3x69's stairs
  down to the raft's cellar and back up are one take, walking N into 3x59 ends it; on the overworld a cave is the
  same take, another screen ends it. Longer takes add a rule without touching the session or the window:
  `dungeon` (DONE on leaving the level, or death) and `never` (death only) are the ones named so far.
- **The window** (`emu_view.Window`, Qt; a thin layer over the session): the states (`emu_view.Machine`):
  READY (loaded, paused, two bars over the picture; a game button starts it and counts on the first frame,
  Create starts it with nothing held), PLAYING, PAUSED (the emulator's hard pause: nothing runs or is recorded,
  only Create leaves it), DONE. Save (square, `S`) works only in PAUSED and DONE, the resets (triangle / `R` a new
  seed, R1 / `T` the same) in PAUSED and DONE for a room and in DONE only for the whole game (a power on again,
  the take saved first if it holds unsaved frames, as on closing the window); a reset is READY again with a new
  recording. The controller is read through SDL's game-controller mapping (`emu_view.Pad`, pygame;
  `PAD_INPUTS`): the d-pad, cross = B, circle = A, Options = Start, L3 = Select, R3 = Up+A on controller 2
  (`PAD2_INPUTS`, `UP_A_2`: in the item screen, the CONTINUE / SAVE / RETRY screen), L1 = the state key, Create = the
  hard pause, never the sticks; the keyboard (`KEY_INPUTS`: Shift = Select, `2` = controller 2's Up+A, F5 = the
  state key) always works too.
  Alt-F4 or closing the window quits. The picture is the NES's 256x240 times `--scale` (3), sharp, with a status
  strip (the session's line: room, entry, seed or name, hearts, bombs, keys, rupees, the frame; the last file
  saved, or the hand-over; the last state saved) and the overlays of the state (`compose()`).
  It opens centred on the centermost monitor (`emu_view.centermost`: left to right by position, the middle one,
  of an even count the left of the middle two).
- **The rate** (the window's pacing only: the session and the replay are frames): the NES's 60.1 frames a
  second, `-` and `+` (also `=` and the keypad's) 5 slower or faster in any state, from 5.1 to 240.1
  (`emu_view.step_rate`); the title says it and whether the game is paused or DONE (`emu-zelda 3x59 - 45.1 fps -
  paused`). A tick (every 2 ms) runs the frames due, at most 3 (a window further behind drops the time). The
  sound (on unless `--no-sound`) plays only within 10 of 60.1 (`emu_view.sound_allowed`): each frame's samples
  are made as `play-zelda.py`'s heard cell makes them (`zcore::tracks::Tracks`, the `theater::Speaker` ring and
  its feed rate), stretched by the rate (`LiveGame.set_sound(on, speed)`: `1 / speed` times a frame's samples, so
  50.1 sounds lower and gapless); out of the band it stops, and back in it starts from the machine as it stands
  (nothing made earlier is played late).
- **Reading a take, frame by frame** (an agent): `player = _native.ReplayPlayer(data)`, `player.step(1, False)`
  for each frame, then `_native.Game().load(player.save_state(), randomize_rng=False, controllable=True)` is
  that frame's `GameState`: `.link` (x, y, tile, direction), `.enemies` (slot, name, x, y, health, ...),
  `.projectiles`, `.full_location`, `.health`; `player.buttons` is the frame's controller byte (META
  `buttons`). `tests/test_emu.py` reads a take this way and finds what the session saw.
- **Running it.** The script carries its own dependencies (PEP 723: numpy, PySide6, pygame) and imports the
  checkout's `triforce` package and its built `_native` module, so `uv run emu-zelda.py` works where the module
  is built; it imports nothing that brings torch (`provenance` imports `registry` only where a checkpoint is
  described). A plain `uv run` of a project script would sync the project's `.venv` to `uv.lock` (and rebuild
  the module); `.venv/bin/python emu-zelda.py` works as well.
- **Tested without a window or controller** (`tests/test_emu.py`, `tests/test_emu_zelda.py`,
  `tests/test_emu_game.py`, offscreen Qt): the start, the cellar round trip and the exit N in 3x69, death,
  same-seed resets frame for frame, the saved replay verifying and replaying to the same picture, `--bombs` as an
  EDIT, the Olive Garden's start, the states and inputs with synthetic events (the snippet sequence: play, pause,
  save, reset, a new recording; two saves of one recording), the rate, the title, the sound by the rate, the
  monitor choice on made-up layouts; the whole game's hand-over from power on, the reset's hand-over the same twice
  for a name and delay, ZELDA's second quest, the cheats' writes, a killing hit undone, an infinite bomb put back,
  the ending's frame on the corpus's golden race, the state file, the command line of both forms. The real
  controller's buttons, the monitors, the sound device, the feel of the pacing and a whole game played by hand are
  the owner's to try.

## Reward play: the owner's play scored by training's env (`reward-play.py`, `reward_play.py`, `reward_play_view.py`, `crates/pool/src/zelda/reward_play.rs`, `crates/zelda/src/by_hand.rs`; Dec 19)

`docs/reward-play.md` has it whole. The owner plays (power on with `--name`, a state, or LEVEL ROOM; `d2first` by
default, `d3first`) on a `SpecialistEnv`'s own recording machine (`_native.RewardPlay`): each frame goes through
`Session::play_frame`; `zelda::by_hand::Segmenter` cuts the frames where the executor would cut an action (its
interrupts, the wall's two still frames, the weapon's end, the wait for control and the cave's cooldown, the
closing frame) and reads the nearest action; `SpecialistEnv::step_played` scores the step through `finish_step`, the
code `step` runs after `Session::act` (cut out of `step_as` with no change), on a `Change` built by
`Session::close_played` through `finish_option`, `act`'s own tail. A shadow env (a second machine, no recording)
plays each label from the step's start (`SpecialistEnv::step`): "as the network", and "exact" when his inputs are the
action's (then the live step takes the executor's own option, `Session::set_keep_option`). Episodes are the room's
family's task restarted where Link stands (`restore_inside`: the step budget zeroed, a mid-room restart keeping the
room's entry facts); the ledger is natural (`EnvOptions::natural_items`: nothing written into his game). d3first
scores with `specialists/d3first/<family>.yaml`; d2first with `GameData::chain_specialist(family, "d3first", true)`.
The replay carries REWARDS, DECISIONS (the labels, one-hot; `Recorder::decision_at` their first frame), TARGETS,
MASKS and META `reward_play` (the steps, the marks); `--replay` plays it back with the panels. Tests:
`crates/pool/tests/reward_play.rs` (scripted actions' own inputs read back exactly and paid the env's terms, near
steps paying the env's terms, fuzzy inputs, a spoiled bomb, a split) and `tests/test_reward_play.py`.

## The owner's takes and the solved rooms (`scripts/owner_takes.py`, `triforce/solved_rooms.py`, Nov 25)

- **The takes** (`replays/owner/`): the replays the owner plays on `emu-zelda.py` (META `kind` `human`) and names
  for the project, and only those, under his own file names, in `replays/owner/<room>/` (a whole game from power
  on: `replays/owner/game/`; the Darknut lesson's three in `replays/owner/darknut/`). `scripts/owner_takes.py add
  PATH|NAME...` (a queue job) takes each named take, a path or a file name (with or without `.tfreplay`) matched
  under `~/triforce-review/`, all or none (each must be found, be one take by SHA-1, be his and verify), copies the
  ones not yet kept, archives what `replays/owner/` holds (`archive_replays.py --kind owner --keep-names`:
  `/backup/triforce/replays/<version>/owner/<his name>.tfreplay.bz2`; what the archive holds is skipped) and writes
  `replays/owner/INDEX.md` (a row a
  take: room, entry, date, seed, frames, ending, `$524` against the route's layout for the door, chase flag, hearts
  and items at control, cheats and overrides, replay version; a whole game: the rooms it passes with their first
  frame in play) from `replays/owner/index.json` (each take's facts by SHA-1, so a whole game is read once). The
  route's layout is `triforce/entry_rule.<namespace>.json`'s `planned` (`--entry-rule PATH` where the checkout has
  none; "layout unknown" without one).
- **The solved rooms** (`triforce/solved_rooms.yaml`, `docs/owner/solved-rooms.md`): an entry a room and entry side
  (`5x47-S`; a cellar never: the loader refuses one), with the owner's words, the lead's description, the
  conditions (`$524` the route brings, claimed for the route's layout or all), the cost, the takes (repository
  paths), the phase test's rates and the **criteria**. `solved_rooms.load` checks the file against game.yaml (the
  room, its exits) and the repository (the takes); `on_route` against `_native.route_steps`.
- **A pass** (`solved_rooms.read_passes`): one visit of a room read frame by frame from any TFREPLAY: chain and
  golden replays by their ROOM events (the 400 frames before each, for the `$524` the spawn reads), a take or a
  power-on game from frame 0 (the frame-0 EDITs give a take's `$524` and `$60`). It opens on the first GameMode-5
  frame in the room and closes on the first frame of a scroll (the side, from Link's last position), the stairs
  (`cave`) or death; it keeps Link's position, the controller byte and whether he is mid-swing each frame, every
  swing with the monsters ahead of him then, the hits (drops of his hearts), the entry side (the edge behind him;
  `cave` after a cellar or cave mode, or out of a dungeon's mouth; a take's own META entry; `start` at a power-on
  game's hand-over; from a start state with no transition seen, `cave` when he stands inside the room,
  `zelda::room_entry::enters_inside`), and `cut` when the replay ends in it by its own stop (not counted).
  `check(entry, pass)` applies the
  criteria (`exit`, `hits`, `hold` with `gap` and `grace`, `directions`, `line` with `tolerance`, `bands`,
  `swings` with `when: in_the_way`, `frames`).
- **The comparison** (`triforce solved compare TEAM [TEAM ...]`, a queue job): each team's replay folders and
  chain records (`*.jsonl`: out, hits, frames and deaths only; a visit's side from the room before it and
  game.yaml's exits), read in parallel processes; one table a team (passes, out by the solved exit, hits a pass,
  seconds and median frames beside the owner's, the solved way's rate in all and in the route's layout, each
  criterion's rate) and the teams side by side; `--json` keeps it.
- **The phase test** (`scripts/solved_phases.py ROOM`): scripted inputs (legs of a path, swings at fixed heights
  or at a monster in the blade's reach) over thousands of seeds from the route step's entry states, loaded by
  `LiveGame.load(..., layout='route')` (round 43's load rule: the route's `$524` for the door, the chase flag
  50/50, the random phase from the seed), measured as a pass is; clean runs of all and by chase flag, frames,
  which script saves the runs another loses; `--out` keeps takes. It needs a checkout with that load rule.
- **Tested** (`tests/test_solved_rooms.py`): the file loads, every entry is on its route, every take named exists,
  verifies and scores as solved; his pure-north take of 5x37 does not; a cellar and malformed entries are refused;
  made-up passes against 5x47's criteria; chain records counted by entry side. `tests/test_backup_scripts.py`:
  `--keep-names`.

## Sound (`crates/zcore/src/sound.rs`, `crates/zcore/src/tracks.rs`)

The emulated APU keeps only what the CPU can observe and `MachineState` holds no sound state, so states, replays
and training are untouched by sound. It is computed beside the machine: the bus notes every write to
`$4000–$4017` and every sample byte the DMC fetches (`sound::Tap`: the last value of each register always; the
frame's timed events while `ZCore::set_sound(true)`), and a `sound::Synth` replays a frame's events
(`ZCore::sound()`) through its own two pulse channels, triangle, noise and DMC output unit, frame sequencer,
the lookup mixer and the console's output filters (high-pass 90 Hz and 440 Hz, low-pass 14 kHz), averaging the
1.79 MHz signal down to four times the output rate and decimating with a 64-tap low-pass. `Synth::run` makes
`cycles × rate / CPU_HZ` mono float samples per frame (about 798.7 at 48 kHz); `set_rate` nudges that for a
device. The machine is bit-identical with sound on or off (`crates/zcore/tests/sound.rs`).

- **Joining mid-run** (`Synth::resume`, used when the heard cell changes and after a seek): the synth takes the
  registers the tap has seen and the machine's length counters and frame-sequencer position, so held notes go
  on; envelopes restart and the oscillators' phase is new.
- **After a restore** (`ZCore::restore`, so every replay that starts from a savestate) the registers are
  unknown: each channel is silent until the game writes it again, which its music driver does with the next
  note. A power-on replay has everything from the first frame.
- `replay::Player::set_sound(Some(rate))` / `set_mix(Mix)` / `set_split(split, warm)` / `audio()` /
  `buttons()` and `_native.ReplayPlayer.set_sound(rate, split=False)` / `set_mix(music, effects, heart_beep)` /
  `audio()` (mono, or `(samples, 2)` music and effects with `split`) / `buttons` / `screen(controller=True)`
  expose it per replay.

### Music and sound effects (`zcore::tracks`, the owner's division, Nov 23)

The owner wants the sound in two parts that switch off apart: **the music** (the songs: overworld `$01`, Ganon
`$02`, Zelda's song `$06`, the ending `$10`, level 9 `$20`, dungeon `$40`, the title `$80`) and **the sound
effects** (everything else: the square-0 tunes, the square-1 tunes, the noise effects, the DMC samples, looping
ones too, and two pieces the game plays through its song driver, the end-of-level tune `$04` and the item fanfare
`$08`), with **the low-hearts beep** (`Tune0Request` `$40`) on its own switch. With the effects off the music keeps
every voice, also the ones an effect would have taken over in the game (the owner's choice over holes).

The game's driver (`asm:Audio_Drive`, bank 0, run from `asm:Nmi_Isr` once a frame) takes the five request bytes
(`asm:SongRequest` .. `asm:Tune0Request`), runs tune 1, the noise effect, the sample, the song and tune 0, and
zeroes the requests; while a square tune plays the song keeps time but writes nothing to that square. So the
tracks are not made by sorting the machine's writes: `Tracks` runs the driver's own code again beside the
machine. A `Driver` is a private copy of the driver's RAM (zero page `$66-$6F`, `$5F0-$61F`, and
`asm:PauseState`, the one other byte it reads) run on a small 6502 of its own (zcore's CPU clocks the PPU and APU
on every access and cannot run over another bus) over the ROM's bank 0 and fixed bank:

- **the mirror** gets every request; it is the machine's driver again. Before each frame (`Tracks::prepare`,
  called by `Player` after the frame's edits) whatever byte of the driver's state the machine holds and the mirror
  does not was written by the game itself: the requests, `asm:Audio_SilenceAll` clearing `CurTune0` and
  `CurTune1`, the menu clearing `CurTune1`, `SongEnvelopeSelector`, a reset. Those writes go to every driver. The
  NMI, and with it the driver, runs at the start of a frame (zcore's frames end at vblank, `ppu.rs`
  `start_vblank`), before the game's code that writes requests, so the RAM before the frame is what the driver
  is given.
- **the music driver** gets the songs' requests; `Tune0Request` `$80` (silence) as the game does; a jingle's
  request or `Tune1Request` bit 7 runs `asm:Song_Silence` before its driver (the game replaces the song, or
  silences it before Link's death tune), so the music is silent during the fanfare as in the game and the game
  starts its song again itself. Tunes, effects and samples never reach it, so no voice is ever taken from it. It
  does get `EffectRequest` `$80` (`asm:Sample_Silence`, which stops only samples and tune 1, both always idle in
  it): skipping it put the music's writes of the frame where the game silences everything (`asm:Audio_SilenceAll`
  on a room or mode change) about 50 cycles off the game's, enough to differ from the full mix by up to 0.14 there.
- **the effects driver** gets both tunes, the effects, the samples and the two jingles; a song's request over a
  playing jingle only ends it (its squares go to volume 0 as a tune's end writes them, the triangle as a rest).
  A jingle starting takes from the game the song bytes `asm:Song_PrepPhrase` does not set (the triangle's note
  period, which the vibrato writes until the jingle's first triangle note, the repeated passage, the phrase index).
  With the beep off its requests lose bit `$40`; a beep playing when it is switched off ends at once (the writes
  of a tune 0 script's end).
- **the quiet driver** (beep off, music and effects on) gets everything but the beep: the game's sound without
  it, mixed as the console mixes (a clone of the mirror and of the game's synth when the beep goes off).

Each driver runs when the machine's did: the frame's first sound write is the driver's (`$4017 = $FF`, or
`$4015 = 0` while paused), and each copy's writes are placed as many cycles after it as its own first write. A
copy starts with the registers `asm:Nmi_Isr` leaves: X = $25 (its random-number loop), A = Y = 0. The driver reads
X once: restarting a looping background sample, `asm:Sample_Drive` jumps from `@CheckBgSample` to the
`STX DmcCounter` of a new sample, so the game sets the DMC's level to $25 there (with X = 0 the mirror differed
from the machine on 7-9 frames per 80,000 and the effects track's DMC level was wrong).
The writes after the machine driver's (the game's own: `$4015 = $0F` on unpausing, a reset's) go to every synth;
the DMC's fetched sample bytes to the effects and quiet synths (the effects driver starts the same samples at the
same frames). The music synth's DMC rests at the game synth's resting level between samples, since the console
mixes triangle and noise against it. **With everything on the sound is the machine's writes through one synth,
as before** (the console mixes its voices non-linearly, so the two tracks added up are not the mix); `Tracks`
then runs no driver unless it is `warm` (play-zelda's heard cell, so a switch is heard at once).
`Tracks::resume` (a seek, a cell that starts being heard) seeds every driver from the machine's RAM and each synth
with the voices it plays at that moment (`Synth::resume_only`); after a restore that is silence, as before.
`tf replay sound FILE [--out DIR] [--from F] [--frames N] [--check]` writes `full.wav`, `music.wav`,
`effects.wav`, `effects-no-beep.wav` and with `--check` prints the proofs below as JSON; `crates/zcore/tests/tracks.rs`
checks the mirror's writes and cycles against the machine's, the default path sample for sample, the music on
the title screen equal to the game's sound, and switching while playing.

**The proofs** (Nov 23, `tf replay sound --check` in pieces of 40,000 frames, on the corpus's whole game
`single-run-d3first-2.0.0.13-55-networks`, 159,769 frames, and `golden-d3first-51-networks`, 153,136):

| Check | Whole game | Golden |
|---|---|---|
| Nothing off = main's sound (SHA-1 of every float sample, main's own `_native` against this branch's) | equal, 127,604,986 samples | equal, 122,307,310 |
| The mirror's writes = the machine driver's, every frame it ran | 0 differ | 0 differ |
| Music copy's song state (`SONG_TIME`) = the game's, frames a song plays | 0 of 130,675 | 0 of 122,341 |
| Effects copy's tune/effect/sample state (`EFFECT_STATE`) = the game's, every frame | 0 of 159,769 | 0 of 153,136 |
| Effects copy's song state = the game's while a jingle (`$04`, `$08`) plays | 0 of 4,728 | 0 of 4,696 |
| Music track = full mix in every stretch of 5 s or more without an effect (fresh synths at its start) | 53 stretches, 28,391 frames, max difference 0.0 | 57, 28,069, 0.0 |
| Beep off: a beep left / other square-0 tunes differ | 0 / 0 of 13,572 frames | 0 / 0 of 12,555 |
| Driver reads outside its state and `PauseState`; faults | none; 0 | none; 0 |

Where the game's driver plays no effect (12 frames settled), the effects track still sounds after some effects: the
game's own tail of the tune just ended (e.g. square 1 after tune `$01`, frames 15,039-15,045, peak 0.048). Where no
song plays the effects track is the full mix (difference below 2e-12 when both synths start together; up to 0.077
from power on, the same tail at another oscillator phase, since the game's square played the music before).
Time per frame (prepare + run): the single synth about 0.45 ms, the live split (warm, three synths, three driver
runs) about 1.3 ms, of the 16.6 ms a frame lasts.

## Videos (`create-video.py`, `video.py`)

`create-video.py OUT [COLUMNSxROWS] REPLAY... [--scale N] [--sound [--no-music] [--no-sound-effects]
[--no-heart-beep] [--split-audio]] [--controller] [--thoughts] [--states-dir DIR]` films
replays as `play-zelda.py` shows them (the same `play_view.Window`, rendered offscreen without its title bar)
into `OUT`: H.264 yuv420p (CRF 18) at 39375000/655171 fps (the NES's 60.0988), with `--sound` AAC 48 kHz mono,
in the container the file name asks for (`.mp4`, `.mkv`, `.mov`); it needs `ffmpeg`. The grid defaults to 1x1;
the replays (files, or folders: their top-level `*.tfreplay` in name order) must be at least one per cell.
`video.VideoGrid` is `ReplayGrid`'s counterpart stepped one frame per `step()`: the first replays start in the
cells in order, a finished one's result stays `RESULT_PAUSE`, then the cell takes the next replay not yet
played, and when none is left it keeps its last picture and result; the film ends when every replay has played
and the last result has had its pause. `--sound` adds the sound of the middle cell (both sides odd: 3x3, 5x3),
else of the top left one; `VideoGrid.audio()` hands out each film frame's exact share of samples (silence while
that cell shows a result), so sound and picture stay together. In a grid of several cells that cell has the
yellow frame. The picture is piped to ffmpeg as it is made; the sound goes to a temporary WAV beside `OUT` and
is joined at the end. `--no-music`, `--no-sound-effects` and `--no-heart-beep` leave parts out ("Sound");
`--split-audio` writes two mono AAC tracks instead, `Music` (the default) and `Sound effects` (title and
`handler_name` set; `video.TRACK_TITLES`): mkv and mp4/mov both carry them; an editor shows two tracks, a plain
player plays the default one (the music) until another is picked. `--thoughts` draws each replay's thoughts as
play-zelda does ("Watching"). It prints a JSON summary (`out`, `frames`, `seconds`, `width`, `height`,
`replays`, `sound`, `thoughts`, `mix`, `split_audio`, `heard`, `took`); exit 1 when a replay can't be played or
ffmpeg fails, 2 on a bad command line.

## Routes: two routes, state namespaces, per-route promotion (phase X, 2.0.0.0)

`d2first` and `d3first` go through many of the same rooms with other hearts, swords and items (decisions
2026-11-19 "Two routes"). What keeps them apart:

- **The main route** is one constant, `triforce/registry.py` `MAIN_ROUTE` (`'d3first'` since 2.0.0.0, when a golden
  path on `d3first` reached the ending; `d2first` before): the default `--route` of `triforce eval-chain`, `eval-batch
  --chains` (and `scripts/experiments/r56_chains.sh`, which passes `ROUTE` only when set), `play-zelda.py`,
  `zelda-headless.py` (and its golden path) and the first route `zelda-map.py` lists. The engine's `DEFAULT_ROUTE`
  (`zelda::game_map`, `_native.DEFAULT_ROUTE`) is another thing and stays `d2first`: the route of bare start-state
  names and of a family that names no `route:`.
- **A route's start-state namespace** (routes.yaml `{states: NS, steps: [...]}`, or with `extends:`; a route
  extending another keeps its namespace; `GameMap::namespaces`, `_native.route_namespace`): its start states are
  `NS_<name>` (`d3first_3_7cs_0.state`, harvested `d3first_3_7cs_h4_7.state`) in the same `triforce/states/` (and
  `harvested/<family>/`) and the same `entry_states.json`. `d2first` has none: its files, names and manifest entries
  are as they were. `NS` is a lower-case letter, then letters, digits or `-`; a name's namespace ends at its first
  `_` followed by a level digit and `_` (`zelda::game_map::state_namespace`, `bare_state`, `namespaced_state`).
  `StateName::parse`, `_native.state_name` and `entry_states.parse_state_name` read past it; the game start
  `start` is every route's. Labels keep the namespace, so trajectories (`trajectories/<family>/d3first_3_7cs_0`),
  `by_state` keys and curriculum tracks of the two routes never collide.
- **Which route a start plays:** its namespace's (`SpecialistEnv::reset`: `GameData::state_route`, the family's
  `route:` when it is in that namespace, else the namespace's first route; a curriculum start its track's seed
  state's); a bare name the family's `route:` (None: any route with bare names; a route with a namespace is never
  chosen for a bare name, `objectives::start_candidates`); the game start the family's `route:`.
- **A bare name on a namespaced route is that route's state:** `eval-chain --route d3first --from 3_7cs_0` plays
  `d3first_3_7cs_0` (`GameMap::route_state`, `_native.route_state`; another route's name is refused), as do
  `entry_states build|path --route d3first --source 3_7cs_0`, `play-zelda.py`/`zelda-headless.py --from`.
- **Families draw both routes' states:** a relative `start_states` glob without a namespace is matched in each of
  the family's namespaces (`SpecialistConfig::resolve_start_states`; harvested states filtered alike); yaml
  `state_routes: [d3first]` trains on that route's states only. The default, for a task that names none, is the
  bare names and the states of the routes marked `default_states: true` in routes.yaml (`d3first`;
  `GameMap::default_state_routes`): the routes the families' base tasks were built for. **A route with its own
  states and no mark keeps them to the tasks that name it** (Dec 25, the 100% route's `hundred`: its tasks are
  `specialists/hundred/<family>.yaml`, each `state_routes: [hundred]`), so installing its states changes no
  other task's list of start states, file for file (`tests/test_inputs.py`), and brings no other task to need its
  tables. The sword and hearts are
  inputs: one model can serve both. A family drawing a namespace's states needs that namespace's tables where it
  uses them: `reward.heart_value` `triforce/heart_value.<NS>.json` (`python -m triforce.heart_value CHAINS...
  --route d3first` writes it), `ram_randomization.chain_hp` `triforce/chain_hp.<NS>.json` (`python -m
  triforce.chain_hp CHAINS... --route d3first`); without one it is refused with both fixes named (a table, or
  `state_routes:`). The check counts a namespace only once states of the family exist there, and it is the draws'
  (`GameData::check_draws`, an env that draws the family's start states: training, a family evaluation): loading or
  handing out the family checks only the bare names' tables (`check_config`), so the data, the state builder, the
  runner and the chain keep working while a route's states are built, before its chains can fit its tables.
- **Entry states:** `entry_states build|path --route R` names files in R's namespace; `audit` checks every state by
  its namespace's route (steps, hearts, boss rooms) and lists MISSING of the default route and of every route with
  states; `audit --route R` audits R's states only (and `--states` globs without a namespace in R's).
- **A promoted run per route, optional:** `models/<family>/promoted` stays every route's; `promoted.<route>`
  (`triforce promote FAMILY RUN --route R`) overrides it on R (`registry.promoted_run(family, root, route)`).
  Chains, evaluation batches, select-checkpoint (`--route`), play and the golden path resolve it by the route
  they play; `triforce list` shows each `route=run` and where it plays. A replay
  names the route and each model's checkpoint (`<family>/<run>/ckpt.pt`), so it records which run played.
- **A route's own runs play its part only** (round 32; decisions 2026-11-20 "A route's own runs play up to its
  cutoff"): routes.yaml `own_models_until: {waypoint: NAME}` on a route (kept by a route extending it) marks the one
  step (on no stretch) from which every family plays its default `promoted` run; before it a family with a
  `promoted.<route>` plays that one. `d3first`'s is `{waypoint: sword}`, the magic sword's cave (0:0x21, step 192 in 2.0.0.7:
  its run trained for the wood-sword rooms lost the magic-sword rooms of its family). A route without the key
  (`d2first`) plays its route runs everywhere, as before. **One place decides a step's run**: the engine names each
  step's policy (`zelda::GameMap::step_policy`, `_native.step_policy`: `family@route` before the cutoff, else
  `family`; `GameMap::own_models_until`, `_native.own_models_until`), and `registry.policy_run(key, root, route)`
  names the run of a key (`family@R`: `promoted.<R>`; `family`: `late.<route>` else `promoted` on a route with the
  key, below; else `promoted_run`). `runner.Policies` loads both runs of such a family as two policies (`family`
  and `family@route`, the same config) and the chain (`ChainEnv::route_parts`, `_native.ChainTask(policies=)`)
  plays a room by its step's key (a room off the route by the run's last step: a wrong exit stays in its part)
  when that policy is loaded, else by the family's. Every tool that plays goes through them: `eval-chain` (its
  `--checkpoint FAMILY=PATH` plays both parts, `FAMILY@ROUTE=PATH` the route's part only, refused on a route without
  the key), `eval-batch`, `play-zelda.py` and the theater's simulations, the golden path, `zelda-headless.py`;
  `select-checkpoint` selects the part its start is in (`Plan.policy`: a start before the cutoff replaces
  `FAMILY@ROUTE` only, its reference the route's run, else the default; `selection.json` `policy`). A room record
  played by a route's run says so (`policy: darknut@d3first`; absent for the family's own, so `d2first`'s records
  are as before); the chain's provenance and a replay's header list each policy with its checkpoint, and a replay's
  room events name the policy that played (a run of both parts names both runs). Training is not touched: a round
  trains one run, and which states a route's run draws is its yaml's `state_routes`.
- **A late run per route, optional** (round 38): on a route with `own_models_until`, a family's
  `models/<family>/late.<route>` (`triforce promote FAMILY RUN --route R --late`, `python -m triforce.registry
  promote ... --late`; refused on a route without the key) names the run its family key plays there, the steps from
  the cutoff on, over `promoted`. Its own part (`family@route`: `promoted.<route>`, else `promoted`, which a family
  with only a late run then loads as that part so the late run never reaches the steps before the cutoff) and every
  other route (`d2first` keeps `promoted`) are unchanged; `registry.policy_run` decides it, so chains, evaluation
  batches, select-checkpoint, play, the golden path, `room-stats`, the lab bench (`--team` and `speed` on the
  manifest's route) and the lab teachers (on `--state-route`) follow. The name is not `promoted.*`, so
  `route_promotions` never takes it for a route's run; `registry.late_promotions` reads them, `triforce list` shows
  `late.<route>=run (steps N-end, from ...)` and `python -m triforce.registry list` marks the run `late on <route>`.
  No late pointer: the family key plays `promoted`, as before.
- **Segments and scopes per route:** `eval_batch.ROUTE_SEGMENTS[route]` (segments, arrival targets, milestones;
  start states by bare name) and `room_stats.ROUTE_SCOPES[route]` (the room-stats scopes; `room-stats` takes the
  route from the chain files). `d2first`'s are the tables of before, unchanged; `d3first`'s (`D3FIRST_SEGMENTS`,
  `D3FIRST_SCOPES`) follow its order. A route without a table is measured by `--chain` entries or `--segments`.
- **Shared definitions:** what both routes play alike (every dungeon's inside but Dungeon 3's way in, and the legs
  after Dungeon 3 and after Dungeon 7) is written once in routes.yaml's top-level `blocks:` (name -> a list of steps
  and stretches) and spliced into a route's list by an element `{include: NAME}` (`zelda::game_map` `parse_element`;
  a block holds no include, every block is included somewhere). The steps are the route's own once spliced (numbers,
  visits, stretches, reserves follow the route's list), so a change to a block reaches both routes; `d2first`'s steps
  are pinned field for field by `tests/fixtures/d2first_steps.json`. A route's own reserves before a block hold in
  it until a step of the block sets one.
- **A route's own rooms:** a game.yaml room entry with `routes: [NAME, ...]` is the room as those routes play it:
  over the shared entry of the room its keys replace the shared ones and its `exits:` are added by key; without one
  it is a room only they have (`zelda::game_map` `parse_rooms`). Each such route plays its own map (the shared rooms
  with its own over them, `GameMap::route_map`; its steps are checked against it); the others play the shared map,
  so what one route learns of a room changes nothing another plays. The env sets its session's map for the
  episode's route (`Session::set_map`, at reset from the start state's route and at every episode's start), the
  chain for its route; the state builder and the tools by `_native.Game(route=)`, `game_rooms(route)` and
  `specialist_for(room, route)`. A family's rooms are the rooms any route tags with it (`GameMap::played_maps`).

No model input changes: no COMPAT bump for any of this (2.0.0.0 is the owner's MAJOR for `d3first`).

## Entry states (`entry_states.py`)

Start states are `TFZSTATE` files (version 6 as shipped; the next walk writes version 7, "State files") in `triforce/states/` (`paths.STATES_DIR`, `$TRIFORCE_STATES_DIR`), listed in
`triforce/states/entry_states.json`. `python -m triforce.entry_states start` writes `start.state` from the base
movie `corpus/movies/power_on_to_start.tfmovie` at its first controllable frame; `build [--chains 0,1,2]
[--start-step N --source STATE] [--attempts N] [--skip-fights L:0xRR:ENTRY,...]` follows the route (round 24:
`--skip-fights` crosses those steps' rooms with every monster put into its death sparkle, the game's own kill, and
marks the states after it `fight_skipped` in the manifest: placeholders for a fight beyond the explorer, to be
replaced by harvested ones (round 24's 48 after the Olive Garden were: `eval-chain --harvest` sources, `build
--start-step` from them, the source's hearts refilled by `write_entry_state`); a step's skipped key is not required
and a refused treasure taken fails the crossing);
`path --source STATE --rooms 1:0x33,... [--chain C]
[--route R]` enters off-route rooms in order. `start`, `build` and `path` write into a staging directory (`--out`,
default `target/entry-states/<yymmdd-HHMMSS>`), merging each file's manifest entry into `<out>/entry_states.json`
(atomically) as soon as the file is written, and exit 1 when a crossing failed; `install DIR [--partial]` copies a
finished build into the states dir and merges its manifest. `audit [--dir DIR | --specialist S | --states GLOB]`
checks start states against the owner's rules and exits 1 on any flag: NAME, MISNAMED, ENTRY, POST-ENTRY, SHORT, HEARTS,
HP, OFFROUTE, BOSS-ENTRY, UNWALKED, PENDING-WALK, RETIRED and, for a whole directory, MISSING, WALK-RECORD and ORPHAN
(meanings in the module docstring). All use `Game`, `Explorer` and `AcceptSpec` from `triforce._native`.

**The real walk** (round 44, the owner, Nov 25: "We should only need 1 save state per 'door/entry' to a room", "The
layout that spawns should be real, not fake", "We should never train on an un-real state"). A route with its own start
states (`d3first`) has ONE state per door (chain 0, `route_chains`), every one from a single walk of the whole route
from console power on: `walk --route d3first [--delay 16610] [--attempts 6]` boots (`Game.boot('LINK', delay)`, inputs
alone; the delay is the corpus golden's), then plays each step from the carried machine with no redraw, no fresh room
and no refill: the explorer (`Explorer(exact_starts=True)`, a reset that loads the machine as saved) finds the step's
objective-correct exit with the kills routes.yaml `clear:` names and no more (`explore::KillSpec`: `false` no kill,
`true` every monster dead on the last frame in the room, `N` exactly N) and the route's keys (`step_accept`, as
`build`'s crossings: the room's key taken where the step takes it, no key spent but on the direct door out; 2.0.2.0's
walk: a way opening 4:0x31's N key door on the W->E crossing had left 7 Dungeon 4 states a key below the ledger),
keeping an unhurt path when an attempt finds one; a fight it cannot end is ended by `sparkle_fight` (the game's death
of each monster, ObjMetastate `$10`, plus
the two counters asm:Damage_KillMonster steps for a sword kill; a Zol or Vire the sword splits is first split the
game's way, its state set to 1 as by a weak hit, and its uncounted children sparkled); a room still not passed (a boss
the sparkle cannot end, Gleeok, whose heads are cut, not killed) is played by the explorer once more from the same
machine with only Link's hearts filled (`filled_source`, `how: explorer, hearts filled`: the lead, Nov 25, "the walk
only has to be a real game, not a typical one"); the replay of the path from the same machine gives the next door's
pre-entry frame.
Each door is kept as `<out>/carry/<name>` (the next step's source) and written as `<out>/<name>` with Link's hearts
filled to his containers (the one write: the walk arrives hurt as runs do, the file holds the valid upper end, and a
reset draws hp anyway). A stretch's plain way is a branch walked from the door where the ways part. After Dungeon 1
(the power-on walk covers Dungeons 3, 4 and 1) the route is walked in segments side by side (the lead, Nov 25: what a
door's state gives training past a reset's draws is the progress, the overworld's flags and the walked dungeon's
memory, and none of a dungeon's memory reaches
the next): each leg and the dungeon after it from the dungeon exit before it (0_37c_v2, 0_3cc, 0_0bc, 0_42c, 0_22c,
0_6dc), its first machine that door's earlier state checked against the route and set to it
(`scripts/experiments/r44_segments.py start`: containers, triforce, items, the key ledger (no maps or compasses, which
no step aims for: walk58, they hold what play gave), the
overworld's taken, secret and kill bits, the next dungeon's room flags 0, and `$524`/`$525`/`$52A`/`$50`/`$627`/
`$621-$626` from the real runs' next arrival at that screen) and `walk --segment <its checks>`. A step the explorer
does not find a way through is given its actions, `walk --script STEP=FILE` (`play_script`: the machine loaded
exactly, the actions through `Game.act`, the pre-entry frame captured; no more kills than `clear:` allows; `how:
script`, the actions kept): 9x61's block clip past its Patra (round 44, `scripts/experiments/r44_clip61.py`). `<out>/walk.json`
records each walk (`walks[<id>]`: the power-on or the segment's start and checks, the commit, the command, each
resumption) and per door its walk, `door_facts` (the spawn cycle, edge cell, chase state, dividers, drop cycle,
help-drop counters, kills since the last hit, room history, banked kills, hearts carried, inventory) and the file's
sha256; `install` merges it into `triforce/states/<ns>_walk.json` (the start rule takes each door's `spawn_cycle` as
the route's planned value, round 43) and, unless `--partial`, removes the namespace's states no walk in it made. The
audit's UNWALKED flags a namespaced state its record does not list with these bytes, WALK-RECORD a walk with no
commit or start; `build` and `path` refuse the route.
**A route that changed after its walk** (2.0.3.0: `d3first` lost the red ring's stretch and 0x47's heart while no walk
could run): `entry_states.pending_walk(route)` names the doors that wait for the next walk, from the record alone: a
door whose record numbers another step than the route now gives its name was walked on the route before the change
(`rebuild`: its Link is the old route's), as is one walked to another exit than its step has now (each door records
its `exit`; `WALKED_EXITS` for records before that), a name that is no step any more is `retired`. The audit flags
them PENDING-WALK and RETIRED and nothing else on them, `triforce.inputs.check_task` refuses a task that would start
from one (a training draws no track of a door that is no seed of its task); `$TRIFORCE_ALLOW_PENDING_WALK=1`
overrides it (the suites), and the next walk's `install` (a segment's too) drops
the retired doors from the record, the states and the manifest. `docs/routes/d3first.md` "2.0.3.0: without the red
ring" lists them and the walk.
What the walk holds that a real run would not: full hearts in each file (a run is hurt); the explorer's way through
each room (the spot and frame Link leaves by, hence the random phase, the chase state and the overworld's edge cells
and `$524`, which depend on where Link crosses each screen edge); bombs used only where a room needs them
(`step_config`), none as a weapon in the fights a run may bomb.

`build` follows route steps; `path` accepts explicit off-route destinations. `build` and `path` use `cross_room`: arriving
in the target is insufficient when the source room declares a key. The source room's persistent item-taken
flag must be set in the same level. Carried keys must retain the source inventory plus its newly required key,
minus the cost of the direct target door if initially locked; opening an unrelated side door is not an allowed
cost. Discovery and exact replay both enforce these requirements before returning captured pre-entry bytes.
This preserves intended off-route traversal without accepting premature key-room exits or depleted inventory.
`step_config` turns bombs on only in `requires_bombs` rooms and masks them everywhere else. Route changes still require rebuilding and auditing
downstream inventories and refreshing affected curriculum snapshots; old filenames alone do not prove progress.

**State names** (round 24). A start state is `<level>_<room><side>[_v<visit>]_<chain>.state`: `room` two lower-case
hex digits, `side` the routes.yaml entry (`n`/`s`/`e`/`w`; `c` out of a cave, cellar or dungeon stairs; `r` set down by
the whirlwind, round 26; `cave` a cave or cellar interior, entered from S), `chain` 0-2 (`d2first`; one state per door,
chain 0, on a route with its own start states, round 44). `visit` is the route's visit
to that room from that side (`zelda::game_map::route_visits`, `GameMap.visits`, the `visit` of
`_native.route_steps()`): 1 + the earlier steps entering the room from that side, not counting the other way of the
step's own stretch (its `parts` step is the same visit on the other way: `0_55n` for both), a step right after one
entering the room the same way (another target of the same visit: clips-gauntlet), nor (round 26) the plain way's
step of an earlier stretch whose clip way enters the room that way too (a run takes one of them: `d7`'s 0x55 from N
is `0_55n_v2`). The first visit has no `_v` field, so every name from before round 24 is its
first visit and stays valid; a later one is `_v2`, `_v3`, ... without leading zeros (`0_1be_v2_0`, the leg to
Dungeon 5 entering 0x1b from E again; `5_07cave_v2_1`, Dungeon 5's tunnel cellar from the 0x06 side). The number
changes only when a step entering the same room from the same side is added earlier on the route, never with the
step numbers. A family's room glob `<level>_<room>*_[0-9]` takes every visit; trajectory directories, `by_state`
keys and the GUI's labels carry the name as it is. One implementation per language reads them:
`env::start_states::StateName` (Rust; `_native.state_name(name)` gives Python its `(level, room, in_cave, entry,
visit)`, used by `runner` `--from` and `room_stats`), `entry_states.parse_state_name` (the audit's NAME rule, chain
0-2) and `zelda-map.py`'s picture choice; `entry_states.state_stem` and `StateName::stem` make them.

A state finds its step by its name: the step of the route (of every route without one) entering its room from its
side with its visit (any visit when the route has none such), then with Link's progress (`StepProgress`), then on the
clips switch's way (`objectives::start_route`, `start_clips`; the chain's `--from`, `chain.rs` `start_step`,
`runner._start_step`, `room_stats.state_step`). In play a room entry picks its step by entry and progress, the
first at or after the current step (`route_step_at`), so a later visit whose progress equals an earlier one's (the
tunnel cellar before the recorder is progress) still follows the route. The audit takes a manifest's `route_step`
first, else the name's step (`RouteIndex.by_name`). `build` names each step's file by its visit; `path` walks on from
its source's step (its manifest's) and names each room by the next step entering it that way after the previous one
(`route_step_index(..., after=)`). A cellar's entry is always `S` (`route_entry`); the two visits of a tunnel cellar
are told apart by the visit, which is which ladder Link came down on that route.

**Hearts along a way.** HEARTS expects 3 + one per heart-container room before the step **on the way the step is
on** (`RouteIndex.hearts`): a stretch lists its clip way before its plain way, so a plain-way step counts the shared
steps and the plain way's (the leg's coast-heart has 0x5f on both ways: 8 hearts up to it on either way, 9 after),
a clip-way or shared step the shared steps and the clip way's.

## Draft routes, the dungeon probe and a level's rooms from the ROM (`draft_routes.py`, `probe.py`, `scripts/level_rooms.py`)

For planning a part of the game before any of it is built (Nov 13; `docs/routes/first-quest.md`).

- **`scripts/level_rooms.py LEVEL... [--append-to triforce/game.yaml]`** writes a dungeon's `game.yaml` rooms from
  the ROM's level data as `zelda-asm/tools/romdata.py` decodes it: exits from the door types toward the level's
  own rooms (`locked`, `bomb_walls`, `shutter: true` on the side that is a shutter), the stairs' cellar as the
  `cave` exit, monsters, the room item, `trigger`, push blocks, `dark`. A treasure cellar is an in-cave room with
  `N` up to its room; a tunnel cellar has `W` (the left ladder) and `E` (the right ladder) to the two rooms it
  joins, each of which has a `cave` exit to it. Levels 5-9 were written by it. `_native.game_rooms()` returns each
  room's `exits` with their kind, its `trigger` and `dark` (for display: nothing plays by `shutter`, `trigger` or
  `dark`).
- **`triforce/probe.py`** (`Probe(states_dir)`): `enter_level(n)` loads `start.state`, sets the room id to the
  level's overworld entrance and walks Link into 0x77's cave mouth, so the game loads level n and he stands in its
  start room; `enter_room(level, room[, entry])` leaves the room on screen through an open doorway with the room id
  set to the target's neighbour (whose door type is opened in the level block's RAM copy first), so the game
  scrolls into the target and draws it; a hop through another room turns Link when the start room has no open door
  on the needed side. `playfield(level, room)` is the room's picture, lit, monsters out. `door_type` / `doors` read
  the level block in RAM. `tests/test_draft_routes.py` holds every `game.yaml` dungeon door (levels 1-9) against
  it. It writes RAM: it is for looking and checking, never for play.
- **`triforce/draft_routes.yaml`, `draft_routes.py`:** a draft is `{extends: <routes.yaml route>, steps}`; a step
  is a routes.yaml step plus `note`, `leg`, `wrap: true` (a screen wrap in the room; required to leave through a
  `game.yaml` wrap exit), `takes` (what an overworld cave gives), `exit: recorder` / `entry: recorder` (the
  whirlwind) and `exit: end`. `steps(name)` returns `route_steps`-shaped dicts, `problems(steps)` checks them
  against `game.yaml` (the room exists, the exit is one of its exits and leads into the next step's room from the
  side that step says). Only `zelda-map.py` reads drafts. None is shipped today: `first-quest` moved into
  `routes.yaml` part by part (rounds 24-29) until `d2first` reached the end of the game, and the 100% route's draft
  the same way (Dec 22-25) until it was whole as the route `hundred`.
- **`zelda-map.py`** draws a draft like a route (`--route NAME`, the Route selector), a wrap step dashed, the
  whirlwind as a dotted curve, a tunnel as a link between its two rooms; door marks on every dungeon level (open,
  key door, bomb wall, shutter on its side, stairs with what the cellar holds or where the tunnel leads); the
  Labels overlay (each room's id, flags, monsters, treasure and the selected route's notes); dungeon rooms without
  a savestate are pictured through the probe.

## What plays a frame (`crates/zcore/src/units.rs`, `crates/units`; Dec 25)

A **unit** is a Rust function that does the work of a straight run of the game's own instructions, with their exact cycles.
There are 4,309, generated from the ROM's bytes and the disassembly's labels and committed. `Bus::finish_frame` runs units
while the interrupt inputs are quiet, no DMA waits and the unit's longest way ends before the next deadline of the sound
unit or the picture chip (`Bus::quiet_cycles`); the interpreter plays everything else, one instruction at least after every
run of units. The machine after a frame is the interpreter's, every byte and cycle, so states, replays and digests do not
depend on it.

| `TRIFORCE_ZCORE_UNITS` | `zcore::Engine` | |
|---|---|---|
| unset, `1` | `Units` | The units, and the interpreter where they hand over |
| `0` | `Interpreter` | The interpreter alone: the fallback |
| `check` | `Check` | Both from the same state every frame; the first difference panics and names the unit |

It is kept true by a test of every unit beside the interpreter, by the committed goldens on both engines, and by whole
games in `check` once a version. The design, the rules of a hand-over, the picture chip's shortcuts and what to do when
zcore changes: `docs/units.md`. What it costs and gains: `docs/performance.md`, "zcore speed (Dec 25)".

## The console's timing (`crates/zcore/src/timing.rs`; Dec 25)

A console has one of two timings, a property of the `ZCore` like its engine and never of its `MachineState`: a state of
either plays on in either. `V2` is made so that a run recorded here plays on MesenCE 2.2.1, the emulator speedrunners
use, as the plain movie it is (`tf replay to-mmo`).

| `TRIFORCE_ZCORE_TIMING` | `zcore::Timing` | |
|---|---|---|
| `1` | `V1` | TetaNES' start and rules: every run recorded before replay version 9, and to 2.0.6.1 |
| unset, `2` | `V2` | Mesen's start, and the rules in which `V1` differs from it. The default since 2.1.0.0 |

- **The start:** the picture stands five dots further at the first instruction; the first pre-render line is whole and the
  second a dot short, where `V1` has it the other way; the sample timer ticks two CPU cycles sooner.
- **The rules,** all about the sample channel (DMC): a byte that comes after an output cycle ended waits for the end of the
  next; a fetch that holds up a read of `$4000-$401F` reads the register its own address names too, so a sample at `$xx16`
  costs no button and one at `$xx17` costs the other pad one; a channel switched off stops two or three cycles later; an
  output cycle that ends while a channel starts asks for nothing. And one rule that is Mesen's and not the chip's: the
  sprite 0 flag falls one dot early.
- **One rule is a switch of its own, off:** `Dmc::RELOAD_TAKES_NEW_RATE`. When the game writes a sample's rate (`$4010`) in
  the very cycle the sample timer reloads, a console takes the new rate (AccuracyCoin, "DMC Reload Timing") and MesenCE
  2.2.1 the old one. `V2` does as Mesen while it is off. Four games in five meet it, about twice each. With the
  console's rule 150 of 264 won `V2` games, played as plain movies, no longer reach Zelda; so runs recorded with it on
  would no longer play on Mesen, and turning it is a new timing with a name of its own.
- **Replays** name it (META `timing`; none: `V1`) and `Player::open` powers on that console. `stitch` refuses two that
  differ. `ZCore::power_on_as` picks it for one console, `ZCore::power_on` takes the process's; a manifest names it.
- **Power-on idle states** are walked on the console they are for: `power_on/` for `V1`, `power_on_v2/` for `V2`. Without
  the files a run idles from power on.
- **What was measured** (Dec 25): at `V1` the record plays as before in all 135,926 frames. A whole game as a plain movie
  is the same on `V2` and MesenCE 2.2.1, lag frame for lag frame. 2.0.6.0 wins as often on either: 882 and 880 of the
  same 1,000 seeds.

**How 2.1.0.0 switches to `V2`** (from Dec 26), and what a later change of the default asks for again:

1. `Timing::default` names it: every console a process powers on is one, in training, chains, play and recordings.
2. The power-on idle states: `python -m triforce.entry_states idle` wrote the 65 files of `power_on_v2/`.
3. The start states: both walks anew, `d3first`'s and the 100% route's, each from power on, for the rule that a route's
   states come from one real walk (`d3first`'s is done; the 100% route's is **to do**, the
   installed one is `V1`'s). Harvested states and tracks can stay as starts: a state holds no timing.
   A state file doesn't say which console walked it; the walk's record does (`timing`; none: `V1`), a walk is not
   resumed on the other, and doors of two timings are not installed side by side.
4. The committed goldens (`corpus/golden/`) and the pinned digests of tests that power on: written anew, once, in the
   commit that turned the default. A TFMOVIE names no timing and plays on the process's console: each corpus movie was
   looked at on `V2` (`scripts/experiments/timing_movies.py`: all 84 play the game they played on `V1`: of 1,226,472 frames 18 end with another byte in RAM, none a
   movie's last, and every movie ends on the same RAM).
5. Tests that mean one timing name it; the others follow the default.
6. Runs in flight: a chain, a relay begun on one timing is finished on it. `eval-chain --append`, `relay go` and
   `relay harvest` refuse the other (a set or relay that names none is of `V1`), `stitch` too.
7. Nothing for old recordings: a replay of version 8 or older, or one that names `V1`, plays on a `V1` console. That needs
   `V1`'s code for as long as they are to play. A tool that plays a game's recorded actions
   again through today's env (`visit_index demos`, `demo_rewrite`) does it on the replay's console too (`Env(timing=...)`).
8. The networks needed no training for it.

The evidence for each rule, and where the chips and Mesen disagree: `~/zelda/movie-check.md`, "The Mesen difference,
explained".

## Emulator verification (`tf`, `corpus/`)

`cargo run --release -p triforce-tools --bin tf -- <command>` (`--rom` defaults to `$TRIFORCE_ROM`, else
`roms/zelda.nes`); every command runs zcore. `movie {script,random,info,rebase}` records/inspects `TFMOVIE` files
(scripts in `corpus/scripts/`, movies in `corpus/movies/`, `corpus/manifest.toml`); `ladder-golden [--short] -o DIR`
writes `TFGOLDEN` digests of all 11 domains per frame and `ladder-diff [DIR]` replays each golden's movie and reports
the first diverging frame and domains (no DIR: the committed `corpus/golden/` of the seven `short` movies); this
self-diff is zcore's regression suite (README, "Emulator regression suite"). The first timing keeps its own seven
(`corpus/golden_v1/`, `TRIFORCE_ZCORE_TIMING=1 tf ladder-diff corpus/golden_v1`). **What ties the second to something
outside zcore** is `corpus/replays/v9-mesen-2682.tfreplay`: the buttons of a whole uncheated game of 2.0.6.0 (seed
2682) recorded on `V2`, which MesenCE 2.2.1 played from power on beside it: 1,202 lag frames at the same places, Link
beside Zelda at frame 121,718 on both, the game's memory the same but in 9 frames where a byte was changing at the
moment of looking (`~/zelda/research/movie-check/v2/mesen-proof.txt`, 22 such runs). A test holds the lag frames and
the end (`a_whole_game_lags_and_ends_as_on_mesen`); they are Mesen's numbers, never to be written anew. `trace MOVIE --frame K [--count N]`
prints every instruction of records K..K+N-1 for diffing two builds; `corpus {sync,check}` rebuilds the manifest
and checks its frame counts, the 1M-frame total and the presence of a `power-on-to-d2` movie; `bench` reports
frames/s with render on and off.

## Backups (`/backup/triforce`; `scripts/archive_replays.py`, `scripts/backup_models.py`, `scripts/tidy_worktrees.sh`)

`/backup/triforce` (its own disk, at least 2 TB kept free) is an archive organised by version, not a copy of
checkouts; `/backup/triforce/README.md` documents it and `INDEX.md` there lists what it holds.

- **Runs once, by content.** `backup_models.py store MODELS_DIR --source <date>_<branch>` keeps every run dir (a
  directory with `ckpt.pt`) at `models/runs/<path under models/>`; a later run of the same path with another
  checkpoint becomes `<path>@<sha1[:8]>`. Identical files are hard links to one copy (`models/files.tsv`), so a
  checkout that holds main's 1,700 runs again costs nothing. `models/runs.jsonl` lists each run dir: checkpoint SHA-1,
  `version`, size and every `<source>:<path>` it was found as. Whatever else a checkout's `models/` held (pointer
  files, chain records, evidence) goes to `models/sources/<source>/` with `runs.txt` (its run paths -> kept dirs).
- **A team per version.** `models/teams/<version>.json`: per route, each provenance key (`<family>@<route>`: the
  family's `promoted.<route>`; a bare family: its `late.<route>` or `promoted`) -> run, checkpoint SHA-1, play hash,
  act mode, and for hit-head networks the hit network and base policy they were built from; the one-network
  students a version's golden or single runs played; how it was established and how sure. `backup_models.py manifest
  VERSION CHAIN.meta.json` writes one from a chain's provenance (at a landing); the teams before Nov 23 were
  reconstructed from chain `.meta.json` files and replay METAs, preferring main's records made with the version's code
  at or just before its tag. `backup_models.py team VERSION DIR` rebuilds a models dir that plays that team (runs
  copied out, `promoted` / `promoted.<route>` written: a bare key plays where `late.<route>` did), for `--models-dir`
  in a worktree of the version's tag; it refuses when a network's SHA-1 is not kept. `backup_models.py index`
  rewrites `INDEX.md`, whose table says for which versions that works.
- **Replays by version and kind.** `archive_replays.py` keeps golden and single runs as one `.tfreplay.bz2` each in
  `replays/<version>/{golden,single-run}/` and segments in `replays/<version>/chain/<checkout>_<dir>.7z`, one 7z per
  directory they came from; `--kind K [--label L]` keeps files under `replays/<version>/K/` only (the 250-run test's
  best, worst and stuck runs: `--kind runs-250`). `replays/index.jsonl` records each replay's SHA-1, META summary,
  path (and 7z member) and where it was found. The repository's `replays/` holds golden and single runs as plain
  `.tfreplay` files (the owner, Nov 23: compressed replays under `~/git` are hard to watch).
- **Worktree data.** `tidy_worktrees.sh NAME...` archives a finished worktree's replays, stores its `models/`, copies
  `target/`, `runs/` and `logs/` (no build output) to `worktree-data/<date>_<branch>/` (the branch's last commit
  day), removes the worktree and rewrites `INDEX.md`.

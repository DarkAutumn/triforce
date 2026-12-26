# Reward play: the owner plays, training's rewards are shown (`reward-play.py`)

The owner, Dec 19: "the emu zelda should let me play the game with the rewards of playing displayed. Both in
aggregate and live. While recording replays. [...] The whole point of this is to find weird spots where we reward
in ways that are counter to our goals. [...] This should do full rewards, like even checking if we spoil bombs."
And on the mapping: "treat movement in a direction as the nearest move. A quick turn [...] could be a wait. A move
that's 18 frames W then an attack north would be a move W 16 frame, attack north [...] The point isn't to perfectly
map my input to actions, it's to show what the reward would be for the nearest action. It's ok to be fuzzy but
close/accurate as possible, since we are hunting for problems." From power on the name is set on the command line
(`--name`, LINK by default), never typed.

    uv run reward-play.py                         # d2first from console power on, as LINK
    uv run reward-play.py --route d3first --name ZORA
    uv run reward-play.py --state ~/triforce-review/played/rp_3x59_frame81234_261219-101502.state
    uv run reward-play.py 3 59 --route d3first    # the route's start state for Dungeon 3's 0x59
    uv run reward-play.py --replay ~/triforce-review/played/rp_d2first_LINK_261219-101502.tfreplay   # playback

## How to use it (the owner)

- **Start**: `uv run reward-play.py` (d2first from power on as LINK; `--name NAME`, `--route d3first`, `--state FILE`,
  `LEVEL ROOM`, `--no-music`). The game opens paused on the first screen; any game button starts it. Play when the
  machine is not busy training: under load the game's frames wait for the CPU (§6, "Frames on time").
- **Keys** (the PS5 pad as in emu-zelda): arrows, Z = B, X = A, Enter = Start, Shift = Select; **P** pause; **W**
  mark a weird reward here (the game pauses and asks for a note); **M** music off and on (the low-hearts beep goes with
  it; the sound effects always stay; `--no-music` starts that way); **H** the low-hearts beep alone; **S** save the
  replay and its summary; **F5** save a state, **F9** load the last one; **-** / **+** the speed (sound only near 60
  fps). Pad: Create = pause, triangle = mark, square = save, L1 = state, R1 = load it. Closing the window saves first.
- **Files** in `~/triforce-review/played/`: `rp_<route>_<name>_<time>.tfreplay` (plays in `play-zelda.py`, and in
  `reward-play.py --replay FILE` with the panels), `.summary.json` and `.md` beside it (totals by term, per route
  step, per room visit, the marks), every mark also in `marks.md`, states `rp_<room>_frame<N>_<time>.state` (+`.json`).
- **The panels**: *Now*: the room, the route step (room, entry->exit, the way), the family and its episode, hearts and
  what the next half heart lost costs (the heart price, plus the flat lost-health penalty), the objective and its
  targets. *The step*: the action your frames were read as, its frames, how it was read (**exact**: your inputs were
  the action's own, so it is training's step; **near**: scored from your frames under that label; **masked**: the
  network couldn't take it here; **inside**: the episode restarted mid-room, no training start looks like this),
  what it paid, and what the network would be paid for that action played its own way from the same spot. Under it
  each term, paid and as the network. *Tabs*: the log (newest first), the session's terms, route steps, room visits,
  marks. *Timeline*: the running total (a white line) and each step's total as a bar. **Colours** everywhere (the
  cards, the log, the totals, the bars): below zero **red**, always; above zero **blue**; **+1.0 or more gold** (very
  good: a room's success, a new room, a kill's credit); exactly zero the text's own colour. No purple, no green.
- **What is approximate** (§4-5): your frames are cut and labelled as the nearest action: a hold longer than 32
  frames, two walks the same way, or two waits in a row are one or more steps by the tool's cut, not the network's;
  an 18-frame walk is paid its 18 frames under MOVE 16 (no term reads the length; "as the network" pays the 16). The
  executor's own macros (the attack's closed-loop turn, the item screen's B selection, clips, the dock warp, Ganon's
  opening walk) are your own presses here. The game is yours: training's cheated keys, rupees and on-demand bombs are
  never written, only named ("training grants: key"). Each episode starts where you stand (no random start draw).
  On d2first the tasks are a hybrid (d2first rooms and endings, d3first rules and reward) and the heart table is
  d2first's older fit.

## 1. The one rule: no second implementation of rewards

Training pays a step in `SpecialistEnv::step_as`: the session plays an action (`Session::act`: the executor's
frames, then `Change::new`: the hit log, the credit ledger's settlement, the 2.0.6.0 swing-step spoil judgement
(`Change::relook`) and the look-ahead's predictions), then the env scores that `Change` (cheats, `attach`, linger,
the aimless score, `score_step` with the critic and the end conditions, the terms outside the critic, and the
look-ahead's prices, `price_predictions`).

Reward play runs **that env** on the game the owner plays. Nothing is copied:

- `SpecialistEnv::step_as` is cut in two with no change of behaviour: `Session::act` and the rest,
  `SpecialistEnv::finish_step(action, change, sim)`. `SpecialistEnv::step_played(action, option)` is the one new
  entry: its `Change` comes from `Session::close_played` instead of `Session::act`, and `finish_step` scores it.
- `Session::act` is cut the same way: the executor's run, then `Session::finish_option` (the step and frame counts,
  the new state, the cave-mouth flag, the mask, the open clip, `Change::new`). `close_played` calls the same
  `finish_option` with an `OptionResult` built from the frames the owner played.
- So every term (the critic's, the heart price, the split price, the look-ahead's bomb and beam credit and its
  take-back, the swing-step spoil charge, `penalty-aimless` and the other terms outside the critic) is computed by
  the code training runs, on a `Change` built by the code training builds it with.
- The one display-only copy: the panel's heart price (the term a half heart lost *now* would pay) is
  `add_heart_value`'s arithmetic on the same table and settings; the paid terms never use it.

The env, the critic and the executor behave as before for every existing caller (the env and zelda suites run
through the cut paths); the new entries are used by reward play alone, and the natural-items switch and the kept
option (below) are off unless asked for.

## 2. One live machine, never rewound; a shadow for the network's play

The owner plays the env's own machine (`SpecialistEnv<PoolNes<ZCore>>`, recording as `LiveGame` records): each
frame he presses is `Session::play_frame` (one real frame through `Machine::step_pads`: the hit log, the watch, the
recorder, the picture), so the scorer is never out of step with the game. Between frames, when a step closes, the
env scores it (`step_played`). **The live env is never rewound**: a restore of an earlier mark would cut the
recording back (`PoolNes::restore` truncates to the mark, or drops the recording when the mark is gone).

A **shadow** env of the same task over a second machine with no recording and no picture plays each step's labelled
action from the step's start (`shadow.load` of the live env's `save()` at the step's first frame, then
`shadow.step(label)` with the input log on): the network's own path. It gives:

- **exact**: its inputs are his, frame for frame (and no item screen came before the step). The live step is then
  scored with the executor's own `OptionResult` (`Session::set_keep_option`, the shadow's), so the live `Change` is
  the one training builds; the two steps' terms are compared and a difference is shown as `mismatch` (a bug).
- **as the network**: on a step that is not exact, what the network would be paid for that action there (its frames,
  total and terms), and **same end** when its machine ends where his does (RAM, the controller bytes left out).

**Nothing the env writes reaches his game.** Training's cheated items (a key on need at a locked route door, a
shop's rupees, an on-demand bomb or arrow; `zelda::cheats`) are RAM writes. Reward play runs the ledger *natural*
(`EnvOptions::natural_items`, `CheatLedger::set_natural`): it counts what he uses and grants nothing; where training
would have granted, the step says so (`would_grant`: "training grants: key").

The picture and the sound: the look-ahead restores the live core between frames (`ZCore::restore` drops the frame
and the sound), so the window takes its picture after each frame and runs the sound around the frame alone
(`RewardPlay::close_before`, the sound's prepare, `RewardPlay::play`, the sound's run). Pause is the window's (no frame
is played), never `EnvControl`'s.

## 3. Episodes: as training cuts them

Each room is played by the family `routes.yaml` tags it with on the chosen route
(`GameData::route_specialist_for`). An **episode** is that family's training env started where Link stands
(`SpecialistEnv::restore_inside` of the live machine: no randomization; the session's step and frame counts zeroed
as a reset has them, so a task's `max_steps` counts this episode's steps). A new one starts:

- when the env says the episode ended (its end conditions: an exit, a death, a stall cutoff), at Link's next
  controllable frame in play;
- when Link enters a room of another family (as a chain cuts a run);
- after a savestate is loaded, or a start from a state.

Changing family rebuilds the env (and the shadow) around the same machine (`into_parts`, `Session::into_nes`); the
new session gets the picture back (`set_render`), the full look-ahead (`EnvOptions` default), and the restore gives it
the watch, the route's map and the objectives.

**The route step** carries from episode to episode (`context()`); at each start it is kept if its room is Link's,
else the first step at or after it in Link's room, else the first anywhere; a start off the route shows "off route".
**A restart inside a room** (a stall ending, a family's change, a savestate inside the room) keeps the room's entry
facts (the bag's bombs and the item-taken flag as he came in: `restore_inside`'s `entry`, which a curriculum start
past its first point gets too); its steps are flagged `inside` until the next room entry: no training episode starts
there. A savestate's sidecar keeps its route step and entry facts.

Frames with no episode (the title, the file select, the continue screen, a room no family plays) are counted and
shown as "unscored", never paid. An error from the env ends the episode (shown, the step unscored); the next frame
starts another.

**The task each family scores with** (2.0.6.0's reward settings):

| Route | Config |
|---|---|
| `d3first` | `specialists/d3first/<family>.yaml`, the task 2.0.6.0's stage 1 trains on, as the lab loads it (`lab.collect.task_yaml`): rooms, endings, reward, items, clips, budgets all training's |
| `d2first` | `GameData::chain_specialist(family, "d3first", trained=true)`: the family's own d2first task (`specialists/<family>.yaml`: its rooms, success and endings) with the d3first task's `obs`, `items`, `clips`, `reward`, `max_steps`, `no_progress_steps`, `one_room` (`TRAINED_FROM_ROUTE_TASK`: what a chain gives a d3first network on d2first). A hybrid no network trained on: the panel says so. The route's objective and targets are d2first's |

The heart price reads the route's own table (`GameData::heart_values_for`): `heart_value.d3first.json` on d3first,
`heart_value.json` on d2first (the d2first fit of Nov 19, with d3first's potential 20, floor 0.6 and cap 1 from
`_heart_price.yaml` over it). Where no table prices the route, the table's terms are off and the panel shows none.
The clips switch stays on as training has it (`clips: {enabled: true, off_share: 0}`); the panel shows the way the
route takes (`clips` or `plain`): d3first's table has no plain curves, so a hand-walked plain way is priced on the
clip way's.

## 4. From frames to the nearest action

A step is cut from his frames as the executor would have cut the action, and labelled with the nearest action of
the vocabulary (action schema 5). The cuts are made frame by frame, before each frame plays, from the buttons about
to be pressed and the RAM as the last frame left it (`zelda::by_hand::Segmenter`), with the executor's tests:
`executor::detect_interrupt` from the step's starting "near" set (invisible Ganon unseen as the task's
`obs.ganon_masked` says), two still frames of a walk into a wall, a shove's end, the end of the weapon's animation,
Link controllable again (`executor::held_out`, the predicate `skip_uncontrollable` now shares). Not covered: the
cave's 23-frame cooldown the executor idles after a cave's entry, and Ganon's one-frame lapse.

| He presses | The step | Its label |
|---|---|---|
| one direction, held | until another direction or nothing, a new A/B/Start/Select, an interrupt, a wall (2 still frames), or 32 frames walked (shove and catch-pose frames not counted, as the executor counts them); a roll to the next direction across their diagonal (W, W+N for at most 2 frames, N) stays in the walk it leaves | MOVE d, the duration of {4, 8, 16, 32} nearest the frames walked (ties: the shorter) |
| a direction Link can't walk into (a wall, no push) | while held and Link doesn't move, at most 17 frames | WAIT d, nearest of {0, 4, 8, 16} to the frames − 1; `leaning` (the network has no MOVE into a wall: its mask offers WAIT that way) |
| a direction other than his facing for 1-2 frames, then nothing | the turn and the still frames after it, at most 17 | WAIT d (a turn), nearest of {0, 4, 8, 16} to the still frames − 1 (the last is the closing frame) |
| a 1-2 frame tap toward his facing | as a MOVE | MOVE d 4 (it walks him) |
| nothing (or a button still held from before: A, B, Start, Select) | up to 17 frames (the executor's WAIT 16 and its closing frame), or an interrupt and its closing frame; a direction or a new press ends it | WAIT (toward his facing), nearest of {0, 4, 8, 16} to the frames − 1 |
| anything, in Link's knockback (no new A or B) | until the shove ends (no closing frame), as the executor's `run_shove` | the mask's one MOVE, the shove's way (`actions::shove_move`) |
| A (a new press that starts a swing) | a turn of at most 3 frames toward another way just before it joins the step; then the swing until Link's state and the sword's are 0 again, then the closing frame | BEAMS d where Link has the beam and the shot isn't dropped at once (`GameView::has_beams`, `beams::shot_dropped`: as the game and the mask decide it), else SWORD d; d his facing at the press |
| A, then the opposite direction during the swing (swing frame 12 or before) | as above | SWORD/BEAMS SPLIT d, d the way he turned to; the turn's swing frame and real frame are the `SplitPlay` the executor records, so `Change::split` and the split price are the critic's. A stab then a step back the other way is a split too, paid as one |
| A, then a perpendicular turn during the swing | as above | the plain swing, `turned off-axis` |
| B with the selected item usable | as A's; the recorder's freeze frames are the step's `menu_frames`, as the executor counts them | the kind of the item selected at the press (the game moves the selection off a slot the press emptied: the last bomb is a BOMB) (BOMB, BOOMERANG, ARROW, CANDLE, FOOD, RECORDER), d his facing (the boomerang: the held diagonal, if any) |
| B with an item no action uses (the wand, a potion, the letter) | as A's | WAIT, nearest of {0, 4, 8, 16} to the frames − 1, `B item outside the vocabulary` |
| A or B that starts nothing (no sword, an empty slot, the weapon still out) | the frames are a MOVE's or a WAIT's by their direction | as those, `press started nothing` |
| Start or Select (the item screen, the pause) | its frames until Link plays again | no step: they are the next step's `menu_frames` (and in its `frames` and `control_frames`), as the executor's B-item selection; such a step is never exact |
| frames Link isn't controllable (a scroll, stairs, a cave, a stun) | joined to the step whose frame caused them, then the closing frame where the executor keeps one (a Start or Select on that frame ends the step there: the menu's frames are the next step's) | — |

Each step's frames are every frame since the step before closed: the hit log (`Session::begin_played`) starts right
after each close and each episode start, so `Change::new` credits from exactly the frames between its two states.

Each step shows **what was read and how far it is**: the frames he played and the frames the labelled action plays
from the same state (the shadow), the walked or still frames against the duration, and flags: `exact`, `same end`,
`masked` (the label is an action the network's mask would not offer here: a swing with nothing to hit; still
scored, the critic never reads the mask; the network's play of it presses nothing or is refused: "as the network:
n/a"), `inside`, `leaning`, `knockback`, `diagonal held`, `turned off-axis`, `held on: cut at 32`,
`press started nothing`, `B item outside the vocabulary`, "training grants: ...".

"Unscorable" is kept for frames that have no action at all: outside an episode (above). Every step of an episode
gets a label. A room whose task fails to start (its config won't load) is unscored for that visit, and the Now card
says why in red; the game plays on.

**Two numbers a step.** *Paid*: his frames under the label (what the aggregates add). *As the network*: the
labelled action played by the executor from the same start state (the shadow's `step`, aimless score included).
On an exact step the two are one; where they differ, the difference is the mapping's (the extra two frames of an
18-frame walk), not the reward's.

**Which way it errs.** *Paid* follows his frames: an 18-frame walk is paid its 18 frames (the frame penalties, the
distance walked) under the label MOVE 16; *as the network* pays 16. No critic or env term reads an action's duration,
so a duration snapped to the nearest only moves "as the network" and the replay's DECISIONS. Step counts differ
where he joins what a network would split: two MOVEs the same way back to back, two WAITs, or a hold longer than 32
frames cut at 32, are cut as the table says, so the per-step counters (`no_progress_steps`, the linger tail, the
episode's step budget, the per-step penalties) count his steps, not a network's. Standing still (no pause) ends an
episode `stuck` as it would end the network's; the aggregates keep the terminal terms apart.

## 5. Where his play is scored differently from a network's

1. **Step boundaries and labels** (§4): the per-step terms see his cuts; the critic reads the action's kind (the
   beam-unfired penalty, MOVE's walk terms, BOMB) and form (the split), never its duration.
2. **The OptionResult of a near step** is rebuilt from his frames: `frames` and `control_frames` (his item screen's
   and the recorder's freeze frames in both, as the executor's), the interrupt that ended the step,
   `projectile_blocks` (the executor's `ShieldWatch` on every frame of the step), `menu_frames`, `split`; `clip` none
   (his grid-point skips are walks). An exact step uses the executor's own.
3. **The executor's macros** are not his: the release frame before a latched button, the attack's closed-loop turn,
   the 2-frame press, the item screen's B selection inside the attack, the Ganon opening's walk, the dock warp and
   whirlwind sequences, the CLIP skip, the cave's cooldown. His versions are near steps with the nearest label.
4. **Cheats**: natural (§2): no on-demand bomb at a bomb wall with an empty bag (he can't), no key on need. Training
   would count a cheated use there; the step names what training would grant.
5. **Episode starts** are his live state, not a training start state: no RNG draw, no hearts or bombs draw, no
   staged kills or planted clock; a fresh critic, linger, aimless and credit ledger at each start, as a reset has
   them. A bomb laid in one episode and landing in the next is credited to nobody (as in training). A mid-room
   restart keeps the room's entry facts (§3) but not the visit's wall-bomb and weapon-bomb counts.
6. **Masks**: the network can't take a masked action; he can. Masked labels are flagged, not refused.
7. **The search's own checks** (`check_bomb`, `check_spoil`: the demonstration rewrite's) are no rewards and are not
   run. The bomb rules that are rewards are: the look-ahead's bomb credit, its take-back when the bomb misses, the
   wasted-bomb and spoil terms (`docs/bomb-proximity.md` §8, the swing-step charge in `Change::relook`).
8. **d2first** scores a hybrid task (§3), and its heart table was fitted on older networks.

## 6. The window (`reward-play.py`, `triforce/reward_play.py`, `triforce/reward_play_view.py`)

PySide6, the training GUI's dark palette (good blue, bad red, purple between; never red against green).

- **The game** at `--scale` (3) with sound (as emu-zelda: within 10 of 60.1 frames a second).
- **Now**: the room (`3x59`), the route step (index, room, entry and exit), the way, the family (and "hybrid" on
  d2first), the episode, Link's hearts and the heart price (the heart-value term the next half heart lost would pay,
  and the flat `penalty-lost-health` beside it), the objective and its targets (the text `--thoughts` draws), the
  last step's label, reading and flags, its terms with their values (paid, and as the network), coloured by sign.
- **Log**: the steps as they close, newest first (frame, room, label, total, its largest terms, flags).
- **Aggregate**: by term for the whole session, per route step and per room visit (tabs); a timeline chart of the
  session's running total with each step's bar (blue up, red down) and the marks.
- **Controls** (keyboard and the PS5 pad, as emu-zelda; the window's help names each key): pause (P), savestate (F5)
  and load the last one (F9), mark (M: a short text typed while the game is paused), save the replay (S), the rate
  (- +), quit (closing the window saves first). Starts are the command line: power on (`--name`, LINK by default; 1-8
  of A-Z, 0-9 and space; a name starting with ZELDA is refused unless `--second-quest`), a state file (`--state`), or
  LEVEL ROOM (the route's start state, as emu-zelda's); `--route d2first` (default) or `d3first`.

**Frames on time** (the owner, Dec 20: "it says 60.1 FPS but play is choppy"). The game seen and heard never waits
on the scoring or the panels:

- **Two machines, one game.** `_native.RewardPlay` steps the picture's machine (with the sound) on the window's
  thread and hands each frame's inputs to a scorer's thread that owns the training env, the look-ahead, the shadow and
  the recording. The emulator is deterministic (both pads every frame; a snapshot is the whole machine), so the two
  play one game; each frame's RAM hash goes with its inputs and a difference restarts the picture from the scorer's
  machine and is counted on the Now card (never seen so far). Steps reach the panels a frame or a few later; savestates,
  loads, saves and marks wait for the scorer to catch up.
- **Pacing:** a 1 ms precise timer and an accumulator from a clock anchor, at most 3 frames caught up at once (further
  behind, the clock starts again). On a display within 1.5% of the NES's 60.1 Hz the game runs at the display's rate,
  so it never shows a frame twice to keep up. The compositor's frame callbacks are not used: under load KWin sent
  them a third of the time over 17 ms apart.
- **Each frame repaints the picture alone** (RGB32, which Qt scales without converting each pixel); the cards at most
  10 times a second and only when their text changed (fixed heights: no relayout); the log's new rows twice a second;
  the shown aggregate tab and the timeline (drawn once into a pixmap) once a second; `gc.freeze()` every 5 s keeps the
  collector's full passes short.
- **The window fits the screen it lands on** (on Wayland the compositor picks it): panels beside the picture at the
  asked scale if that fits, else under it (a portrait screen), else a smaller scale. A window larger than its screen
  was squeezed, its panels laid over the picture, and each frame repainted them too.
- **Priority:** run it from a terminal at normal priority; started niced it says so.

**The known cause under load** (the owner's own 15-minute session, Dec 20, recorded read-only from `/proc` every 2 s;
`~/zelda/research/reward-play-live/`): the game's thread was starved of CPU by the scheduler, not held by Python's
GIL. It used 21% of a core but waited runnable-and-not-running on the run queue 36% of the time (p50 of 2 s windows
36%, p90 53%, max 65%): 1.67 s of waiting for each second it ran, preempted 194 times a second, with load 27-40 on
20 cores. The scorer's thread (Rust, no GIL) used 5% of a core; gc pauses stayed under a millisecond. Nice did not
protect it: the queue's jobs ran at nice 15 but each in its own systemd unit, and cgroup v2 shares the CPU between
cgroups by their weight first (`cpu.weight`, 100 for every unit and for the terminal's scope) and by nice only within
one cgroup. So two trainings at about 13 cores competed with the game as equals. (This page said that the queue
started its units at `CPUWeight=10` since Dec 20: it never did.) Since Dec 26 the game moves itself into a unit of its
own with the weight 1000 at its start, ten times a job's (`docs/job-queue.md` "Shares", measured).

Measured with `scripts/reward_play_frametimes.py` (the window on its own timer, driven by 2.0.5.0's inputs through
press and release, 60 s, two trainings running on the 20 cores), the time between two frames reaching the picture:

| | p50 | p99 | max | over 17 ms | over 25 ms | presents showing 2+ new frames |
|---|---:|---:|---:|---:|---:|---:|
| before, offscreen (load 25) | 112 ms | 140 ms | 178 ms | 100% | 100% | 547 of 547 |
| after, offscreen (load 25) | 16.7 ms | 25.0 ms | 44 ms | 35% | 1.0% | 5 of 3575 |
| after, KWin Wayland, 2x portrait screen (load 49) | 16.6 ms | 32.8 ms | 74 ms | 39% | 3.8% | 38 of 3566 |
| a bare Qt window drawing a picture, same screen and load | 16.6 ms | 26.9 ms | 69 ms | | 8.1% over 20 ms | |

Before, the picture was asked to repaint only with the panels (ten times a second: each shown frame jumped 3+ frames)
and a step's close ran the shadow and the look-ahead on the window's thread (up to 101 ms). "Over 17 ms" after is
mostly 17-18 ms: the timer's millisecond against the 16.7 ms frame.

## 7. Files (`~/triforce-review/played/`, `--out`)

- **The replay** `rp_<route>_<name|room>_<yymmdd-HHMMSS>.tfreplay` (TFREPLAY, META `kind` `human`, verifies with `tf
  replay verify`, plays in `play-zelda.py`): INPUTS, EDITS, LOAD as emu-zelda records them; **REWARDS**: every step's
  paid terms at the frame after it, an EPISODE event at each ending the env makes (an episode cut by another family's
  room or a load has none) (the pool's `record_rewards`);
  **DECISIONS**: each step's label at its first frame (policy 0, META `models` `[{"name": "human", "family":
  "reward-play"}]`, the distribution one-hot), so `--thoughts` and `tf replay targets --decisions` show the labels;
  **TARGETS** and **MASKS** at each step's start (`pool::zelda::thinking`); ROOM events at room entries; META
  `reward_play`: the route, the tasks, and per step (frame, frames, label, reading, flags, as the network) and the marks.
- **The summary** beside it, `<stem>.summary.json` and `<stem>.md`: the session's totals by term, per route step,
  per room visit, the marks (frame, step, room, label, terms, his text), the unscored frames.
- **Marks** also go to `~/triforce-review/played/marks.md` (appended: one line each, the replay named).
- **Savestates** `rp_<room>_frame<N>_<time>.state` and a sidecar `.json` (route, route step, entry facts), loadable
  with `--state`.

**Playback** (`--replay FILE`): the same window over the replay: the picture from `ReplayPlayer`, the panels from its
META `reward_play` and REWARDS at each frame (pause, the rate). Its totals are the recorded ones.

## 8. Tests

- **The core check** (`crates/pool/tests/reward_play.rs`): from three starts (d3first 3x59 and the Olive Garden,
  d2first 0x3c), a SpecialistEnv steps 60 scripted actions of its mask (MOVE, WAIT, turns, SWORD, BEAMS, splits,
  BOMB) with its input log on; reward play fed those inputs frame by frame reads every step as that action,
  exactly, and pays the same terms.
- **Near steps score what the env scores**: with no shadow (no exactness), the option rebuilt from the executor's
  frames pays what `step` paid, step for step.
- **Fuzzy inputs land on the nearest action**: 18 frames W → MOVE W 16; 11 frames → MOVE 8; a 40-frame hold →
  MOVE 32 then MOVE 8; a tap another way then nothing → a turn.
- **A spoiled bomb is charged** on the swing's step, exact and with A held through the swing (near), and the
  settlement charges nothing again.
- **A split swing is paid as the split**, from the executor's inputs and from a hand's (A facing E, Left mid-swing).
- **The recording**: every frame played and none of the shadow's or the look-ahead's, the REWARDS adding up to the
  steps' totals, a DECISION a step, and the replay verifying.
- **Episodes past a task's step budget** never end on their first step.
- **No behaviour change**: the env and zelda suites.
- **Python** (`tests/test_reward_play.py`): the command line (the name rules), the session's files (replay, summary,
  marks, state sidecar), playback's totals equal to the session's, the window's panels filled offscreen.

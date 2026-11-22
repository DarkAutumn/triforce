//! A game session: emulator, option executor and game model.

use crate::actions::{Action, ActionMask, compute_action_mask};
use crate::clips::{self, OpenClip};
use crate::change::{Change, LookAhead};
use crate::enums::{ActionKind, Direction};
use crate::executor::{Executor, FrameSink, MODE_CAVE, Machine, ZeldaError};
use crate::game::GameView;
use crate::game_map::GameMap;
use crate::ledger::FutureCreditLedger;
use crate::nes::Nes;
use crate::rng;
use crate::room_entry::{is_pre_entry, make_room_fresh, pending_room, randomize_spawn};
use crate::vars::Var;
use rand::Rng;
use std::sync::Arc;

/// How `Session::load` prepares a state.
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Write a natural RNG state (`crate::rng`: the register a phase drawn from the load's generator after
    /// reset), and for a pre-entry state redraw the spawn cycle and the edge spawn cell.  Written right after
    /// the restore, before any frame runs, so every frame of the episode runs on values the game can hold.
    pub randomize_rng: bool,
    /// For a pre-entry state, clear the pending room's kill history so it spawns every monster.
    pub fresh_room: bool,
    /// The state is already an action boundary (curriculum): don't advance it.
    pub controllable: bool,
    /// Variables written after randomization, before gaining control.
    pub overrides: Vec<(Var, u8)>,
    /// A staged start (round 24, training only): for a pre-entry state whose pending dungeon room is listed
    /// ((level, room), kills), that many kills banked in `LevelKillCounts` after `fresh_room`, so the game makes that
    /// many fewer monsters (asm:RoomHistory_ModifyObjCountUW); clearing the rest clears the room.
    pub banked_kills: Vec<((u8, u8), u8)>,
}

/// Everything needed to resume a session exactly.
#[derive(Clone, Debug)]
pub struct SessionSnapshot<S> {
    pub machine: S,
    pub was_in_cave: bool,
    pub just_exited_cave: bool,
    pub total_frames: u64,
    pub steps: u64,
}

/// Everything needed to continue a session mid-episode exactly (search): the snapshot plus the real-frame counter
/// (the ledger's discount and expiry read it), the credit ledger and the current state and mask.
#[derive(Clone, Debug)]
pub struct SessionCheckpoint<S> {
    snapshot: SessionSnapshot<S>,
    frame: u64,
    ledger: FutureCreditLedger,
    state: Option<Arc<GameView>>,
    mask: ActionMask,
    open_clip: Option<OpenClip>,
}

/// What [`Session::trial`] found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrialOutcome {
    /// Hearts the action lost (net of what it gained: `Change::health_lost`).
    pub health_lost: f64,
    /// The game ended (Link died).
    pub game_over: bool,
    /// Frames the trial emulated (the option's, menus included; no look-ahead).
    pub frames: u32,
    /// The first frame Link's health dropped, with [`Session::probe_trials`] on (round 36, label logging).
    pub hit: Option<TrialHit>,
}

/// Where a trial's first loss of health landed (round 36, docs/experiments/round36.md "What the observation lacks"):
/// the frame of the action (0: its first) and, at that frame, the occupied monster slot (1-12, `ObjType` nonzero)
/// nearest Link (`ObjX`/`ObjY` corner to corner) with its type, and `IsShotCollidingWithLink`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrialHit {
    pub frame: u32,
    pub slot: u8,
    pub obj_type: u8,
    pub shot: bool,
}

/// [`TrialHit`] from the RAM of the frame Link's health first dropped (`frame`: that frame's index in the action).
fn trial_hit(ram: &[u8; 0x800], frame: u32) -> TrialHit {
    const OBJ_X: usize = 0x70;
    const OBJ_Y: usize = 0x84;
    const OBJ_TYPE: usize = 0x34F;
    const SHOT_COLLIDING: usize = 0x34B;
    let (lx, ly) = (ram[OBJ_X] as i32, ram[OBJ_Y] as i32);
    let nearest = (1..=12usize)
        .filter(|&s| ram[OBJ_TYPE + s] != 0)
        .min_by_key(|&s| (ram[OBJ_X + s] as i32 - lx).abs() + (ram[OBJ_Y + s] as i32 - ly).abs());
    TrialHit {
        frame,
        slot: nearest.unwrap_or(0) as u8,
        obj_type: nearest.map_or(0, |s| ram[OBJ_TYPE + s]),
        shot: ram[SHOT_COLLIDING] != 0,
    }
}

/// Link's health as one number that falls when he is hurt (filled hearts, then the partial heart).
fn health_word(ram: &[u8; 0x800]) -> u32 {
    (ram[0x66F] as u32 & 0x0F) << 8 | ram[0x670] as u32
}

impl TrialOutcome {
    /// The action would cost Link health or his life.
    pub fn lost(&self) -> bool {
        self.health_lost > 0.0 || self.game_over
    }
}

/// What simulation mode put aside (`Session::set_simulating`).
struct Stash<N: Nes> {
    sink: Option<FrameSink<N>>,
    render: bool,
    capture_pre_entry: bool,
}

/// Loads states and executes actions (`GameSession`).
pub struct Session<N: Nes> {
    machine: Machine<N>,
    map: Arc<GameMap>,
    executor: Executor<SessionSnapshot<N::State>>,
    ledger: FutureCreditLedger,
    state: Option<Arc<GameView>>,
    mask: ActionMask,
    /// Frames since the last load.
    pub total_frames: u64,
    /// Actions since the last load.
    pub steps: u64,
    disabled_kinds: Vec<ActionKind>,
    /// The family offers the CLIP kind where a skip is available (`crate::clips`; a specialist's `clips: true`).
    clips: bool,
    /// The run-time clips switch (round 22, default on): CLIP is offered only when the family has clips and this is
    /// on ([`Session::clips_effective`]). The env and the chain runner set it; nothing in the game state holds it.
    clips_allowed: bool,
    /// Wraps (W/E) the objective says not to offer: their landing leaves the room only through an exit the
    /// objective doesn't count (`crate::objectives::wraps_into_wrong_exits`; the env sets it every step).
    vetoed_wraps: Vec<Direction>,
    /// BOMB only where it lands in reach of one of these (round 22: a `required` family in a `requires_bombs` room,
    /// `crate::objectives::route_bomb_targets`) that no live bomb of Link's reaches yet (round 23,
    /// `BombTarget::awaits_bomb`); None: wherever the game places it.  The env sets it every step.
    bomb_targets: Option<Vec<crate::bombs::BombTarget>>,
    /// RECORDER only facing these ways ([`Direction::value`] bits; 0: not at all), round 26: the route's rule
    /// (`crate::objectives::GameCompletion::recorder_facings`: the whirlwind's count, the pond, a Digdogger fought);
    /// None: the game state's alone ([`crate::actions::recorder_wanted`]).  The env sets it every step.
    recorder_facings: Option<u8>,
    /// ARROW only facing these ways ([`Direction::value`] bits), round 27: the route's rule
    /// (`crate::objectives::GameCompletion::arrow_facings`: N in Gohma's room, whose eye an arrow reaches only from
    /// below); None: every way the game allows.  The env sets it every step.
    arrow_facings: Option<u8>,
    /// CANDLE only facing these ways ([`Direction::value`] bits; 0: not at all), round 28: the route's rule
    /// (`crate::objectives::GameCompletion::candle_facings`: on the overworld only where a fire would burn the tree
    /// the route step leaves under); None: every way the game allows.  The env sets it every step.
    candle_facings: Option<u8>,
    /// Dungeon doorways MOVE is not offered into from their mouth ([`Direction::value`] bits), round 27: the route's
    /// rule (`crate::objectives::doorways_kept_out`: game.yaml `keep_out` doorways the objective does not leave
    /// through); the executor ends a MOVE there too (`Executor::vetoed_doorways`).  The env sets it every step.
    vetoed_doorways: u8,
    /// The skip a CLIP of this room left cut short ([`OpenClip`]), until a MOVE finishes it (`Change::
    /// clip_finished_by_move`), Link leaves the room or another CLIP starts.
    open_clip: Option<OpenClip>,
    /// Which fired weapons to simulate forward to credit their hits to the firing step (default all).
    pub look_ahead: LookAhead,
    /// Simulation mode (search) holds the frame sink, render flag and pre-entry capture flag here.
    stash: Option<Stash<N>>,
    /// The RNG phase the last `load` or `write_rng` wrote (None: the last load wrote none, or a `restore`).
    rng_phase: Option<u32>,
    /// Trials report where Link's health first dropped ([`TrialOutcome::hit`]; round 36's label logging; off).
    pub probe_trials: bool,
}

impl<N: Nes> Session<N> {
    pub fn new(nes: N, map: Arc<GameMap>) -> Session<N> {
        Session {
            machine: Machine::new(nes),
            map,
            executor: Executor::default(),
            ledger: FutureCreditLedger::default(),
            state: None,
            mask: ActionMask::default(),
            total_frames: 0,
            steps: 0,
            disabled_kinds: Vec::new(),
            clips: false,
            clips_allowed: true,
            vetoed_wraps: Vec::new(),
            bomb_targets: None,
            recorder_facings: None,
            arrow_facings: None,
            candle_facings: None,
            vetoed_doorways: 0,
            open_clip: None,
            look_ahead: LookAhead::All,
            stash: None,
            rng_phase: None,
            probe_trials: false,
        }
    }

    /// Releases the emulator.
    pub fn into_nes(self) -> N {
        self.machine.nes
    }

    pub fn nes(&self) -> &N {
        &self.machine.nes
    }

    /// Direct emulator access (tests and tools); call `apply_ram(&[])` to rebuild the state after pokes.
    pub fn nes_mut(&mut self) -> &mut N {
        &mut self.machine.nes
    }

    pub fn game_map(&self) -> &Arc<GameMap> {
        &self.map
    }

    /// Real frames emulated by this session (look-ahead excluded).
    pub fn frame(&self) -> u64 {
        self.machine.frame
    }

    /// The current state (after `load`).
    pub fn state(&self) -> &Arc<GameView> {
        self.state.as_ref().expect("call load() first")
    }

    /// The current state, or None before the first `load`.
    pub fn try_state(&self) -> Option<&Arc<GameView>> {
        self.state.as_ref()
    }

    pub fn mask(&self) -> &ActionMask {
        &self.mask
    }

    pub fn ledger(&self) -> &FutureCreditLedger {
        &self.ledger
    }

    pub fn was_in_cave(&self) -> bool {
        self.executor.was_in_cave
    }

    pub fn just_exited_cave(&self) -> bool {
        self.executor.just_exited_cave
    }

    /// The skip a CLIP of this room left cut short, if any.
    pub fn open_clip(&self) -> Option<OpenClip> {
        self.open_clip
    }

    /// Keep `last_pre_entry`: the snapshot of the last frame before each room entry an action causes.
    pub fn set_capture_pre_entry(&mut self, on: bool) {
        self.executor.capture_pre_entry = on;
    }

    pub fn capture_pre_entry(&self) -> bool {
        self.executor.capture_pre_entry
    }

    pub fn last_pre_entry(&self) -> Option<&SessionSnapshot<N::State>> {
        self.executor.last_pre_entry.as_ref()
    }

    /// Render emulated frames from the next one on.
    pub fn set_render(&mut self, on: bool) {
        self.machine.render = on;
    }

    /// Called after every real frame (not look-ahead frames).
    pub fn set_frame_sink(&mut self, sink: Option<FrameSink<N>>) {
        self.machine.sink = sink;
    }

    /// Action kinds removed from every mask (the mask is recomputed only when they change).
    pub fn set_disabled_kinds(&mut self, kinds: &[ActionKind]) {
        if self.disabled_kinds == kinds {
            return;
        }
        self.disabled_kinds = kinds.to_vec();
        if let Some(state) = self.state.clone() {
            self.mask = self.compute_mask(&state);
        }
    }

    /// Offer the CLIP kind where a grid-point skip is available (`crate::clips`; the env sets it from the acting
    /// specialist's `clips:` switch) and the run-time switch allows it ([`Session::set_clips_allowed`]). The mask is
    /// recomputed when it changes. A CLIP action runs the skip whatever this says: the mask is what gates the policy.
    pub fn set_clips(&mut self, clips: bool) {
        if self.clips == clips {
            return;
        }
        self.clips = clips;
        self.refresh_mask();
    }

    /// The family's switch ([`Session::set_clips`]).
    pub fn clips(&self) -> bool {
        self.clips
    }

    /// The run-time clips switch (round 22): off masks CLIP whatever the family says, from the mask this call
    /// recomputes on. Default on.
    pub fn set_clips_allowed(&mut self, allowed: bool) {
        if self.clips_allowed == allowed {
            return;
        }
        self.clips_allowed = allowed;
        self.refresh_mask();
    }

    pub fn clips_allowed(&self) -> bool {
        self.clips_allowed
    }

    /// CLIP is offered where a skip is available: the family's switch and the run-time switch both on.
    pub fn clips_effective(&self) -> bool {
        self.clips && self.clips_allowed
    }

    /// Wraps not to offer (`crate::objectives::wraps_into_wrong_exits`); the mask is recomputed when they change.
    pub fn set_vetoed_wraps(&mut self, directions: &[Direction]) {
        if self.vetoed_wraps == directions {
            return;
        }
        self.vetoed_wraps = directions.to_vec();
        self.refresh_mask();
    }

    /// The bomb targets BOMB is kept to (None lifts the limit: the `bomb_targets` field's rule); the mask is
    /// recomputed when they change.
    pub fn set_bomb_targets(&mut self, targets: Option<&[crate::bombs::BombTarget]>) {
        if self.bomb_targets.as_deref() == targets {
            return;
        }
        self.bomb_targets = targets.map(<[_]>::to_vec);
        self.refresh_mask();
    }

    /// The facings RECORDER is kept to (None: the game state's rule, the `recorder_facings` field's); the mask is
    /// recomputed when they change.
    pub fn set_recorder_facings(&mut self, facings: Option<u8>) {
        if self.recorder_facings == facings {
            return;
        }
        self.recorder_facings = facings;
        self.refresh_mask();
    }

    /// The facings ARROW is kept to (None: wherever the game shoots); the mask is recomputed when they change.
    pub fn set_arrow_facings(&mut self, facings: Option<u8>) {
        if self.arrow_facings == facings {
            return;
        }
        self.arrow_facings = facings;
        self.refresh_mask();
    }

    /// The facings CANDLE is kept to (None: wherever the game makes a fire); the mask is recomputed when they change.
    pub fn set_candle_facings(&mut self, facings: Option<u8>) {
        if self.candle_facings == facings {
            return;
        }
        self.candle_facings = facings;
        self.refresh_mask();
    }

    /// The dungeon doorways MOVE keeps out of ([`Direction::value`] bits; 0: none): not offered from a doorway's
    /// mouth, and a MOVE toward one ends there. The mask is recomputed when they change.
    pub fn set_vetoed_doorways(&mut self, doorways: u8) {
        if self.vetoed_doorways == doorways {
            return;
        }
        self.vetoed_doorways = doorways;
        self.executor.vetoed_doorways = doorways;
        self.refresh_mask();
    }

    /// Plays `map` from now on (phase X: the map of the route an episode plays, `GameMap::route_map`); the state and
    /// the mask are rebuilt when it is another.
    pub fn set_map(&mut self, map: Arc<GameMap>) {
        if Arc::ptr_eq(&self.map, &map) {
            return;
        }
        self.map = map;
        if self.state.is_some() {
            self.rebuild();
        }
    }

    fn refresh_mask(&mut self) {
        if let Some(state) = self.state.clone() {
            self.mask = self.compute_mask(&state);
        }
    }

    /// The phase (`crate::rng`: steps from reset) of the natural RNG state the last `load` or `write_rng` wrote;
    /// None when the last load wrote none or a `restore` came after it.  A recording keeps it (META `rng_phase`).
    pub fn rng_phase(&self) -> Option<u32> {
        self.rng_phase
    }

    /// Writes the RNG register `phase` steps after reset (`crate::rng::write`) at the current frame, no
    /// emulation, and rebuilds the state and mask; `rng_phase` becomes `phase`.
    pub fn write_rng(&mut self, phase: u32) -> &Arc<GameView> {
        rng::write(&mut self.machine.nes, phase);
        self.rng_phase = Some(phase);
        self.rebuild();
        self.state()
    }

    /// Loads a machine state, applies randomization and overrides, and gains control of Link.
    pub fn load<R: Rng + ?Sized>(
        &mut self,
        state: &N::State,
        opts: &LoadOptions,
        rng: &mut R,
    ) -> Result<&Arc<GameView>, ZeldaError> {
        let nes = &mut self.machine.nes;
        nes.restore(state);
        self.executor.reset();
        self.ledger.clear();
        self.open_clip = None;
        self.rng_phase = None;
        if opts.randomize_rng {
            let phase = rng::draw_phase(rng);
            rng::write(nes, phase);
            self.rng_phase = Some(phase);
        }
        if is_pre_entry(|a| nes.peek(a)) {
            if opts.randomize_rng {
                randomize_spawn(nes, rng);
            }
            let pending = if opts.fresh_room {
                pending_room(|a| nes.peek(a))
            } else {
                None
            };
            if let Some((level, room)) = pending {
                make_room_fresh(nes, level, room);
            }
            if let Some((level, room)) = pending_room(|a| nes.peek(a))
                && level > 0
                && let Some(&(_, kills)) = opts.banked_kills.iter().find(|(at, _)| *at == (level, room))
            {
                nes.poke(crate::room_entry::LEVEL_KILL_COUNTS + room as u16, kills);
            }
        }
        for &(var, value) in &opts.overrides {
            nes.poke(var.addr(), value);
        }
        if opts.controllable {
            self.executor.was_in_cave = nes.peek(Var::Mode.addr()) == MODE_CAVE;
        } else {
            let (total, steps) = (self.total_frames, self.steps);
            self.executor
                .gain_control(&mut self.machine, &mut capture(total, steps))?;
        }
        self.total_frames = 0;
        self.steps = 0;
        // A loaded state gets the flag a live entry would: on the cave or dungeon mouth, Link just came out.
        self.executor.just_exited_cave = on_mouth(&self.build_state());
        self.rebuild();
        Ok(self.state())
    }

    /// Writes variables at the current frame (no emulation) and rebuilds the state and mask.
    pub fn apply_ram(&mut self, values: &[(Var, u8)]) -> &Arc<GameView> {
        for &(var, value) in values {
            self.machine.set_var(var, value);
        }
        self.rebuild();
        self.state()
    }

    /// Holds the raw controller byte for `frames` real frames, bypassing the option executor (menus,
    /// debugging, movie playback), then rebuilds the state and mask. Frames count toward `frame()` and reach
    /// the frame sink; `total_frames`, `steps` and the executor flags are unchanged.
    pub fn press(&mut self, buttons: u8, frames: u32) -> &Arc<GameView> {
        self.machine.step(buttons, frames);
        self.rebuild();
        self.state()
    }

    pub fn snapshot(&self) -> SessionSnapshot<N::State> {
        SessionSnapshot {
            machine: self.machine.nes.snapshot(),
            was_in_cave: self.executor.was_in_cave,
            just_exited_cave: self.executor.just_exited_cave,
            total_frames: self.total_frames,
            steps: self.steps,
        }
    }

    /// Resumes a snapshot without stepping (steps and total frames come from the snapshot).
    pub fn restore(&mut self, snapshot: &SessionSnapshot<N::State>) -> &Arc<GameView> {
        self.machine.nes.restore(&snapshot.machine);
        self.executor.was_in_cave = snapshot.was_in_cave;
        self.executor.just_exited_cave = snapshot.just_exited_cave;
        self.total_frames = snapshot.total_frames;
        self.steps = snapshot.steps;
        self.ledger.clear();
        self.open_clip = None;
        self.rng_phase = None;
        self.rebuild();
        self.state()
    }

    /// An exact checkpoint of the session mid-episode (unlike `snapshot`, it keeps the frame counter and the
    /// credit ledger, so `resume` continues bit-identically).
    pub fn checkpoint(&self) -> SessionCheckpoint<N::State> {
        SessionCheckpoint {
            snapshot: self.snapshot(),
            frame: self.machine.frame,
            ledger: self.ledger.clone(),
            state: self.state.clone(),
            mask: self.mask,
            open_clip: self.open_clip,
        }
    }

    /// Returns to `checkpoint` exactly (no emulation, no rebuild).
    pub fn resume(&mut self, checkpoint: &SessionCheckpoint<N::State>) {
        let s = &checkpoint.snapshot;
        self.machine.nes.restore(&s.machine);
        self.executor.was_in_cave = s.was_in_cave;
        self.executor.just_exited_cave = s.just_exited_cave;
        self.total_frames = s.total_frames;
        self.steps = s.steps;
        self.machine.frame = checkpoint.frame;
        self.ledger.clone_from(&checkpoint.ledger);
        self.state.clone_from(&checkpoint.state);
        self.mask = checkpoint.mask;
        self.open_clip = checkpoint.open_clip;
    }

    /// Simulation mode (search): frames don't render or reach the frame sink (no publishing, pacing or pause
    /// waits) and no pre-entry snapshots are kept. Turning it off puts all three back.
    pub fn set_simulating(&mut self, on: bool) {
        match (on, self.stash.is_some()) {
            (true, false) => {
                self.stash = Some(Stash {
                    sink: self.machine.sink.take(),
                    render: std::mem::replace(&mut self.machine.render, false),
                    capture_pre_entry: std::mem::replace(&mut self.executor.capture_pre_entry, false),
                });
            }
            (false, true) => {
                let stash = self.stash.take().expect("simulating");
                self.machine.sink = stash.sink;
                self.machine.render = stash.render;
                self.executor.capture_pre_entry = stash.capture_pre_entry;
            }
            _ => {}
        }
    }

    pub fn simulating(&self) -> bool {
        self.stash.is_some()
    }

    /// Executes one option and returns what changed.
    pub fn act(&mut self, action: Action) -> Result<Change, ZeldaError> {
        let prev = self.state.clone().ok_or(ZeldaError::NotLoaded)?;
        let (total, steps) = (self.total_frames, self.steps);
        let result = self.executor.execute(
            &mut self.machine,
            &action,
            &prev,
            &mut capture(total, steps),
        )?;
        self.total_frames += result.frames as u64;
        self.steps += 1;
        let mut curr = Arc::new(self.build_state());
        // Just out of a cave or dungeon mouth: no walking straight back in until Link leaves the mouth tile.
        let flag = if prev.full_location() != curr.full_location() {
            on_mouth(&curr)
        } else {
            self.executor.just_exited_cave && curr.link.tile() == prev.link.tile() && on_mouth(&curr)
        };
        if flag != self.executor.just_exited_cave {
            self.executor.just_exited_cave = flag;
            curr = Arc::new(self.build_state());
        }
        self.mask = self.compute_mask(&curr);
        let finished = self
            .open_clip
            .is_some_and(|open| result.clip.is_none() && open.finished_by(&action, &prev, &curr));
        self.open_clip = match &result.clip {
            Some(outcome) => OpenClip::of(outcome, &prev, &curr),
            None if finished || prev.full_location() != curr.full_location() => None,
            None => self.open_clip,
        };
        let mut change = Change::new(
            &mut self.machine,
            prev,
            curr.clone(),
            action,
            result,
            self.mask,
            &mut self.ledger,
            self.look_ahead,
        );
        change.clip_finished_by_move = finished;
        self.state = Some(curr);
        Ok(change)
    }

    /// Executes `action` as a trial (act modes' foresight, `policy::act::Foresight`) and comes back to exactly where
    /// the session stood: the machine (RAM, the game's random numbers, CPU and PPU), the frame and step counters, the
    /// credit ledger, the state, the mask, the open clip and the last pre-entry snapshot. It runs in simulation mode
    /// (nothing rendered, published or paced; a recording is cut back to the restore point) without the weapon
    /// look-ahead (only Link's health is wanted). `rng_phase`: first write the game's random numbers at this phase
    /// ([`crate::rng::write`]), a redrawn future; None: the game's own future.
    pub fn trial(&mut self, action: Action, rng_phase: Option<u32>) -> Result<TrialOutcome, ZeldaError> {
        let checkpoint = self.checkpoint();
        let pre_entry = self.executor.last_pre_entry.take();
        let simulating = self.simulating();
        self.set_simulating(true);
        let look_ahead = std::mem::replace(&mut self.look_ahead, LookAhead::Off);
        if let Some(phase) = rng_phase {
            rng::write(&mut self.machine.nes, phase);
            self.rebuild();
        }
        let start = self.machine.frame;
        let watch = self.probe_trials.then(|| {
            let watch = Arc::new(std::sync::Mutex::new((0u32, health_word(self.machine.nes.ram()), None)));
            let seen = watch.clone();
            self.machine.sink = Some(Box::new(move |nes: &N| {
                let mut w = seen.lock().unwrap();
                let health = health_word(nes.ram());
                if w.2.is_none() && health < w.1 {
                    w.2 = Some(trial_hit(nes.ram(), w.0));
                }
                (w.0, w.1) = (w.0 + 1, health);
            }));
            watch
        });
        let result = self.act(action);
        let frames = (self.machine.frame - start) as u32;
        let hit = watch.and_then(|w| {
            self.machine.sink = None;
            w.lock().unwrap().2
        });
        self.resume(&checkpoint);
        self.look_ahead = look_ahead;
        self.set_simulating(simulating);
        self.executor.last_pre_entry = pre_entry;
        let change = result?;
        Ok(TrialOutcome {
            health_lost: change.health_lost,
            game_over: change.state.game_over(),
            frames,
            hit,
        })
    }

    fn build_state(&self) -> GameView {
        GameView::new(
            &self.machine.ram_image(),
            self.machine.frame,
            self.executor.just_exited_cave,
            self.map.clone(),
        )
    }

    fn rebuild(&mut self) {
        let state = Arc::new(self.build_state());
        self.mask = self.compute_mask(&state);
        self.state = Some(state);
    }

    fn compute_mask(&self, state: &GameView) -> ActionMask {
        let mut mask = compute_action_mask(state);
        if let Some(facings) = self.recorder_facings {
            mask.disallow_kind(ActionKind::Recorder);
            if facings & state.link.direction.value() != 0 && crate::actions::recorder_playable(state) {
                mask.allow(ActionKind::Recorder, None);
            }
        }
        if self.clips_effective() {
            clips::allow_clips(&mut mask, state, &self.vetoed_wraps);
        }
        for &kind in &self.disabled_kinds {
            mask.disallow_kind(kind);
        }
        for (kind, facings) in [(ActionKind::Arrow, self.arrow_facings), (ActionKind::Candle, self.candle_facings)] {
            let Some(facings) = facings else { continue };
            for d in mask.directions(kind) {
                if facings & d.value() == 0 {
                    mask.disallow(kind, d);
                }
            }
        }
        for d in crate::actions::CARDINALS {
            if self.vetoed_doorways & d.value() != 0 && state.at_doorway_mouth(d) {
                mask.disallow(ActionKind::Move, d);
            }
        }
        if let Some(targets) = &self.bomb_targets {
            // A target one of Link's bombs already reaches takes no other until that bomb is gone.
            let wanted = |t: &crate::bombs::BombTarget| !t.awaits_bomb(state);
            for d in mask.directions(ActionKind::Bomb) {
                let opens = crate::bombs::landing(state, d)
                    .is_some_and(|at| targets.iter().any(|t| t.in_reach(at) && wanted(t)));
                if !opens {
                    mask.disallow(ActionKind::Bomb, d);
                }
            }
        }
        mask
    }
}

/// Link stands on an overworld cave or dungeon mouth (the entrance tile is right above him).
fn on_mouth(state: &GameView) -> bool {
    state.level() == 0
        && !state.in_cave()
        && state
            .room()
            .is_cave_entry_direction(state.link.position.x, state.link.position.y, Direction::N)
}

/// Builds `last_pre_entry` snapshots during an option.
type Snap<N> = SessionSnapshot<<N as Nes>::State>;

fn capture<N: Nes>(
    total_frames: u64,
    steps: u64,
) -> impl FnMut(&Machine<N>, &Executor<Snap<N>>) -> Snap<N> {
    move |m, e| SessionSnapshot {
        machine: m.nes.snapshot(),
        was_in_cave: e.was_in_cave,
        just_exited_cave: e.just_exited_cave,
        total_frames,
        steps,
    }
}

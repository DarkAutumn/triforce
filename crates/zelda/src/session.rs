//! A game session: emulator, option executor and game model.

use crate::actions::{Action, ActionMask, compute_action_mask_on_demand};
use crate::clips::{self, OpenClip};
use crate::change::{Change, LookAhead};
use crate::enums::{ActionKind, Direction};
use crate::executor::{Executor, FrameSink, MODE_CAVE, Machine, OptionResult, ZeldaError, direction_buttons, is_game_over_mode};
use crate::game::GameView;
use crate::game_map::GameMap;
use crate::ledger::FutureCreditLedger;
use crate::nes::Nes;
use crate::rng;
use crate::room_entry::{is_pre_entry, make_room_fresh, pending_room, randomize_spawn};
use crate::vars::Var;
use crate::wand::WandSwing;
use crate::watch::Watch;
use crate::whirlwind::Warp;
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
    /// Round 43, the reset rule: with `randomize_rng`, a pre-entry state of a door the rule knows takes only values
    /// some play can bring there (`room_entry::EntryRule`: `$524` by the layout asked for, the chase state, `$4A`,
    /// the divider `$26`, `$525`, dealt from the env's decks); other doors keep the uniform spawn draw.
    pub entry: Option<crate::room_entry::EntryDraw>,
}

/// Everything needed to resume a session exactly: the machine, the executor's flags, the counters and the watch (what a
/// player watching the frames so far remembers, `crate::watch`). A state decoded from bytes (`TFZSTATE` files, replay
/// keyframes, chain checkpoints) has the watch its file carries (`crate::state_file`: a file a session wrote from
/// `TFZSTATE` version 7 on); a file without one (version 6, or written by the emulator alone) starts unwatched.
#[derive(Clone, Debug)]
pub struct SessionSnapshot<S> {
    pub machine: S,
    pub was_in_cave: bool,
    pub just_exited_cave: bool,
    pub total_frames: u64,
    pub steps: u64,
    pub watch: Watch,
}

/// Everything needed to continue a session mid-episode exactly (search): the snapshot (with the watch) plus the
/// real-frame counter, the credit ledger (its played frames are the expiry's clock) and the current state and mask.
#[derive(Clone, Debug)]
pub struct SessionCheckpoint<S> {
    snapshot: SessionSnapshot<S>,
    frame: u64,
    ledger: FutureCreditLedger,
    state: Option<Arc<GameView>>,
    mask: ActionMask,
    open_clip: Option<OpenClip>,
}

/// The fewest frames a [`Session::trial`] judges an action on (2.0.2.0): a shorter action is followed by frames of
/// no buttons up to it.
pub const MIN_TRIAL_FRAMES: u32 = 4;

/// What [`Session::trial`] found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrialOutcome {
    /// Hearts the action lost (net of what it gained: `Change::health_lost`).
    pub health_lost: f64,
    /// The game ended (Link died).
    pub game_over: bool,
    /// A Bubble's touch landed in the action ([`crate::Change::bubble_touched`]; the lab's labels, not `lost`).
    pub blocked: bool,
    /// Followed further (`ahead` of [`Session::trial`]): neither standing still nor walking any one way after the
    /// action keeps Link from losing health, his life or his sword to a Bubble, or from a monster's hold.
    pub caught: bool,
    /// Where the action took Link out of the room to ([`crate::Change::entered_room`]; None: he is in it still), and
    /// whether in a Wallmaster's hand ([`crate::Change::wallmastered`]).
    pub left: Option<crate::enums::MapLocation>,
    pub wallmastered: bool,
    /// It left otherwise than by an exit of the objective [`Session::trial_toward`] was given.
    pub wrong_exit: bool,
    /// Frames the trial emulated (the option's, menus included; no look-ahead).
    pub frames: u32,
}

impl TrialOutcome {
    /// The action would cost Link health or his life.
    pub fn lost(&self) -> bool {
        self.health_lost > 0.0 || self.game_over
    }
}

/// What a hit or a Bubble's touch takes from Link, read from RAM.
struct Vitals {
    /// Whole hearts, then the last one's part.
    hearts: (u8, u8),
    /// The two bytes a Bubble's touch raises ([`Change::bubble_touched`]).
    blocked: [u8; 2],
    dead: bool,
    /// Halted in play: a Wallmaster or a Like Like has him (Link's state $40,
    /// asm:Collision_CheckMonsterVsWeaponsAndLink@CheckCaptors).
    held: bool,
}

impl Vitals {
    fn read(ram: &[u8; 0x800]) -> Vitals {
        use crate::executor::{ADDR_LINK_STATUS, ADDR_MODE, STUN_FLAG};
        const MODE_PLAY: u8 = 5;
        let byte = |var: Var| ram[usize::from(var.addr())];
        Vitals {
            hearts: (byte(Var::HeartsAndContainers) & 0x0F, byte(Var::PartialHearts)),
            blocked: [Var::SwordBlockedLongTimer, Var::SwordBlocked].map(byte),
            dead: is_game_over_mode(ram[ADDR_MODE]),
            held: ram[ADDR_MODE] == MODE_PLAY && ram[ADDR_LINK_STATUS] & STUN_FLAG != 0,
        }
    }

    /// Nothing was taken since `before`, and nothing holds Link.
    fn kept(&self, before: &Vitals) -> bool {
        let [long, red] = self.blocked;
        let sword = long <= before.blocked[0] && red <= before.blocked[1];
        !self.dead && !self.held && self.hearts >= before.hearts && sword
    }
}

/// What simulation mode put aside (`Session::set_simulating`).
struct Stash<N: Nes> {
    sink: Option<FrameSink<N>>,
    render: bool,
    capture_pre_entry: bool,
    inputs: Option<Vec<[u8; 2]>>,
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
    /// The family offers SWORD's and BEAMS' split swing (`crate::split`; a specialist's `items: {split_swing}`, off by
    /// default: with it off every mask is what it was before action schema 5).
    split_swings: bool,
    /// The family offers the wand's forms of the same two (`crate::wand`; a 100% task's `items: {wand}`, off by default).
    wand_forms: bool,
    /// Wraps (W/E) the objective says not to offer: their landing leaves the room only through an exit the
    /// objective doesn't count (`crate::objectives::wraps_into_wrong_exits`; the env sets it every step).
    vetoed_wraps: Vec<Direction>,
    /// BOMB only where it lands in reach of one of these (round 22: a `required` family in a `requires_bombs` room,
    /// `crate::objectives::route_bomb_targets`) that no live bomb of Link's reaches yet (round 23,
    /// `BombTarget::awaits_bomb`); None: wherever the game places it.  The env sets it every step.
    bomb_targets: Option<Vec<crate::bombs::BombTarget>>,
    /// BOMB only facing where a bomb laid now would hurt this many monsters or more
    /// ([`crate::darknut_rules::bomb_catch`]); 0: no such limit (round 40, Darknut40's switched-off proposal, a
    /// family's `items.bomb_catch`). The env sets it every step, 0 where a single bomb is right.
    bomb_catch: u8,
    /// What is offered on demand (2.0.2.0, `crate::cheats::OnDemand`: BOMB with an empty bag, ARROW with no rupee
    /// to spare): the mask lifts the game's refusal for lack of the item, and [`Session::act`] writes the one unit in
    /// before such an action plays. The env sets it every step.
    on_demand: crate::cheats::OnDemand,
    /// RECORDER only facing these ways ([`Direction::value`] bits; 0: not at all), round 26: the route's rule
    /// (`crate::objectives::GameCompletion::recorder_facings`: the whirlwind's count, the pond, a Digdogger fought);
    /// None: the game state's alone ([`crate::actions::recorder_wanted`]).  The env sets it every step.
    recorder_facings: Option<u8>,
    /// The whirlwind step the route plays in this room, which the engine plays (`crate::objectives::GameCompletion::
    /// warp`; None: none): round 36's dock warp ([`dock_warp_mask`], [`unaided_dock_mask`]) or round 40's whirlwind
    /// macro ([`crate::whirlwind::macro_facing`]). The env sets it every step.
    warp: Option<Warp>,
    /// The route plays the opening walk-stab in Ganon's room (GanonScout, Dec 8; routes.yaml `macros: {ganon_opening:
    /// true}`, the env sets it): where `crate::objectives::ganon_opening` holds, the mask is SWORD W alone and the
    /// executor walks the line before the swing (`crate::executor::Executor::ganon_opening`).
    ganon_opening: bool,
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
    /// 2.0.4.0's clock rule: every lying clock is fenced as a Wallmaster's is (`crate::actions::fence_clocks`) while
    /// the env says taking one could strand the fight (`GameView::clock_would_strand`: a monster a long walk away, or
    /// a Keese in a room with water); the executor ends a MOVE at the fence too (`Executor::walk_fence`). The env sets
    /// it every step.
    walk_fence: bool,
    /// The skip a CLIP of this room left cut short ([`OpenClip`]), until a MOVE finishes it (`Change::
    /// clip_finished_by_move`), Link leaves the room or another CLIP starts.
    open_clip: Option<OpenClip>,
    /// Which fired weapons to simulate forward to credit their hits to the firing step (default all).
    pub look_ahead: LookAhead,
    /// Simulation mode (search) holds the frame sink, render flag and pre-entry capture flag here.
    stash: Option<Stash<N>>,
    /// The RNG phase the last `load` or `write_rng` wrote (None: the last load wrote none, or a `restore`).
    rng_phase: Option<u32>,
    /// What the last `load` of a pre-entry state left for the room entry (`$524` and the rest the reset rule writes;
    /// None: no load yet, a start that is no pre-entry state, or a `restore` came after it).
    entry_values: Option<crate::room_entry::EntryValues>,
    /// Keep each action's [`OptionResult`] ([`Session::set_keep_option`]; reward play's shadow env, whose executor
    /// run gives a step played exactly as an action the option the executor found); off: none is kept.
    keep_option: bool,
    last_option: Option<OptionResult>,
    /// What each live bomb would catch with no swing, played at the open step's start (`crate::change::
    /// unswung_catches`, under `LookAhead::All`), for the step's spoil judgement (`Change::relook`).
    unswung: Vec<(u64, Vec<u8>)>,
}

impl<N: Nes> Session<N> {
    pub fn new(nes: N, map: Arc<GameMap>) -> Session<N> {
        let mut executor = Executor::default();
        executor.rock_pushes = map.pushes_rocks;
        Session {
            machine: Machine::new(nes),
            map,
            executor,
            ledger: FutureCreditLedger::default(),
            state: None,
            mask: ActionMask::default(),
            total_frames: 0,
            steps: 0,
            disabled_kinds: Vec::new(),
            clips: false,
            clips_allowed: true,
            split_swings: false,
            wand_forms: false,
            vetoed_wraps: Vec::new(),
            bomb_targets: None,
            bomb_catch: 0,
            on_demand: crate::cheats::OnDemand::NONE,
            recorder_facings: None,
            warp: None,
            ganon_opening: false,
            arrow_facings: None,
            candle_facings: None,
            vetoed_doorways: 0,
            walk_fence: false,
            open_clip: None,
            look_ahead: LookAhead::All,
            stash: None,
            rng_phase: None,
            entry_values: None,
            keep_option: false,
            last_option: None,
            unswung: Vec::new(),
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

    /// Logs every real frame's controller bytes from now on (`on`), or stops and drops the log; trials, swing and bomb
    /// checks and look-aheads log nothing (2.0.5.1: a rewritten visit written as a replay).
    pub fn set_input_log(&mut self, on: bool) {
        self.machine.inputs = on.then(Vec::new);
    }

    /// Counts every step by damage from now on (`on`), for a specialist whose reward pays swings by it
    /// (`reward.swing_damage`, docs/wand-swing-study.md 5): a monster two weapons kill on one frame counts all the
    /// health it had ([`crate::ledger::FrameLog::by_damage`]), and [`Change::count`] tells the swings' hits from the
    /// other weapons', each swing's shot and fire followed to their end. Off (the default) counts as before.
    pub fn set_count_by_damage(&mut self, on: bool) {
        self.machine.hits.by_damage = on;
        self.ledger.by_damage = on;
    }

    pub fn counts_by_damage(&self) -> bool {
        self.ledger.by_damage && self.machine.hits.by_damage
    }

    /// Credits a step only with the health Link's weapons took from now on (`on`; `reward.weapon_hits_only`): a monster
    /// that leaves by itself (a despawn, a dive) or starts over as it was born is no hit. `Change::observed` still
    /// holds it. Off (the default), and in a session that counts by damage, nothing changes.
    pub fn set_weapon_hits_only(&mut self, on: bool) {
        self.ledger.weapon_hits_only = on;
    }

    /// The controller bytes logged since the last call ([`Session::set_input_log`]); empty when not logging.
    pub fn take_inputs(&mut self) -> Vec<[u8; 2]> {
        self.machine.inputs.as_mut().map(std::mem::take).unwrap_or_default()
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

    /// Offer the split swing where it works ([`crate::split::allow_splits`]); the env sets it from the family's
    /// `items: {split_swing}`. The mask is recomputed when it changes.
    pub fn set_split_swings(&mut self, on: bool) {
        if self.split_swings == on {
            return;
        }
        self.split_swings = on;
        self.refresh_mask();
    }

    /// The family's split switch ([`Session::set_split_swings`]).
    pub fn split_swings(&self) -> bool {
        self.split_swings
    }

    /// Offer the wand's forms where they work ([`crate::wand::allow_forms`]); the env sets it from the family's
    /// `items: {wand}`, a 100% task's. The mask is recomputed when it changes.
    pub fn set_wand_forms(&mut self, on: bool) {
        if self.wand_forms == on {
            return;
        }
        self.wand_forms = on;
        self.refresh_mask();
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

    /// The monsters a weapon bomb must be expected to hurt (0 lifts the limit: the `bomb_catch` field's rule); the
    /// mask is recomputed when it changes.
    pub fn set_bomb_catch(&mut self, at_least: u8) {
        if self.bomb_catch == at_least {
            return;
        }
        self.bomb_catch = at_least;
        self.refresh_mask();
    }

    /// What is offered on demand ([`Session::act`] writes the unit in when it is chosen); the mask is recomputed when
    /// it changes.
    pub fn set_on_demand(&mut self, on_demand: crate::cheats::OnDemand) {
        if self.on_demand == on_demand {
            return;
        }
        self.on_demand = on_demand;
        self.refresh_mask();
    }

    /// The whirlwind step the engine plays here (round 36's dock warp, round 40's whirlwind macro; None: none); the
    /// mask is recomputed when it changes.
    pub fn set_warp(&mut self, warp: Option<Warp>) {
        if self.warp == warp {
            return;
        }
        self.warp = warp;
        self.executor.warp = warp;
        self.refresh_mask();
    }

    /// The route plays the opening walk-stab in Ganon's room (the `ganon_opening` field's); the mask is recomputed
    /// when it changes.
    pub fn set_ganon_opening(&mut self, on: bool) {
        self.executor.ganon_lead_in &= on;
        if self.ganon_opening != on {
            self.ganon_opening = on;
            self.refresh_mask();
        }
    }

    /// Invisible Ganon is no enemy near for the executor's `enemy-near` (`obs.ganon_masked`, GanonScout, Dec 8;
    /// `crate::executor::Executor::ganon_unseen`).
    pub fn set_ganon_masked(&mut self, on: bool) {
        self.executor.ganon_unseen = on;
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

    /// Fences every lying clock (2.0.4.0's clock rule, [`Session`]'s `walk_fence`); the mask is recomputed when it
    /// changes.
    pub fn set_walk_fence(&mut self, fence: bool) {
        if self.walk_fence == fence {
            return;
        }
        self.walk_fence = fence;
        self.executor.walk_fence = fence;
        self.refresh_mask();
    }

    /// The power bracelet's rocks (`crate::rocks`; on in the sessions of a map whose route pushes one,
    /// [`GameMap::pushes_rocks`], off in every other): MOVE N or S is offered wherever it pushes the room's rock or
    /// follows its slide (`crate::rocks::allow_pushes`), and the executor holds such a MOVE behind the sliding rock until
    /// it comes to rest (`Executor::rock_pushes`). The mask is recomputed when it changes.
    pub fn set_rock_pushes(&mut self, on: bool) {
        if self.executor.rock_pushes == on {
            return;
        }
        self.executor.rock_pushes = on;
        self.refresh_mask();
    }

    /// Plays `map` from now on (phase X: the map of the route an episode plays, `GameMap::route_map`); the state and
    /// the mask are rebuilt when it is another.
    pub fn set_map(&mut self, map: Arc<GameMap>) {
        if Arc::ptr_eq(&self.map, &map) {
            return;
        }
        self.executor.rock_pushes = map.pushes_rocks;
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

    /// What the last `load` of a pre-entry state left in the bytes the room entry reads (round 45: the layout a
    /// curriculum track is explored in); None for any other start or after a `restore`.
    pub fn entry_values(&self) -> Option<crate::room_entry::EntryValues> {
        self.entry_values
    }

    /// Writes the RNG register `phase` steps after reset (`crate::rng::write`) at the current frame, no
    /// emulation, and rebuilds the state and mask; `rng_phase` becomes `phase`.
    pub fn write_rng(&mut self, phase: u32) -> &Arc<GameView> {
        rng::write(&mut self.machine.nes, phase);
        self.rng_phase = Some(phase);
        self.rebuild();
        self.state()
    }

    /// Loads a machine state that has no watch of its own (power on, a state the emulator alone wrote):
    /// [`Session::load_watched`] of it, never watched.
    pub fn load<R: Rng + ?Sized>(
        &mut self,
        state: &N::State,
        opts: &LoadOptions,
        rng: &mut R,
    ) -> Result<&Arc<GameView>, ZeldaError> {
        self.load_watched(state, &Watch::default(), opts, rng)
    }

    /// Loads a machine state saved with `watch` (its state file's, `crate::state_file`; one never watched for a file
    /// without), applies randomization and overrides, and gains control of Link.
    ///
    /// **What becomes of the saved watch** (the owner, Dec 3: "The observation's per-frame memory is saved in state
    /// files"):
    /// - **A pre-entry state** (a door, `room_entry::is_pre_entry`) starts unwatched, whatever its file holds. Its
    ///   slot memories are of the room before, which the entry clears (asm:Room_EnterCommon zeroes `$300-$51F`;
    ///   [`Watch::frame`] starts a slot afresh on the new room's object). Its belief is over the chase state, which a
    ///   reset's entry draw rewrites (`room_entry::EntryDraw`), and the spawn draw, the fresh room and the banked
    ///   kills make the room another than the one the saved frames led to. (The game itself keeps the chase state
    ///   across a door, and live play its belief; a load that writes nothing could keep that one memory. It is
    ///   dropped too, so that every door state starts alike, with a watch in its file or without.) So a door state
    ///   loads exactly as it did before files held a watch.
    /// - **A state inside a room** keeps it: nothing this load writes there is what a memory stands for. The random
    ///   register (`randomize_rng`): the memories hold what was seen, and their chances already take the register's
    ///   phase as unknown. The spawn draw, the fresh room, the banked kills and the entry draw: written to pre-entry
    ///   states only. An override of a byte a memory stands for ([`Watch::remembers`]: a monster slot's bytes, the
    ///   chase state, the frame counter, the level, room and room item bytes the treasure carrier was seen by) forgets
    ///   the watch whole; any other (hearts, the bag, the counters) leaves it.
    ///
    /// The frames this load runs to gain control are watched on top of it, as live play's are. A caller that writes
    /// RAM after the load (`apply_ram`: a training reset's hearts, bombs, keys and drop counters) is held to the same
    /// rule: `SpecialistEnv::reset` forgets the watch on a value [`Watch::remembers`].
    pub fn load_watched<R: Rng + ?Sized>(
        &mut self,
        state: &N::State,
        watch: &Watch,
        opts: &LoadOptions,
        rng: &mut R,
    ) -> Result<&Arc<GameView>, ZeldaError> {
        let nes = &mut self.machine.nes;
        nes.restore(state);
        self.executor.reset();
        self.ledger.clear();
        self.open_clip = None;
        self.rng_phase = None;
        self.entry_values = None;
        if opts.randomize_rng {
            let phase = rng::draw_phase(rng);
            rng::write(nes, phase);
            self.rng_phase = Some(phase);
        }
        let pre_entry = is_pre_entry(|a| nes.peek(a));
        if pre_entry {
            let source = if opts.randomize_rng {
                if opts.entry.as_ref().is_some_and(|entry| entry.draw(nes, rng)) {
                    crate::room_entry::EntrySource::Rule
                } else {
                    randomize_spawn(nes, rng);
                    crate::room_entry::EntrySource::Uniform
                }
            } else {
                crate::room_entry::EntrySource::Saved
            };
            let rule = opts.entry.as_ref().map(|entry| &*entry.rule);
            self.entry_values = Some(crate::room_entry::EntryValues::read(&*nes, rule, source));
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
        if pre_entry || opts.overrides.iter().any(|&(var, _)| Watch::remembers(var.addr())) {
            self.machine.watch.reset();
        } else {
            self.machine.watch.clone_from(watch);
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

    /// Forgets the watch (the machine was replaced underneath the session: the console reset).
    pub fn reset_watch(&mut self) {
        self.machine.watch.reset();
    }

    /// Takes `watch` as the session's (the machine was replaced underneath it by a savestate, which carried this
    /// one; one never watched for a savestate without).
    pub fn set_watch(&mut self, watch: &Watch) {
        self.machine.watch.clone_from(watch);
    }

    /// Takes the observation's memory of hidden-position objects after an observation (`watch::LastSeen`): saved with
    /// the watch from here on; the state already built keeps the one before (no frame or state changes).
    pub fn set_last_seen(&mut self, last_seen: crate::watch::LastSeen) {
        self.machine.watch.set_last_seen(last_seen);
    }

    /// Holds the raw controller byte for one real frame through the machine (the frame counter and the watch see it),
    /// without rebuilding the state: movie playback, which rebuilds once at its end.
    pub fn run_frame(&mut self, buttons: u8) {
        self.machine.step(buttons, 1);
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
        self.press_pads(buttons, 0, frames)
    }

    /// [`Session::press`] with `buttons2` held on controller 2 as well (`LiveGame.step`: the Up+A trick).
    pub fn press_pads(&mut self, buttons: u8, buttons2: u8, frames: u32) -> &Arc<GameView> {
        self.machine.step_pads(buttons, buttons2, frames);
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
            watch: self.machine.watch.clone(),
        }
    }

    /// Resumes a snapshot without stepping (steps, total frames and the watch come from the snapshot).
    pub fn restore(&mut self, snapshot: &SessionSnapshot<N::State>) -> &Arc<GameView> {
        self.machine.nes.restore(&snapshot.machine);
        self.machine.watch.clone_from(&snapshot.watch);
        self.executor.was_in_cave = snapshot.was_in_cave;
        self.executor.just_exited_cave = snapshot.just_exited_cave;
        self.total_frames = snapshot.total_frames;
        self.steps = snapshot.steps;
        self.ledger.clear();
        self.open_clip = None;
        self.rng_phase = None;
        self.entry_values = None;
        self.rebuild();
        self.state()
    }

    /// An exact checkpoint of the session mid-episode (unlike `snapshot`, it keeps the frame counter and the credit
    /// ledger, so `resume` continues bit-identically).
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
        self.machine.watch.clone_from(&s.watch);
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
                    inputs: self.machine.inputs.take(),
                });
            }
            (false, true) => {
                let stash = self.stash.take().expect("simulating");
                self.machine.sink = stash.sink;
                self.machine.render = stash.render;
                self.executor.capture_pre_entry = stash.capture_pre_entry;
                self.machine.inputs = stash.inputs;
            }
            _ => {}
        }
    }

    pub fn simulating(&self) -> bool {
        self.stash.is_some()
    }

    /// Executes one option and returns what changed (a plain WAIT as the WAIT toward Link's facing,
    /// [`Action::resolved`], which the change reports). An action offered on demand ([`Session::set_on_demand`]) and
    /// allowed by the mask gets its unit written in first (one bomb, one rupee, the blue candle's flame:
    /// `HasUsedCandle` cleared, [`crate::cheats::CheatItem::byte`]), which the change's `previous` holds and
    /// `on_demand` names; a masked one (a lenient caller) is played as the game would, with nothing written. An
    /// on-demand bomb comes selected on B as well, part of the same cheat: the empty bag is what took bombs off B
    /// (asm:StatusBar_CheckMissingItem reselects every frame the selected slot is empty), so without it every cheated
    /// bomb cost a trip to the item screen (124 frames; the owner, Dec 8: "when cheating a bomb, the agent menus to
    /// select it. That was not intended."). When the option fails, what was written for it is taken out again (no
    /// unit in RAM the ledger never hears of).
    pub fn act(&mut self, action: Action) -> Result<Change, ZeldaError> {
        let on_demand = if self.on_demand.offers(action.kind) && self.mask.is_allowed(&action) {
            crate::cheats::CheatItem::of_kind(action.kind)
        } else {
            None
        };
        let mut before = 0;
        let mut deselected = None;
        if let Some(item) = on_demand {
            let state = self.state.as_ref().ok_or(ZeldaError::NotLoaded)?;
            before = item.count(state);
            let selected = state.var(Var::SelectedItem);
            self.machine.set_var(item.var(), item.byte(before + 1));
            if let Some(slot) = crate::submenu::slot(action.kind).filter(|_| item == crate::cheats::CheatItem::Bombs)
                && i32::from(slot) != selected
            {
                deselected = u8::try_from(selected).ok();
                self.machine.set_var(Var::SelectedItem, slot);
            }
            self.rebuild();
        }
        let prev = self.state.clone().ok_or(ZeldaError::NotLoaded)?;
        let action = action.resolved(&prev);
        let (total, steps) = (self.total_frames, self.steps);
        self.executor.dock_clips = self.clips_effective();
        // The opening's line is walked for the SWORD W of a mask that forced it (`compute_mask`'s test, the same state).
        let shoved = prev.var(crate::Var::LinkShoveDir) != 0;
        self.executor.ganon_opening = self.ganon_opening
            && action == OPENING
            && !shoved
            && self.mask.is_allowed(&action)
            && crate::objectives::ganon_opening(&prev);
        // Its lead-in (Up on the frames after this action with no buttons of their own) where the opening could be
        // forced at the next decision.
        self.executor.ganon_lead_in = self.opening_armed(&prev);
        let swings = matches!(action.kind, ActionKind::Sword | ActionKind::Beams | ActionKind::Arrow);
        self.unswung = self.unswung_catches(swings);
        let result = match self.executor.execute(&mut self.machine, &action, &prev, &mut capture(total, steps)) {
            Ok(result) => result,
            Err(e) => {
                if let Some(item) = on_demand
                    && self.machine.nes.peek(item.var().addr()) == item.byte(before + 1)
                {
                    self.machine.set_var(item.var(), item.byte(before));
                    if let Some(selected) = deselected {
                        self.machine.set_var(Var::SelectedItem, selected);
                    }
                    self.rebuild();
                }
                return Err(e);
            }
        };
        Ok(self.finish_option(prev, action, result, on_demand))
    }

    /// Plays a swing with the wand in it (`crate::wand`), with or without the sword, and returns what changed: what
    /// [`Self::act`] does with SWORD's and BEAMS' WAND forms, and the one way to swing the wand alone while the sword
    /// is free, which no mask offers (the study's control, docs/wand-swing-study.md). Played whether the mask offers it
    /// or not: as the game would, no swing where the buttons can't make one. The change's `action` is SWORD's form
    /// in the swing's direction; [`Change::wand`] holds what swung.
    pub fn swing_wand(&mut self, swing: WandSwing) -> Result<Change, ZeldaError> {
        let prev = self.state.clone().ok_or(ZeldaError::NotLoaded)?;
        let (total, steps) = (self.total_frames, self.steps);
        self.executor.dock_clips = self.clips_effective();
        self.executor.ganon_lead_in = self.opening_armed(&prev);
        // The rod is a swing to a pending bomb's target (`crate::ledger::SWING_BITS`), as the sword is.
        self.unswung = self.unswung_catches(true);
        let result = self.executor.execute_wand(&mut self.machine, swing, &prev, &mut capture(total, steps))?;
        let form = if swing.split { crate::actions::Form::WandSplit } else { crate::actions::Form::Wand };
        let action = Action { kind: ActionKind::Sword, direction: swing.direction, duration: 0, form };
        Ok(self.finish_option(prev, action, result, None))
    }

    /// The part of [`Session::act`] after its frames played: the step and frame counts, the new state (and the
    /// cave-mouth flag), the mask, the open clip and the [`Change`] (`Change::new`: the hit log, the credit ledger,
    /// the look-ahead). [`Session::close_played`] closes a step played by hand with it.
    fn finish_option(
        &mut self,
        prev: Arc<GameView>,
        action: Action,
        result: OptionResult,
        on_demand: Option<crate::cheats::CheatItem>,
    ) -> Change {
        if self.keep_option {
            self.last_option = Some(result.clone());
        }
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
        let unswung = std::mem::take(&mut self.unswung);
        let mut change = Change::new(
            &mut self.machine,
            prev,
            curr.clone(),
            action,
            result,
            self.mask,
            &mut self.ledger,
            self.look_ahead,
            &unswung,
        );
        change.clip_finished_by_move = finished;
        change.on_demand = on_demand;
        self.state = Some(curr);
        change
    }

    /// Keep every action's option from now on (`on`), or none ([`Session::take_option`]).
    pub fn set_keep_option(&mut self, on: bool) {
        self.keep_option = on;
        self.last_option = None;
    }

    /// The last action's option, kept while [`Session::set_keep_option`] is on.
    pub fn take_option(&mut self) -> Option<OptionResult> {
        self.last_option.take()
    }

    /// Starts a step played by hand (reward play, `crate::by_hand`): the frames from here to
    /// [`Session::close_played`] are its, as an option's frames are the executor's (the hit log emptied, no pre-entry
    /// snapshot kept). The state the step starts from is [`Session::state`] until it closes.
    pub fn begin_played(&mut self) {
        self.executor.last_pre_entry = None;
        self.machine.hits.clear();
        self.unswung = self.unswung_catches(true);
    }

    /// [`crate::change::unswung_catches`] from the machine as it stands, under `LookAhead::All` alone (the swing-step
    /// charge is training's); `swings`: the step about to play swings.
    fn unswung_catches(&mut self, swings: bool) -> Vec<(u64, Vec<u8>)> {
        if self.look_ahead != LookAhead::All {
            return Vec::new();
        }
        crate::change::unswung_catches(&mut self.machine, &self.ledger, swings)
    }

    /// One real frame of a step played by hand with `buttons` on controller 1 and `buttons2` on controller 2: through
    /// the machine as the executor's frames go (the hit log, the watch, the frame sink and a recording see it), the
    /// state and the mask left as the step started ([`Session::close_played`] rebuilds them).
    pub fn play_frame(&mut self, buttons: u8, buttons2: u8) {
        self.machine.step_pads(buttons, buttons2, 1);
    }

    /// The game as the machine stands now, built without touching the session's state (which is the open step's
    /// start until it closes).
    pub fn view_now(&self) -> GameView {
        self.build_state()
    }

    /// Closes a step played by hand since [`Session::begin_played`]: `result` is the option the frames make (their
    /// count, the interrupt that ended them, the shield blocks, the menu frames, a split's play) and `action` the
    /// action the step is read as. The rest is [`Session::act`]'s own ([`Session::finish_option`]), so the
    /// [`Change`] is built as an action's is: the hit log, the credit ledger's settlement, the spoil judgement and the
    /// look-ahead's predictions. The cave flag is what the executor's wait for control leaves (a step that ended in
    /// game over leaves it).
    pub fn close_played(&mut self, action: Action, result: OptionResult) -> Result<Change, ZeldaError> {
        let prev = self.state.clone().ok_or(ZeldaError::NotLoaded)?;
        let action = action.resolved(&prev);
        let mode = self.machine.read(crate::executor::ADDR_MODE);
        if !crate::executor::is_game_over_mode(mode) {
            self.executor.was_in_cave = mode == MODE_CAVE;
        }
        Ok(self.finish_option(prev, action, result, None))
    }

    /// Executes `action` as a trial (act modes' foresight, `policy::act::Foresight`, and the lab's tried labels) and
    /// comes back to exactly where the session stood: the machine (RAM, the game's random numbers, CPU and PPU), the
    /// frame and step counters, the credit ledger, the state, the mask, the open clip and the last pre-entry snapshot.
    /// It runs in simulation mode (nothing rendered, published or paced; a recording is cut back to the restore point)
    /// without the weapon look-ahead (only Link's health is wanted). `rng_phase`: first write the game's random
    /// numbers at this phase ([`crate::rng::write`]), a redrawn future; None: the game's own future.
    ///
    /// An action shorter than [`MIN_TRIAL_FRAMES`] is judged on that many frames: frames of no buttons follow it, and
    /// what they cost counts as the action's (the lead's decision, 2.0.2.0: WAIT 0 is 1 frame and WAIT D 0 2, and
    /// a guard or planner judging them on those alone would almost never refuse them; the shortest action before
    /// schema 4 ran 4-5).
    ///
    /// `ahead` above 0 (the hit aid, docs/rust-actor.md "The hit aid"): instead, a clean action that leaves Link in
    /// the room is followed for so many frames, once standing still and once walking each way, until one of them is
    /// clean ([`TrialOutcome::caught`]: none was).
    pub fn trial(&mut self, action: Action, rng_phase: Option<u32>, ahead: u32) -> Result<TrialOutcome, ZeldaError> {
        self.trial_toward(action, rng_phase, ahead, None)
    }

    /// [`Session::trial`], and whether the action leaves the room by a way that is no exit of `objective`, the current
    /// state's ([`TrialOutcome::wrong_exit`]; false without one).
    pub fn trial_toward(
        &mut self,
        action: Action,
        rng_phase: Option<u32>,
        ahead: u32,
        objective: Option<&crate::objectives::Objective>,
    ) -> Result<TrialOutcome, ZeldaError> {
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
        let result = self.act(action);
        // The frames of no buttons up to the horizon, and what they cost: hearts, life, a Bubble's touch.
        let padded = match &result {
            Ok(change)
                if ahead == 0
                    && !change.state.game_over()
                    && self.machine.frame - start < u64::from(MIN_TRIAL_FRAMES) =>
            {
                self.machine.step(0, MIN_TRIAL_FRAMES - (self.machine.frame - start) as u32);
                let after = self.build_state();
                let rose = |var: Var| after.peek(var.addr()) > change.state.peek(var.addr());
                Some((
                    (change.state.health() - after.health()).max(0.0),
                    after.game_over(),
                    rose(Var::SwordBlockedLongTimer) || rose(Var::SwordBlocked),
                ))
            }
            _ => None,
        };
        let caught = ahead > 0
            && result.as_ref().is_ok_and(|c| {
                c.health_lost <= 0.0 && !c.state.game_over() && !c.bubble_touched() && !c.entered_room()
            })
            && !self.escapes(ahead);
        let frames = (self.machine.frame - start) as u32;
        self.resume(&checkpoint);
        self.look_ahead = look_ahead;
        self.set_simulating(simulating);
        self.executor.last_pre_entry = pre_entry;
        let change = result?;
        let (lost, over, touched) = padded.unwrap_or((0.0, false, false));
        Ok(TrialOutcome {
            health_lost: change.health_lost + lost,
            game_over: change.state.game_over() || over,
            blocked: change.bubble_touched() || touched,
            caught,
            left: change.entered_room().then(|| change.state.full_location()),
            wallmastered: change.wallmastered(),
            wrong_exit: objective.is_some_and(|o| crate::objectives::leaves_wrongly(&self.map, &change, o)),
            frames,
        })
    }

    /// Whether Link, from where the machine stands, can stand still or walk some one way for `frames` frames and
    /// lose neither health nor life nor his sword to a Bubble. Only for a trial: the machine is left where the last
    /// try ended.
    fn escapes(&mut self, frames: u32) -> bool {
        let from = self.machine.nes.snapshot();
        let before = Vitals::read(self.machine.ram());
        std::iter::once(0).chain(Direction::CARDINALS.map(direction_buttons)).any(|buttons| {
            self.machine.nes.restore(&from);
            self.machine.step(buttons, frames);
            Vitals::read(self.machine.ram()).kept(&before)
        })
    }

    /// Plays the swing `action` from here and comes back exactly as [`Session::trial`] does, with the weapon look-ahead
    /// on (a shot's hits are predicted as training credits them): what it hit ([`crate::swing_check::SwingTry`]).
    pub fn try_swing(&mut self, action: Action) -> Result<crate::swing_check::SwingTry, ZeldaError> {
        let checkpoint = self.checkpoint();
        let pre_entry = self.executor.last_pre_entry.take();
        let simulating = self.simulating();
        self.set_simulating(true);
        let look_ahead = std::mem::replace(&mut self.look_ahead, LookAhead::All);
        let result = self.act(action);
        self.resume(&checkpoint);
        self.look_ahead = look_ahead;
        self.set_simulating(simulating);
        self.executor.last_pre_entry = pre_entry;
        Ok(crate::swing_check::SwingTry::of(&result?))
    }

    /// Plays `first` from here, then `then` while `more` says so of the last step and fewer than `max_frames` frames
    /// were played, and comes back exactly as [`Session::trial`] does, with the weapon look-ahead on as training plays
    /// (2.0.5.1's demonstration rewrite: a bomb played ahead, a swing's window to the bombs' ends,
    /// `docs/demo-rewrite.md` §2). The steps' changes; an error on `first` is the call's, a later one ends the window.
    pub fn try_steps(
        &mut self,
        first: Action,
        then: Action,
        max_frames: u32,
        mut more: impl FnMut(&Change) -> bool,
    ) -> Result<Vec<Change>, ZeldaError> {
        let checkpoint = self.checkpoint();
        let pre_entry = self.executor.last_pre_entry.take();
        let simulating = self.simulating();
        self.set_simulating(true);
        let look_ahead = std::mem::replace(&mut self.look_ahead, LookAhead::All);
        let mut out = Vec::new();
        let mut result = self.act(first).map(|c| vec![c]);
        if let Ok(changes) = &mut result {
            let mut frames = 0;
            loop {
                let last = changes.last().expect("one step at least");
                frames += last.frames + last.menu_frames;
                // Every step is the caller's, the last one at the cap too.
                let go = more(last);
                if !go || frames >= max_frames {
                    break;
                }
                match self.act(then) {
                    Ok(c) => changes.push(c),
                    Err(_) => break,
                }
            }
            out = std::mem::take(changes);
        }
        self.resume(&checkpoint);
        self.look_ahead = look_ahead;
        self.set_simulating(simulating);
        self.executor.last_pre_entry = pre_entry;
        result.map(|_| out)
    }

    /// Plays the BOMB `action` from here and comes back ([`Session::try_steps`]): the bomb it laid and what its
    /// look-ahead credits ([`crate::bomb_check::BombTry`]); None when it laid none.
    pub fn try_bomb(&mut self, action: Action) -> Result<Option<crate::bomb_check::BombTry>, ZeldaError> {
        let changes = self.try_steps(action, action, 0, |_| false)?;
        Ok(crate::bomb_check::BombTry::of(&changes[0]))
    }

    /// Judges the swing `taken` at this decision ([`crate::swing_check::judge`], by this mask less `exclude`, each
    /// swing played with [`Session::try_swing`]); the session is left as it was. None for an action that is no swing,
    /// or can't be played.
    pub fn judge_swing(&mut self, taken: Action, exclude: &[Action]) -> Option<crate::swing_check::Judgement> {
        let mask = self.mask;
        let countable = crate::swing_check::countable(self.state.as_ref()?);
        crate::swing_check::judge(taken, &mask, exclude, countable, |a| self.try_swing(a).ok())
    }

    fn build_state(&self) -> GameView {
        let view = GameView::watched(
            &self.machine.ram_image(),
            self.machine.frame,
            self.executor.just_exited_cave,
            self.map.clone(),
            self.machine.watch.clone(),
        );
        match &self.state {
            Some(before) => view.following(before),
            None => view,
        }
    }

    fn rebuild(&mut self) {
        let state = Arc::new(self.build_state());
        self.mask = self.compute_mask(&state);
        self.state = Some(state);
    }

    fn compute_mask(&self, state: &GameView) -> ActionMask {
        let mut mask = compute_action_mask_on_demand(state, self.on_demand);
        if self.wand_forms {
            crate::wand::offer_alone(&mut mask, state);
            // The SWORD it adds keeps out of the fence as every other does; what the base mask fenced stays as it is.
            crate::actions::fence_clocks(&mut mask, state, &state.fenced_clocks());
        }
        if self.executor.rock_pushes {
            crate::rocks::allow_pushes(&mut mask, state);
        }
        if self.walk_fence {
            crate::actions::fence_clocks(&mut mask, state, &crate::game::lying_clocks(&state.ram()[..0x800]));
        }
        if let Some(facings) = self.recorder_facings {
            mask.disallow_kind(ActionKind::Recorder);
            if facings & state.link.direction.value() != 0 && crate::actions::recorder_playable(state) {
                mask.allow(ActionKind::Recorder, None);
            }
        }
        // Round 40: the whirlwind macro's RECORDER, wherever the sequence plays from Link's position, whatever he faces.
        if let Some(Warp::Whirlwind { level }) = self.warp {
            mask.disallow_kind(ActionKind::Recorder);
            if crate::whirlwind::macro_facing(state, level).is_some() {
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
        // A shove's MOVE is the shove's (it stops at the room bound, never in a doorway: `Executor::run_shove`).
        let shoved = state.var(crate::Var::LinkShoveDir) != 0;
        for d in crate::actions::CARDINALS {
            if !shoved && self.vetoed_doorways & d.value() != 0 && state.at_doorway_mouth(d) {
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
        if self.bomb_catch > 0 {
            for d in mask.directions(ActionKind::Bomb) {
                if crate::darknut_rules::bomb_catch(state, d) < self.bomb_catch {
                    mask.disallow(ActionKind::Bomb, d);
                }
            }
        }
        // The wand's forms, then the split swing, last of the per-direction rules (each is offered for a kind, every
        // direction it has).
        if self.wand_forms {
            crate::wand::allow_forms(&mut mask, state);
        }
        if self.split_swings {
            let mut clocks = state.fenced_clocks();
            if self.walk_fence {
                clocks.extend(crate::game::lying_clocks(&state.ram()[..0x800]));
            }
            crate::split::allow_splits(&mut mask, state, &clocks);
        }
        // The dock masks wait out a shove: its MOVE is the shove's (`Executor::run_shove` plays any timed action
        // so), and their MOVE S or step-off sword would not be what runs (FableNoops, Nov 28).
        match self.warp {
            _ if shoved => {}
            Some(Warp::Dock { level, unaided: false }) => {
                if let Some(only) = dock_warp_mask(state, level, self.clips_effective()) {
                    mask = only;
                }
            }
            Some(Warp::Dock { level, unaided: true }) => unaided_dock_mask(&mut mask, state, level, self.clips_effective()),
            Some(Warp::Whirlwind { .. }) | None => {}
        }
        // The opening walk-stab (GanonScout, Dec 8): SWORD W alone where it is armed (`opening_armed`), which the
        // executor plays as the whole line. The base mask may not offer SWORD at control (the swing is not ready on the
        // fight's first frames); the walk gives it the time.
        if self.opening_armed(state)
            && !shoved
            && crate::objectives::ganon_opening(state)
        {
            mask = ActionMask::default();
            mask.allow(ActionKind::Sword, Some(Direction::W));
        }
        mask
    }

    /// The route's opening walk-stab could be forced in `state`'s fight: the macro on, the sword there, uncursed (a
    /// Bubble's curse: the swing would be no stab) and not switched off by the task.
    fn opening_armed(&self, state: &GameView) -> bool {
        self.ganon_opening
            && !state.is_sword_blocked()
            && state.sword() != crate::enums::SwordKind::None
            && !self.disabled_kinds.contains(&ActionKind::Sword)
    }
}

/// The action the opening walk-stab is offered as (GanonScout, Dec 8; `crate::objectives::ganon_opening`): SWORD W, the
/// stab at the line's end, which the executor plays after walking the line (`crate::executor::Executor::ganon_opening`).
const OPENING: Action =
    Action { kind: ActionKind::Sword, direction: Direction::W, duration: 0, form: crate::actions::Form::Plain };

/// The mask of a dock warp (round 36, docs/routes/d3first.md "The wrong warps"), played by the engine once Link
/// reaches it, while its whirlwind is still to be called (`crate::whirlwind::Plan::Play`); None elsewhere (the mask
/// as it is). On the land below the dock's row W of the dock, CLIP N into the water only (with clips on:
/// [`clips::dock_clip_target`]), or MOVE E only where Link's X is below [`clips::DOCK_CLIP_WEST_BOUND`] (too near the
/// screen's W edge for the plays: on to the clip's legal X beyond it; the owner, Dec 3); in the water on the row,
/// RECORDER only (the executor plays every play the whirlwind's index needs and waits for the pickup:
/// `Executor::run_warp`); on the dock below its trigger after the raft's ride down, MOVE S only (any other first step
/// puts Link on the trigger, and the raft takes him back up: asm:Dock_Update). Two of them give way to what would
/// otherwise get Link hit (round 36, the dock warps with the monsters live, docs/routes/d3first-walks-c.md §3): on
/// the dock, SWORD S instead of the step off while a monster stands on the land below it (its touch there knocks Link
/// back onto the dock's trigger and the raft takes him up; waiting lets it reach him on the dock), and on the water
/// spot WAIT instead of the plays while a shot is in the air (a Zora's fireball or an Octorok's rock: hit during the
/// plays, he is knocked off the whirlwind's row and it goes by, `Plan::Missed`, none again until the room is entered
/// again). The clip is not held back: waiting on the land beside an Octorok gets him hit there.
fn dock_warp_mask(state: &GameView, level: u8, clips_on: bool) -> Option<ActionMask> {
    use crate::whirlwind::{Plan, dock_plan};
    if state.level() != 0 || !matches!(dock_plan(state, level), Plan::Play { .. } | Plan::Wait { .. }) {
        return None;
    }
    let (dock_x, row) = state.room().dock()?;
    let (x, y) = (state.link.position.x, state.link.position.y);
    let shot_out = !state.projectiles.is_empty();
    let mut only = ActionMask::default();
    if clips::on_dock_spot(state) {
        if crate::whirlwind::dock_facing(state, level).is_none() {
            return None;
        }
        if shot_out {
            only.allow(ActionKind::Wait, Some(crate::actions::facing(state)));
        } else {
            only.allow(ActionKind::Recorder, None);
        }
    } else if clips_on && clips::dock_clip_target(state).is_some() {
        if x < clips::DOCK_CLIP_WEST_BOUND {
            only.allow(ActionKind::Move, Some(Direction::E));
        } else {
            only.allow(ActionKind::Clip, Some(Direction::N));
        }
    } else if x == dock_x && (row + 1..row + 8).contains(&y) {
        // The land tile the step off the dock ends on: a monster within a tile and a half of it touches Link there.
        let below = (dock_x, row + 16);
        let blocked = state.enemies.iter().any(|e| {
            e.id != crate::enums::enemy::ZORA
                && (e.position.x - below.0).abs() < 24
                && (e.position.y - below.1).abs() < 24
        });
        if blocked {
            only.allow(ActionKind::Sword, Some(Direction::S));
        } else {
            only.allow(ActionKind::Move, Some(Direction::S));
        }
    } else {
        return None;
    }
    Some(only)
}

/// The dock warp unaided (round 40, routes.yaml `macros: {unaided_docks: true}`; the owner, Nov 23: the next team
/// "gets no help from swords or dodging [...] it's ok to mask it if it wouldn't perform the trick correctly"): the
/// plays of [`dock_warp_mask`] are offered where Link's position lets them work, beside the family's own actions,
/// and the network chooses the moment; no monster or shot changes the mask. In the water on the dock's row RECORDER
/// (the whole sequence, `Executor::run_warp`); where the block clip into the water is legal (clips on) CLIP N, but
/// not below [`clips::DOCK_CLIP_WEST_BOUND`] (too near the screen's W edge for the plays: the owner, Dec 3); on the
/// dock below its trigger after the raft's ride down MOVE S, and no MOVE N, W or E (each puts Link on the trigger
/// and the raft takes him back up: asm:Dock_Update). While the whirlwind is still to be called, or out and still to be
/// met in the water ([`crate::whirlwind::dock_plan`]); elsewhere the mask is left as it is.
fn unaided_dock_mask(mask: &mut ActionMask, state: &GameView, level: u8, clips_on: bool) {
    use crate::whirlwind::{Plan, dock_plan};
    if state.level() != 0 || !matches!(dock_plan(state, level), Plan::Play { .. } | Plan::Wait { .. }) {
        return;
    }
    let Some((dock_x, row)) = state.room().dock() else { return };
    let (x, y) = (state.link.position.x, state.link.position.y);
    if clips::on_dock_spot(state) {
        if crate::whirlwind::dock_facing(state, level).is_some() {
            mask.allow(ActionKind::Recorder, None);
        }
    } else if clips_on && x >= clips::DOCK_CLIP_WEST_BOUND && clips::dock_clip_target(state).is_some() {
        mask.allow(ActionKind::Clip, Some(Direction::N));
        // On the clip's column a MOVE W or E ends before its first frame (`Executor::run_timed`): not offered there.
        if state.var(crate::Var::LinkGridOffset) == 0 && clips::on_dock_column(state.room(), x, y) {
            mask.disallow(ActionKind::Move, Direction::W);
            mask.disallow(ActionKind::Move, Direction::E);
        }
    } else if x == dock_x && (row + 1..row + 8).contains(&y) {
        for d in [Direction::N, Direction::W, Direction::E] {
            mask.disallow(ActionKind::Move, d);
        }
        mask.allow(ActionKind::Move, Some(Direction::S));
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
        watch: m.watch.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cheats::OnDemand;
    use crate::executor::STUN_FLAG;
    use crate::executor::tests::{Script, object, playable, scripted};

    /// A playable dungeon frame with a Stalfos to bomb, the bag empty and B on `selected`; from the first frame the
    /// action plays Link is stunned for good, so the option fails (`ZeldaError::LinkNeverControllable`).
    fn failing_bomb(selected: u8) -> Session<Script> {
        let mut ram = playable();
        object(&mut ram, 3, crate::enums::enemy::STALFOS, 160, 140);
        (ram[Var::Bombs.addr() as usize], ram[Var::SelectedItem.addr() as usize]) = (0, selected);
        let mut s = Session::new(scripted(ram, |_, ram| ram[0xAC] = STUN_FLAG).nes, Arc::new(GameMap::builtin()));
        s.set_on_demand(OnDemand { bomb: true, ..OnDemand::NONE });
        s.apply_ram(&[]);
        s
    }

    /// [`Vitals`] against the game's own bytes: a hit borrows from the whole hearts ($66F, $670; asm:Link_BeHarmed), a
    /// Bubble's touch loads its timers up ($4C to $10, $52E set), and a heart taken, a timer running down or nothing at
    /// all costs nothing; dying does whatever the hearts say.
    #[test]
    fn vitals_see_a_hit_a_touch_and_a_death_and_nothing_else() {
        let ram = |hearts: u8, partial: u8, long: u8, red: u8, mode: u8| {
            let mut ram = [0u8; 0x800];
            (ram[0x66F], ram[0x670], ram[0x4C], ram[0x52E], ram[0x12]) = (hearts, partial, long, red, mode);
            Vitals::read(&ram)
        };
        let before = ram(0x94, 0x70, 0x0C, 0, 5);
        for (after, kept, what) in [
            (ram(0x94, 0x70, 0x0C, 0, 5), true, "nothing"),
            (ram(0x94, 0x30, 0x0C, 0, 5), false, "a hit within the last heart"),
            (ram(0x93, 0xF0, 0x0C, 0, 5), false, "a hit that borrows a whole heart"),
            (ram(0x95, 0x70, 0x0C, 0, 5), true, "a heart taken"),
            (ram(0xA5, 0x70, 0x0C, 0, 5), true, "a container"),
            (ram(0x94, 0x70, 0x03, 0, 5), true, "the timer running down"),
            (ram(0x94, 0x70, 0x10, 0, 5), false, "a second touch"),
            (ram(0x94, 0x70, 0x0C, 1, 5), false, "a red Bubble's touch"),
            (ram(0x94, 0x70, 0x0C, 0, 0x11), false, "dying"),
            (ram(0x94, 0x70, 0x0C, 0, 7), true, "out by a door"),
            (Vitals { held: true, ..ram(0x94, 0x70, 0x0C, 0, 5) }, false, "in a Wallmaster's hand"),
        ] {
            assert_eq!(after.kept(&before), kept, "{what}");
        }
    }

    /// An on-demand BOMB whose option fails takes back everything written for it: the bomb ($658) and, when the
    /// write moved B onto bombs, the selection ($656) too; with B already on bombs nothing is written there, so
    /// nothing is put back.
    #[test]
    fn a_failed_on_demand_bomb_takes_back_the_bomb_and_the_selection() {
        for selected in [0u8, 5, 1] {
            let mut s = failing_bomb(selected);
            let bomb = Action::parse("BOMB E").unwrap();
            assert!(s.mask().is_allowed(&bomb), "B on {selected}: BOMB E offered on demand");
            assert!(s.act(bomb).is_err(), "B on {selected}: the stun never ends");
            let ram = &s.nes().ram;
            assert_eq!(ram[Var::Bombs.addr() as usize], 0, "B on {selected}: the bomb taken back");
            assert_eq!(ram[Var::SelectedItem.addr() as usize], selected, "B on {selected}: the selection as it was");
            assert_eq!(s.state().var(Var::SelectedItem), i32::from(selected), "B on {selected}: the state rebuilt");
        }
    }
}

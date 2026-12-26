//! Reward play (`docs/reward-play.md`): a person plays the game on a training env's own machine and every step he
//! plays is scored by that env, the code training runs.
//!
//! [`RewardPlay`] holds one [`SpecialistEnv`] over a recording [`PoolNes`], the game he plays. Each frame he presses
//! goes through [`RewardPlay::close_before`] (the [`Segmenter`] closes the step the frame doesn't continue, and the env
//! scores it: `SpecialistEnv::step_played`) and [`RewardPlay::play`] (a step opens where Link takes input; the frame
//! plays through `Session::play_frame`: recorded, rendered). The live env is never rewound. A shadow env of the same
//! task over another machine with no recording plays each step's labelled action from the step's start
//! (`SpecialistEnv::step`, the network's way): what the network would be paid for that action there, and whether his
//! inputs are exactly its inputs (then the live step takes the executor's own option, so it is training's step).
//!
//! An episode is the room's family's task, started where Link stands (`SpecialistEnv::restore_inside`, the session's
//! step and frame counts zeroed as at a reset) whenever none runs, and a new one when Link enters a room of another
//! family, as a chain cuts a run.

use super::envs::record_rewards;
use super::nes::{PoolNes, PoolState, PoolStore};
use super::thinking::{self, Tables};
use env::config::{GameData, SpecialistConfig};
use env::specialist_env::{EnvOptions, EnvSnapshot, SpecialistEnv, StepResult};
use env::{EnvError, StateStore};
use rand_chacha::rand_core::SeedableRng;
use replay::{Event, Names, RecordOptions, Source, Thought};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use zelda::actions::{NUM_DIRECTIONS, NUM_DURATIONS, NUM_KINDS};
use zelda::by_hand::{self, Played, Reading, Segmenter};
use zelda::cheats::ItemCounts;
use zelda::{Action, ActionKind, Direction, GameView, LoadOptions, MapLocation, Nes};

/// The env reward play scores with: a family's task on the recording machine.
pub type PlayEnv<N, St> = SpecialistEnv<PoolNes<N>, PoolStore<St>>;
type Snapshot<N> = EnvSnapshot<PoolState<<N as Nes>::State>>;

/// The route whose tasks hold 2.0.6.0's reward settings (`docs/reward-play.md` §3).
pub const REWARD_ROUTE: &str = "d3first";
/// The episode label `SpecialistEnv::restore` gives reward play's episodes.
const EPISODE: &str = "reward-play";
/// RAM of the controller bytes (asm:Input_ReadOneController: pressed and held, both pads): no game state.
const PADS: std::ops::RangeInclusive<usize> = 0xF8..=0xFB;
const ADDR_MODE: usize = 0x12;
const ADDR_LEVEL: usize = 0x10;
const ADDR_LOCATION: usize = 0xEB;

/// The labelled action played by the executor from the step's start (`docs/reward-play.md` §4).
#[derive(Clone, Debug)]
pub struct Network {
    pub frames: u32,
    pub total: f64,
    pub terms: Vec<(&'static str, f64)>,
    /// Its machine ends where his does (RAM, the controller bytes left out).
    pub same_end: bool,
}

/// One step as reward play read and scored it.
#[derive(Clone, Debug)]
pub struct StepReport {
    /// Steps scored this session, this one included.
    pub index: u64,
    /// The recording's input frames where the step started and ended.
    pub start: u32,
    pub end: u32,
    pub action: Action,
    pub reading: Reading,
    /// His inputs are the labelled action's, frame for frame: scored with the executor's own option.
    pub exact: bool,
    /// An exact step whose terms differ from the network's: a bug in reward play, shown as such.
    pub mismatch: bool,
    /// The label is no action the network's mask offered here.
    pub masked: bool,
    /// The episode restarted inside this room (a stall ending, a family's change mid-room, a savestate): no
    /// training episode starts here.
    pub inside: bool,
    pub terms: Vec<(&'static str, f64)>,
    pub total: f64,
    /// The network's play of the label (None: not played, an exact step, or it could not play).
    pub network: Option<Network>,
    /// The episode's ending and outcome, when the step ended it.
    pub ending: Option<(String, &'static str)>,
    /// The env could not score the step (its episode is restarted): why.
    pub error: Option<String>,
    pub family: String,
    pub episode: u32,
    /// The route step the step was played on (before it) and after it.
    pub route_step: Option<usize>,
    pub next_step: Option<usize>,
    pub room: MapLocation,
    pub health: (f64, f64),
    /// What training's ledger would have granted after the step (the tool never writes it: natural items).
    pub would_grant: ItemCounts<i32>,
}

/// Where the game stands now, for the panel.
#[derive(Clone, Debug, Default)]
pub struct Now {
    pub frame: u32,
    pub room: Option<MapLocation>,
    pub episode: Option<u32>,
    pub family: Option<String>,
    pub route_step: Option<usize>,
    /// The route step's room, entry and exit.
    pub step_text: Option<String>,
    /// The clips way (`clips`, `plain`) the route takes here.
    pub way: Option<&'static str>,
    pub health: (f64, f64),
    /// The heart-value term a half heart lost now would pay (None: the task prices no hearts, or no table here).
    pub heart_price: Option<f64>,
    /// The flat `penalty-lost-health` a half heart.
    pub flat_price: f64,
    pub objective: Option<String>,
    pub unscored: u64,
    pub steps: u64,
    /// Why the room has no episode (its task failed to start), if it hasn't.
    pub problem: Option<String>,
}

struct OpenStep<N: Nes> {
    start: Snapshot<N>,
    frame: u32,
    route_step: Option<usize>,
    room: MapLocation,
    state: Arc<GameView>,
    /// The room visit the step started in.
    visit: u64,
}

/// A person's game scored as training would score it (module doc).
pub struct RewardPlay<N: Nes, St: StateStore<N::State>> {
    data: Arc<GameData>,
    route: String,
    tables: Tables,
    names: Names,
    env: Option<PlayEnv<N, St>>,
    shadow: Option<PlayEnv<N, St>>,
    family: String,
    /// An episode runs (else the next controllable frame in play starts one).
    live: bool,
    /// The route step the next episode starts on.
    step: Option<usize>,
    /// The room's entry facts for an episode restarted inside the room visit they were taken in (`visit`).
    entry: Option<((i32, bool), u64)>,
    /// Room entries so far (a room visit's number).
    visit: u64,
    inside: bool,
    seg: Segmenter,
    open: Option<OpenStep<N>>,
    configs: HashMap<String, Arc<SpecialistConfig>>,
    steps: u64,
    episodes: u32,
    unscored: u64,
    last_room: Option<(u8, u8, bool)>,
    /// A loaded savestate's executor cave flags, for the next episode's restore.
    cave_flags: Option<(bool, bool)>,
    /// The room whose episode failed to start, and why (not tried again until another room).
    problem: Option<(MapLocation, String)>,
}

impl<N: Nes, St: StateStore<N::State>> RewardPlay<N, St> {
    /// Reward play of `route` on `nes` (rendering as its control says) with `store`; `shadow` (a machine of the same
    /// ROM, never recording) plays each step's label the network's way.
    pub fn new(
        data: Arc<GameData>,
        route: &str,
        (nes, store): (PoolNes<N>, PoolStore<St>),
        shadow: Option<(PoolNes<N>, PoolStore<St>)>,
    ) -> Result<Self, EnvError> {
        let steps = data.map.routes.get(route).ok_or_else(|| {
            let known: Vec<&String> = data.map.routes.keys().collect();
            EnvError::State(format!("unknown route {route:?} (routes.yaml has {known:?})"))
        })?;
        let first = steps
            .first()
            .and_then(|s| data.route_specialist_for(route, s.location()).map(str::to_owned))
            .ok_or_else(|| EnvError::State(format!("route {route}'s first room has no family")))?;
        let tables = Tables::of(&data.map);
        let meta = json!({"tables": tables.meta()});
        let names = Names::of(meta.as_object().expect("an object"));
        let mut play = RewardPlay {
            data,
            route: route.to_owned(),
            tables,
            names,
            env: None,
            shadow: None,
            family: first.clone(),
            live: false,
            step: Some(0),
            entry: None,
            visit: 0,
            inside: false,
            seg: Segmenter::default(),
            open: None,
            configs: HashMap::new(),
            steps: 0,
            episodes: 0,
            unscored: 0,
            last_room: None,
            cave_flags: None,
            problem: None,
        };
        let config = play.config_for(&first)?;
        play.env = Some(play.make_env(config.clone(), nes, store, true)?);
        play.shadow = shadow.map(|(nes, store)| play.make_env(config, nes, store, false)).transpose()?;
        Ok(play)
    }

    fn make_env(
        &self,
        config: Arc<SpecialistConfig>,
        nes: PoolNes<N>,
        store: PoolStore<St>,
        live: bool,
    ) -> Result<PlayEnv<N, St>, EnvError> {
        let opts = EnvOptions { explicit_starts: true, lenient_actions: true, natural_items: true, ..EnvOptions::default() };
        let mut env = SpecialistEnv::new(config, self.data.clone(), nes, store, opts)?;
        env.session_mut().set_render(live);
        env.session_mut().set_keep_option(!live);
        Ok(env)
    }

    /// The task family `family` scores with: on d3first its d3first task, as 2.0.6.0 trains it; on another route
    /// the family's own task with the d3first task's rules and reward (`GameData::chain_specialist`, trained: the
    /// hybrid a chain gives a d3first network there).
    pub fn config_for(&mut self, family: &str) -> Result<Arc<SpecialistConfig>, EnvError> {
        if let Some(config) = self.configs.get(family) {
            return Ok(config.clone());
        }
        let task = self.data.root.join("specialists").join(REWARD_ROUTE).join(format!("{family}.yaml"));
        let config = if self.route == REWARD_ROUTE && task.is_file() {
            self.data.specialist(&task.to_string_lossy())
        } else {
            self.data.chain_specialist(family, REWARD_ROUTE, true)
        }
        .map_err(EnvError::Config)?;
        self.configs.insert(family.to_owned(), config.clone());
        Ok(config)
    }

    pub fn route(&self) -> &str {
        &self.route
    }

    pub fn env(&self) -> &PlayEnv<N, St> {
        self.env.as_ref().expect("an env")
    }

    fn env_mut(&mut self) -> &mut PlayEnv<N, St> {
        self.env.as_mut().expect("an env")
    }

    pub fn nes(&self) -> &PoolNes<N> {
        self.env().session().nes()
    }

    pub fn nes_mut(&mut self) -> &mut PoolNes<N> {
        self.env_mut().session_mut().nes_mut()
    }

    /// Writes a byte of the game before the next frame (recorded as an EDIT, as `LiveGame.poke`): a scripted setup.
    pub fn poke(&mut self, addr: u16, value: u8) {
        zelda::Nes::poke(self.nes_mut(), addr, value);
        self.env_mut().session_mut().apply_ram(&[]);
    }

    /// An episode runs.
    pub fn live(&self) -> bool {
        self.live
    }

    /// Frames recorded so far.
    pub fn frames(&self) -> u32 {
        self.nes().recorder().map_or(0, replay::Recorder::frames)
    }

    fn recording() -> Arc<RecordOptions> {
        Arc::new(RecordOptions { embed_start: true, rewards: true, keyframe_frames: 0, meta: Value::Null })
    }

    /// A new start: no step open, no episode, the menu frames dropped.
    fn forget(&mut self) {
        self.seg.clear(false);
        self.open = None;
        self.live = false;
        self.inside = false;
        self.last_room = None;
        self.cave_flags = None;
        self.problem = None;
    }

    fn begin_recording(&mut self) {
        let meta = self.tables.meta().clone();
        if let Some(rec) = self.nes_mut().recorder_mut() {
            rec.set_meta("tables", meta);
            rec.event(Event::Control);
        }
    }

    /// Console power on to the game's first playable frame by inputs alone (`zelda::power_on`, as `LiveGame.power_on`
    /// and a chain's power-on start): `name` registered in slot 1 after `delay` idle frames on the file-select screen
    /// (the game's random numbers: a run's frame rule; 0 for a person's game); a new recording from power on. The
    /// route starts at its first step.
    pub fn power_on(&mut self, name: &str, delay: u32) -> Result<(), EnvError> {
        zelda::power_on::board_cells(name).map_err(|e| EnvError::State(e.to_string()))?;
        let name = name.to_ascii_uppercase();
        self.forget();
        let machine = self.env().store().power_on()?;
        let nes = self.nes_mut();
        nes.take_recorder();
        nes.set_recording(Some(Self::recording()));
        zelda::Nes::restore(nes, &machine);
        zelda::power_on::to_file_select(nes).map_err(EnvError::Zelda)?;
        zelda::power_on::idle(nes, delay);
        zelda::power_on::register_and_start(nes, &name).map_err(EnvError::Zelda)?;
        if let Some(rec) = nes.recorder_mut() {
            rec.set_source(Source::PowerOn { name, delay });
        }
        let live = zelda::Nes::snapshot(self.nes());
        let opts = LoadOptions { controllable: true, ..LoadOptions::default() };
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
        self.env_mut().session_mut().load(&live, &opts, &mut rng).map_err(EnvError::Zelda)?;
        self.step = Some(0);
        self.entry = None;
        self.begin_recording();
        Ok(())
    }

    /// Starts from a state file's bytes (embedded in the recording) on route step `step` (None: the route's first step
    /// in Link's room), loaded exactly, or with a natural RNG phase drawn from `seed` (`randomize`: a route state, as a
    /// chain loads one); `entry`: the room's entry facts when the state is inside the room's play (a savestate's).
    pub fn load(
        &mut self,
        bytes: &[u8],
        step: Option<usize>,
        entry: Option<(i32, bool)>,
        randomize: bool,
        seed: u64,
    ) -> Result<(), EnvError> {
        self.forget();
        let saved = self.env().store().decode(bytes)?;
        let nes = self.nes_mut();
        nes.take_recorder();
        nes.set_recording(Some(Self::recording()));
        let opts = LoadOptions { randomize_rng: randomize, controllable: false, ..LoadOptions::default() };
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let env = self.env_mut();
        env.session_mut().load_watched(&saved.machine, &saved.watch, &opts, &mut rng).map_err(EnvError::Zelda)?;
        let phase = env.session().rng_phase();
        // The decoded state's origin (its bytes) began the recording with them embedded (`PoolNes::restore`).
        if let Some(rec) = self.nes_mut().recorder_mut() {
            rec.set_rng_phase(phase);
        }
        // The session's load reset the executor's flags (`Executor::reset`): the segmenter's go with them.
        self.seg.clear(false);
        let here = self.env().session().state().full_location();
        self.step = step.or_else(|| self.step_in(here, None));
        self.entry = entry.map(|e| (e, self.visit));
        self.begin_recording();
        Ok(())
    }

    /// A savestate loaded mid-session (as `LiveGame.load_savestate`: a LOADED state and a LOAD event, the recording goes
    /// on): the open step is dropped unscored, the episode ends; the next one starts on `step` (None: the route's step
    /// in the loaded room, from the one before) with `entry` (the savestate's room entry facts).
    pub fn load_savestate(&mut self, bytes: &[u8], step: Option<usize>, entry: Option<(i32, bool)>) -> Result<(), EnvError> {
        let saved = self.env().store().decode(bytes)?;
        let before = self.step;
        self.forget();
        let nes = self.nes_mut();
        nes.inner_mut().restore(&saved.machine.inner);
        if let Some(rec) = nes.recorder_mut() {
            rec.load_state(replay::Context::default(), bytes);
        }
        let env = self.env_mut();
        env.session_mut().set_watch(&saved.watch);
        env.session_mut().apply_ram(&[]);
        // The executor's cave flags of the savestate, for the next episode's restore and the segmenter's wait.
        self.cave_flags = Some((saved.was_in_cave, saved.just_exited_cave));
        self.seg.clear(saved.was_in_cave);
        let here = self.env().session().state().full_location();
        self.step = step.or_else(|| self.step_in(here, before));
        self.entry = entry.map(|e| (e, self.visit));
        Ok(())
    }

    /// The machine as a state file (`LiveGame.state_file`; `prepare` readies the snapshot, e.g. controller 2
    /// released), the route step it is on and its room's entry facts.
    pub fn state_file(
        &self,
        prepare: impl FnOnce(&mut zelda::SessionSnapshot<PoolState<N::State>>),
    ) -> Result<(Vec<u8>, Option<usize>, Option<(i32, bool)>), EnvError> {
        let mut snapshot = self.env().session().snapshot();
        prepare(&mut snapshot);
        let (step, entry) = if self.live {
            (self.env().context().0, self.env().entry_facts())
        } else {
            (self.step, self.entry.map(|(e, _)| e))
        };
        Ok((self.env().store().encode(&snapshot)?, step, entry))
    }

    /// The route step of `room`: the first at or after `from` there, else the first anywhere, else `from`.
    fn step_in(&self, room: MapLocation, from: Option<usize>) -> Option<usize> {
        let steps = self.data.map.routes.get(&self.route)?;
        let start = from.unwrap_or(0).min(steps.len());
        (start..steps.len()).chain(0..start).find(|&i| steps[i].location() == room).or(from)
    }

    /// Before the frame `pad` is pressed: the open step, closed and scored, when the frame doesn't continue it.
    pub fn close_before(&mut self, pad: u8) -> Option<StepReport> {
        let ram = *self.nes().ram();
        let played = self.seg.close_before(&ram, pad)?;
        Some(self.score(played))
    }

    /// The frame `pad` on controller 1 and `pad2` on controller 2 (after [`RewardPlay::close_before`]): an episode and a
    /// step open where Link takes input, and the frame plays. An episode that can't start (its task won't load) leaves
    /// the room unscored and says why ([`RewardPlay::problem`]); it is tried again in the next room.
    pub fn play(&mut self, pad: u8, pad2: u8) {
        let ram = *self.nes().ram();
        if !self.seg.is_open() && by_hand::controllable(&ram) {
            let here = self.env().session().view_now().full_location();
            let family = self.data.route_specialist_for(&self.route, here).map(str::to_owned);
            if self.live && family.as_deref().is_some_and(|f| f != self.family) {
                // Another family's room: its own episode, as a chain cuts it.
                self.end_episode();
            }
            let failed_here = self.problem.as_ref().is_some_and(|(room, _)| *room == here);
            if !self.live
                && !failed_here
                && let Some(family) = family
                && let Err(error) = self.start_episode(&family, here)
            {
                self.problem = Some((here, format!("no episode of {family} in {}: {error}", room_name(here))));
            }
            if self.live {
                self.open_step(&ram, pad);
            }
        }
        if self.seg.before(&ram, pad, pad2) {
            self.unscored += 1;
        }
        self.env_mut().session_mut().play_frame(pad, pad2);
        let after = *self.nes().ram();
        let frame = self.env().session().frame();
        self.seg.after(&after, frame);
        self.note_room(&after);
    }

    /// Why the room Link is in has no episode (its task failed to start), if it hasn't.
    pub fn problem(&self) -> Option<&str> {
        self.problem.as_ref().map(|(_, text)| text.as_str())
    }

    /// `close_before` then `play` (a scripted frame; the window plays the sound between them).
    pub fn frame(&mut self, pad: u8, pad2: u8) -> Option<StepReport> {
        let report = self.close_before(pad);
        self.play(pad, pad2);
        report
    }

    /// A ROOM event where Link is in play in another room than the last.
    fn note_room(&mut self, ram: &[u8; 0x800]) {
        if !by_hand::in_play(ram) {
            return;
        }
        let at = (ram[ADDR_LEVEL], ram[ADDR_LOCATION], ram[ADDR_MODE] == 0x0B);
        if self.last_room == Some(at) {
            return;
        }
        let first = self.last_room.is_none();
        self.last_room = Some(at);
        if !first {
            // A room entry: an episode starting here starts at it.
            self.visit += 1;
            self.inside = false;
            self.problem = None;
        }
        let here = self.env().session().view_now().full_location();
        let step = if self.live { self.env().context().0 } else { self.step };
        if let Some(rec) = self.nes_mut().recorder_mut() {
            rec.event(Event::Room {
                level: here.level,
                room: here.value,
                in_cave: here.in_cave,
                step: step.and_then(|s| u16::try_from(s).ok()),
                policy: Some(0),
            });
        }
    }

    /// The episode ends without an ending of its own (another family's room): its route step and room facts carry on.
    fn end_episode(&mut self) {
        self.step = self.env().context().0.or(self.step);
        // Another family's room is entered: the next episode starts at its entry.
        self.entry = None;
        self.live = false;
    }

    fn start_episode(&mut self, family: &str, here: MapLocation) -> Result<(), EnvError> {
        // A reset's session, taken before any env is rebuilt (the new one's session starts empty): the machine, the
        // watch and the executor's flags; its step and frame counts start at 0 (the task's budget counts this
        // episode's).
        let mut snapshot = self.env().session().snapshot();
        snapshot.steps = 0;
        snapshot.total_frames = 0;
        if let Some((was_in_cave, just_exited_cave)) = self.cave_flags.take() {
            (snapshot.was_in_cave, snapshot.just_exited_cave) = (was_in_cave, just_exited_cave);
        }
        if family != self.family {
            let config = self.config_for(family)?;
            // Every way the env can refuse the task, before the machine is handed to it.
            env::critic::GameplayCritic::for_config(&config).map_err(EnvError::Config)?;
            let (session, store) = self.env.take().expect("an env").into_parts();
            self.env = Some(self.make_env(config.clone(), session.into_nes(), store, true)?);
            if let Some(shadow) = self.shadow.take() {
                let (session, store) = shadow.into_parts();
                self.shadow = Some(self.make_env(config, session.into_nes(), store, false)?);
            }
            self.family = family.to_owned();
        }
        let step = self.step_in(here, self.step);
        let entry = self.entry.filter(|&(_, visit)| visit == self.visit).map(|(e, _)| e);
        let route = self.route.clone();
        for env in [self.env.as_mut(), self.shadow.as_mut()].into_iter().flatten() {
            env.set_route(&route, step);
            // The shadow's machine is set to each step's start; its episode gives it the route's map and objectives.
            env.restore_inside(&snapshot, EPISODE, entry)?;
        }
        self.env_mut().session_mut().begin_played();
        self.inside = entry.is_some();
        self.live = true;
        self.episodes += 1;
        Ok(())
    }

    fn open_step(&mut self, ram: &[u8; 0x800], pad: u8) {
        let env = self.env.as_ref().expect("an env");
        let state = env.session().state().clone();
        if !self.seg.open(ram, &state, pad, env.config.obs.ganon_masked) {
            return;
        }
        let start = env.save();
        let route_step = env.context().0;
        let targets = env
            .objective()
            .map(|a| thinking::targets(&self.tables, &a.objective, env.completion(), &state, &env.config.reward));
        let mask = thinking::mask(env.session().mask(), env.mask_rules());
        let frame = self.frames();
        if let Some(rec) = self.nes_mut().recorder_mut() {
            if let Some(targets) = &targets {
                rec.targets(targets);
            }
            rec.mask(&mask);
        }
        let visit = self.visit;
        self.open = Some(OpenStep { start, frame, route_step, room: state.full_location(), state, visit });
    }

    /// Closes the open step now, scored (before a savestate is saved, or the recording).
    pub fn flush(&mut self) -> Option<StepReport> {
        let ram = *self.nes().ram();
        let played = self.seg.flush(&ram)?;
        Some(self.score(played))
    }

    /// The label as the network's vocabulary has it here: a swing is BEAMS where Link has the beam and the shot isn't
    /// dropped at once (`zelda::beams::shot_dropped`), as `GameView::available_actions` and the mask decide it.
    fn label(action: Action, state: &GameView) -> Action {
        let beams = action.kind == ActionKind::Sword
            && state.has_beams()
            && !zelda::beams::shot_dropped(state, action.direction);
        if beams { Action { kind: ActionKind::Beams, ..action } } else { action }
    }

    fn score(&mut self, played: Played) -> StepReport {
        let open = self.open.take().expect("a step open with the segmenter's");
        let action = Self::label(played.action, &open.state).resolved(&open.state);
        let masked = !self.env().session().mask().is_allowed(&action.resolved(&open.state));
        // The network's play of the label, on the shadow from the step's start.
        let mut network = None;
        let mut exact_option = None;
        if let Some(shadow) = self.shadow.as_mut() {
            shadow.load(&open.start);
            shadow.session_mut().set_input_log(true);
            let result = shadow.step(action);
            let inputs = shadow.session_mut().take_inputs();
            shadow.session_mut().set_input_log(false);
            let option = shadow.session_mut().take_option();
            if let Ok(result) = result {
                let (ram, his) = (shadow.session().nes().ram(), self.env.as_ref().expect("an env").session().nes().ram());
                let same_end = (0..0x800).all(|a| PADS.contains(&a) || ram[a] == his[a]);
                // His item screen before the step is no frame of the action's: such a step is never exact.
                if inputs == played.inputs && played.result.menu_frames == 0 {
                    exact_option = option;
                }
                network = Some(Network {
                    frames: inputs.len() as u32,
                    total: result.reward,
                    terms: result.info.rewards.clone(),
                    same_end,
                });
            }
        }
        let exact = exact_option.is_some();
        let option = exact_option.unwrap_or_else(|| played.result.clone());
        let scored = self.env_mut().step_played(action, option);
        self.env_mut().session_mut().begin_played();
        self.steps += 1;
        let mut report = StepReport {
            index: self.steps,
            start: open.frame,
            end: self.frames(),
            action,
            reading: played.reading,
            exact,
            mismatch: false,
            masked,
            inside: self.inside,
            terms: Vec::new(),
            total: 0.0,
            network: None,
            ending: None,
            error: None,
            family: self.family.clone(),
            episode: self.episodes,
            route_step: open.route_step,
            next_step: None,
            room: open.room,
            health: (open.state.health(), f64::from(open.state.max_health())),
            would_grant: self.env().cheats().would_grant,
        };
        match scored {
            Ok(result) => {
                report.terms = result.info.rewards.clone();
                report.total = result.reward;
                report.health = (result.info.health, f64::from(result.info.max_health));
                report.ending = result.info.terminal.as_ref().map(|t| (t.ending.clone(), t.outcome));
                report.next_step = self.env().context().0;
                report.mismatch = exact && network.as_ref().is_some_and(|n| n.terms != report.terms);
                if !exact || report.mismatch {
                    report.network = network;
                }
                self.step = report.next_step.or(self.step);
                if report.ending.is_some() {
                    // Kept for a restart in the visit the step began in (none once the step entered another room).
                    self.entry = self.env().entry_facts().map(|e| (e, open.visit));
                    self.live = false;
                }
                self.record(&report, &result, &open.state);
            }
            Err(error) => {
                // The episode can't go on (`finish_step` left it mid-step): the next frame starts another.
                report.error = Some(error.to_string());
                self.entry = self.env().entry_facts().map(|e| (e, open.visit));
                self.live = false;
            }
        }
        report
    }

    /// The step's part of the recording: its decision (the label, one-hot) at its first frame, its rewards and its
    /// episode's end at the frame after it.
    fn record(&mut self, report: &StepReport, result: &StepResult, state: &GameView) {
        let action = report.action.resolved(state);
        let [kind, direction, third] = action.to_indices();
        let mut dist = vec![f32::NEG_INFINITY; replay::actions::DISTRIBUTION];
        dist[kind] = 0.0;
        dist[NUM_KINDS + kind * NUM_DIRECTIONS + direction] = 0.0;
        dist[NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS + kind * NUM_DURATIONS + third] = 0.0;
        let ended =
            result.info.terminal.as_ref().map(|t| (t.ending.as_str(), t.outcome, result.terminated, result.truncated));
        let nes = self.nes_mut();
        if let Some(rec) = nes.recorder_mut() {
            let thought = Thought {
                policy: 0,
                action: [kind as u8, direction as u8, third as u8],
                value: 0.0,
                draw: 0,
                low: false,
                dist: &dist,
                danger: None,
                foresight: None,
            };
            rec.decision_at(report.start, &thought);
        }
        record_rewards(nes, report.terms.iter().copied(), ended);
    }

    /// Where the game stands now (the panel's "now").
    pub fn now(&self) -> Now {
        let env = self.env();
        let view = env.session().view_now();
        let ram = env.session().nes().ram();
        let route_step = if self.live { env.context().0 } else { self.step };
        let step_text = route_step.and_then(|i| {
            let s = self.data.map.routes.get(&self.route)?.get(i)?;
            Some(format!("{} {}->{}", room_name(s.location()), s.entry, s.exit))
        });
        let config = &env.config;
        let hv = &config.reward.heart_value;
        let health = (view.health(), f64::from(view.max_health()));
        let completion = env.completion().filter(|_| self.live);
        let clips = completion.is_none_or(zelda::objectives::GameCompletion::clips_allowed);
        let way = completion.and_then(zelda::objectives::GameCompletion::step_way).map(|c| if c { "clips" } else { "plain" });
        // What `rewards::add_heart_value` pays for a half heart lost from here (a display: the critic prices the step).
        let heart_price = (hv.potential > 0.0 && health.0 > 0.0)
            .then(|| self.data.heart_values_for(config, &self.route))
            .flatten()
            .and_then(|values| values.curve(route_step, clips))
            .map(|curve| {
                let (before, after) = (health.0, (health.0 - 0.5).max(0.0));
                let term = hv.potential * (curve.at(after) - curve.at(before));
                if hv.cap > 0.0 && after <= 0.0 {
                    term.max(-hv.cap)
                } else if hv.min_per_heart > 0.0 && after > 0.0 {
                    curve.floored_fall(before, after, hv.potential, hv.min_per_heart)
                } else {
                    term
                }
            });
        let objective = env.objective().filter(|_| self.live).map(|a| {
            let t = thinking::targets(&self.tables, &a.objective, env.completion(), &view, &config.reward);
            let targets: Vec<String> = t.targets.iter().map(|r| self.names.target_text(r)).collect();
            let targets = if targets.is_empty() { "-".to_owned() } else { targets.join(", ") };
            let mut text = format!("{}: {targets}", self.names.objective(usize::from(t.objective)));
            if !t.next_rooms.is_empty() {
                let rooms: Vec<String> = t.next_rooms.iter().map(replay::room_text).collect();
                text += &format!(" -> {}", rooms.join(" "));
            }
            text
        });
        Now {
            frame: self.frames(),
            room: by_hand::in_play(ram).then(|| view.full_location()),
            episode: self.live.then_some(self.episodes),
            family: self.live.then(|| self.family.clone()),
            route_step,
            step_text,
            way,
            health,
            heart_price,
            // `penalty-lost-health` (`critic.rs`): `REWARD_SMALL` a half heart.
            flat_price: -env::rewards::REWARD_SMALL,
            objective,
            unscored: self.unscored,
            steps: self.steps,
            problem: self.problem().map(str::to_owned),
        }
    }
}

/// `3x59`, `ox77`, `ox77c`: a room in the owner's notation.
pub fn room_name(room: MapLocation) -> String {
    let level = if room.level == 0 { "o".to_owned() } else { room.level.to_string() };
    format!("{level}x{:02x}{}", room.value, if room.in_cave { "c" } else { "" })
}

/// `MOVE W 16`, `SWORD SPLIT E`, `BEAMS WAND N`, `WAIT`: an action for people.
pub fn action_text(action: &Action) -> String {
    let mut parts = vec![action.kind.name().to_owned()];
    if action.form != zelda::Form::Plain {
        parts.push(action.form.name().into());
    }
    if action.direction != Direction::None {
        parts.push(action.direction.name().into());
    }
    if zelda::actions::is_timed(action.kind) {
        parts.push(action.duration.to_string());
    }
    parts.join(" ")
}

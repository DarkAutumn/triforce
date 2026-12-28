//! Plays a route end to end with the room-tagged specialists (`triforce/runner.py`, `Runner._run`).
//!
//! On every room entry the room's game.yaml `specialist:` tag picks who acts; specialists switch only on room
//! transitions.  The env owns no models: [`ChainEnv::reset`] and [`ChainEnv::step`] return
//! [`ChainStatus::Act`] with the acting specialist and its observation, and the caller supplies the action
//! (batched inference lives above this crate).  A run ends with a [`RunResult`]: success on entering the route's
//! terminal room, or on taking the triforce of a route that ends with one (d2first; either way a `milestone` record
//! with specialist `-`), failure on death, a missed `heart` waypoint (`missed`: d2first's 0x2c left without the heart
//! container, or the potion taken), a wrong exit into an untagged
//! room, the per-room budget (`no_progress_steps` quiet actions, else `max(max_steps, 2000)` steps), the opt-in
//! stall budget (`stall_steps`: twice that many actions without damage dealt or taken) or the run cap; error on
//! an unknown/untagged room the route needed, a masked action, a missing state or [`ChainEnv::fail`] (e.g. no
//! promoted model).  [`ChainEnv::set_harvest`] saves every handoff's (or every room entry's) pre-entry state as a
//! harvested start state.

use crate::config::{ClipsConfig, GameData, SpecialistConfig};
use crate::critic::BossTransitions;
use crate::error::EnvError;
use crate::heart_value::HeartContext;
use crate::objective;
use crate::kept::{Kept, LastAction, Visited};
use crate::observation::{Observation, ObservationBuilder};
use crate::reward_track::RewardTrack;
use crate::rewards::Scored;
use crate::specialist_env::{decisions_json, linger_json};
use crate::start_states::{StateName, StateStore, harvest_filename, hearts_encoding, state_entry, state_visit};
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use zelda::beams::BeamStats;
use zelda::clump::ClumpStats;
use zelda::bombs::BombStats;
use zelda::clips::ClipStats;
use zelda::hands::HandStats;
use zelda::decisions::{DecisionNote, DecisionStats};
use zelda::cheats::{CheatItem, CheatLedger, Grants, ItemCounts};
use zelda::game::GameView;
use zelda::game_map::{GameMap, Way};
use zelda::hearts::{HeartTracker, HeartView};
use zelda::aimless::{AimlessState, AimlessStep, AimlessSummary, AimlessTracker};
use zelda::linger::{LingerState, LingerStep, LingerSummary, LingerTracker, linger_wavefront};
use zelda::objectives::{GameCompletion, Objective, ObjectiveKind, exit_taken_is_correct, start_route};
use zelda::power_on;
use zelda::room::Wavefront;
use zelda::goals::{GoalRecord, GoalTracker, step_goals};
use zelda::supply::{DropNote, SupplyStats, SupplyTracker};
use zelda::wall_fights::WallBombStats;
use zelda::{Action, ActionKind, Change, Interrupt, LoadOptions, MapLocation, Nes, Session, Var};

/// Default run cap.
pub const DEFAULT_MAX_STEPS: u64 = 50_000;
/// A chain room gets at least this many steps before it counts as stuck.
pub const MIN_ROOM_STEPS: u64 = 2000;
/// Retreats (route steps' `retreat` exits) a run may take, and apart from them as many out of a fight the clock has
/// stranded; one more ends it as `retreat-limit` (the owner, Nov 8: a chain
/// must not loop on re-entering 0x0a forever).
pub const MAX_RETREATS: u32 = 3;
/// Wrong exits into tagged rooms a run may take; the `MAX_WRONG_EXITS`-th ends it `stuck` (`wrong-exit-limit`,
/// the owner, Nov 10: a run that bounces between two tagged rooms must not go on to the run cap).
pub const MAX_WRONG_EXITS: u32 = 20;
/// Returns in a row into the room before the one Link just left (back and forth between two rooms) a run may make;
/// the `MAX_BOUNCES`-th ends it `stuck` (`bounce-limit`).  The owner, Nov 11: walking back and forward again once or twice
/// is fine, the endless bounce is not (one run crossed between 0x4c and 0x4d 28,000 times, every crossing a correct
/// exit, until it died 3 million frames later).  Crossings through a route step's `retreat` exit and the way back from
/// them don't count (their own cap is `MAX_RETREATS`).
pub const MAX_BOUNCES: u32 = 5;

/// How a run starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunStart {
    /// From the route's start state ([`Route::start_state`]): a natural RNG state and the spawns are drawn per run.
    State,
    /// From console power on (`zelda::power_on`): `name` is registered after `delay` idle frames on the
    /// file-select screen (None: the run seed's frame rule, `power_on::run_delay`).  No memory is written.
    PowerOn { name: String, delay: Option<u32> },
    /// From a state another run reached (a state file's bytes: a replay's end state or keyframe), exactly as
    /// it is: Link is on route step `step` and holds `granted` cheat-granted items (a room's and the route's).  With
    /// `redraw_rng` a natural RNG state is drawn per run after the state is restored ([`Route::redrawing_rng`]).
    Checkpoint { state: Arc<[u8]>, step: usize, granted: Grants, redraw_rng: bool },
    /// Each run from its own start on route step `step`, by its seed ([`Route::with_relay`]): one leg of a relay.
    /// `redraw_rng`: a natural RNG state is drawn from the run's seed when it takes a kept run up; without it a run
    /// under the kept run's own seed is that run going on, byte for byte (`crate::kept`).
    Relay { starts: Arc<HashMap<u64, LegStart>>, step: usize, redraw_rng: bool },
}

/// Where one run of a relay's leg starts ([`RunStart::Relay`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LegStart {
    /// A run another one left at the leg's first step ([`ChainEnv::set_keep`]): its `.state` file, whose `.json` lies
    /// beside it.
    Kept(String),
    /// The walk's own state of the leg's first step (`start_state`, a file name or path) with what another run held.
    Walked { start_state: String, bag: Bag },
}

/// What Link holds when he starts from the walk's state ([`LegStart::Walked`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bag {
    pub half_hearts: u8,
    pub bombs: u8,
    pub keys: u8,
    pub rupees: u8,
}

/// Where a run turns the clips switch off ([`Route::with_clips`]; `eval-chain --clips-off-from`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipsFlip {
    /// On entering this route step (on the route).
    Step(usize),
    /// On first entering this room.
    Room(MapLocation),
}

/// Where a route starts and how it ends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    pub name: String,
    pub start_state: String,
    /// How a run starts ([`Route::load`]: from `start_state`).
    pub start: RunStart,
    /// Entering this room ends the run (`stop_at`, a partial chain eval); None: the route's end.
    pub terminal: Option<MapLocation>,
    /// Entering the room of this route step, on the route, ends the run ([`Route::with_stop_step`]).
    pub terminal_step: Option<usize>,
    /// Taking this level's triforce ends the run (the route's last step exits `triforce`; None with `stop_at`
    /// or a stop step).
    pub final_triforce: Option<u8>,
    /// The game's end ends the run (round 29: the route's last step exits `end`, 9:0x32; the first frame of game
    /// mode `$13`; false with `stop_at` or a stop step).
    pub final_end: bool,
    /// The run-time clips switch a run starts with (round 22; default on): it selects the route's way through
    /// every stretch (routes.yaml `stretch:`) and, with the family's `clips: true`, offers CLIP.
    pub clips: bool,
    /// Turn the switch off here during each run (None: never).
    pub clips_off_from: Option<ClipsFlip>,
    /// The arrival states runs start from in place of `start_state`'s machine ([`Route::with_arrivals`]; empty: none).
    pub arrivals: Arc<[String]>,
}

impl Route {
    /// A routes.yaml route; `stop_at` replaces the route's end with a room to enter and `start_from` (a state such
    /// as `2_7ds_0`, a file under `states_dir` or a path) the game start, for partial chain evals. `start_from` must
    /// exist and `stop_at` must be the room of a route step after the start state's step (the step whose room, entry
    /// and visit the state's name encodes; the game start for other names).
    pub fn load(
        map: &GameMap,
        states_dir: &Path,
        name: &str,
        stop_at: Option<MapLocation>,
        start_from: Option<&str>,
    ) -> Result<Route, String> {
        let Some(steps) = map.routes.get(name).filter(|s| !s.is_empty()) else {
            let mut known: Vec<&String> = map.routes.keys().collect();
            known.sort();
            return Err(format!(
                "Unknown route '{name}' (routes.yaml has {known:?})"
            ));
        };
        if steps[0].entry != "start" {
            return Err(format!(
                "Route '{name}' must begin at the game start (entry: start)"
            ));
        }
        // Phase X: a bare name on a route with a `states:` namespace is that route's state (`--route d3first --from
        // 3_7cs_0` plays `d3first_3_7cs_0`); a name in another route's namespace is refused.
        let start_state = map.route_state(name, start_from.unwrap_or("start"))?;
        let start_state = start_state.as_str();
        let path = state_file_path(states_dir, start_state);
        if !path.is_file() {
            return Err(format!(
                "Unknown start state '{start_state}': {} not found (states live in {})",
                path.display(),
                states_dir.display()
            ));
        }
        let route = |terminal, final_triforce, final_end| Route {
            name: name.to_owned(),
            start_state: start_state.to_owned(),
            start: RunStart::State,
            terminal,
            terminal_step: None,
            final_triforce,
            final_end,
            clips: true,
            clips_off_from: None,
            arrivals: Arc::from(Vec::new()),
        };
        if let Some(stop) = stop_at {
            let start = start_step(map, name, start_state, true);
            let after: Vec<MapLocation> = steps[start + 1..].iter().map(|s| s.location()).collect();
            if !after.contains(&stop) {
                let rooms: Vec<String> = after.iter().map(|l| describe(*l)).collect();
                return Err(format!(
                    "stop_at {} is not a room of route '{name}' after the start step of '{start_state}' \
                     (rooms after it: {})",
                    describe(stop),
                    rooms.join(", ")
                ));
            }
            return Ok(route(stop_at, None, false));
        }
        let last = &steps[steps.len() - 1];
        if last.exit == "triforce" {
            return Ok(route(None, Some(last.level), false));
        }
        if last.exit == zelda::game_map::END_EXIT {
            return Ok(route(None, None, true));
        }
        Err(format!("Route '{name}' ends on neither a triforce nor the game's end"))
    }

    /// The route step a run starts on: the checkpoint's, else the start state's on the way the run starts with (0
    /// from the game start).
    fn first_step(&self, map: &GameMap) -> usize {
        match &self.start {
            RunStart::Checkpoint { step, .. } | RunStart::Relay { step, .. } => *step,
            RunStart::PowerOn { .. } => 0,
            RunStart::State => start_step(map, &self.name, &self.start_state, self.clips),
        }
    }

    fn from_game_start(&self, what: &str) -> Result<(), String> {
        if self.start_state == "start" && self.start == RunStart::State {
            return Ok(());
        }
        Err(format!("{what} replaces the game start: the route can't also start from a state or another way"))
    }

    /// The route started from console power on instead of its start state (see [`RunStart::PowerOn`]; any
    /// delay).  Only for a route loaded without `start_from`.
    pub fn with_power_on(mut self, name: &str, delay: Option<u32>) -> Result<Route, String> {
        self.from_game_start("power on")?;
        power_on::name_cells(name).map_err(|e| e.to_string())?;
        self.start = RunStart::PowerOn {
            name: name.to_ascii_uppercase(),
            delay,
        };
        Ok(self)
    }

    /// The route continued from a checkpoint (see [`RunStart::Checkpoint`]).  Only for a route loaded without
    /// `start_from`; a `stop_at` room must come after `step`.
    pub fn with_checkpoint(
        mut self,
        map: &GameMap,
        state: Arc<[u8]>,
        step: usize,
        granted: Grants,
    ) -> Result<Route, String> {
        self.from_game_start("a checkpoint")?;
        let steps = &map.routes[&self.name];
        if step >= steps.len() {
            return Err(format!(
                "checkpoint step {step} is not a step of route '{}' ({} steps)",
                self.name,
                steps.len()
            ));
        }
        if let Some(stop) = self.terminal
            && !steps[step + 1..].iter().any(|s| s.location() == stop)
        {
            return Err(format!(
                "stop_at {} is not a room of route '{}' after checkpoint step {step}",
                describe(stop),
                self.name
            ));
        }
        self.start = RunStart::Checkpoint { state, step, granted, redraw_rng: false };
        Ok(self)
    }

    /// The route as one leg of a relay (see [`RunStart::Relay`]): the run of each seed from its own start in `starts`,
    /// all of them on route step `step`. Only for a route loaded without `start_from`.
    pub fn with_relay(
        mut self,
        map: &GameMap,
        starts: HashMap<u64, LegStart>,
        step: usize,
        redraw_rng: bool,
    ) -> Result<Route, String> {
        self.from_game_start("a relay's leg")?;
        let steps = map.routes[&self.name].len();
        if step >= steps {
            return Err(format!("the leg's first step {step} is not a step of route '{}' ({steps} steps)", self.name));
        }
        self.start = RunStart::Relay { starts: Arc::new(starts), step, redraw_rng };
        Ok(self)
    }

    /// Whether a checkpoint start redraws the game's RNG register per run (as a start state's load does: a
    /// natural state, `zelda::rng`).  A checkpoint is otherwise the same machine for every run, and models that
    /// act by argmax then play the same game every time; the redraw is the only thing written, and a recording
    /// keeps it as edits (and its phase as META `rng_phase`).  Nothing changes for the other starts (a start
    /// state always redraws; a power-on start writes nothing).
    pub fn redrawing_rng(mut self, on: bool) -> Route {
        if let RunStart::Checkpoint { redraw_rng, .. } = &mut self.start {
            *redraw_rng = on;
        }
        self
    }

    /// The route started, run by run, from one of `states` (2.0.3.0; the owner, Dec 3: "segment measurements are also
    /// reported from typical whole-game arrivals"): harvested arrival states at the start state's own door (the same
    /// room, side and route visit, in the route's namespace; paths), the run's by its seed alone
    /// (`start_states::arrival_index` over the list as given), so two teams measured on the same seeds start from the
    /// same arrivals. An arrival is loaded as play left it: a natural RNG state and the door's reset rule as any
    /// start state's, but the room's memory as saved (no fresh room, no banked kills). Only for a route loaded with
    /// `start_from` (the door's saved state: it fixes the start step).
    pub fn with_arrivals(mut self, map: &GameMap, states: Vec<String>) -> Result<Route, String> {
        let door = StateName::parse(&self.start_state).filter(|_| self.start == RunStart::State);
        let Some(door) = door else {
            return Err("arrivals replace a start state's machine: name the door's saved state too (start_from)".into());
        };
        if states.is_empty() {
            return Err(format!("no arrival state for {}", door.stem()));
        }
        let ns = map.namespace(&self.name);
        for state in &states {
            if StateName::parse(state) != Some(door) || zelda::game_map::state_namespace(state) != ns {
                return Err(format!(
                    "arrival state {state} is not an arrival at {} of route '{}' (its name says another door or route)",
                    door.stem(),
                    self.name
                ));
            }
        }
        self.arrivals = states.into();
        Ok(self)
    }

    /// The state a run of `seed` starts from: its arrival ([`Route::with_arrivals`]), else the start state.
    fn run_state(&self, seed: Option<u64>) -> &str {
        match self.arrivals.len() {
            0 => &self.start_state,
            n => &self.arrivals[crate::start_states::arrival_index(seed.unwrap_or(0), n)],
        }
    }

    /// The route ended on entering route step `step`'s room by the route's own exit from the room before it
    /// (a wrong exit that lands in that room doesn't end the run), instead of at its end: a later step than the
    /// run starts on (set the start first).  Not together with a `stop_at` room.
    pub fn with_stop_step(mut self, map: &GameMap, step: usize) -> Result<Route, String> {
        if self.terminal.is_some() {
            return Err("a stop step and a stop_at room are exclusive".into());
        }
        let (steps, first) = (map.routes[&self.name].len(), self.first_step(map));
        if step >= steps || step <= first {
            return Err(format!(
                "stop step {step} is not a step of route '{}' after its start step {first} ({steps} steps)",
                self.name
            ));
        }
        self.terminal_step = Some(step);
        self.final_triforce = None;
        self.final_end = false;
        Ok(self)
    }

    /// Runs start with the clips switch `on` and, with `off_from`, turn it off there (round 22). A flip step must be
    /// a step of the route, a flip room a room of it. Without a flip the run stays on the way `on` selects, so a stop
    /// room or stop step (set them first) must be on that way after the start step: `--stop-at 4:0x20` (the plain
    /// way only) is refused with clips on.
    pub fn with_clips(mut self, map: &GameMap, on: bool, off_from: Option<ClipsFlip>) -> Result<Route, String> {
        let steps = &map.routes[&self.name];
        match off_from {
            Some(ClipsFlip::Step(k)) if k >= steps.len() => {
                return Err(format!("clips-off step {k} is not a step of route '{}' ({} steps)", self.name, steps.len()));
            }
            Some(ClipsFlip::Room(room)) if !steps.iter().any(|s| s.location() == room) => {
                return Err(format!("clips-off room {} is not a room of route '{}'", describe(room), self.name));
            }
            _ => {}
        }
        self.clips = on;
        self.clips_off_from = off_from;
        if off_from.is_none() {
            let first = self.first_step(map);
            let way = Way::of(on).name();
            if let Some(stop) = self.terminal
                && !steps[first + 1..].iter().any(|s| s.on_way(on) && s.location() == stop)
            {
                return Err(format!("stop_at {} is not a room of the {way} way after the start step", describe(stop)));
            }
            if let Some(k) = self.terminal_step
                && !steps[k].on_way(on)
            {
                return Err(format!("stop step {k} is not on the {way} way of route '{}'", self.name));
            }
        }
        Ok(self)
    }
}

/// Where a state store finds `name` (`TfzStore::path`): an absolute or existing path, else
/// `<states_dir>/<name>.state`.
fn state_file_path(states_dir: &Path, name: &str) -> PathBuf {
    let p = Path::new(name);
    if p.is_absolute() || p.exists() {
        p.to_path_buf()
    } else if name.ends_with(".state") {
        states_dir.join(name)
    } else {
        states_dir.join(format!("{name}.state"))
    }
}

/// The index of the route step a state's name encodes ([`StateName`]: its room, entry and visit; harvested names
/// alike), of the steps on the way `clips` selects if one of them does (4_31e: N with clips, W without), else of any;
/// 0 for the game start and names that encode no step of `route`.
fn start_step(map: &GameMap, route: &str, state: &str, clips: bool) -> usize {
    let Some(name) = StateName::parse(state) else {
        return 0;
    };
    let (steps, visits) = (&map.routes[route], &map.visits[route]);
    let encodes =
        |i: &usize| steps[*i].location() == name.location && steps[*i].entry == name.entry && visits[*i] == name.visit;
    (0..steps.len())
        .filter(encodes)
        .find(|&i| steps[i].on_way(clips))
        .or_else(|| (0..steps.len()).find(encodes))
        .unwrap_or(0)
}

/// One visit to one room.
#[derive(Clone, Debug, PartialEq)]
pub struct RoomRecord {
    pub index: usize,
    pub level: u8,
    /// '0x44'.
    pub room: String,
    pub in_cave: bool,
    pub specialist: String,
    /// The policy that played the visit when it is not the family's own (round 32: `family@route`, the route's own
    /// run before its `own_models_until` step; 2.0.3.0: `family@route[7x0d]`, the room's slot;
    /// `ChainEnv::route_parts`). JSON `policy`, absent for None.
    pub policy: Option<String>,
    pub steps: u64,
    pub frames: u64,
    pub health_in: f64,
    pub health_out: f64,
    pub max_health: i32,
    /// Keys Link carried on entering the room, and on leaving it, without cheated ones (the milestone record's
    /// `keys_in` is the Dodongo arrival's key count).
    pub keys_in: i32,
    pub keys_out: i32,
    /// Bombs Link carried on entering the room, and on leaving it, without cheated ones (round 25).
    pub bombs_in: i32,
    pub bombs_out: i32,
    /// Bombs of a route grant (routes.yaml `grant:`, `zelda::cheats`) Link held on entering the room, outstanding
    /// (round 32: d3first's bag; `bombs_in` + this is the bag).
    pub route_bombs_in: i32,
    /// in-progress, exit-correct, exit-wrong, retreat (the route step's `retreat` exit), retreat-limit (one retreat
    /// more than `MAX_RETREATS`: the run ends), missed (a route `heart` waypoint missed), death, stuck, cheated (the
    /// run stopped at its first cheated item, [`ChainEnv::stop_on_cheat`]), milestone, error.
    pub outcome: String,
    pub hearts_dropped: u32,
    pub hearts_taken: u32,
    pub hearts_healed: f64,
    pub hearts_wasted: f64,
    pub hearts_left: u32,
    pub hearts_expired: u32,
    /// None until the visit starts tracking (the milestone record has none: `{}`).
    pub linger: Option<LingerSummary>,
    pub blocks: u32,
    /// Longest stretch of the visit's actions without damage dealt (an observed enemy hit: on the step it lands)
    /// or taken.
    pub no_damage_max: u64,
    /// Bombs placed during the visit, and cheated items used (`zelda::cheats`; JSON `cheated_bombs`, `cheated_keys`,
    /// `cheated_rupees`).
    pub bombs_used: u32,
    /// What the bombs did, the 10th kills and the bomb pickups (`zelda::bombs`; JSON `bomb_<field>`).
    pub bombs: BombStats,
    /// Sword shots and kills by range (`zelda::beams`, round 38; JSON `beam_<field>`).
    pub beams: BeamStats,
    /// Darknut hits, kills and fight frames from the clump spot (`zelda::clump`, Clump58; JSON `clump_<field>`).
    pub clump: ClumpStats,
    /// The bombs at the wall the visit's step leaves through: when the first went down, what they caught, when the
    /// wall opened (`zelda::wall_fights`, 2.0.3.0; JSON `wall_bomb_<field>`).
    pub wall_bomb: WallBombStats,
    pub cheated: ItemCounts,
    /// Dodongo stuns and swallowed bombs during the visit ([`BossTransitions`]).
    pub boss_stuns: u32,
    pub boss_eats: u32,
    /// Grid-point skips completed and aborted during the visit (`zelda::clips`; JSON `clip_<field>`).
    pub clips: ClipStats,
    /// Wallmaster hands by wall and side, and Link's fires against them (`zelda::hands`, 2.0.4.0; JSON
    /// `hand_<field>`).
    pub hands: HandStats,
    /// The decisions taken in the visit (`zelda::decisions`; JSON `decisions`, `specialist_env::decisions_json`).
    pub decisions: DecisionStats,
    /// Actions that lost health during the visit (as an evaluation's `hits`), and hits on enemies
    /// (`Change::observed`; round 22).
    pub hits: u32,
    pub hits_dealt: u32,
    /// Steps a Bubble's touch landed in (`Change::bubble_touched`: the sword blocked, no health lost; round 38), and
    /// the frames of the steps begun with the sword blocked (as an evaluation's visit).
    pub bubble_touches: u32,
    pub sword_blocked_frames: u64,
    /// The visit's calm stretches (`zelda::aimless`, round 38: JSON `aimless_frames`, `calm_frames`,
    /// `calm_needed_frames`, `calm_stretches`, `calm_decisions`, `calm_away`, `calm_reversals`).
    pub aimless: AimlessSummary,
    /// The route step Link played on entering the room (`GameCompletion::step`; None off the route; round 22).
    pub step: Option<usize>,
    /// The run-time clips switch when the visit began (round 22; [`ChainEnv::set_clips_allowed`]), and every flip
    /// during it: (actions into the visit, the new value).
    pub clips_allowed: bool,
    pub clips_flips: Vec<(u64, bool)>,
    /// Loops through a maze room during the visit (round 24; `zelda::MazeLoop`): correct ones (the sequence's next
    /// edge, toward the objective's next room) and wrong ones (each also one of the run's wrong exits). The visit goes
    /// on through both; leaving by the sequence's last edge is the visit's exit.
    pub maze_loops: u32,
    pub maze_wrong_loops: u32,
    /// Kills, the damage-free kill streak and fairies in the visit, and every dropped heart and fairy with its fate
    /// (`zelda::supply`; JSON `kills`, `streak_in`, `streak_max`, `fairies_dropped`, `fairies_taken`, `drops`; round
    /// 25).
    pub supply: SupplyStats,
    pub drops: Vec<DropNote>,
    /// The route's goals for the visit: what its step expected and what happened (`zelda::goals`, round 40; JSON
    /// `goal_<field>`).
    pub goals: GoalRecord,
}

impl RoomRecord {
    /// `carried`: Link's natural keys and bombs and the route's granted bombs ([`ChainEnv::carried`]);
    /// `clips_allowed`: the run-time clips switch now (the milestone record's too: the switch the run ended with).
    fn new(
        index: usize,
        location: MapLocation,
        specialist: &str,
        state: &GameView,
        carried: (i32, i32, i32),
        outcome: &str,
        clips_allowed: bool,
    ) -> Self {
        let (keys, bombs, route_bombs) = carried;
        RoomRecord {
            index,
            level: location.level,
            room: format!("0x{:02x}", location.value),
            in_cave: location.in_cave,
            specialist: specialist.to_owned(),
            policy: None,
            steps: 0,
            frames: 0,
            health_in: state.health(),
            health_out: state.health(),
            max_health: state.max_health(),
            keys_in: keys,
            keys_out: keys,
            bombs_in: bombs,
            bombs_out: bombs,
            route_bombs_in: route_bombs,
            outcome: outcome.to_owned(),
            hearts_dropped: 0,
            hearts_taken: 0,
            hearts_healed: 0.0,
            hearts_wasted: 0.0,
            hearts_left: 0,
            hearts_expired: 0,
            linger: None,
            blocks: 0,
            no_damage_max: 0,
            bombs_used: 0,
            bombs: BombStats::default(),
            beams: BeamStats::default(),
            clump: ClumpStats::default(),
            wall_bomb: WallBombStats::default(),
            cheated: ItemCounts::default(),
            boss_stuns: 0,
            boss_eats: 0,
            clips: ClipStats::default(),
            hands: HandStats::entering(state),
            decisions: DecisionStats::default(),
            hits: 0,
            hits_dealt: 0,
            bubble_touches: 0,
            sword_blocked_frames: 0,
            aimless: AimlessSummary::default(),
            step: None,
            clips_allowed,
            clips_flips: Vec::new(),
            maze_loops: 0,
            maze_wrong_loops: 0,
            supply: SupplyStats::default(),
            drops: Vec::new(),
            goals: GoalRecord::default(),
        }
    }

    pub fn location(&self) -> MapLocation {
        let room = u8::from_str_radix(&self.room[2..], 16).expect("record room");
        MapLocation::new(self.level, room, self.in_cave)
    }

    /// `asdict(RoomRecord)`.
    pub fn to_json(&self) -> Value {
        let mut m = json!({
            "index": self.index, "level": self.level, "room": self.room, "in_cave": self.in_cave,
            "specialist": self.specialist, "steps": self.steps, "frames": self.frames,
            "health_in": self.health_in, "health_out": self.health_out, "max_health": self.max_health,
            "keys_in": self.keys_in, "keys_out": self.keys_out, "bombs_in": self.bombs_in, "bombs_out": self.bombs_out,
            "outcome": self.outcome, "hearts_dropped": self.hearts_dropped, "hearts_taken": self.hearts_taken,
            "hearts_healed": self.hearts_healed, "hearts_wasted": self.hearts_wasted,
            "hearts_left": self.hearts_left, "hearts_expired": self.hearts_expired,
            "linger": self.linger.as_ref().map_or_else(|| json!({}), linger_json),
            "blocks": self.blocks, "no_damage_max": self.no_damage_max, "bombs_used": self.bombs_used,
            "boss_stuns": self.boss_stuns, "boss_eats": self.boss_eats,
            "decisions": decisions_json(&self.decisions),
            "hits": self.hits, "hits_dealt": self.hits_dealt, "step": self.step,
            "clips_allowed": self.clips_allowed,
            "clips_flips": self.clips_flips.iter().map(|(steps, on)| json!({"step": steps, "clips": on}))
                .collect::<Vec<_>>(),
            "maze_loops": self.maze_loops, "maze_wrong_loops": self.maze_wrong_loops,
            "kills": self.supply.kills, "streak_in": self.supply.streak_in, "streak_max": self.supply.streak_max,
            "fairies_dropped": self.supply.fairies_dropped, "fairies_taken": self.supply.fairies_taken,
            "drops": self.drops.iter().map(drop_json).collect::<Vec<_>>(),
        });
        let o = m.as_object_mut().expect("object");
        o.insert("bubble_touches".into(), json!(self.bubble_touches));
        o.insert("sword_blocked_frames".into(), json!(self.sword_blocked_frames));
        for (name, value) in self.aimless.fields() {
            o.insert(name.into(), json!(value));
        }
        o.insert("route_bombs_in".into(), json!(self.route_bombs_in));
        if let Some(policy) = &self.policy {
            o.insert("policy".into(), json!(policy));
        }
        for &item in self.cheated.items() {
            o.insert(format!("cheated_{}", item.name()), json!(self.cheated[item]));
        }
        for (name, value) in self.bombs.fields() {
            o.insert(format!("bomb_{name}"), json!(value));
        }
        for (name, value) in self.beams.fields() {
            o.insert(format!("beam_{name}"), json!(value));
        }
        for (name, value) in self.clump.fields() {
            o.insert(format!("clump_{name}"), json!(value));
        }
        for (name, value) in self.wall_bomb.fields() {
            o.insert(format!("wall_bomb_{name}"), json!(value));
        }
        for (name, value) in self.clips.fields() {
            o.insert(format!("clip_{name}"), json!(value));
        }
        for (name, value) in self.hands.fields() {
            o.insert(format!("hand_{name}"), json!(value));
        }
        for (name, value) in self.goals.fields() {
            o.insert(format!("goal_{name}"), json!(value));
        }
        m
    }
}

/// One dropped heart or fairy of a visit (`zelda::supply::DropNote`).
fn drop_json(d: &DropNote) -> Value {
    json!({"kind": if d.fairy { "fairy" } else { "heart" }, "step": d.step, "deficit": d.deficit,
           "to_drop": d.to_drop, "to_objective": d.to_objective, "fate": d.fate.name(), "after": d.after,
           "hits": d.hits})
}

/// Everything one run produced.
#[derive(Clone, Debug, PartialEq)]
pub struct RunResult {
    pub route: String,
    pub seed: Option<u64>,
    /// in-progress, success, failure, error.
    pub result: String,
    pub reason: String,
    pub steps: u64,
    pub frames: u64,
    /// Rooms left through a route step's `retreat` exit (0x0a S before the white sword); the
    /// `MAX_RETREATS + 1`-th ends the run (`retreat-limit`).
    pub retreats: u32,
    /// Retreats taken with the clock held: fights left to end it (`zelda::objectives::GameCompletion::clock_retreat`;
    /// any other retreat under a clock counts here too). Apart from the rest, to the same limit.
    pub clock_retreats: u32,
    /// Wrong exits into tagged rooms (`exit-wrong` and the run goes on); the `MAX_WRONG_EXITS`-th ends the run.
    pub wrong_exits: u32,
    pub rooms: Vec<RoomRecord>,
    /// The clips switch the run started with (round 22; each room's record has its own and the flips).
    pub clips: bool,
}

impl RunResult {
    /// `asdict(RunResult)`.
    pub fn to_json(&self) -> Value {
        json!({
            "route": self.route, "seed": self.seed, "result": self.result, "reason": self.reason,
            "steps": self.steps, "frames": self.frames, "retreats": self.retreats,
            "clock_retreats": self.clock_retreats, "wrong_exits": self.wrong_exits, "clips": self.clips,
            "rooms": self.rooms.iter().map(RoomRecord::to_json).collect::<Vec<_>>(),
        })
    }
}

/// What the chain needs next.
#[derive(Clone, Debug)]
pub enum ChainStatus {
    /// `specialist` acts on `obs`; `new_room` is set on the first action of a room visit.
    Act {
        specialist: Arc<str>,
        obs: Box<Observation>,
        new_room: bool,
    },
    /// The run ended.
    Done(RunResult),
}

/// "(level 1, room 0x44)" / "(level 0, room 0x77, cave)".
pub fn describe(location: MapLocation) -> String {
    format!(
        "(level {}, room 0x{:02x}{})",
        location.level,
        location.value,
        if location.in_cave { ", cave" } else { "" }
    )
}

/// How many room entries in a row, ending with entering `location` after `visits` earlier ones (`visit(i)`: the i-th's
/// room and outcome), went back into the room before the last one (A B A B ...: 2 after A B A B).  A crossing through
/// a `retreat` exit and the way back from it are one round trip, capped by `MAX_RETREATS`: neither entry counts, and
/// neither breaks the run of them (CaveReentry, Dec 17: a missed whirlwind's retreat out of 0x3f into 0x2f and straight
/// back counted a return per miss, where the old detour through 0x2f's cave had broken the run).
fn returns_in_a_row<'a>(
    visits: usize,
    visit: impl Fn(usize) -> (MapLocation, &'a str),
    location: MapLocation,
) -> u32 {
    let entered = |i: usize| if i == visits { location } else { visit(i).0 };
    let mut count = 0;
    for i in (2..=visits).rev() {
        if entered(i) != entered(i - 2) {
            break;
        }
        // Room i was entered by leaving room i - 1, back into room i - 2.
        if !visit(i - 1).1.starts_with("retreat") && !visit(i - 2).1.starts_with("retreat") {
            count += 1;
        }
    }
    count
}

struct Acting {
    name: Arc<str>,
    config: Arc<SpecialistConfig>,
}

/// One chain run at a time over a session (`Runner`).
pub struct ChainEnv<N: Nes, St: StateStore<N::State>> {
    pub data: Arc<GameData>,
    session: Session<N>,
    store: St,
    /// The caller's configs by policy key (a family `F`, or `F@route` for a route's part; round 40: a slot's config
    /// follows the network in it, `runner.chain_config`), replacing [`GameData::chain_specialist`]'s. A key without
    /// one plays its family's (`F`), else the data's.
    pub configs: HashMap<String, Arc<SpecialistConfig>>,
    /// The route-part and room-slot policy keys the caller has a policy for (`family@route`, round 32;
    /// `zelda::GameMap::step_policy`; `family@route[7x0d]`, 2.0.3.0, `zelda::game_map::room_policy`): a room whose
    /// room slot is one of these is played by it on every step; else a room on a step before the route's
    /// `own_models_until` is played by its family's key there when it is one of these, else (and on every other
    /// step) by the family's own key.
    pub route_parts: HashSet<String>,
    pub route: Route,
    /// Run cap (`DEFAULT_MAX_STEPS`).
    pub max_steps: u64,
    /// Floor of the per-room step budget (`MIN_ROOM_STEPS`).
    pub min_room_steps: u64,
    /// Actions a run may take in one room, every family alike (None, the default: no such limit): the `n`-th in a
    /// visit that has not left ends the run `stuck` (`room-limit`), however large the family's own budget is and
    /// whether or not it has one. The owner, Dec 24: 2,000 is too long to wait.
    pub max_room_steps: Option<u64>,
    /// Retreats a run may take (`MAX_RETREATS`); one more ends it as `retreat-limit`.
    pub max_retreats: u32,
    /// Wrong exits into tagged rooms a run may take (`MAX_WRONG_EXITS`); reaching it ends the run `stuck`.
    pub max_wrong_exits: u32,
    /// Returns in a row into the room before the last a run may make (`MAX_BOUNCES`); reaching it ends the run
    /// `stuck`.
    pub max_bounces: u32,
    /// Player stall budget (`play-zelda.py`; None = off): after this many actions in a room without damage dealt
    /// or taken [`ChainEnv::stalled`] turns true; after twice as many the run ends `stuck`.
    pub stall_steps: Option<u64>,
    /// End the run on the action that spends its first cheated item (off by default: a run goes on). What counts is
    /// what the records count, granted units used (`CheatStep::cheated`): a grant given and taken back unused doesn't.
    /// It comes before every other ending of that action, a win included.
    pub stop_on_cheat: bool,
    /// Handoff harvesting ([`ChainEnv::set_harvest`]): the root the pre-entry states go under.
    harvest: Option<PathBuf>,
    /// Harvest every correct room entry, not only handoffs ([`ChainEnv::set_harvest`]'s `every_room`).
    harvest_every_room: bool,
    /// Actions since entering the room or the last damage dealt or taken.
    no_damage: u64,
    result: Option<RunResult>,
    objectives: Option<GameCompletion>,
    objective: Option<Objective>,
    current: Option<Acting>,
    change: Option<Change>,
    prev_objective: Option<Objective>,
    /// Why the acting family's mask blocks what it blocks (`ItemsConfig::mask_rules`, the route's rules; a replay's
    /// MASKS), as of the last `update_disabled_kinds`.
    mask_rules: Vec<(ActionKind, &'static str)>,
    hearts: HeartTracker,
    supply: SupplyTracker,
    /// The acting room's goals (`zelda::goals`, round 40).
    goals: GoalTracker,
    linger: LingerTracker,
    /// The acting room's calm stretches (`zelda::aimless`) and the state the next decision is taken in.
    aimless: AimlessTracker,
    aimless_at: Option<AimlessState>,
    /// The run's cheated bombs, keys and rupees (`zelda::cheats`).
    cheats: CheatLedger,
    /// The counts the last action's room was left with, without the grants taken back (`CheatStep::left_with`):
    /// written into a harvested pre-entry snapshot, which was taken before the take-back (F148).
    left_with: ItemCounts<Option<u8>>,
    builder: ObservationBuilder,
    /// Score every step as the acting specialist's training would ([`ChainEnv::set_rewards`]).
    rewards: bool,
    /// The acting specialist's episode, while rewards are on.
    track: Option<RewardTrack>,
    /// What the last step earned ([`ChainEnv::take_scored`]).
    scored: Option<Scored>,
    /// The name and delay the current run booted with (a power-on start).
    booted: Option<(String, u32)>,
    /// The decision that chooses the next step, for the room record ([`ChainEnv::note_decision`]).
    decision: Option<DecisionNote>,
    /// The run-time clips switch in force ([`ChainEnv::set_clips_allowed`]).
    clips_allowed: bool,
    /// A switch set mid-run, applied before the next decision is built.
    pending_clips: Option<bool>,
    /// The route's `clips_off_from` fired this run.
    clips_flipped: bool,
    /// A flip that takes effect at the room entry just made: the new room's record lists it at step 0.
    entry_flip: Option<bool>,
    /// Where runs are kept at the route's steps ([`ChainEnv::set_keep`]), and the last step this run was kept at.
    keep: Option<PathBuf>,
    kept_step: Option<usize>,
    /// The rooms the run visited before it was taken up here (a kept run's, `crate::kept`; empty for every other).
    before: Vec<Visited>,
    /// The policy and the last action of the kept run just taken up, until its first room is entered.
    taken_up: Option<(String, LastAction)>,
}

impl<N: Nes, St: StateStore<N::State>> ChainEnv<N, St> {
    /// The chain runs no critic unless [`ChainEnv::set_rewards`] is on, so its session looks ahead for bombs only
    /// (their hits go into the room records' bomb counts; the rest only credits rewards).
    pub fn new(data: Arc<GameData>, nes: N, store: St, route: Route) -> Self {
        // The map the route plays (game.yaml rooms of its own over the others, `GameMap::route_map`).
        let mut session = Session::new(nes, data.map.route_map(&route.name));
        session.look_ahead = zelda::LookAhead::Bombs;
        ChainEnv {
            session,
            data,
            store,
            configs: HashMap::new(),
            route_parts: HashSet::new(),
            route,
            max_steps: DEFAULT_MAX_STEPS,
            min_room_steps: MIN_ROOM_STEPS,
            max_room_steps: None,
            max_retreats: MAX_RETREATS,
            max_wrong_exits: MAX_WRONG_EXITS,
            max_bounces: MAX_BOUNCES,
            stall_steps: None,
            stop_on_cheat: false,
            harvest: None,
            harvest_every_room: false,
            no_damage: 0,
            result: None,
            objectives: None,
            objective: None,
            mask_rules: Vec::new(),
            current: None,
            change: None,
            prev_objective: None,
            hearts: HeartTracker::default(),
            supply: SupplyTracker::default(),
            goals: GoalTracker::default(),
            linger: LingerTracker::default(),
            aimless: AimlessTracker::default(),
            aimless_at: None,
            cheats: CheatLedger::default(),
            left_with: ItemCounts::default(),
            builder: ObservationBuilder::new(true, false),
            rewards: false,
            track: None,
            scored: None,
            booted: None,
            decision: None,
            clips_allowed: true,
            pending_clips: None,
            clips_flipped: false,
            entry_flip: None,
            keep: None,
            kept_step: None,
            before: Vec::new(),
            taken_up: None,
        }
    }

    pub fn session(&self) -> &Session<N> {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut Session<N> {
        &mut self.session
    }

    pub fn store(&self) -> &St {
        &self.store
    }

    /// The session and the store at once (a recorder in the emulator needs the store's encoding).
    pub fn session_and_store(&mut self) -> (&mut Session<N>, &St) {
        (&mut self.session, &self.store)
    }

    pub fn into_parts(self) -> (Session<N>, St) {
        (self.session, self.store)
    }

    /// The run so far (None before the first reset).
    pub fn result(&self) -> Option<&RunResult> {
        self.result.as_ref()
    }

    /// The policy acting now: its family, or `family@route` for a route's own run (round 32, [`ChainEnv::route_parts`]).
    pub fn specialist(&self) -> Option<&str> {
        self.current.as_ref().map(|c| &*c.name)
    }

    /// The policy key that plays `family`'s room `location` on route step `step` (the room's step, or off the route
    /// the run's last: a wrong exit stays in its part; None: the family's own): the room's slot
    /// (`zelda::game_map::room_policy`) when the caller has a policy for it, whatever the step (a room slot is over
    /// the family's keys, whichever order a team spec names them in); else the step's key
    /// (`zelda::GameMap::step_policy`) when the caller has a policy for it ([`ChainEnv::route_parts`]).
    fn policy_key(&self, map: &zelda::GameMap, step: Option<usize>, family: &str, location: MapLocation) -> String {
        pick_policy(&self.route_parts, map, &self.route.name, step, family, location)
    }

    /// The objective the last decision was built with (None before the first reset).
    pub fn objective(&self) -> Option<&Objective> {
        self.objective.as_ref()
    }

    /// The stall budget is set and the acting room has gone `stall_steps` actions without damage either way.
    pub fn stalled(&self) -> bool {
        self.stall_steps.is_some_and(|n| self.no_damage >= n)
    }

    /// The decision that chooses the next step (the pool's actor), counted in the room record's `decisions`.
    pub fn note_decision(&mut self, note: DecisionNote) {
        self.decision = Some(note);
    }

    /// Actions in a row without progress in the acting room (its linger count, `zelda::linger`).
    pub fn quiet_steps(&self) -> u32 {
        self.linger.tail_steps()
    }

    /// The rules behind the current mask's blocks (a replay's MASKS; nothing reads them in play).
    pub fn mask_rules(&self) -> &[(ActionKind, &'static str)] {
        &self.mask_rules
    }

    /// The route's objectives (None before a run starts): the route step, way and stretch a replay labels.
    pub fn completion(&self) -> Option<&GameCompletion> {
        self.objectives.as_ref()
    }

    /// The acting specialist's reward shaping (None before a run starts): which targets its observation sees.
    pub fn acting_reward(&self) -> Option<&crate::config::RewardConfig> {
        self.current.as_ref().map(|c| &c.config.reward)
    }

    /// Cheated items used so far this run.
    pub fn cheated(&self) -> ItemCounts {
        self.cheats.cheated
    }

    /// What Link carries into a room record in `state`: his natural keys and bombs (`CheatLedger::natural`) and the
    /// route's granted bombs still outstanding (`CheatLedger::route_granted`).
    fn carried(&self, state: &GameView) -> (i32, i32, i32) {
        let natural = |item| self.cheats.natural(item, state);
        (natural(CheatItem::Keys), natural(CheatItem::Bombs), self.cheats.route_granted(CheatItem::Bombs))
    }

    /// `objective` targets the bomb wall the route leaves through (`objective::wall_is_next`: where the wall's bomb is
    /// offered on demand, `zelda::cheats`), judged with the acting family's reward (the default one before the run's
    /// first).
    fn wall_is_next(&self, objective: &Objective, state: &GameView) -> bool {
        match &self.current {
            Some(acting) => objective::wall_is_next(objective, state, &acting.config.reward),
            None => objective::wall_is_next(objective, state, &crate::config::RewardConfig::default()),
        }
    }

    /// What a run continuing from the current state needs beyond the machine: the route step Link is
    /// playing (None off the route or before the first reset) and the cheat-granted items he holds, by kind.
    pub fn context(&self) -> (Option<usize>, Grants) {
        (self.objectives.as_ref().and_then(GameCompletion::step), self.cheats.grants())
    }

    /// The name registered and the idle frames of the current run's power-on start (None for other starts).
    pub fn booted(&self) -> Option<(&str, u32)> {
        self.booted.as_ref().map(|(name, delay)| (name.as_str(), *delay))
    }

    /// From the next reset on, score every step with the acting specialist's training rewards
    /// ([`ChainEnv::take_scored`]; the session then runs the weapon look-ahead those rewards credit).  A run is
    /// cut into the episodes training would see: a new one whenever the acting specialist changes or the
    /// acting specialist's own end conditions fire.
    pub fn set_rewards(&mut self, on: bool) {
        self.rewards = on;
        self.session.look_ahead = if on { zelda::LookAhead::All } else { zelda::LookAhead::Bombs };
    }

    /// What the last step earned under the acting specialist's training rewards (once; None with rewards off).
    pub fn take_scored(&mut self) -> Option<Scored> {
        self.scored.take()
    }

    /// Harvest handoff states into `dir` (None = off): every correct room entry where the acting specialist changes
    /// saves its pre-entry savestate as `dir/<new specialist>/<level>_<room><side>[_v<visit>]_h<seed>_<n>.state`
    /// ([`harvest_filename`]; `n` = the room's index in the run, a run without a seed counts as seed 0), the true
    /// health, position and items the upstream specialist handed over. The run's first room (the route's start
    /// state) is not a handoff. `every_room`: every correct room entry, also one from a room of the same family (the
    /// rooms a handoff harvest never sees: Dungeon 8's 0x4e-0x3e-0x3f, the Olive Garden's fight from 0x06), filed
    /// under the specialist that plays the room.
    pub fn set_harvest(&mut self, dir: Option<PathBuf>, every_room: bool) {
        self.session.set_capture_pre_entry(dir.is_some());
        self.harvest = dir;
        self.harvest_every_room = every_room;
    }

    /// Whether a room of `family` is a handoff: another family than the one that acted (a route's own run handing its
    /// family's room to the default run is none).
    fn is_handoff(&self, family: &str) -> bool {
        self.current.as_ref().is_none_or(|c| zelda::game_map::split_policy(&c.name).0 != family)
    }

    /// Keeps every run in `dir` (None = off) at each route step it gets to by the route's own exits, the first time it
    /// does: `dir/<step>/<seed>.state` and `.json` (`crate::kept`), for another run to go on from
    /// ([`RunStart::Relay`]). The stop step's room then counts as entered by the run that stops there: with a harvest
    /// on, its pre-entry state is harvested by that run, not by those that go on.
    pub fn set_keep(&mut self, dir: Option<PathBuf>) {
        self.keep = dir;
    }

    /// Writes the run as it stands on entering step `step`'s room, before that room is tracked. An entry no kept run
    /// says all of is an error, never kept as less: a step's `grant:` (written after the objective was asked for) and a
    /// clips flip on this entry (the room's record names it); no relay's route has either.
    fn keep_run(&self, step: usize) -> Result<(), String> {
        let (Some(dir), Some(result), Some(gc), Some(change), Some(current)) =
            (&self.keep, &self.result, &self.objectives, &self.change, &self.current)
        else {
            return Ok(());
        };
        if gc.step_grant().is_some() || self.entry_flip.is_some() {
            return Err(format!("step {step} grants items or flips the clips: a run can't be kept there"));
        }
        let dir = dir.join(step.to_string());
        let snapshot = self.session.snapshot();
        let visited = |r: &RoomRecord| Visited { location: r.location(), outcome: r.outcome.clone(), step: r.step };
        let kept = Kept {
            version: crate::kept::VERSION,
            route: self.route.name.clone(),
            step,
            session_frames: snapshot.total_frames,
            session_steps: snapshot.steps,
            steps: result.steps,
            frames: result.frames,
            retreats: result.retreats,
            clock_retreats: result.clock_retreats,
            wrong_exits: result.wrong_exits,
            rooms: self.before.iter().cloned().chain(result.rooms.iter().map(visited)).collect(),
            completion: gc.memory(),
            cheats: self.cheats.memory(),
            clips_allowed: self.clips_allowed,
            clips_flipped: self.clips_flipped,
            acting: current.name.to_string(),
            last: LastAction {
                action: change.action.to_indices(),
                frames: change.frames,
                interrupt: change.interrupt.map(|i| i.index()),
            },
        };
        let path = dir.join(format!("{}.state", result.seed.unwrap_or(0)));
        std::fs::create_dir_all(&dir)
            .map_err(EnvError::from)
            .and_then(|()| kept.write(&path))
            .and_then(|()| self.store.save(&path, &snapshot))
            .map_err(|e| format!("keep {}: {e}", path.display()))
    }

    /// Saves the pre-entry state of the room entry just made (a handoff to `name`, or any entry with
    /// `harvest_every_room`; room index `n`), named for the route visit of the step Link plays there.
    fn harvest_entry(&self, name: &str, n: usize) -> Result<(), String> {
        let (Some(dir), Some(change), Some(pre_entry)) = (
            &self.harvest,
            &self.change,
            self.session.last_pre_entry(),
        ) else {
            return Ok(());
        };
        let seed = self.result.as_ref().and_then(|r| r.seed).unwrap_or(0);
        let visit = self.objectives.as_ref().and_then(|gc| Some(self.data.map.visits[gc.route()][gc.step()?]));
        let visit = visit.unwrap_or(1);
        let (prev, curr) = (change.previous.full_location(), change.state.full_location());
        let Some(file) = harvest_filename(prev, curr, visit, seed, n, self.data.map.namespace(&self.route.name)) else {
            return Ok(());
        };
        // Round 42: only a state the route can be in is written, the test a training reset applies to a harvested
        // start (`zelda::objectives::start_on_route`: Link's pieces and items the route's at a step of the room).
        if let Some(entry) = zelda::objectives::route_entry(prev, curr)
            && !zelda::objectives::start_on_route(&self.data.map, curr, entry, visit, &self.route.name, &change.state)
        {
            return Ok(());
        }
        let dir = dir.join(name);
        let path = dir.join(file);
        let mut snapshot = pre_entry.clone();
        for item in CheatItem::ALL {
            if let Some(n) = self.left_with[item] {
                N::poke_state(&mut snapshot.machine, item.var().addr(), item.byte(i32::from(n)));
            }
        }
        std::fs::create_dir_all(&dir)
            .map_err(EnvError::from)
            .and_then(|()| self.store.save(&path, &snapshot))
            .map_err(|e| format!("harvest {}: {e}", path.display()))
    }

    /// The route's start state loaded as a fresh run (a natural RNG state and the spawns drawn from `rng`) and its
    /// route state; with arrivals ([`Route::with_arrivals`]) the run's own arrival state, its room's memory as saved.
    fn start_from_state(&mut self, seed: Option<u64>, rng: &mut ChaCha8Rng) -> Result<GameCompletion, EnvError> {
        let name = self.route.run_state(seed).to_owned();
        self.load_start(&name, !self.route.arrivals.is_empty(), rng)?;
        self.game_start_route(&name, rng)
    }

    /// Loads the state `name` as a fresh run's start; `arrival`: its room's memory as saved.
    fn load_start(&mut self, name: &str, arrival: bool, rng: &mut ChaCha8Rng) -> Result<(), EnvError> {
        let saved = self.store.load(name)?;
        // Round 29: a start in a room the route comes back to enters it with the kills its earlier visit left
        // (routes.yaml `banked_kills`, on the way the run's clips switch starts on), as a played run finds it. An
        // arrival holds the kills its own run left there.
        let banked_kills = StateName::parse(name)
            .filter(|_| !arrival)
            .and_then(|named| {
                let kills = zelda::objectives::start_banked_kills(
                    self.session.game_map(),
                    named.location,
                    Some(named.entry),
                    Some(named.visit),
                    Some(&self.route.name),
                    self.route.clips,
                )?;
                Some(((named.location.level, named.location.value), kills))
            })
            .into_iter()
            .collect();
        let opts = LoadOptions {
            randomize_rng: true,
            fresh_room: !arrival,
            banked_kills,
            // Round 43, the reset rule (as a training reset's, drawn from the run's seed alone): the first room gets
            // only values some play can bring to its door; the game carries `$524` on from there.
            entry: self.data.entry_rule(self.data.map.namespace(&self.route.name)).map(|rule| {
                zelda::room_entry::EntryDraw::new(rule, zelda::room_entry::Layout::Valid)
            }),
            ..Default::default()
        };
        self.session.load_watched(&saved.machine, &saved.watch, &opts, rng)?;
        Ok(())
    }

    /// The route state of a run whose session stands at the state named `start_state` would load.
    fn game_start_route(&mut self, start_state: &str, rng: &mut ChaCha8Rng) -> Result<GameCompletion, EnvError> {
        let state = self.session.state().clone();
        let (route, step) = start_route(
            self.session.game_map(),
            state.full_location(),
            state_entry(start_state),
            state_visit(start_state),
            rng,
            Some(&self.route.name),
            &state,
            self.route.clips,
        );
        GameCompletion::new(self.session.game_map().clone(), &route, step).map_err(EnvError::State)
    }

    /// Console power on to the first controllable frame by inputs alone (`zelda::power_on`): the run's delay
    /// (unless fixed, the frame rule of its seed: `power_on::run_delay`; a run without a seed counts as seed 0)
    /// is idled on the file-select screen, from the store's nearest saved idle state when it has one (the
    /// emulator is told the inputs that state stands for, so a recording is the same either way).
    fn start_from_power_on(
        &mut self,
        name: &str,
        delay: Option<u32>,
        seed: Option<u64>,
        rng: &mut ChaCha8Rng,
    ) -> Result<GameCompletion, EnvError> {
        let delay = delay.unwrap_or_else(|| power_on::run_delay(seed.unwrap_or(0)));
        let base = power_on::nearest_idle(delay);
        let idle = if base > 0 { self.store.power_on_idle(base)? } else { None };
        let nes = self.session.nes_mut();
        match idle {
            Some(idle) => {
                nes.restore(&idle);
                for (buttons, frames) in power_on::TO_FILE_SELECT {
                    nes.skipped(buttons, frames);
                }
                nes.skipped(0, base);
                power_on::idle(nes, delay - base);
            }
            None => {
                nes.restore(&self.store.power_on()?);
                power_on::to_file_select(nes)?;
                power_on::idle(nes, delay);
            }
        }
        power_on::register_and_start(nes, name)?;
        let live = self.session.nes().snapshot();
        self.session.load(&live, &LoadOptions::default(), rng)?;
        self.booted = Some((name.to_owned(), delay));
        self.game_start_route("start", rng)
    }

    /// A checkpoint restored on its route step: no frame runs, and nothing is written unless `redraw_rng` (then
    /// a natural RNG state, its phase drawn from `rng`: `zelda::rng`), before the first frame.
    fn start_from_checkpoint(
        &mut self,
        state: &[u8],
        step: usize,
        redraw_rng: bool,
        rng: &mut ChaCha8Rng,
    ) -> Result<GameCompletion, EnvError> {
        let snapshot = self.store.decode(state)?;
        self.session.restore(&snapshot);
        if redraw_rng {
            self.session.write_rng(zelda::rng::draw_phase(rng));
        }
        GameCompletion::new(self.session.game_map().clone(), &self.route.name, Some(step)).map_err(EnvError::State)
    }

    /// The walk's state `name` loaded as a fresh run's start, with `bag` in place of what the walk held there
    /// ([`LegStart::Walked`]; no more than Link can hold).
    fn start_from_walk(&mut self, name: &str, bag: Bag, rng: &mut ChaCha8Rng) -> Result<GameCompletion, EnvError> {
        self.load_start(name, false, rng)?;
        let state = self.session.state();
        let [containers, partial] = hearts_encoding(i64::from(bag.half_hearts), i64::from(state.max_health()));
        let bombs = bag.bombs.min(state.var(Var::BombMax).clamp(0, 255) as u8);
        self.session.apply_ram(&[
            containers,
            partial,
            (Var::Bombs, bombs),
            (Var::Keys, bag.keys),
            (Var::Rupees, bag.rupees),
        ]);
        self.game_start_route(name, rng)
    }

    /// Takes the kept run `path` up where it stopped (`crate::kept`), the result's totals and the ledger with it: its
    /// route state, and the objective of the room it stands in.
    fn take_up(
        &mut self,
        path: &str,
        step: usize,
        redraw_rng: bool,
        rng: &mut ChaCha8Rng,
    ) -> Result<(GameCompletion, Objective), EnvError> {
        let kept = Kept::read(Path::new(path))?;
        if (kept.route.as_str(), kept.step) != (self.route.name.as_str(), step) {
            return Err(EnvError::State(format!(
                "{path} was kept at step {} of route '{}', not at step {step} of '{}'",
                kept.step, kept.route, self.route.name
            )));
        }
        let mut snapshot = self.store.load(path)?;
        (snapshot.total_frames, snapshot.steps) = (kept.session_frames, kept.session_steps);
        self.session.restore(&snapshot);
        if redraw_rng {
            self.session.write_rng(zelda::rng::draw_phase(rng));
        }
        let map = self.session.game_map().clone();
        let mut gc = GameCompletion::remembering(map, &self.route.name, kept.completion).map_err(EnvError::State)?;
        self.cheats.remember(&kept.cheats, &gc);
        let result = self.result.as_mut().expect("run started");
        (result.steps, result.frames) = (kept.steps, kept.frames);
        (result.retreats, result.clock_retreats, result.wrong_exits) =
            (kept.retreats, kept.clock_retreats, kept.wrong_exits);
        self.before = kept.rooms;
        self.clips_allowed = kept.clips_allowed;
        self.clips_flipped = kept.clips_flipped;
        self.taken_up = Some((kept.acting, kept.last));
        self.kept_step = Some(step);
        // The route's memory is of after this room was entered, so asking again changes nothing in it.
        let state = self.session.state().clone();
        let objective = gc.objectives(None, &state);
        Ok((gc, objective))
    }

    /// Starts a run as the route says ([`RunStart`]); `rng` draws what the start leaves to chance (a start
    /// state's RNG bytes and spawn); a power-on start's delay comes from `seed`.  A start that can't be loaded
    /// ends the run as `error`.
    pub fn reset(
        &mut self,
        seed: Option<u64>,
        rng: &mut ChaCha8Rng,
    ) -> Result<ChainStatus, EnvError> {
        self.result = Some(RunResult {
            route: self.route.name.clone(),
            seed,
            result: "in-progress".into(),
            reason: String::new(),
            steps: 0,
            frames: 0,
            retreats: 0,
            clock_retreats: 0,
            wrong_exits: 0,
            clips: self.route.clips,
            rooms: Vec::new(),
        });
        self.current = None;
        self.change = None;
        self.prev_objective = None;
        self.track = None;
        self.scored = None;
        self.booted = None;
        self.decision = None;
        self.before.clear();
        self.taken_up = None;
        self.kept_step = None;
        self.pending_clips = None;
        self.entry_flip = None;
        let (started, granted) = match self.route.start.clone() {
            RunStart::State => (self.start_from_state(seed, rng), None),
            RunStart::PowerOn { name, delay } => (self.start_from_power_on(&name, delay, seed, rng), None),
            RunStart::Checkpoint { state, step, granted, redraw_rng } => {
                (self.start_from_checkpoint(&state, step, redraw_rng, rng), Some(granted))
            }
            RunStart::Relay { starts, step, redraw_rng } => match seed.and_then(|seed| starts.get(&seed)) {
                None => (Err(EnvError::State(format!("the leg has no start for seed {seed:?}"))), None),
                Some(LegStart::Walked { start_state, bag }) => (self.start_from_walk(start_state, *bag, rng), None),
                Some(LegStart::Kept(path)) => {
                    return match self.take_up(path, step, redraw_rng, rng) {
                        Ok((gc, objective)) => {
                            self.objective = Some(objective);
                            self.objectives = Some(gc);
                            Ok(self.advance())
                        }
                        Err(EnvError::State(reason)) => Ok(self.error(reason)),
                        Err(e) => Err(e),
                    };
                }
            },
        };
        let mut gc = match started {
            Ok(gc) => gc,
            Err(EnvError::State(reason)) => return Ok(self.error(reason)),
            Err(e) => return Err(e),
        };
        let state = match granted {
            Some(granted) => self.cheats.resume(&mut self.session, &gc, granted),
            None => self.cheats.begin(&mut self.session, &gc),
        };
        let clips = self.clips_in(state.full_location());
        gc.set_clips(clips.enabled);
        gc.set_wrap_ways(clips.wrap_ways);
        gc.set_keep_fairy(self.keep_fairy_in(state.full_location()));
        gc.set_push_trip(self.push_trip_in(state.full_location()));
        self.clips_allowed = self.route.clips;
        self.clips_flipped = false;
        gc.set_clips_allowed(self.clips_allowed);
        // The route's bag tests count Link's own bombs: the ledger's grants left out (round 40).
        gc.set_cheated_bombs(self.cheats.outstanding(CheatItem::Bombs));
        let mut objective = gc.objectives(None, &state);
        if self.clips_flip_due(&gc, state.full_location()) {
            self.clips_flipped = true;
            self.entry_flip = Some(false);
            self.clips_allowed = false;
            gc.set_clips_allowed(false);
            objective = gc.objectives(None, &state);
        }
        self.objective = Some(objective);
        self.objectives = Some(gc);
        Ok(self.advance())
    }

    /// The run-time clips switch (round 22): from the next decision on (the observation and mask already handed out
    /// stay as they are) CLIP is offered only where the family has `clips: true` and this is on, and the route
    /// follows the way it selects through every stretch (`zelda::objectives`, re-planning from where Link stands).
    /// The flip is recorded in the room records. Runs started later begin with [`Route::clips`].
    pub fn set_clips_allowed(&mut self, on: bool) {
        self.pending_clips = Some(on);
    }

    /// The switch runs started from now on begin with (the route's [`Route::clips`]; `play-zelda.py`'s key through
    /// the pool's `ClipsSwitch`). Unlike [`Route::with_clips`] nothing is checked: a stop room or step the new
    /// way never reaches lets the run play on to the route's end.
    pub fn set_run_clips(&mut self, on: bool) {
        self.route.clips = on;
    }

    /// The switch the last decision was built with.
    pub fn clips_allowed(&self) -> bool {
        self.clips_allowed
    }

    /// The route's `clips_off_from` fires here: the switch is on, it hasn't fired this run, and Link is in its room
    /// (a room) or on its step (a step).
    fn clips_flip_due(&self, gc: &GameCompletion, location: MapLocation) -> bool {
        self.clips_allowed
            && !self.clips_flipped
            && match self.route.clips_off_from {
                Some(ClipsFlip::Room(room)) => room == location,
                Some(ClipsFlip::Step(k)) => gc.step() == Some(k),
                None => false,
            }
    }

    /// Executes the acting specialist's action.
    pub fn step(&mut self, action: Action) -> Result<ChainStatus, EnvError> {
        let result = self.result.as_ref().ok_or(EnvError::EpisodeFinished)?;
        if result.result != "in-progress" {
            return Err(EnvError::EpisodeFinished);
        }
        if !self.session.mask().is_allowed(&action) {
            let state = self.session.state().clone();
            self.finish_record(&state);
            let name = self.current.as_ref().map_or("?", |c| &*c.name).to_owned();
            let reason = format!(
                "{name} chose masked action {action} (legal: {})",
                self.session.mask()
            );
            return Ok(self.error(reason));
        }
        if let Some(track) = &mut self.track
            && track.ended()
        {
            track.restart(self.session.state(), self.objective.as_ref().expect("run started"));
        }
        let change = self.session.act(action)?;
        // The cheated items' state carries on (mask, observation); `change` keeps what the action did.
        let (cheats, state) = self.cheats.after_action(
            &mut self.session,
            self.objectives.as_ref().expect("run started"),
            &change,
        );
        self.left_with = cheats.left_with;
        let taken = self.hearts.taken;
        self.hearts.follow(&HeartView::of(&state), &change);
        let prev_objective = self.objective.take().expect("run started");
        let route_step = self.objectives.as_ref().and_then(GameCompletion::step);
        let entered = state.full_location() != change.previous.full_location();
        // A new room: the path search follows its family's `clips:` switch from the objective on, the fight's targets
        // its `reward.keep_fairy`, a push block's side its `reward.push_trip`.
        let here = state.full_location();
        let switches = entered.then(|| (self.clips_in(here), self.keep_fairy_in(here), self.push_trip_in(here)));
        let gc = self.objectives.as_mut().expect("run started");
        if let Some((clips, keep_fairy, push_trip)) = switches {
            gc.set_clips(clips.enabled);
            gc.set_wrap_ways(clips.wrap_ways);
            gc.set_keep_fairy(keep_fairy);
            gc.set_push_trip(push_trip);
        }
        gc.set_cheated_bombs(self.cheats.outstanding(CheatItem::Bombs));
        let mut flip = self.pending_clips.take().filter(|&on| on != self.clips_allowed);
        if let Some(on) = flip {
            gc.set_clips_allowed(on);
        }
        let mut objective = gc.objectives(Some(&change.previous), &state);
        if let Some(on) = flip {
            self.clips_allowed = on;
        }
        let gc = self.objectives.as_ref().expect("run started");
        if entered && self.clips_flip_due(gc, state.full_location()) {
            self.clips_flipped = true;
            self.clips_allowed = false;
            flip = Some(false);
            let gc = self.objectives.as_mut().expect("run started");
            gc.set_clips_allowed(false);
            objective = gc.objectives(None, &state);
        }
        // A route step's grant on reaching it (routes.yaml `grant:`): the state carries on with it.
        let gc = self.objectives.as_ref().expect("run started");
        let state = self.cheats.follow_route(&mut self.session, gc).unwrap_or(state);
        self.supply.update(&change, &state, &objective);
        self.goals.update(&change, &state, &objective);
        self.linger.update(
            &LingerState::of(&change.previous, &prev_objective),
            &LingerState::of(&state, &objective),
            &LingerStep::of(&change),
            self.hearts.taken - taken,
            || linger_wavefront(&state, &objective, None),
        );
        let at = self.aimless_state(&state, &objective);
        if let Some(prev_at) = self.aimless_at.replace(at) {
            let at = self.aimless_at.as_ref().expect("just set");
            self.aimless.update(&prev_at, at, &AimlessStep::of(&change), false, || {
                linger_wavefront(&state, &objective, None)
            });
        }
        self.scored = match &mut self.track {
            Some(track) => {
                let gc = self.objectives.as_ref().expect("run started");
                let config = &self.current.as_ref().expect("run started").config;
                let heart = HeartContext {
                    values: self.data.heart_values_for(config, gc.route()),
                    step: route_step,
                    next: gc.step(),
                    clips: gc.clips_allowed(),
                };
                Some(track.step(self.session.game_map(), &change, &state, &objective, &heart)?)
            }
            None => None,
        };
        let gc = self.objectives.as_ref().expect("run started");
        let wall = gc.wall_event(&change.previous, &change.state);
        let summary = self.linger.summary();
        let result = self.result.as_mut().unwrap();
        let record = result.rooms.last_mut().expect("room record");
        record.linger = Some(summary);
        record.aimless = self.aimless.summary();
        record.goals = self.goals.record;
        record.blocks += change.blocks() as u32;
        record.bombs_used += cheats.used.bombs;
        record.bombs.update(&change);
        record.beams.update(&change);
        record.clump.update(&change);
        record.wall_bomb.update(&change, wall, record.frames);
        record.clips.update(&change);
        record.hands.update(&change);
        record.hits += u32::from(change.health_lost > 0.0);
        record.hits_dealt += change.observed.hits() as u32;
        record.bubble_touches += u32::from(change.bubble_touched());
        if change.previous.is_sword_blocked() {
            record.sword_blocked_frames += (change.frames + change.menu_frames) as u64;
        }
        record.cheated += cheats.cheated;
        let boss = BossTransitions::of(&change);
        record.boss_stuns += boss.stuns;
        record.boss_eats += boss.eats;
        record.steps += 1;
        match flip {
            Some(on) if entered => self.entry_flip = Some(on),
            Some(on) => record.clips_flips.push((record.steps, on)),
            None => {}
        }
        record.frames += (change.frames + change.menu_frames) as u64;
        if change.health_lost > 0.0 || !change.observed.enemies_hit.is_empty() {
            self.no_damage = 0;
        } else {
            self.no_damage += 1;
        }
        record.no_damage_max = record.no_damage_max.max(self.no_damage);
        record
            .decisions
            .update(self.decision.take(), change.health_lost > 0.0, state.game_over());
        result.steps += 1;
        result.frames += (change.frames + change.menu_frames) as u64;
        self.objective = Some(objective);
        self.prev_objective = Some(prev_objective);
        self.change = Some(change);
        if self.stop_on_cheat
            && let Some(item) = CheatItem::ALL.into_iter().find(|&item| cheats.cheated[item] > 0)
        {
            self.result.as_mut().unwrap().rooms.last_mut().unwrap().outcome = "cheated".into();
            self.finish_record(&state);
            let result = self.result.as_mut().unwrap();
            let record = result.rooms.last().unwrap();
            let at = record.step.map_or("off the route".into(), |step| format!("route step {step}"));
            result.reason = format!(
                "cheated: {} {} in {}, {at}, frame {}",
                cheats.cheated[item],
                item.name(),
                describe(record.location()),
                result.frames
            );
            result.result = "failure".into();
            return Ok(ChainStatus::Done(result.clone()));
        }
        if state.game_over() {
            let result = self.result.as_mut().unwrap();
            result.rooms.last_mut().unwrap().outcome = "death".into();
            self.finish_record(&state);
            let result = self.result.as_mut().unwrap();
            result.result = "failure".into();
            result.reason = format!("died in {}", describe(state.full_location()));
            return Ok(ChainStatus::Done(result.clone()));
        }
        if let Some(reason) = self.objectives.as_ref().and_then(|o| o.missed()).map(str::to_owned) {
            self.result.as_mut().unwrap().rooms.last_mut().unwrap().outcome = "missed".into();
            self.finish_record(&state);
            let result = self.result.as_mut().unwrap();
            result.result = "failure".into();
            result.reason = reason;
            return Ok(ChainStatus::Done(result.clone()));
        }
        if let Some(level) = self.route.final_triforce
            && state.has_triforce(level)
        {
            self.result.as_mut().unwrap().rooms.last_mut().unwrap().outcome = "exit-correct".into();
            self.finish_record(&state);
            let keys = self.carried(&state);
            let result = self.result.as_mut().unwrap();
            result.result = "success".into();
            result.reason = format!("took the level {level} triforce");
            let index = self.before.len() + result.rooms.len();
            let location = state.full_location();
            result
                .rooms
                .push(RoomRecord::new(index, location, "-", &state, keys, "milestone", self.clips_allowed));
            return Ok(ChainStatus::Done(result.clone()));
        }
        if self.route.final_end && zelda::objectives::game_ended(&state) {
            let missing = zelda::route_items::missing_at_the_end(self.session.game_map(), &self.route.name, &state);
            if !missing.is_empty() {
                self.finish_record(&state);
                return Ok(self.error(format!(
                    "the game ended on route '{}' without {} (routes.yaml `items: all`)",
                    self.route.name,
                    missing.join(", ")
                )));
            }
            self.result.as_mut().unwrap().rooms.last_mut().unwrap().outcome = "exit-correct".into();
            self.finish_record(&state);
            let keys = self.carried(&state);
            let result = self.result.as_mut().unwrap();
            result.result = "success".into();
            result.reason = format!("the game ended in {}", describe(state.full_location()));
            let index = self.before.len() + result.rooms.len();
            let location = state.full_location();
            result
                .rooms
                .push(RoomRecord::new(index, location, "-", &state, keys, "milestone", self.clips_allowed));
            return Ok(ChainStatus::Done(result.clone()));
        }
        Ok(self.advance())
    }

    /// Ends the run with `result = 'error'` (e.g. the acting specialist has no promoted model).
    pub fn fail(&mut self, reason: String) -> RunResult {
        match self.error(reason) {
            ChainStatus::Done(r) => r,
            ChainStatus::Act { .. } => unreachable!(),
        }
    }

    fn error(&mut self, reason: String) -> ChainStatus {
        let result = self.result.as_mut().expect("run started");
        result.result = "error".into();
        result.reason = reason;
        if let Some(last) = result.rooms.last_mut()
            && last.outcome == "in-progress"
        {
            last.outcome = "error".into();
        }
        ChainStatus::Done(result.clone())
    }

    /// Live ending health and the room's dropped-heart counts (`_finish_record`).
    fn finish_record(&mut self, state: &GameView) {
        self.hearts.finish(Some(&HeartView::of(state)));
        let h = self.hearts.summary();
        let supply = self.supply.finish(state.game_over());
        self.aimless.close();
        let aimless = self.aimless.summary();
        let record = self
            .result
            .as_mut()
            .unwrap()
            .rooms
            .last_mut()
            .expect("room record");
        record.health_out = if state.game_over() {
            0.0
        } else {
            state.health()
        };
        record.keys_out = self.cheats.natural(CheatItem::Keys, state);
        record.bombs_out = self.cheats.natural(CheatItem::Bombs, state);
        record.hearts_dropped = h.dropped;
        record.hearts_taken = h.taken;
        record.hearts_left = h.left;
        record.hearts_healed = h.healed;
        record.hearts_wasted = h.wasted;
        record.hearts_expired = h.expired;
        if let Some((stats, drops)) = supply {
            record.supply = stats;
            record.drops = drops;
        }
        record.aimless = aimless;
    }

    /// The session's disabled kinds for the acting specialist's `items` as the route plays them in Link's room
    /// (`ItemsConfig::for_room`: the bomb reserve, or a room's budget, at the step he plays or played last, what is
    /// offered on demand, `zelda::cheats`), and that reserve for the observation; the bomb targets BOMB is kept to
    /// (`ItemsConfig::bomb_targets`: a `required` family, any family while a cheated bomb is offered or outstanding);
    /// its `clips:` switch with the run-time one, and the wraps the objective vetoes; every step (the 10th kill, the
    /// bomb count and the cheat ledger's grant change within a room).
    fn update_disabled_kinds(&mut self) {
        let state = self.session.state().clone();
        let map = self.session.game_map().clone();
        let rupees = self.objectives.as_ref().map_or(0, GameCompletion::rupee_reserve);
        let wall_next = self.objective.as_ref().is_some_and(|o| self.wall_is_next(o, &state));
        let config = &self.current.as_ref().expect("acting specialist").config;
        let (items, reserve) = config.items.for_room(&map, self.objectives.as_ref(), &self.cheats, &state, wall_next);
        // 2.0.4.0's clock rule: every lying clock fenced while taking one could strand the fight.
        let fence = self.objective.as_ref().is_some_and(|o| objective::walk_fence(&state, o));
        let fenced = objective::fenced_clocks(&state, fence);
        let mut rules = items.mask_rules(&map, &state, reserve, rupees, &fenced);
        let mut kinds: Vec<ActionKind> = rules.iter().map(|&(kind, _)| kind).collect();
        // Round 29: a route step may put the sword away (`sword: false`, 9:0x06's old man); 2.0.2.0 the arrows
        // (`arrows: false`, 8:0x4c).
        if self.objectives.as_ref().is_some_and(|gc| !gc.step_sword(&state)) {
            kinds.extend([ActionKind::Sword, ActionKind::Beams]);
            rules.extend([(ActionKind::Sword, "sword-off"), (ActionKind::Beams, "sword-off")]);
        }
        if self.objectives.as_ref().is_some_and(|gc| !gc.step_arrows(&state)) {
            kinds.push(ActionKind::Arrow);
            rules.push((ActionKind::Arrow, "arrows-off"));
        }
        self.session.set_disabled_kinds(&kinds);
        self.session.set_on_demand(items.on_demand);
        let granted = self.cheats.granted(CheatItem::Bombs);
        let targets = items.bomb_targets(&map, &state, self.objective.as_ref(), reserve, granted);
        // Round 40 (Darknut40's switched-off proposal, `items.bomb_catch`): a weapon bomb only where it catches enough.
        let catch = items.bomb_catch_in(&map, &state, targets.is_some());
        self.session.set_bomb_targets(targets.as_deref());
        self.session.set_bomb_catch(catch);
        // The facings the route plays the recorder with (round 26: the whirlwind's count, the pond, a Digdogger fought).
        let facings = self.objectives.as_ref().map(|gc| gc.recorder_facings(self.session.state()));
        self.session.set_recorder_facings(facings);
        // Round 36: the dock warp of the route's step, played by the engine; round 40: the whirlwind macros and the
        // unaided docks of the route's `macros:` (`zelda::Session::set_warp`).
        let warp = self.objectives.as_ref().and_then(|gc| gc.warp(self.session.state()));
        self.session.set_warp(warp);
        // GanonScout (Dec 8): the opening walk-stab of the route's `macros:`, and the acting specialist's
        // `obs.ganon_masked` for the executor's `enemy-near`.
        self.session.set_ganon_opening(self.objectives.as_ref().is_some_and(|gc| gc.ganon_opening()));
        self.session.set_ganon_masked(self.current.as_ref().is_some_and(|c| c.config.obs.ganon_masked));
        // Round 27: ARROW's facings by the route (N under a Gohma) and the doorways MOVE keeps out of.
        let arrows = self.objectives.as_ref().and_then(|gc| gc.arrow_facings(self.session.state()));
        self.session.set_arrow_facings(arrows);
        // Round 28: CANDLE's facings by the route (on the overworld only at the tree a step burns).
        let candle = self.objectives.as_ref().and_then(|gc| gc.candle_facings(self.session.state()));
        self.session.set_candle_facings(candle);
        let doorways = self.objective.as_ref().map_or(0, |objective| {
            zelda::objectives::doorways_kept_out(self.session.game_map(), self.session.state(), objective)
        });
        self.session.set_vetoed_doorways(doorways);
        self.session.set_walk_fence(fence);
        crate::config::route_mask_rules(
            &mut rules,
            targets.is_some(),
            items.bomb_cap_spent(&state, reserve, granted),
            arrows.is_some(),
            candle.is_some(),
            doorways,
            items.on_demand,
        );
        if catch > 0 {
            rules.push((ActionKind::Bomb, "bomb-catch"));
        }
        self.mask_rules = rules;
        self.session.set_clips(config.clips.enabled);
        self.session.set_split_swings(config.items.split_swing);
        self.session.set_wand_forms(config.items.wand);
        // The switch in force: a switch off waits while Link stands stranded without the skips (round 24).
        let allowed = self.objectives.as_ref().map_or(self.clips_allowed, GameCompletion::clips_allowed);
        self.session.set_clips_allowed(allowed);
        let vetoed = match &self.objective {
            Some(objective) if self.session.clips_effective() => {
                zelda::objectives::wraps_into_wrong_exits(self.session.game_map(), self.session.state(), objective)
            }
            _ => Vec::new(),
        };
        self.session.set_vetoed_wraps(&vetoed);
        self.builder.bomb_reserve = reserve;
        self.builder.rupee_reserve = rupees;
    }

    /// The config of the family `location` is tagged with in the route's game.yaml rooms (None for an untagged room or
    /// a family that doesn't load: the acting specialist's errors are reported where it is chosen).
    fn room_config(&self, location: MapLocation) -> Option<Arc<SpecialistConfig>> {
        self.session
            .game_map()
            .get(location)
            .and_then(|room| room.specialist.clone())
            .and_then(|name| self.config_for(&name).ok())
    }

    /// The `clips:` of `location`'s family ([`ChainEnv::room_config`]; off without one).
    fn clips_in(&self, location: MapLocation) -> ClipsConfig {
        self.room_config(location).map_or_else(ClipsConfig::default, |config| config.clips)
    }

    /// The `reward.keep_fairy` switch of `location`'s family ([`ChainEnv::room_config`]; false without one).
    fn keep_fairy_in(&self, location: MapLocation) -> bool {
        self.room_config(location).is_some_and(|config| config.reward.keep_fairy)
    }

    /// The `reward.push_trip` switch of `location`'s family ([`ChainEnv::room_config`]; false without one).
    fn push_trip_in(&self, location: MapLocation) -> bool {
        self.room_config(location).is_some_and(|config| config.reward.push_trip)
    }

    /// The aimless score's view of `state` (`zelda::aimless`): the acting family's shaping says which dropped items
    /// pull Link.
    fn aimless_state(&self, state: &GameView, objective: &Objective) -> AimlessState {
        let reward = &self.current.as_ref().expect("acting specialist").config.reward;
        AimlessState::of(state, objective, objective::pulled(reward, objective, state))
    }

    /// The config family `name` plays with: the caller's ([`ChainEnv::configs`]), else the one a chain of this route
    /// plays the family with in any slot ([`GameData::chain_specialist`]: its own task, with the route task's
    /// observation switches).
    fn config_for(&self, name: &str) -> Result<Arc<SpecialistConfig>, String> {
        if let Some(c) = self.configs.get(name) {
            return Ok(c.clone());
        }
        let config = self.data.chain_specialist(name, &self.route.name, false).map_err(|e| e.0)?;
        // The run's observations were laid out for the caller's configs ([`ChainEnv::offers_wand`]).
        if config.items.wand && !self.offers_wand() {
            return Err(format!("{name} offers the magic wand (items: {{wand}}) and the run was given no config that does: \
                                its observations lack the wand's keys"));
        }
        Ok(config)
    }

    /// Some family of the run plays with the wand (`items: {wand}`): every observation of the run then has its two keys
    /// (`crate::wand_obs`), whichever family acts. The caller's configs decide; a family's own that would, without one,
    /// is refused ([`ChainEnv::config_for`]).
    pub fn offers_wand(&self) -> bool {
        self.configs.values().any(|c| c.items.wand)
    }

    /// The config policy `key` (family `name`'s slot) plays with: the caller's for the key, else
    /// [`ChainEnv::config_for`] the family.
    fn config_for_policy(&self, key: &str, name: &str) -> Result<Arc<SpecialistConfig>, String> {
        match self.configs.get(key) {
            Some(c) => Ok(c.clone()),
            None => self.config_for(name),
        }
    }

    /// The top of `Runner._run`'s loop: room bookkeeping, the observation and the budgets.
    fn advance(&mut self) -> ChainStatus {
        self.room_entry()
            .unwrap_or_else(|reason| self.error(reason))
    }

    fn room_entry(&mut self) -> Result<ChainStatus, String> {
        let state = self.session.state().clone();
        let location = state.full_location();
        let map = self.session.game_map().clone();
        let objective = self.objective.clone().expect("objective");
        let record_location = self
            .result
            .as_ref()
            .unwrap()
            .rooms
            .last()
            .map(RoomRecord::location);
        let mut new_room = false;
        let obs;
        if record_location != Some(location) {
            new_room = true;
            let mut correct = None;
            let mut exit_correct = false;
            if record_location.is_some() {
                let (ok, retreat) = match (&self.change, &self.prev_objective) {
                    (Some(change), Some(prev)) => {
                        // A triforce the route takes before its last (D2's, D1's) warps Link out of the dungeon:
                        // the treasure objective has no next room, but taking it is the room's correct exit.
                        let ok = exit_taken_is_correct(&map, change, prev, location)
                            || (change.gained_triforce() && prev.kind == ObjectiveKind::Treasure);
                        (ok, !ok && prev.retreats.contains(&location))
                    }
                    _ => (false, false),
                };
                correct = Some(ok || retreat);
                exit_correct = ok;
                let clocked = self.change.as_ref().is_some_and(|c| c.previous.holds_clock());
                let result = self.result.as_mut().unwrap();
                let count = if clocked { &mut result.clock_retreats } else { &mut result.retreats };
                let limit = retreat && *count >= self.max_retreats;
                *count += u32::from(retreat);
                let count = *count;
                let record = result.rooms.last_mut().unwrap();
                record.outcome = if ok {
                    "exit-correct"
                } else if limit {
                    "retreat-limit"
                } else if retreat {
                    "retreat"
                } else {
                    "exit-wrong"
                }
                .into();
                self.finish_record(&state);
                if limit {
                    let result = self.result.as_mut().unwrap();
                    let from = result.rooms.last().unwrap().specialist.clone();
                    result.result = "failure".into();
                    result.reason = format!(
                        "retreat-limit: {from} retreated {} times (at most {} per run)",
                        count, self.max_retreats
                    );
                    return Ok(ChainStatus::Done(result.clone()));
                }
            }
            // Round 36: the whirlwind out of a dock room (a dock warp: a wrong play count, a late second play, the
            // clip spoiled into the ordinary warp) set Link down on a known wrong screen far off the route.
            let dock_from = self
                .change
                .as_ref()
                .map(|c| c.previous.full_location())
                .filter(|&from| zelda::game_map::is_dock_room(from))
                .filter(|&from| zelda::objectives::route_entry(from, location) == Some(zelda::game_map::RECORDER));
            let keys = self.carried(&state);
            let on_step = self.objectives.as_ref().and_then(GameCompletion::step);
            let result = self.result.as_mut().unwrap();
            // The stop room, or the stop step's room entered by the route's own exit from the room before it
            // (a wrong exit can land there too, with the step's progress: that is not reaching the step).
            let stop_step = self.route.terminal_step.filter(|&k| exit_correct && on_step == Some(k));
            let (visits, here) = (self.before.len() + result.rooms.len(), result.rooms.len());
            let earlier = |i: usize| match i.checked_sub(self.before.len()) {
                Some(i) => (result.rooms[i].location(), result.rooms[i].outcome.as_str()),
                None => (self.before[i].location, self.before[i].outcome.as_str()),
            };
            // A run just taken up made this entry, and was judged for it, before it was kept.
            let bounces = if here == 0 { 0 } else { returns_in_a_row(visits, earlier, location) };
            // A kept run goes on, so what would end the unbroken run at this entry ends it here, a stop step too.
            let goes_on = self.keep.is_none() || bounces < self.max_bounces;
            let family = || map.get(location).and_then(|room| room.specialist.clone());
            if let Some(step) = on_step.filter(|&step| exit_correct && goes_on && self.kept_step.is_none_or(|k| k < step))
                && self.keep.is_some()
            {
                self.keep_run(step)?;
                self.kept_step = Some(step);
                if stop_step.is_some()
                    && let Some(family) = family().filter(|family| self.harvest_every_room || self.is_handoff(family))
                {
                    self.harvest_entry(&family, visits)?;
                }
            }
            let result = self.result.as_mut().unwrap();
            if Some(location) == self.route.terminal || (stop_step.is_some() && goes_on) {
                result.result = "success".into();
                result.reason = match stop_step {
                    Some(k) => format!("reached route step {k} {}", describe(location)),
                    None => format!("entered {}", describe(location)),
                };
                result
                    .rooms
                    .push(RoomRecord::new(visits, location, "-", &state, keys, "milestone", self.clips_allowed));
                return Ok(ChainStatus::Done(result.clone()));
            }
            let room = map.get(location);
            if correct == Some(false)
                && let Some(from) = dock_from
            {
                let record = result.rooms.last_mut().unwrap();
                record.outcome = "stuck".into();
                result.result = "failure".into();
                result.reason = format!(
                    "dock-warp-missed: the whirlwind out of {} set Link down in {}, not on the route",
                    describe(from),
                    describe(location)
                );
                return Ok(ChainStatus::Done(result.clone()));
            }
            if correct == Some(false) && room.and_then(|r| r.specialist.as_ref()).is_none() {
                let from = result.rooms.last().unwrap().specialist.clone();
                result.result = "failure".into();
                result.reason =
                    format!("{from} left the route into untagged {}", describe(location));
                return Ok(ChainStatus::Done(result.clone()));
            }
            if correct == Some(false) {
                result.wrong_exits += 1;
                if result.wrong_exits >= self.max_wrong_exits {
                    let record = result.rooms.last_mut().unwrap();
                    record.outcome = "stuck".into();
                    let from = record.specialist.clone();
                    result.result = "failure".into();
                    result.reason = format!(
                        "wrong-exit-limit: {from} left into {}, the run's {}th wrong exit (at most {} per run)",
                        describe(location),
                        result.wrong_exits,
                        self.max_wrong_exits
                    );
                    return Ok(ChainStatus::Done(result.clone()));
                }
            }
            if bounces >= self.max_bounces {
                let record = result.rooms.last_mut().unwrap();
                record.outcome = "stuck".into();
                let from = record.specialist.clone();
                result.result = "failure".into();
                result.reason = format!(
                    "bounce-limit: {from} left into {}, the {bounces}th return in a row into the room before the last \
                     (at most {} in a row)",
                    describe(location),
                    self.max_bounces - 1
                );
                return Ok(ChainStatus::Done(result.clone()));
            }
            let Some(room) = room else {
                return Err(format!("Room {} is not in game.yaml", describe(location)));
            };
            let Some(name) = room.specialist.clone() else {
                return Err(format!(
                    "Room {} has no specialist: tag in game.yaml",
                    describe(location)
                ));
            };
            let part_step = on_step
                .or_else(|| result.rooms.iter().rev().find_map(|r| r.step))
                .or_else(|| self.before.iter().rev().find_map(|r| r.step));
            let key = self.policy_key(&map, part_step, &name, location);
            let result = self.result.as_mut().unwrap();
            let mut record =
                RoomRecord::new(visits, location, &name, &state, keys, "in-progress", self.clips_allowed);
            record.step = on_step;
            record.policy = (key != name).then(|| key.clone());
            record.clips_flips.extend(self.entry_flip.take().map(|on| (0, on)));
            let expected = on_step.map_or_else(Default::default, |i| step_goals(&map, &self.route.name, i));
            self.goals.reset(&state, expected, &objective);
            record.goals = self.goals.record;
            result.rooms.push(record);
            self.hearts.reset(&HeartView::of(&state));
            self.supply.reset(&state);
            self.no_damage = 0;
            self.linger.reset(&LingerState::of(&state, &objective), || {
                linger_wavefront(&state, &objective, None)
            });
            let summary = self.linger.summary();
            self.result
                .as_mut()
                .unwrap()
                .rooms
                .last_mut()
                .unwrap()
                .linger = Some(summary);
            let config = self.config_for_policy(&key, &name)?;
            let switch = self.current.as_ref().is_none_or(|c| *c.name != *key);
            // A one_room specialist trains on episodes that start at the room (a reset observation): give it the
            // same on every room entry, also from a room of its own family (F040).
            let fresh = switch || config.one_room;
            // A handoff is a change of family (a route's own run handing its family's room to the default run is
            // none); it is always a switch.
            let handoff = self.is_handoff(&name);
            if exit_correct && (handoff || self.harvest_every_room) {
                self.harvest_entry(&name, visits)?;
            }
            let taken_up = self.taken_up.take().filter(|(policy, _)| *policy == key && !config.one_room);
            if switch {
                self.builder = ObservationBuilder::new(config.obs.objective, config.obs.target)
                    .with_hidden_positions(config.obs.hidden_positions)
                    .with_threat(config.obs.threat)
                    .with_chase(config.obs.chase)
                    .with_ganon_masked(config.obs.ganon_masked)
                    .with_wand(self.offers_wand());
                self.track = match self.rewards {
                    true => Some(RewardTrack::new(config.clone(), &state, &objective).map_err(|e| e.0)?),
                    false => None,
                };
                self.session.set_weapon_hits_only(self.rewards && config.reward.weapon_hits_only);
                self.current = Some(Acting {
                    name: Arc::from(key.as_str()),
                    config,
                });
            } else if let Some(track) = &mut self.track
                && track.pays_by_damage() != config.pays_by_damage(&state)
            {
                *track = RewardTrack::new(config, &state, &objective).map_err(|e| e.0)?;
            }
            self.session.set_count_by_damage(self.track.as_ref().is_some_and(RewardTrack::pays_by_damage));
            self.update_disabled_kinds();
            let at = self.aimless_state(&state, &objective);
            self.aimless.reset(&at, || linger_wavefront(&state, &objective, None));
            self.aimless_at = Some(at);
            if fresh {
                let seen = self.seen_objective(&objective);
                let wavefront = self.target_wavefront(&seen);
                let (state, wavefront, mask) = (&*state, wavefront.as_deref(), self.session.mask());
                obs = match taken_up {
                    // The policy played the room before too, so its observation goes on (as `build_obs` below).
                    Some((_, LastAction { action: [k, d, u], frames, interrupt })) => {
                        let action = Action::from_indices(k, d, u).map_err(|e| e.0)?;
                        let interrupt = interrupt.and_then(|i| Interrupt::ALL.get(i).copied());
                        self.builder.resume(state, &seen, wavefront, mask, &action, frames, interrupt)
                    }
                    None => self.builder.reset(state, &seen, wavefront, mask),
                };
            } else {
                obs = self.build_obs(&objective);
            }
        } else {
            if let Some(done) = self.maze_loop_entry(location) {
                return Ok(done);
            }
            self.update_disabled_kinds();
            obs = self.build_obs(&objective);
        }
        // The observation's memory goes with the watch into whatever state is saved from here (E1).
        self.session.set_last_seen(self.builder.last_seen());

        let current = self.current.as_ref().expect("acting specialist");
        let (name, config) = (current.name.clone(), current.config.clone());
        let result = self.result.as_ref().unwrap();
        let steps = result.rooms.last().unwrap().steps;
        let stuck = if let Some(n) = config.no_progress_steps {
            let tail = self.linger.tail_steps();
            (tail as i64 >= n).then(|| {
                format!(
                    "{name} no-room-progress: {tail} quiet actions (limit {n}) in {}",
                    describe(location)
                )
            })
        } else {
            let room_steps = (config.max_steps as u64).max(self.min_room_steps);
            (steps >= room_steps).then(|| format!("{name} exceeded {room_steps} steps"))
        };
        let stuck = stuck.or_else(|| {
            let limit = 2 * self.stall_steps?;
            (self.no_damage >= limit).then(|| {
                format!(
                    "{name} stalled: {} actions without damage either way (limit {limit}) in {}",
                    self.no_damage,
                    describe(location)
                )
            })
        });
        let stuck = stuck.or_else(|| {
            (result.steps >= self.max_steps)
                .then(|| format!("run exceeded {} steps", self.max_steps))
        });
        let stuck = stuck.or_else(|| {
            self.max_room_steps
                .filter(|&limit| steps >= limit)
                .map(|limit| format!("room-limit: {name} took {steps} actions in {} (limit {limit})", describe(location)))
        });
        if let Some(reason) = stuck {
            self.result
                .as_mut()
                .unwrap()
                .rooms
                .last_mut()
                .unwrap()
                .outcome = "stuck".into();
            self.finish_record(&state);
            let result = self.result.as_mut().unwrap();
            result.result = "failure".into();
            result.reason = reason;
            return Ok(ChainStatus::Done(result.clone()));
        }
        Ok(ChainStatus::Act {
            specialist: name,
            obs: Box::new(obs),
            new_room,
        })
    }

    /// A maze loop the last step made (round 24): the visit goes on (one record per visit, as for the game the room
    /// is entered again), counting it as correct (`MazeLoop::correct`: progress, a room change for the stall counter
    /// and linger) or wrong (one of the run's wrong exits, as a wrong exit into another room is: the run ends `stuck`
    /// at the limit). Some(done) when it ended the run.
    fn maze_loop_entry(&mut self, location: MapLocation) -> Option<ChainStatus> {
        let looped = self.change.as_ref()?.maze_loop()?;
        let correct = looped.correct(&self.prev_objective.as_ref()?.next_rooms);
        self.no_damage = 0;
        let result = self.result.as_mut().unwrap();
        let record = result.rooms.last_mut().unwrap();
        if correct {
            record.maze_loops += 1;
            return None;
        }
        record.maze_wrong_loops += 1;
        result.wrong_exits += 1;
        if result.wrong_exits < self.max_wrong_exits {
            return None;
        }
        record.outcome = "stuck".into();
        let from = record.specialist.clone();
        result.result = "failure".into();
        result.reason = format!(
            "wrong-exit-limit: {from} looped back into {} by its {} edge, the run's {}th wrong exit (at most {} per run)",
            describe(location),
            looped.direction.name(),
            result.wrong_exits,
            self.max_wrong_exits
        );
        let state = self.session.state().clone();
        self.finish_record(&state);
        Some(ChainStatus::Done(self.result.clone().unwrap()))
    }

    fn build_obs(&mut self, objective: &Objective) -> Observation {
        let seen = self.seen_objective(objective);
        let wavefront = self.target_wavefront(&seen);
        match &self.change {
            Some(change) => {
                self.builder.build(change, self.session.state(), &seen, wavefront.as_deref(), self.session.mask())
            }
            // Same specialist, no step yet: only reachable at reset, where the switch branch runs instead.
            None => {
                let state = self.session.state().clone();
                self.builder.reset(&state, &seen, wavefront.as_deref(), self.session.mask())
            }
        }
    }

    /// The objective the acting specialist's observation is given (`objective::observed_objective`: Ganon's targets
    /// where the watch has him while he is hidden, under its `obs.ganon_masked`).
    fn seen_objective<'a>(&self, objective: &'a Objective) -> Cow<'a, Objective> {
        let masked = self.current.as_ref().is_some_and(|c| c.config.obs.ganon_masked);
        objective::observed_objective(objective, self.session.state(), masked)
    }

    /// The wavefront the acting specialist's `target` observation reads (as its env attaches it, dropped items
    /// per its `reward`); None unless its `obs.target` is on.
    fn target_wavefront(&self, objective: &Objective) -> Option<Arc<Wavefront>> {
        let config = &self.current.as_ref()?.config;
        if !config.obs.target {
            return None;
        }
        objective::target_wavefront(objective, self.session.state(), &config.reward)
    }
}

/// [`ChainEnv::policy_key`]'s choice: the room's slot (`zelda::game_map::room_policy`) when `route_parts` holds it,
/// whatever the step; else the step's key (`zelda::GameMap::step_policy`) when `route_parts` holds it; else `family`.
fn pick_policy(
    route_parts: &HashSet<String>,
    map: &zelda::GameMap,
    route: &str,
    step: Option<usize>,
    family: &str,
    location: MapLocation,
) -> String {
    if let Some(room) = zelda::game_map::room_policy(family, route, location)
        && route_parts.contains(&room)
    {
        return room;
    }
    match step.map(|k| map.step_policy(route, k, family)) {
        Some(key) if route_parts.contains(&key) => key,
        _ => family.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2.0.3.0: a room slot plays its room over the route part on its step and off the route (a wrong exit into it),
    /// and leaves the family's other rooms to the part; without the part, to the family.
    #[test]
    fn a_room_slot_plays_its_room_over_the_part() {
        let map = GameMap::builtin();
        let (d7, d1) = (MapLocation::new(7, 0x0d, false), MapLocation::new(1, 0x45, false));
        let parts: HashSet<String> =
            ["wallmaster@d3first", "wallmaster@d3first[7x0d]"].iter().map(|s| s.to_string()).collect();
        let pick = |parts: &HashSet<String>, step, at| pick_policy(parts, &map, "d3first", step, "wallmaster", at);
        assert_eq!(pick(&parts, Some(173), d7), "wallmaster@d3first[7x0d]");
        assert_eq!(pick(&parts, None, d7), "wallmaster@d3first[7x0d]", "off the route too");
        assert_eq!(pick(&parts, Some(76), d1), "wallmaster@d3first");
        let room_only: HashSet<String> = ["wallmaster@d3first[7x0d]".to_string()].into();
        assert_eq!(pick(&room_only, Some(173), d7), "wallmaster@d3first[7x0d]");
        assert_eq!(pick(&room_only, Some(76), d1), "wallmaster");
        let part_only: HashSet<String> = ["wallmaster@d3first".to_string()].into();
        assert_eq!(pick(&part_only, Some(173), d7), "wallmaster@d3first", "no room slot: the part, as before");
        assert_eq!(pick(&parts, Some(173), MapLocation::new(7, 0x0d, true)), "wallmaster@d3first", "a cave: none");
    }

    #[test]
    fn routes_load() {
        let map = GameMap::builtin();
        let states = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../triforce/states");
        let r = Route::load(&map, &states, "d2first", None, None).unwrap();
        // d2first ends on the game's end (Zelda's room, game mode $13; rounds 28-29 merged, 1.9.0.0), not a triforce.
        assert_eq!((r.terminal, r.final_triforce, r.final_end), (None, None, true));
        assert_eq!(r.start_state, "start");
        let stop = MapLocation::new(2, 0x0e, false);
        let r = Route::load(&map, &states, "d2first", Some(stop), Some("2_7ds_0")).unwrap();
        assert_eq!((r.terminal, r.final_triforce), (Some(stop), None));
        assert_eq!(r.start_state, "2_7ds_0");
        assert!(Route::load(&map, &states, "nowhere", None, None).is_err());
        // F190: a missing start state and a stop room off the route (or before the start step) fail up front.
        let e = Route::load(&map, &states, "d2first", None, Some("nope_0")).unwrap_err();
        assert!(e.contains("Unknown start state 'nope_0'"), "{e}");
        let off = MapLocation::new(9, 0x99, false);
        let e = Route::load(&map, &states, "d2first", Some(off), None).unwrap_err();
        assert!(e.contains("is not a room of route 'd2first'"), "{e}");
        let before = MapLocation::new(0, 0x77, true);
        assert!(Route::load(&map, &states, "d2first", Some(before), Some("2_7ds_0")).is_err());
        assert!(Route::load(&map, &states, "d2first", Some(before), None).is_ok());
        assert_eq!(
            describe(MapLocation::new(0, 0x77, true)),
            "(level 0, room 0x77, cave)"
        );
    }

    /// `Route::with_arrivals` (2.0.3.0): arrival states at the start state's own door, each run's by its seed alone;
    /// a state of another door or route, an empty set, or a route without a start state is refused.
    #[test]
    fn arrivals_are_the_start_doors_own_and_picked_by_seed() {
        use crate::start_states::arrival_index;
        let map = GameMap::builtin();
        let states = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../triforce/states");
        let load = |from| Route::load(&map, &states, "d3first", None, from).unwrap();
        let door: Vec<String> =
            (0..7).map(|n| format!("/harvest/goriya/d3first_7_79s_h{}_{n}.state", 1000 + n)).collect();
        let r = load(Some("7_79s_0")).with_arrivals(&map, door.clone()).unwrap();
        assert_eq!((r.start_state.as_str(), r.arrivals.len()), ("d3first_7_79s_0", 7));
        let picked: Vec<&str> = (0..200).map(|seed| r.run_state(Some(seed))).collect();
        assert!(door.iter().all(|state| picked.contains(&state.as_str())), "every arrival is some seed's");
        assert_eq!(r.run_state(Some(41)), door[arrival_index(41, 7)]);
        assert_eq!(load(Some("7_79s_0")).run_state(Some(41)), "d3first_7_79s_0", "no arrivals: the start state");
        for (from, bad, why) in [
            (Some("7_79s_0"), vec!["/h/d3first_7_69s_h1_2.state".to_owned()], "is not an arrival at 7_79s"),
            (Some("7_79s_0"), vec!["/h/7_79s_h1_2.state".to_owned()], "is not an arrival at 7_79s"),
            (Some("7_79s_0"), vec!["/h/d3first_7_79s_v2_h1_2.state".to_owned()], "is not an arrival at 7_79s"),
            (Some("7_79s_0"), Vec::new(), "no arrival state"),
            (None, door.clone(), "name the door's saved state"),
        ] {
            let e = load(from).with_arrivals(&map, bad).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
    }

    /// CaveReentry (Dec 17): a crossing through a retreat exit and the way back are one round trip (`MAX_RETREATS`
    /// caps those): a missed whirlwind's 0x3f -> 0x2f -> 0x3f counts no return; a wrong exit out and back counts both.
    #[test]
    fn a_retreat_and_the_way_back_count_no_return() {
        let (dock, take_any) = (MapLocation::new(0, 0x3f, false), MapLocation::new(0, 0x2f, false));
        let returns = |outcomes: &[&str]| {
            let at = |i: usize| if i % 2 == 0 { dock } else { take_any };
            returns_in_a_row(outcomes.len(), |i| (at(i), outcomes[i]), dock)
        };
        assert_eq!(returns(&["retreat", "exit-correct", "retreat", "exit-correct", "retreat", "exit-correct"]), 0);
        assert_eq!(returns(&["exit-wrong", "exit-correct", "exit-wrong", "exit-correct"]), 3);
        let mixed = returns(&["exit-wrong", "exit-correct", "retreat", "exit-correct"]);
        assert_eq!(mixed, 1, "the wrong exit's way back; the retreat's round trip none");
    }
}

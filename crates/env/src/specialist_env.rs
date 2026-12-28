//! One specialist's task as an environment.
//!
//! An episode starts from a start state (verified by RAM to be in the specialist's rooms), applies the config's
//! RAM randomization, and runs timed options through the session.  With a curriculum, a share of episodes start
//! partway along an explored trajectory.  Rewards come from the critic plus a terminal reward; endings from the
//! end conditions, classified deny-by-default.
//!
//! Info contract: every step carries `frames`, `interrupt`, `action`, `rewards` (this step's terms), `room`,
//! `health`, `max_health`, `steps`, `total_frames`, `specialist`, `route`; the terminal step adds
//! [`TerminalInfo`] (`ending`, `outcome`, `start_state`, `start_health`, `hearts`, `linger`, `linger_room`,
//! `blocks`, `bombs` (`used`: bombs placed), `cheated` (`bombs`, `keys`, `rupees`: cheated items used,
//! `zelda::cheats`), `returned` (the same items granted and taken back unused, `CheatLedger::returned`), `boss`
//! (`stuns`, `eats`: Dodongo stunned by a bomb's smoke or swallowing a bomb,
//! [`BossTransitions`]), `clips` (`done`, `aborted`, `done_<dir>`: grid-point skips, `zelda::clips`), `target` and
//! `entry` (the route step's exit and entry, `-` off the route), `bootstrap_truncation`, `curriculum`, plus
//! `episode_steps`, `episode_frames`, `hits` (the episode's steps that lost health, as a room visit's `hits`),
//! `aimless` (the episode's calm stretches, `zelda::aimless`: `aimless_frames` and its companions summed over the
//! rooms it played), `reward_total` and per-term episode totals `episode_rewards`).

use crate::config::{GameData, SpecialistConfig, fnmatch};
use crate::critic::{BossTransitions, Critique, GameplayCritic};
use crate::curriculum::{CurriculumInfo, CurriculumTag, SharedCurriculum};
use crate::end_conditions::{
    DEATH, ENTER_ROOM_PREFIX, EXIT_CORRECT, EXIT_WRONG, EndConditions, MAX_STEPS, NO_DAMAGE, NO_PROGRESS,
    NO_ROOM_PROGRESS, RETREAT,
};
use crate::error::EnvError;
use crate::heart_value::HeartContext;
use crate::objective::{Attached, attach, needs_wavefront, observed, pulled, wall_is_next};
use crate::observation::{Observation, ObservationBuilder};
use crate::rewards::{Outcome, SUCCESS, Scored, score_step};
use std::sync::atomic::{AtomicU64, Ordering};
use crate::start_states::{
    StartStatePool, StartWeights, StateStore, apply_low_hearts, apply_room_values, ram_randomization_values,
    state_entry, state_label, state_visit, verify_start_room,
};
use indexmap::IndexMap;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::Arc;
use zelda::bomb_check::{BombAudit, BombTry};
use zelda::bombs::BombStats;
use zelda::clips::ClipStats;
use zelda::cheats::{CheatItem, CheatLedger, Grants, ItemCounts};
use zelda::executor::Interrupt;
use zelda::game::GameView;
use zelda::hearts::{HeartSummary, HeartTracker, HeartView};
use zelda::decisions::{DecisionNote, DecisionStats};
use zelda::aimless::{AimlessDecision, AimlessState, AimlessStep, AimlessSummary, AimlessTracker};
use zelda::linger::{LingerState, LingerStep, LingerSummary, LingerTracker, linger_wavefront};
use zelda::objectives::{GameCompletion, start_clips, start_route};
use zelda::visits::{
    EXIT_DEATH, EXIT_OTHER, EXIT_SUCCESS, EXIT_TIMEOUT, RoomVisit, VisitEnd, VisitStep, VisitTracker,
    VisitView,
};
use zelda::{Action, LoadOptions, Nes, Session, SessionCheckpoint, SessionSnapshot, Var};

/// The terminal part of an info.
#[derive(Clone, Debug, PartialEq)]
pub struct TerminalInfo {
    pub ending: String,
    pub outcome: &'static str,
    /// Label of the episode's start state.
    pub start_state: String,
    /// The start state is one of the pool's harvested states (round 42: training logs each room's seed and
    /// harvested starts apart, `triforce.metrics`).
    pub harvested: bool,
    /// Round 45: the start room's spawn cycle `$524` is the route's planned one (`Some(true)`), another reachable or
    /// written one (`Some(false)`); None where no door rule judged it (a curriculum start, a cave, a door the rule
    /// lacks). Training logs each room's seed starts by layout (`triforce.metrics`).
    pub route_layout: Option<bool>,
    pub start_health: f64,
    pub hearts: HeartSummary,
    pub linger: LingerSummary,
    pub linger_room: (u8, u8, bool),
    pub blocks: u32,
    /// Bombs placed (the cheat ledger's count), and cheated items used (`zelda::cheats`).
    pub bombs_used: u32,
    /// What the bombs did, the 10th kills and the bomb pickups ([`BombStats`]).
    pub bomb_stats: BombStats,
    /// The spoil aid's count (`+spoil`, a teacher aid: `docs/spoil-aid.md`); all zero without it.
    pub spoil_aid: SpoilAidStats,
    pub cheated: ItemCounts,
    /// Units granted and taken back unused (`zelda::cheats::CheatLedger::returned`).
    pub returned: ItemCounts,
    /// Dodongo stuns and swallowed bombs ([`BossTransitions`]).
    pub boss: BossTransitions,
    /// Grid-point skips completed and aborted (`zelda::clips`).
    pub clip_stats: ClipStats,
    /// The route step's exit and entry (routes.yaml strings, e.g. `E`, `cave`; `-` off the route): an evaluation
    /// groups by (start state, target) so one room trained toward two exits reads apart.
    pub target: String,
    pub entry: String,
    /// The ending was `no-room-progress` or `no-damage` (bootstrap the value of the final observation).
    pub bootstrap_truncation: bool,
    pub curriculum: Option<CurriculumInfo>,
    pub episode_steps: u64,
    pub episode_frames: u64,
    /// The episode's steps that lost health (`zelda::visits::RoomVisit::hits`' definition; round 40: training logs
    /// them by start room, `triforce.metrics`).
    pub hits: u32,
    /// The episode's calm stretches (`zelda::aimless`), summed over its room visits (round 41: training logs the
    /// aimless frames by start room, `triforce.metrics`; a teacher's health reads them, `triforce.lab.health`).
    pub aimless: AimlessSummary,
    pub reward_total: f64,
    /// Episode totals per reward term, in first-seen order.
    pub episode_rewards: IndexMap<&'static str, f64>,
}

/// One step's (or reset's) info.
#[derive(Clone, Debug, PartialEq)]
pub struct StepInfo {
    /// The frames that count against the action (discounting): the item sub-screen's are left out.
    pub frames: u32,
    /// The step's frames on the item sub-screen (paused; `zelda::Change::menu_frames`).
    pub menu_frames: u32,
    pub interrupt: Option<Interrupt>,
    /// Hearts the step's action lost, net of what it gained (`zelda::Change::health_lost`; not in the info dict).
    pub health_lost: f64,
    /// Monster hits the step saw (`zelda::Observed::hits`: damage dealt, observed, no look-ahead; not in the info
    /// dict).
    pub hits: u32,
    /// A Bubble's touch landed in the step (`zelda::Change::bubble_touched`; not in the info dict).
    pub blocked: bool,
    /// The directions a sword shot fired from the decision's state would meet a monster out of melee range
    /// (`zelda::beams::lined_up` of the step's previous state, as `Direction` bits; 0 on a room's first step, as
    /// `BeamStats` counts it; round 39's beam head labels; not in the info dict).
    pub beam_lined: u8,
    /// The decision was calm, and the frames of progress it made toward the goal (`zelda::aimless`, round 38; not
    /// in the info dict; never on a simulated step).
    pub aimless: AimlessDecision,
    pub action: Option<Action>,
    /// This step's reward terms (`rewards`).
    pub rewards: Vec<(&'static str, f64)>,
    pub room: (u8, u8, bool),
    pub health: f64,
    pub max_health: i32,
    pub steps: u64,
    pub total_frames: u64,
    pub specialist: Arc<str>,
    pub route: String,
    /// Reset only: the start state's name or path.
    pub start_state: Option<String>,
    /// The run-time clips switch this step's observation was built with (round 22).
    pub clips_allowed: bool,
    /// Reset only: the switch the start state fixes (`zelda::objectives::start_clips`: a room the route enters that
    /// way on one way of a stretch only), None when either is possible.
    pub clips_fixed: Option<bool>,
    /// Cheated items used so far this episode (not in the info dict; room events carry it).
    pub cheated: ItemCounts,
    pub terminal: Option<TerminalInfo>,
}

/// How an episode's ending ends its last room visit (`zelda::visits`): exit endings by leaving (the exit is the
/// direction), the rest in place.
pub fn visit_end(ending: &str, outcome: &str) -> VisitEnd {
    match ending {
        DEATH => VisitEnd::Ended(EXIT_DEATH),
        EXIT_CORRECT | EXIT_WRONG | RETREAT => VisitEnd::Left,
        _ if ending.starts_with(ENTER_ROOM_PREFIX) => VisitEnd::Left,
        _ if outcome == SUCCESS => VisitEnd::Ended(EXIT_SUCCESS),
        MAX_STEPS | NO_PROGRESS | NO_ROOM_PROGRESS | NO_DAMAGE => VisitEnd::Ended(EXIT_TIMEOUT),
        _ => VisitEnd::Ended(EXIT_OTHER),
    }
}

pub fn hearts_json(h: &HeartSummary) -> Value {
    json!({"dropped": h.dropped, "taken": h.taken, "healed": h.healed, "wasted": h.wasted, "left": h.left,
           "expired": h.expired})
}

pub fn linger_json(s: &LingerSummary) -> Value {
    json!({"max_steps": s.max_steps, "max_frames": s.max_frames, "tail_steps": s.tail_steps,
           "tail_frames": s.tail_frames, "steps": s.steps, "frames": s.frames,
           "boss_kill_steps": s.boss_kill_steps, "boss_kill_frames": s.boss_kill_frames,
           "heart_container_steps": s.heart_container_steps, "heart_container_frames": s.heart_container_frames})
}

/// A visit's decision statistics (`zelda::decisions`): `n` decisions, `low1`/`low5` (chosen with probability under
/// 1%/5% under the policy), `low1_hit`/`low5_hit`/`low1_death`/`low5_death` (those followed by a hit or death
/// within `zelda::decisions::FOLLOW` decisions), `hit`/`death` (any decision followed by one: the base rate),
/// `surprisal` (sum of -ln p), `act_entropy` (sum of the acting
/// distributions' entropies), `actions` (two hex digits per decision: the joint action index), `health`
/// ([decisions, hits on their own step] by Link's health at the decision in half hearts, index 0 = 0 hearts) and,
/// when the act mode's foresight ran in the visit (`guard:K`, `plan:K:S[:R]`), `foresight`: `outcomes` (decisions
/// kept as safe, replaced by a safe alternative, nothing safe found), `trials` and `trial_frames` (the trials' cost)
/// and `replaced` (per replaced decision: its index in the visit, the refused action's joint index, log-prob under
/// the policy and rank among the policy's actions (0: its first choice), the taken action's joint index and
/// log-prob, and Link's hearts).
pub fn decisions_json(d: &DecisionStats) -> Value {
    let mut v = json!({"n": d.decisions, "low1": d.low[0], "low5": d.low[1], "low1_hit": d.low_hit[0],
           "low5_hit": d.low_hit[1], "low1_death": d.low_death[0], "low5_death": d.low_death[1], "hit": d.hit,
           "death": d.death, "surprisal": d.surprisal,
           "act_entropy": d.act_entropy, "actions": d.actions_hex(), "health": d.by_health});
    let f = &d.foresight;
    if f.decisions() > 0 {
        v["foresight"] = json!({"outcomes": f.outcomes, "trials": f.trials, "trial_frames": f.frames,
                                "replaced": f.replaced.iter().map(|r| json!([r.0, r.1, r.2, r.3, r.4, r.5, r.6]))
                                    .collect::<Vec<_>>()});
    }
    v
}

/// `{bombs, keys, rupees}`: cheated items used (`zelda::cheats`), the items the counts' route names
/// (`ItemCounts::items`: `candles` too on a route whose `cheats:` turns the blue candle's on).
pub fn cheated_json(c: &ItemCounts) -> Value {
    Value::Object(c.items().iter().map(|&item| (item.name().to_owned(), json!(c[item]))).collect())
}

/// `{used, placed, hits, misses, tenth_kills, tenth_tries, armed, picked_up}`: bombs used (the cheat ledger's
/// count) and [`BombStats`].
pub fn bombs_json(used: u32, stats: &BombStats) -> Value {
    let mut o = serde_json::Map::new();
    o.insert("used".into(), json!(used));
    for (name, value) in stats.fields() {
        o.insert(name.into(), json!(value));
    }
    Value::Object(o)
}

/// `{done, aborted, done_n, done_s, done_w, done_e}`: grid-point skips ([`ClipStats`]).
pub fn clips_json(stats: &ClipStats) -> Value {
    Value::Object(stats.fields().into_iter().map(|(name, value)| (name.to_owned(), json!(value))).collect())
}

impl StepInfo {
    /// The Python info dict (terminal keys merged in; `bootstrap_truncation`/`curriculum` only when set).
    pub fn to_json(&self) -> Value {
        let mut m = json!({
            "frames": self.frames,
            "menu_frames": self.menu_frames,
            "interrupt": self.interrupt.map(Interrupt::name),
            "action": self.action.map(|a| a.to_string()),
            "rewards": self.rewards.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
            "room": [self.room.0, self.room.1, self.room.2],
            "health": self.health,
            "max_health": self.max_health,
            "steps": self.steps,
            "total_frames": self.total_frames,
            "specialist": &*self.specialist,
            "route": self.route,
        });
        let o = m.as_object_mut().unwrap();
        o.insert("clips_allowed".into(), json!(self.clips_allowed));
        if let Some(s) = &self.start_state {
            o.insert("start_state".into(), json!(s));
            o.insert("clips_fixed".into(), json!(self.clips_fixed));
        }
        if let Some(t) = &self.terminal {
            o.insert("ending".into(), json!(t.ending));
            o.insert("outcome".into(), json!(t.outcome));
            o.insert("start_state".into(), json!(t.start_state));
            o.insert("harvested".into(), json!(t.harvested));
            o.insert("route_layout".into(), json!(t.route_layout));
            o.insert("start_health".into(), json!(t.start_health));
            o.insert("hearts".into(), hearts_json(&t.hearts));
            o.insert("linger".into(), linger_json(&t.linger));
            o.insert(
                "linger_room".into(),
                json!([t.linger_room.0, t.linger_room.1, t.linger_room.2]),
            );
            o.insert("blocks".into(), json!(t.blocks));
            o.insert("bombs".into(), bombs_json(t.bombs_used, &t.bomb_stats));
            if t.spoil_aid.judged > 0 {
                o.insert("spoil_aid".into(), t.spoil_aid.json());
            }
            o.insert("cheated".into(), cheated_json(&t.cheated));
            o.insert("returned".into(), cheated_json(&t.returned));
            o.insert("boss".into(), json!({"stuns": t.boss.stuns, "eats": t.boss.eats}));
            o.insert("clips".into(), clips_json(&t.clip_stats));
            o.insert("target".into(), json!(t.target));
            o.insert("entry".into(), json!(t.entry));
            if t.bootstrap_truncation {
                o.insert("bootstrap_truncation".into(), json!(true));
            }
            if let Some(c) = &t.curriculum {
                o.insert("curriculum".into(), serde_json::to_value(c).unwrap());
            }
            o.insert("episode_steps".into(), json!(t.episode_steps));
            o.insert("episode_frames".into(), json!(t.episode_frames));
            o.insert("hits".into(), json!(t.hits));
            o.insert(
                "aimless".into(),
                t.aimless
                    .fields()
                    .iter()
                    .map(|&(k, v)| (k.to_string(), json!(v)))
                    .collect::<serde_json::Map<_, _>>()
                    .into(),
            );
            o.insert("reward_total".into(), json!(t.reward_total));
            o.insert(
                "episode_rewards".into(),
                t.episode_rewards
                    .iter()
                    .map(|(k, v)| (k.to_string(), json!(v)))
                    .collect::<serde_json::Map<_, _>>()
                    .into(),
            );
        }
        m
    }

    /// The ending, when this step ended the episode.
    pub fn ending(&self) -> Option<&str> {
        self.terminal.as_ref().map(|t| t.ending.as_str())
    }

    pub fn outcome(&self) -> Option<&'static str> {
        self.terminal.as_ref().map(|t| t.outcome)
    }
}

/// What `step` returns.
#[derive(Clone, Debug)]
pub struct StepResult {
    pub obs: Observation,
    pub reward: f64,
    pub terminated: bool,
    pub truncated: bool,
    pub info: StepInfo,
}

/// An exact mid-episode checkpoint of a [`SpecialistEnv`] (search): the session's [`SessionCheckpoint`] and every
/// per-episode tracker `step` reads or writes, real steps' own trackers (the aimless score, what Link left a room with)
/// included. Room visits, the start-state pool and the curriculum are not in it: simulated steps don't touch them, and
/// a caller that loads after real steps runs with none of them on (`Env(track_visits=False)`, no curriculum).
#[derive(Clone, Debug)]
pub struct EnvSnapshot<S> {
    session: SessionCheckpoint<S>,
    linger: LingerTracker,
    hearts: HeartTracker,
    cheats: CheatLedger,
    critic: GameplayCritic,
    end_conditions: EndConditions,
    builder: ObservationBuilder,
    objectives: Option<GameCompletion>,
    attached: Option<Attached>,
    done: bool,
    blocks: u32,
    boss: BossTransitions,
    bomb_stats: BombStats,
    spoil_aid: SpoilAidStats,
    bomb_audit: BombAudit,
    clip_stats: ClipStats,
    clips_allowed: bool,
    pending_clips: Option<bool>,
    episode_steps: u64,
    episode_frames: u64,
    episode_hits: u32,
    reward_total: f64,
    episode_rewards: IndexMap<&'static str, f64>,
    // What real steps alone update (a simulated step leaves them): kept so `load` undoes a real step too (the
    // demonstration rewrite's search plays its branches by real steps, `triforce.demo_rewrite`).
    aimless: AimlessTracker,
    aimless_at: Option<AimlessState>,
    episode_aimless: AimlessSummary,
    left_with: ItemCounts<Option<u8>>,
}

/// One specialist's task (`ZeldaEnv`).
pub struct SpecialistEnv<N: Nes, St: StateStore<N::State>> {
    pub config: Arc<SpecialistConfig>,
    pub data: Arc<GameData>,
    session: Session<N>,
    store: St,
    /// Always start from this state (name or path) instead of the start-state pool.
    pub start_state: Option<String>,
    /// Error on masked actions (else execute them as given).
    pub strict_actions: bool,
    pub rng: ChaCha8Rng,
    pub linger: LingerTracker,
    /// The room visit's calm stretches (`zelda::aimless`), reset on every room change, and the state the next
    /// decision is taken in; the episode's earlier visits' totals ([`TerminalInfo::aimless`]). Simulated steps
    /// (`step_sim`) leave them alone.
    aimless: AimlessTracker,
    aimless_at: Option<AimlessState>,
    episode_aimless: AimlessSummary,
    pub hearts: HeartTracker,
    /// Cheated bombs, keys and rupees (`zelda::cheats`).
    pub cheats: CheatLedger,
    /// The counts the last action's room was left with, without the grants taken back (F148).
    left_with: ItemCounts<Option<u8>>,
    /// Per-room-visit statistics (only with `EnvOptions::track_visits`).
    visits: Option<VisitTracker>,
    /// The decision that chooses the next step, for the visit statistics ([`SpecialistEnv::note_decision`]).
    decision: Option<DecisionNote>,
    /// Training: `ram_randomization.room_kills` stages partly cleared rooms (`EnvOptions::staged_kills`).
    staged_kills: bool,
    /// The kills the last reset banked in its start room (`ram_randomization.room_kills`), 0 if none.
    pub banked_kills: u8,
    /// Round 43: this env's decks of the reset rule (`zelda::room_entry::Decks`): each door's few-valued factors
    /// dealt evenly across this env's resets.
    entry_decks: std::sync::Arc<std::sync::Mutex<zelda::room_entry::Decks>>,
    /// Training: `ram_randomization.drop_bombs` forces the room's next drop to be bombs and
    /// `ram_randomization.planted_clock` plants a clock (`EnvOptions::forced_drops`).
    forced_drops: bool,
    /// This episode forces it (drawn at reset).
    pub drop_bombs: bool,
    /// This episode's planted clock still to come (`ram_randomization.planted_clock`, drawn at reset; training only).
    pub clock_plant: Option<ClockPlant>,
    /// Where this episode's planted clock went down (its corner); None before, or in an episode without one.
    pub clock_planted: Option<(u8, u8)>,
    /// Kills every reset banks, whatever the config draws ([`SpecialistEnv::set_banked_kills`]: exploring a staged
    /// start).
    fixed_kills: Option<Vec<((u8, u8), u8)>>,
    /// Round 44: resets load the start state's machine exactly (`EnvOptions::exact_starts`).
    exact_starts: bool,
    /// Round 45: the layout a reset's reset rule serves (`Valid` for training and evaluation; the curriculum
    /// builders' `Route` or one reachable `Cycle`, [`SpecialistEnv::set_layout`]).
    layout: zelda::room_entry::Layout,
    pool: Option<StartStatePool>,
    curriculum: Option<SharedCurriculum>,
    critic: GameplayCritic,
    end_conditions: EndConditions,
    builder: ObservationBuilder,
    specialist: Arc<str>,
    objectives: Option<GameCompletion>,
    attached: Option<Attached>,
    /// Why the mask blocks what it blocks (`ItemsConfig::mask_rules`, the route's rules; a replay's MASKS).
    mask_rules: Vec<(zelda::ActionKind, &'static str)>,
    episode_state: String,
    curriculum_tag: Option<CurriculumTag>,
    /// A curriculum start past its track's first point: that point's bag bombs and room item-taken flag, the room's
    /// entry facts for the objective ([`GameCompletion::set_start_entry`]).
    curriculum_entry: Option<(i32, bool)>,
    start_health: f64,
    done: bool,
    verified: HashSet<String>,
    route: String,
    route_step: Option<usize>,
    blocks: u32,
    boss: BossTransitions,
    bomb_stats: BombStats,
    /// The spoil aid's count this episode (`SpecialistEnv::note_spoil_aid`).
    spoil_aid: SpoilAidStats,
    /// The decision the spoil aid opened ([`SpecialistEnv::spoil_candidates`]) for its verdicts.
    spoil_open: Option<SpoilOpen>,
    /// Link's bombs this episode, laid to ended (2.0.5.1's demonstration rewrite, `zelda::bomb_check`).
    bomb_audit: BombAudit,
    /// The route's walls (`zelda::wall_fights::route_walls`) for the route named.
    route_walls: Option<(String, Arc<Vec<(zelda::MapLocation, Option<zelda::Direction>)>>)>,
    clip_stats: ClipStats,
    /// The episode's route step exit and entry ([`TerminalInfo::target`]).
    episode_target: String,
    episode_entry: String,
    /// The last reset's [`TerminalInfo::route_layout`].
    episode_layout: Option<bool>,
    episode_steps: u64,
    episode_frames: u64,
    episode_hits: u32,
    reward_total: f64,
    episode_rewards: IndexMap<&'static str, f64>,
    shaping: Option<ShapingDial>,
    /// The run-time clips switch for the episodes to come (round 22): None draws it per episode, Some fixes it
    /// ([`SpecialistEnv::set_clips_allowed`]).
    clips_plan: Option<bool>,
    /// The switch in force ([`SpecialistEnv::clips_allowed`]).
    clips_allowed: bool,
    /// The switch the episode's start state fixes ([`StepInfo::clips_fixed`]).
    clips_fixed: Option<bool>,
    /// A switch set mid-episode, applied before the next decision is built.
    pending_clips: Option<bool>,
}

/// A shaping scale shared by a training pool's envs (f64 bits): the trainer lowers it between rollouts.
#[derive(Clone, Debug)]
pub struct ShapingDial(Arc<AtomicU64>);

impl ShapingDial {
    pub fn new(scale: f64) -> Self {
        ShapingDial(Arc::new(AtomicU64::new(scale.to_bits())))
    }

    pub fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }

    pub fn set(&self, scale: f64) {
        self.0.store(scale.to_bits(), Ordering::Relaxed);
    }
}

/// A planted clock may wait from 1 to this many decisions of the fight before it goes down (drawn at reset; most
/// listed rooms take 60-200 decisions to clear, `~/zelda/2.0.3.0-clocks.md` §3, so nearly every draw comes while
/// monsters are left, as the clocks a kill drops do).
pub const CLOCK_PLANT_WINDOW: u32 = 40;

/// A planted clock still to come (`ram_randomization.planted_clock`, 2.0.3.0): the room it is for (the episode's start
/// room), the real decisions still to play before it may go down, and the draw that places it
/// (`start_states::clock_spot`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClockPlant {
    pub room: zelda::MapLocation,
    pub wait: u32,
    pub draw: u64,
}

/// How a `SpecialistEnv` is built (the optional `ZeldaEnv.__init__` arguments).
#[derive(Default)]
pub struct EnvOptions {
    /// Always start from this state (name or path) instead of the start-state pool.
    pub start_state: Option<String>,
    /// Every reset names its start state: no pool (a specialist without start states is fine).
    pub explicit_starts: bool,
    /// Execute masked actions as given instead of erroring (`strict_actions=False`).
    pub lenient_actions: bool,
    pub curriculum: Option<SharedCurriculum>,
    /// Seeds the env RNG (load randomization, RAM randomization, start states, routes).
    pub seed: u64,
    /// Record per-room-visit statistics ([`SpecialistEnv::take_visits`]; evaluation).
    pub track_visits: bool,
    /// Look ahead for bombs only: the look-ahead credits rewards on the firing step (endings and metrics count
    /// observed effects), so evaluation, which ignores rewards, keeps it for bombs alone, whose hits
    /// [`BombStats`] counts.
    pub skip_look_ahead: bool,
    /// The shaping scale's source; None reads `reward.shaping_scale` from the config.
    pub shaping: Option<ShapingDial>,
    /// Seed-state weights shared with the other envs of a training pool (prioritized level replay); None or unset =
    /// the start-state pool's own failure-weighted draws.
    pub start_weights: Option<StartWeights>,
    /// A training env: resets draw the family's `ram_randomization.room_kills` (round 24, staged starts with banked
    /// kills). Off for evaluation, chains, exploration, state builds and play: they meet the room as the game has it.
    pub staged_kills: bool,
    /// A training env: resets draw the family's `ram_randomization.drop_bombs` (round 25, the room's next drop forced
    /// to bombs) and `ram_randomization.planted_clock` (2.0.3.0, a clock put down in the fight). Off for evaluation,
    /// chains, exploration, state builds and play: they meet the game's own drops.
    pub forced_drops: bool,
    /// Round 44 (the real walk, `entry_states walk`): every reset loads its start state's machine exactly as saved:
    /// no RNG, spawn-cycle or edge-cell redraw, no fresh room, no banked kills (`Session::load` with
    /// `randomize_rng` and `fresh_room` off). Off everywhere else.
    pub exact_starts: bool,
    /// Reward play (`docs/reward-play.md` §2): the cheated-items ledger grants and writes nothing
    /// (`zelda::cheats::CheatLedger::set_natural`), so the env never edits a person's game. Off everywhere else.
    pub natural_items: bool,
}

impl<N: Nes, St: StateStore<N::State>> SpecialistEnv<N, St> {
    pub fn new(
        config: Arc<SpecialistConfig>,
        data: Arc<GameData>,
        nes: N,
        store: St,
        opts: EnvOptions,
    ) -> Result<Self, EnvError> {
        let mut session = Session::new(nes, data.map.clone());
        session.look_ahead = if opts.skip_look_ahead { zelda::LookAhead::Bombs } else { zelda::LookAhead::All };
        session.set_weapon_hits_only(config.reward.weapon_hits_only);
        let pool = if opts.start_state.is_none() && !opts.explicit_starts {
            // Phase X: the tables of every namespace the pool draws from (a route's once it holds the family's states).
            data.check_draws(&config)?;
            let mut pool = StartStatePool::new(&config, &data.states_dir)?;
            pool.weights = opts.start_weights;
            Some(pool)
        } else {
            None
        };
        let curriculum = if opts.start_state.is_none() {
            opts.curriculum
        } else {
            None
        };
        let critic = GameplayCritic::for_config(&config)?;
        session.set_count_by_damage(critic.pays_by_damage());
        let end_conditions = EndConditions::for_config(&config);
        Ok(SpecialistEnv {
            builder: ObservationBuilder::new(config.obs.objective, config.obs.target)
                .with_hidden_positions(config.obs.hidden_positions)
                .with_threat(config.obs.threat)
                .with_chase(config.obs.chase)
                .with_ganon_masked(config.obs.ganon_masked)
                .with_wand(config.items.wand),
            specialist: Arc::from(config.name.as_str()),
            config,
            data,
            session,
            store,
            start_state: opts.start_state,
            strict_actions: !opts.lenient_actions,
            shaping: opts.shaping,
            rng: ChaCha8Rng::seed_from_u64(opts.seed),
            linger: LingerTracker::default(),
            aimless: AimlessTracker::default(),
            aimless_at: None,
            episode_aimless: AimlessSummary::default(),
            hearts: HeartTracker::default(),
            cheats: {
                let mut cheats = CheatLedger::default();
                cheats.set_natural(opts.natural_items);
                cheats
            },
            left_with: ItemCounts::default(),
            visits: opts.track_visits.then(VisitTracker::default),
            decision: None,
            staged_kills: opts.staged_kills,
            exact_starts: opts.exact_starts,
            layout: zelda::room_entry::Layout::Valid,
            banked_kills: 0,
            entry_decks: Default::default(),
            forced_drops: opts.forced_drops,
            drop_bombs: false,
            clock_plant: None,
            clock_planted: None,
            fixed_kills: None,
            pool,
            curriculum,
            critic,
            end_conditions,
            objectives: None,
            attached: None,
            mask_rules: Vec::new(),
            episode_state: String::new(),
            curriculum_tag: None,
            curriculum_entry: None,
            start_health: 0.0,
            done: true,
            verified: HashSet::new(),
            route: zelda::game_map::DEFAULT_ROUTE.to_owned(),
            route_step: None,
            blocks: 0,
            boss: BossTransitions::default(),
            bomb_stats: BombStats::default(),
            spoil_aid: SpoilAidStats::default(),
            spoil_open: None,
            bomb_audit: BombAudit::default(),
            route_walls: None,
            clip_stats: ClipStats::default(),
            episode_target: String::new(),
            episode_entry: String::new(),
            episode_layout: None,
            episode_steps: 0,
            episode_frames: 0,
            episode_hits: 0,
            reward_total: 0.0,
            episode_rewards: IndexMap::new(),
            clips_plan: None,
            clips_allowed: true,
            clips_fixed: None,
            pending_clips: None,
        })
    }

    /// The run-time clips switch (round 22): `Some(on)` fixes it for this episode, from the next decision on (the
    /// observation and mask already handed out stay as they are), and for every later one; `None` returns to
    /// drawing it per episode (the family's `clips: {off_share}`, [`crate::config::ClipsConfig::draw`]). CLIP is
    /// offered only where the family has clips enabled and the switch is on; the objective, the path search and the
    /// `clip_usable_*` bits follow it. A start state that fixes the switch ([`StepInfo::clips_fixed`]) wins at reset.
    pub fn set_clips_allowed(&mut self, allowed: Option<bool>) {
        self.clips_plan = allowed;
        if let Some(on) = allowed
            && !self.done
        {
            self.pending_clips = Some(on);
        }
    }

    /// The switch the last decision was built with.
    pub fn clips_allowed(&self) -> bool {
        self.clips_allowed
    }

    fn apply_clips_allowed(&mut self, on: bool) {
        self.clips_allowed = on;
        if let Some(gc) = &mut self.objectives {
            gc.set_clips_allowed(on);
        }
    }

    pub fn session(&self) -> &Session<N> {
        &self.session
    }

    /// The session and the current state's objective, for a trial judged toward it ([`Session::trial_toward`]).
    pub fn session_and_objective(&mut self) -> (&mut Session<N>, Option<&zelda::objectives::Objective>) {
        (&mut self.session, self.attached.as_ref().map(|a| &a.objective))
    }

    /// The pre-entry snapshot of the last room entry (`Session::last_pre_entry`) with the item counts the run really
    /// carried: the grants taken back on leaving the previous room are not in it (F148). Save this, not the raw one.
    pub fn last_pre_entry(&self) -> Option<SessionSnapshot<N::State>> {
        let mut snapshot = self.session.last_pre_entry()?.clone();
        for item in CheatItem::ALL {
            if let Some(n) = self.left_with[item] {
                N::poke_state(&mut snapshot.machine, item.var().addr(), item.byte(i32::from(n)));
            }
        }
        Some(snapshot)
    }

    /// Direct session access (tools, explore); `restore` starts a new episode from its snapshot.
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

    /// The current state's objective (after reset/step).
    pub fn objective(&self) -> Option<&Attached> {
        self.attached.as_ref()
    }

    /// The rules behind the current mask's blocks (a replay's MASKS; nothing reads them in play).
    pub fn mask_rules(&self) -> &[(zelda::ActionKind, &'static str)] {
        &self.mask_rules
    }

    /// The route's objectives (None before an episode starts): the route step, way and stretch a replay labels.
    pub fn completion(&self) -> Option<&GameCompletion> {
        self.objectives.as_ref()
    }

    /// (route, step) the episode's objectives follow.
    pub fn route(&self) -> (&str, Option<usize>) {
        (&self.route, self.route_step)
    }

    /// The episode's cheated-items ledger (reward play reads `would_grant` from it in natural mode).
    pub fn cheats(&self) -> &CheatLedger {
        &self.cheats
    }

    /// Link's bombs this episode, laid to ended (`zelda::bomb_check::BombAudit`; 2.0.5.1's demonstration rewrite).
    pub fn bomb_audit(&self) -> &BombAudit {
        &self.bomb_audit
    }

    /// The episode's route's walls (`zelda::wall_fights::route_walls`), worked out once a route.
    fn route_walls(&mut self) -> Arc<Vec<(zelda::MapLocation, Option<zelda::Direction>)>> {
        match &self.route_walls {
            Some((route, walls)) if *route == self.route => walls.clone(),
            _ => {
                let walls = Arc::new(zelda::wall_fights::route_walls(self.session.game_map(), &self.route));
                self.route_walls = Some((self.route.clone(), walls.clone()));
                walls
            }
        }
    }

    /// The bomb check (`docs/demo-rewrite.md` §2.2): BOMB `action` played ahead from here and undone: what its
    /// look-ahead credits as rewarding pays it, whether it lies in reach of a shut route wall, and whether it hits
    /// something (a credited hit or stun, a route wall, or what a Dodongo does with it). None when it lays no bomb.
    ///
    /// No look-ahead credits a Dodongo's swallow or stun (the critic prices them after the fact), so a bomb laid
    /// with a Dodongo in the room and nothing else credited is played to its end with no input after it (at most
    /// [`SPOIL_WINDOW_FRAMES`]) and judged as the record judges it. A prediction: the Dodongo turns toward Link at
    /// random moments (asm:Wanderer_MoveAndTurn), so later moves can change his path, and the record has the last word
    /// (the smoke's 2x0e 1001/99, before: 1,652 branches discarded after the room alone passed the check).
    pub fn check_bomb(&mut self, action: Action) -> Option<(BombTry, bool, bool)> {
        let room = self.session.try_state()?.full_location();
        let walls = self.route_walls();
        let mut t = self.session.try_bomb(action).ok()??;
        let wall = t.route_wall(&walls, room);
        let mut hits = t.hits(wall);
        if t.dodongo && t.credited.is_empty() && t.stuns.is_empty() && !wall {
            let step = self.episode_steps as u32;
            let mine = [(step, t.slot)];
            let window = bomb_window(&mut self.session, &self.bomb_audit, &walls, step, &mine, action);
            hits = window.as_ref().is_some_and(|(ended, _)| ended.iter().any(|e| !e.missed()));
            t.frames += window.map_or(0, |(_, frames)| frames);   // the check's cost: both plays
        }
        Some((t, wall, hits))
    }

    /// The spoil check (`docs/demo-rewrite.md` §2.3): with one of Link's bombs live, `action` played from here and
    /// then no input until every bomb live now has ended (at most [`SPOIL_WINDOW_FRAMES`]), undone; it fails when a
    /// bomb settles spoiled by a swing touched in the window, or ends missed where the same window without `action`
    /// (no input from here) doesn't. None with no bomb live. (fails, why: "spoiled" or "missed", frames played).
    pub fn check_spoil(&mut self, action: Action) -> Option<(bool, &'static str, u32)> {
        if !self.bomb_audit.live() {
            return None;
        }
        let live = self.bomb_audit.live_bombs();
        let walls = self.route_walls();
        let step = self.episode_steps as u32;
        let (ended, mut frames) = bomb_window(&mut self.session, &self.bomb_audit, &walls, step, &live, action)?;
        if ended.iter().any(|e| e.spoiled_by_swing && e.spoilers.iter().any(|&s| s >= step)) {
            return Some((true, "spoiled", frames));
        }
        let missed: Vec<(u32, u8)> = ended.iter().filter(|e| e.missed()).map(|e| (e.laid, e.slot)).collect();
        if missed.is_empty() {
            return Some((false, "", frames));
        }
        let wait = Action::parse("WAIT 8").expect("WAIT 8");
        let (still, more) = bomb_window(&mut self.session, &self.bomb_audit, &walls, step, &live, wait)?;
        frames += more;
        let theirs = missed.iter().any(|k| !still.iter().any(|e| (e.laid, e.slot) == *k && e.missed()));
        Some((theirs, if theirs { "missed" } else { "" }, frames))
    }

    /// The spoil aid, a teacher aid (`docs/spoil-aid.md`; the lead, Dec 22, within the owner's rule of Dec 12 that
    /// teachers may have aids and the full model none): the decision's candidates, the ones of [`spoil_aid_actions`]
    /// the mask offers (index into it, action), while one of Link's live bombs is a weapon bomb (its look-ahead holds
    /// a target still to land and not charged; laid in reach of no shut wall: a wall bomb is left alone). Empty:
    /// nothing to judge. Opens the decision for [`SpecialistEnv::spoil_judge`]; nothing is played.
    pub fn spoil_candidates(&mut self) -> Vec<(usize, Action)> {
        self.spoil_open = None;
        if !self.bomb_audit.live() {
            return Vec::new();
        }
        let ledger = self.session.ledger();
        let weapon = |slot: u8| {
            ledger.predictions().iter().any(|p| {
                p.is_bomb()
                    && p.weapon.is_some_and(|w| zelda::ledger::weapon_slot(w) == slot)
                    && p.wall.is_none()
                    && p.enemy_hits.iter().any(|&(t, d)| d > 0 && !p.charged.contains(&t))
            })
        };
        let live: Vec<(u32, u8)> = self.bomb_audit.live_bombs().into_iter().filter(|&(_, slot)| weapon(slot)).collect();
        if live.is_empty() {
            return Vec::new();
        }
        let mask = *self.session.mask();
        let candidates: Vec<(usize, Action)> =
            spoil_aid_actions().into_iter().enumerate().filter(|(_, a)| mask.is_allowed(a)).collect();
        if !candidates.is_empty() {
            self.spoil_open = Some(SpoilOpen { step: self.episode_steps as u32, live, base: None });
        }
        candidates
    }

    /// The spoil aid's verdict on one candidate of the decision [`SpecialistEnv::spoil_candidates`] opened: (vetoed,
    /// frames played). Played from here and then no input until the live weapon bombs have ended ([`swing_window`],
    /// as [`SpecialistEnv::check_spoil`]; undone), it is vetoed when
    ///
    /// - **its own step carries the reward's swing-step charge** on a weapon bomb (the lead, Dec 22: the aid refuses
    ///   what the reward charges, by the critic's own per-target judgement, so the two can't drift apart);
    /// - **or** a weapon bomb ends spoiled by this decision's swing (`BombEnd::spoiled_by_swing`, a spoiler at this
    ///   step: a beam in flight that touches on a later step), and the same window from a WAIT 8 (played once a
    ///   decision, the first time it's needed) leaves that bomb unspoiled.
    ///
    /// The bomb's own miss is not the swing's (2.0.6.0's rule, `docs/bomb-proximity.md` §8.2). A swing that kills the
    /// target is no spoil (the bomb then hurts nothing, which `check_spoil` calls "missed"; the aid doesn't). None: no
    /// decision open.
    pub fn spoil_judge(&mut self, action: Action) -> Option<(bool, u32)> {
        let step = self.episode_steps as u32;
        let mut open = self.spoil_open.take().filter(|o| o.step == step)?;
        let walls = self.route_walls();
        let verdict = (|| {
            let (ended, mut frames, charged) =
                swing_window(&mut self.session, &self.bomb_audit, &walls, step, &open.live, action).unwrap_or_default();
            if charged {
                return (true, frames);
            }
            let spoiled: Vec<(u32, u8)> = ended
                .iter()
                .filter(|e| e.spoiled_by_swing && e.spoilers.iter().any(|&s| s >= step))
                .map(|e| (e.laid, e.slot))
                .collect();
            if spoiled.is_empty() {
                return (false, frames);
            }
            if open.base.is_none() {
                let wait = Action::parse("WAIT 8").expect("WAIT 8");
                let (ended, more) = bomb_window(&mut self.session, &self.bomb_audit, &walls, step, &open.live, wait)
                    .unwrap_or_default();
                frames += more;
                open.base = Some(ended);
            }
            let base = open.base.as_deref().unwrap_or_default();
            (spoiled.iter().any(|k| !base.iter().any(|e| (e.laid, e.slot) == *k && e.spoiled)), frames)
        })();
        self.spoil_open = Some(open);
        Some(verdict)
    }

    /// Every candidate judged ([`SpecialistEnv::spoil_candidates`], [`SpecialistEnv::spoil_judge`]): which of
    /// [`spoil_aid_actions`] would spoil one of Link's live weapon bombs. None: nothing to judge.
    pub fn spoil_vetoes(&mut self) -> Option<SpoilVetoes> {
        let candidates = self.spoil_candidates();
        if candidates.is_empty() {
            return None;
        }
        let mut out = SpoilVetoes::default();
        for (i, action) in candidates {
            let (vetoed, frames) = self.spoil_judge(action)?;
            out.judged |= 1 << i;
            out.vetoed |= u32::from(vetoed) << i;
            out.frames += frames;
        }
        Some(out)
    }

    /// A diagnostic of the spoil aid's verdict on `action` at this decision (the lead, Dec 22: why some swing spoils
    /// survive the aid): `[a candidate, its step carries the reward's swing-step charge, its window spoils a weapon
    /// bomb by the swing, the WAIT window spoils every such bomb too, vetoed]` (vetoed as
    /// [`SpecialistEnv::spoil_judge`] rules, a candidate only). None: nothing to judge (no weapon bomb live or no
    /// swing offered). Undone.
    pub fn spoil_explain(&mut self, action: Action) -> Option<[bool; 5]> {
        let candidates = self.spoil_candidates();
        let candidate = candidates.iter().any(|&(_, a)| a == action);
        let open = self.spoil_open.clone()?;
        let walls = self.route_walls();
        let (ended, _, charged) =
            swing_window(&mut self.session, &self.bomb_audit, &walls, open.step, &open.live, action).unwrap_or_default();
        let spoiled: Vec<(u32, u8)> = ended
            .iter()
            .filter(|e| e.spoiled_by_swing && e.spoilers.iter().any(|&s| s >= open.step))
            .map(|e| (e.laid, e.slot))
            .collect();
        if spoiled.is_empty() {
            return Some([candidate, charged, false, false, candidate && charged]);
        }
        let wait = Action::parse("WAIT 8").expect("WAIT 8");
        let (base, _) =
            bomb_window(&mut self.session, &self.bomb_audit, &walls, open.step, &open.live, wait).unwrap_or_default();
        let theirs = |k: &(u32, u8)| base.iter().any(|e| (e.laid, e.slot) == *k && e.spoiled);
        let both = spoiled.iter().all(theirs);
        let vetoed = candidate && (charged || !spoiled.iter().all(theirs));
        Some([candidate, charged, true, both, vetoed])
    }

    /// The spoil aid judged this decision (`verdict` from [`SpecialistEnv::spoil_vetoes`]) and `action` is taken;
    /// `replaced`: the aid swapped the actor's draw for it. Counted in the episode's [`SpoilAidStats`].
    pub fn note_spoil_aid(&mut self, verdict: &SpoilVetoes, action: Option<Action>, replaced: bool) {
        let s = &mut self.spoil_aid;
        s.judged += 1;
        s.vetoed += u32::from(verdict.vetoed != 0);
        s.frames += u64::from(verdict.frames);
        if replaced {
            s.replaced += 1;
            match action.map(|a| a.kind) {
                Some(zelda::ActionKind::Move) => s.instead_move += 1,
                Some(zelda::ActionKind::Wait) => s.instead_wait += 1,
                _ => s.instead_other += 1,
            }
        }
    }

    /// What a run continuing from the current state needs beyond the machine: the route step Link is
    /// playing (None off the route) and the cheat-granted items he holds, by kind.
    pub fn context(&self) -> (Option<usize>, Grants) {
        (self.objectives.as_ref().and_then(GameCompletion::step), self.cheats.grants())
    }

    /// Sets the route for the next `restore` (a reset draws its own).
    pub fn set_route(&mut self, route: &str, step: Option<usize>) {
        self.route = route.to_owned();
        self.route_step = step;
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// The room visit's aimless tracker (`zelda::aimless`, round 38).
    pub fn aimless(&self) -> &AimlessTracker {
        &self.aimless
    }

    /// The room visits of the episode that just ended (empty without `EnvOptions::track_visits`).
    pub fn take_visits(&mut self) -> Vec<RoomVisit> {
        self.visits.as_mut().map_or_else(Vec::new, VisitTracker::take)
    }

    /// The decision that chooses the next step (the pool's actor), counted in the room visit's statistics
    /// (`zelda::decisions`; ignored without `EnvOptions::track_visits`).
    pub fn note_decision(&mut self, note: DecisionNote) {
        if self.visits.is_some() {
            self.decision = Some(note);
        }
    }

    /// Starts an episode: `seed` reseeds the env RNG; `start_state` overrides the pool/curriculum.
    pub fn reset(
        &mut self,
        seed: Option<u64>,
        start_state: Option<&str>,
    ) -> Result<(Observation, StepInfo), EnvError> {
        if let Some(seed) = seed {
            self.rng = ChaCha8Rng::seed_from_u64(seed);
        }
        let mut name = start_state
            .map(str::to_owned)
            .or_else(|| self.start_state.clone());
        self.curriculum_tag = None;
        // A curriculum start (`NNNN.state`) takes its track's seed state's route entry, so it gets the seed's step.
        let mut entry_name = None;
        let mut first_point = None;
        // A start inside the room's play: a track's point past its first, or a phase start (2.0.4.0, T4: one point,
        // e.g. the room's clear; its entry facts its `entry.state`'s, the path's first point, else its own).
        let (mut inside, mut phase) = (false, false);
        if name.is_none()
            && let Some(c) = &self.curriculum
        {
            let c = c.lock();
            if let Some((path, tag)) = c.next(&mut self.rng) {
                name = Some(path.to_string_lossy().into_owned());
                entry_name = c.start_state(&tag.0).map(str::to_owned);
                phase = c.is_phase(&tag.0);
                inside = tag.1 > 0 || phase;
                if inside {
                    first_point = c.first_point(&tag.0).map(|p| p.to_string_lossy().into_owned());
                }
                self.curriculum_tag = Some(tag);
            }
        }
        // A curriculum start past its track's first point is inside the room's play: the room's entry facts (the bag,
        // the treasure's flag) are the track's first point's, as live play would have them (FableRules82 P2: read from
        // the start itself, a point past the pickup named the carriers again).
        self.curriculum_entry = match first_point {
            Some(first) => {
                let snapshot = self.store.load(&first)?;
                let view = self.session.restore(&snapshot);
                let here = view.full_location();
                let taken = here.level != 0
                    && !here.in_cave
                    && zelda::room_state::room_flags(view.ram(), here.value) & zelda::objectives::FLAG_ITEM_TAKEN != 0;
                Some((view.bombs(), taken))
            }
            None => None,
        };
        let name = match name {
            Some(n) => n,
            None => match &mut self.pool {
                Some(pool) => pool.next(&mut self.rng)?,
                None => {
                    return Err(EnvError::StartState(
                        "reset() needs a start state: this env has no start-state pool".into(),
                    ));
                }
            },
        };
        // The file's machine and its watch (`TFZSTATE` 7): what the load keeps of the watch is `Session::load_watched`'s
        // rule (a door starts unwatched as it always did; a state inside a room, a curriculum track's point, keeps it).
        let saved = self.store.load(&name)?;
        // Phase X: the route a start plays is its state's namespace's (`d3first_3_7cs_0` plays `d3first`; a curriculum
        // start its track's seed state's), bare names the family's `route:` (None: any route with bare names); the
        // game start, shared by every route, the family's `route:`.
        let seed_name = entry_name.as_deref().unwrap_or(&name);
        let ns = zelda::game_map::state_namespace(seed_name).map(str::to_owned);
        if let Some(ns) = &ns
            && self.data.map.namespace_routes(Some(ns)).is_empty()
        {
            return Err(EnvError::StartState(format!(
                "start state {name} is in namespace {ns:?}, which no route of routes.yaml has (`states:`)"
            )));
        }
        let state_route = if state_label(seed_name) == "start" {
            self.config.route.clone()
        } else {
            self.data.state_route(&self.config, ns.as_deref()).map(str::to_owned)
        };
        // The map the start's route plays (game.yaml rooms of its own over the others, `GameMap::route_map`); bare
        // names without a family route play the shared rooms.
        let map = state_route.as_deref().map_or_else(|| self.data.map.clone(), |r| self.data.map.route_map(r));
        self.session.set_map(map.clone());
        // A staged start (training only): the kills banked for the start's pending dungeon room, before its entry.
        // Before them (round 29) the kills the route's earlier visit left in a room it comes back to (routes.yaml
        // `banked_kills`, by the start state's name): the game keeps those, the fresh-room write would undo them.
        // Where the stretch's two ways keep different kills there (9:0x07 out of the ring cellar: the clip way left it
        // full), the switch is decided here, before the load (a curriculum start keeps it on, as below).
        let mut banked_kills = self.draw_banked_kills(state_entry(&name));
        let mut early_clips = None;
        if self.curriculum_tag.is_none()
            && let Some(named) = crate::start_states::StateName::parse(&name)
        {
            let route = state_route.as_deref();
            let (at, entry, visit) = (named.location, Some(named.entry), Some(named.visit));
            let clips = if zelda::objectives::banked_kills_follow_clips(&map, at, entry, visit, route) {
                let on = self.clips_plan.unwrap_or_else(|| self.config.clips.draw(&mut self.rng));
                early_clips = Some(on);
                on
            } else {
                true
            };
            if let Some(kills) = zelda::objectives::start_banked_kills(&map, at, entry, visit, route, clips) {
                banked_kills.insert(0, ((at.level, at.value), kills));
            }
        }
        // Round 44 (`EnvOptions::exact_starts`, the real walk's builds): the machine as the file holds it, no draw
        // and no write: no RNG or spawn redraw, no fresh room, no banked kills, no entry-rule draw.
        if self.exact_starts {
            banked_kills.clear();
        }
        let opts = LoadOptions {
            randomize_rng: !self.exact_starts,
            fresh_room: self.config.fresh_rooms && !self.exact_starts,
            controllable: self.curriculum_tag.is_some(),
            overrides: Vec::new(),
            banked_kills,
            // Round 43, the reset rule: a door of a route with an `entry_rule` file takes only values some play can
            // bring there (any valid layout, the route's own on half the resets; a curriculum builder's env the
            // route's or one named, `set_layout`); other starts the uniform draw.
            // Training's unseeded resets deal from this env's decks (even shares over a handful of resets); a seeded
            // reset (evaluation: seed for seed the same start in every run, paired arms alike) draws from its seed alone.
            entry: self.data.entry_rule(ns.as_deref()).filter(|_| !self.exact_starts).map(|rule| {
                zelda::room_entry::EntryDraw {
                    rule,
                    decks: if seed.is_some() { Default::default() } else { self.entry_decks.clone() },
                    layout: self.layout,
                }
            }),
        };
        let mut state = self.session.load_watched(&saved.machine, &saved.watch, &opts, &mut self.rng)?.clone();
        self.episode_layout = self.session.entry_values().and_then(|e| e.planned);
        let here = (state.level(), state.location());
        self.banked_kills = opts.banked_kills.iter().find(|(at, _)| *at == here && !state.full_location().in_cave).map_or(0, |b| b.1);
        if !self.verified.contains(&name) {
            verify_start_room(
                &name,
                state.full_location(),
                &self.config.rooms,
                &self.config.name,
            )?;
            self.verified.insert(name.clone());
        }
        // A harvested start (a real chain handoff) keeps the health and items the upstream specialist handed over, but
        // for the room values a listed entry states (round 43: how the route arrives there, `harvested_room_values`).
        let spec = &self.config.ram_randomization;
        let values = if self.pool.as_ref().is_some_and(|p| p.is_harvested(&name)) {
            crate::start_states::harvested_room_values(spec, state.full_location(), state_entry(&name), &mut self.rng)
        } else {
            // A seed start draws from the fitted table at its own door (2.0.3.0: the room's side and route visit, where
            // the table is keyed by door; a task naming `arrivals_from` only from a table fitted from that model); of a
            // backward track's start only the bag does (2.1.0.0, `start_states::arrival_bag`).
            let from_table = spec.chain_hp.is_some_and(|p| p != 0.0) || spec.chain_bombs.is_some_and(|p| p != 0.0);
            let arrivals = if from_table {
                let from = self.config.arrivals_from.as_deref();
                self.data.arrivals(ns.as_deref(), seed_name, state.full_location(), from)
            } else {
                None
            };
            let tracked = self.curriculum_tag.is_some();
            let drawn = arrivals.filter(|_| !tracked);
            let mut values =
                ram_randomization_values(spec, state.max_health(), state.bomb_max(), &mut self.rng, drawn);
            let keeps = self.curriculum_tag.as_ref().is_some_and(|(track, _)| {
                self.config.curriculum.keep_bag.iter().any(|g| fnmatch(g.as_bytes(), track.as_bytes()))
            });
            let bag = if tracked && !phase && !keeps {
                let (at, entry) = (state.full_location(), state_entry(seed_name));
                crate::start_states::arrival_bag(spec, at, entry, arrivals, &values, &mut self.rng)
            } else {
                None
            };
            // A start inside the room's play (a curriculum track's point past its first, a phase start) is a moment of
            // it (round 43, Tracks45): it keeps its kill counters and its drop cycle (a 3:0x5b first-pass point after
            // the kill stays at cycle 1), and takes the hearts draw (`start_states::track_point_values`) and, on a
            // backward track, the drawn bag less what the track laid on the way (`start_states::track_bag`; its entry
            // facts with it). A phase start's bag is its own. A seed start, or a track's
            // first point (the room's entry), draws the room's own values (round 40: by the side the start enters
            // from, its route entry: a track's is its seed state's), then the forced-drop counters and the drop cycle
            // where the room states no cycle (round 43, `drop_state: real`), as real play brings them to a door; and a
            // listed room's low-heart start over all of the hearts and bombs (2.0.3.0, `room_low_hearts`).
            if inside {
                crate::start_states::track_point_values(&mut values);
                if let (Some(brought), Some((entry_bombs, _))) = (bag, self.curriculum_entry.as_mut()) {
                    let (now, max) = (state.bombs(), state.bomb_max());
                    let (held, came) = crate::start_states::track_bag(brought.into(), *entry_bombs, now, max);
                    *entry_bombs = came;
                    values.push((Var::Bombs, held as u8));
                }
            } else {
                if let Some(brought) = bag {
                    values.retain(|(v, _)| *v != Var::Bombs);
                    values.push((Var::Bombs, brought));
                }
                let (at, entry) = (state.full_location(), state_entry(seed_name));
                apply_room_values(spec, at, entry, &mut self.rng, &mut values);
                apply_low_hearts(spec, at, entry, state.max_health(), &mut self.rng, &mut values);
                if spec.drop_state.is_some() {
                    let table = self.drop_table()?;
                    crate::start_states::apply_drop_state(spec, &table, at, entry, &mut self.rng, &mut values);
                }
            }
            values
        };
        if !values.is_empty() {
            // The saved watch outlives these writes: hearts, the bag, the keys and the kill and drop counters are
            // nothing a memory stands for (as the armed bomb drop below). A value that is forgets it.
            if values.iter().any(|&(var, _)| zelda::watch::Watch::remembers(var.addr())) {
                self.session.reset_watch();
            }
            state = self.session.apply_ram(&values).clone();
        }
        // A forced bomb drop (training only): the help drop armed as bombs from the start.
        let spec = &self.config.ram_randomization;
        self.drop_bombs = self.forced_drops
            && spec.drop_bombs.is_some_and(|p| rand::RngExt::random::<f64>(&mut self.rng) < p);
        if let Some(armed) = self.arm_bomb_drop()? {
            state = armed;
        }
        // A planted clock (training only): drawn now, put down at a decision of the fight (`plant_clock`).
        self.clock_planted = None;
        self.clock_plant = self.draw_clock_plant(state.full_location());
        let entry_name = entry_name.as_deref().unwrap_or(&name);
        let (entry, visit) = (state_entry(entry_name), state_visit(entry_name));
        // A start the route enters on one way of a stretch only fixes the switch (4:0x21 from S: the clip way); else
        // `set_clips_allowed`'s, else a draw from the env's generator (`clips: {off_share}`, round 22). A curriculum
        // start keeps it on: its track was explored with the switch on (`explore::explore_config`).
        let route = state_route.as_deref();
        let fixed = start_clips(&map, state.full_location(), entry, visit, route, &state);
        self.clips_fixed = fixed;
        self.clips_allowed = match fixed.or(self.clips_plan).or(early_clips) {
            Some(on) => on,
            None if self.curriculum_tag.is_some() => true,
            None => self.config.clips.draw(&mut self.rng),
        };
        let (route, step) = start_route(
            &map,
            state.full_location(),
            entry,
            visit,
            &mut self.rng,
            route,
            &state,
            self.clips_allowed,
        );
        // A planted clock only where the route's visit must clear the room (the owner, Dec 4: "ONLY for rooms we have
        // to clear enemies and not just pass through"; FableRules82 P3: a listed room's crossing visit, `clear: false`,
        // drew it too).
        let crossing = step.and_then(|i| self.data.map.routes.get(&route)?.get(i)).is_some_and(|s| {
            matches!(s.clear, Some(zelda::game_map::StepClear::None))
        });
        if crossing {
            self.clock_plant = None;
        }
        // Round 42: a harvested start is a state the route can be in (`zelda::objectives::start_on_route`: Link's
        // pieces and items are the route's at a step of the room). A handoff harvested on another order of the route
        // is refused, as a removed file is: it trains a room with no correct exit, or with what the route never brings.
        if self.pool.as_ref().is_some_and(|p| p.is_harvested(&name))
            && let (Some(r), Some(named)) = (state_route.as_deref(), crate::start_states::StateName::parse(&name))
            && !zelda::objectives::start_on_route(&self.data.map, named.location, named.entry, named.visit, r, &state)
        {
            return Err(EnvError::StartState(format!(
                "harvested start state {name} is no state of route {r} as it stands: Link's triforce pieces and items \
                 are the route's at no step of {} (a harvest of another order of the route; audit the snapshot with \
                 `python -m triforce.harvest_audit`)",
                named.location
            )));
        }
        self.route = route;
        self.route_step = step;
        self.begin_episode(name)
    }

    /// Continues from a session snapshot (exact state, no RNG or RAM randomization; the cheated-items rule applies)
    /// as a new episode labelled `name`; objectives, critic and end conditions restart as at reset; the route and the
    /// clips switch stay (a switch `set_clips_allowed` fixed applies).
    pub fn restore(
        &mut self,
        snapshot: &SessionSnapshot<N::State>,
        name: &str,
    ) -> Result<(Observation, StepInfo), EnvError> {
        self.restore_inside(snapshot, name, None)
    }

    /// [`SpecialistEnv::restore`] of a state inside a room's play: `entry` is the bag's bombs and the room's
    /// item-taken flag as Link came into the room (`zelda::objectives::GameCompletion::set_start_entry`, as a
    /// curriculum start past its track's first point has them); None: the state's own, as at a room's entry. Reward
    /// play restarts an episode mid-room with the facts of the episode before ([`SpecialistEnv::entry_facts`]).
    pub fn restore_inside(
        &mut self,
        snapshot: &SessionSnapshot<N::State>,
        name: &str,
        entry: Option<(i32, bool)>,
    ) -> Result<(Observation, StepInfo), EnvError> {
        self.curriculum_tag = None;
        self.episode_layout = None;
        self.drop_bombs = false;
        self.curriculum_entry = entry;
        (self.clock_plant, self.clock_planted) = (None, None);
        self.session.restore(snapshot);
        self.clips_fixed = None;
        if let Some(on) = self.clips_plan {
            self.clips_allowed = on;
        }
        self.begin_episode(name.to_owned())
    }

    /// The room's entry facts the episode's objectives hold: the bag's bombs and the item-taken flag as Link came into
    /// his room ([`SpecialistEnv::restore_inside`]); None before an episode.
    pub fn entry_facts(&self) -> Option<(i32, bool)> {
        self.objectives.as_ref().map(GameCompletion::entry_facts)
    }

    /// Every later reset from a pre-entry start into one of these dungeon rooms banks its kills ((level, room),
    /// kills) before the entry, whatever the config says; None returns to the config's draw. The explorer's staged
    /// starts (`python -m triforce.explore --room-kills`, round 24): a curriculum track from a partly cleared room.
    pub fn set_banked_kills(&mut self, kills: Option<Vec<((u8, u8), u8)>>) {
        self.fixed_kills = kills;
    }

    /// Every later reset loads its start state exactly ([`EnvOptions::exact_starts`]; the explorer of the real walk).
    pub fn set_exact_starts(&mut self, exact: bool) {
        self.exact_starts = exact;
    }

    /// The layout every later reset's reset rule serves (round 45; `Valid` unless set): `Route`, the route's planned
    /// `$524` at every door the rule knows, is how curriculum tracks are explored; `Cycle(v)` one reachable value.
    pub fn set_layout(&mut self, layout: zelda::room_entry::Layout) {
        self.layout = layout;
    }

    /// The layout resets serve ([`SpecialistEnv::set_layout`]).
    pub fn layout(&self) -> zelda::room_entry::Layout {
        self.layout
    }

    /// A reset's staged kills (`ram_randomization.room_kills`, training only, not for a curriculum start): with
    /// probability `room_kills_share` (absent: always) a count drawn in each listed room's range (a key naming a side:
    /// only for a start entering by `entry`, round 40); empty otherwise (and no draw, so families without staged rooms
    /// keep their random stream).
    fn draw_banked_kills(&mut self, entry: Option<&str>) -> Vec<((u8, u8), u8)> {
        if let Some(fixed) = &self.fixed_kills {
            return fixed.clone();
        }
        let spec = &self.config.ram_randomization;
        if !self.staged_kills || spec.room_kills.is_empty() || self.curriculum_tag.is_some() {
            return Vec::new();
        }
        if spec.room_kills_share.is_some_and(|p| rand::RngExt::random::<f64>(&mut self.rng) >= p) {
            return Vec::new();
        }
        spec.staged_rooms(entry).into_iter().map(|(at, (lo, hi))| (at, rand::RngExt::random_range(&mut self.rng, lo..=hi))).collect()
    }

    /// A reset's planted clock (`ram_randomization.planted_clock`, the owner, Dec 4: a small share of training in the
    /// rooms the route must clear): in a training env (`EnvOptions::forced_drops`), a start in a listed room plants
    /// one with the listed share, after a wait drawn in 1-[`CLOCK_PLANT_WINDOW`] decisions. A start elsewhere draws
    /// nothing (its random stream is unchanged).
    fn draw_clock_plant(&mut self, room: zelda::MapLocation) -> Option<ClockPlant> {
        let share = self.config.ram_randomization.planted_clock_at(room).filter(|_| self.forced_drops)?;
        if rand::RngExt::random::<f64>(&mut self.rng) >= share {
            return None;
        }
        let wait = rand::RngExt::random_range(&mut self.rng, 1..=CLOCK_PLANT_WINDOW);
        Some(ClockPlant { room, wait, draw: rand::RngExt::random::<u64>(&mut self.rng) })
    }

    /// After a real decision, the episode's planted clock ([`SpecialistEnv::clock_plant`]): once its wait is played,
    /// with Link in its room and a monster left there (not dying), a fresh dropped clock in a free slot on a spot he
    /// can walk to (`start_states::clock_spot`, `start_states::clock_writes`); tried again at the next decision while
    /// no slot or spot is free; given up once he leaves the room or its last monster dies. The state written, None
    /// when nothing was.
    fn plant_clock(&mut self) -> Option<Arc<GameView>> {
        let plant = self.clock_plant.as_mut()?;
        plant.wait = plant.wait.saturating_sub(1);
        let (wait, draw, room) = (plant.wait, plant.draw, plant.room);
        let state = self.session.state();
        if state.full_location() != room || !state.enemies.iter().any(|e| !e.is_dying()) {
            self.clock_plant = None;
            return None;
        }
        if wait > 0 {
            return None;
        }
        let (slot, spot) = crate::start_states::clock_spot(state, draw)?;
        let nes = self.session.nes_mut();
        for (address, value) in crate::start_states::clock_writes(slot, spot) {
            nes.poke(address, value);
        }
        (self.clock_plant, self.clock_planted) = (None, Some(spot));
        Some(self.session.apply_ram(&[]).clone())
    }

    /// With the episode's forced bomb drop ([`SpecialistEnv::drop_bombs`]) and a monster left in the room (alive or
    /// dying: the last hand's death sparkle ends in the drop, asm:Obj_EndMetastate), arms the game's help drop as
    /// bombs (`HelpDropCount` $0A, `IsHelpDropBomb` set; asm:Drop_SetUpItem) unless it is; any harm to Link clears both
    /// (asm:Link_BeHarmed), so this runs after every step. Under `drop_state: real` (round 43, the owner: "nothing
    /// unreal") the three counters are a real armed triple (`start_states::armed_drop_values`: `$627` with them as the
    /// game held it when a bomb drop was armed), at the reset and at every re-arm; without it the two bytes alone, as
    /// before (`d2first`'s tasks). The state written, None when nothing was.
    fn arm_bomb_drop(&mut self) -> Result<Option<Arc<GameView>>, EnvError> {
        let state = self.session.state();
        if !self.drop_bombs
            || state.enemies.is_empty()
            || (state.help_drop_count() == 10 && state.help_drop_is_bombs())
        {
            return Ok(None);
        }
        let values = if self.config.ram_randomization.drop_state.is_some() {
            let table = self.drop_table()?;
            crate::start_states::armed_drop_values(&table, &mut self.rng).to_vec()
        } else {
            vec![(Var::HelpDropCount, 10), (Var::HelpDropValue, 1)]
        };
        Ok(Some(self.session.apply_ram(&values).clone()))
    }

    /// The table `drop_state: real` draws from ([`GameData::drop_states`]); refused when the checkout has none.
    fn drop_table(&self) -> Result<Arc<crate::start_states::DropStates>, EnvError> {
        self.data.drop_states.clone().ok_or_else(|| {
            EnvError::Config(crate::config::ConfigError(format!(
                "{}: ram_randomization.drop_state needs {} (scripts/experiments/r43_drop_state.py build)",
                self.config.name,
                crate::config::DROP_STATE_FILE
            )))
        })
    }

    /// The session's disabled kinds for Link's state: the config's `items` as the route plays them in his room
    /// (`ItemsConfig::for_room`: bombs by [`crate::config::BombUse`] with the bomb reserve, or a room's budget, in
    /// force there; arrows above the rupee reserve; what is offered on demand, `zelda::cheats`), and that bomb reserve
    /// for the observation; the bomb targets BOMB is kept to (`ItemsConfig::bomb_targets`: a `required` family, any
    /// family while a cheated bomb is offered or outstanding); the facings the route plays the recorder with
    /// (`GameCompletion::recorder_facings`, round 26); its `clips:` switch and the run-time one (the CLIP kind), and
    /// the wraps `objective` vetoes.  Recomputed every step: the 10th kill, the bomb count and the cheat ledger's
    /// grant change within a room.
    fn update_disabled_kinds(&mut self, objective: &zelda::objectives::Objective) {
        let state = self.session.state().clone();
        let map = self.session.game_map().clone();
        let rupees = self.objectives.as_ref().map_or(0, GameCompletion::rupee_reserve);
        let wall_next = wall_is_next(objective, &state, &self.config.reward);
        let (items, reserve) =
            self.config.items.for_room(&map, self.objectives.as_ref(), &self.cheats, &state, wall_next);
        // 2.0.4.0's clock rule: every lying clock fenced while taking one could strand the fight.
        let fence = crate::objective::walk_fence(&state, objective);
        let fenced = crate::objective::fenced_clocks(&state, fence);
        let mut rules = items.mask_rules(&map, &state, reserve, rupees, &fenced);
        let mut kinds: Vec<zelda::ActionKind> = rules.iter().map(|&(kind, _)| kind).collect();
        // Round 29: a route step may put the sword away (`sword: false`, 9:0x06's old man); 2.0.2.0 the arrows
        // (`arrows: false`, 8:0x4c).
        if self.objectives.as_ref().is_some_and(|gc| !gc.step_sword(&state)) {
            kinds.extend([zelda::ActionKind::Sword, zelda::ActionKind::Beams]);
            rules.extend([(zelda::ActionKind::Sword, "sword-off"), (zelda::ActionKind::Beams, "sword-off")]);
        }
        if self.objectives.as_ref().is_some_and(|gc| !gc.step_arrows(&state)) {
            kinds.push(zelda::ActionKind::Arrow);
            rules.push((zelda::ActionKind::Arrow, "arrows-off"));
        }
        self.session.set_disabled_kinds(&kinds);
        self.session.set_on_demand(items.on_demand);
        let granted = self.cheats.granted(CheatItem::Bombs);
        let targets = items.bomb_targets(&map, &state, Some(objective), reserve, granted);
        // Round 40 (Darknut40's switched-off proposal, `items.bomb_catch`): a weapon bomb only where it catches enough.
        let catch = items.bomb_catch_in(&map, &state, targets.is_some());
        self.session.set_bomb_targets(targets.as_deref());
        self.session.set_bomb_catch(catch);
        let facings = self.objectives.as_ref().map(|gc| gc.recorder_facings(self.session.state()));
        self.session.set_recorder_facings(facings);
        let warp = self.objectives.as_ref().and_then(|gc| gc.warp(self.session.state()));
        self.session.set_warp(warp);
        // GanonScout (Dec 8): the opening walk-stab of the route's `macros:`, and `obs.ganon_masked` for the executor's
        // `enemy-near`.
        self.session.set_ganon_opening(self.objectives.as_ref().is_some_and(|gc| gc.ganon_opening()));
        self.session.set_ganon_masked(self.config.obs.ganon_masked);
        // Round 27: ARROW's facings by the route (N under a Gohma) and the doorways MOVE keeps out of.
        let arrows = self.objectives.as_ref().and_then(|gc| gc.arrow_facings(self.session.state()));
        self.session.set_arrow_facings(arrows);
        // Round 28: CANDLE's facings by the route (on the overworld only at the tree a step burns).
        let candle = self.objectives.as_ref().and_then(|gc| gc.candle_facings(self.session.state()));
        self.session.set_candle_facings(candle);
        let doorways = zelda::objectives::doorways_kept_out(self.session.game_map(), self.session.state(), objective);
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
            rules.push((zelda::ActionKind::Bomb, "bomb-catch"));
        }
        self.mask_rules = rules;
        self.session.set_clips(self.config.clips.enabled);
        self.session.set_split_swings(self.config.items.split_swing);
        self.session.set_wand_forms(self.config.items.wand);
        // The switch in force: a switch off waits while Link stands stranded without the skips (round 24).
        let allowed = self.objectives.as_ref().map_or(self.clips_allowed, GameCompletion::clips_allowed);
        self.session.set_clips_allowed(allowed);
        let vetoed = if self.session.clips_effective() {
            zelda::objectives::wraps_into_wrong_exits(self.session.game_map(), self.session.state(), objective)
        } else {
            Vec::new()
        };
        self.session.set_vetoed_wraps(&vetoed);
        self.builder.bomb_reserve = reserve;
        self.builder.rupee_reserve = rupees;
    }

    /// Starts an episode from the session's state (loaded or restored).
    fn begin_episode(&mut self, name: String) -> Result<(Observation, StepInfo), EnvError> {
        self.session.set_map(self.data.map.route_map(&self.route));
        let mut gc = GameCompletion::new(self.session.game_map().clone(), &self.route, self.route_step)
            .map_err(|e| EnvError::Config(crate::ConfigError(e)))?;
        gc.set_clips(self.config.clips.enabled);
        gc.set_wrap_ways(self.config.clips.wrap_ways);
        gc.set_keep_fairy(self.config.reward.keep_fairy);
        gc.set_push_trip(self.config.reward.push_trip);
        gc.set_clips_allowed(self.clips_allowed);
        self.pending_clips = None;
        // The cheated items (a key, a shop's rupees the room needs) are in the state everything below starts from.
        let state = &self.cheats.begin(&mut self.session, &gc);
        gc.set_cheated_bombs(self.cheats.outstanding(CheatItem::Bombs));
        if let Some((bombs, taken)) = self.curriculum_entry {
            gc.set_start_entry(bombs, taken);
        }
        let attached = attach(
            &mut gc,
            None,
            state,
            &self.config.reward,
            needs_wavefront(&self.config),
        );
        self.objectives = Some(gc);
        self.update_disabled_kinds(&attached.objective);
        let step = self.route_step.and_then(|i| self.data.map.routes.get(&self.route)?.get(i));
        (self.episode_target, self.episode_entry) = match step {
            Some(s) => (s.exit.clone(), s.entry.clone()),
            None => ("-".into(), "-".into()),
        };
        if self.critic.pays_by_damage() != self.config.pays_by_damage(state) {
            self.critic = GameplayCritic::for_state(&self.config, state)?;
            self.session.set_count_by_damage(self.critic.pays_by_damage());
        }
        self.critic.clear();
        self.critic.began_under_clock = state.holds_clock();
        self.end_conditions.clear();
        self.start_health = state.health();
        self.hearts.reset(&HeartView::of(state));
        self.decision = None;
        if let Some(visits) = &mut self.visits {
            visits.reset(&natural_visit_view(&self.cheats, state));
        }
        self.linger
            .reset(&LingerState::of(state, &attached.objective), || {
                linger_wavefront(state, &attached.objective, attached.wavefront.clone())
            });
        let reward = &self.config.reward;
        let at = AimlessState::of_cellar(
            state,
            &attached.objective,
            pulled(reward, &attached.objective, state),
            reward.cellar_keese,
        );
        self.aimless.reset(&at, || linger_wavefront(state, &attached.objective, None));
        self.aimless_at = Some(at);
        self.episode_aimless = AimlessSummary::default();
        self.blocks = 0;
        self.boss = BossTransitions::default();
        self.bomb_stats = BombStats::default();
        self.spoil_aid = SpoilAidStats::default();
        self.spoil_open = None;
        self.bomb_audit = BombAudit::default();
        self.clip_stats = ClipStats::default();
        self.episode_steps = 0;
        self.episode_frames = 0;
        self.episode_hits = 0;
        self.reward_total = 0.0;
        self.episode_rewards.clear();
        self.done = false;
        let seen = observed(&attached, state, self.config.obs.ganon_masked);
        let obs = self.builder.reset(state, &seen.objective, seen.wavefront.as_deref(), self.session.mask());
        // The observation's memory goes with the watch into whatever state is saved from here (E1).
        self.session.set_last_seen(self.builder.last_seen());
        self.attached = Some(attached);
        let mut info = self.info(state);
        info.start_state = Some(name.clone());
        info.clips_fixed = self.clips_fixed;
        self.episode_state = name;
        Ok((obs, info))
    }

    /// Executes `(kind, direction, duration)` head indices (heads that don't apply are ignored).
    pub fn step_indices(&mut self, indices: [usize; 3]) -> Result<StepResult, EnvError> {
        let action = Action::from_indices(indices[0], indices[1], indices[2])
            .map_err(|e| EnvError::InvalidAction(e.0))?;
        self.step(action)
    }

    pub fn step(&mut self, action: Action) -> Result<StepResult, EnvError> {
        self.step_as(action, false)
    }

    /// An exact checkpoint of the episode in progress, for [`SpecialistEnv::load`].
    pub fn save(&self) -> EnvSnapshot<N::State> {
        EnvSnapshot {
            session: self.session.checkpoint(),
            linger: self.linger.clone(),
            hearts: self.hearts.clone(),
            cheats: self.cheats.clone(),
            critic: self.critic.clone(),
            end_conditions: self.end_conditions.clone(),
            builder: self.builder.clone(),
            objectives: self.objectives.clone(),
            attached: self.attached.clone(),
            done: self.done,
            blocks: self.blocks,
            boss: self.boss,
            bomb_stats: self.bomb_stats,
            spoil_aid: self.spoil_aid,
            bomb_audit: self.bomb_audit.clone(),
            clip_stats: self.clip_stats,
            clips_allowed: self.clips_allowed,
            pending_clips: self.pending_clips,
            episode_steps: self.episode_steps,
            episode_frames: self.episode_frames,
            episode_hits: self.episode_hits,
            reward_total: self.reward_total,
            episode_rewards: self.episode_rewards.clone(),
            aimless: self.aimless.clone(),
            aimless_at: self.aimless_at.clone(),
            episode_aimless: self.episode_aimless,
            left_with: self.left_with,
        }
    }

    /// Returns to `snapshot` exactly (same episode, no side effects): the next `step` is the step that would have
    /// followed `save`.
    pub fn load(&mut self, snapshot: &EnvSnapshot<N::State>) {
        self.session.resume(&snapshot.session);
        self.linger.clone_from(&snapshot.linger);
        self.hearts.clone_from(&snapshot.hearts);
        self.cheats.clone_from(&snapshot.cheats);
        self.critic.clone_from(&snapshot.critic);
        self.session.set_count_by_damage(self.critic.pays_by_damage());
        self.end_conditions.clone_from(&snapshot.end_conditions);
        self.builder.clone_from(&snapshot.builder);
        self.objectives.clone_from(&snapshot.objectives);
        self.attached.clone_from(&snapshot.attached);
        self.done = snapshot.done;
        self.blocks = snapshot.blocks;
        self.boss = snapshot.boss;
        self.bomb_stats = snapshot.bomb_stats;
        self.spoil_aid = snapshot.spoil_aid;
        self.bomb_audit.clone_from(&snapshot.bomb_audit);
        self.clip_stats = snapshot.clip_stats;
        self.clips_allowed = snapshot.clips_allowed;
        self.pending_clips = snapshot.pending_clips;
        self.episode_steps = snapshot.episode_steps;
        self.episode_frames = snapshot.episode_frames;
        self.episode_hits = snapshot.episode_hits;
        self.reward_total = snapshot.reward_total;
        self.episode_rewards.clone_from(&snapshot.episode_rewards);
        self.aimless.clone_from(&snapshot.aimless);
        self.aimless_at.clone_from(&snapshot.aimless_at);
        self.episode_aimless = snapshot.episode_aimless;
        self.left_with = snapshot.left_with;
        // The disabled kinds depend on the state (the 10th kill, the bomb count) and aren't in the session snapshot.
        if let Some(attached) = self.attached.take() {
            self.update_disabled_kinds(&attached.objective);
            self.attached = Some(attached);
        }
    }

    /// Whether the episode's swings are paid by their damage ([`SpecialistConfig::pays_by_damage`]).
    pub fn pays_by_damage(&self) -> bool {
        self.critic.pays_by_damage()
    }

    /// Simulation mode for search (`Session::set_simulating`): no rendering, frame sink or pre-entry capture.
    pub fn set_simulating(&mut self, on: bool) {
        self.session.set_simulating(on);
    }

    /// Writes a natural RNG state (`zelda::rng`), its phase drawn from a generator seeded with `key` alone (a
    /// search future), never the env's own.  It is no episode start: the session's `rng_phase` stays.
    pub fn perturb_rng(&mut self, key: u64) {
        let phase = zelda::rng::draw_phase(&mut ChaCha8Rng::seed_from_u64(key));
        zelda::rng::write(self.session.nes_mut(), phase);
        self.session.apply_ram(&[]);
    }

    /// `step` without side effects outside the episode (search): the same rewards, endings and observation, but
    /// no curriculum or start-state pool record or room visits. Undo it with [`SpecialistEnv::load`].
    pub fn simulate(&mut self, action: Action) -> Result<StepResult, EnvError> {
        self.step_as(action, true)
    }

    fn step_as(&mut self, action: Action, sim: bool) -> Result<StepResult, EnvError> {
        if self.done {
            return Err(EnvError::EpisodeFinished);
        }
        if self.strict_actions && !self.session.mask().is_allowed(&action) {
            return Err(EnvError::InvalidAction(format!(
                "{action} is masked; legal: {}",
                self.session.mask()
            )));
        }
        let change = self.session.act(action)?;
        self.finish_step(action, change, sim)
    }

    /// A step played by hand (reward play, `docs/reward-play.md`): the frames since `Session::begin_played` closed as
    /// `action` with `result` (`Session::close_played`) and scored as [`SpecialistEnv::step`] scores an action's
    /// [`zelda::Change`], by the same code. The mask is not asked: a person may take what the network can't.
    pub fn step_played(&mut self, action: Action, result: zelda::OptionResult) -> Result<StepResult, EnvError> {
        if self.done {
            return Err(EnvError::EpisodeFinished);
        }
        let change = self.session.close_played(action, result)?;
        self.finish_step(action, change, false)
    }

    /// Everything [`SpecialistEnv::step`] does after the session played the action: the cheated items, the route,
    /// linger, the aimless score, the critic and the terms outside it, the look-ahead's prices, the episode's
    /// bookkeeping and the observation.
    fn finish_step(&mut self, action: Action, change: zelda::Change, sim: bool) -> Result<StepResult, EnvError> {
        if let Some(on) = self.pending_clips.take() {
            self.apply_clips_allowed(on);
        }
        // The cheated items' state carries on (mask, observation); `change` keeps what the action did.
        let (cheats, state) = self.cheats.after_action(
            &mut self.session,
            self.objectives.as_ref().expect("episode started"),
            &change,
        );
        let state = self.arm_bomb_drop()?.unwrap_or(state);
        // A simulated step leaves the plant alone: `load` would not undo it.
        let state = if sim { state } else { self.plant_clock().unwrap_or(state) };
        self.left_with = cheats.left_with;
        let taken = self.hearts.taken;
        self.hearts.follow(&HeartView::of(&state), &change);
        let prev = self.attached.take().expect("episode started");
        let route_step = self.objectives.as_ref().and_then(GameCompletion::step);
        // The route's bag tests count Link's own bombs: the ledger's grants left out (round 40).
        self.objectives.as_mut().expect("episode started").set_cheated_bombs(self.cheats.outstanding(CheatItem::Bombs));
        let curr = attach(
            self.objectives.as_mut().expect("episode started"),
            Some(&change.previous),
            &state,
            &self.config.reward,
            needs_wavefront(&self.config),
        );
        // A route step's grant on reaching it (routes.yaml `grant:`): the state carries on with it.
        let state = self
            .cheats
            .follow_route(&mut self.session, self.objectives.as_ref().expect("episode started"))
            .unwrap_or(state);
        self.update_disabled_kinds(&curr.objective);
        self.linger.update(
            &LingerState::of(&change.previous, &prev.objective),
            &LingerState::of(&state, &curr.objective),
            &LingerStep::of(&change),
            self.hearts.taken - taken,
            || linger_wavefront(&state, &curr.objective, curr.wavefront.clone()),
        );
        // The aimless score (round 38) follows real steps only: a simulated one is undone by `load`.
        let mut aimless = AimlessDecision::default();
        if !sim {
            let reward = &self.config.reward;
            let pull = pulled(reward, &curr.objective, &state);
            let at = AimlessState::of_cellar(&state, &curr.objective, pull, reward.cellar_keese);
            if let Some(prev_at) = self.aimless_at.replace(at) {
                let at = self.aimless_at.as_ref().expect("just set");
                aimless = self.aimless.update(&prev_at, at, &AimlessStep::of(&change), false, || {
                    linger_wavefront(&state, &curr.objective, None)
                });
            }
        }
        self.blocks += change.blocks() as u32;
        let boss = BossTransitions::of(&change);
        self.boss += boss;
        self.bomb_stats.update(&change);
        let walls = self.route_walls();
        self.bomb_audit.update(&change, self.episode_steps as u32, &walls);
        self.clip_stats.update(&change);
        let scale = self.shaping.as_ref().map_or(self.config.reward.shaping_scale, ShapingDial::get);
        let gc = self.objectives.as_ref().expect("episode started");
        let heart = HeartContext {
            values: self.data.heart_values_for(&self.config, gc.route()),
            step: route_step,
            next: gc.step(),
            clips: gc.clips_allowed(),
        };
        // 2.0.3.0: the trackers as they were before the step, to price the look-ahead's predictions it records.
        let before = (!change.credit.predictions.is_empty()).then(|| (self.critic.clone(), self.end_conditions.clone()));
        let Scored { mut rewards, ending, outcome, terminated, truncated } = score_step(
            &self.config,
            &mut self.critic,
            &mut self.end_conditions,
            &Critique {
                change: &change,
                map: self.session.game_map(),
                prev_objective: &prev.objective,
                objective: &curr.objective,
                prev_wavefront: prev.wavefront.as_deref(),
                wavefront: curr.wavefront.as_deref(),
                quiet_steps: self.linger.tail_steps(),
            },
            scale,
            self.session.steps,
            &state,
            &heart,
        )?;
        let config = &self.config;
        let fights = |o: &zelda::objectives::Objective| o.kind == zelda::objectives::ObjectiveKind::Fight;
        // The terms of the step outside the critic, for `change` (again for a look-ahead's price, below).
        let extras = |change: &zelda::Change, rewards: &mut crate::rewards::StepRewards| {
            // `penalty-aimless` (round 38, default off): a calm decision's rise of its stretch's waste
            // (`zelda::aimless::AimlessDecision::waste_frames`), per frame, scaled like the other shaping terms.
            if config.reward.aimless_penalty > 0.0 && aimless.waste_frames > 0.0 {
                let value = config.reward.aimless_penalty * f64::from(aimless.waste_frames) * scale;
                rewards.add(Outcome::penalty("penalty-aimless", -value));
            }
            // `penalty-chase` (round 40, Darknut40's switched-off proposal, default off): the step's frames when it
            // ends with some Darknut set to reverse onto Link at its next grid point (`zelda::darknut_rules::chasing`).
            if config.reward.chase_penalty > 0.0 && !change.entered_room() && zelda::darknut_rules::chasing(&state) {
                let value = config.reward.chase_penalty * f64::from(change.frames) * scale;
                rewards.add(Outcome::penalty("penalty-chase", -value));
            }
            // `penalty-exposed-attack` (round 40, "The Goriya teacher", default off): a decision that drops the shield
            // with a shot near and no monster near or aimed at (`zelda::exposed`), read from the state it was made in,
            // a shot aimed the way it left (`zelda::beams::shot_direction`: a split's turn that never landed sent it back).
            if config.reward.exposed_attack_penalty > 0.0
                && zelda::exposed::exposed(&change.previous, change.action.kind, zelda::beams::shot_direction(change))
            {
                let value = config.reward.exposed_attack_penalty * scale;
                rewards.add(Outcome::penalty("penalty-exposed-attack", -value));
            }
            // `reward.clump_spot` (Clump58, round40.md §7e, default off): fighting Darknuts from the clump spot.
            crate::rewards::add_clump_spot(
                &config.reward.clump_spot,
                change,
                &state,
                (fights(&prev.objective), fights(&curr.objective)),
                scale,
                rewards,
            );
            // `reward.wall_bomb_kill` (2.0.3.0, docs/experiments/wall-fights.md, default off): the kills of the bomb
            // laid at the wall the route leaves the room through.
            if config.reward.wall_bomb_kill > 0.0 {
                let laid = gc.wall_event(&change.previous, &change.state).laid;
                crate::rewards::add_wall_bomb_kill(config.reward.wall_bomb_kill, change, laid, scale, rewards);
            }
        };
        extras(&change, &mut rewards);
        // 2.0.3.0 (the owner, Dec 4, "Look-ahead settled when the weapon ends"): what this step was paid for each
        // prediction it recorded, kept by the critic to take back what doesn't land (`rewards::price_predictions`).
        // A step that ends the episode settles nothing later.
        if let Some((critic, ends)) = before
            && ending.is_none()
        {
            let (map, quiet_steps, steps) = (self.session.game_map(), self.linger.tail_steps(), self.session.steps);
            let prices = crate::rewards::price_predictions(&change, rewards.value(), scale, |without| {
                let (mut critic, mut ends) = (critic.clone(), ends.clone());
                let critique = Critique {
                    change: without,
                    map,
                    prev_objective: &prev.objective,
                    objective: &curr.objective,
                    prev_wavefront: prev.wavefront.as_deref(),
                    wavefront: curr.wavefront.as_deref(),
                    quiet_steps,
                };
                let mut scored = score_step(config, &mut critic, &mut ends, &critique, scale, steps, &state, &heart)?;
                extras(without, &mut scored.rewards);
                Ok(scored.rewards.value())
            })?;
            self.critic.set_prices(prices);
        }

        self.episode_steps += 1;
        self.episode_frames += (change.frames + change.menu_frames) as u64;
        self.episode_hits += u32::from(change.health_lost > 0.0);
        let mut terminal = None;
        if let (Some(ending), Some(outcome)) = (ending, outcome) {
            self.hearts.finish(Some(&HeartView::of(&state)));
            let curriculum = match &self.curriculum_tag {
                _ if sim => None,
                Some(tag) => Some(
                    self.curriculum
                        .as_ref()
                        .expect("curriculum episode")
                        .lock()
                        .record(tag, outcome == SUCCESS)?,
                ),
                None => {
                    if let Some(pool) = &mut self.pool {
                        pool.record(
                            &self.episode_state,
                            outcome == SUCCESS,
                            state.health() < self.start_health,
                        );
                    }
                    None
                }
            };
            self.done = true;
            terminal = Some(TerminalInfo {
                bootstrap_truncation: truncated && matches!(ending.as_str(), NO_ROOM_PROGRESS | NO_DAMAGE),
                ending,
                outcome,
                start_state: state_label(&self.episode_state).to_owned(),
                harvested: self.pool.as_ref().is_some_and(|p| p.is_harvested(&self.episode_state)),
                route_layout: self.episode_layout,
                start_health: self.start_health,
                hearts: self.hearts.summary(),
                linger: self.linger.summary(),
                linger_room: self.linger.start_room,
                blocks: self.blocks,
                bombs_used: self.cheats.used.bombs,
                bomb_stats: self.bomb_stats,
                spoil_aid: self.spoil_aid,
                cheated: self.cheats.cheated,
                returned: self.cheats.returned,
                boss: self.boss,
                clip_stats: self.clip_stats,
                target: self.episode_target.clone(),
                entry: self.episode_entry.clone(),
                curriculum,
                episode_steps: 0,
                episode_frames: 0,
                hits: 0,
                aimless: AimlessSummary::default(),
                reward_total: 0.0,
                episode_rewards: IndexMap::new(),
            });
        }
        if !sim && terminal.is_some() {
            self.aimless.close();
        }
        if !sim && let Some(visits) = &mut self.visits {
            let end = terminal.as_ref().map_or(VisitEnd::Continue, |t| visit_end(&t.ending, t.outcome));
            let mut step = VisitStep::of(&change);
            step.bombs_used = cheats.used.bombs;
            step.bombs.update(&change);
            step.beams.update(&change);
            step.cheated = cheats.cheated;
            step.boss_stuns = boss.stuns;
            step.boss_eats = boss.eats;
            step.decision = self.decision.take();
            step.aimless = self.aimless.summary();
            visits.update(&natural_visit_view(&self.cheats, &state), &step, end);
        }
        // A new room is a new visit of the aimless score (a maze loop goes on, as the visit does).
        if !sim && terminal.is_none() && state.full_location() != change.previous.full_location() {
            self.episode_aimless += self.aimless.summary();
            let at = self.aimless_at.take().expect("set by this step");
            self.aimless.reset(&at, || linger_wavefront(&state, &curr.objective, None));
            self.aimless_at = Some(at);
        }
        let reward = rewards.value();
        self.reward_total += reward;
        for (name, value) in rewards.terms() {
            *self.episode_rewards.entry(name).or_insert(0.0) += value;
        }
        if let Some(t) = &mut terminal {
            t.episode_steps = self.episode_steps;
            t.episode_frames = self.episode_frames;
            t.hits = self.episode_hits;
            t.reward_total = self.reward_total;
            t.aimless = self.episode_aimless;
            t.aimless += self.aimless.summary();
            t.episode_rewards = self.episode_rewards.clone();
        }

        let seen = observed(&curr, &state, self.config.obs.ganon_masked);
        let obs =
            self.builder.build(&change, &state, &seen.objective, seen.wavefront.as_deref(), self.session.mask());
        self.session.set_last_seen(self.builder.last_seen());
        self.attached = Some(curr);
        let mut info = self.info(&state);
        info.frames = change.frames;
        info.menu_frames = change.menu_frames;
        info.health_lost = change.health_lost;
        info.hits = change.observed.hits() as u32;
        info.blocked = change.bubble_touched();
        info.beam_lined = if sim || change.entered_room() {
            0
        } else {
            zelda::beams::lined_up(&change.previous).into_iter().fold(0, |m, d| m | d as u8)
        };
        info.aimless = aimless;
        info.interrupt = change.interrupt;
        info.action = Some(action);
        info.rewards = rewards.terms().collect();
        info.terminal = terminal;
        Ok(StepResult {
            obs,
            reward,
            terminated,
            truncated,
            info,
        })
    }

    fn info(&self, state: &GameView) -> StepInfo {
        StepInfo {
            frames: 0,
            menu_frames: 0,
            interrupt: None,
            action: None,
            rewards: Vec::new(),
            health_lost: 0.0,
            hits: 0,
            blocked: false,
            beam_lined: 0,
            aimless: AimlessDecision::default(),
            // full_location: an underworld cellar is a sub-room like a cave (`1:0x7f:cave`), as in the visits.
            room: {
                let l = state.full_location();
                (l.level, l.value, l.in_cave)
            },
            health: state.health(),
            max_health: state.max_health(),
            steps: self.session.steps,
            total_frames: self.session.total_frames,
            specialist: self.specialist.clone(),
            route: self.route.clone(),
            start_state: None,
            clips_allowed: self.clips_allowed,
            clips_fixed: None,
            cheated: self.cheats.cheated,
            terminal: None,
        }
    }
}

/// The spoil aid's verdict at one decision ([`SpecialistEnv::spoil_vetoes`]): bit `i` of `vetoed` is
/// `spoil_aid_actions()[i]` would spoil a live weapon bomb; of `judged`, it was offered and played; `frames`, what the
/// windows emulated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpoilVetoes {
    pub vetoed: u32,
    pub judged: u32,
    pub frames: u32,
}

/// The decision [`SpecialistEnv::spoil_candidates`] opened: its step, the live weapon bombs ((laying step, slot)) and,
/// once a candidate spoils, the WAIT 8 window's ends.
#[derive(Clone, Debug)]
struct SpoilOpen {
    step: u32,
    live: Vec<(u32, u8)>,
    base: Option<Vec<zelda::bomb_check::BombEnd>>,
}

/// The spoil aid's count in an episode (a teacher aid: `docs/spoil-aid.md`): decisions it judged, those with a veto,
/// those whose draw it replaced (by what took the swing's place: a MOVE, a WAIT, anything else), and the frames its
/// windows emulated. The episode's info carries it as `spoil_aid` where it judged something.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpoilAidStats {
    pub judged: u32,
    pub vetoed: u32,
    pub replaced: u32,
    pub instead_move: u32,
    pub instead_wait: u32,
    pub instead_other: u32,
    pub frames: u64,
}

impl SpoilAidStats {
    pub fn json(&self) -> Value {
        json!({"judged": self.judged, "vetoed": self.vetoed, "replaced": self.replaced,
               "instead_move": self.instead_move, "instead_wait": self.instead_wait,
               "instead_other": self.instead_other, "frames": self.frames})
    }
}

/// The spoil aid's candidates, in the order of [`SpoilVetoes`]' bits: every swing whose touch `Credit::swung` records
/// (the blade, a shot, an arrow): SWORD and BEAMS, plain then SPLIT, and ARROW, each N, S, W, E.
pub fn spoil_aid_actions() -> Vec<Action> {
    use zelda::{ActionKind, Direction, Form};
    let ways = [Direction::N, Direction::S, Direction::W, Direction::E];
    let mut out = Vec::with_capacity(20);
    for kind in [ActionKind::Sword, ActionKind::Beams] {
        for form in [Form::Plain, Form::Split] {
            for &way in &ways {
                out.push(Action::new(kind, way, 0).and_then(|a| a.with_form(form)).expect("a swing"));
            }
        }
    }
    for &way in &ways {
        out.push(Action::new(ActionKind::Arrow, way, 0).expect("an arrow"));
    }
    out
}

/// The spoil check's window at most (`SpecialistEnv::check_spoil`): a swing (13 frames) and a bomb's fuse, blast and
/// clouds from its laying (`$30 + $18 + $0C`, asm:Bomb_StateTimes), with room to spare.
pub const SPOIL_WINDOW_FRAMES: u32 = 160;

/// `first` played from the session's state, then WAIT 8 steps until every bomb of `live` ((laying step, slot)) has
/// ended in a copy of `audit`, at most [`SPOIL_WINDOW_FRAMES`], room left or Link dead, and undone: those bombs' ends
/// and the frames played. None when `first` can't be played.
fn bomb_window<N: Nes>(
    session: &mut Session<N>,
    audit: &BombAudit,
    walls: &zelda::bomb_check::RouteWalls,
    step: u32,
    live: &[(u32, u8)],
    first: Action,
) -> Option<(Vec<zelda::bomb_check::BombEnd>, u32)> {
    swing_window(session, audit, walls, step, live, first).map(|(ended, frames, _)| (ended, frames))
}

/// [`bomb_window`], and whether `first`'s own step carries the reward's swing-step charge on a weapon bomb (a
/// [`zelda::ledger::EarlySpoil`] not at a wall, `Change::relook`: a target the bomb would have caught with no swing
/// and now misses; `docs/bomb-proximity.md` §8.2). The window plays under `LookAhead::All` (`Session::try_steps`), so
/// the charge is judged in evaluation envs too.
fn swing_window<N: Nes>(
    session: &mut Session<N>,
    audit: &BombAudit,
    walls: &zelda::bomb_check::RouteWalls,
    step: u32,
    live: &[(u32, u8)],
    first: Action,
) -> Option<(Vec<zelda::bomb_check::BombEnd>, u32, bool)> {
    let mut audit = audit.clone();
    let base = audit.ended.len();
    let (mut n, mut frames, mut charged) = (step, 0u32, false);
    let wait = Action::parse("WAIT 8").expect("WAIT 8");
    session
        .try_steps(first, wait, SPOIL_WINDOW_FRAMES, |c| {
            if n == step {
                charged = c.credit.spoiled.iter().any(|s| !s.wall);
            }
            audit.update(c, n, walls);
            n += 1;
            frames += c.frames + c.menu_frames;
            !c.entered_room() && !c.state.game_over() && audit.pending().iter().any(|b| live.contains(b))
        })
        .ok()?;
    let ended = audit.ended[base..].iter().filter(|e| live.contains(&(e.laid, e.slot))).cloned().collect();
    Some((ended, frames, charged))
}

/// The visit tracker's view of `state` with Link's natural keys (a cheated key is no key gained).
fn natural_visit_view(cheats: &CheatLedger, state: &GameView) -> VisitView {
    VisitView {
        keys: cheats.natural(CheatItem::Keys, state),
        ..VisitView::of(state)
    }
}

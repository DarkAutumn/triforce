//! Zelda envs in a pool: adapters from `env::SpecialistEnv` and `env::ChainEnv` to [`crate::PoolEnv`], generic over
//! `zelda::Nes` (zcore in production, wrappers over it in tests).
//!
//! - [`TrainEnv`]: one specialist's training episodes (pool/curriculum start states).
//! - [`EvalEnv`]: evaluation episodes from a shared [`Jobs`](crate::Jobs) list of (start state, seed); reports an
//!   [`EvalRecord`] per episode.
//! - [`ChainRunEnv`]: chain runs from a shared list of seeds; each row's `policy` is the acting specialist's index
//!   in the env's policy list; reports each [`RunResult`].
//! - [`TaskEnv`]: any of the three, so one pool type serves every task.
//!
//! Rows: actions are `[kind, direction, duration]` head indices ([`ZeldaAction`]); observations follow
//! `env::OBS_SPEC` ([`obs_layout`], [`write_observation`]; the action mask is the `action_mask` key); `interrupt` is
//! [`interrupt_code`]. Each env runs on a [`PoolNes`] (render gating and replay recording); its session renders
//! every real frame and publishes rendered frames through the pool's [`EnvControl`](crate::EnvControl) with an
//! [`RgbFn`], then paces.

mod actor;
mod envs;
mod external;
mod nes;
pub mod reward_play;
mod search;
mod thinking;

pub use actor::{ActorScratch, PolicyActor};
pub use external::{ExternalQueue, HybridActor, HybridScratch, ModelLease, Net, Request, Taken};
pub use envs::{ChainRunEnv, ClipsSwitch, EvalEnv, EvalJob, PoolChainEnv, PoolSpecialistEnv, TaskEnv, TrainEnv, room_number};
pub use nes::{Origin, PoolNes, PoolState, PoolStore, RgbFn};
pub use search::{GumbelSearch, SearchConfig, SearchScratch};

use crate::layout::{Dtype, KeySpec, ObsLayout, ObsRow};
use env::chain::RunResult;
use env::observation::{GRID_COLS, OBS_SPEC, Observation};
use env::wand_obs::WAND_OBS_SPEC;
use env::specialist_env::{StepInfo, bombs_json, cheated_json, clips_json, decisions_json, hearts_json, linger_json};
use serde_json::{Value, json};
use std::sync::Arc;
use zelda::bombs::BombStats;
use zelda::clips::ClipStats;
use zelda::cheats::ItemCounts;
use zelda::executor::Interrupt;
use zelda::hearts::HeartSummary;
use zelda::linger::LingerSummary;
use zelda::visits::{ITEM_KINDS, RoomVisit};

/// `[kind, direction, duration]` head indices (`Action::from_indices`; heads that don't apply are ignored).
pub type ZeldaAction = [i64; 3];

/// Column indices of the `OBS_SPEC` keys.
pub const ROOM_ID: usize = 0;
pub const ROOM_STATE: usize = 1;
pub const LINK: usize = 2;
pub const ENTITY_TYPES: usize = 3;
pub const ENTITY_FEATURES: usize = 4;
pub const GRID: usize = 5;
pub const HISTORY: usize = 6;
pub const OBJECTIVE: usize = 7;
pub const TARGET: usize = 8;
pub const ACTION_MASK: usize = 9;
/// Schema 7's per-entity keys, after the action mask so no earlier column moves.
pub const ENTITY_REL: usize = 10;
pub const ENTITY_CONTACT: usize = 11;
/// Schema 8's per-entity key, after them.
pub const ENTITY_THREAT: usize = 12;
/// Schema 9's keys, after it.
pub const CHASE: usize = 13;
pub const ENTITY_CHASE: usize = 14;
/// Schema 10's per-entity key, after them.
pub const ENTITY_SHOOTER: usize = 15;
/// Schema 11's per-entity key, after it.
pub const ENTITY_WIZZROBE: usize = 16;
/// Schema 15's two, in the layout of a task with `items: {wand}` alone ([`obs_layout`]).
pub const WAND: usize = 17;
pub const ENTITY_WAND: usize = 18;

/// The observation layout of `env::OBS_SPEC` (schema v2), and with `wand` the wand's two keys after it
/// (`env::wand_obs::WAND_OBS_SPEC`).
pub fn obs_layout(wand: bool) -> ObsLayout {
    ObsLayout::new(
        OBS_SPEC
            .iter()
            .chain(if wand { &WAND_OBS_SPEC[..] } else { &[] })
            .map(|k| {
                let dtype = Dtype::from_numpy(k.dtype).expect("OBS_SPEC dtype");
                KeySpec::new(k.key, k.shape, dtype)
            })
            .collect(),
    )
}

/// Writes every key of `obs` (the tile grid widens to int64) into a row of its layout: [`obs_layout`] with the wand's
/// keys where `obs` has them.
pub fn write_observation(obs: &Observation, row: &mut ObsRow<'_>) {
    row.i64(ROOM_ID)[0] = obs.room_id;
    row.f32(ROOM_STATE).copy_from_slice(&obs.room_state);
    row.f32(LINK).copy_from_slice(&obs.link);
    row.i64(ENTITY_TYPES).copy_from_slice(&obs.entity_types);
    row.f32(ENTITY_FEATURES)
        .copy_from_slice(obs.entity_features.as_flattened());
    let (grid, _) = row.i64(GRID).as_chunks_mut::<GRID_COLS>();
    for (dst, src) in grid.iter_mut().zip(&obs.grid) {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s as i64;
        }
    }
    row.f32(HISTORY).copy_from_slice(&obs.history);
    row.f32(OBJECTIVE).copy_from_slice(&obs.objective);
    row.f32(TARGET).copy_from_slice(&obs.target);
    row.bool(ACTION_MASK).copy_from_slice(&obs.action_mask);
    row.f32(ENTITY_REL).copy_from_slice(obs.entity_rel.as_flattened());
    row.f32(ENTITY_CONTACT).copy_from_slice(obs.entity_contact.as_flattened());
    row.f32(ENTITY_THREAT).copy_from_slice(obs.entity_threat.as_flattened());
    row.f32(CHASE).copy_from_slice(&obs.chase);
    row.f32(ENTITY_CHASE).copy_from_slice(obs.entity_chase.as_flattened());
    row.f32(ENTITY_SHOOTER).copy_from_slice(obs.entity_shooter.as_flattened());
    row.f32(ENTITY_WIZZROBE).copy_from_slice(obs.entity_wizzrobe.as_flattened());
    if let Some(w) = &obs.wand {
        row.f32(WAND).copy_from_slice(&w.wand);
        row.f32(ENTITY_WAND).copy_from_slice(w.entity_wand.as_flattened());
    }
}

/// Names of the interrupt codes: index 0 is no interrupt, `1 + i` is `Interrupt::ALL[i]`.
pub const INTERRUPT_NAMES: [&str; 9] = [
    "none",
    "damage",
    "spawn",
    "enemy-near",
    "transition",
    "item",
    "door",
    "wall",
    "game-over",
];

pub fn interrupt_code(interrupt: Option<Interrupt>) -> i64 {
    interrupt.map_or(0, |i| 1 + i.index() as i64)
}

/// The acting specialist, room or health changed (`play_grid` 'room' message; the env id comes with the event).
#[derive(Clone, Debug, PartialEq)]
pub struct RoomEvent {
    pub specialist: Arc<str>,
    pub level: u8,
    pub room: u8,
    /// In an overworld cave or an underworld cellar.
    pub in_cave: bool,
    /// Rooms entered so far in the episode or run, this one included (a cave or cellar counts as a room).
    pub rooms: u32,
    pub health: f64,
    pub max_health: i32,
    /// Chain runs only: the room has gone the stall budget without damage either way ([`env::chain::ChainEnv::stalled`]).
    pub stalled: bool,
    /// Cheated items used so far in the episode or run (`zelda::cheats`; the watch player's footer).
    pub cheated: ItemCounts,
}

/// One evaluation episode (`evaluate._play`'s record).
#[derive(Clone, Debug, PartialEq)]
pub struct EvalRecord {
    /// The job's start state as given.
    pub start_state: String,
    /// The room at reset: (level, room, in cave).
    pub room: (u8, u8, bool),
    pub seed: u64,
    pub outcome: &'static str,
    pub ending: String,
    pub success: bool,
    pub steps: u64,
    pub frames: u64,
    pub start_health: f64,
    /// Heart containers at reset (`max_health` is the terminal step's: a container taken in the episode raises it).
    pub start_max_health: i32,
    pub health: f64,
    pub max_health: i32,
    pub hearts: HeartSummary,
    pub linger: LingerSummary,
    pub blocks: u32,
    pub bombs_used: u32,
    pub bomb_stats: BombStats,
    /// The spoil aid's count (`+spoil`, a teacher aid: `docs/spoil-aid.md`); the record's `spoil_aid` when it judged.
    pub spoil_aid: env::specialist_env::SpoilAidStats,
    pub cheated: ItemCounts,
    /// Units granted and taken back unused (`zelda::cheats::CheatLedger::returned`).
    pub returned: ItemCounts,
    /// Dodongo stuns and swallowed bombs (`env::critic::BossTransitions`).
    pub boss_stuns: u32,
    pub boss_eats: u32,
    /// Grid-point skips completed and aborted (`zelda::clips`).
    pub clip_stats: ClipStats,
    /// The route step's exit and entry (`-` off the route): evaluation groups by (start state, target).
    pub target: String,
    pub entry: String,
    /// The run-time clips switch the episode started with, and whether its start state fixed it (round 22).
    pub clips_allowed: bool,
    pub clips_fixed: Option<bool>,
    /// Every room visit, in order (`zelda::visits`).
    pub visits: Vec<RoomVisit>,
}

impl EvalRecord {
    /// The Python record dict.
    pub fn to_json(&self) -> Value {
        let mut record = json!({
            "start_state": self.start_state,
            "room": [self.room.0, self.room.1, self.room.2],
            "seed": self.seed, "outcome": self.outcome, "ending": self.ending, "success": self.success,
            "steps": self.steps, "frames": self.frames, "start_health": self.start_health,
            "start_max_health": self.start_max_health, "health": self.health,
            "max_health": self.max_health, "hearts": hearts_json(&self.hearts), "linger": linger_json(&self.linger),
            "blocks": self.blocks, "bombs": bombs_json(self.bombs_used, &self.bomb_stats),
            "cheated": cheated_json(&self.cheated),
            "returned": cheated_json(&self.returned),
            "boss": {"stuns": self.boss_stuns, "eats": self.boss_eats},
            "clips": clips_json(&self.clip_stats), "target": self.target, "entry": self.entry,
            "clips_allowed": self.clips_allowed, "clips_fixed": self.clips_fixed,
            "visits": self.visits.iter().map(visit_json).collect::<Vec<_>>(),
        });
        if self.spoil_aid.judged > 0 {
            record["spoil_aid"] = self.spoil_aid.json();
        }
        record
    }
}

/// Per-kind item counts without the zeros.
fn item_counts(counts: &[u32; 6]) -> Value {
    ITEM_KINDS
        .iter()
        .zip(counts)
        .filter(|&(_, &n)| n > 0)
        .map(|(&(kind, _), &n)| (kind.to_owned(), json!(n)))
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// One `visits` entry of the record dict.
pub fn visit_json(v: &RoomVisit) -> Value {
    let mut m = json!({
        "level": v.location.level, "room": v.location.value, "in_cave": v.location.in_cave, "steps": v.steps,
        "frames": v.frames, "health_in": v.health_in, "health_out": v.health_out, "max_health": v.max_health,
        "health_lost": v.health_lost, "health_gained": v.health_gained, "hits": v.hits, "hits_dealt": v.hits_dealt,
        "bubble_touches": v.bubble_touches, "sword_blocked_frames": v.sword_blocked_frames,
        "drops": item_counts(&v.drops), "pickups": item_counts(&v.pickups), "keys_gained": v.keys_gained,
        "bombs_used": v.bombs_used, "boss_stuns": v.boss_stuns, "boss_eats": v.boss_eats, "exit": v.exit,
        "decisions": decisions_json(&v.decisions),
    });
    let o = m.as_object_mut().expect("object");
    for &item in v.cheated.items() {
        o.insert(format!("cheated_{}", item.name()), json!(v.cheated[item]));
    }
    for (name, value) in v.aimless.fields() {
        o.insert(name.into(), json!(value));
    }
    for (name, value) in v.bombs.fields() {
        o.insert(format!("bomb_{name}"), json!(value));
    }
    for (name, value) in v.beams.fields() {
        o.insert(format!("beam_{name}"), json!(value));
    }
    for (name, value) in v.clips.fields() {
        o.insert(format!("clip_{name}"), json!(value));
    }
    for (name, value) in v.hands.fields() {
        o.insert(format!("hand_{name}"), json!(value));
    }
    m
}

/// What Zelda pool envs report through `Pool::poll_events`.
#[derive(Clone, Debug)]
pub enum ZeldaEvent {
    /// A training episode ended: the terminal step's info (`info.terminal` is set) and the episode's job key (its
    /// rows' `job`).
    Episode { info: Box<StepInfo>, job: i64 },
    /// An evaluation episode ended.
    Eval(Box<EvalRecord>),
    /// A chain run ended.
    Run(Box<RunResult>),
    /// The acting specialist, room or health changed (only with room events on).
    Room(RoomEvent),
    /// The episode or run that just ended, as a `TFREPLAY` file (only while recording; `job`: the episode's
    /// key, which is the eval or run seed).
    Replay { job: i64, data: Vec<u8> },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::ObsData;
    use env::observation::{
        CHASE_SIZE, ENTITY_CHASE_SIZE, ENTITY_CONTACT_SIZE, ENTITY_FEATURE_SIZE, ENTITY_REL_SIZE, ENTITY_SHOOTER_SIZE,
        ENTITY_THREAT_SIZE, ENTITY_WIZZROBE_SIZE, GRID_ROWS, HISTORY_SIZE, LINK_SIZE, NUM_ENTITY_SLOTS, OBJECTIVE_SIZE,
        ROOM_STATE_SIZE, TARGET_SIZE,
    };
    use env::wand_obs::{ENTITY_WAND_SIZE, WAND_SIZE, WandBlock};
    use zelda::MASK_SIZE;

    #[test]
    fn column_constants_follow_obs_spec() {
        let names = [
            (ROOM_ID, "room_id"),
            (ROOM_STATE, "room_state"),
            (LINK, "link"),
            (ENTITY_TYPES, "entity_types"),
            (ENTITY_FEATURES, "entity_features"),
            (GRID, "grid"),
            (HISTORY, "history"),
            (OBJECTIVE, "objective"),
            (TARGET, "target"),
            (ACTION_MASK, "action_mask"),
            (ENTITY_REL, "entity_rel"),
            (ENTITY_CONTACT, "entity_contact"),
            (ENTITY_THREAT, "entity_threat"),
            (CHASE, "chase"),
            (ENTITY_CHASE, "entity_chase"),
            (ENTITY_SHOOTER, "entity_shooter"),
            (ENTITY_WIZZROBE, "entity_wizzrobe"),
        ];
        assert_eq!(names.len(), OBS_SPEC.len());
        let layout = obs_layout(false);
        for (index, name) in names {
            assert_eq!(OBS_SPEC[index].key, name);
            assert_eq!(layout.key(name), Some(index));
            assert_eq!(layout.keys()[index].shape, OBS_SPEC[index].shape);
        }
        assert_eq!(INTERRUPT_NAMES.len(), Interrupt::ALL.len() + 1);
        for (i, interrupt) in Interrupt::ALL.into_iter().enumerate() {
            assert_eq!(interrupt_code(Some(interrupt)), i as i64 + 1);
            assert_eq!(INTERRUPT_NAMES[i + 1], interrupt.name());
        }
        assert_eq!(interrupt_code(None), 0);
    }

    #[test]
    fn observations_are_written_key_by_key() {
        let mut n = 0.0f32;
        let mut next = || {
            n += 1.0;
            n
        };
        let mut obs = Observation {
            room_id: 777,
            room_state: [0.0; ROOM_STATE_SIZE],
            link: [0.0; LINK_SIZE],
            entity_types: [0; NUM_ENTITY_SLOTS],
            entity_features: [[0.0; ENTITY_FEATURE_SIZE]; NUM_ENTITY_SLOTS],
            grid: [[0; GRID_COLS]; GRID_ROWS],
            history: [0.0; HISTORY_SIZE],
            objective: [0.0; OBJECTIVE_SIZE],
            target: [0.0; TARGET_SIZE],
            action_mask: [false; MASK_SIZE],
            entity_rel: [[0.0; ENTITY_REL_SIZE]; NUM_ENTITY_SLOTS],
            entity_contact: [[0.0; ENTITY_CONTACT_SIZE]; NUM_ENTITY_SLOTS],
            entity_threat: [[0.0; ENTITY_THREAT_SIZE]; NUM_ENTITY_SLOTS],
            chase: [0.0; CHASE_SIZE],
            entity_chase: [[0.0; ENTITY_CHASE_SIZE]; NUM_ENTITY_SLOTS],
            entity_shooter: [[0.0; ENTITY_SHOOTER_SIZE]; NUM_ENTITY_SLOTS],
            entity_wizzrobe: [[0.0; ENTITY_WIZZROBE_SIZE]; NUM_ENTITY_SLOTS],
            wand: None,
        };
        obs.room_state.iter_mut().for_each(|v| *v = next());
        obs.link.iter_mut().for_each(|v| *v = next());
        obs.entity_features
            .iter_mut()
            .flatten()
            .for_each(|v| *v = next());
        obs.history.iter_mut().for_each(|v| *v = next());
        obs.objective.iter_mut().for_each(|v| *v = next());
        obs.target.iter_mut().for_each(|v| *v = next());
        obs.entity_rel.iter_mut().flatten().for_each(|v| *v = next());
        obs.entity_contact.iter_mut().flatten().for_each(|v| *v = next());
        obs.entity_threat.iter_mut().flatten().for_each(|v| *v = next());
        obs.chase.iter_mut().for_each(|v| *v = next());
        obs.entity_chase.iter_mut().flatten().for_each(|v| *v = next());
        obs.entity_shooter.iter_mut().flatten().for_each(|v| *v = next());
        obs.entity_wizzrobe.iter_mut().flatten().for_each(|v| *v = next());
        for (i, t) in obs.entity_types.iter_mut().enumerate() {
            *t = 100 + i as i64;
        }
        for (r, row) in obs.grid.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = ((r * 7 + c) % 15) as u8;
            }
        }
        for (i, m) in obs.action_mask.iter_mut().enumerate() {
            *m = i % 3 == 0;
        }
        let mut data = ObsData::new(Arc::new(obs_layout(false)));
        write_observation(&obs, &mut data.row());
        assert_eq!(data.i64(ROOM_ID), [777]);
        assert_eq!(data.f32(ROOM_STATE), obs.room_state);
        assert_eq!(data.f32(LINK), obs.link);
        assert_eq!(data.i64(ENTITY_TYPES), obs.entity_types);
        assert_eq!(
            data.f32(ENTITY_FEATURES),
            obs.entity_features.as_flattened()
        );
        let grid: Vec<i64> = obs.grid.as_flattened().iter().map(|&v| v as i64).collect();
        assert_eq!(data.i64(GRID), grid);
        assert_eq!(data.f32(HISTORY), obs.history);
        assert_eq!(data.f32(OBJECTIVE), obs.objective);
        assert_eq!(data.f32(TARGET), obs.target);
        assert_eq!(data.bool(ACTION_MASK), obs.action_mask);
        assert_eq!(data.f32(ENTITY_REL), obs.entity_rel.as_flattened());
        assert_eq!(data.f32(ENTITY_CONTACT), obs.entity_contact.as_flattened());
        assert_eq!(data.f32(ENTITY_THREAT), obs.entity_threat.as_flattened());
        assert_eq!(data.f32(CHASE), obs.chase);
        assert_eq!(data.f32(ENTITY_CHASE), obs.entity_chase.as_flattened());
        assert_eq!(data.f32(ENTITY_SHOOTER), obs.entity_shooter.as_flattened());
        assert_eq!(data.f32(ENTITY_WIZZROBE), obs.entity_wizzrobe.as_flattened());

        // The wand's two keys come after every key any% has, which stay where they are.
        let mut wand = WandBlock { wand: [0.0; WAND_SIZE], entity_wand: [[0.0; ENTITY_WAND_SIZE]; NUM_ENTITY_SLOTS] };
        wand.wand.iter_mut().for_each(|v| *v = next());
        wand.entity_wand.iter_mut().flatten().for_each(|v| *v = next());
        obs.wand = Some(wand.clone());
        let (plain, layout) = (obs_layout(false), obs_layout(true));
        assert_eq!(layout.keys()[..plain.keys().len()], plain.keys()[..]);
        assert_eq!((layout.key("wand"), layout.key("entity_wand")), (Some(WAND), Some(ENTITY_WAND)));
        let mut both = ObsData::new(Arc::new(layout));
        write_observation(&obs, &mut both.row());
        assert_eq!((both.f32(WAND), both.f32(ENTITY_WAND)), (&wand.wand[..], wand.entity_wand.as_flattened()));
        assert_eq!(both.f32(LINK), data.f32(LINK));
        assert_eq!(both.bool(ACTION_MASK), data.bool(ACTION_MASK));
    }
}

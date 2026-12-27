//! `EnvPool` over `pool::Pool` with the Zelda adapters: `TrainTask`, `EvalTask` and `ChainTask` envs on
//! worker threads, acting with the Rust policy inside the pool (`rollout`, `play`; docs/rust-actor.md).

use crate::config::{PySpecialistConfig, extract_config, room_value};
use crate::context::{self, TfzStore};
use crate::convert::{json_to_py, layout, room_of};
use crate::envs::PyCurriculumSpec;
use crate::errors::{ConfigError, pool_err};
use crate::game::{FRAME_SHAPE, rgb};
use crate::signals::interruptible;
use env::SharedCurriculum;
use env::chain::{Bag, LegStart, Route};
use env::config::{GameData, SpecialistConfig, parse_room};
use env::specialist_env::{EnvOptions, ShapingDial, cheated_json};
use env::start_states::{StartWeights, state_label};
use numpy::{
    PyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn,
    PyUntypedArrayMethods,
};
use crate::external::PyExternalPolicy;
use crate::policy::{PyPolicy, parse_act_mode};
use policy::ActMode;
use pool::rollout::{EnvRollout, HitRollout, HitVerdict, Play, Record, SpoilAid, TryOthers};
use pool::zelda::{
    ChainRunEnv, ClipsSwitch, EvalEnv, EvalJob, ExternalQueue, GumbelSearch, HybridActor, ModelLease, Net, PolicyActor,
    RgbFn, SearchConfig, TaskEnv, TrainEnv, ZeldaAction,
    ZeldaEvent, room_number,
};
use pool::{Column, Dtype, EnvInit, Jobs, ObsLayout, Pool, PoolOptions};
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use zcore::ZCore;

type Task = TaskEnv<ZCore, TfzStore>;

const RGB: Option<RgbFn<ZCore>> = Some(rgb);

/// One specialist's training episodes: resets draw from its start-state pool (or `start_state`), or from the
/// curriculum. `room_events` reports room changes.
#[pyclass(module = "triforce._native", name = "TrainTask", frozen)]
pub struct PyTrainTask {
    config: Arc<SpecialistConfig>,
    run_dir: PathBuf,
    start_state: Option<String>,
    curriculum: Option<PyCurriculumSpec>,
    states_dir: Option<PathBuf>,
    room_events: bool,
}

#[pymethods]
impl PyTrainTask {
    #[new]
    #[pyo3(signature = (config, run_dir, start_state=None, curriculum=None, states_dir=None, room_events=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        config: &Bound<'_, PyAny>,
        run_dir: PathBuf,
        start_state: Option<String>,
        curriculum: Option<PyCurriculumSpec>,
        states_dir: Option<PathBuf>,
        room_events: bool,
    ) -> PyResult<Self> {
        Ok(PyTrainTask {
            config: extract_config(py, config)?,
            run_dir,
            start_state,
            curriculum,
            states_dir,
            room_events,
        })
    }

    #[getter]
    fn config(&self) -> PySpecialistConfig {
        PySpecialistConfig {
            inner: self.config.clone(),
        }
    }

    #[getter]
    fn run_dir(&self) -> PathBuf {
        self.run_dir.clone()
    }
}

/// Evaluation episodes: one per `(start_state, seed)` or `(start_state, seed, clips)` job, shared by the pool's envs.
/// `clips`: the run-time clips switch of the episode (None, or a 2-tuple: drawn as in training); a start state that
/// fixes the switch wins (the record's `clips_allowed` / `clips_fixed`).
#[pyclass(module = "triforce._native", name = "EvalTask", frozen)]
pub struct PyEvalTask {
    config: Arc<SpecialistConfig>,
    jobs: Vec<EvalJob>,
    states_dir: Option<PathBuf>,
    room_events: bool,
}

#[pymethods]
impl PyEvalTask {
    #[new]
    #[pyo3(signature = (config, jobs, states_dir=None, room_events=false))]
    fn new(
        py: Python<'_>,
        config: &Bound<'_, PyAny>,
        jobs: Vec<Bound<'_, PyAny>>,
        states_dir: Option<PathBuf>,
        room_events: bool,
    ) -> PyResult<Self> {
        let jobs = jobs
            .iter()
            .map(|job| match job.extract::<(String, u64, Option<bool>)>() {
                Ok((start_state, seed, clips)) => Ok(EvalJob { start_state, seed, clips }),
                Err(_) => job
                    .extract::<(String, u64)>()
                    .map(|(start_state, seed)| EvalJob { start_state, seed, clips: None }),
            })
            .collect::<PyResult<Vec<_>>>()?;
        check_seeds(jobs.iter().map(|j| j.seed))?;
        Ok(PyEvalTask {
            config: extract_config(py, config)?,
            jobs,
            states_dir,
            room_events,
        })
    }

    #[getter]
    fn jobs(&self) -> Vec<(String, u64, Option<bool>)> {
        self.jobs
            .iter()
            .map(|j| (j.start_state.clone(), j.seed, j.clips))
            .collect()
    }
}

/// Seeds key the episode's noise and its replay record as an i64 `job`: a seed that key can't hold is refused.
fn check_seeds(seeds: impl IntoIterator<Item = u64>) -> PyResult<()> {
    match seeds.into_iter().find(|&s| i64::try_from(s).is_err()) {
        Some(seed) => Err(PyValueError::new_err(format!(
            "seed {seed} is too large: seeds must be < 2**63 (they key the episode's noise and replay record)"
        ))),
        None => Ok(()),
    }
}

/// Chain runs of `route`, one per seed. `configs` are the specialists that have policies (names or configs; a
/// config replaces the canonical YAML), in policy-index order: each row's `policy` is the acting policy's index
/// here. `policies` (round 32; default the configs' names) names each policy by its key: the family,
/// `family@route` for the run of the route's own part (`zelda::GameMap::step_policy`; only on a route with
/// `own_models_until`), or `family@route[7x0d]` for a room slot (2.0.3.0, `zelda::game_map::room_policy`: that room
/// on every step, over the family's other keys), whose config is the family's. A specialist in `missing` (name ->
/// reason, e.g. no promoted
/// model) ends a run that needs it as
/// `error`; any other unlisted specialist does too. `stall_steps` (the watch player's stall budget, off by
/// default): room events carry `stalled` once a room has gone that many actions without damage dealt or taken,
/// and the run ends `stuck` at twice as many; room events also carry `cheated` (`{bombs, keys, rupees}`), the run's
/// cheated items used so far (`zelda::cheats`). `hold_finished_frame`: a finished run keeps its env's last frame
/// published (the next run doesn't publish) until `EnvPool.set_hold(env, False)`. `harvest` (a directory, off by
/// default): every correct room entry where the acting specialist changes saves its pre-entry state as
/// `harvest/<specialist>/<level>_<room><side>_h<seed>_<n>.state` (`ChainEnv::set_harvest`); with
/// `harvest_every_room` every correct room entry does, also one from a room of the same family. `stop_on_cheat` (off
/// by default): a run ends at its first cheated item, its last room `cheated` (`ChainEnv::stop_on_cheat`).
/// `max_room_steps` (off by default): it ends `stuck` on that many actions in one room (`ChainEnv::max_room_steps`).
/// `keep` (a directory, off by default): every run is kept whole at each route step it gets to, `keep/<step>/<seed>.state`
/// and `.json` (`ChainEnv::set_keep`), for another run to go on from (`relay`).
///
/// A run starts from the game start state, or from one of: `start_from` (a state name or path); `power_on`
/// (`{'name': 'LINK', 'delay': None}`: console power on, the name registered after `delay` idle frames on the
/// file-select screen, None = the run seed's frame rule, `zelda::power_on::run_delay`: seed 0 waits 0 frames,
/// seed 1 4, seed 2 8, ...; no memory is written); `checkpoint` (`{'state': bytes, 'step': int, 'granted':
/// [bombs, keys, rupees], 'route_granted': [bombs, keys, rupees], 'randomize_rng': False}`: a state another run
/// reached, as is (Link holds `granted` of a room's grant and `route_granted` of a route step's,
/// `zelda::cheats`), or with `randomize_rng` a natural RNG state
/// drawn per run seed, so that runs acting by argmax differ; an entry of `Replay.states()` is one); `relay`
/// (`{'step': int, 'randomize_rng': bool, 'starts': {seed: START}}`: every run from its own start on route step `step`,
/// `env::chain::RunStart::Relay`: START the `.state` file of a kept run, or `(start state, [half hearts, bombs, keys,
/// rupees])`, the walk's state with that bag). It ends at the route's
/// end, or on entering `stop_at` (a room) or route step `stop_step`'s room (on the route). `clips` / `clips_off_from`:
/// the run-time clips switch every run starts with and where it turns off (round 22); `EnvPool.set_clips_allowed`
/// changes it while the pool plays: for the runs started from then on, and with `clips_live` also for the runs in
/// progress, from their next decision (the route re-plans). `arrivals` (with `start_from`: the door's saved state):
/// arrival state files at that door, each run starting from the one its seed picks (`arrival_index`;
/// `Route::with_arrivals`).
#[pyclass(module = "triforce._native", name = "ChainTask", frozen)]
pub struct PyChainTask {
    configs: Vec<Arc<SpecialistConfig>>,
    /// The policy key of each config ([`PyChainTask::new`]'s `policies`).
    names: Vec<String>,
    route: Route,
    seeds: Vec<u64>,
    max_steps: u64,
    stall_steps: Option<u64>,
    stop_on_cheat: bool,
    max_room_steps: Option<u64>,
    hold_finished_frame: bool,
    missing: HashMap<String, String>,
    states_dir: Option<PathBuf>,
    harvest: Option<PathBuf>,
    harvest_every_room: bool,
    clips_live: bool,
    keep: Option<PathBuf>,
}

fn config_err(message: impl Into<String>) -> PyErr {
    ConfigError::new_err(message.into())
}

/// `route` with a `power_on` dict's start.
fn with_power_on(route: Route, options: &Bound<'_, PyDict>) -> PyResult<Route> {
    let (mut name, mut delay) = (zelda::power_on::DEFAULT_NAME.to_owned(), None);
    for (key, value) in options.iter() {
        let key: String = key.extract()?;
        let bad = |want: &str| config_err(format!("power_on[{key:?}] must be {want}, not {value:?}"));
        match key.as_str() {
            "name" => name = value.extract().map_err(|_| bad("a name"))?,
            "delay" => delay = value.extract().map_err(|_| bad("a frame count or None"))?,
            _ => return Err(config_err(format!("unknown power_on key {key:?} (name, delay)"))),
        }
    }
    route.with_power_on(&name, delay).map_err(config_err)
}

/// `route` continued from a `checkpoint` dict's state.
fn with_checkpoint(route: Route, map: &zelda::GameMap, checkpoint: &Bound<'_, PyDict>) -> PyResult<Route> {
    let field = |key: &str| {
        checkpoint
            .get_item(key)?
            .filter(|value| !value.is_none())
            .ok_or_else(|| config_err(format!("the checkpoint has no {key}")))
    };
    let state: Vec<u8> = field("state")?.extract().map_err(|_| config_err("checkpoint['state'] must be bytes"))?;
    let step: usize = field("step")?.extract().map_err(|_| config_err("checkpoint['step'] must be a route step"))?;
    let counts = |key: &str| -> PyResult<zelda::cheats::ItemCounts<u8>> {
        let bad = || config_err(format!("checkpoint['{key}'] must be [bombs, keys, rupees]"));
        let [bombs, keys, rupees]: [u8; 3] = match checkpoint.get_item(key)?.filter(|value| !value.is_none()) {
            Some(value) => value.extract().map_err(|_| bad())?,
            None => [0; 3],
        };
        // No flame of the blue candle is ever outstanding across a state (`CheatLedger::after_action` takes an unused
        // one back at once), so a checkpoint carries none.
        Ok(zelda::cheats::ItemCounts { bombs, keys, rupees, ..Default::default() })
    };
    let granted = zelda::cheats::Grants { room: counts("granted")?, route: counts("route_granted")? };
    let redraw = match checkpoint.get_item("randomize_rng")? {
        Some(value) => value.extract().map_err(|_| config_err("checkpoint['randomize_rng'] must be a bool"))?,
        None => false,
    };
    let route = route.with_checkpoint(map, Arc::from(state), step, granted).map_err(config_err)?;
    Ok(route.redrawing_rng(redraw))
}

/// `route` as one leg of a relay (`ChainTask`'s `relay` dict): each seed's start.
fn with_relay(route: Route, map: &zelda::GameMap, relay: &Bound<'_, PyDict>) -> PyResult<Route> {
    let field = |key: &str| relay.get_item(key)?.ok_or_else(|| config_err(format!("the relay has no {key}")));
    let mut starts = HashMap::new();
    let given = field("starts")?;
    for (seed, start) in given.cast::<PyDict>().map_err(|_| config_err("relay['starts'] must be a dict"))?.iter() {
        let start = if let Ok(kept) = start.extract::<String>() {
            LegStart::Kept(kept)
        } else {
            let (start_state, [half_hearts, bombs, keys, rupees]) = start.extract::<(String, [u8; 4])>().map_err(|_| {
                config_err("a relay start is a kept run's state file, or (start state, [half hearts, bombs, keys, rupees])")
            })?;
            LegStart::Walked { start_state, bag: Bag { half_hearts, bombs, keys, rupees } }
        };
        starts.insert(seed.extract::<u64>()?, start);
    }
    route.with_relay(map, starts, field("step")?.extract()?, field("randomize_rng")?.extract()?).map_err(config_err)
}

#[pymethods]
impl PyChainTask {
    #[new]
    #[pyo3(signature = (configs, route, seeds, stop_at=None, start_from=None, max_steps=50000, missing=None,
                        states_dir=None, stall_steps=None, hold_finished_frame=false, harvest=None,
                        stop_step=None, power_on=None, checkpoint=None, clips=true, clips_off_from=None,
                        clips_live=false, policies=None, harvest_every_room=false, arrivals=None,
                        stop_on_cheat=false, max_room_steps=None, relay=None, keep=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        configs: Vec<Bound<'_, PyAny>>,
        route: String,
        seeds: Vec<u64>,
        stop_at: Option<&Bound<'_, PyAny>>,
        start_from: Option<String>,
        max_steps: u64,
        missing: Option<HashMap<String, String>>,
        states_dir: Option<PathBuf>,
        stall_steps: Option<u64>,
        hold_finished_frame: bool,
        harvest: Option<PathBuf>,
        stop_step: Option<usize>,
        power_on: Option<&Bound<'_, PyDict>>,
        checkpoint: Option<&Bound<'_, PyDict>>,
        clips: bool,
        clips_off_from: Option<&Bound<'_, PyAny>>,
        clips_live: bool,
        policies: Option<Vec<String>>,
        harvest_every_room: bool,
        arrivals: Option<Vec<String>>,
        stop_on_cheat: bool,
        max_room_steps: Option<u64>,
        relay: Option<&Bound<'_, PyDict>>,
        keep: Option<PathBuf>,
    ) -> PyResult<Self> {
        check_seeds(seeds.iter().copied())?;
        let configs = configs
            .iter()
            .map(|c| extract_config(py, c))
            .collect::<PyResult<Vec<_>>>()?;
        let stop_at = stop_at
            .map(|s| -> PyResult<_> {
                let serde_json::Value::String(text) = room_value(s)? else {
                    unreachable!()
                };
                parse_room(&text).map_err(|e| ConfigError::new_err(e.0))
            })
            .transpose()?;
        if usize::from(start_from.is_some()) + usize::from(power_on.is_some()) + usize::from(checkpoint.is_some()) > 1 {
            return Err(config_err("a chain starts from one of start_from, power_on and checkpoint"));
        }
        if stop_at.is_some() && stop_step.is_some() {
            return Err(config_err("a chain stops at one of stop_at and stop_step"));
        }
        let data = context::data(py, states_dir.as_deref())?;
        let mut route = Route::load(&data.map, &data.states_dir, &route, stop_at, start_from.as_deref())
            .map_err(ConfigError::new_err)?;
        if let Some(options) = power_on {
            route = with_power_on(route, options)?;
        }
        if let Some(checkpoint) = checkpoint {
            route = with_checkpoint(route, &data.map, checkpoint)?;
        }
        if let Some(relay) = relay {
            route = with_relay(route, &data.map, relay)?;
        }
        if let Some(states) = arrivals {
            route = route.with_arrivals(&data.map, states).map_err(config_err)?;
        }
        if let Some(step) = stop_step {
            route = route.with_stop_step(&data.map, step).map_err(config_err)?;
        }
        // The run-time clips switch (round 22): `clips` at the start, off from `clips_off_from` (a route step index,
        // or a room as `stop_at` spells one).
        let off_from = match clips_off_from {
            None => None,
            Some(v) if v.extract::<usize>().is_ok() => Some(env::chain::ClipsFlip::Step(v.extract()?)),
            Some(v) => {
                let serde_json::Value::String(text) = room_value(v)? else { unreachable!() };
                Some(env::chain::ClipsFlip::Room(parse_room(&text).map_err(|e| ConfigError::new_err(e.0))?))
            }
        };
        route = route.with_clips(&data.map, clips, off_from).map_err(config_err)?;
        let names = match policies {
            None => configs.iter().map(|c| c.name.clone()).collect(),
            Some(names) => names,
        };
        if names.len() != configs.len() {
            return Err(config_err(format!("{} policy names for {} configs", names.len(), configs.len())));
        }
        for (key, config) in names.iter().zip(&configs) {
            let (family, part) = zelda::game_map::split_policy(key);
            let room = zelda::game_map::split_room(key).1;
            let own = data.map.own_models_until.contains_key(&route.name);
            // A room slot (`family@route[7x0d]`, 2.0.3.0) plays on any route it names; a route part only on a route
            // with own_models_until.
            let bad_part = part.is_some_and(|r| r != route.name || !(own || room.is_some()));
            if family != config.name || bad_part || (room.is_some() && part.is_none()) {
                return Err(config_err(format!(
                    "policy {key:?} plays {}: a policy is its family, on a route with own_models_until \
                     family@route ({:?}), or a room slot family@route[ROOM] of this route",
                    config.name,
                    zelda::game_map::route_policy(&config.name, &route.name)
                )));
            }
            // The room: one this family plays on the route, in the engine's notation (a key that never matches a
            // room would leave the room to the family's other keys unseen).
            if let Some(room) = room {
                let played = data.map.routes.get(&route.name).is_some_and(|steps| {
                    steps.iter().any(|s| {
                        zelda::game_map::room_tag(s.location()).as_deref() == Some(room)
                            && !s.in_cave
                            && s.specialist.as_deref().or_else(|| data.route_specialist_for(&route.name, s.location()))
                                == Some(family)
                    })
                });
                if !played {
                    return Err(config_err(format!(
                        "policy {key:?}: {family} plays no room {room} on route {} (a room slot's room is written \
                         as zelda::game_map::room_tag writes it, 7x0d)",
                        route.name
                    )));
                }
            }
        }
        Ok(PyChainTask {
            configs,
            names,
            route,
            seeds,
            max_steps,
            stall_steps,
            stop_on_cheat,
            max_room_steps,
            hold_finished_frame,
            missing: missing.unwrap_or_default(),
            states_dir,
            harvest,
            harvest_every_room,
            keep,
            clips_live,
        })
    }

    /// The policy names, in policy-index order.
    #[getter]
    fn policies(&self) -> Vec<String> {
        self.names.clone()
    }
}

/// What a pool was built from.
enum Kind {
    Train,
    Eval,
    Chain,
}

/// A threaded pool of Zelda envs whose agent acts inside the pool with the Rust policy.
///
/// `rollout(policies, steps, out)` steps every env `steps` decisions and writes them into Python-owned numpy
/// buffers (training); `play(policies)` lets every env act on its own until the task's jobs run out (evaluation,
/// chains, the watch player), with `wait_idle`, `poll_events` and `poll_plays` to follow it. Both release the
/// GIL. Terminal steps reset the env at once.
#[pyclass(module = "triforce._native", name = "EnvPool", frozen)]
pub struct PyEnvPool {
    pool: Pool<Task>,
    curriculum: Option<SharedCurriculum>,
    policies: Vec<String>,
    /// Whether each policy's task offers the magic wand (`items: {wand}`).
    offers_wand: Vec<bool>,
    kind: Kind,
    /// The train pool's shared shaping scale (None for eval and chain pools).
    shaping: Option<ShapingDial>,
    /// The train pool's shared seed-state weights and its seed-state labels (None for eval and chain pools and a
    /// train pool pinned to one `start_state`).
    start_weights: Option<(StartWeights, Vec<String>)>,
    /// A chain pool's run-time clips switch (`set_clips_allowed`; None for train and eval pools).
    clips_switch: Option<ClipsSwitch>,
}

fn build(py: Python<'_>, task: &Bound<'_, PyAny>, opts: PoolOptions) -> PyResult<PyEnvPool> {
    let rom = context::rom(py)?;
    if let Ok(t) = task.cast::<PyTrainTask>() {
        let t = t.get();
        let data = context::data(py, t.states_dir.as_deref())?;
        let store = TfzStore::new(&data, rom.clone());
        let shaping = ShapingDial::new(t.config.reward.shaping_scale);
        let start_weights = t.start_state.is_none().then(|| {
            let states: Vec<String> = t
                .config
                .resolve_start_states(&data.states_dir)
                .iter()
                .map(|p| state_label(&p.to_string_lossy()).to_owned())
                .collect();
            (StartWeights::default(), states)
        });
        // 2.0.3.0 (the owner, Dec 4): the curriculum draws only the tracks of the task's seed states, less those it
        // declares untracked (`Curriculum::of_seeds`); a pool pinned to one start state never draws a track.
        let curriculum = t
            .curriculum
            .as_ref()
            .map(|c| {
                c.open(
                    Some(&t.run_dir.join("curriculum.json")),
                    start_weights
                        .as_ref()
                        .map(|(_, seeds)| (seeds.as_slice(), t.config.curriculum.untracked.as_slice())),
                )
            })
            .transpose()?;
        let make = |init: EnvInit| {
            let opts = EnvOptions {
                start_state: t.start_state.clone(),
                curriculum: curriculum.clone(),
                shaping: Some(shaping.clone()),
                start_weights: start_weights.as_ref().map(|(w, _)| w.clone()),
                staged_kills: true,
                forced_drops: true,
                ..Default::default()
            };
            let mut env = TrainEnv::new(
                t.config.clone(),
                data.clone(),
                ZCore::power_on(rom.clone()),
                store.clone(),
                opts,
                init,
                RGB,
            )?;
            env.set_room_events(t.room_events);
            Ok(TaskEnv::Train(env))
        };
        let pool = py.detach(|| Pool::new(opts, make)).map_err(pool_err)?;
        return Ok(PyEnvPool {
            pool,
            curriculum,
            policies: vec![t.config.name.clone()],
            offers_wand: vec![t.config.items.wand],
            kind: Kind::Train,
            shaping: Some(shaping),
            start_weights,
            clips_switch: None,
        });
    }
    if let Ok(t) = task.cast::<PyEvalTask>() {
        let t = t.get();
        let data = context::data(py, t.states_dir.as_deref())?;
        let store = TfzStore::new(&data, rom.clone());
        let jobs = Jobs::new(t.jobs.iter().cloned());
        let make = |init: EnvInit| {
            let opts = EnvOptions {
                explicit_starts: true,
                ..Default::default()
            };
            let mut env = EvalEnv::new(
                t.config.clone(),
                data.clone(),
                ZCore::power_on(rom.clone()),
                store.clone(),
                opts,
                jobs.clone(),
                init,
                RGB,
            )?;
            env.set_room_events(t.room_events);
            Ok(TaskEnv::Eval(env))
        };
        let pool = py.detach(|| Pool::new(opts, make)).map_err(pool_err)?;
        return Ok(PyEnvPool {
            pool,
            curriculum: None,
            policies: vec![t.config.name.clone()],
            offers_wand: vec![t.config.items.wand],
            kind: Kind::Eval,
            shaping: None,
            start_weights: None,
            clips_switch: None,
        });
    }
    if let Ok(t) = task.cast::<PyChainTask>() {
        let t = t.get();
        let data: Arc<GameData> = context::data(py, t.states_dir.as_deref())?;
        let store = TfzStore::new(&data, rom.clone());
        let route = t.route.clone();
        let seeds = Jobs::new(t.seeds.iter().copied());
        let policies: Vec<Arc<str>> = t.names.iter().map(|n| Arc::from(n.as_str())).collect();
        // The routed keys with a network, and the room slots without one (`missing`): a room whose slot has no
        // network ends the run with the reason instead of falling back to the family's other keys.
        let route_parts: std::collections::HashSet<String> = t
            .names
            .iter()
            .filter(|n| zelda::game_map::split_policy(n).1.is_some())
            .chain(t.missing.keys().filter(|n| zelda::game_map::split_room(n).1.is_some()))
            .cloned()
            .collect();
        // Each policy key's own config (round 40: a slot's config follows the network in it).
        let configs: HashMap<String, Arc<SpecialistConfig>> =
            t.names.iter().cloned().zip(t.configs.iter().cloned()).collect();
        let switch = ClipsSwitch::default();
        let make = |init: EnvInit| {
            let mut env = ChainRunEnv::new(
                data.clone(),
                ZCore::power_on(rom.clone()),
                store.clone(),
                route.clone(),
                seeds.clone(),
                policies.clone(),
                init,
                RGB,
            );
            let chain = env.chain_mut();
            chain.configs = configs.clone();
            chain.route_parts = route_parts.clone();
            chain.max_steps = t.max_steps;
            chain.stall_steps = t.stall_steps;
            chain.stop_on_cheat = t.stop_on_cheat;
            chain.max_room_steps = t.max_room_steps;
            chain.set_harvest(t.harvest.clone(), t.harvest_every_room);
            chain.set_keep(t.keep.clone());
            env.missing_mut().extend(t.missing.clone());
            env.set_hold_finished(t.hold_finished_frame);
            env.set_clips_switch(switch.clone(), t.clips_live);
            Ok(TaskEnv::Chain(env))
        };
        let pool = py.detach(|| Pool::new(opts, make)).map_err(pool_err)?;
        return Ok(PyEnvPool {
            pool,
            curriculum: None,
            policies: t.names.clone(),
            offers_wand: t.configs.iter().map(|c| c.items.wand).collect(),
            kind: Kind::Chain,
            shaping: None,
            start_weights: None,
            clips_switch: Some(switch),
        });
    }
    Err(PyTypeError::new_err(
        "task must be a TrainTask, EvalTask or ChainTask",
    ))
}

/// `obj` as a C-contiguous int64 array: a non-empty array of another kind than integers is refused (floats would be
/// truncated to other actions), and an array a running call holds is a ValueError, not a panic.
fn as_int64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<PyReadonlyArrayDyn<'py, i64>> {
    let np = py.import("numpy")?;
    let arr = np.getattr("asarray")?.call1((obj,))?;
    let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
    let size: usize = arr.getattr("size")?.extract()?;
    if size > 0 && kind != "i" && kind != "u" {
        return Err(PyValueError::new_err(format!("{what} must be integers, got dtype kind '{kind}'")));
    }
    let arr = np.getattr("ascontiguousarray")?.call1((arr, "int64"))?;
    arr.cast_into::<PyArrayDyn<i64>>()?
        .try_readonly()
        .map_err(|e| PyValueError::new_err(format!("{what}: {e}")))
}

/// A numpy array of `out[key]` with exactly `shape` and dtype `T`, C-contiguous and aligned, borrowed for writing:
/// every check happens before the rollout runs.
fn rollout_array<'py, T: numpy::Element>(
    d: &Bound<'py, PyDict>,
    key: &str,
    shape: &[usize],
) -> PyResult<Option<PyReadwriteArrayDyn<'py, T>>> {
    let Some(item) = d.get_item(key)? else {
        return Ok(None);
    };
    let array = item.cast_into::<PyArrayDyn<T>>().map_err(|_| {
        PyTypeError::new_err(format!("rollout buffer {key:?} has the wrong dtype"))
    })?;
    if array.shape() != shape {
        return Err(PyValueError::new_err(format!(
            "rollout buffer {key:?} is {:?}, expected {shape:?}",
            array.shape()
        )));
    }
    // A Fortran-ordered buffer passes `as_slice_mut` (storage order) and would be filled scrambled.
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("rollout buffer {key:?} must be C-contiguous")));
    }
    let mut rw = array
        .try_readwrite()
        .map_err(|e| PyValueError::new_err(format!("rollout buffer {key:?}: {e}")))?;
    rw.as_slice_mut()
        .map_err(|e| PyValueError::new_err(format!("rollout buffer {key:?}: {e}")))?;
    Ok(Some(rw))
}

/// The `EnvPool.rollout` buffer keys (`obs` holds one per observation key).
const ROLLOUT_KEYS: [&str; 41] = [
    "obs",
    "starts",
    "actions",
    "logp_ent_val",
    "rewards",
    "frames",
    "bootstrap_value",
    "interrupts",
    "job",
    "step",
    "terminated",
    "truncated",
    "search_mask",
    "search_policy",
    "search_q",
    "search_actions",
    "search_value",
    "health_lost",
    "hits",
    "blocked",
    "beam_lined",
    "calm",
    "progress",
    "waste",
    "tried_actions",
    "tried_lost",
    "tried_blocked",
    "tried_frames",
    "spoil_vetoed",
    "spoil_judged",
    "spoil_replaced",
    "spoil_frames",
    "spoil_left",
    "hit_judged",
    "hit_refused",
    "hit_wrong",
    "hit_clean",
    "hit_edits",
    "hit_sure",
    "hit_replaced",
    "hit_frames",
];

/// `EnvPool.rollout`'s `search` dict as a [`SearchConfig`] (missing keys keep their defaults).
fn search_config(d: &Bound<'_, PyDict>) -> PyResult<SearchConfig> {
    let mut c = SearchConfig::default();
    for (key, value) in d.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "candidates" => c.candidates = value.extract()?,
            "simulations" => c.simulations = value.extract()?,
            "futures" => c.futures = value.extract()?,
            "depth" => c.depth = value.extract()?,
            "gamma" => c.gamma = value.extract()?,
            "c_visit" => c.c_visit = value.extract()?,
            "c_scale" => c.c_scale = value.extract()?,
            "fraction" => c.fraction = value.extract()?,
            "perturb_rng" => c.perturb_rng = value.extract()?,
            other => return Err(PyValueError::new_err(format!("unknown search setting {other:?}"))),
        }
    }
    c.validate().map_err(PyValueError::new_err)?;
    Ok(c)
}

/// `EnvPool.rollout`'s `tried` dict as [`TryOthers`]: `candidates` (K ≥ 1) and `share` (in (0, 1]).
fn try_others(d: &Bound<'_, PyDict>) -> PyResult<TryOthers> {
    let mut t = TryOthers { candidates: 0, share: 1.0 };
    for (key, value) in d.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "candidates" => t.candidates = value.extract()?,
            "share" => t.share = value.extract()?,
            other => return Err(PyValueError::new_err(format!("unknown tried setting {other:?}"))),
        }
    }
    if t.candidates == 0 || !(t.share > 0.0 && t.share <= 1.0) {
        return Err(PyValueError::new_err(format!(
            "tried needs candidates >= 1 and a share in (0, 1], got {} and {}",
            t.candidates, t.share
        )));
    }
    Ok(t)
}

fn required<T>(v: Option<T>, key: &str) -> PyResult<T> {
    v.ok_or_else(|| PyKeyError::new_err(format!("rollout buffers need {key:?}")))
}

/// One observation key's rollout buffer.
enum ObsArray<'py> {
    I64(PyReadwriteArrayDyn<'py, i64>),
    F32(PyReadwriteArrayDyn<'py, f32>),
    Bool(PyReadwriteArrayDyn<'py, bool>),
}

/// The rollout buffers of `EnvPool.rollout`, checked and borrowed before the rollout runs.
struct RolloutOut<'py> {
    /// The pool's observation keys, `obs`' order.
    layout: Arc<ObsLayout>,
    steps: usize,
    obs: Vec<ObsArray<'py>>,
    starts: PyReadwriteArrayDyn<'py, f32>,
    actions: PyReadwriteArrayDyn<'py, i64>,
    lev: PyReadwriteArrayDyn<'py, f32>,
    rewards: PyReadwriteArrayDyn<'py, f32>,
    frames: PyReadwriteArrayDyn<'py, f32>,
    boot: PyReadwriteArrayDyn<'py, f32>,
    interrupts: Option<PyReadwriteArrayDyn<'py, i64>>,
    jobs: Option<PyReadwriteArrayDyn<'py, i64>>,
    decision_steps: Option<PyReadwriteArrayDyn<'py, i64>>,
    terminated: Option<PyReadwriteArrayDyn<'py, bool>>,
    truncated: Option<PyReadwriteArrayDyn<'py, bool>>,
    search: SearchOut<'py>,
    /// What each decision's step did: hearts lost (net), monster hits, a Bubble's touch.
    health_lost: Option<PyReadwriteArrayDyn<'py, f32>>,
    hits: Option<PyReadwriteArrayDyn<'py, i64>>,
    blocked: Option<PyReadwriteArrayDyn<'py, bool>>,
    /// The directions a sword shot fired from the decision's state would meet a monster (`Direction` bits, round 39).
    beam_lined: Option<PyReadwriteArrayDyn<'py, i64>>,
    /// The aimless score's per-decision targets (`zelda::aimless`, round 38).
    calm: Option<PyReadwriteArrayDyn<'py, bool>>,
    progress: Option<PyReadwriteArrayDyn<'py, f32>>,
    waste: Option<PyReadwriteArrayDyn<'py, f32>>,
    /// [`TryOthers`]'s labels: `tried_k` candidates a row (-1 / -1 where none was tried), per row the trials' frames.
    tried_k: usize,
    tried_actions: Option<PyReadwriteArrayDyn<'py, i64>>,
    tried_lost: Option<PyReadwriteArrayDyn<'py, i64>>,
    tried_blocked: Option<PyReadwriteArrayDyn<'py, i64>>,
    tried_frames: Option<PyReadwriteArrayDyn<'py, i64>>,
    /// The spoil aid's verdicts ([`SpoilAid`]; a teacher aid: `docs/spoil-aid.md`): per row the vetoed candidates'
    /// bits (`SPOIL_AID_JOINTS`' order; 0 where nothing was vetoed or judged), the judged ones', whether the actor's
    /// draw was replaced, and the frames the windows emulated.
    spoil_vetoed: Option<PyReadwriteArrayDyn<'py, i64>>,
    spoil_judged: Option<PyReadwriteArrayDyn<'py, i64>>,
    spoil_replaced: Option<PyReadwriteArrayDyn<'py, bool>>,
    spoil_frames: Option<PyReadwriteArrayDyn<'py, i64>>,
    spoil_left: Option<PyReadwriteArrayDyn<'py, f32>>,
    /// The hit aid's verdicts ([`HitRollout`]; a teacher aid: docs/rust-actor.md "The hit aid"): per row the joint
    /// actions it judged, those it refused and those that left the room by a wrong way, a sure teacher's clean ones,
    /// whether the label is one to edit, whether the teacher is sure of what was refused, whether the actor's draw was replaced, and the frames its trials emulated.
    hit_judged: Option<PyReadwriteArrayDyn<'py, bool>>,
    hit_refused: Option<PyReadwriteArrayDyn<'py, bool>>,
    hit_wrong: Option<PyReadwriteArrayDyn<'py, bool>>,
    hit_clean: Option<PyReadwriteArrayDyn<'py, bool>>,
    hit_edits: Option<PyReadwriteArrayDyn<'py, bool>>,
    hit_sure: Option<PyReadwriteArrayDyn<'py, bool>>,
    hit_replaced: Option<PyReadwriteArrayDyn<'py, bool>>,
    hit_frames: Option<PyReadwriteArrayDyn<'py, i64>>,
}

/// Joint actions of the search's improved policy: `kind * 32 + direction * 4 + duration` (11 kinds × 8 directions
/// × 4 durations).
const JOINT: usize = zelda::actions::NUM_KINDS * zelda::actions::NUM_DIRECTIONS * zelda::actions::NUM_DURATIONS;

/// `action`'s place among the [`JOINT`] actions (an action an actor made: its indices are in range).
fn joint_index([kind, direction, duration]: ZeldaAction) -> usize {
    (kind as usize * zelda::actions::NUM_DIRECTIONS + direction as usize) * zelda::actions::NUM_DURATIONS
        + duration as usize
}

/// The optional search buffers (`search_*`); `k` candidates per row.
struct SearchOut<'py> {
    k: usize,
    mask: Option<PyReadwriteArrayDyn<'py, bool>>,
    policy: Option<PyReadwriteArrayDyn<'py, f32>>,
    q: Option<PyReadwriteArrayDyn<'py, f32>>,
    actions: Option<PyReadwriteArrayDyn<'py, i64>>,
    value: Option<PyReadwriteArrayDyn<'py, f32>>,
}

impl<'py> SearchOut<'py> {
    /// `k`: the search's candidates; None (no search) takes it from the `search_q`/`search_actions` buffers.
    fn borrow(out: &Bound<'py, PyDict>, n: usize, steps: usize, k: Option<usize>) -> PyResult<SearchOut<'py>> {
        let k = match k {
            Some(k) => k,
            None => {
                let mut k = 0;
                for key in ["search_q", "search_actions"] {
                    if let Some(item) = out.get_item(key)? {
                        let shape: Vec<usize> = item.getattr("shape")?.extract()?;
                        k = shape.get(2).copied().unwrap_or(0);
                    }
                }
                k
            }
        };
        Ok(SearchOut {
            k,
            mask: rollout_array(out, "search_mask", &[n, steps])?,
            policy: rollout_array(out, "search_policy", &[n, steps, JOINT])?,
            q: rollout_array(out, "search_q", &[n, steps, k])?,
            actions: rollout_array(out, "search_actions", &[n, steps, k, 3])?,
            value: rollout_array(out, "search_value", &[n, steps])?,
        })
    }

    /// Env `env`'s rows: a searched row its `SearchRow`, every other row unsearched (mask false, policy 0, Q NaN,
    /// candidates -1, value 0).
    fn write(&mut self, env: usize, steps: usize, r: &EnvRollout<ZeldaAction>) -> PyResult<()> {
        let k = self.k;
        let row = |t: usize| r.search.get(t).and_then(Option::as_ref);
        if let Some(a) = self.mask.as_mut() {
            let dst = &mut a.as_slice_mut()?[env * steps..(env + 1) * steps];
            for (t, d) in dst.iter_mut().enumerate() {
                *d = row(t).is_some();
            }
        }
        if let Some(a) = self.policy.as_mut() {
            let dst = &mut a.as_slice_mut()?[env * steps * JOINT..(env + 1) * steps * JOINT];
            for (t, d) in dst.as_chunks_mut::<JOINT>().0.iter_mut().enumerate() {
                match row(t) {
                    Some(s) if s.policy.len() == JOINT => d.copy_from_slice(&s.policy),
                    Some(s) => {
                        return Err(PyValueError::new_err(format!(
                            "the policy has {} joint actions, search_policy holds {JOINT}",
                            s.policy.len()
                        )));
                    }
                    None => d.fill(0.0),
                }
            }
        }
        if k == 0 {
            return self.write_value(env, steps, r);
        }
        if let Some(a) = self.q.as_mut() {
            let dst = &mut a.as_slice_mut()?[env * steps * k..(env + 1) * steps * k];
            for (t, d) in dst.chunks_exact_mut(k).enumerate() {
                d.fill(f32::NAN);
                if let Some(s) = row(t) {
                    d[..s.q.len()].copy_from_slice(&s.q);
                }
            }
        }
        if let Some(a) = self.actions.as_mut() {
            let dst = &mut a.as_slice_mut()?[env * steps * k * 3..(env + 1) * steps * k * 3];
            for (t, d) in dst.chunks_exact_mut(k * 3).enumerate() {
                d.fill(-1);
                if let Some(s) = row(t) {
                    d[..s.candidates.len() * 3].copy_from_slice(s.candidates.as_flattened());
                }
            }
        }
        self.write_value(env, steps, r)
    }

    fn write_value(&mut self, env: usize, steps: usize, r: &EnvRollout<ZeldaAction>) -> PyResult<()> {
        if let Some(a) = self.value.as_mut() {
            let dst = &mut a.as_slice_mut()?[env * steps..(env + 1) * steps];
            for (t, d) in dst.iter_mut().enumerate() {
                *d = r.search.get(t).and_then(Option::as_ref).map_or(0.0, |s| s.value);
            }
        }
        Ok(())
    }
}

impl<'py> RolloutOut<'py> {
    fn borrow(
        out: &Bound<'py, PyDict>,
        layout: &Arc<ObsLayout>,
        n: usize,
        steps: usize,
        search_k: Option<usize>,
        tried_k: usize,
    ) -> PyResult<RolloutOut<'py>> {
        let obs = out
            .get_item("obs")?
            .ok_or_else(|| PyKeyError::new_err("rollout buffers need 'obs'"))?
            .cast_into::<PyDict>()?;
        for key in out.keys() {
            let key: String = key.extract()?;
            if !ROLLOUT_KEYS.contains(&key.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "unknown rollout buffer {key:?} (known: {})",
                    ROLLOUT_KEYS.join(", ")
                )));
            }
        }
        for key in obs.keys() {
            let key: String = key.extract()?;
            if !layout.keys().iter().any(|k| k.name == key) {
                return Err(PyValueError::new_err(format!("unknown observation buffer {key:?}")));
            }
        }
        let mut columns = Vec::with_capacity(layout.keys().len());
        for key in layout.keys() {
            let mut shape = vec![n, steps + 1];
            shape.extend(&key.shape);
            let name = &key.name;
            columns.push(match key.dtype {
                Dtype::I64 => ObsArray::I64(required(rollout_array(&obs, name, &shape)?, name)?),
                Dtype::F32 => ObsArray::F32(required(rollout_array(&obs, name, &shape)?, name)?),
                Dtype::Bool => ObsArray::Bool(required(rollout_array(&obs, name, &shape)?, name)?),
            });
        }
        Ok(RolloutOut {
            layout: layout.clone(),
            steps,
            obs: columns,
            starts: required(rollout_array(out, "starts", &[n, steps + 1])?, "starts")?,
            actions: required(rollout_array(out, "actions", &[n, steps, 3])?, "actions")?,
            lev: required(rollout_array(out, "logp_ent_val", &[n, steps, 3])?, "logp_ent_val")?,
            rewards: required(rollout_array(out, "rewards", &[n, steps])?, "rewards")?,
            frames: required(rollout_array(out, "frames", &[n, steps])?, "frames")?,
            boot: required(rollout_array(out, "bootstrap_value", &[n, steps])?, "bootstrap_value")?,
            interrupts: rollout_array(out, "interrupts", &[n, steps])?,
            jobs: rollout_array(out, "job", &[n, steps])?,
            decision_steps: rollout_array(out, "step", &[n, steps])?,
            terminated: rollout_array(out, "terminated", &[n, steps])?,
            truncated: rollout_array(out, "truncated", &[n, steps])?,
            search: SearchOut::borrow(out, n, steps, search_k)?,
            health_lost: rollout_array(out, "health_lost", &[n, steps])?,
            hits: rollout_array(out, "hits", &[n, steps])?,
            blocked: rollout_array(out, "blocked", &[n, steps])?,
            beam_lined: rollout_array(out, "beam_lined", &[n, steps])?,
            calm: rollout_array(out, "calm", &[n, steps])?,
            progress: rollout_array(out, "progress", &[n, steps])?,
            waste: rollout_array(out, "waste", &[n, steps])?,
            tried_k,
            tried_actions: rollout_array(out, "tried_actions", &[n, steps, tried_k, 3])?,
            tried_lost: rollout_array(out, "tried_lost", &[n, steps, tried_k])?,
            tried_blocked: rollout_array(out, "tried_blocked", &[n, steps, tried_k])?,
            tried_frames: rollout_array(out, "tried_frames", &[n, steps])?,
            spoil_vetoed: rollout_array(out, "spoil_vetoed", &[n, steps])?,
            spoil_judged: rollout_array(out, "spoil_judged", &[n, steps])?,
            spoil_replaced: rollout_array(out, "spoil_replaced", &[n, steps])?,
            spoil_frames: rollout_array(out, "spoil_frames", &[n, steps])?,
            spoil_left: rollout_array(out, "spoil_left", &[n, steps])?,
            hit_judged: rollout_array(out, "hit_judged", &[n, steps, JOINT])?,
            hit_refused: rollout_array(out, "hit_refused", &[n, steps, JOINT])?,
            hit_wrong: rollout_array(out, "hit_wrong", &[n, steps, JOINT])?,
            hit_clean: rollout_array(out, "hit_clean", &[n, steps, JOINT])?,
            hit_edits: rollout_array(out, "hit_edits", &[n, steps])?,
            hit_sure: rollout_array(out, "hit_sure", &[n, steps])?,
            hit_replaced: rollout_array(out, "hit_replaced", &[n, steps])?,
            hit_frames: rollout_array(out, "hit_frames", &[n, steps])?,
        })
    }

    /// Copies each env's rollout into its env id row.
    fn write(&mut self, rollouts: &[(usize, EnvRollout<ZeldaAction>)]) -> PyResult<()> {
        fn rows<T: Copy>(dst: &mut [T], env: usize, width: usize, src: &[T]) {
            dst[env * width..env * width + src.len()].copy_from_slice(src);
        }
        let steps = self.steps;
        for (k, key) in self.layout.keys().iter().enumerate() {
            let width = (steps + 1) * key.len();
            for (env, r) in rollouts {
                match (&mut self.obs[k], &r.obs.columns[k]) {
                    (ObsArray::I64(a), Column::I64(c)) => rows(a.as_slice_mut()?, *env, width, c),
                    (ObsArray::F32(a), Column::F32(c)) => rows(a.as_slice_mut()?, *env, width, c),
                    (ObsArray::Bool(a), Column::Bool(c)) => rows(a.as_slice_mut()?, *env, width, c),
                    _ => unreachable!("the buffers are of the pool's layout"),
                }
            }
        }
        for (env, r) in rollouts {
            let starts: Vec<f32> = r.starts.iter().map(|&s| s as u8 as f32).collect();
            rows(self.starts.as_slice_mut()?, *env, steps + 1, &starts);
            let flat: Vec<i64> = r.actions.iter().flatten().copied().collect();
            rows(self.actions.as_slice_mut()?, *env, steps * 3, &flat);
            let d: Vec<f32> = r.decisions.iter().flat_map(|d| [d.log_prob, d.entropy, d.value]).collect();
            rows(self.lev.as_slice_mut()?, *env, steps * 3, &d);
            rows(self.rewards.as_slice_mut()?, *env, steps, &r.reward);
            let f: Vec<f32> = r.frames.iter().map(|&f| f as f32).collect();
            rows(self.frames.as_slice_mut()?, *env, steps, &f);
            rows(self.boot.as_slice_mut()?, *env, steps, &r.bootstrap_value);
            if let Some(a) = self.interrupts.as_mut() {
                rows(a.as_slice_mut()?, *env, steps, &r.interrupt);
            }
            if let Some(a) = self.jobs.as_mut() {
                rows(a.as_slice_mut()?, *env, steps, &r.job);
            }
            if let Some(a) = self.decision_steps.as_mut() {
                rows(a.as_slice_mut()?, *env, steps, &r.step);
            }
            if let Some(a) = self.terminated.as_mut() {
                rows(a.as_slice_mut()?, *env, steps, &r.terminated);
            }
            if let Some(a) = self.truncated.as_mut() {
                rows(a.as_slice_mut()?, *env, steps, &r.truncated);
            }
            self.search.write(*env, steps, r)?;
            if let Some(a) = self.health_lost.as_mut() {
                rows(a.as_slice_mut()?, *env, steps, &r.health_lost);
            }
            if let Some(a) = self.hits.as_mut() {
                let hits: Vec<i64> = r.hits.iter().map(|&h| h as i64).collect();
                rows(a.as_slice_mut()?, *env, steps, &hits);
            }
            if let Some(a) = self.blocked.as_mut() {
                rows(a.as_slice_mut()?, *env, steps, &r.blocked);
            }
            if let Some(a) = self.beam_lined.as_mut() {
                let lined: Vec<i64> = r.beam_lined.iter().map(|&m| i64::from(m)).collect();
                rows(a.as_slice_mut()?, *env, steps, &lined);
            }
            if let Some(a) = self.calm.as_mut() {
                rows(a.as_slice_mut()?, *env, steps, &r.calm);
            }
            if let Some(a) = self.progress.as_mut() {
                rows(a.as_slice_mut()?, *env, steps, &r.progress);
            }
            if let Some(a) = self.waste.as_mut() {
                rows(a.as_slice_mut()?, *env, steps, &r.waste);
            }
            let k = self.tried_k;
            let tried = |t: usize, j: usize| r.tried.get(t * k + j).and_then(Option::as_ref);
            if let Some(a) = self.tried_actions.as_mut() {
                let flat: Vec<i64> = (0..steps * k)
                    .flat_map(|i| tried(i / k, i % k).map_or([-1; 3], |(action, _, _)| *action))
                    .collect();
                rows(a.as_slice_mut()?, *env, steps * k * 3, &flat);
            }
            if let Some(a) = self.tried_lost.as_mut() {
                let flat: Vec<i64> =
                    (0..steps * k).map(|i| tried(i / k, i % k).map_or(-1, |&(_, lost, _)| lost as i64)).collect();
                rows(a.as_slice_mut()?, *env, steps * k, &flat);
            }
            if let Some(a) = self.tried_blocked.as_mut() {
                let flat: Vec<i64> = (0..steps * k)
                    .map(|i| tried(i / k, i % k).map_or(-1, |&(_, _, blocked)| blocked as i64))
                    .collect();
                rows(a.as_slice_mut()?, *env, steps * k, &flat);
            }
            if let Some(a) = self.tried_frames.as_mut() {
                let frames: Vec<i64> = (0..steps).map(|t| r.tried_frames.get(t).map_or(0, |&f| f as i64)).collect();
                rows(a.as_slice_mut()?, *env, steps, &frames);
            }
            let verdict = |t: usize| r.spoil.get(t).copied().unwrap_or_default();
            if let Some(a) = self.spoil_vetoed.as_mut() {
                let flat: Vec<i64> = (0..steps).map(|t| i64::from(verdict(t).0.vetoed)).collect();
                rows(a.as_slice_mut()?, *env, steps, &flat);
            }
            if let Some(a) = self.spoil_judged.as_mut() {
                let flat: Vec<i64> = (0..steps).map(|t| i64::from(verdict(t).0.judged)).collect();
                rows(a.as_slice_mut()?, *env, steps, &flat);
            }
            if let Some(a) = self.spoil_replaced.as_mut() {
                let flat: Vec<bool> = (0..steps).map(|t| verdict(t).1).collect();
                rows(a.as_slice_mut()?, *env, steps, &flat);
            }
            if let Some(a) = self.spoil_frames.as_mut() {
                let flat: Vec<i64> = (0..steps).map(|t| i64::from(verdict(t).0.frames)).collect();
                rows(a.as_slice_mut()?, *env, steps, &flat);
            }
            if let Some(a) = self.spoil_left.as_mut() {
                let flat: Vec<f32> = (0..steps).map(|t| verdict(t).0.left).collect();
                rows(a.as_slice_mut()?, *env, steps, &flat);
            }
            let holds: [(_, fn(&HitVerdict<ZeldaAction>) -> bool); 4] = [
                (&mut self.hit_judged, |v| v.refused.is_some()),
                (&mut self.hit_refused, |v| v.refused == Some(true)),
                (&mut self.hit_wrong, |v| v.wrong),
                (&mut self.hit_clean, |v| v.clean),
            ];
            for (array, holds) in holds {
                let Some(a) = array.as_mut() else { continue };
                let dst = &mut a.as_slice_mut()?[*env * steps * JOINT..(*env + 1) * steps * JOINT];
                dst.fill(false);
                for (row, dst) in r.hit.iter().zip(dst.as_chunks_mut::<JOINT>().0) {
                    for v in row.judged.iter().filter(|v| holds(v)) {
                        dst[joint_index(v.action)] = true;
                    }
                }
            }
            if let Some(a) = self.hit_edits.as_mut() {
                let flat: Vec<bool> = (0..steps).map(|t| r.hit.get(t).is_some_and(|h| h.edits)).collect();
                rows(a.as_slice_mut()?, *env, steps, &flat);
            }
            if let Some(a) = self.hit_sure.as_mut() {
                let flat: Vec<bool> = (0..steps).map(|t| r.hit.get(t).is_some_and(|h| h.sure)).collect();
                rows(a.as_slice_mut()?, *env, steps, &flat);
            }
            if let Some(a) = self.hit_replaced.as_mut() {
                let flat: Vec<bool> = (0..steps).map(|t| r.hit.get(t).is_some_and(|h| h.replaced)).collect();
                rows(a.as_slice_mut()?, *env, steps, &flat);
            }
            if let Some(a) = self.hit_frames.as_mut() {
                let flat: Vec<i64> = (0..steps).map(|t| r.hit.get(t).map_or(0, |h| i64::from(h.frames))).collect();
                rows(a.as_slice_mut()?, *env, steps, &flat);
            }
        }
        Ok(())
    }
}

/// `EnvPool(record=...)` as recording options; an unknown key or a bad value is a `ValueError`.
fn record_options(record: Option<&Bound<'_, PyDict>>) -> PyResult<Option<Arc<::replay::RecordOptions>>> {
    let Some(record) = record else {
        return Ok(None);
    };
    let mut options = ::replay::RecordOptions {
        embed_start: true,
        meta: serde_json::json!({}),
        ..Default::default()
    };
    for (key, value) in record.iter() {
        let key: String = key.extract()?;
        let bad = |want: &str| PyValueError::new_err(format!("record[{key:?}] must be {want}, not {value:?}"));
        match key.as_str() {
            "state" => {
                options.embed_start = match value.extract::<String>().ok().as_deref() {
                    Some("embed") => true,
                    Some("path") => false,
                    _ => return Err(bad("'embed' or 'path'")),
                }
            }
            "rewards" => options.rewards = value.extract().map_err(|_| bad("a bool"))?,
            "keyframe_frames" => {
                options.keyframe_frames = value.extract().map_err(|_| bad("a frame count"))?
            }
            "meta" => {
                let text: String = value.extract().map_err(|_| bad("a JSON object as text"))?;
                options.meta = match serde_json::from_str(&text) {
                    Ok(meta @ serde_json::Value::Object(_)) => meta,
                    _ => return Err(bad("a JSON object as text")),
                }
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown record key {key:?} (state, rewards, keyframe_frames, meta)"
                )));
            }
        }
    }
    Ok(Some(Arc::new(options)))
}

fn event_dict<'py>(
    py: Python<'py>,
    env: usize,
    event: &ZeldaEvent,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("env", env)?;
    match event {
        ZeldaEvent::Episode { info, job } => {
            d.set_item("type", "episode")?;
            d.set_item("info", json_to_py(py, &info.to_json())?)?;
            d.set_item("job", job)?;
        }
        ZeldaEvent::Eval(record) => {
            d.set_item("type", "eval")?;
            d.set_item("record", json_to_py(py, &record.to_json())?)?;
        }
        ZeldaEvent::Run(result) => {
            d.set_item("type", "run")?;
            d.set_item("result", json_to_py(py, &result.to_json())?)?;
        }
        ZeldaEvent::Room(r) => {
            d.set_item("type", "room")?;
            d.set_item("specialist", &*r.specialist)?;
            d.set_item("level", r.level)?;
            d.set_item("room", r.room)?;
            d.set_item("in_cave", r.in_cave)?;
            d.set_item("rooms", r.rooms)?;
            d.set_item("health", r.health)?;
            d.set_item("max_health", r.max_health)?;
            d.set_item("stalled", r.stalled)?;
            d.set_item("cheated", json_to_py(py, &cheated_json(&r.cheated))?)?;
        }
        ZeldaEvent::Replay { job, data } => {
            d.set_item("type", "replay")?;
            d.set_item("job", job)?;
            d.set_item("data", PyBytes::new(py, data))?;
        }
    }
    Ok(d)
}

/// A recorded episode as a dict (see `EnvPool.poll_plays`).
fn play_dict<'py>(
    py: Python<'py>,
    layout: &ObsLayout,
    env: usize,
    play: &Play<ZeldaAction>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = play.steps();
    let d = PyDict::new(py);
    d.set_item("env", env)?;
    d.set_item("job", play.job)?;
    d.set_item("policy", PyArray::from_slice(py, &play.policy))?;
    let actions: Vec<i64> = play.actions.iter().flatten().copied().collect();
    d.set_item("actions", PyArray::from_vec(py, actions).reshape([n, 3])?)?;
    let column = |f: fn(&pool::rollout::Decision) -> f32| -> Vec<f32> { play.decisions.iter().map(f).collect() };
    d.set_item("log_prob", PyArray::from_vec(py, column(|d| d.log_prob)))?;
    d.set_item("entropy", PyArray::from_vec(py, column(|d| d.entropy)))?;
    d.set_item("value", PyArray::from_vec(py, column(|d| d.value)))?;
    d.set_item("act_log_prob", PyArray::from_vec(py, column(|d| d.act_log_prob)))?;
    d.set_item("act_entropy", PyArray::from_vec(py, column(|d| d.act_entropy)))?;
    if let Some(obs) = &play.obs {
        let o = PyDict::new(py);
        for (key, column) in layout.keys().iter().zip(&obs.columns) {
            let mut shape = vec![n];
            shape.extend(&key.shape);
            let array = match column {
                Column::I64(c) => PyArray::from_slice(py, c).reshape(shape)?.into_any(),
                Column::F32(c) => PyArray::from_slice(py, c).reshape(shape)?.into_any(),
                Column::Bool(c) => PyArray::from_slice(py, c).reshape(shape)?.into_any(),
            };
            o.set_item(&key.name, array)?;
        }
        d.set_item("obs", o)?;
    }
    Ok(d)
}

#[pymethods]
impl PyEnvPool {
    /// `num_envs` envs of `task` on `threads` worker threads (env `i` on thread `i % threads`), env `i` seeded
    /// from (`seed`, `i`); `fps > 0` paces every env's real frames.  `record` (None: off) records every
    /// episode or run as a TFREPLAY file, reported as a `replay` event when it ends: a dict with `state`
    /// ('embed', the default: a replay that starts from a state file carries it; 'path': it names it),
    /// `rewards` (a bool: the optional reward stream; the decisions, targets and masks are always recorded),
    /// `keyframe_frames` (a keyframe state once that many frames ran since the last; 0: none) and `meta` (the
    /// JSON text of the replay's META base object).
    #[new]
    #[pyo3(signature = (task, num_envs, threads=None, seed=0, fps=0.0, record=None))]
    fn new(
        py: Python<'_>,
        task: &Bound<'_, PyAny>,
        num_envs: usize,
        threads: Option<usize>,
        seed: u64,
        fps: f64,
        record: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let threads = threads.unwrap_or_else(|| {
            num_envs.min(std::thread::available_parallelism().map_or(1, |n| n.get()))
        });
        let mut opts = PoolOptions::new(num_envs, threads, seed);
        opts.fps = fps;
        opts.frame_shape = FRAME_SHAPE;
        opts.record = record_options(record)?;
        build(py, task, opts)
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.pool.num_envs()
    }

    #[getter]
    fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Envs neither finished (no job left) nor failed.
    #[getter]
    fn active(&self) -> usize {
        self.pool.active()
    }

    /// Policy names in policy-index order (the chain's specialists; the task's specialist otherwise).
    #[getter]
    fn policies(&self) -> Vec<String> {
        self.policies.clone()
    }

    /// The train pool's shaping scale (every non-terminal reward and penalty is multiplied by it); None for eval
    /// and chain pools.
    #[getter]
    fn shaping(&self) -> Option<f64> {
        self.shaping.as_ref().map(ShapingDial::get)
    }

    /// Sets the train pool's shaping scale (in [0, 1]); steps taken after the call use it.
    fn set_shaping(&self, scale: f64) -> PyResult<()> {
        let dial = self
            .shaping
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("set_shaping needs a TrainTask pool"))?;
        if !(0.0..=1.0).contains(&scale) {
            return Err(PyValueError::new_err(format!("shaping scale {scale} is not in [0, 1]")));
        }
        dial.set(scale);
        Ok(())
    }

    /// The seed start states (labels) a train pool's resets draw from (what `set_start_weights` weighs); empty for
    /// eval and chain pools and a train pool pinned to one `start_state`.
    #[getter]
    fn start_states(&self) -> Vec<String> {
        self.start_weights
            .as_ref()
            .map_or_else(Vec::new, |(_, states)| states.clone())
    }

    /// Sets the train pool's seed-state weights (prioritized level replay): {seed state label: weight}, every weight
    /// finite and ≥ 0, not all 0 (unlisted states get 0); None goes back to each env's failure-weighted draws.
    /// Resets after the call draw their seed state by these weights; harvested states and curriculum starts don't
    /// change, and health/items stay randomized per reset.
    #[pyo3(signature = (weights))]
    fn set_start_weights(&self, weights: Option<HashMap<String, f64>>) -> PyResult<()> {
        let (shared, states) = self.start_weights.as_ref().ok_or_else(|| {
            PyValueError::new_err("set_start_weights needs a TrainTask pool that draws its start states")
        })?;
        if let Some(weights) = &weights {
            for (state, w) in weights {
                if !states.contains(state) {
                    return Err(PyValueError::new_err(format!(
                        "{state:?} is not a seed start state of this pool ({states:?})"
                    )));
                }
                if !(w.is_finite() && *w >= 0.0) {
                    return Err(PyValueError::new_err(format!(
                        "start weight {w} of {state:?} is not a finite number >= 0"
                    )));
                }
            }
            if !weights.values().any(|w| *w > 0.0) {
                return Err(PyValueError::new_err("start weights are all 0"));
            }
        }
        shared.set(weights);
        Ok(())
    }

    /// 'train', 'eval' or 'chain'.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.kind {
            Kind::Train => "train",
            Kind::Eval => "eval",
            Kind::Chain => "chain",
        }
    }

    /// The observation layout: key → `{'shape': [...], 'dtype': 'int64' | 'float32' | 'bool'}` (what
    /// `rollout` buffers and `poll_plays` observations hold, per row).
    #[getter]
    fn obs_spec<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for key in self.pool.layout().keys() {
            let spec = PyDict::new(py);
            spec.set_item("shape", key.shape.clone())?;
            spec.set_item("dtype", key.dtype.numpy())?;
            out.set_item(&key.name, spec)?;
        }
        Ok(out)
    }

    /// The pool's observations have the wand's two keys: a 100% task's (`items: {wand}`).
    #[getter]
    fn wand(&self) -> bool {
        self.pool.layout() == layout(true)
    }

    /// Rolls every active env out `steps` decisions on the worker threads, the Rust `policies` (one
    /// `_native.Policy` per policy index) acting inside the pool with keyed noise (argmax with
    /// `deterministic`), GIL released. Writes each env at its env id row of `out`:
    /// `obs` {key: `[n, steps+1, *shape]`} for every observation key (row `steps`: where the next rollout
    /// resumes), `starts` `[n, steps+1]` float32 (1 where the row starts an episode) and, per decision,
    /// `actions` `[n, steps, 3]` int64, `logp_ent_val` `[n, steps, 3]` float32 (the Rust policy's log-prob,
    /// entropy, value), `rewards`, `frames`, `bootstrap_value` `[n, steps]` float32, and optionally
    /// `interrupts`, `job`, `step` int64 and `terminated`, `truncated` bool. Episode infos arrive through
    /// `poll_events`. Returns the number of envs rolled out.
    ///
    /// `search` (train pools only; docs/rust-actor.md "Search"): None, or a dict of Gumbel search settings
    /// (`candidates` 8, `simulations` 16, `futures` 4, `depth` 6, `gamma` 0.99, `c_visit` 50.0, `c_scale` 0.1,
    /// `fraction` 1.0, `perturb_rng` True). A searched decision executes the search's action (`actions`;
    /// `logp_ent_val` is the policy's log-prob, entropy and value of it). Optional search buffers, written whenever
    /// present (unsearched rows: false, 0, NaN, -1, 0): `search_mask` `[n, steps]` bool, `search_policy`
    /// `[n, steps, 352]` float32 (the improved policy over joint actions `kind * 32 + direction * 4 + duration`),
    /// `search_q` `[n, steps, k]` float32 (each candidate's mean return, NaN if never evaluated),
    /// `search_actions` `[n, steps, k, 3]` int64 (the candidates), `search_value` `[n, steps]` float32 (the
    /// search's root value).
    ///
    /// Per decision, written when present: `health_lost` `[n, steps]` float32 (hearts its step lost, net), `hits`
    /// `[n, steps]` int64 (monster hits it dealt), `blocked` `[n, steps]` bool (a Bubble's touch landed in it: the
    /// sword blocked, no health lost; round 38), `beam_lined` `[n, steps]` int64 (the directions a sword shot fired
    /// from its state would meet a monster out of melee range: `zelda::beams::lined_up` as `Direction` bits, E 1, W
    /// 2, S 4, N 8; round 39), `calm` `[n, steps]` bool, `progress` and `waste` `[n, steps]` float32
    /// (the aimless score's: the decision was calm, the frames of progress it made toward the goal, the frames it
    /// added to its stretch's waste; `zelda::aimless`, round 38). `tried` (train pools only; docs/lab.md "Auxiliary
    /// targets"): None,
    /// or `{'candidates': K, 'share': P}`: on a share P of the decisions (drawn by the decision's key) the policy's
    /// next K candidates after the action taken are tried in the env (the game's own future; the decision is
    /// unchanged), written to `tried_actions` `[n, steps, K, 3]` int64, `tried_lost` `[n, steps, K]` int64 (1:
    /// it lost health, 0: it didn't; -1 / -1 where nothing was tried), `tried_blocked` likewise (1: a Bubble's touch
    /// landed in it) and `tried_frames` `[n, steps]` int64 (the
    /// frames the decision's trials emulated). `spoil_aid` (train pools only; a teacher aid and never the full model's,
    /// `docs/spoil-aid.md`): None, 'label' (every decision with a live weapon bomb and a swing offered is judged for
    /// the labels, its swings in descending probability until under 2% is left unjudged: `spoil_vetoed` and
    /// `spoil_judged` `[n, steps]` int64 (bits over `SPOIL_AID_JOINTS`), `spoil_frames` `[n, steps]` int64,
    /// `spoil_left` `[n, steps]` float32 (the probability left on unjudged swings); the actions unchanged) or 'act'
    /// (also the draw judged and a vetoed one replaced by the decision's next alternative that isn't,
    /// `spoil_replaced` `[n, steps]` bool). `hit_aid` (train pools only; a teacher aid and never the full model's,
    /// docs/rust-actor.md "The hit aid"): None, or `{'aid': 'hits:K:S:R:A:N', 'act': bool, 'plain': [(level, room,
    /// in_cave)], 'sure_plain': [...], 'teacher': policy}`: every decision outside the `plain` rooms is judged for the labels, the likeliest
    /// actions of `teacher` (None: of the policy acting) first (`pool::rollout::HitRollout`): `hit_judged`,
    /// `hit_refused` and `hit_wrong` `[n, steps, 352]` bool over the joint actions (judged for hits; refused; out of the
    /// room by a wrong way), `hit_edits` `[n, steps]` bool (the label is one to edit),
    /// `hit_sure` (the teacher is sure of what was refused: its label is to be the actions of `hit_clean` alone; not in
    /// the `sure_plain` rooms) and `hit_frames` `[n, steps]` int64; with `act` a refused draw is replaced as a play's is
    /// (`hit_replaced` `[n, steps]` bool). It comes after `spoil_aid`. Neither goes with `search`.
    #[pyo3(signature = (policies, steps, out, deterministic=false, search=None, tried=None, spoil_aid=None, hit_aid=None))]
    #[allow(clippy::too_many_arguments)]
    fn rollout(
        &self,
        py: Python<'_>,
        policies: Vec<Bound<'_, PyAny>>,
        steps: usize,
        out: &Bound<'_, PyDict>,
        deterministic: bool,
        search: Option<&Bound<'_, PyDict>>,
        tried: Option<&Bound<'_, PyDict>>,
        spoil_aid: Option<&str>,
        hit_aid: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<usize> {
        self.check_policies(&policies)?;
        let others = tried.map(try_others).transpose()?;
        if others.is_some() && !matches!(self.kind, Kind::Train) {
            return Err(PyValueError::new_err("tried needs a TrainTask pool"));
        }
        let spoil = match spoil_aid {
            None => None,
            Some("label") => Some(SpoilAid::Label),
            Some("act") => Some(SpoilAid::Act),
            Some(other) => return Err(PyValueError::new_err(format!("spoil_aid {other:?}: 'label' or 'act'"))),
        };
        if spoil.is_some() && (!matches!(self.kind, Kind::Train) || search.is_some()) {
            return Err(PyValueError::new_err("spoil_aid needs a TrainTask pool and no search"));
        }
        if spoil.is_some() && self.wand() {
            return Err(PyValueError::new_err(
                "spoil_aid judges the sword's swings and arrows, not the wand's (items: {wand}): a wand swing that \
                 spoils a bomb would pass unjudged",
            ));
        }
        if hit_aid.is_some() && (!matches!(self.kind, Kind::Train) || search.is_some()) {
            return Err(PyValueError::new_err("hit_aid needs a TrainTask pool and no search"));
        }
        let (hits, teacher) = hit_aid.map(HitArgs::read).transpose()?.unzip();
        let tried_k = others.map_or(0, |o| o.candidates as usize);
        // The labelling teacher, where there is one, last: an actor of its own.
        let acting = policies.len();
        let mut networks = policies;
        if let Some(teacher) = teacher.flatten() {
            self.check_policies(std::slice::from_ref(&teacher))?;
            networks.push(teacher);
        }
        let taught = networks.len() > acting;
        let (nets, external) = split_policies(&networks)?;
        // Training samples from the unmodified policy (PPO needs it); act modes are for plays.
        let mode = if deterministic { ActMode::ARGMAX } else { ActMode::SAMPLE };
        if let Some((queue, which, leases)) = external {
            if search.is_some() {
                return Err(PyValueError::new_err("search needs Rust networks (an ExternalPolicy has no search)"));
            }
            self.check_queue(&queue)?;
            let hybrid = |which: &[Net]| {
                let native = PolicyActor::new(self.pool.layout(), nets.clone(), vec![mode; nets.len()])?;
                HybridActor::new(native, queue.clone(), which.to_vec(), vec![mode; which.len()], leases.clone())
            };
            let actor = Arc::new(hybrid(&which[..acting]).map_err(PyValueError::new_err)?);
            let teacher = taught.then(|| hybrid(&which[acting..])).transpose().map_err(PyValueError::new_err)?;
            let hits = hits.map(|h| h.rollout(teacher));
            let n = self.pool.num_envs();
            let mut buffers = RolloutOut::borrow(out, self.pool.layout(), n, steps, None, tried_k)?;
            let rollouts = interruptible(
                py,
                || self.pool.rollout_aided(steps, actor, others, spoil, hits),
                || self.pool.cancel_rollouts(),
            )?
            .map_err(pool_err)?;
            buffers.write(&rollouts)?;
            return Ok(rollouts.len());
        }
        let native = |nets: &[Arc<policy::Policy>]| {
            PolicyActor::new(self.pool.layout(), nets.to_vec(), vec![mode; nets.len()]).map_err(PyValueError::new_err)
        };
        let actor = Arc::new(native(&nets[..acting])?);
        let teacher = taught.then(|| native(&nets[acting..])).transpose()?;
        let hits = hits.map(|h| h.rollout(teacher));
        let search = search.map(search_config).transpose()?;
        if search.is_some() && !matches!(self.kind, Kind::Train) {
            return Err(PyValueError::new_err("search needs a TrainTask pool"));
        }
        let n = self.pool.num_envs();
        let mut buffers =
            RolloutOut::borrow(out, self.pool.layout(), n, steps, search.as_ref().map(|s| s.candidates), tried_k)?;
        // Ctrl-C (on the main thread) cancels the rollout before its next step or search simulation and raises
        // KeyboardInterrupt; the envs stay ready.
        let planner = match search {
            None => None,
            Some(config) => Some(Arc::new(
                GumbelSearch::new(self.pool.layout(), actor.clone(), config).map_err(PyValueError::new_err)?,
            )),
        };
        let rollouts = interruptible(
            py,
            || match (planner, others) {
                (None, others) => self.pool.rollout_aided(steps, actor, others, spoil, hits),
                (Some(planner), None) => self.pool.rollout_planned(steps, actor, planner),
                (Some(planner), Some(others)) => self.pool.rollout_planned_trying(steps, actor, planner, others),
            },
            || self.pool.cancel_rollouts(),
        )?
        .map_err(pool_err)?;
        buffers.write(&rollouts)?;
        Ok(rollouts.len())
    }

    /// Lets every env act on its own with the Rust `policies` (one `_native.Policy` per policy index), decision
    /// after decision on the worker threads, until the task's jobs run out (eval jobs, chain seeds). Each policy
    /// acts by its act mode (`act`: one spelling for every policy or one per policy; default `sample`;
    /// `act_mode` parses them, docs/rust-actor.md "Act modes"): sampled with keyed noise (job, decision), argmax,
    /// or a rule over the joint distribution; `escape` and `relax` read the env's count of decisions without
    /// progress, `low` Link's health.
    /// Returns at once; follow it with `poll_events`,
    /// `poll_plays`, `active` and `wait_idle`. A chain run that ends with `hold_finished_frame` parks its env
    /// until `set_hold(env, False)`. `record`: None, 'actions' or 'observations' (see `poll_plays`).
    /// `replay` {job: [n, 3] actions}: replay those recorded episodes instead (the policies score the recorded
    /// actions, under `act` too; a job outside `replay` or a replay running past its actions fails the env). Every
    /// decision's whole action distribution is kept for the env's recording (round 40: replays always record the
    /// decisions; it costs the other kinds' heads per decision). Every decision's acting log-prob and entropy
    /// (`poll_plays` `act_log_prob`/`act_entropy`, the eval and chain records' decision statistics) are computed
    /// from the joint distribution. After `play` the pool only plays (`rollout` and another `play` raise).
    #[pyo3(signature = (policies, act=None, record=None, replay=None))]
    fn play(
        &self,
        py: Python<'_>,
        policies: Vec<Bound<'_, PyAny>>,
        act: Option<&Bound<'_, PyAny>>,
        record: Option<&str>,
        replay: Option<HashMap<i64, Bound<'_, PyAny>>>,
    ) -> PyResult<()> {
        let record = match record {
            None => Record::Off,
            Some("actions") => Record::Actions,
            Some("observations") => Record::Observations,
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "record must be None, 'actions' or 'observations', not {other:?}"
                )));
            }
        };
        self.check_policies(&policies)?;
        let (nets, external) = split_policies(&policies)?;
        let count = policies.len();
        let modes: Vec<ActMode> = match act {
            None => vec![ActMode::SAMPLE; count],
            Some(a) => match a.extract::<String>() {
                Ok(all) => vec![parse_act_mode(&all)?; count],
                Err(_) => {
                    let each: Vec<String> = a.extract()?;
                    if each.len() != count {
                        return Err(PyValueError::new_err(format!(
                            "{} act modes for {} policies",
                            each.len(),
                            count
                        )));
                    }
                    each.iter().map(|m| parse_act_mode(m)).collect::<PyResult<_>>()?
                }
            },
        };
        if let Some((queue, which, leases)) = external {
            self.check_queue(&queue)?;
            if replay.is_some() {
                return Err(PyValueError::new_err(
                    "replays need Rust networks (an ExternalPolicy can't score a recorded action)",
                ));
            }
            let native_modes = which
                .iter()
                .zip(&modes)
                .filter(|(n, _)| matches!(n, Net::Native(_)))
                .map(|(_, m)| *m)
                .collect();
            let native = PolicyActor::new(self.pool.layout(), nets, native_modes)
                .map_err(PyValueError::new_err)?
                .with_acting(true)
                .with_distributions(true);
            let actor = HybridActor::new(native, queue, which, modes, leases).map_err(PyValueError::new_err)?;
            return py.detach(|| self.pool.play(Arc::new(actor), record)).map_err(pool_err);
        }
        let actor = match replay {
            None => PolicyActor::new(self.pool.layout(), nets, modes),
            Some(plays) => {
                let mut actions = HashMap::new();
                for (job, a) in plays {
                    let a = as_int64(py, &a, &format!("replay actions of job {job}"))?;
                    if a.shape().len() != 2 || a.shape()[1] != 3 {
                        return Err(PyValueError::new_err(format!(
                            "replay actions of job {job} must be [n, 3], got {:?}",
                            a.shape()
                        )));
                    }
                    let flat = a.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
                    actions.insert(job, flat.as_chunks::<3>().0.to_vec());
                }
                PolicyActor::replay(self.pool.layout(), nets, modes, actions)
            }
        }
        .map_err(PyValueError::new_err)?
        .with_acting(true)
        .with_distributions(true);
        py.detach(|| self.pool.play(Arc::new(actor), record))
            .map_err(pool_err)
    }

    /// Waits (GIL released) until no env is running (all finished, failed or parked) or `timeout` seconds pass;
    /// returns whether none is. Raises an env's failure.
    #[pyo3(signature = (timeout=None))]
    fn wait_idle(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<bool> {
        // An infinite or unrepresentable timeout waits like None (Python's usual spelling of "no timeout"); NaN
        // and negative ones don't wait.
        let deadline = timeout
            .filter(|t| *t != f64::INFINITY)
            .and_then(|t| Duration::try_from_secs_f64(t.max(0.0)).ok())
            .and_then(|d| Instant::now().checked_add(d));
        let tick = Duration::from_millis(50);
        loop {
            let wait = match deadline {
                Some(d) => d.saturating_duration_since(Instant::now()).min(tick),
                None => tick,
            };
            if py.detach(|| self.pool.wait_idle(Some(wait))).map_err(pool_err)? {
                return Ok(true);
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Ok(false);
            }
            py.check_signals()?;
        }
    }

    /// Episodes `play(record=...)` finished since the last call, as dicts: `env`, `job` (the episode's key: an
    /// eval job's seed, a chain run's seed), per decision `policy` [n] int64, `actions` [n, 3] int64,
    /// `log_prob`, `entropy`, `value` [n] float32 (the acting policy's), and with 'observations' `obs`
    /// {key: [n, *shape]} (what each decision saw).
    fn poll_plays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for (env, play) in self.pool.poll_plays() {
            list.append(play_dict(py, self.pool.layout(), env, &play)?)?;
        }
        Ok(list)
    }

    /// Renders env `env`'s frames from its next emulated frame on (or stops).
    fn set_render(&self, env: usize, on: bool) -> PyResult<()> {
        self.pool.set_render(env, on).map_err(pool_err)
    }

    /// Holds env `env`'s latest frame (no new frames publish) until released with `on=False`.
    fn set_hold(&self, env: usize, on: bool) -> PyResult<()> {
        self.pool.set_hold(env, on).map_err(pool_err)
    }

    /// Pauses (or resumes) every env before its next real emulated frame (a step in progress stops mid-step).
    fn set_paused(&self, on: bool) {
        self.pool.set_paused(on);
    }

    /// Paces env `env` at `fps` real frames per second (`<= 0`: unthrottled).
    fn set_fps(&self, env: usize, fps: f64) -> PyResult<()> {
        self.pool.set_fps(env, fps).map_err(pool_err)
    }

    /// A chain pool's run-time clips switch (round 22): `True`/`False` for every run started from now on (and, for
    /// a `ChainTask(clips_live=True)`, the runs in progress from their next decision); None: each run its route's
    /// (`ChainTask(clips=...)`). A ValueError for a train or eval pool.
    #[pyo3(signature = (on))]
    fn set_clips_allowed(&self, on: Option<bool>) -> PyResult<()> {
        match &self.clips_switch {
            Some(switch) => {
                switch.set(on);
                Ok(())
            }
            None => Err(PyValueError::new_err("only a chain pool has a run-time clips switch to set")),
        }
    }

    /// What `set_clips_allowed` set last (None: each run its route's; also for train and eval pools).
    #[getter]
    fn clips_allowed(&self) -> Option<bool> {
        self.clips_switch.as_ref().and_then(ClipsSwitch::get)
    }

    /// Env `env`'s latest frame if newer than counter `since`: `(counter, frame)` with a (240, 256, 3) uint8
    /// array (written into `out` when given), else None.
    #[pyo3(signature = (env, since=0, out=None))]
    fn frame<'py>(
        &self,
        py: Python<'py>,
        env: usize,
        since: u64,
        out: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Option<(u64, Bound<'py, PyAny>)>> {
        let array = match out {
            Some(a) => {
                let a = a.cast_into::<PyArrayDyn<u8>>().map_err(|_| {
                    PyTypeError::new_err(format!("frame out must be a uint8 array of shape {FRAME_SHAPE:?}"))
                })?;
                if a.shape() != FRAME_SHAPE || !a.is_c_contiguous() {
                    return Err(PyValueError::new_err(format!(
                        "frame out must be a C-contiguous {FRAME_SHAPE:?} uint8 array, got {:?}{}",
                        a.shape(),
                        if a.is_c_contiguous() { "" } else { " (not C-contiguous)" }
                    )));
                }
                a
            }
            None => PyArray::<u8, _>::zeros(py, FRAME_SHAPE, false)
                .to_dyn()
                .clone(),
        };
        let counter = {
            let mut rw = array
                .try_readwrite()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let buf = rw.as_slice_mut().map_err(|e| {
                PyValueError::new_err(format!("frame buffer must be C-contiguous and aligned: {e}"))
            })?;
            self.pool.frame(env, since, buf).map_err(pool_err)?
        };
        Ok(counter.map(|c| (c, array.into_any())))
    }

    /// Frames env `env` has published (0: none yet).
    fn frame_counter(&self, env: usize) -> PyResult<u64> {
        self.pool.frame_counter(env).map_err(pool_err)
    }

    /// Frames env `env` has emulated in `play` so far, shown or not.
    fn emulated_frames(&self, env: usize) -> PyResult<u64> {
        Ok(self.pool.control(env).map_err(pool_err)?.emulated_frames())
    }

    /// Events since the last call, as dicts with `env` and `type`: `episode` (`info`: the terminal step's info, `job`:
    /// the episode's job key, its rollout rows' `job`),
    /// `eval` (`record`), `run` (`result`: the RunResult dict), `room` (`specialist`, `level`, `room`, `in_cave`,
    /// `rooms`: rooms entered so far in the episode or run, `health`, `max_health`, `stalled`, `cheated`) and
    /// `movie` (`origin`, `buttons`, `pokes`).
    fn poll_events<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for (env, event) in self.pool.poll_events() {
            list.append(event_dict(py, env, &event)?)?;
        }
        Ok(list)
    }

    /// The training curriculum's progress (`curriculum.json`), or None without a curriculum.
    fn curriculum_progress<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(c) = &self.curriculum else {
            return Ok(None);
        };
        let value = serde_json::to_value(c.lock().progress()).expect("progress serializes");
        json_to_py(py, &value).map(Some)
    }

    /// Stops and joins the workers (idempotent).
    fn close(&self, py: Python<'_>) {
        py.detach(|| self.pool.close());
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _ty: Option<&Bound<'_, PyAny>>,
        _value: Option<&Bound<'_, PyAny>>,
        _tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.close(py);
        false
    }
}

/// `EnvPool.rollout`'s `hit_aid`, but its teacher: the rest of a [`HitRollout`].
struct HitArgs {
    foresight: policy::act::Foresight,
    act: bool,
    plain: Vec<u32>,
    sure_plain: Vec<u32>,
}

impl HitArgs {
    /// (the settings, the network that labels: None, the acting one).
    fn read<'py>(d: &Bound<'py, PyDict>) -> PyResult<(HitArgs, Option<Bound<'py, PyAny>>)> {
        let rooms = |value: Bound<'py, PyAny>| -> PyResult<Vec<u32>> {
            let rooms: Vec<(u8, u8, bool)> = value.extract()?;
            Ok(rooms.into_iter().map(|(l, r, cave)| room_number(zelda::MapLocation::new(l, r, cave))).collect())
        };
        let (mut foresight, mut act, mut teacher) = (None, false, None);
        let (mut plain, mut sure_plain) = (Vec::new(), Vec::new());
        for (key, value) in d.iter() {
            match key.extract::<String>()?.as_str() {
                "aid" => {
                    let text: String = value.extract()?;
                    let mode = parse_act_mode(&format!("sample+{text}"))?;
                    foresight = mode.foresight.filter(|f| f.aid.is_some());
                }
                "act" => act = value.extract()?,
                "plain" => plain = rooms(value)?,
                "sure_plain" => sure_plain = rooms(value)?,
                "teacher" => teacher = Some(value).filter(|t| !t.is_none()),
                other => return Err(PyValueError::new_err(format!("unknown hit_aid key {other:?} (aid, act, plain, sure_plain, teacher)"))),
            }
        }
        let foresight = foresight.ok_or_else(|| PyValueError::new_err("hit_aid needs 'aid': 'hits:K:S:R:A:N'"))?;
        Ok((HitArgs { foresight, act, plain, sure_plain }, teacher))
    }

    fn rollout<Ac>(self, teacher: Option<Ac>) -> HitRollout<Ac> {
        let (teacher, HitArgs { foresight, act, plain, sure_plain }) = (teacher.map(Arc::new), self);
        HitRollout { foresight, act, teacher, plain, sure_plain }
    }
}

/// The Rust networks of `policies` (each a `_native.Policy` or `_native.ExternalPolicy`) and, when some are
/// external, their queue, which network acts for each policy index (one queue per call) and the external ones'
/// leases (the actor holds them: its networks stay served while it lives).
#[allow(clippy::type_complexity)]
fn split_policies(
    policies: &[Bound<'_, PyAny>],
) -> PyResult<(Vec<Arc<policy::Policy>>, Option<(Arc<ExternalQueue>, Vec<Net>, Vec<Arc<ModelLease>>)>)> {
    let mut native = Vec::new();
    let mut which = Vec::new();
    let mut leases = Vec::new();
    let mut queue: Option<Arc<ExternalQueue>> = None;
    for p in policies {
        if let Ok(p) = p.cast::<PyPolicy>() {
            which.push(Net::Native(native.len()));
            native.push(p.get().inner.clone());
        } else if let Ok(e) = p.cast::<PyExternalPolicy>() {
            let e = e.get();
            match &queue {
                None => queue = Some(e.queue.clone()),
                Some(q) if Arc::ptr_eq(q, &e.queue) => {}
                Some(_) => return Err(PyValueError::new_err("every ExternalPolicy of a pool call needs the same queue")),
            }
            which.push(Net::External(e.lease.model()));
            leases.push(e.lease.clone());
        } else {
            return Err(PyTypeError::new_err("a policy must be a _native.Policy or a _native.ExternalPolicy"));
        }
    }
    Ok((native, queue.map(|q| (q, which, leases))))
}

/// (level, room, in_cave) tuples, for Python.
pub fn rooms(locations: &[zelda::MapLocation]) -> Vec<(u8, u8, bool)> {
    locations.iter().map(|l| room_of(*l)).collect()
}

impl PyEnvPool {
    /// The pool acts with one policy per name in `policies` (a train pool: its specialist; a chain pool: its
    /// configs): a list of another length is refused before any env runs (an env would fail on its first decision
    /// and stay failed), and so is a network that knows the magic wand on a task without it, or the other way round:
    /// the one plays swings it was never trained to give, the other never swings the wand it was offered.
    fn check_policies(&self, policies: &[Bound<'_, PyAny>]) -> PyResult<()> {
        if policies.len() != self.policies.len() {
            return Err(PyValueError::new_err(format!(
                "the pool has {} policies {:?}, got {}",
                self.policies.len(),
                self.policies,
                policies.len()
            )));
        }
        for ((policy, name), &offered) in policies.iter().zip(&self.policies).zip(&self.offers_wand) {
            let reads = match policy.cast::<PyExternalPolicy>() {
                Ok(served) => served.get().wand,
                // A Rust network has none of the wand's keys: only a `hitnet` does, and that is served.
                Err(_) => Some(false),
            };
            if reads.is_some_and(|reads| reads != offered) {
                return Err(PyValueError::new_err(format!(
                    "{name}: its task offers the magic wand (items: {{wand}}): {offered}; the network given for it knows \
                     the wand: {}",
                    !offered
                )));
            }
        }
        Ok(())
    }

    /// The server's networks read the observation the pool's envs build: a queue of the other layout is refused.
    fn check_queue(&self, queue: &ExternalQueue) -> PyResult<()> {
        if queue.layout() == &**self.pool.layout() {
            return Ok(());
        }
        Err(PyValueError::new_err(format!(
            "the pool's observations have the wand's keys: {}; the networks are served on a queue where that is {} \
             (triforce.nets.serve.default_server(wand=...))",
            self.wand(),
            !self.wand()
        )))
    }

    pub(crate) fn env_count(&self) -> usize {
        self.pool.num_envs()
    }

    /// For the replay feed's thread (no interpreter lock needed): waits up to `timeout` for the pool to go
    /// idle, then takes its events and returns the recordings of the runs and episodes that finished, as
    /// (job, TFREPLAY bytes, the run-time clips switch a chain run started with: its `run` event's `clips`).  The
    /// other events are dropped.  An env's failure is the error.
    pub(crate) fn take_replays(&self, timeout: Duration) -> Result<Vec<(i64, Vec<u8>, Option<bool>)>, String> {
        self.pool.wait_idle(Some(timeout)).map_err(|e| e.to_string())?;
        let mut clips = HashMap::new();
        let mut replays = Vec::new();
        for (_, event) in self.pool.poll_events() {
            match event {
                ZeldaEvent::Run(result) => {
                    if let Some(seed) = result.seed {
                        clips.insert(seed as i64, result.clips);
                    }
                }
                ZeldaEvent::Replay { job, data } => replays.push((job, data)),
                _ => {}
            }
        }
        Ok(replays.into_iter().map(|(job, data)| (job, data, clips.get(&job).copied())).collect())
    }

    pub(crate) fn pause(&self, on: bool) {
        self.pool.set_paused(on);
    }
}

//! Go-Explore (`triforce/explore.py`): `Explorer` over one specialist's env, `AcceptSpec` for route-state builds,
//! and `explore_states`, which explores many start states on threads and writes their trajectories.

use crate::config::extract_config;
use crate::context::{self, TfzStore};
use crate::envs::info_dict;
use crate::errors::env_err;
use crate::game::{PyGameState, PySnapshot};
use crate::signals::{interruptible, interruptible_ticking};
use env::config::{GameData, SpecialistConfig};
use env::explore::{AcceptSpec, ExploreResult, Explorer, KillSpec, LineSpec};
use env::start_states::state_label;
use parking_lot::Mutex;
use pyo3::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use zcore::{Rom, ZCore};
use zelda::room_entry::Layout;

/// A layout as Python names it (round 45): `'route'` (the route's planned `$524` at every door the reset rule knows),
/// `'valid'` (the training draw: the planned value on half the resets, the door's other reachable values on the
/// rest), or an int 0-8, one reachable `$524` value (`Layout::Cycle`).
pub fn extract_layout(layout: &Bound<'_, PyAny>) -> PyResult<Layout> {
    if let Ok(value) = layout.extract::<u8>() {
        return if value < zelda::room_entry::SPAWN_CYCLE_LENGTH {
            Ok(Layout::Cycle(value))
        } else {
            Err(pyo3::exceptions::PyValueError::new_err(format!("layout {value}: a spawn cycle is 0-8")))
        };
    }
    match layout.extract::<String>()?.as_str() {
        "route" => Ok(Layout::Route),
        "valid" => Ok(Layout::Valid),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "layout {other:?}: 'route', 'valid' or a spawn cycle 0-8"
        ))),
    }
}

/// An explorer line as Python names it (2.0.3.0, `LineSpec::named`): `'bomb-recorder-bomb'`.
pub fn extract_line(name: &str) -> PyResult<LineSpec> {
    LineSpec::named(name)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("line {name:?}: 'bomb-recorder-bomb'")))
}

/// Success for route-state builds: Link entered `target` (level, room, in_cave) holding at least `min_keys`,
/// and (when set) the item of `item_taken_room` (level, room) is taken.
#[pyclass(
    module = "triforce._native",
    name = "AcceptSpec",
    frozen,
    get_all,
    from_py_object
)]
#[derive(Clone)]
pub struct PyAcceptSpec {
    pub target: (u8, u8, bool),
    pub min_keys: u8,
    pub item_taken_room: Option<(u8, u8)>,
}

#[pymethods]
impl PyAcceptSpec {
    #[new]
    #[pyo3(signature = (target, min_keys=0, item_taken_room=None))]
    fn new(target: (u8, u8, bool), min_keys: u8, item_taken_room: Option<(u8, u8)>) -> Self {
        PyAcceptSpec {
            target,
            min_keys,
            item_taken_room,
        }
    }

    /// Whether `state` passes.
    fn accepts(&self, state: &Bound<'_, PyGameState>) -> bool {
        self.spec().accepts(&state.get().view)
    }

    fn __repr__(&self) -> String {
        format!(
            "AcceptSpec(target={:?}, min_keys={}, item_taken_room={:?})",
            self.target, self.min_keys, self.item_taken_room
        )
    }
}

impl PyAcceptSpec {
    fn spec(&self) -> AcceptSpec {
        AcceptSpec {
            target: self.target,
            min_keys: self.min_keys,
            item_taken_room: self.item_taken_room,
        }
    }
}

/// The outcome of exploring one start state.
#[pyclass(module = "triforce._native", name = "ExploreResult", frozen)]
pub struct PyExploreResult {
    pub result: ExploreResult,
}

#[pymethods]
impl PyExploreResult {
    #[getter]
    fn start_state(&self) -> &str {
        &self.result.start_state
    }
    #[getter]
    fn success(&self) -> bool {
        self.result.success
    }
    /// `[kind, direction, duration]` head indices of the best path.
    #[getter]
    fn actions(&self) -> Vec<(usize, usize, usize)> {
        self.result
            .actions
            .iter()
            .map(|a| (a[0], a[1], a[2]))
            .collect()
    }
    #[getter]
    fn health(&self) -> f64 {
        self.result.health
    }
    #[getter]
    fn ending(&self) -> Option<&str> {
        self.result.ending.as_deref()
    }
    #[getter]
    fn iterations(&self) -> u32 {
        self.result.iterations
    }
    #[getter]
    fn env_steps(&self) -> u64 {
        self.result.env_steps
    }
    #[getter]
    fn cells(&self) -> usize {
        self.result.cells
    }
    #[getter]
    fn seconds(&self) -> f64 {
        self.result.seconds
    }
    /// The search's episodes that ended without success: (ending, count) pairs, first seen first.
    #[getter]
    fn failures(&self) -> Vec<(String, u32)> {
        self.result.failures.clone()
    }
    /// (living enemies at the reset, the fewest any archived cell holds).
    #[getter]
    fn enemies(&self) -> (usize, usize) {
        self.result.enemies
    }
    /// The most steps of any archived cell's path.
    #[getter]
    fn longest(&self) -> usize {
        self.result.longest
    }
    /// The best closeness to the objective of any archived cell (1.0 on it).
    #[getter]
    fn closest(&self) -> f64 {
        self.result.closest
    }

    fn __repr__(&self) -> String {
        format!(
            "ExploreResult(start_state={:?}, success={}, steps={}, health={}, ending={:?}, iterations={}, \
             env_steps={}, cells={})",
            self.result.start_state,
            self.result.success,
            self.result.actions.len(),
            self.result.health,
            self.result.ending,
            self.result.iterations,
            self.result.env_steps,
            self.result.cells
        )
    }
}

type ZExplorer = Explorer<ZCore, TfzStore>;

fn new_explorer(
    config: &SpecialistConfig,
    data: Arc<GameData>,
    rom: Arc<Rom>,
    seed: u64,
) -> Result<ZExplorer, env::EnvError> {
    let store = TfzStore::new(&data, rom.clone());
    Explorer::new(config, data, ZCore::power_on(rom), store, seed)
}

/// Go-Explore over one specialist's env (no RAM randomization).
#[pyclass(module = "triforce._native", name = "Explorer", frozen)]
pub struct PyExplorer {
    inner: Mutex<ZExplorer>,
}

#[pymethods]
impl PyExplorer {
    /// `exact_starts` (round 44, the real walk): every `explore` starts from its state's machine exactly (no RNG or
    /// spawn redraw, no fresh room, no banked kills). `layout` (round 45, `extract_layout`): the layout every reset's
    /// reset rule serves (default `'valid'`, the training draw; curriculum tracks `'route'` or a spawn cycle).
    #[new]
    #[pyo3(signature = (config, seed=0, states_dir=None, exact_starts=false, layout=None))]
    fn new(
        py: Python<'_>,
        config: &Bound<'_, PyAny>,
        seed: u64,
        states_dir: Option<PathBuf>,
        exact_starts: bool,
        layout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let config = extract_config(py, config)?;
        let data = context::data(py, states_dir.as_deref())?;
        let rom = context::rom(py)?;
        let layout = layout.map(extract_layout).transpose()?.unwrap_or_default();
        let mut explorer = new_explorer(&config, data, rom, seed).map_err(env_err)?;
        explorer.set_exact_starts(exact_starts);
        explorer.set_layout(layout);
        Ok(PyExplorer {
            inner: Mutex::new(explorer),
        })
    }

    /// Searches for a successful path from `start_state` (GIL released); returns the best one found. Ctrl-C stops
    /// it at its next iteration (KeyboardInterrupt).
    /// `room_kills`: [(level, room, kills)] banked before the entry of a pre-entry start into those dungeon rooms (a
    /// staged start, round 24); kept for later `replay`/`write` until the next `explore`.
    /// `max_kills`, `exit_kills`, `clear` (round 44, `KillSpec`): the room's kill count never above `max_kills`,
    /// exactly `exit_kills` on the last frame in the room, and with `clear` no monster living there then. `line`
    /// (2.0.3.0, `LineSpec::named`: `'bomb-recorder-bomb'`): the order of play a success must follow.
    #[pyo3(signature = (start_state, iterations=3000, explore_steps=25, patience=300, accept=None, room_kills=None,
                        clips=None, max_kills=None, exit_kills=None, clear=false, line=None))]
    #[allow(clippy::too_many_arguments)]
    fn explore(
        &self,
        py: Python<'_>,
        start_state: &str,
        iterations: u32,
        explore_steps: u32,
        patience: u32,
        accept: Option<PyAcceptSpec>,
        room_kills: Option<Vec<(u8, u8, u8)>>,
        clips: Option<bool>,
        max_kills: Option<u8>,
        exit_kills: Option<u8>,
        clear: bool,
        line: Option<&str>,
    ) -> PyResult<PyExploreResult> {
        let accept = accept.map(|a| a.spec());
        let kills = (max_kills.is_some() || exit_kills.is_some() || clear)
            .then_some(KillSpec { max: max_kills, exact: exit_kills, clear });
        let line = line.map(extract_line).transpose()?;
        {
            let mut explorer = self.inner.lock();
            explorer.set_banked_kills(room_kills.map(|r| r.into_iter().map(|(l, room, k)| ((l, room), k)).collect()));
            explorer.set_clips_allowed(clips);
            explorer.set_kills(kills);
            explorer.set_line(line);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let result = interruptible(
            py,
            || {
                let mut explorer = self.inner.lock();
                explorer.set_stop(Some(stop.clone()));
                let result = explorer.explore(start_state, iterations, explore_steps, patience, accept.as_ref());
                explorer.set_stop(None);
                result
            },
            || stop.store(true, Ordering::Relaxed),
        )?
        .map_err(env_err)?;
        Ok(PyExploreResult { result })
    }

    /// Replays a successful result, writing the state before every step plus `trajectory.json`; returns whether
    /// the replay ends in the same success.
    fn write(
        &self,
        py: Python<'_>,
        result: &Bound<'_, PyExploreResult>,
        directory: PathBuf,
    ) -> PyResult<bool> {
        let result = result.get().result.clone();
        py.detach(|| self.inner.lock().write(&result, &directory))
            .map_err(env_err)
    }

    /// Replays a result from the start of the last `explore`; returns (final step info or None, the pre-entry
    /// snapshot of its last room entry when `capture_pre_entry`).
    #[pyo3(signature = (result, capture_pre_entry=false))]
    fn replay<'py>(
        &self,
        py: Python<'py>,
        result: &Bound<'py, PyExploreResult>,
        capture_pre_entry: bool,
    ) -> PyResult<(Option<Bound<'py, PyAny>>, Option<PySnapshot>)> {
        let result = result.get().result.clone();
        let (info, pre_entry) = py
            .detach(|| self.inner.lock().replay(&result, capture_pre_entry))
            .map_err(env_err)?;
        Ok((
            info.map(|i| info_dict(py, &i)).transpose()?,
            pre_entry.map(PySnapshot::new),
        ))
    }

    /// The explorer's current game state.
    #[getter]
    fn state(&self) -> PyResult<PyGameState> {
        let inner = self.inner.lock();
        let state = inner.env.session().try_state();
        let state = state.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call explore() first"))?;
        Ok(PyGameState::new(state.clone()))
    }

    fn snapshot(&self) -> PySnapshot {
        PySnapshot::new(self.inner.lock().env.session().snapshot())
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.lock().seed
    }
}

type Explored = Result<(ExploreResult, bool), env::EnvError>;

/// Explores one start state with a fresh explorer and writes a success to `<out>/<state>`.
#[allow(clippy::too_many_arguments)]
fn explore_one(
    config: &SpecialistConfig,
    data: &Arc<GameData>,
    rom: &Arc<Rom>,
    state: &str,
    out: &Path,
    budget: (u32, u32, u32),
    seed: u64,
    stop: &Arc<AtomicBool>,
    room_kills: Option<&[((u8, u8), u8)]>,
    clips: Option<bool>,
    layout: Layout,
    line: Option<LineSpec>,
) -> Explored {
    let mut explorer = new_explorer(config, data.clone(), rom.clone(), seed)?;
    explorer.set_stop(Some(stop.clone()));
    explorer.set_banked_kills(room_kills.map(<[_]>::to_vec));
    explorer.set_clips_allowed(clips);
    explorer.set_layout(layout);
    explorer.set_line(line);
    let (iterations, explore_steps, patience) = budget;
    let result = explorer.explore(state, iterations, explore_steps, patience, None)?;
    // A staged start's track is `<state>~k<kills>`, beside the seed state's own (round 24).
    // A plain-way track (the clips switch off where the start leaves it free) is `<state>~plain`.
    // A track in another reachable layout than the route's is `<state>~c<spawn cycle>` (round 45).
    let mut track = match room_kills.and_then(|r| r.first()) {
        Some((_, kills)) => format!("{state}~k{kills}"),
        None => state.to_owned(),
    };
    if clips == Some(false) {
        track.push_str("~plain");
    }
    if let Layout::Cycle(value) = layout {
        track.push_str(&format!("~c{value}"));
    }
    let replayed = if result.success {
        explorer.write(&result, &out.join(track))?
    } else {
        false
    };
    Ok((result, replayed))
}

/// Explores every seed start state of `specialist` (or `states`), writing each success to
/// `<out>/<specialist>/<state>` (`out` is the trajectories root). Each state gets a fresh explorer seeded with
/// `seed`, so results don't depend on `parallel`. Returns [(ExploreResult, replayed)] in state order. Ctrl-C stops
/// every worker at its next iteration (KeyboardInterrupt; states already written stay written). `room_kills`
/// [(level, room, kills)] explores staged starts (kills banked before the entry, round 24) into
/// `<out>/<specialist>/<state>~k<kills>`; `clips=False` explores with the run-time clips switch off (a plain-way
/// track, `<state>[~k<kills>]~plain`). `layout` (round 45, `extract_layout`; default `'route'`): the layout the
/// resets serve, a spawn cycle writing `<state>[...]~c<cycle>`. `line` (2.0.3.0, `LineSpec::named`:
/// `'bomb-recorder-bomb'`, Digdogger 7:0x1c): only paths that play the order count; the track is the state's own
/// (`<state>`), so it replaces a door-whistle track. `progress(done, total)` is called on the calling
/// thread with the states explored so far: at the start and whenever the count moves (an exception from it stops the
/// search).
#[pyfunction]
#[pyo3(signature = (specialist, out, states=None, iterations=3000, explore_steps=25, patience=300, parallel=1,
                    seed=0, states_dir=None, room_kills=None, clips=None, progress=None, layout=None, line=None))]
#[allow(clippy::too_many_arguments)]
pub fn explore_states(
    py: Python<'_>,
    specialist: &Bound<'_, PyAny>,
    out: PathBuf,
    states: Option<Vec<String>>,
    iterations: u32,
    explore_steps: u32,
    patience: u32,
    parallel: usize,
    seed: u64,
    states_dir: Option<PathBuf>,
    room_kills: Option<Vec<(u8, u8, u8)>>,
    clips: Option<bool>,
    progress: Option<Bound<'_, PyAny>>,
    layout: Option<Bound<'_, PyAny>>,
    line: Option<&str>,
) -> PyResult<Vec<(PyExploreResult, bool)>> {
    let layout = layout.as_ref().map(extract_layout).transpose()?.unwrap_or(Layout::Route);
    let line = line.map(extract_line).transpose()?;
    let room_kills: Option<Vec<((u8, u8), u8)>> =
        room_kills.map(|r| r.into_iter().map(|(l, room, k)| ((l, room), k)).collect());
    let config = extract_config(py, specialist)?;
    let data = context::data(py, states_dir.as_deref())?;
    let rom = context::rom(py)?;
    let states = match states {
        Some(s) => s,
        None => {
            let mut s: Vec<String> = config
                .resolve_start_states(&data.states_dir)
                .iter()
                .map(|p| state_label(&p.to_string_lossy()).to_owned())
                .collect();
            s.sort();
            s
        }
    };
    let out = out.join(&config.name);
    let budget = (iterations, explore_steps, patience);
    let results: Vec<Mutex<Option<Explored>>> = states.iter().map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let explored = AtomicUsize::new(0);
    let workers = parallel.clamp(1, states.len().max(1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut reported = None;
    let mut report = |_py: Python<'_>| -> PyResult<()> {
        let done = explored.load(Ordering::Relaxed);
        if let Some(callback) = &progress
            && reported != Some(done)
        {
            callback.call1((done, states.len()))?;
            reported = Some(done);
        }
        Ok(())
    };
    report(py)?;
    interruptible_ticking(
        py,
        || {
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| {
                        while !stop.load(Ordering::Relaxed) {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(state) = states.get(i) else { break };
                            let r = explore_one(&config, &data, &rom, state, &out, budget, seed, &stop, room_kills.as_deref(), clips, layout, line);
                            *results[i].lock() = Some(r);
                            explored.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
        },
        || stop.store(true, Ordering::Relaxed),
        &mut report,
    )?;
    report(py)?;
    results
        .into_iter()
        .map(|r| {
            let (result, replayed) = r
                .into_inner()
                .expect("every state explored")
                .map_err(env_err)?;
            Ok((PyExploreResult { result }, replayed))
        })
        .collect()
}

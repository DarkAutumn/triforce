//! `Env`: one specialist env (`ZeldaEnv`'s gym-like reset/step/restore) for demos, behavior cloning and tests;
//! `CurriculumSpec`: backward-curriculum settings for `Env` and `TrainTask`.

use crate::config::{PySpecialistConfig, extract_config};
use crate::context::{self, TfzStore};
use crate::convert::{extract_action, json_to_py, obs_to_dict};
use crate::errors::env_err;
use crate::game::{PyGameState, PySnapshot, mask_array, screen};
use env::SharedCurriculum;
use env::curriculum::{Curriculum, CurriculumSpec, StuckRule};
use env::specialist_env::{EnvOptions, EnvSnapshot, SpecialistEnv, StepInfo};
use numpy::PyArray1;
use parking_lot::Mutex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use zcore::{MachineState, Timing, ZCore};
use zelda::swing_check::{Judgement, SwingTry};

/// Backward-curriculum settings (`curriculum.CurriculumSpec`): `trajectories` is one specialist's explore
/// output; progress lives in `state_path` (a `TrainTask` defaults it to `<run dir>/curriculum.json`). `stuck`
/// (`(episodes, success)`, the task's `curriculum.stuck`) and `phase_fraction` (its `curriculum.phase_starts`) are
/// the two switches of 2.0.4.0 (T4), off by default (`env::curriculum`); `phase_kinds` (its `curriculum.phase_kinds`)
/// the kinds drawn, empty: all.
#[pyclass(
    module = "triforce._native",
    name = "CurriculumSpec",
    frozen,
    get_all,
    from_py_object
)]
#[derive(Clone)]
pub struct PyCurriculumSpec {
    pub trajectories: PathBuf,
    pub state_path: Option<PathBuf>,
    pub fraction: f64,
    pub stages: usize,
    pub window: u32,
    pub threshold: f64,
    pub stuck: Option<(u32, f64)>,
    pub phase_fraction: f64,
    pub phase_kinds: Vec<String>,
}

#[pymethods]
impl PyCurriculumSpec {
    #[new]
    #[pyo3(signature = (trajectories, state_path=None, fraction=0.5, stages=10, window=10, threshold=0.6, stuck=None,
                        phase_fraction=0.0, phase_kinds=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        trajectories: PathBuf,
        state_path: Option<PathBuf>,
        fraction: f64,
        stages: usize,
        window: u32,
        threshold: f64,
        stuck: Option<(u32, f64)>,
        phase_fraction: f64,
        phase_kinds: Vec<String>,
    ) -> PyResult<Self> {
        let spec = PyCurriculumSpec {
            trajectories,
            state_path,
            fraction,
            stages,
            window,
            threshold,
            stuck,
            phase_fraction,
            phase_kinds,
        };
        spec.spec(PathBuf::new())
            .validate()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.0))?;
        Ok(spec)
    }

    fn __repr__(&self) -> String {
        format!(
            "CurriculumSpec(trajectories={:?}, state_path={:?}, fraction={}, stages={}, window={}, threshold={}, \
             stuck={:?}, phase_fraction={}, phase_kinds={:?})",
            self.trajectories,
            self.state_path,
            self.fraction,
            self.stages,
            self.window,
            self.threshold,
            self.stuck,
            self.phase_fraction,
            self.phase_kinds
        )
    }
}

impl PyCurriculumSpec {
    fn spec(&self, state_path: PathBuf) -> CurriculumSpec {
        CurriculumSpec {
            trajectories: self.trajectories.clone(),
            state_path,
            fraction: self.fraction,
            stages: self.stages,
            window: self.window,
            threshold: self.threshold,
            stuck: self.stuck.map(|(episodes, success)| StuckRule { episodes, success }),
            phase_fraction: self.phase_fraction,
            phase_kinds: self.phase_kinds.clone(),
        }
    }

    /// The shared curriculum, with progress in `state_path` or `default_state`; with `seeds` (the task's seed-state
    /// labels and its `curriculum.untracked` globs: a training), only the tracks of those seeds
    /// ([`Curriculum::of_seeds`]).
    pub fn open(
        &self,
        default_state: Option<&Path>,
        seeds: Option<(&[String], &[String])>,
    ) -> PyResult<SharedCurriculum> {
        let state_path = self
            .state_path
            .clone()
            .or_else(|| default_state.map(Path::to_path_buf))
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("CurriculumSpec needs a state_path")
            })?;
        let spec = self.spec(state_path);
        let curriculum = match seeds {
            Some((seeds, untracked)) => Curriculum::of_seeds(spec, seeds, untracked),
            None => Curriculum::new(spec),
        };
        Ok(curriculum.map_err(env_err)?.shared())
    }
}

pub fn info_dict<'py>(py: Python<'py>, info: &StepInfo) -> PyResult<Bound<'py, PyAny>> {
    json_to_py(py, &info.to_json())
}

struct EnvInner {
    env: SpecialistEnv<ZCore, TfzStore>,
    render: bool,
    /// Every played frame's RAM then PRG-RAM while `record_frames` is on (`take_frames`).
    frames: Option<Arc<Mutex<Vec<u8>>>>,
}

/// An exact checkpoint of an `Env`'s episode in progress (`Env.save`): the session and every per-episode tracker, so
/// `Env.load` continues as if the steps since never happened. Not picklable; any `Env` of the same task loads it.
#[pyclass(module = "triforce._native", name = "EnvState", frozen)]
pub struct PyEnvState {
    state: Mutex<EnvSnapshot<MachineState>>,
}

fn try_dict<'py>(py: Python<'py>, t: &SwingTry) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("action", t.action.to_string())?;
    d.set_item("hit", t.hit.iter().map(|&s| u32::from(s)).collect::<Vec<_>>())?;
    d.set_item("sides", t.sides.map(|s| (s[0], s[1])))?;
    d.set_item("health_lost", t.health_lost)?;
    d.set_item("frames", t.frames)?;
    Ok(d)
}

fn judgement_dict<'py>(py: Python<'py>, j: &Judgement) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("taken", try_dict(py, &j.taken)?)?;
    d.set_item("tries", j.tries.iter().map(|t| try_dict(py, t)).collect::<PyResult<Vec<_>>>()?)?;
    d.set_item("why", j.why.name())?;
    d.set_item("wrong", j.why.wrong())?;
    d.set_item("right", j.right.map(|a| a.to_string()))?;
    d.set_item("refused", j.refused)?;
    Ok(d)
}

/// One specialist env with gym-like `reset`/`step` (observations as `{key: ndarray}`).
#[pyclass(module = "triforce._native", name = "Env", frozen)]
pub struct PyEnv {
    inner: Mutex<EnvInner>,
    config: Py<PySpecialistConfig>,
}

#[pymethods]
impl PyEnv {
    /// `config`: a `SpecialistConfig` or name. `start_state` pins every reset; `explicit_starts` builds no
    /// start-state pool (every reset names its state); `strict_actions=False` executes masked actions instead of
    /// raising; `staged_kills` / `forced_drops` draw the training-only `ram_randomization.room_kills` /
    /// `drop_bombs`; `exact_starts` loads every reset's state machine exactly (no RNG draw, entry rule, fresh room
    /// or banked kills: `EnvOptions::exact_starts`), so a recording's decisions replayed from a state it cut play as
    /// recorded (the 7x1b scout's rescoring of 2.0.2.0's visits). The config's `ram_randomization` still applies
    /// (hearts, bombs, room values, the drop state; `forced_drops`' bomb drop and planted clock): a caller wanting the
    /// file's RAM as saved clears it, as the scout's rescoring did (FableRules82 P3). `timing` (`'V1'`, `'V2'`): the
    /// console it plays on, for the recorded actions of a game of that one; by default the process's.
    #[new]
    #[pyo3(signature = (config, start_state=None, strict_actions=true, curriculum=None,
                        seed=0, states_dir=None, render=false, explicit_starts=false,
                        staged_kills=false, forced_drops=false, track_visits=false, exact_starts=false, timing=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        config: &Bound<'_, PyAny>,
        start_state: Option<String>,
        strict_actions: bool,
        curriculum: Option<PyCurriculumSpec>,
        seed: u64,
        states_dir: Option<PathBuf>,
        render: bool,
        explicit_starts: bool,
        staged_kills: bool,
        forced_drops: bool,
        track_visits: bool,
        exact_starts: bool,
        timing: Option<&str>,
    ) -> PyResult<Self> {
        let timing = match timing {
            None => Timing::default(),
            Some(name) => Timing::from_name(name)
                .ok_or_else(|| PyValueError::new_err(format!("no console timing {name:?} (V1, V2)")))?,
        };
        let config = extract_config(py, config)?;
        let rom = context::rom(py)?;
        let data = context::data(py, states_dir.as_deref())?;
        let curriculum = curriculum.map(|c| c.open(None, None)).transpose()?;
        let opts = EnvOptions {
            start_state,
            explicit_starts,
            lenient_actions: !strict_actions,
            curriculum,
            seed,
            track_visits,
            skip_look_ahead: false,
            shaping: None,
            start_weights: None,
            staged_kills,
            forced_drops,
            exact_starts,
            natural_items: false,
        };
        let store = TfzStore::new(&data, rom.clone());
        let mut env = SpecialistEnv::new(config.clone(), data, ZCore::power_on_as(rom, timing), store, opts)
            .map_err(env_err)?;
        env.session_mut().set_render(render);
        Ok(PyEnv {
            inner: Mutex::new(EnvInner { env, render, frames: None }),
            config: Py::new(py, PySpecialistConfig { inner: config })?,
        })
    }

    /// Starts an episode: `seed` reseeds the env RNG; `options={'start_state': ...}` overrides the pool.
    #[pyo3(signature = (*, seed=None, options=None))]
    fn reset<'py>(
        &self,
        py: Python<'py>,
        seed: Option<u64>,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let start: Option<String> = match options {
            Some(o) => o
                .get_item("start_state")?
                .map(|s| s.extract())
                .transpose()?,
            None => None,
        };
        let (obs, info) = py
            .detach(|| self.inner.lock().env.reset(seed, start.as_deref()))
            .map_err(env_err)?;
        (obs_to_dict(py, &obs)?, info_dict(py, &info)?).into_pyobject(py)
    }

    /// Executes an action (`'MOVE N 16'`, head indices or an `Action`); returns
    /// (obs, reward, terminated, truncated, info).
    fn step<'py>(
        &self,
        py: Python<'py>,
        action: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let action = extract_action(action)?;
        let r = py
            .detach(|| self.inner.lock().env.step(action))
            .map_err(env_err)?;
        (
            obs_to_dict(py, &r.obs)?,
            r.reward,
            r.terminated,
            r.truncated,
            info_dict(py, &r.info)?,
        )
            .into_pyobject(py)
    }

    /// Continues from a snapshot as a new episode labelled `name` (no RNG or RAM changes).
    fn restore<'py>(
        &self,
        py: Python<'py>,
        snapshot: &Bound<'py, PySnapshot>,
        name: &str,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let snap = snapshot.get().snap.clone();
        let (obs, info) = self
            .inner
            .lock()
            .env
            .restore(&snap, name)
            .map_err(env_err)?;
        (obs_to_dict(py, &obs)?, info_dict(py, &info)?).into_pyobject(py)
    }

    fn snapshot(&self) -> PySnapshot {
        PySnapshot::new(self.inner.lock().env.session().snapshot())
    }

    #[getter]
    fn config(&self, py: Python<'_>) -> Py<PySpecialistConfig> {
        self.config.clone_ref(py)
    }

    #[getter]
    fn state(&self) -> PyResult<PyGameState> {
        let inner = self.inner.lock();
        let state = inner.env.session().try_state();
        let state = state.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call reset() first"))?;
        Ok(PyGameState::new(state.clone()))
    }

    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        mask_array(py, self.inner.lock().env.session().mask())
    }

    /// The episode ended (call reset).
    #[getter]
    fn done(&self) -> bool {
        self.inner.lock().env.is_done()
    }

    /// The aimless score of the room visit so far (`zelda::aimless`, round 38): `_native.AIMLESS_FIELDS` and `calm`
    /// (a calm stretch is open: the next decision is calm).
    #[getter]
    fn aimless<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let inner = self.inner.lock();
        let tracker = inner.env.aimless();
        let d = PyDict::new(py);
        for (name, value) in tracker.summary().fields() {
            d.set_item(name, value)?;
        }
        d.set_item("calm", tracker.calm())?;
        Ok(d)
    }

    /// The room visits finished so far (`track_visits=True`; the evaluation's `records[i]['visits']` entries), taken.
    fn take_visits<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let visits = self.inner.lock().env.take_visits();
        json_to_py(py, &serde_json::Value::Array(visits.iter().map(pool::zelda::visit_json).collect()))
    }

    /// (route, step) the episode's objectives follow.
    #[getter]
    fn route(&self) -> (String, Option<usize>) {
        let g = self.inner.lock();
        let (route, step) = g.env.route();
        (route.to_owned(), step)
    }

    /// Sets the route for the next `restore` (a reset draws its own).
    #[pyo3(signature = (route, step=None))]
    fn set_route(&self, route: &str, step: Option<usize>) {
        self.inner.lock().env.set_route(route, step);
    }

    /// The kills the last reset banked in its start room (`ram_randomization.room_kills`; only with
    /// `staged_kills=True`, a training env's staged starts), 0 if none.
    #[getter]
    fn banked_kills(&self) -> u8 {
        self.inner.lock().env.banked_kills
    }

    /// The last reset forced the room's next drop to bombs (`ram_randomization.drop_bombs`; only with
    /// `forced_drops=True`, a training env).
    #[getter]
    fn drop_bombs(&self) -> bool {
        self.inner.lock().env.drop_bombs
    }

    /// The run-time clips switch (round 22): `True`/`False` fixes it from the next decision on (the observation and
    /// mask already returned stay as they are) and for every later episode; `None` draws it per episode again (the
    /// family's `clips: {off_share}`). CLIP is offered only where the family has clips and the switch is on.
    #[pyo3(signature = (allowed))]
    fn set_clips_allowed(&self, allowed: Option<bool>) {
        self.inner.lock().env.set_clips_allowed(allowed);
    }

    /// The switch the last observation was built with.
    #[getter]
    fn clips_allowed(&self) -> bool {
        self.inner.lock().env.clips_allowed()
    }

    /// The layout every later reset's reset rule serves (round 45; `'valid'` unless set, the training draw):
    /// `'route'` the route's planned `$524` at every door the rule knows, an int 0-8 one reachable spawn cycle (a
    /// value the door cannot hold is not written: check `entry`).
    fn set_layout(&self, layout: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.lock().env.set_layout(crate::explore::extract_layout(layout)?);
        Ok(())
    }

    /// What the last reset's room is entered with (round 45, a track's `trajectory.json` `layout`): the layout asked
    /// for, the RNG phase written, and `entry` (`$524`, whether planned and reachable, the chase state, `$4A`, `$26`,
    /// `$525`; None for a start that is no pre-entry state).
    #[getter]
    fn entry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.inner.lock();
        let session = inner.env.session();
        json_to_py(py, &env::explore::layout_json(inner.env.layout(), session.rng_phase(), session.entry_values()))
    }

    #[getter]
    fn get_render(&self) -> bool {
        self.inner.lock().render
    }

    #[setter]
    fn set_render(&self, on: bool) {
        let mut g = self.inner.lock();
        g.render = on;
        g.env.session_mut().set_render(on);
    }

    fn screen<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let g = self.inner.lock();
        screen(py, g.env.session().nes(), g.render)
    }

    /// No-op (the env owns nothing that needs closing); kept for gym compatibility.
    fn close(&self) {}

    /// An exact checkpoint of the episode in progress (`SpecialistEnv::save`), for `load`.
    fn save(&self) -> PyEnvState {
        PyEnvState { state: Mutex::new(self.inner.lock().env.save()) }
    }

    /// Returns to `state` exactly (`SpecialistEnv::load`; another `Env` of the same task's state too): the next
    /// `step` is the one that would have followed its `save`. The frames recorded so far stay (`take_frames`).
    fn load(&self, py: Python<'_>, state: &Bound<'_, PyEnvState>) {
        let state = &state.get().state;
        py.detach(|| self.inner.lock().env.load(&state.lock()));
    }

    /// Judges the swing `action` (SWORD or BEAMS, either form) at this decision as `zelda::swing_check` does: each
    /// swing played from here with the look-ahead on and undone, the episode untouched; the swings of `exclude` (texts
    /// or actions) are never the right one (2.0.5.1: those that would spoil a live bomb). A dict: `taken` and `tries`
    /// (each `action`, `hit`: the counted monsters' slots, `sides`: a split's (first, second) or None,
    /// `health_lost`, `frames`), `why`, `wrong`, `right` (the right swing's text where `wrong`); None for an action
    /// that is no swing or can't be played here.
    #[pyo3(signature = (action, exclude=None))]
    fn judge_swing<'py>(
        &self,
        py: Python<'py>,
        action: &Bound<'py, PyAny>,
        exclude: Option<Vec<Bound<'py, PyAny>>>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let action = extract_action(action)?;
        let exclude = exclude.unwrap_or_default().iter().map(extract_action).collect::<PyResult<Vec<_>>>()?;
        let judged = py.detach(|| self.inner.lock().env.session_mut().judge_swing(action, &exclude));
        judged.map(|j| judgement_dict(py, &j)).transpose()
    }

    /// The bomb check (2.0.5.1, `docs/demo-rewrite.md` §2.2): BOMB `action` played ahead from here with the
    /// look-ahead and undone. A dict: `hits` (it hits something: a credited monster hit or stun, a shut route wall in
    /// reach, or with a Dodongo in the room, his swallow or stun when it is played to its end with no input),
    /// `credited` ((slot, damage)), `stuns`, `wall` (a shut wall in reach, any), `route_wall`, `dodongo` (one lives in
    /// the room), `frames`; None when it lays no bomb.
    fn check_bomb<'py>(&self, py: Python<'py>, action: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let action = extract_action(action)?;
        let checked = py.detach(|| self.inner.lock().env.check_bomb(action));
        let Some((t, route_wall, hits)) = checked else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("hits", hits)?;
        d.set_item("credited", t.credited.clone())?;
        d.set_item("stuns", t.stuns.iter().map(|&s| u32::from(s)).collect::<Vec<_>>())?;
        d.set_item("wall", t.wall.is_some())?;
        d.set_item("route_wall", route_wall)?;
        d.set_item("dodongo", t.dodongo)?;
        d.set_item("frames", t.frames)?;
        Ok(Some(d))
    }

    /// The spoil check (2.0.5.1, `docs/demo-rewrite.md` §2.3): with one of Link's bombs live, `action` played from
    /// here then no input to the bombs' ends, undone. A dict: `fails`, `why` ("spoiled": a bomb spoiled by this
    /// swing; "missed": a bomb that misses with it and not without), `frames`; None with no bomb live.
    fn check_spoil<'py>(&self, py: Python<'py>, action: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let action = extract_action(action)?;
        let checked = py.detach(|| self.inner.lock().env.check_spoil(action));
        let Some((fails, why, frames)) = checked else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("fails", fails)?;
        d.set_item("why", why)?;
        d.set_item("frames", frames)?;
        Ok(Some(d))
    }

    /// The spoil aid's verdict on `action` here, explained (a teacher aid's diagnostic, `docs/spoil-aid.md`): a dict
    /// `candidate` (offered with a weapon bomb live), `charged` (its step carries the reward's swing-step charge on a
    /// weapon bomb), `window_spoils` (its window spoils a weapon bomb by the swing), `wait_spoils` (the WAIT window
    /// spoils every such bomb too), `vetoed`; None with nothing to judge. Undone.
    fn spoil_explain<'py>(&self, py: Python<'py>, action: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let action = extract_action(action)?;
        let explained = py.detach(|| self.inner.lock().env.spoil_explain(action));
        let Some([candidate, charged, window_spoils, wait_spoils, vetoed]) = explained else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("candidate", candidate)?;
        d.set_item("charged", charged)?;
        d.set_item("window_spoils", window_spoils)?;
        d.set_item("wait_spoils", wait_spoils)?;
        d.set_item("vetoed", vetoed)?;
        Ok(Some(d))
    }

    /// Link's bombs this episode (2.0.5.1, `zelda::bomb_check::BombAudit`): `live` (one can still hurt), `ended` and
    /// `pending` (the bombs not ended yet, as if they ended now, cut short: `BombAudit::unfinished`), each a dict:
    /// `laid` and `ended` (the episode's steps: a visit's decisions), `slot`, `hurt`, `wall`, `dodongo`, `predicted`,
    /// `spoiled`, `spoiled_by_swing`, `spoilers` (the steps whose swing spoiled it), `cut_short`, `missed`.
    #[getter]
    fn bombs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let g = self.inner.lock();
        let audit = g.env.bomb_audit();
        let d = PyDict::new(py);
        d.set_item("live", audit.live())?;
        let listed = |ends: &[zelda::bomb_check::BombEnd]| -> PyResult<Bound<'py, PyList>> {
            let out = PyList::empty(py);
            for e in ends {
                let b = PyDict::new(py);
                b.set_item("laid", e.laid)?;
                b.set_item("ended", e.ended)?;
                b.set_item("slot", e.slot)?;
                b.set_item("hurt", e.hurt)?;
                b.set_item("wall", e.wall)?;
                b.set_item("dodongo", e.dodongo)?;
                b.set_item("predicted", e.predicted)?;
                b.set_item("spoiled", e.spoiled)?;
                b.set_item("spoiled_by_swing", e.spoiled_by_swing)?;
                b.set_item("spoilers", e.spoilers.clone())?;
                b.set_item("cut_short", e.cut_short)?;
                b.set_item("missed", e.missed())?;
                out.append(b)?;
            }
            Ok(out)
        };
        d.set_item("ended", listed(&audit.ended)?)?;
        d.set_item("pending", listed(&audit.unfinished())?)?;
        Ok(d)
    }

    /// Records every frame played from now on (`on`), or stops (dropping what was recorded): each frame's RAM then
    /// PRG-RAM (`zelda::tables::RAM_SIZE` bytes, as `ReplayPlayer.ram()` gives a frame), after the frame ran. Trials,
    /// swing judgements and the look-ahead record nothing.
    fn record_frames(&self, on: bool) {
        let mut g = self.inner.lock();
        if on {
            let buffer = Arc::new(Mutex::new(Vec::new()));
            let sink = buffer.clone();
            g.env.session_mut().set_frame_sink(Some(Box::new(move |n: &ZCore| {
                let mut out = sink.lock();
                out.extend_from_slice(zelda::Nes::ram(n));
                out.extend_from_slice(zelda::Nes::prg_ram(n));
            })));
            g.frames = Some(buffer);
        } else {
            g.env.session_mut().set_frame_sink(None);
            g.frames = None;
        }
    }

    /// The frames recorded since the last call (`record_frames`), concatenated; empty when not recording.
    fn take_frames<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
        let taken = self.inner.lock().frames.as_ref().map(|f| std::mem::take(&mut *f.lock())).unwrap_or_default();
        pyo3::types::PyBytes::new(py, &taken)
    }

    /// Logs every real frame's controller bytes from now on (`on`), or stops (`zelda::Session::set_input_log`):
    /// trials, checks and look-aheads log nothing. A replay of the episode presses them (2.0.5.1's demonstration
    /// rewrite writes a rewritten visit so, `LiveGame.step`).
    fn record_inputs(&self, on: bool) {
        self.inner.lock().env.session_mut().set_input_log(on);
    }

    /// The controller bytes logged since the last call (`record_inputs`): two a frame (controller 1, controller 2).
    fn take_inputs<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
        let taken: Vec<u8> = self.inner.lock().env.session_mut().take_inputs().into_iter().flatten().collect();
        pyo3::types::PyBytes::new(py, &taken)
    }
}

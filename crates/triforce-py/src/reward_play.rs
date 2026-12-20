//! `RewardPlay`: a game played by hand, scored step by step by the training env's own code
//! (`pool::zelda::reward_play`, `docs/reward-play.md`), recorded as a TFREPLAY with its rewards, and heard
//! (`emu::LiveSound`, as `LiveGame`).

use crate::context::{self, TfzStore};
use crate::emu::LiveSound;
use crate::errors::env_err;
use crate::game::screen;
use parking_lot::Mutex;
use pool::EnvControl;
use pool::zelda::reward_play::{Now, RewardPlay, StepReport, action_text, room_name};
use pool::zelda::{PoolNes, PoolStore};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use replay::{Context, ENDINGS, Ending};
use zcore::ZCore;
use zelda::actions::is_timed;

struct Inner {
    play: RewardPlay<ZCore, TfzStore>,
    sound: LiveSound,
    started: bool,
}

/// Reward play (`docs/reward-play.md`): start with `power_on(name)` or `load(state)`, then `step(buttons, buttons2)`
/// once a frame; each step the frame closes comes back as a dict (the label, how it was read, its terms, the
/// network's play of the label). `now()` is the panel's state, `screen()` the picture, `replay(meta, ending)` the
/// recording so far, `state_file()` a savestate with its route step.
#[pyclass(module = "triforce._native", name = "RewardPlay", frozen)]
pub struct PyRewardPlay {
    inner: Mutex<Inner>,
}

fn started(g: &Inner) -> PyResult<()> {
    if g.started { Ok(()) } else { Err(PyRuntimeError::new_err("call power_on() or load() first")) }
}

fn step_dict<'py>(py: Python<'py>, r: &StepReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("index", r.index)?;
    d.set_item("start", r.start)?;
    d.set_item("end", r.end)?;
    d.set_item("action", action_text(&r.action))?;
    d.set_item("kind", r.action.kind.name())?;
    d.set_item("direction", r.action.direction.name())?;
    d.set_item("duration", is_timed(r.action.kind).then_some(r.action.duration))?;
    d.set_item("split", r.action.form == zelda::Form::Split)?;
    d.set_item("frames", r.reading.frames)?;
    d.set_item("walked", r.reading.walked)?;
    d.set_item("still", r.reading.still)?;
    d.set_item("notes", r.reading.notes.clone())?;
    d.set_item("exact", r.exact)?;
    d.set_item("mismatch", r.mismatch)?;
    d.set_item("masked", r.masked)?;
    d.set_item("inside", r.inside)?;
    d.set_item("terms", r.terms.iter().map(|&(n, v)| (n, v)).collect::<Vec<_>>())?;
    d.set_item("total", r.total)?;
    match &r.network {
        Some(n) => {
            let net = PyDict::new(py);
            net.set_item("frames", n.frames)?;
            net.set_item("total", n.total)?;
            net.set_item("terms", n.terms.iter().map(|&(n, v)| (n, v)).collect::<Vec<_>>())?;
            net.set_item("same_end", n.same_end)?;
            d.set_item("network", net)?;
        }
        None => d.set_item("network", py.None())?,
    }
    d.set_item("ending", r.ending.as_ref().map(|(e, _)| e.clone()))?;
    d.set_item("outcome", r.ending.as_ref().map(|(_, o)| *o))?;
    d.set_item("error", r.error.clone())?;
    d.set_item("family", r.family.clone())?;
    d.set_item("episode", r.episode)?;
    d.set_item("route_step", r.route_step)?;
    d.set_item("next_step", r.next_step)?;
    d.set_item("room", room_name(r.room))?;
    d.set_item("health", r.health.0)?;
    d.set_item("max_health", r.health.1)?;
    let grants: Vec<&str> = [("bombs", r.would_grant.bombs), ("keys", r.would_grant.keys), ("rupees", r.would_grant.rupees)]
        .into_iter()
        .filter(|&(_, n)| n > 0)
        .map(|(name, _)| name)
        .collect();
    d.set_item("would_grant", grants)?;
    Ok(d)
}

fn now_dict<'py>(py: Python<'py>, n: &Now) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("frame", n.frame)?;
    d.set_item("room", n.room.map(room_name))?;
    d.set_item("episode", n.episode)?;
    d.set_item("family", n.family.clone())?;
    d.set_item("route_step", n.route_step)?;
    d.set_item("step_text", n.step_text.clone())?;
    d.set_item("way", n.way)?;
    d.set_item("health", n.health.0)?;
    d.set_item("max_health", n.health.1)?;
    d.set_item("heart_price", n.heart_price)?;
    d.set_item("flat_price", n.flat_price)?;
    d.set_item("objective", n.objective.clone())?;
    d.set_item("unscored", n.unscored)?;
    d.set_item("steps", n.steps)?;
    Ok(d)
}

#[pymethods]
impl PyRewardPlay {
    /// Reward play of `route` (`d2first`, `d3first`); `network`: play each step's label the network's way on a second
    /// machine too (the panel's "as the network" and the exactness check).
    #[new]
    #[pyo3(signature = (route, states_dir=None, network=true))]
    fn new(py: Python<'_>, route: &str, states_dir: Option<std::path::PathBuf>, network: bool) -> PyResult<Self> {
        let rom = context::rom(py)?;
        let data = context::data(py, states_dir.as_deref())?;
        let control = EnvControl::standalone(0, 60.0, crate::game::FRAME_BYTES);
        control.set_render(true);
        let live = (PoolNes::new(ZCore::power_on(rom.clone()), Some(control)), PoolStore(TfzStore::new(&data, rom.clone())));
        let shadow = network
            .then(|| (PoolNes::new(ZCore::power_on(rom.clone()), None), PoolStore(TfzStore::new(&data, rom.clone()))));
        let play = RewardPlay::new(data, route, live, shadow).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyRewardPlay { inner: Mutex::new(Inner { play, sound: LiveSound::new(), started: false }) })
    }

    /// Console power on to the game's first playable frame (the name in slot 1 by inputs alone, after `delay` idle
    /// frames on the file-select screen: 0 for a person's game, a run's own to replay its game): a new recording.
    /// `name`: 1 to 8 of A-Z, 0-9 and space.
    #[pyo3(signature = (name, delay=0))]
    fn power_on(&self, py: Python<'_>, name: &str, delay: u32) -> PyResult<()> {
        let mut g = self.inner.lock();
        let g = &mut *g;
        py.detach(|| g.play.power_on(name, delay)).map_err(env_err)?;
        g.started = true;
        g.sound.restart(g.play.nes_mut().inner_mut());
        Ok(())
    }

    /// Starts from a state file's bytes on route step `step` (None: the route's first step in Link's room); `entry`:
    /// (bombs, item taken) as Link came into the room, for a state inside its play; `randomize`: a natural RNG phase
    /// from `seed` (a route state, as a chain loads it), else exactly as saved.
    #[pyo3(signature = (state, step=None, entry=None, randomize=false, seed=0))]
    fn load(
        &self,
        state: &[u8],
        step: Option<usize>,
        entry: Option<(i32, bool)>,
        randomize: bool,
        seed: u64,
    ) -> PyResult<()> {
        let mut g = self.inner.lock();
        let g = &mut *g;
        g.play.load(state, step, entry, randomize, seed).map_err(env_err)?;
        g.started = true;
        g.sound.restart(g.play.nes_mut().inner_mut());
        Ok(())
    }

    /// Loads a savestate mid-session (recorded as a LOAD); the open step and the episode end there unscored.
    #[pyo3(signature = (state, step=None, entry=None))]
    fn load_savestate(&self, state: &[u8], step: Option<usize>, entry: Option<(i32, bool)>) -> PyResult<()> {
        let mut g = self.inner.lock();
        let g = &mut *g;
        started(g)?;
        g.play.load_savestate(state, step, entry).map_err(env_err)?;
        g.sound.restart(g.play.nes_mut().inner_mut());
        Ok(())
    }

    /// The machine as a `TFZSTATE` file, the route step it is on and the room's entry facts: (bytes, step, entry).
    fn state_file<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, Option<usize>, Option<(i32, bool)>)> {
        let g = self.inner.lock();
        started(&g)?;
        let (bytes, step, entry) = g.play.state_file(|s| s.machine.inner.release_pad2()).map_err(env_err)?;
        Ok((PyBytes::new(py, &bytes), step, entry))
    }

    /// One frame: `buttons` on controller 1, `buttons2` on controller 2. Returns the step it closed (a dict), or None.
    #[pyo3(signature = (buttons, buttons2=0))]
    fn step<'py>(&self, py: Python<'py>, buttons: u8, buttons2: u8) -> PyResult<Option<Bound<'py, PyDict>>> {
        let mut g = self.inner.lock();
        let g = &mut *g;
        started(g)?;
        let report = py.detach(|| {
            let report = g.play.close_before(buttons);
            g.sound.before(g.play.nes().inner());
            let played = g.play.play(buttons, buttons2);
            g.sound.after(g.play.nes().inner());
            played.map(|()| report)
        });
        report.map_err(env_err)?.map(|r| step_dict(py, &r)).transpose()
    }

    /// Closes the open step now (before saving): its dict, or None.
    fn flush<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let mut g = self.inner.lock();
        started(&g)?;
        g.play.flush().map(|r| step_dict(py, &r)).transpose()
    }

    /// Where the game stands: room, route step, family, hearts, the heart price, the objective, counts.
    fn now<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let g = self.inner.lock();
        started(&g)?;
        now_dict(py, &g.play.now())
    }

    /// The last frame as a (240, 256, 3) uint8 array; None before a frame is drawn.
    fn screen<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let g = self.inner.lock();
        Ok(screen(py, g.play.nes().inner(), true).ok())
    }

    /// CPU RAM ($0000-$07FF) as it stands.
    #[getter]
    fn ram<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let g = self.inner.lock();
        PyBytes::new(py, zelda::Nes::ram(g.play.nes()))
    }

    /// Input frames recorded.
    #[getter]
    fn frames(&self) -> u32 {
        self.inner.lock().play.frames()
    }

    #[getter]
    fn route(&self) -> String {
        self.inner.lock().play.route().to_owned()
    }

    /// The recording so far as TFREPLAY bytes (it goes on): `meta` (JSON text) beside the recorder's, `ending` one
    /// of `ENDINGS`.
    #[pyo3(signature = (meta, ending, result="", reason=""))]
    fn replay<'py>(&self, py: Python<'py>, meta: &str, ending: &str, result: &str, reason: &str) -> PyResult<Bound<'py, PyBytes>> {
        let meta: serde_json::Value =
            serde_json::from_str(meta).map_err(|e| PyValueError::new_err(format!("meta: {e}")))?;
        let kind = ENDINGS
            .iter()
            .position(|&e| e == ending)
            .ok_or_else(|| PyValueError::new_err(format!("unknown ending {ending:?}; endings: {ENDINGS:?}")))?;
        let g = self.inner.lock();
        started(&g)?;
        let Some(rec) = g.play.nes().recorder() else {
            return Err(PyRuntimeError::new_err("nothing is recorded"));
        };
        let mut rec = rec.clone();
        if let serde_json::Value::Object(meta) = meta {
            for (key, value) in meta {
                rec.set_meta(&key, value);
            }
        }
        let (end, step, _) = g.play.state_file(|_| {}).map_err(env_err)?;
        let ending = Ending { kind: u8::try_from(kind).expect("few endings"), result: result.to_owned(), outcome: String::new(), reason: reason.to_owned() };
        let context = Context { step: step.and_then(|s| u16::try_from(s).ok()), ..Context::default() };
        Ok(PyBytes::new(py, &rec.finish(0, ending, context, &end)))
    }

    /// Sound on or off at `speed` (the frames' rate against the console's); why there is none, else None.
    #[pyo3(signature = (on, speed=1.0))]
    fn set_sound(&self, on: bool, speed: f64) -> PyResult<Option<String>> {
        if !(speed.is_finite() && speed > 0.0) {
            return Err(PyValueError::new_err(format!("speed {speed}: a positive number")));
        }
        let mut g = self.inner.lock();
        let g = &mut *g;
        Ok(g.sound.set(on, speed, g.play.nes_mut().inner_mut()))
    }

    #[getter]
    fn sound(&self) -> bool {
        self.inner.lock().sound.heard()
    }
}

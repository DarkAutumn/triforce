//! `RewardPlay`: a game played by hand, scored step by step by the training env's own code
//! (`pool::zelda::reward_play`, `docs/reward-play.md`), recorded as a TFREPLAY with its rewards, and heard
//! (`emu::LiveSound`, as `LiveGame`).
//!
//! The game seen and heard never waits on the scoring. Two machines play the same inputs: the picture's ([`Front`],
//! stepped by `step()` on the caller's thread, with the sound) and the scorer's (a thread owning the `RewardPlay`: the
//! live env, its look-ahead, the shadow and the recording). The emulator is deterministic (both pads set every frame,
//! `ZCore::run_frame_pads`; a snapshot is the whole machine), so the two are one game; each frame goes to the scorer
//! with the picture's RAM hash, and a difference starts the picture again from the scorer's machine and is counted
//! (`now()['desyncs']`). Steps come back as the scorer closes them, a few frames late (`now()['behind']`); the calls
//! that need the scorer's machine (`power_on`, the loads, `state_file`, `replay`, `flush`, `sync`) wait for it.

use crate::context::{self, TfzStore};
use crate::emu::LiveSound;
use crate::errors::env_err;
use crate::game::{FRAME_BYTES, FRAME_SHAPE, rgb};
use numpy::{PyArray, PyArrayMethods};
use parking_lot::Mutex;
use pool::EnvControl;
use pool::zelda::reward_play::{Now, RewardPlay, StepReport, action_text, room_name};
use pool::zelda::{PoolNes, PoolStore};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use replay::{Context, ENDINGS, Ending};
use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hasher};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;
use zcore::tracks::Mix;
use zcore::{MachineState, ZCore};
use zelda::actions::is_timed;

type Play = RewardPlay<ZCore, TfzStore>;

/// Frames between two `Now`s the scorer hands over (besides one at each step's close).
const NOW_EVERY: u64 = 4;

fn ram_hash(ram: &[u8; 0x800]) -> u64 {
    let mut hasher = DefaultHasher::new();
    hasher.write(ram);
    hasher.finish()
}

/// What the scorer hands back to the caller's thread.
#[derive(Default)]
struct Scored {
    /// Steps closed and not yet taken.
    reports: Vec<StepReport>,
    now: Option<Now>,
    /// Frames scored since the last sync.
    done: u64,
    /// The scorer's machine after frame `.0` (since the last sync) differs from the picture's: the picture starts again
    /// from it.
    resync: Option<(u64, MachineState)>,
    desyncs: u32,
    /// The picture's frames played before its last restart (an older epoch) are not checked.
    epoch: u32,
}

/// The scorer's thread: the reward play and its count of frames since the last sync.
struct Scorer {
    play: Play,
    done: u64,
    scored: Arc<Mutex<Scored>>,
}

/// The machine at a sync (power on, a load): the picture starts from it.
struct Synced {
    machine: MachineState,
    frames: u32,
    still: Option<Vec<u8>>,
}

enum Job {
    Frame { pad: u8, pad2: u8, hash: u64, epoch: u32 },
    Run(Box<dyn FnOnce(&mut Scorer) + Send>),
}

impl Scorer {
    fn run(mut self, jobs: Receiver<Job>) {
        while let Ok(job) = jobs.recv() {
            match job {
                Job::Frame { pad, pad2, hash, epoch } => self.frame(pad, pad2, hash, epoch),
                Job::Run(call) => call(&mut self),
            }
        }
    }

    fn frame(&mut self, pad: u8, pad2: u8, hash: u64, epoch: u32) {
        let report = self.play.frame(pad, pad2);
        self.done += 1;
        let same = ram_hash(zelda::Nes::ram(self.play.nes())) == hash;
        let now = (report.is_some() || self.done.is_multiple_of(NOW_EVERY)).then(|| self.play.now());
        let mut s = self.scored.lock();
        s.reports.extend(report);
        s.done = self.done;
        if now.is_some() {
            s.now = now;
        }
        if !same && epoch == s.epoch && s.resync.is_none() {
            s.desyncs += 1;
            s.resync = Some((self.done, self.play.nes().inner().snapshot()));
        }
    }

    /// Both machines start again here (power on, a load).
    fn synced(&mut self) -> Synced {
        self.done = 0;
        let now = self.play.now();
        {
            let mut s = self.scored.lock();
            s.done = 0;
            s.resync = None;
            s.now = Some(now);
        }
        let core = self.play.nes().inner();
        let mut still = vec![0u8; FRAME_BYTES];
        Synced { machine: core.snapshot(), frames: self.play.frames(), still: rgb(core, &mut still).then_some(still) }
    }
}

/// The picture's machine: the frames as they are played, with their sound.
struct Front {
    core: ZCore,
    sound: LiveSound,
    started: bool,
    /// Frames played since the last sync; the inputs of those the scorer may still restart the picture before.
    played: u64,
    pending: VecDeque<(u64, u8, u8)>,
    /// Frames recorded at the last sync.
    base: u32,
    epoch: u32,
    /// The scorer's picture at the sync, until this machine draws its own.
    still: Option<Vec<u8>>,
    /// Why the scorer stopped, if it has (the game plays on, unscored).
    stopped: Option<String>,
}

impl Front {
    fn start(&mut self, synced: Synced) {
        self.core.restore(&synced.machine);
        self.played = 0;
        self.pending.clear();
        self.base = synced.frames;
        self.still = synced.still;
        self.started = true;
        self.sound.restart(&mut self.core);
    }
}

/// Reward play (`docs/reward-play.md`): start with `power_on(name)` or `load(state)`, then `step(buttons, buttons2)`
/// once a frame; the steps the scorer has closed since come back as dicts (the label, how it was read, its terms, the
/// network's play of the label). `now()` is the panel's state, `screen()` the picture, `replay(meta, ending)` the
/// recording so far, `state_file()` a savestate with its route step, `sync()` the steps once the scorer caught up.
#[pyclass(module = "triforce._native", name = "RewardPlay", frozen)]
pub struct PyRewardPlay {
    front: Mutex<Front>,
    scored: Arc<Mutex<Scored>>,
    jobs: Mutex<Option<Sender<Job>>>,
    thread: Mutex<Option<JoinHandle<()>>>,
    route: String,
}

const STOPPED: &str = "the scorer stopped (its panic is in the terminal): the game plays on unscored";

fn not_started() -> PyErr {
    PyRuntimeError::new_err("call power_on() or load() first")
}

impl PyRewardPlay {
    /// Runs `call` on the scorer's thread once it has scored every frame sent before; its result.
    fn call<T: Send + 'static>(&self, py: Python<'_>, call: impl FnOnce(&mut Scorer) -> T + Send + 'static) -> PyResult<T> {
        let (tx, rx) = mpsc::channel();
        let job = Job::Run(Box::new(move |scorer| {
            let _ = tx.send(call(scorer));
        }));
        let sent = self.jobs.lock().as_ref().is_some_and(|jobs| jobs.send(job).is_ok());
        if !sent {
            return Err(PyRuntimeError::new_err(STOPPED));
        }
        py.detach(move || rx.recv()).map_err(|_| PyRuntimeError::new_err(STOPPED))
    }

    /// The steps closed and not yet taken, as dicts.
    fn take<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let reports = std::mem::take(&mut self.scored.lock().reports);
        reports_list(py, &reports)
    }
}

fn reports_list<'py>(py: Python<'py>, reports: &[StepReport]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for report in reports {
        list.append(step_dict(py, report)?)?;
    }
    Ok(list)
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
    d.set_item("problem", n.problem.clone())?;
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
        // The scorer's machine draws too: its picture is the still shown at a sync until the picture's own first frame.
        let control = EnvControl::standalone(0, 60.0, FRAME_BYTES);
        control.set_render(true);
        let live = (PoolNes::new(ZCore::power_on(rom.clone()), Some(control)), PoolStore(TfzStore::new(&data, rom.clone())));
        let shadow = network
            .then(|| (PoolNes::new(ZCore::power_on(rom.clone()), None), PoolStore(TfzStore::new(&data, rom.clone()))));
        let play = RewardPlay::new(data, route, live, shadow).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let scored = Arc::new(Mutex::new(Scored::default()));
        let scorer = Scorer { play, done: 0, scored: scored.clone() };
        let (jobs, received) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("reward-play scorer".into())
            .spawn(move || scorer.run(received))
            .map_err(|e| PyRuntimeError::new_err(format!("the scorer's thread did not start: {e}")))?;
        let front = Front {
            core: ZCore::power_on(rom),
            sound: LiveSound::new(),
            started: false,
            played: 0,
            pending: VecDeque::new(),
            base: 0,
            epoch: 0,
            still: None,
            stopped: None,
        };
        Ok(PyRewardPlay {
            front: Mutex::new(front),
            scored,
            jobs: Mutex::new(Some(jobs)),
            thread: Mutex::new(Some(thread)),
            route: route.to_owned(),
        })
    }

    /// Console power on to the game's first playable frame (the name in slot 1 by inputs alone, after `delay` idle
    /// frames on the file-select screen: 0 for a person's game, a run's own to replay its game): a new recording.
    /// `name`: 1 to 8 of A-Z, 0-9 and space.
    #[pyo3(signature = (name, delay=0))]
    fn power_on(&self, py: Python<'_>, name: &str, delay: u32) -> PyResult<()> {
        let name = name.to_owned();
        let synced = self.call(py, move |s| s.play.power_on(&name, delay).map(|()| s.synced()))?.map_err(env_err)?;
        self.front.lock().start(synced);
        Ok(())
    }

    /// Starts from a state file's bytes on route step `step` (None: the route's first step in Link's room); `entry`:
    /// (bombs, item taken) as Link came into the room, for a state inside its play; `randomize`: a natural RNG phase
    /// from `seed` (a route state, as a chain loads it), else exactly as saved.
    #[pyo3(signature = (state, step=None, entry=None, randomize=false, seed=0))]
    fn load(
        &self,
        py: Python<'_>,
        state: &[u8],
        step: Option<usize>,
        entry: Option<(i32, bool)>,
        randomize: bool,
        seed: u64,
    ) -> PyResult<()> {
        let state = state.to_vec();
        let synced = self
            .call(py, move |s| s.play.load(&state, step, entry, randomize, seed).map(|()| s.synced()))?
            .map_err(env_err)?;
        self.front.lock().start(synced);
        Ok(())
    }

    /// Loads a savestate mid-session (recorded as a LOAD); the open step and the episode end there unscored.
    #[pyo3(signature = (state, step=None, entry=None))]
    fn load_savestate(&self, py: Python<'_>, state: &[u8], step: Option<usize>, entry: Option<(i32, bool)>) -> PyResult<()> {
        if !self.front.lock().started {
            return Err(not_started());
        }
        let state = state.to_vec();
        let synced =
            self.call(py, move |s| s.play.load_savestate(&state, step, entry).map(|()| s.synced()))?.map_err(env_err)?;
        self.front.lock().start(synced);
        Ok(())
    }

    /// The machine as a `TFZSTATE` file, the route step it is on and the room's entry facts: (bytes, step, entry).
    fn state_file<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, Option<usize>, Option<(i32, bool)>)> {
        if !self.front.lock().started {
            return Err(not_started());
        }
        let (bytes, step, entry) =
            self.call(py, |s| s.play.state_file(|s| s.machine.inner.release_pad2()))?.map_err(env_err)?;
        Ok((PyBytes::new(py, &bytes), step, entry))
    }

    /// One frame on the picture's machine (`buttons` on controller 1, `buttons2` on controller 2), sent on to the
    /// scorer. Returns the steps the scorer closed since the last call (dicts, oldest first; usually none).
    #[pyo3(signature = (buttons, buttons2=0))]
    fn step<'py>(&self, py: Python<'py>, buttons: u8, buttons2: u8) -> PyResult<Bound<'py, PyList>> {
        let mut front = self.front.lock();
        if !front.started {
            return Err(not_started());
        }
        let f = &mut *front;
        let reports = py.detach(|| {
            let (resync, done, reports) = {
                let mut s = self.scored.lock();
                let resync = s.resync.take();
                if resync.is_some() {
                    s.epoch += 1;
                    f.epoch = s.epoch;
                }
                (resync, s.done, std::mem::take(&mut s.reports))
            };
            if let Some((at, machine)) = resync {
                // The scorer's machine after frame `at`, then the frames played since.
                f.core.restore(&machine);
                for &(_, pad, pad2) in f.pending.iter().filter(|&&(n, ..)| n > at) {
                    f.core.run_frame_pads(pad, pad2, true);
                }
                f.sound.restart(&mut f.core);
            }
            f.sound.before(&f.core);
            f.core.run_frame_pads(buttons, buttons2, true);
            f.sound.after(&f.core);
            f.still = None;
            f.played += 1;
            if f.stopped.is_none() {
                f.pending.push_back((f.played, buttons, buttons2));
                while f.pending.front().is_some_and(|&(n, ..)| n <= done) {
                    f.pending.pop_front();
                }
                let job = Job::Frame { pad: buttons, pad2: buttons2, hash: ram_hash(f.core.ram()), epoch: f.epoch };
                if !self.jobs.lock().as_ref().is_some_and(|jobs| jobs.send(job).is_ok()) {
                    f.stopped = Some(STOPPED.to_owned());
                    f.pending.clear();
                }
            }
            reports
        });
        reports_list(py, &reports)
    }

    /// Closes the open step now (before saving): the steps not yet taken, the closed one last.
    fn flush<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        if !self.front.lock().started {
            return Err(not_started());
        }
        self.call(py, |s| {
            let report = s.play.flush();
            s.scored.lock().reports.extend(report);
        })?;
        self.take(py)
    }

    /// Waits for the scorer to score every frame played: the steps not yet taken.
    fn sync<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.call(py, |_| ())?;
        self.take(py)
    }

    /// Where the game stands: room, route step, family, hearts, the heart price, the objective, counts (the scorer's,
    /// `behind` frames late), `desyncs` (frames the picture's machine differed from the scorer's: restarted from it).
    fn now<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let front = self.front.lock();
        if !front.started {
            return Err(not_started());
        }
        let s = self.scored.lock();
        let d = match &s.now {
            Some(now) => now_dict(py, now)?,
            None => PyDict::new(py),
        };
        d.set_item("frame", u64::from(front.base) + front.played)?;
        d.set_item("behind", front.played.saturating_sub(s.done))?;
        d.set_item("desyncs", s.desyncs)?;
        if let Some(why) = &front.stopped {
            d.set_item("problem", why)?;
        }
        Ok(d)
    }

    /// The last frame as a (240, 256, 3) uint8 array; None before a frame is drawn.
    fn screen<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let front = self.front.lock();
        let mut buf = vec![0u8; FRAME_BYTES];
        let pixels = if rgb(&front.core, &mut buf) {
            buf
        } else if let Some(still) = &front.still {
            still.clone()
        } else {
            return Ok(None);
        };
        Ok(Some(PyArray::from_vec(py, pixels).reshape(FRAME_SHAPE)?.into_any()))
    }

    /// CPU RAM ($0000-$07FF) as it stands on the picture's machine.
    #[getter]
    fn ram<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.front.lock().core.ram())
    }

    /// Input frames played (recorded, once the scorer has them).
    #[getter]
    fn frames(&self) -> u64 {
        let front = self.front.lock();
        u64::from(front.base) + front.played
    }

    #[getter]
    fn route(&self) -> String {
        self.route.clone()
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
        if !self.front.lock().started {
            return Err(not_started());
        }
        let ending = Ending {
            kind: u8::try_from(kind).expect("few endings"),
            result: result.to_owned(),
            outcome: String::new(),
            reason: reason.to_owned(),
        };
        let bytes = self.call(py, move |s| -> Result<Option<Vec<u8>>, env::EnvError> {
            let Some(rec) = s.play.nes().recorder() else {
                return Ok(None);
            };
            let mut rec = rec.clone();
            if let serde_json::Value::Object(meta) = meta {
                for (key, value) in meta {
                    rec.set_meta(&key, value);
                }
            }
            let (end, step, _) = s.play.state_file(|_| {})?;
            let context = Context { step: step.and_then(|s| u16::try_from(s).ok()), ..Context::default() };
            Ok(Some(rec.finish(0, ending, context, &end)))
        })?;
        match bytes.map_err(env_err)? {
            Some(bytes) => Ok(PyBytes::new(py, &bytes)),
            None => Err(PyRuntimeError::new_err("nothing is recorded")),
        }
    }

    /// Sound on or off at `speed` (the frames' rate against the console's); why there is none, else None.
    #[pyo3(signature = (on, speed=1.0))]
    fn set_sound(&self, on: bool, speed: f64) -> PyResult<Option<String>> {
        if !(speed.is_finite() && speed > 0.0) {
            return Err(PyValueError::new_err(format!("speed {speed}: a positive number")));
        }
        let mut front = self.front.lock();
        let f = &mut *front;
        Ok(f.sound.set(on, speed, &mut f.core))
    }

    /// What is heard from the next frame on: `music` (the songs), `effects` (tunes, noises, samples, jingles) and
    /// `heart_beep` (the low-hearts beep, an effect: heard only with `effects`).  Everything by default.
    #[pyo3(signature = (music=true, effects=true, heart_beep=true))]
    fn set_mix(&self, music: bool, effects: bool, heart_beep: bool) {
        self.front.lock().sound.set_mix(Mix { music, effects, beep: heart_beep });
    }

    #[getter]
    fn sound(&self) -> bool {
        self.front.lock().sound.heard()
    }
}

impl Drop for PyRewardPlay {
    fn drop(&mut self) {
        // The scorer ends once its queue closes.
        self.jobs.lock().take();
        if let Some(thread) = self.thread.lock().take() {
            let _ = thread.join();
        }
    }
}

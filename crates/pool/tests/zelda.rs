//! The Zelda adapters in a pool, on zcore with the regenerated `TFZSTATE` start states in `triforce/states`
//! (skipped when the ROM is missing).

use env::chain::{ChainEnv, ChainStatus, Route, RunResult};
use env::config::{GameData, HpBound, RamRandomization};
use env::explore::random_action;
use env::observation::Observation;
use env::specialist_env::{EnvOptions, SpecialistEnv};
use env::{EnvError, StateStore};
use pool::rollout::{Actor, Decision, EnvRollout, Record, Situation};
use pool::zelda::{
    ACTION_MASK, ChainRunEnv, EvalEnv, EvalJob, LINK, TrainEnv, ZeldaAction, ZeldaEvent, interrupt_code, obs_layout,
    write_observation,
};
use parking_lot::Mutex;
use pool::{Column, EnvControl, EnvInit, Jobs, ObsData, Pool, PoolEnv, PoolOptions, SearchEnv};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use replay::{Event, Player, RecordOptions, Replay, Source, StateKind};
use std::sync::{Arc, LazyLock};
use zcore::{MachineState, Rom, ZCore};
use zelda::{ActionKind, ActionMask, MASK_SIZE, Nes, SessionSnapshot};

/// zcore as a `zelda::Nes`; `.1` counts every frame run (look-ahead included; restores don't rewind it).
struct Counted(ZCore, u64);

impl Nes for Counted {
    type State = MachineState;

    fn run_frame(&mut self, buttons: u8, render: bool) {
        self.0.run_frame(buttons, render);
        self.1 += 1;
    }

    fn ram(&self) -> &[u8; 0x800] {
        self.0.ram()
    }

    fn prg_ram(&self) -> &[u8; 0x2000] {
        self.0.prg_ram()
    }

    fn poke(&mut self, addr: u16, value: u8) {
        self.0.poke(addr, value);
    }

    fn snapshot(&self) -> MachineState {
        self.0.snapshot()
    }

    fn restore(&mut self, state: &MachineState) {
        self.0.restore(state);
    }

    fn poke_state(state: &mut MachineState, addr: u16, value: u8) {
        state.poke(addr, value);
    }
}

/// Palette indices of the last rendered frame as gray RGB (false when it wasn't rendered).
fn rgb(nes: &Counted, out: &mut [u8]) -> bool {
    let Some(pixels) = nes.0.pixels() else {
        return false;
    };
    for (o, &p) in out.as_chunks_mut::<3>().0.iter_mut().zip(pixels.iter()) {
        o.fill(p);
    }
    true
}

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The ROM (`$TRIFORCE_ROM`, else `roms/zelda.nes`). Missing: panics (`test_rom`), or None with
/// `TRIFORCE_ALLOW_NO_ROM=1`.
fn rom() -> Option<Arc<Rom>> {
    test_rom::path()?; // before the LazyLock, so every test fails with the ROM message, not a poisoned lock
    static ROM: LazyLock<Option<Arc<Rom>>> =
        LazyLock::new(|| test_rom::bytes().map(|bytes| Rom::from_ines(&bytes).expect("valid Zelda ROM")));
    ROM.clone()
}

fn open_core() -> Option<Counted> {
    Some(Counted(ZCore::power_on(rom()?), 0))
}

/// A named state of `triforce/states`, or a path as given.
fn state_path(name: &str) -> PathBuf {
    if Path::new(name).is_absolute() {
        return PathBuf::from(name);
    }
    repo().join(format!("triforce/states/{name}.state"))
}

fn read_state(name: &str) -> std::io::Result<Vec<u8>> {
    std::fs::read(state_path(name))
}

fn state_error(e: impl std::fmt::Display) -> EnvError {
    EnvError::State(e.to_string())
}

/// The regenerated start states, `triforce/states/<name>.state` (read-only).
struct TfzStore;

impl StateStore<MachineState> for TfzStore {
    fn load(&self, name: &str) -> Result<SessionSnapshot<MachineState>, EnvError> {
        self.decode(&self.bytes(name)?)
    }

    fn save(&self, _: &Path, _: &SessionSnapshot<MachineState>) -> Result<(), EnvError> {
        Err(EnvError::State("read-only store".into()))
    }

    fn bytes(&self, name: &str) -> Result<Vec<u8>, EnvError> {
        read_state(name).map_err(|e| state_error(format!("{}: {e}", state_path(name).display())))
    }

    fn encode(&self, snapshot: &SessionSnapshot<MachineState>) -> Result<Vec<u8>, EnvError> {
        let rom = rom().ok_or_else(|| state_error("ROM not found"))?;
        Ok(zelda::state_file::encode(&rom, snapshot))
    }

    fn decode(&self, bytes: &[u8]) -> Result<SessionSnapshot<MachineState>, EnvError> {
        let rom = rom().ok_or_else(|| state_error("ROM not found"))?;
        zelda::state_file::decode(&rom, bytes).map_err(state_error)
    }

    fn power_on(&self) -> Result<MachineState, EnvError> {
        Ok(ZCore::power_on(rom().ok_or_else(|| state_error("ROM not found"))?).snapshot())
    }

    /// The checked-in idle states (`triforce/states/power_on`); the console's second timing has none yet.
    fn power_on_idle(&self, frames: u32) -> Result<Option<MachineState>, EnvError> {
        if !idle_states_are_here() {
            return Ok(None);
        }
        Ok(Some(self.load(&zelda::power_on::idle_state_name(frames))?.machine))
    }
}

/// Whether this process's consoles have saved idle states: the second timing's are written when a generation turns to
/// it (docs/architecture.md, "The console's timing"). Without them a run idles from power on.
fn idle_states_are_here() -> bool {
    zcore::Timing::default() == zcore::Timing::V1
}

/// [`TfzStore`] without the idle states: a power-on run idles every frame of its delay.
struct NoIdleStore;

impl StateStore<MachineState> for NoIdleStore {
    fn load(&self, name: &str) -> Result<SessionSnapshot<MachineState>, EnvError> {
        TfzStore.load(name)
    }

    fn save(&self, path: &Path, snapshot: &SessionSnapshot<MachineState>) -> Result<(), EnvError> {
        TfzStore.save(path, snapshot)
    }

    fn bytes(&self, name: &str) -> Result<Vec<u8>, EnvError> {
        TfzStore.bytes(name)
    }

    fn encode(&self, snapshot: &SessionSnapshot<MachineState>) -> Result<Vec<u8>, EnvError> {
        TfzStore.encode(snapshot)
    }

    fn decode(&self, bytes: &[u8]) -> Result<SessionSnapshot<MachineState>, EnvError> {
        TfzStore.decode(bytes)
    }

    fn power_on(&self) -> Result<MachineState, EnvError> {
        TfzStore.power_on()
    }
}

const SPECIALIST: &str = "stalfos-keese-gel";
const START: &str = "1_73s_0";

fn data() -> Arc<GameData> {
    GameData::load(&repo()).expect("game data")
}

fn start_opts() -> EnvOptions {
    EnvOptions {
        start_state: Some(START.into()),
        ..Default::default()
    }
}

fn config(data: &GameData, max_steps: i64) -> Arc<env::SpecialistConfig> {
    specialist_config(data, SPECIALIST, max_steps)
}

fn specialist_config(data: &GameData, name: &str, max_steps: i64) -> Arc<env::SpecialistConfig> {
    let mut c = (*data.specialists[name]).clone();
    c.max_steps = max_steps;
    Arc::new(c)
}

fn obs_data(obs: &Observation) -> ObsData {
    let mut data = ObsData::new(Arc::new(obs_layout(false)));
    write_observation(obs, &mut data.row());
    data
}

/// Whether row `t` of a rollout's observations holds `expected`.
fn row_is(r: &EnvRollout<ZeldaAction>, t: usize, expected: &ObsData) -> bool {
    r.obs.columns.iter().enumerate().all(|(k, c)| {
        let n = expected.layout().keys()[k].len();
        let range = t * n..(t + 1) * n;
        match c {
            Column::I64(v) => v[range] == *expected.i64(k),
            Column::F32(v) => v[range] == *expected.f32(k),
            Column::Bool(v) => v[range] == *expected.bool(k),
        }
    })
}

/// A test actor: `pick(mask, job)` chooses every action (behind a lock; one env keeps the order fixed). Every
/// value is 1, so a bootstrapped truncation would show.
struct Picks<F>(Mutex<F>);

fn picks<F: FnMut(&ActionMask, i64) -> zelda::Action + Send>(pick: F) -> Arc<Picks<F>> {
    Arc::new(Picks(Mutex::new(pick)))
}

impl<F: FnMut(&ActionMask, i64) -> zelda::Action + Send> Actor<ZeldaAction> for Picks<F> {
    type Scratch = ();

    fn scratch(&self) {}

    fn act(
        &self,
        obs: &ObsData,
        _: i64,
        job: i64,
        _: i64,
        _: Situation,
        _: &mut (),
    ) -> Result<(ZeldaAction, Decision), String> {
        let flat: [bool; MASK_SIZE] = obs.bool(ACTION_MASK).try_into().unwrap();
        let action = (self.0.lock())(&ActionMask::from_flat(&flat), job);
        Ok((indices_in(action, obs), Decision::default()))
    }

    fn value(&self, _: &ObsData, _: i64, _: &mut ()) -> Result<f32, String> {
        Ok(1.0)
    }
}

struct Expected {
    obs: ObsData,
    reward: f32,
    frames: i64,
    interrupt: i64,
    terminated: bool,
    truncated: bool,
}

#[test]
fn train_env_rows_match_the_env_played_directly() {
    let Some(nes) = open_core() else { return };
    let data = data();
    let config = config(&data, 12);
    let seed = 9;

    // Directly: the SpecialistEnv on the bare emulator, seeded like pool env 0.
    let mut direct =
        SpecialistEnv::new(config.clone(), data.clone(), nes, TfzStore, start_opts()).unwrap();
    direct.rng = pool::env_rng(seed, 0);
    let mut action_rng = ChaCha8Rng::seed_from_u64(1);
    let first = obs_data(&direct.reset(None, None).unwrap().0);
    let mut actions = VecDeque::new();
    let mut expected = Vec::new();
    for _ in 0..40 {
        let action = random_action(direct.session().mask(), &mut action_rng, None);
        actions.push_back(action);
        let r = direct.step(action).unwrap();
        let done = r.terminated || r.truncated;
        let obs = if done {
            obs_data(&direct.reset(None, None).unwrap().0)
        } else {
            obs_data(&r.obs)
        };
        expected.push(Expected {
            obs,
            reward: r.reward as f32,
            frames: r.info.frames as i64,
            interrupt: interrupt_code(r.info.interrupt),
            terminated: r.terminated,
            truncated: r.truncated,
        });
    }
    let episodes = expected.iter().filter(|e| e.terminated || e.truncated).count();
    assert!(episodes >= 2, "max_steps 12 ends episodes");

    // In a pool.
    let mut nes = Some(direct.into_parts().0.into_nes());
    let pool = Pool::new(PoolOptions::new(1, 1, seed), |init| {
        let nes = nes.take().unwrap();
        TrainEnv::new(
            config.clone(),
            data.clone(),
            nes,
            TfzStore,
            start_opts(),
            init,
            None,
        )
    })
    .unwrap();
    let mut rollouts = pool.rollout(40, picks(move |_, _| actions.pop_front().unwrap())).unwrap();
    let (_, r) = rollouts.pop().unwrap();
    assert!(row_is(&r, 0, &first));
    for (i, e) in expected.iter().enumerate() {
        assert!(row_is(&r, i + 1, &e.obs), "step {i} observation");
        assert_eq!(
            (r.reward[i], r.frames[i], r.interrupt[i], r.terminated[i], r.truncated[i]),
            (e.reward, e.frames, e.interrupt, e.terminated, e.truncated),
            "step {i}"
        );
        assert_eq!(r.bootstrap_value[i], 0.0, "max-steps truncations don't bootstrap");
    }
    let ended: Vec<_> = pool
        .poll_events()
        .into_iter()
        .filter_map(|(_, e)| match e {
            ZeldaEvent::Episode { info, job } => Some((info, job)),
            _ => None,
        })
        .collect();
    assert_eq!(ended.len(), episodes);
    assert!(ended.iter().all(|(i, _)| i.terminal.is_some()));
    // Each episode event carries the job key of its rows (the terminal row's).
    let terminal_jobs: Vec<i64> = expected
        .iter()
        .enumerate()
        .filter(|(_, e)| e.terminated || e.truncated)
        .map(|(i, _)| r.job[i])
        .collect();
    assert_eq!(ended.iter().map(|(_, j)| *j).collect::<Vec<_>>(), terminal_jobs);
    assert!(terminal_jobs.windows(2).all(|w| w[0] != w[1]));
}

#[test]
fn chain_runs_in_a_pool_match_direct_runs() {
    let Some(nes) = open_core() else { return };
    let data = data();
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, None).unwrap();
    let seeds = [3u64, 4];
    let cap = 80;

    let mut direct = ChainEnv::new(data.clone(), nes, TfzStore, route.clone());
    direct.max_steps = cap;
    let mut runs: Vec<RunResult> = Vec::new();
    for &seed in &seeds {
        let mut action_rng = ChaCha8Rng::seed_from_u64(100 + seed);
        let mut status = direct
            .reset(Some(seed), &mut ChaCha8Rng::seed_from_u64(seed))
            .unwrap();
        loop {
            match status {
                ChainStatus::Done(r) => break runs.push(r),
                ChainStatus::Act { obs, .. } => {
                    let mask = ActionMask::from_flat(&obs.action_mask);
                    status = direct
                        .step(random_action(&mask, &mut action_rng, None))
                        .unwrap();
                }
            }
        }
    }

    let policies: Vec<Arc<str>> = data
        .families
        .keys()
        .map(|k| Arc::from(k.as_str()))
        .collect();
    let mut nes = Some(direct.into_parts().0.into_nes());
    let jobs = Jobs::new(seeds);
    let pool = Pool::new(PoolOptions::new(1, 1, 0), |init| {
        let nes = nes.take().unwrap();
        let mut env = ChainRunEnv::new(
            data.clone(),
            nes,
            TfzStore,
            route.clone(),
            jobs.clone(),
            policies.clone(),
            init,
            None,
        );
        env.chain_mut().max_steps = cap;
        Ok::<_, EnvError>(env)
    })
    .unwrap();
    let mut rngs: HashMap<i64, ChaCha8Rng> = HashMap::new();
    let actor = picks(move |mask, job| {
        let rng = rngs.entry(job).or_insert_with(|| ChaCha8Rng::seed_from_u64(100 + job as u64));
        random_action(mask, rng, None)
    });
    pool.play(actor, Record::Off).unwrap();
    assert!(pool.wait_idle(None).unwrap());
    let events: Vec<ZeldaEvent> = pool.poll_events().into_iter().map(|(_, e)| e).collect();
    let run = events.iter().filter(|e| matches!(e, ZeldaEvent::Run(_))).count();
    assert_eq!(run, seeds.len());
    assert_eq!(pool.active(), 0);
    let mut pooled: Vec<RunResult> = events
        .iter()
        .filter_map(|e| match e {
            ZeldaEvent::Run(r) => Some((**r).clone()),
            _ => None,
        })
        .collect();
    // The pool's actor reports every decision (the direct runs have no actor): one per step of each room.
    for room in pooled.iter_mut().flat_map(|r| r.rooms.iter_mut()) {
        assert_eq!(room.decisions.decisions as u64, room.steps, "{room:?}");
        room.decisions = Default::default();
    }
    assert_eq!(pooled, runs);
    // Room events per run: each run reports its start room first, then only changes.
    let mut per_run = vec![Vec::new()];
    for e in &events {
        match e {
            ZeldaEvent::Room(r) => per_run.last_mut().unwrap().push(r),
            ZeldaEvent::Run(_) => per_run.push(Vec::new()),
            _ => {}
        }
    }
    assert!(per_run.pop().unwrap().is_empty());
    assert_eq!(per_run.len(), seeds.len());
    for (rooms, run) in per_run.iter().zip(&runs) {
        assert_eq!((rooms[0].level, rooms[0].room), (0, 0x77));
        assert_eq!(&*rooms[0].specialist, run.rooms[0].specialist.as_str());
        assert!(
            rooms.windows(2).all(|w| w[0] != w[1]),
            "only changes are reported"
        );
    }
}

/// A test actor that records (policy, job, step) of every decision, and the situation the env reported with the
/// observation's health (`link` hearts / 16, containers / 16): the zora policy walks E (MOVE E 16), any other waits
/// (WAIT 8), each falling back to a legal action where the mask forbids it.
struct Recorder {
    zora: i64,
    decisions: Mutex<Vec<(i64, i64, i64)>>,
    situations: Mutex<Vec<(i64, Situation, [f32; 2])>>,
}

impl Actor<ZeldaAction> for Recorder {
    type Scratch = ();

    fn scratch(&self) {}

    fn act(
        &self,
        obs: &ObsData,
        policy: i64,
        job: i64,
        step: i64,
        situation: Situation,
        _: &mut (),
    ) -> Result<(ZeldaAction, Decision), String> {
        self.decisions.lock().push((policy, job, step));
        // observation.rs `l::HP` and `l::MAX_HP`.
        let link = obs.f32(LINK);
        self.situations.lock().push((job, situation, [link[10], link[11]]));
        let flat: [bool; MASK_SIZE] = obs.bool(ACTION_MASK).try_into().unwrap();
        let mask = ActionMask::from_flat(&flat);
        let wanted = zelda::Action::parse(if policy == self.zora { "MOVE E 16" } else { "WAIT 8" }).unwrap();
        let action = if mask.is_allowed(&wanted) {
            wanted
        } else {
            random_action(&mask, &mut ChaCha8Rng::seed_from_u64(0), None)
        };
        Ok((indices_in(action, obs), Decision::default()))
    }

    fn value(&self, _: &ObsData, _: i64, _: &mut ()) -> Result<f32, String> {
        Ok(1.0)
    }
}

/// F153: past a handoff (ow-zora walks E out of 0x5a into ow-moblin's 0x5b) every decision is acted on by the
/// room's specialist's policy index, keyed by the run's seed, and `step` counts the run's decisions from 0 across
/// rooms (the keyed noise of a sampled policy depends on it). Chain 1's entry state: walking straight E from it
/// reaches 0x5b (chain 0's Link enters in line with an obstacle). Round 25: every decision's situation carries the
/// health of the observation it acts on (`low` act modes switch on it), hits included.
#[test]
fn chain_decisions_carry_the_room_specialists_policy_and_the_run_step() {
    let Some(nes) = open_core() else { return };
    let data = data();
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some("0_5aw_1")).unwrap();
    let seeds = [5u64, 6];
    let policies: Vec<Arc<str>> = vec![Arc::from("ow-moblin"), Arc::from("ow-zora")];
    let mut nes = Some(nes);
    let jobs = Jobs::new(seeds);
    let pool = Pool::new(PoolOptions::new(1, 1, 0), |init| {
        let mut env = ChainRunEnv::new(
            data.clone(),
            nes.take().unwrap(),
            TfzStore,
            route.clone(),
            jobs.clone(),
            policies.clone(),
            init,
            None,
        );
        env.chain_mut().max_steps = 40;
        Ok::<_, EnvError>(env)
    })
    .unwrap();
    let actor = Arc::new(Recorder {
        zora: 1,
        decisions: Mutex::new(Vec::new()),
        situations: Mutex::new(Vec::new()),
    });
    pool.play(actor.clone(), Record::Off).unwrap();
    assert!(pool.wait_idle(None).unwrap());
    let runs: Vec<RunResult> = pool
        .poll_events()
        .into_iter()
        .filter_map(|(_, e)| match e {
            ZeldaEvent::Run(r) => Some((*r).clone()),
            _ => None,
        })
        .collect();
    assert_eq!(runs.len(), seeds.len());
    let decisions = actor.decisions.lock();
    let situations = actor.situations.lock();
    let mut hurt = false;
    for run in &runs {
        let job = run.seed.unwrap() as i64;
        let names: Vec<&str> = run.rooms.iter().map(|r| r.specialist.as_str()).collect();
        assert_eq!(names[..2], ["ow-zora", "ow-moblin"], "{run:?}");
        let expected: Vec<(i64, i64, i64)> = run
            .rooms
            .iter()
            .flat_map(|room| {
                let p = policies.iter().position(|n| **n == *room.specialist).unwrap() as i64;
                std::iter::repeat_n(p, room.steps as usize)
            })
            .enumerate()
            .map(|(step, p)| (p, job, step as i64))
            .collect();
        let recorded: Vec<(i64, i64, i64)> = decisions.iter().copied().filter(|d| d.1 == job).collect();
        assert_eq!(recorded.len() as u64, run.steps);
        assert_eq!(recorded, expected);
        let seen: Vec<_> = situations.iter().filter(|s| s.0 == job).collect();
        assert_eq!(seen[0].1.health.unwrap().0 as f64, run.rooms[0].health_in);
        for (_, situation, [hp, max]) in &seen {
            let (hearts, containers) = situation.health.expect("a chain reports Link's health");
            assert_eq!((hearts / 16.0, containers / 16.0), (*hp, *max));
        }
        hurt |= seen.windows(2).any(|w| w[1].1.health.unwrap().0 < w[0].1.health.unwrap().0);
    }
    assert!(hurt, "Link takes a hit in one of the runs (the health the actor sees changes)");
}

#[test]
fn a_chain_specialist_without_a_model_ends_the_run_as_error() {
    let Some(nes) = open_core() else { return };
    let data = data();
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, None).unwrap();
    let policies: Vec<Arc<str>> = data
        .families
        .keys()
        .map(|k| Arc::from(k.as_str()))
        .collect();
    let mut env = ChainRunEnv::new(
        data.clone(),
        nes,
        TfzStore,
        route,
        Jobs::new([0u64]),
        policies,
        init(),
        None,
    );
    let first = data
        .specialist_for(zelda::MapLocation::new(0, 0x77, false))
        .unwrap()
        .to_owned();
    env.missing_mut()
        .insert(first.clone(), format!("no promoted model for {first}"));
    let mut obs = ObsData::new(Arc::new(obs_layout(false)));
    let mut events = Vec::new();
    assert_eq!(env.reset(obs.row(), &mut events).unwrap(), None);
    let [ZeldaEvent::Run(r)] = &events[..] else {
        panic!("{events:?}")
    };
    assert_eq!(
        (r.result.as_str(), r.reason.clone()),
        ("error", format!("no promoted model for {first}"))
    );
}

fn init() -> EnvInit {
    EnvInit {
        index: 0,
        rng: pool::env_rng(0, 0),
        control: EnvControl::standalone(0, 0.0, 240 * 256 * 3),
    }
}

#[test]
fn frames_publish_only_while_rendering() {
    let Some(nes) = open_core() else { return };
    let data = data();
    // The Goriya room at full health, no moves: Link stays in the room (no episode ends mid-test), waits for the
    // Goriyas and then attacks; beams make the session run look-ahead frames, which are never shown.
    let mut config = (*specialist_config(&data, "goriya", 1000)).clone();
    config.ram_randomization = RamRandomization {
        hp: Some((HpBound::Max, HpBound::Max)),
        full_hp: Some(1.0),
        ..Default::default()
    };
    let config = Arc::new(config);
    let opts = || EnvOptions {
        start_state: Some("1_44w_0".into()),
        ..Default::default()
    };
    let mut nes = Some(nes);
    let pool = Pool::new(PoolOptions::new(1, 1, 0), |init| {
        TrainEnv::new(
            config.clone(),
            data.clone(),
            nes.take().unwrap(),
            TfzStore,
            opts(),
            init,
            Some(rgb),
        )
    })
    .unwrap();
    let mut frame = vec![0u8; pool.frame_bytes()];
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let kinds = Arc::new(Mutex::new(Vec::new()));
    let script = Arc::new(Mutex::new(VecDeque::from(["MOVE E 16", "MOVE E 16"])));
    let actor = {
        let (kinds, script) = (kinds.clone(), script.clone());
        picks(move |mask, _| {
            let action = match script.lock().pop_front() {
                Some(text) => zelda::Action::parse(text).unwrap(),
                None => {
                    let mut mask = prefer_attacks(*mask);
                    mask.disallow_kind(ActionKind::Move);
                    random_action(&mask, &mut rng, None)
                }
            };
            kinds.lock().push(action.kind);
            action
        })
    };
    let step = || {
        let (_, r) = pool.rollout(1, actor.clone()).unwrap().pop().unwrap();
        assert!(!(r.terminated[0] || r.truncated[0]));
        r.frames[0] as u64
    };
    // Off the door tile (attacks are masked there).
    step();
    assert_eq!(pool.frame_counter(0).unwrap(), 0);
    pool.set_render(0, true).unwrap();
    let mut shown = step();
    for _ in 0..12 {
        shown += step();
        // Every real frame of the step, no look-ahead frames.
        assert_eq!(pool.frame_counter(0).unwrap(), shown);
    }
    assert_eq!(pool.frame(0, 0, &mut frame).unwrap(), Some(shown));
    assert!(
        frame
            .as_chunks::<3>()
            .0
            .iter()
            .all(|p| p[0] == p[1] && p[1] == p[2])
    );
    assert!(
        frame.iter().any(|&v| v != frame[0]),
        "a dungeon room isn't one color"
    );
    pool.set_render(0, false).unwrap();
    step();
    assert_eq!(pool.frame_counter(0).unwrap(), shown);
    assert_eq!(pool.frame(0, shown, &mut frame).unwrap(), None);
    let kinds = kinds.lock();
    assert!(kinds.contains(&ActionKind::Beams), "beams fired: {kinds:?}");
}

/// Attack kinds only when any is legal, else the whole mask.
fn prefer_attacks(mask: ActionMask) -> ActionMask {
    let mut attacks = mask;
    attacks.disallow_kind(ActionKind::Move);
    attacks.disallow_kind(ActionKind::Wait);
    if attacks.to_flat().iter().any(|&a| a) {
        attacks
    } else {
        mask
    }
}

/// Verifies `replay` on a bare zcore (every recorded state is the machine the replay reaches) and returns the
/// RAM and PRG-RAM it ends with.
fn replayed(replay: &Replay) -> ([u8; 0x800], [u8; 0x2000]) {
    let rom = rom().expect("the ROM");
    replay::verify(rom.clone(), replay.clone(), &read_state).expect("the replay verifies");
    let mut player = Player::open(rom, replay.clone(), &read_state).unwrap();
    while player.step(false).unwrap() {}
    player.finish().unwrap();
    (*player.nes().ram(), *player.nes().prg_ram())
}

/// The natural RNG state a replay's start wrote (`zelda::rng`): META `rng_phase`, and the frame-0 edits of
/// `$18-$24` are that phase's register, so the start reads back from either.
fn rng_start(replay: &Replay) -> u32 {
    let phase = replay.meta().unwrap()["rng_phase"].as_u64().expect("META rng_phase");
    let phase = u32::try_from(phase).unwrap();
    let mut reg = [None; zelda::rng::LEN];
    for e in replay.edits().map(|e| e.unwrap()).filter(|e| e.frame == 0 && (0x18..=0x24).contains(&e.addr)) {
        reg[usize::from(e.addr - 0x18)] = Some(e.value);
    }
    let reg = reg.map(|b| b.expect("all 13 bytes are frame-0 edits"));
    assert_eq!(reg, zelda::rng::natural(phase));
    assert_eq!(zelda::rng::phase_of(&reg), Some(phase));
    phase
}

fn recording(embed_start: bool) -> Option<Arc<RecordOptions>> {
    Some(Arc::new(RecordOptions {
        embed_start,
        ..Default::default()
    }))
}

/// What one recorded episode left: the machine's RAM and PRG-RAM at its end, every frame zcore ran since power-on
/// (look-ahead included), the episode's replay, and its other events.
type Recorded = ([u8; 0x800], [u8; 0x2000], u64, Replay, Vec<ZeldaEvent>);

/// Plays one episode of `env` with attacks preferred (random draws from `seed`), recording it with `options`.
fn play_recorded<E>(
    env: &mut E,
    control: &EnvControl,
    options: Option<Arc<RecordOptions>>,
    seed: u64,
    nes: impl Fn(&E) -> &Counted,
) -> Recorded
where
    E: PoolEnv<Action = ZeldaAction, Event = ZeldaEvent, Error = EnvError>,
{
    control.set_recording(options);
    let mut obs = ObsData::new(Arc::new(obs_layout(false)));
    let mut events = Vec::new();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let start = env.reset(obs.row(), &mut events).unwrap().expect("an episode");
    loop {
        let flat: [bool; MASK_SIZE] = obs.bool(ACTION_MASK).try_into().unwrap();
        let action = random_action(&prefer_attacks(ActionMask::from_flat(&flat)), &mut rng, None);
        let outcome = env
            .step(action.to_indices().map(|i| i as i64), obs.row(), &mut events)
            .unwrap();
        if outcome.terminated || outcome.truncated {
            let nes = nes(env);
            let (ram, prg_ram, emulated) = (*nes.ram(), *nes.prg_ram(), nes.1);
            let at = events.iter().position(|e| matches!(e, ZeldaEvent::Replay { .. })).expect("a replay");
            let ZeldaEvent::Replay { job, data } = events.remove(at) else { unreachable!() };
            assert_eq!(job, start.job, "the replay carries its episode's job key");
            return (ram, prg_ram, emulated, Replay::parse(data).expect("a readable replay"), events);
        }
    }
}

/// The Goriya room at full health (the NES full-health encoding), 30 steps: with attacks preferred, sword beams
/// fire; the health pokes land after the gain-control frames.
fn goriya_full_health(data: &GameData) -> Arc<env::SpecialistConfig> {
    let mut config = (*specialist_config(data, "goriya", 30)).clone();
    config.ram_randomization = RamRandomization {
        hp: Some((HpBound::Max, HpBound::Max)),
        full_hp: Some(1.0),
        ..Default::default()
    };
    Arc::new(config)
}

#[test]
fn recorded_eval_episodes_replay_to_the_same_machine() {
    let Some(nes) = open_core() else { return };
    let data = data();
    // Eval: an explicit start and seed per episode.
    let start = "1_44w_0";
    let opts = EnvOptions {
        explicit_starts: true,
        ..Default::default()
    };
    let jobs = Jobs::new([EvalJob {
        start_state: start.into(),
        seed: 11,
        clips: None,
    }]);
    let init = init();
    let control = init.control.clone();
    // No bombs: evaluation looks ahead for bombs alone (`zelda::LookAhead::Bombs`), so none runs here.
    let mut config = (*goriya_full_health(&data)).clone();
    config.items.bombs = env::config::BombUse::Never;
    let config = Arc::new(config);
    let mut env = EvalEnv::new(config, data.clone(), nes, TfzStore, opts, jobs, init, None).unwrap();
    let (ram, prg_ram, emulated, replay, events) =
        play_recorded(&mut env, &control, recording(false), 2, |e| e.env().session().nes().inner());
    let record = events
        .into_iter()
        .find_map(|e| match e {
            ZeldaEvent::Eval(r) => Some(*r),
            _ => None,
        })
        .expect("an eval record");
    // Recorded by name: the replay names the start state and pins its content.
    let file_hash = replay::file_hash(&read_state(start).unwrap());
    assert_eq!(replay.source().unwrap(), Source::File { name: start.into(), file_hash });
    assert!(replay.start_state().is_none());
    let meta = replay.meta().unwrap();
    assert_eq!(meta["seed"], 11);
    assert_eq!(meta["ending"]["outcome"], record.ending.as_str());
    assert_eq!(replay.ending_name() == "win", record.success);
    assert_eq!((record.start_state.as_str(), record.seed), (start, 11));
    assert!(record.steps > 0 && record.frames > 0);
    // Room visits cover the episode: they start in the reset room and their steps, frames and health add up.
    let (first, last) = (&record.visits[0], record.visits.last().unwrap());
    let location = first.location;
    assert_eq!((location.level, location.value, location.in_cave), record.room);
    assert_eq!(record.visits.iter().map(|v| v.steps as u64).sum::<u64>(), record.steps);
    assert_eq!(record.visits.iter().map(|v| v.frames).sum::<u64>(), record.frames);
    assert_eq!((first.health_in, last.health_out), (record.start_health, record.health));
    assert_eq!(record.to_json()["visits"].as_array().unwrap().len(), record.visits.len());
    // Load randomization edits come first, the models take over once Link is controllable; the replay covers
    // the gain-control frames and every step.
    assert!(replay.edits().any(|e| e.unwrap().frame == 0));
    assert!(zelda::rng::PHASES.contains(&rng_start(&replay)), "the start's natural RNG state is in the replay");
    let control_frame = replay.events().next().unwrap().unwrap();
    assert_eq!(control_frame.event, Event::Control);
    assert!(u64::from(replay.frames() - control_frame.frame) >= record.frames);
    // Evaluation runs no look-ahead but for bombs: zcore ran exactly the recorded frames since it powered on.
    assert_eq!(emulated, u64::from(replay.frames()));
    let mut obs = ObsData::new(Arc::new(obs_layout(false)));
    assert_eq!(env.reset(obs.row(), &mut Vec::new()).unwrap(), None, "one job");
    let (replayed_ram, replayed_prg_ram) = replayed(&replay);
    assert!(replayed_ram == ram, "RAM after replay");
    assert!(replayed_prg_ram == prg_ram, "PRG-RAM after replay");
}

#[test]
fn recorded_training_episodes_replay_past_their_look_aheads() {
    let Some(nes) = open_core() else { return };
    let data = data();
    let opts = EnvOptions {
        start_state: Some("1_44w_0".into()),
        ..Default::default()
    };
    let init = init();
    let control = init.control.clone();
    let config = goriya_full_health(&data);
    let mut env = TrainEnv::new(config, data.clone(), nes, TfzStore, opts, init, None).unwrap();
    // Seed 10: in the W doorway the mask offers MOVE W and E only (Link_FilterInput's band, Rooms49), and the draws
    // of seeds 2-8 walk Link straight back out W before any beam flies.
    let (ram, prg_ram, emulated, replay, _) =
        play_recorded(&mut env, &control, recording(true), 10, |e| e.env().session().nes().inner());
    // zcore ran every frame since it powered on, look-ahead included; the replay kept only the real ones.
    assert!(emulated > u64::from(replay.frames()), "look-ahead ran: {emulated} frames emulated");
    // Embedded: the replay carries the start state file (and still says which it was).
    assert_eq!(replay.source().unwrap(), Source::Embedded);
    assert_eq!(replay.start_state().unwrap().blob, read_state("1_44w_0").unwrap());
    assert_eq!(replay.meta().unwrap()["source"], serde_json::json!({"kind": "state", "name": "1_44w_0"}));
    let (replayed_ram, replayed_prg_ram) = replayed(&replay);
    assert!(replayed_ram == ram, "RAM after replay");
    assert!(replayed_prg_ram == prg_ram, "PRG-RAM after replay");
}

/// The names of every family, in the order chain pools index their policies.
fn all_policies(data: &GameData) -> Vec<Arc<str>> {
    data.families.keys().map(|k| Arc::from(k.as_str())).collect()
}

/// Plays the next chain run of `env` to its end with `pick` (the mask and the whole observation of each
/// decision), recorded with `options`: (the run, its replay).
fn play_chain_recorded<St>(
    env: &mut ChainRunEnv<Counted, St>,
    control: &EnvControl,
    options: RecordOptions,
    pick: impl FnMut(&ActionMask, &ObsData) -> zelda::Action,
) -> (RunResult, Replay)
where
    St: StateStore<MachineState> + Send + 'static,
{
    play_chain(env, control, options, false, pick)
}

/// [`play_chain_recorded`]; with `told`, the env learns of each decision before it executes, as `Pool::play` tells
/// it (`PoolEnv::decided`): the replay then carries every decision's TARGETS and MASKS.
fn play_chain<St>(
    env: &mut ChainRunEnv<Counted, St>,
    control: &EnvControl,
    options: RecordOptions,
    told: bool,
    mut pick: impl FnMut(&ActionMask, &ObsData) -> zelda::Action,
) -> (RunResult, Replay)
where
    St: StateStore<MachineState> + Send + 'static,
{
    control.set_recording(Some(Arc::new(options)));
    let mut obs = ObsData::new(Arc::new(obs_layout(false)));
    let mut events = Vec::new();
    let start = env.reset(obs.row(), &mut events).unwrap().expect("a run");
    loop {
        let flat: [bool; MASK_SIZE] = obs.bool(ACTION_MASK).try_into().unwrap();
        let action = indices_in(pick(&ActionMask::from_flat(&flat), &obs), &obs);
        if told {
            let decision = Decision::default();
            let decided =
                pool::Decided { policy: 0, action: &action, decision: &decision, distribution: None, danger: None, vetoed: &[] };
            env.decided(&decided);
        }
        if env.step(action, obs.row(), &mut events).unwrap().terminated {
            break;
        }
    }
    let (mut run, mut replay) = (None, None);
    for event in events {
        match event {
            ZeldaEvent::Run(r) => run = Some(*r),
            ZeldaEvent::Replay { job, data } => {
                assert_eq!(job, start.job);
                replay = Some(Replay::parse(data).expect("a readable replay"));
            }
            _ => {}
        }
    }
    (run.expect("a run result"), replay.expect("a replay"))
}

/// A recorded chain run carries its rooms (each with the policy that acted and the outcome of the visit), a
/// keyframe at the first action boundary after every `keyframe_frames` frames, and verifies: every keyframe is
/// the machine the replay reaches there.
#[test]
fn recorded_chain_runs_carry_rooms_outcomes_and_keyframes() {
    let Some(nes) = open_core() else { return };
    let data = data();
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, None).unwrap();
    let policies = all_policies(&data);
    let init = init();
    let control = init.control.clone();
    let mut env = ChainRunEnv::new(data.clone(), nes, TfzStore, route, Jobs::new([3u64]), policies.clone(), init, None);
    env.chain_mut().max_steps = 150;
    let options = RecordOptions {
        embed_start: true,
        keyframe_frames: 120,
        ..Default::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(103);
    let (run, replay) = play_chain_recorded(&mut env, &control, options, |mask, _| random_action(mask, &mut rng, None));
    assert_eq!((run.result.as_str(), replay.ending_name()), ("failure", "stuck"), "{}", run.reason);
    assert_eq!(replay.meta().unwrap()["ending"]["reason"], run.reason.as_str());
    replayed(&replay);

    let states: Vec<_> = replay.states().collect();
    let frames: Vec<u32> = states.iter().map(|s| s.frame).collect();
    let kinds: Vec<StateKind> = states.iter().map(|s| s.kind).collect();
    assert_eq!((kinds[0], *kinds.last().unwrap()), (StateKind::Start, StateKind::End));
    assert!(kinds.len() >= 4 && kinds[1..kinds.len() - 1].iter().all(|&k| k == StateKind::Keyframe), "{kinds:?}");
    let keyframes = &frames[..frames.len() - 1];
    assert!(keyframes.windows(2).all(|w| w[1] - w[0] >= 120), "{frames:?}");
    // The longest action is 32 frames (plus a room change's scroll): keyframes come as soon as they are due.
    assert!(keyframes.windows(2).all(|w| w[1] - w[0] < 120 + 400), "{frames:?}");
    // The run starts on the route's first step; a random walk leaves the route (no step) sooner or later.
    assert_eq!(states[0].context.step, Some(0));

    let events: Vec<_> = replay.events().map(|e| e.unwrap().event).collect();
    assert_eq!(events[0], Event::Control);
    let rooms: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::Room { level, room, in_cave, policy, .. } => Some((*level, *room, *in_cave, *policy)),
            _ => None,
        })
        .collect();
    let expected: Vec<_> = run
        .rooms
        .iter()
        .map(|r| {
            let location = r.location();
            let policy = policies.iter().position(|p| **p == *r.specialist).map(|p| p as u8);
            (location.level, location.value, location.in_cave, policy)
        })
        .collect();
    assert_eq!(rooms, expected);
    assert_eq!(rooms[0], (0, 0x77, false, policies.iter().position(|p| &**p == "ow-start").map(|p| p as u8)));
    let outcomes: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::Outcome(outcome) => Some(outcome.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(outcomes, run.rooms.iter().map(|r| r.outcome.as_str()).collect::<Vec<_>>());
    assert_eq!(replay.cheats().count(), 0, "no room on the way needs an item");
}

/// The cheat ledger of a recorded run: every bomb placed on demand in Dodongo's room (a `bomb_weapon` room entered
/// with none: 2.0.2.0, BOMB offered at zero while he lives and the one bomb written in when chosen) is in the replay,
/// at the frame after the action that placed it.
#[test]
fn recorded_chain_runs_carry_the_cheated_items_spent() {
    let Some(nes) = open_core() else { return };
    let data = data();
    let mut source = TfzStore.decode(&read_state("2_0es_0").unwrap()).unwrap();
    source.machine.poke(0x658, 0); // no bombs
    let start = std::env::temp_dir().join(format!("pool-cheats-{}-2_0es_0.state", std::process::id()));
    std::fs::write(&start, TfzStore.encode(&source).unwrap()).unwrap();
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some(start.to_str().unwrap())).unwrap();
    let init = init();
    let control = init.control.clone();
    let mut env = ChainRunEnv::new(data.clone(), nes, TfzStore, route, Jobs::new([0u64]), all_policies(&data), init, None);
    env.chain_mut().max_steps = 40;
    let options = RecordOptions {
        embed_start: true,
        ..Default::default()
    };
    // Bomb whenever offered, else walk in from the S door (no attack from the doorway), else wait.
    let (run, replay) = play_chain_recorded(&mut env, &control, options, |mask, _| {
        let north = zelda::Action::parse("MOVE N 8").unwrap();
        match mask.directions(ActionKind::Bomb).first() {
            Some(&direction) => zelda::Action::new(ActionKind::Bomb, direction, 0).unwrap(),
            None if mask.is_allowed(&north) => north,
            None => zelda::Action::parse("WAIT 8").unwrap(),
        }
    });
    std::fs::remove_file(&start).unwrap();
    replayed(&replay);
    let placed: u32 = run.rooms.iter().map(|r| r.cheated.bombs).sum();
    assert!(placed >= 2, "{run:?}");
    let cheats: Vec<_> = replay.cheats().map(|c| c.unwrap()).collect();
    assert!(cheats.iter().all(|c| replay::CHEAT_ITEMS[c.item as usize] == "bombs"), "{cheats:?}");
    assert_eq!(cheats.iter().map(|c| c.count).sum::<u32>(), placed);
    assert!(cheats.windows(2).all(|w| w[0].frame < w[1].frame) && cheats[0].frame > 0, "{cheats:?}");
    // Nothing is held granted at the end: an on-demand bomb is spent by the action that asked for it.
    assert_eq!(replay.end_state().context.granted, [0, 0, 0]);
}

/// Schema 12 (2.0.3.0; the owner, Nov 30: "make sure the 'knows vs doesn't know' properly reflects with the golden
/// highlight"): a recorded run's replay holds what the agent was told of the Gibdo in object slot 1, and everything
/// computed from the replay says the same as the observation's `bomb_carrier` column did at each decision. 5:0x66
/// from S on `d3first`, the drop cycle at 0 and 2 bombs in the bag, Link waiting in the doorway:
/// - the key on the slot-1 Gibdo when Link enters: the column lights slots 2 and 3; the replay's TARGETS name those
///   two monsters; the video's highlight (`video_render::highlight`, which reads nothing but the replay) rings them
///   and not the key's carrier; Metric B over the replay's frames (`env::bomb_windows::BombFrames`, its own watch fed
///   the replay's frames) has its window open;
/// - the key taken on an earlier visit (the room's item-taken flag set, the Gibdos back): all three, everywhere;
/// - 1:0x33 from S, the key on the slot-1 Stalfos: a Stalfos is no bomb carrier (drop group 1), so none is lit or
///   ringed as one and Metric B never opens.
///
/// SETUP (RAM writes): the cycle, the bag and the flag on the start state, before the run loads it.
#[test]
fn a_replays_highlight_and_metric_b_follow_what_the_agent_was_told_of_the_slot_1_gibdo() {
    use env::bomb_windows::{BombFrames, StepFacts};
    use pool::zelda::ENTITY_THREAT;
    use std::collections::BTreeSet;
    use video_render::highlight::{Style, Target, Targeting};
    use video_render::replays::{ReplayMode, ReplayRender, Skips};
    use zelda::bomb_windows::{Metric, Outcome};

    const GIBDO: u8 = 0x30;
    const STALFOS: u8 = 0x2A;
    /// `$52A` WorldKillCycle, `$658` the bag, 5:0x66's room flags (`$10`: item taken).
    const CYCLE: u16 = 0x52A;
    const BOMBS: u16 = 0x658;
    const FLAGS_5_66: u16 = 0x6FF + 0x66;
    // (the start state, its monsters' type, SETUP, the slots told carriers, the slots whose ring is looked for: 1:0x33's
    // key is the objective's treasure, ringed where it is drawn, on its carrier).
    let cases: [(&str, u8, &[(u16, u8)], &[u8], &[usize]); 3] = [
        ("d3first_5_66s_0", GIBDO, &[], &[2, 3], &[1, 2, 3]),
        ("d3first_5_66s_0", GIBDO, &[(FLAGS_5_66, 0x10)], &[1, 2, 3], &[1, 2, 3]),
        ("d3first_1_33s_0", STALFOS, &[], &[], &[2, 3]),
    ];
    let data = data();
    for (case, (state, kind, setup, lit, rings)) in cases.into_iter().enumerate() {
        let Some(nes) = open_core() else { return };
        let lit: BTreeSet<u8> = lit.iter().copied().collect();
        let mut source = TfzStore.decode(&read_state(state).unwrap()).unwrap();
        for &(addr, value) in [(CYCLE, 0), (BOMBS, 2)].iter().chain(setup) {
            let value = if addr == FLAGS_5_66 { source.machine.peek(addr) | value } else { value };
            source.machine.poke(addr, value);
        }
        // Under its own name (the name says the route step), in a folder of its own.
        let dir = std::env::temp_dir().join(format!("pool-carrier-{}-{case}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let start = dir.join(format!("{state}.state"));
        std::fs::write(&start, TfzStore.encode(&source).unwrap()).unwrap();
        let route = Route::load(&data.map, &data.states_dir, "d3first", None, Some(start.to_str().unwrap())).unwrap();
        let init = init();
        let control = init.control.clone();
        let mut env =
            ChainRunEnv::new(data.clone(), nes, TfzStore, route, Jobs::new([0u64]), all_policies(&data), init, None);
        env.chain_mut().max_steps = 40;
        for (name, config) in &data.specialists {
            let mut config = (**config).clone();
            config.obs.threat = true;
            env.chain_mut().configs.insert(name.clone(), Arc::new(config));
        }
        let mut columns: Vec<BTreeSet<u8>> = Vec::new();
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let options = RecordOptions { embed_start: true, ..Default::default() };
        let (run, replay) = play_chain(&mut env, &control, options, true, |mask, obs| {
            let threat = obs.f32(ENTITY_THREAT);
            let width = threat.len() / 12;
            columns.push((0..12u8).filter(|&i| threat[usize::from(i) * width + width - 1] > 0.0).map(|i| i + 1).collect());
            let wait = zelda::Action::parse("WAIT 4").unwrap();
            if mask.is_allowed(&wait) { wait } else { random_action(mask, &mut rng, None) }
        });
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(run.rooms.len(), 1, "{state}: Link stayed in the room ({})", run.reason);
        assert!(columns.len() >= 30 && columns.iter().all(|c| *c == lit), "{state}: the column said {columns:?}");

        // The replay's TARGETS, as the video reads them: the monsters lit are the column's, from the first record on.
        let targeting = Targeting::of(&replay).unwrap();
        let rom = rom().unwrap();
        let mut player = Player::open(rom.clone(), replay.clone(), &read_state).unwrap();
        let saved = TfzStore.decode(replay.start_state().expect("an embedded START").blob).unwrap().watch;
        let mut metric = BombFrames::starting(|a| player.nes().ram()[usize::from(a)], saved);
        metric.facts(0, StepFacts::default());
        let mut rams = Vec::new();
        let mut image = Box::new([0u8; zelda::tables::RAM_SIZE]);
        while player.step(false).unwrap() {
            image[..0x800].copy_from_slice(player.nes().ram());
            image[0x800..].copy_from_slice(player.nes().prg_ram());
            metric.push(&image);
            rams.push(*player.nes().ram());
        }
        let first = replay.targets().next().expect("a TARGETS record").unwrap().frame;
        let slots_at = |f: u32| -> BTreeSet<u8> {
            let slot = |t: &Target| if let Target::Slot(s) = t { Some(*s) } else { None };
            targeting.at(f).iter().filter_map(slot).collect()
        };
        let wrong: Vec<u32> = (first..rams.len() as u32).filter(|&f| slots_at(f) != lit).collect();
        assert!(wrong.is_empty(), "{state}: the monsters lit are not {lit:?} at frames {wrong:?}");

        // The picture: at a frame with the monsters out and apart (from each other and from Link), a ring is drawn
        // around each monster told a carrier and around no other.
        let bytes = replay.bytes().to_vec();
        let render = ReplayRender::open(rom, bytes, ReplayMode::AsPlayed, Skips::default(), 0).unwrap();
        let render = render.highlighting().unwrap();
        let at = |ram: &[u8; 0x800], slot: usize| (i32::from(ram[0x70 + slot]), i32::from(ram[0x84 + slot]));
        let apart = |ram: &[u8; 0x800]| {
            let far = |a: usize, b: usize| {
                let (p, q) = (at(ram, a), at(ram, b));
                (p.0 - q.0).abs() >= 24 || (p.1 - q.1).abs() >= 24
            };
            (1..=3).all(|s| ram[0x34F + s] == kind && ram[0x405 + s] == 0)
                && (0..=3).all(|a| (a + 1..=3).all(|b| far(a, b)))
        };
        // Render frame `t` is drawn from the RAM `t` frames left (`video_render::highlight`): `rams[t - 1]`.
        let t = (1..rams.len()).rev().find(|&t| apart(&rams[t - 1])).expect("a frame with the monsters apart");
        let marks = render.marks(t as u64).unwrap();
        let boxes: Vec<_> = marks.iter().map(|m| (m.style, m.x, m.y, m.w, m.h)).collect();
        for &slot in rings {
            let (x, y) = at(&rams[t - 1], slot);
            let ringed = marks.iter().any(|m| {
                let (cx, cy) = (m.x + m.w as i32 / 2, m.y + m.h as i32 / 2);
                m.style == Style::Around && (x..x + 16).contains(&cx) && (y..y + 18).contains(&cy)
            });
            assert_eq!(ringed, lit.contains(&(slot as u8)), "{state}: frame {t}, slot {slot} at ({x}, {y}): {boxes:?}");
        }

        // Metric B over the replay's frames: open from the first decision (the frames before it gain control of
        // Link) where a carrier was told, never where none was.
        let windows: Vec<_> = metric.finish().into_iter().filter(|w| w.metric == Metric::Carrier).collect();
        let seen: Vec<_> = windows.iter().map(|w| (w.outcome, w.open_frame <= u64::from(first) + 2)).collect();
        let want = if lit.is_empty() { vec![] } else { vec![(Outcome::OpenAtEnd, true)] };
        assert_eq!(seen, want, "{state}: {windows:?}");
    }
}

/// A replay that starts inside a room from a state saved with the watch (`TFZSTATE` 7, a curriculum track point's
/// kind): Metric B's watch starts where the env's did (the START's watch through `BombFrames::starting`, as
/// `_native.replay_bomb_windows` reads it). The
/// state: 5:0x66 from S on `d3first` (as above), played in a chain until the key on the slot-1 Gibdo was seen, then the
/// key taken (the room's item-taken flag set: SETUP, the pickup without the walk), saved. A chain from it keeps the
/// saved watch (`Session::load_watched`): the column lights slots 2 and 3 at every decision; Metric B over its replay
/// names the same carriers at every frame, where a watch started fresh takes a first look and names all three.
#[test]
fn metric_b_over_a_replay_from_inside_a_room_starts_with_the_watch_the_env_kept() {
    use env::bomb_windows::{BombFrames, StepFacts};
    use pool::zelda::ENTITY_THREAT;
    use std::collections::BTreeSet;
    use zelda::game::GameView;

    /// `$52A` WorldKillCycle, `$658` the bag, 5:0x66's room flags (`$10`: item taken).
    const CYCLE: u16 = 0x52A;
    const BOMBS: u16 = 0x658;
    const FLAGS_5_66: u16 = 0x6FF + 0x66;
    const STATE: &str = "d3first_5_66s_0";
    let data = data();
    let dir = std::env::temp_dir().join(format!("pool-carrier-mid-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let start = dir.join(format!("{STATE}.state"));
    let column = |obs: &ObsData| -> BTreeSet<u8> {
        let threat = obs.f32(ENTITY_THREAT);
        let width = threat.len() / 12;
        (0..12u8).filter(|&i| threat[usize::from(i) * width + width - 1] > 0.0).map(|i| i + 1).collect()
    };
    let chain = |nes: Counted, steps: u64| {
        let route = Route::load(&data.map, &data.states_dir, "d3first", None, Some(start.to_str().unwrap())).unwrap();
        let init = init();
        let control = init.control.clone();
        let mut env =
            ChainRunEnv::new(data.clone(), nes, TfzStore, route, Jobs::new([0u64]), all_policies(&data), init, None);
        env.chain_mut().max_steps = steps;
        for (name, config) in &data.specialists {
            let mut config = (**config).clone();
            config.obs.threat = true;
            env.chain_mut().configs.insert(name.clone(), Arc::new(config));
        }
        (env, control)
    };
    let wait = |mask: &ActionMask, rng: &mut ChaCha8Rng| {
        let wait = zelda::Action::parse("WAIT 4").unwrap();
        if mask.is_allowed(&wait) { wait } else { random_action(mask, rng, None) }
    };

    // The door state, then into the room until the watch has seen the key on the slot-1 Gibdo.
    let Some(nes) = open_core() else { return };
    let mut source = TfzStore.decode(&read_state(STATE).unwrap()).unwrap();
    for (addr, value) in [(CYCLE, 0), (BOMBS, 2)] {
        source.machine.poke(addr, value);
    }
    std::fs::write(&start, TfzStore.encode(&source).unwrap()).unwrap();
    let (mut env, control) = chain(nes, 12);
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    play_chain(&mut env, &control, RecordOptions::default(), true, |mask, _| wait(mask, &mut rng));
    let session = env.chain_mut().session();
    let mut ram = session.state().ram().to_vec();
    assert!(zelda::watch::treasure_on_monster(&ram), "the key rides the slot-1 Gibdo");
    let mut saved = session.snapshot();
    // The pickup: the key taken, its carrier remembered.
    let flags = saved.machine.inner.peek(FLAGS_5_66) | 0x10;
    saved.machine.inner.poke(FLAGS_5_66, flags);
    ram[usize::from(FLAGS_5_66)] = flags;
    let point = SessionSnapshot {
        machine: saved.machine.inner.clone(),
        was_in_cave: saved.was_in_cave,
        just_exited_cave: saved.just_exited_cave,
        total_frames: 0,
        steps: 0,
        watch: saved.watch.clone(),
    };
    assert!(!zelda::watch::treasure_on_monster(&ram) && point.watch.treasure_carrier_seen(&ram));
    std::fs::write(&start, TfzStore.encode(&point).unwrap()).unwrap();

    // A chain from the point inside the room: the env keeps the saved watch.
    let Some(nes) = open_core() else { return };
    let (mut env, control) = chain(nes, 20);
    let mut columns: Vec<BTreeSet<u8>> = Vec::new();
    let options = RecordOptions { embed_start: true, ..Default::default() };
    let (run, replay) = play_chain(&mut env, &control, options, true, |mask, obs| {
        columns.push(column(obs));
        wait(mask, &mut rng)
    });
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(run.rooms.len(), 1, "Link stayed in the room ({})", run.reason);
    let lit: BTreeSet<u8> = [2, 3].into();
    assert!(columns.len() >= 15 && columns.iter().all(|c| *c == lit), "the column said {columns:?}");

    // Metric B's watch over the replay, from the START's watch (and, for the difference, from none).
    let rom = rom().unwrap();
    let saved = TfzStore.decode(replay.start_state().expect("an embedded START").blob).unwrap().watch;
    assert_eq!(saved, point.watch, "the embedded START carries the point's watch");
    let mut player = Player::open(rom, replay, &read_state).unwrap();
    let mut metric = BombFrames::starting(|a| player.nes().ram()[usize::from(a)], saved);
    let mut fresh = BombFrames::new();
    metric.facts(0, StepFacts::default());
    let map = Arc::new(zelda::GameMap::builtin());
    let carriers = |image: &[u8; zelda::tables::RAM_SIZE], watch: &zelda::watch::Watch| -> BTreeSet<u8> {
        let view = GameView::watched(image, 0, false, map.clone(), watch.clone());
        zelda::bomb_windows::bomb_carriers(&view, view.bombs(), false, false).iter().map(|e| e.index).collect()
    };
    let mut image = Box::new([0u8; zelda::tables::RAM_SIZE]);
    let mut played = 0;
    while player.step(false).unwrap() {
        image[..0x800].copy_from_slice(player.nes().ram());
        image[0x800..].copy_from_slice(player.nes().prg_ram());
        metric.push(&image);
        fresh.push(&image);
        if image[0x12] == 5 {
            played += 1;
            assert_eq!(carriers(&image, metric.watch()), lit, "frame {played}: Metric B's carriers");
            assert_eq!(carriers(&image, fresh.watch()), [1, 2, 3].into(), "frame {played}: a first look");
        }
    }
    assert!(played >= 60, "{played} frames in play");
}

/// Recording a chain run's rewards scores every step with the acting specialist's training rewards and leaves
/// the run as it was: the same observations, inputs, edits and result as the run recorded without them.
#[test]
fn recording_rewards_leaves_the_chain_run_as_it_was() {
    let (Some(a), Some(b)) = (open_core(), open_core()) else { return };
    let data = data();
    let play = |nes: Counted, rewards: bool| {
        let route = Route::load(&data.map, &data.states_dir, "d2first", None, None).unwrap();
        let init = init();
        let control = init.control.clone();
        let mut env =
            ChainRunEnv::new(data.clone(), nes, TfzStore, route, Jobs::new([3u64]), all_policies(&data), init, None);
        env.chain_mut().max_steps = 150;
        let options = RecordOptions {
            embed_start: true,
            rewards,
            ..Default::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(103);
        let mut seen = Vec::new();
        let (run, replay) = play_chain_recorded(&mut env, &control, options, |mask, obs| {
            seen.push(obs.clone());
            random_action(mask, &mut rng, None)
        });
        (run, replay, seen)
    };
    let (plain_run, plain, plain_obs) = play(a, false);
    let (scored_run, scored, scored_obs) = play(b, true);
    assert_eq!(scored_run, plain_run);
    assert!(scored_obs == plain_obs, "the observations of every decision");
    assert_eq!(scored.inputs(), plain.inputs());
    let edits = |r: &Replay| r.edits().map(|e| e.unwrap()).collect::<Vec<_>>();
    assert_eq!(edits(&scored), edits(&plain));
    replayed(&scored);

    assert!(!plain.has(replay::section::REWARDS) && plain.rewards().count() == 0);
    let meta = scored.meta().unwrap();
    let terms: Vec<&str> = meta["reward_terms"].as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
    assert!(!terms.is_empty() && terms.iter().all(|t| env::rewards::REWARD_TERMS.contains(t)), "{terms:?}");
    let rewards: Vec<_> = scored.rewards().map(|r| r.unwrap()).collect();
    assert!(rewards.len() >= scored_run.steps as usize / 4, "{} terms in {} steps", rewards.len(), scored_run.steps);
    assert!(rewards.iter().all(|r| r.frame > 0 && r.value.is_finite() && (r.term as usize) < terms.len()));
    // The run is cut into training episodes: leaving a specialist's rooms ends one (with its terminal reward).
    let episodes: Vec<_> = scored
        .events()
        .filter_map(|e| match e.unwrap().event {
            Event::Episode { ending, class, .. } => Some((ending, class)),
            _ => None,
        })
        .collect();
    assert!(!episodes.is_empty() && episodes.iter().all(|(_, class)| (*class as usize) < 4), "{episodes:?}");
    assert!(plain.events().all(|e| !matches!(e.unwrap().event, Event::Episode { .. })));
}

/// A power-on run's replay is its inputs alone: the boot, the idle and the game, no memory edit before the
/// models take over.  The saved idle states only spare the emulator the idle frames: the replay is the same,
/// byte for byte, as the one of a run that idled them all.
#[test]
fn a_power_on_run_replays_from_its_inputs_alone() {
    let (Some(fast), Some(slow)) = (open_core(), open_core()) else { return };
    let data = data();
    const DELAY: u32 = 4321;
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, None).unwrap();
    let route = route.with_power_on("LINK", Some(DELAY)).unwrap();
    fn play<St: StateStore<MachineState> + Send + 'static>(
        nes: Counted,
        store: St,
        data: &Arc<GameData>,
        route: Route,
    ) -> (RunResult, Replay, u64) {
        let init = init();
        let control = init.control.clone();
        let mut env = ChainRunEnv::new(data.clone(), nes, store, route, Jobs::new([7u64]), all_policies(data), init, None);
        env.chain_mut().max_steps = 30;
        let options = RecordOptions {
            embed_start: true,
            ..Default::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(107);
        let (run, replay) = play_chain_recorded(&mut env, &control, options, |mask, _| random_action(mask, &mut rng, None));
        (run, replay, env.chain().session().nes().inner().1)
    }
    let (run, replay, emulated) = play(fast, TfzStore, &data, route.clone());
    let (slow_run, slow_replay, slow_emulated) = play(slow, NoIdleStore, &data, route);
    assert_eq!(slow_run, run);
    assert!(slow_replay.bytes() == replay.bytes(), "the same replay with and without the idle states");
    // The run from idle_04000 skipped the 151 frames to the file-select screen and 4000 idle frames.
    assert_eq!(slow_emulated - emulated, if idle_states_are_here() { 151 + 4000 } else { 0 });
    assert_eq!(slow_emulated, u64::from(replay.frames()));

    assert_eq!(replay.source().unwrap(), Source::PowerOn { name: "LINK".into(), delay: DELAY });
    assert!(replay.start_state().is_none() && replay.states().count() == 1);
    let inputs = replay.inputs();
    let idle_end = 151 + DELAY as usize;
    assert!(inputs[..120].iter().all(|&b| b == 0) && inputs[120] == 0x08, "the title screen, then START");
    assert!(inputs[121..idle_end].iter().all(|&b| b == 0), "the file-select screen and the idle");
    assert_eq!(inputs[idle_end], 0x08, "START opens REGISTER YOUR NAME");
    let events: Vec<_> = replay.events().map(|e| e.unwrap()).collect();
    assert_eq!(events[0].event, Event::Control);
    assert!(events[0].frame as usize > idle_end);
    assert!(matches!(events[1].event, Event::Room { level: 0, room: 0x77, in_cave: false, step: Some(0), .. }));
    assert_eq!(events[1].frame, events[0].frame);
    assert!(replay.edits().all(|e| e.unwrap().frame >= events[0].frame), "no edit before the models take over");
    replayed(&replay);
}

/// FableFrameRule (Nov 28) and FrameCap (Nov 28, the owner: no cap on the wait): a run's delay from its seed
/// (`delay: None`) through the env and the saved idle states: seeds 500 and 501 wait 2000 and 2004 frames (from
/// `idle_02000`), 8191, 8192 and 8193 wait 32764, 32768 and 32772 (from `idle_32000`), 32766 waits 131,064 (from
/// `idle_130000`), and 32767 waits 0 again (the seeds' cycle, `power_on::FRAME_RULES`); each replay records that
/// delay and verifies.  The seeds around the old cap of 32766 and the last one start other games (another RNG
/// at the first controllable frame), and seed 32767 starts seed 0's game again, machine for machine.
#[test]
fn a_power_on_run_without_a_delay_waits_its_seeds_frame_rule() {
    let data = data();
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, None).unwrap();
    let route = route.with_power_on("LINK", None).unwrap();
    let mut controls = Vec::new();
    for (seed, delay, from_idle) in [
        (500u64, 2000u32, 2000u64),
        (501, 2004, 2000),
        (8191, 32764, 32000),
        (8192, 32768, 32000),
        (8193, 32772, 32000),
        (32766, 131_064, 130_000),
        (32767, 0, 0),
        (0, 0, 0),
    ] {
        let Some(nes) = open_core() else { return };
        let init = init();
        let control = init.control.clone();
        let jobs = Jobs::new([seed]);
        let mut env = ChainRunEnv::new(data.clone(), nes, TfzStore, route.clone(), jobs, all_policies(&data), init, None);
        env.chain_mut().max_steps = 5;
        let options = RecordOptions {
            embed_start: true,
            ..Default::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let (_, replay) = play_chain_recorded(&mut env, &control, options, |mask, _| random_action(mask, &mut rng, None));
        assert_eq!(replay.source().unwrap(), Source::PowerOn { name: "LINK".into(), delay }, "seed {seed}");
        let skipped = u64::from(replay.frames()) - env.chain().session().nes().inner().1;
        assert_eq!(skipped, if from_idle > 0 && idle_states_are_here() { 151 + from_idle } else { 0 }, "seed {seed}: from idle_{from_idle:05}");
        replayed(&replay);
        // The machine on the first controllable frame, played back from the replay's inputs.
        let control = replay.events().map(|e| e.unwrap()).find(|e| e.event == Event::Control).unwrap().frame;
        let mut player = Player::open(rom().unwrap(), replay.clone(), &read_state).unwrap();
        player.seek(control).unwrap();
        controls.push((seed, *player.nes().ram(), *player.nes().prg_ram()));
    }
    let rng_of = |seed: u64| controls.iter().find(|c| c.0 == seed).unwrap().1[0x18..=0x24].to_vec();
    for (i, a) in [8191, 8192, 8193, 32766, 0].into_iter().enumerate() {
        for b in [8191, 8192, 8193, 32766, 0].into_iter().skip(i + 1) {
            assert_ne!(rng_of(a), rng_of(b), "seeds {a} and {b}: other games");
        }
    }
    let (again, first) = (&controls[controls.len() - 2], &controls[controls.len() - 1]);
    assert!(again.1 == first.1 && again.2 == first.2, "seed 32767 is seed 0's game");
}

/// A run that reaches its stop step is a win, and its end state is a checkpoint: a run started from it embeds
/// it as its start, and the two replays stitch into one that verifies.
#[test]
fn a_run_continued_from_a_checkpoint_stitches_onto_the_run_that_made_it() {
    let (Some(a), Some(b)) = (open_core(), open_core()) else { return };
    let data = data();
    let options = || RecordOptions {
        embed_start: true,
        ..Default::default()
    };
    // 0x3c (step 24), straight south, is 0x4c (step 25).
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some("0_3cc_0")).unwrap();
    let init_a = init();
    let control = init_a.control.clone();
    let route = route.with_stop_step(&data.map, 25).unwrap();
    let mut env = ChainRunEnv::new(data.clone(), a, TfzStore, route, Jobs::new([1u64]), all_policies(&data), init_a, None);
    let (run, first) = play_chain_recorded(&mut env, &control, options(), |_, _| zelda::Action::parse("MOVE S 16").unwrap());
    assert_eq!((run.result.as_str(), first.ending_name()), ("success", "win"));
    let first_phase = rng_start(&first);
    assert_eq!(first.meta().unwrap()["ending"]["reason"], "reached route step 25 (level 0, room 0x4c)");
    let end = first.end_state();
    assert_eq!(end.context.step, Some(25));

    let counts =
        |[bombs, keys, rupees]: [u8; 3]| zelda::cheats::ItemCounts { bombs, keys, rupees, ..Default::default() };
    let granted =
        zelda::cheats::Grants { room: counts(end.context.granted), route: counts(end.context.route_granted) };
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, None).unwrap();
    let route = route.with_checkpoint(&data.map, Arc::from(end.blob), 25, granted).unwrap();
    let init_b = init();
    let control = init_b.control.clone();
    let mut env = ChainRunEnv::new(data.clone(), b, TfzStore, route, Jobs::new([2u64]), all_policies(&data), init_b, None);
    env.chain_mut().max_steps = 20;
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let (_, second) = play_chain_recorded(&mut env, &control, options(), |mask, _| random_action(mask, &mut rng, None));
    assert_eq!(second.source().unwrap(), Source::Embedded);
    assert!(second.start_state().unwrap().blob == end.blob, "the checkpoint is the second run's start state");
    assert_eq!(second.meta().unwrap()["source"], serde_json::json!({"kind": "checkpoint"}));
    let events: Vec<_> = second.events().map(|e| e.unwrap()).collect();
    assert_eq!((events[0].frame, &events[0].event), (0, &Event::Control));
    assert!(matches!(events[1].event, Event::Room { level: 0, room: 0x4c, step: Some(25), .. }));
    assert!(second.edits().count() == 0 || second.edits().all(|e| e.unwrap().frame > 0), "nothing is redrawn");

    let joined = Replay::parse(replay::stitch(&first, &second, &|_, _| false).unwrap()).unwrap();
    replayed(&joined);
    assert_eq!(joined.frames(), first.frames() + second.frames());
    let kinds: Vec<_> = joined.states().map(|s| (s.kind, s.frame)).collect();
    assert_eq!(
        kinds,
        [(StateKind::Start, 0), (StateKind::Checkpoint, first.frames()), (StateKind::End, joined.frames())]
    );
    let segments = joined.meta().unwrap()["segments"].as_array().unwrap().clone();
    assert_eq!(segments.len(), 2);
    assert_eq!((segments[0]["rng_phase"].as_u64(), segments[1].get("rng_phase")), (Some(first_phase.into()), None));
    let boundary = joined.events().map(|e| e.unwrap()).find(|e| e.event == Event::Segment).unwrap();
    assert_eq!(boundary.frame, first.frames());

    // With the RNG redrawn, a checkpoint start writes a natural state before its first frame: the replay keeps
    // the phase and the bytes, verifies, and another seed is another phase.
    let checkpoint = |seed: u64| {
        let route = Route::load(&data.map, &data.states_dir, "d2first", None, None).unwrap();
        let route = route.with_checkpoint(&data.map, Arc::from(end.blob), 25, granted).unwrap().redrawing_rng(true);
        let init = init();
        let control = init.control.clone();
        let mut env =
            ChainRunEnv::new(data.clone(), open_core().unwrap(), TfzStore, route, Jobs::new([seed]), all_policies(&data), init, None);
        env.chain_mut().max_steps = 20;
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let (_, replay) = play_chain_recorded(&mut env, &control, options(), |mask, _| random_action(mask, &mut rng, None));
        replayed(&replay);
        let first_edits = replay.edits().map(|e| e.unwrap()).take_while(|e| e.frame == 0).count();
        assert!(first_edits >= zelda::rng::LEN);
        rng_start(&replay)
    };
    let (two, again, three) = (checkpoint(2), checkpoint(2), checkpoint(3));
    assert_eq!(two, again);
    assert_ne!(two, three);
}

/// The tables a replay's streams index are the game's: the action space of the decision stream and the cheat
/// items.
#[test]
fn the_replay_tables_are_the_games() {
    use replay::actions;
    assert_eq!(actions::KINDS.to_vec(), ActionKind::ALL.map(|k| k.name()).to_vec());
    assert_eq!(actions::DIRECTIONS.to_vec(), zelda::actions::DIRECTIONS.map(|d| d.name()).to_vec());
    assert_eq!(actions::DURATIONS, zelda::actions::DURATIONS);
    assert_eq!(actions::WAIT_DURATIONS, zelda::actions::WAIT_DURATIONS);
    assert_eq!(actions::DIRECTIONAL.to_vec(), ActionKind::ALL.map(zelda::actions::is_directional).to_vec());
    assert_eq!(actions::TIMED.to_vec(), ActionKind::ALL.map(zelda::actions::is_timed).to_vec());
    let forms = |most: usize| {
        let named = |k| if zelda::actions::has_forms(k) { zelda::actions::FORM_NAMES[..most].to_vec() } else { vec![] };
        ActionKind::ALL.map(named).to_vec()
    };
    assert_eq!(actions::FORMS.map(<[&str]>::to_vec).to_vec(), forms(zelda::actions::SWORD_FORMS));
    assert_eq!(actions::WAND_FORMS.map(<[&str]>::to_vec).to_vec(), forms(zelda::actions::FORMS.len()));
    assert_eq!(actions::DISTRIBUTION, MASK_SIZE);
    assert_eq!(replay::CHEAT_ITEMS.to_vec(), zelda::cheats::CheatItem::ALL.map(|i| i.name()).to_vec());
    assert_eq!(
        replay::CHEAT_ITEMS[..replay::EVERY_ROUTE_CHEAT_ITEMS].to_vec(),
        zelda::cheats::CheatItem::EVERY_ROUTE.map(|i| i.name()).to_vec()
    );
    assert_eq!(replay::OUTCOME_CLASSES.to_vec(), env::rewards::OUTCOMES.to_vec());
}

fn wait_action(obs: &ObsData) -> [i64; 3] {
    indices_in(zelda::Action::parse("WAIT 8").unwrap(), obs)
}

/// The head indices of `action` chosen on `obs`: a plain WAIT (text `WAIT 8`, Link's facing) is the WAIT toward the
/// facing the observation shows (`link`'s `facing_N`..`facing_E`, columns 5-8), as the session resolves it.
fn indices_in(action: zelda::Action, obs: &ObsData) -> [i64; 3] {
    use zelda::Direction;
    let action = if action.kind == ActionKind::Wait && action.direction == Direction::None {
        let link = obs.f32(LINK);
        let way = (5..9).position(|i| link[i] > 0.5).unwrap_or(0);
        zelda::Action { direction: [Direction::N, Direction::S, Direction::W, Direction::E][way], ..action }
    } else {
        action
    };
    action.to_indices().map(|i| i as i64)
}

fn eval_jobs() -> Vec<EvalJob> {
    [5u64, 6, 7]
        .map(|seed| EvalJob {
            start_state: START.into(),
            seed,
            clips: None,
        })
        .to_vec()
}

fn eval_env(
    nes: Counted,
    data: &Arc<GameData>,
    jobs: Jobs<EvalJob>,
    init: EnvInit,
) -> EvalEnv<Counted, TfzStore> {
    let opts = EnvOptions {
        explicit_starts: true,
        ..Default::default()
    };
    EvalEnv::new(
        config(data, 4),
        data.clone(),
        nes,
        TfzStore,
        opts,
        jobs,
        init,
        None,
    )
    .unwrap()
}

#[test]
fn eval_jobs_are_shared_and_each_result_is_independent_of_the_env() {
    let (Some(a), Some(b), Some(c)) = (open_core(), open_core(), open_core()) else {
        return;
    };
    let data = data();
    // Directly: one env plays every job in order.
    let mut direct = eval_env(a, &data, Jobs::new(eval_jobs()), init());
    let mut obs = ObsData::new(Arc::new(obs_layout(false)));
    let mut events = Vec::new();
    let mut expected = Vec::new();
    while direct.reset(obs.row(), &mut events).unwrap().is_some() {
        while !direct
            .step(wait_action(&obs), obs.row(), &mut events)
            .map(|o| o.terminated || o.truncated)
            .unwrap()
        {}
        for e in events.drain(..) {
            match e {
                ZeldaEvent::Eval(r) => expected.push(*r),
                ZeldaEvent::Room(_) => panic!("room events are off by default"),
                _ => {}
            }
        }
    }
    assert_eq!(expected.len(), 3);
    // F095: the record keeps the hearts at reset; no container is taken by waiting, so it equals the end's.
    for r in &expected {
        assert!(r.start_max_health >= 3, "{r:?}");
        assert_eq!(r.start_max_health, r.max_health);
        assert_eq!(r.to_json()["start_max_health"], r.start_max_health);
    }

    // In a pool: two envs take jobs from one list; only env 0 reports rooms.
    let jobs = Jobs::new(eval_jobs());
    let mut cores = vec![b, c];
    let pool = Pool::new(PoolOptions::new(2, 2, 0), |init| {
        let index = init.index;
        let mut env = eval_env(cores.remove(0), &data, jobs.clone(), init);
        env.set_room_events(index == 0);
        Ok::<_, EnvError>(pool::zelda::TaskEnv::Eval(env))
    })
    .unwrap();
    pool.play(picks(|_, _| zelda::Action::parse("WAIT 8").unwrap()), Record::Off).unwrap();
    assert!(pool.wait_idle(None).unwrap());
    assert_eq!(pool.active(), 0, "both envs finish once the list is empty");
    assert_eq!(jobs.remaining(), 0);
    let (mut records, mut rooms) = (Vec::new(), Vec::new());
    for (env, e) in pool.poll_events() {
        match e {
            ZeldaEvent::Eval(r) => records.push(*r),
            ZeldaEvent::Room(r) => rooms.push((env, r)),
            _ => {}
        }
    }
    records.sort_by_key(|r| r.seed);
    // The pool's actor reports every decision (the direct episodes have no actor): one per step of each visit.
    for visit in records.iter_mut().flat_map(|r| r.visits.iter_mut()) {
        assert_eq!(visit.decisions.decisions, visit.steps, "{visit:?}");
        visit.decisions = Default::default();
    }
    assert_eq!(
        records, expected,
        "every job played once, with the same result as directly"
    );
    assert!(
        !rooms.is_empty() && rooms.iter().all(|(env, _)| *env == 0),
        "{rooms:?}"
    );
    let (_, first) = &rooms[0];
    assert_eq!(
        (first.level, first.room, &*first.specialist),
        (1, 0x73, SPECIALIST)
    );
}

#[test]
fn a_chain_specialist_outside_the_pool_policies_ends_the_run_as_error() {
    let Some(nes) = open_core() else { return };
    let data = data();
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, None).unwrap();
    let only: Vec<Arc<str>> = vec![Arc::from("boss-aquamentus")];
    let mut env = ChainRunEnv::new(
        data.clone(),
        nes,
        TfzStore,
        route,
        Jobs::new([0u64, 1]),
        only,
        init(),
        None,
    );
    let first = data
        .specialist_for(zelda::MapLocation::new(0, 0x77, false))
        .unwrap()
        .to_owned();
    let mut obs = ObsData::new(Arc::new(obs_layout(false)));
    let mut events = Vec::new();
    // Every seed's run fails at once, so one reset drains the list: a run event per seed, then finished.
    assert_eq!(env.reset(obs.row(), &mut events).unwrap(), None);
    let reason = format!("specialist {first} has no policy in this pool");
    let runs: Vec<(String, String)> = events
        .iter()
        .map(|e| match e {
            ZeldaEvent::Run(r) => (r.result.clone(), r.reason.clone()),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(runs, vec![("error".to_owned(), reason); 2]);
    events.clear();
    assert_eq!(env.reset(obs.row(), &mut events).unwrap(), None);
    assert!(events.is_empty(), "no seeds left: no run");
}

/// One search's worth of simulation in `env` (search's `SearchEnv` calls): `futures` futures of up to `depth` random
/// steps each, attacks preferred, from the saved state with the RNG bytes redrawn.
fn simulate_futures<E>(env: &mut E, obs: &ObsData, rng: &mut ChaCha8Rng, futures: u64, depth: usize)
where
    E: SearchEnv<Action = ZeldaAction, Error = EnvError>,
{
    let mut sim = ObsData::new(Arc::new(obs_layout(false)));
    let snapshot = env.begin_search().unwrap();
    for f in 0..futures {
        env.load(&snapshot);
        env.perturb(f);
        let mut mask: [bool; MASK_SIZE] = obs.bool(ACTION_MASK).try_into().unwrap();
        for _ in 0..depth {
            let action = random_action(&prefer_attacks(ActionMask::from_flat(&mask)), rng, None);
            let o = env.simulate(action.to_indices().map(|i| i as i64), sim.row()).unwrap();
            if o.terminated || o.truncated {
                break;
            }
            mask = sim.bool(ACTION_MASK).try_into().unwrap();
        }
    }
    env.end_search(&snapshot);
}

#[test]
fn a_search_leaves_the_env_exactly_where_it_was() {
    let (Some(nes_a), Some(nes_b)) = (open_core(), open_core()) else { return };
    let data = data();
    let opts = || EnvOptions {
        start_state: Some("1_44w_0".into()),
        ..Default::default()
    };
    let config = goriya_full_health(&data);
    let (init_a, init_b) = (init(), init());
    let (control_a, control_b) = (init_a.control.clone(), init_b.control.clone());
    for control in [&control_a, &control_b] {
        control.set_recording(recording(true));
        control.set_render(true);
    }
    let mut a = TrainEnv::new(config.clone(), data.clone(), nes_a, TfzStore, opts(), init_a, Some(rgb)).unwrap();
    let mut b = TrainEnv::new(config, data.clone(), nes_b, TfzStore, opts(), init_b, Some(rgb)).unwrap();
    let (mut obs_a, mut obs_b) = (ObsData::new(Arc::new(obs_layout(false))), ObsData::new(Arc::new(obs_layout(false))));
    let (mut events_a, mut events_b) = (Vec::new(), Vec::new());
    a.reset(obs_a.row(), &mut events_a).unwrap();
    b.reset(obs_b.row(), &mut events_b).unwrap();
    let (mut sim_rng, mut rng) = (ChaCha8Rng::seed_from_u64(5), ChaCha8Rng::seed_from_u64(6));
    let (mut predicted, mut episodes) = (0, 0);
    for step in 0..60 {
        predicted += !a.env().session().ledger().predictions().is_empty() as usize;
        let published = control_a.frame_counter();
        simulate_futures(&mut a, &obs_a, &mut sim_rng, 3, 4);
        assert_eq!(control_a.frame_counter(), published, "simulated frames are never published");
        let flat: [bool; MASK_SIZE] = obs_b.bool(ACTION_MASK).try_into().unwrap();
        let action = random_action(&prefer_attacks(ActionMask::from_flat(&flat)), &mut rng, None);
        let action = action.to_indices().map(|i| i as i64);
        let oa = a.step(action, obs_a.row(), &mut events_a).unwrap();
        let ob = b.step(action, obs_b.row(), &mut events_b).unwrap();
        assert_eq!(oa, ob, "step {step}");
        assert!(control_a.frame_counter() > published, "real frames are published");
        assert!(obs_a == obs_b, "step {step} observation");
        let (sa, sb) = (a.env().session(), b.env().session());
        assert_eq!(format!("{:?}", sa.ledger()), format!("{:?}", sb.ledger()), "step {step} ledger");
        assert_eq!((sa.frame(), sa.total_frames, sa.steps), (sb.frame(), sb.total_frames, sb.steps));
        assert!(sa.nes().ram() == sb.nes().ram(), "step {step} RAM");
        assert_eq!(format!("{events_a:?}"), format!("{events_b:?}"), "step {step} events");
        if oa.terminated || oa.truncated {
            episodes += 1;
            a.reset(obs_a.row(), &mut events_a).unwrap();
            b.reset(obs_b.row(), &mut events_b).unwrap();
            assert!(obs_a == obs_b);
        }
        events_a.clear();
        events_b.clear();
    }
    assert!(predicted > 0, "searches started with look-ahead credit pending");
    assert!(episodes > 0, "an episode ended (its replay and terminal info matched)");
}

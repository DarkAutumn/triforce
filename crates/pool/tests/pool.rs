//! The pool on a fake env whose rows depend only on its seeded generator and its actions, acting with a test
//! actor whose actions depend only on the observation.

use policy::act::{Foresight, HitAid};
use pool::rollout::{
    Actor, Decision, EnvRollout, Exit, Foreseen, HitRollout, Play, Record, Situation, SpoilAid, SpoilVerdict, Trial,
};
use pool::{
    Dtype, EnvControl, EnvInit, KeySpec, ObsData, ObsLayout, ObsRow, Outcome, Pool, PoolEnv, PoolError,
    PoolOptions, Start,
};
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use std::time::{Duration, Instant};

const ID: usize = 0;
const NOISE: usize = 1;
const MASK: usize = 2;

#[derive(Clone)]
struct Config {
    /// Fixed episode length (else drawn from the generator, 2..6).
    episode_len: Option<u32>,
    /// None: unlimited.
    max_episodes: Option<u32>,
    frames_per_step: u32,
    frame_delay: Duration,
    /// Sleep a few hundred microseconds of wall-clock-dependent jitter per step.
    jitter: bool,
    panic_at: Option<(usize, u64)>,
    error_at: Option<(usize, u64)>,
    /// Hold the env's frame at the end of every episode (the watch player's result pause).
    hold_after_episode: bool,
    /// The spoil aid's vetoes at every decision (empty: nothing to judge).
    spoil_vetoed: Vec<i64>,
    /// Actions whose trial touches a Bubble (and costs no health).
    touching: Vec<i64>,
    /// Actions whose trial touches one in one future of four, the last (none of the first three).
    once: Vec<i64>,
    /// Actions whose trial leaves the room, and the room each leaves to.
    leaving: Vec<(i64, u32)>,
    /// The rooms no exit of the objective leads to.
    wrong: Vec<u32>,
    /// The stall count grows at every decision (else every decision is progress).
    stalls: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            episode_len: None,
            max_episodes: None,
            frames_per_step: 1,
            frame_delay: Duration::ZERO,
            jitter: false,
            panic_at: None,
            error_at: None,
            hold_after_episode: false,
            spoil_vetoed: Vec::new(),
            touching: Vec::new(),
            once: Vec::new(),
            leaving: Vec::new(),
            wrong: Vec::new(),
            stalls: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Event {
    Ended {
        episode: u32,
        t: u32,
    },
    /// Frame `frame` of step `step` was rendered.
    Rendered {
        step: u64,
        frame: u32,
    },
}

struct Fake {
    index: usize,
    rng: ChaCha8Rng,
    control: EnvControl,
    cfg: Config,
    episode: u32,
    t: u32,
    len: u32,
    acc: i64,
    steps: u64,
    frames: u64,
    /// The futures the current trials' action was tried in, one after the other.
    tried: (i64, u32),
}

fn layout() -> ObsLayout {
    ObsLayout::new(vec![
        KeySpec::new("id", &[5], Dtype::I64),
        KeySpec::new("noise", &[2, 3], Dtype::F32),
        KeySpec::new("mask", &[4], Dtype::Bool),
    ])
}

impl Fake {
    fn new(init: EnvInit, cfg: Config) -> Fake {
        Fake {
            index: init.index,
            rng: init.rng,
            control: init.control,
            cfg,
            episode: 0,
            t: 0,
            len: 0,
            acc: 0,
            steps: 0,
            frames: 0,
            tried: (-1, 0),
        }
    }

    fn write(&mut self, mut obs: ObsRow<'_>) {
        let id = [
            self.index as i64,
            self.episode as i64,
            self.t as i64,
            self.acc,
            self.rng.random_range(0..1000),
        ];
        obs.i64(ID).copy_from_slice(&id);
        for v in obs.f32(NOISE) {
            *v = self.rng.random();
        }
        for m in obs.bool(MASK) {
            *m = self.rng.random();
        }
    }
}

impl PoolEnv for Fake {
    type Action = i64;
    type Event = Event;
    type Error = String;

    fn layout(&self) -> ObsLayout {
        layout()
    }

    /// Every action (0..5, its own bit) is a candidate while `spoil_vetoed` names any; those it names are vetoed.
    fn spoil_candidates(&mut self, out: &mut Vec<(i64, u8)>) -> Result<bool, String> {
        if self.cfg.spoil_vetoed.is_empty() {
            return Ok(false);
        }
        out.extend((0..5).map(|a| (a, a as u8)));
        Ok(true)
    }

    fn spoil_judge(&mut self, action: &i64) -> Result<Option<(bool, u32)>, String> {
        Ok(Some((self.cfg.spoil_vetoed.contains(action), 7)))
    }

    fn room(&self) -> Option<u32> {
        Some(1)
    }

    fn trial(&mut self, action: &i64, _: Option<u64>, _: Option<u32>) -> Result<Option<Trial>, String> {
        let left = self.cfg.leaving.iter().find(|&&(a, _)| a == *action).map(|&(_, room)| Exit { room, wrong: self.cfg.wrong.contains(&room) });
        self.tried = (*action, if self.tried.0 == *action { self.tried.1 + 1 } else { 0 });
        let fourth = self.cfg.once.contains(action) && self.tried.1 % 4 == 3;
        Ok(Some(Trial { lost: false, blocked: fourth || self.cfg.touching.contains(action), left, frames: 3 }))
    }

    fn situation(&self) -> Situation {
        Situation { stall: if self.cfg.stalls { self.t } else { 0 }, health: None }
    }

    fn reset(&mut self, obs: ObsRow<'_>, _: &mut Vec<Event>) -> Result<Option<Start>, String> {
        if self.cfg.max_episodes.is_some_and(|m| self.episode >= m) {
            return Ok(None);
        }
        self.episode += 1;
        self.t = 0;
        self.acc = 0;
        self.len = match self.cfg.episode_len {
            Some(n) => n,
            None => self.rng.random_range(2..6),
        };
        self.write(obs);
        Ok(Some(Start {
            policy: (self.index % 2) as i64,
            job: self.index as i64 * 1000 + i64::from(self.episode),
            step: 0,
        }))
    }

    fn step(&mut self, action: i64, obs: ObsRow<'_>, events: &mut Vec<Event>) -> Result<Outcome, String> {
        self.steps += 1;
        if self.cfg.panic_at == Some((self.index, self.steps)) {
            panic!("boom in env {}", self.index);
        }
        if self.cfg.error_at == Some((self.index, self.steps)) {
            return Err(format!("bad step {}", self.steps));
        }
        if self.cfg.jitter {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos();
            std::thread::sleep(Duration::from_micros((nanos % 400) as u64));
        }
        for frame in 0..self.cfg.frames_per_step {
            let render = self.control.render();
            if !self.cfg.frame_delay.is_zero() {
                std::thread::sleep(self.cfg.frame_delay);
            }
            self.frames += 1;
            if render {
                events.push(Event::Rendered {
                    step: self.steps,
                    frame,
                });
            }
            let value = self.frames as u8;
            self.control.end_frame(render, |buf| {
                buf.fill(value);
                true
            });
        }
        self.acc = self.acc.wrapping_mul(31).wrapping_add(action);
        self.t += 1;
        let done = self.t >= self.len;
        let terminated = done && self.rng.random::<bool>();
        let truncated = done && !terminated;
        let outcome = Outcome {
            reward: self.rng.random::<f32>() + action as f32,
            frames: self.cfg.frames_per_step as i64,
            menu_frames: 0,
            interrupt: action.rem_euclid(3),
            terminated,
            truncated,
            bootstrap: truncated && self.acc % 2 == 0,
            policy: (self.index % 2) as i64,
            ..Outcome::default()
        };
        if done {
            events.push(Event::Ended {
                episode: self.episode,
                t: self.t,
            });
            if self.cfg.hold_after_episode {
                self.control.set_hold(true);
            }
        }
        self.write(obs);
        Ok(outcome)
    }
}

/// Actions from the observation only; the decision reports (job, step, policy) so tests can read them back, and
/// the value of an observation is its `acc`.
struct TestActor;

impl Actor<i64> for TestActor {
    type Scratch = ();

    fn scratch(&self) {}

    fn act(
        &self,
        obs: &ObsData,
        policy: i64,
        job: i64,
        step: i64,
        _: Situation,
        _: &mut (),
    ) -> Result<(i64, Decision), String> {
        let id = obs.i64(ID);
        let action = (id[3].rem_euclid(7) + id[4] + id[0]) % 5;
        let decision = Decision {
            log_prob: job as f32,
            entropy: step as f32,
            value: policy as f32,
            ..Decision::default()
        };
        Ok((action, decision))
    }

    fn value(&self, obs: &ObsData, _: i64, _: &mut ()) -> Result<f32, String> {
        Ok(obs.i64(ID)[3] as f32)
    }
}

fn pool(num_envs: usize, threads: usize, seed: u64, cfg: Config) -> Pool<Fake> {
    pool_with(PoolOptions::new(num_envs, threads, seed), cfg)
}

fn pool_with(opts: PoolOptions, cfg: Config) -> Pool<Fake> {
    Pool::new(opts, |init| Ok(Fake::new(init, cfg.clone()))).unwrap()
}

fn actor() -> Arc<TestActor> {
    Arc::new(TestActor)
}

/// Row `t`'s id key.
fn id(r: &EnvRollout<i64>, t: usize) -> &[i64] {
    &r.obs.columns[ID].i64()[t * 5..(t + 1) * 5]
}

type Trace = (Vec<Vec<(usize, EnvRollout<i64>)>>, Vec<Vec<Event>>);

fn rollouts(threads: usize, seed: u64, count: usize, steps: usize) -> Trace {
    let n = 8;
    let cfg = Config {
        jitter: true,
        ..Config::default()
    };
    let pool = pool(n, threads, seed, cfg);
    assert_eq!(pool.threads(), threads.min(n));
    let mut trace = Vec::new();
    let mut events = vec![Vec::new(); n];
    for _ in 0..count {
        let got = pool.rollout(steps, actor()).unwrap();
        assert_eq!(got.iter().map(|(env, _)| *env).collect::<Vec<_>>(), (0..n).collect::<Vec<_>>());
        trace.push(got);
        for (env, e) in pool.poll_events() {
            events[env].push(e);
        }
    }
    (trace, events)
}

#[test]
fn rollouts_are_deterministic_across_thread_counts() {
    let one = rollouts(1, 42, 3, 12);
    assert!(one.1.iter().all(|e| !e.is_empty()), "every env ended an episode");
    for threads in [3, 8] {
        let other = rollouts(threads, 42, 3, 12);
        assert!(one.0 == other.0, "rollouts differ with {threads} threads");
        assert_eq!(one.1, other.1, "events differ with {threads} threads");
    }
    let reseeded = rollouts(3, 43, 3, 12);
    assert!(one.0 != reseeded.0, "the seed changes the rollouts");
}

#[test]
fn rollouts_carry_keys_auto_reset_bootstrap_values_and_resume() {
    let (trace, _) = rollouts(3, 7, 2, 15);
    let mut restarted = false;
    let mut bootstrapped = false;
    for (env, r) in &trace[0] {
        assert_eq!(r.steps(), 15);
        for t in 0..15 {
            let row = id(r, t);
            assert_eq!(row[0], *env as i64);
            assert_eq!(r.job[t], row[0] * 1000 + row[1], "the episode's key");
            assert_eq!(r.step[t], row[2], "decisions taken before the row's observation");
            assert_eq!(r.starts[t], row[2] == 0);
            let d = r.decisions[t];
            assert_eq!((d.log_prob, d.entropy), (r.job[t] as f32, r.step[t] as f32), "the actor saw the keys");
            assert_eq!(r.interrupt[t], r.actions[t] % 3);
            let ended = r.terminated[t] || r.truncated[t];
            assert_eq!(id(r, t + 1)[2], if ended { 0 } else { row[2] + 1 }, "a terminal step resets at once");
            restarted |= ended;
            // A bootstrapped truncation gets the actor's value of the final observation (its acc).
            let final_acc = row[3].wrapping_mul(31).wrapping_add(r.actions[t]);
            let expected = if r.truncated[t] && final_acc % 2 == 0 { final_acc as f32 } else { 0.0 };
            assert_eq!(r.bootstrap_value[t], expected);
            bootstrapped |= expected != 0.0;
        }
    }
    assert!(restarted && bootstrapped);
    // The next rollout resumes from each env's last row.
    for ((_, a), (_, b)) in trace[0].iter().zip(&trace[1]) {
        assert_eq!(id(a, 15), id(b, 0));
    }
}

#[test]
fn envs_get_distinct_streams_of_the_pool_seed() {
    let a = pool::env_rng(5, 0);
    let b = pool::env_rng(5, 1);
    assert_eq!(a.get_seed(), b.get_seed());
    assert_ne!(a.get_stream(), b.get_stream());
    let mut a2 = pool::env_rng(5, 0);
    let mut a = a;
    assert_eq!(a.random::<u64>(), a2.random::<u64>());
}

fn plays(threads: usize, record: Record) -> Vec<Play<i64>> {
    let cfg = Config {
        max_episodes: Some(3),
        jitter: true,
        ..Config::default()
    };
    let pool = pool(5, threads, 9, cfg);
    pool.play(actor(), record).unwrap();
    assert!(pool.wait_idle(None).unwrap());
    assert_eq!(pool.active(), 0, "every env ran out of episodes");
    let mut plays: Vec<Play<i64>> = pool.poll_plays().into_iter().map(|(_, p)| p).collect();
    plays.sort_by_key(|p| p.job);
    plays
}

#[test]
fn plays_record_every_episode_whatever_the_thread_count() {
    let recorded = plays(1, Record::Observations);
    assert_eq!(recorded.iter().map(|p| p.job).collect::<Vec<_>>(),
               (0..5).flat_map(|e| (1..=3).map(move |k| e * 1000 + k)).collect::<Vec<_>>());
    for p in &recorded {
        let obs = p.obs.as_ref().unwrap();
        assert_eq!((obs.rows, p.decisions.len(), p.policy.len()), (p.steps(), p.steps(), p.steps()));
        for t in 0..p.steps() {
            let row = &obs.columns[ID].i64()[t * 5..(t + 1) * 5];
            assert_eq!((p.job, t as i64), (row[0] * 1000 + row[1], row[2]), "decision t of this episode");
            assert_eq!(p.decisions[t].entropy, t as f32);
            assert_eq!(p.policy[t], row[0] % 2);
        }
    }
    assert!(recorded == plays(4, Record::Observations));
    let actions = plays(2, Record::Actions);
    assert!(actions.iter().all(|p| p.obs.is_none()));
    assert!(recorded.iter().zip(&actions).all(|(a, b)| a.actions == b.actions && a.decisions == b.decisions));
}

#[test]
fn a_held_env_parks_after_its_episode_until_released() {
    let cfg = Config {
        max_episodes: Some(2),
        episode_len: Some(3),
        hold_after_episode: true,
        ..Config::default()
    };
    let pool = pool(2, 2, 0, cfg);
    pool.play(actor(), Record::Actions).unwrap();
    assert!(pool.wait_idle(Some(Duration::from_secs(10))).unwrap(), "both envs parked");
    assert_eq!((pool.active(), pool.poll_plays().len()), (2, 2), "one episode each, then parked");
    std::thread::sleep(Duration::from_millis(50));
    assert!(pool.poll_plays().is_empty(), "a parked env doesn't act");
    pool.set_hold(1, false).unwrap();
    assert!(pool.wait_idle(Some(Duration::from_secs(10))).unwrap());
    let plays = pool.poll_plays();
    assert_eq!(plays.iter().map(|(env, p)| (*env, p.job)).collect::<Vec<_>>(), [(1, 1002)]);
    assert_eq!(pool.active(), 1, "env 1 ran out of episodes; env 0 is still parked");
    pool.set_hold(0, false).unwrap();
    assert!(pool.wait_idle(Some(Duration::from_secs(10))).unwrap());
    assert_eq!(pool.active(), 0);
    assert!(matches!(pool.rollout(1, actor()), Err(PoolError::Usage(_))), "a playing pool doesn't roll out");
    assert!(matches!(pool.play(actor(), Record::Off), Err(PoolError::Usage(_))));
}

fn rendered(events: &[(usize, Event)]) -> Vec<u32> {
    events
        .iter()
        .filter_map(|(_, e)| match e {
            Event::Rendered { frame, .. } => Some(*frame),
            _ => None,
        })
        .collect()
}

/// One decision with `between` run on this thread while it is in flight.
fn step_while(pool: &Pool<Fake>, between: impl FnOnce()) {
    std::thread::scope(|s| {
        let step = s.spawn(|| pool.rollout(1, actor()).unwrap());
        between();
        step.join().unwrap();
    });
}

#[test]
fn set_render_takes_effect_at_the_next_frame() {
    let cfg = Config {
        frames_per_step: 100,
        frame_delay: Duration::from_millis(2),
        ..Config::default()
    };
    let pool = pool(1, 1, 0, cfg);
    let mut frame = vec![0u8; pool.frame_bytes()];
    assert_eq!(pool.frame_bytes(), 240 * 256 * 3);
    // Off: no frames.
    pool.rollout(1, actor()).unwrap();
    assert!(rendered(&pool.poll_events()).is_empty());
    assert_eq!(pool.frame_counter(0).unwrap(), 0);
    assert_eq!(pool.frame(0, 0, &mut frame).unwrap(), None);
    // On mid-step: from the next frame to the end of the step.
    step_while(&pool, || {
        std::thread::sleep(Duration::from_millis(60));
        pool.set_render(0, true).unwrap();
    });
    let on = rendered(&pool.poll_events());
    assert!(!on.is_empty() && on[0] > 0, "{on:?}");
    assert_eq!(on, (on[0]..100).collect::<Vec<_>>());
    let counter = pool.frame_counter(0).unwrap();
    assert_eq!(counter, on.len() as u64);
    assert_eq!(pool.frame(0, 0, &mut frame).unwrap(), Some(counter));
    assert!(frame.iter().all(|&v| v == 200), "the last frame of step 2");
    assert_eq!(pool.frame(0, counter, &mut frame).unwrap(), None);
    // Off mid-step: frames stop at the next frame.
    step_while(&pool, || {
        std::thread::sleep(Duration::from_millis(60));
        pool.set_render(0, false).unwrap();
    });
    let off = rendered(&pool.poll_events());
    assert!(!off.is_empty() && *off.last().unwrap() < 99, "{off:?}");
    assert_eq!(off, (0..off.len() as u32).collect::<Vec<_>>());
    let newer = pool.frame(0, counter, &mut frame).unwrap().unwrap();
    assert_eq!(newer, counter + off.len() as u64);
    assert!(frame.iter().all(|&v| v == (200 + off.len()) as u8));
    assert!(matches!(pool.frame(0, 0, &mut [0u8; 3]), Err(PoolError::Usage(_))));
    assert!(matches!(pool.set_render(1, true), Err(PoolError::Usage(_))));
}

fn timed_steps(fps: f64, steps: usize) -> Duration {
    let cfg = Config {
        frames_per_step: 30,
        ..Config::default()
    };
    let mut opts = PoolOptions::new(1, 1, 0);
    opts.fps = fps;
    let pool = pool_with(opts, cfg);
    assert!(pool.wait_idle(None).unwrap());
    let t0 = Instant::now();
    pool.rollout(steps, actor()).unwrap();
    t0.elapsed()
}

#[test]
fn pacing_caps_the_frame_rate() {
    // 60 frames at 100 fps: ~0.6 s.
    let paced = timed_steps(100.0, 2);
    assert!(paced >= Duration::from_millis(500) && paced < Duration::from_secs(3), "{paced:?}");
    let free = timed_steps(0.0, 2);
    assert!(free < Duration::from_millis(200), "{free:?}");
}

#[test]
fn set_fps_changes_pacing_from_the_next_frame() {
    let cfg = Config {
        frames_per_step: 20,
        ..Config::default()
    };
    let pool = pool(1, 1, 0, cfg);
    pool.set_fps(0, 50.0).unwrap();
    assert_eq!(pool.control(0).unwrap().fps(), 50.0);
    assert!(pool.wait_idle(None).unwrap());
    let t0 = Instant::now();
    pool.rollout(1, actor()).unwrap();
    assert!(t0.elapsed() >= Duration::from_millis(300), "{:?}", t0.elapsed());
    pool.set_fps(0, 0.0).unwrap();
    let t0 = Instant::now();
    pool.rollout(1, actor()).unwrap();
    assert!(t0.elapsed() < Duration::from_millis(100));
}

#[test]
fn emulated_frames_count_every_played_decision() {
    let cfg = Config {
        frames_per_step: 7,
        max_episodes: Some(2),
        episode_len: Some(3),
        ..Config::default()
    };
    let pool = pool(2, 1, 0, cfg);
    pool.play(actor(), Record::Off).unwrap();
    assert!(pool.wait_idle(None).unwrap());
    assert_eq!(pool.control(1).unwrap().emulated_frames(), 2 * 3 * 7);
}

#[test]
fn close_stops_paced_and_busy_workers_promptly() {
    let cfg = Config {
        frames_per_step: 100,
        ..Config::default()
    };
    // Paced at 10 fps a step would take 10 s; closing stops the pacing sleeps.
    let mut opts = PoolOptions::new(4, 2, 0);
    opts.fps = 10.0;
    let pool = pool_with(opts, cfg);
    let t0 = Instant::now();
    std::thread::scope(|s| {
        let waiter = s.spawn(|| pool.rollout(5, actor()));
        std::thread::sleep(Duration::from_millis(100));
        pool.close();
        assert!(matches!(waiter.join().unwrap(), Err(PoolError::Closed)));
    });
    assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
    assert!(matches!(pool.rollout(1, actor()), Err(PoolError::Closed)));
    assert!(matches!(pool.wait_idle(None), Err(PoolError::Closed)));
    drop(pool);

    // A playing pool closes too, while its envs act and while one is parked.
    let cfg = Config {
        frames_per_step: 100,
        frame_delay: Duration::from_millis(1),
        episode_len: Some(1),
        hold_after_episode: true,
        ..Config::default()
    };
    let pool = pool_with(PoolOptions::new(2, 2, 0), cfg);
    pool.play(actor(), Record::Actions).unwrap();
    std::thread::sleep(Duration::from_millis(150));
    let t0 = Instant::now();
    drop(pool);
    assert!(t0.elapsed() < Duration::from_secs(2));

    // Dropping right after creation (resets still queued) doesn't hang either.
    for threads in [1, 4] {
        drop(pool_with(PoolOptions::new(8, threads, 0), Config::default()));
    }
}

#[test]
fn an_env_panic_is_an_error_not_a_hang() {
    let cfg = Config {
        panic_at: Some((1, 2)),
        ..Config::default()
    };
    let pool = pool(3, 2, 0, cfg);
    match pool.rollout(5, actor()) {
        Err(PoolError::Panic { env: 1, message }) => assert!(message.contains("boom"), "{message}"),
        other => panic!("expected env 1's panic, got {other:?}"),
    }
    assert_eq!(pool.active(), 2);
    // The others keep going.
    let got = pool.rollout(5, actor()).unwrap();
    assert_eq!(got.iter().map(|(env, _)| *env).collect::<Vec<_>>(), [0, 2]);
}

#[test]
fn an_env_error_fails_that_env() {
    let cfg = Config {
        error_at: Some((0, 1)),
        ..Config::default()
    };
    let pool = pool(2, 1, 0, cfg);
    pool.play(actor(), Record::Off).unwrap();
    match pool.wait_idle(Some(Duration::from_secs(10))) {
        Err(PoolError::Env { env: 0, error }) => assert_eq!(error, "bad step 1"),
        other => panic!("expected env 0's error, got {other:?}"),
    }
    assert_eq!(pool.active(), 1, "env 1 plays on");
}

#[test]
fn an_actor_error_fails_the_call_not_the_env() {
    struct Refuses;
    impl Actor<i64> for Refuses {
        type Scratch = ();
        fn scratch(&self) {}
        fn act(&self, _: &ObsData, policy: i64, _: i64, _: i64, _: Situation, _: &mut ()) -> Result<(i64, Decision), String> {
            if policy == 1 { Err("no policy 1".into()) } else { Ok((0, Decision::default())) }
        }
        fn value(&self, _: &ObsData, _: i64, _: &mut ()) -> Result<f32, String> {
            Ok(0.0)
        }
    }
    let pool = pool(2, 2, 0, Config::default());
    match pool.rollout(3, Arc::new(Refuses)) {
        Err(PoolError::Usage(message)) => assert_eq!(message, "env 1: no policy 1"),
        other => panic!("expected env 1's actor error, got {other:?}"),
    }
    assert_eq!(pool.active(), 2, "an actor error leaves the env usable");
    assert!(pool.wait_idle(None).unwrap(), "the rollout reported the error; nothing is left queued");
    let got = pool.rollout(3, actor()).unwrap();
    assert_eq!(got.iter().map(|(env, _)| *env).collect::<Vec<_>>(), [0, 1]);
}

#[test]
fn a_factory_error_fails_the_pool() {
    let made = Pool::<Fake>::new(PoolOptions::new(3, 2, 0), |init| {
        if init.index == 2 {
            Err("no env 2".to_owned())
        } else {
            Ok(Fake::new(init, Config::default()))
        }
    });
    assert!(matches!(made, Err(PoolError::Env { env: 2, .. })));
    assert!(matches!(
        Pool::<Fake>::new(PoolOptions::new(0, 1, 0), |init| Ok(Fake::new(init, Config::default()))),
        Err(PoolError::Usage(_))
    ));
}

#[test]
fn finished_envs_leave_the_pool() {
    let cfg = Config {
        max_episodes: Some(0),
        ..Config::default()
    };
    let pool = pool(3, 2, 0, cfg);
    assert!(pool.wait_idle(None).unwrap());
    assert_eq!(pool.active(), 0, "no env had an episode");
    assert!(matches!(pool.rollout(4, actor()), Err(PoolError::Usage(_))), "no env to roll out is an error");
}

/// [`TestActor`] whose alternatives rank the other actions after `first` in order (first + 1, first + 2, ... mod 5),
/// each decision's `value` its rank: the spoil aid's swap takes the first that isn't vetoed. `probs`: the policy's
/// probability of each action (`Actor::probabilities`); None: it can't say (a label then judges every candidate).
struct Ranked {
    probs: Option<[f32; 5]>,
    foresight: Option<Foresight>,
}

impl Actor<i64> for Ranked {
    type Scratch = ();

    fn scratch(&self) {}

    fn act(&self, obs: &ObsData, policy: i64, job: i64, step: i64, s: Situation, _: &mut ()) -> Result<(i64, Decision), String> {
        TestActor.act(obs, policy, job, step, s, &mut ())
    }

    fn probabilities(&self, _: &ObsData, _: i64, _: &mut (), actions: &[i64], out: &mut Vec<f32>) -> Result<bool, String> {
        let Some(probs) = self.probs else { return Ok(false) };
        out.extend(actions.iter().map(|&a| probs[a as usize]));
        Ok(true)
    }

    fn legal(&self, _: &ObsData, _: i64, _: &mut (), out: &mut Vec<(i64, f32)>) -> Result<bool, String> {
        let Some(probs) = self.probs else { return Ok(false) };
        out.extend((0..).zip(probs).filter(|&(_, p)| p > 0.0));
        Ok(true)
    }

    fn foresight(&self, _: i64, _: Situation) -> Option<Foresight> {
        self.foresight
    }

    /// With a foresight: the tests of both aids together ask for it by the env's vetoes.
    fn spoil_aid(&self, _: i64) -> bool {
        self.foresight.is_some()
    }

    fn alternatives(
        &self,
        _: &ObsData,
        _: i64,
        _: i64,
        _: i64,
        _: Situation,
        first: &i64,
        k: usize,
        _: &mut (),
        out: &mut Vec<(i64, Decision)>,
    ) -> Result<Option<pool::rollout::Refused>, String> {
        for rank in 1..k.min(5) as i64 {
            out.push(((first + rank) % 5, Decision { value: rank as f32, ..Decision::default() }));
        }
        Ok(None)
    }

    fn value(&self, obs: &ObsData, p: i64, _: &mut ()) -> Result<f32, String> {
        TestActor.value(obs, p, &mut ())
    }
}

fn ranked(probs: Option<[f32; 5]>) -> Arc<Ranked> {
    Arc::new(Ranked { probs, foresight: None })
}

/// Every decision of a play by [`Ranked`] (act mode's foresight the hit aid, and the spoil aid where `cfg` vetoes),
/// by episode: the action taken and what the aid did.
fn aided(cfg: Config, foresight: Foresight) -> Vec<Vec<(i64, Option<Foreseen>)>> {
    let pool = pool(2, 1, 5, Config { episode_len: Some(4), max_episodes: Some(5), ..cfg });
    pool.play(Arc::new(Ranked { probs: None, foresight: Some(foresight) }), Record::Actions).unwrap();
    assert!(pool.wait_idle(None).unwrap());
    let plays = pool.poll_plays();
    assert_eq!(plays.len(), 10);
    let taken = |p: Play<i64>| p.actions.into_iter().zip(p.decisions).map(|(a, d)| (a, d.foresee.map(|f| f.outcome)));
    plays.into_iter().map(|(_, p)| taken(p).collect()).collect()
}

const HIT_AID: Foresight = Foresight { candidates: 5, futures: 2, share: 0.0, aid: Some(HitAid { ahead: 8, release: 0 }) };

/// The hit aid in a play (a teacher aid, docs/rust-actor.md "The hit aid"): a Bubble's touch refuses an action for it
/// and not for `plan`; the next alternative without one is taken, and where every candidate touches the draw stands.
#[test]
fn the_hit_aid_refuses_a_bubbles_touch_and_never_everything() {
    let play = |touching: Vec<i64>, foresight| aided(Config { touching, ..Config::default() }, foresight).concat();
    let with = play(vec![0, 1], HIT_AID);
    assert!(with.iter().all(|&(a, _)| a >= 2));
    for outcome in [Foreseen::Replaced, Foreseen::Safe] {
        assert!(with.iter().any(|&(_, o)| o == Some(outcome)), "{outcome:?}");
    }
    let planned = play(vec![0, 1], Foresight { aid: None, ..HIT_AID });
    assert!(planned.iter().any(|&(a, _)| a < 2) && planned.iter().all(|&(_, o)| o == Some(Foreseen::Safe)));
    let nowhere = play((0..5).collect(), HIT_AID);
    assert!(nowhere.iter().all(|&(_, o)| o == Some(Foreseen::Unsafe)));
}

/// The hit aid takes Link out of the room only to where the actor's own draw was taking him.
#[test]
fn the_hit_aid_chooses_no_way_out_of_the_room() {
    // Action 0 is refused; the next choices after it are 1, 2, 3, 4.
    let instead = |leaving: Vec<(i64, u32)>| {
        let taken = aided(Config { touching: vec![0], leaving, ..Config::default() }, HIT_AID).concat();
        assert!(taken.iter().any(|&(a, o)| a == 1 && o == Some(Foreseen::Safe)), "the actor's own way out stands");
        let mut found: Vec<i64> = taken.into_iter().filter(|&(_, o)| o == Some(Foreseen::Replaced)).map(|(a, _)| a).collect();
        found.dedup();
        found
    };
    assert_eq!(instead(vec![(1, 7), (2, 8)]), [3], "a draw that stays: no alternative leaves");
    assert_eq!(instead(vec![(0, 7), (1, 8), (2, 7)]), [2], "a draw that leaves: only to the same room");
}

/// The hit aid falls silent once it has replaced its count of decisions without progress, and speaks again after
/// progress and in the next episode.
#[test]
fn the_hit_aid_is_silent_after_its_replacements_until_there_is_progress() {
    let foresight = Foresight { aid: Some(HitAid { ahead: 8, release: 1 }), ..HIT_AID };
    let play = |stalls| aided(Config { touching: vec![0, 1, 2], stalls, ..Config::default() }, foresight);
    let mut silent = 0;
    for episode in play(true) {
        let first = episode.iter().position(|&(_, o)| o == Some(Foreseen::Replaced)).unwrap_or(episode.len());
        assert!(episode[..first].iter().all(|&(_, o)| o == Some(Foreseen::Safe)));
        assert!(episode.iter().skip(first + 1).all(|&(_, o)| o.is_none()));
        silent += episode.len().saturating_sub(first + 1);
    }
    assert!(silent > 0);
    assert!(play(false).concat().iter().all(|&(_, o)| o.is_some()), "progress at every decision");
}

/// Both teacher aids at once: what the spoil aid vetoes is no alternative of the hit aid's.
#[test]
fn the_hit_aid_takes_no_swing_the_spoil_aid_vetoes() {
    let cfg = Config { spoil_vetoed: vec![0, 3], touching: vec![1, 4], ..Config::default() };
    let taken = aided(cfg, HIT_AID).concat();
    assert!(taken.iter().all(|&(a, _)| a == 2), "{taken:?}");
}

/// [`HitRollout`] of [`HIT_AID`].
fn hits(act: bool, teacher: Option<[f32; 5]>, plain: Vec<u32>) -> Option<HitRollout<Ranked>> {
    Some(HitRollout { foresight: HIT_AID, act, teacher: teacher.map(|p| ranked(Some(p))), plain, sure_plain: vec![] })
}

/// What a rollout's rows say of each action: refused, and out by a wrong way.
fn refused_and_wrong(r: &EnvRollout<i64>) -> Vec<(Vec<i64>, Vec<i64>)> {
    let of = |row: &pool::rollout::HitRow<i64>, holds: fn(&pool::rollout::HitVerdict<i64>) -> bool| {
        let mut found: Vec<i64> = row.judged.iter().filter(|v| holds(v)).map(|v| v.action).collect();
        found.sort();
        found
    };
    r.hit.iter().map(|row| (of(row, |v| v.refused == Some(true)), of(row, |v| v.wrong))).collect()
}

/// The hit aid in a recording: a student's play is untouched and every label says what costs a hit and, where one does,
/// every wrong way out, however unlikely; the teacher acting takes neither, nor a way out it didn't draw.
#[test]
fn the_hit_aid_labels_a_rollout_and_swaps_the_teachers_draws() {
    let probs = [0.9, 0.0599, 0.03, 0.01, 0.0001];
    let cfg = Config { touching: vec![0, 1], leaving: vec![(2, 8), (4, 7)], wrong: vec![7], ..Config::default() };
    let plain = pool(2, 1, 5, cfg.clone()).rollout(24, ranked(Some(probs))).unwrap();
    let label = pool(2, 1, 5, cfg.clone()).rollout_aided(24, ranked(Some(probs)), None, None, hits(false, None, vec![])).unwrap();
    let act = pool(2, 1, 5, cfg.clone()).rollout_aided(24, ranked(Some(probs)), None, None, hits(true, None, vec![])).unwrap();
    for ((_, p), (_, l)) in plain.iter().zip(&label) {
        assert_eq!(p.actions, l.actions, "labelling plays as before");
        assert!(refused_and_wrong(l).iter().all(|row| *row == (vec![0, 1], vec![4])), "{:?}", refused_and_wrong(l));
        assert!(l.hit.iter().all(|row| !row.replaced));
    }
    let swapped: Vec<i64> = act
        .iter()
        .flat_map(|(_, a)| a.actions.iter().zip(&a.hit).filter(|(_, row)| row.replaced).map(|(&action, _)| action))
        .collect();
    assert!(!swapped.is_empty() && swapped.iter().all(|&a| a == 3), "not 2, a way out: {swapped:?}");
    assert!(act.iter().all(|(_, a)| a.actions.iter().all(|&x| x > 1)));
    // A room left plain is not looked at.
    let off = pool(2, 1, 5, cfg).rollout_aided(8, ranked(Some(probs)), None, None, hits(true, None, vec![1])).unwrap();
    assert!(off.iter().all(|(_, r)| r.hit.iter().all(|row| row.judged.is_empty() && row.frames == 0)));
}

/// A student acting: its teacher's likeliest actions are the ones judged, not its own; and one that is sure of a
/// refused action has the rest of its likeliest ones judged.
#[test]
fn the_hit_aid_judges_the_labelling_teachers_actions() {
    let student = [0.995, 0.005, 0.0, 0.0, 0.0];
    let cfg = Config { touching: vec![2, 3], leaving: vec![(4, 7)], wrong: vec![7], ..Config::default() };
    let rows = |teacher| {
        let aid = hits(false, Some(teacher), vec![]);
        let r = pool(2, 1, 5, cfg.clone()).rollout_aided(16, ranked(Some(student)), None, None, aid).unwrap();
        r.iter().flat_map(|(_, r)| r.hit.clone()).collect::<Vec<_>>()
    };
    let judged = |row: &pool::rollout::HitRow<i64>, a: i64| row.judged.iter().find(|v| v.action == a).cloned();
    for row in rows([0.0, 0.7, 0.25, 0.049, 0.001]) {
        assert_eq!(judged(&row, 1).unwrap().refused, Some(false));
        assert_eq!(judged(&row, 2).unwrap().refused, Some(true));
        assert!(judged(&row, 4).unwrap().wrong);
    }
    for row in rows([0.0, 0.005, 0.99, 0.0, 0.005]) {
        // Sure of the refused action: its unlikely ones are judged in full, none is only looked at for its way out.
        assert!(row.edits && row.sure && judged(&row, 1).unwrap().clean && !judged(&row, 4).unwrap().clean, "{row:?}");
        assert!(row.judged.iter().all(|v| v.refused.is_some()), "{row:?}");
    }
    assert!(rows([0.0, 0.0, 0.99, 0.01, 0.0]).iter().all(|row| !row.edits), "nothing clean: nothing to teach");
}

/// What a sure teacher is taught cost nothing in any future, though the aid's share would let it cost in one; and in a
/// room of `sure_plain` its label stays its own.
#[test]
fn a_sure_teachers_label_keeps_only_what_is_clean_in_every_future() {
    let cfg = Config { touching: vec![0], once: vec![1], ..Config::default() };
    let rows = |sure_plain| {
        let foresight = Foresight { futures: 4, share: 0.25, ..HIT_AID };
        let aid = HitRollout { foresight, act: false, teacher: None, plain: vec![], sure_plain };
        let r = pool(2, 1, 5, cfg.clone()).rollout_aided(16, ranked(Some([0.99, 0.006, 0.004, 0.0, 0.0])), None, None, Some(aid));
        r.unwrap().iter().flat_map(|(_, r)| r.hit.clone()).collect::<Vec<_>>()
    };
    for row in rows(vec![]) {
        let of = |a: i64| row.judged.iter().find(|v| v.action == a).unwrap();
        assert!(row.edits && of(1).refused == Some(false) && !of(1).clean && of(2).clean, "{row:?}");
    }
    assert!(rows(vec![1]).iter().all(|row| row.sure && !row.edits));
    // One clean action the teacher hardly holds makes no label.
    let cfg = Config { touching: vec![0], ..Config::default() };
    let thin = pool(2, 1, 5, cfg).rollout_aided(16, ranked(Some([0.9995, 0.0005, 0.0, 0.0, 0.0])), None, None, hits(false, None, vec![]));
    let thin: Vec<_> = thin.unwrap().into_iter().flat_map(|(_, r)| r.hit).collect();
    assert!(thin.iter().all(|row| row.sure && !row.edits && row.judged.iter().any(|v| v.clean)));
}

/// The spoil aid in a rollout (a teacher aid, `docs/spoil-aid.md`): `Label` records the verdicts and keeps the
/// actor's actions; `Act` swaps a vetoed draw for the first alternative that isn't vetoed; an env with nothing to judge
/// records nothing.
#[test]
fn the_spoil_aid_labels_or_swaps_the_vetoed_draws() {
    let vetoing = Config { episode_len: Some(4), spoil_vetoed: vec![0, 1], ..Config::default() };
    let plain = pool(2, 1, 5, vetoing.clone()).rollout(24, ranked(None)).unwrap();
    let label = pool(2, 1, 5, vetoing.clone()).rollout_aided(24, ranked(None), None, Some(SpoilAid::Label), None).unwrap();
    let act = pool(2, 1, 5, vetoing).rollout_aided(24, ranked(None), None, Some(SpoilAid::Act), None).unwrap();
    let mut swapped = 0;
    for ((_, p), ((_, l), (_, a))) in plain.iter().zip(label.iter().zip(&act)) {
        assert!(p.spoil.is_empty());
        assert_eq!(p.actions, l.actions, "labelling plays as before");
        assert_eq!(l.spoil.len(), 24);
        // No probabilities: every candidate judged.
        assert!(l.spoil.iter().all(|(v, replaced)| v.vetoed == 0b11 && v.judged == 0b11111 && !replaced));
        assert!(a.actions.iter().all(|&x| x >= 2), "no vetoed action is taken: {:?}", a.actions);
        for (t, &(_, replaced)) in a.spoil.iter().enumerate() {
            if replaced {
                swapped += 1;
                assert!(a.decisions[t].value >= 1.0, "an alternative's decision");
            }
        }
    }
    assert!(swapped > 0, "some draws were vetoed");
    let nothing = pool(2, 1, 5, Config { episode_len: Some(4), ..Config::default() });
    let none = nothing.rollout_aided(8, ranked(None), None, Some(SpoilAid::Act), None).unwrap();
    assert!(none.iter().all(|(_, r)| r.spoil.iter().all(|&(v, replaced)| v == SpoilVerdict::default() && !replaced)));
}

/// The lead (Dec 22): judging only what it needs (the draw first, then the alternatives in rank; a label's likeliest
/// swings until under 2% is left) acts exactly as judging everything, decision for decision, and no label leaves more
/// than 2% of its row unjudged.
#[test]
fn the_spoil_aid_judges_only_what_it_needs_and_acts_as_judging_everything() {
    let vetoing = Config { episode_len: Some(4), spoil_vetoed: vec![1, 3], ..Config::default() };
    // The label judges 0, 1, 2 and 3 (0.015 left, under 2%): action 4 only where it is drawn or the swap reaches it.
    let probs = [0.6, 0.3, 0.06, 0.025, 0.015];
    let every = pool(2, 1, 9, vetoing.clone()).rollout_aided(40, ranked(None), None, Some(SpoilAid::Act), None).unwrap();
    let lazy = pool(2, 1, 9, vetoing).rollout_aided(40, ranked(Some(probs)), None, Some(SpoilAid::Act), None).unwrap();
    let (mut fewer, mut rows) = (0, 0);
    for ((_, e), (_, l)) in every.iter().zip(&lazy) {
        assert_eq!(e.actions, l.actions, "the same actions");
        assert_eq!(e.decisions, l.decisions, "the same decisions");
        for ((ve, re), (vl, rl)) in e.spoil.iter().zip(&l.spoil) {
            rows += 1;
            assert_eq!(re, rl);
            assert_eq!(ve.judged, 0b11111);
            assert_eq!(vl.vetoed, ve.vetoed & vl.judged, "a verdict is the env's");
            assert!(vl.left < 0.02 + 1e-6, "left {} unjudged", vl.left);
            fewer += usize::from(vl.judged != 0b11111);
        }
    }
    assert!(rows > 0 && fewer > 0, "{fewer} of {rows} rows judged fewer than every candidate");
}

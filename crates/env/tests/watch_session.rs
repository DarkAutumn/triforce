//! The watch (`zelda::watch`, observation schema 11) through `Session` and `SpecialistEnv` on real play: the env's
//! watch is a watch fed every real frame since the load (the observation blocks it fills read alike), a save/load and
//! a trial mid-room leave the next observation bit-identical, and a restore takes the snapshot's watch (none for a
//! state decoded from bytes).

mod common;

use common::{TfzStore, ZCore, open_core};
use env::config::{GameData, RamRandomization};
use env::observation::{chase_blocks, shooter_block, wizzrobe_block};
use env::specialist_env::{EnvOptions, SpecialistEnv};
use std::sync::{Arc, LazyLock, Mutex};
use zelda::watch::Watch;
use zelda::{Action, Nes};

type Env = SpecialistEnv<ZCore, TfzStore>;

static DATA: LazyLock<Arc<GameData>> = LazyLock::new(common::game_data);

/// The actions played, in turn: walking, swinging and waiting in a Goriya room.
const ACTIONS: [&str; 8] = ["MOVE N 8", "MOVE W 8", "SWORD W", "MOVE S 8", "WAIT 8", "MOVE E 8", "SWORD N", "MOVE E 16"];

/// A Goriya room (two red, two blue in `7_1bw_0`) with every observation switch on, no RAM randomization.
fn goriya_env(nes: ZCore) -> Env {
    let mut config = (*DATA.specialists["goriya"]).clone();
    config.ram_randomization = RamRandomization::default();
    (config.obs.chase, config.obs.threat) = (true, true);
    let opts = EnvOptions { start_state: Some("7_1bw_0".into()), lenient_actions: true, ..Default::default() };
    SpecialistEnv::new(Arc::new(config), DATA.clone(), nes, TfzStore::new(), opts).expect("env")
}

fn action(step: usize) -> Action {
    Action::parse(ACTIONS[step % ACTIONS.len()]).unwrap()
}

#[test]
fn the_envs_watch_is_a_watch_fed_every_real_frame_since_the_load() {
    let Some(nes) = open_core() else { return };
    let mut env = goriya_env(nes);
    let fed = Arc::new(Mutex::new(Watch::default()));
    let sink = fed.clone();
    env.session_mut().set_frame_sink(Some(Box::new(move |nes: &ZCore| {
        sink.lock().unwrap().frame_with_tiles(nes.ram(), Some(nes.prg_ram()))
    })));
    let (mut obs, _) = env.reset(Some(3), None).unwrap();
    for step in 0..150 {
        let state = env.session().state().clone();
        let seen = fed.lock().unwrap().clone();
        assert_eq!(seen, *state.watch(), "step {step}: the env's watch is not the frames' since the load");
        let ram = state.ram();
        let (chase, entity_chase) = chase_blocks(ram, &seen);
        assert_eq!((obs.chase, obs.entity_chase), (chase, entity_chase), "step {step}");
        assert_eq!(obs.entity_shooter, shooter_block(ram, &seen), "step {step}");
        assert_eq!(obs.entity_wizzrobe, wizzrobe_block(ram, &seen), "step {step}");
        let r = env.step(action(step)).unwrap();
        obs = r.obs;
        if r.terminated || r.truncated {
            // The next load starts the watch afresh: so does ours.
            *fed.lock().unwrap() = Watch::default();
            (obs, _) = env.reset(Some(step as u64), None).unwrap();
        }
    }
    // The Goriyas were watched: some slot holds a Goriya's memory.
    let watch = env.session().state().watch().clone();
    assert!((1..=11).any(|s| matches!(watch.slot(s).memory, zelda::watch::Memory::Goriya(_))));
}

/// An env `steps` decisions into an episode in the Goriya room (a new episode when one ends), mid-episode.
fn mid_room(nes: ZCore, steps: usize) -> Env {
    let mut env = goriya_env(nes);
    env.reset(Some(3), None).unwrap();
    for step in 0..steps {
        let r = env.step(action(step)).unwrap();
        if r.terminated || r.truncated {
            env.reset(Some(step as u64), None).unwrap();
        }
    }
    env
}

#[test]
fn a_save_load_and_a_trial_mid_room_leave_the_next_observation_bit_identical() {
    let Some(nes) = open_core() else { return };
    let mut env = mid_room(nes, 12);
    let saved = env.save();
    let watch = env.session().state().watch().clone();
    let first = env.step(action(40)).unwrap().obs;
    assert_ne!(*env.session().state().watch(), watch, "the step moved the watch on");
    env.load(&saved);
    assert_eq!(*env.session().state().watch(), watch);
    let again = env.step(action(40)).unwrap().obs;
    assert_eq!(first, again);
    // A trial (look-ahead, then back) between: the same.
    env.load(&saved);
    env.session_mut().trial(action(41), None).unwrap();
    assert_eq!(*env.session().state().watch(), watch);
    assert_eq!(env.step(action(40)).unwrap().obs, first);
}

#[test]
fn a_restore_takes_the_snapshots_watch_and_none_from_bytes() {
    let Some(nes) = open_core() else { return };
    let mut env = mid_room(nes, 10);
    let snapshot = env.session().snapshot();
    assert_ne!(snapshot.watch, Watch::default());
    let bytes = common::encode_state(&snapshot).unwrap();
    for step in 10..14 {
        if env.step(action(step)).is_err() {
            break;
        }
    }
    // In memory: the watch as it stood.
    env.restore(&snapshot, "mid-room").unwrap();
    assert_eq!(*env.session().state().watch(), snapshot.watch);
    // From bytes (a state file holds the machine only): unwatched.
    let decoded = common::decode_state(&bytes).unwrap();
    env.restore(&decoded, "from-bytes").unwrap();
    assert_eq!(*env.session().state().watch(), Watch::default());
    // A console reset or a savestate loaded underneath the session forgets it too.
    env.session_mut().restore(&snapshot);
    env.session_mut().reset_watch();
    env.session_mut().apply_ram(&[]);
    assert_eq!(*env.session().state().watch(), Watch::default());
}

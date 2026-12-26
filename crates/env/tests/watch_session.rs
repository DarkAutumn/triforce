//! The watch (`zelda::watch`, observation schema 11) through `Session` and `SpecialistEnv` on real play: the env's
//! watch is a watch fed every real frame since the load (the observation blocks it fills read alike), a save/load and
//! a trial mid-room leave the next observation bit-identical, and a restore takes the snapshot's watch.
//!
//! The watch in state files (`TFZSTATE` version 7, `zelda::state_file`; the owner, Dec 3: "The observation's
//! per-frame memory is saved in state files"): play from a file a session wrote observes, decision for decision and
//! frame for frame, what the session went on to observe; a version 6 file (or one the emulator alone wrote) starts
//! unwatched as it always did; a door state resets alike with a saved watch and without; a state inside a room
//! keeps its watch through a reset's random register and hearts, and loses it to an override of a monster's byte.

mod common;

use common::{TfzStore, ZCore, open_core, version_6};
use env::StateStore;
use env::config::{GameData, RamRandomization};
use env::curriculum::{Curriculum, CurriculumSpec};
use env::observation::{Observation, chase_blocks, shooter_block, wizzrobe_block};
use env::specialist_env::{EnvOptions, SpecialistEnv};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::{Arc, LazyLock, Mutex};
use zelda::watch::Watch;
use zelda::{Action, LoadOptions, SessionSnapshot, Var};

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
        let mut seen = fed.lock().unwrap().clone();
        // The frames' watch, and the observation's memory the env handed it (`Watch::set_last_seen`), no frame's.
        seen.set_last_seen(state.watch().last_seen().clone());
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
    env.session_mut().trial(action(41), None, 0).unwrap();
    assert_eq!(*env.session().state().watch(), watch);
    assert_eq!(env.step(action(40)).unwrap().obs, first);
}

#[test]
fn a_restore_takes_the_snapshots_watch_and_a_state_files() {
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
    // From the bytes a session wrote: the same watch, beside the same machine.
    let decoded = common::decode_state(&bytes).unwrap();
    assert_eq!(decoded.watch, snapshot.watch);
    assert!(zcore::state_file::machines_equal(&decoded.machine, &snapshot.machine));
    env.restore(&decoded, "from-bytes").unwrap();
    assert_eq!(*env.session().state().watch(), snapshot.watch);
    // From a version 6 file, or one the emulator alone wrote (no section): unwatched, as every file was.
    let rom = common::rom().unwrap();
    let alone = zcore::state_file::encode(&rom, &snapshot.machine, 0);
    for bytes in [version_6(&snapshot), alone] {
        let decoded = common::decode_state(&bytes).unwrap();
        assert!(zcore::state_file::machines_equal(&decoded.machine, &snapshot.machine));
        env.restore(&decoded, "unwatched").unwrap();
        assert_eq!(*env.session().state().watch(), Watch::default());
    }
    // A watch section of a version this build does not read: the file is refused by name, never loaded unwatched.
    let mut newer = snapshot.watch.encode();
    newer[..2].copy_from_slice(&(zelda::watch::SECTION_VERSION + 1).to_le_bytes());
    let newer = zcore::state_file::encode_with(&rom, &snapshot.machine, 0, &[(zelda::watch::SECTION, &newer)]);
    let Err(refused) = common::decode_state(&newer) else { panic!("a watch section of another version loaded") };
    let refused = refused.to_string();
    assert!(refused.contains("watch's section is version"), "{refused}");
    // The machine a file holds is the same with the watch and without (`same_machine`), whatever its version.
    assert!(zcore::state_file::same_machine(&rom, &bytes, &version_6(&snapshot)).unwrap());
    // A console reset underneath the session forgets it; a savestate loaded underneath brings its own.
    env.session_mut().restore(&snapshot);
    env.session_mut().reset_watch();
    env.session_mut().apply_ram(&[]);
    assert_eq!(*env.session().state().watch(), Watch::default());
    env.session_mut().set_watch(&decoded.watch);
    env.session_mut().apply_ram(&[]);
    assert_eq!(*env.session().state().watch(), snapshot.watch);
}

/// The observations of up to `steps` decisions from where `env` stands (an episode's end stops them).
fn play(env: &mut Env, from: usize, steps: usize) -> Vec<Observation> {
    let mut seen = Vec::new();
    for step in from..from + steps {
        let r = env.step(action(step)).unwrap();
        seen.push(r.obs);
        if r.terminated || r.truncated {
            break;
        }
    }
    seen
}

/// The proof of the watch in state files: an episode saved mid-room, played on live, then played again from the
/// state file's bytes (the episode as it stood, the session's machine, flags and watch from the file). Every
/// observation is the live one's. From a version 6 file of the same machine, which holds no watch, they differ.
#[test]
fn play_from_a_state_file_observes_what_live_play_went_on_to_observe() {
    let Some(nes) = open_core() else { return };
    let mut env = mid_room(nes, 12);
    let saved = env.save();
    let snapshot = env.session().snapshot();
    let live = play(&mut env, 12, 40);
    assert!(live.len() >= 20, "{} decisions", live.len());
    let mut from_file = |bytes: &[u8]| {
        env.load(&saved);
        // The session's frame and step counts are its own, no part of a file.
        let mut decoded = common::decode_state(bytes).unwrap();
        (decoded.total_frames, decoded.steps) = (snapshot.total_frames, snapshot.steps);
        env.session_mut().restore(&decoded);
        play(&mut env, 12, 40)
    };
    let watched = from_file(&common::encode_state(&snapshot).unwrap());
    assert_eq!(watched.len(), live.len());
    for (step, (file, live)) in watched.iter().zip(&live).enumerate() {
        assert_eq!(file, live, "decision {step} after the save");
    }
    let unwatched = from_file(&version_6(&snapshot));
    assert_ne!(unwatched, live, "a file without the watch observes the room as one never watched");
}

/// The same frame for frame, on the session: the watch and the blocks it fills after each of 300 frames of held
/// buttons, live and again from the file's bytes.
#[test]
fn the_watch_from_a_state_file_goes_on_frame_for_frame_as_the_live_one() {
    let Some(nes) = open_core() else { return };
    let mut env = mid_room(nes, 12);
    let snapshot = env.session().snapshot();
    let bytes = common::encode_state(&snapshot).unwrap();
    let buttons = |frame: usize| [0x10u8, 0x40, 0x01, 0x00, 0x80, 0x20, 0x02, 0x10][frame / 8 % 8];
    let session = env.session_mut();
    let frames = |session: &mut zelda::Session<ZCore>| {
        (0..300)
            .map(|frame| {
                let state = session.press(buttons(frame), 1).clone();
                let (ram, watch) = (state.ram(), state.watch());
                (watch.clone(), chase_blocks(ram, watch), shooter_block(ram, watch), wizzrobe_block(ram, watch))
            })
            .collect::<Vec<_>>()
    };
    let live = frames(session);
    session.restore(&common::decode_state(&bytes).unwrap());
    let again = frames(session);
    for (frame, (file, live)) in again.iter().zip(&live).enumerate() {
        assert_eq!(file, live, "frame {frame} after the save");
    }
    session.restore(&common::decode_state(&version_6(&snapshot)).unwrap());
    assert_ne!(frames(session), live);
}

/// A door (pre-entry) state resets exactly alike whether its file carries a watch or not: the watch a walk saves
/// there is of the room before, and `Session::load_watched` drops it. `7_1bw_0` as shipped (version 6) against the
/// same machine written with a watch beside it.
#[test]
fn a_door_state_resets_alike_with_a_saved_watch_and_without() {
    let Some(nes) = open_core() else { return };
    let mut env = mid_room(nes, 12);
    let watch = env.session().snapshot().watch;
    assert_ne!(watch, Watch::default());
    let dir = tempfile::tempdir().unwrap();
    let shipped = common::read_state_file(&common::state_path("7_1bw_0")).unwrap();
    let walked = SessionSnapshot { watch, ..shipped.clone() };
    let mut starts = Vec::new();
    for (name, snapshot) in [("with", &walked), ("without", &shipped)] {
        let path = dir.path().join(name).join("7_1bw_0.state");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        TfzStore::new().save(&path, snapshot).unwrap();
        assert_eq!(common::read_state_file(&path).unwrap().watch, snapshot.watch, "{name}");
        starts.push(path.to_str().unwrap().to_owned());
    }
    for seed in [3, 4, 5] {
        let mut run = |start: &str| {
            let (obs, _) = env.reset(Some(seed), Some(start)).unwrap();
            let state = env.session().state().clone();
            (obs, state.watch().clone(), state.ram().to_vec(), play(&mut env, 0, 25))
        };
        let (with, without) = (run(&starts[0]), run(&starts[1]));
        assert!(with == without, "seed {seed}: a door's saved watch changed the reset");
    }
}

/// What a load keeps of a watch saved inside a room (`Session::load_watched`): everything through the random
/// register and the values a training reset writes; nothing after an override of a byte a memory stands for; and a
/// load without a watch (`Session::load`) starts unwatched.
#[test]
fn a_load_inside_a_room_keeps_the_saved_watch_unless_it_overrides_what_the_watch_remembers() {
    let Some(nes) = open_core() else { return };
    let mut env = mid_room(nes, 12);
    let snapshot = env.session().snapshot();
    let saved = common::decode_state(&common::encode_state(&snapshot).unwrap()).unwrap();
    let register = env.session().state().ram()[0x18..=0x24].to_vec();
    let rng = &mut ChaCha8Rng::seed_from_u64(7);
    let session = env.session_mut();
    let opts = |overrides: &[(Var, u8)]| LoadOptions {
        randomize_rng: true,
        controllable: true,
        overrides: overrides.to_vec(),
        ..LoadOptions::default()
    };
    // The random register redrawn, hearts, bombs, keys and the drop counters written: the watch as saved.
    let reset =
        [(Var::HeartsAndContainers, 0x22), (Var::PartialHearts, 0x7F), (Var::Bombs, 3), (Var::Keys, 1), (Var::HelpDropCount, 4)];
    let state = session.load_watched(&saved.machine, &saved.watch, &opts(&reset), rng).unwrap().clone();
    assert_eq!(*state.watch(), snapshot.watch);
    assert_ne!(state.ram()[0x18..=0x24], register[..], "the load redrew the random register");
    assert_eq!((state.ram()[Var::Bombs.addr() as usize], state.ram()[Var::Keys.addr() as usize]), (3, 1));
    // Not yet an action boundary for the caller: the frames that gain control are watched on top of it.
    let mut gained = LoadOptions { controllable: false, ..opts(&[]) };
    let state = session.load_watched(&saved.machine, &saved.watch, &gained, rng).unwrap().clone();
    assert_ne!(*state.watch(), Watch::default());
    // An override of a byte a memory stands for (the game mode the next frame's tick reads): forgotten whole.
    gained.overrides = vec![(Var::Mode, state.ram()[Var::Mode.addr() as usize])];
    gained.controllable = true;
    let state = session.load_watched(&saved.machine, &saved.watch, &gained, rng).unwrap().clone();
    assert_eq!(*state.watch(), Watch::default());
    // A machine alone.
    let state = session.load(&saved.machine, &opts(&[]), rng).unwrap().clone();
    assert_eq!(*state.watch(), Watch::default());
}

/// A training reset onto a curriculum track's point (a state inside the room, saved by the explorer's session with
/// its watch): the episode starts with the watch the track's play had at that point, through the reset's random
/// register and its hearts draw.
#[test]
fn a_curriculum_start_inside_a_room_takes_its_track_points_watch() {
    let Some(nes) = open_core() else { return };
    let env = mid_room(nes, 0);
    let dir = tempfile::tempdir().unwrap();
    let track = dir.path().join("7_1bw_0");
    std::fs::create_dir_all(&track).unwrap();
    let store = TfzStore::new();
    store.save(&track.join("0000.state"), &env.session().snapshot()).unwrap();
    let env = mid_room(env.into_parts().0.into_nes(), 12);
    let point = env.session().snapshot();
    assert_ne!(point.watch, Watch::default());
    store.save(&track.join("0001.state"), &point).unwrap();
    std::fs::write(track.join("trajectory.json"), r#"{"start_state": "7_1bw_0", "success": true}"#).unwrap();
    let spec = CurriculumSpec::new(dir.path().to_path_buf(), dir.path().join("progress.json"), 1.0, 0.8);
    // The family's own reset draws (hearts, bombs, the help count): a track point takes the hearts.
    let mut config = (*DATA.specialists["goriya"]).clone();
    (config.obs.chase, config.obs.threat) = (true, true);
    let opts = EnvOptions {
        curriculum: Some(Curriculum::new(spec).unwrap().shared()),
        lenient_actions: true,
        ..Default::default()
    };
    let nes = env.into_parts().0.into_nes();
    let mut env: Env = SpecialistEnv::new(Arc::new(config), DATA.clone(), nes, TfzStore::new(), opts).expect("env");
    let mut hearts = std::collections::BTreeSet::new();
    for seed in 0..8 {
        let (obs, info) = env.reset(Some(seed), None).unwrap();
        assert!(info.start_state.as_deref().is_some_and(|n| n.ends_with("0001.state")), "{:?}", info.start_state);
        let state = env.session().state().clone();
        assert_eq!(*state.watch(), point.watch, "seed {seed}");
        let (chase, entity_chase) = chase_blocks(state.ram(), &point.watch);
        assert_eq!((obs.chase, obs.entity_chase), (chase, entity_chase), "seed {seed}");
        assert_eq!(obs.entity_shooter, shooter_block(state.ram(), &point.watch), "seed {seed}");
        hearts.insert((state.ram()[Var::HeartsAndContainers.addr() as usize], state.ram()[Var::PartialHearts.addr() as usize]));
    }
    assert!(hearts.len() > 1, "the resets drew their hearts: {hearts:?}");
}

/// The observation's own memory in a state file (the owner's E1; FableObs70): a reset from a file saved inside a room
/// with hidden-position objects (0x75: Leevers under ground, the Zora before its mound) shows each where the play
/// that saved it last saw it, row for row as live play's observation at that moment did, though the env that resets
/// is a fresh one (no `env.load`, no builder carried over: a curriculum track point written to disk). From a version
/// 6 file of the same machine those rows show nowhere (0, 0), as every track point explored before 2.0.3.0 does.
#[test]
fn a_reset_from_a_state_file_shows_hidden_objects_where_live_play_last_saw_them() {
    let Some(nes) = open_core() else { return };
    let names = &env::observation::feature_names().entity;
    let col = |name: &str| names.iter().position(|n| n == name).unwrap();
    let (visible, x, y) = (col("visible"), col("x"), col("y"));
    let mut config = (*DATA.specialists["ow-leever"]).clone();
    config.ram_randomization = RamRandomization::default();
    (config.obs.chase, config.obs.threat) = (true, true);
    let config = Arc::new(config);
    // Hidden-position objects shown somewhere they were last drawn, not where RAM has them.
    let remembered = |obs: &Observation| -> Vec<usize> {
        (0..obs.entity_types.len())
            .filter(|&i| {
                let (t, f) = (obs.entity_types[i], &obs.entity_features[i]);
                zelda::object_rules::HIDDEN_POSITION_TYPES.iter().any(|&h| i64::from(h) == t)
                    && f[visible] == 0.0
                    && (f[x], f[y]) != (0.0, 0.0)
            })
            .collect()
    };
    let opts = EnvOptions { start_state: Some("0_75e_0".into()), lenient_actions: true, ..Default::default() };
    let mut env: Env = SpecialistEnv::new(config.clone(), DATA.clone(), nes, TfzStore::new(), opts).expect("env");
    let (mut live, _) = env.reset(Some(3), None).unwrap();
    let mut step = 0;
    // Link stands where he came in (as `hidden.rs` watches the room) while the Leevers surface and dive around him.
    let stand = Action::parse("WAIT 4").unwrap();
    while remembered(&live).is_empty() {
        let r = env.step(stand).unwrap();
        live = r.obs;
        if r.terminated || r.truncated {
            (live, _) = env.reset(Some(step as u64), None).unwrap();
        }
        step += 1;
        assert!(step < 600, "no Leever or Zora went under after being seen");
    }
    let rows = remembered(&live);
    let point = env.session().snapshot();
    assert!(point.watch.last_seen().room.is_some(), "the env handed the session its observation's memory");

    // A track of the room: its entry (the shipped door state) and the point inside it, written as files.
    let dir = tempfile::tempdir().unwrap();
    let track = dir.path().join("0_75e_0");
    std::fs::create_dir_all(&track).unwrap();
    let store = TfzStore::new();
    store.save(&track.join("0000.state"), &common::read_state_file(&common::state_path("0_75e_0")).unwrap()).unwrap();
    std::fs::write(track.join("trajectory.json"), r#"{"start_state": "0_75e_0", "success": true}"#).unwrap();
    let mut nes = Some(env.into_parts().0.into_nes());
    let mut first = |point: &[u8]| -> Observation {
        std::fs::write(track.join("0001.state"), point).unwrap();
        let spec = CurriculumSpec::new(dir.path().to_path_buf(), dir.path().join("progress.json"), 1.0, 0.8);
        let opts = EnvOptions {
            curriculum: Some(Curriculum::new(spec).unwrap().shared()),
            lenient_actions: true,
            ..Default::default()
        };
        let mut env: Env =
            SpecialistEnv::new(config.clone(), DATA.clone(), nes.take().unwrap(), TfzStore::new(), opts).expect("env");
        let (obs, info) = env.reset(Some(0), None).unwrap();
        assert!(info.start_state.as_deref().is_some_and(|n| n.ends_with("0001.state")), "{:?}", info.start_state);
        nes = Some(env.into_parts().0.into_nes());
        obs
    };
    let watched = first(&common::encode_state(&point).unwrap());
    for &i in &rows {
        assert_eq!(watched.entity_types[i], live.entity_types[i], "row {i}");
        assert_eq!(watched.entity_features[i], live.entity_features[i], "row {i}: not where live play last saw it");
    }
    let unwatched = first(&version_6(&point));
    for &i in &rows {
        let f = &unwatched.entity_features[i];
        assert_eq!((f[visible], f[x], f[y]), (0.0, 0.0, 0.0), "row {i}: a version 6 file has no memory of it");
    }
}

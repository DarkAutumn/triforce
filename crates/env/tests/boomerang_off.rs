//! 2.0.5.0, the no-boomerang run (the owner, Dec 8: "try a run where the only thing we do is remove the boomerang";
//! backlog "A run with the boomerang removed"), and 2.0.4.0's PPO fixes carried into the fresh generation's tasks:
//! - every `d3first` task, as trained and as chained, masks BOOMERANG (`_generation.yaml`'s `items: {boomerang:
//!   false}`; no task turns it back on);
//! - the boomerang is never left on B there while Link holds another B item (`zelda::Session::set_boomerang_off`): B
//!   holds what the game would hold without a boomerang (`zelda::submenu::without_boomerang`); a task with it on keeps
//!   B as the game left it;
//! - goriya's `key_waste` 1.5 and the Wizzrobes' `left_drop_penalty` 3.0 (arm U's overlays) are the tasks' own;
//!   0x27 and 0x28 are ow-peahat's (the owner, Dec 10).
//!
//! The session tests are skipped without the ROM.

mod common;

use common::{TfzStore, ZCore, open_core};
use env::StateStore;
use env::chain::{ChainEnv, ChainStatus, Route};
use env::config::{GameData, RamRandomization, SpecialistConfig};
use env::specialist_env::{EnvOptions, SpecialistEnv};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};
use zelda::{Action, ActionKind, MapLocation, Var};

type Env = SpecialistEnv<ZCore, TfzStore>;

static DATA: LazyLock<Arc<GameData>> = LazyLock::new(common::game_data);

/// Every task file of the `d3first` generation (`specialists/d3first/<family>.yaml`; `_`-files are no tasks).
fn d3first_tasks() -> Vec<(String, PathBuf)> {
    let dir = common::repo().join("specialists/d3first");
    let mut out: Vec<(String, PathBuf)> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "yaml"))
        .filter_map(|p| {
            let name = p.file_stem()?.to_str()?.to_owned();
            (!name.starts_with('_')).then_some((name, p))
        })
        .collect();
    out.sort();
    out
}

fn task(family: &str) -> SpecialistConfig {
    let path = common::repo().join(format!("specialists/d3first/{family}.yaml"));
    SpecialistConfig::from_file(&path, Some(&DATA.map)).unwrap()
}

#[test]
fn every_d3first_task_masks_the_boomerang() {
    let tasks = d3first_tasks();
    assert!(tasks.len() >= 30, "{tasks:?}");
    for (family, path) in &tasks {
        let config = SpecialistConfig::from_file(path, Some(&DATA.map)).unwrap();
        assert!(!config.items.boomerang, "{family}@d3first: items.boomerang");
        assert!(config.items.fixed_disabled_kinds().contains(&ActionKind::Boomerang), "{family}@d3first");
        // As a chain plays it with a network trained on the task (the masks are the route task's).
        let chained = DATA.chain_specialist(family, "d3first", true).unwrap();
        assert!(!chained.items.boomerang, "{family}@d3first chained");
    }
}

#[test]
fn arm_u_fixes_are_the_teachers_own() {
    assert_eq!(task("goriya").reward.key_waste, 1.5, "goriya: KeyWaste's 7x1b N door");
    assert_eq!(task("wizzrobe").reward.left_drop_penalty, 3.0, "wizzrobe: 6x78's bombs left");
    for (family, path) in d3first_tasks().iter().filter(|(f, _)| f != "goriya") {
        let config = SpecialistConfig::from_file(path, Some(&DATA.map)).unwrap();
        assert_eq!(config.reward.key_waste, 0.0, "{family}: the key price is goriya's alone");
    }
    // The other Wizzrobe-free tasks keep what they had (boss-manhandla's own 3.0, round 25).
    assert_eq!(task("boss-manhandla").reward.left_drop_penalty, 3.0);
    assert_eq!(task("darknut").reward.left_drop_penalty, 0.0);
}

#[test]
fn the_peahat_rooms_are_ow_peahats() {
    let (r27, r28) = (MapLocation::new(0, 0x27, false), MapLocation::new(0, 0x28, false));
    let peahat = task("ow-peahat");
    let zora = task("ow-zora");
    for room in [r27, r28] {
        assert!(peahat.rooms.contains(&room), "ow-peahat@d3first: {room}");
        assert!(!zora.rooms.contains(&room), "ow-zora@d3first: {room}");
    }
    assert!(peahat.start_states.iter().any(|s| s.starts_with("0_27")) && peahat.start_states.iter().any(|s| s.starts_with("0_28")));
    assert!(!zora.start_states.iter().any(|s| s.starts_with("0_27") || s.starts_with("0_28")));
    for step in &DATA.map.routes["d3first"] {
        if [r27, r28].contains(&step.location()) {
            assert_eq!(step.specialist.as_deref(), Some("ow-peahat"), "d3first step {}", step.location());
        }
    }
}

/// An env on a `d3first` task from `start`, randomization off; `boomerang` the task's switch.
fn env(nes: ZCore, family: &str, start: &str, boomerang: bool) -> Env {
    let mut config = task(family);
    config.ram_randomization = RamRandomization::default();
    config.items.boomerang = boomerang;
    let opts = EnvOptions { start_state: Some(start.to_owned()), ..Default::default() };
    let mut env = SpecialistEnv::new(Arc::new(config), DATA.clone(), nes, TfzStore::new(), opts).unwrap();
    env.reset(Some(0), None).unwrap();
    env
}

fn selected(env: &Env) -> i32 {
    env.session().state().var(Var::SelectedItem)
}

fn holds(env: &Env, slot: u8) -> bool {
    let state = env.session().state();
    zelda::submenu::holds(|addr| state.peek(addr), slot)
}

/// What the game would put on B in `env`'s state if Link held no boomerang.
fn without_boomerang(env: &Env) -> i32 {
    let state = env.session().state();
    i32::from(zelda::submenu::without_boomerang(|addr| state.peek(addr)))
}

/// Writes `pokes` (test setup: RAM by CPU address) and plays a WAIT, after which the env has set the selection rule.
fn wait_after(env: &mut Env, pokes: &[(u16, u8)]) {
    for &(addr, value) in pokes {
        zelda::Nes::poke(env.session_mut().nes_mut(), addr, value);
    }
    env.step(Action::parse("WAIT 4").unwrap()).unwrap();
}

/// Dungeon 5's Digdogger room from E: Link holds the boomerang, bombs and other B items. With the task's BOOMERANG
/// off, wherever the game leaves the boomerang on B, B holds what the game would hold without a boomerang (the
/// highest B item its backward search finds; the bombs where they are the only other one, so BOMB needs no item
/// screen), and the boomerang stays only while Link holds nothing else; with BOOMERANG on, B stays as the game left
/// it. The selection is not observed (`ported_observation.rs`), so nothing else changes.
#[test]
fn the_boomerang_is_never_left_on_b() {
    let Some(nes) = open_core() else { return };
    const START: &str = "d3first_5_24e_0";
    const SELECTED: u16 = 0x656;
    const BOMBS: u16 = 0x658;
    // asm:InvItems slots 2-8 (arrow to rod) and the letter ($657 + $0F).
    const OTHERS: [u16; 8] = [0x659, 0x65A, 0x65B, 0x65C, 0x65D, 0x65E, 0x65F, 0x666];
    let mut on = env(nes, "boss-digdogger", START, true);
    assert!(holds(&on, 0) && holds(&on, 1), "{START}: the boomerang and bombs held");
    wait_after(&mut on, &[(SELECTED, 0)]);
    assert_eq!(selected(&on), 0, "BOOMERANG on: B as the game left it");
    let mut off = env(on.into_parts().0.into_nes(), "boss-digdogger", START, false);
    wait_after(&mut off, &[(SELECTED, 0)]);
    let expected = without_boomerang(&off);
    assert_ne!(expected, 0, "bombs held");
    assert_eq!(selected(&off), expected, "BOOMERANG off: the game's choice without the boomerang");
    assert!(off.session().mask().directions(ActionKind::Boomerang).is_empty(), "BOOMERANG masked");
    assert!(off.mask_rules().contains(&(ActionKind::Boomerang, "items")), "{:?}", off.mask_rules());
    // The bombs the only other B item: they take the boomerang's place, and BOMB needs no item screen.
    let stripped: Vec<(u16, u8)> = OTHERS.iter().map(|&a| (a, 0)).chain([(SELECTED, 0)]).collect();
    wait_after(&mut off, &stripped);
    assert_eq!(selected(&off), 1, "the bombs in the boomerang's place");
    assert!(!zelda::submenu::needs_selection(off.session().state(), ActionKind::Bomb), "BOMB needs no item screen");
    // The empty bag: the game's own repair puts the boomerang on B (nothing else held), where it stays...
    wait_after(&mut off, &[(BOMBS, 0)]);
    assert_eq!(selected(&off), 0, "nothing else held: B as the game left it");
    // ... until Link holds another B item again (bombs picked up): then the bombs, with no trip.
    wait_after(&mut off, &[(BOMBS, 3)]);
    assert_eq!(selected(&off), 1, "bombs again: B off the boomerang");
    assert!(!zelda::submenu::needs_selection(off.session().state(), ActionKind::Bomb));
}

/// A chain on `d3first` from Dungeon 5's Digdogger room with the boomerang on B, every family playing its trained
/// task (BOOMERANG off): each write that takes it off B is counted in the room's record (`b_slot_writes`, in the
/// record's JSON too), and none is counted among the cheated items; a chain of the bare tasks (BOOMERANG on) writes
/// and counts nothing.
#[test]
fn a_chain_records_each_b_slot_write() {
    let Some(nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut source = common::read_state_file(&common::state_path("d3first_5_24e_0")).unwrap();
    source.machine.poke(0x656, 0); // test setup: the boomerang on B, as the game leaves it
    let path = dir.path().join("d3first_5_24e_0.state");
    TfzStore::new().save(&path, &source).unwrap();
    let chain = |nes: ZCore, trained: bool| {
        let route = Route::load(&DATA.map, &DATA.states_dir, "d3first", None, Some(path.to_str().unwrap())).unwrap();
        let mut c = ChainEnv::new(DATA.clone(), nes, TfzStore::new(), route);
        for family in DATA.specialists.keys() {
            c.configs.insert(family.clone(), DATA.chain_specialist(family, "d3first", trained).unwrap());
        }
        let ChainStatus::Act { .. } = c.reset(Some(0), &mut ChaCha8Rng::seed_from_u64(0)).unwrap() else {
            panic!("the run ended at reset")
        };
        c
    };
    let record = |c: &ChainEnv<ZCore, TfzStore>| c.result().unwrap().rooms.last().unwrap().clone();
    let on = chain(nes, false);
    assert_eq!((record(&on).b_slot_writes, on.session().state().var(Var::SelectedItem)), (0, 0), "BOOMERANG on");
    let mut off = chain(on.into_parts().0.into_nes(), true);
    assert_eq!(record(&off).b_slot_writes, 1, "the reset's write, counted in the room entered");
    assert_ne!(off.session().state().var(Var::SelectedItem), 0);
    off.session_mut().apply_ram(&[(Var::SelectedItem, 0)]);
    let ChainStatus::Act { .. } = off.step(Action::parse("WAIT 4").unwrap()).unwrap() else { panic!("ended") };
    let visit = record(&off);
    assert_eq!(visit.b_slot_writes, 2, "a second write");
    assert_eq!(visit.to_json()["b_slot_writes"], serde_json::json!(2));
    assert_eq!(visit.cheated, Default::default(), "no write is a cheat");
}

//! 2.0.5.0, the no-boomerang run (the owner, Dec 8: "try a run where the only thing we do is remove the boomerang";
//! backlog "A run with the boomerang removed"), and 2.0.4.0's PPO fixes carried into the fresh generation's tasks:
//! - every `d3first` task, as trained and as chained, masks BOOMERANG (`_generation.yaml`'s `items: {boomerang:
//!   false}`; no task turns it back on);
//! - with it off, BOOMERANG is masked and B stays where the game left it (the env writes no selection);
//! - the generation's `key_waste` 5.0 (2.0.5.0, every task) and the Wizzrobes' `left_drop_penalty` 3.0 (arm U's
//!   overlay) are the tasks' own;
//!   0x27 and 0x28 are ow-peahat's (the owner, Dec 10).
//!
//! The session tests are skipped without the ROM.

mod common;

use common::{TfzStore, ZCore, open_core};
use env::config::{GameData, RamRandomization, SpecialistConfig};
use env::specialist_env::{EnvOptions, SpecialistEnv};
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
    assert_eq!(task("wizzrobe").reward.left_drop_penalty, 3.0, "wizzrobe: 6x78's bombs left");
    for (family, path) in d3first_tasks().iter() {
        let config = SpecialistConfig::from_file(path, Some(&DATA.map)).unwrap();
        assert_eq!(config.reward.key_waste, 5.0, "{family}: the generation's key price");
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

/// An env on a `d3first` task from `start`, randomization off, BOOMERANG off.
fn env(nes: ZCore, family: &str, start: &str) -> Env {
    let mut config = task(family);
    config.ram_randomization = RamRandomization::default();
    config.items.boomerang = false;
    let opts = EnvOptions { start_state: Some(start.to_owned()), ..Default::default() };
    let mut env = SpecialistEnv::new(Arc::new(config), DATA.clone(), nes, TfzStore::new(), opts).unwrap();
    env.reset(Some(0), None).unwrap();
    env
}

/// Dungeon 5's Digdogger room from E with the wooden boomerang held and on B (test setup: asm:InvBoomerang 1,
/// asm:SelectedItemSlot 0, bombs held): with the task's BOOMERANG off it is masked by the `items` rule, and after a
/// WAIT B is where the game left it (the env writes no selection).
#[test]
fn boomerang_off_masks_it_and_leaves_b_alone() {
    let Some(nes) = open_core() else { return };
    const SELECTED: u16 = 0x656;
    const BOMBS: u16 = 0x658;
    const WOODEN_BOOMERANG: u16 = 0x674;
    let mut off = env(nes, "boss-digdogger", "d3first_5_24e_0");
    for (addr, value) in [(WOODEN_BOOMERANG, 1), (BOMBS, 4), (SELECTED, 0)] {
        zelda::Nes::poke(off.session_mut().nes_mut(), addr, value);
    }
    off.step(Action::parse("WAIT 4").unwrap()).unwrap();
    assert_eq!(off.session().state().var(Var::SelectedItem), 0, "B as the game left it");
    assert!(off.session().mask().directions(ActionKind::Boomerang).is_empty(), "BOOMERANG masked");
    assert!(off.mask_rules().contains(&(ActionKind::Boomerang, "items")), "{:?}", off.mask_rules());
}

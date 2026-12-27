//! A chain that crosses the magic rod: `reward.swing_damage_with_rod` chooses a room's pay as Link comes in, so the rod's own
//! cellar keeps the settled pay to its end and the room above it is paid by damage, its session counting so too.

mod common;

use common::{decode_state, encode_state, rom, state_path, states_dir};
use env::chain::{ChainEnv, ChainStatus, Route};
use env::{EnvError, StateStore};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use std::path::Path;
use std::sync::Arc;
use zcore::{MachineState, ZCore};
use zelda::{Action, SessionSnapshot, Var};

/// The start states of the repo.
struct Files;

impl StateStore<MachineState> for Files {
    fn load(&self, name: &str) -> Result<SessionSnapshot<MachineState>, EnvError> {
        decode_state(&std::fs::read(state_path(name)).map_err(|e| EnvError::State(format!("{name}: {e}")))?)
    }

    fn save(&self, path: &Path, snapshot: &SessionSnapshot<MachineState>) -> Result<(), EnvError> {
        std::fs::write(path, encode_state(snapshot)?).map_err(|e| EnvError::State(e.to_string()))
    }

    fn power_on(&self) -> Result<MachineState, EnvError> {
        Err(EnvError::State("no game starts from power on here".into()))
    }
}

/// The way through an item cellar: down the left ladder, along the floor, up the right one, over to the item; and back
/// (`tests/test_rod_and_book.py`'s `way` and `length`).
fn way(x: i32, y: i32, held: bool) -> String {
    let d = if !held && x < 64 && y < 189 {
        "S"
    } else if !held && y <= 141 {
        "W"
    } else if held && (y >= 189 || x < 64) {
        if x > 51 { "W" } else if x < 45 { "E" } else { "N" }
    } else if !(173..=179).contains(&x) {
        if x < 176 { "E" } else { "W" }
    } else if held {
        "S"
    } else {
        "N"
    };
    let near = (x - 176).abs().min((x - 48).abs()) < 16;
    format!("MOVE {d} {}", if near && (d == "E" || d == "W") { 4 } else { 8 })
}

#[test]
fn the_pay_changes_in_the_first_room_he_enters_with_the_rod() {
    let Some(rom) = rom() else { return };
    let data = common::game_data();
    let route = Route::load(&data.map, &states_dir(), "hundred", None, Some("hundred_6_75cave_0")).unwrap();
    let mut chain = ChainEnv::new(data.clone(), ZCore::power_on(rom), Files, route);
    for family in data.families.keys() {
        if let Ok(config) = data.chain_specialist(family, "hundred", true) {
            // No task has this pay since trial T7: it is named here.
            let mut config = (*config).clone();
            config.reward.swing_damage = 0.0625;
            config.reward.burn_in_reach = Some(1.0);
            config.reward.swing_damage_with_rod = true;
            chain.configs.insert(family.clone(), Arc::new(config));
        }
    }
    chain.set_rewards(true);
    let mut status = chain.reset(Some(1), &mut ChaCha8Rng::seed_from_u64(1)).unwrap();
    let mut with_the_rod_below = false;
    for _ in 0..600 {
        let ChainStatus::Act { .. } = status else { panic!("the run ended: {:?}", chain.result().map(|r| &r.reason)) };
        let state = chain.session().state().clone();
        let held = state.var(Var::MagicRod) != 0;
        if !state.full_location().in_cave {
            assert!(held && with_the_rod_below, "out of the cellar without the rod");
            assert!(chain.session().counts_by_damage(), "the room above is paid by damage");
            return;
        }
        assert!(!chain.session().counts_by_damage(), "the cellar keeps the pay he came in on");
        with_the_rod_below |= held;
        let (x, y) = (state.link.position.x, state.link.position.y);
        let step = way(x, y, held);
        let facing = step.split(' ').nth(1).unwrap();
        // A Keese in the way is swung at, else waited for.
        let choices = [step.clone(), format!("SWORD {facing}"), format!("WAIT {facing} 8"), "WAIT 8".to_owned()];
        let action = choices
            .iter()
            .filter_map(|text| Action::parse(text).ok())
            .find(|a| chain.session().mask().is_allowed(a))
            .expect("something to do");
        status = chain.step(action).unwrap();
    }
    panic!("he never came out of the cellar");
}

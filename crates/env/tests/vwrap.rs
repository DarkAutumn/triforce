//! The observation over the status bar (the vertical wrap: `crates/zelda/tests/vwrap.rs`, zelda-asm/docs/mechanics.md
//! "The vertical wrap and the status bar"): through the owner's stretch 0x6b -> 0x6c -> 0x6d, played by the `target`
//! block alone (its first step, a skip where the search jumps), every observation is valid, the target is reached
//! from every decision, and the potential (PBRS) the reward reads is Link's distance on the band.
//!
//! SETUP (RAM writes): Link is put into 0x6b from `d3first_0_6dn_0` by `RoomId` (as the zelda test), the monsters
//! removed every decision. The map is the bundled game.yaml with a test routes.yaml naming `hundred`.

mod common;

use common::{ZCore, assert_obs_valid, load_named_state, open_core};
use env::config::RewardConfig;
use env::critic::potential;
use env::objective::target_wavefront;
use env::observation::ObservationBuilder;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::game_map::{GAME_YAML, ROUTES_YAML};
use zelda::objectives::GameCompletion;
use zelda::room::in_band;
use zelda::{Action, ActionKind, Direction, GameMap, LoadOptions, MapLocation, Session};

const HUNDRED: &str = "
hundred:
  states: hundred
  steps:
  - {level: 0, room: '0x6b', specialist: ow-moblin, entry: S, exit: E}
  - {level: 0, room: '0x6c', specialist: ow-moblin, entry: W, exit: E}
  - {level: 0, room: '0x6d', specialist: ow-moblin, entry: W, exit: cave, clear: false}
  - {level: 8, room: '0x7e', specialist: stalfos-keese-gel, entry: S, exit: N, clear: true}
";
const OBJ_TYPE: u16 = 0x34F;
const ROOM_ID: u16 = 0xEB;
const DIRECTIONS: [Direction; 4] = [Direction::N, Direction::S, Direction::W, Direction::E];

fn ow(room: u8) -> MapLocation {
    MapLocation::new(0, room, false)
}

fn clear_monsters(s: &mut Session<ZCore>) {
    for slot in 1..=11u16 {
        let kind = s.state().ram()[(OBJ_TYPE + slot) as usize];
        if !(0x61..=0x65).contains(&kind) {
            s.nes_mut().poke(OBJ_TYPE + slot, 0);
        }
    }
    s.apply_ram(&[]);
}

fn until(s: &mut Session<ZCore>, buttons: u8, done: impl Fn(&Session<ZCore>) -> bool) {
    for _ in 0..400 {
        if done(s) {
            return;
        }
        s.press(buttons, 1);
    }
    panic!("never got there");
}

#[test]
fn the_target_block_leads_link_through_the_band() {
    let Some(core) = open_core() else { return };
    let map = Arc::new(GameMap::from_yaml(GAME_YAML, &format!("{ROUTES_YAML}\n{HUNDRED}")).unwrap()).route_map("hundred");
    let mut s = Session::new(core, map.clone());
    s.set_clips(true);
    s.load(&load_named_state("d3first_0_6dn_0").unwrap(), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0))
        .unwrap();
    until(&mut s, 0, |s| s.state().mode() == 5);
    s.nes_mut().poke(ROOM_ID, 0x7B);
    s.apply_ram(&[]);
    until(&mut s, zelda::executor::buttons::UP, |s| s.state().mode() != 5);
    until(&mut s, 0, |s| s.state().mode() == 5);
    assert_eq!(s.state().full_location(), ow(0x6b));
    let mut gc = GameCompletion::new(map.clone(), "hundred", Some(0)).unwrap();
    gc.set_clips(true);
    let reward = RewardConfig::default();
    let mut builder = ObservationBuilder::new(true, true);
    let (mut prev, mut band_decisions, mut rooms) = (None, 0, vec![ow(0x6b)]);
    for _ in 0..600 {
        clear_monsters(&mut s);
        let state = s.state().clone();
        if state.full_location() == ow(0x6d) && state.mode() == 5 && !in_band(state.link.position.y) {
            break;
        }
        if prev.as_ref().is_some_and(|p: &Arc<zelda::GameView>| p.full_location() != state.full_location()) {
            rooms.push(state.full_location());
        }
        let objective = gc.objectives(prev.as_deref(), &state);
        prev = Some(state.clone());
        if state.mode() != 5 {
            s.act(Action::parse("WAIT 4").unwrap()).unwrap();
            continue;
        }
        let wavefront = target_wavefront(&objective, &state, &reward).expect("a wavefront");
        let obs = builder.reset(&state, &objective, Some(&wavefront), s.mask());
        assert_obs_valid(&obs, s.mask());
        let here = state.path_tile();
        let distance = wavefront.get(here).unwrap_or_else(|| panic!("off the wavefront at {here:?}"));
        assert_eq!(potential(&state, Some(&wavefront)), Some(-f64::from(distance) / env::critic::PBRS_SCALE));
        band_decisions += usize::from(in_band(state.link.position.y));
        let target = obs.target;
        let first = (0..4).find(|&i| target[i] == 1.0).unwrap_or_else(|| panic!("no step at {here:?}: {target:?}"));
        let d = DIRECTIONS[first];
        // Walking E along 0x6b's band to its exit over the status bar, the target lies on Link's own row (dy: the
        // 5 pixels between a tile's top and Link's Y), E of him.
        if in_band(state.link.position.y) && state.location() == 0x6b && target[5] != 0.0 {
            assert!(target[5] > 0.0 && target[6].abs() < 0.05, "band target offset {target:?} at {here:?}");
        }
        let jump = wavefront
            .jumps_from(here)
            .any(|j| j.direction == d && wavefront.get(j.to).is_some_and(|to| to + j.cost <= distance));
        let walk = wavefront.get(wavefront.step(here, d)).is_some_and(|to| to < distance);
        let action = if jump && !walk {
            Action::new(ActionKind::Clip, d, 0).unwrap()
        } else {
            Action::new(ActionKind::Move, d, 8).unwrap()
        };
        assert!(s.mask().is_allowed(&action), "{action:?} masked at {here:?}");
        s.act(action).unwrap();
    }
    let state = s.state();
    assert_eq!(rooms, [ow(0x6b), ow(0x6c), ow(0x6d)]);
    assert!(state.full_location() == ow(0x6d) && !in_band(state.link.position.y), "ended at {:?}", state.link.position);
    assert!(band_decisions > 20, "{band_decisions} decisions over the status bar");
}

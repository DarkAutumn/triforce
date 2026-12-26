//! 2.0.2.0 (the owner, Nov 28: "I want to stop editing memory to 'prime' bombs"; decisions 2026-11-28): a wall that
//! needs a bomb Link doesn't have gets none written into the bag up front; BOMB is offered with an empty bag only
//! where a bomb is required to progress (`zelda::cheats::bomb_required`: the route's wall while it is the objective's
//! target, `env::objective::wall_is_next`), the mask naming it `on-demand`, and choosing it writes the one bomb in
//! and plays it: one cheated bomb, nothing ever taken back. Played in chains from `d3first` states with an empty bag,
//! at every decision. The weapon rooms (Dodongo's 2:0x0e, Manhandla's 3:0x4d) offer theirs while the boss lives:
//! `boss_bombs.rs`. Skipped without the ROM.
//!
//! SETUP (RAM writes): the bag emptied on the start state; in 3:0x5b's last pass the Darknuts removed and the room's
//! treasure marked taken (the fight and the treasure done), Link's hearts refilled, Link put on the wall's bomb spot.

mod common;

use common::{TfzStore, ZCore, open_core};
use env::StateStore;
use env::chain::{ChainEnv, ChainStatus, Route};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use zelda::cheats::CheatItem;
use zelda::objectives::{ObjectiveKind, Role};
use zelda::{Action, ActionKind, Direction, MapLocation, Nes, Var};

type C = ChainEnv<ZCore, TfzStore>;

const BOMBS: u16 = 0x658;
const OBJ_TYPE: u16 = 0x34F;
const FLAG_ITEM_TAKEN: u8 = 0x10;

/// A chain on `d3first` from `state` with the bag emptied.
fn empty_bag(nes: ZCore, dir: &std::path::Path, state: &str) -> C {
    let data = common::game_data();
    let mut source = common::read_state_file(&common::state_path(state)).unwrap();
    source.machine.poke(BOMBS, 0);
    let path = dir.join(format!("{state}.state"));
    TfzStore::new().save(&path, &source).unwrap();
    let route = Route::load(&data.map, &data.states_dir, "d3first", None, Some(path.to_str().unwrap())).unwrap();
    let mut c = ChainEnv::new(data, nes, TfzStore::new(), route);
    let ChainStatus::Act { .. } = c.reset(Some(0), &mut ChaCha8Rng::seed_from_u64(0)).unwrap() else {
        panic!("{state}: the run ended at reset")
    };
    c
}

/// The rule at the current decision: the bag empty, nothing granted, BOMB offered on demand exactly while the wall
/// is the objective's target, and offered at all only then.
fn check(c: &C, what: &str) -> bool {
    let state = c.session().state();
    let objective = c.objective().unwrap();
    let next = env::objective::wall_is_next(objective, state, c.acting_reward().unwrap());
    assert_eq!(state.bombs(), 0, "{what}: nothing written up front ({:?})", objective.kind);
    assert_eq!(c.context().1.room.bombs, 0, "{what}: nothing granted");
    let on_demand = c.mask_rules().contains(&(ActionKind::Bomb, "on-demand"));
    assert_eq!(on_demand, next, "{what}: BOMB on demand exactly while the wall is next ({:?})", objective.kind);
    if !next {
        assert!(c.session().mask().directions(ActionKind::Bomb).is_empty(), "{what}: BOMB at zero bombs off the wall");
    }
    next
}

/// WAITs in place, the rule checked at every decision; whether the wall was ever next.
fn wait_and_check(c: &mut C, steps: usize, what: &str) -> bool {
    let mut seen = check(c, what);
    for _ in 0..steps {
        let wait = Action::parse("WAIT 4").unwrap();
        if !matches!(c.step(wait).unwrap(), ChainStatus::Act { .. }) {
            break;
        }
        let tidy = c.session().state().health() < c.session().state().max_health() as f64;
        if tidy {
            let hc = c.session().state().hearts_and_containers();
            c.session_mut().apply_ram(&[(Var::HeartsAndContainers, (hc & 0xF0) | (hc >> 4))]);
        }
        seen |= check(c, what);
    }
    seen
}

/// Link on the spot the wall `d` of his room is bombed from, facing it, then a WAIT for the masks; the BOMB `d` to lay
/// there, which must be on offer.
fn stand_at_the_wall(c: &mut C, d: Direction, what: &str) -> Action {
    // The spot the objective sends Link to (`zelda::objectives::bomb_spot`): 16 pixels in from the wall's hotspot.
    let hotspot = zelda::game::BombWall::hotspot(d);
    let (dx, dy) = match d {
        Direction::N => (0, 16),
        Direction::S => (0, -16),
        Direction::W => (16, 0),
        _ => (-16, 0),
    };
    let (x, y) = (u8::try_from(hotspot.x + dx).unwrap(), u8::try_from(hotspot.y + dy).unwrap());
    c.session_mut().apply_ram(&[(Var::LinkX, x), (Var::LinkY, y)]);
    let ChainStatus::Act { .. } = c.step(Action::parse("WAIT 4").unwrap()).unwrap() else { panic!("{what}: ended") };
    let bomb = Action::new(ActionKind::Bomb, d, 0).unwrap();
    assert!(c.session().mask().is_allowed(&bomb), "{what}: BOMB {d:?} on demand at the wall: {}", c.session().mask());
    bomb
}

/// BOMB `d` laid at the wall ([`stand_at_the_wall`]): the bomb written in, selected on B and spent at once, one cheated
/// bomb, the bag empty, nothing returned.
/// The empty bag has taken bombs off B, and the cheated bomb needs no trip to the item screen (the owner, Dec 8): a
/// trial of it plays fewer frames than the item screen's scroll in alone and leaves B as it found it; so does the
/// BOMB itself.
fn bomb_the_wall(c: &mut C, d: Direction, what: &str) {
    let bomb = stand_at_the_wall(c, d, what);
    // The item screen scrolls in for 64 frames before it takes any input (`zelda::submenu`).
    const MENU_OPENING: u32 = 64;
    let selected = c.session().state().var(Var::SelectedItem);
    assert_ne!(selected, 1, "{what}: the empty bag took bombs off B");
    let trial = c.session_mut().trial(bomb, None, 0).unwrap();
    assert!(trial.frames < MENU_OPENING, "{what}: the trial went through the item screen ({} frames)", trial.frames);
    assert_eq!(c.session().state().var(Var::SelectedItem), selected, "{what}: B as it was after the trial");
    assert_eq!(c.session().nes().peek(Var::SelectedItem.addr()), selected as u8, "{what}: B in RAM after the trial");
    let start = c.session().frame();
    let ChainStatus::Act { .. } = c.step(bomb).unwrap() else { panic!("{what}: ended") };
    let frames = c.session().frame() - start;
    assert!(frames < u64::from(MENU_OPENING), "{what}: BOMB went through the item screen ({frames} frames)");
    assert_eq!((c.cheated()[CheatItem::Bombs], c.session().state().bombs()), (1, 0), "{what}: one cheated bomb, laid");
    assert_eq!(c.context().1.room.bombs, 0, "{what}: nothing outstanding");
}

/// The bomb walls the objective targets now, by direction (a fixed expectation beside `check`, which compares the
/// mask with `wall_is_next`, the env's own function).
fn wall_targets(c: &C) -> Vec<Direction> {
    let labels = &c.objective().unwrap().labels;
    labels.iter().filter_map(|(_, role)| if let Role::BombWall { direction, .. } = role { Some(*direction) } else { None }).collect()
}

/// A wall room the route enters for something else first: no bomb and no BOMB while the objective is the cellar's
/// stairs (7:0x1a with the red candle still to take) or the N exit (3:0x5b's first pass, crossed for one Darknut's
/// bombs). Fixed: the objective targets no bomb wall there.
#[test]
fn no_bomb_while_the_objective_is_elsewhere() {
    let Some(mut nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    for (state, room) in [("d3first_7_1aw_0", MapLocation::new(7, 0x1a, false)), ("d3first_3_5bs_0", MapLocation::new(3, 0x5b, false))] {
        let c0 = empty_bag(nes, dir.path(), state);
        assert!(zelda::cheats::bomb_opens(c0.session().game_map(), room), "{state}: its bomb opens a wall");
        let mut c = c0;
        assert_eq!(c.session().state().full_location(), room);
        assert!(wall_targets(&c).is_empty(), "{state}: no bomb wall is a target");
        assert!(!wait_and_check(&mut c, 30, state), "{state}: the wall was never the objective");
        assert_eq!(c.cheated()[CheatItem::Bombs], 0);
        nes = c.into_parts().0.into_nes();
    }
}

/// The wall is the objective at once (7:0x1a out of the candle's cellar, E through its bomb wall): BOMB is offered
/// on demand from the first decision, at the wall only, and laid there it is one cheated bomb. Fixed: the target is
/// the E bomb wall and BOMB is on demand there.
#[test]
fn the_wall_bomb_comes_on_demand_when_the_wall_is_next() {
    let Some(nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut c = empty_bag(nes, dir.path(), "d3first_7_1ac_0");
    assert_eq!(wall_targets(&c), [Direction::E], "the E wall is the target from the cellar");
    assert!(c.mask_rules().contains(&(ActionKind::Bomb, "on-demand")), "{:?}", c.mask_rules());
    assert!(check(&c, "7:0x1a from the cellar"), "the E wall is the objective on entering");
    wait_and_check(&mut c, 10, "7:0x1a from the cellar");
    bomb_the_wall(&mut c, Direction::E, "7:0x1a from the cellar");
}

/// `ChainEnv::stop_on_cheat`: the same decisions with it off and on. Off, the cheated bomb is counted and the run goes
/// on; on, the run ends on that very action, with the counts, steps and frames the other has there, `cheated` its last
/// room's outcome and the item, room, step and frame in its reason. A bomb on offer and not laid stops nothing.
#[test]
fn a_run_can_stop_at_its_first_cheated_item() {
    let Some(mut nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut runs = Vec::new();
    for stop in [false, true] {
        let mut c = empty_bag(nes, dir.path(), "d3first_7_1ac_0");
        c.stop_on_cheat = stop;
        let what = format!("stop_on_cheat {stop}");
        assert!(wait_and_check(&mut c, 10, &what), "{what}: a bomb on offer");
        let bomb = stand_at_the_wall(&mut c, Direction::E, &what);
        let ended = matches!(c.step(bomb).unwrap(), ChainStatus::Done(_));
        assert_eq!(ended, stop, "{what}");
        runs.push(c.result().unwrap().clone());
        nes = c.into_parts().0.into_nes();
    }
    let [on, stopped] = &runs[..] else { unreachable!() };
    let (room, last) = (&on.rooms[0], &stopped.rooms[0]);
    assert_eq!((on.result.as_str(), room.outcome.as_str()), ("in-progress", "in-progress"));
    assert_eq!((stopped.result.as_str(), last.outcome.as_str()), ("failure", "cheated"));
    let step = last.step.expect("on the route");
    assert_eq!(
        stopped.reason,
        format!("cheated: 1 bombs in (level 7, room 0x1a), route step {step}, frame {}", stopped.frames)
    );
    assert_eq!((on.steps, on.frames, room.step), (stopped.steps, stopped.frames, last.step));
    assert_eq!((room.cheated, last.cheated.bombs, last.bombs_out), (last.cheated, 1, 0));
}

/// 3:0x5b's last pass (W -> E) with an empty bag: no BOMB during the fight for the room's bombs; with the fight and
/// the treasure done (SETUP) the E wall is next and BOMB comes on demand.
#[test]
fn the_last_pass_of_0x5b_gets_its_bomb_after_the_fight() {
    let Some(nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut c = empty_bag(nes, dir.path(), "d3first_3_5bw_0");
    for _ in 0..10 {
        c.step(Action::parse("WAIT 4").unwrap()).unwrap();
        if c.objective().unwrap().kind == ObjectiveKind::Fight {
            break;
        }
    }
    assert_eq!(c.objective().unwrap().kind, ObjectiveKind::Fight, "the last pass fights for the room's bombs");
    assert!(!wait_and_check(&mut c, 5, "0x5b's fight"), "no bomb during the fight");
    let state = c.session().state().clone();
    let flags = zelda::room_state::room_flags_addr(state.ram(), 0x5b).expect("the level's room flags");
    let s = c.session_mut();
    for slot in 1..=11u16 {
        if state.ram()[(OBJ_TYPE + slot) as usize] == zelda::enums::enemy::RED_DARKNUT {
            Nes::poke(s.nes_mut(), OBJ_TYPE + slot, 0);
        }
    }
    Nes::poke(s.nes_mut(), flags as u16, state.ram()[flags] | FLAG_ITEM_TAKEN);
    s.apply_ram(&[]);
    assert!(wait_and_check(&mut c, 10, "0x5b, the fight and treasure done"), "the E wall became the objective");
}

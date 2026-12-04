//! 2.0.3.0's route rules (the owner, Dec 4; docs/decisions.md "2026-12-04 — 2.0.3.0's change document"), judged on
//! the route's start states' RAM images through `GameCompletion` (`d3first`):
//! - the carrier targets end with the step's goal (5:0x65 eastbound: only the exit once the bombs are taken) and none
//!   on 6:0x2c's crossing (`carriers: false`);
//! - BOMB as a weapon needs two bomb-worthy monsters alive in 4:0x31 and 4:0x32 (`bomb_rules: {min_enemies}`);
//! - RECORDER held in 7:0x1c until Link is within a bomb's reach of the big Digdogger (the step's `recorder: near`).
//!
//! Skipped without the ROM.

mod common;

use common::{load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::enums::{Direction, enemy};
use zelda::game::GameView;
use zelda::objectives::{FLAG_ITEM_TAKEN, GameCompletion, Objective, ObjectiveKind, Role};
use zelda::tables::RAM_SIZE;
use zelda::{Action, GameMap, LoadOptions, MapLocation, Session, Var};

const ROUTE: &str = "d3first";

type Ram = Box<[u8; RAM_SIZE]>;

fn loc(level: u8, room: u8) -> MapLocation {
    MapLocation::new(level, room, false)
}

/// The RAM image of a named state after `waits` plain WAIT 16s (the room's monsters out of their clouds).
fn image(name: &str, waits: usize) -> Option<Ram> {
    let nes = open_core()?;
    let mut s = Session::new(nes, Arc::new(GameMap::builtin()));
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    for _ in 0..waits {
        s.act(Action::parse("WAIT 16").unwrap()).unwrap();
    }
    Some(Box::new(*s.state().ram()))
}

fn view(map: &Arc<GameMap>, ram: &[u8; RAM_SIZE]) -> GameView {
    GameView::new(ram, 0, false, map.clone())
}

fn set(ram: &mut [u8; RAM_SIZE], var: Var, value: u8) {
    ram[var.addr() as usize] = value;
}

/// The d3first step in `room` entered from `entry`.
fn step_at(map: &GameMap, room: MapLocation, entry: &str) -> usize {
    map.routes[ROUTE]
        .iter()
        .position(|s| s.location() == room && s.entry == entry)
        .unwrap_or_else(|| panic!("{room} from {entry} is a d3first step"))
}

fn completion(map: &Arc<GameMap>, room: MapLocation, entry: &str) -> GameCompletion {
    GameCompletion::new(map.clone(), ROUTE, Some(step_at(map, room, entry))).unwrap()
}

/// The drop cycle at 0 (a Gibdo's or a Red Wizzrobe's death reads the bombs column, asm:Drop_SetUpItem) and Link's
/// own bombs `bombs` of a bag of 8: the carrier window is open while a carrier lives.
fn carrier_window(ram: &mut [u8; RAM_SIZE], bombs: u8) {
    set(ram, Var::WorldKillCycle, 0);
    set(ram, Var::HelpDropCount, 0);
    set(ram, Var::BombMax, 8);
    set(ram, Var::Bombs, bombs);
}

/// The room's treasure taken: the item-taken flag of `room` (asm:Item_TryTake) and no treasure lying.
fn take_treasure(ram: &mut [u8; RAM_SIZE], room: u8) {
    let at = zelda::room_state::room_flags_addr(ram, room).expect("the level's room flags");
    ram[at] |= FLAG_ITEM_TAKEN;
    set(ram, Var::TreasureFlag, 0xFF);
}

fn exits_only(objective: &Objective, d: Direction, what: &str) {
    assert_eq!(objective.kind, ObjectiveKind::Move, "{what}");
    assert!(objective.carriers().is_empty(), "{what}: no carrier is a target");
    assert!(!objective.labels.is_empty(), "{what}: the exit is a target");
    assert!(objective.labels.iter().all(|(_, r)| *r == Role::Exit(d)), "{what}: only exit {d:?}: {:?}", objective.labels);
    let exits: std::collections::BTreeSet<_> = objective.labels.iter().map(|(t, _)| *t).collect();
    assert_eq!(objective.pbrs_targets, exits, "{what}: PBRS leads to the exit alone");
}

fn gibdos(state: &GameView) -> usize {
    state.enemies.iter().filter(|e| e.id == enemy::GIBDO).count()
}

/// The owner, Dec 4 (5:0x65, Fort Gibdo, second pass W -> E): "Once the bombs are grabbed from the gibdo, the ONLY
/// reward shape should be heading to the exit". The E pass wants the room's bombs (2 in, under the floor of 8); once
/// they are taken in this visit (the room's item-taken flag set since the entry, his own bombs up by the four) the
/// objective is exit E alone: no Gibdo is a target, though the drop window is open (cycle 0, 6 of 8). The flag alone
/// (bombs not up) ends them too; a flag already set when Link came in does not (no goal met in this visit: the
/// crossing names the carriers as before). Before: the four other Gibdos stayed targets beside the exit
/// (`~/zelda/2.0.3.0-shaping.md` §5x65).
#[test]
fn fort_gibdos_e_pass_aims_at_the_exit_alone_once_the_bombs_are_taken() {
    let Some(mut base) = image("d3first_5_65w_0", 6) else { return };
    let map = Arc::new(GameMap::builtin());
    let room = loc(5, 0x65);
    carrier_window(&mut base, 2);
    let before = view(&map, &base);
    assert_eq!(before.full_location(), room);
    assert!(gibdos(&before) >= 4, "the Gibdos are out");

    let mut after = base.clone();
    take_treasure(&mut after, 0x65);
    set(&mut after, Var::Bombs, 6);
    let mut gc = completion(&map, room, "W");
    let first = gc.objectives(None, &before);
    assert_ne!(first.kind, ObjectiveKind::Move, "the bombs are the goal first: {:?}", first.kind);
    let after = view(&map, &after);
    exits_only(&gc.objectives(Some(&before), &after), Direction::E, "the bombs taken");
    assert!(gc.step_goal_met(&after));

    // The flag alone (a pickup the bag does not show, e.g. a full bag's) meets the goal too.
    let mut flag_only = base.clone();
    take_treasure(&mut flag_only, 0x65);
    let mut gc = completion(&map, room, "W");
    gc.objectives(None, &before);
    exits_only(&gc.objectives(Some(&before), &view(&map, &flag_only)), Direction::E, "the flag set this visit");

    // Taken before this visit: the room is a crossing with the carriers named, as before.
    let earlier = view(&map, &flag_only);
    let mut gc = completion(&map, room, "W");
    let crossing = gc.objectives(None, &earlier);
    assert_eq!(crossing.kind, ObjectiveKind::Move);
    assert!(!gc.step_goal_met(&earlier));
    assert!(!crossing.carriers().is_empty(), "no goal met in this visit: the carriers are named");
    assert!(crossing.labels.iter().any(|(_, r)| *r == Role::Exit(Direction::E)));
}

/// The W pass (E -> W, `treasure: refuse`): a crossing whose carriers are named while the window is open; Link's own
/// bombs going up in the room (a carrier's drop taken) meets the step's goal and the carriers go.
#[test]
fn a_crossing_drops_its_carriers_once_links_bombs_go_up() {
    let Some(mut base) = image("d3first_5_65e_0", 6) else { return };
    let map = Arc::new(GameMap::builtin());
    carrier_window(&mut base, 2);
    let before = view(&map, &base);
    let mut gc = completion(&map, loc(5, 0x65), "E");
    let first = gc.objectives(None, &before);
    assert_eq!(first.kind, ObjectiveKind::Move);
    assert!(!first.carriers().is_empty(), "cycle 0, 2 of 8: the Gibdos are carriers");
    let mut up = base.clone();
    set(&mut up, Var::Bombs, 6);
    let objective = gc.objectives(Some(&before), &view(&map, &up));
    assert!(objective.carriers().is_empty(), "his bombs went up: the goal is met");
    assert!(objective.labels.iter().all(|(_, r)| !matches!(r, Role::Monster { .. })));
}

/// The owner, Dec 4 (6:0x2c, the Wizzrobes: "mostly it's a quick left then up"): the d3first step says `carriers:
/// false`, so the crossing names no Red Wizzrobe whatever the window; the same routes.yaml without the key applies the
/// carrier rule there.
#[test]
fn the_wizzrobes_crossing_names_no_carrier() {
    let Some(mut base) = image("d3first_6_2ce_0", 4) else { return };
    let map = Arc::new(GameMap::builtin());
    let room = loc(6, 0x2c);
    carrier_window(&mut base, 2);
    let state = view(&map, &base);
    assert_eq!(state.full_location(), room);
    assert!(!map.routes[ROUTE][step_at(&map, room, "E")].carriers);
    let mut gc = completion(&map, room, "E");
    let objective = gc.objectives(None, &state);
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert!(!gc.carrier_targets(&state), "the step opts out");
    assert!(objective.carriers().is_empty());
    assert!(!objective.labels.iter().any(|(_, r)| matches!(r, Role::Monster { .. })), "{:?}", objective.labels);

    let line = "{level: 6, room: '0x2c', specialist: wizzrobe, entry: E, exit: N, carriers: false, clear: false}";
    assert!(zelda::game_map::ROUTES_YAML.contains(line));
    let routes = zelda::game_map::ROUTES_YAML.replacen(line, &line.replacen(", carriers: false", "", 1), 1);
    let with = Arc::new(GameMap::from_yaml(zelda::game_map::GAME_YAML, &routes).unwrap());
    let state = view(&with, &base);
    let mut gc = completion(&with, room, "E");
    gc.objectives(None, &state);
    assert!(gc.carrier_targets(&state), "without the key the rule applies");
}

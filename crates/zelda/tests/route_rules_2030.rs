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

/// FableRules82 P2: a curriculum start past the pickup (a track point after the bombs were taken) starts with the
/// room's entry facts of the track's first point (`GameCompletion::set_start_entry`): the goal is met, exit E alone,
/// as live play has it at that moment; read from the start itself it was a crossing with the carriers named.
#[test]
fn a_start_past_the_pickup_keeps_the_rooms_entry_facts() {
    let Some(mut base) = image("d3first_5_65w_0", 6) else { return };
    let map = Arc::new(GameMap::builtin());
    let room = loc(5, 0x65);
    carrier_window(&mut base, 2);
    let mut later = base.clone();
    take_treasure(&mut later, 0x65);
    set(&mut later, Var::Bombs, 6);
    let later = view(&map, &later);
    let mut gc = completion(&map, room, "W");
    gc.set_start_entry(2, false);
    exits_only(&gc.objectives(None, &later), Direction::E, "a start past the pickup");
    assert!(gc.step_goal_met(&later));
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

/// The slots of `state`'s monsters of type `kind`.
fn slots_of(state: &GameView, kind: u8) -> Vec<u8> {
    state.enemies.iter().filter(|e| e.id == kind).map(|e| e.index).collect()
}

/// The owner, Dec 4 (the NSU Room 4:0x31: "once the vire are dead they become keese. Don't bomb keese"; "Only allow
/// bomb dropping if there are 2+ enemies in the room, not 1"): `bomb_rules: {min_enemies: 2}` counts the Vires
/// alone. In the fight with five Vires BOMB stays a weapon; with two Vires and three Red Keese too; with one Vire and
/// four Red Keese it is off (five monsters alive, one a bomb is for); the same with the rule taken out of
/// routes.yaml is on.
#[test]
fn the_nsu_rooms_bombs_count_vires_not_keese() {
    let Some(base) = image("d3first_4_31w_0", 6) else { return };
    let map = Arc::new(GameMap::builtin());
    let room = loc(4, 0x31);
    let vires = slots_of(&view(&map, &base), enemy::VIRE);
    assert_eq!(vires.len(), 5, "the five Vires");
    let keese = |n: usize| {
        let mut ram = base.clone();
        for &slot in &vires[..n] {
            ram[zelda::tables::OBJ_ID.0 + usize::from(slot)] = enemy::RED_KEESE;
        }
        ram
    };
    let off = |map: &Arc<GameMap>, ram: &[u8; RAM_SIZE]| {
        let state = view(map, ram);
        let mut gc = completion(map, room, "W");
        assert_eq!(gc.objectives(None, &state).kind, ObjectiveKind::Fight, "the shutter's fight");
        gc.weapon_bombs_off(&state)
    };
    assert!(!off(&map, &base), "five Vires");
    assert!(!off(&map, &keese(3)), "two Vires among three Keese");
    let one = keese(4);
    assert_eq!(zelda::bomb_windows::bomb_worthy_enemies(&view(&map, &one)), 1);
    assert!(off(&map, &one), "one Vire among four Keese");
    let line = "    min_enemies: [{level: 4, room: '0x31', count: 2}, {level: 4, room: '0x32', count: 2}, {level: 5, room: '0x66', count: 2}]\n";
    let without = zelda::game_map::ROUTES_YAML.replacen(line, "", 1);
    let without = Arc::new(GameMap::from_yaml(zelda::game_map::GAME_YAML, &without).unwrap());
    assert!(!off(&without, &one), "without the rule a free vire family bombs the last Vire");
}

/// The Breakfast Room 4:0x32 (`min_enemies: 2`, beside its budget): its two Like-Likes and two Zols count, a Zol's
/// child Gels do not; one Like-Like left among Gels takes the weapon off.
#[test]
fn the_breakfast_rooms_bombs_count_like_likes_and_zols_not_gels() {
    let Some(base) = image("d3first_4_32w_0", 6) else { return };
    let map = Arc::new(GameMap::builtin());
    let room = loc(4, 0x32);
    let state = view(&map, &base);
    let worthy: Vec<u8> =
        state.enemies.iter().filter(|e| zelda::bomb_windows::bomb_worthy(e.id)).map(|e| e.index).collect();
    assert_eq!(worthy.len(), 4, "two Like-Likes, two Zols: {:?}", state.enemies);
    let mut gc = completion(&map, room, "W");
    assert_eq!(gc.objectives(None, &state).kind, ObjectiveKind::Fight);
    assert!(gc.bomb_budget(&state).is_some() && !gc.weapon_bombs_off(&state));
    let mut gels = base.clone();
    for &slot in &worthy[1..] {
        gels[zelda::tables::OBJ_ID.0 + usize::from(slot)] = enemy::GREEN_GEL;
    }
    let state = view(&map, &gels);
    let mut gc = completion(&map, room, "W");
    gc.objectives(None, &state);
    assert!(gc.weapon_bombs_off(&state), "one monster a bomb is for, three Gels");
}

/// `state`'s big Digdogger (`$38`/`$39`).
fn big_digdogger(state: &GameView) -> zelda::game::Enemy {
    state.enemies.iter().find(|e| e.is_big_digdogger()).cloned().expect("the big Digdogger")
}

/// Link placed with his top-left at (x, y).
fn link_at(base: &[u8; RAM_SIZE], x: i32, y: i32) -> Ram {
    let mut ram = Box::new(*base);
    set(&mut ram, Var::LinkX, u8::try_from(x).unwrap());
    set(&mut ram, Var::LinkY, u8::try_from(y).unwrap());
    ram
}

/// The owner, Dec 4 (Digdogger 7:0x1c: "don't whistle until link is near the boss"; the step's `recorder: near`):
/// RECORDER is held at the door (Deaths67: 165-180 px off in all 725 visits) and offered once Link's middle is within
/// 40 px of the big one's on both axes: at the lab's line (24 px west of it, the middles 32 apart) yes, 48 apart no.
/// 5:0x24 (no such key) offers it from its door as before; 7:0x39 never (a crossing).
#[test]
fn digdoggers_recorder_waits_until_link_is_in_bomb_reach() {
    let Some(base) = image("d3first_7_1cw_0", 2) else { return };
    let map = Arc::new(GameMap::builtin());
    let room = loc(7, 0x1c);
    let facings = |ram: &[u8; RAM_SIZE]| {
        let state = view(&map, ram);
        let mut gc = completion(&map, room, "W");
        assert_eq!(gc.objectives(None, &state).kind, ObjectiveKind::Fight, "the shutter's fight");
        assert!(zelda::actions::recorder_wanted(&state), "the big one has not heard it");
        (gc.recorder_facings(&state), zelda::actions::near_big_digdogger(&state))
    };
    let state = view(&map, &base);
    assert!(state.link.position.x < 0x30, "at the W door: {:?}", state.link.position);
    assert_eq!(facings(&base), (0, false), "from the door: held");
    let big = big_digdogger(&state).position;
    // Measured from the small ones' middle, the big one's position + 8 (FableRules82 P3).
    let (y, x) = (big.y + 8, big.x - 24);
    assert_eq!(facings(&link_at(&base, x, y)), (0x0F, true), "the lab's line, 24 px west");
    assert_eq!(facings(&link_at(&base, big.x - 40, y)), (0x0F, true), "40 px west of the small ones' middle");
    assert_eq!(facings(&link_at(&base, big.x - 41, y)), (0, false), "41 px west: out");
    assert_eq!(facings(&link_at(&base, big.x - 40, big.y - 40)), (0x0F, true), "40 px west and 40 up: the corner");
    assert_eq!(facings(&link_at(&base, big.x - 41, big.y - 40)), (0, false), "a pixel past the corner");
    assert_eq!(facings(&link_at(&base, big.x + 41, y)), (0, false), "41 px east: out (48 from the big one's middle)");
    assert_eq!(zelda::actions::DIGDOGGER_BOMB_REACH, 40);

    let Some(d5) = image("d3first_5_24e_0", 2) else { return };
    let state = view(&map, &d5);
    let mut gc = completion(&map, loc(5, 0x24), "E");
    assert_eq!(gc.objectives(None, &state).kind, ObjectiveKind::Fight);
    assert!(!zelda::actions::near_big_digdogger(&state), "5:0x24 from its door");
    assert_eq!(gc.recorder_facings(&state), 0x0F, "5:0x24 keeps today's rule");

    let Some(d7) = image("d3first_7_39s_0", 2) else { return };
    let state = view(&map, &d7);
    let mut gc = completion(&map, loc(7, 0x39), "S");
    gc.objectives(None, &state);
    assert_eq!(gc.recorder_facings(&state), 0, "7:0x39 is crossed: never");
}

/// The explorer's line (`env::explore::LineSpec`, the track rebuild of 7:0x1c) asks, as the recorder is chosen, for a
/// bomb of Link's on its fuse by the big Digdogger (`bomb_waits_by_big_digdogger`): a bomb in slot `$10` on its fuse
/// (`ObjState` `$12`) with its middle on the big one's is one, 32 px off on both axes too; 33 px off is not, nor the
/// same bomb once it blasts (`$13`), nor none.
#[test]
fn a_bomb_waits_by_the_big_digdogger_only_on_its_fuse_and_in_reach() {
    let Some(base) = image("d3first_7_1cw_0", 2) else { return };
    let map = Arc::new(GameMap::builtin());
    let big = big_digdogger(&view(&map, &base)).position;
    let with_bomb = |state: u8, x: i32, y: i32| {
        let mut ram = base.clone();
        ram[0xAC + 0x10] = state;
        ram[0x70 + 0x10] = u8::try_from(x).unwrap();
        ram[0x84 + 0x10] = u8::try_from(y).unwrap();
        ram[0xAC + 0x11] = 0;
        zelda::actions::bomb_waits_by_big_digdogger(&view(&map, &ram))
    };
    // The bomb's middle under 24 px of the small ones' middle (the big one's position + 8; FableData82 P3).
    let (x, y) = (big.x, big.y);
    assert!(with_bomb(0x12, x, y), "on the small ones' middle, on its fuse");
    assert!(with_bomb(0x11, x - 23, y - 23), "23 px off: in reach");
    assert!(!with_bomb(0x12, x - 24, y), "24 px off");
    assert!(!with_bomb(0x12, x + 24, y), "24 px off E (16 from the big one's middle: in reach by the old measure)");
    assert!(!with_bomb(0x13, x, y), "blasting already");
    assert!(!with_bomb(0, x, y), "no bomb");
}

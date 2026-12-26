//! 2.0.3.0, bomb-wall rooms that are also fights (the owner, Nov 30: "The right way to fight that room is to push
//! hard north, drop the bomb to open the wall (hopefully kill stalphos with the bomb too) and fight stalphos while
//! waiting for the bomb to go off"; docs/experiments/wall-fights.md), in chains from the four rooms' walked states:
//! 1:0x53 from S (N wall, five Stalfos, an empty bag), 9:0x56 from S (W wall), 3:0x5b's last pass from W (E wall,
//! four bombs) and 9:0x20 out of the stairs (N wall; the plain way fights, the clips way crosses).
//!
//! - **Off** (none listed: the route data with `bomb_rules: {wall_fight_rooms}` taken out): the room is a FIGHT
//!   from the door, the wall is no target, BOMB is not offered at the wall's spot and nothing comes on demand; the
//!   visit's wall-bomb record stays empty.
//! - **On** (the same routes.yaml with the four rooms listed; as shipped `d3first` lists 1:0x53, decisions
//!   2026-12-05 "Stage 1's open choices", and 9:0x56, 2.0.4.0): the wall comes first. The objective is the spot the
//!   wall is bombed from, BOMB is offered there (on demand with an empty bag: one cheated bomb), and the bomb laid,
//!   the room is the FIGHT it was while the fuse runs; the wall opens 80 frames after its bomb (asm:Bomb_StateTimes,
//!   asm:Bomb_TryOpenWall, asm:Door_Update) and the record says when it went down, among how many monsters, and
//!   when the wall opened. 3:0x5b with an empty bag keeps today's order (its own four bombs open the wall, nothing
//!   cheated); with a full bag it is the crossing it was. The clips way of 9:0x20 is the same crossing listed or not.
//! - **Shipped, 9:0x56** (2.0.4.0, the owner, Dec 8: "Just like 1x53 we need to focus on getting the bomb down first
//!   then fighting. It's ok if the bomb doesn't hit enemies"): with bombs in the bag BOMB is offered at the wall from
//!   the door, Link's own bomb (nothing cheated); scored with the training rewards, a wall bomb that catches no
//!   Like-Like nets positive with the wall's pay and is no wasted bomb (`penalty-bomb-wasted`).
//!
//! SETUP (RAM writes): the bag set on the start state; Link put on the wall's bomb spot; his hearts refilled between
//! steps; the monsters removed to end the fight. Skipped without the ROM.

mod common;

use common::{TfzStore, ZCore, open_core};
use env::StateStore;
use env::chain::{ChainEnv, ChainStatus, Route};
use env::config::GameData;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::Path;
use std::sync::Arc;
use zelda::cheats::CheatItem;
use zelda::objectives::{ObjectiveKind, Role};
use zelda::wall_fights::WallBombStats;
use zelda::{Action, ActionKind, Direction, GameMap, MapLocation, Var};

type C = ChainEnv<ZCore, TfzStore>;

const BOMBS: u16 = 0x658;
/// Kills since Link was last hurt (asm:HelpDropCount, asm:WorldKillCount).
const HELP_DROP_COUNT: u16 = 0x50;
const WORLD_KILL_COUNT: u16 = 0x627;
const OBJ_TYPE: u16 = 0x34F;
const FLAG_ITEM_TAKEN: u8 = 0x10;
const SHIPPED: &str = "    wall_fight_rooms: [{level: 1, room: '0x53'}, {level: 9, room: '0x56'}]\n";
const LISTED: &str =
    "{level: 1, room: '0x53'}, {level: 9, room: '0x56'}, {level: 3, room: '0x5b'}, {level: 9, room: '0x20'}";

/// One room's case: its walked state, the bag it is played with (None: the walk's own), the way, the wall and the
/// room behind it.
#[derive(Clone, Copy)]
struct Case {
    state: &'static str,
    bombs: Option<u8>,
    clips: bool,
    wall: Direction,
    behind: MapLocation,
}

const fn case(state: &'static str, bombs: Option<u8>, clips: bool, wall: Direction, level: u8, behind: u8) -> Case {
    Case { state, bombs, clips, wall, behind: MapLocation::new(level, behind, false) }
}

/// The four fights: 1:0x53 as walked (no bomb) and with four, 9:0x56, 3:0x5b's last pass, 9:0x20 on the plain way.
const FIGHTS: [Case; 5] = [
    case("d3first_1_53s_0", None, true, Direction::N, 1, 0x43),
    case("d3first_1_53s_0", Some(4), true, Direction::N, 1, 0x43),
    case("d3first_9_56s_0", None, true, Direction::W, 9, 0x55),
    case("d3first_3_5bw_0", None, true, Direction::E, 3, 0x5c),
    case("d3first_9_20c_0", None, false, Direction::N, 9, 0x10),
];

/// The game data: none listed in `d3first`'s `wall_fight_rooms`, or the four. As shipped 1:0x53 and 9:0x56 are.
fn data(listed: bool) -> Arc<GameData> {
    let data = common::game_data();
    assert_eq!(
        data.map.bomb_rules["d3first"].wall_fight_rooms,
        [MapLocation::new(1, 0x53, false), MapLocation::new(9, 0x56, false)].into_iter().collect(),
        "shipped: 1:0x53 and 9:0x56"
    );
    let read = |name: &str| std::fs::read_to_string(common::repo().join("triforce").join(name)).unwrap();
    let routes = read("routes.yaml");
    assert_eq!(routes.matches(SHIPPED).count(), 1, "d3first's bomb rules");
    let rooms = if listed { format!("    wall_fight_rooms: [{LISTED}]\n") } else { String::new() };
    let routes = routes.replacen(SHIPPED, &rooms, 1);
    let mut with = (*data).clone();
    with.map = Arc::new(GameMap::from_yaml(&read("game.yaml"), &routes).unwrap());
    assert_eq!(with.map.bomb_rules["d3first"].wall_fight_rooms.len(), if listed { 4 } else { 0 });
    Arc::new(with)
}

/// A chain on `d3first` from the case's state; with `rewards` every step scored with the training rewards
/// ([`ChainEnv::take_scored`]).
fn chain(nes: ZCore, dir: &Path, data: &Arc<GameData>, case: Case, rewards: bool) -> C {
    let mut source = common::read_state_file(&common::state_path(case.state)).unwrap();
    if let Some(bombs) = case.bombs {
        source.machine.poke(BOMBS, bombs);
    }
    // No kills in a row: the tenth's drop would offer a bomb in the fight, whatever the wall's rule.
    source.machine.poke(HELP_DROP_COUNT, 0);
    source.machine.poke(WORLD_KILL_COUNT, 0);
    let path = dir.join(format!("{}.state", case.state));
    TfzStore::new().save(&path, &source).unwrap();
    let mut route = Route::load(&data.map, &data.states_dir, "d3first", None, Some(path.to_str().unwrap())).unwrap();
    route.clips = case.clips;
    let mut c = ChainEnv::new(data.clone(), nes, TfzStore::new(), route);
    c.set_rewards(rewards);
    let ChainStatus::Act { .. } = c.reset(Some(0), &mut ChaCha8Rng::seed_from_u64(0)).unwrap() else {
        panic!("{}: the run ended at reset", case.state)
    };
    c
}

fn release(c: C) -> ZCore {
    c.into_parts().0.into_nes()
}

fn kind(c: &C) -> ObjectiveKind {
    c.objective().unwrap().kind
}

/// The bomb walls the objective targets, by direction.
fn walls(c: &C) -> Vec<Direction> {
    let labels = &c.objective().unwrap().labels;
    labels.iter().filter_map(|(_, role)| if let Role::BombWall { direction, .. } = role { Some(*direction) } else { None }).collect()
}

fn next_rooms(c: &C) -> Vec<MapLocation> {
    c.objective().unwrap().next_rooms.iter().copied().collect()
}

fn on_demand(c: &C) -> bool {
    c.mask_rules().contains(&(ActionKind::Bomb, "on-demand"))
}

fn record(c: &C) -> WallBombStats {
    c.result().unwrap().rooms.last().unwrap().wall_bomb
}

fn wall_shut(c: &C, wall: Direction) -> bool {
    c.session().state().bomb_walls().iter().any(|w| w.wall_direction == wall)
}

/// One WAIT (the shove's MOVE while a knockback runs: the mask offers no WAIT then), Link's hearts refilled after it.
fn wait(c: &mut C, what: &str) {
    let action = common::or_shove(c.session().state(), Action::parse("WAIT 4").unwrap());
    if let ChainStatus::Done(result) = c.step(action).unwrap() {
        panic!("{what}: the run ended: {} ({:?})", result.reason, result.rooms.last().map(|r| r.outcome.clone()));
    }
    let hc = c.session().state().hearts_and_containers();
    c.session_mut().apply_ram(&[(Var::HeartsAndContainers, (hc & 0xF0) | (hc >> 4)), (Var::PartialHearts, 0xFF)]);
}

/// Link on the spot the wall is bombed from (16 pixels in from its hotspot, `zelda::objectives::bomb_spot`), and a
/// WAIT for the masks; whether BOMB toward the wall is offered there. A monster's shove off the spot is tried again.
fn at_the_wall(c: &mut C, wall: Direction, what: &str) -> bool {
    let hotspot = zelda::game::BombWall::hotspot(wall);
    let (dx, dy) = match wall {
        Direction::N => (0, 16),
        Direction::S => (0, -16),
        Direction::W => (16, 0),
        _ => (-16, 0),
    };
    let (x, y) = (u8::try_from(hotspot.x + dx).unwrap(), u8::try_from(hotspot.y + dy).unwrap());
    let bomb = Action::new(ActionKind::Bomb, wall, 0).unwrap();
    for _ in 0..6 {
        c.session_mut().apply_ram(&[(Var::LinkX, x), (Var::LinkY, y)]);
        wait(c, what);
        let p = c.session().state().link.position;
        if (p.x, p.y) == (i32::from(x), i32::from(y)) {
            return c.session().mask().is_allowed(&bomb);
        }
    }
    panic!("{what}: Link never stood on the wall's spot")
}

/// The fight's end, by RAM: the monsters gone and the room's treasure marked taken (9:0x56's key shows once they
/// are); a WAIT for the objective.
fn clear_the_room(c: &mut C, what: &str) {
    let state = c.session().state().clone();
    let flags = zelda::room_state::room_flags_addr(state.ram(), state.full_location().value).expect("room flags");
    for slot in 1..=11u16 {
        c.session_mut().nes_mut().poke(OBJ_TYPE + slot, 0);
    }
    c.session_mut().nes_mut().poke(flags as u16, state.ram()[flags] | FLAG_ITEM_TAKEN);
    c.session_mut().apply_ram(&[]);
    wait(c, what);
}

/// Off, none listed: the four rooms are fights from the door, the wall no target; at the wall's spot no
/// BOMB is offered, with a bag or without, and nothing comes on demand; the record holds no wall bomb. The fight
/// over, the wall is the target and its bomb is offered (today's order).
#[test]
fn off_the_fight_comes_first_and_the_wall_has_no_bomb_in_it() {
    let Some(mut nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    let data = data(false);
    for case in FIGHTS {
        let what = format!("{} bombs {:?}, off", case.state, case.bombs);
        let mut c = chain(nes, dir.path(), &data, case, false);
        wait(&mut c, &what);
        assert_eq!((kind(&c), walls(&c), next_rooms(&c)), (ObjectiveKind::Fight, vec![], vec![]), "{what}: at the door");
        assert!(!on_demand(&c), "{what}: nothing on demand in the fight: {:?}", c.mask_rules());
        let offered = at_the_wall(&mut c, case.wall, &what);
        assert_eq!(kind(&c), ObjectiveKind::Fight, "{what}: at the wall");
        assert!(!offered && !on_demand(&c), "{what}: no BOMB at the wall in the fight: {}", c.session().mask());
        assert_eq!(record(&c), WallBombStats::default(), "{what}");
        clear_the_room(&mut c, &what);
        assert_eq!((kind(&c), walls(&c), next_rooms(&c)), (ObjectiveKind::Move, vec![case.wall], vec![case.behind]), "{what}: after the fight");
        assert!(at_the_wall(&mut c, case.wall, &what), "{what}: the wall's bomb after the fight: {}", c.session().mask());
        assert_eq!(on_demand(&c), c.session().state().bombs() == 0, "{what}: on demand with an empty bag");
        nes = release(c);
    }
}

/// On: the wall first. From the door the objective is the wall's spot and the room behind it; BOMB is offered there
/// (on demand with 1:0x53's empty bag: one cheated bomb, the bag still empty; else one of Link's own); the bomb
/// laid, the room is a FIGHT with no wall among its targets and no second bomb; the wall opens 80 frames on; the
/// fight over, the way out is the opening. The record: one bomb at the wall, laid before the wall opened, among the
/// room's living monsters.
#[test]
fn on_the_wall_comes_first_then_the_fight_under_the_fuse() {
    let Some(mut nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    let data = data(true);
    for case in FIGHTS {
        let what = format!("{} bombs {:?}, on", case.state, case.bombs);
        let mut c = chain(nes, dir.path(), &data, case, false);
        wait(&mut c, &what);
        assert_eq!((kind(&c), walls(&c), next_rooms(&c)), (ObjectiveKind::Move, vec![case.wall], vec![case.behind]), "{what}: at the door");
        let bag = c.session().state().bombs();
        assert_eq!(on_demand(&c), bag == 0, "{what}: on demand with an empty bag only: {:?}", c.mask_rules());
        assert!(at_the_wall(&mut c, case.wall, &what), "{what}: BOMB at the wall: {}", c.session().mask());
        let alive = c.session().state().enemies.iter().filter(|e| !e.is_dying()).count() as u32;
        let frames = c.result().unwrap().rooms.last().unwrap().frames;
        let bomb = Action::new(ActionKind::Bomb, case.wall, 0).unwrap();
        let ChainStatus::Act { .. } = c.step(bomb).unwrap() else { panic!("{what}: ended") };
        let cheated = u32::from(bag == 0);
        assert_eq!(c.session().state().bombs(), (bag - 1).max(0), "{what}: the wall's bomb laid");
        assert_eq!(c.cheated()[CheatItem::Bombs], cheated, "{what}: cheated only from an empty bag");
        assert_eq!((kind(&c), walls(&c), next_rooms(&c)), (ObjectiveKind::Fight, vec![], vec![]), "{what}: the fight");
        if !c.session().state().next_kill_arms_drop() {
            assert!(c.session().mask().directions(ActionKind::Bomb).is_empty(), "{what}: no bomb in the fight: {}", c.session().mask());
        }
        // The record: one bomb, down within its own step (the item sub-screen's frames first where bombs were not in
        // hand), among the room's living monsters.
        let laid = record(&c);
        let after = c.result().unwrap().rooms.last().unwrap().frames;
        assert_eq!((laid.laid, laid.laid_alive, laid.opened), (1, alive, 0), "{what}: {laid:?}");
        assert!(frames <= laid.laid_frame && laid.laid_frame <= after, "{what}: laid in frames {frames}..{after}: {laid:?}");
        assert!(alive > 0 && laid.kills <= laid.hits && laid.hits <= alive, "{what}: {laid:?}");
        // The fight's end by RAM (no monster is left to shove Link through the hole): while the fuse runs the way
        // out is still the wall's spot, and no second bomb is offered there (the first one reaches the wall).
        clear_the_room(&mut c, &what);
        assert_eq!((kind(&c), walls(&c), next_rooms(&c)), (ObjectiveKind::Move, vec![case.wall], vec![case.behind]), "{what}: under the fuse");
        assert!(!at_the_wall(&mut c, case.wall, &what), "{what}: no second bomb while the first lies at the wall");
        for _ in 0..40 {
            if !wall_shut(&c, case.wall) {
                break;
            }
            wait(&mut c, &what);
        }
        assert!(!wall_shut(&c, case.wall), "{what}: the wall opened");
        let opened = record(&c);
        let fuse = opened.open_frame - opened.laid_frame;
        assert_eq!((opened.laid, opened.opened), (1, 1), "{what}: {opened:?}");
        assert!((78..=92).contains(&fuse), "{what}: the wall opens 80 frames after its bomb, a step's frames more: {opened:?}");
        assert_eq!((kind(&c), walls(&c), next_rooms(&c)), (ObjectiveKind::Move, vec![], vec![case.behind]), "{what}: the way out");
        assert_eq!(c.cheated()[CheatItem::Bombs], cheated, "{what}: no second bomb");
        nes = release(c);
    }
}

/// 3:0x5b's bag logic stands (decisions 2026-11-24 "Dungeon 3's bombs"; the owner, Nov 28: "only fight the room if at
/// 6 or fewer bombs on entry, 5 or fewer after dropping the bomb for the doorway"). Listed, with an empty bag the room
/// is today's FIGHT from the door and nothing comes on demand (the fight's four bombs open the wall, nothing
/// cheated); with a full bag it is today's crossing: the wall, and no fight after its bomb. And 9:0x20 on the clips
/// way, a crossing, is the same listed or not: the wall from the door, no fight after its bomb.
#[test]
fn on_the_empty_bag_and_the_crossings_play_as_today() {
    let Some(mut nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    for listed in [false, true] {
        let data = data(listed);
        let what = format!("listed {listed}");
        let empty = case("d3first_3_5bw_0", Some(0), true, Direction::E, 3, 0x5c);
        let mut c = chain(nes, dir.path(), &data, empty, false);
        wait(&mut c, &what);
        assert_eq!((kind(&c), walls(&c), on_demand(&c)), (ObjectiveKind::Fight, vec![], false), "{what}: 3:0x5b, empty bag");
        assert!(!at_the_wall(&mut c, Direction::E, &what) && !on_demand(&c), "{what}: no BOMB in the fight");
        assert_eq!((c.cheated()[CheatItem::Bombs], record(&c)), (0, WallBombStats::default()), "{what}");
        nes = release(c);
        for crossing in [
            case("d3first_3_5bw_0", Some(8), true, Direction::E, 3, 0x5c),
            case("d3first_9_20c_0", None, true, Direction::N, 9, 0x10),
        ] {
            let what = format!("{what}: {} bombs {:?}", crossing.state, crossing.bombs);
            let mut c = chain(nes, dir.path(), &data, crossing, false);
            wait(&mut c, &what);
            assert_eq!((kind(&c), walls(&c), next_rooms(&c)), (ObjectiveKind::Move, vec![crossing.wall], vec![crossing.behind]), "{what}");
            assert!(at_the_wall(&mut c, crossing.wall, &what), "{what}: BOMB at the wall: {}", c.session().mask());
            let bomb = Action::new(ActionKind::Bomb, crossing.wall, 0).unwrap();
            let ChainStatus::Act { .. } = c.step(bomb).unwrap() else { panic!("{what}: ended") };
            assert_eq!((kind(&c), next_rooms(&c)), (ObjectiveKind::Move, vec![crossing.behind]), "{what}: no fight after the bomb");
            assert_eq!((record(&c).laid, c.cheated()[CheatItem::Bombs]), (1, 0), "{what}: its own bomb, recorded");
            nes = release(c);
        }
    }
}

/// Shipped (2.0.4.0, the owner, Dec 8: "Just like 1x53 we need to focus on getting the bomb down first then fighting.
/// It's ok if the bomb doesn't hit enemies"): 9:0x56 from S with four bombs is the wall from the door, BOMB offered
/// at the wall with Link's own bombs (nothing on demand, nothing cheated). Scored with the training rewards: the
/// Like-Likes live when the bomb goes down and are taken out under the fuse, so the blast catches nothing; from the
/// BOMB step to the wall's opening the bomb's terms (its cost, any hit credited and taken back, the spoil, the wall's
/// pay) net positive, and no step pays `penalty-bomb-wasted` (a bomb in a shut wall's reach is the wall's).
#[test]
fn shipped_9x56_bombs_the_wall_first_and_a_bomb_that_catches_nothing_nets_positive() {
    let Some(nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    let data = common::game_data();
    let room = case("d3first_9_56s_0", Some(4), true, Direction::W, 9, 0x55);
    let what = "9:0x56 shipped, four bombs";
    let mut c = chain(nes, dir.path(), &data, room, true);
    wait(&mut c, what);
    assert_eq!((kind(&c), walls(&c), next_rooms(&c)), (ObjectiveKind::Move, vec![room.wall], vec![room.behind]), "{what}: at the door");
    assert!(!on_demand(&c), "{what}: bombs in the bag, nothing on demand: {:?}", c.mask_rules());
    // The room's monsters out of their spawn clouds before the bomb goes down (a target the bomb could be for).
    let alive = |c: &C| c.session().state().enemies.iter().filter(|e| e.is_active() && !e.is_dying()).count();
    let mut tries = 0;
    while !(at_the_wall(&mut c, room.wall, what) && alive(&c) > 0) {
        tries += 1;
        assert!(tries < 40, "{what}: BOMB at the wall with the Like-Likes out: {} ({} out)", c.session().mask(), alive(&c));
    }
    c.take_scored();
    let ChainStatus::Act { .. } = c.step(Action::new(ActionKind::Bomb, room.wall, 0).unwrap()).unwrap() else {
        panic!("{what}: ended")
    };
    assert_eq!((c.session().state().bombs(), c.cheated()[CheatItem::Bombs]), (3, 0), "{what}: Link's own bomb");
    let terms = [
        "penalty-bomb-used",
        "reward-bomb-hit",
        "penalty-unlanded-credit",
        "penalty-bomb-spoiled",
        "penalty-bomb-wasted",
        "reward-opened-bomb-wall",
    ];
    let mut paid: Vec<(&'static str, f64)> = Vec::new();
    let mut collect = |c: &mut C| {
        let scored = c.take_scored().expect("scored with rewards on");
        paid.extend(scored.rewards.iter().filter(|o| terms.contains(&o.name)).map(|o| (o.name, o.value)));
    };
    collect(&mut c);
    clear_the_room(&mut c, what);
    collect(&mut c);
    for _ in 0..40 {
        if !wall_shut(&c, room.wall) {
            break;
        }
        wait(&mut c, what);
        collect(&mut c);
    }
    assert!(!wall_shut(&c, room.wall), "{what}: the wall opened");
    assert_eq!((record(&c).laid, record(&c).opened), (1, 1), "{what}: {:?}", record(&c));
    let names: Vec<&str> = paid.iter().map(|p| p.0).collect();
    assert!(names.contains(&"penalty-bomb-used") && names.contains(&"reward-opened-bomb-wall"), "{what}: {paid:?}");
    assert!(!names.contains(&"penalty-bomb-wasted"), "{what}: the wall's bomb is no wasted bomb: {paid:?}");
    let net: f64 = paid.iter().map(|p| p.1).sum();
    assert!(net > 0.0, "{what}: the wall's bomb nets {net}: {paid:?}");
}

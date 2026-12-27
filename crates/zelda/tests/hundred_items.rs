//! The 100% route's items in play (routes.yaml `items: all`, `zelda::route_items`; the owner, Dec 25: "it should be
//! impossible to get that far and not have all of the items"): what `GameCompletion` says of a Link who leaves an item
//! behind, judged on the RAM images of the route's own walked doors. Skipped without the ROM.

mod common;

use common::{HUNDRED, load_named_state, open_core, repo};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_yaml_ng::Value;
use std::collections::BTreeMap;
use std::sync::Arc;
use zelda::game::GameView;
use zelda::objectives::{FLAG_ITEM_TAKEN, GameCompletion, start_on_route};
use zelda::room_entry::ROOM_FLAGS_OW;
use zelda::route_items::{missing_at_the_end, room_credits};
use zelda::tables::RAM_SIZE;
use zelda::{GameMap, LoadOptions, MapLocation, Session, Var};

type Ram = Box<[u8; RAM_SIZE]>;

/// The heart containers less one, in the high nibble (asm:HeartValues).
const HEART_VALUES: usize = 0x66F;

fn map() -> Arc<GameMap> {
    Arc::new(GameMap::builtin()).route_map(HUNDRED)
}

/// The walked door of each route step (`hundred_walk.json`), by step.
fn doors() -> BTreeMap<usize, String> {
    let text = std::fs::read_to_string(repo().join("triforce/states/hundred_walk.json")).unwrap();
    let record: Value = serde_yaml_ng::from_str(&text).unwrap();
    let doors = record["doors"].as_mapping().unwrap();
    doors
        .iter()
        .map(|(name, door)| {
            let name = name.as_str().unwrap().trim_end_matches(".state").to_owned();
            (door["route_step"].as_u64().unwrap() as usize, name)
        })
        .collect()
}

/// `name` loaded into play: its session's RAM.
fn image(name: &str) -> Ram {
    let mut s = Session::new(open_core().unwrap(), map());
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    Box::new(*s.state().ram())
}

fn view(map: &Arc<GameMap>, ram: &[u8; RAM_SIZE]) -> GameView {
    GameView::new(ram, 0, false, map.clone())
}

fn without(ram: &Ram, treasure: &str) -> Ram {
    let mut ram = ram.clone();
    match treasure {
        "heart-container" => ram[HEART_VALUES] -= 0x10,
        "magic-boomerang" => ram[Var::MagicBoomerang.addr() as usize] = 0,
        "power-bracelet" => ram[Var::PowerBracelet.addr() as usize] = 0,
        other => panic!("{other} is no item lying in a room of the route"),
    }
    ram
}

/// Every item the route takes from a room without a waypoint, at both doors: leaving with it Link is on the next step,
/// leaving without it the route is missed, by the room and the item.
#[test]
fn an_item_left_in_its_room_misses_the_route_by_name() {
    if open_core().is_none() {
        return;
    }
    let (map, doors) = (map(), doors());
    let steps = &map.routes[HUNDRED];
    let mut rooms = Vec::new();
    for (i, _) in room_credits(&map, steps).iter().enumerate().filter(|(_, after)| after.is_some()) {
        let step = &steps[i];
        let next = (i + 1..steps.len()).find(|&n| step.way.is_none() || steps[n].on_way(step.way.unwrap().clips())).unwrap();
        let (Some(at), Some(then)) = (doors.get(&i), doors.get(&next)) else { panic!("step {i} is not walked") };
        let treasure = map.get(step.location()).unwrap().treasure.clone().unwrap();
        let (here, after) = (image(at), image(then));
        for held in [true, false] {
            let mut gc = GameCompletion::new(map.clone(), HUNDRED, Some(i)).unwrap();
            let start = view(&map, &here);
            gc.objectives(None, &start);
            let left = if held { after.clone() } else { without(&after, &treasure) };
            gc.objectives(Some(&start), &view(&map, &left));
            if held {
                assert_eq!((gc.missed(), gc.step()), (None, Some(next)), "{at} -> {then}");
            } else {
                let name = format!("left {} without the {}", step.location(), treasure.replace('-', " "));
                assert_eq!(gc.missed(), Some(name.as_str()), "{at} -> {then}");
            }
        }
        rooms.push((step.level, step.room));
    }
    // 0x5f's heart is on both ways of the coast.
    let bosses = [(3, 0x4d), (4, 0x13), (2, 0x0e), (5, 0x24), (1, 0x35), (6, 0x1c), (8, 0x3c), (7, 0x2a)];
    let others = [(0, 0x5f), (0, 0x5f), (2, 0x4f), (0, 0x24)];
    let mut expected: Vec<(u8, u8)> = bosses.into_iter().chain(others).collect();
    expected.sort_unstable();
    rooms.sort_unstable();
    assert_eq!(rooms, expected);
}

/// The way past an item (the relay's games, Dec 26): out of 2:0x4e by N into 0x3e, never in 0x4f, the route is missed by
/// 0x4f's magic boomerang. In a room no later step comes to, off the route as he is, it is not.
#[test]
fn an_item_gone_past_misses_the_route_by_name() {
    if open_core().is_none() {
        return;
    }
    let map = map();
    let step = |room: u8, entry: &str| {
        map.routes[HUNDRED].iter().position(|s| (s.level, s.room, s.entry.as_str()) == (2, room, entry)).unwrap()
    };
    let start = view(&map, &image("hundred_2_4es_0"));
    let past = |then: &str, ram: Ram, missed: Option<&str>| {
        let mut gc = GameCompletion::new(map.clone(), HUNDRED, Some(step(0x4e, "S"))).unwrap();
        gc.objectives(None, &start);
        gc.objectives(Some(&start), &view(&map, &ram));
        assert_eq!((gc.missed(), gc.step()), (missed, None), "{then}");
    };
    let moldorm = without(&image("hundred_2_3ee_0"), "magic-boomerang");
    past("2:0x3e", moldorm, Some("went past (2, 0x4f) without the magic boomerang"));
    past("3:0x3d", without(&image("hundred_3_3ds_0"), "heart-container"), None);
}

/// The way past a cave's rupees (the relay's games, Dec 26): out of 0:0x1e by W into 0x1d, never in 0x0f, Link is on a
/// later step of the route, for no step counts his rupees; the route is missed by 0x0f's. With them taken it goes on, and
/// any%, whose steps enforce no items, asks nothing.
#[test]
fn a_caves_rupees_gone_past_miss_the_route_by_name() {
    if open_core().is_none() {
        return;
    }
    let past = |route: &str, map: Arc<GameMap>, from: (u8, &str), names: [&str; 2], flag: bool| {
        let step = |room: u8, entry: &str| {
            map.routes[route].iter().position(|s| (s.level, s.room, s.entry.as_str()) == (0, room, entry)).unwrap()
        };
        let start = view(&map, &image(names[0]));
        let mut ram = image(names[1]);
        let taken = &mut ram[ROOM_FLAGS_OW as usize + 0x0F];
        assert_ne!(*taken & FLAG_ITEM_TAKEN, 0, "{}: the walk took them", names[1]);
        if !flag {
            *taken &= !FLAG_ITEM_TAKEN;
        }
        let mut gc = GameCompletion::new(map.clone(), route, Some(step(from.0, from.1))).unwrap();
        gc.objectives(None, &start);
        gc.objectives(Some(&start), &view(&map, &ram));
        assert_eq!(gc.step(), Some(step(0x1d, "E")), "{route}");
        gc.missed().map(str::to_owned)
    };
    let names = ["hundred_0_1en_0", "hundred_0_1de_0"];
    assert_eq!(past(HUNDRED, map(), (0x1e, "N"), names, true), None);
    let missed = past(HUNDRED, map(), (0x1e, "N"), names, false);
    assert_eq!(missed.as_deref(), Some("went past (0, 0x0f) without the rupees"));
    let any = Arc::new(GameMap::builtin()).route_map("d3first");
    assert_eq!(past("d3first", any, (0x1e, "W"), ["d3first_0_1ew_0", "d3first_0_1de_0"], false), None);
}

/// Out of 0x0f's cave with its rupees still there, Link has not gone past them: nothing is missed and the cave is where he
/// is led. Out of the room without them, they are missed as left there.
#[test]
fn a_cave_left_without_its_rupees_leads_back_in() {
    if open_core().is_none() {
        return;
    }
    let map = map();
    let cave = MapLocation::new(0, 0x0F, true);
    let step = map.routes[HUNDRED].iter().position(|s| s.location() == cave).unwrap();
    let untaken = |name: &str| {
        let mut ram = image(name);
        ram[ROOM_FLAGS_OW as usize + 0x0F] &= !FLAG_ITEM_TAKEN;
        view(&map, &ram)
    };
    let (inside, outside, onward) =
        (untaken("hundred_0_0fcave_0"), untaken("hundred_0_0fc_0"), untaken("hundred_0_1fn_0"));
    let mut gc = GameCompletion::new(map.clone(), HUNDRED, Some(step)).unwrap();
    gc.objectives(None, &inside);
    let objective = gc.objectives(Some(&inside), &outside);
    assert_eq!(gc.missed(), None);
    assert!(objective.next_rooms.contains(&cave), "{:?}", objective.next_rooms);
    gc.objectives(Some(&outside), &onward);
    assert_eq!(gc.missed(), Some("left (0, 0x0f) without the rupees"));
}

/// The end's assertion: nothing missing with the whole list, the part that is by name, and nothing asked of any%.
#[test]
fn the_end_names_what_is_missing() {
    if open_core().is_none() {
        return;
    }
    let map = map();
    let zelda = image("hundred_9_32s_0");
    assert_eq!(missing_at_the_end(&map, HUNDRED, &view(&map, &zelda)), Vec::<String>::new());
    let short = without(&zelda, "heart-container");
    assert_eq!(missing_at_the_end(&map, HUNDRED, &view(&map, &short)), ["15 heart containers of 16"]);
    assert_eq!(missing_at_the_end(&map, "d3first", &view(&map, &short)), Vec::<String>::new());
}

/// A door is on the route only for a Link who holds what the route gave: a container short he is not, nor with the
/// magic key before the book, and with both he is again.
#[test]
fn a_door_is_on_the_route_with_its_items_alone() {
    if open_core().is_none() {
        return;
    }
    let map = map();
    let on = |ram: &Ram, room: MapLocation, entry: &str| start_on_route(&map, room, entry, 1, HUNDRED, &view(&map, ram));
    let ghosts = image("hundred_1_36w_0");
    let at = MapLocation::new(1, 0x36, false);
    assert!(on(&ghosts, at, "W") && !on(&without(&ghosts, "heart-container"), at, "W"));
    // 8:0x1f out of the magic key's cellar: the key and the book.
    let mut both = image("hundred_8_1fc_0");
    let at = MapLocation::new(8, 0x1f, false);
    assert!(on(&both, at, "cave"));
    both[Var::Book.addr() as usize] = 0;
    assert!(!on(&both, at, "cave"));
    both[Var::Book.addr() as usize] = 1;
    assert!(on(&both, at, "cave"));
}

/// The more-bombs man with 99 rupees, which nothing tops up: missed. With 100 his offer is the objective.
#[test]
fn the_more_bombs_man_asks_100_rupees() {
    if open_core().is_none() {
        return;
    }
    let map = map();
    let step = map.routes[HUNDRED].iter().position(|s| (s.level, s.room) == (5, 0x17)).unwrap();
    let mut ram = image("hundred_5_17w_0");
    for (rupees, missed) in [(100, None), (99, Some("the more-bombs man of (5, 0x17) asks 100 rupees of 99"))] {
        ram[Var::Rupees.addr() as usize] = rupees;
        let mut gc = GameCompletion::new(map.clone(), HUNDRED, Some(step)).unwrap();
        let objective = gc.objectives(None, &view(&map, &ram));
        assert_eq!((gc.missed(), objective.pbrs_targets.is_empty()), (missed, missed.is_some()), "{rupees}");
    }
}

/// 2:0x1e's four bombs count on the way in and no more once they are taken: the reserve goes from the need with them
/// to the need without.
#[test]
fn a_rooms_bombs_once_taken_are_kept_for_the_walls_ahead() {
    if open_core().is_none() {
        return;
    }
    let map = map();
    let step = map.routes[HUNDRED].iter().position(|s| (s.level, s.room) == (2, 0x1e)).unwrap();
    let mut ram = image("hundred_2_1es_0");
    let reserve = |ram: &Ram| {
        let mut gc = GameCompletion::new(map.clone(), HUNDRED, Some(step)).unwrap();
        gc.objectives(None, &view(&map, ram));
        gc.bomb_reserve()
    };
    assert_eq!(reserve(&ram), 4);
    let flags = zelda::room_state::room_flags_addr(&ram, 0x1e).expect("the level's room flags");
    ram[flags] |= FLAG_ITEM_TAKEN;
    assert_eq!(reserve(&ram), 8);
}

/// Every room a room of the route opens onto, from a door the walk came in by and without a key, a bomb or a shutter,
/// has a family on the route: a game that walks in by mistake is played back out (the relay, Dec 26: 0:0x4e had none, and
/// 107 games ended there as an error).
#[test]
#[ignore = "a minute"]
fn no_way_out_of_the_routes_rooms_leads_to_a_room_nobody_plays() {
    use zelda::enums::Direction;
    use zelda::room::Target;
    if open_core().is_none() {
        return;
    }
    let map = map();
    let mut nobody = std::collections::BTreeSet::new();
    for (i, name) in doors() {
        let here = map.routes[HUNDRED][i].location();
        if here.in_cave {
            continue;
        }
        let state = view(&map, &image(&name));
        for exit in map.get(here).unwrap().exits.values() {
            let played = map.get(exit.destination).is_some_and(|r| r.specialist.is_some());
            let Some(d) = Direction::from_exit(&exit.direction).filter(|_| !played) else { continue };
            let tiles: Vec<Target> = state.room().exits.get(d).unwrap_or(&[]).iter().map(|&t| Target::Tile(t)).collect();
            if !tiles.is_empty() && state.room().wavefront(&tiles, &[], &[], true).get(state.path_tile()).is_some() {
                nobody.insert((here, exit.destination));
            }
        }
    }
    assert!(nobody.is_empty(), "{nobody:?}");
}

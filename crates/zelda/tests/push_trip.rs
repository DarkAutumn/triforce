//! `reward.push_trip` (`GameCompletion::set_push_trip`): a push block is pushed from the side that makes the whole trip
//! shortest, the walk to the spot, the push and the way on with the block where that push leaves it. Off (2.0.6.0's
//! tasks), every way the block may be pushed is a target and the nearest spot leads.
//!
//! SETUP (RAM writes): each room is entered from its `d3first` start state, its monsters are removed and Link is put on a
//! grid point of the floor; from there he walks by controller input alone.
#![cfg(feature = "zcore")]

mod common;

use common::{Counted, load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::executor::direction_buttons;
use zelda::objectives::{GameCompletion, Objective, ObjectiveKind, Role};
use zelda::room::Target;
use zelda::{Direction, GameMap, LoadOptions, MapLocation, Nes, Session, Var};

type S = Session<Counted>;

const ROUTE: &str = "d3first";
const OBJ_TYPE: u16 = 0x34F;
const ROOM_ALL_DEAD: u16 = 0x34D;
/// ObjDir and ObjState of the push block (slot `$0B`).
const BLOCK_DIRECTION: u16 = 0x98 + 0x0B;
const BLOCK_STATE: u16 = 0xAC + 0x0B;

/// Every room of `d3first` whose block the route pushes: the state, the room, the side Link comes in by.
const ROOMS: [(&str, u8, u8, &str); 9] = [
    ("d3first_4_32w_0", 4, 0x32, "W"),
    ("d3first_4_12n_0", 4, 0x12, "N"),
    ("d3first_5_05e_0", 5, 0x05, "E"),
    ("d3first_7_0dw_0", 7, 0x0d, "W"),
    ("d3first_6_38s_0", 6, 0x38, "S"),
    ("d3first_6_3aw_0", 6, 0x3a, "W"),
    ("d3first_9_05e_0", 9, 0x05, "E"),
    ("d3first_9_10s_0", 9, 0x10, "S"),
    ("d3first_9_30e_0", 9, 0x30, "E"),
];

/// The room emptied, Link at (`x`, `y`), the objective's switch `on`.
fn cleared(room: (&str, u8, u8, &str), at: (u8, u8), on: bool) -> Option<(S, GameCompletion)> {
    let (state, level, id, entry) = room;
    let map = Arc::new(GameMap::builtin()).route_map(ROUTE);
    let mut s = Session::new(Counted(open_core()?, 0), map.clone());
    s.load(&load_named_state(state), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    let here = MapLocation::new(level, id, false);
    assert_eq!(s.state().full_location(), here, "{state}");
    let step = map.routes[ROUTE].iter().position(|st| st.location() == here && st.entry == entry).unwrap();
    let mut gc = GameCompletion::new(map, ROUTE, Some(step)).unwrap();
    gc.set_clips(true);
    gc.set_push_trip(on);
    for _ in 0..200 {
        for slot in 1..=10u16 {
            s.nes_mut().poke(OBJ_TYPE + slot, 0);
        }
        s.press(0, 1);
        if s.state().peek(ROOM_ALL_DEAD) != 0 {
            break;
        }
    }
    s.apply_ram(&[(Var::LinkX, at.0), (Var::LinkY, at.1), (Var::LinkGridOffset, 0)]);
    assert!(s.state().peek(ROOM_ALL_DEAD) != 0 && s.state().push_block_pending(), "{state}: cleared, unpushed");
    Some((s, gc))
}

fn sides(objective: &Objective) -> Vec<Direction> {
    objective
        .labels
        .iter()
        .filter_map(|(_, role)| match role {
            Role::PushBlock { direction, .. } => Some(*direction),
            _ => None,
        })
        .collect()
}

/// Walks the objective's way by controller input until Link has left the room: the way the block went, and the frames.
fn walk(s: &mut S, gc: &mut GameCompletion) -> (Option<Direction>, u64) {
    let (here, start) = (s.state().full_location(), s.frame());
    let mut pushed = None;
    while s.state().full_location() == here && s.frame() - start < 1500 {
        let state = s.state().clone();
        if state.peek(BLOCK_STATE) != 0 && pushed.is_none() {
            pushed = Direction::from_value(state.peek(BLOCK_DIRECTION));
        }
        let (x, y) = (state.link.position.x, state.link.position.y);
        let facing = Direction::from_value(state.peek(0x98)).map_or(0, direction_buttons);
        if state.mode() != 5 || state.var(Var::LinkGridOffset) != 0 || x % 8 != 0 || (y - 0x3D) % 8 != 0 {
            s.press(if state.mode() == 5 { facing } else { 0 }, 1);
            continue;
        }
        let objective = gc.objectives(None, &state);
        let targets: Vec<Target> = objective.targets.iter().copied().collect();
        let doors = zelda::locks::unlockable_doors(&state);
        let wavefront = state.room().wavefront(&targets, &[], &doors, objective.clips);
        let (c, r) = state.link.tile();
        let on = [(Direction::N, (0, -1)), (Direction::S, (0, 1)), (Direction::W, (-1, 0)), (Direction::E, (1, 0))];
        let push = on.iter().find(|(d, _)| {
            wavefront.get((c, r)) == Some(0) && state.is_push_block_direction(*d) && sides(&objective).contains(d)
        });
        let next = on
            .iter()
            .filter(|(d, _)| state.room().can_move(c, r, *d))
            .filter_map(|(d, (dc, dr))| Some((wavefront.get((c + dc, r + dr))?, *d)))
            .min()
            .filter(|(to, _)| wavefront.get((c, r)).is_none_or(|at| *to < at));
        let way = push.map(|(d, _)| *d).or(next.map(|(_, d)| d));
        // In the shutter's doorway the search knows no step: on through it.
        let through = if pushed.is_some() { facing } else { 0 };
        s.press(way.map_or(through, direction_buttons), 1);
    }
    (pushed, s.frame() - start)
}

/// 9:0x10, the Reverse C, from its mouth: off, the nearest spot leads, inside it, and the block pushed E shuts the
/// corridor to the stairs; on, the spot in the corridor, and the block pushed W leaves the stairs straight ahead. (From
/// deep inside, X `$A0`, the E push is the shorter trip by the switch too.)
#[test]
fn the_reverse_c_is_pushed_from_the_corridor() {
    let mut frames = Vec::new();
    for (on, way) in [(false, Direction::E), (true, Direction::W)] {
        let Some((mut s, mut gc)) = cleared(ROOMS[7], (0x40, 0x8D), on) else { return };
        let objective = gc.objectives(None, s.state());
        assert_eq!(objective.kind, ObjectiveKind::Move);
        assert_eq!(sides(&objective).len(), if on { 1 } else { 4 }, "{objective:?}");
        let (pushed, took) = walk(&mut s, &mut gc);
        assert_eq!((pushed, s.state().full_location().value), (Some(way), 0x4f), "push_trip {on}: down to the cellar");
        frames.push(took);
    }
    assert!(frames[1] + 60 < frames[0], "nearest and whole trip: {frames:?}");
}

/// In every room whose block `d3first` pushes, from four places on its floor: the sides the switch leaves are some of
/// today's, and the walk by them is never longer than today's by more than a turn (the count is in tiles, a turn is a
/// frame or two, and a pushed block still sliding can hold him).
#[test]
fn the_whole_trip_is_never_the_longer_one() {
    for room in ROOMS {
        for at in [(0x30, 0x6D), (0xC0, 0x6D), (0x30, 0xAD), (0xC0, 0xAD)] {
            let Some((mut s, mut gc)) = cleared(room, at, false) else { return };
            if s.state().room().game_walkable(i32::from(at.0), i32::from(at.1), Direction::N)
                || s.state().room().game_walkable(i32::from(at.0), i32::from(at.1), Direction::W)
            {
                let today = sides(&gc.objectives(None, s.state()));
                let (_, nearest) = walk(&mut s, &mut gc);
                let (mut s, mut gc) = cleared(room, at, true).unwrap();
                let trip = sides(&gc.objectives(None, s.state()));
                assert!(!trip.is_empty() && trip.iter().all(|d| today.contains(d)), "{room:?} {at:?}: {trip:?}");
                let (pushed, took) = walk(&mut s, &mut gc);
                assert!(pushed.is_some_and(|d| today.contains(&d)), "{room:?} {at:?}: pushed {pushed:?}");
                assert!(took < 1500 && took <= nearest + 16, "{room:?} {at:?}: {took} against {nearest}");
            }
        }
    }
}

/// While a monster lives nothing can be pushed, and the switch changes nothing.
#[test]
fn with_a_monster_alive_the_switch_changes_nothing() {
    let Some((mut s, mut off)) = cleared(ROOMS[7], (0xA0, 0x8D), false) else { return };
    s.nes_mut().poke(ROOM_ALL_DEAD, 0);
    s.apply_ram(&[]);
    let (_, mut on) = cleared(ROOMS[7], (0xA0, 0x8D), true).unwrap();
    let (a, b) = (off.objectives(None, s.state()), on.objectives(None, s.state()));
    assert_eq!((a.targets, a.pbrs_targets, a.kind), (b.targets, b.pbrs_targets, b.kind));
}

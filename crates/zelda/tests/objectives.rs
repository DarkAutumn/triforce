//! `GameCompletion` objectives on real rooms with poked RAM: key collection (observed and seeded from room
//! flags), treasure/fight precedence, caves, exit targets agreeing with exit correctness, the route's step order, the
//! bow detour's push block, stairs and cellar played in the emulator, Dungeon 3's treasure rules and bomb wall, and
//! Dungeon 4's push blocks (the Breakfast Room's stairs, 0x12's shutter).
#![cfg(feature = "zcore")]

mod common;

use common::{Counted, load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::enums::SwordKind;
use zelda::game::GameView;
use zelda::objectives::{
    CAVE_TREASURE_TILE, GameCompletion, Objective, ObjectiveKind, bomb_spot, doorways_kept_out, exit_is_correct_at,
    start_route, tiles_in_span,
};
use zelda::room::Target;
use zelda::room_entry::{ROOM_FLAGS_OW, ROOM_FLAGS_UW};
use zelda::room_state::room_flags;
use zelda::tables::{self, RAM_SIZE};
use zelda::{Action, ActionKind, Direction, GameMap, LoadOptions, MapLocation, Session, Var};

const ROUTE: &str = "d2first";

fn loc(level: u8, room: u8) -> MapLocation {
    MapLocation::new(level, room, false)
}

/// RAM images of named states, after load (Link controllable).
fn images(names: &[&str]) -> Option<Vec<Box<[u8; RAM_SIZE]>>> {
    let nes = open_core()?;
    let mut s = Session::new(Counted(nes, 0), Arc::new(GameMap::builtin()));
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    Some(
        names
            .iter()
            .map(|name| {
                s.load(&load_named_state(name), &LoadOptions::default(), &mut rng)
                    .unwrap();
                Box::new(*s.state().ram())
            })
            .collect(),
    )
}

/// Dungeon 1's key room 0x72 (off the route since round 31, so it has no start state) as the old route entered it:
/// from 1_73s round the statues and W through the doorway (`MOVE _ 4` each).
const INTO_1_72: &[(&str, usize)] = &[("MOVE N 4", 9), ("MOVE W 4", 17), ("MOVE N 4", 3), ("MOVE W 4", 7)];

/// The RAM image of a named state after `moves` (an action, how many times), played in the emulator.
fn walked_image(name: &str, moves: &[(&str, usize)]) -> Option<Box<[u8; RAM_SIZE]>> {
    let nes = open_core()?;
    let mut s = Session::new(Counted(nes, 0), Arc::new(GameMap::builtin()));
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    for &(action, times) in moves {
        for _ in 0..times {
            s.act(Action::parse(action).unwrap()).unwrap();
        }
    }
    Some(Box::new(*s.state().ram()))
}

fn view(map: &Arc<GameMap>, ram: &[u8; RAM_SIZE], frame: u64) -> GameView {
    GameView::new(ram, frame, false, map.clone())
}

fn set(ram: &mut [u8; RAM_SIZE], var: Var, value: u8) {
    ram[var.addr() as usize] = value;
}

/// No monsters (or anything else) in object slots 1-11.
fn clear_objects(ram: &mut [u8; RAM_SIZE]) {
    ram[tables::OBJ_ID.0 + 1..tables::OBJ_ID.0 + 12].fill(0);
}

fn show_treasure(ram: &mut [u8; RAM_SIZE], x: u8, y: u8) {
    set(ram, Var::TreasureFlag, 0);
    set(ram, Var::TreasureX, x);
    set(ram, Var::TreasureY, y);
}

fn completion(map: &Arc<GameMap>) -> GameCompletion {
    GameCompletion::new(map.clone(), ROUTE, None).unwrap()
}

/// Every exit target pays out as a correct exit into one of the next rooms (PBRS and exit rewards agree).
fn assert_targets_are_correct_exits(map: &GameMap, state: &GameView, objective: &Objective) {
    assert!(!objective.next_rooms.is_empty());
    for target in &objective.pbrs_targets {
        let Target::Tile(tile) = *target else {
            continue;
        };
        assert!(
            objective.next_rooms.iter().any(|&next| exit_is_correct_at(
                map,
                state.full_location(),
                tile,
                objective,
                next
            )),
            "target {tile:?} in {} is not a correct exit into {:?}",
            state.full_location(),
            objective.next_rooms
        );
    }
}

#[test]
fn unknown_route_names_the_known_ones() {
    let map = Arc::new(GameMap::builtin());
    let err = GameCompletion::new(map, "nope", None).unwrap_err();
    assert!(err.starts_with("Unknown route 'nope'"), "{err}");
    assert!(err.contains("\"d2first\""), "{err}");
}

/// F048: a step index past the route's end is an error, not a later panic.
#[test]
fn an_out_of_range_step_is_an_error() {
    let map = Arc::new(GameMap::builtin());
    let n = map.routes[ROUTE].len();
    let err = GameCompletion::new(map.clone(), ROUTE, Some(n)).unwrap_err();
    assert!(err.contains("out of range"), "{err}");
    assert!(GameCompletion::new(map, ROUTE, Some(n - 1)).is_ok());
}

#[test]
fn exit_spans_bound_targets_and_correct_exits() {
    let tiles = [(0, 9), (0, 10), (0, 11), (0, 12)];
    assert_eq!(
        tiles_in_span(&tiles, Some((10, 11)), Direction::W),
        [(0, 10), (0, 11)]
    );
    assert_eq!(tiles_in_span(&tiles, None, Direction::W), tiles);
    let top = [(14, 0), (15, 0), (16, 0), (17, 0)];
    assert_eq!(
        tiles_in_span(&top, Some((15, 16)), Direction::N),
        [(15, 0), (16, 0)]
    );
    assert_eq!(tiles_in_span(&top, Some((0, 3)), Direction::N), []);

    let map = GameMap::builtin();
    let from = loc(0, 0x5b);
    let to = loc(0, 0x5c);
    let objective = Objective {
        kind: ObjectiveKind::Move,
        targets: Default::default(),
        next_rooms: [to].into_iter().collect(),
        pbrs_targets: Default::default(),
        retreats: Default::default(),
        clips: false,
        wrap_ways: false,
        treasure_refused: false,
        drops_first: false,
        bag_drops: false,
        own_bombs: 0,
        bombs_ahead: 0,
        route_exit: None,
        labels: Vec::new(),
    };
    assert!(
        !exit_is_correct_at(&map, from, (31, 10), &objective, loc(0, 0x4b)),
        "not a next room"
    );
    // Entering a cave (no cardinal direction) is correct whenever the cave is a next room.
    let cave = MapLocation::new(0, 0x5b, true);
    let into_cave = Objective {
        next_rooms: [cave].into_iter().collect(),
        ..objective.clone()
    };
    assert!(exit_is_correct_at(&map, from, (0, 0), &into_cave, cave));
}

#[test]
fn dungeon_key_rooms_fight_then_treasure_then_leave_and_stay_collected() {
    let (Some(images), Some(key_room)) = (images(&["1_73s_0"]), walked_image("1_73s_0", INTO_1_72)) else {
        return;
    };
    let map = Arc::new(GameMap::builtin());
    let (key_room, start) = (&key_room, &images[0]);
    let key_view = view(&map, key_room, 0);
    assert_eq!(key_view.full_location(), loc(1, 0x72));
    assert_eq!(
        map.get(loc(1, 0x72)).unwrap().treasure.as_deref(),
        Some("key")
    );

    // From the D1 entrance without keys the route's own exit comes next (round 31, phase IX): no route step enters
    // a key room any more, so the key rooms the keyless way search finds (0x72, 0x74) meet none of the route's exits
    // from 0x73, and the route's first is taken: S out to 0:0x37, the door trick that opens the N door without a key.
    let mut no_keys = start.clone();
    set(&mut no_keys, Var::Keys, 0);
    let entrance = view(&map, &no_keys, 0);
    let first = completion(&map).objectives(None, &entrance);
    assert_eq!(first.kind, ObjectiveKind::Move);
    assert_eq!(first.next_rooms.iter().copied().collect::<Vec<_>>(), [loc(0, 0x37)]);
    assert_targets_are_correct_exits(&map, &entrance, &first);

    // In the key room: fight while monsters are up (the key drops when they're dead).
    let mut gc = completion(&map);
    let fight = gc.objectives(None, &key_view);
    assert!(!key_view.enemies.is_empty());
    assert_eq!(fight.kind, ObjectiveKind::Fight);
    assert!(
        fight.next_rooms.is_empty(),
        "no exit is correct before the key"
    );
    let enemy_tiles: Vec<Target> = if key_view.has_active_enemies() {
        key_view
            .active_enemies()
            .flat_map(|e| e.link_overlap_tiles())
            .map(Target::Tile)
            .collect()
    } else {
        // Still spawning: aim at where they are.
        key_view
            .enemies
            .iter()
            .flat_map(|e| e.link_overlap_tiles())
            .map(Target::Tile)
            .collect()
    };
    assert!(!enemy_tiles.is_empty() && enemy_tiles.iter().all(|t| fight.targets.contains(t)));
    // The key on the floor: go get it.
    let mut dropped = key_room.clone();
    clear_objects(&mut dropped);
    show_treasure(&mut dropped, 0x78, 0x98);
    let dropped = view(&map, &dropped, 10);
    let treasure = gc.objectives(Some(&key_view), &dropped);
    assert_eq!(treasure.kind, ObjectiveKind::Treasure);
    let tiles: Vec<Target> = dropped
        .treasure()
        .unwrap()
        .take_tiles(dropped.link_bounds())
        .into_iter()
        .map(Target::Tile)
        .collect();
    assert!(tiles.iter().all(|t| treasure.targets.contains(t)));
    assert!(treasure.next_rooms.is_empty());
    // Picked up: the room is done, leave toward the route.
    let mut taken = *dropped.ram();
    set(&mut taken, Var::TreasureFlag, 0xFF);
    set(&mut taken, Var::Keys, 1);
    let taken = view(&map, &taken, 20);
    let leave = gc.objectives(Some(&dropped), &taken);
    assert_eq!(leave.kind, ObjectiveKind::Move);
    assert!(!leave.next_rooms.contains(&loc(1, 0x72)));
    assert_targets_are_correct_exits(&map, &taken, &leave);
    // Back at the entrance with the key spent: the collected room is never the next room again.
    let again = gc.objectives(Some(&taken), &entrance);
    assert!(
        !again.next_rooms.contains(&loc(1, 0x72)),
        "{:?}",
        again.next_rooms
    );
    assert!(!again.next_rooms.is_empty());

    // The same knowledge comes from the persistent room flags of a fresh episode.
    let mut flagged = no_keys.clone();
    flagged[(ROOM_FLAGS_UW + 0x72) as usize] |= 0x10;
    assert_eq!(
        room_flags(&flagged, 0x72) & 0x10,
        0x10,
        "level 1 flags live at ROOM_FLAGS_UW"
    );
    let seeded = completion(&map).objectives(None, &view(&map, &flagged, 0));
    assert_eq!(seeded.next_rooms, again.next_rooms);
}

#[test]
fn map_and_compass_treasure_is_not_an_objective() {
    let Some(key_room) = walked_image("1_73s_0", INTO_1_72) else {
        return;
    };
    let mut map = GameMap::builtin();
    map.get_mut(loc(1, 0x72)).unwrap().treasure = Some("compass".into());
    let map = Arc::new(map);
    let mut ram = key_room.clone();
    clear_objects(&mut ram);
    show_treasure(&mut ram, 0x78, 0x98);
    let state = view(&map, &ram, 0);
    let objective = completion(&map).objectives(None, &state);
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert_targets_are_correct_exits(&map, &state, &objective);
}

#[test]
fn sword_cave_wants_the_sword_then_the_exit() {
    let Some(images) = images(&["0_77cave_0", "start"]) else {
        return;
    };
    let map = Arc::new(GameMap::builtin());
    let (cave, start) = (&images[0], &images[1]);
    let st = view(&map, cave, 0);
    assert!(st.in_cave() && st.sword() == SwordKind::None);

    // The sword on its stand.
    let mut on_stand = cave.clone();
    show_treasure(&mut on_stand, 0x78, 0x98);
    let on_stand = view(&map, &on_stand, 0);
    let objective = completion(&map).objectives(None, &on_stand);
    assert_eq!(objective.kind, ObjectiveKind::Treasure);
    let tiles: Vec<Target> = on_stand
        .treasure()
        .unwrap()
        .take_tiles(on_stand.link_bounds())
        .into_iter()
        .map(Target::Tile)
        .collect();
    assert!(tiles.iter().all(|t| objective.targets.contains(t)));
    // Not on screen (yet): the fixed cave treasure tile.
    let mut hidden = cave.clone();
    set(&mut hidden, Var::TreasureFlag, 0xFF);
    let objective = completion(&map).objectives(None, &view(&map, &hidden, 0));
    assert_eq!(objective.kind, ObjectiveKind::Treasure);
    assert!(
        objective
            .targets
            .contains(&Target::Tile(CAVE_TREASURE_TILE))
    );
    assert!(objective.next_rooms.is_empty());

    // With the sword: walk out south, back to the overworld room.
    let mut armed = cave.clone();
    set(&mut armed, Var::Sword, 1);
    let objective = completion(&map).objectives(None, &view(&map, &armed, 0));
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert_eq!(
        objective.next_rooms.iter().copied().collect::<Vec<_>>(),
        [loc(0, 0x77)]
    );

    // Outside: the cave is the objective without a sword, never with one.
    let outside = view(&map, start, 0);
    let objective = completion(&map).objectives(None, &outside);
    assert_eq!(objective.kind, ObjectiveKind::Cave);
    assert_eq!(
        objective.next_rooms.iter().copied().collect::<Vec<_>>(),
        [MapLocation::new(0, 0x77, true)]
    );
    let mut armed = start.clone();
    set(&mut armed, Var::Sword, 1);
    let armed = view(&map, &armed, 0);
    let objective = completion(&map).objectives(None, &armed);
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert!(!objective.next_rooms.iter().any(|r| r.in_cave));
    assert_targets_are_correct_exits(&map, &armed, &objective);
}

/// Link holds only the Dungeon 2 triforce, with `hearts` heart containers (full).
fn after_d2(ram: &mut [u8; RAM_SIZE], hearts: u8) {
    set(ram, Var::Triforce, 0b10);
    set(ram, Var::HeartsAndContainers, ((hearts - 1) << 4) | (hearts - 1));
}

/// The route's triforces in route order: Dungeon 2's first, though Dungeon 1's is closer.
#[test]
fn the_dungeon_2_triforce_comes_first() {
    let Some(images) = images(&["0_3cs_0"]) else {
        return;
    };
    let map = Arc::new(GameMap::builtin());
    let mut ram = images[0].clone();
    set(&mut ram, Var::Triforce, 0);
    let state = view(&map, &ram, 0);
    let objective = completion(&map).objectives(None, &state);
    assert_eq!(objective.kind, ObjectiveKind::Cave);
    assert_eq!(
        objective.next_rooms.iter().copied().collect::<Vec<_>>(),
        [loc(2, 0x7d)]
    );
}

/// After Dungeon 2: the bomb_secret rock wall of 0x2c is the cave entrance until the heart container is taken; the
/// take-any cave points at the heart (right ware); then the white sword (5 hearts) leads north, never back into 0x2c's
/// cave.
#[test]
fn heart_cave_then_white_sword() {
    let Some(images) = images(&["0_2ce_0"]) else {
        return;
    };
    let map = Arc::new(GameMap::builtin());
    let cave = MapLocation::new(0, 0x2c, true);
    let mut ram = images[0].clone();
    clear_objects(&mut ram);
    after_d2(&mut ram, 4);
    let state = view(&map, &ram, 0);
    assert_eq!(state.room().cave_tile, None, "the cave is hidden behind the rock wall");
    let mut gc = completion(&map);
    let objective = gc.objectives(None, &state);
    assert_eq!(objective.kind, ObjectiveKind::Cave);
    assert_eq!(objective.next_rooms.iter().copied().collect::<Vec<_>>(), [cave]);
    let secret: Vec<Target> = [(18, 12), (19, 12), (18, 13), (19, 13)]
        .into_iter()
        .map(Target::Tile)
        .collect();
    assert!(secret.iter().all(|t| objective.targets.contains(t)), "{:?}", objective.targets);

    // Inside the cave (game mode $0B): the heart container on the right, not the middle ware: the tiles Link takes it
    // from (round 40: X $98 exactly, Y within 5 of $98, asm:Cave_State2TalkOrShopOrDoorCharge).
    let mut inside = ram.clone();
    inside[0x12] = 0x0B;
    set(&mut inside, Var::TreasureFlag, 0xFF);
    let inside = view(&map, &inside, 0);
    assert!(inside.in_cave());
    let objective = gc.objectives(Some(&state), &inside);
    assert_eq!(objective.kind, ObjectiveKind::Treasure);
    assert_eq!(
        objective.targets.iter().copied().collect::<Vec<_>>(),
        [Target::Tile((19, 11)), Target::Tile((19, 12))]
    );

    // Heart taken (item flag set, 5 containers): the white sword is next, north through 0x1c.
    let mut taken = ram.clone();
    after_d2(&mut taken, 5);
    taken[ROOM_FLAGS_OW as usize + 0x2c] |= 0x10;
    let taken = view(&map, &taken, 0);
    let objective = gc.objectives(Some(&inside), &taken);
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert_eq!(
        objective.next_rooms.iter().copied().collect::<Vec<_>>(),
        [loc(0, 0x1c)]
    );
    assert_targets_are_correct_exits(&map, &taken, &objective);
}

/// Leaving 0x2c (not into its cave) before the heart container, or taking the potion instead, misses the heart: no
/// exit is correct any more (the chain ends the run on `missed`).
#[test]
fn missed_heart_has_no_correct_exit() {
    let Some(images) = images(&["0_2ce_0"]) else {
        return;
    };
    let map = Arc::new(GameMap::builtin());
    let mut ram = images[0].clone();
    clear_objects(&mut ram);
    after_d2(&mut ram, 4);
    let at_2c = view(&map, &ram, 0);
    let mut north = ram.clone();
    north[0xEB] = 0x1c;
    let north = view(&map, &north, 0);
    assert_eq!(north.full_location(), loc(0, 0x1c));

    let mut gc = completion(&map);
    gc.objectives(None, &at_2c);
    assert_eq!(gc.missed(), None);
    let objective = gc.objectives(Some(&at_2c), &north);
    assert!(gc.missed().is_some_and(|m| m.contains("without the heart container")));
    assert!(objective.next_rooms.is_empty());

    // The potion: the cave's item flag is set but the heart containers stayed at 4.
    let mut inside = ram.clone();
    inside[0x12] = 0x0B;
    let inside = view(&map, &inside, 0);
    let mut potion = inside.ram().clone();
    potion[ROOM_FLAGS_OW as usize + 0x2c] |= 0x10;
    let potion = view(&map, &potion, 0);
    let mut gc = completion(&map);
    gc.objectives(None, &inside);
    let objective = gc.objectives(Some(&inside), &potion);
    assert!(gc.missed().is_some_and(|m| m.contains("not the heart container")));
    assert!(objective.next_rooms.is_empty());
}

/// `ram` as if Link were in overworld/level room `room` (the room byte poked).
fn in_room(ram: &[u8; RAM_SIZE], room: u8) -> Box<[u8; RAM_SIZE]> {
    let mut ram = Box::new(*ram);
    ram[0xEB] = room;
    ram
}

/// Dungeon 1 follows the route's steps through the entrance 0x73 (round 31, the owner's door trick): entered from S
/// the first visit leaves S, out of the level to 0:0x37's mouth (the scroll opens the N key door for good), back in
/// from the mouth the second visit leaves N, though Link carries Dungeon 2's keys and the shortest way to the
/// triforce is N from the start.  The N door is `keep_out` until the step that leaves through it.
#[test]
fn dungeon_1_entrance_follows_the_route_steps() {
    let Some(images) = images(&["1_73s_0", "0_37c_0", "1_73s_v2_0"]) else {
        return;
    };
    let map = Arc::new(GameMap::builtin());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let from_s = view(&map, &images[0], 0);
    assert!(from_s.keys() > 0 && from_s.has_triforce(2), "Link brings Dungeon 2's keys and triforce");
    // Off the route (no step), the key-aware shortest way: N.
    let shortest = completion(&map).objectives(None, &from_s);
    assert_eq!(shortest.next_rooms.iter().copied().collect::<Vec<_>>(), [loc(1, 0x63)]);
    // From S (a training reset on `1_73s_0`, whose name spells the first visit): the first visit's step, S out of
    // the level; MOVE keeps out of the N door.
    let (route, step) = start_route(&map, loc(1, 0x73), Some("S"), Some(1), &mut rng, None, &from_s, true);
    assert_eq!((route.as_str(), step), (ROUTE, Some(46)));
    let mut gc = GameCompletion::new(map.clone(), &route, step).unwrap();
    let objective = gc.objectives(None, &from_s);
    assert_eq!(objective.next_rooms.iter().copied().collect::<Vec<_>>(), [loc(0, 0x37)]);
    assert_targets_are_correct_exits(&map, &from_s, &objective);
    assert_eq!(doorways_kept_out(&map, &from_s, &objective), Direction::N.value());
    // Out on 0:0x37 (step 47): back into the mouth.  Back in 0x73 (step 48): N, the door no longer kept out.
    let outside = view(&map, &images[1], 0);
    let objective = gc.objectives(Some(&from_s), &outside);
    assert_eq!((gc.step(), objective.next_rooms.iter().copied().collect::<Vec<_>>()), (Some(47), vec![loc(1, 0x73)]));
    let back = view(&map, &images[2], 0);
    let objective = gc.objectives(Some(&outside), &back);
    assert_eq!((gc.step(), objective.next_rooms.iter().copied().collect::<Vec<_>>()), (Some(48), vec![loc(1, 0x63)]));
    assert_targets_are_correct_exits(&map, &back, &objective);
    assert_eq!(doorways_kept_out(&map, &back, &objective), 0);
    // A reset on the second visit's state plays the same step.
    let (_, start) = start_route(&map, loc(1, 0x73), Some("S"), Some(2), &mut rng, None, &back, true);
    assert_eq!(start, Some(48), "a reset in the same room plays the same step");
}

/// 0x0a before the white sword: the cave is the objective and S (back to 0x1a) a retreat.  In 0x1a from N without
/// the white sword Link is off the route (the step leaving W needs it), so the objective sends him back N; with it,
/// W.
#[test]
fn lynel_room_retreat_and_return() {
    let Some(images) = images(&["0_0as_0"]) else {
        return;
    };
    let map = Arc::new(GameMap::builtin());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let at_0a = view(&map, &images[0], 0);
    assert_eq!(at_0a.sword(), SwordKind::Wood);
    let (route, step) = start_route(&map, loc(0, 0x0a), Some("S"), None, &mut rng, None, &at_0a, true);
    let mut gc = GameCompletion::new(map.clone(), &route, step).unwrap();
    let objective = gc.objectives(None, &at_0a);
    assert_eq!(objective.kind, ObjectiveKind::Cave);
    assert_eq!(
        objective.next_rooms.iter().copied().collect::<Vec<_>>(),
        [MapLocation::new(0, 0x0a, true)]
    );
    assert_eq!(objective.retreats.iter().copied().collect::<Vec<_>>(), [loc(0, 0x1a)]);

    let back = in_room(&images[0], 0x1a);
    let back = view(&map, &back, 0);
    let objective = gc.objectives(Some(&at_0a), &back);
    assert_eq!(gc.step(), None);
    assert_eq!(objective.next_rooms.iter().copied().collect::<Vec<_>>(), [loc(0, 0x0a)]);
    assert!(objective.retreats.is_empty());

    let mut armed = in_room(&images[0], 0x1a);
    set(&mut armed, Var::Sword, 2);
    let armed = view(&map, &armed, 0);
    let objective = completion(&map).objectives(Some(&at_0a), &armed);
    assert_eq!(objective.next_rooms.iter().copied().collect::<Vec<_>>(), [loc(0, 0x19)]);
}

/// Off the route, the objective prefers only the route exits of steps Link plays with his progress.  Without the
/// sword (he left 0x77 N instead of taking it: seed 1 of the sampled headless runs, Nov 11) every step but the
/// sword cave's needs it, so the way leads back to the cave rather than along the route; it used to lead him along
/// the route to 0x4d, whose route exit W and 0x4c's route exit E (taken there after Dungeon 2) then sent him back
/// and forth between the two, every crossing a correct exit, for 3 million frames.  With the sword, 0x4d entered
/// from W (off the route before Dungeon 2) still sends him W, onto the route.
#[test]
fn off_route_objectives_follow_only_the_route_steps_with_links_progress() {
    let Some(images) = images(&["0_4ds_0"]) else {
        return;
    };
    let map = Arc::new(GameMap::builtin());
    let room = |id: u8, sword: u8| {
        let mut ram = in_room(&images[0], id);
        clear_objects(&mut ram);
        set(&mut ram, Var::Sword, sword);
        ram
    };
    let next = |from: u8, to: u8, sword: u8| {
        let (prev, here) = (room(from, sword), room(to, sword));
        let objective = completion(&map).objectives(Some(&view(&map, &prev, 0)), &view(&map, &here, 0));
        objective.next_rooms.iter().copied().collect::<Vec<_>>()
    };
    assert_eq!(view(&map, &images[0], 0).sword(), SwordKind::Wood);
    assert_eq!(next(0x77, 0x67, 0), [loc(0, 0x77)], "0x67 from S without the sword: back to the cave");
    let (at_4c, at_4d) = (next(0x4d, 0x4c, 0), next(0x4c, 0x4d, 0));
    assert!(!(at_4c.contains(&loc(0, 0x4d)) && at_4d.contains(&loc(0, 0x4c))), "{at_4c:?} {at_4d:?}");
    assert!(!at_4d.contains(&loc(0, 0x4c)), "0x4d from W without the sword: {at_4d:?}");
    assert_eq!(next(0x4c, 0x4d, 1), [loc(0, 0x4c)], "0x4d from W with the sword: onto the route");
}

fn act<N: zelda::Nes>(s: &mut Session<N>, text: &str) -> zelda::Change {
    s.act(Action::parse(text).unwrap()).unwrap()
}

fn tiles(targets: &[(i32, i32)]) -> std::collections::BTreeSet<Target> {
    targets.iter().map(|&t| Target::Tile(t)).collect()
}

/// The bow detour in the emulator (the owner, Nov 9).  In 1:0x22 from E the objective points at the west block's push
/// spots while it is pending (pushing N Link stands half inside its lower row, pushing S above it), then at the
/// stairs; down them the bow cellar (1:0x7f, an in_cave room under its own id) is a Treasure objective with MOVE N/S
/// legal at the top of its left ladder; with the bow the way out is up that ladder (its N exit, the top row) to 0x22,
/// where the step out of the cellar leaves E.
#[test]
fn bow_detour_block_stairs_cellar_and_back() {
    let Some(nes) = open_core() else { return };
    let map = Arc::new(GameMap::builtin());
    let mut s = Session::new(Counted(nes, 0), map.clone());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    s.load(&load_named_state("1_22e_0"), &LoadOptions::default(), &mut rng)
        .unwrap();
    for _ in 0..30 {
        if act(&mut s, "WAIT 8").interrupt.is_none() {
            break;
        }
    }
    let entered = s.state().clone();
    assert!(entered.push_block_pending() && !entered.bow());
    let (route, step) = start_route(&map, loc(1, 0x22), Some("E"), None, &mut rng, None, &entered, true);
    let step = step.expect("0x22 from E is a route step");
    assert_eq!(map.routes[&route][step].exit, "cave");
    let mut gc = GameCompletion::new(map.clone(), &route, Some(step)).unwrap();
    let cellar = MapLocation::new(1, 0x7f, true);
    let objective = gc.objectives(None, &entered);
    assert_eq!(objective.next_rooms, [cellar].into_iter().collect());
    assert_eq!(objective.pbrs_targets, tiles(&[(12, 11), (12, 8)]));

    // Pushed S from above, the block opens the way: the stairs (top-left tile) are the target.
    let above = s
        .apply_ram(&[(Var::LinkX, 96), (Var::LinkY, 125), (Var::DoorwayDir, 0)])
        .clone();
    act(&mut s, "MOVE S 32");
    act(&mut s, "WAIT 16");
    assert!(!s.state().push_block_pending());
    let pushed = s.state().clone();
    let objective = gc.objectives(Some(&above), &pushed);
    assert_eq!(objective.pbrs_targets, tiles(&[(16, 10)]));

    // Down the stairs: the cellar is controllable once laid out, Link at the top of its left ladder.
    let beside = s.apply_ram(&[(Var::LinkX, 112), (Var::LinkY, 141)]).clone();
    act(&mut s, "MOVE E 16");
    let below = s.state().clone();
    assert_eq!(below.full_location(), cellar);
    assert!(below.in_cellar() && !below.in_cave() && below.peek(0x11) == 1);
    assert_eq!((below.link.position.x, below.link.position.y), (48, 93));
    let objective = gc.objectives(Some(&beside), &below);
    assert_eq!(gc.step(), Some(step + 1));
    assert_eq!(objective.kind, ObjectiveKind::Treasure);
    assert!(objective.next_rooms.is_empty());
    let bow = below.treasure().expect("the bow");
    assert!(bow.take_tiles(below.link_bounds()).into_iter().all(|t| objective.targets.contains(&Target::Tile(t))));
    assert_eq!(s.mask().directions(ActionKind::Move), [Direction::N, Direction::S]);
    assert_eq!(below.room().exits.get(Direction::N), Some(&[(6, 0)][..]));

    // On the bow's walkway: taken, the ladder out is the target.
    s.apply_ram(&[(Var::LinkX, 128), (Var::LinkY, 141)]);
    act(&mut s, "WAIT 4");
    let armed = s.state().clone();
    assert!(armed.bow());
    let objective = gc.objectives(Some(&below), &armed);
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert_eq!(objective.next_rooms, [loc(1, 0x22)].into_iter().collect());
    assert_eq!(objective.pbrs_targets, tiles(&[(6, 0)]));
    assert!(exit_is_correct_at(&map, cellar, (6, 0), &objective, loc(1, 0x22)));

    // Up the ladder: back in 0x22 below the reset block, the step out of the cellar leaves E.
    s.apply_ram(&[(Var::LinkX, 48), (Var::LinkY, 93)]);
    let top = s.state().clone();
    for _ in 0..10 {
        if act(&mut s, "MOVE N 16").changed_location() {
            break;
        }
    }
    let out = s.state().clone();
    assert_eq!(out.full_location(), loc(1, 0x22));
    assert_eq!((out.link.position.x, out.link.position.y), (96, 173));
    assert!(out.push_block_pending());
    let objective = gc.objectives(Some(&top), &out);
    assert_eq!(gc.step(), Some(step + 2));
    assert_eq!(objective.next_rooms, [loc(1, 0x23)].into_iter().collect());
}

/// The GameCompletion of the route step entering `level`:`room` from `entry` (as one-room training picks it).
fn route_step(map: &Arc<GameMap>, state: &GameView, level: u8, room: u8, entry: &str) -> GameCompletion {
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let (route, step) = start_route(map, loc(level, room), Some(entry), None, &mut rng, None, state, true);
    let step = step.unwrap_or_else(|| panic!("{level}:{room:#04x} from {entry} is a route step"));
    assert_eq!(map.routes[&route][step].location(), loc(level, room));
    GameCompletion::new(map.clone(), &route, Some(step)).unwrap()
}

fn d3_step(map: &Arc<GameMap>, state: &GameView, room: u8, entry: &str) -> GameCompletion {
    route_step(map, state, 3, room, entry)
}

/// The alternate 0x78 (routes.yaml `alternates`: 0x77 E -> 0x78 N -> 0x68 instead of 0x77 N -> 0x67 E -> 0x68) is a
/// way out of 0x77 at the game start (its step enters 0x78 from W, from 0x77).  0x68 also borders 0x78, but the
/// alternate doesn't start there: after Dungeon 1 (round 22: 0x58 S, 0x68 W, 0x67's secret cave) S into 0x78 is not a
/// correct exit (the state builder's explorer took it, and a chain would have).
#[test]
fn an_alternate_is_a_way_out_only_of_the_room_it_is_entered_from() {
    let Some(images) = images(&["0_77c_0", "0_68n_0"]) else { return };
    let map = Arc::new(GameMap::builtin());
    let start = view(&map, &images[0], 0);
    let objective = route_step(&map, &start, 0, 0x77, "cave").objectives(None, &start);
    assert_eq!(objective.next_rooms, [loc(0, 0x67), loc(0, 0x78)].into_iter().collect());

    let after_d1 = view(&map, &images[1], 0);
    assert_eq!(after_d1.triforce_pieces(), 2);
    let objective = route_step(&map, &after_d1, 0, 0x68, "N").objectives(None, &after_d1);
    assert_eq!(objective.next_rooms, [loc(0, 0x67)].into_iter().collect());
    assert!(!exit_is_correct_at(&map, loc(0, 0x68), (16, 21), &objective, loc(0, 0x78)));
}

/// Dungeon 2's 0x5e (`treasure: clear`, round 19): no treasure, yet the objective fights its Red Goriyas (no correct
/// exit while one lives, so leaving N early is a wrong exit) and heads N into 0x4e once they are dead.
#[test]
fn d2_goriya_room_is_cleared_before_leaving() {
    let Some(images) = images(&["2_5es_0"]) else {
        return;
    };
    let map = Arc::new(GameMap::builtin());
    let goriyas = view(&map, &images[0], 0);
    assert!(!goriyas.enemies.is_empty() && goriyas.treasure().is_none());
    let objective = route_step(&map, &goriyas, 2, 0x5e, "S").objectives(None, &goriyas);
    assert_eq!(objective.kind, ObjectiveKind::Fight);
    assert!(objective.next_rooms.is_empty());

    let mut ram = images[0].clone();
    clear_objects(&mut ram);
    let cleared = view(&map, &ram, 0);
    let objective = route_step(&map, &cleared, 2, 0x5e, "S").objectives(None, &cleared);
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert_eq!(objective.next_rooms, [loc(2, 0x4e)].into_iter().collect());
}

/// Dungeon 3's route-step treasure rules (the owner, Nov 9; Nov 11; round 23: 0x5b's last visit always takes) and bomb
/// reserve.  0x69 from N (`treasure: skip`) heads for the stairs down to the raft cellar past its Darknuts, where the
/// default rule (off the route) fights them for the bombs they guard; 0x5b from S (`skip`) leaves W at once; 0x5b from
/// W (the default, take) fights for its bombs and takes them whatever Link holds, then leaves E through its bomb wall
/// (round 22's `if_bombs_below: 6` flipped to the fight when a bomb spent at 6 left 5, with the wall open and the
/// Darknuts alive: decisions 2026-11-14).  The reserve is 6 from the dungeon's entrance on (`bomb_reserve`).
#[test]
fn d3_treasure_rules_skip_and_take_on_the_last_pass() {
    let Some(images) = images(&["3_69n_0", "3_5bs_0", "3_5bw_0"]) else {
        return;
    };
    let map = Arc::new(GameMap::builtin());
    let darknuts = view(&map, &images[0], 0);
    assert!(!darknuts.enemies.is_empty() && darknuts.treasure().is_none());
    let objective = d3_step(&map, &darknuts, 0x69, "N").objectives(None, &darknuts);
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert_eq!(objective.next_rooms, [MapLocation::new(3, 0x0f, true)].into_iter().collect());
    assert_eq!(objective.pbrs_targets, tiles(&[(26, 10)]));
    assert_eq!(completion(&map).objectives(None, &darknuts).kind, ObjectiveKind::Fight);

    let central = view(&map, &images[1], 0);
    assert!(!central.enemies.is_empty());
    let mut central_step = d3_step(&map, &central, 0x5b, "S");
    assert_eq!(central_step.bomb_reserve(), 6);
    let objective = central_step.objectives(None, &central);
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert_eq!(objective.next_rooms, [loc(3, 0x5a)].into_iter().collect());

    for bombs in [0, 5, 6, 8] {
        let mut ram = images[2].clone();
        set(&mut ram, Var::Bombs, bombs);
        let state = view(&map, &ram, 0);
        assert!(!state.enemies.is_empty());
        let objective = d3_step(&map, &state, 0x5b, "W").objectives(None, &state);
        assert_eq!(objective.kind, ObjectiveKind::Fight, "{bombs} bombs");
        assert!(objective.next_rooms.is_empty(), "{bombs} bombs");
    }
    // The Darknuts dead and their bombs on the floor: taken whatever Link holds.
    for bombs in [5, 6, 8] {
        let mut ram = images[2].clone();
        clear_objects(&mut ram);
        show_treasure(&mut ram, 120, 141);
        set(&mut ram, Var::Bombs, bombs);
        let state = view(&map, &ram, 0);
        let objective = d3_step(&map, &state, 0x5b, "W").objectives(None, &state);
        assert_eq!(objective.kind, ObjectiveKind::Treasure, "{bombs} bombs, treasure showing");
    }
}

/// Dungeon 3's 0x4c (round 22: entered from S) leaves E through an intact bomb wall into Manhandla's room: the
/// objective's target is the wall's bomb spot (16 px short of its hotspot), a bomb placed from it facing E opens the
/// wall, and the target becomes the open doorway, a correct exit into 0x4d that Link walks through.
#[test]
fn d3_bomb_wall_exit_targets_its_bomb_spot_then_the_doorway() {
    let Some(nes) = open_core() else { return };
    let map = Arc::new(GameMap::builtin());
    let mut s = Session::new(Counted(nes, 0), map.clone());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    s.load(&load_named_state("3_4cs_0"), &LoadOptions::default(), &mut rng)
        .unwrap();
    for _ in 0..30 {
        if act(&mut s, "WAIT 8").interrupt.is_none() {
            break;
        }
    }
    let entered = s.state().clone();
    let walls: Vec<Direction> = entered.bomb_walls().iter().map(|w| w.wall_direction).collect();
    assert_eq!(walls, [Direction::E]);
    let mut gc = d3_step(&map, &entered, 0x4c, "S");
    let boss = loc(3, 0x4d);
    let objective = gc.objectives(None, &entered);
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert_eq!(objective.next_rooms, [boss].into_iter().collect());
    assert_eq!(objective.pbrs_targets, tiles(&[(24, 10)]));
    assert_eq!(bomb_spot(entered.room(), Direction::E), (24, 10));

    // On the bomb spot (16 px short of the hotspot (0xD0, 0x8D)) facing E with a bomb: the wall opens.
    s.apply_ram(&[
        (Var::LinkX, 0xC0),
        (Var::LinkY, 0x8D),
        (Var::LinkDirection, 1),
        (Var::Bombs, 1),
        (Var::HeartsAndContainers, 0x55),
        (Var::PartialHearts, 0xFF),
    ]);
    assert_eq!(s.state().link.tile(), (24, 10));
    act(&mut s, "BOMB E");
    for _ in 0..10 {
        if s.state().bomb_walls().is_empty() {
            break;
        }
        act(&mut s, "WAIT 16");
    }
    let open = s.state().clone();
    assert!(open.bomb_walls().is_empty(), "the bomb opened the E wall");
    let objective = gc.objectives(Some(&entered), &open);
    assert_eq!(objective.next_rooms, [boss].into_iter().collect());
    assert_eq!(objective.pbrs_targets, tiles(&[(31, 10)]));
    assert!(exit_is_correct_at(&map, loc(3, 0x4c), (31, 10), &objective, boss));
    // Walk through (back on the doorway row: the Zols may have knocked him off it while the bomb ticked).
    s.apply_ram(&[(Var::LinkX, 0xC0), (Var::LinkY, 0x8D)]);
    for _ in 0..10 {
        if act(&mut s, "MOVE E 16").changed_location() {
            break;
        }
    }
    assert_eq!(s.state().full_location(), boss);
}

/// F189: a completion without a route step drops every finished waypoint before its first objective (the 0x2c heart
/// and the bow are done in 1_23w_0): the first objective already equals the one with the state's own step.
#[test]
fn a_stepless_completion_drops_every_finished_waypoint_at_once() {
    let Some(images) = images(&["1_23w_0"]) else { return };
    let map = Arc::new(GameMap::builtin());
    let state = view(&map, &images[0], 0);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let (route, step) = start_route(&map, loc(1, 0x23), Some("W"), None, &mut rng, None, &state, true);
    assert!(step.is_some());
    let with_step = GameCompletion::new(map.clone(), &route, step).unwrap().objectives(None, &state);
    let stepless = GameCompletion::new(map.clone(), &route, None).unwrap().objectives(None, &state);
    assert_eq!(with_step.next_rooms, [loc(1, 0x33)].into());
    assert_eq!(stepless.next_rooms, with_step.next_rooms);
}

/// F026: leaving a room whose treasure (0x33's key, on its Stalfos) still lies there for a room whose treasure is
/// pending does not mark the new room's treasure as taken: the chain's objective equals a fresh episode's (0x23's
/// key fight; it was 0x44's boomerang fight until the route crossed 0x44, Dec 13).
#[test]
fn a_treasure_left_behind_does_not_take_the_next_rooms() {
    let Some(images) = images(&["1_33s_0", "1_23s_0"]) else { return };
    let map = Arc::new(GameMap::builtin());
    let (a, b) = (view(&map, &images[0], 0), view(&map, &images[1], 100));
    assert!(a.treasure().is_some(), "the key lies in 0x33");
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let (route, step_a) = start_route(&map, loc(1, 0x33), Some("S"), None, &mut rng, None, &a, true);
    let (_, step_b) = start_route(&map, loc(1, 0x23), Some("S"), None, &mut rng, None, &b, true);
    let mut chain = GameCompletion::new(map.clone(), &route, step_a).unwrap();
    chain.objectives(None, &a);
    let walked = chain.objectives(Some(&a), &b);
    let fresh = GameCompletion::new(map.clone(), &route, step_b).unwrap().objectives(None, &b);
    assert_eq!(fresh.kind, ObjectiveKind::Fight);
    assert_eq!((walked.kind, walked.next_rooms), (fresh.kind, fresh.next_rooms));
}

/// A session in the Dungeon 4 start state `name`, at its first controllable frame, with the completion of its
/// d2first step.
fn d4_room(map: &Arc<GameMap>, name: &str, room: u8, entry: &str) -> Option<(Session<Counted>, GameCompletion)> {
    dungeon_room(map, name, 4, room, entry)
}

/// A session in the start state `name` (Link in `level`'s `room`, come in from `entry`), at its first controllable
/// frame, with the completion of its d2first step.
fn dungeon_room(
    map: &Arc<GameMap>,
    name: &str,
    level: u8,
    room: u8,
    entry: &str,
) -> Option<(Session<Counted>, GameCompletion)> {
    route_room(map, name, level, room, entry, None)
}

/// [`dungeon_room`] on `route`'s step (None: d2first, the route of bare state names), the session on that route's own
/// map ([`GameMap::route_map`]), as the environment plays it.
fn route_room(
    map: &Arc<GameMap>,
    name: &str,
    level: u8,
    room: u8,
    entry: &str,
    route: Option<&str>,
) -> Option<(Session<Counted>, GameCompletion)> {
    let map = &route.map_or_else(|| map.clone(), |r| map.route_map(r));
    let nes = open_core()?;
    let mut s = Session::new(Counted(nes, 0), map.clone());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    s.load(&load_named_state(name), &LoadOptions::default(), &mut rng).unwrap();
    for _ in 0..30 {
        if act(&mut s, "WAIT 8").interrupt.is_none() {
            break;
        }
    }
    let (played, step) = start_route(map, loc(level, room), Some(entry), None, &mut rng, route, s.state(), true);
    assert_eq!(played, route.unwrap_or("d2first"));
    let gc = GameCompletion::new(map.clone(), &played, step).unwrap();
    Some((s, gc))
}

/// The way down `wavefront` from `from` as the `target` observation follows it: each step to the neighbour, N S W E,
/// Link can move to whose distance plus the step's cost (1 + the room's `path_costs` there) is lowest and no more
/// than his own; the target tile last.
fn descent(room: &zelda::room::Room, wavefront: &zelda::room::Wavefront, from: (i32, i32)) -> Vec<(i32, i32)> {
    let mut path = vec![from];
    let mut here = from;
    while let Some(d) = wavefront.get(here).filter(|&d| d > 0) {
        let next = [(Direction::N, (0, -1)), (Direction::S, (0, 1)), (Direction::W, (-1, 0)), (Direction::E, (1, 0))]
            .into_iter()
            .filter(|&(dir, _)| room.can_move(here.0, here.1, dir))
            .map(|(_, (dx, dy))| (here.0 + dx, here.1 + dy))
            .filter_map(|t| Some((wavefront.get(t)? + 1 + room.path_cost(t.0, t.1), t)))
            .filter(|&(cost, _)| cost <= d)
            .min_by_key(|&(cost, _)| cost);
        let Some((_, next)) = next else { break };
        path.push(next);
        here = next;
    }
    path
}

/// Dungeon 5's 0x37 S to N (round 25): the objective's way crosses at X `$70` (Link's tile column 14, one ladder
/// crossing), the owner's column, not straight up at `$78` (two crossings, through the middle pocket where the
/// chain's Darknuts spawn): game.yaml `path_costs` charges tile columns 15-16 in rows 6-15.  The room without
/// them goes straight up column 15.
#[test]
fn d5_0x37_is_crossed_at_x70() {
    let map = Arc::new(GameMap::builtin());
    let Some((s, mut gc)) = dungeon_room(&map, "5_37s_0", 5, 0x37, "S") else { return };
    let state = s.state().clone();
    assert!(state.ladder());
    let objective = gc.objectives(None, &state);
    let targets: Vec<Target> = objective.pbrs_targets.iter().copied().collect();
    let start = state.link.tile();
    let middle = |path: &[(i32, i32)]| -> Vec<i32> {
        let mut cols: Vec<i32> = path.iter().filter(|t| (6..=15).contains(&t.1)).map(|t| t.0).collect();
        cols.dedup();
        cols
    };
    let room = state.room();
    let costed = descent(room, &room.wavefront(&targets, &[], &[], objective.clips), start);
    assert_eq!(middle(&costed), [14], "{costed:?}");
    assert_eq!(costed.last().map(|t| t.0), Some(15), "on to the N door: {costed:?}");
    let plain = zelda::room::Room::new(state.full_location(), state.current_tiles(), true);
    let straight = descent(&plain, &plain.wavefront(&targets, &[], &[], objective.clips), start);
    assert_eq!(middle(&straight), [15], "{straight:?}");
    assert_eq!(costed.len(), straight.len() + 2, "two tiles longer");
}

/// Dungeon 3's 0x69 (round 40, the owner's line; decisions 2026-11-23 "3:0x69 is crossed by a line"): in by the N
/// door, E along the top row (tile row 4) to the block wall (column 18), S down that column to the stairs' row (row
/// 10), E to the stairs (26, 10); out from the cellar's exit spot (12, 10), N up column 12 to the top row, E to the
/// door's column 15 and N.  game.yaml's d3first `path_costs` charge every floor tile off the two lines, so the
/// objective's way (the `target` observation, PBRS) is the line on each pass; the plain floor has other ways as short.
#[test]
fn d3_0x69_is_crossed_by_the_line() {
    let map = Arc::new(GameMap::builtin());
    let way = |name: &str, entry: &str| {
        let (s, mut gc) = route_room(&map, name, 3, 0x69, entry, Some("d3first"))?;
        let state = s.state().clone();
        let objective = gc.objectives(None, &state);
        assert_ne!(objective.kind, ObjectiveKind::Fight, "{name}: crossed, no fight");
        let targets: Vec<Target> = objective.pbrs_targets.iter().copied().collect();
        let room = state.room();
        let costed = descent(room, &room.wavefront(&targets, &[], &[], objective.clips), state.link.tile());
        let plain = zelda::room::Room::new(state.full_location(), state.current_tiles(), true);
        let straight = descent(&plain, &plain.wavefront(&targets, &[], &[], objective.clips), state.link.tile());
        Some((costed, straight))
    };
    let Some((inward, plain_in)) = way("d3first_3_69n_0", "N") else { return };
    assert_eq!(corners(&inward), [(15, 2), (15, 4), (18, 4), (18, 10), (26, 10)], "{inward:?}");
    assert_ne!(corners(&plain_in), corners(&inward), "the plain floor's way is another: {plain_in:?}");
    assert_eq!(inward.len(), plain_in.len(), "as short");
    let Some((outward, _)) = way("d3first_3_69c_0", "cave") else { return };
    let out = corners(&outward);
    assert_eq!(out[..3], [(12, 10), (12, 4), (15, 4)], "{outward:?}");
    assert!(outward[outward.iter().position(|&t| t == (15, 4)).unwrap()..].iter().all(|t| t.0 == 15),
            "N up the door's column: {outward:?}");
}

/// `d2first` crosses 3:0x69 too (the shared block `dungeon-3`) and keeps the room it was trained on: the line's
/// `path_costs` are `d3first`'s only (game.yaml `routes: [d3first]`), so `d2first`'s step there has the objective it
/// had before round 40 (35739cc0: the same kind and targets), no cost on any floor tile, and the plain room's way down
/// (the corners pinned: not the line's).
#[test]
fn d2first_crosses_3_0x69_as_before_the_line() {
    let map = Arc::new(GameMap::builtin());
    let mut got = Vec::new();
    for (name, entry) in [("3_69n_0", "N"), ("3_69c_0", "cave")] {
        let Some((s, mut gc)) = dungeon_room(&map, name, 3, 0x69, entry) else { return };
        let state = s.state().clone();
        let objective = gc.objectives(None, &state);
        let mut targets: Vec<Target> = objective.pbrs_targets.iter().copied().collect();
        targets.sort();
        let room = state.room();
        assert!((0..32).all(|x| (0..22).all(|y| room.path_cost(x, y) == 0)), "{name}: no path cost on d2first");
        let way = descent(room, &room.wavefront(&targets, &[], &[], objective.clips), state.link.tile());
        let plain = zelda::room::Room::new(state.full_location(), state.current_tiles(), true);
        assert_eq!(way, descent(&plain, &plain.wavefront(&targets, &[], &[], objective.clips), state.link.tile()));
        got.push(format!("{name}: {:?} {targets:?} {:?}", objective.kind, corners(&way)));
    }
    assert_eq!(got, [
        "3_69n_0: Move [Tile((26, 10))] [(15, 2), (15, 10), (26, 10)]",
        "3_69c_0: Move [Tile((15, 0))] [(12, 10), (12, 3), (15, 3), (15, -1)]",
    ]);
}

/// The corners of a tile path, its first and last tiles included.
fn corners(path: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let mut out = vec![path[0]];
    for w in path.windows(3) {
        if (w[1].0 - w[0].0, w[1].1 - w[0].1) != (w[2].0 - w[1].0, w[2].1 - w[1].1) {
            out.push(w[1]);
        }
    }
    out.push(*path.last().unwrap());
    out
}

/// Empties the monster slots except Bubbles (they never die and don't count) and lets the game notice.
fn kill_monsters(s: &mut Session<Counted>) {
    for slot in 1..11usize {
        if !(0x2B..=0x2D).contains(&s.state().ram()[tables::OBJ_ID.0 + slot]) {
            zelda::Nes::poke(s.nes_mut(), (tables::OBJ_ID.0 + slot) as u16, 0);
        }
    }
    for _ in 0..4 {
        act(s, "WAIT 16");
    }
}

/// Pushes the room's block E from the tile W of it and waits until it has slid into place (the stairs appear, or
/// the shutter opens, only then); true once it moved.
fn push_east(s: &mut Session<Counted>) -> bool {
    let block = s.state().push_block_tiles();
    let (col, row) = (block[0].0, block[0].1);
    s.apply_ram(&[(Var::LinkX, (col * 8 - 16) as u8), (Var::LinkY, (0x3D + row * 8) as u8)]);
    for _ in 0..6 {
        act(s, "MOVE E 16");
        if !s.state().push_block_pending() {
            for _ in 0..6 {
                act(s, "WAIT 16");
            }
            return true;
        }
    }
    false
}

/// The four tiles a block at (12, 10) is pushed from: W of it (pushing E), E of it, above it, and half inside its
/// lower row (pushing N).
const PUSH_SPOTS: [(i32, i32); 4] = [(10, 10), (14, 10), (12, 8), (12, 11)];

/// Dungeon 4's Breakfast Room (0x32) on the way to the ladder: the stairs are not there until the block moves, and
/// the block doesn't move while a Like Like or a Zol lives.  So: fight, then the push spots, then the stairs.
#[test]
fn d4_breakfast_room_fights_then_pushes_the_block_for_its_stairs() {
    let map = Arc::new(GameMap::builtin());
    let Some((mut s, mut gc)) = d4_room(&map, "4_32w_0", 0x32, "W") else { return };
    let cellar = MapLocation::new(4, 0x60, true);
    let entered = s.state().clone();
    assert!(entered.push_block_pending() && entered.room().stairs_tiles().is_empty());
    assert_eq!(entered.enemies.len(), 4, "two Like Likes and two Zols; the Bubbles aren't monsters");
    assert_eq!(gc.objectives(None, &entered).kind, ObjectiveKind::Fight);

    kill_monsters(&mut s);
    let clear = s.state().clone();
    assert!(clear.enemies.is_empty() && clear.push_block_pending());
    let objective = gc.objectives(Some(&entered), &clear);
    assert_eq!((objective.kind, objective.next_rooms.clone()), (ObjectiveKind::Move, [cellar].into()));
    assert_eq!(objective.pbrs_targets, tiles(&PUSH_SPOTS));

    assert!(push_east(&mut s), "the block moves once the room is clear");
    let pushed = s.state().clone();
    assert_eq!(pushed.room().stairs_tiles(), [(26, 4)], "the stairs appear in the top right");
    let objective = gc.objectives(Some(&clear), &pushed);
    assert_eq!((objective.pbrs_targets, objective.next_rooms), (tiles(&[(26, 4)]), [cellar].into()));
}

/// Dungeon 4's 0x12 on the way to Gleeok (round 22: entered from N): its block opens the E shutter (game.yaml
/// `push_block_opens: E`), once the Vires are dead.  Fight, then the push spots, then the open door.
#[test]
fn d4_push_block_opens_the_shutter_to_the_boss() {
    let map = Arc::new(GameMap::builtin());
    let Some((mut s, mut gc)) = d4_room(&map, "4_12n_0", 0x12, "N") else { return };
    let boss = loc(4, 0x13);
    let entered = s.state().clone();
    assert!(entered.is_door_barred(Direction::E) && entered.push_block_pending());
    assert_eq!((entered.enemies.len(), gc.objectives(None, &entered).kind), (5, ObjectiveKind::Fight));

    kill_monsters(&mut s);
    let clear = s.state().clone();
    assert!(clear.is_door_barred(Direction::E), "killing them opens nothing here");
    let objective = gc.objectives(Some(&entered), &clear);
    assert_eq!((objective.kind, objective.next_rooms.clone()), (ObjectiveKind::Move, [boss].into()));
    assert_eq!(objective.pbrs_targets, tiles(&PUSH_SPOTS));

    assert!(push_east(&mut s));
    let open = s.state().clone();
    let door = open.room().tile(28, 10);
    assert!(!open.is_door_barred(Direction::E), "the pushed block opened the shutter (door tile {door:#04x})");
    assert!(open.room().exits.contains(Direction::E), "door tile {door:#04x}");
    let objective = gc.objectives(Some(&clear), &open);
    assert_eq!(objective.next_rooms, [boss].into());
    // The push spots are gone; the target is the E side (the wavefront reads the open door from the room).
    assert_eq!(objective.pbrs_targets, [Target::Dir(Direction::E)].into());
    assert!(exit_is_correct_at(&map, loc(4, 0x12), (31, 10), &objective, boss));
    s.apply_ram(&[(Var::LinkX, 0xC0), (Var::LinkY, 0x8D)]);
    for _ in 0..10 {
        if act(&mut s, "MOVE E 16").changed_location() {
            break;
        }
    }
    assert_eq!(s.state().full_location(), boss, "through the opened shutter into Gleeok's room");
}

/// The dock of 0x55 after Dungeon 3: with the raft the step's exit N is the raft crossing, and the target is the
/// dock tile, not the room's edge.
#[test]
fn d4_raft_exit_targets_the_dock() {
    let Some(nes) = open_core() else { return };
    let map = Arc::new(GameMap::builtin());
    let mut s = Session::new(Counted(nes, 0), map.clone());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    s.load(&load_named_state("0_55s_0"), &LoadOptions::default(), &mut rng).unwrap();
    for _ in 0..30 {
        if act(&mut s, "WAIT 8").interrupt.is_none() {
            break;
        }
    }
    let state = s.state().clone();
    assert!(state.raft() && !state.ladder());
    let (route, step) = start_route(&map, loc(0, 0x55), Some("S"), None, &mut rng, None, &state, true);
    assert_eq!(route, "d2first");
    let objective = GameCompletion::new(map.clone(), &route, step).unwrap().objectives(None, &state);
    assert_eq!(objective.next_rooms, [loc(0, 0x45)].into());
    assert_eq!(objective.pbrs_targets, tiles(&[(16, 8)]));
}

/// Dungeon 4's 0x30 (from S, step 110, the ladder given): row 2 is water from wall to wall before the N door
/// (zelda-asm `docs/level-4.md` "What it changes"; round 21's route no longer goes that way, chains still can).
/// With the ladder the wavefront to the N door reaches Link and walking N crosses; without it (InvLadder 0) the
/// wavefront doesn't reach him and Link stops at the water, as the game makes him.
#[test]
fn d4_the_ladder_crosses_the_water_row_of_0x30() {
    let map = Arc::new(GameMap::builtin());
    let Some((mut s, _)) = d4_room(&map, "4_30s_0", 0x30, "S") else { return };
    kill_monsters(&mut s);
    let reaches = |state: &GameView| {
        state.room().wavefront(&[Target::Dir(Direction::N)], &[], &[Direction::N], false).get(state.link.tile()).is_some()
    };
    let with = s.apply_ram(&[(Var::StepLadder, 1)]).clone();
    assert!(with.ladder() && reaches(&with));
    let without = s.apply_ram(&[(Var::StepLadder, 0)]).clone();
    assert!(!reaches(&without), "without the ladder the N door is cut off");

    s.apply_ram(&[(Var::LinkX, 0x78), (Var::LinkY, 0x8D), (Var::StepLadder, 1)]);
    for _ in 0..4 {
        if act(&mut s, "MOVE N 16").changed_location() {
            break;
        }
    }
    let crossed = s.state();
    assert!(
        crossed.link.position.y <= 0x6D || crossed.full_location() == loc(4, 0x20),
        "Link at {:?} in {:?}",
        crossed.link.position,
        crossed.full_location()
    );

    let Some((mut s, _)) = d4_room(&map, "4_30s_0", 0x30, "S") else { return };
    kill_monsters(&mut s);
    s.apply_ram(&[(Var::LinkX, 0x78), (Var::LinkY, 0x8D), (Var::StepLadder, 0)]);
    for _ in 0..4 {
        act(&mut s, "MOVE N 16");
    }
    let stopped = s.state();
    assert!(stopped.link.position.y >= 0x85, "Link at {:?}", stopped.link.position);
    assert!(!stopped.can_link_move(Direction::N));
}

/// 0x31 back from E with the ladder (step 115): the four single water squares on the door line are a shortcut to
/// the W door, shorter than the winding land path the wavefront takes without the ladder.
#[test]
fn d4_the_ladder_shortens_0x31() {
    let map = Arc::new(GameMap::builtin());
    let Some((mut s, _)) = d4_room(&map, "4_31e_0", 0x31, "E") else { return };
    kill_monsters(&mut s);
    let distance = |state: &GameView| {
        state
            .room()
            .wavefront(&[Target::Dir(Direction::W)], &[], &[Direction::W], false)
            .get(state.link.tile())
            .expect("the W door is reachable either way")
    };
    let with = s.state().clone();
    assert!(with.ladder());
    let without = s.apply_ram(&[(Var::StepLadder, 0)]).clone();
    let (short, long) = (distance(&with), distance(&without));
    assert!(short < long, "with the ladder {short}, without {long}");
}

/// 2.0.4.0's clock rule (`GameView::monster_beyond_walk`), on 4:0x31 without the ladder (its first visit) and the
/// two stuck games' frozen Red Keese: Link on the floor column at ($A0, $A5), the Keese 32 pixels W across the water
/// at ($80, $B2) (seed 1097) or by the W door at ($2A, $96) (seed 1150): both a long walk away. The same Keese on his
/// own column, or on the floor beside him, is not.
#[test]
fn d4_a_keese_beyond_0x31s_water_is_a_long_walk() {
    let Some(images) = images(&["4_31w_0"]) else { return };
    let map = Arc::new(GameMap::builtin());
    let with_keese = |x: u8, y: u8| {
        let mut ram = images[0].clone();
        clear_objects(&mut ram);
        set(&mut ram, Var::StepLadder, 0);
        set(&mut ram, Var::LinkX, 0xA0);
        set(&mut ram, Var::LinkY, 0xA5);
        ram[tables::OBJ_ID.0 + 1] = zelda::enums::enemy::RED_KEESE;
        (ram[tables::OBJ_POS_X.0 + 1], ram[tables::OBJ_POS_Y.0 + 1], ram[tables::OBJ_SPAWN_STATE.0 + 1]) = (x, y, 0);
        view(&map, &ram, 0)
    };
    for (x, y, far) in [(0x80, 0xB2, true), (0x2A, 0x96, true), (0xA0, 0x85, false), (0xB0, 0xAD, false)] {
        let state = with_keese(x, y);
        assert_eq!(state.active_enemies().count(), 1, "({x:02X},{y:02X})");
        assert_eq!(state.monster_beyond_walk(), far, "Keese at ({x:02X},{y:02X})");
        let (own, there) = (state.link.tile(), state.enemies[0].tile());
        let from_link = state.room().step_wavefront(&[Target::Tile(own)]);
        let walk = state.enemies[0].link_overlap_tiles().into_iter().filter_map(|t| from_link.get(t)).min();
        let line = (there.0 - own.0).abs() + (there.1 - own.1).abs();
        eprintln!("Keese at ({x:02X},{y:02X}): walk {walk:?}, line {line}");
    }
}

/// Keese the clock froze in 4:0x31 ([`GameView::clock_strands`]): one over the water of its SW corner no swing reaches
/// from any floor, one in the NW corner is within reach, one across the water from Link is a long walk away, no more;
/// and none strands without the clock.
#[test]
fn d4_a_keese_frozen_out_of_every_swings_reach_strands_the_fight() {
    let Some(images) = images(&["4_31w_0"]) else { return };
    let map = Arc::new(GameMap::builtin());
    for (x, y, clock, strands) in [
        (0x20u8, 0xBDu8, 1u8, true),
        (0x20, 0xBD, 0, false),
        (0x20, 0x5D, 1, false),
        (0x80, 0xB2, 1, false),
        (0xA0, 0x85, 1, false),
        (0xB0, 0xAD, 1, false),
    ] {
        let mut ram = images[0].clone();
        clear_objects(&mut ram);
        for (var, value) in [(Var::StepLadder, 0), (Var::LinkX, 0xA0), (Var::LinkY, 0xA5), (Var::Clock, clock)] {
            set(&mut ram, var, value);
        }
        ram[tables::OBJ_ID.0 + 1] = zelda::enums::enemy::RED_KEESE;
        (ram[tables::OBJ_POS_X.0 + 1], ram[tables::OBJ_POS_Y.0 + 1], ram[tables::OBJ_SPAWN_STATE.0 + 1]) = (x, y, 0);
        assert_eq!(view(&map, &ram, 0).clock_strands(), strands, "Keese at ({x:02X},{y:02X}), clock {clock}");
    }
}

/// [`zelda::game::swing_hits`] against the game: a hand held by the clock at every place along the W wall near Link, his
/// sword to every side: hit (its HP falls or it dies) exactly where the rule says.
#[test]
fn a_swing_hits_a_frozen_hand_where_the_rule_says() {
    let map = Arc::new(GameMap::builtin());
    let Some((mut s, _)) = route_room(&map, "d3first_7_0dw_0", 7, 0x0d, "W", Some("d3first")) else { return };
    // One heart of all: no beam.
    let hearts = s.state().ram()[0x66F] & 0xF0;
    zelda::Nes::poke(s.nes_mut(), 0x66F, hearts);
    s.apply_ram(&[(Var::LinkX, 0x20), (Var::LinkY, 0x9D), (Var::Clock, 1)]);
    let wallmaster = zelda::enums::enemy::WALLMASTER;
    for slot in 1..=8usize {
        zelda::Nes::poke(s.nes_mut(), (tables::OBJ_ID.0 + slot) as u16, if slot == 4 { wallmaster } else { 0 });
    }
    let base = s.snapshot();
    let mut hits = 0;
    for (facing, name) in [(Direction::N, "N"), (Direction::S, "S"), (Direction::W, "W"), (Direction::E, "E")] {
        for (x, y) in (0..=0x40).step_by(3).flat_map(|x| (0x80..=0xD0).step_by(5).map(move |y| (x, y))) {
            s.restore(&base);
            for (address, value) in [(0xACu16, 1u8), (0x70, x), (0x84, y), (0x405, 0), (0x485, 0x20), (0x4F0, 0)] {
                zelda::Nes::poke(s.nes_mut(), address + 4, value);
            }
            s.apply_ram(&[(Var::Clock, 1)]);
            let link = s.state().link.position;
            act(&mut s, &format!("SWORD {name}"));
            let ram = s.state().ram();
            let hit = ram[0x485 + 4] != 0x20 || ram[0x34F + 4] != wallmaster;
            let place = (s.state().link.position.x, s.state().link.position.y);
            assert_eq!(place, (link.x, link.y), "he swings where he stands");
            let rule = zelda::game::swing_hits(place, (i32::from(x), i32::from(y)), facing);
            assert_eq!(hit, rule, "{name}: hand at ({x}, {y})");
            hits += u32::from(hit);
        }
    }
    assert!(hits > 20, "{hits}");
}

/// 7:0x0d (9 of 1,900 games of 2.1.0.0's network): a clock taken with hands still in the wall freezes them there, and
/// the room is never clear. The way out is the W door Link came in by, a retreat; out there the clock is over and the
/// target the way back, not 0x0c's bombs; in again the same step, with the hands left, moving, and the dead ones dead.
#[test]
fn d7_a_clock_with_hands_in_the_wall_leads_out_w_and_in_again() {
    let map = Arc::new(GameMap::builtin());
    for route in ["d3first", "hundred"] {
        let door = format!("{route}_7_0dw_0");
        let Some((mut s, mut gc)) = route_room(&map, &door, 7, 0x0d, "W", Some(route)) else { return };
        let hands = |state: &GameView| state.enemies.iter().filter(|e| e.id == zelda::enums::enemy::WALLMASTER).count();
        for _ in 0..8 {
            act(&mut s, "WAIT 4");
        }
        // Two die by the game's own death (SETUP: the sparkle begun), which counts the kills.
        let slots: Vec<u16> = (1..=11).filter(|&i| s.state().ram()[0x34F + i as usize] == 0x27).collect();
        for slot in &slots[..2] {
            zelda::Nes::poke(s.nes_mut(), 0x405 + slot, 0x10);
        }
        s.apply_ram(&[(Var::LinkX, 0x30), (Var::LinkY, 0x8D)]);
        for _ in 0..8 {
            act(&mut s, "WAIT 4");
        }
        assert_eq!((hands(s.state()), s.state().ram()[0x34F]), (3, 2), "{route}: hands left, kills");
        let step = gc.step();
        let free = gc.objectives(None, s.state());
        assert_eq!((free.kind, free.retreats.len()), (ObjectiveKind::Fight, 0), "{route}: no clock, a fight");

        s.apply_ram(&[(Var::Clock, 1)]);
        let out = gc.objectives(None, s.state());
        assert_eq!((out.kind, out.next_rooms.len()), (ObjectiveKind::Move, 0), "{route}");
        assert_eq!(out.retreats, [loc(7, 0x0c)].into(), "{route}");
        // Kept while he walks out, deep in the doorway too.
        let mut prev = s.state().clone();
        for _ in 0..60 {
            act(&mut s, "MOVE W 4");
            if s.state().full_location() != loc(7, 0x0d) {
                break;
            }
            let now = gc.objectives(Some(&prev), s.state());
            assert_eq!(now.retreats, out.retreats, "{route}: at {:?}", s.state().link.position);
            prev = s.state().clone();
        }
        while s.state().mode() != 5 {
            act(&mut s, "WAIT 4");
        }
        let there = s.state().clone();
        assert_eq!((there.full_location(), there.holds_clock()), (loc(7, 0x0c), false), "{route}");
        assert_eq!(there.ram()[0x560 + 0x0D], 2, "{route}: LevelKillCounts, the kills kept");
        let back = gc.objectives(Some(&prev), &there);
        assert_eq!((back.kind, back.next_rooms.clone()), (ObjectiveKind::Move, [loc(7, 0x0d)].into()), "{route}");
        assert!(!back.targets.is_empty(), "{route}");
        // A kept run goes on from here alike.
        let mut kept = GameCompletion::remembering(map.route_map(route), route, gc.memory()).unwrap();
        assert_eq!(kept.objectives(Some(&there), &there).next_rooms, back.next_rooms, "{route}: kept");

        prev = there;
        for _ in 0..60 {
            act(&mut s, "MOVE E 4");
            if s.state().full_location() != loc(7, 0x0c) {
                break;
            }
            gc.objectives(Some(&prev), s.state());
            prev = s.state().clone();
        }
        while s.state().mode() != 5 {
            act(&mut s, "WAIT 4");
        }
        let again = s.state().clone();
        assert_eq!((again.full_location(), again.holds_clock()), (loc(7, 0x0d), false), "{route}");
        assert_eq!(hands(&again), 3, "{route}: the dead stay dead");
        let fight = gc.objectives(Some(&prev), &again);
        assert_eq!((fight.kind, fight.retreats.len(), gc.step()), (ObjectiveKind::Fight, 0, step), "{route}");
    }
}

/// 7:0x1a's diamond holds a Goriya that spawns inside it: frozen there by the clock it is out of every swing's reach.
/// The way out is the W door Link came in by, or, come in otherwise, the open doors a specialist's room lies behind;
/// and the rules that ask whether he fights (a weapon bomb, the recorder) answer as in the fight. With no such door
/// the fight goes on.
#[test]
fn d7_a_goriya_frozen_in_0x1as_diamond_strands_the_fight() {
    let map = Arc::new(GameMap::builtin());
    let Some((mut s, mut gc)) = route_room(&map, "d3first_7_1aw_0", 7, 0x1a, "W", Some("d3first")) else { return };
    s.apply_ram(&[(Var::Bombs, 4)]);
    for _ in 0..12 {
        act(&mut s, "WAIT 4");
    }
    let free = gc.objectives(None, s.state());
    let asked = (gc.weapon_bombs_off(s.state()), gc.recorder_facings(s.state()));
    assert_eq!((free.kind, asked.0), (ObjectiveKind::Fight, false));
    let bombs = s.mask().directions(ActionKind::Bomb);
    s.apply_ram(&[(Var::Clock, 1)]);
    let inside = |e: &zelda::game::Enemy| e.position.x == 0x80 && (0x7D..0x9D).contains(&e.position.y);
    assert!(s.state().enemies.iter().any(inside), "{:?}", s.state().enemies);
    let fresh = gc.clone();
    let out = gc.objectives(None, s.state());
    assert_eq!((out.kind, out.retreats), (ObjectiveKind::Move, [loc(7, 0x19)].into()));
    assert_eq!((gc.weapon_bombs_off(s.state()), gc.recorder_facings(s.state())), asked, "still a fight");
    assert_eq!(s.mask().directions(ActionKind::Bomb), bombs, "BOMB offered as before");

    let mut memory = fresh.memory();
    memory.entry = Some("cave".into());
    let mut bare = GameMap::builtin();
    let other = |map: GameMap| {
        let mut gc = GameCompletion::remembering(Arc::new(map), "d3first", memory.clone()).unwrap();
        gc.objectives(None, s.state())
    };
    let any = other(GameMap::builtin());
    assert!(!any.retreats.is_empty(), "{any:?}");
    for room in &any.retreats {
        assert!(bare.get(*room).unwrap().specialist.is_some(), "{room}: played by nobody");
    }
    for room in &any.retreats {
        bare.get_mut(*room).unwrap().specialist = None;
    }
    assert_eq!((other(bare).kind, gc.step()), (ObjectiveKind::Fight, fresh.step()), "no door to a played room");
}

/// What the retreat leaves him besides the sword: a bomb laid W from the wall and a fire laid W reach a hand the
/// clock holds in the W wall on his row (`~/zelda/2.0.3.0-clocks.md` §4), so both stay offered.
#[test]
fn a_bomb_and_a_fire_reach_a_hand_in_the_wall_the_sword_does_not() {
    let map = Arc::new(GameMap::builtin());
    let Some((mut s, _)) = route_room(&map, "d3first_7_0dw_0", 7, 0x0d, "W", Some("d3first")) else { return };
    let wallmaster = zelda::enums::enemy::WALLMASTER;
    s.apply_ram(&[(Var::LinkX, 0x20), (Var::LinkY, 0x9D), (Var::Clock, 1), (Var::Bombs, 4), (Var::Candle, 2)]);
    for slot in 1..=11usize {
        zelda::Nes::poke(s.nes_mut(), (tables::OBJ_ID.0 + slot) as u16, if slot == 4 { wallmaster } else { 0 });
    }
    for (address, value) in [(0xACu16, 1u8), (0x70, 0), (0x84, 0x9D), (0x405, 0), (0x485, 0x20), (0x4F0, 0)] {
        zelda::Nes::poke(s.nes_mut(), address + 4, value);
    }
    let hearts = s.state().ram()[0x66F] & 0xF0;
    zelda::Nes::poke(s.nes_mut(), 0x66F, hearts);
    s.apply_ram(&[]);
    let base = s.snapshot();
    for (action, reaches) in [("SWORD W", false), ("BOMB W", true), ("CANDLE W", true)] {
        s.restore(&base);
        act(&mut s, action);
        for _ in 0..30 {
            act(&mut s, "WAIT 4");
        }
        let ram = s.state().ram();
        assert_eq!(ram[0x485 + 4] != 0x20 || ram[0x34F + 4] != wallmaster, reaches, "{action}");
    }
}

/// Gleeok (4:0x13, two necks): his attached heads aren't objects (slots 2-6 are type 0), so the view synthesizes one
/// enemy per head at its neck array's head position; the neck base (slot 1) is a hazard.  The objective fights the
/// heads.
#[test]
fn d4_gleeoks_heads_are_the_enemies() {
    let map = Arc::new(GameMap::builtin());
    let Some((mut s, mut gc)) = d4_room(&map, "4_13w_0", 0x13, "W") else { return };
    for _ in 0..20 {
        act(&mut s, "WAIT 8");
    }
    let state = s.state().clone();
    let ram = state.ram();
    let heads: Vec<_> = state.enemies.iter().filter(|e| e.id == zelda::enums::enemy::GLEEOK_NECK_HEAD).collect();
    assert_eq!(heads.len(), 2, "{state:?}");
    assert_eq!(state.enemies.len(), 2, "only the heads are enemies");
    for head in &heads {
        let neck = head.index as usize - 2;
        let at = (ram[zelda::game::GLEEOK_NECK_X[neck] + 4], ram[zelda::game::GLEEOK_NECK_Y[neck] + 4]);
        assert_eq!((head.position.x, head.position.y), (at.0 as i32, at.1 as i32));
    }
    assert!(state.hazards.iter().any(|h| h.index == 1 && h.id == zelda::enums::enemy::GLEEOK2));
    let objective = gc.objectives(None, &state);
    assert_eq!(objective.kind, ObjectiveKind::Fight);
    for head in heads {
        assert!(head.link_overlap_tiles().into_iter().all(|t| objective.targets.contains(&Target::Tile(t))));
    }
}

/// Round 20: in 4:0x11's S doorway the executor turned Link sideways by writing his facing, and the game then walked
/// him along it without a tile test, through the wall (BOMB E landed him in 0x12, found by the explorer). Attacks now
/// turn Link by buttons only. Walking S frame by frame from the entry spot out through the doorway, every sideways
/// strike is played at every spot, offered or not: Link stays in the room, on the doorway's line or inside it. Near
/// the room a sideways strike walks him back onto the room's edge, where the game turns him (4:0x11); deep in a
/// doorway facing out of the room the game can't turn him sideways (asm:Link_ModifyDirInDoorway forces the press
/// onto his axis): the strike is refused and the executor, given it anyway, presses nothing (1:0x73).
#[test]
fn no_sideways_attack_in_a_doorway() {
    let (offered, refused, deepest) = sideways_in_the_s_doorway("4_11s_0", loc(4, 0x11));
    assert!(offered > 0 && deepest > 0xBD, "4:0x11: offered {offered}, deepest y {deepest:#x}");
    assert_eq!(refused, 0, "4:0x11's S door is a bombed wall: no spot deep in it");
    let (_, refused, deepest) = sideways_in_the_s_doorway("1_73s_0", loc(1, 0x73));
    assert!(refused > 0, "1:0x73: deepest y {deepest:#x}");
}

/// Plays BOMB E/W and SWORD E/W from every spot of a walk S out of state `name`'s entry spot (until the game leaves
/// play): the strikes the buttons can make, those refused as a doorway's, the deepest Y reached in play.
fn sideways_in_the_s_doorway(name: &str, room: MapLocation) -> (u32, u32, i32) {
    use zelda::attack::{Refusal, explain};
    use zelda::executor::buttons;
    let Some(nes) = open_core() else { return (1, 1, 0xFF) };
    let mut s = Session::new(Counted(nes, 0), Arc::new(GameMap::builtin()));
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    s.apply_ram(&[(Var::Bombs, 4)]);
    let (mut offered, mut refused, mut deepest) = (0, 0, 0);
    let mut spot = s.snapshot();
    for frame in 0..40 {
        let state = s.state().clone();
        if state.full_location() != room || state.mode() != 5 {
            break;
        }
        let (x0, y0) = (state.link.position.x, state.link.position.y);
        deepest = deepest.max(y0);
        for a in ["BOMB E", "BOMB W", "SWORD E", "SWORD W"] {
            let action = Action::parse(a).unwrap();
            // The mask offers only the strikes the buttons can make (the room's other gates aside).
            let why = explain(&state, action.kind, action.direction);
            assert!(!s.mask().is_allowed(&action) || why.is_ok(), "{name} frame {frame} {a}: {why:?}");
            match why {
                Ok(_) => offered += 1,
                Err(Refusal::Doorway) => refused += 1,
                Err(_) => {}
            }
            let c = act(&mut s, a);
            let after = s.state().clone();
            let (x, y) = (after.link.position.x, after.link.position.y);
            assert_eq!(after.full_location(), room, "{name} frame {frame} {a} from ({x0},{y0}): {why:?}");
            assert!(x == 0x78 || y <= 0xBD, "{name} frame {frame} {a} from ({x0},{y0}): Link at ({x},{y}) in the wall");
            if why.is_err() {
                assert_eq!((x, y, c.control_frames), (x0, y0, 0), "{name} frame {frame} {a}: refused, nothing pressed");
            }
            s.restore(&spot);
        }
        s.press(buttons::DOWN, 1);
        spot = s.snapshot();
    }
    (offered, refused, deepest)
}

/// A Dungeon 5 view (round 24, route d5) from a Dungeon 4 image: Link in `room` (game mode `mode`: 5 playing, 9 in a
/// cellar) with what the route holds there (Dungeons 1-4's pieces, the white sword, bow, raft, ladder) and the
/// recorder or not; no objects.
fn d5_view(map: &Arc<GameMap>, image: &[u8; RAM_SIZE], room: u8, mode: u8, recorder: bool) -> GameView {
    let mut ram = in_room(image, room);
    clear_objects(&mut ram);
    for (var, value) in [
        (Var::Level, 5),
        (Var::Mode, mode),
        (Var::Triforce, 0x0F),
        (Var::Sword, 2),
        (Var::Bow, 1),
        (Var::Raft, 1),
        (Var::StepLadder, 1),
        (Var::Whistle, recorder as u8),
        // No item shown (the image is the D4 triforce room's, its triforce out).
        (Var::TreasureFlag, 0xFF),
    ] {
        set(&mut ram, var, value);
    }
    view(map, &ram, 0)
}

/// Dungeon 5: the recorder is route progress (`waypoint: recorder`, round 24).  The tunnel cellar 0x07 is entered
/// from its stairs twice: a reset there picks the westbound step (leave E, up the right ladder, to 0x06) without
/// the recorder and the way back (W, to 0x64) with it.  Out of the recorder cellar into the Olive Garden 0x05
/// without the recorder Link is off the route and the objective sends him back down; with it, E.
#[test]
fn d5_the_recorder_tells_the_tunnel_cellar_visits_and_the_way_back_apart() {
    let Some(images) = images(&["4_03s_0"]) else { return };
    let map = Arc::new(GameMap::builtin());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let (tunnel, recorder_cellar) = (MapLocation::new(5, 0x07, true), MapLocation::new(5, 0x04, true));
    for (recorder, exit, next) in [(false, "E", loc(5, 0x06)), (true, "W", loc(5, 0x64))] {
        let state = d5_view(&map, &images[0], 0x07, 9, recorder);
        assert_eq!(state.full_location(), tunnel);
        let (route, step) = start_route(&map, tunnel, Some("S"), None, &mut rng, Some("d2first"), &state, true);
        let step = step.expect("a d5 step");
        assert_eq!(map.routes[&route][step].exit, exit, "recorder {recorder}");
        let objective = GameCompletion::new(map.clone(), &route, Some(step)).unwrap().objectives(None, &state);
        assert_eq!(objective.next_rooms, [next].into(), "recorder {recorder}");
    }
    for (recorder, next) in [(false, recorder_cellar), (true, loc(5, 0x06))] {
        let below = d5_view(&map, &images[0], 0x04, 9, recorder);
        let out = d5_view(&map, &images[0], 0x05, 5, recorder);
        let (route, step) = start_route(&map, recorder_cellar, Some("S"), None, &mut rng, Some("d2first"), &below, true);
        let mut gc = GameCompletion::new(map.clone(), &route, step).unwrap();
        gc.objectives(None, &below);
        let objective = gc.objectives(Some(&below), &out);
        assert_eq!(gc.step().is_some(), recorder, "the way back is a step only with the recorder");
        assert_eq!(objective.next_rooms, [next].into(), "recorder {recorder}");
    }
}

/// The big Digdogger is 32x32 (4x4 tiles, zelda-asm/docs/enemies.md "# Digdogger"): the fight's targets surround the
/// whole body, not a 16x16 corner.
#[test]
fn d5_the_big_digdogger_covers_four_by_four_tiles() {
    let Some(images) = images(&["4_03s_0"]) else { return };
    let map = Arc::new(GameMap::builtin());
    let mut ram = in_room(&images[0], 0x24);
    clear_objects(&mut ram);
    set(&mut ram, Var::Level, 5);
    ram[tables::OBJ_ID.0 + 1] = zelda::enums::enemy::DIGDOGGER2;
    ram[tables::OBJ_POS_X.0 + 1] = 0x60;
    ram[tables::OBJ_POS_Y.0 + 1] = 0x8D;
    let state = view(&map, &ram, 0);
    let big = state.enemies.iter().find(|e| e.is_big_digdogger()).expect("the big Digdogger");
    assert_eq!((big.dims(), big.link_overlap_tiles().len()), ((4, 4), 25));
}

/// Dungeon 7's Wallmaster room (0x0d, round 26; docs/routes/d7-walks.md §7): the block that makes the stairs moves
/// only once the five Wallmasters are dead, and one comes out of its wall only while Link stands against a wall.
/// So with every hand in the wall the fight's targets are the spots that bring one out (not the hidden hands' RAM
/// positions, spawn spots in the middle of the room the game never uses: there Link waited for ever, round 26);
/// with a hand out, the hand; with all dead, the tile E of the block (pushed W), then the stairs.
#[test]
fn d7_wallmaster_room_lures_fights_pushes_and_takes_the_stairs() {
    let map = Arc::new(GameMap::builtin());
    let Some((mut s, mut gc)) = dungeon_room(&map, "7_0dw_0", 7, 0x0d, "W") else { return };
    let cellar = MapLocation::new(7, 0x7b, true);
    let wallmasters = |state: &GameView| state.enemies.iter().filter(|e| e.id == zelda::enums::enemy::WALLMASTER).count();

    // Off the wall, the hand the entry brought out goes back in: all five wait.
    s.apply_ram(&[(Var::LinkX, 0x60), (Var::LinkY, 0x8D)]);
    for _ in 0..16 {
        if !s.state().has_active_enemies() {
            break;
        }
        act(&mut s, "WAIT 16");
        act(&mut s, "WAIT 16");
        s.apply_ram(&[(Var::LinkX, 0x60), (Var::LinkY, 0x8D)]);
    }
    let hidden = s.state().clone();
    assert!(!hidden.has_active_enemies() && hidden.push_block_pending());
    assert_eq!((wallmasters(&hidden), hidden.enemies.len()), (5, 5), "the Bubbles aren't monsters");
    let objective = gc.objectives(None, &hidden);
    let mut lure: Vec<(i32, i32)> = (6..=14).flat_map(|row| [(4, row), (26, row)]).collect();
    lure.extend((6..=24).flat_map(|col| [(col, 4), (col, 16)]));
    assert_eq!((objective.kind, objective.next_rooms.clone()), (ObjectiveKind::Fight, [].into()));
    assert_eq!(objective.pbrs_targets, tiles(&lure), "against a wall, outside the corners");
    let targets: Vec<Target> = objective.pbrs_targets.iter().copied().collect();
    let wavefront = hidden.room().wavefront(&targets, &[], &[], objective.clips);
    assert_eq!(wavefront.get(hidden.link.tile()), Some(8), "from inside the C of blocks: out its W side to the wall");

    // Against the W wall one comes out: it is the target.
    s.apply_ram(&[(Var::LinkX, 0x20), (Var::LinkY, 0x9D)]);
    for _ in 0..16 {
        if s.state().has_active_enemies() {
            break;
        }
        act(&mut s, "WAIT 4");
    }
    let out = s.state().clone();
    let hands: Vec<_> = out.active_enemies().collect();
    assert_eq!(hands.len(), 1, "one hand at a time");
    let objective = gc.objectives(Some(&hidden), &out);
    let hand: Vec<(i32, i32)> = hands[0].link_overlap_tiles();
    assert_eq!((objective.kind, objective.pbrs_targets), (ObjectiveKind::Fight, tiles(&hand)));

    // All dead: the push spot E of the block (game.yaml `push_block: [W]`), then the stairs it makes.
    kill_monsters(&mut s);
    let clear = s.state().clone();
    assert!(clear.enemies.is_empty() && clear.push_block_pending() && clear.room().stairs_tiles().is_empty());
    let objective = gc.objectives(Some(&out), &clear);
    assert_eq!((objective.kind, objective.next_rooms.clone()), (ObjectiveKind::Move, [cellar].into()));
    assert_eq!(objective.pbrs_targets, tiles(&[(26, 10)]));
    // (The Bubbles go too, and a touch's knock is waited out: either moves Link off the spot.)
    for slot in 1..11usize {
        zelda::Nes::poke(s.nes_mut(), (tables::OBJ_ID.0 + slot) as u16, 0);
    }
    for _ in 0..6 {
        act(&mut s, "WAIT 16");
    }
    s.apply_ram(&[(Var::LinkX, 0xD0), (Var::LinkY, 0x8D)]);
    assert!(s.state().is_push_block_direction(Direction::W) && !s.state().is_push_block_direction(Direction::E));
    for _ in 0..2 {
        if s.state().push_block_pending() {
            act(&mut s, "MOVE W 16");
        }
    }
    for _ in 0..6 {
        act(&mut s, "WAIT 16");
    }
    let pushed = s.state().clone();
    assert!(!pushed.push_block_pending());
    assert_eq!(pushed.room().stairs_tiles(), [(26, 4)], "the stairs appear in the top right");
    let objective = gc.objectives(Some(&clear), &pushed);
    assert_eq!((objective.pbrs_targets, objective.next_rooms), (tiles(&[(26, 4)]), [cellar].into()));
}

//! Every step of `d3first` and `hundred` that needs an action to go on (a bomb at a wall, a fire at a tree, the
//! recorder, an arrow, the Grumble's food, a push into an Armos, a rock or a gravestone) is offered it: from the walked
//! state of the step's door, Link on the action's spot, under the masks of the family's own task on the route, as a
//! network that trained on it plays. A walk proves the route and its states, not this: `entry_states.step_config` gives
//! its search the bombs and the candle a step needs whatever the family's task says. The relay found 0:0x2d and 0:0x7b
//! shut so (Dec 26: both families bomb for the 10th kill alone; 1 of 1,000 games and none got through).
//!
//! SETUP (RAM writes): Link placed by his position, his hearts refilled, a wall's room its treasure taken, and the
//! room's monsters removed but where the action is for one of them. Ganon's arrow is offered in his brown phase alone,
//! so of his room only the task's switch is judged (`zelda/tests/d9.rs` plays him). Skipped without the ROM.

mod common;

use common::{HUNDRED, TfzStore, ZCore, open_core, repo};
use env::config::{RamRandomization, SpecialistConfig};
use env::specialist_env::{EnvOptions, SpecialistEnv};
use std::collections::BTreeMap;
use std::sync::Arc;
use zelda::game_map::{RouteStep, Secret, StepClear, TreasureRule};
use zelda::objectives::FLAG_ITEM_TAKEN;
use zelda::wall_fights::{WallExit, wall_steps};
use zelda::{Action, ActionKind, Direction, GameMap, Nes, Tile, Var};

type Env = SpecialistEnv<ZCore, TfzStore>;

const OBJ_TYPE: u16 = 0x34F;
/// Object types a room keeps: tile objects, people, fires, the pond's and the Armos's secrets.
const KEEP: [u8; 11] = [0x61, 0x5F, 0x62, 0x63, 0x2E, 0x68, 0x65, 0x64, 0x5E, 0x33, 0x36];
const GANON: (u8, u8) = (9, 0x42);
const GRUMBLE: (u8, u8) = (7, 0x28);

/// Where an action is played from.
#[derive(Clone, Copy, Debug)]
enum Spot {
    /// The spot a dungeon wall is bombed from.
    Wall(Direction),
    /// Some spot around an overworld secret (2x2 tiles).
    Around(Tile),
    /// Pressing into a secret from beside it.
    Press(Tile),
    /// Somewhere on the room's floor, or in the dock warp's water.
    Room,
    /// Somewhere on the floor with the monsters there: the action is for one of them.
    Fight,
}

/// The walked door of each step of `route` (a stretch's two ways part at one door).
fn doors(route: &str, map: &GameMap) -> BTreeMap<usize, String> {
    let text = std::fs::read_to_string(repo().join(format!("triforce/states/{route}_walk.json"))).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut doors: BTreeMap<usize, String> = record["doors"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, door)| (door["route_step"].as_u64().unwrap() as usize, name.trim_end_matches(".state").to_owned()))
        .collect();
    for stretch in map.stretches.get(route).into_iter().flatten() {
        let first: Vec<usize> = [&stretch.clips, &stretch.plain].into_iter().filter_map(|way| way.clone().next()).collect();
        if let Some(door) = first.iter().find_map(|i| doors.get(i)).cloned() {
            for i in first {
                doors.entry(i).or_insert_with(|| door.clone());
            }
        }
    }
    doors
}

/// The actions step `index` cannot go on without.
fn needs(map: &GameMap, route: &str, index: usize, step: &RouteStep) -> Vec<(ActionKind, Spot)> {
    let room = map.for_route(route).get(step.location()).unwrap();
    let mut out = Vec::new();
    if wall_steps(map, route).iter().any(|row| row.index == index && !matches!(row.kind, WallExit::Open { .. })) {
        out.push((ActionKind::Bomb, match Direction::from_exit(&step.exit) {
            Some(side) => Spot::Wall(side),
            None => Spot::Around(room.bomb_secret.unwrap()),
        }));
    }
    let takes = matches!(step.treasure, TreasureRule::Take) && room.treasure.is_some();
    match room.secret.filter(|_| !step.in_cave) {
        Some(Secret::Burn(tree)) if step.exit == "cave" => out.push((ActionKind::Candle, Spot::Around(tree))),
        Some(Secret::Recorder(_)) if step.exit == "cave" => out.push((ActionKind::Recorder, Spot::Room)),
        Some(Secret::Armos(at)) if step.exit == "cave" || takes => out.push((ActionKind::Move, Spot::Press(at))),
        Some(Secret::Rock(at) | Secret::Push(at)) if step.exit == "cave" => out.push((ActionKind::Move, Spot::Press(at))),
        _ => {}
    }
    if step.exit == "recorder" {
        out.push((ActionKind::Recorder, Spot::Room));
    }
    // A boss killed on an earlier visit stays dead.
    let first = !map.routes[route][..index].iter().any(|s| s.location() == step.location() && s.clear == step.clear);
    if step.clear == Some(StepClear::All) && !step.in_cave && first {
        if room.enemies.keys().any(|name| name.contains("Digdogger")) {
            out.push((ActionKind::Recorder, Spot::Fight));
        }
        if room.bomb_weapon {
            out.push((ActionKind::Bomb, Spot::Fight));
        }
        if room.arrow_weapon {
            out.push((ActionKind::Arrow, Spot::Fight));
        }
    }
    if (step.level, step.room, step.in_cave) == (GRUMBLE.0, GRUMBLE.1, false) {
        out.push((ActionKind::Food, Spot::Room));
    }
    out
}

/// Link's hearts full and, with `alone`, the room's monsters gone.
fn tidy(env: &mut Env, alone: bool) {
    let state = env.session().state().clone();
    for slot in (1..=11u16).filter(|_| alone) {
        let kind = state.peek(OBJ_TYPE + slot);
        if kind != 0 && !KEEP.contains(&kind) {
            Nes::poke(env.session_mut().nes_mut(), OBJ_TYPE + slot, 0);
        }
    }
    let hearts = state.hearts_and_containers();
    env.session_mut().apply_ram(&[(Var::HeartsAndContainers, (hearts & 0xF0) | (hearts >> 4))]);
}

/// A short wait, or what the mask leaves of it; an episode it ends starts again at the door.
fn wait(env: &mut Env, alone: bool) {
    tidy(env, alone);
    let action = common::or_shove(env.session().state(), Action::parse("WAIT 4").unwrap());
    let step = env.step(action).unwrap();
    if step.terminated || step.truncated {
        env.reset(Some(0), None).unwrap();
    }
}

/// The room's treasure taken (SETUP): a step that takes it leaves through its wall only then.
fn take_treasure(env: &mut Env) {
    let ram = *env.session().state().ram();
    let room = env.session().state().full_location().value;
    if let Some(at) = zelda::room_state::room_flags_addr(&ram, room) {
        Nes::poke(env.session_mut().nes_mut(), at as u16, ram[at] | FLAG_ITEM_TAKEN);
    }
    env.session_mut().apply_ram(&[(Var::TreasureFlag, 0xFF)]);
}

/// The places to try `spot` from, in Link's pixels on the grid.
fn places(env: &Env, spot: Spot) -> Vec<(i32, i32)> {
    // The room's floor, off its edges (at the door Link just came in by, the game takes no item from him).
    let floor = (0x5D..=0xCD).step_by(16).flat_map(|y| (0x20..=0xD0).step_by(16).map(move |x| (x, y)));
    let around = |x: i32, y: i32, reach: i32| {
        let near = move |at: i32, low: i32| {
            (low..low + 0xF0).step_by(8).filter(move |v| (v - at).abs() <= reach).collect::<Vec<_>>()
        };
        near(y, 0x3D).into_iter().flat_map(move |y| near(x, 0).into_iter().map(move |x| (x, y))).collect::<Vec<_>>()
    };
    match spot {
        Spot::Wall(side) => {
            let at = zelda::game::BombWall::hotspot(side);
            let (dx, dy) = match side {
                Direction::N => (0, 16),
                Direction::S => (0, -16),
                Direction::W => (16, 0),
                _ => (-16, 0),
            };
            [(at.x + dx, at.y + dy), (at.x, at.y)].into_iter().flat_map(|(x, y)| around(x, y, 8)).collect()
        }
        Spot::Around((c, r)) => around(c * 8, r * 8 + 0x3D, 0x30),
        Spot::Press((c, r)) => around(c * 8, r * 8 + 0x3D, 0x18),
        Spot::Room | Spot::Fight => {
            zelda::clips::dock_spot(env.session().state().room()).into_iter().chain(floor).collect()
        }
    }
}

/// `kind` is offered from `spot`; for a press, the MOVE into the secret.
fn offered(env: &Env, kind: ActionKind, spot: Spot) -> bool {
    let facings = env.session().mask().directions(kind);
    let (c, r) = match spot {
        Spot::Wall(side) => return facings.contains(&side),
        Spot::Press(at) => at,
        _ => return env.session().mask().kind[kind.index()],
    };
    let at = env.session().state().link.position;
    let (dx, dy) = (c * 8 - at.x, r * 8 + 0x3D - at.y);
    facings.into_iter().any(|d| match d {
        Direction::E => dx == 16 && dy.abs() <= 8,
        Direction::W => dx == -16 && dy.abs() <= 8,
        Direction::S => dy == 16 && dx.abs() <= 8,
        Direction::N => (-16..=-8).contains(&dy) && dx.abs() <= 8,
        _ => false,
    })
}

#[test]
fn every_step_is_offered_the_action_it_needs() {
    let Some(mut nes) = open_core() else { return };
    let data = common::game_data();
    let (mut shut, mut judged) = (Vec::new(), BTreeMap::<(&str, String), usize>::new());
    for route in ["d3first", HUNDRED] {
        let doors = doors(route, &data.map);
        for (index, step) in data.map.routes[route].iter().enumerate() {
            for (kind, spot) in needs(&data.map, route, index, step) {
                let what = format!("{route} {index} {} from {}: {kind:?} {spot:?}", step.location(), step.entry);
                *judged.entry((route, format!("{kind:?}"))).or_default() += 1;
                let family = step.specialist.as_deref().unwrap();
                let task = repo().join(format!("specialists/{route}/{family}.yaml"));
                let mut config = SpecialistConfig::from_file(&task, Some(data.map.for_route(route))).unwrap();
                if (step.level, step.room) == GANON {
                    assert!(config.items.arrows, "{what}");
                    continue;
                }
                config.ram_randomization = RamRandomization::default();
                config.curriculum.enabled = false;
                config.no_progress_steps = None;
                let door = doors.get(&index).unwrap_or_else(|| panic!("{what}: the door is not walked"));
                let opts = EnvOptions { start_state: Some(door.clone()), lenient_actions: true, ..Default::default() };
                let mut env = SpecialistEnv::new(Arc::new(config), data.clone(), nes, TfzStore::new(), opts).unwrap();
                let alone = !matches!(spot, Spot::Fight);
                let mut open = false;
                // A wall is the objective at once, or once the room's treasure is taken.
                for taken in if matches!(spot, Spot::Wall(_)) { vec![false, true] } else { vec![false] } {
                    env.reset(Some(0), None).unwrap();
                    // The monsters out of their clouds, the Grumble's text typed.
                    for _ in 0..if alone && kind != ActionKind::Food { 4 } else { 100 } {
                        if taken {
                            take_treasure(&mut env);
                        }
                        wait(&mut env, alone);
                    }
                    for (x, y) in places(&env, spot) {
                        let (Ok(x), Ok(y)) = (u8::try_from(x), u8::try_from(y)) else { continue };
                        // A blow on the way shoves Link off the spot: a few tries each.
                        for _ in 0..3 {
                            if open {
                                break;
                            }
                            if env.session().state().full_location() != step.location() {
                                env.reset(Some(0), None).unwrap();
                                wait(&mut env, alone);
                            }
                            env.session_mut().apply_ram(&[(Var::LinkX, x), (Var::LinkY, y), (Var::LinkGridOffset, 0)]);
                            wait(&mut env, alone);
                            open = offered(&env, kind, spot);
                        }
                    }
                }
                if !open {
                    shut.push(format!("{what}, blocked by {:?}", env.mask_rules()));
                }
                nes = env.into_parts().0.into_nes();
            }
        }
    }
    println!("{judged:?}");
    assert!(shut.is_empty(), "{} steps shut:\n{}", shut.len(), shut.join("\n"));
    let count = |route, kind: &str| judged.get(&(route, kind.to_owned())).copied().unwrap_or(0);
    for kind in ["Bomb", "Candle", "Recorder", "Arrow", "Food", "Move"] {
        assert!(count("d3first", kind) > 0 && count(HUNDRED, kind) > 0, "{kind}: {judged:?}");
    }
}

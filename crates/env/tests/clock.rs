//! 2.0.3.0's clocks (the owner, Dec 4; decisions 2026-12-04 "Clocks"; `~/zelda/2.0.3.0-clocks.md`), on the emulator:
//!
//! - the observation under the clock (`InvClock` `$66C` held): frozen monsters read standing and harmless, no lane is
//!   ready, a Blue Wizzrobe neither walks, stands nor teleports and its `walked` is held (§1, option A);
//! - the planted clock (`ram_randomization.planted_clock`, §5 option A): in training resets only, at the configured
//!   share, in the listed rooms only, on a spot Link can walk to and take it;
//! - 7:0x0d's fence ("Fence it"): while a Wallmaster is still to come no MOVE takes Link into a lying clock's fence
//!   and no swing from the fence's edge takes the clock; the grid marks the fence;
//! - 7:0x0d without the boomerang ("red candle is the right secondary weapon").

mod common;

use common::{TfzStore, ZCore, open_core};
use env::config::{GameData, PlantedClock, RamRandomization, SpecialistConfig};
use env::observation::{Observation, feature_names};
use env::specialist_env::{EnvOptions, SpecialistEnv};
use std::sync::{Arc, LazyLock};
use zelda::enums::item;
use zelda::room::Target;
use zelda::tiles::TileClass;
use zelda::{Action, ActionKind, Direction, Position, Var};

type Env = SpecialistEnv<ZCore, TfzStore>;

static DATA: LazyLock<Arc<GameData>> = LazyLock::new(common::game_data);

/// `InvClock`.
const INV_CLOCK: u16 = 0x66C;

/// A lenient env (masked actions run as given) of `specialist` from `start`, its RAM randomization cleared first,
/// then `update`.
fn make_env(
    nes: ZCore,
    specialist: &str,
    start: &str,
    training: bool,
    update: impl FnOnce(&mut SpecialistConfig),
) -> Env {
    let mut config = (*DATA.specialists[specialist]).clone();
    config.ram_randomization = RamRandomization::default();
    update(&mut config);
    let opts = EnvOptions {
        start_state: Some(start.to_owned()),
        lenient_actions: true,
        forced_drops: training,
        staged_kills: training,
        ..Default::default()
    };
    SpecialistEnv::new(Arc::new(config), DATA.clone(), nes, TfzStore::new(), opts).expect("env")
}

fn release(env: Env) -> ZCore {
    env.into_parts().0.into_nes()
}

fn ram(env: &Env) -> &[u8] {
    &env.session().state().ram()[..0x800]
}

fn step(env: &mut Env, text: &str) -> Observation {
    let r = env.step(Action::parse(text).unwrap()).unwrap();
    assert!(!(r.terminated || r.truncated), "{text}: the episode ended: {:?}", r.info.terminal);
    r.obs
}

/// The env's state now as a new episode's first observation (`restore` of its own snapshot).
fn observe(env: &mut Env, name: &str) -> Observation {
    let snapshot = env.session().snapshot();
    env.restore(&snapshot, name).unwrap().0
}

/// Writes `writes` into the machine and rebuilds the state.
fn poke(env: &mut Env, writes: &[(u16, u8)]) {
    let s = env.session_mut();
    for &(address, value) in writes {
        s.nes_mut().poke(address, value);
    }
    s.apply_ram(&[]);
}

fn column(names: &[String], name: &str) -> usize {
    names.iter().position(|n| n == name).unwrap_or_else(|| panic!("no column {name}"))
}

// --- 1. The observation under the clock ---

/// The rows the clock freezes in `obs` taken with the clock held: velocity 0, harmless (no contact, far), no touch soon,
/// not near, no lane; a Blue Wizzrobe neither walking, standing nor teleporting. Their slots.
fn assert_frozen(obs: &Observation, clocked: &[u8]) -> Vec<usize> {
    let names = feature_names();
    let (wiz, entity) = (&names.entity_wizzrobe, &names.entity);
    let rows: Vec<usize> = (0..11).filter(|&i| zelda::contact::frozen(clocked, i + 1)).collect();
    for &i in &rows {
        let c = &obs.entity_contact[i];
        assert_eq!(c[..3], [0.0; 3], "slot {i}: velocity and harms");
        for k in 0..5 {
            assert_eq!([c[3 + k], c[8 + k], c[13 + k], c[18 + k]], [0.0, 2.0, 0.0, 2.0], "slot {i}: forecast {k}");
        }
        let t = &obs.entity_threat[i];
        assert_eq!((&t[..5], &t[5..10], &t[10..14]), (&[0.0; 5][..], &[1.0; 5][..], &[0.0; 4][..]), "slot {i}: threat");
        let w = &obs.entity_wizzrobe[i];
        for name in ["walking", "stop_soon", "standing", "try_time", "teleporting", "land_dx", "land_dy"] {
            assert_eq!(w[column(wiz, name)], 0.0, "slot {i}: {name}");
        }
        if clocked[0x34F + i + 1] == 0x23 {
            let f = &obs.entity_features[i];
            assert_eq!((f[column(entity, "phase")], f[column(entity, "phase_time")]), (0.0, 0.0), "slot {i}");
        }
    }
    rows
}

/// Plays WAIT 4 in `start` until `ready` holds, then the observation as it is and with the clock poked, and the env
/// (under the clock).
fn free_and_frozen(
    nes: ZCore,
    specialist: &str,
    start: &str,
    ready: impl Fn(&Observation, &[u8]) -> bool,
) -> (Observation, Observation, Env) {
    let mut env = make_env(nes, specialist, start, false, |c| {
        c.obs.threat = true;
        c.obs.chase = true;
    });
    env.reset(Some(0), None).unwrap();
    let mut free = observe(&mut env, start);
    for _ in 0..300 {
        if ready(&free, ram(&env)) {
            break;
        }
        step(&mut env, "WAIT 4");
        free = observe(&mut env, start);
    }
    assert!(ready(&free, ram(&env)), "{start}: the moment never came");
    poke(&mut env, &[(INV_CLOCK, 1)]);
    let frozen = observe(&mut env, start);
    (free, frozen, env)
}

/// 6:0x38 (seed 570's room in the clocks doc): with a Blue Wizzrobe walking, its RAM velocity read "walking" and
/// harmful; with `InvClock` poked every monster the clock stops reads standing and harmless, the Blue neither walking,
/// standing nor teleporting, and over ten more decisions under the clock its `walked` holds.
#[test]
fn under_the_clock_the_wizzrobe_room_reads_frozen() {
    let Some(nes) = open_core() else { return };
    let names = feature_names();
    let (walking, walked) = (column(&names.entity_wizzrobe, "walking"), column(&names.entity_wizzrobe, "walked"));
    let blue_walks = |obs: &Observation, ram: &[u8]| {
        (0..11).any(|i| {
            ram[0x34F + i + 1] == 0x23
                && obs.entity_wizzrobe[i][walking] == 1.0
                && obs.entity_contact[i][..2] != [0.0, 0.0]
                && obs.entity_contact[i][2] == 1.0
        })
    };
    let (_, frozen, mut env) = free_and_frozen(nes, "wizzrobe", "6_38s_0", blue_walks);
    let clocked = ram(&env).to_vec();
    let rows = assert_frozen(&frozen, &clocked);
    let blues: Vec<usize> = rows.iter().copied().filter(|&i| clocked[0x34F + i + 1] == 0x23).collect();
    assert!(!blues.is_empty(), "a Blue Wizzrobe frozen");
    let held: Vec<f32> = blues.iter().map(|&i| frozen.entity_wizzrobe[i][walked]).collect();
    for _ in 0..10 {
        let obs = step(&mut env, "WAIT 4");
        let clocked = ram(&env).to_vec();
        assert_frozen(&obs, &clocked);
        let now: Vec<f32> = blues.iter().map(|&i| obs.entity_wizzrobe[i][walked]).collect();
        assert_eq!(now, held, "walked is held under the clock");
    }
}

/// 1:0x44 (the clocks doc's Red Goriyas): a Goriya ready to throw without the clock is not under it.
#[test]
fn under_the_clock_no_goriya_is_ready_to_throw() {
    let Some(nes) = open_core() else { return };
    let ready = column(&feature_names().entity_threat, "lane_ready");
    let goriya_ready =
        |obs: &Observation, ram: &[u8]| (0..11).any(|i| matches!(ram[0x34F + i + 1], 0x05 | 0x06) && obs.entity_threat[i][ready] == 1.0);
    let (_, frozen, env) = free_and_frozen(nes, "goriya", "1_44w_0", goriya_ready);
    let clocked = ram(&env).to_vec();
    let rows = assert_frozen(&frozen, &clocked);
    assert!(rows.iter().any(|&i| matches!(clocked[0x34F + i + 1], 0x05 | 0x06)), "a Goriya frozen");
}

// --- 2. The planted clock ---

/// The generation's planted clock (specialists/d3first/_generation.yaml).
fn generation_clock() -> PlantedClock {
    let path = common::repo().join("specialists/d3first/wizzrobe.yaml");
    let task = SpecialistConfig::from_file(&path, Some(&DATA.map)).expect("wizzrobe@d3first");
    task.ram_randomization.planted_clock.expect("planted_clock")
}

/// The rooms (level, room) of the owner's list: the clocks doc's 22 fight rooms with a clock-dropping monster and
/// 7:0x0d (the owner, Dec 4: "Fence it", so it plants too).
const ROOMS: [(u8, u8); 23] = [
    (6, 0x38), (6, 0x3a), (9, 0x30), (9, 0x10), (9, 0x05), (2, 0x2e), (2, 0x7e), (2, 0x4e), (2, 0x1e), (1, 0x44),
    (1, 0x23), (6, 0x39), (6, 0x2d), (4, 0x31), (4, 0x12), (8, 0x3f), (3, 0x59), (3, 0x5b), (1, 0x53), (9, 0x56),
    (4, 0x32), (5, 0x66), (7, 0x0d),
];

/// Every d3first task plants in 7.5% of its training resets into exactly the listed rooms (one list, the
/// generation's), each a room today's route visits (route65 took 9x26, 9x27, 9x17 and 9x07 off it; 9x30, 9x10 and
/// 9x05 are still on it).
#[test]
fn the_generation_plants_in_the_route_rooms_it_must_clear() {
    let clock = generation_clock();
    assert_eq!(clock.share, 0.075);
    let listed: Vec<(u8, u8)> = clock
        .rooms
        .iter()
        .map(|r| env::config::parse_room_key(r).map(|(at, _)| (at.level, at.value)).unwrap())
        .collect();
    assert_eq!(listed, ROOMS);
    let dir = common::repo().join("specialists/d3first");
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with('_') || !name.ends_with(".yaml") {
            continue;
        }
        let task = SpecialistConfig::from_file(&path, Some(&DATA.map)).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(task.ram_randomization.planted_clock.as_ref(), Some(&clock), "{name}");
    }
    let on_route = |level: u8, room: u8| {
        [true, false]
            .iter()
            .any(|&clips| DATA.map.way_steps("d3first", clips).any(|(_, s)| (s.level, s.room, s.in_cave) == (level, room, false)))
    };
    for (level, room) in ROOMS {
        assert!(on_route(level, room), "{level}x{room:02x} is on d3first");
    }
    for room in [0x26, 0x27, 0x17, 0x07] {
        assert!(!on_route(9, room), "9x{room:02x} left the route");
    }
}

/// The resets of 6:0x38 that draw a planted clock: in a training env at about the configured share, never in an env
/// that is not one (evaluation, chains, exploration, state builds), never in a room the list leaves out.
#[test]
fn a_planted_clock_is_drawn_in_training_resets_of_listed_rooms_only() {
    let Some(nes) = open_core() else { return };
    let start = "d3first_6_38s_0";
    let mut nes = Some(nes);
    let mut draws = |training: bool, clock: PlantedClock, n: u64| -> usize {
        let mut env =
            make_env(nes.take().unwrap(), "wizzrobe", start, training, |c| c.ram_randomization.planted_clock = Some(clock));
        let drawn = (0..n).filter(|&seed| {
            env.reset(Some(seed), None).unwrap();
            env.clock_plant.is_some()
        });
        let count = drawn.count();
        nes = Some(release(env));
        count
    };
    let clock = generation_clock();
    let trained = draws(true, clock.clone(), 300);
    assert!((8..=40).contains(&trained), "{trained} of 300 training resets (7.5%: 22.5)");
    assert_eq!(draws(false, clock.clone(), 100), 0, "no plant outside training");
    let elsewhere = PlantedClock { rooms: vec!["(6, 0x3a)".to_owned()], ..clock };
    assert_eq!(draws(true, elsewhere, 100), 0, "no plant in a room not listed");
}

/// FableRules82 P3 (the owner, Dec 4: "ONLY for rooms we have to clear enemies and not just pass through"): a listed
/// room entered on a crossing visit (route step `clear: false`: the NSU Room 4:0x31 from E) plants no clock, at any
/// share; the same room entered on the visit that clears it (from W) does.
#[test]
fn a_crossing_visit_of_a_listed_room_plants_no_clock() {
    let Some(nes) = open_core() else { return };
    let mut nes = Some(nes);
    let mut plants = |start: &str| -> usize {
        let clock = PlantedClock { share: 1.0, ..generation_clock() };
        let mut env = make_env(nes.take().unwrap(), "vire", start, true, |c| c.ram_randomization.planted_clock = Some(clock));
        let count = (0..20).filter(|&seed| {
            env.reset(Some(seed), None).unwrap();
            env.clock_plant.is_some()
        }).count();
        nes = Some(release(env));
        count
    };
    assert_eq!(plants("d3first_4_31e_0"), 0, "4:0x31 from E: a crossing");
    assert_eq!(plants("d3first_4_31w_0"), 20, "4:0x31 from W: its fight");
}

/// With a share of 1: the clock goes down within its wait, a fresh dropped clock off the wall lines on a tile Link
/// reaches, and standing on it he takes it once it stops flashing.
#[test]
fn a_planted_clock_goes_down_where_link_can_take_it() {
    let Some(nes) = open_core() else { return };
    let start = "d3first_6_38s_0";
    let always = PlantedClock { share: 1.0, rooms: vec!["(6, 0x38)".to_owned()] };
    let mut env = make_env(nes, "wizzrobe", start, true, |c| c.ram_randomization.planted_clock = Some(always));
    env.reset(Some(1), None).unwrap();
    let plant = env.clock_plant.expect("drawn");
    assert!((1..=env::specialist_env::CLOCK_PLANT_WINDOW).contains(&plant.wait));
    for _ in 0..plant.wait {
        assert!(env.clock_planted.is_none());
        step(&mut env, "WAIT 4");
    }
    let (x, y) = env.clock_planted.expect("planted after its wait");
    assert!(env.clock_plant.is_none());
    let r = ram(&env);
    assert!((1..=0x0B).any(|s| (r[0x34F + s], r[0xAC + s], r[0x70 + s], r[0x84 + s], r[0x3A8 + s])
        == (0x60, item::CLOCK as u8, x, y, 0xFF)));
    assert!(0x20 < x && x < 0xD0 && 0x5D < y && y < 0xBD, "off the wall lines: ({x:#x}, {y:#x})");
    let state = env.session().state().clone();
    let wavefront = state.room().wavefront(&[Target::Tile(state.link.tile())], &[], &[], false);
    assert!(wavefront.get(Position::new(i32::from(x), i32::from(y)).tile()).is_some(), "Link reaches it");
    assert!(state.items.iter().any(|it| it.id == item::CLOCK));
    env.session_mut().apply_ram(&[(Var::LinkX, x), (Var::LinkY, y)]);
    for _ in 0..8 {
        step(&mut env, "WAIT 8");
    }
    assert_eq!(ram(&env)[INV_CLOCK as usize], 1, "taken");
}

/// 7:0x0d plants too (the owner, Dec 4), and the clock it plants is fenced while the hands are to come.
#[test]
fn the_wallmaster_room_plants_a_fenced_clock() {
    let Some(nes) = open_core() else { return };
    let start = "d3first_7_0dw_0";
    let always = PlantedClock { share: 1.0, rooms: vec!["(7, 0x0d)".to_owned()] };
    let mut env = make_env(nes, "wallmaster", start, true, |c| c.ram_randomization.planted_clock = Some(always));
    env.reset(Some(2), None).unwrap();
    // Off the W wall line, where the hands come out for Link (asm:Wallmaster_Update@CheckLinkAtWall).
    env.session_mut().apply_ram(&[(Var::LinkX, 0x40)]);
    let wait = env.clock_plant.expect("drawn").wait;
    for _ in 0..wait {
        step(&mut env, "WAIT 4");
    }
    let (x, y) = env.clock_planted.expect("planted");
    assert_eq!(env.session().state().fenced_clocks(), [(i32::from(x), i32::from(y))]);
}

// --- 3. 7:0x0d's fence ---

/// The clock at ($60, $8D), the open middle of 7:0x0d (rows 8-13 between the blocks).
const CLOCK: (u8, u8) = (0x60, 0x8D);

/// 7:0x0d with every hand waiting in its wall, the Bubbles gone (a touch blocks the sword) and a dropped clock at
/// [`CLOCK`] that can be taken at once (lifetime `$C0`, past its flashing).
fn fenced_room(nes: ZCore) -> Env {
    let mut env = make_env(nes, "wallmaster", "7_0dw_0", false, |_| {});
    env.reset(Some(1), None).unwrap();
    let r = ram(&env).to_vec();
    let mut writes = Vec::new();
    for slot in 1..=0x0Bu16 {
        match r[0x34F + slot as usize] {
            0x27 => writes.push((0xAC + slot, 0)),
            0x2B..=0x2D => writes.push((0x34F + slot, 0)),
            _ => {}
        }
    }
    writes.extend([(0x34F + 9, 0x60), (0xAC + 9, item::CLOCK as u8), (0x70 + 9, CLOCK.0), (0x84 + 9, CLOCK.1)]);
    writes.extend([(0x405 + 9, 0), (0x3A8 + 9, 0xC0)]);
    poke(&mut env, &writes);
    env
}

/// The clock taken all the same with hands in the wall (`GameView::clock_strands`): the way out W is the objective, and
/// a training episode that takes it ends as a retreat, no wrong exit. In a task that names `clock-out` it is a success
/// for an episode that began under the clock, and for that one alone.
#[test]
fn leaving_with_the_clock_while_hands_wait_is_a_retreat() {
    let Some(nes) = open_core() else { return };
    let mut env = fenced_room(nes);
    place_link(&mut env, (0x30, 0x8D), Direction::W);
    poke(&mut env, &[(INV_CLOCK, 1)]);
    let clocked = env.session().snapshot();
    assert_eq!(walk_out_w(&mut env), ("retreat".to_owned(), "neutral"), "the task names no clock-out");

    let named = |c: &mut SpecialistConfig| {
        c.endings.insert("clock-out".into(), "success".into());
    };
    let mut env = make_env(release(env), "wallmaster", "7_0dw_0", false, named);
    env.reset(Some(1), None).unwrap();
    env.restore(&clocked, "7_0dw_0").unwrap();
    assert_eq!(walk_out_w(&mut env), ("clock-out".to_owned(), "success"), "began under the clock");
    env.restore(&clocked, "7_0dw_0").unwrap();
    poke(&mut env, &[(INV_CLOCK, 0)]);
    let free = env.session().snapshot();
    env.restore(&free, "7_0dw_0").unwrap();
    poke(&mut env, &[(INV_CLOCK, 1)]);
    step(&mut env, "WAIT 4");
    assert_eq!(walk_out_w(&mut env), ("retreat".to_owned(), "neutral"), "the clock taken in the episode");
}

/// The way out takes no play away: 4:0x31 with a Keese frozen at the room's edge (SETUP: one Vire made it, `ObjType`),
/// a task free with its bombs under the route's `fights_only` rule. BOMB is offered as in the fight, by the env's
/// own mask.
#[test]
fn the_way_out_of_a_stranded_fight_keeps_the_bombs() {
    let Some(nes) = open_core() else { return };
    let mut env = make_env(nes, "vire", "d3first_4_31w_0", false, |c| c.items.bombs = env::config::BombUse::Free);
    env.reset(Some(1), None).unwrap();
    for _ in 0..12 {
        step(&mut env, "WAIT 4");
    }
    let vire = env.session().state().enemies[0].index as u16;
    place_link(&mut env, (0x20, 0x8D), Direction::E);
    let mut kept = Vec::new();
    for clock in [0, 1] {
        poke(&mut env, &[(0x658, 8), (INV_CLOCK, clock)]);
        poke(&mut env, &[(0x34F + vire, 0x1C), (0x70 + vire, 0x20), (0x84 + vire, 0xBD)]);
        // A decision, then the mask of the objective it leads to.
        step(&mut env, "WAIT 4");
        let mask = env.session().mask();
        assert!(!mask.directions(ActionKind::Bomb).is_empty(), "clock {clock}: {mask} {:?}", env.mask_rules());
        kept.push(env.session().state().clock_strands());
    }
    assert_eq!(kept, [false, true]);
    assert_eq!(walk_out_w(&mut env), ("retreat".to_owned(), "neutral"), "the way out was the objective");
}

/// MOVE W until the episode ends: its ending and outcome.
fn walk_out_w(env: &mut Env) -> (String, &'static str) {
    for _ in 0..60 {
        let r = env.step(Action::parse("MOVE W 4").unwrap()).unwrap();
        if r.terminated || r.truncated {
            return (r.info.ending().unwrap().to_owned(), r.info.outcome().unwrap());
        }
    }
    panic!("still inside");
}

/// Link's corner at `link` facing `facing`, as play leaves him there: his grid offset (`$394`) the pixels past the grid
/// point along that axis (X a multiple of 8, Y `$3D` + a multiple of 8). Written as 0 off the grid, the game takes him
/// for on it and the next frame snaps his X or Y back to the grid point (measured: X 116 facing W swung from 112).
fn place_link(env: &mut Env, link: (u8, u8), facing: Direction) {
    let offset = match facing {
        Direction::W | Direction::E => link.0 % 8,
        _ => link.1.wrapping_sub(0x3D) % 8,
    };
    env.session_mut().apply_ram(&[
        (Var::LinkX, link.0),
        (Var::LinkY, link.1),
        (Var::LinkDirection, facing.value()),
        (Var::LinkGridOffset, offset),
    ]);
}

/// Link at `link`, already facing `facing` (no turn's press first), swings: whether that took the clock.
fn swing_takes(
    env: &mut Env,
    snapshot: &zelda::SessionSnapshot<common::MachineState>,
    link: (u8, u8),
    facing: Direction,
) -> bool {
    env.restore(snapshot, "7_0dw_0").unwrap();
    place_link(env, link, facing);
    step(env, &format!("SWORD {}", facing.name()));
    step(env, "WAIT 4");
    ram(env)[INV_CLOCK as usize] != 0
}

/// The fence is wide enough (the owner: a swing from its edge cannot touch the clock): from one pixel outside it on
/// each side, facing the clock, the wooden sword's swing leaves it lying; on the W, E and N edges (one pixel inside)
/// the same swing takes it: the fence is no wider than the reach.
#[test]
fn a_swing_from_the_fence_edge_never_takes_the_clock() {
    let Some(nes) = open_core() else { return };
    let mut env = fenced_room(nes);
    let snapshot = env.session().snapshot();
    let [(x0, x1), (y0, y1)] = zelda::game::CLOCK_FENCE;
    let at = |dx: i32, dy: i32| ((i32::from(CLOCK.0) + dx) as u8, (i32::from(CLOCK.1) + dy) as u8);
    for (link, facing) in [
        (at(x0 - 1, 0), Direction::E),
        (at(x1 + 1, 0), Direction::W),
        (at(0, y0 - 1), Direction::S),
        (at(0, y1 + 1), Direction::N),
        (at(0, y1 + 1), Direction::S),
    ] {
        assert!(!swing_takes(&mut env, &snapshot, link, facing), "{link:?} facing {facing:?}");
    }
    assert!(swing_takes(&mut env, &snapshot, at(x0, 0), Direction::E), "one pixel inside the W edge");
    assert!(swing_takes(&mut env, &snapshot, at(x1, 0), Direction::W), "one pixel inside the E edge");
    assert!(swing_takes(&mut env, &snapshot, at(0, y0), Direction::S), "one pixel inside the N edge");
}

/// FableRules82 P2: a perpendicular swing off a grid point first walks Link along his line to the grid point, then
/// swings from there. Link stopped at dy = +20 walking N (grid offset −4, as play leaves him): SWORD W or E would walk
/// him to dy = +16 and the swing's corner would take the clock. The mask offers neither (it guessed 0-2 pixels along
/// the strike until then).
#[test]
fn a_turning_swing_that_walks_link_to_the_grid_is_fenced() {
    let Some(nes) = open_core() else { return };
    let mut env = fenced_room(nes);
    place_link(&mut env, (CLOCK.0, CLOCK.1 + 20), Direction::N);
    env.session_mut().apply_ram(&[(Var::LinkGridOffset, 0xFC)]);
    observe(&mut env, "7_0dw_0");
    let mask = env.session().mask().clone();
    // Full hearts: the swing is offered as BEAMS.
    for kind in [ActionKind::Sword, ActionKind::Beams] {
        let ways = mask.directions(kind);
        assert!(!ways.contains(&Direction::W) && !ways.contains(&Direction::E), "{kind:?} {ways:?}");
    }
    assert!(mask.directions(ActionKind::Beams).contains(&Direction::N), "the swing that walks him nowhere stays");
}

/// Outside the fence the mask offers no MOVE into it, and a MOVE pressed into it anyway ends at its edge; the grid
/// marks the fence as walls; once no Wallmaster is to come the fence is gone.
#[test]
fn the_mask_and_the_walk_keep_link_out_of_the_fence() {
    let Some(nes) = open_core() else { return };
    let mut env = fenced_room(nes);
    // One pixel W of the fence (Link's X − the clock's = −20): a frame's walk E (two pixels) would enter it.
    let link = (CLOCK.0 - 20, CLOCK.1);
    place_link(&mut env, link, Direction::E);
    let obs = observe(&mut env, "7_0dw_0");
    let clock = (i32::from(CLOCK.0), i32::from(CLOCK.1));
    let mask = env.session().mask().clone();
    assert!(!mask.directions(ActionKind::Move).contains(&Direction::E), "no MOVE E into the fence");
    assert!(mask.directions(ActionKind::Move).contains(&Direction::W));
    // The fence's tiles (Link's X $4D-$73, Y $75-$A0: columns 9-14, rows 7-13) are walls in the grid.
    let wall = TileClass::Wall as u8;
    assert_eq!((obs.grid[10][12], obs.grid[11][9], obs.grid[13][14]), (wall, wall, wall));
    assert_eq!(obs.grid[10][16], TileClass::Walkable as u8, "outside the fence");
    for moves in ["MOVE E 16", "MOVE E 8", "MOVE E 4"] {
        step(&mut env, moves);
        let s = env.session().state();
        let at = (s.link.position.x, s.link.position.y);
        assert!(!zelda::game::in_clock_fence(at, clock), "{moves}: Link at {at:?} inside the fence");
    }
    assert_eq!(ram(&env)[INV_CLOCK as usize], 0);
    // The hands gone: an ordinary drop.
    let r = ram(&env).to_vec();
    let hands: Vec<(u16, u8)> =
        (1..=0x0Bu16).filter(|&s| r[0x34F + s as usize] == 0x27).map(|s| (0x34F + s, 0)).collect();
    poke(&mut env, &hands);
    assert!(env.session().state().fenced_clocks().is_empty());
    let obs = observe(&mut env, "7_0dw_0");
    assert_eq!(obs.grid[10][12], TileClass::Walkable as u8);
    assert!(env.session().mask().directions(ActionKind::Move).contains(&Direction::E));
}

/// 2.0.4.0's clock rule in 4:0x31 (the vire family, its first visit, no ladder): the room's monsters gone but one Red
/// Keese across the water at ($80, $B2), where 2.0.3.0's seed 1097 stuck, and a clock lying on Link's column at
/// ($A0, $8D). The fight needs the Keese and the walk to it is long, so the clock is fenced: MOVEs N end at the fence,
/// then none is offered, and the clock stays lying. A Vire on Link's side instead: no fence, and MOVE N takes it.
#[test]
fn a_fight_with_a_monster_beyond_the_water_fences_the_clock() {
    let Some(nes) = open_core() else { return };
    let mut env = make_env(nes, "vire", "d3first_4_31w_0", false, |_| {});
    env.reset(Some(1), None).unwrap();
    for _ in 0..2 {
        step(&mut env, "MOVE E 16");
    }
    let keese = |x: u8, y: u8| [(0x34F + 1, 0x1C), (0x70 + 1, x), (0x84 + 1, y), (0x405 + 1, 0), (0xAC + 1, 0)];
    let r = ram(&env).to_vec();
    let mut writes: Vec<(u16, u8)> =
        (1..=0x0Bu16).filter(|&s| r[0x34F + s as usize] != 0).map(|s| (0x34F + s, 0)).collect();
    writes.extend(keese(0x80, 0xB2));
    writes.extend([(0x34F + 9, 0x60), (0xAC + 9, item::CLOCK as u8), (0x70 + 9, 0xA0), (0x84 + 9, 0x8D)]);
    writes.extend([(0x405 + 9, 0), (0x3A8 + 9, 0xC0), (INV_CLOCK, 0)]);
    poke(&mut env, &writes);
    place_link(&mut env, (0xA0, 0xAD), Direction::N);
    let snapshot = env.session().snapshot();
    let clock = (0xA0, 0x8D);
    step(&mut env, "WAIT N 0");
    assert!(env.session().state().monster_beyond_walk(), "the Keese is a long walk away");
    assert_eq!(env.objective().unwrap().objective.kind, zelda::objectives::ObjectiveKind::Fight);
    for moves in ["MOVE N 32", "MOVE N 16", "MOVE N 8", "MOVE N 4"] {
        if !env.session().mask().directions(ActionKind::Move).contains(&Direction::N) {
            break;
        }
        poke(&mut env, &keese(0x80, 0xB2));
        step(&mut env, moves);
        let s = env.session().state();
        let at = (s.link.position.x, s.link.position.y);
        assert!(!zelda::game::in_clock_fence(at, clock), "{moves}: Link at {at:?} inside the fence");
    }
    assert!(!env.session().mask().directions(ActionKind::Move).contains(&Direction::N), "no MOVE N into the fence");
    assert_eq!(ram(&env)[INV_CLOCK as usize], 0, "the clock still lies there");
    // A Vire on Link's side instead: an ordinary drop again (a Keese there would still fence it: it flies over the
    // water; `GameView::clock_would_strand`).
    env.restore(&snapshot, "d3first_4_31w_0").unwrap();
    poke(&mut env, &[(0x34F + 1, zelda::enums::enemy::VIRE), (0x70 + 1, 0xB0), (0x84 + 1, 0xAD)]);
    step(&mut env, "WAIT N 0");
    assert!(!env.session().state().clock_would_strand());
    for _ in 0..5 {
        step(&mut env, "MOVE N 16");
    }
    assert_ne!(ram(&env)[INV_CLOCK as usize], 0, "taken");
}

/// The clock rule against the boomerang (a boomerang takes a lying clock it flies over, game.yaml), in 6:0x39 (the
/// vire family's Dungeon 6 room, the boomerang in the bag): the room's monsters gone, a clock lying on Link's row to
/// his W. With a Red Keese in the room (water: taking the clock could strand the fight) BOOMERANG W is masked and the
/// other ways stay offered (the Keese is the boomerang's: no efficacy rule). With a Blue Darknut alone where no walk
/// reaches it (boomerang-proof, beyond the walk) the fenced clock does not keep BOOMERANG offered: the efficacy rule
/// masks it.
#[test]
fn a_fenced_clock_is_kept_from_the_boomerang() {
    let Some(nes) = open_core() else { return };
    let mut env = make_env(nes, "vire", "d3first_6_39n_0", false, |_| {});
    env.reset(Some(1), None).unwrap();
    for _ in 0..2 {
        step(&mut env, "MOVE S 16");
    }
    let monster = |id: u8, x: u8, y: u8| [(0x34F + 1, id), (0x70 + 1, x), (0x84 + 1, y), (0x405 + 1, 0), (0xAC + 1, 0)];
    let r = ram(&env).to_vec();
    let cleared: Vec<(u16, u8)> =
        (1..=0x0Bu16).filter(|&s| r[0x34F + s as usize] != 0).map(|s| (0x34F + s, 0)).collect();
    let link = (0x78, 0x8D);
    let clock = [(0x34F + 9, 0x60), (0xAC + 9, item::CLOCK as u8), (0x70 + 9, 0x40), (0x84 + 9, link.1)];
    let mut writes = cleared.clone();
    writes.extend(clock);
    writes.extend([(0x405 + 9, 0), (0x3A8 + 9, 0xC0), (INV_CLOCK, 0)]);
    poke(&mut env, &writes);
    env.session_mut().apply_ram(&[(Var::RegularBoomerang, 1)]);
    place_link(&mut env, link, Direction::S);
    let snapshot = env.session().snapshot();
    let boomerang = |env: &Env| env.session().mask().directions(ActionKind::Boomerang);
    let efficacy = |env: &Env| env.mask_rules().contains(&(ActionKind::Boomerang, "efficacy"));

    let keese = monster(zelda::enums::enemy::RED_KEESE, 0x50, 0xB0);
    poke(&mut env, &keese);
    step(&mut env, "WAIT S 0");
    poke(&mut env, &keese);
    step(&mut env, "WAIT S 0");
    let s = env.session().state();
    assert!(s.clock_would_strand() && !zelda::game::lying_clocks(ram(&env)).is_empty(), "the clock rule holds");
    assert_eq!(s.link.position.y, i32::from(link.1), "Link on the clock's row");
    assert!(!boomerang(&env).contains(&Direction::W), "no BOOMERANG over the clock: {:?}", boomerang(&env));
    assert!(!efficacy(&env), "the Keese is the boomerang's");
    assert!(boomerang(&env).contains(&Direction::E), "the other ways stay: {:?}", boomerang(&env));

    env.restore(&snapshot, "d3first_6_39n_0").unwrap();
    let darknut = monster(zelda::enums::enemy::BLUE_DARKNUT, 0x10, 0xD5);
    poke(&mut env, &darknut);
    step(&mut env, "WAIT S 0");
    poke(&mut env, &darknut);
    step(&mut env, "WAIT S 0");
    let s = env.session().state();
    let at: Vec<_> = s.active_enemies().map(|e| (e.id, e.position.x, e.position.y)).collect();
    assert!(s.clock_would_strand(), "the Darknut is beyond the walk: {at:?}, Link {:?}", s.link.position);
    assert!(efficacy(&env), "the fenced clock keeps nothing offered: {:?}", env.mask_rules());
    assert!(boomerang(&env).is_empty(), "{:?}", boomerang(&env));
}

// --- 4. 7:0x0d without the boomerang ---

/// BOOMERANG is never offered in 7:0x0d (game.yaml `no_boomerang`), where 1:0x45, the family's other room, offers it
/// for a lying rupee with the same bag.
#[test]
fn the_boomerang_is_never_offered_in_the_wallmaster_room() {
    let Some(nes) = open_core() else { return };
    assert!(DATA.map.no_boomerang(zelda::MapLocation::new(7, 0x0d, false)));
    assert!(!DATA.map.no_boomerang(zelda::MapLocation::new(1, 0x45, false)));
    let mut nes = Some(nes);
    for (start, offered) in [("1_45w_0", true), ("7_0dw_0", false)] {
        let mut env = make_env(nes.take().unwrap(), "wallmaster", start, false, |_| {});
        env.reset(Some(0), None).unwrap();
        // Off the W wall line, where the hands come out for Link; a rupee lying across the room (the boomerang fetches
        // it: offered with no monster out).
        env.session_mut().apply_ram(&[(Var::RegularBoomerang, 1), (Var::LinkX, 0x40)]);
        let rupee = [(0x34F + 9, 0x60), (0xAC + 9, item::RUPEE as u8), (0x70 + 9, 0x78), (0x84 + 9, 0x8D), (0x405 + 9, 0)];
        poke(&mut env, &rupee.into_iter().chain([(0x3A8 + 9, 0xC0)]).collect::<Vec<_>>());
        let mut seen = false;
        for _ in 0..3 {
            seen |= !env.session().mask().directions(ActionKind::Boomerang).is_empty();
            step(&mut env, "WAIT 4");
        }
        assert_eq!(seen, offered, "{start}");
        nes = Some(release(env));
    }
}

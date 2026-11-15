//! Spawn hazards (round 25; `zelda::spawns`, the objective's `spawn_hazards`, `reward.spawn_cost`): 0:0x27 entered
//! from N (`0_27n_0`) puts its six Peahats two each on the three safe spots of the facing-down list, `($50,$7D)`,
//! `($70,$8D)` and `($A0,$7D)` (zelda-asm/mechanics.md "Monster spawning"). With `spawn_cost` 0 the path search
//! behind PBRS and the `target` observation is the room's own, exactly; with a cost the way from Link's entry goes
//! round the tiles by the Peahats; once a Peahat has risen 16 pixels off its spot it is no hazard for the rest of the
//! visit.

mod common;

use common::{ZCore, open_core};
use env::config::RewardConfig;
use env::objective::{spawn_costs, target_wavefront};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;
use std::sync::Arc;
use zelda::objectives::{GameCompletion, Objective, start_route};
use zelda::room::{Target, Wavefront};
use zelda::spawns::SPAWN_LEFT;
use zelda::{Action, Direction, GameMap, LoadOptions, Position, Session, Tile};

const SPOTS: [(i32, i32); 3] = [(0x50, 0x7D), (0x70, 0x8D), (0xA0, 0x7D)];

fn at_0x27() -> Option<(Session<ZCore>, GameCompletion)> {
    let map = Arc::new(GameMap::builtin());
    let mut s = Session::new(open_core()?, map.clone());
    let state = common::load_named_state("0_27n_0").expect("0_27n_0");
    s.load(&state, &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    let (route, step) = start_route(
        &map,
        s.state().full_location(),
        Some("N"),
        None,
        &mut ChaCha8Rng::seed_from_u64(0),
        Some("d2first"),
        s.state(),
        true,
    );
    Some((s, GameCompletion::new(map, &route, step).unwrap()))
}

/// The walk down `wavefront` from `from` (the lowest neighbour by distance plus 1 plus its step cost, N S W E).
fn descent(wavefront: &Wavefront, from: Tile) -> Vec<Tile> {
    let mut path = vec![from];
    let mut here = from;
    while let Some(d) = wavefront.get(here).filter(|&d| d > 0) {
        let next = [(0, -1), (0, 1), (-1, 0), (1, 0)]
            .map(|(dx, dy)| (here.0 + dx, here.1 + dy))
            .into_iter()
            .filter_map(|t| Some((wavefront.get(t)? + 1 + wavefront.step_cost(t), t)))
            .filter(|&(cost, _)| cost <= d)
            .min_by_key(|&(cost, _)| cost);
        let Some((_, next)) = next else { break };
        path.push(next);
        here = next;
    }
    path
}

fn near_a_spot(p: Position) -> bool {
    SPOTS.iter().any(|&(x, y)| (p.x - x).abs() < 8 && (p.y - y).abs() < 8)
}

#[test]
fn peahats_of_0x27_are_spawn_hazards() {
    let Some((mut s, mut gc)) = at_0x27() else { return };
    let first = gc.objectives(None, s.state());
    assert_eq!(first.spawn_hazards.len(), 6, "{:?}", first.spawn_hazards);
    assert!(first.spawn_hazards.iter().all(|h| near_a_spot(h.position)), "{:?}", first.spawn_hazards);
    // A few frames on they rise (heading N), still on their spots.
    let prev = s.state().clone();
    s.act(Action::parse("WAIT 8").unwrap()).unwrap();
    let state = s.state();
    let objective: Objective = gc.objectives(Some(&prev), state);
    assert_eq!(objective.spawn_hazards.len(), 6);
    assert!(objective.spawn_hazards.iter().all(|h| h.heading == Direction::N), "{:?}", objective.spawn_hazards);

    // Off: no costs, the room's own search exactly (the same wavefront, step costs included).
    let off = RewardConfig::default();
    assert!(spawn_costs(&objective, &off).is_empty());
    let mut targets: Vec<Target> = objective.pbrs_targets.iter().copied().collect();
    targets.sort_unstable();
    let plain = target_wavefront(&objective, state, &off).unwrap();
    assert_eq!(plain, state.room().wavefront(&targets, &[], &[], objective.clips));

    // On: the way from Link's tile never steps where Link would touch a Peahat, now or 16 pixels up (the plain way
    // does), and passes the one at X $A0 below it: down to the strip's bottom row, not over the rising Peahat.
    let on = RewardConfig { spawn_cost: 3, ..RewardConfig::default() };
    let costed = target_wavefront(&objective, state, &on).unwrap();
    let here = state.link.tile();
    let touch: HashSet<Tile> =
        objective.spawn_hazards.iter().flat_map(|h| h.tiles()).filter(|&(_, w)| w == 2).map(|(t, _)| t).collect();
    let (way, straight) = (descent(&costed, here), descent(&plain, here));
    assert!(straight.iter().any(|t| touch.contains(t)), "the plain way passes a Peahat: {straight:?}");
    assert!(way.iter().all(|t| !touch.contains(t)), "round the Peahats: {way:?}");
    let a0 = Position::new(0xA0, 0x7D).tile();
    assert!(way.iter().filter(|t| t.0 == a0.0).all(|t| t.1 > a0.1), "below the X $A0 Peahat: {way:?}");
}

#[test]
fn a_hazard_ends_when_its_monster_leaves_the_spot() {
    let Some((mut s, mut gc)) = at_0x27() else { return };
    let mut hazards = gc.objectives(None, s.state()).spawn_hazards.len();
    assert_eq!(hazards, 6);
    let wait = Action::parse("WAIT 4").unwrap();
    for _ in 0..200 {
        let prev = s.state().clone();
        s.act(wait.clone()).unwrap();
        let objective = gc.objectives(Some(&prev), s.state());
        assert!(objective.spawn_hazards.len() <= hazards, "a hazard never comes back");
        hazards = objective.spawn_hazards.len();
        for h in &objective.spawn_hazards {
            let p = h.position;
            assert!(SPOTS.iter().any(|&(x, y)| (p.x - x).abs() < SPAWN_LEFT && (p.y - y).abs() < SPAWN_LEFT));
        }
        if hazards == 0 {
            return;
        }
    }
    panic!("the Peahats never left their spots ({hazards} left)");
}

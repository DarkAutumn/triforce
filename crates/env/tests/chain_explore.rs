//! ChainEnv (`tests/test_runner.py`) and Explorer (`tests/test_explore.py`) on zcore with scripted
//! policies in place of networks.

mod common;

use common::{MachineState, TfzStore, ZCore, open_core};
use env::StateStore;
use env::chain::{ChainEnv, ChainStatus, Route, RunResult};
use env::config::{GameData, SpecialistConfig};
use env::curriculum::{Curriculum, CurriculumSpec, load_trajectories};
use env::explore::{Explorer, random_action};
use env::specialist_env::{EnvOptions, SpecialistEnv};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::cheats::Grants;
use zelda::{Action, GameMap, LoadOptions, MapLocation, Nes, Session, power_on};

fn data() -> Arc<GameData> {
    common::game_data()
}

/// Runs one chain to its end with `policy`.
fn drive<St: StateStore<MachineState>>(
    chain: &mut ChainEnv<ZCore, St>,
    seed: u64,
    mut policy: impl FnMut(&Session<ZCore>, &mut ChaCha8Rng) -> Action,
) -> RunResult {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut status = chain.reset(Some(seed), &mut rng).expect("reset");
    loop {
        match status {
            ChainStatus::Done(r) => return r,
            ChainStatus::Act { .. } => {
                let action = policy(chain.session(), &mut rng);
                status = chain.step(action).expect("step");
            }
        }
    }
}

fn random_policy(session: &Session<ZCore>, rng: &mut ChaCha8Rng) -> Action {
    random_action(session.mask(), rng, None)
}

fn chain(nes: ZCore, data: &Arc<GameData>, route: Route) -> ChainEnv<ZCore, TfzStore> {
    ChainEnv::new(data.clone(), nes, TfzStore::new(), route)
}

fn d2first(data: &GameData) -> Route {
    Route::load(&data.map, &data.states_dir, "d2first", None, None).unwrap()
}

/// The config of `name` with `edit` applied.
fn config(
    data: &GameData,
    name: &str,
    edit: impl FnOnce(&mut SpecialistConfig),
) -> Arc<SpecialistConfig> {
    let mut c = (*data.specialists[name]).clone();
    edit(&mut c);
    Arc::new(c)
}

fn parse(a: &str) -> Action {
    Action::parse(a).unwrap()
}

#[test]
fn route_definition() {
    let data = data();
    let (map, states) = (&data.map, &data.states_dir);
    let route = Route::load(map, states, "d2first", None, None).unwrap();
    assert_eq!(route.start_state, "start");
    assert_eq!((route.terminal, route.final_triforce, route.final_end), (None, None, true));
    let stop = MapLocation::new(1, 0x73, false);
    assert_eq!(
        Route::load(map, states, "d2first", Some(stop), None)
            .unwrap()
            .terminal,
        Some(stop)
    );
    assert!(Route::load(map, states, "no-such-route", None, None).is_err());
}

/// Every route step names the family of its room.  An experiment route names none (`clips-gauntlet`: a specialist
/// naming the route draws its steps), but its rooms are in families too.  A `terminal` step (the route ends on
/// entering its room) is never played and needs no family.
#[test]
fn every_route_room_has_a_specialist() {
    let data = data();
    for (name, steps) in &data.map.routes {
        let experiment = steps.iter().all(|step| step.specialist.is_none());
        for step in steps {
            let family = data.route_specialist_for(name, step.location());
            if experiment {
                assert!(family.is_some(), "{name} {step:?}");
            } else if step.exit != "terminal" {
                assert_eq!(family, step.specialist.as_deref(), "{name} {:?}", step);
            }
        }
    }
}

/// The chain tests, one test each (`chain_runs::<case>`), so they run in parallel.  A case takes a powered-on
/// emulator and hands it back.
macro_rules! chain_runs {
    ($($case:ident),* $(,)?) => {
        mod chain_runs {
            $(
                #[test]
                fn $case() {
                    let Some(nes) = super::open_core() else { return };
                    super::$case(nes, &super::data());
                }
            )*
        }
    };
}

chain_runs!(
    untagged_room_stops_with_clear_error,
    wrong_exit_into_untagged_room_is_a_failure,
    missing_model_is_an_error,
    run_records_rooms_and_ends_cleanly,
    same_seed_same_run,
    no_room_progress_threshold_replaces_flat_budget,
    no_room_progress_preserves_global_guard_and_disabled_budget,
    a_room_limit_caps_every_familys_budget,
    room_exit_resets_visit_clock,
    lynel_retreat_continues_the_run,
    a_fight_the_clock_stranded_is_left_and_played_again,
    cave_bounce_hits_the_wrong_exit_limit,
    back_and_forth_hits_the_bounce_limit,
    mid_route_triforce_is_the_correct_exit,
    the_100_percent_route_ends_as_an_error_short_of_an_item,
    harvested_states_hold_no_granted_bomb,
    an_every_room_harvest_sees_a_same_family_entry,
    a_granted_bomb_only_opens_the_wall_in_a_chain,
    one_room_entries_reset_the_observation,
    target_observation_follows_the_acting_specialist,
    a_stop_step_ends_the_run_and_a_checkpoint_continues_it,
    a_stop_step_after_a_triforce_ends_the_run_on_the_overworld,
    a_power_on_start_boots_the_game_by_inputs_alone,
    chain_rewards_are_the_training_rewards,
);

/// `data` with `location`'s game.yaml `specialist:` tag removed.
fn untag(data: &Arc<GameData>, location: MapLocation) -> Arc<GameData> {
    let mut map = GameMap::builtin();
    map.get_mut(location).unwrap().specialist = None;
    Arc::new(GameData {
        root: data.root.clone(),
        map: Arc::new(map),
        families: data.families.clone(),
        chain_hp: data.chain_hp.clone(),
        arrival_tables: data.arrival_tables.clone(),
        heart_values: data.heart_values.clone(),
        namespace_heart_values: data.namespace_heart_values.clone(),
        specialists: data.specialists.clone(),
        chain_specialists: data.chain_specialists.clone(),
        states_dir: data.states_dir.clone(),
        trajectories_dir: data.trajectories_dir.clone(),
        entry_rules: data.entry_rules.clone(),
        drop_states: data.drop_states.clone(),
    })
}

fn untagged_room_stops_with_clear_error(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let untagged = untag(data, MapLocation::new(0, 0x77, false));
    let mut c = chain(nes, &untagged, d2first(data));
    let r = drive(&mut c, 0, random_policy);
    assert_eq!(r.result, "error");
    assert!(
        r.reason.contains("no specialist") && r.reason.contains("0x77"),
        "{}",
        r.reason
    );
    c.into_parts().0.into_nes()
}

fn wrong_exit_into_untagged_room_is_a_failure(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    // 0x76 (W of the start room) is tagged since round 22 (the wrap way to Dungeon 3): untagged here.
    let untagged = untag(data, MapLocation::new(0, 0x76, false));
    let mut c = chain(nes, &untagged, d2first(data));
    c.max_steps = 200;
    let r = drive(&mut c, 0, |_, _| parse("MOVE W 16"));
    assert_eq!(r.result, "failure");
    assert!(
        r.reason.contains("untagged") && r.reason.contains("0x76"),
        "{}",
        r.reason
    );
    let last = r.rooms.last().unwrap();
    assert_eq!(
        (last.room.as_str(), last.outcome.as_str()),
        ("0x77", "exit-wrong")
    );
    c.into_parts().0.into_nes()
}

fn missing_model_is_an_error(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let mut c = chain(nes, data, d2first(data));
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let status = c.reset(Some(0), &mut rng).unwrap();
    let ChainStatus::Act {
        specialist,
        new_room,
        ..
    } = status
    else {
        panic!("expected Act")
    };
    assert!(new_room);
    let r = c.fail(format!("no promoted model for specialist {specialist}"));
    assert_eq!(r.result, "error");
    assert_eq!(&*specialist, "ow-start", "the route's first step");
    assert_eq!(r.rooms[0].outcome, "error");
    assert!(
        c.step(parse("WAIT 8")).is_err(),
        "a finished run takes no more steps"
    );
    c.into_parts().0.into_nes()
}

/// The chain fills `target` only for specialists with `obs.target` on, from the same wavefront their env uses.
fn target_observation_follows_the_acting_specialist(mut nes: ZCore, data: &Arc<GameData>) -> ZCore {
    for on in [false, true] {
        let mut c = chain(nes, data, d2first(data));
        c.configs.insert(
            "ow-start".into(),
            config(data, "ow-start", |c| c.obs.target = on),
        );
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let mut status = c.reset(Some(0), &mut rng).unwrap();
        for step in 0..3 {
            let ChainStatus::Act { obs, .. } = status else {
                panic!("expected Act")
            };
            if on {
                // The start room's exit is reachable: a walking distance and one first step.
                assert!(obs.target[4] > 0.0 && obs.target[4] < 1.0, "{step}: {:?}", obs.target);
                assert_eq!(obs.target[..4].iter().sum::<f32>(), 1.0, "{step}: {:?}", obs.target);
            } else {
                assert!(obs.target.iter().all(|&x| x == 0.0), "{step}: {:?}", obs.target);
            }
            status = c.step(parse("WAIT 8")).unwrap();
        }
        nes = c.into_parts().0.into_nes();
    }
    nes
}

fn run_records_rooms_and_ends_cleanly(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let mut c = chain(nes, data, d2first(data));
    c.max_steps = 150;
    let r = drive(&mut c, 3, random_policy);
    assert!(r.result == "failure" || r.result == "success", "{r:?}");
    assert_eq!(r.rooms[0].specialist, "ow-start");
    assert_eq!(r.steps, r.rooms.iter().map(|x| x.steps).sum::<u64>());
    assert!(r.rooms.iter().all(|x| x.outcome != "in-progress"));
    // A random policy may also leave into an untagged room (ow-start's CLIP W/E wraps, round 21): `exit-wrong`.
    let last = r.rooms.last().unwrap();
    assert!(["stuck", "death", "milestone", "exit-wrong"].contains(&last.outcome.as_str()), "{} {}", last.outcome, r.reason);
    let room = &r.to_json()["rooms"][0];
    assert_eq!(room["specialist"], "ow-start");
    let n = |k: &str| room[k].as_u64().unwrap();
    assert_eq!(
        n("hearts_dropped"),
        n("hearts_taken") + n("hearts_left") + n("hearts_expired")
    );
    // Round 25's supply fields: the streak never falls below its entry value within the record's maximum, and every
    // followed drop has a fate.
    assert!(n("streak_max") >= n("streak_in"));
    for d in room["drops"].as_array().unwrap() {
        assert!(["taken", "expired", "left", "death"].contains(&d["fate"].as_str().unwrap()), "{d}");
    }
    c.into_parts().0.into_nes()
}

fn same_seed_same_run(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let mut c = chain(nes, data, d2first(data));
    c.max_steps = 60;
    let first = drive(&mut c, 7, random_policy);
    let second = drive(&mut c, 7, random_policy);
    assert_eq!(first.to_json(), second.to_json());
    assert_eq!(first.steps, 60);
    c.into_parts().0.into_nes()
}

fn no_room_progress_threshold_replaces_flat_budget(
    nes: ZCore,
    data: &Arc<GameData>,
) -> ZCore {
    let mut c = chain(nes, data, d2first(data));
    c.min_room_steps = 2;
    c.max_steps = 20;
    c.configs.insert(
        "ow-start".into(),
        config(data, "ow-start", |c| {
            c.no_progress_steps = Some(4);
            c.max_steps = 1;
        }),
    );
    let r = drive(&mut c, 0, |_, _| parse("WAIT 8"));
    assert_eq!(r.steps, 4);
    assert_eq!(r.result, "failure");
    let last = r.rooms.last().unwrap();
    assert_eq!(last.outcome, "stuck");
    assert!(r.reason.contains("no-room-progress"), "{}", r.reason);
    let linger = last.linger.unwrap();
    assert_eq!(linger.tail_steps, 4);
    assert_eq!(linger.tail_frames as u64, last.frames);
    c.into_parts().0.into_nes()
}

fn no_room_progress_preserves_global_guard_and_disabled_budget(
    mut nes: ZCore,
    data: &Arc<GameData>,
) -> ZCore {
    for enabled in [false, true] {
        let mut c = chain(nes, data, d2first(data));
        c.min_room_steps = 3;
        c.max_steps = 5;
        c.configs.insert(
            "ow-start".into(),
            config(data, "ow-start", |c| {
                c.no_progress_steps = enabled.then_some(20);
                c.max_steps = 1;
            }),
        );
        let r = drive(&mut c, 0, |_, _| parse("WAIT 8"));
        assert_eq!(r.result, "failure");
        assert_eq!(r.rooms.last().unwrap().outcome, "stuck");
        assert_eq!(r.steps, if enabled { 5 } else { 3 });
        // The step budgets end it, not the (longer) no-progress threshold.
        assert!(!r.reason.contains("no-room-progress"), "{}", r.reason);
        assert_eq!(
            r.rooms.last().unwrap().linger.unwrap().tail_steps as u64,
            r.steps
        );
        nes = c.into_parts().0.into_nes();
    }
    nes
}

/// `ChainEnv::max_room_steps`: whatever the family's own budget (a flat one far above it, a no-progress threshold with
/// no budget at all), the run ends on the limit's action in the room; without it neither has ended by then.
fn a_room_limit_caps_every_familys_budget(mut nes: ZCore, data: &Arc<GameData>) -> ZCore {
    for (no_progress, limit) in [(None, None), (None, Some(6)), (Some(500), None), (Some(500), Some(6))] {
        let mut c = chain(nes, data, d2first(data));
        c.max_steps = 12;
        c.max_room_steps = limit;
        c.configs.insert(
            "ow-start".into(),
            config(data, "ow-start", |c| {
                c.no_progress_steps = no_progress;
                c.max_steps = 3000;
            }),
        );
        let r = drive(&mut c, 0, |_, _| parse("WAIT 8"));
        assert_eq!((r.steps, r.rooms.len(), r.rooms[0].outcome.as_str()), (limit.unwrap_or(12), 1, "stuck"));
        let reason = match limit {
            Some(_) => "room-limit: ow-start took 6 actions in (level 0, room 0x77) (limit 6)",
            None => "run exceeded 12 steps",
        };
        assert_eq!(r.reason, reason);
        nes = c.into_parts().0.into_nes();
    }
    nes
}

fn room_exit_resets_visit_clock(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some("0_77cave_0")).unwrap();
    let mut c = chain(nes, data, route);
    c.max_steps = 100;
    c.configs.insert(
        "ow-start".into(),
        config(data, "ow-start", |c| c.no_progress_steps = Some(20)),
    );
    let r = drive(&mut c, 0, |s, _| {
        if s.state().in_cave() {
            parse("MOVE S 16")
        } else {
            parse("WAIT 8")
        }
    });
    assert_eq!(r.result, "failure");
    assert!(r.reason.contains("no-room-progress"), "{}", r.reason);
    assert_eq!(r.rooms.len(), 2);
    let (old, new) = (&r.rooms[0], &r.rooms[1]);
    assert!(old.in_cave && old.linger.unwrap().tail_steps == 0);
    let linger = new.linger.unwrap();
    assert!(!new.in_cave);
    assert_eq!(
        (new.steps, linger.steps as u64, linger.tail_steps as u64),
        (20, 20, 20)
    );
    c.into_parts().0.into_nes()
}

/// Leaving 0x0a S before the white sword (routes.yaml `retreat: S`, the owner Nov 8) doesn't end the run: the visit ends as
/// `retreat`, the run goes on in 0x1a, whose objective sends Link back N (a correct exit).  A retreat beyond the
/// run's cap (`MAX_RETREATS` = 3; 1 here) ends the run as a failure, `retreat-limit`.
fn lynel_retreat_continues_the_run(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    assert_eq!(env::chain::MAX_RETREATS, 3);
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some("0_0as_0")).unwrap();
    let mut c = chain(nes, data, route);
    c.max_steps = 400;
    c.max_retreats = 1;
    let (south, north, wait) = (parse("MOVE S 16"), parse("MOVE N 16"), parse("WAIT 8"));
    let r = drive(&mut c, 0, |s, _| {
        let want = if s.state().full_location() == MapLocation::new(0, 0x0a, false) { south } else { north };
        if s.mask().is_allowed(&want) { want } else { wait }
    });
    let rooms: Vec<_> = r.rooms.iter().map(|x| (x.room.as_str(), x.specialist.as_str(), x.outcome.as_str())).collect();
    assert_eq!(rooms[0], ("0x0a", "ow-lynel", "retreat"), "{r:?}");
    assert_eq!(rooms[1], ("0x1a", "ow-tektite", "exit-correct"), "{r:?}");
    assert_eq!(r.retreats, 2, "{r:?}");
    assert_eq!(rooms.last().unwrap(), &("0x0a", "ow-lynel", "retreat-limit"), "{r:?}");
    assert_eq!(r.result, "failure");
    assert!(r.reason.starts_with("retreat-limit"), "{}", r.reason);
    assert_eq!(r.to_json()["retreats"], 2);
    c.into_parts().0.into_nes()
}

/// 7:0x0d under the clock with the hands in the wall (SETUP: `InvClock` written on every visit): out W, a `retreat`
/// counted apart from the route's own; back in through 0x0c, a correct exit and no bounce; the clock over and the
/// same step again. The fourth such retreat of a run ends it.
fn a_fight_the_clock_stranded_is_left_and_played_again(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let route = Route::load(&data.map, &data.states_dir, "d3first", None, Some("d3first_7_0dw_0")).unwrap();
    let mut c = chain(nes, data, route);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut status = c.reset(Some(0), &mut rng).expect("reset");
    let (mut here, mut waits, mut visits) = (0, 0, 0);
    let r = loop {
        let new_room = match status {
            ChainStatus::Done(r) => break r,
            ChainStatus::Act { new_room, .. } => new_room,
        };
        let state = c.session().state();
        let room = state.full_location().value;
        if new_room && room != here {
            assert!(!state.holds_clock(), "a room change ends the clock");
            (here, waits) = (room, 0);
            visits += u32::from(room == 0x0d);
        }
        let action = if room == 0x0c {
            "MOVE E 8"
        } else if waits < 3 {
            waits += 1;
            if waits == 3 {
                c.session_mut().apply_ram(&[(zelda::Var::Clock, 1)]);
            }
            "WAIT 4"
        } else {
            "MOVE W 8"
        };
        status = c.step(parse(action)).expect("step");
    };
    let rooms: Vec<_> = r.rooms.iter().map(|x| (x.room.as_str(), x.outcome.as_str(), x.step)).collect();
    let (out, back) = (("0x0d", "retreat", rooms[0].2), ("0x0c", "exit-correct", None));
    assert_eq!(rooms, [out, back, out, back, out, back, ("0x0d", "retreat-limit", rooms[0].2)], "{r:?}");
    assert_eq!((r.clock_retreats, r.retreats, r.wrong_exits, visits), (4, 0, 0, 4), "{r:?}");
    assert!(r.reason.starts_with("retreat-limit"), "{}", r.reason);
    c.into_parts().0.into_nes()
}

/// F157: wrong exits into tagged rooms (here out of the sword cave S without the sword, and random walking after)
/// are counted per run; the `max_wrong_exits`-th ends the run `stuck`, not the run cap.
fn cave_bounce_hits_the_wrong_exit_limit(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    assert_eq!(env::chain::MAX_WRONG_EXITS, 20);
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some("0_77cave_0")).unwrap();
    let mut c = chain(nes, data, route);
    c.max_steps = 5000;
    c.max_wrong_exits = 3;
    let south = parse("MOVE S 16");
    // Seed 1: seed 0's random walk left the route into untagged 0:0x79 once the 2.0.2.0 mask changed its draws.
    let r = drive(&mut c, 1, |s, rng| {
        if s.state().in_cave() && s.mask().is_allowed(&south) { south } else { random_policy(s, rng) }
    });
    let rooms: Vec<_> = r.rooms.iter().map(|x| (&x.room, x.in_cave, &x.outcome, x.steps)).collect();
    assert_eq!(r.result, "failure", "{}", r.reason);
    assert!(r.reason.starts_with("wrong-exit-limit"), "{} {rooms:?}", r.reason);
    assert!(r.steps < 5000);
    assert_eq!(r.wrong_exits, 3);
    assert_eq!(r.to_json()["wrong_exits"], 3);
    assert_eq!(r.rooms.last().unwrap().outcome, "stuck");
    assert_eq!(r.rooms.iter().filter(|x| x.outcome == "exit-wrong").count(), 2);
    c.into_parts().0.into_nes()
}

/// The owner, Nov 11: walking back into the room before the last and forward again once or twice is fine; the 5th return
/// in a row (`MAX_BOUNCES`) ends the run `stuck` (`bounce-limit`), before the wrong-exit limit.  Here Link walks
/// between 0x4d and 0x4c from 0x4d's route entry.
fn back_and_forth_hits_the_bounce_limit(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    assert_eq!(env::chain::MAX_BOUNCES, 5);
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some("0_4ds_0")).unwrap();
    let mut c = chain(nes, data, route);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let ChainStatus::Act { .. } = c.reset(Some(0), &mut rng).unwrap() else { panic!("run ended at reset") };
    let (east, west) = (MapLocation::new(0, 0x4d, false), MapLocation::new(0, 0x4c, false));
    let mut done = None;
    while done.is_none() {
        let target = if c.session().state().full_location() == east { west } else { east };
        for a in walk_to(&mut c, target) {
            if let ChainStatus::Done(r) = c.step(a).unwrap() {
                done = Some(r);
                break;
            }
        }
    }
    let r = done.unwrap();
    let rooms: Vec<_> = r.rooms.iter().map(|x| (x.room.as_str(), x.outcome.as_str())).collect();
    assert_eq!(r.result, "failure", "{rooms:?}");
    assert!(r.reason.starts_with("bounce-limit"), "{} {rooms:?}", r.reason);
    assert_eq!(rooms.len(), 6, "0x4d, then 0x4c and 4 returns: {rooms:?}");
    assert_eq!(rooms.last().unwrap(), &("0x4c", "stuck"));
    assert!(r.wrong_exits < env::chain::MAX_WRONG_EXITS);
    c.into_parts().0.into_nes()
}

/// F135: taking a triforce the route takes before its last (Dungeon 2's in 2:0x0d) is that room's correct exit,
/// and the handoff it causes (0:0x3c out of the dungeon) is harvested.
fn mid_route_triforce_is_the_correct_exit(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some("2_0de_0")).unwrap();
    let mut c = chain(nes, data, route);
    let dir = tempfile::tempdir().unwrap();
    c.set_harvest(Some(dir.path().to_path_buf()), false);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let ChainStatus::Act { .. } = c.reset(Some(0), &mut rng).unwrap() else { panic!("run ended at reset") };
    if let Some(r) = walk_onto_the_triforce(&mut c) {
        panic!("run ended on the walk: {r:?}");
    }
    // The run goes on out of the dungeon (only the route's last triforce ends it); wait for the 0x3c entry.
    while c.result().unwrap().rooms.len() < 2 {
        if let ChainStatus::Done(r) = c.step(parse("WAIT 8")).unwrap() {
            panic!("run ended before 0x3c: {r:?}");
        }
    }
    let r = c.result().unwrap();
    let rooms: Vec<_> = r.rooms.iter().map(|x| (x.level, x.room.as_str(), x.outcome.as_str())).collect();
    assert_eq!(rooms, [(2, "0x0d", "exit-correct"), (0, "0x3c", "in-progress")]);
    assert!(dir.path().join("ow-octorok/0_3cc_h0_1.state").is_file());
    c.into_parts().0.into_nes()
}

/// The 100% route's last room (`items: all`), walked from its door up to Zelda: with the whole list the run is a
/// success; a heart container short (test setup: taken away inside the room, past every other check) it is an error
/// that names it, never a result.
fn the_100_percent_route_ends_as_an_error_short_of_an_item(mut nes: ZCore, data: &Arc<GameData>) -> ZCore {
    for short in [false, true] {
        let route = Route::load(&data.map, &data.states_dir, "hundred", None, Some("hundred_9_32s_0")).unwrap();
        let mut c = chain(nes, data, route);
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let mut status = c.reset(Some(0), &mut rng).unwrap();
        if short {
            let hearts = c.session().state().peek(0x66F);
            zelda::Nes::poke(c.session_mut().nes_mut(), 0x66F, hearts - 0x10);
        }
        let mut n = 0;
        let r = loop {
            match status {
                ChainStatus::Done(r) => break r,
                ChainStatus::Act { .. } => {
                    n += 1;
                    assert!(n < 300, "Zelda was not reached");
                    // Up the middle, a swing at the fires every other decision; back a step where neither is offered.
                    let (swing, up) = ([parse("SWORD N"), parse("BEAMS N")], [parse("MOVE N 8")]);
                    let order = if n % 2 == 0 { [&swing[..], &up[..]] } else { [&up[..], &swing[..]] };
                    let action = *order
                        .iter()
                        .flat_map(|actions| actions.iter())
                        .find(|a| c.session().mask().is_allowed(a))
                        .unwrap_or(&parse("MOVE S 8"));
                    status = c.step(action).unwrap();
                }
            }
        };
        let last = r.rooms.last().unwrap().outcome.as_str();
        if short {
            assert_eq!((r.result.as_str(), last), ("error", "error"), "{}", r.reason);
            assert!(r.reason.contains("without 15 heart containers of 16"), "{}", r.reason);
        } else {
            assert_eq!((r.result.as_str(), last), ("success", "milestone"), "{}", r.reason);
        }
        nes = c.into_parts().0.into_nes();
    }
    nes
}

/// Walks the chain onto the triforce of the room it is in: a breadth-first search over Link's tiles finds the
/// walk, the chain then plays it.  Returns the run's result if the walk ended it (the step that takes the
/// triforce goes on until Link stands outside the dungeon).
fn walk_onto_the_triforce(c: &mut ChainEnv<ZCore, TfzStore>) -> Option<RunResult> {
    let start = c.session().snapshot();
    let mut queue = std::collections::VecDeque::from([(start.clone(), Vec::new())]);
    let mut seen = std::collections::HashSet::from([c.session().state().link.tile()]);
    let mut path = None;
    while let Some((snap, actions)) = queue.pop_front() {
        c.session_mut().restore(&snap);
        for d in c.session().mask().directions(zelda::ActionKind::Move) {
            let a = zelda::Action::new(zelda::ActionKind::Move, d, 8).unwrap();
            c.session_mut().restore(&snap);
            let change = c.session_mut().act(a).unwrap();
            let mut next = actions.clone();
            next.push(a);
            if change.gained_triforce() {
                path = Some(next);
                break;
            }
            if !change.changed_location() && seen.insert(change.state.link.tile()) {
                queue.push_back((c.session().snapshot(), next));
            }
        }
        if path.is_some() {
            break;
        }
    }
    c.session_mut().restore(&start);
    for a in path.expect("a walk onto the triforce") {
        if let ChainStatus::Done(r) = c.step(a).unwrap() {
            return Some(r);
        }
    }
    None
}

/// A route with a stop step ends the run, a success, on entering that step's room by the route's exit; a
/// route with a checkpoint starts from the state another run ended in, exactly as it is, on its route step.
fn a_stop_step_ends_the_run_and_a_checkpoint_continues_it(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let load = |start: Option<&str>| Route::load(&data.map, &data.states_dir, "d2first", None, start).unwrap();
    let steps = data.map.routes["d2first"].len();
    // 0x3c, where Link comes out of Dungeon 2 (step 24): straight south is 0x4c (step 25).
    let mut c = chain(nes, data, load(Some("0_3cc_0")).with_stop_step(&data.map, 25).unwrap());
    let r = drive(&mut c, 0, |_, _| parse("MOVE S 16"));
    assert_eq!((r.result.as_str(), r.reason.as_str()), ("success", "reached route step 25 (level 0, room 0x4c)"));
    let rooms: Vec<_> = r.rooms.iter().map(|x| (x.room.as_str(), x.specialist.as_str(), x.outcome.as_str())).collect();
    assert_eq!(rooms, [("0x3c", "ow-octorok", "exit-correct"), ("0x4c", "-", "milestone")]);
    assert_eq!(c.context(), (Some(25), Grants::default()));
    let end: Arc<[u8]> = Arc::from(common::encode_state(&c.session().snapshot()).unwrap());
    let (ram, prg_ram) = (*c.session().nes().ram(), *c.session().nes().prg_ram());

    // A wrong exit that lands in the stop step's room is not reaching the step: Dungeon 6's 0x29 (step 268, its key
    // to take since round 31) left S without the key is 0x39 from N, step 269's room and side, and the run goes on.
    let mut c = chain(c.into_parts().0.into_nes(), data, load(Some("6_29w_0")).with_stop_step(&data.map, 269).unwrap());
    assert!(matches!(c.reset(Some(0), &mut ChaCha8Rng::seed_from_u64(0)).unwrap(), ChainStatus::Act { .. }));
    for a in walk_to(&mut c, MapLocation::new(6, 0x39, false)) {
        assert!(matches!(c.step(a).unwrap(), ChainStatus::Act { .. }));
    }
    let rooms: Vec<_> = c.result().unwrap().rooms.iter().map(|x| (x.room.as_str(), x.outcome.as_str())).collect();
    assert_eq!((rooms, c.context().0), (vec![("0x29", "exit-wrong"), ("0x39", "in-progress")], Some(269)));

    // What a route refuses: a stop step not after the start step or off the route, two ways to stop, two starts.
    let error = |route: Result<Route, String>| route.expect_err("refused");
    assert!(error(load(Some("0_3cc_0")).with_stop_step(&data.map, 24)).contains("after its start step 24"));
    assert!(error(load(None).with_stop_step(&data.map, 0)).contains("after its start step 0"));
    assert!(error(load(None).with_stop_step(&data.map, steps)).contains("is not a step of route 'd2first'"));
    let stop_at = Route::load(&data.map, &data.states_dir, "d2first", Some(MapLocation::new(1, 0x73, false)), None);
    assert!(error(stop_at.unwrap().with_stop_step(&data.map, 3)).contains("exclusive"));
    assert!(error(load(Some("0_3cc_0")).with_power_on("LINK", Some(0))).contains("replaces the game start"));
    assert!(error(load(Some("0_3cc_0")).with_checkpoint(&data.map, end.clone(), 25, Grants::default()))
        .contains("replaces the game start"));
    assert!(error(load(None).with_checkpoint(&data.map, end.clone(), steps, Grants::default()))
        .contains("is not a step"));
    assert!(error(load(None).with_power_on("ZELDA", None)).contains("second quest"));
    assert!(load(None).with_power_on("LINK", Some(1_000_000)).is_ok(), "no cap on a fixed delay");
    let checkpoint = load(None).with_checkpoint(&data.map, end.clone(), 25, Grants::default()).unwrap();
    assert!(error(checkpoint.clone().with_stop_step(&data.map, 25)).contains("after its start step 25"));

    // From the checkpoint: no frame runs and nothing is written, whatever the seed.
    let mut c = chain(c.into_parts().0.into_nes(), data, checkpoint.with_stop_step(&data.map, 26).unwrap());
    let acting = data.specialist_for(MapLocation::new(0, 0x4c, false)).unwrap();
    for seed in [5, 6] {
        let status = c.reset(Some(seed), &mut ChaCha8Rng::seed_from_u64(seed)).unwrap();
        let ChainStatus::Act { specialist, new_room, .. } = status else { panic!("run ended at reset") };
        assert_eq!((&*specialist, new_room), (acting, true));
        assert_eq!(c.session().frame(), 0, "the checkpoint runs no frame");
        assert!(c.session().nes().ram() == &ram && c.session().nes().prg_ram() == &prg_ram);
        assert_eq!(c.context().0, Some(25));
        let rooms = &c.result().unwrap().rooms;
        assert_eq!((rooms.len(), rooms[0].level, rooms[0].room.as_str()), (1, 0, "0x4c"));
    }
    // The run goes on from there (the stop step is not the room it starts in).
    assert!(matches!(c.step(parse("WAIT 8")).unwrap(), ChainStatus::Act { .. }));

    // With the RNG redrawn, the checkpoint is another game per seed (models acting by argmax would otherwise
    // play the same one every time): the game's RNG register ($18-$24) is another natural state (one the game
    // holds, `zelda::rng`), and nothing else differs.
    let redrawn = load(None).with_checkpoint(&data.map, end.clone(), 25, Grants::default()).unwrap();
    let mut c = chain(c.into_parts().0.into_nes(), data, redrawn.redrawing_rng(true));
    let mut draw = |seed: u64| {
        assert!(matches!(c.reset(Some(seed), &mut ChaCha8Rng::seed_from_u64(seed)).unwrap(), ChainStatus::Act { .. }));
        assert_eq!((c.session().frame(), c.context().0), (0, Some(25)));
        let phase = c.session().rng_phase().expect("the redraw's phase");
        assert_eq!(zelda::rng::read(c.session().nes()), zelda::rng::natural(phase));
        assert!(zelda::rng::on_cycle(&zelda::rng::read(c.session().nes())));
        (c.session().nes().ram().to_vec(), c.session().nes().prg_ram().to_vec(), phase)
    };
    let ((five, prg_five, p5), (again, _, p5_again), (six, _, p6)) = (draw(5), draw(5), draw(6));
    assert!(five == again && p5 == p5_again && prg_five == prg_ram.to_vec(), "the same seed is the same game");
    assert_ne!(p5, p6, "another seed is another phase");
    assert_ne!(five[0x18..=0x24], six[0x18..=0x24], "another seed is another one");
    assert_ne!(five[0x18..=0x24], ram[0x18..=0x24]);
    let differ: Vec<usize> = (0..ram.len()).filter(|&at| five[at] != ram[at]).collect();
    assert!(differ.iter().all(|at| (0x18..=0x24).contains(at)), "only the RNG bytes are written: {differ:?}");

    // Bytes that are no state end the run as an error, like a start state that can't be loaded.
    let junk = load(None).with_checkpoint(&data.map, Arc::from(&b"not a state"[..]), 25, Grants::default());
    let mut c = chain(c.into_parts().0.into_nes(), data, junk.unwrap());
    let ChainStatus::Done(r) = c.reset(Some(0), &mut ChaCha8Rng::seed_from_u64(0)).unwrap() else { panic!() };
    assert_eq!(r.result, "error");
    assert!(r.reason.contains("TFZSTATE"), "{}", r.reason);
    c.into_parts().0.into_nes()
}

/// The golden path's checkpoints: the step after a mid-route triforce is the overworld room Link comes out
/// in.  A run stopped on that step ends there with Link controllable, and its end state is a checkpoint.
fn a_stop_step_after_a_triforce_ends_the_run_on_the_overworld(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let steps = &data.map.routes["d2first"];
    let triforce = steps.iter().position(|s| s.exit == "triforce").unwrap();
    assert_eq!((steps[triforce].level, steps[triforce].room, triforce), (2, 0x0d, 23));
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some("2_0de_0")).unwrap();
    let mut c = chain(nes, data, route.with_stop_step(&data.map, triforce + 1).unwrap());
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let ChainStatus::Act { .. } = c.reset(Some(0), &mut rng).unwrap() else { panic!("run ended at reset") };
    let r = walk_onto_the_triforce(&mut c).expect("taking the triforce ends the run outside the dungeon");
    assert_eq!((r.result.as_str(), r.reason.as_str()), ("success", "reached route step 24 (level 0, room 0x3c)"));
    let rooms: Vec<_> = r.rooms.iter().map(|x| (x.level, x.room.as_str(), x.outcome.as_str())).collect();
    assert_eq!(rooms, [(2, "0x0d", "exit-correct"), (0, "0x3c", "milestone")]);
    let state = c.session().state().clone();
    assert_eq!((c.session().nes().peek(0x12), state.level(), state.location()), (5, 0, 0x3c));
    assert!(state.has_triforce(2));
    assert_eq!(c.context().0, Some(triforce + 1));
    c.into_parts().0.into_nes()
}

/// A power-on start plays the boot inputs and nothing else: the machine is the one a bare emulator reaches
/// with `power_on::boot` (and control gained), on the route's first step; without a fixed delay the run's
/// seed gives it, a frame rule per seed (`power_on::run_delay`).
fn a_power_on_start_boots_the_game_by_inputs_alone(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let mut c = chain(nes, data, d2first(data).with_power_on("link", Some(0)).unwrap());
    let status = c.reset(Some(9), &mut ChaCha8Rng::seed_from_u64(9)).unwrap();
    let ChainStatus::Act { specialist, .. } = status else { panic!("run ended at reset") };
    assert_eq!(&*specialist, "ow-start");
    assert_eq!(c.booted(), Some(("LINK", 0)));
    assert_eq!(c.session().state().full_location(), MapLocation::new(0, 0x77, false));
    assert_eq!(c.context(), (Some(0), Grants::default()));
    let mut bare = open_core().unwrap();
    power_on::boot(&mut bare, "LINK", 0).unwrap();
    let mut session = Session::new(bare, data.map.clone());
    let live = session.nes().snapshot();
    session.load(&live, &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    assert!(session.nes().ram() == c.session().nes().ram(), "RAM");
    assert!(session.nes().prg_ram() == c.session().nes().prg_ram(), "PRG-RAM");

    // Without a fixed delay the seed is the run's index: seed k waits k frame rules (4k frames), whatever the
    // run's generator.
    let mut c = chain(c.into_parts().0.into_nes(), data, d2first(data).with_power_on("LINK", None).unwrap());
    let mut boot = |seed: u64, draw: u64| {
        let status = c.reset(Some(seed), &mut ChaCha8Rng::seed_from_u64(draw)).unwrap();
        assert!(matches!(status, ChainStatus::Act { .. }));
        (c.booted().unwrap().1, c.session().nes().ram().to_vec())
    };
    let ((delay, ram), (again_delay, again), (other_delay, other)) = (boot(1, 1), boot(1, 7), boot(2, 2));
    assert_eq!((delay, other_delay), (power_on::FRAME_RULE, 2 * power_on::FRAME_RULE));
    assert!((delay, &ram) == (again_delay, &again), "seed 1 twice, whatever the generator");
    assert_ne!(ram[0x18..=0x24], other[0x18..=0x24], "another delay is another RNG phase");
    assert_eq!(boot(0, 0).0, 0, "seed 0, the golden race's first run, waits no frame");
    c.into_parts().0.into_nes()
}

/// A chain's reward recording pays what training pays: from the same state, on the same route step, a
/// specialist env and a chain with rewards on score the same actions with the same terms, to the episode's end.
fn chain_rewards_are_the_training_rewards(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let location = MapLocation::new(0, 0x3c, false);
    let step = data.map.routes["d2first"].iter().position(|s| s.location() == location).unwrap();
    let mut compared = 0;
    let mut nes = Some(nes);
    for seed in 0..4u64 {
        // A controllable snapshot of 0x3c (where Link comes out of Dungeon 2).
        let mut session = Session::new(nes.take().unwrap(), data.map.clone());
        let start = common::load_named_state("0_3cc_0").unwrap();
        session.load(&start, &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(seed)).unwrap();
        let snapshot = session.snapshot();
        assert_eq!(session.state().full_location(), location);
        let name = data.specialist_for(location).unwrap().to_owned();

        let opts = EnvOptions {
            explicit_starts: true,
            ..Default::default()
        };
        let config = data.specialist(&name).unwrap();
        let mut env = SpecialistEnv::new(config, data.clone(), session.into_nes(), TfzStore::new(), opts).unwrap();
        env.set_route("d2first", Some(step));
        env.restore(&snapshot, "0_3cc_0").unwrap();

        let state: Arc<[u8]> = Arc::from(common::encode_state(&snapshot).unwrap());
        let route = d2first(data).with_checkpoint(&data.map, state, step, Grants::default()).unwrap();
        let mut c = chain(open_core().unwrap(), data, route);
        c.set_rewards(true);
        let status = c.reset(Some(seed), &mut ChaCha8Rng::seed_from_u64(seed)).unwrap();
        assert!(matches!(status, ChainStatus::Act { ref specialist, .. } if **specialist == *name));
        assert!(c.take_scored().is_none(), "nothing is scored before the first step");

        let mut rng = ChaCha8Rng::seed_from_u64(40 + seed);
        for _ in 0..40 {
            assert!(env.session().mask() == c.session().mask(), "the same legal actions");
            let action = random_action(env.session().mask(), &mut rng, None);
            let trained = env.step(action).unwrap();
            let status = c.step(action).unwrap();
            let scored = c.take_scored().expect("every step is scored");
            assert_eq!(scored.rewards.terms().collect::<Vec<_>>(), trained.info.rewards, "{action}");
            assert_eq!((scored.terminated, scored.truncated), (trained.terminated, trained.truncated));
            let ended = trained.info.terminal.as_ref().map(|t| (t.ending.clone(), t.outcome));
            assert_eq!(scored.ending.clone().zip(scored.outcome), ended);
            compared += 1;
            if ended.is_some() || matches!(status, ChainStatus::Done(_)) {
                break;
            }
        }
        nes = Some(env.into_parts().0.into_nes());
    }
    assert!(compared >= 40, "{compared} steps compared");
    nes.unwrap()
}

/// `test_explore_finds_replays_and_writes_a_curriculum_trajectory`: 0x38 from the north, the W exit past Octoroks
/// and the Zora; the written trajectory feeds a curriculum env.
#[test]
fn explore_finds_replays_and_writes_a_curriculum_trajectory() {
    let Some(nes) = open_core() else { return };
    let data = data();
    let tmp = tempfile::tempdir().unwrap();
    let config = data.specialists["ow-zora"].clone();
    let mut explorer = Explorer::new(&config, data.clone(), nes, TfzStore::new(), 0).unwrap();
    assert_eq!(explorer.env.session().look_ahead, zelda::LookAhead::Bombs, "the explorer pays no weapon look-ahead but bombs' (F176)");
    let result = explorer.explore("0_38n_0", 400, 25, 20, None).unwrap();
    assert!(result.success, "{result:?}");
    assert_eq!(result.ending.as_deref(), Some("exit-correct"));
    assert!(!result.actions.is_empty() && result.actions.len() as u64 <= result.env_steps);

    let dir = tmp.path().join("0_38n_0");
    assert!(
        explorer.write(&result, &dir).unwrap(),
        "replaying the actions reproduces the success"
    );
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("trajectory.json")).unwrap())
            .unwrap();
    assert_eq!(meta["success"], true);
    assert_eq!(meta["steps"], result.actions.len());
    let paths = &load_trajectories(tmp.path()).unwrap()["0_38n_0"];
    assert_eq!(paths.len(), result.actions.len());
    assert!(paths[0].ends_with("0000.state"));

    let (info, pre_entry) = explorer.replay(&result, true).unwrap();
    let info = info.unwrap();
    assert_eq!(info.ending(), Some("exit-correct"));
    assert!(pre_entry.is_some(), "the exit's room entry was captured");

    // Curriculum starts load trajectory states, and their episodes report the track.
    let nes = explorer.env.into_parts().0.into_nes();
    let spec = CurriculumSpec::new(
        tmp.path().to_path_buf(),
        tmp.path().join("run/curriculum.json"),
        1.0,
        0.6,
    );
    let curriculum = Curriculum::new(spec).unwrap().shared();
    let opts = EnvOptions {
        curriculum: Some(curriculum),
        ..Default::default()
    };
    let mut env = SpecialistEnv::new(config, data, nes, TfzStore::new(), opts).unwrap();
    let (_, info) = env.reset(Some(0), None).unwrap();
    let start = info.start_state.unwrap();
    let tail = &paths[paths.len() - (paths.len() / 10 + 1)..];
    assert!(
        tail.iter().any(|p| p.to_string_lossy() == start),
        "{start} not in {tail:?}"
    );
    let (west, wait) = (parse("MOVE W 16"), parse("WAIT 8"));
    let mut terminal = None;
    for _ in 0..200 {
        let action = if env.session().mask().is_allowed(&west) {
            west
        } else {
            wait
        };
        let step = env.step(action).unwrap();
        if step.terminated || step.truncated {
            terminal = step.info.terminal;
            break;
        }
    }
    let terminal = terminal.expect("episode ended");
    assert_eq!(terminal.curriculum.unwrap().track, "0_38n_0");
}

/// The moves a best-first search over Link's positions finds from the chain's current state into the neighbouring
/// room `target` (the session is put back where it was): positions nearer `target`'s side of the room first, so
/// the search doesn't flood the whole room before walking out.
fn walk_to<St: StateStore<MachineState>>(c: &mut ChainEnv<ZCore, St>, target: MapLocation) -> Vec<Action> {
    use std::cmp::Reverse;
    let here = c.session().state().full_location();
    let side = here.direction_to(target);
    let distance = |p: zelda::Position| match side {
        zelda::Direction::N => p.y,
        zelda::Direction::S => 255 - p.y,
        zelda::Direction::W => p.x,
        zelda::Direction::E => 255 - p.x,
        other => panic!("{target:?} is not beside {here:?} ({other:?})"),
    };
    let start = c.session().snapshot();
    let position = c.session().state().link.position;
    let mut nodes = vec![(start.clone(), Vec::new())];
    let mut queue = std::collections::BinaryHeap::from([Reverse((distance(position), 0usize))]);
    let mut seen = std::collections::HashSet::from([position]);
    while let Some(Reverse((_, node))) = queue.pop() {
        let (snap, actions) = nodes[node].clone();
        c.session_mut().restore(&snap);
        for d in c.session().mask().directions(zelda::ActionKind::Move) {
            c.session_mut().restore(&snap);
            let a = common::or_shove(c.session().state(), Action::new(zelda::ActionKind::Move, d, 4).unwrap());
            let hc = c.session().state().hearts_and_containers();
            c.session_mut().apply_ram(&[(zelda::Var::HeartsAndContainers, (hc & 0xF0) | (hc >> 4))]);
            let change = c.session_mut().act(a).unwrap();
            let mut next = actions.clone();
            next.push(a);
            if change.state.full_location() == target {
                c.session_mut().restore(&start);
                return next;
            }
            let p = change.state.link.position;
            if !change.changed_location() && seen.insert(p) {
                queue.push(Reverse((distance(p), nodes.len())));
                nodes.push((c.session().snapshot(), next));
            }
        }
    }
    panic!("no walk to {target:?} ({} positions reached)", seen.len());
}

/// F148: the harvested pre-entry state of the next room holds the bombs the run really carried (0) after a
/// `requires_bombs` room entered with none: Dungeon 3's central Darknut room 3:0x5b on its first visit (S → W; its E
/// bomb wall still closed). 2.0.2.0: no room writes a bomb in up front any more (a wall's comes on demand), so the
/// bag stays 0 on entering either room, 0x2c out of its heart cave (its wall open) as 3:0x5b.
fn harvested_states_hold_no_granted_bomb(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let dir = tempfile::tempdir().unwrap();
    let mut opened = common::read_state_file(&common::state_path("0_2cc_0")).unwrap();
    opened.machine.poke(0x658, 0);
    let opened_path = dir.path().join("0_2cc_0.state");
    TfzStore::new().save(&opened_path, &opened).unwrap();
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some(opened_path.to_str().unwrap())).unwrap();
    let mut c = chain(nes, data, route);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let ChainStatus::Act { .. } = c.reset(Some(0), &mut rng).unwrap() else { panic!("run ended at reset") };
    assert_eq!(c.session().state().bombs(), 0, "0x2c's wall is open: no granted bomb");
    let nes = c.into_parts().0.into_nes();

    let mut source = common::read_state_file(&common::state_path("3_5bs_0")).unwrap();
    source.machine.poke(0x658, 0);
    let start = dir.path().join("3_5bs_0.state");
    TfzStore::new().save(&start, &source).unwrap();
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some(start.to_str().unwrap())).unwrap();
    let mut c = chain(nes, data, route);
    let harvest = dir.path().join("harvested");
    c.set_harvest(Some(harvest.clone()), false);
    let ChainStatus::Act { .. } = c.reset(Some(0), &mut rng).unwrap() else { panic!("run ended at reset") };
    assert_eq!(c.session().state().bombs(), 0, "nothing written up front (2.0.2.0)");
    let west = MapLocation::new(3, 0x5a, false);
    for a in walk_to(&mut c, west) {
        if let ChainStatus::Done(r) = c.step(a).unwrap() {
            panic!("run ended on the walk: {r:?}");
        }
    }
    assert_eq!(c.session().state().full_location(), west);
    let files: Vec<_> = glob_files(&harvest);
    assert_eq!(files.len(), 1, "{files:?}");
    let saved = common::read_state_file(&files[0]).unwrap();
    assert_eq!(saved.machine.peek(0x658), 0, "{}", files[0].display());
    c.into_parts().0.into_nes()
}

/// Round 38: a handoff harvest never sees a room entered from a room of the same family (the bench and the
/// recorded entries missed Dungeon 8's Darknut rooms and the Olive Garden's fight for it); `every_room` does.
/// `d3first` step 82: 0:0x29 (ow-leever) out E into 0:0x2a (ow-leever).
fn an_every_room_harvest_sees_a_same_family_entry(mut nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let east = MapLocation::new(0, 0x2a, false);
    for every_room in [false, true] {
        let route = Route::load(&data.map, &data.states_dir, "d3first", None, Some("0_29w_0")).unwrap();
        let mut c = chain(nes, data, route);
        let dir = tempfile::tempdir().unwrap();
        c.set_harvest(Some(dir.path().to_path_buf()), every_room);
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let ChainStatus::Act { .. } = c.reset(Some(0), &mut rng).unwrap() else { panic!("run ended at reset") };
        for a in walk_to(&mut c, east) {
            if let ChainStatus::Done(r) = c.step(a).unwrap() {
                panic!("run ended on the walk: {r:?}");
            }
        }
        assert_eq!(c.session().state().full_location(), east);
        let r = c.result().unwrap();
        let rooms: Vec<_> = r.rooms.iter().map(|x| (x.room.as_str(), x.specialist.as_str())).collect();
        assert_eq!(rooms, [("0x29", "ow-leever"), ("0x2a", "ow-leever")]);
        let files = glob_files(dir.path());
        if every_room {
            assert_eq!(files, [dir.path().join("ow-leever/d3first_0_2aw_h0_1.state")]);
        } else {
            assert!(files.is_empty(), "{files:?}");
        }
        nes = c.into_parts().0.into_nes();
    }
    nes
}

fn glob_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(glob_files(&p));
        } else {
            out.push(p);
        }
    }
    out
}

/// Round 26: the chain runner keeps a cheated bomb to the wall as the specialist env does (`ItemsConfig::
/// bomb_targets` with the run's cheat ledger).  7:0x69 (goriya, `free`; S → N through its N bomb wall) entered with
/// no bombs: nothing is written up front (2.0.2.0), BOMB is offered on demand only under the N wall, and laid there it
/// is the run's one cheated bomb; entered with 4 bombs of his own Link may bomb in the room's middle.
fn a_granted_bomb_only_opens_the_wall_in_a_chain(mut nes: ZCore, data: &Arc<GameData>) -> ZCore {
    use zelda::{ActionKind, Direction, Var};
    let dir = tempfile::tempdir().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    for (own, middle) in [(0u8, false), (4, true)] {
        let mut source = common::read_state_file(&common::state_path("7_69s_0")).unwrap();
        source.machine.poke(0x658, own);
        let start = dir.path().join("7_69s_0.state");
        TfzStore::new().save(&start, &source).unwrap();
        let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some(start.to_str().unwrap())).unwrap();
        let mut c = chain(nes, data, route);
        let ChainStatus::Act { .. } = c.reset(Some(0), &mut rng).unwrap() else { panic!("run ended at reset") };
        assert_eq!(c.session().state().bombs(), i32::from(own), "nothing written up front");
        let offered = |c: &mut ChainEnv<ZCore, TfzStore>, x: u8, y: u8| {
            c.session_mut().apply_ram(&[(Var::LinkX, x), (Var::LinkY, y)]);
            let ChainStatus::Act { .. } = c.step(parse("WAIT 8")).unwrap() else { panic!("run ended") };
            c.session().mask().directions(ActionKind::Bomb)
        };
        assert_eq!(!offered(&mut c, 0x78, 0x9D).is_empty(), middle, "{own} bombs, the room's middle");
        assert!(offered(&mut c, 0x78, 0x6D).contains(&Direction::N), "{own} bombs, under the N wall");
        let ChainStatus::Act { .. } = c.step(parse("BOMB N")).unwrap() else { panic!("run ended") };
        assert_eq!(c.cheated().bombs, u32::from(own == 0), "{own} bombs: the wall bomb");
        nes = c.into_parts().0.into_nes();
    }
    nes
}

/// F040: a one_room specialist entering a room of its own family in a chain sees a reset observation, as at the
/// start of its training episodes: the history block is empty but the entry side.
fn one_room_entries_reset_the_observation(nes: ZCore, data: &Arc<GameData>) -> ZCore {
    let route = Route::load(&data.map, &data.states_dir, "d2first", None, Some("1_73s_0")).unwrap();
    let mut c = chain(nes, data, route);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let ChainStatus::Act { .. } = c.reset(Some(0), &mut rng).unwrap() else { panic!("run ended at reset") };
    let west = MapLocation::new(1, 0x72, false);
    let walk = walk_to(&mut c, west);
    let mut entry = None;
    for a in walk {
        match c.step(a).unwrap() {
            ChainStatus::Done(r) => panic!("run ended on the walk: {r:?}"),
            ChainStatus::Act { specialist, obs, new_room } => {
                if new_room && c.session().state().full_location() == west {
                    assert_eq!(&*specialist, "stalfos-keese-gel");
                    entry = Some(obs);
                }
            }
        }
    }
    let obs = entry.expect("entered 0x72");
    let names = &env::observation::feature_names().history;
    for (name, &v) in names.iter().zip(obs.history.iter()) {
        if !name.starts_with("entered_from_") {
            assert_eq!(v, 0.0, "{name}");
        }
    }
    c.into_parts().0.into_nes()
}

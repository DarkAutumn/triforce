//! A chain run handed on through its kept files (`env::kept`) is the run going on: a recorded whole game, cut at every
//! route step it reached, gives the same observations, records and last machine as the game played in one piece.

mod common;

use common::{decode_state, encode_state, repo, rom, state_path, states_dir};
use env::chain::{Bag, ChainEnv, ChainStatus, LegStart, RoomRecord, Route, RunResult};
use env::{EnvError, GameData, Observation, StateStore};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use zcore::{MachineState, Timing, ZCore};
use zelda::{Action, SessionSnapshot};

/// A console of the timing [`GAME`] was recorded in: its actions are the game's on that one alone.
fn console() -> Option<ZCore> {
    rom().map(|rom| ZCore::power_on_as(rom, Timing::V1))
}

/// The start states of the repo, and state files anywhere, written too.
struct Files;

impl StateStore<MachineState> for Files {
    fn load(&self, name: &str) -> Result<SessionSnapshot<MachineState>, EnvError> {
        decode_state(&std::fs::read(state_path(name)).map_err(|e| EnvError::State(format!("{name}: {e}")))?)
    }

    fn save(&self, path: &Path, snapshot: &SessionSnapshot<MachineState>) -> Result<(), EnvError> {
        std::fs::write(path, encode_state(snapshot)?).map_err(|e| EnvError::State(e.to_string()))
    }

    fn power_on(&self) -> Result<MachineState, EnvError> {
        Ok(console().expect("the ROM").snapshot())
    }

    fn power_on_idle(&self, frames: u32) -> Result<Option<MachineState>, EnvError> {
        Ok(Some(self.load(&format!("power_on/idle_{frames:05}"))?.machine))
    }
}

type Chain = ChainEnv<ZCore, Files>;

/// A chain of `route` whose families play by the route's trained tasks, as the recorded network did.
fn chain(data: &Arc<GameData>, route: Route) -> Option<Chain> {
    let mut chain = ChainEnv::new(data.clone(), console()?, Files, route.clone());
    for family in data.families.keys() {
        if let Ok(config) = data.chain_specialist(family, &route.name, true) {
            chain.configs.insert(family.clone(), config);
        }
    }
    Some(chain)
}

/// What the policy is given at a decision, and the machine's frame count.
#[derive(Debug, PartialEq)]
struct Seen {
    specialist: Arc<str>,
    obs: Box<Observation>,
    frames: u64,
}

/// Plays `actions` from `at` on until the run ends; what each decision saw goes to `seen`.
fn play(chain: &mut Chain, actions: &[Action], at: &mut usize, mut seen: impl FnMut(usize, Seen)) -> RunResult {
    let mut status = chain.reset(Some(SEED), &mut ChaCha8Rng::seed_from_u64(SEED)).unwrap();
    loop {
        match status {
            ChainStatus::Done(result) => return result,
            ChainStatus::Act { specialist, obs, .. } => {
                let frames = chain.result().unwrap().frames;
                assert_eq!(chain.result().unwrap().steps as usize, *at, "the run's count goes on");
                seen(*at, Seen { specialist, obs, frames });
                status = chain.step(actions[*at]).unwrap();
                *at += 1;
            }
        }
    }
}

/// 2.0.6.1's record, 29:54.6 with nothing cheated.
const GAME: &str = "replays/2.0.6.1_d3first_single-run_single-network_149968f.tfreplay";
const SEED: u64 = 43129;

#[test]
fn a_game_cut_at_every_step_is_the_unbroken_game() {
    if console().is_none() {
        return;
    }
    let replay = replay::Replay::parse(std::fs::read(repo().join(GAME)).unwrap()).unwrap();
    let actions: Vec<Action> = replay
        .decisions()
        .unwrap()
        .map(|d| {
            let [k, d, u] = d.unwrap().action.map(usize::from);
            Action::from_indices(k, d, u).unwrap()
        })
        .collect();
    let data = common::game_data();
    let power_on =
        || Route::load(&data.map, &states_dir(), "d3first", None, None).unwrap().with_power_on("LINK", None).unwrap();

    let mut whole = Vec::with_capacity(actions.len());
    let on_the_way = tempfile::tempdir().unwrap();
    let mut unbroken = chain(&data, power_on()).unwrap();
    unbroken.set_keep(Some(on_the_way.path().to_owned()));
    let mut at = 0;
    let game = play(&mut unbroken, &actions, &mut at, |_, seen| whole.push(seen));
    assert_eq!((game.result.as_str(), at), ("success", actions.len()), "{}", game.reason);
    // The last leg ends with the game, so its machine is this one.
    let end = encode_state(&unbroken.session().snapshot()).unwrap();

    // Every step the game reached by the route's own exits, each later than the one before.
    let mut cuts: Vec<usize> = Vec::new();
    for pair in game.rooms.windows(2) {
        if let (RoomRecord { outcome, .. }, Some(step)) = (&pair[0], pair[1].step)
            && outcome == "exit-correct"
            && step > cuts.last().copied().unwrap_or(0)
        {
            cuts.push(step);
        }
    }
    assert!(cuts.len() > 200, "{} cuts", cuts.len());

    let dir = tempfile::tempdir().unwrap();
    let (mut at, mut from, mut rooms) = (0, None, Vec::new());
    for stop in cuts.iter().copied().map(Some).chain([None]) {
        let mut route = match from {
            None => power_on(),
            Some(step) => {
                let kept = dir.path().join(format!("{step}/{SEED}.state"));
                let starts = HashMap::from([(SEED, LegStart::Kept(kept.display().to_string()))]);
                let route = Route::load(&data.map, &states_dir(), "d3first", None, None).unwrap();
                route.with_relay(&data.map, starts, step, false).unwrap()
            }
        };
        if let Some(stop) = stop {
            route = route.with_stop_step(&data.map, stop).unwrap();
        }
        let mut leg = chain(&data, route).unwrap();
        leg.set_keep(Some(dir.path().to_owned()));
        let mut result =
            play(&mut leg, &actions, &mut at, |i, seen| assert_eq!(seen, whole[i], "decision {i}, from step {from:?}"));
        assert_eq!(result.result, "success", "from step {from:?}: {}", result.reason);
        if stop.is_none() {
            assert!(encode_state(&leg.session().snapshot()).unwrap() == end, "another machine at the end");
            let totals = |r: &RunResult| (r.steps, r.frames, r.retreats, r.wrong_exits);
            assert_eq!(totals(&result), totals(&game));
            assert_eq!(leg.cheated(), unbroken.cheated());
        } else {
            // The stop room's milestone: the next leg enters it.
            assert_eq!(result.rooms.pop().unwrap().outcome, "milestone");
        }
        rooms.append(&mut result.rooms);
        if let Some(stop) = stop {
            // What the leg leaves is what the unbroken game left there.
            for file in ["state", "json"] {
                let left = |dir: &tempfile::TempDir| {
                    std::fs::read(dir.path().join(format!("{stop}/{SEED}.{file}"))).unwrap()
                };
                assert!(left(&dir) == left(&on_the_way), "another {file} at step {stop}");
            }
        }
        from = stop;
    }
    assert_eq!(at, actions.len());
    assert_eq!(rooms.len(), game.rooms.len());
    for (ours, unbroken) in rooms.iter().zip(&game.rooms) {
        assert_eq!(ours, unbroken);
    }
}

/// With the register redrawn, runs that take up one kept run differ by their seeds alone; a kept run is refused at
/// another step than its own; the walk's state takes the bag it is given.
#[test]
fn a_legs_starts_are_their_seeds() {
    if console().is_none() {
        return;
    }
    let data = common::game_data();
    let route = |from: Option<&str>| Route::load(&data.map, &states_dir(), "d3first", None, from).unwrap();
    let dir = tempfile::tempdir().unwrap();
    // 0x74 (step 24), the first room after Dungeon 3, straight to the next step's room.
    let steps = &data.map.routes["d3first"];
    let first = (0..steps.len()).find(|&i| steps[i].exit == "triforce").unwrap() + 1;
    let start_state = {
        let (step, visit) = (&steps[first], data.map.visits["d3first"][first]);
        states_dir()
            .read_dir()
            .unwrap()
            .filter_map(|e| e.unwrap().path().file_stem()?.to_str().map(str::to_owned))
            .find(|name| {
                name.starts_with("d3first_")
                    && env::start_states::StateName::parse(name)
                        .is_some_and(|n| n.location == step.location() && n.entry == step.entry && n.visit == visit)
            })
            .unwrap()
    };
    let bag = Bag { half_hearts: 5, bombs: 3, keys: 1, rupees: 41 };
    let walked = LegStart::Walked { start_state, bag };
    let relay = |starts: Vec<(u64, LegStart)>, step, redraw| {
        route(None).with_relay(&data.map, starts.into_iter().collect(), step, redraw).unwrap()
    };
    let reset = |route: Route, seed: u64| {
        let mut chain = chain(&data, route).unwrap();
        let status = chain.reset(Some(seed), &mut ChaCha8Rng::seed_from_u64(seed)).unwrap();
        (chain, status)
    };
    let (chain, status) = reset(relay(vec![(7, walked)], first, true), 7);
    assert!(matches!(status, ChainStatus::Act { .. }), "{status:?}");
    let room = &chain.result().unwrap().rooms[0];
    assert_eq!((room.step, room.health_in, room.bombs_in, room.keys_in), (Some(first), 2.5, 3, 1));
    assert_eq!(chain.session().state().rupees(), 41);

    // A run kept by hand at that step: the machine as it stands and what a chain says beside it.
    let path = dir.path().join("7.state");
    Files.save(&path, &chain.session().snapshot()).unwrap();
    let completion = chain.completion().unwrap();
    env::kept::Kept {
        version: env::kept::VERSION,
        route: "d3first".into(),
        step: first,
        session_frames: 0,
        session_steps: 0,
        steps: 1000,
        frames: 9000,
        retreats: 1,
        clock_retreats: 0,
        wrong_exits: 2,
        rooms: Vec::new(),
        completion: completion.memory(),
        cheats: {
            let mut ledger = zelda::cheats::CheatLedger::default();
            let state = chain.session().state();
            let count = zelda::cheats::ItemCounts::from_fn(|item| item.count(state));
            ledger.reset(state.full_location(), Default::default(), count);
            ledger.memory()
        },
        clips_allowed: true,
        clips_flipped: false,
        acting: "zol".into(),
        last: env::kept::LastAction { action: [0, 0, 0], frames: 16, interrupt: None },
    }
    .write(&path)
    .unwrap();
    let kept = || LegStart::Kept(path.display().to_string());
    let register = |chain: &Chain| -> Vec<u8> { (0x18..0x25).map(|a| zelda::Nes::peek(chain.session().nes(), a)).collect() };
    let starts = || vec![(7, kept()), (8, kept()), (9, kept())];
    let own = register(&chain);
    let (same, status) = reset(relay(starts(), first, false), 8);
    assert!(matches!(status, ChainStatus::Act { .. }), "{status:?}");
    assert_eq!(register(&same), own, "luck left alone");
    let totals = same.result().unwrap();
    assert_eq!((totals.steps, totals.frames, totals.retreats, totals.wrong_exits), (1000, 9000, 1, 2));
    let drawn: Vec<_> = [8, 9, 8].map(|seed| register(&reset(relay(starts(), first, true), seed).0)).into();
    assert!(drawn[0] != own && drawn[0] != drawn[1] && drawn[0] == drawn[2], "{drawn:?}");

    let refused = |route, seed| match reset(route, seed).1 {
        ChainStatus::Done(result) => (result.result, result.reason),
        ChainStatus::Act { .. } => panic!("it was taken up"),
    };
    let (result, reason) = refused(relay(starts(), first + 1, false), 7);
    assert!(result == "error" && reason.contains("was kept at step"), "{reason}");
    let (result, reason) = refused(relay(starts(), first, false), 1);
    assert!(result == "error" && reason.contains("no start for seed"), "{reason}");
}

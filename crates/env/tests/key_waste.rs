//! `penalty-key-wasted` (2.0.4.0, KeyWaste; `reward.key_waste`, `env::critic::GameplayCritic::critique_wasted_key`)
//! on real play.
//!
//! The clip is 2.0.4.0's PPO arm G (`gen4-one/g-s1`) in 7x1b on fresh seed 1089 (PPORun1's find: 39 of its 724 visits
//! leave 7x1b two keys down, so Link reaches 6x79 with none and the key is cheated there), cut from the whole game with
//! `tf replay clip --room 7:1b`: Link comes in from W with 2 keys, spends one on the N door (not the route's) and the
//! other on the E door (the route's), and leaves E with none. The env is started from the clip's machine on the last
//! frame before each spend and pushed on into the door, so the key goes on an env step as it would in training.
//! Dungeon 1's entrance (the door trick) plays from its two start states. Skipped without the ROM.

mod common;

use common::{MachineState, TfzStore, ZCore, open_core};
use env::config::{GameData, RamRandomization, SpecialistConfig};
use env::critic::{Critique, GameplayCritic};
use env::rewards::{PENALTY_KEY_WASTED, StepRewards};
use env::specialist_env::{EnvOptions, SpecialistEnv, StepResult};
use replay::{Player, Replay};
use std::collections::BTreeSet;
use std::sync::{Arc, LazyLock};
use zelda::cheats::door_still_locked;
use zelda::objectives::Objective;
use zelda::watch::Watch;
use zelda::{Action, Change, Direction, MapLocation, SessionSnapshot, Var};

type Env = SpecialistEnv<ZCore, TfzStore>;

const CLIP: &str = "corpus/replays/goriya-7x1b-two-keys-1089.tfreplay";
/// The price proposed for the union arm's goriya overlay (`reward: {key_waste: 1.5}`; docs/architecture.md).
const KEY_WASTE: f64 = 1.5;
/// asm:InvKeys.
const KEYS: usize = 0x66E;
/// asm:TriggeredDoorDir: the direction bit of the door a command opens.
const TRIGGERED_DOOR_DIR: usize = 0x55;
const ROOM_7X1B: MapLocation = MapLocation::new(7, 0x1b, false);
const START_7X1B: &str = "d3first_7_1bw_0";

static DATA: LazyLock<Arc<GameData>> = LazyLock::new(common::game_data);

fn player() -> Option<Player> {
    let rom = common::rom()?;
    let data = std::fs::read(common::repo().join(CLIP)).expect(CLIP);
    let no_files = |name: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, name.to_owned()));
    Some(Player::open(rom, Replay::parse(data).expect("replay"), &no_files).expect("player"))
}

/// The two keys the clip's Link spends, N then E: the last frame he holds each on (`$55` names the door as it goes).
fn spends() -> Option<(u32, u32)> {
    let mut p = player()?;
    let (mut out, mut keys) = (Vec::new(), p.nes().ram()[KEYS]);
    while p.step(false).expect("step") {
        let ram = p.nes().ram();
        if ram[KEYS] < keys {
            out.push((p.frame() - 1, Direction::from_ram_value(ram[TRIGGERED_DOOR_DIR])));
        }
        keys = ram[KEYS];
    }
    assert_eq!(out.iter().map(|&(_, d)| d).collect::<Vec<_>>(), [Direction::N, Direction::E], "the clip: N, then E");
    Some((out[0].0, out[1].0))
}

/// The clip's machine on `frame` with `poke` written, as a session snapshot whose watch saw every frame of the visit.
fn snapshot_at(frame: u32, poke: &[(Var, u8)]) -> SessionSnapshot<MachineState> {
    let mut p = player().expect("the ROM");
    let mut watch = Watch::default();
    let feed = |p: &Player, watch: &mut Watch| watch.frame_with_tiles(p.nes().ram(), Some(p.nes().prg_ram()));
    feed(&p, &mut watch);
    while p.frame() < frame {
        assert!(p.step(false).expect("step"), "the clip ends before frame {frame}");
        feed(&p, &mut watch);
    }
    let mut machine = p.nes().snapshot();
    for &(var, value) in poke {
        machine.poke(var.addr(), value);
    }
    SessionSnapshot { machine, was_in_cave: false, just_exited_cave: false, total_frames: 0, steps: 0, watch }
}

/// `family`'s task with `reward.key_waste` set to `key_waste` (None: the base task's, which names no price); its
/// shipped `d3first` task prices a wasted key at the generation's 5.0.
fn task(family: &str, key_waste: Option<f64>) -> SpecialistConfig {
    let shipped = common::repo().join(format!("specialists/d3first/{family}.yaml"));
    let shipped = SpecialistConfig::from_file(&shipped, Some(&DATA.map)).unwrap();
    assert_eq!(shipped.reward.key_waste, 5.0, "{family}: a shipped task prices a wasted key at the generation's 5");
    let mut config = (*DATA.specialists[family]).clone();
    assert_eq!(config.reward.key_waste, 0.0, "{family}: the base task names no price");
    config.ram_randomization = RamRandomization::default();
    if let Some(price) = key_waste {
        config.reward.key_waste = price;
    }
    config
}

/// An env of [`task`] reset at `start` (the route and its step are the start's).
fn env(family: &str, start: &str, key_waste: Option<f64>) -> Option<Env> {
    let nes = open_core()?;
    let opts = EnvOptions { start_state: Some(start.to_owned()), ..Default::default() };
    let config = Arc::new(task(family, key_waste));
    let mut env = SpecialistEnv::new(config, DATA.clone(), nes, TfzStore::new(), opts).expect("env");
    env.reset(Some(0), None).unwrap();
    Some(env)
}

fn objective(env: &Env) -> &Objective {
    &env.objective().expect("episode started").objective
}

fn keys(env: &Env) -> i32 {
    env.session().state().keys()
}

fn term(r: &StepResult, name: &str) -> Option<f64> {
    r.info.rewards.iter().find(|(k, _)| *k == name).map(|t| t.1)
}

/// Plays `text`, first riding out Link's shove when one runs (the mask then offers only its MOVE).
fn act(env: &mut Env, text: &str) -> Vec<StepResult> {
    let mut out = Vec::new();
    while let Some(shove) = zelda::actions::shove_move(env.session().state()) {
        out.push(env.step(shove).unwrap());
    }
    out.push(env.step(Action::parse(text).unwrap()).unwrap_or_else(|e| panic!("{text}: {e:?}")));
    out
}

/// A push into one of 7x1b's doors from the clip.
struct Push {
    steps: Vec<StepResult>,
    /// The objective of the state the push started from.
    started: Objective,
    /// Link's keys before and after.
    keys: (i32, i32),
}

impl Push {
    /// Each step's charged keys.
    fn charged(&self) -> Vec<f64> {
        self.steps.iter().map(|r| term(r, PENALTY_KEY_WASTED).map_or(0.0, |v| v / -KEY_WASTE)).collect()
    }
}

/// The 7x1b env from the clip's machine on `frame` (with `poke`), pushed `toward` the door until it is no longer shut
/// (at most six MOVEs), then waiting until it has opened (its tiles drawn open, at most four WAITs).
fn push(key_waste: Option<f64>, frame: u32, poke: &[(Var, u8)], toward: Direction) -> Push {
    let mut env = env("goriya", START_7X1B, key_waste).expect("the ROM");
    env.restore(&snapshot_at(frame, poke), START_7X1B).unwrap();
    assert_eq!(env.session().state().full_location(), ROOM_7X1B);
    assert!(door_still_locked(env.session().state(), toward), "the {toward:?} door is shut on frame {frame}");
    let (started, before) = (objective(&env).clone(), keys(&env));
    let mut steps = Vec::new();
    let text = format!("MOVE {} 8", toward.name());
    while door_still_locked(env.session().state(), toward) {
        assert!(steps.len() < 6, "the {toward:?} door stayed shut after six MOVEs from frame {frame}");
        steps.extend(act(&mut env, &text));
    }
    for _ in 0..4 {
        if !env.session().state().is_door_locked(toward) {
            break;
        }
        steps.extend(act(&mut env, "WAIT 8"));
    }
    assert!(!env.session().state().is_door_locked(toward), "the {toward:?} door never opened");
    assert_eq!(env.session().state().full_location(), ROOM_7X1B, "the push stayed in the room");
    Push { steps, started, keys: (before, keys(&env)) }
}

/// The steps of `p` that name `name`.
fn steps_naming(p: &Push, name: &str) -> Vec<usize> {
    (0..p.steps.len()).filter(|&i| term(&p.steps[i], name).is_some()).collect()
}

/// 7x1b's N door, not the route's (the step leaves E): the key it takes is charged once, on the step it goes; the
/// door pays `reward-opened-locked-door` on the later step it finishes opening (8 frames on), so the pair nets
/// 0.5 − 1.5 = −1.0.
#[test]
fn a_key_spent_on_7x1b_north_door_is_charged() {
    let Some((north, _)) = spends() else { return };
    let p = push(Some(KEY_WASTE), north, &[], Direction::N);
    assert_eq!(p.started.route_exit, Some(Direction::E), "the route step leaves 7x1b E: {:?}", p.started.kind);
    assert!(!p.started.next_rooms.contains(&MapLocation::new(7, 0x0b, false)));
    assert_eq!(p.keys, (2, 1));
    let charged = p.charged();
    assert_eq!(charged.iter().filter(|&&n| n != 0.0).collect::<Vec<_>>(), [&1.0], "{charged:?}");
    let (spent, opened) = (steps_naming(&p, PENALTY_KEY_WASTED), steps_naming(&p, "reward-opened-locked-door"));
    assert!(opened.len() == 1 && opened[0] > spent[0], "spent on {spent:?}, opened on {opened:?}");
    assert_eq!(term(&p.steps[opened[0]], "reward-opened-locked-door"), Some(0.5));
}

/// A granted key (the cheat ledger's, Link down to his last key with the route's E door still shut) spent on the N
/// door is charged like his own, once: the ledger grants the next one outside the step, which no step reads as a spend.
#[test]
fn a_key_the_ledger_grants_again_is_charged_once() {
    let Some((north, _)) = spends() else { return };
    let p = push(Some(KEY_WASTE), north, &[(Var::Keys, 1)], Direction::N);
    assert_eq!(p.keys, (1, 1), "the ledger granted a key for the E door");
    assert_eq!(p.charged().iter().filter(|&&n| n != 0.0).collect::<Vec<_>>(), [&1.0], "{:?}", p.charged());
}

/// 7x1b's E door, the route's way out: its key is not charged.
#[test]
fn the_routes_east_key_door_is_not_charged() {
    let Some((_, east)) = spends() else { return };
    let p = push(Some(KEY_WASTE), east, &[], Direction::E);
    assert_eq!(p.started.route_exit, Some(Direction::E));
    assert_eq!(p.keys, (1, 0), "the route's key went");
    assert!(p.charged().iter().all(|&n| n == 0.0), "{:?}", p.charged());
}

/// With the term off (price 0) the reward is the one without it: the same pushes with it off and on pay the same
/// terms on every step, but the key's, and the step's value differs by exactly the price (outside the clamp).
#[test]
fn without_the_term_the_reward_is_unchanged() {
    let Some((north, east)) = spends() else { return };
    for (frame, toward) in [(north, Direction::N), (east, Direction::E)] {
        let (off, on) = (push(Some(0.0), frame, &[], toward), push(Some(KEY_WASTE), frame, &[], toward));
        assert_eq!((off.steps.len(), off.keys), (on.steps.len(), on.keys), "{toward:?}");
        for (a, b) in off.steps.iter().zip(&on.steps) {
            assert!(term(a, PENALTY_KEY_WASTED).is_none(), "{toward:?}: off names the term");
            let rest: Vec<_> = b.info.rewards.iter().filter(|(k, _)| *k != PENALTY_KEY_WASTED).copied().collect();
            assert_eq!(a.info.rewards, rest, "{toward:?}");
            assert_eq!(a.reward + term(b, PENALTY_KEY_WASTED).unwrap_or(0.0), b.reward, "{toward:?}");
            assert_eq!((a.terminated, a.truncated), (b.terminated, b.truncated));
        }
    }
}

/// The magic key (asm:Door_TouchKey's (3), before the count): the N door opens and no key goes, so nothing is
/// charged.
#[test]
fn a_magic_key_door_is_not_charged() {
    let Some((north, _)) = spends() else { return };
    let p = push(Some(KEY_WASTE), north, &[(Var::MagicKey, 1)], Direction::N);
    assert_eq!(p.keys, (2, 2), "the magic key spends none");
    assert!(p.charged().iter().all(|&n| n == 0.0), "{:?}", p.charged());
}

/// Dungeon 1's entrance, the door trick (round 31; `docs/routes/phase9-walks.md` §1.1): on the first pass (out S) the
/// N key door is shut; out to 0:0x37 and back in, it is drawn open and saved, so the second pass (N) walks through it
/// with its keys: no key goes and nothing is charged.
#[test]
fn the_door_trick_is_not_charged() {
    let Some(first) = env("stalfos-keese-gel", "d3first_1_73s_0", Some(KEY_WASTE)) else { return };
    assert!(first.session().state().is_door_locked(Direction::N), "the first pass: the N door is shut");
    drop(first);
    let mut env = env("stalfos-keese-gel", "d3first_1_73s_v2_0", Some(KEY_WASTE)).unwrap();
    let here = env.session().state().full_location();
    assert_eq!(here, MapLocation::new(1, 0x73, false));
    let before = keys(&env);
    assert!(before > 0, "Link carries keys into Dungeon 1");
    assert_eq!(objective(&env).route_exit, Some(Direction::N));
    assert!(!env.session().state().is_door_locked(Direction::N), "the trick opened the N door");
    let mut steps = Vec::new();
    while env.session().state().full_location() == here {
        assert!(steps.len() < 40, "Link never left 0x73 N");
        steps.extend(act(&mut env, "MOVE N 16"));
    }
    assert_eq!(env.session().state().full_location(), MapLocation::new(1, 0x63, false));
    assert_eq!(keys(&env), before, "no key goes through the trick's door");
    assert!(steps.iter().all(|r| term(r, PENALTY_KEY_WASTED).is_none()));
}

/// The critic's verdict on one session step of `env`, judged by `objective`.
fn critique(env: &Env, critic: &mut GameplayCritic, change: &Change, objective: &Objective) -> StepRewards {
    let mut rewards = StepRewards::default();
    let c = Critique {
        change,
        map: env.session().game_map(),
        prev_objective: objective,
        objective,
        prev_wavefront: None,
        wavefront: None,
        quiet_steps: 0,
    };
    critic.critique(&c, &mut rewards);
    rewards
}

/// 1:0x73's first pass with a key, pushed N on the session past the step's `keep_out` (the env vetoes that doorway:
/// MOVE ends at its mouth and the mask never offers it), each step judged by the critic with `objective`: the
/// key-wasted term of every step.
fn first_pass_north(objective: impl Fn(&Objective) -> Objective) -> Option<Vec<Option<f64>>> {
    let mut env = env("stalfos-keese-gel", "d3first_1_73s_0", Some(KEY_WASTE))?;
    let judged = objective(self::objective(&env));
    assert!(keys(&env) > 0, "Link carries keys into Dungeon 1");
    env.session_mut().set_vetoed_doorways(0);
    let mut critic = GameplayCritic::for_config(&task("stalfos-keese-gel", Some(KEY_WASTE))).unwrap();
    let (before, north) = (keys(&env), Action::parse("MOVE N 16").unwrap());
    let mut charged = Vec::new();
    while door_still_locked(env.session().state(), Direction::N) {
        assert!(charged.len() < 40, "the N door stayed shut");
        let change = env.session_mut().act(north).unwrap();
        charged.push(critique(&env, &mut critic, &change, &judged).get(PENALTY_KEY_WASTED).map(|o| o.value));
    }
    assert_eq!(keys(&env), before - 1, "the N door took a key");
    Some(charged)
}

/// The route passes 1:0x73 twice, and the pass Link plays decides: on the first (out S: the step's way out is S,
/// to 0:0x37) a key spent on the N door is charged, being the door the trick opens for free on the second. The same
/// key is the route's when the step leaves N (the second pass's `route_exit`, with no `next_rooms`, as in a FIGHT) or
/// the objective's `next_rooms` holds 0x63 (an off-route re-plan's exit, with no step), and charged when neither
/// names a way out (a missed route's objective).
#[test]
fn the_routes_way_out_is_the_pass_played() {
    let first = |o: &Objective| {
        assert_eq!((o.route_exit, o.next_rooms.clone()), (Some(Direction::S), BTreeSet::from([MapLocation::new(0, 0x37, false)])));
        o.clone()
    };
    let Some(charged) = first_pass_north(first) else { return };
    assert_eq!(charged.iter().flatten().copied().collect::<Vec<_>>(), [-KEY_WASTE], "{charged:?}");
    let way = |route_exit: Option<Direction>, next: &[MapLocation]| {
        let next_rooms: BTreeSet<MapLocation> = next.iter().copied().collect();
        move |o: &Objective| Objective { route_exit, next_rooms: next_rooms.clone(), ..o.clone() }
    };
    let above = MapLocation::new(1, 0x63, false);
    for (why, judged, wasted) in [
        ("the second pass's step", way(Some(Direction::N), &[]), false),
        ("a re-plan's exit", way(None, &[above]), false),
        ("no way out", way(None, &[]), true),
    ] {
        let charged: Vec<f64> = first_pass_north(judged).unwrap().into_iter().flatten().collect();
        assert_eq!(charged, if wasted { vec![-KEY_WASTE] } else { vec![] }, "{why}");
    }
}

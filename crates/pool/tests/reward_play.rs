//! Reward play (`docs/reward-play.md`): a person's frames scored by the training env's own code.
//!
//! - The core check: a SpecialistEnv steps scripted actions; the same start played by reward play with those actions'
//!   very inputs reads every step as that action, exactly, and pays the same terms.
//! - Near steps: frames that are no action's exactly are scored from the frames under the nearest label, and the
//!   option rebuilt from them is the executor's where the frames are an action's.
//! - Fuzzy inputs land on the nearest action (18 frames W and a turn to attack N; a tap; a long hold).
//! - A bomb spoiled by a swing in its fuse is charged on the swing's step; a split swing is paid as the split.
//! - Frames with no episode (the title, the file select) are unscored; two episodes past a task's step budget don't
//!   end on it; the recording keeps the rewards, the decisions and every frame played.
//!
//! SETUP (RAM writes): the Olive Garden's Darknuts placed and held by the clock, as `env/tests/demo_aids.rs` places
//! them. Skipped without the ROM.

use env::config::GameData;
use env::specialist_env::{EnvOptions, SpecialistEnv};
use env::{EnvError, StateStore};
use pool::zelda::reward_play::{RewardPlay, StepReport, action_text};
use pool::zelda::{PoolNes, PoolStore};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use zcore::{MachineState, Rom, ZCore};
use zelda::by_hand::controllable;
use zelda::{Action, ActionKind, Form, SessionSnapshot};

type Play = RewardPlay<ZCore, TfzStore>;
type Env = SpecialistEnv<PoolNes<ZCore>, PoolStore<TfzStore>>;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn rom() -> Option<Arc<Rom>> {
    test_rom::path()?;
    static ROM: LazyLock<Option<Arc<Rom>>> =
        LazyLock::new(|| test_rom::bytes().map(|bytes| Rom::from_ines(&bytes).expect("valid Zelda ROM")));
    ROM.clone()
}

static DATA: LazyLock<Arc<GameData>> = LazyLock::new(|| GameData::load(&repo()).expect("game data"));

fn state_error(e: impl std::fmt::Display) -> EnvError {
    EnvError::State(e.to_string())
}

/// The checked-in states, `triforce/states/<name>.state` (read-only).
#[derive(Clone, Copy)]
struct TfzStore;

impl StateStore<MachineState> for TfzStore {
    fn load(&self, name: &str) -> Result<SessionSnapshot<MachineState>, EnvError> {
        self.decode(&self.bytes(name)?)
    }

    fn save(&self, _: &Path, _: &SessionSnapshot<MachineState>) -> Result<(), EnvError> {
        Err(state_error("read-only store"))
    }

    fn bytes(&self, name: &str) -> Result<Vec<u8>, EnvError> {
        let path = repo().join(format!("triforce/states/{name}.state"));
        std::fs::read(&path).map_err(|e| state_error(format!("{}: {e}", path.display())))
    }

    fn encode(&self, snapshot: &SessionSnapshot<MachineState>) -> Result<Vec<u8>, EnvError> {
        let rom = rom().ok_or_else(|| state_error("no ROM"))?;
        Ok(zelda::state_file::encode(&rom, snapshot))
    }

    fn decode(&self, bytes: &[u8]) -> Result<SessionSnapshot<MachineState>, EnvError> {
        let rom = rom().ok_or_else(|| state_error("no ROM"))?;
        zelda::state_file::decode(&rom, bytes).map_err(state_error)
    }

    fn power_on(&self) -> Result<MachineState, EnvError> {
        Ok(ZCore::power_on(rom().ok_or_else(|| state_error("no ROM"))?).snapshot())
    }
}

fn machine() -> Option<(PoolNes<ZCore>, PoolStore<TfzStore>)> {
    Some((PoolNes::new(ZCore::power_on(rom()?), None), PoolStore(TfzStore)))
}

fn act(text: &str) -> Action {
    Action::parse(text).unwrap()
}

/// Reward play of `route` from the state `name`, played with nothing pressed up to the frame Link first takes input
/// (no episode yet: the next frame starts it).
fn play_from(route: &str, name: &str) -> Option<Play> {
    let mut play = RewardPlay::new(DATA.clone(), route, machine()?, machine()).unwrap();
    let bytes = TfzStore.bytes(name).unwrap();
    play.load(&bytes, None, None, false, 0).unwrap();
    for _ in 0..400 {
        if controllable(zelda::Nes::ram(play.nes())) {
            return Some(play);
        }
        assert!(play.frame(0, 0).is_none(), "no step before Link takes input");
    }
    panic!("{name}: Link never took input");
}

/// The training env of `play`'s family in Link's room, started where reward play stands (its next frame's episode).
fn reference(play: &mut Play) -> Env {
    let here = play.env().session().view_now().full_location();
    let family = DATA.route_specialist_for(play.route(), here).unwrap().to_owned();
    let config = play.config_for(&family).unwrap();
    let (nes, store) = machine().unwrap();
    let opts = EnvOptions { explicit_starts: true, lenient_actions: true, natural_items: true, ..Default::default() };
    let mut env = SpecialistEnv::new(config, DATA.clone(), nes, store, opts).unwrap();
    let mut snapshot = play.env().session().snapshot();
    snapshot.steps = 0;
    snapshot.total_frames = 0;
    let step = DATA.map.routes[play.route()].iter().position(|s| s.location() == here);
    env.set_route(play.route(), step);
    env.restore(&snapshot, "reference").unwrap();
    env
}

/// The reference's step of `action` with the inputs it pressed.
fn step(env: &mut Env, action: Action) -> (env::specialist_env::StepResult, Vec<[u8; 2]>) {
    env.session_mut().set_input_log(true);
    let r = env.step(action).unwrap();
    let inputs = env.session_mut().take_inputs();
    env.session_mut().set_input_log(false);
    (r, inputs)
}

/// Plays `inputs` through reward play; the steps it closed (the open one flushed at the end).
fn feed(play: &mut Play, inputs: &[[u8; 2]]) -> Vec<StepReport> {
    let mut out: Vec<StepReport> = inputs.iter().filter_map(|&[a, b]| play.frame(a, b)).collect();
    out.extend(play.flush());
    out
}

/// An action of the reference's mask a person's frames give back as itself: no WAIT after a WAIT (the still frames
/// run on), no MOVE the way the last MOVE went (the hold runs on), no MOVE 4 before an attack (its frames read as the
/// attack's turn), SWORD where the beam flies is BEAMS, B items only where selected, no CLIP or RECORDER.
fn canonical(env: &Env, rng: &mut ChaCha8Rng, last: Option<Action>) -> Option<Action> {
    let state = env.session().state();
    let mask = env.session().mask();
    let mut legal = Vec::new();
    for kind in [ActionKind::Move, ActionKind::Wait, ActionKind::Sword, ActionKind::Beams, ActionKind::Bomb] {
        if !mask.kind[kind.index()] {
            continue;
        }
        for d in mask.directions(kind) {
            match kind {
                ActionKind::Move => {
                    for duration in [8, 16, 32] {
                        legal.push(Action::new(kind, d, duration).unwrap());
                    }
                }
                ActionKind::Wait => {
                    for duration in [0, 4, 8, 16] {
                        legal.push(Action::new(kind, d, duration).unwrap());
                    }
                }
                ActionKind::Sword if state.has_beams() => {}
                ActionKind::Bomb if zelda::submenu::needs_selection(state, kind) => {}
                _ => {
                    let plain = Action::new(kind, d, 0).unwrap();
                    legal.push(plain);
                    if let Ok(split) = plain.with_form(Form::Split)
                        && mask.is_allowed(&split)
                    {
                        legal.push(split);
                    }
                }
            }
        }
    }
    legal.retain(|a| match last {
        Some(l) if l.kind == ActionKind::Wait => a.kind != ActionKind::Wait,
        Some(l) if l.kind == ActionKind::Move => !(a.kind == ActionKind::Move && a.direction == l.direction),
        _ => true,
    });
    (!legal.is_empty()).then(|| legal[rng.random_range(0..legal.len())])
}

fn label(action: &Action, state: &zelda::GameView) -> String {
    action_text(&action.resolved(state))
}

#[test]
fn scripted_actions_score_as_the_env_scores_them() {
    let mut compared = 0;
    let mut kinds = std::collections::BTreeSet::new();
    // Seeds whose play is never hit in a split's turn: with no A pressed yet, those frames read as a MOVE.
    for (route, start, seed) in
        [("d3first", "d3first_3_59n_0", 1u64), ("d3first", "d3first_5_05e_0", 8), ("d2first", "0_3cc_0", 3)]
    {
        let Some(mut play) = play_from(route, start) else { return };
        let mut env = reference(&mut play);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut script = Vec::new();
        let mut last = None;
        for _ in 0..60 {
            let Some(action) = canonical(&env, &mut rng, last) else { break };
            let before = env.session().state().clone();
            let (r, inputs) = step(&mut env, action);
            script.push((label(&action, &before), r.info.rewards.clone(), inputs));
            last = Some(action);
            if r.info.terminal.is_some() {
                break;
            }
        }
        let inputs: Vec<[u8; 2]> = script.iter().flat_map(|(_, _, i)| i.iter().copied()).collect();
        let reports = feed(&mut play, &inputs);
        // A MOVE or WAIT an interrupt cut is read as the shortest that runs that long: the same frames, another length.
        let shape = |text: &str| text.trim_end_matches(|c: char| c.is_ascii_digit() || c == ' ').to_owned();
        let read: Vec<String> = reports.iter().map(|r| format!("{} {}f", shape(&action_text(&r.action)), r.reading.frames)).collect();
        let wanted: Vec<String> = script.iter().map(|(a, _, i)| format!("{} {}f", shape(a), i.len())).collect();
        if read != wanted {
            let at = read.iter().zip(&wanted).position(|(a, b)| a != b).unwrap_or(0);
            let notes: Vec<_> = reports[at.saturating_sub(1)..(at + 2).min(reports.len())].iter().map(|r| &r.reading.notes).collect();
            let pads: Vec<_> = script[at.saturating_sub(1)..(at + 2).min(script.len())].iter().map(|s| &s.2).collect();
            panic!("{start}: step {at} read {:?}, wanted {:?}; notes {notes:?}; inputs {pads:?}", &read[at.saturating_sub(1)..], &wanted[at.saturating_sub(1)..]);
        }
        for (i, (report, (action, terms, inputs))) in reports.iter().zip(&script).enumerate() {
            assert!(report.exact, "{start} step {i} {action} {inputs:?}: not exact ({report:?})");
            assert!(!report.mismatch && report.error.is_none(), "{start} step {i} {action}: {report:?}");
            assert_eq!(&report.terms, terms, "{start} step {i} {action}: the terms");
            kinds.insert(report.action.kind.name());
            compared += 1;
        }
    }
    assert!(compared >= 60, "{compared} steps compared");
    assert!(kinds.len() >= 4, "kinds read: {kinds:?}");
}

#[test]
fn frames_rebuilt_from_an_action_make_the_executors_option() {
    // The near path on frames the executor played: `step_played` with the option the segmenter rebuilds (not the
    // executor's own) pays what `step` paid.
    let Some(mut play) = play_from("d3first", "d3first_3_59n_0") else { return };
    let mut env = reference(&mut play);
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let mut last = None;
    let mut script = Vec::new();
    for _ in 0..40 {
        let Some(action) = canonical(&env, &mut rng, last) else { break };
        let (r, inputs) = step(&mut env, action);
        script.push((r.info.rewards.clone(), r.info.frames, r.info.interrupt, inputs));
        last = Some(action);
        if r.info.terminal.is_some() {
            break;
        }
    }
    // A second reward play with no shadow: every step is the near path.
    let mut near = RewardPlay::new(DATA.clone(), "d3first", machine().unwrap(), None).unwrap();
    near.load(&TfzStore.bytes("d3first_3_59n_0").unwrap(), None, None, false, 0).unwrap();
    while !controllable(zelda::Nes::ram(near.nes())) {
        near.frame(0, 0);
    }
    let inputs: Vec<[u8; 2]> = script.iter().flat_map(|s| s.3.iter().copied()).collect();
    let reports = feed(&mut near, &inputs);
    assert_eq!(reports.len(), script.len());
    for (i, (report, (terms, frames, _, inputs))) in reports.iter().zip(&script).enumerate() {
        assert!(!report.exact);
        assert_eq!(report.reading.frames as usize, inputs.len(), "step {i}");
        assert_eq!(report.reading.frames, *frames, "step {i}: frames");
        assert_eq!(&report.terms, terms, "step {i} {}: the terms", action_text(&report.action));
    }
}

/// Plays `pads` (each a controller byte held `n` frames) and returns the steps closed.
fn hold(play: &mut Play, pads: &[(u8, u32)]) -> Vec<StepReport> {
    let inputs: Vec<[u8; 2]> = pads.iter().flat_map(|&(pad, n)| std::iter::repeat_n([pad, 0], n as usize)).collect();
    feed(play, &inputs)
}

const UP: u8 = 0x10;
const DOWN: u8 = 0x20;
const LEFT: u8 = 0x40;
const RIGHT: u8 = 0x80;
const A: u8 = 0x01;
const B: u8 = 0x02;
const SELECT: u8 = 0x04;

#[test]
fn fuzzy_inputs_land_on_the_nearest_action() {
    // The game's first screen, from power on: no monster, room to walk.
    let Some((nes, store)) = machine() else { return };
    let mut play = RewardPlay::new(DATA.clone(), "d2first", (nes, store), machine()).unwrap();
    play.power_on("LINK", 0).unwrap();
    let steps = hold(&mut play, &[(0, 4)]);
    assert!(steps.iter().all(|s| s.action.kind == ActionKind::Wait), "{steps:?}");
    // 18 frames W, then Up for 2 and A: MOVE W 16, then the swing N (no sword yet: the press starts nothing, a turn).
    let steps = hold(&mut play, &[(LEFT, 18), (UP, 2), (A | UP, 1), (0, 30)]);
    let read: Vec<String> = steps.iter().map(|s| action_text(&s.action)).collect();
    assert_eq!(read[0], "MOVE W 16", "{read:?}");
    assert_eq!(steps[0].reading.walked, 18);
    assert!(!steps[0].exact);
    // 11 frames E is MOVE 8; 40 is MOVE 32 then MOVE 8; a 1-frame tap of another way then nothing is a turn.
    let steps = hold(&mut play, &[(RIGHT, 11), (0, 3), (RIGHT, 40), (0, 2), (LEFT, 1), (0, 9), (RIGHT, 6)]);
    let read: Vec<String> = steps.iter().map(|s| action_text(&s.action)).collect();
    assert_eq!(&read[..6], ["MOVE E 8", "WAIT E 0", "MOVE E 32", "MOVE E 8", "WAIT E 0", "WAIT W 8"], "{read:?}");
    assert!(steps[3].reading.walked == 8);
}

#[test]
fn held_buttons_and_rolled_turns_cut_no_extra_steps() {
    let Some((nes, store)) = machine() else { return };
    let mut play = RewardPlay::new(DATA.clone(), "d2first", (nes, store), machine()).unwrap();
    play.power_on("LINK", 0).unwrap();
    hold(&mut play, &[(0, 4)]);
    // A held 40 frames with no sword: the press starts nothing, the rest is one still stretch (no step a frame).
    let steps = hold(&mut play, &[(A, 40)]);
    assert!(steps.len() <= 4, "{:?}", steps.iter().map(|s| action_text(&s.action)).collect::<Vec<_>>());
    // Pause and unpause with Select held a while each time: the frames after the unpause are no run of 1-frame steps.
    let steps = hold(&mut play, &[(SELECT, 8), (0, 30), (SELECT, 8), (0, 20)]);
    assert!(steps.len() <= 4, "{:?}", steps.iter().map(|s| action_text(&s.action)).collect::<Vec<_>>());
    // W rolled through W+N to N: two walks, no step of the diagonal.
    let steps = hold(&mut play, &[(LEFT, 16), (LEFT | UP, 2), (UP, 16), (0, 10)]);
    let read: Vec<String> = steps.iter().map(|s| action_text(&s.action)).collect();
    assert!(steps.iter().all(|s| !s.reading.notes.iter().any(|n| n.contains("diagonal"))), "{read:?}");
    assert!(read[0].starts_with("MOVE W") && read[1].starts_with("MOVE N"), "{read:?}");
}

#[test]
fn the_b_item_is_the_one_selected_at_the_press() {
    // The last bomb, a boomerang owned: the game moves the selection on once the bag is empty; the step is a BOMB.
    let Some(mut play) = garden_with(false) else { return };
    play.poke(0x658, 1);
    play.poke(0x674, 1);
    let steps = hold(&mut play, &[(B, 1), (0, 60)]);
    let read: Vec<String> = steps.iter().map(|s| action_text(&s.action)).collect();
    assert_eq!(read[0], "BOMB E", "{read:?}");
    // The wand: no action of the vocabulary uses it; its frames are a wait that says so, not a BOMB.
    let Some(mut play) = garden_with(false) else { return };
    play.poke(0x65F, 1);
    play.poke(0x656, 8);
    let steps = hold(&mut play, &[(B, 1), (0, 30)]);
    assert_eq!(steps[0].action.kind, ActionKind::Wait, "{:?}", steps[0]);
    assert!(steps[0].reading.notes.contains(&"B item outside the vocabulary"), "{:?}", steps[0].reading);
}

/// The Olive Garden (5:0x05, darknut) with one Blue Darknut at (176, 125) facing N, held by the clock (`clock`), Link
/// at (160, 125) facing E with four bombs and below full hearts (no beam): `demo_aids.rs`'s `garden`.
fn garden_with(clock: bool) -> Option<Play> {
    let mut play = play_from("d3first", "d3first_5_05e_0")?;
    for slot in 1..=11u16 {
        play.poke(0x34F + slot, if slot == 1 { 0x0C } else { 0 });
    }
    for (addr, value) in [(0x70, 176), (0x84, 125), (0x98, 8), (0x3F8, 8), (0x3BC, 0x20), (0x3A8, 0), (0x394, 0), (0x485, 0x80)] {
        play.poke(addr + 1, value);
    }
    // Link out of the E doorway he came in by (`DoorwayDir` $53 cleared: the split is refused in a doorway).
    for (addr, value) in
        [(0x66C, u8::from(clock)), (0x70, 160), (0x84, 125), (0x98, 1), (0x53, 0), (0x658, 4), (0x656, 1), (0x66F, 0x21), (0x670, 0x80)]
    {
        play.poke(addr, value);
    }
    Some(play)
}

fn garden() -> Option<Play> {
    garden_with(true)
}

fn bomb_terms(terms: &[(&'static str, f64)]) -> f64 {
    terms.iter().filter(|(n, _)| matches!(*n, "penalty-unlanded-credit" | "penalty-bomb-spoiled")).map(|(_, v)| v).sum()
}

#[test]
fn a_bomb_spoiled_by_a_swing_is_charged_on_the_swing() {
    for held in [false, true] {
        let Some(mut play) = garden() else { return };
        let mut env = reference(&mut play);
        let mut inputs = Vec::new();
        let (_, i) = step(&mut env, act("BOMB E"));
        inputs.extend(i);
        let fuse = |env: &Env| (env.session().state().peek(0xAC + 0x10), env.session().state().peek(0x28 + 0x10));
        // To 12 frames or fewer of the fuse (the WAITs are one still stretch to reward play: their split differs).
        while fuse(&env).0 == 0x12 && fuse(&env).1 > 12 {
            let (_, i) = step(&mut env, act("WAIT 4"));
            inputs.extend(i);
        }
        let (r, mut i) = step(&mut env, act("SWORD E"));
        assert!(bomb_terms(&r.info.rewards) < -0.25, "the env charges the swing: {:?}", r.info.rewards);
        if held {
            // A person holds A through the swing: no action's inputs, the same swing.
            for frame in i.iter_mut().take(6) {
                frame[0] |= A;
            }
        }
        inputs.extend(i);
        inputs.extend(std::iter::repeat_n([0, 0], 40));
        let reports = feed(&mut play, &inputs);
        let swing = reports.iter().find(|s| s.action.kind == ActionKind::Sword).expect("the swing read");
        assert_eq!(swing.action, act("SWORD E"));
        assert_eq!(swing.exact, !held);
        assert!(bomb_terms(&swing.terms) < -0.25, "held {held}: the swing's step charges the spoil: {:?}", swing.terms);
        assert!((bomb_terms(&swing.terms) - bomb_terms(&r.info.rewards)).abs() < 1e-9, "held {held}: as the env");
        let later: f64 = reports.iter().filter(|s| s.start > swing.start).map(|s| bomb_terms(&s.terms)).sum();
        assert_eq!(later, 0.0, "held {held}: the settlement charges nothing again");
    }
}

#[test]
fn a_split_swing_is_paid_as_the_split() {
    // 3x59's Darknuts: the reference plays its mask's actions until the mask offers the split toward the way behind
    // Link (pressed facing his facing, turned back mid-swing); then that split, from the executor's inputs and from a
    // hand's (A held 3 frames, nothing 2, the way back held 4).
    let Some(mut play) = play_from("d3first", "d3first_3_59n_0") else { return };
    let mut hand = play_from("d3first", "d3first_3_59n_0").unwrap();
    let mut env = reference(&mut play);
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let (mut prefix, mut steps, mut last) = (Vec::new(), 0, None);
    let split = loop {
        let state = env.session().state().clone();
        let kind = if state.has_beams() { ActionKind::Beams } else { ActionKind::Sword };
        let facing = zelda::actions::facing(&state);
        let split = Action::split(kind, facing.opposite()).unwrap();
        if env.session().mask().is_allowed(&split) && steps > 0 {
            break split;
        }
        let action = canonical(&env, &mut rng, last).filter(|a| a.form != Form::Split).unwrap();
        let (r, inputs) = step(&mut env, action);
        assert!(r.info.terminal.is_none() && steps < 200, "no split offered");
        prefix.extend(inputs);
        (steps, last) = (steps + 1, Some(action));
    };
    let (r, inputs) = step(&mut env, split);
    let reports = feed(&mut play, &[prefix.clone(), inputs].concat());
    let report = &reports[steps];
    assert_eq!(report.action, split, "{:?}", report.reading);
    assert!(report.exact && report.terms == r.info.rewards, "{report:?} against {:?}", r.info.rewards);

    let back = match split.direction {
        zelda::Direction::N => UP,
        zelda::Direction::S => DOWN,
        zelda::Direction::W => LEFT,
        _ => RIGHT,
    };
    let by_hand: Vec<[u8; 2]> = [(A, 3), (0, 2), (back, 4), (0, 20)]
        .iter()
        .flat_map(|&(pad, n)| std::iter::repeat_n([pad, 0], n))
        .collect();
    let reports = feed(&mut hand, &[prefix, by_hand].concat());
    let report = &reports[steps];
    assert_eq!(report.action, split, "by hand: {:?}", report.reading);
    assert!(!report.exact, "A held: no action's inputs");
    let network = report.network.as_ref().expect("the network's play of the split");
    let split_terms = |terms: &[(&'static str, f64)]| terms.iter().any(|(n, _)| n.starts_with("reward-split-swing"));
    assert_eq!(split_terms(&report.terms), split_terms(&network.terms), "{:?} against {:?}", report.terms, network.terms);
}

#[test]
fn frames_with_no_episode_are_unscored_and_the_recording_keeps_everything() {
    let Some((nes, store)) = machine() else { return };
    let mut play = RewardPlay::new(DATA.clone(), "d2first", (nes, store), machine()).unwrap();
    play.power_on("LINK", 0).unwrap();
    let start = play.frames();
    assert!(start > 0, "power on's frames are recorded");
    assert_eq!(play.now().unscored, 0);
    let reports = hold(&mut play, &[(LEFT, 20), (0, 6), (UP, 30), (0, 10)]);
    assert!(reports.len() >= 3, "{reports:?}");
    let rec = play.nes().recorder().unwrap().clone();
    assert_eq!(rec.frames(), start + 66, "every frame played, none of the shadow's or the look-ahead's");
    let (end, _, _) = play.state_file(|_| {}).unwrap();
    let ending = replay::Ending { kind: 0, result: String::new(), outcome: String::new(), reason: String::new() };
    let bytes = rec.finish(0, ending, replay::Context::default(), &end);
    let replay = replay::Replay::parse(bytes).unwrap();
    let total: f64 = reports.iter().map(|r| r.total).sum();
    let recorded: f64 = replay.rewards().map(|r| f64::from(r.unwrap().value)).sum();
    assert!((total - recorded).abs() < 1e-3, "{total} {recorded}");
    assert_eq!(replay.decisions().unwrap().count(), reports.len());
    assert_eq!(replay.edits().count(), 0, "natural items: the env writes nothing to the machine");
    let unresolved = |name: &str| Err(std::io::Error::other(format!("no state {name}")));
    replay::verify(rom().unwrap(), replay, &unresolved).unwrap();
}

#[test]
fn episodes_past_a_tasks_step_budget_dont_end_on_it() {
    // Restarted episodes count their own steps: a session past a task's step budget never ends an episode on its
    // first step by it. The first screen, standing still: every episode is cut by the stall rule and another starts.
    let Some((nes, store)) = machine() else { return };
    let mut play = RewardPlay::new(DATA.clone(), "d2first", (nes, store), None).unwrap();
    play.power_on("LINK", 0).unwrap();
    let budget = play.env().config.max_steps as u64;
    let (mut first_of_episode, mut episode, mut steps) = (true, 0, 0);
    while steps < budget + 40 {
        for report in hold(&mut play, &[(0, 17 * 50)]) {
            if report.episode != episode {
                (episode, first_of_episode) = (report.episode, true);
            }
            assert!(
                !(first_of_episode && report.ending.as_ref().is_some_and(|(e, _)| e == "max-steps")),
                "episode {} ended on its first step, step {steps} of the session",
                report.episode
            );
            first_of_episode = false;
            steps = report.index;
        }
    }
}

//! GanonScout (Dec 8; docs/experiments/backlog.md "Ganon 9x42: the opening walk-stab, then only the sword and the
//! silver arrow" and "Ganon's hidden position and heading reach the network"): Ganon's room 9x42 from the walked
//! arrival `d3first_9_42s_0`, watched frame by frame through a `Session` (Link's hearts held):
//!
//! - BOOMERANG is never offered there: the efficacy mask's table (`zelda::efficacy`; `env/tests/efficacy.rs`
//!   `ganon_takes_neither_bomb_nor_boomerang`), not tested here;
//! - the watch's memory of him (`zelda::watch::GanonMemory`: his last place drawn, his rule, his fireballs, the jump
//!   spot's parity) is where RAM has him on every frame he is invisible;
//! - the opening walk-stab (routes.yaml `macros: {ganon_opening: true}`): SWORD W is the one action at control, the
//!   executor walks the line and the stab lands 67-68 of his fight frames in, sending him to the right corner whatever
//!   the frame's parity (GanonOpening, Dec 17; from 24 real arrivals in `fixtures/ganon_arrivals`);
//! - the corner camp: the spot a shown Ganon jumps to is the one `ganon_next_spot` names, and a stab from the camp
//!   under it, pressed 5 frames before he reappears, hits him on his first hittable frame with Link unhurt;
//! - the MASK switch (`obs.ganon_masked`): its observation and the objective it is given are the OPEN arm's on every
//!   frame Ganon is not invisible, and while he is, nothing in them moves with his RAM position or heading (an
//!   objective built from moved RAM included, the env's wavefront rebuilt);
//! - a d3first chain (2.0.4.0's `specialists/d3first/ganon.yaml`): the switch reaches it, the opening plays, and his
//!   row shows no heading while he is invisible.
//!
//! Skipped without the ROM.

mod common;

use common::{TfzStore, ZCore, load_named_state, open_core};
use env::chain::{ChainEnv, ChainStatus, Route};
use env::config::RewardConfig;
use env::objective::{attach_objective, observed, observed_objective, target_wavefront};
use env::observation::{Observation, ObservationBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::actions::compute_action_mask;
use zelda::enums::{ActionKind, Direction};
use zelda::objectives::{
    GANON_JUMP_SPOTS, GANON_OPENING_SPOT, GameCompletion, GanonPhase, Objective, ganon, ganon_camp_tiles,
    ganon_next_spot, ganon_opening,
};
use zelda::{Action, GameMap, GameView, LoadOptions, MapLocation, Session, Var};

type S = Session<ZCore>;

const ROUTE: &str = "d3first";
const START: &str = "d3first_9_42s_0";
/// asm:ObjX, asm:ObjY, asm:ObjDir, asm:ObjTimer, asm:ObjHP (+ slot).
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
const OBJ_DIR: usize = 0x98;
const OBJ_TIMER: usize = 0x28;
const OBJ_HP: usize = 0x485;
/// asm:Wizzrobe_ObjBlueTurnCounter (+ slot): Ganon's turn counter.
const TURN_COUNTER: usize = 0x412;
/// Controller bits (`zelda::executor::buttons`).
const A: u8 = 0x01;
const PADS: [u8; 4] = [0x10, 0x20, 0x40, 0x80];

/// The walked arrival on the first frame of Ganon's fight (control returns: the load's first decision comes during
/// the scene, where Link is halted), `delay` frames after it, the route's opening macro on.
fn arrive(delay: u32) -> Option<(S, (u8, u8))> {
    let mut s = Session::new(open_core()?, Arc::new(GameMap::builtin()));
    let machine = load_named_state(START).expect("state");
    s.load(&machine, &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    for _ in 0..400 {
        if matches!(ganon(s.state()), Some((_, GanonPhase::Hidden))) {
            break;
        }
        s.press(0, 1);
    }
    s.press(0, delay);
    s.set_ganon_opening(true);
    let state = s.state().clone();
    let hearts = (state.peek(Var::HeartsAndContainers.addr()), state.peek(Var::PartialHearts.addr()));
    Some((s, hearts))
}

fn keep_hearts(s: &mut S, hearts: (u8, u8)) {
    s.apply_ram(&[(Var::HeartsAndContainers, hearts.0), (Var::PartialHearts, hearts.1)]);
}

fn route_step(map: &GameMap, room: MapLocation) -> usize {
    map.routes[ROUTE].iter().position(|s| s.location() == room && s.entry == "S").expect("9x42 from S on the route")
}

/// A scripted fight from control: the opening, then a direction held 8-24 frames at a time and the sword now and
/// then (seeded), Link's hearts held; `on_frame` sees every frame after the opening.
fn fight(seed: u64, frames: usize, mut on_frame: impl FnMut(&S, usize)) {
    let Some((mut s, hearts)) = arrive(0) else { return };
    s.act(Action::new(ActionKind::Sword, Direction::W, 0).unwrap()).unwrap();
    keep_hearts(&mut s, hearts);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (mut pad, mut left) = (0u8, 0u32);
    for frame in 0..frames {
        if left == 0 {
            (pad, left) = (PADS[rng.random_range(0..4)], rng.random_range(8..24));
        }
        left -= 1;
        let a = if rng.random_range(0..12) == 0 { A } else { 0 };
        s.press(pad | a, 1);
        keep_hearts(&mut s, hearts);
        on_frame(&s, frame);
    }
}

#[test]
fn the_watch_knows_where_invisible_ganon_is() {
    for seed in [3, 11] {
        let (mut hidden, mut jumps, mut fireballs) = (0, 0, 0);
        let mut last_since = 0;
        fight(seed, 4000, |s, frame| {
            let state = s.state();
            let Some((g, phase)) = ganon(state) else { return };
            let ram = state.ram();
            let slot = usize::from(g.index);
            let m = *state.watch().ganon().expect("a memory of Ganon");
            if phase == GanonPhase::Hidden {
                hidden += 1;
                let at = (ram[OBJ_X + slot], ram[OBJ_Y + slot], ram[OBJ_DIR + slot], ram[TURN_COUNTER + slot]);
                assert_eq!((m.x, m.y, m.dir, m.counter), at, "seed {seed}, frame {frame}: {m:?}");
                fireballs += usize::from(m.since < last_since && m.since == 0);
            }
            jumps += usize::from(ram[OBJ_TIMER + slot] == 1);
            last_since = m.since;
            assert_eq!(m.corrections, 0, "seed {seed}, frame {frame}: a fireball showed him elsewhere");
        });
        if open_core().is_some() {
            assert!(
                hidden > 1000 && jumps >= 3 && fireballs > 0,
                "seed {seed}: {hidden} invisible frames, {jumps} jumps, {fireballs} fireballs"
            );
        }
    }
}

/// Whatever Link's first decision is (it comes in the scene, where he is halted), the next one is at control with
/// the opening forced; with the sword cursed it is not forced (no opening without a stab).
#[test]
fn the_opening_follows_any_first_decision_and_needs_a_ready_sword() {
    let firsts = [
        Action::new(ActionKind::Move, Direction::W, 32).unwrap(),
        Action::new(ActionKind::Move, Direction::E, 32).unwrap(),
        Action::new(ActionKind::Wait, Direction::N, 16).unwrap(),
        Action::new(ActionKind::Sword, Direction::N, 0).unwrap(),
    ];
    let only = Action::new(ActionKind::Sword, Direction::W, 0).unwrap();
    for first in firsts {
        let Some(mut s) = open_core().map(|core| Session::new(core, Arc::new(GameMap::builtin()))) else { return };
        let machine = load_named_state(START).expect("state");
        s.load(&machine, &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
        s.set_ganon_opening(true);
        assert!(!ganon_opening(s.state()), "{first:?}: no opening in the scene");
        s.act(first).unwrap();
        assert!(ganon_opening(s.state()), "{first:?}: the opening at control");
        assert_eq!(s.mask().kind.iter().filter(|&&on| on).count(), 1, "{first:?}");
        assert!(s.mask().is_allowed(&only), "{first:?}");
        s.apply_ram(&[(Var::SwordBlocked, 1)]);
        assert!(!s.mask().is_allowed(&only), "{first:?}: a cursed sword forces nothing");
    }
}

/// Both frame parities at control: the stab lands and sends him to the right corner (`GANON_OPENING_SPOT`), the
/// parity that would send him left costing the line one frame of waiting.
#[test]
fn the_opening_is_sword_w_alone_and_sends_him_right_on_both_parities() {
    let mut afters = Vec::new();
    for delay in [0, 1] {
        let Some((mut s, _)) = arrive(delay) else { return };
        let state = s.state().clone();
        let why = (ganon(&state).map(|(g, p)| (g.position, p)), state.link.position, state.watch().ganon().copied());
        assert!(ganon_opening(&state), "delay {delay}: the opening plays at control: {why:?}");
        let only = Action::new(ActionKind::Sword, Direction::W, 0).unwrap();
        assert!(s.mask().is_allowed(&only));
        assert_eq!(s.mask().kind.iter().filter(|&&on| on).count(), 1, "delay {delay}: one kind");
        assert_eq!(s.mask().directions(ActionKind::Sword), vec![Direction::W], "delay {delay}");
        let control = s.frame();
        s.act(only).unwrap();
        let state = s.state().clone();
        let (g, phase) = ganon(&state).expect("Ganon");
        let slot = usize::from(g.index);
        assert_eq!(phase, GanonPhase::Shown, "delay {delay}: the stab hit him");
        assert!(state.peek(OBJ_HP as u16 + slot as u16) < 0xF0, "delay {delay}");
        let hit = s.frame() - u64::from(0x40 - state.ram()[OBJ_TIMER + slot]);
        let after = hit - control;
        assert!((66..=72).contains(&after), "delay {delay}: the hit {after} frames after control");
        assert!(!ganon_opening(&state), "delay {delay}: played once");
        assert_eq!(ganon_next_spot(&state, g), GANON_OPENING_SPOT, "delay {delay}: he goes right");
        afters.push(after);
    }
    if afters.len() == 2 {
        assert_eq!(afters[0].abs_diff(afters[1]), 1, "one parity waits a frame: {afters:?}");
    }
}

/// The macro as a chain plays it, from real arrivals (GanonOpening, Dec 17: 24 cut from gen5-teachers' Dungeon 9 and
/// post-D8 chains and 2.0.4.0's fresh games, half of them arrivals on which 2.0.4.0's opening sent him to `$30`): the
/// load's first decision in the scene, then at control (and 1-3 frames after it) the forced SWORD W lands and he
/// jumps to X `$B0` on every one, read from RAM when he jumps. At control the stab lands after 67 or 68 hidden fight
/// frames (2.0.4.0's line: 71 frames after control).
#[test]
fn the_opening_from_real_arrivals_hits_early_and_sends_him_right() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ganon_arrivals");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    assert_eq!(files.len(), 24);
    let first = Action::new(ActionKind::Wait, Direction::N, 16).unwrap();
    let only = Action::new(ActionKind::Sword, Direction::W, 0).unwrap();
    let mut hits = Vec::new();
    for file in &files {
        for delay in 0..=3 {
            let Some(core) = open_core() else { return };
            let name = format!("{} delay {delay}", file.file_name().unwrap().to_string_lossy());
            let mut s = Session::new(core, Arc::new(GameMap::builtin()));
            let machine = common::read_state_file(file).unwrap().machine;
            s.load(&machine, &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
            s.set_ganon_opening(true);
            assert!(!ganon_opening(s.state()), "{name}: no opening in the scene");
            s.act(first).unwrap();
            s.press(0, delay);
            // Hearts filled and held: a low arrival's fireball must not end the run before he jumps.
            let containers = s.state().peek(Var::HeartsAndContainers.addr());
            let hearts = ((containers & 0xF0) | (containers >> 4), 0xFF);
            keep_hearts(&mut s, hearts);
            assert!(ganon_opening(s.state()), "{name}: the opening at control");
            assert!(s.mask().is_allowed(&only), "{name}");
            s.act(only).unwrap();
            let state = s.state().clone();
            let (g, phase) = ganon(&state).expect("Ganon");
            let slot = usize::from(g.index);
            assert_eq!(phase, GanonPhase::Shown, "{name}: the stab hit him");
            if delay == 0 {
                // His turn counter steps on every hidden fight frame from 0 and not on the hit's: the hidden frames.
                let hit = state.ram()[TURN_COUNTER + slot];
                assert!((67..=68).contains(&hit), "{name}: the hit after {hit} hidden fight frames");
                hits.push(hit);
            }
            while s.state().ram()[OBJ_TIMER + slot] != 0 {
                keep_hearts(&mut s, hearts);
                s.press(0, 1);
            }
            assert_eq!(i32::from(s.state().ram()[OBJ_X + slot]), GANON_JUMP_SPOTS[GANON_OPENING_SPOT].0, "{name}");
        }
    }
    let waited = hits.iter().filter(|&&h| h == 68).count();
    assert!(waited > 0 && waited < hits.len(), "both parities met: {hits:?}");
}

/// The lead-in's RAM test holds in the scene and the fight's first frames only: not once he has stepped (his turn
/// counter at `$40`), turned brown on his spawn, been hit, or with Link off the line.
#[test]
fn the_lead_in_holds_only_before_his_first_step() {
    let mut ram = [0u8; 0x800];
    ram[0x34F + 1] = 0x3E;
    ram[OBJ_HP + 1] = 0xF0;
    (ram[OBJ_X + 1], ram[OBJ_Y + 1]) = (0x50, 0x5D);
    (ram[OBJ_X], ram[OBJ_Y]) = (0x78, 0xBD);
    let lead_in = |ram: &[u8; 0x800]| zelda::objectives::ganon_opening_lead_in(|a| ram[usize::from(a)]);
    assert!(lead_in(&ram));
    for (addr, value) in [(TURN_COUNTER + 1, 0x40), (0xAC + 1, 0xFF), (OBJ_HP + 1, 0xE0), (OBJ_X, 0x70), (OBJ_Y, 0x6D)] {
        let mut other = ram;
        other[addr] = value;
        assert!(!lead_in(&other), "{addr:#x} = {value:#x}");
    }
}

/// After the opening's hit, Link set down on the camp under the spot the parity names (`$38` left, `$B0` right, Y
/// `$BD`, facing up), presses A at Ganon's timer 6: he jumps to that spot and the blade hits him on his first
/// hittable frame; Link loses nothing.
#[test]
fn the_corner_camp_rehits_on_the_first_hittable_frame() {
    for delay in [0, 1] {
        let Some((mut s, _)) = arrive(delay) else { return };
        s.act(Action::new(ActionKind::Sword, Direction::W, 0).unwrap()).unwrap();
        let state = s.state().clone();
        let (g, _) = ganon(&state).expect("Ganon");
        let slot = usize::from(g.index);
        let spot = ganon_next_spot(&state, g);
        let camp_x = [0x38, 0xB0][spot];
        let camp = ganon_camp_tiles(spot);
        s.apply_ram(&[(Var::LinkX, camp_x), (Var::LinkY, 0xBD), (Var::LinkDirection, 8)]);
        assert!(camp.contains(&s.state().link.tile()), "delay {delay}: the camp is a target tile");
        let hearts = s.state().health();
        while s.state().ram()[OBJ_TIMER + slot] > 6 {
            s.press(0, 1);
        }
        s.press(A, 1);
        let mut rehit = false;
        for _ in 0..8 {
            if s.state().ram()[OBJ_TIMER + slot] == 1 {
                let x = s.state().ram()[OBJ_X + slot];
                assert_eq!(i32::from(x), GANON_JUMP_SPOTS[spot].0, "delay {delay}: he jumped to the named spot");
            }
            s.press(0, 1);
            rehit |= s.state().ram()[OBJ_TIMER + slot] == 0x40;
            if rehit {
                break;
            }
        }
        assert!(rehit, "delay {delay}: the camp's stab hit him again");
        for _ in 0..30 {
            s.press(0, 1);
        }
        assert_eq!(s.state().health(), hearts, "delay {delay}: Link unhurt");
    }
}

/// His RAM position, heading and turn counter moved on: `state` with Ganon's ObjX, ObjY, ObjDir and turn counter
/// rewritten, its watch as it is.
fn moved(state: &GameView, slot: usize, k: u8, map: &Arc<GameMap>) -> GameView {
    let mut ram = *state.ram();
    ram[OBJ_X + slot] = ram[OBJ_X + slot].wrapping_add(17 + 31 * k);
    ram[OBJ_Y + slot] = ram[OBJ_Y + slot].wrapping_sub(9 + 13 * k);
    ram[OBJ_DIR + slot] = [1, 2, 4, 8][usize::from(k) % 4];
    ram[TURN_COUNTER + slot] = ram[TURN_COUNTER + slot].wrapping_add(37 * (k + 1));
    GameView::watched(&ram, 0, false, map.clone(), state.watch().clone())
}

fn observe(builder: &ObservationBuilder, state: &GameView, objective: &Objective) -> Observation {
    let wavefront = target_wavefront(objective, state, &RewardConfig::default());
    builder.clone().after_frames(state, objective, wavefront.as_deref(), &compute_action_mask(state), 1)
}

#[test]
fn the_mask_arm_reads_as_the_open_arm_but_while_ganon_is_invisible_and_then_reads_nothing_of_his_ram() {
    let map = Arc::new(GameMap::builtin());
    let step = route_step(&map, MapLocation::new(9, 0x42, false));
    let mut gc = GameCompletion::new(map.clone(), ROUTE, Some(step)).unwrap();
    let base = ObservationBuilder::new(true, true).with_threat(true).with_chase(true);
    let (mut open, mut mask) = (base.clone(), base.with_ganon_masked(true));
    let mut prev: Option<Arc<GameView>> = None;
    let (mut hidden, mut shown, mut differed) = (0, 0, 0);
    fight(5, 2500, |s, frame| {
        let state = s.state().clone();
        // The route's completion as it stood before this frame, for objectives built from his moved RAM.
        let before = gc.clone();
        let objective = gc.objectives(prev.as_deref(), &state);
        let seen = observed_objective(&objective, &state, true).into_owned();
        let (o, m) = (observe(&open, &state, &objective), observe(&mask, &state, &seen));
        let phase = ganon(&state).map(|(_, p)| p);
        if phase != Some(GanonPhase::Hidden) {
            shown += 1;
            assert_eq!(seen, objective, "frame {frame}: the objective");
            assert_eq!(m, o, "frame {frame}: the observation");
        } else {
            hidden += 1;
            differed += usize::from(m != o);
            // The watch has him where RAM does: the targets are the OPEN arm's, moved and put back.
            assert!(!seen.targets.is_empty(), "frame {frame}");
            assert_eq!(
                (&seen.targets, &seen.pbrs_targets),
                (&objective.targets, &objective.pbrs_targets),
                "frame {frame}: the predicted targets"
            );
            // The env's path (the training's): the attached objective, its wavefront rebuilt or kept.
            let attached = attach_objective(objective.clone(), &state, &RewardConfig::default(), true);
            let via_env = observed(&attached, &state, true);
            assert_eq!(via_env.objective.pbrs_targets, attached.objective.pbrs_targets, "frame {frame}");
            assert_eq!(via_env.wavefront, attached.wavefront, "frame {frame}: the env's wavefront");
            let slot = usize::from(ganon(&state).unwrap().0.index);
            for k in 0..4 {
                let other = moved(&state, slot, k, &map);
                let other_seen = observed_objective(&objective, &other, true).into_owned();
                assert_eq!(other_seen, seen, "frame {frame}, move {k}: the objective follows his RAM");
                assert_eq!(observe(&mask, &other, &other_seen), m, "frame {frame}, move {k}: the observation");
                // The objective built from the moved RAM (its targets around his moved position) reads the same once
                // observed, and the env's path rebuilds the wavefront of the attached one to the unmoved one's.
                let built = before.clone().objectives(prev.as_deref(), &other);
                assert_eq!(observed_objective(&built, &other, true).into_owned(), seen, "frame {frame}, move {k}");
                let attached = attach_objective(built, &other, &RewardConfig::default(), true);
                let rebuilt = observed(&attached, &other, true);
                assert_eq!(rebuilt.objective.pbrs_targets, via_env.objective.pbrs_targets, "frame {frame}, move {k}");
                assert_eq!(rebuilt.wavefront, via_env.wavefront, "frame {frame}, move {k}: the rebuilt wavefront");
            }
        }
        // Both builders move on with their own observations (velocities and last-seen memory).
        let wavefront = target_wavefront(&objective, &state, &RewardConfig::default());
        open.after_frames(&state, &objective, wavefront.as_deref(), &compute_action_mask(&state), 1);
        let wavefront = target_wavefront(&seen, &state, &RewardConfig::default());
        mask.after_frames(&state, &seen, wavefront.as_deref(), &compute_action_mask(&state), 1);
        prev = Some(state);
    });
    if open_core().is_some() {
        assert!(hidden > 500 && shown > 100 && differed > 100, "{hidden} invisible, {shown} not, {differed} differed");
    }
}

/// The chain plays 9x42 as the generation trains it (2.0.4.0, the owner, Dec 9): `specialists/d3first/ganon.yaml`'s
/// `obs.ganon_masked` reaches every d3first chain slot of the family (`env::config::CHAIN_FROM_ROUTE_TASK`), the
/// route's opening macro offers SWORD W alone at control, and on every decision while Ganon is invisible his row shows
/// no facing and his contact row no velocity (OPEN's would show both as he walks).
#[test]
fn a_d3first_chain_hides_him_and_opens_with_the_stab() {
    let data = common::game_data();
    for trained in [false, true] {
        assert!(data.chain_specialist("ganon", ROUTE, trained).unwrap().obs.ganon_masked, "trained {trained}");
    }
    assert!(!data.specialist("ganon").unwrap().obs.ganon_masked, "the family's own task leaves him shown");
    let Some(nes) = open_core() else { return };
    let route = Route::load(&data.map, &data.states_dir, ROUTE, None, Some(common::state_path(START).to_str().unwrap()))
        .unwrap();
    let mut c = ChainEnv::new(data.clone(), nes, TfzStore::new(), route);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let ChainStatus::Act { mut obs, .. } = c.reset(Some(0), &mut rng).unwrap() else { panic!("ended at reset") };
    let names = env::observation::feature_names();
    let col = |list: &[String], n: &str| list.iter().position(|x| x == n).unwrap();
    let facing = col(&names.entity, "facing_N");
    let (vx, vy) = (col(&names.entity_contact, "vx"), col(&names.entity_contact, "vy"));
    let hearts = {
        let s = c.session().state();
        (s.peek(Var::HeartsAndContainers.addr()), s.peek(Var::PartialHearts.addr()))
    };
    let (mut opened, mut hidden) = (false, 0);
    for step in 0..120 {
        let state = c.session().state().clone();
        if let Some((g, phase)) = ganon(&state)
            && phase == GanonPhase::Hidden
        {
            let i = usize::from(g.index) - 1;
            assert_eq!(obs.entity_features[i][facing..facing + 4], [0.0; 4], "step {step}: no facing");
            assert_eq!((obs.entity_contact[i][vx], obs.entity_contact[i][vy]), (0.0, 0.0), "step {step}: no velocity");
            hidden += 1;
        }
        let action = if ganon_opening(&state) {
            let mask = c.session().mask();
            assert_eq!(mask.kind.iter().filter(|&&on| on).count(), 1, "step {step}: the opening's one kind");
            assert_eq!(mask.directions(ActionKind::Sword), vec![Direction::W], "step {step}");
            opened = true;
            Action::new(ActionKind::Sword, Direction::W, 0).unwrap()
        } else {
            let pick = [Direction::N, Direction::S, Direction::E, Direction::W][rng.random_range(0..4)];
            let walk = Action::new(ActionKind::Move, pick, 8).unwrap();
            if c.session().mask().is_allowed(&walk) { walk } else { Action::parse("WAIT 4").unwrap() }
        };
        match c.step(common::or_shove(c.session().state(), action)).unwrap() {
            ChainStatus::Act { obs: next, .. } => obs = next,
            ChainStatus::Done(result) => panic!("step {step}: the run ended: {result:?}"),
        }
        c.session_mut().apply_ram(&[(Var::HeartsAndContainers, hearts.0), (Var::PartialHearts, hearts.1)]);
    }
    assert!(opened, "the opening played");
    assert!(hidden > 20, "{hidden} decisions with him invisible");
}

//! GanonScout (Dec 8; docs/experiments/backlog.md "Ganon 9x42: the opening walk-stab, then only the sword and the
//! silver arrow" and "Ganon's hidden position and heading reach the network"): Ganon's room 9x42 from the walked
//! arrival `d3first_9_42s_0`, watched frame by frame through a `Session` (Link's hearts held):
//!
//! - BOOMERANG is never offered there (game.yaml `no_boomerang`), Link holding the boomerang;
//! - the watch's memory of him (`zelda::watch::GanonMemory`: his last place drawn, his rule, his fireballs, the jump
//!   spot's parity) is where RAM has him on every frame he is invisible;
//! - the opening walk-stab (routes.yaml `macros: {ganon_opening: true}`): SWORD W is the one action at control, the
//!   executor walks the line and the stab lands about 71 frames after control, whatever the frame's parity;
//! - the corner camp: the spot a shown Ganon jumps to is the one `ganon_next_spot` names, and a stab from the camp
//!   under it, pressed 5 frames before he reappears, hits him on his first hittable frame with Link unhurt;
//! - the MASK switch (`obs.ganon_masked`): its observation and the objective it is given are the OPEN arm's on every
//!   frame Ganon is not invisible, and while he is, nothing in them moves with his RAM position or heading.
//!
//! Skipped without the ROM.

mod common;

use common::{ZCore, load_named_state, open_core};
use env::config::RewardConfig;
use env::objective::{attach_objective, observed, observed_objective, target_wavefront};
use env::observation::{Observation, ObservationBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::actions::compute_action_mask;
use zelda::enums::{ActionKind, Direction};
use zelda::objectives::{
    GANON_JUMP_SPOTS, GameCompletion, GanonPhase, Objective, ganon, ganon_camp_tiles, ganon_next_spot, ganon_opening,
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
fn the_boomerang_is_never_offered_in_ganons_room() {
    assert!(GameMap::builtin().no_boomerang(MapLocation::new(9, 0x42, false)));
    let Some((mut s, hearts)) = arrive(0) else { return };
    s.apply_ram(&[(Var::RegularBoomerang, 1)]);
    s.act(Action::new(ActionKind::Sword, Direction::W, 0).unwrap()).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    for step in 0..300 {
        assert!(s.mask().directions(ActionKind::Boomerang).is_empty(), "step {step}");
        let pad = PADS[rng.random_range(0..4)];
        s.press(pad, 6);
        keep_hearts(&mut s, hearts);
        s.apply_ram(&[(Var::RegularBoomerang, 1)]);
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

#[test]
fn the_opening_is_sword_w_alone_and_lands_on_both_parities() {
    let mut corners = Vec::new();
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
        assert!((68..=76).contains(&after), "delay {delay}: the hit {after} frames after control");
        assert!(!ganon_opening(&state), "delay {delay}: played once");
        corners.push(ganon_next_spot(&state, g));
    }
    if corners.len() == 2 {
        assert_ne!(corners[0], corners[1], "a frame's delay flips the corner");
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
    builder.clone().after_frames(state, objective, wavefront.as_ref(), &compute_action_mask(state), 1)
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
            }
        }
        // Both builders move on with their own observations (velocities and last-seen memory).
        let wavefront = target_wavefront(&objective, &state, &RewardConfig::default());
        open.after_frames(&state, &objective, wavefront.as_ref(), &compute_action_mask(&state), 1);
        let wavefront = target_wavefront(&seen, &state, &RewardConfig::default());
        mask.after_frames(&state, &seen, wavefront.as_ref(), &compute_action_mask(&state), 1);
        prev = Some(state);
    });
    if open_core().is_some() {
        assert!(hidden > 500 && shown > 100 && differed > 100, "{hidden} invisible, {shown} not, {differed} differed");
    }
}

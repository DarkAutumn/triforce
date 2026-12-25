//! 2.0.5.1's demonstration rewrite (`docs/demo-rewrite.md`; the owner, Dec 17: "doesn't spoil bombs [...] doesn't
//! completely miss bombs"): the env's bomb record (`zelda::bomb_check::BombAudit`), the bomb check
//! (`SpecialistEnv::check_bomb`) and the spoil check (`SpecialistEnv::check_spoil`) against the real game.
//!
//! - The Olive Garden (5:0x05, `darknut`), Blue Darknuts held by the clock where the test puts them (as
//!   `zelda/tests/darknut_rules.rs`): a bomb on a Darknut's side hits it, one on a Darknut facing it does not (the
//!   game's parry, asm:Damage_HandleWeaponHit: the bomb's direction is Link's facing when he laid it), one far from
//!   any misses; a sword swing onto the bomb's target in its fuse spoils it, and the check says so before it is
//!   played, a swing the other way passes.
//! - 1:0x53 from S (`stalfos-keese-gel`, a wall-fight room: `bomb_rules: wall_fight_rooms`): a bomb at the route's N
//!   wall with no monster in the room hits (the wall opens); a second bomb laid at the wall in the first one's blast
//!   opens nothing and misses. 9:0x56's W wall is a route wall too.
//! - Every check comes back exactly: the step after it is the step that would have followed without it.
//! - 2.0.6.0 (`docs/bomb-proximity.md`), in the garden: the observation's bomb proximity and bomb block on the real
//!   game (the parry, the fuse counting down, the blast), and a spoiling swing charged on its own step, the
//!   settlement charging nothing again, the bomb's charge the same in all as where the settlement charges it.
//!
//! SETUP (RAM writes): monsters placed or removed, Link placed with bombs, the clock on in the garden. Skipped without
//! the ROM.

mod common;

use common::{TfzStore, ZCore, open_core};
use env::config::{GameData, RamRandomization, SpecialistConfig};
use env::specialist_env::{EnvOptions, SpecialistEnv};
use std::sync::{Arc, LazyLock};
use zelda::bomb_check::BombEnd;
use zelda::{Action, ActionKind, Direction, MapLocation, Var};

type Env = SpecialistEnv<ZCore, TfzStore>;

static DATA: LazyLock<Arc<GameData>> = LazyLock::new(common::game_data);

const OBJ_X: u16 = 0x70;
const OBJ_Y: u16 = 0x84;
const OBJ_DIR: u16 = 0x98;
const OBJ_TYPE: u16 = 0x34F;
const OBJ_HP: u16 = 0x485;
const INV_CLOCK: u16 = 0x66C;
const OBJ_INPUT_DIR: u16 = 0x3F8;
const OBJ_Q_SPEED: u16 = 0x3BC;
const OBJ_POS_FRAC: u16 = 0x3A8;
const OBJ_GRID_OFFSET: u16 = 0x394;
const BLUE_DARKNUT: u8 = 0x0C;
/// ObjDir: E 1, W 2, S 4, N 8.
const FACING_N: u8 = 8;
const FACING_W: u8 = 2;

fn act(text: &str) -> Action {
    Action::parse(text).unwrap()
}

/// An env on `family`'s `d3first` task from `start` (randomization off, any action played), stepped to the first
/// decision where Link can move.
fn env(nes: ZCore, family: &str, start: &str) -> Env {
    env_with(nes, family, start, false)
}

/// [`env`], with `skip_look_ahead` (bombs alone looked ahead: no swing-step relook, as evaluation and chains).
fn env_with(nes: ZCore, family: &str, start: &str, skip_look_ahead: bool) -> Env {
    let path = common::repo().join(format!("specialists/d3first/{family}.yaml"));
    let mut config = SpecialistConfig::from_file(&path, Some(&DATA.map)).unwrap();
    config.ram_randomization = RamRandomization::default();
    let opts = EnvOptions {
        start_state: Some(start.to_owned()),
        lenient_actions: true,
        skip_look_ahead,
        ..Default::default()
    };
    let mut env = SpecialistEnv::new(Arc::new(config), DATA.clone(), nes, TfzStore::new(), opts).unwrap();
    env.reset(Some(0), None).unwrap();
    for _ in 0..40 {
        let s = env.session();
        if s.state().peek(0x12) == 5 && s.mask().kind[ActionKind::Move.index()] {
            break;
        }
        env.step(act("WAIT 8")).unwrap();
    }
    env
}

/// The garden with Blue Darknuts at (x, y, facing) in slots 1.. (the rest of the room's monsters gone), held by the
/// clock, and Link at (160, 125) facing E with four bombs.
fn garden(nuts: &[(u8, u8, u8)]) -> Option<Env> {
    garden_with(nuts, false)
}

fn garden_with(nuts: &[(u8, u8, u8)], skip_look_ahead: bool) -> Option<Env> {
    let mut env = env_with(open_core()?, "darknut", "d3first_5_05e_0", skip_look_ahead);
    for slot in 1..=11u16 {
        let nut = nuts.get(usize::from(slot) - 1);
        let nes = env.session_mut().nes_mut();
        zelda::Nes::poke(nes, OBJ_TYPE + slot, if nut.is_some() { BLUE_DARKNUT } else { 0 });
        if let Some(&(x, y, dir)) = nut {
            for (addr, value) in [
                (OBJ_X, x),
                (OBJ_Y, y),
                (OBJ_DIR, dir),
                (OBJ_INPUT_DIR, dir),
                (OBJ_Q_SPEED, 0x20),
                (OBJ_POS_FRAC, 0),
                (OBJ_GRID_OFFSET, 0),
                (OBJ_HP, 0x80),
            ] {
                zelda::Nes::poke(nes, addr + slot, value);
            }
        }
    }
    zelda::Nes::poke(env.session_mut().nes_mut(), INV_CLOCK, 1);
    env.session_mut().apply_ram(&[(Var::LinkX, 160), (Var::LinkY, 125), (Var::LinkDirection, 1), (Var::Bombs, 4)]);
    Some(env)
}

/// Steps WAIT 8 until every bomb has ended (at most 30 steps): the record's ends.
fn settle(env: &mut Env) -> Vec<BombEnd> {
    for _ in 0..30 {
        if env.bomb_audit().pending().is_empty() {
            break;
        }
        env.step(act("WAIT 8")).unwrap();
    }
    assert!(env.bomb_audit().pending().is_empty(), "the bombs ended");
    env.bomb_audit().ended.clone()
}

/// The check undid itself: `then` played now is what it is played from a copy saved before the check.
fn exact(env: &mut Env, check: impl FnOnce(&mut Env), then: &str) {
    let saved = env.save();
    check(env);
    let a = env.step(act(then)).unwrap();
    let (ram_a, audit_a) = (*zelda::Nes::ram(env.session().nes()), env.bomb_audit().clone());
    env.load(&saved);
    let b = env.step(act(then)).unwrap();
    assert_eq!((a.reward, a.info.total_frames), (b.reward, b.info.total_frames), "the step after the check");
    assert_eq!(ram_a, *zelda::Nes::ram(env.session().nes()), "the machine after the check");
    assert_eq!(audit_a, *env.bomb_audit(), "the bomb record after the check");
    env.load(&saved);
}

#[test]
fn the_bomb_check_is_the_look_ahead_and_the_darknut_rule() {
    // A Darknut where BOMB E lands, facing N: its side to the blast.
    let Some(mut env) = garden(&[(176, 125, FACING_N)]) else { return };
    let (t, wall, hits) = env.check_bomb(act("BOMB E")).expect("a bomb laid");
    assert!(hits && !wall && t.credited.iter().any(|&(slot, _)| slot == 1), "{t:?}");
    let (t, _, hits) = env.check_bomb(act("BOMB W")).expect("a bomb laid");
    assert!(!hits && t.credited.is_empty(), "nothing west: {t:?}");
    exact(&mut env, |e| drop(e.check_bomb(act("BOMB E"))), "WAIT 8");

    // The same Darknut facing W, against the bomb laid facing E: parried, no HP (the blast still shoves it).
    let Some(mut env) = garden(&[(176, 125, FACING_W)]) else { return };
    let (t, _, hits) = env.check_bomb(act("BOMB E")).expect("a bomb laid");
    assert!(!hits && t.credited.is_empty(), "the parry: {t:?}");
}

#[test]
fn the_record_tells_a_hit_from_a_miss() {
    let Some(mut env) = garden(&[(176, 125, FACING_N)]) else { return };
    env.step(act("BOMB E")).unwrap();
    let ended = settle(&mut env);
    assert_eq!(ended.len(), 1);
    assert!(ended[0].hurt && ended[0].predicted && !ended[0].missed() && !ended[0].spoiled, "{:?}", ended[0]);

    let Some(mut env) = garden(&[(176, 125, FACING_N)]) else { return };
    env.step(act("BOMB W")).unwrap();
    let ended = settle(&mut env);
    assert!(ended[0].missed() && !ended[0].predicted && !ended[0].spoiled_by_swing, "{:?}", ended[0]);

    // The parried bomb hurt nothing: missed.
    let Some(mut env) = garden(&[(176, 125, FACING_W)]) else { return };
    env.step(act("BOMB E")).unwrap();
    assert!(settle(&mut env)[0].missed());
}

#[test]
fn a_swing_into_the_fuse_fails_the_spoil_check_and_the_record_names_it() {
    let Some(mut env) = garden(&[(176, 125, FACING_N)]) else { return };
    assert!(env.check_spoil(act("SWORD E")).is_none(), "no bomb live: no check");
    env.step(act("BOMB E")).unwrap();
    let laid = env.bomb_audit().live_bombs()[0].0;
    // To 12 frames or fewer of the fuse left (asm:Bomb_StateTimes: state $12 for $30 frames, `ObjTimer` counting
    // down): the sword's hit on frame 4 flashes the Darknut ($10 ticks, about 32 frames) through the blast's $18
    // frames, and the clock holds it in the blast (no shove away).
    let fuse = |env: &Env| (env.session().state().peek(0xAC + 0x10), env.session().state().peek(0x28 + 0x10));
    let mut waits = 0;
    while fuse(&env).0 == 0x12 && fuse(&env).1 > 12 {
        env.step(act("WAIT 4")).unwrap();
        waits += 1;
    }
    let (state, left) = fuse(&env);
    assert!(state == 0x12 && left >= 6, "the fuse: state ${state:02X}, {left} left");
    assert!(env.bomb_audit().live());
    let (fails, why, frames) = env.check_spoil(act("SWORD E")).expect("a bomb live");
    assert!(fails && why == "spoiled" && frames > 0, "{fails} {why} {frames}");
    let (fails, _, _) = env.check_spoil(act("SWORD W")).expect("a bomb live");
    assert!(!fails, "a swing away from the bomb's target");
    exact(
        &mut env,
        |e| {
            let _ = e.check_spoil(act("SWORD E"));
        },
        "WAIT 8",
    );

    // Played: the record says which step spoiled it.
    let swing = laid + 1 + waits;
    env.step(act("SWORD E")).unwrap();
    let ended = settle(&mut env);
    assert!(ended[0].spoiled && ended[0].spoiled_by_swing, "{:?}", ended[0]);
    assert_eq!(ended[0].spoilers, vec![swing]);
}

#[test]
fn a_bomb_at_the_route_wall_hits_and_a_second_one_there_misses() {
    let Some(nes) = open_core() else { return };
    let walls = zelda::wall_fights::route_walls(&DATA.map, "d3first");
    assert!(walls.contains(&(MapLocation::new(1, 0x53, false), Some(Direction::N))), "{walls:?}");
    assert!(walls.contains(&(MapLocation::new(9, 0x56, false), Some(Direction::W))), "{walls:?}");

    let mut env = env(nes, "stalfos-keese-gel", "d3first_1_53s_0");
    for slot in 1..=11u16 {
        zelda::Nes::poke(env.session_mut().nes_mut(), OBJ_TYPE + slot, 0);
    }
    // 32 px under the N wall's hotspot (0x78, 0x5D): BOMB N lands 16 px under it, in reach.
    env.session_mut().apply_ram(&[(Var::LinkX, 0x78), (Var::LinkY, 0x7D), (Var::LinkDirection, 8), (Var::Bombs, 4)]);
    let (_, wall, hits) = env.check_bomb(act("BOMB N")).expect("a bomb laid");
    assert!(wall && hits, "the route's wall in reach, no monster");
    env.step(act("BOMB N")).unwrap();
    for _ in 0..7 {
        env.step(act("WAIT 8")).unwrap();
    }
    env.step(act("BOMB N")).unwrap();
    let ended = settle(&mut env);
    assert_eq!(ended.len(), 2, "{ended:?}");
    assert!(ended[0].wall && !ended[0].missed(), "the first opened the wall: {:?}", ended[0]);
    assert!(!ended[1].wall && ended[1].missed(), "the second opened nothing: {:?}", ended[1]);
}

// --- 2.0.6.0: the bomb proximity and the swing-step charge (docs/bomb-proximity.md) ---

const OBJ_STATE: u16 = 0xAC;
const OBJ_TIMER: u16 = 0x28;
const BOMB: u16 = 0x10;
const ZOL: u8 = 0x13;
/// The sword's grade (`Var::Sword`): 1 the wooden sword.
const SWORD_GRADE: u16 = 0x657;

fn link_col(name: &str) -> usize {
    env::observation::feature_names().link.iter().position(|n| n == name).unwrap()
}

fn entity_col(name: &str) -> usize {
    env::observation::feature_names().entity.iter().position(|n| n == name).unwrap()
}

/// `docs/bomb-proximity.md` §2: `1 − (gx + gy) / 48` from the middles (a Darknut is 16 px wide).
fn proximity(nut: (u8, u8), bomb: (u8, u8)) -> f32 {
    let gap = |a: u8, b: u8| ((i32::from(a) - i32::from(b)).abs() - 23).max(0) as f32;
    (1.0 - (gap(nut.0, bomb.0) + gap(nut.1, bomb.1)) / 48.0).max(0.0)
}

/// The garden's three Darknuts against BOMB E laid from (160, 125): one on the bomb facing N (its side), one 36 px
/// east facing N, one under it facing W (against the bomb's direction: the parry, 0). The block shows the fusing
/// bomb where RAM holds it; WAIT by WAIT its fuse counts down by the step's frames, then the blast columns take over
/// and count down, then everything is 0. Every step the first Darknut's proximity is the formula's from where RAM
/// holds it and the bomb (the blast shoves it: asm:Shove_Begin).
#[test]
fn the_proximity_and_the_bomb_block_on_the_real_game() {
    let nuts = [(176, 125, FACING_N), (212, 125, FACING_N), (176, 141, FACING_W)];
    let Some(mut env) = garden(&nuts) else { return };
    let (live, frames, prox) = (link_col("bomb_fuse_live"), link_col("bomb_fuse_frames"), entity_col("bomb_proximity"));
    let (blast_live, blast_frames) = (link_col("bomb_blast_live"), link_col("bomb_blast_frames"));
    let peek = |env: &Env, addr: u16| env.session().state().peek(addr);
    let r = env.step(act("BOMB E")).unwrap();
    assert_eq!(peek(&env, OBJ_STATE + BOMB), 0x12, "the bomb fuses");
    let at = (peek(&env, OBJ_X + BOMB), peek(&env, OBJ_Y + BOMB));
    let link = (peek(&env, OBJ_X), peek(&env, OBJ_Y));
    assert_eq!(r.obs.link[live], 1.0);
    assert_eq!(r.obs.link[live + 1], (at.0 as f32 - link.0 as f32) / 255.0);
    assert_eq!(r.obs.link[live + 2], (at.1 as f32 - link.1 as f32) / 176.0);
    assert_eq!(r.obs.link[frames], f32::from(peek(&env, OBJ_TIMER + BOMB)) / 48.0);
    assert_eq!(r.obs.link[blast_live], 0.0);
    let want: Vec<f32> = nuts.iter().map(|&(x, y, _)| proximity((x, y), at)).collect();
    assert!(want[0] == 1.0 && want[1] > 0.0 && want[1] < 1.0, "{want:?} from {at:?}");
    let got: Vec<f32> = r.obs.entity_features[..3].iter().map(|f| f[prox]).collect();
    assert_eq!(got, [want[0], want[1], 0.0], "the third parries the bomb");

    let (mut fuse, mut blasted, mut emptied) = (r.obs.link[frames], false, false);
    for _ in 0..30 {
        let r = env.step(act("WAIT 4")).unwrap();
        let (state, timer) = (peek(&env, OBJ_STATE + BOMB), peek(&env, OBJ_TIMER + BOMB));
        let nut = (peek(&env, OBJ_X + 1), peek(&env, OBJ_Y + 1));
        let here = proximity(nut, (peek(&env, OBJ_X + BOMB), peek(&env, OBJ_Y + BOMB)));
        match state {
            0x12 => {
                assert!(approx_eq(r.obs.link[frames], fuse - r.info.frames as f32 / 48.0), "{fuse} {:?}", r.info.frames);
                fuse = r.obs.link[frames];
                assert_eq!(r.obs.entity_features[0][prox], here, "the fuse: {nut:?}");
            }
            0x13 => {
                blasted = true;
                assert_eq!((r.obs.link[live], r.obs.link[blast_live]), (0.0, 1.0));
                assert_eq!(r.obs.link[blast_frames], f32::from(timer - 1) / 23.0);
                assert!(here > 0.0 && r.obs.entity_features[0][prox] == here, "the blast: {nut:?} {here}");
            }
            _ => {
                emptied = true;
                assert_eq!(r.obs.link[live..live + 8], [0.0; 8], "no live bomb: the empty block");
                assert!(r.obs.entity_features.iter().all(|f| f[prox] == 0.0));
                break;
            }
        }
    }
    assert!(blasted && emptied);
}

fn approx_eq(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-6
}

/// The bomb's own reward terms (`penalty-unlanded-credit`, `penalty-bomb-spoiled`) of one step.
fn bomb_terms(rewards: &[(&'static str, f64)]) -> f64 {
    rewards.iter().filter(|(n, _)| matches!(*n, "penalty-unlanded-credit" | "penalty-bomb-spoiled")).map(|(_, v)| v).sum()
}

/// One play's bomb charge: on the swing step, on the steps after it, the bomb's record, whether the target (slot 1)
/// stood inside the bomb's blast box at the swing step's start, and whether the swing step took HP from it.
struct Play {
    swing: f64,
    later: f64,
    end: BombEnd,
    inside: bool,
    touched: bool,
}

/// A garden play: one monster of type `kind` in slot 1 at `at` (x, y, facing), the clock on or off; Link at (160, 125)
/// lays `bomb`, plays `walk` (none: ""), WAITs 4 until `left` frames or fewer of the fuse are left, swings `swing`,
/// then WAITs 8 to the bomb's end.
#[derive(Clone, Copy)]
struct Scene {
    kind: u8,
    at: (u8, u8, u8),
    clock: bool,
    bomb: &'static str,
    walk: &'static str,
    left: u8,
    swing: &'static str,
}

/// The garden's Darknut on the bomb laid E, its side to the blast, held by the clock: the target inside the box.
fn on_the_bomb(kind: u8, left: u8) -> Scene {
    Scene { kind, at: (176, 125, FACING_N), clock: true, bomb: "BOMB E", walk: "", left, swing: "SWORD E" }
}

/// The scene's monster, clock, hearts and sword on a garden env.
fn dress(env: &mut Env, scene: &Scene) {
    if scene.kind != BLUE_DARKNUT {
        zelda::Nes::poke(env.session_mut().nes_mut(), OBJ_TYPE + 1, scene.kind);
        zelda::Nes::poke(env.session_mut().nes_mut(), OBJ_HP + 1, if scene.kind == ZOL { 0x20 } else { 0x80 });
    }
    zelda::Nes::poke(env.session_mut().nes_mut(), INV_CLOCK, u8::from(scene.clock));
    // Below full hearts (15.5 of 16, so a monster's touches don't end the play): SWORD swings the blade alone (no
    // beam to look ahead); the wooden sword splits a Zol.
    let sword = if scene.kind == ZOL { 1 } else { env.session().state().peek(SWORD_GRADE) };
    env.session_mut().apply_ram(&[(Var::HeartsAndContainers, 0xFE), (Var::PartialHearts, 0x80), (Var::Sword, sword)]);
}

/// One garden scene played to its swing (not taken): the env, None when the bomb is no longer in its fuse there.
fn at_the_swing(scene: &Scene) -> Option<Env> {
    let mut env = garden_with(&[scene.at], false)?;
    dress(&mut env, scene);
    env.step(act(scene.bomb)).unwrap();
    if !scene.walk.is_empty() {
        env.step(act(scene.walk)).unwrap();
    }
    let peek = |env: &Env, addr: u16| env.session().state().peek(addr);
    let slot = [0x10u16, 0x11].into_iter().find(|&s| peek(&env, OBJ_STATE + s) == 0x12)?;
    while peek(&env, OBJ_STATE + slot) == 0x12 && peek(&env, OBJ_TIMER + slot) > scene.left {
        env.step(act("WAIT 4")).unwrap();
    }
    (peek(&env, OBJ_STATE + slot) == 0x12).then_some(env)
}

/// One garden scene played twice in lockstep, in training (the swing step judged, `Change::relook`) and with bombs
/// alone looked ahead (`skip_look_ahead`: no relook, the settlement charges). After every step the two machines,
/// observations and frame counts are the same: the relook leaves nothing behind.
fn lockstep(scene: &Scene) -> Option<[Play; 2]> {
    let nuts = [scene.at];
    let mut envs = [garden_with(&nuts, false)?, garden_with(&nuts, true)?];
    for env in &mut envs {
        dress(env, scene);
    }
    let step = |envs: &mut [Env; 2], action: &str| -> [f64; 2] {
        let [a, b] = envs;
        let (ra, rb) = (a.step(act(action)).unwrap(), b.step(act(action)).unwrap());
        assert_eq!(*zelda::Nes::ram(a.session().nes()), *zelda::Nes::ram(b.session().nes()), "{action}: the machines");
        assert_eq!((ra.obs, ra.info.total_frames), (rb.obs, rb.info.total_frames), "{action}: what the step saw");
        [bomb_terms(&ra.info.rewards), bomb_terms(&rb.info.rewards)]
    };
    step(&mut envs, scene.bomb);
    if !scene.walk.is_empty() {
        step(&mut envs, scene.walk);
    }
    let peek = |env: &Env, addr: u16| env.session().state().peek(addr);
    let slot = [0x10u16, 0x11].into_iter().find(|&s| peek(&envs[0], OBJ_STATE + s) == 0x12)?;
    while peek(&envs[0], OBJ_STATE + slot) == 0x12 && peek(&envs[0], OBJ_TIMER + slot) > scene.left {
        step(&mut envs, "WAIT 4");
    }
    if peek(&envs[0], OBJ_STATE + slot) != 0x12 {
        return None;
    }
    let (tx, ty) = (i32::from(peek(&envs[0], OBJ_X + 1)), i32::from(peek(&envs[0], OBJ_Y + 1)));
    let (bx, by) = (i32::from(peek(&envs[0], OBJ_X + slot)), i32::from(peek(&envs[0], OBJ_Y + slot)));
    let inside = (tx - bx).abs() < 0x18 && (ty - by).abs() < 0x18;
    let hp = peek(&envs[0], OBJ_HP + 1);
    let swing = step(&mut envs, scene.swing);
    let touched = peek(&envs[0], OBJ_HP + 1) < hp;
    let mut later = [0.0; 2];
    for _ in 0..30 {
        if envs[0].bomb_audit().pending().is_empty() {
            break;
        }
        let [x, y] = step(&mut envs, "WAIT 8");
        (later[0], later[1]) = (later[0] + x, later[1] + y);
    }
    let play = |i: usize| {
        let ended = envs[i].bomb_audit().ended.clone();
        assert_eq!(ended.len(), 1, "{ended:?}");
        Play { swing: swing[i], later: later[i], end: ended[0].clone(), inside, touched }
    };
    Some([play(0), play(1)])
}

/// The owner's decision 4 (Dec 19): a swing that spoils the bomb is charged on its own step and the settlement charges
/// nothing again; a swing whose flash ends before the blast is charged nothing and the bomb lands. Each swing's
/// verdict on its step is the bomb's end, and each play's bomb charge in all is the one the settlement makes when no
/// swing step judges (`skip_look_ahead`).
#[test]
fn a_spoiling_swing_is_charged_on_its_step_and_the_settlement_not_again() {
    if open_core().is_none() {
        return;
    }
    let (mut spoils, mut lands) = (0, 0);
    for left in [44, 36, 28, 20, 12, 8] {
        let [judged, settled] = lockstep(&on_the_bomb(BLUE_DARKNUT, left)).unwrap();
        let (swing, later, end) = (judged.swing, judged.later, &judged.end);
        assert_eq!((end.spoiled, end.hurt), (settled.end.spoiled, settled.end.hurt), "{left} left: the same play");
        assert_eq!(settled.swing, 0.0, "{left} left: no relook, nothing on the swing");
        assert!((swing + later - settled.later).abs() < 1e-9, "{left} left: {swing} + {later} against {}", settled.later);
        if end.spoiled {
            spoils += 1;
            assert!(end.spoiled_by_swing, "{end:?}");
            assert!(swing < -0.25 && later == 0.0, "{left} left: charged on the swing {swing}, then {later}");
        } else {
            lands += 1;
            assert!(end.hurt && swing == 0.0 && later == 0.0, "{left} left: {swing} {later} {end:?}");
            assert!(judged.touched, "{left} left: struck (the relook ran) and still caught");
        }
    }
    // Measured: the swing 44 frames before the blast flashes the Darknut for about 32: the bomb lands; every later one
    // spoils it.
    assert!(spoils > 0 && lands > 0, "{spoils} spoiling swings, {lands} early swings the bomb survived");
}

/// A Zol the wooden sword splits in the fuse (asm:Zol_CheckCollisions: damage `$10` splits it): its slot may hold a
/// child Gel when the blast comes, which is no hit on the Zol. The split leaves the bomb nothing pending, so the
/// ledger settles it on the splitting step in training and out of it alike: the whole charge lands on the swing.
#[test]
fn a_swing_that_splits_the_bombs_zol_is_charged_on_its_step() {
    if open_core().is_none() {
        return;
    }
    let [judged, settled] = lockstep(&on_the_bomb(ZOL, 20)).unwrap();
    assert!(judged.end.spoiled && judged.end.spoiled_by_swing, "{:?}", judged.end);
    assert!(judged.swing < -0.25 && judged.later == 0.0, "{} then {}", judged.swing, judged.later);
    assert_eq!((judged.swing, judged.later), (settled.swing, settled.later), "{:?}", settled.end);
}

const STALFOS: u8 = 0x2A;
const RED_DARKNUT: u8 = 0x0B;

/// The lead, Dec 20 (spoil-net: a target still walking into the box was charged only at the settlement): a Stalfos
/// east of Link walking W toward the bomb Link laid W, outside its box when Link's swing E strikes it, inside the
/// bomb's catch: the same play with a WAIT for the swing ends with the blast catching it, nothing charged. The swing
/// that spoils it is charged on its own step and the settlement charges nothing again; the bomb's whole charge equals
/// the settlement-only play's.
#[test]
fn an_approaching_target_spoiled_by_a_swing_is_charged_on_the_swing() {
    if open_core().is_none() {
        return;
    }
    for left in [36, 20] {
        let at = (192, 125, FACING_W);
        let swing = Scene { kind: STALFOS, at, clock: false, bomb: "BOMB W", walk: "", left, swing: "SWORD E" };
        let [control, _] = lockstep(&Scene { swing: "WAIT 8", ..swing }).unwrap();
        assert!(control.end.hurt && !control.end.spoiled, "{left} left: without the swing the bomb catches it");
        assert_eq!((control.swing, control.later), (0.0, 0.0), "{left} left: and nothing is charged");
        let [judged, settled] = lockstep(&swing).unwrap();
        let end = &judged.end;
        assert!(judged.touched && !judged.inside, "{left} left: struck outside the box");
        assert!(end.spoiled && end.spoiled_by_swing && !end.hurt, "{left} left: {end:?}");
        assert!(judged.swing < 0.0 && judged.later == 0.0, "{left} left: {} then {}", judged.swing, judged.later);
        assert_eq!(settled.swing, 0.0, "{left} left: settlement-only play charges at the end");
        assert!((judged.swing - settled.later).abs() < 1e-9, "{left} left: {} against {}", judged.swing, settled.later);
    }
}

/// A swing that does not change what the bomb catches is never charged. Struck and still caught: the Darknut on the
/// bomb, struck 44 frames before the blast, flashes out in time (`a_spoiling_swing_is_charged_on_its_step_...`: the
/// relook runs, finds it hurt, charges nothing). Approaching and untouched: a red Darknut walking W toward Link takes
/// the swing E on its shield, no damage, no touch (asm:Damage_ParryOrShove), so no relook; the blast still catches it.
/// (No garden scene was found where a swing strikes an approaching target and the bomb still catches it: the strike's
/// shove carries it out along the swing.) Nothing on the swing, nothing at the end, as in settlement-only play.
#[test]
fn a_swing_that_leaves_the_bombs_catch_alone_is_never_charged() {
    if open_core().is_none() {
        return;
    }
    let at = (192, 125, FACING_W);
    let parried = Scene { kind: RED_DARKNUT, at, clock: false, bomb: "BOMB W", walk: "", left: 28, swing: "SWORD E" };
    let [judged, settled] = lockstep(&parried).unwrap();
    assert!(!judged.touched && !judged.inside, "approaching, untouched: {:?}", judged.end);
    assert!(judged.end.predicted && judged.end.hurt && !judged.end.spoiled, "{:?}", judged.end);
    assert_eq!((judged.swing, judged.later, settled.swing, settled.later), (0.0, 0.0, 0.0, 0.0), "{:?}", judged.end);
}

/// The lead, Dec 20 (the box's review, finding 1: "fix it properly"): a swing on a target the bomb would have missed
/// anyway is no spoil of the swing's. A blue Darknut N of the bomb laid E, Link walking N 16 after laying it: with no
/// swing (the same play with a WAIT) the blast misses it. Link's swing E strikes it outside the box: the bomb played
/// with no swing from the swing step's start (`unswung_catches`) misses it too, so the swing step is charged nothing
/// and the settlement charges the bomb, the same total as settlement-only play. (The bomb's record still names the
/// swing, `spoiled_by_swing`: an unlanded target a swing touched.)
#[test]
fn a_swing_on_a_target_the_bomb_misses_anyway_is_left_to_the_settlement() {
    if open_core().is_none() {
        return;
    }
    let at = (176, 93, FACING_N);
    let (bomb, walk) = ("BOMB E", "MOVE N 16");
    let swing = Scene { kind: BLUE_DARKNUT, at, clock: false, bomb, walk, left: 24, swing: "SWORD E" };
    let [control, _] = lockstep(&Scene { swing: "WAIT 8", ..swing }).unwrap();
    let end = &control.end;
    assert!(end.predicted && end.spoiled && !end.hurt, "with no swing it misses: {end:?}");
    assert!(!end.cut_short && control.later < -0.25, "{end:?}");
    let [judged, settled] = lockstep(&swing).unwrap();
    assert!(judged.touched && !judged.inside, "struck outside the box: {:?}", judged.end);
    assert!(judged.end.spoiled && !judged.end.cut_short, "{:?}", judged.end);
    assert_eq!(judged.swing, 0.0, "nothing on the swing");
    assert!(judged.later < -0.25, "the settlement charges it: {}", judged.later);
    assert_eq!((judged.swing, judged.later), (settled.swing, settled.later), "as settlement-only play");
}

// --- The spoil aid, a teacher aid (docs/spoil-aid.md; the lead, Dec 22) ---

/// `spoil_aid_actions()`' bits: SWORD N, S, W, E are 0-3.
const SWORD_W: u32 = 1 << 2;
const SWORD_E: u32 = 1 << 3;

/// The Darknut held on the bomb by the clock, struck 28 frames before the blast, flashes through it: the aid vetoes
/// SWORD E and nothing that misses it, and leaves the machine as it found it.
#[test]
fn the_spoil_aid_vetoes_a_swing_that_spoils_the_bomb() {
    let Some(mut env) = garden(&[(176, 125, FACING_N)]) else { return };
    assert_eq!(env.spoil_vetoes(), None, "no bomb live: nothing judged");
    let mut env = at_the_swing(&on_the_bomb(BLUE_DARKNUT, 28)).unwrap();
    let v = env.spoil_vetoes().expect("a weapon bomb live and swings offered");
    assert!(v.judged & SWORD_E != 0 && v.vetoed & SWORD_E != 0 && v.frames > 0, "{v:?}");
    assert_eq!(v.vetoed & SWORD_W, 0, "a swing away from the target: {v:?}");
    assert_eq!(v.vetoed & !v.judged, 0, "only what was judged: {v:?}");
    exact(
        &mut env,
        |e| {
            let _ = e.spoil_vetoes();
        },
        "WAIT 8",
    );
}

/// At every decision of the fuse where SWORD E is offered, the aid's verdict is what the swing does when played: the
/// Darknut held on the bomb, struck early, flashes out before the blast and is caught (no veto); struck later it
/// flashes through it (vetoed). And a swing that kills the target itself (the bomb then hurts nothing, which
/// `check_spoil` calls "missed") is not vetoed.
#[test]
fn the_spoil_aid_leaves_a_swing_that_kills_or_that_the_catch_survives() {
    if open_core().is_none() {
        return;
    }
    let mut env = at_the_swing(&on_the_bomb(BLUE_DARKNUT, 48)).unwrap();
    let fusing = |env: &Env| env.session().state().peek(OBJ_STATE + BOMB) == 0x12;
    let (mut survives, mut spoils) = (0, 0);
    while fusing(&env) {
        if let Some(v) = env.spoil_vetoes().filter(|v| v.judged & SWORD_E != 0) {
            let saved = env.save();
            env.step(act("SWORD E")).unwrap();
            let end = settle(&mut env)[0].clone();
            env.load(&saved);
            let vetoed = v.vetoed & SWORD_E != 0;
            assert_eq!(vetoed, end.spoiled_by_swing, "the verdict is the play's: {v:?} {end:?}");
            assert_eq!(vetoed, !end.hurt, "{v:?} {end:?}");
            (survives, spoils) = if vetoed { (survives, spoils + 1) } else { (survives + 1, spoils) };
        }
        env.step(act("WAIT 4")).unwrap();
    }
    assert!(survives > 0 && spoils > 0, "both outcomes seen: {survives} survived, {spoils} spoiled");

    let mut kill = at_the_swing(&on_the_bomb(BLUE_DARKNUT, 28)).unwrap();
    zelda::Nes::poke(kill.session_mut().nes_mut(), OBJ_HP + 1, 0x08);
    let v = kill.spoil_vetoes().expect("a weapon bomb live");
    assert!(v.judged & SWORD_E != 0 && v.vetoed & SWORD_E == 0, "a kill is no spoil: {v:?}");
    let (fails, why, _) = kill.check_spoil(act("SWORD E")).expect("a bomb live");
    assert!(fails && why == "missed", "the demonstrations' check does fail it: {fails} {why}");
    kill.step(act("SWORD E")).unwrap();
    let end = &settle(&mut kill)[0];
    assert!(!end.spoiled && !end.hurt, "killed first: {end:?}");
}

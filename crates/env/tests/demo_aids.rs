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
    let path = common::repo().join(format!("specialists/d3first/{family}.yaml"));
    let mut config = SpecialistConfig::from_file(&path, Some(&DATA.map)).unwrap();
    config.ram_randomization = RamRandomization::default();
    let opts = EnvOptions { start_state: Some(start.to_owned()), lenient_actions: true, ..Default::default() };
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
    let mut env = env(open_core()?, "darknut", "d3first_5_05e_0");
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

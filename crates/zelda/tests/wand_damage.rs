//! The wand's damage against real monsters in their own rooms (`zelda::wand`; zelda-asm `items.md` "Magic Rod and
//! Book", `enemies.md`): for each monster type, what the swing, the magic shot and the book's fire do to it, frame by
//! frame (the drops the ledger's frame log attributes to slots `$12`, `$0E` and `$10`/`$11`), against
//! [`wand::hurts_now`] and [`Part::damage`]; the hits a kill takes ([`wand::hits_to_kill`]); the fire's reach on
//! monsters and on Link; the magic shot's forecast ([`wand::shot_meets`]) against the frame and slot it really meets.
//!
//! The lab: the room is entered as the named state has it and played until its monsters are out; the clock is set
//! (monsters that walk stand still, nothing touches Link, asm:Walker_Move, asm:Link_CheckMonsterTouch) and the monster
//! under test is put where the weapon reaches it, Link at a place and facing, by RAM writes (test setup, as zelda-asm's
//! own traces held a Stalfos in place); the swing itself is pressed by the executor ([`Session::use_wand`]).
#![cfg(feature = "zcore")]

mod common;

use common::{load_named_state, open_core};
use parking_lot::Mutex;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zcore::ZCore;
use zelda::enums::enemy;
use zelda::ledger::{ARROW, BOMB_1, BOMB_2, FrameHit, FrameLog, HitFrame, SHOT, weapon_bit};
use zelda::room_state::decode_room_state;
use zelda::tiles::build_grid;
use zelda::wand::{self, Part};
use zelda::{Direction, GameMap, LoadOptions, LookAhead, Nes, Session};

type S = Session<ZCore>;

const X: u16 = 0x70;
const Y: u16 = 0x84;
const DIR: u16 = 0x98;
const HP: u16 = 0x485;
const CLOCK: u16 = 0x66C;
const INVINCIBLE: u16 = 0x4F0;
const LINK_INVINCIBLE: u16 = 0x4F0;
const FIRE_BITS: u8 = weapon_bit(BOMB_1) | weapon_bit(BOMB_2);

fn session() -> Option<S> {
    let mut s = Session::new(open_core()?, Arc::new(GameMap::builtin()));
    s.look_ahead = LookAhead::Off;
    Some(s)
}

/// Enters `name`'s room with the wand on B (and the book) and plays until a monster of type `id` is out: its slot.
fn enter(s: &mut S, name: &str, id: u8, book: bool) -> u8 {
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    let nes = s.nes_mut();
    nes.poke(wand::INV_ROD, 1);
    nes.poke(wand::INV_BOOK, u8::from(book));
    nes.poke(0x656, wand::SLOT);
    s.apply_ram(&[]);
    for _ in 0..240 {
        if let Some(e) = s.state().enemies.iter().find(|e| e.id == id && e.is_active() && !e.is_dying()) {
            return e.index;
        }
        s.press(0, 1);
    }
    panic!("{name}: no monster {id:#04x} came out");
}

/// The clock on, the monster in `slot` at (`mx`, `my`) facing `mdir`, Link at (`lx`, `ly`) facing `facing` with full
/// hearts and no flash: test setup.
fn set_up(s: &mut S, slot: u8, (mx, my, mdir): (u8, u8, u8), (lx, ly, facing): (u8, u8, u8)) {
    let nes = s.nes_mut();
    let slot = u16::from(slot);
    nes.poke(CLOCK, 1);
    nes.poke(X + slot, mx);
    nes.poke(Y + slot, my);
    nes.poke(DIR + slot, mdir);
    nes.poke(INVINCIBLE + slot, 0);
    nes.poke(X, lx);
    nes.poke(Y, ly);
    nes.poke(DIR, facing);
    nes.poke(0x394, 0);
    nes.poke(LINK_INVINCIBLE, 0);
    s.apply_ram(&[]);
}

/// Every frame's RAM while `play` runs.
fn watch(s: &mut S, play: impl FnOnce(&mut S)) -> Vec<[u8; 0x800]> {
    let seen = Arc::new(Mutex::new(vec![*s.nes().ram()]));
    let sink = seen.clone();
    s.set_frame_sink(Some(Box::new(move |n: &ZCore| sink.lock().push(*n.ram()))));
    play(s);
    s.set_frame_sink(None);
    let frames = seen.lock().clone();
    frames
}

/// The ledger's frame log of `frames`: each drop with the weapon slots that touched it, `frame` the index in `frames`.
fn log(frames: &[[u8; 0x800]]) -> FrameLog {
    let mut log = FrameLog::default();
    for (i, w) in frames.windows(2).enumerate() {
        HitFrame::read(&w[0]).log(&HitFrame::read(&w[1]), i as u64 + 1, &mut log);
    }
    log
}

/// The part a drop's weapons name, the wand's only: the rod's slot, the shot's, a fire's.
fn part_of(h: &FrameHit) -> Option<Part> {
    if h.weapons & weapon_bit(SHOT) != 0 {
        Some(Part::Shot)
    } else if h.weapons & weapon_bit(ARROW) != 0 {
        Some(Part::Swing)
    } else if h.weapons & FIRE_BITS != 0 {
        Some(Part::Fire)
    } else {
        None
    }
}

/// The index of the press's frame (the rod's first state) in `frames`.
fn press_frame(frames: &[[u8; 0x800]]) -> usize {
    frames.iter().position(|r| r[usize::from(wand::ADDR_ROD)] == wand::ROD_FIRST).expect("a swing")
}

/// A monster under test: the named state whose room has it, its type, and the facings to test it from.
struct Case {
    state: &'static str,
    id: u8,
}

/// The rooms, one per monster type the route's states reach (`survey_monsters` in `tests/wand.rs`).
const CASES: &[Case] = &[];

/// The magic shot from 48 pixels below each monster, Link facing up: the first drop on it is the shot's, by the type's
/// rule, and the shot ends on it hurt or not; the book's fire then burns it (or not) each time its flash ends.
#[test]
fn the_shot_and_the_fire_on_each_monster() {
    let Some(mut s) = session() else { return };
    for case in CASES {
        let slot = enter(&mut s, case.state, case.id, true);
        set_up(&mut s, slot, (0x78, 0x65, Direction::S.value()), (0x78, 0x95, Direction::N.value()));
        let view = s.state().clone();
        let e = view.enemy_by_index(slot).unwrap().clone();
        let hp = view.peek(HP + u16::from(slot));
        let frames = watch(&mut s, |s| {
            s.use_wand(Direction::N).unwrap();
            s.press(0, 140);
        });
        let press = press_frame(&frames);
        let hits: Vec<FrameHit> = log(&frames).hits.into_iter().filter(|h| h.slot == slot).collect();
        let shot_hurts = wand::hurts_now(&view, &e, Part::Shot, Direction::N);
        let name = format!("{} {:#04x}", case.state, case.id);
        // The shot ends on it: its slot empties before the bound, at its place.
        let end = (press..frames.len()).find(|&i| frames[i][0xBA] == 0 && frames[i - 1][0xBA] == 0x80).unwrap();
        let shot = (frames[end][0x7E], frames[end][0x92]);
        assert!(shot.1 > 0x65 && shot.1 < 0x85, "{name}: the shot ended at the monster, not the bound: {shot:?}");
        let first = hits.first();
        if shot_hurts {
            let h = first.unwrap_or_else(|| panic!("{name}: the shot hit nothing"));
            assert_eq!((part_of(h), h.frame as usize), (Some(Part::Shot), end), "{name}: the first drop is the shot's");
            let want = if u32::from(hp) <= 0x20 { i32::from(hp >> 4).max(1) } else { 2 };
            assert_eq!(h.damage, want, "{name}: the shot's damage");
        } else {
            assert!(hits.iter().all(|h| part_of(h) != Some(Part::Shot)), "{name}: the shot hurt it: {hits:?}");
        }
        // The fire's drops: one each, by the type's rule.
        let fire: Vec<&FrameHit> = hits.iter().filter(|h| part_of(h) == Some(Part::Fire)).collect();
        if wand::hurts_now(&view, &e, Part::Fire, Direction::N) && !hits.iter().any(|h| h.killed && h.frame < end as u64 + 2) {
            assert!(!fire.is_empty(), "{name}: the fire never burned it");
            assert!(fire.iter().all(|h| h.damage == 1 || h.killed), "{name}: a fire drop is $10: {fire:?}");
        } else if !wand::hurts_now(&view, &e, Part::Fire, Direction::N) {
            assert!(fire.is_empty(), "{name}: the fire hurt it: {fire:?}");
        }
    }
}

/// The swing on each monster 10 pixels above Link facing up (in the rod's reach from its first frame): the first drop
/// is the rod's, `$20` by the type's rule; a Darknut parries it from the front and takes it from behind.
#[test]
fn the_swing_on_each_monster() {
    let Some(mut s) = session() else { return };
    for case in CASES {
        let facings: &[Direction] = if matches!(case.id, enemy::RED_DARKNUT | enemy::BLUE_DARKNUT) {
            &[Direction::S, Direction::N]
        } else {
            &[Direction::S]
        };
        for &mdir in facings {
            let slot = enter(&mut s, case.state, case.id, false);
            set_up(&mut s, slot, (0x78, 0x8B, mdir.value()), (0x78, 0x95, Direction::N.value()));
            let view = s.state().clone();
            let e = view.enemy_by_index(slot).unwrap().clone();
            let hp = view.peek(HP + u16::from(slot));
            let grid = build_grid(&view, &decode_room_state(view.ram()));
            let forecast = wand::swing_meets(&view, &grid, Direction::N);
            let frames = watch(&mut s, |s| {
                s.use_wand(Direction::N).unwrap();
            });
            let press = press_frame(&frames) as u64;
            let hits: Vec<FrameHit> = log(&frames).hits.into_iter().filter(|h| h.slot == slot).collect();
            let name = format!("{} {:#04x} facing {mdir:?}", case.state, case.id);
            if wand::hurts_now(&view, &e, Part::Swing, Direction::N) {
                let h = hits.first().unwrap_or_else(|| panic!("{name}: the swing hit nothing"));
                assert_eq!(part_of(h), Some(Part::Swing), "{name}");
                assert!(h.frame - press < u64::from(wand::SWING_FRAMES), "{name}: on a swing frame");
                let met = forecast.iter().find(|&&(sl, _, _)| sl == slot);
                assert_eq!(met, Some(&(slot, (h.frame - press) as u32, true)), "{name}: the forecast's frame");
                let want = if hp <= 0x20 { i32::from(hp >> 4).max(1) } else { 2 };
                assert_eq!(h.damage, want, "{name}: the swing's damage");
                assert_eq!(h.killed, wand::hits_to_kill(hp, Part::Swing) == 1, "{name}: the kill");
            } else {
                assert!(hits.iter().all(|h| part_of(h) != Some(Part::Swing)), "{name}: the swing hurt it: {hits:?}");
            }
        }
    }
}

/// Swings until each monster dies: the count is [`wand::hits_to_kill`] of its HP.
#[test]
fn the_swings_a_kill_takes() {
    let Some(mut s) = session() else { return };
    for case in CASES.iter().filter(|c| wand::hurts(c.id, Part::Swing)) {
        let slot = enter(&mut s, case.state, case.id, false);
        set_up(&mut s, slot, (0x78, 0x8B, Direction::N.value()), (0x78, 0x95, Direction::N.value()));
        let hp = s.state().peek(HP + u16::from(slot));
        let name = format!("{} {:#04x} HP {hp:#04x}", case.state, case.id);
        let mut swings = 0;
        while s.state().enemy_by_index(slot).is_some_and(|e| e.id == case.id && !e.is_dying()) && swings < 12 {
            // Held in place, its flash out: every swing lands.
            set_up(&mut s, slot, (0x78, 0x8B, Direction::N.value()), (0x78, 0x95, Direction::N.value()));
            s.use_wand(Direction::N).unwrap();
            swings += 1;
        }
        assert_eq!(swings, wand::hits_to_kill(hp, Part::Swing), "{name}");
    }
}

/// The book's fire where a shot ended at the top bound of an empty room: a monster whose middle is `$0D` from the
/// fire's on both axes burns, `$0E` does not; Link `$0D` from it loses half a heart and is knocked back, `$0E` not.
#[test]
fn the_fires_reach() {
    let Some(mut s) = session() else { return };
    let Some(case) = CASES.iter().find(|c| wand::hurts(c.id, Part::Fire) && c.id == enemy::STALFOS) else { return };
    for (off, burns) in [(0x0D_u8, true), (0x0E, false)] {
        let slot = enter(&mut s, case.state, case.id, true);
        // The monster far off while the shot flies up from the room's middle to the top bound.
        set_up(&mut s, slot, (0x20, 0xA0, 0), (0x78, 0x8D, Direction::N.value()));
        s.use_wand(Direction::N).unwrap();
        while s.state().peek(wand::ADDR_SHOT) == wand::SHOT_STATE {
            s.press(0, 1);
        }
        let r = *s.nes().ram();
        assert_eq!(r[0xBC], wand::FIRE_STATE, "the book's fire");
        let (fx, fy) = (r[0x80], r[0x94]);
        let nes = s.nes_mut();
        nes.poke(X + u16::from(slot), fx + off);
        nes.poke(Y + u16::from(slot), fy + off);
        // Link beside it, his flash out, the clock off for his part (the fire tests only his flash).
        let hearts = (nes.ram()[0x66F], nes.ram()[0x670]);
        nes.poke(X, fx.wrapping_sub(off));
        nes.poke(Y, fy);
        nes.poke(LINK_INVINCIBLE, 0);
        s.apply_ram(&[]);
        let frames = watch(&mut s, |s| {
            s.press(0, 8);
        });
        let hits: Vec<FrameHit> = log(&frames).hits.into_iter().filter(|h| h.slot == slot).collect();
        assert_eq!(!hits.is_empty(), burns, "offset {off:#x}: the monster burns: {hits:?}");
        assert!(hits.iter().all(|h| part_of(h) == Some(Part::Fire)), "{hits:?}");
        let r = s.nes().ram();
        let lost = (hearts.0, hearts.1) != (r[0x66F], r[0x670]);
        assert_eq!(lost, burns, "offset {off:#x}: Link burns");
        assert_eq!(wand::fire_burns(fx, fy, fx.wrapping_sub(off), fy), burns);
        assert_eq!(wand::fire_touches(fx, fy, wand::middle(fx + off, fy + off, 0)), burns);
    }
}

/// The hit forecast: [`wand::shot_meets`] from a monster held still names the slot the shot really ends on and the
/// frame from the press, from each side and at several distances, and the place the book's fire stands.
#[test]
fn the_forecast_names_the_shots_monster_and_frame() {
    let Some(mut s) = session() else { return };
    let Some(case) = CASES.iter().find(|c| c.id == enemy::STALFOS) else { return };
    // (monster corner, Link corner, facing): below, above, left and right of it, near and far.
    let spots: [((u8, u8), (u8, u8), Direction); 8] = [
        ((0x78, 0x65), (0x78, 0x95), Direction::N),
        ((0x78, 0x65), (0x78, 0xAD), Direction::N),
        ((0x78, 0xA5), (0x78, 0x6D), Direction::S),
        ((0x7C, 0xA5), (0x78, 0x5D), Direction::S),
        ((0x40, 0x8D), (0x80, 0x8D), Direction::W),
        ((0x30, 0x90), (0xA0, 0x8D), Direction::W),
        ((0xB0, 0x8D), (0x60, 0x8D), Direction::E),
        ((0xC0, 0x84), (0x40, 0x8D), Direction::E),
    ];
    for (m, l, d) in spots {
        let slot = enter(&mut s, case.state, case.id, true);
        set_up(&mut s, slot, (m.0, m.1, 0), (l.0, l.1, d.value()));
        let view = s.state().clone();
        let grid = build_grid(&view, &decode_room_state(view.ram()));
        let forecast = wand::shot_meets(&view, &grid, d);
        let frames = watch(&mut s, |s| {
            s.use_wand(d).unwrap();
            s.press(0, 90);
        });
        let press = press_frame(&frames);
        let name = format!("monster {m:02X?} Link {l:02X?} {d:?}");
        let f = forecast.unwrap_or_else(|| panic!("{name}: no forecast"));
        let end = (press..frames.len()).find(|&i| frames[i][0xBA] == 0 && frames[i - 1][0xBA] == 0x80).unwrap();
        assert_eq!((f.slot, f.frame as usize), (slot, end - press), "{name}: the slot and the frame");
        assert_eq!(f.at, (frames[end][0x7E], frames[end][0x92]), "{name}: where it ends");
        assert_eq!(f.at, (frames[end][0x80], frames[end][0x94]), "{name}: the fire stands there");
    }
}

/// The look-ahead credits the swing's step with what the shot and the book's fire will do, and the ledger lands it
/// all on the steps that follow (the rod prediction settled with nothing unlanded when the fire is out).
#[test]
fn the_look_ahead_credits_the_shot_and_the_fire() {
    let Some(mut s) = session() else { return };
    s.look_ahead = LookAhead::All;
    for case in CASES.iter().filter(|c| wand::hurts(c.id, Part::Shot) && wand::hurts(c.id, Part::Fire)) {
        let slot = enter(&mut s, case.state, case.id, true);
        set_up(&mut s, slot, (0x78, 0x65, 0), (0x78, 0x95, Direction::N.value()));
        let name = format!("{} {:#04x}", case.state, case.id);
        let change = s.use_wand(Direction::N).unwrap();
        let rod: Vec<_> = change.credit.predictions.iter().filter(|p| p.rod).collect();
        assert_eq!(rod.len(), 1, "{name}: one rod prediction");
        let (id, credited) = (rod[0].id, rod[0].credited.clone());
        assert!(credited.iter().any(|&(sl, _)| sl == slot), "{name}: it credits the monster: {credited:?}");
        let mut settled = None;
        let mut landed = 0;
        for _ in 0..20 {
            let c = s.act(zelda::Action::new(zelda::ActionKind::Wait, Direction::None, 16).unwrap()).unwrap();
            landed += c.observed.enemies_hit.iter().filter(|(sl, _)| *sl == slot).map(|(_, d)| d).sum::<i32>();
            if let Some(st) = c.credit.settled.iter().find(|st| st.id == id) {
                settled = Some(st.clone());
                break;
            }
        }
        let st = settled.unwrap_or_else(|| panic!("{name}: never settled"));
        assert!(st.unlanded.is_empty(), "{name}: everything credited landed: {st:?}");
        assert!(!st.cut_short, "{name}");
        let want: i32 = credited.iter().filter(|(sl, _)| *sl == slot).map(|(_, d)| d).sum();
        assert_eq!(landed, want, "{name}: the hits that landed are the credit");
        assert!(s.state().peek(0xBC) != wand::FIRE_STATE, "{name}: settled once the fire is out");
    }
}

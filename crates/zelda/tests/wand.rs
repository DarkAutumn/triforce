//! The wand and the book against the real game (`zelda::wand`; zelda-asm `items.md` "Magic Rod and Book"): the swing's
//! states and places frame by frame, the magic shot's course and end, the book's fire and its frames, as the module
//! predicts them from the press; the executor's swing by buttons alone.
#![cfg(feature = "zcore")]

mod common;

use common::{load_named_state, open_core};
use parking_lot::Mutex;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zcore::ZCore;
use zelda::wand::{self, WandSwing};
use zelda::{Direction, GameMap, LoadOptions, LookAhead, Session};

type S = Session<ZCore>;

const RIGHT: u8 = 1;
const LEFT: u8 = 2;
const DOWN: u8 = 4;
const UP: u8 = 8;

/// Slot `$12`'s and `$0E`'s and the fire slots' state, X and Y (asm:ObjState, asm:ObjX, asm:ObjY + slot).
const ROD: usize = 0xBE;
const SHOT: usize = 0xBA;
const FIRE: [usize; 2] = [0xBC, 0xBD];
const X: usize = 0x70;
const Y: usize = 0x84;

fn session() -> Option<S> {
    let mut s = Session::new(open_core()?, Arc::new(GameMap::builtin()));
    s.look_ahead = LookAhead::Off;
    Some(s)
}

/// Loads `name` with the wand (and the book when `book`) given and on B: test setup.
fn load(s: &mut S, name: &str, book: bool) {
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    let nes = s.nes_mut();
    nes.poke(wand::INV_ROD, 1);
    nes.poke(wand::INV_BOOK, u8::from(book));
    nes.poke(0x656, wand::SLOT);
    s.apply_ram(&[]);
}

/// Every frame's RAM from now on (the first, the RAM before), until the sink is taken off.
fn record(s: &mut S) -> Arc<Mutex<Vec<[u8; 0x800]>>> {
    let seen = Arc::new(Mutex::new(vec![*s.nes().ram()]));
    let sink = seen.clone();
    s.set_frame_sink(Some(Box::new(move |n: &ZCore| sink.lock().push(*n.ram()))));
    seen
}

/// One swing in `d` by the executor from the start screen (no monster): the frames from the press on, through the
/// shot's flight and the book's fire.
fn swing_frames(s: &mut S, d: Direction, after: u32) -> (Vec<[u8; 0x800]>, (u8, u8, u8, u8)) {
    let seen = record(s);
    s.swing_wand(WandSwing::plain(d)).unwrap();
    s.press(0, after);
    s.set_frame_sink(None);
    let frames = seen.lock().clone();
    let press = frames.iter().position(|r| r[ROD] != 0).expect("a swing");
    let r = frames[press];
    (frames[press..].to_vec(), (r[X], r[Y], r[0x98], frames[press - 1][0x3A8 + 0x0E]))
}

/// The swing's states and places, the shot's course and the book's fire, frame by frame, on the start screen (no
/// monster stops the shot: it ends at the bound), each way.
#[test]
fn the_swing_the_shot_and_the_fire_frame_by_frame() {
    let Some(mut s) = session() else { return };
    for (d, facing) in [(Direction::N, UP), (Direction::S, DOWN), (Direction::W, LEFT), (Direction::E, RIGHT)] {
        load(&mut s, "start", true);
        let (frames, (lx, ly, dir, frac)) = swing_frames(&mut s, d, 200);
        assert_eq!(dir, facing, "{d:?}: Link faces the swing from its press");
        for (f, r) in frames.iter().enumerate().take(16) {
            let f = f as u32;
            let want = wand::swing_step(f).map_or(0, |step| 0x30 + step);
            assert_eq!(r[ROD], want, "{d:?} frame {f}: the rod's state");
            if let Some(at) = wand::rod_at(lx, ly, facing, f) {
                assert_eq!((r[X + 0x12], r[Y + 0x12]), at, "{d:?} frame {f}: the rod's place");
            }
            // The shot: none before frame 12.
            if f < wand::SHOT_FRAME {
                assert_eq!(r[SHOT], 0, "{d:?} frame {f}: no shot yet");
            }
        }
        let course = wand::shot_course(lx, ly, facing, frac, true);
        assert!(course.len() > 3, "{d:?}: a course");
        let first = wand::SHOT_FRAME as usize;
        for (k, shot) in course.iter().enumerate() {
            let r = &frames[first + k];
            assert_eq!(r[SHOT], wand::SHOT_STATE, "{d:?} shot frame {k}: flying");
            assert_eq!((r[X + 0x0E], r[Y + 0x0E]), (shot.x, shot.y), "{d:?} shot frame {k}: its place");
        }
        // The frame after its last it is gone, and the book's fire stands where it was, for $4F frames.
        let end = first + course.len();
        let last = course.last().unwrap();
        assert_eq!(frames[end][SHOT], 0, "{d:?}: the shot ends at the bound");
        assert_eq!(frames[end][FIRE[0]], wand::FIRE_STATE, "{d:?}: the book's fire in slot $10");
        assert_eq!((frames[end][X + 0x10], frames[end][Y + 0x10]), (last.x, last.y), "{d:?}: the fire's place");
        let burning = frames[end..].iter().take_while(|r| r[FIRE[0]] == wand::FIRE_STATE).count();
        assert_eq!(burning as u32, wand::FIRE_FRAMES, "{d:?}: the fire's frames");
        assert_eq!(frames[end + burning][FIRE[0]], 0, "{d:?}: then the slot is free");
    }
}

/// Without the book the shot just ends; with it the blue candle's use in the room is neither needed nor spent.
#[test]
fn the_book_needs_no_candle_and_spends_none() {
    let Some(mut s) = session() else { return };
    load(&mut s, "start", false);
    let (frames, (lx, ly, _, frac)) = swing_frames(&mut s, Direction::N, 120);
    let end = wand::SHOT_FRAME as usize + wand::shot_course(lx, ly, UP, frac, true).len();
    assert_eq!(frames[end][SHOT], 0);
    assert!(frames[end..].iter().all(|r| r[FIRE[0]] == 0 && r[FIRE[1]] == 0), "no book, no fire");
    // The blue candle used in this room: the book's fire still comes, and the flag stays as it was.
    load(&mut s, "start", true);
    s.nes_mut().poke(0x65B, 1);
    s.nes_mut().poke(0x513, 1);
    s.apply_ram(&[]);
    let (frames, (lx, ly, _, frac)) = swing_frames(&mut s, Direction::N, 120);
    let end = wand::SHOT_FRAME as usize + wand::shot_course(lx, ly, UP, frac, true).len();
    assert_eq!(frames[end][FIRE[0]], wand::FIRE_STATE);
    assert!(frames.iter().all(|r| r[0x513] == 1), "HasUsedCandle kept");
    // No candle at all: the same.
    load(&mut s, "start", true);
    s.nes_mut().poke(0x65B, 0);
    s.apply_ram(&[]);
    let (frames, (lx, ly, _, frac)) = swing_frames(&mut s, Direction::N, 120);
    let end = wand::SHOT_FRAME as usize + wand::shot_course(lx, ly, UP, frac, true).len();
    assert_eq!(frames[end][FIRE[0]], wand::FIRE_STATE);
}

/// Which monster types the named states put in play, for choosing the rooms the damage tests use: run with
/// `--ignored --nocapture`.
#[test]
#[ignore]
fn survey_monsters() {
    let Some(mut s) = session() else { return };
    let mut seen: std::collections::BTreeMap<u8, Vec<String>> = Default::default();
    for name in common::named_states() {
        if name.starts_with("d3first") || name.starts_with("power_on") || !name.ends_with("_0") {
            continue;
        }
        if s.load(&load_named_state(&name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).is_err() {
            continue;
        }
        s.press(0, 60);
        for e in &s.state().enemies {
            let names = seen.entry(e.id).or_default();
            if names.len() < 4 && !names.contains(&name) {
                names.push(name.clone());
            }
        }
    }
    for (id, names) in seen {
        println!("{id:#04x} {}", names.join(" "));
    }
}

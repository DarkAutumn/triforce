//! The split swing played by the executor (`zelda::split`, `Session::act` with a `Form::Split` action), in every
//! ending direction and both turn cases, against the real game: the turn lands on the frame the rule says
//! (`split::turn_now`: the frame after the first side's hit, at least 5; else 11), and the blade or the beam reaches
//! the side the swing ends on. Also off the grid, beside a wall, against a Darknut's shield, with and without beams;
//! and the mask's offer on the open floor.
//!
//! The lab (as `split_swing.rs`): a named state run into play, the sword (and full hearts or not) given, the clock on
//! so monsters stand where they are put and nothing touches Link (RAM writes, test setup); Link put on a grid point.
//! Frames are counted from the swing's press (the first frame the sword's slot `$0B9` holds 1).
#![cfg(feature = "zcore")]

mod common;

use common::{load_named_state, open_core};
use parking_lot::Mutex;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zcore::ZCore;
use zelda::split::{LAST_TURN, SplitPlay};
use zelda::{Action, ActionKind, Direction, GameMap, LoadOptions, LookAhead, Session};

type S = Session<ZCore>;
type Ram = [u8; 0x800];

const X: u16 = 0x70;
const Y: u16 = 0x84;
const DIR: u16 = 0x98;
const TYPE: usize = 0x34F;
const HP: u16 = 0x485;
const FLASH: u16 = 0x4F0;
const GRID: u16 = 0x394;
const SWORD_STATE: usize = 0xB9;
const INV_SWORD: u16 = 0x657;
const CLOCK: u16 = 0x66C;
const HEARTS: u16 = 0x66F;
const PARTIAL: u16 = 0x670;

/// Red Goriyas (level 2 room `$1E`); blocks stand left, right and above Link's place but nothing that stops a swing.
const ROOM: &str = "2_1es_0";
/// Red Darknuts (level 3 room `$59`).
const DARKNUT_ROOM: &str = "3_59s_0";
const RED_DARKNUT: u8 = 0x0B;
const LINK_AT: (u8, u8) = (0x78, 0x8D);
const WAYS: [Direction; 4] = [Direction::N, Direction::S, Direction::W, Direction::E];

fn session() -> S {
    let mut s = Session::new(open_core().expect("ROM"), Arc::new(GameMap::builtin()));
    s.look_ahead = LookAhead::All;
    s
}

/// `name` run into play (90 frames: the monsters out), the wooden sword given, hearts full or half a heart short, the
/// clock on; Link at `at` facing `facing` on a grid point (or where `at` says).
fn lab(s: &mut S, name: &str, full: bool, at: (u8, u8), facing: Direction) {
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    s.press(0, 90);
    let hearts = s.nes().ram()[HEARTS as usize] >> 4;
    let nes = s.nes_mut();
    nes.poke(INV_SWORD, 1);
    nes.poke(HEARTS, (hearts << 4) | if full { hearts } else { hearts - 1 });
    nes.poke(PARTIAL, if full { 0xFF } else { 0x7F });
    nes.poke(CLOCK, 1);
    nes.poke(X, at.0);
    nes.poke(Y, at.1);
    nes.poke(DIR, facing.value());
    nes.poke(GRID, 0);
    s.press(0, 1);
}

/// The room's monster slots, lowest first.
fn monsters(s: &S) -> Vec<u8> {
    (1..=0xBu8).filter(|&i| s.nes().ram()[TYPE + usize::from(i)] != 0).collect()
}

/// Puts the monster in `slot` `dist` pixels from Link toward `d` (its corner on his), HP `$F0`, no flash, facing
/// `facing`; the others in the bottom-right corner.
fn put(s: &mut S, slot: u8, d: Direction, dist: i16, facing: Direction) {
    let ram = *s.nes().ram();
    let (lx, ly) = (i16::from(ram[X as usize]), i16::from(ram[Y as usize]));
    let (dx, dy) = step(d);
    let nes = s.nes_mut();
    let slot = u16::from(slot);
    nes.poke(X + slot, (lx + dx * dist) as u8);
    nes.poke(Y + slot, (ly + dy * dist) as u8);
    nes.poke(DIR + slot, facing.value());
    nes.poke(HP + slot, 0xF0);
    nes.poke(FLASH + slot, 0);
}

fn park(s: &mut S, keep: &[u8]) {
    for slot in monsters(s).into_iter().filter(|m| !keep.contains(m)) {
        s.nes_mut().poke(X + u16::from(slot), 0xD0);
        s.nes_mut().poke(Y + u16::from(slot), 0xBD);
    }
    s.apply_ram(&[]);
}

fn step(d: Direction) -> (i16, i16) {
    match d {
        Direction::N => (0, -1),
        Direction::S => (0, 1),
        Direction::W => (-1, 0),
        _ => (1, 0),
    }
}

/// What a split played: the executor's turn, the monsters' HP losses by swing frame (from the press), and the
/// change's sides.
struct Played {
    play: SplitPlay,
    losses: Vec<(u8, u32)>,
    sides: [bool; 2],
    facing_after: u8,
}

fn play(s: &mut S, action: Action, slots: &[u8]) -> Played {
    let seen = Arc::new(Mutex::new(vec![*s.nes().ram()]));
    let sink = seen.clone();
    s.set_frame_sink(Some(Box::new(move |n: &ZCore| sink.lock().push(*n.ram()))));
    let change = s.act(action).unwrap();
    s.set_frame_sink(None);
    let frames: Vec<Ram> = seen.lock().clone();
    let press = frames.iter().position(|r| r[SWORD_STATE] == 1).expect("the swing started");
    let mut losses = Vec::new();
    for w in frames.windows(2).enumerate().skip(press.saturating_sub(1)) {
        let (i, pair) = w;
        for &slot in slots {
            let at = HP as usize + usize::from(slot);
            if pair[1][at] < pair[0][at] {
                losses.push((slot, (i + 1 - press) as u32));
            }
        }
    }
    Played {
        play: change.split.as_ref().expect("a split's play").play,
        losses,
        sides: change.split_sides_hit(|_| true).unwrap(),
        facing_after: change.state.ram()[DIR as usize],
    }
}

/// The first case: a monster in reach on each side. The blade hits the first side on frame 4, so the turn lands on
/// frame 5 and the blade hits the second side there; both sides counted.
#[test]
fn turn_after_the_first_side_hit_every_direction() {
    let mut s = session();
    for d in WAYS {
        lab(&mut s, ROOM, false, LINK_AT, d.opposite());
        let m = monsters(&s);
        put(&mut s, m[0], d.opposite(), 16, d);
        put(&mut s, m[1], d, 16, d);
        park(&mut s, &m[..2]);
        let p = play(&mut s, Action::split(ActionKind::Sword, d).unwrap(), &m[..2]);
        println!("{d:?}: turn {:?}, losses {:?}, sides {:?}", p.play.turn, p.losses, p.sides);
        assert_eq!(p.play.turn.map(|(f, _)| f), Some(5), "{d:?}: the turn on frame 5");
        assert_eq!(p.losses, vec![(m[0], 4), (m[1], 5)], "{d:?}: the first side on 4, the second on 5");
        assert_eq!(p.sides, [true, true], "{d:?}: both sides");
        assert_eq!(p.facing_after, d.value(), "{d:?}: Link faces the second side after");
    }
}

/// The last-moment case: nothing on the first side, a monster in reach on the second. The turn lands on frame 11
/// and the blade hits there; only the second side counted.
#[test]
fn last_moment_turn_every_direction() {
    let mut s = session();
    for d in WAYS {
        lab(&mut s, ROOM, false, LINK_AT, d.opposite());
        let m = monsters(&s);
        put(&mut s, m[0], d, 16, d);
        park(&mut s, &m[..1]);
        let p = play(&mut s, Action::split(ActionKind::Sword, d).unwrap(), &m[..1]);
        println!("{d:?}: turn {:?}, losses {:?}, sides {:?}", p.play.turn, p.losses, p.sides);
        assert_eq!(p.play.turn.map(|(f, _)| f), Some(LAST_TURN), "{d:?}: the turn on frame 11");
        assert_eq!(p.losses, vec![(m[0], LAST_TURN)], "{d:?}: the blade on 11");
        assert_eq!(p.sides, [false, true], "{d:?}: the second side");
    }
}

/// With beams: nothing near, a monster 48 pixels out on the second side, out of the blade's reach. The turn lands
/// on frame 11 and the beam, made on 12, leaves toward it: the look-ahead credits it to the second side (the hit
/// lands after the step).
#[test]
fn last_moment_turn_sends_the_beam_every_direction() {
    let mut s = session();
    for d in WAYS {
        lab(&mut s, ROOM, true, LINK_AT, d.opposite());
        let m = monsters(&s);
        put(&mut s, m[0], d, 48, d);
        park(&mut s, &m[..1]);
        let p = play(&mut s, Action::split(ActionKind::Beams, d).unwrap(), &m[..1]);
        println!("{d:?}: turn {:?}, losses {:?}, sides {:?}", p.play.turn, p.losses, p.sides);
        assert_eq!(p.play.turn.map(|(f, _)| f), Some(LAST_TURN), "{d:?}: the turn on frame 11");
        assert!(p.play.shot_second(), "{d:?}: the beam leaves the second way");
        assert_eq!(p.sides, [false, true], "{d:?}: the beam's hit counts for the second side");
    }
}

/// Off the grid (Link walked a frame first: grid offset not 0), both turn cases, each direction Link can walk a frame
/// from the lab's place along the swing's axis (down: blocks stand left, right and above in the lab room).
#[test]
fn off_the_grid() {
    let mut s = session();
    for d in [Direction::N, Direction::S] {
        lab(&mut s, ROOM, false, LINK_AT, Direction::S);
        s.press(0x20, 1); // one frame of down: offset 1-2 below the grid point
        let offset = s.nes().ram()[GRID as usize];
        assert_ne!(offset, 0, "off the grid");
        s.nes_mut().poke(DIR, d.opposite().value());
        let m = monsters(&s);
        put(&mut s, m[0], d.opposite(), 16, d);
        put(&mut s, m[1], d, 16, d);
        park(&mut s, &m[..2]);
        let p = play(&mut s, Action::split(ActionKind::Sword, d).unwrap(), &m[..2]);
        println!("{d:?} off the grid ({offset}): turn {:?}, losses {:?}", p.play.turn, p.losses);
        assert_eq!(p.play.turn.map(|(f, _)| f), Some(5), "{d:?}");
        assert_eq!(p.losses, vec![(m[0], 4), (m[1], 5)], "{d:?}");
    }
}

/// Beside a wall: Link against the room's left bound (X `$28`, off the door's row), the split pressed facing the wall
/// and turned away from it, and the reverse; the turn and the second side's hit as on the open floor.
#[test]
fn beside_a_wall() {
    let mut s = session();
    for d in [Direction::E, Direction::W] {
        let at = (0x28, 0x7D);
        lab(&mut s, ROOM, false, at, d.opposite());
        let m = monsters(&s);
        // Toward the wall the monster stands in it (only its middle matters to the blade).
        put(&mut s, m[0], d.opposite(), 16, d);
        put(&mut s, m[1], d, 16, d);
        park(&mut s, &m[..2]);
        let p = play(&mut s, Action::split(ActionKind::Sword, d).unwrap(), &m[..2]);
        println!("{d:?} by the W wall: turn {:?}, losses {:?}", p.play.turn, p.losses);
        assert_eq!(p.play.turn.map(|(f, _)| f), Some(5), "{d:?}");
        assert_eq!(p.losses, vec![(m[0], 4), (m[1], 5)], "{d:?}");
    }
}

/// A Darknut on the second side: facing Link it parries the blade (asm:Damage_HandleWeaponHit tests the weapon's
/// direction against its own); facing away it is hit. Nothing on the first side, so the turn lands on 11 either way.
#[test]
fn a_darknuts_shield_on_the_second_side() {
    let mut s = session();
    for d in WAYS {
        for toward in [true, false] {
            lab(&mut s, DARKNUT_ROOM, false, LINK_AT, d.opposite());
            let m: Vec<u8> = monsters(&s).into_iter().filter(|&i| s.nes().ram()[TYPE + usize::from(i)] == RED_DARKNUT).collect();
            put(&mut s, m[0], d, 16, if toward { d.opposite() } else { d });
            park(&mut s, &m[..1]);
            let p = play(&mut s, Action::split(ActionKind::Sword, d).unwrap(), &m[..1]);
            println!("{d:?} Darknut {}: turn {:?}, losses {:?}", if toward { "facing Link" } else { "facing away" }, p.play.turn, p.losses);
            assert_eq!(p.play.turn.map(|(f, _)| f), Some(LAST_TURN), "{d:?}");
            if toward {
                assert!(p.losses.is_empty(), "{d:?}: parried");
            } else {
                assert_eq!(p.losses, vec![(m[0], LAST_TURN)], "{d:?}: hit from behind");
            }
        }
    }
}

/// The mask offers the split on the open floor with the switch on, for whichever of SWORD and BEAMS is offered, and
/// never with the switch off.
#[test]
fn the_mask_offers_the_split_on_the_open_floor_only_when_on() {
    let mut s = session();
    for full in [false, true] {
        lab(&mut s, ROOM, full, LINK_AT, Direction::N);
        let kind = if full { ActionKind::Beams } else { ActionKind::Sword };
        assert!(s.mask().kind[kind.index()], "{} offered", kind.name());
        assert!(!s.mask().allows_split(kind), "off by default");
        s.set_split_swings(true);
        assert!(s.mask().allows_split(kind), "on: offered");
        for d in s.mask().directions(kind) {
            assert!(s.mask().is_allowed(&Action::split(kind, d).unwrap()), "{d:?}");
        }
        s.set_split_swings(false);
        assert!(!s.mask().allows_split(kind), "off again");
    }
}

/// The laid ladder (the owner, Dec 13: the split along it is allowed, its 1-2 pixel step harmless): walked across the
/// water at each crossing, the mask offers the split on the ladder away from its ends (`split::LADDER_SPLIT`) and
/// refuses it near them; wherever offered, the executor's split in every offered direction turns, keeps the ladder
/// out and moves Link at most 2 pixels, in the same room and mode.
#[test]
fn the_split_along_the_laid_ladder_away_from_its_ends() {
    const LADDER_SLOT: usize = 0x64;
    const INV_LADDER: u16 = 0x663;
    const MODE: usize = 0x12;
    const ROOM_ID: usize = 0xEB;
    // (state, Link's grid point beside the water, the way across): split_places.rs's crossings, and the first two
    // walked back from the far side (a ladder laid S and E).
    let crossings = [
        ("4_30s_0", (0x78, 0x8D), Direction::N),
        ("4_30s_0", (0x78, 0x6D), Direction::S),
        ("4_01s_0", (0x50, 0x8D), Direction::W),
        ("4_01s_0", (0x30, 0x8D), Direction::E),
        ("1_33s_0", (0x50, 0x8D), Direction::W),
        ("0_17s_0", (0x70, 0x9D), Direction::W),
    ];
    let pad = |d: Direction| match d {
        Direction::N => 0x10,
        Direction::S => 0x20,
        Direction::W => 0x40,
        _ => 0x80,
    };
    let mut s = session();
    let mut across = 0;
    for (state, from, way) in crossings {
        lab(&mut s, state, false, from, way);
        s.nes_mut().poke(INV_LADDER, 1);
        s.set_split_swings(true);
        s.press(0, 1);
        let (mut offered, mut refused, mut was_out) = (0, 0, false);
        for _ in 0..60 {
            s.press(pad(way), 1);
            let ram = *s.nes().ram();
            let slot = usize::from(ram[LADDER_SLOT]);
            if slot == 0 {
                if was_out {
                    break;
                }
                continue;
            }
            was_out = true;
            if !s.mask().kind[ActionKind::Sword.index()] {
                continue;
            }
            let vertical = matches!(way, Direction::N | Direction::S);
            let dist = if vertical {
                (i32::from(ram[Y as usize]) + 3 - i32::from(ram[Y as usize + slot])).abs()
            } else {
                (i32::from(ram[X as usize]) - i32::from(ram[X as usize + slot])).abs()
            };
            let at = (ram[X as usize], ram[Y as usize]);
            if !s.mask().allows_split(ActionKind::Sword) {
                println!("{state} {at:02X?} dist {dist:2}: refused ({:?})", s.mask().directions(ActionKind::Sword));
                refused += 1;
                continue;
            }
            offered += 1;
            assert!((2..=13).contains(&dist), "{state} {at:02X?} dist {dist}: offered only away from the ends");
            let snap = s.snapshot();
            for d in s.mask().directions(ActionKind::Sword) {
                across += usize::from(matches!(d, Direction::N | Direction::S) != vertical);
                let p = play(&mut s, Action::split(ActionKind::Sword, d).unwrap(), &[]);
                let after = *s.nes().ram();
                let moved = at.0.abs_diff(after[X as usize]).max(at.1.abs_diff(after[Y as usize]));
                println!("{state} {at:02X?} dist {dist:2} {d:?}: turn {:?}, moved {moved}", p.play.turn);
                assert!(p.play.turn.is_some(), "{state} {at:02X?} {d:?}: the turn lands");
                assert_ne!(after[LADDER_SLOT], 0, "{state} {at:02X?} {d:?}: the ladder stays out");
                assert!(moved <= 2, "{state} {at:02X?} {d:?}: moved {moved}");
                assert_eq!((after[MODE], after[ROOM_ID]), (ram[MODE], ram[ROOM_ID]), "{state} {d:?}: the same room");
                s.restore(&snap);
            }
        }
        println!("{state}: offered at {offered} spots, refused at {refused}");
        assert!(was_out, "{state}: the ladder laid");
        assert!(offered > 0, "{state}: offered somewhere on the ladder");
    }
    assert!(across > 0, "an across direction offered and played somewhere");
}

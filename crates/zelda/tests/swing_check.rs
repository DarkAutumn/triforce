//! Whether a swing was the right one (`zelda::swing_check`, `Session::judge_swing`), against the real game: the lab of
//! `split_directions.rs` (red Goriyas in level 2 room `$1E` put where the test wants them, the clock on so they stand
//! still and nothing touches Link), every swing played from the decision and undone.
#![cfg(feature = "zcore")]

mod common;

use common::{load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zcore::ZCore;
use zelda::swing_check::Why;
use zelda::{Action, Direction, GameMap, LoadOptions, LookAhead, Session};

type S = Session<ZCore>;

const X: u16 = 0x70;
const Y: u16 = 0x84;
const DIR: u16 = 0x98;
const TYPE: usize = 0x34F;
const HP: u16 = 0x485;
const FLASH: u16 = 0x4F0;
const GRID: u16 = 0x394;
const INV_SWORD: u16 = 0x657;
const CLOCK: u16 = 0x66C;
const HEARTS: u16 = 0x66F;
const PARTIAL: u16 = 0x670;
const ROOM: &str = "2_1es_0";
const LINK_AT: (u8, u8) = (0x78, 0x8D);

/// The lab with the split on: Link at `LINK_AT` facing `facing`, hearts full (`full`: beams) or not, the room's
/// Goriyas at `at` ((direction, pixels) from Link, in slot order) and the rest parked in a corner, or removed
/// (`only`).
fn lab(full: bool, facing: Direction, at: &[(Direction, i16)], only: bool) -> S {
    let mut s = Session::new(open_core().expect("ROM"), Arc::new(GameMap::builtin()));
    s.look_ahead = LookAhead::All;
    s.set_split_swings(true);
    s.load(&load_named_state(ROOM), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    s.press(0, 90);
    let hearts = s.nes().ram()[HEARTS as usize] >> 4;
    let monsters: Vec<u16> = (1..=0xBu16).filter(|&i| s.nes().ram()[TYPE + usize::from(i)] != 0).collect();
    assert!(monsters.len() >= at.len(), "the lab room's Goriyas");
    let nes = s.nes_mut();
    nes.poke(INV_SWORD, 1);
    nes.poke(HEARTS, (hearts << 4) | if full { hearts } else { hearts - 1 });
    nes.poke(PARTIAL, if full { 0xFF } else { 0x7F });
    nes.poke(CLOCK, 1);
    nes.poke(X, LINK_AT.0);
    nes.poke(Y, LINK_AT.1);
    nes.poke(DIR, facing.value());
    nes.poke(GRID, 0);
    for (i, &slot) in monsters.iter().enumerate() {
        let (x, y) = match at.get(i) {
            Some(&(d, dist)) => {
                let (dx, dy) = match d {
                    Direction::N => (0, -1),
                    Direction::S => (0, 1),
                    Direction::W => (-1, 0),
                    _ => (1, 0),
                };
                (i16::from(LINK_AT.0) + dx * dist, i16::from(LINK_AT.1) + dy * dist)
            }
            None if only => {
                nes.poke(TYPE as u16 + slot, 0);
                continue;
            }
            None => (0xD0, 0xBD),
        };
        nes.poke(X + slot, x as u8);
        nes.poke(Y + slot, y as u8);
        nes.poke(HP + slot, 0xF0);
        nes.poke(FLASH + slot, 0);
    }
    s.press(0, 1);
    s
}

fn act(text: &str) -> Action {
    Action::parse(text).unwrap()
}

/// Judges `taken` and checks the session is where it was (RAM, frame, steps).
fn judge(s: &mut S, taken: &str) -> zelda::swing_check::Judgement {
    let (ram, frames, steps) = (*s.nes().ram(), s.total_frames, s.steps);
    let j = s.judge_swing(act(taken), &[]).expect("a swing, played");
    assert_eq!((*s.nes().ram(), s.total_frames, s.steps), (ram, frames, steps), "judging undoes every try");
    j
}

/// A Goriya in reach on each side of Link: the plain swing hits one, the split toward its way hits both.
#[test]
fn a_plain_swing_where_a_split_hits_two_is_wrong() {
    let mut s = lab(false, Direction::E, &[(Direction::W, 16), (Direction::E, 16)], false);
    let j = judge(&mut s, "SWORD E");
    assert_eq!(j.taken.hit.len(), 1);
    assert_eq!(j.why, Why::PlainWhereSplitHitsTwo);
    assert_eq!(j.right, Some(act("SWORD E SPLIT")), "the tie goes to the taken direction");
    let right = j.tries.iter().find(|t| t.action == act("SWORD E SPLIT")).unwrap();
    assert_eq!((right.sides, right.hit.len()), (Some([true, true]), 2));
    let j = judge(&mut s, "SWORD E SPLIT");
    assert_eq!((j.why, j.right, j.tries.len()), (Why::SplitTwoSided, None, 0));
    // A split along the other axis hits nothing there: wrong, put right by a two-sided one (E and W tie; neither is
    // its direction or the opposite, so the order N, S, W, E takes W).
    let j = judge(&mut s, "SWORD N SPLIT");
    assert_eq!((j.why, j.right), (Why::SplitWhereAnotherHitsTwo, Some(act("SWORD W SPLIT"))));
}

/// One Goriya in reach (the others far off): the plain swing at it is right, a split at it is wrong.
#[test]
fn one_monster_in_reach_wants_the_plain_swing() {
    let mut s = lab(false, Direction::E, &[(Direction::E, 16)], false);
    let j = judge(&mut s, "SWORD E");
    assert_eq!((j.why, j.right), (Why::PlainBest, None));
    assert!(!j.tries.is_empty(), "two or more in the room: the splits were played");
    let j = judge(&mut s, "SWORD E SPLIT");
    assert_eq!((j.why, j.right), (Why::SplitOneSided, Some(act("SWORD E"))));
    assert_eq!(j.taken.sides, Some([false, true]), "the last-moment turn hits it on the side it ends on");
}

/// One Goriya in the room: no split can hit two, the plain swing is right without a try.
#[test]
fn one_monster_in_the_room_needs_no_try() {
    let mut s = lab(false, Direction::E, &[(Direction::E, 16)], true);
    let j = judge(&mut s, "SWORD E");
    assert_eq!((j.why, j.right, j.tries.len()), (Why::FewerThanTwo, None, 0));
}

/// Full hearts: a Goriya in reach behind Link and one 48 pixels ahead, out of the blade's reach. The BEAMS split
/// toward it hits the near one with the blade and the far one with the beam (the look-ahead's predicted hit, the side
/// it leaves toward): two-sided, so the plain BEAMS that hits only the far one is wrong.
#[test]
fn the_beam_counts_for_the_side_it_leaves_toward() {
    let mut s = lab(true, Direction::E, &[(Direction::W, 16), (Direction::E, 48)], false);
    assert!(s.mask().kind[zelda::ActionKind::Beams.index()], "beams offered at full hearts");
    let j = judge(&mut s, "BEAMS E SPLIT");
    assert_eq!(j.why, Why::SplitTwoSided, "{j:?}");
    assert_eq!((j.taken.sides, j.taken.hit.len()), (Some([true, true]), 2));
    let j = judge(&mut s, "BEAMS E");
    assert_eq!(j.taken.hit.len(), 1, "the beam alone");
    assert_eq!((j.why, j.right), (Why::PlainWhereSplitHitsTwo, Some(act("BEAMS E SPLIT"))));
}

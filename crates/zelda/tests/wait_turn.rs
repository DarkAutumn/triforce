//! Action schema 4 (2.0.2.0) on the real game: WAIT with a direction (one frame of it turns Link, then nothing is
//! held; WAIT toward his facing is a plain WAIT; WAIT 0 is the turning frame alone), and the off-grid press across
//! Link's line (asm:Link_ModifyDirOnGridLine carries him to a grid point first: the MOVE is offered only where its
//! direction is open from there).
#![cfg(feature = "zcore")]

mod common;

use common::{Counted, load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::executor::direction_buttons;
use zelda::{Action, ActionKind, Direction, GameMap, LoadOptions, Nes, Session, Var};

type S = Session<Counted>;

fn session(state: &str) -> Option<S> {
    let core = open_core()?;
    let mut s = Session::new(Counted(core, 0), Arc::new(GameMap::builtin()));
    s.load(&load_named_state(state), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    Some(s)
}

fn act(s: &mut S, action: &str) -> zelda::Change {
    s.act(Action::parse(action).unwrap()).unwrap()
}

fn at(s: &S) -> (i32, i32) {
    (s.state().link.position.x, s.state().link.position.y)
}

/// 0:0x1f entered from W, Link walked E onto open ground: WAIT N turns him N in one frame and then holds nothing (it
/// ends where WAIT N 0 does, however long it lasts); WAIT toward his facing presses nothing (he stays put); the
/// frames are the turn's one, the duration's, and the closing frame every action but a MOVE keeps.
#[test]
fn wait_with_a_direction_turns_link_and_holds_nothing() {
    let Some(mut s) = session("d3first_0_1fw_0") else { return };
    act(&mut s, "MOVE E 16");
    while s.state().var(Var::LinkGridOffset) != 0 {
        s.press(direction_buttons(Direction::E), 1); // on to the grid point (test setup)
    }
    assert_eq!((s.state().link.direction, s.state().var(Var::LinkGridOffset)), (Direction::E, 0), "on a grid point");
    let start = s.snapshot();
    let start_at = at(&s);

    let c = act(&mut s, "WAIT N 0");
    let label = "WAIT N 0: the turning frame and the closing one";
    assert_eq!((c.frames, s.state().link.direction), (2, Direction::N), "{label}");
    assert_eq!(c.action, Action::parse("WAIT N 0").unwrap());
    let turned = at(&s);
    let (dx, dy) = (turned.0 - start_at.0, turned.1 - start_at.1);
    assert!(dx == 0 && (-2..=0).contains(&dy), "one frame of N moves Link at most 2 pixels N: {dx},{dy}");

    for length in [4, 8, 16] {
        s.restore(&start);
        let c = act(&mut s, &format!("WAIT N {length}"));
        assert_eq!(c.frames, length + 2, "WAIT N {length}");
        let label = format!("WAIT N {length}: nothing held after the turn");
        assert_eq!((s.state().link.direction, at(&s)), (Direction::N, turned), "{label}");
    }

    // Toward his facing: no press at all.
    for (text, frames) in [("WAIT E 0", 1), ("WAIT 0", 1), ("WAIT E 8", 9), ("WAIT 8", 9)] {
        s.restore(&start);
        let before = at(&s);
        let c = act(&mut s, text);
        assert_eq!((c.frames, s.state().link.direction, at(&s)), (frames, Direction::E, before), "{text}");
        assert_eq!(c.action.direction, Direction::E, "{text}: played and reported as the WAIT toward his facing");
    }
}

/// Every interior grid point of a few rooms with walls and blocks inside: Link put there at rest (test setup), walked
/// two frames S (off the grid by 3 pixels, still walking away from the point he left), then the mask's MOVE W and
/// MOVE E against the game: held, does the press ever move Link that way? The game walks him back N to the grid
/// point first (asm:Link_ModifyDirOnGridLine case 6) and turns him there only where the way is open
/// (asm:Walker_CheckTileCollision), so the mask offers exactly the presses that move him; both outcomes occur.
#[test]
fn an_off_grid_press_across_the_line_is_offered_only_where_the_grid_point_lets_it() {
    use Direction::{E, S as South, W};
    let (mut offered, mut refused) = (0, 0);
    for state in ["1_44w_0", "d3first_0_1fw_0"] {
        let Some(mut s) = session(state) else { return };
        // The clock: monsters stand still and Link is invincible (nothing shoves him mid-scan).
        s.nes_mut().poke(0x66C, 1);
        s.apply_ram(&[]);
        let room = s.snapshot();
        let level = s.state().level();
        // Inside the screen edges (a press there scrolls) and the dungeon room's bounds.
        let (ys, xs) = if level == 0 { (0x45..=0xC5, 0x10..=0xE0) } else { (0x65..=0xB5, 0x28..=0xC8) };
        for y in ys.step_by(8) {
            for x in xs.clone().step_by(8) {
                s.restore(&room);
                for (addr, value) in [(0x70u16, x as u8), (0x84, y as u8), (0x394, 0), (0x98, 4)] {
                    s.nes_mut().poke(addr, value); // Link put at rest on the grid point (test setup)
                }
                s.apply_ram(&[]);
                if !s.state().can_link_move(South) {
                    continue;
                }
                s.press(direction_buttons(South), 2);
                let offset = s.state().var(Var::LinkGridOffset);
                if !(1..4).contains(&offset) || s.state().var(Var::DoorwayDir) != 0 {
                    continue;
                }
                let here = s.snapshot();
                for d in [W, E] {
                    s.restore(&here);
                    let mask = s.mask().is_allowed(&Action::new(ActionKind::Move, d, 8).unwrap());
                    let x0 = s.state().link.position.x;
                    let mut moved = false;
                    for _ in 0..12 {
                        s.press(direction_buttons(d), 1);
                        let nx = s.state().link.position.x;
                        moved |= if d == W { nx < x0 } else { nx > x0 };
                    }
                    let label = format!("{state} from ({x:02X},{y:02X}) 3 px S: MOVE {}", d.name());
                    assert_eq!(mask, moved, "{label}: the mask against the game");
                    if moved { offered += 1 } else { refused += 1 }
                }
            }
        }
    }
    eprintln!("{offered} presses offered, {refused} refused");
    assert!(offered > 20 && refused > 5, "{offered} {refused}");
}

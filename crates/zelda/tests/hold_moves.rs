//! Round 40: `Executor::hold_moves` (off by default). Every action closes with one frame of no buttons; `Same`
//! leaves a MOVE's frame owed (a MOVE in the same direction walks on without it, any other action plays it first),
//! `All` drops it after every MOVE.
#![cfg(feature = "zcore")]

mod common;

use common::{Counted, load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::executor::HoldMoves;
use zelda::{Action, GameMap, LoadOptions, Session, Var};

/// 0:0x1f entered from W (Link at X 0 on its row, nothing near for the first frames), the actions played under
/// `mode`: (frames of each action, Link's X after them, the session's total frames).
fn play(mode: HoldMoves, actions: &[&str]) -> Option<(Vec<u32>, i32, u64)> {
    let core = open_core()?;
    let mut s = Session::new(Counted(core, 0), Arc::new(GameMap::builtin()));
    s.load(&load_named_state("d3first_0_1fw_0"), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    s.set_hold_moves(mode);
    let start = s.total_frames;
    let frames = actions.iter().map(|a| s.act(Action::parse(a).unwrap()).unwrap().frames).collect();
    Some((frames, s.state().var(Var::LinkX), s.total_frames - start))
}

#[test]
fn a_moves_closing_frame_follows_the_switch() {
    let walk = ["MOVE E 8", "MOVE E 8", "WAIT 4"];
    let Some((off, x_off, total_off)) = play(HoldMoves::Off, &walk) else { return };
    assert_eq!(off, [9, 9, 5], "off: every action closes with a no-button frame");
    let (same, x_same, total_same) = play(HoldMoves::Same, &walk).unwrap();
    assert_eq!(same, [8, 8, 6], "same: the first MOVE's frame is never played, the second's before the WAIT");
    let (all, x_all, total_all) = play(HoldMoves::All, &walk).unwrap();
    assert_eq!(all, [8, 8, 5], "all: no MOVE closes");
    assert_eq!((x_same, x_all), (x_off, x_off), "the same frames of walking");
    assert_eq!((total_same + 1, total_all + 2), (total_off, total_off));
    // A turn: `Same` plays the owed frame before the MOVE N, `All` does not.
    let turn = ["MOVE E 8", "MOVE N 4"];
    assert_eq!(play(HoldMoves::Off, &turn).unwrap().0, [9, 5]);
    assert_eq!(play(HoldMoves::Same, &turn).unwrap().0, [8, 5]);
    assert_eq!(play(HoldMoves::All, &turn).unwrap().0, [8, 4]);
}

/// The second action of each pair registers under `Release` (no closing frame, a release only before a press of a
/// button the game still holds) exactly when it does with today's closing frame: the sword (A, a new press,
/// asm:Link_HandleInput -> Sword_Wield) by its swing (an action of 8 frames or more; an unstarted swing ends after
/// its two pressed frames), a bomb (B, asm:Link_WieldItem) by the count, after a MOVE, a WAIT, a swing and a bomb.
#[test]
fn every_press_registers_without_the_closing_frame() {
    let firsts = ["MOVE E 8", "MOVE S 4", "WAIT 4", "SWORD E", "BOMB E"];
    let seconds = ["SWORD E", "SWORD S", "BOMB E", "BOMB S"];
    let registered = |mode: HoldMoves, first: &str, second: &str| -> Option<(bool, u32)> {
        let core = open_core()?;
        let mut s = Session::new(Counted(core, 0), Arc::new(GameMap::builtin()));
        s.load(&load_named_state("d3first_0_1fw_0"), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
        s.set_hold_moves(mode);
        s.act(Action::parse("MOVE E 16").unwrap()).unwrap();
        s.act(Action::parse(first).unwrap()).unwrap();
        let bombs = s.state().bombs();
        let change = s.act(Action::parse(second).unwrap()).unwrap();
        let ok = if second.starts_with("SWORD") { change.control_frames >= 8 } else { s.state().bombs() < bombs };
        Some((ok, change.control_frames))
    };
    let mut seen = 0;
    for first in firsts {
        for second in seconds {
            let Some((off, off_frames)) = registered(HoldMoves::Off, first, second) else { return };
            let (release, frames) = registered(HoldMoves::Release, first, second).unwrap();
            assert_eq!(release, off, "{first} then {second}: off {off} ({off_frames} frames), release {release} ({frames})");
            seen += usize::from(release);
        }
    }
    assert!(seen >= 14, "most pairs press something that registers: {seen}");
}

/// The rule itself, on the game: with A (B) held past the swing (the bomb) its first frame started, a SWORD (BOMB)
/// pressed at once is no new press and does nothing (`All` has no release); `Release` lets go for a frame first and
/// it registers. A held direction is no obstacle: MOVE walks on (asm:Mode5Play_Update reads it from `ButtonsDown`).
#[test]
fn a_press_of_a_held_button_needs_one_released_frame() {
    use zelda::executor::buttons;
    let after_hold = |mode: HoldMoves, held: u8, action: &str| -> Option<(i32, u32, i32)> {
        let core = open_core()?;
        let mut s = Session::new(Counted(core, 0), Arc::new(GameMap::builtin()));
        s.load(&load_named_state("d3first_0_1fw_0"), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
        s.set_hold_moves(mode);
        s.act(Action::parse("MOVE E 16").unwrap()).unwrap();
        if held == buttons::B {
            // Bombs selected on the sub-screen first (its Start presses release B anyway), the bomb blown.
            s.act(Action::parse("BOMB E").unwrap()).unwrap();
            for _ in 0..5 {
                s.act(Action::parse("WAIT 32").unwrap()).unwrap();
            }
        }
        // Past the swing, or past the first bomb's fuse and blast (the game makes one bomb at a time here).
        s.press(held, if held == buttons::B { 200 } else { 40 });
        let (bombs, x) = (s.state().bombs(), s.state().var(Var::LinkX));
        let change = s.act(Action::parse(action).unwrap()).unwrap();
        Some((bombs - s.state().bombs(), change.control_frames, s.state().var(Var::LinkX) - x))
    };
    let Some(all_a) = after_hold(HoldMoves::All, buttons::A, "SWORD E") else { return };
    let release_a = after_hold(HoldMoves::Release, buttons::A, "SWORD E").unwrap();
    let all_b = after_hold(HoldMoves::All, buttons::B, "BOMB E").unwrap();
    let release_b = after_hold(HoldMoves::Release, buttons::B, "BOMB E").unwrap();
    let report = format!("A held: all {all_a:?} release {release_a:?}; B held: all {all_b:?} release {release_b:?}");
    assert!(all_a.1 < 8 && release_a.1 >= 8, "{report}");
    assert!(all_b.0 == 0 && release_b.0 == 1, "{report}");
    let (_, frames, walked) = after_hold(HoldMoves::Release, buttons::RIGHT, "MOVE E 8").unwrap();
    assert_eq!(frames, 8, "a held direction needs no release");
    assert!(walked > 0);
}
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

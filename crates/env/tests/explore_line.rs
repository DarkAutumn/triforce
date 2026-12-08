//! 2.0.3.0 (the owner, Dec 4, Digdogger 7:0x1c: "Bomb -> flute whistle -> bomb is the sequence that kills all three
//! in a row instantly"): the explorer's line (`env::explore::LineSpec`), which keeps only the paths that lay a bomb
//! by the big Digdogger, play the recorder over it while it waits on its fuse, then lay a second bomb. The stages
//! are pure; the bomb's test is `zelda::actions::bomb_waits_by_big_digdogger` (crates/zelda/tests/route_rules_2030.rs).

use env::explore::{LINE_FAILURE, LineSpec};
use zelda::ActionKind;

const LINE: LineSpec = LineSpec::BombRecorderBomb;

/// Plays `kinds` (each with whether a bomb waits by the big one as it is chosen) from stage 0: the stage reached, or
/// None once the path leaves the line.
fn play(kinds: &[(ActionKind, bool)]) -> Option<u8> {
    kinds.iter().try_fold(0, |stage, &(kind, waits)| LINE.advance(stage, kind, waits))
}

#[test]
fn the_line_is_named_bomb_recorder_bomb() {
    assert_eq!(LineSpec::named("bomb-recorder-bomb"), Some(LINE));
    // trajectory.json records it by this name (FableData82 P3).
    assert_eq!(LineSpec::named(LINE.name()), Some(LINE));
    assert_eq!(LineSpec::named("recorder-bomb"), None);
    assert_eq!(LINE_FAILURE, "line");
}

/// His order: walk in, bomb by the big one, the recorder while it waits, a second bomb: done. Swings, walks and a
/// third bomb change nothing after.
#[test]
fn bomb_then_recorder_over_it_then_bomb_is_the_line() {
    use ActionKind::{Bomb, Move, Recorder, Sword, Wait};
    let line = [(Move, false), (Move, false), (Bomb, false), (Wait, true), (Recorder, true), (Move, false), (Bomb, false)];
    let stage = play(&line).expect("on the line");
    assert!(LINE.done(stage));
    let more = [line.as_slice(), [(Sword, false), (Bomb, false), (Move, false)].as_slice()].concat();
    assert!(LINE.done(play(&more).unwrap()));
}

/// The door whistle (the recorder with no bomb waiting: Deaths67, 725 of 725 visits) leaves the line at once; so does
/// a recorder after a bomb that went off already (nothing waits by the big one). A recorder over a waiting bomb with
/// no second bomb after it is no success; a bomb before the recorder counts only through the bomb that waits.
#[test]
fn the_door_whistle_and_a_missing_second_bomb_are_off_the_line() {
    use ActionKind::{Bomb, Move, Recorder, Sword};
    assert_eq!(play(&[(Move, false), (Recorder, false)]), None, "the door whistle");
    assert_eq!(play(&[(Bomb, false), (Move, false), (Recorder, false)]), None, "the first bomb already gone off");
    let one = play(&[(Bomb, false), (Recorder, true), (Sword, false)]).unwrap();
    assert!(!LINE.done(one), "no second bomb");
    assert!(!LINE.done(play(&[(Bomb, false), (Bomb, false), (Move, false)]).unwrap()), "no recorder at all");
}

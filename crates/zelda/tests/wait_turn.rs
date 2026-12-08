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

const CARDINALS: [Direction; 4] = [Direction::N, Direction::S, Direction::W, Direction::E];

type Snap = zelda::SessionSnapshot<zcore::MachineState>;

/// `state` loaded with the clock (monsters stand still, Link invincible: nothing moves him mid-scan) and, with
/// `ladder`, the ladder in the bag (test setup), one frame of no buttons on (a push block is ready only after it,
/// `$34D`).
fn scan_session(state: &str, ladder: bool) -> Option<S> {
    let mut s = session(state)?;
    s.nes_mut().poke(0x66C, 1);
    if ladder {
        s.apply_ram(&[(Var::StepLadder, 1)]);
    }
    s.press(0, 1);
    Some(s)
}

/// Where a scan looks: the load (states that enter by a door start in the doorway) and every frame of walking on into
/// the room from it (the doorway, its mouth); every 16 pixels of the room, Link put at rest on the grid point facing
/// each way (test setup) and walked that way 1 to 5 frames (off the grid by 1, 3, 4, 6 and 7 pixels: both of
/// asm:Link_ModifyDirOnGridLine's cases, back under 4 pixels, on from 4).
fn spots(s: &mut S) -> Vec<Snap> {
    let room = s.state().full_location();
    let in_room = |s: &S| s.state().full_location() == room && s.state().mode() == 5 && s.state().link.status == 0;
    let load = s.snapshot();
    let mut out = vec![load.clone()];
    let facing = s.state().link.direction;
    for _ in 0..24 {
        s.press(direction_buttons(facing), 1);
        if !in_room(s) {
            break;
        }
        out.push(s.snapshot());
    }
    let (ys, xs) = if s.state().level() == 0 { (0x45..=0xC5, 0x10..=0xE0) } else { (0x5D..=0xBD, 0x20..=0xD0) };
    for y in ys.step_by(16) {
        for x in xs.clone().step_by(16) {
            for heading in CARDINALS {
                s.restore(&load);
                s.apply_ram(&[
                    (Var::LinkX, x as u8),
                    (Var::LinkY, y as u8),
                    (Var::LinkGridOffset, 0),
                    (Var::LinkDirection, heading.value()),
                    (Var::DoorwayDir, 0),
                ]);
                if !s.state().can_link_move(heading) {
                    continue;
                }
                out.push(s.snapshot());
                for _ in 0..5 {
                    s.press(direction_buttons(heading), 1);
                    if !in_room(s) || s.state().var(Var::LinkGridOffset) == 0 {
                        break;
                    }
                    out.push(s.snapshot());
                }
            }
        }
    }
    s.restore(&load);
    out
}

/// Link's 8-bit move along `d` from `from` (a wrap crosses `$00`).
fn along(d: Direction, from: (i32, i32), to: (i32, i32)) -> i8 {
    let v = match d {
        Direction::N => from.1 - to.1,
        Direction::S => to.1 - from.1,
        Direction::W => from.0 - to.0,
        _ => to.0 - from.0,
    };
    v as u8 as i8
}

fn describe(s: &S) -> String {
    let st = s.state();
    format!(
        "{:?} offset {} facing {:?} doorway {} ladder {}",
        st.full_location(),
        st.var(Var::LinkGridOffset),
        st.link.direction,
        st.var(Var::DoorwayDir),
        st.var(Var::LadderSlot)
    )
}

/// Off the grid, in rooms with walls and blocks inside, a dungeon and an overworld screen, every doorway walked into,
/// the push block's room and the half-water squares of 1:0x33 with the ladder: every press across Link's line
/// (`GameView::press_point`) against the game, held 12 frames: does it move Link that way? The game walks him on or
/// back to the grid point first (asm:Link_ModifyDirOnGridLine cases 5 and 6) and turns him there only where the way
/// is open (asm:Walker_CheckTileCollision), so the mask offers exactly the presses that move him, bar the ones onto
/// a ladder that leads nowhere (`zelda::actions::strands_on_ladder`, 1:0x33's half-water squares); both outcomes occur.
#[test]
fn an_off_grid_press_across_the_line_is_offered_only_where_the_grid_point_lets_it() {
    let (mut offered, mut refused) = (0, 0);
    let states = [("1_44w_0", false), ("d3first_0_1fw_0", false), ("1_22e_0", false), ("d3first_1_33n_0", true)];
    for (state, ladder) in states {
        let Some(mut s) = scan_session(state, ladder) else { return };
        let room = s.state().full_location();
        for spot in spots(&mut s) {
            for d in CARDINALS {
                s.restore(&spot);
                // A push block takes its press held longer than the scan's 12 frames before it slides
                // (`a_push_block_is_pushed_from_off_the_grid`).
                if s.state().press_point(d).is_none() || s.state().is_push_block_direction(d) {
                    continue;
                }
                let mask = s.mask().is_allowed(&Action::new(ActionKind::Move, d, 8).unwrap());
                let stranded = zelda::actions::strands_on_ladder(s.state(), d);
                let (from, label) = (at(&s), format!("{state} at {:?} {}", at(&s), describe(&s)));
                let mut moved = false;
                for _ in 0..12 {
                    s.press(direction_buttons(d), 1);
                    moved |= along(d, from, at(&s)) > 0 || s.state().full_location() != room;
                }
                assert_eq!(mask, moved && !stranded, "{label}: MOVE {}: the mask against the game", d.name());
                if moved { offered += 1 } else { refused += 1 }
            }
        }
    }
    eprintln!("{offered} presses across offered, {refused} refused");
    assert!(offered > 50 && refused > 20, "{offered} {refused}");
}

/// No MOVE onto a ladder that leads nowhere (the 2.0.3.0 review, Dec 8, `zelda::actions::strands_on_ladder`): on
/// the bank of 1:0x33's and 1:0x23's long water, where the stuck games went onto the ladder and back, the mask leaves
/// the MOVE out (the game would make it); one step on, where the ladder crosses or the way is floor, it stays; on
/// 4:0x21's island, where the ladder clip goes on from the ladder, MOVE N onto it stays. On the ladder, short of its
/// far end, the press toward that end is left out too and the way back stays.
#[test]
fn no_move_onto_a_ladder_that_leads_nowhere() {
    let move_ = |d: Direction| Action::new(ActionKind::Move, d, 8).unwrap();
    for (state, x, y, d, offered) in [
        ("d3first_1_33s_0", 152u8, 0x6Du8, Direction::S, false),
        ("d3first_1_33s_0", 168, 0xA5, Direction::N, false),
        ("d3first_1_33s_0", 160, 0x6D, Direction::S, true),
        ("1_23s_0", 176, 0x8D, Direction::W, false),
        ("1_23s_0", 176, 0x7D, Direction::W, true),
        ("4_21s_0", 0x78, 0x85, Direction::N, true),
    ] {
        let Some(mut s) = scan_session(state, true) else { return };
        s.apply_ram(&[(Var::LinkX, x), (Var::LinkY, y), (Var::LinkGridOffset, 0), (Var::LinkDirection, d.value()), (Var::DoorwayDir, 0)]);
        let label = format!("{state} ({x:02X},{y:02X}) MOVE {}", d.name());
        assert!(s.state().can_link_move(d), "{label}: the game makes it");
        assert_eq!(s.mask().is_allowed(&move_(d)), offered, "{label}: {}", s.mask());
        if offered {
            continue;
        }
        // Six frames onto the ladder: on toward its far end left out, back offered.
        s.press(direction_buttons(d), 6);
        assert_ne!(s.state().var(Var::LadderSlot), 0, "{label}: on the ladder");
        let mask = *s.mask();
        assert!(!mask.is_allowed(&move_(d)) && mask.is_allowed(&move_(d.opposite())), "{label}, on the ladder: {mask}");
    }
}

/// Every WAIT D the mask offers away from Link's facing, wherever a scan looks (on and off the grid, in and at the
/// mouth of doorways, by the ladder's water with the ladder, beside gravestones and Armos statues): played as WAIT D 0
/// it turns Link to face D and does nothing else: he moves at most 2 pixels, stays in the room and out of (or in) the
/// doorway he was, lays no ladder and wakes nothing (`zelda::actions::wait_turns`). And off the grid no press across
/// his line is offered: it would walk him on, the grid-point skip's priming press.
#[test]
fn every_offered_wait_turns_link_and_does_nothing_else() {
    let (mut offered, mut refused_across) = (0, 0);
    let states = [
        ("1_44w_0", false),
        ("d3first_0_1fw_0", false),
        ("1_33s_0", true),
        ("4_21s_0", true),
        ("0_21s_0", false),
        ("0_34s_0", false),
    ];
    for (state, ladder) in states {
        let Some(mut s) = scan_session(state, ladder) else { return };
        for spot in spots(&mut s) {
            for d in CARDINALS {
                s.restore(&spot);
                let st = s.state().clone();
                if d == st.link.direction || st.link.direction == Direction::None {
                    continue;
                }
                let wait = Action::new(ActionKind::Wait, d, 0).unwrap();
                if !s.mask().is_allowed(&wait) {
                    refused_across += u32::from(st.press_point(d).is_some());
                    continue;
                }
                let label = format!("{state} at {:?} {}: WAIT {} 0", at(&s), describe(&s), d.name());
                assert!(st.press_point(d).is_none(), "{label}: offered across the line");
                let objects = |v: &zelda::GameView| (1..=11u16).filter(|&k| v.peek(0x34F + k) != 0).count();
                let before = (st.full_location(), st.var(Var::DoorwayDir), st.var(Var::LadderSlot), objects(&st));
                let from = at(&s);
                s.act(wait).unwrap();
                let now = s.state().clone();
                assert_eq!(now.link.direction, d, "{label}: turned");
                let after = (now.full_location(), now.var(Var::DoorwayDir), now.var(Var::LadderSlot), objects(&now));
                assert_eq!(after, before, "{label}: room, doorway, ladder and objects");
                let (dx, dy) = (now.link.position.x - from.0, now.link.position.y - from.1);
                assert!(dx.abs() <= 2 && dy.abs() <= 2, "{label}: moved {dx},{dy}");
                offered += 1;
            }
        }
    }
    eprintln!("{offered} WAIT turns offered; {refused_across} presses across refused");
    assert!(offered > 200 && refused_across > 50, "{offered} {refused_across}");
}

/// The fable review's sequence (Nov 29): `MOVE s 8` from rest on a grid point ends 3 pixels before the next one in
/// one of the skip's cadences, where one frame across the line then `MOVE s` skips the next grid point's tests
/// (mechanics.md "Grid-point skip"). The frame across is a WAIT D 0, and it is not offered: off the grid a press
/// across never turns Link.
#[test]
fn the_skip_priming_press_is_no_wait() {
    let Some(mut s) = scan_session("d3first_0_1fw_0", false) else { return };
    let load = s.snapshot();
    for (heading, across) in [(Direction::E, [Direction::N, Direction::S]), (Direction::N, [Direction::W, Direction::E])]
    {
        s.restore(&load);
        let way = heading.value();
        s.apply_ram(&[(Var::LinkX, 0x60), (Var::LinkY, 0x8D), (Var::LinkGridOffset, 0), (Var::LinkDirection, way)]);
        assert!(s.state().can_link_move(heading), "{heading:?}");
        s.act(Action::new(ActionKind::Move, heading, 8).unwrap()).unwrap();
        assert_ne!(s.state().var(Var::LinkGridOffset), 0, "{heading:?}: off the grid after MOVE 8");
        for d in across {
            let wait = Action::new(ActionKind::Wait, d, 0).unwrap();
            assert!(!s.mask().is_allowed(&wait), "{heading:?}: WAIT {} 0 offered: {}", d.name(), s.mask());
        }
    }
}

/// In a doorway on the screen edge facing into the room (1:0x44's W doorway, X `$00`), a WAIT toward the edge would
/// start the room change (asm:Link_CheckScreenEdge runs in a doorway without the tile test): not offered.
#[test]
fn no_wait_toward_the_screen_edge_from_a_doorway() {
    let Some(mut s) = scan_session("1_44w_0", false) else { return };
    let east = Direction::E.value();
    s.apply_ram(&[(Var::LinkX, 0), (Var::LinkGridOffset, 0), (Var::LinkDirection, east), (Var::DoorwayDir, east)]);
    assert!(!s.mask().is_allowed(&Action::parse("WAIT W 0").unwrap()), "{}", s.mask());
}

/// 1:0x33 and 5:0x47 have squares half floor, half water: going up or down the game's collision test takes the higher
/// tile, water, and with the ladder it lays the ladder and walks Link onto it (asm:Tile_GetAtObjOffset,
/// asm:Link_EndMoveAndAnimate@CheckLadder). The model held them walls (Act58's census: the game walked Link through
/// them); on the grid point and off it the game moves Link that way, and `GameView::can_link_move` says so. All three
/// lead onto water more than one square long, ladders that lead nowhere, so the mask leaves them out (the 2.0.3.0
/// review, Dec 8, `zelda::actions::strands_on_ladder`).
#[test]
fn half_water_squares_take_the_ladder() {
    for (state, x, y, d) in [
        ("d3first_1_33n_0", 152u8, 0x6Du8, Direction::S),
        ("d3first_1_33n_0", 168, 0xA5, Direction::N),
        ("5_47s_0", 40, 0x5D, Direction::S),
    ] {
        let Some(mut s) = scan_session(state, true) else { return };
        let label = format!("{state} ({x:02X},{y:02X}) {}", d.name());
        let east = Direction::E.value();
        s.apply_ram(&[(Var::LinkX, x), (Var::LinkY, y), (Var::LinkGridOffset, 0), (Var::LinkDirection, east), (Var::DoorwayDir, 0)]);
        let on_grid = s.snapshot();
        // Off the grid too: 3 pixels short of the point, 5 past the one before, walking E (case 5 carries him on to
        // the point).
        s.apply_ram(&[(Var::LinkX, x - 3), (Var::LinkGridOffset, 5)]);
        let off_grid = s.snapshot();
        for (spot, where_) in [(on_grid, "on the grid point"), (off_grid, "3 pixels before it")] {
            s.restore(&spot);
            let mask = s.mask().is_allowed(&Action::new(ActionKind::Move, d, 8).unwrap());
            assert!(s.state().can_link_move(d), "{label} {where_}: the MOVE model");
            let from = at(&s);
            let mut moved = false;
            for _ in 0..12 {
                s.press(direction_buttons(d), 1);
                moved |= along(d, from, at(&s)) > 0;
            }
            assert!(moved, "{label} {where_}: the game moves Link that way");
            assert!(!mask, "{label} {where_}: the mask leaves it out");
        }
    }
}

/// The pushes the mask adds are judged from the press point off the grid too: in 1:0x22, 3 pixels E of the grid
/// point above the push block, walking E away from it (case 6 carries Link back), MOVE S is offered and pushes the
/// block.
#[test]
fn a_push_block_is_pushed_from_off_the_grid() {
    let Some(mut s) = scan_session("1_22e_0", false) else { return };
    let east = Direction::E.value();
    s.apply_ram(&[(Var::LinkX, 99), (Var::LinkY, 125), (Var::LinkGridOffset, 3), (Var::LinkDirection, east), (Var::DoorwayDir, 0)]);
    assert_eq!(s.state().press_point(Direction::S), Some((96, 125)));
    assert!(s.state().is_push_block_direction(Direction::S));
    assert!(s.mask().is_allowed(&Action::parse("MOVE S 32").unwrap()), "{}", s.mask());
    act(&mut s, "MOVE S 32");
    act(&mut s, "WAIT S 16");
    act(&mut s, "WAIT S 16");
    assert!(s.nes().peek(0x4CF) >= 1, "BlockPushComplete");
}

/// `GameView::ladder_dead_end` against the game (the 2.0.3.0 review, 1x33, Dec 8): in rooms with water, holding the
/// ladder, at every grid point 8 pixels apart where Link's feet (his lower tile row, the one his walk is tested from)
/// stand on floor and a MOVE lays the ladder, the press held 48 frames stops him on the ladder over the water (16
/// pixels on, 8 laid up) exactly where the rule says it leads nowhere, and takes him on past it everywhere else. Six
/// frames into the press, on the ladder short of its distance-0 point, the rule says the same. 1:0x33's half-water
/// squares (S from (152, $6D), N from (168, $A5)) are among the dead ends; 4:0x30's row of water and 4:0x31's door
/// line among the crossings.
#[test]
fn a_ladder_that_leads_nowhere_is_the_games() {
    let (mut dead, mut crossed) = (0, 0);
    let mut seen = Vec::new();
    for state in ["d3first_1_33s_0", "1_23s_0", "4_30s_0", "4_31w_0", "5_47s_0", "6_39n_0"] {
        let Some(mut s) = scan_session(state, true) else { return };
        let room = s.state().full_location();
        let load = s.snapshot();
        for y in (0x5Du8..=0xBD).step_by(8) {
            for x in (0x20u8..=0xD0).step_by(8) {
                for d in CARDINALS {
                    s.restore(&load);
                    s.apply_ram(&[
                        (Var::LinkX, x),
                        (Var::LinkY, y),
                        (Var::LinkGridOffset, 0),
                        (Var::LinkDirection, d.value()),
                        (Var::DoorwayDir, 0),
                    ]);
                    let st = s.state().clone();
                    let (c, feet) = (i32::from(x) / 8, (i32::from(y) - 0x3D) / 8 + 1);
                    let floor = st.room().is_tile_walkable(c, feet) && st.room().is_tile_walkable(c + 1, feet);
                    if !floor || !st.can_link_move(d) || !st.lays_ladder(i32::from(x), i32::from(y), d) {
                        continue;
                    }
                    let predicted = st.ladder_dead_end(d);
                    let label = format!("{state} ({x:02X},{y:02X}) {}", d.name());
                    let stop: i8 = if d == Direction::N { 8 } else { 16 };
                    let from = at(&s);
                    for frame in 0..48 {
                        s.press(direction_buttons(d), 1);
                        let short = along(d, from, at(&s)) < stop;
                        if frame == 5 && s.state().var(Var::LadderSlot) != 0 && short {
                            assert_eq!(s.state().ladder_dead_end(d), predicted, "{label}: six frames in, on the ladder");
                        }
                    }
                    let stopped = s.state().full_location() == room && along(d, from, at(&s)) == stop;
                    assert_eq!(predicted, stopped, "{label}: the rule against the game (moved {})", along(d, from, at(&s)));
                    if stopped { dead += 1 } else { crossed += 1 }
                    seen.push((state, x, y, d, stopped));
                }
            }
        }
    }
    eprintln!("{dead} ladders that lead nowhere, {crossed} crossings");
    let has = |state: &str, x: u8, y: u8, d: Direction| seen.iter().any(|&(s, sx, sy, sd, stop)| {
        s == state && (sx, sy, sd) == (x, y, d) && stop
    });
    assert!(has("d3first_1_33s_0", 152, 0x6D, Direction::S) && has("d3first_1_33s_0", 168, 0xA5, Direction::N));
    assert!(dead > 10 && crossed > 10, "{dead} {crossed}");
}

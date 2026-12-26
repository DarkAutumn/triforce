//! The power bracelet in the emulator (`zelda::rocks`): every rock of quest 1 (overworld rooms 0x1d, 0x23, 0x49, 0x79)
//! pushed both ways frame by frame against the module's forecast, what appears (the stairs at the room's shortcut spot,
//! the rock at rest, room flag `$20`), the stairs kept on re-entry, no push without the bracelet or in the second
//! quest's rock rooms, the executor's push (`Session::set_rock_pushes`, off by default and inert then), the walk from the
//! room's entry to the push and the stairs, the shortcut cave's three stairs, and the bracelet's pickup under 0x24's
//! Armos.
//!
//! Link is put into a room the way `triforce/probe.py` puts him into a dungeon room: from the game start the room id is
//! set to the target's neighbour and Link walks off that edge, so the game scrolls in and lays out the target from its
//! own data (asm:Room_CalcNextRoomForDoor); the room's monsters are removed so the frames are the push's alone.

mod common;

use common::{Counted, HUNDRED, hundred_part, load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::executor::direction_buttons;
use zelda::objectives::{GameCompletion, ObjectiveKind};
use zelda::rocks::{self, RockTarget};
use zelda::room::Target;
use zelda::{Action, ActionKind, Direction, GameMap, GameView, Interrupt, LoadOptions, MapLocation, Session, Var};

type S = Session<Counted>;

const MODE_PLAY: u8 = 5;
const OBJ_TYPE: u16 = 0x34F;
const ARMOS: u8 = 0x1E;
const BRACELET_ITEM: u8 = 0x14;
/// The room item: object slot `$13` (its ObjX, ObjY, ObjState) and `RoomItemId` (`$AB`).
const ROOM_ITEM: (u16, u16, u16, u16) = (0x70 + 0x13, 0x84 + 0x13, 0xAC + 0x13, 0xAB);
const LEVEL_BLOCK_ATTRS_A: u16 = 0x687E;
const LEVEL_BLOCK_ATTRS_F: u16 = 0x6AFE;

/// Quest 1's rocks: the room, the rock's square, the stairs spot (zelda-asm/docs/levelblock-ow.md; checked here).
const ROCKS: [(u8, (i32, i32), (i32, i32)); 4] = [
    (0x1D, (0x30, 0x90), (0x50, 0x70)),
    (0x23, (0x30, 0x90), (0x40, 0x90)),
    (0x49, (0x30, 0x90), (0x50, 0x70)),
    (0x79, (0x80, 0x90), (0x90, 0x90)),
];

fn session() -> Option<S> {
    Some(Session::new(Counted(open_core()?, 0), Arc::new(GameMap::builtin())))
}

fn describe(s: &S) -> String {
    let st = s.state();
    format!(
        "{} mode {:#04x} at ({:#04x}, {:#04x}) offset {} rock {:?}",
        st.full_location(),
        st.mode(),
        st.link.position.x,
        st.link.position.y,
        st.var(Var::LinkGridOffset),
        rocks::rock(st)
    )
}

fn poke(s: &mut S, addr: u16, value: u8) {
    zelda::Nes::poke(s.nes_mut(), addr, value);
}

/// Removes the room's monsters (object slots 1-10; the tile object in slot `$0B` stays).
fn clear_monsters(s: &mut S) {
    for slot in 1..=10u16 {
        poke(s, OBJ_TYPE + slot, 0);
    }
    s.apply_ram(&[]);
}

/// Presses `buttons` until a room change has run and Link plays again (at most 400 frames).
fn press_through_scroll(s: &mut S, buttons: u8) {
    let mut left = false;
    for _ in 0..400 {
        s.press(buttons, 1);
        let mode = s.state().mode();
        left |= mode != MODE_PLAY;
        if left && mode == MODE_PLAY {
            return;
        }
    }
    panic!("no room change: {}", describe(s));
}

/// The X Link crosses the S edge by: the S passage on the rock's side of the room (0x1d's W part is walled off from its
/// E part, which the passage at X `$70` leads into; 0x23's rock lies W of its middle wall).
fn entry_x(room: u8) -> u8 {
    match room {
        0x1D => 0x20,
        0x23 => 0x60,
        _ => 0x70,
    }
}

/// Link playing in overworld room `room` (quest 1, from `start.state`), scrolled in from its S neighbour (from its W
/// one in the bottom row) on the rock's side ([`entry_x`]), the monsters removed, the bracelet held or not.
fn enter(room: u8, bracelet: bool) -> Option<S> {
    Some(enter_in(session()?, room, bracelet))
}

/// [`enter`] in the session `s`, whose map may be a route's.
fn enter_in(mut s: S, room: u8, bracelet: bool) -> S {
    s.load(&load_named_state("start"), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    let (source, x, y, way) = if room + 0x10 < 0x80 {
        (room + 0x10, entry_x(room), 0x3D, Direction::N)
    } else {
        (room - 1, 0xF0, 0x8D, Direction::E)
    };
    s.apply_ram(&[(Var::Location, source), (Var::LinkX, x), (Var::LinkY, y), (Var::LinkGridOffset, 0)]);
    press_through_scroll(&mut s, direction_buttons(way));
    assert_eq!((s.state().level(), s.state().location()), (0, room), "{}", describe(&s));
    clear_monsters(&mut s);
    s.apply_ram(&[(Var::PowerBracelet, u8::from(bracelet))]);
    s
}

/// Leaves the room by its S edge (W in the bottom row) and comes back in.
fn leave_and_return(s: &mut S) {
    let room = s.state().location();
    let (out, back, spot_out, spot_back) = if room + 0x10 < 0x80 {
        (Direction::S, Direction::N, (entry_x(room), 0xDD), (entry_x(room), 0x3D))
    } else {
        (Direction::W, Direction::E, (0x00, 0x8D), (0xF0, 0x8D))
    };
    for (way, (x, y)) in [(out, spot_out), (back, spot_back)] {
        s.apply_ram(&[(Var::LinkX, x), (Var::LinkY, y), (Var::LinkGridOffset, 0)]);
        clear_monsters(s);
        press_through_scroll(s, direction_buttons(way));
    }
    assert_eq!(s.state().location(), room, "{}", describe(s));
    clear_monsters(s);
}

fn place(s: &mut S, x: i32, y: i32, facing: Direction) {
    s.apply_ram(&[
        (Var::LinkX, x as u8),
        (Var::LinkY, y as u8),
        (Var::LinkDirection, facing.value()),
        (Var::LinkGridOffset, 0),
    ]);
}

fn tile_at(state: &GameView, x: i32, y: i32) -> u8 {
    state.room().tile(x / 8, (y - 0x40) / 8)
}

fn spot_y(rock_y: i32, way: Direction) -> i32 {
    if way == Direction::N { rock_y + 0x0D } else { rock_y - 0x13 }
}

/// Presses `way` from a standing start at the push spot, frame by frame, checking the forecast on every frame: the
/// frame the slide starts, the frames left of it ([`rocks::slide_frames_left`]), that Link does not move on a frame the
/// sliding rock blocks him, and the frame it ends. Returns that frame.
fn push_by_frames(s: &mut S, way: Direction) -> u32 {
    let at = s.state().clone();
    let (start, done) = rocks::push_forecast(&at, way).unwrap_or_else(|| panic!("no push {way:?}: {}", describe(s)));
    let mut started = None;
    for frame in 1..=80u32 {
        let before = s.state().clone();
        let left = rocks::slide_frames_left(&before);
        let blocked = rocks::link_blocked_by_slide(&before);
        // From the press's second frame on, the press shows in `ObjInputDir`: the forecast from here is a held press's.
        if frame >= 3 && rocks::rock(&before).is_some_and(|r| r.sliding.is_none()) {
            let (s1, d1) = rocks::push_forecast(&before, way).expect("still a push");
            assert_eq!((frame - 1 + s1, frame - 1 + d1), (start, done), "frame {frame}: the held press's forecast");
        }
        let after = s.press(direction_buttons(way), 1).clone();
        let rock = rocks::rock(&after);
        if started.is_none() && rock.is_some_and(|r| r.sliding.is_some()) {
            started = Some(frame);
            assert_eq!(rock.unwrap().sliding, Some(way), "frame {frame}");
        }
        if let Some(left) = left {
            match left {
                1 => assert!(rock.is_none(), "frame {frame}: the slide should have ended: {}", describe(s)),
                _ => assert_eq!(rocks::slide_frames_left(&after), Some(left - 1), "frame {frame}: {}", describe(s)),
            }
        }
        if blocked {
            assert_eq!(after.link.position, before.link.position, "frame {frame}: Link moved beside the sliding rock");
        }
        if rock.is_none() {
            assert_eq!(started, Some(start), "the slide's first frame");
            assert_eq!(frame, done, "the slide's last frame");
            return frame;
        }
    }
    panic!("the slide never ended: {}", describe(s));
}

/// What a finished push leaves: the stairs at the shortcut spot, the rock's tile where it came to rest, floor where it
/// stood, room flag `$20`, Link on the rock's old square, and the stairs as the walk's target.
fn check_pushed(s: &S, room: u8, (rx, ry): (i32, i32), (sx, sy): (i32, i32), way: Direction) {
    let st = s.state();
    let rest_y = if way == Direction::N { ry - 0x10 } else { ry + 0x10 };
    assert_eq!(tile_at(st, sx, sy), zelda::room::STAIRS_TOP_LEFT_TILE, "{room:#04x} {way:?}: the stairs");
    assert_eq!(tile_at(st, rx, rest_y), rocks::ROCK_TILE, "{room:#04x} {way:?}: the rock at rest");
    assert_eq!(tile_at(st, rx, ry), rocks::FLOOR_TILE, "{room:#04x} {way:?}: its old square");
    assert!(rocks::stairs_shown(st) && rocks::stairs_flag(st, room), "{room:#04x} {way:?}");
    assert_eq!(rocks::targets(st), [RockTarget::Stairs(rocks::stairs_tile(st).unwrap())], "{room:#04x} {way:?}");
    assert_eq!((st.link.position.x, st.link.position.y), (rx, 0x8D), "{room:#04x} {way:?}: Link behind it");
}

/// Every rock of quest 1 slides both ways with the bracelet, frame for frame as `rocks` forecasts it (the third frame
/// of a fresh press starts it; 31 frames of slide up, 32 down), and leaves its stairs at the room's shortcut spot.
#[test]
fn every_q1_rock_slides_both_ways_as_forecast() {
    for (room, (rx, ry), stairs) in ROCKS {
        for way in [Direction::N, Direction::S] {
            let Some(mut s) = enter(room, true) else { return };
            let st = s.state().clone();
            assert!(rocks::secret_applies(&st), "{room:#04x}");
            let rock = rocks::movable(&st).unwrap_or_else(|| panic!("{room:#04x}: {}", describe(&s)));
            assert_eq!((rock.x, rock.y, rock.sliding), (rx, ry, None), "{room:#04x}");
            assert_eq!(tile_at(&st, rx, ry), rocks::ROCK_TILE, "{room:#04x}");
            assert_eq!(rocks::stairs_spot(&st), Some(stairs), "{room:#04x}");
            assert!(!rocks::stairs_shown(&st) && !rocks::stairs_flag(&st, room), "{room:#04x}");
            let spot = rocks::push_spots(&st).into_iter().find(|p| p.direction == way).expect("a push spot");
            assert_eq!((spot.x, spot.y), (rx, spot_y(ry, way)), "{room:#04x} {way:?}");
            assert!(rocks::targets(&st).contains(&RockTarget::Push(spot)), "{room:#04x} {way:?}");
            place(&mut s, spot.x, spot.y, way);
            let at = s.state().clone();
            assert!(rocks::is_push_direction(&at, way) && !rocks::is_push_direction(&at, way.opposite()));
            assert_eq!(rocks::push_forecast(&at, way), Some((3, if way == Direction::N { 34 } else { 35 })));
            push_by_frames(&mut s, way);
            check_pushed(&s, room, (rx, ry), stairs, way);
        }
    }
}

/// Without the bracelet no press moves a rock of quest 1, from either side, and nothing is offered to push it.
#[test]
fn no_rock_moves_without_the_bracelet() {
    for (room, (rx, ry), stairs) in ROCKS {
        for way in [Direction::N, Direction::S] {
            let Some(mut s) = enter(room, false) else { return };
            place(&mut s, rx, spot_y(ry, way), way);
            let st = s.state().clone();
            assert!(rocks::rock(&st).is_some() && rocks::movable(&st).is_none(), "{room:#04x}");
            assert!(rocks::push_way(&st).is_none() && rocks::push_spots(&st).is_empty() && rocks::targets(&st).is_empty());
            s.press(direction_buttons(way), 64);
            let st = s.state();
            let rock = rocks::rock(st).expect("the rock stays");
            assert_eq!((rock.x, rock.y, rock.sliding), (rx, ry, None), "{room:#04x} {way:?}");
            assert_ne!(tile_at(st, stairs.0, stairs.1), zelda::room::STAIRS_TOP_LEFT_TILE, "{room:#04x} {way:?}");
            assert!(!rocks::stairs_flag(st, room), "{room:#04x} {way:?}");
        }
    }
}

/// The rocks of 0x09, 0x11 and 0x1b are the second quest's secrets: in quest 1 they never move, bracelet or not.
#[test]
fn the_second_quests_rocks_never_move_in_the_first() {
    for room in rocks::Q2_ROCK_ROOMS {
        for way in [Direction::N, Direction::S] {
            let Some(mut s) = enter(room, true) else { return };
            let st = s.state().clone();
            let rock = rocks::rock(&st).unwrap_or_else(|| panic!("{room:#04x}: {}", describe(&s)));
            assert!(!rocks::secret_applies(&st) && rocks::movable(&st).is_none(), "{room:#04x}");
            place(&mut s, rock.x, spot_y(rock.y, way), way);
            assert!(rocks::push_way(s.state()).is_none(), "{room:#04x}");
            s.press(direction_buttons(way), 64);
            let after = rocks::rock(s.state()).expect("the rock stays");
            assert_eq!((after.x, after.y, after.sliding), (rock.x, rock.y, None), "{room:#04x} {way:?}");
            assert!(!rocks::stairs_flag(s.state(), room), "{room:#04x} {way:?}");
        }
    }
}

/// Room flag `$20` keeps the stairs: on every later entry they are laid out again at the shortcut spot, the rock is back
/// on its own square, and it slides again as the first time. In 0x23 and 0x79 the rock back home closes the ring of
/// rocks around the stairs, so the walk's targets are the push spots again; in 0x1d and 0x49 the stairs.
#[test]
fn the_stairs_stay_and_the_rock_comes_back_on_reentry() {
    for (room, (rx, ry), stairs) in ROCKS {
        let Some(mut s) = enter(room, true) else { return };
        place(&mut s, rx, spot_y(ry, Direction::N), Direction::N);
        push_by_frames(&mut s, Direction::N);
        leave_and_return(&mut s);
        let st = s.state().clone();
        let rock = rocks::rock(&st).expect("the rock is back");
        assert_eq!((rock.x, rock.y, rock.sliding), (rx, ry, None), "{room:#04x}");
        assert_eq!(tile_at(&st, rx, ry), rocks::ROCK_TILE, "{room:#04x}");
        assert!(rocks::stairs_shown(&st) && rocks::stairs_flag(&st, room), "{room:#04x}");
        let tile = rocks::stairs_tile(&st).unwrap();
        let reached = st.room().wavefront(&[Target::Tile(tile)], &[], &[], false).get(st.press_tile()).is_some();
        let ringed = matches!(room, 0x23 | 0x79);
        assert_eq!(reached, !ringed, "{room:#04x}: the stairs walled in by the ring");
        let expected: Vec<RockTarget> = if ringed {
            rocks::push_spots(&st).into_iter().map(RockTarget::Push).collect()
        } else {
            vec![RockTarget::Stairs(tile)]
        };
        assert!(!expected.is_empty());
        assert_eq!(rocks::targets(&st), expected, "{room:#04x}");
        place(&mut s, rx, spot_y(ry, Direction::S), Direction::S);
        push_by_frames(&mut s, Direction::S);
        check_pushed(&s, room, (rx, ry), stairs, Direction::S);
    }
}

fn moving(d: Direction, duration: u8) -> Action {
    Action::new(ActionKind::Move, d, duration).unwrap()
}

/// With the bracelet a walk up or down the rock's column pushes it the frame Link comes within reach, from anywhere on
/// the column (from two squares beyond the push spot: the slide starts on the press's 12th frame from below and 13th
/// from above, and ends after its 43rd and 45th). With the session's switch on, MOVEs from there play exactly those
/// frames: the walk-in MOVE is held behind the slide once it starts, the next follow it, the last ends with it.
#[test]
fn a_walk_up_the_rocks_column_pushes_it() {
    let (room, (rx, ry), stairs) = ROCKS[1];
    for (way, from_y, start, done) in
        [(Direction::N, ry + 0x0D + 0x10, 12, 43), (Direction::S, ry - 0x13 - 0x10, 13, 45)]
    {
        let Some(mut s) = enter(room, true) else { return };
        place(&mut s, rx, from_y, way);
        assert!(rocks::push_forecast(s.state(), way).is_none(), "{way:?}: out of reach");
        let mut started = None;
        let mut finished = None;
        for frame in 1..=80u32 {
            let after = s.press(direction_buttons(way), 1).clone();
            match rocks::rock(&after) {
                Some(r) if r.sliding.is_some() && started.is_none() => started = Some(frame),
                None => {
                    finished = Some(frame);
                    break;
                }
                _ => {}
            }
        }
        assert_eq!((started, finished), (Some(start), Some(done)), "{way:?}");
        check_pushed(&s, room, (rx, ry), stairs, way);

        let mut s = enter(room, true).unwrap();
        s.set_rock_pushes(true);
        place(&mut s, rx, from_y, way);
        let (mut frames, mut moves) = (0, 0);
        while rocks::rock(s.state()).is_some() {
            assert!(s.mask().is_allowed(&moving(way, 16)), "{way:?} after {frames} frames: {}", describe(&s));
            let change = s.act(moving(way, 16)).unwrap();
            assert_ne!(change.interrupt, Some(Interrupt::Wall), "{way:?}: no stall behind the rock");
            frames += change.frames;
            moves += 1;
            assert!(moves <= 4, "{way:?}: {}", describe(&s));
        }
        assert_eq!(frames, done, "{way:?}: the MOVEs played the press's frames");
        check_pushed(&s, room, (rx, ry), stairs, way);
    }
}

/// The session's switch toggled on and off again leaves nothing behind: the mask and a MOVE N from below are those of a
/// session that never touched it (with it off, today's play: no MOVE into the rock from above, and a MOVE N from below
/// stops two still frames after the rock starts, which slides on by itself). That off is yesterday's executor is the
/// regression gate's (the corpus replays and the teachers' evaluations against the `hundred` build). With it on, MOVE S
/// is offered from above, and MOVEs held behind the rock end on the frame its slide does: as many frames as the
/// forecast, Link behind it.
#[test]
fn the_executor_pushes_only_when_asked() {
    let (room, (rx, ry), stairs) = ROCKS[1];
    let Some(mut fresh) = enter(room, true) else { return };
    let mut toggled = enter(room, true).unwrap();
    toggled.set_rock_pushes(true);
    toggled.set_rock_pushes(false);
    for way in [Direction::N, Direction::S] {
        for s in [&mut fresh, &mut toggled] {
            place(s, rx, spot_y(ry, way), way);
        }
        assert_eq!(format!("{}", fresh.mask()), format!("{}", toggled.mask()), "{way:?}");
        assert_eq!(fresh.mask().is_allowed(&moving(way, 16)), way == Direction::N, "{way:?}: today's mask");
    }
    // Today's MOVE N 16 from below: the push starts, Link stands still behind it, the MOVE ends; the slide goes on.
    place(&mut fresh, rx, spot_y(ry, Direction::N), Direction::N);
    place(&mut toggled, rx, spot_y(ry, Direction::N), Direction::N);
    let a = fresh.act(moving(Direction::N, 16)).unwrap();
    let b = toggled.act(moving(Direction::N, 16)).unwrap();
    assert_eq!((a.frames, a.interrupt), (b.frames, b.interrupt));
    assert_eq!(fresh.state().ram()[..], toggled.state().ram()[..], "the switch left nothing behind");
    assert_eq!(a.interrupt, Some(Interrupt::Wall), "today: the MOVE stalls behind the rock ({} frames)", a.frames);
    assert!(rocks::rock(fresh.state()).is_some_and(|r| r.sliding == Some(Direction::N)), "{}", describe(&fresh));

    for way in [Direction::N, Direction::S] {
        let mut s = enter(room, true).unwrap();
        s.set_rock_pushes(true);
        place(&mut s, rx, spot_y(ry, way), way);
        assert!(s.mask().is_allowed(&moving(way, 16)), "{way:?}: offered with the switch");
        assert!(!s.mask().is_allowed(&moving(way.opposite(), 16)) || s.state().can_link_move(way.opposite()));
        let (_, done) = rocks::push_forecast(s.state(), way).unwrap();
        let mut frames = 0;
        let mut moves = 0;
        loop {
            assert!(s.mask().is_allowed(&moving(way, 16)), "{way:?} after {frames} frames: {}", describe(&s));
            let change = s.act(moving(way, 16)).unwrap();
            frames += change.frames;
            moves += 1;
            if rocks::rock(s.state()).is_none() {
                assert_eq!(change.interrupt, None, "{way:?}: the last MOVE ends with the slide");
                break;
            }
            assert!(moves < 4, "{way:?}: {}", describe(&s));
        }
        assert_eq!(frames, done, "{way:?}: the MOVEs played the forecast's frames");
        check_pushed(&s, room, (rx, ry), stairs, way);
    }
}

/// The walk's next MOVE toward `targets` by the room's path search (8 pixels, or to the next grid point), None when
/// Link is on one of them, or no way.
fn step_toward(s: &S, targets: &[Target], avoid: &[zelda::Tile]) -> Option<Action> {
    let st = s.state();
    let room = st.room();
    let wavefront = room.wavefront(targets, avoid, &[], false);
    let here = st.press_tile();
    let distance = wavefront.get(here)?;
    if distance == 0 {
        return None;
    }
    let (x, y) = (st.link.position.x, st.link.position.y);
    let action = |d: Direction| {
        let (along, back) = match d {
            Direction::W => (x.rem_euclid(8), true),
            Direction::E => (x.rem_euclid(8), false),
            Direction::N => ((y - 0x3D).rem_euclid(8), true),
            _ => ((y - 0x3D).rem_euclid(8), false),
        };
        let pixels = match (along, back) {
            (0, _) => 8,
            (a, true) => a,
            (a, false) => 8 - a,
        };
        moving(d, if pixels <= 6 { 4 } else { 8 })
    };
    let mut best: Option<(i32, Action)> = None;
    for d in [Direction::N, Direction::S, Direction::W, Direction::E] {
        let (dx, dy) = match d {
            Direction::N => (0, -1),
            Direction::S => (0, 1),
            Direction::W => (-1, 0),
            _ => (1, 0),
        };
        let walked = room.can_move(here.0, here.1, d) && s.mask().is_allowed(&action(d));
        if let Some(to) = wavefront.get((here.0 + dx, here.1 + dy)).filter(|_| walked)
            && to < distance
            && best.as_ref().is_none_or(|(b, _)| to < *b)
        {
            best = Some((to, action(d)));
        }
    }
    best.map(|(_, a)| a)
}

/// Walks to `target` (MOVEs by [`step_toward`]) until Link stands on it, the room or mode changes, or `stop` holds.
fn walk_to_until(s: &mut S, target: zelda::Tile, avoid: &[zelda::Tile], stop: impl Fn(&GameView) -> bool) {
    let (room, mode) = (s.state().location(), s.state().mode());
    for _ in 0..200 {
        if s.state().location() != room || s.state().mode() != mode || stop(s.state()) {
            return;
        }
        match step_toward(s, &[Target::Tile(target)], avoid) {
            Some(action) => {
                s.act(action).unwrap();
            }
            None => {
                assert_eq!(s.state().press_tile(), target, "no way to {target:?}: {}", describe(s));
                return;
            }
        }
    }
    panic!("never reached {target:?}: {}", describe(s));
}

fn walk_to(s: &mut S, target: zelda::Tile) {
    walk_to_until(s, target, &[], |_| false);
}

/// Walks onto the stairs at `target` ([`walk_to`]); stopped short of their grid point along the last line (the path
/// search counts Link there already), walks on along it: Link's walk ends each step on a grid point
/// (asm:Obj_MoveByQSpeed), and the game takes the stairs on the frame he stands on theirs (asm:Warp_CheckUnderLink).
fn walk_onto(s: &mut S, target: zelda::Tile, avoid: &[zelda::Tile]) {
    let (room, mode) = (s.state().location(), s.state().mode());
    walk_to_until(s, target, avoid, |_| false);
    for _ in 0..4 {
        let st = s.state();
        if st.location() != room || st.mode() != mode || st.var(Var::LinkGridOffset) == 0 {
            return;
        }
        let facing = st.link.direction;
        s.act(moving(facing, 4)).unwrap();
    }
}

/// Link's spot coming out of a cave or the shortcut stairs into overworld room `room` (asm:Room_EnterCommon:
/// X = attribute A's high nibble, Y = attribute F bits 2-0 times `$10` plus `$4D`).
fn exit_spot(st: &GameView, room: u8) -> (i32, i32) {
    let a = st.peek(LEVEL_BLOCK_ATTRS_A + u16::from(room));
    let f = st.peek(LEVEL_BLOCK_ATTRS_F + u16::from(room));
    (i32::from(a & 0xF0), i32::from(f & 7) * 0x10 + 0x4D)
}

/// From overworld play in a rock room, follows the room's rock targets ([`rocks::targets`]) with the session's switch
/// on until Link is in the shortcut cave: the walk to a push spot it reaches and the push (MOVEs held behind the
/// slide), then the walk onto the stairs. The room's monsters are removed first.
fn follow_targets_into_cave(s: &mut S) {
    let room = s.state().location();
    s.set_rock_pushes(true);
    clear_monsters(s);
    for _ in 0..4 {
        if rocks::in_shortcut_cave(s.state()) {
            return;
        }
        let st = s.state().clone();
        let targets = rocks::targets(&st);
        let reached = |t: &RockTarget| {
            let tile = match t {
                RockTarget::Push(spot) => spot.tile(),
                RockTarget::Stairs(tile) => *tile,
            };
            st.room().wavefront(&[Target::Tile(tile)], &[], &[], false).get(st.press_tile()).is_some()
        };
        match targets.iter().find(|t| reached(t)) {
            Some(RockTarget::Push(spot)) => {
                // A walk up or down the rock's column on the way pushes it (`rocks` module doc): then the push goes
                // on from there, the way it slides.
                walk_to_until(s, spot.tile(), &[], |st| rocks::rock(st).is_none_or(|r| r.sliding.is_some()));
                if rocks::rock(s.state()).is_some_and(|r| r.sliding.is_none()) {
                    // The walk may stop short of the grid point (off the grid along its last line): the push is
                    // judged from where the press across carries Link (`GameView::press_point`).
                    let st = s.state();
                    let at = st.press_point(spot.direction).unwrap_or((st.link.position.x, st.link.position.y));
                    assert_eq!(at, (spot.x, spot.y), "{room:#04x}: on the push spot: {}", describe(s));
                    assert!(rocks::is_push_direction(st, spot.direction), "{room:#04x}: {}", describe(s));
                }
                while let Some(rock) = rocks::rock(s.state()) {
                    let way = rock.sliding.unwrap_or(spot.direction);
                    assert!(s.mask().is_allowed(&moving(way, 16)), "{room:#04x}: {}", describe(s));
                    s.act(moving(way, 16)).unwrap();
                }
                assert!(rocks::stairs_shown(s.state()), "{room:#04x}: {}", describe(s));
            }
            Some(RockTarget::Stairs(tile)) => walk_onto(s, *tile, &[]),
            None => panic!("{room:#04x}: no target reached ({targets:?}): {}", describe(s)),
        }
    }
    panic!("{room:#04x}: not in the shortcut cave: {}", describe(s));
}

/// From each rock room's entry the walk reaches a push spot (by the room's path search, MOVEs played by the executor
/// with the session's switch on), pushes the rock, walks onto the stairs it reveals and takes them into the shortcut
/// cave; there stairs 1, 2 and 3 each lead to the room that many places on in the shortcut list, where Link comes out
/// at that room's exit spot facing down, its flag `$20` set and its stairs shown beside its rock; from there the rock's
/// targets lead back into the cave (in 0x23 and 0x79 by a push first: the rock closes the ring around the stairs).
#[test]
fn the_rocks_stairs_lead_through_the_shortcut_cave() {
    for (room, _, _) in ROCKS {
        let Some(mut s) = enter(room, true) else { return };
        follow_targets_into_cave(&mut s);
        let st = s.state().clone();
        assert!(rocks::in_shortcut_cave(&st), "{room:#04x}: in the shortcut cave: {}", describe(&s));
        assert_eq!(st.location(), room, "{room:#04x}: the cave keeps the room id");
        let cave = s.snapshot();
        for n in 1..=3 {
            s.restore(&cave);
            let to = rocks::shortcut_destination(s.state(), room, n).expect("a shortcut room");
            let x = rocks::SHORTCUT_STAIRS_X[n - 1];
            // Along the stairs' row the walk would take any stairs it crosses: it keeps off the other two.
            let stairs = |x: i32| zelda::Position::new(x, rocks::SHORTCUT_STAIRS_Y).tile();
            let others: Vec<zelda::Tile> =
                rocks::SHORTCUT_STAIRS_X.iter().filter(|&&other| other != x).map(|&other| stairs(other)).collect();
            walk_onto(&mut s, stairs(x), &others);
            let st = s.state().clone();
            assert_eq!((st.level(), st.location(), st.mode()), (0, to, MODE_PLAY), "{room:#04x} stairs {n}: {}", describe(&s));
            assert_eq!((st.link.position.x, st.link.position.y), exit_spot(&st, to), "{room:#04x} stairs {n}");
            assert_eq!(st.link.direction, Direction::S, "{room:#04x} stairs {n}");
            assert!(rocks::stairs_flag(&st, to) && rocks::stairs_shown(&st), "{room:#04x} stairs {n}: {}", describe(&s));
            assert!(rocks::rock(&st).is_some_and(|r| r.sliding.is_none()), "{room:#04x} stairs {n}: its rock");
            // And on again: the rock's targets (in a ringed room the push first) lead back into the shortcut cave.
            follow_targets_into_cave(&mut s);
            assert!(rocks::in_shortcut_cave(s.state()), "{room:#04x} stairs {n}: back in: {}", describe(&s));
        }
    }
}

/// The 100% route's shortcut out of 0x23 by its objective alone (`GameCompletion`): from the W part it leads to a push
/// spot, the rock pushed (the session's switch is its map's), onto the stairs, in the shortcut cave to the middle ones
/// (the step's exit N) and out into 0x79 and E to 0x7a, every room change the objective's.
#[test]
fn the_routes_objective_takes_the_shortcut_from_0x23_to_0x79() {
    let map = hundred_part(
        "
  - {level: 0, room: '0x23', specialist: ow-lynel, entry: S, exit: cave}
  - {level: 0, room: '0x23', in_cave: true, specialist: ow-lynel, entry: S, exit: N}
  - {level: 0, room: '0x79', specialist: ow-tektite, entry: cave, exit: E}
  - {level: 0, room: '0x7a', specialist: ow-tektite, entry: W, exit: terminal}
",
    );
    assert!(map.pushes_rocks);
    let Some(core) = open_core() else { return };
    let mut s = enter_in(Session::new(Counted(core, 0), map.clone()), 0x23, true);
    let mut gc = GameCompletion::new(map.clone(), HUNDRED, Some(0)).unwrap();
    let mut objective = gc.objectives(None, s.state());
    let mut rooms = vec![s.state().full_location()];
    let mut prev = s.state().clone();
    let mut pushed = 0;
    for _ in 0..200 {
        // The shortcut cave's old man stays: he holds Link until his text is out, and lets him go.
        if !s.state().in_cave() {
            clear_monsters(&mut s);
        }
        let state = s.state().clone();
        let before = std::mem::replace(&mut objective, gc.objectives(Some(&prev), &state));
        if state.full_location() != prev.full_location() {
            assert!(
                zelda::objectives::exit_is_correct(&map, &prev, &before, state.full_location()),
                "{} -> {}",
                prev.full_location(),
                state.full_location()
            );
            rooms.push(state.full_location());
        }
        prev = state.clone();
        if state.location() == 0x7A {
            break;
        }
        let push = rocks::push_way(&state)
            .or_else(|| rocks::rock(&state).and_then(|r| r.sliding).filter(|&way| rocks::follows_slide(&state, way)));
        let targets: Vec<Target> = objective.pbrs_targets.iter().copied().collect();
        let action = match push.filter(|_| objective.kind == ObjectiveKind::Cave) {
            Some(way) => {
                pushed += 1;
                moving(way, 16)
            }
            None => step_toward(&s, &targets, &[]).unwrap_or(moving(state.link.direction, 4)),
        };
        assert!(s.mask().is_allowed(&action), "{action:?} masked: {}", describe(&s));
        s.act(action).unwrap();
    }
    let at = |room: u8, in_cave: bool| MapLocation::new(0, room, in_cave);
    assert_eq!(rooms, [at(0x23, false), at(0x23, true), at(0x79, false), at(0x7A, false)], "{}", describe(&s));
    assert!(pushed > 0, "the rock was pushed");
}

/// The mask offers the MOVE into 0x24's statue from either side on the 100% route alone, whose own game.yaml entry says
/// the room's treasure lies under it: on every other route the statue is the wall it was.
#[test]
fn the_mask_offers_the_bracelets_armos_on_its_own_route() {
    let shared = Arc::new(GameMap::builtin());
    for (map, offered) in [(shared.route_map(HUNDRED), true), (shared.route_map("d3first"), false)] {
        let Some(core) = open_core() else { return };
        let mut s = enter_in(Session::new(Counted(core, 0), map), 0x24, false);
        for (x, way) in [(0xD0, Direction::E), (0xF0, Direction::W)] {
            place(&mut s, x, 0x7D, way);
            assert_eq!(s.mask().is_allowed(&moving(way, 8)), offered, "from X {x:#04x}: {}", describe(&s));
        }
    }
}

/// The bracelet itself: 0x24's Armos at X `$E0`, Y `$80` (asm:Armos_SecretXs) wakes when Link presses into it from its
/// W side, and when its fade-in is over the room item is the bracelet (item `$14`) on its square; walking onto it sets
/// `InvBracelet`, after which the rocks move.
#[test]
fn the_bracelet_lies_under_0x24s_armos() {
    let Some(mut s) = enter(0x24, false) else { return };
    let (ax, ay) = (0xE0, 0x80);
    assert_eq!(tile_at(s.state(), ax, ay) & 0xFC, 0xC0, "an Armos statue: {}", describe(&s));
    place(&mut s, ax - 0x10, ay - 3, Direction::E);
    let woke = (0..30).any(|_| {
        s.press(direction_buttons(Direction::E), 1);
        (1..=11u16).any(|slot| s.state().peek(OBJ_TYPE + slot) == ARMOS)
    });
    assert!(woke, "the Armos woke: {}", describe(&s));
    // Its fade-in (`$3F` frames from the touch): then the room item (slot `$13`) is the bracelet, active (state 0).
    let mut item = None;
    for _ in 0..0x60 {
        s.press(0, 1);
        let st = s.state();
        let (x, y, state, id) = ROOM_ITEM;
        if st.peek(id) == BRACELET_ITEM && st.peek(state) == 0 {
            item = Some((i32::from(st.peek(x)), i32::from(st.peek(y))));
            break;
        }
    }
    let (ix, iy) = item.unwrap_or_else(|| panic!("no bracelet item: {}", describe(&s)));
    assert_eq!((ix, iy), (ax, ay), "the bracelet lies on the statue's square");
    for slot in 1..=11u16 {
        if s.state().peek(OBJ_TYPE + slot) == ARMOS {
            poke(&mut s, OBJ_TYPE + slot, 0);
        }
    }
    place(&mut s, ax, ay - 3, Direction::E);
    for _ in 0..60 {
        if s.state().var(Var::PowerBracelet) != 0 {
            break;
        }
        s.press(0, 1);
    }
    assert_eq!(s.state().var(Var::PowerBracelet), 1, "taken: {}", describe(&s));
}

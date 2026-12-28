//! Round 36: the dock warp (docs/routes/d3first.md "The wrong warps"). A whirlwind carrying Link, in the water on a
//! raft dock's row W of the dock, over the dock's trigger lands him one row above the whirlwind's stand-in room
//! (`zelda::game_map::dock_landing`): 0x55 -> 0x34 by Level 4's whirlwind, 0x3f -> 0x31 by Level 7's. The engine plays
//! it from the dock after the raft's ride down: MOVE S off the trigger, the block clip N into the water
//! (`zelda::clips::dock_clip_at`), RECORDER with every play the index needs (`Executor::run_warp`), offered only
//! while the session has a dock warp (`Session::set_warp`).
//!
//! SETUP (RAM writes, the tests are about the warp's mechanics): the room's monsters and their shots are removed
//! before every action (a Zora's fireball interrupts the clip or the plays; the live-monster tries are
//! docs/routes/d3first-walks-c.md §2).
#![cfg(feature = "zcore")]

mod common;

use common::{Counted, load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;
use std::sync::Arc;
use zelda::clips::{dock_clip_at, dock_spot};
use zelda::game_map::{dock_landing, dock_level};
use zelda::objectives::{GameCompletion, ObjectiveKind, route_entry};
use zelda::whirlwind::{LEVEL_INDEX, Plan, SUMMONED, TELEPORTING, Warp, dock_plan, whirlwind};
use zelda::{Action, Direction, GameMap, GameView, LoadOptions, MapLocation, Session, Var};

type S = Session<Counted>;

fn ow(room: u8) -> MapLocation {
    MapLocation::new(0, room, false)
}

fn allowed(s: &S, text: &str) -> bool {
    s.mask().is_allowed(&Action::parse(text).unwrap())
}

/// Object types kept by [`tidy`] (as `zelda/tests/d8.rs`): the dock, the ladder, the rock wall, the whirlwind, a push
/// block, the pushed gravestone, the burned tree, the flute secret.
const KEEP: [u8; 9] = [0x61, 0x5F, 0x63, 0x2E, 0x68, 0x65, 0x64, 0x5E, 0x33];
const OBJ_TYPE: u16 = 0x34F;

/// Removes the room's monsters and shots (SETUP).
fn tidy(s: &mut S) {
    let types: Vec<(u16, u8)> =
        (1..=11u16).map(|slot| (OBJ_TYPE + slot, s.state().ram()[(OBJ_TYPE + slot) as usize])).collect();
    for (address, t) in types {
        if t != 0 && !KEEP.contains(&t) {
            zelda::Nes::poke(s.nes_mut(), address, 0);
        }
    }
}

fn act(s: &mut S, text: &str) {
    tidy(s);
    s.act(Action::parse(text).unwrap()).unwrap();
}

fn at(s: &S) -> (MapLocation, i32, i32) {
    let st = s.state();
    (st.full_location(), st.link.position.x, st.link.position.y)
}

/// The route's state `name` (Link on the raft into a dock room), with the corrected route's pieces and the index
/// written, played to the end of the ride down: Link on the dock below its trigger, in play.
fn off_the_raft(name: &str, pieces: u8, index: u8) -> Option<S> {
    let core = open_core()?;
    let mut s = Session::new(Counted(core, 0), Arc::new(GameMap::builtin()));
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    s.set_clips(true);
    for _ in 0..100 {
        let st = s.state();
        let (_, row) = st.room().dock().expect("a dock room");
        if st.mode() == 5 && st.link.status == 0 && st.link.position.y > row && st.link.position.y < row + 8 {
            zelda::Nes::poke(s.nes_mut(), LEVEL_INDEX, index);
            s.apply_ram(&[(Var::Triforce, pieces)]);
            return Some(s);
        }
        act(&mut s, "WAIT 4");
    }
    panic!("no end of the ride down: {:?}", at(&s));
}

/// The engine's dock warp from the raft's end to the landing; the frames it took.
fn dock_warp(s: &mut S, level: u8, spot: (i32, i32), landing: u8) {
    s.set_warp(Some(Warp::Dock { level, unaided: false }));
    // On the dock below the trigger: MOVE S only (any other step boards the raft back up).
    assert!(allowed(s, "MOVE S 8") && !allowed(s, "MOVE W 8") && !allowed(s, "MOVE N 8"), "{:?}", at(s));
    act(s, "MOVE S 8");
    // Walk W on the land to the clip's column; there the mask offers CLIP N only.
    for _ in 0..8 {
        if allowed(s, "CLIP N") {
            break;
        }
        act(s, "MOVE W 8");
    }
    assert!(allowed(s, "CLIP N") && !allowed(s, "MOVE W 8") && !allowed(s, "WAIT 4"), "{:?}", at(s));
    assert_eq!(s.state().link.position.x, spot.0, "the clip's column is the spot nearest the dock");
    act(s, "CLIP N");
    assert_eq!(at(s), (s.state().full_location(), spot.0, spot.1), "in the water on the dock's row");
    assert!(allowed(s, "RECORDER") && !allowed(s, "MOVE E 8") && !allowed(s, "WAIT 4"), "RECORDER only");
    act(s, "RECORDER");
    for _ in 0..100 {
        let st = s.state();
        if st.mode() == 5 && st.link.status == 0 && st.full_location() != ow(0x55) && st.full_location() != ow(0x3f) {
            break;
        }
        act(s, "WAIT 4");
    }
    let (location, x, _) = at(s);
    assert_eq!((location, x), (ow(landing), 0x80), "set down in the dock landing");
}

#[test]
fn the_dock_landings_are_the_stand_in_rooms_one_row_up() {
    let landings: Vec<Option<u8>> = (1..=8).map(dock_landing).collect();
    assert_eq!(landings, [Some(0x26), Some(0x2B), Some(0x63), Some(0x34), None, Some(0x11), Some(0x31), Some(0x5C)]);
    assert_eq!((dock_level(ow(0x34)), dock_level(ow(0x31)), dock_level(ow(0x45))), (Some(4), Some(7), None));
    assert_eq!(route_entry(ow(0x55), ow(0x34)), Some("recorder"));
    assert_eq!(route_entry(ow(0x3f), ow(0x31)), Some("recorder"));
    assert_eq!(route_entry(ow(0x45), ow(0x34)), None, "only out of a dock room");
}

/// The clip's tile rule holds exactly where the dock's row is water above land: 0x55's column W of the dock (`$70`;
/// the river beyond) and its W third behind the river (`$20`-`$40`, which the route never reaches), 0x3f's twelve
/// (`$00`-`$58`), from G' up to T, and nowhere E of a dock or in another room.
#[test]
fn the_dock_clip_is_legal_exactly_beside_the_docks() {
    let Some(s) = off_the_raft("d3first_0_55n_v2_0", 0x1F, 3) else { return };
    let room = s.state().room().clone();
    let legal: Vec<i32> = (0..0x100).step_by(8).filter(|&x| dock_clip_at(&room, x, 0x8D).is_some()).collect();
    assert_eq!(legal, [0x20, 0x28, 0x30, 0x38, 0x40, 0x70, 0x78]);
    assert_eq!(dock_spot(&room), Some((0x78, 0x7D)));
    assert!([0x85, 0x8D, 0x95].iter().all(|&y| dock_clip_at(&room, 0x78, y).is_some()));
    assert!(dock_clip_at(&room, 0x78, 0x9D).is_none() && dock_clip_at(&room, 0x78, 0x7D).is_none());
    let Some(s) = off_the_raft("d3first_0_3fn_0", 0x5F, 3) else { return };
    let room = s.state().room().clone();
    let legal: Vec<i32> = (0..0x100).step_by(8).filter(|&x| dock_clip_at(&room, x, 0x8D).is_some()).collect();
    assert_eq!(legal, (0..=0x58).step_by(8).collect::<Vec<i32>>());
    assert_eq!(dock_spot(&room), Some((0x58, 0x7D)));
}

/// 0x55 after the warp to Level 4 (index 3, pieces 1-5): the clip, then N, a turn W, N's opposite: 0x34 at ($80,$8D).
#[test]
fn the_dock_warp_out_of_0x55_lands_at_the_meat() {
    let Some(mut s) = off_the_raft("d3first_0_55n_v2_0", 0x1F, 3) else { return };
    dock_warp(&mut s, 4, (0x78, 0x7D), 0x34);
    assert_eq!(s.state().link.position.y, 0x8D);
    assert_eq!(s.state().peek(LEVEL_INDEX) & 7, 3, "the index back on Level 4");
}

/// 0x3f after 0x2f's heart (index 3, pieces 1-5 and 7): the clip beside the dock, two plays N: 0x31 at ($80,$AD),
/// the index on Level 7.
#[test]
fn the_dock_warp_out_of_0x3f_lands_in_the_graveyard() {
    let Some(mut s) = off_the_raft("d3first_0_3fn_0", 0x5F, 3) else { return };
    dock_warp(&mut s, 7, (0x58, 0x7D), 0x31);
    assert_eq!(s.state().link.position.y, 0xAD);
    assert_eq!(s.state().peek(LEVEL_INDEX) & 7, 6, "the index on Level 7");
}

/// The owner, Dec 3 (2.0.3.0): no dock clip a tile and a half or closer to the screen's W edge
/// (`zelda::clips::DOCK_CLIP_WEST_BOUND`, asm:Link_BorderBounds' inner left bound `$1F`). 0x3f's clip is legal by its
/// tiles from X `$00` (2.0.2.0's stuck runs clipped there with the index already on Level 7, played N, turned W onto
/// the screen edge's bound and scrolled into 0x3e): at `$00`-`$18` neither dock mask offers CLIP N, the helped one
/// MOVE E alone, the unaided one the family's own actions, MOVE E among them; from `$20`, and at the route's `$58`,
/// CLIP N as before. The helped dock from `$00` walks E and warps from `$20` with that index: N, then W, whose B
/// `$20` lets through, into 0x31.
#[test]
fn no_dock_clip_near_the_west_edge() {
    let Some(mut s) = off_the_raft("d3first_0_3fn_0", 0x5F, 6) else { return };
    tidy(&mut s);
    act(&mut s, "MOVE S 8");
    let room = s.state().room().clone();
    // SETUP: Link on the land below the dock's row at grid X `x`, on G (Y `$8D`), between moves (grid offset 0).
    let y = 0x8D;
    let put = |s: &mut S, x: u8| {
        for (address, value) in [(0x70, x), (0x84, y as u8), (0x394, 0)] {
            zelda::Nes::poke(s.nes_mut(), address, value);
        }
        s.apply_ram(&[]);
        assert_eq!(at(s).1, i32::from(x));
    };
    assert_eq!(zelda::clips::DOCK_CLIP_WEST_BOUND, 0x1F);
    for unaided in [false, true] {
        s.set_warp(Some(Warp::Dock { level: 7, unaided }));
        for x in [0x00, 0x08, 0x10, 0x18] {
            put(&mut s, x);
            assert!(dock_clip_at(&room, i32::from(x), y).is_some(), "the tiles allow the clip at ${x:02X}");
            assert!(!allowed(&s, "CLIP N") && allowed(&s, "MOVE E 8"), "unaided {unaided}: {:?}", at(&s));
            assert_eq!(!unaided, !allowed(&s, "MOVE W 8") && !allowed(&s, "WAIT 4"), "unaided {unaided}: {:?}", at(&s));
        }
        for x in [0x20, 0x58] {
            put(&mut s, x);
            assert!(allowed(&s, "CLIP N"), "unaided {unaided}: {:?}", at(&s));
            // Helped: CLIP N alone; unaided: the family's MOVE E too, but on the dock's column (`$58`).
            assert_eq!(!unaided || x == 0x58, !allowed(&s, "MOVE E 8"), "unaided {unaided}: {:?}", at(&s));
        }
    }
    s.set_warp(Some(Warp::Dock { level: 7, unaided: false }));
    put(&mut s, 0x00);
    for _ in 0..8 {
        if allowed(&s, "CLIP N") {
            break;
        }
        act(&mut s, "MOVE E 8");
    }
    assert_eq!(at(&s).1, 0x20, "the helped dock walks E to the westmost clip it offers");
    act(&mut s, "CLIP N");
    assert_eq!((at(&s).1, at(&s).2), (0x20, 0x7D), "in the water on the dock's row");
    act(&mut s, "RECORDER");
    for _ in 0..100 {
        let st = s.state();
        if st.mode() == 5 && st.link.status == 0 && st.full_location() != ow(0x3f) {
            break;
        }
        act(&mut s, "WAIT 4");
    }
    assert_eq!((at(&s).0, at(&s).1), (ow(0x31), 0x80), "set down in the graveyard, not scrolled into 0x3e");
    assert_eq!(s.state().peek(LEVEL_INDEX) & 7, 6, "the index on Level 7");
}

/// Why (`Session::act` plays a refused action all the same): the helped dock's clip taken at 0x3f's X `$00`-`$18`
/// with the index on Level 7 (two plays: N, then one stepping down, facing W) never reaches 0x31; from `$20` it does.
/// Below `$1F` facing W drops the second play's B (asm:Link_FilterInput's inner band) and the whirlwind takes Link
/// with the index on Level 1, to its dock landing 0x26. At `$00` the one-frame turn W is also a W input on the screen
/// edge's bound (asm:Link_CheckScreenEdge): in 2.0.2.0's stuck runs it beat the pickup and the room scrolled into
/// 0x3e; here the pickup comes first.
#[test]
fn the_clip_near_the_west_edge_misses_the_graveyard() {
    for (x, landing) in [(0x00u8, 0x26), (0x08, 0x26), (0x10, 0x26), (0x18, 0x26), (0x20, 0x31)] {
        let Some(mut s) = off_the_raft("d3first_0_3fn_0", 0x5F, 6) else { return };
        tidy(&mut s);
        act(&mut s, "MOVE S 8");
        for (address, value) in [(0x70, x), (0x84, 0x8D), (0x394, 0)] {
            zelda::Nes::poke(s.nes_mut(), address, value);
        }
        s.apply_ram(&[]);
        s.set_warp(Some(Warp::Dock { level: 7, unaided: false }));
        assert_eq!(allowed(&s, "CLIP N"), landing == 0x31, "the clip at ${x:02X}");
        act(&mut s, "CLIP N");
        assert_eq!((at(&s).1, at(&s).2), (i32::from(x), 0x7D), "in the water on the dock's row");
        act(&mut s, "RECORDER");
        for _ in 0..100 {
            let st = s.state();
            if st.mode() == 5 && st.link.status == 0 && st.full_location() != ow(0x3f) {
                break;
            }
            act(&mut s, "WAIT 4");
        }
        assert_eq!(at(&s).0, ow(landing), "the clip at ${x:02X}: {:?}", at(&s));
    }
}

/// Without a dock warp (every route but the step that plays one, d2first's dock rooms among them) no N clip is
/// offered on the overworld and the dock's mask is the game's.
#[test]
fn no_dock_clip_without_the_dock_warp() {
    let Some(mut s) = off_the_raft("d3first_0_55n_v2_0", 0x1F, 3) else { return };
    assert!(allowed(&s, "MOVE W 8") || allowed(&s, "MOVE N 8"), "the game's mask on the dock");
    act(&mut s, "MOVE S 8");
    for _ in 0..4 {
        act(&mut s, "MOVE W 8");
        assert!(!allowed(&s, "CLIP N"), "{:?}", at(&s));
    }
}

/// The dock warp gives way to a hit coming (round 36): on the dock, SWORD S only while a monster stands on the land
/// the step off it ends on (a red Octorok's touch there knocks Link back onto the dock and the raft takes him up); on
/// the water spot, WAIT only while a shot is in the air; the clip is never held back.
#[test]
fn the_dock_warp_gives_way_to_a_hit_coming() {
    const OBJ_X: u16 = 0x70;
    const OBJ_Y: u16 = 0x84;
    let Some(mut s) = off_the_raft("d3first_0_55n_v2_0", 0x1F, 3) else { return };
    tidy(&mut s);
    s.set_warp(Some(Warp::Dock { level: 4, unaided: false }));
    let place = |s: &mut S, kind: u8, x: u8, y: u8| {
        for (address, value) in [(OBJ_TYPE + 1, kind), (OBJ_X + 1, x), (OBJ_Y + 1, y)] {
            zelda::Nes::poke(s.nes_mut(), address, value);
        }
        s.apply_ram(&[]);
    };
    place(&mut s, 0x07, 0x7E, 0x8D);
    assert!(allowed(&s, "SWORD S") && !allowed(&s, "MOVE S 8"), "a red Octorok below the dock: {:?}", at(&s));
    place(&mut s, 0, 0, 0);
    assert!(allowed(&s, "MOVE S 8") && !allowed(&s, "SWORD S"), "the land clear");
    act(&mut s, "MOVE S 8");
    for _ in 0..8 {
        if allowed(&s, "CLIP N") {
            break;
        }
        act(&mut s, "MOVE W 8");
    }
    place(&mut s, 0x55, 0xC0, 0x7D);
    assert!(allowed(&s, "CLIP N") && !allowed(&s, "WAIT 4"), "a shot in the air does not hold the clip: {:?}", at(&s));
    place(&mut s, 0, 0, 0);
    act(&mut s, "CLIP N");
    place(&mut s, 0x55, 0xC0, 0x7D);
    assert!(allowed(&s, "WAIT 4") && !allowed(&s, "RECORDER"), "on the water spot: {:?}", at(&s));
    place(&mut s, 0, 0, 0);
    assert!(allowed(&s, "RECORDER"));
}

/// FableNoops (Nov 28): shoved on the dock (a hit knocks Link S off it), the dock masks wait the shove out, aided or
/// unaided: the mask is the game's own, one MOVE the shove's way of its duration and no WAIT (`Executor::run_shove`
/// plays any timed action as the shove). Before, the aided mask offered MOVE S alone, of every duration, and the
/// unaided one added MOVE S of every duration to the shove's.
#[test]
fn a_shove_on_the_dock_takes_the_dock_masks_off() {
    let Some(mut s) = off_the_raft("d3first_0_55n_v2_0", 0x1F, 3) else { return };
    tidy(&mut s);
    let on_dock = at(&s);
    zelda::Nes::poke(s.nes_mut(), 0xC0, 0x84);
    zelda::Nes::poke(s.nes_mut(), 0xD3, 0x20);
    s.apply_ram(&[]);
    s.set_warp(None);
    let plain = *s.mask();
    let moves: Vec<_> = ["N", "S", "W", "E"]
        .iter()
        .flat_map(|d| [4, 8, 16, 32].map(|u| format!("MOVE {d} {u}")))
        .filter(|a| plain.is_allowed(&Action::parse(a).unwrap()))
        .collect();
    assert!(moves.len() == 1 && moves[0].starts_with("MOVE S") && !allowed(&s, "WAIT 4"), "{moves:?} {on_dock:?}");
    for unaided in [false, true] {
        s.set_warp(Some(Warp::Dock { level: 4, unaided }));
        assert_eq!(*s.mask(), plain, "unaided {unaided}: the shove's mask");
    }
    act(&mut s, &moves[0]);
    assert_eq!(s.state().var(Var::LinkShoveDir), 0, "the MOVE played the shove out");
    assert!(at(&s).2 > on_dock.2, "shoved S off the dock: {:?}", at(&s));
}

/// Plays `text` until Link is in another room (the raft's ride, a walk off the edge), at most `tries` times; (the
/// state before the change, the state after).
fn until_room_changes(s: &mut S, text: &str, tries: usize) -> (Arc<GameView>, Arc<GameView>) {
    let from = s.state().full_location();
    for _ in 0..tries {
        let prev = s.state().clone();
        act(s, text);
        if s.state().full_location() != from {
            return (prev, s.state().clone());
        }
    }
    panic!("still in {from} after {tries} × {text}: {:?}", at(s));
}

/// A walked state's view in play (its load gains control of Link).
fn view(name: &str) -> Option<Arc<GameView>> {
    let core = open_core()?;
    let mut s = Session::new(Counted(core, 0), Arc::new(GameMap::builtin()));
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    Some(s.state().clone())
}

/// [`view`] of a walked state with the `StepProgress` of `like` written in (the triforce pieces, the sword, the bow,
/// the raft, the ladder, the recorder, the ring, the arrows): the door's room as Link would come to it at `like`'s
/// point of the route, for a door whose walked state is of an earlier point (0x64's and 0x65's are d3first's first
/// visit).
fn view_like(name: &str, like: &GameView) -> Option<Arc<GameView>> {
    let core = open_core()?;
    let mut s = Session::new(Counted(core, 0), Arc::new(GameMap::builtin()));
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    let vars = [Var::Triforce, Var::Sword, Var::Bow, Var::Raft, Var::StepLadder, Var::Whistle, Var::Ring, Var::Arrows];
    let values: Vec<(Var, u8)> = vars.iter().map(|&v| (v, like.var(v) as u8)).collect();
    Some(s.apply_ram(&values).clone())
}

/// CaveReentry (Dec 17): a missed whirlwind at 0x3f's dock (d3first step 189, the second dock warp; the whirlwind came
/// and went, `IsWhirlwindSummoned` still set: the room's edges are retreats) sends Link out of the room and straight
/// back. N by the raft into 0x2f, the room is off the route and its objective is 0x3f again, never step 186's take-any
/// cave (2.0.4.0: 4-16% of the games that reach the step walked into the empty cave and out, about 480 frames). S into
/// 0x4f and back into 0x3f from S, the whirlwind step is played again, never step 185's crossing N.
#[test]
fn a_missed_dock_warp_at_0x3f_leads_straight_back() {
    const ROUTE: &str = "d3first";
    let Some(mut s) = off_the_raft("d3first_0_3fn_0", 0x5F, 3) else { return };
    let map = Arc::new(GameMap::builtin()).route_map(ROUTE);
    let step = map.routes[ROUTE].iter().position(|st| st.location() == ow(0x3f) && st.exit == "recorder").unwrap();
    let mut gc = GameCompletion::new(map, ROUTE, Some(step)).unwrap();
    let objective = gc.objectives(None, s.state());
    assert_eq!(objective.next_rooms, [ow(0x31)].into(), "the dock warp to the graveyard");

    // The whirlwind came and went.
    zelda::Nes::poke(s.nes_mut(), SUMMONED, 1);
    s.apply_ram(&[]);
    let here = s.state().clone();
    let objective = gc.objectives(Some(&here), &here);
    assert!(objective.retreats.contains(&ow(0x2f)) && objective.retreats.contains(&ow(0x4f)), "{objective:?}");

    // N by the raft: 0x2f from S is off the route, its target 0x3f.
    let (prev, state) = until_room_changes(&mut s, "MOVE N 8", 40);
    assert_eq!(state.full_location(), ow(0x2f));
    let objective = gc.objectives(Some(&prev), &state);
    assert_eq!(gc.step(), None, "not step 186 (0x2f from S, into the cave)");
    assert_ne!(objective.kind, ObjectiveKind::Cave);
    assert_eq!(objective.next_rooms, [ow(0x3f)].into(), "{objective:?}");

    // Back S by the raft: the whirlwind step, a whirlwind to come again (`IsWhirlwindSummoned` set again in 0x2f, so
    // that it is 0x3f's entry that clears it: asm:Room_EnterCommon zeroes $300-$51F).
    zelda::Nes::poke(s.nes_mut(), SUMMONED, 1);
    let (prev, state) = until_room_changes(&mut s, "MOVE S 8", 40);
    assert_eq!(state.full_location(), ow(0x3f));
    let objective = gc.objectives(Some(&prev), &state);
    assert_eq!((gc.step(), state.peek(SUMMONED)), (Some(step), 0));
    assert_eq!(objective.next_rooms, [ow(0x31)].into());

    // S into 0x4f and back into 0x3f from S (the walked states of those doors: the same progress).
    let (Some(south), Some(back)) = (view("d3first_0_4fs_0"), view("d3first_0_3fs_0")) else { return };
    let objective = gc.objectives(Some(&state), &south);
    assert_eq!((gc.step(), objective.next_rooms), (None, BTreeSet::from([ow(0x3f)])), "0x4f off the route, back N");
    let objective = gc.objectives(Some(&south), &back);
    assert_eq!(gc.step(), Some(step), "back in from S: the whirlwind step, not step 185 (0x3f from S, out N)");
    assert_eq!(objective.next_rooms, [ow(0x31)].into());
}

/// CaveReentry (Dec 17): the dock warp's RECORDER turns Link to the facing its first play needs
/// (`whirlwind::dock_facing`) before playing it, as the later plays do, so from the water spot both docks land where
/// the route goes whatever way he faces. Played with his own facing, 0x3f's first play facing S or W (left and down
/// step `TeleportingLevelIndex` down, asm:Whirlwind_StepLevelIndex) left the index short of Level 7 after the macro's
/// plays, and the whirlwind set Link down in 0x77 (3 of 221 teachers' games; this test on the old code: S and W in
/// 0x77, N and E in 0x31). 0x55's two plays start either way (up then down, or down then up: the index back on Level
/// 4), so its landing never depended on the facing. From the index on Level 1 at 0x3f one play down (past the
/// missing Level 8) reaches Level 7: there the turn is W.
#[test]
fn the_dock_warps_land_whatever_way_link_faces_on_the_spot() {
    for (name, pieces, index, level, landing) in
        [("d3first_0_3fn_0", 0x5F, 3, 7, 0x31), ("d3first_0_3fn_0", 0x5F, 0, 7, 0x31), ("d3first_0_55n_v2_0", 0x1F, 3, 4, 0x34)]
    {
        for facing in [Direction::N, Direction::S, Direction::W, Direction::E] {
            let Some(mut s) = off_the_raft(name, pieces, index) else { return };
            let dock = s.state().full_location();
            s.set_warp(Some(Warp::Dock { level, unaided: true }));
            act(&mut s, "MOVE S 8");
            for _ in 0..8 {
                if allowed(&s, "CLIP N") {
                    break;
                }
                act(&mut s, "MOVE W 8");
            }
            act(&mut s, "CLIP N");
            s.apply_ram(&[(Var::LinkDirection, facing.value())]);
            assert!(allowed(&s, "RECORDER"), "{name} index {index} facing {facing:?}: {}", s.mask());
            act(&mut s, "RECORDER");
            for _ in 0..100 {
                let st = s.state();
                if st.mode() == 5 && st.link.status == 0 && st.full_location() != dock {
                    break;
                }
                act(&mut s, "WAIT 4");
            }
            assert_eq!(s.state().full_location(), ow(landing), "{name} facing {facing:?}: {:?}", at(&s));
        }
    }
}

/// Inputs2051 (Dec 18): a missed whirlwind at 0x55's dock (d3first step 147, the first dock warp) whose retreat goes W
/// (by the wrap into 0x55's W third, then out W) into 0x54. Every room on the way back is off the route, its objective
/// the way to 0x55's dock side: not W along the route's later steps (0x54's step 154, 0x53's 155), nor E into the W
/// third behind the river (game.yaml `wrap_in`), but S through 0x64 and 0x65. A Link who goes on W into 0x53 anyway
/// is off the route there, not on step 155 (0x53 from E, out W): that later step passed over the meat (0x34's shop,
/// step 149) and the arrows (0x44's, 152), and Dungeon 7 ended at the hungry Goriya. Back in 0x55 from S, the
/// whirlwind step. The rooms are entered as the route's walked states of those doors (the same progress).
#[test]
fn a_missed_dock_warp_at_0x55_leads_back_and_skips_nothing() {
    const ROUTE: &str = "d3first";
    let Some(mut s) = off_the_raft("d3first_0_55n_v2_0", 0x1F, 3) else { return };
    let map = Arc::new(GameMap::builtin()).route_map(ROUTE);
    let step = map.routes[ROUTE].iter().position(|st| st.location() == ow(0x55) && st.exit == "recorder").unwrap();
    let mut gc = GameCompletion::new(map, ROUTE, Some(step)).unwrap();
    gc.objectives(None, s.state());
    // The whirlwind came and went; back in the room, none was summoned (the entry clears it).
    let back = s.state().clone();
    zelda::Nes::poke(s.nes_mut(), SUMMONED, 1);
    s.apply_ram(&[]);
    let dock = s.state().clone();
    gc.objectives(Some(&dock), &dock);
    let mut views = std::collections::HashMap::new();
    for (room, name) in [(0x54, "d3first_0_54n_0"), (0x53, "d3first_0_53e_0"), (0x64, "d3first_0_64w_0"), (0x65, "d3first_0_65w_0")] {
        let Some(v) = view_like(name, &back) else { return };
        assert_eq!(v.full_location(), ow(room), "{name}");
        views.insert(room, v);
    }
    let v = |room: u8| views[&room].clone();
    // (from, into, the rooms its objective may lead on to)
    let walk = [
        (dock.clone(), v(0x54), vec![0x64]),
        (v(0x54), v(0x53), vec![0x54, 0x63]),
        (v(0x53), v(0x54), vec![0x64]),
        (v(0x54), v(0x64), vec![0x65]),
        (v(0x64), v(0x65), vec![0x55]),
    ];
    for (from, into, toward) in walk {
        let objective = gc.objectives(Some(&from), &into);
        let here = into.full_location();
        assert_eq!(gc.step(), None, "{here}: off the route while the whirlwind is pending");
        let allowed: BTreeSet<_> = toward.iter().map(|&r| ow(r)).collect();
        assert!(
            !objective.next_rooms.is_empty() && objective.next_rooms.is_subset(&allowed),
            "{here}: the way back to 0x55's dock side, {allowed:?}: {objective:?}"
        );
    }
    let objective = gc.objectives(Some(&v(0x65)), &back);
    assert_eq!(gc.step(), Some(step), "back in 0x55 from S: the whirlwind step");
    assert_eq!(objective.next_rooms, [ow(0x34)].into(), "the dock warp to the meat");
}

/// Both docks, to the water spot with the whirlwind called by hand as the engine calls it (each play facing N for a
/// step up, W for a step down) and `frames` more played: the session, the route's completion at the dock warp's step,
/// the warp's level and its landing. A monster slot in use before (the ones [`tidy`] emptied) gives the whirlwind no
/// spawn cloud; a fresh one, as in the games that lost the warp, does: SETUP with `cloud`, `ObjMetastate` 1 for as many
/// frames as the slot's number.
fn whirlwind_coming(name: &str, frames: u32, cloud: bool) -> Option<(S, GameCompletion, u8, u8)> {
    let (pieces, level, landing) = if name.contains("_3fn") { (0x5F, 7, 0x31) } else { (0x1F, 4, 0x34) };
    let mut s = off_the_raft(name, pieces, 3)?;
    let map = Arc::new(GameMap::builtin()).route_map("d3first");
    let here = s.state().full_location();
    let step = map.routes["d3first"].iter().position(|st| st.location() == here && st.exit == "recorder").unwrap();
    let gc = GameCompletion::new(map, "d3first", Some(step)).unwrap();
    s.set_warp(Some(Warp::Dock { level, unaided: true }));
    act(&mut s, "MOVE S 8");
    for _ in 0..8 {
        if allowed(&s, "CLIP N") {
            break;
        }
        act(&mut s, "MOVE W 8");
    }
    act(&mut s, "CLIP N");
    // SETUP: the recorder on B (`SelectedItemSlot`).
    zelda::Nes::poke(s.nes_mut(), 0x656, zelda::submenu::slot(zelda::ActionKind::Recorder).unwrap());
    s.apply_ram(&[]);
    let mut clouded = false;
    for _ in 0..3 {
        let Plan::Play { facings, .. } = dock_plan(s.state(), level) else { break };
        let face = if facings & Direction::N.value() != 0 { Direction::N } else { Direction::W };
        if s.state().link.direction != face {
            s.press(zelda::executor::direction_buttons(face), 1);
        }
        // As `Executor::play_recorder`: B held a second frame if the first went unread, then the freeze (`FluteTimer`).
        s.press(zelda::executor::buttons::B, 1);
        if s.state().peek(0x3C) == 0 {
            s.press(zelda::executor::buttons::B, 1);
        }
        assert_ne!(s.state().peek(0x3C), 0, "{name}: the recorder plays");
        if cloud && !clouded {
            let slot = (1..=11u16).find(|i| s.state().peek(OBJ_TYPE + i) == zelda::whirlwind::OBJ_WHIRLWIND).unwrap();
            for (address, value) in [(0x405 + slot, 1), (0x28 + slot, slot as u8), (0x70 + slot, 0)] {
                zelda::Nes::poke(s.nes_mut(), address, value);
            }
            s.apply_ram(&[]);
            clouded = true;
        }
        while s.state().peek(0x3C) != 0 {
            tidy(&mut s);
            s.press(0, 1);
        }
    }
    for _ in 0..frames {
        tidy(&mut s);
        s.press(0, 1);
    }
    assert!(matches!(dock_plan(s.state(), level), Plan::Wait { .. }), "{name}: {:?}", dock_plan(s.state(), level));
    Some((s, gc, level, landing))
}

/// Whether the whirlwind that is out can still land Link right (`whirlwind::dock_plan`), against the game, at both
/// docks, from its spawn cloud on: Link stands in the water with `ObjInvincibilityTimer` as a hit leaves it (SETUP) and
/// presses nothing. `Wait` where he lands right, `Missed` where it leaves him behind or takes him to the level's own
/// door, to the frame.
#[test]
fn a_dock_warp_is_lost_exactly_when_the_whirlwind_comes_too_soon_after_a_hit() {
    for name in ["d3first_0_3fn_0", "d3first_0_55n_v2_0"] {
        for cloud in [true, false] {
            let Some((mut s, _, level, landing)) = whirlwind_coming(name, 0, cloud) else { return };
            let dock = s.state().full_location();
            // Hits of 24 counts he recovers from, and those he doesn't.
            let (mut recovered, mut lost, mut wrong) = (0, 0, Vec::new());
            for frames in 0..36 {
                let base = s.snapshot();
                for hurt in [0u8, 1, 2, 7, 12, 18, 21, 23, 24] {
                    s.restore(&base);
                    zelda::Nes::poke(s.nes_mut(), 0x4F0, hurt);
                    s.apply_ram(&[]);
                    let x = whirlwind(s.state()).unwrap().0;
                    let plan = dock_plan(s.state(), level);
                    for _ in 0..900 {
                        let st = s.state();
                        let gone = whirlwind(st).is_none() && st.peek(TELEPORTING) == 0;
                        if gone && st.mode() == 5 && (st.full_location() != dock || st.peek(SUMMONED) != 0) {
                            break;
                        }
                        tidy(&mut s);
                        s.press(0, 1);
                    }
                    let landed = s.state().full_location() == ow(landing);
                    assert!(matches!(plan, Plan::Wait { .. } | Plan::Missed), "{plan:?}");
                    if landed != (plan != Plan::Missed) {
                        wrong.push(format!("frame {frames} x {x} hurt {hurt}: {plan:?} landed {landed}"));
                    }
                    if hurt == 24 {
                        *(if landed { &mut recovered } else { &mut lost }) += 1;
                    }
                }
                s.restore(&base);
                tidy(&mut s);
                s.press(0, 1);
            }
            assert!(wrong.is_empty(), "{name}: {} wrong: {:#?}", wrong.len(), &wrong[..wrong.len().min(12)]);
            // A hit in the water: at 0x3f he lands right only while the whirlwind is in its cloud, at 0x55 also after.
            println!("{name} cloud {cloud}: a hit's 24 counts: {recovered} of 36 frames land right, {lost} don't");
            let can = cloud || name.contains("_55n");
            assert!(lost >= 4 && (recovered >= 4) == can, "{name} {cloud}: {recovered} {lost}");
        }
    }
}

/// The way back into the water from the land below: the block clip from its zone at both docks, on every column W of
/// the dock it is offered on, after a MOVE of every length from where a shot's shove S leaves Link (32 pixels below the
/// row): never longer than `whirlwind::dock_plan` allows for it, 30 frames from the zone and three pixels in two frames
/// to it.
#[test]
fn the_dock_clip_takes_thirty_frames_at_most() {
    let mut longest = 0;
    for name in ["d3first_0_3fn_0", "d3first_0_55n_v2_0"] {
        let Some((mut s, ..)) = whirlwind_coming(name, 0, false) else { return };
        let (spot_x, row) = dock_spot(s.state().room()).unwrap();
        let base = s.snapshot();
        for (x, below, fraction, walk) in (0x20..=spot_x)
            .step_by(8)
            .flat_map(|x| [16, 24, 32].map(|below| (x, below)))
            .flat_map(|(x, below)| [0u8, 0x80].map(|fraction| (x, below, fraction)))
            .flat_map(|(x, below, fraction)| (0..=16).map(move |walk| (x, below, fraction, walk)))
        {
            s.restore(&base);
            s.apply_ram(&[(Var::LinkX, x as u8), (Var::LinkY, (row + below) as u8), (Var::LinkGridOffset, 0)]);
            s.apply_ram(&[(Var::LinkPosFrac, fraction), (Var::LinkDirection, Direction::N.value())]);
            // SETUP: no whirlwind, whose touch would end the clip.
            for slot in 1..=11u16 {
                if s.state().peek(OBJ_TYPE + slot) == zelda::whirlwind::OBJ_WHIRLWIND {
                    zelda::Nes::poke(s.nes_mut(), OBJ_TYPE + slot, 0);
                }
            }
            tidy(&mut s);
            s.press(zelda::executor::direction_buttons(Direction::N), walk);
            if zelda::clips::dock_clip_target(s.state()).is_none() {
                continue;
            }
            let from = s.frame();
            act(&mut s, "CLIP N");
            assert_eq!(s.state().link.position.y, row, "{name} {x} +{below} {fraction:#x} {walk}: {:?}", at(&s));
            longest = longest.max(s.frame() - from);
        }
    }
    assert!((14..=30).contains(&longest), "{longest}");
}

/// A hit as a shot leaves it (SETUP): the shove of 32 pixels toward `shove` and the timer.
fn hit(s: &mut S, shove: Direction) {
    for (address, value) in [(0xC0, 0x80 | shove.value()), (0xD3, 0x20), (0x4F0, 0x18)] {
        zelda::Nes::poke(s.nes_mut(), address, value);
    }
    s.apply_ram(&[]);
}

/// Plays the dock warp's objective from `s` until Link plays in another room, CLIP N taken after `dawdle` WAITs where
/// it is offered: the room. A warp given up is never taken up again in the visit, offers no CLIP and no RECORDER and
/// keeps its landing the exit while the whirlwind is still to pass.
fn by_the_objective(s: &mut S, gc: &mut GameCompletion, level: u8, landing: u8, mut dawdle: u32, what: &str) -> u8 {
    let dock = s.state().full_location();
    let mut prev = s.state().clone();
    let mut gave_up = false;
    for step in 0..400 {
        let state = s.state().clone();
        let away = state.full_location() != dock;
        if away && state.mode() == 5 && state.peek(TELEPORTING) == 0 {
            gc.objectives(Some(&prev), &state);
            return state.full_location().value;
        }
        if away || state.mode() != 5 || state.peek(TELEPORTING) != 0 {
            act(s, "WAIT 4");
            continue;
        }
        let objective = gc.objectives(Some(&prev), &state);
        let plan = dock_plan(&state, level);
        let what = format!("{what} step {step}, {:?}, whirlwind {:?}, {plan:?}", at(s), whirlwind(&state));
        if plan == Plan::Missed {
            let out = zelda::whirlwind::dock_unsafe(&state);
            assert_eq!(objective.next_rooms, if out { [ow(landing)].into() } else { BTreeSet::new() }, "{what}");
            assert!(!objective.retreats.is_empty(), "{what}: {objective:?}");
            assert!(!allowed(s, "CLIP N") && !allowed(s, "RECORDER"), "{what}: {}", s.mask());
            gave_up = true;
        } else {
            assert!(!gave_up, "{what}: given up, then not");
        }
        let targets: Vec<_> = objective.targets.iter().copied().collect();
        let ways = state.room().wavefront(&targets, &[], &[], false);
        let here = state.link.tile();
        let best = [("N", 0, -1), ("S", 0, 1), ("W", -1, 0), ("E", 1, 0)]
            .into_iter()
            .filter(|(d, ..)| allowed(s, &format!("MOVE {d} 4")))
            .filter_map(|(d, x, y)| ways.get((here.0 + x, here.1 + y)).map(|w| (w, d)))
            .min();
        let edge = objective.labels.iter().any(|(_, role)| format!("{role:?}").starts_with("Exit"));
        let action = match (ways.get(here), best) {
            _ if allowed(s, "CLIP N") && dawdle > 0 => {
                dawdle -= 1;
                "WAIT 4".to_owned()
            }
            _ if allowed(s, "CLIP N") => "CLIP N".to_owned(),
            _ if allowed(s, "RECORDER") => "RECORDER".to_owned(),
            _ if zelda::clips::on_dock_spot(&state) && plan != Plan::Missed => "WAIT 4".to_owned(),
            (Some(0), _) if edge => "MOVE N 4".to_owned(),
            // Walker aid: onto the clip's column.
            (Some(0), _) if state.link.position.x % 8 != 0 => "MOVE W 4".to_owned(),
            (Some(0), _) => "WAIT 4".to_owned(),
            (_, Some((_, d))) => format!("MOVE {d} 4"),
            _ => "MOVE S 4".to_owned(),
        };
        prev = state;
        act(s, &action);
    }
    panic!("{what}: still at {:?}", at(s));
}

/// Dec 28 (7 of 1,900 games of 2.1.0.0's network at 0x3f): hit in the water while the whirlwind comes, Link is knocked
/// onto the land and invincible for 48 frames. The objective sent him onto its row, up the dock, where it took him to
/// Level 7's door, off the route. Now it keeps him on the land below the water: the clip is offered while he can still
/// be in the water before the whirlwind touches him, and lands him right however long he lets it be offered; else the
/// warp is lost, and once the whirlwind is by, the raft leads out. Never a wrong landing.
#[test]
fn a_hit_while_the_whirlwind_comes_never_leads_to_a_wrong_landing() {
    let mut landed = 0;
    for name in ["d3first_0_3fn_0", "d3first_0_55n_v2_0"] {
        for (frames, cloud) in (0..36).step_by(3).flat_map(|f| [(f, true), (f, false)]) {
            let Some((mut s, gc, level, landing)) = whirlwind_coming(name, frames, cloud) else { return };
            let raft = s.state().full_location().value - 16;
            hit(&mut s, Direction::S);
            let base = s.snapshot();
            for dawdle in [0, 1, 2, 4] {
                s.restore(&base);
                let what = format!("{name} {frames} cloud {cloud} dawdle {dawdle}");
                let room = by_the_objective(&mut s, &mut gc.clone(), level, landing, dawdle, &what);
                assert!(room == landing || room == raft, "{what}: set down in {room:#x}");
                landed += u32::from(room == landing);
            }
        }
    }
    assert!(landed >= 4, "back in the water in time: {landed}");
}

/// A hit from S or E holds Link in the water (the shove runs into it): he is led out of it exactly when the whirlwind
/// can't land him right any more.
#[test]
fn a_hit_that_leaves_him_in_the_water_leads_him_out_of_it_only_when_the_warp_is_lost() {
    for name in ["d3first_0_3fn_0", "d3first_0_55n_v2_0"] {
        for shove in [Direction::N, Direction::W] {
            let mut right = [0, 0];
            for frames in (0..30).step_by(2) {
                let Some((mut s, mut gc, level, landing)) = whirlwind_coming(name, frames, true) else { return };
                let raft = s.state().full_location().value - 16;
                hit(&mut s, shove);
                let plan = dock_plan(s.state(), level);
                let what = format!("{name} {shove:?} {frames}, {plan:?}");
                let room = by_the_objective(&mut s, &mut gc, level, landing, 0, &what);
                assert_eq!(room, if plan == Plan::Missed { raft } else { landing }, "{what}: {room:#x}");
                right[usize::from(room == landing)] += 1;
            }
            assert!(right.iter().all(|&n| n >= 2), "{name} {shove:?}: {right:?}");
        }
    }
}

/// After a warp lost to a hit at 0x3f, the way out by the raft and back: the same step again, the index already on
/// Level 7 (two plays, away and back), and the engine's plays land him right.
#[test]
fn the_second_visit_after_a_lost_dock_warp_lands_right() {
    let Some((mut s, mut gc, level, landing)) = whirlwind_coming("d3first_0_3fn_0", 12, true) else { return };
    let step = gc.step();
    hit(&mut s, Direction::S);
    assert_eq!(by_the_objective(&mut s, &mut gc, level, landing, 0, "first visit"), 0x2f, "out by the raft");
    s.set_warp(None);
    let (prev, state) = until_room_changes(&mut s, "MOVE S 8", 60);
    assert_eq!(state.full_location(), ow(0x3f));
    gc.objectives(Some(&prev), &state);
    assert_eq!(gc.step(), step, "the whirlwind step again");
    s.set_warp(Some(Warp::Dock { level, unaided: true }));
    for _ in 0..60 {
        let st = s.state();
        if st.mode() == 5 && st.link.status == 0 && st.link.position.y > 0x7D {
            break;
        }
        act(&mut s, "WAIT 4");
    }
    assert!(matches!(dock_plan(s.state(), level), Plan::Play { plays: 2, .. }), "{:?}", dock_plan(s.state(), level));
    assert_eq!(by_the_objective(&mut s, &mut gc, level, landing, 0, "second visit"), landing);
}

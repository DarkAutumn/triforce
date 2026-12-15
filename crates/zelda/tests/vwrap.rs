//! The vertical screen wrap in the real game (`zelda-asm/docs/mechanics.md` "The vertical wrap and the status bar";
//! the owner's 100% route, docs/routes/hundred.md "The tricks"): 0x6b's `CLIP S` puts Link over the status bar at
//! (`$B8`, `$2D`); E along that band into 0x6c, whose wall (columns 10-11) the band's own `CLIP W` gets round (it stops
//! at X `$F8`, from where N and W reach X `$F0` on Y `$05`/`$0D`); E into 0x6d, where walking S stops on Y `$2D` on every
//! column (the barrier) and the block clip S at the band's edge, then E and S, returns him to the play area W of the
//! tree. The engine offers these skips only in a route's rooms marked game.yaml `hud` (`zelda::room::Room::with_hud`).
//!
//! SETUP (RAM writes): Link is put into 0x6b as `scripts/experiments/vwrap_probe.py` does: from `d3first_0_6dn_0` (Link
//! on 0x6d's N bound at (`$C0`, `$3D`)) `RoomId` is set to 0x7b and Up scrolls into 0x6b at (`$C0`, `$DD`); the rooms'
//! monsters are removed by RAM writes where a test says so. The map is the bundled game.yaml with a test routes.yaml
//! naming `hundred` (its rooms 0x6b-0x6d `hud`, the route's own entries).
#![cfg(feature = "zcore")]

mod common;

use common::{Counted, load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::clips::{SkipKind, skip_available, skip_target};
use zelda::executor::buttons::{A, DOWN, LEFT, RIGHT, UP};
use zelda::game_map::{GAME_YAML, ROUTES_YAML};
use zelda::objectives::{GameCompletion, Objective};
use zelda::room::{Target, in_band};
use zelda::{
    Action, ActionKind, Change, Direction, GameMap, LoadOptions, MapLocation, Nes, Session, SessionSnapshot, Var,
};

type S = Session<Counted>;
type Snap = SessionSnapshot<zcore::MachineState>;

const OBJ_TYPE: u16 = 0x34F;
const ROOM_ID: u16 = 0xEB;
/// Link's object state (`$AC`): `$1x` while the sword is out.
const LINK_STATE: usize = 0xAC;

/// The test route: the stretch of the owner's route out of 0x6b (steps 225-227 of the draft), Level 8's first room.
const HUNDRED: &str = "
hundred:
  states: hundred
  steps:
  - {level: 0, room: '0x6b', specialist: ow-moblin, entry: S, exit: E}
  - {level: 0, room: '0x6c', specialist: ow-moblin, entry: W, exit: E}
  - {level: 0, room: '0x6d', specialist: ow-moblin, entry: W, exit: cave, clear: false}
  - {level: 8, room: '0x7e', specialist: stalfos-keese-gel, entry: S, exit: N, clear: true}
";

fn hundred_map() -> Arc<GameMap> {
    let map = GameMap::from_yaml(GAME_YAML, &format!("{ROUTES_YAML}\n{HUNDRED}")).expect("the test routes");
    Arc::new(map).route_map("hundred")
}

fn ow(room: u8) -> MapLocation {
    MapLocation::new(0, room, false)
}

fn act(s: &mut S, text: &str) -> Change {
    s.act(Action::parse(text).unwrap()).unwrap()
}

fn allowed(s: &S, text: &str) -> bool {
    s.mask().is_allowed(&Action::parse(text).unwrap())
}

/// (x, y, offset) of Link.
fn link(s: &S) -> (i32, i32, i32) {
    let st = s.state();
    (st.link.position.x, st.link.position.y, st.var(Var::LinkGridOffset))
}

fn describe(s: &S) -> String {
    let st = s.state();
    format!(
        "{:?} mode {} at ({:#04x}, {:#04x}) offset {} fraction {:#04x} facing {} state {:#04x}",
        st.full_location(),
        st.mode(),
        st.link.position.x,
        st.link.position.y,
        st.var(Var::LinkGridOffset),
        st.var(Var::LinkPosFrac),
        st.var(Var::LinkDirection),
        st.ram()[LINK_STATE]
    )
}

/// Removes every monster (SETUP: `ObjType` of slots 1-11 zeroed) but the tile objects (`$61`-`$65`).
fn clear_monsters(s: &mut S) {
    for slot in 1..=11u16 {
        let kind = s.state().ram()[(OBJ_TYPE + slot) as usize];
        if !(0x61..=0x65).contains(&kind) {
            s.nes_mut().poke(OBJ_TYPE + slot, 0);
        }
    }
    s.apply_ram(&[]);
}

/// Holds `buttons` a frame at a time until `until` holds (at most 400 frames), the monsters removed each frame.
fn press_until(s: &mut S, buttons: u8, until: impl Fn(&S) -> bool) {
    for _ in 0..400 {
        if until(s) {
            return;
        }
        clear_monsters(s);
        s.press(buttons, 1);
    }
    panic!("never got there: {}", describe(s));
}

fn at(x: i32, y: i32) -> impl Fn(&S) -> bool {
    move |s| s.state().mode() == 5 && link(s) == (x, y, 0)
}

/// A session on `map` with clips on, Link in 0x6b at (`$C0`, `$DD`) in play, its monsters removed (SETUP).
fn in_0x6b(map: Arc<GameMap>) -> Option<S> {
    let core = open_core()?;
    let mut s = Session::new(Counted(core, 0), map);
    s.set_clips(true);
    s.load(&load_named_state("d3first_0_6dn_0"), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    press_until(&mut s, 0, |s| s.state().mode() == 5);
    assert_eq!((s.state().full_location(), link(&s).0, link(&s).1), (ow(0x6d), 0xC0, 0x3D), "{}", describe(&s));
    s.nes_mut().poke(ROOM_ID, 0x7B);
    s.apply_ram(&[]);
    press_until(&mut s, UP, |s| s.state().mode() != 5);
    press_until(&mut s, 0, |s| s.state().mode() == 5);
    clear_monsters(&mut s);
    assert_eq!((s.state().full_location(), link(&s).0, link(&s).1), (ow(0x6b), 0xC0, 0xDD), "{}", describe(&s));
    Some(s)
}

/// 0x6b at rest on (`x`, `$C5`), above its bottom opening (X `$B0`-`$D0`), from the arrival.
fn above_the_opening(s: &mut S, x: i32) -> Snap {
    press_until(s, UP, at(0xC0, 0xC5));
    let way = if x < 0xC0 { LEFT } else { RIGHT };
    press_until(s, way, at(x, 0xC5));
    s.snapshot()
}

/// Link over 0x6b's status bar at (`$B8`, `$2D`) by `CLIP S` from (`$B8`, `$C5`).
fn over_the_status_bar(map: Arc<GameMap>) -> Option<S> {
    let mut s = in_0x6b(map)?;
    above_the_opening(&mut s, 0xB8);
    let c = act(&mut s, "CLIP S");
    assert!(c.clip.is_some_and(|clip| clip.completed()), "{:?} {}", c.clip, describe(&s));
    assert_eq!((s.state().full_location(), link(&s)), (ow(0x6b), (0xB8, 0x2D, 0)), "{}", describe(&s));
    Some(s)
}

/// MOVE `d` 8 is offered exactly where 8 frames of the button move Link (the mask against the game).
fn assert_move_mask_matches_the_game(s: &mut S, label: &str) {
    let here = s.snapshot();
    for (d, buttons) in [("N", UP), ("S", DOWN), ("W", LEFT), ("E", RIGHT)] {
        s.restore(&here);
        let offered = allowed(s, &format!("MOVE {d} 8"));
        let before = (s.state().full_location(), link(s));
        clear_monsters(s);
        s.press(buttons, 8);
        let moved = (s.state().full_location(), link(s)) != before || s.state().mode() != 5;
        assert_eq!(offered, moved, "{label}: MOVE {d} offered {offered}, the game moved {moved}: {}", describe(s));
    }
    s.restore(&here);
}

/// The S wrap from 0x6b's bottom (mechanics.md "The vertical wrap and the status bar"): of the opening's five
/// columns only X `$B8` takes Link round: his tests on the way past the bottom read the tile map's next columns
/// (rows 0-1 and 3-9 of columns 24-25) and his own (rows 0-1 of 23-24), open down to Y `$2D`, where row 0 of column 23
/// stops him, over the status bar. `CLIP S` is offered there, from every rest point of the run-up, and its macro ends
/// at (`$B8`, `$2D`) in play, facing S, no room change, the skip counted done S; at `$B0`, `$C0`, `$C8` and `$D0` the
/// game stops him at Y `$E5`, 8 pixels below the bound (row 0 of the next columns is a tree), and no CLIP S is
/// offered. Without the route's `hud` (d3first's map) and with clips off nothing is offered.
#[test]
fn the_s_wrap_from_0x6b_ends_over_the_status_bar_only_from_x_b8() {
    let Some(mut s) = in_0x6b(hundred_map()) else { return };
    let arrival = s.snapshot();
    for x in [0xB0, 0xB8, 0xC0, 0xC8, 0xD0] {
        s.restore(&arrival);
        let rest = above_the_opening(&mut s, x);
        // Every rest point of the zone: Y $C5 (G'' 24 before T), $CD (G'), $D5 (G), $DD (T).
        for y in [0xC5, 0xCD, 0xD5, 0xDD] {
            s.restore(&rest);
            press_until(&mut s, DOWN, at(x, y));
            let target = skip_target(s.state(), Direction::S);
            assert_eq!(target.is_some(), x == 0xB8, "X {x:#04x} Y {y:#04x}: {target:?}");
            assert_eq!(allowed(&s, "CLIP S"), x == 0xB8, "X {x:#04x} Y {y:#04x}");
            assert!(!skip_available(s.state(), Direction::N), "X {x:#04x} Y {y:#04x}: no N wrap at the bottom");
            if let Some(t) = target {
                assert_eq!((t.kind, t.t, t.end), (SkipKind::Wrap, 0xDD, -80), "X {x:#04x} Y {y:#04x}");
                let c = act(&mut s, "CLIP S");
                let clip = c.clip.expect("clip outcome");
                assert!(clip.completed() && clip.presses == 1, "Y {y:#04x}: {clip:?} {}", describe(&s));
                assert_eq!(c.interrupt, None, "Y {y:#04x}");
                assert_eq!((s.state().full_location(), s.state().mode()), (ow(0x6b), 5), "{}", describe(&s));
                assert_eq!((link(&s), s.state().var(Var::LinkDirection)), ((0xB8, 0x2D, 0), 4), "{}", describe(&s));
                let mut stats = zelda::clips::ClipStats::default();
                stats.update(&c);
                assert_eq!((stats.done, stats.done_s), (1, 1));
            }
        }
        // The game by buttons: Down to Y $D8 (offset 3, fraction 0), Right one frame, then Down.
        s.restore(&rest);
        press_until(&mut s, DOWN, |s| link(s) == (x, 0xD8, 3) && s.state().var(Var::LinkPosFrac) == 0);
        s.press(RIGHT, 1);
        press_until(&mut s, DOWN, |s| s.state().mode() == 5 && link(s).2 == 0 && link(s).1 != 0xDD && link(s).1 != 0xD5);
        s.press(DOWN, 90);
        let end = if x == 0xB8 { 0x2D } else { 0xE5 };
        assert_eq!((s.state().full_location(), link(&s)), (ow(0x6b), (x, end, 0)), "X {x:#04x}: {}", describe(&s));
    }
    // Not the route's room: the shared map (d3first's 0x6b, no `hud`) and clips off offer nothing.
    let mut plain = in_0x6b(Arc::new(GameMap::builtin()).route_map("d3first")).unwrap();
    above_the_opening(&mut plain, 0xB8);
    press_until(&mut plain, DOWN, at(0xB8, 0xD5));
    assert!(!skip_available(plain.state(), Direction::S) && !allowed(&plain, "CLIP S"));
    s.restore(&arrival);
    above_the_opening(&mut s, 0xB8);
    press_until(&mut s, DOWN, at(0xB8, 0xD5));
    assert!(allowed(&s, "CLIP S"));
    s.set_clips(false);
    assert!(!allowed(&s, "CLIP S"));
}

/// Over the status bar (mechanics.md "The vertical wrap and the status bar"): at (`$B8`, `$2D`) Link stands in play,
/// drawn over the hearts; his tile tests read the tile map's next column, so the band is walked by the game's own
/// lookup, and the mask agrees with the game at every grid point he walks to along it (and in 0x6c's). The sword
/// swings facing E or W; facing N or S the border mask clears A (Y `$2D` is in the N outer band, which also covers a
/// Link facing S: the side behind him). No monster of 0x6b reaches him there in 900 frames.
#[test]
fn over_the_status_bar_link_walks_by_the_games_lookup_and_swings_only_sideways() {
    let Some(mut s) = over_the_status_bar(hundred_map()) else { return };
    assert!(in_band(link(&s).1));
    let hud = s.snapshot();
    for (face, swings) in [(UP, false), (DOWN, false), (LEFT, true), (RIGHT, true)] {
        s.restore(&hud);
        // Turn on the spot: a one-frame press toward a solid tile, or a step and back.
        s.press(face, 1);
        s.press(0, 2);
        s.press(A, 1);
        s.press(0, 2);
        let state = s.state().ram()[LINK_STATE];
        assert_eq!(state & 0xF0 == 0x10, swings, "facing {face:#04x}: Link state {state:#04x} {}", describe(&s));
    }
    // The mask against the game along the band: E to the screen edge, back W, and on 0x6c's side to its wall.
    s.restore(&hud);
    for _ in 0..12 {
        let label = format!("0x6b {}", describe(&s));
        assert_move_mask_matches_the_game(&mut s, &label);
        if link(&s).0 == 0xF0 {
            break;
        }
        grid_step(&mut s, RIGHT);
    }
    // Monsters alive: 0x6b entered again from 0x6c along the band (its monsters walk in from the edges, none
    // removed), Link back at (B8, 2D): no hit in 900 frames over the status bar.
    s.restore(&hud);
    for _ in 0..400 {
        if s.state().full_location() == ow(0x6c) && s.state().mode() == 5 {
            break;
        }
        s.press(RIGHT, 1);
    }
    for _ in 0..600 {
        if s.state().full_location() == ow(0x6b) && s.state().mode() == 5 && link(&s) == (0xB8, 0x2D, 0) {
            break;
        }
        s.press(LEFT, 1);
    }
    assert_eq!((s.state().full_location(), link(&s)), (ow(0x6b), (0xB8, 0x2D, 0)), "{}", describe(&s));
    let monsters = (1..=11u16).filter(|&slot| s.state().ram()[(OBJ_TYPE + slot) as usize] != 0).count();
    let health = s.state().health();
    for _ in 0..900 {
        s.press(0, 1);
    }
    assert!(monsters > 1, "{monsters} objects in 0x6b");
    assert_eq!((s.state().health(), link(&s)), (health, (0xB8, 0x2D, 0)), "{}", describe(&s));
}

/// E along the band into 0x6c, where its wall (columns 10-11, read on every band row) stops Link at X `$38`; the
/// band's `CLIP W` from X `$10` on Y `$2D` (and `$25`) wraps him to X `$F8` (his W test there reads column 31, a tree:
/// the macro ends at -8), from where N (the reads fall past the tile map, palette bytes: open) and W on Y `$0D` reach X
/// `$F0`, and E changes the room: 0x6d at (`$00`, `$0D`). Not offered from X `$38` (no run-up: the wall), nor E.
#[test]
fn the_band_crosses_0x6c_by_its_w_wrap_into_0x6d() {
    let Some(mut s) = over_the_status_bar(hundred_map()) else { return };
    press_until(&mut s, RIGHT, |s| s.state().full_location() == ow(0x6c) && s.state().mode() == 5);
    press_until(&mut s, 0, |s| s.state().mode() == 5);
    assert_eq!((s.state().full_location(), link(&s)), (ow(0x6c), (0x00, 0x2D, 0)), "{}", describe(&s));
    let entered = s.snapshot();
    for _ in 0..10 {
        if !allowed(&s, "MOVE E 8") {
            break;
        }
        grid_step(&mut s, RIGHT);
    }
    assert_eq!(link(&s), (0x38, 0x2D, 0), "the wall: {}", describe(&s));
    s.press(RIGHT, 60);
    assert_eq!(link(&s), (0x38, 0x2D, 0), "the game agrees: {}", describe(&s));
    assert!(!skip_available(s.state(), Direction::E) && !skip_available(s.state(), Direction::W));
    for y in [0x2D, 0x25] {
        s.restore(&entered);
        press_until(&mut s, RIGHT, at(0x10, 0x2D));
        press_until(&mut s, UP, at(0x10, y));
        let t = skip_target(s.state(), Direction::W).unwrap_or_else(|| panic!("Y {y:#04x}: {}", describe(&s)));
        assert_eq!((t.kind, t.t, t.end), (SkipKind::Wrap, 0x00, -8));
        let c = act(&mut s, "CLIP W");
        assert!(c.clip.is_some_and(|clip| clip.completed()), "{:?} {}", c.clip, describe(&s));
        assert_eq!((s.state().full_location(), link(&s)), (ow(0x6c), (0xF8, y, 0)), "{}", describe(&s));
        assert!(!allowed(&s, "MOVE W 8") && allowed(&s, "MOVE N 8"), "{}", describe(&s));
        assert_move_mask_matches_the_game(&mut s, &format!("0x6c X $F8 Y {y:#04x}"));
        press_until(&mut s, UP, at(0xF8, 0x0D));
        assert!(allowed(&s, "MOVE W 8"), "{}", describe(&s));
        press_until(&mut s, LEFT, at(0xF0, 0x0D));
        assert!(allowed(&s, "MOVE E 8"), "{}", describe(&s));
        press_until(&mut s, RIGHT, |s| s.state().full_location() == ow(0x6d));
        press_until(&mut s, 0, |s| s.state().mode() == 5);
        assert_eq!((s.state().full_location(), link(&s)), (ow(0x6d), (0x00, 0x0D, 0)), "{}", describe(&s));
    }
}

/// 0x6d from the band: E along Y `$0D` to X `$28`, S down columns `$18`-`$28` to Y `$2D`, where walking S stops on
/// every column (row 0 of the tile map, the tree line above the play area: the barrier; 120 frames of Down move
/// nothing, and MOVE S is masked). The block clip S at the band's edge (T = `$2D`) is offered at X `$28` only, where
/// it is the way: 8 pixels in, at Y `$35`, E is open, as it is not on `$2D` (row 9 of column 8). At `$20` the game
/// does it too (by buttons: Y `$35`, then E twice), but E is open on `$2D` already, so the engine leaves it out as it
/// does a dungeon's clip that leads nowhere new; at `$18` it leaves Link shut in. From Y `$35` MOVE E reaches X `$30`
/// and MOVE S the play area (Y `$3D`), then the row W of the tree (Y `$5D`).
#[test]
fn walking_s_stops_at_0x6ds_barrier_and_the_block_clip_returns_link_to_the_play_area() {
    let Some(mut s) = over_the_status_bar(hundred_map()) else { return };
    press_until(&mut s, RIGHT, |s| s.state().full_location() == ow(0x6c) && s.state().mode() == 5);
    press_until(&mut s, RIGHT, at(0x10, 0x2D));
    act(&mut s, "CLIP W");
    press_until(&mut s, UP, at(0xF8, 0x0D));
    press_until(&mut s, LEFT, at(0xF0, 0x0D));
    press_until(&mut s, RIGHT, |s| s.state().full_location() == ow(0x6d) && s.state().mode() == 5 && link(s).2 == 0);
    press_until(&mut s, RIGHT, at(0x28, 0x0D));
    press_until(&mut s, DOWN, at(0x28, 0x2D));
    let edge = s.snapshot();
    for x in [0x18, 0x20, 0x28] {
        s.restore(&edge);
        press_until(&mut s, LEFT, at(x, 0x2D));
        assert!(!allowed(&s, "MOVE S 8"), "X {x:#04x}: {}", describe(&s));
        s.press(DOWN, 120);
        assert_eq!(link(&s), (x, 0x2D, 0), "the barrier at X {x:#04x}: {}", describe(&s));
        for y in [0x1D, 0x25, 0x2D] {
            let way = if y < link(&s).1 { UP } else { DOWN };
            press_until(&mut s, way, at(x, y));
            let t = skip_target(s.state(), Direction::S).map(|t| (t.kind, t.t, t.end));
            assert_eq!(t, (x == 0x28).then_some((SkipKind::Block, 0x2D, -8)), "X {x:#04x} Y {y:#04x}");
            assert_eq!(allowed(&s, "CLIP S"), x == 0x28, "X {x:#04x} Y {y:#04x}");
        }
        if x != 0x28 {
            // The game by buttons: up to (x, 1D), down onto (x, 25) (a full cell: the good fraction), two frames
            // Down, Right one, then Down: Y $35 either way.
            press_until(&mut s, UP, at(x, 0x1D));
            press_until(&mut s, DOWN, at(x, 0x25));
            s.press(DOWN, 2);
            s.press(RIGHT, 1);
            press_until(&mut s, DOWN, |s| link(s).1 == 0x35 && link(s).2 == 0);
            let shut = (allowed(&s, "MOVE E 8"), allowed(&s, "MOVE W 8"), allowed(&s, "MOVE S 8"));
            assert_eq!(shut, (x == 0x20, false, false), "X {x:#04x} at Y $35: {}", describe(&s));
            continue;
        }
        let c = act(&mut s, "CLIP S");
        assert!(c.clip.is_some_and(|clip| clip.completed()), "{:?} {}", c.clip, describe(&s));
        assert_eq!(link(&s), (x, 0x35, 0), "{}", describe(&s));
        assert!(!allowed(&s, "MOVE S 8") && allowed(&s, "MOVE E 8"), "{}", describe(&s));
        press_until(&mut s, RIGHT, at(0x30, 0x35));
        assert!(allowed(&s, "MOVE S 8"), "{}", describe(&s));
        press_until(&mut s, DOWN, at(0x30, 0x3D));
        assert_eq!(s.state().full_location(), ow(0x6d), "{}", describe(&s));
        assert!(!in_band(link(&s).1));
        press_until(&mut s, DOWN, at(0x30, 0x5D));
        assert!(allowed(&s, "MOVE E 8") && allowed(&s, "MOVE W 8"), "the tree's row: {}", describe(&s));
    }
}

/// The N wrap from 0x6b's top (its N opening, X `$C0`, walked up from the arrival): over the bound his tests read rows
/// 9 down to 3 of columns 25-26, row 3 of column 26 is a tree, so he stops at Y `$05`, over the status bar: `CLIP N`
/// is offered there and its macro ends at (`$C0`, `$05`) in play, the skip done N with one press. And Link walked W
/// out of 0x6b's band into 0x6a (no `hud`) is masked by the game's own lookup there too, and offered no CLIP.
#[test]
fn the_n_wrap_from_0x6bs_top_and_a_neighbours_band() {
    let Some(mut s) = in_0x6b(hundred_map()) else { return };
    press_until(&mut s, UP, at(0xC0, 0x5D));
    let t = skip_target(s.state(), Direction::N).map(|t| (t.kind, t.t, t.end));
    assert_eq!(t, Some((SkipKind::Wrap, 0x3D, -56)), "{}", describe(&s));
    let c = act(&mut s, "CLIP N");
    let clip = c.clip.expect("clip outcome");
    assert!(clip.completed() && clip.presses == 1 && clip.direction == Direction::N, "{clip:?} {}", describe(&s));
    assert_eq!((s.state().full_location(), s.state().mode(), link(&s)), (ow(0x6b), 5, (0xC0, 0x05, 0)), "{}", describe(&s));
    // W along the band into 0x6a: up X $B8's column to Y $0D, whose row is open W to the edge.
    let Some(mut s) = over_the_status_bar(hundred_map()) else { return };
    press_until(&mut s, UP, at(0xB8, 0x0D));
    press_until(&mut s, LEFT, |s| s.state().full_location() == ow(0x6a) && s.state().mode() == 5 && link(s).2 == 0);
    assert!(in_band(link(&s).1), "{}", describe(&s));
    assert!(!s.state().room().hud());
    for d in [Direction::N, Direction::S, Direction::W, Direction::E] {
        assert!(!skip_available(s.state(), d), "CLIP {d:?} in 0x6a's band: {}", describe(&s));
    }
    assert_move_mask_matches_the_game(&mut s, "0x6a's band");
}

/// The route's objective through the stretch, with clips (the env's way: the objective's wavefront down to its
/// targets, CLIP where a jump of the path search is the way): from 0x6b's arrival it walks to X `$B8` and wraps S,
/// walks E over the status bar, crosses 0x6c by its W wrap and enters 0x6d on the band; there both of the tree's sides
/// are targets (its burn spots), and the band leads to either: the block clip S at X `$28` onto the play area W of the
/// tree, or the band's own W wrap from its W edge to the screen's E side and down the N opening at X `$C0` to the
/// tree's E side. Every room change is the objective's (`exit_is_correct`); the wavefront holds the band (Link's band
/// tile, `GameView::path_tile`) and reaches him on every decision of the stretch.
#[test]
fn the_routes_objective_walks_the_stretch_through_the_band() {
    let map = hundred_map();
    let Some(mut s) = in_0x6b(map.clone()) else { return };
    let mut gc = GameCompletion::new(map.clone(), "hundred", Some(0)).unwrap();
    gc.set_clips(true);
    let mut prev: Option<Arc<zelda::GameView>> = None;
    let mut objective = gc.objectives(None, s.state());
    let mut clips = Vec::new();
    let mut rooms = vec![s.state().full_location()];
    for _ in 0..600 {
        clear_monsters(&mut s);
        let state = s.state().clone();
        if state.full_location() == ow(0x6d) && state.mode() == 5 && !in_band(link(&s).1) {
            break;
        }
        let before = objective.clone();
        objective = gc.objectives(prev.as_deref(), &state);
        if let Some(p) = &prev
            && p.full_location() != state.full_location()
        {
            assert!(zelda::objectives::exit_is_correct(&map, p, &before, state.full_location()), "{} -> {}",
                p.full_location(), state.full_location());
            rooms.push(state.full_location());
        }
        let action = walk_down(&s, &objective);
        let here = link(&s);
        prev = Some(state.clone());
        let c = s.act(action).unwrap();
        if let Some(clip) = c.clip.filter(|clip| clip.completed()) {
            clips.push((state.full_location(), clip.direction, here));
        }
    }
    assert_eq!(rooms, [ow(0x6b), ow(0x6c), ow(0x6d)], "{}", describe(&s));
    assert!(s.state().full_location() == ow(0x6d) && !in_band(link(&s).1), "the walk ended at {}", describe(&s));
    let kinds: Vec<(MapLocation, Direction)> = clips.iter().map(|c| (c.0, c.1)).collect();
    assert_eq!(kinds[..2], [(ow(0x6b), Direction::S), (ow(0x6c), Direction::W)], "{clips:?}");
    let x = link(&s).0;
    match kinds[2..] {
        [(r, Direction::S)] if r == ow(0x6d) => assert!(x <= 0x90, "W of the tree: {}", describe(&s)),
        [(r, Direction::W)] if r == ow(0x6d) => assert!(x >= 0xA8, "E of the tree: {}", describe(&s)),
        _ => panic!("0x6d's clips: {clips:?}"),
    }
}

/// The objective's next action as the env's target walk takes it (`descend`, `crates/env/tests/vwrap.rs`'s walker):
/// from Link's own tile (`GameView::path_tile`) the walk (MOVE 8 frames, the mask's) or the jump (a CLIP the mask
/// offers) whose landing distance plus its cost is lowest and no more than Link's, walks first on a tie; else WAIT.
fn walk_down(s: &S, objective: &Objective) -> Action {
    let state = s.state();
    let wait = Action::parse("WAIT 4").unwrap();
    if state.mode() != 5 || state.link.status != 0 {
        return wait;
    }
    let targets: Vec<Target> = objective.pbrs_targets.iter().copied().collect();
    let wavefront = state.room().wavefront(&targets, &[], &[], objective.clips);
    let here = state.path_tile();
    let Some(distance) = wavefront.get(here) else {
        panic!("Link off the wavefront at {}: {objective:?}", describe(s));
    };
    let mut best: Option<(i32, Action)> = None;
    for d in [Direction::N, Direction::S, Direction::W, Direction::E] {
        let mv = Action::new(ActionKind::Move, d, 8).unwrap();
        if let Some(to) = wavefront.get(wavefront.step(here, d)).filter(|_| s.mask().is_allowed(&mv))
            && to < distance
            && best.as_ref().is_none_or(|(b, _)| to + 1 < *b)
        {
            best = Some((to + 1, mv));
        }
    }
    for jump in wavefront.jumps_from(here) {
        let clip = Action::new(ActionKind::Clip, jump.direction, 0).unwrap();
        if let Some(to) = wavefront.get(jump.to).filter(|_| s.mask().is_allowed(&clip))
            && to + jump.cost <= distance
            && best.as_ref().is_none_or(|(b, _)| to + jump.cost < *b)
        {
            best = Some((to + jump.cost, clip));
        }
    }
    best.map_or(wait, |(_, a)| a)
}

/// Holds `buttons` until Link stands on the next grid point along them (at most 16 frames).
fn grid_step(s: &mut S, buttons: u8) {
    let start = (s.state().full_location(), link(s));
    press_until(s, buttons, |s| (s.state().full_location(), link(s)) != start && link(s).2 == 0 && s.state().mode() == 5);
}

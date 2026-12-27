//! Round 40: the engine macros of the fresh generation (routes.yaml `macros:`, docs/routes/d3first.md "The engine's
//! macros"; decisions 2026-11-23 "The fresh generation's design calls"). The whirlwinds out of Level 5 (0:0x0b) and
//! Level 6 (0:0x22) as one RECORDER that turns, plays and waits for the pickup (`Warp::Whirlwind`), and the dock warps
//! unaided (`Warp::Dock { unaided: true }`): both masked by Link's position only, never by a monster or a shot, and
//! both off on `d3first` as landed (today's team plays as it was trained).
//!
//! SETUP (RAM writes): monsters and shots are removed (`tidy`) or placed to compare the masks with and without them,
//! and removed before the plays that must land (the live-monster numbers are docs/experiments/round40.md's).
#![cfg(feature = "zcore")]

mod common;

use common::{Counted, HUNDRED, load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::enums::{ActionKind, Direction, Tile};
use zelda::game::GameView;
use zelda::game_map::{GAME_YAML, Macros, ROUTES_YAML};
use zelda::objectives::GameCompletion;
use zelda::room::Target;
use zelda::whirlwind::Warp;
use zelda::{Action, GameMap, LoadOptions, MapLocation, Session, Var};

type S = Session<Counted>;

const ROUTE: &str = "d3first";
/// routes.yaml's `macros:` entry for `d3first` as landed (2.0.0.14: the two whirlwinds on, the docks helped), with
/// nothing on (how the team played before, and the networks' own play), and the fresh generation's (the docks unaided
/// too).
const LANDED: &str = "macros:\n  d3first:\n    whirlwinds: [{level: 0, room: '0x0b'}, {level: 0, room: '0x22'}]\n    \
                      unaided_docks: false\n";
const OFF: &str = "macros:\n  d3first:\n    whirlwinds: []\n    unaided_docks: false\n";
const ON: &str = "macros:\n  d3first:\n    whirlwinds: [{level: 0, room: '0x0b'}, {level: 0, room: '0x22'}]\n    \
                  unaided_docks: true\n    ganon_opening: true\n";

/// The map with `d3first`'s macros entry replaced by `entry`. Round 40 (r40-route, the fresh generation's line of
/// work): routes.yaml carries the fresh generation's entry (`ON`: the docks unaided too), not 2.0.0.14's `LANDED`.
fn map_with(entry: &str) -> Arc<GameMap> {
    assert!(ROUTES_YAML.contains(ON), "routes.yaml's d3first macros entry is the fresh generation's");
    Arc::new(GameMap::from_yaml(GAME_YAML, &ROUTES_YAML.replacen(ON, entry, 1)).unwrap())
}

/// The map with every macro of `d3first` on (the fresh generation's entry).
fn map_on() -> Arc<GameMap> {
    map_with(ON)
}

fn ow(room: u8) -> MapLocation {
    MapLocation::new(0, room, false)
}

const OBJ_TYPE: u16 = 0x34F;
const OBJ_X: u16 = 0x70;
const OBJ_Y: u16 = 0x84;
/// Object types [`tidy`] keeps (as `dock_warp.rs`): the dock, the ladder, the rock wall, the whirlwind, blocks.
const KEEP: [u8; 9] = [0x61, 0x5F, 0x63, 0x2E, 0x68, 0x65, 0x64, 0x5E, 0x33];

/// A session on `state` with the route's completion at the step leaving `room` by the whirlwind, the env's per-step
/// wiring done once ([`Walk::wire`]).
struct Walk {
    s: S,
    gc: GameCompletion,
    prev: Option<Arc<GameView>>,
}

impl Walk {
    fn start(map: &Arc<GameMap>, state: &str, room: u8) -> Option<Walk> {
        Walk::on(map, ROUTE, state, room)
    }

    fn on(map: &Arc<GameMap>, route: &str, state: &str, room: u8) -> Option<Walk> {
        let core = open_core()?;
        let mut s = Session::new(Counted(core, 0), map.clone());
        s.load(&load_named_state(state), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
        s.set_clips(true);
        let step = map.routes[route].iter().position(|st| st.location() == ow(room) && st.exit == "recorder").unwrap();
        let gc = GameCompletion::new(map.clone(), route, Some(step)).unwrap();
        let mut w = Walk { s, gc, prev: None };
        w.wire();
        Some(w)
    }

    /// What the env sets before every decision (`env::chain`'s `update_disabled_kinds`): the objective, the recorder's
    /// facings and the warp.
    fn wire(&mut self) {
        let state = self.s.state().clone();
        self.gc.objectives(self.prev.as_deref(), &state);
        self.s.set_recorder_facings(Some(self.gc.recorder_facings(&state)));
        self.s.set_warp(self.gc.warp(&state));
        self.prev = Some(state);
    }

    fn act(&mut self, text: &str) {
        self.s.act(Action::parse(text).unwrap()).unwrap();
        self.wire();
    }

    fn allowed(&self, text: &str) -> bool {
        self.s.mask().is_allowed(&Action::parse(text).unwrap())
    }

    /// Removes the room's monsters and shots.
    fn tidy(&mut self) {
        for slot in 1..=11u16 {
            let t = self.s.state().ram()[(OBJ_TYPE + slot) as usize];
            if t != 0 && !KEEP.contains(&t) {
                zelda::Nes::poke(self.s.nes_mut(), OBJ_TYPE + slot, 0);
            }
        }
        self.s.apply_ram(&[]);
    }

    fn place(&mut self, kind: u8, x: u8, y: u8) {
        for (address, value) in [(OBJ_TYPE + 1, kind), (OBJ_X + 1, x), (OBJ_Y + 1, y)] {
            zelda::Nes::poke(self.s.nes_mut(), address, value);
        }
        self.s.apply_ram(&[]);
    }

    /// The part of the mask a warp sets: RECORDER, CLIP and MOVE with their directions.
    fn warp_part(&self) -> Vec<bool> {
        let m = self.s.mask();
        [ActionKind::Recorder, ActionKind::Clip, ActionKind::Move]
            .into_iter()
            .flat_map(|k| std::iter::once(m.kind[k.index()]).chain(m.direction[k.index()]))
            .collect()
    }

    /// [`Walk::warp_part`] as Link stands, and with the room's monsters and shots removed (the state put back after).
    fn with_and_without_monsters(&mut self) -> (Vec<bool>, Vec<bool>) {
        let live = self.warp_part();
        let snapshot = self.s.snapshot();
        self.tidy();
        let none = self.warp_part();
        self.s.restore(&snapshot);
        self.wire();
        (live, none)
    }

    /// Waits until Link is in play outside `room`; his room and X.
    fn landing(&mut self, room: u8) -> (MapLocation, i32) {
        for _ in 0..100 {
            let st = self.s.state();
            if st.mode() == 5 && st.link.status == 0 && st.full_location() != ow(room) {
                break;
            }
            self.act("WAIT 4");
        }
        (self.s.state().full_location(), self.s.state().link.position.x)
    }

    /// Waits (monsters removed) for the raft's ride down to end on the dock below its trigger.
    fn ride_down(&mut self) {
        for _ in 0..100 {
            let st = self.s.state();
            let (_, row) = st.room().dock().expect("a dock room");
            if st.mode() == 5 && st.link.status == 0 && st.link.position.y > row && st.link.position.y < row + 8 {
                return;
            }
            self.tidy();
            self.act("WAIT 4");
        }
        panic!("no end of the ride down");
    }
}

/// routes.yaml as landed (2.0.0.14): `d3first` plays its two whirlwinds as macros and its docks helped, and no other
/// route has any macro; the fresh generation's entry turns the unaided docks on too; a room that is no whirlwind
/// step's is refused.
#[test]
fn the_macros_are_a_route_switch_whirlwinds_on_as_landed() {
    let landed = GameMap::builtin();
    assert_eq!(landed.macros[ROUTE].whirlwinds, [ow(0x0b), ow(0x22)].into_iter().collect());
    assert!(landed.macros[ROUTE].unaided_docks, "r40-route: the fresh generation's docks are unaided");
    assert!(landed.macros[ROUTE].ganon_opening, "GanonScout: the opening walk-stab is the engine's");
    assert!(!landed.macros.contains_key("d2first"));
    assert_eq!(map_with(OFF).macros[ROUTE], Macros::default());
    let on = map_on();
    assert_eq!(on.macros[ROUTE].whirlwinds, [ow(0x0b), ow(0x22)].into_iter().collect());
    assert!(on.macros[ROUTE].unaided_docks);
    for room in ["0x45", "0x55"] {
        let bad = ROUTES_YAML.replacen(ON, &ON.replacen("0x0b", room, 1), 1);
        let e = GameMap::from_yaml(GAME_YAML, &bad).unwrap_err().to_string();
        assert!(e.contains("is no whirlwind step's room"), "{room}: {e}");
    }
}

/// Off the networks play the whirlwind by hand: out of Level 6 Link comes out facing down and RECORDER waits for him
/// to face up; on (as landed), it is offered at once (the macro turns him) and is no dock warp's.
#[test]
fn the_switch_decides_who_plays_the_whirlwind() {
    let Some(off) = Walk::start(&map_with(OFF), "d3first_0_22c_0", 0x22) else { return };
    assert_eq!(off.gc.warp(off.s.state()), None);
    assert!(!off.allowed("RECORDER"), "facing down out of Level 6: the network turns first");
    for map in [Arc::new(GameMap::builtin()), map_on()] {
        let Some(on) = Walk::start(&map, "d3first_0_22c_0", 0x22) else { return };
        assert_eq!(on.gc.warp(on.s.state()), Some(Warp::Whirlwind { level: 2 }));
        assert!(on.allowed("RECORDER"), "the macro turns Link itself");
    }
}

/// The macro's RECORDER is masked by Link's position only: wherever he walks in 0x0b and 0x22, with the monsters
/// live, the warp's part of the mask is the same as with them removed.
#[test]
fn the_whirlwind_macro_is_masked_by_position_only() {
    let map = map_on();
    // round 44: d3first has one state per door (chain 0): each room's one state, no longer three chains' variety
    for (state, room) in [("d3first_0_0bc_0", 0x0b), ("d3first_0_22c_0", 0x22)] {
        let Some(mut w) = Walk::start(&map, state, room) else { return };
        let mut offered = 0;
        for step in ["WAIT 4", "MOVE E 8", "MOVE E 8", "MOVE S 8", "WAIT 8", "MOVE W 8", "MOVE W 8", "MOVE W 8",
                     "MOVE N 8", "WAIT 8", "MOVE E 8", "MOVE S 8"]
        {
            let (live, none) = w.with_and_without_monsters();
            assert_eq!(live, none, "{state} at {:?}", (w.s.state().link.position.x, w.s.state().link.position.y));
            offered += usize::from(w.allowed("RECORDER"));
            if w.s.state().full_location() != ow(room) || w.s.state().game_over() || !w.allowed(step) {
                break;
            }
            w.act(step);
        }
        assert!(offered > 0, "{state}: the macro is offered somewhere");
    }
}

/// One RECORDER plays the whole whirlwind (the turn, every play the index needs, the wait): out of Level 5 into
/// 0x45 (Level 4's whirlwind, two plays facing down) and out of Level 6 into 0x3c (Level 2's, a turn up and two).
#[test]
fn one_recorder_plays_the_whole_whirlwind() {
    let map = map_on();
    for (state, room, landing) in [("d3first_0_0bc_0", 0x0b, 0x45), ("d3first_0_22c_0", 0x22, 0x3c)] {
        let Some(mut w) = Walk::start(&map, state, room) else { return };
        w.tidy();
        w.wire();
        assert!(w.allowed("RECORDER"), "{state}");
        w.tidy();
        w.act("RECORDER");
        assert_eq!(w.landing(room), (ow(landing), 0x80), "{state}: set down by one RECORDER");
    }
}

/// The dock warp unaided: no give-way (a monster below the dock, a shot in the air), the plays beside the family's
/// own actions, and the warp's part of the mask the same with and without them; as landed (aided) it is not.
#[test]
fn the_unaided_dock_never_looks_at_monsters() {
    let Some(mut w) = Walk::start(&map_on(), "d3first_0_55n_v2_0", 0x55) else { return };
    w.ride_down();
    w.tidy();
    w.wire();
    assert!(matches!(w.gc.warp(w.s.state()), Some(Warp::Dock { level: 4, unaided: true })));
    // On the dock: MOVE S and the family's own actions; never a step that boards the raft back up.
    let clear = w.warp_part();
    assert!(w.allowed("MOVE S 8") && w.allowed("WAIT 4") && !w.allowed("MOVE W 8") && !w.allowed("MOVE N 8"));
    w.place(0x07, 0x7E, 0x8D);
    assert_eq!(w.warp_part(), clear, "a red Octorok below the dock changes nothing");
    assert!(w.allowed("MOVE S 8"));
    w.tidy();
    w.wire();
    w.act("MOVE S 8");
    for _ in 0..8 {
        if w.allowed("CLIP N") {
            break;
        }
        w.tidy();
        w.act("MOVE W 8");
    }
    assert!(w.allowed("CLIP N") && w.allowed("WAIT 4"), "the clip beside the family's actions");
    w.tidy();
    w.act("CLIP N");
    let clear = w.warp_part();
    assert!(w.allowed("RECORDER") && w.allowed("WAIT 4"), "on the water spot: the plays and a wait");
    w.place(0x55, 0xC0, 0x7D);
    assert_eq!(w.warp_part(), clear, "a shot in the air changes nothing");
    w.tidy();
    w.act("RECORDER");
    assert_eq!(w.landing(0x55).0, ow(0x34), "the warp lands as aided");

    // As landed the dock gives way: a shot in the air takes the plays away.
    // The helped dock is 2.0.0.14's entry (`LANDED`); this branch's routes.yaml has the fresh generation's (round 40).
    let Some(mut aided) = Walk::start(&map_with(LANDED), "d3first_0_55n_v2_0", 0x55) else { return };
    aided.ride_down();
    aided.tidy();
    aided.wire();
    aided.act("MOVE S 8");
    for _ in 0..8 {
        if aided.allowed("CLIP N") {
            break;
        }
        aided.tidy();
        aided.act("MOVE W 8");
    }
    aided.tidy();
    aided.act("CLIP N");
    let clear = aided.warp_part();
    aided.place(0x55, 0xC0, 0x7D);
    assert_ne!(aided.warp_part(), clear, "aided, a shot holds the plays back");
}

/// Noops52 (Nov 27): a MOVE W or E on the dock's land stops on the clip's column only while the clip is offered there,
/// and is not offered where it would stop before its first frame. Once the whirlwind has gone by (none again until
/// the room is entered again) no clip is offered and the column stops nothing: before, Link facing N on it was offered
/// MOVE W and E that ended at once, 887 times in one run.
#[test]
fn the_dock_column_stops_a_move_only_where_the_clip_is_offered() {
    let Some(mut w) = Walk::start(&map_on(), "d3first_0_55n_v2_0", 0x55) else { return };
    w.ride_down();
    w.tidy();
    w.wire();
    w.act("MOVE S 8");
    for _ in 0..8 {
        if w.allowed("CLIP N") {
            break;
        }
        w.tidy();
        w.act("MOVE W 8");
    }
    let (column, _) = zelda::clips::dock_spot(w.s.state().room()).expect("a dock");
    let at = |w: &Walk| (w.s.state().link.position.x, w.s.state().link.position.y);
    let (x, y) = at(&w);
    assert_eq!(x, column, "the walk W stopped on the clip's column");
    assert!(w.allowed("CLIP N") && !w.allowed("MOVE W 8") && !w.allowed("MOVE E 8"), "{}", w.s.mask());
    // The whirlwind gone by: summoned, none out (`whirlwind::Plan::Missed`).
    zelda::Nes::poke(w.s.nes_mut(), zelda::whirlwind::SUMMONED, 1);
    w.s.apply_ram(&[]);
    w.wire();
    assert!(!w.allowed("CLIP N") && w.allowed("MOVE W 8") && w.allowed("MOVE E 8"), "{}", w.s.mask());
    w.act("MOVE W 8");
    assert!(at(&w).0 < x && at(&w).1 == y, "walked W off the column: {:?}", at(&w));
}

/// Puts Link at (`x`, `y`) facing `d`, on the grid, and gives back his tile and the whirlwind step's targets.
fn stand(w: &mut Walk, x: i32, y: i32, d: Direction) -> (Tile, Vec<Target>) {
    let link = [(Var::LinkX, x as u8), (Var::LinkY, y as u8), (Var::LinkDirection, d.value()), (Var::LinkGridOffset, 0)];
    w.s.apply_ram(&link);
    let state = w.s.state().clone();
    let targets = w.gc.objectives(Some(&state), &state).targets.into_iter().collect();
    w.s.set_warp(w.gc.warp(&state));
    (state.link.tile(), targets)
}

/// The 100% route's 0x52, as Link comes in by its N edge (Y `$3D`, facing down): the game drops the B press there, so
/// RECORDER is not offered and the target is the tile one step S, no longer his own (the relay, Dec 26: 1,000 of 1,000
/// games went back N). One step on he may play, his own tile is the target, and one RECORDER lands him in 0x37.
#[test]
fn at_the_edge_he_comes_in_by_the_target_is_where_the_recorder_plays() {
    let map = Arc::new(GameMap::builtin()).route_map(HUNDRED);
    let Some(mut w) = Walk::on(&map, HUNDRED, "hundred_0_52n_0", 0x52) else { return };
    let state = w.s.state().clone();
    let (at, here) = (state.link.position, state.link.tile());
    assert_eq!((at.y, state.link.direction, w.allowed("RECORDER")), (0x3D, Direction::S, false));
    let targets = stand(&mut w, at.x, at.y, Direction::S).1;
    assert_eq!(targets, [Target::Tile((here.0, here.1 + 1))]);
    w.tidy();
    w.act("MOVE S 8");
    let state = w.s.state().clone();
    assert!(state.link.tile().1 > here.1 && state.link.tile().0 == here.0);
    let targets: Vec<_> = w.gc.objectives(Some(&state), &state).targets.into_iter().collect();
    assert_eq!(targets, [Target::Tile(state.link.tile())]);
    assert!(w.allowed("RECORDER"));
    w.tidy();
    w.act("RECORDER");
    assert_eq!(w.landing(0x52).0, ow(0x37));
}

/// In each of the 100% route's whirlwind rooms, on every tile Link can walk to and whichever way he faces: where
/// RECORDER is offered his own tile is the target, elsewhere another tile on which it can be. Any%'s target is his own
/// tile wherever he stands, as its networks learned it.
#[test]
fn no_place_of_a_whirlwind_room_is_a_target_the_recorder_is_not_played_on() {
    let hundred = Arc::new(GameMap::builtin()).route_map(HUNDRED);
    let rooms = [("hundred_0_0bc_0", 0x0b), ("hundred_0_4dc_0", 0x4d), ("hundred_0_52n_0", 0x52)];
    for (state, room) in rooms {
        let Some(mut w) = Walk::on(&hundred, HUNDRED, state, room) else { return };
        w.tidy();
        w.wire();
        let (mut shut, mut open) = (0, 0);
        let from = w.s.state().path_tile();
        let walk = w.s.state().room().step_wavefront(&[Target::Tile(from)]);
        for (tile, d) in (0..22).flat_map(|r| (0..31).map(move |c| (c, r))).flat_map(|t| Direction::CARDINALS.map(|d| (t, d))) {
            if walk.get(tile).is_none() {
                continue;
            }
            let (own, targets) = stand(&mut w, tile.0 * 8, tile.1 * 8 + 0x3D, d);
            assert_eq!((own, targets.len()), (tile, 1));
            let Target::Tile(aim) = targets[0] else { panic!("{targets:?}") };
            if w.allowed("RECORDER") {
                assert_eq!(aim, tile, "{room:#04x} facing {d:?}");
                open += 1;
            } else {
                assert_ne!(aim, tile, "{room:#04x} facing {d:?}");
                let offered = Direction::CARDINALS.into_iter().any(|d| {
                    stand(&mut w, aim.0 * 8, aim.1 * 8 + 0x3D, d);
                    w.allowed("RECORDER")
                });
                assert!(offered, "{room:#04x}: from {tile:?} to {aim:?}");
                // One step off, the way there is the facing he has on arriving.
                if let Some(way) = Direction::CARDINALS.into_iter().find(|d| {
                    let (dx, dy) = d.vector();
                    (tile.0 + dx as i32, tile.1 + dy as i32) == aim
                }) {
                    stand(&mut w, aim.0 * 8, aim.1 * 8 + 0x3D, way);
                    assert!(w.allowed("RECORDER"), "{room:#04x}: from {tile:?} to {aim:?}");
                }
                shut += 1;
            }
        }
        assert!(shut > 0 && open > shut, "{room:#04x}: {shut} shut, {open} open");
    }
    let Some(mut w) = Walk::start(&map_on(), "d3first_0_0bc_0", 0x0b) else { return };
    let (own, targets) = stand(&mut w, 0x70, 0x3D, Direction::S);
    assert_eq!(targets, [Target::Tile(own)]);
}

/// From the W, E and S edges of 0x4d and 0x52 too, one step toward the target and one RECORDER play the whirlwind out: it
/// comes along his row from the left edge, and takes him up before the right one.
#[test]
fn the_whirlwind_takes_him_from_a_spot_beside_every_edge() {
    let map = Arc::new(GameMap::builtin()).route_map(HUNDRED);
    for (state, room, landing, edges) in
        [("hundred_0_4dc_0", 0x4d, 0x74, vec!["E", "W", "N"]), ("hundred_0_52n_0", 0x52, 0x37, vec!["E", "W", "N"])]
    {
        let mut played = Vec::new();
        for inward in [Direction::E, Direction::W, Direction::N] {
            let Some(mut w) = Walk::on(&map, HUNDRED, state, room) else { return };
            w.tidy();
            // Off the corners, where the edge beside him drops the turned press too, on ground the room leads in from.
            let (floor, came) = (w.s.state().room().clone(), w.s.state().link.tile());
            let walk = floor.step_wavefront(&[Target::Tile(came)]);
            let edge: Vec<Tile> = match inward {
                Direction::E => (3..18).map(|r| (0, r)).collect(),
                Direction::W => (3..18).map(|r| (30, r)).collect(),
                _ => (3..28).map(|c| (c, 20)).collect(),
            };
            let (dx, dy) = inward.vector();
            let step = format!("MOVE {} 8", inward.name());
            let stands = |t: Tile| floor.is_tile_walkable(t.0, t.1 + 1) && floor.is_tile_walkable(t.0 + 1, t.1 + 1);
            let there = edge.into_iter().find(|&t| {
                let on = (t.0 + dx as i32, t.1 + dy as i32);
                stands(t) && stands(on) && walk.get(on).is_some() && {
                    stand(&mut w, t.0 * 8, t.1 * 8 + 0x3D, inward);
                    w.allowed(&step)
                }
            });
            if there.is_none() {
                continue;
            }
            assert!(!w.allowed("RECORDER"), "{room:#04x} {inward:?}: the edge drops the press");
            w.act(&step);
            w.tidy();
            assert!(w.allowed("RECORDER"), "{room:#04x} {inward:?} at {:?}", w.s.state().link.position);
            w.act("RECORDER");
            assert_eq!(w.landing(room).0, ow(landing), "{room:#04x} {inward:?}");
            played.push(inward.name());
        }
        assert_eq!(played, edges, "{room:#04x}");
    }
}

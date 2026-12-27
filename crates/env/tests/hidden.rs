//! Observation schema 12 (2.0.3.0: the owner's rulings on the hidden-knowledge audit, Dec 3;
//! docs/observation-2.0.2.0.md "2.0.3.0 (schema 12)") on the route's walked states, each room watched frame by frame
//! through a `Session` (Link's hearts held, so a long watch does not end in a death):
//!
//! - a ringleader room (6x78, five Red Wizzrobes) tells no slot: no `ringleader` column, no monster target, and the
//!   room with two monsters' slots exchanged reads as the same rows exchanged;
//! - a Leever under ground and the Zora before its mound (0x75: two Blue Leevers, a Red one, the Zora; 0x29: four Red
//!   Leevers) are shown where they were last drawn, with no facing, no velocity and no forecast, while RAM's position
//!   moves on, and at their RAM position from the first frame anything of them is drawn (`visible` against the game's
//!   own sprite buffer);
//! - a Red Wizzrobe between appearances likewise (6x78);
//! - the Blue Wizzrobes' shot beat (9x15) is unknown until a shot is seen leaving, then tells the next frame one can
//!   leave on, in 2-frame steps, pinned against the frame counter in RAM;
//! - Ganon's room (9x42) reads the frame counter as schema 11 did, his facing and velocity from RAM while invisible,
//!   and the fight objective aims at his RAM position.
//!
//! Skipped without the ROM.

mod common;

use common::{ZCore, load_named_state, open_core};
use env::observation::{
    ENTITY_CHASE_SIZE, ENTITY_CONTACT_SIZE, ENTITY_SHOOTER_SIZE, ENTITY_THREAT_SIZE, Observation, ObservationBuilder,
    feature_names,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use zelda::enums::enemy;
use zelda::objectives::{GameCompletion, GanonPhase, Objective, ObjectiveKind, Role, ganon, ganon_tiles};
use zelda::room::Target;
use zelda::{GameMap, GameView, LoadOptions, MapLocation, Nes, Session, Var};

type S = Session<ZCore>;

const ROUTE: &str = "d3first";
/// asm:ObjType, asm:ObjX, asm:ObjY, asm:ObjDir, asm:ObjState, asm:ObjMetastate (+ slot), asm:FrameCounter.
const OBJ_TYPE: usize = 0x34F;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
const OBJ_DIR: usize = 0x98;
const OBJ_STATE: usize = 0xAC;
const OBJ_METASTATE: usize = 0x405;
const FRAME_COUNTER: usize = 0x15;
/// The sprite buffer the game fills each frame and copies to the PPU (4 bytes a sprite: Y, tile, attributes, X; a Y
/// of `$F8` is off screen).
const SPRITES: usize = 0x200;
/// A Blue Wizzrobe's magic shot (asm:Wizzrobe_ShootMagicShot58).
const BLUE_MAGIC_SHOT: u8 = 0x58;
/// Every array with a byte per object slot (zelda-asm `asm/Variables.inc`, `asm/ObjVars.inc`).
const SLOT_ARRAYS: [u16; 32] = [
    0x28, 0x3D, 0x70, 0x84, 0x98, 0xAC, 0xC0, 0xD3, 0x34F, 0x380, 0x394, 0x3A8, 0x3BC, 0x3D0, 0x3E4, 0x3F8, 0x405, 0x412,
    0x41F, 0x42C, 0x437, 0x444, 0x451, 0x45E, 0x46B, 0x478, 0x485, 0x492, 0x49E, 0x4B2, 0x4BF, 0x4F0,
];

fn index(names: &[String], name: &str) -> usize {
    names.iter().position(|n| n == name).unwrap_or_else(|| panic!("no feature {name}"))
}

fn e(name: &str) -> usize {
    index(&feature_names().entity, name)
}

fn r(name: &str) -> usize {
    index(&feature_names().room_state, name)
}

/// No objective; no cheat ledger, so the bag of `state` is Link's own.
fn no_objective(state: &GameView) -> Objective {
    Objective {
        kind: ObjectiveKind::None,
        targets: BTreeSet::new(),
        next_rooms: BTreeSet::new(),
        pbrs_targets: BTreeSet::new(),
        retreats: BTreeSet::new(),
        clips: false,
        wrap_ways: false,
        treasure_refused: false,
        drops_first: false,
        bag_drops: false,
        own_bombs: state.bombs(),
        bombs_ahead: 0,
        route_exit: None,
        labels: Vec::new(),
    }
}

/// A walked state loaded as the route plays it (the saved random numbers), watched a frame at a time.
struct Room {
    s: S,
    builder: ObservationBuilder,
    hearts: (u8, u8),
}

impl Room {
    /// The room of `name` on its first playable frame and its first observation (every per-entity block filled).
    fn load(name: &str) -> Option<(Room, Observation)> {
        let mut s = Session::new(open_core()?, Arc::new(GameMap::builtin()));
        let machine = load_named_state(name).expect("state");
        s.load(&machine, &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let state = s.state().clone();
        let hearts = (state.peek(Var::HeartsAndContainers.addr()), state.peek(Var::PartialHearts.addr()));
        let mut builder = ObservationBuilder::new(false, false).with_threat(true).with_chase(true);
        let obs = builder.reset(&state, &no_objective(&state), None, s.mask());
        Some((Room { s, builder, hearts }, obs))
    }

    /// One frame with `held` pressed, Link's hearts put back, and the observation after it.
    fn frame(&mut self, held: u8) -> Observation {
        self.s.press(held, 1);
        self.s.apply_ram(&[(Var::HeartsAndContainers, self.hearts.0), (Var::PartialHearts, self.hearts.1)]);
        let state = self.s.state().clone();
        self.builder.after_frames(&state, &no_objective(&state), None, self.s.mask(), 1)
    }

    fn ram(&self) -> &[u8] {
        self.s.state().ram()
    }
}

/// Sprites the frame drew over the 16 x 16 box at (`x`, `y`).
fn sprites_at(ram: &[u8], x: u8, y: u8) -> usize {
    (0..64)
        .map(|i| (ram[SPRITES + 4 * i], ram[SPRITES + 4 * i + 3]))
        .filter(|&(sy, sx)| sy < 0xEF && sx.abs_diff(x) <= 16 && sy.wrapping_add(1).abs_diff(y) <= 8)
        .count()
}

/// The `entity_contact` row of a slot that does not harm: velocity 0, `harms` 0, no contact, far.
fn no_contact() -> [f32; ENTITY_CONTACT_SIZE] {
    let mut row = [0f32; ENTITY_CONTACT_SIZE];
    for group in [8, 18] {
        row[group..group + 5].fill(2.0);
    }
    row
}

/// What a watch saw of one object type.
#[derive(Debug, Default)]
struct Seen {
    /// Frames it was drawn, and frames nothing of it was.
    drawn: usize,
    hidden: usize,
    /// Hidden frames before it was ever drawn (shown nowhere).
    never: usize,
    /// Hidden frames on which RAM's position was not the one shown.
    moved_on: usize,
    /// Frames it came into sight.
    appeared: usize,
    /// Drawn frames with a facing and a RAM velocity shown.
    headed: usize,
}

/// Watches `name`'s room for `frames` frames (`held(frame)` pressed) and checks every object of `types` on every
/// frame: `visible` is 0 exactly in the states `unseen(type, ObjState)` names, and a drawn one has a sprite at its
/// place; drawn, its row is at RAM's position; not drawn, at the position of the last frame it was drawn on (nowhere
/// before the first), with no facing, no measured or RAM velocity, the contact and threat rows of a slot that does
/// not harm and no `entity_chase` row; on the first frame it is drawn again it is at RAM's position with velocity 0.
fn watch(name: &str, frames: usize, held: impl Fn(usize) -> u8, types: &[u8], unseen: impl Fn(u8, u8) -> bool) -> Option<BTreeMap<u8, Seen>> {
    let (mut room, mut obs) = Room::load(name)?;
    let (visible, facing, vx) = (e("visible"), e("facing_N"), e("vx"));
    let (x_at, dy_at) = (e("x"), e("dy"));
    let mut seen: BTreeMap<u8, Seen> = BTreeMap::new();
    // Per slot: the type on the frame before, where it was last drawn, and whether the frame before hid it.
    let mut before = [(0u8, None::<(u8, u8)>, false); 12];
    for frame in 0..frames {
        let ram = room.ram();
        for slot in 1..12 {
            let t = ram[OBJ_TYPE + slot];
            let (kind, last, was_hidden) = &mut before[slot];
            if t != *kind {
                (*kind, *last, *was_hidden) = (t, None, false);
            }
            if !types.contains(&t) || ram[OBJ_METASTATE + slot] >= 0x10 {
                continue;
            }
            let (f, at) = (&obs.entity_features[slot - 1], format!("{name} frame {frame} slot {slot} type ${t:02X}"));
            let (x, y, state) = (ram[OBJ_X + slot], ram[OBJ_Y + slot], ram[OBJ_STATE + slot]);
            let shown = |x: u8, y: u8| {
                let (lx, ly) = (f32::from(ram[OBJ_X]), f32::from(ram[OBJ_Y]));
                let (x, y) = (f32::from(x), f32::from(y));
                [x / 255.0, (y - 64.0) / 176.0, ((x - lx) / 255.0).clamp(-1.0, 1.0), ((y - ly) / 176.0).clamp(-1.0, 1.0)]
            };
            let record = seen.entry(t).or_default();
            assert_eq!(f[visible] == 0.0, unseen(t, state), "{at}: state ${state:02X}");
            if f[visible] > 0.0 {
                record.drawn += 1;
                if f[visible] == 1.0 {
                    assert!(sprites_at(ram, x, y) > 0, "{at}: `visible` with no sprite at ({x}, {y})");
                }
                assert_eq!(f[x_at..=dy_at], shown(x, y), "{at}: drawn, at RAM's position");
                if *was_hidden {
                    record.appeared += 1;
                    assert_eq!(f[vx..vx + 2], [0.0, 0.0], "{at}: no velocity on the frame it comes into sight");
                }
                let contact = &obs.entity_contact[slot - 1];
                if f[facing..facing + 4] != [0.0; 4] && contact[..2] != [0.0; 2] {
                    record.headed += 1;
                }
                (*last, *was_hidden) = (Some((x, y)), false);
                continue;
            }
            record.hidden += 1;
            match *last {
                Some((sx, sy)) => {
                    assert_eq!(f[x_at..=dy_at], shown(sx, sy), "{at}: hidden, where it was last drawn");
                    record.moved_on += usize::from((sx, sy) != (x, y));
                }
                None => {
                    assert_eq!(f[x_at..=dy_at], [0.0; 4], "{at}: never drawn, nowhere");
                    record.never += 1;
                }
            }
            assert_eq!(f[facing..facing + 4], [0.0; 4], "{at}: no facing");
            assert_eq!(f[vx..vx + 2], [0.0, 0.0], "{at}: no measured velocity");
            assert_eq!(obs.entity_contact[slot - 1], no_contact(), "{at}: entity_contact");
            assert_eq!(obs.entity_threat[slot - 1][..14], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], "{at}");
            assert_eq!(obs.entity_chase[slot - 1], [0.0; ENTITY_CHASE_SIZE], "{at}: entity_chase");
            // A Leever or the Zora under ground: no shooter row (the Zora's shot comes only from its body).
            if t != enemy::RED_WIZZROBE {
                assert_eq!(obs.entity_shooter[slot - 1], [0.0; ENTITY_SHOOTER_SIZE], "{at}: entity_shooter");
            }
            *was_hidden = true;
        }
        obs = room.frame(held(frame));
    }
    Some(seen)
}

/// A Leever or the Zora is not drawn in ObjState 0 only (asm:Burrower_AnimateDrawAndCheckCollisions).
fn burrower_unseen(_: u8, state: u8) -> bool {
    state == 0
}

#[test]
fn a_leever_under_ground_and_the_zora_before_its_mound_are_where_they_were_last_drawn() {
    // 0x75 from the east: Blue Leevers in slots 1 and 5, a Red one in 3, Peahats, and the Zora (slot 11).
    let types = [enemy::BLUE_LEEVER, enemy::RED_LEEVER, enemy::ZORA];
    let Some(seen) = watch("d3first_0_75e_0", 700, |_| 0, &types, burrower_unseen) else { return };
    let blue = &seen[&enemy::BLUE_LEEVER];
    // Before its first mound a Blue Leever is nowhere; each later dive it walks on unseen (asm:Leever_UpdateBlue)
    // while its row stays where the mound sank, and it is back at RAM's position on the mound's first frame.
    assert!(blue.never > 0 && blue.appeared >= 3 && blue.drawn > 0, "{blue:?}");
    assert!(blue.moved_on > 200, "RAM's position moved under ground while the row did not: {blue:?}");
    assert!(blue.headed > 0, "drawn, it has a facing and a velocity: {blue:?}");
    // The Zora: its object is made on its water square two frames before the mound (asm:Zora_TrySpawn); nowhere when
    // the slot was empty the frame before (the first one, and one made a frame after the last dived), and where the
    // last one sank when the new one takes the slot on the frame the old one dives.
    let zora = &seen[&enemy::ZORA];
    assert!(zora.never >= 2 && zora.appeared >= 3, "{zora:?}");
    assert_eq!(zora.hidden, 2 * zora.appeared, "two frames before each mound: {zora:?}");
    assert!(zora.moved_on > 0, "a new Zora's square is not shown before its mound: {zora:?}");

    // 0x29 from the west, Link standing at the edge: four Red Leevers, two out at a time, each surfacing $28 pixels
    // from him, running at where he stood and sinking at the screen's edge (asm:Leever_UpdateRed).
    let seen = watch("d3first_0_29w_0", 400, |_| 0, &[enemy::RED_LEEVER], burrower_unseen).unwrap();
    let red = &seen[&enemy::RED_LEEVER];
    assert!(red.never > 0 && red.appeared >= 6 && red.headed > 0, "{red:?}");
    assert!(red.hidden > red.never + 100, "under ground again after a run, shown where its mound sank: {red:?}");
}

#[test]
fn a_red_wizzrobe_between_appearances_has_no_heading() {
    // 6x78: five Red Wizzrobes. Not drawn in ObjState $00-$3F (hidden) and $FF (choosing its place).
    let unseen = |_: u8, state: u8| matches!(state, 0x00..=0x3F | 0xFF);
    let Some(seen) = watch("d3first_6_78e_0", 600, |_| 0, &[enemy::RED_WIZZROBE], unseen) else { return };
    let red = &seen[&enemy::RED_WIZZROBE];
    assert!(red.never > 0 && red.appeared >= 5 && red.headed > 0, "{red:?}");
    assert!(red.hidden > red.never, "hidden again after an appearance, shown where it stood: {red:?}");
}

/// The route's step of `room` entered from `entry`.
fn route_step(map: &GameMap, room: MapLocation, entry: &str) -> usize {
    map.routes[ROUTE]
        .iter()
        .position(|s| s.location() == room && s.entry == entry)
        .unwrap_or_else(|| panic!("no step {room} from {entry}"))
}

#[test]
fn the_ringleader_room_tells_no_slot() {
    let names = feature_names();
    for block in [&names.entity, &names.entity_rel, &names.entity_contact, &names.entity_threat, &names.entity_chase] {
        assert!(block.iter().all(|n| !n.contains("ringleader") && !n.contains("slot")), "{block:?}");
    }
    let Some((mut room, _)) = Room::load("d3first_6_78e_0") else { return };
    let map = room.s.game_map().clone();
    let here = MapLocation::new(6, 0x78, false);
    let step = route_step(&map, here, "E");
    // Until slot 1's Wizzrobe (the ringleader, asm:Secret_Trigger2Ringleader) and slot 3's both stand solid.
    let solid = |ram: &[u8], slot: usize| (0x80..=0xBF).contains(&ram[OBJ_STATE + slot]);
    let mut frames = 0;
    while !(solid(room.ram(), 1) && solid(room.ram(), 3)) {
        room.frame(0);
        frames += 1;
        assert!(frames < 2000, "slots 1 and 3 never solid together");
    }
    let look = |s: &S| {
        let state = s.state().clone();
        let mut gc = GameCompletion::new(map.clone(), ROUTE, Some(step)).unwrap();
        let objective = gc.objectives(None, &state);
        let mut builder = ObservationBuilder::new(true, true).with_threat(true).with_chase(true);
        (builder.reset(&state, &objective, None, s.mask()), objective)
    };
    let (a, objective) = look(&room.s);
    assert_eq!(a.room_state[r("trigger_ringleader")], 1.0, "the room is known for what it is");
    assert_eq!([0, 2].map(|i| a.entity_types[i]), [i64::from(enemy::RED_WIZZROBE); 2]);
    // The route crosses the room (E to N, the Wizzrobes' bombs first): no target is a monster.
    assert_eq!(objective.kind, ObjectiveKind::Move);
    assert!(objective.labels.iter().all(|(_, role)| !matches!(role, Role::Monster { .. })), "{:?}", objective.labels);
    // The same room with the Wizzrobes of slots 1 and 3 exchanged (every byte the two slots own).
    for base in SLOT_ARRAYS {
        let (one, three) = (room.s.nes().peek(base + 1), room.s.nes().peek(base + 3));
        room.s.nes_mut().poke(base + 1, three);
        room.s.nes_mut().poke(base + 3, one);
    }
    room.s.apply_ram(&[]);
    let (b, exchanged) = look(&room.s);
    assert_eq!((exchanged.kind, &exchanged.targets, &exchanged.labels), (objective.kind, &objective.targets, &objective.labels));
    assert_eq!((a.room_state, a.link, a.objective, a.target, a.chase), (b.room_state, b.link, b.objective, b.target, b.chase));
    assert_eq!(a.action_mask, b.action_mask);
    for (i, j) in [(0, 2), (2, 0), (1, 1), (3, 3), (4, 4)] {
        assert_eq!((a.entity_types[i], a.entity_features[i]), (b.entity_types[j], b.entity_features[j]), "{i} {j}");
        assert_eq!((a.entity_rel[i], a.entity_contact[i]), (b.entity_rel[j], b.entity_contact[j]), "{i} {j}");
        assert_eq!((a.entity_threat[i], a.entity_chase[i]), (b.entity_threat[j], b.entity_chase[j]), "{i} {j}");
        assert_eq!((a.entity_shooter[i], a.entity_wizzrobe[i]), (b.entity_shooter[j], b.entity_wizzrobe[j]), "{i} {j}");
    }
    assert_ne!(a.entity_features[0], a.entity_features[2], "the two rows differ, so the exchange shows");
}

/// The slot-1 carrier rule tells no slot either (carrier65; FableObs70's test gap): 5x47 from S, five Gibdos and no
/// treasure showing, the drop cycle at 0 and 2 bombs. The slot-1 and slot-2 Gibdos read alike in `bomb_carrier` (in
/// a room entered with no treasure on a monster every Gibdo is alike), and with the two exchanged (every byte the two
/// slots own) the rows are the same rows exchanged in every block the RAM decides, `bomb_carrier` among them, and the
/// route's targets and carrier targets are the same monsters. (The watch's per-slot turn memory stays with its slot,
/// so the chase blocks are left out.)
#[test]
fn two_gibdos_exchanged_read_as_their_rows_exchanged() {
    let Some((mut room, _)) = Room::load("d3first_5_47s_0") else { return };
    room.s.apply_ram(&[(Var::Bombs, 2), (Var::WorldKillCycle, 0)]);
    let map = room.s.game_map().clone();
    let step = route_step(&map, MapLocation::new(5, 0x47, false), "S");
    let gibdo = |ram: &[u8], slot: usize| ram[OBJ_TYPE + slot] == enemy::GIBDO && ram[OBJ_METASTATE + slot] == 0;
    let mut frames = 0;
    while !(gibdo(room.ram(), 1) && gibdo(room.ram(), 2)) {
        room.frame(0);
        frames += 1;
        assert!(frames < 600, "slots 1 and 2 never both Gibdos in play");
    }
    let look = |s: &S| {
        let state = s.state().clone();
        let mut gc = GameCompletion::new(map.clone(), ROUTE, Some(step)).unwrap();
        let objective = gc.objectives(None, &state);
        let mut builder = ObservationBuilder::new(true, true).with_threat(true);
        (builder.reset(&state, &objective, None, s.mask()), objective)
    };
    let (a, objective) = look(&room.s);
    let carrier = ENTITY_THREAT_SIZE - 1;
    assert_eq!(a.entity_threat[0][carrier], a.entity_threat[1][carrier], "every Gibdo alike");
    for base in SLOT_ARRAYS {
        let (one, two) = (room.s.nes().peek(base + 1), room.s.nes().peek(base + 2));
        room.s.nes_mut().poke(base + 1, two);
        room.s.nes_mut().poke(base + 2, one);
    }
    room.s.apply_ram(&[]);
    let (b, exchanged) = look(&room.s);
    assert_eq!((exchanged.kind, &exchanged.targets), (objective.kind, &objective.targets));
    let swap = |slot: u8| match slot {
        1 => 2,
        2 => 1,
        s => s,
    };
    let carriers: BTreeSet<(u8, u8)> = objective.carriers().into_iter().map(|(s, t)| (swap(s), t)).collect();
    assert_eq!(exchanged.carriers(), carriers, "the carrier targets are the same monsters");
    assert_eq!((a.room_state, a.link, a.objective, a.target), (b.room_state, b.link, b.objective, b.target));
    for (i, j) in [(0, 1), (1, 0), (2, 2), (3, 3), (4, 4)] {
        assert_eq!((a.entity_types[i], a.entity_features[i]), (b.entity_types[j], b.entity_features[j]), "{i} {j}");
        assert_eq!((a.entity_rel[i], a.entity_contact[i]), (b.entity_rel[j], b.entity_contact[j]), "{i} {j}");
        assert_eq!(a.entity_threat[i], b.entity_threat[j], "{i} {j}: entity_threat, bomb_carrier among it");
        assert_eq!((a.entity_shooter[i], a.entity_wizzrobe[i]), (b.entity_shooter[j], b.entity_wizzrobe[j]), "{i} {j}");
    }
    assert_ne!(a.entity_features[0], a.entity_features[1], "the two rows differ, so the exchange shows");
}

#[test]
fn the_shot_beat_is_unknown_until_a_shot_is_seen_then_tells_the_next() {
    // 9x15 from the west: three Blue Wizzrobes. Link is put in the E half, where they line up with him and shoot.
    let Some((mut room, _)) = Room::load("d3first_9_15w_0") else { return };
    let (known, time) = (r("shot_beat_known"), r("shot_beat_time"));
    let phases = [r("frame_phase_32"), r("frame_phase_64")];
    let shots_of = |ram: &[u8]| -> Vec<bool> { (1..12).map(|s| ram[OBJ_TYPE + s] == BLUE_MAGIC_SHOT).collect() };
    let mut flying = shots_of(room.ram());
    let (mut shots, mut last_time) = (0, 0.0);
    for frame in 0..900 {
        if frame == 5 {
            room.s.apply_ram(&[(Var::LinkX, 0xC0), (Var::LinkY, 0x8D)]);
        }
        let obs = room.frame(0);
        let ram = room.ram();
        let counter = ram[FRAME_COUNTER];
        let now = shots_of(ram);
        let left = now.iter().zip(&flying).any(|(now, before)| *now && !*before);
        flying = now;
        assert_eq!(phases.map(|i| obs.room_state[i]), [0.0; 2], "frame {frame}: the frame counter is not read here");
        if left {
            // Every shot leaves on a frame whose counter is a multiple of 32 (asm:Wizzrobe_Blue_TryShooting).
            assert_eq!(counter & 0x1F, 0, "frame {frame}");
            if shots > 0 {
                assert_eq!(last_time, 2.0 / 32.0, "frame {frame}: the frame before told a shot could leave now");
            }
            shots += 1;
        }
        if shots == 0 {
            assert_eq!((obs.room_state[known], obs.room_state[time]), (0.0, 0.0), "frame {frame}: no shot seen yet");
            continue;
        }
        // Known: the frames to the next frame a shot can leave on, the counter's lowest bit dropped.
        let to_beat = 32 - (counter & 0x1E);
        assert_eq!((obs.room_state[known], obs.room_state[time]), (1.0, f32::from(to_beat) / 32.0), "frame {frame}");
        last_time = obs.room_state[time];
    }
    assert!(shots >= 4, "{shots} shots seen in 900 frames");
}

#[test]
fn ganons_room_is_observed_as_schema_11_observed_it() {
    let Some((mut room, _)) = Room::load("d3first_9_42s_0") else { return };
    let map = room.s.game_map().clone();
    let step = route_step(&map, MapLocation::new(9, 0x42, false), "S");
    let mut gc = GameCompletion::new(map.clone(), ROUTE, Some(step)).unwrap();
    let (phase_32, phase_64) = (r("frame_phase_32"), r("frame_phase_64"));
    let (known, time) = (r("shot_beat_known"), r("shot_beat_time"));
    let (visible, facing) = (e("visible"), e("facing_N"));
    let mut builder = ObservationBuilder::new(true, true).with_threat(true).with_chase(true);
    let (mut hidden, mut walking) = (0, 0);
    let mut prev: Option<Arc<GameView>> = None;
    for frame in 0..900 {
        room.s.press(0, 1);
        room.s.apply_ram(&[(Var::HeartsAndContainers, room.hearts.0), (Var::PartialHearts, room.hearts.1)]);
        let state = room.s.state().clone();
        let objective = gc.objectives(prev.as_deref(), &state);
        let obs = match prev {
            None => builder.reset(&state, &objective, None, room.s.mask()),
            Some(_) => builder.after_frames(&state, &objective, None, room.s.mask(), 1),
        };
        prev = Some(state.clone());
        let ram = state.ram();
        // The frame counter's beats by schema 11's formula, bit for bit; the watched beat has nothing to say here.
        let counter = ram[FRAME_COUNTER];
        let want = [(f64::from(counter & 0x1F) / 32.0) as f32, (f64::from(counter & 0x3F) / 64.0) as f32];
        assert_eq!([obs.room_state[phase_32], obs.room_state[phase_64]], want, "frame {frame}");
        assert_eq!([obs.room_state[known], obs.room_state[time]], [0.0; 2], "frame {frame}");
        let Some((g, phase)) = ganon(&state) else { panic!("frame {frame}: no Ganon") };
        let slot = usize::from(g.index);
        let (f, contact) = (&obs.entity_features[slot - 1], &obs.entity_contact[slot - 1]);
        // His facing and velocity are RAM's (ObjDir, ObjQSpeedFrac), drawn or not.
        let dir = ram[OBJ_DIR + slot];
        assert_eq!(f[facing..facing + 4], [8, 4, 2, 1].map(|bit| f32::from(u8::from(dir & bit != 0))), "frame {frame}");
        let (vx, vy) = zelda::contact::velocity(ram, slot);
        let harms = f32::from(u8::from(zelda::contact::harms_on_touch(ram, slot)));
        assert_eq!(contact[..3], [vx, vy, harms], "frame {frame}");
        if phase != GanonPhase::Hidden {
            continue;
        }
        // Invisible: the fight's targets are the tiles around his RAM position, the row where he was last drawn.
        hidden += 1;
        assert_eq!(f[visible], 0.0, "frame {frame}");
        assert_eq!(objective.kind, ObjectiveKind::Fight, "frame {frame}");
        let tiles: BTreeSet<Target> = ganon_tiles(&state, g, phase).into_iter().map(Target::Tile).collect();
        assert_eq!(objective.targets, tiles, "frame {frame}: the target is his RAM position");
        walking += usize::from((vx, vy) != (0.0, 0.0) && dir != 0);
    }
    assert!(hidden > 200 && walking > 200, "{hidden} invisible frames, {walking} with a heading shown");
}

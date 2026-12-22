//! The magic key (`zelda::locks`) in the real game: every locked door opens on touch with it and spends no key, by
//! the frames a key opens it in; shutters and bomb walls stay shut to it; the cheat ledger grants and counts no key
//! while it is held; the path searches take a locked door for a way through with it at 0 keys. Locked doors of all
//! nine dungeons, from the route's own entry states (`triforce/states/d3first_*`).
//!
//! RAM writes: the room's monsters are removed (object slots 1-11) and the door commands their deaths start are
//! waited out, Link is placed at a door's mouth, and the keys and the magic key are written in; nothing else but where
//! a test says so.
#![cfg(feature = "zcore")]

mod common;

use common::{Counted, load_named_state, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::cheats::{CheatItem, CheatLedger, needs};
use zelda::executor::direction_buttons;
use zelda::locks::{KeyDoorTouch, key_door_touch, opens_locked_doors, search_keys, unlockable_doors};
use zelda::objectives::{FLAG_ITEM_TAKEN, GameCompletion};
use zelda::room::Target;
use zelda::room_state::{DoorType, decode_room_state, room_flags, room_flags_addr};
use zelda::{Action, ActionKind, Direction, GameMap, LoadOptions, MapLocation, Session, Var};

type S = Session<Counted>;

const OBJ_TYPE: u16 = 0x34F;
const TRIGGERED_DOOR_CMD: u16 = 0x54;
const LINK_TIMER: u16 = 0x28;
const CUR_OPENED_DOORS: u16 = 0xEE;

/// One locked door per dungeon: (entry state, level, room, side).
const DOORS: [(&str, u8, u8, Direction); 9] = [
    ("d3first_1_33s_0", 1, 0x33, Direction::N),
    ("d3first_2_2es_0", 2, 0x2e, Direction::E),
    ("d3first_3_4bs_0", 3, 0x4b, Direction::W),
    ("d3first_4_30s_0", 4, 0x30, Direction::N),
    ("d3first_5_66s_0", 5, 0x66, Direction::E),
    ("d3first_6_29w_0", 6, 0x29, Direction::N),
    ("d3first_7_1bw_0", 7, 0x1b, Direction::E),
    ("d3first_8_4es_0", 8, 0x4e, Direction::N),
    ("d3first_9_16w_0", 9, 0x16, Direction::N),
];

fn describe(s: &S) -> String {
    let st = s.state();
    format!(
        "{} mode {} at ({:#04x}, {:#04x}) offset {} doorway {} keys {} magic {} cmd {} timer {} opened {:#04x} frame {}",
        st.full_location(),
        st.mode(),
        st.link.position.x,
        st.link.position.y,
        st.var(Var::LinkGridOffset),
        st.var(Var::DoorwayDir),
        st.keys(),
        st.magic_key(),
        st.peek(TRIGGERED_DOOR_CMD),
        st.peek(LINK_TIMER),
        st.peek(CUR_OPENED_DOORS),
        s.frame()
    )
}

/// `name` loaded and run to play (mode 5), the room's monsters removed and the door commands that starts (a
/// shutter opening on the clear) and Link's timer waited out, with no input.
fn quiet_room(name: &str) -> Option<S> {
    quiet_room_on(Arc::new(GameMap::builtin()), name)
}

/// [`quiet_room`] with the session on `map`.
fn quiet_room_on(map: Arc<GameMap>, name: &str) -> Option<S> {
    let core = open_core()?;
    let mut s = Session::new(Counted(core, 0), map);
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    for _ in 0..600 {
        if s.state().mode() == 5 {
            break;
        }
        s.press(0, 1);
    }
    assert_eq!(s.state().mode(), 5, "{name}: {}", describe(&s));
    for _ in 0..300 {
        let types: Vec<u16> = (1..=11u16).filter(|&slot| s.state().peek(OBJ_TYPE + slot) != 0).collect();
        for slot in &types {
            zelda::Nes::poke(s.nes_mut(), OBJ_TYPE + slot, 0);
        }
        let quiet = types.is_empty()
            && s.state().peek(TRIGGERED_DOOR_CMD) == 0
            && s.state().peek(LINK_TIMER) == 0
            && !decode_room_state(s.state().ram()).shutter_triggered;
        if quiet {
            return Some(s);
        }
        s.press(0, 1);
    }
    panic!("{name}: the room never went quiet: {}", describe(&s));
}

/// Link at the mouth of the doorway on side `d`, facing it, on a grid point and out of any doorway.
fn place(s: &mut S, d: Direction) {
    let (x, y) = match d {
        Direction::N => (0x78, 0x5D),
        Direction::S => (0x78, 0xBD),
        Direction::W => (0x20, 0x8D),
        _ => (0xD0, 0x8D),
    };
    s.apply_ram(&[
        (Var::LinkX, x),
        (Var::LinkY, y),
        (Var::LinkDirection, d.value()),
        (Var::LinkGridOffset, 0),
        (Var::DoorwayDir, 0),
    ]);
    assert!(s.state().at_doorway_mouth(d), "{}", describe(s));
}

fn neighbour(room: MapLocation, d: Direction) -> MapLocation {
    let value = match d {
        Direction::N => room.value - 0x10,
        Direction::S => room.value + 0x10,
        Direction::W => room.value - 1,
        _ => room.value + 1,
    };
    MapLocation::new(room.level, value, false)
}

/// One push through a locked door from its mouth, a frame at a time: the outcome [`key_door_touch`] predicted for
/// each frame Link pushed at the mouth, the frames until the room changed (None: it never did within 90), the keys
/// after.
struct Push {
    touches: Vec<KeyDoorTouch>,
    frames: Option<u32>,
    keys: i32,
}

/// Holds `d` from the mouth for up to 90 frames; at each frame Link stands at the mouth before, checks what the game
/// did against [`key_door_touch`]'s prediction for it.
fn push(s: &mut S, d: Direction) -> Push {
    let room = s.state().full_location();
    let mut touches = Vec::new();
    for frame in 1..=90u32 {
        let before = s.state().clone();
        let at_mouth = before.at_doorway_mouth(d);
        let predicted = key_door_touch(&before, d).expect("a locked door");
        s.press(direction_buttons(d), 1);
        let after = s.state().clone();
        if after.full_location() != room || after.mode() != 5 {
            return Push { touches, frames: Some(frame), keys: after.keys() };
        }
        if !at_mouth {
            continue;
        }
        touches.push(predicted);
        let why = format!("{room} {d:?} frame {frame} {predicted:?}: {}", describe(s));
        let spent = before.keys() - after.keys();
        let doorway = after.var(Var::DoorwayDir);
        let command = after.peek(TRIGGERED_DOOR_CMD);
        match predicted {
            KeyDoorTouch::SpendsKey | KeyDoorTouch::MagicKey => {
                let expected = if predicted == KeyDoorTouch::SpendsKey { 1 } else { 0 };
                assert_eq!(spent, expected, "{why}");
                assert!(command != 0 && after.peek(LINK_TIMER) == 0x20 && doorway == 0, "{why}");
            }
            KeyDoorTouch::Blocks | KeyDoorTouch::Waits => {
                assert_eq!((spent, doorway), (0, 0), "{why}");
                assert!(after.at_doorway_mouth(d), "{why}");
            }
            KeyDoorTouch::Open => assert_eq!((spent, doorway), (0, i32::from(d.value())), "{why}"),
            KeyDoorTouch::PassesShut => panic!("no command runs: {why}"),
        }
        if predicted == KeyDoorTouch::Blocks {
            assert_eq!(command, 0, "{why}");
            assert!(after.is_door_locked(d), "{why}");
        }
    }
    Push { touches, frames: None, keys: s.state().keys() }
}

/// asm:Door_TouchKey in all nine dungeons, a frame at a time against [`key_door_touch`]: with 2 keys the first push
/// spends one and opens the door; with the magic key at 0 keys and at 3 it opens the same door on the same frames
/// (the same waits, the same frame of the room change) and the count is the count Link came with; with neither it is
/// a wall for 90 frames. The door opened by the magic key is saved open in both rooms (asm:RoomFlags_SetDoorOpened).
#[test]
fn the_magic_key_opens_every_locked_door_on_a_keys_frames_and_spends_none() {
    for (name, level, room, d) in DOORS {
        let here = MapLocation::new(level, room, false);
        let run = |keys: u8, magic: bool| -> Option<(Push, S)> {
            let mut s = quiet_room(name)?;
            assert_eq!(s.state().full_location(), here, "{name}");
            assert!(s.state().is_door_locked(d), "{name}: {d:?} locked: {}", describe(&s));
            s.apply_ram(&[(Var::Keys, keys), (Var::MagicKey, u8::from(magic))]);
            place(&mut s, d);
            assert_eq!(opens_locked_doors(s.state()), keys > 0 || magic);
            Some((push(&mut s, d), s))
        };
        let Some((key, _)) = run(2, false) else { return };
        let (magic, mut s) = run(0, true).unwrap();
        let (rich, _) = run(3, true).unwrap();
        let (none, _) = run(0, false).unwrap();
        assert_eq!(key.touches.first(), Some(&KeyDoorTouch::SpendsKey), "{name}: {:?}", key.touches);
        assert_eq!((key.keys, key.frames.is_some()), (1, true), "{name}: one key spent, through");
        assert_eq!(magic.touches.first(), Some(&KeyDoorTouch::MagicKey), "{name}: {:?}", magic.touches);
        assert_eq!(magic.touches[1..], key.touches[1..], "{name}: the same waits");
        assert_eq!((magic.frames, magic.keys), (key.frames, 0), "{name}: the same frames, no key spent");
        assert_eq!((rich.frames, rich.keys), (key.frames, 3), "{name}: 3 keys kept");
        assert!(none.touches.iter().all(|&t| t == KeyDoorTouch::Blocks) && none.frames.is_none(), "{name}");
        assert_eq!(none.touches.len(), 90, "{name}: at the mouth throughout");
        // Through with the magic key (the push ends as the leave starts, mode 6; the room id changes at the end of
        // the scroll's init, mode 7): the door's flag in this room and the opposite side's in the next.
        for _ in 0..300 {
            if s.state().full_location() != here {
                break;
            }
            s.press(0, 1);
        }
        let next = neighbour(here, d);
        assert_eq!(s.state().full_location(), next, "{name}: {}", describe(&s));
        let ram = s.state().ram();
        assert_ne!(room_flags(ram, here.value) & d.value(), 0, "{name}: saved open here");
        assert_ne!(room_flags(ram, next.value) & d.opposite().value(), 0, "{name}: and behind it");
    }
}

/// Shutters and bomb walls take no key (asm:Door_Touch_JumpTable: only types 5 and 6 reach asm:Door_TouchKey): with
/// the magic key (and no key) Link pushing into a closed one for 60 frames starts no door command and stays at the
/// mouth. Every closed shutter and bomb wall of the rooms: 9:0x41 and 9:0x31 (their S shutters close behind Link and
/// never open from inside), the bomb walls of 3:0x4c, 7:0x19 and 8:0x6e.
#[test]
fn the_magic_key_opens_no_shutter_and_no_bomb_wall() {
    let mut seen = Vec::new();
    for name in ["d3first_9_41s_0", "d3first_9_31s_0", "d3first_3_4cs_0", "d3first_7_19w_0", "d3first_8_6es_0"] {
        let Some(quiet) = quiet_room(name) else { return };
        let closed: Vec<(Direction, DoorType)> = decode_room_state(quiet.state().ram())
            .doors
            .iter()
            .filter(|(_, door)| matches!(door.door_type, DoorType::Shutter | DoorType::Bomb) && !door.is_open)
            .map(|(d, door)| (*d, door.door_type))
            .collect();
        drop(quiet);
        for (d, kind) in closed {
            let mut s = quiet_room(name).unwrap();
            s.apply_ram(&[(Var::Keys, 0), (Var::MagicKey, 1)]);
            place(&mut s, d);
            assert_eq!(key_door_touch(s.state(), d), None, "{name} {d:?}: no key door");
            for _ in 0..60 {
                s.press(direction_buttons(d), 1);
                let st = s.state();
                assert!(st.at_doorway_mouth(d), "{name} {d:?}: {}", describe(&s));
                assert_eq!((st.peek(TRIGGERED_DOOR_CMD), st.keys()), (0, 0), "{name} {d:?}: {}", describe(&s));
            }
            seen.push((s.state().full_location(), d, kind));
        }
    }
    let kinds = |kind: DoorType| seen.iter().filter(|(.., k)| *k == kind).count();
    assert!(kinds(DoorType::Shutter) >= 2 && kinds(DoorType::Bomb) >= 3, "{seen:?}");
}

/// The route's own locked exits on `d3first` (its steps leave through them): (entry state, level, room, side).
const ROUTE_DOORS: [(&str, u8, u8, Direction); 3] = [
    ("d3first_3_4bs_0", 3, 0x4b, Direction::W),
    ("d3first_7_1bw_0", 7, 0x1b, Direction::E),
    ("d3first_9_16w_0", 9, 0x16, Direction::N),
];

/// What the cheat ledger did on a walk through a route door: the session after it, the ledger, every count it wrote,
/// the room's key need at the start.
struct Ledgered {
    s: S,
    ledger: CheatLedger,
    written: Vec<u8>,
    need: i32,
}

/// `name` quiet on `d3first` at the route step leaving `here` by `d`, with the room's own key taken (none can still
/// come: the ledger's rule waits for it, `zelda::cheats::room_key_pending`), `keys` and the magic key written in,
/// Link at the door's mouth; the ledger begun there, then MOVEs into the door (the ledger settling after each, the
/// completion following it) until Link is in the next room.
fn through_with_ledger(name: &str, here: MapLocation, d: Direction, keys: u8, magic: bool) -> Option<Ledgered> {
    let map = Arc::new(GameMap::builtin()).route_map("d3first");
    let step = map.routes["d3first"]
        .iter()
        .position(|st| st.location() == here && Direction::from_exit(&st.exit) == Some(d))
        .unwrap_or_else(|| panic!("{here} {d:?}: no d3first step"));
    let mut s = quiet_room_on(map.clone(), name)?;
    let addr = room_flags_addr(s.state().ram(), here.value).expect("the level's room flags") as u16;
    let flags = s.state().peek(addr) | FLAG_ITEM_TAKEN;
    zelda::Nes::poke(s.nes_mut(), addr, flags);
    s.apply_ram(&[(Var::Keys, keys), (Var::MagicKey, u8::from(magic))]);
    place(&mut s, d);
    let mut gc = GameCompletion::new(map.clone(), "d3first", Some(step)).unwrap();
    let need = needs(&map, &gc, None, s.state()).keys;
    let mut ledger = CheatLedger::default();
    let start = ledger.begin(&mut s, &gc);
    let mut written: Vec<u8> = u8::try_from(start.keys()).ok().filter(|&k| k != keys).into_iter().collect();
    for _ in 0..40 {
        let prev = s.state().clone();
        let change = s.act(Action::new(ActionKind::Move, d, 4).unwrap()).unwrap();
        let (step, state) = ledger.after_action(&mut s, &gc, &change);
        written.extend(step.set.keys);
        gc.objectives(Some(&prev), &state);
        if state.full_location() != here {
            return Some(Ledgered { s, ledger, written, need });
        }
    }
    panic!("{name}: never through {d:?}: {}", describe(&s));
}

/// The key cheat (`zelda::cheats`: a key granted where the route leaves through a locked door Link has no key for,
/// counted when spent) on the route's locked exits of Dungeons 3, 7 and 9. At 0 keys without the magic key the room
/// needs a key, the ledger writes one in, the door spends it: one cheated key. With the magic key at 0 keys the room
/// needs none, the ledger writes nothing, the door opens all the same, and nothing is used, cheated or returned; at 2
/// keys the 2 are still there on the other side.
#[test]
fn the_key_cheat_never_fires_while_the_magic_key_is_held() {
    for (name, level, room, d) in ROUTE_DOORS {
        let here = MapLocation::new(level, room, false);
        let Some(cheated) = through_with_ledger(name, here, d, 0, false) else { return };
        assert_eq!(cheated.need, 1, "{name}");
        assert_eq!(cheated.written.first(), Some(&1), "{name}: the granted key");
        assert_eq!((cheated.ledger.used.keys, cheated.ledger.cheated.keys), (1, 1), "{name}");
        assert_eq!(cheated.s.state().keys(), 0, "{name}");

        let magic = through_with_ledger(name, here, d, 0, true).unwrap();
        assert_eq!(magic.need, 0, "{name}: no key needed with the magic key");
        assert_eq!(magic.written, Vec::<u8>::new(), "{name}: the ledger wrote no key");
        let l = &magic.ledger;
        assert_eq!((l.used.keys, l.cheated.keys, l.returned.keys, l.granted(CheatItem::Keys)), (0, 0, 0, 0), "{name}");
        assert_eq!(magic.s.state().keys(), 0, "{name}");
        assert_eq!(magic.s.state().full_location(), neighbour(here, d), "{name}: through the door");

        let rich = through_with_ledger(name, here, d, 2, true).unwrap();
        assert_eq!((rich.need, rich.written.len(), rich.s.state().keys()), (0, 0, 2), "{name}: the 2 keys kept");
        assert_eq!((rich.ledger.used.keys, rich.ledger.cheated.keys), (0, 0), "{name}");
    }
}

/// The objective's room search (`zelda::linger::room_wavefront`, the zelda side of `env::objective`'s PBRS wavefront,
/// both on [`unlockable_doors`]) takes a locked door for a way through with the magic key at 0 keys exactly as with
/// a key: from the mouth of each door above the distance to the exit beyond it is the same, and without either the
/// exit is out of reach. The map search plans with [`search_keys`].
#[test]
fn the_path_searches_take_a_locked_door_for_a_way_through_with_the_magic_key() {
    for (name, level, room, d) in DOORS {
        let Some(mut s) = quiet_room(name) else { return };
        place(&mut s, d);
        let distance = |s: &mut S, keys: u8, magic: bool| {
            s.apply_ram(&[(Var::Keys, keys), (Var::MagicKey, u8::from(magic))]);
            let st = s.state().clone();
            assert_eq!(unlockable_doors(&st).contains(&d), keys > 0 || magic, "{name}");
            zelda::linger::room_wavefront(&st, &[Target::Dir(d)], false).get(st.link.tile())
        };
        let key = distance(&mut s, 1, false);
        assert!(key.is_some(), "{name}: through the door with a key");
        assert_eq!(distance(&mut s, 0, true), key, "{name}: the same with the magic key");
        assert_eq!(distance(&mut s, 0, false), None, "{name}: a wall without either");
        assert_eq!(search_keys(s.state()), 0);
        s.apply_ram(&[(Var::MagicKey, 1)]);
        assert_eq!(search_keys(s.state()), zelda::locks::MAGIC_KEY_KEYS, "{level}:{room:#04x}");
    }
}

/// The hooks are inert on today's route: no entry state of `d3first` holds the magic key (`InvMagicKey` `$664`), so
/// every predicate of `zelda::locks` is there exactly the key-count rule it replaced
/// (`locks::tests::without_the_magic_key_the_predicates_are_the_key_count`).
#[test]
fn no_d3first_state_holds_the_magic_key() {
    let Some(mut core) = open_core() else { return };
    let names: Vec<String> = common::named_states().into_iter().filter(|n| n.starts_with("d3first_")).collect();
    assert!(names.len() > 200, "{}", names.len());
    for name in names {
        core.restore(&load_named_state(&name));
        assert_eq!(core.ram()[Var::MagicKey.addr() as usize], 0, "{name}");
    }
}

/// asm:Door_TouchKey tests a running door command (2) before the magic key (3): while any door's command runs and
/// Link's timer is 0, a push into a closed locked door passes it shut and spends nothing, with or without keys or the
/// magic key ([`KeyDoorTouch::PassesShut`]; zelda-asm docs/mechanics.md "Keys and the magic key", the keyless pass).
/// The door is touched again on every frame of the walk through the doorway, so once the command ends: at 0 keys
/// without the magic key Link walks through the shut door and it stays locked in this room; with 2 keys the first
/// touch after it spends one and opens the door; with the magic key it opens the door and spends none. The command
/// here is a probe's: 3:0x4b's S doorway given an open command (`$54` = 6, `$55` = S, as a shutter opening or a
/// bombed wall starts one, leaving Link's timer at 0), Link at the W key door's mouth.
#[test]
fn a_running_door_command_passes_link_shut_and_the_magic_key_then_opens_the_door_free() {
    let here = MapLocation::new(3, 0x4b, false);
    let d = Direction::W;
    for (keys, magic) in [(0u8, false), (2, false), (0, true)] {
        let Some(mut s) = quiet_room("d3first_3_4bs_0") else { return };
        s.apply_ram(&[(Var::Keys, keys), (Var::MagicKey, u8::from(magic))]);
        place(&mut s, d);
        zelda::Nes::poke(s.nes_mut(), TRIGGERED_DOOR_CMD, 6);
        zelda::Nes::poke(s.nes_mut(), TRIGGERED_DOOR_CMD + 1, Direction::S.value());
        s.apply_ram(&[]);
        let why = format!("keys {keys} magic {magic}");
        assert_eq!(key_door_touch(s.state(), d), Some(KeyDoorTouch::PassesShut), "{why}: {}", describe(&s));
        s.press(direction_buttons(d), 1);
        assert_eq!(s.state().var(Var::DoorwayDir), i32::from(d.value()), "{why}: in the doorway: {}", describe(&s));
        assert!(s.state().is_door_locked(d) && s.state().keys() == i32::from(keys), "{why}: shut, unpaid");
        for _ in 0..300 {
            if s.state().full_location() != here {
                break;
            }
            s.press(direction_buttons(d), 1);
        }
        let next = neighbour(here, d);
        assert_eq!(s.state().full_location(), next, "{why}: {}", describe(&s));
        let saved = room_flags(s.state().ram(), here.value) & d.value() != 0;
        let spent = i32::from(keys) - s.state().keys();
        match (keys, magic) {
            (0, false) => assert_eq!((spent, saved), (0, false), "{why}: through shut, still locked here"),
            (_, false) => assert_eq!((spent, saved), (1, true), "{why}: a key spent in the doorway"),
            _ => assert_eq!((spent, saved), (0, true), "{why}: opened by the magic key"),
        }
    }
}

/// A key the step leaves is not waited for (the 100% route's 3:0x4b: `treasure: skip`, out by its W key door, which
/// an earlier room's key opens; the owner, Dec 15). In the room with no key in hand and the room's own key still to
/// come, `d3first`, which takes that key, needs none yet (the ledger waits for it); `hundred-a`, which leaves it,
/// needs one now, so a Link who wasted his key on the way is given one and counted, not left at the door.
#[test]
fn a_key_the_step_leaves_is_not_waited_for() {
    let here = MapLocation::new(3, 0x4b, false);
    let need = |route: &str| -> Option<i32> {
        let map = Arc::new(GameMap::builtin()).route_map(route);
        let step = map.routes[route].iter().position(|st| st.location() == here).expect("3:0x4b is on the route");
        let mut s = quiet_room_on(map.clone(), "d3first_3_4bs_0")?;
        s.apply_ram(&[(Var::Keys, 0), (Var::MagicKey, 0)]);
        assert!(zelda::cheats::room_key_pending(&map, s.state()), "{route}: the room's key is still to come");
        assert!(s.state().is_door_locked(Direction::W), "{route}: the W door is locked");
        let gc = GameCompletion::new(map.clone(), route, Some(step)).unwrap();
        Some(needs(&map, &gc, None, s.state()).keys)
    };
    let Some(waits) = need("d3first") else { return };
    assert_eq!(waits, 0, "d3first takes the room's key: the need waits for it");
    assert_eq!(need("hundred-a"), Some(1), "hundred-a leaves it: a key is needed now");
}

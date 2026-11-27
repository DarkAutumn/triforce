//! `zelda::graphics::monsters` against the running game: for every named state taken before a room is entered, the
//! room is made fresh, the game runs into it, and the object slots the game fills (types after `Room_EnterCommon`,
//! spawn spots and `SpawnCycle` after `Spawn_AssignPositions`, and every slot's type, position and facing on the
//! frame its init ran) equal what the port computes from the same arrival.
//!
//! What is not compared, because the game picks it at random (the port takes a documented default):
//! the facing of Tektites and Boulders, Keese, Dodongos, Digdoggers, Manhandla and the Moldorm heads. A walker's
//! facing (`Walker_Init`) is compared when the chase target at its init is the one the entry fed the port (the
//! monsters can be chasing the decoy point that frame). Patra's children 3-9 come out above Patra once it has
//! flown off its start, so only their type is compared (child 2 comes out at once and is compared in full).
#![cfg(feature = "zcore")]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use zcore::{Rom, ZCore};
use zelda::graphics::monsters::{
    Arrival, Entry, SpawnConfig, entry, room_monsters, room_monsters_entering, slot_types, spawn_spots,
};
use zelda::graphics::{self, RoomState, level_rooms};
use zelda::room_entry::{is_pre_entry, make_room_fresh, pending_room, room_flags_base};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn rom() -> Option<Arc<Rom>> {
    test_rom::bytes().map(|bytes| Rom::from_ines(&bytes).expect("valid Zelda ROM"))
}

/// Every named state (`triforce/states/*.state`), sorted.
fn named_states() -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(repo().join("triforce/states"))
        .expect("states dir")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "state"))
        .collect();
    paths.sort();
    paths
}

/// A CPU byte the tests read: RAM or PRG-RAM.
fn peek(core: &ZCore, addr: u16) -> u8 {
    match addr {
        0x0000..0x0800 => core.ram()[usize::from(addr)],
        0x6000..0x8000 => core.prg_ram()[usize::from(addr - 0x6000)],
        _ => panic!("${addr:04X} is not RAM"),
    }
}

const MODE: usize = 0x12;
const IS_UPDATING_MODE: usize = 0x11;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
const OBJ_DIR: usize = 0x98;
const OBJ_STATE: usize = 0xAC;
const OBJ_TYPE: usize = 0x34F;
const OBJ_UNINITIALIZED: usize = 0x492;
const CHASE_TARGET_X: usize = 0x61;
const CHASE_TARGET_Y: usize = 0x62;
const SPAWN_CYCLE: usize = 0x524;
const EDGE_SPAWN_CELL: usize = 0x525;
const UNDERGROUND_EXIT_TYPE: usize = 0x5A;
const UNDERGROUND_ENTRANCE_TILE: usize = 0x65;
const INV_TRIFORCE: u16 = 0x671;

/// Types whose start facing the game draws at random.
fn random_facing(kind: u8, slot: u8) -> bool {
    matches!(kind, 0x0D | 0x0E | 0x1F | 0x20 | 0x1B..=0x1D | 0x46 | 0x31 | 0x32 | 0x38 | 0x39 | 0x3C)
        || (kind == 0x41 && (slot == 5 || slot == 10))
}

/// A slot as the game had it on the frame its init ran.
#[derive(Clone, Copy, Debug)]
struct Seen {
    kind: u8,
    x: u8,
    y: u8,
    dir: u8,
    chase: (u8, u8),
}

/// What the game did entering one room.
struct Observed {
    level: u8,
    room: u8,
    entry: Entry,
    /// The way in, as far as RAM tells it (None for a cellar exit: the cellar is no longer known).
    arrival: Option<Arrival>,
    types: [u8; 12],
    spots: [(u8, u8); 9],
    cycle_after: u8,
    seen: BTreeMap<u8, Seen>,
}

enum Outcome {
    Observed(Observed),
    /// Not a state before a room with a monster list (already in play, a cave, a cellar).
    NotPreEntry,
    Cellar,
}

fn observe(rom: &Arc<Rom>, prg: &[u8], path: &Path) -> Outcome {
    let file = zcore::state_file::decode(rom, &std::fs::read(path).unwrap())
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut core = ZCore::power_on(rom.clone());
    core.restore(&file.machine);
    let mut level_start = false;
    let mut frames = 0;
    let (level, room) = loop {
        let read = |a: u16| peek(&core, a);
        if is_pre_entry(read)
            && let Some(pending) = pending_room(read)
        {
            break pending;
        }
        let mode = core.ram()[MODE];
        if matches!(mode, 5 | 9 | 0x0B | 0x0C) || frames == 600 {
            return Outcome::NotPreEntry;
        }
        level_start |= matches!(mode, 2 | 3);
        core.run_frame(0, false);
        frames += 1;
    };
    level_start |= core.ram()[MODE] == 3;
    if level > 0 && graphics::level_block(prg, graphics::grid_of(level)).d[usize::from(room)] & 0x3F >= 0x3E {
        return Outcome::Cellar;
    }
    make_room_fresh(&mut core, level, room);
    let flags = room_flags_base(&core, level) + u16::from(room);
    if level > 0 {
        // A fresh room's offer is not taken (`RoomFlags_GetItemTaken`, bit 4), so its person stays.
        core.poke(flags, peek(&core, flags) & !0x10);
    }
    if peek(&core, INV_TRIFORCE) == 0xFF {
        // With all eight pieces the level 9 entrance man leaves at once; the port keeps him.
        core.poke(INV_TRIFORCE, 0x7F);
    }
    let room_flags = peek(&core, flags);
    let (spawn_cycle, edge_cell) = (core.ram()[SPAWN_CYCLE], core.ram()[EDGE_SPAWN_CELL]);
    // A sentinel `Room_EnterCommon` overwrites (it zeroes $0300-$051F, then sets ObjUninitialized to $FF): some
    // states the RAM calls pre-entry were saved after the entry had already run.
    core.poke(OBJ_UNINITIALIZED as u16 + 1, 0x5A);

    // To the end of the frame `Room_EnterCommon` ran in (mode 4's init, which leaves it updating).
    let mut frames = 0;
    while !(core.ram()[MODE] == 4 && core.ram()[IS_UPDATING_MODE] != 0) {
        assert!(frames < 600, "{}: room 0x{room:02x} never entered", path.display());
        core.run_frame(0, false);
        frames += 1;
    }
    if core.ram()[OBJ_UNINITIALIZED + 1] == 0x5A {
        return Outcome::NotPreEntry;
    }
    assert_eq!((core.ram()[0x10], core.ram()[0xEB]), (level, room), "{}: entered another room", path.display());
    let ram = core.ram();
    let (link_dir, link_x, link_y) = (ram[OBJ_DIR], ram[OBJ_X], ram[OBJ_Y]);
    // The room's tile object ($5F-$69, slot $0B) is not a monster; leave it out.
    let types: [u8; 12] = std::array::from_fn(|i| Some(ram[OBJ_TYPE + i]).filter(|&t| t < 0x53).unwrap_or(0));
    let spots: [(u8, u8); 9] = std::array::from_fn(|i| (ram[OBJ_X + 1 + i], ram[OBJ_Y + 1 + i]));
    let cycle_after = ram[SPAWN_CYCLE];
    let arrival = if level_start {
        Some(Arrival::LevelStart)
    } else if ram[UNDERGROUND_EXIT_TYPE] != 0 {
        (level == 0).then_some(Arrival::OutOfCave { walked_out: ram[UNDERGROUND_ENTRANCE_TILE] == 0x24 })
    } else {
        Some(Arrival::FromNeighbour { dir: link_dir })
    };

    // Into play: the walk-in or the rise ends with mode 5.
    let mut frames = 0;
    while core.ram()[MODE] != 5 {
        assert!(frames < 600, "{}: room 0x{room:02x} never reached play", path.display());
        core.run_frame(0, false);
        frames += 1;
    }
    let (settled_x, settled_y) = (core.ram()[OBJ_X], core.ram()[OBJ_Y]);
    let room_entry = Entry {
        link_dir,
        link_x,
        link_y,
        settled_x,
        settled_y,
        chase_x: core.ram()[CHASE_TARGET_X],
        chase_y: core.ram()[CHASE_TARGET_Y],
        spawn_cycle,
        edge_cell,
        room: RoomState { room_flags, opened_doors: 0 },
    };

    // Each slot on the frame its init ran (ObjUninitialized cleared); Patra's children on the frame they come out.
    let expected: BTreeSet<u8> =
        room_monsters_entering(prg, level, room, &room_entry).iter().map(|m| m.slot).collect();
    let mut seen: BTreeMap<u8, Seen> = BTreeMap::new();
    for _ in 0..900 {
        let ram = core.ram();
        for s in 1..12u8 {
            let i = usize::from(s);
            let kind = ram[OBJ_TYPE + i];
            // Types $53 and up are shots, items and tile objects (the overworld's tile object, the push block in
            // slot $0B), not the room's monsters.
            // The whirlwind ($2E) comes for the recorder, not with the room.
            if seen.contains_key(&s) || kind == 0 || kind >= 0x53 || kind == 0x2E || ram[OBJ_UNINITIALIZED + i] != 0 {
                continue;
            }
            if matches!(kind, 0x25 | 0x26) && ram[OBJ_STATE + i] == 0 {
                continue;
            }
            let chase = (ram[CHASE_TARGET_X], ram[CHASE_TARGET_Y]);
            seen.insert(s, Seen { kind, x: ram[OBJ_X + i], y: ram[OBJ_Y + i], dir: ram[OBJ_DIR + i], chase });
        }
        if expected.iter().all(|s| seen.contains_key(s)) || core.ram()[MODE] != 5 {
            break;
        }
        core.run_frame(0, false);
    }
    Outcome::Observed(Observed { level, room, entry: room_entry, arrival, types, spots, cycle_after, seen })
}

#[test]
fn room_monsters_match_the_game() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg();
    let mut rooms_per_level: BTreeMap<u8, usize> = BTreeMap::new();
    let mut slots_per_level: BTreeMap<u8, usize> = BTreeMap::new();
    let mut per_type: BTreeMap<u8, (usize, usize, usize)> = BTreeMap::new(); // slots, positions, facings compared
    let mut arrivals: BTreeMap<String, usize> = BTreeMap::new();
    let (mut not_pre_entry, mut cellars, mut entries_derived, mut entries_exact) = (0, 0, 0, 0);
    let mut failures = Vec::new();
    for path in named_states() {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let o = match observe(&rom, prg, &path) {
            Outcome::Observed(o) => o,
            Outcome::NotPreEntry => {
                not_pre_entry += 1;
                continue;
            }
            Outcome::Cellar => {
                cellars += 1;
                continue;
            }
        };
        let (level, room, e) = (o.level, o.room, o.entry);
        let at = format!("{name}: level {level} room 0x{room:02x} {e:?}");
        *rooms_per_level.entry(level).or_default() += 1;
        *arrivals.entry(format!("{:?}", o.arrival)).or_default() += 1;

        // Room_EnterCommon: the list in slots 1-$0B.
        let types = slot_types(prg, level, room);
        if types[1..] != o.types[1..] {
            failures.push(format!("{at}: slot types {:02X?} != game {:02X?}", &types[1..], &o.types[1..]));
            continue;
        }
        // Spawn_AssignPositions: spots of slots 1-9 and the cycle stored back.
        match spawn_spots(prg, level, room, &e) {
            Some((spots, cycle)) => {
                if spots != o.spots || cycle != o.cycle_after {
                    failures.push(format!(
                        "{at}: spots {spots:02X?} cycle {cycle} != game {:02X?} cycle {}",
                        o.spots, o.cycle_after
                    ));
                }
            }
            None if o.cycle_after != e.spawn_cycle => {
                failures.push(format!("{at}: no spots, but the game moved the cycle to {}", o.cycle_after));
            }
            None => {}
        }
        // Every slot after its init.
        let monsters = room_monsters_entering(prg, level, room, &e);
        let ported: BTreeSet<u8> = monsters.iter().map(|m| m.slot).collect();
        let game: BTreeSet<u8> = o.seen.keys().copied().collect();
        if ported != game {
            failures.push(format!("{at}: slots {ported:?} != game {game:?} ({:02X?})", o.seen));
        }
        for m in &monsters {
            let Some(g) = o.seen.get(&m.slot) else { continue };
            let counts = per_type.entry(m.kind).or_default();
            counts.0 += 1;
            *slots_per_level.entry(level).or_default() += 1;
            if m.kind != g.kind {
                failures.push(format!("{at}: slot {} type {:02X} != game {:02X}", m.slot, m.kind, g.kind));
                continue;
            }
            if !(matches!(m.kind, 0x25 | 0x26) && m.slot != 2) {
                counts.1 += 1;
                if (m.x, m.y) != (g.x, g.y) {
                    failures.push(format!(
                        "{at}: slot {} type {:02X} at ({:02X}, {:02X}) != game ({:02X}, {:02X})",
                        m.slot, m.kind, m.x, m.y, g.x, g.y
                    ));
                }
            }
            if !random_facing(m.kind, m.slot) && g.chase == (e.chase_x, e.chase_y) {
                counts.2 += 1;
                if m.dir != g.dir {
                    failures.push(format!(
                        "{at}: slot {} type {:02X} facing {:X} != game {:X}",
                        m.slot, m.kind, m.dir, g.dir
                    ));
                }
            }
        }
        // The arrival derived from a config: where `entry` puts Link, against where the game put him.
        let configs: Vec<SpawnConfig> = match o.arrival {
            Some(arrival) => vec![SpawnConfig { arrival, spawn_cycle: e.spawn_cycle, edge_cell: e.edge_cell }],
            // Out of a cellar: one of the block's cellars must put Link where the game did.
            None => {
                let block = graphics::level_block(prg, graphics::grid_of(level));
                (0..128u8)
                    .filter(|&c| block.d[usize::from(c)] & 0x3F >= 0x3E)
                    .map(|cellar| SpawnConfig {
                        arrival: Arrival::OutOfCellar { cellar },
                        spawn_cycle: e.spawn_cycle,
                        edge_cell: e.edge_cell,
                    })
                    .collect()
            }
        };
        // From a neighbour, the scroll carries Link 8 pixels a step until he is past the edge, so his coordinate
        // along the travel axis depends on where the last room's exit left him (a doorway gives the derived value,
        // a bombed hole may not), and on the overworld the cross coordinate is wherever he walked off. Compared
        // there: the direction, the walk-in, and in a dungeon the doorway's cross coordinate.
        let same = |c: &SpawnConfig, d: &Entry| {
            let walk = |e: &Entry| (e.settled_x.wrapping_sub(e.link_x), e.settled_y.wrapping_sub(e.link_y));
            if d.link_dir != e.link_dir {
                return false;
            }
            if !matches!(c.arrival, Arrival::FromNeighbour { .. }) {
                return (d.link_x, d.link_y, d.settled_x, d.settled_y) == (e.link_x, e.link_y, e.settled_x, e.settled_y);
            }
            let cross = if d.link_dir & 3 != 0 { (d.link_y, e.link_y) } else { (d.link_x, e.link_x) };
            walk(d) == walk(&e) && (level == 0 || cross.0 == cross.1)
        };
        let derived: Vec<Entry> = configs.iter().map(|c| entry(prg, level, room, c)).collect();
        if configs.iter().zip(&derived).any(|(c, d)| same(c, d)) {
            entries_derived += 1;
            if derived.iter().any(|d| (d.link_x, d.link_y) == (e.link_x, e.link_y)) {
                entries_exact += 1;
            }
        } else {
            failures.push(format!("{at}: arrival {:?} derives {derived:?}", o.arrival));
        }
    }
    eprintln!("states not before a room entry: {not_pre_entry}; before a cellar: {cellars}");
    eprintln!("rooms checked per level: {rooms_per_level:?}");
    eprintln!("slots checked per level: {slots_per_level:?}");
    eprintln!("arrivals: {arrivals:?}; derived from a config: {entries_derived} (Link's position exact: {entries_exact})");
    eprintln!("per type (slots, positions, facings compared):");
    for (kind, (slots, positions, facings)) in &per_type {
        eprintln!("  ${kind:02X}: {slots} {positions} {facings}");
    }
    assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures.join("\n"));
    for level in 0..=9 {
        assert!(rooms_per_level.contains_key(&level), "no state enters a room of level {level}");
    }
}

/// Every room of every level with many configurations: no panic, every slot 1-$0B and once.
#[test]
fn room_monsters_never_panic() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg();
    let (mut rooms, mut calls, mut monsters) = (0, 0, 0);
    for level in 0..=9u8 {
        let block = graphics::level_block(prg, graphics::grid_of(level));
        let info = graphics::level_info(prg, level);
        let cellars: Vec<u8> =
            info[graphics::rom::info::CELLARS..][..10].iter().copied().filter(|&c| c < 0x80).collect();
        let mut arrivals: Vec<Arrival> = [1, 2, 4, 8].map(|dir| Arrival::FromNeighbour { dir }).to_vec();
        arrivals.push(Arrival::LevelStart);
        if level == 0 {
            arrivals.extend([false, true].map(|walked_out| Arrival::OutOfCave { walked_out }));
        } else {
            arrivals.extend(cellars.iter().map(|&cellar| Arrival::OutOfCellar { cellar }));
        }
        for room in level_rooms(prg, level).unwrap() {
            if level > 0 && block.d[usize::from(room)] & 0x3F >= 0x3E {
                continue;
            }
            rooms += 1;
            // The edge cell only matters where monsters walk in from the edges.
            let edge_cells: &[u8] = if level == 0 && block.f[usize::from(room)] & 0x08 != 0 {
                &zelda::room_entry::EDGE_SPAWN_CELLS
            } else {
                &[0x40]
            };
            for &arrival in &arrivals {
                for spawn_cycle in 0..9 {
                    for &edge_cell in edge_cells {
                        let config = SpawnConfig { arrival, spawn_cycle, edge_cell };
                        let list = room_monsters(prg, level, room, &config);
                        calls += 1;
                        monsters += list.len();
                        let mut slots = BTreeSet::new();
                        for m in &list {
                            assert!((1..=0x0B).contains(&m.slot), "L{level} 0x{room:02x} {config:?}: {m:?}");
                            assert!(slots.insert(m.slot), "L{level} 0x{room:02x} {config:?}: slot twice in {list:?}");
                        }
                    }
                }
            }
        }
    }
    eprintln!("{rooms} rooms, {calls} configurations, {monsters} objects");
}

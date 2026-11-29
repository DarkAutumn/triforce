//! A room's monsters at the room's start: the monster list decoded into object slots and each slot's start position,
//! ported from `Room_EnterCommon`, `Spawn_AssignPositions`, `EdgeSpawn_FindNextCell`, `Obj_Init` and the per-type
//! inits, for a room entered fresh (no room history: the full monster count; no item taken). `tests/room_monsters.rs`
//! proves them against the running game.
//!
//! Where the game picks at random, the port takes the pick a random byte of 0 gives (documented on [`Monster::dir`]):
//! the 8-way facing of Keese, Moldorm heads, Manhandla and Digdogger (`Dir_EightWayDirs[0]`), a Tektite's or
//! Boulder's facing (`Tektite_StartDirs[0]`), a Dodongo's (right).

use super::layout::{RoomState, door_type, room_tiles_by_column};
use super::levels::{LevelBlock, grid_of, level_block, level_info};
use super::rom;

/// This file's source: a cache of anything read through it is keyed by its hash.
pub const SOURCE: &str = include_str!("monsters.rs");

/// `Spawn_PosListFacingRight`, `…Left`, `…Down`, `…Up` (bank 5, 9 bytes each): the spawn spots, by the index of
/// Link's direction bit (0 right, 1 left, 2 down, 3 up); a byte is row (high nibble) and column (low nibble).
const SPAWN_SPOT_LISTS: [usize; 4] = [0x1464E, 0x14657, 0x14660, 0x14669];
/// Spots in each list; `SpawnCycle` is an index into it.
const SPAWN_SPOTS: u8 = 9;
/// `Spawn_ObjListAddrs` (bank 5): 30 CPU addresses (bank 5) of the monster lists of ids $62-$7F in `Spawn_ObjLists`.
const OBJ_LIST_ADDRS: usize = 0x1473F;
/// `Tile_WalkableTilesOW` (bank 7, 9 bytes): overworld tiles at or above $89 that are walkable all the same.
const WALKABLE_TILES_OW: usize = 0x1EDEB;
const WALKABLE_TILES_OW_LEN: usize = 9;
/// `Dir_EightWayDirs` (bank 4, 8 bytes): the 8-way directions a random 3-bit number picks.
const EIGHT_WAY_DIRS: usize = 0x1324E;
/// `Tektite_StartDirs` (bank 4, 4 bytes): a Tektite's or Boulder's first direction, by a random 2-bit number.
const TEKTITE_START_DIRS: usize = 0x10733;
/// `Gleeok_SegmentStartYs` (bank 4, 6 bytes): start Y of the neck segments (slot - 1).
const GLEEOK_SEGMENT_START_YS: usize = 0x12087;
/// `Manhandla_SegmentOffsetsX` (bank 4): X offset of a Manhandla segment (slot - 1) from the base. The table is 2
/// bytes and runs on into `Manhandla_SegmentOffsetsY`, so 5 bytes are read, as the game does.
const MANHANDLA_OFFSETS_X: usize = 0x12105;
/// `Manhandla_SegmentOffsetsY` (bank 4, 5 bytes): Y offset of a Manhandla segment (slot - 1) from the base.
const MANHANDLA_OFFSETS_Y: usize = 0x12107;
/// `Zelda_RoomObjXs`, `Zelda_RoomObjYs` (bank 4, 5 bytes each): Zelda (slot 1) and her guard fires (slots 2-5).
const ZELDA_OBJ_XS: usize = 0x128C0;
const ZELDA_OBJ_YS: usize = 0x128C5;
/// `Trap_StartXs`, `Trap_StartYs` (bank 1, 6 bytes each): the traps, by number (slot - generator slot).
const TRAP_XS: usize = 0x0630E;
const TRAP_YS: usize = 0x06314;
/// `RupeeStash_RupeeXs`, `RupeeStash_RupeeYs` (bank 1, 10 bytes each): the rupees, by slot - 1.
const RUPEE_XS: usize = 0x062CE;
const RUPEE_YS: usize = 0x062D8;
/// `LevelInfo_FoeCounts` (level info +$24, 4 bytes): the monster counts room attribute C bits 7-6 pick.
const INFO_FOE_COUNTS: usize = 0x24;
/// `LevelInfo_StartY` (level info +$28): Link's Y when the level starts.
const INFO_START_Y: usize = 0x28;

/// Object slots the room's objects use: 1-$0B (`ObjType+1`..).
const SLOTS: usize = 12;

/// How Link comes into the room, which picks the spawn spot list and the distance test's reference point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arrival {
    /// Scrolled or walked in from the neighbouring room, travelling `dir` (1 right, 2 left, 4 down, 8 up).
    FromNeighbour { dir: u8 },
    /// The level's start (also continue): ($78, `LevelInfo_StartY`), facing up.
    LevelStart,
    /// Overworld, out of the room's cave or level; `walked_out` when the entrance tile is $24 (Y + $10).
    OutOfCave { walked_out: bool },
    /// Dungeon, back up from cellar room `cellar`.
    OutOfCellar { cellar: u8 },
}

/// The chosen spawn configuration: what decides where a room's monsters start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpawnConfig {
    pub arrival: Arrival,
    /// `SpawnCycle` ($524) before the room is entered, 0-8 (0 after reset).
    pub spawn_cycle: u8,
    /// `CurEdgeSpawnCell` ($525), one of `room_entry::EDGE_SPAWN_CELLS` ($40 after reset).
    pub edge_cell: u8,
}

impl Default for SpawnConfig {
    /// Walking up into the room from the one below, the cycle and edge cell as after reset.
    fn default() -> SpawnConfig {
        SpawnConfig { arrival: Arrival::FromNeighbour { dir: 8 }, spawn_cycle: 0, edge_cell: 0x40 }
    }
}

/// One object of the room at its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Monster {
    /// Object slot, 1-$0B.
    pub slot: u8,
    /// `ObjType`.
    pub kind: u8,
    /// `ObjX`, `ObjY` at the start: the game's object coordinates (the play area starts at Y $40; a sprite's top
    /// row on screen is Y + 1).
    pub x: u8,
    pub y: u8,
    /// `ObjDir` at the start (1 right, 2 left, 4 down, 8 up; flyers may combine).
    pub dir: u8,
    /// Whether the game draws it once the room has settled (spawn clouds over); false for a Leever underground, a
    /// Zora under water, a Wallmaster in the wall, a hidden Red Wizzrobe, a worm segment not yet out.
    pub visible: bool,
}

/// Everything about Link's arrival that places the room's objects: what [`SpawnConfig`] stands for, spelled out as
/// the RAM values the game reads (an emulator test fills it from RAM; [`entry`] derives it from a config).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Link's `ObjDir` when `Room_EnterCommon` runs: the direction he travelled, or 4 out of a cave or cellar.
    pub link_dir: u8,
    /// Link's `ObjX`, `ObjY` when `Spawn_AssignPositions` runs (the distance test's reference).
    pub link_x: u8,
    pub link_y: u8,
    /// Link's position when the objects are initialized (mode 5): after the dungeon walk-in or the rise out of a
    /// cave. Edge spawns test their distance against it.
    pub settled_x: u8,
    pub settled_y: u8,
    /// `ChaseTargetX`, `ChaseTargetY` when the objects are initialized (`Walker_Init` faces by it): Link's settled
    /// position, unless the monsters chase the mirrored decoy point.
    pub chase_x: u8,
    pub chase_y: u8,
    /// `SpawnCycle` before the entry (0-8).
    pub spawn_cycle: u8,
    /// `CurEdgeSpawnCell` before the entry.
    pub edge_cell: u8,
    /// The room's state when it is laid out (the spawn tile tests read its tile map).
    pub room: RoomState,
}

/// Link's arrival for a config, as `Room_EnterCommon` places him (`enter-room.asm`) and mode 4 walks him in
/// (`Mode4Enter_UpdateEnterOrLeave`). The room is pristine (`RoomState::default()`).
///
/// `FromNeighbour` leaves the coordinate across the travel direction where the scroll put him; the dungeon
/// doorways fix it (Y $8D for left and right, X $78 for up and down) and the port takes the same values on the
/// overworld, where only `Walker_Init`'s facing can depend on it.
pub fn entry(prg: &[u8], level: u8, room: u8, config: &SpawnConfig) -> Entry {
    let block = level_block(prg, grid_of(level));
    let r = usize::from(room);
    let (dir, (x, y), (sx, sy)) = match config.arrival {
        Arrival::FromNeighbour { dir } => {
            let at = match dir {
                1 => (0x00, 0x8D),
                2 => (0xF0, 0x8D),
                4 => (0x78, 0x3D),
                8 => (0x78, 0xDD),
                _ => panic!("direction {dir} is not 1, 2, 4 or 8"),
            };
            (dir, at, walk_in(&block, level, r, dir, at))
        }
        Arrival::LevelStart => {
            let at = (0x78, level_info(prg, level)[INFO_START_Y]);
            (8, at, walk_in(&block, level, r, 8, at))
        }
        Arrival::OutOfCave { walked_out } => {
            assert_eq!(level, 0, "only overworld rooms have caves");
            // Way 1: X = attribute A bits 7-4 * $10, Y = attribute F bits 2-0 * $10 + $4D; out of an opening ($24)
            // Link starts $10 lower and rises to it.
            let (x, y) = (block.a[r] & 0xF0, ((block.f[r] & 7) << 4) + 0x4D);
            (4, (x, y + if walked_out { 0x10 } else { 0 }), (x, y))
        }
        Arrival::OutOfCellar { cellar } => {
            assert!(level > 0, "only dungeon rooms have cellars");
            // `Warp_CheckSubroomExit`: from the cellar's attribute C, X = high nibble * $10, Y = low nibble * $10 + $0D.
            let c = block.c[usize::from(cellar)];
            let at = (c & 0xF0, (c << 4) | 0x0D);
            (4, at, at)
        }
    };
    Entry {
        link_dir: dir,
        link_x: x,
        link_y: y,
        settled_x: sx,
        settled_y: sy,
        chase_x: sx,
        chase_y: sy,
        spawn_cycle: config.spawn_cycle,
        edge_cell: config.edge_cell,
        room: RoomState::default(),
    }
}

/// Where the dungeon walk-in leaves Link: `Room_EnterCommon@ChooseWalkDistance` sets his grid offset to $18 through
/// an open or key door (types 0, 5, 6) and $28 otherwise (`Mode4Enter_WalkInGridOffsets`); mode 4 walks him in his
/// direction until the offset is 8, so $10 or $20 pixels. No walk on the overworld.
fn walk_in(block: &LevelBlock, level: u8, r: usize, dir: u8, (x, y): (u8, u8)) -> (u8, u8) {
    if level == 0 {
        return (x, y);
    }
    // The door he came through: the side opposite his direction (index 0 E, 1 W, 2 S, 3 N).
    let side = match dir {
        1 => 1,
        2 => 0,
        4 => 3,
        _ => 2,
    };
    let distance = match door_type(block.a[r], block.b[r], side) {
        0 | 5 | 6 => 0x10,
        _ => 0x20,
    };
    match dir {
        1 => (x.wrapping_add(distance), y),
        2 => (x.wrapping_sub(distance), y),
        4 => (x, y.wrapping_add(distance)),
        _ => (x, y.wrapping_sub(distance)),
    }
}

/// Every object slot the game fills for the room entered fresh, at its start position and facing, sorted by slot.
/// Cellars (dungeon rooms with attribute D bits 5-0 >= $3E) are not rooms with monster lists.
pub fn room_monsters(prg: &[u8], level: u8, room: u8, config: &SpawnConfig) -> Vec<Monster> {
    room_monsters_entering(prg, level, room, &entry(prg, level, room, config))
}

/// The room's monster list id and count (`Room_EnterCommon`, a fresh room): id = attribute C bits 5-0, + $40 with
/// attribute D bit 7; count = `LevelInfo_FoeCounts[C bits 7-6]`, 1 for ids $32-$61.
fn monster_list(prg: &[u8], block: &LevelBlock, level: u8, r: usize) -> (u8, u8) {
    let c = block.c[r];
    let id = (c & 0x3F) + if block.d[r] & 0x80 != 0 { 0x40 } else { 0 };
    let count = if (0x32..0x62).contains(&id) { 1 } else { level_info(prg, level)[INFO_FOE_COUNTS + usize::from(c >> 6)] };
    (id, count)
}

/// `ObjType` of slots 0-$0B after `Room_EnterCommon` (index = slot; slot 0, Link, is 0 here): ids below $62 fill
/// slots 1..=count with the id, ids $62-$7F copy count bytes of the list `Spawn_ObjListAddrs` points to (a 0 leaves
/// the slot empty; a count longer than the list reads on into the next one).
pub fn slot_types(prg: &[u8], level: u8, room: u8) -> [u8; SLOTS] {
    let block = level_block(prg, grid_of(level));
    let (id, count) = monster_list(prg, &block, level, usize::from(room));
    let mut types = [0u8; SLOTS];
    if id == 0 || count == 0 {
        return types;
    }
    let count = usize::from(count);
    if id < 0x62 {
        types[1..=count].fill(id);
    } else {
        let list = rom::bank5_offset(rom::read_addr(prg, OBJ_LIST_ADDRS + 2 * usize::from(id - 0x62)));
        types[1..=count].copy_from_slice(&prg[list..][..count]);
    }
    types
}

/// `Spawn_AssignPositions`: the spawn spots of slots 1-9 and the `SpawnCycle` it stores back, or None when it
/// assigns none (list id 0 or $37, count 0, an overworld room whose monsters walk in from the edges).
///
/// The spot list of Link's direction is walked cyclically from `SpawnCycle`; a spot is safe when the tile under its
/// hotspot (X, Y + $0B) is below `RoomFirstUnwalkableTile` ($89 overworld, where `Tile_WalkableTilesOW` count as
/// walkable; $78 dungeon) and Link is $22 or more away on an axis (`Spawn_IsFarFromLink`); slot k gets the k-th
/// safe spot. With no safe spot at all the game never leaves the loop; the port then stops after one lap with
/// every slot on its last tried spot.
pub fn spawn_spots(prg: &[u8], level: u8, room: u8, entry: &Entry) -> Option<([(u8, u8); 9], u8)> {
    let block = level_block(prg, grid_of(level));
    let r = usize::from(room);
    let (id, count) = monster_list(prg, &block, level, r);
    if id == 0 || id == 0x37 || (level == 0 && block.f[r] & 0x08 != 0) || count == 0 {
        return None;
    }
    assert!(entry.spawn_cycle < SPAWN_SPOTS, "SpawnCycle {} is not 0-8", entry.spawn_cycle);
    assert!(entry.link_dir & 0x0F != 0, "Link's direction {:#x} has no direction bit", entry.link_dir);
    let list = &prg[SPAWN_SPOT_LISTS[entry.link_dir.trailing_zeros() as usize]..][..usize::from(SPAWN_SPOTS)];
    let tiles = room_tiles_by_column(prg, level, room, entry.room);
    let walkable = &prg[WALKABLE_TILES_OW..][..WALKABLE_TILES_OW_LEN];
    let first_unwalkable = if level == 0 { 0x89 } else { 0x78 };
    let is_safe = |x: u8, y: u8| {
        let row = usize::from(y.wrapping_add(0x0B).wrapping_sub(0x40) >> 3);
        let mut tile = tiles[usize::from(x >> 3) * 22 + row];
        if level == 0 && walkable.contains(&tile) {
            tile = 0x26;
        }
        tile < first_unwalkable && is_far_from_link(x, y, entry.link_x, entry.link_y)
    };
    let (mut spots, mut slot, mut index, mut unsafe_run) = ([(0u8, 0u8); 9], 0usize, entry.spawn_cycle, 0u8);
    while slot < 9 && unsafe_run < SPAWN_SPOTS {
        let b = list[usize::from(index)];
        let (x, y) = (b << 4, (b & 0xF0) | 0x0D);
        spots[slot] = (x, y);
        if is_safe(x, y) {
            slot += 1;
            unsafe_run = 0;
        } else {
            unsafe_run += 1;
        }
        index = (index + 1) % SPAWN_SPOTS;
    }
    for s in slot + 1..9 {
        spots[s] = spots[slot.min(8)];
    }
    Some((spots, index))
}

/// `Spawn_IsFarFromLink`: $22 or more on either axis, each difference made positive by `Math_Abs` as a byte ($80
/// stays $80; a real distance of $DF or more reads as $21 or less).
fn is_far_from_link(x: u8, y: u8, link_x: u8, link_y: u8) -> bool {
    let abs = |v: u8| if v & 0x80 != 0 { v.wrapping_neg() } else { v };
    abs(link_x.wrapping_sub(x)) >= 0x22 || abs(link_y.wrapping_sub(y)) >= 0x22
}

/// `EdgeSpawn_FindNextCell`: from the stored cell, the next cell counterclockwise on the screen's outer ring whose
/// top-left tile is below $84; after a full lap with none, the stored cell. `tiles` is by column (22 a column); a
/// row above the play area reads on into the next column, as the game's pointer does.
fn find_next_cell(tiles: &[u8; 704], stored: u8) -> u8 {
    let mut c = stored;
    // A cell off the ring never comes back to the stored one; the game would loop for ever.
    for _ in 0..256 {
        match c & 0x0F {
            0x0 => c = c.wrapping_add(0x10),
            0xF => c = c.wrapping_add(0xF0),
            _ => {}
        }
        match c & 0xF0 {
            0xE0 => c = c.wrapping_add(1),
            0x40 => c = c.wrapping_sub(1),
            _ => {}
        }
        let row = usize::from((c & 0xF0).wrapping_sub(0x40) >> 3);
        if tiles[usize::from(c & 0x0F) * 2 * 22 + row] < 0x84 || c == stored {
            return c;
        }
    }
    stored
}

/// `Walker_Init`: faces vertically toward the chase target when the vertical difference is smaller than the
/// horizontal one, else horizontally away from it; differences are (target - monster) as unsigned bytes.
fn walker_facing(x: u8, y: u8, chase_x: u8, chase_y: u8) -> u8 {
    let horizontal = if chase_x >= x { 2 } else { 1 };
    let vertical = if chase_y >= y { 4 } else { 8 };
    if chase_y.wrapping_sub(y) >= chase_x.wrapping_sub(x) { horizontal } else { vertical }
}

/// Whether the game draws an object of `kind` in `slot` once the room has settled (its spawn cloud over), as the
/// inits leave it: not a Leever underground (burrower state 0), a Zora under water, the boulder spawner, a Red
/// Wizzrobe hidden until it appears near Link, a Wallmaster inside the wall, Ganon (invisible but for the opening
/// scene and after hits), a Patra child but the first (`Patra_UpdateChild` brings slot 2 out first), a Lanmola or
/// Moldorm segment but the heads (slots 5 and $0A; the others start with no direction and are not drawn).
pub fn starts_visible(kind: u8, slot: u8) -> bool {
    match kind {
        0x0F | 0x10 | 0x11 | 0x1F | 0x24 | 0x27 | 0x3E => false,
        0x25 | 0x26 => slot == 2,
        0x3A | 0x3B | 0x41 => slot == 5 || slot == 0x0A,
        _ => true,
    }
}

/// An object slot while the port runs the inits.
#[derive(Clone, Copy, Default)]
struct Slot {
    kind: u8,
    x: u8,
    y: u8,
    dir: u8,
    /// `ObjUninitialized`: room entry sets it in slots 1-$0B; `Obj_Init` runs for a typed slot that has it.
    uninitialized: bool,
}

/// [`room_monsters`] for an arrival spelled out in RAM terms. Runs the game's object loop (slots $0B down to 1, one
/// pass a frame) until every typed slot has been initialized, porting `Obj_Init` and the per-type init of every type
/// a first-quest room list holds and of the objects those inits make.
pub fn room_monsters_entering(prg: &[u8], level: u8, room: u8, entry: &Entry) -> Vec<Monster> {
    let block = level_block(prg, grid_of(level));
    let r = usize::from(room);
    let types = slot_types(prg, level, room);
    let mut slots = [Slot::default(); SLOTS];
    for (s, slot) in slots.iter_mut().enumerate().skip(1) {
        *slot = Slot { kind: types[s], uninitialized: true, ..Slot::default() };
    }
    if let Some((spots, _)) = spawn_spots(prg, level, room, entry) {
        for (s, &(x, y)) in spots.iter().enumerate() {
            (slots[s + 1].x, slots[s + 1].y) = (x, y);
        }
    }
    let mut init = Init {
        prg,
        entry,
        edge_spawns: level == 0 && block.f[r] & 0x08 != 0,
        edge_cell: entry.edge_cell,
        tiles: room_tiles_by_column(prg, level, room, entry.room),
        slots,
    };
    // Inits make objects for a later pass at most once more (fires, Patra's children), so a few passes finish.
    for _ in 0..4 {
        let mut ran = false;
        for s in (1..SLOTS).rev() {
            if init.slots[s].kind != 0 && init.slots[s].uninitialized {
                init.slots[s].uninitialized = false;
                init.run(s);
                ran = true;
            }
        }
        if !ran {
            break;
        }
    }
    (1..SLOTS)
        .filter(|&s| init.slots[s].kind != 0)
        .map(|s| {
            let o = init.slots[s];
            let visible = starts_visible(o.kind, s as u8);
            Monster { slot: s as u8, kind: o.kind, x: o.x, y: o.y, dir: o.dir, visible }
        })
        .collect()
}

/// The state `Obj_Init` and the per-type inits work on.
struct Init<'a> {
    prg: &'a [u8],
    entry: &'a Entry,
    /// An overworld room whose monsters walk in from the screen edges (attribute F bit 3).
    edge_spawns: bool,
    /// `CurEdgeSpawnCell`.
    edge_cell: u8,
    tiles: [u8; 704],
    slots: [Slot; SLOTS],
}

impl Init<'_> {
    /// `Dir_EightWayDirs[0]`: the 8-way facing a random byte of 0 picks.
    fn random_eight_way(&self) -> u8 {
        self.prg[EIGHT_WAY_DIRS]
    }

    /// `Obj_Init` for slot `s`: the edge walk-in, then the type's init (`Obj_Init_JumpTable`).
    fn run(&mut self, s: usize) {
        let kind = self.slots[s].kind;
        if self.edge_spawns && !matches!(kind, 0x11 | 0x40 | 0x1E | 0x2E) && kind < 0x53 {
            self.walk_in_from_edge(s);
        }
        let prg = self.prg;
        let Entry { chase_x, chase_y, .. } = *self.entry;
        let o = &mut self.slots[s];
        match kind {
            // Walker_Init, alone or at the end of the type's own init (Octorok_InitSlowOrGhini/Fast, Leever_Init,
            // Darknut_Init, Rope_Init, Bubble_Init, Gel_Init).
            0x01..=0x0C | 0x0F | 0x10 | 0x12..=0x17 | 0x21 | 0x28 | 0x2A..=0x2D | 0x30 => {
                o.dir = walker_facing(o.x, o.y, chase_x, chase_y);
            }
            // Tektite_Init, Boulder_Init, Boulder_InitSpawner: `Tektite_StartDirs[Random+1,X & 3]`.
            0x0D | 0x0E | 0x1F | 0x20 => o.dir = prg[TEKTITE_START_DIRS],
            // Peahat_Init: faces up.
            0x1A => o.dir = 8,
            // Keese_InitBlue, Keese_InitRedOrBlack, Gleeok_InitFlyingHead: `Dir_EightWayDirs[Random,X & 7]`.
            0x1B..=0x1D | 0x46 => o.dir = prg[EIGHT_WAY_DIRS],
            // Patra's children: `Patra_UpdateChild` brings each out above Patra (slot 1), radius $2C ($25) or $18
            // ($26), direction $80; slot 2 at its first update, the others one by one as slot 2 orbits.
            0x25 | 0x26 => {
                let (px, py) = (self.slots[1].x, self.slots[1].y);
                let o = &mut self.slots[s];
                o.x = px;
                o.y = py.wrapping_sub(if kind == 0x25 { 0x2C } else { 0x18 });
                o.dir = 0x80;
            }
            // PondFairy_Init.
            0x2F => (o.x, o.y) = (0x78, 0x7D),
            // Dodongo_Init: right when Random,X < $80.
            0x31 | 0x32 => o.dir = 1,
            // Gohma_Init.
            0x33 | 0x34 => (o.x, o.y) = (0x80, 0x70),
            0x35 => self.rupee_stash(),
            0x36 | 0x4B..=0x52 => self.person_with_fires(s),
            0x37 => self.zelda(),
            // Digdogger_InitWith3Children / …With1Child (which retypes itself $38).
            0x38 | 0x39 => {
                o.dir = prg[EIGHT_WAY_DIRS];
                o.kind = 0x38;
            }
            0x3A | 0x3B => self.lanmola(),
            0x3C => self.manhandla(s),
            // Aquamentus_Init.
            0x3D => (o.x, o.y) = (0xB0, 0x80),
            0x41 => self.moldorm(),
            0x42..=0x45 => self.gleeok(),
            0x47 | 0x48 => self.patra(s),
            0x49 | 0x4A => self.traps(s),
            _ => {}
        }
    }

    /// `Obj_Init@InitMonsterFromEdge`: the monster enters at the next open ring cell (X = column * $10, Y = row *
    /// $10 - 3); a cell within $22 of Link on both axes is used up and the same monster tries the next one.
    fn walk_in_from_edge(&mut self, s: usize) {
        for _ in 0..64 {
            self.edge_cell = find_next_cell(&self.tiles, self.edge_cell);
            let (x, y) = (self.edge_cell << 4, (self.edge_cell & 0xF0).wrapping_sub(3));
            (self.slots[s].x, self.slots[s].y) = (x, y);
            if is_far_from_link(x, y, self.entry.settled_x, self.entry.settled_y) {
                return;
            }
        }
    }

    /// `RupeeStash_Init_Full`: ten rupees of type $35 in slots $0A-$01, initialized, from the tables.
    fn rupee_stash(&mut self) {
        for t in (1..=10).rev() {
            self.slots[t] = Slot {
                kind: 0x35,
                x: self.prg[RUPEE_XS + t - 1],
                y: self.prg[RUPEE_YS + t - 1],
                dir: self.slots[t].dir,
                uninitialized: false,
            };
        }
    }

    /// `Person_SetUpWithFires` at ($78, $80) (every dungeon person's and the Grumble Goriya's init): standing fires
    /// typed into slots 2 and 3, placed in slots `s` + 1 and `s` + 2 at X $48 and $A8; they init on the next pass.
    /// A fresh room's offer is not taken, and Link has not all eight Triforce pieces (else the level 9 entrance man
    /// leaves).
    fn person_with_fires(&mut self, s: usize) {
        (self.slots[s].x, self.slots[s].y) = (0x78, 0x80);
        self.slots[2].kind = 0x40;
        self.slots[3].kind = 0x40;
        for (t, x) in [(s + 1, 0x48), (s + 2, 0xA8)] {
            if t < SLOTS {
                (self.slots[t].x, self.slots[t].y) = (x, 0x80);
            }
        }
    }

    /// `Zelda_Init`: guard fires $3F in slots 2-5 (they init on the next pass) and Zelda $37 in slot 1, from the
    /// tables.
    fn zelda(&mut self) {
        for t in (1..=5).rev() {
            let o = &mut self.slots[t];
            (o.x, o.y, o.kind) = (self.prg[ZELDA_OBJ_XS + t - 1], self.prg[ZELDA_OBJ_YS + t - 1], 0x3F);
        }
        self.slots[1].kind = 0x37;
    }

    /// `Lanmola_Init`: slots $01-$0A all slot 1's type at ($40, $8D), direction 0, initialized; the heads (slots 5,
    /// $0A) face up. A segment without a direction is not drawn.
    fn lanmola(&mut self) {
        let kind = self.slots[1].kind;
        for t in 1..=10 {
            let head = t == 5 || t == 10;
            self.slots[t] = Slot {
                kind,
                x: 0x40,
                y: 0x8D,
                dir: if head { 8 } else { 0 },
                uninitialized: false,
            };
        }
    }

    /// `Manhandla_Init`: slots 1-5 type $3C with slot 1's direction, initialized, at slot 5's spawn spot plus each
    /// segment's offset (1 up hand, 2 down, 3 left, 4 right, 5 the base); the base is placed first.
    fn manhandla(&mut self, s: usize) {
        self.slots[s].dir = self.random_eight_way();
        for t in (1..=5).rev() {
            let dx = self.prg[MANHANDLA_OFFSETS_X + t - 1];
            let dy = self.prg[MANHANDLA_OFFSETS_Y + t - 1];
            let (bx, by, dir) = (self.slots[5].x, self.slots[5].y, self.slots[1].dir);
            self.slots[t] = Slot {
                kind: 0x3C,
                x: bx.wrapping_add(dx),
                y: by.wrapping_add(dy),
                dir,
                uninitialized: false,
            };
        }
    }

    /// `Moldorm_Init`: slots $01-$0A type $41 at ($80, $70), direction 0 (not drawn), initialized; the heads (slots
    /// 5, $0A) take a random 8-way direction.
    fn moldorm(&mut self) {
        for t in 1..=10 {
            let head = t == 5 || t == 10;
            self.slots[t] = Slot {
                kind: 0x41,
                x: 0x80,
                y: 0x70,
                dir: if head { self.random_eight_way() } else { 0 },
                uninitialized: false,
            };
        }
    }

    /// `Gleeok_Init`: the neck segments' start positions in slots 1-6 (X $7C, `Gleeok_SegmentStartYs`), slots 2-7
    /// marked initialized. Slots 2-6 keep type 0 (work slots `Gleeok_Update` loads each neck into), so only slot 1
    /// is an object; it draws the body and every neck.
    fn gleeok(&mut self) {
        for t in 1..=6 {
            (self.slots[t].x, self.slots[t].y) = (0x7C, self.prg[GLEEOK_SEGMENT_START_YS + t - 1]);
        }
        for slot in &mut self.slots[2..=7] {
            slot.uninitialized = false;
        }
    }

    /// `Patra_Init`: Patra at ($80, $70) facing up; its children ($25 for Patra $47, $26 for $48) typed into slots
    /// 2-9, initialized on the next pass.
    fn patra(&mut self, s: usize) {
        let o = &mut self.slots[s];
        (o.x, o.y, o.dir) = (0x80, 0x70, 8);
        let child = if self.slots[1].kind == 0x47 { 0x25 } else { 0x26 };
        for slot in &mut self.slots[2..=9] {
            slot.kind = child;
        }
    }

    /// `Trap_Init_Full`: six traps (generator $49) or four ($4A), type $49, initialized, in slots `s`.. from the
    /// tables.
    fn traps(&mut self, s: usize) {
        let last = if self.slots[s].kind == 0x49 { 5 } else { 3 };
        for n in (0..=last).rev() {
            let t = s + n;
            if t < SLOTS {
                self.slots[t] = Slot {
                    kind: 0x49,
                    x: self.prg[TRAP_XS + n],
                    y: self.prg[TRAP_YS + n],
                    dir: self.slots[t].dir,
                    uninitialized: false,
                };
            }
        }
    }
}

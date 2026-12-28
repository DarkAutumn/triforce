//! The decoded game state at one frame.
//!
//! A [`GameView`] owns a copy of the 10,240-byte RAM image and decodes Link, enemies, items, projectiles and hazards
//! once ([`ObjectClass`] sorts the object slots).
//! The room model and bomb walls are decoded on first use.

use crate::enums::{
    AnimationKind, AnimationState, ArrowKind, BoomerangKind, Direction, MapLocation, ObjectClass,
    GAMEPLAY_START_Y, Position, SwordKind, Tile, enemy,
};
use crate::game_map::GameMap;
use crate::room::{COLS, ROWS, Room, Tiles};
use crate::tables::{self, RAM_SIZE, SRAM_OFFSET};
use crate::vars::Var;
use crate::watch::Watch;
use std::sync::{Arc, OnceLock};

pub const MODE_GAME_OVER: u8 = 8;
pub const MODE_CELLAR: u8 = 9;
pub const MODE_CAVE: u8 = 11;
pub const MODE_DYING: u8 = 17;

const OBJ_BLOCK_ID: u8 = 0x68;
/// The pushed gravestone's tile object (Q1 room 0x21, in the push block's slot).
const OBJ_GRAVESTONE_ID: u8 = 0x65;
const PUSH_BLOCK_SLOT: usize = 11;
/// The first of the floor tiles a push block leaves where it stood (asm:PushBlock_State0Idle), walkable like the rest.
const PUSHED_FROM_TILE: u8 = 0x74;
/// asm:RoomFirstUnwalkableTile: tiles at or above it block movement.
const ADDR_FIRST_UNWALKABLE: u16 = 0x34A;

const ANIMATION_BEAMS_ACTIVE: u8 = 16;
const ANIMATION_BEAMS_HIT: u8 = 17;
const ANIMATION_MAGIC_ROD_ACTIVE: u8 = 0x80;
const ANIMATION_FLAME_ACTIVE: u8 = 0x22;
const ANIMATION_BOMBS_ACTIVE: u8 = 18;
const ANIMATION_BOMBS_EXPLODED: [u8; 2] = [19, 20];
const ANIMATION_ARROW_ACTIVE: u8 = 10;
const ANIMATION_ARROW_END: u8 = 21;
const ANIMATION_BOOMERANG_MIN: u8 = 0x10;
const ANIMATION_BOOMERANG_MAX: u8 = 0x57;

// NES doorway coordinates (asm:Doorway_RequiredCoords) and screen/room bounds (asm:Link_ScreenEdgeBounds,
// asm:Room_ObjBoundsUW).
const DOORWAY_REQUIRED_X: i32 = 0x78;
const DOORWAY_REQUIRED_Y: i32 = 0x8D;
const CAVE_PERSON_LINE_Y: i32 = 0x8E;
/// `Link_GoStraight` (asm:Link_ModifyDirOnGridLine case 4): Link keeps his direction until the next grid point.
const LINK_GO_STRAIGHT: u16 = 0x57;
const OW_EDGE_N: i32 = 0x3D;
const OW_EDGE_W: i32 = 0x00;
const OW_EDGE_E: i32 = 0xF0;
// Room_BoundDir's bounds as `at_dungeon_bound` tests them: Link stops on X $20..$D0, Y $5D..$BD.
const UW_BOUND_L: i32 = 0x21;
const UW_BOUND_R: i32 = 0xD0;
const UW_BOUND_T: i32 = 0x5E;
const UW_BOUND_B: i32 = 0xBD;

/// asm:GleeokDeadNeckMask: bit n set once neck n's head is cut off.
pub const GLEEOK_DEAD_NECK_MASK: usize = 0x511;
/// Each neck's segment X / Y arrays (asm:Gleeok_NeckXAddrsLo/Hi, asm:Gleeok_NeckYAddrsLo/Hi): index 0 is the base
/// (slot 1), index 4 the head (slot 5) while the neck is worked on.
pub const GLEEOK_NECK_X: [usize; 4] = [0x438, 0x452, 0x46C, 0x395];
pub const GLEEOK_NECK_Y: [usize; 4] = [0x445, 0x45F, 0x479, 0x3BD];
const GLEEOK_HEAD_SEGMENT: usize = 4;
/// The attached heads share slot 5's HP byte and invincibility timer (asm:Gleeok_Update@LoadNeckBytes).
pub const GLEEOK_HEAD_SLOT: usize = 5;

/// The attached heads of a Gleeok in slot 1 (types $42-$45, `type - $41` necks; zelda-asm `enemies.md` `# Gleeok`):
/// (neck, head position) for every neck whose head is not cut off.  Empty without a Gleeok or while he dies.
pub fn gleeok_heads(ram: &[u8]) -> Vec<(usize, Position)> {
    let id = ram[tables::OBJ_ID.0 + 1];
    let dying = (16..=19).contains(&ram[tables::OBJ_SPAWN_STATE.0 + 1]);
    if !(enemy::GLEEOK..=enemy::GLEEOK4).contains(&id) || dying {
        return Vec::new();
    }
    let dead = ram[GLEEOK_DEAD_NECK_MASK];
    (0..(id - 0x41) as usize)
        .filter(|n| dead & (1 << n) == 0)
        .map(|n| {
            let (x, y) = (
                ram[GLEEOK_NECK_X[n] + GLEEOK_HEAD_SEGMENT],
                ram[GLEEOK_NECK_Y[n] + GLEEOK_HEAD_SEGMENT],
            );
            (n, Position::new(x as i32, y as i32))
        })
        .collect()
}

/// Tiles an object of `dims` at `position` overlaps with Link's top-left tile (`link_overlap_tiles`).
pub fn overlap_tiles(position: Position, dims: (i32, i32)) -> Vec<Tile> {
    let (tx, ty) = position.tile();
    let mut out = Vec::with_capacity(((dims.0 + 1) * (dims.1 + 1)) as usize);
    for x in -1..dims.0 {
        for y in -1..dims.1 {
            out.push((tx + x, ty + y));
        }
    }
    out
}

/// How the game hands an item to Link (round 40, 2.0.1.0: an item's targets are the tiles Link takes it from).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take {
    /// A room item, a drop, the Triforces (asm:Item_TryTake): |Link X - item X| < 9 and |Link Y + 3 - item Y| < 9,
    /// so Link's X within 8 of the item's and his Y from 11 above it to 5 below.
    Box,
    /// A cave ware (asm:Cave_State2TalkOrShopOrDoorCharge): Link's X equal to the ware's, his Y within 5 of $98.
    Ware,
}

/// The X and Y ranges Link's position keeps to in play: a dungeon's (and a cave's or cellar's) walls stop him at X
/// $20..$D0, Y $5D..$BD (asm:Room_ObjBoundsUW); the overworld's screen edges at X $00..$F0, Y $3D..$DD.
pub type LinkBounds = [(i32, i32); 2];
pub const UW_LINK_BOUNDS: LinkBounds = [(0x20, UW_BOUND_R), (0x5D, UW_BOUND_B)];
pub const OW_LINK_BOUNDS: LinkBounds = [(OW_EDGE_W, OW_EDGE_E), (OW_EDGE_N, 0xDD)];

/// Link's X or Y on its grid line within a tile (X on a multiple of 8, Y on $xD: 5 into the tile's rows).
const GRID_IN_TILE: [i32; 2] = [0, 5];
const TILE_ORIGIN: [i32; 2] = [0, GAMEPLAY_START_Y];

/// The pixels of `axis` (0 X, 1 Y) the take test passes for an item at `at`.
fn take_window(take: Take, at: Position, axis: usize) -> (i32, i32) {
    match (take, axis) {
        (Take::Box, 0) => (at.x - 8, at.x + 8),
        (Take::Box, _) => (at.y - 11, at.y + 5),
        (Take::Ware, 0) => (at.x, at.x),
        (Take::Ware, _) => (0x98 - 5, 0x98 + 5),
    }
}

/// The tiles of `axis` whose span (within Link's `bound`) meets `window` (`all`: lies wholly inside it).
fn axis_tiles(window: (i32, i32), bound: (i32, i32), axis: usize, all: bool) -> Vec<i32> {
    let origin = TILE_ORIGIN[axis];
    let first = (bound.0 - origin).div_euclid(8);
    let last = (bound.1 - origin).div_euclid(8);
    (first..=last)
        .filter(|&t| {
            let (lo, hi) = ((origin + 8 * t).max(bound.0), (origin + 8 * t + 7).min(bound.1));
            if all { window.0 <= lo && hi <= window.1 } else { lo <= window.1 && window.0 <= hi }
        })
        .collect()
}

/// The tiles Link takes an item at `at` from (round 40, the lead's rule for 2.0.1.0: "an item's target tiles are the
/// tiles Link can take it from, nothing wider"), axis by axis: the tiles every one of whose positions within Link's
/// `bounds` passes the take test; on an axis where no tile does (a ware's single X; an item low in a dungeon room,
/// whose bottom row Link can't fill), the tiles whose grid line passes it (Link standing on the tile's grid point
/// takes it).
pub fn take_tiles(at: Position, take: Take, bounds: LinkBounds) -> Vec<Tile> {
    let [xs, ys] = [0, 1].map(|axis| {
        let window = take_window(take, at, axis);
        let full = axis_tiles(window, bounds[axis], axis, true);
        if !full.is_empty() {
            return full;
        }
        let grid = |t: i32| TILE_ORIGIN[axis] + 8 * t + GRID_IN_TILE[axis];
        axis_tiles(window, bounds[axis], axis, false)
            .into_iter()
            .filter(|&t| (window.0..=window.1).contains(&grid(t)) && (bounds[axis].0..=bounds[axis].1).contains(&grid(t)))
            .collect()
    });
    xs.iter().flat_map(|&c| ys.iter().map(move |&r| (c, r))).collect()
}

/// Tiles an object of `dims` at `position` occupies (`self_tiles`).
pub fn self_tiles(position: Position, dims: (i32, i32)) -> Vec<Tile> {
    let (tx, ty) = position.tile();
    let mut out = Vec::with_capacity((dims.0 * dims.1) as usize);
    for x in 0..dims.0 {
        for y in 0..dims.1 {
            out.push((tx + x, ty + y));
        }
    }
    out
}

/// Distance from Link and the normalized direction to an object (float32, as the torch original).
fn distance_and_vector(position: Position, link: Position) -> (f32, (f32, f32)) {
    let (dx, dy) = ((position.x - link.x) as f32, (position.y - link.y) as f32);
    let d = (dx * dx + dy * dy).sqrt();
    if d.abs() < 1e-5 {
        (0.0, (0.0, 0.0))
    } else {
        (d, (dx / d, dy / d))
    }
}

/// Link (object slot 0).
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub position: Position,
    pub direction: Direction,
    pub status: u8,
}

impl Link {
    pub fn tile(&self) -> Tile {
        self.position.tile()
    }

    pub fn dims(&self) -> (i32, i32) {
        (2, 2)
    }
}

/// A monster in slots 1-11 ([`ObjectClass::Monster`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Enemy {
    pub index: u8,
    pub id: u8,
    pub position: Position,
    pub direction: Direction,
    pub health: i32,
    pub stun_timer: i32,
    pub spawn_state: u8,
    pub status: u8,
    pub distance: f32,
    pub vector: (f32, f32),
}

impl Enemy {
    /// Tiles (8 px) the monster covers from its position: Aquamentus 3x3, the big Digdogger 4x4 (32x32 px, tested at
    /// four 16x16 corners, zelda-asm/docs/enemies.md "# Digdogger"), the rest 2x2.
    pub fn dims(&self) -> (i32, i32) {
        match self.id {
            enemy::AQUAMENTUS => (3, 3),
            enemy::DIGDOGGER2 | enemy::DIGDOGGER3 => (4, 4),
            _ => (2, 2),
        }
    }

    /// The big Digdogger (`$38`, `$39` before its init): no weapon touches it until the recorder splits it into the
    /// small one (`$18`, an ordinary monster; attribute `$A9`, asm:Collision_CheckMonsterVsWeaponsAndLink).
    pub fn is_big_digdogger(&self) -> bool {
        matches!(self.id, enemy::DIGDOGGER2 | enemy::DIGDOGGER3)
    }

    pub fn tile(&self) -> Tile {
        self.position.tile()
    }

    /// Hit enough to die but not yet removed: death sparkle metastates $10-$13.
    pub fn is_dying(&self) -> bool {
        (16..=19).contains(&self.spawn_state)
    }

    /// Targetable (and able to touch Link): surfaced Leevers/Zoras, an on-screen Wallmaster, else spawned.
    pub fn is_active(&self) -> bool {
        let status = self.status;
        match self.id {
            enemy::RED_LEEVER | enemy::BLUE_LEEVER => status == 3,
            enemy::ZORA => (2..=4).contains(&status),
            enemy::WALLMASTER => status == 1,
            _ => self.spawn_state == 0,
        }
    }

    pub fn is_stunned(&self) -> bool {
        self.stun_timer > 0
    }

    pub fn link_overlap_tiles(&self) -> Vec<Tile> {
        overlap_tiles(self.position, self.dims())
    }

    pub fn self_tiles(&self) -> Vec<Tile> {
        self_tiles(self.position, self.dims())
    }
}

/// A dropped item (object type $60; `id` is its status byte), or the room treasure (index and id -1).
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub index: i8,
    pub id: i16,
    pub position: Position,
    /// Lifetime left in half-frames (the game decrements it every other frame; 255 for the treasure).
    pub timer: u8,
    pub distance: f32,
    pub vector: (f32, f32),
}

impl Item {
    pub fn dims(&self) -> (i32, i32) {
        (1, 1)
    }

    pub fn tile(&self) -> Tile {
        self.position.tile()
    }

    /// The tiles Link takes it from ([`take_tiles`], asm:Item_TryTake).
    pub fn take_tiles(&self, bounds: LinkBounds) -> Vec<Tile> {
        take_tiles(self.position, Take::Box, bounds)
    }
}

/// A monster shot (object types $53-$5C, [`ObjectClass::Shot`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Projectile {
    pub index: u8,
    pub id: u8,
    pub position: Position,
    pub direction: Direction,
    pub distance: f32,
    pub vector: (f32, f32),
}

impl Projectile {
    pub fn dims(&self) -> (i32, i32) {
        (2, 2)
    }

    pub fn tile(&self) -> Tile {
        self.position.tile()
    }

    /// Shield-blockable (rock, boomerang, arrow).
    pub fn blockable(&self) -> bool {
        use crate::enums::projectile::*;
        matches!(self.id, OCTOROK_ROCK | BOOMERANG | ARROW)
    }
}

/// An object that hurts Link but can't be fought ([`ObjectClass::Hazard`]: boulders and their generator, traps,
/// bubbles). Not an enemy: no Fight target, no kill when its slot empties.
#[derive(Clone, Debug, PartialEq)]
pub struct Hazard {
    pub index: u8,
    pub id: u8,
    pub position: Position,
    pub direction: Direction,
    pub distance: f32,
    pub vector: (f32, f32),
}

impl Hazard {
    pub fn dims(&self) -> (i32, i32) {
        (2, 2)
    }

    pub fn tile(&self) -> Tile {
        self.position.tile()
    }
}

/// A synthetic entity for an intact bombable dungeon wall (game.yaml `bomb_walls`), at the NES hotspot.
#[derive(Clone, Debug, PartialEq)]
pub struct BombWall {
    pub wall_direction: Direction,
    pub position: Position,
    pub distance: f32,
    pub vector: (f32, f32),
}

impl BombWall {
    pub fn dims(&self) -> (i32, i32) {
        (2, 2)
    }

    /// asm:Bomb_WallHotspotsX / asm:Bomb_WallHotspotsY.
    pub fn hotspot(direction: Direction) -> Position {
        match direction {
            Direction::N => Position::new(0x78, 0x5D),
            Direction::S => Position::new(0x78, 0xBD),
            Direction::W => Position::new(0x20, 0x8D),
            _ => Position::new(0xD0, 0x8D),
        }
    }
}

/// Where Link's running shove leaves him ([`GameView::link_shove_landing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShoveLanding {
    pub direction: Direction,
    /// Pixels it still carries him.
    pub travel: i32,
    /// Frames until it is over (`ObjShoveDir` cleared).
    pub frames: u32,
    /// His corner there.
    pub x: i32,
    pub y: i32,
}

/// The decoded state of one frame.
pub struct GameView {
    ram: Box<[u8; RAM_SIZE]>,
    /// Emulated frames when this state was decoded (the session's frame counter).
    pub frame: u64,
    /// Link just left a cave (he can't walk straight back in).
    pub just_exited_cave: bool,
    pub link: Link,
    /// Monsters ([`ObjectClass::Monster`]) by distance from Link (ties keep slot order).
    pub enemies: Vec<Enemy>,
    pub items: Vec<Item>,
    /// Monster shots by distance from Link.
    pub projectiles: Vec<Projectile>,
    /// Hazards by distance from Link.
    pub hazards: Vec<Hazard>,
    /// What a player watching the room remembers up to this frame ([`crate::watch`]): the session's machine's
    /// ([`GameView::watched`]); none for a view decoded from RAM alone ([`GameView::new`]: a player's first look).
    watch: Watch,
    map: Arc<GameMap>,
    room: OnceLock<Arc<Room>>,
    bomb_walls: OnceLock<Vec<BombWall>>,
    beyond_walk: OnceLock<bool>,
}

impl std::fmt::Debug for GameView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GameView")
            .field("frame", &self.frame)
            .field("location", &self.full_location())
            .field("link", &self.link)
            .field(
                "enemies",
                &self.enemies.iter().map(|e| e.id).collect::<Vec<_>>(),
            )
            .finish()
    }
}

fn table(ram: &[u8; RAM_SIZE], t: (usize, usize), index: usize) -> u8 {
    ram[t.0 + index]
}

fn read_position(ram: &[u8; RAM_SIZE], index: usize) -> Position {
    Position::new(
        table(ram, tables::OBJ_POS_X, index) as i32,
        table(ram, tables::OBJ_POS_Y, index) as i32,
    )
}

fn read_direction(ram: &[u8; RAM_SIZE], index: usize) -> Direction {
    Direction::from_ram_value(table(ram, tables::OBJ_DIRECTION, index))
}

fn by_distance<T>(v: &mut [T], key: impl Fn(&T) -> f32) {
    v.sort_by(|a, b| key(a).partial_cmp(&key(b)).unwrap());
}

const HOLE_DIRECTIONS: [Direction; 4] = [Direction::N, Direction::S, Direction::W, Direction::E];

/// All a view's room model is built from: views with equal inputs have the same one ([`GameView::following`]).
#[derive(Clone, Copy)]
struct RoomInputs<'a> {
    map: &'a Arc<GameMap>,
    location: crate::enums::MapLocation,
    tiles: &'a Tiles,
    /// Link holds the ladder: its crossings are walked.
    ladder: bool,
    /// The game's walkable limit, which a drained pond raises.
    first_unwalkable: u8,
    /// The opened bomb walls, doorways of the model ([`HOLE_DIRECTIONS`]; [`GameView::is_bomb_door_open`]).
    bomb_holes: [bool; 4],
}

impl PartialEq for RoomInputs<'_> {
    fn eq(&self, other: &Self) -> bool {
        let RoomInputs { map, location, tiles, ladder, first_unwalkable, bomb_holes } = *self;
        Arc::ptr_eq(map, other.map)
            && location == other.location
            && ladder == other.ladder
            && first_unwalkable == other.first_unwalkable
            && bomb_holes == other.bomb_holes
            && tiles == other.tiles
    }
}

impl RoomInputs<'_> {
    /// The room model, with the game.yaml W wrap exit's rows, `wrap_in` and `wrap_way` exits, raft dock, `path_costs`
    /// and band of the map's room there.
    fn build(&self) -> Room {
        let room = self.map.get(self.location);
        let wrap_exit = room
            .and_then(|r| r.exits.get(Direction::W.name()))
            .filter(|exit| exit.wrap)
            .and_then(|exit| exit.span);
        let side = |rows: fn(&crate::game_map::RoomExit) -> Option<(i32, i32)>| {
            room.and_then(|r| r.exits.values().find_map(|e| Some((Direction::from_exit(&e.direction)?, rows(e)?))))
        };
        let holes: Vec<Direction> =
            HOLE_DIRECTIONS.into_iter().zip(self.bomb_holes).filter_map(|(d, open)| open.then_some(d)).collect();
        Room::new(self.location, self.tiles, self.ladder)
            .with_first_unwalkable(self.first_unwalkable)
            .with_open_doorways(&holes)
            .with_wrap_exit(wrap_exit)
            .with_wrap_in(side(|e| e.wrap_in))
            .with_wrap_way(side(|e| e.wrap_way))
            .with_dock(room.and_then(|r| r.exits.values().find_map(|e| e.dock)))
            .with_path_costs(room.map_or(&[], |r| r.path_costs.as_slice()))
            .with_hud(room.is_some_and(|r| r.hud))
    }
}

impl GameView {
    /// Decodes the RAM image (CPU RAM followed by PRG-RAM), unwatched: no frame before this one was seen
    /// ([`GameView::watched`] for a session's view).
    pub fn new(
        ram: &[u8; RAM_SIZE],
        frame: u64,
        just_exited_cave: bool,
        map: Arc<GameMap>,
    ) -> GameView {
        GameView::watched(ram, frame, just_exited_cave, map, Watch::default())
    }

    /// Decodes the RAM image with `watch`, what a player watching the frames up to this one remembers.
    pub fn watched(
        ram: &[u8; RAM_SIZE],
        frame: u64,
        just_exited_cave: bool,
        map: Arc<GameMap>,
        watch: Watch,
    ) -> GameView {
        let ram = Box::new(*ram);
        let link = Link {
            position: read_position(&ram, 0),
            direction: read_direction(&ram, 0),
            status: table(&ram, tables::OBJ_STATUS, 0),
        };
        let (mut enemies, mut items, mut projectiles, mut hazards) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for index in 1..0xC {
            let id = table(&ram, tables::OBJ_ID, index);
            let position = read_position(&ram, index);
            let (distance, vector) = distance_and_vector(position, link.position);
            // Gleeok's neck base (slot 1) hurts and can't be killed: a hazard; his heads are added below.
            let class = match ObjectClass::of(id) {
                ObjectClass::Monster if index == 1 && (enemy::GLEEOK..=enemy::GLEEOK4).contains(&id) => {
                    ObjectClass::Hazard
                }
                class => class,
            };
            match class {
                ObjectClass::Item => items.push(Item {
                    index: index as i8,
                    id: table(&ram, tables::OBJ_STATUS, index) as i16,
                    position,
                    timer: table(&ram, tables::ITEM_TIMER, index),
                    distance,
                    vector,
                }),
                ObjectClass::Monster => enemies.push(Enemy {
                    index: index as u8,
                    id,
                    position,
                    direction: read_direction(&ram, index),
                    health: (table(&ram, tables::OBJ_HEALTH, index) >> 4) as i32,
                    stun_timer: table(&ram, tables::OBJ_STUN_TIMER, index) as i32,
                    spawn_state: table(&ram, tables::OBJ_SPAWN_STATE, index),
                    status: table(&ram, tables::OBJ_STATUS, index),
                    distance,
                    vector,
                }),
                ObjectClass::Shot => projectiles.push(Projectile {
                    index: index as u8,
                    id,
                    position,
                    direction: read_direction(&ram, index),
                    distance,
                    vector,
                }),
                ObjectClass::Hazard => hazards.push(Hazard {
                    index: index as u8,
                    id,
                    position,
                    direction: read_direction(&ram, index),
                    distance,
                    vector,
                }),
                _ => {}
            }
        }
        // Gleeok's attached heads aren't objects (slots 2-6 are type 0): one enemy per living neck, in slot 2 + neck,
        // all sharing slot 5's HP.
        let head_health = (table(&ram, tables::OBJ_HEALTH, GLEEOK_HEAD_SLOT) >> 4) as i32;
        for (neck, position) in gleeok_heads(&ram[..]) {
            let (distance, vector) = distance_and_vector(position, link.position);
            enemies.push(Enemy {
                index: 2 + neck as u8,
                id: enemy::GLEEOK_NECK_HEAD,
                position,
                direction: Direction::None,
                health: head_health,
                stun_timer: 0,
                spawn_state: 0,
                status: 0,
                distance,
                vector,
            });
        }
        by_distance(&mut enemies, |e| e.distance);
        by_distance(&mut items, |e| e.distance);
        by_distance(&mut projectiles, |e| e.distance);
        by_distance(&mut hazards, |e| e.distance);
        GameView {
            ram,
            frame,
            just_exited_cave,
            link,
            enemies,
            items,
            projectiles,
            hazards,
            watch,
            map,
            room: OnceLock::new(),
            bomb_walls: OnceLock::new(),
            beyond_walk: OnceLock::new(),
        }
    }

    /// This view with the room model of `before`, a view of the same run, where both would build the same one: its
    /// skips and last path searches stay worked out ([`GameView::room`]).
    pub fn following(self, before: &GameView) -> GameView {
        if let Some(room) = before.room.get().filter(|_| self.room_inputs() == before.room_inputs()) {
            debug_assert!(room.is_model_of(&self.room_inputs().build()), "not {:?}'s room model", self.full_location());
            let _ = self.room.set(room.clone());
        }
        self
    }

    /// The RAM image (index `A` for CPU RAM, `A - 0x5800` for PRG-RAM).
    pub fn ram(&self) -> &[u8; RAM_SIZE] {
        &self.ram
    }

    /// What a player watching the frames up to this one remembers ([`crate::watch`]).
    pub fn watch(&self) -> &Watch {
        &self.watch
    }

    /// A byte by CPU address ($0000-$07FF, $6000-$7FFF).
    pub fn peek(&self, addr: u16) -> u8 {
        match addr {
            0x0000..0x0800 => self.ram[addr as usize],
            0x6000..0x8000 => self.ram[addr as usize - SRAM_OFFSET],
            _ => panic!("address ${addr:04X} is outside RAM/PRG-RAM"),
        }
    }

    /// A data.json variable.
    pub fn var(&self, var: Var) -> i32 {
        var.decode(self.ram[var.addr() as usize])
    }

    fn byte(&self, var: Var) -> u8 {
        self.ram[var.addr() as usize]
    }

    pub fn game_map(&self) -> &Arc<GameMap> {
        &self.map
    }

    // --- location ---
    pub fn level(&self) -> u8 {
        self.byte(Var::Level)
    }

    pub fn location(&self) -> u8 {
        self.byte(Var::Location)
    }

    pub fn mode(&self) -> u8 {
        self.byte(Var::Mode)
    }

    /// In an overworld cave: a person's, a shop's or, under the bracelet's rocks, the shortcut cave (mode `$C`).
    pub fn in_cave(&self) -> bool {
        matches!(self.mode(), MODE_CAVE | crate::rocks::MODE_SHORTCUT)
    }

    /// In an underworld item cellar (mode 9, side view: walkways and ladders; up the left ladder leads out).
    pub fn in_cellar(&self) -> bool {
        self.mode() == MODE_CELLAR
    }

    /// The room; `in_cave` marks a sub-room, an overworld cave or an underworld cellar.
    pub fn full_location(&self) -> MapLocation {
        MapLocation::new(
            self.level(),
            self.location(),
            self.in_cave() || self.in_cellar(),
        )
    }

    pub fn game_over(&self) -> bool {
        matches!(self.mode(), MODE_DYING | MODE_GAME_OVER)
    }

    /// The room tiles (column-major `[32][22]`).
    pub fn current_tiles(&self) -> &Tiles {
        let (offset, len) = tables::TILE_LAYOUT;
        (&self.ram[offset..offset + len]).try_into().unwrap()
    }

    /// The room model built from the current tiles ([`RoomInputs`]), or the one kept from the view before
    /// ([`GameView::following`]).
    pub fn room(&self) -> &Room {
        self.room.get_or_init(|| Arc::new(self.room_inputs().build()))
    }

    fn room_inputs(&self) -> RoomInputs<'_> {
        let mut bomb_holes = [false; 4];
        if self.level() != 0 {
            let rs = crate::room_state::decode_room_state(&self.ram);
            bomb_holes = HOLE_DIRECTIONS.map(|d| {
                rs.door(d).is_some_and(|door| door.door_type == crate::room_state::DoorType::Bomb && door.is_open)
            });
        }
        RoomInputs {
            map: &self.map,
            location: self.full_location(),
            tiles: self.current_tiles(),
            ladder: self.ladder(),
            first_unwalkable: self.peek(ADDR_FIRST_UNWALKABLE),
            bomb_holes,
        }
    }

    // --- objects ---
    pub fn enemy_by_index(&self, index: u8) -> Option<&Enemy> {
        self.enemies.iter().find(|e| e.index == index)
    }

    pub fn item_by_index(&self, index: i8) -> Option<&Item> {
        self.items.iter().find(|e| e.index == index)
    }

    /// Enemies alive and active.
    pub fn active_enemies(&self) -> impl Iterator<Item = &Enemy> {
        self.enemies
            .iter()
            .filter(|e| e.is_active() && !e.is_dying())
    }

    pub fn has_active_enemies(&self) -> bool {
        self.active_enemies().next().is_some()
    }

    /// A live monster is a long walk from Link (2.0.4.0's clock rule, 4:0x31): his shortest walk over the room's floor
    /// to a tile he touches it from ([`Enemy::link_overlap_tiles`]: a 3x3 block round its tile) is at least
    /// [`LONG_WALK`] steps more than the tiles between his tile and the monster's, or there is none (a Keese over the
    /// water). The walk is plain steps ([`Room::step_wavefront`]: no skips, no locked door opened, no game.yaml
    /// `path_costs`, which would double a costed room's every walk). One search from Link serves every monster, once
    /// a view. With the clock taken such a monster never comes to him; it waits frozen until he walks round. (A touch
    /// tile with his feet over the water still reads as walked to when a step off it reaches the floor, so a flier at
    /// the water's edge reads near; [`GameView::clock_would_strand`] covers Keese in a room with water anyway.)
    pub fn monster_beyond_walk(&self) -> bool {
        *self.beyond_walk.get_or_init(|| {
            let own = self.link.tile();
            let mut monsters = self.active_enemies().peekable();
            if monsters.peek().is_none() {
                return false;
            }
            let from_link = self.room().step_wavefront(&[crate::room::Target::Tile(own)]);
            // Link's own tile cut off from the floor's walk (on a ladder over the water, in a doorway's corner): no
            // measure from here, so no monster is called far.
            let cut_off = [(0, 1), (0, -1), (1, 0), (-1, 0)]
                .iter()
                .all(|(dx, dy)| from_link.get((own.0 + dx, own.1 + dy)).is_none());
            if cut_off {
                return false;
            }
            monsters.any(|e| {
                let there = e.tile();
                let line = (there.0 - own.0).abs() + (there.1 - own.1).abs();
                let walk = e.link_overlap_tiles().into_iter().filter_map(|t| from_link.get(t)).min();
                walk.is_none_or(|walk| walk >= line + LONG_WALK)
            })
        })
    }

    /// A clock taken now could strand the fight (2.0.4.0's clock rule): a live monster is a long walk from Link
    /// already ([`GameView::monster_beyond_walk`]), or a Keese lives in a room with water, where wherever it is when
    /// the clock freezes it may be over the water or beyond it. The 2.0.3.0 review's 4:0x31: at the clock's drop every
    /// monster was on Link's side, and the last Red Keese flew over the water before he took it; from that moment, 30
    /// tries of 30 took the clock under the long-walk test alone.
    pub fn clock_would_strand(&self) -> bool {
        use crate::enums::enemy::{BLACK_KEESE, BLUE_KEESE, RED_KEESE};
        let keese = self.active_enemies().any(|e| matches!(e.id, BLUE_KEESE | RED_KEESE | BLACK_KEESE));
        (keese && self.room().has_water()) || self.monster_beyond_walk()
    }

    /// Link holds the clock (asm:InvClock), until he leaves the room.
    pub fn holds_clock(&self) -> bool {
        self.byte(Var::Clock) != 0
    }

    /// The clock Link holds has stranded the fight: a monster it froze stands out of his sword's reach. A bomb or his
    /// candle's fire may still reach a hand in the wall (0 pixels in: walked), but bombs are few, his own fire hurts
    /// him (two of 2.0.3.0's games died of it) and the mask goes on offering both: a room cleared so ends the
    /// retreat. A Wallmaster waiting in the wall: it comes out under the clock too, and stops at its first step
    /// inside the wall (asm:Wallmaster_Update@CheckLinkAtWall, asm:Wallmaster_State1Trip@CheckStunned). Any other
    /// monster (a hand out of the wall, a Keese over the water) when no swing hits it from any place he can walk to
    /// ([`swing_hits`]); not judged while his own tile is cut off from the floor (a doorway's corner).
    pub fn clock_strands(&self) -> bool {
        if !self.holds_clock() {
            return false;
        }
        let ram = self.ram();
        let mut frozen = self
            .enemies
            .iter()
            .filter(|e| !e.is_dying() && usize::try_from(e.index).is_ok_and(|slot| crate::contact::frozen(ram, slot)))
            .peekable();
        if frozen.peek().is_none() {
            return false;
        }
        let walked = self.room().walked_from(self.link.tile());
        frozen.any(|e| {
            if e.id == crate::enums::enemy::WALLMASTER && ram[0xAC + e.index as usize] == 0 {
                return true;
            }
            // Link's places are the grid's: X a multiple of 8, Y `$3D` and a multiple of 8.
            let (column, row) = e.tile();
            let mut near = (row - 4..=row + 4).flat_map(|r| (column - 4..=column + 4).map(move |c| (c, r)));
            let hit = |(c, r)| {
                let hits = |d| swing_hits((c * 8, 0x3D + r * 8), (e.position.x, e.position.y), d);
                walked.contains(&(c, r)) && SWORD_REACH.iter().any(|&(d, _)| hits(d))
            };
            walked.len() > 1 && !near.any(hit)
        })
    }

    /// The X and Y ranges Link keeps to here ([`LinkBounds`]): the overworld's screen or a room's walls.
    pub fn link_bounds(&self) -> LinkBounds {
        if self.level() == 0 && !self.in_cave() { OW_LINK_BOUNDS } else { UW_LINK_BOUNDS }
    }

    /// The room treasure position while it is on screen (treasure_flag == 0).
    pub fn treasure_location(&self) -> Option<Position> {
        (self.byte(Var::TreasureFlag) == 0)
            .then(|| Position::new(self.var(Var::TreasureX), self.var(Var::TreasureY)))
    }

    /// The room treasure as an item (index and id -1, timer 255).
    pub fn treasure(&self) -> Option<Item> {
        self.treasure_location().map(|position| {
            let (distance, vector) = distance_and_vector(position, self.link.position);
            Item {
                index: -1,
                id: -1,
                position,
                timer: 255,
                distance,
                vector,
            }
        })
    }

    /// An overworld room's game.yaml `bomb_secret` rock wall is still closed: a bomb target, as an intact dungeon bomb
    /// wall is.  The room's flag $80 (secret found, set by asm:Secret_RevealAndFlagTileObj on the blast) is clear and
    /// its tiles show no cave mouth (a bombed wall leaves black tiles $24, not the mouth tile).
    pub fn ow_bomb_secret_closed(&self) -> bool {
        self.level() == 0
            && !self.in_cave()
            && self.ram[crate::room_entry::ROOM_FLAGS_OW as usize + usize::from(self.location() & 0x7F)] & 0x80 == 0
            && self.room().cave_tile.is_none()
            && self.map.get(self.full_location()).is_some_and(|r| r.bomb_secret.is_some())
    }

    /// A bomb-wall door ($4) the game has opened (room flag or CurOpenedDoors bit): its hole is passable whatever
    /// tile sits at the door position (the N and W holes' rims are unwalkable tiles; asm:Doorway_CheckLink goes by
    /// type).
    pub fn is_bomb_door_open(&self, direction: Direction) -> bool {
        self.level() != 0
            && crate::room_state::decode_room_state(&self.ram)
                .door(direction)
                .is_some_and(|d| d.door_type == crate::room_state::DoorType::Bomb && d.is_open)
    }

    /// Intact bombable walls of the current dungeon room (game.yaml `bomb_walls`).
    pub fn bomb_walls(&self) -> &[BombWall] {
        self.bomb_walls.get_or_init(|| {
            if self.level() == 0 {
                return Vec::new();
            }
            let Some(room) = self.map.get(self.full_location()) else {
                return Vec::new();
            };
            let tiles = self.current_tiles();
            room.bomb_walls
                .iter()
                .filter_map(|s| Direction::from_exit(s))
                .filter(|&d| self.room().is_wall_intact(d, tiles) && !self.is_bomb_door_open(d))
                .map(|d| {
                    let position = BombWall::hotspot(d);
                    let (distance, vector) = distance_and_vector(position, self.link.position);
                    BombWall {
                        wall_direction: d,
                        position,
                        distance,
                        vector,
                    }
                })
                .collect()
        })
    }

    /// A push block that hasn't been pushed yet (block object state 0, asm:PushBlock_Update_JumpTable).
    pub fn push_block_pending(&self) -> bool {
        table(&self.ram, tables::OBJ_ID, PUSH_BLOCK_SLOT) == OBJ_BLOCK_ID
            && table(&self.ram, tables::OBJ_STATUS, PUSH_BLOCK_SLOT) & 0x03 == 0
    }

    /// The 2x2 tiles of the pending push block (object Y is grid aligned: row = (y - $40) / 8).
    pub fn push_block_tiles(&self) -> Vec<Tile> {
        if !self.push_block_pending() {
            return Vec::new();
        }
        let col = table(&self.ram, tables::OBJ_POS_X, PUSH_BLOCK_SLOT) as i32 / 8;
        let row =
            (table(&self.ram, tables::OBJ_POS_Y, PUSH_BLOCK_SLOT) as i32 - 0x40).div_euclid(8);
        vec![
            (col, row),
            (col, row + 1),
            (col + 1, row),
            (col + 1, row + 1),
        ]
    }

    /// The room once the pending push block has been pushed `direction`: its square is floor and it stands a square
    /// on, whatever was there (asm:PushBlock_State0Idle writes the floor tiles, asm:PushBlock_State1Moving the block's
    /// where it arrives, untested). None without a pending block.
    pub fn room_after_push(&self, direction: Direction) -> Option<Room> {
        let block = self.push_block_tiles();
        if block.is_empty() {
            return None;
        }
        let (dx, dy) = match direction {
            Direction::N => (0, -2),
            Direction::S => (0, 2),
            Direction::W => (-2, 0),
            _ => (2, 0),
        };
        let index = |(c, r): Tile| (c * ROWS + r) as usize;
        let mut tiles = *self.current_tiles();
        for &tile in &block {
            tiles[index(tile)] = PUSHED_FROM_TILE;
        }
        for &(c, r) in &block {
            if (0..COLS).contains(&(c + dx)) && (0..ROWS).contains(&(r + dy)) {
                tiles[index((c + dx, r + dy))] = self.current_tiles()[index((c, r))];
            }
        }
        Some(RoomInputs { tiles: &tiles, ..self.room_inputs() }.build())
    }

    /// Whether a MOVE in `direction` pushes the pending push block: Link touches it, the room is clear
    /// (asm:IsRoomAllDead $34D) and he is aligned the way asm:PushBlock_State0Idle counts a push (same X for N/S,
    /// Y + 3 == block Y for E/W).
    pub fn is_push_block_direction(&self, direction: Direction) -> bool {
        let block = self.push_block_tiles();
        if block.is_empty() || self.peek(0x34D) == 0 {
            return false;
        }
        let (bx, by) = (
            table(&self.ram, tables::OBJ_POS_X, PUSH_BLOCK_SLOT) as i32,
            table(&self.ram, tables::OBJ_POS_Y, PUSH_BLOCK_SLOT) as i32,
        );
        let (x, y, _) = self.press_spot(direction);
        let aligned = match direction {
            Direction::N | Direction::S => x == bx,
            _ => y + 3 == by,
        };
        aligned
            && Room::hotspot_tiles(x, y, direction)
                .iter()
                .any(|t| block.contains(t))
    }

    /// Whether a MOVE in `direction` presses into the room's secret Armos statue from a side (round 26; game.yaml
    /// `entrance: {how: armos}` in a room whose `cave` exit a route can take, 0x34, or whose treasure lies under it,
    /// the 100% route's 0x24): the statue still stands (tiles
    /// `$C0`-`$C3`; asm:Spawn_CheckTouchedArmosOrGravestone wakes it when Link, blocked by it on a grid point, holds a
    /// direction) and Link presses E or W into it (from below the Armos touches him as it wakes: a heart; Walks26:
    /// from (`$30`, `$7D`) Right and (`$50`, `$7D`) Left). The statue is a wall to [`GameView::can_link_move`], so the
    /// mask offers this MOVE only through here; the secrets of rooms with neither (0x1c's hint, a d2first room) stay
    /// walls.
    pub fn is_secret_armos_direction(&self, direction: Direction) -> bool {
        if !matches!(direction, Direction::E | Direction::W) || self.level() != 0 || self.in_cave() {
            return false;
        }
        let room = self.map.get(self.full_location());
        let secret = room.filter(|r| r.exits.contains_key("cave") || r.treasure.is_some()).and_then(|r| r.secret);
        let Some(crate::game_map::Secret::Armos((c, r))) = secret else {
            return false;
        };
        let statue = [(c, r), (c + 1, r), (c, r + 1), (c + 1, r + 1)];
        let tiles = self.current_tiles();
        let armos = |&(x, y): &Tile| (0xC0..=0xC3).contains(&tiles[(x * crate::room::ROWS + y) as usize]);
        let (x, y, on_grid) = self.press_spot(direction);
        // The game makes the Armos in the highest free slot ($0B down to $01, asm:Obj_FindEmptyMonsterSlot), and only
        // when there is one and its `ObjUninitialized` ($492) is nonzero (a slot freed by zeroing only its type stays
        // initialized). It then looks from $0B down, the free slot skipped, for a slot at the square's X and Y: an
        // object there (once made, the Armos fades in on the square for `$3F` frames) or an empty initialized slot
        // makes nothing; an empty uninitialized one ends the search (asm:Spawn_CheckTouchedArmosOrGravestone; Noops52,
        // Nov 27: in 0:0x34 the push was offered again about ten times a run at four frames each; FableNoops, Nov 28:
        // the slot rules).
        let id = |slot: usize| table(&self.ram, tables::OBJ_ID, slot);
        let uninitialized = |slot: usize| self.peek(0x492 + slot as u16) != 0;
        let (sx, sy) = (c * 8, r * 8 + 0x40);
        let on_square = |slot: &usize| {
            i32::from(table(&self.ram, tables::OBJ_POS_X, *slot)) == sx
                && i32::from(table(&self.ram, tables::OBJ_POS_Y, *slot)) == sy
        };
        let spawns = (1..=0x0Busize).rev().find(|&slot| id(slot) == 0).is_some_and(|free| {
            uninitialized(free)
                && (1..=0x0Busize)
                    .rev()
                    .filter(|&slot| slot != free)
                    .find(on_square)
                    .is_none_or(|slot| id(slot) == 0 && uninitialized(slot))
        });
        statue.iter().all(armos)
            && spawns
            && on_grid
            && Room::hotspot_tiles(x, y, direction).iter().any(|t| statue.contains(t))
    }

    /// The room's pushed-gravestone secret (round 27; game.yaml `entrance: {how: push}` in a room whose `cave` exit a
    /// route can take: 0x21): its top-left tile.
    pub fn secret_push(&self) -> Option<Tile> {
        if self.level() != 0 || self.in_cave() {
            return None;
        }
        let room = self.map.get(self.full_location())?;
        match room.secret.filter(|_| room.exits.contains_key("cave"))? {
            crate::game_map::Secret::Push(tile) => Some(tile),
            _ => None,
        }
    }

    /// Whether a MOVE in `direction` pushes the room's secret gravestone ([`GameView::secret_push`]) the way the route
    /// does, from below: the stone still stands on its square (tiles `$BC`-`$BF`), Link is on the grid point under
    /// it on its column and presses N (walked, d6-walks.md §2.1: the slide starts on the first frame and the stairs
    /// show where the stone stood). The stone is a wall to [`GameView::can_link_move`], so the mask offers this MOVE
    /// only through here; from above it moves too, but the way there passes under the room's Ghini (round 27's
    /// decision: from below), and every other gravestone square releases a flying Ghini when pressed
    /// (asm:Spawn_CheckTouchedArmosOrGravestone).
    pub fn is_secret_push_direction(&self, direction: Direction) -> bool {
        let Some((c, r)) = self.secret_push().filter(|_| direction == Direction::N) else {
            return false;
        };
        let tiles = self.current_tiles();
        let stone = [(c, r), (c + 1, r), (c, r + 1), (c + 1, r + 1)];
        let (x, y, on_grid) = self.press_spot(direction);
        stone.iter().all(|&(x, y)| is_gravestone_tile(tiles[(x * crate::room::ROWS + y) as usize]))
            && on_grid
            && Position::new(x, y).tile() == (c, r + 2)
            && x == c * 8
    }

    /// Where a press in `direction` is judged: the grid point it carries Link to off the grid
    /// ([`GameView::press_point`]), else where he stands; and whether that is a grid point.
    fn press_spot(&self, direction: Direction) -> (i32, i32, bool) {
        match self.press_point(direction) {
            Some((x, y)) => (x, y, true),
            None => (self.link.position.x, self.link.position.y, self.var(Var::LinkGridOffset) == 0),
        }
    }

    /// On the overworld on a grid point, a press in `direction` touches an Armos (`$C0`-`$C3`) or gravestone
    /// (`$BC`-`$BF`) square: one frame of it wakes the Armos or releases a flying Ghini
    /// (asm:Spawn_CheckTouchedArmosOrGravestone).
    pub fn presses_statue(&self, direction: Direction) -> bool {
        if self.level() != 0 || self.var(Var::LinkGridOffset) != 0 {
            return false;
        }
        let tiles = self.current_tiles();
        let (px, py) = (self.link.position.x, self.link.position.y);
        Room::hotspot_tiles(px, py, direction).into_iter().any(|(c, r)| {
            (0..crate::room::COLS).contains(&c)
                && (0..crate::room::ROWS).contains(&r)
                && (0xBC..=0xC3).contains(&tiles[(c * crate::room::ROWS + r) as usize])
        })
    }

    /// The room's secret gravestone is sliding (its tile object `$65` in slot `$0B` has left its square) and Link is
    /// on its column: a MOVE N goes on behind it.
    pub fn secret_push_sliding(&self) -> bool {
        let Some((c, r)) = self.secret_push() else {
            return false;
        };
        table(&self.ram, tables::OBJ_ID, PUSH_BLOCK_SLOT) == OBJ_GRAVESTONE_ID
            && i32::from(table(&self.ram, tables::OBJ_POS_Y, PUSH_BLOCK_SLOT)) < r * 8 + 0x40
            && self.link.position.x == c * 8
    }

    /// The room's burnable-tree secret (round 28; game.yaml `entrance: {how: burn}` in a room whose `cave` exit a
    /// route can take: 0x6d, Dungeon 8's stairs) while the tree still stands (no stairs tile in the room yet): its
    /// top-left tile.
    pub fn secret_burn(&self) -> Option<Tile> {
        if self.level() != 0 || self.in_cave() {
            return None;
        }
        let room = self.map.get(self.full_location())?;
        match room.secret.filter(|_| room.exits.contains_key("cave"))? {
            crate::game_map::Secret::Burn(tile) if self.room().stairs_tiles().is_empty() => Some(tile),
            _ => None,
        }
    }

    /// The facings ([`Direction::value`] bits) from which a candle fire made where Link stands burns the room's
    /// secret tree ([`GameView::secret_burn`]; 0: none, or no tree left). The fire is made `$10` pixels ahead of Link
    /// and comes to rest `$20` ahead (asm:Candle_Wield, asm:Link_PlaceWeaponAhead); the tree burns when it rests
    /// within `$10` pixels of the tree. Walked (docs/routes/d8-walks.md §1.3; every X tried, 24 of 24 each): W from
    /// the tree's X + `$18` to + `$2F`, E from its X − `$28` to − `$11`, on its row (Link's Y within 8 pixels of
    /// the row's; the walk burned it from 13 above to 18 below). From above (round 29, 0x47's tree; walked,
    /// docs/routes/d9-walks.md §1.3: X `$A8`, `$B0`, `$B8` on Y `$8D` and `$9D` under a tree at X `$B0`, none from
    /// `$A0` or `$C0`): S from within 8 pixels of the tree's X, one to two squares above its row. From below is not
    /// walked and not offered.
    pub fn burn_facings(&self) -> u8 {
        let Some((c, r)) = self.secret_burn() else {
            return 0;
        };
        let (dx, dy) = (self.link.position.x - c * 8, self.link.position.y - (r * 8 + 0x3D));
        if dx.abs() <= 8 && (-0x20..=-0x10).contains(&dy) {
            return Direction::S.value();
        }
        if dy.abs() > 8 {
            return 0;
        }
        match dx {
            0x18..=0x2F => Direction::W.value(),
            -0x28..=-0x11 => Direction::E.value(),
            _ => 0,
        }
    }

    /// One of Link's candle fires burns (object slots `$10`/`$11` in a fire state, `$21` moving or `$22` standing;
    /// asm:Candle_Wield).
    pub fn link_fire_burning(&self) -> bool {
        [0xBC, 0xBD].into_iter().any(|slot| self.peek(slot) & 0xF0 == 0x20)
    }

    /// Link holds the blue candle (`InvCandle` 1) and its one fire of this room visit is made (`HasUsedCandle` $513,
    /// set by every candle fire and zeroed on every room entry: asm:Candle_Wield, asm:Room_EnterCommon): the game
    /// refuses the candle until the next room entry. Never with the red candle, which the flag does not limit.
    pub fn blue_flame_used(&self) -> bool {
        self.byte(Var::Candle) == 1 && self.byte(Var::CandleUsed) != 0
    }

    /// Link stands at the mouth of his dungeon room's doorway in `direction`, on the grid point from which one more
    /// frame of that direction walks him into it ([`at_doorway_mouth`]).
    pub fn at_doorway_mouth(&self, direction: Direction) -> bool {
        at_doorway_mouth(&self.ram[..0x800], direction)
    }

    pub fn is_door_locked(&self, direction: Direction) -> bool {
        self.level() != 0 && Room::is_door_locked(direction, self.current_tiles())
    }

    pub fn is_door_barred(&self, direction: Direction) -> bool {
        self.level() != 0 && Room::is_door_barred(direction, self.current_tiles())
    }

    pub fn is_door_open(&self, direction: Direction) -> bool {
        !self.is_door_locked(direction) && !self.is_door_barred(direction)
    }

    /// The lying clocks Link is fenced from here ([`fenced_clocks`], 2.0.3.0: while a Wallmaster is still to come).
    pub fn fenced_clocks(&self) -> Vec<(i32, i32)> {
        fenced_clocks(&self.ram[..0x800])
    }

    /// The tiles of Link's positions inside a fence here ([`clock_fence_tiles`]): none without a fenced clock.
    pub fn clock_fence_tiles(&self) -> Vec<Tile> {
        self.fenced_clocks().into_iter().flat_map(|c| clock_fence_tiles(c, self.link_bounds())).collect()
    }

    /// Whether Link can move in `direction` (the NES flow of asm:Walker_Move).
    pub fn can_link_move(&self, direction: Direction) -> bool {
        let (px, py) = (self.link.position.x, self.link.position.y);
        let off_grid = self.var(Var::LinkGridOffset) != 0;
        self.can_link_move_at(px, py, self.byte(Var::LinkDirection), off_grid, direction)
    }

    /// Off the grid, outside a doorway, with no ladder out and not just out of a cave, the grid point a press in
    /// `direction` across Link's line carries him to before the game takes it there as a press on the grid
    /// (asm:Link_ModifyDirOnGridLine, [`GameView::can_link_move`]); None for any other press (on the grid, along his
    /// line). Where a MOVE's special pushes (a push block, the secret Armos and gravestone) are judged from.
    pub fn press_point(&self, direction: Direction) -> Option<(i32, i32)> {
        if self.var(Var::LinkGridOffset) == 0
            || self.just_exited_cave
            || self.byte(Var::DoorwayDir) != 0
            || self.byte(Var::LadderSlot) != 0
        {
            return None;
        }
        let f = Direction::from_value(self.byte(Var::LinkDirection))?;
        if direction == f || direction == f.opposite() {
            return None;
        }
        Some(grid_point_toward(self.link.position.x, self.link.position.y, self.carried_way(f)))
    }

    /// The tile a walk toward a target plans from: off the grid, the tile of the grid point a press across Link's line
    /// takes him to first ([`GameView::press_point`]; both ways across carry him to the same point), else his own
    /// ([`GameView::path_tile`]). The observation's target and the scripted walkers plan from it: from Link's own
    /// tile, the lowest step is often the press across that the mask refuses there (2.0.2.0).
    pub fn press_tile(&self) -> Tile {
        let across = match Direction::from_value(self.byte(Var::LinkDirection)) {
            Some(Direction::W | Direction::E) => Direction::N,
            _ => Direction::E,
        };
        self.press_point(across).map_or(self.path_tile(), |(x, y)| self.room().link_tile(x, y))
    }

    /// Link's tile on the room's wavefronts: his own tile, but in the out-of-bounds band of a room the route plays it
    /// in, its band tile (`crate::room::Room::link_tile`, game.yaml `hud`).
    pub fn path_tile(&self) -> Tile {
        self.room().link_tile(self.link.position.x, self.link.position.y)
    }

    /// The way a press across his line moves Link off the grid, facing `f` (asm:Link_ModifyDirOnGridLine cases 4-6):
    /// back while the offset is under 4 and he is still walking away from the grid point he left, else on.
    fn carried_way(&self, f: Direction) -> Direction {
        carried_way(&self.ram[..0x800], f)
    }

    /// [`GameView::can_link_move`] for Link at (`px`, `py`) facing `facing` (game direction bits), off the grid or
    /// on a grid point; everything else (the room, the doorway, the ladder) as the RAM holds it.
    fn can_link_move_at(&self, px: i32, py: i32, facing: u8, off_grid: bool, direction: Direction) -> bool {
        if direction == Direction::N
            && py < CAVE_PERSON_LINE_Y
            && (self.in_cave() || (self.person_line() && !self.doorway_passes_north(px, py)))
        {
            return false;
        }
        // asm:Link_FilterInput: in a dungeon's outer border band a press across Link's facing is dropped, off the grid
        // too (Rooms49, Nov 26: one step into 1:0x22's E doorway, facing W off the grid, MOVE S was offered, moved
        // nothing and was pressed until the chain's 2000 steps ran out).
        if crate::attack::direction_dropped(self.level(), facing, px as u8, py as u8, direction) {
            return false;
        }
        let doorway_dir = self.byte(Var::DoorwayDir);
        // A cellar has no doorways or room bounds (asm:Walker_Move skips both in mode 9): only its tiles block.
        let underworld_room = self.level() > 0 && !self.in_cellar();
        if off_grid {
            // Just out of a cave, a step short of the grid below the mouth, any move but S walks Link back in
            // (the game finishes the step along ObjDir first).
            if self.just_exited_cave {
                return direction == Direction::S;
            }
            // Off the grid no tile is tested, but in a dungeon room outside a doorway the room bounds are, at any
            // offset (asm:Walker_Move@CheckBoundary, then asm:Doorway_CheckLink): a press past a bound moves him only
            // through a doorway that lets him (a press along his line: the door is touched only by the input's own
            // direction), or with the ladder out (asm:Ladder_CheckAndDraw sets his move again: 4:0x21's ladder clip
            // N; Noops52, Nov 27: in 8:0x6e, a pixel past the N bound below the bombable wall, MOVE N was offered and
            // moved nothing). A press across his line moves him along it (asm:Link_ModifyDirOnGridLine cases 4-6):
            // back the way he came while the offset is under 4 and he is still walking away from the grid point he
            // left, else on in his facing (FableNoops, Nov 28: there MOVE E and W were the same no-op). Held on, it
            // turns him on that grid point and is tested there as any press on the grid
            // (asm:Walker_CheckTileCollision): so it is a move only where its direction is open from the grid point
            // he is carried to (2.0.2.0; Inspect817, Nov 28: MOVE W offered 3 pixels off the grid where the game
            // walks Link back N to a grid point W of which is a wall).
            let Some(f) = Direction::from_value(facing) else { return true };
            let along = direction == f || direction == f.opposite();
            let moving = if along { direction } else { self.carried_way(f) };
            let ladder_out = self.byte(Var::LadderSlot) != 0;
            if underworld_room && doorway_dir == 0 && !ladder_out && at_dungeon_bound(px, py, moving) {
                return along && self.can_pass_doorway(px, py, direction);
            }
            // In a doorway the game forces the press onto his axis (asm:Link_ModifyDirInDoorway); on the ladder its
            // own rules hold: there the press is a move as before.
            if along || doorway_dir != 0 || ladder_out {
                return true;
            }
            let (gx, gy) = grid_point_toward(px, py, moving);
            return self.can_link_move_at(gx, gy, moving.value(), false, direction);
        }
        if doorway_dir != 0
            && let Some(dw) = Direction::from_value(doorway_dir)
            && direction != dw
            && direction != dw.opposite()
        {
            return false;
        }
        // Past the top or bottom screen bound (the out-of-bounds band, `crate::room::BAND_ROW`) the game's own lookup
        // decides (`crate::room::Room::game_walkable`): no N or S edge test matches there, and on the W and E bounds the
        // edge test changes the room whatever the tile (asm:Link_CheckScreenEdge). Only on a route that plays a band
        // (`GameMap::plays_band`: a `hud` room in the route's own map), and there in every overworld room, not only
        // the `hud` ones: from such a room's band Link walks on into its neighbours' (0x6b's W edge into 0x6a), where
        // the mask must still be the game's. On every other route (`d3first`) MOVE's rule is what it was.
        if self.level() == 0 && self.game_map().plays_band && crate::room::in_band(py) {
            return match direction {
                Direction::E if px == OW_EDGE_E => true,
                Direction::W if px == OW_EDGE_W => true,
                _ => self.room().game_walkable(px, py, direction),
            };
        }
        // Overworld: on or one step before the N/W screen edge a move scrolls to the next room
        // (asm:Link_CheckScreenEdge).
        if self.level() == 0 && leaves_ow_screen(px, py, direction) {
            return true;
        }
        if let Some(on) = self.ladder_move(direction) {
            return on;
        }
        if underworld_room && direction == Direction::N && py <= OW_EDGE_N {
            return px == DOORWAY_REQUIRED_X && self.is_door_open(Direction::N);
        }
        // Water ahead with the ladder: the game lays it even on the room bound and walks Link onto it, the bound's stop
        // undone by asm:Ladder_CheckAndDraw (Act58, Nov 29: 1:0x33 N from (96, $5D)).
        if self.lays_ladder(px, py, direction) {
            return true;
        }
        if underworld_room && doorway_dir == 0 && at_dungeon_bound(px, py, direction) {
            return self.can_pass_doorway(px, py, direction);
        }
        let room = self.room();
        // Overworld past the right bound (where a screen wrap or an aborted one leaves Link, X $F8): no look-ahead
        // at X >= $F0, the tile under the hotspot decides (asm:Tile_GetAtObjOffset@AdjustX; mechanics.md "After the
        // wrap"). On the bound itself the edge test fires whatever the tile (asm:Link_CheckScreenEdge).
        if self.level() == 0 && direction == Direction::E && px > OW_EDGE_E {
            return room.is_tile_walkable(px.div_euclid(8), (py - 53).div_euclid(8));
        }
        // There, up or down reads column $1F and the 22 bytes after the tile map ($67F0 on) as column $20
        // (asm:Tile_GetAtObjOffset@FetchTile, mechanics.md "Outside the play area").
        if self.level() == 0 && matches!(direction, Direction::N | Direction::S) && px.div_euclid(8) == 0x1F {
            let row = if direction == Direction::N { (py - 61).div_euclid(8) } else { (py - 45).div_euclid(8) };
            if (0..crate::room::ROWS).contains(&row) {
                let past = self.peek(0x6530 + (0x20 * crate::room::ROWS + row) as u16);
                let walkable = |t: u8| t < room.threshold() || crate::room::OW_WALKABLE_OVERRIDES.contains(&t);
                return walkable(room.tile(0x1F, row).max(past));
            }
        }
        if room.can_link_move_from(px, py, direction) {
            // A ladder crossing (water the room model lets Link over) is walked only on the ladder the game lays,
            // which takes an object slot ([`GameView::ladder_slot_ready`]; Noops52, Nov 27: 7:0x18 with its eleven
            // objects laid none, and MOVE E onto the water was offered and moved nothing).
            return !room.enters_ladder_crossing(px, py, direction) || self.ladder_slot_ready();
        }
        if room.is_cave_entry_direction(px, py, direction) && !self.just_exited_cave {
            return true;
        }
        false
    }

    /// A MOVE on a laid ladder, Link on its line less than `$10` pixels from it (asm:Ladder_CheckAndDraw,
    /// mechanics.md "Ladder clip"): back the way he came always (case C); on along it whatever the tile, the room
    /// bound or a door said while not at its distance-0 point (case A), at it where the tile ahead is walkable (case
    /// B; a ladder laid up also 8 pixels higher, case E); never sideways (case D). None off the ladder: the
    /// ordinary rules (at `$10` it is put away, or Link steps onto it as from the bank).
    fn ladder_move(&self, direction: Direction) -> Option<bool> {
        let (ladder, offset, _) = self.ladder_line()?;
        if direction == ladder.opposite() {
            return Some(true);
        }
        if direction != ladder {
            return Some(false);
        }
        let (px, py) = (self.link.position.x, self.link.position.y);
        Some(offset != 0 || self.ladder_goes_on(px, py, direction))
    }

    /// The laid ladder whose line Link is on, less than `$10` pixels from its distance-0 point (ladder X for one laid
    /// left or right, ladder Y - 3 for one laid up or down; asm:Ladder_CheckAndDraw@CheckDistanceToLadder): its
    /// heading, Link's offset from that point along the heading (negative: short of it, walking onto the water) and
    /// the point. None with no ladder out or Link off it.
    pub fn ladder_line(&self) -> Option<(Direction, i32, (i32, i32))> {
        let slot = self.byte(Var::LadderSlot) as usize;
        if slot == 0 || slot >= tables::OBJ_ID.1 {
            return None;
        }
        let ladder = Direction::from_value(self.ram[tables::OBJ_DIRECTION.0 + slot])?;
        let (lx, ly) = (self.ram[tables::OBJ_POS_X.0 + slot] as i32, self.ram[tables::OBJ_POS_Y.0 + slot] as i32);
        let (px, py) = (self.link.position.x, self.link.position.y);
        let (offset, point) = match ladder {
            Direction::S if px == lx => (py + 3 - ly, (lx, ly - 3)),
            Direction::N if px == lx => (ly - 3 - py, (lx, ly - 3)),
            Direction::E if py + 3 == ly => (px - lx, (lx, py)),
            Direction::W if py + 3 == ly => (lx - px, (lx, py)),
            _ => return None,
        };
        (offset.abs() < 0x10).then_some((ladder, offset, point))
    }

    /// From a laid ladder's distance-0 point (`px`, `py`) the game lets Link on along its heading `direction` only
    /// where the tile ahead is walkable (asm:Ladder_CheckAndDraw case B; a ladder laid up also 8 pixels higher, case
    /// E); else he stops there over the water, and only back is open (case C; sideways never, case D).
    fn ladder_goes_on(&self, px: i32, py: i32, direction: Direction) -> bool {
        let room = self.room();
        room.can_link_move_from(px, py, direction)
            || (direction == Direction::N && room.can_link_move_from(px, py - 8, direction))
    }

    /// A MOVE `direction` walks Link onto a ladder that leads nowhere: one the game lays now
    /// ([`GameView::lays_ladder`] where he stands on a grid point, or, off the grid, at the grid point a press across
    /// his line takes him to first, [`GameView::press_point`]), or one out whose line he is on short of its distance-0
    /// point, and from that point the way on is closed ([`GameView::ladder_goes_on`]: water wider than one square, or
    /// a wall). Off the grid a press along his line walks him to the next grid point first, a step of its own on
    /// floor: no dead end here (a MOVE long enough to go on past that point lays the ladder within the same action;
    /// the target's first step, which reads this, has no length). The game makes the move ([`GameView::can_link_move`]
    /// is true, Act58), but Link can only come back from it. Laid left, right or down the distance-0 point is 16
    /// pixels from where it is laid, laid up 8 (mechanics.md "Ladder clip"). The 2.0.3.0 review (1x33, Dec 8): the
    /// target's first step S from (152, $6D) onto such a ladder, a tie with the step E the walk needs, held Link going
    /// S onto it and back N for the chain's 3000 steps in 4 of 1000 games.
    pub fn ladder_dead_end(&self, direction: Direction) -> bool {
        if let Some((ladder, offset, (x, y))) = self.ladder_line() {
            return direction == ladder && offset < 0 && !self.ladder_goes_on(x, y, direction);
        }
        let (gx, gy) = if self.var(Var::LinkGridOffset) == 0 {
            (self.link.position.x, self.link.position.y)
        } else if let Some(point) = self.press_point(direction) {
            point
        } else {
            return false;
        };
        if !self.lays_ladder(gx, gy, direction) {
            return false;
        }
        let (x, y) = match direction {
            Direction::N => (gx, gy - 8),
            Direction::S => (gx, gy + 0x10),
            Direction::W => (gx - 0x10, gy),
            Direction::E => (gx + 0x10, gy),
            _ => return false,
        };
        !self.ladder_goes_on(x, y, direction)
    }

    /// Link on a grid point (the caller's offset test) of a room where the game lays the ladder (a dungeon room, an
    /// overworld ladder room: `crate::room::lays_ladder_in`) with the ladder, out of a doorway, facing water: the game
    /// lays the ladder one square ahead and walks him onto it (asm:Link_EndMoveAndAnimate@CheckLadder; over water
    /// wider than one square he stops on it at its distance-0 point). It needs a slot ([`GameView::ladder_slot_ready`]).
    /// The water is the tile the walk's collision test found (asm:Tile_GetAtObjOffset): going up or down the higher
    /// of the two columns' tiles (an overworld walkable one counted as `$26`), so a square half floor and half water
    /// is water ahead (Act58, Nov 29: 1:0x33 S from (152, $6D) and N from (168, $A5), 5:0x47 S from (40, $5D), where
    /// the game lays the ladder and the model held a wall).
    pub fn lays_ladder(&self, px: i32, py: i32, direction: Direction) -> bool {
        let here = self.full_location();
        if !crate::room::lays_ladder_in(here) || self.in_cellar() || !self.ladder() || self.byte(Var::DoorwayDir) != 0 {
            return false;
        }
        let room = self.room();
        let inside = |c: i32, r: i32| (0..crate::room::COLS).contains(&c) && (0..crate::room::ROWS).contains(&r);
        let tiles = Room::hotspot_tiles(px, py, direction);
        if !tiles.iter().all(|&(c, r)| inside(c, r)) {
            return false;
        }
        let looked_up = |t: u8| {
            if self.level() == 0 && crate::room::OW_WALKABLE_OVERRIDES.contains(&t) { 0x26 } else { t }
        };
        let collided = tiles.into_iter().map(|(c, r)| looked_up(room.tile(c, r))).max().expect("a hotspot tile");
        room.is_water(collided) && self.ladder_slot_ready()
    }

    /// The game has a slot to lay the ladder in: a free monster slot (asm:Obj_FindEmptyMonsterSlot), or the one of a
    /// ladder out that Link is off (`ladder_move` is None there: it is put away first).
    fn ladder_slot_ready(&self) -> bool {
        self.byte(Var::LadderSlot) != 0 || (1..tables::OBJ_ID.1).any(|slot| self.ram[tables::OBJ_ID.0 + slot] == 0)
    }

    /// Object slot 1 holds the Grumble Goriya (`$36`) or a dungeon person (`$4B`-`$52`): Link cannot move up while
    /// his Y is below `$8E` (asm:Walker_Move calls asm:Person_BlockLinkMovingUp then; a cave always does).
    fn person_line(&self) -> bool {
        let id = self.ram[tables::OBJ_ID.0 + 1];
        id == 0x36 || (0x4B..=0x52).contains(&id)
    }

    /// In a dungeon room Link is in its N doorway, or at its mouth with the door letting him through: asm:Walker_Move
    /// runs asm:Doorway_CheckLink after asm:Person_BlockLinkMovingUp, and it sets his move up again there (the person
    /// line holds him only inside the room; Review46: 7:0x28 left N past the Grumble). In the doorway with
    /// `DoorwayDir` another way (S, having come in by the N door) asm:Doorway_CheckLink@InDoorway falls to its narrow
    /// spans, finds the N one (X `$78`, Y `$3D`-`$5B`) and passes its door the same way (FableNoops, Nov 28: MOVE N was
    /// refused there).
    fn doorway_passes_north(&self, px: i32, py: i32) -> bool {
        let doorway = self.byte(Var::DoorwayDir);
        let passes = || px == DOORWAY_REQUIRED_X && self.can_pass_doorway(px, py, Direction::N);
        self.level() > 0
            && !self.in_cellar()
            && (doorway == Direction::N.value()
                || (doorway == 0 && at_dungeon_bound(px, py, Direction::N) && passes())
                || (doorway != 0 && (0x3D..0x5C).contains(&py) && passes()))
    }

    pub(crate) fn can_pass_doorway(&self, px: i32, py: i32, direction: Direction) -> bool {
        match direction {
            Direction::N | Direction::S if px != DOORWAY_REQUIRED_X => return false,
            Direction::E | Direction::W if py != DOORWAY_REQUIRED_Y => return false,
            _ => {}
        }
        if self.room().is_door_tile_walkable(direction) || self.is_bomb_door_open(direction) {
            return true;
        }
        self.is_door_locked(direction) && crate::locks::opens_locked_doors(self)
    }

    // --- Link: health ---
    pub fn hearts_and_containers(&self) -> u8 {
        self.byte(Var::HeartsAndContainers)
    }

    pub fn partial_hearts(&self) -> u8 {
        self.byte(Var::PartialHearts)
    }

    /// Heart containers.
    pub fn max_health(&self) -> i32 {
        ((self.hearts_and_containers() >> 4) & 0x0F) as i32 + 1
    }

    /// Health in hearts (2.5 = two and a half).
    pub fn health(&self) -> f64 {
        let hc = self.hearts_and_containers();
        let mut filled = (hc & 0x0F) as i32;
        let containers = ((hc >> 4) & 0x0F) as i32 + 1;
        let p = self.partial_hearts();
        let mut partial = if p >= 0x80 {
            1.0
        } else if p > 0 {
            0.5
        } else {
            0.0
        };
        if filled > containers {
            filled = containers;
            partial = 0.0;
        }
        if filled == containers {
            partial = 0.0;
        }
        (filled as f64 + partial).min(containers as f64)
    }

    pub fn is_health_full(&self) -> bool {
        (self.health() - self.max_health() as f64).abs() < 1e-9
    }

    /// Exact NES beam condition (asm:SwordShot_Make): containers-1 == filled and partial >= $80.
    fn is_health_full_for_beams(&self) -> bool {
        let hc = self.hearts_and_containers();
        (hc >> 4) & 0x0F == hc & 0x0F && self.partial_hearts() >= 0x80
    }

    /// Link holds his beams: a sword and the hearts a shot needs ([`Self::is_health_full_for_beams`]), whether or not
    /// a shot can be made this frame (the slot busy, the sword blocked: [`Self::has_beams`]).
    pub fn holds_beams(&self) -> bool {
        self.sword() != SwordKind::None && self.is_health_full_for_beams()
    }

    // --- Link: inventory ---
    pub fn sword(&self) -> SwordKind {
        SwordKind::from_value(self.byte(Var::Sword))
    }

    pub fn arrows(&self) -> ArrowKind {
        match self.byte(Var::Arrows) {
            0 => ArrowKind::None,
            1 => ArrowKind::Wood,
            _ => ArrowKind::Silver,
        }
    }

    pub fn boomerang(&self) -> BoomerangKind {
        if self.byte(Var::MagicBoomerang) != 0 {
            BoomerangKind::Magic
        } else if self.byte(Var::RegularBoomerang) != 0 {
            BoomerangKind::Wood
        } else {
            BoomerangKind::None
        }
    }

    pub fn bow(&self) -> bool {
        self.byte(Var::Bow) != 0
    }

    pub fn raft(&self) -> bool {
        self.byte(Var::Raft) != 0
    }

    pub fn ladder(&self) -> bool {
        self.byte(Var::StepLadder) != 0
    }

    /// Link holds the recorder (`InvFlute` $65C; Dungeon 5's cellar 0x04).
    pub fn recorder(&self) -> bool {
        self.byte(Var::Whistle) != 0
    }

    /// Link holds the red ring (`InvRing` $662 = 2; Dungeon 9's cellar 0x00).
    pub fn red_ring(&self) -> bool {
        self.byte(Var::Ring) >= 2
    }

    /// Link holds the silver arrow (`InvArrow` $659 = 2; Dungeon 9's cellar 0x4F).
    pub fn silver_arrow(&self) -> bool {
        self.arrows() == ArrowKind::Silver
    }

    /// `InvRupees` ($66D), the count the game itself checks: a shop's "can I buy"
    /// (asm:Cave_State2TalkOrShopOrDoorCharge, `InvRupees` >= the price) and the arrow's refusal at 0
    /// (asm:Arrow_Wield). Everywhere else Link's rupees are [`GameView::purse`].
    pub fn rupees(&self) -> i32 {
        self.var(Var::Rupees)
    }

    /// Link's purse: the rupees he holds once the count settles, `InvRupees` plus what is still to be counted in
    /// (`InvRupeesToAdd`) minus what is still to be counted off (`InvRupeesToSubtract`). A pickup
    /// (asm:Item_TakeOneRupee, five of them for the blue rupee) or a cave's gift (asm:Inv_PostRupeeCredit) raises
    /// `InvRupeesToAdd` once, a shot arrow or a purchase `InvRupeesToSubtract`; asm:Inv_ChangeRupees then moves 1 a
    /// second frame between them and `InvRupees`, which leaves this sum alone (0:0x0f's 100 rupees: 200 frames of
    /// counting, the purse 100 from the first).
    pub fn purse(&self) -> i32 {
        self.var(Var::Rupees) + self.var(Var::RupeesToAdd) - self.var(Var::RupeesToSubtract)
    }

    pub fn bombs(&self) -> i32 {
        self.var(Var::Bombs)
    }

    /// Link's bomb maximum (`InvMaxBombs`: 8, more with the bomb bag upgrades).
    pub fn bomb_max(&self) -> i32 {
        self.var(Var::BombMax)
    }

    /// Damage-free kills toward the forced drop (`$50` HelpDropCount, 0-10; asm:Damage_KillMonster).  Any hit to
    /// Link clears it; the next drop-capable death after the 10th takes the forced drop and clears it.
    pub fn help_drop_count(&self) -> i32 {
        self.var(Var::HelpDropCount)
    }

    /// The forced drop is bombs (`$51` HelpDropValue non-zero): the 10th kill was a bomb kill; else 5 rupees.
    pub fn help_drop_is_bombs(&self) -> bool {
        self.var(Var::HelpDropValue) != 0
    }

    /// The next kill is the 10th damage-free one: made with a bomb, it arms a forced bomb drop (4 bombs).
    pub fn next_kill_arms_drop(&self) -> bool {
        self.help_drop_count() == 9
    }

    /// Kills since Link was last hurt (`$627` WorldKillCount); a drop-capable death at exactly 16 drops a fairy,
    /// which also clears an armed forced drop.
    pub fn kill_streak(&self) -> i32 {
        self.var(Var::KillStreak)
    }

    /// The drop table's kill cycle (`$52A` WorldKillCycle, 0-9): the next death that advances it (every type's but
    /// a child Gel's, a Red Keese's and the dead dummy's) first moves it on, then reads column cycle + 1 of its drop
    /// group's row (asm:Obj_EndMetastate, asm:Drop_SetUpItem). Harm leaves it alone.
    pub fn world_kill_cycle(&self) -> u8 {
        self.byte(Var::WorldKillCycle)
    }

    pub fn keys(&self) -> i32 {
        self.var(Var::Keys)
    }

    pub fn magic_key(&self) -> bool {
        self.byte(Var::MagicKey) != 0
    }

    pub fn magic_shield(&self) -> bool {
        self.byte(Var::MagicShield) != 0
    }

    pub fn room_kills(&self) -> i32 {
        self.var(Var::RoomKills)
    }

    /// Triforce pieces (Triforce of Power not included).
    pub fn triforce_pieces(&self) -> u32 {
        self.byte(Var::Triforce).count_ones()
    }

    pub fn triforce_of_power(&self) -> bool {
        self.byte(Var::TriforceOfPower) != 0
    }

    /// Whether Link holds the triforce piece of `level` (1-8).
    pub fn has_triforce(&self, level: u8) -> bool {
        level >= 1 && self.byte(Var::Triforce) as u32 & crate::room_state::level_bit(level) != 0
    }

    /// The current dungeon's compass (level bit of $667, $669 in level 9).
    pub fn has_compass(&self) -> bool {
        match self.level() {
            0 => false,
            9 => self.byte(Var::Compass9) != 0,
            l => self.byte(Var::Compass) as u32 & crate::room_state::level_bit(l) != 0,
        }
    }

    /// The current dungeon's map (level bit of $668, $66A in level 9).
    pub fn has_map(&self) -> bool {
        match self.level() {
            0 => false,
            9 => self.byte(Var::Map9) != 0,
            l => self.byte(Var::Map) as u32 & crate::room_state::level_bit(l) != 0,
        }
    }

    // --- Link: weapons ---
    /// Action kinds Link's inventory allows, indexed by `ActionKind` (SWORD and BEAMS are exclusive; CLIP is the
    /// session's, `crate::clips`).
    pub fn available_actions(&self) -> [bool; crate::actions::NUM_KINDS] {
        use crate::enums::ActionKind as K;
        let mut a = [false; crate::actions::NUM_KINDS];
        a[K::Move.index()] = true;
        a[K::Wait.index()] = true;
        if self.sword() != SwordKind::None {
            a[if self.has_beams() { K::Beams } else { K::Sword }.index()] = true;
        }
        if self.bombs() != 0 {
            a[K::Bomb.index()] = true;
        }
        if self.arrows() != ArrowKind::None && self.rupees() > 0 && self.bow() {
            a[K::Arrow.index()] = true;
        }
        if self.boomerang() != BoomerangKind::None {
            a[K::Boomerang.index()] = true;
        }
        a[K::Recorder.index()] = self.byte(Var::Whistle) != 0;
        a[K::Food.index()] = self.byte(Var::Food) != 0;
        a[K::Candle.index()] = self.byte(Var::Candle) != 0;
        a
    }

    /// Link can fire sword beams.
    pub fn has_beams(&self) -> bool {
        if self.sword() == SwordKind::None
            || !self.is_health_full_for_beams()
            || self.is_sword_screen_locked()
        {
            return false;
        }
        self.animation_state(AnimationKind::Beams) == AnimationState::Inactive
    }

    pub fn are_beams_available(&self) -> bool {
        self.animation_state(AnimationKind::Beams) == AnimationState::Inactive && self.has_beams()
    }

    pub fn is_sword_screen_locked(&self) -> bool {
        self.sword_directions().is_empty()
    }

    /// Directions the sword (A) can strike in by buttons from here ([`crate::attack::plan`]): the press, or the
    /// turn before it, inside asm:Link_FilterInput's border bands; no sideways turn where the game forbids it.
    pub fn sword_directions(&self) -> Vec<Direction> {
        self.attack_directions(crate::enums::ActionKind::Sword)
    }

    /// Directions an attack of `kind` can be made in by buttons from here ([`crate::attack::plan`]; the
    /// boomerang's diagonals included). Weapon readiness and inventory are [`Self::weapon_ready`]'s and
    /// [`Self::available_actions`]'.
    pub fn attack_directions(&self, kind: crate::enums::ActionKind) -> Vec<Direction> {
        let dirs: &[Direction] = if crate::actions::is_diagonal(kind) {
            &crate::actions::DIRECTIONS
        } else {
            &crate::actions::CARDINALS
        };
        dirs.iter().copied().filter(|&d| crate::attack::plan(self, kind, d).is_some()).collect()
    }

    /// The sword is blocked (a Bubble's touch: SwordBlockedLongTimer $4C, or asm:IsSwordBlocked $52E); the game
    /// ignores the A button meanwhile (asm:Link_HandleInput).
    pub fn is_sword_blocked(&self) -> bool {
        self.byte(Var::SwordBlockedLongTimer) != 0 || self.byte(Var::SwordBlocked) != 0
    }

    /// A Like-Like holds Link (`IsLinkParalyzed` `$512`, asm:LikeLike_Update: set on the capture, cleared when that
    /// Like-Like dies): the game discards his directions, so he cannot move.
    pub fn link_held(&self) -> bool {
        self.peek(0x512) != 0
    }

    /// Link's shove (knockback, `ObjShoveDir` `$C0` set), if one runs: its direction and the pixels it will still
    /// carry him. It moves him `ObjShoveDistance` (`$D3`, `$20` from asm:Shove_Begin) pixels at 4 a frame, one at a
    /// time, and ends early where asm:Shove_MovePixels stops it: on a grid point (snapped to it) facing an unwalkable
    /// tile, or at a room bound (`RoomBoundLeft`-`RoomBoundDown`, at any grid offset), or, shoved up with a person
    /// line in the room ([`Self::person_line`]), while his Y is below `$8E` (asm:Person_BlockLinkMovingUp; FableNoops,
    /// Nov 28: the mask offered a MOVE N 16 for a shove that carried him nothing). A shove's first frame only
    /// validates it (asm:Shove_Update), turning one across Link's facing axis off the grid to the opposite of his
    /// facing.
    pub fn link_shove(&self) -> Option<(Direction, i32)> {
        self.link_shove_landing().map(|s| (s.direction, s.travel))
    }

    /// Link's shove walked as [`Self::link_shove`] walks it, with where it leaves him and when (the observation's
    /// `shove_land_*`, schema 11): a player sees the shove start and its way. Its frames: the first, if it has not run
    /// yet (`ObjShoveDir` bit 7), validates it; then 4 pixels a frame (asm:Shove_MovePixels); then, unless a wall or
    /// bound stopped it within a frame's 4 pixels, one frame more that clears it (no pixel left, asm:Shove_Update, or
    /// the first pixel blocked). Link walks again on the frame after the last.
    pub fn link_shove_landing(&self) -> Option<ShoveLanding> {
        let dir = self.byte(Var::LinkShoveDir);
        if dir == 0 {
            return None;
        }
        let facing = self.byte(Var::LinkDirection);
        let mut offset = self.byte(Var::LinkGridOffset) as i8 as i32;
        let mut direction = Direction::from_value(dir & 0x0F)?;
        if dir & 0x80 != 0 && offset != 0 {
            let across = if facing < 3 { dir & 0x0C != 0 } else { dir & 0x03 != 0 };
            if across {
                direction = Direction::from_value(facing)?.opposite();
            }
        }
        let (mut x, mut y) = (self.link.position.x, self.link.position.y);
        let bounds = [0x346u16, 0x347, 0x348, 0x349].map(|a| i32::from(self.peek(a)));
        let room = self.room();
        let (dx, dy, step) = match direction {
            Direction::N => (0, -1, -1),
            Direction::S => (0, 1, 1),
            Direction::W => (-1, 0, -1),
            Direction::E => (1, 0, 1),
            _ => return None,
        };
        let (mut travel, line) = (0, self.person_line());
        for _ in 0..i32::from(self.peek(0xD3)) {
            if offset == 0 {
                (x, y) = (x & 0xF8, (y & 0xF8) | 5);
                if !Room::hotspot_tiles(x, y, direction).into_iter().all(|(c, r)| room.is_tile_walkable(c, r)) {
                    break;
                }
            }
            let past = match direction {
                Direction::W => x < bounds[0],
                Direction::E => x >= bounds[1],
                Direction::N => y < bounds[2],
                _ => y >= bounds[3],
            };
            if past || (direction == Direction::N && line && y < CAVE_PERSON_LINE_Y) {
                break;
            }
            (x, y, travel) = (x + dx, y + dy, travel + 1);
            offset += step;
            if offset % 8 == 0 {
                offset = 0;
            }
        }
        let frames = u32::from(dir & 0x80 != 0) + (travel as u32).div_ceil(4) + u32::from(travel % 4 == 0);
        Some(ShoveLanding { direction, travel, frames, x, y })
    }

    /// The game would start `kind`'s weapon now, or on the first frame it reads A and B again (Link_HandleInput and
    /// the *_Wield routines): Link is in his normal state ($AC = 0) or in the `$31` tail of an item-use or catch pose
    /// (six frames after a caught boomerang, zelda-asm/docs/items.md; the game reads A and B only at 0, and
    /// `Executor::run_attack` waits the pose out with nothing pressed, so its press lands on the first legal frame;
    /// FableNoops, Nov 28: masked there, the decisions after a catch offered no attack for up to six frames). The
    /// sword is not blocked and its slot ($B9) is free for SWORD/BEAMS, the boomerang ($BB) and
    /// arrow ($BE) slots are free or hold a state with bit 7 (in $0F food, which a throw replaces; never in $12;
    /// asm:Boomerang_Wield, asm:Arrow_Wield), and Bomb_Wield finds a bomb slot ($BC/$BD). The food needs
    /// slot $0F empty (asm:Food_Wield: no boomerang out, no food down); the candle an empty $10 or $11 and, blue, no
    /// fire yet in this room (asm:Candle_Wield, [`GameView::blue_flame_used`]); the recorder no tune playing
    /// (`FluteTimer` $3C; asm:Flute_Wield leaves Link's state at 0).
    pub fn weapon_ready(&self, kind: crate::enums::ActionKind) -> bool {
        self.weapon_ready_with(kind, false)
    }

    /// [`GameView::weapon_ready`], the blue candle's used flame given back when `fresh_flame`: the cheated blue
    /// candle (`crate::cheats::OnDemand::candle`) clears `HasUsedCandle` just before its CANDLE plays.
    pub fn weapon_ready_with(&self, kind: crate::enums::ActionKind, fresh_flame: bool) -> bool {
        use crate::enums::ActionKind as K;
        if !matches!(self.link.status, 0 | 0x31) {
            return false;
        }
        let free_or_back = |s: u8| s == 0 || s & 0x80 != 0;
        match kind {
            K::Sword | K::Beams => !self.is_sword_blocked() && self.peek(0xB9) == 0,
            K::Boomerang => free_or_back(self.peek(0xBB)),
            K::Arrow => free_or_back(self.peek(0xBE)),
            K::Bomb => {
                let (s10, s11) = (self.peek(0xBC), self.peek(0xBD));
                let usable = |s: u8| s == 0 || s & 0xF0 != 0x10;
                let other = if usable(s10) {
                    s11
                } else if usable(s11) {
                    s10
                } else {
                    return false;
                };
                other == 0 || other >= 0x13
            }
            K::Food => self.peek(0xBB) == 0,
            K::Candle => (self.peek(0xBC) == 0 || self.peek(0xBD) == 0) && (fresh_flame || !self.blue_flame_used()),
            K::Recorder => self.peek(0x3C) == 0,
            K::Move | K::Wait | K::Clip => true,
        }
    }

    /// State of a weapon animation slot.
    pub fn animation_state(&self, kind: AnimationKind) -> AnimationState {
        animation_state(&self.ram[..], kind)
    }
}

/// State of a weapon animation slot in CPU RAM (`ram[..0x800]`).
pub fn animation_state(ram: &[u8], kind: AnimationKind) -> AnimationState {
    let byte = |var: Var| ram[usize::from(var.addr())];
    let active = |b: bool| {
        if b {
            AnimationState::Active
        } else {
            AnimationState::Inactive
        }
    };
    match kind {
        AnimationKind::Beams => match byte(Var::BeamAnimation) {
            ANIMATION_BEAMS_ACTIVE => AnimationState::Active,
            ANIMATION_BEAMS_HIT => AnimationState::Hit,
            _ => AnimationState::Inactive,
        },
        AnimationKind::Magic => active(
            byte(Var::BeamAnimation) == ANIMATION_MAGIC_ROD_ACTIVE
                || byte(Var::BombOrFlameAnimation) == ANIMATION_FLAME_ACTIVE,
        ),
        AnimationKind::Flame1 => {
            active(byte(Var::BombOrFlameAnimation) == ANIMATION_FLAME_ACTIVE)
        }
        AnimationKind::Flame2 => {
            active(byte(Var::BombOrFlameAnimation2) == ANIMATION_FLAME_ACTIVE)
        }
        AnimationKind::Bomb1 => bomb_state(byte(Var::BombOrFlameAnimation)),
        AnimationKind::Bomb2 => bomb_state(byte(Var::BombOrFlameAnimation2)),
        AnimationKind::Arrow => active(
            (ANIMATION_ARROW_ACTIVE..=ANIMATION_ARROW_END)
                .contains(&byte(Var::ArrowMagicAnimation)),
        ),
        AnimationKind::Boomerang => active(
            (ANIMATION_BOOMERANG_MIN..=ANIMATION_BOOMERANG_MAX)
                .contains(&byte(Var::BaitOrBoomerangAnimation)),
        ),
        AnimationKind::Bait => panic!("animation state of {kind:?} is not implemented"),
    }
}

fn bomb_state(value: u8) -> AnimationState {
    if value == ANIMATION_BOMBS_ACTIVE {
        AnimationState::Active
    } else if ANIMATION_BOMBS_EXPLODED.contains(&value) {
        AnimationState::Hit
    } else {
        AnimationState::Inactive
    }
}

/// On or one step before an overworld screen edge, moving on scrolls (asm:Link_ScreenEdgeBounds,
/// asm:Link_CheckScreenEdge, which runs even when the tile ahead is unwalkable).
fn leaves_ow_screen(px: i32, py: i32, direction: Direction) -> bool {
    match direction {
        Direction::N => py - 8 <= OW_EDGE_N,
        Direction::W => px > OW_EDGE_W && px - 8 <= OW_EDGE_W,
        _ => false,
    }
}

/// The grid point Link walking `moving` from (`px`, `py`) reaches next (the one he stands on if he is on it): X a
/// multiple of 8, Y a multiple of 8 plus 5 (asm:Link_ScreenEdgeBounds' coordinates are grid points). Both are Link's
/// 8-bit coordinates: E from past `$F8` the next X is `$00` (a screen wrap, mechanics.md "After the wrap"). In play Y
/// stays between the screen edges `$3D` and `$DD` (a grid point each), so its wrap never happens there; it only keeps
/// the point a coordinate.
fn grid_point_toward(px: i32, py: i32, moving: Direction) -> (i32, i32) {
    let snap = |v: i32, base: i32, up: bool| {
        (base + (v - base + if up { 7 } else { 0 }).div_euclid(8) * 8).rem_euclid(0x100)
    };
    match moving {
        Direction::W | Direction::E => (snap(px, 0, moving == Direction::E), py),
        _ => (px, snap(py, 5, moving == Direction::S)),
    }
}

/// Dungeon room bounds (asm:Room_ObjBoundsUW).
pub(crate) fn at_dungeon_bound(px: i32, py: i32, direction: Direction) -> bool {
    match direction {
        Direction::N => py < UW_BOUND_T,
        Direction::S => py >= UW_BOUND_B,
        Direction::W => px < UW_BOUND_L,
        Direction::E => px >= UW_BOUND_R,
        _ => false,
    }
}

/// Gravestone square tiles (`$BC`-`$BF`, asm:Spawn_CheckTouchedArmosOrGravestone): Link pressing into one on a grid
/// point releases a flying Ghini.
pub fn is_gravestone_tile(tile: u8) -> bool {
    (0xBC..=0xBF).contains(&tile)
}

/// From the CPU RAM: Link stands in a dungeon room (mode 5, not in a doorway already) at the mouth of its doorway in
/// `direction`: at the room's bound on that side, on the doorway's line (X `$78` for N and S, Y `$8D` for E and W)
/// and on a grid point. One frame of `direction` there walks him into the doorway when it is open, and spends a key
/// on a locked door (asm:Doorway_CheckLink; walked, d6-walks.md §4.2: 6:0x29 N).
pub fn at_doorway_mouth(ram: &[u8], direction: Direction) -> bool {
    let (px, py) = (i32::from(ram[Var::LinkX.addr() as usize]), i32::from(ram[Var::LinkY.addr() as usize]));
    ram[Var::Level.addr() as usize] != 0
        && ram[Var::Mode.addr() as usize] == 5
        && ram[Var::DoorwayDir.addr() as usize] == 0
        && ram[Var::LinkGridOffset.addr() as usize] == 0
        && at_dungeon_bound(px, py, direction)
        && match direction {
            Direction::N | Direction::S => px == DOORWAY_REQUIRED_X,
            _ => py == DOORWAY_REQUIRED_Y,
        }
}

/// The way a press across his line moves Link off the grid, facing `f`, from the CPU RAM ([`GameView::press_point`];
/// asm:Link_ModifyDirOnGridLine cases 4-6): back while the offset is under 4 and he is still walking away from the grid
/// point he left, else on.
fn carried_way(ram: &[u8], f: Direction) -> Direction {
    let offset = ram[Var::LinkGridOffset.addr() as usize] as i8;
    let away = if f.value() & 0x0A != 0 { offset < 0 } else { offset > 0 };
    if ram[LINK_GO_STRAIGHT as usize] == 0 && offset.unsigned_abs() < 4 && away { f.opposite() } else { f }
}

/// The way Link's next frame of a press of `direction` moves him, from the CPU RAM: off the grid, outside a doorway
/// and without a ladder out, a press across his line carries him along it first ([`GameView::press_point`]); else
/// `direction`.
pub fn walk_way(ram: &[u8], direction: Direction) -> Direction {
    let byte = |v: Var| ram[v.addr() as usize];
    if byte(Var::LinkGridOffset) == 0 || byte(Var::DoorwayDir) != 0 || byte(Var::LadderSlot) != 0 {
        return direction;
    }
    match Direction::from_value(byte(Var::LinkDirection)) {
        Some(f) if direction != f && direction != f.opposite() => carried_way(ram, f),
        _ => direction,
    }
}

/// How many steps more than the tiles between Link and a monster make the walk to it a long one
/// ([`GameView::monster_beyond_walk`]). In 4:0x31 without the ladder, Link on the floor column at ($A0, $A5)
/// (`objectives` test `d4_a_keese_beyond_0x31s_water_is_a_long_walk`): the stuck games' frozen Keese are 23 steps for
/// 6 tiles (seed 1097, round the water's top) and 43 for 17 (seed 1150, to the W door); a Keese on his column is 3 for
/// 4, one beside him 1 for 3.
pub const LONG_WALK: i32 = 8;

/// The clock fence (2.0.3.0, the owner, Dec 4, on 7:0x0d: "Fence it"): Link's corner minus a fenced clock's, X then
/// Y, inclusive. A clock taken while a Wallmaster is still to come freezes the hand in the wall, out of reach, and the
/// room can't be cleared (`~/zelda/2.0.3.0-clocks.md` §4), so while one is ([`fenced_clocks`]) Link keeps out of
/// every place from which he could take a lying clock, himself or with his sword:
/// - Link takes a dropped item when |his X − its X| < 9 and |his Y + 3 − its Y| < 9 (asm:Item_TryTake); the sword's
///   slot `$0D` takes it the same way from the sword's corner, in every state of a swing (asm:Drop_UpdateItem,
///   asm:Drop_ItemTakerObjSlots);
/// - the sword's corner is Link's plus [`SWORD_REACH`] (asm:Sword_LinkToWeaponOffsetsX/Y, states 1-4; state 5 keeps
///   state 4's place): X −11 to +11, Y −14 (state 1 facing down) to +13 (state 2 facing down);
/// - so with Link's corner minus the clock's in X −19..+19 and Y −24..+19 some facing's swing (or Link) takes it, and
///   from outside that box none does ([`swing_takes`]; the wooden, white and magic swords swing alike).
///
/// The boomerang (slot `$0F`) and the arrow (slot `$12`), the other takers, are kept off a fenced clock's line
/// ([`flight_takes`], `crate::actions::fence_clocks`; 7:0x0d offers no boomerang at all, game.yaml `no_boomerang`); a
/// Bubble's or a hand's shove may still carry him in (the owner: "The bubble shove is fine, that's sufficiently rare
/// that we won't bother with it"). After the last Wallmaster the clock is an ordinary drop: no fence.
pub const CLOCK_FENCE: [(i32, i32); 2] = [(-19, 19), (-24, 19)];

/// The sword's corner minus Link's in states 1-4 of a swing facing N, S, W, E (asm:Sword_LinkToWeaponOffsetsX/Y).
pub const SWORD_REACH: [(Direction, [(i32, i32); 4]); 4] = [
    (Direction::N, [(-1, -9), (-1, -10), (-1, -9), (-1, -1)]),
    (Direction::S, [(1, -14), (1, 13), (1, 9), (1, 5)]),
    (Direction::W, [(0, -11), (-11, 3), (-7, 3), (-3, 3)]),
    (Direction::E, [(-8, -11), (11, 3), (7, 3), (3, 3)]),
];

/// A taker with its corner at `at` takes a dropped item at `item` (asm:Item_TryTake: X within 8, Y + 3 within 8).
fn takes(at: (i32, i32), item: (i32, i32)) -> bool {
    (at.0 - item.0).abs() < 9 && (at.1 + 3 - item.1).abs() < 9
}

/// Link with his corner at `link` takes a dropped item at `item` himself (asm:Item_TryTake).
pub fn link_takes(link: (i32, i32), item: (i32, i32)) -> bool {
    takes(link, item)
}

/// Link's corner at `link` takes the item at `item` himself, or a swing facing `facing` does in some state.
pub fn swing_takes(link: (i32, i32), item: (i32, i32), facing: Direction) -> bool {
    takes(link, item)
        || SWORD_REACH
            .iter()
            .filter(|(d, _)| *d == facing)
            .flat_map(|(_, states)| states.iter())
            .any(|&(ox, oy)| takes((link.0 + ox, link.1 + oy), item))
}

/// A swing facing `facing` with Link's corner at `link` hits the monster with its corner at `monster`: tested in state 2
/// alone (asm:Sword_CheckMonsterCollision), the sword's point against the monster's middle, below `$10` pixels along
/// the swing and `$0C` across (asm:Collision_CheckStabVsMonster, asm:Collision_CheckThinWeaponVsMonster_Thresholds).
pub fn swing_hits(link: (i32, i32), monster: (i32, i32), facing: Direction) -> bool {
    let upright = matches!(facing, Direction::N | Direction::S);
    let (point, near) = if upright { ((6, 8), (0x0C, 0x10)) } else { ((8, 6), (0x10, 0x0C)) };
    SWORD_REACH.iter().filter(|(d, _)| *d == facing).any(|(_, states)| {
        let sword = states[1];
        (link.0 + sword.0 + point.0 - monster.0 - 8).abs() < near.0
            && (link.1 + sword.1 + point.1 - monster.1 - 8).abs() < near.1
    })
}

/// A boomerang or an arrow sent `way` (the boomerang's diagonals too) by Link with his corner at `link` takes the item
/// at `item` somewhere on its flight line to the screen's edge (game.yaml: a boomerang takes a lying drop it flies
/// over; slots `$0F` and `$12` are takers, asm:Item_TryTake). The weapon starts `$10` pixels ahead of Link the way he
/// faces (asm:Link_PlaceWeaponAhead; a diagonal throw faces N or S, `crate::attack::facing_for`) and flies 45 degrees
/// on a diagonal, so a diagonal's line runs from there; the line from his own corner is kept too (the boomerang's
/// return comes back near it). The whole line, not the wooden boomerang's shorter range: it may turn back at a wall
/// or a monster, and the line out is what it can cross.
pub fn flight_takes(link: (i32, i32), way: Direction, item: (i32, i32)) -> bool {
    let w = way.value() as i32;
    let (ux, uy) = ((w & 1) - ((w >> 1) & 1), ((w >> 2) & 1) - ((w >> 3) & 1));
    if (ux, uy) == (0, 0) {
        return false;
    }
    [link, (link.0, link.1 + 16 * uy)].into_iter().any(|start| {
        (0..256)
            .map(|k| (start.0 + k * ux, start.1 + k * uy))
            .take_while(|p| (0..256).contains(&p.0) && (0..256).contains(&p.1))
            .any(|p| takes(p, item))
    })
}

/// Link's corner at `link` is inside the fence of the clock at `clock` ([`CLOCK_FENCE`]).
pub fn in_clock_fence(link: (i32, i32), clock: (i32, i32)) -> bool {
    let [(x0, x1), (y0, y1)] = CLOCK_FENCE;
    let (dx, dy) = (link.0 - clock.0, link.1 - clock.1);
    (x0..=x1).contains(&dx) && (y0..=y1).contains(&dy)
}

/// A Wallmaster (`$27`) is still to come in the CPU RAM's room: one in object slots `$01-$0B` out of the wall or
/// waiting in it, not dying (ObjMetastate below `$10`).
pub fn wallmaster_to_come(ram: &[u8]) -> bool {
    (1..=0x0B).any(|s| ram[0x34F + s] == crate::enums::enemy::WALLMASTER && ram[0x405 + s] < 0x10)
}

/// The lying clocks (corners) Link is fenced from ([`CLOCK_FENCE`]), from the CPU RAM: every dropped clock
/// ([`lying_clocks`]) while a Wallmaster is still to come ([`wallmaster_to_come`]); none otherwise. (2.0.4.0: the
/// session fences them all also while taking one could strand the fight, `crate::Session::set_walk_fence`.)
pub fn fenced_clocks(ram: &[u8]) -> Vec<(i32, i32)> {
    if !wallmaster_to_come(ram) {
        return Vec::new();
    }
    lying_clocks(ram)
}

/// Every dropped clock (ObjType `$60`, item id `$21`) in object slots `$01-$0B` (corners), from the CPU RAM.
pub fn lying_clocks(ram: &[u8]) -> Vec<(i32, i32)> {
    (1..=0x0B)
        .filter(|&s| ram[0x34F + s] == 0x60 && ram[0xAC + s] == crate::enums::item::CLOCK as u8)
        .map(|s| (i32::from(ram[0x70 + s]), i32::from(ram[0x84 + s])))
        .collect()
}

/// A frame's walk of Link's corner from `link` the way `way` is kept out by the fence of one of `clocks`: two pixels on
/// (a frame walks 1 or 2) it is inside a fence he is outside of, or deeper in one he stands in (closer to its clock on
/// that axis); a step out of a fence he stands in is let through.
pub fn fence_blocks(clocks: &[(i32, i32)], link: (i32, i32), way: Direction) -> bool {
    let (ux, uy) = match way {
        Direction::N => (0, -1),
        Direction::S => (0, 1),
        Direction::W => (-1, 0),
        Direction::E => (1, 0),
        _ => return false,
    };
    let next = (link.0 + 2 * ux, link.1 + 2 * uy);
    clocks.iter().any(|&c| {
        let toward = ux * (c.0 - link.0) > 0 || uy * (c.1 - link.1) > 0;
        in_clock_fence(next, c) && (!in_clock_fence(link, c) || toward)
    })
}

/// The tiles ([`Position::tile`]) of Link's positions within `bounds` inside the fence of the clock at `clock`: the
/// path search goes round them and the observation's grid marks them as walls (`crate::tiles::build_grid`).
pub fn clock_fence_tiles(clock: (i32, i32), bounds: LinkBounds) -> Vec<Tile> {
    let [xs, ys] = [0, 1].map(|axis| {
        let (lo, hi) = CLOCK_FENCE[axis];
        let at = if axis == 0 { clock.0 } else { clock.1 };
        axis_tiles((at + lo, at + hi), bounds[axis], axis, false)
    });
    xs.iter().flat_map(|&c| ys.iter().map(move |&r| (c, r))).collect()
}

#[cfg(test)]
mod clock_fence_tests {
    use super::*;
    use crate::enums::{enemy, item};

    const FACINGS: [Direction; 4] = [Direction::N, Direction::S, Direction::W, Direction::E];

    /// The fence is the swing's reach exactly: from every corner outside it neither Link nor any facing's swing takes
    /// the clock, and on each of its four edges some facing's does.
    #[test]
    fn the_fence_is_the_swings_reach() {
        let clock = (0x80, 0x9D);
        let [(x0, x1), (y0, y1)] = CLOCK_FENCE;
        let any = |dx: i32, dy: i32| FACINGS.iter().any(|&f| swing_takes((clock.0 + dx, clock.1 + dy), clock, f));
        for dx in -48..=48 {
            for dy in -48..=48 {
                if !in_clock_fence((clock.0 + dx, clock.1 + dy), clock) {
                    assert!(!any(dx, dy), "({dx}, {dy}) outside the fence takes it");
                }
            }
        }
        assert!((y0..=y1).any(|dy| any(x0, dy)) && (y0..=y1).any(|dy| any(x1, dy)), "the W and E edges are reached");
        assert!((x0..=x1).any(|dx| any(dx, y0)) && (x0..=x1).any(|dx| any(dx, y1)), "the N and S edges are reached");
    }

    /// Fenced only while a Wallmaster is still to come; a walk into the fence is kept out, one out of it is not.
    #[test]
    fn the_fence_stands_while_a_wallmaster_is_to_come() {
        let mut ram = vec![0u8; 0x800];
        (ram[0x34F + 3], ram[0xAC + 3], ram[0x70 + 3], ram[0x84 + 3]) = (0x60, item::CLOCK as u8, 0x80, 0x9D);
        assert!(fenced_clocks(&ram).is_empty(), "no Wallmaster: an ordinary drop");
        ram[0x34F + 1] = enemy::WALLMASTER;
        let fence = fenced_clocks(&ram);
        assert_eq!(fence, [(0x80, 0x9D)]);
        let edge = (0x80 - 20, 0x9D);
        assert!(fence_blocks(&fence, edge, Direction::E), "into it from its W edge");
        assert!(!fence_blocks(&fence, edge, Direction::W) && !fence_blocks(&fence, edge, Direction::N));
        let inside = (0x80 - 10, 0x9D);
        assert!(!fence_blocks(&fence, inside, Direction::W), "out of it");
        assert!(fence_blocks(&fence, inside, Direction::E), "deeper in");
        ram[0x405 + 1] = 0x10;
        assert!(fenced_clocks(&ram).is_empty(), "the last hand dying");
    }

    /// A boomerang's or an arrow's line takes a clock on it in each of the 8 ways and not the way back, by
    /// asm:Item_TryTake's box (|X| < 9, |Y + 3| < 9); a diagonal's line also runs from `$10` ahead of Link facing N or
    /// S, where the throw starts (asm:Link_PlaceWeaponAhead).
    #[test]
    fn the_flight_line_takes_what_it_crosses() {
        use Direction::{E, N, NE, NW, S, SE, SW, W};
        let link = (120, 141);
        for way in [N, S, W, E, NE, NW, SE, SW] {
            let w = way.value() as i32;
            let (ux, uy) = ((w & 1) - ((w >> 1) & 1), ((w >> 2) & 1) - ((w >> 3) & 1));
            let on = (link.0 + 48 * ux, link.1 + 48 * uy + 3);
            assert!(flight_takes(link, way, on), "{way:?}");
            let back = (link.0 - 48 * ux, link.1 - 48 * uy + 3);
            assert!(!flight_takes(link, way, back), "{way:?}: the way back");
        }
        assert!(!flight_takes(link, Direction::None, (link.0, link.1 + 3)));
        assert!(flight_takes(link, W, (link.0 - 60, link.1 + 3 + 8)) && !flight_takes(link, W, (link.0 - 60, link.1 + 3 + 9)));
        assert!(flight_takes(link, N, (link.0 + 8, link.1 - 60)) && !flight_takes(link, N, (link.0 + 9, link.1 - 60)));
        // NE thrown facing N starts at (120, 125): at frame 7 of 3 pixels it is at (141, 104) and takes this clock,
        // which the line from Link's corner misses.
        assert!(flight_takes(link, NE, (140, 104)));
    }
}

#[cfg(test)]
mod room_model_tests {
    use super::*;
    use crate::enums::MapLocation;

    const MODE_PLAY: u8 = 5;

    /// 4:0x30, a room the game lays the ladder in, all floor, its N door a closed bomb wall.
    fn ram() -> Box<[u8; RAM_SIZE]> {
        let mut ram = Box::new([0u8; RAM_SIZE]);
        ram[Var::Level.addr() as usize] = 4;
        ram[Var::Location.addr() as usize] = 0x30;
        ram[Var::Mode.addr() as usize] = MODE_PLAY;
        ram[ADDR_FIRST_UNWALKABLE as usize] = 0x78;
        ram[0x687E - SRAM_OFFSET + 0x30] = 4 << 5;
        let (tiles, count) = tables::TILE_LAYOUT;
        ram[tiles..tiles + count].fill(0x74);
        ram
    }

    fn view(ram: &[u8; RAM_SIZE], map: &Arc<GameMap>) -> GameView {
        GameView::new(ram, 0, false, map.clone())
    }

    /// Whether the view of `ram` on `map` takes over `before`'s model; either way its own is the one built afresh.
    fn takes_over(before: &GameView, ram: &[u8; RAM_SIZE], map: &Arc<GameMap>) -> bool {
        let after = view(ram, map).following(before);
        assert!(after.room().is_model_of(view(ram, map).room()));
        std::ptr::eq(before.room(), after.room())
    }

    #[test]
    fn a_room_model_is_kept_while_nothing_it_is_built_from_changes() {
        let map = Arc::new(GameMap::builtin());
        let before = view(&ram(), &map);
        before.room();
        let mut moved = ram();
        moved[tables::OBJ_POS_X.0] = 0x50;
        moved[tables::OBJ_ID.0 + 1] = 0x0B;
        assert!(takes_over(&before, &moved, &map), "Link and a monster are nothing to the model");
        let changes: [(&str, usize, u8); 7] = [
            ("a tile", tables::TILE_LAYOUT.0 + 300, 0xD8),
            ("the ladder", Var::StepLadder.addr() as usize, 1),
            ("the walkable limit", ADDR_FIRST_UNWALKABLE as usize, 0x99),
            ("the bomb wall opened", 0xEE, Direction::N.value()),
            ("the room", Var::Location.addr() as usize, 0x31),
            ("the level", Var::Level.addr() as usize, 5),
            ("a cellar", Var::Mode.addr() as usize, MODE_CELLAR),
        ];
        for (what, at, value) in changes {
            let mut ram = ram();
            assert_ne!(ram[at], value, "{what}");
            ram[at] = value;
            assert!(!takes_over(&before, &ram, &map), "{what}");
        }
        assert!(!takes_over(&before, &ram(), &Arc::new(GameMap::builtin())), "another map");
    }

    #[test]
    fn an_opened_bomb_wall_is_an_exit_of_the_next_view() {
        let map = Arc::new(GameMap::builtin());
        let mut ram = ram();
        // A solid rim: the door type alone lets Link through.
        let (tiles, count) = tables::TILE_LAYOUT;
        ram[tiles..tiles + count].fill(0xD8);
        let shut = view(&ram, &map);
        assert_eq!(shut.full_location(), MapLocation::new(4, 0x30, false));
        assert!(!shut.room().exits.contains(Direction::N));
        ram[0xEE] = Direction::N.value();
        assert!(view(&ram, &map).following(&shut).room().exits.contains(Direction::N));
    }
}

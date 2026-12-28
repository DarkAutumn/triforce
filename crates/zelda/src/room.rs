//! Room walkability, exits and the wavefront.
//!
//! Walkability uses the NES threshold system from asm:Tile_GetAheadOfObj.

use crate::enums::{Direction, MapLocation, Tile};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

pub const COLS: i32 = 32;
pub const ROWS: i32 = 22;
const CELLS: usize = (COLS * ROWS) as usize;

pub const NORTH_DOOR_TILE: Tile = (0xF, 0x2);
pub const WEST_DOOR_TILE: Tile = (0x2, 0xA);
pub const EAST_DOOR_TILE: Tile = (0x1C, 0xA);
pub const SOUTH_DOOR_TILE: Tile = (0xF, 0x12);

pub const TOP_CAVE_TILE: u8 = 0xF3;
pub const BOTTOM_CAVE_TILE: u8 = 0x24;
/// The top-left tile of an underworld stairs square ($70 $72 over $71 $73).
pub const STAIRS_TOP_LEFT_TILE: u8 = 0x70;

/// Tiles with value < threshold are walkable (asm:Room_ObjBoundsOW, asm:Room_ObjBoundsUW).
pub const OW_FIRST_UNWALKABLE: u8 = 0x89;
pub const UW_FIRST_UNWALKABLE: u8 = 0x78;

/// Overworld asm:Tile_WalkableTilesOW substitutions.
pub const OW_WALKABLE_OVERRIDES: [u8; 9] = [0x8D, 0x91, 0x9C, 0xAC, 0xAD, 0xCC, 0xD2, 0xD5, 0xDF];

/// Cave entry tiles the agent may walk into (asm:Warp_CheckUnderLink starts the cave from the tile under Link).
const OW_CAVE_ENTRY_TILES: [u8; 1] = [TOP_CAVE_TILE];

/// Underworld water (asm:RoomLayout_LayOutUWFloor's `W` square): a wall, but for the ladder.
pub const WATER_TILE: u8 = 0xF4;
/// Overworld water as the ladder sees it: tiles `$8D`-`$98` the lookup returns, which has already made the walkable
/// `$8D` and `$91` tile `$26` (asm:Link_EndMoveAndAnimate@CheckWaterOW, asm:Tile_WalkableTilesOW).
pub const OW_WATER_TILES: std::ops::RangeInclusive<u8> = 0x8D..=0x98;
/// The only overworld rooms where the ladder is laid (asm:Ladder_RoomIdsOW).
pub const OW_LADDER_ROOMS: [u8; 6] = [0x17, 0x18, 0x19, 0x27, 0x4F, 0x5F];
/// Overworld room `$1F`: for Link a vertical test at X `$80` with Y < `$56` reads walkable, the gap in its N wall
/// into `$0F` (asm:Tile_GetAtObjOffset@SetTile).
const GAP_ROOM: u8 = 0x1F;
const GAP_X: i32 = 0x80;
const GAP_BELOW_Y: i32 = 0x56;
/// `Room::ladder_axes` bits: a water tile the ladder crosses vertically / horizontally.
pub const LADDER_V: u8 = 1;
pub const LADDER_H: u8 = 2;

/// The out-of-bounds band of an overworld room (game.yaml `hud: true`, [`Room::with_hud`]; zelda-asm/docs/mechanics.md
/// "Screen wrap (overworld)", "The vertical wrap and the status bar"): the grid points Link reaches past the top or
/// bottom screen bound by the vertical screen wrap, nowhere else. His Y is 8 bits, so the screen is a cylinder of 32
/// grid rows from `$3D`: rows 0-20 the play area (Y `$3D`-`$DD`), rows 21-31 the band (Y `$E5`, `$ED`, `$F5`, `$FD`
/// below the screen, then `$05` ... `$35` over the status bar). A band position's tile is (X / 8, `BAND_ROW` + its
/// cylinder row) ([`Room::link_tile`]): rows no play-area tile and no exit start uses, so neither a step off the play
/// area nor an exit is ever taken for a step into the band.
pub const BAND_ROW: i32 = 100;
/// The band's first and last cylinder rows.
const BAND_FIRST: i32 = 21;
const BAND_LAST: i32 = 31;
const BAND_ROWS: i32 = BAND_LAST - BAND_FIRST + 1;
const BAND_CELLS: usize = (COLS * BAND_ROWS) as usize;
/// Link's column on the overworld's E screen bound (X `$F0`).
const EDGE_COL_E: i32 = 30;

/// The cylinder row of Link's Y (any 8-bit Y; [`BAND_ROW`]): the play-area tile row for Y `$38`-`$DF`
/// (`Position::tile`), counted on past the bottom and round over the top.
pub fn cylinder_row(y: i32) -> i32 {
    ((y - crate::enums::GAMEPLAY_START_Y) & 0xFF) / 8
}

/// Link at Y is in the out-of-bounds band (cylinder rows 21-31: Y `$E0`-`$FF`, `$00`-`$37`).
pub fn in_band(y: i32) -> bool {
    cylinder_row(y) >= BAND_FIRST
}

/// The band tile row of cylinder row `k`, and back.
const fn band_tile_row(k: i32) -> i32 {
    BAND_ROW + k
}

fn band_k(tr: i32) -> Option<i32> {
    (BAND_ROW + BAND_FIRST..=BAND_ROW + BAND_LAST).contains(&tr).then_some(tr - BAND_ROW)
}

/// Link's Y on band row `k`'s grid line.
const fn band_y(k: i32) -> i32 {
    (k * 8 + 0x3D) & 0xFF
}

fn band_index(tc: i32, k: i32) -> usize {
    (tc * BAND_ROWS + k - BAND_FIRST) as usize
}

/// Tiles walked from `a` to `b` (Manhattan), the band's tiles ([`BAND_ROW`]) at their cylinder rows: round the band,
/// its last row is next to the play area's first and its first next to the play area's last.
pub fn tile_steps(a: Tile, b: Tile) -> i32 {
    let row = |t: Tile| band_k(t.1).unwrap_or(t.1);
    let dr = (row(a) - row(b)).abs();
    let dr = if band_k(a.1).is_some() || band_k(b.1).is_some() { dr.min(32 - dr) } else { dr };
    (a.0 - b.0).abs() + dr
}

/// The band's exit starts off its W or E screen edge (columns -1 and 32 on the band rows, [`BAND_ROW`]; none for N or
/// S, where no edge test matches in the band): the targets of an exit the route leaves over the status bar
/// (game.yaml exit `hud`), reached from X `$00` and `$F0` (`Wavefront::step`).
pub fn band_exit_starts(direction: Direction) -> Vec<Tile> {
    let col = match direction {
        Direction::E => COLS,
        Direction::W => -1,
        _ => return Vec::new(),
    };
    (BAND_FIRST..=BAND_LAST).map(|k| (col, band_tile_row(k))).collect()
}

/// Whether `tile` is a band tile or a band exit start ([`BAND_ROW`]).
pub fn is_band_tile(tile: Tile) -> bool {
    band_k(tile.1).is_some()
}

/// Reads past the 704-byte tile map land in the copy of bank 6's common data at `$67F0` (asm:PlayAreaTiles; mechanics.md
/// "Outside the play area"): palette transfer records; every byte a test of Link can reach there (`$67F0`-`$680F`, from
/// X `$F0`-`$F8`) is below `$40`, so walkable.
const PAST_MAP_TILE: u8 = 0;

/// Link holding the ladder can lay it in `location`: every dungeon room but a cellar, the overworld's ladder rooms
/// (asm:Link_EndMoveAndAnimate@CheckLadderRoom).
pub fn lays_ladder_in(location: MapLocation) -> bool {
    !location.in_cave && (location.level != 0 || OW_LADDER_ROOMS.contains(&location.value))
}

/// Locked door tiles $98-$A7 (N, S, W, E).
pub fn is_door_tile(tile: u8) -> bool {
    (0x98..0xA8).contains(&tile)
}

/// Barred (shutter) door tiles $A8-$AF.
pub fn is_barred_tile(tile: u8) -> bool {
    (0xA8..0xB0).contains(&tile)
}

fn ow_override(tile: u8) -> bool {
    OW_WALKABLE_OVERRIDES.contains(&tile)
}

const fn door_tile(direction: Direction) -> Tile {
    match direction {
        Direction::N => NORTH_DOOR_TILE,
        Direction::S => SOUTH_DOOR_TILE,
        Direction::E => EAST_DOOR_TILE,
        _ => WEST_DOOR_TILE,
    }
}

const fn offset(direction: Direction) -> Tile {
    match direction {
        Direction::N => (0, -1),
        Direction::S => (0, 1),
        Direction::E => (1, 0),
        Direction::W => (-1, 0),
        _ => (0, 0),
    }
}

const fn exit_slot(direction: Direction) -> usize {
    match direction {
        Direction::N => 0,
        Direction::S => 1,
        Direction::E => 2,
        _ => 3,
    }
}

const EXIT_ORDER: [Direction; 4] = [Direction::N, Direction::S, Direction::E, Direction::W];

/// The 32x22 PlayAreaTiles, column-major like RAM: `tiles[x * 22 + y]`.
pub type Tiles = [u8; CELLS];

/// A wavefront target: a tile, or every exit tile of a direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Target {
    Tile(Tile),
    Dir(Direction),
}

/// Room exits: per direction the exit tiles (`None` when the room has no such exit key), plus the
/// tile -> direction lookup of the original exits.
#[derive(Clone, Debug, Default)]
pub struct Exits {
    lists: [Option<Vec<Tile>>; 4],
    by_tile: Vec<(Tile, Direction)>,
}

impl Exits {
    /// The exit tiles in `direction`, None if the room has no such exit.
    pub fn get(&self, direction: Direction) -> Option<&[Tile]> {
        if !direction.is_cardinal() {
            return None;
        }
        self.lists[exit_slot(direction)].as_deref()
    }

    /// Whether `direction` is an exit key (possibly with an empty tile list, on the overworld).
    pub fn contains(&self, direction: Direction) -> bool {
        self.get(direction).is_some()
    }

    /// Directions with an exit key, in N, S, E, W order.
    pub fn directions(&self) -> impl Iterator<Item = Direction> + '_ {
        EXIT_ORDER.into_iter().filter(|d| self.contains(*d))
    }

    /// The exit direction of an exit tile (the last assignment wins, as in the Python dict).
    pub fn direction_of(&self, tile: Tile) -> Option<Direction> {
        self.by_tile
            .iter()
            .rev()
            .find(|(t, _)| *t == tile)
            .map(|(_, d)| *d)
    }

    fn set(&mut self, direction: Direction, tiles: Vec<Tile>, map_tiles: bool) {
        if map_tiles {
            for &t in &tiles {
                self.by_tile.push((t, direction));
            }
        }
        self.lists[exit_slot(direction)] = Some(tiles);
    }
}

/// A jump of the path search: Link at rest on tile `from` reaches tile `to` by one action heading `direction` (a
/// grid-point skip, `crate::clips::skip_jumps`), worth `cost` tiles of walking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Jump {
    pub from: Tile,
    pub to: Tile,
    pub direction: Direction,
    pub cost: i32,
}

/// The grid-point skips a path search knows ([`Room::wavefront`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skips {
    /// None: plain steps.
    Off,
    /// The skips that lead where no walk does ([`Room::skip_jumps`]): a specialist's `clips:`.
    Clips,
    /// These and the screen wraps that are a route's shorter way ([`Room::way_jumps`]): its `clips: {wrap_ways: true}`.
    Ways,
}

impl From<bool> for Skips {
    fn from(clips: bool) -> Skips {
        if clips { Skips::Clips } else { Skips::Off }
    }
}

/// The path search's own view of a room: what it asks of a tile again and again.
#[derive(PartialEq, Eq)]
struct StepTable {
    /// Per tile, bit `k`: Link's step from it in [`NEIGHBORS`]`[k]`'s direction is open ([`Room::can_move`]).
    open: [u8; CELLS],
    /// [`ladder_only_tiles`].
    ladder_only: [bool; CELLS],
}

/// One [`Room::wavefront`] or [`Room::step_wavefront`]: what it was asked, and its answer.
struct Search {
    targets: Vec<Target>,
    impassible: Vec<Tile>,
    locked_doors: Vec<Direction>,
    skips: Skips,
    /// Without the room's `path_costs`.
    plain: bool,
    wavefront: Arc<Wavefront>,
}

/// What was worked out from a [`Room`] and is kept with it, each on first use. A clone keeps nothing: it is made to be
/// changed.
#[derive(Default)]
struct Derived {
    /// The room's skips as path-search jumps (`crate::clips::skip_jumps`).
    jumps: OnceLock<Vec<Jump>>,
    /// [`Room::skip_jumps`] and the `wrap_way` exit's ([`Room::way_jumps`]).
    way_jumps: OnceLock<Vec<Jump>>,
    /// What the path search asks of every tile.
    steps: OnceLock<Box<StepTable>>,
    /// The last [`SEARCHES_KEPT`] searches, the one asked for last at the end. One decision asks for the same way
    /// several times (the linger and aimless measures, the observation, the reward), and in a cleared room so does the
    /// next one.
    searches: Mutex<VecDeque<Search>>,
}

const SEARCHES_KEPT: usize = 8;

impl Clone for Derived {
    fn clone(&self) -> Derived {
        Derived::default()
    }
}

impl std::fmt::Debug for Derived {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Derived")
    }
}

/// The tiles of [`Room::hotspot_tiles`]: one or two.
#[derive(Clone, Copy, Debug)]
pub struct HotspotTiles {
    tiles: [Tile; 2],
    count: usize,
}

impl std::ops::Deref for HotspotTiles {
    type Target = [Tile];

    fn deref(&self) -> &[Tile] {
        &self.tiles[..self.count]
    }
}

impl IntoIterator for HotspotTiles {
    type Item = Tile;
    type IntoIter = std::iter::Take<std::array::IntoIter<Tile, 2>>;

    fn into_iter(self) -> Self::IntoIter {
        self.tiles.into_iter().take(self.count)
    }
}

/// A room's walkability model.
#[derive(Clone, Debug)]
pub struct Room {
    pub location: MapLocation,
    tiles: Tiles,
    overworld: bool,
    threshold: u8,
    corridor: [bool; CELLS],
    loaded: bool,
    /// Link holds the ladder (`Room::new`); in an overworld room only where the game lays it ([`lays_ladder_in`]).
    ladder: bool,
    /// Per tile, the axes (`LADDER_V`, `LADDER_H`) along which Link holding the ladder crosses this water tile.
    ladder_axes: [u8; CELLS],
    /// Overworld room `$1F`'s gap at X `$80` (`GAP_ROOM`).
    link_gap: bool,
    /// Emptied by whatever changes a field above or below ([`Room::changed`]).
    derived: Derived,
    /// Link's tile rows (game.yaml `span`) of the room's W wrap exit (`crate::game_map::RoomExit::wrap`), left only
    /// by `CLIP E` ([`Room::with_wrap_exit`]).
    wrap_exit: Option<(i32, i32)>,
    /// The tile rows (Link's, game.yaml `wrap_in`) on which a screen wrap reaches the side of the room an exit is on,
    /// and that exit's direction ([`Room::with_wrap_in`]).
    wrap_in: Option<(Direction, (i32, i32))>,
    /// The same of the room's game.yaml `wrap_way` exit ([`Room::with_wrap_way`]).
    wrap_way: Option<(Direction, (i32, i32))>,
    /// Where Link stands to sail from the room's raft dock (game.yaml `raft_exits` `dock`, in pixels: X, Y), round 36:
    /// the dock warp's water spot is the dock's row W of it ([`Room::with_dock`]).
    dock: Option<(i32, i32)>,
    /// Per tile, the extra cost of a path-search step onto it (game.yaml `path_costs`, [`Room::with_path_costs`]);
    /// empty: none.
    path_cost: Vec<u8>,
    /// The route plays the room's out-of-bounds band (game.yaml `hud: true`, [`Room::with_hud`]).
    hud: bool,
    pub exits: Exits,
    pub cave_tile: Option<Tile>,
}

fn index(tc: i32, tr: i32) -> usize {
    (tc * ROWS + tr) as usize
}

fn in_bounds(tc: i32, tr: i32) -> bool {
    (0..COLS).contains(&tc) && (0..ROWS).contains(&tr)
}

impl Room {
    /// `ladder`: Link holds the ladder (`GameView::ladder`); in a room where the game lays it ([`lays_ladder_in`])
    /// its crossings become passable.
    pub fn new(location: MapLocation, tiles: &Tiles, ladder: bool) -> Room {
        let overworld = location.level == 0;
        let threshold = if overworld {
            OW_FIRST_UNWALKABLE
        } else {
            UW_FIRST_UNWALKABLE
        };
        let mut room = Room {
            location,
            tiles: *tiles,
            overworld,
            threshold,
            corridor: [false; CELLS],
            loaded: false,
            ladder: ladder && (!overworld || lays_ladder_in(location)),
            ladder_axes: [0; CELLS],
            link_gap: location == MapLocation::new(0, GAP_ROOM, false),
            derived: Derived::default(),
            exits: Exits::default(),
            cave_tile: None,
            wrap_exit: None,
            wrap_in: None,
            wrap_way: None,
            dock: None,
            path_cost: Vec::new(),
            hud: false,
        };
        room.loaded = tiles
            .iter()
            .any(|&t| t < threshold || (overworld && ow_override(t)));
        if !overworld && !location.in_cave {
            room.compute_corridor_tiles();
        }
        if room.ladder && lays_ladder_in(location) {
            room.compute_ladder_crossings();
        }
        room.exits = room.exit_tiles();
        // Underworld rooms have no cave mouths ($F3 is a cellar's background).
        room.cave_tile = overworld
            .then(|| {
                (0..COLS)
                    .flat_map(|x| (0..ROWS).map(move |y| (x, y)))
                    .find(|&(x, y)| tiles[index(x, y)] == TOP_CAVE_TILE)
            })
            .flatten();
        room
    }

    /// This model is the one `built` is, and what it worked out from itself is `built`'s.
    pub(crate) fn is_model_of(&self, built: &Room) -> bool {
        format!("{self:?}") == format!("{built:?}")
            && self.skip_jumps() == built.skip_jumps()
            && self.way_jumps() == built.way_jumps()
            && self.steps() == built.steps()
    }

    /// Drops what was worked out from the room as it was before it was changed.
    fn changed(&mut self) {
        self.derived = Derived::default();
    }

    /// The top-left tiles of the room's stairs squares (tiles $70-$73; asm:Warp_CheckUnderLink sends Link down from a
    /// square-aligned stand on one): where Link enters an underworld cellar.
    pub fn stairs_tiles(&self) -> Vec<Tile> {
        (0..COLS)
            .flat_map(|x| (0..ROWS).map(move |y| (x, y)))
            .filter(|&(x, y)| self.tiles[index(x, y)] == STAIRS_TOP_LEFT_TILE)
            .collect()
    }

    pub fn threshold(&self) -> u8 {
        self.threshold
    }

    /// The game's own limit (`RoomFirstUnwalkableTile` `$34A`) where it is above the overworld default (round 26):
    /// the drained pond of Q1 room 0x42, whose water asm:FluteSecret_CuePondPaletteRow makes walkable by raising the
    /// limit to `$99` (its stairs lie in that water). Every start state holds the defaults (`$89` overworld, `$78`
    /// underworld), so no other room changes.
    pub fn with_first_unwalkable(mut self, limit: u8) -> Room {
        if !self.overworld || limit <= self.threshold {
            return self;
        }
        self.threshold = limit;
        self.exits = self.exit_tiles();
        self.changed();
        self
    }

    /// Opened bombable walls (round 26, 7:0x69 N): the game lets Link through an opened bomb hole by its door type
    /// (asm:Doorway_CheckLink, [`crate::GameView::is_bomb_door_open`]), whatever tile its rim shows (the N and W rims
    /// are unwalkable tiles), so the hole is a doorway corridor and an exit as an open door is. A dungeon room's
    /// doors only; a door whose tile already reads walkable is left as it is.
    pub fn with_open_doorways(mut self, directions: &[Direction]) -> Room {
        if self.overworld || self.location.in_cave {
            return self;
        }
        for &direction in directions {
            if self.is_door_tile_walkable(direction) {
                continue;
            }
            self.add_locked_door_corridor(direction);
            self.exits.set(direction, vec![Self::door_exit_tile(direction)], true);
        }
        self.changed();
        self
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded
    }

    /// Link holds the ladder (the water crossings and the ladder clip's jumps).
    pub fn ladder(&self) -> bool {
        self.ladder
    }

    /// The room with its game.yaml W wrap exit's rows (`GameView::room`): the W edge tiles of those rows become W exit
    /// tiles (solid, so walking never reaches them: only a Link standing at X `$00`, past the bound, is on one), and
    /// the wrap exit's jumps lead there ([`Room::skip_jumps`], with clips).
    pub fn with_wrap_exit(mut self, rows: Option<(i32, i32)>) -> Room {
        self.wrap_exit = rows;
        self.changed();
        if let Some((lo, hi)) = rows {
            let mut tiles = self.exits.get(Direction::W).unwrap_or_default().to_vec();
            let edge: Vec<Tile> = (lo..=hi).map(|r| (0, r)).filter(|t| !tiles.contains(t)).collect();
            tiles.extend(edge);
            self.exits.set(Direction::W, tiles, true);
        }
        self
    }

    /// Link's tile rows of the room's W wrap exit, if it has one.
    pub fn wrap_exit(&self) -> Option<(i32, i32)> {
        self.wrap_exit
    }

    /// The room with its game.yaml `wrap_in` exit (`GameView::room`): the exit `direction`'s side of the room is
    /// reached from the other side by the screen wrap toward it on `rows` (0x55's W third, cut off by the river: CLIP
    /// E from the dock side), a jump of the path search with clips ([`Room::skip_jumps`]).
    pub fn with_wrap_in(mut self, wrap_in: Option<(Direction, (i32, i32))>) -> Room {
        self.wrap_in = wrap_in;
        self.changed();
        self
    }

    /// The exit direction and Link's tile rows of the room's `wrap_in` exit, if it has one.
    pub fn wrap_in(&self) -> Option<(Direction, (i32, i32))> {
        self.wrap_in
    }

    /// The room with its game.yaml `wrap_way` exit (`GameView::room`): the screen wrap toward the exit `direction`'s
    /// side on `rows` is the route's way to it (0x1e E on `d3first`), a jump of the path search under [`Skips::Ways`]
    /// alone ([`Room::way_jumps`]).
    pub fn with_wrap_way(mut self, wrap_way: Option<(Direction, (i32, i32))>) -> Room {
        self.wrap_way = wrap_way;
        self.changed();
        self
    }

    /// The exit direction and Link's tile rows of the room's `wrap_way` exit, if it has one.
    pub fn wrap_way(&self) -> Option<(Direction, (i32, i32))> {
        self.wrap_way
    }

    /// The room with its raft dock (`GameView::room`, game.yaml `raft_exits` `dock: [col, row]`): Link sails from
    /// (col * 8, row * 8 + `$3D`), the dock's trigger (asm:Dock_Update tests Link's X and Y only).
    pub fn with_dock(mut self, dock: Option<Tile>) -> Room {
        self.dock = dock.map(|(c, r)| (c * 8, r * 8 + 0x3D));
        self.changed();
        self
    }

    /// Link's position (X, Y) on the room's raft dock trigger, if it has one.
    pub fn dock(&self) -> Option<(i32, i32)> {
        self.dock
    }

    /// The room with its game.yaml `path_costs` (`GameView::room`): every step of the path search onto a tile of one
    /// of `costs`' rectangles costs `1 + cost` tiles instead of 1, so the objective's way (PBRS, the `target`
    /// observation, linger) goes round them when that is shorter (Dungeon 5's 0x37: the X `$70` column, one ladder
    /// crossing, instead of the straight `$78` one; docs/routes/d5.md).  Walkability and the action mask are
    /// unchanged, and every tile keeps a distance.
    pub fn with_path_costs(mut self, costs: &[crate::game_map::PathCost]) -> Room {
        if costs.is_empty() {
            return self;
        }
        let mut grid = vec![0u8; CELLS];
        for c in costs {
            for tc in c.cols.0.max(0)..=c.cols.1.min(COLS - 1) {
                for tr in c.rows.0.max(0)..=c.rows.1.min(ROWS - 1) {
                    let cell = &mut grid[index(tc, tr)];
                    *cell = cell.saturating_add(c.cost);
                }
            }
        }
        self.path_cost = grid;
        self.changed();
        self
    }

    /// The extra cost of a path-search step onto tile (column, row): 0 off screen and without `path_costs`.
    pub fn path_cost(&self, tc: i32, tr: i32) -> i32 {
        if self.path_cost.is_empty() || !in_bounds(tc, tr) {
            return 0;
        }
        i32::from(self.path_cost[index(tc, tr)])
    }

    /// Water the ladder is laid over: `$F4` in a dungeon, [`OW_WATER_TILES`] (bar the walkable ones) overworld.
    pub fn is_water(&self, tile: u8) -> bool {
        if self.overworld { OW_WATER_TILES.contains(&tile) && !ow_override(tile) } else { tile == WATER_TILE }
    }

    /// The room holds water anywhere ([`Room::is_water`]).
    pub fn has_water(&self) -> bool {
        self.tiles.iter().any(|&t| self.is_water(t))
    }

    /// The room with its out-of-bounds band (`GameView::room`, game.yaml `hud: true`; an overworld room only): the
    /// path search walks the band ([`BAND_ROW`]) by the game's own lookup ([`Room::game_walkable`]), and the vertical
    /// screen wrap and the skips inside the band are the room's skips (`crate::clips`).
    pub fn with_hud(mut self, hud: bool) -> Room {
        self.hud = hud && self.overworld && !self.location.in_cave;
        self.changed();
        self
    }

    /// The route plays the room's out-of-bounds band ([`Room::with_hud`]).
    pub fn hud(&self) -> bool {
        self.hud
    }

    /// Link's tile at pixel (x, y) for the path search: in a [`Room::hud`] room a band position's band tile
    /// ([`BAND_ROW`]), else `Position::tile`.
    pub fn link_tile(&self, x: i32, y: i32) -> Tile {
        if self.hud && in_band(y) {
            return (x.div_euclid(8), band_tile_row(cylinder_row(y)));
        }
        crate::enums::Position::new(x, y).tile()
    }

    /// The pixel position of a band tile ([`BAND_ROW`]), None for any other tile.
    pub fn band_position(tile: Tile) -> Option<(i32, i32)> {
        band_k(tile.1).map(|k| (tile.0 * 8, band_y(k)))
    }

    /// The game's own tile test for Link (object slot 0) at pixel (px, py) heading `direction`, in the overworld, at
    /// any 8-bit position (asm:Tile_GetAheadOfObj, asm:Tile_GetAtObjOffset; mechanics.md "Outside the play area"): the
    /// hotspot (X, Y + `$0B`) moved 8 up or left, 8 down (none with the hotspot at `$DD` or more), `$10` right (none at
    /// X `$F0` or more) or none left at X below `$10`, all in 8 bits; the byte at column * 22 + (Y - `$40`) / 8 of the
    /// tile map, whose 22-row columns run on into the next one and past the map's end (`PAST_MAP_TILE`); up and down
    /// also the byte 22 on (the column to the right) and the higher of the two; walkable below the room's limit or in
    /// the walkable list; room `$1F`'s gap. The band's moves ([`Room::with_hud`]); in the play area the room model's
    /// own rule stands.
    pub fn game_walkable(&self, px: i32, py: i32, direction: Direction) -> bool {
        let (px, py) = (px & 0xFF, py & 0xFF);
        let vertical = matches!(direction, Direction::N | Direction::S);
        if vertical && self.in_gap(px, py) {
            return true;
        }
        let hot = (py + 0x0B) & 0xFF;
        let (x, y) = match direction {
            Direction::N => (px, (hot - 8) & 0xFF),
            Direction::S if hot >= 0xDD => (px, hot),
            Direction::S => (px, (hot + 8) & 0xFF),
            Direction::W if px < 0x10 => (px, hot),
            Direction::W => (px - 8, hot),
            Direction::E if px >= 0xF0 => (px, hot),
            Direction::E => (px + 0x10, hot),
            _ => return false,
        };
        let at = (x >> 3) * ROWS + (((y - 0x40) & 0xFF) >> 3);
        let fetch = |i: i32| self.tiles.get(i as usize).copied().unwrap_or(PAST_MAP_TILE);
        let tile = if vertical { fetch(at).max(fetch(at + ROWS)) } else { fetch(at) };
        tile < self.threshold || ow_override(tile)
    }

    /// Link on band row `k` at column `tc` moves `direction` ([`Room::game_walkable`]); E from X `$F0` and W from X
    /// `$00` are the screen edges, which change the room whatever the tile (asm:Link_CheckScreenEdge).
    fn band_can_move(&self, tc: i32, k: i32, direction: Direction) -> bool {
        match direction {
            Direction::E if tc == EDGE_COL_E => true,
            Direction::W if tc == 0 => true,
            _ => self.game_walkable(tc * 8, band_y(k), direction),
        }
    }

    /// The room's grid-point skips as path-search jumps (`crate::clips::skip_jumps`), built once per room model.
    pub fn skip_jumps(&self) -> &[Jump] {
        self.derived.jumps.get_or_init(|| crate::clips::skip_jumps(self))
    }

    /// The room's skips with its `wrap_way` exit's screen wrap (`crate::clips::wrap_jumps`), built once per room model;
    /// [`Room::skip_jumps`] itself in a room without one.
    pub fn way_jumps(&self) -> &[Jump] {
        let Some(way) = self.wrap_way else { return self.skip_jumps() };
        self.derived.way_jumps.get_or_init(|| {
            let mut jumps = self.skip_jumps().to_vec();
            jumps.extend(crate::clips::wrap_jumps(self, way));
            jumps
        })
    }

    /// Raw tile value (column, row); panics out of bounds.
    pub fn tile(&self, tc: i32, tr: i32) -> u8 {
        self.tiles[index(tc, tr)]
    }

    pub fn tiles(&self) -> &Tiles {
        &self.tiles
    }

    /// NES walkability of a tile; off-screen is walkable (a room transition), as are doorway corridors.  The
    /// terrain test: ladder crossings are not walkable here (`passable` adds them).
    pub fn is_tile_walkable(&self, tc: i32, tr: i32) -> bool {
        if !in_bounds(tc, tr) {
            return true;
        }
        if self.corridor[index(tc, tr)] {
            return true;
        }
        let value = self.tile(tc, tr);
        if self.overworld && ow_override(value) {
            return true;
        }
        value < self.threshold
    }

    /// Walkable, or a ladder crossing along `axis` (`LADDER_V` or `LADDER_H`).
    fn passable(&self, tc: i32, tr: i32, axis: u8) -> bool {
        self.is_tile_walkable(tc, tr) || (in_bounds(tc, tr) && self.ladder_axes[index(tc, tr)] & axis != 0)
    }

    /// Link's top-left tile at (tc, tr) puts his feet (row tr + 1, columns tc and tc + 1, the row his walk is tested
    /// from) over water no ladder crossing marks, the rest of them floor: in a room where Link holding the ladder lays
    /// it, he stands there on a ladder that leads nowhere where a bank is in its reach (`ladder_only_tiles`,
    /// `Wavefront::place_ladder_stands`).
    pub fn ladder_stand(&self, tc: i32, tr: i32) -> bool {
        if !self.ladder || !lays_ladder_in(self.location) || !in_bounds(tc, tr) || !in_bounds(tc + 1, tr + 1) {
            return false;
        }
        let feet = [(tc, tr + 1), (tc + 1, tr + 1)];
        let open_water = |&(c, r): &Tile| {
            !self.is_tile_walkable(c, r) && self.is_water(self.tile(c, r)) && self.ladder_axes[index(c, r)] == 0
        };
        feet.iter().any(open_water) && feet.iter().all(|t| open_water(t) || self.is_tile_walkable(t.0, t.1))
    }

    /// Both of Link's feet tiles (row tr + 1, columns tc and tc + 1) are floor.
    pub fn feet_on_floor(&self, tc: i32, tr: i32) -> bool {
        self.is_tile_walkable(tc, tr + 1) && self.is_tile_walkable(tc + 1, tr + 1)
    }

    /// The banks a ladder that leads nowhere is laid from onto `tile` ([`Room::ladder_stand`]), with the tiles from
    /// each to it (`ladder_banks`).
    pub fn ladder_banks(&self, tile: Tile) -> impl Iterator<Item = (Tile, i32)> + '_ {
        ladder_banks(self, tile)
    }

    /// Marks the water the ladder crosses (asm:Link_EndMoveAndAnimate@CheckLadder lays it on the one water square
    /// ahead; asm:Ladder_CheckAndDraw lets Link go on only along it and only onto a walkable tile): a run of water
    /// tiles exactly one square (2 tiles) long in a column (row) with a walkable tile at both ends is crossed
    /// vertically (horizontally).  A strip two squares wide can't be crossed.
    fn compute_ladder_crossings(&mut self) {
        let water = |room: &Room, c: i32, r: i32| in_bounds(c, r) && room.is_water(room.tile(c, r));
        let mut marks = Vec::new();
        for (axis, (dc, dr), lines, length) in [(LADDER_V, (0, 1), COLS, ROWS), (LADDER_H, (1, 0), ROWS, COLS)] {
            for line in 0..lines {
                let at = |k: i32| if axis == LADDER_V { (line, k) } else { (k, line) };
                let mut k = 0;
                while k < length {
                    let (c, r) = at(k);
                    if !water(self, c, r) {
                        k += 1;
                        continue;
                    }
                    let start = k;
                    while k < length && water(self, at(k).0, at(k).1) {
                        k += 1;
                    }
                    let (before, after) = (at(start - 1), at(k));
                    if k - start == 2
                        && in_bounds(before.0, before.1)
                        && in_bounds(after.0, after.1)
                        && self.is_tile_walkable(before.0, before.1)
                        && self.is_tile_walkable(after.0, after.1)
                    {
                        marks.push((c, r, axis));
                        marks.push((c + dc, r + dr, axis));
                    }
                }
            }
        }
        for (c, r, axis) in marks {
            self.ladder_axes[index(c, r)] |= axis;
        }
    }

    /// Whether Link at pixel (px, py) can move in `direction` (exact NES hotspots).
    pub fn can_link_move_from(&self, px: i32, py: i32, direction: Direction) -> bool {
        // Past the top or bottom bound (the band, [`BAND_ROW`]) of a room whose band the route plays the room model has
        // no tiles: the game's own lookup. Elsewhere unchanged (a ladder's probes 8 pixels over the top row read open).
        if self.hud && in_band(py) {
            return self.game_walkable(px, py, direction);
        }
        let feet_row = (py - 53).div_euclid(8);
        match direction {
            Direction::W => self.passable((px - 8).div_euclid(8), feet_row, LADDER_H),
            Direction::E => self.passable((px + 16).div_euclid(8), feet_row, LADDER_H),
            Direction::N if self.in_gap(px, py) => true,
            Direction::S if self.in_gap(px, py) => true,
            Direction::N => self.is_vertical_walkable(px.div_euclid(8), (py - 61).div_euclid(8)),
            Direction::S => self.is_vertical_walkable(px.div_euclid(8), (py - 45).div_euclid(8)),
            _ => false,
        }
    }

    /// A move of Link at (px, py) in `direction` steps onto a ladder crossing ([`Room::can_link_move_from`] lets him
    /// over its water; the game does only on a ladder it lays, `crate::game::GameView::can_link_move`).
    pub fn enters_ladder_crossing(&self, px: i32, py: i32, direction: Direction) -> bool {
        Self::hotspot_tiles(px, py, direction)
            .into_iter()
            .any(|(c, r)| in_bounds(c, r) && self.ladder_axes[index(c, r)] != 0 && !self.is_tile_walkable(c, r))
    }

    /// Link at (px, py) is in overworld room `$1F`'s gap column above Y `$56`, where up and down read walkable.
    fn in_gap(&self, px: i32, py: i32) -> bool {
        self.link_gap && px == GAP_X && py < GAP_BELOW_Y
    }

    /// Whether Link may step N or S through the tile pair at (col, row), (col + 1, row): the one vertical rule of both
    /// the mask ([`Room::can_link_move_from`]) and the wavefront ([`Room::can_move`]; it keeps its own E-column bound
    /// and the `$1F` gap test). The game reads the larger of the two tile values, so an overworld override tile beside
    /// a wall lets him through (M28, 2.0.3.0: 0:0x4c's E edge, $DD/$DF on row 9; the wavefront's own rule, both tiles
    /// walkable, kept Link's tile off it there). A doorway corridor passes on either tile, so the wall columns beside
    /// an N or S doorway step N/S on the wavefront too (no distance changes: they were already reached sideways). The
    /// rule also narrows the old wavefront one way: `$8D`/`$91` beside a higher-valued ladder-crossing water tile is
    /// blocked (the larger value is water, not an override); no room's ROM layout has that pair (scanned Dec 7).
    fn is_vertical_walkable(&self, col: i32, row: i32) -> bool {
        if !(0..ROWS).contains(&row) {
            return true;
        }
        if !(0..COLS).contains(&col) || col + 1 >= COLS {
            return true;
        }
        if self.corridor[index(col, row)] || self.corridor[index(col + 1, row)] {
            return true;
        }
        let value = self.tile(col, row).max(self.tile(col + 1, row));
        if self.overworld && ow_override(value) {
            return true;
        }
        let passable = |c: i32| self.tile(c, row) < self.threshold || self.ladder_axes[index(c, row)] & LADDER_V != 0;
        passable(col) && passable(col + 1)
    }

    /// The tile(s) the NES collision check reads when Link at (px, py) moves in `direction`.
    pub fn hotspot_tiles(px: i32, py: i32, direction: Direction) -> HotspotTiles {
        let one = |tile: Tile| HotspotTiles { tiles: [tile; 2], count: 1 };
        let two = |(col, row): Tile| HotspotTiles { tiles: [(col, row), (col + 1, row)], count: 2 };
        match direction {
            Direction::N => two((px.div_euclid(8), (py - 61).div_euclid(8))),
            Direction::S => two((px.div_euclid(8), (py - 45).div_euclid(8))),
            Direction::W => one(((px - 8).div_euclid(8), (py - 53).div_euclid(8))),
            Direction::E => one(((px + 16).div_euclid(8), (py - 53).div_euclid(8))),
            _ => panic!("unsupported direction {direction:?}"),
        }
    }

    /// Whether the game lets a monster standing on a grid point at (px, py) on in `direction`
    /// (asm:Tile_GetAheadOfObj): by Link's hotspot, but 16 pixels ahead of it going up or left, not 8; up and down
    /// the larger of the two tiles decides, as for him ([`Room::is_vertical_walkable`]), and no ladder lies there.
    pub fn lets_monster(&self, px: i32, py: i32, direction: Direction) -> bool {
        let (px, py) = match direction {
            Direction::N => (px, py - 8),
            Direction::W => (px - 8, py),
            _ => (px, py),
        };
        let value = |&(c, r): &Tile| if in_bounds(c, r) { self.tile(c, r) } else { 0 };
        let read = Self::hotspot_tiles(px, py, direction).into_iter().max_by_key(value);
        read.is_none_or(|(c, r)| self.is_tile_walkable(c, r))
    }

    fn hotspot_hits(&self, px: i32, py: i32, direction: Direction, values: &[u8]) -> bool {
        Self::hotspot_tiles(px, py, direction)
            .into_iter()
            .any(|(tc, tr)| in_bounds(tc, tr) && values.contains(&self.tile(tc, tr)))
    }

    /// Whether moving in `direction` from (px, py) runs into an overworld cave entrance: going up into its mouth. From
    /// the side the mouth's tile (`$F3`, at or above `$89`) is a wall like any other (asm:Walker_TestTileAhead; Act58,
    /// Nov 29: in 0:0x1f MOVE W was offered at (112, $75), beside the mouth, and moved nothing).
    pub fn is_cave_entry_direction(&self, px: i32, py: i32, direction: Direction) -> bool {
        self.overworld && direction == Direction::N && self.hotspot_hits(px, py, direction, &OW_CAVE_ENTRY_TILES)
    }

    /// The tiles Link walks to from `from` ([`Room::can_move`]), itself with them. (A wavefront from him reads the
    /// other way: it also reaches places he could only step off, his feet over the water.)
    pub fn walked_from(&self, from: Tile) -> HashSet<Tile> {
        let mut walked = HashSet::from([from]);
        let mut open = vec![from];
        while let Some((c, r)) = open.pop() {
            for (d, x, y) in [(Direction::N, 0, -1), (Direction::S, 0, 1), (Direction::W, -1, 0), (Direction::E, 1, 0)] {
                let next = (c + x, r + y);
                if in_bounds(next.0, next.1) && self.can_move(c, r, d) && walked.insert(next) {
                    open.push(next);
                }
            }
        }
        walked
    }

    /// Tile-space movement check used by the wavefront (Link's top-left tile at (tc, tr)).
    pub fn can_move(&self, tc: i32, tr: i32, direction: Direction) -> bool {
        if let Some(k) = band_k(tr).filter(|_| self.hud) {
            return self.band_can_move(tc, k, direction);
        }
        match direction {
            Direction::E => tr + 1 < ROWS && self.passable(tc + 2, tr + 1, LADDER_H),
            Direction::W => tr + 1 < ROWS && self.passable(tc - 1, tr + 1, LADDER_H),
            Direction::S => tc + 1 < COLS && (self.tile_in_gap(tc, tr) || self.is_vertical_walkable(tc, tr + 2)),
            Direction::N => tc + 1 < COLS && (self.tile_in_gap(tc, tr) || self.is_vertical_walkable(tc, tr)),
            _ => false,
        }
    }

    /// [`Room::in_gap`] for Link's top-left tile (column `$10`, rows of Y `$3D`-`$55`).
    fn tile_in_gap(&self, tc: i32, tr: i32) -> bool {
        self.link_gap && tc == GAP_X / 8 && tr <= (GAP_BELOW_Y - 1 - crate::enums::GAMEPLAY_START_Y) / 8
    }

    fn compute_corridor_tiles(&mut self) {
        if self.is_raw_tile_walkable(EAST_DOOR_TILE) {
            let (dc, dr) = EAST_DOOR_TILE;
            for c in dc..COLS {
                self.corridor[index(c, dr)] = true;
                self.corridor[index(c, dr + 1)] = true;
            }
        }
        if self.is_raw_tile_walkable(WEST_DOOR_TILE) {
            let (dc, dr) = WEST_DOOR_TILE;
            for c in 0..=dc {
                self.corridor[index(c, dr)] = true;
                self.corridor[index(c, dr + 1)] = true;
            }
        }
        if self.is_raw_tile_walkable(NORTH_DOOR_TILE) {
            let (dc, dr) = NORTH_DOOR_TILE;
            for r in 0..=dr {
                self.corridor[index(dc, r)] = true;
                self.corridor[index(dc + 1, r)] = true;
            }
        }
        if self.is_raw_tile_walkable(SOUTH_DOOR_TILE) {
            let (dc, dr) = SOUTH_DOOR_TILE;
            for r in dr..ROWS {
                self.corridor[index(dc, r)] = true;
                self.corridor[index(dc + 1, r)] = true;
            }
        }
    }

    fn is_raw_tile_walkable(&self, (tc, tr): Tile) -> bool {
        self.tile(tc, tr) < self.threshold
    }

    fn add_locked_door_corridor(&mut self, direction: Direction) {
        let mut mark = |c: i32, r: i32| self.corridor[index(c, r)] = true;
        match direction {
            Direction::E => {
                let (dc, dr) = EAST_DOOR_TILE;
                for c in dc - 1..COLS {
                    mark(c, dr);
                    mark(c, dr + 1);
                }
            }
            Direction::W => {
                let (dc, dr) = WEST_DOOR_TILE;
                for c in 0..dc + 2 {
                    mark(c, dr);
                    mark(c, dr + 1);
                }
            }
            Direction::N => {
                let (dc, dr) = NORTH_DOOR_TILE;
                for r in 0..dr + 2 {
                    mark(dc, r);
                    mark(dc + 1, r);
                }
            }
            Direction::S => {
                let (dc, dr) = SOUTH_DOOR_TILE;
                for r in dr - 1..ROWS {
                    mark(dc, r);
                    mark(dc + 1, r);
                }
            }
            _ => {}
        }
    }

    fn door_exit_tile(direction: Direction) -> Tile {
        match direction {
            Direction::N => (NORTH_DOOR_TILE.0, 0),
            Direction::S => (SOUTH_DOOR_TILE.0, ROWS - 1),
            Direction::W => (0, WEST_DOOR_TILE.1),
            _ => (COLS - 1, EAST_DOOR_TILE.1),
        }
    }

    /// Whether the raw tile at the door position is walkable (open), regardless of locks/bars.
    pub fn is_door_tile_walkable(&self, direction: Direction) -> bool {
        self.is_raw_tile_walkable(door_tile(direction))
    }

    /// Whether the door in `direction` is a locked door tile in `fresh_tiles`.
    pub fn is_door_locked(direction: Direction, fresh_tiles: &Tiles) -> bool {
        let (c, r) = door_tile(direction);
        is_door_tile(fresh_tiles[index(c, r)])
    }

    /// Whether the door in `direction` is a barred (shutter) tile in `fresh_tiles`.
    pub fn is_door_barred(direction: Direction, fresh_tiles: &Tiles) -> bool {
        let (c, r) = door_tile(direction);
        is_barred_tile(fresh_tiles[index(c, r)])
    }

    /// Whether the wall in `direction` is solid (not a door): a possible bomb wall still intact.
    pub fn is_wall_intact(&self, direction: Direction, fresh_tiles: &Tiles) -> bool {
        let (c, r) = door_tile(direction);
        let tile = fresh_tiles[index(c, r)];
        if is_door_tile(tile) || is_barred_tile(tile) {
            return false;
        }
        tile >= self.threshold
    }

    fn exit_tiles(&self) -> Exits {
        let mut exits = Exits::default();
        if self.location.level == 0 {
            let row = |y: i32| -> Vec<Tile> {
                (0..COLS - 1)
                    .map(|x| (x, y))
                    .filter(|&(x, y)| self.is_tile_walkable(x, y + 1))
                    .collect()
            };
            let col = |x: i32| -> Vec<Tile> {
                (0..ROWS - 1)
                    .map(|y| (x, y))
                    .filter(|&(x, y)| self.is_tile_walkable(x, y + 1))
                    .collect()
            };
            let mut north = row(0);
            // Room $1F's gap: Link walks through its N wall at X $80.
            if self.link_gap && !north.contains(&(GAP_X / 8, 0)) {
                north.push((GAP_X / 8, 0));
            }
            exits.set(Direction::N, north, true);
            exits.set(Direction::S, row(ROWS - 2), true);
            exits.set(Direction::E, col(COLS - 1), true);
            exits.set(Direction::W, col(0), true);
        } else if self.location.in_cave {
            // An item cellar: up the ladder out of the top row (asm:Warp_CheckSubroomExit: Y < $40 moving up).
            let top: Vec<Tile> = (0..COLS - 1)
                .map(|x| (x, 0))
                .filter(|&(x, y)| self.is_tile_walkable(x, y) && self.is_tile_walkable(x + 1, y))
                .collect();
            exits.set(Direction::N, top, true);
        } else {
            for direction in [Direction::N, Direction::S, Direction::W, Direction::E] {
                let (c, r) = door_tile(direction);
                if self.is_tile_walkable(c, r) {
                    exits.set(direction, vec![Self::door_exit_tile(direction)], true);
                }
            }
        }
        exits
    }

    /// The wavefront toward `targets` (`calculate_wavefront_for_link`).  `locked_doors` are treated as open.  With
    /// `skips` (a specialist's `clips:`, true for [`Skips::Clips`]) the room's grid-point skips are jumps of the search
    /// ([`Room::skip_jumps`], [`Room::way_jumps`]), so a place only a skip reaches (level 4 room `$21`'s island, the W
    /// exit of a room with a wrap exit) still leads to the targets.
    pub fn wavefront(
        &self,
        targets: &[Target],
        impassible: &[Tile],
        locked_doors: &[Direction],
        skips: impl Into<Skips>,
    ) -> Arc<Wavefront> {
        let skips = skips.into();
        self.searched(targets, impassible, locked_doors, skips, false, |room| {
            let jumps: &[Jump] = match skips {
                Skips::Off => &[],
                Skips::Clips => room.skip_jumps(),
                Skips::Ways => room.way_jumps(),
            };
            if locked_doors.is_empty() {
                return room.wavefront_inner(targets, impassible, jumps);
            }
            let mut opened = room.clone();
            for &direction in locked_doors {
                opened.add_locked_door_corridor(direction);
                opened.exits.lists[exit_slot(direction)] = Some(vec![Self::door_exit_tile(direction)]);
            }
            opened.wavefront_inner(targets, impassible, jumps)
        })
    }

    /// The answer of a search asked before, or `search`'s on this room, kept ([`Derived::searches`]). The check of a
    /// kept one searches a room that has nothing worked out yet.
    fn searched(
        &self,
        targets: &[Target],
        impassible: &[Tile],
        locked_doors: &[Direction],
        skips: Skips,
        plain: bool,
        search: impl Fn(&Room) -> Wavefront,
    ) -> Arc<Wavefront> {
        let lock = || self.derived.searches.lock().unwrap_or_else(|e| e.into_inner());
        let asked = |s: &Search| {
            (s.skips, s.plain) == (skips, plain)
                && s.targets == targets
                && s.impassible == impassible
                && s.locked_doors == locked_doors
        };
        {
            let mut kept = lock();
            if let Some(i) = kept.iter().rposition(asked) {
                let s = kept.remove(i).expect("just found");
                debug_assert_eq!(*s.wavefront, search(&self.clone()), "a kept search of {:?}", self.location);
                let wavefront = s.wavefront.clone();
                kept.push_back(s);
                return wavefront;
            }
        }
        let wavefront = Arc::new(search(self));
        let mut kept = lock();
        if kept.len() == SEARCHES_KEPT {
            kept.pop_front();
        }
        kept.push_back(Search {
            targets: targets.to_vec(),
            impassible: impassible.to_vec(),
            locked_doors: locked_doors.to_vec(),
            skips,
            plain,
            wavefront: wavefront.clone(),
        });
        wavefront
    }

    /// The wavefront toward `targets` in plain steps: no skips, no locked door opened, and no game.yaml
    /// `path_costs` (they price a walk for the route's way; this one counts it: `GameView::monster_beyond_walk`).
    pub fn step_wavefront(&self, targets: &[Target]) -> Arc<Wavefront> {
        if self.path_cost.is_empty() {
            return self.wavefront(targets, &[], &[], false);
        }
        self.searched(targets, &[], &[], Skips::Off, true, |room| {
            let mut plain = room.clone();
            plain.path_cost.clear();
            plain.wavefront_inner(targets, &[], &[])
        })
    }

    fn steps(&self) -> &StepTable {
        self.derived.steps.get_or_init(|| {
            let mut table = Box::new(StepTable { open: [0; CELLS], ladder_only: ladder_only_tiles(self) });
            for tc in 0..COLS {
                for tr in 0..ROWS {
                    for (k, &(_, direction)) in NEIGHBORS.iter().enumerate() {
                        table.open[index(tc, tr)] |= u8::from(self.can_move(tc, tr, direction)) << k;
                    }
                }
            }
            table
        })
    }

    fn wavefront_inner(&self, targets: &[Target], impassible: &[Tile], jumps: &[Jump]) -> Wavefront {
        let mut starts: Vec<Tile> = Vec::new();
        let mut groups: Vec<(Direction, Vec<Tile>)> = Vec::new();
        let mut group = |direction: Direction, tiles: &[Tile]| match groups
            .iter_mut()
            .find(|(d, _)| *d == direction)
        {
            Some((_, list)) => list.extend_from_slice(tiles),
            None => groups.push((direction, tiles.to_vec())),
        };
        for target in targets {
            match *target {
                Target::Dir(direction) => {
                    if let Some(tiles) = self.exits.get(direction) {
                        group(direction, tiles);
                    }
                    // From the band the W and E screen edges change the room as from the play area.
                    if self.hud {
                        starts.extend(band_exit_starts(direction));
                    }
                }
                Target::Tile(tile) => match self.exits.direction_of(tile) {
                    Some(direction) => group(direction, &[tile]),
                    None => starts.push(tile),
                },
            }
        }
        for (direction, tiles) in &groups {
            let (dx, dy) = offset(*direction);
            starts.extend(tiles.iter().map(|&(x, y)| (x + dx, y + dy)));
        }
        starts.retain(|t| !impassible.contains(t));
        starts.sort_unstable();
        starts.dedup();
        Wavefront::compute(self, starts, impassible, jumps)
    }
}

/// Neighbor deltas and the direction Link at the neighbor moves to reach the source tile.
const NEIGHBORS: [((i32, i32), Direction); 4] = [
    ((-1, 0), Direction::E),
    ((1, 0), Direction::W),
    ((0, -1), Direction::S),
    ((0, 1), Direction::N),
];

/// The banks a ladder that leads nowhere is laid from onto `tile` ([`Room::ladder_stand`]): along each of the four
/// lines from it, the first tile where Link's feet are on floor, past at most one more such tile (a ladder laid left,
/// right or down carries Link 16 pixels; laid up, from a bank below, 8: one tile, mechanics.md "Ladder clip"), with
/// the tiles to it.
fn ladder_banks(room: &Room, (tc, tr): Tile) -> impl Iterator<Item = (Tile, i32)> + '_ {
    NEIGHBORS.into_iter().filter_map(move |((dx, dy), _)| {
        let reach = if dy == 1 { 1 } else { 2 };
        for steps in 1..=reach {
            let bank = (tc + dx * steps, tr + dy * steps);
            if !in_bounds(bank.0, bank.1) {
                return None;
            }
            if room.ladder_stand(bank.0, bank.1) {
                continue;
            }
            return room.feet_on_floor(bank.0, bank.1).then_some((bank, steps));
        }
        None
    })
}

/// The tiles Link stands on only on a ladder that leads nowhere: [`Room::ladder_stand`] tiles with a bank a ladder
/// reaches them from ([`ladder_banks`]). A tile over the water out of every bank's reach is none: no ladder puts Link
/// there, so where he stands on it he came another way, and the search walks it as before (0x5F's (30, 9-10), X `$F0`,
/// where the wrap from 0x60 lands him: the way back E is walked from there; the 2.0.4.0 schema 5 comparison, Dec 9).
fn ladder_only_tiles(room: &Room) -> [bool; CELLS] {
    let mut only = [false; CELLS];
    if !room.ladder || !lays_ladder_in(room.location) {
        return only;
    }
    for tr in 0..ROWS {
        for tc in 0..COLS {
            only[index(tc, tr)] = room.ladder_stand(tc, tr) && ladder_banks(room, (tc, tr)).next().is_some();
        }
    }
    only
}

/// Tile distances to a set of targets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wavefront {
    grid: Vec<i32>,
    /// A [`Room::hud`] room's band ([`BAND_ROW`], by `band_index`); empty elsewhere.
    band: Vec<i32>,
    offscreen: Vec<Tile>,
    /// The skips the search used (`Room::wavefront` with clips), for walking down it (`Wavefront::jumps_from`).
    jumps: Vec<Jump>,
}

impl Wavefront {
    /// `starts`: sorted, each once.
    fn compute(room: &Room, starts: Vec<Tile>, impassible: &[Tile], jumps: &[Jump]) -> Wavefront {
        if room.hud {
            return Self::compute_hud(room, &starts, impassible, jumps);
        }
        let mut grid = vec![-1i32; CELLS];
        let mut offscreen = Vec::new();
        for &tile in &starts {
            if in_bounds(tile.0, tile.1) {
                grid[index(tile.0, tile.1)] = 0;
            } else {
                offscreen.push(tile);
            }
        }
        // A target on a tile Link stands on only on a ladder that leads nowhere ([`Room::ladder_stand`]: an item or
        // a monster over the water) is reached from the banks the ladder is laid from ([`ladder_banks`]), a step a
        // tile; the ladder's tiles between such a bank and the target count their steps to it.
        let mut seeds: Vec<(Tile, i32)> = starts.iter().map(|&t| (t, 0)).collect();
        let mut toward: HashMap<Tile, i32> = HashMap::new();
        for &t in &starts {
            if !in_bounds(t.0, t.1) || !room.ladder_stand(t.0, t.1) {
                continue;
            }
            for (bank, steps) in ladder_banks(room, t).filter(|(bank, _)| !impassible.contains(bank)) {
                seeds.push((bank, steps));
                let unit = ((bank.0 - t.0) / steps, (bank.1 - t.1) / steps);
                for k in 1..steps {
                    let between = (t.0 + unit.0 * k, t.1 + unit.1 * k);
                    toward.entry(between).and_modify(|d| *d = (*d).min(k)).or_insert(k);
                }
            }
        }
        // The walking neighbours that reach `(tx, ty)` (from off screen, every in-bounds neighbour). Link standing on
        // a ladder that leads nowhere steps nowhere the search counts: on it he can't turn, and on along it is water
        // (`Wavefront::place_ladder_stands` gives those tiles their distances).
        let StepTable { open, ladder_only } = room.steps();
        let neighbours = |grid: &[i32], (tx, ty): Tile| -> [Option<Tile>; 4] {
            let source_offscreen = !in_bounds(tx, ty);
            let mut out = [None; 4];
            for (k, &((dx, dy), _)) in NEIGHBORS.iter().enumerate() {
                let (nx, ny) = (tx + dx, ty + dy);
                if !in_bounds(nx, ny) {
                    continue;
                }
                let i = index(nx, ny);
                if grid[i] < 0
                    && (source_offscreen || open[i] >> k & 1 != 0)
                    && !ladder_only[i]
                    && !impassible.contains(&(nx, ny))
                {
                    out[k] = Some((nx, ny));
                }
            }
            out
        };
        if jumps.is_empty() && room.path_cost.is_empty() && seeds.len() == starts.len() {
            // Unit steps: breadth first.
            let mut todo: VecDeque<(Tile, i32)> = starts.into_iter().map(|t| (t, 0)).collect();
            while let Some((tile, dist)) = todo.pop_front() {
                for (nx, ny) in neighbours(&grid, tile).into_iter().flatten() {
                    grid[index(nx, ny)] = dist + 1;
                    todo.push_back(((nx, ny), dist + 1));
                }
            }
            let mut w = Wavefront { grid, band: Vec::new(), offscreen, jumps: Vec::new() };
            w.place_ladder_stands(room, ladder_only, &toward);
            return w;
        }
        // Jumps cost more than a step, and a `path_costs` tile more than a plain one: Dijkstra, a jump relaxing its
        // start from its end (the search runs from the targets back toward Link, so the step relaxed from `tile` is
        // Link's step onto it and pays its path cost). `best` holds tentative distances; `grid` the settled ones.
        let mut best = vec![i32::MAX; CELLS];
        let mut todo: BinaryHeap<Reverse<(i32, Tile)>> = seeds.into_iter().map(|(t, d)| Reverse((d, t))).collect();
        let mut by_end: Vec<&Jump> = jumps.iter().filter(|j| in_bounds(j.from.0, j.from.1)).collect();
        by_end.sort_unstable_by_key(|j| j.to);
        while let Some(Reverse((dist, tile))) = todo.pop() {
            if in_bounds(tile.0, tile.1) {
                let i = index(tile.0, tile.1);
                // Settled before (the starts hold 0 from the beginning; a later pop is a stale entry).
                if dist > 0 && grid[i] >= 0 {
                    continue;
                }
                grid[i] = dist;
            }
            let onto = room.path_cost(tile.0, tile.1);
            let next = neighbours(&grid, tile).into_iter().flatten().map(|t| (t, 1 + onto));
            let first = by_end.partition_point(|j| j.to < tile);
            let jumped = by_end[first..].iter().take_while(|j| j.to == tile).map(|j| (j.from, j.cost + onto));
            for ((nx, ny), cost) in next.chain(jumped) {
                let i = index(nx, ny);
                if grid[i] >= 0 || impassible.contains(&(nx, ny)) || dist + cost >= best[i] {
                    continue;
                }
                best[i] = dist + cost;
                todo.push(Reverse((dist + cost, (nx, ny))));
            }
        }
        let mut w = Wavefront { grid, band: Vec::new(), offscreen, jumps: jumps.to_vec() };
        w.place_ladder_stands(room, ladder_only, &toward);
        w
    }

    /// [`Wavefront::compute`] for a [`Room::hud`] room: the play area as there (its steps, path costs and jumps; no
    /// ladder room is a hud room), and the band ([`BAND_ROW`]) by the game's own moves (`Room::band_can_move`): the
    /// play area's top row is reached from the band's last row (Y `$35` down to `$3D`) and its bottom row from the
    /// band's first (`$E5` up to `$DD`); from the play area the band is reached only by a jump (the vertical wrap:
    /// walking, its screen edges change the room). Off the band's W and E edges its exit starts (columns -1 and 32),
    /// reached from X `$00` and `$F0`; X `$F8` walks E onto X `$00` of the same row.
    fn compute_hud(room: &Room, starts: &[Tile], impassible: &[Tile], jumps: &[Jump]) -> Wavefront {
        let node = |(tc, tr): Tile| -> Option<usize> {
            if in_bounds(tc, tr) {
                return Some(index(tc, tr));
            }
            let k = band_k(tr)?;
            (0..COLS).contains(&tc).then(|| CELLS + band_index(tc, k))
        };
        let ladder_only = &room.steps().ladder_only;
        // The tiles one walk onto `(tx, ty)` starts from.
        let walkers = |(tx, ty): Tile| -> Vec<Tile> {
            let mut from = Vec::new();
            if let Some(k) = band_k(ty) {
                let at = |c: i32, k: i32| (c, band_tile_row(k));
                if tx == COLS {
                    from.push(at(EDGE_COL_E, k));
                } else if tx == -1 {
                    from.push(at(0, k));
                } else {
                    if k > BAND_FIRST && room.band_can_move(tx, k - 1, Direction::S) {
                        from.push(at(tx, k - 1));
                    }
                    if k < BAND_LAST && room.band_can_move(tx, k + 1, Direction::N) {
                        from.push(at(tx, k + 1));
                    }
                    let w = if tx == 0 { COLS - 1 } else { tx - 1 };
                    if w != EDGE_COL_E && room.band_can_move(w, k, Direction::E) {
                        from.push(at(w, k));
                    }
                    if tx + 1 < COLS && room.band_can_move(tx + 1, k, Direction::W) {
                        from.push(at(tx + 1, k));
                    }
                }
                return from;
            }
            let offscreen = !in_bounds(tx, ty);
            for ((dx, dy), direction) in NEIGHBORS {
                let (nx, ny) = (tx + dx, ty + dy);
                if in_bounds(nx, ny)
                    && !ladder_only[index(nx, ny)]
                    && (offscreen || room.can_move(nx, ny, direction))
                {
                    from.push((nx, ny));
                }
            }
            if ty == 0 && room.band_can_move(tx, BAND_LAST, Direction::S) {
                from.push((tx, band_tile_row(BAND_LAST)));
            }
            if ty == ROWS - 2 && room.band_can_move(tx, BAND_FIRST, Direction::N) {
                from.push((tx, band_tile_row(BAND_FIRST)));
            }
            from
        };
        let mut dist = vec![-1i32; CELLS + BAND_CELLS];
        let mut best = vec![i32::MAX; CELLS + BAND_CELLS];
        let mut offscreen = Vec::new();
        for &tile in starts {
            match node(tile) {
                Some(i) => dist[i] = 0,
                None => offscreen.push(tile),
            }
        }
        let mut todo: BinaryHeap<Reverse<(i32, Tile)>> = starts.iter().map(|&t| Reverse((0, t))).collect();
        let mut by_end: Vec<&Jump> = jumps.iter().filter(|j| node(j.from).is_some()).collect();
        by_end.sort_unstable_by_key(|j| j.to);
        while let Some(Reverse((d, tile))) = todo.pop() {
            if let Some(i) = node(tile) {
                if d > 0 && dist[i] >= 0 {
                    continue;
                }
                dist[i] = d;
            }
            let onto = room.path_cost(tile.0, tile.1);
            let walked = walkers(tile).into_iter().map(|t| (t, 1 + onto));
            let first = by_end.partition_point(|j| j.to < tile);
            let jumped = by_end[first..].iter().take_while(|j| j.to == tile).map(|j| (j.from, j.cost + onto));
            for (from, cost) in walked.chain(jumped) {
                let Some(i) = node(from) else { continue };
                if dist[i] >= 0 || impassible.contains(&from) || d + cost >= best[i] {
                    continue;
                }
                best[i] = d + cost;
                todo.push(Reverse((d + cost, from)));
            }
        }
        let band = dist.split_off(CELLS);
        Wavefront { grid: dist, band, offscreen, jumps: jumps.to_vec() }
    }

    /// The distance of a tile Link stands on only on a ladder that leads nowhere ([`Room::ladder_stand`]; the
    /// 2.0.3.0 review, 1x33, Dec 8): never closer than a bank the ladder is laid from. The search used to reach such
    /// a tile through a step sideways off it (1:0x33's (19, 8): E onto the floor column), a step the game never
    /// lets him take on the ladder, so the walking reward paid the step onto the ladder from the bank (2 tiles
    /// closer) and took it back on the way off, and the floor round it took the shortcut too. Now the search steps
    /// off none of them (`ladder_only`: [`ladder_only_tiles`]), and afterwards:
    /// - a tile of a target's ladder, between it and one of its banks (`toward`, from [`Wavefront::compute`]'s seeds:
    ///   an item or a monster over the water), gets the steps to it, so the walk goes on out to it;
    /// - every other gets the most of its banks' distances plus the steps from each ([`ladder_banks`]), as which bank
    ///   he came from is not the tile's to know, and then at least one more than the tile before it on each line out
    ///   from a bank (repeated until nothing changes: lines cross), so the farther end of a ladder is never closer
    ///   than its near end.
    ///
    /// A target's own tile keeps its 0, and a tile a skip starts from keeps the distance the search gave it through
    /// the skip (4:0x21's island: onto the ladder, then the ladder clip); one the search left unreached (its skips
    /// lead nowhere the targets are) is placed from its banks.
    fn place_ladder_stands(&mut self, room: &Room, ladder_only: &[bool; CELLS], toward: &HashMap<Tile, i32>) {
        if !ladder_only.contains(&true) {
            return;
        }
        let stand = |t: Tile| in_bounds(t.0, t.1) && ladder_only[index(t.0, t.1)];
        let mut placed = Vec::new();
        let mut is_placed = [false; CELLS];
        for tr in 0..ROWS {
            for tc in 0..COLS {
                if !stand((tc, tr)) {
                    continue;
                }
                let d = self.grid[index(tc, tr)];
                if d == 0 || (d > 0 && self.jumps.iter().any(|j| j.from == (tc, tr))) {
                    continue;
                }
                if let Some(&s) = toward.get(&(tc, tr)) {
                    placed.push(((tc, tr), s));
                    continue;
                }
                let banks = ladder_banks(room, (tc, tr));
                if let Some(d) = banks.filter_map(|(b, steps)| self.get(b).map(|d| d + steps)).max() {
                    placed.push(((tc, tr), d));
                }
            }
        }
        for &((tc, tr), d) in &placed {
            self.grid[index(tc, tr)] = d;
            is_placed[index(tc, tr)] = true;
        }
        // Out from each bank along a ladder's line: the second tile no closer than the first plus a step.
        for _ in 0..placed.len().max(1) {
            let mut raised = false;
            for &(first, _) in &placed {
                if toward.contains_key(&first) {
                    continue;
                }
                for ((dx, dy), _) in NEIGHBORS {
                    let (bank, second) = ((first.0 - dx, first.1 - dy), (first.0 + dx, first.1 + dy));
                    let from_bank = in_bounds(bank.0, bank.1) && !stand(bank) && room.feet_on_floor(bank.0, bank.1);
                    let on_line = in_bounds(second.0, second.1) && is_placed[index(second.0, second.1)];
                    if !from_bank || !on_line || toward.contains_key(&second) {
                        continue;
                    }
                    let (a, b) = (index(first.0, first.1), index(second.0, second.1));
                    if self.grid[a] >= 0 && self.grid[b] <= self.grid[a] {
                        self.grid[b] = self.grid[a] + 1;
                        raised = true;
                    }
                }
            }
            if !raised {
                break;
            }
        }
    }

    /// The jumps that start on `tile` (skips the search knows; none without clips).
    pub fn jumps_from(&self, tile: Tile) -> impl Iterator<Item = &Jump> {
        self.jumps.iter().filter(move |j| j.from == tile)
    }

    /// A wavefront from explicit distances (tests, synthetic objectives).
    pub fn from_distances(distances: impl IntoIterator<Item = (Tile, i32)>) -> Wavefront {
        let mut w = Wavefront {
            grid: vec![-1; CELLS],
            band: Vec::new(),
            offscreen: Vec::new(),
            jumps: Vec::new(),
        };
        for ((x, y), d) in distances {
            if in_bounds(x, y) {
                w.grid[index(x, y)] = d;
            } else if d == 0 {
                w.offscreen.push((x, y));
            }
        }
        w
    }

    /// Distance of `tile`, None when unreachable (`Wavefront.get`).
    pub fn get(&self, tile: Tile) -> Option<i32> {
        if let Some(k) = band_k(tile.1).filter(|_| !self.band.is_empty() && (0..COLS).contains(&tile.0)) {
            let v = self.band[band_index(tile.0, k)];
            return (v >= 0).then_some(v);
        }
        if in_bounds(tile.0, tile.1) {
            let v = self.grid[index(tile.0, tile.1)];
            (v >= 0).then_some(v)
        } else {
            self.offscreen.contains(&tile).then_some(0)
        }
    }

    /// The tile a walk from `tile` heading `direction` arrives on, as the search counts it: the neighbour, but from a
    /// band tile ([`BAND_ROW`], a [`Room::hud`] room's wavefront) the band's own geometry: up from its first row onto
    /// the play area's bottom row (Y `$E5` to `$DD`), down from its last onto the top row (`$35` to `$3D`), E from X
    /// `$F0` and W from `$00` off the edge (the exit starts), E from `$F8` onto `$00`.
    pub fn step(&self, (tc, tr): Tile, direction: Direction) -> Tile {
        if let Some(k) = band_k(tr).filter(|_| !self.band.is_empty()) {
            return match direction {
                Direction::N if k == BAND_FIRST => (tc, ROWS - 2),
                Direction::N => (tc, tr - 1),
                Direction::S if k == BAND_LAST => (tc, 0),
                Direction::S => (tc, tr + 1),
                Direction::E if tc == EDGE_COL_E => (COLS, tr),
                Direction::E if tc == COLS - 1 => (0, tr),
                Direction::E => (tc + 1, tr),
                Direction::W => (tc - 1, tr),
                _ => (tc, tr),
            };
        }
        let (dx, dy) = offset(direction);
        (tc + dx, tr + dy)
    }

    /// Distance of `tile`, 1000 when unreachable (`Wavefront[tile]`).
    pub fn distance(&self, tile: Tile) -> i32 {
        self.get(tile).unwrap_or(1000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLOOR: u8 = 0x74;

    /// A floor-only 4:0x30 with water on `water` tiles (column, row).
    fn room(water: impl IntoIterator<Item = Tile>, ladder: bool) -> Room {
        let mut tiles = [FLOOR; CELLS];
        for (c, r) in water {
            tiles[index(c, r)] = WATER_TILE;
        }
        Room::new(MapLocation::new(4, 0x30, false), &tiles, ladder)
    }

    fn rows(rows: std::ops::Range<i32>) -> Vec<Tile> {
        (0..COLS).flat_map(|c| rows.clone().map(move |r| (c, r))).collect()
    }

    /// One square of water from wall to wall (0x30's row 2): crossed N with the ladder, a wall without it; on the
    /// ladder Link can't turn.
    #[test]
    fn the_ladder_crosses_a_water_row_one_square_tall() {
        let (with, without) = (room(rows(8..10), true), room(rows(8..10), false));
        assert!(with.can_move(15, 9, Direction::N) && with.can_move(15, 8, Direction::N));
        assert!(!without.can_move(15, 9, Direction::N));
        assert!(!with.can_move(15, 8, Direction::E) && !with.can_move(15, 8, Direction::W));
        let north = with.wavefront(&[Target::Tile((15, 2))], &[], &[], false);
        assert!(north.get((15, 14)).is_some());
        assert!(without.wavefront(&[Target::Tile((15, 2))], &[], &[], false).get((15, 14)).is_none());
        // Pixel moves: Link stops at Y = $85 without the ladder, goes on with it (level-4.md).
        assert!(!without.can_link_move_from(0x78, 0x85, Direction::N));
        assert!(with.can_link_move_from(0x78, 0x85, Direction::N) && with.can_link_move_from(0x78, 0x7D, Direction::N));
        // On the ladder (feet over the water at Y = $7D) Link can't turn.
        assert!(!with.can_link_move_from(0x78, 0x7D, Direction::E) && !with.can_link_move_from(0x78, 0x7D, Direction::W));
    }

    /// Two squares of water: the ladder can't cross it (0x21's island).
    #[test]
    fn the_ladder_does_not_cross_two_squares() {
        let wide = room(rows(8..12), true);
        assert!((8..12).all(|r| !wide.can_move(15, r, Direction::N)));
        assert!(wide.wavefront(&[Target::Tile((15, 2))], &[], &[], false).get((15, 16)).is_none());
    }

    /// A single water square in the floor (0x31's door line): crossed E and W with the ladder, not without.
    #[test]
    fn the_ladder_crosses_a_single_square_sideways() {
        let square = [(10, 9), (11, 9), (10, 10), (11, 10)];
        let (with, without) = (room(square, true), room(square, false));
        assert!(with.can_move(8, 8, Direction::E) && with.can_move(12, 8, Direction::W));
        assert!(!without.can_move(8, 8, Direction::E) && !without.can_move(12, 8, Direction::W));
        // Overworld rooms and cellars keep water a wall.
        let mut tiles = [FLOOR; CELLS];
        square.iter().for_each(|&(c, r)| tiles[index(c, r)] = WATER_TILE);
        assert!(!Room::new(MapLocation::new(4, 0x60, true), &tiles, true).can_move(8, 8, Direction::E));
    }

    /// 1:0x33's half-water column (the 2.0.3.0 review, Dec 8): water on column 19 from row 8 down, floor beside it on
    /// column 20, the target down column 20. Link on a ladder laid S from the bank (19, 6) has his feet over the
    /// water at (19, 7) and (19, 8); before, the search stepped E off them, a step the game never lets him take, and
    /// (19, 8) came out 2 closer than the bank (the walking reward paid the step onto the ladder). Now neither is
    /// closer than the bank, the floor keeps its distances, nothing changes without the ladder, and a target on the
    /// ladder's tile (an item over the water) is reached from its banks, down the ladder. A skip that starts on the
    /// ladder and ends where no way leads on changes nothing either.
    #[test]
    fn a_ladder_that_leads_nowhere_is_no_closer_than_its_bank() {
        let water: Vec<Tile> = (8..ROWS).map(|r| (19, r)).collect();
        let with = room(water.clone(), true);
        let down = with.wavefront(&[Target::Tile((20, 15))], &[], &[], false);
        let at = |t: Tile| down.get(t).unwrap();
        assert!(with.ladder_stand(19, 7) && with.ladder_stand(19, 8) && !with.ladder_stand(19, 6));
        let label = format!("bank {}, on the ladder {} and {}", at((19, 6)), at((19, 7)), at((19, 8)));
        assert!(at((19, 7)) > at((19, 6)) && at((19, 8)) > at((19, 7)), "{label}");
        assert_eq!((at((20, 6)), at((20, 7)), at((19, 6))), (9, 8, 10), "the floor keeps its distances");
        let nowhere = [Jump { from: (19, 8), to: (-1, 8), direction: Direction::W, cost: 3 }];
        let skip = Wavefront::compute(&with, vec![(20, 15)], &[], &nowhere);
        assert_eq!((skip.get((-1, 8)), skip.get((19, 8))), (None, down.get((19, 8))), "a skip that leads nowhere");
        let without = room(water, false).wavefront(&[Target::Tile((20, 15))], &[], &[], false);
        assert_eq!(without.get((19, 8)), Some(8), "no ladder held: as before");
        let on_it = with.wavefront(&[Target::Tile((19, 8))], &[], &[], false);
        assert_eq!((on_it.get((19, 8)), on_it.get((20, 8)), on_it.get((19, 6))), (Some(0), Some(1), Some(2)));
        assert_eq!(on_it.get((19, 7)), Some(1), "the ladder's near tile leads on out to the item");
        assert!(on_it.get((20, 2)).is_some(), "the room reaches it");
    }

    /// The far end of a dead-end ladder is never closer than its near end: water on column 19 from row 8 down, a
    /// wall beside its first square at (18, 9) and the target far E. The near tile (19, 7) has a far bank W of it,
    /// (17, 7), which its far tile (19, 8) lacks (the wall keeps (18, 8) off the water and off the floor), so by its
    /// own banks alone the far tile would come out closer.
    #[test]
    fn the_far_end_of_a_dead_end_ladder_is_no_closer_than_its_near_end() {
        let mut tiles = [FLOOR; CELLS];
        (8..ROWS).for_each(|r| tiles[index(19, r)] = WATER_TILE);
        tiles[index(18, 9)] = 0xF6;
        let with = Room::new(MapLocation::new(4, 0x30, false), &tiles, true);
        let east = with.wavefront(&[Target::Tile((30, 12))], &[], &[], false);
        let at = |t: Tile| east.get(t).unwrap();
        assert!(with.ladder_stand(19, 7) && with.ladder_stand(19, 8) && !with.ladder_stand(18, 8));
        assert!(at((17, 7)) + 2 > at((20, 8)) + 1, "the near tile's W bank is the farthest");
        assert!(at((19, 8)) > at((19, 7)) && at((19, 7)) > at((19, 6)), "{} {} {}", at((19, 6)), at((19, 7)), at((19, 8)));
    }

    /// An item over wide water (columns 20-23 on rows 4-17) is reached only by the ladder that reaches it: from the
    /// E bank (24, 10), two tiles out to (22, 10). The ladder laid E from the W bank (18, 10) stops at (20, 10), short
    /// of it, so those tiles count from their own bank and are no closer than it (the fable review, Dec 8).
    #[test]
    fn an_item_over_wide_water_counts_only_its_own_ladder() {
        let mut tiles = [FLOOR; CELLS];
        for c in 20..=23 {
            (4..=17).for_each(|r| tiles[index(c, r)] = WATER_TILE);
        }
        let with = Room::new(MapLocation::new(4, 0x30, false), &tiles, true);
        let item = with.wavefront(&[Target::Tile((22, 10))], &[], &[], false);
        let at = |t: Tile| item.get(t);
        assert_eq!((at((23, 10)), at((24, 10))), (Some(1), Some(2)), "out along the E bank's ladder");
        let bank = at((18, 10)).expect("the W bank, the long way round");
        assert!(at((19, 10)).is_some_and(|d| d > bank) && at((20, 10)).is_some_and(|d| d > bank), "W side: {bank}");
        assert!(at((21, 10)).is_none_or(|d| d > 1), "no ladder reaches (21, 10) from a bank");
    }

    /// Water from column 26 to the E edge (rows 4-17), the way out E off its row 10 (the off-screen tile (32, 10)).
    /// (30, 10), the last tile Link's feet span, is over the water with no bank in a ladder's reach (0x5F's arrival X
    /// `$F0` after the wrap from 0x60): no ladder leads there, so it is no ladder tile for the search, which walks it
    /// from the edge as before the path map. The water between it and the bank's reach is reached from nowhere (the
    /// 2.0.4.0 schema 5 comparison, Dec 9).
    #[test]
    fn a_tile_over_the_water_out_of_every_banks_reach_is_walked() {
        let water = (26..COLS).flat_map(|c| (4..=17).map(move |r| (c, r)));
        let with = room(water, true);
        assert!(with.ladder_stand(30, 10) && with.ladder_banks((30, 10)).next().is_none());
        let out = with.wavefront(&[Target::Tile((32, 10))], &[], &[], false);
        assert_eq!((out.get((31, 10)), out.get((30, 10))), (Some(1), Some(2)), "walked from the edge");
        assert!((27..=29).all(|c| out.get((c, 10)).is_none()), "reached from nowhere");
    }

    /// `path_costs`: a step onto a costed tile counts 1 + cost.  Straight N from (15, 16) to (15, 2) is 14 steps; a
    /// band of cost 1 on columns 15-16, rows 6-15 makes the way one column W (2 steps longer) cheaper, and every tile
    /// keeps a distance (Link standing in the band included).
    #[test]
    fn path_costs_turn_the_way_round_a_band() {
        let open = room([], false);
        let band = [crate::game_map::PathCost { cols: (15, 16), rows: (6, 15), cost: 1 }];
        let costed = room([], false).with_path_costs(&band);
        let north = [Target::Tile((15, 2))];
        let (plain, round) = (open.wavefront(&north, &[], &[], false), costed.wavefront(&north, &[], &[], false));
        assert_eq!(plain.get((15, 16)), Some(14));
        assert_eq!(round.get((15, 16)), Some(16), "W, up column 14, back E");
        assert_eq!(round.get((14, 15)), Some(14));
        assert_eq!(round.get((15, 10)), Some(10), "in the band: W onto column 14, then up");
        assert_eq!((costed.path_cost(15, 6), costed.path_cost(15, 5), costed.path_cost(14, 10)), (1, 0, 0));
        let twice = room([], false).with_path_costs(&[band[0], band[0]]);
        assert_eq!(twice.path_cost(16, 15), 2, "overlapping rectangles add up");
        // `step_wavefront` counts plain steps (`GameView::monster_beyond_walk`): the band is no detour there.
        assert_eq!(costed.step_wavefront(&north).get((15, 16)), Some(14), "plain steps, straight up the band");
    }

    #[test]
    fn a_search_asked_again_is_the_kept_one_and_any_other_is_not() {
        let room = room(rows(7..9), true);
        let (north, south) = ([Target::Tile((15, 2))], [Target::Tile((15, 18))]);
        let first = room.wavefront(&north, &[], &[], false);
        assert!(Arc::ptr_eq(&first, &room.wavefront(&north, &[], &[], false)), "asked again");
        let others = [
            room.wavefront(&south, &[], &[], false),
            room.wavefront(&north, &[(10, 10)], &[], false),
            room.wavefront(&north, &[], &[Direction::N], false),
            room.wavefront(&north, &[], &[], Skips::Clips),
            room.wavefront(&north, &[], &[], Skips::Ways),
        ];
        assert!(others.iter().all(|w| !Arc::ptr_eq(&first, w)));
        assert_eq!(others[0].get((15, 18)), Some(0));
        assert_eq!(others[1].get((10, 10)), None);
        // Asked for in between, the first outlives the ones asked for once.
        for x in 4..4 + SEARCHES_KEPT as i32 {
            room.wavefront(&[Target::Tile((x, 4))], &[], &[], false);
            assert!(Arc::ptr_eq(&first, &room.wavefront(&north, &[], &[], false)), "{x}");
        }
        // Not asked for, it goes, and comes out the same when it is searched again.
        for x in 4..4 + SEARCHES_KEPT as i32 {
            room.wavefront(&[Target::Tile((x, 5))], &[], &[], false);
        }
        let again = room.wavefront(&north, &[], &[], false);
        assert!(!Arc::ptr_eq(&first, &again) && first == again);
    }

    #[test]
    fn plain_steps_and_priced_ones_are_kept_apart() {
        let priced = crate::game_map::PathCost { cols: (14, 17), rows: (8, 12), cost: 5 };
        let room = room([], false).with_path_costs(&[priced]);
        let north = [Target::Tile((15, 4))];
        for _ in 0..2 {
            assert_eq!(room.step_wavefront(&north).get((15, 16)), Some(12));
            assert!(room.wavefront(&north, &[], &[], false).get((15, 16)) > Some(12));
        }
    }

    #[test]
    fn a_changed_copy_of_a_searched_room_is_searched_as_it_is() {
        let north = [Target::Tile((15, 4))];
        let open = room([], false);
        let walk = open.wavefront(&north, &[], &[], Skips::Ways);
        let mut walled = open.clone();
        for c in 0..COLS {
            walled.tiles[index(c, 7)] = 0xD8;
        }
        assert_eq!(walk.get((15, 16)), Some(12));
        assert_eq!(walled.wavefront(&north, &[], &[], Skips::Ways).get((15, 16)), None);
    }

    /// Round 26: 0x42's drained pond. The pond's water ($90/$95) blocks Link until the game raises its walkable limit
    /// to `$99` (asm:FluteSecret_CuePondPaletteRow); the room model follows the game's limit when it is above the
    /// overworld default and ignores a lower one (every start state holds `$89`) and the underworld's.
    #[test]
    fn a_raised_walkable_limit_opens_the_drained_pond() {
        let mut tiles = [0x24u8; CELLS];
        for r in 8..=13 {
            tiles[index(12, r)] = 0x90;
            tiles[index(13, r)] = 0x95;
        }
        let pond = Room::new(MapLocation::new(0, 0x42, false), &tiles, false);
        assert!(!pond.is_tile_walkable(12, 10) && !pond.can_move(12, 13, Direction::N));
        let drained = pond.clone().with_first_unwalkable(0x99);
        assert!(drained.is_tile_walkable(12, 10) && drained.can_move(12, 13, Direction::N));
        assert_eq!(drained.threshold(), 0x99);
        assert_eq!(pond.clone().with_first_unwalkable(0x89).threshold(), OW_FIRST_UNWALKABLE);
        assert_eq!(pond.with_first_unwalkable(0).threshold(), OW_FIRST_UNWALKABLE);
        let floor = room([], false).with_first_unwalkable(0x99);
        assert_eq!(floor.threshold(), UW_FIRST_UNWALKABLE, "the underworld keeps its own");
    }

    /// Round 26 (7:0x69, also 4:0x21 and 4:0x11): an opened N bomb hole's rim is an unwalkable tile ($8C/$8D at the
    /// door position), yet the game lets Link through by the door's type. Given as open, the hole is an exit the path
    /// search reaches; without it the N side is a wall; a door already walkable is not touched.
    #[test]
    fn an_opened_bomb_hole_is_a_doorway() {
        let mut tiles = [FLOOR; CELLS];
        for c in 0..COLS {
            for r in 0..4 {
                tiles[index(c, r)] = 0xF6;
            }
        }
        tiles[index(15, 2)] = 0x8C;
        tiles[index(16, 2)] = 0x8D;
        tiles[index(15, 3)] = 0x24;
        tiles[index(16, 3)] = 0x24;
        let shut = Room::new(MapLocation::new(7, 0x69, false), &tiles, false);
        assert!(!shut.exits.contains(Direction::N));
        assert!(shut.wavefront(&[Target::Dir(Direction::N)], &[], &[], false).get((15, 10)).is_none());
        let open = shut.with_open_doorways(&[Direction::N]);
        assert_eq!(open.exits.get(Direction::N), Some(&[(15, 0)][..]));
        assert!(open.wavefront(&[Target::Dir(Direction::N)], &[], &[], false).get((15, 10)).is_some());
        let floor = room([], false);
        let before = floor.exits.get(Direction::N).map(<[Tile]>::to_vec);
        assert_eq!(floor.with_open_doorways(&[Direction::N]).exits.get(Direction::N).map(<[Tile]>::to_vec), before);
    }

    /// M28 (0:0x4c's E edge, row 9: $DD beside the override $DF): the game reads the larger tile value, so Link steps S
    /// through the pair; the wavefront's step and the mask's agree there (one rule), and the wavefront reaches his tile
    /// above it. A pair of two walls stops both.
    #[test]
    fn the_wavefront_and_the_mask_share_the_vertical_rule() {
        let mut tiles = [0x24u8; CELLS];
        (tiles[index(10, 9)], tiles[index(11, 9)]) = (0xDD, 0xDF);
        (tiles[index(20, 9)], tiles[index(21, 9)]) = (0xDD, 0xDD);
        let ow = Room::new(MapLocation::new(0, 0x4c, false), &tiles, false);
        let (px, py) = (10 * 8, 9 * 8 + 45);                       // the S hotspot row 9
        assert!(ow.can_link_move_from(px, py, Direction::S));
        assert!(ow.can_move(10, 7, Direction::S) && ow.can_move(10, 9, Direction::N));
        assert!(!ow.can_link_move_from(20 * 8, py, Direction::S) && !ow.can_move(20, 7, Direction::S));
        let south = ow.wavefront(&[Target::Tile((10, 14))], &[], &[], false);
        assert_eq!(south.get((10, 7)), Some(7));
    }

    /// The larger tile value decides whichever side the override is on: $DF left of $DD passes as $DD left of $DF does.
    #[test]
    fn the_vertical_rule_reads_the_pair_either_way_round() {
        let mut tiles = [0x24u8; CELLS];
        (tiles[index(10, 9)], tiles[index(11, 9)]) = (0xDF, 0xDD);
        let ow = Room::new(MapLocation::new(0, 0x4c, false), &tiles, false);
        assert!(ow.can_link_move_from(10 * 8, 9 * 8 + 45, Direction::S));
        assert!(ow.can_move(10, 7, Direction::S) && ow.can_move(10, 9, Direction::N));
        assert_eq!(ow.wavefront(&[Target::Tile((10, 14))], &[], &[], false).get((10, 7)), Some(7));
    }

    /// The one place the shared rule is narrower than the wavefront's old one (both tiles passable on their own): in a
    /// ladder room with the ladder, the override $8D beside a ladder-crossing water tile $8E reads as the larger value,
    /// water, so neither the mask nor the wavefront steps S through the pair; the crossing beside plain ground does. No
    /// room's ROM layout has the pair (scanned Dec 7); this pins that the mask and the wavefront agree on it.
    #[test]
    fn an_override_beside_ladder_water_reads_as_the_water() {
        let mut tiles = [0x24u8; CELLS];
        (tiles[index(11, 9)], tiles[index(11, 10)]) = (0x8E, 0x8E);
        tiles[index(10, 9)] = 0x8D;
        let ow = Room::new(MapLocation::new(0, 0x17, false), &tiles, true);
        assert_eq!(ow.ladder_axes[index(11, 9)], LADDER_V);
        let py = 9 * 8 + 45;
        assert!(!ow.can_link_move_from(10 * 8, py, Direction::S) && !ow.can_move(10, 7, Direction::S));
        assert!(ow.can_link_move_from(11 * 8, py, Direction::S) && ow.can_move(11, 7, Direction::S));
    }

    /// A doorway corridor passes the vertical rule on either tile, so the wall column beside an open S doorway steps S
    /// on the wavefront; it was reached sideways before, and its distance stays the door column's plus one.
    #[test]
    fn the_wall_beside_a_doorway_steps_down_without_moving_a_distance() {
        let mut tiles = [FLOOR; CELLS];
        for c in 0..COLS {
            for r in 18..ROWS {
                if c != 15 && c != 16 {
                    tiles[index(c, r)] = 0xF6;
                }
            }
        }
        let uw = Room::new(MapLocation::new(4, 0x30, false), &tiles, false);
        assert!(uw.corridor[index(15, 18)] && !uw.corridor[index(14, 18)]);
        assert!(uw.can_move(14, 16, Direction::S) && uw.can_link_move_from(14 * 8, 18 * 8 + 45, Direction::S));
        let south = uw.wavefront(&[Target::Tile((15, 20))], &[], &[], false);
        assert_eq!(south.get((15, 16)), Some(4));
        assert_eq!(south.get((14, 16)), Some(5));
    }

    const OPEN_OW: u8 = 0x26;
    const TREE: u8 = 0xC4;

    /// An overworld room (0x6b's location) of open ground with trees on `trees`.
    fn ow_room(trees: impl IntoIterator<Item = Tile>, hud: bool) -> Room {
        let mut tiles = [OPEN_OW; CELLS];
        for (c, r) in trees {
            tiles[index(c, r)] = TREE;
        }
        Room::new(MapLocation::new(0, 0x6b, false), &tiles, false).with_hud(hud)
    }

    /// The game's lookup over the status bar (asm:Tile_GetAtObjOffset): at Y `$2D` a step E from X `$20` reads row 9
    /// of the column after X + `$10`'s (column 7), a step N reads row 8 of columns 5 and 6; from X `$F8` a vertical
    /// read falls past the tile map onto the palette bytes (walkable), from `$F0` its first column is the map's last.
    #[test]
    fn the_games_lookup_reads_the_next_column_over_the_status_bar() {
        assert!(ow_room([], true).game_walkable(0x20, 0x2D, Direction::E));
        assert!(!ow_room([(7, 9)], true).game_walkable(0x20, 0x2D, Direction::E));
        assert!(ow_room([(6, 9)], true).game_walkable(0x20, 0x2D, Direction::E));
        assert!(!ow_room([(6, 8)], true).game_walkable(0x20, 0x2D, Direction::N));
        assert!(!ow_room([(5, 8)], true).game_walkable(0x20, 0x2D, Direction::N));
        assert!(ow_room([(4, 8)], true).game_walkable(0x20, 0x2D, Direction::N));
        // Down from Y $2D and $35 reads the map's top rows in his own columns: the edge of the band.
        assert!(!ow_room([(4, 0)], true).game_walkable(0x20, 0x2D, Direction::S));
        assert!(!ow_room([(5, 1)], true).game_walkable(0x20, 0x35, Direction::S));
        let all: Vec<Tile> = (0..COLS).flat_map(|c| (0..ROWS).map(move |r| (c, r))).collect();
        let solid = ow_room(all, true);
        assert!(solid.game_walkable(0xF8, 0x2D, Direction::N) && solid.game_walkable(0xF8, 0x2D, Direction::E));
        assert!(!solid.game_walkable(0xF0, 0x2D, Direction::N));
        // The room model's own Link test defers to it past the bounds of a `hud` room only.
        assert!(!ow_room([(7, 9)], true).can_link_move_from(0x20, 0x2D, Direction::E));
        assert!(ow_room([(7, 9)], false).can_link_move_from(0x20, 0x2D, Direction::E));
    }

    /// The band in the path search: only in a `hud` room; there no walk leads into it from the play area (its edges
    /// change the room), so every play-area distance is the plain room's; from it the play area is reached down its
    /// last row and up its first, and the W and E edges are exits ([`band_exit_starts`]). `Wavefront::step` follows
    /// that geometry; `tile_steps` counts round the band.
    #[test]
    fn the_band_is_searched_only_in_a_hud_room_and_leaves_the_play_area_alone() {
        let trees = [(10, 4), (11, 4), (10, 5), (11, 5)];
        let (plain, hud) = (ow_room(trees, false), ow_room(trees, true));
        let east = [Target::Dir(Direction::E)];
        let (p, h) = (plain.wavefront(&east, &[], &[], false), hud.wavefront(&east, &[], &[], false));
        for c in 0..COLS {
            for r in 0..ROWS {
                assert_eq!(p.get((c, r)), h.get((c, r)), "({c}, {r})");
            }
        }
        let link = hud.link_tile(0xB8, 0x2D);
        assert_eq!(link, (23, BAND_ROW + 30));
        assert_eq!(plain.link_tile(0xB8, 0x2D), crate::enums::Position::new(0xB8, 0x2D).tile());
        assert_eq!(p.get(link), None);
        // E along the band: 7 steps to X $F0, one off the edge.
        assert_eq!(h.get(link), Some(8));
        assert_eq!(h.get((30, BAND_ROW + 30)), Some(1));
        assert_eq!(h.step((30, BAND_ROW + 30), Direction::E), (COLS, BAND_ROW + 30));
        assert_eq!(h.step((31, BAND_ROW + 30), Direction::E), (0, BAND_ROW + 30));
        assert_eq!(h.step((0, BAND_ROW + 30), Direction::W), (-1, BAND_ROW + 30));
        assert_eq!(h.step((5, BAND_ROW + 31), Direction::S), (5, 0));
        assert_eq!(h.step((5, BAND_ROW + 21), Direction::N), (5, 20));
        assert_eq!(h.step((5, 0), Direction::N), (5, -1));
        assert_eq!(p.step((5, 0), Direction::N), (5, -1));
        // To a play-area tile: the band reaches it down onto the top row.
        let tile = hud.wavefront(&[Target::Tile((23, 3))], &[], &[], false);
        assert_eq!(tile.get((23, BAND_ROW + 31)), Some(4));
        assert_eq!(tile_steps((23, BAND_ROW + 31), (23, 0)), 1);
        assert_eq!(tile_steps((23, BAND_ROW + 21), (23, 20)), 1);
        assert_eq!(tile_steps((2, 3), (5, 7)), 7);
    }
}

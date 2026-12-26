//! The static room graph (`triforce/game.yaml`) and routes (`triforce/routes.yaml`).
//!
//! Key-aware Dijkstra over (room, keys, collected key rooms) with every shortest path, plus per-route successor
//! tables used to break ties toward the route.  Iteration orders follow the YAML files, as the Python dicts do.

use crate::enums::{Direction, MapLocation, Tile};
use crate::route_items::ItemRule;
use indexmap::IndexMap;
use serde_yaml_ng::Value;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use std::path::Path;
use std::sync::Arc;

pub const LOCKED_COST: i32 = 4;
pub const DEFAULT_ROUTE: &str = "d2first";
/// The exit key a maze room gets for its sequence (`exits['maze']`, destination = [`Maze::destination`]).
pub const MAZE_EXIT: &str = "maze";
/// `MazeStep` ($52F): how many directions of a maze's sequence Link has matched in a row (asm:Maze_CheckStep).
pub const MAZE_STEP: u16 = 0x52F;
/// The exit of a route's last step when the game ends in its room (round 29; 9:0x32, Zelda's: the first frame of
/// game mode [`MODE_END`] is the step's success and the route's end).
pub const END_EXIT: &str = "end";
/// Game mode `$13` (asm:Zelda_Update: Link reached Zelda; the ending plays from here on).
pub const MODE_END: u8 = 0x13;

/// The whirlwind (round 26): a route step `exit: recorder` plays the recorder in its overworld room until the
/// whirlwind carries Link off; the next step, `entry: recorder`, is the room it sets him down in.
pub const RECORDER: &str = "recorder";
/// The rooms the whirlwind sets Link down in, by destination level 1-8 (asm:Whirlwind_PrevRoomIds holds the room W of
/// each; the scroll goes right into it).
pub const WHIRLWIND_LANDINGS: [u8; 8] = [0x37, 0x3c, 0x74, 0x45, 0x0b, 0x22, 0x42, 0x6d];

/// The level (1-8) whose whirlwind sets Link down in `location`, if it is a landing room.
pub fn whirlwind_level(location: MapLocation) -> Option<u8> {
    if location.level != 0 || location.in_cave {
        return None;
    }
    WHIRLWIND_LANDINGS.iter().position(|&r| r == location.value).map(|i| i as u8 + 1)
}

/// The overworld rooms with a raft dock (asm:Room_SetUpTileObjOW puts the dock object, type `$61`, in rooms `$3F` and
/// `$55` only).
pub const DOCK_ROOMS: [u8; 2] = [0x3F, 0x55];

/// The dock warp (round 36, docs/routes/d3first.md "The wrong warps"): a whirlwind carries Link, standing in the water
/// on a dock's row W of it, over the dock's trigger; the raft ride it starts turns him up (asm:Dock_Update: Link's X
/// and Y only), and the scroll goes up instead of right from the whirlwind's stand-in room (asm:Mode7Scroll_Init_Sub0,
/// asm:Room_CalcNext): he is set down in `Whirlwind_PrevRoomIds[level] - $10`, the landing room's W neighbour's N
/// neighbour. Level 5's (`$0A - $10`) is no room: the game reloads the overworld at its start room
/// (asm:Mode_LeaveLevelToOW), no route's landing.
pub fn dock_landing(level: u8) -> Option<u8> {
    let prev = WHIRLWIND_LANDINGS.get(level.checked_sub(1)? as usize)? - 1;
    prev.checked_sub(0x10)
}

/// The level (1-8) whose dock warp sets Link down in `location` ([`dock_landing`]).
pub fn dock_level(location: MapLocation) -> Option<u8> {
    if location.level != 0 || location.in_cave {
        return None;
    }
    (1..=8).find(|&level| dock_landing(level) == Some(location.value))
}

/// Whether `location` is an overworld room with a raft dock ([`DOCK_ROOMS`]).
pub fn is_dock_room(location: MapLocation) -> bool {
    location.level == 0 && !location.in_cave && DOCK_ROOMS.contains(&location.value)
}

/// An overworld secret over a room's stairs that a route step opens without a bomb (game.yaml `entrance:` with
/// `how: armos`, `how: recorder`, `how: push` or `how: burn` and its `tile`; a rock wall is `bomb_secret`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Secret {
    /// The room's secret Armos statue (asm:Spawn_CheckTouchedArmosOrGravestone): Link pressing into it from a side
    /// wakes it, and its square becomes the stairs when the Armos has faded in (`$3F` frames; not saved). `Tile` is
    /// the statue's top-left tile.
    Armos(Tile),
    /// The pond the recorder drains (asm:FluteSecret_Update, Q1 room 0x42): the stairs appear on `Tile` 81-88
    /// frames after the tune's freeze (B+232); the pond fills again on every visit, whatever room flag `$80` says
    /// (Walks26, Nov 16), so every visit plays it again.
    Recorder(Tile),
    /// The pushed gravestone of Q1 room 0x21 (round 27; tile object `$65` in slot `$0B`, the magic sword's cave):
    /// `Tile` is the stone's top-left tile, where the stairs show once it has slid a square (32 frames from the first
    /// frame Link presses into it on its column; walked, docs/routes/d6-walks.md §2). The route pushes it from below
    /// (Link's tile two rows under it, MOVE N: [`crate::GameView::is_secret_push_direction`]) and Link stops on the
    /// stairs square: pressing on into the moved stone releases a flying Ghini. The stairs last until the room is
    /// left (the stone is back on every entry, whatever room flag `$20` says).
    Push(Tile),
    /// A tree the candle burns (round 28; Q1 room 0x6d, Dungeon 8's stairs): `Tile` is the tree's top-left tile (2x2
    /// tiles, tile object `$64`), where the stairs show 92 frames after the candle's B. The fire comes to rest `$20`
    /// pixels ahead of Link and burns the tree when it rests within `$10` pixels of it: facing W from X tree +
    /// `$18`..`$2F`, facing E from X tree − `$28`..`$11`, on the tree's row (walked, docs/routes/d8-walks.md §1.3:
    /// 24 of 24 X each), and (round 29; 0x47's tree, the heart container's cave) facing S from the tree's column
    /// (X within 8 pixels of it) one or two squares above it (walked, docs/routes/d9-walks.md §1.3: X `$A8`-`$B8` on
    /// Y `$8D` and `$9D`; [`crate::GameView::burn_facings`]). The room flag keeps the stairs on later visits.
    Burn(Tile),
    /// A rock Link pushes with the power bracelet (`crate::rocks`; one of the four shortcut rooms, the 100% route's
    /// 0x23): `Tile` is where the shortcut cave's stairs show once it has slid, not the rock's own square.
    Rock(Tile),
}

impl Secret {
    pub fn tile(self) -> Tile {
        match self {
            Secret::Armos(t) | Secret::Recorder(t) | Secret::Push(t) | Secret::Burn(t) | Secret::Rock(t) => t,
        }
    }
}

/// An overworld maze room (asm:Maze_CheckStep, asm:Maze_LostWoodsDirs / asm:Maze_LostHillsDirs).  Leaving through
/// `free` leaves normally at any step.  Leaving through the sequence's next direction advances `MazeStep` and brings
/// Link back into the room, except on the sequence's last direction, which leads to `destination`.  Any other
/// direction resets `MazeStep` to 0 and brings Link back.  `Maze_CheckStep` resets `MazeStep` whenever Link leaves
/// any other overworld room, so he always enters a maze at step 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Maze {
    pub room: MapLocation,
    pub sequence: &'static [Direction],
    pub destination: MapLocation,
    pub free: Direction,
}

/// The two mazes; they never change, so they live in code (game.yaml's `maze:` blocks must agree, checked at load).
pub const MAZES: [Maze; 2] = [
    // The mountain (Lost Hills): four Ns in a row from inside 0x1b reach 0x0b; W leaves to 0x1a.
    Maze {
        room: MapLocation::new(0, 0x1b, false),
        sequence: &[Direction::N, Direction::N, Direction::N, Direction::N],
        destination: MapLocation::new(0, 0x0b, false),
        free: Direction::W,
    },
    // The Lost Woods: N, W, S, W from inside 0x61 reach 0x60 on the last W; E leaves to 0x62.
    Maze {
        room: MapLocation::new(0, 0x61, false),
        sequence: &[Direction::N, Direction::W, Direction::S, Direction::W],
        destination: MapLocation::new(0, 0x60, false),
        free: Direction::E,
    },
];

impl Maze {
    /// The maze of `location`, if it is one.
    pub fn at(location: MapLocation) -> Option<&'static Maze> {
        MAZES.iter().find(|m| m.room == location)
    }

    /// The direction that advances the sequence at `step` (`MazeStep`); a step past the end counts as 0.
    pub fn next_direction(&self, step: u8) -> Direction {
        self.sequence
            .get(step as usize)
            .copied()
            .unwrap_or(self.sequence[0])
    }

    /// Where leaving through `direction` at `step` takes Link and the `MazeStep` after it (asm:Maze_CheckStep): the
    /// destination on the sequence's last direction, the room's real neighbour through `free` (step kept), else
    /// back into the maze (step + 1 on a match, 0 otherwise).
    pub fn leave(&self, direction: Direction, step: u8) -> (MapLocation, u8) {
        let step = if (step as usize) < self.sequence.len() { step } else { 0 };
        if direction == self.next_direction(step) {
            if step as usize + 1 == self.sequence.len() {
                return (self.destination, step);
            }
            return (self.room, step + 1);
        }
        if direction == self.free {
            let (dx, dy): (i32, i32) = match direction {
                Direction::E => (1, 0),
                Direction::W => (-1, 0),
                Direction::S => (0, 1),
                _ => (0, -1),
            };
            let value = self.room.value as i32 + dx + 16 * dy;
            return (MapLocation::new(0, value as u8, false), step);
        }
        (self.room, 0)
    }
}

/// Bundled `triforce/game.yaml`.
pub const GAME_YAML: &str = include_str!("../../../triforce/game.yaml");
/// Bundled `triforce/routes.yaml`.
pub const ROUTES_YAML: &str = include_str!("../../../triforce/routes.yaml");

#[derive(Debug)]
pub struct MapError(pub String);

impl std::fmt::Display for MapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MapError {}

fn err<T>(msg: impl Into<String>) -> Result<T, MapError> {
    Err(MapError(msg.into()))
}

/// An exit to another room; `span` limits the edge tiles the route may leave through.
#[derive(Clone, Debug, PartialEq)]
pub struct RoomExit {
    pub direction: String,
    pub destination: MapLocation,
    pub locked: bool,
    pub span: Option<(i32, i32)>,
    /// Through a bombable wall (the room's `bomb_walls`): path searches pass it only in a `requires_bombs` room
    /// (where Link may bomb) or once it is open (`opened_doors`).
    pub bomb_wall: bool,
    /// A raft crossing (game.yaml `raft_exits`: the docks of 0x55 and 0x3f sail N, the piers of 0x45 and 0x2f back
    /// S).  Path searches pass it only once it is in `opened_doors` (the objective puts it there while Link holds
    /// the raft); a route step may leave through it.
    pub raft: bool,
    /// `dock: [col, row]` of a raft exit: the tile Link stands on to sail (asm:Dock_Update: the dock's column at
    /// y = $7D).  None for a pier, which is left by walking off the room's edge.
    pub dock: Option<Tile>,
    /// `wrap: true` (an overworld W exit whose edge is solid on every row, with a `span`): left only by `CLIP E`'s
    /// wrap exit (`crate::clips::SkipKind::WrapExit`: the E screen wrap lands Link at X `$00` inside the solid left
    /// edge, Left there changes the room), and only on the `span` rows, the ones whose arrival in the room to the W
    /// lets Link walk on (round 22: 0x75 into 0x74). The room-to-room search never takes it; a route step may.
    pub wrap: bool,
    /// `wrap_in: [lo, hi]` (round 24; an overworld W or E exit): the side of the room this exit is on is reached
    /// from the other side only by the screen wrap toward it, on Link's tile rows `lo..=hi` (0x55's W third, cut off
    /// by the river: `CLIP E` from the dock side on rows Y `$85`/`$8D`, then W). The path search knows that wrap as a
    /// jump with clips (`crate::clips::skip_jumps`); the room-to-room search takes the exit as any other.
    pub wrap_in: Option<(i32, i32)>,
    /// `wrap_way: [lo, hi]` (the owner, Dec 25: 0x1e W -> E on `d3first`; an overworld W or E exit): the way to this
    /// exit is the screen wrap toward its side on Link's tile rows `lo..=hi`, then the walk along the landing edge to the
    /// `span`'s rows, if it has one. Unlike `wrap_in`'s, the two sides are one part of the room, walkable without it.
    /// Read only for a specialist with `clips: {wrap_ways: true}` ([`crate::objectives::Objective::wrap_ways`]): the
    /// wrap is then a jump of the path search (`crate::room::Skips::Ways`), offered though it lands outside the `span`
    /// (`crate::objectives::wraps_into_wrong_exits`), and the exit is judged by the row Link comes out on
    /// (`crate::objectives::exit_taken_is_correct`).
    pub wrap_way: Option<(i32, i32)>,
    /// `shutter: true` (a dungeon door): this side of the doorway is a shutter (door type 7), shut on entry and
    /// opened by the room's `trigger`.  For display (`zelda-map.py`); nothing plays by it.
    pub shutter: bool,
    /// `keep_out: true` (round 27; a dungeon doorway): MOVE into this doorway is offered only while the objective
    /// leaves through it (`crate::objectives::doorways_kept_out`), and a MOVE along its lane ends at its mouth
    /// (`crate::Session::set_vetoed_doorways`). For a key door off the route, where one frame of pressing spends a
    /// key (6:0x29 N), and an open doorway into a room that shuts Link in off the route (6:0x28 N: Gleeok; 6:0x2c S).
    pub keep_out: bool,
    /// `never_opens: true` (round 29; a dungeon doorway): this side is a shutter with no trigger, so the room is
    /// entered through it and never left through it (9:0x41 S and 9:0x31 S: 200 frames of pressing from the arrival
    /// spot, the room full and emptied, docs/routes/d9-walks.md §3.2). No path search goes through it.
    pub never_opens: bool,
    /// `hud: true` (an overworld room's W or E exit, in a `hud` room): the route leaves through this side over the
    /// status bar, from the room's out-of-bounds band (`crate::room::BAND_ROW`): the objective's targets are the band's
    /// edge, and only a Link who left from the band took the exit (0x6b E: its play-area E edge leads into 0x6c's W
    /// pocket, which never reaches 0x6c's E side; 0x6c E: its band never reaches its play area's E side).
    pub hud: bool,
}

/// A game.yaml room.
#[derive(Clone, Debug, PartialEq)]
pub struct GameRoom {
    pub location: MapLocation,
    /// `name: Breakfast Room*`: what people call the room.  For display only (`describe`, the viewer's strip).  A
    /// trailing `*` marks a canonical name (the owner's, Nov 24: the Olive Garden, the Breakfast Room, Reverse C; the
    /// official names he gave on Nov 28); a name without it is a working name that may change.
    pub name: Option<String>,
    /// Exits by key ('N', 'S', 'E', 'W', 'cave') in file order; a maze room also gets [`MAZE_EXIT`] last.
    pub exits: IndexMap<String, RoomExit>,
    pub enemies: IndexMap<String, i64>,
    pub treasure: Option<String>,
    pub bomb_walls: Vec<String>,
    pub specialist: Option<String>,
    /// `requires_bombs: true`: the room can't be beaten without a bomb (Dodongo, the 0x2c secret): BOMB is offered
    /// there on demand with an empty bag where the bomb is required to progress (`crate::cheats`).
    pub requires_bombs: bool,
    /// `bomb_weapon: true` (with `requires_bombs`): the bomb is the weapon the room is beaten with (Dodongo's 2:0x0e,
    /// Manhandla's 3:0x4d), not something that opens a way: BOMB is offered on demand there while the boss lives,
    /// whatever the room's bomb walls' state (`crate::cheats::bomb_required`), and the bomb is not bound to a wall
    /// (`crate::cheats::bomb_opens`).  Said in the data because it cannot be told from the walls: Manhandla's room
    /// has a bomb wall, the one Link came in through, and from round 24 to Nov 23 that open wall read as "what the
    /// room is bombed for is done" and the room granted nothing.
    pub bomb_weapon: bool,
    /// `arrow_weapon: true` (2.0.2.0): the room's boss dies only to an arrow (Gohma's 6:0x1c, Ganon's 9:0x42), a
    /// rupee a shot: ARROW is offered on demand there while it lives (`crate::cheats::arrow_required`).
    pub arrow_weapon: bool,
    /// `no_boomerang: true` (2.0.3.0, the owner, Dec 4, Dungeon 7's Wallmaster room 7:0x0d: "red candle is the right
    /// secondary weapon"): BOOMERANG is never offered here (`crate::actions::compute_action_mask`). The boomerang takes
    /// a dropped item it flies over (asm:Drop_ItemTakerObjSlots, slot `$0F`), a fenced clock too
    /// (`crate::game::CLOCK_FENCE`), whatever family or route plays the room.
    pub no_boomerang: bool,
    /// `requires_rupees: N`: the route buys here (a shop's arrows or bait), so Link is topped up to N rupees when
    /// he has fewer (cheated rupees: `crate::cheats`).
    pub requires_rupees: Option<u8>,
    /// `bomb_secret: [col, row]`: the top-left tile of an overworld rock wall hiding the room's cave (2x2 tiles,
    /// asm:RockWall_Update).  A bomb blast there opens the cave; walking into the opening enters it.
    pub bomb_secret: Option<Tile>,
    /// `treasure_tile: [col, row]`: where a cave's treasure lies when it isn't the middle ware (the 0x2c cave offers
    /// a potion on the left and the heart container on the right).
    pub treasure_tile: Option<Tile>,
    /// `push_block: [N, S]`: the room's push block (room attr D bit $40, asm:PushBlock_Update) opens the way to the
    /// room's stairs only when pushed one of these ways (Dungeon 1's 0x22: its west block, N or S; pushed E it
    /// closes the way until the room is re-entered).  The objective sends Link to a push spot while it is pending.
    pub push_block: Vec<Direction>,
    /// `push_block_opens: E`: pushing the room's block (any way) opens this side's shutter (secret trigger 4:
    /// Dungeon 4's 0x12 E into Gleeok's room, Dungeon 3's 0x3b N).  The block moves only once the room is clear.
    pub push_block_opens: Option<Direction>,
    /// The room's maze ([`MAZES`]; game.yaml `maze:` must describe it).
    pub maze: Option<&'static Maze>,
    /// `trigger:` the room's secret trigger (attr F & 7: `kill-all`, `kill-all-item`, `push-block`, ...).  For
    /// display; the game's own state decides what opens.
    pub trigger: Option<String>,
    /// `dark: true` (attr E bit 7): black without a candle; the tiles are the same.  For display.
    pub dark: bool,
    /// `hud: true` (an overworld room; the owner's 100% route, Dec 15): the route plays the room's out-of-bounds band,
    /// past its top or bottom screen bound, reached by the vertical screen wrap (zelda-asm/docs/mechanics.md "The
    /// vertical wrap and the status bar"): the path search walks it, and `CLIP N`/`CLIP S` (the wrap, the block clip
    /// back onto the play area) and the wraps inside it are offered ([`crate::room::Room::with_hud`],
    /// `crate::clips::skip_target`). Only in a route's own entry (`routes:`): no other route's mask or way changes.
    pub hud: bool,
    /// `path_costs: [{cols: [c0, c1], rows: [r0, r1], cost: N}]`: Link-tile rectangles (inclusive) the objective's
    /// path search charges `N` extra tiles a step onto ([`crate::room::Room::with_path_costs`]): a way the route
    /// avoids though it is shorter (Dungeon 5's 0x37: the X `$78` and `$80` columns, so Link crosses at `$70`).
    pub path_costs: Vec<PathCost>,
    /// The room's [`Secret`] (game.yaml `entrance: {how: armos | recorder, tile}`; overworld rooms only).
    pub secret: Option<Secret>,
    /// `requires_pieces: 8` (round 29; 9:0x66): the room's old man opens its shutters only to a Link who holds this
    /// many Triforce pieces (asm:InvTriforce `$FF`); with fewer the room is a dead end with one way out, the way he
    /// came (walked, docs/routes/d9-walks.md §2), so the route is `missed` there
    /// (`crate::objectives::GameCompletion::objectives`).
    pub requires_pieces: Option<u8>,
}

/// One game.yaml `path_costs` rectangle: Link's tile columns and rows (inclusive) and the extra cost of a step onto
/// one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathCost {
    pub cols: (i32, i32),
    pub rows: (i32, i32),
    pub cost: u8,
}

const PATH_COST_KEYS: [&str; 3] = ["cols", "rows", "cost"];

/// A room's `path_costs` list (absent: empty): each rectangle inside the 32 x 22 tile grid, its cost 1 to 255.
fn path_costs(entry: &Value, what: &str) -> Result<Vec<PathCost>, MapError> {
    let Some(list) = get(entry, "path_costs") else {
        return Ok(Vec::new());
    };
    let Some(list) = list.as_sequence() else {
        return err(format!("{what}: path_costs must be a list of {{cols, rows, cost}}"));
    };
    list.iter()
        .map(|v| {
            let what = format!("{what}: path_costs");
            check_keys(v, &PATH_COST_KEYS, &what)?;
            let range = |key: &str, limit: i32| -> Result<(i32, i32), MapError> {
                let (a, b) = pair(get(v, key).ok_or_else(|| MapError(format!("{what}: {key} missing")))?, &what)?;
                if !(0 <= a && a <= b && b < limit) {
                    return err(format!("{what}: {key} [{a}, {b}] is not a range inside 0..{limit}"));
                }
                Ok((a, b))
            };
            let cost = get(v, "cost")
                .and_then(Value::as_u64)
                .and_then(|c| u8::try_from(c).ok())
                .filter(|&c| c > 0)
                .ok_or_else(|| MapError(format!("{what}: cost must be an integer 1 to 255")))?;
            Ok(PathCost { cols: range("cols", 32)?, rows: range("rows", 22)?, cost })
        })
        .collect()
}

/// A `[col, row]` game.yaml tile (absent: None; anything but two integers: an error naming `what`).
fn tile(v: Option<&Value>, what: &str) -> Result<Option<Tile>, MapError> {
    v.map(|v| pair(v, what)).transpose()
}

/// Two integers `[a, b]`.
fn pair(v: &Value, what: &str) -> Result<(i32, i32), MapError> {
    let int = |x: &Value| x.as_i64().and_then(|n| i32::try_from(n).ok());
    match v.as_sequence().map(Vec::as_slice) {
        Some([a, b]) => match (int(a), int(b)) {
            (Some(a), Some(b)) => Ok((a, b)),
            _ => err(format!("{what}: expected two integers, got {v:?}")),
        },
        _ => err(format!("{what}: expected [a, b], got {v:?}")),
    }
}

/// Every key of the mapping `v` is in `allowed` (a typo would otherwise drop a rule silently).
fn check_keys(v: &Value, allowed: &[&str], what: &str) -> Result<(), MapError> {
    let Some(map) = v.as_mapping() else {
        return err(format!("{what}: expected a mapping, got {v:?}"));
    };
    for key in map.keys() {
        match key.as_str() {
            Some(k) if allowed.contains(&k) => {}
            _ => return err(format!("{what}: unknown key {key:?} (known: {})", allowed.join(", "))),
        }
    }
    Ok(())
}

/// An optional boolean key: absent or null is false; anything but true/false is an error (YAML 1.2 has no `yes`).
fn flag(v: &Value, key: &str, what: &str) -> Result<bool, MapError> {
    match get(v, key) {
        None => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => err(format!("{what}: {key} must be true or false, got {other:?}")),
    }
}

/// An optional string key: absent or null is None; anything but a string is an error.
fn opt_string(v: &Value, key: &str, what: &str) -> Result<Option<String>, MapError> {
    match get(v, key) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(other) => err(format!("{what}: {key} must be a string, got {other:?}")),
    }
}

/// game.yaml room keys (several are read elsewhere or by nothing yet: `edge_spawn`, `trigger`, `stairs`, `dark`;
/// of `entrance` only an Armos or pond secret's `how` and `tile`, [`Secret`]).
const ROOM_KEYS: [&str; 28] = [
    "level",
    "location",
    "in_cave",
    "name",
    "exits",
    "enemies",
    "treasure",
    "specialist",
    "entrance",
    "edge_spawn",
    "bomb_walls",
    "trigger",
    "requires_bombs",
    "bomb_weapon",
    "arrow_weapon",
    "no_boomerang",
    "requires_rupees",
    "raft_exits",
    "maze",
    "bomb_secret",
    "treasure_tile",
    "push_block",
    "push_block_opens",
    "stairs",
    "dark",
    "path_costs",
    "requires_pieces",
    "hud",
];
const EXIT_KEYS: [&str; 12] = [
    "level", "location", "in_cave", "locked", "shutter", "span", "wrap", "wrap_in", "wrap_way", "keep_out", "never_opens",
    "hud",
];
const RAFT_EXIT_KEYS: [&str; 3] = ["level", "location", "dock"];
const EXIT_NAMES: [&str; 5] = ["N", "S", "E", "W", "cave"];
const STEP_KEYS: [&str; 21] = [
    "level", "room", "in_cave", "specialist", "entry", "exit", "waypoint", "retreat", "treasure", "bomb_reserve",
    "rupee_reserve", "bombs", "drops", "banked_kills", "sword", "arrows", "grant", "carriers", "clear", "note",
    "recorder",
];
/// `recorder` ([`RECORDER`]): set down by the whirlwind.
const STEP_ENTRIES: [&str; 7] = ["start", "N", "S", "E", "W", "cave", RECORDER];
/// `maze` ([`MAZE_EXIT`]): a maze room left by its sequence, into the maze's destination; `recorder` ([`RECORDER`]):
/// carried off by the whirlwind; `end` ([`END_EXIT`]): the game ends in this room.
const STEP_EXITS: [&str; 10] = ["N", "S", "E", "W", "cave", "triforce", "terminal", MAZE_EXIT, RECORDER, END_EXIT];
const WAYPOINTS: [&str; 18] = [
    "heart", "rupees", "bow", "raft", "ladder", "recorder", "arrows", "food", "blue-candle", "candle", "sword", "ring",
    "silver-arrow", "letter", "bomb-upgrade", "wand", "book", "magic-key",
];
/// The ware a purchase waypoint (`waypoint: arrows` / `food` / `blue-candle`) buys: the game.yaml treasure of its
/// shop's cave room.
pub const PURCHASES: [(&str, &str); 3] = [("arrows", "wood-arrow"), ("food", "food"), ("blue-candle", "blue-candle")];
/// A step's `bombs:` ([`RouteStep::bombs`], round 28): the bomb modes of a family's `items:` (`env::config::BombUse`).
pub const STEP_BOMBS: [&str; 4] = ["never", "tenth", "required", "free"];
/// A step's `drops:` ([`RouteStep::drops_first`], round 31): `first` is the one value.
const STEP_DROPS: [&str; 1] = ["first"];
/// A step's `recorder:` ([`RouteStep::recorder_near`], 2.0.3.0): `near` is the one value.
const STEP_RECORDER: [&str; 1] = ["near"];
const DIRECTIONS: [&str; 4] = ["N", "S", "E", "W"];

impl GameRoom {
    pub fn neighbors(&self) -> impl Iterator<Item = MapLocation> + '_ {
        self.exits.values().map(|e| e.destination)
    }
}

/// routes.yaml `treasure:` on a step: whether the route wants the room's game.yaml treasure on this visit.  The
/// objective fights for a treasure that appears on the kills and walks to a visible one only when it does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TreasureRule {
    /// Take it (the default, no `treasure:` key).
    #[default]
    Take,
    /// `treasure: skip`: leave it (Dungeon 3's 0x69: pass its eight Darknuts to the stairs; 0x5b's first visit).
    Skip,
    /// `treasure: refuse`: leave it, and taking it costs (`env` critic `penalty-refused-treasure`): Dungeon 5's 0x65
    /// westbound, whose Gibdo carries the 4 bombs the route takes on the way back (the owner, Nov 14).
    Refuse,
    /// `treasure: {if_bombs_below: N}`: take it only while Link holds fewer than N bombs, read live (no route step
    /// uses it since round 23: at Dungeon 3's 0x5b a bomb spent at N left N - 1 and turned the walk to the wall into a
    /// fight beside an opened wall; decisions 2026-11-14).
    IfBombsBelow(u8),
    /// `treasure: clear`: fight until the room's enemies are dead even without a treasure, then take what they drop
    /// (Dungeon 2's 0x5e: its Red Goriyas' bomb drops help against the Moldorm next door; round 19).
    Clear,
}

impl TreasureRule {
    /// The route wants the treasure while Link holds `bombs`.
    pub fn wants(self, bombs: i32) -> bool {
        match self {
            TreasureRule::Take => true,
            TreasureRule::Skip | TreasureRule::Refuse => false,
            TreasureRule::Clear => true,
            TreasureRule::IfBombsBelow(n) => bombs < i32::from(n),
        }
    }

    /// The routes.yaml spelling (None for the default).
    pub fn describe(self) -> Option<String> {
        match self {
            TreasureRule::Take => None,
            TreasureRule::Skip => Some("skip".into()),
            TreasureRule::Refuse => Some("refuse".into()),
            TreasureRule::Clear => Some("clear".into()),
            TreasureRule::IfBombsBelow(n) => Some(format!("if_bombs_below: {n}")),
        }
    }

    fn parse(v: Option<&Value>) -> Result<TreasureRule, MapError> {
        let Some(v) = v else {
            return Ok(TreasureRule::Take);
        };
        if let Some(text) = v.as_str() {
            return match text {
                "take" => Ok(TreasureRule::Take),
                "skip" => Ok(TreasureRule::Skip),
                "refuse" => Ok(TreasureRule::Refuse),
                "clear" => Ok(TreasureRule::Clear),
                _ => err(format!("treasure: {text:?} (take, skip, refuse, clear or {{if_bombs_below: N}})")),
            };
        }
        match get(v, "if_bombs_below") {
            Some(n) if v.as_mapping().is_some_and(|m| m.len() == 1) => {
                Ok(TreasureRule::IfBombsBelow(as_u8(n, "treasure: if_bombs_below")?))
            }
            _ => err(format!("treasure: {v:?} (take, skip, refuse, clear or {{if_bombs_below: N}})")),
        }
    }
}

/// The two ways through a routes.yaml `stretch:` (round 22): the clip way (the run-time clips switch on) and the
/// plain way (off).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Way {
    Clips,
    Plain,
}

impl Way {
    /// The way the run-time clips switch selects.
    pub const fn of(clips: bool) -> Way {
        if clips { Way::Clips } else { Way::Plain }
    }

    pub const fn clips(self) -> bool {
        matches!(self, Way::Clips)
    }

    /// The routes.yaml spelling: `clips` / `plain`.
    pub const fn name(self) -> &'static str {
        match self {
            Way::Clips => "clips",
            Way::Plain => "plain",
        }
    }
}

/// One routes.yaml step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteStep {
    pub level: u8,
    pub room: u8,
    pub in_cave: bool,
    pub specialist: Option<String>,
    pub entry: String,
    pub exit: String,
    pub waypoint: Option<String>,
    /// `retreat: S`: leaving through this exit instead is no failure (d2first's 0x0a before the white sword: back to
    /// 0x1a, whose objective sends Link in again).
    pub retreat: Option<String>,
    /// `treasure:` ([`TreasureRule`]): whether this visit takes the room's treasure.
    pub treasure: TreasureRule,
    /// `bomb_reserve: N`: from this step on (until a later step sets another), bombs Link may not spend outside a
    /// `requires_bombs` room: they are saved for what the route needs them for (Dungeon 3: its bomb wall and
    /// Manhandla).  None keeps the reserve of the steps before; the route starts at 0.
    pub bomb_reserve: Option<u8>,
    /// `rupee_reserve: N` (round 26): from this step on (until a later step sets another), rupees Link keeps for the
    /// arrows the route needs (Gohma's, Ganon's silver one: 1 rupee a shot, asm:Arrow_Wield): ARROW is masked while
    /// he holds N or fewer.  None keeps the reserve of the steps before; the route starts at 0.
    pub rupee_reserve: Option<u8>,
    /// `bombs: never|tenth|required|free` (round 28; [`STEP_BOMBS`]): on this step the family's `items: {bombs:}`
    /// mode is this one instead (`env::config::BombUse`). For a room a family crosses by the bomb mask of `required`
    /// though it fights its other rooms `free` (8:0x6e: a Manhandla crossed to its N bomb wall with the route's one
    /// bomb; boss-manhandla is `free`). None: the family's own mode.
    pub bombs: Option<String>,
    /// `drops: first` (round 31; [`STEP_DROPS`]): on this step the family's `reward.drops_first` is on
    /// (`env::objective`): once the objective is no fight, the wanted drops lying in the room (bombs below Link's
    /// maximum, a heart or fairy below full health) replace the exit as the target until taken or gone. 6:0x78, the
    /// ringleader room: a bomb pack its Wizzrobes drop is taken on the way through (the owner, Nov 19). Default false.
    pub drops_first: bool,
    /// `banked_kills: N` (round 29; a dungeon room the route comes back to): the kills an earlier visit of the route
    /// left banked in this room (`LevelKillCounts`), which the game keeps (walked, docs/routes/d9-walks.md §3.4:
    /// 9:0x07 and 9:0x10 out of their cellars hold their three Bubbles and no Wizzrobe, 9:0x20 from N and 9:0x61 out
    /// of its tunnel are empty). A start state of this step enters the room with them banked
    /// (`crate::objectives::start_banked_kills`; a start state's own room is otherwise made fresh), so the room makes
    /// that many fewer monsters, as on a played run. None: a full room.
    pub banked_kills: Option<u8>,
    /// `grant: {bombs: N}` (phase X; items `bombs`, `keys`, `rupees`): on entering this step Link's count of the item
    /// is topped up to N, and the units added stay granted until used, whichever room that is (a route grant,
    /// `crate::cheats`: d3first's bag for the Olive Garden, given at Dungeon 5's entrance). Zero: none.
    pub grant: crate::cheats::ItemCounts<u8>,
    /// `sword: false` (round 29): SWORD and BEAMS are masked on this step (9:0x06, the old man who answers a fourth
    /// sword hit with two fireballs that stay while Link is in the room, d9-walks.md §2). Default true.
    pub sword: bool,
    /// `arrows: false` (2.0.2.0): ARROW is masked on this step (8:0x4c, the Pols Voices crossed without a kill: the
    /// owner, Nov 28, "Arrows aren't needed in that room"). Default true.
    pub arrows: bool,
    /// `carriers: false` (round 40, the fresh generation): the route's `bomb_rules: {carrier_targets: true}` makes no
    /// bomb carrier a target on this step (`crate::objectives::GameCompletion::carrier_targets`). Default true.
    pub carriers: bool,
    /// `carriers: fight` (round 43, the owner: "it should force kill that darknut if the part of its observation is
    /// lit up"): the carriers are this step's targets and the exit is none while one is named
    /// (`crate::objectives::Objective::carriers_first`); `carriers` is true. Default false.
    pub carrier_fight: bool,
    /// `recorder: near` (2.0.3.0, the owner, Dec 4, Digdogger 7:0x1c: "don't whistle until link is near the boss"):
    /// RECORDER is offered on this step only while Link is within a bomb's reach of the big Digdogger
    /// (`crate::actions::near_big_digdogger`, read by `crate::objectives::GameCompletion::recorder_facings`), so the
    /// owner's line is the one the mask leaves: close in, bomb, recorder, bomb. Default false (anywhere the route
    /// wants it: 5:0x24, whose line differs).
    pub recorder_near: bool,
    /// `clear:` (round 44, the owner: "Add it if you need it. There's nothing sacred about the route file"): what the
    /// route's plan leaves alive in the room ([`StepClear`]). Data for the state builder (`entry_states walk`, which
    /// plays each step's kills) and the audit; nothing that plays reads it. `d3first` has it on every step (the walk
    /// refuses a route without it); None elsewhere.
    pub clear: Option<StepClear>,
    /// The way of a `stretch:` this step belongs to (None: a step both ways share).
    pub way: Option<Way>,
    /// The name of that stretch.
    pub stretch: Option<String>,
}

impl RouteStep {
    pub fn location(&self) -> MapLocation {
        MapLocation::new(self.level, self.room, self.in_cave)
    }

    /// The step is on the way the clips switch selects (`clips`): a shared step is on both.
    pub fn on_way(&self, clips: bool) -> bool {
        self.way.is_none_or(|w| w == Way::of(clips))
    }
}

/// A routes.yaml `stretch:` of a route (round 22): where the clip way and the plain way go through different rooms.
/// Both ways' steps sit in the route's step list, the clip way's first, each way's in order; `parts` is the first
/// step of each way (the same room, entered the same way, left differently) and `rejoin` the shared step after
/// both, which each way's last step leads into.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stretch {
    pub name: String,
    /// The clip way's steps (indices into the route).
    pub clips: std::ops::Range<usize>,
    /// The plain way's steps.
    pub plain: std::ops::Range<usize>,
    /// The shared step both ways lead into.
    pub rejoin: usize,
}

impl Stretch {
    /// The steps of `way`.
    pub fn steps(&self, way: Way) -> std::ops::Range<usize> {
        match way {
            Way::Clips => self.clips.clone(),
            Way::Plain => self.plain.clone(),
        }
    }

    /// The way step `index` belongs to, if it is one of the stretch's.
    pub fn way_of(&self, index: usize) -> Option<Way> {
        if self.clips.contains(&index) {
            Some(Way::Clips)
        } else if self.plain.contains(&index) {
            Some(Way::Plain)
        } else {
            None
        }
    }
}

/// An equal-length alternate: `with` steps may replace the `replaces` rooms.
#[derive(Clone, Debug, PartialEq)]
pub struct Alternate {
    pub replaces: Vec<MapLocation>,
    pub with: Vec<RouteStep>,
}

/// room -> main-route exit -> index of the first step taking it.
type RouteRanks = HashMap<MapLocation, HashMap<MapLocation, usize>>;

/// The game map.
#[derive(Debug)]
pub struct GameMap {
    rooms: IndexMap<MapLocation, GameRoom>,
    /// Routes in routes.yaml order: every step of both ways of a stretch, numbered in that order.
    pub routes: IndexMap<String, Vec<RouteStep>>,
    /// Each route's `stretch:` blocks (round 22), in route order.
    pub stretches: HashMap<String, Vec<Stretch>>,
    /// Each route's step visits ([`route_visits`]): which visit to its room, entered from its side, a step is.
    pub visits: HashMap<String, Vec<u32>>,
    /// routes.yaml `alternates`, in file order.
    pub alternates: Vec<Alternate>,
    /// Per (route, clips switch): the ranks of the steps on that way.
    route_ranks: HashMap<(String, bool), RouteRanks>,
    /// Each route's start-state namespace (routes.yaml `states:`, phase X; inherited through `extends:`): its start
    /// states are `<namespace>_<name>` ([`namespaced_state`]). A route without one (`d2first`) has bare names.
    pub namespaces: HashMap<String, String>,
    /// Each route's cutoff for its own runs (routes.yaml `own_models_until: {waypoint: NAME}`, round 32; inherited
    /// through `extends:`): the index of the step marked so. Before it a family plays its run promoted for the route
    /// (`promoted.<route>`), from it on its default run ([`GameMap::step_policy`]). A route without one plays its
    /// route runs on every step.
    pub own_models_until: HashMap<String, usize>,
    /// The routes that enforce their items (routes.yaml `items: enforced | all` on the route, [`ItemRule`]; inherited
    /// through `extends:`): a step of such a route is matched only by a Link who holds what its earlier steps give of
    /// the 100% list (`crate::route_items`). A route without the key is matched as it always was.
    pub item_rules: HashMap<String, ItemRule>,
    /// The routes with their own start states that a task naming no `state_routes` draws too (routes.yaml
    /// `default_states: true` on the route; inherited through `extends:` with the namespace): `d3first`, which the
    /// families' base tasks were built for beside `d2first`'s bare names. Every other route with a namespace keeps its
    /// states to the tasks that name it ([`GameMap::default_state_routes`]).
    pub default_states: BTreeSet<String>,
    /// Each route's bomb rules (round 37, [`BombRules`]: routes.yaml's top-level `bomb_rules:`). A route it doesn't
    /// name plays none.
    pub bomb_rules: HashMap<String, BombRules>,
    /// Each route's engine macros (round 40, [`Macros`]: routes.yaml's top-level `macros:`). A route it doesn't name
    /// plays none.
    pub macros: HashMap<String, Macros>,
    /// Each route's cheats beyond the items every route cheats (the cheated blue candle, Dec 11; [`Cheats`]:
    /// routes.yaml's top-level `cheats:`). A route it doesn't name cheats none of them.
    pub cheats: HashMap<String, Cheats>,
    /// The route this map is for plays an out-of-bounds band: one of its rooms is `hud` (game.yaml, a route's own
    /// entries). The switch of the band's MOVE rule (`crate::game::GameView::can_link_move`): off in every map
    /// without such a room (`d3first`'s, the shared one), where MOVE's rule is the screen's alone.
    pub plays_band: bool,
    /// The route this map is for goes through a shortcut cave: one of its rooms has a [`Secret::Rock`] (game.yaml, a
    /// route's own entry). The switch of the bracelet's rocks (`crate::Session::set_rock_pushes`), which every session
    /// takes from the map it plays; off in every map without such a room.
    pub pushes_rocks: bool,
    /// The maps of the routes that play some rooms otherwise (game.yaml entries with `routes:`, phase X): this map's
    /// rooms with theirs over them ([`GameMap::route_map`]). Empty in a route's own map.
    route_maps: BTreeMap<String, Arc<GameMap>>,
}

/// game.yaml's rooms by route, for the routes that play them otherwise ([`GameMap::route_map`]).
type RouteRooms = BTreeMap<String, IndexMap<MapLocation, GameRoom>>;

/// What joins a family and a route in a policy key ([`route_policy`]).
pub const POLICY_ROUTE_SEP: char = '@';

/// The policy key of `family`'s run promoted for `route`'s own part (`darknut@d3first`; [`GameMap::step_policy`]).
pub fn route_policy(family: &str, route: &str) -> String {
    format!("{family}{POLICY_ROUTE_SEP}{route}")
}

/// A policy key's family and, for a route part's or a room slot's key, its route (`darknut@d3first` -> (`darknut`,
/// Some(`d3first`)); `wallmaster@d3first[7x0d]` -> (`wallmaster`, Some(`d3first`)), [`split_room`]).
pub fn split_policy(key: &str) -> (&str, Option<&str>) {
    let base = split_room(key).0;
    match base.split_once(POLICY_ROUTE_SEP) {
        Some((family, route)) => (family, Some(route)),
        None => (base, None),
    }
}

/// What opens a room slot's room in a policy key ([`room_policy`]); [`POLICY_ROOM_CLOSE`] closes it.
pub const POLICY_ROOM_OPEN: char = '[';
pub const POLICY_ROOM_CLOSE: char = ']';

/// The owner's name of a room (`triforce.emu.room_text`): `7x0d` for Dungeon 7's 0x0d, `ox1f` for the overworld's
/// 0x1f; None for a cave (no room slot names one).
pub fn room_tag(location: MapLocation) -> Option<String> {
    if location.in_cave {
        return None;
    }
    Some(match location.level {
        0 => format!("ox{:02x}", location.value),
        level => format!("{level}x{:02x}", location.value),
    })
}

/// The policy key of a room slot (2.0.3.0, the owner, Dec 7): `family`'s run for `location` alone on `route`
/// (`wallmaster@d3first[7x0d]`), which plays that room on every step of the route over the family's other keys
/// ([`route_policy`], the family's own). None for a cave ([`room_tag`]).
pub fn room_policy(family: &str, route: &str, location: MapLocation) -> Option<String> {
    room_tag(location).map(|room| format!("{}{POLICY_ROOM_OPEN}{room}{POLICY_ROOM_CLOSE}", route_policy(family, route)))
}

/// A policy key without its room and the room a room slot's key names (`wallmaster@d3first[7x0d]` ->
/// (`wallmaster@d3first`, Some(`7x0d`))); any other key as it is, None.
pub fn split_room(key: &str) -> (&str, Option<&str>) {
    match key.strip_suffix(POLICY_ROOM_CLOSE).and_then(|k| k.split_once(POLICY_ROOM_OPEN)) {
        Some((base, room)) => (base, Some(room)),
        None => (key, None),
    }
}

/// A routes.yaml `states:` namespace: a lower-case letter, then lower-case letters, digits and `-` (no `_`: a state
/// name's namespace ends at its first `_`).
pub fn valid_namespace(ns: &str) -> bool {
    ns.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
        && ns.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// A start state's name in a namespace: `d3first_3_7cs_0` (`ns` Some), else the bare name. The game start (`start`)
/// is shared by every route and never takes a namespace.
pub fn namespaced_state(ns: Option<&str>, name: &str) -> String {
    match ns {
        Some(ns) if name != "start" => format!("{ns}_{name}"),
        _ => name.to_owned(),
    }
}

/// The namespace a start state's name or path spells (`…/d3first_3_7cs_0.state` -> `d3first`): the part before
/// its first `_` when that is a namespace ([`valid_namespace`]) and a state name follows (a level digit, then `_`);
/// None for a bare name.
pub fn state_namespace(name: &str) -> Option<&str> {
    let base = name.rsplit('/').next().unwrap_or(name);
    let (ns, rest) = base.split_once('_')?;
    let level = rest.as_bytes();
    (valid_namespace(ns) && level.len() > 1 && level[0].is_ascii_digit() && level[1] == b'_').then_some(ns)
}

/// A start state's name without its namespace (`d3first_3_7cs_0` -> `3_7cs_0`; a bare name as is).
pub fn bare_state(name: &str) -> &str {
    let base = name.rsplit('/').next().unwrap_or(name);
    match state_namespace(base) {
        Some(ns) => &base[ns.len() + 1..],
        None => base,
    }
}

fn get<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.get(key).filter(|x| !x.is_null())
}

fn as_u8(v: &Value, what: &str) -> Result<u8, MapError> {
    v.as_u64()
        .and_then(|n| u8::try_from(n).ok())
        .ok_or_else(|| MapError(format!("{what}: expected a byte")))
}

/// A quoted hex room id (`'0x7f'`). An unquoted `0x10` is a YAML integer (16) and would read as room 0x16, so a
/// number is an error.
fn hex(v: &Value, what: &str) -> Result<u8, MapError> {
    let Value::String(text) = v else {
        return err(format!("{what}: expected a quoted hex room id like '0x7f', got {v:?}"));
    };
    let digits = text
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X");
    u8::from_str_radix(digits, 16)
        .map_err(|_| MapError(format!("{what}: bad hex room id {text:?}")))
}

fn step_location(v: &Value) -> Result<MapLocation, MapError> {
    let level = as_u8(
        get(v, "level").ok_or_else(|| MapError(format!("step without level: {v:?}")))?,
        "level",
    )?;
    let room = hex(
        get(v, "room").ok_or_else(|| MapError(format!("step without room: {v:?}")))?,
        "room",
    )?;
    Ok(MapLocation::new(level, room, flag(v, "in_cave", &format!("step {level}:{room:#04x}"))?))
}

/// One step: known keys only, `entry`/`exit` required and from their sets, `waypoint` and `retreat` checked.
fn parse_step(v: &Value) -> Result<RouteStep, MapError> {
    let loc = step_location(v)?;
    let what = format!("routes.yaml step {loc}");
    check_keys(v, &STEP_KEYS, &what)?;
    let one_of = |key: &str, allowed: &[&str], required: bool| -> Result<Option<String>, MapError> {
        match opt_string(v, key, &what)? {
            None if required => err(format!("{what}: needs {key} (one of {})", allowed.join(", "))),
            None => Ok(None),
            Some(value) if allowed.contains(&value.as_str()) => Ok(Some(value)),
            Some(value) => err(format!("{what}: {key} {value:?} is not one of {}", allowed.join(", "))),
        }
    };
    let entry = one_of("entry", &STEP_ENTRIES, true)?.unwrap_or_default();
    let carriers = carriers_key(v, &what)?;
    Ok(RouteStep {
        level: loc.level,
        room: loc.value,
        in_cave: loc.in_cave,
        specialist: opt_string(v, "specialist", &what)?,
        exit: one_of("exit", &STEP_EXITS, true)?.unwrap_or_default(),
        waypoint: one_of("waypoint", &WAYPOINTS, false)?,
        retreat: one_of("retreat", &DIRECTIONS, false)?,
        treasure: TreasureRule::parse(get(v, "treasure")).map_err(|e| MapError(format!("{loc} {entry}: {}", e.0)))?,
        bomb_reserve: get(v, "bomb_reserve").map(|n| as_u8(n, &format!("{what}: bomb_reserve"))).transpose()?,
        rupee_reserve: get(v, "rupee_reserve").map(|n| as_u8(n, &format!("{what}: rupee_reserve"))).transpose()?,
        bombs: one_of("bombs", &STEP_BOMBS, false)?,
        drops_first: one_of("drops", &STEP_DROPS, false)?.is_some(),
        banked_kills: get(v, "banked_kills").map(|n| as_u8(n, &format!("{what}: banked_kills"))).transpose()?,
        grant: step_grant(get(v, "grant"), &what)?,
        sword: bool_key(v, "sword", &what)?,
        arrows: bool_key(v, "arrows", &what)?,
        carriers: carriers != Carriers::Off,
        carrier_fight: carriers == Carriers::Fight,
        recorder_near: one_of("recorder", &STEP_RECORDER, false)?.is_some(),
        clear: get(v, "clear").map(|c| StepClear::parse(c, &what)).transpose()?,
        entry,
        way: None,
        stretch: None,
    })
}

/// A step's boolean key, true when absent (`sword:`).
fn bool_key(v: &Value, key: &str, what: &str) -> Result<bool, MapError> {
    match get(v, key) {
        None => Ok(true),
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => err(format!("{what}: {key} must be true or false, got {other:?}")),
    }
}

/// A step's `carriers:` (round 40, `fight` round 43): true when absent.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Carriers {
    On,
    Off,
    Fight,
}

fn carriers_key(v: &Value, what: &str) -> Result<Carriers, MapError> {
    match get(v, "carriers") {
        None | Some(Value::Bool(true)) => Ok(Carriers::On),
        Some(Value::Bool(false)) => Ok(Carriers::Off),
        Some(Value::String(s)) if s == "fight" => Ok(Carriers::Fight),
        Some(other) => err(format!("{what}: carriers must be true, false or fight, got {other:?}")),
    }
}

/// A step's `clear:` (round 44): whether the route's plan leaves the room with every monster dead. `true`: every
/// monster the room makes on this visit dies (a room that makes none is `true`: the game itself saves it as all dead,
/// asm:RoomHistory_SaveKillCountUW); `false`: none dies; a number N: a partial fight, N monsters killed and the rest
/// left (3:0x5b's first pass, `carriers: fight`: one Darknut of three). What the game's room memory then holds
/// (`LevelKillCounts`, room flags bits 6-7) follows from the monsters' types and the sword: a Zol or a Vire split by
/// the wood sword dies as child Gels or Red Keese, which the game does not count, so a room cleared so is saved with
/// those kills missing and refills (zelda-asm `enemies.md` "Vire", "Zol").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepClear {
    /// `clear: true`.
    All,
    /// `clear: false`.
    None,
    /// `clear: N`, 1 <= N < the room's monsters.
    Kills(u8),
}

impl StepClear {
    fn parse(v: &Value, what: &str) -> Result<StepClear, MapError> {
        match v {
            Value::Bool(true) => Ok(StepClear::All),
            Value::Bool(false) => Ok(StepClear::None),
            Value::Number(n) => match n.as_u64().and_then(|n| u8::try_from(n).ok()) {
                Some(k) if k >= 1 => Ok(StepClear::Kills(k)),
                _ => err(format!("{what}: clear must be true, false or a kill count of at least 1, got {n}")),
            },
            other => err(format!("{what}: clear must be true, false or a kill count, got {other:?}")),
        }
    }

    /// The kills the plan makes in a room that makes `monsters`.
    pub fn kills(self, monsters: u8) -> u8 {
        match self {
            StepClear::All => monsters,
            StepClear::None => 0,
            StepClear::Kills(k) => k,
        }
    }
}

/// A step's `grant:` ([`RouteStep::grant`]): a mapping of item names (`crate::cheats::CheatItem::name`) to counts:
/// bombs, keys, rupees; never the blue candle's flame, which only comes on demand ([`Cheats::blue_candle`]).
fn step_grant(v: Option<&Value>, what: &str) -> Result<crate::cheats::ItemCounts<u8>, MapError> {
    use crate::cheats::{CheatItem, ItemCounts};
    const GRANTED: [CheatItem; 3] = [CheatItem::Bombs, CheatItem::Keys, CheatItem::Rupees];
    let mut grant = ItemCounts::default();
    let Some(v) = v else { return Ok(grant) };
    let what = format!("{what}: grant");
    check_keys(v, &GRANTED.map(CheatItem::name), &what)?;
    for item in GRANTED {
        if let Some(n) = get(v, item.name()) {
            grant[item] = as_u8(n, &format!("{what}: {}", item.name()))?;
        }
    }
    if !CheatItem::ALL.iter().any(|&item| grant[item] > 0) {
        return err(format!("{what}: grants nothing"));
    }
    Ok(grant)
}

type Routes = IndexMap<String, Vec<RouteStep>>;

const STRETCH_KEYS: [&str; 6] = ["stretch", "parts", "rejoins", "clips", "plain", "note"];

/// A room and the side it is entered from (`{level, room, in_cave?, entry}`): a stretch's `parts` and `rejoins`.
fn room_entry(v: Option<&Value>, what: &str) -> Result<(MapLocation, String), MapError> {
    let Some(v) = v else {
        return err(format!("{what}: needs it ({{level, room, entry}})"));
    };
    check_keys(v, &["level", "room", "in_cave", "entry"], what)?;
    let entry = opt_string(v, "entry", what)?.ok_or_else(|| MapError(format!("{what}: needs entry")))?;
    Ok((step_location(v)?, entry))
}

/// routes.yaml `blocks:` (phase X): named lists of route elements (steps and `stretch:` blocks), each spliced into a
/// route where an element `{include: NAME}` stands, so two routes share one definition (a dungeon's inside).
type Blocks<'a> = HashMap<&'a str, &'a [Value]>;

/// One list element of a route: a step, a `stretch:` block (round 22) whose `clips:` and `plain:` steps follow
/// each other in the list, tagged with their way, or (phase X) `{include: NAME}`: the elements of the block NAME.
/// `claims` collects each stretch's `parts`/`rejoins` for [`check_stretch`].
fn parse_element(v: &Value, steps: &mut Vec<RouteStep>, claims: &mut Vec<StretchClaim>, blocks: &Blocks)
    -> Result<(), MapError> {
    if let Some(name) = get(v, "include") {
        check_keys(v, &["include"], "routes.yaml include")?;
        let name = name.as_str().ok_or_else(|| MapError(format!("routes.yaml include: a block's name, got {name:?}")))?;
        let Some(list) = blocks.get(name) else {
            return err(format!("routes.yaml include: {name:?} is not a block of `blocks:`"));
        };
        for element in *list {
            if get(element, "include").is_some() {
                return err(format!("routes.yaml block {name:?}: an include inside a block"));
            }
            parse_element(element, steps, claims, blocks)?;
        }
        return Ok(());
    }
    let Some(name) = get(v, "stretch") else {
        steps.push(parse_step(v)?);
        return Ok(());
    };
    let name = name.as_str().ok_or_else(|| MapError(format!("routes.yaml stretch: a name, got {name:?}")))?;
    let what = format!("routes.yaml stretch {name:?}");
    check_keys(v, &STRETCH_KEYS, &what)?;
    let parts = room_entry(get(v, "parts"), &format!("{what}: parts"))?;
    let rejoins = room_entry(get(v, "rejoins"), &format!("{what}: rejoins"))?;
    let start = steps.len();
    for way in [Way::Clips, Way::Plain] {
        let list = get(v, way.name()).and_then(Value::as_sequence).filter(|l| !l.is_empty());
        let Some(list) = list else {
            return err(format!("{what}: needs a non-empty `{}:` list of steps", way.name()));
        };
        for s in list {
            if get(s, "stretch").is_some() {
                return err(format!("{what}: a stretch inside a stretch"));
            }
            let mut step = parse_step(s)?;
            step.way = Some(way);
            step.stretch = Some(name.to_owned());
            steps.push(step);
        }
    }
    claims.push(StretchClaim { name: name.to_owned(), start, end: steps.len(), parts, rejoins });
    Ok(())
}

/// What a `stretch:` block says about itself: its steps `start..end` in the route, where the ways part and rejoin.
struct StretchClaim {
    name: String,
    start: usize,
    end: usize,
    parts: (MapLocation, String),
    rejoins: (MapLocation, String),
}

/// The stretch block's own consistency: both ways begin in the `parts` room entered from its side and leave it
/// differently, or (round 29) by the same exit as steps that carry something else (9:0x07 out of the ring cellar: the
/// plain way's room holds the kills its first visit banked, the clip way's is full; the clips switch decides in the
/// room, as in 5:0x64), and the shared step right after the block is the `rejoins` room entered from its side. (That
/// each way's steps lead into each other and into the rejoin is checked against game.yaml in `GameMap::from_yaml`.)
fn check_stretch(route: &str, steps: &[RouteStep], claim: &StretchClaim) -> Result<(), MapError> {
    let what = format!("routes.yaml: {route}: stretch {:?}", claim.name);
    let block = &steps[claim.start..claim.end];
    let first = |way: Way| block.iter().find(|s| s.way == Some(way)).expect("both ways have steps");
    let (clips, plain) = (first(Way::Clips), first(Way::Plain));
    for (way, step) in [(Way::Clips, clips), (Way::Plain, plain)] {
        if (step.location(), &step.entry) != (claim.parts.0, &claim.parts.1) {
            return err(format!(
                "{what}: parts at {} from {}, but the {} way begins at {} from {}",
                claim.parts.0,
                claim.parts.1,
                way.name(),
                step.location(),
                step.entry
            ));
        }
    }
    let bare = |s: &RouteStep| RouteStep { way: None, stretch: None, ..s.clone() };
    if bare(clips) == bare(plain) {
        return err(format!("{what}: both ways leave {} by {} as the same step: they don't part there", claim.parts.0, clips.exit));
    }
    match steps.get(claim.end) {
        Some(rejoin) if rejoin.way.is_none() && (rejoin.location(), &rejoin.entry) == (claim.rejoins.0, &claim.rejoins.1) => {
            Ok(())
        }
        _ => err(format!(
            "{what}: rejoins at {} from {}, which must be the shared step right after the stretch",
            claim.rejoins.0, claim.rejoins.1
        )),
    }
}

/// A route is a list of steps, or `{extends: <route above>, steps: [...], states: NS}`: that route's steps (none
/// without `extends`), then these. Either list may hold `stretch:` blocks. `states:` names the route's start-state
/// namespace (phase X; [`GameMap::namespaces`]); a route extending another takes its namespace unless it names one.
/// `own_models_until: {waypoint: NAME}` (round 32; [`GameMap::own_models_until`]) marks the step up to which the
/// route's own runs play: the one step of the route (on no stretch) with that waypoint; inherited as `states:`.
/// `items: enforced | all` ([`route_item_rule`]) makes the route enforce its items.
fn parse_route(name: &str, value: &Value, routes: &Routes, tables: &RouteTables, blocks: &Blocks)
    -> Result<(Vec<RouteStep>, Option<String>, Option<usize>), MapError> {
    let parse = |mut steps: Vec<RouteStep>, list: &[Value]| -> Result<Vec<RouteStep>, MapError> {
        let mut claims = Vec::new();
        for v in list {
            parse_element(v, &mut steps, &mut claims, blocks)?;
        }
        for claim in &claims {
            check_stretch(name, &steps, claim)?;
        }
        Ok(steps)
    };
    if let Some(list) = value.as_sequence() {
        return Ok((parse(Vec::new(), list)?, None, None));
    }
    let what = format!("routes.yaml: route {name:?}");
    if !value.is_mapping() {
        return err(format!("{what} is not a list of steps (or `extends:`, `states:` and `steps:`)"));
    }
    check_keys(value, &["extends", "steps", "states", "own_models_until", "items", "default_states"], &what)?;
    let base = opt_string(value, "extends", &what)?;
    let states = opt_string(value, "states", &what)?;
    if base.is_none() && states.is_none() {
        return err(format!("{what}: needs `extends:` (the route it continues) or `states:` (its own states)"));
    }
    if let Some(ns) = &states
        && !valid_namespace(ns)
    {
        return err(format!("{what}: states {ns:?} must be a lower-case letter, then letters, digits or '-'"));
    }
    let base_steps = match &base {
        None => Vec::new(),
        Some(base) => match routes.get(base) {
            Some(steps) => steps.clone(),
            None => return err(format!("{what}: extends {base:?}, which is not a route above it")),
        },
    };
    let Some(list) = get(value, "steps").and_then(Value::as_sequence) else {
        return err(format!("{what}: needs a `steps:` list"));
    };
    let ns = states.or_else(|| base.as_ref().and_then(|b| tables.namespaces.get(b).cloned()));
    let steps = parse(base_steps, list)?;
    let own = match get(value, "own_models_until") {
        None => base.and_then(|b| tables.own_models.get(&b).copied()),
        Some(marker) => Some(own_models_step(&what, marker, &steps)?),
    };
    Ok((steps, ns, own))
}

/// A route's `items: enforced | all` ([`ItemRule`], [`GameMap::item_rules`]): the route's steps are matched by the
/// items its earlier steps give too (`crate::route_items`). Inherited as `states:`; a route without it has none.
fn route_item_rule(name: &str, value: &Value, tables: &RouteTables) -> Result<Option<ItemRule>, MapError> {
    if !value.is_mapping() {
        return Ok(None);
    }
    let what = format!("routes.yaml: route {name:?}");
    match opt_string(value, "items", &what)? {
        Some(text) => ItemRule::parse(&text)
            .map(Some)
            .ok_or_else(|| MapError(format!("{what}: items must be one of {:?}, got {text:?}", ItemRule::NAMES))),
        None => Ok(opt_string(value, "extends", &what)?.and_then(|base| tables.items.get(&base).copied())),
    }
}

/// A route's `default_states: true` ([`GameMap::default_state_routes`]): its start states are among those a task
/// that names no `state_routes` draws. Only a route with its own states (`states:`) can say it; inherited as
/// `states:`. A route without it keeps its states to the tasks that name it.
fn route_default_states(name: &str, value: &Value, tables: &RouteTables) -> Result<bool, MapError> {
    if !value.is_mapping() {
        return Ok(false);
    }
    let what = format!("routes.yaml: route {name:?}");
    match get(value, "default_states") {
        None => {
            let inherits = opt_string(value, "states", &what)?.is_none();
            let base = opt_string(value, "extends", &what)?;
            Ok(inherits && base.is_some_and(|base| tables.default_states.contains(&base)))
        }
        Some(Value::Bool(yes)) => {
            if *yes && !tables.namespaces.contains_key(name) {
                return err(format!(
                    "{what}: default_states is for a route with its own start states (`states:`): bare names are \
                     every task's already"
                ));
            }
            Ok(*yes)
        }
        Some(other) => err(format!("{what}: default_states must be true or false, got {other:?}")),
    }
}

/// A route's bomb rules (round 37: the owner's, Nov 22; docs/routes/d3first.md "Bombs"): the routes.yaml top-level
/// `bomb_rules:` maps a route's name to them. A route it doesn't name (`d2first`, until its own work: the owner) has
/// none: every room plays the family's `items: {bombs:}` mode and the step's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BombRules {
    /// `fights_only: true` (the owner's first rule: "In dungeons, link should only use bombs in rooms it somehow
    /// needs to clear"): in a dungeon room BOMB is a weapon only while the objective fights the room (a shutter the
    /// monsters hold on the route's exit, a treasure or a block that waits on the kills and the route takes, a boss);
    /// where the route only crosses, or once the fight is over, the family's mode is capped at `required` (the wall
    /// the step leaves through and the 10th kill's bomb). The overworld is untouched.
    /// `zelda::objectives::GameCompletion::weapon_bombs_off`.
    pub fights_only: bool,
    /// `wall_only: [{level, room}, ...]` (the owner's second rule: "no bomb usage except to progress, not to fight"):
    /// in these rooms BOMB is never a weapon, whatever the family's mode, the step's or the fight: Link may place
    /// only the bomb that opens the wall the route leaves through and the 10th damage-free kill's, whose bomb kill
    /// arms a forced drop of four (the owner: always allowed). 3:0x5b: its Darknuts are fought by the sword for the
    /// room's bombs, its E wall bombed on the last pass. `zelda::objectives::GameCompletion::weapon_bombs_off`.
    pub wall_only: BTreeSet<MapLocation>,
    /// `by_need: true` (the owner, Dec 25, the 100% route's bigger bags: "if the changed route needs more bombs
    /// reserved, that should change the numbers automatically"): the reserve of every step, the floor of every room
    /// whose bombs a step may take and the floor of every bomb budget are what the route still needs there
    /// ([`crate::bomb_needs::bomb_needs`]), not written numbers: `treasure_below`, `treasure_below_rooms` and a
    /// budget's `floor` are refused beside it, and the `bomb_reserve` of a step (one of a block other routes share) is
    /// not read.
    pub by_need: bool,
    /// `treasure_below: N` (the owner's third rule, "a blanket rule": the floor under which a room's bombs are fought
    /// for): on every step whose room's game.yaml treasure is bombs and which takes it (no `treasure:`, or
    /// `{if_bombs_below: M}`: the step's own M gives way), the decision is made on entering and holds for the visit:
    /// Link coming in with fewer than N fights for the treasure and takes it while he holds fewer than the bag's
    /// maximum (a drop that lifts him over N mid-fight changes nothing: the owner, 8:0x3f, Nov 22), and the treasure
    /// lying in the room is wanted below the maximum whatever he came in with (5:0x65's in the open; one a crossing
    /// cleared anyway); with N or more and the treasure not lying there he crosses (`d3first`: 8, the bag; 7 or fewer
    /// is a fight). `skip`, `refuse` and `clear` stay the step's. `zelda::objectives::GameCompletion::step_treasure`.
    /// A route with a floor also makes dropped bombs, below the maximum, the targets after a fight
    /// ([`BombRules::fills_the_bag`]).
    pub treasure_below: Option<u8>,
    /// `treasure_below_rooms: [{level, room, below: N}, ...]`: a room's own floor instead of `treasure_below` (on
    /// every step of the room that takes its bombs): the override for a room the rule costs too much in.
    pub treasure_below_rooms: BTreeMap<MapLocation, u8>,
    /// `treasure_wall_only: true` (round 40; the owner, Nov 26: "we should NOT be using bombs in rooms we fight for
    /// bombs, other than 10th streak to get more bombs or to open wall-doors"): every step that takes its room's
    /// game.yaml bombs (the steps [`BombRules::treasure_below`] judges: no `treasure:`, or `{if_bombs_below: M}`)
    /// plays as a [`BombRules::wall_only`] room, a fight for the bombs or a crossing with a full bag alike: only the
    /// bomb that opens the wall the step leaves through and the 10th damage-free kill's. A step that leaves the room's
    /// bombs (`skip`, `refuse`, `clear`) is not touched. `zelda::objectives::GameCompletion::weapon_bombs_off`.
    pub treasure_wall_only: bool,
    /// `carrier_targets: true` (round 40, the fresh generation; backlog "the exit and the nearest eligible
    /// carrier"): in a dungeon room the route crosses, a monster whose death may drop bombs now (the observation's
    /// `bomb_carrier`, `crate::bomb_windows::bomb_carrier_window`) is a target beside the exit, and its dropped bombs
    /// are taken as under a floor ([`BombRules::fills_the_bag`]). A step opts out with `carriers: false`. The Gibdo
    /// in object slot 1 (no drop, asm:Drop_SetUpItem) is such a target unless a player saw the room's treasure on it
    /// in this visit (schema 12, `crate::bomb_windows::is_bomb_carrier`).
    /// `crate::objectives::GameCompletion::carrier_targets`.
    pub carrier_targets: bool,
    /// `wall_first_rooms: [{level, room}, ...]` (round 40, the fresh generation; the owner's ordering, decisions
    /// 2026-11-24 "Dungeon 3's bombs": "7 is if we didn't drop to 4, and had a bomb to use on the wall THEN pick up the
    /// treasure bomb drop"): on a step that leaves one of these rooms through one of its own bomb walls (game.yaml
    /// `bomb_walls`), the wall is bombed before the room's bombs are a target whenever taking them first would
    /// overflow the bag (Link's own bombs + 4 > the bag's size), and the treasure floor
    /// ([`BombRules::treasure_below`]) is judged on his own bombs as they are, the doorway's bomb counted back in once
    /// it is laid (2.0.2.0, the owner, Nov 28: "only fight the room if at 6 or fewer bombs on entry, 5 or fewer after
    /// dropping the bomb for the doorway"): a pickup or a weapon bomb in the room moves the judgement, the wall's bomb
    /// does not. Each room's game.yaml treasure is bombs and the route has a step leaving it through a bomb wall.
    /// `crate::objectives::GameCompletion::wall_first`.
    pub wall_first_rooms: BTreeSet<MapLocation>,
    /// `wall_fight_rooms: [{level, room}, ...]` (2.0.3.0; `d3first` lists 1:0x53, decisions 2026-12-05, and 9:0x56
    /// since 2.0.4.0, the owner, Dec 8; the
    /// owner, Nov 30: "push hard north, drop the bomb to open the wall (hopefully kill stalphos with the bomb too)
    /// and fight stalphos while
    /// waiting for the bomb to go off"; docs/experiments/wall-fights.md): on a step that leaves one of these rooms
    /// through one of its own bomb walls, the wall comes before the room's fight and its treasure: until the wall's
    /// bomb is laid the objective is the spot the wall is bombed from, as in a room the route only crosses (BOMB at
    /// the wall, on demand with an empty bag); then the room is played in today's order, the fuse running under the
    /// fight. With an empty bag the order is today's on a step that takes the room's own bombs (3:0x5b: its four
    /// open the wall, nothing cheated). The route has a step leaving each room through one of its bomb walls.
    /// `crate::objectives::GameCompletion::wall_before_fight`.
    pub wall_fight_rooms: BTreeSet<MapLocation>,
    /// `bomb_budgets: [{level, room, cap: N, floor: M}, ...]` (2.0.2.0, the owner, Nov 28: "We have a bomb minimum,
    /// which is fine, but I also want to add a 'use at most x bombs'"): the owner's own bomb budget for a room. In
    /// it BOMB is a weapon (a `tenth` or `required` family's mode, or the step's, is `free` there) for at most N
    /// bombs a visit, never while Link holds M or fewer of his own (M replaces the route's `bomb_reserve` in the
    /// room); the route's blanket `wall_only` and `treasure_wall_only` give way to it, `fights_only` does not (no
    /// weapon bomb where the objective only crosses). The bomb that opens the wall the step leaves through and the
    /// 10th damage-free kill's (its bomb kill arms a forced drop of four) are neither counted nor ever held back by
    /// the cap: the wall's is progress, not a weapon, and the 10th kill's pays itself back.
    /// `crate::objectives::GameCompletion::bomb_budget`.
    pub bomb_budgets: BTreeMap<MapLocation, BombBudget>,
    /// `tenth_off: [{level, room}, ...]` (the owner, Nov 28: "the 10th streak is unimpeachable [...] However we need a
    /// way to disable the '10th bomb slot' in rooms where no human would choose to do it"): the one exception to the
    /// 10th-kill bomb. In these rooms a kill streak of 9 (`$50` = 9) does not offer BOMB; the room's other bomb rules
    /// stand (the wall the step leaves through, a `free` family above the reserve). 9:0x62 on `d3first`: its Keese
    /// make a streak's 10th kill cheap, but the drop it arms is kept only by perfect play to a Wizzrobe rooms later
    /// (seed 817 spent 2 bombs there and lost the drop at the next room's first hit).
    /// `crate::objectives::GameCompletion::tenth_bomb`.
    pub tenth_off: BTreeSet<MapLocation>,
    /// `min_enemies: [{level, room, count: N}, ...]` (2.0.3.0, the owner, Dec 4, the NSU Room 4:0x31 and the
    /// Breakfast Room 4:0x32: "Only allow bomb dropping if there are 2+ enemies in the room, not 1 (these bomb changes
    /// do NOT affect the 10th bomb streak). Perhaps a min-enemies setting."): in these rooms BOMB is a weapon only
    /// while N or more monsters a bomb is for are alive (`crate::bomb_windows::bomb_worthy_enemies`: no Keese, no
    /// Gel, no Bubble; in 4:0x31 the Vires alone); below N the mode is capped as where the route takes the weapon off
    /// (the wall the step leaves through and the 10th damage-free kill's bomb stay offered).
    /// `crate::objectives::GameCompletion::weapon_bombs_off`.
    pub min_enemies: BTreeMap<MapLocation, u8>,
}

impl BombRules {
    /// The floor under which the route fights for the bombs of `room` ([`BombRules::treasure_below`]), if any; a
    /// `by_need` route's are per step ([`crate::bomb_needs::BombNeed::floor`]).
    pub fn treasure_below_at(&self, room: MapLocation) -> Option<u8> {
        self.treasure_below_rooms.get(&room).copied().or(self.treasure_below)
    }

    /// The route plays a bomb floor ([`BombRules::treasure_below`] or a room's): dropped bombs lying in the room are
    /// shaping targets for every family while Link holds fewer than the bag's maximum, and once the objective is no
    /// fight they are the targets, not the exit, while Link can reach them (`Objective::bag_drops`, `env::objective`;
    /// the owner, Nov 22: "make sure reward shaping pushes him towards bombs unless he's literally at max (8)").
    pub fn fills_the_bag(&self) -> bool {
        self.by_need || self.treasure_below.is_some() || !self.treasure_below_rooms.is_empty()
    }

    /// The `bomb_rules:` entry `v` of the route `route`, whose rooms must be dungeon rooms of its `steps`.
    fn parse(route: &str, v: &Value, steps: &[RouteStep]) -> Result<BombRules, MapError> {
        let what = format!("routes.yaml: bomb_rules: {route}");
        check_keys(
            v,
            &[
                "fights_only",
                "wall_only",
                "by_need",
                "treasure_below",
                "treasure_below_rooms",
                "treasure_wall_only",
                "carrier_targets",
                "bomb_budgets",
                "wall_first_rooms",
                "wall_fight_rooms",
                "tenth_off",
                "min_enemies",
            ],
            &what,
        )?;
        let rooms = |key: &str, keys: &[&str]| -> Result<Vec<(MapLocation, &Value)>, MapError> {
            let Some(list) = get(v, key) else { return Ok(Vec::new()) };
            let Some(list) = list.as_sequence() else {
                return err(format!("{what}: {key} is not a list of rooms ({{level: N, room: '0xNN'}})"));
            };
            list.iter()
                .map(|room| {
                    check_keys(room, keys, &format!("{what}: {key}"))?;
                    let loc = step_location(room)?;
                    if loc.level == 0 || !steps.iter().any(|s| s.location() == loc) {
                        return err(format!("{what}: {key} {loc} is no dungeon room of the route's steps"));
                    }
                    Ok((loc, room))
                })
                .collect()
        };
        let wall_only = rooms("wall_only", &["level", "room", "in_cave"])?.into_iter().map(|(loc, _)| loc).collect();
        let wall_first_rooms =
            rooms("wall_first_rooms", &["level", "room", "in_cave"])?.into_iter().map(|(loc, _)| loc).collect();
        let below = |v: Option<&Value>, key: &str| v.map(|n| as_u8(n, &format!("{what}: {key}"))).transpose();
        let treasure_below = below(get(v, "treasure_below"), "treasure_below")?;
        let treasure_below_rooms = rooms("treasure_below_rooms", &["level", "room", "in_cave", "below"])?
            .into_iter()
            .map(|(loc, room)| match below(get(room, "below"), "treasure_below_rooms: below")? {
                Some(n) => Ok((loc, n)),
                None => err(format!("{what}: treasure_below_rooms {loc} needs `below: N`")),
            })
            .collect::<Result<_, _>>()?;
        let by_need = flag(v, "by_need", &what)?;
        if by_need && (treasure_below.is_some() || get(v, "treasure_below_rooms").is_some()) {
            return err(format!("{what}: by_need sets every room's floor: no treasure_below, no treasure_below_rooms"));
        }
        let budgets = rooms("bomb_budgets", &["level", "room", "in_cave", "cap", "floor"])?
            .into_iter()
            .map(|(loc, room)| {
                match (below(get(room, "cap"), "bomb_budgets: cap")?, below(get(room, "floor"), "bomb_budgets: floor")?) {
                    (Some(cap), Some(floor)) if !by_need => Ok((loc, BombBudget { cap, floor })),
                    // The step's need stands in for the floor (`GameCompletion::bomb_budget`).
                    (Some(cap), None) if by_need => Ok((loc, BombBudget { cap, floor: 0 })),
                    _ if by_need => err(format!("{what}: bomb_budgets {loc} needs `cap: N` and, by_need, no `floor`")),
                    _ => err(format!("{what}: bomb_budgets {loc} needs `cap: N` and `floor: M`")),
                }
            })
            .collect::<Result<_, _>>()?;
        let min_enemies = rooms("min_enemies", &["level", "room", "in_cave", "count"])?
            .into_iter()
            .map(|(loc, room)| match below(get(room, "count"), "min_enemies: count")? {
                Some(n) if n > 0 => Ok((loc, n)),
                Some(_) => err(format!("{what}: min_enemies {loc} needs `count` of at least 1")),
                None => err(format!("{what}: min_enemies {loc} needs `count: N`")),
            })
            .collect::<Result<_, _>>()?;
        Ok(BombRules {
            fights_only: flag(v, "fights_only", &what)?,
            wall_only,
            by_need,
            treasure_below,
            treasure_below_rooms,
            treasure_wall_only: flag(v, "treasure_wall_only", &what)?,
            carrier_targets: flag(v, "carrier_targets", &what)?,
            bomb_budgets: budgets,
            wall_first_rooms,
            wall_fight_rooms: rooms("wall_fight_rooms", &["level", "room", "in_cave"])?
                .into_iter()
                .map(|(loc, _)| loc)
                .collect(),
            tenth_off: rooms("tenth_off", &["level", "room", "in_cave"])?.into_iter().map(|(loc, _)| loc).collect(),
            min_enemies,
        })
    }
}

/// A room's bomb budget ([`BombRules::bomb_budgets`]): at most `cap` weapon bombs a visit, never with `floor` or fewer
/// of Link's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BombBudget {
    pub cap: u8,
    pub floor: u8,
}

/// A route's engine macros (round 40, the fresh generation; decisions 2026-11-23 "The fresh generation's design calls"):
/// routes.yaml's top-level `macros:` maps a route's name to them. A route it doesn't name, or a key it leaves out,
/// plays as 2.0.0.12's team was trained: the networks play these whirlwinds by hand and the dock warps give way.
/// A macro is a fixed button sequence offered as one choice among the family's actions, masked by Link's position
/// only, never by a monster or a shot (the owner: "The model needs to smartly choose to use a macro, not that the
/// macro performs dodging for it").
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Macros {
    /// `whirlwinds: [{level: 0, room: '0xNN'}, ...]`: overworld rooms whose whirlwind step (`exit: recorder`, no dock
    /// warp) RECORDER plays as one macro: the turn to a facing that starts the sequence, every play the index needs on
    /// the first free frame after the last one's freeze, the wait for the pickup (`crate::whirlwind::Warp::Whirlwind`).
    pub whirlwinds: BTreeSet<MapLocation>,
    /// `unaided_docks: true`: the dock warps lose their two give-ways (SWORD S forced while a monster stands below the
    /// dock, WAIT forced while a shot flies) and their plays are offered beside the family's own actions
    /// (`crate::whirlwind::Warp::Dock`'s `unaided`).
    pub unaided_docks: bool,
    /// `ganon_opening: true` (GanonScout, Dec 8; backlog "Ganon 9x42: the opening walk-stab"): on the first decision
    /// of Ganon's fight, Link on the S door's column (`crate::objectives::ganon_opening`), the mask is SWORD W alone and
    /// the executor walks the opening line before the swing (`crate::executor::Executor::ganon_opening`).
    pub ganon_opening: bool,
    /// `whirlwind_spots: true` (the lead, Dec 26, for the 100% route): while the recorder can't be played where Link
    /// stands (a screen edge he came in by: 0:0x52 from N), the whirlwind step's target is the nearest place where it
    /// can, not his own tile (`crate::objectives`' `playable_spot`).
    pub whirlwind_spots: bool,
}

impl Macros {
    /// The `macros:` entry `v` of the route `route`, whose `whirlwinds` must be its steps' whirlwind rooms.
    fn parse(route: &str, v: &Value, steps: &[RouteStep]) -> Result<Macros, MapError> {
        let what = format!("routes.yaml: macros: {route}");
        check_keys(v, &["whirlwinds", "unaided_docks", "ganon_opening", "whirlwind_spots"], &what)?;
        let mut whirlwinds = BTreeSet::new();
        if let Some(list) = get(v, "whirlwinds") {
            let Some(list) = list.as_sequence() else {
                return err(format!("{what}: whirlwinds is not a list of rooms ({{level: 0, room: '0xNN'}})"));
            };
            for room in list {
                check_keys(room, &["level", "room", "in_cave"], &format!("{what}: whirlwinds"))?;
                let loc = step_location(room)?;
                if is_dock_room(loc) || !steps.iter().any(|s| s.location() == loc && s.exit == RECORDER) {
                    return err(format!("{what}: whirlwinds {loc} is no whirlwind step's room of the route (exit \
                                        recorder, no dock warp)"));
                }
                whirlwinds.insert(loc);
            }
        }
        Ok(Macros {
            whirlwinds,
            unaided_docks: flag(v, "unaided_docks", &what)?,
            ganon_opening: flag(v, "ganon_opening", &what)?,
            whirlwind_spots: flag(v, "whirlwind_spots", &what)?,
        })
    }
}

/// A route's cheats beyond the items every route cheats (`crate::cheats`): routes.yaml's top-level `cheats:` maps a
/// route's name to them. A route it doesn't name, or a key it leaves out, cheats none of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cheats {
    /// `blue_candle: true` (the owner, Dec 11, for the 100% route: "let the blue candle go again, but it's now a
    /// cheated +1 of blue candles"): the blue candle's flame of a room, used, is given back on demand where the route
    /// still wants its tree burned (`crate::cheats` "On demand", `crate::objectives::GameCompletion::candle_cheat`),
    /// counted as one cheated candle. Off on every route today (the owner: `d3first` doesn't need it).
    pub blue_candle: bool,
}

impl Cheats {
    /// The `cheats:` entry `v` of the route `route`.
    fn parse(route: &str, v: &Value) -> Result<Cheats, MapError> {
        let what = format!("routes.yaml: cheats: {route}");
        check_keys(v, &["blue_candle"], &what)?;
        Ok(Cheats { blue_candle: flag(v, "blue_candle", &what)? })
    }
}

/// The step a route's `own_models_until: {waypoint: NAME}` marks: the route's one step with that waypoint, on no
/// stretch (both ways of a stretch must fall on one side of it).
fn own_models_step(what: &str, marker: &Value, steps: &[RouteStep]) -> Result<usize, MapError> {
    let what = format!("{what}: own_models_until");
    check_keys(marker, &["waypoint"], &what)?;
    let Some(waypoint) = opt_string(marker, "waypoint", &what)? else {
        return err(format!("{what} needs {{waypoint: NAME}} (the step that waypoint marks)"));
    };
    let marked: Vec<usize> = (0..steps.len()).filter(|&i| steps[i].waypoint.as_deref() == Some(&waypoint)).collect();
    match marked.as_slice() {
        [i] if steps[*i].way.is_none() => Ok(*i),
        [i] => err(format!("{what}: the step of waypoint {waypoint:?} is on stretch {:?}", steps[*i].stretch)),
        [] => err(format!("{what}: no step of the route has waypoint {waypoint:?}")),
        _ => err(format!("{what}: waypoint {waypoint:?} marks {} steps of the route ({marked:?}), not one",
                         marked.len())),
    }
}

/// The stretches of a route's steps (consecutive steps of one stretch name: the clip way's, then the plain way's).
pub fn stretches_of(steps: &[RouteStep]) -> Vec<Stretch> {
    let mut out: Vec<Stretch> = Vec::new();
    for (i, step) in steps.iter().enumerate() {
        let (Some(name), Some(way)) = (&step.stretch, step.way) else {
            continue;
        };
        if out.last().is_none_or(|s| s.name != *name || s.rejoin != i) {
            out.push(Stretch { name: name.clone(), clips: i..i, plain: i..i, rejoin: i });
        }
        let s = out.last_mut().expect("pushed");
        match way {
            Way::Clips => s.clips = s.clips.start..i + 1,
            Way::Plain if s.plain.is_empty() => s.plain = i..i + 1,
            Way::Plain => s.plain = s.plain.start..i + 1,
        }
        s.rejoin = i + 1;
    }
    out
}

/// Each step's visit: which visit of the route to the step's room, entered from the step's side, it is (1 the first).
/// Start-state names spell a later visit (`docs/architecture.md` "Start states"), so the route enters a room the same
/// way more than once with each visit's own states.  A visit counts the earlier steps entering the room from that
/// side, except the other way of the step's own stretch (its `parts` step is the same visit on the other way), a step
/// right after one entering the room the same way (another target of the same visit: clips-gauntlet), and (round 26)
/// the plain way's step of an earlier stretch whose clip way enters the room that way too: a run takes one of them
/// (the leg to Dungeon 7's 0x55 from N after the coast stretch's is its second visit).
pub fn route_visits(steps: &[RouteStep]) -> Vec<u32> {
    let stretches = stretches_of(steps);
    (0..steps.len()).map(|i| visit_at(steps, &stretches, i, &steps[i])).collect()
}

/// The visit `step` is at `index` of `steps` ([`route_visits`]): `step` is the route's step there, or an alternate
/// standing in for it.
pub fn visit_at(steps: &[RouteStep], stretches: &[Stretch], index: usize, step: &RouteStep) -> u32 {
    let same = |s: &RouteStep| s.location() == step.location() && s.entry == step.entry;
    let begins = |j: usize| j == 0 || !same(&steps[j - 1]);
    let other_way = |j: usize| {
        stretches.iter().any(|s| matches!((s.way_of(index), s.way_of(j)), (Some(a), Some(b)) if a != b))
    };
    let both_ways = |j: usize| {
        stretches.iter().any(|s| {
            s.way_of(j) == Some(Way::Plain)
                && s.way_of(index).is_none()
                && s.clips.clone().any(|k| same(&steps[k]) && begins(k))
        })
    };
    let earlier = (0..index).filter(|&j| same(&steps[j]) && begins(j) && !other_way(j) && !both_ways(j)).count();
    (earlier + usize::from(begins(index))).max(1) as u32
}

/// Per route: its start-state namespace ([`GameMap::namespaces`]), its own runs' cutoff
/// ([`GameMap::own_models_until`]), its item rule ([`GameMap::item_rules`]), its bomb rules
/// ([`GameMap::bomb_rules`]), its macros ([`GameMap::macros`]) and its cheats ([`GameMap::cheats`]).
#[derive(Clone, Default)]
struct RouteTables {
    namespaces: HashMap<String, String>,
    own_models: HashMap<String, usize>,
    items: HashMap<String, ItemRule>,
    default_states: BTreeSet<String>,
    bomb_rules: HashMap<String, BombRules>,
    macros: HashMap<String, Macros>,
    cheats: HashMap<String, Cheats>,
}

fn parse_routes(text: &str) -> Result<(Routes, Vec<Alternate>, RouteTables), MapError> {
    let data: Value =
        serde_yaml_ng::from_str(text).map_err(|e| MapError(format!("routes.yaml: {e}")))?;
    let map = data
        .as_mapping()
        .ok_or_else(|| MapError("routes.yaml: not a mapping".into()))?;
    let mut blocks: Blocks = HashMap::new();
    if let Some(map) = get(&data, "blocks") {
        let Some(map) = map.as_mapping() else {
            return err("routes.yaml: blocks is not a mapping of names to lists of steps");
        };
        for (name, list) in map {
            let (Some(name), Some(list)) = (name.as_str(), list.as_sequence().filter(|l| !l.is_empty())) else {
                return err(format!("routes.yaml: blocks: {name:?} is not a name with a non-empty list of steps"));
            };
            blocks.insert(name, list.as_slice());
        }
    }
    let mut routes = IndexMap::new();
    let mut tables = RouteTables::default();
    for (name, value) in map {
        let Some(name) = name.as_str() else {
            return err(format!("routes.yaml: a top-level key that isn't a name: {name:?}"));
        };
        if matches!(name, "alternates" | "families" | "blocks" | "bomb_rules" | "macros" | "cheats") {
            continue;
        }
        let (steps, ns, own) = parse_route(name, value, &routes, &tables, &blocks)?;
        routes.insert(name.to_owned(), steps);
        if let Some(ns) = ns {
            tables.namespaces.insert(name.to_owned(), ns);
        }
        if let Some(own) = own {
            tables.own_models.insert(name.to_owned(), own);
        }
        if let Some(rule) = route_item_rule(name, value, &tables)? {
            tables.items.insert(name.to_owned(), rule);
        }
        if route_default_states(name, value, &tables)? {
            tables.default_states.insert(name.to_owned());
        }
    }
    if let Some(rules) = get(&data, "bomb_rules") {
        let Some(rules) = rules.as_mapping() else {
            return err("routes.yaml: bomb_rules is not a mapping of route names to their rules");
        };
        for (name, v) in rules {
            let Some(steps) = name.as_str().and_then(|n| routes.get(n)) else {
                return err(format!("routes.yaml: bomb_rules: {name:?} is no route"));
            };
            let name = name.as_str().expect("a route's name");
            tables.bomb_rules.insert(name.to_owned(), BombRules::parse(name, v, steps)?);
        }
    }
    if let Some(macros) = get(&data, "macros") {
        let Some(macros) = macros.as_mapping() else {
            return err("routes.yaml: macros is not a mapping of route names to their macros");
        };
        for (name, v) in macros {
            let Some(steps) = name.as_str().and_then(|n| routes.get(n)) else {
                return err(format!("routes.yaml: macros: {name:?} is no route"));
            };
            let name = name.as_str().expect("a route's name");
            tables.macros.insert(name.to_owned(), Macros::parse(name, v, steps)?);
        }
    }
    if let Some(cheats) = get(&data, "cheats") {
        let Some(cheats) = cheats.as_mapping() else {
            return err("routes.yaml: cheats is not a mapping of route names to their cheats");
        };
        for (name, v) in cheats {
            let Some(name) = name.as_str().filter(|n| routes.contains_key(*n)) else {
                return err(format!("routes.yaml: cheats: {name:?} is no route"));
            };
            tables.cheats.insert(name.to_owned(), Cheats::parse(name, v)?);
        }
    }
    let included: std::collections::HashSet<&str> = map
        .values()
        .filter_map(Value::as_sequence)
        .chain(map.values().filter_map(|v| get(v, "steps")).filter_map(Value::as_sequence))
        .flatten()
        .filter_map(|v| get(v, "include").and_then(Value::as_str))
        .collect();
    if let Some(unused) = blocks.keys().filter(|name| !included.contains(*name)).min() {
        return err(format!("routes.yaml: block {unused:?} is included by no route"));
    }
    let mut alternates = Vec::new();
    if let Some(list) = get(&data, "alternates") {
        let Some(list) = list.as_sequence() else {
            return err("routes.yaml: alternates is not a list");
        };
        for alt in list {
            check_keys(alt, &["replaces", "with", "note"], "routes.yaml alternate")?;
            let steps = |key: &str| -> Result<&[Value], MapError> {
                alt[key]
                    .as_sequence()
                    .map(Vec::as_slice)
                    .ok_or_else(|| MapError(format!("routes.yaml alternate: needs a {key} list")))
            };
            let replaces = steps("replaces")?;
            for room in replaces {
                check_keys(room, &["level", "room", "in_cave"], "routes.yaml alternate replaces")?;
            }
            alternates.push(Alternate {
                replaces: replaces.iter().map(step_location).collect::<Result<_, _>>()?,
                with: steps("with")?.iter().map(parse_step).collect::<Result<_, _>>()?,
            });
        }
    }
    Ok((routes, alternates, tables))
}

/// game.yaml's rooms as every route plays them (the entries without `routes:`), and per route the rooms it plays
/// otherwise (phase X): an entry with `routes: [NAME, ...]` is the room as those routes play it. Where a base entry
/// lists the room, the routes' entry patches it (its keys replace the base's; `exits:` adds or replaces exits by
/// key); else it is a room only those routes know (a cave only they enter). `d2first` keeps the game data it was
/// trained on, while `d3first` knows the rooms it plays that `d2first` never did (their caves, their bomb need, their
/// family tags).
fn parse_rooms(text: &str) -> Result<(IndexMap<MapLocation, GameRoom>, RouteRooms), MapError> {
    let data: Value =
        serde_yaml_ng::from_str(text).map_err(|e| MapError(format!("game.yaml: {e}")))?;
    let Some(list) = data.get("rooms").and_then(Value::as_sequence) else {
        return err("game.yaml: needs a `rooms:` list");
    };
    let mut rooms = IndexMap::new();
    let mut bases: HashMap<MapLocation, &Value> = HashMap::new();
    let mut patches = Vec::new();
    for entry in list {
        if get(entry, "routes").is_some() {
            patches.push(entry);
            continue;
        }
        let (loc, room) = parse_room(entry)?;
        if rooms.insert(loc, room).is_some() {
            return err(format!("game.yaml room {loc}: listed twice"));
        }
        bases.insert(loc, entry);
    }
    let mut overlays = RouteRooms::new();
    for entry in patches {
        let (loc, what) = room_location(entry)?;
        let names = get(entry, "routes")
            .and_then(Value::as_sequence)
            .filter(|names| !names.is_empty())
            .and_then(|names| names.iter().map(|n| n.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>())
            .ok_or_else(|| MapError(format!("{what}: routes must be a list of route names")))?;
        let mut merged = bases.get(&loc).map_or_else(|| entry.clone(), |base| patched(base, entry));
        if let Some(map) = merged.as_mapping_mut() {
            map.remove("routes");
        }
        let (_, room) = parse_room(&merged)?;
        for name in names {
            if overlays.entry(name.clone()).or_default().insert(loc, room.clone()).is_some() {
                return err(format!("{what}: listed twice for route {name}"));
            }
        }
    }
    Ok((rooms, overlays))
}

/// `base` (a game.yaml room entry) with a route's entry `patch` applied: its keys replace the base's, its `exits`
/// are added to the base's by key.
fn patched(base: &Value, patch: &Value) -> Value {
    let mut merged = base.clone();
    let (Some(into), Some(from)) = (merged.as_mapping_mut(), patch.as_mapping()) else {
        return merged;
    };
    for (key, value) in from {
        match (key.as_str(), into.get_mut(key).and_then(Value::as_mapping_mut), value.as_mapping()) {
            (Some("exits"), Some(exits), Some(more)) => {
                for (name, exit) in more {
                    exits.insert(name.clone(), exit.clone());
                }
            }
            _ => {
                into.insert(key.clone(), value.clone());
            }
        }
    }
    merged
}

/// A game.yaml room entry's location, and how errors name the room.
fn room_location(entry: &Value) -> Result<(MapLocation, String), MapError> {
    let level = as_u8(&entry["level"], "level")?;
    let room_id = hex(&entry["location"], &format!("game.yaml room on level {level}: location"))?;
    let what = format!("game.yaml room {level}:{room_id:#04x}");
    let loc = MapLocation::new(level, room_id, flag(entry, "in_cave", &what)?);
    Ok((loc, format!("game.yaml room {loc}")))
}

fn parse_room(entry: &Value) -> Result<(MapLocation, GameRoom), MapError> {
    {
        let (loc, what) = room_location(entry)?;
        let mut exits = IndexMap::new();
        if let Some(map) = get(entry, "exits") {
            let Some(map) = map.as_mapping() else {
                return err(format!("{what}: exits must be a mapping"));
            };
            for (dir, dest) in map {
                let dir = match dir.as_str() {
                    Some(d) if EXIT_NAMES.contains(&d) => d.to_owned(),
                    _ => return err(format!("{what}: exit {dir:?} is not one of {}", EXIT_NAMES.join(", "))),
                };
                let exit_what = format!("{what} exit {dir}");
                check_keys(dest, &EXIT_KEYS, &exit_what)?;
                let destination = MapLocation::new(
                    as_u8(&dest["level"], &format!("{exit_what}: level"))?,
                    hex(&dest["location"], &format!("{exit_what}: location"))?,
                    flag(dest, "in_cave", &exit_what)?,
                );
                // The shortcut cave's exits are its three stairs (`crate::rocks::SHORTCUT_EXITS`), each to the room the
                // game's list gives.
                if loc.level == 0
                    && loc.in_cave
                    && let Some(room) = crate::rocks::shortcut_exit_room(loc.value, &dir)
                    && destination != MapLocation::new(0, room, false)
                {
                    return err(format!("{exit_what}: the shortcut cave's stairs lead to 0:{room:#04x}, not {destination}"));
                }
                let span = get(dest, "span").map(|s| pair(s, &format!("{exit_what}: span"))).transpose()?;
                let locked = flag(dest, "locked", &exit_what)?;
                let wrap = flag(dest, "wrap", &exit_what)?;
                if wrap && (loc.level != 0 || loc.in_cave || dir != "W" || span.is_none()) {
                    return err(format!(
                        "{exit_what}: wrap needs an overworld room's W exit with a span (the rows the wrap exit is safe on)"
                    ));
                }
                let wrap_in = get(dest, "wrap_in").map(|s| pair(s, &format!("{exit_what}: wrap_in"))).transpose()?;
                if wrap_in.is_some() && (loc.level != 0 || loc.in_cave || !matches!(dir.as_str(), "W" | "E") || wrap) {
                    return err(format!(
                        "{exit_what}: wrap_in needs an overworld room's W or E exit that isn't a wrap exit"
                    ));
                }
                let wrap_way = get(dest, "wrap_way").map(|s| pair(s, &format!("{exit_what}: wrap_way"))).transpose()?;
                if wrap_way.is_some()
                    && (loc.level != 0
                        || loc.in_cave
                        || !matches!(dir.as_str(), "W" | "E")
                        || wrap
                        || wrap_in.is_some())
                {
                    return err(format!(
                        "{exit_what}: wrap_way needs an overworld room's W or E exit, no wrap and no wrap_in"
                    ));
                }
                let keep_out = flag(dest, "keep_out", &exit_what)?;
                if keep_out && (loc.level == 0 || loc.in_cave || dir == "cave") {
                    return err(format!("{exit_what}: keep_out is a dungeon room's doorway (N, S, E, W)"));
                }
                let never_opens = flag(dest, "never_opens", &exit_what)?;
                if never_opens && (loc.level == 0 || loc.in_cave || dir == "cave") {
                    return err(format!("{exit_what}: never_opens is a dungeon room's doorway (N, S, E, W)"));
                }
                let hud = flag(dest, "hud", &exit_what)?;
                if hud && (loc.level != 0 || loc.in_cave || !matches!(dir.as_str(), "W" | "E") || !flag(entry, "hud", &what)?) {
                    return err(format!("{exit_what}: hud needs a W or E exit of an overworld room with `hud: true`"));
                }
                exits.insert(
                    dir.clone(),
                    RoomExit {
                        direction: dir,
                        destination,
                        locked,
                        span,
                        bomb_wall: false,
                        raft: false,
                        dock: None,
                        wrap,
                        wrap_in,
                        wrap_way,
                        shutter: flag(dest, "shutter", &exit_what)?,
                        keep_out,
                        never_opens,
                        hud,
                    },
                );
            }
        }
        // Raft crossings are exits too (a route may sail), marked so path searches can leave them out.
        if let Some(map) = get(entry, "raft_exits") {
            let Some(map) = map.as_mapping() else {
                return err(format!("{what}: raft_exits must be a mapping"));
            };
            for (dir, dest) in map {
                let dir = match dir.as_str() {
                    Some(d) if DIRECTIONS.contains(&d) => d.to_owned(),
                    _ => return err(format!("{what}: raft exit {dir:?} is not one of {}", DIRECTIONS.join(", "))),
                };
                let exit_what = format!("{what} raft exit {dir}");
                check_keys(dest, &RAFT_EXIT_KEYS, &exit_what)?;
                if exits.contains_key(&dir) {
                    return err(format!("{exit_what}: {dir} is a walking exit already"));
                }
                let destination = MapLocation::new(
                    as_u8(&dest["level"], &format!("{exit_what}: level"))?,
                    hex(&dest["location"], &format!("{exit_what}: location"))?,
                    false,
                );
                exits.insert(
                    dir.clone(),
                    RoomExit {
                        direction: dir,
                        destination,
                        locked: false,
                        span: None,
                        bomb_wall: false,
                        raft: true,
                        dock: tile(get(dest, "dock"), &format!("{exit_what}: dock"))?,
                        wrap: false,
                        wrap_in: None,
                        wrap_way: None,
                        shutter: false,
                        keep_out: false,
                        never_opens: false,
                        hud: false,
                    },
                );
            }
        }
        let mut enemies = IndexMap::new();
        if let Some(map) = get(entry, "enemies") {
            let Some(map) = map.as_mapping() else {
                return err(format!("{what}: enemies must be a mapping"));
            };
            for (k, v) in map {
                let (Some(name), Some(count)) = (k.as_str(), v.as_i64()) else {
                    return err(format!("{what}: enemies: {k:?}: {v:?} is not a name and a count"));
                };
                enemies.insert(name.to_owned(), count);
            }
        }
        let bomb_walls = match get(entry, "bomb_walls") {
            None => Vec::new(),
            Some(walls) => walls
                .as_sequence()
                .and_then(|s| s.iter().map(|x| x.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>())
                .ok_or_else(|| MapError(format!("{what}: bomb_walls must be a list of exit names")))?,
        };
        // One convention: every bombable wall is also an exit (game.yaml "Exit conventions").
        for wall in &bomb_walls {
            let Some(exit) = exits.get_mut(wall) else {
                return err(format!("{what}: bomb wall {wall} is not an exit (a bombable wall is an exit too)"));
            };
            exit.bomb_wall = true;
        }
        let maze = parse_maze(entry, loc)?;
        if let Some(maze) = maze {
            for exit in exits.values() {
                if Direction::from_exit(&exit.direction).is_some_and(|d| d != maze.free) && exit.destination != loc {
                    return err(format!(
                        "{loc}: maze exit {} must loop back into the room (the sequence is `maze:`)",
                        exit.direction
                    ));
                }
            }
            exits.insert(
                MAZE_EXIT.to_owned(),
                RoomExit {
                    direction: MAZE_EXIT.to_owned(),
                    destination: maze.destination,
                    locked: false,
                    span: None,
                    bomb_wall: false,
                    raft: false,
                    dock: None,
                    wrap: false,
                    wrap_in: None,
                    wrap_way: None,
                    shutter: false,
                    keep_out: false,
                    never_opens: false,
                    hud: false,
                },
            );
        }
        let name = opt_string(entry, "name", &what)?;
        if name.as_deref().is_some_and(|n| n.trim().is_empty() || n.trim() != n) {
            return err(format!("{what}: name must be text without spaces around it, got {name:?}"));
        }
        let push_block_opens = match opt_string(entry, "push_block_opens", &what)? {
            None => None,
            Some(d) => Some(
                Direction::from_exit(&d)
                    .filter(|_| exits.contains_key(&d))
                    .ok_or_else(|| MapError(format!("{what}: push_block_opens {d:?} is not a door of the room")))?,
            ),
        };
        let room = GameRoom {
            location: loc,
            name,
            exits,
            enemies,
            treasure: opt_string(entry, "treasure", &what)?,
            bomb_walls,
            specialist: opt_string(entry, "specialist", &what)?,
            requires_bombs: flag(entry, "requires_bombs", &what)?,
            bomb_weapon: {
                let weapon = flag(entry, "bomb_weapon", &what)?;
                if weapon && !flag(entry, "requires_bombs", &what)? {
                    return err(format!("{what}: bomb_weapon needs requires_bombs"));
                }
                weapon
            },
            arrow_weapon: flag(entry, "arrow_weapon", &what)?,
            no_boomerang: flag(entry, "no_boomerang", &what)?,
            requires_rupees: {
                let rupees =
                    get(entry, "requires_rupees").map(|v| as_u8(v, &format!("{loc} requires_rupees"))).transpose()?;
                // A purchase is an overworld shop's; a dungeon's rupees are the arrows' (on demand at 0, cheats.rs).
                if rupees.is_some() && loc.level != 0 {
                    return err(format!("{what}: requires_rupees is an overworld room's (a shop the route buys from)"));
                }
                rupees
            },
            bomb_secret: tile(get(entry, "bomb_secret"), &format!("{what}: bomb_secret"))?,
            treasure_tile: tile(get(entry, "treasure_tile"), &format!("{what}: treasure_tile"))?,
            push_block: match get(entry, "push_block") {
                None => Vec::new(),
                Some(list) => list
                    .as_sequence()
                    .ok_or_else(|| MapError(format!("{what}: push_block must be a list of directions")))?
                    .iter()
                    .map(|d| {
                        d.as_str()
                            .and_then(Direction::from_exit)
                            .ok_or_else(|| MapError(format!("{loc}: push_block: bad direction {d:?}")))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            },
            push_block_opens,
            maze,
            trigger: opt_string(entry, "trigger", &what)?,
            dark: flag(entry, "dark", &what)?,
            hud: {
                let hud = flag(entry, "hud", &what)?;
                if hud && (loc.level != 0 || loc.in_cave) {
                    return err(format!("{what}: hud is an overworld room's (the band past its screen bounds)"));
                }
                // The band's path search keeps no ladder rules (`crate::room::Room::with_hud`).
                if hud && crate::room::OW_LADDER_ROOMS.contains(&loc.value) {
                    return err(format!("{what}: hud in a room where the game lays the ladder"));
                }
                hud
            },
            path_costs: path_costs(entry, &what)?,
            secret: secret(entry, loc, &what)?,
            requires_pieces: get(entry, "requires_pieces")
                .map(|v| as_u8(v, &format!("{loc} requires_pieces")))
                .transpose()?,
        };
        // Unknown keys last: a missing required block (`maze:`) gets its own message first.
        check_keys(entry, &ROOM_KEYS, &what)?;
        Ok((loc, room))
    }
}

/// The [`Secret`] of a game.yaml room's `entrance:` block (`how: armos`, `how: recorder` or, in a room with a `cave`
/// exit, `how: push` (0x21's gravestone, round 27; the bracelet's rock in a shortcut room) or `how: burn` (0x6d's tree,
/// round 28); with its `tile`); None for the other ways in (open, bomb: `bomb_secret`, the pushed rocks and burned
/// trees of rooms no route enters) and for rooms without the block.
fn secret(entry: &Value, loc: MapLocation, what: &str) -> Result<Option<Secret>, MapError> {
    let Some(entrance) = get(entry, "entrance") else {
        return Ok(None);
    };
    let how = opt_string(entrance, "how", &format!("{what}: entrance"))?;
    let make: fn(Tile) -> Secret = match how.as_deref() {
        Some("armos") => Secret::Armos,
        Some("recorder") => Secret::Recorder,
        Some("push") if get(entry, "exits").is_some_and(|e| get(e, "cave").is_some()) => {
            if crate::rocks::Q1_ROCK_ROOMS.contains(&loc.value) { Secret::Rock } else { Secret::Push }
        }
        Some("burn") if get(entry, "exits").is_some_and(|e| get(e, "cave").is_some()) => Secret::Burn,
        _ => return Ok(None),
    };
    if loc.level != 0 || loc.in_cave {
        return err(format!("{what}: an entrance `how: {}` is an overworld room's", how.unwrap_or_default()));
    }
    let tile = tile(get(entrance, "tile"), &format!("{what}: entrance tile"))?
        .ok_or_else(|| MapError(format!("{what}: entrance `how: {}` needs its `tile`", how.unwrap_or_default())))?;
    Ok(Some(make(tile)))
}

/// game.yaml `maze:` (`sequence`, `destination`, `free`), which must match the built-in [`MAZES`] entry: every maze
/// room has the block and no other room does.
fn parse_maze(entry: &Value, loc: MapLocation) -> Result<Option<&'static Maze>, MapError> {
    let builtin = Maze::at(loc);
    let Some(block) = get(entry, "maze") else {
        return match builtin {
            Some(_) => err(format!("{loc}: a maze room needs its game.yaml `maze:` block")),
            None => Ok(None),
        };
    };
    let Some(maze) = builtin else {
        return err(format!("{loc}: `maze:` on a room that isn't a maze (asm:Maze_CheckStep: 0x1b, 0x61)"));
    };
    let direction = |v: &Value| {
        v.as_str()
            .and_then(Direction::from_exit)
            .ok_or_else(|| MapError(format!("{loc}: maze: bad direction {v:?}")))
    };
    let sequence = get(block, "sequence")
        .and_then(Value::as_sequence)
        .map(|s| s.iter().map(direction).collect::<Result<Vec<_>, _>>())
        .transpose()?
        .unwrap_or_default();
    let destination = get(block, "destination")
        .map(|d| -> Result<MapLocation, MapError> {
            Ok(MapLocation::new(
                as_u8(&d["level"], "maze destination level")?,
                hex(&d["location"], "maze destination location")?,
                false,
            ))
        })
        .transpose()?;
    let free = get(block, "free").map(direction).transpose()?;
    if sequence != maze.sequence || destination != Some(maze.destination) || free != Some(maze.free) {
        return err(format!(
            "{loc}: game.yaml maze (sequence {sequence:?}, destination {destination:?}, free {free:?}) disagrees with \
             asm:Maze_CheckStep ({:?}, {}, {:?})",
            maze.sequence, maze.destination, maze.free
        ));
    }
    Ok(Some(maze))
}

/// (room, keys held, collected key rooms bitmask).
type SearchState = (MapLocation, i32, u64);

impl GameMap {
    /// The bundled game.yaml and routes.yaml.
    pub fn builtin() -> GameMap {
        GameMap::from_yaml(GAME_YAML, ROUTES_YAML).expect("bundled game.yaml/routes.yaml are valid")
    }

    /// Loads `game.yaml` and `routes.yaml` from a directory.
    pub fn load(dir: &Path) -> Result<GameMap, MapError> {
        let read = |name: &str| {
            std::fs::read_to_string(dir.join(name))
                .map_err(|e| MapError(format!("{}: {e}", dir.join(name).display())))
        };
        GameMap::from_yaml(&read("game.yaml")?, &read("routes.yaml")?)
    }

    pub fn from_yaml(game: &str, routes: &str) -> Result<GameMap, MapError> {
        let (rooms, mut overlays) = parse_rooms(game)?;
        let (routes, alternates, tables) = parse_routes(routes)?;
        // The rooms of a route the routes.yaml lacks (a test's own routes beside the bundled game.yaml) go unused.
        overlays.retain(|route, _| routes.contains_key(route));
        let mut route_maps = BTreeMap::new();
        for (route, own) in overlays {
            let mut played = rooms.clone();
            played.extend(own);
            let map = GameMap::assemble(played, routes.clone(), alternates.clone(), tables.clone(), |r| r == route)?;
            route_maps.insert(route, Arc::new(map));
        }
        let mut map = GameMap::assemble(rooms, routes, alternates, tables, |r| !route_maps.contains_key(r))?;
        map.route_maps = route_maps;
        Ok(map)
    }

    /// The map of `rooms` with every route's tables; the steps of the routes `checked` selects (and the alternates)
    /// are checked against these rooms (a route with rooms of its own is checked in its own map).
    fn assemble(
        rooms: IndexMap<MapLocation, GameRoom>,
        routes: Routes,
        alternates: Vec<Alternate>,
        tables: RouteTables,
        checked: impl Fn(&str) -> bool,
    ) -> Result<GameMap, MapError> {
        let steps = routes
            .iter()
            .filter(|(name, _)| checked(name))
            .flat_map(|(name, steps)| steps.iter().map(move |s| (name.as_str(), s)));
        let alternate_steps = alternates.iter().flat_map(|a| a.with.iter().map(|s| ("alternates", s)));
        for (route, step) in steps.chain(alternate_steps) {
            let at = format!("routes.yaml: {route}: step {} {}", step.location(), step.entry);
            let Some(room) = rooms.get(&step.location()) else {
                return err(format!("{at}: game.yaml has no such room"));
            };
            for (key, exit) in [("exit", Some(&step.exit)), ("retreat", step.retreat.as_ref())] {
                if let Some(exit) = exit
                    && EXIT_NAMES.contains(&exit.as_str())
                    && !room.exits.contains_key(exit)
                {
                    return err(format!(
                        "{at}: {key} {exit} is not an exit of the room (game.yaml has {:?})",
                        room.exits.keys().collect::<Vec<_>>()
                    ));
                }
            }
            if step.exit == "triforce" && room.treasure.as_deref() != Some("triforce") {
                return err(format!("{at}: exit triforce, but the room's treasure is {:?}", room.treasure));
            }
            // A purchase is made in an overworld shop's cave whose treasure is the ware; the candle is a cellar's.
            if let Some(kind) = step.waypoint.as_deref() {
                if let Some((_, ware)) = PURCHASES.iter().find(|(k, _)| *k == kind)
                    && (step.level != 0 || !step.in_cave || room.treasure.as_deref() != Some(ware))
                {
                    return err(format!(
                        "{at}: waypoint {kind} buys {ware} in an overworld cave whose treasure it is (game.yaml has {:?})",
                        room.treasure
                    ));
                }
                if kind == "sword"
                    && (step.level != 0 || !step.in_cave || !room.treasure.as_deref().is_some_and(|t| t.ends_with("-sword")))
                {
                    return err(format!(
                        "{at}: waypoint sword takes a sword in an overworld cave whose treasure it is (game.yaml has {:?})",
                        room.treasure
                    ));
                }
                if kind == "candle" && !room.treasure.as_deref().is_some_and(|t| t.ends_with("candle")) {
                    return err(format!("{at}: waypoint candle, but the room's treasure is {:?}", room.treasure));
                }
                for (name, treasure) in [
                    ("ring", "red-ring"),
                    ("silver-arrow", "silver-arrow"),
                    ("wand", "wand"),
                    ("book", "book"),
                    ("magic-key", "magic-key"),
                ] {
                    if kind == name && (!step.in_cave || room.treasure.as_deref() != Some(treasure)) {
                        return err(format!(
                            "{at}: waypoint {name} takes {treasure} in the cellar whose treasure it is (game.yaml has {:?})",
                            room.treasure
                        ));
                    }
                }
                if kind == "letter" && (step.level != 0 || !step.in_cave || room.treasure.as_deref() != Some("letter")) {
                    return err(format!(
                        "{at}: waypoint letter takes the letter in the overworld cave whose treasure it is (game.yaml has {:?})",
                        room.treasure
                    ));
                }
                if kind == "bomb-upgrade" && (step.level == 0 || step.in_cave) {
                    return err(format!("{at}: waypoint bomb-upgrade is a dungeon room's (the more-bombs man's)"));
                }
            }
            if step.banked_kills.is_some() && (step.level == 0 || step.in_cave) {
                return err(format!("{at}: banked_kills is a dungeon room's (LevelKillCounts)"));
            }
            // `$0F` is the game's own "all dead" (asm:RoomHistory_SaveKillCountUW).
            if step.banked_kills.is_some_and(|k| !(1..=15).contains(&k)) {
                return err(format!("{at}: banked_kills must be 1-15, got {:?}", step.banked_kills));
            }
            if let Some(clear) = step.clear {
                check_clear(&at, step, room, clear)?;
            }
            // A maze room is left by its free edge or by its sequence (`exit: maze`); its other edges only loop back.
            let maze = room.maze;
            if step.exit == MAZE_EXIT && maze.is_none() {
                return err(format!("{at}: exit maze, but the room is no maze (asm:Maze_CheckStep: 0x1b, 0x61)"));
            }
            let Some(maze) = maze else {
                continue;
            };
            if Direction::from_exit(&step.exit).is_some_and(|d| d != maze.free) {
                return err(format!(
                    "routes.yaml: {route}: a step leaves the maze {} through {:?}, an edge that loops back into it; \
                     the way out is `exit: maze` (the sequence {:?} into {}) or the free edge {:?}",
                    maze.room, step.exit, maze.sequence, maze.destination, maze.free
                ));
            }
        }
        for (route, steps) in &routes {
            check_whirlwinds(route, steps)?;
        }
        for (route, steps) in &routes {
            check_ends(route, steps)?;
        }
        // A room whose wall the route bombs before the room's bombs holds bombs and is left through its own bomb wall.
        for (route, rules) in tables.bomb_rules.iter().filter(|(name, _)| checked(name)) {
            for &loc in &rules.wall_first_rooms {
                let room = &rooms[&loc];
                let through_wall = routes[route].iter().any(|s| s.location() == loc && room.bomb_walls.contains(&s.exit));
                if room.treasure.as_deref() != Some("bombs") || !through_wall {
                    return err(format!(
                        "routes.yaml: bomb_rules: {route}: wall_first_rooms {loc} needs a room whose treasure is bombs \
                         (game.yaml has {:?}) and a step leaving it through one of its bomb walls {:?}",
                        room.treasure, room.bomb_walls
                    ));
                }
            }
            // A room whose wall the route bombs before its fight is left through its own bomb wall.
            for &loc in &rules.wall_fight_rooms {
                let room = &rooms[&loc];
                if !routes[route].iter().any(|s| s.location() == loc && room.bomb_walls.contains(&s.exit)) {
                    return err(format!(
                        "routes.yaml: bomb_rules: {route}: wall_fight_rooms {loc} needs a step leaving it through one \
                         of its bomb walls {:?}",
                        room.bomb_walls
                    ));
                }
            }
        }
        let stretches: HashMap<String, Vec<Stretch>> =
            routes.iter().map(|(name, steps)| (name.clone(), stretches_of(steps))).collect();
        for (route, list) in stretches.iter().filter(|(name, _)| checked(name)) {
            check_stretch_ways(route, &routes[route], list, &rooms)?;
        }
        let visits = routes.iter().map(|(name, steps)| (name.clone(), route_visits(steps))).collect();
        let plays_band = rooms.values().any(|room| room.hud);
        let pushes_rocks = rooms.values().any(|room| matches!(room.secret, Some(Secret::Rock(_))));
        let mut map = GameMap {
            rooms,
            plays_band,
            pushes_rocks,
            routes,
            stretches,
            visits,
            alternates,
            route_ranks: HashMap::new(),
            namespaces: tables.namespaces,
            own_models_until: tables.own_models,
            item_rules: tables.items,
            default_states: tables.default_states,
            bomb_rules: tables.bomb_rules,
            macros: tables.macros,
            cheats: tables.cheats,
            route_maps: BTreeMap::new(),
        };
        map.route_ranks = map
            .routes
            .iter()
            .flat_map(|(name, steps)| [true, false].map(|clips| ((name.clone(), clips), map.route_ranks(steps, clips))))
            .collect();
        for (route, steps) in map.routes.iter().filter(|(name, _)| checked(name)) {
            crate::objectives::check_route_ways(&map, route, steps).map_err(MapError)?;
            if let Some(&rule) = map.item_rules.get(route) {
                crate::route_items::check_route_items(&map, route, steps, rule).map_err(MapError)?;
            }
        }
        Ok(map)
    }

    /// The map `route` plays: its own (game.yaml rooms with `routes: [route]` over the others), else this one.
    pub fn route_map(self: &Arc<Self>, route: &str) -> Arc<GameMap> {
        self.route_maps.get(route).cloned().unwrap_or_else(|| self.clone())
    }

    /// [`GameMap::route_map`] by reference.
    pub fn for_route(&self, route: &str) -> &GameMap {
        self.route_maps.get(route).map_or(self, |map| map.as_ref())
    }

    /// This map and every route's own map ([`GameMap::route_map`]): what any route plays.
    pub fn played_maps(&self) -> impl Iterator<Item = &GameMap> {
        std::iter::once(self).chain(self.route_maps.values().map(|map| map.as_ref()))
    }

    /// The start-state namespace of `route` (routes.yaml `states:`), None for bare names.
    pub fn namespace(&self, route: &str) -> Option<&str> {
        self.namespaces.get(route).map(String::as_str)
    }

    /// The routes whose start states a task that names no `state_routes` draws, in routes.yaml order: every route
    /// with bare state names (no `states:` namespace) and every route marked `default_states: true`. A route with
    /// its own states and no mark (the 100% route's `hundred`) is drawn only by a task that names it.
    pub fn default_state_routes(&self) -> Vec<&str> {
        self.routes
            .keys()
            .map(String::as_str)
            .filter(|route| self.namespace(route).is_none() || self.default_states.contains(*route))
            .collect()
    }

    /// The policy key of route step `step` played by `family` (round 32): `family@route` ([`route_policy`]) before
    /// the route's `own_models_until` step, where the route's own run plays; else `family`, its default run. On a
    /// route without the key every step is `family` (the route's run, where it has one, plays everywhere). The one
    /// place a step's part is decided: the chain, and through `_native.step_policy` every tool that plays.
    pub fn step_policy(&self, route: &str, step: usize, family: &str) -> String {
        match self.own_models_until.get(route) {
            Some(&until) if step < until => route_policy(family, route),
            _ => family.to_owned(),
        }
    }

    /// The routes whose start states are in namespace `ns` (None: bare names), in routes.yaml order.
    pub fn namespace_routes(&self, ns: Option<&str>) -> Vec<&str> {
        self.routes.keys().map(String::as_str).filter(|r| self.namespace(r) == ns).collect()
    }

    /// A start state's name on `route`: a bare name (`3_7cs_0`) in the route's namespace (`d3first_3_7cs_0`); a name
    /// that already has the route's namespace, `start` and paths as given. A name in another namespace is an error.
    pub fn route_state(&self, route: &str, name: &str) -> Result<String, String> {
        let base = name.rsplit('/').next().unwrap_or(name);
        let named = state_namespace(base);
        let own = self.namespace(route);
        if named.is_some() && named != own {
            return Err(format!(
                "start state '{name}' is in namespace {:?}; route '{route}' has {}",
                named.unwrap_or_default(),
                own.map_or("bare names".to_owned(), |ns| format!("namespace {ns:?}"))
            ));
        }
        if name.contains('/') || named.is_some() || own.is_none() {
            return Ok(name.to_owned());
        }
        Ok(namespaced_state(own, name))
    }

    /// The steps of `route` on the way the clips switch selects (`clips`), with their indices.
    pub fn way_steps<'a>(&'a self, route: &str, clips: bool) -> impl Iterator<Item = (usize, &'a RouteStep)> + 'a {
        self.routes.get(route).into_iter().flatten().enumerate().filter(move |(_, s)| s.on_way(clips))
    }

    /// The stretch of `route` step `index` belongs to, if any.
    pub fn stretch_of(&self, route: &str, index: usize) -> Option<&Stretch> {
        self.stretches.get(route)?.iter().find(|s| s.way_of(index).is_some())
    }

    pub fn get(&self, location: MapLocation) -> Option<&GameRoom> {
        self.rooms.get(&location)
    }

    pub fn get_mut(&mut self, location: MapLocation) -> Option<&mut GameRoom> {
        self.rooms.get_mut(&location)
    }

    pub fn contains(&self, location: MapLocation) -> bool {
        self.rooms.contains_key(&location)
    }

    /// The room is tagged `requires_bombs` (an unknown room isn't).
    pub fn requires_bombs(&self, location: MapLocation) -> bool {
        self.rooms.get(&location).is_some_and(|r| r.requires_bombs)
    }

    /// The room is tagged `bomb_weapon`: its bomb is the weapon, never left out (an unknown room isn't).
    pub fn bomb_weapon(&self, location: MapLocation) -> bool {
        self.rooms.get(&location).is_some_and(|r| r.bomb_weapon)
    }

    /// The room is tagged `arrow_weapon`: its boss dies only to an arrow (an unknown room isn't).
    pub fn arrow_weapon(&self, location: MapLocation) -> bool {
        self.rooms.get(&location).is_some_and(|r| r.arrow_weapon)
    }

    /// The room is tagged `no_boomerang`: BOOMERANG is never offered there (an unknown room isn't).
    pub fn no_boomerang(&self, location: MapLocation) -> bool {
        self.rooms.get(&location).is_some_and(|r| r.no_boomerang)
    }

    /// The room's `requires_rupees` (0 for an unknown or untagged room).
    pub fn requires_rupees(&self, location: MapLocation) -> u8 {
        self.rooms.get(&location).and_then(|r| r.requires_rupees).unwrap_or(0)
    }

    /// Rooms in game.yaml order.
    pub fn rooms(&self) -> &IndexMap<MapLocation, GameRoom> {
        &self.rooms
    }

    /// The maze `location` is, if any ([`MAZES`]).
    pub fn maze(&self, location: MapLocation) -> Option<&'static Maze> {
        self.rooms.get(&location).and_then(|r| r.maze)
    }

    /// The edge Link leaves `from` through toward the neighbouring room `to`: a maze's next sequence direction (given
    /// `MazeStep`, RAM [`MAZE_STEP`]) when `to` is the maze's destination; a dungeon room's game.yaml door out of the
    /// level (round 31: 1:0x73 S, the door trick) by its side, where [`MapLocation::direction_to`] has a level's way
    /// out as N (the triforce's warp, no door); else the side `to` lies on.
    pub fn exit_direction(&self, from: MapLocation, to: MapLocation, maze_step: u8) -> Direction {
        match self.maze(from) {
            Some(maze) if to == maze.destination => maze.next_direction(maze_step),
            _ if from.level != 0 && !from.in_cave && to.level == 0 => self
                .get(from)
                .and_then(|r| r.exits.values().find(|e| e.destination == to))
                .and_then(|e| Direction::from_exit(&e.direction))
                .unwrap_or_else(|| from.direction_to(to)),
            _ => from.direction_to(to),
        }
    }

    pub fn rooms_for_specialist(&self, name: &str) -> Vec<MapLocation> {
        self.rooms
            .values()
            .filter(|r| r.specialist.as_deref() == Some(name))
            .map(|r| r.location)
            .collect()
    }

    pub fn find_rooms_with_treasure(&self, treasure: &str) -> Vec<&GameRoom> {
        self.rooms
            .values()
            .filter(|r| r.treasure.as_deref() == Some(treasure))
            .collect()
    }

    /// Shortest path ignoring locks (99 keys).
    pub fn find_path(&self, start: MapLocation, end: MapLocation) -> Option<Vec<MapLocation>> {
        self.find_route(start, end, 99, &BTreeSet::new(), &BTreeSet::new())
    }

    /// The first of the key-aware shortest paths (both endpoints included), None if unreachable.
    pub fn find_route(
        &self,
        start: MapLocation,
        end: MapLocation,
        keys: i32,
        collected_keys: &BTreeSet<MapLocation>,
        opened_doors: &BTreeSet<(MapLocation, String)>,
    ) -> Option<Vec<MapLocation>> {
        if start == end {
            return Some(vec![start]);
        }
        self.find_all_routes(start, end, keys, collected_keys, opened_doors)
            .into_iter()
            .next()
    }

    /// Every room that starts a key-aware shortest path from `start` to `end`.
    pub fn find_next_rooms(
        &self,
        start: MapLocation,
        end: MapLocation,
        keys: i32,
        collected_keys: &BTreeSet<MapLocation>,
        opened_doors: &BTreeSet<(MapLocation, String)>,
    ) -> BTreeSet<MapLocation> {
        if start == end {
            return BTreeSet::new();
        }
        self.find_all_routes(start, end, keys, collected_keys, opened_doors)
            .into_iter()
            .filter(|p| p.len() > 1)
            .map(|p| p[1])
            .collect()
    }

    fn find_all_routes(
        &self,
        start: MapLocation,
        end: MapLocation,
        mut keys: i32,
        collected_keys: &BTreeSet<MapLocation>,
        opened_doors: &BTreeSet<(MapLocation, String)>,
    ) -> Vec<Vec<MapLocation>> {
        let mut key_rooms: Vec<MapLocation> = self
            .rooms
            .values()
            .filter(|r| r.treasure.as_deref() == Some("key"))
            .map(|r| r.location)
            .collect();
        key_rooms.sort_by_key(|l| (l.level, l.value));
        assert!(key_rooms.len() <= 64, "too many key rooms for the bitmask");
        let key_bit = |loc: MapLocation| {
            key_rooms
                .iter()
                .position(|&k| k == loc)
                .map_or(0u64, |i| 1u64 << i)
        };
        let mut mask = collected_keys.iter().fold(0u64, |m, &l| m | key_bit(l));
        let start_bit = key_bit(start);
        if start_bit != 0 && mask & start_bit == 0 {
            mask |= start_bit;
            keys += 1;
        }
        let start_state: SearchState = (start, keys, mask);

        // Dijkstra; the heap orders by (cost, push counter) like the Python tuple heap.
        let mut cost_so_far: IndexMap<SearchState, i32> = IndexMap::new();
        let mut parents: HashMap<SearchState, Vec<SearchState>> = HashMap::new();
        cost_so_far.insert(start_state, 0);
        let mut counter = 0u64;
        let mut heap = BinaryHeap::new();
        heap.push(Reverse((0i32, counter, start_state)));
        let mut best: Option<i32> = None;
        while let Some(Reverse((cost, _, state))) = heap.pop() {
            if cost > *cost_so_far.get(&state).unwrap_or(&i32::MAX) {
                continue;
            }
            if best.is_some_and(|b| cost > b) {
                break;
            }
            let (current, cur_keys, collected) = state;
            if current == end {
                best = Some(cost);
                continue;
            }
            let Some(room) = self.rooms.get(&current) else {
                continue;
            };
            for exit in room.exits.values() {
                let destination = self.rooms.get(&exit.destination);
                if exit.destination != end && destination.is_some_and(|d| d.specialist.is_none()) {
                    continue;
                }
                let opened = opened_doors.contains(&(current, exit.direction.clone()));
                // A raft crossing: only once it is "opened" (Link holds the raft).
                if exit.raft && !opened {
                    continue;
                }
                // A wrap exit: a skip, taken only where a route step names it.
                if exit.wrap {
                    continue;
                }
                // Arriving at the target through its `wrap_in` side lands in the part of it cut off from the rest
                // (0x55's W third behind the river, reached from the dock side only by the wrap): not the room the
                // target means. Inputs2051, Dec 18: back from a missed 0x55 dock warp, 0x54's way E led into that
                // part, where the dock can't be reached; S through 0x64 and 0x65 comes in on the dock side.
                if exit.destination == end
                    && destination.is_some_and(|d| {
                        d.exits.values().any(|back| back.destination == current && back.wrap_in.is_some())
                    })
                {
                    continue;
                }
                // A shutter that never opens from this side (round 29: 9:0x41 S, 9:0x31 S).
                if exit.never_opens {
                    continue;
                }
                // An intact bomb wall: only where Link may bomb (BOMB is masked elsewhere, review F016).
                if exit.bomb_wall && !opened && !room.requires_bombs {
                    continue;
                }
                let (move_cost, mut next_keys) = if exit.locked && !opened {
                    if cur_keys <= 0 {
                        continue;
                    }
                    (LOCKED_COST, cur_keys - 1)
                } else if exit.direction == MAZE_EXIT {
                    // One room transition per direction of the sequence.
                    (room.maze.map_or(1, |m| m.sequence.len() as i32), cur_keys)
                } else {
                    (1, cur_keys)
                };
                let mut next_collected = collected;
                let bit = key_bit(exit.destination);
                if bit != 0 && collected & bit == 0 {
                    next_keys += 1;
                    next_collected |= bit;
                }
                let new_cost = cost + move_cost;
                let next: SearchState = (exit.destination, next_keys, next_collected);
                match cost_so_far.get(&next) {
                    Some(&c) if new_cost > c => {}
                    Some(&c) if new_cost == c => parents.entry(next).or_default().push(state),
                    _ => {
                        cost_so_far.insert(next, new_cost);
                        parents.insert(next, vec![state]);
                        counter += 1;
                        heap.push(Reverse((new_cost, counter, next)));
                    }
                }
            }
        }

        let Some(best) = best else { return Vec::new() };
        let mut stack: Vec<(SearchState, Vec<MapLocation>)> = cost_so_far
            .iter()
            .filter(|(s, c)| s.0 == end && **c == best)
            .map(|(s, _)| (*s, vec![end]))
            .collect();
        let mut paths = Vec::new();
        while let Some((state, path)) = stack.pop() {
            if state == start_state {
                paths.push(path.into_iter().rev().collect());
                continue;
            }
            for parent in parents.get(&state).map(Vec::as_slice).unwrap_or_default() {
                let mut p = path.clone();
                p.push(parent.0);
                stack.push((*parent, p));
            }
        }
        paths
    }

    /// Of `candidates`, the main-route exits taken earliest on the route plus candidates that aren't
    /// main-route exits.
    pub fn route_first(
        &self,
        location: MapLocation,
        candidates: &BTreeSet<MapLocation>,
        route: &str,
        clips: bool,
    ) -> BTreeSet<MapLocation> {
        let empty = HashMap::new();
        let ranks = self
            .route_ranks
            .get(&(route.to_owned(), clips))
            .and_then(|t| t.get(&location))
            .unwrap_or(&empty);
        let Some(first) = candidates
            .iter()
            .filter_map(|r| ranks.get(r))
            .min()
            .copied()
        else {
            return candidates.clone();
        };
        candidates
            .iter()
            .filter(|r| *ranks.get(r).unwrap_or(&first) == first)
            .copied()
            .collect()
    }

    /// room -> exit room -> the first step on the way the clips switch selects taking it.
    fn route_ranks(&self, main: &[RouteStep], clips: bool) -> RouteRanks {
        let mut ranks = RouteRanks::new();
        for (index, step) in main.iter().enumerate().filter(|(_, s)| s.on_way(clips)) {
            let loc = step.location();
            if let Some(exit) = self.rooms.get(&loc).and_then(|r| r.exits.get(&step.exit)) {
                ranks
                    .entry(loc)
                    .or_default()
                    .entry(exit.destination)
                    .or_insert(index);
            }
        }
        ranks
    }
}

/// Round 29's step rules that read the steps around them: `exit: end` ([`END_EXIT`]) is the route's last step, in a
/// dungeon room, outside any stretch; a step with `banked_kills` comes back to a room an earlier step of the route
/// was in.
fn check_ends(route: &str, steps: &[RouteStep]) -> Result<(), MapError> {
    for (i, step) in steps.iter().enumerate() {
        let at = format!("routes.yaml: {route}: step {i} {} from {}", step.location(), step.entry);
        if step.exit == END_EXIT && (i + 1 != steps.len() || step.level == 0 || step.in_cave || step.way.is_some()) {
            return err(format!("{at}: exit end is the route's last step, in a dungeon room (the game ends there)"));
        }
        if step.banked_kills.is_some() && !steps[..i].iter().any(|s| s.location() == step.location()) {
            return err(format!("{at}: banked_kills, but no earlier step of the route is in this room"));
        }
    }
    Ok(())
}

/// Monster names of game.yaml's room lists that are not the room's monsters (`entry_states.NOT_ROOM_MONSTERS`): Zoras,
/// the boulder spawner and its Boulders, Bubbles, traps, persons, Zelda.
const NOT_ROOM_MONSTERS: [&str; 18] = [
    "Zora", "Unknown_32", "32", "Unknown_31", "Bubble", "BlueBubble", "RedBubble", "Trap", "Unknown_54", "Unknown_55",
    "Unknown_75", "Unknown_76", "Unknown_77", "Unknown_78", "Unknown_79", "Unknown_80", "Unknown_81", "Unknown_82",
];

/// The monsters a room makes on a fresh entry: its game.yaml list; none in an overworld cave; four blue Keese in a
/// dungeon cellar, whatever its list (zelda-asm `mechanics.md`: mode 9 discards the list, asm:Spawn_AssignPositions).
pub(crate) fn room_monsters(location: MapLocation, room: &GameRoom) -> i64 {
    if location.in_cave {
        return if location.level == 0 { 0 } else { CELLAR_KEESE };
    }
    room.enemies.iter().filter(|(name, _)| !NOT_ROOM_MONSTERS.contains(&name.as_str())).map(|(_, n)| *n).sum()
}

/// The blue Keese every dungeon cellar makes (asm:Spawn_AssignPositions@AssignSpecialPositions).
const CELLAR_KEESE: i64 = 4;

/// A step's `clear:` against what the route data already says (round 44): a room without monsters is `true` (the game
/// saves it as all dead); a step leaving through a shutter (opened by the kills, or by a block that moves only in an
/// empty room) or with `treasure: clear` kills them all; a kill count is a partial fight, fewer than the room makes;
/// `carriers: fight` kills its carrier and leaves the rest.
fn check_clear(at: &str, step: &RouteStep, room: &GameRoom, clear: StepClear) -> Result<(), MapError> {
    let monsters = room_monsters(step.location(), room);
    let shutter = room.exits.get(&step.exit).is_some_and(|e| e.shutter);
    let why_all = if monsters == 0 {
        Some("the room makes no monsters")
    } else if shutter {
        Some("it leaves through a shutter")
    } else if step.treasure == TreasureRule::Clear {
        Some("its treasure is `clear`")
    } else {
        None
    };
    match (clear, why_all) {
        (StepClear::All, _) => {}
        (_, Some(why)) => return err(format!("{at}: clear must be true: {why}")),
        (StepClear::Kills(k), None) if i64::from(k) >= monsters => {
            return err(format!("{at}: clear: {k} kills, but the room makes {monsters} monsters (all of them: true)"));
        }
        _ => {}
    }
    if step.carrier_fight && clear == StepClear::All {
        return err(format!("{at}: carriers: fight kills the bomb carrier and leaves the rest: clear 1, not true"));
    }
    Ok(())
}

/// The whirlwind steps of a route pair up: a step `exit: recorder` is an overworld room's, outside any stretch, and
/// the next step is the room the whirlwind sets Link down in ([`WHIRLWIND_LANDINGS`]), `entry: recorder`; a step
/// `entry: recorder` comes right after one.
fn check_whirlwinds(route: &str, steps: &[RouteStep]) -> Result<(), MapError> {
    for (i, step) in steps.iter().enumerate() {
        let at = format!("routes.yaml: {route}: step {i} {} from {}", step.location(), step.entry);
        if step.exit == RECORDER {
            if step.level != 0 || step.in_cave || step.way.is_some() {
                return err(format!(
                    "{at}: exit recorder: the recorder calls the whirlwind in an overworld room, outside a stretch"
                ));
            }
            if steps.get(i + 1).is_none_or(|next| next.entry != RECORDER) {
                return err(format!("{at}: exit recorder: the next step is where the whirlwind sets Link down (entry recorder)"));
            }
        }
        if step.entry == RECORDER {
            let dock = i > 0 && is_dock_room(steps[i - 1].location()) && dock_level(step.location()).is_some();
            if whirlwind_level(step.location()).is_none() && !dock {
                return err(format!(
                    "{at}: entry recorder, but the whirlwind sets Link down only in {:02x?} (asm:Whirlwind_PrevRoomIds \
                     + 1), or from a dock room's water in a dock landing (`dock_landing`)",
                    WHIRLWIND_LANDINGS
                ));
            }
            if i == 0 || steps[i - 1].exit != RECORDER {
                return err(format!("{at}: entry recorder needs the step before it to exit recorder"));
            }
        }
    }
    Ok(())
}

/// Each way of each stretch is a walk: every step's exit (a game.yaml exit) leads into the next step's room from the
/// side that step says, the last one's into the rejoin step's; and no stretch step takes a triforce, ends the route
/// or holds a waypoint (both ways carry the same progress to the rejoin; `objectives::check_route_ways`).
fn check_stretch_ways(
    route: &str,
    steps: &[RouteStep],
    stretches: &[Stretch],
    rooms: &IndexMap<MapLocation, GameRoom>,
) -> Result<(), MapError> {
    for stretch in stretches {
        for way in [Way::Clips, Way::Plain] {
            let what = format!("routes.yaml: {route}: stretch {:?}, the {} way", stretch.name, way.name());
            let walk: Vec<&RouteStep> = stretch.steps(way).chain([stretch.rejoin]).map(|i| &steps[i]).collect();
            for pair in walk.windows(2) {
                let (from, to) = (pair[0], pair[1]);
                if from.waypoint.is_some() || from.exit == "triforce" || from.exit == "terminal" {
                    return err(format!("{what}: {} takes a waypoint or ends there; stretches may not", from.location()));
                }
                let next = rooms.get(&from.location()).and_then(|r| r.exits.get(&from.exit)).map(|e| e.destination);
                let entry = crate::objectives::route_entry(from.location(), to.location());
                if next != Some(to.location()) || entry != Some(to.entry.as_str()) {
                    return err(format!(
                        "{what}: {} leaves by {} into {next:?}, but the next step is {} from {}",
                        from.location(),
                        from.exit,
                        to.location(),
                        to.entry
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Port of tests/test_game_map.py.
    use super::*;
    use crate::enums::MapLocation as L;

    fn loc(level: u8, room: u8) -> L {
        L::new(level, room, false)
    }

    const START: L = L::new(0, 0x77, false);
    const D1_START: L = L::new(1, 0x73, false);
    const D1_TRIFORCE: L = L::new(1, 0x36, false);

    fn none() -> BTreeSet<L> {
        BTreeSet::new()
    }

    fn no_doors() -> BTreeSet<(L, String)> {
        BTreeSet::new()
    }

    fn set(v: &[L]) -> BTreeSet<L> {
        v.iter().copied().collect()
    }

    /// The key searches of Dungeon 1 on its rooms as they stood before round 31: 0x33 and 0x23 untagged, and 0x53's
    /// N wall shut (its `requires_bombs` since phase IX makes the bomb the way round 0x52's key door).
    fn route_keys_map() -> GameMap {
        let mut map = GameMap::builtin();
        for room in [0x33, 0x23] {
            map.get_mut(loc(1, room)).unwrap().specialist = None;
        }
        map.get_mut(loc(1, 0x53)).unwrap().requires_bombs = false;
        map
    }

    #[test]
    fn loads_rooms_and_exits() {
        let map = GameMap::builtin();
        let keys: BTreeSet<&str> = map
            .get(START)
            .unwrap()
            .exits
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["N", "E", "W", "cave"].into_iter().collect());
        assert_eq!(
            map.get(START).unwrap().exits["cave"].destination,
            L::new(0, 0x77, true)
        );
    }

    #[test]
    fn locked_doors_and_bomb_walls_load() {
        let map = GameMap::builtin();
        assert!(map.get(D1_START).unwrap().exits["N"].locked);
        assert!(!map.get(D1_START).unwrap().exits["E"].locked);
        assert_eq!(
            map.get(loc(1, 0x43)).unwrap().bomb_walls,
            vec!["S".to_owned()]
        );
    }

    #[test]
    fn specialist_tags_load() {
        let map = GameMap::builtin();
        assert_eq!(
            map.get(START).unwrap().specialist.as_deref(),
            Some("ow-start")
        );
        assert_eq!(
            map.get(L::new(0, 0x77, true))
                .unwrap()
                .specialist
                .as_deref(),
            Some("ow-start")
        );
        let d7 = [0x79, 0x69, 0x59, 0x49, 0x38, 0x28, 0x18, 0x19, 0x1a, 0x1b, 0x29, 0x2b].map(|r| loc(7, r));
        assert_eq!(
            set(&map.rooms_for_specialist("goriya")),
            set(&[[loc(1, 0x44), loc(1, 0x23), loc(2, 0x5e), loc(2, 0x1e)].as_slice(), &d7].concat()),
            "round 26: Dungeon 7's Blue Goriya rooms join the Red ones (the lead's answer 6)"
        );
        assert_eq!(map.rooms_for_specialist("wallmaster"), vec![loc(1, 0x45), loc(7, 0x0d)]);
        assert_eq!(map.rooms_for_specialist("boss-digdogger"), vec![loc(5, 0x24), loc(7, 0x1c), loc(7, 0x39)]);
        assert_eq!(map.get(loc(0, 0x00)).unwrap().specialist, None);
        assert_eq!(map.get(loc(0, 0x0c)).unwrap().specialist.as_deref(), Some("ow-tektite"), "the leg (round 24)");
    }

    #[test]
    fn dodongo_and_the_0x2c_secret_require_bombs() {
        let map = GameMap::builtin();
        let tagged: Vec<_> = map.rooms().values().filter(|r| r.requires_bombs).map(|r| r.location).collect();
        // Dungeon 3's bombed E wall into the boss room and Manhandla (the owner, Nov 9); Dungeon 4's two bomb walls on the
        // way to Gleeok (the owner, Nov 11); 0x67's rock wall (the secret rupees) and Dungeon 3's 0x5b E wall (round 22).
        assert_eq!(
            tagged,
            vec![
                // Round 29: the rock wall over Dungeon 9's stairs.
                loc(0, 0x05),
                loc(0, 0x2c),
                loc(0, 0x67),
                // Round 31 (phase IX): Dungeon 1's 0x53 N wall into 0x43.
                loc(1, 0x53),
                loc(2, 0x0e),
                loc(3, 0x4c),
                loc(3, 0x4d),
                loc(3, 0x5b),
                loc(4, 0x11),
                loc(4, 0x21),
                loc(5, 0x65),
                loc(5, 0x66),
                // Round 27: Dungeon 6's one bomb wall on the way (0x28 E).
                loc(6, 0x28),
                // Round 26: Dungeon 7's five bomb walls on the way with three keys (level-7.md "Walked with three keys").
                loc(7, 0x0c),
                loc(7, 0x19),
                loc(7, 0x1a),
                loc(7, 0x29),
                loc(7, 0x69),
                // Round 28: Dungeon 8's two bomb walls on the way (0x6e N, 0x4c N).
                loc(8, 0x4c),
                loc(8, 0x6e),
                // Round 29: Dungeon 9's eight bomb walls on the way (0x04 W, 0x06 W, 0x17 N, 0x20 N, 0x26 E, 0x27 N,
                // 0x31 W, 0x65 N); round 31 (phase IX): 0x56 W instead of 0x65 N, which keeps its tag off the route.
                loc(9, 0x04),
                loc(9, 0x06),
                loc(9, 0x17),
                loc(9, 0x20),
                loc(9, 0x26),
                loc(9, 0x27),
                loc(9, 0x31),
                loc(9, 0x56),
                loc(9, 0x65),
            ]
        );
        assert!(!map.requires_bombs(loc(9, 0x7f)));
        // Round 38: 0x2d's rock wall left d3first (the owner); both routes play the room without it.
        assert!(!map.requires_bombs(loc(0, 0x2d)) && !map.for_route("d3first").requires_bombs(loc(0, 0x2d)));
        let room = map.get(loc(0, 0x2c)).unwrap();
        assert_eq!(room.bomb_secret, Some((18, 12)));
        assert_eq!(room.exits["cave"].destination, L::new(0, 0x2c, true));
        let cave = map.get(L::new(0, 0x2c, true)).unwrap();
        assert_eq!((cave.treasure.as_deref(), cave.treasure_tile), (Some("heart-container"), Some((19, 11))));
        assert_eq!(map.get(START).unwrap().bomb_secret, None);
        let room = map.get(loc(0, 0x67)).unwrap();
        assert_eq!(room.bomb_secret, Some((14, 2)));
        assert_eq!(room.exits["cave"].destination, L::new(0, 0x67, true));
        let cave = map.get(L::new(0, 0x67, true)).unwrap();
        assert_eq!((cave.treasure.as_deref(), cave.treasure_tile), (Some("30-rupees"), None));
    }

    /// `requires_rupees: N` parses as a byte; round 26 sets it on the two shops the route buys from (0x44's arrows
    /// 80, 0x34's food 60, their caves), round 27 on Gohma's room (2: the reserve and a shot, while it lives); an
    /// unknown or untagged room needs none.
    #[test]
    fn requires_rupees_is_an_optional_byte() {
        let map = GameMap::builtin();
        let tagged: Vec<(L, u8)> =
            map.rooms().values().filter_map(|r| Some((r.location, r.requires_rupees?))).collect();
        // The shops the route buys in (round 26). 2.0.2.0: the dungeon rooms' arrows come on demand, by `arrow_weapon`
        // (Gohma's 6:0x1c, Ganon's 9:0x42), and 8:0x4c's Pols Voices are crossed without one.
        assert_eq!(tagged, [(L::new(0, 0x34, true), 60), (L::new(0, 0x44, true), 80)]);
        let arrows: Vec<L> = map.rooms().values().filter(|r| r.arrow_weapon).map(|r| r.location).collect();
        assert_eq!(arrows, [L::new(6, 0x1c, false), L::new(9, 0x42, false)]);
        assert_eq!(map.requires_rupees(loc(0, 0x2c)), 0);
        assert_eq!(map.requires_rupees(loc(0, 0x44)), 0, "the room outside the shop needs none");
        // Round 36: d3first's candle shop (0x0c's cave) left the route and its game.yaml entry with it.
        assert_eq!(map.for_route("d3first").requires_rupees(L::new(0, 0x0c, true)), 0);
        let tagged = GAME_YAML.replacen("  requires_bombs: true", "  requires_rupees: 80\n  requires_bombs: true", 1);
        assert_ne!(tagged, GAME_YAML);
        let map = GameMap::from_yaml(&tagged, ROUTES_YAML).unwrap();
        // The first `requires_bombs` room of the file (round 29: 0:0x05, the rock wall over Dungeon 9's stairs).
        assert_eq!(map.requires_rupees(loc(0, 0x05)), 80);
        assert_eq!(map.requires_rupees(loc(9, 0x7f)), 0);
        let over = GAME_YAML.replacen("  requires_bombs: true", "  requires_rupees: 300\n  requires_bombs: true", 1);
        let e = GameMap::from_yaml(&over, ROUTES_YAML).unwrap_err().0;
        assert!(e.contains("requires_rupees"), "{e}");
        // 2.0.2.0: a dungeon's rupees are the arrows', on demand (`cheats::arrow_required`): no top-up there.
        let dungeon = GAME_YAML.replacen("  bomb_weapon: true", "  requires_rupees: 5\n  bomb_weapon: true", 1);
        assert_ne!(dungeon, GAME_YAML);
        let e = GameMap::from_yaml(&dungeon, ROUTES_YAML).unwrap_err().0;
        assert!(e.contains("requires_rupees is an overworld room's"), "{e}");
    }

    /// A step may leave a key room by its locked door with the room's key skipped (the 100% route's 3:0x4b: "in the
    /// 100% route we should skip the 4b key", the owner, Dec 15; an earlier room's key opens the door). Until then the
    /// loader refused it (2.0.2.0: the key need waited for the room's own key, for ever at 0 keys); the need now waits
    /// only for a key the step takes (`crate::cheats`, its test `a_key_the_step_leaves_is_not_waited_for`).
    #[test]
    fn a_step_may_skip_a_key_rooms_key_and_leave_by_its_locked_door() {
        let step = "{level: 1, room: '0x33', specialist: stalfos-keese-gel, entry: S, exit: N, clear: false}";
        assert!(ROUTES_YAML.contains(step));
        let skipped = ROUTES_YAML.replace(step, &step.replace("clear: false", "treasure: skip, clear: false"));
        let map = GameMap::from_yaml(GAME_YAML, &skipped).unwrap();
        let room = map.get(loc(1, 0x33)).unwrap();
        assert!(room.treasure.as_deref() == Some("key") && room.exits["N"].locked);
        // The route's own: 3:0x4b, entered from S, its key left, out by the W key door.
        let own = map.routes["hundred"].iter().find(|s| s.location() == loc(3, 0x4b)).unwrap();
        assert_eq!((own.entry.as_str(), own.exit.as_str(), own.treasure), ("S", "W", TreasureRule::Skip));
        assert!(map.get(loc(3, 0x4b)).unwrap().exits["W"].locked);
        let taken = map.routes["d3first"].iter().find(|s| s.location() == loc(3, 0x4b)).unwrap();
        assert_eq!(taken.treasure, TreasureRule::Take, "d3first takes 3:0x4b's key");
    }

    /// d2first: game start, D2 (its triforce), the 0x2c heart cave (a `heart` waypoint after D2, before D1), the
    /// white sword at 0x0a, D1 (the bow cellar) to its triforce, Dungeon 3 (the raft cellar) to its triforce, by raft
    /// to Dungeon 4 (the ladder cellar) to its triforce, then (round 24) the leg (0x2f's heart cave, 0x0f's rupees)
    /// and Dungeon 5 (the recorder cellar) to its triforce, then (round 26) the leg (the arrows, the food) and Dungeon
    /// 7 (the candle cellar) to its triforce, then (round 27) the magic sword and Dungeon 6 to its triforce, then (round
    /// 28) the leg to Dungeon 8 and Dungeon 8 to its triforce, then (round 29) the leg to Dungeon 9 (0x47's heart) and
    /// Dungeon 9 (the red ring, the silver arrow), Ganon and Zelda's room, whose exit is the end of the game.  Every step
    /// leaves through an exit game.yaml has (caves, triforces and the whirlwind aside), into the next step's room; a
    /// triforce warps Link out to its level's entrance, the whirlwind to a dungeon's entrance.
    #[test]
    fn d2first_route_connects() {
        let map = GameMap::builtin();
        let steps = &map.routes["d2first"];
        assert_eq!((steps[0].entry.as_str(), steps[0].location()), ("start", START));
        let last = steps.last().unwrap();
        assert_eq!((last.location(), last.exit.as_str()), (loc(9, 0x32), END_EXIT));
        let triforces: Vec<u8> = steps.iter().filter(|s| s.exit == "triforce").map(|s| s.level).collect();
        assert_eq!(triforces, [2, 1, 3, 4, 5, 7, 6, 8]);
        // Each way is a walk: consecutive steps on the way of the clips switch lead into each other.
        for clips in [true, false] {
            let way: Vec<&RouteStep> = map.way_steps(DEFAULT_ROUTE, clips).map(|(_, s)| s).collect();
            let mut whirlwinds = vec![];
            for pair in way.windows(2) {
                let (step, next) = (pair[0], pair[1]);
                if step.exit == "triforce" {
                    let entrance = match step.level {
                        2 => 0x3c,
                        1 => 0x37,
                        3 => 0x74,
                        4 => 0x45,
                        5 => 0x0b,
                        7 => 0x42,
                        6 => 0x22,
                        8 => 0x6d,
                        level => panic!("no step after the level {level} triforce"),
                    };
                    assert_eq!((next.location(), next.entry.as_str()), (loc(0, entrance), "cave"));
                    continue;
                }
                if step.exit == RECORDER {
                    assert_eq!(next.entry, RECORDER);
                    whirlwinds.push((step.location().value, whirlwind_level(next.location())));
                    continue;
                }
                let exit = &map.get(step.location()).unwrap().exits[&step.exit];
                assert_eq!(exit.destination, next.location(), "clips {clips}: {step:?} -> {next:?}");
            }
            // Out of Dungeon 5 to Dungeon 4's entrance, out of Dungeon 6 to Dungeon 2's, out of Dungeon 8 to Dungeon 1's.
            assert_eq!(whirlwinds, [(0x0b, Some(4)), (0x22, Some(2)), (0x6d, Some(1))]);
        }
        let waypoints: Vec<_> = steps
            .iter()
            .filter_map(|s| Some((s.location(), s.waypoint.as_deref()?)))
            .collect();
        assert_eq!(
            waypoints,
            [
                (L::new(0, 0x2c, true), "heart"),
                (L::new(1, 0x7f, true), "bow"),
                (L::new(0, 0x67, true), "rupees"),
                (L::new(3, 0x0f, true), "raft"),
                (L::new(4, 0x60, true), "ladder"),
                (L::new(0, 0x2f, true), "heart"),
                (L::new(0, 0x0f, true), "rupees"),
                (L::new(5, 0x04, true), "recorder"),
                (L::new(0, 0x44, true), "arrows"),
                (L::new(0, 0x34, true), "food"),
                (L::new(7, 0x4a, true), "candle"),
                (L::new(0, 0x21, true), "sword"),
                (L::new(0, 0x47, true), "heart"),
                (L::new(9, 0x00, true), "ring"),
                (L::new(9, 0x4f, true), "silver-arrow"),
            ]
        );
        assert!(!steps.iter().any(|s| s.location() == loc(0, 0x39) || s.location() == loc(2, 0x4f)));
        let retreats: Vec<_> = steps.iter().filter(|s| s.retreat.is_some()).collect();
        assert_eq!(retreats.len(), 1);
        assert_eq!(
            (retreats[0].location(), retreats[0].exit.as_str(), retreats[0].retreat.as_deref()),
            (loc(0, 0x0a), "cave", Some("S"))
        );
        // Dungeon 1 refuses 0x44's boomerang (the owner, Dec 13: never taken); 0x5b's last pass (W) takes its bombs
        // whatever Link holds (round 23; decisions 2026-11-14); Dungeon 5's
        // crossed rooms skip their items, 0x66 on entry too, and 0x65 refuses its bombs westbound (round 24); Dungeon
        // 7 leaves 0x69's bombs, 0x38's rupees and 0x0c's item and takes 0x1b's bombs at 4 bombs or fewer (the owner, Nov 17);
        // Dungeon 6 leaves 0x68's compass and 0x28's rupees (round 27; round 31: 0x29's key is taken, phase IX);
        // Dungeon 8 crosses 0x6e and 0x4e, takes 0x3f's bombs at 4 or fewer (round 28) and leaves 0x4c's key (round
        // 31); Dungeon 9 clears 0x14 and 0x20 (on the plain way) and leaves the treasures of the rooms it crosses
        // (round 29; round 31: 0x56's key).
        let rules: Vec<_> = steps
            .iter()
            .filter(|s| s.treasure != TreasureRule::Take)
            .map(|s| (s.location(), s.entry.as_str(), s.treasure))
            .collect();
        assert_eq!(
            rules,
            [
                (loc(2, 0x5e), "S", TreasureRule::Clear),
                (loc(1, 0x44), "W", TreasureRule::Refuse),
                (loc(3, 0x5b), "S", TreasureRule::Skip),
                (loc(3, 0x69), "N", TreasureRule::Skip),
                (loc(3, 0x69), "cave", TreasureRule::Skip),
                (loc(5, 0x66), "S", TreasureRule::Skip),
                (loc(5, 0x65), "E", TreasureRule::Refuse),
                (loc(5, 0x56), "S", TreasureRule::Skip),
                (loc(5, 0x57), "W", TreasureRule::Skip),
                (loc(5, 0x47), "S", TreasureRule::Skip),
                (loc(5, 0x37), "S", TreasureRule::Skip),
                (loc(5, 0x26), "E", TreasureRule::Skip),
                (loc(7, 0x69), "S", TreasureRule::Skip),
                (loc(7, 0x38), "E", TreasureRule::Skip),
                (loc(7, 0x1b), "W", TreasureRule::IfBombsBelow(5)),
                (loc(7, 0x0c), "S", TreasureRule::Skip),
                (loc(6, 0x68), "S", TreasureRule::Skip),
                (loc(6, 0x28), "S", TreasureRule::Skip),
                (loc(8, 0x6e), "S", TreasureRule::Skip),
                (loc(8, 0x4e), "S", TreasureRule::Skip),
                (loc(8, 0x3f), "W", TreasureRule::IfBombsBelow(5)),
                (loc(8, 0x4c), "cave", TreasureRule::Skip),
                (loc(9, 0x56), "S", TreasureRule::Skip),
                (loc(9, 0x14), "cave", TreasureRule::Clear),
                (loc(9, 0x15), "W", TreasureRule::Skip),
                (loc(9, 0x16), "W", TreasureRule::Skip),
                (loc(9, 0x26), "N", TreasureRule::Skip),
                (loc(9, 0x27), "W", TreasureRule::Skip),
                (loc(9, 0x27), "N", TreasureRule::Skip),
                (loc(9, 0x26), "E", TreasureRule::Skip),
                (loc(9, 0x62), "E", TreasureRule::Skip),
                (loc(9, 0x20), "cave", TreasureRule::Clear),
            ]
        );
        let reserves: Vec<_> = steps.iter().filter_map(|s| Some((s.location(), s.bomb_reserve?))).collect();
        assert_eq!(
            reserves,
            [
                (L::new(3, 0x7c, false), 6),
                (L::new(3, 0x5b, false), 0),
                (L::new(3, 0x5c, false), 6),
                (L::new(3, 0x4d, false), 0),
                (L::new(3, 0x3d, false), 6),
                (L::new(4, 0x71, false), 2),
                (L::new(0, 0x45, false), 2),
                (L::new(5, 0x76, false), 8),
                (L::new(5, 0x05, false), 0),
                (L::new(5, 0x05, false), 8),
                (L::new(5, 0x24, false), 0),
                (L::new(7, 0x79, false), 3),
                (L::new(7, 0x1b, false), 2),
                (L::new(7, 0x2a, false), 0),
                (L::new(0, 0x42, false), 2),
                (L::new(6, 0x29, false), 1),
                (L::new(0, 0x22, false), 1),
                (L::new(8, 0x5e, false), 2),
                (L::new(8, 0x3c, false), 1),
                (L::new(0, 0x6d, false), 5),
                (L::new(9, 0x76, false), 4),
                (L::new(9, 0x55, false), 3),
                (L::new(9, 0x27, false), 2),
                (L::new(9, 0x17, false), 1),
                (L::new(9, 0x07, false), 0),
                (L::new(9, 0x06, false), 4),
                (L::new(9, 0x05, false), 3),
                (L::new(9, 0x10, false), 2),
                (L::new(9, 0x30, false), 1),
                (L::new(9, 0x03, false), 0),
            ],
            "Dungeon 3 keeps 6 bombs from its entrance (round 22: two walls and a spare each, two for Manhandla) but \
             on 0x5b's last pass and on Manhandla (round 26: 0, the fights the bombs are for), \
             Dungeon 4 2 (its two bomb walls), the leg 2 (Dungeon 5's two walls), Dungeon 5 8 but in the Olive \
             Garden's first visit and on Digdogger (round 24); Dungeon 7 3 (the walls before 0x1b's bombs), 2 from \
             0x1b (two more walls), none on Aquamentus (round 26); 2 from Dungeon 7's exit (0x28's wall and one owed \
             to Dungeon 8), 1 after 0x28 (round 27); 1 to 8:0x6e's wall, 2 from 0x5e, 1 after 0x4c's (round 28); the \
             walls ahead before the next bombs through Dungeon 9 (round 29)"
        );
    }

    /// routes.yaml `treasure:` parses `skip`, `refuse`, `take`, `clear` and `{if_bombs_below: N}`; anything else is a
    /// load error.
    #[test]
    fn treasure_rules_parse_and_reject_typos() {
        let route = |rule: &str| format!("r:\n- {{level: 3, room: '0x5b', entry: S, exit: W, treasure: {rule}}}\n");
        let rule = |text: &str| GameMap::from_yaml(GAME_YAML, &route(text)).map(|m| m.routes["r"][0].treasure);
        assert_eq!(rule("skip").unwrap(), TreasureRule::Skip);
        assert_eq!(rule("refuse").unwrap(), TreasureRule::Refuse);
        assert_eq!(rule("take").unwrap(), TreasureRule::Take);
        assert_eq!(rule("clear").unwrap(), TreasureRule::Clear);
        assert_eq!(rule("{if_bombs_below: 4}").unwrap(), TreasureRule::IfBombsBelow(4));
        for bad in ["leave", "{if_bombs_below: 300}", "{if_bombs_above: 4}", "{if_bombs_below: 4, x: 1}"] {
            let e = rule(bad).unwrap_err().0;
            assert!(e.contains("treasure") && e.contains("0x5b"), "{bad}: {e}");
        }
        let wants = |r: TreasureRule| [0, 3, 4, 8].map(|bombs| r.wants(bombs));
        assert_eq!(wants(TreasureRule::Take), [true; 4]);
        assert_eq!(wants(TreasureRule::Skip), [false; 4]);
        assert_eq!(wants(TreasureRule::Refuse), [false; 4]);
        assert_eq!(wants(TreasureRule::Clear), [true; 4]);
        assert_eq!(wants(TreasureRule::IfBombsBelow(4)), [true, true, false, false]);
    }

    /// Dungeon 1 (round 31, phase IX, the owner, Nov 19): in from 0:0x37, out S and straight back in (0x73's N key
    /// door is then open for good), N through 0x63 and 0x53, its N bomb wall into 0x43 from S; the key rooms 0x72 and
    /// 0x74 and the way round by 0x52 and 0x42 are left out. The trip names its states by the visit rule: `1_73s`
    /// then `1_73s_v2`, and 0:0x37 out of 0x73 by S is `0_37c`, out of the D1 triforce `0_37c_v2`.
    #[test]
    fn d2first_dungeon_1_leaves_and_reenters_for_the_open_door() {
        let map = GameMap::builtin();
        let (steps, visits) = (&map.routes[DEFAULT_ROUTE], &map.visits[DEFAULT_ROUTE]);
        let first = steps.iter().position(|s| s.level == 1).unwrap();
        let d1: Vec<_> = (first..first + 6)
            .map(|i| (steps[i].location(), steps[i].entry.as_str(), steps[i].exit.as_str(), visits[i]))
            .collect();
        assert_eq!(
            d1,
            [
                (loc(1, 0x73), "S", "S", 1),
                (loc(0, 0x37), "cave", "cave", 1),
                (loc(1, 0x73), "S", "N", 2),
                (loc(1, 0x63), "S", "N", 1),
                (loc(1, 0x53), "S", "N", 1),
                (loc(1, 0x43), "S", "N", 1),
            ]
        );
        let rooms: BTreeSet<L> = steps.iter().map(RouteStep::location).collect();
        for room in [0x72, 0x74, 0x52, 0x42] {
            assert!(!rooms.contains(&loc(1, room)), "1:{room:#04x} left the route");
            assert_eq!(map.get(loc(1, room)).unwrap().specialist.as_deref(), Some("stalfos-keese-gel"), "still tagged");
        }
        let out = (first + 1..steps.len()).find(|&i| steps[i].location() == loc(0, 0x37)).unwrap();
        let after = (out + 1..steps.len()).find(|&i| steps[i].location() == loc(0, 0x37)).unwrap();
        assert_eq!((steps[after - 1].exit.as_str(), steps[after].entry.as_str(), visits[after]), ("triforce", "cave", 2));
        assert!(map.requires_bombs(loc(1, 0x53)) && map.get(loc(1, 0x53)).unwrap().exits["N"].bomb_wall);
    }

    #[test]
    fn route_room_exit_destinations_exist() {
        let map = GameMap::builtin();
        let mut missing = Vec::new();
        for room in map.rooms().values().filter(|r| r.specialist.is_some()) {
            for e in room.exits.values() {
                if !map.contains(e.destination)
                    && !(room.location == D1_START && e.direction == "S")
                {
                    missing.push((room.location, e.destination));
                }
            }
        }
        assert!(missing.is_empty(), "{missing:?}");
    }

    #[test]
    fn path_to_self_and_adjacent() {
        let map = GameMap::builtin();
        assert_eq!(map.find_path(START, START), Some(vec![START]));
        assert_eq!(
            map.find_path(START, loc(0, 0x67)),
            Some(vec![START, loc(0, 0x67)])
        );
    }

    #[test]
    fn path_from_start_crosses_into_dungeon1() {
        let map = GameMap::builtin();
        let path = map.find_path(START, D1_TRIFORCE).unwrap();
        assert_eq!((path[0], *path.last().unwrap()), (START, D1_TRIFORCE));
        assert_eq!(
            path.iter().map(|p| p.level).collect::<BTreeSet<_>>(),
            [0, 1].into_iter().collect()
        );
        assert!(path.contains(&loc(0, 0x37)) && path.contains(&D1_START));
    }

    #[test]
    fn d2_path_matches_route_length() {
        assert_eq!(
            GameMap::builtin()
                .find_path(loc(2, 0x7d), loc(2, 0x0e))
                .unwrap()
                .len(),
            9
        );
    }

    #[test]
    fn no_path_to_nonexistent_room() {
        assert_eq!(GameMap::builtin().find_path(START, loc(5, 0xFF)), None);
    }

    #[test]
    fn treasure_lookup() {
        let map = GameMap::builtin();
        let locs = |t: &str| {
            map.find_rooms_with_treasure(t)
                .iter()
                .map(|r| r.location)
                .collect::<Vec<_>>()
        };
        // One triforce room per level 1-8 (level 9 holds the Triforce of Power).
        let pieces = [D1_TRIFORCE, loc(2, 0x0d), loc(3, 0x3d), loc(4, 0x03), loc(5, 0x14), loc(6, 0x0c), loc(7, 0x2b), loc(8, 0x2c)];
        assert_eq!(set(&locs("triforce")), set(&pieces));
        assert_eq!(locs("ladder"), vec![L::new(4, 0x60, true)]);
        assert_eq!(locs("wood-sword"), vec![L::new(0, 0x77, true)]);
        assert_eq!(locs("white-sword"), vec![L::new(0, 0x0a, true)]);
        assert_eq!(locs("boomerang"), vec![loc(1, 0x44)]);
        assert!(locs("golden-banana").is_empty());
    }

    #[test]
    fn locked_door_needs_a_key() {
        let map = GameMap::builtin();
        assert_eq!(
            map.find_route(D1_START, loc(1, 0x63), 1, &none(), &no_doors()),
            Some(vec![D1_START, loc(1, 0x63)])
        );
        let detour = map
            .find_route(D1_START, loc(1, 0x63), 0, &none(), &no_doors())
            .unwrap();
        assert!(detour.len() > 2 && [loc(1, 0x72), loc(1, 0x74)].contains(&detour[1]));
    }

    #[test]
    fn next_rooms_without_keys_are_both_key_rooms() {
        let map = GameMap::builtin();
        assert_eq!(
            map.find_next_rooms(D1_START, D1_TRIFORCE, 0, &none(), &no_doors()),
            set(&[loc(1, 0x72), loc(1, 0x74)])
        );
    }

    #[test]
    fn collected_key_room_is_not_revisited() {
        let map = route_keys_map();
        let collected = set(&[loc(1, 0x72)]);
        assert_eq!(
            map.find_next_rooms(D1_START, D1_TRIFORCE, 1, &collected, &no_doors()),
            set(&[loc(1, 0x74)])
        );
    }

    #[test]
    fn paths_skip_untagged_key_rooms() {
        let map = route_keys_map();
        let collected = set(&[loc(1, 0x74)]);
        assert_eq!(
            map.find_next_rooms(D1_START, D1_TRIFORCE, 1, &collected, &no_doors()),
            set(&[loc(1, 0x72)])
        );
    }

    #[test]
    fn opened_door_is_free() {
        let map = route_keys_map();
        let collected = set(&[loc(1, 0x72), loc(1, 0x74)]);
        assert!(
            !map.find_next_rooms(D1_START, D1_TRIFORCE, 1, &collected, &no_doors())
                .contains(&loc(1, 0x63))
        );
        let opened: BTreeSet<(L, String)> = [(D1_START, "N".to_owned())].into_iter().collect();
        assert!(
            map.find_next_rooms(D1_START, D1_TRIFORCE, 1, &collected, &opened)
                .contains(&loc(1, 0x63))
        );
    }

    #[test]
    fn route_distinguishes_keys() {
        let map = GameMap::builtin();
        let with_key = map.find_next_rooms(D1_START, loc(1, 0x63), 1, &none(), &no_doors());
        let without = map.find_next_rooms(D1_START, loc(1, 0x63), 0, &none(), &no_doors());
        assert!(with_key == set(&[loc(1, 0x63)]) && !without.contains(&loc(1, 0x63)));
    }

    /// Only the routes' played rooms (the bow detour included; a `terminal` step's room is only entered), the alternate
    /// and the rooms that left the route, still tagged so a chain that strays into one has a model (round 31, phase
    /// IX: Dungeon 1's key rooms 0x72 and 0x74 with 0x52 and 0x42, and 9:0x65; 3:0x4b is d3first's since phase X)
    /// have a specialist; the experiment route `clips-gauntlet` (round 21) crosses rooms of the default route only
    /// (round 26 merged the leg to Dungeon 7 and Dungeon 7 into the default route: the shops 0x44 and 0x34 with their
    /// caves, the pond 0x42 and Dungeon 7's way; round 27 the magic sword and Dungeon 6; rounds 28-29 Dungeons 8 and 9
    /// to the end).
    #[test]
    fn only_route_rooms_are_tagged() {
        let map = GameMap::builtin();
        assert_eq!(map.routes.keys().collect::<Vec<_>>(), [DEFAULT_ROUTE, "d3first", "hundred", "clips-gauntlet"]);
        let played = map.routes.values().flatten().filter(|s| s.exit != "terminal");
        let mut route: BTreeSet<L> = played.map(RouteStep::location).collect();
        route.extend(map.alternates.iter().flat_map(|a| a.with.iter().map(RouteStep::location)));
        assert!(route.contains(&L::new(1, 0x7f, true)) && route.contains(&loc(1, 0x22)));
        // 0x56 and 0x57 (strays since round 22) are on the coast stretch's plain way since round 24.
        assert!(route.contains(&loc(0, 0x56)) && route.contains(&loc(0, 0x57)));
        // Any route's rooms (phase X: d3first's own game.yaml rooms included, `GameMap::played_maps`).
        let tagged: BTreeSet<L> = map
            .played_maps()
            .flat_map(|m| m.rooms().values().filter(|r| r.specialist.is_some()).map(|r| r.location))
            .collect();
        // Phase X: 3:0x4b, a stray since round 22, is d3first's (its way into Dungeon 3); round 31's strays stay.
        let mut strays: BTreeSet<L> = [loc(1, 0x72), loc(1, 0x74), loc(1, 0x52), loc(1, 0x42), loc(9, 0x65)].into();
        // The rooms beside the 100% route a wrong way out leads into (`hundred_items.rs` finds them from the doors).
        let beside: [(u8, &[u8]); 9] = [
            (0, &[0x04, 0x08, 0x14, 0x15, 0x16, 0x20, 0x30, 0x35, 0x36, 0x43, 0x49, 0x4b, 0x4e,
                0x5e, 0x69, 0x6a, 0x72, 0x7c, 0x7f]),
            (1, &[0x54]),
            (2, &[0x6d]),
            (4, &[0x10, 0x70]),
            (5, &[0x34, 0x46, 0x77]),
            (6, &[0x18, 0x1a, 0x3c, 0x7a]),
            (7, &[0x68, 0x6a, 0x7a]),
            (8, &[0x7f]),
            (9, &[0x21, 0x24, 0x46, 0x71]),
        ];
        strays.extend(beside.iter().flat_map(|&(level, rooms)| rooms.iter().map(move |&room| loc(level, room))));
        assert!(route.is_disjoint(&strays));
        assert_eq!(tagged, route.union(&strays).copied().collect());
        // Beyond the default route's own rooms: the alternate (4:0x20 is on the D4 stretch's plain way since round 22),
        // d3first's own rooms (phase X: Dungeon 3's way in, the Level 4 -> 1 leg's 0x46, row 2 E of 0x28, the
        // Armos cave; round 36 dropped the candle shop and the dead woods, round 38 0x2d's cave) and the 100% route's
        // (`hundred`, tagged in its own game.yaml entries: Level 2's 0x4f and 0x3f, 0x2d's rupee cave, the letter's
        // 0x0e with its cave, 0x0c's candle shop, Level 5's 0x16 and the more-bombs man's 0x17, 0x48's and 0x28's
        // rupee caves, 0x26, 0x25 with its arrow shop, the bracelet's 0x24, 0x23 and 0x33, Level 6's 0x19, 0x09 and
        // the rod's cellar 0x75; the shortcut cave under 0x23, 0x79, 0x7a, 0x7b and 0x6b with their caves, 0x6c, 0x4d's
        // food shop, 0x62 with its cave; Level 8's book and magic key ways, Level 7's 0x58 and the second man's 0x48).
        let default: BTreeSet<L> = map.routes[DEFAULT_ROUTE].iter().map(RouteStep::location).collect();
        let beyond: BTreeSet<L> = route.difference(&default).copied().collect();
        let cave = |room: u8| L::new(0, room, true);
        assert_eq!(
            beyond,
            [
                loc(0, 0x78),
                loc(3, 0x4b),
                loc(3, 0x4a),
                loc(0, 0x46),
                loc(0, 0x29),
                loc(0, 0x2a),
                loc(0, 0x2b),
                cave(0x3d),
                loc(2, 0x3f),
                loc(2, 0x4f),
                cave(0x2d),
                loc(0, 0x0e),
                cave(0x0e),
                cave(0x0c),
                loc(5, 0x16),
                loc(5, 0x17),
                cave(0x48),
                cave(0x28),
                loc(0, 0x26),
                loc(0, 0x25),
                cave(0x25),
                loc(0, 0x24),
                loc(0, 0x23),
                loc(0, 0x33),
                loc(6, 0x19),
                loc(6, 0x09),
                cave(0x23),
                loc(0, 0x79),
                loc(0, 0x7a),
                loc(0, 0x7b),
                cave(0x7b),
                loc(0, 0x6b),
                cave(0x6b),
                loc(0, 0x6c),
                cave(0x4d),
                loc(0, 0x62),
                cave(0x62),
                loc(8, 0x7d),
                loc(8, 0x7c),
                L::new(8, 0x6f, true),
                loc(8, 0x2e),
                loc(8, 0x1e),
                loc(8, 0x1f),
                L::new(8, 0x0f, true),
                loc(7, 0x58),
                loc(7, 0x48),
                L::new(6, 0x75, true)
            ]
            .into()
        );
        // Round 26's steps (205-243 since round 31) add 24 rooms: the shops and the pond with the shops' caves, and
        // Dungeon 7's way.
        let before: BTreeSet<L> = map.routes[DEFAULT_ROUTE][..205].iter().map(RouteStep::location).collect();
        let d7: BTreeSet<L> =
            map.routes[DEFAULT_ROUTE][205..244].iter().map(RouteStep::location).filter(|l| !before.contains(l)).collect();
        assert_eq!(d7.len(), 24, "{d7:?}");
        assert!(d7.iter().all(|l| l.level == 7 || [0x34, 0x42, 0x44].contains(&l.value)), "{d7:?}");
        // Round 27's (244 on) add 24 more: the Lost Woods, the graveyard's four rooms with the sword cave, 0x32, 0x22
        // and Dungeon 6's sixteen.
        let before: BTreeSet<L> = map.routes[DEFAULT_ROUTE][..244].iter().map(RouteStep::location).collect();
        let d6: BTreeSet<L> =
            map.routes[DEFAULT_ROUTE][244..277].iter().map(RouteStep::location).filter(|l| !before.contains(l)).collect();
        assert_eq!(d6.len(), 24, "{d6:?}");
        assert!(d6.iter().all(|l| l.level == 6 || [0x61, 0x40, 0x41, 0x31, 0x21, 0x32, 0x22].contains(&l.value)), "{d6:?}");
        // Round 28's (277-292): Dungeon 8's ten rooms (the leg's six were route rooms).
        let before: BTreeSet<L> = map.routes[DEFAULT_ROUTE][..277].iter().map(RouteStep::location).collect();
        let d8: BTreeSet<L> =
            map.routes[DEFAULT_ROUTE][277..293].iter().map(RouteStep::location).filter(|l| !before.contains(l)).collect();
        assert_eq!((d8.len(), d8.iter().all(|l| l.level == 8)), (10, true), "{d8:?}");
        // Round 29's (293 on): overworld 0x47 with its heart cave, 0x07, 0x06, 0x05, and Dungeon 9's 27 rooms and seven
        // cellars on the way (the leg's other rooms were route rooms; round 31: 0x56 for 0x65).
        let before: BTreeSet<L> = map.routes[DEFAULT_ROUTE][..293].iter().map(RouteStep::location).collect();
        let d9: BTreeSet<L> =
            map.routes[DEFAULT_ROUTE][293..].iter().map(RouteStep::location).filter(|l| !before.contains(l)).collect();
        assert_eq!(d9.len(), 39, "{d9:?}");
        assert!(d9.iter().all(|l| l.level == 9 || [0x47, 0x07, 0x06, 0x05].contains(&l.value)), "{d9:?}");
        assert_eq!(d9.iter().filter(|l| l.level == 9 && l.in_cave).count(), 7);
    }

    /// Phase X: the rooms `d3first` plays otherwise (game.yaml entries with `routes: [d3first]`) are its map's
    /// only (`GameMap::route_map`): the family tags of the rooms only it crosses, the cave it enters (0x3d's Armos
    /// stairs; round 38 dropped 0x2d's rock wall and cave). `d2first` (and every route without rooms of its own) plays
    /// the shared rooms, the game data its models were trained on: a tag there opens a path the objective's search
    /// takes off the route (ow-lynel's 0x50 from 0x60, the schema 5 trace `0_60n_2`).
    #[test]
    fn a_routes_own_rooms_leave_the_shared_map_alone() {
        let map = Arc::new(GameMap::builtin());
        assert!(Arc::ptr_eq(&map.route_map(DEFAULT_ROUTE), &map));
        assert!(Arc::ptr_eq(&map.route_map("clips-gauntlet"), &map));
        let d3 = map.route_map("d3first");
        let cave = |room: u8| L::new(0, room, true);
        let own: BTreeSet<L> = d3.rooms().iter().filter(|(l, r)| map.get(**l) != Some(r)).map(|(l, _)| *l).collect();
        assert_eq!(
            own,
            [
                loc(0, 0x1e),
                loc(0, 0x1f),
                loc(0, 0x29),
                loc(0, 0x2a),
                loc(0, 0x2b),
                loc(0, 0x31),
                loc(0, 0x3d),
                cave(0x3d),
                loc(0, 0x46),
                loc(0, 0x76),
                loc(3, 0x4a),
                loc(3, 0x69)
            ]
            .into()
        );
        assert_eq!(d3.rooms().len(), map.rooms().len() + 1, "d3first's one cave");
        let tags = [(loc(0, 0x29), "ow-leever"), (loc(0, 0x46), "ow-zora")];
        for (room, family) in tags.into_iter().chain([(loc(3, 0x4a), "stalfos-keese-gel")]) {
            assert_eq!(map.get(room).unwrap().specialist, None, "{room}");
            assert_eq!(d3.get(room).unwrap().specialist.as_deref(), Some(family), "{room}");
        }
        assert!(!map.get(loc(0, 0x3d)).unwrap().exits.contains_key("cave") && map.get(cave(0x3d)).is_none());
        assert_eq!(d3.get(loc(0, 0x3d)).unwrap().exits["cave"].destination, cave(0x3d));
        assert!(!d3.get(loc(0, 0x2d)).unwrap().exits.contains_key("cave") && d3.get(cave(0x2d)).is_none());
        // A patch replaces its keys and adds exits; the rest is the shared room's.
        let (shared, armos) = (map.get(loc(0, 0x3d)).unwrap(), d3.get(loc(0, 0x3d)).unwrap());
        assert_eq!(armos.exits.keys().collect::<Vec<_>>(), ["N", "S", "cave"]);
        assert_eq!((&armos.enemies, &armos.specialist), (&shared.enemies, &shared.specialist));
        // d3first's steps are checked against its own map: without its 0x3d entry (a route name routes.yaml lacks is
        // a test's, its rooms unused) the Armos stairs are no exit of 0x3d.
        let unknown = GAME_YAML.replacen(
            "  location: '0x3d'\n  routes: [d3first, hundred]",
            "  location: '0x3d'\n  routes: [d4first]",
            1,
        );
        assert_ne!(unknown, GAME_YAML);
        let e = GameMap::from_yaml(&unknown, ROUTES_YAML).unwrap_err().0;
        assert!(e.contains("d3first") && e.contains("0x3d"), "{e}");
    }

    /// Round 40 (the owner's idea, Nov 23): `d3first` leaves 0:0x1e E on Link's tile row 4 (Y $5D, his head against
    /// the rocks: game.yaml's d3first `span: [4, 4]`, the objective's exit tiles and the correct exit) and crosses
    /// 0:0x1f along that row to the N gap (round 25's cost on the strip dropped; a cost on row 3, as short to the gap
    /// and hit 1.55 times a crossing: the objective's way is the line).
    /// `d2first` plays the shared rooms, as trained.
    #[test]
    fn d3first_leaves_0x1e_on_the_peahat_row() {
        let map = Arc::new(GameMap::builtin());
        let d3 = map.route_map("d3first");
        let (shared, row) = (map.get(loc(0, 0x1e)).unwrap(), d3.get(loc(0, 0x1e)).unwrap());
        assert_eq!(shared.exits["E"].span, None);
        assert_eq!(row.exits["E"].span, Some((4, 4)));
        assert_eq!(row.exits["E"].destination, loc(0, 0x1f));
        assert_eq!(row.exits.keys().collect::<Vec<_>>(), shared.exits.keys().collect::<Vec<_>>());
        assert_eq!(row.exits["W"].span, shared.exits["W"].span);
        assert_eq!((&row.enemies, &row.specialist, &row.path_costs), (&shared.enemies, &shared.specialist, &shared.path_costs));
        let (shared, line) = (map.get(loc(0, 0x1f)).unwrap(), d3.get(loc(0, 0x1f)).unwrap());
        assert_eq!(shared.path_costs, [PathCost { cols: (0, 14), rows: (2, 6), cost: 2 }]);
        assert_eq!(line.path_costs, [PathCost { cols: (0, 15), rows: (3, 3), cost: 2 }], "row 3 off the line");
        assert_eq!(line.exits.keys().collect::<Vec<_>>(), shared.exits.keys().collect::<Vec<_>>());
        assert_eq!((&line.enemies, &line.specialist), (&shared.enemies, &shared.specialist));
    }

    /// Round 40 (the owner, Nov 23: "In 0x76 and 0x75 BOTH should be screen wrapped"): on `d3first` 0:0x76's W exit
    /// is reached by the E screen wrap (`wrap_in` on Link's tile rows 5-14, 0x75's wrap exit rows), a jump of the path
    /// search with clips on; the exit stays an ordinary one (the walk with clips off). `d2first` plays the shared room.
    #[test]
    fn d3first_wraps_the_screen_in_0x76() {
        let map = Arc::new(GameMap::builtin());
        let d3 = map.route_map("d3first");
        let (shared, wrap) = (map.get(loc(0, 0x76)).unwrap(), d3.get(loc(0, 0x76)).unwrap());
        assert_eq!(shared.exits["W"].wrap_in, None);
        assert_eq!(wrap.exits["W"].wrap_in, Some((5, 14)));
        assert_eq!(wrap.exits["W"].wrap_in, d3.get(loc(0, 0x75)).unwrap().exits["W"].span, "0x75's wrap exit rows");
        assert!(!wrap.exits["W"].wrap && wrap.exits["W"].span.is_none());
        assert_eq!(wrap.exits["W"].destination, loc(0, 0x75));
        assert_eq!(wrap.exits.keys().collect::<Vec<_>>(), shared.exits.keys().collect::<Vec<_>>());
        assert_eq!((&wrap.enemies, &wrap.specialist, &wrap.path_costs), (&shared.enemies, &shared.specialist, &shared.path_costs));
    }

    /// The owner, Dec 25 ("He should screen wrap to the W wall, walk north until his head touches the rocks [...] then
    /// go E"): on `d3first` 0:0x1e's E exit keeps its one row (4) and has the W screen wrap as its way (`wrap_way`, the
    /// rows of the W edge's opening). 0:0x31's E exit has one too, for the owner to switch on; no other room, and none
    /// on `d2first`.
    #[test]
    fn d3first_has_the_screen_wrap_as_a_way_e_in_0x1e_and_0x31() {
        let map = Arc::new(GameMap::builtin());
        let d3 = map.route_map("d3first");
        let ways = |map: &GameMap| -> Vec<(MapLocation, String, Option<(i32, i32)>, (i32, i32))> {
            let exits = map.rooms.iter().flat_map(|(l, room)| room.exits.values().map(move |e| (*l, e)));
            let mut ways: Vec<_> =
                exits.filter_map(|(l, e)| Some((l, e.direction.clone(), e.span, e.wrap_way?))).collect();
            ways.sort();
            ways
        };
        assert_eq!(
            ways(&d3),
            [(loc(0, 0x1e), "E".into(), Some((4, 4)), (7, 10)), (loc(0, 0x31), "E".into(), None, (7, 12))]
        );
        assert!(ways(&map).is_empty());
    }

    /// Round 40 (the owner's line, decisions 2026-11-23 "3:0x69 is crossed by a line"): `d3first` crosses 3:0x69 on
    /// the line its `path_costs` charge every other floor tile for; `d2first` plays the shared room, without a cost,
    /// as its networks were trained (the shared block `dungeon-3` puts the room on both routes).
    #[test]
    fn d3first_costs_the_line_through_3_0x69() {
        let map = Arc::new(GameMap::builtin());
        let d3 = map.route_map("d3first");
        let (shared, line) = (map.get(loc(3, 0x69)).unwrap(), d3.get(loc(3, 0x69)).unwrap());
        assert!(shared.path_costs.is_empty());
        assert_eq!(line.path_costs.len(), 6);
        assert!(line.path_costs.iter().all(|c| c.cost == 1));
        assert_eq!(line.exits.keys().collect::<Vec<_>>(), shared.exits.keys().collect::<Vec<_>>());
        assert_eq!((&line.enemies, &line.specialist, &line.treasure), (&shared.enemies, &shared.specialist, &shared.treasure));
    }

    /// The bow detour: 0x22's stairs lead into the cellar (an in_cave room under its own id) and its ladder back;
    /// 0x22 marks its west block's push directions; the shortest way from 0x43 to the bow runs N through both key rooms.
    #[test]
    fn bow_cellar_hangs_under_0x22() {
        let map = GameMap::builtin();
        let cellar = L::new(1, 0x7f, true);
        let room = map.get(loc(1, 0x22)).unwrap();
        assert_eq!(room.exits["cave"].destination, cellar);
        assert_eq!(room.push_block, [Direction::N, Direction::S]);
        assert_eq!(map.get(cellar).unwrap().exits["N"].destination, loc(1, 0x22));
        assert_eq!(map.get(cellar).unwrap().treasure.as_deref(), Some("bow"));
        assert_eq!(
            map.find_path(loc(1, 0x43), cellar).unwrap(),
            [loc(1, 0x43), loc(1, 0x33), loc(1, 0x23), loc(1, 0x22), cellar]
        );
    }

    fn exits_of(map: &GameMap, at: L) -> Vec<(String, L)> {
        map.get(at).unwrap().exits.iter().map(|(k, e)| (k.clone(), e.destination)).collect()
    }

    /// The mazes' loops are plain exits back into the room; the sequence is the synthetic `maze` exit.
    #[test]
    fn mazes_load_with_their_loops() {
        let map = GameMap::builtin();
        let (hills, woods) = (loc(0, 0x1b), loc(0, 0x61));
        assert_eq!(map.maze(hills), Some(&MAZES[0]));
        assert_eq!(map.maze(woods), Some(&MAZES[1]));
        assert_eq!(map.maze(loc(0, 0x1a)), None);
        let own = |d: &str, at: L| (d.to_owned(), at);
        assert_eq!(
            exits_of(&map, hills),
            [own("N", hills), own("E", hills), own("S", hills), own("W", loc(0, 0x1a)), own(MAZE_EXIT, loc(0, 0x0b))]
        );
        assert_eq!(
            exits_of(&map, woods),
            [own("N", woods), own("E", loc(0, 0x62)), own("S", woods), own("W", woods), own(MAZE_EXIT, loc(0, 0x60))]
        );
    }

    /// asm:Maze_CheckStep as walked in the emulator (mapping, Nov 9): four Ns from inside 0x1b reach 0x0b (not five);
    /// N, W, S, W from inside 0x61 reach 0x60; a wrong direction restarts the sequence without counting itself.
    #[test]
    fn maze_sequences_follow_check_mazes() {
        let walk = |maze: &Maze, dirs: &[Direction]| {
            let mut step = 0;
            let mut rooms = Vec::new();
            for &d in dirs {
                let (room, next) = maze.leave(d, step);
                rooms.push(room.value);
                step = next;
                if room != maze.room {
                    break;
                }
            }
            rooms
        };
        use Direction::{E, N, S, W};
        let (hills, woods) = (&MAZES[0], &MAZES[1]);
        assert_eq!(walk(hills, &[N, N, N, N]), [0x1b, 0x1b, 0x1b, 0x0b]);
        assert_eq!(walk(hills, &[N, N, S, N, N, N, N]), [0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x0b]);
        assert_eq!(walk(hills, &[N, N, E]), [0x1b, 0x1b, 0x1b]);
        assert_eq!(walk(hills, &[N, N, W]), [0x1b, 0x1b, 0x1a]);
        assert_eq!(hills.leave(W, 2), (loc(0, 0x1a), 2));
        assert_eq!(walk(woods, &[N, W, S, W]), [0x61, 0x61, 0x61, 0x60]);
        assert_eq!(walk(woods, &[W, N, S]), [0x61, 0x61, 0x61]);
        assert_eq!(walk(woods, &[N, W, S, E]), [0x61, 0x61, 0x61, 0x62]);
        assert_eq!(walk(woods, &[N, N, W, S, W]), [0x61; 5]);
        assert_eq!(walk(woods, &[N, W, S, S, N, W, S, W]), [0x61, 0x61, 0x61, 0x61, 0x61, 0x61, 0x61, 0x60]);
    }

    /// Toward a maze's destination the exit is the sequence's next direction for MazeStep; other neighbours keep
    /// their side; a path into the destination costs the whole sequence.
    #[test]
    fn maze_exit_direction_follows_maze_step() {
        let map = GameMap::builtin();
        let (woods, lost) = (loc(0, 0x61), loc(0, 0x60));
        let dirs: Vec<_> = (0..4).map(|s| map.exit_direction(woods, lost, s)).collect();
        assert_eq!(dirs, [Direction::N, Direction::W, Direction::S, Direction::W]);
        assert_eq!(map.exit_direction(woods, loc(0, 0x62), 2), Direction::E);
        assert_eq!(map.exit_direction(loc(0, 0x1b), loc(0, 0x0b), 3), Direction::N);
        assert_eq!(map.exit_direction(loc(0, 0x1b), loc(0, 0x1a), 1), Direction::W);
        assert_eq!(map.exit_direction(loc(0, 0x62), woods, 0), Direction::W);
        assert_eq!(map.find_path(woods, lost), Some(vec![woods, lost]));
        assert_eq!(map.find_path(loc(0, 0x1b), loc(0, 0x0b)), Some(vec![loc(0, 0x1b), loc(0, 0x0b)]));
    }

    /// Round 31: 1:0x73's door out of the level is its S side (the door trick's step aims there, and its
    /// `next_room_*` bit is S); a triforce room's way out (the warp, no door) stays N.
    #[test]
    fn a_level_door_out_is_its_side() {
        let map = GameMap::builtin();
        assert_eq!(map.exit_direction(loc(1, 0x73), loc(0, 0x37), 0), Direction::S);
        assert_eq!(map.exit_direction(loc(1, 0x36), loc(0, 0x37), 0), Direction::N);
        assert_eq!(map.exit_direction(loc(1, 0x73), loc(1, 0x63), 0), Direction::N);
    }

    /// game.yaml's `maze:` blocks must match the game; a route leaves a maze by `exit: maze` (its sequence) or its
    /// free edge, never by an edge that loops back, and only a maze room has `exit: maze`.
    #[test]
    fn maze_yaml_and_routes_are_checked() {
        let wrong = GAME_YAML.replacen("sequence: [N, W, S, W]", "sequence: [N, W, S, S]", 1);
        let e = GameMap::from_yaml(&wrong, ROUTES_YAML).unwrap_err().0;
        assert!(e.contains("disagrees with asm:Maze_CheckStep"), "{e}");
        let missing = GAME_YAML.replacen("  maze:  # asm:Maze_CheckStep asm:Maze_LostWoodsDirs", "  maze_unused:  #", 1);
        let e = GameMap::from_yaml(&missing, ROUTES_YAML).unwrap_err().0;
        assert!(e.contains("needs its game.yaml `maze:` block"), "{e}");
        let step = "- {level: 0, room: '0x1b', specialist: ow-start, entry: E, exit: W}";
        let with_exit = |exit: &str| {
            let routes = ROUTES_YAML.replacen(step, &step.replace("exit: W", &format!("exit: {exit}")), 1);
            assert_ne!(routes, ROUTES_YAML);
            GameMap::from_yaml(GAME_YAML, &routes)
        };
        assert!(with_exit("maze").is_ok());
        let e = with_exit("N").unwrap_err().0;
        assert!(e.contains("loops back into it") && e.contains("`exit: maze`"), "{e}");
        let not_a_maze = ROUTES_YAML.replacen(
            "- {level: 0, room: '0x1c', specialist: ow-start, entry: S, exit: W}",
            "- {level: 0, room: '0x1c', specialist: ow-start, entry: S, exit: maze}",
            1,
        );
        let e = GameMap::from_yaml(GAME_YAML, &not_a_maze).unwrap_err().0;
        assert!(e.contains("the room is no maze"), "{e}");
        // d2first's mountain stretch (plain way, round 24) leaves 0x1b by the sequence into 0x0b, entered from S.
        let map = GameMap::builtin();
        let steps = &map.routes[DEFAULT_ROUTE];
        let i = steps.iter().position(|s| s.exit == MAZE_EXIT).expect("the maze step");
        assert_eq!((steps[i].location(), steps[i].entry.as_str()), (loc(0, 0x1b), "E"));
        assert_eq!((steps[i + 1].location(), steps[i + 1].entry.as_str()), (loc(0, 0x0b), "S"));
        assert_eq!(map.get(loc(0, 0x1b)).unwrap().exits[MAZE_EXIT].destination, steps[i + 1].location());
    }

    /// F030: every non-maze N/S/E/W exit leads to a room that exists and has the opposite exit back, with the same
    /// lock and bomb-wall marking (one convention on both sides of a door). A wrap exit (0x75 W) is one-way, and so
    /// is 1:0x73's S door out of Dungeon 1 to 0:0x37 (round 31, the door trick), the one level exit to the overworld.
    #[test]
    fn exits_are_two_way_with_one_convention() {
        let map = GameMap::builtin();
        for (at, room) in map.rooms() {
            if at.in_cave || room.maze.is_some() {
                continue;
            }
            for exit in room.exits.values() {
                let Some(d) = Direction::from_exit(&exit.direction).filter(|d| *d != Direction::None) else {
                    continue;
                };
                if exit.wrap || (*at, d) == (loc(1, 0x73), Direction::S) {
                    continue;
                }
                let other = map.get(exit.destination).unwrap_or_else(|| panic!("{at} {d:?}: no room there"));
                if other.maze.is_some() {
                    continue;
                }
                let back = other.exits.get(d.opposite().name()).unwrap_or_else(|| panic!("{at} {d:?}: no way back"));
                assert_eq!(back.destination, *at, "{at} {d:?}");
                assert_eq!((back.locked, back.bomb_wall), (exit.locked, exit.bomb_wall), "{at} {d:?}");
            }
        }
    }

    /// Round 31 (phase IX): 1:0x73's S exit leads out of Dungeon 1 to 0:0x37 (whose `cave` exit leads back in), and it
    /// is the only N/S/E/W exit of a level to another level.
    #[test]
    fn only_dungeon_1s_entrance_leaves_its_level_by_a_door() {
        let map = GameMap::builtin();
        let out = &map.get(loc(1, 0x73)).unwrap().exits["S"];
        assert_eq!(out.destination, loc(0, 0x37));
        assert!(!out.locked && !out.bomb_wall && !out.wrap);
        assert_eq!(map.get(loc(0, 0x37)).unwrap().exits["cave"].destination, loc(1, 0x73));
        let leaving: Vec<_> = map
            .rooms()
            .iter()
            .flat_map(|(at, room)| room.exits.values().map(move |e| (*at, e)))
            .filter(|(at, e)| {
                Direction::from_exit(&e.direction).is_some_and(|d| d != Direction::None)
                    && e.destination.level != at.level
            })
            .map(|(at, e)| (at, e.direction.clone()))
            .collect();
        assert_eq!(leaving, vec![(loc(1, 0x73), "S".to_owned())]);
    }

    /// F030: a path search passes an intact bomb wall only in a `requires_bombs` room or once it is open.
    #[test]
    fn path_searches_pass_bomb_walls_only_where_link_may_bomb() {
        let map = GameMap::builtin();
        // Dungeon 1: 0x43's S wall into 0x53 (no bombs there); the path goes round through 0x42 and 0x52.
        let (a, b) = (loc(1, 0x43), loc(1, 0x53));
        assert!(map.get(a).unwrap().exits["S"].bomb_wall);
        assert_ne!(map.find_path(a, b), Some(vec![a, b]));
        let opened = BTreeSet::from([(a, "S".to_owned())]);
        assert_eq!(map.find_route(a, b, 99, &BTreeSet::new(), &opened), Some(vec![a, b]));
        // Dungeon 3: 0x4c (requires_bombs) E into Manhandla's room.
        let (c, m) = (loc(3, 0x4c), loc(3, 0x4d));
        assert_eq!(map.find_path(c, m), Some(vec![c, m]));
    }

    /// Round 22: 0x75's W exit into 0x74 is a wrap exit on Link's tile rows 5-14; the room-to-room search never takes
    /// it; `wrap` needs an overworld W exit with a span.
    #[test]
    fn the_wrap_exit_is_only_a_route_step_way() {
        let map = GameMap::builtin();
        let exit = &map.get(loc(0, 0x75)).unwrap().exits["W"];
        assert_eq!((exit.destination, exit.wrap, exit.span), (loc(0, 0x74), true, Some((5, 14))));
        assert!(!map.get(loc(0, 0x75)).unwrap().exits["E"].wrap);
        let mut fork = GameMap::builtin();
        for room in [0x75, 0x76] {
            fork.get_mut(loc(0, room)).unwrap().specialist = Some("ow-tektite".into());
        }
        let path = fork.find_path(loc(0, 0x76), loc(0, 0x74)).unwrap();
        assert!(!path.windows(2).any(|w| w == [loc(0, 0x75), loc(0, 0x74)]), "{path:?}");
        let bad = GAME_YAML.replacen("      wrap: true\n      span: [5, 14]\n", "      wrap: true\n", 1);
        assert_ne!(bad, GAME_YAML);
        let e = GameMap::from_yaml(&bad, ROUTES_YAML).unwrap_err().0;
        assert!(e.contains("wrap needs an overworld room's W exit with a span"), "{e}");
    }

    /// F165: every typo in game.yaml or routes.yaml that used to load as a default is an error naming the room or
    /// step and the key.
    #[test]
    fn route_and_room_typos_are_errors() {
        let step = "- {level: 0, room: '0x77', specialist: ow-start, entry: cave, exit: N}";
        assert!(ROUTES_YAML.contains(step));
        let route_cases = [
            ("exit: Q", step.replace("exit: N", "exit: Q"), "exit \"Q\""),
            ("exit: S (no such exit)", step.replace("exit: N", "exit: S"), "exit S is not an exit"),
            ("no entry/exit", step.replace(", entry: cave, exit: N", ""), "needs entry"),
            ("entry: n", step.replace("entry: cave", "entry: n"), "entry \"n\""),
            ("retreat: Z", step.replace("exit: N", "exit: N, retreat: Z"), "retreat \"Z\""),
            ("treasur: skip", step.replace("exit: N", "exit: N, treasur: skip"), "unknown key"),
            ("waypoint: hart", step.replace("exit: N", "exit: N, waypoint: hart"), "waypoint \"hart\""),
            ("in_cave: yes", step.replace("room: '0x77'", "room: '0x77', in_cave: yes"), "in_cave must be"),
            ("missing room", step.replace("level: 0, room: '0x77'", "level: 9, room: '0x7f'"), "no such room"),
            ("unquoted room", step.replace("'0x77'", "0x10"), "quoted hex room id"),
        ];
        for (name, line, expected) in route_cases {
            let routes = ROUTES_YAML.replacen(step, &line, 1);
            let e = GameMap::from_yaml(GAME_YAML, &routes).unwrap_err().0;
            assert!(e.contains(expected), "{name}: {e}");
            if name != "unquoted room" && name != "missing room" {
                assert!(e.contains("0x77"), "{name} names the room: {e}");
            }
        }
        let bombs = "requires_bombs: true    # The owner (Nov 8): the d2first";
        let room_cases = [
            ("requires_bombs: yes", bombs, bombs.replace(": true", ": yes"), "requires_bombs must be"),
            ("require_bombs typo", bombs, bombs.replace("requires_", "require_"), "unknown key"),
            ("locked: yes", "      locked: true", "      locked: yes".to_owned(), "locked must be"),
            ("span: [0]", "span: [0, 9]", "span: [0]".to_owned(), "span"),
            ("bomb_secret: [18]", "bomb_secret: [18, 12]", "bomb_secret: [18]".to_owned(), "bomb_secret"),
            ("push_block: N", "push_block: [N, S]", "push_block: N".to_owned(), "push_block must be a list"),
            ("unquoted location", "  location: '0x00'", "  location: 0x00".to_owned(), "quoted hex room id"),
            ("no rooms", "rooms:", "chambers:".to_owned(), "needs a `rooms:` list"),
        ];
        for (name, from, to, expected) in room_cases {
            assert!(GAME_YAML.contains(from), "{name}");
            let game = GAME_YAML.replacen(from, &to, 1);
            let e = GameMap::from_yaml(&game, ROUTES_YAML).unwrap_err().0;
            assert!(e.contains(expected), "{name}: {e}");
        }
        // The first room listed twice.
        let first = GAME_YAML.find("- level:").unwrap();
        let second = first + GAME_YAML[first..].find("\n- level:").unwrap() + 1;
        let duplicated = format!("{}{}", &GAME_YAML[..second], &GAME_YAML[first..]);
        let e = GameMap::from_yaml(&duplicated, ROUTES_YAML).unwrap_err().0;
        assert!(e.contains("listed twice"), "{e}");
    }

    /// Every overworld room is mapped; edge exits lead to the neighbouring room (a maze's loops to itself; out of
    /// column 0 W to room id - 1, the last room of the row above: 0x60's wrap exit into 0x5f, `direction_to`); each
    /// dungeon has its entrance cave; 0x1f's gap in the north wall reaches 0x0f.
    #[test]
    fn whole_overworld_is_mapped() {
        let map = GameMap::builtin();
        let mut entrances = Vec::new();
        for room in 0..0x80u8 {
            let at = loc(0, room);
            let r = map.get(at).unwrap_or_else(|| panic!("{at} missing"));
            for exit in r.exits.values() {
                let Some(d) = Direction::from_exit(&exit.direction) else {
                    if exit.direction == "cave" && exit.destination.level > 0 {
                        entrances.push((exit.destination.level, room));
                    }
                    continue;
                };
                let neighbour = at.direction_to(exit.destination) == d;
                assert!(neighbour || (r.maze.is_some() && exit.destination == at), "{at} {d:?}");
                assert!(map.contains(exit.destination), "{at} {d:?}");
            }
        }
        entrances.sort();
        assert_eq!(
            entrances,
            [(1, 0x37), (2, 0x3c), (3, 0x74), (4, 0x45), (5, 0x0b), (6, 0x22), (7, 0x42), (8, 0x6d), (9, 0x05)]
        );
        assert_eq!(map.get(loc(0, 0x1f)).unwrap().exits["N"].destination, loc(0, 0x0f));
        assert_eq!(map.get(loc(0, 0x74)).unwrap().exits["cave"].destination, loc(3, 0x7c));
    }

    /// Dungeon 3: the boss room (Manhandla) between the bombed E wall of 0x4c and the triforce room 0x3d; the owner's
    /// directions from the entrance (W N N W W N S S, the raft cellar, N E E N E E, N) follow real exits.
    #[test]
    fn d3_boss_room_and_lees_route() {
        let map = GameMap::builtin();
        let boss = map.get(loc(3, 0x4d)).unwrap();
        let exits: Vec<_> = boss.exits.iter().map(|(k, e)| (k.as_str(), e.destination, e.locked)).collect();
        assert_eq!(
            exits,
            [("N", loc(3, 0x3d), false), ("S", loc(3, 0x5d), false), ("W", loc(3, 0x4c), false)]
        );
        assert_eq!(boss.bomb_walls, ["W"]);
        assert_eq!((boss.enemies.get("Manhandla"), boss.treasure.as_deref()), (Some(&1), Some("heart-container")));
        assert_eq!(map.get(loc(3, 0x4c)).unwrap().bomb_walls, ["E"]);
        assert_eq!(map.get(loc(3, 0x3d)).unwrap().treasure.as_deref(), Some("triforce"));
        let cellar = L::new(3, 0x0f, true);
        assert_eq!(map.get(cellar).unwrap().treasure.as_deref(), Some("raft"));
        let mut at = loc(3, 0x7c);
        let mut rooms = vec![at.value];
        for exit in ["W", "N", "N", "W", "W", "N", "S", "S", "cave", "N", "N", "E", "E", "N", "E", "E", "N"] {
            at = map.get(at).unwrap().exits[exit].destination;
            rooms.push(at.value);
        }
        assert_eq!(
            rooms,
            [0x7c, 0x7b, 0x6b, 0x5b, 0x5a, 0x59, 0x49, 0x59, 0x69, 0x0f, 0x69, 0x59, 0x5a, 0x5b, 0x4b, 0x4c, 0x4d, 0x3d]
        );
        assert_eq!(map.get(loc(3, 0x5b)).unwrap().treasure.as_deref(), Some("bombs"));
    }

    /// Dungeon 4: the route's ways follow real exits (the direct way to the ladder, back W to 0x31; the clip way N
    /// through its locked door onto 0x21's island (round 21: the ladder clip leaves it), the plain way W, N, E round
    /// to 0x21 (round 20's; round 22 has both); the two bomb walls, the push-block shutter, Gleeok, the triforce); the
    /// stretch parts at 0x31 and rejoins at 0x11; the rooms' special keys are read.
    #[test]
    fn d4_lees_route_and_room_keys() {
        let map = GameMap::builtin();
        let walk = |exits: &[&str]| {
            let mut at = loc(4, 0x71);
            let mut rooms = vec![at.value];
            for exit in exits {
                at = map.get(at).unwrap().exits[*exit].destination;
                rooms.push(at.value);
            }
            rooms
        };
        let to_ladder = ["N", "N", "W", "N", "N", "E", "E", "cave", "N", "W"];
        // Round 22: from the rupee room N into the Keese room 0x01 (its key), E into 0x02, S into 0x12.
        let clips = walk(&[&to_ladder[..], &["N", "N", "N", "E", "S", "E", "N"]].concat());
        assert_eq!(
            clips,
            [0x71, 0x61, 0x51, 0x50, 0x40, 0x30, 0x31, 0x32, 0x60, 0x32, 0x31, 0x21, 0x11, 0x01, 0x02, 0x12, 0x13, 0x03]
        );
        let plain = walk(&[&to_ladder[..], &["W", "N", "E", "N", "N", "E", "S", "E", "N"]].concat());
        assert_eq!(plain[10..15], [0x31, 0x30, 0x20, 0x21, 0x11]);
        for (on, rooms) in [(true, clips), (false, plain)] {
            let steps: Vec<u8> = map.way_steps(DEFAULT_ROUTE, on).filter(|(_, s)| s.level == 4).map(|(_, s)| s.room).collect();
            assert_eq!(steps, rooms, "clips {on}");
        }
        let stretches = &map.stretches[DEFAULT_ROUTE];
        let names: Vec<&str> = stretches.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            ["d3-approach", "d4-island", "coast-heart", "lake-3e", "mountain", "dock-44", "woods", "ring-07", "arrow-20", "arrow-20n"]
        );
        let s = &stretches[1];
        let steps = &map.routes[DEFAULT_ROUTE];
        assert_eq!((s.name.as_str(), s.clips.len(), s.plain.len(), s.plain.end), ("d4-island", 2, 4, s.rejoin));
        assert_eq!((steps[s.clips.start].room, steps[s.plain.start].room, steps[s.rejoin].room), (0x31, 0x31, 0x11));
        let room = |id: u8| map.get(loc(4, id)).unwrap();
        // The Breakfast Room: a name, a block that reveals the stairs pushed any way, the ladder under it.
        let breakfast = room(0x32);
        assert_eq!(breakfast.name.as_deref(), Some("Breakfast Room*"), "a canonical name carries its mark");
        assert_eq!(breakfast.push_block, [Direction::N, Direction::S, Direction::E, Direction::W]);
        assert_eq!(breakfast.exits["cave"].destination, L::new(4, 0x60, true));
        assert_eq!(map.get(L::new(4, 0x60, true)).unwrap().treasure.as_deref(), Some("ladder"));
        // Named rooms: canonical names carry a `*` (the owner's, Nov 24, and the official ones he gave on Nov 28);
        // a name without it is a working name (Dungeon 3's raft room 0x69). A name is unique: the owner calls a room
        // by it.
        let names: Vec<&str> = map.rooms().values().filter_map(|r| r.name.as_deref()).collect();
        assert_eq!(names.iter().collect::<BTreeSet<_>>().len(), names.len(), "{names:?}");
        assert_eq!(map.get(loc(9, 0x10)).unwrap().name.as_deref(), Some("Reverse C*"));
        assert_eq!(map.get(loc(3, 0x69)).unwrap().name.as_deref(), Some("raft room"));
        // The two locked doors the route opens (0x30 E, 0x31 N, whose other side is 0x21 S), the bomb walls into and
        // out of the rupee room, the push-block shutter.
        assert!(room(0x30).exits["E"].locked && room(0x31).exits["N"].locked && room(0x21).exits["S"].locked);
        assert_eq!((room(0x21).bomb_walls.as_slice(), room(0x21).requires_bombs), (&["N".to_owned()][..], true));
        assert_eq!(room(0x11).bomb_walls, ["N", "E", "S", "W"]);
        assert_eq!((room(0x01).treasure.as_deref(), room(0x01).bomb_walls.as_slice()), (Some("key"), &["S".to_owned()][..]));
        assert!(room(0x11).requires_bombs && room(0x11).enemies.is_empty());
        assert_eq!(room(0x12).push_block_opens, Some(Direction::E));
        assert_eq!(map.get(loc(3, 0x3b)).unwrap().push_block_opens, Some(Direction::N));
        let boss = room(0x13);
        assert_eq!((boss.enemies.get("Gleeok2"), boss.treasure.as_deref()), (Some(&1), Some("heart-container")));
        assert_eq!(room(0x03).treasure.as_deref(), Some("triforce"));
    }

    /// A `stretch:` block (round 22): both ways' steps in the route, the clip way's first, tagged with their way and
    /// the stretch's name, numbered on; `stretches_of` finds it again. Its claims are checked: `parts` must be both
    /// ways' first step (left differently), `rejoins` the shared step after the block, each way a walk of game.yaml
    /// exits into the next step and the rejoin; unknown keys are errors.
    #[test]
    fn stretches_parse_and_check_their_claims() {
        let map = GameMap::builtin();
        let steps = &map.routes[DEFAULT_ROUTE];
        let s = &map.stretches[DEFAULT_ROUTE][1];
        assert_eq!(stretches_of(steps), map.stretches[DEFAULT_ROUTE]);
        assert!(s.clips.clone().all(|i| steps[i].way == Some(Way::Clips) && steps[i].stretch.as_deref() == Some("d4-island")));
        assert!(s.plain.clone().all(|i| steps[i].way == Some(Way::Plain)));
        assert_eq!(s.clips.end, s.plain.start, "the plain way follows the clip way");
        assert!(steps[s.clips.start - 1].way.is_none() && steps[s.rejoin].way.is_none());
        assert!(steps[s.plain.start].on_way(false) && !steps[s.plain.start].on_way(true) && steps[s.rejoin].on_way(true));
        let broken = |from: &str, to: &str| {
            let routes = ROUTES_YAML.replacen(from, to, 1);
            assert_ne!(routes, ROUTES_YAML, "{from}");
            GameMap::from_yaml(GAME_YAML, &routes).unwrap_err().0
        };
        let e = broken("parts: {level: 4, room: '0x31', entry: E}", "parts: {level: 4, room: '0x31', entry: W}");
        assert!(e.contains("parts at") && e.contains("d4-island"), "{e}");
        let e = broken("rejoins: {level: 4, room: '0x11', entry: S}", "rejoins: {level: 4, room: '0x12', entry: W}");
        assert!(e.contains("rejoins at"), "{e}");
        let e = broken("    - {level: 4, room: '0x20', specialist: vire, entry: S, exit: E, clear: false}\n", "");
        assert!(e.contains("the plain way") && e.contains("leaves by"), "{e}");
        let e = broken("    parts: {level: 4", "    part: x\n    parts: {level: 4");
        assert!(e.contains("part"), "{e}");
        // Round 29: both ways may leave the parts room by the same exit when their steps differ otherwise (Dungeon 9's
        // `ring-07`: the plain way's 0x07 keeps the kills of its fight), not when they are the same step.
        let ring = map.stretches[DEFAULT_ROUTE].iter().find(|s| s.name == "ring-07").expect("ring-07");
        assert_eq!((steps[ring.clips.start].banked_kills, steps[ring.plain.start].banked_kills), (None, Some(5)));
        let e = broken(
            "room: '0x07', specialist: wizzrobe, entry: cave, exit: S, banked_kills: 5, clear: true}",
            "room: '0x07', specialist: wizzrobe, entry: cave, exit: S, clear: false}",
        );
        assert!(e.contains("ring-07") && e.contains("as the same step"), "{e}");
    }

    /// `extends` needs a route above it and a `steps` list; a typo is a load error.
    #[test]
    fn route_extends_another_route() {
        let load = |text: &str| GameMap::from_yaml(GAME_YAML, text).map(|m| m.routes["b"].len());
        let a = "a:\n- {level: 0, room: '0x77', entry: start, exit: N}\n";
        let step = "{level: 0, room: '0x67', entry: S, exit: E}";
        assert_eq!(load(&format!("{a}b:\n  extends: a\n  steps:\n  - {step}\n")).unwrap(), 2);
        for (bad, why) in [
            (format!("b:\n  extends: a\n  steps:\n  - {step}\n{a}"), "not a route above it"),
            (format!("{a}b:\n  extends: a\n"), "needs a `steps:` list"),
            (format!("{a}b:\n  steps:\n  - {step}\n"), "needs `extends:`"),
            (format!("{a}b:\n  extends: a\n  stops: []\n  steps: []\n"), "unknown key"),
            (format!("{a}b: 7\n"), "not a list of steps"),
        ] {
            let error = load(&bad).unwrap_err().0;
            assert!(error.contains(why), "{error}");
        }
    }

    /// Phase X: `{include: NAME}` splices the steps of the block NAME of `blocks:` where it stands (two routes share
    /// one definition); a block's stretch is checked as the route's own; an unknown block, an include inside a block
    /// and a block no route includes are load errors.
    #[test]
    fn routes_include_blocks() {
        let load = |text: &str| GameMap::from_yaml(GAME_YAML, text);
        let start = "{level: 0, room: '0x77', entry: start, exit: N}";
        let block = "blocks:\n  k:\n  - {level: 0, room: '0x67', entry: S, exit: E}\n  - {level: 0, room: '0x68', entry: W, exit: N}\n";
        let map = load(&format!("a:\n- {start}\n- include: k\nb:\n  states: bee\n  steps:\n  - {start}\n  - include: k\n{block}")).unwrap();
        assert_eq!(map.routes["a"], map.routes["b"]);
        assert_eq!(map.routes["a"].iter().map(|s| s.room).collect::<Vec<_>>(), [0x77, 0x67, 0x68]);
        assert_eq!(map.routes.keys().collect::<Vec<_>>(), ["a", "b"], "a block is no route");
        let shipped = GameMap::builtin();
        let d2 = &shipped.routes[DEFAULT_ROUTE];
        let island = shipped.stretches[DEFAULT_ROUTE].iter().find(|s| s.name == "d4-island").expect("d4-island, a block's");
        assert_eq!((d2[island.rejoin].level, d2[island.rejoin].room), (4, 0x11));
        for (bad, why) in [
            (format!("a:\n- {start}\n- include: j\n{block}"), "\"j\" is not a block"),
            (format!("a:\n- {start}\n{block}"), "block \"k\" is included by no route"),
            (format!("a:\n- {start}\n- include: k\nblocks:\n  k:\n  - include: k\n"), "an include inside a block"),
            (format!("a:\n- {start}\n- {{include: k, level: 0}}\n{block}"), "unknown key"),
            (format!("a:\n- {start}\n- include: k\nblocks:\n  k: []\n"), "non-empty list"),
        ] {
            let error = load(&bad).unwrap_err().0;
            assert!(error.contains(why), "{why}: {error}");
        }
    }

    /// Round 26: the default route goes on from the D5 triforce (step 204 since round 31) to the D7 triforce (scouted
    /// as the route `d7`, merged Nov 16): the whirlwind out of 0x0b into 0x45 (`exit`/`entry: recorder`), the dock-44
    /// stretch, the two purchases (`waypoint: arrows` / `food` in the shops' caves), the pond 0x42 into Dungeon 7, its
    /// candle cellar (`waypoint: candle`) and tunnel, its triforce at step 243; the shops' and the pond's secrets load
    /// from game.yaml `entrance:`.
    #[test]
    fn the_leg_to_dungeon_7_speaks_the_new_vocabulary() {
        let map = GameMap::builtin();
        let (base, steps) = (205, &map.routes[DEFAULT_ROUTE]);
        assert_eq!((steps[204].location(), steps[204].exit.as_str()), (loc(5, 0x14), "triforce"));
        let at = |i: usize| (steps[i].location(), steps[i].entry.as_str(), steps[i].exit.as_str());
        assert_eq!(at(205), (loc(0, 0x0b), "cave", RECORDER));
        assert_eq!(at(206), (loc(0, 0x45), RECORDER, "S"));
        assert_eq!(whirlwind_level(loc(0, 0x45)), Some(4));
        let waypoints: Vec<(usize, &str)> =
            steps[..244].iter().enumerate().skip(base).filter_map(|(i, s)| Some((i, s.waypoint.as_deref()?))).collect();
        assert_eq!(waypoints, [(214, "arrows"), (217, "food"), (234, "candle")]);
        assert_eq!(steps[214].rupee_reserve, Some(2));
        assert_eq!(at(223), (loc(0, 0x42), "S", "cave"));
        assert_eq!(at(224), (loc(7, 0x79), "S", "N"));
        assert_eq!(at(240), (L::new(7, 0x7b, true), "S", "W"));
        assert_eq!(at(243), (loc(7, 0x2b), "W", "triforce"));
        assert_eq!(map.stretches[DEFAULT_ROUTE].iter().filter(|s| s.rejoin < 244).last().unwrap().name, "dock-44");
        assert_eq!(map.get(loc(0, 0x34)).unwrap().secret, Some(Secret::Armos((8, 8))));
        assert_eq!(map.get(loc(0, 0x42)).unwrap().secret, Some(Secret::Recorder((12, 10))));
        assert_eq!(map.get(loc(0, 0x44)).unwrap().secret, None, "an open mouth");
        // Visits: 0x55 from N is the leg's second (d2first's coast stretch first), 0x44 from S the first.
        assert_eq!(map.visits[DEFAULT_ROUTE][207], 2);
        assert_eq!(map.visits[DEFAULT_ROUTE][213], 1);
    }

    /// Round 27's steps 244-276 of `d2first` since round 31 (scouted as the route `d6`, merged): the stretch `woods`,
    /// the pushed gravestone (`Secret::Push`, only in a room with a `cave` exit), `waypoint: sword` on its cave,
    /// Dungeon 6's reserves and `keep_out` doorways; the loader refuses `keep_out` off a dungeon doorway and `waypoint:
    /// sword` off a sword cave. Round 31 (phase IX): 0x78 `drops: first`, 0x29's key taken, no bombs on the Vires of
    /// 0x39 and 0x2d (`bombs: tenth`); the loader refuses another `drops:`.
    #[test]
    fn the_d6_steps_speak_the_new_vocabulary() {
        let map = GameMap::builtin();
        let (base, steps) = (244, &map.routes[DEFAULT_ROUTE]);
        assert_eq!(steps.len(), 354);
        let at = |i: usize| (steps[i].location(), steps[i].entry.as_str(), steps[i].exit.as_str());
        assert_eq!(at(243), (loc(7, 0x2b), "W", "triforce"));
        assert_eq!(at(244), (loc(0, 0x42), "cave", "S"));
        assert_eq!(at(249), (loc(0, 0x61), "N", MAZE_EXIT));
        assert_eq!(at(255), (loc(0, 0x21), "S", "cave"));
        assert_eq!((at(256), steps[256].waypoint.as_deref()), ((L::new(0, 0x21, true), "S", "S"), Some("sword")));
        assert_eq!(at(271), (L::new(6, 0x08, true), "S", "E"));
        assert_eq!(at(276), (loc(6, 0x0c), "S", "triforce"));
        let woods = map.stretches[DEFAULT_ROUTE].iter().find(|s| s.name == "woods").unwrap();
        assert_eq!((woods.name.as_str(), woods.clips.clone(), woods.plain.clone(), woods.rejoin), ("woods", 246..248, 248..252, 252));
        let reserves: Vec<(usize, Option<u8>, Option<u8>)> = steps[base..277]
            .iter()
            .enumerate()
            .filter(|(_, s)| s.bomb_reserve.is_some() || s.rupee_reserve.is_some())
            .map(|(i, s)| (base + i, s.bomb_reserve, s.rupee_reserve))
            .collect();
        assert_eq!(reserves, [(244, Some(2), None), (268, Some(1), None), (275, None, Some(0))]);
        let drops: Vec<usize> = (0..steps.len()).filter(|&i| steps[i].drops_first).collect();
        assert_eq!((drops, at(262)), (vec![262], (loc(6, 0x78), "E", "N")), "the ringleader room only");
        assert_eq!((at(268), steps[268].treasure), ((loc(6, 0x29), "W", "S"), TreasureRule::Take), "0x29's key");
        let own_bombs: Vec<(usize, &str)> =
            steps[base..277].iter().enumerate().filter_map(|(i, s)| Some((base + i, s.bombs.as_deref()?))).collect();
        assert_eq!(own_bombs, [(269, "tenth"), (273, "tenth")], "the Vires of 0x39 and 0x2d after the magic sword");
        assert_eq!((steps[269].room, steps[273].room), (0x39, 0x2d));
        let load = |routes: &str| GameMap::from_yaml(GAME_YAML, routes).map(|_| ()).map_err(|e| e.0);
        let typo = ROUTES_YAML.replacen("drops: first,", "drops: last,", 1);
        assert_ne!(typo, ROUTES_YAML);
        assert!(load(&typo).unwrap_err().contains("drops \"last\" is not one of first"));
        assert_eq!(map.get(loc(0, 0x21)).unwrap().secret, Some(Secret::Push((18, 10))));
        assert_eq!(map.get(loc(0, 0x1e)).unwrap().secret, None, "a pushed rock no route enters");
        assert_eq!(map.get(L::new(0, 0x21, true)).unwrap().treasure.as_deref(), Some("magic-sword"));
        let kept_out: Vec<(L, &str)> = map
            .rooms()
            .values()
            .flat_map(|r| r.exits.values().filter(|e| e.keep_out).map(|e| (r.location, e.direction.as_str())))
            .collect();
        // Round 29: Dungeon 9's key doors off the route (0x26 S and W, 0x63 N and S). Round 31: Dungeon 1's
        // 0x73 N / 0x63 S key door, left only after the trip out S has opened it.
        assert_eq!(
            kept_out,
            [
                (loc(1, 0x63), "S"),
                (loc(1, 0x73), "N"),
                (loc(6, 0x28), "N"),
                (loc(6, 0x29), "N"),
                (loc(6, 0x2c), "S"),
                (loc(8, 0x4e), "W"),
                (loc(8, 0x5e), "E"),
                (loc(9, 0x26), "S"),
                (loc(9, 0x26), "W"),
                (loc(9, 0x63), "N"),
                (loc(9, 0x63), "S"),
            ]
        );
        let load = |game: &str, routes: &str| GameMap::from_yaml(game, routes).map(|_| ()).map_err(|e| e.0);
        let overworld = GAME_YAML.replacen("      location: '0x01'\n", "      location: '0x01'\n      keep_out: true\n", 1);
        assert_ne!(overworld, GAME_YAML);
        assert!(load(&overworld, ROUTES_YAML).unwrap_err().contains("keep_out is a dungeon room's doorway"));
        // (d3first shares the bow's cellar: a second sword step there would be refused by its own_models_until
        // marker first, so the marker goes for this check.)
        let cellar = ROUTES_YAML
            .replacen("exit: N, waypoint: bow", "exit: N, waypoint: sword", 1)
            .replacen("  own_models_until: {waypoint: sword}\n", "", 1);
        assert_ne!(cellar, ROUTES_YAML);
        assert!(load(GAME_YAML, &cellar).unwrap_err().contains("waypoint sword takes a sword"));
    }

    /// The 100% route's shortcut (`crate::rocks`): 0x23's rock is a secret over its `cave` exit on that route alone, the
    /// shortcut cave's exit N is its middle stairs, to 0x79, and an exit that leads elsewhere is refused.
    #[test]
    fn the_shortcut_cave_is_the_100_percent_routes() {
        let map = GameMap::builtin();
        let own = map.for_route("hundred");
        assert!(own.pushes_rocks && !map.pushes_rocks && !map.for_route("d3first").pushes_rocks);
        assert_eq!(own.get(loc(0, 0x23)).unwrap().secret, Some(Secret::Rock((8, 10))));
        assert_eq!(map.get(loc(0, 0x23)).unwrap().secret, None, "no other route enters it");
        let cave = own.get(L::new(0, 0x23, true)).unwrap();
        assert_eq!(cave.exits["N"].destination, loc(0, 0x79));
        let rooms = ["W", "N", "E", "S"].map(|e| crate::rocks::shortcut_exit_room(0x23, e));
        assert_eq!(rooms, [Some(0x49), Some(0x79), Some(0x1D), None]);
        let to = "    N:\n      level: 0\n      location: '0x79'\n";
        assert_eq!(GAME_YAML.matches(to).count(), 1);
        let e = GameMap::from_yaml(&GAME_YAML.replacen(to, &to.replace("0x79", "0x49"), 1), ROUTES_YAML).unwrap_err().0;
        assert!(e.contains("the shortcut cave's stairs lead to 0:0x79"), "{e}");
    }

    /// Round 28's steps 277-292 of `d2first` since round 31 (scouted as the route `d8`, merged; one way: no stretch):
    /// the two recorder plays out of 0x22, the burned tree (`Secret::Burn`, only in a room with a `cave` exit), a
    /// step's own bomb mode (`bombs:`), 0x3f's bombs by the owner's rule, the reserves; the loader refuses an unknown
    /// bomb mode. Round 31 (phase IX): 0x4c's key is left.
    #[test]
    fn the_d8_steps_speak_the_new_vocabulary() {
        let map = GameMap::builtin();
        let (base, steps) = (277, &map.routes[DEFAULT_ROUTE]);
        let own = &steps[base..293];
        assert!(own.iter().all(|s| s.way.is_none() && s.stretch.is_none()), "one way");
        let at = |i: usize| (steps[i].location(), steps[i].entry.as_str(), steps[i].exit.as_str());
        assert_eq!(at(277), (loc(0, 0x22), "cave", RECORDER));
        assert_eq!(at(276), (loc(6, 0x0c), "S", "triforce"));
        assert_eq!(at(278), (loc(0, 0x3c), RECORDER, "S"));
        assert_eq!(at(282), (loc(0, 0x6d), "N", "cave"));
        assert_eq!(at(283), (loc(8, 0x7e), "S", "N"));
        assert_eq!(at(289), (L::new(8, 0x2f, true), "S", "W"));
        assert_eq!(at(292), (loc(8, 0x2c), "S", "triforce"));
        let families: Vec<&str> = own.iter().map(|s| s.specialist.as_deref().unwrap()).collect();
        assert_eq!(
            families,
            [
                "ow-lynel", "ow-octorok", "ow-octorok", "ow-moblin", "ow-moblin", "ow-moblin", "stalfos-keese-gel",
                "boss-manhandla", "darknut", "darknut", "darknut", "darknut", "equipment-room", "pols-voice",
                "boss-gleeok", "stalfos-keese-gel",
            ]
        );
        let own_bombs: Vec<(usize, &str)> =
            own.iter().enumerate().filter_map(|(i, s)| Some((base + i, s.bombs.as_deref()?))).collect();
        assert_eq!(own_bombs, [(284, "required")], "8:0x6e, boss-manhandla's crossing");
        let rules: Vec<(usize, TreasureRule)> = own
            .iter()
            .enumerate()
            .filter(|(_, s)| s.treasure != TreasureRule::Take)
            .map(|(i, s)| (base + i, s.treasure))
            .collect();
        assert_eq!(
            rules,
            [(284, TreasureRule::Skip), (286, TreasureRule::Skip), (288, TreasureRule::IfBombsBelow(5)), (290, TreasureRule::Skip)]
        );
        assert_eq!(at(290), (loc(8, 0x4c), "cave", "N"));
        let reserves: Vec<(usize, Option<u8>, Option<u8>)> = own
            .iter()
            .enumerate()
            .filter(|(_, s)| s.bomb_reserve.is_some() || s.rupee_reserve.is_some())
            .map(|(i, s)| (base + i, s.bomb_reserve, s.rupee_reserve))
            .collect();
        // 2.0.2.0: 8:0x4c's `rupee_reserve: 8` went with its arrows (`arrows: false`).
        assert_eq!(reserves, [(277, Some(1), None), (285, Some(2), None), (291, Some(1), None)]);
        assert!(!own[290 - base].arrows);
        assert_eq!(map.get(loc(0, 0x6d)).unwrap().secret, Some(Secret::Burn((20, 4))));
        assert_eq!(map.get(loc(0, 0x4d)).unwrap().secret, None, "the shop tree: a burned tree no route enters");
        assert!(map.requires_bombs(loc(8, 0x6e)) && map.requires_bombs(loc(8, 0x4c)));
        let load = |game: &str, routes: &str| GameMap::from_yaml(game, routes).map(|_| ()).map_err(|e| e.0);
        let typo = ROUTES_YAML.replacen("bombs: required}", "bombs: always}", 1);
        assert_ne!(typo, ROUTES_YAML);
        assert!(load(GAME_YAML, &typo).unwrap_err().contains("bombs \"always\" is not one of"));
    }

    /// Round 29's steps 293-353 of `d2first` since round 31 (scouted as the route `d9`, merged) to the end of the game:
    /// the whirlwind out of 0x6d, 0x47's tree and heart cave, the rock wall over Dungeon 9's stairs, the ring and the
    /// silver arrow as waypoints, the kills the game keeps (`banked_kills`), `sword: false`, the last step's `exit:
    /// end`, and (round 29's states step) the three one-step stretches of the block clips; the loader refuses each of
    /// them where it cannot be. Round 31 (phase IX): 0x66 N into 0x56, its W wall into 0x55 from E (0x65 left out).
    #[test]
    fn the_d9_steps_speak_the_new_vocabulary() {
        let map = GameMap::builtin();
        let (base, steps) = (293, &map.routes[DEFAULT_ROUTE]);
        assert_eq!(steps.len(), 354);
        assert_eq!((steps[292].location(), steps[292].exit.as_str()), (loc(8, 0x2c), "triforce"));
        let ways: Vec<(usize, Way, &str)> = steps[base..]
            .iter()
            .enumerate()
            .filter_map(|(i, s)| Some((base + i, s.way?, s.stretch.as_deref()?)))
            .collect();
        assert_eq!(
            ways,
            [
                (321, Way::Clips, "ring-07"),
                (322, Way::Plain, "ring-07"),
                (334, Way::Clips, "arrow-20"),
                (335, Way::Plain, "arrow-20"),
                (339, Way::Clips, "arrow-20n"),
                (340, Way::Plain, "arrow-20n"),
            ],
            "three stretches of one step a way"
        );
        // The two ways of each leave the room alike and differ in what the first visit left there.
        for (clip, plain) in [(321, 322), (334, 335), (339, 340)] {
            let (c, p) = (&steps[clip], &steps[plain]);
            assert_eq!((c.location(), &c.entry, &c.exit), (p.location(), &p.entry, &p.exit));
            assert_eq!(map.visits[DEFAULT_ROUTE][clip], map.visits[DEFAULT_ROUTE][plain], "one state name for both ways");
        }
        let at = |i: usize| (steps[i].location(), steps[i].entry.as_str(), steps[i].exit.as_str());
        assert_eq!(at(293), (loc(0, 0x6d), "cave", RECORDER));
        assert_eq!(at(294), (loc(0, 0x37), RECORDER, "E"));
        assert_eq!(at(297), (loc(0, 0x47), "E", "cave"));
        assert_eq!((at(298), steps[298].waypoint.as_deref()), ((L::new(0, 0x47, true), "S", "S"), Some("heart")));
        assert_eq!(at(307), (loc(0, 0x05), "E", "cave"));
        assert_eq!(at(308), (loc(9, 0x76), "S", "N"));
        assert_eq!(at(309), (loc(9, 0x66), "S", "N"));
        assert_eq!((at(310), steps[310].specialist.as_deref()), ((loc(9, 0x56), "S", "W"), Some("like-like")));
        assert_eq!(at(311), (loc(9, 0x55), "E", "cave"));
        assert!(map.requires_bombs(loc(9, 0x56)) && map.get(loc(9, 0x56)).unwrap().exits["W"].bomb_wall);
        assert!(!steps.iter().any(|s| s.location() == loc(9, 0x65)), "0x65 left the route");
        assert_eq!((at(320), steps[320].waypoint.as_deref()), ((L::new(9, 0x00, true), "S", "N"), Some("ring")));
        assert_eq!((at(337), steps[337].waypoint.as_deref()), ((L::new(9, 0x4f, true), "S", "N"), Some("silver-arrow")));
        assert_eq!(at(352), (loc(9, 0x42), "S", "N"));
        assert_eq!(at(353), (loc(9, 0x32), "S", END_EXIT));
        // The two passes of the tunnel 0x75: in right and out left, then in left and out right.
        let tunnel: Vec<(usize, &str, u32)> = steps
            .iter()
            .enumerate()
            .filter(|(_, s)| s.location() == L::new(9, 0x75, true))
            .map(|(i, s)| (i, s.exit.as_str(), map.visits[DEFAULT_ROUTE][i]))
            .collect();
        assert_eq!(tunnel, [(333, "W", 1), (341, "E", 2)]);
        let families: BTreeSet<&str> = steps[base..].iter().map(|s| s.specialist.as_deref().unwrap()).collect();
        // 2.0.5.0: 0x28 and 0x27 on the leg are ow-peahat's (the owner, Dec 10: "move those two over to peahat").
        let expected = [
            "equipment-room", "ganon", "lanmola", "like-like", "ow-boulder", "ow-leever", "ow-lynel", "ow-moblin",
            "ow-octorok", "ow-peahat", "ow-zora", "patra", "stalfos-keese-gel", "wizzrobe", "zol",
        ];
        assert_eq!(families, expected.into_iter().collect());
        let own_bombs: Vec<(usize, &str)> =
            steps[base..].iter().enumerate().filter_map(|(i, s)| Some((base + i, s.bombs.as_deref()?))).collect();
        assert_eq!(
            own_bombs,
            [(305, "never"), (307, "required"), (310, "required")],
            "overworld 0x07's cave, 0x05's rock wall and 9:0x56's W wall (like-like)"
        );
        let kept: Vec<(usize, L, u8)> = steps
            .iter()
            .enumerate()
            .filter_map(|(i, s)| Some((i, s.location(), s.banked_kills?)))
            .collect();
        assert_eq!(
            kept,
            [(322, loc(9, 0x07), 5), (338, loc(9, 0x10), 5), (340, loc(9, 0x20), 15), (342, loc(9, 0x61), 15)],
            "the plain way's"
        );
        let unarmed: Vec<usize> = steps.iter().enumerate().filter(|(_, s)| !s.sword).map(|(i, _)| i).collect();
        assert_eq!(unarmed, [327], "9:0x06, the old man");
        let rules: Vec<(usize, TreasureRule)> = steps[base..]
            .iter()
            .enumerate()
            .filter(|(_, s)| s.treasure != TreasureRule::Take)
            .map(|(i, s)| (base + i, s.treasure))
            .collect();
        let (skip, clear) = (TreasureRule::Skip, TreasureRule::Clear);
        assert_eq!(
            rules,
            [
                (310, skip),
                (313, clear),
                (314, skip),
                (315, skip),
                (316, skip),
                (317, skip),
                (324, skip),
                (325, skip),
                (331, skip),
                (335, clear),
            ]
        );
        let reserves: Vec<(usize, Option<u8>, Option<u8>)> = steps[base..]
            .iter()
            .enumerate()
            .filter(|(_, s)| s.bomb_reserve.is_some() || s.rupee_reserve.is_some())
            .map(|(i, s)| (base + i, s.bomb_reserve, s.rupee_reserve))
            .collect();
        assert_eq!(
            reserves,
            [
                (293, Some(5), None),
                (308, Some(4), Some(0)),
                (311, Some(3), None),
                (317, Some(2), None),
                (318, Some(1), None),
                (319, Some(0), None),
                (327, Some(4), None),
                (328, Some(3), None),
                (336, Some(2), None),
                (346, Some(1), None),
                (349, Some(0), None),
                (352, None, Some(0)),
            ]
        );
        assert_eq!(map.get(loc(0, 0x47)).unwrap().secret, Some(Secret::Burn((22, 14))));
        assert_eq!(map.get(loc(0, 0x05)).unwrap().bomb_secret, Some((10, 12)));
        assert_eq!(map.get(loc(0, 0x05)).unwrap().exits["cave"].destination, loc(9, 0x76));
        assert_eq!(map.get(loc(9, 0x66)).unwrap().requires_pieces, Some(8));
        let shut: Vec<(L, &str)> = map
            .rooms()
            .values()
            .flat_map(|r| r.exits.values().filter(|e| e.never_opens).map(|e| (r.location, e.direction.as_str())))
            .collect();
        assert_eq!(shut, [(loc(9, 0x31), "S"), (loc(9, 0x41), "S")]);
        // No path search goes back through a shutter that never opens: from 0x41 the way to 0x51 is none.
        assert_eq!(map.find_path(loc(9, 0x41), loc(9, 0x51)), None);
        assert!(map.find_path(loc(9, 0x51), loc(9, 0x41)).is_some());
        let load = |game: &str, routes: &str| GameMap::from_yaml(game, routes).map(|_| ()).map_err(|e| e.0);
        let swap = |old: &str, new: &str| {
            assert!(ROUTES_YAML.contains(old), "{old}");
            load(GAME_YAML, &ROUTES_YAML.replacen(old, new, 1)).unwrap_err()
        };
        let e = swap("entry: S, exit: end, clear: true}", "entry: S, exit: end, clear: true}\n  - {level: 9, room: '0x42', specialist: ganon, entry: S, exit: N}");
        assert!(e.contains("exit end is the route's last step"), "{e}");
        let e = swap("entry: E, exit: cave, bomb_reserve: 3, clear: false}", "entry: E, exit: cave, bomb_reserve: 3, banked_kills: 2, clear: false}");
        assert!(e.contains("no earlier step of the route is in this room"), "{e}");
        let e = swap("exit: S, banked_kills: 5, clear: true}", "exit: S, banked_kills: 16, clear: true}");
        assert!(e.contains("banked_kills must be 1-15"), "{e}");
        let e = swap("exit: N, waypoint: ring, clear: false}", "exit: N, waypoint: silver-arrow, clear: false}");
        assert!(e.contains("waypoint silver-arrow takes silver-arrow in the cellar"), "{e}");
        let e = swap("exit: W, sword: false", "exit: W, sword: no thanks");
        assert!(e.contains("sword must be true or false"), "{e}");
        let overworld = GAME_YAML.replacen("      location: '0x01'\n", "      location: '0x01'\n      never_opens: true\n", 1);
        assert_ne!(overworld, GAME_YAML);
        assert!(load(&overworld, ROUTES_YAML).unwrap_err().contains("never_opens is a dungeon room's doorway"));
    }

    /// Round 32, `grant:` (a route grant, `crate::cheats`): no step of any route grants (the owner, Nov 21: d3first's
    /// bag of 8 bombs at Dungeon 5's entrance is gone); the key still parses, and an item the ledger doesn't cheat, a
    /// count that isn't a byte or a grant of nothing is refused.
    #[test]
    fn a_step_grant_names_cheated_items() {
        use crate::cheats::ItemCounts;
        let map = GameMap::builtin();
        let grants: Vec<(&str, MapLocation, ItemCounts<u8>)> = map
            .routes
            .iter()
            .flat_map(|(name, steps)| steps.iter().map(move |s| (name.as_str(), s)))
            .filter(|(_, s)| s.grant != ItemCounts::default())
            .map(|(name, s)| (name, s.location(), s.grant))
            .collect();
        assert_eq!(grants, []);
        let entrance = "specialist: gibdo, entry: S, exit: N, bomb_reserve: 8}";
        assert!(ROUTES_YAML.contains(entrance));
        let granting = entrance.replace("8}", "8, grant: {bombs: 8}}");
        let map = GameMap::from_yaml(GAME_YAML, &ROUTES_YAML.replacen(entrance, &granting, 1)).unwrap();
        let granted: Vec<u8> = map.routes.values().flatten().map(|s| s.grant.bombs).filter(|&n| n > 0).collect();
        assert_eq!(granted, [8]);
        let swap = |new: &str| {
            let new = format!("specialist: gibdo, entry: S, {new}");
            GameMap::from_yaml(GAME_YAML, &ROUTES_YAML.replacen(entrance, &new, 1)).unwrap_err().0
        };
        let e = swap("exit: N, bomb_reserve: 8, grant: {arrows: 8}}");
        assert!(e.contains("grant: unknown key"), "{e}");
        let e = swap("exit: N, bomb_reserve: 8, grant: {bombs: 300}}");
        assert!(e.contains("grant: bombs"), "{e}");
        let e = swap("exit: N, bomb_reserve: 8, grant: {bombs: 0}}");
        assert!(e.contains("grants nothing"), "{e}");
        let e = swap("exit: N, bomb_reserve: 8, grant: {candles: 1}}");
        assert!(e.contains("grant: unknown key"), "the blue candle's flame comes on demand only: {e}");
    }

    /// The cheated blue candle's switch (routes.yaml `cheats:`, the owner, Dec 11): on for the 100% route alone
    /// (`hundred`, from its first tree), off on every other; a route named turns it on; an unknown route or key, or
    /// a value that isn't true or false, is refused.
    #[test]
    fn the_cheats_switch_is_off_unless_a_route_names_it() {
        let map = GameMap::builtin();
        assert_eq!(map.cheats.iter().collect::<Vec<_>>(), [(&"hundred".to_owned(), &Cheats { blue_candle: true })]);
        let shipped = "cheats:\n  hundred:\n    blue_candle: true\n";
        assert_eq!(ROUTES_YAML.matches(shipped).count(), 1);
        let with = |text: &str| GameMap::from_yaml(GAME_YAML, &ROUTES_YAML.replacen(shipped, &format!("cheats:\n{text}\n"), 1));
        let on = with("  d3first: {blue_candle: true}").unwrap();
        assert_eq!(on.cheats.get("d3first"), Some(&Cheats { blue_candle: true }));
        assert_eq!((on.cheats.get("d2first"), on.cheats.get("hundred")), (None, None));
        let e = with("  d4first: {blue_candle: true}").unwrap_err().0;
        assert!(e.contains("cheats:") && e.contains("is no route"), "{e}");
        let e = with("  d3first: {red_candle: true}").unwrap_err().0;
        assert!(e.contains("cheats: d3first") && e.contains("unknown key"), "{e}");
        let e = with("  d3first: {blue_candle: 1}").unwrap_err().0;
        assert!(e.contains("blue_candle must be true or false"), "{e}");
    }

    /// `default_states: true` (routes.yaml, on a route with its own start states): a task that names no
    /// `state_routes` draws the route's states too. `d3first` says so; the 100% route's part does not, so its states
    /// are its own tasks' alone. The key is true or false.
    #[test]
    fn a_routes_states_are_every_tasks_only_where_it_says_so() {
        let map = GameMap::builtin();
        assert_eq!(map.default_state_routes(), [DEFAULT_ROUTE, "d3first", "clips-gauntlet"]);
        assert_eq!(map.default_states.iter().collect::<Vec<_>>(), ["d3first"]);
        assert!(map.namespace("hundred").is_some() && !map.default_states.contains("hundred"));
        let key = "  default_states: true\n";
        assert_eq!(ROUTES_YAML.matches(key).count(), 1);
        let load = |routes: &str| GameMap::from_yaml(GAME_YAML, routes).map_err(|e| e.0);
        let without = load(&ROUTES_YAML.replacen(key, "", 1)).unwrap();
        assert_eq!(without.default_state_routes(), [DEFAULT_ROUTE, "clips-gauntlet"]);
        let off = load(&ROUTES_YAML.replacen(key, "  default_states: false\n", 1)).unwrap();
        assert!(off.default_states.is_empty());
        let e = load(&ROUTES_YAML.replacen(key, "  default_states: 1\n", 1)).unwrap_err();
        assert!(e.contains("default_states must be true or false"), "{e}");
        // A route that continues a marked one in the same states is as marked; one with its own states is not.
        let step = "- {level: 0, room: '0x59', entry: W, exit: E}";
        let marked = format!("{ROUTES_YAML}\nmarked:\n  states: marked\n  default_states: true\n  steps:\n  {step}\n");
        let map = load(&format!(
            "{marked}same:\n  extends: marked\n  steps: []\nown:\n  extends: marked\n  states: own\n  steps: []\n"
        ));
        let marks = map.unwrap().default_states;
        assert!(marks.contains("marked") && marks.contains("same") && !marks.contains("own"), "{marks:?}");
    }

    /// The loader refuses whirlwind steps that don't pair up, a whirlwind into a room it never lands in, and a
    /// purchase or candle waypoint on a room whose treasure isn't the ware.
    #[test]
    fn whirlwind_and_purchase_steps_are_checked() {
        let d7 = |old: &str, new: &str| {
            assert!(ROUTES_YAML.contains(old), "{old}");
            GameMap::from_yaml(GAME_YAML, &ROUTES_YAML.replacen(old, new, 1)).unwrap_err().0
        };
        let landing = "{level: 0, room: '0x45', specialist: ow-peahat, entry: recorder, exit: S}";
        let e = d7(landing, "{level: 0, room: '0x45', specialist: ow-peahat, entry: N, exit: S}");
        assert!(e.contains("the next step is where the whirlwind sets Link down"), "{e}");
        let e = d7(landing, "{level: 0, room: '0x55', specialist: ow-zora, entry: recorder, exit: S}");
        assert!(e.contains("sets Link down only in"), "{e}");
        let first = "{level: 0, room: '0x0b', specialist: ow-leever, entry: cave, exit: recorder}";
        let e = d7(first, "{level: 0, room: '0x0b', specialist: ow-leever, entry: cave, exit: S}");
        assert!(e.contains("entry recorder needs the step before it to exit recorder"), "{e}");
        let e = d7("exit: S, waypoint: arrows", "exit: S, waypoint: food");
        assert!(e.contains("waypoint food buys food"), "{e}");
        let e = d7("exit: N, waypoint: candle, clear: false}", "exit: N, waypoint: arrows, clear: false}");
        assert!(e.contains("waypoint arrows buys wood-arrow in an overworld cave"), "{e}");
        let e = d7("exit: N, waypoint: candle, clear: false}", "exit: N, waypoint: candle, rupee_reserve: 300, clear: false}");
        assert!(e.contains("rupee_reserve"), "{e}");
    }

    /// Raft crossings are exits (a route may sail) that path searches use only once they are "opened"; a dock has
    /// the tile Link sails from.  A room name must be plain text; `push_block_opens` must name a door.
    #[test]
    fn raft_exits_names_and_push_block_doors_parse() {
        let map = GameMap::builtin();
        let dock = &map.get(loc(0, 0x55)).unwrap().exits["N"];
        assert_eq!((dock.destination, dock.raft, dock.dock), (loc(0, 0x45), true, Some((16, 8))));
        let pier = &map.get(loc(0, 0x45)).unwrap().exits["S"];
        assert_eq!((pier.destination, pier.raft, pier.dock), (loc(0, 0x55), true, None));
        assert!(!map.get(loc(0, 0x55)).unwrap().exits["S"].raft);
        // 0x65 N of the dock room: without the raft there is no way from 0x55 on to the island; with it, one room.
        let (from, island) = (loc(0, 0x55), loc(0, 0x45));
        assert_eq!(map.find_path(from, island), None);
        let sailed: BTreeSet<(L, String)> = [(from, "N".to_owned())].into_iter().collect();
        assert_eq!(map.find_route(from, island, 0, &BTreeSet::new(), &sailed), Some(vec![from, island]));

        let edit = |from: &str, to: &str| GameMap::from_yaml(&GAME_YAML.replacen(from, to, 1), ROUTES_YAML).map(|_| ());
        for (from, to, why) in [
            ("  name: Breakfast Room*", "  name: ' Breakfast Room*'", "name must be text"),
            ("  name: Breakfast Room*", "  name: 7", "name must be a string"),
            ("  push_block_opens: E", "  push_block_opens: S", "is not a door of the room"),
            ("      dock: [16, 8]", "      dock: 16", "dock"),
            ("      dock: [16, 8]", "      docks: [16, 8]", "unknown key"),
        ] {
            let error = edit(from, to).unwrap_err().0;
            assert!(error.contains(why), "{error}");
        }
    }

    /// `path_costs` (round 25): Dungeon 5's 0x37 charges Link's tile columns 15-16 in rows 6-15 (the X `$70` column
    /// is the way); a rectangle off the grid, a zero cost or an unknown key is refused.
    #[test]
    fn path_costs_parse() {
        let map = GameMap::builtin();
        assert_eq!(map.get(loc(5, 0x37)).unwrap().path_costs, [PathCost { cols: (15, 16), rows: (6, 15), cost: 1 }]);
        assert!(map.get(loc(5, 0x47)).unwrap().path_costs.is_empty());
        let line = "  path_costs: [{cols: [15, 16], rows: [6, 15], cost: 1}]";
        let edit = |to: &str| GameMap::from_yaml(&GAME_YAML.replacen(line, to, 1), ROUTES_YAML).map(|_| ());
        for (to, why) in [
            ("  path_costs: [{cols: [15, 32], rows: [6, 15], cost: 1}]", "not a range inside 0..32"),
            ("  path_costs: [{cols: [16, 15], rows: [6, 15], cost: 1}]", "not a range"),
            ("  path_costs: [{cols: [15, 16], rows: [6, 15], cost: 0}]", "cost must be an integer 1 to 255"),
            ("  path_costs: [{cols: [15, 16], rows: [6, 15]}]", "cost must be"),
            ("  path_costs: [{cols: [15, 16], row: [6, 15], cost: 1}]", "unknown key"),
            ("  path_costs: {cols: [15, 16], rows: [6, 15], cost: 1}", "must be a list"),
        ] {
            let error = edit(to).unwrap_err().0;
            assert!(error.contains(why), "{to}: {error}");
        }
    }

    /// Visits (start-state names): every step of clips-gauntlet is a first visit (the gauntlet's pairs are two
    /// targets of one visit); d2first's later visits are the leg to Dungeon 5's (round 24): the coast stretch's plain
    /// way along row 5 again (0x59-0x5d from W), the lake stretch's clip way N into 0x2d, the plain mountain way
    /// (0x2c from E, 0x1c from S, 0x1b from E) and Dungeon 5's tunnel cellar on the way back, and the leg to Dungeon
    /// 7's (round 26): 0x55 from N again (either way of dock-44), 0x54 from E, the plain 0x64 from E, 0x53 and 0x52
    /// from E, the leg to the magic sword's (round 27): 0x51 from E on both ways of `woods`, 0x50 from E on its
    /// clip way, the leg to Dungeon 8's (round 28): 0x4c from N, 0x4d from W, 0x6d from N, and the leg to Dungeon 9's
    /// (round 29): 0x38 from W, 0x48 from N, and Dungeon 9's tunnel cellar 0x75 from S; its stretch `parts` are one
    /// visit on two ways.  On every route two steps share a room, entry and visit
    /// only as the two ways of one stretch or as consecutive targets.  A second entry from the same side is visit 2,
    /// a step right after it entering the same way another target of visit 2; an alternate standing in for a step is
    /// numbered there.
    #[test]
    fn route_visits_name_each_visit_once() {
        let map = GameMap::builtin();
        assert!(map.visits["clips-gauntlet"].iter().all(|&v| v == 1), "{:?}", map.visits["clips-gauntlet"]);
        let later: Vec<(L, &str, u32)> = map.routes[DEFAULT_ROUTE]
            .iter()
            .zip(&map.visits[DEFAULT_ROUTE])
            .filter(|&(_, &v)| v > 1)
            .map(|(s, &v)| (s.location(), s.entry.as_str(), v as u32))
            .collect();
        let ow = |room: u8, entry| (loc(0, room), entry, 2);
        assert_eq!(
            later,
            [
                // Round 31 (phase IX): Dungeon 1's entrance after the trip out, and 0:0x37 out of the D1 triforce
                // after the trip's own 0:0x37.
                (loc(1, 0x73), "S", 2),
                ow(0x37, "cave"),
                ow(0x59, "W"),
                ow(0x5a, "W"),
                ow(0x5b, "W"),
                ow(0x5c, "W"),
                ow(0x5d, "W"),
                ow(0x2d, "S"),
                ow(0x2c, "E"),
                ow(0x1c, "S"),
                ow(0x1b, "E"),
                (L::new(5, 0x07, true), "S", 2),
                ow(0x55, "N"),
                ow(0x54, "E"),
                ow(0x55, "N"),
                ow(0x64, "E"),
                ow(0x53, "E"),
                ow(0x52, "E"),
                ow(0x51, "E"),
                ow(0x50, "E"),
                ow(0x51, "E"),
                ow(0x4c, "N"),
                ow(0x4d, "W"),
                ow(0x6d, "N"),
                ow(0x38, "W"),
                ow(0x48, "N"),
                (L::new(9, 0x75, true), "S", 2),
            ]
        );
        for (route, steps) in &map.routes {
            let stretches = &map.stretches[route];
            let visits = &map.visits[route];
            for j in 0..steps.len() {
                for i in 0..j {
                    let (a, b) = (&steps[i], &steps[j]);
                    if (a.location(), &a.entry, visits[i]) != (b.location(), &b.entry, visits[j]) {
                        continue;
                    }
                    let ways =
                        stretches.iter().any(|s| matches!((s.way_of(i), s.way_of(j)), (Some(x), Some(y)) if x != y));
                    let targets = (i..j).all(|k| (steps[k].location(), &steps[k].entry) == (b.location(), &b.entry));
                    let what = format!("{} {} visit {}", b.location(), b.entry, visits[j]);
                    assert!(ways || targets, "{route}: steps {i} and {j} share {what}");
                }
            }
        }
        let text = "r:\n- {level: 1, room: '0x73', entry: S, exit: W}\n- {level: 1, room: '0x72', entry: E, exit: E}\n\
                    - {level: 1, room: '0x73', entry: W, exit: N}\n- {level: 1, room: '0x73', entry: S, exit: E}\n\
                    - {level: 1, room: '0x73', entry: S, exit: W}\n";
        let routes = GameMap::from_yaml(GAME_YAML, text).unwrap();
        assert_eq!(routes.visits["r"], [1, 1, 1, 2, 2]);
        let steps = &routes.routes["r"];
        assert_eq!(visit_at(steps, &[], 3, &steps[0]), 2, "an alternate for step 3: the second visit");
        assert_eq!(visit_at(steps, &[], 1, &steps[0]), 1, "right after step 0: another target of the first");
    }

    /// Round 44: `clear:` on every step of a route with its own start states (`d3first`), checked against the route
    /// data: a shutter exit and a room without monsters are `true`, a kill count is below the room's monsters,
    /// `carriers: fight` is no full clear; `d2first`'s own steps have none.
    #[test]
    fn a_step_says_what_its_plan_kills() {
        let map = GameMap::builtin();
        let d3first = &map.routes["d3first"];
        assert!(d3first.iter().all(|s| s.clear.is_some()));
        let at = |l: u8, r: u8, entry: &str| d3first.iter().find(|s| s.location() == loc(l, r) && s.entry == entry);
        assert_eq!(at(3, 0x5b, "S").and_then(|s| s.clear), Some(StepClear::Kills(1)));
        assert_eq!(at(3, 0x59, "N").and_then(|s| s.clear), Some(StepClear::All));
        assert_eq!(at(3, 0x7b, "E").and_then(|s| s.clear), Some(StepClear::None));
        assert_eq!(StepClear::Kills(1).kills(3) + StepClear::All.kills(3) + StepClear::None.kills(3), 4);
        assert_eq!(map.routes["d2first"][0].clear, None);
        let first_pass = "entry: S, exit: N, treasure: skip, carriers: fight, clear: 1}";
        let shutter = "entry: N, exit: S, bomb_reserve: 5, clear: true}";
        assert!(ROUTES_YAML.contains(first_pass) && ROUTES_YAML.contains(shutter));
        let load = |from: &str, to: &str| GameMap::from_yaml(GAME_YAML, &ROUTES_YAML.replacen(from, to, 1)).map_err(|e| e.0);
        for (from, to, error) in [
            (shutter, "entry: N, exit: S, bomb_reserve: 5, clear: false}", "it leaves through a shutter"),
            (first_pass, "entry: S, exit: N, treasure: skip, carriers: fight, clear: true}", "carriers: fight"),
            (first_pass, "entry: S, exit: N, treasure: skip, carriers: fight, clear: 3}", "the room makes 3"),
            (first_pass, "entry: S, exit: N, treasure: skip, carriers: fight, clear: 0}", "at least 1"),
            (first_pass, "entry: S, exit: N, treasure: skip, carriers: fight, clear: some}", "true, false or a kill"),
        ] {
            assert!(load(from, to).unwrap_err().contains(error), "{to}");
        }
        let partial = load(first_pass, "entry: S, exit: N, treasure: skip, carriers: fight, clear: 2}").unwrap();
        assert_eq!(partial.routes["d3first"].iter().find(|s| s.carrier_fight).and_then(|s| s.clear), Some(StepClear::Kills(2)));
    }

    /// Round 37: a route's `bomb_rules:` (the owner's, Nov 22). `d3first`'s `treasure_below` 8, 3:0x5b's own 7
    /// (2.0.2.0: "6 or fewer bombs on entry, 5 or fewer after dropping the bomb for the doorway"), 9:0x16's own 4
    /// (2.0.3.0, no red ring: Patra 1 is fought only below the four walls left after him, the owner, Dec 3: "If less
    /// than the minimum number to complete the game, kill; if we have them, skip"), 7:0x1b's own 6 (2.0.3.0, the owner,
    /// Dec 4: "Lower 7x1b's floor to 5. Don't fight with 6+."; was the blanket 8), no `wall_only`
    /// room since 2.0.2.0; round 40: `treasure_wall_only` on `d3first` (the owner, Nov 26); its `tenth_off` 9:0x62
    /// (the owner, Nov 28), 6:0x58, Belphry (Nov 29) and 6:0x38 (2.0.4.0); 2.0.2.0's `bomb_budgets` (Second Factor
    /// 2/2, the owner's Nov 29 correction of Nov 28's First Factor; the Breakfast Room 2/3, its floor lowered from 5 on
    /// Dec 2; the two
    /// Aquamentus rooms 1/3; both Blue Lagoons 0/2, no weapon bomb: 2.0.6.1, the owner, Dec 26, "Yes turn it on"; 2/2
    /// from 2.0.3.0); 2.0.3.0's `min_enemies` (the NSU Room
    /// 4:0x31 and the Breakfast Room 4:0x32, 2 each: the owner, Dec 4). `d2first` has none; the loader refuses an
    /// unknown key, an overworld room, a room none of the route's steps plays, a room's floor without `below`, a
    /// budget without its cap or floor, a `min_enemies` room without a count of 1 or more, a flag that is no bool and a
    /// route it doesn't know.
    #[test]
    fn a_route_names_its_bomb_rules() {
        let map = GameMap::builtin();
        let d3first = &map.bomb_rules["d3first"];
        assert!(d3first.wall_only.is_empty());
        assert_eq!(d3first.treasure_below, Some(8));
        assert_eq!(
            d3first.treasure_below_rooms,
            [(loc(3, 0x5b), 7), (loc(9, 0x16), 4), (loc(7, 0x1b), 6)].into_iter().collect()
        );
        assert_eq!(
            [loc(7, 0x1b), loc(3, 0x5b), loc(9, 0x16), loc(8, 0x3f)].map(|room| d3first.treasure_below_at(room)),
            [Some(6), Some(7), Some(4), Some(8)]
        );
        assert_eq!(d3first.tenth_off, [loc(9, 0x62), loc(6, 0x58), loc(6, 0x38)].into_iter().collect());
        let budget = |cap, floor| BombBudget { cap, floor };
        assert_eq!(
            d3first.bomb_budgets,
            [
                (loc(3, 0x59), budget(2, 2)),
                (loc(4, 0x32), budget(2, 3)),
                (loc(1, 0x35), budget(1, 3)),
                (loc(7, 0x2a), budget(1, 3)),
                (loc(8, 0x5e), budget(0, 2)),
                (loc(8, 0x3e), budget(0, 2)),
                (loc(5, 0x66), budget(1, 3))
            ]
            .into_iter()
            .collect()
        );
        assert!(!map.bomb_rules.contains_key("d2first"));
        let rules = "    treasure_below_rooms: [{level: 3, room: '0x5b', below: 7}, {level: 9, room: '0x16', below: 4}, \
                     {level: 7, room: '0x1b', below: 6}]\n";
        assert!(ROUTES_YAML.contains(rules));
        let load = |routes: &str| GameMap::from_yaml(GAME_YAML, routes).map_err(|e| e.0);
        let room = "    treasure_below_rooms: [{level: 3, room: '0x5b', below: 7}, {level: 7, room: '0x1b', below: 2}]\n";
        let crossing = load(&ROUTES_YAML.replacen(rules, room, 1)).unwrap();
        assert_eq!(crossing.bomb_rules["d3first"].treasure_below_at(loc(7, 0x1b)), Some(2));
        assert_eq!(crossing.bomb_rules["d3first"].treasure_below_at(loc(8, 0x3f)), Some(8));
        assert_eq!(crossing.bomb_rules["d3first"].treasure_below_at(loc(9, 0x16)), Some(8), "the blanket floor");
        for (bad, error) in [
            ("    wall_only: [{level: 0, room: '0x5b'}]\n", "no dungeon room"),
            ("    wall_only: [{level: 3, room: '0x5f'}]\n", "no dungeon room"),
            ("    wall_only: {level: 3, room: '0x5b'}\n", "not a list"),
            ("    weapon_only: [{level: 3, room: '0x5b'}]\n", "weapon_only"),
            ("    treasure_below_rooms: [{level: 7, room: '0x1b'}]\n", "needs `below: N`"),
            ("    treasure_below_rooms: [{level: 7, room: '0x1b', below: 300}]\n", "expected a byte"),
        ] {
            assert!(load(&ROUTES_YAML.replacen(rules, bad, 1)).unwrap_err().contains(error), "{bad}");
        }
        let budgets = "    bomb_budgets:\n    - {level: 3, room: '0x59', cap: 2, floor: 2}\n";
        assert!(ROUTES_YAML.contains(budgets));
        for (bad, error) in [
            ("{level: 3, room: '0x5b', cap: 2}", "needs `cap: N` and `floor: M`"),
            ("{level: 3, room: '0x5b', floor: 2}", "needs `cap: N` and `floor: M`"),
            ("{level: 0, room: '0x5b', cap: 2, floor: 2}", "no dungeon room"),
            ("{level: 3, room: '0x5b', cap: 2, floor: 2, most: 3}", "most"),
        ] {
            let swapped = ROUTES_YAML.replacen(budgets, &format!("    bomb_budgets:\n    - {bad}\n"), 1);
            assert!(load(&swapped).unwrap_err().contains(error), "{bad}");
        }
        assert_eq!(d3first.min_enemies, [(loc(4, 0x31), 2), (loc(4, 0x32), 2), (loc(5, 0x66), 2)].into_iter().collect());
        let least = "    min_enemies: [{level: 4, room: '0x31', count: 2}, {level: 4, room: '0x32', count: 2}, {level: 5, room: '0x66', count: 2}]\n";
        assert!(ROUTES_YAML.contains(least));
        assert!(load(&ROUTES_YAML.replacen(least, "", 1)).unwrap().bomb_rules["d3first"].min_enemies.is_empty());
        for (bad, error) in [
            ("[{level: 4, room: '0x31'}]", "needs `count: N`"),
            ("[{level: 4, room: '0x31', count: 0}]", "at least 1"),
            ("[{level: 4, room: '0x31', count: 2, kinds: vire}]", "kinds"),
            ("[{level: 0, room: '0x31', count: 2}]", "no dungeon room"),
        ] {
            let swapped = ROUTES_YAML.replacen(least, &format!("    min_enemies: {bad}\n"), 1);
            assert!(load(&swapped).unwrap_err().contains(error), "{bad}");
        }
        // `hundred` plays by d3first's rules (the lead, Dec 25), room exceptions and all, but for 9:0x56's wall fight
        // (it crosses that room) and the numbers, which follow its need (the owner, Dec 25).
        let ours = BombRules {
            wall_fight_rooms: [loc(1, 0x53)].into(),
            by_need: true,
            treasure_below: None,
            treasure_below_rooms: BTreeMap::new(),
            bomb_budgets: d3first.bomb_budgets.iter().map(|(&room, b)| (room, BombBudget { floor: 0, ..*b })).collect(),
            ..d3first.clone()
        };
        assert_eq!(map.bomb_rules["hundred"], ours);
        for (with, error) in [
            ("    by_need: true\n    treasure_below: 8\n", "no treasure_below"),
            ("    by_need: false\n", "needs `cap: N` and `floor: M`"),
        ] {
            let bad = load(&ROUTES_YAML.replacen("    by_need: true\n", with, 1)).unwrap_err();
            assert!(bad.contains(error), "{bad}");
        }
        let flag = "    treasure_wall_only: true\n";
        assert_eq!(ROUTES_YAML.matches(flag).count(), 2, "d3first's and hundred's");
        let bad = load(&ROUTES_YAML.replacen(flag, "    treasure_wall_only: 1\n", 1)).unwrap_err();
        assert!(bad.contains("treasure_wall_only must be true or false"), "{bad}");
        let unknown = ROUTES_YAML.replacen("bomb_rules:\n  d3first:\n", "bomb_rules:\n  d4first:\n", 1);
        assert!(load(&unknown).unwrap_err().contains("is no route"));
    }

    /// Round 40 (the fresh generation): `d3first` aims crossings at bomb carriers, and a step opts out of the
    /// carriers with `carriers: false` (its goals then expect none): 3:0x69 both ways and, 2.0.3.0 (the owner, Dec 4),
    /// 6:0x2c's Wizzrobe crossing (E -> N). Wrong values are refused.
    #[test]
    fn the_fresh_generation_switches_are_route_data() {
        let map = GameMap::builtin();
        assert!(map.bomb_rules["d3first"].carrier_targets);
        let load = |routes: &str| GameMap::from_yaml(GAME_YAML, routes).map_err(|e| e.0);
        let on = "    carrier_targets: true\n";
        assert!(ROUTES_YAML.contains(on));
        assert!(!load(&ROUTES_YAML.replacen(on, "", 1)).unwrap().bomb_rules["d3first"].carrier_targets);
        let bad = load(&ROUTES_YAML.replacen(on, "    carrier_targets: yes please\n", 1)).unwrap_err();
        assert!(bad.contains("carrier_targets must be true or false"), "{bad}");
        assert!(load(&ROUTES_YAML.replacen(on, "    wall_grant: objective\n", 1)).unwrap_err().contains("wall_grant"));
        // 3:0x5b's first pass (S -> N): a carrier step, unless its line says `carriers: false`; with `carriers: fight`
        // (round 43) its carriers come before the exit.
        let first_pass = ROUTES_YAML
            .lines()
            .find(|l| l.contains("{level: 3, room: '0x5b'") && l.contains("entry: S") && l.contains("exit: N"))
            .expect("0x5b's first pass");
        let index = |m: &GameMap| {
            m.routes["d3first"].iter().position(|s| s.location() == loc(3, 0x5b) && s.exit == "N").unwrap()
        };
        let i = index(&map);
        assert!(map.routes["d3first"][i].carriers && crate::goals::step_goals(&map, "d3first", i).carriers);
        assert_eq!(map.routes["d3first"][i].carrier_fight, first_pass.contains("carriers: fight"));
        let bare = first_pass.replacen(", carriers: fight", "", 1);
        let with = |extra: &str| ROUTES_YAML.replacen(first_pass, &bare.replacen('}', extra, 1), 1);
        let out = load(&with(", carriers: false}")).unwrap();
        let j = index(&out);
        assert!(!out.routes["d3first"][j].carriers && !crate::goals::step_goals(&out, "d3first", j).carriers);
        assert!(!out.routes["d3first"][j].carrier_fight);
        let fight = load(&with(", carriers: fight}")).unwrap();
        let j = index(&fight);
        assert!(fight.routes["d3first"][j].carriers && fight.routes["d3first"][j].carrier_fight);
        assert!(crate::goals::step_goals(&fight, "d3first", j).carriers);
        let plain = load(&with("}")).unwrap();
        assert!(plain.routes["d3first"][index(&plain)].carriers && !plain.routes["d3first"][index(&plain)].carrier_fight);
        for bad in [", carriers: 2}", ", carriers: kill}"] {
            assert!(load(&with(bad)).unwrap_err().contains("carriers must be true, false or fight"), "{bad}");
        }
        assert!(!crate::goals::step_goals(&map, "d2first", 0).carriers, "d2first has no carrier targets");
        let off: Vec<(MapLocation, &str)> = map.routes["d3first"]
            .iter()
            .filter(|s| !s.carriers)
            .map(|s| (s.location(), s.entry.as_str()))
            .collect();
        let expected = [(loc(3, 0x69), "N"), (loc(3, 0x69), "cave"), (loc(1, 0x44), "W"), (loc(6, 0x2c), "E")];
        assert_eq!(off, expected);
        let wizzrobes = map.routes["d3first"].iter().position(|s| s.location() == loc(6, 0x2c)).unwrap();
        assert!(!crate::goals::step_goals(&map, "d3first", wizzrobes).carriers);
    }

    /// 2.0.2.0 (the owner, Nov 28, 8:0x4c: "Arrows aren't needed in that room"): `arrows: false` masks ARROW on its
    /// step, the one step that says so; any other value is refused.
    #[test]
    fn a_step_can_put_the_arrows_away() {
        let map = GameMap::builtin();
        let off: Vec<L> = map.routes["d3first"].iter().filter(|s| !s.arrows).map(RouteStep::location).collect();
        assert_eq!(off, [loc(8, 0x4c)]);
        let line = "treasure: skip, arrows: false, clear: false}";
        assert!(ROUTES_YAML.contains(line));
        let bad = GameMap::from_yaml(GAME_YAML, &ROUTES_YAML.replacen(line, "treasure: skip, arrows: 0, clear: false}", 1));
        assert!(bad.unwrap_err().0.contains("arrows must be true or false"));
    }

    /// 2.0.3.0 (the owner, Dec 4, Digdogger 7:0x1c: "don't whistle until link is near the boss"): `recorder: near` on
    /// 7:0x1c's step (the shared `dungeon-7-east` block: both routes), on no other step (5:0x24's line differs, 7:0x39
    /// never hears the recorder); any other value is refused.
    #[test]
    fn digdoggers_7_1c_step_holds_the_recorder_until_near() {
        let map = GameMap::builtin();
        for route in ["d3first", "d2first"] {
            let near: Vec<L> = map.routes[route].iter().filter(|s| s.recorder_near).map(RouteStep::location).collect();
            assert_eq!(near, [loc(7, 0x1c)], "{route}");
        }
        let line = "entry: W, exit: N, recorder: near, clear: true}";
        assert_eq!(ROUTES_YAML.matches(line).count(), 1);
        let load = |routes: &str| GameMap::from_yaml(GAME_YAML, routes).map_err(|e| e.0);
        let bad = load(&ROUTES_YAML.replacen(line, "entry: W, exit: N, recorder: far, clear: true}", 1)).unwrap_err();
        assert!(bad.contains("recorder \"far\" is not one of near"), "{bad}");
        let off = load(&ROUTES_YAML.replacen(line, "entry: W, exit: N, clear: true}", 1)).unwrap();
        assert!(!off.routes["d3first"].iter().any(|s| s.recorder_near));
    }

    /// Round 40 (the owner's ordering): `d3first` bombs 3:0x5b's wall before its bombs on its last pass (W -> E
    /// through its own bomb wall) when they would overflow the bag; `d2first` has no such room. A room whose treasure is
    /// no bombs, or that no step leaves through a bomb wall, is refused, as is a room off the route.
    #[test]
    fn the_last_pass_room_is_route_data() {
        let map = GameMap::builtin();
        assert_eq!(map.bomb_rules["d3first"].wall_first_rooms, [loc(3, 0x5b)].into_iter().collect());
        assert!(!map.bomb_rules.contains_key("d2first"));
        let load = |routes: &str| GameMap::from_yaml(GAME_YAML, routes).map_err(|e| e.0);
        let line = "    wall_first_rooms: [{level: 3, room: '0x5b'}]\n";
        assert!(ROUTES_YAML.contains(line));
        assert!(load(&ROUTES_YAML.replacen(line, "", 1)).unwrap().bomb_rules["d3first"].wall_first_rooms.is_empty());
        for (room, error) in [
            ("{level: 3, room: '0x4c'}", "needs a room whose treasure is bombs"),
            ("{level: 3, room: '0x6b'}", "needs a room whose treasure is bombs"),
            ("{level: 3, room: '0x0b'}", "no dungeon room of the route's steps"),
        ] {
            let bad = format!("    wall_first_rooms: [{room}]\n");
            let err = load(&ROUTES_YAML.replacen(line, &bad, 1)).unwrap_err();
            assert!(err.contains(error), "{room}: {err}");
        }
    }

    /// 2.0.3.0 (the owner, Nov 30; docs/experiments/wall-fights.md): `wall_fight_rooms` is route data. `d3first` lists
    /// 1:0x53 (decisions 2026-12-05 "Stage 1's open choices": "definitely on now") and 9:0x56 (2.0.4.0, the owner,
    /// Dec 8: "Just like 1x53 we need to focus on getting the bomb down first then fighting") and no other room;
    /// without the line none is. A listed room is a dungeon room the route leaves through one of its own bomb walls
    /// (the four the finder names, `crate::wall_fights`, load); a room no step leaves through a bomb wall, or off the
    /// route, is refused.
    #[test]
    fn the_wall_fight_rooms_are_route_data_and_1x53_and_9x56_are_listed() {
        let map = GameMap::builtin();
        assert_eq!(map.bomb_rules["d3first"].wall_fight_rooms, [loc(1, 0x53), loc(9, 0x56)].into_iter().collect());
        let shipped = "    wall_fight_rooms: [{level: 1, room: '0x53'}, {level: 9, room: '0x56'}]\n";
        // d3first's line and hundred's (1:0x53, the room both play the same way; 9:0x56 is not the 100% route's).
        assert_eq!(ROUTES_YAML.lines().filter(|l| l.trim_start().starts_with("wall_fight_rooms:")).count(), 2);
        assert_eq!(map.bomb_rules["hundred"].wall_fight_rooms, [loc(1, 0x53)].into_iter().collect());
        assert_eq!(ROUTES_YAML.matches(shipped).count(), 1);
        let load = |routes: &str| GameMap::from_yaml(GAME_YAML, routes).map_err(|e| e.0);
        assert!(load(&ROUTES_YAML.replacen(shipped, "", 1)).unwrap().bomb_rules["d3first"].wall_fight_rooms.is_empty());
        let with = |rooms: &str| ROUTES_YAML.replacen(shipped, &format!("    wall_fight_rooms: [{rooms}]\n"), 1);
        let four = "{level: 1, room: '0x53'}, {level: 9, room: '0x56'}, {level: 3, room: '0x5b'}, {level: 9, room: '0x20'}";
        assert_eq!(
            load(&with(four)).unwrap().bomb_rules["d3first"].wall_fight_rooms,
            [loc(1, 0x53), loc(9, 0x56), loc(3, 0x5b), loc(9, 0x20)].into_iter().collect()
        );
        for (room, error) in [
            ("{level: 3, room: '0x59'}", "needs a step leaving it through one of its bomb walls"),
            ("{level: 1, room: '0x43'}", "needs a step leaving it through one of its bomb walls"),
            ("{level: 3, room: '0x0b'}", "no dungeon room of the route's steps"),
            ("{level: 1, room: '0x53', order: first}", "order"),
        ] {
            let err = load(&with(room)).unwrap_err();
            assert!(err.contains(error), "{room}: {err}");
        }
    }
}

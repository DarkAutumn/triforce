//! Where Link should go next (live `GameCompletion` only).
//!
//! `GameCompletion` follows the route step by step: in a room the route enters from the side Link came in, with the
//! triforce pieces, sword, bow and raft the route has there, the step's exit is the correct one (Dungeon 1's key
//! rooms: 0x73 W, then E, then N).  Elsewhere (off the route, or a step leaving through a cave, stairs or a triforce)
//! it routes through the milestone: the sword first, then the route's waypoints while they apply, then each triforce
//! (the route's triforce steps in route order, then the closest one left), using `GameMap` Dijkstra with ties broken
//! toward the route.  Persistent room flags seed which keys are taken and which locked doors are open.  A step's
//! `treasure:` rule says whether its room's treasure is wanted on that visit; a step leaving through an intact bomb
//! wall targets the spot to bomb it from.  Targets feed the PBRS wavefront; `next_rooms` decides which exits are
//! correct.  The dead `ReachLocation`, `TreasureObjective`, `RoomWalk` and `OBJECTIVES` are not ported.

use crate::enums::{Direction, MapLocation, Position, SwordKind, Tile, enemy};
use crate::game::{BombWall, GameView};
use crate::game_map::{
    BombRules, Cheats, END_EXIT, GameMap, MAZE_EXIT, MAZE_STEP, MODE_END, Macros, RECORDER, RouteStep, Secret,
    TreasureRule, Way, dock_level, is_dock_room, whirlwind_level,
};
use crate::room::{Skips, Target};
use crate::route_items::RouteItems;
use crate::room_entry::ROOM_FLAGS_OW;
use crate::room_state::{SecretTrigger, decode_room_state, room_flags};
use rand::{Rng, RngExt};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

pub const FLAG_ITEM_TAKEN: u8 = 0x10;
pub const CAVE_TREASURE_TILE: Tile = (0x0F, 0x0B);
/// The bombs a room's game.yaml `treasure: bombs` adds (the bombs item's value, asm:Item_IdToDescriptor; capped at the
/// bag's size): the owner's ordering compares Link's own bombs plus these with the bag ([`GameCompletion::wall_first`]).
pub const ROOM_BOMBS: i32 = 4;
/// routes.yaml `waypoint: heart` (on a cave step): take the cave's heart container (game.yaml `treasure_tile`);
/// done once the overworld room's item-taken flag is set.  Leaving its room without it is `missed`.
pub const WAYPOINT_HEART: &str = "heart";
/// routes.yaml `waypoint: rupees` (on a cave step, round 22: 0x67's secret cave): take the cave's rupees (its middle
/// ware, [`CAVE_TREASURE_TILE`]: the game pays only to Link walking up at X $78); done once the overworld room's
/// item-taken flag is set.  Leaving its room without them is `missed`, as for the heart.
pub const WAYPOINT_RUPEES: &str = "rupees";
/// routes.yaml `waypoint: bow` (on Dungeon 1's cellar step): take the cellar's bow; done once the cellar's item-taken
/// flag is set.  Without it the route's later steps don't match (`StepProgress::bow`), so the objective sends Link
/// back down the stairs.
pub const WAYPOINT_BOW: &str = "bow";
/// routes.yaml `waypoint: raft` (on Dungeon 3's cellar step under 0x69): take the cellar's raft, as the bow
/// (`StepProgress::raft`).
pub const WAYPOINT_RAFT: &str = "raft";
/// routes.yaml `waypoint: ladder` (on Dungeon 4's cellar step under the Breakfast Room 0x32): take the cellar's
/// ladder, as the bow (`StepProgress::ladder`).
pub const WAYPOINT_LADDER: &str = "ladder";
/// routes.yaml `waypoint: recorder` (on Dungeon 5's cellar step under 0x05, the Olive Garden): take the cellar's
/// recorder, as the bow (`StepProgress::recorder`; it also tells the two visits of the tunnel cellar 0x07 apart).
pub const WAYPOINT_RECORDER: &str = "recorder";
/// routes.yaml `waypoint: arrows` / `waypoint: food` (round 26, on a shop's cave step: 0x44's wood arrow, 0x34's
/// food): buy the ware (the cave room's game.yaml treasure, at its `treasure_tile`); done once Link holds it (the
/// inventory: a purchase sets the overworld room's item flag whichever ware is bought, and a shop sells again on the
/// next visit). Leaving the room without it, or buying another ware, is `missed`.
pub const WAYPOINT_ARROWS: &str = "arrows";
pub const WAYPOINT_FOOD: &str = "food";
/// routes.yaml `waypoint: blue-candle` (phase X, `d3first`'s shop cave of 0:0x0c): buy the blue candle, a purchase as
/// the arrows; done once Link holds a candle (`InvCandle` $65B). (Dungeon 7's red candle is a cellar's item,
/// [`WAYPOINT_CANDLE`], taken whatever candle Link holds.)
pub const WAYPOINT_BLUE_CANDLE: &str = "blue-candle";
/// routes.yaml `waypoint: candle` (round 26, Dungeon 7's cellar 0x4a under 0x1a): take the cellar's red candle, as the
/// bow (no route step needs it to tell visits apart).
pub const WAYPOINT_CANDLE: &str = "candle";
/// routes.yaml `waypoint: sword` (round 27, on the magic sword's cave step under 0x21's gravestone): take the cave's
/// sword (its game.yaml treasure, the middle ware); done once Link holds it. Leaving the overworld room without it is
/// `missed`, and so is standing in the cave with fewer heart containers than the old man asks ([`SWORD_UPGRADES`]:
/// the cave refuses, nothing is taken, the run would go on with the white sword; on the route Link has 12 after
/// Dungeon 7). With the waypoint the cave is the route's stop in route order (after the pieces before it); a sword
/// cave step without one (the wood and white swords of `d2first`) stays the target as soon as Link may take it.
pub const WAYPOINT_SWORD: &str = "sword";
/// routes.yaml `waypoint: ring` / `waypoint: silver-arrow` (round 29, Dungeon 9's item cellars 0x00 under 0x07 and
/// 0x4f under 0x10): take the cellar's red ring or silver arrow, as the bow; done once Link holds it
/// (`StepProgress::ring`, `StepProgress::silver_arrow`: every step after it is matched by a Link who holds it, and
/// the two passes of the tunnel cellar 0x75, before and after the arrow, are told apart by it).
pub const WAYPOINT_RING: &str = "ring";
pub const WAYPOINT_SILVER_ARROW: &str = "silver-arrow";
/// routes.yaml `waypoint: letter` (the 100% route, on the cave step of 0x0e's open cave): take the letter, the cave's
/// one ware in the middle; done once Link holds it (`InvLetter`). Leaving its room without it is `missed`.
pub const WAYPOINT_LETTER: &str = "letter";
/// routes.yaml `waypoint: bomb-upgrade` (the 100% route, on the step of a dungeon room with the more-bombs man:
/// 5:0x17, 7:0x48): buy his offer, 100 rupees for 4 more bombs in the bag and the bag filled. The game sells to a
/// Link standing at X `$78` exactly, within 5 pixels of Y `$98`, holding 100 rupees or more, once the man's text is
/// out ([`BOMB_OFFER`]; asm:Person_ComplexState2SellBombCapacity); the purchase sets the room's item flag and the man
/// is gone for good. Done once that flag is set. The rupees are the route's own (its caves'): no cheat tops them up.
pub const WAYPOINT_BOMB_UPGRADE: &str = "bomb-upgrade";
/// Where Link stands to buy the more-bombs man's offer: the middle ware's place of a cave.
pub const BOMB_OFFER: (i32, i32) = (0x78, 0x98);
/// routes.yaml `waypoint: wand` / `book` / `magic-key` (the 100% route, on the step of the cellar whose treasure it
/// is: Dungeon 6's 0x75, Dungeon 8's 0x6f and 0x0f): take the cellar's item, as the bow; done once the cellar's
/// item-taken flag is set. The route's items carry it from the next step on (`crate::route_items`), so a Link without
/// it is off the route past the cellar and the objective leads back down.
pub const WAYPOINT_WAND: &str = "wand";
pub const WAYPOINT_BOOK: &str = "book";
pub const WAYPOINT_MAGIC_KEY: &str = "magic-key";
/// A cellar's ladders at X >= $80 (tile column 16) lead to the room in its attribute B, the rest to attribute A's
/// (asm:Warp_CheckSubroomExit): the game.yaml exits `E` and `W` of a tunnel cellar.
const CELLAR_EAST_COLUMN: i32 = 16;
/// IsRoomAllDead ($34D): the room's monsters are all dead (a push block moves only then, asm:PushBlock_Update).
const ROOM_ALL_DEAD: u16 = 0x34D;
const PUSH_DIRECTIONS: [Direction; 4] = [Direction::N, Direction::S, Direction::E, Direction::W];
/// Tiles of walking (8 pixels at 1.5 pixels a frame) the 16 frames of pressing before a push block moves are worth, and
/// the least the way on from it takes: the block slides for 32 frames before the stairs or the shutter open
/// (asm:PushBlock_State0Idle, asm:PushBlock_State1Moving).
const PUSH_PRESS: i32 = 3;
const PUSH_SLIDE: i32 = 6;
/// The top-left tile of the stairs a pushed block reveals, in every room (X `$D0`, Y `$60`:
/// asm:Secret_Trigger5BlockStairs).
const PUSHED_STAIRS: Tile = (26, 4);
const COMBAT_SHUTTER_TRIGGERS: [SecretTrigger; 4] = [
    SecretTrigger::AllDead,
    SecretTrigger::Ringleader,
    SecretTrigger::LastBoss,
    SecretTrigger::AllDeadItem,
];

/// Sword upgrades: (current sword, treasure, minimum max health).  The man of the magic sword cave hands it over at 12
/// heart containers (`HeartValues >= $B0`, asm:Cave_State2TalkOrShopOrDoorCharge; round 26 fixed 13).
const SWORD_UPGRADES: [(SwordKind, &str, i32); 3] = [
    (SwordKind::None, "wood-sword", 0),
    (SwordKind::Wood, "white-sword", 5),
    (SwordKind::White, "magic-sword", 12),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ObjectiveKind {
    None = 0,
    Move = 1,
    Cave = 2,
    Treasure = 3,
    Fight = 4,
    Item = 5,
}

impl ObjectiveKind {
    pub const fn name(self) -> &'static str {
        match self {
            ObjectiveKind::None => "NONE",
            ObjectiveKind::Move => "MOVE",
            ObjectiveKind::Cave => "CAVE",
            ObjectiveKind::Treasure => "TREASURE",
            ObjectiveKind::Fight => "FIGHT",
            ObjectiveKind::Item => "ITEM",
        }
    }
}

/// What a target is (round 40, the owner: a replay says what Link was steered to): the entity the objective aims
/// Link at, attached where the target is made and carried in [`Objective::labels`] beside the tiles. Nothing the
/// observation or the reward computes reads it. Tiles are `(column, row)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    /// The room's edge toward a next room (its exit tiles, or the direction itself).
    Exit(Direction),
    /// A monster: its object slot and type.
    Monster { slot: u8, kind: u8 },
    /// A dropped item lying in the room: its object slot and item id.
    Item { slot: u8, item: u8 },
    /// The room's own treasure ([`TREASURES`] index; `0xFF` a name the table lacks).
    Treasure { item: u8 },
    /// The spot an intact bomb wall is bombed from, and the wall's side.
    BombWall { tile: Tile, direction: Direction },
    /// The push block (its top-left tile) and the way it is pushed.
    PushBlock { tile: Tile, direction: Direction },
    Stairs(Tile),
    /// A cave mouth, or the rock wall that hides one (its top-left tile).
    Cave(Tile),
    /// A raft crossing's dock and the side it sails to.
    Dock { tile: Tile, direction: Direction },
    /// Where a secret is opened from (an Armos, a pushed stone, a burned tree, a pond's shore): the secret's tile.
    Secret(Tile),
    /// The tiles in front of Zelda (the end of the game).
    Zelda,
    /// The coming whirlwind's row (tile row).
    Whirlwind { row: i32 },
    /// The dock warp's spot below the water beside the dock.
    DockWarp(Tile),
    /// A spot by the wall that brings a Wallmaster out.
    Lure,
    /// Where Link stands to strike a boss (Gohma).
    Stand(Tile),
}

/// Every role's replay name and the names of its fields, in [`Role::index`] order (a replay's META
/// `tables.target_roles`).
pub const ROLES: [(&str, &[&str]); 15] = [
    ("exit", &["dir"]),
    ("monster", &["slot", "type"]),
    ("item", &["slot", "item"]),
    ("treasure", &["slot", "item"]),
    ("bomb-wall", &["col", "row", "dir"]),
    ("push-block", &["col", "row", "dir"]),
    ("stairs", &["col", "row"]),
    ("cave", &["col", "row"]),
    ("dock", &["col", "row", "dir"]),
    ("secret", &["col", "row"]),
    ("zelda", &[]),
    ("whirlwind", &["row"]),
    ("dock-warp", &["col", "row"]),
    ("lure", &[]),
    ("stand", &["col", "row"]),
];

/// The room treasures [`Role::Treasure`] names (game.yaml's `treasure:` values; a replay's META `tables.treasures`).
pub const TREASURES: [&str; 33] = [
    "key", "bombs", "5-rupees", "heart-container", "map", "compass", "triforce", "30-rupees", "100-rupees",
    "wood-sword", "white-sword", "magic-sword", "wood-arrow", "silver-arrow", "bow", "wand", "triforce-of-power",
    "red-ring", "blue-ring", "red-candle", "blue-candle", "recorder", "raft", "ladder", "power-bracelet",
    "magic-key", "boomerang", "magic-boomerang", "food", "book", "clear", "potion", "letter",
];

/// `name`'s index in [`TREASURES`] (`0xFF`: none or unknown).
pub fn treasure_index(name: Option<&str>) -> u8 {
    name.and_then(|n| TREASURES.iter().position(|t| *t == n)).map_or(0xFF, |i| i as u8)
}

/// The game's item id of a [`TREASURES`] name (zelda-asm `items.md`, asm:Item_IdToSlot): what a room item's id or a
/// cave ware's id (`CaveItemIds`) holds for it. The rupee treasures are wares of the rupee ($18); `clear` (the room
/// cleared) and `potion` beyond the blue one ($1F) have none.
pub fn treasure_item_id(name: &str) -> Option<u8> {
    Some(match name {
        "bombs" => 0x00,
        "wood-sword" => 0x01,
        "white-sword" => 0x02,
        "magic-sword" => 0x03,
        "food" => 0x04,
        "recorder" => 0x05,
        "blue-candle" => 0x06,
        "red-candle" => 0x07,
        "wood-arrow" => 0x08,
        "silver-arrow" => 0x09,
        "bow" => 0x0A,
        "magic-key" => 0x0B,
        "raft" => 0x0C,
        "ladder" => 0x0D,
        "triforce-of-power" => 0x0E,
        "5-rupees" => 0x0F,
        "wand" => 0x10,
        "book" => 0x11,
        "blue-ring" => 0x12,
        "red-ring" => 0x13,
        "power-bracelet" => 0x14,
        "letter" => 0x15,
        "compass" => 0x16,
        "map" => 0x17,
        "30-rupees" | "100-rupees" => 0x18,
        "key" => 0x19,
        "heart-container" => 0x1A,
        "triforce" => 0x1B,
        "boomerang" => 0x1D,
        "magic-boomerang" => 0x1E,
        "potion" => 0x1F,
        _ => return None,
    })
}

impl Role {
    /// Its index in [`ROLES`].
    pub fn index(&self) -> u8 {
        match self {
            Role::Exit(_) => 0,
            Role::Monster { .. } => 1,
            Role::Item { .. } => 2,
            Role::Treasure { .. } => 3,
            Role::BombWall { .. } => 4,
            Role::PushBlock { .. } => 5,
            Role::Stairs(_) => 6,
            Role::Cave(_) => 7,
            Role::Dock { .. } => 8,
            Role::Secret(_) => 9,
            Role::Zelda => 10,
            Role::Whirlwind { .. } => 11,
            Role::DockWarp(_) => 12,
            Role::Lure => 13,
            Role::Stand(_) => 14,
        }
    }

    /// Its fields as [`ROLES`] names them, a byte each (tiles' columns and rows as `i8`; a direction as
    /// `direction(d)`, the action space's index), the rest 0xFF.
    pub fn fields(&self, direction: impl Fn(Direction) -> u8) -> [u8; 4] {
        let t = |(c, r): Tile| [c as i8 as u8, r as i8 as u8];
        match *self {
            Role::Exit(d) => [direction(d), 0xFF, 0xFF, 0xFF],
            Role::Monster { slot, kind } => [slot, kind, 0xFF, 0xFF],
            Role::Item { slot, item } => [slot, item, 0xFF, 0xFF],
            Role::Treasure { item } => [0xFF, item, 0xFF, 0xFF],
            Role::BombWall { tile, direction: d } | Role::PushBlock { tile, direction: d } | Role::Dock { tile, direction: d } => {
                let [c, r] = t(tile);
                [c, r, direction(d), 0xFF]
            }
            Role::Stairs(tile) | Role::Cave(tile) | Role::Secret(tile) | Role::DockWarp(tile) | Role::Stand(tile) => {
                let [c, r] = t(tile);
                [c, r, 0xFF, 0xFF]
            }
            Role::Whirlwind { row } => [row as i8 as u8, 0xFF, 0xFF, 0xFF],
            Role::Zelda | Role::Lure => [0xFF; 4],
        }
    }
}

/// A target with what it is.
pub type Aim = (Target, Role);

fn tiles_of(aims: &[Aim]) -> Vec<Target> {
    aims.iter().map(|a| a.0).collect()
}

fn aims(tiles: Vec<Tile>, role: Role) -> impl Iterator<Item = Aim> {
    tiles.into_iter().map(move |t| (Target::Tile(t), role))
}

/// The current objective.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Objective {
    pub kind: ObjectiveKind,
    pub targets: BTreeSet<Target>,
    pub next_rooms: BTreeSet<MapLocation>,
    /// Targets of the PBRS wavefront (no dropped items unless the env adds them).
    pub pbrs_targets: BTreeSet<Target>,
    /// Rooms Link may fall back into without failing (routes.yaml `retreat` on the current step: leaving 0x0a S
    /// before the white sword, to re-enter it).  Not correct exits either: no exit reward, the episode or room
    /// visit ends as `retreat`.
    pub retreats: BTreeSet<MapLocation>,
    /// The path search to the targets (the PBRS wavefront, the `target` observation) knows the grid-point skips
    /// (`Room::wavefront`): the acting specialist has clips on and the run-time switch allows them
    /// (`GameCompletion::set_clips`, `GameCompletion::set_clips_allowed`).
    pub clips: bool,
    /// The screen wraps that are a route's shorter way (game.yaml `wrap_way`: 0x1e E on `d3first`) are jumps of that
    /// search too, and offered ([`wraps_into_wrong_exits`]): `clips` and the specialist's `clips: {wrap_ways: true}`
    /// (`GameCompletion::set_wrap_ways`).
    pub wrap_ways: bool,
    /// The route step Link plays here refuses the room's treasure (routes.yaml `treasure: refuse`, Dungeon 5's 0x65
    /// westbound): taking it costs (the env critic's `penalty-refused-treasure`).
    pub treasure_refused: bool,
    /// The route step Link plays here says `drops: first` (round 31, 6:0x78): the env treats it as the family's
    /// `reward.drops_first` (`env::objective`).
    pub drops_first: bool,
    /// The route's bomb rules play a floor (round 37, `BombRules::fills_the_bag`): dropped bombs below the bag's
    /// maximum are shaping targets for every family and, once this is no fight, the targets while Link can reach
    /// them (`env::objective`).
    pub bag_drops: bool,
    /// Link's own bombs in the state the objective was made for (round 40: the bag less the cheated bombs in it,
    /// `GameCompletion::own_bombs`): what every "is the bag full" test of the route's rules reads (`env::objective`,
    /// the observation's `bomb_carrier`, the critic's drops left), so a cheated wall bomb never fills the bag.
    pub own_bombs: i32,
    /// The bombs the route still needs from the route step Link plays (2.0.4.0, `GameCompletion::bombs_ahead`: its
    /// walls and bomb fights from there on): a bomb Link holds no more of than this is one the route will miss (the
    /// critic's wasted bomb, `env::critic`). 0 off a route.
    pub bombs_ahead: i32,
    /// The room edge (N/S/E/W) the route step Link plays here leaves through ([`GameCompletion::route_edge_exit`]),
    /// whatever the objective aims at now (a FIGHT's or a TREASURE's `next_rooms` are empty): a key spent on that
    /// door is the route's (the env critic's `penalty-key-wasted` never charges it). None off the route and on a step
    /// leaving through a cave, stairs or a triforce. No observation reads it.
    pub route_exit: Option<Direction>,
    /// What each target is (round 40, a replay's TARGETS): every tile or direction of `targets` and the route's
    /// `pbrs_targets` with its [`Role`], an entity's tiles each under the same role. No observation or reward reads it.
    pub labels: Vec<Aim>,
}

impl Objective {
    /// The grid-point skips the path search to the targets knows.
    pub fn skips(&self) -> Skips {
        if self.wrap_ways { Skips::Ways } else { Skips::from(self.clips) }
    }

    /// The bomb carriers this objective aims at (round 40, `crate::game_map::BombRules::carrier_targets`), as (object
    /// slot, type), each once: the monsters of a crossing (a MOVE objective aims at monsters only so).
    pub fn carriers(&self) -> BTreeSet<(u8, u8)> {
        if self.kind != ObjectiveKind::Move {
            return BTreeSet::new();
        }
        self.labels
            .iter()
            .filter_map(|(_, role)| match *role {
                Role::Monster { slot, kind } => Some((slot, kind)),
                _ => None,
            })
            .collect()
    }

    /// The carriers come before the door (round 43, a step's `carriers: fight`): the objective names bomb carriers and
    /// aims at nothing that leads out (only them and the items lying in the room), so leaving now is leaving a carrier
    /// alive while its death may drop bombs. The exit stays a correct room; training ends such an exit as
    /// `carrier-left` (`env::end_conditions`), a chain goes on.
    pub fn carriers_first(&self) -> bool {
        !self.carriers().is_empty()
            && self.labels.iter().all(|(_, role)| matches!(role, Role::Monster { .. } | Role::Item { .. }))
    }
}

/// What Link holds on entering a route step: the triforce pieces earlier steps took (bit `level - 1`), the sword
/// earlier cave steps handed over and whether earlier cellar steps gave the bow, the raft, the ladder, the recorder,
/// the red ring and the silver arrow (round 29: a room is silently off the route when the steps before it do not
/// match what Link holds, docs/routes/d9-walks.md finding 9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepProgress {
    pub triforces: u8,
    pub sword: SwordKind,
    pub bow: bool,
    pub raft: bool,
    pub ladder: bool,
    pub recorder: bool,
    pub ring: bool,
    pub silver_arrow: bool,
}

impl StepProgress {
    /// What Link holds in `state`.
    pub fn of(state: &GameView) -> StepProgress {
        StepProgress {
            triforces: (1..=8u8)
                .filter(|&level| state.has_triforce(level))
                .fold(0, |bits, level| bits | 1 << (level - 1)),
            sword: state.sword(),
            bow: state.bow(),
            raft: state.raft(),
            ladder: state.ladder(),
            recorder: state.recorder(),
            ring: state.red_ring(),
            silver_arrow: state.silver_arrow(),
        }
    }

    /// Link holds exactly this progress.
    pub fn matches(&self, state: &GameView) -> bool {
        *self == StepProgress::of(state)
    }
}

/// The sword a game.yaml cave treasure is (`SWORD_UPGRADES`), else None.
fn sword_treasure(treasure: &str) -> Option<SwordKind> {
    SWORD_UPGRADES
        .iter()
        .position(|(_, t, _)| *t == treasure)
        .map(|i| SWORD_UPGRADES.get(i + 1).map_or(SwordKind::Magic, |u| u.0))
}

/// A value carried along the route, per step on entering it, along each way: `[clips, plain]`, None where the step
/// isn't on that way (a stretch's other way). `step` moves the value past a step.
pub(crate) fn along_ways<T: Clone>(
    steps: &[RouteStep],
    init: T,
    mut step: impl FnMut(&mut T, &RouteStep),
) -> [Vec<Option<T>>; 2] {
    [true, false].map(|clips| {
        let mut value = init.clone();
        steps
            .iter()
            .map(|s| {
                s.on_way(clips).then(|| {
                    let before = value.clone();
                    step(&mut value, s);
                    before
                })
            })
            .collect()
    })
}

/// Per step, the value along its own way (a shared step: the clip way's, which [`check_route_ways`] proves equal to
/// the plain way's).
pub(crate) fn per_step<T: Clone>(ways: [Vec<Option<T>>; 2]) -> Vec<T> {
    let [clips, plain] = ways;
    clips.into_iter().zip(plain).map(|(c, p)| c.or(p).expect("every step is on a way")).collect()
}

fn progress_ways(map: &GameMap, steps: &[RouteStep]) -> [Vec<Option<StepProgress>>; 2] {
    let start = StepProgress {
        triforces: 0,
        sword: SwordKind::None,
        bow: false,
        raft: false,
        ladder: false,
        recorder: false,
        ring: false,
        silver_arrow: false,
    };
    along_ways(steps, start, |progress, step| {
        if step.exit == "triforce" && (1..=8).contains(&step.level) {
            progress.triforces |= 1 << (step.level - 1);
        }
        let treasure = step
            .in_cave
            .then(|| map.get(step.location()).and_then(|r| r.treasure.as_deref()))
            .flatten();
        if let Some(sword) = treasure.and_then(sword_treasure) {
            progress.sword = progress.sword.max(sword);
        }
        if treasure == Some("bow") {
            progress.bow = true;
        }
        if treasure == Some("raft") {
            progress.raft = true;
        }
        if treasure == Some("ladder") {
            progress.ladder = true;
        }
        if treasure == Some("recorder") {
            progress.recorder = true;
        }
        if treasure == Some("red-ring") {
            progress.ring = true;
        }
        if treasure == Some("silver-arrow") {
            progress.silver_arrow = true;
        }
    })
}

/// A reserve in force at each step (its own value, `of` it: `bomb_reserve` or `rupee_reserve`, else the last before it
/// on its way), per way.
fn reserve_ways(steps: &[RouteStep], of: fn(&RouteStep) -> Option<u8>) -> [Vec<Option<u8>>; 2] {
    let [clips, plain] = along_ways(steps, 0u8, |reserve, s| *reserve = of(s).unwrap_or(*reserve));
    let own = |ways: Vec<Option<u8>>| -> Vec<Option<u8>> {
        ways.into_iter().zip(steps).map(|(r, s)| r.map(|r| of(s).unwrap_or(r))).collect()
    };
    [own(clips), own(plain)]
}

fn bomb_reserve_of(step: &RouteStep) -> Option<u8> {
    step.bomb_reserve
}

fn rupee_reserve_of(step: &RouteStep) -> Option<u8> {
    step.rupee_reserve
}

/// [`StepProgress`] on entering each of `steps`, along the step's way.
pub fn route_progress(map: &GameMap, steps: &[RouteStep]) -> Vec<StepProgress> {
    per_step(progress_ways(map, steps))
}

/// What Link also holds on entering each step of `route` when the route enforces its items (routes.yaml `items:`,
/// [`crate::route_items`]): the 100% list's part beyond [`StepProgress`], from the route's own rooms. None for a
/// route without the key, whose steps are matched by the progress alone, as before the key existed.
pub fn enforced_items(map: &GameMap, route: &str) -> Option<Vec<RouteItems>> {
    map.item_rules.get(route)?;
    Some(crate::route_items::route_items(map.for_route(route), map.routes.get(route)?))
}

/// Link holds what the route has on entering its step `i`: the progress, and the items where the route enforces them.
fn holds(progress: &[StepProgress], items: Option<&[RouteItems]>, i: usize, state: &GameView) -> bool {
    progress[i].matches(state) && items.is_none_or(|items| items[i].matches(state))
}

/// Both ways of every stretch lead to the same thing (round 22): at every shared step the progress and the bomb and
/// rupee reserves are the same whichever way Link came.
pub fn check_route_ways(map: &GameMap, route: &str, steps: &[RouteStep]) -> Result<(), String> {
    let [pc, pp] = progress_ways(map, steps);
    let [rc, rp] = reserve_ways(steps, bomb_reserve_of);
    let [uc, up] = reserve_ways(steps, rupee_reserve_of);
    for (i, step) in steps.iter().enumerate().filter(|(_, s)| s.way.is_none()) {
        if pc[i] != pp[i] || rc[i] != rp[i] || uc[i] != up[i] {
            return Err(format!(
                "routes.yaml: {route}: step {i} {} from {} is reached with {:?}/{:?} bombs/{:?} rupees kept by the clip \
                 way and {:?}/{:?} bombs/{:?} rupees by the plain way: a stretch's ways must carry the same progress \
                 and reserves",
                step.location(),
                step.entry,
                pc[i],
                rc[i],
                uc[i],
                pp[i],
                rp[i],
                up[i]
            ));
        }
    }
    Ok(())
}

/// The routes.yaml entry of `curr` when Link comes from `prev`: the side he crossed (N/S/E/W), `S` into a cave, down
/// a level's stairs or down a cellar's, `cave` out of a cave, a cellar or a level (stairs, or the triforce's warp)
/// onto the overworld, `recorder` for an overworld jump into a room the whirlwind sets Link down in (round 26: it
/// carries him from any overworld room; the scroll from the room W of the landing room is no room he plays in).
/// None for any other jump that isn't one room (a Wallmaster's drag).
pub fn route_entry(prev: MapLocation, curr: MapLocation) -> Option<&'static str> {
    if curr.in_cave && !prev.in_cave {
        return Some("S");
    }
    if prev.in_cave && !curr.in_cave {
        return Some("cave");
    }
    if curr.level == 0 && prev.level != 0 {
        return Some("cave");
    }
    if curr.level != prev.level {
        return Some("S");
    }
    let side = curr.direction_to(prev);
    // Round 36: the dock warp out of a dock room sets Link down in a dock landing (`crate::game_map::dock_landing`).
    let docked = is_dock_room(prev) && dock_level(curr).is_some();
    if side == Direction::None && curr.level == 0 && (whirlwind_level(curr).is_some() || docked) {
        return Some(RECORDER);
    }
    side.is_cardinal().then(|| side.name())
}

/// A route stop off the shortest path (routes.yaml `waypoint:` [`WAYPOINT_HEART`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Waypoint {
    pub step: usize,
    pub location: MapLocation,
    pub kind: String,
    pub after: BTreeSet<u8>,
    pub before: Option<u8>,
}

/// The waypoints of a route, in route order.
pub fn route_waypoints(steps: &[RouteStep]) -> Vec<Waypoint> {
    let mut out = Vec::new();
    for (index, step) in steps.iter().enumerate() {
        if let Some(kind) = &step.waypoint {
            let after = steps[..index]
                .iter()
                .filter(|s| s.exit == "triforce")
                .map(|s| s.level)
                .collect();
            let before = steps[index..]
                .iter()
                .find(|s| s.exit == "triforce")
                .map(|s| s.level);
            out.push(Waypoint {
                step: index,
                location: step.location(),
                kind: kind.clone(),
                after,
                before,
            });
        }
    }
    out
}

/// The heart waypoint's stop is over: the cave's item was taken (the take-any cave sets its overworld room's item
/// flag on either pick; the objective points at the heart container).  Overworld room flags stay in RAM in every
/// level, so a Dungeon 1 state knows the heart was taken.  A purchase (round 26) is over once Link holds the ware:
/// any ware sets the flag, and a shop sells again on every visit.  A sword (round 27) once Link holds it or a better.
fn waypoint_done(map: &GameMap, waypoint: &Waypoint, state: &GameView) -> bool {
    if let Some(held) = purchase_held(&waypoint.kind, state) {
        return held;
    }
    if waypoint.kind == WAYPOINT_SWORD {
        let sword = map.get(waypoint.location).and_then(|r| r.treasure.as_deref()).and_then(sword_treasure);
        return sword.is_some_and(|sword| state.sword() >= sword);
    }
    match waypoint.kind.as_str() {
        WAYPOINT_RING => return state.red_ring(),
        WAYPOINT_SILVER_ARROW => return state.silver_arrow(),
        WAYPOINT_LETTER => return state.var(crate::vars::Var::Letter) != 0,
        _ => {}
    }
    item_taken(waypoint.location, state)
}

/// The heart containers the old man of `cave` asks before he hands its sword over ([`SWORD_UPGRADES`]); 0 for any
/// other room.
fn sword_cave_hearts(map: &GameMap, cave: MapLocation) -> i32 {
    let treasure = map.get(cave).and_then(|r| r.treasure.as_deref());
    SWORD_UPGRADES.iter().find(|(_, t, _)| Some(*t) == treasure).map_or(0, |u| u.2)
}

/// The item-taken flag of `room` (its overworld room's for a cave), when Link is where it can be read.
fn item_taken(room: MapLocation, state: &GameView) -> bool {
    let flags = if room.level == 0 {
        state.ram()[ROOM_FLAGS_OW as usize + (room.value & 0x7F) as usize]
    } else if state.level() == room.level {
        room_flags(state.ram(), room.value)
    } else {
        return false;
    };
    flags & FLAG_ITEM_TAKEN != 0
}

/// For a purchase waypoint ([`WAYPOINT_ARROWS`], [`WAYPOINT_FOOD`], [`WAYPOINT_BLUE_CANDLE`]): whether Link holds its
/// ware (`InvArrow` $659, `InvFood` $65D, `InvCandle` $65B). None for other kinds.
fn purchase_held(kind: &str, state: &GameView) -> Option<bool> {
    match kind {
        WAYPOINT_ARROWS => Some(state.arrows() != crate::enums::ArrowKind::None),
        WAYPOINT_FOOD => Some(state.var(crate::vars::Var::Food) != 0),
        WAYPOINT_BLUE_CANDLE => Some(state.var(crate::vars::Var::Candle) != 0),
        _ => None,
    }
}

/// Where Link starts the whirlwind's plays, the first of them facing one of `facings` ([`crate::whirlwind::starts_at`]):
/// his own tile where he can as he stands; else (at a screen edge the game drops his B press) the first tile he walks to
/// where he can, straight on before a turn (the relay, Dec 26: 1,000 of 1,000 games that came into 0:0x52 from N went
/// back out; one step S of the edge he plays at once).
fn playable_spot(state: &GameView, facings: u8) -> Tile {
    use crate::attack::Link;
    let (here, link) = (state.link.tile(), Link::read(&state.ram()[..0x800]));
    if crate::whirlwind::starts_at(state, link, facings) {
        return here;
    }
    let mut ways = [Direction::S, Direction::N, Direction::E, Direction::W];
    ways.sort_by_key(|d| d.value() != link.dir);
    let (mut seen, mut todo) = (BTreeSet::from([here]), VecDeque::from([here]));
    while let Some((c, r)) = todo.pop_front() {
        for d in ways.into_iter().filter(|&d| state.room().can_move(c, r, d)) {
            let (dx, dy) = d.vector();
            let tile = (c + dx as i32, r + dy as i32);
            if !(0..32).contains(&tile.0) || !(0..22).contains(&tile.1) || tile == here {
                continue;
            }
            // A tile's grid point: X `8c`, Y `$3D + 8r`.
            let (x, y) = ((tile.0 * 8) as u8, (tile.1 * 8 + 0x3D) as u8);
            if crate::whirlwind::starts_at(state, Link { x, y, dir: d.value(), offset: 0, frac: 0, ..link }, facings) {
                return tile;
            }
            if seen.insert(tile) {
                todo.push_back(tile);
            }
        }
    }
    here
}

/// What the map objective's next rooms come from: the route step Link plays in this room, or the shortest way to
/// the target (location, target, keys, collected key rooms, opened doors, Link's progress: it picks the route
/// exits the way may prefer).
#[derive(Clone, Debug, PartialEq, Eq)]
enum RouteKey {
    /// (room, step, the room the step leaves toward).
    Step(MapLocation, usize, MapLocation),
    /// Re-planning toward the plain way of this stretch (its index) from this room.
    Replan(MapLocation, usize),
    Target(
        MapLocation,
        MapLocation,
        i32,
        BTreeSet<MapLocation>,
        BTreeSet<(MapLocation, String)>,
        StepProgress,
    ),
}
/// Exit targets and next rooms of the map objective.
type MapObjective = (Vec<Aim>, BTreeSet<MapLocation>);
/// `closest_room` arguments besides the route sets: (location, keys, candidate targets).
type ClosestKey = (MapLocation, i32, Vec<MapLocation>);
/// How many `closest_room` results to remember before starting over.
const CLOSEST_CACHE: usize = 64;

/// Routes Link through the game (`GameCompletion`).
#[derive(Clone, Debug)]
pub struct GameCompletion {
    map: Arc<GameMap>,
    route: String,
    /// What Link holds on entering each route step (`route_progress`).
    progress: Vec<StepProgress>,
    /// What Link also holds on entering each step of a route that enforces its items (routes.yaml `items:`,
    /// [`enforced_items`]); None for every other route.
    items: Option<Vec<RouteItems>>,
    /// The route step Link is playing (`route_step_at`): the episode's start step, then the step of every room he
    /// enters; None off the route.
    step: Option<usize>,
    /// The last route step Link was on (`step`, kept while he is off the route).
    last_step: Option<usize>,
    /// The bomb reserve in force at each route step (routes.yaml `bomb_reserve`, or the step's need: `bomb_floors`).
    reserves: Vec<u8>,
    /// The floor of the room's bombs at each route step of a route whose bomb numbers follow its need (routes.yaml
    /// `bomb_rules: {by_need: true}`, `crate::bomb_needs`); None for every other route.
    bomb_floors: Option<Vec<Option<u8>>>,
    /// The step takes its room's bombs and they are taken: from then on the reserve is what the step and those after
    /// need without them ([`GameCompletion::bomb_reserve`]).
    room_bombs_taken: bool,
    /// What Link holds on leaving the room of each step that takes an item lying in it, on a route that enforces its
    /// items ([`crate::route_items::room_credits`]; empty on every other route).
    room_credits: Vec<Option<RouteItems>>,
    /// The rupee reserve (routes.yaml `rupee_reserve`, round 26) in force at each route step.
    rupee_reserves: Vec<u8>,
    /// The bombs the route still needs from each step on, per way (`[clips, plain]`,
    /// `crate::wall_fights::bombs_ahead`).
    bombs_ahead: [Vec<u8>; 2],
    /// The route's `bomb_rules:` (round 37; none for a route without them).
    bomb_rules: BombRules,
    /// The route's `macros:` (round 40; none for a route without them).
    macros: Macros,
    /// The route's `cheats:` (the cheated blue candle, Dec 11; none for a route without them).
    cheats: Cheats,
    /// Link's own bombs on entering his room (or at the episode's start): the route's floor for a room's bombs is
    /// judged by them ([`GameCompletion::step_treasure`]).
    entry_bombs: i32,
    /// The room's item-taken flag (`FLAG_ITEM_TAKEN`) was already set on entering Link's room (or at the episode's
    /// start): a flag set since means the treasure was taken in this visit ([`GameCompletion::step_goal_met`]).
    entry_item_taken: bool,
    /// The room's entry facts for an episode that starts inside the room's play (a curriculum track's point past its
    /// first: [`GameCompletion::set_start_entry`]), used once in place of the first state's.
    start_entry: Option<(i32, bool)>,
    /// The cheated bombs in Link's bag (round 40: the cheat ledger's outstanding grants, `crate::cheats::CheatLedger`,
    /// told before every objective by the env that keeps it: [`GameCompletion::set_cheated_bombs`]): every "is the bag
    /// full" test of the route's rules counts his own bombs only ([`GameCompletion::own_bombs`]).
    cheated_bombs: i32,
    /// Link's own bombs at the last objective in his room, and whether one of them fell at the wall the step leaves
    /// through on a wall-first step (the wall's bomb laid: [`GameCompletion::wall_first`] is over for the visit).
    visit_own_bombs: i32,
    wall_bomb_laid: bool,
    /// A bomb was laid at the wall the step leaves through on a wall-fight step this visit, Link's own or the
    /// on-demand one (2.0.3.0: [`GameCompletion::wall_before_fight`] is over for the visit).
    wall_fight_bomb_laid: bool,
    /// Weapon bombs of Link's own laid in his room this visit: neither at the wall the step leaves through nor on the
    /// 10th damage-free kill (what a room's `bomb_budgets` cap counts, [`GameCompletion::bomb_budget`]).
    visit_weapon_bombs: u8,
    /// Remembered room treasure per visited room (`RoomMemory.item`).
    rooms: HashMap<MapLocation, Option<String>>,
    /// The last map objective, keyed by its route key and the room's shape then: the intact bomb walls' direction
    /// bits, and bit $10 when the room has stairs (a pushed block can make them appear).
    last_route: Option<(RouteKey, u8, MapObjective)>,
    collected_key_rooms: BTreeSet<MapLocation>,
    opened_doors: BTreeSet<(MapLocation, String)>,
    /// `closest_room` results (each a Dijkstra per target, asked every step) for the current
    /// `collected_key_rooms` / `opened_doors`; cleared whenever either changes.
    closest: RefCell<Vec<(ClosestKey, Option<MapLocation>)>>,
    seeded_location: Option<MapLocation>,
    waypoints: Vec<Waypoint>,
    /// Max hearts on entering the active `heart` waypoint's cave while its ware lies there (to tell the heart
    /// container from the other ware); none for a start in the cave after the ware was taken.
    heart_baseline: Option<i32>,
    /// The shop's item-taken flag on entering the active purchase waypoint's cave (round 26): set during the visit
    /// without the ware held, another ware was bought.
    shop_baseline: Option<bool>,
    /// The sword caves the sword milestone leads to ([`GameCompletion::sword_target`]): the route's cave steps
    /// without a waypoint whose room's treasure is a sword (`d2first`: the wood sword's 0x77, the white sword's
    /// 0x0a). A sword cave with `waypoint: sword` (round 27, the magic sword's) is that waypoint's stop instead, and
    /// one the route never enters is no target (on `d2first`, which ends on the D7 triforce, the magic sword's cave
    /// would otherwise pull a Link with 12 containers out of Dungeon 7 before its piece).
    sword_caves: Vec<MapLocation>,
    /// The kind of the last objective (`objectives`): the recorder rules ask whether Link fights in his room or
    /// heads for its stairs ([`GameCompletion::recorder_facings`]).
    last_kind: ObjectiveKind,
    /// Why the route can't be finished any more: a `heart` waypoint missed (its room left without the heart
    /// container, or the other ware taken), an enforced item left in its room.  The objective then has no correct exit.
    missed: Option<String>,
    /// The raft crossings were put into `opened_doors` (Link holds the raft).
    rafts_open: bool,
    /// The acting specialist has clips on (its `clips:` switch): with [`GameCompletion::clips_allowed`] the path
    /// search knows the grid-point skips, and a pending push block that gates the stairs needs no push when a skip
    /// reaches them ([`GameCompletion::push_wanted`]).
    clips: bool,
    /// The acting specialist's `clips: {wrap_ways}` ([`GameCompletion::set_wrap_ways`]; default off).
    wrap_ways: bool,
    /// The run-time clips switch (round 22; default on).
    clips_allowed: bool,
    /// The acting specialist's `reward.keep_fairy` ([`GameCompletion::set_keep_fairy`]; default off).
    keep_fairy: bool,
    /// The acting specialist's `reward.push_trip` ([`GameCompletion::set_push_trip`]; default off).
    push_trip: bool,
    /// The way the route follows through its stretches (true: the clip way). It is the switch's, but for one case:
    /// turned on while Link is on a plain-way step, the plain way holds until the stretch's rejoin (round 22).
    way: bool,
    /// The side Link entered his room from (`route_entry`; the start step's at first).
    entry: Option<String>,
    /// The way changed: pick the step of Link's room again on the next [`GameCompletion::objectives`].
    repick: bool,
    /// The step whose fight the clock Link holds has stranded ([`GameView::clock_strands`]): out of the room, which
    /// ends the clock and keeps the kills, and in again ([`GameCompletion::clock_retreat`]); until the step is played
    /// again.
    clock_left: Option<usize>,
    /// Re-planning (round 22): the switch turned off while Link was on the clip way of this stretch (its index in
    /// the route's stretches) and no plain-way step takes over where he stands: the objective leads him to the
    /// nearest room of the plain way he can walk to ([`GameCompletion::replan_next_rooms`]).
    replan: Option<usize>,
    /// The switch was turned off where Link stands stranded without the skips ([`stranded`]: 0x5f's water after
    /// 0x60's wrap exit, round 24): it stays on, the clip way holds, until he can walk to an exit
    /// ([`GameCompletion::set_clips_allowed`]).
    off_pending: bool,
}

/// What a run's [`GameCompletion`] holds beyond its route's data ([`GameCompletion::memory`]): the fields of the same
/// names, the open waypoints by their route step.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RouteMemory {
    pub step: Option<usize>,
    pub last_step: Option<usize>,
    pub entry_bombs: i32,
    pub entry_item_taken: bool,
    pub cheated_bombs: i32,
    pub visit_own_bombs: i32,
    pub wall_bomb_laid: bool,
    pub wall_fight_bomb_laid: bool,
    pub visit_weapon_bombs: u8,
    pub room_bombs_taken: bool,
    pub rooms: Vec<(MapLocation, Option<String>)>,
    pub collected_key_rooms: BTreeSet<MapLocation>,
    pub opened_doors: BTreeSet<(MapLocation, String)>,
    pub seeded_location: Option<MapLocation>,
    pub waypoints: Vec<usize>,
    pub heart_baseline: Option<i32>,
    pub shop_baseline: Option<bool>,
    pub last_kind: ObjectiveKind,
    pub missed: Option<String>,
    pub rafts_open: bool,
    pub clips: bool,
    pub wrap_ways: bool,
    pub clips_allowed: bool,
    pub keep_fairy: bool,
    pub push_trip: bool,
    pub way: bool,
    pub entry: Option<String>,
    pub repick: bool,
    #[serde(default)]
    pub clock_left: Option<usize>,
    pub replan: Option<usize>,
    pub off_pending: bool,
}

impl GameCompletion {
    /// `step` is the route step the episode starts at: waypoints before it are done, and its exit is the correct one
    /// until Link leaves the room. The route follows the start step's way (the clip way from a shared step) until
    /// [`GameCompletion::set_clips_allowed`] says otherwise.
    pub fn new(
        map: Arc<GameMap>,
        route: &str,
        step: Option<usize>,
    ) -> Result<GameCompletion, String> {
        let Some(steps) = map.routes.get(route) else {
            let known: Vec<&String> = map.routes.keys().collect();
            return Err(format!(
                "Unknown route '{route}' (routes.yaml has {known:?})"
            ));
        };
        if let Some(s) = step
            && s >= steps.len()
        {
            return Err(format!(
                "route '{route}' has {} steps; step {s} is out of range",
                steps.len()
            ));
        }
        let waypoints = route_waypoints(steps)
            .into_iter()
            .filter(|w| step.is_none_or(|s| w.step >= s))
            .collect();
        let start = step.map(|s| &steps[s]);
        let by_need = map.bomb_rules.get(route).is_some_and(|rules| rules.by_need);
        let needs = by_need.then(|| crate::bomb_needs::bomb_needs(&map, route));
        Ok(GameCompletion {
            map: map.clone(),
            route: route.to_owned(),
            progress: route_progress(&map, steps),
            items: enforced_items(&map, route),
            step,
            last_step: step,
            reserves: match &needs {
                Some(needs) => needs.iter().map(|need| need.reserve).collect(),
                None => per_step(reserve_ways(steps, bomb_reserve_of)),
            },
            bomb_floors: needs.map(|needs| needs.iter().map(|need| need.floor).collect()),
            room_bombs_taken: false,
            room_credits: if map.item_rules.contains_key(route) {
                crate::route_items::room_credits(map.for_route(route), steps)
            } else {
                Vec::new()
            },
            rupee_reserves: per_step(reserve_ways(steps, rupee_reserve_of)),
            bombs_ahead: crate::wall_fights::bombs_ahead(&map, route),
            bomb_rules: map.bomb_rules.get(route).cloned().unwrap_or_default(),
            macros: map.macros.get(route).cloned().unwrap_or_default(),
            cheats: map.cheats.get(route).copied().unwrap_or_default(),
            entry_bombs: 0,
            entry_item_taken: false,
            start_entry: None,
            cheated_bombs: 0,
            visit_own_bombs: 0,
            wall_bomb_laid: false,
            wall_fight_bomb_laid: false,
            visit_weapon_bombs: 0,
            rooms: HashMap::new(),
            last_route: None,
            collected_key_rooms: BTreeSet::new(),
            opened_doors: BTreeSet::new(),
            closest: RefCell::new(Vec::new()),
            seeded_location: None,
            waypoints,
            heart_baseline: None,
            shop_baseline: None,
            sword_caves: steps
                .iter()
                .filter(|s| s.in_cave && s.waypoint.is_none())
                .map(RouteStep::location)
                .filter(|&l| map.get(l).and_then(|r| r.treasure.as_deref()).and_then(sword_treasure).is_some())
                .collect(),
            last_kind: ObjectiveKind::None,
            missed: None,
            rafts_open: false,
            clips: false,
            wrap_ways: false,
            keep_fairy: false,
            push_trip: false,
            clips_allowed: true,
            way: start.and_then(|s| s.way).is_none_or(Way::clips),
            entry: start.map(|s| s.entry.clone()),
            repick: false,
            clock_left: None,
            replan: None,
            off_pending: false,
        })
    }

    /// What this run's route state has learnt on the way ([`RouteMemory`]), for a run that goes on in another process
    /// (`env::kept`). Everything else of it is the route's data, or a cache of what is here.
    pub fn memory(&self) -> RouteMemory {
        // Every field by name: a new one is a decision to make here.
        let GameCompletion {
            map: _,
            route: _,
            progress: _,
            items: _,
            step,
            last_step,
            reserves: _,
            bomb_floors: _,
            room_credits: _,
            rupee_reserves: _,
            bombs_ahead: _,
            bomb_rules: _,
            macros: _,
            cheats: _,
            entry_bombs,
            entry_item_taken,
            start_entry: _,
            cheated_bombs,
            visit_own_bombs,
            wall_bomb_laid,
            wall_fight_bomb_laid,
            visit_weapon_bombs,
            room_bombs_taken,
            rooms,
            last_route: _,
            collected_key_rooms,
            opened_doors,
            closest: _,
            seeded_location,
            waypoints,
            heart_baseline,
            shop_baseline,
            sword_caves: _,
            last_kind,
            missed,
            rafts_open,
            clips,
            wrap_ways,
            clips_allowed,
            keep_fairy,
            push_trip,
            way,
            entry,
            repick,
            clock_left,
            replan,
            off_pending,
        } = self;
        let mut rooms: Vec<_> = rooms.iter().map(|(at, item)| (*at, item.clone())).collect();
        rooms.sort();
        RouteMemory {
            step: *step,
            last_step: *last_step,
            entry_bombs: *entry_bombs,
            entry_item_taken: *entry_item_taken,
            cheated_bombs: *cheated_bombs,
            visit_own_bombs: *visit_own_bombs,
            wall_bomb_laid: *wall_bomb_laid,
            wall_fight_bomb_laid: *wall_fight_bomb_laid,
            visit_weapon_bombs: *visit_weapon_bombs,
            room_bombs_taken: *room_bombs_taken,
            rooms,
            collected_key_rooms: collected_key_rooms.clone(),
            opened_doors: opened_doors.clone(),
            seeded_location: *seeded_location,
            waypoints: waypoints.iter().map(|w| w.step).collect(),
            heart_baseline: *heart_baseline,
            shop_baseline: *shop_baseline,
            last_kind: *last_kind,
            missed: missed.clone(),
            rafts_open: *rafts_open,
            clips: *clips,
            wrap_ways: *wrap_ways,
            clips_allowed: *clips_allowed,
            keep_fairy: *keep_fairy,
            push_trip: *push_trip,
            way: *way,
            entry: entry.clone(),
            repick: *repick,
            clock_left: *clock_left,
            replan: *replan,
            off_pending: *off_pending,
        }
    }

    /// The route state of a run on `route` that left `memory` ([`GameCompletion::memory`]).
    pub fn remembering(map: Arc<GameMap>, route: &str, memory: RouteMemory) -> Result<GameCompletion, String> {
        let mut gc = GameCompletion::new(map, route, memory.step)?;
        let steps = &gc.map.routes[route];
        if memory.last_step.is_some_and(|last| last >= steps.len()) {
            return Err(format!("the kept run's last step {:?} is no step of route '{route}'", memory.last_step));
        }
        // The waypoints still open, not those from the step on: one before it may be among them.
        gc.waypoints = route_waypoints(steps).into_iter().filter(|w| memory.waypoints.contains(&w.step)).collect();
        gc.last_step = memory.last_step;
        gc.clock_left = memory.clock_left;
        gc.entry_bombs = memory.entry_bombs;
        gc.entry_item_taken = memory.entry_item_taken;
        gc.cheated_bombs = memory.cheated_bombs;
        gc.visit_own_bombs = memory.visit_own_bombs;
        gc.wall_bomb_laid = memory.wall_bomb_laid;
        gc.wall_fight_bomb_laid = memory.wall_fight_bomb_laid;
        gc.visit_weapon_bombs = memory.visit_weapon_bombs;
        gc.room_bombs_taken = memory.room_bombs_taken;
        gc.rooms = memory.rooms.into_iter().collect();
        gc.collected_key_rooms = memory.collected_key_rooms;
        gc.opened_doors = memory.opened_doors;
        gc.seeded_location = memory.seeded_location;
        gc.heart_baseline = memory.heart_baseline;
        gc.shop_baseline = memory.shop_baseline;
        gc.last_kind = memory.last_kind;
        gc.missed = memory.missed;
        gc.rafts_open = memory.rafts_open;
        gc.clips = memory.clips;
        gc.wrap_ways = memory.wrap_ways;
        gc.clips_allowed = memory.clips_allowed;
        gc.keep_fairy = memory.keep_fairy;
        gc.push_trip = memory.push_trip;
        gc.way = memory.way;
        gc.entry = memory.entry;
        gc.repick = memory.repick;
        gc.replan = memory.replan;
        gc.off_pending = memory.off_pending;
        Ok(gc)
    }

    /// Whether the acting specialist has clips on (its `clips:` switch; a chain sets it per room).
    pub fn set_clips(&mut self, clips: bool) {
        self.clips = clips;
    }

    /// The acting specialist's `clips: {wrap_ways}` (a chain sets it per room): while the skips are on, a `wrap_way`
    /// exit's screen wrap is the way to it ([`Objective::wrap_ways`]).
    pub fn set_wrap_ways(&mut self, on: bool) {
        self.wrap_ways = on;
    }

    /// The acting specialist's `reward.keep_fairy` (2.0.4.0, W6; a chain sets it per room): while the damage-free
    /// streak stands at 15, a FIGHT aims only at the monsters whose death can drop the fairy, while one is left.
    pub fn set_keep_fairy(&mut self, keep: bool) {
        self.keep_fairy = keep;
    }

    /// The acting specialist's `reward.push_trip` (the lead, Dec 26; a chain sets it per room): a push block is pushed
    /// from the side that makes the whole trip shortest, the walk to it, the push and the way on, not from the nearest
    /// ([`GameCompletion::push_block_targets`]).
    pub fn set_push_trip(&mut self, on: bool) {
        self.push_trip = on;
    }

    /// The run-time clips switch (round 22). From the next [`GameCompletion::objectives`] on, the path search and the
    /// route's way follow it, re-planning from where Link stands:
    /// - turned off on the clip way of a stretch, the plain-way step of Link's room entered from his side takes over
    ///   (0x31 from E: W instead of N); without one he is off the route and the objective leads him to the nearest
    ///   room of the plain way he can walk to (`replan`: 0x21's island, entered from S, has only its S door);
    /// - turned on on the plain way, the plain way holds until the stretch rejoins (a run that turned back from the
    ///   island takes the long way round, not back N); anywhere else the clip way is taken at once;
    /// - (round 24) turned off, for a family with clips, where Link stands stranded without the skips ([`stranded`]:
    ///   no exit of his overworld room he can walk to, one he can reach with them; 0x5f's water from 0x60's wrap exit
    ///   to the heart container's platform), it takes effect only once he can walk to an exit: until then the switch
    ///   stays on and the clip way holds ([`GameCompletion::clips_held`]).
    pub fn set_clips_allowed(&mut self, allowed: bool) {
        self.off_pending = false;
        if self.clips_allowed == allowed {
            return;
        }
        if !allowed && self.clips {
            // Applied by `objectives` where Link isn't stranded (at once, but on 0x5f's water).
            self.off_pending = true;
            return;
        }
        self.apply_clips_allowed(allowed);
    }

    fn apply_clips_allowed(&mut self, allowed: bool) {
        self.clips_allowed = allowed;
        self.last_route = None;
        let current = self.step.or(self.last_step).and_then(|i| self.map.routes[&self.route][i].way);
        if allowed {
            self.replan = None;
            if current != Some(Way::Plain) {
                self.way = true;
                self.repick = true;
            }
            return;
        }
        if self.way {
            self.way = false;
            self.repick = true;
            if current == Some(Way::Clips) {
                let index = self.step.or(self.last_step).expect("a clip-way step");
                self.replan = self.map.stretches[&self.route].iter().position(|s| s.way_of(index).is_some());
            }
        }
    }

    /// The switch in force: on while a switch off is held ([`GameCompletion::clips_held`]). The env's CLIP mask
    /// follows it.
    pub fn clips_allowed(&self) -> bool {
        self.clips_allowed
    }

    /// The switch was turned off but stays on where Link stands stranded without the skips (round 24).
    pub fn clips_held(&self) -> bool {
        self.off_pending
    }

    /// The path search knows the skips: the family's switch and the run-time switch both on.
    pub fn clips_effective(&self) -> bool {
        self.clips && self.clips_allowed
    }

    /// The way the route follows (true: the clip way; see `set_clips_allowed`).
    pub fn way(&self) -> Way {
        Way::of(self.way)
    }

    /// Re-planning toward the plain way after the switch turned off on the clip way (round 22).
    pub fn replanning(&self) -> bool {
        self.replan.is_some()
    }

    pub fn route(&self) -> &str {
        &self.route
    }

    /// The route step Link is playing, None off the route.
    pub fn step(&self) -> Option<usize> {
        self.step
    }

    /// The way of the route step Link plays (true: the clip way, false: the plain way; None: a step both ways share,
    /// or off the route): a replay's provenance label.
    pub fn step_way(&self) -> Option<bool> {
        self.map.routes.get(&self.route)?.get(self.step?)?.way.map(Way::clips)
    }

    /// The routes.yaml stretch whose clip or plain way holds the route step Link plays: a replay's provenance label.
    pub fn stretch(&self) -> Option<&str> {
        let step = self.step?;
        let stretches = self.map.stretches.get(&self.route)?;
        stretches.iter().find(|s| s.clips.contains(&step) || s.plain.contains(&step)).map(|s| s.name.as_str())
    }

    /// Bombs Link keeps for what the route needs them for (`GameCompletion::reserves`) at the route step he is on,
    /// or was on last while off the route; 0 before any step. Once he has a `by_need` room's bombs, the room's floor:
    /// the need without them.
    pub fn bomb_reserve(&self) -> u8 {
        self.step.or(self.last_step).map_or(0, |s| {
            let floor = self.bomb_floors.as_ref().and_then(|floors| floors[s]);
            floor.filter(|_| self.room_bombs_taken).unwrap_or(self.reserves[s])
        })
    }

    /// The bombs the route still needs from the route step Link is on, or was on last while off the route, along the
    /// way it follows (`crate::wall_fights::bombs_ahead`: its walls and bomb fights from there on); 0 before any step.
    pub fn bombs_ahead(&self) -> u8 {
        self.step.or(self.last_step).map_or(0, |s| self.bombs_ahead[usize::from(!self.way)][s])
    }

    /// Rupees Link keeps for the route's arrows (routes.yaml `rupee_reserve`, round 26) at the route step he is on, or
    /// was on last while off the route; 0 before any step.
    pub fn rupee_reserve(&self) -> u8 {
        self.step.or(self.last_step).map_or(0, |s| self.rupee_reserves[s])
    }

    /// The facings ([`Direction::value`] bits) Link may play the recorder in `state` with, by the route (round 26;
    /// 0: not at all), after [`GameCompletion::objectives`] for `state`. Where it plays, the session offers RECORDER
    /// only facing so (`crate::Session::set_recorder_facings`; the game's own rules apply too):
    /// - the whirlwind step (`exit: recorder`): facing the way the next play must step the game's index, while plays
    ///   remain ([`crate::whirlwind::plan`]);
    /// - the pond of the route's cave step (game.yaml `entrance: {how: recorder}`, Q1 0x42): any facing, while the
    ///   objective heads for the stairs and the pond is full (its colour cycle `$51A` idle and no stairs tile on the
    ///   entrance tile: the pond fills again on every visit, Walks26, Nov 16);
    /// - a dungeon room with a big Digdogger that hasn't heard it ([`crate::actions::recorder_wanted`]) while the
    ///   objective fights there (5:0x24, 7:0x1c: their shutters; never 7:0x39, which Link only crosses); on a step
    ///   that says `recorder: near` (2.0.3.0, 7:0x1c; the owner, Dec 4: "don't whistle until link is near the boss")
    ///   only while Link is within a bomb's reach of it ([`crate::actions::near_big_digdogger`]).
    pub fn recorder_facings(&self, state: &GameView) -> u8 {
        const ANY: u8 = 0x0F;
        let here = state.full_location();
        if here.in_cave || state.mode() != 5 {
            return 0;
        }
        if here.level != 0 {
            let fights = self.last_kind == ObjectiveKind::Fight;
            let near = self.current_step(here).is_none_or(|s| !s.recorder_near)
                || crate::actions::near_big_digdogger(state);
            return if fights && near && crate::actions::recorder_wanted(state) { ANY } else { 0 };
        }
        if let Some((level, dock)) = self.whirlwind_level_here(here) {
            // The dock warp's RECORDER is the session's (`crate::Session::set_warp`, played by the engine).
            return match crate::whirlwind::plan(state, level) {
                crate::whirlwind::Plan::Play { facings, .. } if !dock => facings,
                _ => 0,
            };
        }
        let pond = self.map.get(here).and_then(|r| r.secret).and_then(|s| match s {
            Secret::Recorder(tile) => Some(tile),
            Secret::Armos(_) | Secret::Push(_) | Secret::Burn(_) | Secret::Rock(_) => None,
        });
        match pond {
            Some(tile) if self.last_kind == ObjectiveKind::Cave && pond_full(state, tile) => ANY,
            _ => 0,
        }
    }

    /// The destination level of the whirlwind step Link plays in `here` (the level whose landing room the next step
    /// is), if the current step is one, and whether it is a dock warp (round 36: from a dock room into a dock landing,
    /// `crate::game_map::dock_landing`).
    fn whirlwind_level_here(&self, here: MapLocation) -> Option<(u8, bool)> {
        let step = self.current_step(here)?;
        if step.exit != RECORDER {
            return None;
        }
        let next = self.map.routes[&self.route].get(self.step? + 1)?.location();
        if is_dock_room(here)
            && let Some(level) = dock_level(next)
        {
            return Some((level, true));
        }
        whirlwind_level(next).map(|level| (level, false))
    }

    /// The route plays the opening walk-stab in Ganon's room (GanonScout, Dec 8; routes.yaml `macros: {ganon_opening:
    /// true}`; `crate::Session::set_ganon_opening`, which plays it where [`ganon_opening`] says).
    pub fn ganon_opening(&self) -> bool {
        self.macros.ganon_opening
    }

    /// The whirlwind step the engine plays in Link's room, if its step is one the engine plays, after
    /// [`GameCompletion::objectives`] for `state` (`crate::Session::set_warp`): a dock warp (round 36,
    /// docs/routes/d3first.md "The wrong warps"; unaided by the route's `macros: {unaided_docks: true}`, round 40), or a
    /// whirlwind the route's `macros: {whirlwinds: [...]}` plays as a macro (round 40).
    pub fn warp(&self, state: &GameView) -> Option<crate::whirlwind::Warp> {
        use crate::whirlwind::Warp;
        let here = state.full_location();
        let (level, dock) = self.whirlwind_level_here(here)?;
        if dock {
            return Some(Warp::Dock { level, unaided: self.macros.unaided_docks });
        }
        self.macros.whirlwinds.contains(&here).then_some(Warp::Whirlwind { level })
    }

    /// Link holds what the route has on entering its step `i` ([`holds`]).
    fn holds(&self, i: usize, state: &GameView) -> bool {
        holds(&self.progress, self.items.as_deref(), i, state)
    }

    /// The step of the route on the way it follows that enters Link's room from `entry` with exactly Link's progress
    /// (`StepProgress`); of several, the first at or after the current step.  None off the route: Link entered from
    /// another side, or lacks what the route has there (0x1a from N without the white sword is a retreat from 0x0a,
    /// not the step leaving W).
    fn route_step_at(&self, state: &GameView, entry: &str) -> Option<usize> {
        let here = state.full_location();
        let mut matching = self.map.routes[&self.route]
            .iter()
            .enumerate()
            .filter(|(i, s)| {
                s.on_way(self.way) && s.location() == here && s.entry == entry && self.holds(*i, state)
            })
            .map(|(i, _)| i);
        let first = matching.next()?;
        let current = self.step.unwrap_or(0);
        Some(if first >= current {
            first
        } else {
            matching.find(|&i| i >= current).unwrap_or(first)
        })
    }

    /// The current step when Link is in its room, else None.
    fn current_step(&self, location: MapLocation) -> Option<&RouteStep> {
        let step = &self.map.routes[&self.route][self.step?];
        (step.location() == location).then_some(step)
    }

    /// The `treasure:` rule the current step plays in `location` (None off its room): the step's, but where the
    /// route's bomb rules set a floor N for the room's bombs (round 37, `BombRules::treasure_below`: the owner's
    /// blanket rule), a step that takes the room's game.yaml bombs (no `treasure:` or `{if_bombs_below: M}`) fights
    /// for them when Link came in holding fewer than N, and that decision holds for the visit: he takes them while he
    /// holds fewer than the bag's maximum (`{if_bombs_below: max}`), a drop that lifts him to N or more mid-fight
    /// notwithstanding (the owner, 8:0x3f, Nov 22: 2 bombs in, a drop of four, the room's bombs left on the floor).
    /// The treasure lying in the room is wanted below the maximum whatever he came in with (5:0x65's in the open, a
    /// crossing's room cleared anyway).  With N or more and no treasure lying there he crosses (`skip`): a bomb he
    /// spends in the room (3:0x5b's E wall) turns no crossing into a fight beside the opened wall (round 23's
    /// trouble with a live floor, decisions 2026-11-14). On a step through its room's own bomb wall in a
    /// `wall_first_rooms` room ([`GameCompletion::wall_first_step`], round 40) the floor is judged on Link's own bombs
    /// as they are now, the wall's bomb counted back in once it is laid (2.0.2.0, the owner, Nov 28, 3:0x5b: "only
    /// fight the room if at 6 or fewer bombs on entry, 5 or fewer after dropping the bomb for the doorway"; its floor
    /// is 7: in with 6, the wall, 5, the fight; in with 7, the wall, 6, a crossing). Bombs are always Link's own
    /// ([`GameCompletion::own_bombs`]).
    fn step_treasure(&self, location: MapLocation, state: &GameView) -> Option<TreasureRule> {
        let step = self.current_step(location)?;
        let floor = match &self.bomb_floors {
            Some(floors) => floors[self.step?],
            None => self.bomb_rules.treasure_below_at(location),
        };
        let judged = if self.wall_first_step(location) {
            self.own_bombs(state) + i32::from(self.wall_bomb_laid)
        } else {
            self.entry_bombs
        };
        Some(match (step.treasure, floor) {
            (_, Some(n)) if self.takes_room_bombs(location) => {
                if judged < i32::from(n) || state.treasure().is_some() {
                    TreasureRule::IfBombsBelow(u8::try_from(state.bomb_max()).unwrap_or(u8::MAX))
                } else {
                    TreasureRule::Skip
                }
            }
            (rule, _) => rule,
        })
    }

    /// The current step takes the game.yaml bombs of `location`, its room (no `treasure:`, or `{if_bombs_below: M}`):
    /// the steps the floor makes fight for them ([`GameCompletion::step_treasure`]) and the route's
    /// `treasure_wall_only` keeps BOMB off as a weapon on ([`GameCompletion::weapon_bombs_off`]).
    fn takes_room_bombs(&self, location: MapLocation) -> bool {
        self.current_step(location)
            .is_some_and(|step| matches!(step.treasure, TreasureRule::Take | TreasureRule::IfBombsBelow(_)))
            && self.map.get(location).is_some_and(|r| r.treasure.as_deref() == Some("bombs"))
    }

    /// The current step leaves `location` through one of the room's own bomb walls (game.yaml `bomb_walls`).
    fn leaves_by_bomb_wall(&self, location: MapLocation) -> bool {
        self.current_step(location)
            .is_some_and(|step| self.map.get(location).is_some_and(|r| r.bomb_walls.contains(&step.exit)))
    }

    /// The current step leaves `location`, a room of the route's `bomb_rules: {wall_first_rooms}` (round 40: 3:0x5b on
    /// `d3first`, its last pass W -> E), through one of the room's own bomb walls.
    fn wall_first_step(&self, location: MapLocation) -> bool {
        self.bomb_rules.wall_first_rooms.contains(&location) && self.leaves_by_bomb_wall(location)
    }

    /// The current step leaves `location`, a room of the route's `bomb_rules: {wall_fight_rooms}` (2.0.3.0; 1:0x53
    /// and, since 2.0.4.0, 9:0x56 on `d3first`), through one of the room's own bomb walls.
    fn wall_fight_step(&self, location: MapLocation) -> bool {
        self.bomb_rules.wall_fight_rooms.contains(&location) && self.leaves_by_bomb_wall(location)
    }

    /// The wall the current step leaves `state`'s room through, shut in `prev` (a dungeon bomb wall, or the overworld
    /// rock wall over the step's cave), as what a bomb opens, and whether it is open in `state`. None: the step
    /// leaves through nothing a bomb opens, or it was open in `prev` already.
    fn route_wall(&self, prev: &GameView, state: &GameView) -> Option<(crate::bombs::BombTarget, bool)> {
        use crate::bombs::BombTarget;
        let here = state.full_location();
        let step = self.current_step(here)?;
        match Direction::from_exit(&step.exit) {
            Some(d) if prev.bomb_walls().iter().any(|w| w.wall_direction == d) => {
                Some((BombTarget::Wall(d), !state.bomb_walls().iter().any(|w| w.wall_direction == d)))
            }
            None if step.exit == "cave" && prev.ow_bomb_secret_closed() => {
                let tile = self.map.get(here).and_then(|r| r.bomb_secret)?;
                Some((BombTarget::rock(tile), !state.ow_bomb_secret_closed()))
            }
            _ => None,
        }
    }

    /// The bomb of Link's that went down since `prev` went down at the wall the current step leaves `state`'s room
    /// through ([`GameCompletion::route_wall`]): the wall intact in `prev` and the new bomb
    /// ([`crate::bombs::new_bombs`]) in its reach. Judged by the new bomb alone: a weapon bomb laid while the wall's
    /// bomb blasts (the game takes it from the blast on, asm:Bomb_Wield) is no wall bomb. With no new bomb left to
    /// see (it went off within the step), the wall opening in the step says it was the wall's.
    fn laid_at_route_wall(&self, prev: &GameView, state: &GameView) -> bool {
        let Some((target, opened)) = self.route_wall(prev, state) else { return false };
        let mut fresh = crate::bombs::new_bombs(prev, state).peekable();
        if fresh.peek().is_none() {
            return opened;
        }
        fresh.any(|b| target.in_reach(b))
    }

    /// What the step from `prev` to `state` (the state [`GameCompletion::objectives`] last followed) did at the wall
    /// the current step leaves the room through ([`GameCompletion::route_wall`]): a bomb went down in its reach while
    /// it was shut (any bomb: Link's own, the on-demand one, the 10th kill's), and it opened. Nothing on a step that
    /// changes rooms. For the visit's record (`crate::wall_fights::WallBombStats`) and `reward.wall_bomb_kill`; the
    /// objective's own bookkeeping is [`GameCompletion::laid_at_route_wall`].
    pub fn wall_event(&self, prev: &GameView, state: &GameView) -> crate::wall_fights::WallEvent {
        if prev.full_location() != state.full_location() {
            return crate::wall_fights::WallEvent::default();
        }
        let Some((target, opened)) = self.route_wall(prev, state) else {
            return crate::wall_fights::WallEvent::default();
        };
        let bomb = crate::bombs::new_bombs(prev, state).find(|&b| target.in_reach(b));
        let age = bomb.and_then(|b| crate::bombs::bomb_age(state, b)).unwrap_or(0);
        crate::wall_fights::WallEvent { laid: bomb.is_some(), age, opened }
    }

    /// The bomb budget in force in `state`'s room (2.0.2.0, routes.yaml `bomb_rules: {bomb_budgets}`, the owner's) and
    /// the weapon bombs of Link's own laid there this visit (neither the wall's nor the 10th kill's), while he plays a
    /// route step there; the floor of a `by_need` route's is the step's reserve. None: no budget.
    pub fn bomb_budget(&self, state: &GameView) -> Option<(crate::game_map::BombBudget, u8)> {
        let here = state.full_location();
        self.current_step(here)?;
        let mut budget = *self.bomb_rules.bomb_budgets.get(&here)?;
        if self.bomb_floors.is_some() {
            budget.floor = self.bomb_reserve();
        }
        Some((budget, self.visit_weapon_bombs))
    }

    /// The owner's ordering (decisions 2026-11-24, "Dungeon 3's bombs"): on a [`GameCompletion::wall_first_step`]
    /// whose wall is still intact, the wall is bombed before the room's bombs are a target whenever taking them first
    /// would overflow the bag (Link's own bombs + the room's [`ROOM_BOMBS`] > the bag's size: 5 or more of 8; a full
    /// bag is the same case). Then the room's bombs are judged again ([`GameCompletion::step_treasure`]), so they are
    /// fought for and taken: in with 5 to 8, out with 8; in with 4 or fewer, today's order (the bombs, the wall: 4 in, 7
    /// out).
    fn wall_first(&self, state: &GameView) -> bool {
        let here = state.full_location();
        self.wall_first_step(here)
            && !self.wall_bomb_laid
            && self.own_bombs(state) + ROOM_BOMBS > state.bomb_max()
            && self.current_step(here).and_then(|s| Direction::from_exit(&s.exit)).is_some_and(|d| {
                state.bomb_walls().iter().any(|w| w.wall_direction == d)
            })
    }

    /// 2.0.3.0 (`bomb_rules: {wall_fight_rooms}`; the owner, Nov 30: "push hard north, drop the bomb to open the wall
    /// [...] and fight stalphos while waiting for the bomb to go off"; docs/experiments/wall-fights.md): on a
    /// [`GameCompletion::wall_fight_step`] whose wall is still intact and has had no bomb this visit, the wall comes
    /// before the room's fight and its treasure: the room objective is none, so the objective is the way out, the
    /// spot the wall is bombed from, where BOMB is offered (on demand with an empty bag: `env::objective::wall_is_next`).
    /// The bomb laid, the room is played in today's order while its fuse runs (asm:Bomb_StateTimes: the blast 48
    /// frames on, the wall open 80 frames on, asm:Door_Update). With no bomb of his own Link plays today's order
    /// where the step takes the room's own bombs (3:0x5b: the fight's four open the wall, nothing cheated).
    fn wall_before_fight(&self, state: &GameView) -> bool {
        let here = state.full_location();
        self.wall_fight_step(here)
            && !self.wall_fight_bomb_laid
            && (self.own_bombs(state) > 0 || !self.takes_room_bombs(here))
            && self.current_step(here).and_then(|s| Direction::from_exit(&s.exit)).is_some_and(|d| {
                state.bomb_walls().iter().any(|w| w.wall_direction == d)
            })
    }

    /// The cheated bombs in Link's bag now (the cheat ledger's outstanding grants, room's and route's), told by the
    /// env before each objective: the route's bag tests count [`GameCompletion::own_bombs`].
    pub fn set_cheated_bombs(&mut self, bombs: i32) {
        self.cheated_bombs = bombs;
    }

    /// The episode starts inside the room's play (a curriculum track's point past its first): the bag's bombs and the
    /// room's item-taken flag as Link came in (the track's first point), for the first objective's entry facts in
    /// place of the start's own (FableRules82 P2: a start past a pickup named the carriers again).
    pub fn set_start_entry(&mut self, bag_bombs: i32, item_taken: bool) {
        self.start_entry = Some((bag_bombs, item_taken));
    }

    /// The entry facts [`GameCompletion::set_start_entry`] takes, as this run holds them for Link's room: the bag's
    /// bombs (his own and the cheated ones) and the item-taken flag as he came in.
    pub fn entry_facts(&self) -> (i32, bool) {
        (self.entry_bombs + self.cheated_bombs, self.entry_item_taken)
    }

    /// Link's own bombs in `state`: the bag less the cheated bombs ([`GameCompletion::set_cheated_bombs`]).
    pub fn own_bombs(&self, state: &GameView) -> i32 {
        (state.bombs() - self.cheated_bombs).max(0)
    }

    /// The room behind the current step's game.yaml exit `exit` (a direction or `cave`).
    fn step_exit(&self, location: MapLocation, exit: &str) -> Option<MapLocation> {
        Some(self.map.get(location)?.exits.get(exit)?.destination)
    }

    /// The current step and the room it leaves toward, when it leaves through a room edge (N/S/E/W, or a maze's
    /// sequence: `exit: maze`, toward the maze's destination by the edge `MazeStep` asks for).  None off the route or
    /// when the step leaves through a cave, stairs or a triforce (the room objective handles those).
    fn edge_step(&self, location: MapLocation) -> Option<(usize, MapLocation)> {
        let step = self.current_step(location)?;
        if step.exit != MAZE_EXIT {
            Direction::from_exit(&step.exit)?;
        }
        Some((self.step?, self.step_exit(location, &step.exit)?))
    }

    /// The rooms an edge step leaves toward: its exit's room `next` plus any alternate replacing that room whose first
    /// step is entered from this room (0x77 N to 0x67, or E to 0x78, entered from W).  The entry side matters: 0x78
    /// also borders 0x68, whose step toward 0x67 (round 22, after Dungeon 1) the alternate does not replace.
    fn step_next_rooms(&self, location: MapLocation, next: MapLocation) -> BTreeSet<MapLocation> {
        let mut rooms: BTreeSet<MapLocation> = [next].into_iter().collect();
        let Some(room) = self.map.get(location) else {
            return rooms;
        };
        for alternate in &self.map.alternates {
            if alternate.replaces.contains(&next)
                && let Some(first) = alternate.with.first()
                && room.neighbors().any(|n| n == first.location())
                && Direction::from_exit(&first.entry) == Some(location.direction_to(first.location()).opposite())
            {
                rooms.insert(first.location());
            }
        }
        rooms
    }

    /// The rooms the route leaves `location` toward from its steps there that Link plays with his progress (the
    /// triforce pieces, sword, bow and raft he holds), alternates bordering this room included; empty when no step
    /// here has his progress.  An off-route objective prefers these exits: the route's exits for other progress
    /// lead away from his target (without the sword the whole route to Dungeon 2 does, and 0x4d's exit W and
    /// 0x4c's exit E, taken at different points of the route, sent him back and forth between the two forever).
    /// An alternate's steps (routes.yaml `alternates`) have the progress of the first step they replace.
    fn route_next_with_progress(&self, location: MapLocation, state: &GameView) -> BTreeSet<MapLocation> {
        let progress = StepProgress::of(state);
        let steps = &self.map.routes[&self.route];
        let mut rooms = BTreeSet::new();
        for (i, step) in steps.iter().enumerate() {
            if step.on_way(self.way)
                && step.location() == location
                && self.progress[i] == progress
                && let Some(next) = self.step_exit(location, &step.exit)
            {
                rooms.extend(self.step_next_rooms(location, next));
            }
        }
        for alternate in &self.map.alternates {
            let replaced = alternate
                .replaces
                .first()
                .and_then(|r| steps.iter().position(|s| s.location() == *r));
            if replaced.is_none_or(|i| self.progress[i] != progress) {
                continue;
            }
            for step in alternate.with.iter().filter(|s| s.location() == location) {
                rooms.extend(self.step_exit(location, &step.exit));
            }
        }
        rooms
    }

    /// The room behind the current step's `retreat` exit (routes.yaml), if Link is in its room.
    fn retreats(&self, location: MapLocation) -> BTreeSet<MapLocation> {
        self.current_step(location)
            .and_then(|step| step.retreat.as_deref())
            .and_then(|exit| self.step_exit(location, exit))
            .into_iter()
            .collect()
    }

    /// Why the route can't be finished any more (a missed `heart` waypoint: d2first needs 0x2c's heart container for
    /// the white sword's 5 hearts), else None.
    pub fn missed(&self) -> Option<&str> {
        self.missed.as_deref()
    }

    /// The facings ([`Direction::value`] bits) ARROW is kept to in `state` by the route (round 27; None: no rule,
    /// wherever the family and the game allow it): N in a room where a Gohma lives. Its eye is hit only by an arrow
    /// flying up into it (asm:Gohma_Update; walked, d6-walks.md §6: 1746 of 1746 kills from below with the eye open
    /// and Link's X − Gohma's X in [−10, +5], none otherwise), and every shot costs a rupee, so the three other
    /// facings only waste them. Which moment to shoot at is left to the model (the eye's state and Gohma's offset
    /// are observation columns; a miss costs its rupee: the lead's working answer 6, docs/decisions.md).
    ///
    /// Round 29, Ganon (9:0x42, the room whose game.yaml monster is `Ganon`): never while he is blue (hidden or
    /// shown: an arrow then is a rupee for nothing, docs/routes/d9-fights-walks.md §4.3) nor while he dies or the
    /// room is empty; while he is brown only the facing toward him from his row or column
    /// ([`ganon_arrow_facings`]: one silver arrow from there killed 20 of 20). And never on the route's last step
    /// (`exit: end`, Zelda's room, which his family plays with ARROW on: nothing there is worth a rupee).
    pub fn arrow_facings(&self, state: &GameView) -> Option<u8> {
        let here = state.full_location();
        if here.level == 0 || here.in_cave {
            return None;
        }
        if gohma(state).is_some() {
            return Some(Direction::N.value());
        }
        if is_ganons_room(&self.map, here) {
            return Some(ganon(state).map_or(0, |(g, phase)| ganon_arrow_facings(state, g, phase)));
        }
        self.current_step(here).is_some_and(|s| s.exit == END_EXIT).then_some(0)
    }

    /// SWORD and BEAMS are played on the route step Link plays in `state`'s room (routes.yaml `sword: false`, round
    /// 29: 9:0x06's old man); true off the route and on every other step.
    pub fn step_sword(&self, state: &GameView) -> bool {
        self.current_step(state.full_location()).is_none_or(|s| s.sword)
    }

    /// ARROW is played on the route step Link plays in `state`'s room (routes.yaml `arrows: false`, 2.0.2.0: 8:0x4c's
    /// Pols Voices, crossed without a kill); true off the route and on every other step.
    pub fn step_arrows(&self, state: &GameView) -> bool {
        self.current_step(state.full_location()).is_none_or(|s| s.arrows)
    }

    /// Link plays the route's last step, which ends the game (`exit: end`), in its room: the first frame of game
    /// mode `$13` is its success ([`game_ended`]).
    pub fn ends_game(&self, state: &GameView) -> bool {
        self.current_step(state.full_location()).is_some_and(|s| s.exit == END_EXIT)
    }

    /// The facings ([`Direction::value`] bits) CANDLE is kept to in `state` by the route (round 28; None: no rule,
    /// wherever the family and the game allow it: every dungeon room), after [`GameCompletion::objectives`] for
    /// `state`. On the overworld the candle is played only where a route step burns a tree: in a room with a
    /// burnable-tree secret ([`Secret::Burn`]: 0x6d's, over Dungeon 8's stairs) while the objective heads for its
    /// stairs, the tree stands, none of Link's fires burns (the red candle makes a second one after 20 frames, which
    /// only stands in his way) and a fire made here would burn it ([`GameView::burn_facings`]: W from the window E
    /// of the tree, E from the one W of it). Nowhere else: the shop tree of 0x4d is two rooms before on the same
    /// family's way.
    pub fn candle_facings(&self, state: &GameView) -> Option<u8> {
        if state.level() != 0 {
            return None;
        }
        let burns = self.last_kind == ObjectiveKind::Cave && !state.in_cave() && !state.link_fire_burning();
        Some(if burns { state.burn_facings() } else { 0 })
    }

    /// The cheated blue candle is wanted in `state` (the owner, Dec 11; routes.yaml `cheats: {blue_candle: true}`,
    /// `crate::cheats` "On demand"): the route's switch is on and a fire made here would burn the tree the objective
    /// heads for ([`GameCompletion::candle_facings`] some facing: the tree not yet burned, no fire of Link's
    /// burning, Link in one of its windows). That the blue candle's flame is used is the ledger's test
    /// (`crate::cheats::CheatLedger::on_demand`); the facings keep the cheated CANDLE to the tree.
    pub fn candle_cheat(&self, state: &GameView) -> bool {
        self.cheats.blue_candle && self.candle_facings(state).is_some_and(|facings| facings != 0)
    }

    /// The route's `cheats:` (what its records count beside every route's items: `crate::cheats::Counted`).
    pub fn cheats(&self) -> Cheats {
        self.cheats
    }

    /// The routes.yaml `grant:` of the route step Link is playing (round 32, `crate::cheats::CheatLedger::follow_route`);
    /// None off the route or on a step without one.
    pub fn step_grant(&self) -> Option<crate::cheats::ItemCounts<u8>> {
        let grant = self.map.routes.get(&self.route)?.get(self.step?)?.grant;
        crate::cheats::CheatItem::ALL.iter().any(|&item| grant[item] > 0).then_some(grant)
    }

    /// The bomb mode of the route step Link plays in `state`'s room (routes.yaml `bombs:`, round 28), instead of his
    /// family's `items: {bombs:}`; None: the family's own (no such step, or Link is not in its room).
    pub fn step_bombs(&self, state: &GameView) -> Option<&str> {
        self.current_step(state.full_location())?.bombs.as_deref()
    }

    /// The route's bomb rules (round 37, routes.yaml `bomb_rules:`) take BOMB as a weapon off in `state`'s room, after
    /// [`GameCompletion::objectives`] for `state`: it is one of the owner's rooms where a bomb only opens the way
    /// (`wall_only`), the current step takes the room's own bombs (`treasure_wall_only`, round 40: the owner, Nov 26,
    /// "we should NOT be using bombs in rooms we fight for bombs"), or (`fights_only`) a dungeon room the objective
    /// does not fight (the route only crosses it, or its fight is over: a room that stops being a fight stops offering
    /// BOMB). A room with its own bomb budget ([`GameCompletion::bomb_budget`], 2.0.2.0) is none of the first two:
    /// the owner set its bombs himself; `fights_only` still holds there, but for the key a monster carries
    /// ([`GameCompletion::carried_key_fight`], 2.0.5.1: the Burn Unit). 2.0.3.0 (`min_enemies`, the owner, Dec 4:
    /// "Only allow bomb dropping if there are 2+ enemies in the room, not 1"): in a listed room BOMB is no weapon
    /// while fewer than its count of monsters a bomb is for live (`crate::bomb_windows::bomb_worthy_enemies`: the
    /// NSU Room 4:0x31's Vires, not their Keese; the Breakfast Room 4:0x32's Like-Likes and Zols, budget or not).
    /// Where it is off the env caps the family's mode, or the step's, at `required`
    /// (`env::config::ItemsConfig::on_step`): the bomb that opens the wall the
    /// objective leaves through and the 10th damage-free kill's (arming a forced drop of four, always allowed: the
    /// owner, Nov 22; but not in a `tenth_off` room, [`GameCompletion::tenth_bomb`]), nothing else; `never` stays
    /// never.
    pub fn weapon_bombs_off(&self, state: &GameView) -> bool {
        let here = state.full_location();
        let budget = self.bomb_budget(state).is_some();
        let fights = self.last_kind == ObjectiveKind::Fight || self.carried_key_fight(state);
        (!budget && self.bomb_rules.wall_only.contains(&here))
            || (!budget && self.bomb_rules.treasure_wall_only && self.takes_room_bombs(here))
            || (self.bomb_rules.fights_only && here.level != 0 && !fights)
            || self
                .bomb_rules
                .min_enemies
                .get(&here)
                .is_some_and(|&n| crate::bomb_windows::bomb_worthy_enemies(state) < usize::from(n))
    }

    /// 2.0.5.1 (the owner, Dec 18, the Burn Unit 5:0x66: "Allow 1 bomb in burn unit if the agent has [...] 4 or more
    /// bombs [...] We want to catch gibdos with that blast"; the lead, Dec 19: "while the key rides a Gibdo that *is*
    /// the fight"): in a room with a bomb budget, the objective for `state` is the room's key (TREASURE) while a live
    /// monster carries it ([`room_item_carrier`]). Such a room is its fight to `fights_only`: the key is on a Gibdo
    /// from the moment Link enters, so the objective was the key, never FIGHT, until he touched it, and the budget's
    /// bomb came only after. Narrow by the lead's word: budget rooms only (5:0x66 is the one with a carried key on
    /// either route: 8:0x5e's key shows after the kills, the other five have no key), a key only, carried only: a key
    /// lying in the room with monsters alive (its carrier dead) stays no fight, as before.
    pub fn carried_key_fight(&self, state: &GameView) -> bool {
        let here = state.full_location();
        self.last_kind == ObjectiveKind::Treasure
            && self.bomb_budget(state).is_some()
            && self.map.get(here).is_some_and(|room| room.treasure.as_deref() == Some("key"))
            && room_item_carrier(state).is_some()
    }

    /// The 10th damage-free kill's bomb is offered in `state`'s room (`env::config::BombUse::allows`): everywhere but
    /// the route's `bomb_rules: {tenth_off}` rooms (the owner, Nov 28: 9:0x62 on `d3first`).
    pub fn tenth_bomb(&self, state: &GameView) -> bool {
        !self.bomb_rules.tenth_off.contains(&state.full_location())
    }

    /// The route's carrier targets apply in `state`'s room (round 40, `BombRules::carrier_targets`): the switch is on,
    /// Link plays a route step in a dungeon room (not a cellar) and the step does not opt out (`carriers: false`).
    /// [`GameCompletion::objectives`] then aims a crossing at the carriers as well as the exit
    /// ([`crate::bomb_windows::bomb_carriers`]) until the step's goal is met ([`GameCompletion::step_goal_met`]).
    pub fn carrier_targets(&self, state: &GameView) -> bool {
        let here = state.full_location();
        self.bomb_rules.carrier_targets
            && here.level != 0
            && !here.in_cave
            && self.current_step(here).is_some_and(|step| step.carriers)
    }

    /// The step's goal is met in `state`'s room this visit (2.0.3.0, the owner, Dec 4, 5:0x65 eastbound: "Once the
    /// bombs are grabbed from the gibdo, the ONLY reward shape should be heading to the exit"; Shape69's option 2):
    /// the room's treasure was taken since Link came in on a step that takes it (its item-taken flag, set on the
    /// pickup frame by asm:Item_TryTake, was clear on entering and is set now; a `skip` or `refuse` step's treasure
    /// taken anyway is no goal of the step: 5:0x66's key), or Link's own bombs went up in the room (the treasure, or a
    /// carrier's drop: what the carriers are named for). From then on no carrier is a target (no aim, no PBRS), on
    /// every step and route: the way out is the only target. The observation's `bomb_carrier` column still names
    /// them (its death may still drop bombs: what the column says).
    pub fn step_goal_met(&self, state: &GameView) -> bool {
        let here = state.full_location();
        let takes = self
            .current_step(here)
            .is_some_and(|s| !matches!(s.treasure, TreasureRule::Skip | TreasureRule::Refuse));
        let taken = here.level != 0 && !here.in_cave && room_flags(state.ram(), here.value) & FLAG_ITEM_TAKEN != 0;
        (takes && taken && !self.entry_item_taken) || self.own_bombs(state) > self.entry_bombs
    }

    /// The room edge (N/S/E/W) the route step Link plays in `state`'s room leaves through: the step
    /// [`GameCompletion::objectives`] picks for `state` coming from `prev` (None, or the same room: the current
    /// step), without updating anything.  None off the route, in a sub-room, for steps leaving through a cave, stairs
    /// or a triforce, and once the route is missed.  It doesn't apply `pick_step`'s pending-whirlwind rule (off the
    /// route while a whirlwind step waits, overworld only): there it may name a step's edge `objectives` won't play,
    /// which only the ledger's locked-door key reads, and no overworld edge is locked.  The cheated-items ledger asks it
    /// before the objective updates (`crate::cheats`: a route exit behind a locked door needs a key).
    pub fn route_edge_exit(&self, prev: Option<MapLocation>, state: &GameView) -> Option<Direction> {
        self.route_edge_step(prev, state).and_then(|step| Direction::from_exit(&step.exit))
    }

    /// The route step [`GameCompletion::route_edge_exit`] reads (the same pick, the same Nones but for the exit's
    /// kind): the cheated-items ledger also asks whether it takes the room's treasure (a key the step leaves never
    /// comes, `crate::cheats`).
    pub fn route_edge_step(&self, prev: Option<MapLocation>, state: &GameView) -> Option<&RouteStep> {
        let here = state.full_location();
        if self.missed.is_some() || here.in_cave {
            return None;
        }
        let step = match prev {
            Some(prev) if prev != here => route_entry(prev, here).and_then(|entry| self.route_step_at(state, entry)),
            _ => self.step,
        }?;
        let step = &self.map.routes[&self.route][step];
        (step.location() == here).then_some(step)
    }

    /// Link plays a clip-way step past the stretch's `wrap_in` exit (game.yaml: 0x55's W part, cut off by the river;
    /// round 24): a later step of the stretch, or the wrap's own step once Link stands in the part the wrap leads to
    /// (he can walk to its exit without the skips; on the dock side he can't). No walk leads back to the plain way
    /// from there (the map's room graph treats 0x55 as one room, so a re-plan would send him E into 0x55's W part
    /// and back, or leave him in the W part with an exit E he can't reach), so a switch off waits for the rejoin.
    fn past_wrap_in(&self, state: &GameView) -> bool {
        let Some(i) = self.step.or(self.last_step) else { return false };
        let steps = &self.map.routes[&self.route];
        let Some(stretch) = self.map.stretches[&self.route].iter().find(|s| s.clips.contains(&i)) else {
            return false;
        };
        let wraps = |j: usize| {
            let step = &steps[j];
            self.map.get(step.location()).and_then(|r| r.exits.get(&step.exit)).is_some_and(|e| e.wrap_in.is_some())
        };
        if stretch.clips.clone().take_while(|&j| j < i).any(wraps) {
            return true;
        }
        let step = &steps[i];
        wraps(i)
            && state.full_location() == step.location()
            && Direction::from_exit(&step.exit).is_some_and(|d| {
                state.room().wavefront(&[Target::Dir(d)], &[], &[], false).get(state.path_tile()).is_some()
            })
    }

    /// Applies a pending switch off ([`GameCompletion::set_clips_allowed`]) unless it is held where Link stands;
    /// true if it was applied.
    fn apply_off_pending(&mut self, state: &GameView) -> bool {
        if !self.off_pending || (self.clips && (stranded(state) || self.past_wrap_in(state))) {
            return false;
        }
        self.off_pending = false;
        self.apply_clips_allowed(false);
        true
    }

    /// Picks the route step Link plays in `state`'s room from his entry (a re-plan adopts the plain way's).
    fn pick_step(&mut self, state: &GameView) {
        self.repick = false;
        self.step = self.entry.clone().and_then(|entry| self.route_step_at(state, &entry));
        if self.step.is_none()
            && let Some(stretch) = self.replan
        {
            self.step = self.adopt_plain_step(state, stretch);
        }
        // A whirlwind step not played out (Link left its room holding its progress: a missed whirlwind's retreat,
        // `whirlwind_objective`) is never given up for another step, earlier or later, but the one the whirlwind sets
        // him down on (entered by `recorder`). Back in its room, from any side, it is played again (round 26: a missed
        // whirlwind comes again only after the room is entered again; 0x0b's way out and back is the Lost Hills); any
        // other room is off the route, its target the whirlwind's room (`pending_room`), so every room on the way
        // leads back. `route_step_at` picks the first step of the room and side at or after the current one, else the
        // first before it:
        // - an earlier step: d3first's missed 0x3f dock warp (step 189) went N into 0x2f's step 186, its take-any cave
        //   and out again, or S through 0x4f into 0x3f's step 185 and on to the same (CaveReentry, Dec 17: 4-16% of
        //   the games that reach it, about 480 frames a loop);
        // - a later step: the missed 0x55 dock warp (step 147) went W through 0x54 into 0x53 from E, step 155,
        //   passing over the meat (0x34's shop, step 149) and the arrows (0x44's, 152), and Dungeon 7 ended at the
        //   hungry Goriya (Inputs2051, Dec 18: 96 of 2.0.5.0's 130 games that missed it lost).
        // The same for a fight left to end the clock (`clock_retreat`).
        if let Some(last) = self.last_step
            && self.step != Some(last)
            && self.entry.as_deref() != Some(RECORDER)
            && self.unfinished(last)
            && self.holds(last, state)
        {
            self.step = (self.map.routes[&self.route][last].location() == state.full_location()).then_some(last);
        }
        if self.step.is_some() {
            self.clock_left = None;
        }
        match self.step.map(|i| self.map.routes[&self.route][i].way) {
            // A shared step: the route takes the switch's way from here (the rejoin ends a held plain way).
            Some(None) => {
                self.way = self.clips_allowed;
                self.replan = None;
            }
            Some(Some(_)) => self.replan = None,
            None => {}
        }
        self.last_step = self.step.or(self.last_step);
        self.last_route = None;
    }

    /// The objective for `state` (`prev` is the previous state of the episode, None at its start).
    pub fn objectives(&mut self, prev: Option<&GameView>, state: &GameView) -> Objective {
        let here = state.full_location();
        let entered = prev.is_some_and(|p| p.full_location() != here);
        // A switch off turned off now, or held until Link can walk to an exit (round 24), or, past a wrap into a room
        // part only the wrap reaches (0x55's river), until the stretch rejoins. On entering a room the step Link plays
        // there is picked first: the hold asks where that step is (0x54's, past the wrap; 0x4f's, the rejoin).
        if !entered {
            self.apply_off_pending(state);
        }
        if let Some(prev) = prev
            && entered
        {
            self.entry = route_entry(prev.full_location(), here).map(str::to_owned);
        }
        if entered || prev.is_none() {
            match self.start_entry.take().filter(|_| prev.is_none()) {
                Some((bombs, taken)) => {
                    self.entry_bombs = (bombs - self.cheated_bombs).max(0);
                    self.entry_item_taken = taken;
                }
                None => {
                    self.entry_bombs = self.own_bombs(state);
                    self.entry_item_taken = here.level != 0
                        && !here.in_cave
                        && room_flags(state.ram(), here.value) & FLAG_ITEM_TAKEN != 0;
                }
            }
        }
        if let Some(prev) = prev
            && entered
        {
            self.check_room_item(prev, state);
        }
        if entered || self.repick {
            self.pick_step(state);
        }
        if entered && self.apply_off_pending(state) && self.repick {
            self.pick_step(state);
        }
        if entered && self.step.is_none() {
            self.check_skipped_item(state);
        }
        self.room_bombs_taken = self.bomb_floors.is_some()
            && self.takes_room_bombs(here)
            && room_flags(state.ram(), here.value) & FLAG_ITEM_TAKEN != 0;
        // Link's own bombs that fell in the room since the last objective: the wall's (the one the step leaves
        // through: the owner's ordering, `wall_first`, ends the moment it is laid), the 10th kill's, or a weapon's
        // (what a room's bomb budget counts). An on-demand bomb is no own bomb: it never moves these.
        let own = self.own_bombs(state);
        if entered || prev.is_none() {
            self.wall_bomb_laid = false;
            self.visit_weapon_bombs = 0;
        } else if let Some(prev) = prev
            && own < self.visit_own_bombs
        {
            if self.laid_at_route_wall(prev, state) {
                self.wall_bomb_laid |= self.wall_first_step(here);
            } else if !(prev.next_kill_arms_drop() && self.tenth_bomb(prev)) {
                let fell = u8::try_from(self.visit_own_bombs - own).unwrap_or(u8::MAX);
                self.visit_weapon_bombs = self.visit_weapon_bombs.saturating_add(fell);
            }
        }
        self.visit_own_bombs = own;
        // 2.0.3.0 (`wall_fight_rooms`): a bomb laid at the wall the step leaves through, Link's own or the on-demand
        // one, ends the wall's turn for the visit ([`GameCompletion::wall_before_fight`]).
        if entered || prev.is_none() {
            self.wall_fight_bomb_laid = false;
        } else if let Some(prev) = prev
            && !self.wall_fight_bomb_laid
            && self.wall_fight_step(here)
        {
            self.wall_fight_bomb_laid = self.laid_at_route_wall(prev, state);
        }
        self.open_raft_crossings(state);
        self.check_cave_waypoint(prev, state);
        if entered && let Some(step) = self.step {
            self.check_skipped_rupees(step, state);
        }
        self.check_more_bombs_man(state);
        // Every finished waypoint goes, not one per call (a completion without a step keeps them all at first); the
        // heart and shop baselines with it, so the next waypoint (0x2f's cave after 0x2c's) is judged on its own.
        while let Some(i) = self.active_waypoint(state)
            && waypoint_done(&self.map, &self.waypoints[i], state)
        {
            self.waypoints.remove(i);
            self.heart_baseline = None;
            self.shop_baseline = None;
        }
        // Round 29: a room whose old man asks for the Triforce pieces (9:0x66) is a dead end to a Link with fewer.
        if self.missed.is_none()
            && !here.in_cave
            && let Some(pieces) = self.map.get(here).and_then(|r| r.requires_pieces)
            && state.triforce_pieces() < u32::from(pieces)
        {
            self.missed = Some(format!(
                "the old man of {here} keeps its shutters shut: {} Triforce pieces of {pieces}",
                state.triforce_pieces()
            ));
        }
        if self.missed.is_some() {
            self.last_kind = ObjectiveKind::Move;
            return self.no_objective(state);
        }
        if let Some(objective) = self.whirlwind_objective(state) {
            self.last_kind = objective.kind;
            return objective;
        }
        self.update_exits(state);
        self.update_opened_doors(state);
        let (mut kind, mut labels, mut next_rooms) = self.room_objective(state);
        if kind == ObjectiveKind::Fight
            && let Some(objective) = self.clock_retreat(state)
        {
            // Still a fight to the rules that ask (`weapon_bombs_off`, `recorder_facings`): no play is taken away.
            self.last_kind = kind;
            return objective;
        }
        if kind == ObjectiveKind::None {
            kind = ObjectiveKind::Move;
        }
        let mut pbrs: BTreeSet<Target> = labels.iter().map(|a| a.0).collect();
        let bounds = state.link_bounds();
        for item in &state.items {
            labels.extend(aims(item.take_tiles(bounds), Role::Item { slot: item.index as u8, item: item.id as u8 }));
        }
        // Round 40 (`BombRules::carrier_targets`): a dungeon room the route crosses aims at every monster whose death
        // may drop bombs now as well as at the exit (the wavefront leads to the nearest of them); the observation's
        // `bomb_carrier` is the same list until the step's goal is met (schema 12: the slot-1 Gibdo, which never
        // drops, is on it unless the room's treasure was seen on it in this visit, `state`'s watch:
        // `crate::bomb_windows::is_bomb_carrier`; a replay's TARGETS record these aims, so the video lights the same
        // monsters: `video-render`'s `highlight`). No weapon bomb is the rule's in a crossing (`fights_only`), so a
        // Vire is one only to the magic sword. Once the cycle moves on (the kill was made, with a drop or not) or
        // Link's own bombs fill the bag, none is left and the room is a plain crossing; the dropped bombs are taken as
        // under a floor (`bag_drops`, below). 2.0.3.0 (the owner, Dec 4, 5:0x65 eastbound): once the step's goal is
        // met ([`GameCompletion::step_goal_met`]: the room's treasure taken this visit, or his own bombs up in the
        // room) no carrier is a target: the exit alone. Round 43 (`carriers: fight` on the step, 3:0x5b's first
        // pass): while a carrier is named the exit is no target (no aim, no PBRS), so the kill comes before the door.
        // The exit stays a correct room (`next_rooms`): a chain that leaves with a carrier alive goes on along the
        // route, only a training episode ends there (`Objective::carriers_first`, the env's `carrier-left` ending).
        let mut carriers: Vec<Aim> = Vec::new();
        if kind == ObjectiveKind::Move && self.carrier_targets(state) && !self.step_goal_met(state) {
            for e in crate::bomb_windows::bomb_carriers(state, self.own_bombs(state), false, false) {
                carriers.extend(aims(e.link_overlap_tiles(), Role::Monster { slot: e.index, kind: e.id }));
            }
        }
        let carriers_first =
            !carriers.is_empty() && self.current_step(here).is_some_and(|step| step.carrier_fight);
        if !matches!(
            kind,
            ObjectiveKind::Fight | ObjectiveKind::Treasure | ObjectiveKind::Cave
        ) {
            let (exit_aims, rooms) = self.map_objective(state);
            if !carriers_first {
                pbrs.extend(exit_aims.iter().map(|a| a.0));
                labels.extend(exit_aims);
            }
            next_rooms.extend(rooms);
        }
        pbrs.extend(carriers.iter().map(|a| a.0));
        labels.extend(carriers);
        self.last_kind = kind;
        Objective {
            kind,
            targets: labels.iter().map(|a| a.0).collect(),
            next_rooms: next_rooms.into_iter().collect(),
            pbrs_targets: pbrs,
            retreats: self.retreats(state.full_location()),
            clips: self.clips_effective(),
            wrap_ways: self.wrap_ways && self.clips_effective(),
            treasure_refused: self
                .current_step(state.full_location())
                .is_some_and(|s| s.treasure == crate::game_map::TreasureRule::Refuse),
            drops_first: self.current_step(state.full_location()).is_some_and(|s| s.drops_first),
            bag_drops: self.bomb_rules.fills_the_bag() || self.bomb_rules.carrier_targets,
            own_bombs: self.own_bombs(state),
            bombs_ahead: i32::from(self.bombs_ahead()),
            route_exit: self.route_edge_exit(None, state),
            labels,
        }
    }

    /// No target and no correct exit (the route is missed).
    fn no_objective(&self, state: &GameView) -> Objective {
        Objective {
            kind: ObjectiveKind::Move,
            targets: BTreeSet::new(),
            next_rooms: BTreeSet::new(),
            pbrs_targets: BTreeSet::new(),
            retreats: BTreeSet::new(),
            clips: self.clips_effective(),
            wrap_ways: self.wrap_ways && self.clips_effective(),
            treasure_refused: false,
            drops_first: false,
            bag_drops: false,
            own_bombs: self.own_bombs(state),
            bombs_ahead: i32::from(self.bombs_ahead()),
            route_exit: None,
            labels: Vec::new(),
        }
    }

    /// The whirlwind step's objective (round 26), when Link plays one in his room ([`crate::whirlwind::plan`]): the
    /// landing room (the next step's) is the correct exit, the target his own tile, on the coming whirlwind's row
    /// (play while the mask offers RECORDER, then stand still; [`GameCompletion::recorder_facings`]), or on a route with
    /// `macros: {whirlwind_spots: true}` the nearest place where the recorder can be played ([`playable_spot`]). A whirlwind that
    /// came and went comes again only once the room is entered again: then the room's edges Link can walk to are
    /// retreats (no failure) and their exits the targets, and the neighbour leads back ([`GameCompletion::target`]). So
    /// it is from the moment a dock warp's whirlwind can no longer land him right (`crate::whirlwind::dock_plan`), but
    /// that he first lets it pass, on the land below the water spot.
    /// Without the level's triforce piece no whirlwind goes there: the route is `missed`.
    fn whirlwind_objective(&mut self, state: &GameView) -> Option<Objective> {
        use crate::whirlwind::Plan;
        let here = state.full_location();
        let (level, dock) = self.whirlwind_level_here(here)?;
        let landing = self.map.routes[&self.route][self.step? + 1].location();
        let mut objective = self.no_objective(state);
        let tile = |x: i32, y: i32| Position::new(x, y).tile();
        let plan = if dock { crate::whirlwind::dock_plan(state, level) } else { crate::whirlwind::plan(state, level) };
        match plan {
            Plan::Never => {
                self.missed = Some(format!("no triforce piece of level {level}: no whirlwind goes to {landing}"));
            }
            Plan::Missed => {
                let walls = state.bomb_walls().iter().fold(0u8, |mask, w| mask | w.wall_direction.value());
                let room = self.map.get(here)?;
                for exit in room.exits.values().filter(|e| Direction::from_exit(&e.direction).is_some()) {
                    let targets = self.exit_targets(state, exit.destination, walls);
                    if Self::walkable(state, &tiles_of(&targets)) {
                        objective.targets.extend(targets.iter().map(|a| a.0));
                        objective.pbrs_targets.extend(targets.iter().map(|a| a.0));
                        objective.labels.extend(targets);
                        objective.retreats.insert(exit.destination);
                    }
                }
                // A dock warp's whirlwind that can no longer land him right, still on its way to the dock: he waits on
                // the land below the water spot, off its row, until it is by; the raft's exit lies on that row.
                if dock
                    && crate::whirlwind::dock_unsafe(state)
                    && let Some((x, row)) = crate::clips::dock_spot(state.room())
                {
                    let at = Target::Tile(tile(x, row + 16));
                    objective.targets = [at].into();
                    objective.pbrs_targets.clear();
                    objective.labels = vec![(at, Role::DockWarp(tile(x, row + 16)))];
                    // Should it land him right after all, that is the route's exit.
                    objective.next_rooms.insert(landing);
                }
            }
            Plan::Wait { row } if !dock || crate::clips::on_dock_spot(state) => {
                let at = tile(state.link.position.x, row);
                objective.targets.insert(Target::Tile(at));
                objective.labels.push((Target::Tile(at), Role::Whirlwind { row: at.1 }));
                objective.next_rooms.insert(landing);
            }
            Plan::Play { .. } | Plan::Wait { .. } | Plan::Carried => {
                // The dock warp (round 36): the land below the water spot beside the dock (its G, where the clip into
                // the water starts), until Link stands in the water there (`crate::clips::dock_spot`).
                let spot = dock.then(|| crate::clips::dock_spot(state.room())).flatten();
                let at = match spot {
                    Some((x, row)) if !crate::clips::on_dock_spot(state) => tile(x, row + 16),
                    _ => match plan {
                        Plan::Play { facings, .. } if !dock && self.macros.whirlwind_spots => playable_spot(state, facings),
                        _ => state.link.tile(),
                    },
                };
                objective.targets.insert(Target::Tile(at));
                let role = if spot.is_some() { Role::DockWarp(at) } else { Role::Whirlwind { row: at.1 } };
                objective.labels.push((Target::Tile(at), role));
                objective.next_rooms.insert(landing);
            }
        }
        objective.pbrs_targets.extend(objective.targets.iter().copied());
        Some(objective)
    }

    /// The way out of a fight the clock Link holds has stranded ([`GameView::clock_strands`]; 7:0x0d, 9 of 1,900
    /// games of 2.1.0.0's network): leaving the room ends the clock and banks the kills (asm:Mode6Leave_Init), so out
    /// and in again only the monsters left are there, moving. The targets are the door Link came in by, or, where he
    /// can't walk to it, every door he can whose room a specialist plays; the rooms behind them retreats (no
    /// failure), and the neighbour leads back ([`GameCompletion::pending_room`]). Once stranded the fight stays so
    /// for the visit, bar a kill that ends it. None with no such door (shut in): the fight goes on.
    fn clock_retreat(&mut self, state: &GameView) -> Option<Objective> {
        let here = state.full_location();
        if !state.holds_clock() || self.current_step(here).is_none() {
            return None;
        }
        if self.clock_left.is_none() && !state.clock_strands() {
            return None;
        }
        let room = self.map.get(here)?;
        let mut ways: Vec<(&str, MapLocation, Vec<Aim>)> = Vec::new();
        for (name, exit) in room.exits.iter().filter(|(name, _)| Direction::from_exit(name).is_some()) {
            if self.map.get(exit.destination).is_none_or(|next| next.specialist.is_none()) {
                continue;
            }
            // No wall to bomb and no lock to spend a key on.
            let targets = self.exit_targets(state, exit.destination, 0);
            let open = state.room().wavefront(&tiles_of(&targets), &[], &[], false).get(state.path_tile()).is_some();
            if !targets.is_empty() && open {
                ways.push((name, exit.destination, targets));
            }
        }
        if let Some(back) = ways.iter().position(|(name, ..)| self.entry.as_deref() == Some(*name)) {
            ways = vec![ways.swap_remove(back)];
        }
        if ways.is_empty() {
            return None;
        }
        let mut objective = self.no_objective(state);
        for (_, destination, targets) in ways {
            objective.targets.extend(targets.iter().map(|a| a.0));
            objective.labels.extend(targets);
            objective.retreats.insert(destination);
        }
        objective.pbrs_targets.extend(objective.targets.iter().copied());
        self.clock_left = self.step;
        Some(objective)
    }

    /// The step `i` is not played out though Link may have left its room: a whirlwind missed, or a fight left to end
    /// the clock.
    fn unfinished(&self, i: usize) -> bool {
        self.map.routes[&self.route][i].exit == RECORDER || self.clock_left == Some(i)
    }

    /// Off the route after a step not played out ([`GameCompletion::unfinished`]): its room, while Link holds its
    /// progress and is in its level, outside a cave.
    fn pending_room(&self, state: &GameView) -> Option<MapLocation> {
        let last = self.last_step?;
        let room = self.map.routes[&self.route][last].location();
        (self.step.is_none()
            && state.level() == room.level
            && !state.full_location().in_cave
            && self.unfinished(last)
            && self.holds(last, state))
        .then_some(room)
    }

    fn active_waypoint(&self, state: &GameView) -> Option<usize> {
        self.waypoints.iter().position(|w| {
            w.after.iter().all(|&l| state.has_triforce(l))
                && w.before.is_none_or(|b| !state.has_triforce(b))
        })
    }

    /// An active `heart`, `rupees`, `arrows`, `food` or `sword` waypoint is missed when Link leaves its overworld room
    /// other than into the cave before the item is taken; a `heart` one also when he takes the cave's item without
    /// gaining a heart container (the potion), a purchase (round 26) when the shop's item flag is set during the
    /// visit without the ware held (another ware bought: the shield or the bombs at 0x44, the key at 0x34), a `sword`
    /// one (round 27) when Link stands in its cave with fewer heart containers than the old man asks (the cave
    /// refuses; walked, d6-walks.md §2.3: nothing is taken at 11).
    fn check_cave_waypoint(&mut self, prev: Option<&GameView>, state: &GameView) {
        if self.missed.is_some() {
            return;
        }
        let Some(i) = self.active_waypoint(state) else {
            return;
        };
        let waypoint = &self.waypoints[i];
        let what = match waypoint.kind.as_str() {
            WAYPOINT_HEART => "the heart container",
            WAYPOINT_RUPEES => "the rupees",
            WAYPOINT_ARROWS => "the arrows",
            WAYPOINT_FOOD => "the food",
            WAYPOINT_BLUE_CANDLE => "the blue candle",
            WAYPOINT_SWORD => "the sword",
            WAYPOINT_LETTER => "the letter",
            _ => return,
        };
        let heart = waypoint.kind == WAYPOINT_HEART;
        let purchase = purchase_held(&waypoint.kind, state).is_some();
        let cave = waypoint.location;
        let room = MapLocation::new(cave.level, cave.value, false);
        let here = state.full_location();
        // The heart baseline is taken on the first frame in the cave while the ware still lies there. A start inside
        // the cave after it was taken (a curriculum point past the pickup: 2.0.2.0's 0:0x2f and 0:0x47 tracks) takes
        // none and the waypoint is done: the pickup was before the episode, and a baseline taken after it (12 at 0x2f,
        // once the container lifted 11 to 12) read every exit as the other ware taken.
        let done = waypoint_done(&self.map, waypoint, state);
        if heart && here == cave && self.heart_baseline.is_none() && !done {
            self.heart_baseline = Some(state.max_health());
        }
        if purchase && here == cave && self.shop_baseline.is_none() {
            self.shop_baseline = Some(item_taken(cave, state));
        }
        if done {
            if heart && self.heart_baseline.is_some_and(|b| state.max_health() <= b) {
                self.missed = Some(format!("took the other ware in {cave}, not the heart container"));
            }
            return;
        }
        if waypoint.kind == WAYPOINT_SWORD && here == cave {
            let asked = sword_cave_hearts(&self.map, cave);
            if state.max_health() < asked {
                self.missed =
                    Some(format!("{cave} refuses the sword: {} heart containers of {asked}", state.max_health()));
                return;
            }
        }
        if purchase && self.shop_baseline == Some(false) && item_taken(cave, state) {
            self.missed = Some(format!("bought another ware in {cave}, not {what}"));
            return;
        }
        if let Some(prev) = prev
            && prev.full_location() == room
            && here != room
            && here != cave
        {
            self.missed = Some(format!("left {room} without {what}"));
        }
    }

    /// A route that enforces its items: Link leaves the room whose step takes an item lying there without it (the lead,
    /// Dec 26: "ends the game as missed, by name"). `self.step` is still that room's.
    fn check_room_item(&mut self, prev: &GameView, state: &GameView) {
        let room = prev.full_location();
        let Some(step) = self.step.filter(|&i| self.map.routes[&self.route][i].location() == room) else { return };
        let Some(after) = self.room_credits.get(step).copied().flatten() else { return };
        if self.missed.is_none() && !RouteItems::of(state).missing(&after).is_empty() {
            let item = self.map.get(room).and_then(|r| r.treasure.as_deref()).unwrap_or("item").replace('-', " ");
            self.missed = Some(format!("left {room} without the {item}"));
        }
    }

    /// A route that enforces its items: Link enters a room he would be on the route in but for an item he went past, one
    /// that lies in a room between his last step and that room's (the relay, Dec 26: out of 2:0x4e by N into 0x3e, past
    /// 0x4f's magic boomerang, 359 of 596 games). No later step matches him and nothing leads back, so the route is
    /// missed there.
    fn check_skipped_item(&mut self, state: &GameView) {
        let (Some(items), Some(last)) = (&self.items, self.last_step) else { return };
        if self.missed.is_some() {
            return;
        }
        let (here, held) = (state.full_location(), RouteItems::of(state));
        let steps = &self.map.routes[&self.route];
        let skipped = (last + 1..steps.len())
            .filter(|&later| steps[later].location() == here && self.progress[later].matches(state))
            .find_map(|later| {
                (last + 1..later).find(|&i| {
                    self.room_credits[i].is_some_and(|after| held.lacks_gain(&items[i], &after))
                })
            });
        if let Some(room) = skipped.map(|i| steps[i].location()) {
            let item = self.map.get(room).and_then(|r| r.treasure.as_deref()).unwrap_or("item").replace('-', " ");
            self.missed = Some(format!("went past {room} without the {item}"));
        }
    }

    /// A route that enforces its items: Link is on the route again past a cave whose rupees it counts on, and never took
    /// them (the relay, Dec 26: 268 of 277 games left 0:0x1e by W, past 0x0f's hundred, onto the later step of 0x1d).
    /// The steps ahead match him, for no count of rupees is part of a step, but the cave stays the waypoint: in the
    /// candle's shop he was led out, and outside it back in, to the end of the game. In the cave's own room he has not
    /// gone past it: back out of the cave without them he is led in again.
    fn check_skipped_rupees(&mut self, step: usize, state: &GameView) {
        if self.items.is_none() || self.missed.is_some() {
            return;
        }
        let steps = &self.map.routes[&self.route];
        let here = state.full_location();
        let skipped = self.waypoints.iter().find(|w| {
            w.kind == WAYPOINT_RUPEES
                && w.step < step
                && (w.location.level, w.location.value) != (here.level, here.value)
                && steps[w.step].on_way(self.way)
                && !item_taken(w.location, state)
        });
        if let Some(cave) = skipped.map(|w| w.location) {
            let room = MapLocation::new(cave.level, cave.value, false);
            self.missed = Some(format!("went past {room} without the rupees"));
        }
    }

    /// The more-bombs man sells for 100 rupees, which no cheat tops up: a Link who stands before him with fewer has
    /// missed the bag.
    fn check_more_bombs_man(&mut self, state: &GameView) {
        let price = i32::from(crate::shops::bomb_offer::PRICE);
        if self.missed.is_none() && state.purse() < price && self.bomb_upgrade(state).is_some() {
            let room = state.full_location();
            self.missed = Some(format!("the more-bombs man of {room} asks {price} rupees of {}", state.purse()));
        }
    }

    fn update_exits(&mut self, state: &GameView) {
        if state.full_location().in_cave || self.rooms.contains_key(&state.full_location()) {
            return;
        }
        let mut item = self
            .map
            .get(state.full_location())
            .and_then(|r| r.treasure.clone());
        if item.is_some()
            && state.level() > 0
            && room_flags(state.ram(), state.location()) & FLAG_ITEM_TAKEN != 0
        {
            item = None;
        }
        self.rooms.insert(state.full_location(), item);
    }

    fn update_opened_doors(&mut self, state: &GameView) {
        if state.level() == 0 {
            return;
        }
        let loc = state.full_location();
        if self.seeded_location != Some(loc) {
            self.seeded_location = Some(loc);
            self.seed_from_room_flags(state);
        }
        let Some(room) = self.map.get(loc) else {
            return;
        };
        for exit in room.exits.values() {
            if exit.locked || exit.bomb_wall {
                let key = (loc, exit.direction.clone());
                if !self.opened_doors.contains(&key)
                    && let Some(d) = Direction::from_exit(&exit.direction)
                    && if exit.locked { !state.is_door_locked(d) } else { state.is_bomb_door_open(d) }
                {
                    self.opened_doors.insert(key);
                    self.closest.get_mut().clear();
                }
            }
        }
    }

    fn seed_from_room_flags(&mut self, state: &GameView) {
        for (loc, room) in self.map.rooms() {
            if loc.level != state.level() || loc.in_cave {
                continue;
            }
            let flags = room_flags(state.ram(), loc.value);
            if room.treasure.as_deref() == Some("key")
                && flags & FLAG_ITEM_TAKEN != 0
                && self.collected_key_rooms.insert(*loc)
            {
                self.closest.get_mut().clear();
            }
            // An opened key door or bombed wall (round 24: a bomb wall the route opened is open to the path searches
            // from either side; 5:0x06 back down to the tunnel goes through 0x64's E wall, bombed from 0x65).
            for exit in room.exits.values() {
                if let Some(d) = Direction::from_exit(&exit.direction)
                    && (exit.locked || exit.bomb_wall)
                    && flags & d.value() != 0
                    && self.opened_doors.insert((*loc, exit.direction.clone()))
                {
                    self.closest.get_mut().clear();
                }
            }
        }
    }

    fn target(&self, state: &GameView) -> Option<MapLocation> {
        self.pending_room(state)
            .or_else(|| self.sword_target(state))
            .or_else(|| {
                self.active_waypoint(state)
                    .map(|i| self.waypoints[i].location)
            })
            .or_else(|| self.triforce_target(state))
            .or_else(|| self.end_target())
    }

    /// The room the route ends the game in (round 29: its `exit: end` step, 9:0x32), the target once no sword,
    /// waypoint or triforce is left: a step that leaves by stairs (9:0x20 down to the tunnel, with the silver arrow)
    /// is led by the way to it, as the steps before it were led to the waypoints.
    fn end_target(&self) -> Option<MapLocation> {
        self.map.routes[&self.route].iter().find(|s| s.on_way(self.way) && s.exit == END_EXIT).map(RouteStep::location)
    }

    fn sword_target(&self, state: &GameView) -> Option<MapLocation> {
        let sword = state.sword();
        for (current, treasure, min_health) in SWORD_UPGRADES {
            if sword == current && state.max_health() >= min_health {
                let rooms: Vec<MapLocation> = self
                    .map
                    .find_rooms_with_treasure(treasure)
                    .iter()
                    .map(|r| r.location)
                    .filter(|l| self.sword_caves.contains(l))
                    .collect();
                if !rooms.is_empty() {
                    return self.closest_room(state, &rooms);
                }
            }
            if sword <= current {
                break;
            }
        }
        None
    }

    /// The route's first triforce step not taken yet (d2first takes Dungeon 2's before Dungeon 1's), else the
    /// closest triforce left.
    fn triforce_target(&self, state: &GameView) -> Option<MapLocation> {
        let route_step = self.map.routes.get(&self.route).and_then(|steps| {
            steps
                .iter()
                .find(|s| s.on_way(self.way) && s.exit == "triforce" && !state.has_triforce(s.level))
        });
        if let Some(step) = route_step {
            return Some(step.location());
        }
        let targets: Vec<MapLocation> = self
            .map
            .find_rooms_with_treasure("triforce")
            .iter()
            .map(|r| r.location)
            .filter(|l| !state.has_triforce(l.level))
            .collect();
        if targets.is_empty() {
            None
        } else {
            self.closest_room(state, &targets)
        }
    }

    /// The tiles that enter this room's sub-room.  Overworld: the cave mouth, else the game.yaml `bomb_secret` rock
    /// wall (2x2 tiles: bombed open, the opening is the entrance), else (round 26) a [`Secret`]'s: its stairs once
    /// they show, before that the tiles Link wakes the Armos from (beside the statue, W and E: from below it costs a
    /// heart) or the pond's shore ([`pond_shore`]: the recorder drains it from anywhere out of the border band, and
    /// its stairs lie in the water, out of the path search's reach until then).  Underworld: the stairs down to the
    /// cellar (the top-left tile of each stairs square).
    fn cave_tiles(&self, state: &GameView) -> Vec<(Tile, Role)> {
        let stairs = |tiles: Vec<Tile>| tiles.into_iter().map(|t| (t, Role::Stairs(t))).collect();
        if state.level() > 0 {
            return stairs(state.room().stairs_tiles());
        }
        if let Some(tile) = state.room().cave_tile {
            return vec![(tile, Role::Cave(tile))];
        }
        let room = self.map.get(state.full_location());
        if let Some((c, r)) = room.and_then(|r| r.bomb_secret) {
            return [(c, r), (c + 1, r), (c, r + 1), (c + 1, r + 1)].map(|t| (t, Role::Cave((c, r)))).to_vec();
        }
        let Some(secret) = room.and_then(|r| r.secret) else {
            return Vec::new();
        };
        // The bracelet's rock: the spots he pushes it from until a walk reaches the stairs (they may show with the ring
        // of rocks still closed round them); while it slides neither is there, and the stairs' spot stands in.
        if let Secret::Rock(at) = secret {
            let targets: Vec<(Tile, Role)> = crate::rocks::targets(state)
                .into_iter()
                .map(|target| match target {
                    crate::rocks::RockTarget::Push(spot) => (spot.tile(), Role::Secret(at)),
                    crate::rocks::RockTarget::Stairs(tile) => (tile, Role::Stairs(tile)),
                })
                .collect();
            return if targets.is_empty() { vec![(at, Role::Secret(at))] } else { targets };
        }
        let shown = state.room().stairs_tiles();
        if !shown.is_empty() {
            return stairs(shown);
        }
        let (tiles, at) = match secret {
            Secret::Armos((c, r)) => (vec![(c - 2, r), (c + 2, r)], (c, r)),
            Secret::Recorder(tile) => (pond_shore(&state.room(), tile), tile),
            // The square under the stone: MOVE N from there pushes it (`GameView::is_secret_push_direction`).
            Secret::Push((c, r)) => (vec![(c, r + 2)], (c, r)),
            // The tree's windows (`GameView::burn_facings`): every X of the six tiles on its row burns it, facing W
            // from the three E of it, E from the three W of it; and (round 29, 0x47's tree under its strip of
            // floor) the tiles of its column two to four rows above it, facing S, where Link can stand (in 0x6d
            // that is rock). The path search takes the one Link can reach.
            Secret::Burn((c, r)) => {
                let room = state.room();
                let above = [-1, 0].into_iter().flat_map(|dc| (2..=4).map(move |dr| (c + dc, r - dr)));
                let row = [3, 4, 5, -5, -4, -3].into_iter().map(|d| (c + d, r));
                let tiles = row
                    .chain(above.filter(|&(tc, tr)| room.is_tile_walkable(tc, tr) && room.is_tile_walkable(tc + 1, tr)))
                    .collect();
                (tiles, (c, r))
            }
            Secret::Rock(_) => unreachable!("returned above"),
        };
        tiles.into_iter().map(|t| (t, Role::Secret(at))).collect()
    }

    /// With the raft, every game.yaml raft crossing counts as open for the path searches (`RoomExit::raft`).
    fn open_raft_crossings(&mut self, state: &GameView) {
        if self.rafts_open || !state.raft() {
            return;
        }
        self.rafts_open = true;
        for (loc, room) in self.map.rooms() {
            for exit in room.exits.values().filter(|e| e.raft) {
                self.opened_doors.insert((*loc, exit.direction.clone()));
            }
        }
        self.closest.get_mut().clear();
    }

    /// The ways the room's pending push block may be pushed when the objective (its next rooms `rooms`) needs it
    /// moved, else None.  A game.yaml `push_block` block gates the stairs down (walled in, as Dungeon 1's 0x22, or
    /// not there until it moves, as Dungeon 4's Breakfast Room); a `push_block_opens` block opens a shutter the
    /// objective leaves through (Dungeon 4's 0x12), pushed any way.
    fn push_wanted(&self, state: &GameView, rooms: &BTreeSet<MapLocation>) -> Option<&[Direction]> {
        let loc = state.full_location();
        let room = self.map.get(loc)?;
        if !state.push_block_pending() {
            return None;
        }
        if !room.push_block.is_empty() && rooms.iter().any(|next| next.in_cave != loc.in_cave) {
            // With clips a skip may reach the stairs without the push (level 1 room $22: the block clip under the
            // east block into the diamond).
            if self.clips_effective() {
                let stairs: Vec<Target> = state.room().stairs_tiles().into_iter().map(Target::Tile).collect();
                let wavefront = state.room().wavefront(&stairs, &[], &[], true);
                if !stairs.is_empty() && wavefront.get(state.path_tile()).is_some() {
                    return None;
                }
            }
            return Some(&room.push_block);
        }
        let shutter = room.push_block_opens?;
        (state.is_door_barred(shutter) && rooms.iter().any(|next| loc.direction_to(*next) == shutter))
            .then_some(&PUSH_DIRECTIONS[..])
    }

    /// While the objective needs the room's push block moved ([`GameCompletion::push_wanted`]), the targets are the
    /// tiles Link pushes it from (Link's top-left tile; pushing N he stands half inside the block's lower row, as
    /// the game lets him, pushing S on top of it, E and W beside it) instead of the stairs or the shut door.  The
    /// push itself needs 16 frames of pressing, and a room without living monsters.  All the ways the block may be
    /// pushed are targets, so the nearest leads; with [`GameCompletion::set_push_trip`] only the shortest trip's.
    fn push_block_targets(&self, state: &GameView, objective: MapObjective) -> MapObjective {
        let (targets, rooms) = objective;
        let Some(directions) = self.push_wanted(state, &rooms) else {
            return (targets, rooms);
        };
        let block = state.push_block_tiles();
        let (col, row) = (
            block.iter().map(|t| t.0).min().unwrap_or(0),
            block.iter().map(|t| t.1).min().unwrap_or(0),
        );
        let out: Vec<Aim> = directions
            .iter()
            .map(|&direction| {
                let at = match direction {
                    Direction::N => (col, row + 1),
                    Direction::S => (col, row - 2),
                    Direction::E => (col - 2, row),
                    _ => (col + 2, row),
                };
                (Target::Tile(at), Role::PushBlock { tile: (col, row), direction })
            })
            .collect();
        let out = if self.push_trip { self.shortest_push(state, &rooms, out) } else { out };
        (out, rooms)
    }

    /// The `pushes` ([`GameCompletion::push_block_targets`]) whose whole trip is shortest from where Link stands: the
    /// walk to the spot, the press, and the walk from there to the stairs or the shutter with the block where that push
    /// leaves it, at least as long as it slides. 9:0x10 (RoomSearch, Dec 26): pushed E from inside, the nearest spot,
    /// the block shuts the corridor to the stairs and Link walks round the room, 324 frames; pushed W from the corridor
    /// he is on them in 51. All of `pushes` while a monster lives (nothing can be pushed yet) or where no trip is found.
    fn shortest_push(&self, state: &GameView, rooms: &BTreeSet<MapLocation>, pushes: Vec<Aim>) -> Vec<Aim> {
        let loc = state.full_location();
        if state.peek(ROOM_ALL_DEAD) == 0 {
            return pushes;
        }
        let clips = self.clips_effective();
        let locked = crate::locks::unlockable_doors(state);
        let down = rooms.iter().any(|next| next.in_cave != loc.in_cave);
        let shutter = self.map.get(loc).and_then(|r| r.push_block_opens).filter(|_| !down);
        let trip = |&(spot, role): &Aim| -> Option<i32> {
            let (Target::Tile(tile), Role::PushBlock { direction, .. }) = (spot, role) else { return None };
            let to_block = state.room().wavefront(&[spot], &[], &locked, clips).get(state.path_tile())?;
            let after = state.room_after_push(direction)?;
            let mut open = locked.clone();
            let goals: Vec<Target> = if let Some(door) = shutter {
                open.push(door);
                vec![Target::Dir(door)]
            } else if decode_room_state(state.ram()).secret_trigger == SecretTrigger::BlockStairs {
                vec![Target::Tile(PUSHED_STAIRS)]
            } else {
                after.stairs_tiles().into_iter().map(Target::Tile).collect()
            };
            let on = after.wavefront(&goals, &[], &open, clips).get(tile)?;
            Some(to_block + PUSH_PRESS + on.max(PUSH_SLIDE))
        };
        let trips: Vec<Option<i32>> = pushes.iter().map(trip).collect();
        let Some(best) = trips.iter().flatten().min().copied() else { return pushes };
        pushes.into_iter().zip(trips).filter(|(_, t)| *t == Some(best)).map(|(push, _)| push).collect()
    }

    fn closest_room(&self, state: &GameView, targets: &[MapLocation]) -> Option<MapLocation> {
        let key: ClosestKey = (state.full_location(), crate::locks::search_keys(state), targets.to_vec());
        if let Some((_, best)) = self.closest.borrow().iter().find(|(k, _)| *k == key) {
            return *best;
        }
        let mut best = None;
        let mut best_cost = usize::MAX;
        for &target in targets {
            let route = self.map.find_route(
                key.0,
                target,
                key.1,
                &self.collected_key_rooms,
                &self.opened_doors,
            );
            if let Some(route) = route
                && !route.is_empty()
                && route.len() < best_cost
            {
                best_cost = route.len();
                best = Some(target);
            }
        }
        let mut cache = self.closest.borrow_mut();
        if cache.len() == CLOSEST_CACHE {
            cache.clear();
        }
        cache.push((key, best));
        best
    }

    fn should_collect_treasure(&self, state: &GameView) -> bool {
        self.target(state)
            .is_some_and(|t| state.full_location() == t)
    }

    /// The overworld room's own item while it lies there untaken and the step's `treasure:` rule wants it (round 24;
    /// default take, as in a dungeon): 0x5f's heart container, the only one the game makes
    /// (asm:Room_SetUpItemAndPushBlock), taken on both ways of the leg. The room's item flag says it is gone; the item
    /// appears a few frames into play (mode 5's entry tasks), so until then the game.yaml `treasure_tile` stands in.
    /// An item under the room's secret Armos (0x24's power bracelet, the 100% route's: [`Secret::Armos`] on a room
    /// with a treasure) is not there until Link wakes the statue: until then the tiles he wakes it from, beside it W
    /// and E, as for an Armos over a cave's stairs ([`GameCompletion::cave_tiles`]).
    fn overworld_treasure(&self, state: &GameView) -> Option<Vec<Aim>> {
        let loc = state.full_location();
        let room = self.map.get(loc)?;
        room.treasure.as_ref()?;
        if state.ram()[ROOM_FLAGS_OW as usize + (loc.value & 0x7F) as usize] & FLAG_ITEM_TAKEN != 0 {
            return None;
        }
        if !self.step_treasure(loc, state).is_none_or(|rule| rule.wants(self.own_bombs(state))) {
            return None;
        }
        let role = Role::Treasure { item: treasure_index(room.treasure.as_deref()) };
        if let Some(item) = state.treasure() {
            return Some(aims(item.take_tiles(state.link_bounds()), role).collect());
        }
        if let Some(tile) = room.treasure_tile {
            return Some(vec![(Target::Tile(tile), role)]);
        }
        match room.secret {
            Some(Secret::Armos((c, r))) => {
                Some([(c - 2, r), (c + 2, r)].map(|side| (Target::Tile(side), Role::Secret((c, r)))).to_vec())
            }
            _ => None,
        }
    }

    fn room_objective(&mut self, state: &GameView) -> (ObjectiveKind, Vec<Aim>, Vec<MapLocation>) {
        if state.full_location().in_cave {
            return self.subroom_objective(state);
        }
        if state.level() > 0 {
            return self.dungeon_room_objective(state);
        }
        if let Some(tiles) = self.overworld_treasure(state) {
            return (ObjectiveKind::Treasure, tiles, Vec::new());
        }
        let cave_tiles = self.cave_tiles(state);
        let here = state.full_location();
        let cave_exit = self.map.get(here).and_then(|r| r.exits.get("cave"));
        if !cave_tiles.is_empty()
            && let Some(exit) = cave_exit
        {
            let dest = exit.destination;
            // The route step Link plays here leaves through the cave (round 24: 0x0b into Dungeon 5 on a route
            // with no later triforce step), or this cave is the target, or a level entrance into the target's level
            // (an overworld cave never leads to another overworld cave: d2first's white-sword target must not pull
            // Link into 0x2c's).
            let step_cave = self.current_step(here).is_some_and(|step| step.exit == "cave");
            let target = self.target(state);
            let wanted = step_cave
                || target.is_some_and(|t| dest == t || (dest.level != state.level() && dest.level == t.level));
            if wanted {
                let next = if dest.level != state.level() { dest } else { MapLocation::new(state.level(), state.location(), true) };
                let tiles = cave_tiles.into_iter().map(|(t, role)| (Target::Tile(t), role)).collect();
                return (ObjectiveKind::Cave, tiles, vec![next]);
            }
        }
        (ObjectiveKind::None, Vec::new(), Vec::new())
    }

    /// In a cave or a cellar: its treasure while the route wants it here, then the way out.
    fn subroom_objective(&self, state: &GameView) -> (ObjectiveKind, Vec<Aim>, Vec<MapLocation>) {
        if self.should_collect_treasure(state) {
            let room = self.map.get(state.full_location());
            let role = Role::Treasure { item: treasure_index(room.and_then(|r| r.treasure.as_deref())) };
            if let Some(treasure) = state.treasure() {
                return (ObjectiveKind::Treasure, aims(treasure.take_tiles(state.link_bounds()), role).collect(), Vec::new());
            }
            let tile = room.and_then(|r| r.treasure_tile).unwrap_or(CAVE_TREASURE_TILE);
            if state.in_cellar() {
                return (ObjectiveKind::Treasure, vec![(Target::Tile(tile), role)], Vec::new());
            }
            // A cave's ware, in the column its tile names (game.yaml `treasure_tile`): the tiles Link takes it from
            // (round 40: its X exactly, its Y within 5 of $98).
            let ware = Position::new(tile.0 * 8, 0x98);
            let tiles = crate::game::take_tiles(ware, crate::game::Take::Ware, state.link_bounds());
            return (ObjectiveKind::Treasure, aims(tiles, role).collect(), Vec::new());
        }
        let (targets, rooms) = self.subroom_exit(state);
        (ObjectiveKind::Move, targets, rooms.into_iter().collect())
    }

    /// The way out of a sub-room: a cave's S edge to its overworld room, a cellar's ladder (N, the top row) to the
    /// room its game.yaml exit names.  A tunnel cellar has two ladders, game.yaml exits `W` (Link's X < $80: the room
    /// in attribute A) and `E` (attribute B; asm:Warp_CheckSubroomExit): on a route step only the step's own ladder
    /// is the way out (Dungeon 5's 0x07, between 0x64 and 0x06); off the route either.  The shortcut cave on a step
    /// that takes one of its three stairs: those stairs (`crate::rocks::SHORTCUT_EXITS`).
    fn subroom_exit(&self, state: &GameView) -> MapObjective {
        let loc = state.full_location();
        if let Some(step) = self.current_step(loc)
            && loc.level == 0
            && state.mode() == crate::rocks::MODE_SHORTCUT
            && let Some(stairs) = crate::rocks::shortcut_exit_tile(&step.exit)
            && let Some(next) = self.step_exit(loc, &step.exit)
        {
            return (vec![(Target::Tile(stairs), Role::Stairs(stairs))], [next].into_iter().collect());
        }
        if !state.in_cellar() {
            let rooms = [MapLocation::new(loc.level, loc.value, false)].into_iter().collect();
            let exits = state.room().exits.get(Direction::S).unwrap_or_default();
            return (aims(exits.to_vec(), Role::Exit(Direction::S)).collect(), rooms);
        }
        let Some(room) = self.map.get(loc) else {
            return (Vec::new(), BTreeSet::new());
        };
        let ladder = self.current_step(loc).and_then(|s| Some((s.exit.as_str(), room.exits.get(&s.exit)?.destination)));
        let (half, rooms): (Option<bool>, BTreeSet<MapLocation>) = match ladder {
            Some(("E", next)) => (Some(true), [next].into_iter().collect()),
            Some(("W", next)) => (Some(false), [next].into_iter().collect()),
            Some((_, next)) => (None, [next].into_iter().collect()),
            None => (None, room.neighbors().collect()),
        };
        let exits = state.room().exits.get(Direction::N).unwrap_or_default();
        let tiles = exits.iter().filter(|t| half.is_none_or(|east| (t.0 >= CELLAR_EAST_COLUMN) == east));
        (tiles.map(|&t| (Target::Tile(t), Role::Exit(Direction::N))).collect(), rooms)
    }

    /// The objective of the route's last step (`exit: end`, round 29: 9:0x32) while Link plays it: the tiles in
    /// front of Zelda ([`zelda_tiles`]), where the game ends; no next room. None on any other step.
    fn end_objective(&self, state: &GameView) -> Option<(ObjectiveKind, Vec<Aim>, Vec<MapLocation>)> {
        self.ends_game(state).then(|| (ObjectiveKind::Move, aims(zelda_tiles(state), Role::Zelda).collect(), Vec::new()))
    }

    /// The more-bombs man's offer while the step Link plays here buys it (`waypoint: bomb-upgrade`) and the room's
    /// item flag says it is not bought yet: the tiles the game sells from ([`BOMB_OFFER`], taken as a cave's ware).
    fn bomb_upgrade(&self, state: &GameView) -> Option<Vec<Aim>> {
        let loc = state.full_location();
        let step = self.current_step(loc)?;
        let bought = room_flags(state.ram(), loc.value) & FLAG_ITEM_TAKEN != 0;
        if step.waypoint.as_deref() != Some(WAYPOINT_BOMB_UPGRADE) || bought {
            return None;
        }
        let offer = Position::new(BOMB_OFFER.0, BOMB_OFFER.1);
        let tiles = crate::game::take_tiles(offer, crate::game::Take::Ware, state.link_bounds());
        Some(aims(tiles, Role::Treasure { item: treasure_index(None) }).collect())
    }

    fn dungeon_room_objective(&mut self, state: &GameView) -> (ObjectiveKind, Vec<Aim>, Vec<MapLocation>) {
        if let Some(objective) = self.end_objective(state) {
            return objective;
        }
        let loc = state.full_location();
        let Some(mut item) = self.rooms.get(&loc).cloned() else {
            return (ObjectiveKind::None, Vec::new(), Vec::new());
        };
        // The room's item-taken flag (set on the pickup frame, asm:Item_TryTake) says the treasure is gone,
        // whichever room the previous state was in and whether or not its pickup was seen.
        if item.is_some() && room_flags(state.ram(), loc.value) & FLAG_ITEM_TAKEN != 0 {
            if item.as_deref() == Some("key") && self.collected_key_rooms.insert(loc) {
                self.closest.get_mut().clear();
            }
            item = None;
        }
        if item.as_deref() == Some("key") && self.collected_key_rooms.contains(&loc) {
            item = None;
        }
        // The step's `treasure:` rule (routes.yaml; round 37: the route's floor for a room's bombs, judged on entering
        // and held for the visit), read against Link's own bombs now: 0x5b's bombs stop mattering once he holds 4.
        // Round 40 (the owner's ordering): where taking the room's bombs first would overflow the bag, the wall the step
        // leaves through comes first and the bombs are no target (no treasure, no fight for them) until it is bombed.
        let rule = self.step_treasure(loc, state);
        // On the way back to a fight left to end the clock no room's treasure is wanted.
        let back = self.clock_left.is_some() && self.pending_room(state).is_some();
        let wanted = !back && !self.wall_first(state) && rule.is_none_or(|r| r.wants(self.own_bombs(state)));
        let clear = rule == Some(TreasureRule::Clear);
        let mut kind = ObjectiveKind::None;
        let mut tiles = Vec::new();
        // 2.0.3.0 (`wall_fight_rooms`, 1:0x53 and 9:0x56 on `d3first`): the wall the step leaves through comes before
        // the room's fight and its treasure; the objective is then the way out, the spot the wall is bombed from.
        if self.wall_before_fight(state) {
            self.rooms.insert(loc, item);
            return (kind, tiles, Vec::new());
        }
        // The more-bombs man of a `waypoint: bomb-upgrade` step: his offer is the objective until it is bought.
        if let Some(offer) = self.bomb_upgrade(state) {
            self.rooms.insert(loc, item);
            return (ObjectiveKind::Treasure, offer, Vec::new());
        }
        // A treasure lying in the room is the target when the step takes it.  One the step leaves (`treasure: skip`
        // on a key in the open, a map, a compass) is no reason not to fight: the room's other reasons stand (9:0x61
        // on d3first's plain way, 2.0.3.0: its key is skipped since 2.0.2.0 and lies there from the start, while the
        // block to the stairs moves only once the Patra is dead; the objective sent Link to push it with the Patra
        // alive, for ever).
        let lying = state.treasure();
        let hidden = lying.is_none();
        let taken = lying.filter(|_| wanted && !matches!(item.as_deref(), Some("map") | Some("compass")));
        if let Some(treasure) = taken {
            kind = ObjectiveKind::Treasure;
            let role = Role::Treasure { item: treasure_index(item.as_deref()) };
            tiles.extend(aims(treasure.take_tiles(state.link_bounds()), role));
        } else if !state.enemies.is_empty()
            && ((hidden && wanted && item.is_some())
                || clear
                || self.shutter_requires_combat(state)
                || self.push_requires_combat(state))
        {
            kind = ObjectiveKind::Fight;
            let monster = |e: &crate::game::Enemy| Role::Monster { slot: e.index, kind: e.id };
            let enemy_tiles: Vec<Aim> = if let Some(tile) = gohma_stand(state) {
                vec![(Target::Tile(tile), Role::Stand(tile))]
            } else if let Some((g, phase)) = ganon(state) {
                // Round 29: where his phase says (hidden: the square a stab reaches him from; shown: where he
                // jumps to; brown: his row and column, for the arrow); dying, the square his ashes leave the
                // Triforce of Power on.
                if phase == GanonPhase::Dying {
                    kind = ObjectiveKind::Treasure;
                }
                aims(ganon_tiles(state, g, phase), monster(g)).collect()
            } else if state.has_active_enemies() {
                // A Patra's body takes no hit while a child lives (round 29): the children first.
                let children = patra_children(state);
                let fighting = |e: &&crate::game::Enemy| !(children && is_patra(e.id));
                // 2.0.4.0 (W6, `set_keep_fairy`): while the next kill is the streak's 16th, a monster that never
                // drops would throw the fairy away; it is no target while another one can make the 16th.
                let drops = |e: &&crate::game::Enemy| !crate::drops::no_drop_type(e.id);
                let spare = self.keep_fairy
                    && state.kill_streak() == 15
                    && state.active_enemies().filter(fighting).any(|e| drops(&e));
                state
                    .active_enemies()
                    .filter(fighting)
                    .filter(|e| !spare || drops(e))
                    .flat_map(|e| aims(e.link_overlap_tiles(), monster(e)))
                    .collect()
            } else if state.enemies.iter().all(|e| e.id == enemy::WALLMASTER) {
                // Every Wallmaster is in its wall (round 26, 7:0x0d): one comes out only while Link stands against
                // a wall (asm:Wallmaster_Update@CheckLinkAtWall), and a hidden one's position is the spawn spot the
                // game never uses, in the middle of the room.  The targets are the spots that bring one out.
                aims(crate::object_rules::wallmaster_lure_tiles(), Role::Lure).collect()
            } else {
                state.enemies.iter().flat_map(|e| aims(e.link_overlap_tiles(), monster(e))).collect()
            };
            if enemy_tiles.is_empty() {
                item = None;
            }
            tiles.extend(enemy_tiles);
        }
        self.rooms.insert(loc, item);
        (kind, tiles, Vec::new())
    }

    fn shutter_requires_combat(&mut self, state: &GameView) -> bool {
        let (_, next_rooms) = self.map_objective(state);
        if next_rooms.is_empty() {
            return false;
        }
        for room in &next_rooms {
            if room.level != state.level() || room.in_cave != state.full_location().in_cave {
                return false;
            }
            let d = state.full_location().direction_to(*room);
            if d == Direction::None || !state.is_door_barred(d) {
                return false;
            }
        }
        let decoded = decode_room_state(state.ram());
        decoded.enemies_remaining > 0 && COMBAT_SHUTTER_TRIGGERS.contains(&decoded.secret_trigger)
    }

    /// The objective needs the room's block pushed, and it won't move while a monster lives (asm:IsRoomAllDead).
    fn push_requires_combat(&mut self, state: &GameView) -> bool {
        if state.peek(ROOM_ALL_DEAD) != 0 {
            return false;
        }
        let (_, next_rooms) = self.map_objective(state);
        self.push_wanted(state, &next_rooms).is_some()
    }

    fn map_objective(&mut self, state: &GameView) -> MapObjective {
        let loc = state.full_location();
        if loc.in_cave {
            return self.subroom_exit(state);
        }
        let edge_step = self.edge_step(loc);
        let key = match (edge_step, self.replan) {
            (Some((step, next)), _) => RouteKey::Step(loc, step, next),
            (None, Some(stretch)) => RouteKey::Replan(loc, stretch),
            (None, None) => {
                let Some(target) = self.target(state) else {
                    return (Vec::new(), BTreeSet::new());
                };
                if loc == target {
                    return (Vec::new(), BTreeSet::new());
                }
                RouteKey::Target(
                    loc,
                    target,
                    crate::locks::search_keys(state),
                    self.collected_key_rooms.clone(),
                    self.opened_doors.clone(),
                    StepProgress::of(state),
                )
            }
        };
        // Intact bomb walls change the exit targets (below) when they open, and stairs a pushed block reveals are
        // a new target; the cache key holds both.
        let walls = state
            .bomb_walls()
            .iter()
            .fold(0u8, |mask, w| mask | w.wall_direction.value());
        let stairs = if state.level() > 0 && !state.room().stairs_tiles().is_empty() { 0x10 } else { 0 };
        let shape = walls | stairs;
        // A maze's next direction depends on MazeStep, which the cache key doesn't hold.
        if self.map.maze(loc).is_none()
            && let Some((last, last_walls, result)) = &self.last_route
            && *last == key
            && *last_walls == shape
        {
            return self.push_block_targets(state, result.clone());
        }
        let next_rooms = match &key {
            RouteKey::Step(_, _, next) => self.step_next_rooms(loc, *next),
            RouteKey::Replan(_, stretch) => {
                let rooms = self.replan_next_rooms(state, *stretch, walls);
                if rooms.is_empty() {
                    // No exit he can walk to leads back to the plain way: the objective of any off-route room.
                    self.replan = None;
                    return self.map_objective(state);
                }
                rooms
            }
            RouteKey::Target(_, target, keys, collected, opened, _) => {
                let mut next_rooms = self.map.find_next_rooms(loc, *target, *keys, collected, opened);
                if next_rooms.is_empty() {
                    self.last_route = Some((key, shape, (Vec::new(), BTreeSet::new())));
                    return (Vec::new(), BTreeSet::new());
                }
                // On the way back to a step not played out (`pending_room`) the route's own exits are no guide:
                // its steps with Link's progress here are the ones after the whirlwind, which lead away from it
                // (Inputs2051, Dec 18: out of a missed 0x55 dock warp 0x54's step 154 and 0x53's 155 sent Link W, on
                // past the meat and the arrows, instead of E back to 0x55).
                let route_next = if self.pending_room(state).is_some() {
                    BTreeSet::new()
                } else {
                    self.route_next_with_progress(loc, state)
                };
                if !route_next.is_empty() {
                    let both: BTreeSet<MapLocation> =
                        next_rooms.intersection(&route_next).copied().collect();
                    let candidates = if both.is_empty() { route_next } else { both };
                    next_rooms = self.map.route_first(loc, &candidates, &self.route, self.way);
                }
                next_rooms
            }
        };
        let mut targets = Vec::new();
        for next in &next_rooms {
            targets.extend(self.exit_targets(state, *next, walls));
        }
        let result = (targets, next_rooms);
        self.last_route = Some((key, shape, result.clone()));
        self.push_block_targets(state, result)
    }

    /// Where Link leaves his room for the neighbouring room `next`: the exit's tiles within game.yaml's `span`, a
    /// raft crossing's dock, the spot to bomb an intact bomb wall from (`walls`: the intact walls' direction bits),
    /// the cave tiles for a sub-room or level below, else the direction itself.
    fn exit_targets(&self, state: &GameView, next: MapLocation, walls: u8) -> Vec<Aim> {
        let loc = state.full_location();
        let d = self.map.exit_direction(loc, next, state.peek(MAZE_STEP));
        if d == Direction::None {
            if next.in_cave != loc.in_cave {
                return self.cave_tiles(state).into_iter().map(|(t, role)| (Target::Tile(t), role)).collect();
            }
            return Vec::new();
        }
        // A raft crossing from a dock: stand on the dock (asm:Dock_Update sails from there).
        let dock = self
            .map
            .get(loc)
            .and_then(|r| r.exits.get(d.name()))
            .filter(|exit| exit.raft)
            .and_then(|exit| exit.dock);
        if let Some(dock) = dock {
            return vec![(Target::Tile(dock), Role::Dock { tile: dock, direction: d })];
        }
        let room = state.room();
        // Left over the status bar (game.yaml exit `hud`): the band's edge, not the play area's.
        if self.map.get(loc).and_then(|r| r.exits.get(d.name())).is_some_and(|exit| exit.hud) {
            return aims(crate::room::band_exit_starts(d), Role::Exit(d)).collect();
        }
        match room.exits.get(d) {
            Some(tiles) => aims(tiles_in_span(tiles, exit_span(&self.map, loc, d), d), Role::Exit(d)).collect(),
            // An intact game.yaml bomb wall (Dungeon 3's 0x4c E into Manhandla's room): where to bomb it from.
            None if walls & d.value() != 0 => {
                let spot = bomb_spot(&room, d);
                vec![(Target::Tile(spot), Role::BombWall { tile: spot, direction: d })]
            }
            None => vec![(Target::Dir(d), Role::Exit(d))],
        }
    }

    /// Link can walk from where he stands to `targets` without a skip (locked doors count as open while he can open
    /// them in a dungeon, a key or the magic key, as for the PBRS wavefront).
    fn walkable(state: &GameView, targets: &[Target]) -> bool {
        let locked: Vec<Direction> = if crate::locks::locked_doors_open(state) { PUSH_DIRECTIONS.to_vec() } else { Vec::new() };
        !targets.is_empty() && state.room().wavefront(targets, &[], &locked, false).get(state.path_tile()).is_some()
    }

    /// The plain-way step of `stretch` in Link's room whose exit he can walk to, if any (re-planning: he entered the
    /// room from another side than the step's, or the switch turned off in it).
    fn adopt_plain_step(&self, state: &GameView, stretch: usize) -> Option<usize> {
        let here = state.full_location();
        let walls = state.bomb_walls().iter().fold(0u8, |mask, w| mask | w.wall_direction.value());
        let steps = &self.map.routes[&self.route];
        self.map.stretches[&self.route][stretch].plain.clone().find(|&i| {
            let step = &steps[i];
            step.location() == here
                && self.holds(i, state)
                && self
                    .step_exit(here, &step.exit)
                    .is_some_and(|next| Self::walkable(state, &tiles_of(&self.exit_targets(state, next, walls))))
        })
    }

    /// Re-planning toward the plain way of `stretch` (round 22): of the room's exits Link can walk to without a skip,
    /// the ones whose room is nearest (by the key-aware map path) to a room of the stretch's plain way or its rejoin.
    /// Empty when he can walk to none.
    fn replan_next_rooms(&self, state: &GameView, stretch: usize, walls: u8) -> BTreeSet<MapLocation> {
        let here = state.full_location();
        let steps = &self.map.routes[&self.route];
        let s = &self.map.stretches[&self.route][stretch];
        let goals: BTreeSet<MapLocation> = s.plain.clone().chain([s.rejoin]).map(|i| steps[i].location()).collect();
        let Some(room) = self.map.get(here) else {
            return BTreeSet::new();
        };
        let mut best: (usize, BTreeSet<MapLocation>) = (usize::MAX, BTreeSet::new());
        for (name, exit) in &room.exits {
            if Direction::from_exit(name).is_none() || !Self::walkable(state, &tiles_of(&self.exit_targets(state, exit.destination, walls))) {
                continue;
            }
            let distance = goals
                .iter()
                .filter_map(|&goal| {
                    let route = self.map.find_route(
                        exit.destination,
                        goal,
                        crate::locks::search_keys(state),
                        &self.collected_key_rooms,
                        &self.opened_doors,
                    )?;
                    Some(route.len())
                })
                .min();
            match distance {
                Some(d) if d < best.0 => best = (d, [exit.destination].into_iter().collect()),
                Some(d) if d == best.0 => {
                    best.1.insert(exit.destination);
                }
                _ => {}
            }
        }
        best.1
    }
}

/// `SecretColorCycle` ($51A): the pond's colour cycle, 0 while idle (asm:FluteSecret_Update).
const SECRET_COLOR_CYCLE: u16 = 0x51A;

/// The pond whose stairs lie on `tile` is full in `state`: its colour cycle idle and no stairs drawn there. It fills
/// again on every visit, whatever room flag `$80` says (Walks26's walk, Nov 16), so a play is wanted each visit the
/// route goes down its stairs.
pub fn pond_full(state: &GameView, tile: Tile) -> bool {
    state.peek(SECRET_COLOR_CYCLE) == 0 && !state.room().stairs_tiles().contains(&tile)
}

/// The pond's shore (round 26, the objective while its stairs don't show): the walkable tiles beside the water that
/// holds `tile` (the stairs' tile; the unwalkable tiles 4-connected to it). The recorder plays from anywhere out of
/// the border band, so Link heads for the pond, and once it drains he stands beside its stairs.
pub fn pond_shore(room: &crate::room::Room, tile: Tile) -> Vec<Tile> {
    use crate::room::{COLS, ROWS};
    let inside = |(c, r): Tile| (0..COLS).contains(&c) && (0..ROWS).contains(&r);
    let mut water = BTreeSet::from([tile]);
    let mut queue = vec![tile];
    let mut shore = BTreeSet::new();
    while let Some((c, r)) = queue.pop() {
        for next in [(c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1)] {
            if !inside(next) || water.contains(&next) {
                continue;
            }
            if room.is_tile_walkable(next.0, next.1) {
                shore.insert(next);
            } else {
                water.insert(next);
                queue.push(next);
            }
        }
    }
    shore.into_iter().collect()
}

/// Link stands where only a skip leads on (round 24): in an overworld room, no exit (an edge or the cave mouth) he can
/// walk to, and one he can reach with the room's skips. 0x5f's water after 0x60's wrap exit until the ladder clip's
/// platform: without the clip the only move is E, back into 0x60 inside its wall (mechanics.md "Room `$60` to `$5F`
/// without the ladder is a softlock"; with it, the same loop). The run-time switch off waits there
/// ([`GameCompletion::set_clips_allowed`]).
pub fn stranded(state: &GameView) -> bool {
    let here = state.full_location();
    if here.level != 0 || here.in_cave {
        return false;
    }
    let room = state.room();
    let mut targets: Vec<Target> = room.exits.directions().map(Target::Dir).collect();
    targets.extend(room.cave_tile.map(Target::Tile));
    let tile = state.path_tile();
    room.wavefront(&targets, &[], &[], false).get(tile).is_none()
        && room.wavefront(&targets, &[], &[], true).get(tile).is_some()
}

/// game.yaml `span` of `location`'s exit in `direction`.
pub fn exit_span(map: &GameMap, location: MapLocation, direction: Direction) -> Option<(i32, i32)> {
    map.get(location)?.exits.get(direction.name())?.span
}

/// Where Link stands to bomb the intact dungeon wall in `direction`: facing it, 16 px short of its hotspot
/// (asm:Bomb_WallHotspotsX / asm:Bomb_WallHotspotsY), so the bomb he places 16 px ahead (asm:Link_PlaceWeaponAhead)
/// lands on the hotspot; the game opens the wall for a bomb within $18 px of it (asm:Bomb_Update).  Beside an E/W
/// wall that also keeps Link out of the column the corner blade traps slide along (|dx| < 14 from x $D0 or $20; 0x4c
/// has them).  Where Link can't stand there (level 4 room $21: water under its N wall), on the hotspot itself, against
/// the wall: the bomb lands 16 px into it, still within reach (mechanics.md "Ladder clip", on to room $11).
pub fn bomb_spot(room: &crate::room::Room, direction: Direction) -> Tile {
    let hotspot = BombWall::hotspot(direction);
    let (dx, dy) = match direction {
        Direction::N => (0, 16),
        Direction::S => (0, -16),
        Direction::W => (16, 0),
        _ => (-16, 0),
    };
    let (x, y) = (hotspot.x + dx, hotspot.y + dy);
    let row = (y - 53).div_euclid(8);
    if room.is_tile_walkable(x.div_euclid(8), row) && room.is_tile_walkable(x.div_euclid(8) + 1, row) {
        Position::new(x, y).tile()
    } else {
        hotspot.tile()
    }
}

fn along_edge(tile: Tile, direction: Direction) -> i32 {
    if matches!(direction, Direction::E | Direction::W) {
        tile.1
    } else {
        tile.0
    }
}

/// The exit tiles inside `span` (all of them without one).
pub fn tiles_in_span(tiles: &[Tile], span: Option<(i32, i32)>, direction: Direction) -> Vec<Tile> {
    match span {
        None => tiles.to_vec(),
        Some((lo, hi)) => tiles
            .iter()
            .copied()
            .filter(|&t| (lo..=hi).contains(&along_edge(t, direction)))
            .collect(),
    }
}

/// Whether leaving `prev` (whose objective is `objective`) into `location` is a correct exit.
pub fn exit_is_correct(
    map: &GameMap,
    prev: &GameView,
    objective: &Objective,
    location: MapLocation,
) -> bool {
    exit_is_correct_at(
        map,
        prev.full_location(),
        prev.path_tile(),
        objective,
        location,
    )
}

/// Whether the room change of `change` into `location` is a correct exit, `objective` the one of `change.previous`:
/// [`exit_is_correct`], which reads the row Link stood on when he chose the action. Leaving by a `wrap_way` exit under
/// [`Objective::wrap_ways`] is judged by the row he came out on instead (a W or E scroll keeps his Y): after the wrap he
/// walks N along the edge, and a MOVE E chosen inside the last cell finishes the cell first and leaves on its grid row
/// (0x1e: chosen at Y `$61`, out on `$5D`, the `span`'s; Ox1e, Dec 25). Every other exit is judged as before.
pub fn exit_taken_is_correct(
    map: &GameMap,
    change: &crate::change::Change,
    objective: &Objective,
    location: MapLocation,
) -> bool {
    let prev = &change.previous;
    let from = prev.full_location();
    let by_way = objective.wrap_ways
        && map
            .get(from)
            .and_then(|r| r.exits.get(from.direction_to(location).name()))
            .is_some_and(|exit| exit.wrap_way.is_some());
    let tile = if by_way { change.state.link.tile() } else { prev.path_tile() };
    exit_is_correct_at(map, from, tile, objective, location)
}

/// Whether `change` takes Link out of the room otherwise than by an exit of `objective`, the one of `change.previous`: a
/// room change that isn't correct ([`exit_taken_is_correct`]) or a wrong maze loop, as the `exit-wrong` ending judges
/// them (a retreat counts too: it is no exit of the objective's).
pub fn leaves_wrongly(map: &GameMap, change: &crate::change::Change, objective: &Objective) -> bool {
    match change.maze_loop() {
        Some(l) => !l.correct(&objective.next_rooms),
        None => {
            change.changed_location()
                && !exit_taken_is_correct(map, change, objective, change.state.full_location())
        }
    }
}

/// `exit_is_correct` from Link's room and tile (`GameView::path_tile`: an exit left over the status bar, game.yaml exit
/// `hud`, is correct only from the band).
pub fn exit_is_correct_at(
    map: &GameMap,
    from: MapLocation,
    link_tile: Tile,
    objective: &Objective,
    location: MapLocation,
) -> bool {
    if !objective.next_rooms.contains(&location) {
        return false;
    }
    let d = from.direction_to(location);
    if !d.is_cardinal() {
        return true;
    }
    if map.get(from).and_then(|r| r.exits.get(d.name())).is_some_and(|exit| exit.hud) {
        return crate::room::is_band_tile(link_tile);
    }
    exit_span(map, from, d).is_none_or(|(lo, hi)| (lo..=hi).contains(&along_edge(link_tile, d)))
}

/// The overworld wraps (W, E) available in `state` that the objective should not be offered (round 22): a wrap lands
/// on the opposite edge, one MOVE from that edge's room change, so its purpose is that edge's exit; when the
/// objective counts that exit (its next rooms hold the room behind it) only within game.yaml's `span` and the
/// landing row is outside it, the wrap leads only into an exit that isn't correct (0x5b's rows Y `$B5` and `$BD` land
/// at the lower E opening; the span is the upper one). A wrap whose landing side the objective doesn't leave by (it
/// goes on S, say) is kept, and so is one onto a row inside the span or onto an edge without a span. A wrap exit
/// (`crate::clips::SkipKind::WrapExit`, CLIP E out of the W edge) leaves the room: it is kept only while the room
/// behind that W exit is one of the objective's next rooms. A wrap on the rows of the exit's `wrap_way` is kept under
/// [`Objective::wrap_ways`]: Link walks along the landing edge to the `span` (0x1e E: up from Y `$75`-`$8D` to `$5D`).
pub fn wraps_into_wrong_exits(map: &GameMap, state: &GameView, objective: &Objective) -> Vec<Direction> {
    let here = state.full_location();
    if here.level != 0 || here.in_cave {
        return Vec::new();
    }
    let row = state.link.tile().1;
    [Direction::W, Direction::E]
        .into_iter()
        .filter(|&d| {
            let landing = d.opposite();
            let Some(exit) = map.get(here).and_then(|r| r.exits.get(landing.name())) else {
                return false;
            };
            let wanted = objective.next_rooms.contains(&exit.destination);
            match crate::clips::skip_target(state, d).map(|t| t.kind) {
                Some(crate::clips::SkipKind::Wrap) => {
                    let outside = |rows: Option<(i32, i32)>| rows.is_some_and(|(lo, hi)| !(lo..=hi).contains(&row));
                    let way = objective.wrap_ways && exit.wrap_way.is_some() && !outside(exit.wrap_way);
                    wanted && outside(exit.span) && !way
                }
                Some(crate::clips::SkipKind::WrapExit) => !wanted,
                _ => false,
            }
        })
        .collect()
}

/// The dungeon doorways of `state`'s room MOVE keeps out of (round 27; [`Direction::value`] bits for
/// `crate::Session::set_vetoed_doorways`): its game.yaml `keep_out` exits whose room the objective neither leaves
/// toward nor counts as a retreat. 6:0x29's N key door (one frame of pressing at its mouth spends a key the route
/// needs for 0x2c N), 6:0x28 N (Gleeok's room, which shuts) and 6:0x2c S (five Wizzrobes, shut in): by the
/// precedent that a mask offers only what the route step uses (the BOMB mask of `required` families), and only on
/// doorways game.yaml names, so no other room's mask changes.
pub fn doorways_kept_out(map: &GameMap, state: &GameView, objective: &Objective) -> u8 {
    let here = state.full_location();
    if here.level == 0 || here.in_cave {
        return 0;
    }
    let Some(room) = map.get(here) else { return 0 };
    room.exits
        .values()
        .filter(|e| e.keep_out)
        .filter(|e| !objective.next_rooms.contains(&e.destination) && !objective.retreats.contains(&e.destination))
        .filter_map(|e| Direction::from_exit(&e.direction))
        .fold(0, |bits, d| bits | d.value())
}

/// The Gohma of `state`'s room while it lives (types `$33`, `$34`).
pub fn gohma(state: &GameView) -> Option<&crate::game::Enemy> {
    use crate::enums::enemy::{BLUE_GOHMA, RED_GOHMA};
    state.enemies.iter().find(|e| matches!(e.id, BLUE_GOHMA | RED_GOHMA) && !e.is_dying())
}

/// Link's row under Gohma for the arrow (Y `$AD`: three squares below it; walked, d6-walks.md §6: 6-11 frames from B
/// to the kill, out of its touch).
const GOHMA_ARROW_Y: i32 = 0xAD;

/// Where Link stands to shoot a living Gohma (round 27, the fight objective's target in its room instead of the
/// monster's own tiles, whose touch costs 2 hearts): on the row [`GOHMA_ARROW_Y`] the tile holding X = Gohma's X − 3.
/// An arrow shot up kills when it arrives with the eye open and Link's X − Gohma's X in [−10, +5] (walked, 1746 of
/// 1746); a tile is 8 pixels wide, so every X of the one holding Gohma's X − 3 is inside that window. Gohma walks, the
/// target follows it.
pub fn gohma_stand(state: &GameView) -> Option<Tile> {
    gohma(state).map(|g| Position::new(g.position.x - 3, GOHMA_ARROW_Y).tile())
}

/// Ganon's name in a game.yaml room's `enemies:` (9:0x42).
const GANON_NAME: &str = "Ganon";

/// `at` is Ganon's room by `map` (game.yaml: the room whose `enemies:` name him): the one lookup for every reader
/// that treats his room apart (the route's arrow facings, the observation's frame phase).
pub fn is_ganons_room(map: &GameMap, at: MapLocation) -> bool {
    map.get(at).is_some_and(|r| r.enemies.contains_key(GANON_NAME))
}

/// `Ganon_ObjDyingCount` (`$42C` + slot): nonzero from the silver arrow's hit; the Triforce of Power shows on his
/// ashes at `$A0` (asm:Ganon_UpdateDying).
const GANON_DYING_COUNT: u16 = 0x42C;
/// `Ganon_ScenePhase` (`$445`): 0 and 1 while Link holds the piece up, 2 the fight.
const GANON_SCENE_PHASE: u16 = 0x445;
/// `ObjTimer` (`$28` + slot): frames Ganon stays shown after a sword hit.
const OBJ_TIMER: u16 = 0x28;
/// asm:FrameCounter.
const FRAME_COUNTER: u16 = 0x15;
/// Where Ganon stands after the 64 frames a sword hit shows him (asm:Ganon_StartXs: X `$B0` when the hit landed on
/// an even frame, `$30` on an odd one, Y `$A0`; walked, docs/routes/d9-fights-walks.md §4.3: 60 of 60).
pub const GANON_JUMP_SPOTS: [(i32, i32); 2] = [(0x30, 0xA0), (0xB0, 0xA0)];
/// The corner camp under each of [`GANON_JUMP_SPOTS`] (GanonScout, Dec 8; backlog "Ganon 9x42: the opening
/// walk-stab, then only the sword and the silver arrow", zelda-asm/docs/enemies.md "Ganon", C112): Link facing up
/// against the bottom wall inside the lower part of his sprite and out of his touch (Link's middle 13 pixels or more
/// below his), X `$30`, `$38`, `$40` under the left spot and `$B0`, `$B8` under the right (`$C0` is behind the
/// bottom-right statue), on the bottom tile row (Y `$B8`-`$BD`: Link's lowest row; the row above holds Y `$B0`,
/// inside his touch at the right corner, so it is no camp). A swing pressed about 5 frames before he reappears there
/// hits him on the first frame he can be hit again, Link unhurt.
const GANON_CAMP_XS: [&[i32]; 2] = [&[0x30, 0x38, 0x40], &[0xB0, 0xB8]];
const GANON_CAMP_YS: [i32; 1] = [0xBD];
/// Zelda's object type (asm:Zelda_Update).
const ZELDA: u8 = 0x37;

/// What Ganon is doing (asm:Ganon_ScenePhase2_Fight; the same tests as the observation's `phase`,
/// `crate::object_rules`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GanonPhase {
    /// The entry scene: Link holds the Triforce up, halted; nothing is tested.
    Scene,
    /// Blue and not drawn: the sword hits him.
    Hidden,
    /// Blue and drawn after a sword hit, for 64 frames: nothing hits him; then he jumps to a [`GANON_JUMP_SPOTS`].
    Shown,
    /// Brown after the fourth hit, for 508 frames: only the silver arrow, which kills him.
    Brown,
    /// Dying: his body, his ashes, then the Triforce of Power on them.
    Dying,
}

/// The Ganon of `state`'s room (type `$3E`) and his phase.
pub fn ganon(state: &GameView) -> Option<(&crate::game::Enemy, GanonPhase)> {
    let g = state.enemies.iter().find(|e| e.id == crate::enums::enemy::GANON)?;
    let slot = u16::from(g.index);
    let phase = if state.peek(GANON_DYING_COUNT + slot) != 0 {
        GanonPhase::Dying
    } else if state.peek(GANON_SCENE_PHASE) < 2 {
        GanonPhase::Scene
    } else if g.status != 0 {
        GanonPhase::Brown
    } else if state.peek(OBJ_TIMER + slot) != 0 {
        GanonPhase::Shown
    } else {
        GanonPhase::Hidden
    };
    Some((g, phase))
}

/// The fight objective's tiles in Ganon's room (round 29; docs/routes/d9-fights-walks.md §4, §7).
/// - Hidden (and the scene, whose spot he keeps for the fight's first 63 frames): the tiles Link overlaps a
///   16-pixel monster at his position + 8 from. The sword's box and his touch treat him so
///   (asm:Ganon_CheckCollisions tests his middle, + 16); his own `ObjX` as a target would pull Link into the touch
///   box, 4 hearts.
/// - Shown: the corner camp under the spot he jumps to (GanonScout, Dec 8: [`GANON_CAMP_XS`], [`ganon_next_spot`];
///   until then both spots' body tiles). Which spot is the parity of the frame counter on his timer's last frame,
///   which a player has: the frame counter (the observation's `frame_phase_*` in his room) and his timer (shown 64
///   frames from the hit, the entity row's `phase_time`).
/// - Brown: where one silver arrow kills him from ([`ganon_stand`]).
/// - Dying: the tiles Link takes the Triforce of Power from (round 40, [`crate::game::take_tiles`]) where it will
///   show: at his position once his ashes are drawn, 8 right and 8 down of it before (asm:Ganon_UpdateDying moves
///   him onto the ashes at count $50 and shows the room item there at $A0).
pub fn ganon_tiles(state: &GameView, g: &crate::game::Enemy, phase: GanonPhase) -> Vec<Tile> {
    match phase {
        GanonPhase::Shown => ganon_camp_tiles(ganon_next_spot(state, g)),
        GanonPhase::Brown => ganon_stand(state, g),
        GanonPhase::Scene | GanonPhase::Hidden => ganon_body_tiles(g.position.x, g.position.y),
        GanonPhase::Dying => {
            let shift = if state.peek(GANON_DYING_COUNT + u16::from(g.index)) < 0x50 { 8 } else { 0 };
            let ashes = Position::new(g.position.x + shift, g.position.y + shift);
            crate::game::take_tiles(ashes, crate::game::Take::Box, state.link_bounds())
        }
    }
}

/// The tiles a stab reaches Ganon at (`x`, `y`) from ([`ganon_tiles`], Hidden).
fn ganon_body_tiles(x: i32, y: i32) -> Vec<Tile> {
    crate::game::overlap_tiles(Position::new(x + 8, y + 8), (2, 2))
}

/// The opening walk-stab's line (GanonScout, Dec 8; backlog "Ganon 9x42: the opening walk-stab", C115): from Link's
/// place at control by the S door, up the X `$78` column to row `$6D`, left to X `$72`, one stab, just after Ganon's
/// first step off his spawn (`$50`, `$5D`) toward Link. That spawn is the route's (827 of 827 arrivals: the spawn
/// cycle the level's path brings, zelda-asm/docs/enemies.md "Ganon"); a training reset draws the others too (the reset
/// rule's `others` for 9x42), where the network plays from control. The stab lands 67 or 68 frames after the fight's
/// phase 2 (GanonOpening, Dec 17: 2.0.4.0's line, stabbing from X `$70` with no Up before control, landed at 71 on 904
/// of 904 real arrivals): `$72` is the first X whose stab reaches him on the frame his step brings him down, and Up is
/// held on the scene's one free frame and the frame after control ([`ganon_opening_lead_in`]).
pub const GANON_OPENING_SPAWN: (u8, u8) = (0x50, 0x5D);
pub const GANON_OPENING_COLUMN: u8 = 0x78;
pub const GANON_OPENING_ROW: u8 = 0x6D;
pub const GANON_OPENING_STAB_X: u8 = 0x72;
/// The jump spot the opening's hit sends him to ([`GANON_JUMP_SPOTS`] index 1, X `$B0`): the corner the networks fight
/// from. The stab waits while it would land on the other parity (`crate::executor::Executor::ganon_opening`;
/// GanonOpening, Dec 17: gen5-ganon's second hit came 126-134 frames after the opening's when he went to `$B0`,
/// 311-370 when he went to `$30`, 133 and 153 of 286 fights). An odd number of paused frames while he is shown would
/// still swap it (enemies.md "Ganon").
pub const GANON_OPENING_SPOT: usize = 1;
/// The opening plays on a decision this many of his hidden frames into the fight at most (the first decision comes
/// on control, a frame or two in).
const GANON_OPENING_WINDOW: u32 = 16;
/// asm:ObjHP: Ganon's sword-phase hit counter, `$F0` until the first hit.
const OBJ_HP: u16 = 0x485;
const GANON_FULL_HP: u8 = 0xF0;
/// asm:ObjType (+ slot).
const OBJ_TYPE: u16 = 0x34F;
/// asm:ObjX, asm:ObjY (+ slot; slot 0 is Link).
const OBJ_X: u16 = 0x70;
const OBJ_Y: u16 = 0x84;
/// asm:ObjState (+ slot): 0 while Ganon is blue.
const OBJ_STATE: u16 = 0xAC;
/// asm:Wizzrobe_ObjBlueTurnCounter (+ slot): Ganon's, 0 through the scene, past `$3F` from his first step.
const TURN_COUNTER: u16 = 0x412;

/// The opening's lead-in, read from RAM alone (the executor's frames between decisions): Ganon's entry scene or the
/// fight's first frames (blue, his turn counter short of his first step), he unhit on his spawn, and Link on the
/// line's column below its row. Up pressed on these frames moves Link only where the game lets him walk: the scene's
/// one free frame (asm:Link_CheckLiftItem's 256th call ends the lift for a frame) and the frames after control.
pub fn ganon_opening_lead_in(peek: impl Fn(u16) -> u8) -> bool {
    let Some(slot) = (1..=11u16).find(|&s| peek(OBJ_TYPE + s) == crate::enums::enemy::GANON) else {
        return false;
    };
    peek(OBJ_HP + slot) == GANON_FULL_HP
        && peek(OBJ_STATE + slot) == 0
        && peek(TURN_COUNTER + slot) < 0x40
        && peek(GANON_DYING_COUNT + slot) == 0
        && (peek(OBJ_X + slot), peek(OBJ_Y + slot)) == GANON_OPENING_SPAWN
        && peek(OBJ_X) == GANON_OPENING_COLUMN
        && peek(OBJ_Y) > GANON_OPENING_ROW
}

/// The opening walk-stab plays on this decision ([`GANON_OPENING_COLUMN`]): Ganon's fight has just begun (the watch
/// counts his hidden frames, [`crate::watch::GanonMemory`]: under [`GANON_OPENING_WINDOW`]) on the route's spawn
/// ([`GANON_OPENING_SPAWN`]: where the scene drew him, and he stands still for his first 63 frames), no hit has landed
/// (his HP still `$F0`, blue, hidden) and Link stands below the row on the line's column, where control leaves him.
/// What it reads a player has: where the scene showed him, the fight's frames, that he has not been hit, Link's place.
pub fn ganon_opening(state: &GameView) -> bool {
    let Some((g, GanonPhase::Hidden)) = ganon(state) else {
        return false;
    };
    let fresh = state
        .watch()
        .ganon()
        .is_some_and(|m| m.fighting && m.walked < GANON_OPENING_WINDOW && (m.x, m.y) == GANON_OPENING_SPAWN);
    let (x, y) = (state.link.position.x, state.link.position.y);
    fresh
        && state.peek(OBJ_HP + u16::from(g.index)) == GANON_FULL_HP
        && x == i32::from(GANON_OPENING_COLUMN)
        && y > i32::from(GANON_OPENING_ROW)
}

/// Which of [`GANON_JUMP_SPOTS`] the Ganon shown after a sword hit jumps to: the frame counter's parity on his timer's
/// last frame (asm:Ganon_RandomizeLocation), `timer - 1` frames from now (both count once a frame; a pause stops his
/// timer alone, and nothing pauses in his room while he is shown: the item screen opens only for the brown phase's
/// arrow).
pub fn ganon_next_spot(state: &GameView, g: &crate::game::Enemy) -> usize {
    ganon_jump_spot(state.peek(FRAME_COUNTER), state.peek(OBJ_TIMER + u16::from(g.index)))
}

/// [`ganon_next_spot`] from the two bytes: the frame counter and his timer (`$40` on the frame a sword hit lands).
pub fn ganon_jump_spot(frame_counter: u8, timer: u8) -> usize {
    usize::from(frame_counter.wrapping_add(timer.saturating_sub(1)) & 1)
}

/// Link's tiles of the corner camp under jump spot `spot` ([`GANON_CAMP_XS`], [`GANON_CAMP_YS`]).
pub fn ganon_camp_tiles(spot: usize) -> Vec<Tile> {
    GANON_CAMP_XS[spot]
        .iter()
        .flat_map(|&x| GANON_CAMP_YS.iter().map(move |&y| Position::new(x, y).tile()))
        .collect()
}

/// The fight objective as a player can know it while Ganon is hidden (GanonScout, Dec 8: the MASK arm's
/// `obs.ganon_masked`, `env::objective::observed`): his targets, [`ganon_tiles`]'s for his RAM position, moved to where
/// the watch's memory of him has him ([`crate::watch::GanonMemory`]: his last place drawn, walked on by his rule and
/// corrected by his fireballs). Nothing changes while he is drawn or not in the room. Without a memory of him (none
/// once the watch has seen his slot) the targets are both spots a hit's show ends at.
pub fn mask_hidden_ganon(objective: &mut Objective, state: &GameView) {
    let Some((g, GanonPhase::Hidden)) = ganon(state) else {
        return;
    };
    let role = Role::Monster { slot: g.index, kind: crate::enums::enemy::GANON };
    let old: BTreeSet<Target> = objective.labels.iter().filter(|(_, r)| *r == role).map(|(t, _)| *t).collect();
    if old.is_empty() {
        return;
    }
    let in_targets = old.iter().any(|t| objective.targets.contains(t));
    let shaping = old.iter().any(|t| objective.pbrs_targets.contains(t));
    objective.labels.retain(|(_, r)| *r != role);
    let kept: BTreeSet<Target> = objective.labels.iter().map(|(t, _)| *t).collect();
    for t in old.iter().filter(|t| !kept.contains(t)) {
        objective.targets.remove(t);
        objective.pbrs_targets.remove(t);
    }
    let tiles = match state.watch().ganon() {
        Some(m) => ganon_body_tiles(i32::from(m.x), i32::from(m.y)),
        None => GANON_JUMP_SPOTS.iter().flat_map(|&(x, y)| ganon_body_tiles(x, y)).collect(),
    };
    for (t, r) in aims(tiles, role) {
        if in_targets {
            objective.targets.insert(t);
        }
        if shaping {
            objective.pbrs_targets.insert(t);
        }
        objective.labels.push((t, r));
    }
}

/// The band of Link's Y − Ganon's Y from which an arrow shot sideways kills the brown Ganon, and of Link's X − his X
/// for one shot up or down (walked, d9-fights-walks.md §4.4 for right and down; left and up measured in round 29's
/// vocabulary step with him written to the middle of the floor: 21 of 21 values each, none outside).
const GANON_ARROW_ROWS: std::ops::RangeInclusive<i32> = 0..=20;
const GANON_ARROW_COLS: std::ops::RangeInclusive<i32> = -3..=17;
/// Link's distance from Ganon's `ObjX`/`ObjY` along the arrow's line at which a stand tile begins: clear of his
/// 32-pixel body and of his touch on either side.
const GANON_ARROW_CLEAR: (i32, i32) = (0x20, 0x30);

/// Where Link stands to shoot the brown Ganon (round 29): the tiles of the dungeon floor on his row (every Y of the
/// tile inside [`GANON_ARROW_ROWS`]) or on his column ([`GANON_ARROW_COLS`]), two squares clear of his body. One
/// silver arrow from there, facing him, kills ([`ganon_arrow_facings`]).
pub fn ganon_stand(_state: &GameView, g: &crate::game::Enemy) -> Vec<Tile> {
    let (gx, gy) = (g.position.x, g.position.y);
    let clear = |d: i32| d <= -GANON_ARROW_CLEAR.0 || d >= GANON_ARROW_CLEAR.1;
    let mut tiles = Vec::new();
    // The dungeon floor in Link's tiles: X `$20`-`$D0`, Y `$5D`-`$BD`.
    for r in 4..=16 {
        for c in 4..=26 {
            let (x, y) = (c * 8, r * 8 + 0x3D);
            let on_row = GANON_ARROW_ROWS.contains(&(y - gy)) && GANON_ARROW_ROWS.contains(&(y + 7 - gy)) && clear(x - gx);
            let on_col = GANON_ARROW_COLS.contains(&(x - gx)) && GANON_ARROW_COLS.contains(&(x + 7 - gx)) && clear(y - gy);
            if on_row || on_col {
                tiles.push((c, r));
            }
        }
    }
    tiles
}

/// The facings ([`Direction::value`] bits) from which an arrow shot where Link stands kills Ganon in `phase` (round
/// 29; 0 unless he is brown): E or W on his row ([`GANON_ARROW_ROWS`]), N or S on his column
/// ([`GANON_ARROW_COLS`]), toward him.
pub fn ganon_arrow_facings(state: &GameView, g: &crate::game::Enemy, phase: GanonPhase) -> u8 {
    if phase != GanonPhase::Brown {
        return 0;
    }
    let (dx, dy) = (state.link.position.x - g.position.x, state.link.position.y - g.position.y);
    let mut facings = 0;
    if GANON_ARROW_ROWS.contains(&dy) {
        facings |= if dx < 0 { Direction::E.value() } else { Direction::W.value() };
    }
    if GANON_ARROW_COLS.contains(&dx) {
        facings |= if dy < 0 { Direction::S.value() } else { Direction::N.value() };
    }
    facings
}

/// A Patra's body (types `$47`, `$48`).
fn is_patra(id: u8) -> bool {
    matches!(id, crate::enums::enemy::PATRA | crate::enums::enemy::PATRA2)
}

/// One of a Patra's children lives in `state`'s room (types `$25`, `$26`): its body takes no hit until none does
/// (asm:Patra_Update@LoopChildren; walked, d9-fights-walks.md §2: 40 of 40).
pub fn patra_children(state: &GameView) -> bool {
    use crate::enums::enemy::{PATRA_CHILD1, PATRA_CHILD2};
    state.enemies.iter().any(|e| matches!(e.id, PATRA_CHILD1 | PATRA_CHILD2) && !e.is_dying())
}

/// Where the game ends in `state`'s room (round 29, the last step's target): Link's tiles in front of Zelda (object
/// type `$37`), X within 8 pixels of hers on the row 13 pixels under her (asm:Zelda_Update: Link's X `$70`-`$80`,
/// his Y exactly `$95`, with her at (`$78`, `$88`); the guard fires are not asked). Empty without her.  On Link's
/// first frames in the room her object is there but her init has not run (asm:ObjUninitialized): she is still on
/// the room's spawn spot, and her place is read from where the init will put her (asm:Zelda_RoomObjXs,
/// asm:Zelda_RoomObjYs: (`$78`, `$88`)), so the target does not start under the spawn spot.
pub fn zelda_tiles(state: &GameView) -> Vec<Tile> {
    const OBJ_UNINITIALIZED: u16 = 0x492;
    const ZELDA_PLACE: (i32, i32) = (0x78, 0x88);
    (1..=11u16)
        .find(|&slot| state.peek(0x34F + slot) == ZELDA)
        .map(|slot| {
            if state.peek(OBJ_UNINITIALIZED + slot) != 0 {
                ZELDA_PLACE
            } else {
                (i32::from(state.peek(0x70 + slot)), i32::from(state.peek(0x84 + slot)))
            }
        })
        .map_or_else(Vec::new, |(x, y)| vec![Position::new(x - 8, y + 0x0D).tile(), Position::new(x, y + 0x0D).tile()])
}

/// The game has ended in `state` (round 29): game mode `$13`, the first frame after Link stood in front of Zelda
/// (asm:Zelda_State1WaitForEnding). The success of a route step `exit: end`, and of a run of a route that ends on
/// one.
pub fn game_ended(state: &GameView) -> bool {
    state.mode() == MODE_END
}

/// The live monster that carries the room's item in `state`: the item is in the room and on the screen (not taken:
/// the room flags' `$10`; active: its object state `$BF` is 0, [`GameView::treasure_location`]) and object
/// slot 1 holds a Like-Like (`$17`), a Stalfos (`$2A`) or a Gibdo (`$30`), out of its cloud and not dying. The game
/// moves the item onto that slot's monster every frame by the slot's type alone (asm:Item_MoveAndDrawRoomItem,
/// asm:Item_DrawRoomItemOnMonster); once the slot holds anything else the item lies where the monster last stood.
pub fn room_item_carrier(state: &GameView) -> Option<&crate::game::Enemy> {
    let here = state.full_location();
    if here.level == 0 || here.in_cave || state.treasure_location().is_none() {
        return None;
    }
    if room_flags(state.ram(), here.value) & FLAG_ITEM_TAKEN != 0 {
        return None;
    }
    state.active_enemies().find(|e| e.index == 1 && matches!(e.id, enemy::LIKE_LIKE | enemy::STALFOS | enemy::GIBDO))
}

/// What a bomb should open in `state` (round 22): the intact game.yaml bomb walls the objective leaves through (a
/// next room behind one: a dungeon wall, by its direction) and, when a next room is the room's cave behind a closed
/// game.yaml `bomb_secret` rock wall, that rock wall.  Empty when the objective leaves through nothing bombable (a
/// fight first, or another exit): a `required` family is offered BOMB only in reach of these
/// (`env::config::ItemsConfig::bomb_targets`).  Round 29: the rock wall's cave may be a level's entrance (0:0x05,
/// Dungeon 9's stairs: the next room is the level's first, which `MapLocation::direction_to` calls S of any
/// overworld room, so it is asked first; before that fix no BOMB was offered under that wall).
pub fn route_bomb_targets(map: &GameMap, state: &GameView, objective: &Objective) -> Vec<crate::bombs::BombTarget> {
    use crate::bombs::BombTarget;
    let here = state.full_location();
    let cave = map.get(here).and_then(|r| r.exits.get("cave")).map(|e| e.destination);
    let mut targets = Vec::new();
    for &next in &objective.next_rooms {
        if here.level == 0 && !here.in_cave && next.level != 0 && Some(next) == cave {
            if state.ow_bomb_secret_closed()
                && let Some(tile) = map.get(here).and_then(|r| r.bomb_secret)
            {
                targets.push(BombTarget::rock(tile));
            }
            continue;
        }
        let d = map.exit_direction(here, next, state.peek(MAZE_STEP));
        if d != Direction::None {
            if state.bomb_walls().iter().any(|w| w.wall_direction == d) {
                targets.push(BombTarget::Wall(d));
            }
        } else if next.in_cave
            && state.ow_bomb_secret_closed()
            && let Some(tile) = map.get(here).and_then(|r| r.bomb_secret)
        {
            targets.push(BombTarget::rock(tile));
        }
    }
    targets
}

/// The route steps `start_route` would choose among for an episode starting in `location` entered from `entry`, the
/// `visit` a start state's name spells (`game_map::route_visits`; None when no name says): the steps of `route`, of
/// every route with bare state names without one (phase X: a route with a `states:` namespace is only ever named, its
/// states say so), entering the room from `entry`; of those, the visit's when there are any; of those, the ones with
/// exactly Link's progress when there are any. With their way: (route, step, way).
fn start_candidates<'a>(
    map: &'a GameMap,
    location: MapLocation,
    entry: &str,
    visit: Option<u32>,
    route: Option<&str>,
    state: &GameView,
) -> Vec<(&'a str, usize, Option<crate::game_map::Way>)> {
    let mut candidates: Vec<(&str, usize, bool, bool)> = Vec::new();
    for (name, steps) in &map.routes {
        if route.map_or(map.namespace(name).is_some(), |r| r != name) {
            continue;
        }
        let progress = route_progress(map, steps);
        let items = enforced_items(map, name);
        for (i, step) in steps.iter().enumerate() {
            if step.location() == location && step.entry == entry {
                let named = visit.is_none_or(|v| map.visits[name][i] == v);
                candidates.push((name, i, named, holds(&progress, items.as_deref(), i, state)));
            }
        }
    }
    if candidates.iter().any(|c| c.2) {
        candidates.retain(|c| c.2);
    }
    if candidates.iter().any(|c| c.3) {
        candidates.retain(|c| c.3);
    }
    candidates.into_iter().map(|(name, i, _, _)| (name, i, map.routes[name][i].way)).collect()
}

/// The run-time clips switch an episode starting in `location` entered from `entry` (the `visit` its start state's
/// name spells, `start_route`) must have (round 22): Some when the route enters the room that way on one way of a
/// stretch only (4:0x21 from S: the clip way; from W, 4:0x30 from E and 4:0x20 from S: the plain way), None when
/// either switch has a step there or none has.
pub fn start_clips(
    map: &GameMap,
    location: MapLocation,
    entry: Option<&str>,
    visit: Option<u32>,
    route: Option<&str>,
    state: &GameView,
) -> Option<bool> {
    let candidates = start_candidates(map, location, entry?, visit, route, state);
    let on = |clips: bool| candidates.iter().any(|c| c.2.is_none_or(|w| w.clips() == clips));
    match (on(true), on(false)) {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    }
}

/// The kills banked in the room of an episode starting in the dungeon room `location` entered from `entry`, the
/// `visit` its start state's name spells (round 29), with the run-time clips switch `clips`: the routes.yaml
/// `banked_kills` of the step that name is (the steps of `route`, of every route without one, entering the room from
/// `entry`; of those, the visit's when there are any; of those, the ones on the way `clips` selects when there are
/// any), when every such step says the same. The game keeps a room's kills on the route's return (9:0x20 from N is
/// empty, 9:0x07 out of its cellar holds only its Bubbles: docs/routes/d9-walks.md §3.4), where a start state's own
/// room is made fresh on every load (`crate::LoadOptions::fresh_room`): the env and the chain bank these before the
/// entry (`crate::LoadOptions::banked_kills`), so the room makes that many fewer monsters, as a played run finds it.
/// The name and the switch alone decide (no progress of Link's): it is read before the state is loaded. A room the
/// route's clip way left full (9:0x07 and 0x20 of `d9`'s stretches `ring-07` and `arrow-20n`: clipped, not emptied)
/// banks nothing on that way. None: a full room.
pub fn start_banked_kills(
    map: &GameMap,
    location: MapLocation,
    entry: Option<&str>,
    visit: Option<u32>,
    route: Option<&str>,
    clips: bool,
) -> Option<u8> {
    let entry = entry?;
    if location.level == 0 || location.in_cave {
        return None;
    }
    let mut found: Vec<(bool, bool, Option<u8>)> = Vec::new();
    for (name, steps) in &map.routes {
        if route.map_or(map.namespace(name).is_some(), |r| r != name) {
            continue;
        }
        for (i, step) in steps.iter().enumerate() {
            if step.location() == location && step.entry == entry {
                found.push((visit.is_none_or(|v| map.visits[name][i] == v), step.on_way(clips), step.banked_kills));
            }
        }
    }
    if found.iter().any(|f| f.0) {
        found.retain(|f| f.0);
    }
    if found.iter().any(|f| f.1) {
        found.retain(|f| f.1);
    }
    let kills = found.first()?.2;
    found.iter().all(|f| f.2 == kills).then_some(kills).flatten()
}

/// Whether the kills a start banks ([`start_banked_kills`]) depend on the run-time clips switch: a start state the
/// route's two ways of a stretch enter with different kills kept (9:0x07 out of the ring cellar). The env then
/// decides the switch before loading the state.
pub fn banked_kills_follow_clips(
    map: &GameMap,
    location: MapLocation,
    entry: Option<&str>,
    visit: Option<u32>,
    route: Option<&str>,
) -> bool {
    start_banked_kills(map, location, entry, visit, route, true) != start_banked_kills(map, location, entry, visit, route, false)
}

/// (route, step) for an episode starting in `location` entered from `entry` (`start_route`) with the run-time clips
/// switch `clips`: the steps of `route` (of every route without one) entering the room from `entry`; of those, the
/// `visit` its start state's name spells (`game_map::route_visits`: `0_1be_v2_0` is the route's second entry into
/// 0:0x1b from E) when the route has it; of those, the ones with exactly Link's progress (`StepProgress`: the triforce
/// pieces and sword he holds), any when none has his progress; of those, the ones on the way `clips` selects when
/// there are any (4:0x31 from E: N with clips, W without).  Steps leaving the room differently: one at random from
/// `rng` (Python's `random` stream is not reproduced).  No step: `route` (else the default route) and None.
#[allow(clippy::too_many_arguments)]
pub fn start_route<R: Rng + ?Sized>(
    map: &GameMap,
    location: MapLocation,
    entry: Option<&str>,
    visit: Option<u32>,
    rng: &mut R,
    route: Option<&str>,
    state: &GameView,
    clips: bool,
) -> (String, Option<usize>) {
    let fallback = route.unwrap_or(crate::game_map::DEFAULT_ROUTE);
    let Some(entry) = entry else {
        return (fallback.to_owned(), None);
    };
    let mut candidates = start_candidates(map, location, entry, visit, route, state);
    if candidates.iter().any(|c| c.2.is_none_or(|w| w.clips() == clips)) {
        candidates.retain(|c| c.2.is_none_or(|w| w.clips() == clips));
    }
    let exits: BTreeSet<&str> = candidates
        .iter()
        .map(|(name, i, _)| map.routes[*name][*i].exit.as_str())
        .collect();
    let chosen = match exits.len() {
        0 => return (fallback.to_owned(), None),
        1 => candidates
            .iter()
            .find(|c| c.0 == crate::game_map::DEFAULT_ROUTE)
            .unwrap_or(&candidates[0]),
        _ => &candidates[rng.random_range(0..candidates.len())],
    };
    (chosen.0.to_owned(), Some(chosen.1))
}

/// Whether a start in `location` entered from `entry`, on the `visit` its state's name spells, is a state the route can
/// be in (round 42): Link's progress ([`StepProgress`]: the triforce pieces, sword, bow, raft, ladder, recorder, red
/// ring and silver arrow he holds) is the route's on entering a step of `route` there from `entry` on that visit, or,
/// where the route never enters the room that way on that visit (a chain that wandered in; its harvest names such an
/// entry visit 1), on entering any step of the room (a run back on the route's way). A chain handoff harvested on
/// another order of the route fails (2.0.0.0's Dungeon 5 before Dungeon 2: no Dungeon 2 piece): no step there is
/// played with what he holds, so a step leaving by stairs or a cave has no target and no correct exit
/// (`route_next_with_progress`), and one leaving by an edge trains the room with what the route never brings.
pub fn start_on_route(
    map: &GameMap,
    location: MapLocation,
    entry: &str,
    visit: u32,
    route: &str,
    state: &GameView,
) -> bool {
    let (Some(steps), Some(visits)) = (map.routes.get(route), map.visits.get(route)) else {
        return false;
    };
    let progress = route_progress(map, steps);
    let items = enforced_items(map, route);
    let here: Vec<usize> = (0..steps.len()).filter(|&i| steps[i].location() == location).collect();
    let named: Vec<usize> = here.iter().copied().filter(|&i| steps[i].entry == entry && visits[i] == visit).collect();
    let steps_held = if named.is_empty() { &here } else { &named };
    steps_held.iter().any(|&i| holds(&progress, items.as_deref(), i, state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_span_only_counts_the_opening_that_connects() {
        let map = GameMap::builtin();
        let from = MapLocation::new(0, 0x5b, false);
        let to = MapLocation::new(0, 0x5c, false);
        let objective = Objective {
            kind: ObjectiveKind::Move,
            targets: BTreeSet::new(),
            next_rooms: [to].into_iter().collect(),
            pbrs_targets: BTreeSet::new(),
            retreats: BTreeSet::new(),
            clips: false,
            wrap_ways: false,
            treasure_refused: false,
            drops_first: false,
            bag_drops: false,
            own_bombs: 0,
            bombs_ahead: 0,
            route_exit: None,
            labels: Vec::new(),
        };
        for (row, correct) in [(3, true), (4, true), (15, false), (16, false)] {
            assert_eq!(
                exit_is_correct_at(&map, from, (30, row), &objective, to),
                correct,
                "row {row}"
            );
        }
    }

    /// Round 42: a d3first start in 5:0x64 from E holding the route's progress there is on the route; the same
    /// without Dungeon 2's piece (the first order's handoffs, Dungeon 5 before Dungeon 2) is not; an entry the route
    /// never makes (from W) is judged by the room's steps, and passes with the progress of one of them.
    #[test]
    fn start_on_route_needs_the_routes_progress() {
        use crate::vars::Var;
        let map = Arc::new(GameMap::builtin());
        let steps = &map.routes["d3first"];
        let progress = route_progress(&map, steps);
        let at = MapLocation::new(5, 0x64, false);
        let i = steps.iter().position(|s| s.location() == at && s.entry == "E").unwrap();
        let p = progress[i];
        assert_eq!(p.triforces, 0b1111);
        let view = |triforces: u8| {
            let mut ram = crate::executor::tests::playable();
            for (var, value) in [
                (Var::Triforce, triforces),
                (Var::Sword, p.sword as u8),
                (Var::Bow, u8::from(p.bow)),
                (Var::Raft, u8::from(p.raft)),
                (Var::StepLadder, u8::from(p.ladder)),
                (Var::Whistle, u8::from(p.recorder)),
            ] {
                ram[var.addr() as usize] = value;
            }
            let mut image = [0u8; crate::tables::RAM_SIZE];
            image[..0x800].copy_from_slice(&ram);
            GameView::new(&image, 0, false, map.clone())
        };
        assert!(start_on_route(&map, at, "E", 1, "d3first", &view(0b1111)));
        assert!(!start_on_route(&map, at, "E", 1, "d3first", &view(0b1101)));
        assert!(start_on_route(&map, at, "W", 1, "d3first", &view(0b1111)));
        assert!(!start_on_route(&map, at, "W", 1, "d3first", &view(0b1101)));
        assert!(!start_on_route(&map, at, "E", 1, "no-such-route", &view(0b1111)));
    }

    /// d2first: no sword before the 0x77 cave, the wood sword through the white-sword cave, the D2 triforce from the
    /// warp to 0x3c on, and both pieces nowhere (the route ends on taking D1's).
    #[test]
    fn route_progress_follows_swords_and_triforces() {
        let map = GameMap::builtin();
        let steps = &map.routes["d2first"];
        let progress = route_progress(&map, steps);
        let at = |level, room, in_cave, entry: &str| {
            let i = steps
                .iter()
                .position(|s| s.location() == MapLocation::new(level, room, in_cave) && s.entry == entry)
                .unwrap();
            (progress[i].triforces, progress[i].sword)
        };
        assert_eq!(at(0, 0x77, false, "start"), (0, SwordKind::None));
        assert_eq!(at(0, 0x77, true, "S"), (0, SwordKind::None));
        assert_eq!(at(0, 0x77, false, "cave"), (0, SwordKind::Wood));
        assert_eq!(at(2, 0x0d, false, "E"), (0, SwordKind::Wood));
        assert_eq!(at(0, 0x3c, false, "cave"), (0b10, SwordKind::Wood));
        assert_eq!(at(0, 0x0a, false, "S"), (0b10, SwordKind::Wood));
        assert_eq!(at(0, 0x0a, false, "cave"), (0b10, SwordKind::White));
        assert_eq!(at(0, 0x1a, false, "N"), (0b10, SwordKind::White));
        assert_eq!(at(1, 0x36, false, "W"), (0b10, SwordKind::White));
    }

    /// The bow from the cellar step on: 0x43 from S (round 31; from W before) and 0x22 from E without it, 0x22 out of
    /// the cellar, 0x43 from N and the triforce room with it.
    #[test]
    fn route_progress_takes_the_bow_in_the_cellar() {
        let map = GameMap::builtin();
        let steps = &map.routes["d2first"];
        let progress = route_progress(&map, steps);
        let bow = |room, in_cave, entry: &str| {
            let i = steps
                .iter()
                .position(|s| s.location() == MapLocation::new(1, room, in_cave) && s.entry == entry)
                .unwrap();
            progress[i].bow
        };
        assert!(!bow(0x43, false, "S") && !bow(0x22, false, "E") && !bow(0x7f, true, "S"));
        assert!(bow(0x22, false, "cave") && bow(0x43, false, "N") && bow(0x36, false, "W"));
        assert!(progress[..steps.len() - 1].iter().zip(&progress[1..]).all(|(a, b)| a.bow <= b.bow));
    }

    #[test]
    fn route_entry_names_the_side_crossed() {
        let m = MapLocation::new;
        assert_eq!(route_entry(m(0, 0x77, false), m(0, 0x67, false)), Some("S"));
        assert_eq!(route_entry(m(0, 0x1b, false), m(0, 0x1a, false)), Some("E"));
        assert_eq!(route_entry(m(1, 0x73, false), m(1, 0x72, false)), Some("E"));
        assert_eq!(route_entry(m(0, 0x0a, false), m(0, 0x0a, true)), Some("S"));
        assert_eq!(route_entry(m(0, 0x0a, true), m(0, 0x0a, false)), Some("cave"));
        assert_eq!(route_entry(m(0, 0x37, false), m(1, 0x73, false)), Some("S"));
        assert_eq!(route_entry(m(2, 0x0d, false), m(0, 0x3c, false)), Some("cave"));
        assert_eq!(route_entry(m(1, 0x45, false), m(1, 0x73, false)), None); // a Wallmaster's drag
        // Down 0x22's stairs into the bow cellar (its own room id) and up its ladder again.
        assert_eq!(route_entry(m(1, 0x22, false), m(1, 0x7f, true)), Some("S"));
        assert_eq!(route_entry(m(1, 0x7f, true), m(1, 0x22, false)), Some("cave"));
        assert_eq!(m(1, 0x7f, true).direction_to(m(1, 0x22, false)), Direction::N);
        assert_eq!(m(1, 0x22, false).direction_to(m(1, 0x7f, true)), Direction::None);
    }

    /// The raft from Dungeon 3's cellar step on: 0x69 from N and the cellar without it, 0x69 back out of the cellar,
    /// 0x59 from S and the D3 triforce room with it; nothing before Dungeon 3 has it.
    #[test]
    fn route_progress_takes_the_raft_in_the_d3_cellar() {
        let map = GameMap::builtin();
        let steps = &map.routes["d2first"];
        let progress = route_progress(&map, steps);
        let raft = |room, in_cave, entry: &str| {
            let i = steps
                .iter()
                .position(|s| s.location() == MapLocation::new(3, room, in_cave) && s.entry == entry)
                .unwrap();
            progress[i].raft
        };
        assert!(!raft(0x69, false, "N") && !raft(0x0f, true, "S") && !raft(0x59, false, "N"));
        assert!(raft(0x69, false, "cave") && raft(0x59, false, "S") && raft(0x3d, false, "S"));
        let first = progress.iter().position(|p| p.raft).unwrap();
        assert_eq!(steps[first - 1].location(), MapLocation::new(3, 0x0f, true));
        assert!(progress[first..].iter().all(|p| p.raft && p.bow && p.triforces & 0b011 == 0b011));
        let ladder = progress.iter().position(|p| p.ladder).unwrap();
        assert_eq!(steps[ladder - 1].location(), MapLocation::new(4, 0x60, true));
        assert!(progress[ladder..].iter().all(|p| p.raft && p.ladder && p.triforces & 0b111 == 0b111));
    }

    #[test]
    fn waypoints_apply_between_their_triforces() {
        let map = GameMap::builtin();
        let w = route_waypoints(&map.routes["d2first"]);
        let kinds: Vec<_> = w.iter().map(|w| (w.kind.as_str(), w.location, w.before)).collect();
        assert_eq!(
            kinds,
            [
                (WAYPOINT_HEART, MapLocation::new(0, 0x2c, true), Some(1)),
                (WAYPOINT_BOW, MapLocation::new(1, 0x7f, true), Some(1)),
                (WAYPOINT_RUPEES, MapLocation::new(0, 0x67, true), Some(3)),
                (WAYPOINT_RAFT, MapLocation::new(3, 0x0f, true), Some(3)),
                (WAYPOINT_LADDER, MapLocation::new(4, 0x60, true), Some(4)),
                (WAYPOINT_HEART, MapLocation::new(0, 0x2f, true), Some(5)),
                (WAYPOINT_RUPEES, MapLocation::new(0, 0x0f, true), Some(5)),
                (WAYPOINT_RECORDER, MapLocation::new(5, 0x04, true), Some(5)),
                (WAYPOINT_ARROWS, MapLocation::new(0, 0x44, true), Some(7)),
                (WAYPOINT_FOOD, MapLocation::new(0, 0x34, true), Some(7)),
                (WAYPOINT_CANDLE, MapLocation::new(7, 0x4a, true), Some(7)),
                (WAYPOINT_SWORD, MapLocation::new(0, 0x21, true), Some(6)),
                // Round 29: after the last triforce (Dungeon 8's) nothing follows them but the end of the game.
                (WAYPOINT_HEART, MapLocation::new(0, 0x47, true), None),
                (WAYPOINT_RING, MapLocation::new(9, 0x00, true), None),
                (WAYPOINT_SILVER_ARROW, MapLocation::new(9, 0x4f, true), None),
            ]
        );
        assert_eq!(w[0].after, [2].into_iter().collect());
        assert_eq!(w[1].after, [2].into_iter().collect());
        assert_eq!(w[2].after, [2, 1].into_iter().collect());
        assert_eq!(w[3].after, [2, 1].into_iter().collect());
        assert_eq!(w[4].after, [2, 1, 3].into_iter().collect());
        assert!(w[5..8].iter().all(|w| w.after == [2, 1, 3, 4].into_iter().collect()));
        assert!(w[8..11].iter().all(|w| w.after == [2, 1, 3, 4, 5].into_iter().collect()));
        assert_eq!(w[11].after, [2, 1, 3, 4, 5, 7].into_iter().collect());
        assert!(w[12..].iter().all(|w| w.after == [2, 1, 3, 4, 5, 7, 6, 8].into_iter().collect()));
    }

    /// Dungeon 5 (round 24): the recorder from its cellar 0x04 on (the tunnel cellar's two visits differ by it), a
    /// `recorder` waypoint between the D4 and D5 triforces; nothing before Dungeon 5 has it.
    #[test]
    fn d5_takes_the_recorder_in_the_olive_gardens_cellar() {
        let map = GameMap::builtin();
        let steps = &map.routes["d2first"];
        let progress = route_progress(&map, steps);
        let d5 = steps.iter().position(|s| s.level == 5).unwrap();
        assert!(progress[..d5].iter().all(|p| !p.recorder));
        let tunnel: Vec<bool> = steps
            .iter()
            .zip(&progress)
            .filter(|(s, _)| s.location() == MapLocation::new(5, 0x07, true))
            .map(|(_, p)| p.recorder)
            .collect();
        assert_eq!(tunnel, [false, true]);
        let first = progress.iter().position(|p| p.recorder).unwrap();
        assert_eq!(steps[first - 1].location(), MapLocation::new(5, 0x04, true));
        let w = route_waypoints(steps);
        let last = w.iter().rfind(|w| w.before == Some(5)).unwrap();
        assert_eq!((last.kind.as_str(), last.location, last.before), (WAYPOINT_RECORDER, steps[first - 1].location(), Some(5)));
        assert_eq!(last.after, [2, 1, 3, 4].into_iter().collect());
    }

    /// A view of overworld room `room` with Link's sword, heart containers and rupees set.
    fn overworld(map: &Arc<GameMap>, room: u8, sword: u8, containers: u8) -> GameView {
        use crate::{Var, tables::RAM_SIZE};
        let mut ram = [0u8; RAM_SIZE];
        ram[Var::Mode.addr() as usize] = 5;
        ram[Var::Location.addr() as usize] = room;
        ram[Var::Sword.addr() as usize] = sword;
        ram[Var::HeartsAndContainers.addr() as usize] = ((containers - 1) << 4) | (containers - 1);
        GameView::new(&ram, 0, false, map.clone())
    }

    /// Round 26 (late-mechanics.md §0.1): the magic sword's man hands it over at 12 heart containers
    /// (asm:Cave_State2TalkOrShopOrDoorCharge, `HeartValues >= $B0`), not 13: with a cave holding it, Link with the
    /// white sword and 12 containers is sent there, with 11 not.
    #[test]
    fn the_magic_sword_is_a_target_at_12_containers() {
        let game = crate::game_map::GAME_YAML.replacen("treasure: white-sword", "treasure: magic-sword", 1);
        let map = Arc::new(GameMap::from_yaml(&game, crate::game_map::ROUTES_YAML).unwrap());
        let gc = GameCompletion::new(map.clone(), "d2first", None).unwrap();
        let cave = MapLocation::new(0, 0x0a, true);
        assert_eq!(gc.sword_target(&overworld(&map, 0x0a, 2, 12)), Some(cave));
        assert_eq!(gc.sword_target(&overworld(&map, 0x0a, 2, 11)), None);
        assert_eq!(gc.sword_target(&overworld(&map, 0x0a, 3, 16)), None, "the magic sword held");
    }

    /// Round 26: an overworld jump into a room the whirlwind sets Link down in is the entry `recorder`; a jump
    /// anywhere else stays no entry, and the neighbour W of a landing room is entered from its side.
    #[test]
    fn route_entry_names_the_whirlwind() {
        let m = |room| MapLocation::new(0, room, false);
        assert_eq!(route_entry(m(0x0b), m(0x45)), Some(RECORDER));
        assert_eq!(route_entry(m(0x22), m(0x3c)), Some(RECORDER));
        assert_eq!(route_entry(m(0x0b), m(0x55)), None);
        assert_eq!(route_entry(m(0x44), m(0x45)), Some("W"));
        assert_eq!(route_entry(MapLocation::new(7, 0x0d, false), MapLocation::new(7, 0x79, false)), None);
    }

    /// Round 26: the route's waypoints after the D5 triforce, before the D7 one: the arrows and the food (purchases,
    /// done by the inventory) and the red candle (a cellar's); the arrows' step sets the rupee reserve.
    #[test]
    fn the_leg_buys_arrows_and_food_and_dungeon_7_holds_the_candle() {
        let map = Arc::new(GameMap::builtin());
        let steps = &map.routes[crate::game_map::DEFAULT_ROUTE];
        let w: Vec<_> =
            route_waypoints(steps).into_iter().filter(|w| w.after.contains(&5) && !w.after.contains(&7)).collect();
        let kinds: Vec<_> = w.iter().map(|w| (w.kind.as_str(), w.location, w.before)).collect();
        assert_eq!(
            kinds,
            [
                (WAYPOINT_ARROWS, MapLocation::new(0, 0x44, true), Some(7)),
                (WAYPOINT_FOOD, MapLocation::new(0, 0x34, true), Some(7)),
                (WAYPOINT_CANDLE, MapLocation::new(7, 0x4a, true), Some(7)),
            ]
        );
        let mut view = overworld(&map, 0x44, 2, 11);
        assert_eq!(purchase_held(WAYPOINT_ARROWS, &view), Some(false));
        let mut ram = *view.ram();
        ram[crate::Var::Arrows.addr() as usize] = 1;
        view = GameView::new(&ram, 0, false, map.clone());
        assert_eq!(purchase_held(WAYPOINT_ARROWS, &view), Some(true));
        assert_eq!(purchase_held(WAYPOINT_FOOD, &view), Some(false));
        assert_eq!(purchase_held(WAYPOINT_HEART, &view), None);
        let reserves = per_step(reserve_ways(steps, rupee_reserve_of));
        assert_eq!((reserves[213], reserves[214], reserves[243]), (0, 2, 2));
        let bombs = per_step(reserve_ways(steps, bomb_reserve_of));
        assert_eq!((bombs[223], bombs[224], bombs[236], bombs[242]), (0, 3, 2, 0));
    }

    /// Round 26: while 0x42's pond is full its stairs tile lies in water no path reaches, so the objective's target
    /// is the pond's shore: the walkable tiles 4-adjacent to the water around the stairs tile, not a separate rock.
    #[test]
    fn the_pond_s_target_is_its_shore() {
        use crate::room::{COLS, ROWS, Room};
        let mut tiles = [0x24u8; (COLS * ROWS) as usize];
        let mut set = |c: i32, r: i32, t: u8| tiles[(c * ROWS + r) as usize] = t;
        // The pond: columns 10-13, rows 8-11 (water $90); a rock apart at (5, 5).
        for c in 10..=13 {
            for r in 8..=11 {
                set(c, r, 0x90);
            }
        }
        set(5, 5, 0x90);
        let room = Room::new(MapLocation::new(0, 0x42, false), &tiles, false);
        let shore = pond_shore(&room, (12, 10));
        let mut want: Vec<Tile> = Vec::new();
        for c in 10..=13 {
            want.extend([(c, 7), (c, 12)]);
        }
        for r in 8..=11 {
            want.extend([(9, r), (14, r)]);
        }
        want.sort_unstable();
        assert_eq!(shore, want);
        assert!(!shore.contains(&(5, 4)), "a separate rock's side is no shore");
    }
}

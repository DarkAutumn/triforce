//! A room's monsters at the room's start: the monster list decoded into object slots and each slot's start position,
//! ported from `Room_EnterCommon`, `Spawn_AssignPositions`, `EdgeSpawn_FindNextCell` and the per-type inits.
//! (Being written: the types below are the contract; `room_monsters` is still to come.)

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

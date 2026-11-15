//! Where the game put a room's monsters on entry, and which of them are still there (round 25).
//!
//! On entering a room the game gives monster slots `$01`-`$09` positions from one of four 9-spot lists, chosen by
//! Link's facing, walking the list from `SpawnCycle` and skipping a spot whose tile blocks or that lies within `$22`
//! pixels of Link (zelda-asm/mechanics.md "Monster spawning", asm:Spawn_AssignPositions,
//! asm:Spawn_PosListFacingRight). Several spots lie straight ahead of an entry, and the route's paths ran through
//! them: a third of the hearts lost on the overworld were lost within a tile or two of a spawn (0:0x27's Peahats,
//! 0x1d, 0x2d, 0x1f, 0x38; 3:0x49's Keese ahead of the S door). [`SpawnWatch`] records, on the first playable frame
//! of a visit, the monsters that stand on a spot of the list for Link's facing (the game's own placement, its unsafe
//! spots already skipped), and gives each up for the rest of the visit once it has moved [`SPAWN_LEFT`] pixels off
//! its spot, died or left its slot. Those still on their spots are the objective's spawn hazards
//! (`Objective::spawn_hazards`); a family with `reward.spawn_cost` charges the tiles round them in its path search.

use crate::enums::{Direction, MapLocation, Position, Tile, enemy};
use crate::game::GameView;

/// asm:Spawn_PosListFacingRight, asm:Spawn_PosListFacingLeft, asm:Spawn_PosListFacingDown,
/// asm:Spawn_PosListFacingUp (index: Link's facing E, W, S, N): row in the high nibble, column in the low
/// (X = column * `$10`, Y = row * `$10` + `$0D`).
const SPOT_LISTS: [[u8; 9]; 4] = [
    [0x55, 0xB5, 0x78, 0x98, 0x7A, 0x9A, 0x6C, 0xAC, 0x8D],
    [0x82, 0x63, 0xA3, 0x75, 0x95, 0x77, 0x97, 0x5A, 0xBA],
    [0xA3, 0x75, 0xB5, 0x96, 0x87, 0x99, 0x7A, 0xBA, 0xAC],
    [0x63, 0x55, 0x95, 0x76, 0x88, 0x79, 0x5A, 0x9A, 0x6C],
];

/// asm:RoomAttrsF: on the overworld bit 3 brings the room's monsters in from the screen edges (no spawn spots; the
/// slots keep the previous room's positions until then).
const ROOM_ATTRS_F: u16 = 0x04CD;
const EDGE_SPAWN: u8 = 0x08;

/// A monster is on its spot when it is within this many pixels of it on both axes (the visit's first observed state
/// can come a few frames into the room: a Peahat rises a pixel every 10 frames or so).
const SPAWN_AT: i32 = 8;
/// A monster has left its spot once it is this many pixels off it on either axis.
pub const SPAWN_LEFT: i32 = 16;

/// The spawn spots of the list the game uses for Link facing `facing` on entry (none for a diagonal or no facing).
pub fn spawn_spots(facing: Direction) -> Option<[Position; 9]> {
    let list = match facing {
        Direction::E => 0,
        Direction::W => 1,
        Direction::S => 2,
        Direction::N => 3,
        _ => return None,
    };
    Some(SPOT_LISTS[list].map(|b| Position::new(i32::from(b & 0x0F) * 0x10, i32::from(b & 0xF0) | 0x0D)))
}

fn within(a: Position, b: Position, pixels: i32) -> bool {
    (a.x - b.x).abs() < pixels && (a.y - b.y).abs() < pixels
}

/// A monster still on its spawn spot: where it is and where it heads (its `ObjDir`; none before it first moves).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpawnHazard {
    pub position: Position,
    pub heading: Direction,
}

impl SpawnHazard {
    /// The Link tiles charged round the monster and their weights: 2 on the 3 x 3 from which Link overlaps it
    /// (`Enemy::link_overlap_tiles`; the game's touch is under 9 pixels between the middles on both axes,
    /// asm:Link_CheckMonsterTouch_NoReset), 1 on the ring one tile further, both also where it will be 16 pixels
    /// along its heading (the larger weight where the two overlap). A way that must pass a monster (0x27's strip is
    /// four of Link's rows high) passes it a tile off, and behind it rather than ahead of it (0x27's Peahats rise
    /// into the corridor Link comes down).
    pub fn tiles(&self) -> impl Iterator<Item = (Tile, u8)> {
        let (hx, hy) = heading_offset(self.heading);
        let here = self.position.tile();
        let ahead = Position::new(self.position.x + 16 * hx, self.position.y + 16 * hy).tile();
        let weight = move |(c, r): Tile, (tx, ty): Tile| match (c - tx).abs().max((r - ty).abs()) {
            0 | 1 => 2u8,
            2 => 1,
            _ => 0,
        };
        let (c0, c1) = (here.0.min(ahead.0) - 2, here.0.max(ahead.0) + 2);
        let (r0, r1) = (here.1.min(ahead.1) - 2, here.1.max(ahead.1) + 2);
        (c0..=c1).flat_map(move |c| (r0..=r1).map(move |r| (c, r))).filter_map(move |t| {
            let w = weight(t, here).max(weight(t, ahead));
            (w > 0).then_some((t, w))
        })
    }
}

/// The pixel step signs of a heading (E +x, W -x, S +y, N -y; diagonals both; none for no heading).
fn heading_offset(heading: Direction) -> (i32, i32) {
    let bits = heading as u8;
    let x = i32::from(bits & 1 != 0) - i32::from(bits & 2 != 0);
    let y = i32::from(bits & 4 != 0) - i32::from(bits & 8 != 0);
    (x, y)
}

/// One monster the game put on a spawn spot this visit: its slot, type and spot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Spawned {
    slot: u8,
    id: u8,
    spot: Position,
}

/// The monsters of the current room visit still on the spots the game spawned them on (see the module).
#[derive(Clone, Debug, Default)]
pub struct SpawnWatch {
    /// The visit's room once its first playable frame has been recorded; None until then (a new visit).
    room: Option<MapLocation>,
    spawned: Vec<Spawned>,
}

impl SpawnWatch {
    /// Follows `state` (every state of an episode, in order; `entered`: the first of a room visit). Returns the
    /// monsters still on their spawn spots.
    pub fn update(&mut self, entered: bool, state: &GameView) -> Vec<SpawnHazard> {
        let here = state.full_location();
        if entered || self.room.is_some_and(|r| r != here) {
            self.room = None;
            self.spawned.clear();
        }
        if self.room.is_none() && state.mode() == 5 {
            self.room = Some(here);
            self.record(state);
        }
        let mut hazards = Vec::new();
        self.spawned.retain(|s| {
            let on = state
                .enemies
                .iter()
                .find(|e| e.index == s.slot && e.id == s.id && !e.is_dying())
                .filter(|e| within(e.position, s.spot, SPAWN_LEFT));
            if let Some(e) = on {
                hazards.push(SpawnHazard { position: e.position, heading: e.direction });
            }
            on.is_some()
        });
        hazards
    }

    /// The monsters in slots 1-9 on a spot of the list for Link's facing: none in a cave, a cellar (its Keese have
    /// their own places) or an overworld room whose monsters come in from the edges; not a Zora (it surfaces on
    /// water squares).
    fn record(&mut self, state: &GameView) {
        if state.full_location().in_cave || (state.level() == 0 && state.peek(ROOM_ATTRS_F) & EDGE_SPAWN != 0) {
            return;
        }
        let Some(spots) = spawn_spots(state.link.direction) else {
            return;
        };
        for e in &state.enemies {
            if !(1..=9).contains(&e.index) || e.id == enemy::ZORA {
                continue;
            }
            if let Some(&spot) = spots.iter().find(|&&s| within(e.position, s, SPAWN_AT)) {
                self.spawned.push(Spawned { slot: e.index, id: e.id, spot });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The four lists as zelda-asm decodes them (mode-inits-obj-lists.asm's comments).
    #[test]
    fn spots_are_the_games() {
        let xy = |d| spawn_spots(d).unwrap().map(|p| (p.x, p.y));
        assert_eq!(xy(Direction::S)[0], (0x30, 0xAD));
        assert_eq!(xy(Direction::S)[6], (0xA0, 0x7D));
        assert_eq!(xy(Direction::N)[4], (0x80, 0x8D), "straight ahead of a dungeon's S door");
        assert_eq!(xy(Direction::E)[8], (0xD0, 0x8D));
        assert_eq!(xy(Direction::W)[0], (0x20, 0x8D));
        assert_eq!(spawn_spots(Direction::None), None);
    }
}

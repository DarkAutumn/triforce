//! Locked doors, keys and the magic key: what pushing into a locked door does, and what the path searches and the
//! cheat ledger make of it (zelda-asm docs/items.md "Keys and Magic Key", docs/mechanics.md "Keys and the magic
//! key").
//!
//! The game's rule (asm:Door_TouchKey, door types 5 and 6 only), tested in this order on every frame Link pushes into
//! the doorway: (1) the door's bit is in `CurOpenedDoors` (`$EE`): he passes; (2) a door command runs
//! (`TriggeredDoorCmd` `$54` <> 0): blocked while his `ObjTimer` (`$28`) runs, else he passes with the door still
//! shut and nothing spent (the keyless pass); (3) `InvMagicKey` (`$664`) <> 0: the door opens and no key is spent;
//! (4) `InvKeys` (`$66E`) = 0: a wall; (5) one key is spent and the door opens. Opening sets the open command and
//! Link's timer to `$20`; the door's bit enters `CurOpenedDoors` 8 frames later (asm:Door_Update), and its flag is
//! saved in both rooms (asm:RoomFlags_SetDoorOpened) whether a key or the magic key opened it.
//!
//! So with the magic key every locked door in the game opens on touch, `InvKeys` is never read for a door nor lowered
//! again, and a key found or bought later only raises the count (capped at `$FF`, asm:Item_Take_CheckClass1); the
//! status bar shows "XA" in its place (asm:StatusBar_FormatText). Shutters (type 7), bomb walls (4), false walls (2,
//! 3) and walls (1) never take a key: the magic key opens none of them.
//!
//! What the rest of the crate asks here: [`opens_locked_doors`] (a push into a locked door opens it: the MOVE mask,
//! `GameView::can_pass_doorway`), [`locked_doors_open`] and [`unlockable_doors`] (the room's locked doors are ways
//! through for the wavefronts: the objective's, PBRS's, linger's), [`search_keys`] (the key count the key-aware map
//! search plans with), [`key_door_touch`] (the handler's outcome, frame by frame; the look-ahead's
//! `attack::door_touch` reads it by [`locked_door_touch`]). Without the magic key each is exactly the key-count rule
//! it replaced (`keys > 0`, `keys`), so today's routes, which never hold it, play as before. The cheat ledger grants
//! no key while it is held
//! (`crate::cheats::needs`, `CheatLedger::follow_route`).

use crate::enums::Direction;
use crate::game::GameView;
use crate::room_state::{DoorType, decode_room_state};

/// `CurOpenedDoors`: the direction bits of the doors open right now.
const CUR_OPENED_DOORS: usize = 0xEE;
/// `TriggeredDoorCmd`: 0, or a door command running (6/7 open, 2/3 close).
const TRIGGERED_DOOR_CMD: usize = 0x54;
/// Link's `ObjTimer` (slot 0).
const LINK_TIMER: usize = 0x28;

/// The key count [`search_keys`] gives the map search with the magic key: as many as `GameMap::find_path`'s "ignoring
/// locks", more than any dungeon's key doors (Dungeon 9 has 16 key doorways).
pub const MAGIC_KEY_KEYS: i32 = 99;

/// What one frame of pushing into a locked door does (asm:Door_TouchKey, its tests in order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyDoorTouch {
    /// (1) Open: Link walks into the doorway.
    Open,
    /// (2) A door command runs and Link's timer has not run out: blocked (the $20 wait of his own unlock too).
    Waits,
    /// (2) A door command runs and his timer is 0: he passes with the door still shut and nothing spent.
    PassesShut,
    /// (3) The magic key opens it: no key spent.
    MagicKey,
    /// (4) No key and no magic key: a wall.
    Blocks,
    /// (5) One key spent; the door opens.
    SpendsKey,
}

/// asm:Door_TouchKey on what it reads: the door's bit in `CurOpenedDoors` (`opened`), a door command running
/// (`command`), Link's `ObjTimer` as the handler reads it (`timer`), `InvMagicKey` and `InvKeys`.
pub const fn touch_key_door(opened: bool, command: bool, timer: u8, magic_key: bool, keys: i32) -> KeyDoorTouch {
    if opened {
        KeyDoorTouch::Open
    } else if command {
        if timer != 0 { KeyDoorTouch::Waits } else { KeyDoorTouch::PassesShut }
    } else if magic_key {
        KeyDoorTouch::MagicKey
    } else if keys <= 0 {
        KeyDoorTouch::Blocks
    } else {
        KeyDoorTouch::SpendsKey
    }
}

/// What pushing into the door on `direction`'s side does on the next frame from `view` ([`locked_door_touch`]); None
/// when that side is no locked door (types 5 and 6) or Link is in no dungeon room.
pub fn key_door_touch(view: &GameView, direction: Direction) -> Option<KeyDoorTouch> {
    let door = decode_room_state(view.ram()).door(direction)?;
    matches!(door.door_type, DoorType::Key | DoorType::Key2).then(|| locked_door_touch(view, direction))
}

/// [`touch_key_door`] on `view`'s RAM for the door on `direction`'s side, which the caller knows is a locked door
/// (the look-ahead's `attack::door_touch` has decoded it already). The handler reads Link's timer after the frame's
/// NMI has counted it down once.
pub fn locked_door_touch(view: &GameView, direction: Direction) -> KeyDoorTouch {
    let ram = view.ram();
    touch_key_door(
        ram[CUR_OPENED_DOORS] & direction.value() != 0,
        ram[TRIGGERED_DOOR_CMD] != 0,
        ram[LINK_TIMER].saturating_sub(1),
        view.magic_key(),
        view.keys(),
    )
}

/// A push into a closed locked door opens it: Link holds the magic key or a key (asm:Door_TouchKey's (3) and (5)).
pub fn opens_locked_doors(view: &GameView) -> bool {
    view.magic_key() || view.keys() > 0
}

/// The room's locked doors count as ways through for the path searches: Link is in a dungeon and
/// [`opens_locked_doors`].
pub fn locked_doors_open(view: &GameView) -> bool {
    view.level() > 0 && opens_locked_doors(view)
}

/// The room's closed locked doors (their tiles) that open when Link pushes into them now: the ways through a
/// wavefront adds ([`locked_doors_open`]); none otherwise.
pub fn unlockable_doors(view: &GameView) -> Vec<Direction> {
    if !locked_doors_open(view) {
        return Vec::new();
    }
    [Direction::N, Direction::S, Direction::E, Direction::W]
        .into_iter()
        .filter(|&d| view.is_door_locked(d))
        .collect()
}

/// The key count the key-aware map search (`GameMap::find_next_rooms`) plans with: Link's keys, or with the magic key
/// [`MAGIC_KEY_KEYS`] (every locked door opens and none spends a key). A locked door still costs the search
/// `LOCKED_COST` (4 room moves) with the magic key, though it adds only the opening's 8 frames to the walk: a route
/// for the 100% run decides whether that bias stays (inert today).
pub fn search_keys(view: &GameView) -> i32 {
    if view.magic_key() { MAGIC_KEY_KEYS } else { view.keys() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game_map::GameMap;
    use crate::tables::RAM_SIZE;
    use crate::Var;
    use std::sync::Arc;

    /// asm:Door_TouchKey's order: open first; then a running command (the timer decides, the keys never read);
    /// then the magic key before the count, so with it no count is ever read; a wall only at 0 keys without it.
    #[test]
    fn the_handler_tests_in_the_games_order() {
        use KeyDoorTouch::*;
        for magic in [false, true] {
            for keys in [0, 1, 5] {
                for timer in [0, 1, 0x20] {
                    assert_eq!(touch_key_door(true, true, timer, magic, keys), Open);
                    let command = if timer == 0 { PassesShut } else { Waits };
                    assert_eq!(touch_key_door(false, true, timer, magic, keys), command);
                    let free = match (magic, keys) {
                        (true, _) => MagicKey,
                        (false, 0) => Blocks,
                        (false, _) => SpendsKey,
                    };
                    assert_eq!(touch_key_door(false, false, timer, magic, keys), free);
                }
            }
        }
    }

    fn view(level: u8, keys: u8, magic: bool) -> GameView {
        let mut ram = [0u8; RAM_SIZE];
        ram[Var::Mode.addr() as usize] = 5;
        ram[Var::Level.addr() as usize] = level;
        ram[Var::Keys.addr() as usize] = keys;
        ram[Var::MagicKey.addr() as usize] = u8::from(magic);
        GameView::new(&ram, 0, false, Arc::new(GameMap::builtin()))
    }

    /// Without the magic key every predicate is the key-count rule it replaced (`keys > 0` in a dungeon, the count
    /// itself for the map search), so a run that never holds it plans as before; with it the count no longer
    /// matters.
    #[test]
    fn without_the_magic_key_the_predicates_are_the_key_count() {
        let map = Arc::new(GameMap::builtin());
        for level in [0u8, 1, 9] {
            for keys in 0..=255u8 {
                let mut ram = [0u8; RAM_SIZE];
                ram[Var::Mode.addr() as usize] = 5;
                ram[Var::Level.addr() as usize] = level;
                ram[Var::Keys.addr() as usize] = keys;
                let v = GameView::new(&ram, 0, false, map.clone());
                assert_eq!(opens_locked_doors(&v), v.keys() > 0);
                assert_eq!(locked_doors_open(&v), v.keys() > 0 && v.level() > 0);
                assert_eq!(search_keys(&v), v.keys());
            }
        }
        for keys in [0u8, 3, 255] {
            let v = view(9, keys, true);
            assert!(opens_locked_doors(&v) && locked_doors_open(&v));
            assert_eq!(search_keys(&v), MAGIC_KEY_KEYS);
            assert!(!locked_doors_open(&view(0, keys, true)), "no locked door on the overworld");
        }
    }

    /// The map search with the magic key at 0 keys (Dungeon 9: 16 key doorways, 4 keys lying in it) finds what a
    /// search given every key finds; at 0 keys without it a locked door is a wall: 1:0x22 (the bow's stairs room, no
    /// key in it) reaches 0x23 through its E key door only with a key or the magic key.
    #[test]
    fn the_map_search_with_the_magic_key_opens_every_locked_door() {
        let map = GameMap::builtin();
        let (collected, opened) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
        let route = |from, to, keys| map.find_route(from, to, keys, &collected, &opened);
        let (from, to) = (crate::MapLocation::new(1, 0x22, false), crate::MapLocation::new(1, 0x23, false));
        let magic = search_keys(&view(1, 0, true));
        assert_eq!(route(from, to, magic), Some(vec![from, to]));
        assert_eq!(route(from, to, 1), Some(vec![from, to]));
        assert_ne!(route(from, to, search_keys(&view(1, 0, false))), Some(vec![from, to]));
        let (start, ganon) = (crate::MapLocation::new(9, 0x76, false), crate::MapLocation::new(9, 0x42, false));
        assert_eq!(route(start, ganon, magic), route(start, ganon, 255), "Dungeon 9 with every door open");
    }
}

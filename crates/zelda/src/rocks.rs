//! The power bracelet's rocks: the overworld tile objects (type `$62`) Link pushes once he holds the bracelet, the
//! slide, and the shortcut stairs each push reveals (zelda-asm/docs/items.md "Power Bracelet", docs/mechanics.md
//! "Overworld secrets"; asm:Rock_Update).
//!
//! The rules, all from the game (asm:Rock_Update, asm:Secret_IsForOtherQuest, asm:Obj_MoveByQSpeed,
//! asm:Link_CheckSlidingTileObjBlocking, asm:Room_GetShortcutOrItemXYForRoomId, asm:Warp_CheckSubroomExit) and
//! checked in the emulator on every rock of quest 1 (`crates/zelda/tests/bracelet.rs`):
//!
//! - A room has at most one tile object, in object slot `$0B`; a rock is type `$62`, drawn as tile `$C8`. It waits for
//!   a push only while `InvBracelet` (`$665`) is set and the room's secret belongs to the quest played (room attribute F
//!   bits 7-6: both quests, Q1 only, Q2 only). Quest 1's rocks are those of overworld rooms `$1D`, `$23`, `$49` and
//!   `$79` (both quests; the overworld's four shortcut rooms); the rocks of `$09`, `$11` and `$1B` are the second
//!   quest's and never move in the first.
//! - The push: Link's X equals the rock's, `|Link Y + 3 - rock Y| < $11`, and the vertical bits of his input are
//!   exactly the way toward it: up from below, down from above. Never sideways, no push timer. Standing on the grid
//!   point below (rock Y + `$0D`) or above (rock Y - `$13`) already meets it.
//! - The slide starts on the first frame that ends with Link within that reach while his input direction
//!   (`ObjInputDir`, set from the controller one frame after the press) was already that way at the frame's start: a
//!   press from rest on a push spot starts it on its third frame ([`START_FROM_REST`]); a walk up or down the rock's
//!   column, with the bracelet, starts it the frame Link comes within reach, wherever the walk began (measured: from
//!   1-3 squares farther, on frames 6, 12, 18 below and 7, 13, 19 above).
//! - The slide: `$10` pixels at the slot's q-speed (`$20` from the room entry: half a pixel a frame), by
//!   asm:Obj_MoveByQSpeed's arithmetic on the slot's position fraction (zeroed by the room entry): 31 frames up, 32
//!   down from a zero fraction ([`slide_frames`]). On its last frame the rock's square becomes rock tile `$C8` where it
//!   came to rest, its old square floor (`$26`), the stairs (`$70`-`$73`) appear at the room's shortcut position (not
//!   where the rock stood), room flag `$20` is set and the slot empties.
//! - While it slides Link cannot move within `$10` pixels of it on both axes: he follows it at its speed.
//! - Room flag `$20` puts the stairs back whenever the room is laid out (asm:Secret_RestoreStairsOW); the rock is laid
//!   out again at its own square too and can be pushed again.
//! - The stairs lead to the shortcut cave (mode `$C`, cave index `$14`): stairs 1-3 at X `$50`, `$80`, `$B0`, Y `$9D`;
//!   stairs n leads to the room n places after this one in the overworld's shortcut list (`$6BB2`, four rooms, wrapping;
//!   asm:Warp_CheckSubroomExit), which is marked with flag `$20` so its stairs show; Link comes out at that room's exit
//!   spot facing down. The game takes any stairs Link stands on at grid offset 0, so a walk along their row takes the
//!   first it crosses: stairs 3 is reached from below, not past stairs 2.
//!
//! Wired for a route whose own rooms say so (the 100% route: game.yaml `entrance: {how: push}` with a `cave` exit in one
//! of these rooms, [`crate::game_map::Secret::Rock`]; [`crate::game_map::GameMap::pushes_rocks`]): its sessions offer
//! and hold the pushes (`crate::Session::set_rock_pushes`), the objective leads to [`targets`] and, in the shortcut
//! cave, to the stairs its step's exit names ([`SHORTCUT_EXITS`]). On every other route the switch is off.

use crate::actions::ActionMask;
use crate::enums::{ActionKind, Direction, Position, Tile};
use crate::game::GameView;
use crate::room::Target;
use crate::vars::Var;

/// The rock's object type (asm:RoomLayout_TileObjTypes).
pub const ROCK: u8 = 0x62;
/// The tile of a rock square (top-left of the square; asm:Rock_Update writes it where the rock comes to rest).
pub const ROCK_TILE: u8 = 0xC8;
/// The floor tile a pushed rock leaves behind (asm:Rock_Update).
pub const FLOOR_TILE: u8 = 0x26;
/// The object slot of a room's tile object (asm:RoomLayout_CheckTileObj).
pub const TILE_OBJECT_SLOT: usize = 0x0B;
/// The game mode of the shortcut cave (asm:ModeCShortcut_Init_JumpTable).
pub const MODE_SHORTCUT: u8 = 0x0C;
/// Quest 1's rock rooms (overworld level block, attribute F bits 7-6 = 0: both quests).
pub const Q1_ROCK_ROOMS: [u8; 4] = [0x1D, 0x23, 0x49, 0x79];
/// The rock rooms whose secret is the second quest's (attribute F bits 7-6 = 2): their rock never moves in quest 1.
pub const Q2_ROCK_ROOMS: [u8; 3] = [0x09, 0x11, 0x1B];
/// The shortcut cave's three stairs: their X (stairs 1, 2, 3) and Y (asm:Warp_CheckSubroomExit).
pub const SHORTCUT_STAIRS_X: [i32; 3] = [0x50, 0x80, 0xB0];
pub const SHORTCUT_STAIRS_Y: i32 = 0x9D;
/// The exits of a shortcut cave's game.yaml entry and route step (`in_cave: true` in one of [`Q1_ROCK_ROOMS`]) by the
/// stairs they take: W stairs 1, N the middle ones, E stairs 3 (S is the cave's own edge, back out where he came in).
pub const SHORTCUT_EXITS: [&str; 3] = ["W", "N", "E"];
/// Frames of a press from rest on a push spot to the frame the slide starts: the press reaches `ObjInputDir` on its
/// second frame and Rock_Update sees it on the third (measured: the slide's state is 1 after the third frame).
pub const START_FROM_REST: u32 = 3;
/// The pixels a rock slides (asm:Obj_MoveByQSpeed's grid limit for slots other than Link's).
pub const SLIDE_PIXELS: i32 = 0x10;

const REACH: i32 = 0x11;
const BLOCK_REACH: i32 = 0x10;
const OBJ_INPUT_DIR: u16 = 0x3F8;
const OBJ_POS_FRAC: u16 = 0x3A8;
const OBJ_QSPEED_FRAC: u16 = 0x3BC;
const OBJ_GRID_OFFSET: u16 = 0x394;
const ROOM_ATTRS_F: u16 = 0x4CD;
const CUR_SAVE_SLOT: u16 = 0x16;
const QUEST_NUMBERS: u16 = 0x62D;
const WORLD_FLAGS_OW: u16 = 0x67F;
const LEVEL_BLOCK_ATTRS_F: u16 = 0x6AFE;
const SHORTCUT_POSITIONS: u16 = 0x6BA7;
const SHORTCUT_ROOMS: u16 = 0x6BB2;
const IS_UPDATING_MODE: u16 = 0x11;
const MODE_PLAY: u8 = 5;
/// Room flag `$20`: on the overworld, the shortcut stairs are shown (asm:RoomFlags_MarkVisited from a finished push or
/// an arrival by the shortcut stairs; asm:Secret_RestoreStairsOW).
pub const FLAG_STAIRS: u8 = 0x20;
const FLAG_SECRET_FOUND: u8 = 0x80;

/// The room's rock (object slot `$0B`, type `$62`) in overworld play.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rock {
    /// Its X and Y (pixels; the top left of its square, moving while it slides).
    pub x: i32,
    pub y: i32,
    /// The way it slides (state 1), None while it waits (state 0).
    pub sliding: Option<Direction>,
    /// Pixels moved so far (signed, `ObjGridOffset`).
    pub offset: i32,
    /// `ObjPosFrac` and `ObjQSpeedFrac` of the slot: the slide's arithmetic.
    pub frac: u8,
    pub qspeed: u8,
}

/// Where Link stands to push a rock and the way he presses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PushSpot {
    pub x: i32,
    pub y: i32,
    pub direction: Direction,
}

impl PushSpot {
    /// Link's tile on the spot ([`Position::tile`], the path search's tile).
    pub fn tile(&self) -> Tile {
        Position::new(self.x, self.y).tile()
    }
}

/// What a walk does next for the room's rock secret ([`targets`]): push the rock from a spot, or take the stairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RockTarget {
    Push(PushSpot),
    /// The stairs' top-left tile; Link takes them standing on its grid point (X its column's, Y its row's `$xD`).
    Stairs(Tile),
}

fn playing_overworld(state: &GameView) -> bool {
    state.level() == 0 && state.mode() == MODE_PLAY
}

/// The room's rock in overworld play, waiting or sliding.
pub fn rock(state: &GameView) -> Option<Rock> {
    if !playing_overworld(state) {
        return None;
    }
    let slot = TILE_OBJECT_SLOT as u16;
    if state.peek(0x34F + slot) != ROCK {
        return None;
    }
    let sliding = match state.peek(0xAC + slot) {
        0 => None,
        _ => Direction::from_value(state.peek(0x98 + slot) & 0x0C),
    };
    Some(Rock {
        x: i32::from(state.peek(0x70 + slot)),
        y: i32::from(state.peek(0x84 + slot)),
        sliding,
        offset: i32::from(state.peek(OBJ_GRID_OFFSET + slot) as i8),
        frac: state.peek(OBJ_POS_FRAC + slot),
        qspeed: state.peek(OBJ_QSPEED_FRAC + slot),
    })
}

/// The room's tile-object secret belongs to the quest played (asm:Secret_IsForOtherQuest: room attribute F bits 7-6,
/// 0 both quests, 1 quest 1, 2 quest 2, against `QuestNumbers` of the save slot in use).
pub fn secret_applies(state: &GameView) -> bool {
    let owner = state.peek(ROOM_ATTRS_F) >> 6;
    if owner == 0 {
        return true;
    }
    let slot = state.peek(CUR_SAVE_SLOT).min(2);
    let quest = state.peek(QUEST_NUMBERS + u16::from(slot));
    // Secret_QuestNumbers: 1 -> quest 0 (Q1), 2 -> quest 1 (Q2); 3 indexes past the table and never occurs.
    owner.checked_sub(1) == Some(quest)
}

/// Link holds the power bracelet (`InvBracelet`).
pub fn has_bracelet(state: &GameView) -> bool {
    state.var(Var::PowerBracelet) != 0
}

/// The room's rock waits and would move for a push: the bracelet is held and the secret is this quest's.
pub fn movable(state: &GameView) -> Option<Rock> {
    rock(state).filter(|r| r.sliding.is_none() && has_bracelet(state) && secret_applies(state))
}

/// The way a vertical press from (`x`, `y`) pushes the room's rock (asm:Rock_Update's geometry: X its X,
/// `|Y + 3 - its Y| < $11`): N from below, S from above; None where no press pushes it, or no rock would move.
fn push_way_from(state: &GameView, x: i32, y: i32) -> Option<Direction> {
    let rock = movable(state)?;
    let delta = y + 3 - rock.y;
    (x == rock.x && delta.abs() < REACH).then_some(if delta >= 0 { Direction::N } else { Direction::S })
}

/// The way a vertical press from where Link stands pushes the room's rock ([`push_way_from`]).
pub fn push_way(state: &GameView) -> Option<Direction> {
    push_way_from(state, state.link.position.x, state.link.position.y)
}

/// A MOVE `direction` from here starts the rock's slide: the press is the way toward it from where it is judged (off
/// the grid, the grid point the press across his line carries Link to first, `GameView::press_point`, as for the
/// gravestone) and Link is free to press (not held by a Like-Like, not shoved).
pub fn is_push_direction(state: &GameView, direction: Direction) -> bool {
    let (x, y) = state.press_point(direction).unwrap_or((state.link.position.x, state.link.position.y));
    free_to_press(state) && push_way_from(state, x, y) == Some(direction)
}

/// The rock slides `direction` and Link stands behind it on its column within its reach: a MOVE that way goes on
/// behind it (he moves only where it has left him `$10` pixels, asm:Link_CheckSlidingTileObjBlocking).
pub fn follows_slide(state: &GameView, direction: Direction) -> bool {
    let Some(rock) = rock(state) else { return false };
    let (x, y) = (state.link.position.x, state.link.position.y);
    let behind = match direction {
        Direction::N => y + 3 >= rock.y,
        Direction::S => y + 3 <= rock.y,
        _ => false,
    };
    free_to_press(state) && rock.sliding == Some(direction) && x == rock.x && behind && (y + 3 - rock.y).abs() <= REACH
}

/// A MOVE `direction` pushes the rock or follows its slide ([`is_push_direction`], [`follows_slide`]).
pub fn move_pushes(state: &GameView, direction: Direction) -> bool {
    is_push_direction(state, direction) || follows_slide(state, direction)
}

fn free_to_press(state: &GameView) -> bool {
    !state.link_held() && state.var(Var::LinkShoveDir) == 0
}

/// Frames of asm:Obj_MoveByQSpeed until a slide `direction` from grid offset `offset` and fraction `frac` at q-speed
/// `qspeed` has moved its `$10` pixels: each frame applies the q-speed four times to the 8-bit fraction, a pixel per
/// carry (down) or borrow (up). With the room entry's q-speed `$20` and fraction 0: 31 frames up, 32 down.
pub fn slide_frames(direction: Direction, offset: i32, frac: u8, qspeed: u8) -> u32 {
    let up = direction == Direction::N;
    let (mut moved, mut frac, mut frames) = (offset.abs(), frac, 0);
    while moved < SLIDE_PIXELS && frames < 0x400 {
        frames += 1;
        for _ in 0..4 {
            if moved >= SLIDE_PIXELS {
                break;
            }
            let carried = if up {
                let (f, borrow) = frac.overflowing_sub(qspeed);
                frac = f;
                borrow
            } else {
                let (f, carry) = frac.overflowing_add(qspeed);
                frac = f;
                carry
            };
            moved += i32::from(carried);
        }
    }
    frames
}

/// Frames left of the rock's slide: the frame count after which it has come to rest and the stairs show (None: no rock
/// sliding).
pub fn slide_frames_left(state: &GameView) -> Option<u32> {
    let rock = rock(state)?;
    let way = rock.sliding?;
    Some(slide_frames(way, rock.offset, rock.frac, rock.qspeed))
}

/// The forecast of a press of `direction` held from this state, Link within the rock's reach where he stands
/// ([`push_way`]; off the grid the press's carry to the grid point is not counted: None): the frame of the press on
/// which the slide starts and the one after which the stairs show; None where the press pushes nothing. The
/// slide starts on the press's first frame if Link's input direction (`ObjInputDir`) already is that way (a press held
/// on), else on its third ([`START_FROM_REST`]: the frame before pressed nothing); the frame it starts on only arms it,
/// the pixels move from the next ([`slide_frames`]). (The one state between, after a press's first frame, shows nothing
/// of the press in RAM yet.)
pub fn push_forecast(state: &GameView, direction: Direction) -> Option<(u32, u32)> {
    if !free_to_press(state) || push_way(state) != Some(direction) {
        return None;
    }
    let rock = rock(state)?;
    let held = state.peek(OBJ_INPUT_DIR) & 0x0C == direction.value();
    let start = if held { 1 } else { START_FROM_REST };
    Some((start, start + slide_frames(direction, 0, rock.frac, rock.qspeed)))
}

/// asm:Link_CheckSlidingTileObjBlocking for the rock: it slides and Link is within `$10` pixels of it on both axes
/// (his Y + 3 against its Y), so his walk is cancelled this frame.
pub fn link_blocked_by_slide(state: &GameView) -> bool {
    rock(state).is_some_and(|r| {
        r.sliding.is_some()
            && (state.link.position.x - r.x).abs() < BLOCK_REACH
            && (state.link.position.y + 3 - r.y).abs() < BLOCK_REACH
    })
}

/// Where a rock pushed `direction` comes to rest (its square's top left).
pub fn rest_square(rock: &Rock, direction: Direction) -> (i32, i32) {
    let base = rock.y - rock.offset;
    match direction {
        Direction::N => (rock.x, base - SLIDE_PIXELS),
        _ => (rock.x, base + SLIDE_PIXELS),
    }
}

/// The grid points above and below the waiting rock on its column where Link's feet are on floor, each with the way
/// he presses there (below: rock Y + `$0D`, N; above: rock Y - `$13`, S). Empty without a movable rock.
pub fn push_spots(state: &GameView) -> Vec<PushSpot> {
    let Some(rock) = movable(state) else { return Vec::new() };
    let room = state.room();
    [(rock.y + 0x0D, Direction::N), (rock.y - 0x13, Direction::S)]
        .into_iter()
        .map(|(y, direction)| PushSpot { x: rock.x, y, direction })
        .filter(|spot| {
            let (c, r) = spot.tile();
            spot.y >= 0x3D && spot.y <= 0xDD && room.feet_on_floor(c, r)
        })
        .collect()
}

/// The pixel X and Y of overworld room `room`'s shortcut stairs (asm:Room_GetShortcutOrItemXYForRoomId: attribute F
/// bits 5-4 pick one of the level's four positions, high nibble X, low nibble Y, each times `$10`).
pub fn stairs_spot_of(state: &GameView, room: u8) -> (i32, i32) {
    let index = (state.peek(LEVEL_BLOCK_ATTRS_F + u16::from(room & 0x7F)) >> 4) & 3;
    let position = state.peek(SHORTCUT_POSITIONS + u16::from(index));
    (i32::from(position & 0xF0), i32::from(position & 0x0F) << 4)
}

/// The current overworld room's shortcut stairs spot ([`stairs_spot_of`]); None off the overworld.
pub fn stairs_spot(state: &GameView) -> Option<(i32, i32)> {
    (state.level() == 0).then(|| stairs_spot_of(state, state.location()))
}

/// The top-left tile of the stairs square ([`stairs_spot`]).
pub fn stairs_tile(state: &GameView) -> Option<Tile> {
    stairs_spot(state).map(|(x, y)| (x / 8, (y - 0x40) / 8))
}

/// The stairs show at the room's shortcut spot (tile `$70`) in overworld play.
pub fn stairs_shown(state: &GameView) -> bool {
    playing_overworld(state)
        && stairs_tile(state).is_some_and(|(c, r)| {
            state.current_tiles()[(c * crate::room::ROWS + r) as usize] == crate::room::STAIRS_TOP_LEFT_TILE
        })
}

/// Overworld room flag `$20` of `room`: its shortcut stairs are put back when it is laid out (unless flag `$80`, a
/// found secret, is set: asm:Secret_RestoreStairsOW).
pub fn stairs_flag(state: &GameView, room: u8) -> bool {
    let flags = state.peek(WORLD_FLAGS_OW + u16::from(room & 0x7F));
    flags & FLAG_STAIRS != 0 && flags & FLAG_SECRET_FOUND == 0
}

/// What the room's rock secret asks of a walk, in a shortcut room ([`shortcut_rooms`]; elsewhere, a pushed
/// gravestone's stairs included, nothing): its stairs once they show and Link can walk to them; otherwise, with a rock
/// that would move, the spots to push it from (both, where Link can stand). The rock is laid out again on its square
/// on every entry, and in 0x23 and 0x79 it closes the ring of rocks around the stairs: there they show again but are
/// reached only by a push. Stairs no walk reaches and no rock to push are still the target.
pub fn targets(state: &GameView) -> Vec<RockTarget> {
    if !playing_overworld(state) || !shortcut_rooms(state).contains(&state.location()) {
        return Vec::new();
    }
    let spots: Vec<RockTarget> = push_spots(state).into_iter().map(RockTarget::Push).collect();
    let Some(tile) = stairs_tile(state).filter(|_| stairs_shown(state)) else {
        return spots;
    };
    let reached = state.room().wavefront(&[Target::Tile(tile)], &[], &[], false).get(state.press_tile()).is_some();
    if reached || spots.is_empty() { vec![RockTarget::Stairs(tile)] } else { spots }
}

/// In a RAM image (CPU RAM), the room's rock slides `direction` with Link on its column: a walk up or down that column
/// has started it (the executor holds such a MOVE behind it, `crate::Session::set_rock_pushes`).
pub fn slides_toward(ram: &[u8], direction: Direction) -> bool {
    let slot = TILE_OBJECT_SLOT;
    ram[0x34F + slot] == ROCK
        && ram[0xAC + slot] != 0
        && ram[0x98 + slot] & 0x0C == direction.value()
        && ram[0x70] == ram[0x70 + slot]
}

/// Link plays in the shortcut cave (mode `$C`, its init over: `IsUpdatingMode` set).
pub fn in_shortcut_cave(state: &GameView) -> bool {
    state.level() == 0 && state.mode() == MODE_SHORTCUT && state.peek(IS_UPDATING_MODE) != 0
}

/// The overworld's shortcut room list in RAM (`LevelInfo_CellarRoomIdArray`'s first four entries).
pub fn shortcut_rooms(state: &GameView) -> [u8; 4] {
    std::array::from_fn(|i| state.peek(SHORTCUT_ROOMS + i as u16))
}

/// Where stairs `n` (1-3) of the shortcut cave entered from `room` lead (asm:Warp_CheckSubroomExit: the room n places
/// after it in the shortcut list, wrapping); None if `room` is not in the list.
pub fn shortcut_destination(state: &GameView, room: u8, n: usize) -> Option<u8> {
    let rooms = shortcut_rooms(state);
    let i = rooms.iter().position(|&r| r == room)?;
    (1..=3).contains(&n).then(|| rooms[(i + n) & 3])
}

/// The room a shortcut cave's exit leads to by the first quest's list ([`shortcut_destination`] from the data alone):
/// `room` one of [`Q1_ROCK_ROOMS`], `exit` one of [`SHORTCUT_EXITS`]; None for anything else.
pub fn shortcut_exit_room(room: u8, exit: &str) -> Option<u8> {
    let i = Q1_ROCK_ROOMS.iter().position(|&r| r == room)?;
    let n = SHORTCUT_EXITS.iter().position(|&e| e == exit)?;
    Some(Q1_ROCK_ROOMS[(i + n + 1) & 3])
}

/// The tile Link takes the stairs of a shortcut cave's `exit` ([`SHORTCUT_EXITS`]) from.
pub fn shortcut_exit_tile(exit: &str) -> Option<Tile> {
    let n = SHORTCUT_EXITS.iter().position(|&e| e == exit)?;
    Some(Position::new(SHORTCUT_STAIRS_X[n], SHORTCUT_STAIRS_Y).tile())
}

/// The session's rock-push switch on the mask (`crate::Session::set_rock_pushes`): MOVE N or S wherever it pushes the
/// rock or follows its slide ([`move_pushes`]), though the rock is a wall to `GameView::can_link_move`.
pub fn allow_pushes(mask: &mut ActionMask, state: &GameView) {
    for direction in [Direction::N, Direction::S] {
        if move_pushes(state, direction) {
            mask.allow(ActionKind::Move, Some(direction));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{RAM_SIZE, SRAM_OFFSET};
    use std::sync::Arc;

    /// Overworld play in room `$23` (attribute F `$11`: position 1, both quests), quest 1, the rock at (`$30`, `$90`),
    /// Link at (`x`, `y`), the bracelet held.
    fn ram(x: u8, y: u8) -> Box<[u8; RAM_SIZE]> {
        let mut ram = Box::new([0u8; RAM_SIZE]);
        let slot = TILE_OBJECT_SLOT;
        ram[0x12] = MODE_PLAY;
        ram[0xEB] = 0x23;
        ram[0x70] = x;
        ram[0x84] = y;
        ram[0x34F + slot] = ROCK;
        ram[0x70 + slot] = 0x30;
        ram[0x84 + slot] = 0x90;
        ram[OBJ_QSPEED_FRAC as usize + slot] = 0x20;
        ram[0x665] = 1;
        ram[ROOM_ATTRS_F as usize] = 0x11;
        ram[LEVEL_BLOCK_ATTRS_F as usize - SRAM_OFFSET + 0x23] = 0x11;
        for (i, p) in [0x57, 0x49, 0x99, 0x69].into_iter().enumerate() {
            ram[SHORTCUT_POSITIONS as usize - SRAM_OFFSET + i] = p;
        }
        for (i, r) in [0x1D, 0x23, 0x49, 0x79].into_iter().enumerate() {
            ram[SHORTCUT_ROOMS as usize - SRAM_OFFSET + i] = r;
        }
        ram
    }

    fn view(ram: &[u8; RAM_SIZE]) -> GameView {
        GameView::new(ram, 0, false, Arc::new(crate::GameMap::builtin()))
    }

    #[test]
    fn the_push_needs_the_column_and_the_reach() {
        // Below: Y + 3 - $90 from 0 to $10; above: from -1 to -$10.
        for (y, way) in [(0x9D, Some(Direction::N)), (0x8D, Some(Direction::N)), (0x9E, None), (0x7D, Some(Direction::S)),
            (0x7C, None), (0x8C, Some(Direction::S))]
        {
            assert_eq!(push_way(&view(&ram(0x30, y))), way, "Y {y:#04x}");
        }
        assert_eq!(push_way(&view(&ram(0x31, 0x9D))), None, "one pixel off the column");
        assert_eq!(push_way(&view(&ram(0x2F, 0x7D))), None, "one pixel off the column");
        let below = view(&ram(0x30, 0x9D));
        assert!(is_push_direction(&below, Direction::N) && !is_push_direction(&below, Direction::S));
        assert!(!is_push_direction(&below, Direction::W) && !is_push_direction(&below, Direction::E));
    }

    #[test]
    fn the_rock_needs_the_bracelet_and_its_quest() {
        let mut r = ram(0x30, 0x9D);
        r[0x665] = 0;
        assert_eq!(push_way(&view(&r)), None, "no bracelet");
        assert!(rock(&view(&r)).is_some() && movable(&view(&r)).is_none());
        // Q1-only secret (F bits 7-6 = 1) in quest 1, Q2-only (2) in quest 1, Q2-only in quest 2 (save slot 1).
        for (owner, slot, quest, applies) in [(1u8, 0u8, 0u8, true), (2, 0, 0, false), (2, 1, 1, true), (1, 1, 1, false)] {
            let mut r = ram(0x30, 0x9D);
            r[ROOM_ATTRS_F as usize] = (owner << 6) | 0x11;
            r[CUR_SAVE_SLOT as usize] = slot;
            r[QUEST_NUMBERS as usize + usize::from(slot)] = quest;
            assert_eq!(secret_applies(&view(&r)), applies, "owner {owner} quest {quest}");
            assert_eq!(push_way(&view(&r)).is_some(), applies, "owner {owner} quest {quest}");
        }
        // Not in overworld play: a dungeon, or a mode other than 5.
        let mut r = ram(0x30, 0x9D);
        r[0x10] = 1;
        assert!(rock(&view(&r)).is_none());
        let mut r = ram(0x30, 0x9D);
        r[0x12] = MODE_SHORTCUT;
        assert!(rock(&view(&r)).is_none());
    }

    #[test]
    fn the_slide_follows_the_q_speed_arithmetic() {
        // q-speed $20 from fraction 0: up borrows on the first sub-step (a pixel on odd frames), down carries on the
        // fourth sub-step of every second frame.
        assert_eq!(slide_frames(Direction::N, 0, 0, 0x20), 31);
        assert_eq!(slide_frames(Direction::S, 0, 0, 0x20), 32);
        assert_eq!(slide_frames(Direction::N, -15, 0x80, 0x20), 2, "a borrow on every other frame: the next but one");
        assert_eq!(slide_frames(Direction::S, 15, 0x80, 0x20), 1);
        assert_eq!(slide_frames(Direction::S, 15, 0x00, 0x20), 2);
        assert_eq!(slide_frames(Direction::N, 0, 0, 0x40), 16, "a pixel a frame");
    }

    #[test]
    fn the_forecast_counts_from_rest_or_a_held_press() {
        let r = ram(0x30, 0x9D);
        assert_eq!(push_forecast(&view(&r), Direction::N), Some((3, 34)));
        assert_eq!(push_forecast(&view(&ram(0x30, 0x7D)), Direction::S), Some((3, 35)));
        let mut held = ram(0x30, 0x9A);
        held[OBJ_INPUT_DIR as usize] = Direction::N.value();
        assert_eq!(push_forecast(&view(&held), Direction::N), Some((1, 32)));
        assert_eq!(push_forecast(&view(&r), Direction::S), None);
    }

    #[test]
    fn a_sliding_rock_is_followed_and_blocks_link_near_it() {
        // Three frames into a slide up from fraction 0: two pixels moved, fraction $80 (pixels on frames 1 and 3).
        let mut r = ram(0x30, 0x9A);
        let slot = TILE_OBJECT_SLOT;
        r[0xAC + slot] = 1;
        r[0x98 + slot] = Direction::N.value();
        r[0x84 + slot] = 0x8E;
        r[OBJ_GRID_OFFSET as usize + slot] = (-2i8) as u8;
        r[OBJ_POS_FRAC as usize + slot] = 0x80;
        let v = view(&r);
        assert_eq!(rock(&v).unwrap().sliding, Some(Direction::N));
        assert!(follows_slide(&v, Direction::N) && !follows_slide(&v, Direction::S));
        assert!(!is_push_direction(&v, Direction::N), "a sliding rock is not pushed again");
        assert!(link_blocked_by_slide(&v), "$9A + 3 - $8E = $0F: within $10");
        assert_eq!(rest_square(&rock(&v).unwrap(), Direction::N), (0x30, 0x80));
        assert_eq!(slide_frames_left(&v), Some(28), "31 frames in all");
        r[0x70] = 0x40;
        assert!(!link_blocked_by_slide(&view(&r)), "$10 to the side");
        r[0x70] = 0x30;
        r[0x84] = 0x9E;
        assert!(!link_blocked_by_slide(&view(&r)), "$9E + 3 - $8E = $13");
    }

    #[test]
    fn the_stairs_spot_and_the_shortcut_destinations() {
        let v = view(&ram(0x30, 0x9D));
        assert_eq!(stairs_spot(&v), Some((0x40, 0x90)));
        assert_eq!(stairs_tile(&v), Some((8, 10)));
        assert_eq!(shortcut_rooms(&v), [0x1D, 0x23, 0x49, 0x79]);
        let to = |room, n| shortcut_destination(&v, room, n);
        assert_eq!([to(0x23, 1), to(0x23, 2), to(0x23, 3)], [Some(0x49), Some(0x79), Some(0x1D)]);
        assert_eq!([to(0x79, 1), to(0x79, 2), to(0x79, 3)], [Some(0x1D), Some(0x23), Some(0x49)]);
        assert_eq!(to(0x24, 1), None);
        assert_eq!(to(0x23, 0), None);
    }
}

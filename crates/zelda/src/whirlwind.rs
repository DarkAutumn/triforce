//! The recorder's whirlwind on the overworld (round 26; `docs/routes/late-mechanics.md` §2.9, zelda-asm/docs/items.md
//! "Recorder"): which way Link must face and how many times he must play for it to set him down in a given landing
//! room, read from the game's own counter.
//!
//! Every overworld play in mode 5 (but in Q1 room 0x42, the pond) first steps `TeleportingLevelIndex` (`$523`):
//! +1 facing right or up, -1 facing left or down, then on the same way past the levels whose triforce piece Link
//! lacks (asm:Whirlwind_Summon, asm:Whirlwind_StepLevelIndex). Only the first play of a room entry makes a whirlwind
//! (`IsWhirlwindSummoned` `$508`, cleared on entry); a later play before the pickup still steps the index, and the
//! destination is the index's level at the pickup (asm:Whirlwind_Update_Full). The index is never cleared but at
//! power on, so every earlier play counts: the plays are computed from it, never assumed.

use crate::enums::Direction;
use crate::game::GameView;

/// `TeleportingLevelIndex`: the whirlwind's destination level - 1 (used AND 7).
pub const LEVEL_INDEX: u16 = 0x523;
/// `IsWhirlwindSummoned`: a whirlwind was made in this room entry.
pub const SUMMONED: u16 = 0x508;
/// `WhirlwindTeleportingState`: 0 idle, 1 carrying Link away, 2 setting him down.
pub const TELEPORTING: u16 = 0x522;
/// `InvTriforce`: bit `level - 1` per piece.
const INV_TRIFORCE: u16 = 0x671;
/// `ObjInvincibilityTimer` of Link: counts of two frames he can't be touched for after a hit.
const INVINCIBILITY: u16 = 0x4F0;
/// Pixels the whirlwind moves right a frame, and the farthest its touch reaches (less than 9 on either axis).
const SPEED: i32 = 2;
const TOUCH: i32 = 8;
/// The most frames the block clip into the water beside a dock takes from its zone (with its back-off).
const CLIP_FRAMES: i32 = 30;
const FRAME_COUNTER: u16 = 0x15;
/// `ObjShoveDistance` of Link: pixels a hit still pushes him.
const SHOVE_DISTANCE: u16 = 0xD3;
const OBJ_TIMER: u16 = 0x28;
const OBJ_METASTATE: u16 = 0x405;
/// Object type of the whirlwind (asm:Whirlwind_SetUp).
pub const OBJ_WHIRLWIND: u8 = 0x2E;
const OBJ_TYPE: u16 = 0x34F;

/// The index after one play facing up or right (`up`) or down or left, with `triforce` the pieces held
/// (asm:Whirlwind_Summon's loop). Without any piece the index steps once.
pub fn step_index(index: u8, triforce: u8, up: bool) -> u8 {
    let step = |i: u8| if up { i.wrapping_add(1) } else { i.wrapping_sub(1) };
    let mut i = step(index);
    if triforce == 0 {
        return i;
    }
    while triforce & (1 << (i & 7)) == 0 {
        i = step(i);
    }
    i
}

/// Facing bits ([`Direction::value`]) that step the index up (right, up) and down (left, down).
pub const FACING_UP: u8 = Direction::E.value() | Direction::N.value();
pub const FACING_DOWN: u8 = Direction::W.value() | Direction::S.value();

/// The fewest plays that leave the index on `level` (1-8) with a whirlwind out, and the facings ([`FACING_UP`],
/// [`FACING_DOWN`], or both) whose play starts such a sequence; (0, 0) when the index is there and a whirlwind is
/// already out (`summoned`). A whirlwind not yet summoned needs at least one play (the first makes it, and steps the
/// index). None without the level's piece.
pub fn plays(index: u8, triforce: u8, summoned: bool, level: u8) -> Option<(u32, u8)> {
    let target = level.checked_sub(1)? & 7;
    if triforce & (1 << target) == 0 {
        return None;
    }
    if summoned && index & 7 == target {
        return Some((0, 0));
    }
    // Breadth first over the index (mod 8), remembering the facing of each sequence's first play.
    let mut best: Option<(u32, u8)> = None;
    let mut frontier: Vec<(u8, u8)> = [(true, FACING_UP), (false, FACING_DOWN)]
        .into_iter()
        .map(|(up, facing)| (step_index(index, triforce, up) & 7, facing))
        .collect();
    for n in 1..=16u32 {
        for &(i, facing) in &frontier {
            if i == target {
                let (_, bits) = best.get_or_insert((n, 0));
                *bits |= facing;
            }
        }
        if best.is_some() {
            return best;
        }
        frontier = frontier
            .iter()
            .flat_map(|&(i, facing)| [true, false].map(|up| (step_index(i, triforce, up) & 7, facing)))
            .collect();
        frontier.sort_unstable();
        frontier.dedup();
    }
    None
}

/// The object slot of `state`'s room's whirlwind, if one is out.
fn whirlwind_slot(state: &GameView) -> Option<u16> {
    (1..=11u16).find(|&slot| state.peek(OBJ_TYPE + slot) == OBJ_WHIRLWIND)
}

/// Where the whirlwind of `state`'s room is (its position), if one is out.
pub fn whirlwind(state: &GameView) -> Option<(i32, i32)> {
    whirlwind_slot(state).map(|slot| (state.peek(0x70 + slot) as i32, state.peek(0x84 + slot) as i32))
}

/// What the whirlwind wants of Link in `state` for it to set him down in the landing room of `level`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// Play the recorder `plays` more times, the next one facing one of `facings`.
    Play { plays: u32, facings: u8 },
    /// Stand still on the row of the whirlwind coming at him (`row`: its Y).
    Wait { row: i32 },
    /// Being carried off.
    Carried,
    /// The room's whirlwind was made and has gone (Link was hurt, held the clock or moved off its row): none again
    /// until the room is entered again (`IsWhirlwindSummoned`).
    Missed,
    /// Link lacks the level's piece: no whirlwind goes there.
    Never,
}

/// The room's whirlwind was made and has gone without Link ([`Plan::Missed`], whatever level it went to): the play
/// set `IsWhirlwindSummoned`, no whirlwind object is left (it left the screen at X `$F0`, asm:Whirlwind_Update_Full
/// @CheckRightEdge) and none is carrying him. Nothing makes another until the room is entered again
/// (asm:Whirlwind_Summon@MakeWhirlwind returns while the flag is set; asm:Room_EnterCommon zeroes it with the rest
/// of `$300`-`$51F`), so the step's warp is lost for this visit. Not so: the play's own frame (the flag and the
/// object are made in one call), the spawn cloud (the type is `$2E` already), the carry after the object is
/// destroyed at the edge (`WhirlwindTeleportingState` 1 until the room changes), the landing room (the flag is zero
/// there), and a play that made no whirlwind for want of a free slot (the flag stays zero: the plays are still to
/// make).
pub fn missed(state: &GameView) -> bool {
    state.peek(TELEPORTING) == 0 && state.peek(SUMMONED) != 0 && whirlwind(state).is_none()
}

/// The [`Plan`] in `state` (an overworld room in play) for the landing room of `level`.
pub fn plan(state: &GameView, level: u8) -> Plan {
    if state.peek(TELEPORTING) != 0 {
        return Plan::Carried;
    }
    let summoned = state.peek(SUMMONED) != 0;
    let out = whirlwind(state);
    if missed(state) {
        return Plan::Missed;
    }
    match plays(state.peek(LEVEL_INDEX), state.peek(INV_TRIFORCE), summoned, level) {
        None => Plan::Never,
        Some((0, _)) => Plan::Wait { row: out.map_or(state.link.position.y, |(_, y)| y) },
        Some((plays, facings)) => Plan::Play { plays, facings },
    }
}

/// The [`Plan`] of a dock warp ([`Warp::Dock`]) in `state`, a dock room: [`plan`]'s, but [`Plan::Missed`] as soon as
/// the whirlwind that is out can no longer carry Link over the dock's trigger ([`over_the_dock`]). Picked up anywhere
/// else it sets him down at the level's own door, off the route: until 2.1.0.0 a Link whom a Zora's shot had knocked
/// out of the water was sent back onto the whirlwind's row by [`Plan::Wait`], up the dock, and carried to 0x42 (7 of
/// 1,900 games).
pub fn dock_plan(state: &GameView, level: u8) -> Plan {
    let plan = plan(state, level);
    match whirlwind_slot(state) {
        Some(slot) if matches!(plan, Plan::Play { .. } | Plan::Wait { .. }) && !over_the_dock(state, slot) => {
            Plan::Missed
        }
        _ => plan,
    }
}

/// The whirlwind out in slot `slot` can pick Link up in the water on the dock's row, W of the dock's trigger, where the
/// raft's ride turns him up into the landing room: he stays there if he is there, else he goes back to it (the walk to
/// the clip's zone, the block clip) and is in place by the first touch. The whirlwind stands in its spawn cloud
/// ([`cloud_frames`]), then moves 2 pixels a frame (asm:Whirlwind_Update_Full), and its touch reaches less than 9
/// pixels; the touch test reports nothing while Link is invincible. A hit's 24 counts last until X `$60`, 0x3f's dock
/// itself: a hit once the whirlwind moves loses the warp there; at 0x55 (dock X `$80`) he can come back.
fn over_the_dock(state: &GameView, slot: u16) -> bool {
    use crate::clips;
    let (Some((dock_x, row)), Some((spot_x, _))) = (state.room().dock(), clips::dock_spot(state.room())) else {
        return false;
    };
    let (link_x, mut link_y) = (state.link.position.x, state.link.position.y);
    // A shove goes on 4 pixels a frame: S out of the water, E onto the dock; N and W the water holds him.
    let shove = state.var(crate::Var::LinkShoveDir) as u8 & 0x0F;
    let mut shoved = 0;
    if shove == Direction::S.value() {
        shoved = i32::from(state.peek(SHOVE_DISTANCE)) / 4;
        link_y += 4 * shoved;
    }
    let held = [0, Direction::N.value(), Direction::W.value()].contains(&shove);
    let (at, delay) = if clips::on_dock_spot(state) && held {
        (link_x, 0)
    } else if clips::dock_clip_target(state).is_some() {
        (link_x, CLIP_FRAMES)
    } else {
        // Three pixels in two frames to the zone, which reaches 24 below the dock's row.
        let walk = (link_x - spot_x).abs() + (link_y - row - 24).max(0);
        (spot_x, shoved + CLIP_FRAMES + (walk * 2 + 2) / 3)
    };
    let (x, cloud) = (i32::from(state.peek(0x70 + slot)), cloud_frames(state, slot));
    let near = cloud + (at - TOUCH - x + 1).max(0) / SPEED;
    let touch = invincible_frames(state).max(near).max(1);
    touch >= delay && x + SPEED * (touch - cloud).max(0) <= (dock_x - SPEED).min(at + TOUCH)
}

/// The frame from now on which Link can be touched again: `$4F0` goes down on the frames whose `FrameCounter` is even
/// (asm:Obj_DecInvincibilityTimer), before the whirlwind's update of the same frame.
fn invincible_frames(state: &GameView) -> i32 {
    let count = i32::from(state.peek(INVINCIBILITY));
    if count == 0 { 0 } else { 2 * count - i32::from(state.peek(FRAME_COUNTER) & 1) }
}

/// The frames the object in `slot` still stands in its spawn cloud (asm:Obj_AnimateMetastate: `ObjMetastate` 1 to 3,
/// the step's `ObjTimer`, 6 frames for each step after it).
fn cloud_frames(state: &GameView, slot: u16) -> i32 {
    match state.peek(OBJ_METASTATE + slot) {
        step @ 1..=3 => i32::from(state.peek(OBJ_TIMER + slot)) + 6 * (3 - i32::from(step)),
        _ => 0,
    }
}

/// The dock warp's whirlwind is lost ([`dock_plan`]) and has not yet passed the dock: Link on the dock would still be
/// picked up by it.
pub fn dock_unsafe(state: &GameView) -> bool {
    let Some((dock_x, _)) = state.room().dock() else { return false };
    whirlwind(state).is_some_and(|(x, _)| x <= dock_x + TOUCH)
}

/// What the engine plays of the route's whirlwind step in Link's room (`crate::Session::set_warp`, the step's level
/// from `crate::objectives::GameCompletion::warp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Warp {
    /// A dock warp (round 36, docs/routes/d3first.md "The wrong warps"): RECORDER in the water on the dock's row plays
    /// every play the index needs and waits for the pickup (`Executor::run_warp`). `unaided` (round 40, routes.yaml
    /// `macros: {unaided_docks: true}`): the mask offers the plays beside the family's own actions (the session's
    /// `unaided_dock_mask`); off, it leaves the play alone and gives way to a monster or a shot (`dock_warp_mask`).
    Dock { level: u8, unaided: bool },
    /// The whirlwind macro (round 40, routes.yaml `macros: {whirlwinds: [...]}`; decisions 2026-11-23 "The fresh
    /// generation's design calls"): RECORDER, offered wherever [`macro_facing`] finds the sequence playable from where
    /// Link stands, turns him to that facing, plays every play the index needs and waits for the pickup
    /// (`Executor::run_warp`), whatever the monsters do.
    Whirlwind { level: u8 },
}

/// The facing the whirlwind macro ([`Warp::Whirlwind`]) plays its first play with in `state`, if the sequence can be
/// played from where Link stands: the plays are still to make ([`Plan::Play`]), the recorder can be played, and a
/// facing that starts the sequence is reached and its B press goes through (`crate::attack::plan`, the input model:
/// Link's position, facing and the border bands, never a monster or a shot). Link's own facing when it starts the
/// sequence (no turn), else the one of the fewest turn frames, horizontal first (a turn left or right keeps the
/// whirlwind's row and never walks into a cave mouth).
pub fn macro_facing(state: &GameView, level: u8) -> Option<Direction> {
    let Plan::Play { facings, .. } = plan(state, level) else { return None };
    if state.level() != 0 || !crate::actions::recorder_playable(state) {
        return None;
    }
    let facing = state.link.direction;
    if facings & facing.value() != 0 {
        return Some(facing);
    }
    [Direction::E, Direction::W, Direction::N, Direction::S]
        .into_iter()
        .filter(|d| facings & d.value() != 0)
        .filter_map(|d| crate::attack::plan(state, crate::ActionKind::Recorder, d).map(|frames| (frames, d)))
        .min_by_key(|&(frames, _)| frames)
        .map(|(_, d)| d)
}

/// Whether the whirlwind's plays, the first of them facing one of `facings`, start for Link as `link` has him (his
/// place and facing, never what holds him for the moment), as [`macro_facing`] judges it for where he stands.
pub fn starts_at(state: &GameView, link: crate::attack::Link, facings: u8) -> bool {
    let link = crate::attack::Link { paralyzed: false, shoved: false, state: 0, ..link };
    let plays = |d| crate::attack::plan_at(state, crate::ActionKind::Recorder, d, link).is_some();
    let turns = |d: Direction| facings & d.value() != 0 && plays(d);
    plays(Direction::None) && (facings & link.dir != 0 || Direction::CARDINALS.into_iter().any(turns))
}

/// The facing a dock warp's first play ([`Warp::Dock`], Link in the water on the dock's row) is made with in
/// `state`: Link's own when it starts a sequence of the fewest plays ([`plays`]), else N for a step up or W for a step
/// down, as `Executor::run_warp` turns him before each later play (the water ahead blocks both: the turn moves him
/// not; S and E would). None when no play is to be made, the recorder can't be played, or the turn can't be made
/// (`crate::attack::plan`: Link shoved or held). Played with his own facing whatever it was, a first play facing S at
/// 0x3f (Link knocked round by a hit) stepped `TeleportingLevelIndex` down: the macro's two plays left it short of
/// Level 7 and the whirlwind set him down in 0x77 (CaveReentry, Dec 17: 3 of 221 teachers' games).
pub fn dock_facing(state: &GameView, level: u8) -> Option<Direction> {
    let Plan::Play { facings, .. } = dock_plan(state, level) else { return None };
    if state.level() != 0 || !crate::actions::recorder_playable(state) {
        return None;
    }
    let facing = state.link.direction;
    if facings & facing.value() != 0 {
        return Some(facing);
    }
    let turn = if facings & FACING_UP != 0 { Direction::N } else { Direction::W };
    crate::attack::plan(state, crate::ActionKind::Recorder, turn).map(|_| turn)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pieces 1-5 (the D5 triforce taken).
    const D5: u8 = 0b1_1111;

    /// late-mechanics.md §2.9's arithmetic, and Walks26's walk (round 26: from 0x0b with the index 0, one play facing
    /// down lands in 0x0b itself, two in 0x45; facing up one in 0x3c, two in 0x74).
    #[test]
    fn plays_step_past_missing_pieces() {
        assert_eq!(step_index(0, D5, false) & 7, 4, "0 -> 7 (L8 missing) -> 6 -> 5 -> 4 (L5)");
        assert_eq!(step_index(0, D5, false), 0xFC, "the raw index the game keeps");
        assert_eq!(step_index(0xFC, D5, false) & 7, 3, "L4: 0x45");
        assert_eq!(step_index(0, D5, true) & 7, 1, "L2: 0x3c");
        assert_eq!(step_index(1, D5, true) & 7, 2, "L3: 0x74");
        // After D6 (pieces 1-7, index 3) two plays down reach L2 (0x3c); after D8 (all, index 1) one reaches L1.
        assert_eq!(step_index(step_index(3, 0x7F, false), 0x7F, false) & 7, 1);
        assert_eq!(step_index(1, 0xFF, false) & 7, 0);
        assert_eq!(step_index(5, 0, true), 6, "no piece: one step, nothing appears");
    }

    #[test]
    fn plans_count_from_the_index() {
        // Out of Dungeon 5, index 0: two plays facing down (up takes three: 1, 2, 3).
        assert_eq!(plays(0, D5, false, 4), Some((2, FACING_DOWN)));
        // One play made (index 4, the whirlwind out): one more, down.
        assert_eq!(plays(0xFC, D5, true, 4), Some((1, FACING_DOWN)));
        // Both made: none, wait for it.
        assert_eq!(plays(0xFB, D5, true, 4), Some((0, 0)));
        // A stray overworld play facing up earlier (index 1): three down (0, 4, 3) or two up (2, 3).
        assert_eq!(plays(1, D5, false, 4), Some((2, FACING_UP)));
        // At the level already with no whirlwind out: away and back, either way first.
        assert_eq!(plays(3, D5, false, 4), Some((2, FACING_UP | FACING_DOWN)));
        // Without the level's piece: never.
        assert_eq!(plays(0, D5, false, 7), None);
    }

    /// [`missed`] on the bytes it reads (the cases of the play, FableDockWarps' review, Dec 19): only a summoned
    /// whirlwind that is gone with Link not carried.
    #[test]
    fn a_whirlwind_is_missed_only_once_it_is_gone_without_link() {
        use crate::tables::RAM_SIZE;
        let view = |summoned: u8, teleporting: u8, slot: Option<u16>| {
            let mut ram = [0u8; RAM_SIZE];
            ram[0x12] = 5;
            ram[SUMMONED as usize] = summoned;
            ram[TELEPORTING as usize] = teleporting;
            if let Some(slot) = slot {
                ram[(OBJ_TYPE + slot) as usize] = OBJ_WHIRLWIND;
            }
            GameView::new(&ram, 0, false, std::sync::Arc::new(crate::GameMap::builtin()))
        };
        assert!(!missed(&view(0, 0, None)), "no play yet (or no free slot for its whirlwind)");
        assert!(!missed(&view(1, 0, Some(11))), "made this frame, in its spawn cloud or on its way: slot 11");
        assert!(!missed(&view(1, 0, Some(1))), "on its way: slot 1");
        assert!(!missed(&view(1, 1, Some(4))), "carrying Link");
        assert!(!missed(&view(1, 1, None)), "carrying him still, the object destroyed at the edge");
        assert!(!missed(&view(0, 2, Some(9))), "the landing room: the flag zeroed on entry, the drop-off in slot 9");
        assert!(!missed(&view(0, 0, None)), "set down");
        assert!(missed(&view(1, 0, None)), "gone by: summoned, none out, Link not carried");
        assert_eq!(plan(&view(1, 0, None), 4), Plan::Missed);
        assert_eq!(plan(&view(1, 1, None), 4), Plan::Carried);
    }
}

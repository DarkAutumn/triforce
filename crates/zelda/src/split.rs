//! The split swing (action schema 5, docs/split-swing-design.md): a SWORD or BEAMS whose [`Form`] is `Split` presses A
//! facing the opposite of its direction d and turns to d mid-swing, so the blade sweeps both sides and the beam
//! leaves toward d. Here: the swing's clock read from the game, the turn rule the executor plays, the mask's rule, and
//! the sides a step's hits count for (the critic's proportional price).
//!
//! The mechanics (`crates/zelda/tests/split_swing.rs`; zelda-asm `items.md` "Animation and state values"):
//! asm:Link_HandleInput turns Link in every state, his update runs before the sword's slot `$0D`, and the sword takes
//! his facing every frame (asm:Sword_UpdateSwordOrRod), so a turn pressed on swing frame t puts the blade on the new
//! side on frame t. The blade hits only in its state 2 (frames 4-11); the beam is made on frame 12 in the facing of that
//! frame (asm:Link_PlaceWeaponAhead). On the floor Link can't move while his state is `$1x` (asm:Walker_Move), so the
//! turn costs nothing there.
//!
//! **The turn rule** ([`turn_now`]): on the frame after the swing's first hit on the side it started on, no earlier
//! than [`EARLIEST_TURN`]; with no hit there, on [`LAST_TURN`] (11: the blade's last hitting frame, the beam made on 12
//! leaving the new way), so a split that misses its first side still lands the second (the owner, Dec 13).

use crate::actions::{ActionMask, Form};
use crate::enums::{ActionKind, Direction};
use crate::game::GameView;
use crate::vars::Var;

/// The earliest turn: the blade's first hitting frame (4) is the first side's.
pub const EARLIEST_TURN: u32 = 5;
/// The last turn that still hits the second side: the blade's last hitting frame, and the beam made on 12 still
/// leaves the new way.
pub const LAST_TURN: u32 = 11;
/// The last turn of the wand's own split: the frame its magic shot is made on, the last that still sends something the
/// new way.
pub const LAST_ROD_TURN: u32 = 12;
/// The swing frame the beam (or the magic shot) is made on, in the facing of that frame.
pub const SHOT_FRAME: u32 = 12;

/// The game mode the split is refused in: the shortcut cave (its stairs a warp on a grid point; not measured). An
/// ordinary cave (mode `$B`) works wherever the swing starts (`split_places.rs` `the_split_in_a_cave`), and so do the
/// cellars (mode 9): the audit's 12,164 cellar pairs worked but for 3 where the plain swing alone was hit (5.4).
const MODE_CAVE_SHORTCUT: u8 = 0x0C;

/// Slot `$0D`'s state (asm:ObjState + `$0D`) and animation counter (asm:ObjAnimCounter + `$0D`).
const SWORD_STATE: usize = 0xB9;
const SWORD_COUNTER: usize = 0x3D0 + 0x0D;
/// The same of slot `$12`, the wand's.
const ROD_STATE: usize = 0xBE;
const ROD_COUNTER: usize = 0x3D0 + 0x12;

/// The sword swing's frame (0: the frame its press was read) from slot `$0D`'s state and counter, None with no swing
/// out. The counter is loaded 5 by the wield and counted once that frame (state 1 shows on frames 0-3), then 8 for
/// state 2 (frames 4-11), 1 each for states 3-5 (12-14) (asm:Sword_Wield, asm:Sword_UpdateSwordOrRod). The game's own
/// clock: a lag frame advances neither.
pub fn swing_frame(ram: &[u8]) -> Option<u32> {
    frame_of(ram[SWORD_STATE], ram[SWORD_COUNTER])
}

/// The wand's swing frame, from slot `$12`: its states are the blade's with bit 4 and 5 set (`$31`-`$35`), its counter
/// the same (asm:Rod_Wield, asm:Sword_UpdateSwordOrRod). None with no swing out (an arrow's states are below `$30`).
pub fn rod_frame(ram: &[u8]) -> Option<u32> {
    let state = ram[ROD_STATE];
    if state & 0xF0 != 0x30 { None } else { frame_of(state & 0x0F, ram[ROD_COUNTER]) }
}

fn frame_of(state: u8, counter: u8) -> Option<u32> {
    let counter = u32::from(counter);
    match state {
        1 => Some(4u32.saturating_sub(counter)),
        2 => Some(12u32.saturating_sub(counter)),
        3 => Some(12),
        4 => Some(13),
        5 => Some(14),
        _ => None,
    }
}

/// Link's state (asm:ObjState + 0) and animation counter (asm:ObjAnimCounter + 0): his use state (`$1x`) zeroes his
/// moving direction (asm:Walker_Move reads the state the frame starts with), so a turn pressed then can't move him.
const LINK_STATE: usize = 0xAC;
const LINK_COUNTER: usize = 0x3D0;

/// The turn is pressed on the next frame (`ram` as the last frame ended): only while Link's use state locks his
/// movement, and on a sword swing frame up to the shot's (past it the turn sends nothing the new way); there when the
/// first side was hit (`first_side_hit`) and the frame is [`EARLIEST_TURN`] or later, when it is [`LAST_TURN`] or
/// later, or when it is the last locked frame (state `$11` with the counter at 1: the next state change ends the lock),
/// whatever the frame: before frame 5 that makes the swing a plain one toward the action's direction, its beam that
/// way too, better than no turn at all. The audit (docs/split-swing-design.md 5.4) found Link already out of the lock
/// on swing frame 11 in 415 of its pairs, where the turn walked him 1-2 pixels: there the turn is not pressed, or comes
/// on the last locked frame.
pub fn turn_now(ram: &[u8], first_side_hit: bool) -> bool {
    turn_at(ram, swing_frame(ram), first_side_hit, LAST_TURN)
}

/// The turn rule of a split swing with the wand in it (docs/wand-swing-study.md, section 3): with the sword it is the
/// sword's own rule ([`turn_now`], `first_side_hit` the blade's hit: the rod's box is the blade's, and the frame
/// after the blade's hit lets the rod hit first); the wand alone turns on [`LAST_ROD_TURN`] at the latest.
pub fn turn_now_with_wand(ram: &[u8], sword: bool, first_side_hit: bool) -> bool {
    if sword { turn_now(ram, first_side_hit) } else { turn_at(ram, rod_frame(ram), first_side_hit, LAST_ROD_TURN) }
}

fn turn_at(ram: &[u8], frame: Option<u32>, first_side_hit: bool, last: u32) -> bool {
    let Some(next) = frame.map(|f| f + 1) else { return false };
    let state = ram[LINK_STATE];
    if state & 0xF0 != 0x10 || next > SHOT_FRAME {
        return false;
    }
    let last_locked = state == 0x11 && ram[LINK_COUNTER] == 1;
    next >= last || last_locked || (next >= EARLIEST_TURN && first_side_hit)
}

/// How far off a doorway's line (X `$78` for the N and S doors, Y `$8D` for W and E) the door still takes Link at
/// the room's bound: the audit found door faults up to 4 pixels off and none from 5 (docs/split-swing-design.md 5.3);
/// a grid step's margin.
const DOOR_LINE_SLACK: i32 = 7;

/// Why the split isn't offered for a kind whose plain swing is ([`refusal`]): one reason, the first that holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Refusal {
    /// A Like-Like holds Link or his knockback runs: the game reads no direction, so the turn never happens.
    CantTurn,
    /// In a dungeon doorway, or at the room's bound within [`DOOR_LINE_SLACK`] of a doorway's line: the turn toward the
    /// door steps Link into it (walks him through while held), spends a key on a locked door, or leaves by a bombed
    /// hole.
    Door,
    /// Near the laid ladder's ends (distance from its point outside [`LADDER_SPLIT`]: the turn's step puts the ladder
    /// away or lays it again), across it off its grid line (the turn reverses), or beside water with the step-ladder
    /// where the press or the turn would lay it and step Link onto it.
    Ladder,
    /// In the shortcut cave ([`MODE_CAVE_SHORTCUT`]).
    Cave,
    /// A direction the plain swing offers can't be pressed facing the other way (the split starts facing it).
    Press,
    /// A lying clock the blade would take on the side the split starts on (the clock fence).
    Clock,
}

impl Refusal {
    pub const fn name(self) -> &'static str {
        match self {
            Refusal::CantTurn => "cant-turn",
            Refusal::Door => "door",
            Refusal::Ladder => "ladder",
            Refusal::Cave => "cave",
            Refusal::Press => "press",
            Refusal::Clock => "clock",
        }
    }
}

/// Link stands in a dungeon doorway, or at the room's bound on a door's side within [`DOOR_LINE_SLACK`] of its line:
/// Y at or above `$5D` (N) or at or below `$BD` (S) with X within the slack of `$78`; X at or left of `$20` (W) or at
/// or right of `$CF` (E) with Y within the slack of `$8D` (asm:Doorway_CheckLink, the bounds asm:Walker_Move
/// keeps: X `$20`-`$D0`, Y `$5D`-`$BD`). Measured: `split_places.rs` `the_split_at_dungeon_doors` and
/// `the_split_at_locked_shut_and_bombed_doors`; on the line 1 pixel in from the bound or more, nothing (5.3). A cellar
/// has no doors (the audit, run 6: 660 cellar pairs refused here that worked).
pub fn near_door(state: &GameView) -> bool {
    if state.level() == 0 || state.in_cellar() {
        return false;
    }
    if state.var(Var::DoorwayDir) != 0 {
        return true;
    }
    let (x, y) = (state.link.position.x, state.link.position.y);
    ((x - 0x78).abs() <= DOOR_LINE_SLACK && (y <= 0x5D || y >= 0xBD))
        || ((y - 0x8D).abs() <= DOOR_LINE_SLACK && (x <= 0x20 || x >= 0xCF))
}

/// Link's distance from the laid ladder's point ([`GameView::ladder_line`]'s offset, either sign) where the split is
/// offered: along the ladder the turn steps him 1-2 pixels and the ladder stays; at 14-16 (the floor beside the water,
/// for a ladder laid S, W or E) the step puts it away or lays it again, and at 0-1 it may not step
/// (`split_places.rs` `the_split_on_the_laid_ladder`, the owner's Dec 13 call: the step is harmless). A ladder laid N
/// is laid 8 pixels on, so its near end's floor is at -8..-2: offered, and measured to keep the ladder
/// (`split_directions.rs` `the_split_along_the_laid_ladder_away_from_its_ends`).
pub const LADDER_SPLIT: std::ops::RangeInclusive<i32> = 2..=13;

/// On the laid ladder, why the split isn't offered for `directions`: Link off the ladder's line or near its ends, or a
/// direction across the ladder more than a pixel off its grid line (the turn becomes a reversal and steps him back).
fn ladder_refuses(state: &GameView, mut directions: impl Iterator<Item = Direction>) -> bool {
    let Some((heading, offset, _)) = state.ladder_line() else { return true };
    if !LADDER_SPLIT.contains(&offset.abs()) {
        return true;
    }
    let vertical = |d: Direction| matches!(d, Direction::N | Direction::S);
    let (x, y) = (state.link.position.x, state.link.position.y);
    let along = if vertical(heading) { (y - 5).rem_euclid(8) } else { x.rem_euclid(8) };
    directions.any(|d| vertical(d) != vertical(heading) && !matches!(along, 0 | 1 | 7))
}

/// Why `kind`'s split isn't offered in `state` with `mask` (the plain swing's directions) and the fenced `clocks`;
/// None where it is.
pub fn refusal(mask: &ActionMask, state: &GameView, kind: ActionKind, clocks: &[(i32, i32)]) -> Option<Refusal> {
    if state.link_held() || state.var(Var::LinkShoveDir) != 0 {
        return Some(Refusal::CantTurn);
    }
    if state.mode() == MODE_CAVE_SHORTCUT {
        return Some(Refusal::Cave);
    }
    let on_ladder = state.var(Var::LadderSlot) != 0;
    if on_ladder && ladder_refuses(state, mask.directions(kind).into_iter()) {
        return Some(Refusal::Ladder);
    }
    if near_door(state) {
        return Some(Refusal::Door);
    }
    // Beside water with the step-ladder, a turn (or the press) toward it lays the ladder and steps Link onto it. Off a
    // grid point the game's own test may run from the grid point beside him (the audit: 4:0x31 at X 135, one pixel off
    // the 136 column, laid it facing S where (135, 101) itself tests dry): his place and the grid points around it.
    // On the ladder its own rules move him (`ladder_refuses`).
    let (x, y) = (state.link.position.x, state.link.position.y);
    let (gx, gy) = (x - x.rem_euclid(8), y - (y - 5).rem_euclid(8));
    let places = [(x, y), (gx, gy), (gx + 8, gy), (gx, gy + 8), (gx + 8, gy + 8)];
    // A grid point 8 pixels on only on an axis Link is off the grid on.
    let near = |&&(px, py): &&(i32, i32)| (px == x || px == gx || x != gx) && (py == y || py == gy || y != gy);
    let lays = |d: Direction| places.iter().filter(near).any(|&(px, py)| state.lays_ladder(px, py, d));
    for d in mask.directions(kind) {
        if !on_ladder && (lays(d) || lays(d.opposite())) {
            return Some(Refusal::Ladder);
        }
        let Some(at) = crate::attack::press_link(state, kind, d.opposite()) else {
            return Some(Refusal::Press);
        };
        let at = (i32::from(at.x), i32::from(at.y));
        if clocks.iter().any(|&c| crate::game::swing_takes(at, c, d.opposite())) {
            return Some(Refusal::Clock);
        }
    }
    None
}

/// Offers SWORD's and BEAMS' split ([`ActionMask::allow_split`]) wherever their plain swing is offered and
/// [`refusal`] finds nothing. Run last on a mask: the split is offered for a kind, not a direction, so it holds for
/// every direction the kind is offered in. Where the wand's form is on the kind (`crate::wand::allow_forms`) its split
/// is offered too, if B gets through facing the other way; alone where the wand is alone, the sword blocked.
pub fn allow_splits(mask: &mut ActionMask, state: &GameView, clocks: &[(i32, i32)]) {
    for kind in [ActionKind::Sword, ActionKind::Beams] {
        if !mask.kind[kind.index()] || refusal(mask, state, kind, clocks).is_some() {
            continue;
        }
        let forms = mask.forms(kind);
        if forms.contains(&Form::Plain) {
            mask.allow_split(kind);
        }
        let turns = |d: Direction| crate::attack::plan_wand(state, d.opposite()).is_some();
        if forms.contains(&Form::Wand) && mask.directions(kind).into_iter().all(turns) {
            mask.allow_form(kind, Form::WandSplit);
        }
    }
}

/// What the executor did with a split: when Link first faced the action's direction (None: the turn never landed by
/// the swing's end, a knockback or a dropped press).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SplitPlay {
    /// The turn: the swing frame (0: the press) and the real frame (`Machine::frame`) Link first faced the way.
    pub turn: Option<(u32, u64)>,
}

impl SplitPlay {
    /// The shot (beam or magic shot, made on frame 12 in that frame's facing) left toward the second side.
    pub fn shot_second(&self) -> bool {
        self.turn.is_some_and(|(t, _)| t <= SHOT_FRAME)
    }

    /// A drop on real frame `frame` (a melee hit) counts for the second side: on or after the turn's frame.
    pub fn second_side(&self, frame: u64) -> bool {
        self.turn.is_some_and(|(_, at)| frame >= at)
    }
}

//! The wand (the magic rod, B item slot 8) and the book: the swing, the magic shot it makes, and the fire the book
//! leaves where the shot ends (zelda-asm `items.md` "Magic Rod and Book"). A 100% run's item: SWORD's and BEAMS' WAND
//! forms (action schema 6), offered only in a task with `items: {wand: true}` ([`allow_forms`]); the executor plays them
//! by buttons ([`crate::executor::Executor::execute_wand`], the press of [`crate::attack::next_wand`]), the
//! look-ahead credits its shot and the book's fire to the step that swung (`crate::change`), and the ledger attributes
//! the fire to that shot (`crate::ledger`). Arithmetic on the state here: no emulator step, nothing looked ahead.
//!
//! - **The swing** (asm:Rod_Wield, asm:Sword_UpdateSwordOrRod): B with slot 8 selected, Link's state 0 and slot `$12`
//!   free puts the rod in `$12` on the sword's timetable: `$31` frames 0-3, `$32` 4-11, `$33` 12, `$34` 13, `$35` 14,
//!   free on 15 ([`swing_step`]). Unlike the sword it is tested in every state (asm:Arrow_CheckArrowOrRodVsMonster):
//!   damage `$20` of the sword's type 1, by the stab box (asm:Collision_CheckStabVsMonster) around the place the state
//!   puts it (asm:Sword_LinkToWeaponOffsetsX/Y, [`rod_at`]). In `$31` that place is over Link's head (behind him facing
//!   down or right). In `$35` the rod is not moved: it hits where `$34` left it. B is never blocked by a Bubble (only A
//!   is, asm:Link_HandleInput), and the swing costs nothing.
//! - **The shot** (asm:Sword_UpdateSwordOrRod@MakeMagicShot, asm:SwordShot_SetUpWithState): made on frame 12 unless a
//!   magic shot flies already (a sword shot there is overwritten), whatever Link's health: state `$80` in slot `$0E`,
//!   `$10` pixels ahead of Link in the facing he has then ([`shot_start`]; left or right outside `$14`-`$EB` it is
//!   dropped at once), q-speed `$A0` (2.5 pixels a frame, from the fraction slot `$0E` holds: [`shot_step`]). Slot `$0E`
//!   is updated before `$12`, so the shot first moves on frame 13. It flies over tiles and stops at the weapons' room
//!   bound or on the first monster whose middle is within `$0C` of its point ([`shot_touches`], the point turning with
//!   Link's facing), immune or not (asm:SwordShot_CheckMonsterCollision): damage `$20` of type `$10`.
//! - **The book's fire** (asm:SwordShot_HandleBlocked): where the shot stops, with the book (`InvBook`), a standing
//!   fire (state `$22`, `$4F` frames) in slot `$10`, else `$11` (with both busy a moving candle fire in `$11` is moved
//!   there instead; else none). It burns monsters within `$0E` of its middle for `$10` of type `$20`
//!   (asm:Bomb_CheckBombOrFireVsMonster) each time their flash ends, and Link for half a heart (asm:Fire_Update). It
//!   needs no candle and is no use of the blue one (`HasUsedCandle` is kept). It does not hit the monster the shot hit
//!   on that frame (its placement leaves the collision pass's middle X at `$F0`).
//!
//! What hurts which monster ([`hurts`]) is the game's invincibility mask by damage type plus the monsters whose own
//! collision code skips a slot (zelda-asm `enemies.md`): the Wizzrobes never test `$12`, Ganon tests only the sword and
//! a flying arrow, a Dodongo's general pass masks everything, Gohma only lets the arrow through; the Darknut parries
//! the swing and the shot from the front (asm:Damage_HandleWeaponHit@CheckDarknut) and masks the shot and the fire.

use crate::actions::{Action, ActionMask, Form};
use crate::attack;
use crate::contact;
use crate::enums::{ActionKind, Direction, SwordKind, enemy};
use crate::game::{Enemy, GameView};
use crate::tiles::Grid;
use crate::tables::{OBJ_DIRECTION, OBJ_POS_X, OBJ_POS_Y};
use crate::vars::Var;

/// `SelectedItemSlot` with the wand on B (asm:Link_WieldItem_JumpTable).
pub const SLOT: u8 = 8;
/// asm:InvRod, asm:InvBook.
pub const INV_ROD: u16 = Var::MagicRod.addr();
pub const INV_BOOK: u16 = Var::Book.addr();
/// Slot `$12`'s state (asm:ObjState + `$12`): the rod `$31`-`$35` (an arrow below `$30`).
pub const ADDR_ROD: u16 = Var::ArrowMagicAnimation.addr();
/// Slot `$0E`'s state: the magic shot `$80` (a sword shot `$10`, `$11`).
pub const ADDR_SHOT: u16 = Var::BeamAnimation.addr();
/// The magic shot's state.
pub const SHOT_STATE: u8 = 0x80;
/// The first state of the rod's swing; `$3x` in slot `$12` is the rod.
pub const ROD_FIRST: u8 = 0x31;
/// The standing fire's state; the book's starts there with [`FIRE_FRAMES`] on its timer.
pub const FIRE_STATE: u8 = 0x22;
/// Frames of the book's fire (asm:SwordShot_HandleBlocked `BookFireFrames`).
pub const FIRE_FRAMES: u32 = 0x4F;
/// The swing's frame on which the shot is made (the rod entering `$33`).
pub const SHOT_FRAME: u32 = 12;
/// The swing's frames: tested on 0-14, the slot free on 15.
pub const SWING_FRAMES: u32 = 15;
/// The magic shot's q-speed (asm:SwordShot_SetUpWithState `MagicShotQSpeed`): 2.5 pixels a frame.
pub const SHOT_QSPEED: u8 = 0xA0;
/// Pixels ahead of Link the shot starts.
const SHOT_AHEAD: u8 = 0x10;
/// A sideways shot starting outside `$14`-`$EB` is dropped at once.
const SHOT_MIN_X: u8 = 0x14;
const SHOT_MAX_X: u8 = 0xEC;
/// The hit tests: below these on both axes (asm:SwordShot_CheckMonsterCollision, asm:Bomb_CheckBombOrFireVsMonster,
/// asm:Collision_CheckStabVsMonster, asm:Fire_Update `FireContactRange`).
const SHOT_HIT: u8 = 0x0C;
const FIRE_HIT: u8 = 0x0E;
const STAB_ACROSS: u8 = 0x0C;
const STAB_ALONG: u8 = 0x10;
/// The frames a monster a weapon shoved stays untested (asm:Shove_Begin `MonsterInvincibleTime` `$10`, counted down
/// every second frame).
pub const MONSTER_FLASH_FRAMES: u32 = 0x20;
/// How far a weapon's hit pushes a monster (asm:Shove_Begin `$40`), and the frames until it walks again: one to start,
/// then 4 pixels a frame (asm:Shove_MovePixels).
const SHOVE_PIXELS: u32 = 0x40;
const SHOVE_FRAMES: u32 = 1 + SHOVE_PIXELS / 4;

/// A hit pushes this type: those whose update moves by asm:Walker_Move or calls asm:Shove_Update itself (the walkers,
/// Dodongo among them, Leevers, Tektites, the Peahat, the ghosts, the Armos and the Wallmaster). Any other stays, the
/// Pols Voice too, which hops by itself (asm:PolsVoice_Update). [`push`]: how far.
pub fn shoved(id: u8) -> bool {
    matches!(id, 0x01..=0x10 | 0x12..=0x15 | 0x17 | 0x1A | 0x1E | 0x21 | 0x22 | 0x27 | 0x28 | 0x2A | 0x30..=0x32)
}

/// asm:ObjInvincibilityMask, asm:ObjInvincibilityTimer.
const INVINCIBILITY_MASK: u16 = 0x4B2;
const INVINCIBILITY_TIMER: u16 = 0x4F0;
/// asm:ObjPosFrac of slot `$0E`: the shot keeps the fraction the slot last held (SwordShot_SetUpWithState sets none).
const SHOT_FRAC: u16 = 0x3A8 + 0x0E;
/// asm:ObjAttr: bit `$40` half width for the middle (asm:Obj_GetMiddle), bit `$20` no weapon tested
/// (asm:Collision_CheckMonsterVsWeaponsAndLink).
const OBJ_ATTR: u16 = 0x4BF;
const HALF_WIDTH: u8 = 0x40;
const UNTOUCHABLE: u8 = 0x20;
/// asm:IsRoomBrightening: 1 while a fire's light fades a dark room in, play frozen (asm:Mode5Play_Update).
const ROOM_BRIGHTENING: u16 = 0x51E;
/// asm:ObjHP.
const OBJ_HP: u16 = 0x485;
/// asm:ObjState, asm:ObjTimer (down 1 a frame), asm:ObjGridOffset, asm:ObjStunTimer; asm:InvClock.
const OBJ_STATE: usize = 0xAC;
const OBJ_TIMER: usize = 0x28;
const OBJ_GRID_OFFSET: usize = 0x394;
const OBJ_STUN: usize = 0x3D;
const INV_CLOCK: usize = 0x66C;
/// A candle's fire while it still moves, and the frames it then stands (asm:Fire_Update).
const FIRE_MOVES: u8 = 0x21;
const CANDLE_STANDS: u32 = 0x3F;
/// The swing's frames the blade hits on (its state 2); the rod hits on every one, before them too: the wind-up.
const BLADE_FRAMES: std::ops::Range<u32> = 4..12;

const RIGHT: u8 = 1;
const LEFT: u8 = 2;
const DOWN: u8 = 4;
const UP: u8 = 8;

/// The three ways the wand hurts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// The rod in slot `$12`.
    Swing,
    /// The magic shot in slot `$0E`.
    Shot,
    /// The book's fire in slot `$10` or `$11`.
    Fire,
}

impl Part {
    pub const ALL: [Part; 3] = [Part::Swing, Part::Shot, Part::Fire];

    /// Damage points (HP is in the same units: `$10` is one wooden sword hit).
    pub const fn damage(self) -> u8 {
        match self {
            Part::Swing | Part::Shot => 0x20,
            Part::Fire => 0x10,
        }
    }

    /// The damage type the invincibility mask is tested with (asm:Damage_HandleWeaponHit).
    pub const fn damage_type(self) -> u8 {
        match self {
            Part::Swing => 0x01,
            Part::Shot => 0x10,
            Part::Fire => 0x20,
        }
    }
}

/// Link holds the wand (`InvRod`; asm:Inv_FindAndSelectOccupiedSlot selects slot 8 only then).
pub fn holds_rod(view: &GameView) -> bool {
    view.peek(INV_ROD) != 0
}

/// Link holds the book (`InvBook`): a magic shot that ends leaves a fire.
pub fn holds_book(view: &GameView) -> bool {
    view.peek(INV_BOOK) != 0
}

/// The game would start a swing now or on the first frame it reads B again, as `GameView::weapon_ready` says of the
/// other B items: Link in his normal state or the `$31` tail of an item use, slot `$12` free (asm:Rod_Wield), the
/// wand held, and on B or the item sub-screen able to open to put it there (the mask's rule for every B item,
/// `crate::submenu::needs_selection`, `crate::submenu::can_open`). Not while a dark room brightens: a fire's light
/// (the book's first one in a dark room too) freezes play for its fade, input and all (asm:Mode5Play_Update,
/// asm:Candle_State1Brightening, `IsRoomBrightening` `$51E`).
pub fn ready(view: &GameView) -> bool {
    let reachable = view.peek(crate::submenu::ADDR_SELECTED_ITEM as u16) == SLOT || crate::submenu::can_open(view);
    holds_rod(view)
        && matches!(view.link.status, 0 | 0x31)
        && view.peek(ADDR_ROD) == 0
        && view.peek(ROOM_BRIGHTENING) == 0
        && reachable
}

/// A swing with the wand in it: B alone, or A and B on one frame (`sword`), each with an optional split turn
/// (`crate::split`), which starts facing away from `direction` and ends facing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WandSwing {
    pub direction: Direction,
    pub sword: bool,
    pub split: bool,
}

impl WandSwing {
    /// The wand alone in `direction`, no turn.
    pub fn plain(direction: Direction) -> WandSwing {
        WandSwing { direction, sword: false, split: false }
    }

    /// What an action in one of the wand's forms ([`Form::has_wand`]) presses: A and B on one frame. While a Bubble's
    /// touch blocks the sword the game reads B alone, and the wand swings by itself.
    pub fn of(action: &Action) -> WandSwing {
        WandSwing { direction: action.direction, sword: true, split: action.form.is_split() }
    }

    /// The way Link faces as he presses.
    pub fn pressed(self) -> Direction {
        if self.split { self.direction.opposite() } else { self.direction }
    }
}

/// The directions a swing can be made in by buttons from here ([`attack::plan_wand`]), when [`ready`].
pub fn directions(view: &GameView) -> Vec<Direction> {
    if !ready(view) {
        return Vec::new();
    }
    Direction::CARDINALS.into_iter().filter(|&d| attack::plan_wand(view, d).is_some()).collect()
}

/// Why the wand's forms aren't offered for a swing that is ([`refusal`]): one reason, the first that holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Refusal {
    /// Link holds no wand.
    NoRod,
    /// An arrow in slot `$12` keeps the rod out (asm:Rod_Wield).
    Slot,
    /// The wand isn't on B and the item sub-screen can't open, or a fire's light is fading the room in.
    Menu,
    /// The game drops B in a direction the swing is offered in (asm:Link_FilterInput's inner band), where A gets
    /// through: a form is offered for a kind, every direction it has.
    Press,
    /// Nothing in the room that the rod, the shot or the book's fire could hurt ([`useful`]).
    Useless,
}

impl Refusal {
    pub const fn name(self) -> &'static str {
        match self {
            Refusal::NoRod => "no-rod",
            Refusal::Slot => "slot",
            Refusal::Menu => "menu",
            Refusal::Press => "press",
            Refusal::Useless => "useless",
        }
    }
}

/// Some monster of the room could be hurt by the rod, the magic shot or, with the book held, its fire, going by its
/// type ([`hurts`]): a room of Wizzrobes alone has none, one Zol among them makes the choice the network's.
pub fn useful(view: &GameView) -> bool {
    let parts = if holds_book(view) { &Part::ALL[..] } else { &Part::ALL[..2] };
    view.enemies.iter().any(|e| !e.is_dying() && parts.iter().any(|&p| hurts(e.id, p)))
}

/// Why the wand's forms aren't offered beside `kind`'s plain swing in `state` with `mask` (its directions); None where
/// they are.
pub fn refusal(mask: &ActionMask, state: &GameView, kind: ActionKind) -> Option<Refusal> {
    if !holds_rod(state) {
        Some(Refusal::NoRod)
    } else if state.peek(ADDR_ROD) != 0 {
        Some(Refusal::Slot)
    } else if !ready(state) {
        Some(Refusal::Menu)
    } else if mask.directions(kind).into_iter().any(|d| attack::plan_wand(state, d).is_none()) {
        Some(Refusal::Press)
    } else if !useful(state) {
        Some(Refusal::Useless)
    } else {
        None
    }
}

/// While a Bubble's touch blocks the sword: SWORD with the wand's form alone, in every direction the buttons can make
/// the wand's swing, where SWORD would be offered (a monster, or an item to take) and the wand is of use: it hurts
/// something, or takes the item. Run before the rules that take directions away (the clock fence, a family's kinds).
pub fn offer_alone(mask: &mut ActionMask, state: &GameView) {
    let wanted = (state.has_active_enemies() && useful(state)) || !state.items.is_empty();
    if !state.is_sword_blocked() || state.sword() == SwordKind::None || !wanted {
        return;
    }
    for d in directions(state) {
        mask.allow(ActionKind::Sword, Some(d));
    }
    if mask.kind[ActionKind::Sword.index()] {
        mask.allow_wand(ActionKind::Sword, true);
    }
}

/// Offers the wand's form beside SWORD's and BEAMS' plain swing wherever [`refusal`] finds nothing. Run last on a mask,
/// before `crate::split::allow_splits`, which adds its split.
pub fn allow_forms(mask: &mut ActionMask, state: &GameView) {
    for kind in [ActionKind::Sword, ActionKind::Beams] {
        if mask.forms(kind).contains(&Form::Plain) && refusal(mask, state, kind).is_none() {
            mask.allow_wand(kind, false);
        }
    }
}

/// The invincibility mask a monster of type `id` writes (zelda-asm `enemies.md`: asm:Darknut_Init,
/// asm:Wizzrobe_DrawAndCheckCollisions, asm:PolsVoice_DrawAndCheckCollisions, asm:Aquamentus_Init,
/// asm:Manhandla_Init, asm:Gleeok_Init, asm:Gohma_Init, asm:Patra_Init, asm:Dodongo_CheckCollisionsStandardSize,
/// asm:Ganon_Init); 0 for the rest (the room entry zeroes it).
pub fn mask_of(id: u8) -> u8 {
    match id {
        enemy::RED_DARKNUT | enemy::BLUE_DARKNUT | enemy::BLUE_WIZZROBE | enemy::RED_WIZZROBE => 0xF6,
        enemy::POLS_VOICE
        | enemy::GLEEOK
        | enemy::GLEEOK2
        | enemy::GLEEOK3
        | enemy::GLEEOK4
        | enemy::PATRA
        | enemy::PATRA2
        | enemy::PATRA_CHILD1
        | enemy::PATRA_CHILD2 => 0xFE,
        enemy::AQUAMENTUS | enemy::MANHANDLA => 0xE2,
        enemy::BLUE_GOHMA | enemy::RED_GOHMA => 0xFB,
        enemy::DODONGO | enemy::DODONGO2 => 0xFF,
        enemy::GANON => 0xFA,
        _ => 0,
    }
}

/// The monster's own collision code never tests `part`'s slot: the Wizzrobes skip `$12` (asm:Wizzrobe_DrawAndCheckCollisions),
/// Ganon tests only the sword and a flying arrow (asm:Ganon_CheckCollisions), the flying Ghini only its touch, the
/// Bubbles only their touch (asm:Bubble_Update), and no weapon touches the big Digdogger (attribute `$20`).
/// State-dependent passes (a Leever under the sand, a flying Peahat, a hidden Wizzrobe) are [`Enemy::is_active`]'s or
/// not modelled.
fn untested(id: u8, part: Part) -> bool {
    match id {
        enemy::GANON
        | enemy::FLYING_GHINI
        | enemy::DIGDOGGER2
        | enemy::DIGDOGGER3
        | enemy::BUBBLE
        | enemy::BLUE_BUBBLE
        | enemy::RED_BUBBLE => true,
        enemy::BLUE_WIZZROBE | enemy::RED_WIZZROBE => part == Part::Swing,
        _ => false,
    }
}

/// `part` can hurt a monster of type `id` (from some side: the Darknut's front parries the swing): its slot is tested
/// and the type's mask lets the damage type through. A type the table doesn't name is hurt (mask 0).
pub fn hurts(id: u8, part: Part) -> bool {
    !untested(id, part) && mask_of(id) & part.damage_type() == 0
}

/// The magic shot ends on this monster type when it meets it, hurt or not: every type a weapon touches but those whose
/// code skips slot `$0E` (Ganon, the flying Ghini, the big Digdogger).
pub fn stops_shot(id: u8) -> bool {
    !untested(id, Part::Shot)
}

/// Hits of `part` that kill a monster with `hp` hit points (`ObjHP`, `$10` a wooden sword hit): it dies when its HP
/// is below the damage or the damage leaves 0 (asm:Damage_DealToMonster), so HP 0 dies at the first.
pub fn hits_to_kill(hp: u8, part: Part) -> u32 {
    u32::from(hp).div_ceil(u32::from(part.damage())).max(1)
}

/// `part` hurts `e` now: its type ([`hurts`]) and the mask RAM holds for its slot (written every frame by the Pols
/// Voice and the Wizzrobes), and not a Darknut facing a swing or a shot made in `facing` (`facing` | the Darknut's
/// direction is exactly up + down or left + right).
pub fn hurts_now(view: &GameView, e: &Enemy, part: Part, facing: Direction) -> bool {
    let untouchable = view.peek(OBJ_ATTR + u16::from(e.index)) & UNTOUCHABLE != 0;
    if untouchable || !hurts(e.id, part) || view.peek(INVINCIBILITY_MASK + u16::from(e.index)) & part.damage_type() != 0 {
        return false;
    }
    let parried = matches!(e.id, enemy::RED_DARKNUT | enemy::BLUE_DARKNUT) && {
        let both = facing.value() | e.direction.value();
        both == UP | DOWN || both == LEFT | RIGHT
    };
    !(parried && part != Part::Fire)
}

/// The rod's state step (1-5) on frame `frame` of a swing (0: the press), None from frame 15.
pub fn swing_step(frame: u32) -> Option<u8> {
    match frame {
        0..=3 => Some(1),
        4..=11 => Some(2),
        12 => Some(3),
        13 => Some(4),
        14 => Some(5),
        _ => None,
    }
}

/// asm:Dir_GetOpposite's reverse direction index (0 up, 1 down, 2 left, 3 right) of a facing.
fn dir_index(facing: u8) -> usize {
    if facing & RIGHT != 0 {
        3
    } else if facing & LEFT != 0 {
        2
    } else if facing & DOWN != 0 {
        1
    } else {
        0
    }
}

/// asm:Sword_LinkToWeaponOffsetsX/Y: the rod's (or sword's) corner offset from Link's in state step 1-4.
const OFFSETS: [[(i8, i8); 4]; 4] = [
    [(-1, -9), (1, -14), (0, -11), (-8, -11)],
    [(-1, -10), (1, 13), (-11, 3), (11, 3)],
    [(-1, -9), (1, 9), (-7, 3), (7, 3)],
    [(-1, -1), (1, 5), (-3, 3), (3, 3)],
];

/// Where the rod's corner stands on swing frame `frame` for Link at (`x`, `y`) facing `facing` (game direction bits)
/// all the swing: the state's offsets; in step 5 where step 4 put it (the update returns before moving it). None off
/// the swing.
pub fn rod_at(x: u8, y: u8, facing: u8, frame: u32) -> Option<(u8, u8)> {
    let step = swing_step(frame)?.min(4);
    let (dx, dy) = OFFSETS[usize::from(step - 1)][dir_index(facing)];
    Some((x.wrapping_add_signed(dx), y.wrapping_add_signed(dy)))
}

/// |a − b| as the collision tests take it: the 8-bit difference as a signed byte.
fn distance(a: u8, b: u8) -> u8 {
    (a.wrapping_sub(b) as i8).unsigned_abs()
}

/// A monster's middle for the weapon tests (asm:Obj_GetMiddle): (X + 8, Y + 8), X + 4 with half width.
pub fn middle(x: u8, y: u8, attr: u8) -> (u8, u8) {
    (x.wrapping_add(if attr & HALF_WIDTH != 0 { 4 } else { 8 }), y.wrapping_add(8))
}

/// [`middle`] of `e` where it stands.
pub fn middle_of(state: &GameView, e: &Enemy) -> (u8, u8) {
    middle(e.position.x as u8, e.position.y as u8, state.peek(OBJ_ATTR + u16::from(e.index)))
}

/// The thin weapons' point (asm:Collision_CheckThinWeaponVsMonster_Thresholds): (X + 6, Y + 8) with Link facing up or
/// down, (X + 8, Y + 6) left or right: Link's facing, not the weapon's.
fn thin_point(wx: u8, wy: u8, link_facing: u8) -> (u8, u8) {
    if link_facing & (UP | DOWN) != 0 {
        (wx.wrapping_add(6), wy.wrapping_add(8))
    } else {
        (wx.wrapping_add(8), wy.wrapping_add(6))
    }
}

/// The rod at corner (`wx`, `wy`) overlaps a monster whose middle is `m` by the stab box, `$10` along Link's facing
/// and `$0C` across (asm:Collision_CheckStabVsMonster).
pub fn rod_touches(wx: u8, wy: u8, link_facing: u8, m: (u8, u8)) -> bool {
    let (px, py) = thin_point(wx, wy, link_facing);
    let (tx, ty) = if link_facing & (UP | DOWN) != 0 { (STAB_ACROSS, STAB_ALONG) } else { (STAB_ALONG, STAB_ACROSS) };
    distance(m.0, px) < tx && distance(m.1, py) < ty
}

/// The magic shot at corner (`sx`, `sy`) overlaps a monster whose middle is `m` (asm:SwordShot_CheckMonsterCollision:
/// `$0C` both ways from the thin point).
pub fn shot_touches(sx: u8, sy: u8, link_facing: u8, m: (u8, u8)) -> bool {
    let (px, py) = thin_point(sx, sy, link_facing);
    distance(m.0, px) < SHOT_HIT && distance(m.1, py) < SHOT_HIT
}

/// A fire at corner (`fx`, `fy`) overlaps a monster whose middle is `m` (asm:Bomb_CheckBombOrFireVsMonster: the fire's
/// middle within `$0E`).
pub fn fire_touches(fx: u8, fy: u8, m: (u8, u8)) -> bool {
    distance(m.0, fx.wrapping_add(8)) < FIRE_HIT && distance(m.1, fy.wrapping_add(8)) < FIRE_HIT
}

/// A fire at corner (`fx`, `fy`) burns Link at (`lx`, `ly`) when his invincibility timer is 0 (asm:Fire_Update: both
/// wide middles within `$0E`).
pub fn fire_burns(fx: u8, fy: u8, lx: u8, ly: u8) -> bool {
    distance(fx, lx) < FIRE_HIT && distance(fy, ly) < FIRE_HIT
}

/// The magic shot in flight: its corner, its direction (game bits) and its position fraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shot {
    pub x: u8,
    pub y: u8,
    pub dir: u8,
    pub frac: u8,
}

/// The shot made for Link at (`x`, `y`) facing `facing` (asm:Link_PlaceWeaponAhead: `$10` right or down, `$10` back
/// left or up; an 8-bit sum), with slot `$0E`'s fraction `frac`; None where the game drops it at once (facing left or
/// right, its X below `$14` or from `$EC`).
pub fn shot_start(x: u8, y: u8, facing: u8, frac: u8) -> Option<Shot> {
    let (sx, sy) = match facing {
        RIGHT => (x.wrapping_add(SHOT_AHEAD), y),
        LEFT => (x.wrapping_sub(SHOT_AHEAD), y),
        DOWN => (x, y.wrapping_add(SHOT_AHEAD)),
        _ => (x, y.wrapping_sub(SHOT_AHEAD)),
    };
    if facing & (LEFT | RIGHT) != 0 && !(SHOT_MIN_X..SHOT_MAX_X).contains(&sx) {
        return None;
    }
    Some(Shot { x: sx, y: sy, dir: facing, frac })
}

/// The room bounds (left, right, up, down) of asm:Room_BoundDirHorizontally/Vertically.
fn room_bounds(overworld: bool) -> (u8, u8, u8, u8) {
    if overworld { (0x11, 0xE0, 0x4E, 0xCD) } else { (0x21, 0xD0, 0x5E, 0xBD) }
}

/// The shot can't move on from where it is: asm:Room_BoundDirA cancels its direction at the weapons' wider bounds
/// (left X + `$0B` below the left bound, right X − `$0C` at the right one or past, up Y + `$0F` above the top, down
/// Y − `$12` at the bottom or past; 8-bit sums).
pub fn shot_blocked(shot: &Shot, overworld: bool) -> bool {
    let (left, right, up, down) = room_bounds(overworld);
    let h = shot.x.wrapping_add(0x0B);
    let v = shot.y.wrapping_add(0x0F);
    match shot.dir {
        LEFT => h < left,
        RIGHT => h >= left && shot.x.wrapping_sub(0x0C) >= right,
        UP => v < up,
        DOWN => v >= up && shot.y.wrapping_sub(0x12) >= down,
        _ => true,
    }
}

/// One frame of the shot's flight (asm:SwordShot_UpdateOrMagicShot, asm:Obj_MoveShot): stopped at the bound (None),
/// else four q-speed steps of [`SHOT_QSPEED`] on the fraction, a pixel per carry right or down and per borrow left or
/// up (asm:Obj_AddQSpeedToPosFrac, asm:Obj_SubQSpeedFromPosFrac; the grid offset starts each move at 0, so its limits
/// never hold a pixel back).
pub fn shot_step(shot: Shot, overworld: bool) -> Option<Shot> {
    if shot_blocked(&shot, overworld) {
        return None;
    }
    let mut s = shot;
    for _ in 0..4 {
        match s.dir {
            RIGHT | DOWN => {
                let (frac, carry) = s.frac.overflowing_add(SHOT_QSPEED);
                s.frac = frac;
                if carry {
                    if s.dir == RIGHT { s.x = s.x.wrapping_add(1) } else { s.y = s.y.wrapping_add(1) }
                }
            }
            _ => {
                let (frac, borrow) = s.frac.overflowing_sub(SHOT_QSPEED);
                s.frac = frac;
                if borrow {
                    if s.dir == LEFT { s.x = s.x.wrapping_sub(1) } else { s.y = s.y.wrapping_sub(1) }
                }
            }
        }
    }
    Some(s)
}

/// The shot's corner on each frame of its flight from the frame it is made (index 0, the swing's frame 12, where it
/// is tested before it first moves) to the last frame it is out: it stops on the frame after the last (at the bound it
/// does not move, and the book's fire stands where it is). Empty when the game drops it at once.
pub fn shot_course(x: u8, y: u8, facing: u8, frac: u8, overworld: bool) -> Vec<Shot> {
    let Some(mut shot) = shot_start(x, y, facing, frac) else {
        return Vec::new();
    };
    let mut course = vec![shot];
    while let Some(next) = shot_step(shot, overworld) {
        course.push(next);
        shot = next;
    }
    course
}

/// What a magic shot fired now would do ([`shot_meets`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShotMeet {
    /// The monster's slot.
    pub slot: u8,
    /// Frames from the press to the hit (the turn's, then the swing's 12, then the flight's).
    pub frame: u32,
    /// The hit hurts it ([`hurts_now`]); else it only ends the shot.
    pub hurts: bool,
    /// The shot's corner on that frame: where the book's fire stands.
    pub at: (u8, u8),
}

/// The magic shot is tested on `e` now, and so ends on it, hurt or not: active and not dying, not untouchable
/// (attribute `$20`, asm:Collision_CheckMonsterVsWeaponsAndLink), a type whose code tests slot `$0E` ([`stops_shot`]).
pub fn meets_shot(state: &GameView, e: &Enemy) -> bool {
    e.is_active() && !e.is_dying() && state.peek(OBJ_ATTR + u16::from(e.index)) & UNTOUCHABLE == 0 && stops_shot(e.id)
}

/// A monster carried straight on at its present velocity (ObjDir, ObjQSpeedFrac: `contact::velocity`), a walker
/// stopped where a wall stops it (`contact::travel`), as `crate::beams::shot_meets` carries them; untested while its
/// flash runs (asm:ObjInvincibilityTimer, counted down every second frame).
struct Track {
    x: f32,
    y: f32,
    ux: f32,
    uy: f32,
    speed: f32,
    reach: f32,
    attr: u8,
    /// Tested from this frame on.
    flash: u32,
    /// It walks from (`x`, `y`) from this frame on.
    since: u32,
}

fn unit(d: Direction) -> (f32, f32) {
    match d.value() {
        UP => (0.0, -1.0),
        DOWN => (0.0, 1.0),
        LEFT => (-1.0, 0.0),
        _ => (1.0, 0.0),
    }
}

/// Pixels a blow made in `d` pushes `e` (asm:Shove_Update): [`SHOVE_PIXELS`], or to the last grid point before a wall, for
/// the game tests the way ahead on the grid points alone, or to the room's bound. None where its type isn't pushed
/// ([`shoved`]), something holds it, or the push is across its way between two grid points. (`x`, `y`): where it is hit,
/// `walked` pixels (signed) from where `state` has it.
pub fn push(state: &GameView, e: &Enemy, d: Direction, (x, y): (f32, f32), walked: i32) -> u32 {
    const STEP: u32 = 16;
    let (ram, slot) = (state.ram(), usize::from(e.index));
    // A Goriya whose boomerang is out stands until it is back, pushed or not (asm:Goriya_Update). A Rope stays while the
    // clock or a stun holds it (asm:Rope_Update); every other type is pushed all the same.
    let held = match e.id {
        enemy::BLUE_GORIYA | enemy::RED_GORIYA => ram[OBJ_STATE + slot] & 0x80 != 0,
        enemy::ROPE => ram[INV_CLOCK] != 0 || ram[OBJ_STUN + slot] != 0,
        _ => false,
    };
    let from = i32::from(ram[OBJ_GRID_OFFSET + slot] as i8);
    let mut offset = (from + walked) % STEP as i32;
    let across = (ram[OBJ_DIRECTION.0 + slot] & (LEFT | RIGHT) != 0) != (d.value() & (LEFT | RIGHT) != 0);
    if !shoved(e.id) || held || (across && (walked != 0 || from != 0)) {
        return 0;
    }
    let (dx, dy) = unit(d);
    let ahead = if dx + dy > 0.0 { 1 } else { -1 };
    let open = |gone: u32| {
        let at = |from: f32, by: f32| (from + by * gone as f32).round() as i32;
        state.room().lets_monster(at(x, dx), at(y, dy), d)
    };
    let mut gone = 0;
    while gone < SHOVE_PIXELS && (offset != 0 || open(gone)) {
        gone += if offset * ahead < 0 { offset.unsigned_abs() } else { STEP - offset.unsigned_abs() };
        offset = 0;
    }
    // The room's bounds stop it on any pixel, an open doorway behind them or not (asm:Room_BoundDir).
    let [left, right, top, bottom] = [0x346, 0x347, 0x348, 0x349].map(|at| f32::from(ram[at]));
    let room = match d.value() {
        UP => y - top + 1.0,
        DOWN => bottom - y,
        LEFT => x - left + 1.0,
        _ => right - x,
    };
    gone.min(SHOVE_PIXELS).min(room.max(0.0) as u32)
}

impl Track {
    fn of(state: &GameView, grid: &Grid, e: &Enemy) -> Track {
        let (vx, vy) = contact::velocity(state.ram(), usize::from(e.index));
        let speed = vx.hypot(vy);
        let (ux, uy) = if speed > 0.0 { (vx / speed, vy / speed) } else { (0.0, 0.0) };
        let attr = state.peek(OBJ_ATTR + u16::from(e.index));
        // Gleeok's heads flash together, on the timer of the slot they share.
        let timer = if e.id == enemy::GLEEOK_NECK_HEAD { crate::game::GLEEOK_HEAD_SLOT as u8 } else { e.index };
        let flash = 2 * u32::from(state.peek(INVINCIBILITY_TIMER + u16::from(timer)));
        Track { x: 0.0, y: 0.0, ux, uy, speed, reach: 0.0, attr, flash, since: 0 }
            .placed(state, grid, e, e.position.x as f32, e.position.y as f32)
    }

    /// The same monster walking on from (`x`, `y`).
    fn placed(self, state: &GameView, grid: &Grid, e: &Enemy, x: f32, y: f32) -> Track {
        let walks = self.speed > 0.0 && contact::walks(state.ram(), usize::from(e.index));
        let reach = match walks {
            true => match contact::travel(x, y, self.ux, self.uy, grid) {
                t if t >= contact::TRAVEL_LIMIT as f32 => contact::UNSTOPPED,
                t => t,
            },
            false => contact::UNSTOPPED,
        };
        Track { x, y, reach, ..self }
    }

    /// Where it stands `frame` frames from now, its flash aside.
    fn at(&self, frame: u32) -> (f32, f32) {
        let moved = (self.speed * frame.saturating_sub(self.since) as f32).min(self.reach);
        (self.x + self.ux * moved, self.y + self.uy * moved)
    }

    /// The monster after the swing's hit on it on `frame`, made in `d`: pushed as far as [`push`] says, untested for
    /// [`MONSTER_FLASH_FRAMES`]; walking on as before once the push is over.
    fn knocked(self, state: &GameView, grid: &Grid, e: &Enemy, frame: u32, d: Direction) -> Track {
        let (x, y) = self.at(frame);
        // Between two grid points as far as it walked since, on whichever axis it walks.
        let walked = (x - self.x + y - self.y).round() as i32;
        let pushed = push(state, e, d, (x, y), walked);
        let (dx, dy) = unit(d);
        let since = frame + if pushed > 0 { SHOVE_FRAMES } else { 0 };
        let flash = frame + MONSTER_FLASH_FRAMES;
        Track { flash, since, ..self }.placed(state, grid, e, x + dx * pushed as f32, y + dy * pushed as f32)
    }

    /// Its middle for the weapon tests `frame` frames from now, None while its flash keeps it untested.
    fn middle_at(&self, frame: u32) -> Option<(u8, u8)> {
        if frame < self.flash {
            return None;
        }
        let (x, y) = self.at(frame);
        Some(middle(x.round() as i32 as u8, y.round() as i32 as u8, self.attr))
    }

    /// On frame `f` of the swing `p` the rod's box (and the blade's: it is the same) is on it.
    fn stabbed(&self, p: &Press, f: u32) -> bool {
        let d = p.d.value();
        let (wx, wy) = rod_at(p.link.x, p.link.y, d, f).expect("a swing frame");
        self.middle_at(p.turn + f).is_some_and(|m| rod_touches(wx, wy, d, m))
    }
}

/// A swing with the wand as the buttons make it from a state ([`press`]): which way, how many frames from now the press
/// comes (the turn), and Link as he stands then.
#[derive(Clone, Copy, Debug)]
pub struct Press {
    d: Direction,
    turn: u32,
    link: attack::Link,
}

/// The swing pressed in `d` from `state` ([`attack::press_wand`]), None where the buttons can't make it. What it would
/// meet is asked of it: [`shot_end`], [`shot_meets`], [`swing_meets`], [`stabs`].
pub fn press(state: &GameView, d: Direction) -> Option<Press> {
    attack::press_wand(state, d).map(|(turn, link)| Press { d, turn, link })
}

/// The first monster the magic shot of the swing `p` would meet, of those in the slots `seen` says (what a player sees:
/// an observation leaves out a monster that isn't drawn), each carried straight on ([`Track`]) and untested while its
/// flash runs. One the swing itself hits ([`swing_meets`]) is knocked ahead of the shot ([`Track::knocked`]): the shot
/// flies through it while it flashes and may catch it where it was pushed. The shot's course is the game's, frame by
/// frame ([`shot_course`]), its point turning with Link's facing, which is the swing's way throughout; on a tie the
/// higher slot ends it (the monsters are tested from slot `$0B` down, asm:Mode5Play_UpdateWorld). None when the shot
/// meets nobody before the bound or is dropped. Any monster ends it, hurt or not ([`ShotMeet::hurts`]).
pub fn shot_meets(state: &GameView, grid: &Grid, p: &Press, seen: impl Fn(u8) -> bool) -> Option<ShotMeet> {
    let Press { d, turn, link } = *p;
    let facing = d.value();
    let course = shot_course(link.x, link.y, facing, state.peek(SHOT_FRAC), state.level() == 0);
    let swung = swing_meets(state, grid, p, &seen);
    let mut best: Option<ShotMeet> = None;
    for e in state.enemies.iter().filter(|e| seen(e.index) && meets_shot(state, e)) {
        let mut track = Track::of(state, grid, e);
        if let Some(&(_, hit, _)) = swung.iter().find(|&&(slot, _, hurts)| slot == e.index && hurts) {
            // One the swing kills is dying from then on, never tested again; a Vire or a Zol it doesn't kill flies on
            // to the next wall and splits there (asm:Zol_State1Slide): what the shot meets then isn't foreseen.
            let gone = hits_to_kill(state.peek(OBJ_HP + u16::from(e.index)), Part::Swing) == 1;
            if gone || matches!(e.id, enemy::VIRE | enemy::ZOL) {
                continue;
            }
            track = track.knocked(state, grid, e, hit, d);
        }
        for (k, s) in course.iter().enumerate() {
            let frame = turn + SHOT_FRAME + k as u32;
            if best.is_some_and(|b| b.frame < frame || (b.frame == frame && b.slot > e.index)) {
                break;
            }
            if track.middle_at(frame).is_some_and(|m| shot_touches(s.x, s.y, facing, m)) {
                best = Some(ShotMeet { slot: e.index, frame, hurts: hurts_now(state, e, Part::Shot, d), at: (s.x, s.y) });
                break;
            }
        }
    }
    best
}

/// The monsters the swing `p` would touch, of those in the slots `seen` says, each on the first swing frame the rod
/// meets it (carried straight on, [`Track`]; a hit that hurts leaves it flashing, untested, past the swing): (slot,
/// frames from the press, hurts). Link faces its way through the swing.
pub fn swing_meets(state: &GameView, grid: &Grid, p: &Press, seen: impl Fn(u8) -> bool) -> Vec<(u8, u32, bool)> {
    let mut met = Vec::new();
    for e in state.enemies.iter().filter(|e| seen(e.index) && in_play(state, e) && !untested(e.id, Part::Swing)) {
        let track = Track::of(state, grid, e);
        if let Some(f) = (0..SWING_FRAMES).find(|&f| track.stabbed(p, f)) {
            met.push((e.index, p.turn + f, hurts_now(state, e, Part::Swing, p.d)));
        }
    }
    met
}

/// `e` is there for a weapon to touch: active, not dying, not untouchable (attribute `$20`).
fn in_play(state: &GameView, e: &Enemy) -> bool {
    e.is_active() && !e.is_dying() && state.peek(OBJ_ATTR + u16::from(e.index)) & UNTOUCHABLE == 0
}

/// What a swing with both buttons, pressed in one direction, would touch of one monster ([`stabs`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stab {
    /// The rod's wind-up hurts it, on a frame before the blade is out: the blade then finds it flashing.
    pub windup: bool,
    /// The blade's box is on it on some frame it can hit, the wind-up left aside.
    pub blade: bool,
}

/// What each of the swings `presses` with both weapons would touch of `e`, the monster carried straight on ([`Track`])
/// and untested while its own flash runs; nothing where there is no swing.
pub fn stabs(state: &GameView, grid: &Grid, e: &Enemy, presses: &[Option<Press>; 4]) -> [Stab; 4] {
    if !in_play(state, e) {
        return [Stab::default(); 4];
    }
    let track = Track::of(state, grid, e);
    presses.each_ref().map(|p| {
        let Some(p) = p else { return Stab::default() };
        let touched = |mut frames: std::ops::Range<u32>| frames.any(|f| track.stabbed(p, f));
        Stab {
            windup: !untested(e.id, Part::Swing) && hurts_now(state, e, Part::Swing, p.d) && touched(0..BLADE_FRAMES.start),
            blade: touched(BLADE_FRAMES),
        }
    })
}

/// Where the magic shot of the swing `p` would end if nothing stopped it before the room's bound: its corner there.
/// None where a magic shot flies already (the rod makes no second, asm:Sword_UpdateSwordOrRod@MakeMagicShot) or the
/// game drops it at once.
pub fn shot_end(state: &GameView, p: &Press) -> Option<(u8, u8)> {
    if state.peek(ADDR_SHOT) == SHOT_STATE {
        return None;
    }
    let course = shot_course(p.link.x, p.link.y, p.d.value(), state.peek(SHOT_FRAC), state.level() == 0);
    course.last().map(|s| (s.x, s.y))
}

/// A shot of Link's that can still hit: a sword's beam or the wand's magic shot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flying {
    pub magic: bool,
    pub x: u8,
    pub y: u8,
    /// Its direction (game bits).
    pub dir: u8,
}

/// The shot in slot `$0E`, but for a beam that only spreads (state bit 0, asm:SwordShot_CheckMonsterCollision).
pub fn flying(state: &GameView) -> Option<Flying> {
    const SLOT: usize = 0x0E;
    let (ram, held) = (state.ram(), state.peek(ADDR_SHOT));
    (held != 0 && held & 1 == 0).then(|| Flying {
        magic: held == SHOT_STATE,
        x: ram[OBJ_POS_X.0 + SLOT],
        y: ram[OBJ_POS_Y.0 + SLOT],
        dir: ram[OBJ_DIRECTION.0 + SLOT],
    })
}

/// A fire of Link's, the candle's or the book's (slots `$10` and `$11`): its corner and the frames it still has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fire {
    pub x: u8,
    pub y: u8,
    pub frames: u32,
}

/// The fires in slots `$10` and `$11`. One that stands burns out with its timer; a candle's that still moves goes `$10`
/// pixels at one each second frame, then stands `$3F` frames (asm:Fire_Update).
pub fn fires(state: &GameView) -> [Option<Fire>; 2] {
    [0x10, 0x11].map(|slot| {
        let ram = state.ram();
        let frames = match ram[OBJ_STATE + slot] {
            FIRE_STATE => u32::from(ram[OBJ_TIMER + slot]),
            FIRE_MOVES => {
                let gone = u32::from((ram[OBJ_GRID_OFFSET + slot] as i8).unsigned_abs());
                2 * 0x10u32.saturating_sub(gone) + CANDLE_STANDS
            }
            _ => return None,
        };
        Some(Fire { x: ram[OBJ_POS_X.0 + slot], y: ram[OBJ_POS_Y.0 + slot], frames })
    })
}

/// A magic shot that ends now leaves a fire: the book held, and slot `$10` or `$11` empty or `$11` holding a candle's
/// fire that still moves (asm:SwordShot_HandleBlocked).
pub fn lights_fire(state: &GameView) -> bool {
    let slot = |s: usize| state.ram()[OBJ_STATE + s];
    holds_book(state) && (slot(0x10) == 0 || matches!(slot(0x11), 0 | FIRE_MOVES))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_swing_follows_the_swords_timetable() {
        let steps: Vec<u8> = (0..16).filter_map(swing_step).collect();
        assert_eq!(steps, [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 4, 5]);
        // Step 1 facing down: over Link's head (+1, -14); step 5 stays where step 4 put it.
        assert_eq!(rod_at(0x78, 0x8D, DOWN, 0), Some((0x79, 0x7F)));
        assert_eq!(rod_at(0x78, 0x8D, DOWN, 14), rod_at(0x78, 0x8D, DOWN, 13));
        assert_eq!(rod_at(0x78, 0x8D, RIGHT, 5), Some((0x83, 0x90)));
        assert_eq!(rod_at(0x78, 0x8D, UP, 15), None);
    }

    #[test]
    fn what_each_part_hurts() {
        for id in [enemy::STALFOS, enemy::GIBDO, enemy::BLUE_GORIYA, enemy::ZOL, enemy::LIKE_LIKE, enemy::MOLDORM] {
            assert!(Part::ALL.iter().all(|&p| hurts(id, p)), "{id:#04x}");
        }
        // The Darknut: the swing (not from the front); the shot and the fire are masked.
        assert!(hurts(enemy::BLUE_DARKNUT, Part::Swing) && !hurts(enemy::BLUE_DARKNUT, Part::Shot));
        assert!(!hurts(enemy::BLUE_DARKNUT, Part::Fire));
        // The Wizzrobes never test the rod's slot; the shot and the fire are masked.
        assert!(Part::ALL.iter().all(|&p| !hurts(enemy::RED_WIZZROBE, p)));
        // Aquamentus and Manhandla: swing and shot, not fire. Pols Voice, Gleeok, Patra: the swing only.
        for id in [enemy::AQUAMENTUS, enemy::MANHANDLA] {
            assert!(hurts(id, Part::Swing) && hurts(id, Part::Shot) && !hurts(id, Part::Fire));
        }
        for id in [enemy::POLS_VOICE, enemy::GLEEOK, enemy::PATRA, enemy::PATRA_CHILD1] {
            assert!(hurts(id, Part::Swing) && !hurts(id, Part::Shot) && !hurts(id, Part::Fire));
        }
        for id in [enemy::GANON, enemy::DODONGO, enemy::BLUE_GOHMA, enemy::DIGDOGGER2] {
            assert!(Part::ALL.iter().all(|&p| !hurts(id, p)), "{id:#04x}");
        }
        // The shot ends on a masked monster, not on one whose code never tests it.
        assert!(stops_shot(enemy::BLUE_DARKNUT) && stops_shot(enemy::RED_WIZZROBE) && !stops_shot(enemy::GANON));
    }

    #[test]
    fn hits_to_kill_by_the_damage_rule() {
        assert_eq!(hits_to_kill(0x00, Part::Swing), 1);
        assert_eq!(hits_to_kill(0x10, Part::Fire), 1);
        assert_eq!(hits_to_kill(0x20, Part::Shot), 1);
        assert_eq!(hits_to_kill(0x30, Part::Swing), 2);
        assert_eq!(hits_to_kill(0x40, Part::Fire), 4);
        // Aquamentus ($60): 3 rod or shot hits (zelda-asm enemies.md).
        assert_eq!(hits_to_kill(0x60, Part::Shot), 3);
    }

    #[test]
    fn the_shot_moves_two_and_a_half_pixels_a_frame() {
        let start = shot_start(0x78, 0x8D, RIGHT, 0).unwrap();
        assert_eq!((start.x, start.y), (0x88, 0x8D));
        let s1 = shot_step(start, false).unwrap();
        let s2 = shot_step(s1, false).unwrap();
        // $A0 x 4 = $280: from fraction 0, 2 pixels (fraction $80), then 3 (fraction 0).
        assert_eq!((s1.x, s1.frac, s2.x, s2.frac), (0x8A, 0x80, 0x8D, 0x00));
        // Left and up borrow: from fraction 0 the first step borrows.
        let left = shot_step(shot_start(0x78, 0x8D, LEFT, 0).unwrap(), false).unwrap();
        assert_eq!((left.x, left.frac), (0x68 - 3, 0x80));
        // Dropped at once facing left from the west column; up and down never.
        assert!(shot_start(0x20, 0x8D, LEFT, 0).is_none() && shot_start(0x78, 0x20, UP, 0).is_some());
    }

    #[test]
    fn the_shot_stops_at_the_weapon_bounds() {
        // Dungeon, up: Y + $0F < $5E stops it, so a corner at $4E is the last.
        let course = shot_course(0x78, 0x8D, UP, 0, false);
        let last = course.last().unwrap();
        assert!(last.y + 0x0F < 0x5E && course[course.len() - 2].y + 0x0F >= 0x5E);
        // Right in a dungeon: X - $0C >= $D0 stops it.
        let last = *shot_course(0x30, 0x8D, RIGHT, 0, false).last().unwrap();
        assert!(last.x >= 0xDC && last.x < 0xDC + 3);
        // Overworld down: Y - $12 >= $CD.
        let last = *shot_course(0x78, 0x60, DOWN, 0, true).last().unwrap();
        assert!(last.y >= 0xDF && last.y < 0xDF + 3);
    }

    #[test]
    fn the_point_turns_with_links_facing() {
        // The point is (X + 8, Y + 6) with Link facing right, (X + 6, Y + 8) facing down: a monster whose middle is $0B
        // right of the first is $0D right of the second.
        let m = middle(0x9B, 0x8B, 0);
        assert!(shot_touches(0x90, 0x8D, RIGHT, m) && !shot_touches(0x90, 0x8D, DOWN, m));
        assert!(rod_touches(0x83, 0x90, RIGHT, middle(0x88, 0x8D, 0)));
        assert!(fire_touches(0x90, 0x8D, middle(0x9D, 0x8D, 0)) && !fire_touches(0x90, 0x8D, middle(0x9E, 0x8D, 0)));
        assert!(fire_burns(0x90, 0x8D, 0x9D, 0x8D) && !fire_burns(0x90, 0x8D, 0x9E, 0x8D));
    }
}

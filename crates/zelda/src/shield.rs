//! The shield (small, magic): which monster shot touching Link it parries, what becomes of a parried shot, and a
//! forecast of each shot's first touch read through the shield. Built for the 100% run (AGENTS.md "A feature switched
//! off for the route stays working"): nothing in today's actions, mask, observation, rewards or executor calls it;
//! the tests and probes do (`crates/zelda/tests/shield.rs`). `crate::blocks` keeps confirming the parries a frame made
//! from its RAM, as before; [`parries`] is the same rule ahead of the frame (a test holds the two to agree).
//!
//! The rule is asm:Link_CheckMonsterTouch_NoReset (zelda-asm items.md "Shield (small, magic)"):
//!
//! - Only a shot is ever parried: object types `$53` and up. A monster (below `$53`) that touches Link harms him.
//! - **The shot's type**: `$53` (flying rock), `$54`, `$5B` (monster arrow), `$5C` (monster boomerang) any shield;
//!   `$55` (the fireball of the statues, Zoras, Aquamentus), `$57` (sword shot), `$58`, `$59` (magic shots) only the
//!   magic shield (`InvMagicShield` `$676`); `$56` (the fireball of Gohma, Manhandla, Gleeok, Ganon) and `$5A`
//!   never ([`needs`]).
//! - **Link's state** below `$10`: a swing of the sword or the rod, an item's use or a boomerang's catch (`$10`,
//!   `$11`, `$20`, `$21`, `$31`) drops the shield ([`shield_up`]; [`down_frames`] how long a use holds it down).
//! - **Facing**: Link's direction and the shot's together hold both vertical bits or both horizontal bits
//!   ([`against`]). Neither Link's movement nor his input counts. A fireball's direction always holds one bit per
//!   axis (an axis with equal coordinates when it aimed gets left or up), so facing against either parries it.
//!
//! Every touch test is gated first (asm:Link_CheckMonsterTouch): no touch at all, harm or parry, while Link's
//! invincibility timer, the clock, Link's stun timer or the shot's stun timer is nonzero, while Link's state is
//! exactly `$40` or a Like-Like holds him, or while the shot is not flying out (state `$10`-`$1F`); then the middles
//! within 9 pixels on both axes ([`touch`]).
//!
//! **A parried shot** ([`AfterParry`]): a straight shot or an arrow bounces off (state `$30`) 2 pixels a frame the
//! way Link faced, 1 aside, for [`BOUNCE_FRAMES`] frames, harmless, then is gone (asm:MonsterShot_CheckLinkCollision,
//! asm:MonsterShot_Bounce); a monster boomerang sparks ([`SPARK_FRAMES`]) and flies home
//! (asm:Boomerang_DrawAndCheckCollision); a fireball is destroyed (asm:Fireball_Update). A parry plays the parry tune
//! (`Tune0Request` `$604` bit 0) and costs Link nothing: no damage, no knockback, no invincibility.
//!
//! **The forecast** ([`forecast`]): each shot stepped frame by frame as the game moves it (its q-speed and position
//! fraction, 4 sub-steps a frame; the room bounds; a flying rock's tile ahead; a fireball's aim, its `$0F` frames of
//! waiting and Aquamentus's spread of its fireballs; a boomerang's range and its touch test on every other frame),
//! Link standing where he is with a [`Guard`] (his facing, the frames his shield is down), every frame's touch gated
//! and decided as above. Not modelled: anything another object does to the shot but Aquamentus's spread (a Goriya
//! killed takes its boomerang with it); a use the game refuses (a [`Guard`] from [`Guard::attacking`] assumes the
//! press is taken); the catch of Link's own boomerang, which drops his shield for 13 frames (`$20`, `$21`, `$31`); a
//! frame the game skips (a lag frame in a busy room: the frame before overran, nothing moves and nothing is tested),
//! which puts every later frame of the forecast one early. A forecast frame is one update of the game.

use crate::enums::ActionKind;
use crate::tables::{GRID_ROWS, RAM_SIZE, TILE_LAYOUT};

/// asm:FrameCounter ($15): incremented before each frame's update (asm:Nmi_Isr).
const FRAME_COUNTER: usize = 0x15;
/// asm:LongTimerCycle ($26): 9 down to 0; the long timers (the stun timers) count when it wraps.
const LONG_TIMER_CYCLE: usize = 0x26;
/// asm:ObjTimer ($28 + slot): 1 a frame to 0, before the frame's update.
const OBJ_TIMER: usize = 0x28;
/// asm:ObjStunTimer ($3D + slot): in 10-frame units (asm:LongTimerCycle).
const OBJ_STUN: usize = 0x3D;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
/// asm:ObjDir ($98 + slot): 1 right, 2 left, 4 down, 8 up.
const OBJ_DIR: usize = 0x98;
/// asm:ObjState ($AC + slot).
const OBJ_STATE: usize = 0xAC;
/// asm:ObjType ($34F + slot).
const OBJ_TYPE: usize = 0x34F;
/// asm:RoomBoundLeft/Right/Up/Down ($346-$349).
const ROOM_BOUND_LEFT: usize = 0x346;
const ROOM_BOUND_RIGHT: usize = 0x347;
const ROOM_BOUND_UP: usize = 0x348;
const ROOM_BOUND_DOWN: usize = 0x349;
/// asm:ObjMovingLimit ($380 + slot): a monster boomerang's range (`$51`); a bouncing shot's direction
/// (asm `MonsterShot_ObjBounceDir`).
const OBJ_MOVING_LIMIT: usize = 0x380;
/// asm:ObjGridOffset ($394 + slot): a boomerang's signed pixels flown; a bouncing shot's distance.
const OBJ_GRID_OFFSET: usize = 0x394;
/// asm:ObjPosFrac ($3A8 + slot), asm:ObjQSpeedFrac ($3BC + slot).
const OBJ_POS_FRAC: usize = 0x3A8;
const OBJ_QSPEED: usize = 0x3BC;
/// asm:ObjAnimCounter ($3D0 + slot): a boomerang's frames to its next spin step.
const OBJ_ANIM_COUNTER: usize = 0x3D0;
/// asm ObjVars.inc: a fireball's per-axis direction toward Link, q-speed and position fraction.
const FIREBALL_DIR_X: usize = 0x412;
const FIREBALL_QSPEED_X: usize = 0x41F;
const FIREBALL_DIR_Y: usize = 0x437;
const FIREBALL_QSPEED_Y: usize = 0x444;
const FIREBALL_FRAC_X: usize = 0x451;
const FIREBALL_FRAC_Y: usize = 0x45E;
/// asm:ObjUninitialized ($492 + slot): the next update runs the type's init and nothing else.
const OBJ_UNINITIALIZED: usize = 0x492;
/// asm:ObjAttr ($4BF + slot): bit $40 a half-width (8 px) object for asm:Obj_GetMiddle.
const OBJ_ATTR: usize = 0x4BF;
/// asm:ObjInvincibilityTimer ($4F0 + slot): Link's (slot 0) counts down on even frames (asm:Obj_DecInvincibilityTimer).
const OBJ_INVINCIBILITY: usize = 0x4F0;
/// asm:IsLinkParalyzed ($512): a Like-Like holds Link.
const IS_LINK_PARALYZED: usize = 0x512;
/// asm:InvClock ($66C).
const INV_CLOCK: usize = 0x66C;
/// asm:InvMagicShield ($676).
const INV_MAGIC_SHIELD: usize = 0x676;
/// asm:CurLevel ($10): 0 the overworld.
const CUR_LEVEL: usize = 0x10;
/// asm:RoomFirstUnwalkableTile ($34A): tiles at or above it block a flying rock.
const ROOM_FIRST_UNWALKABLE_TILE: usize = 0x34A;
/// asm `Aquamentus_ObjFireballOffset` ($478 + slot): the Y step Aquamentus adds to its fireball every even frame.
const AQUAMENTUS_FIREBALL_OFFSET: usize = 0x478;
/// asm:ObjMetastate ($405 + slot): 0 normal (updates), else a spawn cloud or a death.
const OBJ_METASTATE: usize = 0x405;
/// Aquamentus's object type.
const AQUAMENTUS: u8 = 0x3D;

/// The first shot type (asm:Link_CheckMonsterTouch_NoReset `CMP #$53`).
pub const FIRST_SHOT: u8 = 0x53;
/// The last: the monster boomerang.
pub const LAST_SHOT: u8 = 0x5C;
/// The touch test passes below this distance between middles on both axes.
const TOUCH: u8 = 9;
/// Link's state while halted (asm:Link_CheckMonsterTouch_NoReset: no touch at all).
const LINK_HALTED: u8 = 0x40;
/// Frames a parried straight shot or arrow bounces before it is destroyed (+2 a frame up to `$20`).
pub const BOUNCE_FRAMES: u32 = 16;
/// Frames a monster boomerang sparks after it touched Link: `$20` on the touch frame, `$28` on two more, then it
/// flies home in `$50` (asm `SparkFrames`, asm:Boomerang_UpdateOrArrow_State2Spark).
pub const SPARK_FRAMES: u32 = 3;

/// Link's shield: the small one he always has, or the magic one (`InvMagicShield`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shield {
    Small,
    Magic,
}

impl Shield {
    /// The shield Link holds in `ram`.
    pub fn in_ram(ram: &[u8]) -> Shield {
        if ram[INV_MAGIC_SHIELD] != 0 { Shield::Magic } else { Shield::Small }
    }
}

/// Which shield a shot type needs to be parried ([`needs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Needs {
    /// The small shield or the magic one.
    AnyShield,
    /// The magic shield only.
    MagicShield,
    /// No shield ever.
    Unblockable,
}

impl Needs {
    /// Whether `shield` meets the need.
    pub fn met_by(self, shield: Shield) -> bool {
        match self {
            Needs::AnyShield => true,
            Needs::MagicShield => shield == Shield::Magic,
            Needs::Unblockable => false,
        }
    }
}

/// What a shot of `obj_type` needs to be parried; `None` for a type that is no shot (below `$53`, a monster: no
/// shield helps; above `$5C`, no object runs the touch test). asm:Link_CheckMonsterTouch_NoReset: `$56` and `$5A`
/// are refused before the facing test; of the rest, types below `$55` and from `$5B` up need no magic shield.
pub fn needs(obj_type: u8) -> Option<Needs> {
    Some(match obj_type {
        0x56 | 0x5A => Needs::Unblockable,
        0x55..0x5B => Needs::MagicShield,
        FIRST_SHOT..=LAST_SHOT => Needs::AnyShield,
        _ => return None,
    })
}

/// Whether Link's state (asm:ObjState, slot 0) leaves the shield up: below `$10` (no swing, item use or catch).
pub fn shield_up(link_state: u8) -> bool {
    link_state & 0xF0 == 0
}

/// Frames from the press on which a use of `kind` holds Link's state at `$10` or more, the shield down (zelda-asm
/// items.md "Animation and state values"), the game taking the press: a swing of the sword (SWORD, BEAMS; the rod's
/// is the same) 13, `$11` then `$31` (asm:Sword_UpdateSwordOrRod; `crate::exposed::SWORD_LOCKOUT`); a bomb, an
/// arrow, the boomerang or the food 12, `$11` six frames and `$31` six (asm:Link_UseItem_SetAnimCounter1;
/// `crate::exposed::ITEM_LOCKOUT`); the candle's `$10` first waits for Link's animation counter (asm
/// `ObjAnimCounter` `$3D0`, as `ram` holds it before the press) to count down to 0, counter − 1 frames, 255 for a
/// counter of 0 (asm:Anim_AnimateObjWalking: `DEC` then `BNE`), then the 12 (asm:Candle_Wield). `None` for a kind
/// that leaves the shield up (MOVE, WAIT, CLIP, RECORDER: the flute leaves Link's state 0). `crate::exposed::lockout`
/// is the reward's narrower list (no food, no candle).
pub fn down_frames(ram: &[u8], kind: ActionKind) -> Option<u32> {
    use crate::exposed::{ITEM_LOCKOUT, SWORD_LOCKOUT};
    match kind {
        ActionKind::Sword | ActionKind::Beams => Some(SWORD_LOCKOUT),
        ActionKind::Bomb | ActionKind::Arrow | ActionKind::Boomerang | ActionKind::Food => Some(ITEM_LOCKOUT),
        ActionKind::Candle => Some(u32::from(ram[OBJ_ANIM_COUNTER].wrapping_sub(1)) + ITEM_LOCKOUT),
        _ => None,
    }
}

/// Whether Link facing `link_dir` faces against a shot flying `shot_dir` (direction bits): the two together hold
/// up and down, or left and right. A diagonal shot qualifies on either of its axes.
pub fn against(link_dir: u8, shot_dir: u8) -> bool {
    let both = link_dir | shot_dir;
    both & 0x0C == 0x0C || both & 0x03 == 0x03
}

/// **Would this shot be blocked**: a shot of `obj_type` flying `shot_dir` that touches Link facing `link_dir` in
/// state `link_state` with `shield` is parried (asm:Link_CheckMonsterTouch_NoReset after the overlap). False for a
/// monster, an unblockable shot, the shield down or the wrong facing; whether the touch happens at all is
/// [`touch`]'s.
pub fn parries(obj_type: u8, shot_dir: u8, link_dir: u8, link_state: u8, shield: Shield) -> bool {
    needs(obj_type).is_some_and(|n| n.met_by(shield)) && shield_up(link_state) && against(link_dir, shot_dir)
}

/// The outcome of a touch test that found the shot on Link.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Touch {
    /// The shield stopped it: the parry tune, no damage.
    Parried,
    /// Link is harmed (knockback, invincibility, damage by type).
    Harmed,
}

/// What happens to a shot of `obj_type` after a parry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AfterParry {
    /// State `$30`: moves by [`bounce_step`] of Link's facing for [`BOUNCE_FRAMES`] frames, then is destroyed
    /// (the straight shots `$53`, `$54`, `$57`-`$59` and the arrow `$5B`).
    Bounce,
    /// State `$20` for [`SPARK_FRAMES`] frames, then flies back to its Goriya (the boomerang `$5C`).
    SparkAndReturn,
    /// Destroyed on the frame of the touch (the fireball `$55`).
    Destroyed,
}

/// What a parry does to a shot of `obj_type`; `None` for a type no shield parries.
pub fn after_parry(obj_type: u8) -> Option<AfterParry> {
    Some(match obj_type {
        0x55 => AfterParry::Destroyed,
        0x5C => AfterParry::SparkAndReturn,
        0x53 | 0x54 | 0x57..=0x59 | 0x5B => AfterParry::Bounce,
        _ => return None,
    })
}

/// A bouncing shot's step a frame for Link's facing at the parry (asm:MonsterShot_BounceStepsX/Y, indexed by the
/// facing's direction index; the X table's last two entries are the Y table's first two): up (+1, -2), down
/// (-1, +2), left (-2, -1), right (+2, -1). A facing with several bits takes its lowest (asm:Dir_GetOpposite).
pub fn bounce_step(link_dir: u8) -> (i8, i8) {
    if link_dir & 1 != 0 {
        (2, -1)
    } else if link_dir & 2 != 0 {
        (-2, -1)
    } else if link_dir & 4 != 0 {
        (-1, 2)
    } else {
        (1, -2)
    }
}

/// The game's middle of an object at corner `(x, y)` with `attr` (asm:Obj_GetMiddle).
fn middle(x: u8, y: u8, attr: u8) -> (u8, u8) {
    (x.wrapping_add(if attr & 0x40 != 0 { 4 } else { 8 }), y.wrapping_add(8))
}

/// asm:Collision_TestPoints with threshold 9: both axis distances (8-bit differences, absolute) under it.
fn overlap(a: (u8, u8), b: (u8, u8)) -> bool {
    let dist = |p: u8, q: u8| {
        let d = p.wrapping_sub(q);
        if d & 0x80 != 0 { d.wrapping_neg() } else { d }
    };
    dist(a.0, b.0) < TOUCH && dist(a.1, b.1) < TOUCH
}

/// The touch test the shot in RAM `slot` makes against Link with the RAM's positions as they stand, the decision
/// asm:Link_CheckMonsterTouch reaches: `None` when nothing touches (a gate is closed or the middles are apart),
/// else parried or harmed. Only for a shot ([`needs`]); a monster gives `None`.
pub fn touch(ram: &[u8], slot: usize) -> Option<Touch> {
    let obj_type = ram[OBJ_TYPE + slot];
    needs(obj_type)?;
    let gates_open = ram[OBJ_INVINCIBILITY] == 0
        && ram[INV_CLOCK] == 0
        && ram[OBJ_STUN] == 0
        && ram[OBJ_STUN + slot] == 0
        && ram[OBJ_STATE] != LINK_HALTED
        && ram[IS_LINK_PARALYZED] == 0
        && ram[OBJ_STATE + slot] & 0xF0 == 0x10;
    let link = middle(ram[OBJ_X], ram[OBJ_Y], 0);
    let shot = middle(ram[OBJ_X + slot], ram[OBJ_Y + slot], ram[OBJ_ATTR + slot]);
    if !gates_open || !overlap(link, shot) {
        return None;
    }
    let parried = parries(obj_type, ram[OBJ_DIR + slot], ram[OBJ_DIR], ram[OBJ_STATE], Shield::in_ram(ram));
    Some(if parried { Touch::Parried } else { Touch::Harmed })
}

/// Link over a forecast's frames: standing where he is, facing `facing` (direction bits), his shield down (state
/// `$10` or more) on the frames in `down` (frame 1 is the next frame), with `shield`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Guard {
    pub facing: u8,
    pub down: std::ops::Range<u32>,
    pub shield: Shield,
}

impl Guard {
    /// Link as `ram` holds him, left alone: his facing and shield, the shield never dropped (a swing already under
    /// way is the caller's to give as `down`).
    pub fn standing(ram: &[u8]) -> Guard {
        Guard { facing: ram[OBJ_DIR], down: 0..0, shield: Shield::in_ram(ram) }
    }

    /// Link using `kind` facing `facing`, the button pressed on frame `press` of the forecast: the shield down for
    /// [`down_frames`] from the press, Link's animation counter read from `ram` as the press finds it (the state
    /// before frame `press`). `None` for a kind that leaves the shield up.
    pub fn attacking(ram: &[u8], kind: ActionKind, facing: u8, press: u32) -> Option<Guard> {
        let frames = down_frames(ram, kind)?;
        Some(Guard { facing, down: press..press + frames, shield: Shield::in_ram(ram) })
    }

    fn state_on(&self, frame: u32) -> u8 {
        if self.down.contains(&frame) { 0x10 } else { 0 }
    }
}

/// A shot's first touch of Link within a forecast: the frame (1 = the next frame) and its outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forecast {
    pub frame: u32,
    pub touch: Touch,
}

/// The flight of one shot as the forecast steps it.
struct Flight {
    slot: usize,
    kind: u8,
    x: u8,
    y: u8,
    dir: u8,
    state: u8,
    timer: u8,
    stun: u8,
    attr: u8,
    uninitialized: bool,
    qspeed: u8,
    frac: u8,
    /// A fireball's per-axis direction, q-speed and fraction.
    fire: [(u8, u8, u8); 2],
    /// A boomerang's signed pixels flown, range and spin counter.
    flown: u8,
    range: u8,
    spin: u8,
}

/// Aquamentus spreading its fireballs (asm:Aquamentus_Shoot@SpreadOutFireballs): on its update in `slot`, on each
/// frame its timer has not just run out (it shoots then, and the new timer is `$70` or more) and the frame counter is
/// even, every `$55` object's Y gains its `Aquamentus_ObjFireballOffset` (0, +1 or −1). Not while the clock holds it
/// (asm:Aquamentus_Update) nor in a spawn cloud or its death (asm:Obj_Update).
struct Spread {
    slot: usize,
    timer: u8,
}

impl Spread {
    fn find(ram: &[u8]) -> Option<Spread> {
        if ram[INV_CLOCK] != 0 {
            return None;
        }
        (1..12)
            .find(|&s| {
                ram[OBJ_TYPE + s] == AQUAMENTUS && ram[OBJ_UNINITIALIZED + s] == 0 && ram[OBJ_METASTATE + s] == 0
            })
            .map(|slot| Spread { slot, timer: ram[OBJ_TIMER + slot] })
    }

    /// The frame's step, its timer counted down first (asm:Nmi_Isr): whether Aquamentus spreads on it. On the frame
    /// the timer reads 0 it shoots instead and reloads it with `$70` or more (`Random OR $70`: more than a
    /// forecast's horizon).
    fn step(&mut self, frame_counter: u8) -> bool {
        self.timer = self.timer.saturating_sub(1);
        if self.timer == 0 {
            self.timer = 0x70;
            return false;
        }
        frame_counter & 1 == 0
    }
}

/// One sub-stepped move along `dir` (asm:Obj_MoveByQSpeed: 4 sub-steps, a pixel per carry of the fraction;
/// asm:Obj_AddQSpeedToPosFrac / asm:Obj_SubQSpeedFromPosFrac with the grid offset cleared, as every shot's is).
/// The first set bit of `dir` wins in the order right, left, down; none of them is up
/// (asm:Obj_MoveByQSpeed@ApplyQSpeedToPosition). Returns the signed pixels.
fn sub_step(x: &mut u8, y: &mut u8, frac: &mut u8, qspeed: u8, dir: u8) -> i32 {
    if dir == 0 {
        return 0;
    }
    let (coord, forward) = if dir & 1 != 0 {
        (x, true)
    } else if dir & 2 != 0 {
        (x, false)
    } else if dir & 4 != 0 {
        (y, true)
    } else {
        (y, false)
    };
    let mut moved = 0;
    for _ in 0..4 {
        if forward {
            let (f, carry) = frac.overflowing_add(qspeed);
            *frac = f;
            if carry {
                moved += 1;
                *coord = coord.wrapping_add(1);
            }
        } else {
            let borrow = *frac < qspeed;
            *frac = frac.wrapping_sub(qspeed);
            if borrow {
                moved -= 1;
                *coord = coord.wrapping_sub(1);
            }
        }
    }
    moved
}

/// asm:Tile_GetAheadOfObj for a monster slot moving `dir` (one bit) as asm:Tile_GetAtObjOffset reads it from the
/// play area's tiles (`TILE_LAYOUT`, column-major, in the PRG RAM after the 2 KB): the hotspot (X, Y + `$0B`) moved
/// `$10` up or left, 8 down, `$10` right (not past Y `$DD` down, X `$F0` right, nor left of X `$10`); vertically the
/// higher of two tiles side by side; in the overworld the nine walkable tiles of asm:Tile_WalkableTilesOW read as
/// floor. Whether it blocks: at or above asm:RoomFirstUnwalkableTile.
fn tile_blocks_ahead(mem: &[u8; RAM_SIZE], x: u8, y: u8, dir: u8) -> bool {
    let hotspot_y = y.wrapping_add(0x0B);
    let (mut test_x, mut test_y) = (x, hotspot_y);
    let vertical = dir & 0x0C != 0;
    if vertical {
        if dir & 4 == 0 {
            test_y = hotspot_y.wrapping_sub(0x10);
        } else if hotspot_y < 0xDD {
            test_y = hotspot_y.wrapping_add(8);
        }
    } else if dir & 1 != 0 {
        if test_x < 0xF0 {
            test_x += 0x10;
        }
    } else if test_x >= 0x10 {
        test_x -= 0x10;
    }
    let at = |column: usize| {
        let row = usize::from(test_y.wrapping_sub(0x40) >> 3);
        mem.get(TILE_LAYOUT.0 + column * GRID_ROWS + row).copied().unwrap_or(0)
    };
    let column = usize::from(test_x >> 3);
    let mut tile = at(column);
    if vertical {
        tile = tile.max(at(column + 1));
    }
    if mem[CUR_LEVEL] == 0 && crate::room::OW_WALKABLE_OVERRIDES.contains(&tile) {
        return false;
    }
    tile >= mem[ROOM_FIRST_UNWALKABLE_TILE]
}

/// asm:Room_BoundDir: `dir` with the bits that would cross a room bound removed (`wide`: the monster boomerang's
/// wider bounds, asm `WeaponLeftReach` `$0B`, right `$0C`, up `$0F`, down `$12`).
fn bound_dir(ram: &[u8], x: u8, y: u8, dir: u8, wide: bool) -> u8 {
    let mut d = dir;
    let tx = if wide { x.wrapping_add(0x0B) } else { x };
    if tx < ram[ROOM_BOUND_LEFT] {
        d &= !2;
    } else if (if wide { tx.wrapping_sub(0x17) } else { tx }) >= ram[ROOM_BOUND_RIGHT] {
        d &= !1;
    }
    let ty = if wide { y.wrapping_add(0x0F) } else { y };
    if ty < ram[ROOM_BOUND_UP] {
        d &= !8;
    } else if (if wide { ty.wrapping_sub(0x21) } else { ty }) >= ram[ROOM_BOUND_DOWN] {
        d &= !4;
    }
    if d & dir != dir { 0 } else { d }
}

/// asm:Fireball_QSpeedsX / asm:Fireball_QSpeedsY by aim index 0 (along X) to 8 (along Y).
const FIREBALL_QSPEEDS_X: [u8; 9] = [0x70, 0x68, 0x60, 0x58, 0x50, 0x3C, 0x26, 0x10, 0x00];
const FIREBALL_QSPEEDS_Y: [u8; 9] = [0x00, 0x10, 0x26, 0x3C, 0x50, 0x58, 0x60, 0x68, 0x70];

/// asm:Dir_GetAxisDirAndDistanceToTarget for one axis: the direction from `origin` toward `target` (`decreasing`
/// unless the target is greater) and the distance.
fn axis_toward(target: u8, origin: u8, decreasing: u8, increasing: u8) -> (u8, u8) {
    if origin < target { (increasing, target - origin) } else { (decreasing, origin - target) }
}

/// asm:Dir_CalcAimSpeedIndex from 4: the nine aim angles from the two axis distances.
fn aim_index(dx: u8, dy: u8) -> usize {
    let (mut g, l, step): (u8, u8, i32) = if dx < dy { (dy, dx, 1) } else { (dx, dy, -1) };
    let mut index: i32 = 4;
    if g.wrapping_sub(l) < 8 {
        return 4;
    }
    loop {
        index += step;
        if index == 0 || index == 8 {
            break;
        }
        g = g.wrapping_sub(l);
        if g < l {
            break;
        }
    }
    index as usize
}

impl Flight {
    fn read(ram: &[u8], slot: usize) -> Flight {
        Flight {
            slot,
            kind: ram[OBJ_TYPE + slot],
            x: ram[OBJ_X + slot],
            y: ram[OBJ_Y + slot],
            dir: ram[OBJ_DIR + slot],
            state: ram[OBJ_STATE + slot],
            timer: ram[OBJ_TIMER + slot],
            stun: ram[OBJ_STUN + slot],
            attr: ram[OBJ_ATTR + slot],
            uninitialized: ram[OBJ_UNINITIALIZED + slot] != 0,
            qspeed: ram[OBJ_QSPEED + slot],
            frac: ram[OBJ_POS_FRAC + slot],
            fire: [
                (ram[FIREBALL_DIR_X + slot], ram[FIREBALL_QSPEED_X + slot], ram[FIREBALL_FRAC_X + slot]),
                (ram[FIREBALL_DIR_Y + slot], ram[FIREBALL_QSPEED_Y + slot], ram[FIREBALL_FRAC_Y + slot]),
            ],
            flown: ram[OBJ_GRID_OFFSET + slot],
            range: ram[OBJ_MOVING_LIMIT + slot],
            spin: ram[OBJ_ANIM_COUNTER + slot],
        }
    }

    /// One frame's update up to the shot's touch test: `Some(true)` when it tests Link this frame, `Some(false)`
    /// when it lives on without a test, `None` when it is gone or out of the forecast (bounced, sparked, turned
    /// back, destroyed at a bound or, a flying rock, by the tile ahead).
    fn step(&mut self, mem: &[u8; RAM_SIZE], link: (u8, u8)) -> Option<bool> {
        let ram = &mem[..];
        self.timer = self.timer.saturating_sub(1);
        if self.uninitialized {
            // asm:Obj_Init: the type's init only (asm:MonsterShot_Init q-speed $C0, asm:MonsterShot_InitType54 $E0;
            // the arrow and the boomerang keep theirs), and the attributes of the shots: half-width (`$E1`/`$E3`).
            self.uninitialized = false;
            self.attr = if self.kind <= 0x57 { 0xE3 } else { 0xE1 };
            match self.kind {
                0x54 => self.qspeed = 0xE0,
                0x53 | 0x55..=0x5A => self.qspeed = 0xC0,
                _ => {}
            }
            return Some(false);
        }
        match self.kind {
            0x53 | 0x54 | 0x57..=0x5A => {
                // asm:MonsterShot_Update.
                if self.state & 0xF0 != 0x10 {
                    return None;
                }
                if self.kind < 0x55 {
                    if self.timer != 0 {
                        return Some(true);
                    }
                    if tile_blocks_ahead(mem, self.x, self.y, self.dir) {
                        return None;
                    }
                }
                if bound_dir(ram, self.x, self.y, self.dir, false) == 0 {
                    return None;
                }
                sub_step(&mut self.x, &mut self.y, &mut self.frac, self.qspeed, self.dir);
                Some(true)
            }
            0x5B => {
                // asm:MonsterArrow_Update, asm:Boomerang_UpdateOrArrow: 2 pixels a frame, a spark at a bound. While
                // its timer runs (never in play) it only draws.
                if self.timer != 0 {
                    return Some(false);
                }
                if self.state & 0xF0 != 0x10 {
                    return None;
                }
                self.qspeed = 0x80;
                self.fly_out(ram, false).then_some(true)
            }
            0x5C => {
                // asm:Boomerang_UpdateOrArrow, asm:Boomerang_AnimateAndCheckCollision.
                if self.state & 0xF0 != 0x10 || !self.fly_out(ram, true) {
                    return None;
                }
                let flown = if self.flown & 0x80 != 0 { self.flown.wrapping_neg() } else { self.flown };
                if flown >= self.range {
                    return None;
                }
                self.spin = self.spin.wrapping_sub(1);
                if self.spin != 0 {
                    return Some(true);
                }
                self.spin = 2;
                self.state = self.state.wrapping_add(1) & 0x77;
                Some(false)
            }
            0x55 | 0x56 => {
                // asm:Fireball_Update.
                if self.state == 0 {
                    let (dir_x, dx) = axis_toward(link.0, self.x, 2, 1);
                    let (dir_y, dy) = axis_toward(link.1, self.y, 8, 4);
                    let index = aim_index(dx, dy);
                    self.dir = dir_x | dir_y;
                    self.fire = [(dir_x, FIREBALL_QSPEEDS_X[index], 0), (dir_y, FIREBALL_QSPEEDS_Y[index], 0)];
                    self.state = 0x10;
                    self.timer = 0x10;
                    return Some(false);
                }
                if self.timer == 0 {
                    if bound_dir(ram, self.x, self.y, self.dir, false) == 0 {
                        return None;
                    }
                    for (dir, qspeed, frac) in self.fire.iter_mut() {
                        sub_step(&mut self.x, &mut self.y, frac, *qspeed, *dir);
                    }
                }
                Some(true)
            }
            _ => None,
        }
    }

    /// asm:Boomerang_UpdateOrArrow's flight out: each axis of the direction by asm:Obj_MoveShot, the horizontal
    /// one counted in the pixels flown. False when a room bound stops it (the spark).
    fn fly_out(&mut self, ram: &[u8], wide: bool) -> bool {
        let mut counted = true;
        for axis in [self.dir & 0x03, self.dir & 0x0C] {
            if axis == 0 {
                continue;
            }
            if bound_dir(ram, self.x, self.y, axis, wide) == 0 {
                return false;
            }
            let moved = sub_step(&mut self.x, &mut self.y, &mut self.frac, self.qspeed, axis);
            if counted {
                self.flown = self.flown.wrapping_add(moved as u8);
            }
            counted = false;
        }
        true
    }
}

/// The first touch of Link by the shot in `slot` within `horizon` frames, with Link as `guard` has him; `None` when it
/// does not touch him by then (or is no shot, or ends first). `mem`: the 2 KB RAM and the PRG RAM after it, as
/// `GameView::ram` holds them (the play area's tiles a flying rock tests). Each frame as the game runs it: the frame
/// counter and timers first (Link's invincibility on even frames, the stun timers every 10th), the shot's move,
/// then its touch test; Aquamentus's spread of a `$55` before the shot's update when Aquamentus's slot is higher
/// (the object loop runs from slot `$0B` down), after it when lower. Link halted (state `$40`) or held by a
/// Like-Like is read as staying so over the horizon: nothing touches (the module's notes for the rest not modelled).
pub fn forecast(mem: &[u8; RAM_SIZE], slot: usize, guard: &Guard, horizon: u32) -> Option<Forecast> {
    let ram = &mem[..];
    if needs(ram[OBJ_TYPE + slot]).is_none() || ram[OBJ_STATE] == LINK_HALTED || ram[IS_LINK_PARALYZED] != 0 {
        return None;
    }
    let mut flight = Flight::read(ram, slot);
    let link = (ram[OBJ_X], ram[OBJ_Y]);
    let mut spread = if flight.kind == 0x55 { Spread::find(ram) } else { None };
    let offset = ram[AQUAMENTUS_FIREBALL_OFFSET + slot];
    let mut frame_counter = ram[FRAME_COUNTER];
    let mut long_cycle = ram[LONG_TIMER_CYCLE];
    let mut invincible = ram[OBJ_INVINCIBILITY];
    let mut link_stun = ram[OBJ_STUN];
    let clock = ram[INV_CLOCK] != 0;
    for frame in 1..=horizon {
        frame_counter = frame_counter.wrapping_add(1);
        long_cycle = long_cycle.wrapping_sub(1);
        if long_cycle & 0x80 != 0 {
            long_cycle = 9;
            link_stun = link_stun.saturating_sub(1);
            flight.stun = flight.stun.saturating_sub(1);
        }
        if invincible != 0 && frame_counter & 1 == 0 {
            invincible -= 1;
        }
        let spreads = spread.as_mut().map(|s| (s.step(frame_counter), s.slot > flight.slot));
        if let Some((true, true)) = spreads {
            flight.y = flight.y.wrapping_add(offset);
        }
        let tests = flight.step(mem, link)?;
        let gates_open = invincible == 0 && !clock && link_stun == 0 && flight.stun == 0;
        if tests && gates_open && overlap(middle(link.0, link.1, 0), middle(flight.x, flight.y, flight.attr)) {
            let parried = parries(flight.kind, flight.dir, guard.facing, guard.state_on(frame), guard.shield);
            return Some(Forecast { frame, touch: if parried { Touch::Parried } else { Touch::Harmed } });
        }
        if let Some((true, false)) = spreads {
            flight.y = flight.y.wrapping_add(offset);
        }
    }
    None
}

/// [`forecast`] for every monster slot (1-11) holding a shot.
pub fn forecast_all(mem: &[u8; RAM_SIZE], guard: &Guard, horizon: u32) -> Vec<(usize, Forecast)> {
    (1..12).filter_map(|slot| forecast(mem, slot, guard, horizon).map(|f| (slot, f))).collect()
}

/// The shots a use of `kind` facing `facing` pressed on the next frame would let through, the game taking the
/// press: each shot whose first touch within `horizon` Link would parry standing with that facing (the turn alone)
/// but takes while the use holds his shield down. The forecast's answer to "does this attack cost me a parry"
/// (`crate::exposed` prices any shot near the attack; this one reads the shield). Whether the game takes the press
/// (a busy weapon slot, no bombs, the blue candle used) is the caller's: a refused press leaves the shield up.
pub fn parries_lost(mem: &[u8; RAM_SIZE], kind: ActionKind, facing: u8, horizon: u32) -> Vec<(usize, Forecast)> {
    let Some(attack) = Guard::attacking(mem, kind, facing, 1) else {
        return Vec::new();
    };
    let turned = Guard { facing, down: 0..0, shield: attack.shield };
    forecast_all(mem, &attack, horizon)
        .into_iter()
        .filter(|&(slot, f)| {
            f.touch == Touch::Harmed
                && forecast(mem, slot, &turned, horizon) == Some(Forecast { frame: f.frame, touch: Touch::Parried })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::ShieldWatch;
    use crate::blocks::tests::{parry_frame, shield_ram};

    const DIRS: [u8; 4] = [1, 2, 4, 8];

    #[test]
    fn each_shot_type_needs_its_shield() {
        for t in 0..0x53 {
            assert_eq!(needs(t), None);
        }
        for t in [0x53, 0x54, 0x5B, 0x5C] {
            assert_eq!(needs(t), Some(Needs::AnyShield), "{t:#x}");
        }
        for t in [0x55, 0x57, 0x58, 0x59] {
            assert_eq!(needs(t), Some(Needs::MagicShield), "{t:#x}");
        }
        for t in [0x56, 0x5A] {
            assert_eq!(needs(t), Some(Needs::Unblockable), "{t:#x}");
        }
        for t in 0x5D..=0xFF {
            assert_eq!(needs(t), None, "{t:#x}");
        }
    }

    #[test]
    fn the_shield_parries_head_on_only_and_never_while_down() {
        // Head on: Link right against a shot flying left, left against right, down against up, up against down.
        const HEAD_ON: [(u8, u8); 4] = [(1, 2), (2, 1), (4, 8), (8, 4)];
        for t in 0x53..=0x5C {
            let small = matches!(t, 0x53 | 0x54 | 0x5B | 0x5C);
            let magic = small || matches!(t, 0x55 | 0x57 | 0x58 | 0x59);
            for (shield, fits) in [(Shield::Small, small), (Shield::Magic, magic)] {
                for &shot in &DIRS {
                    for &link in &DIRS {
                        let head_on = HEAD_ON.contains(&(link, shot));
                        assert_eq!(parries(t, shot, link, 0, shield), head_on && fits, "{t:#x} {shot} {link}");
                        for state in [0x10, 0x11, 0x20, 0x21, 0x31, 0x40] {
                            assert!(!parries(t, shot, link, state, shield));
                        }
                    }
                }
            }
        }
        // A fireball's two bits: facing against either axis parries it.
        assert!(parries(0x55, 0x09, 2, 0, Shield::Magic));
        assert!(parries(0x55, 0x09, 4, 0, Shield::Magic));
        assert!(!parries(0x55, 0x09, 1, 0, Shield::Magic));
        assert!(!parries(0x55, 0x09, 8, 0, Shield::Magic));
        assert!(!parries(0x56, 0x09, 4, 0, Shield::Magic));
        // Link's state's low nibble does not drop the shield.
        assert!(parries(0x53, 2, 1, 0x0F, Shield::Small));
    }

    #[test]
    fn a_move_takes_the_first_bit_right_left_down_up() {
        let step = |dir| {
            let (mut x, mut y, mut frac) = (100u8, 100u8, 0u8);
            let moved = sub_step(&mut x, &mut y, &mut frac, 0xC0, dir);
            (x, y, moved)
        };
        assert_eq!(step(1), (103, 100, 3));
        assert_eq!(step(2), (97, 100, -3));
        assert_eq!(step(4), (100, 103, 3));
        assert_eq!(step(8), (100, 97, -3));
        assert_eq!(step(6), (97, 100, -3));
        assert_eq!(step(5), (103, 100, 3));
        assert_eq!(step(0), (100, 100, 0));
    }

    #[test]
    fn the_shield_watch_confirms_exactly_the_parries_the_rule_predicts() {
        for kind in [0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x5B, 0x5C] {
            for magic in [0u8, 1] {
                for &link in &DIRS {
                    for &shot in &[1u8, 2, 4, 8, 5, 6, 9, 10] {
                        let mut ram = shield_ram(kind);
                        ram[0x676] = magic;
                        ram[0x98] = link;
                        ram[0x98 + 11] = shot;
                        let before = ShieldWatch::new(&ram);
                        parry_frame(&mut ram, kind);
                        let shield = if magic == 1 { Shield::Magic } else { Shield::Small };
                        assert_eq!(
                            !before.collisions(&ram, 1).is_empty(),
                            parries(kind, shot, link, 0, shield),
                            "{kind:#x} magic {magic} link {link} shot {shot}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bounce_steps_follow_the_tables() {
        assert_eq!(bounce_step(8), (1, -2));
        assert_eq!(bounce_step(4), (-1, 2));
        assert_eq!(bounce_step(2), (-2, -1));
        assert_eq!(bounce_step(1), (2, -1));
        assert_eq!(after_parry(0x56), None);
        assert_eq!(after_parry(0x5A), None);
    }

    #[test]
    fn aim_index_matches_the_game() {
        assert_eq!(aim_index(40, 0), 0);
        assert_eq!(aim_index(0, 40), 8);
        assert_eq!(aim_index(40, 36), 4);
        assert_eq!(aim_index(40, 20), 2);
        assert_eq!(aim_index(40, 30), 3);
    }

    /// Link at (120, 141) facing `link_dir`, a flying shot of `kind` in slot 11 at `(x, y)` flying `dir`, the
    /// dungeon's bounds and an open floor.
    fn flying(kind: u8, x: u8, y: u8, dir: u8, link_dir: u8) -> Box<[u8; RAM_SIZE]> {
        let mut ram = Box::new([0u8; RAM_SIZE]);
        (ram[CUR_LEVEL], ram[ROOM_FIRST_UNWALKABLE_TILE]) = (1, 0x78);
        ram[ROOM_BOUND_LEFT..=ROOM_BOUND_DOWN].copy_from_slice(&[0x21, 0xD0, 0x5E, 0xBD]);
        (ram[OBJ_X], ram[OBJ_Y], ram[OBJ_DIR]) = (120, 141, link_dir);
        (ram[OBJ_TYPE + 11], ram[OBJ_STATE + 11], ram[OBJ_X + 11], ram[OBJ_Y + 11], ram[OBJ_DIR + 11]) =
            (kind, 0x10, x, y, dir);
        ram[OBJ_UNINITIALIZED + 11] = 1;
        ram[OBJ_ANIM_COUNTER + 11] = 3;
        ram[OBJ_QSPEED + 11] = 0xA0;
        ram[OBJ_MOVING_LIMIT + 11] = 0x51;
        ram
    }

    #[test]
    fn a_wall_tile_ahead_ends_a_flying_rock_but_not_a_sword_shot() {
        // A wall tile in Link's column, between him and a rock flying left at his row: the hotspot row is
        // (141 + 11 - 64) / 8 = 11; the tile 16 px ahead of the rock at x 140 is in column 124 / 8 = 15.
        for (kind, ends) in [(0x53, true), (0x57, false)] {
            let mut ram = flying(kind, 160, 141, 2, 1);
            ram[TILE_LAYOUT.0 + 15 * GRID_ROWS + 11] = 0x78;
            let seen = forecast(&ram, 11, &Guard::standing(&ram[..]), 32);
            assert_eq!(seen.is_none(), ends, "{kind:#x}");
        }
    }

    #[test]
    fn aquamentus_spreads_its_fireballs_on_even_frames() {
        // A fireball waiting (timer $10) level with Link far right; Aquamentus in slot 1 (after it) with its timer
        // running: on each even frame its Y gains the offset, so by the time it flies it no longer flies level.
        let mut ram = flying(0x55, 200, 141, 0x0A, 1);
        ram[OBJ_UNINITIALIZED + 11] = 0;
        (ram[OBJ_ATTR + 11], ram[OBJ_TIMER + 11]) = (0xE3, 0x10);
        (ram[FIREBALL_DIR_X + 11], ram[FIREBALL_QSPEED_X + 11], ram[FIREBALL_DIR_Y + 11]) = (2, 0x70, 8);
        (ram[OBJ_TYPE + 1], ram[OBJ_TIMER + 1]) = (AQUAMENTUS, 0x60);
        ram[INV_MAGIC_SHIELD] = 1;
        let level = forecast(&ram, 11, &Guard::standing(&ram[..]), 96);
        assert_eq!(level.map(|f| f.touch), Some(Touch::Parried));
        ram[AQUAMENTUS_FIREBALL_OFFSET + 11] = 1;
        assert_eq!(forecast(&ram, 11, &Guard::standing(&ram[..]), 96), None, "spread down past Link");
        ram[OBJ_TYPE + 1] = 0;
        assert_eq!(forecast(&ram, 11, &Guard::standing(&ram[..]), 96), level, "no Aquamentus, no spread");
    }

    #[test]
    fn a_rock_from_the_right_is_parried_facing_it_and_harms_mid_swing() {
        // 3 px a frame from 40 px right of Link: middles 36 px apart, touching under 9 after 10 moves (frame 11,
        // the init frame first).
        let ram = flying(0x53, 160, 141, 2, 1);
        let standing = Guard::standing(&ram[..]);
        assert_eq!(forecast(&ram, 11, &standing, 32), Some(Forecast { frame: 11, touch: Touch::Parried }));
        let away = Guard { facing: 2, ..standing.clone() };
        assert_eq!(forecast(&ram, 11, &away, 32), Some(Forecast { frame: 11, touch: Touch::Harmed }));
        let swing = Guard::attacking(&ram[..], ActionKind::Sword, 1, 1).unwrap();
        assert_eq!(forecast(&ram, 11, &swing, 32), Some(Forecast { frame: 11, touch: Touch::Harmed }));
        assert_eq!(parries_lost(&ram, ActionKind::Sword, 1, 32).len(), 1);
        assert!(parries_lost(&ram, ActionKind::Move, 1, 32).is_empty());
        // Pressed after the touch, or on its frame: the shield was up for it, or down.
        let late = Guard::attacking(&ram[..], ActionKind::Sword, 1, 12).unwrap();
        assert_eq!(forecast(&ram, 11, &late, 32), Some(Forecast { frame: 11, touch: Touch::Parried }));
        let last = Guard::attacking(&ram[..], ActionKind::Sword, 1, 11).unwrap();
        assert_eq!(forecast(&ram, 11, &last, 32), Some(Forecast { frame: 11, touch: Touch::Harmed }));
    }

    #[test]
    fn gates_close_the_touch() {
        let mut ram = flying(0x53, 160, 141, 2, 1);
        ram[INV_CLOCK] = 1;
        assert_eq!(forecast(&ram, 11, &Guard::standing(&ram[..]), 32), None);
        let mut ram = flying(0x53, 160, 141, 2, 1);
        ram[OBJ_STATE] = 0x40;
        assert_eq!(forecast(&ram, 11, &Guard::standing(&ram[..]), 32), None);
        // Invincible for 4 counts, one on each even frame: the touch of a waiting rock comes on frame 8.
        let mut ram = flying(0x53, 124, 141, 2, 2);
        ram[OBJ_TIMER + 11] = 20;
        ram[OBJ_INVINCIBILITY] = 4;
        ram[FRAME_COUNTER] = 0;
        let seen = forecast(&ram, 11, &Guard::standing(&ram[..]), 32);
        assert_eq!(seen, Some(Forecast { frame: 8, touch: Touch::Harmed }));
    }

    #[test]
    fn touch_reads_one_frame_as_the_game_decides_it() {
        let mut ram = flying(0x5C, 130, 141, 2, 1);
        ram[OBJ_ATTR + 11] = 0xE1;
        assert_eq!(touch(&ram[..], 11), Some(Touch::Parried));
        ram[OBJ_STATE] = 0x11;
        assert_eq!(touch(&ram[..], 11), Some(Touch::Harmed));
        ram[OBJ_STATE] = 0;
        ram[OBJ_STATE + 11] = 0x20;
        assert_eq!(touch(&ram[..], 11), None);
        ram[OBJ_STATE + 11] = 0x10;
        ram[OBJ_X + 11] = 140;
        assert_eq!(touch(&ram[..], 11), None);
    }
}

//! Range-aware danger in Link's terms (the fresh generation's observation, `env::observation` `entity_threat`;
//! docs/experiments/round40.md "Observation v7's danger block"): when the game's touch test would pass within a
//! horizon of frames, and the owner's **shooter's threat lane**. Arithmetic on the current RAM and tile grid only: no
//! emulator step, nothing looked ahead.
//!
//! **Range-aware** (the owner, Nov 23): a monster or shot that cannot reach Link within the horizon is "not soon", not
//! a far-away hit, so the columns speak in frames to contact and stop at the horizon ([`first_touch`]).
//!
//! **The threat lane** (the owner: "maybe 3 tiles (ish, you measure) in front of the enemies with projectiles [...]
//! standing 1 tile away when their projectile is ready to fire is the right time"): per shooter that fires along its
//! facing ([`shooter`]), whether Link's middle is in the lane its next shot would fly, the frames until that shot
//! could touch him at the shot's speed ([`lane`]), and only while he could not leave the lane first (cut off where
//! he still can): off while the shooter's shot flies (the game lets it shoot again only after).

use crate::contact::{self, TOUCH};
use crate::tiles::Grid;

/// asm:ObjType ($34F + slot).
const OBJ_TYPE: usize = 0x34F;
/// asm:ObjX / asm:ObjY ($70 / $84 + slot).
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
/// asm:ObjDir ($98 + slot): 1 right, 2 left, 4 down, 8 up.
const OBJ_DIR: usize = 0x98;
/// asm:ObjState ($AC + slot): a Goriya's bit 7 is set while it waits for its boomerang.
const OBJ_STATE: usize = 0xAC;
/// asm:ObjMetastate ($405 + slot), asm:ObjStunTimer ($3D + slot).
const OBJ_METASTATE: usize = 0x405;
const OBJ_STUN: usize = 0x3D;
/// asm:InvClock ($66C): no shooter of [`shooter`] moves or shoots while it is held (asm:Goriya_Update's throw test,
/// asm:Shooter_RunShootTimer).
const INV_CLOCK: usize = 0x66C;
/// asm:ObjShootTimer ($451 + slot): a walking shooter stands still from $30 and its shot leaves at $10
/// (asm:Shooter_RunShootTimer).
const OBJ_SHOOT_TIMER: usize = 0x451;
/// asm:ObjAttr ($4BF + slot).
const OBJ_ATTR: usize = 0x4BF;
/// asm:ObjInvincibilityTimer ($4F0 + slot); Link's is slot 0: no touch harms him while it runs.
pub const OBJ_INVINCIBILITY_TIMER: usize = 0x4F0;
/// The shoot timer's value at which the shot leaves.
const SHOT_LEAVES: u8 = 0x10;
/// asm:ObjGridOffset ($394 + slot): signed pixels moved since the last grid point (16 px apart).
const OBJ_GRID_OFFSET: usize = 0x394;
/// asm:ObjQSpeedFrac ($3BC + slot).
const OBJ_QSPEED: usize = 0x3BC;
/// asm:ObjRemDistance ($394 + slot, an alias of ObjGridOffset): a blue Wizzrobe's pixels of teleport left.
const OBJ_REM_DISTANCE: usize = 0x394;
/// The blue Wizzrobe (asm:Wizzrobe_Blue_Update) and its magic's speed, pixels a frame (zelda-asm enemies.md "Wizzrobe").
const BLUE_WIZZROBE: u8 = 0x23;
const MAGIC_SPEED: f32 = 3.0;
/// The magic's middle from its corner, the Wizzrobe's corner when cast: it is 8 pixels wide (ObjAttr `$40`,
/// asm:Obj_GetMiddle).
const MAGIC_MIDDLE_X: f32 = 4.0;
/// asm:ObjDir values.
const DIR_RIGHT: u8 = 1;
const DIR_LEFT: u8 = 2;
const DIR_DOWN: u8 = 4;
const DIR_UP: u8 = 8;
/// A red Goriya's expected frames to its throw once it may throw: 2 of 256 frames qualify
/// (asm:Walker_SetInputDirAndTryThrowBoomerang).
pub const RED_GORIYA_WAIT: f32 = 128.0;

/// The horizon the observation uses, in frames: hits are decided in an action's first frames (round 36: half by
/// frame 2, three quarters by frame 4; the bench's choice, round40.md).
pub const HORIZON: usize = 16;
/// Frames past the time Link needs to leave a lane during which a shot arriving still counts (the bench's choice).
pub const LANE_SLACK: f32 = 0.0;
/// A lane's wait when the shooter walks: its next shot needs a stop of 32 frames first (asm:Shooter_RunShootTimer).
pub const WALKING_WAIT: f32 = 33.0;
/// The `near_*` columns' scale: a gap this wide (pixels before the touch test passes) or wider reads 1.
pub const NEAR_SCALE: f32 = 16.0;

/// What a shooter fires along its facing ([`shooter`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shooter {
    /// The shot's speed, pixels a frame (q-speed / 64).
    pub speed: f32,
    /// How far the shot flies, pixels (the boomerang turns back after $51).
    pub reach: f32,
    /// A tile it cannot cross stops the shot (the rock, asm:MonsterShot_Update).
    pub walls: bool,
    /// The Goriya's throw (ObjTimer, ObjState bit 7), not the walking shooters' shoot timer.
    pub goriya: bool,
}

/// The shooters whose shot flies straight along their facing (zelda-asm enemies.md): Lynels `$01/$02` (sword shot
/// `$57`, 3 px a frame, over tiles), Moblins `$03/$04` (arrow `$5B`, 2, over tiles), Goriyas `$05/$06` (boomerang
/// `$5C`, 2.5 for `$51` pixels), Octoroks `$07-$0A` (rock `$53`, 3, stopped by walls). Aimed shots (Zora, Aquamentus,
/// Gleeok, Gohma fireballs) and the red Wizzrobe's magic are not lanes: their shots are seen by the contact columns
/// once they exist. The blue Wizzrobe's lane is its own test ([`wizzrobe_lane`], schema 13), not a shooter's.
pub fn shooter(obj_type: u8) -> Option<Shooter> {
    let s = |speed, reach, walls, goriya| Some(Shooter { speed, reach, walls, goriya });
    match obj_type {
        0x01 | 0x02 => s(3.0, 256.0, false, false),
        0x03 | 0x04 => s(2.0, 256.0, false, false),
        0x05 | 0x06 => s(2.5, 81.0, false, true),
        0x07..=0x0A => s(3.0, 256.0, true, false),
        _ => None,
    }
}

/// The first frame `t` in `from..=horizon` at which the touch test passes for middles offset by `offset(t)`, and the
/// smallest gap before it passes (max(|dx|, |dy|) − 9, at least 0) over frames `0..=horizon`.
pub fn first_touch(offset: impl Fn(f32) -> (f32, f32), from: usize, horizon: usize) -> (Option<usize>, f32) {
    let mut first = None;
    let mut closest = f32::INFINITY;
    for t in 0..=horizon {
        let (rx, ry) = offset(t as f32);
        let gap = rx.abs().max(ry.abs()) - TOUCH;
        if gap < 0.0 && first.is_none() && t >= from {
            first = Some(t);
        }
        closest = closest.min(gap);
    }
    (first, closest.max(0.0))
}

/// `(horizon + 1 - t) / (horizon + 1)` for a touch at frame `t`, 0 for none: 1 touching now, falling to 0 at the
/// horizon ("not soon").
pub fn soon(t: Option<usize>, horizon: usize) -> f32 {
    t.map_or(0.0, |t| ((horizon + 1 - t.min(horizon + 1)) as f64 / (horizon + 1) as f64) as f32)
}

/// A shooter's lane against Link ([`lane`]); a blue Wizzrobe's fields mean what [`wizzrobe_lane`] says.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lane {
    /// The shooter can fire: live, not stunned, no clock held (2.0.3.0, the owner, Dec 4: a frozen Goriya is not ready
    /// to throw), its last shot not flying (a Goriya not waiting for its boomerang; a walking shooter not between its
    /// shot's release and its next walk).
    pub ready: bool,
    /// Frames until its next shot can leave (a walking shooter [`WALKING_WAIT`]).
    pub wait: f32,
    /// Link's middle is in the lane the shot would fly: ahead along the facing, within 9 pixels across, within
    /// the shot's reach (and before a wall for the rock).
    pub inside: bool,
    /// Frames until that shot touches Link where he stands (`None` outside the lane).
    pub arrival: Option<f32>,
    /// Frames Link needs to leave the lane sideways (the nearer side a wall leaves open; infinite when neither).
    pub leave: f32,
}

/// The lane of the shooter in RAM `slot` against Link (corner `$70`, `$84`), the walls from `grid`; `None` for an
/// object that is not a [`shooter`] or a blue Wizzrobe ([`wizzrobe_lane`], schema 13). `watch` holds the slot's memory
/// (`crate::watch`): a Goriya's throw timer, drawn at random by its catch, is read as a player knows it
/// (`crate::shooter::goriya_timer`, schema 11), not as RAM holds it, and its "wants to shoot" as its decisions show it
/// ([`crate::watch::Slot::wish`]), not the byte.
pub fn lane(ram: &[u8], slot: usize, grid: &Grid, watch: &crate::watch::Watch) -> Option<Lane> {
    let obj_type = ram[OBJ_TYPE + slot];
    if obj_type == BLUE_WIZZROBE {
        return Some(wizzrobe_lane(ram, slot, grid, watch));
    }
    let s = shooter(obj_type)?;
    let live = ram[OBJ_METASTATE + slot] == 0 && ram[OBJ_STUN + slot] == 0 && ram[INV_CLOCK] == 0;
    let (ready, wait) = if s.goriya {
        // It throws when its timer is 0 and it wants to; the wish is set only at a grid point, so without it the
        // next throw is at least the frames to the next grid point away. A red Goriya (`$06`) throws besides only on
        // a frame whose random byte is $23 or $77 (2 of 256): its throw is a lottery, 128 frames away on average.
        // Measured on 2.0.0.13's replays (round40.md "The lane against the game"): the timer alone read 0 eight
        // frames before most throws.
        let memory = watch.slot(slot);
        let memory = if memory.kind == obj_type { memory } else { crate::watch::Slot::default() };
        let timer = crate::shooter::goriya_timer(ram, slot, &memory.memory);
        let wait = if obj_type == 0x06 {
            timer.max(RED_GORIYA_WAIT)
        } else {
            let speed = (ram[OBJ_QSPEED + slot] as f32 / 64.0).max(0.25);
            let moved = (ram[OBJ_GRID_OFFSET + slot] as i8).unsigned_abs() as f32 % 16.0;
            let unset = timer.max(((16.0 - moved) / speed).ceil());
            memory.wish * timer + (1.0 - memory.wish) * unset
        };
        (live && ram[OBJ_STATE + slot] & 0x80 == 0, wait)
    } else {
        let timer = ram[OBJ_SHOOT_TIMER + slot];
        if timer > SHOT_LEAVES {
            (live, (timer - SHOT_LEAVES) as f32)
        } else {
            (live && timer == 0, WALKING_WAIT)
        }
    };
    let dir = ram[OBJ_DIR + slot];
    let (fx, fy): (f32, f32) = match dir & 0x0F {
        1 => (1.0, 0.0),
        2 => (-1.0, 0.0),
        4 => (0.0, 1.0),
        8 => (0.0, -1.0),
        _ => (0.0, 0.0),
    };
    let (x, y) = (ram[OBJ_X + slot] as f32, ram[OBJ_Y + slot] as f32);
    let (lx, ly) = (ram[OBJ_X] as f32, ram[OBJ_Y] as f32);
    let (mx, my) = (x + contact::middle_x(ram[OBJ_ATTR + slot]), y + 8.0);
    let (rx, ry) = (lx + 8.0 - mx, ly + 8.0 - my);
    let along = rx * fx + ry * fy;
    let across = rx * fy.abs() + ry * fx.abs();
    // The rock stops at the first tile it cannot cross (the walker's test along its path, to the screen's width).
    let reach = if s.walls { s.reach.min(contact::travel_up_to(x, y, fx, fy, grid, 256)) } else { s.reach };
    let facing = fx != 0.0 || fy != 0.0;
    let inside = ready && facing && along > 0.0 && across.abs() < TOUCH && along - (TOUCH - 1.0) <= reach;
    let arrival = inside.then(|| wait + 1.0 + (along - (TOUCH - 1.0)).max(0.0) / s.speed);
    let leave = if inside { leave_band(lx, ly, fy.abs(), fx.abs(), across, TOUCH, grid) } else { f32::INFINITY };
    Some(Lane { ready, wait, inside, arrival, leave })
}

// --- Patra's orbiters (2.0.4.0, W2) ---

/// Patra's slot (asm:Patra_Update).
const PATRA_SLOT: usize = 1;
/// asm:ObjTimer ($28 + slot): slot 2's is Patra's maneuver timer (asm:Patra_Update@TryChangeManeuver).
const OBJ_TIMER: usize = 0x28;
const MANEUVER_TIMER_SLOT: usize = 2;
/// The child whose angle 0 lets the maneuver flip (asm:Patra_Update@TryChangeManeuver).
const ANGLE_WATCH_SLOT: usize = 3;
/// asm:ObjAngleFrac ($380 + slot), asm:ObjAngleWhole ($394 + slot, the byte a walker keeps its grid offset in): an
/// orbiter's angle, 32 steps a circle.
const OBJ_ANGLE_FRAC: usize = 0x380;
const OBJ_ANGLE_WHOLE: usize = 0x394;
/// asm:ObjOrbitFracX / asm:ObjOrbitFracY ($412 / $41F + slot): an orbiter's position fractions; in a flyer's slot
/// (Patra's) the same bytes are asm:Flyer_ObjPosFrac and asm:Flyer_ObjSpeed.
const OBJ_ORBIT_FRAC_X: usize = 0x412;
const OBJ_ORBIT_FRAC_Y: usize = 0x41F;
/// asm:Flyer_ObjOffsetX / asm:Flyer_ObjOffsetY ($46B / $478 + slot): the pixels Patra moved on the last frame it
/// updated, which every child adds on its next (asm:Patra_UpdateChild_State1Orbit).
const FLYER_OFFSET_X: usize = 0x46B;
const FLYER_OFFSET_Y: usize = 0x478;
/// asm:Patra_ObjManeuverIndex ($45E + slot): the children's orbit pattern, 0 or 1.
const PATRA_MANEUVER: usize = 0x45E;
/// asm:Flyer_Move counts only these bits of the speed.
const FLYER_SPEED_BITS: u8 = 0xE0;
/// asm:Flyer_ObjFlyingState ($444 + slot): 0 while a flyer speeds up, a unit a frame (asm:Flyer_State0SpeedUp).
const FLYER_FLYING_STATE: usize = 0x444;
/// Patra's top speed (counted bits): its speed-up ends there (zelda-asm enemies.md "# Patra", Behaviour).
const PATRA_TOP_SPEED: u8 = 0x40;
/// asm:Patra_ManeuverTimes' entry that every flip but the one on Patra's death reloads the timer with.
const MANEUVER_RELOAD: u8 = 0xFF;
/// asm:Math_OrbitSines: half a sine wave in 16 steps.
const ORBIT_SINES: [u8; 16] =
    [0x00, 0x18, 0x30, 0x47, 0x5A, 0x6A, 0x76, 0x7D, 0x80, 0x7D, 0x76, 0x6A, 0x5A, 0x47, 0x30, 0x18];
const PATRA_CHILD1: u8 = crate::enums::enemy::PATRA_CHILD1;
const PATRA_CHILD2: u8 = crate::enums::enemy::PATRA_CHILD2;

/// Whether the object type is a Patra child (`$25`, `$26`).
pub fn is_orbiter(obj_type: u8) -> bool {
    matches!(obj_type, PATRA_CHILD1 | PATRA_CHILD2)
}

/// A Patra child's 5.8 angle after one frame's step: `$70`/256 of a step for type `$25`, `$60` for `$26`, 32 steps a
/// circle (asm:Obj_DecreaseOrbitAngle).
fn orbit_step(kind: u8, angle: u16) -> u16 {
    angle.wrapping_sub(if kind == PATRA_CHILD1 { 0x70 } else { 0x60 }) & 0x1FFF
}

/// One orbiting Patra child on the frames ahead ([`orbit_path`]): its own state, the angle of the child that gates
/// the pattern flip, and Patra's flight, each as the game's frame updates them.
#[derive(Clone, Debug)]
pub struct Orbit {
    kind: u8,
    q_speed: u16,
    /// ObjX/ObjY with their orbit fractions, 8.8.
    x: u16,
    y: u16,
    /// ObjAngleWhole/ObjAngleFrac, 5.8.
    angle: u16,
    /// Slot 3's kind and angle while it orbits (None: its angle byte stays as RAM holds it).
    watch: Option<(u8, u16)>,
    watch_whole: u8,
    maneuver: u8,
    timer: u8,
    /// Patra updates (not in its spawn cloud, read as lasting: it ends on the room's ~15th frame): it flies and may
    /// flip the pattern.
    patra_live: bool,
    patra_dir: u8,
    /// Flyer_ObjSpeed, and whether it still speeds up.
    patra_speed: u8,
    speeding: bool,
    patra_frac: u8,
    /// The displacement the child adds on its next frame.
    offset: (i8, i8),
}

impl Orbit {
    /// The high bits of the table value the (Y, X) steps use (asm:Patra_Child1RotationCosineBits,
    /// asm:Patra_Child2RotationBits, asm:Patra_Child1RotationSineBits, which overlap): type `$25` (6, 6) in pattern 0,
    /// (5, 6) in 1, the ring half as tall; type `$26` (5, 5), then (6, 6), twice as wide.
    fn bits(&self) -> (u32, u32) {
        match (self.kind, self.maneuver & 1) {
            (PATRA_CHILD1, 0) => (6, 6),
            (PATRA_CHILD1, _) => (5, 6),
            (_, 0) => (5, 5),
            _ => (6, 6),
        }
    }
}

impl Iterator for Orbit {
    type Item = (f32, f32);

    /// The child's corner (ObjX, ObjY) one frame on (asm:Patra_UpdateChild_State1Orbit, then Patra's own update:
    /// its flight and the pattern flip).
    fn next(&mut self) -> Option<(f32, f32)> {
        self.timer = self.timer.saturating_sub(1);
        self.x = self.x.wrapping_add((self.offset.0 as i16 as u16) << 8);
        self.y = self.y.wrapping_add((self.offset.1 as i16 as u16) << 8);
        self.angle = orbit_step(self.kind, self.angle);
        let a = (self.angle >> 8) as u8;
        let (cosine_bits, sine_bits) = self.bits();
        // asm:Obj_MoveAlongOrbit: X by +sin, Y by -cos (the sine a quarter circle ahead), each the q-speed times the
        // table value's top bits (asm:Math_ShiftMultiply).
        let product = |index: u8, bits: u32| self.q_speed * u16::from(ORBIT_SINES[usize::from(index & 0x0F)] >> (8 - bits));
        let dx = product(a, sine_bits);
        self.x = if a & 0x10 != 0 { self.x.wrapping_sub(dx) } else { self.x.wrapping_add(dx) };
        let dy = product(a.wrapping_add(8), cosine_bits);
        self.y = if a.wrapping_sub(8) & 0x10 != 0 { self.y.wrapping_sub(dy) } else { self.y.wrapping_add(dy) };
        if let Some((kind, angle)) = self.watch {
            let angle = orbit_step(kind, angle);
            self.watch = Some((kind, angle));
            self.watch_whole = (angle >> 8) as u8;
        }
        if self.patra_live {
            // asm:Patra_ControlFlight, then asm:Flyer_Move: a pixel along its facing on each carry of the speed's
            // counted bits into its fraction, the facing kept (it turns every $10 frames: unknown here).
            if self.speeding {
                self.patra_speed = self.patra_speed.wrapping_add(1);
                self.speeding = self.patra_speed & FLYER_SPEED_BITS < PATRA_TOP_SPEED;
            }
            let (frac, carry) = self.patra_frac.overflowing_add(self.patra_speed & FLYER_SPEED_BITS);
            self.patra_frac = frac;
            let d = self.patra_dir;
            let axis = |plus: u8, minus: u8| i8::from(carry && d & plus != 0) - i8::from(carry && d & minus != 0);
            self.offset = (axis(1, 2), axis(4, 8));
            if self.timer == 0 && self.watch_whole == 0 {
                self.maneuver ^= 1;
                self.timer = MANEUVER_RELOAD;
            }
        }
        Some(((self.x >> 8) as f32, (self.y >> 8) as f32))
    }
}

/// The frames ahead of the Patra child (`$25`, `$26`) in RAM `slot` (`None`: no child there, or one still waiting to
/// appear): an endless [`Orbit`] of its corners (ObjX, ObjY), the first one frame from now. A child's ObjDir is `$80`
/// (asm:Patra_UpdateChild: unused), so [`contact::velocity`] reads it as standing, though it moves 2-4 pixels a frame.
/// Exact while Patra keeps its facing and is out of its spawn cloud; only Patra's turns are unknown (2.0.3.0's Patra
/// slices, `~/zelda/slices/2.0.3.0-a3-mwg-s1/patra-bypass/`, 21 files, every orbiting child-frame over 16 frames: to
/// the pixel given Patra's real moves; as here, 1.1 pixels off on average and at most 6 on the 16th frame, against 46
/// and 64 for the child read as standing). Whether it can touch Link is not asked: Patra's state 0 (the last child
/// not out yet) and the child's invincibility timer stop that.
pub fn orbit_path(ram: &[u8], slot: usize) -> Option<Orbit> {
    let kind = ram[OBJ_TYPE + slot];
    if !is_orbiter(kind) || ram[OBJ_STATE + slot] == 0 {
        return None;
    }
    let angle = |s: usize| u16::from(ram[OBJ_ANGLE_WHOLE + s] & 0x1F) << 8 | u16::from(ram[OBJ_ANGLE_FRAC + s]);
    let (w, p) = (ANGLE_WATCH_SLOT, PATRA_SLOT);
    let watching = is_orbiter(ram[OBJ_TYPE + w]) && ram[OBJ_STATE + w] != 0;
    Some(Orbit {
        kind,
        q_speed: u16::from(ram[OBJ_QSPEED + slot]),
        x: u16::from(ram[OBJ_X + slot]) << 8 | u16::from(ram[OBJ_ORBIT_FRAC_X + slot]),
        y: u16::from(ram[OBJ_Y + slot]) << 8 | u16::from(ram[OBJ_ORBIT_FRAC_Y + slot]),
        angle: angle(slot),
        watch: watching.then(|| (ram[OBJ_TYPE + w], angle(w))),
        watch_whole: ram[OBJ_ANGLE_WHOLE + w],
        maneuver: ram[PATRA_MANEUVER + p],
        timer: ram[OBJ_TIMER + MANEUVER_TIMER_SLOT],
        patra_live: ram[OBJ_METASTATE + p] == 0
            && matches!(ram[OBJ_TYPE + p], crate::enums::enemy::PATRA | crate::enums::enemy::PATRA2),
        patra_dir: ram[OBJ_DIR + p],
        patra_speed: ram[OBJ_ORBIT_FRAC_Y + p],
        speeding: ram[FLYER_FLYING_STATE + p] == 0,
        patra_frac: ram[OBJ_ORBIT_FRAC_X + p],
        offset: (ram[FLYER_OFFSET_X + p] as i8, ram[FLYER_OFFSET_Y + p] as i8),
    })
}

/// Frames Link at corner (`lx`, `ly`) needs to bring his offset `across` from a line (along the unit axis (`px`,
/// `py`)) to `band` pixels or more, walking at [`contact::LINK_SPEED`] to the nearer side the walls let him reach
/// ([`contact::travel`]); infinite when neither.
fn leave_band(lx: f32, ly: f32, px: f32, py: f32, across: f32, band: f32, grid: &Grid) -> f32 {
    let mut leave = f32::INFINITY;
    for sign in [1.0f32, -1.0] {
        let need = band - sign * across;
        if contact::travel(lx, ly, sign * px, sign * py, grid) >= need {
            leave = leave.min((need / contact::LINK_SPEED).ceil());
        }
    }
    leave
}

/// The blue Wizzrobe's cast lane (schema 13, 2.0.4.0 O1, encoding A; `~/zelda/research/wizzrobe-lane.md`): it casts
/// its magic `$58` (3 px a frame along its facing, over every tile, to the room's edge) only on a frame whose
/// asm:FrameCounter is a multiple of 32, when it is not teleporting (ObjRemDistance 0) and no clock is held
/// (asm:Wizzrobe_Blue_TryShooting, asm:Wizzrobe_ShootMagicShot), at Link in its lane, facing him:
/// - **row**: the high nibbles of the two Y values equal (Link from 13 px above its Y to 2 below, its Y being 16n − 3)
///   and it faces left if its X ≥ Link's, else right;
/// - **column**, tested only when the row test fails: Link's X exactly its X AND `$F0`, and it faces up if its Y ≥
///   Link's, else down (asm:Wizzrobe_Blue_TryShooting_CheckColumn).
///
/// `ready`: live, not teleporting, no clock (the 4-shot limit and a free slot, which the cast also needs, are not
/// read). `wait`: the frames to the next beat as the watch counts them since a shot was seen leaving
/// ([`crate::watch::Watch::beat`], in 2-frame steps: `room_state` `shot_beat_time` × 32), 0 before one was seen (the
/// cautious "may be now"). `inside`: the test above with Link and the Wizzrobe where they stand. `arrival`: inside,
/// the spell's touch on Link standing (`wait` + 1 + (the gap along its line − 8) / 3; the spell starts at the
/// Wizzrobe's corner and is 8 pixels wide, ObjAttr `$40`: its middle is X + 4, asm:Shooter_Shoot), `None` when it
/// would pass him (a row cast at Link 9 to 13 px above it). `leave`: the frames to leave the cast lane (to the next
/// nibble's row, or a pixel off the column) when he can do it before the beat (`wait` is rounded up to 2-frame steps,
/// so the beat may be one frame sooner), else to leave the spell's 9-pixel band sideways; the walls as for the other
/// shooters.
pub fn wizzrobe_lane(ram: &[u8], slot: usize, grid: &Grid, watch: &crate::watch::Watch) -> Lane {
    let ready = ram[OBJ_METASTATE + slot] == 0 && ram[OBJ_REM_DISTANCE + slot] == 0 && ram[INV_CLOCK] == 0;
    let beat = crate::watch::SHOT_BEAT;
    let wait = watch.beat().map_or(0.0, |since| f32::from(beat - (since % beat & !1)));
    let (x, y, dir) = (ram[OBJ_X + slot], ram[OBJ_Y + slot], ram[OBJ_DIR + slot]);
    let (lx, ly) = (ram[OBJ_X], ram[OBJ_Y]);
    let row = ly & 0xF0 == y & 0xF0;
    let inside = ready
        && if row {
            dir == if x >= lx { DIR_LEFT } else { DIR_RIGHT }
        } else {
            lx == x & 0xF0 && dir == if y >= ly { DIR_UP } else { DIR_DOWN }
        };
    let (mx, my) = (x as f32 + MAGIC_MIDDLE_X, y as f32 + 8.0);
    let (rx, ry) = (lx as f32 + 8.0 - mx, ly as f32 + 8.0 - my);
    // Along the spell's line and across it (a row cast flies along X).
    let (along, across) = if row { (rx.abs(), ry) } else { (ry.abs(), rx) };
    let arrival = (inside && across.abs() < TOUCH)
        .then(|| wait + 1.0 + (along - (TOUCH - 1.0)).max(0.0) / MAGIC_SPEED);
    let (px, py) = if row { (0.0, 1.0) } else { (1.0, 0.0) };
    let (lxf, lyf) = (lx as f32, ly as f32);
    let leave = if !inside {
        f32::INFINITY
    } else {
        // The cast lane: a row's 16 nibble pixels (Link's Y from its Y AND $F0 to + 15), a column's one pixel.
        let cast = if row {
            let top = f32::from(y & 0xF0);
            let (down, up) = (top + 16.0 - lyf, lyf - top + 1.0);
            [(1.0f32, down), (-1.0, up)]
                .into_iter()
                .filter(|&(sign, need)| contact::travel(lxf, lyf, 0.0, sign, grid) >= need)
                .map(|(_, need)| (need / contact::LINK_SPEED).ceil())
                .fold(f32::INFINITY, f32::min)
        } else {
            leave_band(lxf, lyf, 1.0, 0.0, 0.0, 1.0, grid)
        };
        if cast < wait { cast } else { leave_band(lxf, lyf, px, py, across, TOUCH, grid) }
    };
    Lane { ready, wait, inside, arrival, leave }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watch::Watch;

    /// An open room (every tile walkable) with a live blue Wizzrobe in object slot 2 at (`x`, `y`) facing `dir`, Link
    /// at (`lx`, `ly`).
    fn room(x: u8, y: u8, dir: u8, lx: u8, ly: u8) -> Vec<u8> {
        let mut r = vec![0u8; 0x800];
        (r[OBJ_TYPE + 2], r[OBJ_X + 2], r[OBJ_Y + 2], r[OBJ_DIR + 2]) = (BLUE_WIZZROBE, x, y, dir);
        (r[OBJ_X], r[OBJ_Y]) = (lx, ly);
        r
    }

    const OPEN: Grid = [[0; crate::tables::GRID_COLS]; crate::tables::GRID_ROWS];

    /// Schema 13 (O1): asm:Wizzrobe_Blue_TryShooting's lane to the pixel (~/zelda/research/wizzrobe-lane.md §1): a
    /// sideways Wizzrobe at Y `$8D` (16n − 3) casts at Link from Y `$80` to `$8F` (13 above to 2 below) on the side it
    /// faces, never at the half square below (`$95`); one facing up or down only at Link's X exactly its X AND `$F0`.
    #[test]
    fn the_blue_wizzrobes_lane_is_the_games_test() {
        let w = Watch::default();
        let inside = |r: &[u8]| wizzrobe_lane(r, 2, &OPEN, &w).inside;
        for (ly, yes) in [(0x7F, false), (0x80, true), (0x85, true), (0x8D, true), (0x8F, true), (0x90, false),
                          (0x95, false)] {
            assert_eq!(inside(&room(0x60, 0x8D, DIR_LEFT, 0x30, ly)), yes, "facing left, Link Y ${ly:02X}");
            assert_eq!(inside(&room(0x60, 0x8D, DIR_RIGHT, 0x90, ly)), yes, "facing right, Link Y ${ly:02X}");
        }
        // Facing away along its row: no cast, and the column is not tested (Link in the row band).
        assert!(!inside(&room(0x60, 0x8D, DIR_RIGHT, 0x30, 0x8D)));
        assert!(inside(&room(0x60, 0x8D, DIR_LEFT, 0x60, 0x80)), "level X: it faces left (X ≥ Link's)");
        assert!(!inside(&room(0x60, 0x8D, DIR_UP, 0x60, 0x85)), "in the row band facing up: neither test passes");
        // The column: exactly its X AND $F0, facing him.
        for (lx, yes) in [(0x60, true), (0x5F, false), (0x61, false), (0x58, false), (0x68, false)] {
            assert_eq!(inside(&room(0x60, 0x5D, DIR_DOWN, lx, 0xAD)), yes, "below, Link X ${lx:02X}");
            assert_eq!(inside(&room(0x60, 0xAD, DIR_UP, lx, 0x5D)), yes, "above, Link X ${lx:02X}");
        }
        assert!(inside(&room(0x63, 0x5D, DIR_DOWN, 0x60, 0xAD)), "its X rounded down, Link's not");
        assert!(!inside(&room(0x60, 0x5D, DIR_UP, 0x60, 0xAD)), "facing away");
        // Teleporting, the clock, dying: not ready, no lane.
        let mut r = room(0x60, 0x8D, DIR_LEFT, 0x30, 0x8D);
        assert!(wizzrobe_lane(&r, 2, &OPEN, &w).ready && inside(&r));
        for (at, value) in [(OBJ_REM_DISTANCE + 2, 5u8), (INV_CLOCK, 1), (OBJ_METASTATE + 2, 0x10)] {
            r[at] = value;
            let l = wizzrobe_lane(&r, 2, &OPEN, &w);
            assert!(!l.ready && !l.inside && l.arrival.is_none() && l.leave.is_infinite(), "${at:03X}");
            r[at] = 0;
        }
        // A red Wizzrobe has no lane; `lane` routes the blue one here.
        assert_eq!(lane(&r, 2, &OPEN, &w), Some(wizzrobe_lane(&r, 2, &OPEN, &w)));
        r[OBJ_TYPE + 2] = 0x24;
        assert_eq!(lane(&r, 2, &OPEN, &w), None);
    }

    /// The beat as the watch counts it (2-frame steps), the spell's arrival at 3 px a frame, and the way out: the cast
    /// lane when Link can leave it before the beat (2 frames down from its row, 8 down or 4 up from half a square
    /// above), else the spell's band (6 frames from its line).
    #[test]
    fn the_blue_wizzrobes_wait_arrival_and_way_out() {
        let mut w = Watch::default();
        let on_row = room(0x60, 0x8D, DIR_LEFT, 0x30, 0x8D);
        let l = wizzrobe_lane(&on_row, 2, &OPEN, &w);
        // No shot seen: the beat may be now; the spell's middle (its X + 4) 44 px from Link's touches after
        // (44 - 8) / 3 frames more.
        assert_eq!((l.wait, l.arrival, l.leave), (0.0, Some(13.0), 6.0));
        for (since, wait) in [(0u8, 32.0f32), (10, 22.0), (11, 22.0), (31, 2.0)] {
            w.set_beat(Some(since));
            let l = wizzrobe_lane(&on_row, 2, &OPEN, &w);
            assert_eq!((l.wait, l.arrival), (wait, Some(wait + 13.0)), "since {since}");
            // 2 frames down beat a beat 2 frames away only for sure when it cannot be 1 (`wait` rounds up).
            assert_eq!(l.leave, if wait > 2.0 { 2.0 } else { 6.0 }, "since {since}");
        }
        w.set_beat(Some(10));
        let above = room(0x60, 0x8D, DIR_LEFT, 0x30, 0x85);
        assert_eq!(wizzrobe_lane(&above, 2, &OPEN, &w).leave, 4.0, "6 px up beats 11 down");
        // 13 px above its Y: in the lane, but its spell passes him by (middles 13 apart).
        let top = room(0x60, 0x8D, DIR_LEFT, 0x30, 0x80);
        let l = wizzrobe_lane(&top, 2, &OPEN, &w);
        assert!(l.inside && l.arrival.is_none());
        // The column: a pixel off it in one frame.
        let column = room(0x60, 0x5D, DIR_DOWN, 0x60, 0xAD);
        assert_eq!(wizzrobe_lane(&column, 2, &OPEN, &w).leave, 1.0);
    }
}

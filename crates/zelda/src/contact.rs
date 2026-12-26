//! The game's monster-touch test in Link-relative terms, and its straight-line extrapolation (observation schema 7,
//! `env::observation` `entity_rel` / `entity_contact`; docs/experiments/round36.md "What the observation lacks" §4,
//! §8). Arithmetic on the current RAM and tile grid only: no emulator step, no look-ahead.
//!
//! The game decides a touch in asm:Link_CheckMonsterTouch_NoReset: Link's middle and the object's middle
//! (asm:Obj_GetMiddle) both within 9 pixels on both axes. Floats are f32 in the order
//! `scripts/experiments/r36_hit_bench.py` computes them in numpy, so the two agree bit for bit
//! (`tests/test_obs_v7.py`).

use crate::tiles::{Grid, TileClass};

/// asm:ObjType ($34F + slot).
const OBJ_TYPE: usize = 0x34F;
/// asm:ObjDir ($98 + slot): 1 right, 2 left, 4 down, 8 up.
const OBJ_DIR: usize = 0x98;
/// asm:ObjState ($AC + slot).
const OBJ_STATE: usize = 0xAC;
/// asm:ObjQSpeedFrac ($3BC + slot): pixels a frame × 64.
const OBJ_QSPEED: usize = 0x3BC;
/// asm:ObjMetastate ($405 + slot): 0 normal, 1-4 spawning, $10-$14 dying.
const OBJ_METASTATE: usize = 0x405;
/// asm:ObjStunTimer ($3D + slot).
const OBJ_STUN: usize = 0x3D;
/// asm:ObjAttr ($4BF + slot): bit $40 is a half-width (8 px) object for asm:Obj_GetMiddle.
const OBJ_ATTR: usize = 0x4BF;
/// The first shot type (asm:ObjType $53 and up): a shot harms only while flying out.
const FIRST_SHOT: u8 = 0x53;
/// asm:InvClock ($66C): set by a taken clock (asm:Item_Take), cleared only by leaving the room
/// (asm:Link_ResetStateAndClock).
const INV_CLOCK: usize = 0x66C;
/// asm:ObjTimer ($28 + slot): a fireball holds still while it runs.
const OBJ_TIMER: usize = 0x28;
/// asm:ObjInvincibilityTimer ($4F0 + slot): nonzero while a monster flashes after a weapon hit.
const OBJ_INVINCIBILITY: usize = 0x4F0;
/// asm:Fireball_ObjDirToTargetX ($412 + slot, 1 right or 2 left) and asm:Fireball_ObjDirToTargetY ($437 + slot, 4
/// down or 8 up): the fireball's direction on each axis, taken toward Link on its first update.
const FIREBALL_DIR_X: usize = 0x412;
const FIREBALL_DIR_Y: usize = 0x437;
/// asm:Fireball_ObjQSpeedX ($41F + slot) and asm:Fireball_ObjQSpeedY ($444 + slot): its speed on each axis × 64, one
/// of the 9 pairs of asm:Fireball_QSpeedsX / asm:Fireball_QSpeedsY.
const FIREBALL_QSPEED_X: usize = 0x41F;
const FIREBALL_QSPEED_Y: usize = 0x444;
/// The fireballs (`$55` blockable, `$56` not; zelda-asm enemies.md "# Fireball").
const FIREBALLS: [u8; 2] = [0x55, 0x56];
/// Aquamentus (asm:Aquamentus_Update) and asm:Aquamentus_ObjFireballOffset ($478 + slot), a fireball's Y step.
const AQUAMENTUS: u8 = 0x3D;
const FIREBALL_FAN: usize = 0x478;
/// asm:Flyer_ObjFlyingState ($444 + slot) of a Peahat: state 5 (FlyerState_Delay) is the stop, the one state that
/// tests weapons (asm:Peahat_Update@DrawAndCheckCollisions).
const FLYER_STATE: usize = 0x444;
const FLYER_DELAY: u8 = 5;
/// ObjAttr bit $20 (ObjAttr_Untouchable): Link's weapons cannot touch it, and the shared collision pass skips its
/// invincibility test (asm:Collision_CheckMonsterVsWeaponsAndLink).
const ATTR_UNTOUCHABLE: u8 = 0x20;
/// The monsters that test their touch on Link without reading their own invincibility timer (zelda-asm enemies.md
/// "Order and gates", Exceptions): the Ghini `$21` (asm:Ghini_DrawAndCheckLinkCollision) and the flying Ghini `$22`,
/// the Wizzrobes `$23/$24` (asm:Wizzrobe_DrawAndCheckCollisions: the timer skips the weapons only), Ganon `$3E`
/// (asm:Ganon_CheckCollisions). The Peahat `$1A` in flight and Patra `$47/$48` with children left are
/// [`touches_while_flashing`]'s other cases.
const FLASHING_TOUCHERS: [u8; 5] = [0x21, 0x22, 0x23, 0x24, 0x3E];
const PEAHAT: u8 = 0x1A;
const PATRA: [u8; 2] = [0x47, 0x48];
const PATRA_CHILDREN: [u8; 2] = [0x25, 0x26];
/// Patra's object slot (asm:Patra_Update): its ObjState turns 1 when the last child appears (asm:Patra_UpdateChild).
const PATRA_SLOT: usize = 1;
/// The objects below the shots whose update has no clock test and which use no walker move, so the clock does not
/// stop them (zelda-asm items.md "Clock", Limits): Gohma `$33/$34` (asm:Gohma_Update), Manhandla `$3C`
/// (asm:Manhandla_Update), Gleeok `$42-$45` and a flying head `$46` (asm:Gleeok_Update), Patra `$47/$48` and its
/// children `$25/$26` (asm:Patra_Update), Ganon `$3E`, the blade traps `$49/$4A` (asm:Trap_Update_Full). Shots in
/// flight fly on too. They still cannot touch Link ([`harms_on_touch`]).
const CLOCK_PROOF: [u8; 15] = [0x25, 0x26, 0x33, 0x34, 0x3C, 0x3E, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A];

/// The touch test passes below this distance between middles on both axes (asm:Link_CheckMonsterTouch_NoReset).
pub const TOUCH: f32 = 9.0;
/// Frames the contact columns look ahead.
pub const HORIZON: usize = 32;
/// Link's walking speed, pixels a frame (MOVE 4 frames moves him 6).
pub const LINK_SPEED: f32 = 1.5;
/// The furthest a wall stop is searched, pixels.
pub const TRAVEL_LIMIT: u32 = 48;
/// A motion that no wall stops.
pub const UNSTOPPED: f32 = 1000.0;
/// Link standing, then walking N, S, W, E: his velocity sign per axis.
pub const MOTIONS: [(f32, f32); 5] = [(0.0, 0.0), (0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)];

/// Keese, Gleeok's heads and body, Peahat: they fly over every tile.
const FLIERS: [u8; 9] = [0x1B, 0x1C, 0x1D, 0x46, 0x2F, 0x42, 0x43, 0x44, 0x45];

/// The x offset of an object's middle from its corner (asm:Obj_GetMiddle: 4 for an 8-pixel-wide object, ObjAttr
/// bit $40; else 8). Y is always + 8, and Link's middle is his corner + 8 on both axes.
pub fn middle_x(attr: u8) -> f32 {
    if attr & 0x40 != 0 { 4.0 } else { 8.0 }
}

/// Whether the object in RAM `slot` can harm Link on touch this frame (asm:Link_CheckMonsterTouch): no clock held
/// (the first entry's `ORA InvClock`; 2.0.3.0, the owner, Dec 4: under the clock the frozen monsters read harmless),
/// then asm:Link_CheckMonsterTouch_NoReset's tests: a live object, not spawning or dying (ObjMetastate 0), not
/// stunned (ObjStunTimer 0), and a shot only while flying out (ObjState $10-$1F). Ganon alone enters at the second
/// entry, but the clock pumps Link's invincibility timer by `$10` a frame (asm:Mode5Play_UpdateWorld), so he too
/// harms on one frame in 33 only: read as never. Schema 13 (2.0.4.0, O3): not a monster flashing from a weapon hit
/// (ObjInvincibilityTimer nonzero), which the shared collision pass does not test against Link at all
/// (asm:Collision_CheckMonsterVsWeaponsAndLink returns before asm:Link_CheckMonsterTouch), unless it
/// [`touches_while_flashing`]; and a Patra child only once it orbits (its ObjState nonzero) and the last child has
/// appeared (Patra's ObjState, slot 1, nonzero): asm:Patra_UpdateChild_State1Orbit tests no collision before.
pub fn harms_on_touch(ram: &[u8], slot: usize) -> bool {
    let t = ram[OBJ_TYPE + slot];
    t != 0
        && ram[INV_CLOCK] == 0
        && ram[OBJ_METASTATE + slot] == 0
        && ram[OBJ_STUN + slot] == 0
        && (t < FIRST_SHOT || ram[OBJ_STATE + slot] & 0xF0 == 0x10)
        && (ram[OBJ_INVINCIBILITY + slot] == 0 || touches_while_flashing(ram, slot))
        && (!PATRA_CHILDREN.contains(&t) || (ram[OBJ_STATE + slot] != 0 && ram[OBJ_STATE + PATRA_SLOT] != 0))
}

/// Whether the object in RAM `slot` tests its touch on Link while its own invincibility timer runs (zelda-asm
/// enemies.md "Order and gates", Exceptions): every shot (asm:MonsterShot_CheckLinkCollision, no shared pass); an
/// object Link's weapons cannot touch (ObjAttr $20: the shared pass tests no timer for it); a [`FLASHING_TOUCHERS`]
/// type; a Peahat in flight (any flight state but the stop, asm:Peahat_Update@DrawAndCheckCollisions calls
/// asm:Link_CheckMonsterTouch itself); Patra while a child is left in slots 2-9 (asm:Patra_Update tests only its touch
/// then; without children it takes the shared pass).
pub fn touches_while_flashing(ram: &[u8], slot: usize) -> bool {
    let t = ram[OBJ_TYPE + slot];
    t >= FIRST_SHOT
        || ram[OBJ_ATTR + slot] & ATTR_UNTOUCHABLE != 0
        || FLASHING_TOUCHERS.contains(&t)
        || (t == PEAHAT && ram[FLYER_STATE + slot] != FLYER_DELAY)
        || (PATRA.contains(&t) && (2..=9).any(|s| PATRA_CHILDREN.contains(&ram[OBJ_TYPE + s])))
}

/// Whether one of Patra's children is left that isn't dying, out or still appearing. Without them she is the only one
/// in her room a weapon can hurt, and with them she can't be (asm:Patra_Update looks for their types in slots 2-9).
pub fn patra_has_children(ram: &[u8]) -> bool {
    (2..=9).any(|s| PATRA_CHILDREN.contains(&ram[OBJ_TYPE + s]) && ram[OBJ_METASTATE + s] < 0x10)
}

/// The clock holds the object in RAM `slot` where it stands (2.0.3.0, the owner, Dec 4: "That should STOP with the
/// clock, so the agent knows the enemy has paused"): `InvClock` set and a monster whose update the clock stops
/// (asm:Walker_Move@CheckStunned, asm:Wanderer_Update, each type's own test, zelda-asm items.md "Clock"); not a shot
/// in flight or a [`CLOCK_PROOF`] boss or trap. Its direction and q-speed bytes keep their last values
/// (`~/zelda/2.0.3.0-clocks.md` §1).
pub fn frozen(ram: &[u8], slot: usize) -> bool {
    let t = ram[OBJ_TYPE + slot];
    ram[INV_CLOCK] != 0 && t != 0 && t < FIRST_SHOT && !CLOCK_PROOF.contains(&t)
}

/// The object's velocity in pixels a frame from its direction and q-speed (ObjDir, ObjQSpeedFrac / 64): what it
/// moves now, not what it moved (a walker's measured motion is stale across a turn); (0, 0) while the clock holds it
/// ([`frozen`]), whatever those bytes still say. Schema 13 (2.0.4.0, O2): a fireball ([`fireball_velocity`]) by its
/// own pair.
pub fn velocity(ram: &[u8], slot: usize) -> (f32, f32) {
    if frozen(ram, slot) {
        return (0.0, 0.0);
    }
    if FIREBALLS.contains(&ram[OBJ_TYPE + slot]) {
        return fireball_velocity(ram, slot);
    }
    let d = ram[OBJ_DIR + slot];
    let s = ram[OBJ_QSPEED + slot] as f32 / 64.0;
    let axis = |plus: u8, minus: u8| (if d & plus != 0 { s } else { 0.0 }) - (if d & minus != 0 { s } else { 0.0 });
    (axis(1, 2), axis(4, 8))
}

/// A fireball's velocity (asm:Fireball_Update): (0, 0) through its hold, the frame it was made (ObjState 0: it aims on
/// its next update) and while its ObjTimer is above 1 (the timer runs down before the update, which moves it once
/// the timer reads 0: 17 still frames in all); then asm:Fireball_ObjQSpeedX / Y / 64 on each axis, the sign from
/// asm:Fireball_ObjDirToTargetX / Y. asm:Fireball_MoveOneAxis leaves ObjQSpeedFrac with the last axis's speed only,
/// so ObjDir and ObjQSpeedFrac read a sideways fireball as still. Aquamentus's fan comes on top, hold included
/// ([`aquamentus_fan`]).
pub fn fireball_velocity(ram: &[u8], slot: usize) -> (f32, f32) {
    let fan = aquamentus_fan(ram, slot);
    if ram[OBJ_STATE + slot] == 0 || ram[OBJ_TIMER + slot] > 1 {
        return (0.0, fan);
    }
    // A speed of 0 on an axis reads +0.0 whatever the direction bit (no -0.0 into the observation's bytes).
    let axis = |qspeed: u8, plus: bool| match qspeed as f32 / 64.0 {
        s if plus || s == 0.0 => s,
        s => -s,
    };
    let vx = axis(ram[FIREBALL_QSPEED_X + slot], ram[FIREBALL_DIR_X + slot] & 1 != 0);
    let vy = axis(ram[FIREBALL_QSPEED_Y + slot], ram[FIREBALL_DIR_Y + slot] & 4 != 0);
    (vx, vy + fan)
}

/// The Y drift Aquamentus adds to the `$55` fireball in RAM `slot`, pixels a frame (asm:Aquamentus_Shoot@SpreadOutFireballs):
/// while a live Aquamentus `$3D` waits for its next volley (its ObjTimer still nonzero after the next frame's count
/// down) and no clock is held, every `$55` object of the room moves its asm:Aquamentus_ObjFireballOffset (`$478` +
/// slot: 0, 1 or −1) on every second frame, which fans a volley out: ±0.5 a frame. 0 otherwise.
pub fn aquamentus_fan(ram: &[u8], slot: usize) -> f32 {
    let spreading = ram[INV_CLOCK] == 0
        && (1..=0xB).any(|s| {
            ram[OBJ_TYPE + s] == AQUAMENTUS && ram[OBJ_METASTATE + s] == 0 && ram[OBJ_TIMER + s] > 1
        });
    if ram[OBJ_TYPE + slot] == FIREBALLS[0] && spreading {
        f32::from(ram[FIREBALL_FAN + slot] as i8) / 2.0
    } else {
        0.0
    }
}

/// Whether a wall stops the object in RAM `slot` (a walking monster: not a shot, not a flier).
pub fn walks(ram: &[u8], slot: usize) -> bool {
    let t = ram[OBJ_TYPE + slot];
    t != 0 && t < FIRST_SHOT && !FLIERS.contains(&t)
}

/// The object's type in RAM `slot` (0: empty) and its ObjAttr.
pub fn slot_type(ram: &[u8], slot: usize) -> (u8, u8) {
    (ram[OBJ_TYPE + slot], ram[OBJ_ATTR + slot])
}

/// A tile class a walker crosses: walkable, the four door corridors, stairs.
fn crossable(class: u8) -> bool {
    [TileClass::Walkable, TileClass::DoorN, TileClass::DoorS, TileClass::DoorW, TileClass::DoorE, TileClass::Stairs]
        .iter()
        .any(|&c| c as u8 == class)
}

/// Pixels a 16 x 16 object with its corner at screen `(x, y)` moves along the unit step `(ux, uy)` before its lower
/// half (rows 8-15) meets a tile it cannot cross or the play area's edge, up to [`TRAVEL_LIMIT`].
pub fn travel(x: f32, y: f32, ux: f32, uy: f32, grid: &Grid) -> f32 {
    travel_up_to(x, y, ux, uy, grid, TRAVEL_LIMIT)
}

/// [`travel`] searched up to `limit` pixels.
pub fn travel_up_to(x: f32, y: f32, ux: f32, uy: f32, grid: &Grid, limit: u32) -> f32 {
    for s in 1..=limit {
        let step = s as f32;
        let nx = x + ux * step;
        let ny = (y + uy * step) - 64.0;
        let blocked = [nx, nx + 15.0].iter().any(|&cx| {
            [ny + 8.0, ny + 15.0].iter().any(|&cy| {
                let (c, r) = ((cx / 8.0).floor(), (cy / 8.0).floor());
                !(c >= 0.0 && c < 32.0 && r >= 0.0 && r < 22.0 && crossable(grid[r as usize][c as usize]))
            })
        });
        if blocked {
            return (s - 1) as f32;
        }
    }
    limit as f32
}

/// How soon (`(33 - t) / 33`, 0 never within [`HORIZON`]) and how close (the smallest gap before the touch test
/// passes, clipped to 0-64, / 32) an object and Link come, `offset(t)` their middles' offset after `t` frames.
pub fn approach(offset: impl Fn(f32) -> (f32, f32)) -> (f32, f32) {
    let mut first = HORIZON + 1;
    let mut closest = f32::INFINITY;
    for t in 0..=HORIZON {
        let (rx, ry) = offset(t as f32);
        let gap = rx.abs().max(ry.abs()) - TOUCH;
        if gap < 0.0 && first > HORIZON {
            first = t;
        }
        closest = closest.min(gap);
    }
    let soon = ((HORIZON + 1 - first) as f64 / (HORIZON + 1) as f64) as f32;
    (soon, closest.clamp(0.0, 64.0) / 32.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An object of `kind` in RAM slot 1 heading right at q-speed `$20` (half a pixel a frame), live, in ObjState
    /// `state`.
    fn room(kind: u8, state: u8) -> Vec<u8> {
        let mut r = vec![0u8; 0x800];
        (r[OBJ_TYPE + 1], r[OBJ_DIR + 1], r[OBJ_QSPEED + 1], r[OBJ_STATE + 1]) = (kind, 1, 0x20, state);
        r
    }

    /// 2.0.3.0 (the owner, Dec 4): under the clock a monster the clock stops reads standing and harmless, whatever its
    /// direction and q-speed bytes kept; a shot in flight and a boss the clock does not stop keep moving, harmless.
    #[test]
    fn the_clock_stops_the_monsters_and_every_touch() {
        for kind in [0x05u8, 0x23, 0x27, 0x2B, 0x17] {
            let mut r = room(kind, 0);
            assert_eq!((velocity(&r, 1), harms_on_touch(&r, 1), frozen(&r, 1)), ((0.5, 0.0), true, false), "${kind:02X}");
            r[INV_CLOCK] = 1;
            assert_eq!((velocity(&r, 1), harms_on_touch(&r, 1), frozen(&r, 1)), ((0.0, 0.0), false, true), "${kind:02X}");
        }
        for (kind, state) in [(0x5Cu8, 0x10u8), (0x42, 0), (0x3E, 0), (0x49, 0), (0x25, 1)] {
            let mut r = room(kind, state);
            assert!(harms_on_touch(&r, 1), "${kind:02X}");
            r[INV_CLOCK] = 1;
            assert_eq!((velocity(&r, 1), harms_on_touch(&r, 1), frozen(&r, 1)), ((0.5, 0.0), false, false), "${kind:02X}");
        }
    }

    /// Schema 13 (O2): a statue fireball of 2.0.3.0's seed 1000 in 5:0x24 (`route-po-fresh/00001000-win.tfreplay`,
    /// object slot 8, frames 62312-62343), its bytes as the replay's RAM held them. Aimed right and up at Link with the
    /// pair `$68`/`$10`; through the hold ObjQSpeedFrac still reads `$C0` from its shooter, then `$10` (the vertical
    /// axis's, moved last), so the old reading said (3, -3) and then (0.25, -0.25). The real track: still to frame
    /// 62327 (ObjTimer 1), then X 40 → 66 and Y 192 → 188 in the 16 frames to 62343, 1.625 and -0.25 a frame.
    #[test]
    fn a_fireball_holds_then_flies_on_its_own_pair() {
        let mut r = vec![0u8; 0x800];
        (r[OBJ_TYPE + 8], r[OBJ_DIR + 8], r[OBJ_STATE + 8]) = (0x55, 9, 0);
        (r[FIREBALL_QSPEED_X + 8], r[FIREBALL_QSPEED_Y + 8]) = (0x68, 0x10);
        (r[FIREBALL_DIR_X + 8], r[FIREBALL_DIR_Y + 8], r[OBJ_QSPEED + 8]) = (1, 8, 0xC0);
        assert_eq!(velocity(&r, 8), (0.0, 0.0), "made, not yet aimed");
        r[OBJ_STATE + 8] = 0x10;
        for timer in (2..=16).rev() {
            r[OBJ_TIMER + 8] = timer;
            assert_eq!(velocity(&r, 8), (0.0, 0.0), "holding, ObjTimer {timer}");
        }
        for (timer, qspeed) in [(1, 0xC0), (0, 0x10)] {
            (r[OBJ_TIMER + 8], r[OBJ_QSPEED + 8]) = (timer, qspeed);
            assert_eq!(velocity(&r, 8), (1.625, -0.25), "flying, ObjTimer {timer}");
        }
        // Left and down, and a pair with no vertical part: +0.0, never -0.0.
        (r[FIREBALL_DIR_X + 8], r[FIREBALL_DIR_Y + 8], r[FIREBALL_QSPEED_Y + 8]) = (2, 8, 0);
        let (vx, vy) = velocity(&r, 8);
        assert_eq!((vx, vy.to_bits()), (-1.625, 0.0f32.to_bits()));
        r[OBJ_TYPE + 8] = 0x56;
        r[FIREBALL_DIR_Y + 8] = 4;
        r[FIREBALL_QSPEED_Y + 8] = 0x50;
        assert_eq!(velocity(&r, 8), (-1.625, 1.25), "Ganon's and the bosses' $56 alike");
        // The clock does not stop a fireball in flight.
        r[INV_CLOCK] = 1;
        assert_eq!(velocity(&r, 8), (-1.625, 1.25));
    }

    /// Aquamentus's fan (asm:Aquamentus_Shoot@SpreadOutFireballs): while it waits for its next volley every `$55`
    /// fireball drifts its `$478` step on even frames, held or flying; not under the clock, not a `$56`, not once its
    /// timer runs out. On 2.0.3.0's first three games' Aquamentus fights (868 fireball frames, freezes excluded) the
    /// mean miss 16 frames ahead fell from 7.0 px to 2.8 with it.
    #[test]
    fn aquamentus_fans_its_fireballs_out() {
        let mut r = vec![0u8; 0x800];
        (r[OBJ_TYPE + 1], r[OBJ_TIMER + 1]) = (AQUAMENTUS, 0x40);
        (r[OBJ_TYPE + 6], r[OBJ_STATE + 6], r[OBJ_TIMER + 6], r[FIREBALL_FAN + 6]) = (0x55, 0x10, 10, 0xFF);
        (r[FIREBALL_QSPEED_X + 6], r[FIREBALL_DIR_X + 6], r[FIREBALL_DIR_Y + 6]) = (0x70, 2, 8);
        assert_eq!(velocity(&r, 6), (0.0, -0.5), "the upper one, holding");
        r[OBJ_TIMER + 6] = 0;
        assert_eq!(velocity(&r, 6), (-1.75, -0.5), "the upper one, flying left");
        r[FIREBALL_FAN + 6] = 1;
        assert_eq!(velocity(&r, 6), (-1.75, 0.5), "the lower one");
        for (at, value) in [(OBJ_TIMER + 1, 1u8), (INV_CLOCK, 1), (OBJ_METASTATE + 1, 0x10), (OBJ_TYPE + 6, 0x56)] {
            let mut q = r.clone();
            q[at] = value;
            assert_eq!(velocity(&q, 6).1, 0.0, "${at:03X} = {value}");
        }
    }

    /// Schema 13 (O3): a monster flashing from a weapon hit cannot touch Link (asm:Collision_CheckMonsterVsWeaponsAndLink
    /// returns before the touch test), but the Ghini, the Wizzrobes, Ganon, a Peahat in flight, Patra with children
    /// and every shot test their own touch whatever the timer.
    #[test]
    fn a_flashing_monster_cannot_touch_link_but_the_exceptions_can() {
        let flashing = |kind: u8, state: u8| {
            let mut r = room(kind, state);
            r[OBJ_INVINCIBILITY + 1] = 0x10;
            r
        };
        for kind in [0x05u8, 0x17, 0x27, 0x0F, 0x33, 0x3C, 0x0C] {
            assert!(harms_on_touch(&room(kind, 0), 1), "${kind:02X} not flashing");
            assert!(!harms_on_touch(&flashing(kind, 0), 1), "${kind:02X} flashing");
        }
        for kind in [0x21u8, 0x22, 0x23, 0x24, 0x3E] {
            assert!(harms_on_touch(&flashing(kind, 0), 1), "${kind:02X} tests its own touch");
        }
        // A shot (here the blue Wizzrobe's magic, flying) never reads the timer.
        assert!(harms_on_touch(&flashing(0x58, 0x10), 1));
        // An object the weapons cannot touch: the shared pass skips the timer for it.
        let mut r = flashing(0x05, 0);
        r[OBJ_ATTR + 1] = ATTR_UNTOUCHABLE;
        assert!(harms_on_touch(&r, 1));
        // The Peahat: in flight (states 0-4) its own touch test; stopped (5) the shared pass.
        let mut r = flashing(PEAHAT, 0);
        for (state, harms) in [(0u8, true), (2, true), (4, true), (FLYER_DELAY, false)] {
            r[FLYER_STATE + 1] = state;
            assert_eq!(harms_on_touch(&r, 1), harms, "Peahat flight state {state}");
        }
        // Patra: its own touch while a child is left in slots 2-9, the shared pass once none is.
        for kind in PATRA {
            let mut r = flashing(kind, 0);
            assert!(!harms_on_touch(&r, 1), "${kind:02X} without children");
            r[OBJ_TYPE + 9] = 0x26;
            assert!(harms_on_touch(&r, 1), "${kind:02X} with a child in slot 9");
            (r[OBJ_TYPE + 9], r[OBJ_TYPE + 10]) = (0, 0x25);
            assert!(!harms_on_touch(&r, 1), "slot 10 holds no child of Patra's");
        }
    }

    /// A Patra child is tested against Link only while it orbits and once the last child has appeared (Patra's
    /// ObjState); flashing, it takes the shared pass like any monster (asm:Patra_UpdateChild_State1Orbit).
    #[test]
    fn a_patra_child_touches_only_once_every_child_is_out() {
        let mut r = vec![0u8; 0x800];
        (r[OBJ_TYPE + PATRA_SLOT], r[OBJ_TYPE + 4]) = (0x47, 0x25);
        assert!(!harms_on_touch(&r, 4), "waiting to appear");
        r[OBJ_STATE + 4] = 1;
        assert!(!harms_on_touch(&r, 4), "orbiting, the last child not out yet");
        r[OBJ_STATE + PATRA_SLOT] = 1;
        assert!(harms_on_touch(&r, 4));
        r[OBJ_INVINCIBILITY + 4] = 0x10;
        assert!(!harms_on_touch(&r, 4), "flashing");
    }
}

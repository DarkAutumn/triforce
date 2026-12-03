//! When a shooter fires next (the observation's `entity_shooter`, `env::observation::shooter_block`; schema 10 brought
//! it in, round40.md "The Goriya teacher" and "Every shooter"; schema 11, 2.0.2.0, made it a full member with the
//! owner's rule for inputs: docs/observation-2.0.2.0.md). Arithmetic on the current RAM and the frames watched since
//! ([`crate::watch`]): no emulator step, no random byte read. [`throw`] covers:
//!
//! - the Goriyas `$05/$06` ([`goriya`]: the boomerang);
//! - the walking shooters ([`walking`]: Lynels `$01/$02` sword shots, Moblins `$03/$04` arrows, Octoroks `$07-$0A`
//!   rocks): a stand of 32 frames on the shoot timer before each shot;
//! - the Zora `$11` ([`zora`]: one fireball each surfacing), Aquamentus `$3D` ([`aquamentus`]: a volley on its
//!   ObjTimer), Gohma `$33/$34` ([`gohma`]: a fireball every 65 frames) and the red Wizzrobe `$24` ([`red_wizzrobe`]:
//!   one magic shot each appearance): shots on a timer, aimed or along the facing, the same columns.
//!
//! Not covered: the blue Wizzrobe `$23` (its shot frame is the frame counter's, but whether it fires there depends on
//! its own walk over the room's tiles, a random teleport and Link in its 16-pixel row band (`Y AND $F0` equal) or
//! exactly on its column (Link's X its X rounded down to 16): round40.md "Every shooter"; its movement has its own
//! block, [`crate::wizzrobe`]), and the other fireball shooters (Manhandla, Gleeok's heads, Ganon, the statues).
//!
//! The columns read the same for every type: `loaded` (it holds its next shot and can act), `throw_time` (1 − the
//! frames until its timer lets it shoot / [`TIMER_MAX`], at least 0; 0 when not loaded), `will_throw` (the chance it
//! shoots within the next [`HORIZON`] frames, the room as it stands), `may_throw` (the chance every condition of the
//! shot but a random byte holds on the next frame) and `heat` (a rolling shooter's: the chance its random gate would
//! have let it act by now over the frames in a row it could have and did not, [`Gate::survival`]).
//!
//! **The owner's rule (Nov 28): as much as a player could learn, never a hidden random outcome.** A timer the game set
//! by a random byte at a visible event is not read as RAM holds it: the columns are its expectation over the timers
//! the event could have drawn, given the frames since the event and every frame on which it would have acted and
//! did not ([`goriya`]: the catch's `$30/$50/$70`; [`aquamentus`]: the volley's `$70-$7F/$F0-$FF` until its mouth
//! opens). A random gate a shooter rolls each frame is given as the register's chance, never this frame's byte.
//!
//! **The Goriya's rule** (asm:Goriya_Update, asm:Walker_SetInputDirAndTryThrowBoomerang, asm:Shooter_ShootIfWanted,
//! asm:Shooter_ShootLimited): every frame a Goriya that is not waiting for its boomerang (ObjState bit 7) moves
//! (asm:Walker_Move: not while stunned or under the clock; a knockback moves it instead and ends its update), and at
//! each grid point sets "wants to shoot" (`$412`) when the longer axis to the chase target is under `$51` pixels and
//! clears it otherwise. Then it throws when its ObjTimer (`$28`) is 0, it wants to shoot, there is no clock and no
//! stun, a monster slot `$01-$0B` is free and fewer than 4 counted shots fly (`$34C`); a red one (`$06`) besides only
//! on a frame whose `Random,X` is `$23` or `$77` (2 of 256). The test runs every frame (not only on grid points). The
//! NMI counts ObjTimer down before the update reads it (asm:Nmi_Isr), so a timer of 1 now throws on the next frame.
//! The catch sets the timer to `$30`, `$50` or `$70` by the boomerang slot's `Random,X` below `$30`, below `$70`, else
//! (asm:Boomerang_UpdateSlowAndReturn@MonsterCatches): [`CATCH_TIMERS`].
//!
//! **The random gates** ([`Gate`]): `Random,X` is byte `X` of the game's 13-byte register (`$18-$24`, [`crate::rng`]),
//! which shifts one bit a frame along one cycle of 32,767 states; every slot reads the same bit stream (byte `X` is
//! byte 1 eight frames later per slot), so every slot has the same runs. Over the cycle a red Goriya's gate (`$23` or
//! `$77`) passes 256 times, never more than 905 frames apart (904 frames without a pass at most): a red Goriya able to
//! throw on 905 frames in a row has thrown. A red walking shooter's (`$F8` or more) passes 1,024 times, never more than
//! 435 apart. [`Gate::survival`] is the chance a run of frames passes none, the register's phase unknown (every phase
//! alike: a player does not know it): 0 from the longest run plus one on, so `heat` reaches 1 exactly where the game's
//! sequence makes a longer wait impossible.
//!
//! **The walking shooters' rule** (asm:Shooter_RunShootTimer, asm:Shooter_ShootAndSetTimer): the shot is a stand on
//! ObjShootTimer (`$451`). With the timer at 0 and "wants to shoot" set it loads `$30` and the shooter stands; the
//! update counts it down by one a frame (not the NMI) and the shot leaves on the frame it reaches `$10`, 32 frames
//! after the stand began, then it stands 15 frames more (`$0F` to 1; it walks at 0). "Wants to shoot" is set only
//! while it walks (a wanderer's turn at a grid point, asm:Wanderer_MoveAndTurn: toward the chase target in line when
//! its turn rate is at least `Random+1,X`, or perpendicular when its turn timer ran out; a Lynel's Goriya rule at a
//! grid point), so it holds through the stand. A red type (`$02`, `$04`, `$07`, `$08`) starts a stand only on a frame
//! whose `Random,X` is `$F8` or more (8 of 256): a stand starts 33 frames or more before its shot, so no random byte
//! falls inside the horizon and `will_throw` is 1 or 0 for both colours; the stand itself is seen (it stops). The shot
//! is lost when, on its frame, the clock or a stun holds, no slot is free or 4 counted shots fly; a hit (the
//! invincibility timer, counted down on even frames before the update, asm:Obj_DecInvincibilityTimer) puts the timer
//! back to 0.

use crate::chase;
use crate::rng;
use crate::watch::{GoriyaMemory, Memory, Slot, Watch};
use std::sync::LazyLock;

/// asm:ObjType ($34F + slot).
const OBJ_TYPE: usize = 0x34F;
/// asm:ObjX / asm:ObjY ($70 / $84 + slot), asm:ObjDir ($98 + slot): 1 right, 2 left, 4 down, 8 up.
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
const OBJ_DIR: usize = 0x98;
/// asm:ObjGridOffset ($394 + slot): signed pixels from the last grid point.
const OBJ_GRID_OFFSET: usize = 0x394;
/// asm:ObjState ($AC + slot): a Goriya's bit 7 while its boomerang is out.
const OBJ_STATE: usize = 0xAC;
/// asm:ObjTimer ($28 + slot): frames to a Goriya's next throw (counted down in the NMI, before the update).
const OBJ_TIMER: usize = 0x28;
/// asm:ObjMetastate ($405 + slot): 0 normal, else spawning or dying (no update runs).
const OBJ_METASTATE: usize = 0x405;
/// asm:ObjStunTimer ($3D + slot): a long timer, 10-frame units.
const OBJ_STUN: usize = 0x3D;
/// asm:ObjShoveDir ($C0 + slot): bit 7 on a knockback's first frame; asm:ObjShoveDistance ($D3 + slot): pixels left.
const OBJ_SHOVE_DIR: usize = 0xC0;
const OBJ_SHOVE_DISTANCE: usize = 0xD3;
/// asm:InvClock ($66C): nothing moves or throws while it is held.
const INV_CLOCK: usize = 0x66C;
/// asm:MonsterShotCount ($34C): counted shots in flight; asm:Shooter_ShootLimited allows at most 4.
const MONSTER_SHOT_COUNT: usize = 0x34C;
const SHOT_LIMIT: u8 = 4;
/// LongTimerCycle ($26): the long timers tick on the frame that starts with it at 0 (asm:Nmi_Isr@UpdateTimers).
const LONG_TIMER_CYCLE: usize = 0x26;
/// The longest throw timer, set at the catch (`$70`): `throw_time` reads 0 there.
pub const TIMER_MAX: f32 = 112.0;
/// The timers a catch sets, with their chances (asm:Boomerang_UpdateSlowAndReturn@MonsterCatches: the boomerang
/// slot's `Random,X` below `$30`, below `$70`, else).
pub const CATCH_TIMERS: [(u8, f32); 3] = [(0x30, 48.0 / 256.0), (0x50, 64.0 / 256.0), (0x70, 144.0 / 256.0)];
/// The timer the spawn cloud leaves (asm:Obj_AnimateMetastate).
pub const CLOUD_TIMER: u8 = 6;
/// Frames `will_throw` looks ahead: the threat block's horizon, about one decision.
pub const HORIZON: u32 = crate::threat::HORIZON as u32;
/// asm:ObjShootTimer ($451 + slot): a walking shooter's stand, counted down in its update.
const OBJ_SHOOT_TIMER: usize = 0x451;
/// The shoot timer's value on the frame the shot leaves, and its load at the start of the stand.
const SHOT_LEAVES: u8 = 0x10;
const STAND: u8 = 0x30;
/// asm:ObjInvincibilityTimer ($4F0 + slot): counted down on even frames, before the slot's update.
const OBJ_INVINCIBILITY: usize = 0x4F0;
/// asm:FrameCounter ($15): incremented in the NMI before the frame's updates.
const FRAME_COUNTER: usize = 0x15;
/// asm:Gohma_ObjShootTimer ($380 + slot): frames to Gohma's next fireball, counted down in its update.
const GOHMA_SHOOT_TIMER: usize = 0x380;
/// asm:ObjUninitialized ($492 + slot): nonzero until the object's init routine runs.
const OBJ_UNINITIALIZED: usize = 0x492;
/// Object types.
const ZORA: u8 = 0x11;
const AQUAMENTUS: u8 = 0x3D;
const RED_WIZZROBE: u8 = 0x24;
/// Aquamentus draws its mouth open while its ObjTimer is below `$20` (asm:Aquamentus_Draw): the volley's last 32
/// frames are seen.
const AQUAMENTUS_MOUTH: u8 = 0x20;
/// A Zora's states (ObjState, asm:Burrower_Update): 1 mound, 2 surfacing (`$0F` frames), 3 surfaced (starts at
/// `$FF`; the fireball when its update reads `$FD`).
const ZORA_SURFACING_FRAMES: u32 = 0x0F;
const ZORA_SHOOTS_AT: u8 = 0xFD;
/// A red Wizzrobe's ObjState on the frame it shoots (asm:Wizzrobe_Red_State2Solid); `$FF` the frame it took its
/// place (asm:Wizzrobe_Red_State3Appear).
const RED_WIZZROBE_SHOOTS_AT: u8 = 0xB0;

/// A shooter's random gate on a frame it may act.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// None: it acts on the first frame it may (a blue Goriya's throw, asm:Walker_SetInputDirAndTryThrowBoomerang).
    Always,
    /// A red Goriya's throw: `Random,X` `$23` or `$77`.
    RedGoriya,
    /// A red walking shooter's stand: `Random,X` `$F8` or more (asm:Shooter_RunShootTimer).
    RedWalker,
}

/// A gate's runs over the register's cycle.
struct Runs {
    /// `survival[n]`: the share of the cycle's phases from which `n` frames in a row hold no pass.
    survival: Vec<f32>,
}

impl Runs {
    fn of(gate: Gate) -> Runs {
        let mut bytes = rng::natural(rng::LEAD_IN);
        let mut hits = Vec::new();
        for t in 0..rng::PERIOD {
            bytes = rng::step(&bytes);
            if gate.passes(bytes[1]) {
                hits.push(t);
            }
        }
        // The gaps between passes round the cycle; a phase in a gap of g frames before its pass sees n frames free of
        // a pass from g - n of its g phases.
        let gaps: Vec<u32> =
            (0..hits.len()).map(|i| (hits[(i + 1) % hits.len()] + rng::PERIOD - hits[i] - 1) % rng::PERIOD + 1).collect();
        let longest = gaps.iter().copied().max().unwrap_or(rng::PERIOD);
        let survival = (0..=longest)
            .map(|n| (gaps.iter().map(|&g| g.saturating_sub(n) as u64).sum::<u64>() as f64 / rng::PERIOD as f64) as f32)
            .collect();
        Runs { survival }
    }
}

static RED_GORIYA_RUNS: LazyLock<Runs> = LazyLock::new(|| Runs::of(Gate::RedGoriya));
static RED_WALKER_RUNS: LazyLock<Runs> = LazyLock::new(|| Runs::of(Gate::RedWalker));

impl Gate {
    /// The byte passes the gate.
    pub fn passes(self, byte: u8) -> bool {
        match self {
            Gate::Always => true,
            Gate::RedGoriya => byte == 0x23 || byte == 0x77,
            Gate::RedWalker => byte >= 0xF8,
        }
    }

    /// The chance `n` frames in a row on which the shooter may act hold no pass, the register's phase unknown (its
    /// cycle's phases alike): 1 at 0, 0 from the longest run plus one.
    pub fn survival(self, n: u32) -> f32 {
        let runs = match self {
            Gate::Always => return if n == 0 { 1.0 } else { 0.0 },
            Gate::RedGoriya => &*RED_GORIYA_RUNS,
            Gate::RedWalker => &*RED_WALKER_RUNS,
        };
        runs.survival.get(n as usize).copied().unwrap_or(0.0)
    }

    /// The chance the gate passes on the next frame the shooter may act after `n` in a row that held none.
    pub fn hazard(self, n: u32) -> f32 {
        let now = self.survival(n);
        if now <= 0.0 { 1.0 } else { 1.0 - self.survival(n + 1) / now }
    }

    /// The longest run of frames without a pass the register's cycle holds.
    pub fn longest(self) -> u32 {
        (0..).find(|&n| self.survival(n + 1) == 0.0).unwrap()
    }
}

/// A Goriya's gate by its type.
pub fn goriya_gate(obj_type: u8) -> Gate {
    if obj_type == 0x06 { Gate::RedGoriya } else { Gate::Always }
}

/// A shooter's next shot ([`throw`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Throw {
    /// It holds its next shot and can act (each type's reading in its function): a Goriya live, not waiting for its
    /// boomerang, not stunned, no clock.
    pub loaded: bool,
    /// Its shot timer as it runs down: 1 − the frames until the timer lets it shoot / [`TIMER_MAX`] (a Goriya's
    /// ObjTimer), at least 0; 0 when not `loaded`. A timer a random byte drew at a visible event: its expectation.
    pub throw_time: f32,
    /// The chance it shoots within the next [`HORIZON`] frames, the room as it stands (the chase target where it is,
    /// no other monster moving): 1 or 0 where the game's rule holds no random byte in the horizon, a red Goriya's by
    /// its gate's [`Gate::hazard`] on the frames the rest of the rule lets it.
    pub will_throw: f32,
    /// The chance every condition of the shot but a red Goriya's random byte holds on the next frame: 1 or 0 but for
    /// a Goriya whose timer is still in doubt.
    pub may_throw: f32,
    /// A rolling shooter's heat: 1 − [`Gate::survival`] of the frames in a row it could have acted (a red Goriya:
    /// thrown; a red walking shooter: started its stand) and did not; 0 for any other.
    pub heat: f32,
}

/// The shot of the object in RAM `slot` by its type (`None` for an object no rule covers: the module docstring), with
/// `watch` the frames watched ([`crate::watch::Watch`]: the slot's memory, one about another type or none reading as
/// just begun, and the chase target its belief favours).
pub fn throw(ram: &[u8], slot: usize, watch: &Watch) -> Option<Throw> {
    let obj_type = ram[OBJ_TYPE + slot];
    let s = watch.slot(slot);
    let s = if s.kind == obj_type { s } else { Slot::default() };
    match obj_type {
        0x05 | 0x06 => goriya(ram, slot, &s, watch.chase_target(ram).0),
        0x01..=0x04 | 0x07..=0x0A => walking(ram, slot, &s.memory),
        ZORA => zora(ram, slot),
        AQUAMENTUS => aquamentus(ram, slot, &s.memory),
        0x33 | 0x34 => gohma(ram, slot),
        RED_WIZZROBE => red_wizzrobe(ram, slot),
        _ => None,
    }
}

/// A monster slot `$01-$0B` is free (asm:Obj_FindEmptyMonsterSlot) and, for a counted shot (type `$53` or more but
/// a fireball, asm:Shooter_ShootLimited), fewer than 4 counted shots fly; as they stand.
pub(crate) fn room_for_shot(ram: &[u8], counted: bool) -> bool {
    (1..=0x0B).any(|s| ram[OBJ_TYPE + s] == 0) && (!counted || ram[MONSTER_SHOT_COUNT] < SHOT_LIMIT)
}

/// `throw_time` for a shot the timer allows `frames` from now.
fn time_left(frames: u32) -> f32 {
    (1.0 - frames as f32 / TIMER_MAX).max(0.0)
}

fn flag(b: bool) -> f32 {
    if b { 1.0 } else { 0.0 }
}

/// A shot that comes on frame `at` (`None`: none to come) for sure if the room has space then ([`room_for_shot`] as it
/// stands); `throw_time` counts to it while `loaded`.
fn timed(loaded: bool, at: Option<u32>, room: bool) -> Throw {
    let throw_time = match (loaded, at) {
        (true, Some(at)) => time_left(at),
        _ => 0.0,
    };
    let within = at.is_some_and(|at| (1..=HORIZON).contains(&at)) && room;
    Throw { loaded, throw_time, will_throw: flag(within), may_throw: flag(room && at == Some(1)), heat: 0.0 }
}

/// Frames until a long timer holding `value` reads 0 at the update (0: it does now).
fn long_timer_frames(ram: &[u8], value: u8) -> u32 {
    if value == 0 {
        return 0;
    }
    (ram[LONG_TIMER_CYCLE] as u32).min(9) + 1 + 10 * (value as u32 - 1)
}

/// Where a kept knockback ends, its pixels walked as asm:Shove_MovePixels moves them (4 a frame; the grid offset moved
/// with each and set to 0 at a multiple of 16; walls and room bounds, which end it sooner, not walked): the corner
/// and whether the grid offset is 0 there.
fn shove_end_point(ram: &[u8], slot: usize) -> (u8, u8, bool) {
    let dir = ram[OBJ_SHOVE_DIR + slot] & 0x0F;
    let step: u8 = if dir & 0x05 != 0 { 1 } else { 0xFF };
    let (mut x, mut y) = (ram[OBJ_X + slot], ram[OBJ_Y + slot]);
    let mut offset = ram[OBJ_GRID_OFFSET + slot];
    for _ in 0..(ram[OBJ_SHOVE_DISTANCE + slot] as u32).div_ceil(4) * 4 {
        offset = offset.wrapping_add(step);
        if offset & 0x0F == 0 {
            offset = 0;
        }
        if dir & 0x03 != 0 {
            x = x.wrapping_add(step);
        } else {
            y = y.wrapping_add(step);
        }
    }
    (x, y, offset == 0)
}

/// The throw of the Goriya in RAM `slot` (`None` for any other object), with `memory` its watch
/// ([`crate::watch::GoriyaMemory`]; any other reads as a catch this frame; [`crate::watch::Slot::wish`] its "wants to
/// shoot" as its decisions show it) and `target` the chase target the watch's belief favours. Its ObjTimer is not read
/// but in its spawn cloud (the cloud's steps are seen and fixed): from the frames since its catch (or since the cloud
/// ended, the timer then 6), each timer the catch could have drawn ([`CATCH_TIMERS`]) is weighed by its chance and by
/// the chance of what was seen since: a blue one throws on the first frame it may, so a timer under which it would have
/// thrown already is ruled out; a red one passed its gate on none of the frames it could have thrown under that timer
/// ([`Gate::survival`] of each run). The columns are their expectation over the timers so weighed ([`goriya_rule`]
/// under each), and `heat` (a red one) is 1 − [`Gate::survival`] of the current run. Were every timer ruled out (the
/// watch missed the event), the timer reads as run out.
pub fn goriya(ram: &[u8], slot: usize, memory: &Slot, target: (u8, u8)) -> Option<Throw> {
    let obj_type = ram[OBJ_TYPE + slot];
    if !matches!(obj_type, 0x05 | 0x06) {
        return None;
    }
    let metastate = ram[OBJ_METASTATE + slot];
    let waiting = ram[OBJ_STATE + slot] & 0x80 != 0;
    if metastate != 0 || waiting || ram[INV_CLOCK] != 0 {
        return goriya_rule(ram, slot, ram[OBJ_TIMER + slot], 0, target, memory.wish);
    }
    let gate = goriya_gate(obj_type);
    let mut out = Throw::default();
    let (weighed, n) = timers(obj_type, &memory.memory);
    for &(timer, run, w) in &weighed[..n] {
        let t = goriya_rule(ram, slot, timer, run, target, memory.wish)?;
        out.loaded = t.loaded;
        out.throw_time += w * t.throw_time;
        out.will_throw += w * t.will_throw;
        out.may_throw += w * t.may_throw;
        if gate != Gate::Always {
            out.heat += w * (1.0 - gate.survival(run));
        }
    }
    // The weights sum to 1 up to rounding: keep the expectations inside [0, 1].
    for v in [&mut out.throw_time, &mut out.will_throw, &mut out.may_throw, &mut out.heat] {
        *v = v.clamp(0.0, 1.0);
    }
    Some(out)
}

/// The timers a live Goriya of `obj_type` may hold now, as [`goriya`] weighs them from `memory`: the first `n` of
/// (ObjTimer now, the frames in a row it could have thrown under it, its weight; the weights sum to 1).
fn timers(obj_type: u8, memory: &Memory) -> ([(u8, u32, f32); 3], usize) {
    let m = match memory {
        Memory::Goriya(g) => *g,
        _ => GoriyaMemory::default(),
    };
    let gate = goriya_gate(obj_type);
    let mut weighed = [(0u8, 0u32, 0f32); 3];
    let mut n = 0;
    for (k, &(timer, chance)) in m.hypotheses().iter().enumerate() {
        let w = chance * m.survived[k] * gate.survival(m.run[k]);
        if w > 0.0 {
            weighed[n] = ((timer as u32).saturating_sub(m.since) as u8, m.run[k], w);
            n += 1;
        }
    }
    let total: f32 = weighed[..n].iter().map(|h| h.2).sum();
    if total <= 0.0 {
        weighed[0] = (0, m.run.iter().copied().max().unwrap_or(0), 1.0);
        return (weighed, 1);
    }
    weighed[..n].iter_mut().for_each(|h| h.2 /= total);
    (weighed, n)
}

/// The frames until the ObjTimer of the Goriya in RAM `slot` reads 0, as a player knows it (`memory`: [`goriya`]'s
/// weighing of the catch's timers): their expectation; in its spawn cloud or waiting for its boomerang the timer as
/// RAM holds it (the cloud's is seen; the catch, not yet come, sets the next). For `crate::threat::lane`.
pub fn goriya_timer(ram: &[u8], slot: usize, memory: &Memory) -> f32 {
    let obj_type = ram[OBJ_TYPE + slot];
    if ram[OBJ_METASTATE + slot] != 0 || ram[OBJ_STATE + slot] & 0x80 != 0 {
        return ram[OBJ_TIMER + slot] as f32;
    }
    let (weighed, n) = timers(obj_type, memory);
    weighed[..n].iter().map(|&(timer, _, w)| w * timer as f32).sum()
}

/// The Goriya rule with ObjTimer `timer`, for a red one `run` frames in a row it could have thrown and did not, the
/// chase target `target` and the chance `wish` its "wants to shoot" is set now: its throw (the expectation over the
/// wish). The frames walked, `t` = 1 the next frame:
/// - the first frame its update can reach the throw: after the stun ([`long_timer_frames`]) and after a knockback
///   the game keeps (its first frame, then 4 pixels a frame, then the frame that ends it; a wall ending it sooner is
///   not walked). A knockback across the Goriya's facing axis off a grid point is dropped on its first frame
///   (asm:Shove_Update), and that frame's update goes on to the throw;
/// - "wants to shoot": `wish` until the frame it reaches its next grid point ([`chase::next_grid_point`], delayed by
///   the stun and a dropped knockback's frame), from then the Goriya rule there ([`chase::goriya_facing`]) against
///   `target`; a kept knockback keeps the flag unless it ends on a grid point, where the frame that ends it decides
///   again ([`shove_end_point`]);
/// - ObjTimer `T` reads 0 from frame `T` on;
/// - a free monster slot and the shot count as they stand (a shot that ends within the frames, freeing the room for a
///   throw, is not foreseen);
/// - in its spawn cloud (ObjMetastate 1-3) the cloud's frames instead: it decides on its spawn square the frame after
///   the cloud ends and may throw from the sixth (asm:Obj_AnimateMetastate leaves the timer at 6).
///
/// A red one's chance on each frame the rest lets it is its gate's [`Gate::hazard`] of the run so far (`run`, then
/// the frames in a row the rule lets it). The test that skips the wait for the boomerang when the next slot holds an
/// Armos (asm:Goriya_Update) is not modelled: no room holds both.
pub fn goriya_rule(ram: &[u8], slot: usize, timer: u8, run: u32, target: (u8, u8), wish: f32) -> Option<Throw> {
    let with = |wants: bool| goriya_rule_wanting(ram, slot, timer, run, target, wants);
    if wish >= 1.0 {
        return with(true);
    }
    let unset = with(false)?;
    if wish <= 0.0 {
        return Some(unset);
    }
    let set = with(true)?;
    let blend = |a: f32, b: f32| wish * a + (1.0 - wish) * b;
    Some(Throw {
        will_throw: blend(set.will_throw, unset.will_throw),
        may_throw: blend(set.may_throw, unset.may_throw),
        ..unset
    })
}

/// [`goriya_rule`] with "wants to shoot" `wants` now.
fn goriya_rule_wanting(
    ram: &[u8],
    slot: usize,
    timer: u8,
    run: u32,
    target: (u8, u8),
    wants: bool,
) -> Option<Throw> {
    let obj_type = ram[OBJ_TYPE + slot];
    if !matches!(obj_type, 0x05 | 0x06) {
        return None;
    }
    let waiting = ram[OBJ_STATE + slot] & 0x80 != 0;
    let metastate = ram[OBJ_METASTATE + slot];
    let spawning = (1..=3).contains(&metastate);
    let clock = ram[INV_CLOCK] != 0;
    let stun = ram[OBJ_STUN + slot];
    let loaded = metastate == 0 && !waiting && stun == 0 && !clock;
    let throw_time = if loaded { (1.0 - timer as f32 / TIMER_MAX).max(0.0) } else { 0.0 };
    if !(metastate == 0 || spawning) || waiting || clock {
        return Some(Throw { loaded, throw_time, ..Throw::default() });
    }
    let room = room_for_shot(ram, true);
    let (tx, ty) = target;
    // From frame `free` its update can reach the throw, from `fired` its ObjTimer reads 0; "wants to shoot" is
    // `wants_now` until frame `decided.0`, `decided.1` from then.
    let (free, fired, wants_now, decided) = if spawning {
        // The spawn cloud (asm:Obj_AnimateMetastate): each of its three steps ends on the frame ObjTimer reads 0 and
        // loads 6. The frame the last one ends it is live with timer 6, its update first runs the frame after, on its
        // spawn square (a grid point: the Goriya rule decides there), and its timer reads 0 six frames after the end.
        let live = timer as u32 + 6 * (3 - metastate as u32);
        let (x, y) = (ram[OBJ_X + slot], ram[OBJ_Y + slot]);
        (live + 1, live + 6, false, Some((live + 1, chase::goriya_facing(tx, ty, x, y).is_some())))
    } else {
        let stun_end = long_timer_frames(ram, stun).max(1);
        let shove = ram[OBJ_SHOVE_DIR + slot];
        let across = if ram[OBJ_DIR + slot] < 3 { shove & 0x0C != 0 } else { shove & 0x03 != 0 };
        let dropped = shove & 0x80 != 0 && across && ram[OBJ_GRID_OFFSET + slot] != 0;
        let shoved = shove != 0 && !dropped;
        let shove_end = if shoved {
            u32::from(shove & 0x80 != 0) + (ram[OBJ_SHOVE_DISTANCE + slot] as u32).div_ceil(4) + 1
        } else {
            1
        };
        // The end of a kept knockback on a grid point decides again, else its next grid point counted from the first
        // frame it walks again (a dropped knockback's frame moves nothing).
        let decided = if shoved {
            let (x, y, on_grid) = shove_end_point(ram, slot);
            on_grid.then(|| (shove_end, chase::goriya_facing(tx, ty, x, y).is_some()))
        } else {
            chase::next_grid_point(ram, slot).map(|p| {
                (p.frames + stun_end - 1 + u32::from(dropped), chase::goriya_facing(tx, ty, p.x, p.y).is_some())
            })
        };
        (stun_end.max(shove_end), timer as u32, wants, decided)
    };
    let qualifies = |t: u32| {
        let wants = match decided {
            Some((at, wants)) if t >= at => wants,
            _ => wants_now,
        };
        room && t >= free && t >= fired && wants
    };
    let gate = goriya_gate(obj_type);
    let (mut miss, mut run) = (1.0f32, run);
    for t in 1..=HORIZON {
        if qualifies(t) {
            miss *= 1.0 - gate.hazard(run);
            run += 1;
        } else {
            run = 0;
        }
    }
    Some(Throw { loaded, throw_time, will_throw: 1.0 - miss, may_throw: flag(qualifies(1)), heat: 0.0 })
}

/// The walking shooters' shot (Lynels `$01/$02`, Moblins `$03/$04`, Octoroks `$07-$0A`; the module docstring), from
/// ObjShootTimer `T`:
/// - `loaded`: live (ObjMetastate 0), not stunned, no clock;
/// - the frames until the timer lets it shoot: `T − $10` in its stand (`T` above `$10`), 33 at 0 (a stand starting
///   next frame), `T + 33` on its shot's frame and the 15 frames standing after it (`T` from `$10` to 1);
/// - `will_throw`: 1 when its stand releases the shot within the horizon (`T` from `$11` to `$10` + [`HORIZON`]), no
///   clock, the stun reads 0, the room has space as it stands, and its invincibility timer reads 0 at the next frame's
///   update (a hit after this frame's update cancels the stand on the next). "Wants to shoot" is not read: a stand
///   starts only with it set and nothing clears it before the shot (its q-speed is 0 in the stand, so it makes no
///   grid-point decision), so a stand seen is a wish seen;
/// - `heat` (a red one, [`crate::watch::RED_WALKERS`]): 1 − [`Gate::RedWalker`]'s survival of the frames in a row it
///   could have started its stand (timer 0, the wish set, no invincibility) and did not (`memory`'s run).
pub fn walking(ram: &[u8], slot: usize, memory: &Memory) -> Option<Throw> {
    if !matches!(ram[OBJ_TYPE + slot], 0x01..=0x04 | 0x07..=0x0A) {
        return None;
    }
    let live = ram[OBJ_METASTATE + slot] == 0;
    let clock = ram[INV_CLOCK] != 0;
    let stun = ram[OBJ_STUN + slot];
    let timer = ram[OBJ_SHOOT_TIMER + slot];
    let loaded = live && stun == 0 && !clock;
    let wait = match timer {
        0 => 1 + (STAND - SHOT_LEAVES) as u32,
        t if t > SHOT_LEAVES => (t - SHOT_LEAVES) as u32,
        t => t as u32 + 1 + (STAND - SHOT_LEAVES) as u32,
    };
    let inv = ram[OBJ_INVINCIBILITY + slot];
    let next_even = ram[FRAME_COUNTER].wrapping_add(1) & 1 == 0;
    let hit = inv > u8::from(next_even);
    let at = (timer > SHOT_LEAVES).then(|| (timer - SHOT_LEAVES) as u32).filter(|&at| {
        live && !clock && !hit && long_timer_frames(ram, stun) <= at
    });
    let mut t = timed(loaded, at, room_for_shot(ram, true));
    t.throw_time = if loaded { time_left(wait) } else { 0.0 };
    if let Memory::Roller { run } = memory {
        t.heat = 1.0 - Gate::RedWalker.survival(*run);
    }
    Some(t)
}

/// The Zora's fireball (asm:Zora_Update, asm:Burrower_Update, asm:Fireball_Shoot): one each surfacing, on the frame its
/// update reads ObjTimer `$FD` in state 3, two frames into it (the NMI counts the timer down first; a state ends on the
/// frame its update reads 0). From state 1 (the mound) it comes `max(T, 1) + $0F + 2` frames on, from state 2
/// `max(T, 1) + 2`, in state 3 `T − $FD`. `loaded` while it is to come and there is no clock (its update returns at
/// once then); no hit or stun holds it; a fireball needs only a free slot (not counted). Every timer is the fixed
/// length of a state the Zora is seen entering (asm:Burrower_StateTimes): nothing drawn at random.
pub fn zora(ram: &[u8], slot: usize) -> Option<Throw> {
    if ram[OBJ_TYPE + slot] != ZORA {
        return None;
    }
    let timer = ram[OBJ_TIMER + slot];
    let zero = (timer as u32).max(1);
    let at = match ram[OBJ_STATE + slot] {
        1 => Some(zero + ZORA_SURFACING_FRAMES + 2),
        2 => Some(zero + 2),
        3 if timer > ZORA_SHOOTS_AT => Some((timer - ZORA_SHOOTS_AT) as u32),
        _ => None,
    }
    .filter(|_| ram[OBJ_METASTATE + slot] == 0 && ram[INV_CLOCK] == 0);
    Some(timed(at.is_some(), at, room_for_shot(ram, false)))
}

/// Aquamentus's volley (asm:Aquamentus_Shoot): three fireballs on the frame its update reads ObjTimer 0 (`max(T, 1)`
/// frames on), unless the clock holds; each takes a free slot (not counted), so one free slot is enough for a shot.
/// In its spawn cloud (ObjMetastate 1-3) the cloud's frames, as a Goriya's: the volley comes six frames after the cloud
/// ends. The volley reloads the timer with `Random,X OR $70` (`$70-$7F` or `$F0-$FF`, 32 alike), hidden until the
/// mouth opens (below `$20`, asm:Aquamentus_Draw): `will_throw` and `may_throw` are within those 32 seen frames and
/// read as RAM holds them; `throw_time` (`1 − T / 112`) reads the timer from the cloud's end (6) or with the mouth
/// open, else its expectation over the reloads still possible after `memory`'s frames since the volley.
pub fn aquamentus(ram: &[u8], slot: usize, memory: &Memory) -> Option<Throw> {
    if ram[OBJ_TYPE + slot] != AQUAMENTUS {
        return None;
    }
    let metastate = ram[OBJ_METASTATE + slot];
    let timer = ram[OBJ_TIMER + slot];
    let clock = ram[INV_CLOCK] != 0;
    let loaded = metastate == 0 && !clock;
    let at = match metastate {
        0 => Some((timer as u32).max(1)),
        1..=3 => Some(timer as u32 + 6 * (3 - metastate as u32) + 6),
        _ => None,
    }
    .filter(|_| !clock);
    let mut t = timed(loaded, at, room_for_shot(ram, false));
    let (since, cloud) = match memory {
        Memory::Aquamentus { since, cloud } => (*since, *cloud),
        _ => (0, false),
    };
    t.throw_time = if !loaded {
        0.0
    } else if cloud || timer < AQUAMENTUS_MOUTH {
        time_left(timer as u32)
    } else {
        let (mut sum, mut n) = (0f32, 0u32);
        for reload in (0x70..=0x7Fu32).chain(0xF0..=0xFF) {
            if let Some(l) = reload.checked_sub(since).filter(|&l| l >= AQUAMENTUS_MOUTH as u32) {
                (sum, n) = (sum + time_left(l), n + 1);
            }
        }
        if n == 0 { time_left(AQUAMENTUS_MOUTH as u32) } else { sum / n as f32 }
    };
    Some(t)
}

/// Gohma's fireball (asm:Gohma_Update@ShootAnimateCollide): its own shoot timer (`$380`) counted down in its update,
/// the fireball on the frame it reaches 0 (`S` frames on; 256 from 0) and reloaded with `$41`. No clock or stun test:
/// `loaded` while live; a fireball needs only a free slot. Before its init has run (ObjUninitialized, metastate 1 on
/// entering its room) the init sets the timer to 1 (asm:Gohma_Init) and the first fireball comes the frame after: 2
/// frames on, read as loaded. A fixed 65-frame beat from its room's entry: a player learns it.
pub fn gohma(ram: &[u8], slot: usize) -> Option<Throw> {
    if !matches!(ram[OBJ_TYPE + slot], 0x33 | 0x34) {
        return None;
    }
    if ram[OBJ_UNINITIALIZED + slot] != 0 {
        return Some(timed(true, Some(2), room_for_shot(ram, false)));
    }
    let live = ram[OBJ_METASTATE + slot] == 0;
    let timer = ram[GOHMA_SHOOT_TIMER + slot];
    let at = live.then_some(if timer == 0 { 256 } else { timer as u32 });
    Some(timed(live, at, room_for_shot(ram, false)))
}

/// The red Wizzrobe's magic shot (asm:Wizzrobe_Red_Update): its update counts ObjState down by one and shoots on the
/// frame it reads `$B0`, the 16th solid frame, once a cycle; `loaded` from the frame it takes its place (`$FF`) to the
/// shot (ObjState above `$B0`), no clock (its update does nothing then); the shot is counted (`$59`). The cycle is
/// fixed from its appearance, which is seen.
pub fn red_wizzrobe(ram: &[u8], slot: usize) -> Option<Throw> {
    if ram[OBJ_TYPE + slot] != RED_WIZZROBE {
        return None;
    }
    let state = ram[OBJ_STATE + slot];
    let loaded = ram[OBJ_METASTATE + slot] == 0 && ram[INV_CLOCK] == 0 && state > RED_WIZZROBE_SHOOTS_AT;
    let at = loaded.then(|| (state - RED_WIZZROBE_SHOOTS_AT) as u32);
    Some(timed(loaded, at, room_for_shot(ram, true)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const OBJ_INPUT_DIR: usize = 0x3F8;
    const OBJ_QSPEED: usize = 0x3BC;
    /// asm:Shooter_ObjWantsToShoot ($412 + slot): the rule's own input in these tests (the watch never reads it).
    const OBJ_WANTS_TO_SHOOT: usize = 0x412;

    /// A loaded Goriya of `obj_type` in slot 1, 8 pixels past a grid point walking right at q-speed $20, wanting to
    /// shoot, Link (the chase target) 32 pixels right of it on its row; slot 2 free, no shot flying.
    fn room(obj_type: u8) -> Vec<u8> {
        let mut r = vec![0u8; 0x800];
        (r[crate::watch::GAME_MODE], r[crate::watch::IS_UPDATING_MODE]) = (5, 1);
        r[OBJ_TYPE + 1] = obj_type;
        (r[OBJ_X + 1], r[OBJ_Y + 1]) = (0x40, 0x8D);
        r[OBJ_INPUT_DIR + 1] = 1;
        r[OBJ_QSPEED + 1] = 0x20;
        r[OBJ_GRID_OFFSET + 1] = 8;
        r[OBJ_WANTS_TO_SHOOT + 1] = 1;
        (r[OBJ_X], r[OBJ_Y]) = (0x60, 0x8D);
        (r[chase::CHASE_X], r[chase::CHASE_Y]) = (0x60, 0x8D);
        r
    }

    /// The Goriya rule with the timer, the chase target and the wish as RAM holds them and no run behind it.
    fn rule(r: &[u8], slot: usize) -> Option<Throw> {
        goriya_rule(r, slot, r[OBJ_TIMER + slot], 0, target(r), f32::from(r[OBJ_WANTS_TO_SHOOT + slot] != 0))
    }

    fn target(r: &[u8]) -> (u8, u8) {
        (r[chase::CHASE_X], r[chase::CHASE_Y])
    }

    fn red_within(frames: u32) -> f32 {
        1.0 - (0..frames).map(|n| 1.0 - Gate::RedGoriya.hazard(n)).product::<f32>()
    }

    #[test]
    fn the_registers_runs_bound_every_gate() {
        // Every slot reads the same bit stream: a red Goriya's gate leaves at most 904 frames without a pass, a red
        // walking shooter's 434; their first frame's chance is the byte's (2 or 8 of 256 values, of the cycle's 32,767).
        assert_eq!((Gate::RedGoriya.longest(), Gate::RedWalker.longest()), (904, 434));
        assert_eq!(Gate::RedGoriya.survival(0), 1.0);
        assert!((Gate::RedGoriya.hazard(0) - 256.0 / 32767.0).abs() < 1e-6);
        assert!((Gate::RedWalker.hazard(0) - 1024.0 / 32767.0).abs() < 1e-6);
        assert!(Gate::RedGoriya.survival(904) > 0.0 && Gate::RedGoriya.survival(905) == 0.0);
        assert_eq!(Gate::RedGoriya.hazard(904), 1.0);
        assert_eq!((Gate::Always.survival(0), Gate::Always.survival(1), Gate::Always.hazard(0)), (1.0, 0.0, 1.0));
        // Survival only falls.
        assert!((0..905).all(|n| Gate::RedGoriya.survival(n + 1) <= Gate::RedGoriya.survival(n)));
    }

    #[test]
    fn a_blue_goriya_throws_when_its_timer_runs_out() {
        let mut r = room(0x05);
        r[OBJ_TIMER + 1] = 0;
        let t = rule(&r, 1).unwrap();
        assert_eq!((t.loaded, t.throw_time, t.will_throw, t.may_throw), (true, 1.0, 1.0, 1.0));
        // The NMI counts the timer down before the update reads it: 1 throws on the next frame, 2 the one after.
        r[OBJ_TIMER + 1] = 1;
        assert_eq!(rule(&r, 1).unwrap().may_throw, 1.0);
        r[OBJ_TIMER + 1] = 2;
        let t = rule(&r, 1).unwrap();
        assert!(t.may_throw == 0.0 && t.will_throw == 1.0);
        // Beyond the horizon: loaded, not throwing yet.
        r[OBJ_TIMER + 1] = 0x30;
        let t = rule(&r, 1).unwrap();
        assert_eq!((t.loaded, t.will_throw, t.may_throw), (true, 0.0, 0.0));
        assert!((t.throw_time - (1.0 - 48.0 / 112.0)).abs() < 1e-6);
    }

    #[test]
    fn without_the_wish_it_throws_only_after_a_grid_point_with_the_target_in_range() {
        let mut r = room(0x05);
        r[OBJ_WANTS_TO_SHOOT + 1] = 0;
        r[OBJ_GRID_OFFSET + 1] = 4;
        // 12 pixels to its grid point at half a pixel a frame: past the horizon, so no throw yet.
        assert_eq!(rule(&r, 1).unwrap().will_throw, 0.0);
        // 8 pixels (16 frames): it decides there on the horizon's last frame, Link 32 px off on its row: a throw.
        r[OBJ_GRID_OFFSET + 1] = 8;
        assert_eq!(rule(&r, 1).unwrap().will_throw, 1.0);
        // 2 pixels away: it decides there on frame 4 with Link 30 px off on its row, and throws.
        r[OBJ_GRID_OFFSET + 1] = 14;
        let t = rule(&r, 1).unwrap();
        assert_eq!((t.will_throw, t.may_throw), (1.0, 0.0));
        // With Link out of range ($51 px or more on the longer axis) the grid point clears the wish.
        r[OBJ_WANTS_TO_SHOOT + 1] = 1;
        (r[chase::CHASE_X], r[OBJ_X]) = (0xA0, 0xA0);
        let t = rule(&r, 1).unwrap();
        assert!(t.may_throw == 1.0 && t.will_throw == 1.0, "the wish holds until the grid point");
        r[OBJ_GRID_OFFSET + 1] = 15;
        r[0x3A8 + 1] = 0xF0;                                // the next frame's move carries onto the grid point
        assert_eq!(rule(&r, 1).unwrap().may_throw, 0.0);
    }

    #[test]
    fn a_red_goriya_throws_by_its_gates_chance_and_none_throws_waiting_stunned_or_crowded() {
        let mut r = room(0x06);
        let t = rule(&r, 1).unwrap();
        assert!(t.may_throw == 1.0 && (t.will_throw - red_within(HORIZON)).abs() < 1e-6, "{}", t.will_throw);
        // After a long run the register's own chance rises: 890 frames on, the 905th is a sure throw.
        let late = goriya_rule(&r, 1, 0, 890, target(&r), 1.0).unwrap();
        assert_eq!(late.will_throw, 1.0);
        r[OBJ_TIMER + 1] = 10;
        assert!((rule(&r, 1).unwrap().will_throw - red_within(HORIZON - 9)).abs() < 1e-6);
        r[OBJ_TIMER + 1] = 0;
        r[OBJ_STATE + 1] = 0x80;
        assert_eq!(rule(&r, 1).unwrap(), Throw::default());
        r[OBJ_STATE + 1] = 0;
        r[OBJ_STUN + 1] = 0x10;
        let t = rule(&r, 1).unwrap();
        assert_eq!((t.loaded, t.will_throw, t.may_throw), (false, 0.0, 0.0));
        r[OBJ_STUN + 1] = 1;
        r[LONG_TIMER_CYCLE] = 3;                            // the stun reads 0 on the 4th frame
        let t = rule(&r, 1).unwrap();
        assert!(t.may_throw == 0.0 && (t.will_throw - red_within(HORIZON - 3)).abs() < 1e-6);
        r[OBJ_STUN + 1] = 0;
        r[MONSTER_SHOT_COUNT] = 4;
        assert_eq!(rule(&r, 1).unwrap().will_throw, 0.0);
        r[MONSTER_SHOT_COUNT] = 0;
        for s in 2..=0x0B {
            r[OBJ_TYPE + s] = 0x06;
        }
        assert_eq!(rule(&r, 1).unwrap().will_throw, 0.0);
        assert!(rule(&r, 0).is_none() && rule(&room(0x01), 1).is_none());
    }

    #[test]
    fn a_knockback_across_its_axis_off_the_grid_is_dropped_and_one_ending_on_a_grid_point_decides_again() {
        let mut r = room(0x05);
        r[OBJ_DIR + 1] = 1;
        // A hit from above: shoved down on its first frame 8 px past its grid point walking right. The game drops the
        // shove (asm:Shove_Update) and the same update throws.
        (r[OBJ_SHOVE_DIR + 1], r[OBJ_SHOVE_DISTANCE + 1]) = (0x84, 0x40);
        let t = rule(&r, 1).unwrap();
        assert!(t.may_throw == 1.0 && t.will_throw == 1.0);
        // Along its axis it is kept: 1 + 16 + 1 frames, past the horizon; across it on a grid point too.
        r[OBJ_SHOVE_DIR + 1] = 0x82;
        assert_eq!((rule(&r, 1).unwrap().may_throw, rule(&r, 1).unwrap().will_throw), (0.0, 0.0));
        (r[OBJ_SHOVE_DIR + 1], r[OBJ_GRID_OFFSET + 1]) = (0x84, 0);
        assert_eq!(rule(&r, 1).unwrap().may_throw, 0.0);
        // 8 px left from 8 px past the grid point ends on it, on frame 3, and decides there: Link 40 px off, a throw.
        (r[OBJ_SHOVE_DIR + 1], r[OBJ_SHOVE_DISTANCE + 1], r[OBJ_GRID_OFFSET + 1]) = (0x02, 8, 8);
        let t = rule(&r, 1).unwrap();
        assert_eq!((t.may_throw, t.will_throw), (0.0, 1.0));
        // Link $51 px or more away there: the grid point clears the wish.
        (r[OBJ_X], r[chase::CHASE_X]) = (0xA0, 0xA0);
        assert_eq!(rule(&r, 1).unwrap().will_throw, 0.0);
        // Ending 4 px off the grid it keeps the wish and throws once the shove is over.
        r[OBJ_SHOVE_DISTANCE + 1] = 4;
        assert_eq!(rule(&r, 1).unwrap().will_throw, 1.0);
    }

    #[test]
    fn a_goriya_in_its_spawn_cloud_throws_six_frames_after_it_ends() {
        let mut r = room(0x05);
        (r[OBJ_METASTATE + 1], r[OBJ_TIMER + 1], r[OBJ_WANTS_TO_SHOOT + 1]) = (3, 1, 0);
        // The cloud ends next frame, the timer then at 6: it decides on its square and throws on frame 7.
        let t = goriya(&r, 1, &Slot::default(), target(&r)).unwrap();
        assert_eq!((t.loaded, t.throw_time, t.may_throw, t.will_throw), (false, 0.0, 0.0, 1.0));
        // Its second step with 4 frames left: live on frame 10, the throw on 16, the horizon's last; 5 left: past it.
        (r[OBJ_METASTATE + 1], r[OBJ_TIMER + 1]) = (2, 4);
        assert_eq!(rule(&r, 1).unwrap().will_throw, 1.0);
        r[OBJ_TIMER + 1] = 5;
        assert_eq!(rule(&r, 1).unwrap().will_throw, 0.0);
        // Link out of the Goriya rule's reach of its square: no wish, no throw.
        (r[OBJ_METASTATE + 1], r[OBJ_TIMER + 1]) = (3, 1);
        (r[OBJ_X], r[chase::CHASE_X]) = (0xA0, 0xA0);
        assert_eq!(rule(&r, 1).unwrap().will_throw, 0.0);
    }

    /// One frame the NMI ran: the frame counter moves (a lag frame runs nothing), then the watch sees `r`.
    fn frame(w: &mut Watch, r: &mut [u8]) {
        r[FRAME_COUNTER] = r[FRAME_COUNTER].wrapping_add(1);
        w.frame(r);
    }

    /// `r` (a Goriya in slot 1) with its boomerang out, then caught with ObjTimer `drawn`: the watch after the catch,
    /// its wish set (as a turn at a grid point toward Link would have shown it).
    fn caught(r: &mut [u8], drawn: u8) -> Watch {
        let mut w = Watch::default();
        r[OBJ_STATE + 1] = 0x80;
        frame(&mut w, r);
        (r[OBJ_STATE + 1], r[OBJ_TIMER + 1]) = (0, drawn);
        frame(&mut w, r);
        w.set_wish(1, 1.0);
        w
    }

    /// One frame on: the NMI's timer step, then the watch.
    fn tick(r: &mut [u8], w: &mut Watch) {
        r[OBJ_TIMER + 1] = r[OBJ_TIMER + 1].saturating_sub(1);
        frame(w, r);
    }

    #[test]
    fn a_blue_goriyas_drawn_timer_is_not_read_only_the_catches_chances_and_what_was_seen() {
        let mut r = room(0x05);
        // The catch drew $70, the longest: the columns do not see it.
        let mut w = caught(&mut r, 0x70);
        let t = throw(&r, 1, &w).unwrap();
        let expect = 48.0 / 256.0 * (1.0 - 48.0 / 112.0) + 64.0 / 256.0 * (1.0 - 80.0 / 112.0);
        assert!(t.loaded && (t.throw_time - expect).abs() < 1e-6, "{}", t.throw_time);
        assert_eq!((t.will_throw, t.may_throw, t.heat), (0.0, 0.0, 0.0));
        for _ in 0..47 {
            tick(&mut r, &mut w);
        }
        // 47 frames since the catch: the next may be the $30 timer's first.
        let t = throw(&r, 1, &w).unwrap();
        assert!((t.may_throw - 48.0 / 256.0).abs() < 1e-6, "{}", t.may_throw);
        assert!((t.will_throw - 48.0 / 256.0).abs() < 1e-6);
        // It could throw on frame 48 and did not: not $30. 79 frames on, $50 is in doubt.
        for _ in 0..32 {
            tick(&mut r, &mut w);
        }
        let t = throw(&r, 1, &w).unwrap();
        assert!((t.may_throw - 64.0 / 208.0).abs() < 1e-6, "{}", t.may_throw);
        // Not $50 either: from frame 111 the throw is sure on the next.
        for _ in 0..32 {
            tick(&mut r, &mut w);
        }
        let t = throw(&r, 1, &w).unwrap();
        assert_eq!((t.may_throw, t.will_throw, t.throw_time), (1.0, 1.0, 1.0 - 1.0 / 112.0));
        // Unable meanwhile (the wish clear), nothing was ruled out: all three timers stay in doubt.
        let mut r = room(0x05);
        let mut w = caught(&mut r, 0x30);
        w.set_wish(1, 0.0);
        for _ in 0..100 {
            tick(&mut r, &mut w);
        }
        w.set_wish(1, 1.0);
        let t = throw(&r, 1, &w).unwrap();
        assert!((t.may_throw - 112.0 / 256.0).abs() < 1e-6, "{}", t.may_throw);
    }

    #[test]
    fn a_red_goriyas_heat_and_will_throw_never_read_the_register() {
        // Two games alike but for the register ($18-$24): in one the Goriya's own byte holds $23 (a throw) on every
        // frame, in the other the register runs its real cycle. The watch and every column read the same: only the
        // frames it could throw and the gaps of the whole cycle (`Gate`), never where the register stands.
        let (mut a, mut b) = (room(0x06), room(0x06));
        let (mut wa, mut wb) = (caught(&mut a, 0x30), caught(&mut b, 0x30));
        let mut bytes = rng::natural(rng::LEAD_IN + 1234);
        for frame in 0..400 {
            bytes = rng::step(&bytes);
            a[rng::ADDR as usize..rng::ADDR as usize + rng::LEN].fill(0x23);
            b[rng::ADDR as usize..rng::ADDR as usize + rng::LEN].copy_from_slice(&bytes);
            tick(&mut a, &mut wa);
            tick(&mut b, &mut wb);
            assert_eq!(wa.slot(1).memory, wb.slot(1).memory, "frame {frame}");
            let (ta, tb) = (throw(&a, 1, &wa).unwrap(), throw(&b, 1, &wb).unwrap());
            assert_eq!(ta, tb, "frame {frame}");
            assert_eq!(goriya_rule(&a, 1, 0, frame, target(&a), 1.0), goriya_rule(&b, 1, 0, frame, target(&b), 1.0));
        }
        assert!(throw(&a, 1, &wa).unwrap().heat > 0.9);
    }

    #[test]
    fn a_red_goriyas_heat_rises_while_it_could_throw_and_resets_on_a_throw() {
        let mut r = room(0x06);
        let mut w = caught(&mut r, 0x30);
        let heat = |r: &[u8], w: &Watch| throw(r, 1, w).unwrap().heat;
        assert_eq!(heat(&r, &w), 0.0);
        let mut last = 0.0;
        for frame in 1..=400 {
            tick(&mut r, &mut w);
            let h = heat(&r, &w);
            if frame < 48 {
                assert_eq!(h, 0.0, "frame {frame}: no timer lets it yet");
            } else {
                assert!(h > last, "frame {frame}: {h} after {last}");
                last = h;
            }
        }
        assert!(last > 0.9 && last < 1.0, "{last}");
        // 905 frames able in a row: the register's sequence holds no longer wait.
        for _ in 400..1100 {
            tick(&mut r, &mut w);
        }
        assert_eq!(heat(&r, &w), 1.0);
        // It throws: no heat while it waits, none after the catch.
        r[OBJ_STATE + 1] = 0x80;
        frame(&mut w, &mut r);
        assert_eq!(heat(&r, &w), 0.0);
        (r[OBJ_STATE + 1], r[OBJ_TIMER + 1]) = (0, 0x50);
        frame(&mut w, &mut r);
        assert_eq!(heat(&r, &w), 0.0);
        // The throw cleared the wish; a turn at a grid point sets it again.
        assert_eq!(w.slot(1).wish, 0.0);
        w.set_wish(1, 1.0);
        // Able, then not (the wish cleared at a grid point): the heat goes back to 0 with the run.
        for _ in 0..150 {
            tick(&mut r, &mut w);
        }
        assert!(heat(&r, &w) > 0.0);
        w.set_wish(1, 0.0);
        tick(&mut r, &mut w);
        assert_eq!(heat(&r, &w), 0.0);
        // A blue Goriya has no heat.
        let mut r = room(0x05);
        let mut w = caught(&mut r, 0x30);
        for _ in 0..47 {
            tick(&mut r, &mut w);
        }
        assert_eq!(heat(&r, &w), 0.0);
    }

    #[test]
    fn a_walking_shooter_shoots_32_frames_into_its_stand_unless_hit_stunned_or_crowded() {
        let none = Memory::None;
        for obj_type in [0x01u8, 0x02, 0x03, 0x04, 0x07, 0x08, 0x09, 0x0A] {
            let mut r = room(obj_type);
            // Walking (timer 0): its next stand starts next frame at the earliest, the shot 33 frames on.
            let t = walking(&r, 1, &none).unwrap();
            assert_eq!((t.loaded, t.will_throw, t.may_throw), (true, 0.0, 0.0), "{obj_type:#x}");
            assert!((t.throw_time - (1.0 - 33.0 / TIMER_MAX)).abs() < 1e-6);
            assert_eq!(throw(&r, 1, &Watch::default()), Some(t));
            // In the stand: $11 shoots on the next frame, $20 on the horizon's last, $21 past it.
            r[OBJ_SHOOT_TIMER + 1] = 0x11;
            let t = walking(&r, 1, &none).unwrap();
            assert_eq!((t.loaded, t.throw_time, t.will_throw, t.may_throw), (true, 1.0 - 1.0 / TIMER_MAX, 1.0, 1.0));
            r[OBJ_SHOOT_TIMER + 1] = 0x20;
            assert_eq!((walking(&r, 1, &none).unwrap().will_throw, walking(&r, 1, &none).unwrap().may_throw), (1.0, 0.0));
            r[OBJ_SHOOT_TIMER + 1] = 0x21;
            assert_eq!(walking(&r, 1, &none).unwrap().will_throw, 0.0);
            // Standing after its shot ($10 to 1): the next stand once the timer is out, its shot 33 frames later.
            r[OBJ_SHOOT_TIMER + 1] = 0x10;
            let t = walking(&r, 1, &none).unwrap();
            assert!(t.will_throw == 0.0 && (t.throw_time - (1.0 - 49.0 / TIMER_MAX)).abs() < 1e-6);
        }
        let mut r = room(0x03);
        r[OBJ_SHOOT_TIMER + 1] = 0x14;
        assert_eq!(walking(&r, 1, &none).unwrap().will_throw, 1.0);
        // A stand seen is a wish seen: the byte is not read.
        r[OBJ_WANTS_TO_SHOOT + 1] = 0;
        assert_eq!(walking(&r, 1, &none).unwrap().will_throw, 1.0);
        r[OBJ_WANTS_TO_SHOOT + 1] = 1;
        // A hit: the invincibility timer still running at the next update puts the timer back to 0. It counts down
        // on even frames before the update: 1 ends there on an even frame, holds on an odd one.
        r[OBJ_INVINCIBILITY + 1] = 1;
        r[FRAME_COUNTER] = 0x41;
        assert_eq!(walking(&r, 1, &none).unwrap().will_throw, 1.0);
        r[FRAME_COUNTER] = 0x40;
        assert_eq!(walking(&r, 1, &none).unwrap().will_throw, 0.0);
        r[OBJ_INVINCIBILITY + 1] = 0;
        // A stun reading 0 by the shot's frame lets it go (the timer runs while stunned), a longer one skips it.
        r[OBJ_STUN + 1] = 1;
        r[LONG_TIMER_CYCLE] = 3;
        let t = walking(&r, 1, &none).unwrap();
        assert_eq!((t.loaded, t.throw_time, t.will_throw), (false, 0.0, 1.0));
        r[LONG_TIMER_CYCLE] = 4;
        assert_eq!(walking(&r, 1, &none).unwrap().will_throw, 0.0);
        r[OBJ_STUN + 1] = 0;
        r[INV_CLOCK] = 1;
        assert_eq!(walking(&r, 1, &none).unwrap(), Throw::default());
        r[INV_CLOCK] = 0;
        r[MONSTER_SHOT_COUNT] = 4;
        assert_eq!(walking(&r, 1, &none).unwrap().will_throw, 0.0);
        r[MONSTER_SHOT_COUNT] = 0;
        r[OBJ_METASTATE + 1] = 2;
        assert_eq!(walking(&r, 1, &none).unwrap(), Throw::default());
        assert!(walking(&room(0x05), 1, &none).is_none() && walking(&room(0x11), 1, &none).is_none());
    }

    #[test]
    fn a_red_walking_shooters_heat_runs_while_it_could_start_its_stand() {
        let mut r = room(0x04);
        let mut w = Watch::default();
        frame(&mut w, &mut r);
        w.set_wish(1, 1.0);
        for _ in 0..64 {
            frame(&mut w, &mut r);
        }
        let t = throw(&r, 1, &w).unwrap();
        assert!((t.heat - (1.0 - Gate::RedWalker.survival(64))).abs() < 1e-6 && t.heat > 0.5, "{}", t.heat);
        // The stand starts (seen: it stops): no heat in it.
        r[OBJ_SHOOT_TIMER + 1] = 0x30;
        frame(&mut w, &mut r);
        assert_eq!(throw(&r, 1, &w).unwrap().heat, 0.0);
        // A blue Moblin starts at once: never any heat.
        let mut r = room(0x03);
        let mut w = Watch::default();
        for _ in 0..10 {
            frame(&mut w, &mut r);
        }
        r[OBJ_SHOOT_TIMER + 1] = 0;
        assert_eq!(throw(&r, 1, &w).unwrap().heat, 0.0);
    }

    #[test]
    fn a_zora_shoots_two_frames_into_its_surfaced_state() {
        let mut r = room(ZORA);
        // State 3 starts at $FF: $FE shoots next frame, $FD has shot (the timer cut to $20 after).
        (r[OBJ_STATE + 1], r[OBJ_TIMER + 1]) = (3, 0xFE);
        let t = zora(&r, 1).unwrap();
        assert_eq!((t.loaded, t.throw_time, t.will_throw, t.may_throw), (true, 1.0 - 1.0 / TIMER_MAX, 1.0, 1.0));
        r[OBJ_TIMER + 1] = 0x20;
        assert_eq!(zora(&r, 1).unwrap(), Throw::default());
        // Surfacing with 14 frames left: state 3 on frame 14, the shot on 16; 15 left: past the horizon.
        (r[OBJ_STATE + 1], r[OBJ_TIMER + 1]) = (2, 14);
        assert_eq!(zora(&r, 1).unwrap().will_throw, 1.0);
        r[OBJ_TIMER + 1] = 15;
        let t = zora(&r, 1).unwrap();
        assert!(t.loaded && t.will_throw == 0.0 && (t.throw_time - (1.0 - 17.0 / TIMER_MAX)).abs() < 1e-6);
        // The mound: 17 frames after it ends.
        (r[OBJ_STATE + 1], r[OBJ_TIMER + 1]) = (1, 0x20);
        assert!((zora(&r, 1).unwrap().throw_time - (1.0 - 49.0 / TIMER_MAX)).abs() < 1e-6);
        // Diving (4, 5) or made this frame (0): none to come from this object.
        for state in [0u8, 4, 5] {
            r[OBJ_STATE + 1] = state;
            assert_eq!(zora(&r, 1).unwrap(), Throw::default());
        }
        // A full object table holds the fireball; a full count of shots does not (fireballs are not counted).
        (r[OBJ_STATE + 1], r[OBJ_TIMER + 1]) = (3, 0xFF);
        r[MONSTER_SHOT_COUNT] = 4;
        assert_eq!(zora(&r, 1).unwrap().will_throw, 1.0);
        for s in 2..=0x0B {
            r[OBJ_TYPE + s] = 0x55;
        }
        assert_eq!(zora(&r, 1).unwrap().will_throw, 0.0);
        r = room(ZORA);
        (r[OBJ_STATE + 1], r[OBJ_TIMER + 1], r[INV_CLOCK]) = (3, 0xFF, 1);
        assert_eq!(zora(&r, 1).unwrap(), Throw::default());
    }

    #[test]
    fn aquamentus_gohma_and_the_red_wizzrobe_shoot_on_their_timers() {
        let none = Memory::None;
        let mut r = room(AQUAMENTUS);
        r[OBJ_TIMER + 1] = 1;
        let t = aquamentus(&r, 1, &none).unwrap();
        assert_eq!((t.loaded, t.will_throw, t.may_throw), (true, 1.0, 1.0));
        assert!((t.throw_time - (1.0 - 1.0 / TIMER_MAX)).abs() < 1e-6);
        r[OBJ_TIMER + 1] = 0x11;
        assert_eq!(aquamentus(&r, 1, &none).unwrap().will_throw, 0.0);
        r[OBJ_TIMER + 1] = 0xF0;
        assert_eq!(aquamentus(&r, 1, &none).unwrap().throw_time, 0.0);
        // The cloud's last step with 4 frames left: the volley 10 frames on; its second step: 6 more.
        (r[OBJ_METASTATE + 1], r[OBJ_TIMER + 1]) = (3, 4);
        let t = aquamentus(&r, 1, &none).unwrap();
        assert_eq!((t.loaded, t.throw_time, t.will_throw), (false, 0.0, 1.0));
        r[OBJ_METASTATE + 1] = 2;
        assert_eq!(aquamentus(&r, 1, &none).unwrap().will_throw, 1.0);
        r[OBJ_TIMER + 1] = 5;
        assert_eq!(aquamentus(&r, 1, &none).unwrap().will_throw, 0.0);
        (r[OBJ_METASTATE + 1], r[OBJ_TIMER + 1], r[INV_CLOCK]) = (0, 1, 1);
        assert_eq!(aquamentus(&r, 1, &none).unwrap(), Throw::default());

        for obj_type in [0x33u8, 0x34] {
            let mut r = room(obj_type);
            r[GOHMA_SHOOT_TIMER + 1] = 1;
            let t = gohma(&r, 1).unwrap();
            assert_eq!((t.loaded, t.will_throw, t.may_throw), (true, 1.0, 1.0));
            r[GOHMA_SHOOT_TIMER + 1] = 0x41;
            let t = gohma(&r, 1).unwrap();
            assert!(t.will_throw == 0.0 && (t.throw_time - (1.0 - 65.0 / TIMER_MAX)).abs() < 1e-6);
            // No clock test: it shoots under the clock too.
            (r[GOHMA_SHOOT_TIMER + 1], r[INV_CLOCK]) = (16, 1);
            assert_eq!(gohma(&r, 1).unwrap().will_throw, 1.0);
            // On entering its room, before its init (timer 0, metastate 1): the init sets 1, the fireball 2 frames on.
            (r[GOHMA_SHOOT_TIMER + 1], r[INV_CLOCK], r[OBJ_METASTATE + 1], r[OBJ_UNINITIALIZED + 1]) = (0, 0, 1, 0xFF);
            let t = gohma(&r, 1).unwrap();
            assert_eq!((t.loaded, t.throw_time, t.will_throw, t.may_throw), (true, 1.0 - 2.0 / TIMER_MAX, 1.0, 0.0));
        }

        let mut r = room(RED_WIZZROBE);
        r[OBJ_STATE + 1] = 0xB1;
        let t = red_wizzrobe(&r, 1).unwrap();
        assert_eq!((t.loaded, t.will_throw, t.may_throw), (true, 1.0, 1.0));
        r[OBJ_STATE + 1] = 0xFF;
        let t = red_wizzrobe(&r, 1).unwrap();
        assert!(t.loaded && t.will_throw == 0.0 && (t.throw_time - (1.0 - 79.0 / TIMER_MAX)).abs() < 1e-6);
        // Shot, fading out, hidden: not loaded.
        for state in [0xB0u8, 0x7F, 0x20, 0x00] {
            r[OBJ_STATE + 1] = state;
            assert_eq!(red_wizzrobe(&r, 1).unwrap(), Throw::default());
        }
        r[OBJ_STATE + 1] = 0xB8;
        r[MONSTER_SHOT_COUNT] = 4;
        assert_eq!(red_wizzrobe(&r, 1).unwrap().will_throw, 0.0);
        let w = Watch::default();
        assert!(throw(&room(0x23), 1, &w).is_none() && throw(&room(0x55), 1, &w).is_none());
    }

    #[test]
    fn aquamentuss_reload_is_not_read_until_its_mouth_opens() {
        // A volley 40 frames ago drew $F8: the mouth is shut, the columns hold every reload still possible.
        let mut r = room(AQUAMENTUS);
        r[OBJ_TIMER + 1] = 0xF8 - 40;
        let memory = Memory::Aquamentus { since: 40, cloud: false };
        let t = aquamentus(&r, 1, &memory).unwrap();
        // Reloads $70-$7F leave 72-87 frames, $F0-$FF 200-215: half of them within the throw_time scale.
        let expect = (72..=87).map(|l| 1.0 - l as f32 / 112.0).sum::<f32>() / 32.0;
        assert!((t.throw_time - expect).abs() < 1e-5, "{} vs {expect}", t.throw_time);
        r[OBJ_TIMER + 1] = 0x70 - 40;
        assert_eq!(aquamentus(&r, 1, &memory).unwrap().throw_time, t.throw_time, "the drawn timer is not read");
        // Mouth open (below $20): it is seen, read exactly.
        r[OBJ_TIMER + 1] = 0x1F;
        let t = aquamentus(&r, 1, &Memory::Aquamentus { since: 0xF8 - 0x1F, cloud: false }).unwrap();
        assert!((t.throw_time - (1.0 - 31.0 / 112.0)).abs() < 1e-6);
    }
}

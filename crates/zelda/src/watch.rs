//! What a player watching the room remembers that RAM does not hold (the 2.0.2.0 observation, schema 11;
//! docs/observation-2.0.2.0.md): per monster slot, the frames since the visible event that set the monster's hidden
//! timer (a Goriya's catch or spawn cloud, Aquamentus's volley, a blue Wizzrobe's walking phase), how long a rolling
//! shooter has been able to act without acting, and whether a blue Wizzrobe's periodic turn has been seen.
//!
//! [`Watch::frame`] runs after every real frame (`executor::Machine::step`), on the RAM the frame left. The
//! observation reads the memory with the RAM through [`crate::shooter::throw`] and [`crate::wizzrobe::blue`], so a
//! hidden draw (a Goriya's next throw timer, Aquamentus's volley timer, a blue Wizzrobe's walking phase) is replaced
//! by what the frames since its event say about it. A watch that starts mid-room (a start state saved there, a
//! `Session::restore`) counts from its first frame as if the event had just been seen: the start states are saved
//! before a room entry, where every monster is seen from its spawn.

use crate::shooter;

/// asm:ObjType ($34F + slot), asm:ObjState ($AC + slot), asm:ObjTimer ($28 + slot), asm:ObjMetastate ($405 + slot),
/// asm:ObjDir ($98 + slot).
const OBJ_TYPE: usize = 0x34F;
const OBJ_STATE: usize = 0xAC;
const OBJ_TIMER: usize = 0x28;
const OBJ_METASTATE: usize = 0x405;
const OBJ_DIR: usize = 0x98;
/// asm:ObjShootTimer ($451 + slot): a walking shooter's stand.
const OBJ_SHOOT_TIMER: usize = 0x451;
/// asm:Shooter_ObjWantsToShoot ($412 + slot); the same byte is asm:Wizzrobe_ObjBlueTurnCounter for a blue Wizzrobe.
const OBJ_WANTS_TO_SHOOT: usize = 0x412;
const WIZZROBE_TURN_COUNTER: usize = 0x412;
/// asm:ObjInvincibilityTimer ($4F0 + slot), asm:ObjStunTimer ($3D + slot), asm:ObjShoveDir ($C0 + slot).
const OBJ_INVINCIBILITY: usize = 0x4F0;
const OBJ_STUN: usize = 0x3D;
const OBJ_SHOVE_DIR: usize = 0xC0;
/// asm:InvClock ($66C).
const INV_CLOCK: usize = 0x66C;
/// asm:FrameCounter ($15): the NMI counts it on every frame it runs (a frame it loses, a lag frame, runs nothing).
const FRAME_COUNTER: usize = 0x15;
/// asm:PauseState ($E0), asm:SubmenuState ($E1): no frame timer ticks while either is set
/// (asm:Nmi_Isr@UpdateTimers), and no monster moves.
const PAUSE_STATE: usize = 0xE0;
const SUBMENU_STATE: usize = 0xE1;
/// asm:FluteTimer ($3C), asm:IsRoomBrightening ($51E): the timers tick but the room is frozen (asm:Mode5Play_Update).
const FLUTE_TIMER: usize = 0x3C;
const ROOM_BRIGHTENING: usize = 0x51E;
/// The monster slots `$01-$0B`.
pub const SLOTS: usize = 11;

const GORIYA_BLUE: u8 = 0x05;
const GORIYA_RED: u8 = 0x06;
const BLUE_WIZZROBE: u8 = 0x23;
const AQUAMENTUS: u8 = 0x3D;
/// The walking shooters whose stand waits for `Random,X` `$F8` or more (asm:Shooter_RunShootTimer).
pub const RED_WALKERS: [u8; 4] = [0x02, 0x04, 0x07, 0x08];

/// The memory of every monster slot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Watch {
    slots: [Slot; SLOTS],
    /// The previous frame's end, for what this frame's NMI and updates saw (None before the first frame).
    last: Option<Last>,
}

/// What a frame's end leaves for the next frame's NMI and updates.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Last {
    counter: u8,
    /// The next frame's NMI ticks the frame timers (no pause, no submenu).
    ticks: bool,
    /// The room is frozen (a pause, the submenu, the flute's tune, a dark room brightening): no monster acts.
    frozen: bool,
    /// A free monster slot and fewer than 4 counted shots.
    room: bool,
}

/// What a frame ran, from its end and the one before.
#[derive(Clone, Copy, Debug)]
struct Tick {
    /// The NMI ticked the frame timers (ObjTimer counted down).
    timers: bool,
    /// The monsters' updates ran: only then could one act.
    updates: bool,
    /// Room for a counted shot both before and after the frame's updates: a slot freed, or a shot ended, after a
    /// monster's own update does not count for it (asm:Shooter_ShootLimited reads them where its update runs).
    room: bool,
}

/// One slot's memory: the object type it is about and that type's memory.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Slot {
    /// ObjType when last watched (0: none).
    pub kind: u8,
    pub memory: Memory,
    prev: Prev,
}

/// The bytes of the previous frame a memory compares.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Prev {
    state: u8,
    timer: u8,
    metastate: u8,
    dir: u8,
    counter: u8,
}

impl Prev {
    fn read(ram: &[u8], slot: usize) -> Prev {
        Prev {
            state: ram[OBJ_STATE + slot],
            timer: ram[OBJ_TIMER + slot],
            metastate: ram[OBJ_METASTATE + slot],
            dir: ram[OBJ_DIR + slot],
            counter: ram[WIZZROBE_TURN_COUNTER + slot],
        }
    }
}

/// A type's memory.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Memory {
    #[default]
    None,
    Goriya(GoriyaMemory),
    /// A red walking shooter ([`RED_WALKERS`]): frames in a row on which it could have started a stand and did not.
    Roller { run: u32 },
    /// Aquamentus: frames since its last volley (or since its spawn cloud ended: `cloud`).
    Aquamentus { since: u32, cloud: bool },
    Wizzrobe(WizzrobeMemory),
}

/// The event that set a Goriya's ObjTimer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GoriyaEvent {
    /// The catch of its boomerang: `$30`, `$50` or `$70` ([`shooter::CATCH_TIMERS`]), drawn by a random byte.
    #[default]
    Catch,
    /// The end of its spawn cloud: 6 (asm:Obj_AnimateMetastate).
    Cloud,
}

/// A Goriya's memory since the event that set its timer: for each timer the event could have drawn
/// ([`GoriyaMemory::hypotheses`]), the frames in a row on which it could have thrown with that timer (every other
/// condition of the throw held: [`goriya_able`]) and the chance it would have thrown in none of the earlier runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoriyaMemory {
    pub event: GoriyaEvent,
    /// Frames since the event (1 the frame after it).
    pub since: u32,
    /// In its spawn cloud or waiting for its boomerang: no timer runs toward a throw yet.
    pub idle: bool,
    pub run: [u32; 3],
    pub survived: [f32; 3],
}

impl Default for GoriyaMemory {
    fn default() -> Self {
        GoriyaMemory { event: GoriyaEvent::Catch, since: 0, idle: false, run: [0; 3], survived: [1.0; 3] }
    }
}

impl GoriyaMemory {
    fn after(event: GoriyaEvent) -> GoriyaMemory {
        GoriyaMemory { event, ..GoriyaMemory::default() }
    }

    /// The timers the event could have set, with their chances.
    pub fn hypotheses(&self) -> &'static [(u8, f32)] {
        match self.event {
            GoriyaEvent::Catch => &shooter::CATCH_TIMERS,
            GoriyaEvent::Cloud => &[(shooter::CLOUD_TIMER, 1.0)],
        }
    }
}

/// A blue Wizzrobe's memory.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WizzrobeMemory {
    /// Frames since its walking phase began (it landed, or stood and walked on: ObjTimer reloaded).
    pub walked: u32,
    /// A turn of its step counter that changed its facing has been seen: from then on a player who counts its steps
    /// knows when the next comes and on which axis (`crate::wizzrobe`).
    pub turn_seen: bool,
}

impl Watch {
    /// Forgets everything (a load or restore: the next frame starts every slot afresh).
    pub fn reset(&mut self) {
        *self = Watch::default();
    }

    /// The memory of RAM object slot `slot` (1-11; any other slot has none).
    pub fn slot(&self, slot: usize) -> Slot {
        if (1..=SLOTS).contains(&slot) { self.slots[slot - 1] } else { Slot::default() }
    }

    /// One real frame: `ram` is CPU RAM as the frame left it. A lag frame (the frame counter unmoved: the NMI did
    /// not run) changes nothing.
    pub fn frame(&mut self, ram: &[u8]) {
        let now = Last {
            counter: ram[FRAME_COUNTER],
            ticks: ram[PAUSE_STATE] == 0 && ram[SUBMENU_STATE] == 0,
            frozen: [PAUSE_STATE, SUBMENU_STATE, FLUTE_TIMER, ROOM_BRIGHTENING].iter().any(|&a| ram[a] != 0),
            room: shooter::room_for_shot(ram, true),
        };
        let tick = match self.last {
            Some(last) if last.counter == now.counter => return,
            Some(last) => Tick { timers: last.ticks, updates: !last.frozen && !now.frozen, room: last.room && now.room },
            None => Tick { timers: true, updates: !now.frozen, room: now.room },
        };
        self.last = Some(now);
        for slot in 1..=SLOTS {
            let s = &mut self.slots[slot - 1];
            let kind = ram[OBJ_TYPE + slot];
            if kind != s.kind {
                *s = Slot { kind, memory: Memory::new(kind, ram, slot), prev: Prev::read(ram, slot) };
                continue;
            }
            s.memory.frame(kind, ram, slot, &s.prev, tick);
            s.prev = Prev::read(ram, slot);
        }
    }
}

impl Memory {
    /// The memory of an object first seen this frame.
    fn new(kind: u8, ram: &[u8], slot: usize) -> Memory {
        match kind {
            GORIYA_BLUE | GORIYA_RED => {
                let idle = ram[OBJ_METASTATE + slot] != 0 || ram[OBJ_STATE + slot] & 0x80 != 0;
                Memory::Goriya(GoriyaMemory { idle, ..GoriyaMemory::default() })
            }
            k if RED_WALKERS.contains(&k) => Memory::Roller { run: 0 },
            AQUAMENTUS => Memory::Aquamentus { since: 0, cloud: ram[OBJ_METASTATE + slot] != 0 },
            BLUE_WIZZROBE => Memory::Wizzrobe(WizzrobeMemory::default()),
            _ => Memory::None,
        }
    }

    fn frame(&mut self, kind: u8, ram: &[u8], slot: usize, prev: &Prev, tick: Tick) {
        match self {
            Memory::None => {}
            Memory::Goriya(g) => goriya_frame(g, kind, ram, slot, prev, tick),
            Memory::Roller { run } => {
                // asm:Shooter_RunShootTimer: with the shoot timer at 0, the wish set and no invincibility a stand starts
                // on a frame whose `Random,X` passes; it did not start on this one. A frozen frame rolls nothing.
                if tick.updates {
                    let able = ram[OBJ_METASTATE + slot] == 0
                        && ram[OBJ_SHOOT_TIMER + slot] == 0
                        && ram[OBJ_WANTS_TO_SHOOT + slot] != 0
                        && ram[OBJ_INVINCIBILITY + slot] == 0;
                    *run = if able { *run + 1 } else { 0 };
                }
            }
            Memory::Aquamentus { since, cloud } => {
                let timer = ram[OBJ_TIMER + slot];
                if ram[OBJ_METASTATE + slot] != 0 {
                    (*since, *cloud) = (0, true);
                } else if prev.metastate != 0 {
                    // The cloud's end leaves the timer at 6 (asm:Obj_AnimateMetastate).
                    (*since, *cloud) = (0, true);
                } else if timer > prev.timer {
                    // A volley reloads it (asm:Aquamentus_Shoot).
                    (*since, *cloud) = (0, false);
                } else if tick.timers {
                    *since += 1;
                }
            }
            Memory::Wizzrobe(w) => {
                let timer = ram[OBJ_TIMER + slot];
                if timer > prev.timer {
                    // A walking phase began (asm:Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer).
                    w.walked = 0;
                } else if tick.timers {
                    w.walked += 1;
                }
                let counter = ram[WIZZROBE_TURN_COUNTER + slot];
                // A step of the counter onto a multiple of $40 turned it toward Link (asm:Wizzrobe_Blue_TurnTowardLink);
                // seen when the facing changed with it, while it walks (not the landing's turn).
                if counter != prev.counter && counter & 0x3F == 0 && timer >= 0x10 && ram[OBJ_DIR + slot] != prev.dir {
                    w.turn_seen = true;
                }
            }
        }
    }
}

/// Every condition of a Goriya's throw but its ObjTimer and a red one's random byte held on the frame that left
/// `ram` (asm:Goriya_Update, asm:Walker_SetInputDirAndTryThrowBoomerang, asm:Shooter_ShootLimited): live, not waiting
/// for its boomerang, not shoved (its update returns while a shove runs), the wish set, no clock, no stun, and `room`
/// (a free monster slot and fewer than 4 counted shots: [`Tick::room`]).
fn goriya_able(ram: &[u8], slot: usize, room: bool) -> bool {
    ram[OBJ_METASTATE + slot] == 0
        && ram[OBJ_STATE + slot] & 0x80 == 0
        && ram[OBJ_SHOVE_DIR + slot] == 0
        && ram[OBJ_WANTS_TO_SHOOT + slot] != 0
        && ram[INV_CLOCK] == 0
        && ram[OBJ_STUN + slot] == 0
        && room
}

fn goriya_frame(g: &mut GoriyaMemory, kind: u8, ram: &[u8], slot: usize, prev: &Prev, tick: Tick) {
    let metastate = ram[OBJ_METASTATE + slot];
    let waiting = ram[OBJ_STATE + slot] & 0x80 != 0;
    if metastate != 0 {
        *g = GoriyaMemory { idle: true, ..GoriyaMemory::default() };
        return;
    }
    if (1..=3).contains(&prev.metastate) {
        *g = GoriyaMemory::after(GoriyaEvent::Cloud);
        return;
    }
    if waiting {
        // It threw (or still waits): the catch starts its next timer.
        g.idle = true;
        return;
    }
    if prev.state & 0x80 != 0 {
        *g = GoriyaMemory::after(GoriyaEvent::Catch);
        return;
    }
    g.idle = false;
    if tick.timers {
        g.since += 1;
    }
    if !tick.updates {
        return;
    }
    let able = goriya_able(ram, slot, tick.room);
    let gate = shooter::goriya_gate(kind);
    for (k, &(timer, _)) in g.hypotheses().iter().enumerate() {
        if able && g.since >= timer as u32 {
            g.run[k] += 1;
        } else {
            if g.run[k] > 0 {
                g.survived[k] *= gate.survival(g.run[k]);
            }
            g.run[k] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shooter::Gate;

    /// One frame the NMI ran: the frame counter moves, then the watch sees `r`.
    fn step(w: &mut Watch, r: &mut [u8]) {
        r[FRAME_COUNTER] = r[FRAME_COUNTER].wrapping_add(1);
        w.frame(r);
    }

    /// A Goriya of `kind` in slot 1 just after its catch (ObjTimer `$30`), nothing else in the room.
    fn caught(kind: u8) -> (Watch, Vec<u8>) {
        let mut r = vec![0u8; 0x800];
        r[OBJ_TYPE + 1] = kind;
        r[OBJ_STATE + 1] = 0x80;
        let mut w = Watch::default();
        step(&mut w, &mut r);
        r[OBJ_STATE + 1] = 0;
        r[OBJ_TIMER + 1] = 0x30;
        step(&mut w, &mut r);
        (w, r)
    }

    fn goriya(w: &Watch) -> GoriyaMemory {
        match w.slot(1).memory {
            Memory::Goriya(g) => g,
            m => panic!("{m:?}"),
        }
    }

    #[test]
    fn a_catch_starts_the_goriyas_memory_and_able_frames_run_per_timer() {
        let (mut w, mut r) = caught(GORIYA_RED);
        assert_eq!(goriya(&w), GoriyaMemory::default());
        r[OBJ_WANTS_TO_SHOOT + 1] = 1;
        for _ in 0..100 {
            step(&mut w, &mut r);
        }
        let g = goriya(&w);
        // Able from frame 48 under the $30 timer, from 80 under $50, never yet under $70.
        assert_eq!((g.since, g.run), (100, [53, 21, 0]));
        // The wish cleared: each run ends, its no-throw chance kept.
        r[OBJ_WANTS_TO_SHOOT + 1] = 0;
        step(&mut w, &mut r);
        let g = goriya(&w);
        assert_eq!(g.run, [0, 0, 0]);
        assert!((g.survived[0] - Gate::RedGoriya.survival(53)).abs() < 1e-7 && g.survived[2] == 1.0);
        // A throw idles it; the next catch starts afresh.
        r[OBJ_STATE + 1] = 0x80;
        step(&mut w, &mut r);
        assert!(goriya(&w).idle);
        r[OBJ_STATE + 1] = 0;
        step(&mut w, &mut r);
        assert_eq!(goriya(&w), GoriyaMemory::default());
    }

    #[test]
    fn lag_frames_pauses_and_freezes_count_as_the_game_counts_them() {
        let (mut w, mut r) = caught(GORIYA_RED);
        r[OBJ_WANTS_TO_SHOOT + 1] = 1;
        for _ in 0..50 {
            step(&mut w, &mut r);
        }
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (50, 3));
        // A lag frame (the frame counter unmoved): nothing ran.
        w.frame(&r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (50, 3));
        // The flute's tune: the timers tick, no monster acts (the run holds).
        r[FLUTE_TIMER] = 0x98;
        step(&mut w, &mut r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (51, 3));
        // Paused: no timer ticks on the frame after (asm:Nmi_Isr@UpdateTimers reads the state the frame before left).
        (r[FLUTE_TIMER], r[PAUSE_STATE]) = (0, 1);
        step(&mut w, &mut r);
        step(&mut w, &mut r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (52, 3));
        r[PAUSE_STATE] = 0;
        step(&mut w, &mut r);
        step(&mut w, &mut r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (53, 4));
        // Four counted shots flying at the frame before: no room for it on this one, though one ended since.
        r[0x34C] = 4;
        step(&mut w, &mut r);
        r[0x34C] = 3;
        step(&mut w, &mut r);
        assert_eq!(goriya(&w).run[0], 0);
        step(&mut w, &mut r);
        assert_eq!(goriya(&w).run[0], 1);
    }

    #[test]
    fn a_new_object_in_the_slot_starts_a_new_memory_and_reset_forgets() {
        let (mut w, mut r) = caught(GORIYA_BLUE);
        r[OBJ_TYPE + 1] = 0x04;
        step(&mut w, &mut r);
        assert_eq!(w.slot(1).memory, Memory::Roller { run: 0 });
        (r[OBJ_WANTS_TO_SHOOT + 1], r[OBJ_SHOOT_TIMER + 1]) = (1, 0);
        step(&mut w, &mut r);
        step(&mut w, &mut r);
        assert_eq!(w.slot(1).memory, Memory::Roller { run: 2 });
        r[OBJ_SHOOT_TIMER + 1] = 0x30;
        step(&mut w, &mut r);
        assert_eq!(w.slot(1).memory, Memory::Roller { run: 0 });
        w.reset();
        assert_eq!(w, Watch::default());
    }
}

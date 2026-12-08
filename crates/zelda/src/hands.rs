//! Wallmaster hands against Link's fire, per room visit (2.0.4.0, T1; the owner, Dec 8, on 2.0.3.0's 7:0x0d: "link
//! always shoots fire south, even when he's been knocked into a position that means the wallmasters are coming from
//! the east instead of the south"): which walls the hands came out of and which side they came at Link from, which
//! way Link's fires went, and whether a fire went toward a hand. The chain record's `hand_<field>` and an evaluation visit's (`run_stats`, "Wallmaster hands").
//!
//! The game's rules (zelda-asm `c/bank4/wallmaster.c`, `c/bank1/bomb-candle-wield.c`):
//! - a hand comes out when its ObjState goes 0 -> 1 (asm:Wallmaster_Update), inside the wall Link stands flush
//!   with; its trip (`Wallmaster_ObjStep`, `$412` + slot) is a row of 8 steps whose row says the wall: `$00-$0F` the
//!   left wall, `$10-$1F` the right, `$20-$2F` the top, `$30-$3F` the bottom (asm:Wallmaster_CalcStartPosition:
//!   `Steps_TopBottomWalls` `$20`, `Steps_FarWall` `$10`, `Steps_OtherWay` `$08`, at most 7 steps on). It comes 2
//!   squares out of the wall onto Link's line, then 3 along the wall toward where Link stood: a hand of the W wall
//!   reaches Link along the W wall, from N or S of him;
//! - a fire is slot `$10` or `$11` taking ObjState `$21` (moving) or `$22` (burning) (asm:Candle_Wield), its
//!   direction its ObjDir (Link's facing);
//! - a hand that dies takes ObjMetastate `$10` and up (the death's sparkle) and then stops being ObjType `$27` (a
//!   drop or nothing); one that ends its trip without Link goes back to state 0, alive.
//!
//! A step is counted only inside one room (a capture's carry, a room change, counts nothing), and only while a
//! Wallmaster is in the room.

use crate::change::Change;
use crate::enums::{Direction, enemy};
use std::ops::AddAssign;

const OBJ_TYPE: usize = 0x34F;
const OBJ_STATE: usize = 0xAC;
const OBJ_DIR: usize = 0x98;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
/// `Wallmaster_ObjStep`: the index of the hand's step in its trip table (asm:Wallmaster_StepsLeft).
const WALLMASTER_STEP: usize = 0x412;
/// ObjMetastate: `$10` and up, the monster is dying (the death's sparkle; `game::wallmaster_to_come`).
const OBJ_METASTATE: usize = 0x405;
const DYING: u8 = 0x10;
/// Monster slots.
const MONSTERS: std::ops::RangeInclusive<usize> = 0x01..=0x0B;
/// The candle's fire slots, and a fire's states (asm:Candle_Wield `FireState_Moving`; `FireState_Standing`).
const FIRE_SLOTS: [usize; 2] = [0x10, 0x11];
const FIRE_MOVING: u8 = 0x21;
const FIRE_STANDING: u8 = 0x22;

/// The wall a hand's trip step comes out of (`Wallmaster_ObjStep` bits 4-5).
pub fn hand_wall(step: u8) -> Direction {
    match (step >> 4) & 3 {
        0 => Direction::W,
        1 => Direction::E,
        2 => Direction::N,
        _ => Direction::S,
    }
}

/// The side a hand of `wall` comes at Link from, standing `(dx, dy)` pixels from him: a hand of a side wall comes
/// along it from N or S of him, one of the top or bottom wall from W or E of him (its trip's 3 squares along the
/// wall run toward where he stood); `Direction::None` level with him.
pub fn approach(wall: Direction, dx: i32, dy: i32) -> Direction {
    let (along, more, less) = match wall {
        Direction::W | Direction::E => (dy, Direction::S, Direction::N),
        _ => (dx, Direction::E, Direction::W),
    };
    match along.signum() {
        1 => more,
        -1 => less,
        _ => Direction::None,
    }
}

/// Slot `s`'s coordinate at `axis` (`OBJ_X`, `OBJ_Y`) less Link's.
fn offset(ram: &[u8], s: usize, axis: usize) -> i32 {
    i32::from(ram[axis + s]) - i32::from(ram[axis])
}

fn is_fire(state: u8) -> bool {
    matches!(state, FIRE_MOVING | FIRE_STANDING)
}

/// Counts by side, N, S, W, E.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sides {
    pub n: u32,
    pub s: u32,
    pub w: u32,
    pub e: u32,
}

impl Sides {
    fn add(&mut self, d: Direction) {
        match d {
            Direction::N => self.n += 1,
            Direction::S => self.s += 1,
            Direction::W => self.w += 1,
            Direction::E => self.e += 1,
            _ => {}
        }
    }
}

impl AddAssign for Sides {
    fn add_assign(&mut self, o: Sides) {
        self.n += o.n;
        self.s += o.s;
        self.w += o.w;
        self.e += o.e;
    }
}

/// The visit's hands and fires ([`HandStats::update`] per step).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HandStats {
    /// Hands that came out, by the wall they came out of, and by the side they came at Link from ([`approach`],
    /// from where he stood then).
    pub out: Sides,
    pub from: Sides,
    /// Hands killed, by the wall they came out of.
    pub killed: Sides,
    /// Fires made while a Wallmaster was in the room, by direction.
    pub fires: Sides,
    /// Of those fires, the ones made while a hand was out, and the ones toward the side an out hand comes at Link
    /// from ([`approach`], where Link and the hands stood when the step began).
    pub fires_hand_out: u32,
    pub fires_toward: u32,
}

impl HandStats {
    /// Counts one step.
    pub fn update(&mut self, change: &Change) {
        let (prev, curr) = (change.previous.ram(), change.state.ram());
        if change.previous.full_location() != change.state.full_location()
            || !MONSTERS.clone().any(|s| prev[OBJ_TYPE + s] == enemy::WALLMASTER && prev[OBJ_METASTATE + s] < DYING)
        {
            return;
        }
        let mut out_hands = Vec::new();
        let alive = |ram: &[u8], s: usize| ram[OBJ_TYPE + s] == enemy::WALLMASTER && ram[OBJ_METASTATE + s] < DYING;
        for s in MONSTERS {
            if !alive(prev, s) {
                continue;
            }
            let wall = hand_wall(prev[WALLMASTER_STEP + s]);
            if prev[OBJ_STATE + s] == 1 {
                if !alive(curr, s) {
                    self.killed.add(wall);
                }
                out_hands.push(approach(wall, offset(prev, s, OBJ_X), offset(prev, s, OBJ_Y)));
            } else if prev[OBJ_STATE + s] == 0 && alive(curr, s) && curr[OBJ_STATE + s] == 1 {
                let wall = hand_wall(curr[WALLMASTER_STEP + s]);
                self.out.add(wall);
                self.from.add(approach(wall, offset(curr, s, OBJ_X), offset(curr, s, OBJ_Y)));
            }
        }
        for s in FIRE_SLOTS {
            if is_fire(prev[OBJ_STATE + s]) || !is_fire(curr[OBJ_STATE + s]) {
                continue;
            }
            let dir = Direction::from_ram_value(curr[OBJ_DIR + s]);
            self.fires.add(dir);
            if !out_hands.is_empty() {
                self.fires_hand_out += 1;
                self.fires_toward += u32::from(out_hands.contains(&dir));
            }
        }
    }

    /// `{out_n, out_s, out_w, out_e, from_n, from_s, from_w, from_e, killed_n, killed_s, killed_w, killed_e,
    /// fires_n, fires_s, fires_w, fires_e, fires_hand_out, fires_toward}`.
    pub fn fields(&self) -> [(&'static str, u32); 18] {
        let (o, a, k, f) = (self.out, self.from, self.killed, self.fires);
        [
            ("out_n", o.n),
            ("out_s", o.s),
            ("out_w", o.w),
            ("out_e", o.e),
            ("from_n", a.n),
            ("from_s", a.s),
            ("from_w", a.w),
            ("from_e", a.e),
            ("killed_n", k.n),
            ("killed_s", k.s),
            ("killed_w", k.w),
            ("killed_e", k.e),
            ("fires_n", f.n),
            ("fires_s", f.s),
            ("fires_w", f.w),
            ("fires_e", f.e),
            ("fires_hand_out", self.fires_hand_out),
            ("fires_toward", self.fires_toward),
        ]
    }
}

impl AddAssign for HandStats {
    fn add_assign(&mut self, o: HandStats) {
        self.out += o.out;
        self.from += o.from;
        self.killed += o.killed;
        self.fires += o.fires;
        self.fires_hand_out += o.fires_hand_out;
        self.fires_toward += o.fires_toward;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::{Action, ActionMask};
    use crate::game::GameView;
    use crate::game_map::GameMap;
    use crate::tables::RAM_SIZE;
    use crate::vars::Var;
    use std::sync::{Arc, LazyLock};

    static MAP: LazyLock<Arc<GameMap>> = LazyLock::new(|| Arc::new(GameMap::builtin()));

    /// 7:0x0d in play, Link at (x, y), the five Wallmasters in slots 4-8 waiting in the wall.
    fn room(x: u8, y: u8) -> [u8; RAM_SIZE] {
        let mut r = [0; RAM_SIZE];
        r[Var::Level.addr() as usize] = 7;
        r[Var::Location.addr() as usize] = 0x0D;
        r[Var::Mode.addr() as usize] = 5;
        (r[OBJ_X], r[OBJ_Y]) = (x, y);
        r[Var::HeartsAndContainers.addr() as usize] = 0x22;
        r[Var::PartialHearts.addr() as usize] = 0xFF;
        for s in 4..=8 {
            r[OBJ_TYPE + s] = enemy::WALLMASTER;
        }
        r
    }

    /// Slot `s`'s hand out on its trip `step` (its row the wall) at (x, y).
    fn out(r: &mut [u8; RAM_SIZE], s: usize, step: u8, x: u8, y: u8) {
        (r[OBJ_STATE + s], r[WALLMASTER_STEP + s], r[OBJ_X + s], r[OBJ_Y + s]) = (1, step, x, y);
    }

    fn fire(r: &mut [u8; RAM_SIZE], slot: usize, dir: Direction) {
        (r[OBJ_STATE + slot], r[OBJ_DIR + slot]) = (FIRE_MOVING, dir.value());
    }

    fn step(prev: &[u8; RAM_SIZE], curr: &[u8; RAM_SIZE], action: &str) -> Change {
        Change {
            action: Action::parse(action).unwrap(),
            frames: 8,
            menu_frames: 0,
            interrupt: None,
            control_frames: 8,
            projectile_blocks: Vec::new(),
            clip: None,
            clip_finished_by_move: false,
            on_demand: None,
            previous: Arc::new(GameView::new(prev, 0, false, MAP.clone())),
            state: Arc::new(GameView::new(curr, 8, false, MAP.clone())),
            action_mask: ActionMask::default(),
            health_lost: 0.0,
            health_gained: 0.0,
            observed: Default::default(),
            enemies_hit: Vec::new(),
            enemies_stunned: Vec::new(),
            items_gained: Vec::new(),
            credit: Default::default(),
        }
    }

    /// asm:Wallmaster_CalcStartPosition's trips: `Steps_SideWalls` `$00` (left), `+ Steps_FarWall` `$10` (right),
    /// `Steps_TopBottomWalls` `$20` (top), `$30` (bottom), each `+ Steps_OtherWay` `$08`, up to 7 squares on.
    #[test]
    fn a_trip_step_names_its_wall_all_trip_long() {
        for (base, wall) in [(0x00, Direction::W), (0x10, Direction::E), (0x20, Direction::N), (0x30, Direction::S)] {
            for step in [base, base + 0x07, base + 0x08, base + 0x0F] {
                assert_eq!(hand_wall(step), wall, "step {step:#04x}");
            }
        }
    }

    /// A side wall's hand comes along it from N or S of Link, a top or bottom wall's from W or E.
    #[test]
    fn a_hand_comes_along_its_wall() {
        assert_eq!(approach(Direction::W, -0x20, 0x24), Direction::S);
        assert_eq!(approach(Direction::E, 0x20, -0x32), Direction::N);
        assert_eq!(approach(Direction::N, 0x32, -0x20), Direction::E);
        assert_eq!(approach(Direction::S, -0x24, 0x20), Direction::W);
        assert_eq!(approach(Direction::W, 0, 0), Direction::None);
    }

    /// 2.0.3.0's line in 7x0d: Link at the W wall below the door, a hand of the W wall coming up it from the S, the
    /// fire laid S on its way; a fire N then is away from it, and a fire with no hand out counts only by direction.
    #[test]
    fn hands_and_fires_are_counted_by_wall_side_and_direction() {
        let still = room(0x20, 0x8E);
        let mut emerged = still;
        out(&mut emerged, 8, 0x00, 0x00, 0xB2);
        let mut s = HandStats::default();
        s.update(&step(&still, &emerged, "WAIT 8"));
        assert_eq!((s.out, s.from), (Sides { w: 1, ..Sides::default() }, Sides { s: 1, ..Sides::default() }));
        let mut fired = emerged;
        fire(&mut fired, 0x10, Direction::S);
        s.update(&step(&emerged, &fired, "CANDLE S"));
        let mut north = fired;
        fire(&mut north, 0x11, Direction::N);
        s.update(&step(&fired, &north, "CANDLE N"));
        // A fire burning on (state $22) is no new fire.
        let mut burning = north;
        burning[OBJ_STATE + 0x10] = FIRE_STANDING;
        s.update(&step(&north, &burning, "WAIT 8"));
        assert_eq!(s.fires, Sides { s: 1, n: 1, ..Sides::default() });
        assert_eq!((s.fires_hand_out, s.fires_toward), (2, 1));
        // The hand dies (the death's sparkle): killed, by its wall.
        let mut dying = burning;
        dying[OBJ_METASTATE + 8] = DYING;
        s.update(&step(&burning, &dying, "WAIT 8"));
        assert_eq!(s.killed, Sides { w: 1, ..Sides::default() });
        // With none out, a fire is only a fire; a fire made and burnt down to standing inside one step counts.
        let mut alone = room(0x20, 0x8E);
        let mut stood = alone;
        stood[OBJ_STATE + 0x10] = FIRE_STANDING;
        stood[OBJ_DIR + 0x10] = Direction::E.value();
        s.update(&step(&alone, &stood, "CANDLE E"));
        assert_eq!((s.fires.e, s.fires_hand_out), (1, 2));
        // No Wallmaster left in the room: nothing counts.
        for slot in 4..=8 {
            alone[OBJ_TYPE + slot] = 0;
        }
        let mut lone_fire = alone;
        fire(&mut lone_fire, 0x10, Direction::W);
        let before = s;
        s.update(&step(&alone, &lone_fire, "CANDLE W"));
        assert_eq!(s, before);
    }

    /// A step that changes rooms (a capture's carry to the level's start, a door) counts nothing.
    #[test]
    fn a_room_change_counts_nothing() {
        let still = room(0xD0, 0x8D);
        let mut carried = still;
        out(&mut carried, 5, 0x10, 0xF0, 0x6B);
        carried[Var::Location.addr() as usize] = 0x79;
        let mut s = HandStats::default();
        s.update(&step(&still, &carried, "WAIT 8"));
        assert_eq!(s, HandStats::default());
    }

    /// An evaluation visit sums its steps.
    #[test]
    fn stats_add_up() {
        let mut a = HandStats { fires_hand_out: 2, fires_toward: 1, ..HandStats::default() };
        a.out.e = 1;
        let mut b = HandStats { fires_hand_out: 1, ..HandStats::default() };
        b.out.e = 2;
        b.killed.n = 1;
        a += b;
        assert_eq!((a.out.e, a.killed.n, a.fires_hand_out, a.fires_toward), (3, 1, 3, 1));
        let names: Vec<_> = a.fields().iter().map(|&(n, _)| n).collect();
        assert_eq!(names.len(), 18);
        assert_eq!(a.fields()[3], ("out_e", 3));
    }
}

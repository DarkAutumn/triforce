//! Wallmaster hands against Link's fire, per room visit (2.0.4.0, T1; the owner, Dec 8, on 2.0.3.0's 7:0x0d: "link
//! always shoots fire south, even when he's been knocked into a position that means the wallmasters are coming from
//! the east instead of the south"): which walls the hands came out of and which side they came at Link from, which
//! way Link's fires went, and which side's hands a fire went toward. The chain record's `hand_<field>` and an
//! evaluation visit's (`run_stats` `hands`).
//!
//! The game's rules (zelda-asm `c/bank4/wallmaster.c`, `c/bank1/bomb-candle-wield.c`):
//! - a hand comes out when its ObjState goes 0 -> 1 (asm:Wallmaster_Update), inside the wall Link stands flush
//!   with; its trip (`Wallmaster_ObjStep`, `$412` + slot) is a row of 8 steps whose row says the wall: `$00-$0F` the
//!   left wall, `$10-$1F` the right, `$20-$2F` the top, `$30-$3F` the bottom (asm:Wallmaster_CalcStartPosition:
//!   `Steps_TopBottomWalls` `$20`, `Steps_FarWall` `$10`, `Steps_OtherWay` `$08`, at most 7 steps on). It starts
//!   `$24` or `$32` pixels along the wall from Link and `$20` across (inside the wall), comes 2 squares out onto his
//!   line, then 3 along the wall toward where he stood: a hand of the W wall comes at Link along the W wall, from N
//!   or S of him. A trip that ends without Link sets ObjState 0, and the next frame the hand comes out again if Link
//!   stands flush and the shared timer has run out: inside one step that is a trip restarted
//!   (`Wallmaster_ObjTilesCrossed`, `$41F` + slot, back to 0) with ObjState 1 at both ends;
//! - a fire is slot `$10` or `$11` taking ObjState `$21` (moving) or `$22` (burning) (asm:Candle_Wield), its
//!   direction its ObjDir (Link's facing);
//! - a hand that dies takes ObjMetastate `$10` and up (the death's sparkle) and then stops being ObjType `$27` (a
//!   drop or nothing); one that ends its trip without Link goes back to state 0, alive.
//!
//! A step is counted only inside one room (a capture's carry, a room change, counts nothing), and only while a
//! Wallmaster is in the room; a hand is counted killed only on a step that ends in play (not Link's death).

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
/// `Wallmaster_ObjTilesCrossed`: squares of its trip crossed, 0 when it comes out.
const TILES_CROSSED: usize = 0x41F;
/// GameMode, and its value in play.
const GAME_MODE: usize = 0x12;
const PLAY: u8 = 5;
/// ObjMetastate: `$10` and up, the monster is dying (the death's sparkle; `game::wallmaster_to_come`).
const OBJ_METASTATE: usize = 0x405;
const DYING: u8 = 0x10;
/// Monster slots.
const MONSTERS: std::ops::RangeInclusive<usize> = 0x01..=0x0B;
/// The candle's fire slots, and a fire's states (asm:Candle_Wield `FireState_Moving`; `FireState_Standing`).
const FIRE_SLOTS: [usize; 2] = [0x10, 0x11];
const FIRE_MOVING: u8 = 0x21;
const FIRE_STANDING: u8 = 0x22;
/// How far (pixels, on each axis) an out hand may be from Link for a fire to go toward it: the farthest a hand
/// starts from him (`$32` along the wall, `$20` across) and a square more.
pub const REACH: i32 = 0x40;

/// The wall a hand's trip step comes out of (`Wallmaster_ObjStep` bits 4-5).
pub fn hand_wall(step: u8) -> Direction {
    match (step >> 4) & 3 {
        0 => Direction::W,
        1 => Direction::E,
        2 => Direction::N,
        _ => Direction::S,
    }
}

/// The side a hand on trip `step` comes at Link from (asm:Wallmaster_CalcStartPosition): it starts on the side of
/// Link he faces when he faces the wall's decreasing way (up along a side wall, left along the top or bottom), and the
/// trip then runs the other way (`Steps_OtherWay` `$08`, bit 3 of the step all trip long); else on the increasing
/// side. So a side wall's hand comes from N (`$08` set) or S, a top or bottom wall's from W or E.
pub fn trip_side(step: u8) -> Direction {
    let other_way = step & 0x08 != 0;
    match (hand_wall(step), other_way) {
        (Direction::W | Direction::E, true) => Direction::N,
        (Direction::W | Direction::E, false) => Direction::S,
        (_, true) => Direction::W,
        (_, false) => Direction::E,
    }
}

/// The side something `(dx, dy)` pixels from Link is on, by the longer axis (`Direction::None` on a diagonal or on
/// him).
pub fn side_of(dx: i32, dy: i32) -> Direction {
    match (dx.abs().cmp(&dy.abs()), dx.signum(), dy.signum()) {
        (std::cmp::Ordering::Greater, 1, _) => Direction::E,
        (std::cmp::Ordering::Greater, _, _) => Direction::W,
        (std::cmp::Ordering::Less, _, 1) => Direction::S,
        (std::cmp::Ordering::Less, _, _) => Direction::N,
        _ => Direction::None,
    }
}

/// Slot `s`'s offset from Link (pixels), a hand still inside its wall taken at the wall's line (X `$20`/`$D0`, Y
/// `$5D`/`$BD`, where it comes out onto Link's line): its side along the wall, not into the wall, whatever Link's
/// steps toward it.
fn hand_offset(ram: &[u8], s: usize) -> (i32, i32) {
    let (mut x, mut y) = (ram[OBJ_X + s], ram[OBJ_Y + s]);
    match hand_wall(ram[WALLMASTER_STEP + s]) {
        Direction::W => x = x.max(0x20),
        Direction::E => x = x.min(0xD0),
        Direction::N => y = y.max(0x5D),
        _ => y = y.min(0xBD),
    }
    (i32::from(x) - i32::from(ram[OBJ_X]), i32::from(y) - i32::from(ram[OBJ_Y]))
}

fn is_fire(state: u8) -> bool {
    matches!(state, FIRE_MOVING | FIRE_STANDING)
}

fn alive(ram: &[u8], s: usize) -> bool {
    ram[OBJ_TYPE + s] == enemy::WALLMASTER && ram[OBJ_METASTATE + s] < DYING
}

fn side_bit(d: Direction) -> u8 {
    match d {
        Direction::N => 1,
        Direction::S => 2,
        Direction::W => 4,
        Direction::E => 8,
        _ => 0,
    }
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
    /// Hands that came out (a trip begun), by the wall they came out of, and by the side they came at Link from
    /// ([`trip_side`]).
    pub out: Sides,
    pub from: Sides,
    /// Hands killed, by the wall they came out of.
    pub killed: Sides,
    /// Fires made while a Wallmaster was in the room, by direction.
    pub fires: Sides,
    /// Of those fires, the ones made on a step a hand was out in, the ones of them with such a hand near Link, and by
    /// direction the ones toward the side a near hand stood on ([`HandStats::update`]).
    pub fires_hand_out: u32,
    pub fires_hand_near: u32,
    pub toward: Sides,
}

impl HandStats {
    /// The hands already out of the wall in `state` (none on a door's entry but the one its step brought out: a
    /// room's Wallmasters are made in state 0, asm:Wallmaster_Update): a visit's first count, as the step entering a
    /// room counts nothing ([`Self::update`]). A start inside the room (a flush start) counts the hands its walk
    /// brought out.
    pub fn entering(state: &crate::game::GameView) -> HandStats {
        let ram = state.ram();
        let mut stats = HandStats::default();
        if ram[GAME_MODE] != PLAY {
            return stats;
        }
        for s in MONSTERS.filter(|&s| alive(ram, s) && ram[OBJ_STATE + s] == 1) {
            stats.out.add(hand_wall(ram[WALLMASTER_STEP + s]));
            stats.from.add(trip_side(ram[WALLMASTER_STEP + s]));
        }
        stats
    }

    /// Counts one step.
    pub fn update(&mut self, change: &Change) {
        let (prev, curr) = (change.previous.ram(), change.state.ram());
        if change.previous.full_location() != change.state.full_location() || !MONSTERS.clone().any(|s| alive(prev, s))
        {
            return;
        }
        // The hands a fire of this step may go toward: those out as it began (by where they stood then, within
        // REACH), and those that came out during it (by their trip: a hand comes out within REACH of Link). The
        // order of a fire and a hand coming out inside one step is not seen; a hand comes out of the wall Link stands
        // flush with, the fire goes out ahead of him.
        let (mut any_out, mut near) = (false, 0u8);
        for s in MONSTERS {
            if !alive(prev, s) {
                continue;
            }
            let was_out = prev[OBJ_STATE + s] == 1;
            if was_out {
                any_out = true;
                let (dx, dy) = hand_offset(prev, s);
                if dx.abs() <= REACH && dy.abs() <= REACH {
                    near |= side_bit(side_of(dx, dy));
                }
                if !alive(curr, s) && curr[GAME_MODE] == PLAY {
                    self.killed.add(hand_wall(prev[WALLMASTER_STEP + s]));
                }
            }
            let came_out = alive(curr, s)
                && curr[OBJ_STATE + s] == 1
                && (!was_out || curr[TILES_CROSSED + s] < prev[TILES_CROSSED + s]);
            if came_out {
                let step = curr[WALLMASTER_STEP + s];
                self.out.add(hand_wall(step));
                self.from.add(trip_side(step));
                any_out = true;
                near |= side_bit(trip_side(step));
            }
        }
        for s in FIRE_SLOTS {
            if is_fire(prev[OBJ_STATE + s]) || !is_fire(curr[OBJ_STATE + s]) {
                continue;
            }
            let dir = Direction::from_ram_value(curr[OBJ_DIR + s]);
            self.fires.add(dir);
            if any_out {
                self.fires_hand_out += 1;
                self.fires_hand_near += u32::from(near != 0);
                if near & side_bit(dir) != 0 {
                    self.toward.add(dir);
                }
            }
        }
    }

    /// `{out_n, out_s, out_w, out_e, from_n, from_s, from_w, from_e, killed_n, killed_s, killed_w, killed_e,
    /// fires_n, fires_s, fires_w, fires_e, fires_hand_out, fires_hand_near, toward_n, toward_s, toward_w, toward_e}`.
    pub fn fields(&self) -> [(&'static str, u32); 22] {
        let (o, a, k, f, t) = (self.out, self.from, self.killed, self.fires, self.toward);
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
            ("fires_hand_near", self.fires_hand_near),
            ("toward_n", t.n),
            ("toward_s", t.s),
            ("toward_w", t.w),
            ("toward_e", t.e),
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
        self.fires_hand_near += o.fires_hand_near;
        self.toward += o.toward;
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

    /// Slot `s`'s hand out on its trip `step` (its row the wall) at (x, y), `tiles` squares crossed.
    fn out(r: &mut [u8; RAM_SIZE], s: usize, step: u8, tiles: u8, x: u8, y: u8) {
        (r[OBJ_STATE + s], r[WALLMASTER_STEP + s], r[TILES_CROSSED + s], r[OBJ_X + s], r[OBJ_Y + s]) =
            (1, step, tiles, x, y);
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
            split: None,
            swing: None,
            wand: None,
            count: None,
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

    /// Out of a wall, the longer axis of a hand's offset says where it stands.
    #[test]
    fn the_side_a_hand_stands_on() {
        assert_eq!(side_of(-0x20, 0x24), Direction::S);
        assert_eq!(side_of(0x32, -0x20), Direction::E);
        assert_eq!(side_of(-0x10, 0), Direction::W);
        assert_eq!(side_of(0, -0x08), Direction::N);
        assert_eq!(side_of(0, 0), Direction::None);
        assert_eq!(side_of(0x10, 0x10), Direction::None);
    }

    /// asm:Wallmaster_CalcStartPosition: Link facing up along a side wall (left along the top or bottom) gets the hand
    /// on that side, its trip `Steps_OtherWay` (`+$08`); otherwise on the down (right) side. Whatever the squares
    /// crossed (up to 7).
    #[test]
    fn a_trip_names_the_side_the_hand_comes_from() {
        for (base, side) in [
            (0x00, Direction::S),
            (0x08, Direction::N),
            (0x10, Direction::S),
            (0x18, Direction::N),
            (0x20, Direction::E),
            (0x28, Direction::W),
            (0x30, Direction::E),
            (0x38, Direction::W),
        ] {
            assert_eq!((trip_side(base), trip_side(base + 7)), (side, side), "step {base:#04x}");
        }
    }

    /// 2.0.3.0's line in 7x0d: Link at the W wall below the door, a hand of the W wall coming up it from the S, the
    /// fire laid S on its way; a fire N then is away from it, and a fire with no hand out counts only by direction.
    #[test]
    fn hands_and_fires_are_counted_by_wall_side_and_direction() {
        let still = room(0x20, 0x8E);
        let mut emerged = still;
        out(&mut emerged, 8, 0x00, 0, 0x00, 0xB2);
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
        assert_eq!((s.fires_hand_out, s.toward), (2, Sides { s: 1, ..Sides::default() }));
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

    /// A fire goes toward a hand only on the side it stands on and near Link: a W wall's hand at the far end of the
    /// room, a little below Link's row, is no hand a fire S from the E column goes toward; one a square W of him on his
    /// row is one a fire W goes toward (not along its wall, N or S).
    #[test]
    fn a_fire_goes_toward_a_near_hand_on_its_side() {
        let mut far = room(0xD0, 0x8D);
        out(&mut far, 4, 0x06, 6, 0x20, 0x90);
        let mut fired = far;
        fire(&mut fired, 0x10, Direction::S);
        let mut s = HandStats::default();
        s.update(&step(&far, &fired, "CANDLE S"));
        assert_eq!((s.fires_hand_out, s.fires_hand_near, s.toward), (1, 0, Sides::default()));
        let mut level = room(0x30, 0x8D);
        out(&mut level, 4, 0x02, 2, 0x20, 0x8D);
        let mut west = level;
        fire(&mut west, 0x10, Direction::W);
        s.update(&step(&level, &west, "CANDLE W"));
        assert_eq!((s.fires_hand_near, s.toward), (1, Sides { w: 1, ..Sides::default() }));
    }

    /// A hand still inside its wall is taken at the wall's line: Link stepped down the W wall toward a hand coming
    /// out of it below him (`$12` along, `$20` across) has it S of him, not W; a fire S goes toward it, a fire W into
    /// the wall does not.
    #[test]
    fn a_hand_inside_its_wall_is_along_the_wall() {
        let mut walked = room(0x20, 0xA0);
        out(&mut walked, 5, 0x00, 0, 0x00, 0xB2);
        let (mut south, mut west) = (walked, walked);
        fire(&mut south, 0x10, Direction::S);
        fire(&mut west, 0x10, Direction::W);
        let mut s = HandStats::default();
        s.update(&step(&walked, &south, "CANDLE S"));
        s.update(&step(&walked, &west, "CANDLE W"));
        assert_eq!(s.toward, Sides { s: 1, ..Sides::default() });
    }

    /// `REACH` on both axes: a hand `$40` pixels off counts as near, `$41` does not.
    #[test]
    fn reach_is_inclusive() {
        for (x, near) in [(0x30 + 0x40, 1), (0x30 + 0x41, 0)] {
            let mut r = room(0x30, 0x5D);
            out(&mut r, 4, 0x20, 3, x, 0x5D);
            let mut fired = r;
            fire(&mut fired, 0x10, Direction::E);
            let mut s = HandStats::default();
            s.update(&step(&r, &fired, "CANDLE E"));
            assert_eq!((s.fires_hand_near, s.toward.e), (near, near), "x {x:#04x}");
        }
    }

    /// A fire on the step a hand comes out goes toward that hand's side (by its trip): the order inside the step is
    /// not seen. Hands already out where a visit begins count as come out ([`HandStats::entering`]); none outside
    /// play.
    #[test]
    fn a_hand_out_during_the_step_and_hands_out_on_entry() {
        let still = room(0x20, 0x88);
        let mut both = still;
        out(&mut both, 7, 0x08, 0, 0x03, 0x64);
        fire(&mut both, 0x11, Direction::N);
        let mut s = HandStats::default();
        s.update(&step(&still, &both, "CANDLE N"));
        assert_eq!((s.out.w, s.from.n, s.fires_hand_out, s.fires_hand_near, s.toward.n), (1, 1, 1, 1, 1));
        let mut entered = room(0x20, 0x8D);
        out(&mut entered, 8, 0x00, 0, 0x02, 0xB1);
        let view = GameView::new(&entered, 0, false, MAP.clone());
        let e = HandStats::entering(&view);
        assert_eq!((e.out, e.from), (Sides { w: 1, ..Sides::default() }, Sides { s: 1, ..Sides::default() }));
        entered[GAME_MODE] = 0x0B;
        assert_eq!(HandStats::entering(&GameView::new(&entered, 0, false, MAP.clone())), HandStats::default());
    }

    /// A trip that ends without Link and starts again inside one step (ObjState 1 at both ends, its squares crossed
    /// back to 0) is a hand come out; one going on is not. A hand gone (ObjType no longer `$27`, no sparkle seen) is
    /// killed; slots cleared by Link's death are not.
    #[test]
    fn a_trip_begun_again_and_a_kill_by_type() {
        let mut ending = room(0x20, 0x8D);
        out(&mut ending, 6, 0x06, 6, 0x00, 0xB0);
        let mut again = room(0x20, 0x8D);
        out(&mut again, 6, 0x08, 0, 0x00, 0x69);
        let mut on = ending;
        on[OBJ_Y + 6] = 0xB4;
        let mut s = HandStats::default();
        s.update(&step(&ending, &on, "WAIT 8"));
        assert_eq!(s.out, Sides::default());
        s.update(&step(&ending, &again, "WAIT 8"));
        assert_eq!((s.out, s.from), (Sides { w: 1, ..Sides::default() }, Sides { n: 1, ..Sides::default() }));
        let mut gone = ending;
        gone[OBJ_TYPE + 6] = 0x60;
        s.update(&step(&ending, &gone, "WAIT 8"));
        assert_eq!(s.killed, Sides { w: 1, ..Sides::default() });
        let mut died = gone;
        died[GAME_MODE] = 0x11;
        s.update(&step(&ending, &died, "WAIT 8"));
        assert_eq!(s.killed, Sides { w: 1, ..Sides::default() });
    }

    /// A step that changes rooms (a capture's carry to the level's start, a door) counts nothing.
    #[test]
    fn a_room_change_counts_nothing() {
        let still = room(0xD0, 0x8D);
        let mut carried = still;
        out(&mut carried, 5, 0x10, 0, 0xF0, 0x6B);
        carried[Var::Location.addr() as usize] = 0x79;
        let mut s = HandStats::default();
        s.update(&step(&still, &carried, "WAIT 8"));
        assert_eq!(s, HandStats::default());
    }

    /// An evaluation visit sums its steps.
    #[test]
    fn stats_add_up() {
        let mut a = HandStats { fires_hand_out: 2, ..HandStats::default() };
        a.out.e = 1;
        a.toward.n = 1;
        let mut b = HandStats { fires_hand_out: 1, ..HandStats::default() };
        b.out.e = 2;
        b.killed.n = 1;
        a += b;
        assert_eq!((a.out.e, a.killed.n, a.fires_hand_out, a.toward.n), (3, 1, 3, 1));
        let names: Vec<_> = a.fields().iter().map(|&(n, _)| n).collect();
        assert_eq!(names.len(), 22);
        assert_eq!(a.fields()[3], ("out_e", 3));
    }
}

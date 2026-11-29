//! Clump58 (docs/experiments/round40.md §7e; the owner, Nov 28: "see what happens if you start adding rewards for
//! fighting in the hot zone"): the clump spot, where Darknuts bunch, and what Link does there.
//!
//! The monsters' chase target flips every 0-70 frames between Link's corner and its mirror (255 - X, 255 - Y)
//! (asm:Mode5Play_UpdateWorld@CheckChaseTarget), and a Darknut turns toward it at its grid points
//! (asm:Wanderer_MoveAndTurn). Link and his mirror meet at (127.5, 127.5), so the nearer he stands to it the more of
//! the Darknuts' turns are aimed at him: they come to him instead of being chased. Held at every place of the five
//! fight rooms (3:0x59, 5:0x05, 5:0x64, 8:0x5e, 8:0x3e) by `scripts/experiments/r58_clump_map.py`, the most Darknuts
//! gather around him (80% of the room's most or more within 32 pixels) on the same eight half-squares in the four
//! rooms where they can be reached: [`SPOT_X`] × [`SPOT_Y`] (round40.md §7e "The spot, from the game"). In 5:0x64
//! the block diamond round the stairs covers them and no place gathers them.
//!
//! - [`in_spot`]: Link's corner in the spot.
//! - [`squares_out`]: how far outside it he stands, in 16-pixel squares (0 inside): the potential of
//!   `reward.clump_spot.pull`.
//! - [`darknut_fight`]: a Darknut lives in the room (spawning or walking, not dying).
//! - [`ClumpStats`]: per room visit, the Darknut hits and kills made from the spot and the frames spent in it while
//!   a Darknut lived (the chain record's `clump_<field>`).

use crate::change::Change;
use crate::enums::enemy;
use crate::game::{Enemy, GameView};

/// The spot: Link's corner within these X and Y (inclusive), the half-squares X 120 and 128, Y 117 to 141.
pub const SPOT_X: (i32, i32) = (120, 128);
pub const SPOT_Y: (i32, i32) = (117, 141);
const SQUARE: f64 = 16.0;

pub fn is_darknut(e: &Enemy) -> bool {
    matches!(e.id, enemy::RED_DARKNUT | enemy::BLUE_DARKNUT)
}

fn outside(v: i32, (lo, hi): (i32, i32)) -> i32 {
    (lo - v).max(v - hi).max(0)
}

pub fn in_spot(state: &GameView) -> bool {
    squares_out(state) == 0.0
}

/// Squares (16 pixels) from Link's corner to the spot's nearest point; 0 inside it.
pub fn squares_out(state: &GameView) -> f64 {
    let p = state.link.position;
    f64::from(outside(p.x, SPOT_X)).hypot(f64::from(outside(p.y, SPOT_Y))) / SQUARE
}

/// A Darknut is in the room and not dying (its spawn cloud counts: the fight has begun).
pub fn darknut_fight(state: &GameView) -> bool {
    state.enemies.iter().any(|e| is_darknut(e) && !e.is_dying())
}

fn darknut_hit(change: &Change, slot: u8) -> Option<&Enemy> {
    change.previous.enemy_by_index(slot).or_else(|| change.state.enemy_by_index(slot)).filter(|e| is_darknut(e))
}

/// Darknut hits the step lands (the look-ahead's credited hits, `Change::enemies_hit`: a bomb's on the step that laid
/// it), and the Darknuts that died in it (`Change::observed`).
pub fn darknut_hits(change: &Change) -> u32 {
    let landed = |&&(slot, damage): &&(u8, i32)| damage > 0 && darknut_hit(change, slot).is_some();
    change.enemies_hit.iter().filter(landed).count() as u32
}

/// A Darknut's full health in `Enemy::health`'s units (wooden-sword hits): red 4, blue 8 (asm:Obj_TypeHpPairs).
pub fn full_health(e: &Enemy) -> i32 {
    if e.id == enemy::BLUE_DARKNUT { 8 } else { 4 }
}

/// The Darknuts' worth of health the step's credited hits take: each hit's damage over its Darknut's full health (a
/// Darknut killed by any mix of hits sums to 1).
pub fn darknut_damage(change: &Change) -> f64 {
    change
        .enemies_hit
        .iter()
        .filter(|&&(_, damage)| damage > 0)
        .filter_map(|&(slot, damage)| darknut_hit(change, slot).map(|e| f64::from(damage) / f64::from(full_health(e))))
        .sum()
}

pub fn darknut_kills(change: &Change) -> u32 {
    let darknut = |slot: u8| change.previous.enemy_by_index(slot).is_some_and(is_darknut);
    change.observed.enemies_killed.iter().filter(|&&slot| darknut(slot)).count() as u32
}

/// One room visit's fight from the spot. A step counts by where Link stood when it began (where he decided: a swing
/// or a bomb is made from there); a step that enters a room counts nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClumpStats {
    /// Darknut hits landed, and those from steps begun in the spot.
    pub hits: u32,
    pub spot_hits: u32,
    /// Darknut deaths, and those in steps begun in the spot.
    pub kills: u32,
    pub spot_kills: u32,
    /// Frames of the steps begun while a Darknut lived ([`darknut_fight`]), and of those begun in the spot.
    pub fight_frames: u64,
    pub spot_frames: u64,
}

impl ClumpStats {
    pub fn update(&mut self, change: &Change) {
        if change.entered_room() {
            return;
        }
        let prev = &change.previous;
        let spot = in_spot(prev);
        let (hits, kills) = (darknut_hits(change), darknut_kills(change));
        self.hits += hits;
        self.kills += kills;
        if spot {
            self.spot_hits += hits;
            self.spot_kills += kills;
        }
        if darknut_fight(prev) {
            let frames = u64::from(change.frames + change.menu_frames);
            self.fight_frames += frames;
            if spot {
                self.spot_frames += frames;
            }
        }
    }

    /// `(name, value)` of every field, as the chain record's JSON `clump_<name>`.
    pub fn fields(&self) -> [(&'static str, u64); 6] {
        [
            ("hits", u64::from(self.hits)),
            ("spot_hits", u64::from(self.spot_hits)),
            ("kills", u64::from(self.kills)),
            ("spot_kills", u64::from(self.spot_kills)),
            ("fight_frames", self.fight_frames),
            ("spot_frames", self.spot_frames),
        ]
    }
}

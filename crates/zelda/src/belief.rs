//! The chase target as a player can know it (the 2.0.2.0 observation, schema 11; docs/observation-2.0.2.0.md §5):
//! a belief over `IsChasingOtherTarget` (`$60`), `ChaseLongTimer` (`$4A`) and the stored point, kept by
//! [`crate::watch::Watch`] frame by frame and updated only by what a player sees.
//!
//! **The process** (asm:Mode5Play_UpdateWorld@CheckChaseTarget): while the flag is 0 the target is Link's corner,
//! copied every frame; each world update that finds `ChaseLongTimer` at 0 reloads it with `Random+1 AND 7` (0-7
//! alike, the draw a player never sees) and toggles the flag; on 0 -> 1 the target becomes Link's corner mirrored
//! (X EOR $FF, Y EOR $FF), unless the food moved it first, and stays there until the flag returns to 0. The timer
//! ticks on the frames LongTimerCycle (`$26`, a fixed count from power on: the game's clock, not a draw) wraps
//! (asm:Nmi_Isr@UpdateTimers). Food on the ground in a room whose first monster it attracts is the target on every
//! frame, whatever the flag (asm:Boomerang_UpdateOrFood@CheckMonsterType).
//!
//! **The belief** holds a weight for every (flag, timer) a player cannot rule out, and for flag 1 the point of the
//! flip it came from: the flips run forward exactly as the game runs them, each reload split over its 8 values, and a
//! monster's decision at a grid point ([`crate::watch`]) weighs each target by the chance its rule gives what was seen
//! (asm:Wanderer_MoveAndTurn, asm:Goriya_Update). Nothing of `$4A`, `$60`, `$61` or `$62` is read.

/// The ring of flag-1 rows, one a flip: a flip to 1 is followed by the flip back at most 72 world frames later
/// ([`crate::chase::FLIP_MAX`] + 2), so a row is free again long before the ring comes round to it.
pub const AGES: usize = 80;
/// `ChaseLongTimer` values: `Random+1 AND 7`.
const TIMERS: usize = 8;
/// The weights a flag holds: the timer's 8 values, and a 9th for the timer at 0 that a reload put there on the frame
/// before ([`Belief::frame`]: its next reload is 0 or 4).
const CELLS: usize = TIMERS + 1;
const FRESH: usize = TIMERS;
/// Masses under this are dropped (keeps a long run of evidence from piling up denormals).
const FLOOR: f32 = 1e-9;
/// The chance a decision the watch reads by a rule is not that rule's (a turn it does not model, a rule a monster
/// leaves for a frame): every target keeps at least this much of its weight, so one misread decision does not settle
/// the flag for good.
const SLIP: f32 = 0.02;

/// The belief over the chase target ([`crate::belief`]).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(into = "Saved", try_from = "Saved")]
pub struct Belief {
    /// Flag 0 (chasing Link), timer `t` (index [`FRESH`]: 0, reloaded on the frame before).
    link: [f32; CELLS],
    /// Flag 1 with timer `t`, from the flip of ring row `k`: `other[k][t]`.
    other: [[f32; CELLS]; AGES],
    /// The stored point of ring row `k`.
    point: [(u8, u8); AGES],
    /// The newest ring row.
    head: usize,
}

impl Default for Belief {
    fn default() -> Self {
        Belief { link: [0.0; CELLS], other: [[0.0; CELLS]; AGES], point: [(0, 0); AGES], head: 0 }
    }
}

/// A [`Belief`] as a state file holds it (the watch's section, [`crate::watch::Watch::encode`]): the ring as lists
/// (`serde` knows arrays up to 32 long), every weight bit for bit. Reading refuses a ring of another length and a
/// head outside it.
#[derive(serde::Serialize, serde::Deserialize)]
struct Saved {
    link: [f32; CELLS],
    other: Vec<[f32; CELLS]>,
    point: Vec<(u8, u8)>,
    head: u8,
}

impl From<Belief> for Saved {
    fn from(b: Belief) -> Saved {
        Saved { link: b.link, other: b.other.to_vec(), point: b.point.to_vec(), head: b.head as u8 }
    }
}

impl TryFrom<Saved> for Belief {
    type Error = String;

    fn try_from(s: Saved) -> Result<Belief, String> {
        let head = usize::from(s.head);
        match (<[[f32; CELLS]; AGES]>::try_from(s.other), <[(u8, u8); AGES]>::try_from(s.point)) {
            (Ok(other), Ok(point)) if head < AGES => Ok(Belief { link: s.link, other, point, head }),
            _ => Err(format!("a belief's ring is {AGES} rows with its head among them")),
        }
    }
}

/// The frames until the next flip with `ChaseLongTimer` `timer` and LongTimerCycle `cycle` (the next frame is 1):
/// timer 0 flips on the next frame; timer T on the frame of its T-th tick, the first `cycle + 1` frames away, the
/// others 10 apart ([`crate::chase::flip_frames`]).
pub fn flip_frames(timer: u32, cycle: u8) -> u32 {
    if timer == 0 { 1 } else { u32::from(cycle).min(9) + 1 + 10 * (timer - 1) }
}

/// The share of time the timer spends at each value over the game's run (what a player knows before he has seen a
/// monster decide): 0 for a single frame a reload, any other `t` 10 frames when the reload was above it and about 5.5
/// (the first tick's mean wait) when it was `t`.
fn resting() -> [f32; CELLS] {
    let mut w = [0f32; CELLS];
    w[0] = 1.0;
    for (t, v) in w.iter_mut().enumerate().take(TIMERS).skip(1) {
        *v = (7 - t) as f32 / 8.0 * 10.0 + 5.5 / 8.0;
    }
    let total: f32 = w.iter().sum();
    w.map(|v| v / total)
}

/// The weights a flip leaves at each timer: `drawn` from a timer that ticked to 0, reloaded from `Random+1 AND 7`
/// (0-7 alike); `again` from a reload of 0 on the frame before, whose next reload is 0 or 4 alike (the register shifts
/// one bit a frame, asm:Nmi_Isr@ScrambleRandom: `Random+1`'s bits 0-2 are the frame before's bits 1-3, of which bits
/// 1-2 were 0). A reload of 0 is kept apart ([`FRESH`]).
fn reloads(drawn: f32, again: f32) -> [f32; CELLS] {
    let mut w = [drawn / TIMERS as f32; CELLS];
    w[FRESH] = w[0] + again / 2.0;
    w[0] = 0.0;
    w[4] += again / 2.0;
    w
}

impl Belief {
    /// What a player knows on the first frame he watches: either flag alike, the timer as it rests, and for flag 1 the
    /// point Link's corner mirrors to now.
    pub fn start(link: (u8, u8)) -> Belief {
        let mut b = Belief::default();
        let rest = resting();
        for t in 0..CELLS {
            b.link[t] = rest[t] / 2.0;
            b.other[0][t] = rest[t] / 2.0;
        }
        b.point[0] = (link.0 ^ 0xFF, link.1 ^ 0xFF);
        b
    }

    /// One frame of the game: `tick` the NMI ticked the long timers (LongTimerCycle wrapped, no pause or submenu);
    /// `world` the play update ran its world (asm:Mode5Play_UpdateWorld), with `link` Link's corner and `food` the
    /// food the monsters are sent to (if any) as the frame left them.
    pub fn frame(&mut self, tick: bool, world: bool, link: (u8, u8), food: Option<(u8, u8)>) {
        if tick {
            let down = |w: &mut [f32; CELLS]| {
                w[0] += w[1];
                w.copy_within(2..TIMERS, 1);
                w[TIMERS - 1] = 0.0;
            };
            down(&mut self.link);
            self.other.iter_mut().for_each(down);
        }
        if !world {
            // No reload this frame: by the next, the register has shifted on and the reload of 0 tells nothing.
            let fold = |w: &mut [f32; CELLS]| w[0] += std::mem::take(&mut w[FRESH]);
            fold(&mut self.link);
            self.other.iter_mut().for_each(fold);
            return;
        }
        // The timer found at 0 reloads and the flag toggles.
        let take = |w: &mut [f32; CELLS]| (std::mem::take(&mut w[0]), std::mem::take(&mut w[FRESH]));
        let (to_other, to_other_again) = take(&mut self.link);
        let (mut to_link, mut to_link_again) = (0.0, 0.0);
        for w in &mut self.other {
            let (a, b) = take(w);
            (to_link, to_link_again) = (to_link + a, to_link_again + b);
        }
        let target = food.unwrap_or(link);
        if let Some(food) = food {
            self.point = [food; AGES];
        }
        if to_other + to_other_again > 0.0 {
            self.head = (self.head + 1) % AGES;
            self.other[self.head] = reloads(to_other, to_other_again);
            // On 0 -> 1 the target, Link's corner unless the food moved it, is mirrored when its X is still Link's.
            self.point[self.head] = if target.0 == link.0 { (target.0 ^ 0xFF, target.1 ^ 0xFF) } else { target };
        }
        let back = reloads(to_link, to_link_again);
        self.link.iter_mut().zip(back).for_each(|(w, b)| *w += b);
        self.normalize();
    }

    fn normalize(&mut self) {
        let total = self.total();
        if total <= 0.0 {
            return;
        }
        let scale = |w: &mut f32| *w = if *w / total < FLOOR { 0.0 } else { *w / total };
        self.link.iter_mut().for_each(scale);
        self.other.iter_mut().flatten().for_each(scale);
    }

    fn total(&self) -> f32 {
        self.link.iter().sum::<f32>() + self.other.iter().flatten().sum::<f32>()
    }

    /// The flag-1 rows that hold weight: (ring row, its mass).
    fn rows(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.other.iter().enumerate().map(|(k, w)| (k, w.iter().sum::<f32>())).filter(|&(_, m)| m > 0.0)
    }

    /// The expectation of `f` over the targets the belief holds: `flag0` (Link's corner, or the food) for flag 0, each
    /// row's point for flag 1.
    pub fn expect(&self, flag0: (u8, u8), f: impl Fn((u8, u8)) -> f32) -> f32 {
        let mut sum = self.link.iter().sum::<f32>() * f(flag0);
        for (k, m) in self.rows() {
            sum += m * f(self.point[k]);
        }
        sum
    }

    /// Weighs every target by `like` (the chance of what was seen under it, [`SLIP`] at least); evidence no target can
    /// explain (a decision the rules do not cover) changes nothing.
    pub fn weigh(&mut self, flag0: (u8, u8), like: impl Fn((u8, u8)) -> f32) {
        if self.expect(flag0, &like) <= 0.0 {
            return;
        }
        let slipped = |p| SLIP + (1.0 - SLIP) * like(p);
        let l0 = slipped(flag0);
        self.link.iter_mut().for_each(|w| *w *= l0);
        for k in 0..AGES {
            if self.other[k].iter().any(|&w| w > 0.0) {
                let l = slipped(self.point[k]);
                self.other[k].iter_mut().for_each(|w| *w *= l);
            }
        }
        self.normalize();
    }

    /// The chance the monsters are sent to the stored point (flag 1).
    pub fn other(&self) -> f32 {
        self.other.iter().flatten().sum()
    }

    /// The expected frames to the next flip, with LongTimerCycle `cycle` now.
    pub fn flip_expected(&self, cycle: u8) -> f32 {
        let mut by_timer = self.link;
        for w in &self.other {
            by_timer.iter_mut().zip(w).for_each(|(a, b)| *a += b);
        }
        by_timer.iter().enumerate().map(|(t, w)| w * flip_frames((t % TIMERS) as u32, cycle) as f32).sum()
    }

    /// The target the belief favours, `flag0` for flag 0, and its weight (the targets of equal points summed).
    pub fn favoured(&self, flag0: (u8, u8)) -> ((u8, u8), f32) {
        // Every target with its weight, flag 0's first.
        let mut held = [(flag0, 0.0); AGES + 1];
        held[0].1 = self.link.iter().sum::<f32>();
        let mut n = 1;
        for (k, m) in self.rows() {
            held[n] = (self.point[k], m);
            n += 1;
        }
        let held = &held[..n];
        let mass = |p: (u8, u8)| held.iter().filter(|(q, _)| *q == p).map(|(_, m)| m).sum::<f32>();
        let mut best = (flag0, mass(flag0));
        for (i, &(p, _)) in held.iter().enumerate().skip(1) {
            if held[..i].iter().any(|&(q, _)| q == p) {
                continue;
            }
            let m = mass(p);
            if m > best.1 {
                best = (p, m);
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flips_run_forward_and_a_seen_turn_settles_the_flag() {
        let link = (0x40, 0x8D);
        let mut b = Belief::start(link);
        assert!((b.other() - 0.5).abs() < 1e-6);
        // Run a long stretch of world frames, the ticks every 10: either flag stays half likely, the expected flip
        // within the longest reload.
        for f in 0..400 {
            b.frame(f % 10 == 0, true, link, None);
        }
        assert!((b.other() - 0.5).abs() < 0.05, "{}", b.other());
        assert!(b.flip_expected(5) > 1.0 && b.flip_expected(5) < 70.0);
        // A monster's decision only flag 0 explains: flag 1 keeps only the slip's share, the favoured target is Link.
        b.weigh(link, |t| f32::from(t == link));
        assert!(b.other() < SLIP, "{}", b.other());
        let (target, mass) = b.favoured(link);
        assert!(target == link && mass > 1.0 - SLIP, "{target:?} {mass}");
        // Two such decisions in a row: surer.
        b.weigh(link, |t| f32::from(t == link));
        assert!(b.other() < SLIP * SLIP * 2.0);
        // Right after a flip to 1 seen (only the mirror explains the next decision): the mirror favoured.
        let mut b = Belief::start(link);
        b.weigh(link, |t| f32::from(t != link));
        assert!(b.other() > 1.0 - SLIP);
        assert_eq!(b.favoured(link).0, (0x40 ^ 0xFF, 0x8D ^ 0xFF));
    }

    /// Equal points weigh together, wherever they stand in the ring, Link's own among them; a tie stays with flag 0,
    /// then with the earlier row.
    #[test]
    fn the_favoured_target_sums_equal_points_and_keeps_the_first_of_a_tie() {
        let (link, p, q) = ((0x40, 0x8D), (0x10, 0x5D), (0x90, 0x6D));
        let belief = |own: f32, rows: &[((u8, u8), f32)]| {
            let mut b = Belief::default();
            b.link[3] = own;
            for (k, &(point, weight)) in rows.iter().enumerate() {
                (b.point[2 * k + 1], b.other[2 * k + 1][5]) = (point, weight);
            }
            b.favoured(link)
        };
        assert_eq!(belief(0.375, &[(p, 0.25), (q, 0.125), (p, 0.25)]), (p, 0.5));
        assert_eq!(belief(0.25, &[(p, 0.375), (link, 0.25), (q, 0.125)]), (link, 0.5));
        assert_eq!(belief(0.5, &[(p, 0.5)]), (link, 0.5));
        assert_eq!(belief(0.0, &[(q, 0.5), (p, 0.5)]), (q, 0.5));
    }

    #[test]
    fn a_flip_to_one_mirrors_link_and_food_is_the_target_whatever_the_flag() {
        let link = (0x30, 0x5D);
        let mut b = Belief::start(link);
        b.weigh(link, |t| f32::from(t == link));
        // Timer known 0 at flag 0 is not reachable from the start alone; run until a flip is possible and see the
        // new rows' point.
        for f in 0..200 {
            b.frame(f % 10 == 0, true, link, None);
        }
        let mirror = (0x30 ^ 0xFF, 0x5D ^ 0xFF);
        assert!(b.rows().all(|(k, _)| b.point[k] == mirror));
        // Food out: every target is the food.
        b.frame(false, true, link, Some((0x80, 0x90)));
        assert!(b.rows().all(|(k, _)| b.point[k] == (0x80, 0x90)));
        assert_eq!(b.favoured((0x80, 0x90)).0, (0x80, 0x90));
        assert!(b.favoured((0x80, 0x90)).1 > 1.0 - 1e-5);
    }

    #[test]
    fn no_flip_without_the_world_and_no_tick_without_the_nmi() {
        let link = (0x30, 0x5D);
        let mut b = Belief::start(link);
        let before = b.clone();
        b.frame(false, false, link, None);
        assert_eq!(b, before);
        // Ticks alone move the timers down, flips wait for a world frame.
        for _ in 0..10 {
            b.frame(true, false, link, None);
        }
        assert!((b.link[0] + b.other.iter().map(|w| w[0]).sum::<f32>() - 1.0).abs() < 1e-5);
        // Every weight flips, each flag's reloads alike over 0-7: an eighth of it at 0 again, the flags swapped.
        let (link0, other0) = (b.link.iter().sum::<f32>(), b.other());
        b.frame(false, true, link, None);
        let fresh = |b: &Belief| b.link[FRESH] + b.other.iter().map(|w| w[FRESH]).sum::<f32>();
        assert!((fresh(&b) - 1.0 / 8.0).abs() < 1e-5);
        assert!((b.other() - link0).abs() < 1e-5 && (b.link.iter().sum::<f32>() - other0).abs() < 1e-5);
        // Those flip again on the next world frame and reload 0 or 4 alike (the register shifted one bit): half of
        // them at 0 again, half at 4; none of the other reloads.
        let at4 = b.link[4] + b.other.iter().map(|w| w[4]).sum::<f32>();
        b.frame(false, true, link, None);
        assert!((fresh(&b) - 1.0 / 16.0).abs() < 1e-5, "{}", fresh(&b));
        assert!((b.link[4] + b.other.iter().map(|w| w[4]).sum::<f32>() - at4 - 1.0 / 16.0).abs() < 1e-5);
        // A frame without the world in between: the register shifted on, the next reload is any again.
        b.frame(false, false, link, None);
        assert_eq!(fresh(&b), 0.0);
    }

    #[test]
    fn a_saved_belief_reads_back_bit_for_bit_and_a_ring_out_of_shape_is_refused() {
        let link = (0x40, 0x8D);
        let mut b = Belief::start(link);
        for f in 0..300 {
            b.frame(f % 10 == 0, true, link, None);
        }
        assert!(b.head > 0 && b.rows().count() > 1);
        let bytes = postcard::to_allocvec(&b).unwrap();
        assert_eq!(postcard::from_bytes::<Belief>(&bytes).unwrap(), b);
        let mut saved = Saved::from(b.clone());
        saved.head = AGES as u8;
        assert!(Belief::try_from(saved).is_err());
        let mut saved = Saved::from(b.clone());
        saved.other.pop();
        assert!(Belief::try_from(saved).is_err());
        let mut saved = Saved::from(b);
        saved.point.push((0, 0));
        assert!(postcard::from_bytes::<Belief>(&postcard::to_allocvec(&saved).unwrap()).is_err());
    }
}

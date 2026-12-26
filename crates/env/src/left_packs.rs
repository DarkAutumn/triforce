//! A task's narrowed `drops-left` (`drops_left_narrow`): the packs of bombs Link should have gone back for, judged where
//! they fell, not at the door he leaves by.
//!
//! A dropped pack is **owed** from the first decision at which he can walk to it by the target rule's own reach test
//! ([`walk_distance`]) with ticks enough for that walk and a margin; how long the walk is then is kept with it. It stays
//! owed until he takes it, whether it still lies when he leaves or has gone by itself: waiting it out buys nothing, and
//! walking away does not make it far. One that goes by itself while the room is still to be fought for costs the price alone,
//! never the room: nothing he does after it could win the room back. A pack he never could reach (behind water or a block) or that falls in the step he
//! leaves by is not owed. Live monsters and traps are not read. What an owed pack costs as he leaves by the right exit
//! goes by his own bombs then ([`LeftPacks::ends`], [`LeftPacks::priced`]).

use crate::objective::{packs_left, walk_distance};
use zelda::Change;
use zelda::enums::{MapLocation, item};
use zelda::game::{GameView, Item};
use zelda::objectives::{Objective, ObjectiveKind};
use zelda::room::Target;

/// The most of his own bombs Link may hold for an owed pack to end the episode unless the task names another number
/// (`drops_left_bag`), so that all four of it fit in the bag.
pub const NARROW_BAG: i32 = 4;
/// The frames a pack must have left beyond Link's walk to it.
pub const NARROW_MARGIN_FRAMES: f64 = 30.0;
/// The frames a dropped item's lifetime tick lasts (`ITEM_TIMER` counts down every other frame).
pub const FRAMES_PER_ITEM_TICK: f64 = 2.0;

/// The rule's numbers ([`crate::config::SpecialistConfig::narrow_drops`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NarrowDrops {
    /// `drops_left_bag`: the most of his own bombs Link holds for an owed pack to end the episode.
    pub bag: i32,
    /// `drops_left_far`: the longest walk to such a pack, in tiles; None: any.
    pub far: Option<i32>,
}

#[derive(Clone, Copy, Debug)]
struct Pack {
    slot: i8,
    /// Its lifetime when last seen: a longer one in the same slot is another pack.
    timer: u8,
    /// Link's walk to it when it became owed, in tiles.
    walk: i32,
    /// It went by itself.
    expired: bool,
    /// It did so in a fight.
    fought: bool,
}

/// The packs owed in the room Link is in. [`LeftPacks::step`] sees every step.
#[derive(Clone, Debug)]
pub struct LeftPacks {
    rule: NarrowDrops,
    room: Option<MapLocation>,
    /// His bombs at the last state seen, all and his own, and the frames since.
    bombs: (i32, i32),
    frames: f64,
    packs: Vec<Pack>,
}

impl LeftPacks {
    pub fn new(rule: NarrowDrops) -> LeftPacks {
        LeftPacks { rule, room: None, bombs: (0, 0), frames: 0.0, packs: Vec::new() }
    }

    pub fn clear(&mut self) {
        self.room = None;
        self.packs.clear();
    }

    /// The state `change` starts from, with its objective, and whether the step takes a pack on its way out.
    pub fn step(&mut self, change: &Change, objective: &Objective) {
        let state = &change.previous;
        let bombs = (state.bombs(), objective.own_bombs);
        let room = state.full_location();
        if self.room != Some(room) {
            self.room = Some(room);
            self.packs.clear();
        }
        let rose = bombs.0 > self.bombs.0 || bombs.1 > self.bombs.1;
        let frames = std::mem::replace(&mut self.frames, f64::from(change.frames));
        self.bombs = bombs;
        self.packs.retain_mut(|pack| {
            if pack.expired {
                return true;
            }
            let lies = |it: &&Item| it.id == item::BOMBS && it.index == pack.slot && it.timer <= pack.timer;
            if let Some(it) = state.items.iter().find(lies) {
                pack.timer = it.timer;
                return true;
            }
            // Gone with life left it was taken, whatever his bag shows; in its last ticks only if his bombs rose.
            if rose || f64::from(pack.timer) * FRAMES_PER_ITEM_TICK > frames {
                return false;
            }
            (pack.expired, pack.fought) = (true, objective.kind == ObjectiveKind::Fight);
            true
        });
        for it in packs_left(state, objective.own_bombs) {
            if self.packs.iter().any(|p| !p.expired && p.slot == it.index) {
                continue;
            }
            if let Some(walk) = reach(state, objective, it) {
                self.packs.push(Pack { slot: it.index, timer: it.timer, walk, expired: false, fought: false });
            }
        }
        // Taken on the way out: the one nearest him.
        if change.state.full_location() != room && change.state.bombs() > bombs.0 {
            let near = state.items.iter().filter(|it| self.packs.iter().any(|p| !p.expired && p.slot == it.index));
            if let Some(slot) = near.min_by(|a, b| a.distance.total_cmp(&b.distance)).map(|it| it.index) {
                self.packs.retain(|p| p.expired || p.slot != slot);
            }
        }
    }

    /// Whether leaving the room now ends the episode.
    pub fn ends(&self) -> bool {
        self.bombs.1 <= self.rule.bag && self.packs.iter().any(|p| !self.lets_by(p))
    }

    /// The packs `drops_left_price` charges for if he leaves now: at one bomb more than the bag every one owed, below that
    /// those that were beyond `far` or went in a fight.
    pub fn priced(&self) -> usize {
        match self.bombs.1 - self.rule.bag {
            ..=0 => self.packs.iter().filter(|p| self.lets_by(p)).count(),
            1 => self.packs.len(),
            _ => 0,
        }
    }

    fn lets_by(&self, pack: &Pack) -> bool {
        pack.fought || self.rule.far.is_some_and(|far| pack.walk > far)
    }
}

/// Link's walk to `it`, in tiles, if he can walk there and has the ticks: ticks × [`FRAMES_PER_ITEM_TICK`] ≥ tiles ×
/// `zelda::aimless::FRAMES_PER_TILE` + [`NARROW_MARGIN_FRAMES`].
fn reach(state: &GameView, objective: &Objective, it: &Item) -> Option<i32> {
    let tiles: Vec<Target> = it.take_tiles(state.link_bounds()).into_iter().map(Target::Tile).collect();
    walk_distance(state, objective, &tiles).filter(|&walk| {
        f64::from(it.timer) * FRAMES_PER_ITEM_TICK
            >= f64::from(walk) * zelda::aimless::FRAMES_PER_TILE + NARROW_MARGIN_FRAMES
    })
}

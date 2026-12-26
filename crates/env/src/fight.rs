//! `reward.decay_beyond_health` (docs/wand-swing-study.md 6.4): a room's combat rewards decay by the health Link took
//! beyond what its monsters came in with, not by the hits he made. A long fight pays its last monster as its first; what
//! splits off a monster or comes back after it pays less with every hit, all of it together about one hit more.
//!
//! What a room came in with is the health of the **first monster in each of its object slots**, over the whole episode:
//! one that comes back in its slot (a Leever, a Zora, a Moblin from the edge, a room entered again) adds nothing, nor does
//! a Vire's Keese or a Zol's Gel. A monster of health 0 counts as one unit, as a swing's pay counts it.

use std::collections::HashMap;
use zelda::enums::{MapLocation, enemy};
use zelda::game::GameView;

/// Object slots; 1 to 11 hold monsters.
const SLOTS: usize = 12;

/// The first monster seen in a slot: its type, the most health it was seen with in units of `$10`, and whether it is
/// gone, so that whatever stands in the slot from then on is another.
#[derive(Clone, Copy, Debug)]
struct First {
    id: u8,
    health: i32,
    gone: bool,
}

#[derive(Clone, Debug, Default)]
struct Room {
    first: [Option<First>; SLOTS],
    /// The health Link's weapons took there, in units.
    taken: i32,
}

/// Every room of the episode.
#[derive(Clone, Debug, Default)]
pub struct Fights(HashMap<MapLocation, Room>);

impl Fights {
    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// Notes the monsters `state` shows. Called with every state, or a monster gone and back between two would pass for
    /// the same: it adds nothing either way.
    pub fn see(&mut self, state: &GameView) {
        let room = self.0.entry(state.full_location()).or_default();
        for (slot, first) in room.first.iter_mut().enumerate().skip(1) {
            let there = state.enemy_by_index(slot as u8).filter(|e| !e.is_dying());
            match (first, there) {
                (Some(first), Some(e)) if !first.gone && first.id == e.id => first.health = first.health.max(e.health),
                (Some(first), _) => first.gone = true,
                (first @ None, Some(e)) if !enemy::is_split_child(e.id) => {
                    *first = Some(First { id: e.id, health: e.health.max(1), gone: false });
                }
                _ => {}
            }
        }
    }

    /// `hits` ((slot, units)) were observed in `room`: what landed there, whoever was paid for it and when. A monster that
    /// left by itself is among them: what it came in with can't be earned any more. (A Zora's dive never is.)
    pub fn take(&mut self, room: MapLocation, hits: &[(u8, i32)]) {
        self.0.entry(room).or_default().taken += hits.iter().map(|&(_, units)| units.max(1)).sum::<i32>();
    }

    /// What a combat reward in `room` is worth now: 1 while less health was taken than came in; then a half, and half of
    /// that again for every further `hit` units, a hit of the sword Link holds.
    pub fn decay(&self, room: MapLocation, hit: i32) -> f64 {
        let Some(room) = self.0.get(&room) else { return 1.0 };
        let beyond = room.taken - room.first.iter().flatten().map(|m| m.health).sum::<i32>();
        if beyond < 0 || room.taken == 0 { 1.0 } else { 0.5f64.powf(1.0 + f64::from(beyond) / f64::from(hit)) }
    }
}

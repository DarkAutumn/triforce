//! The bombs a route needs, step by step, and the numbers that follow from them (routes.yaml `bomb_rules:
//! {by_need: true}`, the 100% route's; the owner, Dec 25: "if the changed route needs more bombs reserved, that should
//! change the numbers automatically [...] do something sensible without my input and we'll see how it plays out").
//! docs/routes/hundred.md "The bomb numbers" has the reasoning and the table.
//!
//! Counted backwards from the route's end, along each way of the run-time clips switch:
//!
//! - **What a step costs**: one bomb for a wall it opens ([`crate::wall_fights::wall_steps`]; open from both sides
//!   after that), [`BOSS_BOMBS`] for a Dodongo or a Manhandla it fights, and one to spare in each dungeon that costs
//!   any, charged at the last step there that does.
//! - **A sure source** pays some of it back: a room whose bombs the step takes ([`ROOM_BOMBS`]) where they lie in the
//!   open or the plan kills the room anyway (`clear: true`), and the more-bombs man, who fills the bag. Drops and a
//!   room fought only when Link is short (9:0x16's Patra) are never counted on.
//! - **The need** at a step is what Link must come in with so that every later bomb is there when it is due, never
//!   more than the bag holds there; what the bag cannot hold is `short`, for a drop on the way to make up.
//! - **The reserve** is the need, and BOMB is no weapon at or below it; where the step fights the Dodongo or the
//!   Manhandla the bombs were kept for, it is what the steps after need, and once a room's own bombs are taken it is
//!   the need without them (`GameCompletion::bomb_reserve`).
//! - **The floor** of a room whose bombs the step may take is the need there without them: he fights for them with
//!   fewer.

use crate::MapLocation;
use crate::game_map::{GameMap, RouteStep, StepClear, TreasureRule};
use crate::objectives::{ROOM_BOMBS, WAYPOINT_BOMB_UPGRADE};
use crate::wall_fights::{WallExit, wall_steps};
use std::collections::{HashMap, HashSet};

/// What a fought Dodongo or Manhandla takes (docs/decisions.md, Dungeons 2 and 3: "2 before Dodongo are enough", "2 for
/// Manhandla").
pub const BOSS_BOMBS: u8 = 2;
/// The families whose fights take bombs.
const BOMB_BOSSES: [&str; 2] = ["boss-dodongo", "boss-manhandla"];
/// A drop within reach is always fetched with fewer than this in hand (the owner, Dec 25: "Less than 6 I'm ALWAYS
/// headed back to pick it up"), and with fewer than the need where that is more.
pub const ALWAYS_FETCHED: u8 = 6;

/// One route step's bombs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BombNeed {
    /// The bag's size on entering.
    pub bag: u8,
    /// Bombs the step uses: its wall, its boss.
    pub cost: u8,
    /// The dungeon's spare is charged here.
    pub spare: bool,
    /// The bombs of its room are counted on.
    pub sure: bool,
    /// What Link must hold on entering.
    pub need: u8,
    /// What the steps from here on need beyond the bag.
    pub short: u8,
    /// What a bomb thrown as a weapon must leave.
    pub reserve: u8,
    /// The step may take its room's bombs: he fights for them holding fewer than this.
    pub floor: Option<u8>,
    /// A drop within reach is always fetched holding fewer than this.
    pub fetch: u8,
}

/// The step may take its room's bombs (game.yaml `treasure: bombs`, no `skip`, `refuse` or `clear` on the step).
fn takes_bombs(map: &GameMap, step: &RouteStep) -> bool {
    matches!(step.treasure, TreasureRule::Take | TreasureRule::IfBombsBelow(_))
        && map.get(step.location()).is_some_and(|room| room.treasure.as_deref() == Some("bombs"))
}

/// [`BombNeed`] of each step of `route`; a step both ways of a stretch share has the larger numbers of the two. Empty
/// for a route the map lacks.
pub fn bomb_needs(map: &GameMap, route: &str) -> Vec<BombNeed> {
    let Some(steps) = map.routes.get(route) else { return Vec::new() };
    let walls = wall_steps(map, route);
    let map = map.for_route(route);
    let items = crate::route_items::route_items(map, steps);
    let mut out: Vec<BombNeed> =
        items.iter().map(|held| BombNeed { bag: held.bomb_bag, fetch: ALWAYS_FETCHED, ..Default::default() }).collect();
    for clips in [true, false] {
        let way: Vec<usize> = (0..steps.len()).filter(|&i| steps[i].on_way(clips)).collect();
        let mut cost: HashMap<usize, u8> = HashMap::new();
        for row in &walls {
            if steps[row.index].on_way(clips)
                && row.way.is_none_or(|w| w.clips() == clips)
                && !matches!(row.kind, WallExit::Open { .. })
            {
                *cost.entry(row.index).or_default() += 1;
            }
        }
        let mut fought: HashSet<MapLocation> = HashSet::new();
        let mut bosses: HashSet<usize> = HashSet::new();
        for &i in &way {
            let step = &steps[i];
            if step.specialist.as_deref().is_some_and(|family| BOMB_BOSSES.contains(&family))
                && step.clear == Some(StepClear::All)
                && fought.insert(step.location())
            {
                *cost.entry(i).or_default() += BOSS_BOMBS;
                bosses.insert(i);
            }
        }
        let mut last: HashMap<u8, usize> = HashMap::new();
        for &i in &way {
            if steps[i].level != 0 && cost.contains_key(&i) {
                last.insert(steps[i].level, i);
            }
        }
        // What the way needs on leaving a step: the need of the one after.
        let mut after = 0u8;
        for &i in way.iter().rev() {
            let (step, need) = (&steps[i], &mut out[i]);
            let spare = last.get(&step.level) == Some(&i);
            let own = cost.get(&i).copied().unwrap_or(0);
            let due = own + u8::from(spare);
            let all = due + after;
            let without = all.min(need.bag);
            let takes = takes_bombs(map, step);
            let lying = map.get(step.location()).is_some_and(|room| room.trigger.as_deref() != Some("kill-all-item"));
            let sure = takes && (lying || step.clear == Some(StepClear::All));
            let later = after;
            let wanted = if step.waypoint.as_deref() == Some(WAYPOINT_BOMB_UPGRADE) {
                due
            } else if sure {
                all.saturating_sub(ROOM_BOMBS as u8).max(due)
            } else {
                all
            };
            after = wanted.min(need.bag);
            need.short = need.short.max(wanted - after);
            need.cost = need.cost.max(own);
            need.spare |= spare;
            need.sure |= sure;
            need.need = need.need.max(after);
            need.reserve = need.reserve.max(if bosses.contains(&i) { later.min(need.bag) } else { after });
            need.floor = takes.then(|| need.floor.unwrap_or(0).max(without));
            // The man's own bag is full whatever Link brings him.
            need.fetch = need.fetch.max(if step.waypoint.as_deref() == Some(WAYPOINT_BOMB_UPGRADE) { due } else { without });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step_at(map: &GameMap, level: u8, room: u8, exit: &str) -> usize {
        map.routes["hundred"]
            .iter()
            .position(|s| (s.level, s.room, s.in_cave, s.exit.as_str()) == (level, room, false, exit))
            .unwrap_or_else(|| panic!("{level}:{room:02x} {exit}"))
    }

    /// Level 9 of the 100% route, by hand: 0x56 W, 0x26 E, 0x27 N, 0x17 N to the ring, 0x06 W, 0x20 N, 0x31 W, 0x04 W
    /// after it, and one to spare; nothing on the way is counted on, Patra 1's four neither.
    #[test]
    fn level_9_keeps_its_walls_and_a_spare() {
        let map = GameMap::builtin();
        let needs = bomb_needs(&map, "hundred");
        let at = |room, exit| needs[step_at(&map, 9, room, exit)];
        let walls = [(0x56, "W", 9), (0x26, "E", 8), (0x27, "N", 7), (0x17, "N", 6), (0x06, "W", 5), (0x20, "N", 4), (0x31, "W", 3), (0x04, "W", 2)];
        for (room, exit, reserve) in walls {
            assert_eq!((at(room, exit).cost, at(room, exit).reserve), (1, reserve), "9:{room:02x} {exit}");
        }
        assert_eq!((at(0x16, "N").floor, at(0x16, "N").sure, at(0x16, "N").reserve), (Some(5), false, 5));
        assert_eq!(needs[step_at(&map, 9, 0x42, "N")].reserve, 0);
        assert_eq!((at(0x56, "W").bag, at(0x56, "W").fetch, at(0x04, "W").fetch), (16, 9, ALWAYS_FETCHED));
    }

    /// The more-bombs man fills the bag: before him only his dungeon's own walls and spare are kept, and the bag he
    /// sells is the next steps' cap. A sure room's four are counted on, a dungeon's need never tops the bag.
    #[test]
    fn a_source_pays_back_and_the_bag_caps() {
        let map = GameMap::builtin();
        let needs = bomb_needs(&map, "hundred");
        let man = step_at(&map, 5, 0x17, "W");
        assert_eq!((needs[man].reserve, needs[man].bag, needs[man + 1].bag), (0, 8, 12));
        assert_eq!((needs[man - 1].cost, needs[man - 1].spare, needs[man - 1].reserve), (1, true, 2), "5:0x16's E wall");
        let dodongo = needs[step_at(&map, 2, 0x0e, "W")];
        assert_eq!((dodongo.cost, dodongo.spare, dodongo.bag, dodongo.need, dodongo.reserve), (2, true, 8, 8, 6));
        let goriyas = needs[step_at(&map, 2, 0x1e, "N")];
        assert_eq!((goriyas.sure, goriyas.floor, goriyas.reserve), (true, Some(8), 4));
        assert!(needs.iter().all(|n| n.reserve <= n.need && n.need <= n.bag && n.floor.is_none_or(|f| f <= n.bag)));
        // Dodongo's 2 and a spare, then six more to the man's room: one more than a bag of 8.
        let short: Vec<_> = needs.iter().enumerate().filter(|(_, n)| n.short > 0).map(|(i, n)| (i, n.short)).collect();
        assert_eq!(short, [(step_at(&map, 2, 0x0e, "W"), 1)]);
    }
}

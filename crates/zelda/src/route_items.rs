//! A route that enforces its items (the owner, Dec 25, "The two networks", answer 6: a 100% win holds every item, "but
//! it should be impossible to get that far and not have all of the items"): what Link holds on entering each of its
//! steps beyond [`crate::objectives::StepProgress`], from the route's data alone, so that a step whose item was not
//! taken never goes on.
//!
//! [`crate::objectives::StepProgress`] already says how a route does not go on: a room entered holding something else
//! than the steps before it give is off the route. An item with a waypoint (the caves' and cellars', the more-bombs
//! men's) the objective then leads back to, or it is missed; one that lies in a room of the route (a boss's heart
//! container, 0x5f's, 2:0x4f's magic boomerang, 0x24's bracelet) is missed the moment Link leaves the room without it,
//! and the run ends there by its name ([`room_credits`], `GameCompletion::missed`; the lead, Dec 26). It carries what
//! every route has taught so far (the triforce pieces, the sword, bow, raft, ladder, recorder, red ring and silver
//! arrow). A route with routes.yaml `items: enforced` (or `all`) carries the rest of the owner's 100% list too
//! ([`RouteItems`]): the heart containers, the bomb bag, the candle, the letter, the magic boomerang, the power
//! bracelet, the rod, the book and the magic key. A route without the key carries none of them and matches as it
//! always did: no any% route reads this module.
//!
//! `items: all` adds the end: the route's data must take the whole list ([`RouteItems::WHOLE`] and the progress's
//! own: [`whole_route`]), or the loader refuses the route; and a Link who ends the game on it without the whole list in
//! hand is an error of the run, never a result ([`missing_at_the_end`], read by the chain).

use std::collections::BTreeSet;

use crate::enums::{MapLocation, SwordKind};
use crate::game::GameView;
use crate::game_map::{GameMap, RouteStep, TreasureRule};
use crate::objectives::{StepProgress, WAYPOINT_BOMB_UPGRADE, along_ways, per_step};
use crate::vars::Var;

/// routes.yaml `items:` on a route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemRule {
    /// `items: enforced`: a step is the route's only for a Link who holds what its earlier steps give
    /// ([`RouteItems`]).
    Enforced,
    /// `items: all`: enforced, and the route's steps take the owner's whole list ([`whole_route`]).
    All,
}

impl ItemRule {
    pub const NAMES: [&'static str; 2] = ["enforced", "all"];

    pub fn parse(text: &str) -> Option<ItemRule> {
        match text {
            "enforced" => Some(ItemRule::Enforced),
            "all" => Some(ItemRule::All),
            _ => None,
        }
    }
}

/// The bombs a more-bombs man adds to the bag (asm:Person_ComplexState2SellBombCapacity: `InvMaxBombs` + 4; walked,
/// docs/routes/hundred.md: 8, then 12 at 5:0x17, then 16 at 7:0x48).
pub const BOMB_UPGRADE: u8 = 4;

/// What Link holds of the 100% list that [`StepProgress`] does not carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteItems {
    /// Heart containers (3 at the start, 16 at the end).
    pub containers: u8,
    /// The bomb bag's size (`InvMaxBombs`: 8, 12, 16).
    pub bomb_bag: u8,
    /// `InvCandle`: 0 none, 1 blue, 2 red.
    pub candle: u8,
    pub letter: bool,
    pub magic_boomerang: bool,
    pub bracelet: bool,
    pub wand: bool,
    pub book: bool,
    pub magic_key: bool,
}

impl RouteItems {
    /// The game's start.
    pub const START: RouteItems = RouteItems {
        containers: 3,
        bomb_bag: 8,
        candle: 0,
        letter: false,
        magic_boomerang: false,
        bracelet: false,
        wand: false,
        book: false,
        magic_key: false,
    };

    /// The owner's list (docs/routes/hundred.md "The owner's definition"): all 16 heart containers, both bomb
    /// upgrades, the red candle, the letter, the magic boomerang, the power bracelet, the rod, the book, the magic key.
    pub const WHOLE: RouteItems = RouteItems {
        containers: 16,
        bomb_bag: 16,
        candle: 2,
        letter: true,
        magic_boomerang: true,
        bracelet: true,
        wand: true,
        book: true,
        magic_key: true,
    };

    /// What Link holds in `state`. The letter shown to the old woman (`InvLetter` 2) is still held.
    pub fn of(state: &GameView) -> RouteItems {
        let held = |var: Var| state.var(var) != 0;
        RouteItems {
            containers: state.max_health() as u8,
            bomb_bag: state.bomb_max() as u8,
            candle: state.var(Var::Candle) as u8,
            letter: held(Var::Letter),
            magic_boomerang: held(Var::MagicBoomerang),
            bracelet: held(Var::PowerBracelet),
            wand: held(Var::MagicRod),
            book: held(Var::Book),
            magic_key: state.magic_key(),
        }
    }

    /// Link holds exactly these.
    pub fn matches(&self, state: &GameView) -> bool {
        *self == RouteItems::of(state)
    }

    /// The parts of `whole` these lack, by name.
    pub fn missing(&self, whole: &RouteItems) -> Vec<String> {
        let mut out = Vec::new();
        if self.containers != whole.containers {
            out.push(format!("{} heart containers of {}", self.containers, whole.containers));
        }
        if self.bomb_bag != whole.bomb_bag {
            out.push(format!("a bomb bag of {} of {}", self.bomb_bag, whole.bomb_bag));
        }
        if self.candle != whole.candle {
            out.push(format!("candle {} of {}", self.candle, whole.candle));
        }
        for (name, held, wanted) in [
            ("the letter", self.letter, whole.letter),
            ("the magic boomerang", self.magic_boomerang, whole.magic_boomerang),
            ("the power bracelet", self.bracelet, whole.bracelet),
            ("the rod", self.wand, whole.wand),
            ("the book", self.book, whole.book),
            ("the magic key", self.magic_key, whole.magic_key),
        ] {
            if held != wanted {
                out.push(name.to_owned());
            }
        }
        out
    }

    /// These lack the item a room gives, held `before` it and `after` it (a room's: a heart container, the magic
    /// boomerang, the bracelet; containers are counted in the route's order).
    pub fn lacks_gain(&self, before: &RouteItems, after: &RouteItems) -> bool {
        after.containers > before.containers && self.containers <= before.containers
            || after.magic_boomerang && !before.magic_boomerang && !self.magic_boomerang
            || after.bracelet && !before.bracelet && !self.bracelet
    }

    /// `step` played: what it takes is held from the next step on. A cave's or a cellar's treasure on its step (a
    /// cave's with a waypoint: a cave step without one takes nothing, the shop a route only passes through), a room's
    /// treasure on the first step there whose treasure rule takes it, the more-bombs man's four on his waypoint's
    /// step; each once (`taken`: a room gives its item one time).
    fn gain(&mut self, map: &GameMap, step: &RouteStep, taken: &mut BTreeSet<MapLocation>) {
        let here = step.location();
        if step.waypoint.as_deref() == Some(WAYPOINT_BOMB_UPGRADE) {
            if taken.insert(here) {
                self.bomb_bag += BOMB_UPGRADE;
            }
            return;
        }
        let takes = if step.in_cave {
            step.level != 0 || step.waypoint.is_some()
        } else {
            !matches!(step.treasure, TreasureRule::Skip | TreasureRule::Refuse)
        };
        let Some(treasure) = map.get(here).and_then(|room| room.treasure.as_deref()).filter(|_| takes) else {
            return;
        };
        let field: Option<&mut bool> = match treasure {
            "heart-container" => {
                if taken.insert(here) {
                    self.containers += 1;
                }
                None
            }
            "blue-candle" => {
                self.candle = self.candle.max(1);
                None
            }
            "red-candle" => {
                self.candle = 2;
                None
            }
            "letter" => Some(&mut self.letter),
            "magic-boomerang" => Some(&mut self.magic_boomerang),
            "power-bracelet" => Some(&mut self.bracelet),
            "wand" => Some(&mut self.wand),
            "book" => Some(&mut self.book),
            "magic-key" => Some(&mut self.magic_key),
            _ => None,
        };
        if let Some(field) = field {
            *field = true;
        }
    }
}

/// [`RouteItems`] on entering each of `steps`, along the step's way (`map`: the route's own, whose rooms its steps
/// name).
pub fn route_items(map: &GameMap, steps: &[RouteStep]) -> Vec<RouteItems> {
    per_step(item_ways(map, steps))
}

/// Per way (`[clips, plain]`): [`RouteItems`] on entering each step of that way.
pub fn item_ways(map: &GameMap, steps: &[RouteStep]) -> [Vec<Option<RouteItems>>; 2] {
    let ways = along_ways(steps, (RouteItems::START, BTreeSet::new()), |(items, taken), step| {
        items.gain(map, step, taken);
    });
    ways.map(|way| way.into_iter().map(|at| at.map(|(items, _)| items)).collect())
}

/// Per step, what Link holds on leaving its room where the step takes one of the list's items lying in the room (no
/// waypoint: nothing leads back to it); None on every other step.
pub fn room_credits(map: &GameMap, steps: &[RouteStep]) -> Vec<Option<RouteItems>> {
    let entering = along_ways(steps, (RouteItems::START, BTreeSet::new()), |(items, taken), step| {
        items.gain(map, step, taken);
    });
    per_step(entering)
        .into_iter()
        .zip(steps)
        .map(|((before, mut taken), step)| {
            let mut after = before;
            after.gain(map, step, &mut taken);
            (step.waypoint.is_none() && after != before).then_some(after)
        })
        .collect()
}

/// What Link holds once the route's last step is played: [`route_items`] moved past it.
pub fn items_after(map: &GameMap, steps: &[RouteStep]) -> RouteItems {
    let mut held = (RouteItems::START, BTreeSet::new());
    for step in steps.iter().filter(|step| step.on_way(true)) {
        held.0.gain(map, step, &mut held.1);
    }
    held.0
}

/// A route with `items: all` takes the whole list: what its steps leave Link without, by name (empty: nothing).
/// `last` is the progress on entering the route's last step ([`crate::objectives::route_progress`]): the eight
/// triforce pieces, the magic sword, the bow, raft, ladder, recorder, red ring and silver arrow are its part.
pub fn whole_route(map: &GameMap, steps: &[RouteStep], last: &StepProgress) -> Vec<String> {
    let mut missing = items_after(map, steps).missing(&RouteItems::WHOLE);
    missing.extend(missing_progress(last));
    missing
}

/// What `held` lacks of the 100% list's part every route's progress carries, by name.
fn missing_progress(held: &StepProgress) -> Vec<String> {
    let mut missing = Vec::new();
    if held.triforces != 0xFF {
        missing.push(format!("triforce pieces {:#010b} of all eight", held.triforces));
    }
    if held.sword != SwordKind::Magic {
        missing.push("the magic sword".to_owned());
    }
    for (name, held) in [
        ("the bow", held.bow),
        ("the raft", held.raft),
        ("the ladder", held.ladder),
        ("the recorder", held.recorder),
        ("the red ring", held.ring),
        ("the silver arrow", held.silver_arrow),
    ] {
        if !held {
            missing.push(name.to_owned());
        }
    }
    missing
}

/// What Link, ending the game in `state` on `route`, lacks of the owner's 100% list, by name: empty on a route without
/// `items: all`, and on one with it always, since a run that leaves an item behind has ended as missed by then
/// ([`room_credits`]; the owner, Dec 25: "it should be impossible to get that far and not have all of the items").
/// Anything named here is a fault of the route's data or the engine: the chain ends the run as an error.
pub fn missing_at_the_end(map: &GameMap, route: &str, state: &GameView) -> Vec<String> {
    if map.item_rules.get(route) != Some(&ItemRule::All) {
        return Vec::new();
    }
    let mut missing = RouteItems::of(state).missing(&RouteItems::WHOLE);
    missing.extend(missing_progress(&StepProgress::of(state)));
    missing
}

/// The loader's check of a route that enforces its items: both ways of every stretch carry the same items into each
/// shared step (as [`crate::objectives::check_route_ways`] proves of the progress), and a route with `items: all`
/// takes the whole list ([`whole_route`]).
pub fn check_route_items(map: &GameMap, route: &str, steps: &[RouteStep], rule: ItemRule) -> Result<(), String> {
    let [clips, plain] = item_ways(map, steps);
    for (i, step) in steps.iter().enumerate().filter(|(_, step)| step.way.is_none()) {
        if clips[i] != plain[i] {
            return Err(format!(
                "routes.yaml: {route}: step {i} {} from {} is reached holding {:?} by the clip way and {:?} by the plain \
                 way: on a route that enforces its items (`items:`) a stretch's ways must take the same items",
                step.location(),
                step.entry,
                clips[i],
                plain[i]
            ));
        }
    }
    if rule == ItemRule::All {
        let progress = crate::objectives::route_progress(map, steps);
        let missing = progress.last().map_or_else(Vec::new, |last| whole_route(map, steps, last));
        if !missing.is_empty() {
            return Err(format!(
                "routes.yaml: {route}: `items: all`, but its steps end without {} (the owner's 100% list: a route that \
                 takes less is `items: enforced`)",
                missing.join(", ")
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game_map::{GAME_YAML, ROUTES_YAML};
    use crate::objectives::enforced_items;

    const ROUTE: &str = "hundred";

    /// The items on entering the route's first step in `room` from `entry`.
    fn entering(map: &GameMap, items: &[RouteItems], level: u8, room: u8, in_cave: bool, entry: &str) -> RouteItems {
        let steps = &map.routes[ROUTE];
        let at = MapLocation::new(level, room, in_cave);
        let i = steps.iter().position(|s| s.location() == at && s.entry == entry);
        items[i.unwrap_or_else(|| panic!("{ROUTE} has no step {at} from {entry}"))]
    }

    /// `hundred` step by step: each heart container, the magic boomerang, the letter and the blue candle are held
    /// from the step after the one that takes them, and nothing the route has not reached is held at its end.
    #[test]
    fn the_100_percent_route_carries_its_items_step_by_step() {
        let map = GameMap::builtin();
        let items = enforced_items(&map, ROUTE).expect("the 100% route enforces its items");
        assert_eq!(items.len(), map.routes[ROUTE].len());
        assert_eq!(items[0], RouteItems::START);
        let held = |level, room, in_cave, entry: &str| entering(&map, &items, level, room, in_cave, entry);
        // Heart containers: Manhandla's, Gleeok's, 0x5f's (both ways of the coast), the dock's cave, Dodongo's,
        // 0x2c's cave.
        assert_eq!((held(3, 0x4d, false, "W").containers, held(3, 0x3d, false, "S").containers), (3, 4));
        assert_eq!((held(4, 0x13, false, "W").containers, held(4, 0x03, false, "S").containers), (4, 5));
        assert_eq!((held(0, 0x5f, false, "E").containers, held(0, 0x5f, false, "S").containers), (5, 5));
        assert_eq!(held(0, 0x4f, false, "S").containers, 6);
        assert_eq!((held(0, 0x2f, true, "S").containers, held(0, 0x2f, false, "cave").containers), (6, 7));
        assert_eq!((held(2, 0x0e, false, "S").containers, held(2, 0x0d, false, "E").containers), (7, 8));
        assert_eq!((held(0, 0x2c, true, "S").containers, held(0, 0x2c, false, "cave").containers), (8, 9));
        // The magic boomerang of 2:0x4f, the letter of 0x0e, the blue candle of 0x0c.
        assert!(!held(2, 0x4f, false, "W").magic_boomerang && held(2, 0x3f, false, "S").magic_boomerang);
        assert!(!held(0, 0x0e, true, "S").letter && held(0, 0x0e, false, "cave").letter);
        assert_eq!((held(0, 0x0c, true, "S").candle, held(0, 0x0c, false, "cave").candle), (0, 1));
        // Level 5: the more-bombs man of 0x17 (a bag of 12 from the step after his), Digdogger's container.
        assert_eq!((held(5, 0x17, false, "W").bomb_bag, held(5, 0x16, false, "E").bomb_bag), (8, 12));
        assert_eq!((held(5, 0x24, false, "E").containers, held(5, 0x14, false, "S").containers), (9, 10));
        // 0x47's take-any heart under its tree, Aquamentus's container.
        assert_eq!((held(0, 0x47, true, "S").containers, held(0, 0x47, false, "cave").containers), (10, 11));
        assert_eq!((held(1, 0x35, false, "S").containers, held(1, 0x36, false, "W").containers), (11, 12));
        // The power bracelet under 0x24's Armos: the room's treasure, held from 0x23 on.
        assert!(!held(0, 0x24, false, "E").bracelet && held(0, 0x23, false, "E").bracelet);
        // Level 6: the rod of cellar 0x75 (held back up in 0x09), Gohma's container.
        assert!(!held(6, 0x75, true, "S").wand && held(6, 0x09, false, "cave").wand);
        assert_eq!((held(6, 0x1c, false, "S").containers, held(6, 0x0c, false, "S").containers), (12, 13));
        // 0x7b's take-any heart; Level 8's book, magic key and Gleeok; Level 7's more-bombs man, red candle and
        // Aquamentus.
        assert_eq!((held(0, 0x7b, true, "S").containers, held(0, 0x7b, false, "cave").containers), (13, 14));
        assert!(!held(8, 0x6f, true, "S").book && held(8, 0x7c, false, "cave").book);
        assert!(!held(8, 0x0f, true, "S").magic_key && held(8, 0x1f, false, "cave").magic_key);
        assert_eq!((held(8, 0x3c, false, "S").containers, held(8, 0x2c, false, "S").containers), (14, 15));
        assert_eq!((held(7, 0x48, false, "S").bomb_bag, held(7, 0x58, false, "N").bomb_bag), (12, 16));
        assert_eq!((held(7, 0x4a, true, "S").candle, held(7, 0x1a, false, "cave").candle), (1, 2));
        assert_eq!((held(7, 0x2a, false, "W").containers, held(7, 0x2b, false, "W").containers), (15, 16));
        assert_eq!(*items.last().unwrap(), RouteItems::WHOLE);
        // A cave step without a waypoint takes nothing (the wood sword's cave is the progress's, not a container).
        assert_eq!(held(0, 0x77, false, "cave"), RouteItems::START);
    }

    /// No other route enforces items: their steps are matched by the progress alone, as before the key existed.
    #[test]
    fn only_the_100_percent_route_enforces_its_items() {
        let map = GameMap::builtin();
        assert_eq!(map.item_rules.keys().collect::<Vec<_>>(), [ROUTE]);
        assert_eq!(map.item_rules[ROUTE], ItemRule::All);
        for route in map.routes.keys().filter(|name| name.as_str() != ROUTE) {
            assert!(enforced_items(&map, route).is_none(), "{route}");
            assert!(map.for_route(route).item_rules.keys().all(|name| name == ROUTE), "{route}");
        }
    }

    /// `items: all` is the whole list or no route: the 100% route without 0x7b's heart, or without Level 7's more-bombs
    /// man, is refused with what it ends without; any other value of the key is refused too.
    #[test]
    fn a_route_marked_all_must_take_the_whole_list() {
        let load = |routes: &str| GameMap::from_yaml(GAME_YAML, routes).map(|_| ()).map_err(|e| e.0);
        assert_eq!(load(ROUTES_YAML), Ok(()));
        for (step, waypoint, missing) in [
            ("room: '0x7b', in_cave: true, specialist: ow-leever, entry: S, exit: S", "heart", "15 heart containers of 16"),
            ("room: '0x48', specialist: dodongo-crossing, entry: S, exit: S", "bomb-upgrade", "a bomb bag of 12 of 16"),
        ] {
            let less = ROUTES_YAML.replacen(&format!("{step}, waypoint: {waypoint}"), step, 1);
            assert_ne!(less, ROUTES_YAML, "{step}");
            assert_eq!(
                load(&less).unwrap_err(),
                format!(
                    "routes.yaml: {ROUTE}: `items: all`, but its steps end without {missing} (the owner's 100% list: a \
                     route that takes less is `items: enforced`)"
                )
            );
            assert_eq!(load(&less.replacen("  items: all\n", "  items: enforced\n", 1)), Ok(()), "{step}");
        }
        let other = ROUTES_YAML.replacen("  items: all\n", "  items: most\n", 1);
        let e = load(&other).unwrap_err();
        assert!(e.contains("items must be one of [\"enforced\", \"all\"], got \"most\""), "{e}");
    }

    /// `waypoint: letter` belongs on the cave step of the overworld cave whose treasure is the letter, `waypoint:
    /// bomb-upgrade` on a dungeon room's step.
    #[test]
    fn the_letter_and_bomb_upgrade_waypoints_have_their_places() {
        let load = |routes: &str| GameMap::from_yaml(GAME_YAML, routes).map(|_| ()).map_err(|e| e.0);
        let cave = "room: '0x2d', in_cave: true, specialist: ow-zora, entry: S, exit: S, waypoint: ";
        let wrong = ROUTES_YAML.replacen(&format!("{cave}rupees"), &format!("{cave}letter"), 1);
        assert_ne!(wrong, ROUTES_YAML);
        let e = load(&wrong).unwrap_err();
        assert!(
            e.ends_with(
                "waypoint letter takes the letter in the overworld cave whose treasure it is (game.yaml has \
                 Some(\"30-rupees\"))"
            ),
            "{e}"
        );
        let wrong = ROUTES_YAML.replacen(&format!("{cave}rupees"), &format!("{cave}bomb-upgrade"), 1);
        let e = load(&wrong).unwrap_err();
        assert!(e.ends_with("waypoint bomb-upgrade is a dungeon room's (the more-bombs man's)"), "{e}");
    }

    /// The whole list lacks nothing of itself, and each part missing is named.
    #[test]
    fn missing_names_each_part() {
        assert!(RouteItems::WHOLE.missing(&RouteItems::WHOLE).is_empty());
        assert_eq!(
            RouteItems::START.missing(&RouteItems::WHOLE),
            [
                "3 heart containers of 16",
                "a bomb bag of 8 of 16",
                "candle 0 of 2",
                "the letter",
                "the magic boomerang",
                "the power bracelet",
                "the rod",
                "the book",
                "the magic key"
            ]
        );
    }
}

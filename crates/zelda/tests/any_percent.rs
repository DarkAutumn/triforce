//! Any% (`d3first`) never reaches the game states the 100% route's engine rules act on (the owner, Dec 22: "We aren't
//! \"polluting\" any% with 100%'s items, code, network shape"). The engine is one: the rules for the items a 100% run
//! holds are built into it and tested, and each is inert on any% either by a route switch (`GameMap::plays_band`,
//! `GameMap::pushes_rocks`, routes.yaml `cheats:`, game.yaml `hud`) or because it reads something only a 100% item
//! or step makes. This file is the proof of the second kind, from the route's own data: every walked door state of
//! `d3first` (one per door of the route, `triforce/states/d3first_*.state`, the machines a whole game passes through)
//! and every step of its list.
//! - The magic key (`zelda::locks`: locked doors as ways through, the map search's key count), the rod (the magic
//!   shot in the look-ahead's ledger, `zelda::ledger::MagicEnd`), the book, the bracelet (the rocks, the shortcut
//!   cave's mode `$C`), the magic boomerang, the letter, a ring, a potion, a bag over 8: held at no door, and no step
//!   of the route takes the room's treasure where it is one of them.
//! - The out-of-bounds band (`GameView::path_tile`, the band's MOVE rule): no room of the route's map is `hud`, the
//!   map plays no band, and Link stands in none at any door, so his wavefront tile is his own.
//! - The key cheat's rule for a key the step leaves (`zelda::cheats`, 3:0x4b on the 100% route): no step of `d3first`
//!   or `d2first` leaves a key room by its locked door with the room's key skipped.
#![cfg(feature = "zcore")]

mod common;

use common::{Counted, load_named_state, named_states, open_core};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::game_map::TreasureRule;
use zelda::{Direction, GameMap, LoadOptions, Session, Var};

const ROUTE: &str = "d3first";

/// game.yaml treasures only a 100% run takes (docs/routes/hundred.md "Against his item list"); `boomerang`: Dungeon
/// 1's, never taken on any route (the owner, Dec 13).
const HUNDRED_TREASURES: [&str; 7] =
    ["magic-key", "wand", "book", "magic-boomerang", "power-bracelet", "red-ring", "boomerang"];

#[test]
fn any_percent_holds_no_hundred_item_and_stands_in_no_band_at_any_door() {
    let Some(core) = open_core() else { return };
    let map = Arc::new(GameMap::builtin()).route_map(ROUTE);
    let names: Vec<String> = named_states().into_iter().filter(|n| n.starts_with("d3first_")).collect();
    assert!(names.len() >= 260, "the walk's doors: {}", names.len());
    let mut s = Session::new(Counted(core, 0), map.clone());
    for name in &names {
        s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
        let st = s.state();
        // The items.
        assert!(!st.magic_key(), "{name}: the magic key");
        for var in [
            Var::MagicRod,
            Var::Book,
            Var::PowerBracelet,
            Var::MagicBoomerang,
            Var::RegularBoomerang,
            Var::Letter,
            Var::Ring,
            Var::Potion,
        ] {
            assert_eq!(st.var(var), 0, "{name}: {var:?}");
        }
        assert!(st.var(Var::BombMax) <= 8, "{name}: a bag of {}", st.var(Var::BombMax));
        // So the locks' rules are the key count's, as before the magic key was modelled.
        assert_eq!(zelda::locks::search_keys(st), st.keys(), "{name}");
        let by_keys: Vec<Direction> = if st.level() > 0 && st.keys() > 0 {
            [Direction::N, Direction::S, Direction::E, Direction::W].into_iter().filter(|&d| st.is_door_locked(d)).collect()
        } else {
            Vec::new()
        };
        assert_eq!(zelda::locks::unlockable_doors(st), by_keys, "{name}");
        // No magic shot flies (slot `$0E` in state `$80` is the rod's alone), and the game is in no shortcut cave.
        assert_ne!(st.peek(zelda::wand::ADDR_SHOT), zelda::wand::SHOT_STATE, "{name}: a magic shot");
        assert_ne!(st.mode(), zelda::rocks::MODE_SHORTCUT, "{name}: the shortcut cave");
        // No band: the room is not `hud`, Link is inside the screen's bounds, his wavefront tile is his own.
        assert!(!st.room().hud(), "{name}: a hud room");
        assert!(!zelda::room::in_band(st.link.position.y), "{name}: Link's Y {:#04x}", st.link.position.y);
        assert_eq!(st.path_tile(), st.link.tile(), "{name}");
    }
}

#[test]
fn no_any_percent_route_has_a_switch_of_the_hundred_route_on() {
    let shared = Arc::new(GameMap::builtin());
    assert!(!shared.plays_band && !shared.pushes_rocks, "the shared map");
    for route in [ROUTE, "d2first", "clips-gauntlet"] {
        let map = shared.route_map(route);
        assert!(!map.plays_band, "{route}: plays a band");
        assert!(!map.pushes_rocks, "{route}: pushes a rock");
        assert!(map.rooms().values().all(|room| !room.hud && room.exits.values().all(|exit| !exit.hud)), "{route}: hud");
        let cheats = map.cheats.get(route).copied().unwrap_or_default();
        assert!(!cheats.blue_candle, "{route}: the cheated blue candle");
        assert_eq!(zelda::cheats::Counted::of(cheats), zelda::cheats::Counted::EveryRoute, "{route}");
        assert_eq!(zelda::cheats::Counted::of(cheats).items().len(), 3, "{route}: bombs, keys, rupees");
    }
}

#[test]
fn no_any_percent_step_takes_a_hundred_treasure_or_leaves_a_key_at_its_locked_door() {
    let shared = Arc::new(GameMap::builtin());
    for route in [ROUTE, "d2first"] {
        let map = shared.route_map(route);
        for (i, step) in map.routes[route].iter().enumerate() {
            let Some(room) = map.get(step.location()) else { continue };
            let left = matches!(step.treasure, TreasureRule::Skip | TreasureRule::Refuse);
            // The key cheat waits for a room's key unless the step leaves it (`zelda::cheats::key_need`): until Dec 22
            // the loader refused such a step, so the two rules give the same need wherever none exists.
            let key_left_at_a_locked_door =
                room.treasure.as_deref() == Some("key") && left && room.exits.get(&step.exit).is_some_and(|e| e.locked);
            assert!(!key_left_at_a_locked_door, "{route}[{i}] {}: a key left at its locked door", step.location());
            if route == ROUTE {
                let hundreds = room.treasure.as_deref().is_some_and(|t| HUNDRED_TREASURES.contains(&t));
                assert!(!hundreds || left, "{route}[{i}] {}: takes {:?}", step.location(), room.treasure);
            }
        }
    }
    // The step the rule was written for is the 100% route's own.
    let own = shared.route_map("hundred");
    let leaves: Vec<_> = own.routes["hundred"]
        .iter()
        .filter(|step| {
            let room = own.get(step.location()).unwrap();
            room.treasure.as_deref() == Some("key")
                && matches!(step.treasure, TreasureRule::Skip | TreasureRule::Refuse)
                && room.exits.get(&step.exit).is_some_and(|e| e.locked)
        })
        .map(|step| step.location())
        .collect();
    assert_eq!(leaves, vec![zelda::MapLocation::new(3, 0x4b, false)]);
}

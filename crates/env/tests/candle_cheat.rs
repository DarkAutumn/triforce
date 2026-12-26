//! The cheated blue candle (the owner, Dec 11: "If we only have the blue candle and accidently waste its flame (ie
//! we lined up the shot correctly but got hit and accidently placed it wrong), let the blue candle go again, but it's
//! now a cheated +1 of blue candles"; `zelda::cheats` "On demand", routes.yaml `cheats: {blue_candle: true}`), at
//! 0x6d's tree over Dungeon 8's stairs on `d3first` (step `0x6d N -> cave`) and at 0x47's over the heart container's
//! cave on `d2first` (step `0x47 E -> cave`, burned from above), with the switch turned on for the test: no route
//! turns it on. The blue candle makes one fire a room visit (`HasUsedCandle` $513, asm:Candle_Wield, zeroed on every
//! room entry by asm:Room_EnterCommon); its fire burns the tree when it rests within $10 pixels of it, about 94 frames
//! after the press (asm:Tree_Update). 0x4d's shop tree and the rupee trees are no route's burns yet (game.yaml gives
//! their rooms no `cave` exit, `zelda::game_map::Secret::Burn`): 0x4d is the room where nothing is offered.
//!
//! - A wasted flame in the tree's window, then CANDLE on demand there: nothing written until it is chosen (a search's
//!   save, simulate, load leaves nothing), one cheated candle, the stairs, in the specialist env and in a chain; none
//!   offered while the wasted fire still burns, away from the window, once the tree is burned, in a room whose tree
//!   the route doesn't burn, for a family without the candle, with the red candle, or with the switch off.
//! - A press the game drops (both fire slots full) gives the flame back at once, counted `returned`.
//! - A room entry's fresh flame is the game's own: burned with it, nothing is cheated.
//! - With the flame unused the switch changes nothing: the same actions play the same frames either way.
//!
//! SETUP (RAM writes): the blue candle (or the red) written over the start state's red candle; Link placed by his
//! position and facing; the room's monsters removed and his hearts refilled every decision (the Moblins' arrows).
//! The wasted flame is the game's own fire from a CANDLE the mask doesn't offer (facing E in the tree's E window, so
//! it rests E of Link, away from the tree), played by a lenient env (`lenient_actions`) or, in a chain, which
//! refuses a masked action, through the session. Skipped without the ROM.

mod common;

use common::{TfzStore, ZCore, open_core};
use env::StateStore;
use env::chain::{ChainEnv, ChainStatus, Route};
use env::config::{GameData, RamRandomization};
use env::specialist_env::{EnvOptions, SpecialistEnv, cheated_json};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use zelda::cheats::CheatItem;
use zelda::objectives::ObjectiveKind;
use zelda::{Action, ActionKind, Direction, GameMap, MapLocation, Nes, Session, Var};

type Env = SpecialistEnv<ZCore, TfzStore>;
type C = ChainEnv<ZCore, TfzStore>;

const OBJ_TYPE: u16 = 0x34F;
const TREE_ROOM: MapLocation = MapLocation::new(0, 0x6d, false);
/// `d3first` entering 0x6d from 0x5d (step `0x6d N -> cave`), the red candle in hand.
const START: &str = "d3first_0_6dn_0";
/// The tree's tile (X $A0, row Y $5D).
const TREE: (i32, i32) = (20, 4);
/// In the tree's E window (X $B8-$CF on its row, `zelda::GameView::burn_facings`): CANDLE W burns it.
const WINDOW: (u8, u8) = (0xC0, 0x5D);
/// On the tree's row past the window (`zelda/tests/d8.rs`: no CANDLE offered there).
const AWAY: (u8, u8) = (0xD8, 0x5D);
const BLUE: u8 = 1;
const RED: u8 = 2;

/// The game data with `route`'s cheated blue candle switched on, or as shipped (None: on for the 100% route's
/// `hundred` alone, off on every route this file plays).
fn data(route: Option<&str>) -> Arc<GameData> {
    let data = common::game_data();
    let shipped: Vec<&String> = data.map.cheats.keys().collect();
    assert_eq!(shipped, ["hundred"], "shipped: only the 100% route cheats the blue candle");
    let Some(route) = route else { return data };
    let read = |name: &str| std::fs::read_to_string(common::repo().join("triforce").join(name)).unwrap();
    let block = "cheats:\n  hundred:\n    blue_candle: true\n";
    let routes = read("routes.yaml");
    assert_eq!(routes.matches(block).count(), 1, "routes.yaml's cheats block");
    let routes = routes.replacen(block, &format!("{block}  {route}: {{blue_candle: true}}\n"), 1);
    let mut with = (*data).clone();
    with.map = Arc::new(GameMap::from_yaml(&read("game.yaml"), &routes).unwrap());
    assert!(with.map.cheats[route].blue_candle);
    Arc::new(with)
}

/// Object types the room keeps (`zelda/tests/d8.rs`'s list without its bosses): tile objects (0x64 is the tree,
/// asm:Tree_Update), the cave's people and fires and the like.
const KEEP: [u8; 9] = [0x61, 0x5F, 0x63, 0x2E, 0x68, 0x65, 0x64, 0x5E, 0x33];

/// The room's monsters gone and Link's hearts full (SETUP), the session's state rebuilt.
fn tidy(s: &mut Session<ZCore>) {
    let state = s.state().clone();
    for slot in 1..=11u16 {
        let t = state.ram()[usize::from(OBJ_TYPE + slot)];
        if t != 0 && !KEEP.contains(&t) {
            Nes::poke(s.nes_mut(), OBJ_TYPE + slot, 0);
        }
    }
    let hc = state.hearts_and_containers();
    s.apply_ram(&[(Var::HeartsAndContainers, (hc & 0xF0) | (hc >> 4))]);
}

/// Link at `(x, y)` facing `d` (SETUP).
fn place(s: &mut Session<ZCore>, (x, y): (u8, u8), d: Direction) {
    let ram = [(Var::LinkX, x), (Var::LinkY, y), (Var::LinkDirection, d.value()), (Var::LinkGridOffset, 0)];
    s.apply_ram(&ram);
}

/// A lenient `family` episode from `state` with `candle` in hand, the cheat on for `route` (None: off).
fn episode(nes: ZCore, route: Option<&str>, state: &str, family: &str, candle: u8) -> Env {
    let data = data(route);
    let mut config = (*data.specialists[family]).clone();
    config.ram_randomization = RamRandomization::default();
    config.curriculum.enabled = false;
    let opts = EnvOptions { start_state: Some(state.into()), lenient_actions: true, ..Default::default() };
    let mut env = SpecialistEnv::new(Arc::new(config), data, nes, TfzStore::new(), opts).unwrap();
    env.reset(Some(0), None).unwrap();
    env.session_mut().apply_ram(&[(Var::Candle, candle)]);
    step(&mut env, "WAIT 4");
    env
}

/// A lenient ow-moblin episode from 0x6d's entry on `d3first` with `candle` in hand, the switch on or off.
fn env(nes: ZCore, on: bool, candle: u8) -> Env {
    let env = episode(nes, on.then_some("d3first"), START, "ow-moblin", candle);
    assert_eq!(env.session().state().full_location(), TREE_ROOM);
    env
}

/// One action (the room tidied first); the episode must go on.
fn step(env: &mut Env, text: &str) {
    tidy(env.session_mut());
    let r = env.step(Action::parse(text).unwrap()).unwrap();
    assert!(!(r.terminated || r.truncated), "{text}: the episode ended at {:?}", env.session().state().full_location());
}

/// Link placed, then a WAIT for the masks.
fn stand(env: &mut Env, at: (u8, u8), d: Direction) {
    place(env.session_mut(), at, d);
    step(env, "WAIT 4");
}

fn candles(s: &Session<ZCore>) -> Vec<Direction> {
    s.mask().directions(ActionKind::Candle)
}

fn on_demand(rules: &[(ActionKind, &'static str)]) -> bool {
    rules.contains(&(ActionKind::Candle, "on-demand"))
}

/// WAITs until no fire of Link's burns (a fire lasts about 95 frames).
fn wait_out_the_fire(env: &mut Env) {
    for _ in 0..40 {
        if !env.session().state().link_fire_burning() {
            return;
        }
        assert!(!on_demand(env.mask_rules()) && candles(env.session()).is_empty(), "no CANDLE while a fire burns");
        step(env, "WAIT 4");
    }
    panic!("the fire still burns");
}

/// WAITs until the tree's stairs show.
fn wait_for_the_stairs(env: &mut Env) {
    for _ in 0..40 {
        if env.session().state().room().stairs_tiles() == [TREE] {
            return;
        }
        step(env, "WAIT 4");
    }
    panic!("no stairs: {:?}", env.session().state().room().stairs_tiles());
}

/// The owner's case: the blue candle's one flame wasted in the tree's window (the fire placed wrong), so the game
/// refuses the candle; CANDLE W comes back on demand there, nothing written until it is chosen; chosen, it clears
/// `HasUsedCandle`, the fire burns the tree, the stairs show, and the run has one cheated candle (the terminal
/// info's `cheated.candles`), nothing returned. Not while the wasted fire burns, not off the window, not once the
/// tree is burned.
#[test]
fn a_wasted_flame_comes_back_on_demand_as_one_cheated_candle_and_burns_the_tree() {
    let Some(nes) = open_core() else { return };
    let mut env = env(nes, true, BLUE);
    stand(&mut env, WINDOW, Direction::S);
    assert_eq!(env.objective().map(|o| o.objective.kind), Some(ObjectiveKind::Cave), "the route heads for the stairs");
    let offer = (candles(env.session()), on_demand(env.mask_rules()));
    assert_eq!(offer, (vec![Direction::W], false), "the room's own flame");

    // The flame wasted: CANDLE E in the window (not offered; played by the lenient env), the fire E of Link.
    assert!(!env.session().mask().is_allowed(&Action::parse("CANDLE E").unwrap()));
    step(&mut env, "CANDLE E");
    assert!(env.session().state().link_fire_burning() && env.session().state().blue_flame_used(), "the flame spent");
    wait_out_the_fire(&mut env);
    assert!(env.session().state().room().stairs_tiles().is_empty(), "the wasted fire missed the tree");
    assert_eq!((env.cheats.used.candles, env.cheats.cheated.candles), (1, 0), "the room's own flame, natural");

    // Off the window: nothing. In it: CANDLE W on demand, the flag still set (nothing written up front).
    stand(&mut env, AWAY, Direction::W);
    let rules = env.mask_rules();
    assert!(!on_demand(rules) && candles(env.session()).is_empty(), "away from the tree: {rules:?}");
    stand(&mut env, WINDOW, Direction::S);
    assert!(on_demand(env.mask_rules()), "{:?}", env.mask_rules());
    assert_eq!(candles(env.session()), [Direction::W], "toward the tree only: {}", env.session().mask());
    assert_eq!(env.session().state().var(Var::CandleUsed), 1, "nothing written until chosen");
    assert!(env.session().state().blue_flame_used());
    // The search's round trip leaves the game and the ledger as they were: saved, the cheated CANDLE simulated, loaded.
    let snapshot = env.save();
    env.simulate(Action::parse("CANDLE W").unwrap()).unwrap();
    env.load(&snapshot);
    assert_eq!((env.session().state().var(Var::CandleUsed), env.cheats.cheated.candles), (1, 0), "after a simulation");
    assert!(!env.session().state().link_fire_burning() && on_demand(env.mask_rules()), "after a simulation");

    step(&mut env, "CANDLE W");
    assert!(env.session().state().link_fire_burning() && env.session().state().blue_flame_used());
    assert_eq!((env.cheats.cheated.candles, env.cheats.returned.candles), (1, 0), "one cheated candle");
    assert_eq!(env.cheats.outstanding(CheatItem::Candles), 0);
    wait_for_the_stairs(&mut env);
    assert!(!on_demand(env.mask_rules()) && candles(env.session()).is_empty(), "the tree burned: no more");
    assert_eq!(env.objective().map(|o| o.objective.kind), Some(ObjectiveKind::Cave));
    let cheated = cheated_json(&env.cheats.cheated);
    assert_eq!(cheated, serde_json::json!({"bombs": 0, "keys": 0, "rupees": 0, "candles": 1}), "the terminal info's");
}

/// The second tree a route burns: 0x47's, over the heart container's take-any cave (`d2first`'s step `0x47 E ->
/// cave`, ow-zora), burned from above (CANDLE S from X $A8-$B8 one or two squares over its row: tree at tile
/// (22, 14), X $B0, row Y $AD). With the cheat on for `d2first`: the flame wasted (CANDLE E from the window), CANDLE S
/// on demand there, one cheated candle, the stairs.
#[test]
fn the_heart_containers_tree_burns_from_above_with_a_cheated_flame() {
    let Some(nes) = open_core() else { return };
    let mut env = episode(nes, Some("d2first"), "0_47e_0", "ow-zora", BLUE);
    assert_eq!(env.session().state().full_location(), MapLocation::new(0, 0x47, false));
    const ABOVE: (u8, u8) = (0xB0, 0x8D);
    stand(&mut env, ABOVE, Direction::E);
    assert_eq!(env.objective().map(|o| o.objective.kind), Some(ObjectiveKind::Cave));
    assert_eq!((candles(env.session()), on_demand(env.mask_rules())), (vec![Direction::S], false));
    step(&mut env, "CANDLE E");
    wait_out_the_fire(&mut env);
    stand(&mut env, ABOVE, Direction::E);
    assert!(env.session().state().blue_flame_used() && env.session().state().room().stairs_tiles().is_empty());
    assert!(on_demand(env.mask_rules()), "{:?}", env.mask_rules());
    assert_eq!(candles(env.session()), [Direction::S]);
    step(&mut env, "CANDLE S");
    for _ in 0..40 {
        if env.session().state().room().stairs_tiles() == [(22, 14)] {
            break;
        }
        step(&mut env, "WAIT 4");
    }
    assert_eq!(env.session().state().room().stairs_tiles(), [(22, 14)]);
    assert_eq!((env.cheats.cheated.candles, env.cheats.returned.candles), (1, 0));
}

/// Never as a weapon or where the route burns nothing: in 0x4d (`d3first`'s step `0x4d W -> S`), whose shop tree
/// the route leaves standing (game.yaml gives it no `cave` exit: no route burns it yet), a used blue flame comes back
/// nowhere.
#[test]
fn no_cheated_flame_where_the_route_burns_no_tree() {
    let Some(nes) = open_core() else { return };
    let mut env = episode(nes, Some("d3first"), "d3first_0_4dw_0", "ow-moblin", BLUE);
    env.session_mut().apply_ram(&[(Var::CandleUsed, 1)]);
    assert_eq!(env.session().state().full_location(), MapLocation::new(0, 0x4d, false));
    // 0x4d's shop tree at tile (26, 12): X $D0, row Y $9D; W of it facing E, E of it facing W.
    for (x, d) in [(0xB8u8, Direction::E), (0xC0, Direction::E), (0xE8, Direction::W)] {
        stand(&mut env, (x, 0x9D), d);
        assert!(env.session().state().blue_flame_used());
        assert!(!on_demand(env.mask_rules()) && candles(env.session()).is_empty(), "0x4d at X {x:#04x}");
    }
    assert_eq!(env.cheats.cheated.candles, 0);
}

/// The red candle is never limited (asm:Candle_Wield tests the flag for the blue one only): after a wasted fire
/// CANDLE W is the game's own in the window, nothing on demand, nothing cheated. And with the switch off (as every
/// route ships) the blue candle's wasted flame is gone until the next room entry, as today.
#[test]
fn no_cheated_flame_with_the_red_candle_or_with_the_switch_off() {
    let Some(nes) = open_core() else { return };
    let mut red = env(nes, true, RED);
    stand(&mut red, WINDOW, Direction::E);
    step(&mut red, "CANDLE E");
    assert!(!red.session().state().blue_flame_used() && red.session().state().var(Var::CandleUsed) == 1);
    wait_out_the_fire(&mut red);
    stand(&mut red, WINDOW, Direction::S);
    assert!(!on_demand(red.mask_rules()), "{:?}", red.mask_rules());
    assert_eq!(candles(red.session()), [Direction::W], "the red candle's own");
    step(&mut red, "CANDLE W");
    wait_for_the_stairs(&mut red);
    assert_eq!((red.cheats.cheated.candles, red.cheats.returned.candles), (0, 0));

    let mut off = env(red.into_parts().0.into_nes(), false, BLUE);
    stand(&mut off, WINDOW, Direction::E);
    step(&mut off, "CANDLE E");
    wait_out_the_fire(&mut off);
    for (at, d) in [(WINDOW, Direction::S), (WINDOW, Direction::W), (AWAY, Direction::W)] {
        stand(&mut off, at, d);
        assert!(off.session().state().blue_flame_used());
        let rules = off.mask_rules();
        assert!(!on_demand(rules) && candles(off.session()).is_empty(), "switch off: {rules:?}");
    }
    assert_eq!(off.cheats.cheated.candles, 0);
}

/// The cheat follows the family's own `items.candle` switch: a family that doesn't play the candle gets no CANDLE on
/// demand either, the route's switch on, the flame wasted, Link in the window.
#[test]
fn no_cheated_flame_for_a_family_without_the_candle() {
    let Some(nes) = open_core() else { return };
    let data = data(Some("d3first"));
    let mut config = (*data.specialists["ow-moblin"]).clone();
    config.ram_randomization = RamRandomization::default();
    config.curriculum.enabled = false;
    config.items.candle = false;
    let opts = EnvOptions { start_state: Some(START.into()), lenient_actions: true, ..Default::default() };
    let mut env = SpecialistEnv::new(Arc::new(config), data, nes, TfzStore::new(), opts).unwrap();
    env.reset(Some(0), None).unwrap();
    env.session_mut().apply_ram(&[(Var::Candle, BLUE)]);
    stand(&mut env, WINDOW, Direction::E);
    step(&mut env, "CANDLE E");
    assert!(env.session().state().blue_flame_used());
    wait_out_the_fire(&mut env);
    stand(&mut env, WINDOW, Direction::S);
    assert!(!on_demand(env.mask_rules()) && candles(env.session()).is_empty(), "{:?}", env.mask_rules());
    assert_eq!(env.cheats.cheated.candles, 0);
}

/// A cheated flame whose press the game drops (SETUP: both fire slots hold a standing fire away from the tree,
/// written behind the session's back so the mask still offers CANDLE; asm:Candle_Wield needs an empty slot): the
/// flame given back for it is taken back at once and counted `returned`, nothing cheated; offered again once a slot
/// is free, it burns the tree, one cheated candle.
#[test]
fn a_dropped_press_gives_the_flame_back_at_once() {
    let Some(nes) = open_core() else { return };
    let mut env = env(nes, true, BLUE);
    stand(&mut env, WINDOW, Direction::E);
    step(&mut env, "CANDLE E");
    wait_out_the_fire(&mut env);
    stand(&mut env, WINDOW, Direction::S);
    assert!(on_demand(env.mask_rules()));
    for slot in [0x10u16, 0x11] {
        let nes = env.session_mut().nes_mut();
        Nes::poke(nes, 0xAC + slot, 0x22); // test setup: a standing fire
        Nes::poke(nes, 0x70 + slot, 0x30);
        Nes::poke(nes, 0x84 + slot, 0xA0);
        Nes::poke(nes, 0x28 + slot, 0x3F);
    }
    env.step(Action::parse("CANDLE W").unwrap()).unwrap();
    assert_eq!((env.cheats.cheated.candles, env.cheats.returned.candles), (0, 1), "the press dropped");
    assert!(env.session().state().blue_flame_used(), "the flag set again");
    for slot in [0x10u16, 0x11] {
        Nes::poke(env.session_mut().nes_mut(), 0xAC + slot, 0);
    }
    stand(&mut env, WINDOW, Direction::S);
    assert!(on_demand(env.mask_rules()), "offered again: {:?}", env.mask_rules());
    step(&mut env, "CANDLE W");
    wait_for_the_stairs(&mut env);
    assert_eq!((env.cheats.cheated.candles, env.cheats.returned.candles), (1, 1));
}

/// A chain on `d3first` from 0x6d's entry with the blue candle (SETUP: written into the start state).
fn chain(nes: ZCore, dir: &std::path::Path, data: &Arc<GameData>) -> C {
    let mut source = common::read_state_file(&common::state_path(START)).unwrap();
    source.machine.poke(Var::Candle.addr(), BLUE);
    let path = dir.join(format!("{START}.state"));
    TfzStore::new().save(&path, &source).unwrap();
    let route = Route::load(&data.map, &data.states_dir, "d3first", None, Some(path.to_str().unwrap())).unwrap();
    let mut c = ChainEnv::new(data.clone(), nes, TfzStore::new(), route);
    let ChainStatus::Act { .. } = c.reset(Some(0), &mut ChaCha8Rng::seed_from_u64(0)).unwrap() else {
        panic!("the run ended at reset")
    };
    c
}

fn chain_step(c: &mut C, text: &str) {
    tidy(c.session_mut());
    let ChainStatus::Act { .. } = c.step(Action::parse(text).unwrap()).unwrap() else {
        panic!("{text}: the run ended at {:?}", c.session().state().full_location())
    };
}

/// The game's own reset: the flame wasted, Link goes out N into 0x5d and back in; the room entry clears
/// `HasUsedCandle`, CANDLE W is the blue candle's own again (nothing on demand) and burns the tree, nothing cheated.
#[test]
fn a_room_entry_gives_the_flame_back_naturally() {
    let Some(nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut c = chain(nes, dir.path(), &data(Some("d3first")));
    chain_step(&mut c, "WAIT 4");
    assert_eq!(c.session().state().full_location(), TREE_ROOM);
    let entry = c.session().state().link.position;
    // The flame wasted in the window (CANDLE E, not offered: through the session), the fire E of Link.
    place(c.session_mut(), WINDOW, Direction::E);
    c.session_mut().act(Action::parse("CANDLE E").unwrap()).unwrap();
    assert!(c.session().state().blue_flame_used());
    for _ in 0..40 {
        chain_step(&mut c, "WAIT 4");
        if !c.session().state().link_fire_burning() {
            break;
        }
    }
    assert!(!c.session().state().link_fire_burning() && c.session().state().room().stairs_tiles().is_empty());
    assert!(on_demand(c.mask_rules()), "the chain offers it too: {:?}", c.mask_rules());
    place(c.session_mut(), AWAY, Direction::W);
    chain_step(&mut c, "WAIT 4");
    assert!(!on_demand(c.mask_rules()), "away from the tree: {:?}", c.mask_rules());
    // Out N and back.
    place(c.session_mut(), (u8::try_from(entry.x).unwrap(), u8::try_from(entry.y).unwrap()), Direction::N);
    for _ in 0..20 {
        if c.session().state().full_location() != TREE_ROOM {
            break;
        }
        chain_step(&mut c, "MOVE N 8");
    }
    assert_eq!(c.session().state().full_location(), MapLocation::new(0, 0x5d, false));
    for _ in 0..40 {
        if c.session().state().full_location() == TREE_ROOM && c.session().state().mode() == 5 {
            break;
        }
        chain_step(&mut c, "MOVE S 8");
    }
    assert_eq!(c.session().state().full_location(), TREE_ROOM);
    assert!(!c.session().state().blue_flame_used(), "the room entry cleared the flag");
    place(c.session_mut(), WINDOW, Direction::S);
    chain_step(&mut c, "WAIT 4");
    assert!(!on_demand(c.mask_rules()), "{:?}", c.mask_rules());
    assert_eq!(candles(c.session()), [Direction::W], "the blue candle's own flame");
    chain_step(&mut c, "CANDLE W");
    for _ in 0..40 {
        if c.session().state().room().stairs_tiles() == [TREE] {
            break;
        }
        chain_step(&mut c, "WAIT 4");
    }
    assert_eq!(c.session().state().room().stairs_tiles(), [TREE]);
    assert_eq!((c.cheated()[CheatItem::Candles], c.context().1.room.candles), (0, 0), "nothing cheated");
}

/// With the flame not yet used the switch is inert: the same actions from the same start play the same frames, RAM,
/// masks and rewards with it on and off, the tree burned by the blue candle's own flame.
#[test]
fn the_switch_changes_nothing_while_the_flame_is_unused() {
    let Some(nes) = open_core() else { return };
    let Some(nes2) = open_core() else { return };
    let (mut on, mut off) = (env(nes, true, BLUE), env(nes2, false, BLUE));
    for env in [&mut on, &mut off] {
        place(env.session_mut(), WINDOW, Direction::S);
    }
    let script = std::iter::once("WAIT 4").chain(["CANDLE W"]).chain(std::iter::repeat_n("WAIT 4", 30));
    for (i, text) in script.enumerate() {
        let action = Action::parse(text).unwrap();
        let results: Vec<_> = [&mut on, &mut off]
            .into_iter()
            .map(|env| {
                tidy(env.session_mut());
                let allowed = env.session().mask().is_allowed(&action);
                let r = env.step(action).unwrap();
                let mask = format!("{}", env.session().mask());
                (allowed, r.reward, r.terminated, r.truncated, env.mask_rules().to_vec(), mask, env.session().frame())
            })
            .collect();
        assert_eq!(results[0], results[1], "step {i} {text}");
        assert!(results[0].0, "step {i} {text}: offered");
        assert!(on.session().state().ram() == off.session().state().ram(), "step {i} {text}: RAM");
        assert!(!on_demand(on.mask_rules()));
    }
    assert_eq!(on.session().state().room().stairs_tiles(), [TREE]);
    assert!(!on.cheats.cheated.any() && !off.cheats.cheated.any(), "nothing cheated");
    // What each route's records name (the route's own data, `zelda::cheats::Counted`): candles only with the cheat.
    let names = |env: &Env| env.cheats.cheated.items().iter().map(|item| item.name()).collect::<Vec<_>>();
    assert_eq!(names(&on), ["bombs", "keys", "rupees", "candles"]);
    assert_eq!(names(&off), ["bombs", "keys", "rupees"]);
    let plain = env::specialist_env::cheated_json(&off.cheats.cheated);
    assert_eq!(plain, serde_json::json!({"bombs": 0, "keys": 0, "rupees": 0}));
}

/// A chain counts it as the specialist env does: the flame wasted, CANDLE W on demand in the window, chosen by the
/// chain's acting family, one cheated candle in the run's tally, nothing outstanding in its context, the stairs.
#[test]
fn a_chain_counts_the_cheated_candle() {
    let Some(nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut c = chain(nes, dir.path(), &data(Some("d3first")));
    chain_step(&mut c, "WAIT 4");
    place(c.session_mut(), WINDOW, Direction::E);
    c.session_mut().act(Action::parse("CANDLE E").unwrap()).unwrap();
    for _ in 0..40 {
        chain_step(&mut c, "WAIT 4");
        if !c.session().state().link_fire_burning() {
            break;
        }
    }
    place(c.session_mut(), WINDOW, Direction::S);
    chain_step(&mut c, "WAIT 4");
    assert!(on_demand(c.mask_rules()) && candles(c.session()) == [Direction::W], "{:?}", c.mask_rules());
    chain_step(&mut c, "CANDLE W");
    assert_eq!((c.cheated()[CheatItem::Candles], c.context().1.room.candles), (1, 0));
    for _ in 0..40 {
        if c.session().state().room().stairs_tiles() == [TREE] {
            break;
        }
        chain_step(&mut c, "WAIT 4");
    }
    assert_eq!(c.session().state().room().stairs_tiles(), [TREE]);
    assert_eq!(c.cheated()[CheatItem::Candles], 1);
    // The run's room record names the candle beside the three: the route's cheats say so.
    let record = c.result().expect("the run's result").to_json();
    let room = record["rooms"].as_array().unwrap().last().unwrap();
    let zero = serde_json::json!(0);
    assert_eq!(room["cheated_candles"], 1, "{room}");
    assert_eq!((&room["cheated_bombs"], &room["cheated_keys"], &room["cheated_rupees"]), (&zero, &zero, &zero));
    // On the shipped data (no route has the cheat) the same chain's record names no candle.
    let Some(nes) = open_core() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut plain = chain(nes, dir.path(), &data(None));
    chain_step(&mut plain, "WAIT 4");
    let record = plain.result().expect("the run's result").to_json();
    let room = record["rooms"].as_array().unwrap().last().unwrap();
    assert!(room.get("cheated_candles").is_none() && room.get("cheated_rupees").is_some(), "{room}");
}

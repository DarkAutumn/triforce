//! Items the 100% route holds and `d3first` switches off or never takes, against the real game (AGENTS.md "A feature
//! switched off for the route stays working"; `~/zelda/research/hundred/AUDIT.md`): the magic boomerang's flight
//! beside the wooden one's, a thrown boomerang's stun and a candle fire's burn credited to the step that made them
//! (the look-ahead, `zelda::change`), the blue candle's one fire a screen, and a touch's cost under each ring.
//! Every case plays the action by the session, as a network's step does, with the inventory written first.
#![cfg(feature = "zcore")]

mod common;

use common::{load_named_state, open_core};
use parking_lot::Mutex;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;
use std::sync::Arc;
use zcore::ZCore;
use zelda::object_rules::touch_damage;
use zelda::{Action, ActionKind, Change, GameMap, LoadOptions, LookAhead, Session, Var};

type S = Session<ZCore>;

/// Inventory bytes (asm:InvBoomerang, asm:InvMagicBoomerang, asm:InvCandle, asm:InvRing) and the B item's slot.
const INV_BOOMERANG: u16 = 0x674;
const INV_MAGIC_BOOMERANG: u16 = 0x675;
const INV_CANDLE: u16 = 0x65B;
const INV_RING: u16 = 0x662;
const SELECTED_ITEM: u16 = 0x656;
const BOOMERANG_SLOT: u8 = 0;
const CANDLE_SLOT: u8 = 4;
/// The blue candle's use in this room (asm:HasUsedCandle).
const USED_CANDLE: usize = 0x513;
/// Link's X and Y, an object slot's state and X (asm:ObjX, asm:ObjY, asm:ObjState + slot).
const LINK_X: u16 = 0x70;
const LINK_Y: u16 = 0x84;
const OBJ_STATE: usize = 0xAC;
const OBJ_X: usize = 0x70;
/// The boomerang's slot and the two fire slots.
const BOOMERANG: usize = 0x0F;
const FIRES: [usize; 2] = [0x10, 0x11];
/// A dungeon room of three Stalfos (1x33 from S, chain 0): stunned by a boomerang, burned by a fire, half a heart a
/// touch.
const STALFOS_ROOM: &str = "1_33s_0";

fn session(look_ahead: LookAhead) -> Option<S> {
    let mut s = Session::new(open_core()?, Arc::new(GameMap::builtin()));
    s.look_ahead = look_ahead;
    Some(s)
}

/// Loads `name` and writes `inventory` (address, value): test setup.
fn load(s: &mut S, name: &str, inventory: &[(u16, u8)]) {
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    for &(addr, value) in inventory {
        s.nes_mut().poke(addr, value);
    }
    s.apply_ram(&[]);
}

fn act(s: &mut S, text: &str) -> Change {
    s.act(Action::parse(text).unwrap()).unwrap()
}

/// Into the Stalfos room and three steps up its doorway, the monsters out.
fn enter_stalfos_room(s: &mut S, inventory: &[(u16, u8)]) {
    load(s, STALFOS_ROOM, inventory);
    for _ in 0..3 {
        act(s, "MOVE N 16");
    }
    assert!(s.state().enemies.iter().any(|e| e.is_active()), "the room's monsters are out");
}

/// Link set down (test setup) `gap` pixels W of the live monster `nth` on its row, at rest on the grid; None when
/// that spot is outside the room's floor. Returns the monster's slot.
fn stand_west_of(s: &mut S, nth: usize, gap: i32) -> Option<u8> {
    let state = s.state().clone();
    let e = state.enemies.iter().filter(|e| e.is_active() && !e.is_dying()).nth(nth)?;
    let (x, y) = ((e.position.x - gap) & !7, (e.position.y - 5) & !7 | 5);
    if !(0x20..=0xD0).contains(&x) || !(0x5D..=0xBD).contains(&y) {
        return None;
    }
    s.nes_mut().poke(LINK_X, x as u8);
    s.nes_mut().poke(LINK_Y, y as u8);
    s.apply_ram(&[]);
    Some(e.index)
}

/// The farthest the boomerang's slot gets E of where Link threw it on the start screen (no monster), and whether it
/// came back to him (the slot empty again) within 300 frames.
fn boomerang_reach(s: &mut S, magic: bool) -> (i32, i32, bool) {
    let inventory =
        [(INV_BOOMERANG, u8::from(!magic)), (INV_MAGIC_BOOMERANG, u8::from(magic)), (SELECTED_ITEM, BOOMERANG_SLOT)];
    load(s, "start", &inventory);
    let x0 = s.state().link.position.x;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = seen.clone();
    s.set_frame_sink(Some(Box::new(move |n: &ZCore| {
        let ram = n.ram();
        sink.lock().push((ram[OBJ_STATE + BOOMERANG], ram[OBJ_X + BOOMERANG]));
    })));
    act(s, "BOOMERANG E");
    s.press(0, 300);
    s.set_frame_sink(None);
    let frames = seen.lock().clone();
    let flying: Vec<i32> = frames.iter().filter(|(state, _)| *state != 0).map(|&(_, x)| i32::from(x)).collect();
    assert!(!flying.is_empty(), "a boomerang was thrown (magic {magic})");
    let far = *flying.iter().max().unwrap();
    (far - x0, far, frames.last().is_some_and(|(state, _)| *state == 0))
}

/// The wooden boomerang turns back a fixed way out; the magic one flies on to the room's bound (zelda-asm items.md
/// "Boomerang (wooden, magic)"; the reach `zelda::exposed` gives each: 83 pixels, and no limit). Both come back.
#[test]
fn the_magic_boomerang_flies_to_the_rooms_bound_and_the_wooden_one_turns_back() {
    let Some(mut s) = session(LookAhead::Off) else { return };
    let (wood, _, wood_back) = boomerang_reach(&mut s, false);
    let (magic, magic_x, magic_back) = boomerang_reach(&mut s, true);
    assert!(wood_back && magic_back, "both come back to Link");
    assert!((40..=83).contains(&wood), "the wooden one turns back inside its reach: {wood} pixels");
    assert!(magic >= wood + 24, "the magic one flies on: {magic} pixels against {wood}");
    assert!(magic_x >= 0xD8, "to the room's E bound: X {magic_x:#04x}");
}

/// Plays WAITs until `done` (at most 60) and returns each step's change.
fn wait_until(s: &mut S, done: impl Fn(&S) -> bool) -> Vec<Change> {
    let mut steps = Vec::new();
    for _ in 0..60 {
        if done(s) {
            break;
        }
        steps.push(act(s, "WAIT 4"));
    }
    steps
}

/// A thrown boomerang's stun is the throw's (the look-ahead, `zelda::change`): the step that throws it names the
/// monsters it will stun, they are the ones the game then stuns, and no later step is paid for them again. The magic
/// boomerang, from a spot on a Stalfos's row; the first Stalfos and distance that gives a stun is the case.
#[test]
fn a_thrown_boomerangs_stun_is_credited_to_the_throw() {
    let Some(mut s) = session(LookAhead::All) else { return };
    let inventory = [(INV_MAGIC_BOOMERANG, 1), (SELECTED_ITEM, BOOMERANG_SLOT)];
    let mut stuns = 0;
    for (nth, gap) in [(0, 0x30), (1, 0x30), (2, 0x30), (0, 0x20), (1, 0x20), (2, 0x20)] {
        enter_stalfos_room(&mut s, &inventory);
        if stand_west_of(&mut s, nth, gap).is_none() {
            continue;
        }
        let throw = act(&mut s, "BOOMERANG E");
        let predicted: BTreeSet<u8> = throw.enemies_stunned.iter().copied().collect();
        let mut stunned: BTreeSet<u8> =
            throw.state.enemies.iter().filter(|e| e.stun_timer > 0).map(|e| e.index).collect();
        let later = wait_until(&mut s, |s| s.nes().ram()[OBJ_STATE + BOOMERANG] == 0);
        for step in &later {
            stunned.extend(step.state.enemies.iter().filter(|e| e.stun_timer > 0).map(|e| e.index));
            assert!(step.enemies_stunned.is_empty(), "Stalfos {nth} at {gap:#x}: a stun paid again after the throw");
        }
        assert_eq!(predicted, stunned, "Stalfos {nth} at {gap:#x}: the throw's credit is what the game stunned");
        stuns += predicted.len();
    }
    assert!(stuns > 0, "no case stunned a Stalfos: the test's spots need a new look");
}

/// One candle fire against one Stalfos: what each step was credited (`Change::enemies_hit`) from the step that lit
/// it until the fire is out, and what the game took from each monster in that time (a death: all it had).
struct Burn {
    /// (slot, damage) credited to the CANDLE step.
    lit: Vec<(u8, i32)>,
    /// The same for each later step that was credited anything, with the fire's state when that step ended.
    later: Vec<(Vec<(u8, i32)>, u8)>,
    /// (slot, health lost) by the game's own count.
    taken: Vec<(u8, i32)>,
}

/// The red candle (the 100% route's, from Level 7) lit E at each of the test's spots beside a Stalfos, then WAITs
/// until the fire is out; the cases in which a fire burned something.
fn candle_burns(s: &mut S) -> Vec<Burn> {
    let inventory = [(INV_CANDLE, 2), (SELECTED_ITEM, CANDLE_SLOT)];
    let fire = |s: &S| FIRES.iter().map(|&slot| s.nes().ram()[OBJ_STATE + slot]).max().unwrap_or(0);
    let mut burns = Vec::new();
    for (nth, gap) in [(0, 0x20), (1, 0x20), (2, 0x20), (0, 0x30), (1, 0x30), (2, 0x30), (0, 0x18), (1, 0x18)] {
        enter_stalfos_room(s, &inventory);
        if stand_west_of(s, nth, gap).is_none() {
            continue;
        }
        let before: Vec<(u8, i32)> = s.state().enemies.iter().map(|e| (e.index, e.health)).collect();
        let lit = act(s, "CANDLE E");
        if fire(s) == 0 {
            continue; // Link was hit before the press: no fire, no case.
        }
        let mut later = Vec::new();
        let mut last = lit.state.clone();
        for _ in 0..60 {
            if fire(s) == 0 {
                break;
            }
            let step = act(s, "WAIT 4");
            if !step.enemies_hit.is_empty() {
                later.push((step.enemies_hit.clone(), fire(s)));
            }
            last = step.state.clone();
        }
        let taken: Vec<(u8, i32)> = before
            .iter()
            .filter_map(|&(slot, health)| {
                let now = last.enemies.iter().find(|e| e.index == slot && !e.is_dying()).map_or(0, |e| e.health);
                (now < health).then_some((slot, health - now))
            })
            .collect();
        if !taken.is_empty() {
            burns.push(Burn { lit: lit.enemies_hit.clone(), later, taken });
        }
    }
    assert!(!burns.is_empty(), "no case burned a Stalfos: the test's spots need a new look");
    burns
}

/// A candle fire's burn is paid once and in full (the look-ahead's `Flame` weapons, `zelda::change`): over the step
/// that lit the fire and the steps until it is out, each monster is credited exactly what the game took from it.
#[test]
fn a_candle_fires_burn_is_paid_once_and_in_full() {
    let Some(mut s) = session(LookAhead::All) else { return };
    for burn in candle_burns(&mut s) {
        let mut credited: Vec<(u8, i32)> = Vec::new();
        for &(slot, damage) in burn.lit.iter().chain(burn.later.iter().flat_map(|(hits, _)| hits)) {
            match credited.iter_mut().find(|(s, _)| *s == slot) {
                Some(entry) => entry.1 += damage,
                None => credited.push((slot, damage)),
            }
        }
        credited.sort_unstable();
        let mut taken = burn.taken.clone();
        taken.sort_unstable();
        assert_eq!(credited, taken, "credited over the fire's life against what the game took");
    }
}

/// What a run that fights with the candle needs (the owner's reminder for the 100% run, Dec 13: "candle usage
/// uncapped") and does not have: the whole burn credited to the CANDLE step, as a bomb's blast is to the BOMB step.
/// Today the look-ahead starts when the fire comes to rest (`GameView::animation_state` reads a fire as active in
/// state `$22` only; it flies in `$21` for its first 31 frames, zelda-asm items.md "Candle"), which is after the
/// CANDLE step has ended: a burn while the fire flies is credited to whichever step it falls in, and the burns of the
/// standing fire to the step during which it came to rest (the case here: 1 of the Stalfos's 2 to the CANDLE step,
/// 1 to the fourth WAIT after it). Ignored until the look-ahead follows a fire from its first frame: that changes
/// what every CANDLE step is paid in training (7x0d's Wallmasters on `d3first` too), so it is the lead's to schedule
/// (`~/zelda/research/hundred/AUDIT.md` "Findings").
#[test]
#[ignore = "the candle's look-ahead starts when the fire comes to rest, a step or more after CANDLE"]
fn a_candle_fires_burn_is_credited_to_the_step_that_lit_it() {
    let Some(mut s) = session(LookAhead::All) else { return };
    for burn in candle_burns(&mut s) {
        assert!(burn.later.is_empty(), "a later step was credited: {:?}", burn.later);
        let (mut lit, mut taken) = (burn.lit.clone(), burn.taken.clone());
        lit.sort_unstable();
        taken.sort_unstable();
        assert_eq!(lit, taken, "the CANDLE step's credit against what the fire took");
    }
}

/// Where the credit lands today, pinned so that a change to it is seen (the ignored test above is where it should):
/// some case here credits a step after CANDLE with part of the burn, a step that ends with the fire standing
/// (state `$22`).
#[test]
fn a_standing_fires_burn_is_credited_when_the_fire_comes_to_rest() {
    let Some(mut s) = session(LookAhead::All) else { return };
    let burns = candle_burns(&mut s);
    let at_rest = burns.iter().flat_map(|b| &b.later).filter(|(_, fire)| *fire == 0x22).count();
    let all: Vec<_> = burns.iter().map(|b| (&b.lit, &b.later, &b.taken)).collect();
    assert!(at_rest > 0, "no step after CANDLE was credited with the fire at rest: {all:?}");
}

/// The blue candle lights one fire a screen (asm:Candle_Wield: `HasUsedCandle`); the red one any number. The mask's
/// CANDLE follows: offered with the blue candle unused, gone once its fire is lit and still gone when the fire is
/// out, back with the red candle in the same room.
#[test]
fn the_blue_candle_is_offered_once_a_screen_and_the_red_one_again() {
    let Some(mut s) = session(LookAhead::Off) else { return };
    let candle = ActionKind::Candle.index();
    enter_stalfos_room(&mut s, &[(INV_CANDLE, 1), (SELECTED_ITEM, CANDLE_SLOT)]);
    assert_eq!(s.nes().ram()[USED_CANDLE], 0);
    assert!(s.mask().kind[candle], "the blue candle, unused in this room");
    act(&mut s, "CANDLE N");
    assert_eq!(s.nes().ram()[USED_CANDLE], 1, "the fire is lit");
    wait_until(&mut s, |s| FIRES.iter().all(|&slot| s.nes().ram()[OBJ_STATE + slot] == 0));
    assert!(!s.mask().kind[candle], "used: no second fire in this room");
    s.nes_mut().poke(INV_CANDLE, 2);
    s.apply_ram(&[]);
    assert!(s.mask().kind[candle], "the red candle lights again");
}

/// A monster's touch costs Link what `object_rules::touch_damage` says for his ring (asm:Link_BeHarmed: the damage
/// halved by the blue ring and halved again by the red): Link set down on a Stalfos with full hearts, one step, the
/// loss read from the game's own two bytes (hearts filled and the partial heart, 256 to a heart). `GameView::health`
/// counts in half hearts as the game draws them, so under a ring it shows no loss until one crosses a half
/// (`health_lost` here: half a heart, then nothing twice).
#[test]
fn a_touch_costs_what_the_ring_leaves() {
    let Some(mut s) = session(LookAhead::Off) else { return };
    let raw = |s: &S| {
        let state = s.state();
        (state.var(Var::HeartsAndContainers) & 0x0F) * 256 + state.var(Var::PartialHearts)
    };
    let (mut costs, mut seen) = (Vec::new(), Vec::new());
    for ring in 0..=2u8 {
        enter_stalfos_room(&mut s, &[(INV_RING, ring)]);
        s.apply_ram(&[(Var::HeartsAndContainers, 0x22), (Var::PartialHearts, 0xFF)]);
        let state = s.state().clone();
        let e = state.enemies.iter().find(|e| e.is_active() && !e.is_dying()).expect("a Stalfos");
        s.nes_mut().poke(LINK_X, e.position.x as u8);
        s.nes_mut().poke(LINK_Y, e.position.y as u8);
        s.apply_ram(&[]);
        let before = raw(&s);
        let hit = act(&mut s, "WAIT 4");
        let want = (f64::from(touch_damage(e.id, ring)) * 256.0).round() as i32;
        assert!(want > 0, "a Stalfos harms on touch");
        assert_eq!(before - raw(&s), want, "ring {ring}: the game's loss against the rule's, in 256ths of a heart");
        costs.push(want);
        seen.push(hit.health_lost);
    }
    assert_eq!(costs, [128, 64, 32], "half a heart, halved by each ring");
    assert_eq!(seen, [0.5, 0.0, 0.0], "in half hearts: a quarter and an eighth off a full heart show nothing");
}

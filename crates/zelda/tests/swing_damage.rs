//! What a step says a swing did, against the game's memory, with the sword and the wand on one press
//! (docs/wand-swing-study.md 5): the two counts the wand breaks, and their repair in a session that counts by damage.
//!
//! The lab: six Blue Goriyas' room, the clock on, one monster held where it is wanted and the rest out of the way, by
//! RAM writes between steps (test setup); the swings are the executor's presses.
#![cfg(feature = "zcore")]

mod common;

use common::{load_named_state, named_states, open_core, to_play};
use parking_lot::Mutex;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use zcore::ZCore;
use zelda::actions::Form;
use zelda::enums::{ObjectClass, enemy};
use zelda::ledger::{Burn, SwingHit};
use zelda::wand::{self, WandSwing};
use zelda::{Action, ActionKind, Change, Direction, GameMap, LoadOptions, LookAhead, Session};

type S = Session<ZCore>;

const X: u16 = 0x70;
const Y: u16 = 0x84;
const DIR: u16 = 0x98;
const HP: u16 = 0x485;
const FLASH: u16 = 0x4F0;
const CLOCK: u16 = 0x66C;
const SWORD: u16 = 0x657;
const LINK: (u8, u8) = (0x78, 0x8D);

/// The room with `sword`, the wand on B and the book or not; `slot`'s monster, its health `hp`, at `at` from Link's
/// corner, who faces `facing`; the others stand in the bottom right corner.
fn lab(sword: u8, book: bool, hp: u8, at: (i32, i32), facing: Direction) -> Option<(S, u8)> {
    let mut s = Session::new(open_core()?, Arc::new(GameMap::builtin()));
    s.look_ahead = LookAhead::All;
    s.load(&load_named_state("7_19w_0"), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    s.press(0, 240);
    let slots: Vec<u8> = s.state().enemies.iter().map(|e| e.index).collect();
    let slot = slots[0];
    let nes = s.nes_mut();
    for (addr, value) in [(SWORD, sword), (wand::INV_ROD, 1), (wand::INV_BOOK, u8::from(book)), (0x656, wand::SLOT)] {
        nes.poke(addr, value);
    }
    for (addr, value) in [(CLOCK, 1), (X, LINK.0), (Y, LINK.1), (DIR, facing.value()), (0x394, 0), (FLASH, 0)] {
        nes.poke(addr, value);
    }
    for &other in &slots {
        place(nes, other, (0xD0, 0xBD));
    }
    place(nes, slot, ((i32::from(LINK.0) + at.0) as u8, (i32::from(LINK.1) + at.1) as u8));
    nes.poke(HP + u16::from(slot), hp << 4);
    s.apply_ram(&[]);
    Some((s, slot))
}

fn place(nes: &mut ZCore, slot: u8, (x, y): (u8, u8)) {
    let slot = u16::from(slot);
    for (addr, value) in [(X, x), (Y, y), (0xC0, 0), (0xD3, 0), (FLASH, 0)] {
        nes.poke(addr + slot, value);
    }
}

fn both(direction: Direction) -> WandSwing {
    WandSwing { direction, sword: true, split: false }
}

/// The blade leaves a monster of health 2 with 1 and the rod kills it on the same frame: the swing took all 2. The
/// game leaves the dying monster's health byte at 1, so a count by the byte's fall says 1: any%'s count, where one
/// frame never has two weapons, and unchanged.
#[test]
fn a_kill_by_both_weapons_counts_all_the_health() {
    for (by_damage, want) in [(false, 1), (true, 2)] {
        let Some((mut s, slot)) = lab(1, false, 2, (16, 0), Direction::E) else { return };
        s.set_count_by_damage(by_damage);
        let change = s.swing_wand(both(Direction::E)).unwrap();
        assert!(change.observed.enemies_killed.contains(&slot), "blade and rod kill it: {:?}", change.observed);
        assert_eq!((&change.observed.enemies_hit, &change.enemies_hit), (&vec![(slot, want)], &vec![(slot, want)]));
        assert_eq!(change.count.is_some(), by_damage);
        let landed = change.count.map(|c| c.landed);
        let kind = change.previous.enemy_by_index(slot).unwrap().id;
        assert_eq!(landed, by_damage.then(|| vec![SwingHit { slot, kind, units: 2, burn: Burn::No }]));
    }
}

/// The shot lands on a monster the look-ahead also saw burned by its fire; the monster is then carried out of the fire.
/// The burns never land. Slot by slot nothing is unlanded; the swing's account says which units did not come.
#[test]
fn burns_that_never_land_are_told() {
    let Some((mut s, slot)) = lab(1, true, 15, (48, 0), Direction::E) else { return };
    s.set_count_by_damage(true);
    let change = s.swing_wand(both(Direction::E)).unwrap();
    let p = change.credit.predictions.iter().find(|p| p.rod).expect("the magic shot's look-ahead").clone();
    let units = |hits: &[SwingHit]| hits.iter().map(|h| (h.slot, h.units, h.burn != Burn::No)).collect::<Vec<_>>();
    let predicted = units(&p.swing.as_ref().expect("the swing's account").predicted);
    assert_eq!(predicted, vec![(slot, 2, false), (slot, 1, true), (slot, 1, true)]);
    let wait = Action::new(ActionKind::Wait, Direction::S, 4).unwrap();
    let mut played = u64::from(change.frames);
    for _ in 0..60 {
        if s.state().peek(wand::ADDR_SHOT) == 0 {
            place(s.nes_mut(), slot, (0x30, 0x65));
            s.apply_ram(&[]);
        }
        let c = s.act(wait).unwrap();
        if let Some(st) = c.credit.settled.iter().find(|st| st.id == p.id) {
            assert!(!st.any_unlanded(), "{st:?}");
            let swing = st.swing.as_ref().expect("the account");
            assert_eq!((units(&swing.predicted), units(&swing.landed)), (predicted, vec![(slot, 2, false)]));
            assert_eq!(swing.frames, played, "the frames between the two steps' pay");
            return;
        }
        played += u64::from(c.frames);
    }
    panic!("never settled");
}

/// WAITs until every shot and fire of `s`'s swings is over: the steps.
fn settle(s: &mut S) -> Vec<Change> {
    let mut steps = Vec::new();
    while !s.ledger().predictions().is_empty() {
        assert!(steps.len() < 40, "never settled");
        steps.push(s.act(Action::new(ActionKind::Wait, Direction::S, 8).unwrap()).unwrap());
    }
    steps
}

/// The units account `id` landed, settled in one of `steps`.
fn landed_by(id: u64, steps: &[Change]) -> i32 {
    let settled = steps.iter().flat_map(|c| &c.credit.settled).find(|st| st.id == id).expect("settled");
    settled.swing.as_ref().expect("a swing's account").landed.iter().map(|h| h.units).sum()
}

fn units(hits: &[SwingHit]) -> i32 {
    hits.iter().map(|h| h.units).sum()
}

/// The hit that uses up Ganon's health: the game fills it again, turns him brown and takes the death back, all on that
/// frame (asm:Ganon_CheckCollisions). It takes what he had left like any other, with every sword.
#[test]
fn the_hit_that_turns_ganon_brown_counts() {
    for (sword, hp) in [(3, 3), (3, 4), (2, 1), (1, 1)] {
        let Some(core) = open_core() else { return };
        let mut s = Session::new(core, Arc::new(GameMap::builtin()));
        s.look_ahead = LookAhead::All;
        s.set_count_by_damage(true);
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        s.load(&load_named_state("9_42s_0"), &LoadOptions::default(), &mut rng).unwrap();
        // His opening scene holds Link for 300 frames or so.
        s.press(0, 400);
        let slot = s.state().enemies.iter().find(|e| e.id == enemy::GANON).expect("Ganon").index;
        let nes = s.nes_mut();
        for (addr, value) in [(SWORD, sword), (0x66F, 0xF8), (X, LINK.0), (Y, LINK.1), (DIR, Direction::E.value()), (0x394, 0)] {
            nes.poke(addr, value);
        }
        // Blue, invisible, hittable, his middle (16 pixels in) where the blade comes out; nothing else in the room.
        let at = u16::from(slot);
        for (addr, value) in [(X, LINK.0 + 4), (Y, LINK.1 - 8), (0xAC, 0), (0x28, 0), (HP, hp << 4), (FLASH, 0)] {
            nes.poke(addr + at, value);
        }
        s.apply_ram(&[]);
        let change = s.act(Action::new(ActionKind::Sword, Direction::E, 0).unwrap()).unwrap();
        assert_ne!(change.state.peek(0xAC + at), 0, "sword {sword}: he is brown");
        let landed = &change.count.as_ref().unwrap().landed;
        assert_eq!((units(landed), landed.len()), (i32::from(hp), 1), "sword {sword}, health {hp}: {landed:?}");
        assert_eq!(change.observed.enemies_hit, vec![(slot, i32::from(hp))], "and is no miss");
    }
}

/// A magic shot replaces a beam still flying (asm:Sword_UpdateSwordOrRod@MakeMagicShot): what it hits is its own
/// swing's, on the very frame it is made (27 pixels off, out of the blade's reach) or a few later, and the beam's
/// account ends with nothing.
#[test]
fn a_magic_shots_hit_is_not_the_replaced_beams() {
    for away in [27, 34] {
        let Some((mut s, slot)) = lab(3, false, 15, (0, 48), Direction::E) else { return };
        s.set_count_by_damage(true);
        s.nes_mut().poke(0x66F, 0xFF);
        s.nes_mut().poke(0x670, 0xFF);
        s.apply_ram(&[]);
        let fired = s.act(Action::new(ActionKind::Beams, Direction::E, 0).unwrap()).unwrap();
        let beam = fired.credit.predictions.iter().find(|p| p.swing.is_some()).expect("the beam's account").id;
        assert_eq!(s.state().peek(wand::ADDR_SHOT), 0x10, "the beam flies");
        // On a row of its own, clear of the monster the next shot meets.
        s.nes_mut().poke(X + 0x0E, 0x30);
        s.nes_mut().poke(Y + 0x0E, 0x65);
        place(s.nes_mut(), slot, (LINK.0 + away, LINK.1));
        s.apply_ram(&[]);
        let mut steps = vec![s.swing_wand(both(Direction::E)).unwrap()];
        steps.extend(settle(&mut s));
        assert_eq!(landed_by(beam, &steps), 0, "{away} px: the beam hit nothing");
        let own: i32 = steps.iter().map(|c| units(&c.count.as_ref().unwrap().landed)).sum();
        let later = steps[0].credit.predictions.iter().filter(|p| p.swing.is_some()).map(|p| landed_by(p.id, &steps));
        assert_eq!(own + later.sum::<i32>(), 2, "{away} px: the magic shot's 2");
    }
}

/// A shot made point-blank lights its fire on the frame it is made, in a slot another fire just left: the burns are the
/// swing's all the same.
#[test]
fn a_fire_lit_where_another_burned_out_is_the_swings() {
    let Some((mut s, slot)) = lab(3, true, 15, (27, 0), Direction::E) else { return };
    s.set_count_by_damage(true);
    let nes = s.nes_mut();
    for (addr, value) in [(0xBC, wand::FIRE_STATE), (X + 0x10, 0x30), (Y + 0x10, 0x6D), (0x28 + 0x10, 5)] {
        nes.poke(addr, value);
    }
    s.apply_ram(&[]);
    let mut steps = vec![s.swing_wand(both(Direction::E)).unwrap()];
    let state = s.state();
    assert_eq!((state.peek(0xBC), state.peek(X + 0x10) > 0x80), (wand::FIRE_STATE, true), "the new fire is in the slot");
    let fire = steps[0].credit.predictions.iter().find(|p| p.swing.is_some()).expect("the fire's account").id;
    let hp = |s: &S| i32::from(s.state().peek(HP + u16::from(slot)) >> 4);
    let before = hp(&s);
    steps.extend(settle(&mut s));
    assert!(before > hp(&s), "it burns");
    assert_eq!(landed_by(fire, &steps), before - hp(&s));
}

/// With an arrow in the rod's slot only the sword of a double press swings (asm:Rod_Wield): no wand's swing, so no
/// wand's cost, and the arrow's hits are not the swing's.
#[test]
fn an_arrow_in_its_slot_keeps_the_wand_out_of_the_swing() {
    let Some((mut s, slot)) = lab(3, false, 15, (16, 0), Direction::E) else { return };
    s.set_count_by_damage(true);
    // An arrow flying south, over a second monster on its way.
    let other = s.state().enemies.iter().map(|e| e.index).find(|&i| i != slot).expect("another Goriya");
    let nes = s.nes_mut();
    for (addr, value) in [(0xBE, 0x10), (X + 0x12, 0x30), (Y + 0x12, 0x65), (DIR + 0x12, 4), (0x3BC + 0x12, 0xC0), (0x659, 1)] {
        nes.poke(addr, value);
    }
    place(nes, other, (0x30, 0x7D));
    s.apply_ram(&[]);
    let hp = |c: &Change, i: u8| i32::from(c.state.peek(HP + u16::from(i)) >> 4);
    let before = i32::from(s.state().peek(HP + u16::from(other)) >> 4);
    let change = s.swing_wand(both(Direction::E)).unwrap();
    assert_eq!((change.wand, hp(&change, slot)), (None, 11), "the sword alone");
    let count = change.count.as_ref().unwrap();
    assert_eq!(count.landed.iter().map(|h| (h.slot, h.units)).collect::<Vec<_>>(), vec![(slot, 4)]);
    let shot = before - hp(&change, other);
    assert!(shot > 0, "the arrow hits the other");
    assert_eq!(count.others, vec![(other, shot)]);
}

/// Evaluation looks ahead for bombs alone: a swing's shot still has its account, all of it settled when it is over, and
/// no step's hit is another weapon's.
#[test]
fn a_shot_nobody_looked_ahead_for_has_its_account() {
    for book in [false, true] {
        let Some((mut s, _)) = lab(3, book, 15, (48, 0), Direction::E) else { return };
        s.set_count_by_damage(true);
        s.look_ahead = LookAhead::Bombs;
        let mut steps = vec![s.swing_wand(both(Direction::E)).unwrap()];
        let shot = steps[0].credit.predictions.iter().find(|p| p.swing.is_some()).expect("the shot's account").clone();
        assert_eq!(shot.swing.unwrap().predicted, vec![]);
        steps.extend(settle(&mut s));
        assert_eq!(landed_by(shot.id, &steps), if book { 4 } else { 2 });
        assert!(steps.iter().all(|c| c.count.as_ref().unwrap().others.is_empty()));
    }
}

type Ram = [u8; 0x800];

const TYPE: usize = 0x34F;
const SPARKLE: usize = 0x405;
/// The game modes monsters are fought in: a room, a cellar, a cave.
const PLAY: [u8; 3] = [5, 9, 0xB];
/// What a Manhandla hand, a Patra eye or a Moldorm's tail turns into as it dies.
const DEAD_DUMMY: u8 = 0x5D;
/// Manhandla's base, which loses health and can't die.
const BASE: usize = 5;

/// The health the monsters lose from frame `a` to `b`, by the type hit: the fall of a health byte, or all of it (1 at
/// 0) where the monster starts to die or turns into the dead dummy; a worm's tail that does is moved onto the segment
/// that was hit, whose health it was. Blue Ganon's hit that turns him brown: what he had. Gleeok's heads share slot 5's
/// byte: its fall, or all of it where a head is gone. A body no weapon can kill counts nothing, nor do the monsters that
/// die with their ringleader.
fn lost(a: &Ram, b: &Ram, heads: impl Fn(&Ram) -> usize) -> Vec<(u8, i32)> {
    let hp = |r: &Ram, s: usize| i32::from(r[usize::from(HP) + s] >> 4);
    let mut out = Vec::new();
    for s in 1..0xC {
        let id = a[TYPE + s];
        let body = (enemy::GLEEOK..=enemy::GLEEOK4).contains(&id) || (id == enemy::MANHANDLA && s == BASE);
        if ObjectClass::of(id) != ObjectClass::Monster || body || a[SPARKLE + s] != 0 {
            continue;
        }
        let died = b[TYPE + s] == DEAD_DUMMY || (b[TYPE + s] == id && b[SPARKLE + s] >= 0x10);
        let at = |r: &Ram, s: usize| (r[usize::from(X) + s], r[usize::from(Y) + s]);
        // $3A and $3B are the Lanmolas.
        let worm = matches!(id, enemy::MOLDORM | 0x3A | 0x3B) && b[TYPE + s] == DEAD_DUMMY;
        let hit = (1..0xC).find(|&h| worm && h != s && b[TYPE + h] == id && at(b, h) == at(b, s)).unwrap_or(s);
        let brown = id == enemy::GANON && a[0xAC + s] == 0 && b[0xAC + s] != 0;
        let units = if died || brown {
            hp(a, hit).max(1)
        } else if b[TYPE + s] == id {
            hp(a, s) - hp(b, s)
        } else {
            0
        };
        // Once the ringleader in slot 1 is gone, the game kills the others (asm:Secret_Trigger2Ringleader): no hit.
        let leaderless = b[0x4CD] & 7 == 2 && b[0x10] != 0 && (b[TYPE + 1] == 0 || b[TYPE + 1] >= 0x53);
        if leaderless && died && s != 1 && hp(a, s) == hp(b, s) {
            continue;
        }
        if units > 0 {
            out.push((id, units));
        }
    }
    let (before, after) = (heads(a), heads(b));
    let units = if after < before { hp(a, 5).max(1) } else if before > 0 { hp(a, 5) - hp(b, 5) } else { 0 };
    if units > 0 {
        out.push((enemy::GLEEOK_NECK_HEAD, units));
    }
    out
}

/// Every room the repo has a state of, its own monsters free and hurting: 24 decisions, most of them a swing of any of
/// the 24 kinds, half of those from a place beside a monster, then waits until the last shot and fire are out; a boss's
/// room 6 times. The units the steps and the settled shots count are those the frames' memory lost, monster type by
/// monster type, and no step has a hit left for another weapon.
#[test]
fn every_room_counts_every_unit_once() {
    let rooms = named_states().into_iter().filter(|n| n.starts_with("d3first") || n.ends_with("_0"));
    let states: Vec<(String, u64)> = rooms
        .flat_map(|name| {
            let core = to_play(&name, false);
            let ids = core.iter().flat_map(|c| (1..0xC).map(|s| c.ram()[TYPE + s])).collect::<Vec<u8>>();
            let boss = ids.iter().any(|&id| enemy::is_boss(id));
            (0..if boss { 6 } else { 1 }).map(move |seed| (name.clone(), seed))
        })
        .collect();
    let (next, wrong, seen) = (AtomicUsize::new(0), Mutex::new(Vec::new()), Mutex::new(BTreeMap::<u8, i32>::new()));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get().min(8)) {
            scope.spawn(|| {
                while let Some((name, seed)) = states.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Some((counted, truth, said)) = fight(name, *seed) else { return };
                    for &(id, units) in &truth {
                        *seen.lock().entry(id).or_default() += units;
                    }
                    let by_type = |hits: &[(u8, i32)]| {
                        let mut sums = BTreeMap::<u8, i32>::new();
                        hits.iter().for_each(|&(id, units)| *sums.entry(id).or_default() += units);
                        sums
                    };
                    if by_type(&counted) != by_type(&truth) || said.iter().any(|line| line.contains("OTHERS")) {
                        wrong.lock().push(format!("{name} {seed}: counted {counted:02x?}\n  lost {truth:02x?}\n  {}", said.join("\n  ")));
                    }
                }
            });
        }
    });
    let (wrong, seen) = (wrong.into_inner(), seen.into_inner());
    println!("{} fights, units lost by type: {seen:02x?}, {} fights wrong", states.len(), wrong.len());
    assert!(wrong.is_empty(), "{}", wrong[..wrong.len().min(8)].join("\n"));
    assert!(seen.len() > 40, "{} types hit", seen.len());
}

/// The game map, parsed once.
fn map() -> Arc<GameMap> {
    static MAP: std::sync::LazyLock<Arc<GameMap>> = std::sync::LazyLock::new(|| Arc::new(GameMap::builtin()));
    MAP.clone()
}

/// (what was counted, what was lost, the steps that hit) of one room.
#[allow(clippy::type_complexity)]
fn fight(name: &str, seed: u64) -> Option<(Vec<(u8, i32)>, Vec<(u8, i32)>, Vec<String>)> {
    let mut s = Session::new(open_core()?, map());
    s.look_ahead = LookAhead::All;
    s.set_count_by_damage(true);
    let mut rng = ChaCha8Rng::seed_from_u64(name.bytes().fold(7 + seed, |h, b| h.wrapping_mul(31) + u64::from(b)));
    s.load(&load_named_state(name), &LoadOptions::default(), &mut rng).ok()?;
    let nes = s.nes_mut();
    let kit = [(SWORD, rng.random_range(1..=3)), (wand::INV_ROD, 1), (wand::INV_BOOK, rng.random_range(0..2)), (0x656, wand::SLOT)];
    for (addr, value) in kit {
        nes.poke(addr, value);
    }
    s.apply_ram(&[]);
    // Ganon's opening scene holds Link for 300 frames or so.
    let ganon = s.state().enemies.iter().any(|e| e.id == enemy::GANON);
    s.press(0, if ganon { 400 } else { 90 });
    let frames = Arc::new(Mutex::new(vec![*s.nes().ram()]));
    let sink = frames.clone();
    s.set_frame_sink(Some(Box::new(move |n: &ZCore| sink.lock().push(*zelda::Nes::ram(n)))));
    let manhandla = s.state().enemies.iter().any(|e| e.id == enemy::MANHANDLA);
    let (mut counted, mut truth, mut said) = (Vec::new(), Vec::new(), Vec::new());
    let heads = |r: &Ram| {
        if !(enemy::GLEEOK..=enemy::GLEEOK4).contains(&r[TYPE + 1]) {
            return 0;
        }
        let mut image = [0u8; zelda::tables::RAM_SIZE];
        image[..0x800].copy_from_slice(r);
        let view = zelda::GameView::new(&image, 0, false, map());
        view.enemies.iter().filter(|e| e.id == enemy::GLEEOK_NECK_HEAD).count()
    };
    for i in 0..60 {
        if i >= 24 && s.ledger().predictions().is_empty() {
            break;
        }
        // His hearts kept up, for a beam or short of one: a death would end the room.
        let hearts = if rng.random_range(0..2) == 0 { 0xFF } else { 0xF9 };
        s.nes_mut().poke(0x66F, hearts);
        s.nes_mut().poke(0x670, 0xFF);
        let d = Direction::CARDINALS[rng.random_range(0..4)];
        let beside = s.state().enemies.iter().map(|e| (e.position.x, e.position.y)).nth(rng.random_range(0..3));
        if let Some((x, y)) = beside.filter(|_| i < 24 && rng.random_range(0..2) == 0) {
            let (dx, dy) = [(0, 16), (0, -16), (16, 0), (-16, 0)][rng.random_range(0..4)];
            // On the grid's points and off the doors.
            let (x, y) = ((x + dx).clamp(0x30, 0xC0) as u8 & 0xF8, ((y + dy).clamp(0x6D, 0xAD) as u8 & 0xF8) | 5);
            for (addr, value) in [(X, x), (Y, y), (DIR, d.value()), (0x394, 0), (0x53, 0), (0xAC, 0), (0xBE, 0)] {
                s.nes_mut().poke(addr, value);
            }
        }
        s.apply_ram(&[]);
        let (kind, split) = (rng.random_range(0..5), rng.random_range(0..2) == 0);
        let form = if split { Form::Split } else { Form::Plain };
        let swung = if i >= 24 {
            s.act(Action::new(ActionKind::Wait, d, 16).unwrap())
        } else if kind == 0 {
            s.act(Action::new(ActionKind::Move, d, 8).unwrap())
        } else if kind <= 2 {
            let kind = if s.state().are_beams_available() { ActionKind::Beams } else { ActionKind::Sword };
            s.act(Action { kind, direction: d, duration: 0, form })
        } else {
            s.swing_wand(WandSwing { direction: d, sword: kind == 4, split })
        };
        let Ok(change) = swung else { break };
        let hits = counts(&change, manhandla);
        for &(slot, n) in &change.count.as_ref().unwrap().others {
            let of = |r: &[u8]| (r[TYPE + usize::from(slot)], r[SPARKLE + usize::from(slot)]);
            let (was, is) = (of(change.previous.ram()), of(change.state.ram()));
            said.push(format!("{i} OTHERS {:?}: {n} on slot {slot}, (type, metastate) {was:02x?} then {is:02x?}", change.action.kind));
        }
        let mut now = Vec::new();
        {
            let mut frames = frames.lock();
            for pair in frames.windows(2).take_while(|p| PLAY.contains(&p[1][0x12])) {
                now.extend(lost(&pair[0], &pair[1], heads));
            }
            let last = *frames.last().expect("a frame");
            *frames = vec![last];
        }
        if !hits.is_empty() || !now.is_empty() {
            said.push(format!("{i} {:?} {:?} {d:?}: counted {hits:02x?}, lost {now:02x?}", change.action, change.wand));
        }
        counted.extend(hits);
        truth.extend(now);
        if change.entered_room() || change.state.game_over() || !PLAY.contains(&change.state.peek(0x12)) {
            // What still flew is cut short and settled on this step; anything pending now belongs to no frame here.
            break;
        }
    }
    Some((counted, truth, said))
}

/// (type, units) of what the step's swing did in its frames and of the shots settled in it, but for Manhandla's base.
fn counts(change: &Change, manhandla: bool) -> Vec<(u8, i32)> {
    let count = change.count.as_ref().expect("a session that counts by damage");
    let settled = change.credit.settled.iter().filter_map(|s| s.swing.as_ref()).flat_map(|s| &s.landed);
    let hits = count.landed.iter().chain(settled);
    hits.filter(|h| !(manhandla && usize::from(h.slot) == BASE)).map(|h| (h.kind, h.units)).collect()
}

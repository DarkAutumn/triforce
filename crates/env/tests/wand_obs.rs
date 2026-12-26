//! The wand's two observation keys (`env::wand_obs`, a task with `items: {wand}`) against the real game, in rooms all
//! over it: what `entity_wand` says a swing with both buttons would touch and `wand` says its shot would do is what the
//! game then does to monsters held in place; the shot and the fires are where memory has them; no random byte reaches a
//! column; and a task without the wand builds what it always built.

mod common;

use common::{load_named_state, open_core};
use env::ObservationBuilder;
use env::observation::Observation;
use env::wand_obs::{WAND_SIZE, feature_names};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;
use std::sync::Arc;
use zcore::ZCore;
use zelda::actions::{CARDINALS, Form};
use zelda::objectives::{Objective, ObjectiveKind};
use zelda::wand;
use zelda::{Action, ActionKind, Direction, GameMap, LoadOptions, LookAhead, Session};

type S = Session<ZCore>;

const ITEM: u16 = 0x656;
const SWORD: u16 = 0x657;
const CLOCK: u16 = 0x66C;
const HEARTS: u16 = 0x66F;
const HP: u16 = 0x485;
const FLASH: u16 = 0x4F0;
const TYPE: usize = 0x34F;
const X: u16 = 0x70;
const Y: u16 = 0x84;
const DIR: usize = 0x98;
const GRID_OFFSET: u16 = 0x394;
/// asm:Random, the bytes every monster draws from.
const RANDOM: std::ops::Range<u16> = 0x18..0x25;

fn column(name: &str) -> usize {
    feature_names().0.iter().position(|n| n == name).unwrap_or_else(|| panic!("no column {name}"))
}

fn entity_column(name: &str) -> usize {
    feature_names().1.iter().position(|n| n == name).unwrap_or_else(|| panic!("no column {name}"))
}

fn session() -> Option<S> {
    let mut s = Session::new(open_core()?, Arc::new(GameMap::builtin()));
    s.look_ahead = LookAhead::Off;
    s.set_split_swings(true);
    s.set_wand_forms(true);
    Some(s)
}

fn observe(s: &S, wand: bool) -> Observation {
    let objective = Objective {
        kind: ObjectiveKind::Fight,
        targets: BTreeSet::new(),
        next_rooms: BTreeSet::new(),
        pbrs_targets: BTreeSet::new(),
        retreats: BTreeSet::new(),
        clips: false,
        wrap_ways: false,
        treasure_refused: false,
        drops_first: false,
        bag_drops: false,
        own_bombs: 0,
        bombs_ahead: 0,
        route_exit: None,
        labels: Vec::new(),
    };
    let mut builder = ObservationBuilder::new(true, false).with_threat(true).with_chase(true).with_wand(wand);
    builder.reset(s.state(), &objective, None, s.mask())
}

/// The rod, the book and the magic sword in Link's hands, the wand on B, hearts full.
fn kit(s: &mut S) {
    for (addr, v) in [(SWORD, 3), (wand::INV_ROD, 1), (wand::INV_BOOK, 1), (ITEM, wand::SLOT), (HEARTS, 0xFF), (HEARTS + 1, 0xFF)] {
        s.nes_mut().poke(addr, v);
    }
    s.apply_ram(&[]);
}

/// Goriyas held by the clock at places drawn around Link, each with health to spare: what each way's columns say of
/// each is what the swing does, frame by frame.
#[test]
fn the_columns_say_what_the_swing_does() {
    let Some(mut s) = session() else { return };
    let mut rng = ChaCha8Rng::seed_from_u64(77);
    s.load(&load_named_state("2_1es_0").unwrap(), &LoadOptions::default(), &mut rng).unwrap();
    s.press(0, 240);
    kit(&mut s);
    s.nes_mut().poke(CLOCK, 1);
    s.apply_ram(&[]);
    let room = s.snapshot();
    let slots: Vec<u8> = s.state().enemies.iter().map(|e| e.index).collect();
    assert!(slots.len() >= 2, "Goriyas in the room");
    let (mut windups, mut blades, mut meets, mut wrong) = (0, 0, 0, Vec::new());
    for scene in 0..600 {
        s.restore(&room);
        // Half the scenes with monsters as they walk: on the room's open rows and columns, between two of its grid
        // points by what the game says of them; the rest anywhere, blocks included, for the boxes' every pixel.
        let walking = scene % 2 == 0;
        let (lx, ly) = (0x78u8, if walking { 0x7Du8 } else { 0x8D });
        // Some scenes with monsters that flash already: counted as twice their timer, a frame or two out, so the shot's
        // frame is checked in the others.
        let flashing = rng.random_range(0..4) == 0;
        for &slot in &slots {
            let far = rng.random_range(0..3) == 0;
            let reach = if far { 80 } else { 30 };
            let (dx, dy) = (rng.random_range(-reach..=reach), rng.random_range(-reach.min(40)..=reach.min(40)));
            let (mut x, mut y) = (i32::from(lx) + dx, i32::from(ly) + dy);
            let (mut facing, mut offset) = (s.nes().ram()[DIR + usize::from(slot)], 0);
            if walking && rng.random_range(0..2) == 0 {
                y = [93, 125, 157][rng.random_range(0..3)];
                (facing, offset) = (rng.random_range(1..3), x % 16);
            } else if walking {
                x = [96, 144][rng.random_range(0..2)];
                (facing, offset) = ([4, 8][rng.random_range(0..2)], (y - 13) % 16);
            }
            // None runs out on the edge of the wind-up's frames or the blade's.
            let flash = if flashing { [0, 3, 4, 8, 12, 15][rng.random_range(0..6)] } else { 0 };
            let at = |base: u16| base + u16::from(slot);
            for (addr, v) in [
                (at(X), x as u8),
                (at(Y), y as u8),
                (at(DIR as u16), facing),
                (at(GRID_OFFSET), offset as u8),
                (at(HP), 0xF0),
                (at(FLASH), flash),
            ] {
                s.nes_mut().poke(addr, v);
            }
        }
        for (addr, v) in [(X, lx), (Y, ly), (DIR as u16, 8), (GRID_OFFSET, 0)] {
            s.nes_mut().poke(addr, v);
        }
        s.apply_ram(&[]);
        let block = observe(&s, true).wand.expect("the wand's keys");
        let start = s.snapshot();
        for (i, d) in CARDINALS.into_iter().enumerate() {
            s.restore(&start);
            let kind = [ActionKind::Beams, ActionKind::Sword].into_iter().find(|k| s.mask().kind[k.index()]).unwrap();
            // The state the swing starts from first: the wind-up can hit on the act's own first frame.
            let frames = Arc::new(parking_lot::Mutex::new(vec![*s.nes().ram()]));
            let sink = frames.clone();
            s.set_frame_sink(Some(Box::new(move |n: &ZCore| sink.lock().push(*n.ram()))));
            s.act(Action::new(kind, d, 0).unwrap().with_form(Form::Wand).unwrap()).unwrap();
            s.press(0, 60);
            s.set_frame_sink(None);
            let frames = std::mem::take(&mut *frames.lock());
            let press = frames.iter().position(|r| r[0xBE] & 0xF0 == 0x30).expect("a swing");
            // (swing frame, units) of each loss.
            let losses = |slot: u8| -> Vec<(usize, i32)> {
                let of = |r: &[u8; 0x800]| i32::from(r[usize::from(HP + u16::from(slot))] >> 4);
                (1..frames.len()).map(|f| (f, of(&frames[f - 1]) - of(&frames[f]))).filter(|&(_, n)| n > 0)
                    .map(|(f, n)| (f - press.min(f), n)).collect()
            };
            for &slot in &slots {
                let row = &block.entity_wand[usize::from(slot) - 1];
                let (windup, blade) = (row[entity_column("windup_N") + i] > 0.0, row[entity_column("blade_N") + i] > 0.0);
                let lost = losses(slot);
                let early = lost.iter().any(|&(f, _)| f < 4);
                // The blade, 4 with the magic sword, lands unless the wind-up took the monster first.
                let cut = lost.iter().any(|&(f, n)| (4..12).contains(&f) && n >= 4);
                (windups, blades) = (windups + u32::from(windup), blades + u32::from(blade));
                if early != windup || cut != (blade && !windup) {
                    wrong.push(format!("scene {scene} {} slot {slot}: windup {windup} blade {blade}, lost {lost:?}", d.name()));
                }
            }
            // The shot's first monster: the forecast holds a monster the swing hit in its flash, pushed ahead by the
            // blow, as the game does.
            let named = |c: &str| block.wand[column(&format!("cast_{c}_{}", d.name()))];
            let end = (press..frames.len()).find(|&f| f > press && frames[f - 1][0xBA] == 0x80 && frames[f][0xBA] == 0);
            let Some(end) = end.filter(|_| walking && !flashing) else { continue };
            if named("meets") > 0.0 {
                meets += 1;
                let frame = (named("frames") * 96.0).round() as usize;
                // The flash a hit gives counts down every second frame: over a frame sooner or later.
                let struck = slots.iter().any(|&slot| losses(slot).iter().any(|&(f, _)| f < 12));
                if frame.abs_diff(end - press) > usize::from(struck && frame > 32) {
                    // Where the swing's monsters stood at the press and stand on that frame, with what they lost.
                    let (r, then) = (&frames[press], &frames[press + frame]);
                    let struck: Vec<_> = slots.iter().map(|&s| (s, losses(s))).filter(|(_, l)| !l.is_empty()).map(|(slot, l)| {
                        let i = usize::from(slot);
                        let at = |r: &[u8; 0x800]| (r[usize::from(X) + i], r[usize::from(Y) + i]);
                        (slot, r[DIR + i], r[usize::from(GRID_OFFSET) + i], at(r), at(then), l)
                    }).collect();
                    let at = (then[usize::from(X) + 0xE], then[usize::from(Y) + 0xE]);
                    wrong.push(format!("scene {scene} {}: the shot ends on {}, forecast {frame} (it is at {at:?}); {struck:?}", d.name(), end - press));
                }
            } else if slots.iter().any(|&slot| losses(slot).iter().any(|&(f, _)| f == end - press)) {
                wrong.push(format!("scene {scene} {}: the shot hits on {}, none forecast", d.name(), end - press));
            }
        }
    }
    println!("{windups} wind-ups, {blades} blades, {meets} shots met");
    assert!(wrong.is_empty(), "{} wrong\n{}", wrong.len(), wrong[..wrong.len().min(20)].join("\n"));
    assert!(windups > 60 && blades > 60 && meets > 60);
}

/// After a swing: the magic shot flies where memory has it, then the book's fire stands where it ended and counts down
/// to its last frame.
#[test]
fn the_shot_and_the_fire_are_seen_where_they_are() {
    let Some(mut s) = session() else { return };
    s.load(&load_named_state("2_1es_0").unwrap(), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(3)).unwrap();
    s.press(0, 240);
    kit(&mut s);
    s.nes_mut().poke(CLOCK, 1);
    s.apply_ram(&[]);
    let get = |s: &S, name: &str| observe(s, true).wand.unwrap().wand[column(name)];
    assert_eq!((get(&s, "shot_live"), get(&s, "fire_a_live"), get(&s, "fire_ready")), (0.0, 0.0, 1.0));
    assert_eq!((get(&s, "wand_usable"), get(&s, "wand_on_b")), (1.0, 1.0));
    let d = Direction::E;
    let kind = [ActionKind::Beams, ActionKind::Sword].into_iter().find(|k| s.mask().kind[k.index()]).unwrap();
    s.act(Action::new(kind, d, 0).unwrap().with_form(Form::Wand).unwrap()).unwrap();
    let (mut flew, mut burned, mut last) = (0, 0, f32::INFINITY);
    for _ in 0..200 {
        s.press(0, 1);
        let r = *s.nes().ram();
        let block = observe(&s, true).wand.unwrap().wand;
        let of = |name: &str| block[column(name)];
        assert_eq!((of("shot_live"), of("shot_magic")), if r[0xBA] == 0x80 { (1.0, 1.0) } else { (0.0, 0.0) });
        if r[0xBA] == 0x80 {
            flew += 1;
            let dx = (f32::from(r[0x7E]) - f32::from(r[0x70])) / 255.0;
            assert_eq!((of("shot_dx"), of("shot_E"), of("shot_W")), (dx, 1.0, 0.0));
        }
        assert_eq!(of("fire_a_live"), f32::from(u8::from(r[0xBC] == 0x22)));
        if r[0xBC] == 0x22 {
            burned += 1;
            assert!(of("fire_a_frames") < last && (of("fire_a_frames") * 96.0 - f32::from(r[0x38])).abs() < 0.01);
            last = of("fire_a_frames");
            assert_eq!(of("fire_a_dx"), (f32::from(r[0x80]) - f32::from(r[0x70])) / 255.0);
            // The other slot takes a second fire.
            assert_eq!(of("fire_ready"), 1.0);
        }
    }
    assert!(flew > 5 && burned > 60, "{flew} frames of the shot, {burned} of the fire");
}

/// Two luck phases of one state give the same columns: the random bytes changed, nothing else. And with the switch off
/// the observation is the one every other task has.
#[test]
fn no_random_byte_reaches_a_column_and_any_percent_has_none() {
    let Some(mut s) = session() else { return };
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let mut lit = [false; WAND_SIZE];
    for name in ["2_1es_0", "5_64e_0", "6_29w_0", "7_19w_0", "1_73s_0", "0_77c_0", "9_61c_0", "4_31e_0"] {
        if s.load(&load_named_state(name).unwrap(), &LoadOptions::default(), &mut rng).is_err() {
            continue;
        }
        for step in 0..12 {
            s.press(0, 25);
            kit(&mut s);
            let (one, plain) = (observe(&s, true), observe(&s, false));
            assert_eq!(plain.wand, None);
            assert_eq!(Observation { wand: None, ..one.clone() }, plain, "{name} {step}: every other key as before");
            let start = s.snapshot();
            for addr in RANDOM {
                s.nes_mut().poke(addr, rng.random_range(0..=255u32) as u8);
            }
            s.apply_ram(&[]);
            assert_eq!(observe(&s, true).wand, one.wand, "{name} {step}");
            s.restore(&start);
            one.wand.unwrap().wand.iter().zip(&mut lit).for_each(|(&v, seen)| *seen |= v != 0.0);
            let mask = *s.mask();
            let kind = [ActionKind::Beams, ActionKind::Sword].into_iter().find(|k| mask.kind[k.index()]);
            let Some(kind) = kind else { continue };
            let forms = mask.forms(kind);
            let form = forms[rng.random_range(0..forms.len())];
            let d = mask.directions(kind)[0];
            if s.act(Action::new(kind, d, 0).unwrap().with_form(form).unwrap()).map_or(true, |c| c.entered_room()) {
                break;
            }
        }
    }
    assert!(lit.iter().filter(|&&l| l).count() > 20, "{} columns lit", lit.iter().filter(|&&l| l).count());
}

/// A monster that isn't drawn has no columns: a Red Wizzrobe between its appearances.
#[test]
fn a_hidden_monster_is_not_told() {
    let Some(mut s) = session() else { return };
    s.load(&load_named_state("6_29w_0").unwrap(), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(1)).unwrap();
    let mut hidden = 0;
    for _ in 0..200 {
        s.press(0, 5);
        kit(&mut s);
        let o = observe(&s, true);
        let visible = env::observation::feature_names().entity.iter().position(|n| n == "visible").unwrap();
        let block = o.wand.unwrap();
        for slot in 1..0xC {
            if s.nes().ram()[TYPE + slot] != 0 && o.entity_features[slot - 1][visible] == 0.0 {
                hidden += 1;
                assert!(block.entity_wand[slot - 1].iter().all(|&v| v == 0.0), "slot {slot}");
            }
        }
    }
    assert!(hidden > 20, "{hidden} hidden monsters");
}

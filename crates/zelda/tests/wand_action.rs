//! SWORD's and BEAMS' wand forms (action schema 6, `zelda::wand::allow_forms`) against the real game, in every room the
//! repo has a state of: each form the mask offers is played and swings what it says, each it leaves out has a reason
//! the game bears out; the mask without them is the one any% has; and while a Bubble's touch blocks the sword, A and B
//! on one frame play what B alone plays, frame for frame. What the swings do to monsters is the study's
//! (`wand_swing.rs`, `swing_damage.rs`); its worked scenes are played through these forms in the env's
//! `swing_damage.rs`.
#![cfg(feature = "zcore")]

mod common;

use common::{load_named_state, named_states, open_core};
use parking_lot::Mutex;
use rand::prelude::IndexedRandom;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use zcore::ZCore;
use zelda::actions::{FORMS, Form};
use zelda::wand::{self, Refusal, WandSwing};
use zelda::{Action, ActionKind, ActionMask, Direction, GameMap, LoadOptions, LookAhead, Session};

type S = Session<ZCore>;

/// `SelectedItemSlot`, the sword Link holds, the Bubble's block ($4C, a step each 10 frames) and the hearts.
const ITEM: u16 = 0x656;
const SWORD: u16 = 0x657;
const BLOCKED: u16 = 0x4C;
const HEARTS: u16 = 0x66F;
/// asm:ObjHP, asm:ObjType, asm:ObjState + `$12` (the rod's slot), + 0 (Link's).
const HP: usize = 0x485;
const TYPE: usize = 0x34F;
const ROD_SLOT: usize = 0xBE;
const LINK_STATE: usize = 0xAC;
/// asm:ObjShoveDir + 0 (Link's), asm:IsRoomBrightening.
const SHOVE: usize = 0xC0;
const BRIGHTENING: usize = 0x51E;
/// The controller's bytes (asm:ButtonsPressed, asm:ButtonsDown, both pads): they hold the buttons themselves.
const PADS: std::ops::RangeInclusive<usize> = 0xF8..=0xFB;
const SWINGS: [ActionKind; 2] = [ActionKind::Sword, ActionKind::Beams];

fn session() -> Option<S> {
    static MAP: std::sync::LazyLock<Arc<GameMap>> = std::sync::LazyLock::new(|| Arc::new(GameMap::builtin()));
    let mut s = Session::new(open_core()?, MAP.clone());
    s.look_ahead = LookAhead::Off;
    s.set_split_swings(true);
    Some(s)
}

fn swing(kind: ActionKind, d: Direction, form: Form) -> Action {
    Action::new(kind, d, 0).unwrap().with_form(form).unwrap()
}

/// What `mask` says of the two swings: the kinds' directions and their forms.
fn swings(mask: &ActionMask) -> Vec<(ActionKind, Vec<Direction>, Vec<Form>)> {
    SWINGS.into_iter().filter(|k| mask.kind[k.index()]).map(|k| (k, mask.directions(k), mask.forms(k).to_vec())).collect()
}

/// The mask without its wand forms: what a family without the switch is offered.
fn without(mask: &ActionMask) -> ActionMask {
    let mut out = *mask;
    for kind in SWINGS {
        let forms = mask.forms(kind);
        if !forms.is_empty() && !forms.contains(&Form::Plain) {
            out.disallow_kind(kind);
            continue;
        }
        let split = forms.contains(&Form::Split);
        out.duration[kind.index()] = [split, split, false, false];
    }
    out
}

/// The monsters' health, by slot, of those that live.
fn health(s: &S) -> Vec<(u8, u8)> {
    let r = s.nes().ram();
    (1..0xC).map(|i| (r[TYPE + i], if r[TYPE + i] == 0 { 0 } else { r[HP + i] })).collect()
}

/// How often each thing was seen, and what was wrong.
#[derive(Default)]
struct Tally {
    seen: BTreeMap<String, u32>,
    wrong: Vec<String>,
}

/// One room: 30 decisions by the mask, the kit, the item on B, the hearts and the Bubble's block drawn anew at each.
fn walk(s: &mut S, name: &str, tally: &mut Tally) {
    let mut rng = ChaCha8Rng::seed_from_u64(name.bytes().fold(11, |h, b| h.wrapping_mul(31) + u64::from(b)));
    if s.load(&load_named_state(name), &LoadOptions::default(), &mut rng).is_err() {
        return;
    }
    s.press(0, 60);
    for step in 0..30 {
        let blocked = rng.random_range(0..4) == 0;
        // The wand is on B only where Link holds it, as the game has it.
        let rod = rng.random_range(0..8) != 0;
        let kit = [
            (SWORD, rng.random_range(1..=3)),
            (wand::INV_ROD, u8::from(rod)),
            (wand::INV_BOOK, rng.random_range(0..2)),
            (ITEM, if rod && rng.random_range(0..2) == 0 { wand::SLOT } else { 0 }),
            (BLOCKED, if blocked { 16 } else { 0 }),
            (HEARTS, if rng.random_range(0..2) == 0 { 0xFF } else { 0xF9 }),
            (HEARTS + 1, 0xFF),
            // Bow, arrow, rupees: an ARROW puts one in the rod's slot.
            (0x65A, 1),
            (0x659, 1),
            (0x66D, 50),
        ];
        for (addr, value) in kit {
            s.nes_mut().poke(addr, value);
        }
        s.apply_ram(&[]);
        let state = s.state().clone();
        s.set_wand_forms(false);
        let plain = *s.mask();
        s.set_wand_forms(true);
        let mask = *s.mask();
        let at = format!("{name} step {step} at {:?}, blocked {blocked}", state.link.position);
        if without(&mask) != plain {
            tally.wrong.push(format!("{at}: any%'s mask {plain}, with the wand {mask}"));
        }
        let start = s.snapshot();
        // A stair or a door under Link takes him out of the room whatever he does, and a dock's raft wherever he turns:
        // nothing to learn of a swing there.
        s.press(0, 40);
        let dock = state.level() == 0 && matches!(state.location(), 0x3F | 0x55);
        if dock || s.state().full_location() != state.full_location() {
            return;
        }
        s.restore(&start);
        for (kind, directions, forms) in swings(&mask) {
            let alone = !forms.contains(&Form::Plain);
            if alone != state.is_sword_blocked() {
                tally.wrong.push(format!("{at}: {} offered {forms:?}", kind.name()));
            }
            for form in forms.iter().copied().filter(|f| f.has_wand()) {
                *tally.seen.entry(format!("{}{}", form.name(), if alone { " alone" } else { "" })).or_default() += 1;
                for &d in &directions {
                    s.restore(&start);
                    let held = Arc::new(AtomicBool::new(false));
                    let sink = held.clone();
                    s.set_frame_sink(Some(Box::new(move |n: &ZCore| {
                        let r = zelda::Nes::ram(n);
                        if r[SHOVE] != 0 || r[BRIGHTENING] != 0 || r[LINK_STATE] & 0xC0 == 0x40 {
                            sink.store(true, Ordering::Relaxed);
                        }
                    })));
                    let change = s.act(swing(kind, d, form)).unwrap();
                    s.set_frame_sink(None);
                    let made = change.wand;
                    let want = WandSwing { direction: d, sword: !alone, split: form.is_split() };
                    // What ends a turn before its press or a split's before it comes, whatever the weapon: a hit, a push
                    // (a Bubble's takes no health), a fire's light freezing play, a Wallmaster's grip.
                    let cut = change.state.health() < state.health() || change.interrupt.is_some() || held.load(Ordering::Relaxed);
                    *tally.seen.entry("plays".into()).or_default() += 1;
                    if cut {
                        *tally.seen.entry("cut short".into()).or_default() += 1;
                    }
                    if made != Some(want) && !cut {
                        tally.wrong.push(format!("{at}: {} {} {}: {made:?}", kind.name(), d.name(), form.name()));
                    }
                    let turns = |c: &zelda::Change| c.split.as_ref().is_some_and(|split| split.play.turn.is_some());
                    if form.is_split() && !turns(&change) && !cut {
                        // The sword's own split, pressed from the same state, says whether it is the wand's doing.
                        s.restore(&start);
                        let own = forms.contains(&Form::Split).then(|| turns(&s.act(swing(kind, d, Form::Split)).unwrap()));
                        if own != Some(false) {
                            tally.wrong.push(format!("{at}: {} {} {}: no turn, SPLIT's {own:?}", kind.name(), d.name(), form.name()));
                        }
                    }
                    if (change.menu_frames > 0) != (state.peek(ITEM) != wand::SLOT) && made.is_some() {
                        tally.wrong.push(format!("{at}: {} menu frames", change.menu_frames));
                    }
                    // Turning can walk him into the cave he stands before: the plain swing's turn does too.
                    if change.entered_room() && !cut {
                        s.restore(&start);
                        let own = forms.contains(&Form::Plain).then(|| s.act(swing(kind, d, Form::Plain)).unwrap().entered_room());
                        if own != Some(true) {
                            tally.wrong.push(format!("{at}: {} {} {} left the room", kind.name(), d.name(), form.name()));
                        }
                    }
                }
            }
            if forms.contains(&Form::Wand) {
                continue;
            }
            // Left out: the reason, and the game's word on it.
            let Some(why) = wand::refusal(&mask, &state, kind) else {
                tally.wrong.push(format!("{at}: {} without a reason", kind.name()));
                continue;
            };
            *tally.seen.entry(why.name().into()).or_default() += 1;
            let mut swung = Vec::new();
            // The wand took a monster more than the sword alone did: it may take less, its shot in the beam's slot.
            let mut gained = false;
            for &d in &directions {
                s.restore(&start);
                let before = health(s);
                let made = s.act(swing(kind, d, Form::Wand)).unwrap().wand.is_some();
                let with = health(s);
                swung.push(made);
                s.restore(&start);
                s.act(swing(kind, d, Form::Plain)).unwrap();
                let left = |after: (u8, u8), was: (u8, u8)| if after.0 == was.0 { after.1 } else { 0 };
                let more = before.iter().zip(&with).zip(health(s)).any(|((&b, &w), p)| left(w, b) < left(p, b));
                gained |= made && state.peek(ITEM) == wand::SLOT && more;
            }
            // The slot can be free, or the room lit, by the time a direction's turn is made; pressed at once, the refusal
            // stands.
            let turns = |d: &Direction| zelda::attack::plan_wand(&state, *d).is_some_and(|frames| frames > 0);
            let borne_out = match why {
                Refusal::NoRod => swung.iter().all(|&m| !m),
                Refusal::Menu | Refusal::Slot => directions.iter().zip(&swung).all(|(d, &made)| !made || turns(d)),
                Refusal::Press => swung.contains(&false),
                Refusal::Useless => !gained,
            };
            if !borne_out {
                tally.wrong.push(format!("{at}: {} refused for {}, swung {swung:?}", kind.name(), why.name()));
            }
        }
        s.restore(&start);
        // On by one of the mask's own actions, the arrow often: it keeps the rod's slot.
        let mut legal: Vec<Action> = Vec::new();
        for kind in [ActionKind::Move, ActionKind::Wait, ActionKind::Arrow, ActionKind::Sword, ActionKind::Beams] {
            for d in mask.directions(kind) {
                match kind {
                    ActionKind::Move | ActionKind::Wait => legal.extend(Action::new(kind, d, 8)),
                    ActionKind::Arrow => legal.extend([Action::new(kind, d, 0).unwrap(); 3]),
                    _ => legal.extend(mask.forms(kind).into_iter().map(|f| swing(kind, d, f))),
                }
            }
        }
        let Some(&next) = legal.choose(&mut rng) else { return };
        let Ok(change) = s.act(next) else { return };
        if change.entered_room() || change.state.game_over() {
            return;
        }
    }
}

#[test]
fn every_form_offered_swings_and_every_one_left_out_has_its_reason() {
    let names: Vec<String> = named_states().into_iter().filter(|n| n.starts_with("d3first") || n.ends_with("_0")).collect();
    if open_core().is_none() {
        return;
    }
    let (next, total) = (AtomicUsize::new(0), Mutex::new(Tally::default()));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get().min(8)) {
            scope.spawn(|| {
                let (mut s, mut tally) = (session().unwrap(), Tally::default());
                while let Some(name) = names.get(next.fetch_add(1, Ordering::Relaxed)) {
                    walk(&mut s, name, &mut tally);
                }
                let mut total = total.lock();
                total.wrong.extend(tally.wrong);
                tally.seen.into_iter().for_each(|(k, n)| *total.seen.entry(k).or_default() += n);
            });
        }
    });
    let Tally { seen, wrong } = total.into_inner();
    println!("{} rooms: {seen:?}, {} wrong\n{}", names.len(), wrong.len(), wrong.join("\n"));
    assert!(wrong.is_empty(), "{} wrong", wrong.len());
    let wanted = ["WAND", "WAND-SPLIT", "WAND alone", "WAND-SPLIT alone", "no-rod", "slot", "press", "useless"];
    for what in wanted {
        assert!(seen.get(what).is_some_and(|&n| n > 4), "{what} seen {:?}", seen.get(what));
    }
    // A swing cut short is held to nothing above: seldom, or the rest proves little.
    let count = |what: &str| seen.get(what).copied().unwrap_or(0);
    println!("{} plays, {} cut short", count("plays"), count("cut short"));
    assert!(count("plays") > 20_000 && count("cut short") * 10 < count("plays"));
}

/// The item screen shut (a flute's tune, a pause) or a room a fire is lighting: no swing with the wand, unless the tune
/// alone runs and the wand is on B already.
#[test]
fn a_shut_item_screen_keeps_the_wand_out_unless_it_is_on_b() {
    let Some(mut s) = session() else { return };
    s.set_wand_forms(true);
    s.load(&load_named_state("4_31e_0"), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    s.press(0, 60);
    // FluteTimer; IsRoomBrightening.
    for (addr, on_b, offered) in [
        (None, false, true),
        (None, true, true),
        (Some(0x3C), false, false),
        (Some(0x3C), true, true),
        (Some(0x51E), true, false),
    ] {
        for (a, v) in [(SWORD, 3), (wand::INV_ROD, 1), (ITEM, if on_b { wand::SLOT } else { 0 })] {
            s.nes_mut().poke(a, v);
        }
        for a in [0x3C, 0x51E] {
            s.nes_mut().poke(a, u8::from(addr == Some(a)));
        }
        s.apply_ram(&[]);
        let kind = SWINGS.into_iter().find(|k| s.mask().kind[k.index()]).expect("a swing");
        assert_eq!(s.mask().forms(kind).contains(&Form::Wand), offered, "{addr:x?}, on B {on_b}");
        assert_eq!(wand::refusal(s.mask(), s.state(), kind), (!offered).then_some(Refusal::Menu), "{addr:x?}, on B {on_b}");
    }
}

/// While the sword is blocked the game reads B of A and B: the wand's forms play what B alone plays, every byte of
/// memory on every frame but the controller's own.
#[test]
fn with_the_sword_blocked_both_buttons_are_b_alone() {
    let Some(mut s) = session() else { return };
    s.set_wand_forms(true);
    let mut played = 0;
    for name in ["2_1es_0", "4_31e_0", "1_73s_0", "0_77c_0", "5_64e_0"] {
        if s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(3)).is_err() {
            continue;
        }
        s.press(0, 60);
        for (addr, value) in [(SWORD, 3), (wand::INV_ROD, 1), (wand::INV_BOOK, 1), (ITEM, wand::SLOT), (BLOCKED, 16)] {
            s.nes_mut().poke(addr, value);
        }
        s.apply_ram(&[]);
        let start = s.snapshot();
        let forms = s.mask().forms(ActionKind::Sword);
        for d in s.mask().directions(ActionKind::Sword) {
            for form in forms {
                let mut runs = Vec::new();
                for both in [true, false] {
                    s.restore(&start);
                    let frames = Arc::new(Mutex::new(Vec::new()));
                    let sink = frames.clone();
                    s.set_frame_sink(Some(Box::new(move |n: &ZCore| {
                        let mut r = *zelda::Nes::ram(n);
                        r[PADS].fill(0);
                        sink.lock().push(r);
                    })));
                    let made = if both {
                        s.act(swing(ActionKind::Sword, d, form)).unwrap().wand
                    } else {
                        s.swing_wand(WandSwing { direction: d, sword: false, split: form.is_split() }).unwrap().wand
                    };
                    s.press(0, 60);
                    s.set_frame_sink(None);
                    assert_eq!(made, Some(WandSwing { direction: d, sword: false, split: form.is_split() }), "{name} {d:?}");
                    runs.push(std::mem::take(&mut *frames.lock()));
                }
                let differ = runs[0].iter().zip(&runs[1]).position(|(a, b)| a != b);
                let bytes = differ.map(|f| (0..0x800).filter(|&i| runs[0][f][i] != runs[1][f][i]).collect::<Vec<_>>());
                assert!(differ.is_none() && runs[0].len() == runs[1].len(), "{name} {d:?} {form:?}: frame {differ:?}, bytes {bytes:x?}");
                assert!(runs[0].iter().any(|r| r[ROD_SLOT] & 0xF0 == 0x30), "{name} {d:?}: the rod swings");
                played += 1;
            }
        }
    }
    assert!(played >= 8, "{played} swings");
}

/// The forms by name and index: what the head's slots mean.
#[test]
fn the_forms_are_the_heads_four_slots() {
    for (i, (form, name)) in FORMS.into_iter().zip(["", "SPLIT", "WAND", "WAND-SPLIT"]).enumerate() {
        let action = swing(ActionKind::Beams, Direction::W, form);
        assert_eq!((form.index(), form.name(), action.to_indices()[2]), (i, name, i));
        assert_eq!((form.is_split(), form.has_wand()), (i % 2 == 1, i > 1));
        assert_eq!(Action::parse(&action.to_string()).unwrap(), action);
        assert_eq!(Action::from_indices(3, 2, i).unwrap(), action);
    }
}

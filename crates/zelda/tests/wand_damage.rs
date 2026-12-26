//! The wand's damage against real monsters in their own rooms (`zelda::wand`; zelda-asm `items.md` "Magic Rod and
//! Book", `enemies.md`): for each monster type, what the swing, the magic shot and the book's fire do to it, frame by
//! frame (the drops the ledger's frame log attributes to slots `$12`, `$0E` and `$10`/`$11`), against
//! [`wand::hurts_now`] and [`Part::damage`]; the hits a kill takes ([`wand::hits_to_kill`]); the fire's reach on
//! monsters and on Link; the magic shot's forecast ([`wand::shot_meets`]) against the frame and slot it really meets.
//!
//! The lab: the room is entered as the named state has it and played until its monsters are out; the clock is set
//! (monsters that walk stand still, nothing touches Link, asm:Walker_Move, asm:Link_CheckMonsterTouch) and the monster
//! under test is put where the weapon reaches it, Link at a place and facing, by RAM writes (test setup, as zelda-asm's
//! own traces held a Stalfos in place); the swing itself is pressed by the executor ([`Session::swing_wand`]).
#![cfg(feature = "zcore")]

mod common;

use common::{load_named_state, open_core};
use parking_lot::Mutex;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::sync::Arc;
use zcore::ZCore;
use zelda::enums::enemy;
use zelda::ledger::{ARROW, BOMB_1, BOMB_2, FrameHit, FrameLog, HitFrame, SHOT, weapon_bit};
use zelda::room_state::decode_room_state;
use zelda::tiles::build_grid;
use zelda::wand::{self, Part, WandSwing};
use zelda::{Direction, GameMap, LoadOptions, LookAhead, Session, contact};

type S = Session<ZCore>;

const X: u16 = 0x70;
const Y: u16 = 0x84;
const DIR: u16 = 0x98;
const HP: u16 = 0x485;
const CLOCK: u16 = 0x66C;
/// asm:ObjInvincibilityTimer (slot 0 is Link's).
const INVINCIBILITY: u16 = 0x4F0;
const LINK_INVINCIBLE: u16 = INVINCIBILITY;
/// asm:ObjShoveDir, asm:ObjShoveDistance.
const SHOVE_DIR: u16 = 0xC0;
const SHOVE_DISTANCE: u16 = 0xD3;
const FIRE_BITS: u8 = weapon_bit(BOMB_1) | weapon_bit(BOMB_2);

fn session() -> Option<S> {
    let mut s = Session::new(open_core()?, Arc::new(GameMap::builtin()));
    s.look_ahead = LookAhead::Off;
    Some(s)
}

/// Enters `name`'s room with the wand on B (and the book) and plays until a monster of type `id` is out: its slot.
fn enter(s: &mut S, name: &str, id: u8, book: bool) -> u8 {
    s.load(&load_named_state(name), &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
    let nes = s.nes_mut();
    nes.poke(wand::INV_ROD, 1);
    nes.poke(wand::INV_BOOK, u8::from(book));
    nes.poke(0x656, wand::SLOT);
    s.apply_ram(&[]);
    for _ in 0..240 {
        if let Some(e) = s.state().enemies.iter().find(|e| e.id == id && e.is_active() && !e.is_dying()) {
            return e.index;
        }
        s.press(0, 1);
    }
    panic!("{name}: no monster {id:#04x} came out");
}

/// The clock on, the monster in `slot` at (`mx`, `my`) facing `mdir` and not shoved, the room's other monsters out of
/// the way in the bottom right corner, Link at (`lx`, `ly`) facing `facing` on a grid point with no flash: test setup.
fn set_up(s: &mut S, slot: u8, (mx, my, mdir): (u8, u8, u8), (lx, ly, facing): (u8, u8, u8)) {
    let others: Vec<u8> = s.state().enemies.iter().map(|e| e.index).filter(|&i| i != slot).collect();
    let nes = s.nes_mut();
    nes.poke(CLOCK, 1);
    for other in others {
        nes.poke(X + u16::from(other), 0xD0);
        nes.poke(Y + u16::from(other), 0xBD);
    }
    nes.poke(DIR + u16::from(slot), mdir);
    nes.poke(X, lx);
    nes.poke(Y, ly);
    nes.poke(DIR, facing);
    nes.poke(0x394, 0);
    nes.poke(LINK_INVINCIBLE, 0);
    pin(s, slot, (mx, my));
}

/// The monster in `slot` put back at (`x`, `y`) with no knockback (asm:ObjShoveDir, asm:ObjShoveDistance): held in
/// place, as zelda-asm's traces held a Stalfos, so a hit's shove doesn't carry it out of reach.
fn pin(s: &mut S, slot: u8, (x, y): (u8, u8)) {
    let nes = s.nes_mut();
    let slot = u16::from(slot);
    nes.poke(X + slot, x);
    nes.poke(Y + slot, y);
    nes.poke(SHOVE_DIR + slot, 0);
    nes.poke(SHOVE_DISTANCE + slot, 0);
    s.apply_ram(&[]);
}

/// `frames` frames of no buttons with the monster in `slot` held at (`x`, `y`) ([`pin`]) before each.
fn hold(s: &mut S, slot: u8, at: (u8, u8), frames: u32) {
    for _ in 0..frames {
        pin(s, slot, at);
        s.press(0, 1);
    }
}

/// Every frame's RAM while `play` runs.
fn watch(s: &mut S, play: impl FnOnce(&mut S)) -> Vec<[u8; 0x800]> {
    let seen = Arc::new(Mutex::new(vec![*s.nes().ram()]));
    let sink = seen.clone();
    s.set_frame_sink(Some(Box::new(move |n: &ZCore| sink.lock().push(*n.ram()))));
    play(s);
    s.set_frame_sink(None);
    let frames = seen.lock().clone();
    frames
}

/// The ledger's frame log of `frames`: each drop with the weapon slots that touched it, `frame` the index in `frames`.
fn log(frames: &[[u8; 0x800]]) -> FrameLog {
    let mut log = FrameLog::default();
    for (i, w) in frames.windows(2).enumerate() {
        HitFrame::read(&w[0]).log(&HitFrame::read(&w[1]), i as u64 + 1, &mut log);
    }
    log
}

/// The part a drop's weapons name, the wand's only: the rod's slot, the shot's, a fire's.
fn part_of(h: &FrameHit) -> Option<Part> {
    if h.weapons & weapon_bit(SHOT) != 0 {
        Some(Part::Shot)
    } else if h.weapons & weapon_bit(ARROW) != 0 {
        Some(Part::Swing)
    } else if h.weapons & FIRE_BITS != 0 {
        Some(Part::Fire)
    } else {
        None
    }
}

/// The index of the press's frame (the rod's first state) in `frames`.
fn press_frame(frames: &[[u8; 0x800]]) -> usize {
    frames.iter().position(|r| r[usize::from(wand::ADDR_ROD)] == wand::ROD_FIRST).expect("a swing")
}

/// A monster under test: the named state whose room has it and its type.
struct Case {
    state: &'static str,
    id: u8,
}

/// The rooms, one per monster type the route's states reach (`survey_monsters` in `tests/wand.rs`): the walkers and
/// fliers the clock holds still, Aquamentus, and the big Digdogger (no weapon touches it). Manhandla, Gleeok, Patra,
/// Ganon and the Moldorm and Lanmola chains move their parts from the body each frame or show themselves on their own
/// time and can't be held in place: their rules are [`wand::hurts`]'s table (zelda-asm `enemies.md`).
const CASES: &[Case] = &[
    Case { state: "1_33s_0", id: enemy::STALFOS },
    Case { state: "1_23s_0", id: enemy::RED_GORIYA },
    Case { state: "7_18s_0", id: enemy::BLUE_GORIYA },
    Case { state: "3_59s_0", id: enemy::RED_DARKNUT },
    Case { state: "5_05e_0", id: enemy::BLUE_DARKNUT },
    Case { state: "4_20s_0", id: enemy::VIRE },
    Case { state: "3_4cs_0", id: enemy::ZOL },
    Case { state: "1_43s_0", id: enemy::BLUE_GEL },
    Case { state: "5_25e_0", id: enemy::POLS_VOICE },
    Case { state: "4_32w_0", id: enemy::LIKE_LIKE },
    Case { state: "3_5ae_0", id: enemy::BLUE_KEESE },
    Case { state: "6_29w_0", id: enemy::BLUE_WIZZROBE },
    Case { state: "6_28s_0", id: enemy::RED_WIZZROBE },
    Case { state: "2_2es_0", id: enemy::ROPE },
    Case { state: "5_27s_0", id: enemy::GIBDO },
    Case { state: "6_1cs_0", id: enemy::RED_GOHMA },
    Case { state: "1_35s_0", id: enemy::AQUAMENTUS },
    Case { state: "5_24e_0", id: enemy::DIGDOGGER2 },
    Case { state: "0_44c_0", id: enemy::RED_SLOW_OCTOROK },
    Case { state: "0_3ds_0", id: enemy::BLUE_MOBLIN },
    Case { state: "0_05e_0", id: enemy::BLUE_LYNEL },
    Case { state: "0_0ce_0", id: enemy::RED_TEKTITE },
    Case { state: "0_34s_0", id: enemy::BLUE_LEEVER },
    Case { state: "0_21s_0", id: enemy::GHINI },
];

/// [`CASES`], never empty: a test over none proves nothing.
fn cases() -> &'static [Case] {
    assert!(!CASES.is_empty(), "no monster cases");
    CASES
}

/// The case of type `id`.
fn case(id: u8) -> &'static Case {
    cases().iter().find(|c| c.id == id).unwrap_or_else(|| panic!("no case for {id:#04x}"))
}

/// The magic shot from 48 pixels below each monster, Link facing up: the first drop on it is the shot's, by the type's
/// rule, and the shot ends on it hurt or not; the book's fire then burns it (or not) each time its flash ends.
#[test]
fn the_shot_and_the_fire_on_each_monster() {
    let Some(mut s) = session() else { return };
    for case in cases() {
        let slot = enter(&mut s, case.state, case.id, true);
        set_up(&mut s, slot, (0x78, 0x65, Direction::S.value()), (0x78, 0x95, Direction::N.value()));
        let view = s.state().clone();
        let e = view.enemy_by_index(slot).unwrap().clone();
        let hp = view.peek(HP + u16::from(slot));
        // A Vire a surviving hit turns flies off in state 1 (untested) until a wall stops it, then splits
        // (asm:Vire_CheckCollisions, asm:Vire_Update@SplitUp): once the shot has ended it is let go, the clock off (its
        // flight is a walker's move, which the clock stops).
        let vire = case.id == enemy::VIRE;
        let frames = watch(&mut s, |s| {
            s.swing_wand(WandSwing::plain(Direction::N)).unwrap();
            if vire {
                while s.state().peek(wand::ADDR_SHOT) == wand::SHOT_STATE {
                    hold(s, slot, (0x78, 0x65), 1);
                }
                s.nes_mut().poke(CLOCK, 0);
                s.apply_ram(&[]);
                s.press(0, 120);
            } else {
                hold(s, slot, (0x78, 0x65), 140);
            }
        });
        let press = press_frame(&frames);
        let hits: Vec<FrameHit> = log(&frames).hits.into_iter().filter(|h| h.slot == slot).collect();
        let shot_hurts = wand::hurts_now(&view, &e, Part::Shot, Direction::N);
        let name = format!("{} {:#04x}", case.state, case.id);
        // The shot ends on it (its slot empties before the bound, at its place), hurt or not, unless its code never
        // tests the shot: then it flies on to the bound.
        let end = (press..frames.len()).find(|&i| frames[i][0xBA] == 0 && frames[i - 1][0xBA] == 0x80).unwrap();
        let shot = (frames[end][0x7E], frames[end][0x92]);
        let met = shot.1 > 0x60 && shot.1 < 0x85;
        assert_eq!(met, wand::meets_shot(&view, &e), "{name}: the shot ended at {shot:02X?}");
        let first = hits.first();
        if shot_hurts {
            let h = first.unwrap_or_else(|| panic!("{name}: the shot hit nothing"));
            assert_eq!((part_of(h), h.frame as usize), (Some(Part::Shot), end), "{name}: the first drop is the shot's");
            let want = if u32::from(hp) <= 0x20 { i32::from(hp >> 4).max(1) } else { 2 };
            assert_eq!(h.damage, want, "{name}: the shot's damage");
        } else {
            assert!(hits.iter().all(|h| part_of(h) != Some(Part::Shot)), "{name}: the shot hurt it: {hits:?}");
        }
        // The fire's drops, by the type's rule: while it burns, it burns the monster (`$10`) on exactly the frames whose
        // previous frame left the monster's flash out (asm:Collision_CheckMonsterVsWeaponsAndLink tests nothing while
        // ObjInvincibilityTimer runs); none to see once the shot killed or split it.
        let fire: Vec<&FrameHit> = hits.iter().filter(|h| part_of(h) == Some(Part::Fire)).collect();
        let gone = hits.iter().any(|h| h.killed || h.split);
        assert!(!vire || hits.iter().any(|h| h.split), "{name}: the shot split the Vire: {hits:?}");
        if met && wand::hurts_now(&view, &e, Part::Fire, Direction::N) && !gone {
            // The flash counts down every second frame, before the monster's own pass in the frame: a frame whose
            // previous one left it at 1 and that counted it tests the monster too. While a dark room fades in (the
            // fire's light, `IsRoomBrightening` $51E) play is frozen and nothing is tested.
            let flash = usize::from(INVINCIBILITY) + usize::from(slot);
            let tested = |f: usize| {
                let played = frames[f - 1][0x51E] == 0 && frames[f][0x51E] == 0;
                played && (frames[f - 1][flash] == 0 || (frames[f - 1][flash] == 1 && frames[f][flash] != 1))
            };
            let burning = (end + 1..frames.len()).take_while(|&f| frames[f][0xBC] == wand::FIRE_STATE);
            let expected: Vec<u64> = burning.filter(|&f| tested(f)).map(|f| f as u64).collect();
            let seen: Vec<u64> = fire.iter().map(|h| h.frame).collect();
            assert!(!seen.is_empty(), "{name}: the fire never burned it");
            assert_eq!(seen, expected, "{name}: the fire's burns on the frames its flash was out");
            assert!(fire.iter().all(|h| h.damage == 1 || h.killed), "{name}: a fire drop is $10: {fire:?}");
        } else if !wand::hurts_now(&view, &e, Part::Fire, Direction::N) {
            assert!(fire.is_empty(), "{name}: the fire hurt it: {fire:?}");
        }
    }
}

/// The swing on each monster 10 pixels above Link facing up (in the rod's reach from its first frame): the first drop
/// is the rod's, `$20` by the type's rule; a Darknut parries it from the front and takes it from behind.
#[test]
fn the_swing_on_each_monster() {
    let Some(mut s) = session() else { return };
    for case in cases() {
        let facings: &[Direction] = if matches!(case.id, enemy::RED_DARKNUT | enemy::BLUE_DARKNUT) {
            &[Direction::S, Direction::N]
        } else {
            &[Direction::S]
        };
        for &mdir in facings {
            let slot = enter(&mut s, case.state, case.id, false);
            set_up(&mut s, slot, (0x78, 0x8B, mdir.value()), (0x78, 0x95, Direction::N.value()));
            let view = s.state().clone();
            let e = view.enemy_by_index(slot).unwrap().clone();
            let hp = view.peek(HP + u16::from(slot));
            let grid = build_grid(&view, &decode_room_state(view.ram()));
            let forecast = wand::press(&view, Direction::N)
                .map_or(Vec::new(), |press| wand::swing_meets(&view, &grid, &press, |_| true));
            let frames = watch(&mut s, |s| {
                s.swing_wand(WandSwing::plain(Direction::N)).unwrap();
            });
            let press = press_frame(&frames) as u64;
            let hits: Vec<FrameHit> = log(&frames).hits.into_iter().filter(|h| h.slot == slot).collect();
            let name = format!("{} {:#04x} facing {mdir:?}", case.state, case.id);
            if wand::hurts_now(&view, &e, Part::Swing, Direction::N) {
                let h = hits.first().unwrap_or_else(|| panic!("{name}: the swing hit nothing"));
                assert_eq!(part_of(h), Some(Part::Swing), "{name}");
                assert!(h.frame - press < u64::from(wand::SWING_FRAMES), "{name}: on a swing frame");
                let met = forecast.iter().find(|&&(sl, _, _)| sl == slot);
                assert_eq!(met, Some(&(slot, (h.frame - press) as u32, true)), "{name}: the forecast's frame");
                let want = if hp <= 0x20 { i32::from(hp >> 4).max(1) } else { 2 };
                assert_eq!(h.damage, want, "{name}: the swing's damage");
                assert_eq!(h.killed, wand::hits_to_kill(hp, Part::Swing) == 1, "{name}: the kill");
            } else {
                assert!(hits.iter().all(|h| part_of(h) != Some(Part::Swing)), "{name}: the swing hurt it: {hits:?}");
            }
        }
    }
}

/// Swings until each monster dies, the monster held in place and each swing pressed once its flash from the last is
/// over: the count is [`wand::hits_to_kill`] of its HP. A Vire the swing hurts for less than it has splits into two Red
/// Keese instead, once its flight in state 1 is stopped (asm:Vire_CheckCollisions, asm:Vire_Update@SplitUp): it is let
/// go after its one swing, the clock off.
#[test]
fn the_swings_a_kill_takes() {
    let Some(mut s) = session() else { return };
    let at = (0x78, 0x8B);
    for case in cases().iter().filter(|c| wand::hurts(c.id, Part::Swing)) {
        let slot = enter(&mut s, case.state, case.id, false);
        // Facing up as the swing does: a Darknut takes it from behind.
        set_up(&mut s, slot, (at.0, at.1, Direction::N.value()), (0x78, 0x95, Direction::N.value()));
        let hp = s.state().peek(HP + u16::from(slot));
        let name = format!("{} {:#04x} HP {hp:#04x}", case.state, case.id);
        if case.id == enemy::VIRE && hp > Part::Swing.damage() {
            let frames = watch(&mut s, |s| {
                s.swing_wand(WandSwing::plain(Direction::N)).unwrap();
                s.nes_mut().poke(CLOCK, 0);
                s.apply_ram(&[]);
                s.press(0, 120);
            });
            let hits: Vec<FrameHit> = log(&frames).hits.into_iter().filter(|h| h.slot == slot).collect();
            assert!(hits.first().is_some_and(|h| part_of(h) == Some(Part::Swing) && h.damage == 2), "{name}: {hits:?}");
            assert!(hits.iter().any(|h| h.split), "{name}: the Vire split: {hits:?}");
            continue;
        }
        let mut swings = 0;
        while s.state().enemy_by_index(slot).is_some_and(|e| e.id == case.id && !e.is_dying()) && swings < 12 {
            pin(&mut s, slot, at);
            s.swing_wand(WandSwing::plain(Direction::N)).unwrap();
            hold(&mut s, slot, at, 24);
            swings += 1;
        }
        assert_eq!(swings, wand::hits_to_kill(hp, Part::Swing), "{name}");
    }
}

/// The book's fire where a shot ended at the top bound: a monster whose middle is `$0D` from the fire's on both axes
/// burns, `$0E` does not; Link `$0D` from it loses hearts, `$0E` not.
#[test]
fn the_fires_reach() {
    let Some(mut s) = session() else { return };
    let case = case(enemy::STALFOS);
    for (off, burns) in [(0x0D_u8, true), (0x0E, false)] {
        let slot = enter(&mut s, case.state, case.id, true);
        // The monster far off while the shot flies up from the room's middle to the top bound.
        set_up(&mut s, slot, (0x20, 0xA5, 0), (0x78, 0x8D, Direction::N.value()));
        s.swing_wand(WandSwing::plain(Direction::N)).unwrap();
        while s.state().peek(wand::ADDR_SHOT) == wand::SHOT_STATE {
            hold(&mut s, slot, (0x20, 0xA5), 1);
        }
        let r = *s.nes().ram();
        assert_eq!(r[0xBC], wand::FIRE_STATE, "the book's fire");
        let (fx, fy) = (r[0x80], r[0x94]);
        // Link beside it with no flash, the clock off (under it asm:Mode5Play_UpdateWorld keeps his flash running,
        // and asm:Fire_Update tests only that) and off his grid point (asm:Obj_SnapToGrid moves him onto one at
        // offset 0).
        let hearts = (r[0x66F], r[0x670]);
        let nes = s.nes_mut();
        nes.poke(CLOCK, 0);
        nes.poke(X, fx.wrapping_sub(off));
        nes.poke(Y, fy);
        nes.poke(0x394, 1);
        nes.poke(LINK_INVINCIBLE, 0);
        s.apply_ram(&[]);
        let monster = (fx + off, fy + off);
        let frames = watch(&mut s, |s| hold(s, slot, monster, 8));
        let hits: Vec<FrameHit> = log(&frames).hits.into_iter().filter(|h| h.slot == slot).collect();
        assert_eq!(!hits.is_empty(), burns, "offset {off:#x}: the monster burns: {hits:?}");
        assert!(hits.iter().all(|h| part_of(h) == Some(Part::Fire)), "{hits:?}");
        let r = s.nes().ram();
        let lost = (hearts.0, hearts.1) != (r[0x66F], r[0x670]);
        assert_eq!(lost, burns, "offset {off:#x}: Link burns");
        assert_eq!(wand::fire_burns(fx, fy, fx.wrapping_sub(off), fy), burns);
        assert_eq!(wand::fire_touches(fx, fy, wand::middle(monster.0, monster.1, 0)), burns);
    }
}

/// The hit forecast: [`wand::shot_meets`] with a monster held still (the room's others out of the shot's way) names
/// the slot the shot really ends on and the frame from the press, from each side and at several distances, and the
/// place the book's fire stands; with the monster in the rod's reach the shot flies through it (its flash).
#[test]
fn the_forecast_names_the_shots_monster_and_frame() {
    let Some(mut s) = session() else { return };
    let case = case(enemy::STALFOS);
    // (monster corner, Link corner, facing): below, above, left and right of it, near and far, on and off its line.
    let spots: [((u8, u8), (u8, u8), Direction); 8] = [
        ((0x78, 0x65), (0x78, 0x95), Direction::N),
        ((0x78, 0x65), (0x78, 0xAD), Direction::N),
        ((0x78, 0xA5), (0x78, 0x6D), Direction::S),
        ((0x80, 0xA5), (0x78, 0x5D), Direction::S),
        ((0x40, 0x8D), (0x80, 0x8D), Direction::W),
        ((0x30, 0x95), (0xA0, 0x8D), Direction::W),
        ((0xB0, 0x8D), (0x60, 0x8D), Direction::E),
        ((0xC0, 0x85), (0x40, 0x8D), Direction::E),
    ];
    for (m, l, d) in spots {
        let slot = enter(&mut s, case.state, case.id, true);
        set_up(&mut s, slot, (m.0, m.1, 0), (l.0, l.1, d.value()));
        let view = s.state().clone();
        let grid = build_grid(&view, &decode_room_state(view.ram()));
        let forecast = wand::shot_meets(&view, &grid, &wand::press(&view, d).unwrap(), |_| true);
        let frames = watch(&mut s, |s| {
            s.swing_wand(WandSwing::plain(d)).unwrap();
            s.press(0, 90);
        });
        let press = press_frame(&frames);
        let name = format!("monster {m:02X?} Link {l:02X?} {d:?}");
        let f = forecast.unwrap_or_else(|| panic!("{name}: no forecast"));
        let end = (press..frames.len()).find(|&i| frames[i][0xBA] == 0 && frames[i - 1][0xBA] == 0x80).unwrap();
        assert_eq!((f.slot, f.frame as usize), (slot, end - press), "{name}: the slot and the frame");
        assert_eq!(f.at, (frames[end][0x7E], frames[end][0x92]), "{name}: where it ends");
        assert_eq!(f.at, (frames[end][0x80], frames[end][0x94]), "{name}: the fire stands there");
    }
    // In the rod's reach: the swing hits it, and the shot made on frame 12 flies through it to the bound.
    let slot = enter(&mut s, case.state, case.id, true);
    set_up(&mut s, slot, (0x78, 0x8B, 0), (0x78, 0x95, Direction::N.value()));
    let view = s.state().clone();
    let grid = build_grid(&view, &decode_room_state(view.ram()));
    let press = wand::press(&view, Direction::N).unwrap();
    assert!(wand::shot_meets(&view, &grid, &press, |_| true).is_none(), "the swing's flash lets the shot through");
    let frames = watch(&mut s, |s| {
        s.swing_wand(WandSwing::plain(Direction::N)).unwrap();
        s.press(0, 60);
    });
    let end = frames.windows(2).position(|w| w[0][0xBA] == 0x80 && w[1][0xBA] == 0).expect("the shot ends") + 1;
    assert!(frames[end][0x92] < 0x60, "the shot ended at the top bound, not on the monster: Y {:#x}", frames[end][0x92]);
}

/// A blow, type by type, in the dungeons, a cellar and on the overworld: a monster the rod hurts is pushed exactly as far
/// as [`wand::push`] says, or stays; and the magic shot of the same swing ends where the forecast has it, on the monster
/// where the blow left it, or on nothing.
#[test]
fn a_blow_leaves_each_type_where_the_forecast_has_it() {
    let Some(mut s) = session() else { return };
    let cellar = Case { state: "1_7fcave_0", id: enemy::BLUE_KEESE };
    let mut rng = ChaCha8Rng::seed_from_u64(41);
    let mut wrong: Vec<String> = Vec::new();
    let mut tally: BTreeMap<u8, (u32, u32, u32)> = BTreeMap::new();
    // A Zol and a Vire fly on to the wall and split there, not foreseen; a Gel has no health and dies of any blow.
    let left = |id: u8| !matches!(id, enemy::ZOL | enemy::VIRE | enemy::BLUE_GEL);
    for case in cases().iter().chain([&cellar]).filter(|c| wand::hurts(c.id, Part::Swing) && left(c.id)) {
        let slot = enter(&mut s, case.state, case.id, false);
        let room = s.snapshot();
        for draw in 0..150 {
            s.restore(&room);
            let d = Direction::CARDINALS[rng.random_range(0..4)];
            let (dx, dy): (i32, i32) = match d {
                Direction::N => (0, -1),
                Direction::S => (0, 1),
                Direction::W => (-1, 0),
                _ => (1, 0),
            };
            // The monster as it walks: on a grid point, or between two with the offset its memory has then; Link on his
            // own finer grid, where the rod reaches it.
            let facing = Direction::CARDINALS[rng.random_range(0..4)];
            let along = matches!(facing, Direction::N | Direction::S);
            let (gx, gy): (i32, i32) = (16 * rng.random_range(3..12), 16 * rng.random_range(6..10) - 3);
            let offset = if rng.random_range(0..2) == 0 { 0 } else { rng.random_range(1..16) };
            let (mx, my) = if along { (gx, gy + offset) } else { (gx + offset, gy) };
            let spots: Vec<(i32, i32)> = (-3..=3)
                .flat_map(|i| (-3..=3).map(move |j| (mx / 8 * 8 + 8 * i, my / 8 * 8 + 5 + 8 * j)))
                .filter(|&(x, y)| {
                    let (ahead, beside) = ((mx - x) * dx + (my - y) * dy, (mx - x) * dy + (my - y) * dx);
                    (9..=16).contains(&ahead) && beside.abs() <= 6
                })
                .collect();
            if spots.is_empty() {
                continue;
            }
            let (lx, ly) = spots[rng.random_range(0..spots.len())];
            set_up(&mut s, slot, (mx as u8, my as u8, facing.value()), (lx as u8, ly as u8, d.value()));
            let of = |base: u16| base + u16::from(slot);
            for (addr, v) in [(of(HP), 0xF0), (of(INVINCIBILITY), 0), (of(0x394), offset as u8)] {
                s.nes_mut().poke(addr, v);
            }
            s.apply_ram(&[]);
            let view = s.state().clone();
            let grid = build_grid(&view, &decode_room_state(view.ram()));
            // On the floor, both of them, and the monster at both ends of its step: one the test puts into a wall is no
            // forecast's business.
            let floor = |x: i32, y: i32| contact::travel_up_to((x - 1) as f32, y as f32, 1.0, 0.0, &grid, 1) == 1.0;
            let ends = floor(gx, gy) && floor(gx + if along { 0 } else { 16 }, gy + if along { 16 } else { 0 });
            let Some(press) = wand::press(&view, d).filter(|_| floor(lx, ly) && ends) else { continue };
            let forecast = wand::shot_meets(&view, &grid, &press, |i| i == slot);
            let frames = watch(&mut s, |s| {
                s.swing_wand(WandSwing::plain(d)).unwrap();
                s.press(0, 90);
            });
            let i = usize::from(slot);
            let at = |f: usize| (i32::from(frames[f][usize::from(X) + i]), i32::from(frames[f][usize::from(Y) + i]));
            let hp = |f: usize| frames[f][usize::from(HP) + i];
            let press = press_frame(&frames);
            let hit = (press..press + 14).find(|&f| hp(f) < hp(f - 1));
            // Struck: a Zol or a Vire that splits is another monster from then on, a Wizzrobe may be gone.
            let kind = |f: usize| frames[f][0x34F + i];
            let Some(hit) = hit.filter(|&f| (f..f + 24).all(|g| kind(g) == case.id)) else { continue };
            let entry = tally.entry(case.id).or_default();
            entry.0 += 1;
            let (from, to) = (at(hit - 1), at(hit + 24));
            let moved = (to.0 - from.0) * dx + (to.1 - from.1) * dy;
            let e = view.enemy_by_index(slot).unwrap();
            let want = wand::push(&view, e, d, (from.0 as f32, from.1 as f32), 0) as i32;
            entry.1 += u32::from(moved > 0);
            let name = format!("{} {:#04x} draw {draw}: monster {mx},{my} facing {facing:?}, Link {lx},{ly} {d:?}", case.state, case.id);
            if moved != want {
                wrong.push(format!("{name}: pushed {moved}, forecast {want}"));
            }
            let end = (press + 1..frames.len()).find(|&f| frames[f - 1][0xBA] == 0x80 && frames[f][0xBA] == 0);
            let Some(end) = end else { continue };
            match forecast {
                Some(f) => {
                    entry.2 += 1;
                    if (f.frame as usize).abs_diff(end - press) > 1 {
                        wrong.push(format!("{name}: the shot ends on {}, forecast {}", end - press, f.frame));
                    }
                }
                // The flash ends a frame sooner or later, as its count falls every second frame.
                None if (hit + 1..=end).any(|f| hp(f) < hp(f - 1)) && !(31..=33).contains(&(end - hit)) => {
                    wrong.push(format!("{name}: the shot hits on {}, none forecast", end - press));
                }
                None => {}
            }
        }
    }
    println!("type: struck, pushed, shots met\n{tally:#04x?}");
    assert!(wrong.is_empty(), "{} wrong\n{}", wrong.len(), wrong[..wrong.len().min(40)].join("\n"));
    // Ropes stay: the clock that holds this test's monsters keeps them from being pushed.
    let (pushed, still): (Vec<_>, Vec<_>) = tally.iter().filter(|(_, t)| t.0 > 5).partition(|(_, t)| t.1 > 0);
    assert!(pushed.len() > 12 && still.len() > 3, "{} types pushed, {} not", pushed.len(), still.len());
}

/// The look-ahead credits the swing's step with what the shot and the book's fire will do, and the ledger lands it
/// all on the steps that follow: the rod prediction settles with nothing unlanded, its landed hits its credit.
#[test]
fn the_look_ahead_credits_the_shot_and_the_fire() {
    let Some(mut s) = session() else { return };
    s.look_ahead = LookAhead::All;
    for case in cases().iter().filter(|c| wand::hurts(c.id, Part::Shot) && wand::hurts(c.id, Part::Fire)) {
        let slot = enter(&mut s, case.state, case.id, true);
        set_up(&mut s, slot, (0x78, 0x65, 0), (0x78, 0x95, Direction::N.value()));
        let name = format!("{} {:#04x}", case.state, case.id);
        let change = s.swing_wand(WandSwing::plain(Direction::N)).unwrap();
        let rod: Vec<_> = change.credit.predictions.iter().filter(|p| p.rod).collect();
        assert_eq!(rod.len(), 1, "{name}: one rod prediction");
        let (id, credited) = (rod[0].id, rod[0].credited.clone());
        assert!(credited.iter().any(|&(sl, _)| sl == slot), "{name}: it credits the monster: {credited:?}");
        let mut settled = None;
        let mut landed = 0;
        // WAIT S: Link steps away from the fire, nothing else moves (the clock).
        for _ in 0..20 {
            let c = s.act(zelda::Action::new(zelda::ActionKind::Wait, Direction::S, 16).unwrap()).unwrap();
            landed += c.observed.enemies_hit.iter().filter(|(sl, _)| *sl == slot).map(|(_, d)| d).sum::<i32>();
            if let Some(st) = c.credit.settled.iter().find(|st| st.id == id) {
                settled = Some(st.clone());
                break;
            }
        }
        let st = settled.unwrap_or_else(|| panic!("{name}: never settled"));
        assert!(st.unlanded.is_empty() && !st.cut_short, "{name}: everything credited landed: {st:?}");
        let want: i32 = credited.iter().filter(|(sl, _)| *sl == slot).map(|(_, d)| d).sum();
        assert_eq!(landed, want, "{name}: the hits that landed are the credit");
    }
}

/// Shots back to back with the book: two shots end at the top bound and light fires in `$10` and `$11`; a third made
/// while both burn hits a Gibdo and lights none (asm:SwordShot_HandleBlocked, Candle_Wield finds no free slot). Each
/// new shot starts its own look-ahead though the last fire keeps the Magic slot active, the third's credits the shot
/// alone, and it settles with everything landed.
#[test]
fn shots_back_to_back_with_both_fire_slots_busy() {
    let Some(mut s) = session() else { return };
    s.look_ahead = LookAhead::All;
    let case = case(enemy::GIBDO);
    let slot = enter(&mut s, case.state, case.id, true);
    let away = (0x20, 0xA5);
    set_up(&mut s, slot, (away.0, away.1, 0), (0x78, 0x8D, Direction::N.value()));
    for n in 0..2 {
        // The first fire lights the dark room: play (and B) is frozen while it fades in, and the wand isn't ready.
        while s.state().peek(0x51E) != 0 {
            assert!(!wand::ready(s.state()), "the wand is not offered while the room brightens");
            hold(&mut s, slot, away, 1);
        }
        assert!(wand::ready(s.state()));
        s.swing_wand(WandSwing::plain(Direction::N)).unwrap();
        while s.state().peek(wand::ADDR_SHOT) == wand::SHOT_STATE {
            hold(&mut s, slot, away, 1);
        }
        assert_eq!(s.state().peek(0xBC + n), wand::FIRE_STATE, "shot {n}: its fire");
    }
    while s.state().peek(0x51E) != 0 {
        hold(&mut s, slot, away, 1);
    }
    // The Gibdo 48 pixels above Link, Link back below it.
    let at = (0x78, 0x65);
    set_up(&mut s, slot, (at.0, at.1, 0), (0x78, 0x95, Direction::N.value()));
    let hp = s.state().peek(HP + u16::from(slot));
    let change = s.swing_wand(WandSwing::plain(Direction::N)).unwrap();
    let rod: Vec<_> = change.credit.predictions.iter().filter(|p| p.rod).cloned().collect();
    assert_eq!(rod.len(), 1, "the third shot's look-ahead");
    assert_eq!(rod[0].credited, vec![(slot, if hp <= 0x20 { i32::from(hp >> 4) } else { 2 })], "the shot alone");
    let mut settled = None;
    for _ in 0..12 {
        let c = s.act(zelda::Action::new(zelda::ActionKind::Wait, Direction::S, 16).unwrap()).unwrap();
        if let Some(st) = c.credit.settled.iter().find(|st| st.id == rod[0].id) {
            settled = Some(st.clone());
            break;
        }
    }
    let st = settled.expect("settled");
    assert!(st.unlanded.is_empty() && !st.cut_short, "{st:?}");
}

/// The item sub-screen opened while the book's fire burns: the game is paused and the fire's timer with it (asm:Nmi_Isr
/// counts `ObjTimer` only outside the sub-screen and the pause), so the fire stands as long after it as it would have,
/// and the rod prediction waits for it: every burn the look-ahead credited lands. A Gibdo against the top wall, so the
/// shot's knockback doesn't carry it out of the fire.
#[test]
fn the_item_screen_pauses_the_fire_and_the_ledger_waits() {
    let Some(mut s) = session() else { return };
    s.look_ahead = LookAhead::All;
    let case = case(enemy::GIBDO);
    let slot = enter(&mut s, case.state, case.id, true);
    set_up(&mut s, slot, (0x78, 0x5D, 0), (0x78, 0x8D, Direction::N.value()));
    let change = s.swing_wand(WandSwing::plain(Direction::N)).unwrap();
    let rod: Vec<_> = change.credit.predictions.iter().filter(|p| p.rod).cloned().collect();
    assert_eq!(rod.len(), 1);
    let credited: i32 = rod[0].credited.iter().filter(|(sl, _)| *sl == slot).map(|(_, d)| d).sum();
    assert!(credited > 2, "the look-ahead credits the fire's burns beside the shot: {:?}", rod[0].credited);
    let wait = zelda::Action::new(zelda::ActionKind::Wait, Direction::S, 16).unwrap();
    let mut landed = 0;
    // Until the fire is lit and its light has faded the dark room in (the sub-screen doesn't open meanwhile), then the
    // sub-screen open and closed by START (no step: nothing moves in it).
    while s.state().peek(0xBC) != wand::FIRE_STATE {
        let c = s.act(wait).unwrap();
        landed += c.observed.enemies_hit.iter().filter(|(sl, _)| *sl == slot).map(|(_, d)| d).sum::<i32>();
    }
    while s.state().peek(0x51E) != 0 {
        let c = s.act(wait).unwrap();
        landed += c.observed.enemies_hit.iter().filter(|(sl, _)| *sl == slot).map(|(_, d)| d).sum::<i32>();
    }
    s.press(zelda::executor::buttons::START, 1);
    s.press(0, 100);
    assert_ne!(s.state().peek(0xE1), 0, "the sub-screen is open");
    let timer = s.state().peek(0x28 + 0x10);
    s.press(0, 60);
    assert_eq!(s.state().peek(0x28 + 0x10), timer, "the fire's timer stands still on the sub-screen");
    // Closed frame by frame to its last paused frame: a frame of play outside a step would burn the Gibdo where no step
    // sees it.
    s.press(zelda::executor::buttons::START, 1);
    for _ in 0..80 {
        if s.state().peek(0xE1) == 0 {
            break;
        }
        s.press(0, 1);
    }
    assert_eq!(s.state().peek(0xE1), 0, "the sub-screen is closed");
    let mut settled = None;
    for _ in 0..20 {
        let c = s.act(wait).unwrap();
        landed += c.observed.enemies_hit.iter().filter(|(sl, _)| *sl == slot).map(|(_, d)| d).sum::<i32>();
        if let Some(st) = c.credit.settled.iter().find(|st| st.id == rod[0].id) {
            settled = Some(st.clone());
            break;
        }
    }
    let st = settled.expect("settled");
    assert!(st.unlanded.is_empty() && !st.cut_short, "{st:?}");
    assert_eq!(landed, credited, "the hits that landed are the credit");
}

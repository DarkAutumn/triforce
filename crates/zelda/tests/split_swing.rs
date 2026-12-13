//! The split swing and the sword and wand together, against the real game (docs/split-swing-design.md; zelda-asm
//! `items.md` "Animation and state values", "Sword", "Magic Rod and Book"): what A and B on one frame start, how long
//! Link is held and his shield down, which shot slot `$0E` ends with, the damage on one monster, what a turn on swing
//! frame t does to the blade (or rod), the beam (or magic shot) and the book's fire, what the book's fire costs, and
//! where the turn walks Link (a dungeon door).
//!
//! The lab: a named state run into play; the wand (and the book) given and put on B, the hearts filled, by RAM writes
//! (test setup); monsters pinned beside Link every frame (position and knockback written back, as zelda-asm's traces
//! held a Stalfos; HP set to `$F0` before a run) with the clock on, so nothing walks or touches; Link placed on a grid
//! point. Then raw buttons, frame by frame. Frame 0 is the frame the press is read; each record is the RAM at the end
//! of its frame, what the monsters' collision tests saw.
#![cfg(feature = "zcore")]

mod common;

use zcore::ZCore;

// Controller bits.
const A: u8 = 0x01;
const B: u8 = 0x02;
const PAD_UP: u8 = 0x10;
const PAD_DOWN: u8 = 0x20;
const PAD_LEFT: u8 = 0x40;
const PAD_RIGHT: u8 = 0x80;
// Game direction bits.
const RIGHT: u8 = 1;
const LEFT: u8 = 2;
const DOWN: u8 = 4;
const UP: u8 = 8;

// RAM (zelda-asm ram.md).
const LINK_STATE: usize = 0xAC;
const SWORD: usize = 0xB9;
const SHOT: usize = 0xBA;
const FIRE: [usize; 2] = [0xBC, 0xBD];
const ROD: usize = 0xBE;
const X: usize = 0x70;
const Y: usize = 0x84;
const DIR: usize = 0x98;
const TYPE: usize = 0x34F;
const GRID: usize = 0x394;
const HP: usize = 0x485;
const FLASH: usize = 0x4F0;
const SHOVE_DIR: usize = 0xC0;
const SHOVE_DISTANCE: usize = 0xD3;
const INV_SWORD: usize = 0x657;
const INV_ROD: usize = 0x65F;
const INV_BOOK: usize = 0x661;
const SELECTED: usize = 0x656;
const CLOCK: usize = 0x66C;
const HEARTS: usize = 0x66F;
const PARTIAL: usize = 0x670;
const BRIGHTENING: usize = 0x51E;
const CANDLE_STATE: usize = 0x51F;
const DOORWAY_DIR: usize = 0x53;
const MAGIC_SHOT: u8 = 0x80;
const SWORD_SHOT: u8 = 0x10;
const BOOK_FIRE: u8 = 0x22;
const RED_GORIYA: u8 = 0x06;

/// The lab's room: level 2 room `$1E` entered from the south (five red Goriyas), run into play.
const ROOM: &str = "2_1es_0";
/// Link's place in it: a grid point in the open middle of the floor.
const LINK_AT: (u8, u8) = (0x78, 0x8D);

type Ram = [u8; 0x800];

fn pad(dir: u8) -> u8 {
    match dir {
        RIGHT => PAD_RIGHT,
        LEFT => PAD_LEFT,
        DOWN => PAD_DOWN,
        UP => PAD_UP,
        _ => 0,
    }
}

fn opposite(dir: u8) -> u8 {
    match dir {
        RIGHT => LEFT,
        LEFT => RIGHT,
        DOWN => UP,
        _ => DOWN,
    }
}

fn poke(core: &mut ZCore, addr: usize, value: u8) {
    core.poke(addr as u16, value);
}

/// What Link carries for a run: the sword's grade, the wand on B, the book; hearts full (beams) or half a heart short.
#[derive(Clone, Copy)]
struct Kit {
    sword: u8,
    wand: bool,
    book: bool,
    full: bool,
}

const KIT: Kit = Kit { sword: 1, wand: true, book: true, full: true };

/// `name` run into play (90 idle frames: the room's monsters out of their clouds) with `kit` given, the clock on
/// (`clock`) and Link's own knockback cleared, Link where the state has him.
fn lab_here(name: &str, kit: Kit, clock: bool) -> ZCore {
    let mut core = common::to_play(name, false).unwrap_or_else(|| panic!("{name}: no play"));
    for _ in 0..90 {
        core.run_frame(0, false);
    }
    let hearts = core.ram()[HEARTS] >> 4;
    poke(&mut core, INV_SWORD, kit.sword);
    poke(&mut core, INV_ROD, u8::from(kit.wand));
    poke(&mut core, INV_BOOK, u8::from(kit.book));
    if kit.wand {
        poke(&mut core, SELECTED, 8);
    }
    if kit.full {
        poke(&mut core, HEARTS, (hearts << 4) | hearts);
        poke(&mut core, PARTIAL, 0xFF);
    } else {
        poke(&mut core, HEARTS, (hearts << 4) | (hearts - 1));
        poke(&mut core, PARTIAL, 0x7F);
    }
    poke(&mut core, CLOCK, u8::from(clock));
    poke(&mut core, SHOVE_DIR, 0);
    poke(&mut core, SHOVE_DISTANCE, 0);
    poke(&mut core, FLASH, 0);
    core
}

/// [`lab_here`], then Link put at `at` on a grid point facing `facing`.
fn lab(name: &str, kit: Kit, at: (u8, u8), facing: u8, clock: bool) -> ZCore {
    let mut core = lab_here(name, kit, clock);
    poke(&mut core, X, at.0);
    poke(&mut core, Y, at.1);
    poke(&mut core, DIR, facing);
    poke(&mut core, GRID, 0);
    // One idle frame so the writes settle (no buttons: Link stays).
    core.run_frame(0, false);
    core
}

/// The room's monster slots (type not 0), lowest first.
fn monsters(core: &ZCore) -> Vec<usize> {
    (1..=0xB).filter(|&i| core.ram()[TYPE + i] != 0).collect()
}

/// A monster held at a place every frame: its slot and corner.
#[derive(Clone, Copy)]
struct Pin {
    slot: usize,
    x: u8,
    y: u8,
}

fn pin(core: &mut ZCore, p: Pin) {
    poke(core, X + p.slot, p.x);
    poke(core, Y + p.slot, p.y);
    poke(core, SHOVE_DIR + p.slot, 0);
    poke(core, SHOVE_DISTANCE + p.slot, 0);
}

/// `frames` frames with `buttons(f)` on frame f, `pins` written back before each, the other monsters parked in the
/// bottom-right corner: each frame's RAM.
fn run(core: &mut ZCore, pins: &[Pin], frames: u32, buttons: impl Fn(u32) -> u8) -> Vec<Ram> {
    let parked: Vec<usize> = monsters(core).into_iter().filter(|s| !pins.iter().any(|p| p.slot == *s)).collect();
    let mut seen = Vec::new();
    for f in 0..frames {
        for &p in pins {
            pin(core, p);
        }
        for &s in &parked {
            pin(core, Pin { slot: s, x: 0xD0, y: 0xBD });
        }
        core.run_frame(buttons(f), false);
        seen.push(*core.ram());
    }
    seen
}

/// Two monsters pinned on each side of Link at `at` along `axis` (`LEFT`/`RIGHT` or `UP`/`DOWN`), 16 pixels off: in
/// the blade's (and the rod's state-2) reach facing each, outside the rod's state-1 area facing left or right
/// (zelda-asm items.md: the stab box, `$10` along and `$0C` across from the sword's point). [`ROOM`]'s red Goriyas.
fn flank_at(core: &ZCore, axis: u8, (lx, ly): (u8, u8)) -> [Pin; 2] {
    let slots = monsters(core);
    assert!(slots.len() >= 2 && slots[..2].iter().all(|&s| core.ram()[TYPE + s] == RED_GORIYA), "{ROOM}: two red Goriyas");
    if axis == LEFT || axis == RIGHT {
        [Pin { slot: slots[0], x: lx - 16, y: ly }, Pin { slot: slots[1], x: lx + 16, y: ly }]
    } else {
        [Pin { slot: slots[0], x: lx, y: ly - 16 }, Pin { slot: slots[1], x: lx, y: ly + 16 }]
    }
}

/// The frames on which `slot` lost HP, with the loss.
fn hits(frames: &[Ram], slot: usize) -> Vec<(u32, u8)> {
    let mut out = Vec::new();
    let mut before = 0xF0u8;
    for (f, r) in frames.iter().enumerate() {
        let hp = r[HP + slot];
        if hp < before {
            out.push((f as u32, before - hp));
        }
        before = hp;
    }
    out
}

/// Keeps the pinned monsters alive: HP back to `$F0` (test setup), before a run.
fn fill_hp(core: &mut ZCore, pins: &[Pin]) {
    for p in pins {
        poke(core, HP + p.slot, 0xF0);
        poke(core, FLASH + p.slot, 0);
    }
}

/// The first frame slot `$0E` holds a shot: (frame, its state, its direction).
fn first_shot(frames: &[Ram]) -> Option<(u32, u8, u8)> {
    frames.iter().enumerate().find(|(_, r)| r[SHOT] != 0).map(|(f, r)| (f as u32, r[SHOT], r[DIR + 0x0E]))
}

/// The buttons of a press `with` (A, B or both) facing `facing`, then `turn` tapped on frame `t` (none if 0 or None).
fn split(with: u8, facing: u8, turn: Option<(u32, u8)>) -> impl Fn(u32) -> u8 {
    move |f| {
        let mut b = 0;
        if f == 0 {
            b |= with | pad(facing);
        }
        if let Some((t, dir)) = turn
            && f == t
        {
            b |= pad(dir);
        }
        b
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 1. A and B on the same frame.

/// The frames Link is held (stands still with his facing held: the first frame he moves), the frames his state is
/// `$10` or more (the shield off, asm:Link_CheckMonsterTouch_NoReset), and the frames of the sword and the rod.
fn hold_and_shield(frames: &[Ram], at: (u8, u8)) -> (u32, u32, u32, u32) {
    let moved = frames.iter().position(|r| (r[X], r[Y]) != at).unwrap() as u32;
    let down = frames.iter().filter(|r| r[LINK_STATE] >= 0x10).count() as u32;
    let sword = frames.iter().filter(|r| r[SWORD] != 0).count() as u32;
    let rod = frames.iter().filter(|r| r[ROD] >= 0x30).count() as u32;
    (moved, down, sword, rod)
}

/// The room the walking tests use: level 2 room `$7D` entered from the south, no monsters; from [`LINK_AT`] Link
/// walks up unhindered for 40 frames (blocks stand left and right of him, and around him in [`ROOM`]).
const WALK_ROOM: &str = "2_7ds_0";

/// Link in [`WALK_ROOM`] facing up, after checking that holding up walks him 45 pixels or more in 40 frames.
fn walk_lab() -> ZCore {
    let mut core = lab(WALK_ROOM, KIT, LINK_AT, UP, true);
    let frames = run(&mut core, &[], 40, |_| PAD_UP);
    assert!(LINK_AT.1 - frames[39][Y] >= 45, "{WALK_ROOM}: Link walks up from {LINK_AT:?}");
    lab(WALK_ROOM, KIT, LINK_AT, UP, true)
}

/// Link's state each frame, as hex pairs: the timeline the doc quotes.
fn timeline(frames: &[Ram], n: usize) -> String {
    frames.iter().take(n).map(|r| format!("{:02x}", r[LINK_STATE])).collect::<Vec<_>>().join(" ")
}

/// A, B, and A+B pressed on one frame, up (the way Link faces) held from then on: Link moves on frame 13 in each, the
/// shield is off on frames 0-12 in each (13 frames), and the sword and the rod run the same states frame by frame,
/// 15 frames each; A+B makes both. At full hearts the beam is made on frame 12 and the magic shot overwrites it in the
/// same frame: `$0E` ends frame 12 as `$80`, always.
#[test]
fn a_and_b_on_one_frame_start_both_in_step_and_hold_link_no_longer() {
    const STEPS: [u8; 16] = [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 4, 5, 0];
    for (with, name) in [(A, "A"), (B, "B"), (A | B, "A+B")] {
        let mut core = walk_lab();
        let frames = run(&mut core, &[], 40, |f| PAD_UP | if f == 0 { with } else { 0 });
        let (moved, down, sword, rod) = hold_and_shield(&frames, LINK_AT);
        println!("{name}: moves on frame {moved}, shield off {down} frames, sword {sword}, rod {rod}; Link {}", timeline(&frames, 16));
        assert_eq!(moved, 13, "{name}: Link moves on frame 13");
        assert_eq!(down, 13, "{name}: the shield is off on frames 0-12");
        let state = |r: &Ram| r[LINK_STATE];
        assert_eq!(state(&frames[0]), 0x11, "{name}: frame 0");
        assert_eq!(state(&frames[11]), 0x11, "{name}: frame 11");
        assert_eq!(state(&frames[12]), 0x31, "{name}: frame 12");
        assert_eq!(state(&frames[13]), 0, "{name}: frame 13");
        for (f, &step) in STEPS.iter().enumerate() {
            let sword_want = if with & A != 0 { step } else { 0 };
            let rod_want = if with & B != 0 && step != 0 { 0x30 + step } else { 0 };
            assert_eq!((frames[f][SWORD], frames[f][ROD]), (sword_want, rod_want), "{name} frame {f}: the sword's and the rod's states");
        }
        let shot = first_shot(&frames).map(|(f, s, _)| (f, s));
        let want = if with & B != 0 { (12, MAGIC_SHOT) } else { (12, SWORD_SHOT) };
        assert_eq!(shot, Some(want), "{name}: the shot");
    }
}

/// The two presses a frame or more apart, up (the way Link faces) held throughout: the second is lost (Link's state is
/// not 0 when it is read) until frame 14 for the other button or 16 for the same one (its slot is busy to 15); after
/// A+B on one frame either button waits for 16. The other button on frame 14 or 15 starts while the first weapon is in
/// its states 4-5, whose state changes write Link's animation counter 1: his use state ends early (0 from frame 16 on
/// 14; `$31`, walking but the shield off, from 16 to 26 on 15), so he stands 2 more frames, not 13, while the second
/// weapon swings on. Each case's frames standing still (holding a way he can walk) and with the shield off, over 40
/// frames.
#[test]
fn a_and_b_apart_lose_the_second_press() {
    for (first, second, name, accepted_from) in [
        (A, B, "A then B", 14),
        (B, A, "B then A", 14),
        (A, A, "A then A", 16),
        (B, B, "B then B", 16),
        (A | B, A, "A+B then A", 16),
        (A | B, B, "A+B then B", 16),
    ] {
        for gap in 1..=17u32 {
            let mut core = walk_lab();
            let buttons = |f| PAD_UP | if f == 0 { first } else if f == gap { second } else { 0 };
            let frames = run(&mut core, &[], 40, buttons);
            let (g, slot, start) = (gap as usize, if second == B { ROD } else { SWORD }, if second == B { 0x31 } else { 1 });
            let started = frames[g][slot] == start && frames[g - 1][slot] != start;
            let still = frames.windows(2).filter(|w| (w[0][X], w[0][Y]) == (w[1][X], w[1][Y])).count() + 1;
            let down = frames.iter().filter(|r| r[LINK_STATE] >= 0x10).count();
            let shots: Vec<(usize, u8)> =
                frames.iter().enumerate().filter(|(f, r)| *f == 0 || r[SHOT] != frames[f - 1][SHOT]).map(|(f, r)| (f, r[SHOT])).collect();
            println!(
                "{name} {gap} apart: second {}, still {still}, shield off {down}, shot slot {shots:?}; Link {}",
                if started { "starts" } else { "lost" },
                timeline(&frames, 32)
            );
            assert_eq!(started, gap >= accepted_from, "{name} {gap} apart");
            let (want_still, want_down) = match (started, gap, accepted_from) {
                (false, ..) => (13, 13),
                (true, 14, 14) => (15, 15),
                (true, 15, 14) => (15, 25),
                _ => (26, 26),
            };
            assert_eq!((still, down), (want_still, want_down), "{name} {gap} apart: still, shield off");
        }
    }
}

/// One monster in front (facing right, 16 pixels off: outside the rod's state-1 area), each sword: the sword alone its
/// damage (`$10` wooden, `$20` white, `$40` magic), the rod alone `$20`, both on one frame the sum, all on frame 4: the
/// damage stacks.
#[test]
fn a_and_b_damage_stacks_on_one_frame() {
    for (sword, blade) in [(1u8, 0x10u8), (2, 0x20), (3, 0x40)] {
        for (with, name, want) in [(A, "A", blade), (B, "B", 0x20), (A | B, "A+B", blade + 0x20)] {
            let mut core = lab(ROOM, Kit { sword, ..KIT }, LINK_AT, RIGHT, true);
            let pins = [flank_at(&core, RIGHT, LINK_AT)[1]];
            fill_hp(&mut core, &pins);
            let frames = run(&mut core, &pins, 20, |f| if f == 0 { with } else { 0 });
            let h = hits(&frames, pins[0].slot);
            println!("sword {sword}, {name}: {h:?}");
            assert_eq!(h, vec![(4, want)], "sword {sword}, {name}");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 3-5. The split: a turn on swing frame t.

/// What one split did: the first hit frame on each side (the side faced at the press, the other), the shot's state
/// and direction on the frame it was made, and where the book's fire stood.
#[derive(Debug, PartialEq)]
struct Split {
    t: u32,
    first: Vec<(u32, u8)>,
    second: Vec<(u32, u8)>,
    shot: Option<(u32, u8, u8)>,
    fire: Option<(u8, u8)>,
    /// Link's state timeline over frames 0-15 (the turn changes nothing in it), his place unchanged through the
    /// swing, and his facing after it.
    link: String,
    stood: bool,
    facing_after: u8,
}

fn split_run(with: u8, facing: u8, t: Option<u32>, kit: Kit) -> Split {
    let mut core = lab(ROOM, kit, LINK_AT, facing, true);
    split_from(&mut core, with, facing, t)
}

/// [`split_run`] from wherever `core` has Link (the monsters pinned 16 pixels off each side of him).
fn split_from(core: &mut ZCore, with: u8, facing: u8, t: Option<u32>) -> Split {
    let at = (core.ram()[X], core.ram()[Y]);
    let [a, b] = flank_at(core, facing, at);
    // flank puts [0] left/up and [1] right/down.
    let (front, back) = if facing == LEFT || facing == UP { (a, b) } else { (b, a) };
    let pins = [front, back];
    fill_hp(core, &pins);
    let frames = run(core, &pins, 140, split(with, facing, t.map(|t| (t, opposite(facing)))));
    let fire = frames.iter().find_map(|r| FIRE.iter().position(|&s| r[s] == BOOK_FIRE).map(|i| (r[X + 0x10 + i], r[Y + 0x10 + i])));
    Split {
        t: t.unwrap_or(99),
        first: hits(&frames, front.slot),
        second: hits(&frames, back.slot),
        shot: first_shot(&frames),
        fire,
        link: timeline(&frames, 16),
        stood: frames.iter().take(16).all(|r| (r[X], r[Y]) == at),
        facing_after: frames[15][DIR],
    }
}

/// Prints the table of a split for every turn frame (the evidence the design doc quotes): run with `--ignored
/// --nocapture`.
#[test]
#[ignore]
fn split_tables() {
    for (with, name) in [(A, "sword"), (B, "wand"), (A | B, "both")] {
        for facing in [LEFT, UP] {
            println!("== {name}, facing {facing} at the press, turned to {} on frame t", opposite(facing));
            println!("{:?}", split_run(with, facing, None, KIT));
            for t in 1..=15 {
                println!("{:?}", split_run(with, facing, Some(t), KIT));
            }
        }
    }
}

/// What a split facing left (or up, `vertical`) at the press and turned the opposite way on frame t does (monsters 16
/// pixels off each side, the wooden sword `$10`, the rod `$20`), by weapon (A, B or both) and t: the hits on each side
/// (frame, damage), and the shot (frame made, state at the end of that frame, its way). The blade hits only in its
/// state 2 (frames 4-11), the rod in every state (0-14; in state 5, frame 14, where state 4 left it); each takes Link's
/// facing every frame, the turn read in Link's update before theirs, so a turn on frame t puts them on the new side on
/// frame t. Facing up the rod's state-1 place (frames 0-3, over Link's head) reaches the monster above on frame 0, which
/// is then flashing when the blade comes out: that side gets the rod's `$20` alone. The shot is made on frame 12 in the
/// facing of that frame. A shot made point-blank on the second monster (t = 12: no blade or rod hit there before) hits
/// it on frame 12: the beam spreads (`$11`), the magic shot ends in the same frame (no state seen) and leaves the
/// book's fire 16 pixels from Link; the monster, pinned in the fire (test setup), is burned on frames 44 and 76.
#[allow(clippy::type_complexity)]
fn expected(with: u8, full: bool, t: u32, vertical: bool) -> (Vec<(u32, u8)>, Vec<(u32, u8)>, Option<(u32, u8, u8)>) {
    let blade = with & A != 0;
    let rod = with & B != 0;
    let both_damage = if blade { 0x10 } else { 0 } + if rod { 0x20 } else { 0 };
    let first = if vertical && rod {
        vec![(0, 0x20)]
    } else if t <= 4 {
        vec![]
    } else {
        vec![(4, both_damage)]
    };
    let second = match t {
        1..=4 => vec![(4, both_damage)],
        5..=11 => vec![(t, both_damage)],
        12 if rod => vec![(12, 0x20), (44, 0x10), (76, 0x10)],
        12 if full => vec![(12, 0x10)],
        13 if rod => vec![(13, 0x20)],
        _ => vec![],
    };
    let (press, turned) = if vertical { (UP, DOWN) } else { (LEFT, RIGHT) };
    let way = if t <= 12 { turned } else { press };
    let shot = if rod {
        (t != 12).then_some((12, MAGIC_SHOT, way))
    } else if full {
        // The point-blank beam spreads at once; its direction byte is then the spread's.
        Some((12, if t == 12 { 0x11 } else { SWORD_SHOT }, way))
    } else {
        None
    };
    (first, second, shot)
}

/// The split's window, every turn frame 1-15, left then right and up then down, for the sword (with and without
/// beams), the wand and both: as [`expected`] says. The turn costs nothing through frame 12: the same state timeline
/// as the plain swing (the shield off on 0-12), Link standing, facing the new way after. A tap from frame 13 on is a
/// step (Link's state is no longer `$1x`): up then down, where the floor below is open, it walks him.
#[test]
fn the_split_window() {
    for vertical in [false, true] {
        let (press, turned) = if vertical { (UP, DOWN) } else { (LEFT, RIGHT) };
        for (with, full, name) in [(A, true, "sword, beams"), (A, false, "sword"), (B, true, "wand"), (A | B, true, "both")] {
            let plain = split_run(with, press, None, Kit { full, ..KIT });
            for t in 1..=15 {
                let s = split_run(with, press, Some(t), Kit { full, ..KIT });
                let (first, second, shot) = expected(with, full, t, vertical);
                let name = format!("{name}, {press} then {turned}, t {t}");
                assert_eq!(s.first, first, "{name}: the side faced at the press; {s:?}");
                assert_eq!(s.second, second, "{name}: the side turned to; {s:?}");
                if t == 12 && with == A {
                    assert_eq!(s.shot.map(|(f, st, _)| (f, st)), shot.map(|(f, st, _)| (f, st)), "{name}: {s:?}");
                } else {
                    assert_eq!(s.shot, shot, "{name}: the shot; {s:?}");
                }
                assert_eq!(s.link, plain.link, "{name}: Link's state");
                assert_eq!(s.facing_after, turned, "{name}: Link faces the new way after");
                if t <= 12 {
                    assert!(s.stood, "{name}: Link stands");
                } else if vertical {
                    assert!(!s.stood, "{name}: the tap walks Link");
                }
                // Left and right from 13 on say nothing: blocks stand on both sides of Link in ROOM.
            }
        }
    }
}

/// Off a grid point a reversal still turns Link (asm:Link_ModifyDirOnGridLine case 3: the grid offset unchanged), so
/// the split works anywhere: Link walked a frame down (grid offset 2), then A facing down and up on frame 8. The rod
/// facing down starts over Link's head (state 1, frames 0-3), so the wand hits the monster behind him on frame 0,
/// before any turn.
#[test]
fn the_split_works_off_the_grid() {
    for (with, name) in [(A, "sword"), (B, "wand")] {
        let mut core = lab(ROOM, Kit { full: false, ..KIT }, LINK_AT, DOWN, true);
        run(&mut core, &[], 1, |_| PAD_DOWN);
        let offset = core.ram()[GRID];
        assert_ne!(offset, 0, "off the grid");
        let s = split_from(&mut core, with, DOWN, Some(8));
        println!("{name} off the grid (offset {offset}): {s:?}");
        let want = if with == A { (vec![(4, 0x10)], vec![(8, 0x10)]) } else { (vec![(4, 0x20)], vec![(0, 0x20)]) };
        assert_eq!((s.first, s.second), want, "{name}");
        assert_eq!(s.facing_after, UP);
    }
}

/// The owner's fallback turn (Dec 13): with nothing hit on the side the swing started on, turn on the last frame that
/// still hits the side turned to. Link faces left at the press with nothing on the left; one Goriya on the right,
/// near (16 pixels: the blade's or the rod's reach) or far (64 pixels: only the beam or the magic shot reaches it);
/// the right tapped on frame t. Returns that monster's hits.
fn last_turn(with: u8, full: bool, t: u32, far: bool) -> Vec<(u32, u8)> {
    let mut core = lab(ROOM, Kit { full, ..KIT }, LINK_AT, LEFT, true);
    let slot = monsters(&core)[0];
    let pins = [Pin { slot, x: LINK_AT.0 + if far { 64 } else { 16 }, y: LINK_AT.1 }];
    fill_hp(&mut core, &pins);
    let frames = run(&mut core, &pins, 80, split(with, LEFT, Some((t, RIGHT))));
    hits(&frames, slot)
}

/// The last turn frame that still hits the side turned to: for the sword, 11 (the blade's last hitting frame, and
/// the beam made on 12 leaves the new way); on 12 the blade is out of its hitting state and only the beam (full
/// hearts) still goes the new way; from 13 nothing does. For the wand, 12 is the last turn that sends the magic shot
/// the new way (the shot is made on 12 after Link's update has turned him); 13 still hits with the rod alone (state
/// 4), the shot gone the first way; from 14 nothing.
#[test]
fn the_last_turn_frame() {
    let near = |with, full, t| last_turn(with, full, t, false);
    let far = |with, full, t| last_turn(with, full, t, true);
    // The sword without beams: the blade on 11, nothing from 12.
    assert_eq!(near(A, false, 11), vec![(11, 0x10)], "sword, no beams, turn 11: the blade on 11");
    assert_eq!(near(A, false, 12), vec![], "sword, no beams, turn 12: no blade");
    // The sword with beams: the blade on 11 (the beam then flies through the flashing monster); a far monster only
    // the beam reaches, turned on 11 or 12; from 13 the beam leaves the first way.
    assert_eq!(near(A, true, 11), vec![(11, 0x10)], "sword, beams, turn 11: the blade on 11");
    let beam11 = far(A, true, 11);
    println!("sword, beams, far monster: turn 11 {beam11:?}, turn 12 {:?}, turn 13 {:?}", far(A, true, 12), far(A, true, 13));
    assert!(matches!(beam11.as_slice(), [(f, 0x10)] if *f > 12), "turn 11: the beam hits the far monster");
    assert_eq!(far(A, true, 12), beam11, "turn 12: the beam the same");
    assert_eq!(far(A, true, 13), vec![], "turn 13: the beam the first way");
    // The wand: the shot the new way on 12; on 13 the rod alone; from 14 nothing.
    let shot12 = far(B, true, 12);
    println!("wand, far monster: turn 12 {shot12:?}, turn 13 {:?}", far(B, true, 13));
    assert!(matches!(shot12.first(), Some((f, 0x20)) if *f > 12), "wand, turn 12: the shot hits the far monster");
    assert_eq!(far(B, true, 13), vec![], "wand, turn 13: the shot the first way");
    assert_eq!(near(B, false, 13), vec![(13, 0x20)], "wand, turn 13: the rod on 13");
    assert_eq!(near(B, false, 14), vec![], "wand, turn 14: nothing");
}

// ---------------------------------------------------------------------------------------------------------------
// 2. The fire's costs.

/// A wand swing toward a near wall, then walking on to it: the book's fire stands where the shot met the bound from
/// frame 18, 12 pixels from the farthest Link can go, and burns him half a heart on frame 22 (`HeartPartial` `$FF` to
/// `$7F`, the full hearts unchanged: beams lost); without the book nothing burns.
#[test]
fn the_book_fire_burns_link_walking_after_his_shot() {
    for book in [true, false] {
        let at = (0xC0, LINK_AT.1);
        let mut core = lab(ROOM, Kit { book, ..KIT }, at, RIGHT, false);
        // The room's monsters parked far off in the bottom-left corner; the clock off so a burn counts.
        let pins: Vec<Pin> = monsters(&core).into_iter().map(|slot| Pin { slot, x: 0x20, y: 0xBD }).collect();
        let before = (core.ram()[HEARTS], core.ram()[PARTIAL]);
        let frames = run(&mut core, &pins, 80, |f| PAD_RIGHT | if f == 0 { B } else { 0 });
        let fire = frames.iter().position(|r| r[FIRE[0]] == BOOK_FIRE || r[FIRE[1]] == BOOK_FIRE);
        let burned = frames.iter().position(|r| (r[HEARTS], r[PARTIAL]) != before);
        let after = burned.map(|f| (frames[f][X], frames[f][HEARTS], frames[f][PARTIAL]));
        println!("book {book}: fire from frame {fire:?}, Link burned on frame {burned:?} ({after:?}), Link's X {}", frames[79][X]);
        if book {
            assert_eq!((fire, burned), (Some(18), Some(22)), "the fire stands, then burns Link");
            assert_eq!(after.map(|(_, h, p)| (h, p)), Some((before.0, 0x7F)), "half a heart: beams lost");
        } else {
            assert_eq!((fire, burned), (None, None), "no book, no fire, no burn");
        }
    }
}

/// The book's first fire in a dark room (level 4 room `$30`, `CandleState` 0) lights it: for the fade's 31 frames
/// play stands still (Link, holding down after his swing, stops; the monsters are parked by [`run`]), and the room is
/// lit after (`CandleState` 2).
#[test]
fn the_book_fire_in_a_dark_room_freezes_play() {
    let mut core = lab("4_30s_0", KIT, LINK_AT, UP, false);
    assert_eq!(core.ram()[CANDLE_STATE], 0, "a dark room, not lit");
    // Down held from frame 14 to 70: walking before the fade and after it, not out of the room's south door.
    let frames = run(&mut core, &[], 200, |f| if f == 0 { B } else if (14..=70).contains(&f) { PAD_DOWN } else { 0 });
    let fire = frames.iter().position(|r| r[FIRE[0]] == BOOK_FIRE || r[FIRE[1]] == BOOK_FIRE);
    let fading: Vec<usize> = (0..frames.len()).filter(|&f| frames[f][BRIGHTENING] != 0).collect();
    println!("dark room: fire from frame {fire:?}, brightening on frames {:?}-{:?}", fading.first(), fading.last());
    assert!(fire.is_some());
    assert_eq!(fading.len(), 31, "the fade's frames");
    assert_eq!(fading.last().unwrap() - fading[0] + 1, 31, "one run of frames");
    // Link, holding down, moves on the frame that lights the fire (his update comes before the weapons'), then stands
    // through the fade.
    let link = |f: usize| (frames[f][X], frames[f][Y]);
    let still: Vec<usize> = (fading[0] + 1..frames.len()).take_while(|&f| link(f) == link(fading[0])).collect();
    println!("Link stands on frames {:?}-{:?}; then {:?}", still.first(), still.last(), link(still.last().unwrap() + 1));
    assert_ne!(link(fading[0]), link(fading[0] - 1), "Link walks before the fade");
    assert_eq!(still.len(), 31, "Link frozen through the fade");
    assert_eq!(frames[199][CANDLE_STATE], 2, "lit after");
}

// ---------------------------------------------------------------------------------------------------------------
// The turn where a direction moves Link whatever his state.

/// At a dungeon door the doorway's rule runs during a use (asm:Link_ModifyDirInDoorway; zelda-asm items.md: "a doorway
/// or the laid ladder can still move him"): a split's turn toward the door walks Link through the swing. Level 2 room
/// `$7D`'s south door, on its column (X `$78`): Link walked up k frames from where the state leaves him (Y 205, in the
/// doorway), then a sword swing facing up (into the room) with down held on frames 5-12. In the door's band (Y 198 and
/// more) A is dropped (asm:Link_FilterInput): no swing. From Y 197 to 189 (`DoorwayDir` set to Y 191; 189 is the
/// bottom floor row) the swing runs and Link walks down 1.5 pixels a frame from frame 5, state `$11` and all. From Y 188
/// (off the grid row) and on the open floor he stands.
#[test]
fn the_turn_at_a_door_walks_link() {
    // The turn held on frames 5-12 (`hold`), or tapped on frame 5 alone, as the executor presses it.
    let probe = |core: &mut ZCore, label: String, hold: bool| -> (u8, bool, Vec<u8>) {
        let (y0, doorway) = (core.ram()[Y], core.ram()[DOORWAY_DIR]);
        let frames = run(core, &[], 16, |f| match f {
            0 => A | PAD_UP,
            5 => PAD_DOWN,
            6..=12 if hold => PAD_DOWN,
            _ => 0,
        });
        let swung = frames[0][SWORD] == 1;
        let ys: Vec<u8> = frames.iter().take(13).map(|r| r[Y]).collect();
        println!("{label}, {}: Y {y0}, doorway {doorway}, swung {swung}: Y {ys:?}", if hold { "held" } else { "tapped" });
        (y0, swung, ys)
    };
    for hold in [true, false] {
        for k in 0..14 {
            let mut core = lab_here(WALK_ROOM, KIT, true);
            run(&mut core, &[], k, |_| PAD_UP);
            run(&mut core, &[], 1, |_| 0);
            let (y0, swung, ys) = probe(&mut core, format!("walked {k}"), hold);
            // Link's state is $11 through frame 11 of a swing: any step then is the door's.
            let walked = ys[5..12].iter().any(|&y| y != y0);
            match y0 {
                198.. => assert!(!swung, "Y {y0}: A dropped in the door's band"),
                189..=197 => assert!(swung && walked, "Y {y0}: the swing runs and the turn walks Link"),
                _ => assert!(swung && !walked, "Y {y0}: the swing runs, Link stands"),
            }
        }
        let mut core = walk_lab();
        let (y0, swung, ys) = probe(&mut core, "open floor".into(), hold);
        assert!(swung && ys.iter().all(|&y| y == y0), "open floor: Link stands");
    }
}

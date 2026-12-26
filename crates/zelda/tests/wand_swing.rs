//! The wand with the sword, every swing in every situation (docs/wand-swing-study.md section 4): the maps and scenes on
//! the real game, each against the arithmetic of the disassembly ([`Arith`]: the boxes, the order the weapon slots are
//! tested in, the flash, the shots' flight, the health cap). The suite runs a small set of each; the full runs are
//! `--ignored` and write their tables to `$WAND_STUDY_DIR` (`~/zelda/research/wand-study/run.sh` makes them all).
//!
//! The lab is `split_swing.rs`'s: a named state run into play, the kit written to RAM, monsters held in place every
//! frame with the clock on, raw buttons. Frame 0 is the frame the press is read. Damage is read from RAM frame by frame
//! ([`landed`]): the health a monster lost, all it had left on the frame it dies, 1 where it had none; in units of `$10`.
#![cfg(feature = "zcore")]

mod common;

use std::fmt::Write as _;
use zcore::{MachineState, ZCore};
use zelda::wand;

const A: u8 = 0x01;
const B: u8 = 0x02;
const RIGHT: u8 = 1;
const LEFT: u8 = 2;
const DOWN: u8 = 4;
const UP: u8 = 8;
const DIRS: [u8; 4] = [UP, DOWN, LEFT, RIGHT];

const FRAME_COUNTER: usize = 0x15;
const X: usize = 0x70;
const Y: usize = 0x84;
const DIR: usize = 0x98;
const LINK_STATE: usize = 0xAC;
const SWORD: usize = 0xB9;
const SHOT: usize = 0xBA;
const ROD: usize = 0xBE;
const SHOVE_DIR: usize = 0xC0;
const SHOVE_DISTANCE: usize = 0xD3;
const TYPE: usize = 0x34F;
const GRID: usize = 0x394;
const FRACTION: usize = 0x3A8;
const META: usize = 0x405;
const HP: usize = 0x485;
const ATTR: usize = 0x4BF;
const FLASH: usize = 0x4F0;
const WORLD_KILLS: usize = 0x627;
const HELP_KILLS: usize = 0x50;
const INV_SWORD: usize = 0x657;
const SELECTED: usize = 0x656;
const CLOCK: usize = 0x66C;
const HEARTS: usize = 0x66F;
const PARTIAL: usize = 0x670;
const MONSTER_FLASH: u8 = 0x10;
const HEALTHY: u8 = 15;

type Ram = [u8; 0x800];

fn pad(dir: u8) -> u8 {
    match dir {
        RIGHT => 0x80,
        LEFT => 0x40,
        DOWN => 0x20,
        UP => 0x10,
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

fn dir_name(dir: u8) -> &'static str {
    match dir {
        RIGHT => "R",
        LEFT => "L",
        DOWN => "D",
        _ => "U",
    }
}

fn poke(core: &mut ZCore, addr: usize, value: u8) {
    core.poke(addr as u16, value);
}

/// One of the study's moves: the buttons, a split or not, and the way Link faces in the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Move {
    with: u8,
    split: bool,
    dir: u8,
}

impl Move {
    fn all() -> Vec<Move> {
        let mut out = Vec::new();
        for with in [A, A | B, B] {
            for split in [false, true] {
                out.extend(DIRS.map(|dir| Move { with, split, dir }));
            }
        }
        out
    }

    fn press_dir(&self) -> u8 {
        if self.split { opposite(self.dir) } else { self.dir }
    }

    /// The last frame a turn still sends something the new way: the blade's last frame, or the magic shot's.
    fn last_turn(&self) -> u32 {
        if self.with & A != 0 { 11 } else { 12 }
    }

    fn name(&self) -> String {
        let kind = match self.with {
            A => "SWORD",
            B => "WAND",
            _ => "WAND+SWORD",
        };
        format!("{kind}{} {}", if self.split { " SPLIT" } else { "" }, dir_name(self.dir))
    }
}

/// A monster held at a place: its corner, its health in units and its flash timer as the press is read.
#[derive(Clone, Copy, Debug)]
struct Mon {
    x: u8,
    y: u8,
    hp: u8,
    flash: u8,
}

fn at_offset((lx, ly): (u8, u8), (dx, dy): (i32, i32), hp: u8) -> Mon {
    Mon { x: (i32::from(lx) + dx) as u8, y: (i32::from(ly) + dy) as u8, hp, flash: 0 }
}

/// A drop: the frame, the monster's index in the scene, the damage.
type Hit = (u32, usize, u8);

fn total(hits: &[Hit], n: usize) -> Vec<u8> {
    (0..n).map(|m| hits.iter().filter(|h| h.1 == m).map(|h| h.2).sum()).collect()
}

/// A room run into play with a kit, Link on a spot, ready to be played from again and again.
struct Lab {
    core: ZCore,
    base: MachineState,
    slots: Vec<usize>,
    at: (u8, u8),
    grade: u8,
    full: bool,
    /// What hurts each monster: the blade (and the beam), the rod, the magic shot. Everything unless set.
    hurt: Vec<[bool; 3]>,
}

impl Lab {
    /// `name` with Link at `at`; the monsters' slots are those `keep` accepts (by type).
    fn new(name: &str, at: (u8, u8), (grade, full, book): (u8, bool, bool), keep: impl Fn(u8) -> bool) -> Lab {
        let mut core = common::to_play(name, false).unwrap_or_else(|| panic!("{name}: no play"));
        for _ in 0..110 {
            core.run_frame(0, false);
        }
        Lab::from(core, at, (grade, full, book), keep)
    }

    /// [`Lab::new`] from a machine in play.
    fn from(mut core: ZCore, at: (u8, u8), (grade, full, book): (u8, bool, bool), keep: impl Fn(u8) -> bool) -> Lab {
        let hearts = core.ram()[HEARTS] >> 4;
        for (addr, value) in [
            (INV_SWORD, grade),
            (usize::from(wand::INV_ROD), 1),
            (usize::from(wand::INV_BOOK), u8::from(book)),
            (SELECTED, wand::SLOT),
            (HEARTS, (hearts << 4) | if full { hearts } else { hearts - 1 }),
            (PARTIAL, if full { 0xFF } else { 0x7F }),
            (CLOCK, 1),
            (SHOVE_DIR, 0),
            (SHOVE_DISTANCE, 0),
            (FLASH, 0),
            (X, at.0),
            (Y, at.1),
            (GRID, 0),
        ] {
            poke(&mut core, addr, value);
        }
        let slots: Vec<usize> = (1..=0xB).filter(|&s| core.ram()[TYPE + s] != 0 && keep(core.ram()[TYPE + s])).collect();
        let mut lab = Lab { base: core.snapshot(), core, slots, at, grade, full, hurt: Vec::new() };
        lab.park(0);
        lab.core.run_frame(0, false);
        lab.base = lab.core.snapshot();
        lab
    }

    fn half_width(&self, m: usize) -> bool {
        self.core.ram()[ATTR + self.slots[m]] & 0x40 != 0
    }

    /// The monsters after the first `used` out of the way.
    fn park(&mut self, used: usize) {
        for i in used..self.slots.len() {
            let s = self.slots[i];
            for (addr, value) in [(X, 0xD0), (Y, 0xBD), (SHOVE_DIR, 0), (SHOVE_DISTANCE, 0)] {
                poke(&mut self.core, addr + s, value);
            }
        }
    }

    fn hold(&mut self, mons: &[Mon]) {
        for (i, m) in mons.iter().enumerate() {
            let s = self.slots[i];
            for (addr, value) in [(X, m.x), (Y, m.y), (SHOVE_DIR, 0), (SHOVE_DISTANCE, 0)] {
                poke(&mut self.core, addr + s, value);
            }
        }
        self.park(mons.len());
    }

    /// Back at the start with `mons` in place, `odd` of the frame counter's parity.
    fn start(&mut self, mons: &[Mon], odd: Option<bool>) {
        self.core.restore(&self.base);
        if let Some(odd) = odd {
            let fc = self.core.ram()[FRAME_COUNTER];
            poke(&mut self.core, FRAME_COUNTER, fc & !1 | u8::from(odd));
        }
        self.hold(mons);
        for (i, m) in mons.iter().enumerate() {
            let s = self.slots[i];
            poke(&mut self.core, HP + s, m.hp << 4);
            poke(&mut self.core, FLASH + s, m.flash);
        }
    }

    /// Plays `mv` for `frames` frames by raw buttons, the split's turn by the executor's rule (the frame after the
    /// first drop from frame 4 on, 5 at the earliest, [`Move::last_turn`] at the latest). The drops, from RAM.
    fn play(&mut self, mv: Move, mons: &[Mon], frames: u32) -> Vec<Hit> {
        let mut hits = Vec::new();
        let mut turned = !mv.split;
        for f in 0..frames {
            self.hold(mons);
            let mut buttons = 0;
            if f == 0 {
                buttons = mv.with | pad(mv.press_dir());
            } else if !turned && (f >= mv.last_turn() || (f >= 5 && hits.iter().any(|h: &Hit| h.0 >= 4))) {
                buttons = pad(mv.dir);
                turned = true;
            }
            let before = *self.core.ram();
            self.core.run_frame(buttons, false);
            self.landed(&before, mons.len(), f, &mut hits);
        }
        hits
    }

    /// The drops of one frame, `before` to now.
    fn landed(&self, before: &Ram, n: usize, frame: u32, hits: &mut Vec<Hit>) {
        let after = self.core.ram();
        for i in 0..n {
            let d = landed(before, after, self.slots[i]);
            if d > 0 {
                hits.push((frame, i, d));
            }
        }
    }

    /// The arithmetic's drops for the same play.
    fn arith(&self, mv: Move, mons: &[Mon], frames: u32) -> Vec<Hit> {
        let ram = self.core.ram();
        let blade = [1, 2, 4][usize::from(self.grade - 1)];
        let mut order: Vec<usize> = (0..mons.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.slots[i]));
        Arith {
            at: self.at,
            blade,
            full: self.full,
            frac: ram[FRACTION + 0x0E],
            overworld: ram[0x10] == 0,
            counter: ram[FRAME_COUNTER],
            half: (0..mons.len()).map(|i| self.half_width(i)).collect(),
            order,
            hurt: (0..mons.len()).map(|i| self.hurt.get(i).copied().unwrap_or([true; 3])).collect(),
        }
        .play(mv, mons, frames)
    }
}

/// The damage one frame did to object slot `s`.
fn landed(before: &Ram, after: &Ram, s: usize) -> u8 {
    let (was, now) = (before[HP + s] >> 4, after[HP + s] >> 4);
    if before[TYPE + s] == 0 || before[META + s] != 0 {
        0
    } else if after[META + s] >= 0x10 {
        was.max(1)
    } else {
        was.saturating_sub(now)
    }
}

/// What the disassembly says a swing does to monsters held in place, all of them hurt by every weapon: the arithmetic
/// the runs test. No book.
struct Arith {
    at: (u8, u8),
    blade: u8,
    full: bool,
    frac: u8,
    overworld: bool,
    counter: u8,
    half: Vec<bool>,
    /// The monsters' indices from the highest slot down, as the game updates them.
    order: Vec<usize>,
    hurt: Vec<[bool; 3]>,
}

impl Arith {
    /// The shot's corner by frame from 12 on.
    fn course(&self, mv: Move, facing: u8) -> Vec<(u8, u8)> {
        let (x, y) = self.at;
        if mv.with & B != 0 {
            return wand::shot_course(x, y, facing, self.frac, self.overworld).iter().map(|s| (s.x, s.y)).collect();
        }
        if !self.full {
            return Vec::new();
        }
        // The sword's slot is updated before the shot's, so a beam moves on the very frame it is made (the rod's after:
        // the magic shot's first frame is still 16 ahead of Link).
        let Some(mut shot) = wand::shot_start(x, y, facing, 0) else { return Vec::new() };
        let mut out = Vec::new();
        while !wand::shot_blocked(&shot, self.overworld) {
            match facing {
                RIGHT => shot.x += 3,
                LEFT => shot.x -= 3,
                DOWN => shot.y += 3,
                _ => shot.y -= 3,
            }
            out.push((shot.x, shot.y));
        }
        out
    }

    fn play(&self, mv: Move, mons: &[Mon], frames: u32) -> Vec<Hit> {
        let mut hits: Vec<Hit> = Vec::new();
        let (mut hp, mut flash): (Vec<u8>, Vec<u8>) = mons.iter().map(|m| (m.hp, m.flash)).unzip();
        let mut dead = vec![false; mons.len()];
        let (mut facing, mut turned) = (mv.press_dir(), !mv.split);
        let mut course: Vec<(u8, u8)> = Vec::new();
        let mut shot_out = false;
        for f in 0..frames {
            if !turned && (f >= mv.last_turn() || (f >= 5 && hits.iter().any(|h| h.0 >= 4))) {
                (facing, turned) = (mv.dir, true);
            }
            if f == 12 {
                course = self.course(mv, facing);
                shot_out = !course.is_empty();
            }
            let place = |frame| wand::rod_at(self.at.0, self.at.1, facing, frame);
            let shot = if shot_out && f >= 12 { course.get((f - 12) as usize).copied() } else { None };
            // The counter is up by one when the frame's update runs; the timer drops on even counts.
            let even = self.counter.wrapping_add(f as u8 + 1) & 1 == 0;
            for &i in &self.order {
                if even && flash[i] > 0 {
                    flash[i] -= 1;
                }
                if dead[i] || flash[i] > 0 {
                    continue;
                }
                let middle = wand::middle(mons[i].x, mons[i].y, if self.half[i] { 0x40 } else { 0 });
                let mut damage = 0;
                if shot_out && shot.is_some_and(|(x, y)| wand::shot_touches(x, y, facing, middle)) {
                    let (d, hurts) = if mv.with & B != 0 { (2, self.hurt[i][2]) } else { (self.blade, self.hurt[i][0]) };
                    damage += if hurts { d } else { 0 };
                    shot_out = false;
                }
                let touches = |frame| place(frame).is_some_and(|(x, y)| wand::rod_touches(x, y, facing, middle));
                if mv.with & A != 0 && (4..=11).contains(&f) && self.hurt[i][0] && touches(f) {
                    damage += self.blade;
                }
                if mv.with & B != 0 && self.hurt[i][1] && touches(f) {
                    damage += 2;
                }
                if damage > 0 {
                    let left = hp[i].max(1);
                    hits.push((f, i, damage.min(left)));
                    if damage >= left {
                        dead[i] = true;
                    } else {
                        hp[i] -= damage;
                        flash[i] = MONSTER_FLASH;
                    }
                }
            }
        }
        hits.sort_unstable();
        hits
    }
}

/// The full runs' table `name` (tab separated) into `$WAND_STUDY_DIR`.
fn save(name: &str, table: &str) {
    let dir = std::env::var("WAND_STUDY_DIR").expect("WAND_STUDY_DIR: where the tables go");
    std::fs::write(format!("{dir}/{name}.tsv"), table).unwrap();
}

/// Level 7's six Blue Goriyas and level 2's five red ones; the open middle of the floor.
const SIX: &str = "7_19w_0";
const FIVE: &str = "2_1es_0";
const MIDDLE: (u8, u8) = (0x78, 0x8D);

fn goriya(id: u8) -> bool {
    matches!(id, 5 | 6)
}

/// `mv` on `mons` is what the arithmetic says, drop by drop.
fn check(lab: &mut Lab, mv: Move, mons: &[Mon], frames: u32, odd: Option<bool>, what: &str) -> (Vec<Hit>, bool) {
    lab.start(mons, odd);
    let want = lab.arith(mv, mons, frames);
    let got = lab.play(mv, mons, frames);
    let same = got == want;
    if !same {
        println!("{what}: {} on {mons:?}: got {got:?}, the arithmetic {want:?}", mv.name());
    }
    (got, same)
}

// ---------------------------------------------------------------------------------------------------------------
// S2 and S3: scenes.

/// Where the monsters of one side stand, relative to Link: out of the wind-up's reach where the side has such places,
/// or on the strip where it spoils the blade.
fn places(side: u8, spoiled: bool) -> [(i32, i32); 3] {
    match (side, spoiled) {
        (RIGHT, false) => [(16, 0), (20, 4), (24, 2)],
        (RIGHT, true) => [(6, -8), (7, -6), (3, -10)],
        (LEFT, false) => [(-16, 0), (-20, 4), (-24, 2)],
        (LEFT, true) => [(-12, -8), (-14, -6), (-9, -10)],
        (UP, false) => [(0, -25), (-4, -25), (4, -25)],
        (UP, true) => [(0, -16), (-4, -20), (4, -12)],
        (DOWN, false) => [(0, 16), (4, 20), (-4, 12)],
        (_, _) => [(0, 1), (-10, 0), (9, -1)],
    }
}

const PROFILES: [(&str, [u8; 6]); 5] = [
    ("healthy", [HEALTHY; 6]),
    ("1", [1; 6]),
    ("2", [2; 6]),
    ("4", [4; 6]),
    ("mixed", [HEALTHY, 1, 2, 4, 3, 6]),
];

fn scene(counts: [usize; 4], spoiled: bool, hp: &[u8; 6]) -> Vec<Mon> {
    let mut out = Vec::new();
    for (side, &n) in DIRS.iter().zip(&counts) {
        for &off in &places(*side, spoiled)[..n] {
            out.push(at_offset(MIDDLE, off, hp[out.len()]));
        }
    }
    out
}

fn counts_up_to(most: usize) -> Vec<[usize; 4]> {
    (0..256usize)
        .map(|c| [c & 3, c >> 2 & 3, c >> 4 & 3, c >> 6 & 3])
        .filter(|c| c.iter().sum::<usize>() <= most)
        .collect()
}

/// S2, the scenes of `counts`: each move's damage, against the arithmetic. The table and the number that differ.
fn run_scenes(counts: &[[usize; 4]], table: &mut String) -> (usize, usize) {
    let (mut runs, mut wrong) = (0, 0);
    for full in [false, true] {
        let mut lab = Lab::new(SIX, MIDDLE, (3, full, false), goriya);
        assert_eq!(lab.slots.len(), 6, "{SIX}: six Goriyas");
        for spoiled in [false, true] {
            for (profile, hp) in &PROFILES {
                for &c in counts {
                    let mons = scene(c, spoiled, hp);
                    for mv in Move::all() {
                        let (hits, same) = check(&mut lab, mv, &mons, 60, None, "S2");
                        runs += 1;
                        wrong += usize::from(!same);
                        let damage = total(&hits, mons.len());
                        let sum: u32 = damage.iter().map(|&d| u32::from(d)).sum();
                        writeln!(
                            table,
                            "{}\t{}\t{profile}\t{}{}{}{}\t{}\t{sum}\t{damage:?}\t{same}",
                            u8::from(full),
                            if spoiled { "spoiled" } else { "clean" },
                            c[0],
                            c[1],
                            c[2],
                            c[3],
                            mv.name(),
                        )
                        .unwrap();
                    }
                }
            }
        }
    }
    (runs, wrong)
}

/// The scenes the owner named (two on each side, two and one, a third side above, one side empty), every move.
#[test]
fn scenes_do_what_the_arithmetic_says() {
    let counts = [[0, 0, 1, 1], [0, 0, 2, 2], [1, 0, 2, 2], [0, 0, 2, 1], [1, 1, 0, 0], [1, 0, 0, 1], [2, 2, 1, 1]];
    let (runs, wrong) = run_scenes(&counts, &mut String::new());
    assert_eq!(wrong, 0, "of {runs} runs");
}

#[test]
#[ignore]
fn full_s2_scenes() {
    let mut table = String::from("full\tplace\thealth\tUDLR\tmove\tdamage\teach\tas_arithmetic\n");
    let (runs, wrong) = run_scenes(&counts_up_to(6), &mut table);
    save("s2", &table);
    println!("S2: {runs} runs, {wrong} differ");
}

/// S3: eight monsters (level 9's Gels, half as wide) at random places, healths and flashes, every move.
fn run_crowds(scenes: u64, table: &mut String) -> (usize, usize) {
    let mut lab = Lab::new("9_26e_0", MIDDLE, (3, true, false), |id| id == 0x15);
    assert_eq!(lab.slots.len(), 8, "eight Gels");
    let (mut runs, mut wrong) = (0, 0);
    let mut rng = 0x5EED_u64;
    let mut draw = |n: u64| {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) % n
    };
    for scene in 0..scenes {
        let mons: Vec<Mon> = (0..8)
            .map(|_| {
                let off = (draw(81) as i32 - 40, draw(81) as i32 - 40);
                let flash = if draw(4) == 0 { draw(17) as u8 } else { 0 };
                Mon { flash, ..at_offset(MIDDLE, off, 1 + draw(15) as u8) }
            })
            .collect();
        for mv in Move::all() {
            let (hits, same) = check(&mut lab, mv, &mons, 60, Some(draw(2) == 1), "S3");
            runs += 1;
            wrong += usize::from(!same);
            writeln!(table, "{scene}\t{}\t{:?}\t{same}", mv.name(), total(&hits, 8)).unwrap();
        }
    }
    (runs, wrong)
}

#[test]
fn crowds_do_what_the_arithmetic_says() {
    let (runs, wrong) = run_crowds(12, &mut String::new());
    assert_eq!(wrong, 0, "of {runs} runs");
}

// ---------------------------------------------------------------------------------------------------------------
// S1: the maps.

/// One swing with a turn on `turn`'s frame, five monsters at offsets, each one's health and flash reset before every
/// frame, so that every frame's hits show; no shot (its slot is held busy). `see` gets each frame, monster, the
/// damage by RAM and by the arithmetic: 4 the blade, 2 the rod.
fn map_run(lab: &mut Lab, facing: u8, turn: Option<(u32, u8)>, offsets: &[(i32, i32)], mut see: impl FnMut(u32, usize, u8, u8)) {
    let mons: Vec<Mon> = offsets.iter().map(|&o| at_offset(lab.at, o, HEALTHY)).collect();
    lab.start(&mons, None);
    let half: Vec<bool> = (0..mons.len()).map(|i| lab.half_width(i)).collect();
    let mut rod = (0, 0);
    for f in 0..15u32 {
        lab.hold(&mons);
        for i in 0..mons.len() {
            let s = lab.slots[i];
            poke(&mut lab.core, HP + s, HEALTHY << 4);
            poke(&mut lab.core, FLASH + s, 0);
        }
        poke(&mut lab.core, SHOT, 0x81);
        let buttons = match turn {
            _ if f == 0 => A | B | pad(facing),
            Some((t, d)) if f == t => pad(d),
            _ => 0,
        };
        let before = *lab.core.ram();
        lab.core.run_frame(buttons, false);
        let r = *lab.core.ram();
        assert!(!matches!(r[SHOT], 0x10 | 0x80), "frame {f}: a shot was made");
        // In its last state the rod stays where it was; the box turns with Link all the same.
        if f < 14 {
            rod = wand::rod_at(r[X], r[Y], r[DIR], f).unwrap();
        }
        for (i, m) in mons.iter().enumerate() {
            let middle = wand::middle(m.x, m.y, if half[i] { 0x40 } else { 0 });
            let touches = wand::rod_touches(rod.0, rod.1, r[DIR], middle);
            let want = if !touches { 0 } else if (4..=11).contains(&f) { 6 } else { 2 };
            see(f, i, landed(&before, &r, lab.slots[i]), want);
        }
    }
}

/// S1 on the offsets of `range` every `step` pixels: (offsets seen, frames that differ), and by facing, turn, frame and
/// weapon the box the hits fill.
fn run_maps(lab: &mut Lab, turns: &[Option<(u32, u8)>], step: usize, table: &mut String) -> (usize, usize) {
    let offsets: Vec<(i32, i32)> = (-36..36).step_by(step).flat_map(|x| (-36..36).step_by(step).map(move |y| (x, y))).collect();
    let (mut seen, mut wrong) = (0, 0);
    let many = lab.slots.len();
    for facing in DIRS {
        for &turn in turns.iter().filter(|t| t.is_none_or(|(_, d)| d != facing)) {
            // Frame and weapon (the rod, the blade): the hits' count and their box.
            let mut boxes = vec![[(0u32, 99, -99, 99, -99); 2]; 15];
            for chunk in offsets.chunks(many) {
                seen += chunk.len();
                map_run(lab, facing, turn, chunk, |f, i, got, want| {
                    wrong += usize::from(got != want);
                    for (w, bit) in [2u8, 4].into_iter().enumerate() {
                        if got & bit != 0 {
                            let (b, (x, y)) = (&mut boxes[f as usize][w], chunk[i]);
                            *b = (b.0 + 1, b.1.min(x), b.2.max(x), b.3.min(y), b.4.max(y));
                        }
                    }
                });
            }
            for (f, b) in boxes.iter().enumerate() {
                for (w, name) in ["rod", "blade"].iter().enumerate() {
                    let (n, x0, x1, y0, y1) = b[w];
                    if n > 0 {
                        let turned = turn.map_or("-".to_owned(), |(t, d)| format!("{} on {t}", dir_name(d)));
                        writeln!(table, "{}\t{turned}\t{f}\t{name}\t{n}\t{x0}\t{x1}\t{y0}\t{y1}", dir_name(facing)).unwrap();
                    }
                }
            }
        }
    }
    (seen, wrong)
}

const MAP_HEADER: &str = "facing\tturn\tframe\tweapon\tpixels\tx0\tx1\ty0\ty1\n";

/// The boxes on a coarse net of offsets, no turn and turns on 2, 5 and 13 each way, full and half width.
#[test]
fn the_boxes_are_the_arithmetics() {
    let turns: Vec<Option<(u32, u8)>> =
        std::iter::once(None).chain([2, 5, 13].into_iter().flat_map(|t| DIRS.map(|d| Some((t, d))))).collect();
    for (room, id) in [(FIVE, 6), ("9_26e_0", 0x15)] {
        let mut lab = Lab::new(room, MIDDLE, (3, false, false), |t| t == id);
        let (seen, wrong) = run_maps(&mut lab, &turns, 5, &mut String::new());
        assert_eq!(wrong, 0, "{room}: of {seen} offsets, 15 frames each");
    }
}

#[test]
#[ignore]
fn full_s1_maps() {
    let turns: Vec<Option<(u32, u8)>> =
        std::iter::once(None).chain((1..=14).flat_map(|t| DIRS.map(|d| Some((t, d))))).collect();
    let mut table = String::from(MAP_HEADER);
    let mut lab = Lab::new(FIVE, MIDDLE, (3, false, false), goriya);
    let (seen, wrong) = run_maps(&mut lab, &turns, 1, &mut table);
    save("s1", &table);
    println!("S1: {seen} offsets, {wrong} of {} frames differ", seen * 15);
    let mut table = String::from(MAP_HEADER);
    let mut lab = Lab::new("9_26e_0", MIDDLE, (3, false, false), |t| t == 0x15);
    let (seen, wrong) = run_maps(&mut lab, &[None], 1, &mut table);
    save("s1-gel", &table);
    println!("S1, Gels: {seen} offsets, {wrong} of {} frames differ", seen * 15);
}

/// Patra's children orbit her and can't be held: Link is put on a net of places round them instead, and each frame's
/// hit on each child is what the box says of where that child stands.
#[test]
fn patras_children_are_half_as_wide() {
    let mut core = common::to_play("9_61e_0", false).unwrap();
    // Until the last child is out none is tested (asm:Patra_UpdateChild_State1Orbit).
    for _ in 0..1500 {
        if core.ram()[LINK_STATE + 1] != 0 {
            break;
        }
        poke(&mut core, HEARTS, 0xFF);
        core.run_frame(0, false);
    }
    let mut lab = Lab::from(core, MIDDLE, (3, false, false), |id| matches!(id, 0x25 | 0x26));
    assert_eq!(lab.slots.len(), 8, "eight children");
    let (mut hits, mut wrong, mut lags) = (0, 0, 0);
    for facing in DIRS {
        for x in (0x30..0xC8).step_by(8) {
            for y in (0x5D..0xB8).step_by(8) {
                lab.core.restore(&lab.base);
                for (addr, value) in [(X, x), (Y, y), (DIR, facing), (GRID, 0)] {
                    poke(&mut lab.core, addr, value);
                }
                let mut rod = (0, 0);
                let mut f = 0;
                while f < 15 {
                    for &s in &lab.slots {
                        poke(&mut lab.core, HP + s, HEALTHY << 4);
                        poke(&mut lab.core, FLASH + s, 0);
                        // A shove would hold the child still.
                        poke(&mut lab.core, SHOVE_DIR + s, 0);
                        poke(&mut lab.core, SHOVE_DISTANCE + s, 0);
                    }
                    poke(&mut lab.core, SHOT, 0x81);
                    let before = *lab.core.ram();
                    lab.core.run_frame(if f == 0 { A | B } else { 0 }, false);
                    let r = *lab.core.ram();
                    // Nine bodies and two weapons cost lag frames: nothing moved, and the swing's clock stood still.
                    if r[FRAME_COUNTER] == before[FRAME_COUNTER] {
                        lags += 1;
                        continue;
                    }
                    if f < 14 {
                        rod = wand::rod_at(r[X], r[Y], r[DIR], f).unwrap();
                    }
                    for &s in &lab.slots {
                        let touches = wand::rod_touches(rod.0, rod.1, r[DIR], wand::middle(r[X + s], r[Y + s], r[ATTR + s]));
                        let want = if !touches { 0 } else if (4..=11).contains(&f) { 6 } else { 2 };
                        hits += usize::from(want > 0);
                        wrong += usize::from(landed(&before, &r, s) != want);
                    }
                    f += 1;
                }
            }
        }
    }
    println!("Patra's children: {hits} hits, {wrong} frames differ, {lags} lag frames");
    assert!(hits > 500);
    assert_eq!(wrong, 0);
}

// ---------------------------------------------------------------------------------------------------------------
// S4 to S7: health, the flash, near and far, a shot already out.

/// S4: every health against every sword, clean and spoiled.
#[test]
fn health_caps_the_damage() {
    let mut table = String::from("sword\tplace\thealth\tmove\tdamage\tas_arithmetic\n");
    let mut wrong = 0;
    for grade in 1..=3 {
        let mut lab = Lab::new(FIVE, MIDDLE, (grade, false, false), goriya);
        for (place, dir, off) in [("clean", RIGHT, (16, 0)), ("spoiled", LEFT, (-14, -8))] {
            for hp in 0..=10 {
                for with in [A, B, A | B] {
                    let mv = Move { with, split: false, dir };
                    let (hits, same) = check(&mut lab, mv, &[at_offset(MIDDLE, off, hp)], 40, None, "S4");
                    wrong += usize::from(!same);
                    let d = total(&hits, 1)[0];
                    assert!(d <= hp.max(1), "damage over the health it had");
                    writeln!(table, "{grade}\t{place}\t{hp}\t{}\t{d}\t{same}", mv.name()).unwrap();
                }
            }
        }
    }
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s4", &table);
    }
    assert_eq!(wrong, 0);
}

/// S5: a flash still running at the press.
#[test]
fn a_flash_left_over_decides_which_frame_counts() {
    let mut table = String::from("timer\tcounter\tplace\tmove\thits\tas_arithmetic\n");
    let mut wrong = 0;
    let mut lab = Lab::new(FIVE, MIDDLE, (3, false, false), goriya);
    for timer in 0..=16 {
        for odd in [false, true] {
            for dir in DIRS {
                for spoiled in [false, true] {
                    let mon = Mon { flash: timer, ..at_offset(MIDDLE, places(dir, spoiled)[0], HEALTHY) };
                    for with in [A, B, A | B] {
                        for split in [false, true] {
                            let mv = Move { with, split, dir: if split { opposite(dir) } else { dir } };
                            let (hits, same) = check(&mut lab, mv, &[mon], 40, Some(odd), "S5");
                            wrong += usize::from(!same);
                            let hits: Vec<(u32, u8)> = hits.iter().map(|h| (h.0, h.2)).collect();
                            let place = if spoiled { "spoiled" } else { "clean" };
                            writeln!(table, "{timer}\t{}\t{place}\t{}\t{hits:?}\t{same}", u8::from(odd), mv.name()).unwrap();
                        }
                    }
                }
            }
        }
    }
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s5", &table);
    }
    assert_eq!(wrong, 0);
}

/// S6: one monster ahead at each distance, with and without one near, each sword; hearts full, half a heart short and
/// just full enough for a beam.
#[test]
fn near_and_far() {
    let mut table = String::from("sword\thearts\tnear\tdistance\tmove\tdamage\teach\tas_arithmetic\n");
    let mut wrong = 0;
    for (dir, at) in [(RIGHT, (0x30, 0x8D)), (LEFT, (0xC0, 0x8D)), (UP, (0x78, 0xBD)), (DOWN, (0x78, 0x5D))] {
        for grade in 1..=3 {
            for hearts in ["short", "enough", "full"] {
                let mut lab = Lab::new(FIVE, at, (grade, hearts != "short", false), goriya);
                if hearts == "enough" {
                    poke(&mut lab.core, PARTIAL, 0x80);
                    lab.base = lab.core.snapshot();
                }
                for near in [false, true] {
                    for distance in (16..=if matches!(dir, LEFT | RIGHT) { 112 } else { 80 }).step_by(16) {
                        let ahead = |n: i32| match dir {
                            RIGHT => (n, 0),
                            LEFT => (-n, 0),
                            DOWN => (0, n),
                            _ => (0, -n),
                        };
                        let mut mons = vec![at_offset(at, ahead(distance), HEALTHY)];
                        if near {
                            mons.push(at_offset(at, ahead(20), HEALTHY));
                        }
                        for with in [A, B, A | B] {
                            let mv = Move { with, split: false, dir };
                            let (hits, same) = check(&mut lab, mv, &mons, 90, None, "S6");
                            wrong += usize::from(!same);
                            let each = total(&hits, mons.len());
                            let sum: u8 = each.iter().sum();
                            writeln!(table, "{grade}\t{hearts}\t{near}\t{distance}\t{}\t{sum}\t{each:?}\t{same}", mv.name()).unwrap();
                        }
                    }
                }
            }
        }
    }
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s6", &table);
    }
    assert_eq!(wrong, 0);
}

/// S7: a second swing `gap` frames after a first whose shot is still out: a wand swing's frame 12 puts the magic shot in
/// a beam's place, never in a magic shot's; the sword makes no beam while either is out.
#[test]
fn a_shot_already_out() {
    let at = (0x30, 0x8D);
    let mut lab = Lab::new(FIVE, at, (3, true, false), goriya);
    let mut table = String::from("first\tsecond\tgap\tout_before\tafter\n");
    for first in [A, B] {
        for second in [A, B, A | B] {
            for gap in [16u32, 20, 24, 32, 40, 52, 64] {
                lab.start(&[], None);
                let mut states = Vec::new();
                for f in 0..gap + 16 {
                    lab.park(0);
                    let b = if f == 0 { first | pad(RIGHT) } else if f == gap { second } else { 0 };
                    lab.core.run_frame(b, false);
                    states.push((lab.core.ram()[SHOT], lab.core.ram()[X + 0x0E]));
                }
                let made = (gap + 12) as usize;
                let ((before, x0), (after, x1)) = (states[made - 1], states[made]);
                writeln!(table, "{first}\t{second}\t{gap}\t{before:02x}\t{after:02x}").unwrap();
                let name = format!("{first} then {second} {gap} on: {before:02x} at {x0:02x}, {after:02x} at {x1:02x}");
                // One that meets the bound on this very frame is gone before the rod's turn comes, not the sword's.
                let before = if x0 >= 0xDC && before == 0x80 && second & B != 0 { 0 } else { before };
                let new = x1 == at.0 + if second & B != 0 { 16 } else { 19 };
                match (second & B != 0, before) {
                    (_, 0) => assert!(new, "{name}: an empty slot takes a shot"),
                    (true, 0x80) => assert!(!new || after == 0, "{name}: one magic shot at a time"),
                    (true, _) => assert!(new && after == 0x80, "{name}: the magic shot takes the beam's place"),
                    (false, _) => assert!(!new, "{name}: no beam while a shot is out"),
                }
            }
        }
    }
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s7", &table);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// S8: the book's fire and the sword that follows it.

/// One fight of 112 frames against a monster that comes from `from` pixels away along Link's row, `quarter` quarter
/// pixels a frame, and stops 16 away: `first` on frame 0, then the sword every 16 frames. Its health is kept up. The
/// damage by the first swing and its shot, by the fire, by the fire while the blade could have reached it, and by the
/// sword after.
fn lock_out(lab: &mut Lab, dir: u8, first: u8, (from, quarter): (i32, i32)) -> [u32; 4] {
    lab.start(&[at_offset(lab.at, (0, -60), HEALTHY)], None);
    let s = lab.slots[0];
    let (mut own, mut fire, mut near, mut after) = (0, 0, 0, 0);
    for f in 0..112i32 {
        let away = (from - quarter * f / 4).max(16);
        let mon = at_offset(lab.at, (if dir == RIGHT { away } else { -away }, 0), HEALTHY);
        lab.hold(&[mon]);
        poke(&mut lab.core, HP + s, HEALTHY << 4);
        let buttons = if f == 0 { first | pad(dir) } else if f % 16 == 0 { A } else { 0 };
        let before = *lab.core.ram();
        lab.core.run_frame(buttons, false);
        let r = *lab.core.ram();
        let d = u32::from(landed(&before, &r, s));
        // By what each does here: a burn 1, the shot 2, a later swing's blade 4.
        match d {
            1 => {
                fire += 1;
                let (x, y) = wand::rod_at(r[X], r[Y], dir, 4).unwrap();
                near += u32::from(wand::rod_touches(x, y, dir, wand::middle(mon.x, mon.y, 0)));
            }
            4 if f >= 16 => after += d,
            _ => own += d,
        }
    }
    [own, fire, near, after]
}

/// What the fire costs the sword (docs/wand-swing-study.md 5.4): a monster walking up to Link through the fire his shot
/// lit is burned as its flash ends, which flashes it again, so the swings that follow find it untouchable.
#[test]
fn the_fire_locks_the_monster_out_of_the_sword() {
    let mut table = String::from("dir\tfrom\tquarter_px\tfirst\tbook\town\tfire\tfire_in_reach\tsword_after\ttotal\n");
    for dir in [LEFT, RIGHT] {
        for quarter in [1, 2, 4] {
            for from in (16..=88).step_by(8) {
                for (first, name) in [(A, "SWORD"), (A | B, "WAND+SWORD")] {
                    for book in [false, true] {
                        let mut lab = Lab::new(FIVE, MIDDLE, (3, false, book), goriya);
                        let [own, fire, near, after] = lock_out(&mut lab, dir, first, (from, quarter));
                        assert!(book || fire == 0, "no book, no fire");
                        let sum = own + fire + after;
                        writeln!(table, "{}\t{from}\t{quarter}\t{name}\t{book}\t{own}\t{fire}\t{near}\t{after}\t{sum}", dir_name(dir)).unwrap();
                    }
                }
            }
        }
    }
    println!("{table}");
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s8-lockout", &table);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// S9: a live bomb.

/// A bomb laid with a monster on it, then a swing at the monster `gap` frames later: what the swing does and what the
/// blast still does. A swing that flashes the monster into the blast's first frames costs the blast its hit.
#[test]
fn a_swing_at_a_bombs_target() {
    let mut table = String::from("gap\tmove\tswing\tblast\n");
    let mut lab = Lab::new(FIVE, MIDDLE, (3, false, false), goriya);
    for (addr, value) in [(SELECTED, 1), (0x658, 8)] {
        poke(&mut lab.core, addr, value);
    }
    lab.base = lab.core.snapshot();
    let s = lab.slots[0];
    let mon = at_offset(MIDDLE, (16, 0), HEALTHY);
    let mut whole = 0;
    for gap in std::iter::once(None).chain((14..=70).step_by(4).map(Some)) {
        for with in [A, B, A | B] {
            lab.start(&[mon], None);
            let (mut swing, mut blast) = (0u32, 0u32);
            for f in 0..100u32 {
                lab.hold(&[mon]);
                if f == 13 {
                    poke(&mut lab.core, SELECTED, wand::SLOT);
                }
                let b = if f == 0 { B | pad(RIGHT) } else if Some(f) == gap { with } else { 0 };
                let before = *lab.core.ram();
                lab.core.run_frame(b, false);
                let r = *lab.core.ram();
                let d = u32::from(landed(&before, &r, s));
                let bombed = [0xBC, 0xBD].iter().any(|&a| r[a] == 0x13);
                let weapon = r[SWORD] == 2 || r[ROD] != 0 || r[SHOT] != 0 || before[SHOT] != 0;
                if bombed && d >= 4 && !(weapon && d == 4 && r[SWORD] == 2) { blast += d } else { swing += d }
            }
            if gap.is_none() {
                whole = blast;
                assert_eq!((swing, blast), (0, 4), "the blast alone does 4");
            }
            let name = match with {
                A => "SWORD",
                B => "WAND",
                _ => "WAND+SWORD",
            };
            writeln!(table, "{}\t{name}\t{swing}\t{blast}", gap.map_or("none".to_owned(), |g| g.to_string())).unwrap();
        }
    }
    assert_eq!(whole, 4);
    println!("{table}");
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s9", &table);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// S10 to S16: where and how Link stands.

/// S10: Link off the grid, walked there: the boxes follow him by the pixel, and a press across his way does not turn him.
#[test]
fn off_the_grid() {
    let mut lab = Lab::new(FIVE, MIDDLE, (3, false, false), goriya);
    let home = lab.base.clone();
    let (mut runs, mut wrong, mut refused) = (0, 0, 0);
    let mut offsets = std::collections::BTreeSet::new();
    for walk in DIRS {
        for steps in 1..=11 {
            lab.core.restore(&home);
            lab.park(0);
            for _ in 0..steps {
                lab.core.run_frame(pad(walk), false);
            }
            lab.core.run_frame(0, false);
            let r = *lab.core.ram();
            if (r[X], r[Y]) == MIDDLE {
                continue;
            }
            offsets.insert((walk, r[GRID]));
            (lab.at, lab.base) = ((r[X], r[Y]), lab.core.snapshot());
            for mv in Move::all() {
                let press = mv.press_dir();
                let across = r[GRID] != 0 && (press & (UP | DOWN) != 0) != (r[DIR] & (UP | DOWN) != 0);
                if across {
                    refused += 1;
                    continue;
                }
                let mons: Vec<Mon> = [(16, 0), (-14, -8), (0, -16), (0, 16), (3, -22)]
                    .iter()
                    .map(|&o| at_offset(lab.at, o, HEALTHY))
                    .collect();
                let (_, same) = check(&mut lab, mv, &mons, 60, None, "S10");
                runs += 1;
                wrong += usize::from(!same);
            }
        }
        lab.at = MIDDLE;
        lab.base = home.clone();
    }
    println!("S10: {runs} runs at {} grid offsets, {wrong} differ, {refused} pressed across the grid line", offsets.len());
    assert!(runs > 100);
    assert_eq!(wrong, 0);
}

/// S11: along each wall, every pixel of the last 24 and each facing: A and B are read where the border bands let them
/// through (`attack::button_survives`), and the magic shot is made unless it would start past the screen's edge.
#[test]
fn at_the_walls() {
    let mut lab = Lab::new("2_7ds_0", MIDDLE, (3, false, true), |_| false);
    let mut table = String::from("wall\tpixel\tfacing\tA\tB\tshot\tfire_from_link\n");
    let (mut b_only_lost, mut both_lost) = (0, 0);
    for wall in DIRS {
        for p in 0..24u8 {
            let at = match wall {
                UP => (0x40, 0x5D + p),
                DOWN => (0x40, 0xBD - p),
                LEFT => (0x20 + p, 0x6D),
                _ => (0xD0 - p, 0x6D),
            };
            for facing in DIRS {
                lab.start(&[], None);
                // Off his grid point the offset says so, else the game snaps him back onto it.
                let off = (at.0 % 8 != 0 || at.1 % 8 != 5) as u8;
                for (addr, value) in [(X, at.0), (Y, at.1), (DIR, facing), (GRID, off)] {
                    poke(&mut lab.core, addr, value);
                }
                let level = lab.core.ram()[0x10];
                let (mut started, mut shot, mut fire) = ((false, false), false, None);
                for f in 0..70 {
                    lab.core.run_frame(if f == 0 { A | B } else { 0 }, false);
                    let r = lab.core.ram();
                    if f == 0 {
                        started = (r[SWORD] == 1, r[ROD] == wand::ROD_FIRST);
                    }
                    shot |= f == 12 && (r[SHOT] == wand::SHOT_STATE || r[0xBC] == wand::FIRE_STATE);
                    if fire.is_none() && r[0xBC] == wand::FIRE_STATE {
                        fire = Some((i32::from(r[X + 0x10]) - i32::from(at.0), i32::from(r[Y + 0x10]) - i32::from(at.1)));
                    }
                }
                let survives = |b| zelda::attack::button_survives(level, facing, at.0, at.1, b);
                let name = format!("{} wall, {p} in, facing {}", dir_name(wall), dir_name(facing));
                assert_eq!(started, (survives(false), survives(true)), "{name}: A and B read");
                let made = wand::shot_start(at.0, at.1, facing, 0).is_some();
                assert!(!started.1 || shot == made, "{name}: the shot {shot}, expected {made}");
                b_only_lost += usize::from(started.0 && !started.1);
                both_lost += usize::from(!started.0);
                writeln!(table, "{}\t{p}\t{}\t{}\t{}\t{shot}\t{fire:?}", dir_name(wall), dir_name(facing), started.0, started.1).unwrap();
            }
        }
    }
    println!("S11: of 384 places and facings, B alone lost at {b_only_lost}, both at {both_lost}");
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s11", &table);
    }
}

/// S11 to S13: from places all over the game (doorways, walls, ladders, caves, cellars: every state's entry and a walk
/// on from it), the rod with the sword, plain and split, moves Link and holds his state exactly as the sword alone.
fn run_places(every: usize) -> (usize, usize, usize, usize) {
    let (mut pairs, mut wrong, mut moved, mut lags, mut refused) = (0, 0, 0, 0, 0);
    let names: Vec<String> = common::named_states().into_iter().filter(|n| n.ends_with("_0") && !n.starts_with("d3")).collect();
    for (n, name) in names.iter().enumerate().step_by(every) {
        let mut core = common::open_core().unwrap();
        core.restore(&common::load_named_state(name));
        for _ in 0..400 {
            if matches!(core.ram()[0x12], 5 | 9 | 0x0B) && core.ram()[LINK_STATE] == 0 {
                break;
            }
            core.run_frame(0, false);
        }
        for (addr, value) in [(INV_SWORD, 3), (usize::from(wand::INV_ROD), 1), (SELECTED, wand::SLOT), (CLOCK, 1), (0x663, 1)] {
            poke(&mut core, addr, value);
        }
        for leg in 0..8usize {
            for _ in 0..6 + 5 * (leg + n) % 17 {
                core.run_frame(pad(DIRS[(n + leg * (1 + n % 3)) % 4]), false);
            }
            core.run_frame(0, false);
            let r = *core.ram();
            if !matches!(r[0x12], 5 | 9 | 0x0B) || r[LINK_STATE] != 0 || r[SWORD] != 0 || r[ROD] != 0 {
                continue;
            }
            let base = core.snapshot();
            for dir in DIRS {
                for split in [false, true] {
                    let mut play = |with: u8| {
                        core.restore(&base);
                        let mut path = Vec::new();
                        for f in 0..16u32 {
                            let press = if split { opposite(dir) } else { dir };
                            let b = if f == 0 { with | pad(press) } else if split && f == 8 { pad(dir) } else { 0 };
                            core.run_frame(b, false);
                            let r = core.ram();
                            path.push((r[X], r[Y], r[DIR], r[LINK_STATE], r[0x12], r[0xEB]));
                            if f == 0 && ((with & A != 0 && r[SWORD] != 1) || (with & B != 0 && r[ROD] != wand::ROD_FIRST)) {
                                return None;
                            }
                        }
                        Some(path)
                    };
                    let (sword, both, rod) = (play(A), play(A | B), play(B));
                    refused += usize::from(sword.is_some() && rod.is_none());
                    let (Some(sword), Some(both), Some(rod)) = (sword, both, rod) else { continue };
                    pairs += 1;
                    moved += usize::from((sword[12].0, sword[12].1) != (r[X], r[Y]));
                    // In a busy room the second weapon's sprites can cost a lag frame: the same steps, one of them twice.
                    let lagged = |other: &[_]| {
                        let i = (0..16).find(|&i| sword[i] != other[i]);
                        i.is_some_and(|i| i > 0 && other[i] == other[i - 1] && other[i + 1..] == sword[i..15])
                    };
                    lags += usize::from(lagged(&both) || lagged(&rod));
                    if (sword != both && !lagged(&both)) || (sword != rod && !lagged(&rod)) {
                        wrong += 1;
                        println!("{name} leg {leg}, {} split {split}: the sword {sword:?}, both {both:?}, the rod {rod:?}", dir_name(dir));
                    }
                    let shield_down = sword.iter().filter(|p| p.3 >= 0x10).count();
                    if shield_down > 13 {
                        println!("{name} leg {leg}: the shield down {shield_down} frames");
                        wrong += 1;
                    }
                }
            }
            core.restore(&base);
        }
    }
    println!("{refused} places and ways where A is read and B is not");
    (pairs, wrong, moved, lags)
}

#[test]
fn the_rod_moves_link_no_more_than_the_sword() {
    let (pairs, wrong, moved, lags) = run_places(9);
    println!("{pairs} swings, {moved} with Link moved in them, {lags} a lag frame longer, {wrong} differ");
    assert!(pairs > 100);
    assert_eq!(wrong, 0);
}

#[test]
#[ignore]
fn full_s12_places() {
    let (pairs, wrong, moved, lags) = run_places(1);
    save("s12", &format!("swings\tlink_moved\tlag_frame\tdiffer\n{pairs}\t{moved}\t{lags}\t{wrong}\n"));
    println!("S12: {pairs} swings, {moved} with Link moved in them, {lags} a lag frame longer, {wrong} differ");
}

/// S14 and S15c: A and B with another item on B start the sword and that item; an arrow in slot `$12` keeps the rod in;
/// a Bubble's block keeps the sword in and not the rod.
#[test]
fn what_starts_on_a_and_b() {
    let mut lab = Lab::new(FIVE, MIDDLE, (3, false, false), goriya);
    let mut press = |writes: &[(usize, u8)], with: u8| {
        lab.start(&[], None);
        for &(addr, value) in writes {
            poke(&mut lab.core, addr, value);
        }
        lab.core.run_frame(with, false);
        let r = lab.core.ram();
        (r[SWORD], r[ROD], r[0xBC])
    };
    assert_eq!(press(&[], A | B), (1, 0x31, 0));
    assert_eq!(press(&[(SELECTED, 1), (0x658, 4)], A | B), (1, 0, 0x12), "a bomb on B: the sword and the bomb");
    let arrow = press(&[(ROD, 0x10), (X + 0x12, 0x80), (Y + 0x12, 0x8D), (DIR + 0x12, UP)], A | B);
    assert!(arrow.0 == 1 && arrow.1 < 0x30, "an arrow out: the sword alone, {arrow:02x?}");
    for block in [0x4C, 0x52E] {
        assert_eq!(press(&[(block, 0x10)], A), (0, 0, 0), "blocked: no sword");
        assert_eq!(press(&[(block, 0x10)], B), (0, 0x31, 0), "blocked: the rod all the same");
        assert_eq!(press(&[(block, 0x10)], A | B), (0, 0x31, 0), "blocked: the rod alone");
    }
}

/// S15: a Like-Like holding Link (caught in play): his swings start, he can't turn, and it is hit by the boxes at every
/// offset it is held at: clean at his own place facing left or right, spoiled facing up or down.
#[test]
fn held_by_a_like_like() {
    let mut core = common::to_play("9_51s_0", false).unwrap();
    let mut held = false;
    for f in 0..3000 {
        core.run_frame(if f < 60 { pad(UP) } else { 0 }, false);
        poke(&mut core, HEARTS, 0xFF);
        if core.ram()[0x512] != 0 {
            held = true;
            break;
        }
    }
    assert!(held, "caught");
    for _ in 0..4 {
        core.run_frame(0, false);
    }
    let r = *core.ram();
    let captor = (1..0xC).find(|&s| r[TYPE + s] == 0x17 && (r[X + s], r[Y + s]) == (r[X], r[Y])).expect("its slot");
    let at = (r[X], r[Y]);
    let mut lab = Lab { base: core.snapshot(), core, slots: vec![captor], at, grade: 3, full: false, hurt: Vec::new() };
    for (addr, value) in [(INV_SWORD, 3), (usize::from(wand::INV_ROD), 1), (SELECTED, wand::SLOT), (HEARTS, 0xFE), (PARTIAL, 0x7F), (GRID, 0)] {
        poke(&mut lab.core, addr, value);
    }
    lab.base = lab.core.snapshot();
    let mut table = String::from("facing\tdx\tdy\tmove\tdamage\n");
    let (mut runs, mut turned, mut wrong) = (0, 0, 0);
    for facing in DIRS {
        for dx in -8..=8 {
            for dy in -8..=8 {
                for with in [A, B, A | B] {
                    let mons = [at_offset(at, (dx, dy), HEALTHY)];
                    let mv = Move { with, split: false, dir: facing };
                    lab.start(&mons, None);
                    poke(&mut lab.core, DIR, facing);
                    let want: Vec<Hit> = lab.arith(mv, &mons, 12).into_iter().filter(|h| h.0 < 12).collect();
                    let mut hits = Vec::new();
                    for f in 0..12 {
                        lab.hold(&mons);
                        let before = *lab.core.ram();
                        let b = if f == 0 { with } else if f == 2 { pad(opposite(facing)) } else { 0 };
                        lab.core.run_frame(b, false);
                        lab.landed(&before, 1, f, &mut hits);
                        turned += usize::from(lab.core.ram()[DIR] != facing);
                    }
                    runs += 1;
                    if hits != want {
                        wrong += 1;
                        if wrong < 10 {
                            println!("({dx}, {dy}) {}: got {hits:?}, the arithmetic {want:?}", mv.name());
                        }
                    }
                    writeln!(table, "{}\t{dx}\t{dy}\t{}\t{}", dir_name(facing), mv.name(), total(&hits, 1)[0]).unwrap();
                }
            }
        }
    }
    println!("S15: {runs} runs, {wrong} differ, Link turned on {turned} frames");
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s15", &table);
    }
    assert_eq!((turned, wrong), (0, 0));
}

/// S15b: knocked back, a swing starts and a turn does not land.
#[test]
fn knocked_back() {
    let mut lab = Lab::new(FIVE, MIDDLE, (3, false, false), goriya);
    for shove in DIRS {
        for wait in 0..6 {
            for with in [A, B, A | B] {
                lab.start(&[], None);
                for (addr, value) in [(DIR, UP), (SHOVE_DIR, shove | 0x80), (SHOVE_DISTANCE, 0x20)] {
                    poke(&mut lab.core, addr, value);
                }
                for _ in 0..wait {
                    lab.core.run_frame(0, false);
                }
                if lab.core.ram()[SHOVE_DIR] == 0 {
                    continue;
                }
                lab.core.run_frame(with | pad(DOWN), false);
                let r = lab.core.ram();
                assert_eq!((r[SWORD] == 1, r[ROD] == 0x31), (with & A != 0, with & B != 0), "a swing starts in a shove");
                assert!(r[DIR] == UP || r[SHOVE_DIR] == 0, "no turn in a shove: {:02x}", r[DIR]);
            }
        }
    }
}

/// S16: a rupee on the floor at every fourth pixel round Link: the sword, the rod and both take it on the same frame.
#[test]
fn both_weapons_pick_up_alike() {
    let mut lab = Lab::new(FIVE, MIDDLE, (3, false, false), goriya);
    let s = lab.slots[4];
    let (mut taken, mut by_weapon) = (0, 0);
    for facing in DIRS {
        for dx in (-40..=40).step_by(4) {
            for dy in (-40..=40).step_by(4) {
                let mut play = |with: u8| {
                    lab.start(&[], None);
                    let m = at_offset(MIDDLE, (dx, dy), 0);
                    for (addr, value) in [(TYPE, 0x60), (LINK_STATE, 0x18), (FRACTION, 0x80), (META, 0), (0x492, 0), (X, m.x), (Y, m.y), (ATTR, 0x81)] {
                        poke(&mut lab.core, addr + s, value);
                    }
                    (0..16u32).find(|&f| {
                        lab.core.run_frame(if f == 0 { with | pad(facing) } else { 0 }, false);
                        lab.core.ram()[TYPE + s] == 0
                    })
                };
                let (none, sword, rod, both) = (play(0), play(A), play(B), play(A | B));
                assert_eq!((sword, sword), (rod, both), "({dx}, {dy}) facing {}", dir_name(facing));
                taken += usize::from(sword.is_some());
                by_weapon += usize::from(sword.is_some() && none.is_none());
            }
        }
    }
    println!("S16: {taken} places taken from, {by_weapon} by the weapon alone");
    assert!(by_weapon > 0);
}

// ---------------------------------------------------------------------------------------------------------------
// S17: the kill counters.

/// A two-weapon kill counts twice where the blade leaves 2 or less: the streak passes 10 or 16 a kill early. The
/// counters and the drop at each streak.
#[test]
fn a_two_weapon_kill_counts_twice() {
    let mut table = String::from("streak\thealth\tmove\tkills\thelp\tdrop\n");
    let mut lab = Lab::new(FIVE, MIDDLE, (3, false, false), goriya);
    let s = lab.slots[0];
    for streak in [0u8, 8, 9, 14, 15] {
        for hp in 1..=6u8 {
            for with in [A, B, A | B] {
                let mon = at_offset(MIDDLE, (16, 0), hp);
                lab.start(&[mon], None);
                for (addr, value) in [(WORLD_KILLS, streak), (HELP_KILLS, streak.min(10)), (0x51, 0)] {
                    poke(&mut lab.core, addr, value);
                }
                let mut kills = (0, 0);
                for f in 0..40 {
                    if f < 5 {
                        lab.hold(&[mon]);
                    }
                    lab.core.run_frame(if f == 0 { with | pad(RIGHT) } else { 0 }, false);
                    if f == 5 {
                        let r = lab.core.ram();
                        kills = (r[WORLD_KILLS] - streak, r[HELP_KILLS] - streak.min(10));
                    }
                }
                let r = lab.core.ram();
                let drop = if r[TYPE + s] == 0x60 { format!("{:02x}", r[LINK_STATE + s]) } else { "-".into() };
                let twice = with == A | B && (hp <= 2 || hp == 4);
                let killed = u8::from(match with { A => hp <= 4, B => hp <= 2, _ => true });
                let want = if twice { 2 } else { killed };
                assert_eq!(kills.0, want, "streak {streak}, health {hp}, {with}");
                assert_eq!(kills.1, want.min(10 - streak.min(10)), "the help count, streak {streak}, health {hp}, {with}");
                writeln!(table, "{streak}\t{hp}\t{with}\t{}\t{}\t{drop}", kills.0, kills.1).unwrap();
            }
        }
    }
    println!("{table}");
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s17", &table);
    }
}

/// A cut-off head of Gleeok's flies on, can't die and never flashes, so once its health is gone every frame a stab
/// overlaps it counts a kill: the kills of one swing of each kind, a real cut head held ahead of Link.
#[test]
fn gleeoks_cut_head_counts_a_kill_a_frame() {
    let mut core = common::to_play("8_3cs_0", false).unwrap();
    for _ in 0..200 {
        core.run_frame(0, false);
    }
    let kit = [(INV_SWORD, 3), (usize::from(wand::INV_ROD), 1), (SELECTED, wand::SLOT), (HEARTS, 0xFE), (PARTIAL, 0x7F), (GRID, 0), (DIR, UP), (X, 0x78), (Y, 0x85), (HP + 5, 0x10)];
    for (addr, value) in kit {
        poke(&mut core, addr, value);
    }
    let mut cut = None;
    for f in 0..200 {
        poke(&mut core, FLASH, 0x18);
        core.run_frame(if f % 20 == 0 { A } else { 0 }, false);
        cut = (7..=10).find(|&s| core.ram()[TYPE + s] == 0x46);
        if cut.is_some() && f % 20 == 19 {
            break;
        }
    }
    let s = cut.expect("a head cut off");
    let base = core.snapshot();
    let mut table = String::from("place\tmove\tkills\n");
    let mut kills = Vec::new();
    for (place, dir, off) in [("ahead", RIGHT, (16, 0)), ("ahead", UP, (0, -16)), ("above", RIGHT, (0, -16))] {
        for with in [A, B, A | B] {
            core.restore(&base);
            for (addr, value) in [(WORLD_KILLS, 0), (HELP_KILLS, 0), (HP + s, 0), (X, 0x40), (Y, 0x9D), (GRID, 0), (SHOVE_DIR, 0)] {
                poke(&mut core, addr, value);
            }
            let m = at_offset((0x40, 0x9D), off, 0);
            for f in 0..16 {
                for (addr, value) in [(FLASH, 0x18), (X + s, m.x), (Y + s, m.y)] {
                    poke(&mut core, addr, value);
                }
                core.run_frame(if f == 0 { with | pad(dir) } else { 0 }, false);
            }
            kills.push(core.ram()[WORLD_KILLS]);
            writeln!(table, "{place} {}\t{with}\t{}", dir_name(dir), core.ram()[WORLD_KILLS]).unwrap();
        }
    }
    println!("{table}");
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s17-gleeok", &table);
    }
    assert!(kills[1] > kills[0], "{kills:?}");
}

// ---------------------------------------------------------------------------------------------------------------
// S18: the monster types.

/// The monsters that can be held in place, with a state each (`wand_damage.rs`'s rooms and the route's others).
const TYPES: [(&str, u8); 28] = [
    ("0_05e_0", 0x01), ("0_06e_0", 0x02), ("0_73n_0", 0x03), ("0_6dn_0", 0x04), ("7_18s_0", 0x05), ("1_23s_0", 0x06),
    ("0_38s_0", 0x08), ("3_59s_0", 0x0B), ("5_05e_0", 0x0C), ("0_0ce_0", 0x0E), ("0_34s_0", 0x0F),
    ("4_20s_0", 0x12), ("3_4cs_0", 0x13), ("1_43s_0", 0x15), ("5_25e_0", 0x16), ("4_32w_0", 0x17),
    ("0_28s_0", 0x1A), ("3_5ae_0", 0x1B), ("6_29w_0", 0x23), ("6_28s_0", 0x24), ("7_0dw_0", 0x27), ("5_27s_0", 0x30),
    ("7_0cs_0", 0x31), ("6_1cs_0", 0x34), ("1_35s_0", 0x3D), ("7_1cw_0", 0x38), ("7_49s_0", 0x2B), ("9_32s_0", 0x3F),
];

/// Every type against the blade, the rod and both, from each side of it, at the health it has: the arithmetic with
/// what `wand::hurts_now` says of the rod and the shot, and the mask and the parry of the blade.
#[test]
fn every_type_that_can_be_held() {
    let mut table = String::from("type\tstate\thealth\tfrom\tfacing\tplace\tmove\tdamage\tkilled\tas_arithmetic\n");
    let (mut runs, mut wrong, mut missing) = (0, 0, Vec::new());
    let map = std::sync::Arc::new(zelda::GameMap::builtin());
    for (state, id) in TYPES {
        if !common::repo().join(format!("triforce/states/{state}.state")).exists() {
            missing.push((state, id));
            continue;
        }
        let Some(mut core) = common::to_play(state, false) else {
            missing.push((state, id));
            continue;
        };
        let view = |core: &ZCore| {
            let mut image = [0u8; zelda::tables::RAM_SIZE];
            image[..0x800].copy_from_slice(core.ram());
            zelda::game::GameView::new(&image, 0, false, map.clone())
        };
        let mut slot = None;
        for f in 0..900 {
            slot = view(&core).enemies.iter().find(|e| e.id == id && e.is_active() && !e.is_dying()).map(|e| usize::from(e.index));
            // Bubbles, traps and fires are no enemies of the view.
            slot = slot.or_else(|| (1..0xC).find(|&s| f > 60 && core.ram()[TYPE + s] == id && core.ram()[META + s] == 0 && matches!(id, 0x2B | 0x38 | 0x3F | 0x4A)));
            if slot.is_some() && f > 20 {
                break;
            }
            poke(&mut core, HEARTS, 0xFF);
            core.run_frame(0, false);
        }
        let Some(slot) = slot else {
            missing.push((state, id));
            continue;
        };
        let mut lab = Lab::from(core, MIDDLE, (3, false, false), |_| true);
        lab.slots.retain(|&s| s != slot);
        lab.slots.insert(0, slot);
        let hp = lab.core.ram()[HP + slot] >> 4;
        for from in DIRS {
            for spoiled in [false, true] {
                for mdir in if matches!(id, 0x0B | 0x0C) { DIRS.to_vec() } else { vec![DOWN] } {
                    for with in [A, B, A | B] {
                        let mon = at_offset(MIDDLE, places(from, spoiled)[0], hp);
                        let mv = Move { with, split: false, dir: from };
                        lab.start(&[mon], None);
                        poke(&mut lab.core, DIR + slot, mdir);
                        let v = view(&lab.core);
                        let way = zelda::Direction::from_value(from).unwrap();
                        let e = v.enemy_by_index(slot as u8).cloned();
                        let part = |p| e.as_ref().is_some_and(|e| wand::hurts_now(&v, e, p, way));
                        // The blade is the rod's damage type, tested by every monster but those no weapon touches.
                        let blade = part(wand::Part::Swing) || matches!(id, 0x23 | 0x24);
                        // Under the clock a Peahat never lands, and flying it is not tested.
                        let tested = id != 0x1A;
                        lab.hurt = vec![[blade, part(wand::Part::Swing), part(wand::Part::Shot)].map(|h| h && tested)];
                        let want = lab.arith(mv, &[mon], 40);
                        let base = lab.core.snapshot();
                        let mut hits = Vec::new();
                        lab.core.restore(&base);
                        for f in 0..40 {
                            lab.hold(&[mon]);
                            if matches!(id, 0x0B | 0x0C) {
                                poke(&mut lab.core, DIR + slot, mdir);
                            }
                            let before = *lab.core.ram();
                            lab.core.run_frame(if f == 0 { with | pad(from) } else { 0 }, false);
                            lab.landed(&before, 1, f, &mut hits);
                        }
                        let same = hits == want;
                        runs += 1;
                        wrong += usize::from(!same);
                        let killed = lab.core.ram()[TYPE + slot] != id || lab.core.ram()[META + slot] != 0;
                        if !same && wrong < 60 {
                            println!("{id:02x} {state} health {hp}, {} {spoiled} mdir {mdir}: got {hits:?}, want {want:?}", mv.name());
                        }
                        writeln!(
                            table,
                            "{id:02x}\t{state}\t{hp}\t{}\t{}\t{}\t{}\t{}\t{killed}\t{same}",
                            dir_name(from), dir_name(mdir), if spoiled { "spoiled" } else { "clean" }, mv.name(), total(&hits, 1)[0]
                        )
                        .unwrap();
                    }
                }
            }
        }
    }
    println!("S18: {runs} runs, {wrong} differ; not found: {missing:02x?}");
    if std::env::var("WAND_STUDY_DIR").is_ok() {
        save("s18", &table);
    }
    assert_eq!((wrong, missing.len()), (0, 0));
}

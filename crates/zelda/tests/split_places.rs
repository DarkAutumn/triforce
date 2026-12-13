//! Where the split swing's turn does more than turn Link, against the real game (docs/split-swing-design.md 1.4 and
//! 2.3; the owner, Dec 13: "Are you sure no ladders and door is the right approach? Can't he double swing on a ladder
//! in the direction the ladder goes?"). A split ending facing d: A with opposite(d) on frame 0 (the frame the press is
//! read), then d tapped on swing frame t (one frame, as the executor presses it) or held from t through 12, for t = 5
//! (the early turn) and 11 (the last-moment turn). Each is set against the plain swing from the same spot (the same
//! press, no turn), whose frames the split's match until the turn: what the turn adds is what differs.
//!
//! The places: the laid ladder, along it and across it; the dungeon doors along each door's line from inside the
//! doorway to 24 pixels into the room and on the lines 8 pixels beside it, with an open door on each side, a locked
//! door, a shut shutter and a bombed hole; a cave and a cellar; the overworld's screen edges (and the wrap). Each test
//! prints its table (run with `--nocapture`): per spot and ending direction the plain swing and the four splits, with
//! [`effects`]' codes.
//!
//! The lab: a named state run into play, the wooden sword given, the hearts filled and the clock on (monsters frozen,
//! and parked every frame in the corner farthest from Link) by RAM writes; Link put on a grid point near the place
//! (test setup), then walked to each spot with the d-pad, so every spot is one the game made. Each record is the RAM
//! at the end of its frame.
#![cfg(feature = "zcore")]

mod common;

use zcore::{MachineState, ZCore};

// Controller bits.
const A: u8 = 0x01;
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
const MODE: usize = 0x12;
const DOORWAY_DIR: usize = 0x53;
const LADDER_SLOT: usize = 0x64;
const X: usize = 0x70;
const Y: usize = 0x84;
const DIR: usize = 0x98;
const LINK_STATE: usize = 0xAC;
const SWORD: usize = 0xB9;
const SHOVE_DIR: usize = 0xC0;
const SHOVE_DISTANCE: usize = 0xD3;
const ROOM: usize = 0xEB;
const OPENED_DOORS: usize = 0xEE;
const TYPE: usize = 0x34F;
const GRID: usize = 0x394;
const FRACTION: usize = 0x3A8;
const FLASH: usize = 0x4F0;
const SWORD_BLOCKED: usize = 0x4C;
const INV_SWORD: usize = 0x657;
const INV_LADDER: usize = 0x663;
const CLOCK: usize = 0x66C;
const KEYS: usize = 0x66E;
const HEARTS: usize = 0x66F;
const PARTIAL: usize = 0x670;
const MODE_CAVE: u8 = 0x0B;

/// The swing's frames: 0-14 (the sword's states 1-5); the turn is pressed through frame 12 at most.
const SWING: u32 = 15;

type Ram = [u8; 0x800];

fn pad(dir: u8) -> u8 {
    match dir {
        RIGHT => PAD_RIGHT,
        LEFT => PAD_LEFT,
        DOWN => PAD_DOWN,
        _ => PAD_UP,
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

fn name(dir: u8) -> &'static str {
    match dir {
        RIGHT => "E",
        LEFT => "W",
        DOWN => "S",
        _ => "N",
    }
}

fn vertical(dir: u8) -> bool {
    dir & (UP | DOWN) != 0
}

fn poke(core: &mut ZCore, addr: usize, value: u8) {
    core.poke(addr as u16, value);
}

/// `name` run to its first frame of play (mode 5, a cellar's 9 or a cave's `$B`) and on until Link can move (the
/// room's entry, a cave's walk in), then the wooden sword given, the hearts filled and the clock set (`clock`) by RAM
/// writes.
fn enter(name: &str, clock: bool) -> ZCore {
    let mut core = common::open_core().expect("ROM");
    core.restore(&common::load_named_state(name));
    let mut frames = 0;
    while !matches!(core.ram()[MODE], 5 | 9 | MODE_CAVE) {
        assert!(frames < 600, "{name}: no play");
        core.run_frame(0, false);
        frames += 1;
    }
    for _ in 0..240 {
        core.run_frame(0, false);
    }
    while core.ram()[LINK_STATE] != 0 {
        assert!(frames < 1200, "{name}: Link held");
        core.run_frame(0, false);
        frames += 1;
    }
    let hearts = core.ram()[HEARTS] >> 4;
    poke(&mut core, INV_SWORD, 1);
    poke(&mut core, HEARTS, (hearts << 4) | hearts);
    poke(&mut core, PARTIAL, 0xFF);
    poke(&mut core, CLOCK, u8::from(clock));
    poke(&mut core, SHOVE_DIR, 0);
    poke(&mut core, SHOVE_DISTANCE, 0);
    poke(&mut core, FLASH, 0);
    core
}

/// From `base`, Link put at `at` on a grid point facing `facing` (test setup), out of any doorway, the Bubbles' sword
/// block cleared; then one idle frame.
fn place(core: &mut ZCore, base: &MachineState, at: (u8, u8), facing: u8) -> MachineState {
    core.restore(base);
    poke(core, X, at.0);
    poke(core, Y, at.1);
    poke(core, DIR, facing);
    poke(core, GRID, 0);
    poke(core, DOORWAY_DIR, 0);
    poke(core, SWORD_BLOCKED, 0);
    run(core, 1, |_| 0);
    core.snapshot()
}

/// `frames` frames with `buttons(f)` on frame f: each frame's RAM. With the clock on the room's monsters are parked
/// every frame in the corner farthest from where Link starts (not the ladder, persons or tile objects).
fn run(core: &mut ZCore, frames: u32, buttons: impl Fn(u32) -> u8) -> Vec<Ram> {
    let (lx, ly) = (core.ram()[X], core.ram()[Y]);
    let corner = (if lx < 0x80 { 0xD0 } else { 0x20 }, if ly < 0x8D { 0xBD } else { 0x5D });
    let mut seen = Vec::new();
    for f in 0..frames {
        if core.ram()[CLOCK] != 0 {
            let ladder = usize::from(core.ram()[LADDER_SLOT]);
            for s in 1..=0x0A {
                let t = core.ram()[TYPE + s];
                if s != ladder && (1..0x53).contains(&t) {
                    poke(core, X + s, corner.0);
                    poke(core, Y + s, corner.1);
                    poke(core, SHOVE_DIR + s, 0);
                }
            }
        }
        core.run_frame(buttons(f), false);
        seen.push(*core.ram());
    }
    seen
}

/// A place Link stands on, as the game made it.
struct Spot {
    label: String,
    state: MachineState,
    ram: Ram,
}

/// Adds the spots Link reaches walking `dir` from `from` for 0, 1, ... `frames` frames, then one idle frame (he
/// stops): each new place (position, grid offset, fraction, doorway, ladder out) where `keep` holds, labelled by
/// `label`; stops where the room or the mode changes.
fn walk(
    core: &mut ZCore,
    from: &MachineState,
    dir: u8,
    frames: u32,
    spots: &mut Vec<Spot>,
    keep: impl Fn(&Ram) -> bool,
    label: impl Fn(&Ram) -> String,
) {
    core.restore(from);
    let start = *core.ram();
    let key = |r: &Ram| (r[X], r[Y], r[GRID], r[FRACTION], r[DOORWAY_DIR], r[LADDER_SLOT] != 0);
    for k in 0..=frames {
        core.restore(from);
        run(core, k, |_| pad(dir));
        run(core, 1, |_| 0);
        let r = *core.ram();
        if (r[MODE], r[ROOM]) != (start[MODE], start[ROOM]) {
            break;
        }
        if keep(&r) && !spots.iter().any(|s| key(&s.ram) == key(&r)) {
            spots.push(Spot { label: label(&r), state: core.snapshot(), ram: r });
        }
    }
}

/// The turn of a run: none (the plain swing), d tapped on frame t, or held from t through 12.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turn {
    Plain,
    Tap(u32),
    Hold(u32),
}

const TURNS: [Turn; 4] = [Turn::Tap(5), Turn::Hold(5), Turn::Tap(11), Turn::Hold(11)];

impl Turn {
    fn pressed(self, f: u32) -> bool {
        match self {
            Turn::Plain => false,
            Turn::Tap(t) => f == t,
            Turn::Hold(t) => (t..=12).contains(&f),
        }
    }

    /// The frame the turn is first pressed.
    fn frame(self) -> Option<u32> {
        match self {
            Turn::Plain => None,
            Turn::Tap(t) | Turn::Hold(t) => Some(t),
        }
    }

    fn name(self) -> String {
        match self {
            Turn::Plain => "plain".into(),
            Turn::Tap(t) => format!("tap {t}"),
            Turn::Hold(t) => format!("hold {t}"),
        }
    }
}

/// What one run did.
#[derive(Clone, Debug, PartialEq)]
struct Seen {
    /// The sword started on the press (`$B9` = 1 on frame 0).
    swung: bool,
    /// The first frame Link faced d (a split only).
    turned: Option<u32>,
    /// Link's place on frames 0-14.
    path: Vec<(u8, u8)>,
    /// The first frame the mode or the room changed, with the new mode.
    left: Option<(u32, u8)>,
    /// `LadderSlot` before and at the end of frame 14.
    ladder: (u8, u8),
    /// `DoorwayDir` before and at the end of frame 14.
    doorway: (u8, u8),
    /// The most health lost (a heart's 256ths: the full hearts and `HeartPartial`).
    hurt: u32,
    /// Keys spent.
    keys: u8,
    /// Door bits opened (`$EE`).
    opened: u8,
    /// The first frame Link's coordinate jumped more than `$80` in one frame with the room and the mode unchanged:
    /// the wrap.
    wrapped: Option<u32>,
}

/// The split ending facing `d` (or its plain swing: `Turn::Plain`) from `spot`, then `after` pressed for `extra`
/// frames.
fn probe(core: &mut ZCore, spot: &Spot, d: u8, turn: Turn, after: u8, extra: u32) -> Seen {
    core.restore(&spot.state);
    let start = *core.ram();
    let frames = run(core, SWING + extra, |f| {
        if f == 0 {
            A | pad(opposite(d))
        } else if turn.pressed(f) {
            pad(d)
        } else if f >= SWING {
            after
        } else {
            0
        }
    });
    let health = |r: &Ram| u32::from(r[HEARTS] & 0x0F) * 256 + u32::from(r[PARTIAL]);
    let last = &frames[SWING as usize - 1];
    let jump = |a: u8, b: u8| a.abs_diff(b) > 0x80;
    let wrapped = frames.iter().enumerate().position(|(f, r)| {
        let before = if f == 0 { &start } else { &frames[f - 1] };
        (r[MODE], r[ROOM]) == (start[MODE], start[ROOM]) && (jump(r[X], before[X]) || jump(r[Y], before[Y]))
    });
    Seen {
        swung: frames[0][SWORD] == 1,
        turned: turn.frame().and((0..SWING).find(|&f| frames[f as usize][DIR] == d)),
        path: frames.iter().take(SWING as usize).map(|r| (r[X], r[Y])).collect(),
        left: frames
            .iter()
            .position(|r| (r[MODE], r[ROOM]) != (start[MODE], start[ROOM]))
            .map(|f| (f as u32, frames[f][MODE])),
        ladder: (start[LADDER_SLOT], last[LADDER_SLOT]),
        doorway: (start[DOORWAY_DIR], last[DOORWAY_DIR]),
        hurt: frames.iter().map(|r| health(&start).saturating_sub(health(r))).max().unwrap_or(0),
        keys: frames.iter().map(|r| start[KEYS].saturating_sub(r[KEYS])).max().unwrap_or(0),
        opened: frames.iter().fold(0, |o, r| o | (r[OPENED_DOORS] & !start[OPENED_DOORS])),
        wrapped: wrapped.map(|f| f as u32),
    }
}

/// The most pixels the split put Link off the plain swing's path (0: the same path).
fn step(s: &Seen, plain: &Seen) -> u8 {
    s.path.iter().zip(&plain.path).map(|(a, b)| a.0.abs_diff(b.0).max(a.1.abs_diff(b.1))).max().unwrap_or(0)
}

/// The split did nothing the plain swing didn't but turn: the same path, room and mode, no keys, doors, hearts or wrap
/// of its own (`DoorwayDir` and the ladder's bookkeeping aside: [`effects`] shows them).
fn clean(s: &Seen, plain: &Seen) -> bool {
    s.path == plain.path
        && s.left == plain.left
        && s.keys == plain.keys
        && s.opened == plain.opened
        && s.hurt == plain.hurt
        && s.wrapped == plain.wrapped
}

/// What a split did beyond its plain swing, as short codes (none: it works): `A` the swing never started, `T` Link
/// never faced d by frame 14, `M` the turn moved him (the most pixels off the plain swing's path, and the first such
/// frame), `L` it left the room or changed the mode (frame, mode), `F` the ladder's slot (start, end) differs, `D`
/// `DoorwayDir` (start, end) differs, `H` health lost, `K` keys spent, `O` a door opened, `W` the wrap.
fn effects(s: &Seen, plain: &Seen) -> Vec<String> {
    let mut out = Vec::new();
    if !s.swung {
        out.push("A".to_string());
    }
    if s.turned.is_none() {
        out.push("T".to_string());
    }
    if s.path != plain.path {
        let first = s.path.iter().zip(&plain.path).position(|(a, b)| a != b).unwrap();
        out.push(format!("M{}@{first}", step(s, plain)));
    }
    if s.left != plain.left {
        out.push(match s.left {
            Some((f, m)) => format!("L@{f}:{m:X}"),
            None => "L-".to_string(),
        });
    }
    if s.ladder != plain.ladder {
        out.push(format!("F{:X}>{:X}", s.ladder.0, s.ladder.1));
    }
    if s.doorway != plain.doorway {
        out.push(format!("D{}>{}", s.doorway.0, s.doorway.1));
    }
    if s.hurt != plain.hurt {
        out.push(format!("H{}", s.hurt));
    }
    if s.keys != plain.keys {
        out.push(format!("K{}", s.keys));
    }
    if s.opened != plain.opened {
        out.push(format!("O{:X}", s.opened));
    }
    if s.wrapped != plain.wrapped {
        out.push(format!("W{:?}", s.wrapped));
    }
    out
}

/// One spot and ending direction: the plain swing and the four splits.
struct Case {
    label: String,
    ram: Ram,
    d: u8,
    plain: Seen,
    splits: Vec<(Turn, Seen)>,
}

impl Case {
    fn line(&self) -> String {
        let p = &self.plain;
        let moved = p.path.iter().any(|&a| a != p.path[0]);
        let plain = format!(
            "plain: {}{}{}",
            if p.swung { "swung" } else { "A dropped" },
            if moved { format!(", moved to {:02X?}", p.path[SWING as usize - 1]) } else { String::new() },
            match p.left {
                Some((f, m)) => format!(", left @{f} mode {m:X}"),
                None => String::new(),
            }
        );
        let cells: Vec<String> = self
            .splits
            .iter()
            .map(|(t, s)| {
                let turned = s.turned.map_or("-".to_string(), |f| f.to_string());
                let e = effects(s, p);
                format!("{} t{turned} {}", t.name(), if e.is_empty() { "ok".to_string() } else { e.join(",") })
            })
            .collect();
        format!("{:<44} {} | {:<40} | {}", self.label, name(self.d), plain, cells.join(" | "))
    }

    /// Every split's press is the plain swing's: it starts where the plain swing does, and there each split turns on
    /// the frame its turn is pressed.
    fn assert_turns(&self) {
        // A press that leaves the room itself (a bombed hole) leaves no turn to see.
        let left = self.plain.left.is_some_and(|(f, _)| f < SWING);
        for (t, s) in &self.splits {
            assert_eq!(s.swung, self.plain.swung, "{} {}, {}: the press", self.label, name(self.d), t.name());
            if s.swung && !left {
                assert_eq!(s.turned, t.frame(), "{} {}, {}: the turn", self.label, name(self.d), t.name());
            }
        }
    }

    /// Off a grid point Link can face only along the line he is on (asm:Link_ModifyDirOnGridLine turns a
    /// perpendicular press into a reversal): there a split across it never faces d, the plain swing's own limit
    /// (`attack::plan`). Elsewhere, wherever the swing starts, every split turns on the frame pressed and works.
    fn assert_works(&self) {
        let r = &self.ram;
        let can_face = if vertical(self.d) { r[X] % 8 == 0 } else { r[Y].wrapping_sub(0x0D) % 8 == 0 };
        for (t, s) in &self.splits {
            let at = format!("{} {}, {}", self.label, name(self.d), t.name());
            assert_eq!(s.swung, self.plain.swung, "{at}: the press");
            if s.swung {
                assert_eq!(s.turned, if can_face { t.frame() } else { None }, "{at}: the turn");
                assert!(clean(s, &self.plain), "{at}: the split works");
            }
        }
    }
}

/// The plain swing and the four splits ending facing each of `ds` from `spot`, `after` pressed `extra` frames after.
fn cases(core: &mut ZCore, spot: &Spot, ds: &[u8], after: impl Fn(u8) -> u8, extra: u32) -> Vec<Case> {
    ds.iter()
        .map(|&d| Case {
            label: spot.label.clone(),
            ram: spot.ram,
            d,
            plain: probe(core, spot, d, Turn::Plain, after(d), extra),
            splits: TURNS.iter().map(|&t| (t, probe(core, spot, d, t, after(d), extra))).collect(),
        })
        .collect()
}

fn print(title: &str, cases: &[Case]) {
    println!("\n{title}");
    for c in cases {
        println!("{}", c.line());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 1. The laid ladder.

/// A ladder crossing: the state, Link's grid point beside the water and the way across; the far side is 32 pixels on.
const CROSSINGS: [(&str, (u8, u8), u8); 4] = [
    // Level 4 room $30: the water row, crossed north at X $78 (a vertical ladder).
    ("4_30s_0", (0x78, 0x8D), UP),
    // Level 4 room $01: a one-square pool on the middle row, crossed west (a horizontal ladder).
    ("4_01s_0", (0x50, 0x8D), LEFT),
    // Level 1 room $33 (the ladder given: test setup): the same.
    ("1_33s_0", (0x50, 0x8D), LEFT),
    // Overworld room $17: the river, crossed west.
    ("0_17s_0", (0x70, 0x9D), LEFT),
];

fn ahead(at: (u8, u8), dir: u8, n: u8) -> (u8, u8) {
    match dir {
        RIGHT => (at.0 + n, at.1),
        LEFT => (at.0 - n, at.1),
        DOWN => (at.0, at.1 + n),
        _ => (at.0, at.1 - n),
    }
}

/// The laid ladder's direction and Link's distance from it along its axis (asm:Ladder_CheckAndDraw), None with no
/// ladder out.
fn ladder(r: &Ram) -> Option<(u8, u8)> {
    let s = usize::from(r[LADDER_SLOT]);
    (s != 0).then(|| {
        let dir = r[DIR + s];
        (dir, if vertical(dir) { r[Y].wrapping_add(3).abs_diff(r[Y + s]) } else { r[X].abs_diff(r[X + s]) })
    })
}

/// The spots with a ladder out, walking across from each side.
fn ladder_spots(core: &mut ZCore, base: &MachineState, state: &str, from: (u8, u8), dir: u8) -> Vec<Spot> {
    let mut spots = Vec::new();
    for (at, way) in [(from, dir), (ahead(from, dir, 32), opposite(dir))] {
        let start = place(core, base, at, way);
        walk(core, &start, way, 30, &mut spots, |r| ladder(r).is_some(), |r| {
            let (lad, dist) = ladder(r).unwrap();
            format!("{state} ladder {} ({:02X},{:02X}) dist {dist:2}", name(lad), r[X], r[Y])
        });
    }
    spots
}

/// On the laid ladder (overworld and dungeon water, laid up, down, left and right; every spot the walk across makes,
/// from the floor beside the water, distance 16, over the square to the far side):
/// - **Along the ladder** the split swings and turns on the frame pressed, but the turn moves Link: the ladder
///   gives back the move the sword zeroes (asm:Ladder_CheckAndDraw cases A and C, during the swing), so a tapped
///   turn steps him 1-2 pixels toward d at every distance 2-13 (held, he walks up to 12 pixels), and at the ends
///   (distance 14-16, Link on the floor beside the water) the step puts the ladder away or lays it again. Never put
///   away by a tap with Link over the water.
/// - **Across it** (Link facing off the ladder's axis) a tapped turn either works (it lands on its frame, Link
///   stays: on a grid point and a pixel either side) or, farther off, never faces d (the perpendicular press turned
///   into a reversal, asm:Link_ModifyDirOnGridLine: the plain swing's own limit off a grid point) and steps Link 1-2
///   pixels back along the ladder.
#[test]
fn the_split_on_the_laid_ladder() {
    for (state, from, dir) in CROSSINGS {
        let mut core = enter(state, true);
        poke(&mut core, INV_LADDER, 1);
        let base = core.snapshot();
        let spots = ladder_spots(&mut core, &base, state, from, dir);
        let mut all = Vec::new();
        for spot in &spots {
            let (way, _) = ladder(&spot.ram).unwrap();
            let across = if vertical(way) { [LEFT, RIGHT] } else { [UP, DOWN] };
            all.extend(cases(&mut core, spot, &[way, opposite(way), across[0], across[1]], |_| 0, 10));
        }
        print(&format!("{state}: the laid ladder"), &all);
        assert!(spots.iter().any(|s| ladder(&s.ram).unwrap().1 == 0), "{state}: the walk crosses the ladder");
        for c in &all {
            let (way, dist) = ladder(&c.ram).unwrap();
            assert!(c.plain.swung, "{}: the plain swing starts on the ladder", c.label);
            for (t, s) in &c.splits {
                let at = format!("{} {}, {}", c.label, name(c.d), t.name());
                let tap = matches!(t, Turn::Tap(_));
                if vertical(c.d) == vertical(way) {
                    assert_eq!(s.turned, t.frame(), "{at}: along the ladder the turn lands");
                    let most = step(s, &c.plain);
                    assert!(most <= if tap { 2 } else { 12 }, "{at}: stepped {most}");
                    if tap && (2..=13).contains(&dist) {
                        assert!(most >= 1, "{at}: the tapped turn steps Link along the ladder");
                    }
                    if tap && s.ladder.1 == 0 && c.plain.ladder.1 != 0 {
                        assert_eq!(dist, 16, "{at}: the ladder put away only with Link on the floor");
                    }
                } else if tap {
                    let works = s.turned == t.frame() && clean(s, &c.plain);
                    let reversed = s.turned.is_none() && (1..=2).contains(&step(s, &c.plain)) && s.left == c.plain.left;
                    assert!(works || reversed, "{at}: across the ladder the turn works or reverses");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Dungeon doors.

/// Link's distance into the room from the bound on `side` (negative: past it, in the doorway).
fn into_room(side: u8, r: &Ram) -> i32 {
    let (x, y) = (i32::from(r[X]), i32::from(r[Y]));
    match side {
        UP => y - 0x5D,
        DOWN => 0xBD - y,
        LEFT => x - 0x20,
        _ => 0xD0 - x,
    }
}

/// Link's distance off the door's line (X `$78` for N and S, Y `$8D` for W and E).
fn off_line(side: u8, r: &Ram) -> i32 {
    if vertical(side) { i32::from(r[X]) - 0x78 } else { i32::from(r[Y]) - 0x8D }
}

/// Where a door is touched (asm:Doorway_CheckLink's wide spans, zelda-asm doorway.asm): on its line at Y <= `$5D`
/// (N), Y >= `$BD` (S), X <= `$20` (W), X >= `$CF` (E): the bound, one pixel inside it on the E side, and the doorway.
fn at_door(side: u8, r: &Ram) -> bool {
    off_line(side, r) == 0 && into_room(side, r) <= i32::from(side == RIGHT)
}

/// The spots on a door's line from 24 pixels into the room to the deepest the doorway holds (walking out, then back
/// in), and on the two lines 8 pixels beside it (where Link can face the door's way) from 24 pixels in to the bound;
/// where `keep` holds (a locked door left shut).
fn door_spots(
    core: &mut ZCore,
    base: &MachineState,
    state: &str,
    side: u8,
    keep: impl Fn(&Ram) -> bool + Copy,
) -> Vec<Spot> {
    let label = |r: &Ram| {
        format!(
            "{state} {} door ({:02X},{:02X}) in {:3} off {:2} doorway {}",
            name(side),
            r[X],
            r[Y],
            into_room(side, r),
            off_line(side, r),
            r[DOORWAY_DIR]
        )
    };
    let near = move |r: &Ram| off_line(side, r).abs() <= 8 && into_room(side, r) <= 24 && keep(r);
    let inside = |off: i32| {
        let o = |c: u8| (i32::from(c) + off) as u8;
        match side {
            UP => (o(0x78), 0x75),
            DOWN => (o(0x78), 0xA5),
            LEFT => (0x38, o(0x8D)),
            _ => (0xB8, o(0x8D)),
        }
    };
    let mut spots = Vec::new();
    for off in [0, -8, 8] {
        let start = place(core, base, inside(off), side);
        walk(core, &start, side, 60, &mut spots, near, label);
    }
    let deepest = spots.iter().min_by_key(|s| into_room(side, &s.ram)).unwrap().state.clone();
    walk(core, &deepest, opposite(side), 40, &mut spots, near, label);
    spots
}

/// The splits at one door: the table, and every split's press and turn as its plain swing's ([`Case::assert_turns`]).
fn door_cases(state: &str, side: u8, locked: bool) -> Vec<Case> {
    let mut core = enter(state, true);
    let base = core.snapshot();
    let (keys, opened) = (core.ram()[KEYS], core.ram()[OPENED_DOORS]);
    let shut = move |r: &Ram| !locked || (r[KEYS] == keys && r[OPENED_DOORS] == opened);
    let spots = door_spots(&mut core, &base, state, side, shut);
    assert!(spots.iter().any(|s| at_door(side, &s.ram)), "{state}: the walk reaches the {} door", name(side));
    let mut all = Vec::new();
    for spot in &spots {
        all.extend(cases(&mut core, spot, &[side, opposite(side)], |_| 0, 10));
    }
    print(&format!("{state}: the {} door", name(side)), &all);
    for c in &all {
        c.assert_turns();
    }
    all
}

/// The four open doors (level 3 room `$5B`'s N, S and W, room `$7B`'s E), every spot on each door's line from
/// inside the doorway to 24 pixels into the room and on the lines 8 pixels beside it. Wherever the swing starts (the
/// outer border band drops A in the doorway, the plain swing's as the split's), the split turns on the frame
/// pressed, and:
/// - **the turn toward the door moves Link** (a tap steps him 1-2 pixels, held he walks on through the doorway) on
///   the door's line at the wide span's edge or past it ([`at_door`]: the bound, `$CF` on the E side, and the
///   doorway, `DoorwayDir` set or not: it is cleared 2-3 pixels before the floor walking back in);
/// - everywhere else, 1 pixel inside the bound on, and on the lines beside it, the split works;
/// - **the turn away from the door** (into the room) never moves him, in the doorway too.
#[test]
fn the_split_at_dungeon_doors() {
    for (state, side) in [("3_5bw_0", UP), ("3_5bw_0", DOWN), ("3_5bw_0", LEFT), ("3_7be_0", RIGHT)] {
        for c in door_cases(state, side, false) {
            for (t, s) in c.splits.iter().filter(|(_, s)| s.swung) {
                let at = format!("{} {}, {}", c.label, name(c.d), t.name());
                if c.d == side && at_door(side, &c.ram) {
                    assert!(step(s, &c.plain) >= 1, "{at}: the turn toward the door moves Link");
                } else {
                    assert!(clean(s, &c.plain), "{at}: the split works");
                }
            }
        }
    }
}

/// The other doors. A locked door (level 4 room `$30`'s N, 7 keys): at the bound on its line (Y `$5D`) the turn
/// toward it **spends a key and opens the door** (Link doesn't move: the door was shut); everywhere else the split
/// works. A shut shutter (level 2 room `$0E`'s W): the split works everywhere, at the bound too. A bombed hole (level
/// 1 room `$43`'s S): at the bound on its line (Y `$BD`) the turn toward it **takes Link out of the room** on the
/// turn's frame (a bombed wall changes the room at once: asm:Doorway_CheckLink); everywhere else the split works.
#[test]
fn the_split_at_locked_shut_and_bombed_doors() {
    for c in door_cases("4_30s_0", UP, true) {
        for (t, s) in &c.splits {
            let at = format!("{} {}, {}", c.label, name(c.d), t.name());
            if c.d == UP && at_door(UP, &c.ram) {
                assert!(s.keys == 1 && s.opened == UP && s.path == c.plain.path, "{at}: a key spent, the door opened");
            } else {
                assert!(clean(s, &c.plain), "{at}: the split works");
            }
        }
    }
    for c in door_cases("2_0es_0", LEFT, false) {
        for (t, s) in &c.splits {
            assert!(clean(s, &c.plain), "{} {}, {}: the split works at a shut shutter", c.label, name(c.d), t.name());
        }
    }
    for c in door_cases("1_43s_0", DOWN, false) {
        for (t, s) in c.splits.iter().filter(|(_, s)| s.swung) {
            let at = format!("{} {}, {}", c.label, name(c.d), t.name());
            if c.d == DOWN && at_door(DOWN, &c.ram) {
                assert!(!clean(s, &c.plain), "{at}: the turn toward the hole moves Link");
            } else {
                assert!(clean(s, &c.plain), "{at}: the split works");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. Caves and cellars.

const ALL_WAYS: [u8; 4] = [UP, DOWN, LEFT, RIGHT];

/// Overworld room `$2F`'s cave (a take-any: no words to wait for): from where Link stands after walking in (Y `$D5`)
/// down to the exit edge (Y `$DD`: asm:Warp_CheckCaveEdgeExit leaves on any frame Down is held there, the swing's
/// too), and up to the top of the floor (Y `$8D`: asm:Person_BlockLinkMovingUp) under the person and under a fire.
/// The swing starts down to Y `$D5`; from `$D6` the overworld's outer border band drops A (the plain swing's and the
/// split's alike), so no swing reaches the exit edge. Wherever it starts the split works ([`Case::assert_works`]): no
/// step, no exit, no harm by the person or the fires.
#[test]
fn the_split_in_a_cave() {
    let mut core = enter("0_2fcave_0", false);
    let base = core.snapshot();
    assert_eq!(core.ram()[MODE], MODE_CAVE);
    let mut spots = Vec::new();
    let label = |what: &'static str| move |r: &Ram| format!("cave {what} ({:02X},{:02X})", r[X], r[Y]);
    walk(&mut core, &base, DOWN, 12, &mut spots, |_| true, label("exit"));
    walk(&mut core, &base, UP, 60, &mut spots, |r| r[Y] <= 0x95, label("person"));
    let fire = place(&mut core, &base, (0x48, 0xA5), UP);
    walk(&mut core, &fire, UP, 30, &mut spots, |r| r[Y] <= 0x95, label("fire"));
    let mut all = Vec::new();
    for spot in &spots {
        all.extend(cases(&mut core, spot, &ALL_WAYS, |_| 0, 10));
    }
    print("0_2fcave_0: a cave", &all);
    for c in &all {
        c.assert_works();
    }
}

/// Level 1's cellar `$7F`: Link arrives at the foot of its stairs ($30, $5D); up the stairs to where he leaves (Y
/// below `$40` with Up held: asm:Warp_CheckSubroomExit, whatever his state), down the stairs and along the floor. The
/// swing starts from Y `$54` down; above it the dungeon's outer border band drops A (the plain swing's and the
/// split's alike), so no swing reaches the exit. Wherever it starts the split works ([`Case::assert_works`]).
#[test]
fn the_split_in_a_cellar() {
    let mut core = enter("1_7fcave_0", true);
    let base = core.snapshot();
    let mut spots = Vec::new();
    let label = |what: &'static str| {
        move |r: &Ram| format!("cellar {what} ({:02X},{:02X}) off {:02X}", r[X], r[Y], r[GRID])
    };
    walk(&mut core, &base, UP, 20, &mut spots, |_| true, label("stairs"));
    walk(&mut core, &base, DOWN, 90, &mut spots, |r| r[GRID] == 0 && r[Y] > 0x5D, label("down"));
    let lowest = spots.iter().max_by_key(|s| s.ram[Y]).unwrap().state.clone();
    walk(&mut core, &lowest, RIGHT, 24, &mut spots, |r| r[GRID] == 0, label("floor"));
    let mut all = Vec::new();
    for spot in &spots {
        all.extend(cases(&mut core, spot, &ALL_WAYS, |_| 0, 10));
    }
    print("1_7fcave_0: a cellar", &all);
    for c in &all {
        c.assert_works();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4. The overworld's screen edges.

/// The start screen's left, right and top exits and room `$67`'s bottom exit, every spot of the walk from 24 pixels
/// inside to the screen's bound in both cadences (the fraction `$00` and `$80` at the start), the edge held for 40
/// frames after the swing: wherever the swing starts (the overworld's outer border band drops A: X < `$07`, X >=
/// `$E9`, Y < `$45`, Y >= `$D6`) the split turns on the frame pressed and does nothing the plain swing doesn't: no
/// step, the room left on the same frame, and never the wrap (the turn is a reversal, not the perpendicular press the
/// sword's wrap needs: zelda-asm mechanics.md "The sword's extra position").
#[test]
fn the_split_at_the_screen_edges() {
    for (state, edge, inside) in [
        ("start", LEFT, (0x18, 0x8D)),
        ("start", RIGHT, (0xD8, 0x8D)),
        ("start", UP, (0x78, 0x55)),
        ("0_67s_0", DOWN, (0x78, 0xC5)),
    ] {
        let mut core = enter(state, true);
        let base = core.snapshot();
        let mut spots = Vec::new();
        for fraction in [0x00, 0x80] {
            core.restore(&base);
            poke(&mut core, FRACTION, fraction);
            let tuned = core.snapshot();
            let start = place(&mut core, &tuned, inside, edge);
            walk(&mut core, &start, edge, 30, &mut spots, |_| true, |r| {
                format!("{} edge ({:02X},{:02X}) off {:02X} frac {:02X}", name(edge), r[X], r[Y], r[GRID], r[FRACTION])
            });
        }
        let mut all = Vec::new();
        for spot in &spots {
            all.extend(cases(&mut core, spot, &[edge, opposite(edge)], |_| pad(edge), 40));
        }
        print(&format!("{state}: the {} edge (the edge held after the swing)", name(edge)), &all);
        // The screen's bound on the edge's side (asm:Link_ScreenEdgeBounds).
        let on_bound = |r: &Ram| match edge {
            UP => r[Y] == 0x3D,
            DOWN => r[Y] == 0xDD,
            LEFT => r[X] == 0x00,
            _ => r[X] == 0xF0,
        };
        assert!(spots.iter().any(|s| on_bound(&s.ram)), "{state}: the walk reaches the {} bound", name(edge));
        for c in &all {
            c.assert_turns();
            assert!(c.plain.wrapped.is_none(), "{} {}: the plain swing doesn't wrap", c.label, name(c.d));
            for (t, s) in c.splits.iter().filter(|(_, s)| s.swung) {
                assert!(clean(s, &c.plain), "{} {}, {}: the split works", c.label, name(c.d), t.name());
            }
        }
    }
}

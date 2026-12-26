//! The wand study's play runs (docs/wand-swing-study.md S19): from moments of recorded games, every swing of the sword,
//! of the wand and of both together, monsters moving freely, and what each did.
//!
//!     cargo run --release -p pool --example wand_play -- OUT.tsv [--per-game N] [--only FAMILY,...] [--threads N] REPLAY...
//!     cargo run --release -p pool --example wand_play -- OUT.tsv --states SEEDS [--only ...] STATE_NAME...
//!
//! A moment is a decision of the game (with `--states`, of a random walk from a named state) with a monster of a family
//! near Link or on his row or column, Link free to swing and no bomb live. Each game gives `--per-game` moments a
//! family, drawn evenly from its swings at one, or from its other decisions where it never swung at one; the moments
//! a Bubble's touch blocks the sword are a family of their own (`blocked`). The magic sword and the rod on B are given by RAM
//! writes, the book in half the wand's runs; nothing else is touched. Then each move is pressed by the controller as the
//! executor presses it (`attack::next`, `attack::next_wand`), a split's turn on the frame after the blade's first hit
//! (`split`), and play goes on by one of four policies:
//!
//! - `idle`: nothing pressed until the shot and its fire are over: what a look-ahead sees;
//! - `stand`: Link stays and swings the sword at whatever his blade would reach, to frame 112;
//! - `chase`: as `stand`, walking toward the nearest monster between swings;
//! - `game`: the recorded game's own next inputs, until the shot and its fire are over.
//!
//! Damage is read from RAM frame by frame, the health a monster lost or had left as it died, in units of `$10`; who did
//! it by the ledger's frame test (`HitFrame`). Bodies that can't die count nothing (Gleeok's neck base and flying heads,
//! Manhandla's base). One line a run; `trips` lines count, a game, what the item screen would cost.

use replay::{Player, Replay};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use zcore::{MachineState, Rom, ZCore};
use zelda::attack::{self, Link, Next};
use zelda::enums::{ActionKind, enemy};
use zelda::game::GameView;
use zelda::ledger::{ARROW, BOMB_1, BOMB_2, FrameLog, HitFrame, SHOT, SWORD, weapon_bit};
use zelda::tables::RAM_SIZE;
use zelda::{Direction, GameMap, wand};

const A: u8 = 0x01;
const B: u8 = 0x02;
/// The frames a run with follow-ups is watched: the swing's 16 and 96 more.
const WATCHED: u32 = 112;
/// A fire outlives its shot by 79 frames and a shot crosses the room in 90.
const SETTLED_BY: u32 = 240;
const GAP: u32 = 300;

const LINK_X: usize = 0x70;
const LINK_Y: usize = 0x84;
const OBJ_STATE: usize = 0xAC;
const TYPE: usize = 0x34F;
const META: usize = 0x405;
const HP: usize = 0x485;
const ATTR: usize = 0x4BF;
const FLASH: usize = 0x4F0;
const MODE: usize = 0x12;
const FRAME_COUNTER: usize = 0x15;
const LINK_DIR: usize = 0x98;
const SWORD_BLOCKED: usize = 0x4C;
const SELECTED: usize = 0x656;
const HEARTS: usize = 0x66F;
const PARTIAL: usize = 0x670;
const GLEEOK_DEAD_NECKS: usize = 0x511;
const DEAD_DUMMY: u8 = 0x5D;
const PLAY: u8 = 5;

type Ram = [u8; 0x800];

fn family(id: u8) -> Option<&'static str> {
    Some(match id {
        0x01 | 0x02 => "lynel",
        0x03 | 0x04 => "moblin",
        0x05 | 0x06 => "goriya",
        0x07..=0x0A => "octorok",
        0x0B | 0x0C => "darknut",
        0x0D | 0x0E => "tektite",
        0x0F | 0x10 => "leever",
        0x11 => "zora",
        0x12 => "vire",
        0x13 => "zol",
        0x14 | 0x15 => "gel",
        0x16 => "pols-voice",
        0x17 => "like-like",
        0x18 => "digdogger",
        0x1A => "peahat",
        0x1B..=0x1D => "keese",
        0x23 | 0x24 => "wizzrobe",
        0x25 | 0x26 | 0x47 | 0x48 => "patra",
        0x27 => "wallmaster",
        0x30 => "gibdo",
        0x31 | 0x32 => "dodongo",
        0x33 | 0x34 => "gohma",
        0x3A | 0x3B => "lanmola",
        0x3C => "manhandla",
        0x3D => "aquamentus",
        0x3E => "ganon",
        enemy::GLEEOK_NECK_HEAD => "gleeok",
        _ => return None,
    })
}

/// The damage one frame did to object slot `s`, in units; Gleeok's heads apart ([`gleeok_landed`]).
fn landed(before: &Ram, after: &Ram, s: usize) -> u8 {
    let id = before[TYPE + s];
    let cannot_die = matches!(id, 0x42..=0x46) || (id == enemy::MANHANDLA && s == 5);
    if id == 0 || id >= 0x53 || before[META + s] != 0 || cannot_die || before[ATTR + s] & 0x20 != 0 {
        return 0;
    }
    let (was, now) = (before[HP + s] >> 4, after[HP + s] >> 4);
    let died = (after[TYPE + s] == id && after[META + s] >= 0x10) || after[TYPE + s] == DEAD_DUMMY;
    // Ganon's health is full again as he turns brown.
    if died || (id == enemy::GANON && now > was) { was.max(1) } else if after[TYPE + s] == id { was.saturating_sub(now) } else { 0 }
}

/// Every attached head's health is slot 5's byte, set to `$60` as one falls.
fn gleeok_landed(before: &Ram, after: &Ram) -> u8 {
    if !(0x42..=0x45).contains(&before[TYPE + 1]) {
        return 0;
    }
    let (was, now) = (before[HP + 5] >> 4, after[HP + 5] >> 4);
    if after[GLEEOK_DEAD_NECKS] != before[GLEEOK_DEAD_NECKS] { was.max(1) } else { was.saturating_sub(now) }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Move {
    with: u8,
    split: bool,
    /// The split turns at once when the wind-up hit something, too.
    early: bool,
    dir: Direction,
}

impl Move {
    fn all() -> Vec<Move> {
        let mut out = Vec::new();
        for with in [A, A | B, B] {
            for (split, early) in [(false, false), (true, false), (true, true)] {
                if !early || with == A | B {
                    out.extend(Direction::CARDINALS.map(|dir| Move { with, split, early, dir }));
                }
            }
        }
        out
    }

    fn press_dir(&self) -> Direction {
        if self.split { self.dir.opposite() } else { self.dir }
    }

    fn name(&self) -> String {
        let kind = match self.with {
            A => "SWORD",
            B => "WAND",
            _ => "WAND+SWORD",
        };
        let split = if self.early { " SPLIT-EARLY" } else if self.split { " SPLIT" } else { "" };
        format!("{kind}{split}\t{}", self.dir.name())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Policy {
    Idle,
    Stand,
    Chase,
    Game,
}

impl Policy {
    const fn name(self) -> &'static str {
        match self {
            Policy::Idle => "idle",
            Policy::Stand => "stand",
            Policy::Chase => "chase",
            Policy::Game => "game",
        }
    }
}

fn pad(d: Direction) -> u8 {
    match d {
        Direction::N => 0x10,
        Direction::S => 0x20,
        Direction::W => 0x40,
        _ => 0x80,
    }
}

fn view(core: &ZCore, map: &Arc<GameMap>) -> GameView {
    let mut image = [0u8; RAM_SIZE];
    image[..0x800].copy_from_slice(core.ram());
    image[0x800..].copy_from_slice(core.prg_ram());
    GameView::new(&image, 0, false, map.clone())
}

fn hearts(ram: &Ram) -> f32 {
    f32::from(ram[HEARTS] & 0x0F) + f32::from(ram[PARTIAL]) / 256.0
}

/// What the button press of `mv` needs now: the buttons, a turn frame first, or nothing works.
fn next(mv: Move, link: &Link) -> Next {
    let d = mv.press_dir();
    let sword = attack::next(ActionKind::Sword, d, link);
    let rod = attack::next_wand(d, link);
    match (mv.with, sword, rod) {
        (A, sword, _) => sword,
        (B, _, rod) => rod,
        (_, Next::Press(a), Next::Press(b)) => Next::Press(a | b),
        (_, Next::Turn(t), Next::Turn(_)) => Next::Turn(t),
        _ => Next::Impossible,
    }
}

/// The way the blade reaches a monster it can hurt, on the first frame it is out, from where Link stands.
fn swing_at(v: &GameView, ram: &Ram, link: &Link) -> Option<u8> {
    Direction::CARDINALS.into_iter().find_map(|d| {
        let Next::Press(buttons) = attack::next(ActionKind::Sword, d, link) else { return None };
        let (x, y) = wand::rod_at(link.x, link.y, d.value(), 4)?;
        let reached = v.enemies.iter().any(|e| {
            let s = usize::from(e.index);
            s < 0xC
                && wand::hurts_now(v, e, wand::Part::Swing, d)
                && e.is_active()
                && !e.is_dying()
                && ram[FLASH + s] <= 2
                && wand::rod_touches(x, y, d.value(), wand::middle(ram[LINK_X + s], ram[LINK_Y + s], ram[ATTR + s]))
        });
        reached.then_some(buttons)
    })
}

/// The blade would reach the monster in slot `s` from where Link stands, some way he can face.
fn in_reach(ram: &Ram, s: usize) -> bool {
    let middle = wand::middle(ram[LINK_X + s], ram[LINK_Y + s], ram[ATTR + s]);
    Direction::CARDINALS.into_iter().any(|d| {
        let (x, y) = wand::rod_at(ram[LINK_X], ram[LINK_Y], d.value(), 4).expect("a swing frame");
        wand::rod_touches(x, y, d.value(), middle)
    })
}

/// Toward the nearest live monster, along the longer way.
fn toward(v: &GameView, ram: &Ram) -> u8 {
    let (x, y) = (i32::from(ram[LINK_X]), i32::from(ram[LINK_Y]));
    let near = v.enemies.iter().filter(|e| e.is_active() && !e.is_dying()).min_by(|a, b| a.distance.total_cmp(&b.distance));
    near.map_or(0, |e| {
        let (dx, dy) = (e.position.x - x, e.position.y - y);
        pad(if dx.abs() > dy.abs() {
            if dx > 0 { Direction::E } else { Direction::W }
        } else if dy > 0 {
            Direction::S
        } else {
            Direction::N
        })
    })
}

#[derive(Default)]
struct Outcome {
    /// Damage by the blade and the rod in the swing, by its shot, by that shot's fire, by the swings after, by others.
    swing: u32,
    shot: u32,
    fire: u32,
    /// Of `fire`, the burns on a monster the blade could reach from Link's place as they landed.
    fire_near: u32,
    after: u32,
    other: u32,
    /// Of `swing`, what landed on frames 0-3, and the hits.
    windup: u32,
    hits: u32,
    kills: u32,
    /// Hearts lost in the step's 16 frames, and in the run.
    lost_step: f32,
    lost: f32,
    /// The frame the shot and its fire were over (0: none made), and the run's frames.
    settled: u32,
    frames: u32,
    turns: u32,
    swings: u32,
    lags: u32,
    cut: &'static str,
}

/// One run: `mv` from the machine as it stands, then `policy`. None where the buttons can't make the move.
fn run(core: &mut ZCore, map: &Arc<GameMap>, mv: Move, policy: Policy, game: &[u8]) -> Option<Outcome> {
    let mut out = Outcome { cut: "-", ..Outcome::default() };
    let press = loop {
        match next(mv, &Link::read(core.ram())) {
            Next::Press(buttons) => break buttons,
            Next::Turn(d) if out.turns < 12 => {
                out.turns += 1;
                core.run_frame(pad(d), false);
            }
            _ => return None,
        }
    };
    let start = hearts(core.ram());
    let room = core.ram()[0xEB];
    let (mut turned, mut first_hit, mut own_shot, mut shot_over) = (!mv.split, false, false, false);
    let mut own_fire: Option<usize> = None;
    let blade_or_rod = weapon_bit(SWORD) | weapon_bit(ARROW);
    let last_turn = if mv.with & A != 0 { 11 } else { 12 };
    // `f` is the swing's clock: a lag frame (the game's frame counter stands still, nothing moves) is none of it.
    let (mut f, mut lags) = (0u32, 0);
    while f < SETTLED_BY && lags < SETTLED_BY {
        let before = *core.ram();
        let free = before[OBJ_STATE] == 0 && before[OBJ_STATE + usize::from(SWORD)] == 0;
        let mut buttons = 0;
        if f == 0 {
            buttons = press;
        } else if !turned && (f >= last_turn || (f >= 5 && first_hit)) {
            buttons = pad(mv.dir);
            turned = true;
        } else if f >= 16 {
            match policy {
                Policy::Idle => {}
                Policy::Game => buttons = game.get((f - 16) as usize).copied().unwrap_or(0),
                Policy::Stand | Policy::Chase if free => {
                    let v = view(core, map);
                    if let Some(b) = swing_at(&v, &before, &Link::read(&before)) {
                        buttons = b;
                        out.swings += 1;
                    } else if policy == Policy::Chase {
                        buttons = toward(&v, &before);
                    }
                }
                _ => {}
            }
        }
        core.run_frame(buttons, false);
        let after = *core.ram();
        if after[FRAME_COUNTER] == before[FRAME_COUNTER] {
            lags += 1;
            turned &= !mv.split || after[LINK_DIR] == mv.dir.value();
            continue;
        }
        let mut log = FrameLog::default();
        HitFrame::read(&before).log(&HitFrame::read(&after), u64::from(f), &mut log);
        // The swing's own shot: made as the weapon enters its third state, over when its slot empties, spreads or holds
        // another. One made with a monster within its reach is over on that frame, a magic shot leaving its slot empty.
        let state = |ram: &Ram, slot: u8| ram[OBJ_STATE + usize::from(slot)];
        let (shot_was, shot) = (state(&before, SHOT), state(&after, SHOT));
        let (mine, weapon, second) = if mv.with & B != 0 { (wand::SHOT_STATE, ARROW, 0x32) } else { (0x10, SWORD, 2) };
        let third = f < 16 && state(&before, weapon) == second && state(&after, weapon) == second + 1;
        let made = third && if mine == wand::SHOT_STATE { shot_was != mine } else { shot_was == 0 && shot != 0 };
        let shot_now = own_shot || made;
        own_shot |= made;
        let mut drops: Vec<(usize, u8)> = (1..0xC).map(|s| (s, landed(&before, &after, s))).filter(|d| d.1 > 0).collect();
        let head = gleeok_landed(&before, &after);
        if head > 0 {
            drops.push((5, head));
        }
        for (s, d) in drops {
            let seen = log.hits.iter().filter(|h| usize::from(h.slot) == s).fold(0, |w, h| w | h.weapons);
            let (d, fires) = (u32::from(d), weapon_bit(BOMB_1) | weapon_bit(BOMB_2));
            // Gleeok's heads are outside the object slots: the stab of the swing that is out.
            let stab = seen & blade_or_rod != 0 || (head > 0 && s == 5);
            if f < 15 && stab {
                out.swing += d;
                out.hits += 1;
                out.windup += if f < 4 { d } else { 0 };
                first_hit |= mv.early || f >= 4;
            } else if shot_now && (seen & weapon_bit(SHOT) != 0 || (made && seen == 0)) {
                out.shot += d;
            } else if own_fire.is_some() && seen & fires != 0 {
                out.fire += d;
                out.fire_near += if in_reach(&after, s) { d } else { 0 };
            } else if f >= 16 && (stab || seen & weapon_bit(SHOT) != 0) {
                out.after += d;
            } else {
                out.other += d;
            }
            if after[META + s] >= 0x10 || after[TYPE + s] == DEAD_DUMMY {
                out.kills += 1;
            }
        }
        if own_shot && !shot_over && shot != mine {
            shot_over = true;
            own_shot = false;
            out.settled = f;
            let lit = |s: &u8| state(&before, *s) != wand::FIRE_STATE && state(&after, *s) == wand::FIRE_STATE;
            own_fire = [BOMB_1, BOMB_2].iter().find(|s| mine == wand::SHOT_STATE && lit(s)).map(|&s| usize::from(s));
        }
        if let Some(slot) = own_fire
            && after[OBJ_STATE + slot] != wand::FIRE_STATE
        {
            own_fire = None;
            out.settled = f;
        }
        let gone = hearts(&after);
        if f == 15 {
            out.lost_step = (start - gone).max(0.0);
        }
        out.lost = (start - gone).max(0.0);
        out.frames = f + 1;
        if after[MODE] != PLAY || after[0xEB] != room {
            out.cut = if after[MODE] == 0x11 { "death" } else { "left" };
            break;
        }
        let over = f >= 16 && !own_shot && own_fire.is_none();
        let done = match policy {
            Policy::Idle | Policy::Game => over,
            Policy::Stand | Policy::Chase => f + 1 >= WATCHED,
        };
        if done {
            break;
        }
        f += 1;
    }
    out.lags = lags;
    Some(out)
}

/// The families with a monster near Link or on his row or column, and that monster's type.
fn families(v: &GameView) -> Vec<(&'static str, u8)> {
    let mut out: Vec<(&'static str, u8)> = Vec::new();
    let (x, y) = (v.link.position.x, v.link.position.y);
    for e in v.enemies.iter().filter(|e| e.is_active() && !e.is_dying()) {
        let (dx, dy) = ((e.position.x - x).abs(), (e.position.y - y).abs());
        let near = dx <= 40 && dy <= 40;
        let lined = dx.min(dy) < 12 && dx.max(dy) <= 112;
        if let Some(name) = family(e.id).filter(|_| near || lined)
            && !out.iter().any(|f| f.0 == name)
        {
            out.push((name, e.id));
        }
    }
    out
}

/// Every run from the machine `core` stands at, a line each.
#[allow(clippy::too_many_arguments)]
fn branch(core: &mut ZCore, map: &Arc<GameMap>, game: &[u8], tag: &str, out: &mut String) {
    let ram = *core.ram();
    for (addr, value) in [(0x657, 3), (wand::INV_ROD, 1), (SELECTED as u16, wand::SLOT)] {
        core.poke(addr, value);
    }
    let full = (ram[HEARTS] >> 4) == (ram[HEARTS] & 0x0F) && ram[PARTIAL] >= 0x80;
    let blocked = ram[SWORD_BLOCKED] != 0 || ram[0x52E] != 0;
    let mut bases: Vec<MachineState> = Vec::new();
    for book in [0, 1] {
        core.poke(wand::INV_BOOK, book);
        bases.push(core.snapshot());
    }
    for mv in Move::all() {
        for (book, base) in bases.iter().enumerate() {
            if mv.with == A && book == 1 {
                continue;
            }
            for policy in [Policy::Idle, Policy::Stand, Policy::Chase, Policy::Game] {
                let plain = !mv.split && mv.with & A != 0;
                if (policy == Policy::Chase && !plain) || (policy == Policy::Game && (!plain || game.is_empty())) {
                    continue;
                }
                core.restore(base);
                let line = match run(core, map, mv, policy, game) {
                    None => "none".to_owned(),
                    Some(o) => format!(
                        "ok\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        o.swing, o.windup, o.shot, o.fire, o.after, o.other, o.hits, o.kills, o.lost_step, o.lost,
                        o.settled, o.frames, o.turns, o.swings, o.lags, o.cut, o.fire_near
                    ),
                };
                writeln!(out, "{tag}\t{}\t{}\t{}\t{book}\t{}\t{line}", u8::from(full), u8::from(blocked), policy.name(), mv.name()).unwrap();
            }
        }
    }
}

const HEADER: &str = "family\ttype\tsource\tframe\troom\tswung\tfull\tblocked\tpolicy\tbook\tmove\tdir\tok\tswing\twindup\tshot\tfire\t\
                      after\tother\thits\tkills\tlost_step\tlost\tsettled\tframes\tturns\tswings\tlags\tcut\tfire_near\n";

/// Link could swing now: in play, his state and both weapons' slots free, not halted, no bomb live.
fn swingable(ram: &Ram) -> bool {
    let state = |s: u8| ram[OBJ_STATE + usize::from(s)];
    ram[MODE] == PLAY
        && ram[OBJ_STATE] == 0
        && state(SWORD) == 0
        && state(ARROW) == 0
        && [BOMB_1, BOMB_2].iter().all(|&s| !(0x11..0x20).contains(&state(s)))
}

/// The item screen's trips a game would make with the wand on every swing: its uses of another B item with a swing
/// after, in rooms of levels 6 to 9, and those swings.
#[derive(Default)]
struct Trips {
    swings: u32,
    there: u32,
    back: u32,
    on_wand: bool,
}

impl Trips {
    fn see(&mut self, kind: ActionKind) {
        match kind {
            ActionKind::Sword | ActionKind::Beams => {
                self.swings += 1;
                self.there += u32::from(!self.on_wand);
                self.on_wand = true;
            }
            ActionKind::Bomb | ActionKind::Arrow | ActionKind::Boomerang | ActionKind::Candle | ActionKind::Recorder => {
                self.back += u32::from(self.on_wand);
                self.on_wand = false;
            }
            _ => {}
        }
    }
}

struct Options {
    per_game: usize,
    only: Vec<String>,
}

impl Options {
    /// The families to take here, by what this game has given already.
    fn take(&self, v: &GameView, taken: &mut HashMap<&'static str, (u32, u32)>, frame: u32) -> Vec<(&'static str, u8)> {
        let mut out = families(v);
        out.retain(|(name, _)| {
            let wanted = self.only.is_empty() || self.only.iter().any(|o| o == name);
            let (n, last) = taken.get(name).copied().unwrap_or((0, 0));
            wanted && (n as usize) < self.per_game && (n == 0 || frame >= last + GAP)
        });
        for (name, _) in &out {
            let t = taken.entry(name).or_insert((0, 0));
            *t = (t.0 + 1, frame);
        }
        out
    }
}

/// A decision kept: its frame, the monster's type, the frame of the next decision and the machine.
struct Moment {
    frame: u32,
    id: u8,
    resume: usize,
    state: MachineState,
}

/// Numbers below n from a seed.
fn random(seed: u64) -> impl FnMut(u64) -> u64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move |n| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 20) % n
    }
}

fn play_game(rom: &Arc<Rom>, map: &Arc<GameMap>, path: &PathBuf, options: &Options) -> Result<String, String> {
    let error = |e: replay::ReplayError| format!("{}: {e}", path.display());
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let replay = Replay::parse(bytes).map_err(error)?;
    let mut decisions: Vec<(u32, ActionKind)> = Vec::new();
    for d in replay.decisions().map_err(error)? {
        let d = d.map_err(error)?;
        if let Some(&kind) = ActionKind::ALL.get(usize::from(d.action[0])) {
            decisions.push((d.frame, kind));
        }
    }
    let inputs = replay.inputs();
    let name = path.file_stem().unwrap().to_string_lossy().into_owned();
    let mut player = Player::open(rom.clone(), replay, &|_| Err(std::io::Error::other("no state files"))).map_err(error)?;
    let mut core = ZCore::power_on(rom.clone());
    let mut out = String::new();
    let mut trips = Trips::default();
    // By family: how many moments were seen and the ones kept, the game's swings apart from its other decisions.
    let mut pools: BTreeMap<(&'static str, bool), (u64, Vec<Moment>)> = BTreeMap::new();
    let mut draw = random(name.bytes().fold(7, |h, b| h * 131 + u64::from(b)));
    for (i, &(frame, kind)) in decisions.iter().enumerate() {
        while player.frame() < frame {
            if !player.step(false).map_err(error)? {
                break;
            }
        }
        let ram = player.nes().ram();
        if (6..=9).contains(&ram[0x10]) {
            trips.see(kind);
        }
        if !swingable(ram) {
            continue;
        }
        let swung = matches!(kind, ActionKind::Sword | ActionKind::Beams);
        let blocked = ram[SWORD_BLOCKED] != 0;
        let mut here = families(&view(player.nes(), map));
        if blocked {
            here.truncate(1);
            here.iter_mut().for_each(|f| f.0 = "blocked");
        }
        for (family, id) in here {
            if !(options.only.is_empty() || options.only.iter().any(|o| o == family)) {
                continue;
            }
            let (seen, kept) = pools.entry((family, swung)).or_default();
            *seen += 1;
            let place = if kept.len() < options.per_game { kept.len() } else { draw(*seen) as usize };
            if place < options.per_game {
                let resume = decisions.get(i + 1).map_or(frame, |d| d.0) as usize;
                let moment = Moment { frame, id, resume, state: player.nes().snapshot() };
                if place == kept.len() { kept.push(moment) } else { kept[place] = moment }
            }
        }
    }
    let swung_at: Vec<&'static str> = pools.keys().filter(|k| k.1).map(|k| k.0).collect();
    for ((family, swung), (_, kept)) in &pools {
        if !swung && swung_at.contains(family) {
            continue;
        }
        for m in kept {
            core.restore(&m.state);
            let (level, room) = (core.ram()[0x10], core.ram()[0xEB]);
            let game = &inputs[m.resume.min(inputs.len())..(m.resume + SETTLED_BY as usize).min(inputs.len())];
            let tag = format!("{family}\t{:02x}\t{name}\t{}\t{level}:{room:02x}\t{}", m.id, m.frame, u8::from(*swung));
            branch(&mut core, map, game, &tag, &mut out);
        }
    }
    writeln!(out, "trips\t{name}\t{}\t{}\t{}", trips.swings, trips.there, trips.back).unwrap();
    Ok(out)
}

/// Random walks from a named state: a direction held 8 to 40 frames at a time, a moment tried after each.
fn play_state(rom: &Arc<Rom>, map: &Arc<GameMap>, state: &str, seed: u64, options: &Options) -> Result<String, String> {
    let path = format!("triforce/states/{state}.state");
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let start = zcore::state_file::decode(rom, &bytes).map_err(|e| format!("{path}: {e}"))?.machine;
    let mut core = ZCore::power_on(rom.clone());
    core.restore(&start);
    let mut walk = ZCore::power_on(rom.clone());
    let mut draw = random(seed);
    for _ in 0..600 {
        if core.ram()[MODE] == PLAY {
            break;
        }
        core.run_frame(0, false);
    }
    let room = core.ram()[0xEB];
    for _ in 0..90 + draw(60) {
        core.run_frame(0, false);
    }
    let (mut out, mut taken, mut frame) = (String::new(), HashMap::new(), 0);
    // Not every walk's first moment: some legs are walked first.
    let first = draw(30);
    for leg in 0..80 {
        let d = Direction::CARDINALS[draw(4) as usize];
        for _ in 0..8 + draw(33) {
            core.run_frame(pad(d), false);
            frame += 1;
        }
        // Hearts kept, so the walk goes on: test setup.
        let containers = core.ram()[HEARTS] >> 4;
        core.poke(HEARTS as u16, containers << 4 | containers);
        core.poke(PARTIAL as u16, if draw(2) == 0 { 0xFF } else { 0x7F });
        if core.ram()[0xEB] != room || core.ram()[MODE] != PLAY {
            break;
        }
        core.run_frame(0, false);
        if leg < first || !swingable(core.ram()) {
            continue;
        }
        for (family, id) in options.take(&view(&core, map), &mut taken, frame) {
            walk.restore(&core.snapshot());
            let level = core.ram()[0x10];
            branch(&mut walk, map, &[], &format!("{family}\t{id:02x}\t{state}#{seed}\t{frame}\t{level}:{room:02x}\t0"), &mut out);
        }
    }
    Ok(out)
}

/// The queue's progress bar (`triforce job progress`, which writes the row of the job this runs in; nothing outside one).
fn report(done: usize, total: usize) {
    println!("{done} of {total}");
    if std::env::var_os("TRIFORCE_JOB_ID").is_some() {
        let tool = std::env::var("TRIFORCE_CLI").unwrap_or_else(|_| "triforce".into());
        let args = ["job", "progress", &done.to_string(), &total.to_string(), "--unit", "games"].map(str::to_owned);
        if let Err(e) = std::process::Command::new(tool).args(args).status() {
            eprintln!("no progress reported: {e}");
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().expect("OUT.tsv"));
    let mut options = Options { per_game: 1, only: Vec::new() };
    let (mut threads, mut seeds, mut sources) = (3, 0u64, Vec::new());
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| panic!("{arg}: a value"));
        match arg.as_str() {
            "--per-game" => options.per_game = value().parse().expect("--per-game N"),
            "--only" => options.only = value().split(',').map(str::to_owned).collect(),
            "--threads" => threads = value().parse().expect("--threads N"),
            "--states" => seeds = value().parse().expect("--states SEEDS"),
            _ => sources.push(arg),
        }
    }
    let rom = Arc::new(Rom::from_ines(&test_rom::bytes().expect("the ROM")).expect("valid Zelda ROM"));
    let map = Arc::new(GameMap::builtin());
    let jobs: Vec<(String, u64)> = sources.iter().flat_map(|s| (0..seeds.max(1)).map(move |k| (s.clone(), k))).collect();
    // Each source is written as it ends, so a stopped run keeps what it finished.
    let mut file = std::fs::File::create(&out).expect("OUT.tsv");
    file.write_all(HEADER.as_bytes()).unwrap();
    let file = Mutex::new((file, 0usize));
    let taken = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = taken.fetch_add(1, Ordering::Relaxed);
                    let Some((source, seed)) = jobs.get(i) else { break };
                    let text = if seeds > 0 {
                        play_state(&rom, &map, source, *seed, &options)
                    } else {
                        play_game(&rom, &map, &PathBuf::from(source), &options)
                    };
                    let text = text.unwrap_or_else(|e| {
                        eprintln!("{e}");
                        String::new()
                    });
                    let mut file = file.lock().unwrap();
                    file.0.write_all(text.as_bytes()).unwrap();
                    file.1 += 1;
                    report(file.1, jobs.len());
                }
            });
        }
    });
}

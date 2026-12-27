//! `reward.swing_damage` (`env::swing_pay`, docs/wand-swing-study.md 5) against the game's memory: whatever the
//! monsters, their places, health and flashes, the sword and the hearts, a swing with the sword, the wand or both,
//! split or not, is paid by the health it really took off, so of two swings from one state the one that took more is
//! paid more; and nothing else pays its hits. Every swing goes through the executor's presses, the look-ahead, the
//! ledger and the critic, and on until its shot and fire are over.
//!
//! What a swing took is this file's own reading of the frames' RAM ([`Fight::blame`]): the health lost, given to the
//! weapon that touched the monster by the assembly's order and boxes, and to the swing that weapon came from. None of
//! it is the crate's code, and the expected pay is worked out from it here ([`Fight::expected`]).
//!
//! The lab: mostly a room of six Blue Goriyas or of eight Gels, the clock on (nothing moves or touches Link), the
//! monsters put where a scene wants them by RAM writes (test setup).
mod common;

use common::{MachineState, ZCore, load_named_state, open_core, or_shove};
use env::SpecialistConfig;
use env::heart_value::HeartContext;
use env::reward_track::RewardTrack;
use env::rewards::Scored;
use parking_lot::Mutex;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use zelda::actions::Form;
use zelda::enums::enemy;
use zelda::objectives::{Objective, ObjectiveKind};
use zelda::wand::{self, WandSwing};
use zelda::{Action, ActionKind, Change, Direction, GameMap, LoadOptions, LookAhead, Session, SessionCheckpoint};

type S = Session<ZCore>;
type Ram = [u8; 0x800];

const MODE: usize = 0x12;
const TIMER: usize = 0x28;
const STUN: usize = 0x3D;
/// The direction of the doorway Link is in, 0 on the floor.
const DOORWAY: usize = 0x53;
const X: usize = 0x70;
const Y: usize = 0x84;
const DIR: usize = 0x98;
const STATE: usize = 0xAC;
const TYPE: usize = 0x34F;
const SPARKLE: usize = 0x405;
const HP: usize = 0x485;
const ATTR: usize = 0x4BF;
const MASK: usize = 0x4B2;
const FLASH: usize = 0x4F0;
const STREAK: usize = 0x627;
const ITEM: usize = 0x656;
const SWORD: usize = 0x657;
const CLOCK: usize = 0x66C;
const HEARTS: usize = 0x66F;
/// Weapon object slots.
const BLADE: usize = 0x0D;
const SHOT: usize = 0x0E;
const FIRES: [usize; 2] = [0x10, 0x11];
const ROD: usize = 0x12;
const LINK: (u8, u8) = (0x78, 0x8D);
const GORIYAS: &str = "7_19w_0";
/// The room of eight Gels, whose health is 0.
const GELS: &str = "9_26e_0";
/// Zols, which split into Gels.
const ZOLS: &str = "3_7be_0";
/// The pay of one unit.
const UNIT: f64 = 0.0625;
/// The setting that decays by health taken (`env::fight`).
const BEYOND: &str = ", decay_beyond_health: true";
/// Rooms of the overworld whose monsters come back: a Zora's lake, Leevers, Peahats, Moblins, Octoroks.
const RETURNING: [&str; 5] = ["0_38s_0", "0_34s_0", "0_28s_0", "0_3ds_0", "0_44c_0"];
/// The terms that pay a hit without `reward.swing_damage`.
const HIT_TERMS: [&str; 11] = [
    "reward-hit",
    "reward-beam-hit",
    "reward-beam-distance",
    "reward-beam-kill",
    "reward-beam-timed",
    "reward-boss-hit",
    "reward-split-swing-hit",
    "reward-split-swing-second",
    "reward-split-child",
    "reward-orbiter-hit",
    "reward-clump-kill",
];

/// The weapons of a swing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum With {
    Sword,
    Wand,
    Both,
}

/// A swing ending toward `to`, split or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Move {
    with: With,
    split: bool,
    to: Direction,
}

const fn swing(with: With, to: Direction) -> Move {
    Move { with, split: false, to }
}

const fn split(with: With, to: Direction) -> Move {
    Move { with, split: true, to }
}

fn moves() -> Vec<Move> {
    let mut all = Vec::new();
    for with in [With::Sword, With::Wand, With::Both] {
        for split in [false, true] {
            all.extend(Direction::CARDINALS.map(|to| Move { with, split, to }));
        }
    }
    all
}

/// A monster by its corner from Link's, its health and its flash (`$4F0`).
type Monster = ((i32, i32), u8, u8);

#[derive(Clone, Debug)]
struct Scene {
    state: &'static str,
    sword: u8,
    book: bool,
    full: bool,
    facing: Direction,
    streak: u8,
    /// The clock is off: the monsters move, throw and hurt.
    loose: bool,
    monsters: Vec<Monster>,
}

/// Blue Goriyas round Link, healthy, the magic sword, hearts too low for a beam.
fn goriyas(facing: Direction, at: &[(i32, i32)]) -> Scene {
    let monsters = at.iter().map(|&at| (at, 15, 0)).collect();
    Scene { state: GORIYAS, sword: 3, book: false, full: false, facing, streak: 0, loose: false, monsters }
}

/// A task of every room used here that pays swings by damage, a burn in reach at `burn` blade hits.
fn config(burn: f64, more: &str) -> Arc<SpecialistConfig> {
    let text = format!(
        "name: t\nrooms: ['(7, 0x19)', '(9, 0x26)', '(1, 0x35)', '(9, 0x61)', '(2, 0x0e)', '(9, 0x52)', '(2, 0x3e)']\n\
         success: [exit-correct]\n\
         reward: {{swing_damage: {UNIT}, burn_in_reach: {burn}, beam_kill_reward: 0, beam_timed_reward: 0, \
         beam_unfired_penalty: 0{more}}}\n"
    );
    Arc::new(SpecialistConfig::from_yaml(&text, "t.yaml", Some(&GameMap::builtin())).unwrap())
}

fn objective(kind: ObjectiveKind) -> Objective {
    Objective {
        kind,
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
    }
}

/// One swing of a fight as this file saw it.
#[derive(Clone, Debug)]
struct Swung {
    /// The learner's discount of its step, and the worth of a unit in the room as it began ([`Fight::weight`]).
    discount: f64,
    weight: f64,
    /// What one hit of the blade takes.
    blade: i32,
    wand: bool,
    turned: bool,
    /// Where Link stood on the frame its shot was made.
    from: (u8, u8),
    units: i32,
    /// Burns on a monster the blade could have reached from there.
    near: i32,
    /// (frame since the fight's start, slot, type, units).
    hits: Vec<(usize, usize, u8, i32)>,
}

impl Swung {
    fn cost(&self) -> f64 {
        (if self.wand { 0.5 } else { 0.0 }) + if self.turned { 0.25 } else { 0.0 }
    }

    /// Its units as the pay counts them, a burn in reach at `burn` blade hits.
    fn worth(&self, burn: f64) -> f64 {
        f64::from(self.units) - burn * f64::from(self.blade * self.near)
    }
}

/// What Link does next.
#[derive(Clone, Copy, Debug)]
enum Do {
    Swing(Move),
    Wait,
    Walk(Direction),
    Bomb(Direction),
}

struct Lab {
    s: S,
    frames: Arc<Mutex<Vec<Ram>>>,
    /// Each room with its monsters out, by the state it is entered from.
    rooms: HashMap<&'static str, SessionCheckpoint<MachineState>>,
}

/// A fight in progress: the scene entered, its steps scored on one [`RewardTrack`].
struct Fight<'a> {
    lab: &'a mut Lab,
    track: RewardTrack,
    objective: Objective,
    /// The slots of the monsters a swing can reach.
    slots: Vec<usize>,
    swings: Vec<Swung>,
    /// The swing whose shot is in slot `$0E`, and those whose fires are in `$10` and `$11`.
    shot: Option<usize>,
    fires: [Option<usize>; 2],
    clock: usize,
    played: u32,
    discount: f64,
    /// Every step's swing terms, its whole value, and that without what a pick-up pays; brought to the first step.
    swing_pay: f64,
    whole: f64,
    less_pickups: f64,
    terms: BTreeMap<&'static str, f64>,
    steps: Vec<(Do, f64)>,
    /// Another weapon's hits are part of the scene.
    bombs: bool,
    /// The task decays by health (`reward.decay_beyond_health`), and the first monster seen in each slot ([`Fight::see`]).
    beyond: bool,
    first: [Option<(u8, i32, bool)>; 12],
    /// The Keese or Gel of a split now in each slot (0 none), and the health all of them so far came with.
    child: [u8; 12],
    split: i32,
    /// All the health the monsters lost so far, by the memory.
    lost: i32,
}

impl Lab {
    fn new() -> Option<Lab> {
        let mut s = Session::new(open_core()?, Arc::new(GameMap::builtin()));
        s.look_ahead = LookAhead::All;
        s.set_count_by_damage(true);
        let frames = Arc::new(Mutex::new(Vec::new()));
        let sink = frames.clone();
        s.set_frame_sink(Some(Box::new(move |n: &ZCore| sink.lock().push(*n.ram()))));
        Some(Lab { s, frames, rooms: HashMap::new() })
    }

    fn enter(&mut self, state: &'static str) {
        let s = &mut self.s;
        if let Some(room) = self.rooms.get(state) {
            s.resume(room);
        } else {
            let start = load_named_state(state).unwrap();
            s.load(&start, &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
            s.press(0, 240);
            self.rooms.insert(state, s.checkpoint());
        }
    }

    /// The scene's room with its monsters out and placed; the room's others in the bottom right corner.
    fn fight(&mut self, scene: &Scene, config: &Arc<SpecialistConfig>) -> Fight<'_> {
        self.enter(scene.state);
        let slots: Vec<usize> = self.s.state().enemies.iter().map(|e| usize::from(e.index)).collect();
        assert!(slots.len() >= scene.monsters.len(), "{}: {} monsters out", scene.state, slots.len());
        let mut fight = Fight::new(self, config, ObjectiveKind::Fight);
        fight.poke(&[
            // He came in by a doorway; he stands on the floor.
            (DOORWAY, 0),
            (SWORD, scene.sword),
            (usize::from(wand::INV_ROD), 1),
            (usize::from(wand::INV_BOOK), u8::from(scene.book)),
            (ITEM, wand::SLOT),
            (CLOCK, u8::from(!scene.loose)),
            // The hearts' whole byte and its fraction: full, or one of the containers short.
            (HEARTS, if scene.full { 0x77 } else { 0x74 }),
            (HEARTS + 1, 0xFF),
            (STREAK, scene.streak),
            (DIR, scene.facing.value()),
        ]);
        fight.stand(LINK);
        for (i, &slot) in slots.iter().enumerate() {
            let Some(&(at, hp, flash)) = scene.monsters.get(i) else {
                fight.put(slot, (0xD0, 0xBD));
                continue;
            };
            fight.put(slot, off(LINK, at));
            fight.poke(&[(FLASH + slot, flash)]);
            if scene.state != GELS {
                fight.poke(&[(HP + slot, hp << 4)]);
            }
        }
        // Let loose, the room's others come too.
        fight.slots = slots[..if scene.loose { slots.len() } else { scene.monsters.len() }].to_vec();
        fight
    }
}

fn off((x, y): (u8, u8), (dx, dy): (i32, i32)) -> (u8, u8) {
    ((i32::from(x) + dx) as u8, (i32::from(y) + dy) as u8)
}

/// |a - b| as the game takes it, a signed byte.
fn apart(a: u8, b: u8) -> u8 {
    (a.wrapping_sub(b) as i8).unsigned_abs()
}

/// The monster in `slot` has its middle within `reach` of `point` in `r` (asm:Obj_GetMiddle,
/// asm:Collision_TestPointsWithThresholds).
fn within(r: &Ram, slot: usize, point: (u8, u8), reach: (u8, u8)) -> bool {
    let half = if r[ATTR + slot] & 0x40 != 0 { 4 } else { 8 };
    let middle = (r[X + slot].wrapping_add(half), r[Y + slot].wrapping_add(8));
    apart(middle.0, point.0) < reach.0 && apart(middle.1, point.1) < reach.1
}

/// Thin weapon `w` in `r` touches the monster in `slot` as `m` holds it: a shot within `$0C`, a stab `$0C` across
/// Link's facing and `$10` along it (asm:Collision_CheckThinWeaponVsMonster_Thresholds).
fn thin(r: &Ram, m: &Ram, w: usize, slot: usize, stab: bool) -> bool {
    let upright = r[DIR] & 0x0C != 0;
    let point = if upright { (r[X + w].wrapping_add(6), r[Y + w].wrapping_add(8)) } else { (r[X + w].wrapping_add(8), r[Y + w].wrapping_add(6)) };
    let reach = match (stab, upright) {
        (false, _) => (0x0C, 0x0C),
        (true, true) => (0x0C, 0x10),
        (true, false) => (0x10, 0x0C),
    };
    within(m, slot, point, reach)
}

/// The blade would reach the monster in `slot` from `from`, some way Link can face: the boxes of
/// docs/wand-swing-study.md 3.1, a monster's corner less Link's (a half-width one counts 4 pixels further left).
fn in_reach(r: &Ram, slot: usize, from: (u8, u8)) -> bool {
    let half = if r[ATTR + slot] & 0x40 != 0 { 4 } else { 0 };
    let (dx, dy) = (i32::from(r[X + slot]) - half - i32::from(from.0), i32::from(r[Y + slot]) - i32::from(from.1));
    [(-26, 4, -10, 12), (-4, 26, -10, 12), (-14, 8, -25, 5), (-12, 10, -2, 28)]
        .iter()
        .any(|&(left, right, top, bottom)| (left..=right).contains(&dx) && (top..=bottom).contains(&dy))
}

impl<'a> Fight<'a> {
    fn new(lab: &'a mut Lab, config: &Arc<SpecialistConfig>, kind: ObjectiveKind) -> Fight<'a> {
        let objective = objective(kind);
        let slots = lab.s.state().enemies.iter().map(|e| usize::from(e.index)).collect();
        let track = RewardTrack::new(config.clone(), lab.s.state(), &objective).unwrap();
        Fight {
            lab,
            track,
            objective,
            slots,
            swings: Vec::new(),
            shot: None,
            fires: [None; 2],
            clock: 0,
            played: 0,
            discount: 1.0,
            swing_pay: 0.0,
            whole: 0.0,
            less_pickups: 0.0,
            terms: BTreeMap::new(),
            steps: Vec::new(),
            bombs: false,
            beyond: config.reward.decay_beyond_health,
            first: [None; 12],
            child: [0; 12],
            split: 0,
            lost: 0,
        }
    }

    fn ram(&self) -> Ram {
        *self.lab.s.nes().ram()
    }

    fn poke(&mut self, values: &[(usize, u8)]) {
        for &(addr, value) in values {
            self.lab.s.nes_mut().poke(addr as u16, value);
        }
        self.lab.s.apply_ram(&[]);
    }

    /// The monster in `slot` at `at`, neither shoved nor flashing.
    fn put(&mut self, slot: usize, at: (u8, u8)) {
        self.poke(&[(X + slot, at.0), (Y + slot, at.1), (0xC0 + slot, 0), (0xD3 + slot, 0), (FLASH + slot, 0)]);
    }

    /// Link at `at`, on the grid, his hands free.
    fn stand(&mut self, at: (u8, u8)) {
        self.poke(&[(X, at.0), (Y, at.1), (0x394, 0), (DOORWAY, 0), (FLASH, 0), (0xC0, 0), (0xD3, 0)]);
    }

    /// Notes the first monster of every slot: its type, the most health it was seen with (one at the least), and whether
    /// it is gone. A Vire's Keese and a Zol's Gel are none: they add the health they appear with.
    fn see(&mut self) {
        let r = self.ram();
        for slot in 1..0xC {
            let id = r[TYPE + slot];
            let there = (1..0x49).contains(&id) && !(0x10..0x14).contains(&r[SPARKLE + slot]);
            let health = i32::from(r[HP + slot] >> 4).max(1);
            let child = if there && [0x1C, 0x14].contains(&id) { id } else { 0 };
            if child != 0 && self.child[slot] != child {
                self.split += health;
            }
            self.child[slot] = child;
            match &mut self.first[slot] {
                Some(m) if there && !m.2 && m.0 == id => m.1 = m.1.max(health),
                Some(m) => m.2 = true,
                none if there && ![0x1C, 0x14].contains(&id) => *none = Some((id, health, false)),
                _ => {}
            }
        }
    }

    /// What a unit is worth in the room as the next swing begins: 4 with a boss, Patra only once none of her children is
    /// left; 1 with a worm; else the decay, 1 for the first nine swings that hit in it and halved with each after, times
    /// 3 where Patra or her children circle and the task is no fight, until four of the children were hit.
    fn weight(&self) -> f64 {
        let r = self.ram();
        let alive = |kinds: &[u8]| (1..0xC).any(|s| kinds.contains(&r[TYPE + s]) && r[SPARKLE + s] < 0x10);
        let bosses = [0x18, 0x31, 0x32, 0x33, 0x34, 0x38, 0x39, 0x3C, 0x3D, 0x3E, 0x42, 0x43, 0x44, 0x45];
        if alive(&bosses) || (alive(&[0x47, 0x48]) && !alive(&[0x25, 0x26])) {
            return 4.0;
        }
        if alive(&[0x3A, 0x3B, 0x41]) {
            return 1.0;
        }
        let hits = self.swings.iter().filter(|s| s.units > 0).count() as i32;
        let mut decay = 0.5f64.powi((hits - 8).max(0));
        if self.beyond {
            // By health: what was taken of all that came in, then half with every hit of the blade.
            let came: i32 = self.split + self.first.iter().flatten().map(|m| m.1).sum::<i32>();
            let taken = self.lost;
            let blade = f64::from([4, 1, 2, 4][usize::from(r[SWORD])]);
            decay = if taken < came || taken == 0 { 1.0 } else { 0.5f64.powf(1.0 + f64::from(taken - came) / blade) };
        }
        let children: usize = self
            .swings
            .iter()
            .map(|s| s.hits.iter().filter(|h| matches!(h.2, 0x25 | 0x26)).map(|h| h.1).collect::<BTreeSet<_>>().len())
            .sum();
        let circled = alive(&[0x25, 0x26, 0x47, 0x48]) && self.objective.kind != ObjectiveKind::Fight;
        if circled && children < 4 { 3.0 * decay } else { decay }
    }

    fn step(&mut self, what: Do) -> (Change, Vec<(&'static str, f64)>) {
        let before = self.ram();
        self.see();
        let weight = self.weight();
        self.lab.frames.lock().clear();
        let s = &mut self.lab.s;
        let change = match what {
            // The wand alone with the sword free: no action's, the study's control.
            Do::Swing(Move { with: With::Wand, split, to }) => s.swing_wand(WandSwing { direction: to, sword: false, split }),
            Do::Swing(mv) => {
                let kind = if s.state().are_beams_available() { ActionKind::Beams } else { ActionKind::Sword };
                let form = match (mv.with == With::Both, mv.split) {
                    (false, false) => Form::Plain,
                    (false, true) => Form::Split,
                    (true, false) => Form::Wand,
                    (true, true) => Form::WandSplit,
                };
                s.act(Action { kind, direction: mv.to, duration: 0, form })
            }
            Do::Wait => s.act(or_shove(s.state(), Action::new(ActionKind::Wait, Direction::S, 16).unwrap())),
            Do::Walk(way) => s.act(or_shove(s.state(), Action::new(ActionKind::Move, way, 16).unwrap())),
            Do::Bomb(way) => s.act(Action::new(ActionKind::Bomb, way, 0).unwrap()),
        }
        .unwrap();
        if matches!(what, Do::Swing(_)) {
            self.swings.push(Swung {
                discount: self.discount,
                weight,
                blade: [0, 1, 2, 4][usize::from(before[SWORD])],
                wand: change.wand.is_some(),
                turned: change.split.as_ref().is_some_and(|s| s.play.turn.is_some()),
                from: (before[X], before[Y]),
                units: 0,
                near: 0,
                hits: Vec::new(),
            });
        }
        let lost = self.lost;
        let frames = std::mem::take(&mut *self.lab.frames.lock());
        let mut last = before;
        for r in frames {
            if ![5, 9, 0xB].contains(&r[MODE]) {
                break;
            }
            self.blame(&last, &r, matches!(what, Do::Swing(_)));
            self.clock += 1;
            last = r;
        }
        let state = self.lab.s.state().clone();
        let heart = HeartContext { values: None, step: None, next: None, clips: false };
        let scored = self.track.step(state.game_map(), &change, &state, &self.objective, &heart).unwrap();
        let Scored { rewards, .. } = scored;
        let terms: Vec<(&'static str, f64)> = rewards.terms().collect();
        for &(name, value) in &terms {
            assert!(self.bombs || !HIT_TERMS.contains(&name), "{name} {value} on {what:?}: a swing's hit paid twice");
            *self.terms.entry(name).or_default() += self.discount * value;
            if name.contains("-swing-") {
                self.swing_pay += self.discount * value;
            }
        }
        let gained: f64 = terms.iter().filter(|(name, _)| name.starts_with("reward-gained-")).map(|(_, v)| v).sum();
        self.whole += self.discount * rewards.value();
        self.less_pickups += self.discount * (rewards.value() - gained);
        let paid: f64 = terms.iter().filter(|(name, _)| name.contains("-swing-")).map(|(_, v)| v / UNIT).sum();
        self.steps.push((what, paid));
        self.discount *= 0.99f64.powf(f64::from(change.frames) / 8.0);
        self.played += change.frames;
        // What decays a room by health: the step's own report of what landed, against the memory's losses.
        let landed: i32 = change.observed.enemies_hit.iter().map(|&(_, units)| units.max(1)).sum();
        assert!(!self.beyond || landed == self.lost - lost, "{what:?}: {landed} landed, the memory lost {}", self.lost - lost);
        (change, terms)
    }

    /// The health lost from frame `a` to `b`, to the swings that took it: the weapons near the monster on either frame
    /// whose damages add up to it, in the order the game tests them (shot, fires, blade, rod:
    /// asm:Collision_CheckMonsterVsWeaponsAndLink), the last of them what is left of a kill. `swings`: the step is the
    /// last swing's own.
    fn blame(&mut self, a: &Ram, b: &Ram, swings: bool) {
        let now = swings.then(|| self.swings.len() - 1);
        let state = |r: &Ram, w: usize| r[STATE + w];
        let enters = |w: usize, s: u8| state(b, w) == s && state(a, w) != s;
        let rod_out = enters(ROD, 0x33);
        if let Some(i) = now.filter(|_| rod_out || enters(BLADE, 3)) {
            self.swings[i].from = (b[X], b[Y]);
        }
        // A magic shot that ends on the frame it is made leaves its slot empty and its place in it.
        let point_blank = rod_out && state(b, SHOT) == 0 && state(a, SHOT) != 0x80;
        let jumped = apart(a[X + SHOT], b[X + SHOT]) > 3 || apart(a[Y + SHOT], b[Y + SHOT]) > 3;
        let ending = self.shot;
        if point_blank || (state(b, SHOT) != 0 && (state(a, SHOT) == 0 || enters(SHOT, 0x80) || jumped)) {
            self.shot = now;
        }
        for (i, w) in FIRES.into_iter().enumerate() {
            let moved = (a[X + w], a[Y + w]) != (b[X + w], b[Y + w]);
            if state(b, w) == wand::FIRE_STATE && (state(a, w) != wand::FIRE_STATE || moved) {
                self.fires[i] = if point_blank { now } else { ending };
            }
        }
        for slot in self.slots.clone() {
            let id = a[TYPE + slot];
            if id == 0 || id == 0x5D || a[SPARKLE + slot] != 0 {
                continue;
            }
            let hp = |r: &Ram| i32::from(r[HP + slot] >> 4);
            let died = b[TYPE + slot] == 0x5D || (b[TYPE + slot] == id && b[SPARKLE + slot] >= 0x10);
            let mut left = if died {
                hp(a).max(1)
            } else if b[TYPE + slot] == id {
                hp(a) - hp(b)
            } else {
                0
            };
            if left <= 0 {
                continue;
            }
            self.lost += left;
            // (owner, units, a burn, touching as the frame ends) of each weapon near it on either frame, in the order the
            // game tests them. Aquamentus stands in the fire unhurt: his mask holds what can't hurt him.
            let near = |live: &dyn Fn(&Ram) -> bool, touch: &dyn Fn(&Ram, &Ram) -> bool| {
                let any = [a, b].into_iter().any(|w| live(w) && (touch(w, a) || touch(w, b)));
                any.then(|| live(b) && touch(b, b))
            };
            let blade = [0, 1, 2, 4][usize::from(b[SWORD])];
            let mut by: Vec<(Option<usize>, i32, bool, bool)> = Vec::new();
            // A beam that spreads (state bit 0) hits nothing; one that hits spreads from that frame on. A shot that ends on
            // the monster leaves its place behind; one just made, over a spreading beam or not, has none on the frame before.
            let (was, is) = (state(a, SHOT), state(b, SHOT));
            let flew = was != 0 && was & 1 == 0;
            let hits = flew || point_blank || is == 0x80 || is == 0x10 || (was == 0 && is != 0);
            let flies = |r: &Ram| hits && (flew || std::ptr::eq(r, b));
            if let Some(close) = near(&flies, &|w, m| thin(w, m, SHOT, slot, false)) {
                let magic = point_blank || state(a, SHOT) == 0x80 || state(b, SHOT) == 0x80;
                by.push((self.shot, if magic { 2 } else { blade }, false, close));
            }
            for (i, w) in FIRES.into_iter().enumerate() {
                let centre = |r: &Ram| (r[X + w].wrapping_add(8), r[Y + w].wrapping_add(8));
                if let Some(close) = near(&|r| state(r, w) == 0x13, &|w, m| within(m, slot, centre(w), (0x18, 0x18))) {
                    by.push((None, 4, false, close));
                } else if b[MASK + slot] & 0x20 == 0
                    && let Some(close) = near(&|r| state(r, w) >= 0x20, &|w, m| within(m, slot, centre(w), (0x0E, 0x0E)))
                {
                    by.push((self.fires[i], 1, true, close));
                }
            }
            if let Some(close) = near(&|r| state(r, BLADE) == 2, &|w, m| thin(w, m, BLADE, slot, true)) {
                by.push((now, blade, false, close));
            }
            if let Some(close) = near(&|r| state(r, ROD) >= 0x30, &|w, m| thin(w, m, ROD, slot, true)) {
                by.push((now, 2, false, close));
            }
            if by.is_empty() {
                // A boss's own boxes: the swing that is out.
                by.push((now.or(self.shot), left, false, true));
            }
            // Every weapon that touches lands: those of a monster that lives add up to its loss, of the choices that do
            // the one with the fewest that don't touch it at the end, the most that do, the first tested.
            let sum = |c: u32| by.iter().enumerate().filter(|(i, _)| c >> i & 1 != 0).map(|(_, w)| w.1).sum::<i32>();
            let count = |c: u32, close: bool| (0..by.len()).filter(|&i| c >> i & 1 != 0 && by[i].3 == close).count();
            let all = (1u32 << by.len()) - 1;
            let close = (0..by.len()).filter(|&i| by[i].3).fold(0, |c, i| c | 1 << i);
            let landed = if died {
                if close != 0 { close } else { all }
            } else {
                let key = |&c: &u32| (count(c, false), by.len() - count(c, true), c.trailing_zeros());
                (1..=all).filter(|&c| sum(c) == left).min_by_key(key).unwrap_or(all)
            };
            let by: Vec<_> = by.into_iter().enumerate().filter(|(i, _)| landed >> i & 1 != 0).map(|(_, w)| w).collect();
            let last = by.len() - 1;
            for (n, (owner, units, burn, _)) in by.into_iter().enumerate() {
                let units = if n == last { left } else { units.min(left) };
                left -= units;
                if let Some(i) = owner.filter(|_| units > 0) {
                    let swung = &mut self.swings[i];
                    swung.units += units;
                    swung.near += i32::from(burn && in_reach(b, slot, swung.from));
                    swung.hits.push((self.clock, slot, id, units));
                }
            }
        }
    }

    /// Steps of `what` until every shot and fire is over and `frames` frames were played since the fight began, or the
    /// room is left.
    fn rest(&mut self, frames: u32, mut what: impl FnMut() -> Do) {
        while self.played < frames || !self.lab.s.ledger().predictions().is_empty() {
            assert!(self.played < 2_000, "never over");
            let (change, _) = self.step(what());
            if change.entered_room() || change.state.game_over() {
                break;
            }
        }
        assert!(self.lab.s.ledger().predictions().is_empty(), "the shots and the fires are over");
    }

    /// The pay of the fight's swings by this file's count of what each took: its units, each worth 4 / the blade's of the
    /// magic sword's, less its costs, by the room's weight as it began, each on its own step.
    fn expected(&self, burn: f64) -> f64 {
        let pay = |s: &Swung| s.worth(burn) * 4.0 / f64::from(s.blade) - s.cost();
        self.swings.iter().map(|s| s.discount * UNIT * s.weight * pay(s)).sum()
    }

    fn check(&self, burn: f64) -> Result<(), String> {
        let want = self.expected(burn);
        if (self.swing_pay - want).abs() < 1e-9 {
            return Ok(());
        }
        let paid: Vec<_> = self.terms.iter().filter(|(n, _)| n.contains("-swing-")).collect();
        let sums = format!("paid {:.4} units, took {:.4}", self.swing_pay / UNIT, want / UNIT);
        Err(format!("{sums}: {:?}\n{paid:?}\nunits paid by step: {:.3?}", self.swings, self.steps))
    }
}

/// The scenes of docs/wand-swing-study.md 3.2 and a few more, played: what each swing takes, that it is paid that, on the
/// step it is made as far as the look-ahead sees, and the same in all where nobody looks ahead for shots (evaluation).
/// (One each side takes the wand's split 4 with the monsters pinned, two each side and one above both weapons' 26: here
/// the shot also catches one the swing shoved, as its flash ends.)
#[test]
fn the_worked_scenes() {
    use Direction::{E, N, S, W};
    use With::{Both, Sword, Wand};
    let Some(mut lab) = Lab::new() else { return };
    let four = [(-16, 0), (-16, 8), (16, 0), (16, 8), (0, -16)];
    let table: Vec<(&str, Scene, Vec<(Move, i32)>)> = vec![
        ("up, one ahead", goriyas(N, &[(0, -16)]), vec![(swing(Sword, N), 4), (swing(Both, N), 2)]),
        ("left, one ahead and higher", goriyas(W, &[(-14, -8)]), vec![(swing(Sword, W), 4), (swing(Both, W), 2)]),
        ("right, the same mirrored", goriyas(E, &[(14, -8)]), vec![(swing(Sword, E), 4), (swing(Both, E), 6)]),
        ("right, one ahead, one above", goriyas(E, &[(16, 0), (0, -16)]), vec![(swing(Sword, E), 4), (swing(Both, E), 8)]),
        ("down, one ahead, one behind", goriyas(S, &[(0, 16), (0, -16)]), vec![(swing(Sword, S), 4), (swing(Both, S), 8)]),
        ("two each side, one above", goriyas(W, &four), vec![(split(Sword, E), 16), (split(Both, E), 28)]),
        ("one each side", goriyas(W, &[(-16, 0), (16, 0)]), vec![(split(Sword, E), 8), (split(Wand, E), 6)]),
        ("one above, one below", goriyas(N, &[(0, -16), (0, 16)]), vec![(split(Sword, S), 8), (split(Both, S), 8)]),
        (
            "full hearts, one near, one far",
            Scene { full: true, ..goriyas(E, &[(16, 0), (64, 0)]) },
            vec![(swing(Sword, E), 8), (swing(Both, E), 8)],
        ),
        (
            "a monster two weapons kill",
            Scene { sword: 1, monsters: vec![((16, 0), 2, 0)], ..goriyas(E, &[]) },
            vec![(swing(Sword, E), 1), (swing(Both, E), 2)],
        ),
        ("one far, the book held", Scene { book: true, ..goriyas(E, &[(48, 0)]) }, vec![(swing(Both, E), 4)]),
        ("nothing in reach", goriyas(E, &[(0, 60)]), vec![(swing(Sword, E), 0), (swing(Both, E), 0)]),
    ];
    let config = config(0.0, "");
    for (name, scene, plays) in &table {
        for &(mv, units) in plays {
            for look_ahead in [LookAhead::All, LookAhead::Bombs] {
                lab.s.look_ahead = look_ahead;
                let mut f = lab.fight(scene, &config);
                let (_, first) = f.step(Do::Swing(mv));
                f.rest(160, || Do::Wait);
                let s = &f.swings[0];
                assert_eq!(s.units, units, "{name}: {mv:?} takes {:?}", s.hits);
                f.check(0.0).unwrap_or_else(|e| panic!("{name}: {mv:?}, {look_ahead:?}: {e}"));
                assert_eq!((s.wand, s.turned), (mv.with != Sword, mv.split), "{name}: {mv:?}");
                if look_ahead == LookAhead::All {
                    let missed = first.iter().any(|(n, _)| *n == "penalty-attack-miss");
                    assert_eq!(missed, units == 0, "{name}: {mv:?}: {first:?}");
                }
            }
        }
    }
}

fn random_scene(rng: &mut ChaCha8Rng) -> Scene {
    let gels = rng.random_range(0..8) == 0;
    let near = rng.random_range(0..4) != 0;
    let monsters = (0..rng.random_range(0..=if gels { 8 } else { 6 }))
        .map(|_| {
            let at = if near {
                (rng.random_range(-40..=40), rng.random_range(-40..=40))
            } else {
                (rng.random_range(-0x50..=0x50), rng.random_range(-0x2E..=0x2E))
            };
            let flash = if rng.random_range(0..3) == 0 { rng.random_range(1..=0x10) } else { 0 };
            (at, if gels { 0 } else { rng.random_range(1..=9) }, flash)
        })
        .collect();
    Scene {
        state: if gels { GELS } else { GORIYAS },
        sword: rng.random_range(1..=3),
        book: rng.random_range(0..2) == 0,
        full: rng.random_range(0..2) == 0,
        facing: Direction::CARDINALS[rng.random_range(0..4)],
        streak: rng.random_range(0..3),
        loose: false,
        monsters,
    }
}

/// `work(lab, seed)` for every seed below `seeds`, on up to 8 threads, a lab each; what it says is wrong, by seed: `most` of
/// them at the most.
fn on_threads(seeds: u64, most: usize, work: impl Fn(&mut Lab, u64) -> Vec<String> + Sync) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8)) as u64;
    let wrong: Mutex<BTreeMap<u64, String>> = Mutex::new(BTreeMap::new());
    std::thread::scope(|scope| {
        for t in 0..threads {
            let (wrong, work) = (&wrong, &work);
            scope.spawn(move || {
                let Some(mut lab) = Lab::new() else { return };
                for seed in (t..seeds).step_by(threads as usize) {
                    let said = work(&mut lab, seed);
                    if !said.is_empty() {
                        wrong.lock().insert(seed, said.join("\n  "));
                    }
                }
            });
        }
    });
    let wrong = wrong.into_inner();
    let shown: Vec<String> = wrong.iter().take(5).map(|(seed, said)| format!("seed {seed}: {said}")).collect();
    assert!(wrong.len() <= most, "{} of {seeds} wrong:\n{}", wrong.len(), shown.join("\n"));
}

/// `scenes` random scenes, `each` of the 24 swings played in each, a burn in reach at `burn` blade hits: every one is
/// paid what it took, and of any two the one that took more is paid more (with a price on burns in reach: more after
/// it), in all of its steps' rewards together. One thing is left out of those with the monsters held, what a pick-up
/// pays: a drop of the monster killed can fall on Link. With `loose` monsters pairs are only counted, by the term that
/// turned them: a hit on Link or a step costs what it costs, whatever the swing took.
fn random_scenes(scenes: u64, each: usize, loose: bool, burn: f64) {
    let config = config(burn, "");
    let totals = Mutex::new((0u64, 0u64, 0u64, 0u64));
    let turned: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());
    on_threads(scenes, 0, |lab, seed| {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let scene = Scene { loose, ..random_scene(&mut rng) };
        let mut left = moves();
        let mut said = Vec::new();
        /// A swing played: its worth, its whole pay, that without pick-ups, and every term.
        type Played = (Move, f64, f64, f64, BTreeMap<&'static str, f64>);
        let mut runs: Vec<Played> = Vec::new();
        let (mut pairs, mut hits, mut near) = (0, 0, 0);
        for _ in 0..each {
            let mv = left.swap_remove(rng.random_range(0..left.len()));
            let mut walk = ChaCha8Rng::seed_from_u64(seed);
            let mut f = lab.fight(&scene, &config);
            f.step(Do::Swing(mv));
            let way = || Do::Walk(Direction::CARDINALS[walk.random_range(0..4)]);
            if loose { f.rest(160, way) } else { f.rest(160, || Do::Wait) }
            if let Err(e) = f.check(burn) {
                said.push(format!("{scene:?}\n  {mv:?}: {e}"));
            }
            hits += u64::from(f.swings[0].units > 0);
            near += f.swings[0].near.unsigned_abs() as u64;
            runs.push((mv, f.swings[0].worth(burn), f.whole, f.less_pickups, std::mem::take(&mut f.terms)));
        }
        for (i, x) in runs.iter().enumerate() {
            for y in &runs[..i] {
                let (more, less) = if x.1 > y.1 { (x, y) } else { (y, x) };
                pairs += u64::from(more.1 != less.1);
                if more.1 == less.1 || more.2 > less.2 {
                    continue;
                }
                let gap = |n: &str| less.4.get(n).unwrap_or(&0.0) - more.4.get(n).unwrap_or(&0.0);
                let names = more.4.keys().chain(less.4.keys()).copied();
                *turned.lock().entry(names.max_by(|a, b| gap(a).total_cmp(&gap(b))).unwrap_or("nothing")).or_default() += 1;
                if !loose && more.3 <= less.3 {
                    said.push(format!("{scene:?}\n  {more:?}\n  takes more, is paid less than\n  {less:?}"));
                }
            }
        }
        let mut total = totals.lock();
        *total = (total.0 + runs.len() as u64, total.1 + hits, total.2 + pairs, total.3 + near);
        said
    });
    let (runs, hits, pairs, near) = *totals.lock();
    let turned = turned.lock();
    println!("{scenes} scenes, burn {burn}, loose {loose}: {runs} swings, {hits} took health, {near} burns in reach");
    println!("  {pairs} pairs differ; turned by another term: {turned:?}");
}

#[test]
fn more_damage_is_always_paid_more() {
    random_scenes(250, 6, false, 0.0);
}

/// The same with the fire at its price: what a swing is paid is its damage less a blade hit for every burn in reach.
#[test]
fn more_damage_is_paid_more_after_the_fires_price() {
    random_scenes(250, 6, false, 1.0);
}

/// The monsters move, throw and hurt, and Link walks about while the shot flies and the fire burns: what the look-ahead
/// saw is often not what comes. Every swing is paid what it took all the same.
#[test]
fn a_swing_among_moving_monsters_is_paid_what_it_took() {
    random_scenes(150, 4, true, 1.0);
}

/// `scenes` random scenes of three to five swings one after another on one episode, up to two waits between, the last
/// ones' shots and fires still out: each is paid what it took, on its own step. In half of the scenes the monsters are
/// healthy, the book is held and every monster is back in its place before each swing, so that fires still stand where
/// the next swing lands. `more`: further settings; with [`BEYOND`] every monster is back alive and healed before each
/// swing, so that Link takes more than the room came in with.
fn swings_in_a_row(scenes: u64, more: &str) {
    let config = config(1.0, more);
    let worn = AtomicU32::new(0);
    // A monster set alive again under a shot in flight is hit by what no look-ahead saw: 6 of 10,000 rows, and 9 without the
    // decay by health.
    let most = if more.is_empty() { 0 } else { scenes as usize / 1000 };
    on_threads(scenes, most, |lab, seed| {
        let mut rng = ChaCha8Rng::seed_from_u64(1_000_000 + seed);
        let (loose, back) = (seed % 2 == 1, seed % 4 < 2);
        let mut scene = Scene { loose, ..random_scene(&mut rng) };
        if back {
            scene.book = true;
            scene.monsters.iter_mut().for_each(|m| m.1 = 15);
        }
        if !more.is_empty() {
            scene.monsters.iter_mut().for_each(|m| m.1 = m.1.min(3));
        }
        let mut f = lab.fight(&scene, &config);
        let mut kinds = Vec::new();
        if !more.is_empty() {
            // The scene's own monsters alone are what the room came in with.
            f.slots.truncate(scene.monsters.len());
            let there = f.ram();
            let others: Vec<usize> = (1..0xC).filter(|s| !f.slots.contains(s) && there[TYPE + s] != 0).collect();
            for slot in others {
                f.poke(&[(TYPE + slot, 0)]);
            }
            kinds = f.slots.iter().map(|s| there[TYPE + s]).collect();
        }
        for _ in 0..rng.random_range(3..=5) + if more.is_empty() { 0 } else { 5 } {
            // So many hits from what comes back would kill him, and the episode with him.
            let hearts = f.ram()[HEARTS];
            if !more.is_empty() && hearts & 0xF < 3 {
                f.poke(&[(HEARTS, hearts & 0xF0 | 3)]);
            }
            // The dead come back in their slots, the hurt are healed.
            for (i, &kind) in kinds.iter().enumerate() {
                let slot = f.slots[i];
                // Already set up (asm:ObjUninitialized): else the game gives it its health again inside the step.
                f.poke(&[(TYPE + slot, kind), (SPARKLE + slot, 0), (0x492 + slot, 0)]);
                if scene.state != GELS {
                    f.poke(&[(HP + slot, scene.monsters[i].1 << 4)]);
                }
            }
            for (i, m) in scene.monsters.iter().enumerate().filter(|_| back) {
                let (slot, r) = (f.slots[i], f.ram());
                if r[TYPE + slot] != 0 && r[SPARKLE + slot] == 0 {
                    f.put(slot, off(LINK, m.0));
                }
            }
            let mv = moves()[rng.random_range(0..24)];
            f.step(Do::Swing(mv));
            for _ in 0..rng.random_range(0..=2) {
                f.step(Do::Wait);
            }
            worn.fetch_add(u32::from(f.beyond && f.weight() < 1.0), Ordering::Relaxed);
        }
        f.rest(0, || Do::Wait);
        f.check(1.0).err().map(|e| format!("{scene:?}\n  {e}")).into_iter().collect()
    });
    let worn = worn.into_inner();
    println!("{scenes} rows{more}: {worn} times a swing began in a decay by health");
    assert!(more.is_empty() || u64::from(worn) > scenes / 4, "{worn}");
}

#[test]
fn swings_in_a_row_are_each_paid_what_they_took() {
    swings_in_a_row(200, "");
    swings_in_a_row(200, BEYOND);
}

// The full runs, a quarter of a million swings in four parts, by hand: `cargo test -p env --release --test swing_damage
// at_length -- --ignored`.

#[test]
#[ignore = "72,000 swings"]
fn more_damage_is_always_paid_more_at_length() {
    random_scenes(3_000, 24, false, 0.0);
}

#[test]
#[ignore = "72,000 swings"]
fn more_damage_is_paid_more_after_the_fires_price_at_length() {
    random_scenes(3_000, 24, false, 1.0);
}

#[test]
#[ignore = "72,000 swings"]
fn a_swing_among_moving_monsters_at_length() {
    random_scenes(3_000, 24, true, 1.0);
}

#[test]
#[ignore = "40,000 swings"]
fn swings_in_a_row_at_length() {
    swings_in_a_row(10_000, "");
    swings_in_a_row(10_000, BEYOND);
}

/// Past the ninth swing that hits in a room each is worth half the one before.
#[test]
fn a_rooms_swings_are_worth_less_with_every_hit() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    let mut f = lab.fight(&goriyas(Direction::E, &[(16, 0)]), &config);
    for _ in 0..12 {
        let slot = f.slots[0];
        f.put(slot, off(LINK, (16, 0)));
        f.poke(&[(HP + slot, 0xF0)]);
        f.step(Do::Swing(swing(With::Sword, Direction::E)));
        f.step(Do::Wait);
    }
    let weights: Vec<f64> = f.swings.iter().map(|s| s.weight).collect();
    assert_eq!(weights, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.25, 0.125]);
    f.check(1.0).unwrap_or_else(|e| panic!("{e}"));
}

/// `reward.decay_beyond_health`: six Blue Goriyas and the wooden sword, thirty hits and more, one after another till the
/// last is dead. Every one is paid in full, the last as the first; without the setting all but the first nine decay.
#[test]
fn a_long_fights_last_monster_pays_as_its_first() {
    let Some(mut lab) = Lab::new() else { return };
    for (more, full) in [(BEYOND, true), ("", false)] {
        let config = config(1.0, more);
        lab.enter(GORIYAS);
        let mut f = Fight::new(&mut lab, &config, ObjectiveKind::Fight);
        f.poke(&[(DOORWAY, 0), (SWORD, 1), (CLOCK, 1), (HEARTS, 0x74), (HEARTS + 1, 0xFF), (DIR, 1)]);
        f.stand(LINK);
        let alive = |r: &Ram, s: usize| ![0, 0x5D].contains(&r[TYPE + s]) && r[SPARKLE + s] == 0;
        for slot in f.slots.clone() {
            while alive(&f.ram(), slot) {
                assert!(f.swings.len() < 60, "{:?}", f.swings);
                f.put(slot, off(LINK, (16, 0)));
                f.stand(LINK);
                f.step(Do::Swing(swing(With::Sword, Direction::E)));
                f.step(Do::Wait);
            }
        }
        f.rest(0, || Do::Wait);
        f.check(1.0).unwrap_or_else(|e| panic!("{e}"));
        let hits: Vec<f64> = f.swings.iter().filter(|s| s.units > 0).map(|s| s.weight).collect();
        assert!(hits.len() > 20 && f.slots.iter().all(|&s| !alive(&f.ram(), s)), "{hits:?}");
        assert_eq!(hits.iter().all(|&w| w == 1.0), full, "{hits:?}");
    }
}

/// The same setting where monsters split: a room of Zols and the wooden sword, every Zol and every Gel it splits into
/// killed one after another. The last Gel is paid as the first Zol.
#[test]
fn a_room_of_zols_is_paid_in_full_to_the_last_gel() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, BEYOND);
    lab.enter(ZOLS);
    let mut f = Fight::new(&mut lab, &config, ObjectiveKind::Fight);
    // A Gel takes any slot.
    f.slots = (1..0xC).collect();
    f.poke(&[(DOORWAY, 0), (SWORD, 1), (CLOCK, 1), (HEARTS, 0x74), (HEARTS + 1, 0xFF), (DIR, 1)]);
    let up = |r: &Ram| (1..0xC).find(|&s| [0x13, 0x14].contains(&r[TYPE + s]) && r[SPARKLE + s] == 0);
    let mut gels = BTreeSet::new();
    while let Some(slot) = up(&f.ram()) {
        assert!(f.swings.len() < 60, "{:?}", f.swings);
        if f.ram()[TYPE + slot] == 0x14 {
            gels.insert(f.swings.len());
        }
        f.put(slot, off(LINK, (16, 0)));
        f.stand(LINK);
        f.step(Do::Swing(swing(With::Sword, Direction::E)));
        f.step(Do::Wait);
    }
    f.rest(0, || Do::Wait);
    f.check(1.0).unwrap_or_else(|e| panic!("{e}"));
    let hits: Vec<f64> = f.swings.iter().filter(|s| s.units > 0).map(|s| s.weight).collect();
    assert!(gels.len() >= 4 && hits.iter().all(|&w| w == 1.0), "{} swings at Gels, {hits:?}", gels.len());
}

/// The same setting where monsters come back, in rooms of the overworld fought on and on in one episode with everything
/// loose: the Zora up again, and each time the room is empty the whole of it entered anew. What comes after the first wave
/// pays less in all than one hit more, however long Link stays.
#[test]
fn what_comes_back_pays_no_more_than_a_hit_beyond_the_first_wave() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, BEYOND);
    for state in RETURNING {
        let mut rng = ChaCha8Rng::seed_from_u64(23);
        lab.enter(state);
        let mut f = Fight::new(&mut lab, &config, ObjectiveKind::Fight);
        f.slots = (1..0xC).collect();
        let (mut waves, mut quiet) = (1, 0);
        while f.swings.len() < 400 && waves < 5 {
            f.poke(&[(DOORWAY, 0), (SWORD, 3), (HEARTS, 0xF8), (HEARTS + 1, 0xFF)]);
            let enemies = &f.lab.s.state().enemies;
            let up = enemies.iter().find(|e| e.is_active() && !e.is_dying());
            let Some((x, y)) = up.map(|e| (e.position.x as u8, e.position.y as u8)) else {
                quiet += 1;
                if enemies.is_empty() || quiet > 40 {
                    f.lab.enter(state);
                    (waves, quiet) = (waves + 1, 0);
                } else {
                    f.step(Do::Wait);
                }
                continue;
            };
            quiet = 0;
            let (to, behind) = [
                (Direction::N, (0, 14)),
                (Direction::S, (0, -14)),
                (Direction::W, (14, 0)),
                (Direction::E, (-14, 0)),
            ][rng.random_range(0..4)];
            let at = off((x, y), behind);
            f.stand((at.0.clamp(0x18, 0xD8), (at.1.clamp(0x4D, 0xC5) & 0xF8) | 5));
            let (change, _) = f.step(Do::Swing(swing(With::Sword, to)));
            if change.entered_room() || change.state.game_over() {
                f.lab.enter(state);
                waves += 1;
            }
        }
        let came: i32 = f.first.iter().flatten().map(|m| m.1).sum();
        let taken: i32 = f.swings.iter().map(|s| s.units).sum();
        let paid: f64 = f.steps.iter().map(|(_, paid)| paid).sum();
        println!("{state}: came in with {came}, {taken} taken in {} swings and {waves} waves: paid {paid:.2}", f.swings.len());
        assert!(taken > 2 * came, "{state}: {taken} taken of {came}: too little came back");
        // The hit that crosses the line is paid whole; from there a half, a quarter and so on of a hit.
        assert!(paid < f64::from(came) + 8.0 && paid > f64::from(came) - 1.0, "{state}: {paid} paid for {came}");
        f.check(1.0).unwrap_or_else(|e| panic!("{state}: {e}"));
    }
}

/// Aquamentus, free and spitting: a unit is worth 4 while he lives, swing after swing, whatever the count of hits.
#[test]
fn a_bosss_room_pays_four_times() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    lab.enter("1_35s_0");
    let mut f = Fight::new(&mut lab, &config, ObjectiveKind::Fight);
    f.poke(&[(SWORD, 3), (usize::from(wand::INV_ROD), 1), (usize::from(wand::INV_BOOK), 1), (ITEM, wand::SLOT)]);
    let boss = f.slots[0];
    for _ in 0..16 {
        let r = f.ram();
        f.stand((r[X + boss].wrapping_sub(rng.random_range(16..=40)) & 0xF8, 0x85));
        f.poke(&[(HP + boss, 0xF0), (HEARTS, [0xFF, 0xF8][rng.random_range(0..2)]), (HEARTS + 1, 0xFF)]);
        let with = [With::Sword, With::Wand, With::Both][rng.random_range(0..3)];
        f.step(Do::Swing(Move { with, split: rng.random_range(0..4) == 0, to: Direction::E }));
        f.step(Do::Wait);
    }
    f.rest(0, || Do::Wait);
    assert!(f.swings.iter().all(|s| s.weight == 4.0));
    assert!(f.swings.iter().filter(|s| s.units > 0).count() > 9, "{:?}", f.swings);
    f.check(1.0).unwrap_or_else(|e| panic!("{e}"));
}

/// Patra's room on the way through: 3 a unit until four of her children were hit, then 1.
#[test]
fn crossing_patras_room_pays_the_first_four_children() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    lab.enter("9_61c_0");
    let mut f = Fight::new(&mut lab, &config, ObjectiveKind::Move);
    f.poke(&[(SWORD, 3), (usize::from(wand::INV_ROD), 1), (ITEM, wand::SLOT)]);
    let patra = (1..0xC).find(|&s| f.ram()[TYPE + s] == enemy::PATRA).expect("Patra");
    while f.swings.iter().filter(|s| s.units > 0).count() < 8 {
        assert!(f.swings.len() < 80, "{:?}", f.swings);
        let r = f.ram();
        // Short of full hearts and so of a beam: every hit lands in its step.
        f.poke(&[(HEARTS, 0xF8), (HEARTS + 1, 0xFF)]);
        f.stand((r[X + patra].clamp(0x40, 0xB0) & 0xF8, (r[Y + patra].wrapping_add(0x20).clamp(0x6D, 0xAD) & 0xF8) | 5));
        let with = [With::Sword, With::Both][rng.random_range(0..2)];
        f.step(Do::Swing(swing(with, Direction::CARDINALS[rng.random_range(0..4)])));
    }
    f.rest(0, || Do::Wait);
    let weights: BTreeSet<u64> = f.swings.iter().filter(|s| s.units > 0).map(|s| s.weight as u64).collect();
    assert_eq!(weights, [1, 3].into(), "{:?}", f.swings);
    f.check(1.0).unwrap_or_else(|e| panic!("{e}"));
}

/// Patra's fight: her children's hits wear the room's decay down, and she is paid like any boss once they are gone, the
/// only one a weapon can hurt then.
#[test]
fn patra_herself_pays_four_times_after_all_her_childrens_hits() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    lab.enter("9_52c_0");
    let mut f = Fight::new(&mut lab, &config, ObjectiveKind::Fight);
    f.poke(&[(SWORD, 3), (usize::from(wand::INV_ROD), 1), (ITEM, wand::SLOT)]);
    let patra = (1..0xC).find(|&s| [enemy::PATRA, enemy::PATRA2].contains(&f.ram()[TYPE + s])).expect("Patra");
    let children: Vec<usize> = (2..=9).filter(|&s| [0x25, 0x26].contains(&f.ram()[TYPE + s])).collect();
    assert_eq!(children.len(), 8);
    let mut last = [0, 0];
    for (alone, hits) in [(false, 13), (true, 6)] {
        let before = f.swings.len();
        while f.swings[before..].iter().filter(|s| s.units > 0).count() < hits {
            assert!(f.swings.len() < 160, "{:?}", f.swings);
            let below = if alone { 0x10 } else { 0x20 };
            f.poke(&[(HEARTS, 0xF8), (HEARTS + 1, 0xFF), (HP + patra, 0xB0)]);
            for &child in &children {
                f.poke(&[if alone { (TYPE + child, 0) } else { (HP + child, 0x60) }]);
            }
            let r = f.ram();
            f.stand((r[X + patra].clamp(0x40, 0xB0) & 0xF8, (r[Y + patra].wrapping_add(below).clamp(0x6D, 0xAD) & 0xF8) | 5));
            let with = [With::Sword, With::Both][rng.random_range(0..2)];
            f.step(Do::Swing(swing(with, if alone { Direction::N } else { Direction::CARDINALS[rng.random_range(0..4)] })));
        }
        let hurt = f.swings[before..].iter().flat_map(|s| &s.hits);
        assert!(hurt.clone().all(|h| (h.1 == patra) == alone), "{:?}", &f.swings[before..]);
        last[usize::from(alone)] = f.swings.len();
    }
    f.rest(0, || Do::Wait);
    assert!(f.swings[last[0] - 1].weight < 0.1, "{}", f.swings[last[0] - 1].weight);
    assert!(f.swings[last[0]..].iter().all(|s| s.weight == 4.0));
    f.check(1.0).unwrap_or_else(|e| panic!("{e}"));
}

/// A worm dies segment by segment and its last hits are worth its first: 1 a unit, never decayed.
#[test]
fn moldorms_last_hits_pay_as_his_first() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    lab.enter("2_3es_0");
    let mut f = Fight::new(&mut lab, &config, ObjectiveKind::Fight);
    f.poke(&[(SWORD, 1), (HEARTS, 0xF8), (HEARTS + 1, 0xFF)]);
    while f.swings.iter().filter(|s| s.units > 0).count() < 14 {
        assert!(f.swings.len() < 200, "{:?}", f.swings);
        let r = f.ram();
        let worm: Vec<usize> = (1..0xC).filter(|&s| r[TYPE + s] == enemy::MOLDORM && r[SPARKLE + s] == 0).collect();
        let slot = worm[0];
        // No segment dies: the game kills the tail in the place of the one that was hit.
        f.poke(&worm.iter().map(|&s| (HP + s, 0xF0)).collect::<Vec<_>>());
        f.poke(&[(HEARTS, 0xF8), (HEARTS + 1, 0xFF)]);
        f.stand((r[X + slot].wrapping_sub(16).clamp(0x30, 0xB0) & 0xF8, (r[Y + slot].clamp(0x65, 0xB5) & 0xF8) | 5));
        f.step(Do::Swing(swing(With::Sword, Direction::CARDINALS[rng.random_range(0..4)])));
    }
    f.rest(0, || Do::Wait);
    assert!(f.swings.iter().all(|s| s.weight == 1.0));
    f.check(1.0).unwrap_or_else(|e| panic!("{e}"));
}

/// A full hit pays the same with every sword, a needless turn costs the same, and the wand's part grows as the sword
/// weakens: it takes the same health with any.
#[test]
fn a_full_hit_pays_the_same_with_any_sword() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    for (sword, units) in [(1, 1), (2, 2), (3, 4)] {
        for (mv, pay) in [
            (swing(With::Sword, Direction::E), 0.25),
            (split(With::Sword, Direction::W), 0.25 - UNIT / 4.0),
            (swing(With::Wand, Direction::E), 0.5 / f64::from(units) - UNIT / 2.0),
        ] {
            let mut f = lab.fight(&Scene { sword, ..goriyas(Direction::E, &[(16, 0)]) }, &config);
            f.step(Do::Swing(mv));
            f.rest(0, || Do::Wait);
            f.check(1.0).unwrap_or_else(|e| panic!("sword {sword}, {mv:?}: {e}"));
            assert!((f.swing_pay - pay).abs() < 1e-9, "sword {sword}, {mv:?}: {}, not {pay}", f.swing_pay);
        }
    }
}

/// A stunned Dodongo's health byte reads 15 and one stab takes it all: paid as the blade's 4, in his room 4 times.
#[test]
fn a_stunned_dodongo_pays_a_blade_hit() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    for (with, units) in [(With::Sword, 4.0), (With::Both, 3.5)] {
        lab.enter("2_0es_0");
        let mut f = Fight::new(&mut lab, &config, ObjectiveKind::Fight);
        f.poke(&[(SWORD, 3), (usize::from(wand::INV_ROD), 1), (ITEM, wand::SLOT), (HEARTS, 0xF8), (DIR, 1)]);
        f.stand(LINK);
        let boss = f.slots[0];
        f.put(boss, off(LINK, (16, 0)));
        f.poke(&[(STATE + boss, 2), (STUN + boss, 0x20)]);
        f.step(Do::Swing(swing(with, Direction::E)));
        assert_eq!(f.swings[0].units, 15, "{with:?}: he dies of it: {:?}", f.swings[0].hits);
        f.rest(0, || Do::Wait);
        assert!((f.swing_pay - UNIT * 4.0 * units).abs() < 1e-9, "{with:?}: {}", f.swing_pay);
    }
}

/// A swing at a live bomb's target is held: nothing on its step, its 4 when the blast lands; the blast itself pays as
/// ever.
#[test]
fn a_swing_a_bomb_held_is_paid_when_the_blast_lands() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    let mut f = lab.fight(&goriyas(Direction::E, &[(16, 0)]), &config);
    f.bombs = true;
    f.poke(&[(ITEM, 1), (0x658, 8)]);
    let (_, laid) = f.step(Do::Bomb(Direction::E));
    assert!(laid.iter().any(|(n, _)| *n == "reward-hit"), "the blast is foreseen: {laid:?}");
    let slot = f.slots[0];
    f.put(slot, off(LINK, (16, 0)));
    let (_, swung) = f.step(Do::Swing(swing(With::Sword, Direction::E)));
    assert_eq!(f.swings[0].units, 4);
    assert!(swung.is_empty(), "held, and no miss: {swung:?}");
    let mut paid = Vec::new();
    for _ in 0..6 {
        // Back under the bomb, but where its blast already burns: one blast, one hit.
        if f.ram()[STATE + FIRES[0]] < 0x13 {
            f.poke(&[(X + slot, LINK.0 + 16), (Y + slot, LINK.1), (0xC0 + slot, 0), (0xD3 + slot, 0)]);
        }
        let (_, terms) = f.step(Do::Wait);
        paid.extend(terms.into_iter().filter(|(n, _)| n.contains("swing") || HIT_TERMS.contains(n)));
    }
    assert_eq!(paid, [("reward-swing-damage", 4.0 * UNIT)]);
}

/// Link leaves the room while his shot is still on its way to the monster it was paid for: it is taken back whole.
#[test]
fn a_shot_left_behind_is_taken_back() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    let mut f = lab.fight(&goriyas(Direction::E, &[(80, 0)]), &config);
    f.stand((0x20, 0x8D));
    let (_, first) = f.step(Do::Swing(swing(With::Wand, Direction::E)));
    assert!(first.iter().any(|&(n, v)| n == "reward-swing-damage" && v > UNIT), "the shot is foreseen: {first:?}");
    let mut left = false;
    for _ in 0..3 {
        left |= f.step(Do::Walk(Direction::W)).0.entered_room();
        if left {
            break;
        }
    }
    assert!(left && f.swings[0].units == 0, "out before it lands: {left} {:?}", f.swings[0]);
    f.check(1.0).unwrap_or_else(|e| panic!("{e}"));
}

/// The wand not on B: the swing opens the item screen first, whose frames count nowhere in its pay.
#[test]
fn a_swing_that_opens_the_item_screen_is_paid_the_same() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    let mut pay = Vec::new();
    for item in [wand::SLOT, 1] {
        let mut f = lab.fight(&Scene { book: true, ..goriyas(Direction::E, &[(48, 0)]) }, &config);
        f.poke(&[(0x658, 8), (ITEM, item)]);
        let (change, _) = f.step(Do::Swing(swing(With::Both, Direction::E)));
        assert_eq!(change.menu_frames > 100, item == 1, "{}", change.menu_frames);
        f.rest(0, || Do::Wait);
        f.check(1.0).unwrap_or_else(|e| panic!("{e}"));
        pay.push(f.swing_pay);
    }
    assert!((pay[0] - pay[1]).abs() < 1e-9, "{pay:?}");
}

/// A burn on a monster the blade could have reached costs one hit of the blade (`reward.burn_in_reach` 1). The place
/// that counts is Link's when he fired: a burn he walks up to afterwards pays its unit, one he walks away from costs
/// what it did.
#[test]
fn a_burn_is_priced_from_where_link_fired() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, "");
    let mut near = BTreeMap::new();
    for way in [None, Some(Direction::S), Some(Direction::N)] {
        // The monster stays where the shot met it, or is brought into the fire's near edge, in the blade's reach.
        for brought in [false, true] {
            for with in [With::Wand, With::Both] {
                let mut f = lab.fight(&Scene { book: true, ..goriyas(Direction::S, &[(0, 36)]) }, &config);
                let slot = f.slots[0];
                f.step(Do::Swing(swing(with, Direction::S)));
                for _ in 0..14 {
                    if brought && f.swings[0].units >= 2 {
                        let flash = f.ram()[FLASH + slot];
                        f.put(slot, off(LINK, (0, 24)));
                        f.poke(&[(FLASH + slot, flash)]);
                    }
                    f.step(way.map_or(Do::Wait, Do::Walk));
                }
                f.rest(0, || Do::Wait);
                f.check(1.0).unwrap_or_else(|e| panic!("{way:?}, brought {brought}, {with:?}: {e}"));
                assert!(f.swings[0].units > 2, "it burns: {:?}", f.swings[0]);
                *near.entry((way.is_some(), brought)).or_insert(0) += f.swings[0].near;
            }
        }
    }
    assert!(near.iter().all(|(&(_, brought), &n)| (n > 0) == brought), "{near:?}");
}

/// `reward.keep_fairy` reads the game's own kill count, which goes up by two where the blade kills and the rod takes,
/// on the same frame, all the health byte still holds: from a streak of 14 that is the 16th kill and paid (the fairy
/// falls), from 15 it jumps the 16th and is not.
#[test]
fn a_double_kill_past_the_fairy_is_not_paid() {
    let Some(mut lab) = Lab::new() else { return };
    let config = config(1.0, ", keep_fairy: true");
    let mut paid = |streak: u8, with: With, hp: u8| {
        let scene = Scene { streak, monsters: vec![((16, 0), hp, 0)], ..goriyas(Direction::E, &[]) };
        let mut f = lab.fight(&scene, &config);
        let (_, first) = f.step(Do::Swing(swing(with, Direction::E)));
        assert_eq!(f.swings[0].units, i32::from(hp));
        first.iter().any(|(name, _)| *name == "reward-swing-damage")
    };
    assert!(paid(13, With::Both, 2));
    assert!(paid(14, With::Both, 2), "the 16th kill: the fairy falls");
    assert!(!paid(15, With::Both, 2), "the 17th at once: no fairy");
    assert!(!paid(15, With::Both, 4), "the blade leaves the byte at 0: two kills too");
    assert!(paid(15, With::Both, 3), "3 is left in the byte, more than the rod takes: one kill");
    assert!(paid(15, With::Sword, 2), "one kill is the 16th");
}

/// A kill nobody foresaw throws the fairy away just the same: a monster walks into the shot while the 16th kill is
/// still in its sparkle. The shot's kill pays nothing.
#[test]
fn an_unforeseen_kill_that_throws_the_fairy_away_is_not_paid() {
    let Some(mut lab) = Lab::new() else { return };
    for (keep, units) in [(false, 2.0), (true, 0.0)] {
        let config = config(1.0, if keep { ", keep_fairy: true" } else { "" });
        let scene = Scene { monsters: vec![((0, 32), 2, 0), ((-64, 32), 2, 0)], ..goriyas(Direction::E, &[]) };
        let mut f = lab.fight(&scene, &config);
        let (_, first) = f.step(Do::Swing(swing(With::Wand, Direction::E)));
        assert!(first.iter().all(|&(n, _)| n != "reward-swing-damage"), "nobody in its way: {first:?}");
        let (walker, dying) = (f.slots[0], f.slots[1]);
        let r = f.ram();
        f.put(walker, (r[X + SHOT] + 20, LINK.1));
        f.poke(&[(STREAK, 16), (SPARKLE + dying, 0x10), (TIMER + dying, 6)]);
        f.rest(0, || Do::Wait);
        assert_eq!(f.swings[0].units, 2, "the shot kills it: {:?}", f.swings[0].hits);
        assert!((f.swing_pay - UNIT * (units - 0.5)).abs() < 1e-9, "keep_fairy {keep}: {}", f.swing_pay / UNIT);
    }
}

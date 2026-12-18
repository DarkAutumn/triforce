//! Link's bombs followed from the step that lays them to their end, and a bomb played ahead before it is laid
//! (2.0.5.1's demonstration rewrite, `docs/demo-rewrite.md` §1.2-1.3 and §2.2; the owner, Dec 17: "doesn't spoil
//! bombs [...] doesn't completely miss bombs").
//!
//! **A bomb hits something** ([`BombEnd::missed`] is false) when, by the record of the frames played:
//! - its blast hurt a monster (`Change::observed.blast_bombs`: the frame log's blast hits by its slot, HP lost or a
//!   death; a Darknut's parry takes no HP and is none, asm:Damage_HandleWeaponHit);
//! - or it opened a **route wall**: a wall of the route's (`crate::wall_fights::route_walls`) it lay in reach of
//!   when laid, shut then, opened while it was the earliest such bomb still pending (the game tests the wall once, on
//!   the frame the blast ends, and starts the door 8 frames later, asm:Bomb_TryOpenWall; a second bomb at the same
//!   wall, or one whose wall another opened, opens nothing);
//! - or it was the Dodongo's: the game tests only the bomb in slot `$10` against a walking Dodongo, which swallows it
//!   in its fuse (his `ObjState` 0 → 1, the bomb gone on that frame) or is stunned by its blast or clouds (states
//!   `$13`, `$14`: `ObjState` → 2), asm:Dodongo_CheckBombHit, asm:Dodongo_TryEatBomb. So a Dodongo event in a step
//!   that began with a bomb in slot `$10` is that bomb's; a BOMB step whose bomb is swallowed before the step ends
//!   (the bag down, no bomb left in a slot) is recorded laid and ended there (FableDemoImpl P1). Neither is a blast
//!   hit; the critic prices them (`env::critic::BossTransitions`, `critique_dodongo`).
//!
//! Else it **missed**, a bomb still burning when Link left the room or died included ([`BombAudit::unfinished`]: one
//! still pending when an episode ends some other way).
//!
//! **A bomb spoiled by a swing** is the critic's spoiled bomb ([`crate::ledger::Settlement::spoiled`]) with an
//! unlanded target a swing touched while it was pending ([`crate::ledger::Settlement::spoiled_by_swing`]). Its
//! **spoilers** are the steps that pressed those swings: the blade's step, and for a shot or an arrow the step that
//! fired it (a beam in flight touches on a later step, often a MOVE).

use crate::bombs::{self, BombTarget};
use crate::change::Change;
use crate::enums::{ActionKind, Direction, MapLocation, Position, enemy};
use crate::game::GameView;
use crate::ledger::{ARROW, BOMB_1, SHOT, weapon_bit, weapon_slot};
use crate::tables;

/// A route's walls (`crate::wall_fights::route_walls`): (room, side; None for an overworld rock wall).
pub type RouteWalls = [(MapLocation, Option<Direction>)];

/// `target` in `room` is one of `walls`.
pub fn is_route_wall(walls: &RouteWalls, room: MapLocation, target: BombTarget) -> bool {
    let side = match target {
        BombTarget::Wall(d) => Some(d),
        BombTarget::Rock(_) => None,
    };
    walls.contains(&(room, side))
}

fn is_dodongo(id: u8) -> bool {
    matches!(id, enemy::DODONGO | enemy::DODONGO2)
}

/// A Dodongo lives in `state`'s room (the bomb check's stand-in for his stun or swallow, which no look-ahead credits).
pub fn dodongo_in(state: &GameView) -> bool {
    state.enemies.iter().any(|e| is_dodongo(e.id) && !e.is_dying())
}

/// A Dodongo swallowed a bomb (his `ObjState` 0 → 1, or `$437 + slot` up a frame later) or was stunned by one
/// (`ObjState` → 2, or a stun timer restarted) in `change` (asm:Dodongo_CheckBombHit; `env::critic::BossTransitions`
/// reads the same).
pub fn dodongo_event(change: &Change) -> bool {
    let (prev, curr) = (&change.previous, &change.state);
    prev.enemies.iter().filter(|e| is_dodongo(e.id)).any(|before| {
        let Some(after) = curr.enemy_by_index(before.index).filter(|e| e.id == before.id) else {
            return false;
        };
        let restunned = before.stun_timer > 0 && after.stun_timer > before.stun_timer;
        let hits = |state: &GameView| state.ram()[tables::DODONGO_BOMB_HITS.0 + before.index as usize];
        (after.status == 1 && before.status != 1)
            || (after.status == 2 && (before.status != 2 || restunned))
            || hits(curr) > hits(prev)
    })
}

/// Object slot `slot` (`$10`, `$11`) holds a bomb in any of its states, `$11` (placed) to `$14` (clouds).
fn holds_bomb(state: &GameView, slot: u8) -> bool {
    (0x11..=0x14).contains(&state.peek(0xAC + u16::from(slot)))
}

/// A BOMB played ahead from a decision ([`crate::Session::try_bomb`]): the bomb it laid and what its look-ahead
/// credits, as the critic pays it (`reward-bomb-hit`, the marginal rule included).
#[derive(Clone, Debug, PartialEq)]
pub struct BombTry {
    /// Its object slot (`$10` or `$11`) and where it lies.
    pub slot: u8,
    pub at: Position,
    /// (monster slot, damage) its look-ahead credits, and the stuns.
    pub credited: Vec<(u8, i32)>,
    pub stuns: Vec<u8>,
    /// The shut wall or rock wall it lies in reach of (any: [`BombTry::route_wall`] tells a route's).
    pub wall: Option<BombTarget>,
    /// A Dodongo lives in the room.
    pub dodongo: bool,
    /// Frames the check played: the BOMB step (its look-ahead's not counted), and a Dodongo's window after it
    /// (`SpecialistEnv::check_bomb`).
    pub frames: u32,
}

impl BombTry {
    /// The bomb the BOMB step `change` laid, None when it laid none.
    pub fn of(change: &Change) -> Option<BombTry> {
        let (slot, at) = bombs::new_bomb_slots(&change.previous, &change.state).next()?;
        let p = change.credit.bombs().find(|p| p.weapon.is_some_and(|w| weapon_slot(w) == slot));
        Some(BombTry {
            slot,
            at,
            credited: p.map(|p| p.credited.clone()).unwrap_or_default(),
            stuns: p.map(|p| p.credited_stuns.clone()).unwrap_or_default(),
            wall: bombs::wall_in_reach(&change.previous, at),
            dodongo: dodongo_in(&change.previous),
            frames: change.frames + change.menu_frames,
        })
    }

    /// It lies in reach of a shut wall of `walls` in `room` (a route's).
    pub fn route_wall(&self, walls: &RouteWalls, room: MapLocation) -> bool {
        self.wall.is_some_and(|w| is_route_wall(walls, room, w))
    }

    /// It hits something by the look-ahead: a credited hit or stun, a route wall in reach (`route_wall`), or a Dodongo
    /// in the room (`SpecialistEnv::check_bomb` then plays it to its end to see what he does with it).
    pub fn hits(&self, route_wall: bool) -> bool {
        !self.credited.is_empty() || !self.stuns.is_empty() || route_wall || self.dodongo
    }
}

/// A bomb Link laid, at its end ([`BombAudit::ended`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BombEnd {
    /// The step that laid it (the env's episode step: a visit's decision) and the one it ended on.
    pub laid: u32,
    pub ended: u32,
    pub slot: u8,
    /// Its blast hurt a monster.
    pub hurt: bool,
    /// It opened a route wall.
    pub wall: bool,
    /// A Dodongo was stunned by its smoke or swallowed it.
    pub dodongo: bool,
    /// Its look-ahead credited a hit or a stun.
    pub predicted: bool,
    /// The critic's spoiled bomb, and spoiled by a swing (module doc).
    pub spoiled: bool,
    pub spoiled_by_swing: bool,
    /// The steps that pressed the swings that spoiled it (module doc).
    pub spoilers: Vec<u32>,
    /// Link left the room or died before its blast ended.
    pub cut_short: bool,
}

impl BombEnd {
    /// It hit nothing (module doc).
    pub fn missed(&self) -> bool {
        !self.hurt && !self.wall && !self.dodongo
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Live {
    laid: u32,
    slot: u8,
    /// The shut route wall it lay in reach of when laid.
    wall: Option<BombTarget>,
    opened: bool,
    dodongo: bool,
    prediction: Option<u64>,
    predicted: bool,
    hurt: bool,
    /// It can't hurt any more (clouds, gone, replaced), or Link left or died.
    spent: bool,
    cut_short: bool,
    /// (pressing step, target) of the swings that touched its pending targets.
    swung: Vec<(u32, u8)>,
    /// Its prediction's settlement: (spoiled, spoiled by a swing, the unlanded targets not killed first).
    settled: Option<(bool, bool, Vec<u8>)>,
}

/// Link's bombs followed step by step ([`BombAudit::update`]): those not ended yet and those that ended, in order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BombAudit {
    live: Vec<Live>,
    /// The step that fired the shot (`$0E`) and the arrow (`$12`) in flight, if any.
    fired: [Option<u32>; 2],
    pub ended: Vec<BombEnd>,
}

impl BombAudit {
    /// One of Link's bombs can still hurt: placed, its fuse or its blast (`bombs::bomb_unspent`).
    pub fn live(&self) -> bool {
        self.live.iter().any(|b| !b.spent)
    }

    /// The (laying step, slot) of the bombs that can still hurt.
    pub fn live_bombs(&self) -> Vec<(u32, u8)> {
        self.live.iter().filter(|b| !b.spent).map(|b| (b.laid, b.slot)).collect()
    }

    /// The (laying step, slot) of the bombs not ended yet: live, or spent with their clouds, wall or settlement still
    /// to come.
    pub fn pending(&self) -> Vec<(u32, u8)> {
        self.live.iter().map(|b| (b.laid, b.slot)).collect()
    }

    /// The bombs not ended yet as if they ended now, cut short: what an episode ending without leaving the room (a
    /// triforce taken, the game won) leaves pending is judged by what it did so far (FableDemoImpl).
    pub fn unfinished(&self) -> Vec<BombEnd> {
        self.live
            .iter()
            .map(|b| BombEnd {
                laid: b.laid,
                ended: b.laid,
                slot: b.slot,
                hurt: b.hurt,
                wall: b.opened,
                dodongo: b.dodongo,
                predicted: b.predicted,
                cut_short: true,
                ..BombEnd::default()
            })
            .collect()
    }

    /// Follows step `step` (`change`) with the route's `walls`.
    pub fn update(&mut self, change: &Change, step: u32, walls: &RouteWalls) {
        let (prev, curr) = (&change.previous, &change.state);
        let gone = change.entered_room() || curr.game_over();
        // A shot or arrow in flight at the step's start was fired on an earlier step: its touches are that step's.
        let in_flight = |slot: u8| prev.peek(0xAC + u16::from(slot)) != 0;
        let presser = |weapons: u8, fired: &[Option<u32>; 2]| {
            [(SHOT, 0), (ARROW, 1)]
                .into_iter()
                .find(|&(slot, _)| weapons & weapon_bit(slot) != 0 && in_flight(slot))
                .and_then(|(_, i)| fired[i])
                .unwrap_or(step)
        };
        for &(id, target, weapons) in &change.credit.swung {
            let at = presser(weapons, &self.fired);
            if let Some(b) = self.live.iter_mut().find(|b| b.prediction == Some(id)) {
                b.swung.push((at, target));
            }
        }
        for (i, slot) in [SHOT, ARROW].into_iter().enumerate() {
            let now = curr.peek(0xAC + u16::from(slot)) != 0;
            self.fired[i] = match (in_flight(slot), now) {
                (_, false) => None,
                (false, true) => Some(step),
                (true, true) => self.fired[i].or(Some(step)),
            };
        }
        for b in self.live.iter_mut().filter(|b| !b.spent) {
            b.hurt |= change.observed.blast_bombs & weapon_bit(b.slot) != 0;
        }
        // The Dodongo's event is the bomb slot $10 held as the step began, through its fuse, blast and clouds.
        let dodongo = !gone && dodongo_event(change);
        if dodongo && holds_bomb(prev, BOMB_1) {
            if let Some(b) = self.live.iter_mut().filter(|b| b.slot == BOMB_1 && b.laid != step).max_by_key(|b| b.laid) {
                b.dodongo = true;
            }
        }
        for s in &change.credit.settled {
            if let Some(b) = self.live.iter_mut().find(|b| b.prediction == Some(s.id)) {
                let unlanded = s.unlanded.iter().copied().filter(|t| !s.killed_first.contains(t)).collect();
                b.settled = Some((s.spoiled(), s.spoiled_by_swing(), unlanded));
            }
        }
        // A route wall that opened this step: the earliest bomb pending at it opened it. On the step that leaves the
        // room the new room is all `curr` shows: a wall shut as the step began that Link left through opened in it
        // (no one walks through a shut bomb wall; the hole opens 8 frames after the blast and Link may be through it
        // before the clouds are gone, in one step).
        let room = prev.full_location();
        let left_through = |t: BombTarget| match t {
            BombTarget::Wall(d) => prev
                .game_map()
                .get(room)
                .and_then(|r| r.exits.get(d.name()))
                .is_some_and(|e| e.destination == curr.full_location()),
            BombTarget::Rock(_) => curr.full_location().in_cave && !room.in_cave,
        };
        let mut targets: Vec<BombTarget> = Vec::new();
        for t in self.live.iter().filter_map(|b| b.wall) {
            if !targets.contains(&t) {
                targets.push(t);
            }
        }
        for t in targets {
            let opened = !t.opened(prev) && if gone { left_through(t) } else { t.opened(curr) };
            if !opened {
                continue;
            }
            if let Some(b) = self.live.iter_mut().filter(|b| b.wall == Some(t) && !b.opened).min_by_key(|b| b.laid) {
                b.opened = true;
            }
        }
        let laid: Vec<(u8, Position)> = if change.action.kind == ActionKind::Bomb && !gone {
            bombs::new_bomb_slots(prev, curr).collect()
        } else {
            Vec::new()
        };
        let replaced = |b: &Live| laid.iter().any(|&(s, _)| s == b.slot);
        for b in self.live.iter_mut().filter(|b| !b.spent) {
            if gone {
                b.cut_short = true;
            }
            b.spent = gone || !bombs::bomb_unspent(curr, b.slot) || replaced(b);
        }
        for &(slot, at) in &laid {
            let p = change.credit.bombs().find(|p| p.weapon.is_some_and(|w| weapon_slot(w) == slot));
            self.live.push(Live {
                laid: step,
                slot,
                wall: bombs::wall_in_reach(prev, at).filter(|&w| is_route_wall(walls, room, w)),
                prediction: p.map(|p| p.id),
                predicted: p.is_some_and(|p| !p.credited.is_empty() || !p.credited_stuns.is_empty()),
                ..Live::default()
            });
        }
        // A BOMB whose bomb is gone before the step ends (the bag down, no new bomb in a slot): the Dodongo swallowed
        // it in its fuse (the only way a bomb leaves before its blast); laid and ended here, his if he did.
        if change.action.kind == ActionKind::Bomb && !gone && laid.is_empty() && curr.bombs() < prev.bombs() {
            let swallowed = dodongo && !holds_bomb(prev, BOMB_1);
            self.ended.push(BombEnd {
                laid: step,
                ended: step,
                slot: BOMB_1,
                dodongo: swallowed,
                ..BombEnd::default()
            });
        }
        // Ended: its slot no longer holds it (its clouds are over: its wall, opened 8 frames after the blast, is seen)
        // and its prediction settled; leaving the room or dying ends every one (and settles their predictions).
        let mut i = 0;
        while i < self.live.len() {
            let b = &self.live[i];
            let over = gone || (b.laid != step && (!holds_bomb(curr, b.slot) || replaced(b)));
            if b.spent && over && (b.prediction.is_none() || b.settled.is_some() || gone) {
                let b = self.live.remove(i);
                let (spoiled, by_swing, unlanded) = b.settled.unwrap_or_default();
                let mut spoilers: Vec<u32> = if by_swing {
                    b.swung.iter().filter(|(_, t)| unlanded.contains(t)).map(|&(s, _)| s).collect()
                } else {
                    Vec::new()
                };
                spoilers.sort_unstable();
                spoilers.dedup();
                self.ended.push(BombEnd {
                    laid: b.laid,
                    ended: step,
                    slot: b.slot,
                    hurt: b.hurt,
                    wall: b.opened,
                    dodongo: b.dodongo,
                    predicted: b.predicted,
                    spoiled,
                    spoiled_by_swing: by_swing,
                    spoilers,
                    cut_short: b.cut_short,
                });
            } else {
                i += 1;
            }
        }
    }
}

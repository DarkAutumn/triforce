//! What changed over one option, with look-ahead credit for delayed weapons.

use crate::actions::{Action, ActionMask};
use crate::clips::ClipOutcome;
use crate::blocks::ProjectileBlock;
use crate::enums::{AnimationKind, AnimationState, Direction, MapLocation, enemy};
use crate::executor::{Interrupt, Machine, OptionResult};
use crate::game::{GameView, animation_state};
use crate::game_map::{MAZE_STEP, Maze};
use crate::ledger::{
    Burn, FrameLog, FutureCreditLedger, HitFrame, MagicEnd, Prediction, Settlement, StepSwing, SwingAccount, SwingCount,
    SwingHit, add_hit, take_hit, weapon_bit, weapon_bits, weapon_slot,
};
use crate::nes::Nes;
use crate::vars::Var;
use crate::wand::WandSwing;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Safety cap on one look-ahead.
pub const LOOK_AHEAD_MAX_FRAMES: u32 = 400;

/// Which fired weapons the session simulates forward to credit their hits to the firing step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookAhead {
    Off,
    /// Bombs only: what [`crate::bombs::BombStats`] needs to tell a bomb's hits (evaluation and chains, which score
    /// no rewards; a bomb's prediction is rare and cheap).
    Bombs,
    /// Every weapon (training: the rewards credit the firing step).
    All,
}

impl LookAhead {
    fn covers(self, weapon: AnimationKind) -> bool {
        match self {
            LookAhead::Off => false,
            LookAhead::Bombs => matches!(weapon, AnimationKind::Bomb1 | AnimationKind::Bomb2),
            LookAhead::All => true,
        }
    }
}

/// Weapons whose activation runs a look-ahead, in order.
pub const LOOK_AHEAD_WEAPONS: [AnimationKind; 8] = [
    AnimationKind::Beams,
    AnimationKind::Magic,
    AnimationKind::Bomb1,
    AnimationKind::Bomb2,
    AnimationKind::Flame1,
    AnimationKind::Flame2,
    AnimationKind::Arrow,
    AnimationKind::Boomerang,
];

/// Effects seen in the step itself (no look-ahead, nothing discounted): what endings, linger and visit metrics
/// count. A hit is seen on the step it lands.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Observed {
    /// (slot, damage).
    pub enemies_hit: Vec<(u8, i32)>,
    pub enemies_stunned: Vec<u8>,
    pub items_gained: Vec<i16>,
    /// Slots whose monster died this step (it started dying, or its slot emptied): kills the game's `RoomKills`
    /// may not count (a Vire's Red Keese, Gleeok's heads).
    pub enemies_killed: Vec<u8>,
    /// Slots a bomb's blast hurt or killed this step ([`crate::ledger::FrameHit::blast`]), predicted or not: the
    /// critic's bomb-only rules read these where the step is no BOMB (FableReward82 P3).
    pub blasted: Vec<u8>,
    /// The bombs whose blast hurt or killed a monster this step, by object slot ([`crate::ledger::weapon_bit`] of
    /// `$10`, `$11`): the critic's wasted bomb (2.0.4.0) is one whose blast ended with its bit never set.
    pub blast_bombs: u8,
}

impl Observed {
    pub fn hits(&self) -> usize {
        self.enemies_hit.len()
    }
}

/// One loop through a maze room (asm:Maze_CheckStep): Link left the Lost Hills or the Lost Woods through an edge that
/// isn't its way out, and the game scrolled the same room in again. The room id doesn't change, so nothing that keys
/// on [`Change::changed_location`] sees it: [`Change::entered_room`] does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MazeLoop {
    /// The maze room.
    pub room: MapLocation,
    /// The edge Link left by: his facing at the room change, which is what the game tests, and he walks in with it.
    pub direction: Direction,
    /// `MazeStep` ($52F) went up: the edge was the sequence's next direction. Else it was reset to 0 (a wrong edge).
    pub advanced: bool,
    /// `MazeStep` after the loop: how many directions of the sequence are matched (0 after a wrong edge).
    pub step: u8,
}

impl MazeLoop {
    /// The loop is a correct exit of an objective leaving toward `next_rooms`: it advanced the sequence and the
    /// objective leaves toward the maze's destination (a route step's `exit: maze`, or the path search's way to a
    /// target beyond it). Any other loop is a wrong exit of the room: the edge reset the sequence, or the objective
    /// wanted another way out (the free edge's room).
    pub fn correct(&self, next_rooms: &BTreeSet<MapLocation>) -> bool {
        self.advanced && Maze::at(self.room).is_some_and(|m| next_rooms.contains(&m.destination))
    }
}

/// The maze loop between `prev` and `curr` (one step apart; `interrupt` is the step's): both in the same maze room,
/// and either `MazeStep` went up (only a matching loop raises it) or the step ended on a room transition there (the
/// mode left play for the scroll: a wrong edge, which leaves `MazeStep` at 0, or resets it). None otherwise (the
/// free edge and the sequence's last direction change the room).
pub fn maze_loop(prev: &GameView, curr: &GameView, interrupt: Option<Interrupt>) -> Option<MazeLoop> {
    let room = curr.full_location();
    if prev.full_location() != room || curr.game_over() || Maze::at(room).is_none() {
        return None;
    }
    let step = curr.peek(MAZE_STEP);
    let advanced = step == prev.peek(MAZE_STEP).wrapping_add(1);
    (advanced || interrupt == Some(Interrupt::Transition)).then_some(MazeLoop {
        room,
        direction: curr.link.direction,
        advanced,
        step,
    })
}

/// The changes between two consecutive controllable states.
#[derive(Clone, Debug)]
pub struct Change {
    pub action: Action,
    /// Frames that count against the action: every frame it played but the item sub-screen's (the game is paused
    /// there). Discounting, the frame penalty, the observation's history, heart timers and linger use these.
    pub frames: u32,
    /// Frames on the item sub-screen choosing the B item (`crate::submenu`), not in `frames`. Counts of frames
    /// played (session and episode totals, per-visit and chain frames, replays) add them back.
    pub menu_frames: u32,
    pub interrupt: Option<Interrupt>,
    pub control_frames: u32,
    /// Confirmed shield blocks during the option (never changed by look-ahead).
    pub projectile_blocks: Vec<ProjectileBlock>,
    /// The skip the option performed, if any (`crate::clips`).
    pub clip: Option<ClipOutcome>,
    /// This MOVE finished a skip that an earlier CLIP of the room left cut short (`crate::clips::OpenClip`; set by
    /// the session).
    pub clip_finished_by_move: bool,
    /// The unit the session wrote in just before this action played because it was offered on demand (BOMB with an
    /// empty bag, ARROW with no rupee to spare: `crate::cheats::OnDemand`, `Session::set_on_demand`); `previous`
    /// already holds it. The cheat ledger counts it granted, so its use is a cheated one.
    pub on_demand: Option<crate::cheats::CheatItem>,
    pub previous: Arc<GameView>,
    pub state: Arc<GameView>,
    /// The mask of `state` (as `GameSession.act` sets it).
    pub action_mask: ActionMask,
    pub health_lost: f64,
    pub health_gained: f64,
    /// Seen this step (endings and metrics read these).
    pub observed: Observed,
    /// Credited (rewards read these): (slot, damage), observed plus predicted, minus what earlier predictions
    /// credited (`crate::ledger::FutureCreditLedger::discount`).
    pub enemies_hit: Vec<(u8, i32)>,
    pub enemies_stunned: Vec<u8>,
    pub items_gained: Vec<i16>,
    /// The look-ahead's predictions recorded and settled this step.
    pub credit: Credit,
    /// A split swing's play and the sides its step's own hits were on (`crate::split`); None for every other action.
    pub split: Option<SplitSides>,
    /// What a swing's own weapons hit in its step (SWORD and BEAMS, either form; `crate::swing_check`); None for every
    /// other action.
    pub swing: Option<SwingHits>,
    /// A swing with the wand in it that was made (`action` is SWORD, its stand-in); None for every other action, and
    /// where the buttons made no swing.
    pub wand: Option<WandSwing>,
    /// The step's hits split by what pays them, in a session that counts by damage
    /// ([`crate::Session::set_count_by_damage`]); None in any other.
    pub count: Option<SwingCount>,
}

/// The sides of a split swing's hits (action schema 5, docs/split-swing-design.md 2.4): by time, not by place. A
/// melee hit before the turn counts for the side the swing started on (`first`), one on or after it for the side it
/// ended on (`second`); every hit of the shot (the beam, slot `$0E`) counts for the side it left toward
/// ([`crate::split::SplitPlay::shot_second`]): seen in the step's frames here, predicted by the look-ahead in
/// [`Change::credit`] (so [`Change::without`] takes a predicted side away with its prediction).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SplitSides {
    pub play: crate::split::SplitPlay,
    /// Monster slots the step's frames saw hurt or killed on each side.
    pub first: Vec<u8>,
    pub second: Vec<u8>,
}

impl SplitSides {
    fn from_log(play: crate::split::SplitPlay, log: &FrameLog) -> SplitSides {
        let shot = weapon_bit(crate::ledger::SHOT);
        let mut sides = SplitSides { play, ..SplitSides::default() };
        for h in log.hits.iter().filter(|h| h.weapons != 0 && (h.damage > 0 || h.killed)) {
            let second = if h.weapons & shot != 0 { play.shot_second() } else { play.second_side(h.frame) };
            let side = if second { &mut sides.second } else { &mut sides.first };
            if !side.contains(&h.slot) {
                side.push(h.slot);
            }
        }
        sides
    }
}

/// The monsters a swing's own weapons hurt, killed or split in its step's frames, each slot once at its first hit, in
/// frame order, with the real frame (`Machine::frame`) of that hit: the blade (slot `$0D`) and the shot (the beam,
/// slot `$0E`, which may be an earlier swing's still in flight: [`crate::swing_check`] tells them apart). What the
/// look-ahead predicts for a shot fired this step is in [`Change::credit`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SwingHits {
    pub blade: Vec<(u8, u64)>,
    pub shot: Vec<(u8, u64)>,
}

impl SwingHits {
    fn from_log(log: &FrameLog) -> SwingHits {
        let (blade, shot) = (weapon_bit(crate::ledger::SWORD), weapon_bit(crate::ledger::SHOT));
        let mut hits = SwingHits::default();
        for h in log.hits.iter().filter(|h| h.damage > 0 || h.killed) {
            for (bit, list) in [(blade, &mut hits.blade), (shot, &mut hits.shot)] {
                if h.weapons & bit != 0 && !list.iter().any(|&(s, _)| s == h.slot) {
                    list.push((h.slot, h.frame));
                }
            }
        }
        hits
    }
}

impl Change {
    /// A split's sides hit, by the hits `paid` accepts (the critic's paid hits) that are still credited to this step
    /// (`enemies_hit`: a hit an earlier step's prediction owns, an earlier beam's or bomb's landing now, or a swing
    /// held for a pending blast, is not this split's): `[first, second]`. A predicted shot's hits (this step's `Beams`
    /// or `Magic` predictions) count for the side the shot left toward. None for an action that is no split.
    pub fn split_sides_hit(&self, paid: impl Fn(u8) -> bool) -> Option<[bool; 2]> {
        let sides = self.split.as_ref()?;
        let ours = |s: u8| paid(s) && self.enemies_hit.iter().any(|&(slot, damage)| slot == s && damage > 0);
        let mut hit = [sides.first.iter().any(|&s| ours(s)), sides.second.iter().any(|&s| ours(s))];
        let shot = |p: &&Prediction| matches!(p.weapon, Some(AnimationKind::Beams | AnimationKind::Magic));
        if self.credit.predictions.iter().filter(shot).any(|p| p.credited.iter().any(|&(s, _)| ours(s))) {
            hit[usize::from(sides.play.shot_second())] = true;
        }
        Some(hit)
    }
}

/// The look-ahead's bookkeeping of one step (2.0.3.0, the owner, Dec 4: "Look-ahead settled when the weapon ends";
/// `crate::ledger`): what the critic pays a weapon on its firing step, and takes back when it ends.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Credit {
    /// Recorded this step (their weapon fired): each one's credit is in the step's `enemies_hit` and
    /// `enemies_stunned`.
    pub predictions: Vec<Prediction>,
    /// Settled this step: their weapon ended, the room was left, or they expired.
    pub settled: Vec<Settlement>,
    /// (prediction id, target, weapon slots): a bomb's pending target a swing touched this step, its hit not a kill
    /// ([`Prediction::swung`]; 2.0.5.1, `docs/demo-rewrite.md` §1.2: the decision that spoiled a bomb).
    pub swung: Vec<(u64, u8, u8)>,
    /// The bombs whose targets this step's swing spoiled, judged now (2.0.6.0, `docs/bomb-proximity.md` §8.2,
    /// [`Change::relook`]): what the critic charges on this step, ahead of their settlement.
    pub spoiled: Vec<crate::ledger::EarlySpoil>,
}

impl Credit {
    /// The bombs' predictions recorded this step: what a placed bomb's own blast will do.
    pub fn bombs(&self) -> impl Iterator<Item = &Prediction> {
        self.predictions.iter().filter(|p| p.is_bomb())
    }
}

/// One entry of a prediction's credit ([`Change::without`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditEntry {
    Hit(u8),
    Stun(u8),
}

impl Change {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new<N: Nes>(
        m: &mut Machine<N>,
        prev: Arc<GameView>,
        curr: Arc<GameView>,
        action: Action,
        option: OptionResult,
        action_mask: ActionMask,
        ledger: &mut FutureCreditLedger,
        look_ahead: LookAhead,
        unswung: &[(u64, Vec<u8>)],
    ) -> Change {
        // A container pickup adds one filled heart along with the container, so take the container delta out
        // of the filled-heart delta: what is left is a hit or a refill in the same step. A container loss (a
        // cheat or a reload) keeps counting the container as lost.
        let delta = curr.health() - prev.health();
        let grown = (curr.max_health() - prev.max_health()) as f64;
        let (health_gained, health_lost) = if grown >= 0.0 {
            (grown + (delta - grown).max(0.0), (grown - delta).max(0.0))
        } else {
            (0.0, -grown)
        };
        let mut change = Change {
            action,
            frames: option.frames - option.menu_frames,
            menu_frames: option.menu_frames,
            interrupt: option.interrupt,
            control_frames: option.control_frames,
            projectile_blocks: option.projectile_blocks,
            clip: option.clip,
            clip_finished_by_move: false,
            on_demand: None,
            previous: prev,
            state: curr,
            action_mask,
            health_lost,
            health_gained,
            observed: Observed::default(),
            enemies_hit: Vec::new(),
            enemies_stunned: Vec::new(),
            items_gained: Vec::new(),
            credit: Credit::default(),
            split: None,
            swing: None,
            wand: option.wand,
            count: None,
        };
        if ledger.by_damage {
            ledger.count_step(change.step_swing(ledger));
        }
        let log = std::mem::take(&mut m.hits);
        if let Some(play) = option.split {
            change.split = Some(SplitSides::from_log(play, &log));
        }
        if crate::actions::has_forms(action.kind) {
            change.swing = Some(SwingHits::from_log(&log));
        }
        if change.entered_room() {
            // The frames before the exit still land what their weapons hit (Audit79, Dec 5: a blast that killed inside
            // the step leaving the room was taken back); the step observes nothing across the rooms, so what the log
            // lands is the firing step's, and the swings a landing bomb held are paid here. Whatever was still to land
            // in the room left never will. The room's unload empties every monster's slot, which the log reads as a
            // death by no weapon: only weapon hits land (FableReward82 P3: else a pending bomb's target read as
            // "killed first" paid the swing held on it, and in a cave entrance `penalty-attack-cave`).
            let landed = FrameLog {
                hits: log.hits.iter().filter(|h| h.weapons != 0).copied().collect(),
                ended: log.ended,
                magic_ends: log.magic_ends.clone(),
                by_damage: log.by_damage,
                made: log.made,
                burns: log.burns.clone(),
            };
            // The bombs whose blast hurt a monster before the exit (2.0.5.1's bomb record, `crate::bomb_check`; the
            // critic's wasted bomb ignores a step that changes room).
            for h in landed.hits.iter().filter(|h| h.blast && !h.split && (h.damage > 0 || h.killed)) {
                change.observed.blast_bombs |=
                    h.weapons & (weapon_bit(crate::ledger::BOMB_1) | weapon_bit(crate::ledger::BOMB_2));
            }
            ledger.discount(
                change.frames,
                &landed,
                &mut change.enemies_hit,
                &mut change.enemies_stunned,
                &mut change.items_gained,
            );
            change.credit.swung = std::mem::take(&mut ledger.touched);
            change.credit.settled = ledger.cut_short(&change.previous);
            change.count = ledger.by_damage.then(|| std::mem::take(&mut ledger.count));
        } else {
            let (prev, curr) = (change.previous.clone(), change.state.clone());
            let seen = &mut change.observed;
            observe_damage(
                &prev,
                &curr,
                &log.splits(),
                ledger.by_damage,
                &mut seen.enemies_hit,
                &mut seen.enemies_stunned,
                &mut seen.enemies_killed,
            );
            observe_newborn(&prev, &curr, &log, &mut seen.enemies_hit, &mut seen.enemies_killed);
            // Blue Ganon's last hit fills his health again: the two states show none, the frames do.
            if ledger.by_damage {
                for h in log.hits.iter().filter(|h| h.kind == enemy::GANON && h.damage > 0 && !h.gone) {
                    let hits = log.hits.iter().filter(|o| o.slot == h.slot && !o.gone);
                    seen.enemies_hit.retain(|&(slot, _)| slot != h.slot);
                    add_hit(&mut seen.enemies_hit, h.slot, hits.map(|o| o.damage).sum());
                }
            }
            for h in log.hits.iter().filter(|h| h.blast && !h.split && (h.damage > 0 || h.killed)) {
                if !seen.blasted.contains(&h.slot) {
                    seen.blasted.push(h.slot);
                }
                seen.blast_bombs |= h.weapons & (weapon_bit(crate::ledger::BOMB_1) | weapon_bit(crate::ledger::BOMB_2));
            }
            observe_items(&prev, &curr, &mut seen.items_gained);
            change.enemies_hit = seen.enemies_hit.clone();
            change.enemies_stunned = seen.enemies_stunned.clone();
            change.items_gained = seen.items_gained.clone();
            // A monster that left by itself, or that started over as it was born, is no weapon's hit: no more is credited
            // than the frames saw weapons take (Gleeok's heads share a byte no frame logs).
            if ledger.weapon_hits_only && !ledger.by_damage {
                for e in prev.enemies.iter().filter(|e| e.id != enemy::GLEEOK_NECK_HEAD) {
                    let hits = log.hits.iter().filter(|h| h.slot == e.index && !h.gone && !h.split);
                    let dealt: i32 = hits.map(|h| h.damage).sum();
                    let credited = change.enemies_hit.iter().find(|(s, _)| *s == e.index).map_or(0, |&(_, d)| d);
                    take_hit(&mut change.enemies_hit, e.index, credited - dealt);
                }
            }
            // A monster a hit brought to 0 HP without killing it (Manhandla's base) is credited nothing when it dies
            // (`observe_damage` credits a death at 0 HP as 1: right for a Keese born at 0 HP).
            for &slot in &change.observed.enemies_killed {
                if prev.enemy_by_index(slot).is_some_and(|e| e.health == 0 && ledger.is_zeroed(slot, e.id)) {
                    take_hit(&mut change.enemies_hit, slot, 1);
                }
            }
            ledger.discount(
                change.frames,
                &log,
                &mut change.enemies_hit,
                &mut change.enemies_stunned,
                &mut change.items_gained,
            );
            change.credit.swung = std::mem::take(&mut ledger.touched);
            change.count = ledger.by_damage.then(|| std::mem::take(&mut ledger.count));
            // Settled when the weapon ends: its slot emptied on some frame of the step, or is inactive at its end.
            // Link died: the episode ends here, and nothing pending lands any more (Audit79, Dec 5: a hand's credit
            // stood when Link died before the blast); cut short, so a bomb whose slot is already empty is no spoil
            // (FableReward82 P3).
            change.credit.settled = if curr.game_over() {
                ledger.cut_short(&curr)
            } else {
                let ended = |w| {
                    log.ended & weapon_bit(weapon_slot(w)) != 0 || curr.animation_state(w) == AnimationState::Inactive
                };
                ledger.settle(ended, &curr)
            };
            ledger.follow_zeroed(&prev, &curr);
            // 2.0.6.0 (`docs/bomb-proximity.md` §8.2): a swing on a pending bomb's target is judged on its own step,
            // in training alone (evaluation and chains score no rewards), against `unswung` (`unswung_catches`, played
            // from the step's start).
            if look_ahead == LookAhead::All && !change.credit.swung.is_empty() && !curr.game_over() {
                change.relook(m, ledger, unswung);
            }
            // A new magic shot (`crate::wand`) is a new Magic weapon even while the book's last fire keeps the Magic
            // slot active (`GameView::animation_state` counts a standing fire in `$10` as the Magic's): never without
            // the wand.
            let shot = |v: &GameView| v.peek(crate::wand::ADDR_SHOT) == crate::wand::SHOT_STATE;
            let new_shot = shot(&curr) && (!shot(&prev) || log.ended & weapon_bit(crate::ledger::SHOT) != 0);
            for weapon in LOOK_AHEAD_WEAPONS {
                let fired = curr.animation_state(weapon) == AnimationState::Active
                    && prev.animation_state(weapon) != AnimationState::Active;
                // A swing's own shot has its account whatever the look-ahead covers: evaluation pays as training does.
                let account = change.swing_account(weapon, &log);
                let seen = fired || (weapon == AnimationKind::Magic && new_shot) || account.is_some();
                if seen && look_ahead.covers(weapon) {
                    change.predict(m, &curr, weapon, ledger, account);
                } else if account.is_some() {
                    change.record(ledger, swing_prediction(weapon, weapon == AnimationKind::Magic, account));
                }
            }
        }
        // The log's buffer goes back for the next option's frames.
        m.hits = log;
        m.hits.clear();
        change
    }

    /// What this step is to a ledger that counts by damage.
    fn step_swing(&self, ledger: &FutureCreditLedger) -> StepSwing {
        let alive = self.previous.enemies.iter().filter(|e| !(e.health == 0 && ledger.is_zeroed(e.index, e.id)));
        let born = if self.entered_room() { &[][..] } else { &self.state.enemies[..] };
        StepSwing {
            swings: crate::actions::has_forms(self.action.kind),
            wand: self.wand.is_some(),
            monsters: alive.chain(born).map(|e| e.index).collect(),
            heads: self.previous.enemies.iter().filter(|e| e.id == enemy::GLEEOK_NECK_HEAD).map(|e| e.index).collect(),
            blade: self.previous.sword().units(),
        }
    }

    /// The account of a weapon this step's own swing fired ([`SwingAccount`]), in a session that counts by damage: its
    /// beam, its magic shot, or the fire of a magic shot that came and went inside the step (with that shot's end). None
    /// for every other weapon, and for a shot that is over.
    fn swing_account(&self, weapon: AnimationKind, log: &FrameLog) -> Option<(SwingAccount, Option<MagicEnd>)> {
        let made = log.made?;
        let curr = &self.state;
        let (unit, end) = match (weapon, log.own_end()) {
            (AnimationKind::Beams, _) if !made.magic && curr.animation_state(weapon) == AnimationState::Active => {
                (self.previous.sword().units(), None)
            }
            (AnimationKind::Magic, None) if made.magic => (i32::from(crate::wand::Part::Shot.damage() >> 4), None),
            (AnimationKind::Flame1 | AnimationKind::Flame2, Some(end))
                if end.fire.is_some_and(|f| f.bit == weapon_bit(weapon_slot(weapon)) && f.burns(curr.ram())) =>
            {
                (i32::from(crate::wand::Part::Fire.damage() >> 4), Some(end))
            }
            _ => return None,
        };
        Some((SwingAccount { unit, from: made.from, frames: self.frames, ..SwingAccount::default() }, end))
    }

    fn record(&mut self, ledger: &mut FutureCreditLedger, prediction: Prediction) {
        self.credit.predictions.extend(ledger.add_prediction(prediction).cloned());
    }

    /// This step without the credit of prediction `id` (with `entries`, without those entries of it only): what the
    /// step would have been credited had the look-ahead not seen it. The critic prices each prediction with it
    /// (`env::rewards::price_predictions`).
    pub fn without(&self, id: u64, entries: Option<&[CreditEntry]>) -> Change {
        let mut c = self.clone();
        let Some(i) = c.credit.predictions.iter().position(|p| p.id == id) else {
            return c;
        };
        let unstun = |stunned: &mut Vec<u8>, slot: u8| {
            if let Some(j) = stunned.iter().position(|&s| s == slot) {
                stunned.remove(j);
            }
        };
        let Some(entries) = entries else {
            let p = c.credit.predictions.remove(i);
            for &(slot, dmg) in &p.credited {
                take_hit(&mut c.enemies_hit, slot, dmg);
                if let Some(count) = c.count.as_mut().filter(|_| p.swing.is_none()) {
                    take_hit(&mut count.others, slot, dmg);
                }
            }
            for &slot in &p.credited_stuns {
                unstun(&mut c.enemies_stunned, slot);
            }
            for item in &p.items {
                if let Some(j) = c.items_gained.iter().position(|x| x == item) {
                    c.items_gained.remove(j);
                }
            }
            return c;
        };
        let p = &mut c.credit.predictions[i];
        for &entry in entries {
            match entry {
                CreditEntry::Hit(slot) => {
                    let credited = p.credited.iter().find(|(s, _)| *s == slot).map_or(0, |(_, d)| *d);
                    take_hit(&mut c.enemies_hit, slot, credited);
                    if let Some(count) = c.count.as_mut().filter(|_| p.swing.is_none()) {
                        take_hit(&mut count.others, slot, credited);
                    }
                    p.credited.retain(|(s, _)| *s != slot);
                    p.enemy_hits.retain(|(s, _)| *s != slot);
                    p.kills.retain(|&s| s != slot);
                }
                CreditEntry::Stun(slot) => {
                    if p.credited_stuns.contains(&slot) {
                        unstun(&mut c.enemies_stunned, slot);
                        unstun(&mut p.credited_stuns, slot);
                        unstun(&mut p.enemy_stuns, slot);
                    }
                }
            }
        }
        c
    }

    pub fn changed_location(&self) -> bool {
        self.previous.full_location() != self.state.full_location()
    }

    /// The step looped through a maze room ([`maze_loop`]).
    pub fn maze_loop(&self) -> Option<MazeLoop> {
        maze_loop(&self.previous, &self.state, self.interrupt)
    }

    /// Link entered a room: he changed location, or a maze loop brought him back into the maze room (the game
    /// scrolled in a fresh copy of it: monsters, drops and Link's place are those of a room entry).
    pub fn entered_room(&self) -> bool {
        self.changed_location() || self.maze_loop().is_some()
    }

    pub fn gained_triforce(&self) -> bool {
        self.previous.triforce_pieces() < self.state.triforce_pieces()
            || (!self.previous.triforce_of_power() && self.state.triforce_of_power())
    }

    pub fn blocks(&self) -> usize {
        self.projectile_blocks.len()
    }

    pub fn damage_dealt(&self) -> i32 {
        self.enemies_hit.iter().map(|(_, d)| d).sum()
    }

    pub fn hits(&self) -> usize {
        self.enemies_hit.len()
    }

    /// The step's BOMB action placed a bomb (a bomb slot went from inactive to active).
    pub fn placed_bomb(&self) -> bool {
        use crate::enums::{AnimationKind, AnimationState};
        self.action.kind == crate::enums::ActionKind::Bomb
            && [AnimationKind::Bomb1, AnimationKind::Bomb2].into_iter().any(|k| {
                self.state.animation_state(k) != AnimationState::Inactive
                    && self.previous.animation_state(k) == AnimationState::Inactive
            })
    }

    /// A Bubble's touch landed during the step (round 38): the flashing Bubble's `SwordBlockedLongTimer` (`$4C`) went
    /// up (asm:Bubble_Update loads `$10` on a touch: 0 → `$10`, or back to `$10` while it ran down, a second touch
    /// restarting the 151-160 frames without the sword), or the red one's `IsSwordBlocked` (`$52E`, second quest
    /// only) was set. Nothing else writes either byte up, so a rise is a touch. The touch shoves Link and makes him
    /// invincible for `$18` frames (asm:Link_HarmByObjType), during which no monster touches him: two touches are at
    /// least 24 frames apart, and two inside one step count once.
    pub fn bubble_touched(&self) -> bool {
        let byte = |state: &GameView, var: Var| state.peek(var.addr());
        let rose = |var: Var| byte(&self.state, var) > byte(&self.previous, var);
        rose(Var::SwordBlockedLongTimer) || rose(Var::SwordBlocked)
    }

    /// A Wallmaster carried Link off: from a room with one alive he is more than a room away, without a triforce taken.
    pub fn wallmastered(&self) -> bool {
        let (from, to) = (self.previous.full_location(), self.state.full_location());
        from != to
            && !self.gained_triforce()
            && self.previous.enemies.iter().any(|e| e.id == enemy::WALLMASTER)
            && from.manhattan_distance(to) > 1
    }

    /// The step made the 10th damage-free kill (`$50` 9 → 10, or 9 → 0 when the forced drop already fell within
    /// the step and the kill count went up; a hit to Link that clears both is no kill).
    pub fn tenth_kill(&self) -> bool {
        let (prev, curr) = (&self.previous, &self.state);
        prev.next_kill_arms_drop()
            && match curr.help_drop_count() {
                10 => true,
                0 => curr.kill_streak() > prev.kill_streak(),
                _ => false,
            }
    }

    /// The step's 10th kill armed a forced bomb drop (a bomb kill: `$51` set), or spent one: the 10th kill's drop
    /// fell within the step as bombs.
    pub fn armed_bomb_drop(&self) -> bool {
        self.tenth_kill()
            && (self.state.help_drop_is_bombs()
                || (self.state.help_drop_count() == 0 && self.dropped(crate::enums::item::BOMBS)))
    }

    /// A dropped item of kind `id` appeared in the room this step (a slot holding it that didn't before).
    pub fn dropped(&self, id: i16) -> bool {
        let had = |index: i8| self.previous.items.iter().any(|i| i.index == index && i.id == id);
        !self.entered_room()
            && self.state.items.iter().any(|i| i.id == id && !had(i.index))
    }

    /// Simulates until the weapon deactivates on a cloned machine state (no input, invincible hearts, other
    /// weapon slots zeroed, no render, no frame sink, no shield watch), credits and records the prediction, then
    /// restores the machine. Only the marginal effect is credited: what other weapons' pending predictions already
    /// promise (damage up to the enemy's hit value, a stun, an item) is not paid again.
    ///
    /// 2.0.3.0 (the owner, Dec 4; Bombs68's A): only the weapon's own hits are credited, frame by frame: a drop or a
    /// boomerang stun on a frame the weapon's hitting state touched the monster ([`HitFrame`]: a bomb only in its blast
    /// within `$18` of the monster's middle, asm:Bomb_CheckBombOrFireVsMonster). Until 2.0.2.0 anything that happened
    /// to a monster in the window was credited: the recorder's split of the big Digdogger (its type cleared, read as
    /// a 15-HP boss kill) paid the bomb laid during it +1.00. Gleeok's attached heads, outside the object slots, keep
    /// the window's credit. A monster a hit brought to 0 HP without killing it (Manhandla's base) is credited nothing
    /// when it dies ([`FutureCreditLedger::is_zeroed`]).
    ///
    /// A look-ahead that can't credit anything isn't run: the prediction only follows `start`'s live enemies (and,
    /// for a boomerang or arrow, its items), so without them it is empty and changes nothing.
    ///
    /// `account`: the weapon is this step's own swing's ([`Change::swing_account`]).
    fn predict<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        start: &Arc<GameView>,
        weapon: AnimationKind,
        ledger: &mut FutureCreditLedger,
        account: Option<(SwingAccount, Option<MagicEnd>)>,
    ) {
        let fetches = matches!(weapon, AnimationKind::Boomerang | AnimationKind::Arrow);
        // A real magic shot (`crate::wand`): the fire slots are left as they are, so the book's fire takes the slot the
        // game gives it, or none with both busy (asm:SwordShot_HandleBlocked); its own drops are the shot's and that
        // fire's (`MagicEnd::owns`), and it is followed until its fire is out.
        let rod = weapon == AnimationKind::Magic && start.peek(crate::wand::ADDR_SHOT) == crate::wand::SHOT_STATE;
        // Counting by damage, a fire is the account's of the shot that lit it, whichever step it is lit on.
        if ledger.by_damage
            && account.is_none()
            && ((weapon == AnimationKind::Magic && !rod) || ledger.is_swing_fire(weapon))
        {
            return;
        }
        if start.enemies.iter().all(|e| e.is_dying()) && (!fetches || start.items.is_empty()) {
            // What the shot meets later is still the swing's.
            if account.is_some() {
                self.record(ledger, swing_prediction(weapon, rod, account));
            }
            return;
        }
        let saved = m.nes.snapshot();
        let rendered = m.nes.rendered();
        for var in disabled_slots(weapon).into_iter().filter(|&v| !(rod && fire_slot(v))) {
            m.nes.poke(var.addr(), 0);
        }
        let mut frame = start.frame;
        let mut log = FrameLog { by_damage: ledger.by_damage, ..FrameLog::default() };
        let mut before = HitFrame::read(m.nes.ram());
        // Nothing more to follow, by the RAM a frame left: another room, Link dead, the weapon gone.
        let over = |ram: &[u8], log: &FrameLog| {
            let ended = if rod {
                log.magic_ends.first().is_some_and(|e| e.fire.is_none_or(|f| !f.burns(ram)))
            } else {
                animation_state(ram, weapon) == AnimationState::Inactive
            };
            let at = |var: Var| ram[usize::from(var.addr())];
            crate::executor::is_game_over_mode(at(Var::Mode)) || at(Var::Location) != start.location() || ended
        };
        let mut done = over(start.ram(), &log);
        while !done && frame - start.frame < u64::from(LOOK_AHEAD_MAX_FRAMES) {
            m.nes.poke(Var::HeartsAndContainers.addr(), 0xFF);
            m.nes.run_frame(0, false);
            frame += 1;
            let after = HitFrame::read(m.nes.ram());
            before.log(&after, frame, &mut log);
            before = after;
            done = over(m.nes.ram(), &log);
        }
        // The room as the window left it: the only frame of it decoded.
        let curr = if frame == start.frame {
            start.clone()
        } else {
            Arc::new(GameView::new(&m.ram_image(), frame, start.just_exited_cave, start.game_map().clone()))
        };
        let mut prediction = swing_prediction(weapon, rod, account);
        if matches!(weapon, AnimationKind::Bomb1 | AnimationKind::Bomb2) {
            let slot = u16::from(weapon_slot(weapon));
            let at = crate::enums::Position::new(i32::from(start.peek(0x70 + slot)), i32::from(start.peek(0x84 + slot)));
            prediction.wall = crate::bombs::wall_in_reach(start, at);
        }
        let own = |h: &crate::ledger::FrameHit| {
            if rod {
                crate::ledger::MagicEnd::owns(log.magic_ends.first(), h.weapons, h.frame)
            } else {
                h.weapons & weapon_bits(weapon) != 0
            }
        };
        let from = prediction.swing.as_ref().map(|account| account.from);
        let burn = |h: &crate::ledger::FrameHit| match from {
            Some(from) if h.weapons & weapon_bit(crate::ledger::SHOT) == 0 => log.burn(h, from),
            _ => Burn::No,
        };
        let (mut hits, mut stuns, mut kills, mut items) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        // The swing's hits in frame order, each the shot's or its fire's.
        let mut parts: Vec<SwingHit> = Vec::new();
        let kind = |slot: u8| start.enemy_by_index(slot).map(|e| (e.id, e.health));
        // The monsters `observe_damage` follows (not a hazard such as Gleeok's neck base, nor a shot). A slot that split
        // in the window may hold one of the children after it (asm:Obj_FindEmptyMonsterSlot reuses the parent's): the
        // hits there after the split are no hits on the monster `start` had (FableFix81 P3).
        let split_at: Vec<(u8, u64)> = log.hits.iter().filter(|h| h.split).map(|h| (h.slot, h.frame)).collect();
        let reborn = |h: &crate::ledger::FrameHit| split_at.iter().any(|&(slot, at)| slot == h.slot && h.frame > at);
        for h in log.hits.iter().filter(|h| own(h) && kind(h.slot).is_some() && !reborn(h)) {
            let zeroed = kind(h.slot).is_some_and(|(id, hp)| hp == 0 && ledger.is_zeroed(h.slot, id));
            if !(h.killed && zeroed) {
                add_hit(&mut hits, h.slot, h.damage);
                parts.push(SwingHit { slot: h.slot, kind: h.kind, units: h.damage, burn: burn(h) });
            }
            if h.killed && !zeroed && !kills.contains(&h.slot) {
                kills.push(h.slot);
            }
            if h.stunned && !stuns.contains(&h.slot) {
                stuns.push(h.slot);
            }
        }
        // Gleeok's attached heads share slot 5's HP byte outside the object slots: the window's hits on them.
        let (mut window, mut window_kills) = (Vec::new(), Vec::new());
        observe_damage(start, &curr, &log.splits(), log.by_damage, &mut window, &mut Vec::new(), &mut window_kills);
        for (slot, dmg) in window {
            if kind(slot).is_some_and(|(id, _)| id == enemy::GLEEOK_NECK_HEAD) {
                add_hit(&mut hits, slot, dmg);
                parts.push(SwingHit { slot, kind: enemy::GLEEOK_NECK_HEAD, units: dmg, burn: Burn::No });
                if window_kills.contains(&slot) {
                    kills.push(slot);
                }
            }
        }
        if fetches {
            observe_items(start, &curr, &mut items);
        }
        let pending = ledger.predictions();
        for (slot, dmg) in hits {
            let promised: i32 = pending
                .iter()
                .flat_map(|p| &p.enemy_hits)
                .filter(|(s, _)| *s == slot)
                .map(|(_, d)| d)
                .sum();
            let value = kind(slot).map_or(dmg, |(_, hp)| if hp > 0 { hp } else { 1 });
            let dmg = dmg.min(value - promised);
            if dmg > 0 {
                add_hit(&mut prediction.enemy_hits, slot, dmg);
            }
        }
        prediction.kills = kills.into_iter().filter(|s| prediction.enemy_hits.iter().any(|(h, _)| h == s)).collect();
        let mut pending_stuns: Vec<u8> = pending.iter().flat_map(|p| p.enemy_stuns.iter().copied()).collect();
        for slot in stuns {
            if let Some(i) = pending_stuns.iter().position(|&s| s == slot) {
                pending_stuns.swap_remove(i);
            } else {
                prediction.enemy_stuns.push(slot);
            }
        }
        let mut pending_items: Vec<i16> = pending.iter().flat_map(|p| p.items.iter().copied()).collect();
        for item in items {
            if let Some(i) = pending_items.iter().position(|&x| x == item) {
                pending_items.swap_remove(i);
            } else {
                prediction.items.push(item);
            }
        }
        for &(slot, dmg) in &prediction.enemy_hits {
            add_hit(&mut self.enemies_hit, slot, dmg);
            if let Some(count) = self.count.as_mut().filter(|_| prediction.swing.is_none()) {
                add_hit(&mut count.others, slot, dmg);
            }
        }
        if let Some(account) = &mut prediction.swing {
            // What is credited of them: no more than the monster has left beside other weapons' promises.
            let mut left = prediction.enemy_hits.clone();
            for part in &mut parts {
                part.units = take_hit(&mut left, part.slot, part.units);
            }
            parts.retain(|p| p.units > 0);
            account.predicted = parts;
        }
        self.enemies_stunned
            .extend_from_slice(&prediction.enemy_stuns);
        self.items_gained.extend_from_slice(&prediction.items);
        if let Some(recorded) = ledger.add_prediction(prediction) {
            self.credit.predictions.push(recorded.clone());
        }
        // The look-ahead rendered nothing: the action's last frame stays the screen (`Game.screen()`).
        m.nes.restore_keeping_frame(&saved, rendered);
    }

    /// 2.0.6.0 (the owner, Dec 19: "a sword hit (or beam) on a monster inside a live bomb's reach pays the bomb's lost
    /// credit on that swing"; `docs/bomb-proximity.md` §8.2): each bomb prediction whose pending target a swing
    /// touched this step ([`Credit::swung`]) and that is still pending after the step's settlement, judged now. The
    /// "reach" is what the bomb would catch, not where the target stands (the lead, Dec 20, on spoil-net: a target
    /// still walking into the box when the swing spoiled it was charged only at the settlement, 2-5 steps late), and
    /// the miss must be the swing's (the lead, Dec 20, on the box's review: at 5x05 17 of 57 such bombs missed their
    /// target with no swing at all). So the step's charge takes a touched target that
    ///
    /// - **the bomb would have caught with no swing:** `unswung`, [`unswung_catches`] played from the step's start
    ///   before its frames (Link doing nothing more: the step's frames as a WAIT, facing kept), the bomb live there;
    /// - **and now misses:** split (a Zol or Vire the swing split is gone, the ledger no longer holds it pending), or
    ///   pending and no longer hurt by the bomb played out again from the step's end ([`blast_victims`]: the swing's
    ///   flash and shove in the state; empty when the step ends past the blast).
    ///
    /// A target both miss, or whose bomb had no play from the step's start, is left to the settlement; landed and
    /// killed first are none of the charge's. The spoiled targets are charged in the ledger
    /// ([`FutureCreditLedger::charge`]) and reported ([`Credit::spoiled`]); a target already charged is not judged
    /// again.
    fn relook<N: Nes>(&mut self, m: &mut Machine<N>, ledger: &mut FutureCreditLedger, unswung: &[(u64, Vec<u8>)]) {
        let mut ids: Vec<u64> = self.credit.swung.iter().map(|&(id, _, _)| id).collect();
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            let Some(p) = ledger.predictions().iter().find(|p| p.id == id && p.is_bomb()) else {
                continue;
            };
            let Some((_, caught)) = unswung.iter().find(|(u, _)| *u == id) else {
                continue;
            };
            let weapon = p.weapon.expect("a bomb's prediction has its weapon");
            let mut targets: Vec<u8> = self.credit.swung.iter().filter(|s| s.0 == id).map(|s| s.1).collect();
            targets.sort_unstable();
            targets.dedup();
            targets.retain(|t| {
                caught.contains(t) && !p.charged.contains(t) && !p.landed.contains(t) && !p.killed_first.contains(t)
            });
            let (pending, mut spoiled): (Vec<u8>, Vec<u8>) = targets.into_iter().partition(|&t| p.pending(t) > 0);
            if !pending.is_empty() {
                let hurt = blast_victims(m, weapon);
                spoiled.extend(pending.into_iter().filter(|t| !hurt.contains(t)));
            }
            if let Some(early) = ledger.charge(id, &spoiled) {
                self.credit.spoiled.push(early);
            }
        }
    }
}

/// What each bomb would catch were Link to do nothing more: for every bomb prediction with a target still to be
/// judged (pending, not charged) whose bomb is live (`$12`/`$13`, [`crate::bombs::bomb_live`]) in the machine as it
/// stands, its id and [`blast_victims`] played from here. [`crate::session::Session`] calls it at a step's start,
/// before the step's frames, under `LookAhead::All` alone, and only where the step can touch a target: it swings
/// (`swings`: SWORD, BEAMS, ARROW, or a step played by hand) or a blade, shot or arrow is already out (object slots
/// `$0D`, `$0E`, `$12`, the weapons whose touch [`Credit::swung`] records). [`Change::relook`] charges only what it
/// catches (the lead, Dec 20). The machine is restored (a recording cut back to here, as the look-ahead's).
pub(crate) fn unswung_catches<N: Nes>(
    m: &mut Machine<N>,
    ledger: &FutureCreditLedger,
    swings: bool,
) -> Vec<(u64, Vec<u8>)> {
    const OBJ_STATE: usize = 0xAC;
    use crate::ledger::{ARROW, SHOT, SWORD};
    let ram = m.nes.ram();
    if !swings && [SWORD, SHOT, ARROW].iter().all(|&s| ram[OBJ_STATE + usize::from(s)] == 0) {
        return Vec::new();
    }
    let bombs: Vec<(u64, AnimationKind)> = ledger
        .predictions()
        .iter()
        .filter(|p| p.is_bomb() && p.enemy_hits.iter().any(|&(t, d)| d > 0 && !p.charged.contains(&t)))
        .filter_map(|p| p.weapon.map(|w| (p.id, w)))
        .filter(|&(_, w)| crate::bombs::bomb_live(ram, weapon_slot(w)))
        .collect();
    bombs.into_iter().map(|(id, weapon)| (id, blast_victims(m, weapon))).collect()
}

/// The object slots bomb `weapon`'s own blast hurts (a drop or a kill by its slot) played out from the machine as it
/// stands: Link still, hearts held full, the other weapon slots zeroed (as [`Change::predict`]), until the bomb has
/// left its fuse and its blast (asm:Bomb_Update; `$30 + $18` frames while its timer ticks) or play stops (another game
/// mode: a room change, game over), at most [`LOOK_AHEAD_MAX_FRAMES`]. The machine is restored.
fn blast_victims<N: Nes>(m: &mut Machine<N>, weapon: AnimationKind) -> Vec<u8> {
    const GAME_MODE: usize = 0x12;
    const PLAY: u8 = 5;
    let state = usize::from(0xAC + weapon_slot(weapon));
    let saved = m.nes.snapshot();
    let rendered = m.nes.rendered();
    for var in disabled_slots(weapon) {
        m.nes.poke(var.addr(), 0);
    }
    // Which slots, not how much: a kill's damage is no matter here.
    let mut log = FrameLog::default();
    let mut before = HitFrame::read(m.nes.ram());
    for frame in 1..=u64::from(LOOK_AHEAD_MAX_FRAMES) {
        let ram = m.nes.ram();
        if !matches!(ram[state], 0x12 | 0x13) || ram[GAME_MODE] != PLAY {
            break;
        }
        m.nes.poke(Var::HeartsAndContainers.addr(), 0xFF);
        m.nes.run_frame(0, false);
        let after = HitFrame::read(m.nes.ram());
        before.log(&after, frame, &mut log);
        before = after;
    }
    m.nes.restore_keeping_frame(&saved, rendered);
    let own = weapon_bits(weapon);
    // A slot that split (a Zol or Vire the swing hit splitting in the window) may hold a child after it: the blast's
    // hits there are no hits on the monster the swing touched (as `Change::predict`).
    let split_at: Vec<(u8, u64)> = log.hits.iter().filter(|h| h.split).map(|h| (h.slot, h.frame)).collect();
    let reborn = |h: &crate::ledger::FrameHit| split_at.iter().any(|&(slot, at)| slot == h.slot && h.frame > at);
    log.hits
        .iter()
        .filter(|h| h.weapons & own != 0 && (h.damage > 0 || h.killed) && !reborn(h))
        .map(|h| h.slot)
        .collect()
}

/// `weapon`'s prediction with nothing seen yet; with `account`, a swing's own shot or fire.
fn swing_prediction(weapon: AnimationKind, rod: bool, account: Option<(SwingAccount, Option<MagicEnd>)>) -> Prediction {
    let (swing, end) = account.unzip();
    let end = end.flatten();
    Prediction { weapon: Some(weapon), rod: rod || end.is_some(), end, swing, ..Prediction::default() }
}

/// A bomb or fire slot (`$10`, `$11`): where the book lights its fire.
fn fire_slot(var: Var) -> bool {
    matches!(var, Var::BombOrFlameAnimation | Var::BombOrFlameAnimation2)
}

/// The look-ahead zeroes every weapon slot but the one it follows.
fn disabled_slots(weapon: AnimationKind) -> Vec<Var> {
    let keep = match weapon {
        AnimationKind::Beams | AnimationKind::Magic => Var::BeamAnimation,
        AnimationKind::Bomb1 | AnimationKind::Flame1 => Var::BombOrFlameAnimation,
        AnimationKind::Bomb2 | AnimationKind::Flame2 => Var::BombOrFlameAnimation2,
        AnimationKind::Arrow => Var::ArrowMagicAnimation,
        AnimationKind::Boomerang => Var::BaitOrBoomerangAnimation,
        AnimationKind::Bait => panic!("no look-ahead for {weapon:?}"),
    };
    [
        Var::BeamAnimation,
        Var::BombOrFlameAnimation,
        Var::BombOrFlameAnimation2,
        Var::BaitOrBoomerangAnimation,
        Var::ArrowMagicAnimation,
    ]
    .into_iter()
    .filter(|&v| v != keep)
    .collect()
}

/// Enemy health drops, kills and new stuns from `prev` to `curr`.  Gleeok's attached heads share one HP byte, so a
/// hit on them is credited once (the largest credit among them), to the head that took it or fell. The big Digdogger
/// is never hit: no weapon touches it and nothing lowers its HP (attribute `$20`,
/// asm:Collision_CheckMonsterVsWeaponsAndLink), and the recorder's split clears its type without the death code
/// (asm:Digdogger_HandleFlute@MakeChildren; a child may take another big one's slot). Until Audit79 (Dec 5) the split
/// read as a 15-HP boss kill, and `reward-boss-hit` paid whatever step saw it; the split pays `reward-recorder-split`
/// on its RECORDER step only (`env::critic`).
///
/// A Vire or a Zol that split in the step (`splits`, the frame log's [`crate::ledger::FrameLog::splits`]: the slot and
/// the HP it had left) is no kill (2.0.3.0, the owner, Dec 5: "the split pays nothing on whatever step sees it"): the
/// split destroys it and makes its Red Keese or Gels without the death code (asm:Vire_Update@SplitUp,
/// asm:Zol_State2Split). Only the HP a weapon took in the step before it split is a hit (a Zol splits on the frame
/// after the hit, asm:Zol_CheckCollisions). Until then its leftover HP was read as a kill on that step.
fn observe_damage(
    prev: &GameView,
    curr: &GameView,
    splits: &[(u8, i32)],
    by_damage: bool,
    hits: &mut Vec<(u8, i32)>,
    stuns: &mut Vec<u8>,
    kills: &mut Vec<u8>,
) {
    let mut gleeok_hit: Option<(u8, i32)> = None;
    for enemy in &prev.enemies {
        if enemy.is_dying() || enemy.is_big_digdogger() {
            continue;
        }
        if matches!(enemy.id, enemy::VIRE | enemy::ZOL)
            && let Some(&(_, left)) = splits.iter().find(|&&(slot, _)| slot == enemy.index)
        {
            if enemy.health > left {
                add_hit(hits, enemy.index, enemy.health - left);
            }
            continue;
        }
        let gleeok_head = enemy.id == enemy::GLEEOK_NECK_HEAD;
        let mut credit = |hits: &mut Vec<(u8, i32)>, dmg: i32| {
            if !gleeok_head {
                add_hit(hits, enemy.index, dmg);
            } else if gleeok_hit.is_none_or(|(_, best)| dmg > best) {
                gleeok_hit = Some((enemy.index, dmg));
            }
        };
        let killed = if enemy.health > 0 { enemy.health } else { 1 };
        match curr.enemy_by_index(enemy.index) {
            Some(now) => {
                let dmg = enemy.health - now.health;
                // A dying monster's health byte is what the killing hit left of it, not 0: by the byte's fall, a
                // monster two weapons killed on one frame counts short ([`crate::ledger::FrameLog::by_damage`]).
                if dmg > 0 && !(by_damage && now.is_dying()) {
                    credit(hits, dmg);
                } else if now.is_dying() {
                    credit(hits, killed);
                }
                if now.is_dying() {
                    kills.push(enemy.index);
                }
                if now.is_stunned() && !enemy.is_stunned() {
                    stuns.push(enemy.index);
                }
            }
            // A Zora destroys itself after a dive (asm:Zora_Update@DestroyIfDived), and a step can span a whole
            // surface-and-dive cycle. A killed one turns into a dropped item ($60, metastate $14,
            // asm:Obj_EndMetastate) in its slot (or is still dying, handled above): only that is a kill. Boulders,
            // which destroy themselves off screen, are hazards, not enemies, so they never get here.
            None if enemy.id == enemy::ZORA && curr.item_by_index(enemy.index as i8).is_none() => {}
            None => {
                credit(hits, killed);
                kills.push(enemy.index);
            }
        }
    }
    if let Some((index, dmg)) = gleeok_hit {
        add_hit(hits, index, dmg);
    }
}

/// Weapon hits the frame log saw on monsters born inside the step (FableReward82 P2, the owner's Digdogger line
/// "bomb → recorder → bomb"): a slot that held no followed enemy at `prev` (empty, or the big Digdogger whose split
/// made the small ones in its slot and the next, asm:Digdogger_HandleFlute@MakeChildren) and holds one at `curr`.
/// [`observe_damage`] walks `prev`'s enemies only, so a blast on a child in the step it appears was never observed
/// and never paid. The log's frames hold the drop and the weapons that touched it ([`crate::ledger::HitFrame::log`]).
fn observe_newborn(prev: &GameView, curr: &GameView, log: &FrameLog, hits: &mut Vec<(u8, i32)>, kills: &mut Vec<u8>) {
    for h in log.hits.iter().filter(|h| h.weapons != 0 && !h.split && (h.damage > 0 || h.killed)) {
        if prev.enemy_by_index(h.slot).is_some_and(|e| !e.is_big_digdogger()) || curr.enemy_by_index(h.slot).is_none() {
            continue;
        }
        add_hit(hits, h.slot, h.damage);
        if h.killed && !kills.contains(&h.slot) {
            kills.push(h.slot);
        }
    }
}

/// Items gone from `prev` to `curr` before their timers ran out (picked up). The lifetime byte counts half-frames
/// (asm:Drop_UpdateItem decrements it every other frame): an item expires 2·timer−1 or 2·timer
/// frames after `prev`, by frame parity.
fn observe_items(prev: &GameView, curr: &GameView, items: &mut Vec<i16>) {
    let elapsed = curr.frame.saturating_sub(prev.frame);
    for item in &prev.items {
        if curr.item_by_index(item.index).is_none() && elapsed + 1 < 2 * item.timer as u64 {
            items.push(item.id);
        }
    }
}

#[cfg(test)]
mod tests {
    //! Damage/item/health observation and look-ahead credit on RAM images (no emulator).
    use super::*;
    use crate::enums::{enemy, item};
    use crate::executor::tests::{Script, playable, scripted};
    use crate::game_map::GameMap;
    use crate::tables::{self, RAM_SIZE};

    const SLOT: usize = 3;

    fn image(ram: &[u8; 0x800]) -> [u8; RAM_SIZE] {
        let mut out = [0u8; RAM_SIZE];
        out[..0x800].copy_from_slice(ram);
        out
    }

    fn view(ram: &[u8; 0x800], frame: u64) -> Arc<GameView> {
        static MAP: std::sync::LazyLock<Arc<GameMap>> =
            std::sync::LazyLock::new(|| Arc::new(GameMap::builtin()));
        Arc::new(GameView::new(&image(ram), frame, false, MAP.clone()))
    }

    /// A Stalfos with `health` hearts in slot 3, far from Link.
    fn with_stalfos(health: u8) -> [u8; 0x800] {
        let mut ram = playable();
        ram[tables::OBJ_ID.0 + SLOT] = enemy::STALFOS;
        ram[tables::OBJ_HEALTH.0 + SLOT] = health << 4;
        (
            ram[tables::OBJ_POS_X.0 + SLOT],
            ram[tables::OBJ_POS_Y.0 + SLOT],
        ) = (40, 100);
        ram
    }

    fn change(
        m: &mut Machine<Script>,
        prev: Arc<GameView>,
        curr: Arc<GameView>,
        ledger: &mut FutureCreditLedger,
        look_ahead: bool,
    ) -> Change {
        change_with_menu(m, prev, curr, ledger, look_ahead, 0)
    }

    /// A step of 4 played frames behind `menu_frames` on the item sub-screen.
    fn change_with_menu(
        m: &mut Machine<Script>,
        prev: Arc<GameView>,
        curr: Arc<GameView>,
        ledger: &mut FutureCreditLedger,
        look_ahead: bool,
        menu_frames: u32,
    ) -> Change {
        let option = OptionResult {
            frames: 4 + menu_frames,
            interrupt: None,
            control_frames: 4,
            projectile_blocks: Vec::new(),
            clip: None,
            menu_frames,
            split: None,
            wand: None,
        };
        Change::new(
            m,
            prev,
            curr,
            Action::parse("WAIT 4").unwrap(),
            option,
            ActionMask::default(),
            ledger,
            if look_ahead { LookAhead::All } else { LookAhead::Off },
            &[],
        )
    }

    fn observe(prev: &[u8; 0x800], curr: &[u8; 0x800], elapsed: u64) -> Change {
        let mut m = scripted(*curr, |_, _| {});
        let mut ledger = FutureCreditLedger::default();
        change(
            &mut m,
            view(prev, 100),
            view(curr, 100 + elapsed),
            &mut ledger,
            false,
        )
    }

    #[test]
    fn damage_kills_dying_enemies_and_new_stuns() {
        let prev = with_stalfos(3);
        let mut hurt = prev;
        hurt[tables::OBJ_HEALTH.0 + SLOT] = 1 << 4;
        assert_eq!(observe(&prev, &hurt, 4).enemies_hit, vec![(SLOT as u8, 2)]);

        // Gone from its slot or in the death sparkle: credited with the health it had left.
        let mut gone = prev;
        gone[tables::OBJ_ID.0 + SLOT] = 0;
        assert_eq!(observe(&prev, &gone, 4).enemies_hit, vec![(SLOT as u8, 3)]);
        let mut dying = prev;
        dying[tables::OBJ_SPAWN_STATE.0 + SLOT] = 0x10;
        assert_eq!(observe(&prev, &dying, 4).enemies_hit, vec![(SLOT as u8, 3)]);
        // A zero-health enemy still counts as one hit when it dies.
        let weak = with_stalfos(0);
        let mut killed = weak;
        killed[tables::OBJ_ID.0 + SLOT] = 0;
        assert_eq!(
            observe(&weak, &killed, 4).enemies_hit,
            vec![(SLOT as u8, 1)]
        );
        // Already dying before the step: nothing more to credit.
        assert_eq!(observe(&dying, &gone, 4).enemies_hit, vec![]);

        // F038: objects that destroy themselves are no kills: a boulder that left the screen (a hazard) and a
        // Zora whose dive ended (gone, whatever ObjState it had at the step's start: a step can span a whole
        // surface-and-dive cycle).
        let mut boulder = playable();
        boulder[tables::OBJ_ID.0 + SLOT] = 0x20;
        boulder[tables::OBJ_HEALTH.0 + SLOT] = 0xF0;
        boulder[tables::OBJ_POS_Y.0 + SLOT] = 0xEE;
        let mut empty = boulder;
        empty[tables::OBJ_ID.0 + SLOT] = 0;
        assert_eq!(observe(&boulder, &empty, 4).enemies_hit, vec![]);
        let mut zora = playable();
        zora[tables::OBJ_ID.0 + SLOT] = enemy::ZORA;
        zora[tables::OBJ_HEALTH.0 + SLOT] = 0x20;
        zora[tables::OBJ_STATUS.0 + SLOT] = 5;
        let mut dived = zora;
        dived[tables::OBJ_ID.0 + SLOT] = 0;
        assert_eq!(observe(&zora, &dived, 4).enemies_hit, vec![]);
        zora[tables::OBJ_STATUS.0 + SLOT] = 3;
        assert_eq!(observe(&zora, &dived, 4).enemies_hit, vec![]);
        // A killed Zora becomes a dropped item ($60) in its slot.
        let mut dropped = dived;
        dropped[tables::OBJ_ID.0 + SLOT] = 0x60;
        assert_eq!(observe(&zora, &dropped, 4).enemies_hit, vec![(SLOT as u8, 2)]);

        let mut stunned = prev;
        stunned[tables::OBJ_STUN_TIMER.0 + SLOT] = 0x10;
        assert_eq!(
            observe(&prev, &stunned, 4).enemies_stunned,
            vec![SLOT as u8]
        );
        let mut still = stunned;
        still[tables::OBJ_STUN_TIMER.0 + SLOT] = 0x0C;
        assert_eq!(observe(&stunned, &still, 4).enemies_stunned, vec![]);
    }

    /// `set_weapon_hits_only`: a step credits what the frame log saw weapons take. A monster gone by itself (its slot
    /// emptied under no weapon) stays observed and pays nothing; a sword's hit pays as without the switch.
    #[test]
    fn a_monster_that_leaves_by_itself_is_no_hit_under_the_switch() {
        let prev = with_stalfos(3);
        let mut gone = prev;
        gone[tables::OBJ_ID.0 + SLOT] = 0;
        let mut hurt = prev;
        hurt[tables::OBJ_HEALTH.0 + SLOT] = 1 << 4;
        let sword = weapon_bit(crate::ledger::SWORD);
        for (after, damage, weapons, paid) in [(gone, 3, 0, vec![]), (hurt, 2, sword, vec![(SLOT as u8, 2)])] {
            for only in [false, true] {
                let mut m = scripted(after, |_, _| {});
                m.hits.hits.push(crate::ledger::FrameHit {
                    frame: 101, slot: SLOT as u8, kind: enemy::STALFOS, damage, killed: weapons == 0, stunned: false,
                    weapons, blast: false, split: false, gone: weapons == 0,
                });
                let mut ledger = FutureCreditLedger::default();
                ledger.weapon_hits_only = only;
                let c = change(&mut m, view(&prev, 100), view(&after, 104), &mut ledger, false);
                let all = vec![(SLOT as u8, damage)];
                assert_eq!(c.observed.enemies_hit, all, "{weapons} {only}");
                assert_eq!(c.enemies_hit, if only { paid.clone() } else { all }, "{weapons} {only}");
            }
        }
    }

    /// A kill is observed whether or not the game counts it in RoomKills (a Vire's Red Keese): the slot empties or
    /// starts dying.  A dived Zora and a mere hit are no kills.
    #[test]
    fn kills_are_observed_without_room_kills() {
        let mut keese = playable();
        keese[tables::OBJ_ID.0 + SLOT] = enemy::RED_KEESE;
        keese[tables::OBJ_HEALTH.0 + SLOT] = 0x10;
        let mut gone = keese;
        gone[tables::OBJ_ID.0 + SLOT] = 0;
        let kill = observe(&keese, &gone, 4);
        assert_eq!(kill.observed.enemies_killed, vec![SLOT as u8]);
        assert_eq!(kill.state.room_kills(), kill.previous.room_kills());
        let mut dying = keese;
        dying[tables::OBJ_SPAWN_STATE.0 + SLOT] = 0x10;
        assert_eq!(observe(&keese, &dying, 4).observed.enemies_killed, vec![SLOT as u8]);
        let stalfos = with_stalfos(3);
        let mut hurt = stalfos;
        hurt[tables::OBJ_HEALTH.0 + SLOT] = 1 << 4;
        assert!(observe(&stalfos, &hurt, 4).observed.enemies_killed.is_empty());
        let mut zora = playable();
        zora[tables::OBJ_ID.0 + SLOT] = enemy::ZORA;
        zora[tables::OBJ_STATUS.0 + SLOT] = 5;
        let mut dived = zora;
        dived[tables::OBJ_ID.0 + SLOT] = 0;
        assert!(observe(&zora, &dived, 4).observed.enemies_killed.is_empty());
    }

    /// Gleeok with two necks (type $43 in slot 1): heads at (0x70, 0x80) and (0x88, 0x80), sharing slot 5's HP $A0.
    fn with_gleeok() -> [u8; 0x800] {
        let mut ram = playable();
        ram[tables::OBJ_ID.0 + 1] = enemy::GLEEOK2;
        ram[tables::OBJ_HEALTH.0 + 1] = 0xA0;
        ram[tables::OBJ_HEALTH.0 + crate::game::GLEEOK_HEAD_SLOT] = 0xA0;
        for (neck, x) in [(0, 0x70), (1, 0x88)] {
            ram[crate::game::GLEEOK_NECK_X[neck] + 4] = x;
            ram[crate::game::GLEEOK_NECK_Y[neck] + 4] = 0x80;
        }
        ram
    }

    /// The env sees one enemy per attached head and the neck base as a hazard; a hit on the shared HP pays once,
    /// the base's and a flying head's pay nothing, and a cut head is one hit and one kill.
    #[test]
    fn gleeok_heads_are_the_enemies_and_share_one_hit() {
        let prev = with_gleeok();
        let seen = view(&prev, 0);
        let heads: Vec<_> = seen.enemies.iter().map(|e| (e.index, e.id, e.position.x, e.health)).collect();
        assert_eq!(
            heads.iter().copied().collect::<std::collections::BTreeSet<_>>(),
            [(2, enemy::GLEEOK_NECK_HEAD, 0x70, 10), (3, enemy::GLEEOK_NECK_HEAD, 0x88, 10)].into()
        );
        assert!(seen.hazards.iter().any(|h| h.index == 1));

        let mut hit = prev;
        hit[tables::OBJ_HEALTH.0 + crate::game::GLEEOK_HEAD_SLOT] = 0x80;
        let hits = observe(&prev, &hit, 4).enemies_hit;
        assert!(hits.len() == 1 && hits[0].1 == 2, "{hits:?}");

        let mut base = prev;
        base[tables::OBJ_HEALTH.0 + 1] = 0x80;
        assert_eq!(observe(&prev, &base, 4).enemies_hit, vec![]);

        let mut flying = prev;
        flying[tables::OBJ_ID.0 + 7] = enemy::GLEEOK_HEAD;
        flying[tables::OBJ_HEALTH.0 + 7] = 0xF0;
        let mut landed = flying;
        landed[tables::OBJ_ID.0 + 7] = 0;
        let gone = observe(&flying, &landed, 4);
        assert!(gone.enemies_hit.is_empty() && gone.observed.enemies_killed.is_empty());

        // Neck 0's head falls: its bit in $511, the shared HP reset to $60 for the next head.
        let mut low = prev;
        low[tables::OBJ_HEALTH.0 + crate::game::GLEEOK_HEAD_SLOT] = 0x20;
        let mut cut = low;
        cut[crate::game::GLEEOK_DEAD_NECK_MASK] = 1;
        cut[tables::OBJ_HEALTH.0 + crate::game::GLEEOK_HEAD_SLOT] = 0x60;
        let fell = observe(&low, &cut, 4);
        assert_eq!((fell.enemies_hit, fell.observed.enemies_killed), (vec![(2, 2)], vec![2]));
    }

    #[test]
    fn vanished_items_count_as_pickups_only_before_their_timer_runs_out() {
        let mut prev = playable();
        prev[tables::OBJ_ID.0 + 2] = 0x60;
        prev[tables::OBJ_STATUS.0 + 2] = item::HEART as u8;
        prev[tables::ITEM_TIMER.0 + 2] = 8;
        let mut curr = prev;
        curr[tables::OBJ_ID.0 + 2] = 0;
        // The timer counts half-frames: timer 8 lives 15 or 16 more frames.
        assert_eq!(observe(&prev, &curr, 14).items_gained, vec![item::HEART]);
        assert_eq!(
            observe(&prev, &curr, 15).items_gained,
            vec![],
            "expired, not taken"
        );
        assert_eq!(observe(&prev, &prev, 2).items_gained, vec![]);
    }

    #[test]
    fn container_changes_count_whole_hearts() {
        let prev = playable(); // 3 of 3 hearts
        let mut up = prev;
        up[Var::HeartsAndContainers.addr() as usize] = 0x33;
        let c = observe(&prev, &up, 4);
        assert_eq!((c.health_gained, c.health_lost), (1.0, 0.0));
        let c = observe(&up, &prev, 4);
        assert_eq!((c.health_gained, c.health_lost), (0.0, 1.0));
        let mut half = prev;
        half[Var::HeartsAndContainers.addr() as usize] = 0x21;
        half[Var::PartialHearts.addr() as usize] = 0x7F;
        let c = observe(&prev, &half, 4);
        assert_eq!((c.health_gained, c.health_lost), (0.0, 1.5));
        // a container pickup (both nibbles +1) in the step that also costs half a heart: 5 of 6 -> 5.5 of 7
        let mut prev = playable();
        prev[Var::HeartsAndContainers.addr() as usize] = 0x54;
        prev[Var::PartialHearts.addr() as usize] = 0xFF;
        let mut curr = prev;
        curr[Var::HeartsAndContainers.addr() as usize] = 0x65;
        curr[Var::PartialHearts.addr() as usize] = 0x7F;
        let c = observe(&prev, &curr, 4);
        assert_eq!((c.health_gained, c.health_lost), (1.0, 0.5));
    }

    #[test]
    fn changing_rooms_observes_nothing_and_settles_predictions() {
        let prev = with_stalfos(3);
        let mut next = prev;
        next[Var::Location.addr() as usize] = 0x45;
        next[tables::OBJ_ID.0 + SLOT] = 0;
        let mut m = scripted(next, |_, _| {});
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(Prediction {
            enemy_hits: vec![(1, 1)],
            weapon: Some(AnimationKind::Bomb1),
            ..Default::default()
        });
        let c = change(
            &mut m,
            view(&prev, 100),
            view(&next, 104),
            &mut ledger,
            true,
        );
        assert!(c.changed_location() && c.enemies_hit.is_empty());
        assert!(ledger.predictions().is_empty());
        let s = &c.credit.settled[0];
        assert!(s.cut_short && s.unlanded == vec![1] && !s.spoiled(), "taken back, no spoil: {s:?}");
    }

    /// The weapon slot `slot` (`crate::ledger::SHOT`, `BOMB_1`, `ARROW`, ...) lies on the Stalfos (40, 100).
    fn aim(ram: &mut [u8; 0x800], slot: u8) {
        (ram[tables::OBJ_POS_X.0 + usize::from(slot)], ram[tables::OBJ_POS_Y.0 + usize::from(slot)]) = (40, 100);
    }

    /// A ram with the Stalfos and a beam just fired at it.
    fn beam_at_stalfos(health: u8) -> [u8; 0x800] {
        let mut fired = with_stalfos(health);
        fired[Var::BeamAnimation.addr() as usize] = 16;
        aim(&mut fired, crate::ledger::SHOT);
        fired
    }

    /// Beam fired at frame 0 of the script: it hits the Stalfos on frame 5 and ends on frame 8.
    fn beam_script(frame: u64, ram: &mut [u8; 0x800]) {
        if frame >= 5 {
            ram[tables::OBJ_HEALTH.0 + SLOT] = 2 << 4;
        }
        if frame >= 8 {
            ram[Var::BeamAnimation.addr() as usize] = 0;
        }
    }

    #[test]
    fn look_ahead_credits_the_firing_step_once() {
        let prev = with_stalfos(3);
        let mut fired = beam_at_stalfos(3);
        fired[Var::BombOrFlameAnimation.addr() as usize] = 0x05; // another slot, zeroed for the look-ahead
        let mut m = scripted(fired, beam_script);
        let mut ledger = FutureCreditLedger::default();
        let c = change(
            &mut m,
            view(&prev, 100),
            view(&fired, 104),
            &mut ledger,
            true,
        );
        assert_eq!(
            c.enemies_hit,
            vec![(SLOT as u8, 1)],
            "credited when the beam leaves"
        );
        assert_eq!(c.observed, Observed::default(), "nothing landed yet");
        assert_eq!(ledger.predictions().len(), 1);
        assert_eq!(ledger.predictions()[0].frame, 4, "the played frames' clock");
        assert_eq!(c.credit.predictions, ledger.predictions());
        // The look-ahead ran on a copy: the machine, its frame counter and the other slot are untouched.
        assert_eq!(m.nes.ram, fired);
        assert_eq!(m.frame, 0);
        assert!(m.nes.buttons.iter().all(|&b| b == 0));

        // The real hit lands on a later step: not rewarded again, and the beam is settled with nothing to take back.
        let mut landed = fired;
        landed[tables::OBJ_HEALTH.0 + SLOT] = 2 << 4;
        landed[Var::BeamAnimation.addr() as usize] = 0;
        let mut m = scripted(landed, |_, _| {});
        let c = change(
            &mut m,
            view(&fired, 104),
            view(&landed, 112),
            &mut ledger,
            true,
        );
        assert_eq!(c.enemies_hit, vec![]);
        assert_eq!(c.observed.enemies_hit, vec![(SLOT as u8, 1)], "seen when it lands");
        assert!(ledger.predictions().is_empty());
        assert!(c.credit.settled.len() == 1 && !c.credit.settled[0].any_unlanded());

        // Without look-ahead the hit is credited when observed.
        let mut ledger = FutureCreditLedger::default();
        let mut m = scripted(fired, beam_script);
        let c = change(
            &mut m,
            view(&prev, 100),
            view(&fired, 104),
            &mut ledger,
            false,
        );
        assert!(c.enemies_hit.is_empty() && ledger.predictions().is_empty());
        let c = change(
            &mut m,
            view(&fired, 104),
            view(&landed, 112),
            &mut ledger,
            false,
        );
        assert_eq!(c.enemies_hit, vec![(SLOT as u8, 1)]);
    }

    /// 2.0.3.0 (A): the look-ahead credits only its weapon's own hits. A beam that passes far from the Stalfos when
    /// he loses HP in the window (something else hurt him) is credited nothing.
    #[test]
    fn look_ahead_credits_only_its_own_weapons_hits() {
        let prev = with_stalfos(3);
        let mut fired = with_stalfos(3);
        fired[Var::BeamAnimation.addr() as usize] = 16;
        (fired[tables::OBJ_POS_X.0 + 0x0E], fired[tables::OBJ_POS_Y.0 + 0x0E]) = (160, 60);
        let mut m = scripted(fired, beam_script);
        let mut ledger = FutureCreditLedger::default();
        let c = change(&mut m, view(&prev, 100), view(&fired, 104), &mut ledger, true);
        assert!(c.enemies_hit.is_empty() && ledger.predictions().is_empty());
    }

    #[test]
    fn a_weapon_already_active_does_not_look_ahead_again() {
        let fired = beam_at_stalfos(3);
        let mut m = scripted(fired, beam_script);
        let mut ledger = FutureCreditLedger::default();
        let c = change(
            &mut m,
            view(&fired, 100),
            view(&fired, 104),
            &mut ledger,
            true,
        );
        assert!(c.enemies_hit.is_empty() && ledger.predictions().is_empty());
    }

    /// A look-ahead only runs when it can credit something: a beam fired in a room without a live enemy emulates no
    /// frame (and predicts nothing); with a Stalfos there, it runs.
    #[test]
    fn no_look_ahead_without_a_live_enemy() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static FRAMES: AtomicU64 = AtomicU64::new(0);
        fn counted(frame: u64, ram: &mut [u8; 0x800]) {
            FRAMES.fetch_add(1, Ordering::Relaxed);
            beam_script(frame, ram);
        }
        for (prev, runs) in [(playable(), false), (with_stalfos(3), true)] {
            let mut fired = prev;
            fired[Var::BeamAnimation.addr() as usize] = 16;
            aim(&mut fired, crate::ledger::SHOT);
            let mut m = scripted(fired, counted);
            let mut ledger = FutureCreditLedger::default();
            FRAMES.store(0, Ordering::Relaxed);
            let c = change(&mut m, view(&prev, 100), view(&fired, 104), &mut ledger, true);
            assert_eq!(FRAMES.load(Ordering::Relaxed) > 0, runs);
            assert_eq!(c.enemies_hit.is_empty(), !runs);
            assert_eq!(ledger.predictions().is_empty(), !runs);
            assert_eq!(m.nes.ram, fired);
        }
    }

    /// F054: a second weapon fired at an enemy another weapon's pending prediction already kills is not credited
    /// again; over the firing steps and the landing step the 1-hp Stalfos pays one hit.
    #[test]
    fn a_second_weapon_is_credited_only_its_marginal_effect() {
        let kill = |frame: u64, ram: &mut [u8; 0x800]| {
            if frame >= 5 {
                ram[tables::OBJ_SPAWN_STATE.0 + SLOT] = 0x10;
            }
            if frame >= 8 {
                ram[Var::BeamAnimation.addr() as usize] = 0;
                ram[Var::ArrowMagicAnimation.addr() as usize] = 0;
            }
        };
        let prev = with_stalfos(1);
        let beam = beam_at_stalfos(1);
        let mut ledger = FutureCreditLedger::default();
        let mut m = scripted(beam, kill);
        let a = change(&mut m, view(&prev, 100), view(&beam, 104), &mut ledger, true);
        assert_eq!(a.enemies_hit, vec![(SLOT as u8, 1)]);
        assert_eq!(a.credit.predictions[0].kills, vec![SLOT as u8]);
        let mut arrow = beam;
        arrow[Var::ArrowMagicAnimation.addr() as usize] = 10;
        aim(&mut arrow, crate::ledger::ARROW);
        let mut m = scripted(arrow, kill);
        let b = change(&mut m, view(&beam, 104), view(&arrow, 108), &mut ledger, true);
        assert_eq!(b.enemies_hit, vec![], "already promised by the beam");
        let mut landed = arrow;
        landed[tables::OBJ_ID.0 + SLOT] = 0;
        let mut m = scripted(landed, |_, _| {});
        let c = change(&mut m, view(&arrow, 108), view(&landed, 112), &mut ledger, true);
        assert_eq!(c.observed.enemies_hit, vec![(SLOT as u8, 1)]);
        assert_eq!(c.enemies_hit, vec![], "the landing pays nothing more");
    }

    /// F054 (wrong slot): a beam predicted to hit the Stalfos finishes without hitting him; when the sword hits him
    /// later, that hit is credited. 2.0.3.0 (C): the beam is settled with its hit unlanded, for the critic to take
    /// back.
    #[test]
    fn a_finished_weapons_unused_prediction_is_settled_unlanded() {
        let prev = with_stalfos(3);
        let fired = beam_at_stalfos(3);
        let mut ledger = FutureCreditLedger::default();
        let mut m = scripted(fired, beam_script);
        let c = change(&mut m, view(&prev, 100), view(&fired, 104), &mut ledger, true);
        assert_eq!(c.enemies_hit, vec![(SLOT as u8, 1)]);
        let id = c.credit.predictions[0].id;
        // The beam ends; the Stalfos is untouched (it hit something else).
        let mut ended = fired;
        ended[Var::BeamAnimation.addr() as usize] = 0;
        let mut m = scripted(ended, |_, _| {});
        let c = change(&mut m, view(&fired, 104), view(&ended, 112), &mut ledger, true);
        assert!(c.enemies_hit.is_empty() && ledger.predictions().is_empty());
        let s = &c.credit.settled[0];
        assert_eq!((s.id, s.unlanded.clone(), s.weapon), (id, vec![SLOT as u8], Some(AnimationKind::Beams)));
        // A later sword hit on him is new credit.
        let mut stabbed = ended;
        stabbed[tables::OBJ_HEALTH.0 + SLOT] = 2 << 4;
        let mut m = scripted(stabbed, |_, _| {});
        let c = change(&mut m, view(&ended, 112), view(&stabbed, 120), &mut ledger, true);
        assert_eq!(c.enemies_hit, vec![(SLOT as u8, 1)]);
    }

    /// A bomb just laid on the 3-HP Stalfos (`$10` in its fuse, `$12`).
    fn bomb_at_stalfos() -> [u8; 0x800] {
        let mut fired = with_stalfos(3);
        fired[Var::BombOrFlameAnimation.addr() as usize] = 0x12;
        aim(&mut fired, crate::ledger::BOMB_1);
        fired
    }

    /// The bomb's blast from frame 3 (state `$13`) kills the Stalfos on its first frame; the bomb is gone on frame 6.
    fn blast(frame: u64, ram: &mut [u8; 0x800]) {
        if frame >= 3 {
            ram[Var::BombOrFlameAnimation.addr() as usize] = 0x13;
            ram[tables::OBJ_HEALTH.0 + SLOT] = 0;
            ram[tables::OBJ_SPAWN_STATE.0 + SLOT] = 0x10;
        }
        if frame >= 6 {
            ram[Var::BombOrFlameAnimation.addr() as usize] = 0;
        }
    }

    /// Lays [`bomb_at_stalfos`] (its look-ahead plays [`blast`]): the step and the ledger.
    fn lay_bomb() -> (Change, FutureCreditLedger) {
        let mut ledger = FutureCreditLedger::default();
        let mut m = scripted(bomb_at_stalfos(), blast);
        let c = change(&mut m, view(&with_stalfos(3), 100), view(&bomb_at_stalfos(), 104), &mut ledger, true);
        (c, ledger)
    }

    #[test]
    fn a_bombs_look_ahead_credits_its_blasts_kill() {
        let (c, ledger) = lay_bomb();
        assert_eq!(c.enemies_hit, vec![(SLOT as u8, 3)]);
        let p = &ledger.predictions()[0];
        assert_eq!((p.weapon, p.kills.clone(), p.wall), (Some(AnimationKind::Bomb1), vec![SLOT as u8], None));
    }

    /// FableFix81 P3: a bomb laid while a hit Vire slides splits in the look-ahead's window, a Red Keese takes its
    /// freed slot, and the blast kills that Keese. The prediction holds nothing for the slot (until then it credited
    /// the Keese's death as the Vire's: `reward-hit` and `reward-bomb-hit`, then a spoil when the real split dropped it).
    #[test]
    fn a_slot_a_split_reuses_in_the_window_is_not_the_parents() {
        let mut prev = playable();
        prev[tables::OBJ_ID.0 + SLOT] = enemy::VIRE;
        prev[tables::OBJ_HEALTH.0 + SLOT] = 0x30;
        (prev[tables::OBJ_POS_X.0 + SLOT], prev[tables::OBJ_POS_Y.0 + SLOT]) = (40, 100);
        let mut fired = prev;
        fired[Var::BombOrFlameAnimation.addr() as usize] = 0x12;
        aim(&mut fired, crate::ledger::BOMB_1);
        fn window(frame: u64, ram: &mut [u8; 0x800]) {
            if frame == 2 {
                (ram[tables::OBJ_ID.0 + SLOT], ram[tables::OBJ_HEALTH.0 + SLOT]) = (enemy::RED_KEESE, 0);
            }
            if frame >= 4 {
                ram[Var::BombOrFlameAnimation.addr() as usize] = 0x13;
                ram[tables::OBJ_SPAWN_STATE.0 + SLOT] = 0x10;
            }
            if frame >= 6 {
                ram[Var::BombOrFlameAnimation.addr() as usize] = 0;
            }
        }
        let mut m = scripted(fired, window);
        let mut ledger = FutureCreditLedger::default();
        let c = change(&mut m, view(&prev, 100), view(&fired, 104), &mut ledger, true);
        assert!(c.enemies_hit.is_empty() && ledger.predictions().is_empty(), "{:?}", c.enemies_hit);
    }

    /// 2.0.3.0 (A), Bombs68's 5x24 split: the recorder clears the big Digdogger's type while a bomb burns; the bomb's
    /// look-ahead credits nothing for it (until 2.0.2.0 a 15-HP boss kill, +1.00).
    #[test]
    fn the_recorders_split_is_not_a_bombs_hit() {
        let mut prev = playable();
        prev[tables::OBJ_ID.0 + 1] = enemy::DIGDOGGER2;
        prev[tables::OBJ_HEALTH.0 + 1] = 0xF0;
        (prev[tables::OBJ_POS_X.0 + 1], prev[tables::OBJ_POS_Y.0 + 1]) = (40, 100);
        let mut fired = prev;
        fired[Var::BombOrFlameAnimation.addr() as usize] = 0x12;
        aim(&mut fired, crate::ledger::BOMB_1);
        fn split(frame: u64, ram: &mut [u8; 0x800]) {
            if frame >= 3 {
                ram[tables::OBJ_ID.0 + 1] = 0;
            }
            if frame >= 6 {
                ram[Var::BombOrFlameAnimation.addr() as usize] = 0;
            }
        }
        let mut m = scripted(fired, split);
        let mut ledger = FutureCreditLedger::default();
        let c = change(&mut m, view(&prev, 100), view(&fired, 104), &mut ledger, true);
        assert!(c.enemies_hit.is_empty() && ledger.predictions().is_empty(), "{:?}", c.enemies_hit);
    }

    /// The step after [`lay_bomb`], played frame by frame on the machine (the per-frame log): `script` from the bomb's
    /// state for 6 frames.
    fn play_after_bomb(ledger: &mut FutureCreditLedger, script: fn(u64, &mut [u8; 0x800])) -> Change {
        let mut m = scripted(bomb_at_stalfos(), script);
        m.step(0, 6);
        let after = m.nes.ram;
        change(&mut m, view(&bomb_at_stalfos(), 104), view(&after, 110), ledger, true)
    }

    /// 2.0.3.0 (D), Bombs68's 5x24 seed 574: a swing lands on the bomb's target before the blast, whose frames then
    /// find it flashing. The swing's hit is held (nothing credited on its step) and the bomb settles spoiled.
    #[test]
    fn a_swing_into_the_fuse_is_held_and_spoils_the_bomb() {
        let (_, mut ledger) = lay_bomb();
        fn swing(frame: u64, ram: &mut [u8; 0x800]) {
            let sword = usize::from(crate::ledger::SWORD);
            if frame == 1 {
                ram[tables::OBJ_STATUS.0 + sword] = 2;
                (ram[tables::OBJ_POS_X.0 + sword], ram[tables::OBJ_POS_Y.0 + sword]) = (40, 100);
                ram[tables::OBJ_HEALTH.0 + SLOT] = 2 << 4;
            }
            if frame == 2 {
                ram[tables::OBJ_STATUS.0 + sword] = 0;
            }
            if frame >= 3 {
                ram[Var::BombOrFlameAnimation.addr() as usize] = 0x13;
            }
            if frame >= 6 {
                ram[Var::BombOrFlameAnimation.addr() as usize] = 0;
            }
        }
        let c = play_after_bomb(&mut ledger, swing);
        assert_eq!(c.observed.enemies_hit, vec![(SLOT as u8, 1)]);
        assert_eq!(c.enemies_hit, vec![], "the swing is held, then dropped");
        let s = &c.credit.settled[0];
        assert!(s.spoiled() && s.landed_nothing() && s.killed_first.is_empty(), "{s:?}");
        assert!(ledger.predictions().is_empty());
    }

    /// The blast lands: nothing credited again, nothing to take back.
    #[test]
    fn a_landed_blast_settles_with_nothing_to_take_back() {
        let (_, mut ledger) = lay_bomb();
        let c = play_after_bomb(&mut ledger, blast);
        assert_eq!(c.observed.enemies_hit, vec![(SLOT as u8, 3)]);
        assert_eq!(c.enemies_hit, vec![]);
        assert!(!c.credit.settled[0].any_unlanded());
    }

    /// Audit79's 3x5b (d3 seed 787, visit 0, BOMB at 1525): the blast kills the Darknut at 1575, inside the MOVE N
    /// that leaves the room. The kill lands the bomb's credit: nothing to take back (until then the exit settled it
    /// unlanded, −0.75 on the step that paid the kill's armed drop).
    #[test]
    fn a_blast_inside_the_step_that_leaves_the_room_lands() {
        let (_, mut ledger) = lay_bomb();
        let mut m = scripted(bomb_at_stalfos(), blast);
        m.step(0, 6);
        let mut next = m.nes.ram;
        next[Var::Location.addr() as usize] = 0x45;
        next[tables::OBJ_ID.0 + SLOT] = 0;
        let c = change(&mut m, view(&bomb_at_stalfos(), 104), view(&next, 110), &mut ledger, true);
        assert!(c.changed_location() && c.enemies_hit.is_empty() && ledger.predictions().is_empty());
        let s = &c.credit.settled[0];
        assert!(s.cut_short && !s.any_unlanded() && !s.spoiled(), "{s:?}");
    }

    /// Audit79's 3x4d deaths (d3 seed 644, visit 2, BOMB at 9598): Link dies with the bomb in its fuse. Its credit is
    /// settled on the death step, unlanded and cut short (no spoil); until then it stood.
    #[test]
    fn a_credit_pending_when_link_dies_is_cut_short() {
        let (_, mut ledger) = lay_bomb();
        let mut dead = bomb_at_stalfos();
        dead[Var::Mode.addr() as usize] = crate::game::MODE_DYING;
        let mut m = scripted(dead, |_, _| {});
        let c = change(&mut m, view(&bomb_at_stalfos(), 104), view(&dead, 108), &mut ledger, true);
        assert!(ledger.predictions().is_empty());
        let s = &c.credit.settled[0];
        assert!(s.cut_short && s.landed_nothing() && !s.spoiled(), "{s:?}");
    }

    /// FableReward82 P3: the same death with the bomb's slot already empty settles cut short, not spoiled (settled
    /// first, it read as a bomb that ended and missed, charged the 0.25 spoil).
    #[test]
    fn a_death_with_the_bomb_slot_empty_is_no_spoil() {
        let (_, mut ledger) = lay_bomb();
        let mut dead = bomb_at_stalfos();
        dead[Var::Mode.addr() as usize] = crate::game::MODE_DYING;
        dead[Var::BombOrFlameAnimation.addr() as usize] = 0;
        let mut m = scripted(dead, |_, _| {});
        let c = change(&mut m, view(&bomb_at_stalfos(), 104), view(&dead, 108), &mut ledger, true);
        let s = &c.credit.settled[0];
        assert!(s.cut_short && s.landed_nothing() && !s.spoiled(), "{s:?}");
    }

    /// FableReward82 P3: leaving the room with the bomb still in its fuse and a swing held on its target. The room's
    /// unload empties the target's slot, which the frame log reads as a death by no weapon (a Vire's or a Zol's as a
    /// split): that is no kill, so the held swing is not paid on the exit step (until then it was, the target marked
    /// "killed first"), whatever the target (FableFix81's test gap: the split Vire's swing was dropped, others' paid).
    #[test]
    fn a_room_exit_with_the_bomb_in_its_fuse_pays_no_held_swing() {
        for target in [enemy::STALFOS, enemy::VIRE] {
            let (_, mut ledger) = lay_bomb();
            fn swing(frame: u64, ram: &mut [u8; 0x800]) {
                let sword = usize::from(crate::ledger::SWORD);
                if frame == 1 {
                    ram[tables::OBJ_STATUS.0 + sword] = 2;
                    (ram[tables::OBJ_POS_X.0 + sword], ram[tables::OBJ_POS_Y.0 + sword]) = (40, 100);
                    ram[tables::OBJ_HEALTH.0 + SLOT] = 2 << 4;
                }
                if frame == 2 {
                    ram[tables::OBJ_STATUS.0 + sword] = 0;
                }
            }
            let c = play_after_bomb(&mut ledger, swing);
            assert_eq!(c.enemies_hit, vec![], "the swing is held for the blast");
            let mut start = bomb_at_stalfos();
            start[tables::OBJ_HEALTH.0 + SLOT] = 2 << 4;
            start[tables::OBJ_ID.0 + SLOT] = target;
            fn unload(frame: u64, ram: &mut [u8; 0x800]) {
                if frame >= 2 {
                    ram[tables::OBJ_ID.0 + SLOT] = 0;
                }
            }
            let mut m = scripted(start, unload);
            m.step(0, 6);
            let mut next = m.nes.ram;
            next[Var::Location.addr() as usize] = 0x45;
            let c = change(&mut m, view(&start, 110), view(&next, 116), &mut ledger, true);
            assert!(c.changed_location() && c.enemies_hit.is_empty(), "{target:#x}: {:?}", c.enemies_hit);
            let s = &c.credit.settled[0];
            assert!(s.cut_short && s.killed_first.is_empty(), "{target:#x}: {s:?}");
        }
    }

    /// Audit79's 5x24 and 7x1c (d5 seed 646 visit 0 at 14594; route-po seed 5 visit 8 at 75153): the recorder's
    /// split clears the big Digdogger's type and makes the small ones in the slots after it, one of them maybe another
    /// big one's. No hit, no kill (until then a 15-HP boss kill: `reward-boss-hit` on whatever step saw it).
    #[test]
    fn the_recorders_split_is_no_hit() {
        let mut big = playable();
        for slot in [1, 2] {
            big[tables::OBJ_ID.0 + slot] = enemy::DIGDOGGER2;
            big[tables::OBJ_HEALTH.0 + slot] = 0xF0;
            (big[tables::OBJ_POS_X.0 + slot], big[tables::OBJ_POS_Y.0 + slot]) = (40, 100);
        }
        let mut split = big;
        split[tables::OBJ_ID.0 + 1] = 0;
        for slot in [2, 3, 4] {
            split[tables::OBJ_ID.0 + slot] = enemy::DIGDOGGER_CHILD;
            split[tables::OBJ_HEALTH.0 + slot] = 0x80;
        }
        let c = observe(&big, &split, 152);
        assert_eq!(c.observed, Observed::default());
        assert!(c.enemies_hit.is_empty());
    }

    /// FableReward82 P2, the owner's Digdogger line "bomb → recorder → bomb": the bomb laid before the recorder (its
    /// look-ahead saw no small one, so it predicted nothing) blasts a small one on the first frames it exists, inside
    /// the step that sees the split. That hit is paid on the step (until then `observe_damage` walked `prev`'s
    /// monsters only, and the small one's 4 HP were never paid); a newborn monster no weapon touched pays nothing.
    #[test]
    fn a_blast_on_a_small_digdogger_born_in_the_step_is_paid() {
        let mut big = playable();
        big[tables::OBJ_ID.0 + 1] = enemy::DIGDOGGER2;
        big[tables::OBJ_HEALTH.0 + 1] = 0xF0;
        (big[tables::OBJ_POS_X.0 + 1], big[tables::OBJ_POS_Y.0 + 1]) = (40, 100);
        big[Var::BombOrFlameAnimation.addr() as usize] = 0x13;
        aim(&mut big, crate::ledger::BOMB_1);
        let mut split = big;
        split[tables::OBJ_ID.0 + 1] = 0;
        for slot in [1, 2, 3] {
            split[tables::OBJ_ID.0 + slot] = enemy::DIGDOGGER_CHILD;
            split[tables::OBJ_HEALTH.0 + slot] = 0x80;
            (split[tables::OBJ_POS_X.0 + slot], split[tables::OBJ_POS_Y.0 + slot]) = (40, 100);
        }
        let mut blasted = split;
        blasted[tables::OBJ_HEALTH.0 + 2] = 0x40;
        let step = |frames: &[&[u8; 0x800]]| {
            let (prev, curr) = (frames[0], frames[frames.len() - 1]);
            let mut m = scripted(*curr, |_, _| {});
            for pair in frames.windows(2) {
                HitFrame::read(pair[0]).log(&HitFrame::read(pair[1]), 0, &mut m.hits);
            }
            change(&mut m, view(prev, 100), view(curr, 104), &mut FutureCreditLedger::default(), false)
        };
        let c = step(&[&big, &split, &blasted]);
        assert_eq!(c.enemies_hit, vec![(2, 4)], "the blast's 4 HP on the newborn small one");
        assert!(c.observed.enemies_killed.is_empty());
        // The split alone, no weapon on the small ones: nothing.
        let mut quiet = big;
        quiet[Var::BombOrFlameAnimation.addr() as usize] = 0;
        let mut born = split;
        born[Var::BombOrFlameAnimation.addr() as usize] = 0;
        let mut hurt = blasted;
        hurt[Var::BombOrFlameAnimation.addr() as usize] = 0;
        let c = step(&[&quiet, &born, &hurt]);
        assert!(c.enemies_hit.is_empty(), "{:?}", c.enemies_hit);
    }

    /// 2.0.3.0 (the owner, Dec 5; Fix80's finding): a Vire's split into its Red Keese, a Zol's into its Gels, is no
    /// hit and no kill on the step that sees it (until then its leftover HP was paid as a kill there, a MOVE or a WAIT
    /// as often as not); the hit that started it is a hit, of what it took, when the same step holds both.
    #[test]
    fn a_split_is_no_hit_and_no_kill() {
        for (parent, child, hp) in [(enemy::VIRE, enemy::RED_KEESE, 0x40), (enemy::ZOL, enemy::GREEN_GEL, 0x20)] {
            let mut whole = playable();
            whole[tables::OBJ_ID.0 + SLOT] = parent;
            whole[tables::OBJ_HEALTH.0 + SLOT] = hp;
            (whole[tables::OBJ_POS_X.0 + SLOT], whole[tables::OBJ_POS_Y.0 + SLOT]) = (40, 100);
            let mut hit = whole;
            hit[tables::OBJ_HEALTH.0 + SLOT] = hp - 0x10;
            hit[tables::OBJ_STATUS.0 + SLOT] = 1;
            let mut split = hit;
            (split[tables::OBJ_ID.0 + SLOT], split[tables::OBJ_HEALTH.0 + SLOT]) = (0, 0);
            for slot in [10, 11] {
                split[tables::OBJ_ID.0 + slot] = child;
                (split[tables::OBJ_POS_X.0 + slot], split[tables::OBJ_POS_Y.0 + slot]) = (40, 100);
            }
            // The step's frames, logged as the executor logs them.
            let step = |frames: &[&[u8; 0x800]]| {
                let (prev, curr) = (frames[0], frames[frames.len() - 1]);
                let mut m = scripted(*curr, |_, _| {});
                for pair in frames.windows(2) {
                    HitFrame::read(pair[0]).log(&HitFrame::read(pair[1]), 0, &mut m.hits);
                }
                change(&mut m, view(prev, 100), view(curr, 104), &mut FutureCreditLedger::default(), false)
            };
            // Flown off in an earlier step, split in this one: nothing.
            let c = step(&[&hit, &split]);
            assert!(c.enemies_hit.is_empty() && c.observed.enemies_hit.is_empty(), "{parent:#x}: {:?}", c.enemies_hit);
            assert!(c.observed.enemies_killed.is_empty());
            // Hit and split in one step: the hit's 1 HP, no kill.
            let c = step(&[&whole, &hit, &split]);
            assert_eq!(c.enemies_hit, vec![(SLOT as u8, 1)], "{parent:#x}");
            assert!(c.observed.enemies_killed.is_empty());
            // Its children die as kills.
            let mut gone = split;
            gone[tables::OBJ_ID.0 + 10] = 0;
            let c = step(&[&split, &gone]);
            assert_eq!((c.enemies_hit, c.observed.enemies_killed), (vec![(10, 1)], vec![10]));
        }
    }

    /// 2.0.3.0 (B), Bombs68's 5x24 seed 574 and 7x1c seed 328: BOMB ↔ BOOMERANG switches put 124-frame sub-screen trips
    /// between the bomb and its blast (the session's clock past 200 frames, which expired the prediction until
    /// 2.0.2.0); the played frames are few, the prediction still holds, and the landing is not paid twice.
    #[test]
    fn a_prediction_across_sub_screen_trips_is_not_paid_twice() {
        let (_, mut ledger) = lay_bomb();
        let fuse = bomb_at_stalfos();
        for trip in 0..3u64 {
            let mut m = scripted(fuse, |_, _| {});
            let at = 104 + 128 * trip;
            let c = change_with_menu(&mut m, view(&fuse, at), view(&fuse, at + 128), &mut ledger, true, 124);
            assert!(c.enemies_hit.is_empty() && c.credit.settled.is_empty());
        }
        assert_eq!(ledger.played(), 16);
        let c = play_after_bomb(&mut ledger, blast);
        assert_eq!(c.enemies_hit, vec![], "credited once, at the BOMB step");
    }

    /// 2.0.3.0: Manhandla's base, brought to 0 HP by a credited hit, is credited nothing when it dies with the last
    /// hand (Bombs68's 3x4d: "the base's death, paid to the next bomb").
    #[test]
    fn a_monster_a_hit_left_at_zero_hp_is_credited_nothing_at_its_death() {
        let base = 5;
        let mut full = playable();
        full[tables::OBJ_ID.0 + base] = enemy::MANHANDLA;
        full[tables::OBJ_HEALTH.0 + base] = 0x40;
        let mut zero = full;
        zero[tables::OBJ_HEALTH.0 + base] = 0;
        let mut dead = zero;
        dead[tables::OBJ_SPAWN_STATE.0 + base] = 0x10;
        let mut ledger = FutureCreditLedger::default();
        let mut m = scripted(zero, |_, _| {});
        let c = change(&mut m, view(&full, 100), view(&zero, 104), &mut ledger, true);
        assert_eq!(c.enemies_hit, vec![(base as u8, 4)]);
        let c = change(&mut m, view(&zero, 104), view(&dead, 108), &mut ledger, true);
        assert_eq!((c.observed.enemies_hit.clone(), c.enemies_hit), (vec![(base as u8, 1)], vec![]));
        // A Keese born at 0 HP still counts its death.
        let keese = with_stalfos(0);
        let mut gone = keese;
        gone[tables::OBJ_SPAWN_STATE.0 + SLOT] = 0x10;
        assert_eq!(observe(&keese, &gone, 4).enemies_hit, vec![(SLOT as u8, 1)]);
    }

    /// `Change::without` takes a prediction's credit, or one entry of it, out of the step.
    #[test]
    fn without_takes_a_predictions_credit_out() {
        let (c, _) = lay_bomb();
        let id = c.credit.predictions[0].id;
        let w = c.without(id, None);
        assert!(w.enemies_hit.is_empty() && w.credit.predictions.is_empty());
        let w = c.without(id, Some(&[CreditEntry::Hit(SLOT as u8)]));
        assert!(w.enemies_hit.is_empty() && w.credit.predictions[0].credited.is_empty());
        assert!(w.credit.predictions[0].kills.is_empty());
        assert_eq!(c.without(id + 1, None).enemies_hit, c.enemies_hit);
    }
}

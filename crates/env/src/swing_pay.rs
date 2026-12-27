//! `reward.swing_damage` (docs/wand-swing-study.md 5): what a swing with the sword, the wand or both is paid, by the
//! health it takes off, so of two swings from one place the one that deals more damage always pays more.
//!
//! ```text
//! pay = swing_damage × room × decay × (units × 4 / the sword's units − ½ if the wand swung − ¼ if Link turned)
//! ```
//!
//! `units` is the health the swing's own blade, rod, shot and fire take, in the game's units of `$10`, never more than
//! a monster has left (a kill counts all of it, whichever weapons made it: [`zelda::Change::count`]). A hit of the
//! sword Link holds (1, 2 or 4 units) so pays the same with any. The two costs are under one unit together, so they
//! settle ties and nothing else. `room`, `decay` and the sword are read from the state before the swing: every swing
//! from there has the same. The shot's hits are paid on the step that fires it, as the look-ahead sees them; when shot
//! and fire are out, the difference to what they did is paid, either way, scaled up by the discount since
//! ([`SwingPay::settle`]).
//!
//! The one thing that is not health taken: a burn on a monster the blade could have reached from where Link fired
//! ([`zelda::ledger::Burn::InReach`]) flashes it, and the swings that follow do nothing to it for 32 frames.
//! `reward.burn_in_reach` is what that costs, in hits of the weapon Link would swing.

use crate::critic::{Critique, PBRS_FRAMES_PER_DISCOUNT, PBRS_GAMMA};
use crate::rewards::{
    Outcome, PENALTY_SWING_DAMAGE, PENALTY_SWING_SETTLED, REWARD_MAXIMUM, REWARD_SWING_DAMAGE, REWARD_SWING_SETTLED, StepRewards,
};
use std::collections::{BTreeSet, HashMap};
use zelda::enums::{MapLocation, enemy};
use zelda::game::GameView;
use zelda::ledger::{Burn, SettledSwing, SwingHit};
use zelda::objectives::ObjectiveKind;

/// The units a hit of the magic sword takes.
const FULL_HIT: i32 = 4;
/// The wand's cost, in units of the magic sword's: it opens the item screen, takes the arrow's slot, and its shot takes
/// the beam's.
pub const WAND_COST: f64 = 0.5;
/// The split turn's cost, in the same units: it leaves Link facing the other way.
pub const TURN_COST: f64 = 0.25;
/// `room` where a boss can be hurt: its damage is the way out.
const BOSS_ROOM: f64 = 4.0;
/// `room` where Patra's children circle and the objective is no fight, until [`CHILD_HITS_PAID`] child hits: a child
/// that was hit touches nothing for 32 frames (what `reward.orbiter_hit` paid 0.5 for).
const CROSSED_ROOM: f64 = 3.0;
const CHILD_HITS_PAID: i32 = 4;
/// The look-ahead's reach in frames: no shot is settled later.
const SETTLED_BY: u64 = zelda::change::LOOK_AHEAD_MAX_FRAMES as u64;

/// The term's settings and what it holds over an episode.
#[derive(Clone, Debug)]
pub struct SwingPay {
    /// `reward.swing_damage`: the pay of one unit with the magic sword held.
    unit: f64,
    /// `reward.burn_in_reach`.
    burn_in_reach: f64,
    /// Patra's children hit, by room.
    children: HashMap<MapLocation, i32>,
    /// What each shot still out was paid by, under its prediction's id.
    shots: HashMap<u64, Price>,
}

/// How one swing's damage is priced.
#[derive(Clone, Debug, Default)]
struct Price {
    /// The pay of one unit where it was swung.
    unit: f64,
    /// What a burn within the blade's reach takes back, in units.
    burn: f64,
    /// Slots that pay nothing.
    refused: Vec<u8>,
    /// (slot, units): the most a hit on it counts (Dodongo, whose one stab takes all 15).
    capped: Vec<(u8, i32)>,
    /// Slots the look-ahead saw the shot kill, and those of the kills it did not see that pay nothing.
    kills: Vec<u8>,
    spoiled: Vec<u8>,
    /// The room it was swung in, and whether its combat events decay.
    place: Option<MapLocation>,
    decays: bool,
    /// Whether what landed in the step hurt a monster, and whether that or what was foreseen counted as an event.
    hurt: bool,
    counted: bool,
    /// Patra's children hit in the step.
    children: BTreeSet<u8>,
}

impl Price {
    fn units(&self, hits: &[SwingHit]) -> f64 {
        hits.iter()
            .filter(|h| !self.refused.contains(&h.slot))
            .map(|h| {
                let most = self.capped.iter().find(|(s, _)| *s == h.slot).map_or(i32::MAX, |&(_, most)| most);
                f64::from(h.units.min(most)) - if h.burn == Burn::InReach { self.burn } else { 0.0 }
            })
            .sum()
    }

    fn hurts(&self, hits: &[SwingHit]) -> bool {
        hits.iter().any(|h| h.units > 0 && !self.refused.contains(&h.slot))
    }
}

/// The units a hit of the sword Link holds takes, blocked or not; without one, the magic sword's.
pub(crate) fn sword_units(state: &GameView) -> i32 {
    let sword = state.sword().units();
    if sword > 0 { sword } else { FULL_HIT }
}

/// The units one hit of what Link can swing takes: the blade, or the rod while the sword is blocked or he has none.
fn blade_units(state: &GameView) -> i32 {
    let blade = if state.is_sword_blocked() { 0 } else { state.sword().units() };
    if blade > 0 { blade } else { i32::from(zelda::wand::Part::Swing.damage() >> 4) }
}

impl SwingPay {
    pub fn new(unit: f64, burn_in_reach: f64) -> SwingPay {
        SwingPay { unit, burn_in_reach, children: HashMap::new(), shots: HashMap::new() }
    }

    pub fn clear(&mut self) {
        self.children.clear();
        self.shots.clear();
    }

    /// `room` in the state before the swing, and whether the room's combat decay applies there. It never does where a
    /// boss can be hurt, whose damage is the way out; Patra can be once her children are gone, and nothing else then.
    fn room(&self, c: &Critique) -> (f64, bool) {
        let prev = &c.change.previous;
        let patra = |id: u8| matches!(id, enemy::PATRA | enemy::PATRA2);
        let alive = |test: &dyn Fn(u8) -> bool| prev.enemies.iter().any(|e| !e.is_dying() && test(e.id));
        let bare = || alive(&patra) && !zelda::contact::patra_has_children(prev.ram());
        if alive(&|id| enemy::is_boss(id) && !patra(id)) || bare() {
            return (BOSS_ROOM, false);
        }
        if alive(&|id| matches!(id, enemy::MOLDORM | enemy::RED_LAMNOLA | enemy::BLUE_LAMNOLA)) {
            return (1.0, false);
        }
        let hits = self.children.get(&prev.full_location()).copied().unwrap_or(0);
        let crossed = c.prev_objective.kind != ObjectiveKind::Fight && hits < CHILD_HITS_PAID;
        let room = if crossed && alive(&|id| patra(id) || zelda::threat::is_orbiter(id)) { CROSSED_ROOM } else { 1.0 };
        (room, true)
    }

    /// Pays the step's own swing and the swings a bomb held that its blast now lets go, and settles the shots that are
    /// over. `decay` is the room's combat decay as the step began; `refused` a slot whose damage pays nothing. Returns
    /// the room's combat events to add: one where the swing hurt a monster, and what a settled shot makes of the count
    /// of its own.
    pub fn step(&mut self, c: &Critique, decay: f64, refused: impl Fn(u8) -> bool, rewards: &mut StepRewards) -> i32 {
        let change = c.change;
        let Some(count) = &change.count else { return 0 };
        // A shot's kill nobody foresaw is refused as it falls, not as it was fired.
        for &(id, slot) in &count.kills {
            if let Some(price) = self.shots.get_mut(&id).filter(|p| !p.kills.contains(&slot) && refused(slot)) {
                price.spoiled.push(slot);
            }
        }
        let prev = &change.previous;
        let (room, decays) = self.room(c);
        let mut events = self.settle(c, rewards);
        // In a cave a swing that hits is charged as every weapon is there, once.
        let cave = change.state.in_cave();
        let slots = || prev.enemies.iter().chain(&change.state.enemies);
        // The room's worth of a unit of the magic sword's; one of a weaker sword's is worth more.
        let base = if cave { 0.0 } else { self.unit * room * if decays { decay } else { 1.0 } };
        let mut price = Price {
            unit: base * f64::from(FULL_HIT) / f64::from(sword_units(prev)),
            burn: self.burn_in_reach * f64::from(blade_units(prev)),
            refused: slots().map(|e| e.index).filter(|&s| refused(s)).collect(),
            capped: prev
                .enemies
                .iter()
                .filter(|e| matches!(e.id, enemy::DODONGO | enemy::DODONGO2))
                .map(|e| (e.index, blade_units(prev)))
                .collect(),
            place: Some(prev.full_location()),
            decays: decays && !cave,
            ..Price::default()
        };
        let kind = |slot: u8| slots().find(|e| e.index == slot).map_or(0, |e| e.id);
        let released = count.released.iter().map(|&(slot, units)| SwingHit { slot, kind: kind(slot), units, burn: Burn::No });
        let mut hits: Vec<SwingHit> = count.landed.iter().copied().chain(released).collect();
        price.hurt = price.hurts(&hits);
        price.children = children(&hits);
        let shots = || change.credit.predictions.iter().filter_map(|p| p.swing.as_ref().map(|s| (p, s)));
        hits.extend(shots().flat_map(|(_, s)| &s.predicted));
        price.counted = price.hurts(&hits);
        let turned = change.split.as_ref().is_some_and(|s| s.play.turn.is_some());
        let cost = if change.wand.is_some() { WAND_COST } else { 0.0 } + if turned { TURN_COST } else { 0.0 };
        if cave && price.counted && !rewards.contains("penalty-attack-cave") {
            rewards.add(Outcome::penalty("penalty-attack-cave", -REWARD_MAXIMUM));
        }
        let value = price.unit * price.units(&hits) - base * cost;
        if value != 0.0 {
            let monsters: BTreeSet<u8> = hits.iter().map(|h| h.slot).collect();
            let name = if value > 0.0 { REWARD_SWING_DAMAGE } else { PENALTY_SWING_DAMAGE };
            rewards.add(Outcome { name, value, count: monsters.len().max(1) as u32 });
        }
        *self.children.entry(prev.full_location()).or_insert(0) += children(&hits).len() as i32;
        events += i32::from(price.counted && price.decays);
        self.shots.extend(shots().map(|(p, _)| (p.id, Price { kills: p.kills.clone(), ..price.clone() })));
        events
    }

    /// Every shot over by this step (its fire out, the room left, Link dead) is paid what it did beyond what its firing
    /// step was paid, less what it did not do: over a shot's life its pay is the damage it dealt. Scaled by the
    /// discount between the two steps' pay, 0.99 every 8 frames, so a shot that misses is worth nothing to a learner
    /// that discounts, however far it flew. The counts of Patra's children and of the room's combat events (returned)
    /// are put right with it.
    fn settle(&mut self, c: &Critique, rewards: &mut StepRewards) -> i32 {
        let (mut value, mut count, mut events) = (0.0, 0, 0);
        for s in &c.change.credit.settled {
            let Some(SettledSwing { frames, predicted, landed }) = &s.swing else { continue };
            let Some(price) = self.shots.remove(&s.id) else { continue };
            let landed: Vec<SwingHit> = landed.iter().filter(|h| !price.spoiled.contains(&h.slot)).copied().collect();
            let short = price.unit * (price.units(&landed) - price.units(predicted));
            if short != 0.0 {
                let steps = (*frames).min(SETTLED_BY) as f64 / PBRS_FRAMES_PER_DISCOUNT;
                value += short * PBRS_GAMMA.powf(-steps);
                count += 1;
            }
            if let Some(place) = price.place {
                let shots = |hits: &[SwingHit]| children(hits).difference(&price.children).count() as i32;
                *self.children.entry(place).or_insert(0) += shots(&landed) - shots(predicted);
            }
            if price.decays {
                events += i32::from(price.hurt || price.hurts(&landed)) - i32::from(price.counted);
            }
        }
        if count != 0 {
            let name = if value >= 0.0 { REWARD_SWING_SETTLED } else { PENALTY_SWING_SETTLED };
            rewards.add(Outcome { name, value, count });
        }
        events
    }
}

/// The slots of Patra's children among `hits`.
fn children(hits: &[SwingHit]) -> BTreeSet<u8> {
    hits.iter().filter(|h| h.units > 0 && zelda::threat::is_orbiter(h.kind)).map(|h| h.slot).collect()
}

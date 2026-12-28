//! Gameplay critic: per-step rewards (profile `default`).
//!
//! Term names, magnitudes, clamps and the order the critiques run in are those of the old Python critic: combat
//! decay per room, health halving of positive rewards, the room-stall ramp, Wallmaster shaping, one-time puzzle
//! rewards and PBRS, a true potential on each state's own wavefront (2.0.3.0).

use crate::config::{ConfigError, SpecialistConfig};
use crate::end_conditions::{DROPS_LEFT, RETREAT};
use crate::rewards::{
    NEUTRAL, Outcome, PENALTY_BOMB_SPOILED, PENALTY_BOMB_WASTED, PENALTY_KEY_WASTED, PENALTY_LEFT_BOMBS, PENALTY_UNLANDED_CREDIT,
    REWARD_LARGE, REWARD_MANHANDLA_HAND, REWARD_SPLIT_SWING_HIT, REWARD_SPLIT_SWING_SECOND,
    REWARD_MAXIMUM, REWARD_MEDIUM, REWARD_MINIMUM, REWARD_SMALL, REWARD_TINY, StepRewards,
};
use crate::fight::Fights;
use crate::left_packs::LeftPacks;
use crate::swing_pay::{SwingPay, sword_units};
use std::collections::{HashMap, HashSet};
use zelda::enums::{ActionKind, AnimationKind, AnimationState, Direction, MapLocation, enemy};
use zelda::game::GameView;
use zelda::objectives::{FLAG_ITEM_TAKEN, Objective, ObjectiveKind, exit_taken_is_correct};
use zelda::room::{Target, Wavefront};
use zelda::room_state::{SecretTrigger, decode_room_state, room_flags};
use zelda::change::CreditEntry;
use zelda::ledger::Settlement;
use zelda::{Change, GameMap, Var, beams, tables};

pub const BEAM_DISTANCE_THRESHOLD: f32 = 48.0;
pub const PBRS_SCALE: f64 = 20.0;
/// The trainer's discount (`triforce.ppo.PPOConfig.gamma`) per [`PBRS_FRAMES_PER_DISCOUNT`] frames of a step
/// (`triforce.rollout_buffer`'s frame-aware GAE: a step of `f` frames is discounted `gamma ** (f / 8)`). PBRS is
/// `gamma ** (f / 8) * Φ(s') − Φ(s)` with the same numbers, so its discounted sum telescopes (2.0.3.0, fix 7);
/// `tests/test_rollout_buffer.py` pins the trainer to these two.
pub const PBRS_GAMMA: f64 = 0.99;
pub const PBRS_FRAMES_PER_DISCOUNT: f64 = 8.0;
/// Steps in a room before the stalling penalty starts.
pub const ROOM_STEP_GRACE: u32 = 150;
pub const ROOM_STEP_PENALTY_MIN: f64 = 0.01;
pub const ROOM_STEP_PENALTY_MAX: f64 = 0.02;
/// Steps over the grace period to reach the maximum penalty.
pub const ROOM_STEP_RAMP: f64 = 1850.0;
/// Combat rewards decay after this many events per room (no farming respawning enemies).
pub const COMBAT_DECAY_THRESHOLD: i32 = 8;
pub const COMBAT_DECAY_RATE: f64 = 0.5;

/// Reward profiles `reward_profile` may name.
pub const REWARD_PROFILES: [&str; 1] = ["default"];
/// ObjDir of the push block (object slot $B): the direction it was pushed (asm:PushBlock_State0Idle).
const PUSH_BLOCK_DIRECTION: u16 = 0x98 + 0x0B;
/// asm:FluteUsedState: 0 until the recorder is played in the room (the game zeroes it on room entry).
const FLUTE_USED_STATE: u16 = 0x51B;
/// 2.0.3.0 (the owner, Dec 4: "bombs missing when they should hit should be a penalty overall"; Bombs68,
/// `~/zelda/2.0.3.0-bomb-lookahead.md` §5 D): `penalty-bomb-spoiled`, a bomb whose own predicted hit didn't land, on
/// top of the take-back: a spoiled bomb nets −0.50 at 5x24, a landed one +1.00, the swing alone +0.75.
pub const BOMB_SPOILED_PENALTY: f64 = REWARD_SMALL;
/// The same where the bomb opened the wall it was laid at (the owner: "make sure it's not a negative reward there
/// [...] Bomb -> push enemies away -> hits wall = same reward for hitting the wall with a bomb with no enemies nearby.
/// Perhaps slightly lower to penalize the push-away, but not negative or 0"): a quarter of `reward-opened-bomb-wall`,
/// so the wall pays 0.75 of itself when the bomb's enemy credit was spoiled (the bomb nets +0.31 against +0.50).
pub const WALL_BOMB_SPOILED_PENALTY: f64 = REWARD_LARGE * 0.25;
/// 2.0.4.0, W1 (the owner, Dec 8, on 2.0.3.0's seed 1227: "D4 wasted a lot of bombs [...] Put a real cost of the
/// wasted bomb on the backlog"; and "don't go completely overboard. If we find link never uses the bombs we've
/// failed"): `penalty-bomb-wasted`, this fraction of what a bomb is worth to the route ahead, for a weapon bomb whose
/// blast hurt nothing ([`GameplayCritic::critique_wasted_bomb`]). A bomb is worth the wall it would open
/// (`reward-opened-bomb-wall`) while Link holds no more of his own than the route still needs
/// (`Objective::bombs_ahead`: its walls and bomb fights from his step on), else nothing. The one tunable: a third, so
/// a wasted bomb the route needs nets −0.50 with `penalty-bomb-used`, as a spoiled one does. On `d3first` the route
/// needs 24 bombs from the start and 8 or more until Dungeon 8 (`zelda::wall_fights::bombs_ahead`; drops not
/// counted), at least the bag's 8, so the price is flat until the last walls of Dungeons 8 and 9: a bomb missing at a
/// wall is one cheated there (the owner's goal: a win without a cheated bomb).
pub const WASTED_BOMB_SCALE: f64 = 1.0 / 3.0;
/// `reward-manhandla-hand` (2.0.3.0, the owner, Dec 4, "Manhandla: the bomb pays per hand killed";
/// `~/zelda/2.0.2.0-deaths-investigation.md` §3x4d, option 2): a BOMB step, per hand its blast kills in the
/// look-ahead, outside the step's clamp (four hands pay 3.00, one 0.75; the clamp paid one like four).
pub const MANHANDLA_HAND_REWARD: f64 = REWARD_LARGE;
/// The `reward-orbiter-hit` payments a room in an episode ([`GameplayCritic::critique_orbiter_hit`]): a crossing clears
/// its way with two to four hits (2.0.3.0's swinging crossings of 9x16 hit one to three children); a whole ring
/// (eight children, 2-3 hits each) is a fight, which the term should not buy.
pub const ORBITER_HITS_PAID: u32 = 4;
/// Manhandla's base: object slot 5 (asm:Manhandla_Init). It takes hits but can't die (asm:Manhandla_CheckCollisions)
/// and pays nothing (2.0.3.0).
const MANHANDLA_BASE_SLOT: u8 = 5;
/// The NSU Room (2.0.3.0, the owner, Dec 4: "Don't bomb keese"; restored after the split pricing of Dec 5 removed it):
/// a Keese a bomb hurts there pays nothing, not even its split share ([`SPLIT_CHILD_REWARD`]), whether the bomb's
/// look-ahead predicted it (the BOMB step) or not (the step its blast lands, [`zelda::change::Observed::blasted`]).
/// The change document names this room alone; the route's `bomb_rules: {min_enemies}` also lists the Breakfast Room
/// 4x32, so it can't stand for "4x31" here.
const NO_KEESE_BOMB_PAY: MapLocation = MapLocation::new(4, 0x31, false);

fn is_keese(id: u8) -> bool {
    matches!(id, enemy::BLUE_KEESE | enemy::RED_KEESE | enemy::BLACK_KEESE)
}

/// A sword shot at `e` would not kill a whole monster's worth: `e` is a split's child, or a Vire or a Zol the shot's
/// damage (the sword's: wooden `$10`, white `$20`, magic `$40`, asm:Sword_DamagePoints) leaves alive, so it splits
/// (asm:Vire_CheckCollisions, asm:Zol_CheckCollisions).
fn splits_under_shot(state: &GameView, e: &zelda::game::Enemy) -> bool {
    let damage = match state.sword() {
        zelda::enums::SwordKind::Magic => 4,
        zelda::enums::SwordKind::White => 2,
        _ => 1,
    };
    enemy::is_split_child(e.id) || (matches!(e.id, enemy::VIRE | enemy::ZOL) && damage < e.health)
}

/// `reward-split-child` (2.0.3.0, the owner, Dec 5: "make a bomb kill of a vire roughly the same or slightly more value
/// than swording it down, and the extra swings shouldn't count for extra reward. Same with zol/gel really"): a Vire
/// with the Red Keese it splits into, and a Zol with its Gels, is one price however it dies. The hit that splits it
/// pays `reward-hit` (`REWARD_SMALL`, one combat event, a sword shot's too: [`GameplayCritic::critique_attack`]); the
/// split pays nothing (`zelda::change`); each child ([`enemy::is_split_child`]) killed by any weapon, a bomb's too,
/// pays this share, decayed as the room's combat rewards are now, without counting an event. The sword's way is
/// 0.25 + 2 × 0.10 = 0.45; a bomb's outright kill (`$40` kills either, asm:Damage_DealToMonster) −0.25 + 0.25 + 0.50 =
/// 0.50, `REWARD_TINY` more: a bomb leaves no children to hunt and its kill moves the drop cycle and may drop, while
/// the children never drop (asm:Drop_NoDropTypes, asm:Obj_EndMetastate). A bomb that kills only children pays their
/// shares and no hit: 0.10 each against its 0.25 (elsewhere until then 0.75), except the NSU Room's Keese, which pay
/// nothing for a bomb ([`NO_KEESE_BOMB_PAY`]).
pub const SPLIT_CHILD_REWARD: f64 = 0.1;

/// A split swing's default price (action schema 5, docs/split-swing-design.md 2.5; the lead's starting price, tuned
/// on the run's teacher reads; `reward.split_one_side` / `reward.split_both` set a task's): with V what the step's hit
/// would pay a plain swing (`reward-beam-hit`'s `REWARD_MEDIUM` when its shot flies and a counted hit is not a
/// split's, else `reward-hit`'s `REWARD_SMALL`, decayed once for the step), a split that hits one side pays
/// `SPLIT_ONE_SIDE` × V (`reward-split-swing-hit`, inside the step's clamp, a little less than the plain swing the
/// other way), both sides `SPLIT_BOTH` × V in all (the rest beside the first side's share as
/// `reward-split-swing-second`, outside the clamp: [`crate::rewards::is_unclamped`]), none the plain miss. A side
/// counts with a hit the critic counts: a Vire's or a Zol's splitting hit (a plain swing pays `reward-hit` for it),
/// not a split child's (it keeps its own [`SPLIT_CHILD_REWARD`] whatever swing hit it, so a split pays it no more than
/// a plain swing); a boss hit pays `reward-boss-hit` as on any step. The sides are by time
/// ([`zelda::change::SplitSides`]); a predicted shot hit counts for the side the shot left toward, so its take-back
/// takes that side ([`crate::rewards::price_predictions`]).
///
/// Frozen: a task at these values leaves `reward.split_one_side` / `reward.split_both` out of its JSON (the pinned
/// task hashes, stored manifests and pickled configs), so moving them here would reprice every such task silently.
/// Change a task's price in its YAML (2.0.5.1's: `specialists/d3first/_generation.yaml`), never here.
pub const SPLIT_ONE_SIDE: f64 = 0.85;
/// See [`SPLIT_ONE_SIDE`]: twice the one-sided share. Frozen likewise.
pub const SPLIT_BOTH: f64 = 1.7;

/// What a look-ahead prediction's firing step was paid for it ([`crate::rewards::price_predictions`]), kept by the
/// critic until the prediction settles ([`GameplayCritic::set_prices`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Price {
    /// The step's value with the prediction minus without it, after the step's clamp, over its shaping scale.
    pub whole: f64,
    /// A prediction of more than one entry: its entries, and the same price for proper, non-empty sets of them taken
    /// out together, as (the set's bits, bit `i` for entry `i`; its price): every set up to
    /// [`crate::rewards::PRICED_SUBSET_ENTRIES`] entries, the singles alone above that.
    pub entries: Vec<CreditEntry>,
    pub subsets: Vec<(usize, f64)>,
}

impl Price {
    /// What to take back when the prediction settles: [`Price::of`] what didn't land. Never a gain: a prediction that
    /// cost its step is not paid back.
    pub fn take_back(&self, s: &Settlement) -> f64 {
        self.of(&s.unlanded, &s.unlanded_stuns)
    }

    /// The price of a set of the prediction's entries, its hits on `hits` and its stuns of `stuns`: nothing for none,
    /// the whole price for all of them (or for a prediction of one entry), else the set's joint price (Audit79, Dec 5:
    /// until then the sum of their single prices, 0 for each where the rest kept the step at its clamp; still so,
    /// capped at the whole, for a set a prediction of many entries did not price). Never below 0. The settlement's
    /// take-back and a swing step's early charge of a spoiled bomb (2.0.6.0, `docs/bomb-proximity.md` §8.3) alike.
    pub fn of(&self, hits: &[u8], stuns: &[u8]) -> f64 {
        if hits.is_empty() && stuns.is_empty() {
            return 0.0;
        }
        let taken = |e: &CreditEntry| match *e {
            CreditEntry::Hit(slot) => hits.contains(&slot),
            CreditEntry::Stun(slot) => stuns.contains(&slot),
        };
        let bits = self.entries.iter().enumerate().filter(|(_, e)| taken(e)).fold(0usize, |b, (i, _)| b | 1 << i);
        let value = if self.entries.is_empty() || bits == (1 << self.entries.len()) - 1 {
            self.whole
        } else {
            match self.subsets.iter().find(|&&(set, _)| set == bits) {
                Some(&(_, price)) => price,
                None if bits == 0 => self.whole,
                None => {
                    let single = |i: usize| self.subsets.iter().find(|&&(set, _)| set == 1 << i).map_or(0.0, |s| s.1);
                    (0..self.entries.len()).filter(|i| bits >> i & 1 != 0).map(single).sum::<f64>().min(self.whole)
                }
            }
        };
        value.max(0.0)
    }
}

/// What swing steps charged a spoiled bomb before it settled (2.0.6.0, `docs/bomb-proximity.md` §8.3): its take-back
/// so far and its spoil penalty.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct EarlyCharge {
    back: f64,
    penalty: f64,
}

/// Equipment pickups, in `_EQUIPMENT_ATTRS` order: (name, value). Bombs pay like rupees (a dropped resource); the
/// cheat ledger's grants happen outside the action's `Change`, so a grant is no pickup. Rupees pay once per pickup by
/// its size (Link's purse, [`GameView::purse`], and [`rupee_reward`]), not this table's value.
const EQUIPMENT: [(&str, &str, f64); 21] = [
    ("sword", "reward-gained-sword", REWARD_MAXIMUM),
    ("arrows", "reward-gained-arrows", REWARD_MAXIMUM),
    ("bow", "reward-gained-bow", REWARD_MAXIMUM),
    ("candle", "reward-gained-candle", REWARD_MAXIMUM),
    ("whistle", "reward-gained-whistle", REWARD_MAXIMUM),
    ("food", "reward-gained-food", REWARD_MAXIMUM),
    ("potion", "reward-gained-potion", REWARD_MAXIMUM),
    ("magic_rod", "reward-gained-magic_rod", REWARD_MAXIMUM),
    ("raft", "reward-gained-raft", REWARD_MAXIMUM),
    ("book", "reward-gained-book", REWARD_MAXIMUM),
    ("ring", "reward-gained-ring", REWARD_MAXIMUM),
    ("ladder", "reward-gained-ladder", REWARD_MAXIMUM),
    ("magic_key", "reward-gained-magic_key", REWARD_MAXIMUM),
    (
        "power_bracelet",
        "reward-gained-power_bracelet",
        REWARD_MAXIMUM,
    ),
    ("letter", "reward-gained-letter", REWARD_MAXIMUM),
    ("boomerang", "reward-gained-boomerang", REWARD_MAXIMUM),
    ("compass", "reward-gained-compass", REWARD_MAXIMUM),
    ("map", "reward-gained-map", REWARD_MAXIMUM),
    ("rupees", "reward-gained-rupees", REWARD_MEDIUM),
    ("keys", "reward-gained-keys", REWARD_MAXIMUM),
    ("bombs", "reward-gained-bombs", REWARD_MEDIUM),
];

/// The value `link.<attr>` compares by (enum value, bool as int, raw count).
fn equipment_value(state: &GameView, attr: &str) -> i32 {
    let byte = |v: Var| state.peek(v.addr()) as i32;
    match attr {
        "sword" => state.sword() as i32,
        "arrows" => byte(Var::Arrows),
        "bow" => byte(Var::Bow),
        "candle" => byte(Var::Candle),
        "whistle" => byte(Var::Whistle),
        "food" => byte(Var::Food),
        "potion" => byte(Var::Potion),
        "magic_rod" => byte(Var::MagicRod),
        "raft" => byte(Var::Raft),
        "book" => byte(Var::Book),
        "ring" => byte(Var::Ring),
        "ladder" => byte(Var::StepLadder),
        "magic_key" => byte(Var::MagicKey),
        "power_bracelet" => byte(Var::PowerBracelet),
        "letter" => byte(Var::Letter),
        "boomerang" => state.boomerang() as i32,
        "compass" => state.has_compass() as i32,
        "map" => state.has_map() as i32,
        "rupees" => state.purse(),
        "keys" => state.keys(),
        "bombs" => state.bombs(),
        _ => unreachable!("equipment {attr}"),
    }
}

/// `reward-gained-rupees` for a pickup of `amount` rupees: a rupee `REWARD_MEDIUM` (what one paid before round 38),
/// a blue rupee (5) `REWARD_LARGE`, 10 or more (a cave's gift, a stash) `REWARD_MAXIMUM`.
pub fn rupee_reward(amount: i32) -> f64 {
    match amount {
        ..5 => REWARD_MEDIUM,
        5..10 => REWARD_LARGE,
        _ => REWARD_MAXIMUM,
    }
}

/// A step's Dodongo events: `stuns`, a bomb's smoke stunned him (ObjState $AC+slot entered 2; the sword can kill),
/// `eats`, he swallowed a bomb (Dodongo_ObjBombHits $437+slot went up). Read from what changed, not from the
/// state pair: one step can hold a swallow, the bloat and a stun (1 → 0 → 2), or a stun ending and a new one
/// (the stun timer restarts at $20 and so goes *up*). The critic rewards/penalises them; the envs total them
/// per episode, visit and chain room (`boss: {stuns, eats}`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BossTransitions {
    pub stuns: u32,
    pub eats: u32,
}

impl BossTransitions {
    pub fn of(change: &Change) -> Self {
        let (prev, curr) = (&change.previous, &change.state);
        let mut t = Self::default();
        for before in prev.enemies.iter().filter(|e| matches!(e.id, enemy::DODONGO | enemy::DODONGO2)) {
            let Some(after) = curr.enemy_by_index(before.index).filter(|e| e.id == before.id) else {
                continue;
            };
            // The frame the smoke stuns him the timer is still 0; the next update sets it to $20 (not a new stun).
            let restunned = before.stun_timer > 0 && after.stun_timer > before.stun_timer;
            if after.status == 2 && (before.status != 2 || restunned) {
                t.stuns += 1;
            }
            let hits = |state: &GameView| state.ram()[tables::DODONGO_BOMB_HITS.0 + before.index as usize];
            t.eats += hits(curr).saturating_sub(hits(prev)) as u32;
        }
        t
    }
}

impl std::ops::AddAssign for BossTransitions {
    fn add_assign(&mut self, other: Self) {
        self.stuns += other.stuns;
        self.eats += other.eats;
    }
}

/// What the critic sees after one step.
pub struct Critique<'a> {
    pub change: &'a Change,
    pub map: &'a GameMap,
    /// The objective of `change.previous` (which exits are correct).
    pub prev_objective: &'a Objective,
    /// The objective of `change.state` (Wallmaster objective tiles).
    pub objective: &'a Objective,
    /// The PBRS wavefront of `change.previous` (None with PBRS off).
    pub prev_wavefront: Option<&'a Wavefront>,
    /// The PBRS wavefront of `change.state` (None with PBRS off): the potential after the step is read on it.
    pub wavefront: Option<&'a Wavefront>,
    /// The shared linger tracker's tail steps after this step.
    pub quiet_steps: u32,
}

/// The default reward profile (`GameplayCritic`).
#[derive(Clone, Debug)]
pub struct GameplayCritic {
    /// The episode began with the clock held ([`crate::end_conditions::CLOCK_OUT`]), set after
    /// [`GameplayCritic::clear`].
    pub began_under_clock: bool,
    pub pbrs: bool,
    pub block_reward: f64,
    /// `reward.block_own_decay`: blocks decay on their own count a room ([`GameplayCritic::critique_block`]).
    pub block_own_decay: bool,
    /// `reward.decay_beyond_health` (None off): the room's combat decay counts the health taken beyond what its monsters
    /// came in with, in place of the hits.
    pub fights: Option<Fights>,
    pub quiet_enemy_penalty: f64,
    /// `reward.fixed_pickup_reward`: health gained pays `REWARD_MAXIMUM` instead of the urgency scale.
    pub fixed_pickup_reward: bool,
    /// `reward.boss_ate_bomb_penalty`: `penalty-boss-ate-bomb` per swallowed bomb (positive magnitude).
    pub boss_ate_bomb_penalty: f64,
    /// `reward.left_drop_penalty`: `penalty-left-drop` per wanted drop left on the floor (positive magnitude; 0 off).
    pub left_drop_penalty: f64,
    /// `drops_left_price`: `penalty-left-bombs` per pack in reach left that the `drops-left` ending just lets by
    /// ([`LeftPacks::priced`]; positive magnitude; 0 off).
    pub drops_left_price: f64,
    /// `reward.weapon_bomb_miss`: what a bomb that hurt nothing costs in a `bomb_weapon` room, beside
    /// `penalty-bomb-used` (positive magnitude; 0 off): [`GameplayCritic::critique_wasted_bomb`].
    pub weapon_bomb_miss: f64,
    /// `reward.sword_blocked_penalty`: `penalty-sword-blocked` per step a Bubble's touch landed in (positive
    /// magnitude; 0 off).
    pub sword_blocked_penalty: f64,
    /// `reward.beam_kill_reward`, `reward.beam_timed_reward`, `reward.beam_unfired_penalty` (round 38; 0 off each):
    /// [`GameplayCritic::critique_beams`].
    pub beam_kill_reward: f64,
    pub beam_timed_reward: f64,
    pub beam_unfired_penalty: f64,
    /// `reward.bomb_catch_min` (round 40; 0 off): [`GameplayCritic::critique_item_usage`].
    pub bomb_catch_min: u8,
    /// The `retreat` ending is neutral (the default; `endings: {retreat: ...}` can make it a failure): leaving through
    /// a route step's `retreat` exit then costs no `penalty-wrong-location` either.
    pub neutral_retreat: bool,
    /// The task names `drops-left` in its `endings` (round 43, Manhandla and Dodongo): an exit leaving wanted bombs
    /// lying pays no exit reward, as that ending ends it ([`crate::rewards::drops_left`]).
    pub drops_left_ends: bool,
    /// The task's `drops_left_narrow`: [`Self::drops_left_ends`] goes by the packs he owed a walk to.
    pub left_packs: Option<LeftPacks>,
    /// `reward.keep_fairy` (2.0.4.0, W6): a kill that throws the 16th-kill fairy away pays no hit reward
    /// ([`GameplayCritic::withheld`]), and taking a fairy pays `reward-gained-fairy`
    /// ([`GameplayCritic::critique_fairy`]).
    pub keep_fairy: bool,
    /// `reward.cellar_keese` (2.0.4.0, W3): a Keese in a cellar whose objective is the way out pays no hit reward
    /// ([`GameplayCritic::withheld`]).
    pub cellar_keese: bool,
    /// `reward.orbiter_hit` (2.0.4.0, W2; 0 off): [`GameplayCritic::critique_orbiter_hit`].
    pub orbiter_hit: f64,
    /// `reward.key_waste` (2.0.4.0, KeyWaste; 0 off): [`GameplayCritic::critique_wasted_key`].
    pub key_waste: f64,
    /// `reward.split_one_side` ([`SPLIT_ONE_SIDE`]): a one-sided split's share of V.
    pub split_one_side: f64,
    /// `reward.split_both` ([`SPLIT_BOTH`]): a two-sided split's total share of V.
    pub split_both: f64,
    /// `reward.beam_hit_reward` and `reward.beam_distance_reward`: a sword shot's hit, and a far one's extra.
    pub beam_hit_reward: f64,
    pub beam_distance_reward: f64,
    /// `reward.beam_first_frame`: where the lined-up projection starts the shot.
    pub shot_start: beams::ShotStart,
    /// `reward.overworld_walls`: an overworld rock wall opened pays as a dungeon's bomb wall.
    pub overworld_walls: bool,
    /// `reward.swing_damage` (docs/wand-swing-study.md 5; None off): swings are paid by the damage they do
    /// ([`GameplayCritic::critique_swing`]) and by no other hit term.
    pub swing: Option<SwingPay>,
    /// `reward-orbiter-hit` payments per room ([`ORBITER_HITS_PAID`]).
    orbiter_hits: HashMap<MapLocation, u32>,
    /// The `reward-orbiter-hit` payments a look-ahead prediction holds, by prediction id, with their room: given back
    /// to the room's count for each child it never lands on (its pay is taken back by the settlement).
    orbiter_predicted: HashMap<u64, (MapLocation, u32)>,
    correct_locations: HashSet<MapLocation>,
    /// The maze steps (room, `MazeStep` after the loop) correct maze loops reached, rewarded like new rooms.
    correct_loops: HashSet<(MapLocation, u8)>,
    room_combat_counts: HashMap<MapLocation, i32>,
    /// The units a hit of Link's sword takes as the step begins ([`Fights::decay`]).
    hit: i32,
    room_steps: u32,
    stunned_enemies: HashSet<(MapLocation, u8)>,
    puzzles_rewarded: HashSet<(MapLocation, String)>,
    /// `reward-beam-timed` payments per room, decayed as combat rewards are ([`COMBAT_DECAY_THRESHOLD`]).
    timed_shots: HashMap<MapLocation, i32>,
    /// `reward-block-projectile` payments per room with `block_own_decay`, decayed as combat rewards are.
    blocks: HashMap<MapLocation, i32>,
    /// What each pending look-ahead prediction's firing step was paid for it, by prediction id (2.0.3.0,
    /// [`GameplayCritic::set_prices`]); taken back from when it settles ([`GameplayCritic::critique_settlement`]).
    prices: HashMap<u64, Price>,
    /// What swing steps charged each pending bomb prediction early, by id (2.0.6.0, `docs/bomb-proximity.md` §8.3);
    /// its settlement charges only the rest ([`GameplayCritic::critique_settlement`]).
    charged: HashMap<u64, EarlyCharge>,
    /// The room's last defined potential (2.0.3.0, FableReward82 P1), held while Link has none: a state whose own
    /// potential is undefined (the sword cursed in a fight, no target, Link off the wavefront) reads as this one
    /// ([`GameplayCritic::critique_movement`]; 2.0.6.0, PbrsFix: until then the gap's frames were kept beside it and
    /// the next defined step paid it with their compound interest, without bound). None until the room's first
    /// defined potential.
    held_potential: Option<f64>,
    /// The weapon bombs of Link's in the room whose blast may still hurt, by object slot (`$10`, `$11`): the price of
    /// each if it hurts nothing (2.0.4.0, [`GameplayCritic::critique_wasted_bomb`]).
    bomb_watch: [Option<f64>; 2],
}

impl GameplayCritic {
    pub fn new(pbrs: bool, block_reward: f64, quiet_enemy_penalty: f64) -> GameplayCritic {
        GameplayCritic {
            began_under_clock: false,
            pbrs,
            block_reward,
            quiet_enemy_penalty,
            fixed_pickup_reward: false,
            block_own_decay: false,
            fights: None,
            hit: 1,
            boss_ate_bomb_penalty: REWARD_MEDIUM,
            left_drop_penalty: 0.0,
            drops_left_price: 0.0,
            weapon_bomb_miss: 0.0,
            sword_blocked_penalty: crate::config::SWORD_BLOCKED_PENALTY,
            beam_kill_reward: crate::config::BEAM_KILL_REWARD,
            beam_timed_reward: crate::config::BEAM_TIMED_REWARD,
            beam_unfired_penalty: crate::config::BEAM_UNFIRED_PENALTY,
            beam_hit_reward: crate::config::BEAM_HIT_REWARD,
            beam_distance_reward: crate::config::BEAM_DISTANCE_REWARD,
            shot_start: beams::ShotStart::Made,
            overworld_walls: false,
            bomb_catch_min: 0,
            neutral_retreat: true,
            drops_left_ends: false,
            left_packs: None,
            keep_fairy: false,
            cellar_keese: false,
            correct_locations: HashSet::new(),
            correct_loops: HashSet::new(),
            room_combat_counts: HashMap::new(),
            room_steps: 0,
            stunned_enemies: HashSet::new(),
            puzzles_rewarded: HashSet::new(),
            timed_shots: HashMap::new(),
            blocks: HashMap::new(),
            prices: HashMap::new(),
            charged: HashMap::new(),
            orbiter_hit: 0.0,
            key_waste: 0.0,
            split_one_side: SPLIT_ONE_SIDE,
            split_both: SPLIT_BOTH,
            swing: None,
            orbiter_hits: HashMap::new(),
            orbiter_predicted: HashMap::new(),
            held_potential: None,
            bomb_watch: [None; 2],
        }
    }

    /// The configured critic (`create_critic`); errors for an unknown `reward_profile`. It pays by
    /// `reward.swing_damage` wherever that is on: [`GameplayCritic::for_state`] asks where.
    pub fn for_config(config: &SpecialistConfig) -> Result<GameplayCritic, ConfigError> {
        Self::paying(config, config.reward.swing_damage > 0.0)
    }

    /// The critic of an episode, or of a chain's room, that starts at `state`
    /// ([`SpecialistConfig::pays_by_damage`]).
    pub fn for_state(config: &SpecialistConfig, state: &GameView) -> Result<GameplayCritic, ConfigError> {
        Self::paying(config, config.pays_by_damage(state))
    }

    /// Whether swings are paid by their damage: its session must count so ([`zelda::Session::set_count_by_damage`]).
    pub fn pays_by_damage(&self) -> bool {
        self.swing.is_some()
    }

    fn paying(config: &SpecialistConfig, by_damage: bool) -> Result<GameplayCritic, ConfigError> {
        if !REWARD_PROFILES.contains(&config.reward_profile.as_str()) {
            return Err(ConfigError(format!(
                "specialists/{}.yaml: reward_profile: unknown {:?}; known: {REWARD_PROFILES:?}",
                config.name, config.reward_profile
            )));
        }
        let mut critic = GameplayCritic::new(
            config.reward.pbrs,
            config.reward.block_reward,
            config.reward.quiet_enemy_penalty,
        );
        critic.block_own_decay = config.reward.block_own_decay;
        critic.fights = (config.reward.decay_beyond_health && (by_damage || !config.reward.swing_damage_with_rod))
            .then(Fights::default);
        critic.fixed_pickup_reward = config.reward.fixed_pickup_reward;
        critic.boss_ate_bomb_penalty = config.reward.boss_ate_bomb_penalty;
        critic.left_drop_penalty = config.reward.left_drop_penalty;
        critic.drops_left_price = config.drops_left_price;
        critic.weapon_bomb_miss = config.reward.weapon_bomb_miss;
        critic.sword_blocked_penalty = config.reward.sword_blocked_penalty;
        critic.beam_kill_reward = config.reward.beam_kill_reward;
        critic.beam_timed_reward = config.reward.beam_timed_reward;
        critic.beam_unfired_penalty = config.reward.beam_unfired_penalty;
        critic.beam_hit_reward = config.reward.beam_hit_reward;
        critic.beam_distance_reward = config.reward.beam_distance_reward;
        if config.reward.beam_first_frame {
            critic.shot_start = beams::ShotStart::FirstFrame;
        }
        critic.overworld_walls = config.reward.overworld_walls;
        critic.bomb_catch_min = config.reward.bomb_catch_min;
        critic.orbiter_hit = config.reward.orbiter_hit;
        critic.key_waste = config.reward.key_waste;
        critic.neutral_retreat = config.endings.get(RETREAT).is_none_or(|outcome| outcome == NEUTRAL);
        critic.drops_left_ends = config.endings.contains_key(DROPS_LEFT);
        critic.left_packs = config.narrow_drops().map(LeftPacks::new);
        critic.keep_fairy = config.reward.keep_fairy;
        critic.cellar_keese = config.reward.cellar_keese;
        critic.split_one_side = config.reward.split_one_side;
        critic.split_both = config.reward.split_both;
        if by_damage {
            // What pays a swing's hit otherwise (0 in the task already unless it names `swing_damage_with_rod`).
            critic.beam_kill_reward = 0.0;
            critic.beam_timed_reward = 0.0;
            critic.beam_unfired_penalty = 0.0;
            critic.orbiter_hit = 0.0;
        }
        critic.swing = by_damage.then(|| {
            let burn = config.reward.burn_in_reach.expect("a task that names swing_damage names burn_in_reach");
            SwingPay::new(config.reward.swing_damage, burn)
        });
        Ok(critic)
    }

    /// Called at every episode start.
    pub fn clear(&mut self) {
        self.began_under_clock = false;
        self.correct_locations.clear();
        self.correct_loops.clear();
        self.room_combat_counts.clear();
        if let Some(fights) = &mut self.fights {
            fights.clear();
        }
        if let Some(left) = &mut self.left_packs {
            left.clear();
        }
        self.room_steps = 0;
        self.stunned_enemies.clear();
        self.puzzles_rewarded.clear();
        self.timed_shots.clear();
        self.blocks.clear();
        self.prices.clear();
        self.charged.clear();
        self.orbiter_hits.clear();
        self.orbiter_predicted.clear();
        self.held_potential = None;
        self.bomb_watch = [None; 2];
        if let Some(pay) = &mut self.swing {
            pay.clear();
        }
    }

    /// Keeps what a step was paid for each look-ahead prediction it recorded
    /// ([`crate::rewards::price_predictions`]) until the prediction settles.
    pub fn set_prices(&mut self, prices: impl IntoIterator<Item = (u64, Price)>) {
        self.prices.extend(prices);
    }

    /// The first prediction `change` settles or charges early that no step priced ([`GameplayCritic::set_prices`]): a
    /// pricing bug, which would otherwise show only as a missing take-back (FableReward82 P3).
    pub fn unpriced(&self, change: &Change) -> Option<u64> {
        let credit = &change.credit;
        credit.settled.iter().map(|s| s.id).chain(credit.spoiled.iter().map(|e| e.id)).find(|id| !self.prices.contains_key(id))
    }

    /// Decay multiplier for combat rewards in a room (counts the event).
    fn combat_decay(&mut self, location: MapLocation) -> f64 {
        let decay = self.room_decay(location);
        *self.room_combat_counts.entry(location).or_insert(0) += 1;
        decay
    }

    /// The decay of a combat reward in `location` as the step begins: by its events ([`GameplayCritic::decay_after`]),
    /// or by the health taken there ([`Fights`]).
    fn room_decay(&self, location: MapLocation) -> f64 {
        match &self.fights {
            Some(fights) => fights.decay(location, self.hit),
            None => Self::decay_after(self.room_combat_counts.get(&location).copied().unwrap_or(0)),
        }
    }

    /// The decay of the next event `counts` holds for `location` (counts it): 1 up to [`COMBAT_DECAY_THRESHOLD`]
    /// events, then halving.
    fn decay(counts: &mut HashMap<MapLocation, i32>, location: MapLocation) -> f64 {
        let count = counts.entry(location).or_insert(0);
        let before = *count;
        *count += 1;
        Self::decay_after(before)
    }

    fn decay_after(events: i32) -> f64 {
        let excess = events - COMBAT_DECAY_THRESHOLD;
        if excess <= 0 { 1.0 } else { COMBAT_DECAY_RATE.powi(excess) }
    }

    /// The step, already critiqued, leaves its room with wanted bombs behind, by the task's `drops-left`: any lying in the
    /// state before it ([`crate::objective::bombs_left_behind`]), or narrowed the packs he owed a walk to
    /// ([`LeftPacks::ends`]).
    pub fn leaves_bombs(&self, c: &Critique) -> bool {
        let before = &c.change.previous;
        before.full_location() != c.change.state.full_location()
            && match &self.left_packs {
                Some(left) => left.ends(),
                None => crate::objective::bombs_left_behind(before, c.prev_objective.own_bombs) > 0,
            }
    }

    /// Adds this step's gameplay rewards (`critique_gameplay`).
    pub fn critique(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        if change.gained_triforce() {
            rewards.add(Outcome::reward("reward-gained-triforce", REWARD_MAXIMUM));
        }
        // The state before the step alone: every action from there is paid in the same decay.
        if let Some(fights) = &mut self.fights {
            self.hit = sword_units(&change.previous);
            fights.see(&change.previous);
        }
        if let Some(left) = &mut self.left_packs {
            left.step(change, c.prev_objective);
        }
        self.critique_swing(c, rewards);
        self.critique_attack(c, rewards);
        self.critique_beams(c, rewards);
        self.critique_orbiter_hit(c, rewards);
        self.critique_dodongo(c, rewards);
        self.critique_recorder(c, rewards);
        self.critique_item_usage(c, rewards);
        self.critique_settlement(c, rewards);
        self.critique_wasted_bomb(c, rewards);
        self.critique_wasted_key(c, rewards);
        self.critique_equipment_pickup(c, rewards);
        self.critique_puzzles(c, rewards);
        self.critique_location_change(c, rewards);
        self.critique_movement(c, rewards);
        self.critique_block(c, rewards);
        if self.quiet_enemy_penalty != 0.0
            && c.quiet_steps > ROOM_STEP_GRACE
            && change
                .state
                .enemies
                .iter()
                .any(|e| e.is_active() && !e.is_dying())
        {
            rewards.add(Outcome::penalty(
                "penalty-quiet-enemies",
                -self.quiet_enemy_penalty,
            ));
        }
        self.critique_health_change(c, rewards);
        self.critique_fairy(c, rewards);
        // Round 38: a Bubble's touch costs no health but blocks the sword for 151-160 frames (asm:Bubble_Update) and
        // shoves Link; one payment a touch (the block timer's rise: a second touch while blocked restarts it, and
        // pays again), flat, whatever the hearts.
        if self.sword_blocked_penalty > 0.0 && change.bubble_touched() {
            rewards.add(Outcome::penalty("penalty-sword-blocked", -self.sword_blocked_penalty));
        }
        self.critique_wallmaster(c, rewards);
        if change.health_lost > 0.0 {
            // The potential's terms keep their value (2.0.3.0): halving them would break the telescoping sum. So does
            // a swing's damage: of two swings that both leave Link hurt, or one of them, the pay follows the damage.
            rewards.scale_rewards(0.5, &["reward-gained-", "reward-pbrs-", "reward-swing-"]);
        }
        if let Some(fights) = &mut self.fights {
            fights.take(change.previous.full_location(), &change.observed.enemies_hit);
        }
    }

    /// `reward.swing_damage` ([`SwingPay`]): the step's own swing by the damage it does, in the room's combat decay as
    /// the step begins. A slot pays nothing that no weapon can kill (Manhandla's base) or whose hit the task's switches
    /// withhold ([`GameplayCritic::withheld`]).
    fn critique_swing(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let Some(mut pay) = self.swing.take() else { return };
        let room = c.change.previous.full_location();
        let decay = self.room_decay(room);
        let base = |slot| slot == MANHANDLA_BASE_SLOT && Self::kind_of(c.change, slot) == Some(enemy::MANHANDLA);
        let events = pay.step(c, decay, |slot| base(slot) || self.withheld(c, slot), rewards);
        if events != 0 {
            *self.room_combat_counts.entry(room).or_insert(0) += events;
        }
        self.swing = Some(pay);
    }

    fn critique_equipment_pickup(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let (prev, curr) = (&c.change.previous, &c.change.state);
        // A treasure the route step refuses (routes.yaml `treasure: refuse`, Dungeon 5's 0x65 westbound): its pickup
        // (the room's item-taken flag rising, asm:Item_TryTake) costs instead of paying.
        let room = curr.full_location();
        if c.prev_objective.treasure_refused
            && room == prev.full_location()
            && room.level > 0
            && !room.in_cave
            && room_flags(curr.ram(), room.value) & FLAG_ITEM_TAKEN != 0
            && room_flags(prev.ram(), room.value) & FLAG_ITEM_TAKEN == 0
        {
            rewards.add(Outcome::penalty("penalty-refused-treasure", -REWARD_LARGE));
            return;
        }
        for (attr, name, value) in EQUIPMENT {
            // The map and compass are the current level's: walking into a dungeon whose map Link holds is no pickup.
            if matches!(attr, "map" | "compass") && prev.level() != curr.level() {
                continue;
            }
            let (before, after) = (equipment_value(prev, attr), equipment_value(curr, attr));
            if before < after {
                let value = if attr == "rupees" { rupee_reward(after - before) } else { value };
                rewards.add(Outcome::reward(name, value));
            }
        }
    }

    fn critique_puzzles(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let (prev, curr) = (&c.change.previous, &c.change.state);
        if prev.full_location() != curr.full_location() {
            return;
        }
        if curr.level() == 0 {
            // An overworld rock wall (game.yaml `bomb_secret`: 0:0x05, 0:0x2c), under `reward.overworld_walls`.
            if self.overworld_walls && !curr.in_cave() && prev.ow_bomb_secret_closed() && !curr.ow_bomb_secret_closed() {
                self.reward_puzzle(
                    curr.full_location(),
                    "bomb-rock".into(),
                    Outcome::reward("reward-opened-bomb-wall", REWARD_LARGE),
                    rewards,
                );
            }
            return;
        }
        let before = decode_room_state(prev.ram());
        let after = decode_room_state(curr.ram());
        let location = curr.full_location();
        for (direction, door) in &after.doors {
            let Some(old) = before.door(*direction) else {
                continue;
            };
            if old.is_open || !door.is_open {
                continue;
            }
            match door.kind() {
                "key" => self.reward_puzzle(
                    location,
                    format!("door-{}", direction.name()),
                    Outcome::reward("reward-opened-locked-door", REWARD_MEDIUM),
                    rewards,
                ),
                "bomb" => self.reward_puzzle(
                    location,
                    format!("bomb-{}", direction.name()),
                    Outcome::reward("reward-opened-bomb-wall", REWARD_LARGE),
                    rewards,
                ),
                _ => {}
            }
        }
        // A block that opens a door or stairs, or the one a game.yaml `push_block` room needs pushed one of its ways
        // (Dungeon 1's 0x22: the stairs are there from the start, walled in by blocks).
        let pushed = Direction::from_value(curr.peek(PUSH_BLOCK_DIRECTION));
        let route_block = curr
            .game_map()
            .get(location)
            .is_some_and(|r| pushed.is_some_and(|d| r.push_block.contains(&d)));
        if after.has_push_block
            && before.block_push_complete == 0
            && after.block_push_complete > 0
            && (route_block
                || matches!(
                    after.secret_trigger,
                    SecretTrigger::BlockDoor | SecretTrigger::BlockStairs
                ))
        {
            self.reward_puzzle(
                location,
                "push-block".into(),
                Outcome::reward("reward-pushed-block", REWARD_LARGE),
                rewards,
            );
        }
    }

    fn reward_puzzle(
        &mut self,
        location: MapLocation,
        kind: String,
        reward: Outcome,
        rewards: &mut StepRewards,
    ) {
        let key = (location, kind);
        if self.puzzles_rewarded.contains(&key) || rewards.contains(reward.name) {
            return;
        }
        self.puzzles_rewarded.insert(key);
        rewards.add(reward);
    }

    fn critique_health_change(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        let (prev, curr) = (&change.previous, &change.state);
        if prev.max_health() < curr.max_health() {
            rewards.add(Outcome::reward(
                "reward-gained-heart-container",
                REWARD_MAXIMUM,
            ));
        } else if change.health_gained != 0.0 {
            if !change.gained_triforce() {
                let value = if self.fixed_pickup_reward {
                    REWARD_MAXIMUM
                } else {
                    let urgency = 1.0 - prev.health() / curr.max_health() as f64;
                    REWARD_SMALL + REWARD_MEDIUM * urgency
                };
                rewards.add(Outcome::reward("reward-gained-health", value));
            }
        } else if change.health_lost != 0.0 {
            let half_hearts = change.health_lost * 2.0;
            let penalty = (REWARD_SMALL * half_hearts).min(REWARD_MAXIMUM);
            rewards.add(Outcome::penalty("penalty-lost-health", -penalty));
            // 2.0.4.0 (W7): the beams are lost when the hit takes away what a shot needs (`GameView::holds_beams`:
            // the last heart at least half full), not on any hit from exact full health.
            if prev.holds_beams() && !curr.holds_beams() {
                rewards.add(Outcome::penalty("penalty-lost-beams", -REWARD_SMALL));
            }
        }
    }

    /// `reward-gained-fairy` (2.0.4.0, W6, `reward.keep_fairy`): taking a fairy pays once, on the step Link takes it
    /// (seen, not predicted), what a heart heal pays (`reward-gained-health`'s value at the step's start: more the
    /// more hurt Link is, `REWARD_SMALL` at full health, where the fairy heals nothing and paid nothing before). Its
    /// healing goes on paying `reward-gained-health` as it comes.
    fn critique_fairy(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        if !self.keep_fairy || !change.observed.items_gained.contains(&zelda::enums::item::FAIRY) {
            return;
        }
        let prev = &change.previous;
        let urgency = 1.0 - prev.health() / prev.max_health() as f64;
        rewards.add(Outcome::reward("reward-gained-fairy", REWARD_SMALL + REWARD_MEDIUM * urgency));
    }

    /// The Wallmaster shaping (2.0.4.0, T2; C93, `~/zelda/verify/tests/P93-wallmasters.py`): a hand comes out only
    /// while Link stands exactly flush with a wall outside the corner squares
    /// ([`zelda::object_rules::wallmaster_lets_one_out`]) and a hand waits in the wall (state 0), one per 96 frames
    /// (the shared timer `$29`). The hand comes out on the very frame the three hold (asm:Wallmaster_Update), so a
    /// step's end never shows them all: a step that ends on such a spot with a hand waiting, or in which
    /// one came out, is charged (standing or fighting, or moving onto it); a MOVE off such a spot pays back; Link's
    /// tile the objective's is exempt, at each end by that end's objective (so stepping off a flush lure tile pays no
    /// more than stepping back on costs). Half a square off the wall or in a corner is safe and charged nothing.
    fn critique_wallmaster(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        let (prev, curr) = (&change.previous, &change.state);
        if prev.full_location() != curr.full_location()
            || !curr.enemies.iter().any(|e| e.id == enemy::WALLMASTER)
        {
            return;
        }
        let objective_tile = |objective: &Objective, tile: (i32, i32)| {
            objective.targets.contains(&Target::Tile(tile)) || objective.pbrs_targets.contains(&Target::Tile(tile))
        };
        let hand = |s: &GameView, i: u16| s.peek(tables::OBJ_ID.0 as u16 + i) == enemy::WALLMASTER;
        let state_of = |s: &GameView, i: u16| s.peek(tables::OBJ_STATUS.0 as u16 + i);
        let flush = |s: &GameView| {
            zelda::object_rules::wallmaster_lets_one_out(s.link.position.x as u8, s.link.position.y as u8)
        };
        let waiting = |s: &GameView| (1..0xCu16).any(|i| hand(s, i) && state_of(s, i) == 0);
        let emerged = (1..0xCu16).any(|i| hand(curr, i) && state_of(prev, i) == 0 && state_of(curr, i) != 0);
        let curr_on = flush(curr) && (waiting(curr) || emerged) && !objective_tile(c.objective, curr.link.tile());
        let prev_on = flush(prev) && waiting(prev) && !objective_tile(c.prev_objective, prev.link.tile());
        let moving = change.action.kind == ActionKind::Move;
        if curr_on {
            if !moving {
                rewards.add(Outcome::penalty(
                    "penalty-fighting-wallmaster",
                    -REWARD_TINY,
                ));
            } else {
                rewards.add(Outcome::penalty(
                    "penalty-moved-onto-wallmaster",
                    -REWARD_TINY,
                ));
            }
        } else if prev_on && moving {
            rewards.add(Outcome::reward(
                "reward-moved-off-wallmaster",
                REWARD_TINY - REWARD_MINIMUM,
            ));
        }
    }

    /// `reward-block-projectile`: `REWARD_MEDIUM` × `block_reward` a parried shot, decayed by the room's combat count,
    /// which every block advances; with `block_own_decay` the value decays by the room's count of blocks instead (the
    /// combat count still advances, so hits and kills pay as without the switch), and so it does with
    /// `decay_beyond_health`, whose count is of health taken, which a parry takes none of.
    fn critique_block(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let blocks = &c.change.projectile_blocks;
        if blocks.is_empty() {
            return;
        }
        let mut value = 0.0;
        for event in blocks {
            let shared = self.combat_decay(event.full_location);
            let own = self.block_own_decay || self.fights.is_some();
            let decay = if own { Self::decay(&mut self.blocks, event.full_location) } else { shared };
            value += REWARD_MEDIUM * decay * self.block_reward;
        }
        if value != 0.0 {
            rewards.add(Outcome {
                name: "reward-block-projectile",
                value,
                count: blocks.len() as u32,
            });
        }
    }

    /// `reward.bomb_catch_min` (round 40, Darknut40's switched-off proposal): the step placed a bomb that hurt fewer
    /// monsters than the minimum, where one bomb is not right (no boss hit, not the 10th damage-free kill's bomb, not
    /// a `requires_bombs` room). Such a bomb pays no hit reward (`reward-hit`, `reward-bomb-hit`); its cost stands.
    /// What a bomb hurts is its own look-ahead's credit (2.0.3.0: `Change::credit`).
    fn short_catch(&self, c: &Critique) -> bool {
        let change = c.change;
        let prev = &change.previous;
        let own: Vec<u8> = change.credit.bombs().flat_map(|p| p.credited.iter().map(|&(slot, _)| slot)).collect();
        self.bomb_catch_min > 0
            && change.placed_bomb()
            && own.len() < usize::from(self.bomb_catch_min)
            && !prev.next_kill_arms_drop()
            && !c.map.requires_bombs(prev.full_location())
            && !own.iter().any(|&slot| prev.enemy_by_index(slot).is_some_and(|e| enemy::is_boss(e.id)))
    }

    /// The type of the monster in `slot` at the step's start, else its end.
    fn kind_of(change: &Change, slot: u8) -> Option<u8> {
        change.previous.enemy_by_index(slot).or_else(|| change.state.enemy_by_index(slot)).map(|e| e.id)
    }

    /// `slot` holds a Vire's Red Keese or a Zol's child Gel ([`SPLIT_CHILD_REWARD`]).
    fn is_child(change: &Change, slot: u8) -> bool {
        Self::kind_of(change, slot).is_some_and(enemy::is_split_child)
    }

    /// A hit on `slot` the hit terms pay no matter what (2.0.3.0): Manhandla's base pays nothing (the owner, Dec 4,
    /// "Manhandla: the bomb pays per hand killed"; its HP goes to 0 on its first hit and it can't die); nor, when a bomb
    /// made it (a BOMB step's predicted hits, or a blast's on any step), do Manhandla's hands (`reward-manhandla-hand`
    /// pays those) or the NSU Room's Keese ([`NO_KEESE_BOMB_PAY`]).
    fn unpaid(change: &Change, slot: u8) -> bool {
        let id = Self::kind_of(change, slot);
        let bombed = change.action.kind == ActionKind::Bomb || change.observed.blasted.contains(&slot);
        (id == Some(enemy::MANHANDLA) && (slot == MANHANDLA_BASE_SLOT || bombed))
            || (bombed && change.previous.full_location() == NO_KEESE_BOMB_PAY && id.is_some_and(is_keese))
    }

    /// A hit on `slot` the hit terms withhold under the task's switches (2.0.4.0), no penalty: with `keep_fairy`, a
    /// kill that throws the 16th-kill fairy away ([`GameplayCritic::throws_fairy`]); with `cellar_keese`, a Keese in
    /// a cellar whose objective is the way out ([`GameplayCritic::cellar_keese_unpaid`]).
    fn withheld(&self, c: &Critique, slot: u8) -> bool {
        let id = Self::kind_of(c.change, slot);
        self.cellar_keese_unpaid(c, id) || (self.keep_fairy && self.throws_fairy(c, slot, id))
    }

    /// `keep_fairy` (C53, C57, C58; drops.rs: the drop is decided as the 16th kill's sparkle ends, about 19 frames
    /// on): the step's kill of `slot` (type `id`) throws the fairy away. At a damage-free streak of 15 (the next kill
    /// the 16th, the observation's `fairy_next`): one of two or more kills in the step, or a monster that never drops
    /// ([`zelda::drops::no_drop_type`]) while one that can drop it is left (the FIGHT's targets' own test: a room of
    /// them alone has no better 16th). At 16 with a monster that can drop the fairy still in its sparkle: any kill (it
    /// makes the count 17 before the drop is decided). In a swing with the wand, or a step counted by damage, the kills are the game's own count
    /// ([`GameplayCritic::kills_counted`]), which one monster can move by 2: from 14 that is the 16th kill, from 15 it
    /// passes it.
    fn throws_fairy(&self, c: &Critique, slot: u8, id: Option<u8>) -> bool {
        let prev = &c.change.previous;
        let kills = |&(s, damage): &(u8, i32)| prev.enemy_by_index(s).is_some_and(|e| damage >= e.health.max(1));
        if !c.change.enemies_hit.iter().any(|hit| hit.0 == slot && kills(hit)) {
            return false;
        }
        // Blade and rod can kill one monster twice, whatever pays the hit.
        if c.change.count.is_some() || c.change.wand.is_some() {
            let streak = prev.kill_streak();
            return match streak {
                ..=15 => streak + self.kills_counted(c) >= 17 || (streak == 15 && Self::spares_for_fairy(prev, id)),
                16 => Self::fairy_pending(prev),
                _ => false,
            };
        }
        match prev.kill_streak() {
            15 => {
                let double = c.change.enemies_hit.iter().filter(|&hit| kills(hit)).count() >= 2;
                double || Self::spares_for_fairy(prev, id)
            }
            16 => Self::fairy_pending(prev),
            _ => false,
        }
    }

    /// The kills this step adds to the damage-free streak as the game counts them (`$627`, which counts a monster twice
    /// when blade and rod land on one frame and each takes all its health byte holds), with those the look-ahead sees
    /// its shots make. No fewer than the monsters its hits kill (a hit to Link in the step clears the count).
    fn kills_counted(&self, c: &Critique) -> i32 {
        let change = c.change;
        let kills = |&&(s, damage): &&(u8, i32)| {
            change.previous.enemy_by_index(s).is_some_and(|e| damage >= e.health.max(1))
        };
        let counted = change.state.kill_streak() - change.previous.kill_streak();
        let predicted: usize = change.credit.predictions.iter().map(|p| p.kills.len()).sum();
        (counted.max(0) + predicted as i32).max(change.enemies_hit.iter().filter(kills).count() as i32)
    }

    /// At a streak of 15, a monster of type `id` never drops while another in the room can make the 16th kill.
    fn spares_for_fairy(prev: &GameView, id: Option<u8>) -> bool {
        id.is_some_and(zelda::drops::no_drop_type) && prev.active_enemies().any(|e| !zelda::drops::no_drop_type(e.id))
    }

    /// The streak's 16th kill is in its sparkle and can drop the fairy (not a never-dropping type, nor the room item's
    /// slot-1 Stalfos or Gibdo: `zelda::bomb_windows::never_drops`): the drop is still to be decided.
    fn fairy_pending(prev: &GameView) -> bool {
        prev.kill_streak() == 16
            && prev.enemies.iter().any(|e| {
                e.is_dying()
                    && !zelda::drops::no_drop_type(e.id)
                    && !zelda::bomb_windows::never_drops(e.id, e.index)
            })
    }

    /// A monster the switches tell Link to leave alone, for the beam terms that pay or charge a shot lined up on it
    /// (`reward-beam-timed`, `penalty-beam-unfired`): a cellar's Keese once the exit is the objective, and with
    /// `keep_fairy` one whose kill would throw the fairy away (a never-dropping type at 15, any at 16 while the
    /// 16th's drop is pending).
    fn spared(&self, c: &Critique, slot: u8) -> bool {
        let prev = &c.change.previous;
        let id = prev.enemy_by_index(slot).map(|e| e.id);
        self.cellar_keese_unpaid(c, id)
            || (self.keep_fairy
                && ((prev.kill_streak() == 15 && Self::spares_for_fairy(prev, id)) || Self::fairy_pending(prev)))
    }

    /// `cellar_keese`: a monster of type `id` is a Keese in a cellar whose objective was the way out as the step
    /// began ([`zelda::aimless::cellar_exit`]: no Keese is worth waiting for once the item is taken).
    fn cellar_keese_unpaid(&self, c: &Critique, id: Option<u8>) -> bool {
        self.cellar_keese
            && id.is_some_and(is_keese)
            && zelda::aimless::cellar_exit(&c.change.previous, c.prev_objective)
    }

    fn critique_attack(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        // With `reward.swing_damage` a swing's hits are that term's alone, whatever step they land on; every other
        // weapon's pay as without it.
        let by_damage = self.swing.is_some();
        let credited = match &change.count {
            Some(count) if by_damage => &count.others,
            _ => &change.enemies_hit,
        };
        let (prev, curr) = (&change.previous, &change.state);
        let kind = change.action.kind;
        let is_boss = |index: u8| {
            prev.enemy_by_index(index)
                .or_else(|| curr.enemy_by_index(index))
                .is_some_and(|e| enemy::is_boss(e.id))
        };
        // A Vire or a Zol, and its children, is one price however it dies ([`SPLIT_CHILD_REWARD`]): the hit that
        // splits it (one it survives, asm:Vire_CheckCollisions, asm:Zol_CheckCollisions) pays `reward-hit` whatever
        // weapon made it, and each child its share.
        let splits = |&(slot, damage): &(u8, i32)| {
            prev.enemy_by_index(slot).is_some_and(|e| matches!(e.id, enemy::VIRE | enemy::ZOL) && damage < e.health)
        };
        let (mut split_hit, mut children) = (false, 0);
        let mut paid: Vec<(u8, i32)> = Vec::new();
        let counts = |slot: u8| !Self::unpaid(change, slot) && !self.withheld(c, slot);
        // A split swing's sides with a counted hit (a splitting hit counts, as a plain swing pays `reward-hit` for it; a
        // child doesn't, it keeps its own share whatever swing hit it: [`SPLIT_ONE_SIDE`]). In a cave a split is
        // charged as a plain swing (`penalty-attack-cave`).
        let split = change
            .split_sides_hit(|slot| counts(slot) && !Self::is_child(change, slot))
            .filter(|_| !curr.in_cave() && !by_damage);
        for hit in credited.iter().filter(|&&(slot, _)| counts(slot)) {
            if Self::is_child(change, hit.0) {
                children += 1;
            } else if splits(hit) {
                split_hit = true;
            } else {
                paid.push(*hit);
            }
        }
        if children != 0 && !curr.in_cave() {
            rewards.add(Outcome {
                name: "reward-split-child",
                value: SPLIT_CHILD_REWARD * self.room_decay(curr.full_location()) * f64::from(children),
                count: children,
            });
        }
        let boss_hits: i32 = paid
            .iter()
            .filter(|(i, _)| is_boss(*i))
            .map(|(_, n)| n)
            .sum();
        let hits = paid.len();
        let beam_hit = hits != 0
            && !(by_damage && zelda::actions::has_forms(kind))
            && prev.are_beams_available()
            && curr.animation_state(AnimationKind::Beams) != AnimationState::Inactive;
        let beam_far = beam_hit
            && paid.iter().any(|&(i, _)| curr.enemy_by_index(i).is_some_and(|e| e.distance > BEAM_DISTANCE_THRESHOLD));
        if boss_hits != 0 {
            rewards.add_scaled(
                Outcome::reward("reward-boss-hit", REWARD_LARGE),
                boss_hits as f64,
            );
        } else if let Some(sides) = split
            && sides.contains(&true)
        {
            let decay = self.combat_decay(curr.full_location());
            let v = if beam_hit { self.beam_hit_reward } else { REWARD_SMALL };
            // A share of 0 (a task's `split_one_side: 0`, or `split_both` equal to it) pays no term at all.
            if self.split_one_side > 0.0 {
                rewards.add(Outcome::reward(REWARD_SPLIT_SWING_HIT, self.split_one_side * v * decay));
            }
            let second = self.split_both - self.split_one_side;
            if sides == [true, true] && second > 0.0 {
                rewards.add(Outcome::reward(REWARD_SPLIT_SWING_SECOND, second * v * decay));
            }
            if beam_far && self.beam_distance_reward > 0.0 {
                rewards.add(Outcome::reward("reward-beam-distance", self.beam_distance_reward * decay));
            }
        } else if split.is_none() && beam_hit {
            let decay = self.combat_decay(curr.full_location());
            rewards.add(Outcome::reward("reward-beam-hit", self.beam_hit_reward * decay));
            if beam_far && self.beam_distance_reward > 0.0 {
                rewards.add(Outcome::reward("reward-beam-distance", self.beam_distance_reward * decay));
            }
        } else if split.is_none() && (hits != 0 || split_hit) && !self.short_catch(c) {
            if !curr.in_cave() {
                let decay = self.combat_decay(curr.full_location());
                rewards.add(Outcome::reward("reward-hit", REWARD_SMALL * decay));
            } else if !rewards.contains("penalty-attack-cave") {
                rewards.add(Outcome::penalty("penalty-attack-cave", -REWARD_MAXIMUM));
            }
        } else if !matches!(
            kind,
            // No strike of their own: BOMB and CANDLE hit later (the fire moves for 31 frames), RECORDER and FOOD never.
            ActionKind::Move
                | ActionKind::Wait
                | ActionKind::Bomb
                | ActionKind::Clip
                | ActionKind::Recorder
                | ActionKind::Food
                | ActionKind::Candle
        ) && change.enemies_stunned.is_empty()
            // A hit that landed is no miss, paid or not (2.0.3.0: a swing held for a pending bomb's blast,
            // `zelda::ledger`, or Manhandla's base).
            && change.enemies_hit.is_empty()
            && change.observed.enemies_hit.is_empty()
        {
            rewards.add(Outcome::penalty("penalty-attack-miss", -REWARD_MINIMUM));
        }

        if !change.enemies_stunned.is_empty() && kind == ActionKind::Boomerang {
            let location = curr.full_location();
            let mut any_new = false;
            for &i in &change.enemies_stunned {
                if self.stunned_enemies.insert((location, i)) {
                    any_new = true;
                }
            }
            if any_new {
                let decay = self.combat_decay(location);
                rewards.add(Outcome::reward(
                    "reward-boomerang-stun",
                    REWARD_SMALL * decay,
                ));
            }
        }
    }

    /// Round 38, sword shots at range ([`zelda::beams`]; the owner: "The model is super happy to walk up to enemies
    /// and just hit them up close. It should get more reward for long range kills (out of melee range), and possibly
    /// a small penalty for ignoring a lined up shot"). On a step that fires a shot ([`beams::fired`]):
    /// `reward-beam-kill` when the hits the look-ahead credits to it kill a monster (not a boss, nor a split's child:
    /// [`SPLIT_CHILD_REWARD`]) that stood out of
    /// melee range ([`beams::MELEE_REACH`]), decayed with the room's combat rewards; `reward-beam-timed` when the
    /// decision's projection ([`beams::lined_up`]) had the shot meet a monster in the direction fired
    /// ([`beams::shot_direction`]: a split's turn that never landed sent it back), whether it
    /// does or not (decayed on its own count per room), unless the monster it meets is a split's child or a Vire or a
    /// Zol the shot would split rather than kill (FableFix81 P2: the timed shot let a far shot's split out-pay the
    /// bomb, against the owner's Dec 5 "bombing vire shouldn't pay less"; [`SPLIT_CHILD_REWARD`]). On a MOVE or WAIT
    /// from a decision lined up so (the shot not taken; another weapon used is a choice, not an oversight):
    /// `penalty-beam-unfired`, flat.
    fn critique_beams(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        if change.entered_room() {
            return;
        }
        let prev = &change.previous;
        let fired = beams::fired(change);
        let location = prev.full_location();
        if fired && self.beam_kill_reward > 0.0 {
            let far_kill = change.enemies_hit.iter().any(|&(slot, damage)| {
                !self.withheld(c, slot)
                    && prev.enemy_by_index(slot).is_some_and(|e| {
                        !enemy::is_boss(e.id)
                            && !enemy::is_split_child(e.id)
                            && e.distance > beams::MELEE_REACH
                            && damage >= e.health.max(1)
                    })
            });
            if far_kill {
                // `reward-beam-hit` (a split's `reward-split-swing-hit`) counted this step's event already.
                let events = self.room_combat_counts.get(&location).copied().unwrap_or(1);
                let decay = match &self.fights {
                    Some(fights) => fights.decay(location, self.hit),
                    None => Self::decay_after(events - 1),
                };
                rewards.add(Outcome::reward("reward-beam-kill", self.beam_kill_reward * decay));
            }
        }
        if self.beam_timed_reward <= 0.0 && self.beam_unfired_penalty <= 0.0 {
            return;
        }
        // 2.0.4.0: a monster the switches spare is no shot to take ([`GameplayCritic::spared`]).
        let mut lined = beams::lined_up_at(prev, self.shot_start);
        lined.retain(|&(_, slot)| !self.spared(c, slot));
        if lined.is_empty() {
            return;
        }
        if !fired {
            if self.beam_unfired_penalty > 0.0 && matches!(change.action.kind, ActionKind::Move | ActionKind::Wait) {
                rewards.add(Outcome::penalty("penalty-beam-unfired", -self.beam_unfired_penalty));
            }
        } else if self.beam_timed_reward > 0.0
            && let Some(&(_, slot)) = lined.iter().find(|(d, _)| *d == beams::shot_direction(change))
            && !prev.enemy_by_index(slot).is_some_and(|e| splits_under_shot(prev, e))
        {
            let decay = Self::decay(&mut self.timed_shots, location);
            rewards.add(Outcome::reward("reward-beam-timed", self.beam_timed_reward * decay));
        }
    }

    /// 2.0.4.0 (W2; the owner, Dec 8: "link didn't sword through the 'bees' to avoid damage when bypassing him [...]
    /// Did the same on patra 2"): `reward-orbiter-hit`, `reward.orbiter_hit` per Patra child (`$25`/`$26`) a SWORD
    /// or BEAMS step hits while the step's objective is no fight: a crossing (9x16 passed with 4 bombs or more, 9x61's
    /// passes; a fight's children are its targets and pay as such). A hit child flashes for about 32 frames, during
    /// which it touches nothing (zelda-asm enemies.md "# Patra", Weapons); a dead one never comes round again.
    /// Beside the hit's own `reward-hit`, for the first [`ORBITER_HITS_PAID`] such hits a room in the episode: what
    /// clears the way, not a fight for its own sake; a predicted hit (a sword shot's) that never lands gives its count
    /// back when it settles, as its pay is taken back (`penalty-unlanded-credit`). Measured on 2.0.3.0's fresh games
    /// (Review203, `~/zelda/slices/2.0.3.0-a3-mwg-s1/patra-bypass/README.md`): 9x16's bypass hurt in 428 of 445
    /// visits (463 of 487 hits an orbiter's) and 350 of those never swung; 9x61's second pass hurt in 536 of 583, 505
    /// never swung.
    fn critique_orbiter_hit(&mut self, c: &Critique, rewards: &mut StepRewards) {
        if self.orbiter_hit <= 0.0 {
            return;
        }
        let change = c.change;
        let child = |slot: u8| Self::kind_of(change, slot).is_some_and(zelda::threat::is_orbiter);
        let hit = change.enemies_hit.iter().filter(|&&(slot, _)| child(slot)).count() as u32;
        if hit != 0
            && matches!(change.action.kind, ActionKind::Sword | ActionKind::Beams)
            && c.prev_objective.kind != ObjectiveKind::Fight
        {
            let room = change.previous.full_location();
            let paid = self.orbiter_hits.entry(room).or_insert(0);
            let count = hit.min(ORBITER_HITS_PAID.saturating_sub(*paid));
            *paid += count;
            if count != 0 {
                rewards.add(Outcome { name: "reward-orbiter-hit", value: self.orbiter_hit * f64::from(count), count });
                // What the step's own frames landed is counted first, then each prediction's children in turn.
                let credited = |p: &zelda::ledger::Prediction| p.credited.iter().filter(|&&(s, _)| child(s)).count();
                let predicted = change.credit.predictions.iter().map(credited).sum::<usize>() as u32;
                let mut left = count.saturating_sub(hit.saturating_sub(predicted));
                for p in &change.credit.predictions {
                    let n = (credited(p) as u32).min(left);
                    if n != 0 {
                        self.orbiter_predicted.insert(p.id, (room, n));
                        left -= n;
                    }
                }
            }
        }
        for s in &change.credit.settled {
            if let Some((room, n)) = self.orbiter_predicted.remove(&s.id) {
                let back = (s.unlanded.iter().filter(|&&slot| child(slot)).count() as u32).min(n);
                if let Some(paid) = self.orbiter_hits.get_mut(&room) {
                    *paid = paid.saturating_sub(back);
                }
            }
        }
    }

    /// Bombs: placing one costs (`penalty-bomb-used`: a bomb that hits nothing is a loss), each hit the bomb's own
    /// look-ahead credits to the placing step pays (`reward-bomb-hit`; 2.0.3.0: only its own prediction's,
    /// `Change::credit`, not another bomb's landing in the same step; never a split's child, which pays its share,
    /// [`SPLIT_CHILD_REWARD`], nor Manhandla),
    /// each Manhandla hand its blast kills pays `reward-manhandla-hand` ([`MANHANDLA_HAND_REWARD`], outside the
    /// clamp), and a 10th damage-free kill made with a bomb, which arms a forced drop of 4 bombs, pays
    /// `reward-armed-bomb-drop` on the step it happens (the owner, Nov 11; picking the bombs up is
    /// `reward-gained-bombs`). With `reward.bomb_catch_min` the hits of a bomb that hurt fewer pay nothing
    /// ([`GameplayCritic::short_catch`]).
    fn critique_item_usage(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        if change.armed_bomb_drop() {
            rewards.add(Outcome::reward("reward-armed-bomb-drop", REWARD_LARGE));
        }
        if change.placed_bomb() {
            rewards.add(Outcome::penalty("penalty-bomb-used", -REWARD_SMALL));
            let hits = change
                .credit
                .bombs()
                .flat_map(|p| &p.credited)
                .filter(|&&(slot, _)| {
                    !Self::unpaid(change, slot) && !Self::is_child(change, slot) && !self.withheld(c, slot)
                })
                .count();
            if hits != 0 && !self.short_catch(c) {
                rewards.add_scaled(Outcome::reward("reward-bomb-hit", REWARD_MEDIUM), hits as f64);
            }
        }
        // Each hand a blast kills pays: on its BOMB step as the look-ahead predicted it, or on the step it dies where
        // the look-ahead did not (FableReward82 P3: it was paid `reward-boss-hit` per HP, up to the clamp's 1.00).
        let hand = |slot: u8| slot != MANHANDLA_BASE_SLOT && Self::kind_of(change, slot) == Some(enemy::MANHANDLA);
        let predicted = if change.placed_bomb() {
            change.credit.bombs().flat_map(|p| &p.kills).filter(|&&slot| hand(slot)).count()
        } else {
            0
        };
        let unpredicted = change
            .observed
            .enemies_killed
            .iter()
            .filter(|&&slot| {
                hand(slot) && change.observed.blasted.contains(&slot) && change.enemies_hit.iter().any(|h| h.0 == slot)
            })
            .count();
        let hands = predicted + unpredicted;
        if hands != 0 {
            rewards.add(Outcome {
                name: REWARD_MANHANDLA_HAND,
                value: MANHANDLA_HAND_REWARD * hands as f64,
                count: hands as u32,
            });
        }
    }

    /// The look-ahead's settlement (2.0.3.0, the owner, Dec 4: "Look-ahead settled when the weapon ends"; Bombs68,
    /// `~/zelda/2.0.3.0-bomb-lookahead.md` §5 C and D). For each prediction the step settled (`Change::credit`,
    /// `zelda::ledger`: its weapon ended, the room was left, or it expired):
    ///
    /// - `penalty-unlanded-credit`: what its firing step was paid for what never landed ([`Price::take_back`]), every
    ///   weapon alike (the owner: "It's ok if a sword beam doesn't hit, or an arrow doesn't hit [...] Negate the
    ///   reward"); a boomerang stun that never happened is no longer the monster's paid stun (a real one pays later);
    /// - `penalty-bomb-spoiled`: a bomb whose own predicted hit didn't land on a target no other weapon killed first
    ///   ([`BOMB_SPOILED_PENALTY`]; "bombs missing when they should hit should be a penalty overall"); a quarter of the
    ///   wall's pay where the bomb opened the wall it lay at ([`WALL_BOMB_SPOILED_PENALTY`]: "not negative or 0").
    ///
    /// 2.0.6.0 (the owner, Dec 19: a spoiling swing is charged on the swing step itself; `docs/bomb-proximity.md` §8):
    /// a bomb a swing spoiled on this step (`Credit::spoiled`, judged by the look-ahead) is charged now, the same two
    /// terms: [`Price::of`] its charged targets less what earlier swing steps charged, and the penalty on its first
    /// charge (the wall's where it lay in reach of a shut wall). Its settlement then charges what it charges today
    /// less what was charged early: a charged target that lands after all is paid back (the penalty too if nothing is
    /// left spoiled); killed first after the charge, or cut short, the early charge stands and nothing comes back.
    ///
    /// Both sit outside the step's clamp (`rewards::is_unclamped`), so the take-back is exact on any step; one outcome
    /// a name a step, early charges and settlements summed.
    fn critique_settlement(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        let room = change.previous.full_location();
        let (mut taken, mut unlanded, mut spoil, mut spoiled) = (0.0, 0, 0.0, 0);
        let penalty = |wall: bool| if wall { WALL_BOMB_SPOILED_PENALTY } else { BOMB_SPOILED_PENALTY };
        for e in &change.credit.spoiled {
            let back = self.prices.get(&e.id).map_or(0.0, |price| price.of(&e.charged, &[]));
            let done = self.charged.entry(e.id).or_default();
            let (more, first) = (back - done.back, done.penalty == 0.0);
            done.back = back;
            if more != 0.0 {
                taken += more;
                unlanded += 1;
            }
            if first {
                done.penalty = penalty(e.wall);
                spoil += done.penalty;
                spoiled += 1;
            }
        }
        for s in &change.credit.settled {
            let price = self.prices.remove(&s.id).unwrap_or_default();
            let early = self.charged.remove(&s.id).unwrap_or_default();
            let back = price.take_back(s);
            if back > 0.0 {
                for &slot in &s.unlanded_stuns {
                    self.stunned_enemies.remove(&(room, slot));
                }
            }
            let today = if s.spoiled() { penalty(s.opened_wall) } else { 0.0 };
            let (more, pen) = if early.penalty == 0.0 {
                (back, today)
            } else if s.cut_short {
                ((back - early.back).max(0.0), 0.0)
            } else if s.charged.iter().all(|t| !s.unlanded.contains(t)) {
                // Every charged target landed after all: today's charge, less what came early.
                (back - early.back, today - early.penalty)
            } else {
                // A charged target never landed (or another weapon killed it first): the spoil stands.
                (back - early.back, if s.spoiled() { today - early.penalty } else { 0.0 })
            };
            if more != 0.0 {
                taken += more;
                unlanded += 1;
            }
            if pen != 0.0 {
                spoil += pen;
                spoiled += 1;
            }
        }
        if unlanded != 0 {
            rewards.add(Outcome { name: PENALTY_UNLANDED_CREDIT, value: -taken, count: unlanded });
        }
        if spoiled != 0 {
            rewards.add(Outcome { name: PENALTY_BOMB_SPOILED, value: -spoil, count: spoiled });
        }
    }

    /// `penalty-bomb-wasted` (2.0.4.0, W1, [`WASTED_BOMB_SCALE`]): a weapon bomb whose blast ended having hurt
    /// nothing (no monster lost HP or died to it, `zelda::change::Observed::blast_bombs`: a Darknut's parry is
    /// nothing) pays the price it was given when laid, on the step its blast ends, outside the step's clamp as the
    /// spoiled bomb is. Watched from the BOMB step on are Link's bombs laid while a monster a bomb hurts lives in the
    /// room (`zelda::efficacy::bomb_useful`, O4's test by monster type) whose look-ahead predicted no hit (a predicted
    /// hit that misses is already `penalty-bomb-spoiled`: one price per bomb that hurt nothing), and none of the bombs
    /// the route wants for something else: one in reach of a shut wall or rock wall (`zelda::bombs::wall_in_reach`,
    /// the route's wall bombs and 9:0x56's under the fight among them), a `bomb_weapon` room's (Manhandla) or one laid
    /// where a Dodongo lives (its smoke stuns him, a swallow eats it: neither costs HP; `critique_dodongo` prices
    /// those), the 10th damage-free kill's try. The price is a fraction of the bomb's worth to the route ahead, read
    /// when it is laid: the wall's pay while Link holds no more of his own than the route still needs
    /// (`Objective::bombs_ahead`), else 0 (no watch). A bomb still burning when Link leaves the room or dies costs
    /// nothing. In a `bomb_weapon` room a miss costs the task's `reward.weapon_bomb_miss` instead (0: nothing),
    /// whatever the route needs and whoever's bomb it was: Manhandla's misses are where most granted bombs go.
    fn critique_wasted_bomb(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        let (prev, curr) = (&change.previous, &change.state);
        if change.entered_room() || prev.full_location() != curr.full_location() || curr.game_over() {
            self.bomb_watch = [None; 2];
            return;
        }
        const FIRST: u8 = zelda::ledger::BOMB_1;
        let hurt = |slot: u8| change.observed.blast_bombs & zelda::ledger::weapon_bit(slot) != 0;
        let (mut wasted, mut price) = (0u32, 0.0);
        for (slot, watch) in (FIRST..).zip(self.bomb_watch.iter_mut()) {
            let Some(cost) = *watch else { continue };
            if hurt(slot) {
                *watch = None;
            } else if !zelda::bombs::bomb_unspent(curr, slot)
                || zelda::bombs::new_bomb_slots(prev, curr).any(|(s, _)| s == slot)
            {
                wasted += 1;
                price += cost;
                *watch = None;
            }
        }
        let o = c.prev_objective;
        let worth = if c.map.bomb_weapon(prev.full_location()) {
            self.weapon_bomb_miss
        } else if o.own_bombs <= o.bombs_ahead {
            WASTED_BOMB_SCALE * REWARD_LARGE
        } else {
            0.0
        };
        let dodongo = |e: &zelda::game::Enemy| matches!(e.id, enemy::DODONGO | enemy::DODONGO2);
        if worth > 0.0
            && change.placed_bomb()
            && change.credit.bombs().all(|p| p.credited.is_empty())
            && !prev.enemies.iter().any(dodongo)
            && !prev.next_kill_arms_drop()
            && zelda::efficacy::bomb_useful(prev)
        {
            for (slot, at) in zelda::bombs::new_bomb_slots(prev, curr) {
                if zelda::bombs::wall_in_reach(prev, at).is_some() || hurt(slot) {
                    continue;
                }
                if zelda::bombs::bomb_unspent(curr, slot) {
                    self.bomb_watch[usize::from(slot - FIRST)] = Some(worth);
                } else {
                    wasted += 1;
                    price += worth;
                }
            }
        }
        if wasted != 0 {
            rewards.add(Outcome { name: PENALTY_BOMB_WASTED, value: -price, count: wasted });
        }
    }

    /// `penalty-key-wasted` (2.0.4.0, KeyWaste; `reward.key_waste`, 0 off): `key_waste` per key the step spends on a
    /// locked door that is not the route's way out of the room, outside the step's clamp. The game spends a key on
    /// the frame Link's push opens a locked door (asm:Door_TouchKey: `InvKeys` down by one and the door's opening
    /// command started together), so a key is spent on a door when Link's keys fell in a step inside one dungeon room
    /// and that door went from shut ([`zelda::cheats::door_still_locked`]) to opening or open. The route's way out is
    /// the door to one of the step's objective's `next_rooms` (an off-route objective's re-planned exit too) or the
    /// route step's own exit (`Objective::route_exit`: a FIGHT's or a TREASURE's `next_rooms` are empty, and the
    /// route's door opened mid-fight is still its door). Judged by the objective the step began with: in a room the
    /// route passes twice the pass Link plays decides, so a door only a later pass leaves by is charged (its key is
    /// spent out of the route's order; 1:0x73's N door on the pass out S, `keep_out` there, is the one the door trick
    /// opens for free). Never charged: a door already open (Link passes it without a key; the door trick's door, drawn
    /// open and saved on the way back in, `docs/routes/phase9-walks.md` §1.1), the keyless pass (a door command
    /// already running lets Link through it shut, nothing spent), the magic key (it opens every locked door and spends
    /// none), a key leaving the count any other way (no door opened with it), and a step that changes room.
    fn critique_wasted_key(&self, c: &Critique, rewards: &mut StepRewards) {
        if self.key_waste == 0.0 {
            return;
        }
        let (prev, curr) = (&c.change.previous, &c.change.state);
        let room = prev.full_location();
        let spent = prev.keys() - curr.keys();
        if spent <= 0 || room.level == 0 || room.in_cave || curr.full_location() != room {
            return;
        }
        use zelda::cheats::door_still_locked;
        let o = c.prev_objective;
        let exit = c.map.get(room);
        let routes = |d: Direction| {
            o.route_exit == Some(d)
                || exit.and_then(|r| r.exits.get(d.name())).is_some_and(|e| o.next_rooms.contains(&e.destination))
        };
        let wasted = Direction::CARDINALS
            .into_iter()
            .filter(|&d| door_still_locked(prev, d) && !door_still_locked(curr, d) && !routes(d))
            .count()
            .min(spent as usize) as u32;
        if wasted != 0 {
            rewards.add(Outcome { name: PENALTY_KEY_WASTED, value: -self.key_waste * f64::from(wasted), count: wasted });
        }
    }

    /// Dodongo (round 12): only the sword hurts him, and only while a bomb's smoke has him stunned (ObjState 2);
    /// a bomb he swallows instead (ObjState 1) wastes a bomb and the turn. Rewards the stun, penalises the
    /// swallow ([`BossTransitions`]); the kill itself is `reward-boss-hit` and the heart container ends the episode.
    fn critique_dodongo(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let t = BossTransitions::of(c.change);
        if t.stuns > 0 {
            rewards.add(Outcome::reward("reward-boss-stunned", REWARD_LARGE));
        }
        if t.eats > 0 && self.boss_ate_bomb_penalty > 0.0 {
            rewards.add(Outcome::penalty("penalty-boss-ate-bomb", -self.boss_ate_bomb_penalty));
        }
    }

    /// Digdogger (round 24): the recorder played where a big Digdogger hasn't heard it (asm:FluteUsedState $51B
    /// rising from 0; the action mask offers RECORDER only there, `zelda::actions::recorder_wanted`) starts his split
    /// into the small one, the only form a weapon hurts. Pays `reward-recorder-split` once per room per episode; the
    /// small one's hits are boss hits (`enemy::BOSS_KINDS`), and the recorder is never an attack miss.
    fn critique_recorder(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        let (prev, curr) = (&change.previous, &change.state);
        let location = curr.full_location();
        if change.action.kind == ActionKind::Recorder
            && location == prev.full_location()
            && prev.peek(FLUTE_USED_STATE) == 0
            && curr.peek(FLUTE_USED_STATE) != 0
            && prev.enemies.iter().any(|e| e.is_big_digdogger())
            && self.puzzles_rewarded.insert((location, "recorder-split".to_owned()))
        {
            rewards.add(Outcome::reward("reward-recorder-split", REWARD_LARGE));
        }
    }

    /// A correct exit pays `reward-new-location` the first time into a room, else `reward-revisit-location`; a wrong
    /// one `penalty-wrong-location` (but a neutral retreat). A maze loop is a room transition (round 24): a correct
    /// one (`MazeLoop::correct`) pays as a new room once per step of the sequence, a wrong one as a wrong exit.
    fn critique_location_change(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        if let Some(l) = change.maze_loop() {
            if !l.correct(&c.prev_objective.next_rooms) {
                rewards.add(Outcome::penalty("penalty-wrong-location", -REWARD_SMALL));
            } else if self.correct_loops.insert((l.room, l.step)) {
                rewards.add(Outcome::reward("reward-new-location", REWARD_MAXIMUM));
            } else {
                rewards.add(Outcome::reward("reward-revisit-location", REWARD_TINY));
            }
            return;
        }
        let (prev, curr) = (
            change.previous.full_location(),
            change.state.full_location(),
        );
        if prev == curr || change.gained_triforce() {
            return;
        }
        // Leaving wanted drops behind (round 25: Manhandla's bombs): those not about to expire (16+ lifetime ticks,
        // about 32 frames). A task with `drops_left_price` prices the bombs by that rule, and hearts and fairies here.
        let bombs_apart = self.drops_left_price > 0.0;
        if self.left_drop_penalty > 0.0 {
            let left = change
                .previous
                .items
                .iter()
                .filter(|it| {
                    it.timer >= 16
                        && !(bombs_apart && it.id == zelda::enums::item::BOMBS)
                        && crate::objective::wanted_drop(&change.previous, c.prev_objective.own_bombs, it.id)
                })
                .count();
            if left > 0 {
                rewards.add(Outcome::penalty("penalty-left-drop", -self.left_drop_penalty * left as f64));
            }
        }
        if let Some(packs) = self.left_packs.as_ref().filter(|_| bombs_apart) {
            let left = packs.priced();
            if left > 0 {
                let price = self.drops_left_price * left as f64;
                rewards.add(Outcome { name: PENALTY_LEFT_BOMBS, value: -price, count: left as u32 });
            }
        }
        // Round 43: leaving a carrier alive where the step's carriers come first pays no exit (`carrier-left`), nor
        // leaving wanted bombs lying where the task ends that (`drops-left`).
        let left_behind = self.drops_left_ends && self.leaves_bombs(c);
        if exit_taken_is_correct(c.map, change, c.prev_objective, curr)
            && !c.prev_objective.carriers_first()
            && !left_behind
        {
            if self.correct_locations.contains(&curr) {
                rewards.add(Outcome::reward("reward-revisit-location", REWARD_TINY));
            } else {
                rewards.add(Outcome::reward("reward-new-location", REWARD_MAXIMUM));
                self.correct_locations.insert(curr);
            }
        } else if !(self.neutral_retreat && c.prev_objective.retreats.contains(&curr)) {
            rewards.add(Outcome::penalty("penalty-wrong-location", -REWARD_SMALL));
        }
    }

    /// Room stall penalty plus PBRS, a true potential (2.0.3.0, fix 7; the owner, Dec 4: "a true potential
    /// (balanced), everywhere"): Φ(s) = −d(s) / [`PBRS_SCALE`], `d` Link's distance on the state's *own* wavefront
    /// ([`potential`]), and F = γ^(frames / 8) · Φ(s') − Φ(s) on every step inside a room, whatever the action and
    /// whether Link was hurt ([`pbrs_term`]). So a target that moves charges or pays Link (a Goriya shoved off him, a
    /// monster walking up), a knockback costs what walking back pays, and the discounted sum over a room telescopes to
    /// γ^T Φ(end) − Φ(start): walking back and forth nets exactly zero. Until 2.0.2.0 both ends were read on the
    /// previous state's wavefront and steps with damage paid nothing, so closing on a monster after each shove paid
    /// again (7x1b: +2.8 a visit in the fight against +1.3 for every sword hit, `~/zelda/2.0.2.0-deaths-investigation.md`
    /// §7x1b). A step that enters a room pays none (the potential starts again in the new room, as a training episode
    /// ends there). A state with no potential of its own (Link off the wavefront: no target, as with the sword cursed
    /// in a fight or every target gone; or none he can walk to from his tile; or the game over) reads as
    /// the room's last defined potential, held ([`GameplayCritic::held_potential`]; 2.0.6.0, PbrsFix): a step that
    /// ends in one pays the standing share (γ^(frames / 8) − 1) · Φ(held), what a WAIT on a defined potential pays, and
    /// the step where the potential is defined again pays γ^(frames / 8) · Φ(now) − Φ(held). So the potential is one
    /// of the env's state on every step, the discounted sum telescopes exactly through any gap, and no term is larger
    /// than a potential (the room's longest way / [`PBRS_SCALE`]): a retreat made while the targets were gone is
    /// charged when they return (FableReward82 P1, the Bubble's curse; any net approach is paid then too), and leaving
    /// and re-entering a no-target state is worth what standing still is. From 2.0.3.0 to 2.0.5.x the gap's steps
    /// paid nothing and the next defined step paid γ^(frames / 8) · Φ(now) − γ^(−gap / 8) · Φ(last defined): the same
    /// present value, as one payment that grew without bound with the gap (7x0d, 16,622 frames at the W wall without
    /// a potential: +293,031,584 on one step, RewardHunt, Dec 22). Before the room's first defined
    /// potential nothing is paid. The terms sit outside the step's ±1 clamp and the lost-health halving
    /// ([`crate::rewards::StepRewards::value`]).
    fn critique_movement(&mut self, c: &Critique, rewards: &mut StepRewards) {
        let change = c.change;
        let (prev, curr) = (&change.previous, &change.state);
        if change.entered_room() {
            self.room_steps = 0;
            self.held_potential = None;
            return;
        }
        if change.health_lost != 0.0 {
            self.room_steps = 0;
        } else {
            // A kill counts even when the game's RoomKills ($34F) doesn't (a Vire's Red Keese, Gleeok's heads).
            if !change.items_gained.is_empty()
                || curr.room_kills() > prev.room_kills()
                || !change.observed.enemies_killed.is_empty()
            {
                self.room_steps = 0;
            }
            self.room_steps += 1;
            if self.room_steps > ROOM_STEP_GRACE {
                let excess = (self.room_steps - ROOM_STEP_GRACE) as f64;
                let t = (excess / ROOM_STEP_RAMP).min(1.0);
                let penalty =
                    -(ROOM_STEP_PENALTY_MIN + t * (ROOM_STEP_PENALTY_MAX - ROOM_STEP_PENALTY_MIN));
                rewards.add(Outcome::penalty("penalty-room-stalling", penalty));
            }
        }
        if !self.pbrs {
            return;
        }
        let then = potential(prev, c.prev_wavefront).or(self.held_potential);
        let now = potential(curr, c.wavefront).or(then);
        self.held_potential = now;
        let (Some(old), Some(new)) = (then, now) else {
            return;
        };
        let shaped = pbrs_term(old, new, change.frames);
        if shaped > 0.0 {
            rewards.add(Outcome::reward("reward-pbrs-movement", shaped));
        } else if shaped < 0.0 {
            rewards.add(Outcome::penalty("penalty-pbrs-movement", shaped));
        }
    }
}

/// The potential of `state` on its own PBRS wavefront `wavefront`: −(Link's distance to the targets) /
/// [`PBRS_SCALE`]; None without a wavefront or where Link's tile is off it (no target, or none reachable).
pub fn potential(state: &GameView, wavefront: Option<&Wavefront>) -> Option<f64> {
    let distance = wavefront?.get(state.path_tile())?;
    Some(-f64::from(distance) / PBRS_SCALE)
}

/// The PBRS term of a step of `frames` (the frames the trainer discounts: the item sub-screen's left out, as
/// `Change::frames`) inside one room, from the potential `old` to the potential `new`, each the state's own or the
/// one held for it ([`GameplayCritic::critique_movement`]): γ^(frames / 8) · new − old ([`PBRS_GAMMA`],
/// [`potential`]). Both are at most 0, so the term lies in [new, −old].
pub fn pbrs_term(old: f64, new: f64, frames: u32) -> f64 {
    PBRS_GAMMA.powf(f64::from(frames) / PBRS_FRAMES_PER_DISCOUNT) * new - old
}

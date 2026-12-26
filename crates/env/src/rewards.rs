//! Named reward/penalty outcomes, per-step clamping, terminal rewards and the scoring of one step.

use crate::config::{ClumpSpotConfig, SpecialistConfig};
use crate::critic::{Critique, GameplayCritic, Price};
use crate::end_conditions::{
    DEATH, DROPS_LEFT, EXIT_CORRECT, EndConditions, MAX_STEPS, NO_DAMAGE, NO_ROOM_PROGRESS, StepView,
    WHIRLWIND_MISSED, classify_ending,
};
use crate::error::EnvError;
use crate::heart_value::HeartContext;
use zelda::game::GameView;
use zelda::change::{Change, CreditEntry};
use zelda::clump;

pub const REWARD_MINIMUM: f64 = 0.01;
pub const REWARD_TINY: f64 = 0.05;
pub const REWARD_SMALL: f64 = 0.25;
pub const REWARD_MEDIUM: f64 = 0.5;
pub const REWARD_LARGE: f64 = 0.75;
pub const REWARD_MAXIMUM: f64 = 1.0;
pub const TERMINAL_REWARD_MIN: f64 = -20.0;
pub const TERMINAL_FAILURE_PENALTY_VALUE: f64 = 20.0;
pub const TERMINAL_SUCCESS_REWARD_VALUE: f64 = 20.0;

pub const SUCCESS: &str = "success";
pub const HARD_FAILURE: &str = "hard-failure";
pub const SOFT_FAILURE: &str = "soft-failure";
/// Neither success nor failure: no terminal reward or penalty (`retreat`).
pub const NEUTRAL: &str = "neutral";
/// Terminal outcome classes (deny-by-default classification, `end_conditions::classify_ending`).
pub const OUTCOMES: [&str; 4] = [SUCCESS, HARD_FAILURE, SOFT_FAILURE, NEUTRAL];

pub const REWARD_TERMINAL_SUCCESS: &str = "reward-terminal-success";
pub const PENALTY_TERMINAL_FAILURE: &str = "penalty-terminal-failure";
/// The hearts priced by `reward.heart_value` (`env::heart_value`): outside the step's ±`REWARD_MAXIMUM` clamp.
pub const REWARD_HEART_VALUE: &str = "reward-heart-value";
pub const PENALTY_HEART_VALUE: &str = "penalty-heart-value";
/// 2.0.4.0 (TrapRoom, Dec 9): a failure ending other than death, in a task that prices hearts, costs the hearts the
/// killing blow would ([`add_quit_heart_value`]): giving up costs what dying trying does.
pub const PENALTY_HEART_VALUE_QUIT: &str = "penalty-heart-value-quit";
/// 2.0.3.0 (the owner, Dec 4, "Look-ahead settled when the weapon ends"; `crate::critic::GameplayCritic`): what a
/// weapon's firing step was paid for a predicted hit that never landed, taken back when the weapon ends; a bomb whose
/// own predicted hit didn't land pays `penalty-bomb-spoiled` on top; a Manhandla bomb pays by the hands it kills.
pub const PENALTY_UNLANDED_CREDIT: &str = "penalty-unlanded-credit";
pub const PENALTY_BOMB_SPOILED: &str = "penalty-bomb-spoiled";
pub const REWARD_MANHANDLA_HAND: &str = "reward-manhandla-hand";
/// 2.0.4.0, W1 (`crate::critic::WASTED_BOMB_SCALE`): a weapon bomb whose blast hurt nothing, priced by what a bomb is
/// worth to the route ahead.
pub const PENALTY_BOMB_WASTED: &str = "penalty-bomb-wasted";
/// `drops_left_price`: outside the step's clamp, where the exit's own +1 would swallow a third of it.
pub const PENALTY_LEFT_BOMBS: &str = "penalty-left-bombs";
/// 2.0.4.0 (KeyWaste, `reward.key_waste`): a key spent on a locked door that is not the route's way out of the room.
pub const PENALTY_KEY_WASTED: &str = "penalty-key-wasted";
/// The split swing's pay (action schema 5, docs/split-swing-design.md 2.5; `reward.split_one_side` and
/// `reward.split_both`, `crate::critic::SPLIT_ONE_SIDE`): its first side hit inside the step's clamp, the rest of a
/// both-sides split beside it outside the clamp (a both-sides split must pay more than one side, where a plain step
/// with a far kill already reaches the clamp).
pub const REWARD_SPLIT_SWING_HIT: &str = "reward-split-swing-hit";
pub const REWARD_SPLIT_SWING_SECOND: &str = "reward-split-swing-second";
/// A swing by its damage (`reward.swing_damage`, [`crate::swing_pay`]), and what its shot and fire did beyond what the
/// firing step was paid, or fell short of it, once they are over.
pub const REWARD_SWING_DAMAGE: &str = "reward-swing-damage";
pub const PENALTY_SWING_DAMAGE: &str = "penalty-swing-damage";
pub const REWARD_SWING_SETTLED: &str = "reward-swing-settled";
pub const PENALTY_SWING_SETTLED: &str = "penalty-swing-settled";

/// The step bound (2.0.6.0, PbrsFix): no real step is paid this much, reward or penalty, so one that is holds a
/// term gone wrong, and [`StepRewards::value`] refuses it in debug builds and in the Rust suite (`debug_assert!`:
/// Cargo.toml turns debug assertions on for this crate in `release-tests`; the release module trains without the
/// check, and the trainer charts each iteration's largest absolute step reward instead, `charts/reward_abs_max`).
/// The largest of the 93,699 steps of twenty of 2.0.5.0's whole games is 21.3 (a failure ending's −20 with its
/// quit price and a walking term), and the largest payment of every term there, all in one step, would be 45
/// (RewardHunt's tables, Dec 22: `~/zelda/research/reward-hunt/tables/terms.md`). The walking term that set this
/// off paid +293,031,584 on one step and trained three generations of the 7x0d teacher unseen
/// (`crate::critic::GameplayCritic::critique_movement`).
pub const STEP_REWARD_BOUND: f64 = 100.0;

/// The terms added after the step's ±`REWARD_MAXIMUM` clamp ([`StepRewards::value`]): the hearts priced by
/// `reward.heart_value`; the walking reward, a true potential since 2.0.3.0 (clamped, its discounted sum would not
/// telescope); the look-ahead's take-back and the spoiled and wasted bombs' penalties (a take-back cut short by the
/// clamp on a step with other penalties would not be exact); a wasted key's (its price whole whatever else the step
/// pays); Manhandla's hands (four hands must pay more than one: the clamp paid one like four,
/// `~/zelda/2.0.2.0-deaths-investigation.md` §3x4d); a split swing's second side (taken back whole with the predicted
/// shot hit that made it: [`price_predictions`]); a swing's damage and its settlement (more damage must pay more, in a
/// boss's room and on a step with other terms too).
pub fn is_unclamped(name: &str) -> bool {
    matches!(
        name,
        REWARD_HEART_VALUE
            | PENALTY_HEART_VALUE
            | PENALTY_HEART_VALUE_QUIT
            | PENALTY_UNLANDED_CREDIT
            | PENALTY_BOMB_SPOILED
            | PENALTY_BOMB_WASTED
            | PENALTY_LEFT_BOMBS
            | PENALTY_KEY_WASTED
            | REWARD_MANHANDLA_HAND
            | REWARD_SPLIT_SWING_SECOND
            | REWARD_SWING_DAMAGE
            | PENALTY_SWING_DAMAGE
            | REWARD_SWING_SETTLED
            | PENALTY_SWING_SETTLED
            | "reward-pbrs-movement"
            | "penalty-pbrs-movement"
    )
}

/// Every reward and penalty term name the critic and terminal rewards can produce, rewards first (metrics).
pub const REWARD_TERMS: [&str; 87] = [
    "reward-gained-sword",
    "reward-gained-arrows",
    "reward-gained-bow",
    "reward-gained-candle",
    "reward-gained-whistle",
    "reward-gained-food",
    "reward-gained-potion",
    "reward-gained-magic_rod",
    "reward-gained-raft",
    "reward-gained-book",
    "reward-gained-ring",
    "reward-gained-ladder",
    "reward-gained-magic_key",
    "reward-gained-power_bracelet",
    "reward-gained-letter",
    "reward-gained-boomerang",
    "reward-gained-compass",
    "reward-gained-map",
    "reward-gained-rupees",
    "reward-gained-heart-container",
    "reward-gained-triforce",
    "reward-gained-bombs",
    "reward-gained-keys",
    "reward-gained-health",
    "reward-gained-fairy",
    "reward-boss-hit",
    "reward-boss-stunned",
    "reward-recorder-split",
    "reward-beam-hit",
    "reward-beam-distance",
    "reward-beam-kill",
    "reward-beam-timed",
    "reward-hit",
    REWARD_SPLIT_SWING_HIT,
    REWARD_SPLIT_SWING_SECOND,
    "reward-split-child",
    "reward-orbiter-hit",
    "reward-boomerang-stun",
    "reward-bomb-hit",
    REWARD_MANHANDLA_HAND,
    "reward-armed-bomb-drop",
    "reward-opened-locked-door",
    "reward-opened-bomb-wall",
    "reward-pushed-block",
    "reward-new-location",
    "reward-revisit-location",
    "reward-moved-off-wallmaster",
    "reward-block-projectile",
    "reward-pbrs-movement",
    REWARD_HEART_VALUE,
    REWARD_TERMINAL_SUCCESS,
    "penalty-attack-miss",
    "penalty-attack-cave",
    "penalty-bomb-used",
    PENALTY_UNLANDED_CREDIT,
    PENALTY_BOMB_SPOILED,
    PENALTY_BOMB_WASTED,
    PENALTY_KEY_WASTED,
    "penalty-refused-treasure",
    "penalty-boss-ate-bomb",
    "penalty-wrong-location",
    "penalty-left-drop",
    "penalty-fighting-wallmaster",
    "penalty-moved-onto-wallmaster",
    "penalty-quiet-enemies",
    "penalty-lost-health",
    "penalty-lost-beams",
    "penalty-beam-unfired",
    "penalty-sword-blocked",
    "penalty-aimless",
    "penalty-room-stalling",
    "penalty-pbrs-movement",
    PENALTY_HEART_VALUE,
    "penalty-frames",
    PENALTY_TERMINAL_FAILURE,
    "penalty-chase",
    "penalty-exposed-attack",
    "reward-clump-spot",
    "reward-clump-kill",
    "penalty-clump-spot",
    "reward-wall-bomb-kill",
    PENALTY_HEART_VALUE_QUIT,
    REWARD_SWING_DAMAGE,
    PENALTY_SWING_DAMAGE,
    REWARD_SWING_SETTLED,
    PENALTY_SWING_SETTLED,
    PENALTY_LEFT_BOMBS,
];

/// A named reward (value >= 0, name `reward*`) or penalty (value <= 0, name `penalty*`).
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub name: &'static str,
    pub value: f64,
    pub count: u32,
}

impl Outcome {
    pub fn reward(name: &'static str, value: f64) -> Outcome {
        debug_assert!(value >= 0.0 && name.starts_with("reward"), "{name} {value}");
        Outcome {
            name,
            value,
            count: 1,
        }
    }

    pub fn penalty(name: &'static str, value: f64) -> Outcome {
        debug_assert!(
            value <= 0.0 && name.starts_with("penalty"),
            "{name} {value}"
        );
        Outcome {
            name,
            value,
            count: 1,
        }
    }

    pub fn is_reward(&self) -> bool {
        self.name.starts_with("reward")
    }
}

/// A single step's rewards, in insertion order (`StepRewards`).
#[derive(Clone, Debug, Default)]
pub struct StepRewards {
    outcomes: Vec<Outcome>,
    /// End-condition name on the last step.
    pub ending: Option<String>,
    /// SUCCESS / HARD_FAILURE / SOFT_FAILURE / NEUTRAL on the last step.
    pub outcome: Option<&'static str>,
}

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    v.min(hi).max(lo)
}

impl StepRewards {
    pub fn iter(&self) -> impl Iterator<Item = &Outcome> {
        self.outcomes.iter()
    }

    pub fn len(&self) -> usize {
        self.outcomes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.outcomes.is_empty()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.outcomes.iter().any(|o| o.name == name)
    }

    pub fn get(&self, name: &str) -> Option<&Outcome> {
        self.outcomes.iter().find(|o| o.name == name)
    }

    /// (name, value) for every outcome this step (`to_dict`).
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, f64)> + '_ {
        self.outcomes.iter().map(|o| (o.name, o.value))
    }

    /// The total, clamped to ±REWARD_MAXIMUM except for terminal rewards (Python `sum` order); the unclamped terms
    /// ([`is_unclamped`]) are added after the clamp. A total beyond [`STEP_REWARD_BOUND`] (or no number) is refused
    /// where debug assertions are on.
    pub fn value(&self) -> f64 {
        let unclamped: Option<f64> = self
            .outcomes
            .iter()
            .filter(|o| is_unclamped(o.name))
            .map(|o| o.value)
            .reduce(|a, b| a + b);
        let total = self
            .outcomes
            .iter()
            .filter(|o| !is_unclamped(o.name))
            .fold(0.0, |acc, o| o.value + acc);
        let clamped = if self.outcome == Some(SUCCESS) && self.contains(REWARD_TERMINAL_SUCCESS) {
            clamp(total, -REWARD_MAXIMUM, TERMINAL_SUCCESS_REWARD_VALUE)
        } else if matches!(self.outcome, Some(HARD_FAILURE | SOFT_FAILURE))
            && self.contains(PENALTY_TERMINAL_FAILURE)
        {
            clamp(total, TERMINAL_REWARD_MIN, REWARD_MAXIMUM)
        } else {
            clamp(total, -REWARD_MAXIMUM, REWARD_MAXIMUM)
        };
        let value = match unclamped {
            Some(unclamped) => clamped + unclamped,
            None => clamped,
        };
        debug_assert!(
            value.abs() <= STEP_REWARD_BOUND,
            "a step reward of {value} is beyond the step bound of {STEP_REWARD_BOUND}: {:?}",
            self.outcomes
        );
        value
    }

    /// Adds an outcome; panics on a duplicate name (a critic bug).
    pub fn add(&mut self, outcome: Outcome) {
        assert!(
            !self.contains(outcome.name),
            "Duplicate outcome: {}",
            outcome.name
        );
        self.outcomes.push(outcome);
    }

    /// Adds `outcome` with its value scaled and clamped to ±REWARD_MAXIMUM (count resets to 1).
    pub fn add_scaled(&mut self, outcome: Outcome, scale: f64) {
        let value = clamp(outcome.value * scale, -REWARD_MAXIMUM, REWARD_MAXIMUM);
        self.add(Outcome {
            name: outcome.name,
            value,
            count: 1,
        });
    }

    /// Drops every reward (penalties stay).
    pub fn remove_rewards(&mut self) {
        self.outcomes.retain(|o| !o.is_reward());
    }

    /// Multiplies every outcome (rewards and penalties) by `factor` (`reward.shaping_scale`, outcome fine-tuning).
    pub fn scale_all(&mut self, factor: f64) {
        for o in &mut self.outcomes {
            o.value *= factor;
        }
    }

    /// Scales positive rewards by `factor` except those whose names start with an exempt prefix.
    pub fn scale_rewards(&mut self, factor: f64, exempt_prefixes: &[&str]) {
        for o in &mut self.outcomes {
            if o.is_reward() && !exempt_prefixes.iter().any(|p| o.name.starts_with(p)) {
                o.value *= factor;
            }
        }
    }
}

/// Success pays +20 × ((1 − w) + w × hp/max_hp), w = `reward.exit_health_weight` (default 0.5): health is handed to
/// the next specialist.
pub fn success_reward_value(health: f64, max_health: f64, exit_health_weight: f64) -> f64 {
    let frac = if max_health > 0.0 {
        (health / max_health).clamp(0.0, 1.0)
    } else {
        0.0
    };
    TERMINAL_SUCCESS_REWARD_VALUE * ((1.0 - exit_health_weight) + exit_health_weight * frac)
}

/// Records the ending/outcome and adds the terminal reward: success + health-scaled reward
/// (`success_reward_value`); hard failure drops the step's rewards (penalties kept) and adds −20; soft failure adds
/// −20; neutral and truncation add nothing.
pub fn apply_terminal_rewards(
    rewards: &mut StepRewards,
    ending: &str,
    outcome: &'static str,
    terminated: bool,
    health: f64,
    max_health: f64,
    exit_health_weight: f64,
) {
    assert!(OUTCOMES.contains(&outcome), "Unknown outcome {outcome:?}");
    rewards.ending = Some(ending.to_owned());
    rewards.outcome = Some(outcome);
    if !terminated {
        return;
    }
    if outcome == SUCCESS {
        rewards.add(Outcome::reward(
            REWARD_TERMINAL_SUCCESS,
            success_reward_value(health, max_health, exit_health_weight),
        ));
    } else if outcome != NEUTRAL {
        if outcome == HARD_FAILURE {
            rewards.remove_rewards();
        }
        rewards.add(Outcome::penalty(
            PENALTY_TERMINAL_FAILURE,
            -TERMINAL_FAILURE_PENALTY_VALUE,
        ));
    }
}

/// What one step of a specialist's episode earned and whether it ended the episode.
#[derive(Clone, Debug)]
pub struct Scored {
    pub rewards: StepRewards,
    /// The end condition that fired (`end_conditions`), or `max-steps`.
    pub ending: Option<String>,
    /// The ending's class ([`OUTCOMES`]).
    pub outcome: Option<&'static str>,
    pub terminated: bool,
    pub truncated: bool,
}

/// Scores one step of `config`'s specialist: the critic's terms and the heart-value terms (scaled by `scale`, the
/// shaping scale), the frame penalty, the end conditions (a `no-room-progress`, `no-damage` or `max-steps` ending
/// truncates) and the terminal reward, with a terminated failure other than a death's heart price
/// (`penalty-heart-value-quit`, [`add_quit_heart_value`]).  `c.quiet_steps` is the linger tail after the step;
/// `steps` the actions of the episode including this one; `state` the state the step ended in; `heart` where on the
/// route the step was played, for `reward.heart_value`.  Training (`SpecialistEnv`) and a chain's reward recording
/// (`RewardTrack`) both score with this.
#[allow(clippy::too_many_arguments)]
pub fn score_step(
    config: &SpecialistConfig,
    critic: &mut GameplayCritic,
    end_conditions: &mut EndConditions,
    c: &Critique,
    scale: f64,
    steps: u64,
    state: &GameView,
    heart: &HeartContext,
) -> Result<Scored, EnvError> {
    let mut rewards = StepRewards::default();
    if let Some(id) = critic.unpriced(c.change) {
        return Err(EnvError::State(format!("look-ahead prediction {id} settled without a price (price_predictions)")));
    }
    if critic.swing.is_some() && c.change.count.is_none() {
        return Err(EnvError::State("reward.swing_damage needs a session that counts by damage".into()));
    }
    critic.critique(c, &mut rewards);
    add_heart_value(config, c, heart, &mut rewards);
    if scale != 1.0 {
        rewards.scale_all(scale);
    }
    if config.reward.frame_penalty > 0.0 {
        rewards.add(Outcome::penalty(
            "penalty-frames",
            -config.reward.frame_penalty * c.change.frames as f64,
        ));
    }
    let mut ending = end_conditions.check(&StepView {
        change: c.change,
        prev_objective: c.prev_objective,
        map: c.map,
        linger_tail_steps: c.quiet_steps,
    });
    // Round 43 (`endings: {drops-left: ...}`, Manhandla and Dodongo): a correct exit that leaves wanted bombs lying
    // (with `drops_left_narrow`, only packs he could walk to and take whole).
    if ending.as_deref() == Some(EXIT_CORRECT)
        && config.endings.contains_key(DROPS_LEFT)
        && drops_left(c, config.narrow_bag())
    {
        ending = Some(DROPS_LEFT.to_owned());
    }
    // 2.0.5.1 (`endings: {whirlwind-missed: ...}`, ow-zora's dock warps): the step's whirlwind went by without Link.
    // A truncation on the same step gives way (the warp is lost for the visit: nothing to bootstrap toward); a death
    // or a room change stays what it is, and so does `stuck` (the 50th unmoved decision is the miss's step only if
    // Link stood through 49 before it: a hard failure either way).
    if matches!(ending.as_deref(), None | Some(NO_ROOM_PROGRESS | NO_DAMAGE))
        && config.endings.contains_key(WHIRLWIND_MISSED)
        && whirlwind_missed(c)
    {
        ending = Some(WHIRLWIND_MISSED.to_owned());
    }
    // A truncation the config's `endings` names (as a failure only: `SpecialistConfig::validated`) ends the episode
    // as that failure: terminated, with the terminal penalty and no bootstrap.
    let overridden = |e: &str| config.endings.contains_key(e);
    let mut truncated =
        matches!(ending.as_deref(), Some(e @ (NO_ROOM_PROGRESS | NO_DAMAGE)) if !overridden(e));
    if ending.is_none() && steps >= config.max_steps as u64 {
        ending = Some(MAX_STEPS.to_owned());
        truncated = !overridden(MAX_STEPS);
    }
    let terminated = ending.is_some() && !truncated;
    let mut outcome = None;
    if let Some(ending) = &ending {
        let class = classify_ending(ending, &config.success, &config.endings)?;
        // `reward.heart_value.exit`: the health part is V(next step, hearts) / V(next step, max) (as hp 1 of max 1).
        let exit = config.reward.heart_value.exit.then(|| heart.exit_fraction(state.health())).flatten();
        let (health, max_health) = exit.map_or((state.health(), state.max_health() as f64), |f| (f, 1.0));
        apply_terminal_rewards(
            &mut rewards,
            ending,
            class,
            terminated,
            health,
            max_health,
            config.reward.exit_health_weight,
        );
        if terminated && matches!(class, HARD_FAILURE | SOFT_FAILURE) {
            add_quit_heart_value(config, ending, state.health(), heart, scale, &mut rewards);
        }
        outcome = Some(class);
    }
    Ok(Scored {
        rewards,
        ending,
        outcome,
        terminated,
        truncated,
    })
}

/// 2.0.4.0 (TrapRoom, Dec 9; the lead's fix 1): a task that prices hearts (`reward.heart_value.potential`) charges a
/// failure ending other than a death the heart term the killing blow from Link's hearts at the end would: `potential`
/// × (V(step, 0) − V(step, hearts)), at most `cap` in size, scaled by the shaping scale as the blow's term is, once,
/// on the ending step, as `penalty-heart-value-quit`. Without it the refit table made a death (the capped blow + the
/// terminal 20, about 40) twice a wrong exit or a stall (the terminal 20 alone), and the rooms teacher learned to
/// stand in 4:0x02's doorway until `stuck` and to walk back out of 3:0x4c (docs/retrospectives/2.0.4.md). A
/// truncation (bootstrapped, not terminated) is no ending and pays nothing; a death (or any ending Link reaches with
/// no hearts) already paid the blow.
fn add_quit_heart_value(
    config: &SpecialistConfig,
    ending: &str,
    hearts: f64,
    heart: &HeartContext,
    scale: f64,
    rewards: &mut StepRewards,
) {
    let hv = &config.reward.heart_value;
    if hv.potential <= 0.0 || ending == DEATH || hearts <= 0.0 {
        return;
    }
    let Some(delta) = heart.change(hearts, 0.0) else {
        return;
    };
    let term = hv.potential * delta * scale;
    let term = if hv.cap > 0.0 { term.max(-hv.cap * scale) } else { term };
    if term < 0.0 {
        rewards.add(Outcome::penalty(PENALTY_HEART_VALUE_QUIT, term));
    }
}

/// 2.0.3.0 (the owner, Dec 4, "Look-ahead settled when the weapon ends": "every predicted hit that does not land is
/// taken back exactly"): what the step was paid for each look-ahead prediction it recorded (`Change::credit`), the
/// step's value with the prediction minus its value without it (`Change::without`), both after the step's clamp, over
/// `scale` (the shaping scale; the step that settles it applies its own). A prediction of more than one entry (hits on
/// several monsters, stuns) is also priced for every proper set of its entries taken out together, for one that lands
/// in part ([`Price::take_back`]: 2ⁿ − 2 more scorings for n entries up to [`PRICED_SUBSET_ENTRIES`], the n singles
/// alone above it (FableReward82 P3: a blast or boomerang credited on 8 monsters was 255 scorings); a bomb's blast
/// credited at most 6 in 2.0.2.0's play, 1-3 nearly always). `value` is the step's value as scored; `rescore` scores
/// the step again from the trackers as they were before it (the critic, the end conditions), with every term its
/// caller adds, for a change with less credit. With shaping off (`scale` ≤ 0) every prediction is priced 0. The
/// critic keeps the prices until the predictions settle ([`GameplayCritic::set_prices`]); a settled prediction it
/// holds no price for is an error ([`GameplayCritic::unpriced`]).
pub fn price_predictions(
    change: &Change,
    value: f64,
    scale: f64,
    mut rescore: impl FnMut(&Change) -> Result<f64, EnvError>,
) -> Result<Vec<(u64, Price)>, EnvError> {
    let mut prices = Vec::new();
    for p in &change.credit.predictions {
        // A swing's shot under `reward.swing_damage` is priced and settled by that term ([`crate::swing_pay`]).
        if scale <= 0.0 || p.swing.is_some() {
            prices.push((p.id, Price::default()));
            continue;
        }
        let whole = (value - rescore(&change.without(p.id, None))?) / scale;
        let entries: Vec<CreditEntry> = p
            .credited
            .iter()
            .map(|&(slot, _)| CreditEntry::Hit(slot))
            .chain(p.credited_stuns.iter().map(|&slot| CreditEntry::Stun(slot)))
            .collect();
        let mut price = Price { whole, ..Price::default() };
        if entries.len() > 1 {
            let sets: Vec<usize> = if entries.len() <= PRICED_SUBSET_ENTRIES {
                (1..(1usize << entries.len()) - 1).collect()
            } else {
                (0..entries.len()).map(|i| 1 << i).collect()
            };
            for bits in sets {
                let set: Vec<CreditEntry> =
                    entries.iter().enumerate().filter(|&(i, _)| bits >> i & 1 != 0).map(|(_, &e)| e).collect();
                price.subsets.push((bits, (value - rescore(&change.without(p.id, Some(&set)))?) / scale));
            }
            price.entries = entries;
        }
        prices.push((p.id, price));
    }
    Ok(prices)
}

/// The most entries a prediction is priced for every set of ([`price_predictions`]).
pub const PRICED_SUBSET_ENTRIES: usize = 6;

/// The step leaves its room with wanted bomb drops lying behind ([`crate::objective::bombs_left_behind`] of the state
/// before the exit, with the bag as that state's objective counted it); `narrow_bag` (the task's `drops_left_narrow`,
/// [`SpecialistConfig::narrow_bag`]): only those [`crate::objective::bombs_left_in_reach`] counts, by that state's
/// objective, while Link holds that many of his own or fewer.
pub fn drops_left(c: &Critique, narrow_bag: Option<i32>) -> bool {
    let before = &c.change.previous;
    before.full_location() != c.change.state.full_location()
        && match narrow_bag {
            Some(bag) => {
                c.prev_objective.own_bombs <= bag && crate::objective::bombs_left_in_reach(before, c.prev_objective) > 0
            }
            None => crate::objective::bombs_left_behind(before, c.prev_objective.own_bombs) > 0,
        }
}

/// The step ends with its room's whirlwind gone by without Link ([`zelda::whirlwind::missed`]: made by a play of this
/// visit, off the screen at the right edge, Link not carried), where before the step it was not: the step on which
/// the warp is lost, once a visit. The whirlwind picks Link up by the ordinary touch test
/// (asm:Whirlwind_Update_Full@CheckCollision, asm:Link_CheckMonsterTouch), which reports nothing while he is
/// invincible from a hit, stunned, halted, paralysed or holds the clock, and it passes his row once. It is seldom
/// the RECORDER's own step: a hit in the wait for the pickup ends that step (`Executor::run_warp`, the `Damage`
/// interrupt) with the whirlwind still crossing (120 frames from the left edge to the right), and the ending comes
/// on the later decision in which it leaves; an episode that starts with it already gone never ends so.
pub fn whirlwind_missed(c: &Critique) -> bool {
    let (before, after) = (&c.change.previous, &c.change.state);
    before.full_location() == after.full_location()
        && zelda::whirlwind::missed(after)
        && !zelda::whirlwind::missed(before)
}

/// `reward.clump_spot` (Clump58, round40.md §7e; off by default): on a step that begins in a Darknut fight (`fights`:
/// its objective is FIGHT; `zelda::clump::darknut_fight`), `reward-clump-kill`: `kill` per Darknut's worth of health
/// its hits take (`zelda::clump::darknut_damage`) when it begins in the spot; and `reward-clump-spot` /
/// `penalty-clump-spot`: `pull` × the fall of the squares Link stands outside the spot, when the fight goes on at its
/// end (`fights_after`, `state`) in the same room and he lost no health.
pub fn add_clump_spot(
    config: &ClumpSpotConfig,
    change: &Change,
    state: &GameView,
    (fights, fights_after): (bool, bool),
    scale: f64,
    rewards: &mut StepRewards,
) {
    let prev = &change.previous;
    if config.is_off() || change.entered_room() || !(fights && clump::darknut_fight(prev)) {
        return;
    }
    if config.kill > 0.0 && clump::in_spot(prev) {
        let share = clump::darknut_damage(change);
        if share > 0.0 {
            rewards.add(Outcome::reward("reward-clump-kill", config.kill * share * scale));
        }
    }
    if config.pull > 0.0 && fights_after && clump::darknut_fight(state) && change.health_lost == 0.0 {
        let value = config.pull * (clump::squares_out(prev) - clump::squares_out(state)) * scale;
        if value > 0.0 {
            rewards.add(Outcome::reward("reward-clump-spot", value));
        } else if value < 0.0 {
            rewards.add(Outcome::penalty("penalty-clump-spot", value));
        }
    }
}

/// `reward.wall_bomb_kill` (2.0.3.0, docs/experiments/wall-fights.md; 0, the default, = off): on the step whose BOMB
/// went down at the wall the route leaves the room through (`laid`:
/// `zelda::objectives::GameCompletion::wall_event`), `reward-wall-bomb-kill`: `value` per monster the look-ahead
/// credits that bomb with killing (`zelda::wall_fights::look_ahead_kills`: the blast's own kills played ahead on the
/// step that lays it, as `reward-bomb-hit`), beside what any bomb pays (`penalty-bomb-used`, `reward-bomb-hit` a
/// monster hit). Part of what the step is paid for the bomb's prediction ([`price_predictions`]), so a predicted kill
/// that doesn't land takes it back (`penalty-unlanded-credit`), with the bomb's other credit.
pub fn add_wall_bomb_kill(value: f64, change: &Change, laid: bool, scale: f64, rewards: &mut StepRewards) {
    if value <= 0.0 || !laid || !change.placed_bomb() {
        return;
    }
    let kills = zelda::wall_fights::look_ahead_kills(change);
    if kills > 0 {
        rewards.add(Outcome::reward("reward-wall-bomb-kill", value * f64::from(kills) * scale));
    }
}

/// `reward.heart_value`'s in-room terms, one `reward-heart-value` / `penalty-heart-value` of their sum:
/// `potential` × (V(step, hearts after) − V(step, hearts before)) for any change of hearts but a refill by the
/// triforce or a heart container, at most `cap` in size on the step Link dies where one is set, at least
/// `min_per_heart` a heart in each half-heart cell of a hit Link lives through where one is set
/// ([`crate::heart_value::WayCurve::floored_fall`]: a hit costs the same however its hearts are split), and
/// `low_health` × (1 − hearts after / max) × the step's `penalty-lost-health`.  The cap is on the killing hit alone:
/// no heal can follow it, while a capped hit Link lives through would let the heals back pay more than the hit cost.
/// The floor only ever adds to a hit's price and never to a heal's pay (the heals back pay the potential alone), so a
/// hit and the heals that undo it net the floor's shortfall, at most 0: no loop pays.
fn add_heart_value(config: &SpecialistConfig, c: &Critique, heart: &HeartContext, rewards: &mut StepRewards) {
    let hv = &config.reward.heart_value;
    let change = c.change;
    let (prev, curr) = (&change.previous, &change.state);
    let mut value = 0.0;
    if hv.potential > 0.0
        && (change.health_lost != 0.0 || change.health_gained != 0.0)
        && !change.gained_triforce()
        && prev.max_health() == curr.max_health()
        && let Some(curve) = heart.curve()
    {
        let (before, after) = (prev.health(), curr.health());
        let term = hv.potential * (curve.at(after) - curve.at(before));
        value += if hv.cap > 0.0 && after <= 0.0 {
            term.max(-hv.cap)
        } else if hv.min_per_heart > 0.0 && change.health_lost > 0.0 && after > 0.0 {
            // The same max hearts before and after: `health_lost` is the step's whole fall, before − after.
            curve.floored_fall(before, after, hv.potential, hv.min_per_heart)
        } else {
            term
        };
    }
    if hv.low_health > 0.0
        && let Some(hit) = rewards.get("penalty-lost-health")
    {
        let max = curr.max_health() as f64;
        let left = if max > 0.0 { (curr.health() / max).clamp(0.0, 1.0) } else { 0.0 };
        value += hv.low_health * (1.0 - left) * hit.value;
    }
    if value > 0.0 {
        rewards.add(Outcome::reward(REWARD_HEART_VALUE, value));
    } else if value < 0.0 {
        rewards.add(Outcome::penalty(PENALTY_HEART_VALUE, value));
    }
}

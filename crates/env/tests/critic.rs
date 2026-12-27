//! Each critic term and end condition on synthetic steps (hand-built RAM images, no emulator except the
//! puzzle-door case): the term fires on its condition, stays silent otherwise, and is clamped/decayed as
//! documented; end conditions fire in priority order.

mod common;

use env::SpecialistConfig;
use env::critic::{
    BossTransitions, COMBAT_DECAY_THRESHOLD, Critique, GameplayCritic, PBRS_GAMMA, ROOM_STEP_GRACE,
    ROOM_STEP_PENALTY_MAX, ROOM_STEP_PENALTY_MIN, ROOM_STEP_RAMP, SPLIT_BOTH, SPLIT_CHILD_REWARD, SPLIT_ONE_SIDE,
};
use env::end_conditions::{
    BOSS_DEAD_AND_HEART, DEATH, EXIT_CORRECT, EXIT_WRONG, EndConditions, MAX_STEPS, NO_PROGRESS,
    NO_DAMAGE, NO_ROOM_PROGRESS, STUCK, StepView, TRIFORCE_COLLECTED, WALLMASTERED, classify_ending,
    enter_room_name,
};
use env::heart_value::HeartContext;
use env::rewards::{
    HARD_FAILURE, REWARD_LARGE, REWARD_MAXIMUM, REWARD_MEDIUM, REWARD_MINIMUM, REWARD_SMALL,
    REWARD_TINY, StepRewards, score_step,
};
use indexmap::IndexMap;
use std::collections::BTreeSet;
use std::sync::{Arc, LazyLock};
use zelda::enums::enemy;
use zelda::objectives::{Objective, ObjectiveKind};
use zelda::room::{Target, Wavefront};
use zelda::tables::{self, RAM_SIZE};
use zelda::enums::AnimationKind;
use zelda::ledger::{Burn, EarlySpoil, Prediction, SettledSwing, Settlement, SwingAccount, SwingCount, SwingHit};
use zelda::change::SplitSides;
use zelda::split::SplitPlay;
use zelda::{Action, ActionMask, Change, GameMap, GameView, MapLocation, Observed, Var};

static MAP: LazyLock<Arc<GameMap>> = LazyLock::new(|| Arc::new(GameMap::builtin()));

const ROOM: MapLocation = MapLocation::new(1, 0x44, false);
const EAST: MapLocation = MapLocation::new(1, 0x45, false);

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// A playable dungeon RAM image: room 0x44, Link at (120, 141), 3 of 3 hearts, wood sword.
#[derive(Clone)]
struct Ram([u8; RAM_SIZE]);

impl Ram {
    fn new() -> Ram {
        let mut r = Ram([0; RAM_SIZE]);
        r.set(Var::Level, ROOM.level)
            .set(Var::Location, ROOM.value)
            .set(Var::Mode, 5)
            .set(Var::LinkX, 120)
            .set(Var::LinkY, 141)
            .set(Var::HeartsAndContainers, 0x22)
            .set(Var::PartialHearts, 0xFF)
            .set(Var::Sword, 1)
            .set(Var::TreasureFlag, 0xFF);
        r
    }

    fn set(&mut self, var: Var, value: u8) -> &mut Ram {
        self.0[var.addr() as usize] = value;
        self
    }

    fn with(&self, var: Var, value: u8) -> Ram {
        let mut r = self.clone();
        r.set(var, value);
        r
    }

    fn room(&self, location: MapLocation) -> Ram {
        self.with(Var::Level, location.level)
            .with(Var::Location, location.value)
    }

    /// Enemy `id` in `slot` at (x, y) with one heart.
    fn enemy(&mut self, slot: usize, id: u8, x: u8, y: u8) -> &mut Ram {
        self.0[tables::OBJ_ID.0 + slot] = id;
        self.0[tables::OBJ_POS_X.0 + slot] = x;
        self.0[tables::OBJ_POS_Y.0 + slot] = y;
        self.0[tables::OBJ_HEALTH.0 + slot] = 0x10;
        self
    }

    fn link(&self, x: u8, y: u8) -> Ram {
        self.with(Var::LinkX, x).with(Var::LinkY, y)
    }

    fn view(&self) -> Arc<GameView> {
        Arc::new(GameView::new(&self.0, 0, false, MAP.clone()))
    }
}

/// One step from `prev` to `curr` (health deltas as the session computes them for equal max health).
fn step(prev: &Ram, curr: &Ram, action: &str) -> Change {
    let (previous, state) = (prev.view(), curr.view());
    let delta = state.health() - previous.health();
    Change {
        action: Action::parse(action).unwrap(),
        frames: 8,
        menu_frames: 0,
        interrupt: None,
        control_frames: 8,
        projectile_blocks: Vec::new(),
        clip: None,
        clip_finished_by_move: false,
        on_demand: None,
        previous,
        state,
        action_mask: ActionMask::default(),
        health_lost: (-delta).max(0.0),
        health_gained: delta.max(0.0),
        observed: Observed::default(),
        enemies_hit: Vec::new(),
        enemies_stunned: Vec::new(),
        items_gained: Vec::new(),
        credit: Default::default(),
        split: None,
        swing: None,
        wand: None,
        count: None,
    }
}

/// A step whose `hits` landed (observed) and are credited.
fn hits(mut change: Change, hits: &[(u8, i32)]) -> Change {
    change.enemies_hit = hits.to_vec();
    change.observed.enemies_hit = hits.to_vec();
    change
}

/// A step credited with `hits` a look-ahead predicted; nothing landed yet. The step's action's weapon recorded the
/// prediction (a BOMB's bomb, a BOOMERANG's boomerang, else a sword shot), killing what it takes the last HP of.
fn predicted(change: Change, hits: &[(u8, i32)]) -> Change {
    let weapon = match change.action.kind {
        zelda::enums::ActionKind::Bomb => AnimationKind::Bomb1,
        zelda::enums::ActionKind::Boomerang => AnimationKind::Boomerang,
        _ => AnimationKind::Beams,
    };
    let state = change.state.clone();
    let kills: Vec<u8> = hits
        .iter()
        .filter(|&&(slot, damage)| state.enemy_by_index(slot).is_some_and(|e| damage >= e.health.max(1)))
        .map(|&(slot, _)| slot)
        .collect();
    prediction(change, weapon, hits, &kills, &[])
}

/// `change` credited the prediction of `weapon` (id 1 more than the step's last): `hits`, the `kills` among them,
/// `stuns`.
fn prediction(mut change: Change, weapon: AnimationKind, hits: &[(u8, i32)], kills: &[u8], stuns: &[u8]) -> Change {
    for &(slot, damage) in hits {
        match change.enemies_hit.iter_mut().find(|(s, _)| *s == slot) {
            Some((_, d)) => *d += damage,
            None => change.enemies_hit.push((slot, damage)),
        }
    }
    change.enemies_stunned.extend_from_slice(stuns);
    let id = change.credit.predictions.iter().map(|p| p.id).max().unwrap_or(0) + 1;
    change.credit.predictions.push(Prediction {
        id,
        enemy_hits: hits.to_vec(),
        enemy_stuns: stuns.to_vec(),
        weapon: Some(weapon),
        credited: hits.to_vec(),
        credited_stuns: stuns.to_vec(),
        kills: kills.to_vec(),
        ..Default::default()
    });
    change
}

fn objective(next_rooms: &[MapLocation]) -> Objective {
    Objective {
        kind: ObjectiveKind::Move,
        targets: BTreeSet::new(),
        next_rooms: next_rooms.iter().copied().collect(),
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

/// The critic's rewards for one step (`objective` for both states, `wavefront` for both states, no quiet steps).
fn critique_with(
    critic: &mut GameplayCritic,
    change: &Change,
    objective: &Objective,
    wavefront: Option<&Wavefront>,
    quiet_steps: u32,
) -> StepRewards {
    critique_pbrs(critic, change, objective, wavefront, wavefront, quiet_steps)
}

/// [`critique_with`] with each state's own wavefront (a target that moves).
fn critique_pbrs(
    critic: &mut GameplayCritic,
    change: &Change,
    objective: &Objective,
    prev_wavefront: Option<&Wavefront>,
    wavefront: Option<&Wavefront>,
    quiet_steps: u32,
) -> StepRewards {
    let c = Critique {
        change,
        map: &MAP,
        prev_objective: objective,
        objective,
        prev_wavefront,
        wavefront,
        quiet_steps,
    };
    let mut rewards = StepRewards::default();
    critic.critique(&c, &mut rewards);
    rewards
}

fn critique(critic: &mut GameplayCritic, change: &Change) -> StepRewards {
    critique_with(critic, change, &objective(&[EAST]), None, 0)
}

fn critic() -> GameplayCritic {
    GameplayCritic::new(false, 1.0, 0.0)
}

fn names(rewards: &StepRewards) -> Vec<&'static str> {
    rewards.iter().map(|o| o.name).collect()
}

fn value(rewards: &StepRewards, name: &str) -> f64 {
    rewards
        .get(name)
        .unwrap_or_else(|| panic!("{name} missing: {:?}", names(rewards)))
        .value
}

// --- attacks ---

#[test]
fn hits_misses_and_cave_attacks() {
    let mut base = Ram::new();
    base.enemy(3, enemy::STALFOS, 40, 100);
    let r = critique(
        &mut critic(),
        &hits(step(&base, &base, "SWORD N"), &[(3, 1)]),
    );
    assert_eq!(names(&r), ["reward-hit"]);
    assert_eq!(value(&r, "reward-hit"), REWARD_SMALL);

    let r = critique(&mut critic(), &step(&base, &base, "SWORD N"));
    assert_eq!(names(&r), ["penalty-attack-miss"]);
    assert_eq!(value(&r, "penalty-attack-miss"), -REWARD_MINIMUM);
    for action in ["MOVE N 8", "WAIT 8", "BOMB N", "CLIP N"] {
        let r = critique(&mut critic(), &step(&base, &base, action));
        assert!(!r.contains("penalty-attack-miss"), "{action}");
    }

    // Hitting anything in a cave (the old man, a shopkeeper) is punished, not rewarded.
    let cave = base.with(Var::Mode, 11);
    let r = critique(
        &mut critic(),
        &hits(step(&cave, &cave, "SWORD N"), &[(3, 1)]),
    );
    assert_eq!(names(&r), ["penalty-attack-cave"]);
    assert_eq!(value(&r, "penalty-attack-cave"), -REWARD_MAXIMUM);
}

#[test]
fn combat_rewards_decay_per_room_after_the_threshold() {
    let mut base = Ram::new();
    base.enemy(3, enemy::STALFOS, 40, 100);
    let mut critic = critic();
    let hit = |critic: &mut GameplayCritic, ram: &Ram| {
        value(
            &critique(critic, &hits(step(ram, ram, "SWORD N"), &[(3, 1)])),
            "reward-hit",
        )
    };
    // Full value while at most COMBAT_DECAY_THRESHOLD events came before in the room; then halving.
    for _ in 0..=COMBAT_DECAY_THRESHOLD {
        assert_eq!(hit(&mut critic, &base), REWARD_SMALL);
    }
    assert_eq!(hit(&mut critic, &base), REWARD_SMALL * 0.5);
    assert_eq!(hit(&mut critic, &base), REWARD_SMALL * 0.25);
    // Another room has its own count, and a new episode starts over.
    assert_eq!(hit(&mut critic, &base.room(EAST)), REWARD_SMALL);
    critic.clear();
    assert_eq!(hit(&mut critic, &base), REWARD_SMALL);
}

#[test]
fn boss_hits_scale_with_the_hit_count_and_replace_the_hit_reward() {
    let mut base = Ram::new();
    base.enemy(1, enemy::AQUAMENTUS, 160, 112)
        .enemy(3, enemy::STALFOS, 40, 100);
    let r = critique(
        &mut critic(),
        &hits(step(&base, &base, "SWORD E"), &[(1, 1)]),
    );
    assert_eq!(names(&r), ["reward-boss-hit"]);
    assert_eq!(value(&r, "reward-boss-hit"), REWARD_LARGE);
    // Two boss hits would be 1.5: clamped to the per-term maximum.
    let r = critique(
        &mut critic(),
        &hits(step(&base, &base, "SWORD E"), &[(1, 2)]),
    );
    assert_eq!(value(&r, "reward-boss-hit"), REWARD_MAXIMUM);
    // The boss killed and gone this step still counts (looked up in the previous state).
    let mut dead = base.clone();
    dead.0[tables::OBJ_ID.0 + 1] = 0;
    let r = critique(
        &mut critic(),
        &hits(step(&base, &dead, "SWORD E"), &[(1, 1)]),
    );
    assert_eq!(names(&r), ["reward-boss-hit"]);
}

/// Dodongo in slot 1 with ObjState `status`, stun timer `stun` and `hits` bombs swallowed.
fn dodongo(status: u8, stun: u8, hits: u8) -> Ram {
    let mut ram = Ram::new();
    ram.enemy(1, enemy::DODONGO2, 112, 141);
    ram.0[tables::OBJ_STATUS.0 + 1] = status;
    ram.0[tables::OBJ_STUN_TIMER.0 + 1] = stun;
    ram.0[tables::DODONGO_BOMB_HITS.0 + 1] = hits;
    ram
}

#[test]
fn dodongo_stun_pays_and_a_swallowed_bomb_costs() {
    let walking = dodongo(0, 0, 0);
    // The stun usually lands a step after the bomb (48-frame fuse): whatever the action, entering state 2 pays.
    let r = critique(&mut critic(), &step(&walking, &dodongo(2, 0, 0), "MOVE N 8"));
    assert_eq!(value(&r, "reward-boss-stunned"), REWARD_LARGE);
    // A swallow is the bomb-hit counter going up (the game raises it on the first bloated frame).
    let r = critique(&mut critic(), &step(&walking, &dodongo(1, 0, 1), "WAIT 8"));
    assert_eq!(value(&r, "penalty-boss-ate-bomb"), -REWARD_MEDIUM);
    // `reward.boss_ate_bomb_penalty` sets the magnitude; 0 drops the term.
    let mut strict = critic();
    strict.boss_ate_bomb_penalty = 1.0;
    let r = critique(&mut strict, &step(&walking, &dodongo(1, 0, 1), "WAIT 8"));
    assert_eq!(value(&r, "penalty-boss-ate-bomb"), -1.0);
    strict.boss_ate_bomb_penalty = 0.0;
    let r = critique(&mut strict, &step(&walking, &dodongo(1, 0, 1), "WAIT 8"));
    assert!(!names(&r).contains(&"penalty-boss-ate-bomb"));
    // Staying stunned (the timer set to $20 after the stun frame, then counting down), bloating on, or
    // recovering is neither.
    for (before, after) in [
        (dodongo(2, 0, 0), dodongo(2, 0x20, 0)),
        (dodongo(2, 0x20, 0), dodongo(2, 0x1C, 0)),
        (dodongo(1, 0, 1), dodongo(1, 0, 1)),
        (dodongo(2, 2, 0), walking.clone()),
    ] {
        let r = critique(&mut critic(), &step(&before, &after, "WAIT 8"));
        assert!(!names(&r).iter().any(|n| n.contains("boss")), "{:?}", names(&r));
    }
}

/// Digdogger (round 24): the recorder that starts the big one's split (FluteUsedState $51B rising from 0 with a big
/// Digdogger in the room) pays `reward-recorder-split` once per room; a recorder use is never an attack miss; the
/// small one's hits are boss hits.
#[test]
fn digdogger_recorder_split_pays_once_and_the_small_one_is_the_boss() {
    const FLUTE_USED_STATE: usize = 0x51B;
    let mut big = Ram::new();
    big.enemy(1, enemy::DIGDOGGER2, 112, 100);
    let mut heard = big.clone();
    heard.0[FLUTE_USED_STATE] = 1;
    let mut once = critic();
    let r = critique(&mut once, &step(&big, &heard, "RECORDER"));
    assert_eq!(names(&r), ["reward-recorder-split"]);
    assert_eq!(value(&r, "reward-recorder-split"), REWARD_LARGE);
    // Once per room and episode; a new episode pays again.
    let r = critique(&mut once, &step(&big, &heard, "RECORDER"));
    assert!(names(&r).is_empty(), "{:?}", names(&r));
    once.clear();
    assert_eq!(names(&critique(&mut once, &step(&big, &heard, "RECORDER"))), ["reward-recorder-split"]);
    // A tune that took no hold (the room had heard it), or none without a big Digdogger: nothing, and no miss.
    for (before, after) in [(heard.clone(), heard.clone()), (Ram::new(), Ram::new())] {
        let r = critique(&mut critic(), &step(&before, &after, "RECORDER"));
        assert!(names(&r).is_empty(), "{:?}", names(&r));
    }
    let mut small = Ram::new();
    small.enemy(1, enemy::DIGDOGGER_CHILD, 112, 100);
    let r = critique(&mut critic(), &hits(step(&small, &small, "SWORD E"), &[(1, 1)]));
    assert_eq!(names(&r), ["reward-boss-hit"]);
}

/// Events inside one step still count: bloated, back to walking and stunned (1 -> 2 at the boundaries), a stun
/// that ended and restarted (the timer goes up), and each of two Dodongos.
#[test]
fn boss_transitions_count_events_within_a_step() {
    let of = |before: &Ram, after: &Ram| BossTransitions::of(&step(before, after, "WAIT 16"));
    assert_eq!(of(&dodongo(1, 0, 1), &dodongo(2, 0, 1)), BossTransitions { stuns: 1, eats: 0 });
    assert_eq!(of(&dodongo(0, 0, 0), &dodongo(2, 0x20, 1)), BossTransitions { stuns: 1, eats: 1 });
    assert_eq!(of(&dodongo(2, 2, 0), &dodongo(2, 0x20, 0)), BossTransitions { stuns: 1, eats: 0 });
    let mut walking = Ram::new();
    walking.enemy(1, enemy::DODONGO, 112, 141).enemy(2, enemy::DODONGO2, 64, 141);
    let mut after = walking.clone();
    after.0[tables::OBJ_STATUS.0 + 1] = 2;
    after.0[tables::OBJ_STATUS.0 + 2] = 1;
    after.0[tables::DODONGO_BOMB_HITS.0 + 2] = 1;
    let change = step(&walking, &after, "WAIT 8");
    assert_eq!(BossTransitions::of(&change), BossTransitions { stuns: 1, eats: 1 });
    let r = critique(&mut critic(), &change);
    assert_eq!(value(&r, "reward-boss-stunned"), REWARD_LARGE);
    assert_eq!(value(&r, "penalty-boss-ate-bomb"), -REWARD_MEDIUM);
    assert_eq!(of(&after, &walking), BossTransitions::default());
}

#[test]
fn beam_hits_and_long_shots() {
    let mut base = Ram::new();
    base.enemy(3, enemy::STALFOS, 120, 60) // 81 pixels above Link
        .enemy(4, enemy::STALFOS, 120, 121); // 20 pixels above
    let flying = base.with(Var::BeamAnimation, 16);
    let far = critique(
        &mut critic(),
        &hits(step(&base, &flying, "BEAMS N"), &[(3, 1)]),
    );
    // The hit kills it (one heart), 81 pixels out: a kill at range (beyond the room's top, so no shot is lined up).
    assert_eq!(names(&far), ["reward-beam-hit", "reward-beam-distance", "reward-beam-kill"]);
    assert_eq!(value(&far, "reward-beam-hit"), REWARD_MEDIUM);
    assert_eq!(value(&far, "reward-beam-distance"), REWARD_TINY);
    let near = critique(
        &mut critic(),
        &hits(step(&base, &flying, "BEAMS N"), &[(4, 1)]),
    );
    assert_eq!(names(&near), ["reward-beam-hit"]);
    // Beams weren't available before the step (not full health): an ordinary hit.
    let hurt = base.with(Var::PartialHearts, 0x7F);
    let c = hits(
        step(&hurt, &hurt.with(Var::BeamAnimation, 16), "SWORD N"),
        &[(3, 1)],
    );
    assert_eq!(names(&critique(&mut critic(), &c)), ["reward-hit"]);
}

/// Round 38 (the owner: "more reward for long range kills (out of melee range), and possibly a small penalty for
/// ignoring a lined up shot [...] reward timing beams that WOULD intersect even if the enemy turns the other way"):
/// the projection carries each monster straight on (ObjDir, ObjQSpeedFrac), the shot made 12 frames after the press
/// 16 pixels ahead at 3 a frame.
#[test]
fn beams_at_range_kill_timing_and_unfired_shots() {
    const QSPEED: usize = 0x3BC;
    let flying = |r: &Ram| r.with(Var::BeamAnimation, 16);
    // A Stalfos 45 pixels north of Link (120, 141), standing.
    let mut north = Ram::new();
    north.enemy(3, enemy::STALFOS, 120, 96);
    assert_eq!(zelda::beams::lined_up(&north.view()), [zelda::Direction::N]);
    // Lined up, ready, and walking away: the small cost; a shot north: the timed shot (and its hit, and its kill).
    let r = critique(&mut critic(), &step(&north, &north.link(124, 141), "MOVE E 4"));
    assert_eq!(names(&r), ["penalty-beam-unfired"]);
    assert_eq!(value(&r, "penalty-beam-unfired"), -2.0 * REWARD_MINIMUM);
    let r = critique(&mut critic(), &hits(step(&north, &flying(&north), "BEAMS N"), &[(3, 1)]));
    assert_eq!(names(&r), ["reward-beam-hit", "reward-beam-kill", "reward-beam-timed"]);
    assert_eq!(value(&r, "reward-beam-kill"), REWARD_MEDIUM);
    assert_eq!(value(&r, "reward-beam-timed"), 2.0 * REWARD_TINY);
    // The shot meets it on its course but it turned away (no hit credited): the timed shot still pays.
    let r = critique(&mut critic(), &step(&north, &flying(&north), "BEAMS N"));
    assert_eq!(names(&r), ["penalty-attack-miss", "reward-beam-timed"]);
    // A shot the other way: neither the timing nor the cost.
    let r = critique(&mut critic(), &step(&north, &flying(&north), "BEAMS S"));
    assert_eq!(names(&r), ["penalty-attack-miss"]);
    // A hit that doesn't kill (two hearts): no kill reward.
    let mut tough = north.clone();
    tough.0[tables::OBJ_HEALTH.0 + 3] = 0x20;
    let r = critique(&mut critic(), &hits(step(&tough, &flying(&tough), "BEAMS N"), &[(3, 1)]));
    assert_eq!(names(&r), ["reward-beam-hit", "reward-beam-timed"]);
    // Not ready (hurt: no beams; a shot already flying): nothing lined up, nothing charged.
    let hurt = north.with(Var::PartialHearts, 0x7F);
    assert!(critique(&mut critic(), &step(&hurt, &hurt.link(124, 141), "MOVE E 4")).is_empty());
    let busy = flying(&north);
    assert!(zelda::beams::lined_up(&busy.view()).is_empty());
    // In melee range: not a shot at range.
    let mut close = Ram::new();
    close.enemy(3, enemy::STALFOS, 120, 120);
    assert!(zelda::beams::lined_up(&close.view()).is_empty());
    // Off the line now, walking onto it at 2 pixels a frame (ObjDir E, q-speed 128): lined up by its course; standing
    // there, not.
    let mut coming = Ram::new();
    coming.enemy(3, enemy::STALFOS, 80, 96);
    assert!(zelda::beams::lined_up(&coming.view()).is_empty());
    coming.0[tables::OBJ_DIRECTION.0 + 3] = 1;
    coming.0[QSPEED + 3] = 128;
    assert_eq!(zelda::beams::lined_up(&coming.view()), [zelda::Direction::N]);
    // A Darknut facing the shot takes no damage from it (asm:Damage_HandleWeaponHit@CheckDarknut); one facing aside
    // does.
    let mut darknut = Ram::new();
    darknut.enemy(3, enemy::RED_DARKNUT, 120, 96);
    darknut.0[tables::OBJ_DIRECTION.0 + 3] = 4;
    assert!(zelda::beams::lined_up(&darknut.view()).is_empty(), "facing south, at Link");
    darknut.0[tables::OBJ_DIRECTION.0 + 3] = 1;
    assert_eq!(zelda::beams::lined_up(&darknut.view()), [zelda::Direction::N]);
    // Immune to the sword (ObjInvincibilityMask bit 1): not lined up.
    let mut immune = north.clone();
    immune.0[0x4B2 + 3] = 0x01;
    assert!(zelda::beams::lined_up(&immune.view()).is_empty());
    // Each term off by its knob.
    let mut off = critic();
    off.beam_unfired_penalty = 0.0;
    off.beam_timed_reward = 0.0;
    off.beam_kill_reward = 0.0;
    assert!(critique(&mut off, &step(&north, &north.link(124, 141), "MOVE E 4")).is_empty());
    let r = critique(&mut off, &hits(step(&north, &flying(&north), "BEAMS N"), &[(3, 1)]));
    assert_eq!(names(&r), ["reward-beam-hit"]);
}

/// No pay for range (the owner, Dec 25; `reward.beam_hit_reward`, `reward.beam_distance_reward`): a far shot's hit pays
/// what the blade's does, a split's sides too, and nothing for the distance.
#[test]
fn a_shots_hit_pays_as_the_blades_with_its_prices_down() {
    let mut far = Ram::new();
    far.enemy(3, enemy::STALFOS, 120, 60);
    let flying = far.with(Var::BeamAnimation, 16);
    let shot = hits(step(&far, &flying, "BEAMS N"), &[(3, 1)]);
    let mut flat = critic();
    (flat.beam_kill_reward, flat.beam_timed_reward, flat.beam_unfired_penalty) = (0.0, 0.0, 0.0);
    (flat.beam_hit_reward, flat.beam_distance_reward) = (REWARD_SMALL, 0.0);
    let r = critique(&mut flat, &shot);
    assert_eq!(names(&r), ["reward-beam-hit"]);
    assert_eq!(value(&r, "reward-beam-hit"), REWARD_SMALL);
    // The room's decay counts it as before: full up to the threshold, half for the next one.
    for _ in 0..COMBAT_DECAY_THRESHOLD {
        critique(&mut flat, &shot);
    }
    assert_eq!(value(&critique(&mut flat, &shot), "reward-beam-hit"), REWARD_SMALL / 2.0);
    // A split's V too: a BEAMS split hitting both sides pays what a SWORD split does.
    let mut base = Ram::new();
    base.enemy(3, enemy::STALFOS, 120, 161).enemy(4, enemy::STALFOS, 120, 121);
    let split = |action, after: &Ram| split_swing(step(&base, after, action), true, &[3], &[4]);
    flat.clear();
    let beam = critique(&mut flat, &split("BEAMS N SPLIT", &base.with(Var::BeamAnimation, 16)));
    flat.clear();
    let blade = critique(&mut flat, &split("SWORD N SPLIT", &base));
    assert!(names(&beam) == names(&blade) && beam.value() == blade.value() && blade.value() > 0.0);
}

/// `reward.beam_first_frame`: the shot moves on the frame it is made, so it meets a monster a frame sooner, and one that
/// crosses its line at the edge of the hit box is lined up at another place.
#[test]
fn the_first_frame_brings_the_shot_a_frame_sooner() {
    use zelda::beams::{ShotStart, lined_up_at, shot_meets};
    let mut north = Ram::new();
    north.enemy(3, enemy::STALFOS, 120, 96);
    let state = north.view();
    let grid = zelda::tiles::build_grid(&state, &zelda::room_state::decode_room_state(state.ram()));
    let frames = |start| shot_meets(&state, &grid, zelda::Direction::N, start).unwrap().1;
    assert_eq!(frames(ShotStart::FirstFrame) + 1, frames(ShotStart::Made));
    let lined = |x: u8, start| {
        let mut coming = Ram::new();
        coming.enemy(3, enemy::STALFOS, x, 96);
        coming.0[tables::OBJ_DIRECTION.0 + 3] = 1;
        coming.0[0x3BC + 3] = 128;
        lined_up_at(&coming.view(), start) == [(zelda::Direction::N, 3)]
    };
    let differ: Vec<u8> = (48..=112).filter(|&x| lined(x, ShotStart::Made) != lined(x, ShotStart::FirstFrame)).collect();
    assert!(!differ.is_empty() && differ.len() <= 8, "only at the box's edges: {differ:?}");
    // The critic reads what its task names.
    let mut coming = Ram::new();
    coming.enemy(3, enemy::STALFOS, differ[0], 96);
    coming.0[tables::OBJ_DIRECTION.0 + 3] = 1;
    coming.0[0x3BC + 3] = 128;
    let charged = |start| {
        let mut c = critic();
        c.shot_start = start;
        critique(&mut c, &step(&coming, &coming.link(124, 141), "MOVE E 4")).contains("penalty-beam-unfired")
    };
    assert_ne!(charged(ShotStart::Made), charged(ShotStart::FirstFrame));
}

/// The visit's shot and kill counts (`zelda::beams::BeamStats`, chain room records and evaluation visits).
#[test]
fn beam_stats_count_shots_lined_decisions_and_kills_by_range() {
    use zelda::beams::BeamStats;
    let killed = |mut c: Change, slot: u8| {
        c.observed.enemies_killed = vec![slot];
        c
    };
    let mut north = Ram::new();
    north.enemy(3, enemy::STALFOS, 120, 96);
    let flying = north.with(Var::BeamAnimation, 16);
    let mut s = BeamStats::default();
    s.update(&step(&north, &north.link(124, 141), "MOVE E 4"));
    s.update(&step(&north, &flying, "BEAMS N"));
    s.update(&killed(step(&flying, &flying, "WAIT 4"), 3));
    assert_eq!((s.lined, s.lined_unfired, s.shots, s.shots_lined), (2, 1, 1, 1));
    assert_eq!((s.kills_far, s.kills_near, s.kills_other, s.kill_distance), (1, 0, 0, 45));
    // In melee range on a sword step: near; far without a shot flying (a bomb, an arrow): other.
    let mut close = Ram::new();
    close.enemy(3, enemy::STALFOS, 120, 121);
    s.update(&killed(step(&close, &close, "SWORD N"), 3));
    s.update(&killed(step(&north, &north, "BOMB N"), 3));
    assert_eq!((s.kills_far, s.kills_near, s.kills_other, s.kill_distance), (1, 1, 1, 65));
    // Hearts lost, and the beams with them.
    s.update(&step(&close, &close.with(Var::PartialHearts, 0x7F), "WAIT 4"));
    assert_eq!((s.hearts_lost, s.beams_lost), (0.5, 1));
    // Round 40: a shot that stopped in the step on a monster that lost hit points out of melee range hit; one that
    // stopped with nothing damaged (the room's bounds), a hit in melee range on a sword step (the sword's) and a hit
    // while the shot still flies (another weapon's) did not.
    let mut s = BeamStats::default();
    s.update(&hits(step(&flying, &north, "WAIT 4"), &[(3, 1)]));
    s.update(&step(&flying, &north, "WAIT 4"));
    s.update(&hits(step(&close.with(Var::BeamAnimation, 16), &close, "SWORD N"), &[(3, 1)]));
    s.update(&hits(step(&flying, &flying, "WAIT 4"), &[(3, 1)]));
    assert_eq!(s.shots_hit, 1);
    // A shot stopped at the bounds on the step a bomb (placed, or going off) took the monster's hit point: the bomb's,
    // not the shot's.
    let bombed = north.with(Var::BombOrFlameAnimation, 18);
    s.update(&hits(step(&flying.with(Var::BombOrFlameAnimation, 18), &bombed, "WAIT 4"), &[(3, 1)]));
    assert_eq!(s.shots_hit, 1);
    // The beams held (8 frames a step here): every step so far began with them; the first loss is the visit's
    // frame at the end of its step, and a step begun without them is not held.
    assert_eq!((s.frames, s.held_frames, s.lost_frame), (40, 40, None));
    let hurt = close.with(Var::PartialHearts, 0x7F);
    s.update(&step(&close, &hurt, "WAIT 4"));
    s.update(&step(&hurt, &close, "WAIT 4"));
    s.update(&step(&close, &hurt, "WAIT 4"));
    assert_eq!((s.frames, s.held_frames, s.lost_frame), (64, 56, Some(48)));
    // Steps added after earlier ones (an evaluation visit sums its steps): the loss moves by the frames before.
    let mut visit = BeamStats::default();
    visit.update(&step(&close, &close, "WAIT 4"));
    visit += s;
    assert_eq!((visit.frames, visit.held_frames, visit.lost_frame), (72, 64, Some(56)));
}

#[test]
fn boomerang_stuns_pay_once_per_enemy_and_room() {
    let mut base = Ram::new();
    base.enemy(3, enemy::RED_GORIYA, 40, 100)
        .enemy(4, enemy::RED_GORIYA, 60, 100);
    let stun = |slots: &[u8], ram: &Ram| {
        let mut c = step(ram, ram, "BOOMERANG W");
        c.enemies_stunned = slots.to_vec();
        c
    };
    let mut critic = critic();
    let r = critique(&mut critic, &stun(&[3], &base));
    assert_eq!(names(&r), ["reward-boomerang-stun"]);
    assert_eq!(value(&r, "reward-boomerang-stun"), REWARD_SMALL);
    // The same Goriya again: nothing (and no miss penalty either, the throw did stun).
    assert!(critique(&mut critic, &stun(&[3], &base)).is_empty());
    assert_eq!(
        names(&critique(&mut critic, &stun(&[3, 4], &base))),
        ["reward-boomerang-stun"]
    );
    // Slot 3 in another room is another enemy.
    assert_eq!(
        names(&critique(&mut critic, &stun(&[3], &base.room(EAST)))),
        ["reward-boomerang-stun"]
    );
    // A stun from a sword swing is not a boomerang stun.
    let mut c = step(&base, &base, "SWORD W");
    c.enemies_stunned = vec![4];
    assert!(critique(&mut GameplayCritic::new(false, 1.0, 0.0), &c).is_empty());
}

#[test]
fn placing_a_bomb_costs_and_its_hits_pay() {
    let base = Ram::new().with(Var::Bombs, 3);
    let placed = base.with(Var::BombOrFlameAnimation, 18);
    let r = critique(&mut critic(), &step(&base, &placed, "BOMB N"));
    assert_eq!(names(&r), ["penalty-bomb-used"]);
    assert_eq!(value(&r, "penalty-bomb-used"), -REWARD_SMALL);
    let mut target = base.clone();
    target
        .enemy(3, enemy::STALFOS, 120, 121)
        .enemy(4, enemy::STALFOS, 130, 121);
    let placed = target.with(Var::BombOrFlameAnimation2, 19);
    let r = critique(
        &mut critic(),
        &predicted(step(&target, &placed, "BOMB N"), &[(3, 1), (4, 1)]),
    );
    assert_eq!(
        value(&r, "reward-bomb-hit"),
        REWARD_MAXIMUM,
        "2 x 0.5, clamped"
    );
    assert!(r.contains("penalty-bomb-used"));
    // 2.0.3.0: only the bomb's own look-ahead pays `reward-bomb-hit`; another blast landing in the BOMB step is a hit
    // (`reward-hit`), not this bomb's.
    let r = critique(&mut critic(), &hits(step(&target, &placed, "BOMB N"), &[(3, 1), (4, 1)]));
    assert_eq!(names(&r), ["reward-hit", "penalty-bomb-used"]);
    // A bomb already ticking from an earlier step is not placed again.
    let ticking = base.with(Var::BombOrFlameAnimation, 18);
    assert!(critique(&mut critic(), &step(&ticking, &ticking, "BOMB N")).is_empty());
    // The bomb slot changing on a non-BOMB action is not a bomb use.
    assert!(critique(&mut critic(), &step(&base, &placed, "MOVE N 8")).is_empty());
}

/// Round 40 (Darknut40's switched-off proposal): with `reward.bomb_catch_min: 2` a bomb that hurts one monster pays
/// no `reward-bomb-hit` (its cost stands), two or more are paid as always; where one bomb is right (a boss hit, the
/// 10th damage-free kill's bomb) one is paid too. Off (0), one is paid as before.
#[test]
fn a_bomb_catch_minimum_pays_two_or_more() {
    let mut target = Ram::new().with(Var::Bombs, 3);
    target.enemy(3, enemy::RED_DARKNUT, 120, 121).enemy(4, enemy::RED_DARKNUT, 130, 121);
    let placed = target.with(Var::BombOrFlameAnimation2, 19);
    let two = || {
        let mut c = critic();
        c.bomb_catch_min = 2;
        c
    };
    let one = critique(&mut two(), &predicted(step(&target, &placed, "BOMB N"), &[(3, 1)]));
    assert_eq!(names(&one), ["penalty-bomb-used"]);
    let both = critique(&mut two(), &predicted(step(&target, &placed, "BOMB N"), &[(3, 1), (4, 1)]));
    assert!(both.contains("reward-bomb-hit") && both.contains("penalty-bomb-used"));
    let off = critique(&mut critic(), &predicted(step(&target, &placed, "BOMB N"), &[(3, 1)]));
    assert_eq!(value(&off, "reward-bomb-hit"), REWARD_MEDIUM);
    // A boss hit (Manhandla's bombs pay by hands instead, 2.0.3.0).
    let mut boss = Ram::new().with(Var::Bombs, 3);
    boss.enemy(3, enemy::AQUAMENTUS, 120, 121);
    boss.0[tables::OBJ_HEALTH.0 + 3] = 0x60;
    let r = critique(&mut two(), &predicted(step(&boss, &boss.with(Var::BombOrFlameAnimation2, 19), "BOMB N"), &[(3, 1)]));
    assert_eq!(value(&r, "reward-bomb-hit"), REWARD_MEDIUM);
    // The 10th damage-free kill's bomb (`$50` = 9 before it).
    let tenth = target.with(Var::HelpDropCount, 9);
    let r = critique(&mut two(), &predicted(step(&tenth, &tenth.with(Var::BombOrFlameAnimation2, 19), "BOMB N"), &[(3, 1)]));
    assert_eq!(value(&r, "reward-bomb-hit"), REWARD_MEDIUM);
}

/// Clump58 (`reward.clump_spot`, round40.md §7e): in a Darknut fight (FIGHT, a Darknut in the room) the pull pays the
/// fall of the squares Link stands outside the spot (a potential's difference: out and back nets nothing) and the kill
/// term pays each Darknut hit landed from a step begun in the spot its share of the Darknut's health (blue 8, red 4
/// wooden-sword hits); nothing outside a Darknut fight, on a hit taken, on the fight's last step or on entering a
/// room; nothing at all while off.
#[test]
fn the_clump_spot_pays_the_way_to_it_and_the_darknuts_killed_from_it() {
    use env::config::ClumpSpotConfig;
    use env::rewards::add_clump_spot;
    let cfg = ClumpSpotConfig { pull: 0.05, kill: 0.5 };
    let mut fight = Ram::new();
    fight.enemy(1, enemy::BLUE_DARKNUT, 40, 157).enemy(2, enemy::STALFOS, 200, 157);
    fight.enemy(3, enemy::RED_DARKNUT, 40, 93);
    // The spot is X 120-128, Y 117-141: from X 64 to X 80 on its rows is one square nearer (56 to 40 pixels).
    let run = |cfg: &ClumpSpotConfig, change: &Change, fights: (bool, bool)| {
        let mut rewards = StepRewards::default();
        add_clump_spot(cfg, change, &change.state, fights, 1.0, &mut rewards);
        rewards
    };
    let toward = step(&fight.link(64, 125), &fight.link(80, 125), "MOVE E");
    let r = run(&cfg, &toward, (true, true));
    assert!(approx(value(&r, "reward-clump-spot"), 0.05), "{:?}", names(&r));
    let back = step(&fight.link(80, 125), &fight.link(64, 125), "MOVE W");
    assert!(approx(value(&run(&cfg, &back, (true, true)), "penalty-clump-spot"), -0.05));
    // Diagonally off its corner: the distance to its nearest point (8 right, 6 below: 10 pixels).
    let corner = step(&fight.link(136, 147), &fight.link(128, 141), "MOVE N");
    assert!(approx(value(&run(&cfg, &corner, (true, true)), "reward-clump-spot"), 0.05 * 10.0 / 16.0));
    // Inside the spot there is no gradient; scaled by `shaping_scale`.
    let inside = step(&fight.link(120, 117), &fight.link(128, 141), "MOVE E");
    assert!(run(&cfg, &inside, (true, true)).is_empty());
    let mut half = StepRewards::default();
    add_clump_spot(&cfg, &toward, &toward.state, (true, true), 0.5, &mut half);
    assert!(approx(value(&half, "reward-clump-spot"), value(&r, "reward-clump-spot") / 2.0));
    // Not a Darknut fight: the objective is not FIGHT, or no Darknut (a Stalfos alone).
    assert!(run(&cfg, &toward, (false, false)).is_empty());
    let mut stalfos = Ram::new();
    stalfos.enemy(2, enemy::STALFOS, 200, 157);
    assert!(run(&cfg, &step(&stalfos.link(64, 125), &stalfos.link(80, 125), "MOVE E"), (true, true)).is_empty());
    // The fight's last step (FIGHT no more after it) and a hit taken pay no pull.
    assert!(run(&cfg, &toward, (true, false)).is_empty());
    let hurt = step(&fight.link(64, 125), &fight.link(80, 125).with(Var::HeartsAndContainers, 0x21), "MOVE E");
    assert!(hurt.health_lost > 0.0 && run(&cfg, &hurt, (true, true)).is_empty());
    // Entering a room.
    let entered = step(&fight.link(64, 125), &fight.room(EAST).link(80, 125), "MOVE E");
    assert!(run(&cfg, &entered, (true, true)).is_empty());
    // Hits from the spot pay their share of the Darknut: a wooden-sword hit on a blue one 1/8, a magic sword's 4/8, on
    // a red one 1/4; a bomb on both, its two shares. From outside, on the Stalfos, or parried (no damage): nothing.
    let swing = |x: u8, hit: &[(u8, i32)]| hits(step(&fight.link(x, 125), &fight.link(x, 125), "SWORD N"), hit);
    let paid = |hit: &[(u8, i32)]| value(&run(&cfg, &swing(128, hit), (true, true)), "reward-clump-kill");
    assert!(approx(paid(&[(1, 1)]), 0.5 / 8.0));
    assert!(approx(paid(&[(1, 4)]), 0.5 * 4.0 / 8.0));
    assert!(approx(paid(&[(3, 1)]), 0.5 / 4.0));
    assert!(approx(paid(&[(1, 4), (3, 4), (2, 1)]), 0.5 * 1.5));
    assert!(run(&cfg, &swing(64, &[(1, 1)]), (true, true)).is_empty());
    assert!(run(&cfg, &swing(128, &[(2, 1)]), (true, true)).is_empty());
    assert!(run(&cfg, &swing(128, &[(1, 0)]), (true, true)).is_empty());
    // The last Darknut's death: its hit pays (the step began in the fight), the pull does not.
    let last = hits(step(&fight.link(128, 125), &stalfos.link(128, 125), "SWORD N"), &[(1, 1)]);
    assert_eq!(names(&run(&cfg, &last, (true, false))), ["reward-clump-kill"]);
    // Off: nothing.
    assert!(run(&ClumpSpotConfig::default(), &toward, (true, true)).is_empty());
    assert!(run(&ClumpSpotConfig::default(), &swing(128, &[(1, 1)]), (true, true)).is_empty());
}

/// Clump58's room record (`zelda::clump::ClumpStats`, the chain's `clump_<field>`): Darknut hits and deaths, those
/// from steps begun in the spot, and the frames of the steps begun while a Darknut lived and in the spot.
#[test]
fn clump_stats_count_the_fight_from_the_spot() {
    use zelda::clump::ClumpStats;
    let mut fight = Ram::new();
    fight.enemy(1, enemy::BLUE_DARKNUT, 40, 157).enemy(2, enemy::STALFOS, 200, 157);
    let mut killed = hits(step(&fight.link(128, 125), &fight.link(128, 125), "SWORD N"), &[(1, 1), (2, 1)]);
    killed.observed.enemies_killed = vec![1, 2];
    let mut stats = ClumpStats::default();
    stats.update(&killed);
    stats.update(&hits(step(&fight.link(64, 125), &fight.link(64, 125), "SWORD N"), &[(1, 1)]));
    stats.update(&step(&fight.link(64, 125), &fight.room(EAST).link(64, 125), "MOVE E"));
    let mut none = Ram::new();
    none.enemy(2, enemy::STALFOS, 200, 157);
    stats.update(&step(&none.link(128, 125), &none.link(128, 125), "WAIT 8"));
    assert_eq!(
        stats,
        ClumpStats { hits: 2, spot_hits: 1, kills: 1, spot_kills: 1, fight_frames: 16, spot_frames: 8 }
    );
}

/// 2.0.3.0 (docs/experiments/wall-fights.md): `reward.wall_bomb_kill` pays, on the step that lays a bomb at the wall
/// the route leaves through, each monster the look-ahead credits the bomb with killing (two Stalfos of two hits each:
/// their health left; a Like-Like of nine takes the bomb's four and lives), scaled by `shaping_scale`; nothing while
/// off (0, the default), for a bomb laid elsewhere, for another action or without a kill. The visit's record
/// (`zelda::wall_fights::WallBombStats`, the chain's `wall_bomb_<field>`) holds when the first such bomb went down,
/// the monsters living then, what the bombs hit and killed, and when the wall opened. A beam's hit landing on the
/// laying step (observed) is the beam's: neither the term nor the record counts it as the bomb's.
#[test]
fn the_wall_bombs_kills_pay_when_named_and_the_visit_records_them() {
    use env::rewards::add_wall_bomb_kill;
    use zelda::wall_fights::{WallBombStats, WallEvent, look_ahead_hits, look_ahead_kills};
    let mut room = Ram::new().with(Var::Bombs, 3);
    room.enemy(3, enemy::STALFOS, 120, 93).enemy(4, enemy::STALFOS, 136, 93).enemy(5, enemy::LIKE_LIKE, 104, 93);
    room.0[tables::OBJ_HEALTH.0 + 3] = 0x20;
    room.0[tables::OBJ_HEALTH.0 + 4] = 0x20;
    room.0[tables::OBJ_HEALTH.0 + 5] = 0x90;
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let laid = predicted(step(&room, &placed, "BOMB N"), &[(3, 2), (4, 2), (5, 4)]);
    assert_eq!(look_ahead_kills(&laid), 2);
    let run = |value: f64, change: &Change, at_wall: bool, scale: f64| {
        let mut rewards = StepRewards::default();
        add_wall_bomb_kill(value, change, at_wall, scale, &mut rewards);
        rewards
    };
    let r = run(0.5, &laid, true, 1.0);
    assert_eq!(names(&r), ["reward-wall-bomb-kill"]);
    assert!(approx(value(&r, "reward-wall-bomb-kill"), 1.0));
    assert!(approx(value(&run(0.5, &laid, true, 0.5), "reward-wall-bomb-kill"), 0.5));
    assert!(run(0.0, &laid, true, 1.0).is_empty(), "off");
    assert!(run(0.5, &laid, false, 1.0).is_empty(), "a bomb laid elsewhere");
    let hurt_only = predicted(step(&room, &placed, "BOMB N"), &[(5, 4)]);
    assert!(run(0.5, &hurt_only, true, 1.0).is_empty(), "no kill");
    let swing = hits(step(&room, &room, "SWORD N"), &[(3, 2)]);
    assert!(run(0.5, &swing, true, 1.0).is_empty(), "no bomb placed");
    assert!(env::rewards::REWARD_TERMS.contains(&"reward-wall-bomb-kill"));

    // The bomb went down 5 frames before its 8-frame step ended: frame 96 + 8 - 5 of the visit.
    let at = |laid: bool, opened: bool| WallEvent { laid, age: if laid { 5 } else { 0 }, opened };
    let mut stats = WallBombStats::default();
    stats.update(&step(&room, &room, "MOVE N 8"), at(false, false), 88);
    assert_eq!(stats, WallBombStats::default());
    stats.update(&laid, at(true, false), 96);
    stats.update(&swing, at(false, false), 104);
    stats.update(&step(&placed, &placed, "WAIT N 8"), at(false, true), 176);
    assert_eq!(
        stats,
        WallBombStats { laid: 1, laid_frame: 99, laid_alive: 3, hits: 3, kills: 2, opened: 1, open_frame: 184 }
    );
    // A second bomb at the wall (the first missed it) counts; the first one's frame and the first opening stand.
    stats.update(&hurt_only, at(true, true), 300);
    assert_eq!((stats.laid, stats.laid_frame, stats.hits, stats.kills, stats.open_frame), (2, 99, 4, 2, 184));
    let names: Vec<&str> = stats.fields().iter().map(|&(name, _)| name).collect();
    assert_eq!(names, ["laid", "laid_frame", "laid_alive", "hits", "kills", "opened", "open_frame"]);

    // A beam lands on the laying step and kills the Like-Like (observed): the bomb's hits are its own look-ahead's,
    // the two Stalfos (2.0.3.0: `Change::credit`).
    let beam = hits(step(&room, &placed, "BOMB N"), &[(5, 9)]);
    let beam = prediction(beam, AnimationKind::Bomb1, &[(3, 2), (4, 2)], &[3, 4], &[]);
    assert_eq!(look_ahead_hits(&beam).collect::<Vec<_>>(), [(3, 2), (4, 2)]);
    assert!(approx(value(&run(0.5, &beam, true, 1.0), "reward-wall-bomb-kill"), 1.0), "two kills, not three");
    let mut stats = WallBombStats::default();
    stats.update(&beam, at(true, false), 0);
    assert_eq!((stats.hits, stats.kills), (2, 2));
}

// --- the look-ahead's settlement (2.0.3.0) ---

/// Scores `change` with `critic` and prices the look-ahead's predictions it records as training does
/// (`env::rewards::price_predictions` on the critic as it was before the step): the step's rewards and the prices.
fn fire(critic: &mut GameplayCritic, change: &Change) -> (StepRewards, Vec<(u64, env::critic::Price)>) {
    fire_with(critic, change, |_, _| {})
}

/// [`fire`] with `extras` adding the terms the env adds outside the critic (`reward.wall_bomb_kill`).
fn fire_with(
    critic: &mut GameplayCritic,
    change: &Change,
    extras: impl Fn(&Change, &mut StepRewards),
) -> (StepRewards, Vec<(u64, env::critic::Price)>) {
    let before = critic.clone();
    let mut r = critique(critic, change);
    extras(change, &mut r);
    let prices = env::rewards::price_predictions(change, r.value(), 1.0, |without| {
        let mut again = critique(&mut before.clone(), without);
        extras(without, &mut again);
        Ok(again.value())
    })
    .unwrap();
    critic.set_prices(prices.clone());
    (r, prices)
}

/// A WAIT on `ram` that settles `settled` (their weapons ended in it).
fn settle(ram: &Ram, settled: Vec<Settlement>) -> Change {
    let mut c = step(ram, ram, "WAIT 8");
    c.credit.settled = settled;
    c
}

fn settled(id: u64, weapon: AnimationKind, credited: &[(u8, i32)], unlanded: &[u8]) -> Settlement {
    Settlement {
        id,
        weapon: Some(weapon),
        credited: credited.to_vec(),
        unlanded: unlanded.to_vec(),
        ..Default::default()
    }
}

/// 2.0.3.0 (the owner, Dec 4; Bombs68's 5x24 seed 574): a bomb whose look-ahead sees the small Digdogger (8 HP) in its
/// blast is paid +1.00 when laid (boss-hit 1.0 + bomb-hit 0.5 − 0.25, clamped), priced +1.25. A swing then lands 8
/// frames before the blast: its hit is held for the bomb (`zelda::ledger`: observed, not credited) and pays nothing,
/// not even the miss. The blast finds him flashing: the bomb settles spoiled, −1.25 taken back and −0.25 on top, so
/// the bomb nets −0.50 and the swing 0. Landed, the bomb keeps its +1.00; killed first by the sword, its credit is
/// taken back without the penalty.
#[test]
fn a_spoiled_bomb_nets_minus_half_and_its_swing_nothing() {
    let mut room = Ram::new().with(Var::Bombs, 3);
    room.enemy(2, enemy::DIGDOGGER_CHILD, 40, 60);
    room.0[tables::OBJ_HEALTH.0 + 2] = 0x80;
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let bomb = predicted(step(&room, &placed, "BOMB N"), &[(2, 4)]);
    let id = bomb.credit.predictions[0].id;
    let mut spoiled = critic();
    let (laid, prices) = fire(&mut spoiled, &bomb);
    assert!(approx(laid.value(), REWARD_MAXIMUM), "{:?}", names(&laid));
    assert!(prices.len() == 1 && approx(prices[0].1.whole, 1.25), "{prices:?}");
    let mut swing = step(&placed, &placed, "SWORD N");
    swing.observed.enemies_hit = vec![(2, 1)];
    let swung = critique(&mut spoiled, &swing);
    assert!(swung.is_empty(), "{:?}", names(&swung));
    let end = critique(&mut spoiled, &settle(&placed, vec![settled(id, AnimationKind::Bomb1, &[(2, 4)], &[2])]));
    assert_eq!(names(&end), ["penalty-unlanded-credit", "penalty-bomb-spoiled"]);
    assert!(approx(value(&end, "penalty-unlanded-credit"), -1.25));
    assert!(approx(value(&end, "penalty-bomb-spoiled"), -env::critic::BOMB_SPOILED_PENALTY));
    assert!(approx(laid.value() + swung.value() + end.value(), -0.5));

    let mut landed = critic();
    let (laid, _) = fire(&mut landed, &bomb);
    let end = critique(&mut landed, &settle(&placed, vec![settled(id, AnimationKind::Bomb1, &[(2, 4)], &[])]));
    assert!(end.is_empty() && approx(laid.value(), 1.0));

    let mut first = critic();
    fire(&mut first, &bomb);
    let mut killed = settled(id, AnimationKind::Bomb1, &[(2, 4)], &[2]);
    killed.killed_first = vec![2];
    let end = critique(&mut first, &settle(&placed, vec![killed]));
    assert_eq!(names(&end), ["penalty-unlanded-credit"]);
    assert!(approx(end.value(), -1.25));
}

/// A SWORD step on `ram` whose swing spoiled bomb prediction `id`'s `charged` targets (2.0.6.0: `Credit::spoiled`,
/// what `Change::relook` reports).
fn spoiling_swing(ram: &Ram, id: u64, charged: &[u8], wall: bool) -> Change {
    let mut c = step(ram, ram, "SWORD N");
    c.observed.enemies_hit = vec![(charged[0], 1)];
    c.credit.spoiled = vec![EarlySpoil { id, charged: charged.to_vec(), wall }];
    c
}

/// 2.0.6.0 (the owner, Dec 19: "a spoiling swing is charged on the swing step itself"; `docs/bomb-proximity.md` §8):
/// the bomb of `a_spoiled_bomb_nets_minus_half_and_its_swing_nothing`, its swing judged spoiling on its own step. The
/// swing step is charged the take-back and the penalty; the settlement charges nothing more, so the bomb nets −0.50
/// as before. A charged target that lands after all is paid back, the bomb ends at its landed +1.00; killed first
/// after the charge, or cut short, the early charge stands; `clear()` forgets it.
#[test]
fn a_spoiling_swing_is_charged_on_its_step_and_the_settlement_not_again() {
    let mut room = Ram::new().with(Var::Bombs, 3);
    room.enemy(2, enemy::DIGDOGGER_CHILD, 40, 60);
    room.0[tables::OBJ_HEALTH.0 + 2] = 0x80;
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let bomb = predicted(step(&room, &placed, "BOMB N"), &[(2, 4)]);
    let id = bomb.credit.predictions[0].id;
    let charged = |unlanded: &[u8]| Settlement { charged: vec![2], ..settled(id, AnimationKind::Bomb1, &[(2, 4)], unlanded) };

    let mut spoiled = critic();
    let (laid, _) = fire(&mut spoiled, &bomb);
    let swung = critique(&mut spoiled, &spoiling_swing(&placed, id, &[2], false));
    assert_eq!(names(&swung), ["penalty-unlanded-credit", "penalty-bomb-spoiled"]);
    assert!(approx(value(&swung, "penalty-unlanded-credit"), -1.25));
    assert!(approx(value(&swung, "penalty-bomb-spoiled"), -env::critic::BOMB_SPOILED_PENALTY));
    let end = critique(&mut spoiled, &settle(&placed, vec![charged(&[2])]));
    assert!(end.is_empty(), "the settlement charges nothing again: {:?}", names(&end));
    assert!(approx(laid.value() + swung.value() + end.value(), -0.5));

    // A second judgement of the same target (a later swing) charges nothing more.
    let mut twice = critic();
    fire(&mut twice, &bomb);
    critique(&mut twice, &spoiling_swing(&placed, id, &[2], false));
    assert!(critique(&mut twice, &spoiling_swing(&placed, id, &[2], false)).is_empty());

    // It lands after all: everything comes back, the bomb keeps its +1.00.
    let mut back = critic();
    let (laid, _) = fire(&mut back, &bomb);
    let swung = critique(&mut back, &spoiling_swing(&placed, id, &[2], false));
    let end = critique(&mut back, &settle(&placed, vec![charged(&[])]));
    assert!(approx(value(&end, "penalty-unlanded-credit"), 1.25) && approx(value(&end, "penalty-bomb-spoiled"), 0.25));
    assert!(approx(laid.value() + swung.value() + end.value(), 1.0));

    // Killed first by another weapon after the charge: the take-back is the same, the penalty stands.
    let mut first = critic();
    fire(&mut first, &bomb);
    critique(&mut first, &spoiling_swing(&placed, id, &[2], false));
    let end = critique(&mut first, &settle(&placed, vec![Settlement { killed_first: vec![2], ..charged(&[2]) }]));
    assert!(end.is_empty(), "{:?}", names(&end));

    // Cut short (Link left the room before the blast): nothing comes back.
    let mut gone = critic();
    fire(&mut gone, &bomb);
    critique(&mut gone, &spoiling_swing(&placed, id, &[2], false));
    let end = critique(&mut gone, &settle(&placed, vec![Settlement { cut_short: true, ..charged(&[2]) }]));
    assert!(end.is_empty(), "{:?}", names(&end));

    // `clear()` (a load) forgets the early charge with the prices: a fresh price settles as today.
    let mut cleared = critic();
    fire(&mut cleared, &bomb);
    critique(&mut cleared, &spoiling_swing(&placed, id, &[2], false));
    cleared.clear();
    fire(&mut cleared, &bomb);
    let end = critique(&mut cleared, &settle(&placed, vec![settled(id, AnimationKind::Bomb1, &[(2, 4)], &[2])]));
    assert!(approx(end.value(), -1.5), "{:?}", names(&end));
}

/// 2.0.6.0 (`docs/bomb-proximity.md` §8.3): a bomb on two Digdogger children, its targets spoiled by two swings in
/// turn: the two early take-backs sum to the pair's joint price (the whole, `Price::of`), the penalty once, the
/// settlement nothing. A swing step that charges one bomb early while another settles spoiled sums both into one
/// outcome a name.
#[test]
fn two_swings_charge_the_joint_price_and_one_step_sums_its_charges() {
    let mut room = Ram::new().with(Var::Bombs, 3);
    room.enemy(2, enemy::DIGDOGGER_CHILD, 40, 60);
    room.enemy(3, enemy::DIGDOGGER_CHILD, 60, 60);
    room.0[tables::OBJ_HEALTH.0 + 2] = 0x80;
    room.0[tables::OBJ_HEALTH.0 + 3] = 0x80;
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let bomb = predicted(step(&room, &placed, "BOMB N"), &[(2, 4), (3, 4)]);
    let id = bomb.credit.predictions[0].id;
    let mut c = critic();
    let (_, prices) = fire(&mut c, &bomb);
    let whole = prices[0].1.whole;
    let one = critique(&mut c, &spoiling_swing(&placed, id, &[2], false));
    let two = critique(&mut c, &spoiling_swing(&placed, id, &[2, 3], false));
    // At the clamp a single target's price may be 0 (the other's hit keeps the step there): the pair's is the whole.
    let back = |r: &StepRewards| r.get("penalty-unlanded-credit").map_or(0.0, |o| o.value);
    assert!(whole > 0.0 && approx(back(&one) + back(&two), -whole), "{whole} {:?}", prices[0].1);
    assert_eq!(names(&two), ["penalty-unlanded-credit"], "the penalty once a bomb");
    let both = Settlement { charged: vec![2, 3], ..settled(id, AnimationKind::Bomb1, &[(2, 4), (3, 4)], &[2, 3]) };
    assert!(critique(&mut c, &settle(&placed, vec![both])).is_empty());

    // One bomb charged early on the step another settles spoiled: one outcome a name, both charges in it.
    let single = predicted(step(&room, &placed, "BOMB N"), &[(2, 4)]);
    let mut c = critic();
    fire(&mut c, &single);
    let mut second = predicted(step(&room, &placed, "BOMB N"), &[(3, 4)]);
    second.credit.predictions[0].id = 7;
    second.credit.predictions[0].weapon = Some(AnimationKind::Bomb2);
    fire(&mut c, &second);
    let mut swing = spoiling_swing(&placed, single.credit.predictions[0].id, &[2], false);
    swing.credit.settled = vec![settled(7, AnimationKind::Bomb2, &[(3, 4)], &[3])];
    let r = critique(&mut c, &swing);
    assert_eq!(names(&r), ["penalty-unlanded-credit", "penalty-bomb-spoiled"]);
    assert!(approx(value(&r, "penalty-bomb-spoiled"), -2.0 * env::critic::BOMB_SPOILED_PENALTY));
}

/// 2.0.6.0: a wall bomb spoiled by a swing is charged its kill credit and the wall's reduced penalty on the swing
/// step; the wall's own pay is no part of it, and the settlement where the wall opened charges nothing more.
#[test]
fn a_spoiled_wall_bomb_charges_the_walls_penalty_early() {
    let mut room = Ram::new().with(Var::Bombs, 3);
    room.enemy(2, enemy::DIGDOGGER_CHILD, 40, 60);
    room.0[tables::OBJ_HEALTH.0 + 2] = 0x80;
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let bomb = predicted(step(&room, &placed, "BOMB N"), &[(2, 4)]);
    let id = bomb.credit.predictions[0].id;
    let mut c = critic();
    fire(&mut c, &bomb);
    let swung = critique(&mut c, &spoiling_swing(&placed, id, &[2], true));
    assert!(approx(value(&swung, "penalty-bomb-spoiled"), -env::critic::WALL_BOMB_SPOILED_PENALTY));
    assert!(!names(&swung).contains(&"reward-opened-bomb-wall"));
    let opened = Settlement { charged: vec![2], opened_wall: true, ..settled(id, AnimationKind::Bomb1, &[(2, 4)], &[2]) };
    assert!(critique(&mut c, &settle(&placed, vec![opened])).is_empty());
}

/// 2.0.4.0, W1 (the owner, Dec 8: a real cost for a wasted bomb, "don't go completely overboard"): a weapon bomb laid
/// with a monster in the room and no hit predicted, whose blast ends having hurt nothing, pays `penalty-bomb-wasted`
/// on the step its blast ends: a third of a wall's pay while Link holds no more of his own than the route still needs
/// (with `penalty-bomb-used` −0.50, as a spoiled bomb nets). Nothing when its blast hurt a monster, when Link holds
/// more than the route needs, with no monster in the room (the efficacy mask's case), for a predicted hit (the spoil
/// prices that miss), the 10th damage-free kill's try, a `bomb_weapon` room's bomb, or a bomb still burning when Link
/// leaves the room.
#[test]
fn a_wasted_bomb_costs_a_third_of_a_wall_while_the_route_needs_it() {
    use env::critic::WASTED_BOMB_SCALE;
    let wasted = -WASTED_BOMB_SCALE * REWARD_LARGE;
    assert!(approx(wasted, -0.25));
    let mut room = Ram::new().with(Var::Bombs, 3);
    room.enemy(3, enemy::STALFOS, 40, 60);
    let at = |r: &Ram, state: u8| r.with(Var::BombOrFlameAnimation, state).with(Var::Bombs, 2);
    let need = |own: i32, ahead: i32| Objective { own_bombs: own, bombs_ahead: ahead, ..objective(&[EAST]) };
    // The BOMB step, the fuse into the blast, the blast's end (hurting slot 3 or not); the rewards of each.
    let play = |o: &Objective, laid: Change, room: &Ram, hurt: bool| -> Vec<StepRewards> {
        let mut end = step(&at(room, 0x13), &at(room, 0x14), "WAIT 8");
        if hurt {
            end.observed.blast_bombs = zelda::ledger::weapon_bit(zelda::ledger::BOMB_1);
        }
        let mut c = critic();
        [laid, step(&at(room, 0x12), &at(room, 0x13), "WAIT 8"), end]
            .iter()
            .map(|change| critique_with(&mut c, change, o, None, 0))
            .collect()
    };
    let lay = |room: &Ram| step(room, &at(room, 0x12), "BOMB N");
    let r = play(&need(3, 5), lay(&room), &room, false);
    assert_eq!(names(&r[0]), ["penalty-bomb-used"]);
    assert!(r[1].is_empty(), "{:?}", names(&r[1]));
    assert_eq!(names(&r[2]), ["penalty-bomb-wasted"]);
    assert!(approx(value(&r[2], "penalty-bomb-wasted"), wasted));
    assert!(approx(r[0].value() + r[2].value(), -0.5), "as a spoiled bomb nets");
    assert!(env::rewards::is_unclamped("penalty-bomb-wasted"));
    // Exactly as many as the route needs: the next one it misses.
    assert_eq!(names(&play(&need(3, 3), lay(&room), &room, false)[2]), ["penalty-bomb-wasted"]);
    let silent = |r: &[StepRewards], why: &str| {
        assert!(r.iter().all(|s| !s.contains("penalty-bomb-wasted")), "{why}: {:?}", r.iter().map(names).collect::<Vec<_>>());
    };
    silent(&play(&need(3, 5), lay(&room), &room, true), "the blast hurt a monster");
    silent(&play(&need(4, 3), lay(&room), &room, false), "more than the route needs");
    silent(&play(&need(3, 5), lay(&room), &room, false)[..2], "still burning");
    let empty = Ram::new().with(Var::Bombs, 3);
    silent(&play(&need(3, 5), lay(&empty), &empty, false), "no monster: the efficacy mask's case");
    silent(&play(&need(3, 5), predicted(lay(&room), &[(3, 1)]), &room, false), "a predicted hit: the spoil's");
    let tenth = room.with(Var::HelpDropCount, 9);
    silent(&play(&need(3, 5), lay(&tenth), &tenth, false), "the 10th kill's try");
    let mut dodongo = room.room(MapLocation::new(2, 0x0e, false));
    dodongo.enemy(3, enemy::DODONGO, 40, 60);
    assert!(MAP.bomb_weapon(MapLocation::new(2, 0x0e, false)));
    silent(&play(&need(3, 5), lay(&dodongo), &dodongo, false), "a bomb_weapon room");
    // A Dodongo outside a `bomb_weapon` room (7:0x0c's three): his stun and his swallow cost no HP.
    let mut crossing = room.clone();
    crossing.enemy(4, enemy::DODONGO2, 160, 100);
    silent(&play(&need(3, 5), lay(&crossing), &crossing, false), "a Dodongo in the room");
    // Link leaves under the fuse: the next room's blast end is not this bomb's.
    let mut c = critic();
    let o = need(3, 5);
    critique_with(&mut c, &lay(&room), &o, None, 0);
    let left = critique_with(&mut c, &step(&at(&room, 0x12), &at(&room.room(EAST), 0x12), "MOVE E 8"), &o, None, 0);
    let after = critique_with(&mut c, &step(&at(&room.room(EAST), 0x13), &at(&room.room(EAST), 0x14), "WAIT 8"), &o, None, 0);
    silent(&[left, after], "left the room");
    // A new episode forgets the watch.
    let mut c = critic();
    critique_with(&mut c, &lay(&room), &o, None, 0);
    c.clear();
    silent(&[critique_with(&mut c, &step(&at(&room, 0x13), &at(&room, 0x14), "WAIT 8"), &o, None, 0)], "cleared");
    // Link dies under the fuse: no blast, no price (the slot empties at the game over).
    let mut c = critic();
    critique_with(&mut c, &lay(&room), &o, None, 0);
    let dead = at(&room, 0).with(Var::Mode, 17);
    silent(&[critique_with(&mut c, &step(&at(&room, 0x12), &dead, "WAIT 8"), &o, None, 0)], "Link died");
    // The price is the one read when the bomb was laid, whatever the route needs by the blast's end.
    let mut c = critic();
    critique_with(&mut c, &lay(&room), &o, None, 0);
    let end = critique_with(&mut c, &step(&at(&room, 0x13), &at(&room, 0x14), "WAIT 8"), &need(3, 0), None, 0);
    assert!(approx(value(&end, "penalty-bomb-wasted"), wasted));
    // Per slot: a second bomb in `$11` while the first blasts in `$10`. The first's blast hurts (its bit), the
    // second's ends on a step that sets only `$10`'s bit: the second is the one wasted, once.
    let two = |a: u8, b: u8| at(&room, a).with(Var::BombOrFlameAnimation2, b);
    let bit = |slot: u8| zelda::ledger::weapon_bit(slot);
    let mut c = critic();
    critique_with(&mut c, &lay(&room), &o, None, 0);
    let second = critique_with(&mut c, &step(&at(&room, 0x13), &two(0x13, 0x12), "BOMB N"), &o, None, 0);
    assert_eq!(names(&second), ["penalty-bomb-used"]);
    let mut first_end = step(&two(0x13, 0x12), &two(0x14, 0x12), "WAIT 8");
    first_end.observed.blast_bombs = bit(zelda::ledger::BOMB_1);
    silent(&[critique_with(&mut c, &first_end, &o, None, 0)], "the first bomb hurt");
    silent(&[critique_with(&mut c, &step(&two(0x14, 0x12), &two(0, 0x13), "WAIT 8"), &o, None, 0)], "burning");
    let mut second_end = step(&two(0, 0x13), &two(0, 0x14), "WAIT 8");
    second_end.observed.blast_bombs = bit(zelda::ledger::BOMB_1);
    let r = critique_with(&mut c, &second_end, &o, None, 0);
    assert_eq!((names(&r), r.get("penalty-bomb-wasted").map(|o| o.count)), (vec!["penalty-bomb-wasted"], Some(1)));
}

/// Audit79's check 1 (route-po seed 779, visit 8, 7x1c, BOMB at 77964: two of three unlanded, nothing taken back): a
/// bomb credited three Stalfos, two of which never land. Each alone was worth nothing to the clamped step (the other
/// two kept it at +1), but together they were: the take-back is their joint price, the step with all three minus the
/// step with the one that landed (until then the sum of the single prices, 0).
#[test]
fn two_unlanded_entries_are_taken_back_at_their_joint_price() {
    let mut room = Ram::new().with(Var::Bombs, 3);
    for (slot, x) in [(2, 40), (3, 56), (4, 72)] {
        room.enemy(slot, enemy::STALFOS, x, 60);
    }
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let three = [(2, 1), (3, 1), (4, 1)];
    let bomb = predicted(step(&room, &placed, "BOMB N"), &three);
    let id = bomb.credit.predictions[0].id;
    let mut c = critic();
    let (laid, prices) = fire(&mut c, &bomb);
    let price = &prices[0].1;
    // Entries in credit order; a set by its bits: {3} 0b010, {4} 0b100, {3, 4} 0b110.
    assert_eq!(price.subsets.len(), 6);
    let sub = |bits: usize| price.subsets.iter().find(|s| s.0 == bits).unwrap().1;
    assert!(approx(sub(0b010), 0.0) && approx(sub(0b100), 0.0), "{price:?}");
    let one = critique(&mut critic(), &predicted(step(&room, &placed, "BOMB N"), &[(2, 1)]));
    let joint = laid.value() - one.value();
    assert!(joint > 0.0 && approx(sub(0b110), joint), "{joint} {price:?}");
    let end = critique(&mut c, &settle(&placed, vec![settled(id, AnimationKind::Bomb1, &three, &[3, 4])]));
    assert!(approx(value(&end, "penalty-unlanded-credit"), -joint), "{:?}", names(&end));
}

/// FableReward82 P3: a prediction of more than [`env::rewards::PRICED_SUBSET_ENTRIES`] entries is priced whole and
/// per single entry (n + 1 scorings, not 2ⁿ − 1); a part that lands takes back the sum of the singles of what didn't,
/// at most the whole.
#[test]
fn a_prediction_of_many_entries_is_priced_by_its_singles() {
    let mut room = Ram::new().with(Var::Bombs, 3);
    let slots: Vec<u8> = (1..=7).collect();
    for &slot in &slots {
        room.enemy(usize::from(slot), enemy::STALFOS, 24 + 16 * slot, 60);
    }
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let all: Vec<(u8, i32)> = slots.iter().map(|&s| (s, 1)).collect();
    let bomb = predicted(step(&room, &placed, "BOMB N"), &all);
    let id = bomb.credit.predictions[0].id;
    let mut c = critic();
    let (_, prices) = fire(&mut c, &bomb);
    let price = &prices[0].1;
    assert_eq!(price.subsets.iter().map(|s| s.0).collect::<Vec<_>>(), (0..7).map(|i| 1usize << i).collect::<Vec<_>>());
    let singles: f64 = price.subsets[..2].iter().map(|s| s.1).sum();
    let end = critique(&mut c, &settle(&placed, vec![settled(id, AnimationKind::Bomb1, &all, &[1, 2])]));
    let expected = singles.min(price.whole).max(0.0);
    assert!(approx(-end.get("penalty-unlanded-credit").map_or(0.0, |o| o.value), expected), "{price:?}");
}

/// FableReward82 P3: with shaping off every prediction is still priced (0), so a settlement always finds its price;
/// one that finds none is an error, not a silent 0.
#[test]
fn every_prediction_is_priced_and_an_unpriced_one_is_an_error() {
    let mut room = Ram::new().with(Var::Bombs, 3);
    room.enemy(2, enemy::STALFOS, 40, 60);
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let bomb = predicted(step(&room, &placed, "BOMB N"), &[(2, 1)]);
    let prices = env::rewards::price_predictions(&bomb, 0.5, 0.0, |_| unreachable!()).unwrap();
    assert_eq!(prices, vec![(bomb.credit.predictions[0].id, env::critic::Price::default())]);
    let ends = settle(&placed, vec![settled(99, AnimationKind::Bomb1, &[(2, 1)], &[2])]);
    assert_eq!(critic().unpriced(&ends), Some(99));
}

/// 2.0.3.0 (the owner: "It's ok if a sword beam doesn't hit [...] Negate the reward"): a shot's predicted hit that
/// never lands is taken back exactly, outside the step's clamp (here a step already at −1 from a hit to Link). A
/// boomerang's predicted stun that never happens is taken back too, and the monster is no longer marked paid: a real
/// stun of it later pays.
#[test]
fn an_unlanded_shot_or_stun_is_taken_back_exactly_outside_the_clamp() {
    let mut room = Ram::new();
    room.enemy(3, enemy::STALFOS, 40, 60);
    let fired = room.with(Var::BeamAnimation, 16);
    let shot = predicted(step(&room, &fired, "SWORD N"), &[(3, 1)]);
    let id = shot.credit.predictions[0].id;
    let mut c = critic();
    let (paid, prices) = fire(&mut c, &shot);
    let price = prices[0].1.whole;
    // The step with the shot's hit minus the step without it (where the swing would have been a miss).
    assert!(price > 0.0 && price >= paid.value(), "{:?} {price}", names(&paid));
    let hurt = fired.with(Var::HeartsAndContainers, 0x20);
    let mut end = step(&fired, &hurt, "WAIT 8");
    end.credit.settled = vec![settled(id, AnimationKind::Beams, &[(3, 1)], &[3])];
    let r = critique(&mut c, &end);
    assert!(approx(value(&r, "penalty-unlanded-credit"), -price));
    assert!(approx(r.value(), -REWARD_MAXIMUM - price), "the clamp's −1, then the take-back: {}", r.value());

    let thrown = prediction(step(&room, &room, "BOOMERANG N"), AnimationKind::Boomerang, &[], &[], &[3]);
    let id = thrown.credit.predictions[0].id;
    let mut c = critic();
    let (paid, prices) = fire(&mut c, &thrown);
    assert!(approx(value(&paid, "reward-boomerang-stun"), REWARD_SMALL));
    let missed =
        Settlement { credited_stuns: vec![3], unlanded_stuns: vec![3], ..settled(id, AnimationKind::Boomerang, &[], &[]) };
    let r = critique(&mut c, &settle(&room, vec![missed]));
    assert!(prices[0].1.whole >= REWARD_SMALL && approx(r.value(), -prices[0].1.whole));
    let mut stun = step(&room, &room, "BOOMERANG N");
    stun.enemies_stunned = vec![3];
    stun.observed.enemies_stunned = vec![3];
    assert!(approx(value(&critique(&mut c, &stun), "reward-boomerang-stun"), REWARD_SMALL), "the real stun pays");
}

/// `change` as a split swing (action schema 5) whose turn landed on swing frame 5 (`turned`) or never did, with its
/// step's own hits (one point each, observed and credited) on the side each was on.
fn split_swing(change: Change, turned: bool, first: &[u8], second: &[u8]) -> Change {
    let landed: Vec<(u8, i32)> = first.iter().chain(second).map(|&slot| (slot, 1)).collect();
    let mut c = hits(change, &landed);
    c.split = Some(SplitSides {
        play: SplitPlay { turn: turned.then_some((5, 100)) },
        first: first.to_vec(),
        second: second.to_vec(),
    });
    c
}

/// docs/split-swing-design.md 2.5: a split pays `SPLIT_ONE_SIDE` of the plain swing's V per side hit, the first
/// inside the clamp, the second outside it; no side hit is the plain miss. V is the critic's branch: `reward-hit`'s
/// 0.25 with no shot flying, `reward-beam-hit`'s 0.5 with one. A Vire's splitting hit makes a side. The combat decay is
/// taken once for the step.
#[test]
fn a_split_swing_pays_its_share_of_the_hit_per_side() {
    // Stalfos 3 south of Link (the side a split N starts on), 4 north, both in melee range (no shot lined up).
    let mut base = Ram::new();
    base.enemy(3, enemy::STALFOS, 120, 161).enemy(4, enemy::STALFOS, 120, 121);
    let swing = |first: &[u8], second: &[u8]| split_swing(step(&base, &base, "SWORD N SPLIT"), true, first, second);
    let share = SPLIT_ONE_SIDE * REWARD_SMALL;
    let one_side: [(&[u8], &[u8]); 2] = [(&[3], &[]), (&[], &[4])];
    for (first, second) in one_side {
        let one = critique(&mut critic(), &swing(first, second));
        assert_eq!(names(&one), ["reward-split-swing-hit"], "{first:?} {second:?}");
        assert!(approx(value(&one, "reward-split-swing-hit"), 0.2125) && approx(share, 0.2125));
    }
    let both = critique(&mut critic(), &swing(&[3], &[4]));
    assert_eq!(names(&both), ["reward-split-swing-hit", "reward-split-swing-second"]);
    assert!(approx(value(&both, "reward-split-swing-second"), share) && approx(both.value(), 0.425));
    let unclamped = env::rewards::is_unclamped;
    assert!(unclamped("reward-split-swing-second") && !unclamped("reward-split-swing-hit"));
    assert_eq!(names(&critique(&mut critic(), &swing(&[], &[]))), ["penalty-attack-miss"]);
    // The plain swing's hit: V.
    let plain = critique(&mut critic(), &hits(step(&base, &base, "SWORD N"), &[(4, 1)]));
    assert_eq!(names(&plain), ["reward-hit"]);
    // A shot flying after a BEAMS split: V is 0.5.
    let flying = base.with(Var::BeamAnimation, 16);
    let beam = critique(&mut critic(), &split_swing(step(&base, &flying, "BEAMS N SPLIT"), true, &[3], &[4]));
    assert_eq!(names(&beam), ["reward-split-swing-hit", "reward-split-swing-second"]);
    assert!(approx(value(&beam, "reward-split-swing-hit"), 0.425) && approx(beam.value(), 0.85));
    // A Vire the blade splits (two hearts, one point) counts for its side.
    let mut vire = base.clone();
    vire.enemy(2, enemy::VIRE, 120, 161);
    vire.0[tables::OBJ_HEALTH.0 + 2] = 0x20;
    let r = critique(&mut critic(), &split_swing(step(&vire, &vire, "SWORD N SPLIT"), true, &[2], &[4]));
    assert_eq!(names(&r), ["reward-split-swing-hit", "reward-split-swing-second"]);
    // Past the room's threshold both shares are halved: one combat event for the step.
    let mut c = critic();
    for _ in 0..=COMBAT_DECAY_THRESHOLD {
        critique(&mut c, &hits(step(&base, &base, "SWORD N"), &[(3, 1)]));
    }
    let decayed = critique(&mut c, &swing(&[3], &[4]));
    assert!(approx(value(&decayed, "reward-split-swing-hit"), share * 0.5));
    assert!(approx(value(&decayed, "reward-split-swing-second"), share * 0.5));
    // A hit an earlier step owns (an earlier beam's or bomb's landing during the split, discounted out of
    // `enemies_hit`) is seen but makes no side: the split pays what a plain swing would, nothing.
    let mut owned = swing(&[3], &[]);
    owned.enemies_hit.clear();
    assert!(critique(&mut critic(), &owned).is_empty(), "an owned hit pays the split nothing");
}

/// docs/split-swing-design.md 2.5, the take-back: a BEAMS split whose blade hits the side it started on (Stalfos 4,
/// south) and whose shot's look-ahead predicts a hit on the side it ends on (Stalfos 3, north, two hearts: no kill)
/// pays 1.7 V (V = `reward-beam-hit`'s 0.5), the second side outside the clamp; the prediction is priced 0.85 V, the
/// second side, and taken back whole when its hit never lands. A shot whose turn never landed left the first way
/// (south): its hit counts for the first side, already paid, and it is no timed shot at the Stalfos north.
#[test]
fn a_split_swings_predicted_second_side_is_taken_back_whole() {
    let mut room = Ram::new();
    room.enemy(3, enemy::STALFOS, 120, 96).enemy(4, enemy::STALFOS, 120, 161);
    room.0[tables::OBJ_HEALTH.0 + 3] = 0x20;
    let fired = room.with(Var::BeamAnimation, 16);
    let shot = predicted(split_swing(step(&room, &fired, "BEAMS N SPLIT"), true, &[4], &[]), &[(3, 1)]);
    let id = shot.credit.predictions[0].id;
    let mut c = critic();
    let (paid, prices) = fire(&mut c, &shot);
    let share = SPLIT_ONE_SIDE * REWARD_MEDIUM;
    assert_eq!(names(&paid), ["reward-split-swing-hit", "reward-split-swing-second", "reward-beam-timed"]);
    assert!(approx(value(&paid, "reward-split-swing-hit"), share));
    assert!(approx(value(&paid, "reward-split-swing-second"), share));
    assert!(approx(share, 0.425) && approx(prices[0].1.whole, share), "{prices:?}");
    let r = critique(&mut c, &settle(&fired, vec![settled(id, AnimationKind::Beams, &[(3, 1)], &[3])]));
    assert!(approx(value(&r, "penalty-unlanded-credit"), -share));

    let back = predicted(split_swing(step(&room, &fired, "BEAMS N SPLIT"), false, &[4], &[]), &[(3, 1)]);
    let (paid, prices) = fire(&mut critic(), &back);
    assert_eq!(names(&paid), ["reward-split-swing-hit"]);
    assert!(approx(value(&paid, "reward-split-swing-hit"), share) && approx(prices[0].1.whole, 0.0), "{prices:?}");
}

/// 2.0.5.1 (the owner, Dec 15: ".6 instead of .85 for a single sided hit [...] 2x a single hit of the appropriate
/// kind"): `reward.split_one_side` / `reward.split_both` set the price, loaded through `GameplayCritic::for_config`.
/// At 0.6 / 2.0 a one-sided split pays 0.6 V and a two-sided one 2.0 V (0.6 V inside the clamp, 1.4 V outside), V
/// the sword's 0.25 or, with the shot flying, the beam's 0.5; a predicted second side that never lands takes back its
/// 1.4 V. Unnamed, the task pays today's 0.85 V and 1.7 V to the bit.
#[test]
fn the_split_swings_price_is_the_tasks() {
    let task = |reward: &str| {
        let yaml = format!("name: t\nrooms: ['(1, 0x44)']\nsuccess: [exit-correct]\n{reward}");
        GameplayCritic::for_config(&SpecialistConfig::from_yaml(&yaml, "t.yaml", None).unwrap()).unwrap()
    };
    let priced = || task("reward: {pbrs: false, split_one_side: 0.6, split_both: 2.0}\n");
    let mut base = Ram::new();
    base.enemy(3, enemy::STALFOS, 120, 161).enemy(4, enemy::STALFOS, 120, 121);
    let flying = base.with(Var::BeamAnimation, 16);
    let sword = |first: &[u8], second: &[u8]| split_swing(step(&base, &base, "SWORD N SPLIT"), true, first, second);
    let beam = |first: &[u8], second: &[u8]| split_swing(step(&base, &flying, "BEAMS N SPLIT"), true, first, second);
    for (swing, v) in [(&sword as &dyn Fn(&[u8], &[u8]) -> Change, REWARD_SMALL), (&beam, REWARD_MEDIUM)] {
        for (first, second) in [(&[3u8][..], &[][..]), (&[], &[4])] {
            let one = critique(&mut priced(), &swing(first, second));
            assert_eq!(names(&one), ["reward-split-swing-hit"], "{first:?} {second:?}");
            assert!(approx(one.value(), 0.6 * v), "{} against {}", one.value(), 0.6 * v);
        }
        let both = critique(&mut priced(), &swing(&[3], &[4]));
        assert_eq!(names(&both), ["reward-split-swing-hit", "reward-split-swing-second"]);
        assert!(approx(value(&both, "reward-split-swing-hit"), 0.6 * v));
        assert!(approx(value(&both, "reward-split-swing-second"), 1.4 * v));
        assert!(approx(both.value(), 2.0 * v), "{} against {}", both.value(), 2.0 * v);

        // Unnamed: today's figures exactly (0.85 V per side, as `SPLIT_SWING_SHARE` × V × decay paid them).
        let today = 0.85 * v * 1.0;
        let one = critique(&mut task(""), &swing(&[3], &[]));
        assert_eq!(value(&one, "reward-split-swing-hit"), today);
        let both = critique(&mut task(""), &swing(&[3], &[4]));
        assert_eq!(value(&both, "reward-split-swing-hit"), today);
        assert_eq!(value(&both, "reward-split-swing-second"), today);
        assert!(SPLIT_ONE_SIDE == 0.85 && SPLIT_BOTH == 1.7 && SPLIT_BOTH - SPLIT_ONE_SIDE == SPLIT_ONE_SIDE);
    }

    // The take-back: a BEAMS split whose blade hits the first side and whose shot is predicted to hit the second is
    // paid 2.0 V; the second side's 1.4 V is the prediction's price, taken back whole when it never lands.
    let mut room = Ram::new();
    room.enemy(3, enemy::STALFOS, 120, 96).enemy(4, enemy::STALFOS, 120, 161);
    room.0[tables::OBJ_HEALTH.0 + 3] = 0x20;
    let fired = room.with(Var::BeamAnimation, 16);
    let shot = predicted(split_swing(step(&room, &fired, "BEAMS N SPLIT"), true, &[4], &[]), &[(3, 1)]);
    let id = shot.credit.predictions[0].id;
    let mut c = priced();
    let (paid, prices) = fire(&mut c, &shot);
    assert!(approx(value(&paid, "reward-split-swing-hit"), 0.6 * REWARD_MEDIUM));
    assert!(approx(value(&paid, "reward-split-swing-second"), 1.4 * REWARD_MEDIUM));
    assert!(approx(prices[0].1.whole, 1.4 * REWARD_MEDIUM), "{prices:?}");
    let r = critique(&mut c, &settle(&fired, vec![settled(id, AnimationKind::Beams, &[(3, 1)], &[3])]));
    assert!(approx(value(&r, "penalty-unlanded-credit"), -1.4 * REWARD_MEDIUM));

    // Past the room's threshold both terms are halved, the combat decay taken once for the step.
    let mut c = priced();
    for _ in 0..=COMBAT_DECAY_THRESHOLD {
        critique(&mut c, &hits(step(&base, &base, "SWORD N"), &[(3, 1)]));
    }
    let decayed = critique(&mut c, &sword(&[3], &[4]));
    assert!(approx(value(&decayed, "reward-split-swing-hit"), 0.6 * REWARD_SMALL * 0.5));
    assert!(approx(value(&decayed, "reward-split-swing-second"), 1.4 * REWARD_SMALL * 0.5));

    // A share of 0 pays no term: `split_both` equal to `split_one_side` adds no second side, a one-side share of 0
    // no first.
    let mut flat = task("reward: {pbrs: false, split_one_side: 0.6, split_both: 0.6}\n");
    assert_eq!(names(&critique(&mut flat, &sword(&[3], &[4]))), ["reward-split-swing-hit"]);
    let mut second_only = task("reward: {pbrs: false, split_one_side: 0, split_both: 1}\n");
    assert_eq!(names(&critique(&mut second_only, &sword(&[3], &[4]))), ["reward-split-swing-second"]);
}

/// 2.0.3.0, the wall's bomb (the owner: "make sure it's not a negative reward there [...] Bomb -> push enemies away ->
/// miss = net negative. Bomb -> push enemies away -> hits wall = same reward for hitting the wall [...] Perhaps
/// slightly lower"): a bomb laid at the wall with a Stalfos in its look-ahead (and `reward.wall_bomb_kill` for it) is
/// priced with the kill term; spoiled, all of it is taken back. With the wall opened the spoil costs a quarter of the
/// wall's pay: the bomb nets +0.31 with the wall's +0.75, against +0.50 for a bomb at the wall with no monster near.
/// Without the wall, the spoiled bomb nets −0.50.
#[test]
fn the_walls_bomb_never_ends_negative_and_its_kill_term_is_taken_back() {
    use env::rewards::add_wall_bomb_kill;
    let mut room = Ram::new().with(Var::Bombs, 3);
    room.enemy(3, enemy::STALFOS, 40, 60);
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let bomb = predicted(step(&room, &placed, "BOMB N"), &[(3, 1)]);
    let id = bomb.credit.predictions[0].id;
    let wall_kill = |change: &Change, r: &mut StepRewards| add_wall_bomb_kill(0.25, change, true, 1.0, r);
    let wall_pay = REWARD_LARGE; // `reward-opened-bomb-wall`, on the step the wall opens
    let clean = -REWARD_SMALL + wall_pay;
    for opened in [true, false] {
        let mut c = critic();
        let (laid, prices) = fire_with(&mut c, &bomb, wall_kill);
        assert!(laid.contains("reward-wall-bomb-kill") && approx(laid.value(), 0.75), "{:?}", names(&laid));
        assert!(approx(prices[0].1.whole, 1.0), "the bomb's hit terms and its kill term");
        let mut s = settled(id, AnimationKind::Bomb1, &[(3, 1)], &[3]);
        s.opened_wall = opened;
        let end = critique(&mut c, &settle(&placed, vec![s]));
        assert!(approx(value(&end, "penalty-unlanded-credit"), -1.0));
        if opened {
            let net = laid.value() + end.value() + wall_pay;
            assert!(net > 0.0 && net < clean && approx(net, clean - env::critic::WALL_BOMB_SPOILED_PENALTY), "{net}");
        } else {
            assert!(approx(laid.value() + end.value(), -0.5));
        }
    }
}

/// 2.0.3.0 (the owner, Dec 4, "Manhandla: the bomb pays per hand killed"): a bomb whose look-ahead kills four hands
/// pays four `reward-manhandla-hand` outside the clamp, one hand one; the base pays nothing, by bomb or by sword (and
/// a sword on the base is no miss); a sword on a hand is a boss hit as before; the bomb costs −0.25 as always.
#[test]
fn manhandlas_bomb_pays_per_hand_and_the_base_nothing() {
    let mut room = Ram::new().with(Var::Bombs, 3);
    for (slot, x, y) in [(1, 80, 64), (2, 80, 96), (3, 64, 80), (4, 96, 80), (5, 80, 80)] {
        room.enemy(slot, enemy::MANHANDLA, x, y);
        room.0[tables::OBJ_HEALTH.0 + slot] = 0x40;
    }
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let bomb = |hits: &[(u8, i32)], kills: &[u8]| {
        let laid = prediction(step(&room, &placed, "BOMB N"), AnimationKind::Bomb1, hits, kills, &[]);
        critique(&mut critic(), &laid)
    };
    let four = bomb(&[(1, 4), (2, 4), (3, 4), (4, 4), (5, 4)], &[1, 2, 3, 4]);
    assert_eq!(names(&four), ["penalty-bomb-used", "reward-manhandla-hand"]);
    assert!(approx(four.value(), -REWARD_SMALL + 4.0 * env::critic::MANHANDLA_HAND_REWARD));
    let one = bomb(&[(1, 4), (5, 4)], &[1]);
    assert!(approx(one.value(), -REWARD_SMALL + env::critic::MANHANDLA_HAND_REWARD));
    assert!(four.value() > one.value() + 2.0);
    let base = bomb(&[(5, 4)], &[]);
    assert_eq!(names(&base), ["penalty-bomb-used"]);
    assert!(critique(&mut critic(), &hits(step(&room, &room, "SWORD N"), &[(5, 1)])).is_empty());
    let hand = critique(&mut critic(), &hits(step(&room, &room, "SWORD N"), &[(1, 1)]));
    assert!(approx(value(&hand, "reward-boss-hit"), REWARD_LARGE));
}

/// 2.0.3.0 (the owner, Dec 5: "make a bomb kill of a vire roughly the same or slightly more value than swording it
/// down, and the extra swings shouldn't count for extra reward. Same with zol/gel"): a Vire with its two Red Keese (the
/// NSU Room 4x31) and a Zol with its two Gels (the Breakfast Room 4x32) is one price however it dies. The sword's way
/// (the hit that splits it, the split, each child) pays 0.25 + 0 + 0.10 + 0.10 = 0.45; one bomb's outright kill nets
/// 0.50, `REWARD_TINY` more. A beam's split pays as the sword's. A bomb that kills only children pays their shares and
/// no hit; a child's share decays with the room's combat rewards but counts no event.
#[test]
fn a_split_family_is_one_price_however_it_dies() {
    for (location, parent, hp, child) in [
        (MapLocation::new(4, 0x31, false), enemy::VIRE, 0x40, enemy::RED_KEESE),
        (MapLocation::new(4, 0x32, false), enemy::ZOL, 0x20, enemy::GREEN_GEL),
    ] {
        let mut whole = Ram::new().with(Var::Bombs, 3).room(location);
        whole.enemy(4, parent, 200, 60);
        whole.0[tables::OBJ_HEALTH.0 + 4] = hp;
        let mut hit = whole.clone();
        hit.0[tables::OBJ_HEALTH.0 + 4] = hp - 0x10;
        let mut split = hit.clone();
        split.0[tables::OBJ_ID.0 + 4] = 0;
        split.enemy(3, child, 200, 60).enemy(5, child, 200, 60);
        for slot in [3, 5] {
            split.0[tables::OBJ_HEALTH.0 + slot] = 0;
        }
        let mut one = split.clone();
        one.0[tables::OBJ_ID.0 + 3] = 0;
        let mut none = one.clone();
        none.0[tables::OBJ_ID.0 + 5] = 0;

        let mut family = critic();
        let sword = [
            hits(step(&whole, &hit, "SWORD N"), &[(4, 1)]),
            step(&hit, &split, "MOVE N 8"),
            hits(step(&split, &one, "SWORD N"), &[(3, 1)]),
            hits(step(&one, &none, "SWORD N"), &[(5, 1)]),
        ]
        .map(|c| critique(&mut family, &c));
        assert_eq!(names(&sword[0]), ["reward-hit"]);
        assert!(sword[1].is_empty(), "the split pays nothing: {:?}", names(&sword[1]));
        assert_eq!(names(&sword[2]), ["reward-split-child"]);
        assert!(approx(sword[3].value(), SPLIT_CHILD_REWARD));
        let swords: f64 = sword.iter().map(StepRewards::value).sum();
        assert!(approx(swords, REWARD_SMALL + 2.0 * SPLIT_CHILD_REWARD) && approx(swords, 0.45), "{swords}");
        // A split swing that hits only a child pays the child's share, no more than a plain swing: a child makes no
        // side (docs/split-swing-design.md 2.5).
        let child_split = split_swing(step(&split, &one, "SWORD N SPLIT"), true, &[], &[3]);
        assert_eq!(names(&critique(&mut critic(), &child_split)), ["reward-split-child"]);

        let placed = whole.with(Var::BombOrFlameAnimation, 18);
        let bomb = critique(&mut critic(), &predicted(step(&whole, &placed, "BOMB N"), &[(4, hp as i32 >> 4)]));
        assert_eq!(names(&bomb), ["reward-hit", "penalty-bomb-used", "reward-bomb-hit"]);
        assert!(approx(bomb.value() - swords, REWARD_TINY), "bomb {} sword {swords}", bomb.value());

        // A beam's split is the sword's: no `reward-beam-hit` for it.
        let shot = hit.with(Var::BeamAnimation, 16);
        let beam = critique(&mut critic(), &hits(step(&whole, &shot, "BEAMS N"), &[(4, 1)]));
        assert_eq!(names(&beam), ["reward-hit"]);
        // A bomb that kills only children: their shares, no hit, against its cost; in the NSU Room nothing ("Don't
        // bomb keese", [`keese_pay_nothing_for_a_bomb_in_the_nsu_room`]).
        let placed = split.with(Var::BombOrFlameAnimation, 18);
        let children = critique(&mut critic(), &predicted(step(&split, &placed, "BOMB N"), &[(3, 1), (5, 1)]));
        if parent == enemy::VIRE {
            assert_eq!(names(&children), ["penalty-bomb-used"]);
        } else {
            assert_eq!(names(&children), ["reward-split-child", "penalty-bomb-used"]);
            assert!(approx(children.value(), 2.0 * SPLIT_CHILD_REWARD - REWARD_SMALL));
        }
    }

    // Past the room's 8 combat events a child's share decays as a hit does, and counts no event of its own.
    let mut room = Ram::new();
    room.enemy(3, enemy::RED_KEESE, 40, 60).enemy(4, enemy::STALFOS, 200, 60);
    let mut room_critic = critic();
    let stalfos = hits(step(&room, &room, "SWORD N"), &[(4, 1)]);
    for _ in 0..9 {
        critique(&mut room_critic, &stalfos);
    }
    let keese = critique(&mut room_critic, &hits(step(&room, &room, "SWORD N"), &[(3, 1)]));
    assert!(approx(keese.value(), SPLIT_CHILD_REWARD * 0.5));
    assert!(approx(critique(&mut room_critic, &stalfos).value(), REWARD_SMALL * 0.5));
    let both = critique(&mut room_critic, &hits(step(&room, &room, "SWORD N"), &[(3, 1), (4, 1)]));
    assert_eq!(names(&both), ["reward-split-child", "reward-hit"]);
}

/// 2.0.3.0 (the owner, Dec 4: "Don't bomb keese"; restored after the Dec 5 split pricing removed it): in the NSU Room
/// 4x31 a Keese a bomb hurts pays nothing, neither `reward-bomb-hit` nor its split share, on the BOMB step the
/// look-ahead predicted it, or on a later step where an unpredicted blast lands (FableReward82 P3). A Vire in the
/// same blast pays; a swing on a Keese there pays its share; a bombed Keese elsewhere pays its share.
#[test]
fn keese_pay_nothing_for_a_bomb_in_the_nsu_room() {
    let nsu = MapLocation::new(4, 0x31, false);
    let mut room = Ram::new().with(Var::Bombs, 3).room(nsu);
    room.enemy(3, enemy::RED_KEESE, 40, 60).enemy(4, enemy::VIRE, 200, 60);
    room.0[tables::OBJ_HEALTH.0 + 4] = 0x40;
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let keese = critique(&mut critic(), &predicted(step(&room, &placed, "BOMB N"), &[(3, 1)]));
    assert_eq!(names(&keese), ["penalty-bomb-used"]);
    let both = critique(&mut critic(), &predicted(step(&room, &placed, "BOMB N"), &[(3, 1), (4, 4)]));
    assert_eq!(names(&both), ["reward-hit", "penalty-bomb-used", "reward-bomb-hit"]);
    // An unpredicted blast landing on a MOVE step.
    let mut landed = hits(step(&room, &room, "MOVE N 8"), &[(3, 1)]);
    landed.observed.blasted = vec![3];
    assert!(critique(&mut critic(), &landed).is_empty());
    // A swing on a Keese there pays its share.
    let swung = critique(&mut critic(), &hits(step(&room, &room, "SWORD N"), &[(3, 1)]));
    assert_eq!(names(&swung), ["reward-split-child"]);
    // A bombed Keese elsewhere pays its share.
    let elsewhere = room.room(ROOM);
    let placed = elsewhere.with(Var::BombOrFlameAnimation, 18);
    let keese = critique(&mut critic(), &predicted(step(&elsewhere, &placed, "BOMB N"), &[(3, 1)]));
    assert_eq!(names(&keese), ["reward-split-child", "penalty-bomb-used"]);
}

/// FableFix81 P2 (the owner, Dec 5: "bombing vire shouldn't pay less than killing vire->2xkeese"): a far, lined-up
/// sword shot that splits a Vire or a Zol pays no `reward-beam-timed`, nor one lined up on a child, so the shot's way
/// with every term summed (the split hit, the two children by sword) stays at or below one bomb's outright kill.
#[test]
fn a_far_shots_split_pays_no_more_than_the_bomb() {
    for (parent, hp, child) in [(enemy::VIRE, 0x40, enemy::RED_KEESE), (enemy::ZOL, 0x20, enemy::GREEN_GEL)] {
        let mut far = Ram::new().with(Var::Bombs, 3);
        far.enemy(3, parent, 120, 96);
        far.0[tables::OBJ_HEALTH.0 + 3] = hp;
        assert_eq!(zelda::beams::lined_up(&far.view()), [zelda::Direction::N]);
        let shot = far.with(Var::BeamAnimation, 16);
        let split = critique(&mut critic(), &hits(step(&far, &shot, "BEAMS N"), &[(3, 1)]));
        assert_eq!(names(&split), ["reward-hit"], "{parent:#x}");
        let mut children = Ram::new();
        children.enemy(3, child, 120, 96).enemy(4, child, 120, 96);
        let at_child = critique(&mut critic(), &step(&children, &children.with(Var::BeamAnimation, 16), "BEAMS N"));
        assert!(!at_child.contains("reward-beam-timed"), "no timed shot at a child");
        let mut family = critic();
        let swords: f64 = split.value()
            + [3u8, 4]
                .iter()
                .map(|&s| critique(&mut family, &hits(step(&children, &children, "SWORD N"), &[(s, 1)])).value())
                .sum::<f64>();
        let placed = far.with(Var::BombOrFlameAnimation, 18);
        let bomb = critique(&mut critic(), &predicted(step(&far, &placed, "BOMB N"), &[(3, hp as i32 >> 4)]));
        assert!(swords <= bomb.value() + 1e-9, "{parent:#x}: shot's way {swords} bomb {}", bomb.value());
    }
    // A Stalfos lined up still pays the timed shot.
    let mut stalfos = Ram::new();
    stalfos.enemy(3, enemy::STALFOS, 120, 96);
    let r = critique(&mut critic(), &step(&stalfos, &stalfos.with(Var::BeamAnimation, 16), "BEAMS N"));
    assert!(r.contains("reward-beam-timed"));
}

/// FableFix81's test gaps through the critic: a bomb credited on a Vire, a swing that splits it before the blast,
/// the bomb ending: the swing's hit is held (no `reward-hit`), and the bomb is taken back and spoiled. And the split
/// test is `damage < health`, not `damage == 1`: a white sword's 2 of a Vire's 4 HP splits it (a hit, no kill).
#[test]
fn a_bombed_vire_split_by_a_swing_spoils_the_bomb_and_a_partial_hit_splits() {
    let nsu = MapLocation::new(4, 0x31, false);
    let mut room = Ram::new().with(Var::Bombs, 3).room(nsu);
    room.enemy(4, enemy::VIRE, 200, 60);
    room.0[tables::OBJ_HEALTH.0 + 4] = 0x40;
    let placed = room.with(Var::BombOrFlameAnimation, 18);
    let bomb = predicted(step(&room, &placed, "BOMB N"), &[(4, 4)]);
    let id = bomb.credit.predictions[0].id;
    let mut c = critic();
    let (laid, prices) = fire(&mut c, &bomb);
    let mut swing = step(&placed, &placed, "SWORD N");
    swing.observed.enemies_hit = vec![(4, 1)];
    let swung = critique(&mut c, &swing);
    assert!(!swung.contains("reward-hit"), "{:?}", names(&swung));
    let end = critique(&mut c, &settle(&placed, vec![settled(id, AnimationKind::Bomb1, &[(4, 4)], &[4])]));
    assert_eq!(names(&end), ["penalty-unlanded-credit", "penalty-bomb-spoiled"]);
    assert!(approx(value(&end, "penalty-unlanded-credit"), -prices[0].1.whole));
    assert!(laid.value() + swung.value() + end.value() < 0.0);

    let mut hit = room.clone();
    hit.0[tables::OBJ_HEALTH.0 + 4] = 0x20;
    let r = critique(&mut critic(), &hits(step(&room, &hit, "SWORD N"), &[(4, 2)]));
    assert_eq!(names(&r), ["reward-hit"]);
}

/// FableReward82 P3: a Manhandla hand an unpredicted blast kills is paid as a bombed hand (`reward-manhandla-hand`),
/// on the step it dies, not `reward-boss-hit` per HP up to the clamp's 1.00.
#[test]
fn a_hand_an_unpredicted_blast_kills_pays_as_a_hand() {
    let mut room = Ram::new().with(Var::Bombs, 3);
    for (slot, x, y) in [(1, 80, 64), (5, 80, 80)] {
        room.enemy(slot, enemy::MANHANDLA, x, y);
        room.0[tables::OBJ_HEALTH.0 + slot] = 0x40;
    }
    let mut blast = hits(step(&room, &room, "MOVE N 8"), &[(1, 4)]);
    blast.observed.blasted = vec![1];
    blast.observed.enemies_killed = vec![1];
    let r = critique(&mut critic(), &blast);
    assert_eq!(names(&r), ["reward-manhandla-hand"]);
    assert!(approx(r.value(), env::critic::MANHANDLA_HAND_REWARD));
}

// --- health ---

#[test]
fn health_changes() {
    let full = Ram::new();
    let hurt = full
        .with(Var::HeartsAndContainers, 0x20)
        .with(Var::PartialHearts, 0xFF); // 1 of 3
    // Healing is worth more the lower Link was.
    let r = critique(
        &mut critic(),
        &step(&hurt, &hurt.with(Var::HeartsAndContainers, 0x21), "WAIT 8"),
    );
    assert!(approx(
        value(&r, "reward-gained-health"),
        REWARD_SMALL + REWARD_MEDIUM * (2.0 / 3.0)
    ));
    let almost = full.with(Var::PartialHearts, 0x7F);
    let r = critique(&mut critic(), &step(&almost, &full, "WAIT 8"));
    assert!(approx(
        value(&r, "reward-gained-health"),
        REWARD_SMALL + REWARD_MEDIUM * (0.5 / 3.0)
    ));
    // `reward.fixed_pickup_reward`: the same pay however hurt Link was.
    let mut fixed = critic();
    fixed.fixed_pickup_reward = true;
    for (from, to) in [(&hurt, hurt.with(Var::HeartsAndContainers, 0x21)), (&almost, full.clone())] {
        let r = critique(&mut fixed, &step(from, &to, "WAIT 8"));
        assert!(approx(value(&r, "reward-gained-health"), REWARD_MAXIMUM));
    }

    // A heart container replaces the healing reward.
    let mut container = step(
        &full,
        &full.with(Var::HeartsAndContainers, 0x33),
        "MOVE N 8",
    );
    (container.health_gained, container.health_lost) = (1.0, 0.0);
    let r = critique(&mut critic(), &container);
    assert_eq!(names(&r), ["reward-gained-heart-container"]);

    // Damage: a quarter per half heart, clamped, plus losing the beams when Link was full.
    let r = critique(&mut critic(), &step(&full, &almost, "WAIT 8"));
    assert_eq!(names(&r), ["penalty-lost-health", "penalty-lost-beams"]);
    assert_eq!(value(&r, "penalty-lost-health"), -REWARD_SMALL);
    let r = critique(&mut critic(), &step(&almost, &hurt, "WAIT 8"));
    assert_eq!(
        names(&r),
        ["penalty-lost-health"],
        "not full before: no beams to lose"
    );
    assert_eq!(
        value(&r, "penalty-lost-health"),
        -REWARD_LARGE,
        "three half hearts"
    );
    let empty = full
        .with(Var::HeartsAndContainers, 0x20)
        .with(Var::PartialHearts, 0);
    let r = critique(&mut critic(), &step(&full, &empty, "WAIT 8"));
    assert_eq!(
        value(&r, "penalty-lost-health"),
        -REWARD_MAXIMUM,
        "six half hearts, clamped"
    );
    let no_sword = full.with(Var::Sword, 0);
    let r = critique(
        &mut critic(),
        &step(
            &no_sword,
            &no_sword.with(Var::PartialHearts, 0x7F),
            "WAIT 8",
        ),
    );
    assert_eq!(names(&r), ["penalty-lost-health"]);
}

/// Round 38: a Bubble's touch (asm:Bubble_Update: SwordBlockedLongTimer `$4C` := `$10`, one down every 10 frames)
/// costs `penalty-sword-blocked` once: the step the timer rises in, from 0 or reloaded while it ran down (a second
/// touch restarts the block); not the steps it runs down in. The red Bubble's flag (`$52E`, second quest) the same.
#[test]
fn a_bubble_touch_costs_once_per_touch() {
    let free = Ram::new();
    let timer = |t: u8| free.with(Var::SwordBlockedLongTimer, t);
    let paid = |r: &StepRewards| value(r, "penalty-sword-blocked");
    let r = critique(&mut critic(), &step(&free, &timer(0x10), "WAIT 8"));
    assert_eq!(names(&r), ["penalty-sword-blocked"], "no health lost: the touch's only term");
    assert_eq!(paid(&r), -env::config::SWORD_BLOCKED_PENALTY);
    for (before, after) in [(0x10, 0x10), (0x10, 0x0F), (0x01, 0x00), (0, 0)] {
        let r = critique(&mut critic(), &step(&timer(before), &timer(after), "WAIT 8"));
        assert!(names(&r).is_empty(), "{before:#x} -> {after:#x}: {:?}", names(&r));
    }
    let r = critique(&mut critic(), &step(&timer(0x0D), &timer(0x10), "WAIT 8"));
    assert_eq!(paid(&r), -env::config::SWORD_BLOCKED_PENALTY, "a second touch while blocked pays again");
    let r = critique(&mut critic(), &step(&free, &free.with(Var::SwordBlocked, 1), "WAIT 8"));
    assert_eq!(names(&r), ["penalty-sword-blocked"], "the red Bubble's block");
    // A touch and a hit in the same step: both terms; `reward.sword_blocked_penalty` sets the size, 0 drops it.
    let hurt = timer(0x10).with(Var::PartialHearts, 0x7F);
    let r = critique(&mut critic(), &step(&free, &hurt, "WAIT 8"));
    assert_eq!(names(&r), ["penalty-lost-health", "penalty-lost-beams", "penalty-sword-blocked"]);
    let mut off = critic();
    off.sword_blocked_penalty = 0.0;
    assert!(names(&critique(&mut off, &step(&free, &timer(0x10), "WAIT 8"))).is_empty());
}

/// Round 40 ("The Goriya teacher"): `reward-block-projectile` is `REWARD_MEDIUM` × `block_reward`; on the room's
/// combat count a block after a long fight pays a fraction, with `block_own_decay` it decays on the room's blocks
/// alone (full while at most `COMBAT_DECAY_THRESHOLD` came before, then halving).
#[test]
fn a_block_decays_on_the_combat_count_or_on_its_own() {
    let mut base = Ram::new();
    base.enemy(3, enemy::STALFOS, 40, 100);
    let block = |base: &Ram| {
        let mut change = step(base, base, "WAIT 8");
        change.projectile_blocks =
            vec![zelda::blocks::ProjectileBlock { frame: 0, slot: 4, projectile_id: 0x5C, full_location: ROOM }];
        change
    };
    let fight = |critic: &mut GameplayCritic| {
        for _ in 0..COMBAT_DECAY_THRESHOLD + 4 {
            critique(critic, &hits(step(&base, &base, "SWORD N"), &[(3, 1)]));
        }
    };
    let paid = |critic: &mut GameplayCritic| value(&critique(critic, &block(&base)), "reward-block-projectile");
    let mut shared = critic();
    shared.block_reward = 1.5;
    fight(&mut shared);
    assert!(approx(paid(&mut shared), REWARD_MEDIUM * 1.5 / 16.0));
    let mut own = critic();
    (own.block_reward, own.block_own_decay) = (1.5, true);
    fight(&mut own);
    for _ in 0..=COMBAT_DECAY_THRESHOLD {
        assert!(approx(paid(&mut own), REWARD_MEDIUM * 1.5));
    }
    assert!(approx(paid(&mut own), REWARD_MEDIUM * 0.75));
    // The blocks advanced the room's combat count all the same (the lead's ruling, Review46): the next hit pays what
    // it pays without the switch, 12 hits and 10 blocks before it (22 events: 14 halvings).
    let hit = |critic: &mut GameplayCritic| {
        value(&critique(critic, &hits(step(&base, &base, "SWORD N"), &[(3, 1)])), "reward-hit")
    };
    let mut same = critic();
    same.block_reward = 1.5;
    fight(&mut same);
    for _ in 0..=COMBAT_DECAY_THRESHOLD + 1 {
        paid(&mut same);
    }
    let expected = REWARD_SMALL * 0.5f64.powi(COMBAT_DECAY_THRESHOLD + 6);
    assert!(approx(hit(&mut own), expected) && approx(hit(&mut same), expected));
}

#[test]
fn damage_halves_rewards_but_not_pickups() {
    let mut base = Ram::new();
    base.enemy(3, enemy::STALFOS, 40, 100);
    let curr = base.with(Var::PartialHearts, 0x7F).with(Var::Keys, 1);
    let r = critique(
        &mut critic(),
        &hits(step(&base, &curr, "SWORD N"), &[(3, 1)]),
    );
    assert_eq!(value(&r, "reward-hit"), REWARD_SMALL * 0.5);
    assert_eq!(value(&r, "reward-gained-keys"), REWARD_MAXIMUM);
}

#[test]
fn equipment_pickups_count_increases_only() {
    let base = Ram::new();
    let r = critique(
        &mut critic(),
        &step(
            &base,
            &base
                .with(Var::Rupees, 5)
                .with(Var::Compass, 0b1)
                .with(Var::RegularBoomerang, 1),
            "MOVE N 8",
        ),
    );
    assert_eq!(
        names(&r),
        [
            "reward-gained-boomerang",
            "reward-gained-compass",
            "reward-gained-rupees"
        ]
    );
    assert_eq!(value(&r, "reward-gained-rupees"), REWARD_LARGE, "5 rupees at once: a blue rupee's size");
    // Another level's compass bit, spending keys or rupees: nothing.
    let rich = base.with(Var::Rupees, 5).with(Var::Keys, 2);
    let r = critique(
        &mut critic(),
        &step(
            &rich,
            &rich
                .with(Var::Compass, 0b10)
                .with(Var::Keys, 1)
                .with(Var::Rupees, 0),
            "MOVE N 8",
        ),
    );
    assert!(r.is_empty(), "{:?}", names(&r));
}

/// Round 38 (the owner, 0:0x0f: "what should ACTUALLY be awarded for getting rupees is the 'rupees to add' counter
/// getting set once"): a pickup pays once on the step `InvRupeesToAdd` rises, sized by the amount, and nothing while
/// asm:Inv_ChangeRupees counts it into `InvRupees`.
#[test]
fn rupees_pay_once_per_pickup_not_per_counted_rupee() {
    let base = Ram::new().with(Var::Rupees, 76);
    let pickup = |amount: u8| {
        let r = critique(&mut critic(), &step(&base, &base.with(Var::RupeesToAdd, amount), "MOVE N 8"));
        assert_eq!(names(&r), ["reward-gained-rupees"]);
        value(&r, "reward-gained-rupees")
    };
    assert_eq!(pickup(1), REWARD_MEDIUM, "a rupee");
    assert_eq!(pickup(5), REWARD_LARGE, "a blue rupee");
    assert_eq!(pickup(30), REWARD_MAXIMUM, "a cave's gift");
    assert_eq!(pickup(100), REWARD_MAXIMUM);
    // A pickup counted in within the step (a rupee: 2 frames) pays the same.
    let r = critique(&mut critic(), &step(&base, &base.with(Var::Rupees, 77), "MOVE N 8"));
    assert_eq!(value(&r, "reward-gained-rupees"), REWARD_MEDIUM);
    // The count running: InvRupees up by what InvRupeesToAdd lost, nothing.
    let counting = base.with(Var::RupeesToAdd, 90);
    let counted = counting.with(Var::Rupees, 80).with(Var::RupeesToAdd, 86);
    assert!(critique(&mut critic(), &step(&counting, &counted, "WAIT 8")).is_empty());
    // A pickup while the count runs pays for the pickup alone.
    let picked = counted.with(Var::RupeesToAdd, 91);
    let r = critique(&mut critic(), &step(&counting, &picked, "MOVE N 8"));
    assert_eq!(value(&r, "reward-gained-rupees"), REWARD_LARGE, "4 counted, 5 picked up");
    // A price counted off, or an arrow's rupee: nothing.
    let buying = base.with(Var::RupeesToSubtract, 60);
    assert!(critique(&mut critic(), &step(&base, &buying, "MOVE N 8")).is_empty());
    let paying = buying.with(Var::Rupees, 70).with(Var::RupeesToSubtract, 54);
    assert!(critique(&mut critic(), &step(&buying, &paying, "WAIT 8")).is_empty());
}

/// F043: walking from the overworld into a dungeon whose map and compass Link already holds is no pickup; taking
/// them inside the dungeon still pays.
#[test]
fn entering_a_dungeon_with_its_map_is_no_pickup() {
    let held = Ram::new().with(Var::Map, 0b1).with(Var::Compass, 0b1);
    let outside = held.room(MapLocation::new(0, 0x37, false));
    let r = critique(&mut critic(), &step(&outside, &held, "MOVE N 8"));
    assert!(!names(&r).iter().any(|n| n.starts_with("reward-gained-")), "{:?}", names(&r));
    let base = Ram::new();
    let r = critique(&mut critic(), &step(&base, &base.with(Var::Map, 0b1), "MOVE N 8"));
    assert_eq!(value(&r, "reward-gained-map"), REWARD_MAXIMUM);
}

/// F092: a bomb pickup pays `reward-gained-bombs` (like rupees); placing a bomb pays nothing; the term is a known
/// reward term.
#[test]
fn bomb_pickups_pay_like_rupees() {
    let base = Ram::new().with(Var::Bombs, 2);
    let r = critique(&mut critic(), &step(&base, &base.with(Var::Bombs, 6), "MOVE N 8"));
    assert_eq!(names(&r), ["reward-gained-bombs"]);
    assert_eq!(value(&r, "reward-gained-bombs"), REWARD_MEDIUM);
    let r = critique(&mut critic(), &step(&base, &base.with(Var::Bombs, 1), "BOMB N"));
    assert!(!r.contains("reward-gained-bombs"));
    assert!(env::rewards::REWARD_TERMS.contains(&"reward-gained-bombs"));
}

// --- movement, rooms and stalling ---

#[test]
fn room_exits_reward_correct_new_rooms_once() {
    let base = Ram::new();
    let east = base.room(EAST);
    let mut critic = critic();
    let r = critique(&mut critic, &step(&base, &east, "MOVE E 8"));
    assert_eq!(names(&r), ["reward-new-location"]);
    let r = critique(&mut critic, &step(&base, &east, "MOVE E 8"));
    assert_eq!(names(&r), ["reward-revisit-location"]);
    assert_eq!(value(&r, "reward-revisit-location"), REWARD_TINY);
    let west = base.room(MapLocation::new(1, 0x43, false));
    let r = critique(&mut critic, &step(&base, &west, "MOVE W 8"));
    assert_eq!(names(&r), ["penalty-wrong-location"]);
    // Taking a triforce moves Link out of the room: no location reward or penalty.
    let r = critique(
        &mut critic,
        &step(&base, &west.with(Var::Triforce, 1), "MOVE W 8"),
    );
    assert_eq!(names(&r), ["reward-gained-triforce"]);
}

#[test]
fn stalling_ramps_after_the_grace_period_and_resets_on_progress() {
    let base = Ram::new();
    let mut critic = critic();
    let wait = step(&base, &base, "MOVE N 8");
    for _ in 0..ROOM_STEP_GRACE {
        assert!(critique(&mut critic, &wait).is_empty());
    }
    let first = value(&critique(&mut critic, &wait), "penalty-room-stalling");
    assert!(approx(
        first,
        -(ROOM_STEP_PENALTY_MIN + (ROOM_STEP_PENALTY_MAX - ROOM_STEP_PENALTY_MIN) / ROOM_STEP_RAMP)
    ));
    for _ in 0..ROOM_STEP_RAMP as u32 + 10 {
        critique(&mut critic, &wait);
    }
    assert_eq!(
        value(&critique(&mut critic, &wait), "penalty-room-stalling"),
        -ROOM_STEP_PENALTY_MAX
    );

    // A kill restarts the count (that step is step 1).
    let kill = step(&base, &base.with(Var::RoomKills, 1), "SWORD N");
    assert!(!critique(&mut critic, &kill).contains("penalty-room-stalling"));
    let mut stalled = 1;
    while !critique(&mut critic, &wait).contains("penalty-room-stalling") {
        stalled += 1;
    }
    assert_eq!(
        stalled, ROOM_STEP_GRACE,
        "the kill step is step 1; step 151 stalls"
    );
    // A pickup restarts it too; damage resets it without counting the step.
    let mut pickup = wait.clone();
    pickup.items_gained = vec![0x18];
    assert!(!critique(&mut critic, &pickup).contains("penalty-room-stalling"));
    for _ in 1..ROOM_STEP_GRACE {
        critique(&mut critic, &wait);
    }
    let hurt = step(&base, &base.with(Var::PartialHearts, 0x7F), "WAIT 8");
    assert!(!critique(&mut critic, &hurt).contains("penalty-room-stalling"));
    for _ in 0..ROOM_STEP_GRACE {
        assert!(!critique(&mut critic, &wait).contains("penalty-room-stalling"));
    }
    assert!(critique(&mut critic, &wait).contains("penalty-room-stalling"));
}

/// A Vire's Red Keese (or a Gleeok head) dies without the game counting it in RoomKills ($34F): the observed kill
/// still restarts the stall count.
#[test]
fn an_uncounted_kill_restarts_the_stall_count() {
    let mut base = Ram::new();
    base.enemy(3, enemy::RED_KEESE, 40, 100);
    let mut critic = critic();
    let wait = step(&base, &base, "MOVE N 8");
    for _ in 0..ROOM_STEP_GRACE + 10 {
        critique(&mut critic, &wait);
    }
    assert!(critique(&mut critic, &wait).contains("penalty-room-stalling"));
    let mut emptied = base.clone();
    emptied.0[tables::OBJ_ID.0 + 3] = 0;
    let mut kill = step(&base, &emptied, "SWORD N");
    kill.observed.enemies_killed = vec![3];
    assert_eq!(kill.state.room_kills(), kill.previous.room_kills());
    assert!(!critique(&mut critic, &kill).contains("penalty-room-stalling"));
    let quiet = step(&emptied, &emptied, "MOVE N 8");
    assert!(!critique(&mut critic, &quiet).contains("penalty-room-stalling"));
}

#[test]
fn quiet_enemy_penalty_needs_a_live_active_enemy_past_the_grace() {
    let mut base = Ram::new();
    base.enemy(3, enemy::RED_GORIYA, 40, 100);
    let wait = step(&base, &base, "WAIT 8");
    let mut quiet = GameplayCritic::new(false, 1.0, 0.03);
    let r = critique_with(
        &mut quiet,
        &wait,
        &objective(&[EAST]),
        None,
        ROOM_STEP_GRACE + 1,
    );
    assert_eq!(value(&r, "penalty-quiet-enemies"), -0.03);
    let r = critique_with(
        &mut quiet,
        &wait,
        &objective(&[EAST]),
        None,
        ROOM_STEP_GRACE,
    );
    assert!(!r.contains("penalty-quiet-enemies"));
    // Off by default, and not for a spawning (inactive) or dying enemy.
    let r = critique_with(&mut critic(), &wait, &objective(&[EAST]), None, 1000);
    assert!(!r.contains("penalty-quiet-enemies"));
    let mut spawning = base.clone();
    spawning.0[tables::OBJ_SPAWN_STATE.0 + 3] = 1;
    let r = critique_with(
        &mut quiet,
        &step(&spawning, &spawning, "WAIT 8"),
        &objective(&[EAST]),
        None,
        1000,
    );
    assert!(!r.contains("penalty-quiet-enemies"));
    // F122: a living 0-HP monster (Gels, Keese have ObjHP 0) still counts; one in the death sparkle doesn't.
    let mut keese = Ram::new();
    keese.enemy(3, enemy::BLUE_KEESE, 40, 100);
    keese.0[tables::OBJ_HEALTH.0 + 3] = 0;
    let r = critique_with(
        &mut quiet,
        &step(&keese, &keese, "WAIT 8"),
        &objective(&[EAST]),
        None,
        1000,
    );
    assert_eq!(value(&r, "penalty-quiet-enemies"), -0.03);
    let mut dying = keese.clone();
    dying.0[tables::OBJ_SPAWN_STATE.0 + 3] = 0x10;
    let r = critique_with(
        &mut quiet,
        &step(&dying, &dying, "WAIT 8"),
        &objective(&[EAST]),
        None,
        1000,
    );
    assert!(!r.contains("penalty-quiet-enemies"));
}

/// The PBRS term of a step, 0 when there is none.
fn pbrs(r: &StepRewards) -> f64 {
    r.get("reward-pbrs-movement").or_else(|| r.get("penalty-pbrs-movement")).map_or(0.0, |o| o.value)
}

/// 2.0.3.0, fix 7: PBRS is a true potential, γ^(frames / 8) · Φ(s') − Φ(s) with Φ = −distance / 20 on each state's
/// own wavefront, on every step inside a room (WAIT and steps with damage too); none across a room change, off the
/// wavefront or without one.
#[test]
fn pbrs_is_a_true_potential_on_every_step_in_a_room() {
    let base = Ram::new(); // tile (15, 10)
    let wf =
        Wavefront::from_distances([((15, 10), 10), ((15, 9), 9), ((15, 8), 8), ((15, 11), 11)]);
    let mut critic = GameplayCritic::new(true, 1.0, 0.0);
    let obj = objective(&[EAST]);
    let run = |critic: &mut GameplayCritic,
               from: &Ram,
               to: &Ram,
               action: &str,
               wf: Option<&Wavefront>| {
        critique_with(critic, &step(from, to, action), &obj, wf, 0)
    };
    let g = PBRS_GAMMA; // the test's steps are 8 frames: one discount unit
    let up = base.link(120, 133);
    let r = run(&mut critic, &base, &up, "MOVE N 8", Some(&wf));
    assert!(approx(value(&r, "reward-pbrs-movement"), (10.0 - g * 9.0) / 20.0));
    // A step that takes damage is shaped like any other, and not halved with the step's rewards.
    let hurt = up.with(Var::PartialHearts, 0x7F);
    let r = run(&mut critic, &base, &hurt, "MOVE N 8", Some(&wf));
    assert!(approx(value(&r, "reward-pbrs-movement"), (10.0 - g * 9.0) / 20.0));
    // A room change is not shaped: the potential starts again in the new room.
    assert_eq!(pbrs(&run(&mut critic, &base, &up.room(EAST), "MOVE N 8", Some(&wf))), 0.0);
    let down = base.link(120, 149);
    let r = run(&mut critic, &up, &down, "MOVE S 16", Some(&wf));
    assert!(approx(value(&r, "penalty-pbrs-movement"), (9.0 - g * 11.0) / 20.0));
    // Standing still is shaped too: the discount's share of the potential.
    let r = run(&mut critic, &down, &down, "WAIT 8", Some(&wf));
    assert!(approx(pbrs(&r), (11.0 - g * 11.0) / 20.0));
    // Off the wavefront, or without one, the last potential is held (2.0.6.0): the standing share of it, wherever
    // Link goes.
    let off = base.link(160, 149);
    assert!(approx(pbrs(&run(&mut critic, &down, &off, "MOVE E 16", Some(&wf))), (11.0 - g * 11.0) / 20.0));
    assert!(approx(pbrs(&run(&mut critic, &off, &up, "MOVE W 16", None)), (11.0 - g * 11.0) / 20.0));
    // Never defined in the room yet: nothing, and the first defined potential is only the baseline.
    let mut fresh = GameplayCritic::new(true, 1.0, 0.0);
    assert_eq!(pbrs(&run(&mut fresh, &off, &off, "WAIT 8", Some(&wf))), 0.0);
    assert_eq!(pbrs(&critique_pbrs(&mut fresh, &step(&off, &up, "MOVE W 16"), &obj, None, Some(&wf), 0)), 0.0);
    assert!(approx(pbrs(&run(&mut fresh, &up, &base, "MOVE S 8", Some(&wf))), (9.0 - g * 10.0) / 20.0));
    // PBRS off: never.
    assert!(run(&mut GameplayCritic::new(false, 1.0, 0.0), &base, &up, "MOVE N 8", Some(&wf)).is_empty());
    // Outside the step's ±1 clamp: a target that comes 40 tiles to Link pays its 2.0 whole, or the sum would not
    // telescope.
    let (far, here) = (Wavefront::from_distances([((15, 10), 40)]), Wavefront::from_distances([((15, 10), 0)]));
    let r = critique_pbrs(&mut critic, &step(&base, &base, "WAIT 8"), &obj, Some(&far), Some(&here), 0);
    assert!(approx(r.value(), 2.0), "{}", r.value());
}

/// 2.0.3.0, fix 7 (7x1b, seed 317: up and down on a stunned Goriya, and closing again after each shove): walking back
/// and forth over a target nets exactly zero in the discounted sum the trainer optimises, and so does a target
/// shoved away from under Link that he walks back onto. Until 2.0.2.0 the second paid the walk back every time.
#[test]
fn walking_back_and_forth_over_a_target_nets_zero() {
    let mut critic = GameplayCritic::new(true, 1.0, 0.0);
    let obj = objective(&[EAST]);
    // The target on Link's tile (15, 10): distance 0 there, 1 a tile N or S.
    let on = Wavefront::from_distances([((15, 9), 1), ((15, 10), 0), ((15, 11), 1)]);
    let (at, north, south) = (Ram::new(), Ram::new().link(120, 133), Ram::new().link(120, 149));
    let walk = [&at, &north, &at, &south, &at, &north, &at, &south, &at];
    let mut discounted = 0.0;
    let mut undiscounted = 0.0;
    for (t, pair) in walk.windows(2).enumerate() {
        let r = critique_with(&mut critic, &step(pair[0], pair[1], "MOVE N 8"), &obj, Some(&on), 0);
        discounted += PBRS_GAMMA.powi(t as i32) * pbrs(&r);
        undiscounted += pbrs(&r);
    }
    assert!(discounted.abs() < 1e-12, "discounted sum {discounted}");
    // Undiscounted it is the discount's share alone: no more than 1 − γ of one tile a step.
    assert!(undiscounted >= 0.0 && undiscounted < 8.0 * (1.0 - PBRS_GAMMA) / 20.0);

    // A shove: the target leaves from under Link (now 4 tiles S of him), then he walks the 4 tiles back onto it.
    let column: Vec<Ram> = (0..5u8).map(|k| Ram::new().link(120, 141 + 8 * k)).collect();
    let target_at = |row: i32| Wavefront::from_distances((0..5).map(|k| ((15, 10 + k), (k - (row - 10)).abs())));
    let (before, after) = (target_at(10), target_at(14));
    let mut discounted = 0.0;
    let r = critique_pbrs(&mut critic, &step(&column[0], &column[0], "SWORD S"), &obj, Some(&before), Some(&after), 0);
    assert!(pbrs(&r) < 0.0, "the shove charges what the walk back will pay");
    discounted += pbrs(&r);
    for k in 0..4 {
        let r = critique_with(&mut critic, &step(&column[k], &column[k + 1], "MOVE S 8"), &obj, Some(&after), 0);
        discounted += PBRS_GAMMA.powi(k as i32 + 1) * pbrs(&r);
    }
    assert!(discounted.abs() < 1e-12, "discounted sum {discounted}");
}

/// FableReward82 P1 (the Bubble's curse, 7x49, 8x3f, 9x56) as 2.0.6.0 pays it (PbrsFix): while the sword is cursed a
/// fight has no target, so Link has no potential of his own and the room's last defined one is held for him. A cursed
/// step pays the standing share of the held potential wherever he walks, and the first defined step after pays the
/// plain difference from it: a retreat made under the curse is charged when the targets come back, and the discounted
/// sum over the room telescopes to γ^T Φ(end) − Φ(start). A room change forgets the held potential.
#[test]
fn a_cursed_stretch_holds_the_last_potential_and_telescopes() {
    let mut critic = GameplayCritic::new(true, 1.0, 0.0);
    let obj = objective(&[EAST]);
    // The target 0 tiles from (15, 10); tile (15, 10 + k) is k from it.
    let column: Vec<Ram> = (0..12u8).map(|k| Ram::new().link(120, 141 + 8 * k)).collect();
    let target = Wavefront::from_distances((0..12).map(|k| ((15, 10 + k), k)));
    let phi = |k: usize| -(k as f64) / 20.0;
    // (from, to, prev wavefront?, wavefront?): approach to 1 tile, the touch curses (no target), ten tiles of
    // retreat, the curse ends at 11, then the walk back to the target.
    let mut path: Vec<(usize, usize, bool, bool)> = vec![(2, 1, true, true), (1, 1, true, false)];
    path.extend((1..11).map(|k| (k, k + 1, false, false)));
    path.push((11, 11, false, true));
    path.extend((1..12).rev().map(|k| (k, k - 1, true, true)));
    let mut discounted = 0.0;
    for (t, &(from, to, before, after)) in path.iter().enumerate() {
        let r = critique_pbrs(
            &mut critic,
            &step(&column[from], &column[to], "MOVE S 8"),
            &obj,
            before.then_some(&target),
            after.then_some(&target),
            0,
        );
        if !after {
            // The potential of one tile, held all through the curse: its standing share, whatever the retreat.
            let expected = (PBRS_GAMMA - 1.0) * phi(1);
            assert!(approx(pbrs(&r), expected), "a cursed step: {} != {expected}", pbrs(&r));
        }
        if (from, to, before, after) == (11, 11, false, true) {
            // The retreat's ten tiles are charged when the targets return: the plain difference from the held
            // potential, with no interest on the 11 steps between.
            let expected = PBRS_GAMMA * phi(11) - phi(1);
            assert!(approx(pbrs(&r), expected), "{} != {expected}", pbrs(&r));
        }
        discounted += PBRS_GAMMA.powi(t as i32) * pbrs(&r);
    }
    let telescoped = PBRS_GAMMA.powi(path.len() as i32) * phi(0) - phi(2);
    assert!((discounted - telescoped).abs() < 1e-12, "{discounted} != {telescoped}");

    // A room entered in the gap forgets it: the new room's first defined step pays nothing.
    let mut critic = GameplayCritic::new(true, 1.0, 0.0);
    critique_pbrs(&mut critic, &step(&column[1], &column[1], "WAIT 8"), &obj, Some(&target), None, 0);
    critique_pbrs(&mut critic, &step(&column[1], &column[2].room(EAST), "MOVE S 8"), &obj, None, None, 0);
    let r = critique_pbrs(&mut critic, &step(&column[2], &column[3], "MOVE S 8"), &obj, None, Some(&target), 0);
    assert_eq!(pbrs(&r), 0.0);
}

/// One stretch without a potential for [`a_long_gap_pays_no_more_than_a_potential`]: Link `held` tiles from the target
/// when it starts, `steps` steps of `frames` frames without one (on `gap`, the wavefront of those states: None, or
/// one his tile is not on), then the target `back` tiles from him. Returns the terms paid: the step into the gap,
/// the steps inside it, the step where the potential returns.
fn play_gap(held: usize, gap: Option<&Wavefront>, frames: u32, steps: usize, back: usize) -> Vec<f64> {
    let mut critic = GameplayCritic::new(true, 1.0, 0.0);
    let obj = objective(&[EAST]);
    let at = Ram::new(); // tile (15, 10)
    let away = Ram::new().link(160, 149); // tile (20, 11): on no wavefront here
    let target = |tiles: usize| Wavefront::from_distances([((15, 10), tiles as i32)]);
    let framed = |from: &Ram, to: &Ram| Change { frames, ..step(from, to, "WAIT 8") };
    let mut paid = Vec::with_capacity(steps + 1);
    // The step into the gap leaves a defined potential; the steps inside it walk off and back; the last has one again.
    paid.push(pbrs(&critique_pbrs(&mut critic, &framed(&at, &away), &obj, Some(&target(held)), gap, 0)));
    for k in 1..steps {
        let (from, to) = if k % 2 == 1 { (&away, &at) } else { (&at, &away) };
        paid.push(pbrs(&critique_pbrs(&mut critic, &framed(from, to), &obj, gap, gap, 0)));
    }
    let last = if steps % 2 == 1 { &away } else { &at };
    paid.push(pbrs(&critique_pbrs(&mut critic, &framed(last, &at), &obj, gap, Some(&target(back)), 0)));
    paid
}

/// PbrsFix (RewardHunt, Dec 22; 2.0.6.0): a stretch without a potential, however long and whatever made it, pays no
/// step more than a potential is worth. From 2.0.3.0 to 2.0.5.x the step where the potential returned paid the held
/// one with the gap's compound interest, γ^(−gap / 8): +293,031,584 on one SWORD step of a real game (2.0.5.0's
/// `route-po-fresh/00004441-win`, 7x0d, frame 108297: 16,622 frames at the W wall without a potential, the last one a
/// quarter), a mean of 2.1e12 an episode in `gen7-wallmaster-7x0d/7x0d`'s iteration 847. The kinds of gap are the
/// two the critic can meet (a wavefront Link's tile is not on, and none), at the lengths and potentials 2.0.5.0's
/// whole games hold and far past them.
#[test]
fn a_long_gap_pays_no_more_than_a_potential() {
    // A wavefront Link's tile is not on (no target he can walk to: the sword cursed, a monster over the water or in
    // the wall, a door still shut; or no target at all: nothing left to do), and no wavefront (the game over).
    let elsewhere = Wavefront::from_distances([((3, 3), 0)]);
    let nowhere = Wavefront::from_distances([]);
    // (what, the gap states' wavefront, frames a step, steps, tiles to the target before, tiles after)
    let gaps: [(&str, Option<&Wavefront>, u32, usize, usize, usize); 8] = [
        ("7x0d as recorded: 16,622 frames of 17-frame steps, 5 tiles before and after", Some(&elsewhere), 17, 978, 5, 5),
        ("7x0d ten times as long", Some(&elsewhere), 17, 9780, 5, 5),
        ("no target at all for a long visit, then one across the room", Some(&nowhere), 16, 2000, 3, 62),
        ("from the far end of the room's longest way to on the target", Some(&elsewhere), 16, 2000, 62, 0),
        ("no wavefront", None, 16, 2000, 10, 10),
        ("one step of 4,000 frames (a ride, a warp, a walk the game plays)", Some(&elsewhere), 4000, 1, 10, 30),
        ("three steps of 60,000 frames", None, 60_000, 3, 62, 62),
        ("a single 1-frame step", Some(&nowhere), 1, 1, 7, 9),
    ];
    let phi = |tiles: usize| -(tiles as f64) / 20.0;
    for (what, gap, frames, steps, held, back) in gaps {
        let paid = play_gap(held, gap, frames, steps, back);
        assert_eq!(paid.len(), steps + 1, "{what}");
        let discount = PBRS_GAMMA.powf(f64::from(frames) / 8.0);
        // Every step that ends without a potential: the standing share of the held one, never more than it.
        let share = (discount - 1.0) * phi(held);
        for (k, &term) in paid[..steps].iter().enumerate() {
            let bounded = (0.0..=-phi(held)).contains(&term);
            assert!(approx(term, share) && bounded, "{what}: step {k} paid {term}, not {share}");
        }
        // The step where it returns: the plain difference, inside [Φ(now), −Φ(held)].
        let (returned, expected) = (paid[steps], discount * phi(back) - phi(held));
        assert!(approx(returned, expected), "{what}: the return paid {returned}, not {expected}");
        assert!((phi(back)..=-phi(held)).contains(&returned), "{what}: the return paid {returned}");
        // The discounted sum telescopes through the gap: γ^T Φ(end) − Φ(start).
        let discounted: f64 = paid.iter().enumerate().map(|(k, term)| discount.powi(k as i32) * term).sum();
        let telescoped = discount.powi(steps as i32 + 1) * phi(back) - phi(held);
        assert!((discounted - telescoped).abs() < 1e-9, "{what}: {discounted} != {telescoped}");
        // What 2.0.5.x paid on the return step, for the record: the held potential with the gap's interest.
        if steps == 978 {
            let before = discount * phi(back) - phi(held) / discount.powi(steps as i32);
            assert!(before > 2.9e8 && returned < 0.011, "{what}: {before} then, {returned} now");
        }
    }
}

/// The loop check (PbrsFix, the lead's): leaving for a state without a target and coming back can't be milked. Link
/// stands a tile from the target; it vanishes (a Bubble's touch); he walks ten tiles off for free; it returns; he
/// walks the ten tiles back, paid; and again. Starting the potential afresh on its return would pay him the walk back
/// every time (+0.5 a loop: the curse's free walk, FableReward82 P1). Held, the retreat is charged when the target
/// returns: twenty loops are worth to the trainer exactly what standing still a tile from the target for the same
/// frames is, and what they pay undiscounted is the standing shares alone. The other way round (leaving from far,
/// returning near) is paid once for the approach it is and never again.
#[test]
fn a_loop_through_a_no_target_state_is_worth_what_standing_still_is() {
    let obj = objective(&[EAST]);
    let column: Vec<Ram> = (0..12u8).map(|k| Ram::new().link(120, 141 + 8 * k)).collect();
    let target = Wavefront::from_distances((0..12).map(|k| ((15, 10 + k), k)));
    let phi = |k: usize| -(k as f64) / 20.0;
    // One loop from `near` and back to it: (from, to, prev wavefront?, wavefront?).
    let lap = |near: usize, far: usize| {
        let mut path = vec![(near, near, true, false)];
        path.extend((near..far).map(|k| (k, k + 1, false, false)));
        path.push((far, far, false, true));
        path.extend((near + 1..=far).rev().map(|k| (k, k - 1, true, true)));
        path
    };
    for (near, far) in [(1, 11), (0, 11), (4, 5)] {
        let (mut looping, mut standing) = (GameplayCritic::new(true, 1.0, 0.0), GameplayCritic::new(true, 1.0, 0.0));
        let (mut looped, mut stood, mut undiscounted, mut shares) = (0.0, 0.0, 0.0, 0.0);
        let path: Vec<_> = std::iter::repeat_n(lap(near, far), 20).flatten().collect();
        for (t, &(from, to, before, after)) in path.iter().enumerate() {
            let moved = step(&column[from], &column[to], "MOVE S 8");
            let r = critique_pbrs(&mut looping, &moved, &obj, before.then_some(&target), after.then_some(&target), 0);
            let still = critique_with(&mut standing, &step(&column[near], &column[near], "WAIT 8"), &obj, Some(&target), 0);
            looped += PBRS_GAMMA.powi(t as i32) * pbrs(&r);
            stood += PBRS_GAMMA.powi(t as i32) * pbrs(&still);
            undiscounted += pbrs(&r);
            // The standing share of the potential the step ends on: its own, or the one held for it.
            shares += (PBRS_GAMMA - 1.0) * phi(if after { to } else { near });
        }
        let worth = (PBRS_GAMMA.powi(path.len() as i32) - 1.0) * phi(near);
        assert!((looped - worth).abs() < 1e-9 && (stood - worth).abs() < 1e-9, "{near}-{far}: {looped}, {stood}, {worth}");
        assert!((undiscounted - shares).abs() < 1e-9, "{near}-{far}: {undiscounted} paid, the shares are {shares}");
        // No more than standing at the far end all that time would pay, where a fresh start pays the walks back too.
        let fresh_start = 20.0 * (phi(near) - phi(far));
        assert!(undiscounted <= path.len() as f64 * (PBRS_GAMMA - 1.0) * phi(far) && undiscounted < fresh_start / 2.0);
    }

    // The other way: the target vanishes with Link far off, he walks up in the gap and is paid the approach once,
    // when it returns; walking back out and repeating pays it back each time.
    let mut critic = GameplayCritic::new(true, 1.0, 0.0);
    let mut path = vec![(11, 11, true, false)];
    path.extend((1..11).rev().map(|k| (k + 1, k, false, false)));
    path.push((1, 1, false, true));
    path.extend((1..11).map(|k| (k, k + 1, true, true)));
    let mut discounted = 0.0;
    let path: Vec<_> = std::iter::repeat_n(path, 20).flatten().collect();
    for (t, &(from, to, before, after)) in path.iter().enumerate() {
        let moved = step(&column[from], &column[to], "MOVE N 8");
        let r = critique_pbrs(&mut critic, &moved, &obj, before.then_some(&target), after.then_some(&target), 0);
        discounted += PBRS_GAMMA.powi(t as i32) * pbrs(&r);
    }
    let worth = (PBRS_GAMMA.powi(path.len() as i32) - 1.0) * phi(11);
    assert!((discounted - worth).abs() < 1e-9, "{discounted} != {worth}");
}

#[test]
fn wallmaster_rooms_discourage_the_walls() {
    let mut base = Ram::new();
    base.enemy(5, enemy::WALLMASTER, 200, 100);
    let center = base.link(64, 141); // tile (8, 10)
    let wall = base.link(32, 141); // tile (4, 10): on the west wall band
    let obj = objective(&[EAST]);
    let r = critique_with(
        &mut critic(),
        &step(&center, &wall, "MOVE W 16"),
        &obj,
        None,
        0,
    );
    assert_eq!(names(&r), ["penalty-moved-onto-wallmaster"]);
    assert_eq!(value(&r, "penalty-moved-onto-wallmaster"), -REWARD_TINY);
    let r = critique_with(&mut critic(), &step(&wall, &wall, "SWORD N"), &obj, None, 0);
    assert!(r.contains("penalty-fighting-wallmaster"));
    let r = critique_with(
        &mut critic(),
        &step(&wall, &center, "MOVE E 16"),
        &obj,
        None,
        0,
    );
    assert_eq!(names(&r), ["reward-moved-off-wallmaster"]);
    assert!(approx(
        value(&r, "reward-moved-off-wallmaster"),
        REWARD_TINY - REWARD_MINIMUM
    ));
    // The wall tile is the objective (the exit): no penalty.
    let exit = Objective {
        targets: [Target::Tile((4, 10))].into_iter().collect(),
        ..objective(&[EAST])
    };
    let r = critique_with(
        &mut critic(),
        &step(&center, &wall, "MOVE W 16"),
        &exit,
        None,
        0,
    );
    assert!(r.is_empty(), "{:?}", names(&r));
    // No Wallmaster: walls are fine.
    let plain = Ram::new();
    let r = critique_with(
        &mut critic(),
        &step(&plain.link(64, 141), &plain.link(32, 141), "MOVE W 16"),
        &obj,
        None,
        0,
    );
    assert!(r.is_empty());
}

#[test]
fn opening_a_bomb_wall_pays_once() {
    let Some(nes) = common::open_core() else {
        return;
    };
    let mut s = zelda::Session::new(nes, MAP.clone());
    let mut rng = <rand_chacha::ChaCha8Rng as rand::SeedableRng>::seed_from_u64(0);
    s.load(
        &common::load_named_state("1_44w_0").unwrap(),
        &Default::default(),
        &mut rng,
    )
    .unwrap();
    let closed = Ram(*s.state().ram());
    // $EE: doors opened in this visit (S = bit 2).
    let mut open = closed.clone();
    open.0[0xEE] |= 0x04;
    let mut critic = critic();
    let r = critique(&mut critic, &step(&closed, &open, "MOVE S 8"));
    assert_eq!(value(&r, "reward-opened-bomb-wall"), REWARD_LARGE);
    assert!(
        !critique(&mut critic, &step(&closed, &open, "MOVE S 8"))
            .contains("reward-opened-bomb-wall")
    );
    // A new episode may earn it again.
    critic.clear();
    assert!(
        critique(&mut critic, &step(&closed, &open, "MOVE S 8"))
            .contains("reward-opened-bomb-wall")
    );
}

/// `reward.overworld_walls` (the owner, Dec 22): 0:0x2c's rock wall, opened, pays once an episode as a dungeon's bomb wall
/// does; nothing without the switch.
#[test]
fn opening_an_overworld_rock_wall_pays_under_its_switch() {
    let Some(nes) = common::open_core() else {
        return;
    };
    let mut s = zelda::Session::new(nes, MAP.clone());
    let mut rng = <rand_chacha::ChaCha8Rng as rand::SeedableRng>::seed_from_u64(0);
    s.load(&common::load_named_state("d3first_0_2cw_0").unwrap(), &Default::default(), &mut rng).unwrap();
    let closed = Ram(*s.state().ram());
    assert!(closed.view().ow_bomb_secret_closed());
    // asm:Secret_RevealAndFlagTileObj: the room's flag $80.
    let mut open = closed.clone();
    open.0[zelda::room_entry::ROOM_FLAGS_OW as usize + 0x2C] |= 0x80;
    let opened = step(&closed, &open, "MOVE S 8");
    assert!(!critique(&mut critic(), &opened).contains("reward-opened-bomb-wall"), "off");
    let mut on = critic();
    on.overworld_walls = true;
    assert_eq!(value(&critique(&mut on, &opened), "reward-opened-bomb-wall"), REWARD_LARGE);
    assert!(!critique(&mut on, &opened).contains("reward-opened-bomb-wall"), "once");
    on.clear();
    assert!(!critique(&mut on, &step(&open, &open, "MOVE S 8")).contains("reward-opened-bomb-wall"), "found open");
    assert!(critique(&mut on, &opened).contains("reward-opened-bomb-wall"), "a new episode");
}

#[test]
fn unknown_reward_profile_is_a_config_error() {
    let mut config = SpecialistConfig::from_yaml(
        "name: t\nrooms: ['(1, 0x44)']\nsuccess: [exit-correct]\n",
        "t.yaml",
        None,
    )
    .unwrap();
    config.reward_profile = "fancy".into();
    let err = GameplayCritic::for_config(&config).unwrap_err();
    assert_eq!(
        err.to_string(),
        "specialists/t.yaml: reward_profile: unknown \"fancy\"; known: [\"default\"]"
    );
}

// --- end conditions ---

fn ends(
    conditions: &mut EndConditions,
    change: &Change,
    next_rooms: &[MapLocation],
    tail: u32,
) -> Option<String> {
    let objective = objective(next_rooms);
    conditions.check(&StepView {
        change,
        prev_objective: &objective,
        map: &MAP,
        linger_tail_steps: tail,
    })
}

fn conditions(success: &[&str], one_room: bool, no_progress: Option<u32>) -> EndConditions {
    let success: Vec<String> = success.iter().map(|s| s.to_string()).collect();
    EndConditions::new(&[ROOM, EAST], &success, one_room, no_progress, None, 2000)
}

#[test]
fn endings_fire_in_priority_order() {
    let base = Ram::new();
    let all = [TRIFORCE_COLLECTED, BOSS_DEAD_AND_HEART, EXIT_CORRECT];
    // Dying while the room changes, the triforce is taken and the heart container appears: death first.
    let far = base.room(MapLocation::new(1, 0x22, false));
    let everything = far
        .with(Var::Mode, 17)
        .with(Var::Triforce, 1)
        .with(Var::HeartsAndContainers, 0x33);
    let mut wm = base.clone();
    wm.enemy(5, enemy::WALLMASTER, 200, 100);
    let mut c = conditions(&all, false, None);
    assert_eq!(
        ends(&mut c, &step(&wm, &everything, "WAIT 8"), &[], 0).as_deref(),
        Some(DEATH)
    );
    // Alive: the triforce exempts the jump from being a Wallmaster grab.
    let alive = everything.with(Var::Mode, 5);
    assert_eq!(
        ends(&mut c, &step(&wm, &alive, "WAIT 8"), &[], 0).as_deref(),
        Some(TRIFORCE_COLLECTED)
    );
    let no_triforce = alive.with(Var::Triforce, 0);
    assert_eq!(
        ends(&mut c, &step(&wm, &no_triforce, "WAIT 8"), &[], 0).as_deref(),
        Some(WALLMASTERED)
    );
    assert_eq!(
        ends(&mut c, &step(&base, &no_triforce, "WAIT 8"), &[], 0).as_deref(),
        Some(BOSS_DEAD_AND_HEART)
    );
    // Without those successes listed, the same step is just a wrong exit.
    let mut plain = conditions(&[EXIT_CORRECT], false, None);
    assert_eq!(
        ends(&mut plain, &step(&base, &alive, "WAIT 8"), &[], 0).as_deref(),
        Some(EXIT_WRONG)
    );
}

#[test]
fn wallmaster_grab_needs_a_wallmaster_and_a_jump() {
    let mut wm = Ram::new();
    wm.enemy(5, enemy::WALLMASTER, 200, 100);
    let far = MapLocation::new(1, 0x73, false);
    let mut c = conditions(&[EXIT_CORRECT], true, None);
    // One room over through a door is an exit, not a grab.
    let next = step(&wm, &wm.room(EAST), "MOVE E 8");
    assert_eq!(
        ends(&mut c, &next, &[EAST], 0).as_deref(),
        Some(EXIT_CORRECT)
    );
    assert_eq!(
        ends(&mut c, &step(&wm, &wm.room(far), "WAIT 8"), &[], 0).as_deref(),
        Some(WALLMASTERED)
    );
    // The same jump without a Wallmaster in the room before is a plain wrong exit.
    let plain = Ram::new();
    assert_eq!(
        ends(&mut c, &step(&plain, &wm.room(far), "WAIT 8"), &[], 0).as_deref(),
        Some(EXIT_WRONG)
    );
}

#[test]
fn room_exits_follow_the_family_and_enter_room_successes() {
    let base = Ram::new();
    let east = base.room(EAST);
    let mut c = conditions(&[EXIT_CORRECT], false, None);
    // Correct exit into another room of the family: the episode goes on.
    assert_eq!(
        ends(&mut c, &step(&base, &east, "MOVE E 8"), &[EAST], 0),
        None
    );
    let mut one = conditions(&[EXIT_CORRECT], true, None);
    assert_eq!(
        ends(&mut one, &step(&base, &east, "MOVE E 8"), &[EAST], 0).as_deref(),
        Some(EXIT_CORRECT)
    );
    let west = base.room(MapLocation::new(1, 0x43, false));
    assert_eq!(
        ends(&mut c, &step(&base, &west, "MOVE W 8"), &[EAST], 0).as_deref(),
        Some(EXIT_WRONG)
    );
    // An enter-room success names the room, even inside the family.
    let target = enter_room_name(EAST);
    let mut enter = conditions(&[&target], false, None);
    assert_eq!(
        ends(&mut enter, &step(&base, &east, "MOVE E 8"), &[EAST], 0),
        Some(target)
    );
    // Leaving the family through a correct exit is exit-correct.
    let out = MapLocation::new(1, 0x34, false);
    assert_eq!(
        ends(&mut c, &step(&base, &base.room(out), "MOVE N 8"), &[out], 0).as_deref(),
        Some(EXIT_CORRECT)
    );
}

#[test]
fn timeout_catches_stuck_link_and_rooms_without_progress() {
    let base = Ram::new();
    let still = step(&base, &base, "WAIT 8");
    let mut c = conditions(&[EXIT_CORRECT], false, None);
    for _ in 1..50 {
        assert_eq!(ends(&mut c, &still, &[EAST], 0), None);
    }
    assert_eq!(ends(&mut c, &still, &[EAST], 0).as_deref(), Some(STUCK));
    // Hitting something while standing still is not being stuck; clear() starts over.
    c.clear();
    let hitting = hits(still.clone(), &[(3, 1)]);
    for _ in 0..100 {
        assert_eq!(ends(&mut c, &hitting, &[EAST], 0), None);
    }
    c.clear();
    // Moving around one room for more than 2000 steps is no progress.
    let (a, b) = (base.link(120, 133), base.link(120, 141));
    let (there, back) = (step(&a, &b, "MOVE S 8"), step(&b, &a, "MOVE N 8"));
    let mut ending = None;
    let mut n = 0;
    while ending.is_none() {
        n += 1;
        ending = ends(&mut c, if n % 2 == 0 { &there } else { &back }, &[EAST], 0);
        assert!(n <= 2001, "never ended");
    }
    assert_eq!((ending.as_deref(), n), (Some(NO_PROGRESS), 2001));
}

/// Round 28: decisions made or ended while a Like-Like holds Link (`IsLinkParalyzed` `$512`) are not counted toward
/// the position limit (he cannot move until it dies): a hold of any length is not `stuck`, the count from before the
/// hold is kept (not begun anew), and standing still after it counts on.
#[test]
fn a_hold_does_not_count_toward_stuck() {
    let base = Ram::new();
    let mut held = base.clone();
    held.0[0x512] = 1;
    let (still, caught, holding, freed) =
        (step(&base, &base, "WAIT 8"), step(&base, &held, "WAIT 8"), step(&held, &held, "SWORD N"), step(&held, &base, "SWORD N"));
    let mut c = conditions(&[EXIT_CORRECT], false, None);
    for _ in 0..30 {
        assert_eq!(ends(&mut c, &still, &[EAST], 0), None);
    }
    assert_eq!(ends(&mut c, &caught, &[EAST], 0), None);
    for _ in 0..500 {
        assert_eq!(ends(&mut c, &holding, &[EAST], 0), None);
    }
    assert_eq!(ends(&mut c, &freed, &[EAST], 0), None);
    // 30 counted before the hold: the 20th still decision after it is the 50th.
    for _ in 1..20 {
        assert_eq!(ends(&mut c, &still, &[EAST], 0), None);
    }
    assert_eq!(ends(&mut c, &still, &[EAST], 0).as_deref(), Some(STUCK));
}

/// F078: the no-new-room limit follows the specialist's max_steps: with max_steps 3000 a one_room episode moving
/// in its room has no ending through step 3000 (the env's `max-steps` truncation comes first).
#[test]
fn the_no_progress_limit_follows_max_steps() {
    let base = Ram::new();
    let (a, b) = (base.link(120, 133), base.link(120, 141));
    let (there, back) = (step(&a, &b, "MOVE S 8"), step(&b, &a, "MOVE N 8"));
    let success = vec![EXIT_CORRECT.to_owned()];
    let mut c = EndConditions::new(&[ROOM, EAST], &success, true, None, None, 3000);
    for n in 1..=3000 {
        assert_eq!(ends(&mut c, if n % 2 == 0 { &there } else { &back }, &[EAST], 0), None, "step {n}");
    }
}

#[test]
fn no_room_progress_replaces_the_timeout() {
    let base = Ram::new();
    let still = step(&base, &base, "WAIT 8");
    let mut c = conditions(&[EXIT_CORRECT], false, Some(30));
    for _ in 0..100 {
        assert_eq!(
            ends(&mut c, &still, &[EAST], 29),
            None,
            "no stuck timeout either"
        );
    }
    assert_eq!(
        ends(&mut c, &still, &[EAST], 30).as_deref(),
        Some(NO_ROOM_PROGRESS)
    );
}

#[test]
fn no_damage_ends_attack_loops_that_never_connect() {
    let base = Ram::new();
    let swing = step(&base, &base, "SWORD E");
    let success = vec![EXIT_CORRECT.to_owned()];
    let mut c = EndConditions::new(&[ROOM, EAST], &success, false, Some(1000), Some(5), 2000);
    let swings = |c: &mut EndConditions, n: usize| {
        (0..n)
            .map(|_| ends(c, &swing, &[EAST], 0))
            .collect::<Vec<_>>()
    };
    assert!(swings(&mut c, 4).iter().all(Option::is_none));
    // Damage dealt, damage taken and a new room each restart the count; a swing that misses doesn't.
    for reset in [
        hits(step(&base, &base, "SWORD E"), &[(1, 1)]),
        step(&base, &base.with(Var::HeartsAndContainers, 0x21), "WAIT 8"),
        step(&base, &base.room(EAST), "MOVE E 8"),
    ] {
        assert_eq!(ends(&mut c, &reset, &[EAST], 0), None);
        assert!(swings(&mut c, 4).iter().all(Option::is_none));
    }
    assert_eq!(swings(&mut c, 1), [Some(NO_DAMAGE.to_owned())]);
    // Endings count observed damage only: a look-ahead's credit on the firing step doesn't restart the count.
    c.clear();
    assert!(swings(&mut c, 4).iter().all(Option::is_none));
    let fired = predicted(step(&base, &base, "SWORD E"), &[(1, 1)]);
    assert_eq!(ends(&mut c, &fired, &[EAST], 0).as_deref(), Some(NO_DAMAGE));
    c.clear();
    assert!(swings(&mut c, 4).iter().all(Option::is_none), "reset starts over");
}

#[test]
fn classification_errors_say_what_to_fix() {
    let success = vec![EXIT_CORRECT.to_owned()];
    let mut endings = IndexMap::new();
    endings.insert(MAX_STEPS.to_owned(), "great".to_owned());
    let err = classify_ending(MAX_STEPS, &success, &endings).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Bad outcome \"great\" for ending \"max-steps\""
    );
    endings.clear();
    endings.insert(WALLMASTERED.to_owned(), HARD_FAILURE.to_owned());
    let err = classify_ending("enter-room:1:0x45", &success, &endings).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.starts_with("Ending \"enter-room:1:0x45\" is not classified"),
        "{msg}"
    );
    assert!(
        msg.contains("exit-correct") && msg.contains("list it in the specialist's success/endings"),
        "{msg}"
    );
    // A specialist override wins over the central table.
    endings.insert(DEATH.to_owned(), "soft-failure".to_owned());
    assert_eq!(
        classify_ending(DEATH, &success, &endings),
        Ok("soft-failure")
    );
}

// --- reward.heart_value (round 25) ---

/// `goriya` (whose rooms hold 1:0x44) with `reward.heart_value` set to `exit`, `potential`, `low_health`.
fn heart_config(exit: bool, potential: f64, low_health: f64) -> SpecialistConfig {
    let mut config = (*common::game_data().specialist("goriya").unwrap()).clone();
    config.reward.heart_value = env::config::HeartValueConfig { exit, potential, low_health, ..Default::default() };
    config
}

/// d2first's step 60 is 1:0x44 W -> E (goriya), step 61 1:0x45 W -> N (wallmaster) (64 and 65 before round 31's
/// Dungeon 1).
fn heart_context(values: &env::heart_value::HeartValues, next: Option<usize>) -> HeartContext<'_> {
    HeartContext { values: Some(values), step: Some(60), next, clips: true }
}

fn score(config: &SpecialistConfig, change: &Change, heart: &HeartContext) -> env::rewards::Scored {
    score_scaled(config, change, heart, 1.0)
}

fn score_scaled(config: &SpecialistConfig, change: &Change, heart: &HeartContext, scale: f64) -> env::rewards::Scored {
    let objective = objective(&[EAST]);
    let mut critic = GameplayCritic::for_config(config).unwrap();
    let mut ends = EndConditions::new(
        &config.rooms,
        &config.success,
        config.one_room,
        None,
        None,
        config.max_steps as u32,
    );
    let c = Critique {
        change,
        map: &MAP,
        prev_objective: &objective,
        objective: &objective,
        prev_wavefront: None,
        wavefront: None,
        quiet_steps: 0,
    };
    score_step(config, &mut critic, &mut ends, &c, scale, 1, &change.state, heart).unwrap()
}

/// Off (the default) is today's reward exactly: the table and the route steps change nothing.
#[test]
fn heart_value_off_is_todays_reward() {
    let data = common::game_data();
    let values = data.heart_values.as_deref().expect("triforce/heart_value.json ships with the route");
    let config = heart_config(false, 0.0, 0.0);
    assert_eq!(config.reward.heart_value, env::config::HeartValueConfig::default());
    assert!(data.heart_values_for(&config, "d2first").is_none(), "off reads no table");
    let full = Ram::new();
    let hurt = full.with(Var::HeartsAndContainers, 0x21).with(Var::PartialHearts, 0x7F); // 1.5 of 3
    let pickup = step(&hurt, &hurt.with(Var::PartialHearts, 0xFF), "WAIT 8");
    let hit = step(&full, &hurt, "WAIT 8");
    let exit = step(&hurt, &hurt.room(EAST), "MOVE E 8");
    for change in [&pickup, &hit, &exit] {
        let without = score(&config, change, &HeartContext::default());
        let with = score(&config, change, &heart_context(values, Some(61)));
        assert_eq!(without.rewards.terms().collect::<Vec<_>>(), with.rewards.terms().collect::<Vec<_>>());
        assert_eq!(without.rewards.value().to_bits(), with.rewards.value().to_bits());
        assert_eq!((without.ending, without.outcome), (with.ending, with.outcome));
    }
    let scored = score(&config, &exit, &heart_context(values, Some(61)));
    assert_eq!(scored.outcome, Some("success"));
    let terminal = scored.rewards.get("reward-terminal-success").unwrap().value;
    assert!(approx(terminal, env::rewards::success_reward_value(1.5, 3.0, 0.5)), "{terminal}");
}

/// `potential`: a change of hearts pays scale × (V(step, after) − V(step, before)), outside the step's clamp;
/// `low_health`: the hit penalty grows with the hearts lost; `exit`: the success terminal's health part is
/// V(next step, hearts) / V(next step, max).
#[test]
fn heart_value_terms() {
    let data = common::game_data();
    let values = data.heart_values.as_deref().unwrap();
    let curve = |step: usize| values.curve(Some(step), true).unwrap();
    let full = Ram::new();
    let low = full.with(Var::HeartsAndContainers, 0x20).with(Var::PartialHearts, 0x7F); // 0.5 of 3
    let one = full.with(Var::HeartsAndContainers, 0x20).with(Var::PartialHearts, 0xFF); // 1 of 3
    let heart = heart_context(values, Some(61));

    // A hit from 1 to 0.5 hearts at 1:0x44: the flat −0.25, then 20 × ΔV unclamped.
    let config = heart_config(false, 20.0, 0.0);
    let hit = step(&one, &low, "WAIT 8");
    let r = score(&config, &hit, &heart).rewards;
    let dv = curve(60).at(0.5) - curve(60).at(1.0);
    assert!(dv < -0.1, "a heart at one heart is worth much: {dv}");
    assert!(approx(value(&r, "penalty-heart-value"), 20.0 * dv));
    assert!(approx(r.value(), -REWARD_SMALL + 20.0 * dv), "the term is outside the clamp: {}", r.value());
    // The pickup back pays the same.
    let r = score(&config, &step(&low, &one, "WAIT 8"), &heart).rewards;
    assert!(approx(value(&r, "reward-heart-value"), -20.0 * dv));
    // Off the route or without a curve: no term.
    let r = score(&config, &hit, &HeartContext { step: None, ..heart }).rewards;
    assert!(!r.contains("penalty-heart-value"));
    // cap 1 (the 20 × ΔV above is past 2): a hit Link lives through and the pickup back keep their full price; the
    // killing hit (0.5 hearts to none) costs 1; a cap above the term changes nothing.
    let mut capped = config.clone();
    capped.reward.heart_value.cap = 1.0;
    let mut capped = capped.validated("cap", None).unwrap();
    assert!(approx(value(&score(&capped, &hit, &heart).rewards, "penalty-heart-value"), 20.0 * dv));
    let back = score(&capped, &step(&low, &one, "WAIT 8"), &heart).rewards;
    assert!(approx(value(&back, "reward-heart-value"), -20.0 * dv));
    let dead = low.with(Var::HeartsAndContainers, 0x20).with(Var::PartialHearts, 0).with(Var::Mode, zelda::game::MODE_DYING);
    let kill = step(&low, &dead, "WAIT 8");
    assert!(20.0 * (curve(60).at(0.0) - curve(60).at(0.5)) < -1.0, "the killing hit is past the cap");
    assert!(approx(value(&score(&capped, &kill, &heart).rewards, "penalty-heart-value"), -1.0));
    capped.reward.heart_value.cap = 100.0;
    assert!(approx(value(&score(&capped, &hit, &heart).rewards, "penalty-heart-value"), 20.0 * dv));
    let mut negative = capped.clone();
    negative.reward.heart_value.cap = -1.0;
    assert!(negative.validated("cap", None).is_err(), "a negative cap is refused");

    // low_health 2: the hit's penalty × (1 + 2 × (1 − 0.5 / 3)).
    let config = heart_config(false, 0.0, 2.0);
    let r = score(&config, &hit, &heart).rewards;
    assert!(approx(value(&r, "penalty-heart-value"), -REWARD_SMALL * 2.0 * (1.0 - 0.5 / 3.0)));

    // exit: 20 × (0.5 + 0.5 × V(61, 1) / V(61, top)) instead of 20 × (0.5 + 0.5 × 1/3).
    let config = heart_config(true, 0.0, 0.0);
    let exit = step(&one, &one.room(EAST), "MOVE E 8");
    let r = score(&config, &exit, &heart).rewards;
    let priced = 20.0 * (0.5 + 0.5 * curve(61).at(1.0) / curve(61).top());
    assert!(approx(value(&r, "reward-terminal-success"), priced));
    // No next step (off the route): the linear fraction.
    let r = score(&config, &exit, &HeartContext { next: None, ..heart }).rewards;
    assert!(approx(value(&r, "reward-terminal-success"), env::rewards::success_reward_value(1.0, 3.0, 0.5)));
}

/// A `cap: 20` (d3first's first cap; the tasks state 1 since TrapRoom's arms) at `potential: 57` on its largest
/// survived hit (7:0x1c from W, route step 171): a 2-heart hit from 2.5 hearts and the two 1-heart pickups back net
/// no more than zero (capping the hit made them net +14); a killing hit is capped, and with the terminal failure
/// costs at most 40.
#[test]
fn heart_value_cap_prices_only_the_killing_hit() {
    let data = common::game_data();
    let mut config = heart_config(false, 57.0, 0.0);
    config.reward.heart_value.cap = 20.0;
    let config = config.validated("cap", None).unwrap();
    let values = data.heart_values_for(&config, "d3first").expect("heart_value.d3first.json prices d3first");
    let row = &values.steps[171];
    assert_eq!((row.room.as_str(), row.entry.as_str()), ("7:0x1c", "W"));
    let heart = HeartContext { values: Some(values), step: Some(171), next: None, clips: true };
    let hearts = |h: u8| Ram::new().with(Var::HeartsAndContainers, 0x80 | h).with(Var::PartialHearts, 0x7F);
    let (h25, h05, h15) = (hearts(2), hearts(0), hearts(1));
    let heart_terms = |change: &Change| {
        let r = score(&config, change, &heart).rewards;
        r.terms().filter(|(name, _)| name.ends_with("-heart-value")).map(|(_, v)| v).sum::<f64>()
    };
    let hit = heart_terms(&step(&h25, &h05, "WAIT 8"));
    assert!(hit < -20.0, "the survived hit keeps its full price: {hit}");
    let round = hit + heart_terms(&step(&h05, &h15, "WAIT 8")) + heart_terms(&step(&h15, &h25, "WAIT 8"));
    assert!(approx(round, 0.0), "a hit and the heals back net {round}");

    let dead = h05.with(Var::PartialHearts, 0).with(Var::Mode, zelda::game::MODE_DYING);
    let scored = score(&config, &step(&h25, &dead, "WAIT 8"), &heart);
    let killing = value(&scored.rewards, "penalty-heart-value");
    assert!(approx(killing, -20.0), "the killing hit is capped: {killing}");
    let terminal = value(&scored.rewards, "penalty-terminal-failure");
    assert!(killing + terminal >= -40.0 - 1e-9, "a death costs {killing} + {terminal}");
}

/// 2.0.4.0 (TrapRoom, the lead's fix 1): in a task that prices hearts, a failure ending other than a death (a wrong
/// exit, a stall named a failure) costs `penalty-heart-value-quit`, the killing blow's term from Link's hearts at the
/// end (capped like it), once, on the ending step; a death pays the blow itself and no quit term; a bootstrapped
/// truncation pays nothing; a task that doesn't price hearts is unchanged.
#[test]
fn heart_value_quit_prices_a_failure_like_the_killing_blow() {
    use env::rewards::{PENALTY_HEART_VALUE_QUIT, PENALTY_TERMINAL_FAILURE, is_unclamped};
    let data = common::game_data();
    let mut config = heart_config(false, 57.0, 0.0);
    config.reward.heart_value.cap = 20.0;
    let config = config.validated("cap", None).unwrap();
    let values = data.heart_values_for(&config, "d3first").expect("heart_value.d3first.json prices d3first");
    let heart = HeartContext { values: Some(values), step: Some(171), next: None, clips: true };
    let curve = values.curve(Some(171), true).unwrap();
    let blow = |h: f64| (57.0 * (curve.at(0.0) - curve.at(h))).max(-20.0);
    let hearts = |h: u8, partial: u8| Ram::new().with(Var::HeartsAndContainers, 0x80 | h).with(Var::PartialHearts, partial);
    let west = MapLocation::new(1, 0x43, false);
    assert!(is_unclamped(PENALTY_HEART_VALUE_QUIT));

    // A wrong exit at 2.5 and at 0.5 hearts: the blow's price from there, on top of the terminal 20.
    for (ram, h) in [(hearts(2, 0x7F), 2.5), (hearts(0, 0x7F), 0.5)] {
        let scored = score(&config, &step(&ram, &ram.room(west), "MOVE W 8"), &heart);
        assert_eq!(scored.ending.as_deref(), Some(EXIT_WRONG));
        let quit = value(&scored.rewards, PENALTY_HEART_VALUE_QUIT);
        assert!(quit < 0.0 && approx(quit, blow(h)), "{h} hearts: {quit} vs {}", blow(h));
        assert!(approx(value(&scored.rewards, PENALTY_TERMINAL_FAILURE), -20.0));
        // Outside the terminal clamp ([-20, 1]): the step's value reaches below −20 by the quit term.
        let total = scored.rewards.value();
        assert!(total >= -20.0 + quit - 1e-9 && total <= 1.0 + quit + 1e-9, "{total} with {quit}");
    }
    let exit = |ram: &Ram| step(ram, &ram.room(west), "MOVE W 8");
    // Scaled by the shaping scale with its cap, as the blow's term is; at scale 0, nothing.
    for (ram, h) in [(hearts(2, 0x7F), 2.5), (hearts(0, 0x7F), 0.5)] {
        let half = score_scaled(&config, &exit(&ram), &heart, 0.5);
        assert!(approx(value(&half.rewards, PENALTY_HEART_VALUE_QUIT), 0.5 * blow(h)), "{h} hearts at scale 0.5");
        assert!(!score_scaled(&config, &exit(&ram), &heart, 0.0).rewards.contains(PENALTY_HEART_VALUE_QUIT));
    }
    // Uncapped (`cap: 0`, the families' own `potential: 20` tasks): the whole blow.
    let mut uncapped = config.clone();
    uncapped.reward.heart_value.cap = 0.0;
    let full_blow = 57.0 * (curve.at(0.0) - curve.at(2.5));
    assert!(full_blow < -20.0, "{full_blow}");
    let r = score(&uncapped, &exit(&hearts(2, 0x7F)), &heart).rewards;
    assert!(approx(value(&r, PENALTY_HEART_VALUE_QUIT), full_blow));
    // Off the table (no curve for the step): nothing.
    let r = score(&config, &exit(&hearts(2, 0x7F)), &HeartContext { step: None, ..heart }).rewards;
    assert!(r.contains(PENALTY_TERMINAL_FAILURE) && !r.contains(PENALTY_HEART_VALUE_QUIT));
    // A failure ending reached with no hearts left (not the dying mode): no blow to price.
    let empty = hearts(0, 0);
    let r = score(&config, &exit(&empty), &heart);
    assert_eq!(r.ending.as_deref(), Some(EXIT_WRONG));
    assert!(!r.rewards.contains(PENALTY_HEART_VALUE_QUIT));
    // A death pays the capped blow as `penalty-heart-value`, and no quit term.
    let low = hearts(0, 0x7F);
    let dead = low.with(Var::PartialHearts, 0).with(Var::Mode, zelda::game::MODE_DYING);
    let scored = score(&config, &step(&low, &dead, "WAIT 8"), &heart);
    assert_eq!(scored.ending.as_deref(), Some(DEATH));
    assert!(approx(value(&scored.rewards, "penalty-heart-value"), blow(0.5)));
    assert!(!scored.rewards.contains(PENALTY_HEART_VALUE_QUIT));

    // A stall: `max-steps` truncates by default (bootstrapped: nothing charged); named a hard failure it ends as one
    // and is charged.
    let stall = |config: &SpecialistConfig| {
        let full = hearts(2, 0xFF);
        let change = step(&full, &full, "WAIT 8");
        let objective = objective(&[EAST]);
        let mut critic = GameplayCritic::for_config(config).unwrap();
        let mut ends = EndConditions::new(&config.rooms, &config.success, config.one_room, None, None, 2000);
        let c = Critique {
            change: &change,
            map: &MAP,
            prev_objective: &objective,
            objective: &objective,
            prev_wavefront: None,
            wavefront: None,
            quiet_steps: 0,
        };
        score_step(config, &mut critic, &mut ends, &c, 1.0, 5, &change.state, &heart).unwrap()
    };
    let mut short = config.clone();
    short.max_steps = 5;
    let s = stall(&short);
    assert!(s.truncated && s.ending.as_deref() == Some(MAX_STEPS));
    assert!(!s.rewards.contains(PENALTY_HEART_VALUE_QUIT), "a truncation is not charged");
    short.endings = IndexMap::from([(MAX_STEPS.to_owned(), HARD_FAILURE.to_owned())]);
    let s = stall(&short);
    assert!(s.terminated && s.outcome == Some(HARD_FAILURE));
    assert!(approx(value(&s.rewards, PENALTY_HEART_VALUE_QUIT), blow(3.0)));

    // A task that doesn't price hearts: the same wrong exit pays what it did.
    let off = heart_config(false, 0.0, 0.0);
    let ram = hearts(2, 0x7F);
    let exit = step(&ram, &ram.room(west), "MOVE W 8");
    let (with, without) = (score(&off, &exit, &heart), score(&off, &exit, &HeartContext::default()));
    assert!(!with.rewards.contains(PENALTY_HEART_VALUE_QUIT));
    assert_eq!(with.rewards.value().to_bits(), without.rewards.value().to_bits());
}

// --- reward.heart_value.min_per_heart (TrapPrice, Dec 11; 2.0.5.0's rule, HeartScale, Dec 13) ---

/// d3first's step 267, 9:0x30 from E (wizzrobe; its blade traps), 14 hearts at most; and its curve.
fn trap_room(values: &env::heart_value::HeartValues) -> (HeartContext<'_>, &env::heart_value::WayCurve) {
    let row = &values.steps[267];
    assert_eq!((row.room.as_str(), row.entry.as_str()), ("9:0x30", "E"));
    (HeartContext { values: Some(values), step: Some(267), next: None, clips: true }, values.curve(Some(267), true).unwrap())
}

/// Link with `h` hearts (a multiple of 0.5) of 14.
fn hearts_of_14(h: f64) -> Ram {
    let (filled, partial) = if h <= 0.0 { (0, 0) } else { (h.ceil() as u8 - 1, if h.fract() == 0.0 { 0xFF } else { 0x7F }) };
    Ram::new().with(Var::HeartsAndContainers, 0xD0 | filled).with(Var::PartialHearts, partial)
}

/// 2.0.5.0's priced task (`potential: 20, cap: 1`, `specialists/d3first/_heart_price.yaml`) with `min_per_heart`.
fn floored(min_per_heart: f64) -> SpecialistConfig {
    let mut config = heart_config(false, 20.0, 0.0);
    config.reward.heart_value.cap = 1.0;
    config.reward.heart_value.min_per_heart = min_per_heart;
    config.validated("floor", None).unwrap()
}

/// What a survived fall from `before` to `after` (both on the half-heart grid) pays under a floor of `floor` a heart:
/// each half-heart cell the larger in size of `potential` × its fall of V and `floor` × 0.5.
fn cellwise(curve: &env::heart_value::WayCurve, before: f64, after: f64, potential: f64, floor: f64) -> f64 {
    std::iter::successors(Some(after), |h| Some(h + 0.5))
        .take_while(|&h| h < before)
        .map(|lo| (potential * (curve.at(lo) - curve.at(lo + 0.5))).min(-floor * 0.5))
        .sum()
}

/// The sum of the step's heart-value terms (0 without one).
fn heart_terms(rewards: &StepRewards) -> f64 {
    rewards.terms().filter(|(name, _)| name.ends_with("-heart-value")).map(|(_, v)| v).sum()
}

/// `hundred`'s own table (the lead, Dec 27: a line, the same at every step until it has games to fit): at the priced tasks' rule a
/// heart lost costs 1.0, one won back pays 1.0, and a room left with more hearts pays more.
#[test]
fn heart_value_of_hundred_is_a_line_hearts_won_back_and_carried_out_count() {
    let mut config = floored(0.6);
    config.reward.heart_value.exit = true;
    let data = common::game_data();
    let values = data.heart_values_for(&config, "hundred").expect("heart_value.hundred.json prices hundred");
    let (room, next) = (&values.steps[255], &values.steps[256]);
    assert_eq!((room.room.as_str(), room.entry.as_str(), next.room.as_str()), ("8:0x1e", "S", "8:0x1f"));
    let heart = HeartContext { values: Some(values), step: Some(255), next: Some(256), clips: true };
    let mut moved = step(&hearts_of_14(5.0), &hearts_of_14(3.5), "MOVE E 8");
    (moved.health_lost, moved.observed.health_lost) = (1.5, 1.5);
    assert!(approx(heart_terms(&score(&config, &moved, &heart).rewards), -1.5));
    let mut healed = step(&hearts_of_14(3.5), &hearts_of_14(4.5), "MOVE E 8");
    (healed.health_gained, healed.observed.health_gained) = (1.0, 1.0);
    assert!(approx(heart_terms(&score(&config, &healed, &heart).rewards), 1.0));
    let left = |h: f64| heart.exit_fraction(h).unwrap();
    assert!(approx(20.0 * (left(14.0) - left(3.0)), 11.0));
}

/// Every half heart of 14 but none: the hearts a hit can leave Link alive at.
fn grid() -> impl Iterator<Item = f64> + Clone {
    (1..=28).map(|i| f64::from(i) * 0.5)
}

/// 2.0.5.0's rule is one block (`specialists/d3first/_heart_price.yaml`): wizzrobe@d3first resolves to it, writes its
/// floor (part of the config's identity: a manifest's effective task records it), and its Dungeon 9 twin
/// (`specialists/experiments/heart-scale/wizzrobe-57.yaml`) differs in its potential alone. Without the floor every
/// hit, heal, killing blow and quit at 9:0x30 pays exactly the potential's term, capped on the killing blow.
#[test]
fn heart_value_rule_is_one_block() {
    let data = common::game_data();
    let task = SpecialistConfig::from_file(&common::repo().join("specialists/d3first/wizzrobe.yaml"), Some(&data.map))
        .expect("wizzrobe@d3first");
    let rule = env::config::HeartValueConfig { exit: true, potential: 20.0, cap: 1.0, min_per_heart: 0.6, ..Default::default() };
    assert_eq!(task.reward.heart_value, rule);
    assert_eq!(serde_json::to_value(&task.reward.heart_value).unwrap()["min_per_heart"], 0.6);
    let without = env::config::HeartValueConfig { min_per_heart: 0.0, ..rule.clone() };
    assert!(serde_json::to_value(&without).unwrap().get("min_per_heart").is_none(), "absent is not written");
    let twin = SpecialistConfig::from_file(
        &common::repo().join("specialists/experiments/heart-scale/wizzrobe-57.yaml"),
        Some(&data.map),
    )
    .expect("the twin's task");
    assert_eq!(twin.reward.heart_value, env::config::HeartValueConfig { potential: 57.0, ..rule.clone() });
    let (base, mut twin) = (serde_json::to_value(&task).unwrap(), serde_json::to_value(&twin).unwrap());
    twin["reward"]["heart_value"]["potential"] = serde_json::json!(20.0);
    assert_eq!(twin, base, "the twin differs from wizzrobe@d3first in its potential alone");

    let config = floored(0.0);
    let values = data.heart_values_for(&config, "d3first").expect("heart_value.d3first.json prices d3first");
    let (heart, curve) = trap_room(values);
    for before in grid() {
        for after in std::iter::once(0.0).chain(grid()).filter(|&a| a != before) {
            let next = if after == 0.0 {
                hearts_of_14(0.0).with(Var::Mode, zelda::game::MODE_DYING)
            } else {
                hearts_of_14(after)
            };
            let r = score(&config, &step(&hearts_of_14(before), &next, "WAIT 8"), &heart).rewards;
            let term = 20.0 * (curve.at(after) - curve.at(before));
            let term = if after == 0.0 { term.max(-1.0) } else { term };
            // Exact (`==`: an absent term sums to −0.0 where the potential's is +0.0).
            assert_eq!(heart_terms(&r), term, "{before} -> {after}");
        }
    }
    let west = MapLocation::new(1, 0x43, false);
    for h in grid() {
        let ram = hearts_of_14(h);
        let r = score(&config, &step(&ram, &ram.room(west), "MOVE W 8"), &heart).rewards;
        let quit = (20.0 * (curve.at(0.0) - curve.at(h))).max(-1.0).min(0.0);
        let paid = r.get(env::rewards::PENALTY_HEART_VALUE_QUIT).map_or(0.0, |o| o.value);
        assert_eq!(paid, quit, "{h}");
    }
}

/// Every d3first task the loader training uses resolves `reward.heart_value` to the rule exactly, or prices no hearts:
/// the 15 dungeon tasks and the 10 overworld families, through `extends:` (`_heart_price.yaml` after
/// `_generation.yaml`), with no other key (`low_health`) leaking in from a family's file.
#[test]
fn heart_value_rule_on_every_priced_task() {
    let data = common::game_data();
    let rule = env::config::HeartValueConfig { exit: true, potential: 20.0, cap: 1.0, min_per_heart: 0.6, ..Default::default() };
    let folder = common::repo().join("specialists/d3first");
    let mut priced = Vec::new();
    for entry in std::fs::read_dir(&folder).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        if path.extension().is_none_or(|e| e != "yaml") || name.starts_with('_') {
            continue;
        }
        let task = SpecialistConfig::from_file(&path, Some(&data.map)).unwrap_or_else(|e| panic!("{name}: {e}"));
        if task.reward.heart_value.uses_table() {
            assert_eq!(task.reward.heart_value, rule, "{name}");
            priced.push(name);
        } else {
            assert_eq!(task.reward.heart_value, env::config::HeartValueConfig::default(), "{name}");
        }
    }
    priced.sort();
    let overworld = priced.iter().filter(|n| n.starts_with("ow-")).count();
    assert_eq!((priced.len(), overworld), (25, 10), "{priced:?}");
}

/// `min_per_heart: X`: each half-heart cell of a hit Link lives through costs at least X / 2 where the table charges
/// less (the top of 9:0x30, where 20 × ΔV is under 0.1 for the 14th heart), and the table's own price where it is
/// more (the 2nd heart); a fall costs the same however it is split (one 2-heart hit, four half-heart hits; off the
/// grid too); scaled by the shaping scale like the term it floors; a negative floor, or one without a potential to
/// floor, is refused.
#[test]
fn heart_value_floor_prices_a_survived_hit() {
    let data = common::game_data();
    let config = floored(0.6);
    let values = data.heart_values_for(&config, "d3first").unwrap();
    let (heart, curve) = trap_room(values);
    let hit = |b: f64, a: f64| step(&hearts_of_14(b), &hearts_of_14(a), "WAIT 8");
    let potential = |b: f64, a: f64| 20.0 * (curve.at(a) - curve.at(b));
    let paid = |b: f64, a: f64| heart_terms(&score(&config, &hit(b, a), &heart).rewards);

    assert!(potential(14.0, 13.0) > -0.1, "the refit charges the 14th heart almost nothing: {}", potential(14.0, 13.0));
    assert!(approx(value(&score(&config, &hit(14.0, 13.0), &heart).rewards, "penalty-heart-value"), -0.6));
    assert!(approx(value(&score(&config, &hit(14.0, 13.5), &heart).rewards, "penalty-heart-value"), -0.3));
    assert!(approx(value(&score(&config, &hit(12.0, 10.0), &heart).rewards, "penalty-heart-value"), -1.2));
    // The 2nd heart: one cell the table prices past the floor, kept, and one it prices under it, floored. Flooring
    // the whole fall at once would have paid the table's price alone.
    let (upper, lower) = (potential(2.0, 1.5), potential(1.5, 1.0));
    let (steep, flat) = if upper < lower { (upper, lower) } else { (lower, upper) };
    assert!(steep < -1.0 && flat > -0.3, "{upper} {lower}");
    assert!(approx(paid(2.0, 1.0), steep - 0.3), "{}", paid(2.0, 1.0));
    assert!(paid(2.0, 1.0) < potential(2.0, 1.0).min(-0.6));
    // Every survived hit: cell by cell, the larger of the two prices; and the sum of any split of it.
    for before in grid() {
        for after in grid().filter(|&a| a < before) {
            let got = paid(before, after);
            assert!(approx(got, cellwise(curve, before, after, 20.0, 0.6)), "{before} -> {after}: {got}");
            let halves: f64 = std::iter::successors(Some(after), |h| Some(h + 0.5))
                .take_while(|&h| h < before)
                .map(|lo| paid(lo + 0.5, lo))
                .sum();
            assert!(approx(got, halves), "{before} -> {after}: {got} at once, {halves} half a heart at a time");
        }
    }
    for (b, m, a) in [(14.0, 13.25, 12.0), (3.0, 2.75, 1.25), (9.75, 9.6, 9.0)] {
        let whole = curve.floored_fall(b, a, 20.0, 0.6);
        let split = curve.floored_fall(b, m, 20.0, 0.6) + curve.floored_fall(m, a, 20.0, 0.6);
        assert!(approx(whole, split) && whole <= -0.6 * (b - a) + 1e-12, "{b} -> {m} -> {a}: {whole} vs {split}");
    }
    assert_eq!(curve.floored_fall(5.0, 5.0, 20.0, 0.6), 0.0);
    // Above the curve's top (14 hearts) V is flat: the floor alone.
    assert!(approx(curve.floored_fall(16.0, 15.0, 20.0, 0.6), -0.6));
    // Scaled with the step's terms.
    let half = score_scaled(&config, &hit(14.0, 13.0), &heart, 0.5).rewards;
    assert!(approx(value(&half, "penalty-heart-value"), -0.3));
    // Outside the step's clamp: the step's value falls by the floor's shortfall exactly.
    let r = score(&config, &hit(14.0, 13.0), &heart).rewards;
    let today = score(&floored(0.0), &hit(14.0, 13.0), &heart).rewards;
    assert!(approx(r.value() - today.value(), -0.6 - potential(14.0, 13.0)), "{} vs {}", r.value(), today.value());
    // Off the table (no curve for the step): no term, floor or not.
    let r = score(&config, &hit(14.0, 13.0), &HeartContext { step: None, ..heart }).rewards;
    assert!(!r.contains("penalty-heart-value"));

    // The steps the potential doesn't price (a container lost with its heart: 14 of 14 to 13 of 13) get no floor.
    let lost = step(&hearts_of_14(14.0), &Ram::new().with(Var::HeartsAndContainers, 0xCC).with(Var::PartialHearts, 0xFF), "WAIT 8");
    assert!(lost.health_lost > 0.0);
    assert_eq!(heart_terms(&score(&config, &lost, &heart).rewards), 0.0, "no floor without the potential's term");

    let mut negative = config.clone();
    negative.reward.heart_value.min_per_heart = -0.75;
    assert!(negative.validated("floor", None).is_err(), "a negative floor is refused");
    let mut alone = heart_config(false, 0.0, 0.0);
    alone.reward.heart_value.min_per_heart = 0.75;
    assert!(alone.validated("floor", None).is_err(), "a floor without a potential is refused");
}

/// The floor leaves the killing blow (`cap`, or the whole term without one) and `penalty-heart-value-quit` exactly as
/// they are, and a heal's pay too; uncapped, with a floor of 10 a heart, past the whole blow (about −20 from 14 hearts
/// against −140), so a floor that reached the killing blow would show.
#[test]
fn heart_value_floor_leaves_the_killing_blow_the_quit_and_heals_alone() {
    use env::rewards::PENALTY_HEART_VALUE_QUIT;
    let data = common::game_data();
    let (on, off) = (floored(0.6), floored(0.0));
    let mut uncapped = (floored(10.0), off.clone());
    uncapped.0.reward.heart_value.cap = 0.0;
    uncapped.1.reward.heart_value.cap = 0.0;
    let values = data.heart_values_for(&on, "d3first").unwrap();
    let (heart, _) = trap_room(values);
    let bits = |r: &StepRewards| r.terms().map(|(name, v)| (name, v.to_bits())).collect::<Vec<_>>();
    let west = MapLocation::new(1, 0x43, false);
    for h in grid() {
        let ram = hearts_of_14(h);
        let dead = hearts_of_14(0.0).with(Var::Mode, zelda::game::MODE_DYING);
        for (with, without) in [(&on, &off), (&uncapped.0, &uncapped.1)] {
            let kill = step(&ram, &dead, "WAIT 8");
            let (a, b) = (score(with, &kill, &heart), score(without, &kill, &heart));
            assert_eq!(a.ending.as_deref(), Some(DEATH));
            assert_eq!(bits(&a.rewards), bits(&b.rewards), "the killing blow from {h}");
            let quit = step(&ram, &ram.room(west), "MOVE W 8");
            let (a, b) = (score(with, &quit, &heart), score(without, &quit, &heart));
            assert_eq!(a.ending.as_deref(), Some(EXIT_WRONG));
            assert!(a.rewards.contains(PENALTY_HEART_VALUE_QUIT), "the quit at {h} is charged");
            assert_eq!(bits(&a.rewards), bits(&b.rewards), "the quit at {h}");
        }
        for up in grid().filter(|&u| u > h) {
            let heal = step(&ram, &hearts_of_14(up), "WAIT 8");
            assert_eq!(bits(&score(&on, &heal, &heart).rewards), bits(&score(&off, &heal, &heart).rewards), "{h} -> {up}");
            assert_eq!(
                bits(&score(&uncapped.0, &heal, &heart).rewards),
                bits(&score(&uncapped.1, &heal, &heart).rewards),
                "{h} -> {up} uncapped"
            );
        }
    }
}

/// No loop pays: a hit and the heals that undo it, half a heart at a time or at once, in either order, net at most 0
/// with the floor (the shortfall of each half-heart cell the hits cross, never paid back) and 0 without it; several
/// hits then one heal net the same shortfalls, as the floor is cell by cell.
#[test]
fn heart_value_floor_pays_no_heal_loop() {
    let data = common::game_data();
    let (on, off) = (floored(0.6), floored(0.0));
    let values = data.heart_values_for(&on, "d3first").unwrap();
    let (heart, curve) = trap_room(values);
    let terms = |config: &SpecialistConfig, path: &[f64]| -> f64 {
        path.windows(2)
            .map(|w| heart_terms(&score(config, &step(&hearts_of_14(w[0]), &hearts_of_14(w[1]), "WAIT 8"), &heart).rewards))
            .sum()
    };
    for high in grid() {
        for low in grid().filter(|&l| l < high) {
            let shortfall = cellwise(curve, high, low, 20.0, 0.6) - 20.0 * (curve.at(low) - curve.at(high));
            let mut halves: Vec<f64> = std::iter::successors(Some(low), |h| Some(h + 0.5)).take_while(|&h| h <= high).collect();
            // Hit, then heal back half a heart at a time.
            let hit_first: Vec<f64> = std::iter::once(high).chain(halves.iter().copied()).collect();
            // Heal up half a heart at a time, then one hit back down.
            halves.push(low);
            for (name, path) in [("hit, heals", &hit_first[..]), ("heals, hit", &halves[..]), ("hit, heal", &[high, low, high][..])] {
                let (with, without) = (terms(&on, path), terms(&off, path));
                assert!(approx(without, 0.0), "{name} {high} <-> {low} nets {without} without the floor");
                assert!(with <= 1e-9 && approx(with, shortfall), "{name} {high} <-> {low} nets {with}, not {shortfall}");
            }
            // Down half a heart a hit, then one heal back: the same cells' shortfalls.
            let descent: Vec<f64> = std::iter::successors(Some(high), |h| Some(h - 0.5)).take_while(|&h| h >= low).chain([high]).collect();
            let (with, without) = (terms(&on, &descent), terms(&off, &descent));
            assert!(approx(without, 0.0) && with <= 1e-9 && approx(with, shortfall), "hits, heal {high} -> {low}: {with}");
        }
    }
}

/// The shipped table matches the route it names; an edited route is refused by the families that read it, and the
/// curve interpolates between half hearts.  Dungeon 7's and Dungeon 6's steps have curves (round 26's and round 27's
/// chains), Dungeon 8's (round 28's) and level 9's (round 29's); since 1.9.0.0 `d2first` runs to the end of the game
/// and the table is its own, 354 rows since round 31.
#[test]
fn heart_value_table_checks_the_route() {
    let data = common::game_data();
    let values = data.heart_values.as_deref().unwrap();
    assert_eq!(values.route, "d2first");
    let steps = &data.map.routes["d2first"];
    let visits = &data.map.visits["d2first"];
    values.check(steps, visits).unwrap();
    let mut moved = steps.clone();
    moved[64].exit = "N".into();
    let err = values.check(&moved, visits).unwrap_err().0;
    assert!(err.contains("step 64") && err.contains("refit"), "{err}");
    assert!(values.check(&steps[1..], &visits[1..]).is_err());
    assert!(values.check(&steps[..297], &visits[..297]).is_err(), "fewer steps");
    assert_eq!(values.routes, ["d2first"]);
    let curve = values.curve(Some(64), true).unwrap();
    assert!(approx(curve.at(0.75), (curve.values[1] + curve.values[2]) / 2.0));
    assert_eq!(curve.at(99.0), curve.top());
    assert_eq!(curve.at(0.0), 0.0);
    // Steps on one way only have no curve on the other (0x31 E -> N is the clip way's).
    let clip_only = steps.iter().position(|s| s.way == Some(zelda::game_map::Way::Clips)).unwrap();
    assert!(values.curve(Some(clip_only), false).is_none() && values.curve(Some(clip_only), true).is_some());
    // Dungeon 7's 0x1b from W (step 236), Dungeon 6's 0x38 (step 266), Dungeon 8's 0x3e (step 287) and level 9's
    // 0x10 (step 336, the silver arrow's Wizzrobes) are priced.
    for (k, room) in [(236, "7:0x1b"), (266, "6:0x38"), (287, "8:0x3e"), (336, "9:0x10")] {
        assert_eq!(values.steps[k].room, room);
        assert!(values.curve(Some(k), true).is_some_and(|c| c.top() > c.at(6.0)), "{room}");
    }
    let mut config = heart_config(true, 0.0, 0.0);
    data.check_heart_values(&config).unwrap();
    assert!(data.heart_values_for(&config, "d2first").is_some());
    assert!(data.heart_values_for(&config, "clips-gauntlet").is_none());
    config.route = Some("clips-gauntlet".into());
    assert!(data.check_heart_values(&config).is_err(), "a table for another route");
}

// --- round 34: a truncation the config names a failure in `endings` ends the episode as that failure ---

fn wait_scored(config: &SpecialistConfig, no_damage: Option<u32>, steps: u64) -> env::rewards::Scored {
    let full = Ram::new();
    let change = step(&full, &full, "WAIT 8");
    let objective = objective(&[EAST]);
    let mut critic = GameplayCritic::for_config(config).unwrap();
    let mut ends = EndConditions::new(&config.rooms, &config.success, config.one_room, None, no_damage, 2000);
    let c = Critique {
        change: &change,
        map: &MAP,
        prev_objective: &objective,
        objective: &objective,
        prev_wavefront: None,
        wavefront: None,
        quiet_steps: 0,
    };
    score_step(config, &mut critic, &mut ends, &c, 1.0, steps, &change.state, &HeartContext::default()).unwrap()
}

/// By default `max-steps` and `no-damage` truncate (no terminal reward, a soft failure); named `hard-failure` in
/// `endings` they terminate with the terminal failure penalty, as a death does.
#[test]
fn a_truncation_named_a_failure_ends_as_one() {
    use env::rewards::{PENALTY_TERMINAL_FAILURE, SOFT_FAILURE, TERMINAL_FAILURE_PENALTY_VALUE};
    let mut config = (*common::game_data().specialist("goriya").unwrap()).clone();
    config.max_steps = 5;
    let cases = [(None, 5, MAX_STEPS), (Some(1), 1, NO_DAMAGE)];
    for (no_damage, steps, ending) in cases {
        let s = wait_scored(&config, no_damage, steps);
        assert_eq!(s.ending.as_deref(), Some(ending));
        assert!(s.truncated && !s.terminated, "{ending}");
        assert_eq!(s.outcome, Some(SOFT_FAILURE));
        assert!(s.rewards.get(PENALTY_TERMINAL_FAILURE).is_none());
    }
    config.endings = IndexMap::from([
        (MAX_STEPS.to_owned(), HARD_FAILURE.to_owned()),
        (NO_DAMAGE.to_owned(), HARD_FAILURE.to_owned()),
    ]);
    for (no_damage, steps, ending) in cases {
        let s = wait_scored(&config, no_damage, steps);
        assert_eq!(s.ending.as_deref(), Some(ending));
        assert!(s.terminated && !s.truncated, "{ending}");
        assert_eq!(s.outcome, Some(HARD_FAILURE));
        let penalty = s.rewards.get(PENALTY_TERMINAL_FAILURE).unwrap().value;
        assert!(approx(penalty, -TERMINAL_FAILURE_PENALTY_VALUE), "{penalty}");
    }
    assert!(wait_scored(&config, None, 1).ending.is_none(), "before the budget nothing ends");
}

/// 2.0.4.0 (W7): `penalty-lost-beams` follows `GameView::holds_beams` (the NES's own test, asm:SwordShot_Make: every
/// container full but the last, the last at least half full). `health()` already rounds a last heart at least half
/// full up to a full one, so the two agree but where the hearts byte reads every container filled (`$23`: the low
/// nibble past the last, a value the health view clamps to full): that holds no beams to lose.
#[test]
fn lost_beams_follow_holds_beams() {
    let full = Ram::new();
    let half = full.with(Var::PartialHearts, 0x80);
    let below = full.with(Var::PartialHearts, 0x7F);
    assert!(half.view().holds_beams() && !below.view().holds_beams());
    let r = critique(&mut critic(), &step(&half, &below, "WAIT 8"));
    assert_eq!(names(&r), ["penalty-lost-health", "penalty-lost-beams"], "from half full: lost");
    let r = critique(&mut critic(), &step(&below, &below.with(Var::PartialHearts, 0), "WAIT 8"));
    assert_eq!(names(&r), ["penalty-lost-health"], "nothing left to lose");
    let clamped = full.with(Var::HeartsAndContainers, 0x23).with(Var::PartialHearts, 0);
    assert!(clamped.view().is_health_full() && !clamped.view().holds_beams());
    let hurt = clamped.with(Var::HeartsAndContainers, 0x21).with(Var::PartialHearts, 0x80);
    let r = critique(&mut critic(), &step(&clamped, &hurt, "WAIT 8"));
    assert_eq!(names(&r), ["penalty-lost-health"], "full by the health view, but no beams held");
}

/// 2.0.4.0 (T2; C93, `~/zelda/verify/tests/P93-wallmasters.py`): the Wallmaster shaping charges only the exact
/// pixels a hand comes out at (X $20/$D0 or Y $5D/$BD, outside the corner squares) while a hand waits in the wall or
/// one came out in the step, whatever the shared timer reads (the game resets it on the frame a hand leaves); half a
/// square off, a corner, or every hand already out before and after cost none.
#[test]
fn wallmaster_shaping_by_the_exact_flush() {
    let mut base = Ram::new();
    base.enemy(5, enemy::WALLMASTER, 200, 100);
    let center = base.link(0x60, 0x8D);
    let obj = objective(&[EAST]);
    let onto_from =
        |from: &Ram, to: &Ram| names(&critique_with(&mut critic(), &step(from, to, "MOVE W 16"), &obj, None, 0));
    let onto = |to: &Ram| onto_from(&center, to);
    for (x, y) in [(0x20, 0x8D), (0xD0, 0x6D), (0x60, 0x5D), (0x30, 0xBD), (0xC0, 0x5D)] {
        assert_eq!(onto(&base.link(x, y)), ["penalty-moved-onto-wallmaster"], "flush ({x:#x}, {y:#x})");
    }
    for (x, y) in [(0x28, 0x8D), (0xC8, 0x8D), (0x60, 0x65), (0x60, 0xB5), (0x20, 0x5D), (0x20, 0x65), (0x28, 0x5D)] {
        assert!(onto(&base.link(x, y)).is_empty(), "off the line or in a corner ({x:#x}, {y:#x})");
    }
    let mut timer = base.link(0x20, 0x8D);
    timer.0[0x29] = 0x30;
    assert_eq!(onto(&timer), ["penalty-moved-onto-wallmaster"], "a hand waits: the timer only delays it");
    let mut out = base.link(0x20, 0x8D);
    out.0[tables::OBJ_STATUS.0 + 5] = 1;
    out.0[0x29] = 0x60;
    assert_eq!(onto(&out), ["penalty-moved-onto-wallmaster"], "the hand came out in the step");
    let mut before = center.clone();
    before.0[tables::OBJ_STATUS.0 + 5] = 1;
    assert!(onto_from(&before, &out).is_empty(), "the only hand was out already");
}

/// The flush lure (the Fight's targets while every hand waits in the wall are flush tiles): each end of a step is
/// exempt by its own objective, so neither lure -> off nor off -> lure pays or costs (stepping off once paid and
/// stepping back cost nothing, the start judged by the end tile's exemption).
#[test]
fn wallmaster_lure_round_trip_nets_nothing() {
    let mut base = Ram::new();
    base.enemy(5, enemy::WALLMASTER, 200, 100);
    let (lure, off) = (base.link(0x20, 0x8D), base.link(0x60, 0x8D));
    let fight = Objective {
        kind: ObjectiveKind::Fight,
        targets: [Target::Tile(lure.view().link.tile())].into_iter().collect(),
        ..objective(&[EAST])
    };
    let wallmaster = |change: &Change, prev_objective: &Objective, objective: &Objective| {
        let c = Critique {
            change,
            map: &MAP,
            prev_objective,
            objective,
            prev_wavefront: None,
            wavefront: None,
            quiet_steps: 0,
        };
        let mut rewards = StepRewards::default();
        critic().critique(&c, &mut rewards);
        rewards.iter().filter(|o| o.name.contains("wallmaster")).map(|o| o.value).sum::<f64>()
    };
    let (off_lure, onto_lure) = (step(&lure, &off, "MOVE E 16"), step(&off, &lure, "MOVE W 16"));
    let out = wallmaster(&off_lure, &fight, &fight);
    let back = wallmaster(&onto_lure, &fight, &fight);
    assert_eq!((out, back), (0.0, 0.0), "lure -> off, off -> lure");
    // Each end by its own objective: the start's exemption is the start objective's, the end's the end's.
    let plain = objective(&[EAST]);
    assert_eq!(wallmaster(&off_lure, &fight, &plain), 0.0, "off the tile the start objective named");
    assert!(wallmaster(&off_lure, &plain, &fight) > 0.0, "off a tile the start objective did not name pays");
    assert_eq!(wallmaster(&onto_lure, &plain, &fight), 0.0, "onto the tile the end objective names");
    assert!(wallmaster(&onto_lure, &fight, &plain) < 0.0, "onto a tile the end objective does not name costs");
}

/// 2.0.4.0 (W6): with `keep_fairy`, at a damage-free streak of 15 a kill that throws the fairy away (a type that never
/// drops, or two kills in the step) pays no hit (and is no miss); a kill that can drop it pays as before; taking a
/// fairy pays `reward-gained-fairy` once, as a heal (REWARD_SMALL at full health).
#[test]
fn keep_fairy_withholds_the_kills_that_throw_it_away() {
    let mut room = Ram::new();
    room.enemy(3, enemy::BLUE_KEESE, 100, 100).enemy(4, enemy::STALFOS, 140, 100).enemy(6, enemy::STALFOS, 60, 100);
    let at15 = room.with(Var::KillStreak, 15);
    let keep = || {
        let mut c = critic();
        c.keep_fairy = true;
        c
    };
    let paid = |c: &mut GameplayCritic, from: &Ram, kills: &[(u8, i32)]| {
        names(&critique(c, &hits(step(from, from, "SWORD N"), kills))).contains(&"reward-hit")
    };
    assert!(!paid(&mut keep(), &at15, &[(3, 1)]), "a Keese as the 16th");
    assert!(names(&critique(&mut keep(), &hits(step(&at15, &at15, "SWORD N"), &[(3, 1)]))).is_empty(), "no miss");
    assert!(!paid(&mut keep(), &at15, &[(4, 1), (6, 1)]), "a double kill");
    assert!(paid(&mut keep(), &at15, &[(4, 1)]), "a Stalfos can drop the fairy");
    assert!(paid(&mut keep(), &at15, &[(3, 0)]), "a hit that doesn't kill");
    assert!(paid(&mut keep(), &room.with(Var::KillStreak, 14), &[(3, 1)]), "not the 16th");
    assert!(paid(&mut critic(), &at15, &[(3, 1)]), "switch off");
    // Blade and rod on one frame: one Stalfos, two kills in the game's count, and the 16th is passed.
    let mut twice = hits(step(&at15, &room.with(Var::KillStreak, 17), "SWORD N"), &[(4, 1)]);
    assert!(names(&critique(&mut keep(), &twice)).contains(&"reward-hit"), "the sword alone");
    twice.wand = Some(zelda::wand::WandSwing { direction: zelda::Direction::N, sword: true, split: false });
    assert!(!names(&critique(&mut keep(), &twice)).contains(&"reward-hit"), "with the wand it counts twice");
    let mut pickup = step(&room, &room, "MOVE N 8");
    pickup.observed.items_gained = vec![zelda::enums::item::FAIRY];
    assert!(approx(value(&critique(&mut keep(), &pickup), "reward-gained-fairy"), REWARD_SMALL));
    assert!(!names(&critique(&mut critic(), &pickup)).contains(&"reward-gained-fairy"), "switch off");
    let hurt = room.with(Var::HeartsAndContainers, 0x20);
    let mut pickup = step(&hurt, &hurt, "MOVE N 8");
    pickup.observed.items_gained = vec![zelda::enums::item::FAIRY];
    let heal = REWARD_SMALL + REWARD_MEDIUM * (2.0 / 3.0);
    assert!(approx(value(&critique(&mut keep(), &pickup), "reward-gained-fairy"), heal));
    pickup.items_gained = pickup.observed.items_gained.clone();
    pickup.observed.items_gained.clear();
    let r = critique(&mut keep(), &pickup);
    assert!(!names(&r).contains(&"reward-gained-fairy"), "a predicted pickup pays nothing");
}

/// 2.0.4.0 (W3, the cellar stall): with `cellar_keese`, a Keese hit in a cellar whose objective is the way out pays
/// nothing; while the item is the objective (TREASURE), outside a cellar, or with the switch off it pays as before.
#[test]
fn cellar_keese_pay_nothing_once_the_exit_is_the_objective() {
    let mut cellar = Ram::new();
    cellar.set(Var::Mode, 9).enemy(3, enemy::BLUE_KEESE, 100, 100).enemy(4, enemy::STALFOS, 140, 100);
    let mut c = critic();
    c.cellar_keese = true;
    let exit = objective(&[EAST]);
    let treasure = Objective { kind: ObjectiveKind::Treasure, ..objective(&[EAST]) };
    let pay = |from: &Ram, obj: &Objective, slot: u8, critic: &mut GameplayCritic| {
        let r = critique_with(critic, &hits(step(from, from, "SWORD N"), &[(slot, 1)]), obj, None, 0);
        names(&r).contains(&"reward-hit")
    };
    assert!(!pay(&cellar, &exit, 3, &mut c), "a Keese with the exit the objective");
    assert!(pay(&cellar, &treasure, 3, &mut c), "the item still to take");
    assert!(pay(&cellar, &exit, 4, &mut c), "not a Keese");
    assert!(pay(&cellar.with(Var::Mode, 5), &exit, 3, &mut c), "not a cellar");
    assert!(pay(&cellar, &exit, 3, &mut critic()), "switch off");
    // The aimless score's calm test: the Keese make the cellar threatened only without the switch.
    let state = cellar.view();
    let mut empty = Ram::new();
    empty.set(Var::Mode, 9).enemy(3, enemy::BLUE_KEESE, 100, 100);
    let keese_only = empty.view();
    let goal = Objective { pbrs_targets: [Target::Tile((4, 10))].into_iter().collect(), ..objective(&[EAST]) };
    assert!(!zelda::aimless::AimlessState::of(&keese_only, &goal, false).quiet);
    assert!(zelda::aimless::AimlessState::of_cellar(&keese_only, &goal, false, true).quiet);
    assert!(!zelda::aimless::AimlessState::of_cellar(&state, &goal, false, true).quiet, "a Stalfos still threatens");
    let item = Objective { kind: ObjectiveKind::Treasure, ..goal.clone() };
    assert!(!zelda::aimless::AimlessState::of_cellar(&keese_only, &item, false, true).quiet, "item still to take");
}

/// 2.0.4.0 (W6, the review): `keep_fairy` reaches the bomb's and the beam's terms and the kill window. A bomb whose
/// look-ahead kills two at streak 15 pays no `reward-bomb-hit` (its cost stands); one kill of a Stalfos pays. While the
/// 16th kill (a Stalfos) is in its sparkle at streak 16, any kill is withheld; with a never-dropping 16th dying, or
/// none dying, kills pay. A Keese room alone at 15 pays its kill (nothing better to make the 16th). A Keese lined up
/// at 15 beside a Stalfos is neither charged `penalty-beam-unfired` nor paid `reward-beam-timed`; in a cellar whose
/// exit is the objective likewise with `cellar_keese`.
#[test]
fn keep_fairy_reaches_bombs_beams_and_the_sparkle() {
    let keep = || {
        let mut c = critic();
        c.keep_fairy = true;
        c
    };
    // Bombs.
    let mut room = Ram::new().with(Var::Bombs, 3).with(Var::KillStreak, 15);
    room.enemy(3, enemy::STALFOS, 120, 121).enemy(4, enemy::STALFOS, 130, 121);
    let placed = room.with(Var::BombOrFlameAnimation2, 19);
    let r = critique(&mut keep(), &predicted(step(&room, &placed, "BOMB N"), &[(3, 1), (4, 1)]));
    assert_eq!(names(&r), ["penalty-bomb-used"], "a double kill at 15");
    let r = critique(&mut keep(), &predicted(step(&room, &placed, "BOMB N"), &[(3, 1)]));
    assert!(r.contains("reward-bomb-hit"), "one Stalfos can drop the fairy");
    let r = critique(&mut critic(), &predicted(step(&room, &placed, "BOMB N"), &[(3, 1), (4, 1)]));
    assert!(r.contains("reward-bomb-hit"), "switch off");
    // The sparkle: slot 4's metastate $10 (dying) at streak 16.
    let paid = |from: &Ram| {
        let r = critique(&mut keep(), &hits(step(from, from, "SWORD N"), &[(3, 1)]));
        names(&r).contains(&"reward-hit")
    };
    let mut sparkle = Ram::new().with(Var::KillStreak, 16);
    sparkle.enemy(3, enemy::STALFOS, 100, 100).enemy(4, enemy::STALFOS, 140, 100);
    sparkle.0[0x405 + 4] = 0x10;
    assert!(sparkle.view().enemy_by_index(4).is_some_and(|e| e.is_dying()));
    assert!(!paid(&sparkle), "a 17th kill before the 16th's drop is decided");
    let mut keese_dying = sparkle.clone();
    keese_dying.0[tables::OBJ_ID.0 + 4] = enemy::BLUE_KEESE;
    assert!(paid(&keese_dying), "the 16th never drops: no fairy to keep");
    let mut settled = sparkle.clone();
    settled.0[0x405 + 4] = 0;
    assert!(paid(&settled), "no drop pending");
    // A Keese room alone at 15.
    let mut keese = Ram::new().with(Var::KillStreak, 15);
    keese.enemy(3, enemy::BLUE_KEESE, 100, 100).enemy(4, enemy::BLUE_KEESE, 140, 100);
    assert!(paid(&keese), "nothing better to make the 16th");
    // Beams lined up on a spared Keese.
    let mut north = Ram::new().with(Var::KillStreak, 15);
    north.enemy(3, enemy::BLUE_KEESE, 120, 96).enemy(4, enemy::STALFOS, 40, 180);
    assert_eq!(zelda::beams::lined_up(&north.view()), [zelda::Direction::N]);
    let walk = step(&north, &north.link(124, 141), "MOVE E 4");
    assert!(!critique(&mut keep(), &walk).contains("penalty-beam-unfired"), "spared at 15");
    assert!(critique(&mut critic(), &walk).contains("penalty-beam-unfired"), "switch off");
    let shot = step(&north, &north.with(Var::BeamAnimation, 16), "BEAMS N");
    assert!(!critique(&mut keep(), &shot).contains("reward-beam-timed"));
    let cellar = north.with(Var::KillStreak, 0).with(Var::Mode, 9);
    let mut c = critic();
    c.cellar_keese = true;
    let walk = step(&cellar, &cellar.link(124, 141), "MOVE E 4");
    assert!(!critique(&mut c, &walk).contains("penalty-beam-unfired"), "a cellar Keese once the exit is the goal");
    assert!(critique(&mut critic(), &walk).contains("penalty-beam-unfired"), "switch off");
}

/// 2.0.4.0 (W3, the review): `cellar_keese` reads the objective the step began with: the step that takes the item
/// (TREASURE before, the exit after) still pays its Keese hit; the next one (the exit before) does not.
#[test]
fn cellar_keese_read_the_objective_the_step_began_with() {
    let mut cellar = Ram::new();
    cellar.set(Var::Mode, 9).enemy(3, enemy::BLUE_KEESE, 100, 100);
    let exit = objective(&[EAST]);
    let treasure = Objective { kind: ObjectiveKind::Treasure, ..objective(&[EAST]) };
    let change = hits(step(&cellar, &cellar, "SWORD N"), &[(3, 1)]);
    let pay = |prev_objective: &Objective| {
        let mut critic = critic();
        critic.cellar_keese = true;
        let c = Critique {
            change: &change,
            map: &MAP,
            prev_objective,
            objective: &exit,
            prev_wavefront: None,
            wavefront: None,
            quiet_steps: 0,
        };
        let mut rewards = StepRewards::default();
        critic.critique(&c, &mut rewards);
        names(&rewards).contains(&"reward-hit")
    };
    assert!(pay(&treasure), "the item taken in this step");
    assert!(!pay(&exit), "the exit already the objective");
}

// --- reward.swing_damage (docs/wand-swing-study.md 5; against the game: tests/swing_damage.rs) ---

const UNIT: f64 = 0.0625;

/// A room with the magic sword in hand, whose unit pays `UNIT`.
fn armed() -> Ram {
    Ram::new().with(Var::Sword, 3)
}

/// A critic that pays swings by damage, the terms that would pay them twice off, as `SpecialistConfig` demands.
fn by_damage() -> GameplayCritic {
    let mut c = critic();
    (c.beam_kill_reward, c.beam_timed_reward, c.beam_unfired_penalty) = (0.0, 0.0, 0.0);
    c.swing = Some(env::swing_pay::SwingPay::new(UNIT, 1.0));
    c
}

fn units(state: &GameView, hits: &[(u8, i32)]) -> Vec<SwingHit> {
    let kind = |slot: u8| state.enemy_by_index(slot).map_or(0, |e| e.id);
    hits.iter().map(|&(slot, units)| SwingHit { slot, kind: kind(slot), units, burn: Burn::No }).collect()
}

/// A step whose own swing landed `landed` and whose other weapons' credited hits are `others`.
fn counted(change: Change, landed: &[(u8, i32)], others: &[(u8, i32)]) -> Change {
    let all: Vec<(u8, i32)> = landed.iter().chain(others).copied().collect();
    let mut change = hits(change, &all);
    let landed = units(&change.previous, landed);
    change.count = Some(SwingCount { landed, others: others.to_vec(), ..SwingCount::default() });
    change
}

/// `change` fired a shot the look-ahead sees take `hits`: the account `id`.
fn shot(mut change: Change, id: u64, hits: &[(u8, i32)]) -> Change {
    hits.iter().for_each(|&(slot, units)| zelda::ledger::add_hit(&mut change.enemies_hit, slot, units));
    let predicted = units(&change.previous, hits);
    let swing = Some(SwingAccount { unit: 4, frames: change.frames, predicted, ..SwingAccount::default() });
    change.credit.predictions.push(Prediction { id, weapon: Some(AnimationKind::Beams), swing, ..Default::default() });
    change
}

/// The WAIT step on which account `id` is over: it took `landed`, `frames` after it was paid.
fn over(ram: &Ram, id: u64, frames: u64, predicted: &[(u8, i32)], landed: &[(u8, i32)]) -> Change {
    let mut change = counted(step(ram, ram, "WAIT 8"), &[], &[]);
    let units = |hits| units(&change.previous, hits);
    let swing = Some(SettledSwing { frames, predicted: units(predicted), landed: units(landed) });
    change.credit.settled.push(Settlement { id, swing, ..Default::default() });
    change
}

#[test]
fn a_swing_is_paid_by_its_units_whatever_else_the_step_holds() {
    let mut ram = armed();
    for (i, slot) in (1..=6).enumerate() {
        ram.enemy(slot, enemy::STALFOS, 40 + 16 * i as u8, 100);
    }
    let six: Vec<(u8, i32)> = (1..=6).map(|s| (s, 4)).collect();
    let r = critique(&mut by_damage(), &counted(step(&ram, &ram, "SWORD N"), &six, &[]));
    assert_eq!(names(&r), ["reward-swing-damage"]);
    assert!(approx(r.value(), UNIT * 24.0) && r.value() > REWARD_MAXIMUM, "outside the clamp: {}", r.value());
    // A hit to Link in the step halves no part of it.
    let mut hurt = counted(step(&ram, &ram, "SWORD N"), &six, &[]);
    hurt.health_lost = 0.5;
    assert!(approx(value(&critique(&mut by_damage(), &hurt), "reward-swing-damage"), UNIT * 24.0));
    // The wand's cost and the turn's, a hit or not; a miss is charged as ever.
    let split = zelda::wand::WandSwing { direction: zelda::Direction::N, sword: true, split: true };
    let turned = SplitSides { play: SplitPlay { turn: Some((5, 5)) }, ..Default::default() };
    for (landed, want, terms) in [
        (&[(1, 4), (2, 6)][..], 9.25, &["reward-swing-damage"][..]),
        (&[][..], -0.75, &["penalty-swing-damage", "penalty-attack-miss"][..]),
    ] {
        let mut change = counted(step(&ram, &ram, "SWORD N"), landed, &[]);
        (change.wand, change.split) = (Some(split), Some(turned.clone()));
        let r = critique(&mut by_damage(), &change);
        assert_eq!(names(&r), terms);
        assert!(approx(r.iter().next().unwrap().value, UNIT * want));
    }
}

#[test]
fn a_unit_is_worth_the_room_it_is_dealt_in() {
    let paid = |critic: &mut GameplayCritic, ram: &Ram, kind: ObjectiveKind, slot: u8| {
        let change = counted(step(ram, ram, "SWORD N"), &[(slot, 4)], &[]);
        let objective = Objective { kind, ..objective(&[EAST]) };
        critique_with(critic, &change, &objective, None, 0).value() / (UNIT * 4.0)
    };
    // A room of plain monsters: 1, decayed as its combat rewards are.
    let mut plain = armed();
    plain.enemy(1, enemy::STALFOS, 40, 100);
    let mut critic = by_damage();
    for _ in 0..=COMBAT_DECAY_THRESHOLD {
        assert!(approx(paid(&mut critic, &plain, ObjectiveKind::Fight, 1), 1.0));
    }
    assert!(approx(paid(&mut critic, &plain, ObjectiveKind::Fight, 1), 0.5));
    // A boss's: 4 for every monster in it, never decayed, until he dies.
    let mut boss = plain.clone();
    boss.enemy(2, enemy::AQUAMENTUS, 100, 100);
    let mut critic = by_damage();
    for _ in 0..COMBAT_DECAY_THRESHOLD + 4 {
        assert!(approx(paid(&mut critic, &boss, ObjectiveKind::Fight, 1), 4.0));
        assert!(approx(paid(&mut critic, &boss, ObjectiveKind::Fight, 2), 4.0));
    }
    // Patra's: 1 in her fight; crossing her room 3, until four of the children were hit there.
    let mut patra = armed();
    patra.enemy(1, enemy::PATRA, 100, 100).enemy(2, enemy::PATRA_CHILD1, 60, 100);
    let mut critic = by_damage();
    let crossing: Vec<f64> = (0..5).map(|_| paid(&mut critic, &patra, ObjectiveKind::Move, 2)).collect();
    assert!(crossing.iter().zip([3.0, 3.0, 3.0, 3.0, 1.0]).all(|(&a, b)| approx(a, b)), "{crossing:?}");
    // Her children gone she is a boss, whatever their hits did to the room's decay, in a fight or not.
    let mut critic = by_damage();
    let circling: Vec<f64> = (0..12).map(|_| paid(&mut critic, &patra, ObjectiveKind::Fight, 2)).collect();
    assert!(approx(circling[0], 1.0) && approx(circling[11], 0.125), "{circling:?}");
    let mut alone = armed();
    alone.enemy(1, enemy::PATRA, 100, 100);
    for kind in [ObjectiveKind::Fight, ObjectiveKind::Move, ObjectiveKind::Fight] {
        assert!(approx(paid(&mut critic, &alone, kind, 1), 4.0));
    }
    // A worm's segments are one monster's health: never decayed.
    for worm in [enemy::MOLDORM, enemy::RED_LAMNOLA, enemy::BLUE_LAMNOLA] {
        let mut ram = armed();
        ram.enemy(1, worm, 100, 100).enemy(2, worm, 108, 100);
        let mut critic = by_damage();
        assert!((0..12).all(|_| approx(paid(&mut critic, &ram, ObjectiveKind::Fight, 2), 1.0)));
    }
}

/// A hit of the sword in hand pays the same with any, blocked or not; the wand's and the turn's costs don't grow with it.
#[test]
fn a_unit_is_worth_the_sword_in_hand() {
    for (sword, units) in [(1, 1), (2, 2), (3, 4), (0, 4)] {
        let mut ram = Ram::new();
        ram.enemy(1, enemy::STALFOS, 40, 100).set(Var::Sword, sword);
        for ram in [ram.clone(), ram.with(Var::SwordBlocked, 1)] {
            let mut change = counted(step(&ram, &ram, "SWORD N"), &[(1, units)], &[]);
            assert!(approx(critique(&mut by_damage(), &change).value(), UNIT * 4.0), "sword {sword}");
            change.wand = Some(zelda::wand::WandSwing { direction: zelda::Direction::N, sword: true, split: false });
            assert!(approx(critique(&mut by_damage(), &change).value(), UNIT * 3.5), "sword {sword} and the wand");
        }
    }
}

#[test]
fn a_child_a_shot_never_hit_is_none_of_the_four() {
    let mut patra = armed();
    patra.enemy(1, enemy::PATRA, 100, 100).enemy(2, enemy::PATRA_CHILD1, 60, 100).enemy(3, enemy::PATRA_CHILD1, 80, 100);
    let crossing = Objective { kind: ObjectiveKind::Move, ..objective(&[EAST]) };
    let mut critic = by_damage();
    // The shot is foreseen to hit two children and hits one.
    let foreseen = [(2, 4), (3, 4)];
    let fired = shot(counted(step(&patra, &patra, "BEAMS N"), &[], &[]), 7, &foreseen);
    assert!(approx(critique_with(&mut critic, &fired, &crossing, None, 0).value(), UNIT * 3.0 * 8.0));
    let ended = over(&patra, 7, 80, &foreseen, &[(3, 4)]);
    critique_with(&mut critic, &ended, &crossing, None, 0);
    let paid: Vec<f64> = (0..4)
        .map(|_| {
            let change = counted(step(&patra, &patra, "SWORD N"), &[(2, 4)], &[]);
            critique_with(&mut critic, &change, &crossing, None, 0).value() / (UNIT * 4.0)
        })
        .collect();
    assert!(paid.iter().zip([3.0, 3.0, 3.0, 1.0]).all(|(&a, b)| approx(a, b)), "one of the four is hit: {paid:?}");
}

#[test]
fn bodies_that_cannot_die_pay_no_swing_and_dodongo_pays_a_blade() {
    let mut ram = armed();
    ram.enemy(5, enemy::MANHANDLA, 100, 100).enemy(1, enemy::MANHANDLA, 84, 100);
    let r = critique(&mut by_damage(), &counted(step(&ram, &ram, "SWORD N"), &[(5, 4), (1, 1)], &[]));
    assert!(approx(r.value(), UNIT * 4.0), "the hand alone: {}", r.value());
    let r = critique(&mut by_damage(), &counted(step(&ram, &ram, "SWORD N"), &[(5, 4)], &[]));
    assert!(r.is_empty(), "no pay, and no miss: {:?}", names(&r));
    // Dodongo has 15 and one stab of a stunned one takes them all: what the blade deals.
    let mut ram = Ram::new();
    ram.enemy(1, enemy::DODONGO, 100, 100).set(Var::Sword, 3);
    let r = critique(&mut by_damage(), &counted(step(&ram, &ram, "SWORD N"), &[(1, 15)], &[]));
    assert!(approx(r.value(), UNIT * 4.0 * 4.0));
}

#[test]
fn a_shot_is_paid_what_it_took_in_the_end() {
    let mut ram = armed();
    ram.enemy(1, enemy::AQUAMENTUS, 100, 100);
    let back = |frames: f64| PBRS_GAMMA.powf(-frames / 8.0);
    for (landed, units) in [(&[][..], -4.0), (&[(1, 4)][..], 0.0), (&[(1, 6)][..], 2.0)] {
        let mut critic = by_damage();
        let fired = shot(counted(step(&ram, &ram, "BEAMS N"), &[(1, 4)], &[]), 7, &[(1, 4)]);
        assert!(approx(critique(&mut critic, &fired).value(), UNIT * 4.0 * 8.0), "blade and beam");
        // The boss died meanwhile: the shot is settled at the price it was paid by, over the frames since.
        let r = critique(&mut critic, &over(&Ram::new(), 7, 80, &[(1, 4)], landed));
        assert!(approx(r.value(), UNIT * 4.0 * units * back(80.0)), "{landed:?}: {}", r.value());
        assert!(critique(&mut critic, &over(&Ram::new(), 7, 80, &[(1, 4)], landed)).is_empty(), "once");
    }
    let mut critic = by_damage();
    critique(&mut critic, &shot(counted(step(&ram, &ram, "BEAMS N"), &[], &[]), 7, &[(1, 4)]));
    let r = critique(&mut critic, &over(&ram, 7, 5000, &[(1, 4)], &[]));
    assert!(approx(r.value(), -UNIT * 4.0 * 4.0 * back(400.0)), "no longer than the look-ahead: {}", r.value());
}

#[test]
fn other_weapons_pay_as_without_the_term() {
    let mut ram = armed();
    ram.enemy(1, enemy::STALFOS, 40, 100).enemy(2, enemy::STALFOS, 60, 100);
    for action in ["ARROW N", "CANDLE N", "MOVE N 8", "WAIT 8", "BOMB N"] {
        let change = counted(step(&ram, &ram, action), &[], &[(1, 2)]);
        let (with, without) = (critique(&mut by_damage(), &change), critique(&mut critic(), &change));
        assert_eq!(with.value(), without.value(), "{action}");
        assert!(with.contains("reward-hit"), "{action}");
    }
    // An earlier swing's shot landing on a walking step pays nothing there: its account does.
    let mut change = counted(step(&ram, &ram, "MOVE N 8"), &[], &[]);
    change.enemies_hit = vec![(1, 2)];
    assert!(critique(&mut by_damage(), &change).is_empty());
    // A blast that lands on a swing's step beside it.
    let r = critique(&mut by_damage(), &counted(step(&ram, &ram, "SWORD N"), &[(2, 1)], &[(1, 4)]));
    assert_eq!(names(&r), ["reward-swing-damage", "reward-hit"]);
    assert!(approx(r.value(), UNIT + REWARD_SMALL));
    // In a cave a swing that hits is charged once, and pays nothing.
    let mut cave = ram.clone();
    cave.set(Var::Level, 0).set(Var::Mode, 11);
    let r = critique(&mut by_damage(), &counted(step(&cave, &cave, "SWORD N"), &[(2, 1)], &[(1, 4)]));
    assert_eq!(names(&r), ["penalty-attack-cave"]);
}

// --- Dec 25: the narrowed `drops-left` (`drops_left_narrow`; ~/zelda/research/reward-hunt/DROPS.md §6) ---

/// A pack on Link's row in [`Ram::new`]'s 0x44, a few tiles W of him (an open floor in a synthetic image: tile 0
/// walks everywhere).
const PACK_NEAR: (u8, u8) = (64, 141);
/// Beyond [`water_wall`].
const PACK_FAR: (u8, u8) = (192, 141);

/// `ram` with a dropped bomb pack (object type $60, item BOMBS) in object slot $B at `at`, `ticks` lifetime ticks left.
fn pack(ram: &Ram, at: (u8, u8), ticks: u8) -> Ram {
    let mut r = ram.clone();
    let slot = 0xB;
    r.0[tables::OBJ_ID.0 + slot] = 0x60;
    r.0[tables::OBJ_STATUS.0 + slot] = zelda::enums::item::BOMBS as u8;
    r.0[tables::ITEM_TIMER.0 + slot] = ticks;
    r.0[tables::OBJ_POS_X.0 + slot] = at.0;
    r.0[tables::OBJ_POS_Y.0 + slot] = at.1;
    r
}

/// `ram` with water from the top of the room to the bottom in columns 18 and 19: Link (column 15) can't walk to
/// [`PACK_FAR`] (column 24).
fn water_wall(ram: &Ram) -> Ram {
    let mut r = ram.clone();
    let tiles = tables::TILE_LAYOUT.0;
    for column in [18, 19] {
        r.0[tiles + column * 22..tiles + column * 22 + 22].fill(zelda::room::WATER_TILE);
    }
    r
}

/// goriya's task (it names no `drops-left`) with the ending named (`named`) and `drops_left_narrow` (`narrow`).
fn drops_config(named: bool, narrow: bool) -> SpecialistConfig {
    let mut config = (*common::game_data().specialist("goriya").unwrap()).clone();
    assert!(!config.endings.contains_key(env::end_conditions::DROPS_LEFT) && !config.drops_left_narrow);
    if named {
        config.endings.insert(env::end_conditions::DROPS_LEFT.into(), env::rewards::SOFT_FAILURE.into());
    }
    config.drops_left_narrow = narrow;
    config
}

/// The objective of the exit E with `own` of Link's own bombs (`Objective::own_bombs`: a granted one is not his).
fn bag_objective(own: i32) -> Objective {
    Objective { own_bombs: own, ..objective(&[EAST]) }
}

/// The step from `before` to `after` (an exit E into 0x45 unless `after` stays) scored under `config`.
fn drops_scored(config: &SpecialistConfig, before: &Ram, after: &Ram, own: i32) -> env::rewards::Scored {
    let change = step(before, after, "MOVE E 8");
    let objective = bag_objective(own);
    let mut critic = GameplayCritic::for_config(config).unwrap();
    let mut ends = EndConditions::new(&config.rooms, &config.success, config.one_room, None, None, 2000);
    let c = Critique {
        change: &change,
        map: &MAP,
        prev_objective: &objective,
        objective: &objective,
        prev_wavefront: None,
        wavefront: None,
        quiet_steps: 0,
    };
    score_step(config, &mut critic, &mut ends, &c, 1.0, 1, &change.state, &HeartContext::default()).unwrap()
}

/// Link's walking distance to the pack of `ram` by the target rule's reach test (`objective::walk_distance`).
fn pack_distance(ram: &Ram, own: i32) -> Option<i32> {
    let state = ram.view();
    let item = state.items.iter().find(|it| it.id == zelda::enums::item::BOMBS).expect("a pack");
    let tiles: Vec<Target> = item.take_tiles(state.link_bounds()).into_iter().map(Target::Tile).collect();
    env::objective::walk_distance(&state, &bag_objective(own), &tiles)
}

/// DROPS.md §6's cases: (case, the state the exit starts from, the state it ends in, Link's own bombs, the RAM's
/// bombs, does `drops-left` fire as round 43 has it, does the narrowed form fire).
fn drops_cases() -> Vec<(String, Ram, Ram, i32, u8, bool, bool)> {
    let room = Ram::new().with(Var::BombMax, 8);
    let near = pack(&room, PACK_NEAR, 0xFF);
    let d = pack_distance(&near, 4).expect("the near pack is walked to");
    assert!(d > 0, "{d}");
    // ticks × 2 ≥ d × 6 + 30 frames: 3d + 15 ticks just do.
    let enough = u8::try_from(3 * d + 15).unwrap();
    let walled = water_wall(&room);
    let far = pack(&walled, PACK_FAR, 0xFF);
    assert_eq!(pack_distance(&far, 4), None, "beyond the water");
    assert!(pack_distance(&pack(&room, PACK_FAR, 0xFF), 4).is_some(), "without the water it is walked to");
    let mut crowded = near.clone();
    for slot in 1..=3 {
        crowded.enemy(slot, enemy::RED_GORIYA, 0x30 + 0x20 * slot as u8, 0x60);
    }
    let out = |ram: &Ram| ram.room(EAST);
    let mut cases = vec![
        ("the bag full of his own bombs".to_owned(), near.clone(), out(&near), 8, 8, false, false),
        ("a granted bomb in a bag at 4 of his own".to_owned(), near.clone(), out(&near), 4, 8, true, true),
        ("the bag at 4, a reachable pack with ticks".to_owned(), near.clone(), out(&near), 4, 4, true, true),
        ("an empty bag, a reachable pack with ticks".to_owned(), near.clone(), out(&near), 0, 0, true, true),
        ("a pack out of reach".to_owned(), far.clone(), out(&far), 4, 4, true, false),
        (format!("{enough} ticks: the walk of {d} tiles and the margin"), pack(&room, PACK_NEAR, enough),
            out(&room), 4, 4, true, true),
        (format!("{} ticks: too few for the walk and the margin", enough - 1), pack(&room, PACK_NEAR, enough - 1),
            out(&room), 4, 4, true, false),
        ("a pack with under 16 ticks".to_owned(), pack(&room, PACK_NEAR, 15), out(&room), 4, 4, false, false),
        ("a vanished pack".to_owned(), room.clone(), out(&room), 4, 4, false, false),
        ("a pack that falls during the exit step".to_owned(), room.clone(), out(&near), 4, 4, false, false),
        ("a pack that fell one decision before he leaves".to_owned(), near.clone(), out(&room), 4, 4, true, true),
        ("a reachable pack among live monsters".to_owned(), crowded.clone(), out(&crowded), 4, 4, true, true),
    ];
    for own in 5..=8 {
        cases.push((format!("the bag at {own} of 8"), near.clone(), out(&near), own, own as u8, own < 8, false));
    }
    cases
}

/// Off (the default), `drops-left` is round 43's for every case of DROPS.md §6's table: a correct exit ends
/// `drops-left` (a soft failure, no exit reward) wherever a pack of 16+ ticks lies and the bag has room for one of
/// his own; never where the task does not name the ending.
#[test]
fn drops_left_off_the_narrow_form_is_round_43s() {
    let (named, plain) = (drops_config(true, false), drops_config(false, false));
    for (case, before, after, own, held, fires, _) in drops_cases() {
        let (before, after) = (before.with(Var::Bombs, held), after.with(Var::Bombs, held));
        let scored = drops_scored(&named, &before, &after, own);
        let want = if fires { env::end_conditions::DROPS_LEFT } else { EXIT_CORRECT };
        assert_eq!(scored.ending.as_deref(), Some(want), "{case}");
        assert_eq!(scored.rewards.contains("reward-new-location"), !fires, "{case}: {:?}", names(&scored.rewards));
        if fires {
            assert_eq!(scored.outcome, Some(env::rewards::SOFT_FAILURE), "{case}");
            assert!(scored.terminated, "{case}");
        }
        let scored = drops_scored(&plain, &before, &after, own);
        assert_eq!(scored.ending.as_deref(), Some(EXIT_CORRECT), "{case}: the ending not named");
        assert!(scored.rewards.contains("reward-new-location"), "{case}");
    }
}

/// `drops_left_narrow: true`: the ending fires only for a pack Link could walk to (the target rule's reach test),
/// with ticks for the walk and a margin (ticks × 2 ≥ tiles × 6 + 30 frames), while his own bombs are 4 or fewer;
/// the state before the exit step as before, the live monsters unread.
#[test]
fn drops_left_narrow_fires_only_for_a_pack_he_could_walk_to_and_take_whole() {
    let narrow = drops_config(true, true);
    for (case, before, after, own, held, _, fires) in drops_cases() {
        let (before, after) = (before.with(Var::Bombs, held), after.with(Var::Bombs, held));
        let scored = drops_scored(&narrow, &before, &after, own);
        let want = if fires { env::end_conditions::DROPS_LEFT } else { EXIT_CORRECT };
        assert_eq!(scored.ending.as_deref(), Some(want), "{case}");
        assert_eq!(scored.rewards.contains("reward-new-location"), !fires, "{case}: {:?}", names(&scored.rewards));
        if fires {
            assert_eq!(scored.outcome, Some(env::rewards::SOFT_FAILURE), "{case}");
        }
    }
    // No exit, no ending: a step inside the room leaves nothing behind.
    let near = pack(&Ram::new().with(Var::BombMax, 8), PACK_NEAR, 0xFF);
    assert_eq!(drops_scored(&narrow, &near, &near, 0).ending, None);
}

/// `drops_left_bag: 5` and `drops_left_price: 3` (the owner, Dec 25: "Less than 6 I'm ALWAYS headed back to pick
/// it up, 6 I'm PROBABLY headed back, 7 PROBABLY not"): a pack in reach left behind fails the room at 0 to 5 of his own
/// bombs, costs 3 at 6 with the room still won, and nothing at 7. Out of reach or without the ticks it costs nothing at
/// any count.
#[test]
fn a_pack_left_fails_the_room_to_5_in_hand_costs_3_at_6_and_nothing_at_7() {
    let mut config = drops_config(true, true);
    config.drops_left_bag = 5;
    config.drops_left_price = 3.0;
    let room = Ram::new().with(Var::BombMax, 8);
    let walled = water_wall(&room);
    let (near, far) = (pack(&room, PACK_NEAR, 0xFF), pack(&walled, PACK_FAR, 0xFF));
    let leave = |before: &Ram, own: i32| {
        let before = before.with(Var::Bombs, own as u8);
        drops_scored(&config, &before, &before.room(EAST), own)
    };
    for own in 0..=8 {
        let scored = leave(&near, own);
        let want = if own <= 5 { env::end_conditions::DROPS_LEFT } else { EXIT_CORRECT };
        assert_eq!(scored.ending.as_deref(), Some(want), "{own}");
        let price = scored.rewards.get("penalty-left-bombs").map(|o| o.value);
        assert_eq!(price, (own == 6).then_some(-3.0), "{own}");
        // The price is the whole 3 off the step, not what the clamp leaves of it.
        if own == 6 {
            assert!(approx(leave(&near, 7).rewards.value() - scored.rewards.value(), 3.0));
        }
        let scored = leave(&far, own);
        assert_eq!(scored.ending.as_deref(), Some(EXIT_CORRECT), "out of reach at {own}");
        assert!(!scored.rewards.contains("penalty-left-bombs"), "out of reach at {own}");
    }
}

/// The narrowed rule to 5 in hand, 3 off at 6, a walk of `far` tiles at the most.
fn owed_config(far: Option<i32>) -> SpecialistConfig {
    let mut config = drops_config(true, true);
    config.drops_left_bag = 5;
    config.drops_left_price = 3.0;
    config.drops_left_far = far;
    config
}

/// `states` one after another (his own bombs with each), then out E: the last step's score.
fn walked_out(config: &SpecialistConfig, states: &[(Ram, i32)]) -> env::rewards::Scored {
    walked_out_after(config, states, 0)
}

/// [`walked_out`] with a fight for the objective of the first `fight` states.
fn walked_out_after(config: &SpecialistConfig, states: &[(Ram, i32)], fight: usize) -> env::rewards::Scored {
    let mut critic = GameplayCritic::for_config(config).unwrap();
    let mut ends = EndConditions::for_config(config);
    let held = |(ram, own): &(Ram, i32)| ram.with(Var::Bombs, *own as u8);
    let out = (held(states.last().unwrap()).room(EAST), states.last().unwrap().1);
    let mut scored = None;
    for (i, before) in states.iter().enumerate() {
        let after = states.get(i + 1).unwrap_or(&out);
        let change = step(&held(before), &held(after), "MOVE E 8");
        let kind = |i: usize| if i < fight { ObjectiveKind::Fight } else { bag_objective(0).kind };
        let prev_objective = Objective { kind: kind(i), ..bag_objective(before.1) };
        let objective = Objective { kind: kind(i + 1), ..bag_objective(after.1) };
        let c = Critique {
            change: &change,
            map: &MAP,
            prev_objective: &prev_objective,
            objective: &objective,
            prev_wavefront: None,
            wavefront: None,
            quiet_steps: 0,
        };
        let at = i as u64 + 1;
        scored = Some(score_step(config, &mut critic, &mut ends, &c, 1.0, at, &change.state, &HeartContext::default()).unwrap());
    }
    scored.unwrap()
}

/// `drops_left_far` (the owner, Dec 25: one from a shot across the room may lie): a pack that fell farther off costs the
/// price to 6 in hand and never fails the room; one of just that walk still does.
#[test]
fn a_pack_that_fell_across_the_room_costs_the_price_and_fails_nothing() {
    let across = pack(&Ram::new().with(Var::BombMax, 8), PACK_FAR, 0xFF);
    let walk = pack_distance(&across, 4).unwrap();
    for (far, own, ends, price) in [
        (walk - 1, 0, false, Some(-3.0)),
        (walk - 1, 5, false, Some(-3.0)),
        (walk - 1, 6, false, Some(-3.0)),
        (walk - 1, 7, false, None),
        (walk, 5, true, None),
    ] {
        let scored = walked_out(&owed_config(Some(far)), &[(across.clone(), own)]);
        let want = if ends { env::end_conditions::DROPS_LEFT } else { EXIT_CORRECT };
        assert_eq!(scored.ending.as_deref(), Some(want), "{own} in hand, {walk} tiles, limit {far}");
        assert_eq!(scored.rewards.get("penalty-left-bombs").map(|o| o.value), price, "{own} in hand, limit {far}");
    }
}

/// A pack is judged where it fell: waited out at the door, or walked away from, it is owed as it was; taken, early or
/// late or on the way out, it is not; a second one is owed for itself.
#[test]
fn a_pack_is_judged_where_it_fell_not_at_the_door() {
    let room = Ram::new().with(Var::BombMax, 8);
    let lies = |ticks| pack(&room, PACK_NEAR, ticks);
    let away = |ram: &Ram| ram.with(Var::LinkX, 224).with(Var::LinkY, 141);
    let near = pack_distance(&lies(0xFF), 1).unwrap();
    let from_the_door = pack_distance(&away(&lies(0xFF)), 1).unwrap();
    assert!(near < from_the_door, "{near} {from_the_door}");
    let config = owed_config(Some(near));
    let left = Some(env::end_conditions::DROPS_LEFT);
    let won = Some(EXIT_CORRECT);
    for (case, states, ending, price) in [
        ("waited out", vec![(lies(0xFF), 1), (lies(2), 1), (room.clone(), 1)], left, None),
        ("waited out at 6", vec![(lies(0xFF), 6), (lies(2), 6), (room.clone(), 6)], won, Some(-3.0)),
        ("walked away from", vec![(lies(0xFF), 1), (away(&lies(0xC0)), 1)], left, None),
        ("fell while he stood at the door", vec![(away(&room), 1), (away(&lies(0xFF)), 1)], won, Some(-3.0)),
        ("taken", vec![(lies(0xFF), 1), (room.clone(), 5)], won, None),
        ("taken in its last ticks", vec![(lies(0xFF), 1), (lies(2), 1), (room.clone(), 5)], won, None),
        ("one gone, one taken", vec![(lies(0xFF), 1), (lies(2), 1), (room.clone(), 1), (lies(0xFF), 1), (room.clone(), 5)], left, None),
        ("one gone, then the bag past the limit",
            vec![(lies(0xFF), 3), (lies(2), 3), (room.clone(), 3), (lies(0xFF), 3), (room.clone(), 7)], won, None),
        ("taken with the bag full", vec![(lies(0xC0), 4), (room.clone(), 4)], won, None),
        ("a longer life in the same slot is another pack", vec![(lies(40), 1), (lies(2), 1), (lies(0xFF), 1), (room.clone(), 5)], left, None),
    ] {
        let scored = walked_out(&config, &states);
        assert_eq!(scored.ending.as_deref(), ending, "{case}");
        assert_eq!(scored.rewards.get("penalty-left-bombs").map(|o| o.value), price, "{case}");
    }
}

/// Two packs: one taken, inside the room or on the way out, leaves the other owed.
#[test]
fn one_pack_taken_of_two_leaves_the_other_owed() {
    let room = Ram::new().with(Var::BombMax, 8);
    let second = |ram: &Ram| {
        let mut r = pack(ram, PACK_NEAR, 0xF0);
        for table in [tables::OBJ_ID, tables::OBJ_STATUS, tables::ITEM_TIMER, tables::OBJ_POS_X, tables::OBJ_POS_Y] {
            r.0[table.0 + 0xA] = r.0[table.0 + 0xB];
        }
        r.0[tables::OBJ_ID.0 + 0xB] = 0;
        r
    };
    let both = pack(&second(&room), PACK_FAR, 0xF0);
    let config = owed_config(None);
    let left = Some(env::end_conditions::DROPS_LEFT);
    assert_eq!(walked_out(&config, &[(both.clone(), 0), (second(&room), 4)]).ending.as_deref(), left);
    assert_eq!(walked_out(&config, &[(both, 0), (second(&room), 4), (room, 8)]).ending.as_deref(), Some(EXIT_CORRECT));
}

/// A pack that runs out while the room's monsters are still to be killed costs the price and never the room; one that
/// runs out after the fight, or falls in it and still lies at its end, is owed in full.
#[test]
fn a_pack_that_runs_out_in_the_fight_costs_the_price_alone() {
    let room = Ram::new().with(Var::BombMax, 8);
    let lies = |ticks| pack(&room, PACK_NEAR, ticks);
    for (fight, ending, price) in [(3, EXIT_CORRECT, Some(-3.0)), (2, env::end_conditions::DROPS_LEFT, None)] {
        let states = [(lies(0xFF), 1), (lies(2), 1), (room.clone(), 1), (room.clone(), 1)];
        let scored = walked_out_after(&owed_config(None), &states, fight);
        assert_eq!(scored.ending.as_deref(), Some(ending), "{fight} states of fight");
        assert_eq!(scored.rewards.get("penalty-left-bombs").map(|o| o.value), price, "{fight} states of fight");
    }
}

/// What he can't reach as it falls is owed from the moment he can.
#[test]
fn a_pack_shut_in_is_owed_once_the_way_is_open() {
    let room = Ram::new().with(Var::BombMax, 8);
    let (open, shut) = (pack(&room, PACK_FAR, 0xFF), pack(&water_wall(&room), PACK_FAR, 0xFF));
    let config = owed_config(None);
    let last = pack(&room, PACK_FAR, 2);
    assert_eq!(walked_out(&config, &[(shut.clone(), 1), (last.clone(), 1), (room.clone(), 1)]).ending.as_deref(), Some(EXIT_CORRECT));
    let opened = walked_out(&config, &[(shut, 1), (open, 1), (last, 1), (room, 1)]);
    assert_eq!(opened.ending.as_deref(), Some(env::end_conditions::DROPS_LEFT));
}

/// Under `drops_left_price` a task's `left_drop_penalty` (the Wizzrobes') is for hearts and fairies alone: a pack
/// is never charged twice, and at 7 in hand not at all.
#[test]
fn the_bomb_price_takes_the_packs_out_of_the_left_drop_penalty() {
    let near = pack(&Ram::new().with(Var::BombMax, 8), PACK_NEAR, 0xFF);
    for (price, own, want) in [(0.0, 7, true), (3.0, 7, false), (3.0, 6, false), (3.0, 3, false)] {
        let mut config = drops_config(true, true);
        config.drops_left_bag = 5;
        config.reward.left_drop_penalty = 3.0;
        config.drops_left_price = price;
        let before = near.with(Var::Bombs, own as u8);
        let scored = drops_scored(&config, &before, &before.room(EAST), own);
        assert_eq!(scored.rewards.contains("penalty-left-drop"), want, "price {price}, {own} in hand");
    }
}

/// `reward.swing_damage_with_rod`: without the rod the critic is the task's as if it named neither the pay by damage nor
/// the decay by health; with it the terms that pay a swing's hit otherwise are out.
#[test]
fn before_the_rod_the_tasks_own_hit_terms_pay() {
    let mut config = (*common::game_data().specialist("goriya").unwrap()).clone();
    config.reward.orbiter_hit = 0.5;
    let plain = GameplayCritic::for_config(&config).unwrap();
    config.reward.swing_damage = 0.0625;
    config.reward.burn_in_reach = Some(1.0);
    config.reward.swing_damage_with_rod = true;
    config.reward.decay_beyond_health = true;
    let at = |rod: u8| GameplayCritic::for_state(&config, &Ram::new().with(Var::MagicRod, rod).view()).unwrap();
    let hit_terms = |c: &GameplayCritic| [c.beam_kill_reward, c.beam_timed_reward, c.beam_unfired_penalty, c.orbiter_hit];
    assert!(hit_terms(&plain).iter().all(|&v| v > 0.0));
    assert_eq!((hit_terms(&at(0)), at(0).pays_by_damage(), at(0).fights.is_some()), (hit_terms(&plain), false, false));
    assert_eq!((hit_terms(&at(1)), at(1).pays_by_damage(), at(1).fights.is_some()), ([0.0; 4], true, true));
}

/// `reward.weapon_bomb_miss` (Manhandla's task, 0.25): a bomb that hurt nothing in a `bomb_weapon` room costs it beside
/// `penalty-bomb-used`, 0.50 in all, whatever the route needs ahead; one that hurt something costs its use alone; a bomb
/// in any other room keeps the route's price.
#[test]
fn a_missed_bomb_in_a_bomb_weapon_room_costs_the_tasks_price() {
    let manhandla = MapLocation::new(3, 0x4d, false);
    assert!(MAP.bomb_weapon(manhandla));
    let mut room = Ram::new().with(Var::Bombs, 3).room(manhandla);
    room.enemy(3, enemy::MANHANDLA, 40, 60);
    let at = |r: &Ram, state: u8| r.with(Var::BombOrFlameAnimation, state).with(Var::Bombs, 2);
    let paid = |room: &Ram, ahead: i32, hurt: bool| -> f64 {
        let mut c = critic();
        c.weapon_bomb_miss = 0.25;
        let o = Objective { own_bombs: 3, bombs_ahead: ahead, ..objective(&[EAST]) };
        let mut end = step(&at(room, 0x13), &at(room, 0x14), "WAIT 8");
        if hurt {
            end.observed.blast_bombs = zelda::ledger::weapon_bit(zelda::ledger::BOMB_1);
        }
        let steps = [step(room, &at(room, 0x12), "BOMB N"), step(&at(room, 0x12), &at(room, 0x13), "WAIT 8"), end];
        steps.iter().map(|change| critique_with(&mut c, change, &o, None, 0).value()).sum()
    };
    assert!(approx(paid(&room, 5, false), -0.5));
    assert!(approx(paid(&room, 0, false), -0.5), "the route needs no more bombs");
    assert!(approx(paid(&room, 5, true), -0.25));
    let mut other = Ram::new().with(Var::Bombs, 3);
    other.enemy(3, enemy::STALFOS, 40, 60);
    assert!(approx(paid(&other, 0, false), -0.25), "no bomb_weapon room");
}

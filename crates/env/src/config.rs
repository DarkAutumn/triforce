//! Specialist task configs (`specialists/<name>.yaml`; the Python `triforce/specialist.py` only wraps them) and the
//! shared game data (`game.yaml`, `routes.yaml` with its families, `chain_hp.json`), loaded once into an
//! `Arc<GameData>`.
//!
//! Keys, defaults and validators are defined here; `curriculum.fraction`,
//! `curriculum.threshold` and `harvested_fraction` must lie in [0, 1], `route` must name a routes.yaml route, reward
//! weights must be finite, `endings` keys must name an ending the override can change, step limits must fit a u32,
//! `reward_profile` must be known, and the configs, game.yaml `specialist:` tags and routes.yaml `families` must
//! agree (checked at load).

use crate::critic::{REWARD_PROFILES, SPLIT_BOTH, SPLIT_ONE_SIDE};
use crate::curriculum::StuckRule;
use crate::end_conditions::{
    CLOCK_OUT, DEFAULT_ENDINGS, DROPS_LEFT, ENTER_ROOM_PREFIX, MAX_STEPS, NO_DAMAGE, NO_ROOM_PROGRESS,
    SUCCESS_KINDS, WHIRLWIND_MISSED, validate_success_kind,
};
use crate::heart_value::HeartValues;
use crate::left_packs::NarrowDrops;
use crate::rewards::{HARD_FAILURE, OUTCOMES, SOFT_FAILURE, SUCCESS};
use crate::start_states::MIN_CHAIN_SAMPLES;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use zelda::enums::ActionKind;
use zelda::game::GameView;
use zelda::room_entry::{DoorRule, EntryRule};
use zelda::{GameMap, MapLocation};

/// A config, game data or state-file problem (`ConfigError(ValueError)` in Python).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

fn err<T>(msg: impl Into<String>) -> Result<T, ConfigError> {
    Err(ConfigError(msg.into()))
}

/// Start states (`TFZSTATE` files), relative to the repo root.
pub const STATES_DIR: &str = "triforce/states";

/// '(1, 0x73)', '(0, 0x77, cave)', '1, 0x73' -> MapLocation (`specialist.parse_room`).
pub fn parse_room(text: &str) -> Result<MapLocation, ConfigError> {
    let bad = || {
        ConfigError(format!(
            "Bad room {text:?}; expected '(level, 0xRR)' or '(level, 0xRR, cave)'"
        ))
    };
    let mut s = text.trim();
    s = s.strip_prefix('(').unwrap_or(s);
    s = s.strip_suffix(')').unwrap_or(s);
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if !(2..=3).contains(&parts.len()) || (parts.len() == 3 && parts[2] != "cave") {
        return Err(bad());
    }
    if parts[0].is_empty() || !parts[0].bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad());
    }
    let level: u8 = parts[0].parse().map_err(|_| bad())?;
    let room = if let Some(hex) = parts[1].strip_prefix("0x") {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(bad());
        }
        u8::from_str_radix(hex, 16).map_err(|_| bad())?
    } else if !parts[1].is_empty() && parts[1].bytes().all(|b| b.is_ascii_digit()) {
        parts[1].parse().map_err(|_| bad())?
    } else {
        return Err(bad());
    };
    Ok(MapLocation::new(level, room, parts.len() == 3))
}

/// A `ram_randomization` room key: '(level, 0xRR)', every start in the room, or (round 40) '(level, 0xRR, SIDE)', a
/// start entering it from SIDE (N, S, W or E: the routes.yaml entry its state's name spells, `StateName::entry`), so
/// a room the route crosses twice is told apart by its passes (3:0x5b: S on the first, W on the last).
pub fn parse_room_key(text: &str) -> Result<(MapLocation, Option<&'static str>), ConfigError> {
    let inner = text.trim().trim_start_matches('(').trim_end_matches(')');
    if let Some((room, side)) = inner.rsplit_once(',') {
        let entry = match side.trim() {
            "N" => Some("N"),
            "S" => Some("S"),
            "W" => Some("W"),
            "E" => Some("E"),
            _ => None,
        };
        if let Some(entry) = entry {
            let at = parse_room(room)?;
            if at.in_cave {
                return err(format!("Bad room {text:?}: a side names a room's doorway, not a cave's"));
            }
            return Ok((at, Some(entry)));
        }
    }
    parse_room(text).map(|at| (at, None))
}

/// MapLocation -> '(1, 0x73)' / '(0, 0x77, cave)' (`specialist.format_room`).
pub fn format_room(location: MapLocation) -> String {
    location.to_string()
}

/// A room as YAML writes it: a string or a `[level, room(, 'cave')]` list.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum RoomSpec {
    Text(String),
    List(Vec<Scalar>),
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum Scalar {
    Int(i64),
    Text(String),
}

impl RoomSpec {
    fn parse(&self) -> Result<MapLocation, ConfigError> {
        match self {
            RoomSpec::Text(t) => parse_room(t),
            RoomSpec::List(items) => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|s| match s {
                        Scalar::Int(i) => i.to_string(),
                        Scalar::Text(t) => t.clone(),
                    })
                    .collect();
                parse_room(&parts.join(", "))
            }
        }
    }
}

fn de_rooms<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<MapLocation>, D::Error> {
    let specs = Vec::<RoomSpec>::deserialize(d)?;
    specs
        .iter()
        .map(|s| s.parse().map_err(serde::de::Error::custom))
        .collect()
}

fn ser_rooms<S: serde::Serializer>(rooms: &[MapLocation], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(rooms.iter().map(|r| format_room(*r)))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

fn de_success<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    Ok(match OneOrMany::deserialize(d)? {
        OneOrMany::One(s) => vec![s],
        OneOrMany::Many(v) => v,
    })
}

/// An hp bound: a fraction of max hp, or 'max'.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HpBound {
    Max,
    Fraction(f64),
}

impl HpBound {
    pub fn value(self) -> f64 {
        match self {
            HpBound::Max => 1.0,
            HpBound::Fraction(f) => f,
        }
    }
}

impl Serialize for HpBound {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            HpBound::Max => s.serialize_str("max"),
            HpBound::Fraction(f) => s.serialize_f64(*f),
        }
    }
}

impl<'de> Deserialize<'de> for HpBound {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Num(f64),
            Text(String),
        }
        match Raw::deserialize(d)? {
            Raw::Num(f) => Ok(HpBound::Fraction(f)),
            Raw::Text(t) if t == "max" => Ok(HpBound::Max),
            Raw::Text(t) => Err(serde::de::Error::custom(format!(
                "hp bound must be a number or 'max', got {t:?}"
            ))),
        }
    }
}

/// A bool, also accepting the YAML 1.1 words PyYAML reads as bools (`on`/`off`, `yes`/`no`, any of their
/// lowercase, Capitalized or UPPER forms), so hand-written `{bombs: off}` keeps working under YAML 1.2.
fn de_bool<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Raw {
        Bool(bool),
        Text(String),
    }
    match Raw::deserialize(d)? {
        Raw::Bool(b) => Ok(b),
        Raw::Text(t) => match t.as_str() {
            "on" | "On" | "ON" | "yes" | "Yes" | "YES" | "true" | "True" | "TRUE" => Ok(true),
            "off" | "Off" | "OFF" | "no" | "No" | "NO" | "false" | "False" | "FALSE" => Ok(false),
            _ => Err(serde::de::Error::custom(format!(
                "expected a boolean (true/false/on/off), got {t:?}"
            ))),
        },
    }
}

fn yes() -> bool {
    true
}

fn is_yes(b: &bool) -> bool {
    *b
}

fn one() -> f64 {
    1.0
}

fn half() -> f64 {
    0.5
}

/// The keys added after the generation's tasks were pinned (round 40, "The Goriya teacher") leave a config's JSON
/// (`to_json`: manifests, `to_dict`, the pinned task hashes) untouched while they hold their default.
fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

fn split_one_side() -> f64 {
    SPLIT_ONE_SIDE
}

fn split_both() -> f64 {
    SPLIT_BOTH
}

fn is_split_one_side(v: &f64) -> bool {
    *v == SPLIT_ONE_SIDE
}

fn is_split_both(v: &f64) -> bool {
    *v == SPLIT_BOTH
}

/// `reward.sword_blocked_penalty`'s default (round 38): a Bubble's touch, priced flat at `REWARD_TINY`. Measured on
/// `d3first`'s Bubble rooms (round38.md "A Bubble's touch"): a touch costs 0.07-0.08 hearts (0.04 at
/// `penalty-lost-health`'s 0.25 a half heart) and about 90 frames of the visit; `REWARD_TINY` is the nearest step.
pub const SWORD_BLOCKED_PENALTY: f64 = crate::rewards::REWARD_TINY;

fn sword_blocked_penalty() -> f64 {
    SWORD_BLOCKED_PENALTY
}

/// Round 38's sword-shot terms (the owner: "more reward for long range kills (out of melee range), and possibly a
/// small penalty for ignoring a lined up shot"; `zelda::beams`). `reward-beam-kill`: a kill a sword shot makes out of
/// melee range, on the firing step (beside `reward-beam-hit`'s `REWARD_MEDIUM`, so such a kill fills the step's
/// clamp where a melee kill pays `reward-hit`'s `REWARD_SMALL`).
pub const BEAM_KILL_REWARD: f64 = crate::rewards::REWARD_MEDIUM;
/// `reward-beam-timed`: a shot fired where the projection has it meet a monster out of melee range, each moving
/// straight on, whether or not it turns away before.
pub const BEAM_TIMED_REWARD: f64 = 2.0 * crate::rewards::REWARD_TINY;
/// `penalty-beam-unfired`: a decision lined up for such a shot, with the shot ready, that fires none. A hit costs at
/// least 0.5 (`penalty-lost-health` 0.25 a half heart and `penalty-lost-beams` 0.25): 25 decisions lined up without
/// a shot cost what one hit does, so a dodge always pays more than a shot that walks into one.
pub const BEAM_UNFIRED_PENALTY: f64 = 2.0 * crate::rewards::REWARD_MINIMUM;

fn beam_kill_reward() -> f64 {
    BEAM_KILL_REWARD
}

fn beam_timed_reward() -> f64 {
    BEAM_TIMED_REWARD
}

fn beam_unfired_penalty() -> f64 {
    BEAM_UNFIRED_PENALTY
}

/// `reward-beam-hit`: a hit while a sword shot flies, twice the blade's `REWARD_SMALL`.
pub const BEAM_HIT_REWARD: f64 = crate::rewards::REWARD_MEDIUM;
/// `reward-beam-distance`: beside it, for a monster farther than `critic::BEAM_DISTANCE_THRESHOLD`.
pub const BEAM_DISTANCE_REWARD: f64 = crate::rewards::REWARD_TINY;

fn beam_hit_reward() -> f64 {
    BEAM_HIT_REWARD
}

fn beam_distance_reward() -> f64 {
    BEAM_DISTANCE_REWARD
}

fn is_beam_hit_reward(v: &f64) -> bool {
    *v == BEAM_HIT_REWARD
}

fn is_beam_distance_reward(v: &f64) -> bool {
    *v == BEAM_DISTANCE_REWARD
}

/// `reward:` block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewardConfig {
    #[serde(default = "yes", deserialize_with = "de_bool")]
    pub pbrs: bool,
    /// `reward-block-projectile` is `REWARD_MEDIUM` × this per shot the shield parries (`zelda::Change`'s
    /// `projectile_blocks`).
    #[serde(default = "one")]
    pub block_reward: f64,
    /// Round 40 ("The Goriya teacher"): `reward-block-projectile` decays on its own count of blocks a room (full for
    /// the first `COMBAT_DECAY_THRESHOLD`, then halving), not on the room's combat count that hits and kills share
    /// (default off: the shared count, under which a block late in a long fight pays almost nothing). Blocks still
    /// advance the shared count, so hits and kills pay as without it.
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub block_own_decay: bool,
    /// A room's combat rewards decay by the health taken beyond what its monsters came in with ([`crate::fight`],
    /// docs/wand-swing-study.md 6.4), not by the hits made: a long fight pays its last monster as its first, and what
    /// splits off or comes back pays less with every hit. Parries then decay on their own count, as with
    /// `block_own_decay`. Absent from the JSON while off, the default.
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub decay_beyond_health: bool,
    #[serde(default, deserialize_with = "de_bool")]
    pub nearby_items: bool,
    #[serde(default)]
    pub quiet_enemy_penalty: f64,
    /// `reward-gained-health` is `REWARD_MAXIMUM` for any health gained, instead of 0.25–0.75 scaled by how hurt
    /// Link was.
    #[serde(default, deserialize_with = "de_bool")]
    pub fixed_pickup_reward: bool,
    /// Every dropped item (bombs, rupees, clock, heart, fairy) is a PBRS target alongside the room's targets;
    /// hearts and fairies only while Link is below max health (they only heal).
    #[serde(default, deserialize_with = "de_bool")]
    pub item_targets: bool,
    /// Round 25 (Manhandla's bombs): once the room's fight is over, the wanted drops (bombs below Link's bomb
    /// maximum, a heart or fairy below max health) are the only PBRS and `target` destinations until taken or gone,
    /// before the treasure and the exits (`objective::is_wanted_drop`); dropped bombs at the maximum are no target.
    #[serde(default, deserialize_with = "de_bool")]
    pub drops_first: bool,
    /// `penalty-left-drop` per wanted drop (as `drops_first` says, still takeable for a while) on the floor when Link
    /// leaves the room (positive magnitude; 0 = off).
    #[serde(default)]
    pub left_drop_penalty: f64,
    /// What a bomb whose blast hurt nothing costs in a room whose weapon is the bomb (game.yaml `bomb_weapon`), beside
    /// `penalty-bomb-used`'s 0.25: `penalty-bomb-wasted`, which leaves those rooms out otherwise. Every such bomb, a
    /// granted one too (positive magnitude; 0 = off, absent from the JSON).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub weapon_bomb_miss: f64,
    /// Dropped hearts and fairies alone are PBRS targets while Link is below max health (round 25: the overworld
    /// families, where `item_targets`' rupees and bombs pulled Link into fights); `item_targets` includes them.
    #[serde(default, deserialize_with = "de_bool")]
    pub heal_targets: bool,
    /// `penalty-boss-ate-bomb` per bomb a Dodongo swallows (round 12; the stun-and-sword kill wants none).
    #[serde(default = "half")]
    pub boss_ate_bomb_penalty: f64,
    /// `penalty-sword-blocked` per step in which a Bubble's touch blocked the sword (`zelda::Change::bubble_touched`;
    /// round 38: a touch costs no health, so `penalty-lost-health` never saw it). Flat, like `penalty-lost-health`
    /// (positive magnitude; 0 = off).
    #[serde(default = "sword_blocked_penalty")]
    pub sword_blocked_penalty: f64,
    /// `reward-beam-kill` ([`BEAM_KILL_REWARD`]; round 38; 0 = off).
    #[serde(default = "beam_kill_reward")]
    pub beam_kill_reward: f64,
    /// `reward-beam-timed` ([`BEAM_TIMED_REWARD`]; round 38; 0 = off).
    #[serde(default = "beam_timed_reward")]
    pub beam_timed_reward: f64,
    /// `penalty-beam-unfired` ([`BEAM_UNFIRED_PENALTY`]; round 38; positive magnitude, 0 = off).
    #[serde(default = "beam_unfired_penalty")]
    pub beam_unfired_penalty: f64,
    /// What a sword shot's hit pays (`reward-beam-hit`, and a split's V while the shot flies: [`BEAM_HIT_REWARD`]).
    /// `REWARD_SMALL` (0.25) pays it as `reward-hit` pays the blade's: no pay for range (the owner, Dec 25: "a beam pays
    /// for the damage it lands"). Absent from the JSON at its default.
    #[serde(default = "beam_hit_reward", skip_serializing_if = "is_beam_hit_reward")]
    pub beam_hit_reward: f64,
    /// `reward-beam-distance` ([`BEAM_DISTANCE_REWARD`]), beside a shot's hit on a monster far from Link; 0 = off. Absent
    /// from the JSON at its default.
    #[serde(default = "beam_distance_reward", skip_serializing_if = "is_beam_distance_reward")]
    pub beam_distance_reward: f64,
    /// The projection behind `reward-beam-timed` and `penalty-beam-unfired` starts the shot where its first frame ends,
    /// 3 pixels further on ([`zelda::beams::ShotStart::FirstFrame`]). Off by default (absent from the JSON): the shot is
    /// projected a frame late.
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub beam_first_frame: bool,
    /// Hits are credited only for the health Link's weapons took ([`zelda::Session::set_weapon_hits_only`]): a monster
    /// that leaves by itself, or starts over as it was born, pays nothing. Off by default (absent from the JSON);
    /// `swing_damage` counts so already.
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub weapon_hits_only: bool,
    /// `reward-opened-bomb-wall` on the overworld too (game.yaml `bomb_secret`; on `d3first` 0x05's and 0x2c's rock
    /// walls), as in a dungeon: once a room and episode, whoever's bomb opened it (the owner, Dec 22). Off by default
    /// (absent from the JSON).
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub overworld_walls: bool,
    /// `penalty-aimless` per frame a calm decision adds to its stretch's waste (`zelda::aimless`, round 38: lasted
    /// beyond the walk the ground it gained needed, with nothing in the room that can hurt Link and a goal that does
    /// not go away), scaled by `shaping_scale` (positive magnitude; 0 = off, the default; never charged while a
    /// monster or shot is in the room).
    #[serde(default)]
    pub aimless_penalty: f64,
    /// Round 40 (Darknut40's switched-off proposal; the owner: "You never try to get to a darknut moving away from
    /// you on your row by following them directly"): `penalty-chase` per frame of a step that ends with some Darknut
    /// set to reverse onto Link at its next grid point (`zelda::darknut_rules::chasing`, `zelda::chase::TurnAt`'s
    /// `reverse_link`: the condition `obs.chase`'s `entity_chase` shows), scaled by `shaping_scale` (positive
    /// magnitude; 0 = off, the default).
    #[serde(default)]
    pub chase_penalty: f64,
    /// Round 40 ("The Goriya teacher"; the owner, Nov 26: "penalize attacking near projectiles if there's no enemies
    /// near the agent, and let the getting-hit penalty do the rest if there are nearby enemies"):
    /// `penalty-exposed-attack` per decision that attacks (SWORD, BEAMS, BOMB, BOOMERANG, ARROW: the shield down)
    /// with a harmful shot near for the attack's lockout, no monster near and, for a ranged attack, none aimed at
    /// (`zelda::exposed`), scaled by `shaping_scale` (positive magnitude; 0 = off, the default).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub exposed_attack_penalty: f64,
    /// Round 40 (Darknut40's switched-off proposal; the owner: "Just hitting a single darknut with a bomb is mostly a
    /// waste"): `reward-bomb-hit` (paid per monster the bomb hurts) is paid only when it hurts at least this many;
    /// fewer leave the bomb's cost (`penalty-bomb-used`) alone. Not where one bomb is right: a hit on a boss, the 10th
    /// damage-free kill's bomb, a `requires_bombs` room (`env::critic`). 0 = off, the default.
    #[serde(default)]
    pub bomb_catch_min: u8,
    /// Clump58 (round40.md §7e; the owner, Nov 28: "see what happens if you start adding rewards for fighting in the
    /// hot zone"): fighting Darknuts from the clump spot (`zelda::clump`). Off by default (absent from the JSON).
    #[serde(default, skip_serializing_if = "ClumpSpotConfig::is_off")]
    pub clump_spot: ClumpSpotConfig,
    /// 2.0.3.0 (docs/experiments/wall-fights.md; the owner, Nov 30: "train the bomb drop to kill more enemies instead
    /// of clearing the room then dropping the bomb"): `reward-wall-bomb-kill` per monster the bomb laid at the wall
    /// the route leaves the room through kills, as the look-ahead credits the step that lays it
    /// (`crate::rewards::add_wall_bomb_kill`), scaled by `shaping_scale`; a predicted kill that doesn't land is taken
    /// back with the bomb's other credit (`penalty-unlanded-credit`, the look-ahead's settlement, 2.0.3.0). 0 = off,
    /// the default (absent from the JSON).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub wall_bomb_kill: f64,
    /// 2.0.4.0 (W2; the owner, Dec 8: "link didn't sword through the 'bees' to avoid damage when bypassing him"):
    /// `reward-orbiter-hit` per Patra child (`$25`/`$26`) a SWORD or BEAMS step hits while the step's objective is
    /// no fight (a crossing: 9x16 passed with 4 bombs or more, 9x61's passes), for the first
    /// [`crate::critic::ORBITER_HITS_PAID`] such hits a room, beside the hit's own `reward-hit`; scaled by
    /// `shaping_scale`. 0 = off, the default (absent from the JSON).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub orbiter_hit: f64,
    /// 2.0.4.0 (KeyWaste, PPORun1's 7x1b N door: a key spent there is a key cheated at 6x79): `penalty-key-wasted`,
    /// this much per key the step spends on a locked door that is not the route's way out of the room (neither the
    /// objective's exit nor the route step's, `zelda::objectives::Objective::route_exit`), on the step the key goes
    /// (`crate::critic::GameplayCritic::critique_wasted_key`); outside the step's clamp, scaled by `shaping_scale`.
    /// A price, not a game.yaml `keep_out` veto: the door stays offered (AGENTS.md, "The full model is offered valid
    /// plays and must choose correctly"). 0 = off, the default (absent from the JSON).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub key_waste: f64,
    /// Multiplies every non-terminal reward and penalty (outcome fine-tuning, in [0, 1]); training's
    /// `--shaping-anneal` lowers it between rollouts.
    #[serde(default = "one")]
    pub shaping_scale: f64,
    /// `penalty-frames` per emulated frame (positive magnitude, unscaled by `shaping_scale`; 0 = off).
    #[serde(default)]
    pub frame_penalty: f64,
    /// How much of the success terminal rides on the health Link leaves with, in [0, 1]: success pays
    /// 20 × ((1 − w) + w × hp/max_hp) (better-play §1b; 0.5 is the long-standing formula).
    #[serde(default = "half")]
    pub exit_health_weight: f64,
    /// Hearts priced by what they are worth to the run (`env::heart_value`, round 25); all off by default.
    #[serde(default)]
    pub heart_value: HeartValueConfig,
    /// 2.0.4.0 (W6, "Keep the 16th-kill fairy"; C53, C57, C58): while the next kill is the 16th of the damage-free
    /// streak (`$627` at 15, the observation's `fairy_next`), a monster that never drops (a Keese, a Gel, a
    /// Like-Like, an Armos) is no target of a FIGHT while another could make the 16th (`zelda::objectives`); a kill
    /// that throws the fairy away (such a monster then, two kills in one step, or any kill while the 16th's drop is
    /// pending) pays no hit term (`env::critic`: `reward-hit`, the beam hit terms, `reward-bomb-hit`), and a shot
    /// lined up on such a monster is neither paid nor charged; taking a fairy pays `reward-gained-fairy` once, as a
    /// heart heal pays. Off by default (absent from the JSON).
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub keep_fairy: bool,
    /// The push block's side chosen by the whole trip (the lead, Dec 26, on RoomSearch's 9:0x10): the walk to the spot,
    /// the push, and the way on to the stairs or the shutter with the block where the push leaves it, not the nearest
    /// spot alone (`zelda::objectives::GameCompletion::set_push_trip`). Off by default (absent from the JSON).
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub push_trip: bool,
    /// 2.0.4.0 (W3, the cellar stall: `~/zelda/research/cellar-stall.md` §7): in an underworld cellar whose objective
    /// is the exit (the item taken, or a tunnel), the Keese neither make the room threatened for `penalty-aimless`
    /// (`zelda::aimless::AimlessState::of_cellar`) nor pay for a hit (`reward-hit`, the beam terms). Off by default
    /// (absent from the JSON).
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub cellar_keese: bool,
    /// 2.0.5.1 (the owner, Dec 15: "Lower the benefit down to .6 instead of .85 for a single sided hit [...] make it
    /// 2x a single hit of the appropriate kind"): a split swing that hits one side pays this × V
    /// (`reward-split-swing-hit`, inside the step's clamp), V the plain swing's pay for the step
    /// ([`crate::critic::SPLIT_ONE_SIDE`], docs/split-swing-design.md 2.5). Absent from the JSON at its default.
    #[serde(default = "split_one_side", skip_serializing_if = "is_split_one_side")]
    pub split_one_side: f64,
    /// A split swing that hits both sides pays this × V in all: `split_one_side` × V for its first side and the rest
    /// as `reward-split-swing-second`, outside the clamp ([`crate::critic::SPLIT_BOTH`]); at least `split_one_side`.
    /// Absent from the JSON at its default.
    #[serde(default = "split_both", skip_serializing_if = "is_split_both")]
    pub split_both: f64,
    /// What a swing is paid for a quarter of a hit of the sword in hand (one unit, `$10`, of health with the magic sword,
    /// a quarter of one with the wooden), with the sword, the wand or both ([`crate::swing_pay`],
    /// docs/wand-swing-study.md 5; 0.0625 proposed: a hit pays 0.25 with any sword): `reward-swing-damage`, in place of
    /// `reward-hit`, the beam's, the split's and the boss's hit terms for a swing. 0, the default, = off (absent from
    /// the JSON). The terms that would pay a swing's hit twice must be 0 with it ([`SpecialistConfig::validated`]).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub swing_damage: f64,
    /// What a burn of the book's fire on a monster the blade could have reached, from where Link stood as he fired,
    /// costs, in hits of the weapon Link would swing (4 units with the magic sword); any other burn costs nothing. 0: a
    /// burn pays its one unit wherever it lands. A task that names `swing_damage` must name it too (no default:
    /// docs/wand-swing-study.md 5.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub burn_in_reach: Option<f64>,
    /// `swing_damage`, and `decay_beyond_health` with it, only where Link holds the magic rod as the episode starts (a
    /// chain: as he enters the room), where he has sword, wand and split to choose from. Everywhere else the task pays as
    /// if it named neither, by the terms beside them, which may then be on (trial T6, Dec 26: with the wooden sword
    /// alone the pay by damage only cost hits). Needs `swing_damage`; absent from the JSON while off, the default.
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub swing_damage_with_rod: bool,
}

impl Default for RewardConfig {
    fn default() -> Self {
        RewardConfig {
            pbrs: true,
            block_reward: 1.0,
            block_own_decay: false,
            decay_beyond_health: false,
            nearby_items: false,
            quiet_enemy_penalty: 0.0,
            fixed_pickup_reward: false,
            item_targets: false,
            drops_first: false,
            left_drop_penalty: 0.0,
            weapon_bomb_miss: 0.0,
            heal_targets: false,
            boss_ate_bomb_penalty: 0.5,
            sword_blocked_penalty: SWORD_BLOCKED_PENALTY,
            beam_kill_reward: BEAM_KILL_REWARD,
            beam_timed_reward: BEAM_TIMED_REWARD,
            beam_unfired_penalty: BEAM_UNFIRED_PENALTY,
            beam_hit_reward: BEAM_HIT_REWARD,
            beam_distance_reward: BEAM_DISTANCE_REWARD,
            beam_first_frame: false,
            weapon_hits_only: false,
            overworld_walls: false,
            aimless_penalty: 0.0,
            chase_penalty: 0.0,
            exposed_attack_penalty: 0.0,
            bomb_catch_min: 0,
            clump_spot: ClumpSpotConfig::default(),
            wall_bomb_kill: 0.0,
            orbiter_hit: 0.0,
            key_waste: 0.0,
            shaping_scale: 1.0,
            frame_penalty: 0.0,
            exit_health_weight: 0.5,
            heart_value: HeartValueConfig::default(),
            keep_fairy: false,
            push_trip: false,
            cellar_keese: false,
            split_one_side: SPLIT_ONE_SIDE,
            split_both: SPLIT_BOTH,
            swing_damage: 0.0,
            burn_in_reach: None,
            swing_damage_with_rod: false,
        }
    }
}

/// `reward.clump_spot:` (Clump58, round40.md §7e) two terms that pay fighting Darknuts from the clump spot
/// (`zelda::clump`: Link's corner in X 120-128, Y 117-141, round (127.5, 127.5) where he and his mirror, the monsters'
/// two chase targets, meet; measured where they bunch in every fight room), on a step whose objective is FIGHT with a
/// Darknut in the room (`zelda::clump::darknut_fight`) as it begins, scaled by `shaping_scale`; both 0 (the default)
/// = off.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClumpSpotConfig {
    /// `reward-clump-spot` / `penalty-clump-spot`: `pull` × the fall of `zelda::clump::squares_out` (16-pixel squares
    /// outside the spot) over the step: a potential's difference, so a visit nets at most `pull` × the squares Link
    /// came in from, and walking out and back nets nothing. Not on a step that enters a room, loses health (the
    /// knockback is not his walk) or ends the fight (its last kill).
    #[serde(default)]
    pub pull: f64,
    /// `reward-clump-kill`: `kill` per Darknut's worth of health the step's hits take when it begins in the spot,
    /// each hit its share (`zelda::clump::darknut_damage`: its damage over the Darknut's full health, red 4, blue 8
    /// wooden-sword hits; the look-ahead's credited hits, a bomb's on the step that laid it), so a Darknut killed from
    /// the spot pays `kill` whatever the weapon.
    #[serde(default)]
    pub kill: f64,
}

impl ClumpSpotConfig {
    pub fn is_off(&self) -> bool {
        self.pull == 0.0 && self.kill == 0.0
    }
}

/// `reward.heart_value:` the reward's health terms priced by `triforce/heart_value.json` (V(step, hearts), the
/// chance to reach the next triforce alive) or by the hearts left. Every term is off by default (today's reward
/// exactly); the two table terms need the table to match the route.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeartValueConfig {
    /// The success terminal's health part is V(next step, hearts out) / V(next step, max hearts) instead of
    /// hp / max_hp (still weighted by `exit_health_weight`).
    #[serde(default, deserialize_with = "de_bool")]
    pub exit: bool,
    /// Every change of hearts in a room pays `potential` × (V(step, after) − V(step, before))
    /// (`reward-heart-value` / `penalty-heart-value`), beside today's hit penalty and pickup reward; and (2.0.4.0) a
    /// failure ending other than a death pays the killing blow's term from the hearts Link ends with
    /// (`penalty-heart-value-quit`, `crate::rewards::score_step`); 0 = off.
    #[serde(default)]
    pub potential: f64,
    /// A hit's `penalty-lost-health` is multiplied by 1 + `low_health` × (1 − hearts after / max hearts) (the
    /// extra is `penalty-heart-value`); 0 = off.
    #[serde(default)]
    pub low_health: f64,
    /// The `potential` term of the step Link dies on, and the quit term of a failure ending, is at most `cap` in size
    /// (2.0.4.0: the d3first tasks' 1, a death or giving up near 2.0.3.0's price); a hit Link lives through and a
    /// pickup keep their full price, so a hit and the heals that undo it net to zero. 0 = no cap (and not written, so
    /// a config without one serializes as before).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cap: f64,
    /// A hit Link lives through costs at least `min_per_heart` a heart in the `potential` term, in each half-heart
    /// cell of its fall (`crate::heart_value::WayCurve::floored_fall`; TrapPrice, Dec 11: the refit table made a hit
    /// at high hearts nearly free, 57 × ΔV from 0 to 0.1 a heart at the top of 9:0x30 and 9:0x04, and the 2.0.4
    /// Wizzrobe teacher took 4-7 times 2.0.3.0's blade-trap hits there; 2.0.5.0's priced tasks state 0.6,
    /// `specialists/d3first/_heart_price.yaml`): where the potential charges a cell's hearts less, the step pays the
    /// shortfall on top, never paid back, so a hit and the heals back net at most 0
    /// (`crate::rewards::add_heart_value`). The killing blow (`cap`) and `penalty-heart-value-quit` are untouched.
    /// Needs `potential`; 0 = off (and not written, so a config without one serializes as before).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub min_per_heart: f64,
}

impl HeartValueConfig {
    /// A term that reads the table is on.
    pub fn uses_table(&self) -> bool {
        self.exit || self.potential != 0.0
    }
}

/// `obs:` block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObsConfig {
    #[serde(default = "yes", deserialize_with = "de_bool")]
    pub objective: bool,
    /// Fill the `target` observation block: the walk to the nearest PBRS wavefront target (exit or item).
    #[serde(default, deserialize_with = "de_bool")]
    pub target: bool,
    /// What the entity positions show for an object of a type that is in the room while nothing of it is drawn
    /// (`zelda::object_rules::HIDDEN_POSITION_TYPES`: a Red Wizzrobe between appearances, Ganon while invisible, round
    /// 26; schema 12, 2.0.3.0: a Leever under ground, the Zora before its mound). Default `last_seen` since 2.0.2.0 (the
    /// owner's rule: never a hidden value).
    #[serde(default)]
    pub hidden_positions: HiddenPositions,
    /// Fill the `entity_threat` observation block (schema 8, round 40: range-aware contact, the shooter's threat lane,
    /// the bomb carrier; `env::observation::threat_block`). Default off: zeros, as today's networks were trained.
    #[serde(default, deserialize_with = "de_bool")]
    pub threat: bool,
    /// Fill the `chase` and `entity_chase` observation blocks (schema 9, round 40: where the monsters are sent, what a
    /// grid-point walker may do at its next grid point; `env::observation::chase_blocks`). Default off: zeros, as
    /// today's networks were trained.
    #[serde(default, deserialize_with = "de_bool")]
    pub chase: bool,
    /// Ganon while invisible shows nothing of his RAM position or heading (GanonScout, Dec 8, the MASK arm;
    /// docs/experiments/backlog.md "Ganon's hidden position and heading reach the network", items 1 and 2, and the
    /// executor's `enemy-near`): the fight's targets are where the watch's memory of him has him
    /// (`zelda::objectives::mask_hidden_ganon`), his row shows no facing, RAM velocity or touch forecast (as every
    /// other hidden-position type's, `zelda::object_rules::hides_heading`), and a MOVE or WAIT does not end
    /// `enemy-near` for him. The reward's shaping keeps his true position (look-ahead in training only). Default off:
    /// as 2.0.3.0, and not written then (every task without the switch reads as before it existed).
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "std::ops::Not::not")]
    pub ganon_masked: bool,
}

impl Default for ObsConfig {
    fn default() -> Self {
        ObsConfig {
            objective: true,
            target: false,
            hidden_positions: HiddenPositions::LastSeen,
            threat: false,
            chase: false,
            ganon_masked: false,
        }
    }
}

/// `obs.hidden_positions`: `ram` the position RAM holds (more than a player sees), `last_seen` where it was at its
/// last visible observation in the room (what a player remembers; nowhere before its first), `zero` none (that it
/// exists and its phase only). Velocities are 0 while it is hidden and on its first visible observation after
/// (`last_seen`, `zero`). Schema 12: in every mode such an object, Ganon aside, shows no facing, no RAM velocity and no
/// touch forecast while it is not drawn (`env::observation`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HiddenPositions {
    Ram,
    #[default]
    LastSeen,
    Zero,
}

/// `curriculum:` block: the backward curriculum over `trajectories/<name>` (off unless enabled).  `untracked`
/// (round 40): globs of the seed states that train without a track (never explored, or no track found); every other
/// seed state must have one, or `triforce train` refuses (`triforce.inputs.check_curriculum`): a missing track is
/// an error, a declared one is the recipe.  A training's curriculum draws only the tracks of the task's seed states
/// that `untracked` does not declare (2.0.3.0, [`crate::curriculum::Curriculum::of_seeds`]).
///
/// Two switches, off unless a task sets them (2.0.4.0, T4; `env::curriculum`'s module notes): `stuck: {episodes,
/// success}` retires a track whose point has not moved over `episodes` starts of its stage at a success share under
/// `success` (its door then trains from its seed states); `phase_starts: SHARE` draws that share of the resets from
/// the folder's phase tracks of the task's seed states (`scripts/phase_starts.py`: the state at a room's clear),
/// `untracked` ones too. Neither is written out while off, so a task without them reads as it did.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurriculumConfig {
    #[serde(default, deserialize_with = "de_bool")]
    pub enabled: bool,
    #[serde(default)]
    pub trajectories: Option<String>,
    #[serde(default = "half")]
    pub fraction: f64,
    #[serde(default = "default_threshold")]
    pub threshold: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub untracked: Vec<String>,
    /// Globs of the tracks (`*7_1bw_*`) whose starts keep the bag of bombs their track held, where every other
    /// backward track's start draws an arrival's ([`crate::start_states::arrival_bag`]): the task states why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keep_bag: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stuck: Option<StuckRule>,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub phase_starts: f64,
    /// The kinds of phase track `phase_starts` draws ([`crate::curriculum::PHASE_KINDS`]); empty, the default: every
    /// kind the folder holds for the task's doors, alike.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub phase_kinds: Vec<String>,
}

fn default_threshold() -> f64 {
    0.6
}

fn is_zero_f64(value: &f64) -> bool {
    *value == 0.0
}

impl Default for CurriculumConfig {
    fn default() -> Self {
        CurriculumConfig {
            enabled: false,
            trajectories: None,
            fraction: 0.5,
            threshold: 0.6,
            untracked: Vec::new(),
            keep_bag: Vec::new(),
            stuck: None,
            phase_starts: 0.0,
            phase_kinds: Vec::new(),
        }
    }
}

/// `items: {bombs: ...}`: when the specialist may place bombs (the owner, Nov 11).  Every mode but `never` also allows
/// the 10th damage-free kill's bomb (`$50` = 9: a bomb kill then arms a forced bomb drop), whatever the room and the
/// reserve: that bomb pays itself back; the one exception is a route's `bomb_rules: {tenth_off}` rooms (the owner,
/// Nov 28: 9:0x62 on `d3first`, [`ItemsConfig::tenth`]).  In every mode a granted bomb (`zelda::cheats`) only opens
/// the wall ([`ItemsConfig::bomb_targets`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BombUse {
    /// Never (state building and exploration, where the bomb count must stay what the route carries).
    Never,
    /// Only for the 10th kill.
    #[default]
    Tenth,
    /// In the family's game.yaml `requires_bombs` rooms (the 0x2c rock wall, D3's bomb wall), and the 10th kill.
    Required,
    /// Wherever there is something to bomb while Link holds more than the route's bomb reserve (routes.yaml
    /// `bomb_reserve`), and the 10th kill.  In a `requires_bombs` room also at or below the reserve: where the
    /// room's bomb is for a wall, only at the wall the objective leaves through (round 26: the reserve means the same
    /// inside a bomb-wall room as outside, [`ItemsConfig::bomb_targets`]; a fight the reserve is kept for has a
    /// route step with a lower one: 0 for Manhandla and for 3:0x5b's last pass); in Dodongo's room (no wall)
    /// anywhere.
    Free,
}

impl BombUse {
    /// Whether BOMB may be placed in `state` (the game's own rules aside: bombs held, a free slot, something to
    /// bomb), with `reserve` bombs to keep; `tenth`: the 10th damage-free kill's bomb is offered here
    /// (`zelda::objectives::GameCompletion::tenth_bomb`); `weapon_left`: a room's bomb budget is not spent
    /// ([`ItemsConfig::weapon_left`]; a `free` family's weapon bomb only then).
    pub fn allows(self, map: &zelda::GameMap, state: &zelda::GameView, reserve: u8, tenth: bool, weapon_left: bool) -> bool {
        let required = || map.requires_bombs(state.full_location());
        match self {
            BombUse::Never => false,
            _ if tenth && state.next_kill_arms_drop() => true,
            BombUse::Tenth => false,
            BombUse::Required => required(),
            BombUse::Free => required() || (weapon_left && state.bombs() > i32::from(reserve)),
        }
    }

    /// The mode a routes.yaml step's `bombs:` names (`zelda::game_map::STEP_BOMBS`, checked by the route's loader).
    pub fn named(name: &str) -> Option<BombUse> {
        Some(match name {
            "never" => BombUse::Never,
            "tenth" => BombUse::Tenth,
            "required" => BombUse::Required,
            "free" => BombUse::Free,
            _ => return None,
        })
    }

    /// The mode where the route's bomb rules take BOMB as a weapon off (round 37,
    /// `zelda::objectives::GameCompletion::weapon_bombs_off`): `free` becomes `required` (the bomb that opens the
    /// route's wall, and the 10th kill's); the others place no weapon bomb but the 10th kill's already.
    pub fn without_weapon(self) -> BombUse {
        match self {
            BombUse::Free => BombUse::Required,
            mode => mode,
        }
    }
}

/// The rules a replay's MASKS names (round 40; META `tables.mask_reasons`): BOMB's mode (`never`, `tenth`,
/// `required`, `reserve`), a family's `items` switch, ARROW's `rupee-reserve`, a step's `sword-off`, and the rules
/// that keep a kind to some directions: `bomb-targets` (BOMB only toward the wall it opens), `facings` (ARROW,
/// CANDLE by the route), `doorways` (MOVE kept out of a doorway), `bomb-catch` (BOMB only where it would hurt
/// `items.bomb_catch` monsters; Darknut40's switched-off proposal); `tenth-off` (the owner, Nov 28: BOMB on a kill
/// streak of 9 in a route's `bomb_rules: {tenth_off}` room, where the 10th kill's bomb is not offered). 2.0.2.0:
/// `bomb-cap` (a room's bomb budget spent, `bomb_rules: {bomb_budgets}`), `arrows-off` (a step's `arrows: false`),
/// and `on-demand`, which blocks nothing: BOMB or ARROW offered with none of its item, CANDLE with the blue candle's
/// flame of the room used (the cheated blue candle, a route's `cheats: {blue_candle: true}`), the unit written in
/// when it is chosen (`zelda::cheats`). 2.0.4.0: `efficacy` (BOMB or BOOMERANG where it would hurt nothing,
/// [`ItemsConfig::efficacy_rules`]).
pub const MASK_REASONS: [&str; 16] = [
    "never", "tenth", "required", "reserve", "items", "rupee-reserve", "sword-off", "bomb-targets", "facings",
    "doorways", "bomb-catch", "tenth-off", "bomb-cap", "arrows-off", "on-demand", "efficacy",
];

/// The route's direction rules in force, added to `rules` ([`ItemsConfig::mask_rules`]): BOMB kept to the bomb
/// targets (and `bomb-cap` beside it where the room's bomb budget is what keeps it there,
/// [`ItemsConfig::bomb_cap_spent`]), ARROW and CANDLE to the route's facings, MOVE out of the `doorways` (direction
/// bits) it keeps out of; and what is offered on demand (`on-demand`, blocking nothing).
pub fn route_mask_rules(
    rules: &mut Vec<(ActionKind, &'static str)>,
    bomb_targets: bool,
    bomb_cap: bool,
    arrow_facings: bool,
    candle_facings: bool,
    doorways: u8,
    on_demand: zelda::cheats::OnDemand,
) {
    for (on, kind, why) in [
        (bomb_targets, ActionKind::Bomb, "bomb-targets"),
        (bomb_targets && bomb_cap, ActionKind::Bomb, "bomb-cap"),
        (arrow_facings, ActionKind::Arrow, "facings"),
        (candle_facings, ActionKind::Candle, "facings"),
        (doorways != 0, ActionKind::Move, "doorways"),
        (on_demand.bomb, ActionKind::Bomb, "on-demand"),
        (on_demand.arrow, ActionKind::Arrow, "on-demand"),
        (on_demand.candle, ActionKind::Candle, "on-demand"),
    ] {
        if on {
            rules.push((kind, why));
        }
    }
}

/// `items:` block: inventory items the specialist may use (false = masked out even when Link has it; bombs:
/// [`BombUse`]). `recorder`, `food` and `candle` (round 24) are off unless a family turns them on: no family before
/// Dungeon 5 uses them, and a model that never had them unmasked never learned what they do. `arrows` too (round 26,
/// the lead's answer 1: every shot costs a rupee the route needs for Gohma's and Ganon's arrows; the families that
/// need arrows turn it on), and where on, ARROW waits while Link's purse ([`zelda::GameView::purse`]: what he holds
/// once the count settles) is no more than the route's `rupee_reserve` (the game itself refuses at an `InvRupees` of
/// 0, asm:Arrow_Wield: `GameView::available_actions`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemsConfig {
    #[serde(default)]
    pub bombs: BombUse,
    #[serde(default = "yes", deserialize_with = "de_bool")]
    pub boomerang: bool,
    #[serde(default, deserialize_with = "de_bool")]
    pub arrows: bool,
    #[serde(default, deserialize_with = "de_bool")]
    pub recorder: bool,
    #[serde(default, deserialize_with = "de_bool")]
    pub food: bool,
    #[serde(default, deserialize_with = "de_bool")]
    pub candle: bool,
    /// SWORD's and BEAMS' split swing (action schema 5, docs/split-swing-design.md; `zelda::split`): offered where it
    /// works when on ([`zelda::Session::set_split_swings`]). Off by default, and not written then: a family without
    /// it masks as before the schema.
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub split_swing: bool,
    /// The wand's forms of the same two (action schema 6, docs/wand-action.md; `zelda::wand::allow_forms`), offered where
    /// they work once Link holds the wand, and the wand's two observation keys (schema 15, `crate::wand_obs`). A 100%
    /// task's; off by default, and not written then: any%'s masks, observation and files know nothing of it.
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub wand: bool,
    /// Round 40 (Darknut40's switched-off proposal; the owner: "you always want to hit 2+ darknuts with one bomb"):
    /// a weapon BOMB of a `free` family is offered only facing where a bomb laid now would hurt this many monsters
    /// or more (`zelda::darknut_rules::bomb_catch`); 0 (the default): no such limit. [`ItemsConfig::bomb_catch_in`]
    /// lifts it wherever one bomb is right.
    #[serde(default)]
    pub bomb_catch: u8,
    /// 2.0.4.0's efficacy mask (O4, [`ItemsConfig::efficacy_rules`]): BOMB and BOOMERANG only where they hurt or
    /// stun a live monster (or, the boomerang, fetch a drop; BOMB also for the room's own needs). On by default, and
    /// not written then; `efficacy: false` is the task switch that leaves both to the other rules (the record of a
    /// test made before the mask, a 100% run's choice).
    #[serde(default = "yes", deserialize_with = "de_bool", skip_serializing_if = "is_yes")]
    pub efficacy: bool,
    /// The 10th damage-free kill's bomb is offered (every mode but `never`); false only on a route step in a
    /// `bomb_rules: {tenth_off}` room ([`ItemsConfig::on_step`]; the owner, Nov 28: 9:0x62 on `d3first`). Route data,
    /// never a family's: not read from or written to its YAML.
    #[serde(skip, default = "yes")]
    pub tenth: bool,
    /// A room's bomb budget (routes.yaml `bomb_rules: {bomb_budgets}`, 2.0.2.0) is not spent: a `free` family's
    /// weapon bomb is offered (false once the room's cap of weapon bombs is laid, [`ItemsConfig::in_room`]). Route
    /// data, never a family's.
    #[serde(skip, default = "yes")]
    pub weapon_left: bool,
    /// What is offered on demand in Link's room (`zelda::cheats::OnDemand`, [`ItemsConfig::in_room`]): ARROW past
    /// the rupee reserve, BOMB kept to the wall in a room whose bomb opens something, CANDLE again at the route's
    /// tree once the blue candle's flame is used. Route data, never a family's.
    #[serde(skip)]
    pub on_demand: zelda::cheats::OnDemand,
}

impl Default for ItemsConfig {
    fn default() -> Self {
        ItemsConfig {
            bombs: BombUse::default(),
            boomerang: true,
            arrows: false,
            recorder: false,
            food: false,
            candle: false,
            split_swing: false,
            wand: false,
            bomb_catch: 0,
            efficacy: true,
            tenth: true,
            weapon_left: true,
            on_demand: zelda::cheats::OnDemand::NONE,
        }
    }
}

impl ItemsConfig {
    /// These switches on a route step with its own bomb mode (routes.yaml `bombs:`, round 28,
    /// `zelda::objectives::GameCompletion::step_bombs`; None: the family's): 8:0x6e, which boss-manhandla (`free`)
    /// crosses to its bomb wall by the mask of `required`. `weapon`: BOMB may be a weapon here (false where the
    /// route's bomb rules take it off, round 37: the mode is [`BombUse::without_weapon`]); `tenth`: the 10th kill's
    /// bomb is offered here (false in a `tenth_off` room, `zelda::objectives::GameCompletion::tenth_bomb`).
    pub fn on_step(&self, bombs: Option<&str>, weapon: bool, tenth: bool) -> ItemsConfig {
        let mode = bombs.and_then(BombUse::named).unwrap_or(self.bombs);
        ItemsConfig { bombs: if weapon { mode } else { mode.without_weapon() }, tenth, ..self.clone() }
    }

    /// These switches in Link's room: `weapon_left`, a room's bomb budget not yet spent (true where there is none);
    /// `on_demand`, what the cheat ledger offers on demand (`zelda::cheats::CheatLedger::on_demand`).
    pub fn in_room(self, weapon_left: bool, on_demand: zelda::cheats::OnDemand) -> ItemsConfig {
        ItemsConfig { weapon_left, on_demand, ..self }
    }

    /// The family's switches as the route plays them in `state` (Link's room), with the bomb reserve in force there:
    /// the step's own bomb mode ([`ItemsConfig::on_step`]) and the route's bomb rules (BOMB as a weapon off, the 10th
    /// kill's bomb); a room's bomb budget (2.0.2.0, `zelda::objectives::GameCompletion::bomb_budget`: its floor the
    /// reserve, the weapon bombs left, and the mode `free` unless the family's is `never`; a step's own `bombs:`
    /// wins over the budget's `free`); what the cheat ledger offers on demand (`wall_next`: the objective's target is
    /// the wall the route leaves through, `crate::objective::wall_is_next`; the cheated blue candle where the route's
    /// switch and its tree want it, `zelda::objectives::GameCompletion::candle_cheat`, for a family that plays the
    /// candle). Off the route (no `completion`): the family's, reserve 0.
    pub fn for_room(
        &self,
        map: &zelda::GameMap,
        completion: Option<&zelda::objectives::GameCompletion>,
        cheats: &zelda::cheats::CheatLedger,
        state: &zelda::GameView,
        wall_next: bool,
    ) -> (ItemsConfig, u8) {
        let Some(gc) = completion else { return (self.clone(), 0) };
        let budget = gc.bomb_budget(state);
        let reserve = budget.map_or_else(|| gc.bomb_reserve(), |(b, _)| b.floor);
        let mode = gc.step_bombs(state).or_else(|| budget.filter(|_| self.bombs != BombUse::Never).map(|_| "free"));
        let items = self.on_step(mode, !gc.weapon_bombs_off(state), gc.tenth_bomb(state));
        let left = budget.is_none_or(|(b, spent)| spent < b.cap);
        let burn = self.candle && gc.candle_cheat(state);
        (items.in_room(left, cheats.on_demand(map, state, wall_next, burn)), reserve)
    }

    /// The next kill is the 10th damage-free one (`$50` = 9: a bomb kill arms a forced drop) and its bomb is offered
    /// here ([`ItemsConfig::tenth`]).
    fn tenth_kill(&self, state: &zelda::GameView) -> bool {
        self.tenth && state.next_kill_arms_drop()
    }

    /// The `bomb_catch` limit in force in `state` (0: none): only for a `free` family's weapon bomb. Lifted where one
    /// bomb is right: while BOMB is kept to bomb targets (`targets`: a wall, a granted bomb), in a `requires_bombs`
    /// room (the walls, Dodongo's room), while a boss lives in the room (Manhandla, Gleeok, Digdogger, Aquamentus:
    /// their bombs are the route's, one at a time), and on the 10th damage-free kill where its bomb is offered (that
    /// bomb arms a forced drop).
    pub fn bomb_catch_in(&self, map: &zelda::GameMap, state: &zelda::GameView, targets: bool) -> u8 {
        let single = targets
            || map.requires_bombs(state.full_location())
            || self.tenth_kill(state)
            || state.active_enemies().any(|e| zelda::enums::enemy::is_boss(e.id));
        if self.bombs == BombUse::Free && !single { self.bomb_catch } else { 0 }
    }

    /// Action kinds masked out in `state` with `bomb_reserve` bombs and `rupee_reserve` rupees to keep (routes.yaml),
    /// in kind order.
    pub fn disabled_kinds(
        &self,
        map: &zelda::GameMap,
        state: &zelda::GameView,
        bomb_reserve: u8,
        rupee_reserve: u8,
    ) -> Vec<ActionKind> {
        let arrows = self.arrows && (state.purse() > i32::from(rupee_reserve) || self.on_demand.arrow);
        self.kinds_off(self.bombs.allows(map, state, bomb_reserve, self.tenth, self.weapon_left), arrows)
    }

    /// Why [`ItemsConfig::disabled_kinds`] masks each kind it masks (round 40, a replay's MASKS): BOMB by its mode
    /// (`never`, `tenth`, `required`: not a room that requires bombs, `reserve`: no more than the route's reserve;
    /// `tenth-off` instead on a kill streak of 9 where the 10th kill's bomb is not offered; `bomb-cap` above the
    /// reserve where a room's bomb budget is spent), ARROW by `rupee-reserve` when on, every other kind (and ARROW
    /// off) by the family's `items` switch; then BOMB and BOOMERANG by `efficacy` where nothing else masks them
    /// ([`ItemsConfig::efficacy_rules`], `fenced` the clocks the mask fences).
    pub fn mask_rules(
        &self,
        map: &zelda::GameMap,
        state: &zelda::GameView,
        bomb_reserve: u8,
        rupee_reserve: u8,
        fenced: &[(i32, i32)],
    ) -> Vec<(ActionKind, &'static str)> {
        let mut rules: Vec<(ActionKind, &'static str)> = self
            .disabled_kinds(map, state, bomb_reserve, rupee_reserve)
            .into_iter()
            .map(|kind| {
                let why = match kind {
                    ActionKind::Bomb if !self.tenth && state.next_kill_arms_drop() && self.bombs != BombUse::Never => {
                        "tenth-off"
                    }
                    ActionKind::Bomb => match self.bombs {
                        BombUse::Never => "never",
                        BombUse::Tenth => "tenth",
                        BombUse::Required => "required",
                        BombUse::Free if self.bomb_cap_spent(state, bomb_reserve, 0) => "bomb-cap",
                        BombUse::Free => "reserve",
                    },
                    ActionKind::Arrow if self.arrows => "rupee-reserve",
                    _ => "items",
                };
                (kind, why)
            })
            .collect();
        let efficacy = self.efficacy_rules(map, state, &rules, fenced);
        rules.extend(efficacy);
        rules
    }

    /// The efficacy mask (2.0.4.0, O4; `zelda::efficacy`): BOMB where a bomb would hurt no live monster and the room
    /// needs none otherwise (`zelda::efficacy::bomb_offered`: its shut wall, a `bomb_weapon` boss, a bomb offered on
    /// demand), BOOMERANG where it would hurt or stun no live monster and fetch no drop but a fenced clock (`fenced`,
    /// the clocks `zelda::actions::fence_clocks` keeps it off; `zelda::efficacy::boomerang_useful`); each only where
    /// `rules` (the other rules) leave it on and Link holds the item (or it is offered on demand): where the game
    /// refuses it, the mask names no rule. Masking the kind masks its item-screen trip. Nothing with the switch off
    /// ([`ItemsConfig::efficacy`]).
    pub fn efficacy_rules(
        &self,
        map: &zelda::GameMap,
        state: &zelda::GameView,
        rules: &[(ActionKind, &'static str)],
        fenced: &[(i32, i32)],
    ) -> Vec<(ActionKind, &'static str)> {
        let mut out = Vec::new();
        if !self.efficacy {
            return out;
        }
        let held = state.available_actions();
        let on = |kind: ActionKind| {
            (held[kind.index()] || self.on_demand.offers(kind)) && !rules.iter().any(|&(k, _)| k == kind)
        };
        if on(ActionKind::Bomb) && !zelda::efficacy::bomb_offered(map, state, self.on_demand.bomb) {
            out.push((ActionKind::Bomb, "efficacy"));
        }
        if on(ActionKind::Boomerang) && !zelda::efficacy::boomerang_useful(state, fenced) {
            out.push((ActionKind::Boomerang, "efficacy"));
        }
        out
    }

    /// A room's bomb budget is spent where it alone keeps a weapon bomb from Link (2.0.2.0, `bomb_rules:
    /// {bomb_budgets}`): a `free` family, no weapon bomb left this visit, and more bombs of his own (`granted` aside)
    /// than the reserve. Outside a `requires_bombs` room the mask says it for the blocked BOMB
    /// ([`ItemsConfig::mask_rules`]); inside one BOMB is kept to the bomb targets and the mask says it beside them
    /// ([`route_mask_rules`]).
    pub fn bomb_cap_spent(&self, state: &zelda::GameView, reserve: u8, granted: i32) -> bool {
        self.bombs == BombUse::Free && !self.weapon_left && state.bombs() - granted > i32::from(reserve)
    }

    /// What BOMB is kept to in `state`: only bombs landing in reach of what the objective leaves through
    /// (`zelda::objectives::route_bomb_targets`: the intact route bomb wall, 0x2c's and 0x67's rock walls; none
    /// while it fights first) and not yet reached by a live bomb of Link's (round 23,
    /// `zelda::bombs::BombTarget::awaits_bomb`, applied by the session's mask).  None: no limit.  In a
    /// `requires_bombs` room, in every mode but `never`:
    /// - while a granted bomb is outstanding (`granted`, the cheat ledger's `CheatLedger::granted`) or one is offered
    ///   on demand ([`ItemsConfig::on_demand`], 2.0.2.0), and the room's bomb is for something it opens
    ///   (`zelda::cheats::bomb_opens`: not Dodongo's or Manhandla's room, where the bomb is the weapon): a cheated
    ///   bomb opens the wall and does nothing else (round 26), on the 10th kill too;
    /// - where the mode is `required` (round 22, 4:0x21's bomb waste), and where it is `free` in a room whose bomb is
    ///   for something it opens while Link holds no more bombs of his own than the route's `reserve` (round 26: the
    ///   reserve means the same inside a bomb-wall room as outside, its wall open or shut) or the room's bomb budget
    ///   is spent; neither when the next kill arms a forced drop where its bomb is offered (any bomb kill pays itself
    ///   back).
    pub fn bomb_targets(
        &self,
        map: &zelda::GameMap,
        state: &zelda::GameView,
        objective: Option<&zelda::objectives::Objective>,
        reserve: u8,
        granted: i32,
    ) -> Option<Vec<zelda::bombs::BombTarget>> {
        let room = state.full_location();
        if self.bombs == BombUse::Never || !map.requires_bombs(room) {
            return None;
        }
        let opens = zelda::cheats::bomb_opens(map, room);
        let grant = (granted > 0 || self.on_demand.bomb) && opens;
        let kept = match self.bombs {
            BombUse::Required => true,
            BombUse::Free => opens && (state.bombs() - granted <= i32::from(reserve) || !self.weapon_left),
            BombUse::Tenth | BombUse::Never => false,
        };
        let limited = grant || (kept && !self.tenth_kill(state));
        limited.then(|| objective.map_or_else(Vec::new, |o| zelda::objectives::route_bomb_targets(map, state, o)))
    }

    /// Action kinds masked out whatever the state (`bombs: never`, `boomerang: false`, `arrows: false`, and
    /// `recorder`, `food`, `candle` unless on).
    pub fn fixed_disabled_kinds(&self) -> Vec<ActionKind> {
        self.kinds_off(self.bombs != BombUse::Never, self.arrows)
    }

    fn kinds_off(&self, bombs: bool, arrows: bool) -> Vec<ActionKind> {
        [
            (bombs, ActionKind::Bomb),
            (self.boomerang, ActionKind::Boomerang),
            (arrows, ActionKind::Arrow),
            (self.recorder, ActionKind::Recorder),
            (self.food, ActionKind::Food),
            (self.candle, ActionKind::Candle),
        ]
        .into_iter()
        .filter(|(enabled, _)| !enabled)
        .map(|(_, kind)| kind)
        .collect()
    }
}

/// Reset-time RAM randomization (`RamRandomization`): hp bounds are fractions of max hp (or 'max'); bombs/keys
/// inclusive ranges; `full_hp`/`chain_hp`/`chain_bombs` shares of resets (see
/// `start_states::ram_randomization_values`);
/// `bombs_share` the share of resets that draw `bombs` (the rest keep the start state's own count, what the route
/// carries there: none in Dungeon 2; round 19); `help_count: [lo, hi]` a damage-free kill streak (`$50`, 0-9, and
/// `$627` with it, no forced drop armed), so the 10th kill (a bomb kill arms a forced bomb drop) comes up in training;
/// `drop_state: real` (round 43) the forced-drop counters as real play holds them at a door, and the drop cycle.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RamRandomization {
    #[serde(default)]
    pub hp: Option<(HpBound, HpBound)>,
    #[serde(default)]
    pub full_hp: Option<f64>,
    /// Share of seed resets whose hearts are those of one arrival of the fitted table at the start's door
    /// ([`GameData::arrivals`], `triforce/chain_hp[.<ns>].json`; a table of the old format: at its room).
    #[serde(default)]
    pub chain_hp: Option<f64>,
    /// Share of seed resets whose bombs are those of one arrival of the fitted table at the start's door (2.0.3.0,
    /// the owner, Dec 3: "the hearts and bombs draws are refitted from 2.0.2.0's whole games by default"). A reset
    /// that draws both takes both from the same arrival (`start_states::ram_randomization_values`). Needs a table
    /// that holds bombs (`python -m triforce.chain_hp --model`): one of the old format is refused
    /// ([`GameData::check_chain_hp`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_bombs: Option<f64>,
    #[serde(default)]
    pub bombs: Option<(i64, i64)>,
    /// The `bombs` range reaches the bag Link holds at the start (`InvMaxBombs`: 8, and 12 and 16 past a 100% run's two
    /// upgrades) in place of its own upper end (the lead, Dec 26).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bombs_to_bag: bool,
    #[serde(default)]
    pub bombs_share: Option<f64>,
    #[serde(default)]
    pub keys: Option<(i64, i64)>,
    #[serde(default)]
    pub help_count: Option<(i64, i64)>,
    /// `drop_state: real` (round 43, the owner, Nov 25: every room but 3:0x5b from S randomized, "closer to real values
    /// than uniform"): at a seed reset the forced-drop counters (`$627` WorldKillCount, `$50` HelpDropCount, `$51`
    /// IsHelpDropBomb) are a triple real play held at a room entry of the start's kind of door
    /// (`start_states::drop_state_values`, `triforce/drop_state.json`) in place of the `help_count` draw, and the drop
    /// cycle (`$52A` WorldKillCycle) is drawn 0-9; after every other draw. An entry listed in `room_kill_cycle`
    /// (3:0x5b from S) keeps its own cycle and the `help_count` streak, drawn exactly as without this key; a curriculum
    /// start keeps the counters and the cycle its track's state holds (mid-room: they are part of its play so far).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_state: Option<String>,
    /// `room_kills: {'(5, 0x05)': [1, 5]}` (round 24): a staged start, training only (`EnvOptions::staged_kills`):
    /// the room's kills banked before its entry (`LevelKillCounts`, asm:RoomHistory_ModifyObjCountUW), so the game
    /// itself makes that many fewer monsters (the Olive Garden's 6 Blue Darknuts, beyond the explorer and a new
    /// model). Drawn per reset from a pre-entry start into that dungeon room; evaluation, chains, exploration and
    /// state builds never stage. A key with a side (round 40, [`parse_room_key`]: '(3, 0x5b, W)') stages only the
    /// starts entering the room from it. `room_kills: null` in a file that extends another takes every entry of the
    /// files before it away (2.0.3.0: `specialists/d3first/_generation.yaml` turns the families' staged kills off).
    #[serde(default, deserialize_with = "de_null_default")]
    pub room_kills: std::collections::BTreeMap<String, (i64, i64)>,
    /// Share of resets that draw `room_kills` (the rest keep the full room); absent = every reset.
    #[serde(default)]
    pub room_kills_share: Option<f64>,
    /// `room_kills_need_evidence: true` (2.0.3.0; the owner, Dec 3: "staged kills are off by default, kept only where
    /// a from-scratch teacher can't learn the room otherwise, with the evidence written down"): every `room_kills`
    /// entry needs a `room_kills_evidence` entry of the same key, or the task is refused. The generation's switch
    /// (`specialists/d3first/_generation.yaml`); the families' own files, which older routes share, are not held to it.
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "std::ops::Not::not")]
    pub room_kills_need_evidence: bool,
    /// `room_kills_evidence: {'(7, 0x49)': 'gen3-goriya/s1 ...'}`: per `room_kills` key, the run or queue job that
    /// shows a from-scratch teacher fails the room without the staged start, and what it showed. It must cite the
    /// measurement ([`cites_measurement`]: a store run `NAME/RUN` or a job `#1234`); an entry for a room that stages
    /// nothing is refused.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub room_kills_evidence: std::collections::BTreeMap<String, String>,
    /// `drop_bombs: P` (round 25, Manhandla's bombs): the share of training resets whose next drop is bombs, by
    /// the game's own help drop (asm:Drop_SetUpItem): `HelpDropCount` ($50) = $0A and `IsHelpDropBomb` ($51) set at
    /// the reset and again after every step while a monster is left, so the death that drops next (Manhandla's last
    /// hand) drops bombs unless it is the 16th kill (a fairy). Training envs only (`EnvOptions::forced_drops`):
    /// evaluation, chains, exploration and state builds keep the natural drop.
    #[serde(default)]
    pub drop_bombs: Option<f64>,
    /// `planted_clock: {share: P, rooms: ['(6, 0x38)', ...]}` (2.0.3.0, the owner, Dec 4: "SOME of our training needs
    /// to be explicitly with clocks (only in rooms where enemies drop clocks) [...] SMALL percentage", "ONLY for rooms
    /// we have to clear enemies and not just pass through"): the share of training resets into a listed room that put
    /// a dropped clock down at a random decision of the fight while a monster is left ([`PlantedClock`],
    /// `SpecialistEnv`'s plant). Training envs only (`EnvOptions::forced_drops`, as `drop_bombs`): evaluation,
    /// chains, exploration and state builds meet the game's own drops. Dungeon rooms only, keyed without a side.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planted_clock: Option<PlantedClock>,
    /// `room_bombs: {'(3, 0x5b)': [8, 8]}` (round 39, 3:0x5b with a full bag): a reset into a listed room draws its
    /// bombs from that room's range instead of `bombs`, with probability `room_bombs_share` (absent: every such
    /// reset; the rest keep the `bombs` draw). Every start into the room, a harvested one too (round 43,
    /// `start_states::harvested_room_values`); a reset into a room not listed draws nothing more, so the family's
    /// random stream is unchanged there. A key with a side (round 40, [`parse_room_key`]) draws only for the starts
    /// entering the room from it.
    #[serde(default)]
    pub room_bombs: std::collections::BTreeMap<String, (i64, i64)>,
    /// Share of resets into a `room_bombs` room that draw its range; absent = every one.
    #[serde(default)]
    pub room_bombs_share: Option<f64>,
    /// `room_bomb_counts: {'(3, 0x59, N)': [4, 8]}` (round 40, the owner, Nov 23: "when we transition from 0x49 ->
    /// 0x59 we should literally train with 4 or 8 bombs in 0x59 because those are the exact states we will have"):
    /// every reset into the listed room (from its side, if the key names one: [`parse_room_key`]) holds one of the
    /// listed counts, each as likely, in place of the `bombs` and `room_bombs` draws: a set, not a range. Every start
    /// into the room, a harvested one too (round 43); a reset into a room not listed draws nothing more.
    #[serde(default)]
    pub room_bomb_counts: std::collections::BTreeMap<String, Vec<i64>>,
    /// `room_kill_cycle: {'(3, 0x5b, S)': [0, 1]}` (round 40, the owner, Nov 23: "a 50-50 split training the 0x5b
    /// south entry to north should have the kill count at 0 or 1 to teach bypass or kill"): every reset into the
    /// listed room (from its side, if the key names one) holds the game's drop cycle (`$52A` WorldKillCycle, 0-9,
    /// asm:Drop_SetUpItem: the column of the drop table the next death reads) at one of the listed values, each as
    /// likely. At 0 the first Red Darknut's death reads drop group 2's column 1, bombs; at 1 column 2, no bombs.
    /// Every start into the room, a harvested one too (round 43: the chains that harvested 3:0x5b's first pass had
    /// killed on the way in, cycle 4 in all 1,792 states), whose kill counters then come from the `help_count` draw.
    #[serde(default)]
    pub room_kill_cycle: std::collections::BTreeMap<String, Vec<i64>>,
    /// `room_low_hearts: {'(7, 0x2a)': {share: 0.2, hearts: [0.5, 1.0], bombs: 0}}` (2.0.3.0, Stage78; the owner's
    /// rule of Dec 4, "low-heart starts only if it hides", and Boss71's probe, `~/zelda/2.0.3.0-one-heart.md`): a
    /// `share` of the seed resets into the listed room (from its side, if the key names one) hold `hearts` hearts (a
    /// range in half-heart steps, each step as likely) and exactly `bombs` bombs together, over every other hearts and
    /// bombs draw (the fitted table's, `room_bombs`, `room_bomb_counts`). A seed start or a track's first point (the
    /// room's entry), never a harvested start (it keeps the hearts its run handed over) or a track point past the
    /// first; a reset into a room not listed draws nothing more, so the family's random stream is unchanged there.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub room_low_hearts: std::collections::BTreeMap<String, LowHearts>,
    /// `reasons: {full_hp: '...'}` (2.0.3.0; the owner, Dec 3: "a task differing only for a stated reason"): per
    /// hearts or bombs draw setting ([`DRAW_SETTINGS`]) the task draws otherwise than its generation's default
    /// (`specialists/d3first/_generation.yaml`), why. The loader checks the names and that each says something; that
    /// every difference has one is `triforce.starts.draw_overrides`' check (the python suite and the preflight
    /// reports), which knows the generation's defaults.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub reasons: std::collections::BTreeMap<String, String>,
    /// `fallback_doors: {'9_*': '...'}` (2.0.3.0, after the review of `starts65`): globs of the task's seed doors (a
    /// start state's name without its chain: `7_1cw`, `9_27n`) that keep the `hp` and `bombs` draws although the task
    /// draws from the fitted table (`chain_hp`, `chain_bombs`), because the table holds fewer than
    /// [`MIN_CHAIN_SAMPLES`] arrivals there, each with why. A door the table itself leaves out with its reason (its
    /// `provenance.mapping.unfitted`: after the route change) needs none. Read by the launch check only
    /// (`triforce.inputs.check_arrival_table`, which refuses a training with a fallback door neither declares), never
    /// by the env.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub fallback_doors: std::collections::BTreeMap<String, String>,
}

/// [`RamRandomization::planted_clock`]: the share of training resets into one of `rooms` (room keys,
/// [`parse_room_key`], no side) that plant a clock.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlantedClock {
    pub share: f64,
    pub rooms: Vec<String>,
}

/// [`RamRandomization::room_low_hearts`]: the `share` of the room's seed resets at `hearts` hearts (an inclusive
/// range, multiples of 0.5) with `bombs` bombs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LowHearts {
    pub share: f64,
    pub hearts: (f64, f64),
    pub bombs: i64,
}

/// The hearts and bombs draw settings of [`RamRandomization`]: the ones a generation gives a default and a task may
/// differ in only with a reason ([`RamRandomization::reasons`]).
pub const DRAW_SETTINGS: [&str; 10] = [
    "hp",
    "full_hp",
    "chain_hp",
    "chain_bombs",
    "bombs",
    "bombs_share",
    "room_bombs",
    "room_bombs_share",
    "room_bomb_counts",
    "room_low_hearts",
];

/// The endings a task names, without the entries set to `null`.
fn de_endings<'de, D: serde::Deserializer<'de>>(d: D) -> Result<IndexMap<String, String>, D::Error> {
    let named = IndexMap::<String, Option<String>>::deserialize(d)?;
    Ok(named.into_iter().filter_map(|(ending, outcome)| Some((ending, outcome?))).collect())
}

/// A value that a YAML `null` resets to its default: a file that extends another clears a map of the files before
/// it with `key: null` ([`merge_yaml`] merges mappings key by key, so `key: {}` would keep every entry).
fn de_null_default<'de, D: serde::Deserializer<'de>, T: Deserialize<'de> + Default>(d: D) -> Result<T, D::Error> {
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

/// Whether `text` cites a measurement: a store run (`gen3-goriya/s1`, `NAME/RUN-it000250`: two names of letters,
/// digits, `-`, `_` and `.` around one `/`, the first starting with a letter) or a queue job (`#3378`). What a
/// `room_kills_evidence` entry must hold: the claim that a teacher fails without the staged start names where it
/// was seen.
pub fn cites_measurement(text: &str) -> bool {
    const FILES: [&str; 7] = [".md", ".yaml", ".json", ".jsonl", ".py", ".rs", ".sh"];
    let name = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    text.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '`' | '\'' | '"' | ':')).any(|token| {
        let token = token.trim_end_matches('.');
        if let Some(job) = token.strip_prefix('#') {
            return !job.is_empty() && job.bytes().all(|b| b.is_ascii_digit());
        }
        token.split_once('/').is_some_and(|(family, run)| {
            name(family)
                && name(run)
                && family.as_bytes()[0].is_ascii_alphabetic()
                && !FILES.iter().any(|ext| run.ends_with(ext))
        })
    })
}

/// The value of `keys` (a `ram_randomization` map keyed by [`parse_room_key`]) for a start in `at` entered from
/// `entry`: a key naming that side first, else one naming the room alone.
fn room_value<'a, V>(
    keys: &'a std::collections::BTreeMap<String, V>,
    at: MapLocation,
    entry: Option<&str>,
) -> Option<&'a V> {
    let parsed = || keys.iter().filter_map(|(key, v)| parse_room_key(key).ok().map(|(room, side)| (room, side, v)));
    parsed()
        .find(|&(room, side, _)| room == at && side.is_some() && side == entry)
        .or_else(|| parsed().find(|&(room, side, _)| room == at && side.is_none()))
        .map(|(_, _, v)| v)
}

impl RamRandomization {
    /// `room_kills` by room for a start entered from `entry`: ((level, room), (lo, hi)), the keys naming no side and
    /// those naming `entry`.
    pub fn staged_rooms(&self, entry: Option<&str>) -> Vec<((u8, u8), (u8, u8))> {
        self.room_kills
            .iter()
            .filter_map(|(room, &(lo, hi))| {
                let (at, side) = parse_room_key(room).ok()?;
                side.is_none_or(|s| Some(s) == entry).then_some(((at.level, at.value), (lo as u8, hi as u8)))
            })
            .collect()
    }

    /// The `room_bombs` range of the room `at` entered from `entry`, if listed.
    pub fn room_bombs_at(&self, at: MapLocation, entry: Option<&str>) -> Option<(i64, i64)> {
        room_value(&self.room_bombs, at, entry).copied()
    }

    /// The `room_bomb_counts` set of the room `at` entered from `entry`, if listed.
    pub fn room_bomb_counts_at(&self, at: MapLocation, entry: Option<&str>) -> Option<&[i64]> {
        room_value(&self.room_bomb_counts, at, entry).map(Vec::as_slice)
    }

    /// The `room_kill_cycle` set of the room `at` entered from `entry`, if listed.
    pub fn room_kill_cycle_at(&self, at: MapLocation, entry: Option<&str>) -> Option<&[i64]> {
        room_value(&self.room_kill_cycle, at, entry).map(Vec::as_slice)
    }

    /// The `room_low_hearts` entry of the room `at` entered from `entry`, if listed.
    pub fn room_low_hearts_at(&self, at: MapLocation, entry: Option<&str>) -> Option<&LowHearts> {
        room_value(&self.room_low_hearts, at, entry)
    }

    /// The share of training resets into `at` that plant a clock (`planted_clock`), if `at` is listed.
    pub fn planted_clock_at(&self, at: MapLocation) -> Option<f64> {
        let p = self.planted_clock.as_ref()?;
        p.rooms.iter().any(|room| parse_room_key(room).is_ok_and(|(r, _)| r == at)).then_some(p.share)
    }

    fn validate(&self) -> Result<(), String> {
        for (key, value) in [
            ("full_hp", self.full_hp),
            ("chain_hp", self.chain_hp),
            ("chain_bombs", self.chain_bombs),
            ("bombs_share", self.bombs_share),
            ("room_kills_share", self.room_kills_share),
            ("drop_bombs", self.drop_bombs),
            ("room_bombs_share", self.room_bombs_share),
        ] {
            if let Some(v) = value
                && !(0.0..=1.0).contains(&v)
            {
                return Err(format!("{key}: must be a probability in [0, 1], got {v}"));
            }
        }
        if let Some((lo, hi)) = self.hp {
            let (lo, hi) = (lo.value(), hi.value());
            if !(0.0 < lo && lo <= hi && hi <= 1.0) {
                return Err(format!(
                    "hp: bounds must satisfy 0 < min <= max <= 1 (or 'max'), got [{lo}, {hi}]"
                ));
            }
        }
        if self.drop_state.as_deref().is_some_and(|d| d != "real") {
            return Err(format!("drop_state: 'real' is the one rule, got {:?}", self.drop_state));
        }
        for (key, value, max) in [("bombs", self.bombs, 255), ("keys", self.keys, 255), ("help_count", self.help_count, 9)] {
            if let Some((lo, hi)) = value
                && !(0 <= lo && lo <= hi && hi <= max)
            {
                return Err(format!(
                    "{key}: range must satisfy 0 <= lo <= hi <= {max}, got [{lo}, {hi}]"
                ));
            }
        }
        for (room, &(lo, hi)) in &self.room_kills {
            let (at, _) = parse_room_key(room).map_err(|e| format!("room_kills: {}", e.0))?;
            if at.level == 0 || at.in_cave {
                return Err(format!("room_kills: {room}: only dungeon rooms bank kills (LevelKillCounts)"));
            }
            if !(0 <= lo && lo <= hi && hi <= 14) {
                return Err(format!("room_kills: {room}: range must satisfy 0 <= lo <= hi <= 14, got [{lo}, {hi}]"));
            }
        }
        for (room, text) in &self.room_kills_evidence {
            if !self.room_kills.contains_key(room) {
                return Err(format!("room_kills_evidence: {room}: no `room_kills` entry of that key stages anything"));
            }
            if !cites_measurement(text) {
                return Err(format!(
                    "room_kills_evidence: {room}: name the run (NAME/RUN) or the queue job (#1234) that shows a \
                     from-scratch teacher fails the room without the staged start, got {text:?}"
                ));
            }
        }
        if self.room_kills_need_evidence
            && let Some(room) = self.room_kills.keys().find(|room| !self.room_kills_evidence.contains_key(*room))
        {
            return Err(format!(
                "room_kills: {room}: staged kills are off by default (the owner, Dec 3); an entry needs its \
                 `room_kills_evidence: {{'{room}': 'NAME/RUN ...'}}`: the run or job showing a from-scratch teacher \
                 cannot learn the room otherwise"
            ));
        }
        for (setting, text) in &self.reasons {
            if !DRAW_SETTINGS.contains(&setting.as_str()) {
                return Err(format!("reasons: {setting:?} is no hearts or bombs draw setting ({DRAW_SETTINGS:?})"));
            }
            if text.trim().is_empty() {
                return Err(format!("reasons: {setting}: says nothing"));
            }
        }
        for (door, text) in &self.fallback_doors {
            if door.trim().is_empty() || text.trim().is_empty() {
                return Err(format!("fallback_doors: {door:?}: a glob of seed doors and why they keep the old draws"));
            }
        }
        for (room, &(lo, hi)) in &self.room_bombs {
            parse_room_key(room).map_err(|e| format!("room_bombs: {}", e.0))?;
            if !(0 <= lo && lo <= hi && hi <= 255) {
                return Err(format!("room_bombs: {room}: range must satisfy 0 <= lo <= hi <= 255, got [{lo}, {hi}]"));
            }
        }
        for (key, sets, max) in [("room_bomb_counts", &self.room_bomb_counts, 255), ("room_kill_cycle", &self.room_kill_cycle, 9)] {
            for (room, values) in sets {
                parse_room_key(room).map_err(|e| format!("{key}: {}", e.0))?;
                if values.is_empty() || values.iter().any(|&v| !(0..=max).contains(&v)) {
                    return Err(format!("{key}: {room}: a non-empty list of values in 0-{max}, got {values:?}"));
                }
            }
        }
        for (room, low) in &self.room_low_hearts {
            parse_room_key(room).map_err(|e| format!("room_low_hearts: {}", e.0))?;
            let (lo, hi) = low.hearts;
            let half = |h: f64| (2.0 * h).fract() == 0.0;
            if !(0.0..=1.0).contains(&low.share) {
                return Err(format!("room_low_hearts: {room}: share must be a probability in [0, 1], got {}", low.share));
            }
            if !(0.5 <= lo && lo <= hi && half(lo) && half(hi)) {
                return Err(format!(
                    "room_low_hearts: {room}: hearts must satisfy 0.5 <= lo <= hi in half hearts, got [{lo}, {hi}]"
                ));
            }
            if !(0..=255).contains(&low.bombs) {
                return Err(format!("room_low_hearts: {room}: bombs must be in 0-255, got {}", low.bombs));
            }
        }
        if let Some(p) = &self.planted_clock {
            if !(0.0..=1.0).contains(&p.share) {
                return Err(format!("planted_clock: share must be a probability in [0, 1], got {}", p.share));
            }
            for room in &p.rooms {
                let (at, side) = parse_room_key(room).map_err(|e| format!("planted_clock: {}", e.0))?;
                if at.level == 0 || at.in_cave || side.is_some() {
                    return Err(format!(
                        "planted_clock: {room}: a dungeon room the route must clear, without a side (the owner, Dec 4)"
                    ));
                }
            }
        }
        Ok(())
    }
}

fn default_profile() -> String {
    "default".into()
}

fn default_max_steps() -> i64 {
    2000
}

/// Training/eval episodes end (`no-damage`, a bootstrapped truncation) after this many actions in one room without
/// damage dealt or taken: no successful chain visit of the round-10 team went this long except 10 of 9,033 slow
/// wanders; every `stuck` visit did (round 10 §6).
pub const DEFAULT_NO_DAMAGE_STEPS: i64 = 600;

fn narrow_bag() -> i32 {
    crate::left_packs::NARROW_BAG
}

fn is_narrow_bag(v: &i32) -> bool {
    *v == crate::left_packs::NARROW_BAG
}

fn default_no_damage_steps() -> Option<i64> {
    Some(DEFAULT_NO_DAMAGE_STEPS)
}

/// The share of episodes a clip family (`clips: true` or `{enabled: true}` without `off_share`) starts with the
/// run-time clips switch off (round 22): half with the skips, half without, so the model also learns the plain way.
pub const DEFAULT_CLIPS_OFF_SHARE: f64 = 0.5;

/// `clips:` of a specialist (`SpecialistConfig::clips`): `true`/`false` (the YAML 1.1 words as [`de_bool`]) or
/// `{enabled: BOOL, off_share: SHARE, wrap_ways: BOOL}`. `off_share` defaults to [`DEFAULT_CLIPS_OFF_SHARE`] when
/// enabled, else 0; it is the probability that an episode whose switch nothing fixes (the start state,
/// `set_clips_allowed`) starts with it off ([`ClipsConfig::draw`]). A family without clips still follows the switch's
/// way through a stretch.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize)]
pub struct ClipsConfig {
    pub enabled: bool,
    pub off_share: f64,
    /// The screen wraps game.yaml names as the way to an exit (`wrap_way`: 0x1e E on `d3first`, the owner, Dec 25) are
    /// offered and lead the path search ([`zelda::objectives::Objective::wrap_ways`]). Off by default, and not written
    /// then: a task without it plays as 2.0.6.0's did.
    #[serde(skip_serializing_if = "is_false")]
    pub wrap_ways: bool,
}

impl ClipsConfig {
    pub fn new(enabled: bool) -> ClipsConfig {
        ClipsConfig { enabled, off_share: if enabled { DEFAULT_CLIPS_OFF_SHARE } else { 0.0 }, wrap_ways: false }
    }

    /// An episode's switch: off with probability `off_share` (no draw from `rng` at 0 or 1).
    pub fn draw<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> bool {
        use rand::RngExt;
        if self.off_share <= 0.0 {
            true
        } else if self.off_share >= 1.0 {
            false
        } else {
            rng.random::<f64>() >= self.off_share
        }
    }
}

impl<'de> Deserialize<'de> for ClipsConfig {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Full {
            #[serde(deserialize_with = "de_bool")]
            enabled: bool,
            #[serde(default)]
            off_share: Option<f64>,
            #[serde(default, deserialize_with = "de_bool")]
            wrap_ways: bool,
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Flag(#[serde(deserialize_with = "de_bool")] bool),
            Full(Full),
        }
        let raw = Raw::deserialize(d).map_err(|_| {
            serde::de::Error::custom(
                "expected true/false or {enabled: BOOL, off_share: SHARE in [0, 1], wrap_ways: BOOL}",
            )
        })?;
        match raw {
            Raw::Flag(enabled) => Ok(ClipsConfig::new(enabled)),
            Raw::Full(Full { enabled, off_share, wrap_ways }) => {
                if wrap_ways && !enabled {
                    return Err(serde::de::Error::custom("clips: wrap_ways needs enabled: true"));
                }
                let mut clips = ClipsConfig { wrap_ways, ..ClipsConfig::new(enabled) };
                if let Some(share) = off_share {
                    if !(0.0..=1.0).contains(&share) {
                        return Err(serde::de::Error::custom(format!("off_share must be in [0, 1], got {share}")));
                    }
                    clips.off_share = share;
                }
                Ok(clips)
            }
        }
    }
}

/// One specialist task (design §3.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecialistConfig {
    pub name: String,
    #[serde(deserialize_with = "de_rooms", serialize_with = "ser_rooms")]
    pub rooms: Vec<MapLocation>,
    #[serde(default)]
    pub start_states: Vec<String>,
    #[serde(deserialize_with = "de_success")]
    pub success: Vec<String>,
    /// Ending -> outcome overrides of `DEFAULT_ENDINGS`'s classes. A truncation (`max-steps`, `no-damage`,
    /// `no-room-progress`) may be named only as a failure, and then ends the episode as one (round 34: a stall that
    /// reaches the budget is not paid for surviving): terminated, the terminal failure penalty, no bootstrap
    /// (`rewards::score_step`). `name: null` in a file that extends another takes that entry of the files before it out.
    #[serde(default, deserialize_with = "de_endings")]
    pub endings: IndexMap<String, String>,
    /// `drops_left_narrow: true` (Dec 25, the narrowed `drops-left`; DROPS.md §6): the task's `drops-left` ending
    /// (which `endings` must name) fires only for a pack he owed a walk to, one he could reach with ticks to spare at
    /// some moment since it fell and did not take, while his own bombs are 4 or fewer (`crate::left_packs`). Default
    /// false: the ending as round 43 has it; absent from the JSON (the pinned task hashes) while false.
    #[serde(default, deserialize_with = "de_bool", skip_serializing_if = "is_false")]
    pub drops_left_narrow: bool,
    /// `drops_left_bag: N`: the most of his own bombs Link may hold for the narrowed ending to fire, in place of 4
    /// (`left_packs::NARROW_BAG`; absent from the JSON at it). Needs `drops_left_narrow`.
    #[serde(default = "narrow_bag", skip_serializing_if = "is_narrow_bag")]
    pub drops_left_bag: i32,
    /// `drops_left_far: N`: a pack more than N tiles' walk (8 pixels each) from Link when it fell does not fire the narrowed
    /// ending; it costs `drops_left_price` instead. The owner, Dec 25: one from a shot across the room may lie. None (the default, absent
    /// from the JSON): any walk there are the ticks for. Needs `drops_left_narrow`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drops_left_far: Option<i32>,
    /// `drops_left_price: X`: `penalty-left-bombs`, X per such pack left while he holds one bomb more than the ending
    /// takes (6 where `drops_left_bag` is 5), and per one beyond `drops_left_far` below that; outside the step's clamp, the
    /// room still won. The owner, Dec 25: "Less than 6 I'm ALWAYS headed back to pick it up, 6 I'm PROBABLY headed back, 7
    /// PROBABLY not." `reward.left_drop_penalty` then counts hearts and fairies alone. 0 (the default, absent from the JSON): off. Needs `drops_left_narrow`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub drops_left_price: f64,
    #[serde(default = "default_profile")]
    pub reward_profile: String,
    #[serde(default)]
    pub reward: RewardConfig,
    #[serde(default)]
    pub obs: ObsConfig,
    #[serde(default)]
    pub ram_randomization: RamRandomization,
    #[serde(default = "yes", deserialize_with = "de_bool")]
    pub fresh_rooms: bool,
    #[serde(default)]
    pub items: ItemsConfig,
    /// `clips:` (round 21; round 22: the training mix): `true`/`false`, or `{enabled: BOOL, off_share: SHARE}`.
    /// `enabled`: the grid-point skips (`zelda::clips`: the overworld screen wrap, the dungeon block and ladder clips)
    /// are offered as the CLIP action kind where they are available and the run-time switch is on, and the path
    /// search behind PBRS and the `target` observation knows them. Default false: CLIP masked everywhere. `off_share`:
    /// the share of training (and drawn) episodes that start with the run-time switch off ([`ClipsConfig`]).
    #[serde(default)]
    pub clips: ClipsConfig,
    #[serde(default)]
    pub curriculum: CurriculumConfig,
    #[serde(default, deserialize_with = "de_bool")]
    pub one_room: bool,
    #[serde(default = "default_max_steps")]
    pub max_steps: i64,
    #[serde(default)]
    pub no_progress_steps: Option<i64>,
    /// `null` turns the no-damage cutoff off.
    #[serde(default = "default_no_damage_steps")]
    pub no_damage_steps: Option<i64>,
    /// The same cutoff in the frames Link has control in, beside the one in actions (whichever comes first): an action is anything from 4
    /// frames to 70, and what a stall costs goes by frames. None (the default, absent from the JSON): off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_damage_frames: Option<i64>,
    #[serde(default)]
    pub route: Option<String>,
    /// `state_routes:` (phase X): the routes whose start states the family draws for its `start_states` globs and
    /// harvested states, each in its route's namespace (routes.yaml `states:`; `d2first`'s bare names). Absent: the
    /// routes whose states every task draws (`GameMap::default_state_routes`: the bare names and the routes marked
    /// `default_states: true`, `d3first`); a route with its own states and no mark (the 100% route's `hundred`) is
    /// drawn only by a task that names it here. A family trained for both routes draws both (the sword and hearts are
    /// inputs); `[d3first]` trains on one route's states only.
    #[serde(default)]
    pub state_routes: Option<Vec<String>>,
    /// The namespaces of `state_routes` (None: bare names), set by [`Self::validated`] from the routes (bare names
    /// alone without a map).
    #[serde(skip)]
    pub state_namespaces: Vec<Option<String>>,
    #[serde(default)]
    pub warm_start: Option<String>,
    #[serde(default)]
    pub harvested_states: Option<String>,
    /// Share of resets drawn from the harvested dir (0, the default: harvested starts are opt-in).
    #[serde(default)]
    pub harvested_fraction: f64,
    /// `arrivals_from: 2.0.2.0` (2.0.3.0; the owner, Dec 3: "teachers may also start from arrivals harvested from the
    /// previous model's whole games [...] the hearts and bombs draws are refitted from 2.0.2.0's whole games by
    /// default"): the previous model whose whole games this task's arrivals come from, by the name its harvest and
    /// its fitted table were made under. While it is set, a `chain_hp` or `chain_bombs` draw reads only a fitted
    /// table keyed by door that says it was fitted from that model ([`GameData::arrivals`]; before the refit, a table
    /// of the old format, it draws nothing from the table), and a harvested folder drawn at `harvested_fraction` must
    /// say it was harvested from it (`triforce.inputs.check_harvested`): a table keyed by door or a harvest of another
    /// model, or one that says nothing, is refused ([`GameData::check_chain_hp`]). The generation's default is in
    /// `specialists/d3first/_generation.yaml`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrivals_from: Option<String>,
    /// `harvested_from: gen3-teachers` (2.0.3.0, Stage85, Dec 7): the model whose whole games the harvested folder
    /// drawn at `harvested_fraction` comes from, where it is not `arrivals_from`'s (None: `arrivals_from`'s): a task may
    /// draw the stage-1 team's own arrivals (gen3-teachers; its 0x4c door is entered on a row 2.0.2.0's games never
    /// brought) while its hearts and bombs table stays 2.0.2.0's. Read on the Python side only
    /// (`triforce.arrivals.harvest_model`: `inputs.check_harvested` and the preflight reports); the draw itself is
    /// `harvested_dir`'s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harvested_from: Option<String>,
    /// `harvested_snapshot: 261207-gen3t` (2.0.3.0, Stage85, Dec 7): the store's harvested snapshot the task's
    /// harvested states come from (`<store>/data/harvested/<name>/<family>`, [`paths::snapshot_dir`]), over the
    /// checkout's own folder, its pin and the store's current one, so a task can draw a snapshot no other task reads
    /// (the legacy tasks keep theirs). Not with `harvested_states`. A name not in the store is refused at the
    /// training's checks (`triforce.inputs.check_harvested`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harvested_snapshot: Option<String>,
    /// `demos: {files: [NAME, ...], coeff: C}` (round 40): demonstration files (`triforce.demos`) the task's
    /// trainings clone at weight `C` (`train --demos`'s term), each named relative to the `demos` data kind
    /// (`triforce.paths.data_dir('demos')`: the checkout's `target/demos` while it has one, else the store's current
    /// snapshot); a name that resolves to nothing refuses the training (`triforce.inputs.task_demos`).  Read by the
    /// Python trainers only.
    #[serde(default)]
    pub demos: Option<DemosConfig>,
    #[serde(default = "yes", deserialize_with = "de_bool")]
    pub trainable: bool,
    #[serde(default)]
    pub notes: Option<String>,
}

/// A task's `demos:` ([`SpecialistConfig::demos`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DemosConfig {
    /// File names under the `demos` data kind's folder (relative, no `..`).
    pub files: Vec<String>,
    /// The cloning term's weight (> 0).
    pub coeff: f64,
    /// One group name per file (round 40, the lead: "the demonstrations' rows are weighted by room"): each group
    /// gets an equal share of the rows the cloning term draws, its files' rows pooled inside it
    /// (`triforce.demos.row_weights`). Absent (the default): every row of every file equally likely, as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub groups: Option<Vec<String>>,
}

impl DemosConfig {
    fn validate(&self) -> Result<(), String> {
        if self.files.is_empty() {
            return Err("files must name at least one demonstration file".into());
        }
        for file in &self.files {
            let path = Path::new(file);
            if file.is_empty()
                || path.is_absolute()
                || path.components().any(|c| !matches!(c, std::path::Component::Normal(_)))
            {
                return Err(format!("{file:?}: a file name relative to the demos data folder (no '..', not absolute)"));
            }
        }
        if !(self.coeff.is_finite() && self.coeff > 0.0) {
            return Err(format!("coeff must be a finite number above 0, got {}", self.coeff));
        }
        if let Some(groups) = &self.groups {
            if groups.len() != self.files.len() {
                return Err(format!("groups names {} groups for {} files: one a file", groups.len(), self.files.len()));
            }
            if groups.iter().any(|g| g.trim().is_empty()) {
                return Err("groups: a group name may not be empty".into());
            }
        }
        Ok(())
    }
}

/// The YAML of the task file at `path` with its `extends:` merged ([`SpecialistConfig::from_file`]); `seen`: the
/// files on the way down from the file first read, a loop's guard (a base two files of one list share is no loop).
fn task_value(path: &Path, seen: &mut Vec<PathBuf>) -> Result<serde_yaml_ng::Value, ConfigError> {
    let fail = |msg: String| ConfigError(format!("{}: {msg}", path.display()));
    let real = path.canonicalize().map_err(|e| fail(e.to_string()))?;
    if seen.contains(&real) {
        return Err(fail(format!("extends: a loop through {}", real.display())));
    }
    let text = std::fs::read_to_string(path).map_err(|e| fail(e.to_string()))?;
    let mut value: serde_yaml_ng::Value = serde_yaml_ng::from_str(&text).map_err(|e| fail(e.to_string()))?;
    let Some(extends) = value.as_mapping_mut().and_then(|m| m.remove("extends")) else {
        return Ok(value);
    };
    let bases: Vec<&str> = match &extends {
        serde_yaml_ng::Value::Sequence(items) if !items.is_empty() => items.iter().map(|v| v.as_str()).collect(),
        single => vec![single.as_str()],
    }
    .into_iter()
    .collect::<Option<_>>()
    .ok_or_else(|| fail("extends: a path to a task file, or a non-empty list of them".into()))?;
    let folder = path.parent().unwrap_or(Path::new("."));
    seen.push(real);
    let mut merged: Option<serde_yaml_ng::Value> = None;
    for base in bases {
        let file = folder.join(base);
        if !file.is_file() {
            return Err(fail(format!("extends: {base}: no such task file ({})", file.display())));
        }
        let next = task_value(&file, seen)?;
        match merged.as_mut() {
            Some(merged) => merge_yaml(merged, next),
            None => merged = Some(next),
        }
    }
    seen.pop();
    let mut merged = merged.expect("at least one base");
    merge_yaml(&mut merged, value);
    Ok(merged)
}

/// `over`'s keys over `base`: mappings merged key by key, anything else replaced.
fn merge_yaml(base: &mut serde_yaml_ng::Value, over: serde_yaml_ng::Value) {
    match (base, over) {
        (serde_yaml_ng::Value::Mapping(base), serde_yaml_ng::Value::Mapping(over)) => {
            for (key, value) in over {
                match base.get_mut(&key) {
                    Some(slot) => merge_yaml(slot, value),
                    None => {
                        base.insert(key, value);
                    }
                }
            }
        }
        (base, over) => *base = over,
    }
}

impl SpecialistConfig {
    /// Parses YAML text (`source` names the file in errors) and validates it; the route check needs `map`.
    pub fn from_yaml(
        text: &str,
        source: &str,
        map: Option<&GameMap>,
    ) -> Result<SpecialistConfig, ConfigError> {
        let config: SpecialistConfig =
            serde_yaml_ng::from_str(text).map_err(|e| ConfigError(format!("{source}: {e}")))?;
        config.validated(source, map)
    }

    /// Reads the task file at `path` (round 40, `extends:`): a file with `extends: <path>` (relative to its own
    /// folder) is that file with this one's keys over it, mappings merged key by key and anything else replaced, so
    /// an experiment's task is its family's task plus the lines it changes; chains of `extends` are followed, a loop
    /// or a missing base is an error.  `extends: [<path>, ...]` (round 40, the fresh generation's d3first tasks: the
    /// family's task and `_generation.yaml`'s switches) merges the bases in order, each over the one before, then
    /// this file's keys over them all.  Then parsed and validated as [`Self::from_yaml`].
    pub fn from_file(path: &Path, map: Option<&GameMap>) -> Result<SpecialistConfig, ConfigError> {
        let source = path.display().to_string();
        let value = task_value(path, &mut Vec::new())?;
        let config: SpecialistConfig =
            serde_yaml_ng::from_value(value).map_err(|e| ConfigError(format!("{source}: {e}")))?;
        config.validated(&source, map)
    }

    /// Builds a config from JSON (`to_json` output, possibly with fields replaced) and validates it.
    pub fn from_json(
        value: serde_json::Value,
        map: Option<&GameMap>,
    ) -> Result<SpecialistConfig, ConfigError> {
        let config: SpecialistConfig = serde_json::from_value(value)
            .map_err(|e| ConfigError(format!("specialist config: {e}")))?;
        let source = format!("specialist {:?}", config.name);
        config.validated(&source, map)
    }

    /// Whether an episode (a chain's room) that starts at `state` is paid by `reward.swing_damage`.
    pub fn pays_by_damage(&self, state: &GameView) -> bool {
        self.reward.swing_damage > 0.0 && (!self.reward.swing_damage_with_rod || zelda::wand::holds_rod(state))
    }

    /// `drops_left_narrow` with its numbers; None: the ending as round 43 has it, or none.
    pub fn narrow_drops(&self) -> Option<NarrowDrops> {
        self.drops_left_narrow.then_some(NarrowDrops { bag: self.drops_left_bag, far: self.drops_left_far })
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("config serializes")
    }

    /// Runs every validator; errors name `source` and the key.
    pub fn validated(mut self, source: &str, map: Option<&GameMap>) -> Result<Self, ConfigError> {
        let fail = |key: &str, msg: String| ConfigError(format!("{source}: {key}: {msg}"));
        if self.rooms.is_empty() {
            return Err(fail("rooms", "a specialist needs at least one room".into()));
        }
        if self.success.is_empty() {
            return Err(fail(
                "success",
                "a specialist needs at least one success kind".into(),
            ));
        }
        if self.obs.ganon_masked && self.obs.hidden_positions == HiddenPositions::Ram {
            return Err(fail(
                "obs",
                "ganon_masked hides Ganon's RAM position, but hidden_positions: ram shows it in his row".into(),
            ));
        }
        self.success = self
            .success
            .iter()
            .map(|s| validate_success_kind(s).map_err(|e| fail("success", e)))
            .collect::<Result<_, _>>()?;
        for (ending, outcome) in &self.endings {
            if !OUTCOMES.contains(&outcome.as_str()) {
                return Err(fail(
                    "endings",
                    format!(
                        "ending {ending:?}: outcome must be one of {OUTCOMES:?}, got {outcome:?}"
                    ),
                ));
            }
            let known = DEFAULT_ENDINGS.iter().any(|(name, _)| name == ending)
                || SUCCESS_KINDS.contains(&ending.as_str())
                || (ending.starts_with(ENTER_ROOM_PREFIX)
                    && validate_success_kind(ending).as_deref() == Ok(ending.as_str()));
            if !known {
                return Err(fail("endings", format!("unknown ending {ending:?}")));
            }
            if self.success.contains(ending) {
                return Err(fail(
                    "endings",
                    format!("ending {ending:?} is also in success (success wins; the override does nothing)"),
                ));
            }
            if [MAX_STEPS, NO_DAMAGE, NO_ROOM_PROGRESS].contains(&ending.as_str())
                && ![HARD_FAILURE, SOFT_FAILURE].contains(&outcome.as_str())
            {
                return Err(fail(
                    "endings",
                    format!(
                        "ending {ending:?} is a truncation: it can only be made a failure (which ends the episode \
                         as one), got {outcome:?}"
                    ),
                ));
            }
            if ending == CLOCK_OUT && outcome != SUCCESS {
                return Err(fail(
                    "endings",
                    format!("ending {ending:?} is switched on by naming it, as a success, got {outcome:?}"),
                ));
            }
            if [DROPS_LEFT, WHIRLWIND_MISSED].contains(&ending.as_str())
                && ![HARD_FAILURE, SOFT_FAILURE].contains(&outcome.as_str())
            {
                return Err(fail(
                    "endings",
                    format!(
                        "ending {ending:?} is switched on by naming it, as a failure (round 43, 2.0.5.1), got \
                         {outcome:?}"
                    ),
                ));
            }
        }
        if self.drops_left_narrow && !self.endings.contains_key(DROPS_LEFT) {
            return Err(fail(
                "drops_left_narrow",
                format!("narrows the {DROPS_LEFT:?} ending, which endings must name (as a failure)"),
            ));
        }
        if !self.drops_left_narrow && !is_narrow_bag(&self.drops_left_bag) {
            return Err(fail("drops_left_bag", "is drops_left_narrow's number: set it too".into()));
        }
        if !(0..=15).contains(&self.drops_left_bag) {
            return Err(fail("drops_left_bag", format!("must be in 0..=15 (the bag), got {}", self.drops_left_bag)));
        }
        if self.drops_left_far.is_some_and(|far| far < 1 || !self.drops_left_narrow) {
            return Err(fail("drops_left_far", "is a walk in tiles, 1 or more, of drops_left_narrow's ending: set that too".into()));
        }
        if self.drops_left_price > 0.0 && !self.drops_left_narrow {
            return Err(fail(
                "drops_left_price",
                "prices a pack left at one bomb more than drops_left_narrow's ending takes: set that too".into(),
            ));
        }
        if !REWARD_PROFILES.contains(&self.reward_profile.as_str()) {
            return Err(fail(
                "reward_profile",
                format!("unknown {:?}; known: {REWARD_PROFILES:?}", self.reward_profile),
            ));
        }
        for (key, value) in [
            ("reward.block_reward", self.reward.block_reward),
            ("reward.quiet_enemy_penalty", self.reward.quiet_enemy_penalty),
            ("reward.boss_ate_bomb_penalty", self.reward.boss_ate_bomb_penalty),
            ("drops_left_price", self.drops_left_price),
            ("reward.weapon_bomb_miss", self.reward.weapon_bomb_miss),
            ("reward.aimless_penalty", self.reward.aimless_penalty),
            ("reward.chase_penalty", self.reward.chase_penalty),
            ("reward.exposed_attack_penalty", self.reward.exposed_attack_penalty),
            ("reward.clump_spot.pull", self.reward.clump_spot.pull),
            ("reward.clump_spot.kill", self.reward.clump_spot.kill),
            ("reward.wall_bomb_kill", self.reward.wall_bomb_kill),
            ("reward.orbiter_hit", self.reward.orbiter_hit),
            ("reward.key_waste", self.reward.key_waste),
            ("reward.sword_blocked_penalty", self.reward.sword_blocked_penalty),
            ("reward.beam_kill_reward", self.reward.beam_kill_reward),
            ("reward.beam_timed_reward", self.reward.beam_timed_reward),
            ("reward.beam_unfired_penalty", self.reward.beam_unfired_penalty),
            ("reward.beam_hit_reward", self.reward.beam_hit_reward),
            ("reward.beam_distance_reward", self.reward.beam_distance_reward),
            ("reward.frame_penalty", self.reward.frame_penalty),
            ("reward.split_one_side", self.reward.split_one_side),
            ("reward.split_both", self.reward.split_both),
            ("reward.swing_damage", self.reward.swing_damage),
            ("reward.burn_in_reach", self.reward.burn_in_reach.unwrap_or(0.0)),
        ] {
            if !(value >= 0.0 && value.is_finite()) {
                return Err(fail(key, format!("must be finite and >= 0, got {value}")));
            }
        }
        // It stands in for `reward-hit` while a shot flies: at 0 such a hit would pay nothing at all.
        if self.reward.beam_hit_reward == 0.0 {
            return Err(fail("reward.beam_hit_reward", "a hit is paid: above 0 (0.25 pays it as the blade's)".into()));
        }
        if self.reward.split_both < self.reward.split_one_side {
            return Err(fail(
                "reward.split_both",
                format!(
                    "a split hitting both sides pays at least one side's share: {} < split_one_side {}",
                    self.reward.split_both, self.reward.split_one_side
                ),
            ));
        }
        if self.reward.swing_damage_with_rod && self.reward.swing_damage <= 0.0 {
            return Err(fail("reward.swing_damage_with_rod", "says where reward.swing_damage pays: name that too".into()));
        }
        // More damage always pays more only while nothing else pays a swing's hit. With `swing_damage_with_rod` the
        // critic leaves the hit terms out where the rod is held ([`GameplayCritic::for_state`]).
        if self.reward.swing_damage > 0.0 {
            if self.reward.burn_in_reach.is_none() {
                return Err(fail(
                    "reward.burn_in_reach",
                    "reward.swing_damage needs it named: what a burn the blade could have reached costs, in blade hits".into(),
                ));
            }
            for (key, value) in [
                ("reward.beam_kill_reward", self.reward.beam_kill_reward),
                ("reward.beam_timed_reward", self.reward.beam_timed_reward),
                ("reward.beam_unfired_penalty", self.reward.beam_unfired_penalty),
                ("reward.orbiter_hit", self.reward.orbiter_hit),
                ("reward.clump_spot.kill", self.reward.clump_spot.kill),
            ] {
                if value != 0.0 && (key == "reward.clump_spot.kill" || !self.reward.swing_damage_with_rod) {
                    return Err(fail(key, format!("reward.swing_damage pays swings by their damage alone: set 0, got {value}")));
                }
            }
        }
        if !(0.0..=1.0).contains(&self.reward.shaping_scale) {
            return Err(fail("reward.shaping_scale", "must be in [0, 1]".into()));
        }
        if !(0.0..=1.0).contains(&self.reward.exit_health_weight) {
            return Err(fail("reward.exit_health_weight", "must be in [0, 1]".into()));
        }
        let hv = &self.reward.heart_value;
        if !(hv.potential >= 0.0 && hv.low_health >= 0.0 && hv.cap >= 0.0 && hv.min_per_heart >= 0.0) {
            return Err(fail("reward.heart_value", "potential, low_health, cap and min_per_heart must be >= 0".into()));
        }
        if hv.min_per_heart > 0.0 && hv.potential <= 0.0 {
            return Err(fail("reward.heart_value", "min_per_heart floors the potential term: set potential".into()));
        }
        self.ram_randomization
            .validate()
            .map_err(|e| fail("ram_randomization", e))?;
        if let Some(demos) = &self.demos {
            demos.validate().map_err(|e| fail("demos", e))?;
        }
        let steps = 1..=i64::from(u32::MAX);
        if !steps.contains(&self.max_steps) {
            return Err(fail("max_steps", format!("max_steps must be in {steps:?}")));
        }
        if let Some(n) = self.no_progress_steps
            && !steps.contains(&n)
        {
            return Err(fail("no_progress_steps", format!("must be in {steps:?}")));
        }
        if let Some(n) = self.no_damage_steps
            && !steps.contains(&n)
        {
            return Err(fail("no_damage_steps", format!("must be in {steps:?} (null: off)")));
        }
        if self.no_damage_frames.is_some_and(|n| !steps.contains(&n)) {
            return Err(fail("no_damage_frames", format!("must be in {steps:?} (null: off)")));
        }
        for (key, value) in [
            ("curriculum.fraction", self.curriculum.fraction),
            ("curriculum.threshold", self.curriculum.threshold),
            ("curriculum.phase_starts", self.curriculum.phase_starts),
            ("harvested_fraction", self.harvested_fraction),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(fail(key, format!("must be in [0, 1], got {value}")));
            }
        }
        if let Some(rule) = &self.curriculum.stuck {
            rule.validate().map_err(|e| fail("curriculum.stuck", e.0))?;
        }
        let curriculum = &self.curriculum;
        if curriculum.phase_starts > 0.0 && !curriculum.enabled {
            return Err(fail("curriculum.phase_starts", "draws phase tracks of the curriculum: it needs enabled".into()));
        }
        crate::curriculum::check_shares(curriculum.fraction, curriculum.phase_starts)
            .map_err(|e| fail("curriculum", e))?;
        crate::curriculum::check_kinds(&curriculum.phase_kinds, curriculum.phase_starts)
            .map_err(|e| fail("curriculum", e))?;
        if self.harvested_states.is_some() && self.harvested_snapshot.is_some() {
            return Err(fail("harvested_snapshot", "names a store snapshot; not with harvested_states (a path)".into()));
        }
        if let Some(name) = self.harvested_snapshot.as_deref()
            && !paths::is_snapshot_name(name)
        {
            return Err(fail(
                "harvested_snapshot",
                format!("{name:?} is not a snapshot's name (one folder name, not current, . or ..)"),
            ));
        }
        if let (Some(route), Some(map)) = (&self.route, map)
            && !map.routes.contains_key(route)
        {
            let known: Vec<&String> = map.routes.keys().collect();
            return Err(fail(
                "route",
                format!("unknown route {route:?} (routes.yaml has {known:?})"),
            ));
        }
        self.state_namespaces = vec![None];
        if let Some(map) = map {
            let all: Vec<String> = map.routes.keys().cloned().collect();
            let default: Vec<String> = map.default_state_routes().into_iter().map(str::to_owned).collect();
            let routes = self.state_routes.as_ref().unwrap_or(&default);
            if self.state_routes.as_ref().is_some_and(Vec::is_empty) {
                return Err(fail(
                    "state_routes",
                    "names no route (leave it out for the states every task draws: bare names and `default_states` \
                     routes)"
                        .into(),
                ));
            }
            self.state_namespaces.clear();
            for route in routes {
                if !map.routes.contains_key(route) {
                    return Err(fail("state_routes", format!("unknown route {route:?} (routes.yaml has {all:?})")));
                }
                let ns = map.namespace(route).map(str::to_owned);
                if !self.state_namespaces.contains(&ns) {
                    self.state_namespaces.push(ns);
                }
            }
        }
        Ok(self)
    }

    /// The start-state namespaces the family draws from ([`Self::state_namespaces`]; bare names when unset).
    pub fn namespaces(&self) -> Vec<Option<&str>> {
        if self.state_namespaces.is_empty() {
            return vec![None];
        }
        self.state_namespaces.iter().map(Option::as_deref).collect()
    }

    /// Directory of harvested start states: the task's `harvested_states`, else its `harvested_snapshot`'s folder for
    /// the family, else `<name>` under [`paths::data_dir`]'s harvested folder: `<states dir>/harvested` while it exists
    /// (a caller's own states dir keeps its harvest), else the snapshot the checkout pins, else the store's current one.
    pub fn harvested_dir(&self, states_dir: &Path) -> PathBuf {
        match (&self.harvested_states, &self.harvested_snapshot) {
            (Some(dir), _) => PathBuf::from(dir),
            (None, Some(name)) => paths::snapshot_dir("harvested", name).join(&self.name),
            (None, None) => paths::data_dir("harvested", &states_dir.join("harvested")).join(&self.name),
        }
    }

    /// The harvested start states on disk ([`Self::harvested_dir`]`/*.state`, sorted) the task draws: of the family's
    /// namespaces (phase X: a route's harvested states carry its namespace, [`crate::start_states::harvest_filename`])
    /// and its rooms (2.0.6.0, [`crate::start_states::harvested_file_drawn`]).
    pub fn resolve_harvested_states(&self, states_dir: &Path) -> Vec<PathBuf> {
        let namespaces = self.namespaces();
        glob(&self.harvested_dir(states_dir).join("*.state"))
            .into_iter()
            .filter(|p| crate::start_states::harvested_file_drawn(&p.to_string_lossy(), &namespaces, &self.rooms))
            .collect()
    }

    /// Paths of the seed states matching `start_states` globs (relative globs under `states_dir`; `.state`
    /// appended), sorted and de-duplicated.  A relative glob without a namespace is matched in each of the family's
    /// namespaces (phase X: `3_7c*_[0-9]` finds `3_7cs_0` and `d3first_3_7cs_0`); one with a namespace, and an
    /// absolute path, as given.
    pub fn resolve_start_states(&self, states_dir: &Path) -> Vec<PathBuf> {
        let mut found = BTreeSet::new();
        let with_suffix = |path: PathBuf| {
            if path.to_string_lossy().ends_with(".state") {
                path
            } else {
                PathBuf::from(format!("{}.state", path.display()))
            }
        };
        for pattern in &self.start_states {
            if Path::new(pattern).is_absolute() {
                found.extend(glob(&with_suffix(PathBuf::from(pattern))));
                continue;
            }
            let (dir, file) = pattern.rsplit_once('/').map_or(("", pattern.as_str()), |(d, f)| (d, f));
            let names = if zelda::game_map::state_namespace(file).is_some() {
                vec![file.to_owned()]
            } else {
                self.namespaces().into_iter().map(|ns| zelda::game_map::namespaced_state(ns, file)).collect()
            };
            for name in names {
                found.extend(glob(&with_suffix(states_dir.join(dir).join(name))));
            }
        }
        found.into_iter().collect()
    }
}

/// Files matching a path whose last component may hold `*`, `?` and `[...]` wildcards (fnmatch). A name without one is
/// looked up, its folder not listed: a recording's start states are named one by one, 10,000 in a folder of 10,000.
pub fn glob(pattern: &Path) -> Vec<PathBuf> {
    let (Some(dir), Some(name)) = (pattern.parent(), pattern.file_name()) else {
        return Vec::new();
    };
    let name = name.to_string_lossy();
    if !name.starts_with('.') && !name.contains(['*', '?', '[']) {
        let path = dir.join(&*name);
        return if path.symlink_metadata().is_ok() { vec![path] } else { Vec::new() };
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .filter(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            !n.starts_with('.') && fnmatch(name.as_bytes(), n.as_bytes())
        })
        .map(|e| e.path())
        .collect();
    out.sort();
    out
}

/// Shell-style match of `name` against `pattern` (`*`, `?`, `[seq]`, `[!seq]`, ranges).
pub fn fnmatch(pattern: &[u8], name: &[u8]) -> bool {
    match pattern.first() {
        None => name.is_empty(),
        Some(b'*') => (0..=name.len()).any(|i| fnmatch(&pattern[1..], &name[i..])),
        Some(b'?') => !name.is_empty() && fnmatch(&pattern[1..], &name[1..]),
        Some(b'[') => {
            let Some(end) = pattern[1..]
                .iter()
                .skip(1)
                .position(|&b| b == b']')
                .map(|p| p + 2)
            else {
                return name.first() == Some(&b'[') && fnmatch(&pattern[1..], &name[1..]);
            };
            let Some(&c) = name.first() else { return false };
            let mut set = &pattern[1..end];
            let negate = matches!(set.first(), Some(b'!'));
            if negate {
                set = &set[1..];
            }
            let mut hit = false;
            let mut i = 0;
            while i < set.len() {
                if i + 2 < set.len() && set[i + 1] == b'-' {
                    hit |= set[i] <= c && c <= set[i + 2];
                    i += 3;
                } else {
                    hit |= set[i] == c;
                    i += 1;
                }
            }
            hit != negate && fnmatch(&pattern[end + 1..], &name[1..])
        }
        Some(&p) => name.first() == Some(&p) && fnmatch(&pattern[1..], &name[1..]),
    }
}

/// One door's arrivals in a fitted table ([`ArrivalTable`]): the hearts and the bombs each arrival held, index for
/// index.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DoorArrivals {
    pub hearts: Vec<f64>,
    pub bombs: Vec<u8>,
    /// The door's room (its key read as a start state's name).
    #[serde(skip, default = "no_room")]
    pub location: MapLocation,
}

fn no_room() -> MapLocation {
    MapLocation::new(0, 0, false)
}

/// A fitted table keyed by door (2.0.3.0; the owner, Dec 3: "the hearts and bombs draws are refitted from 2.0.2.0's
/// whole games by default"; `python -m triforce.chain_hp --model NAME` writes it): `{"format": 2, "provenance":
/// {"model": NAME, ...}, "doors": {"7_1cw": {"hearts": [...], "bombs": [...]}}}`. A door is a start state's name
/// without its chain (`start_states::StateName::stem`: room, side and route visit), so a room entered from two sides
/// (Patra's 9:0x27 from W and from N) has an entry a side; the table of the old format had one a room (M22).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ArrivalTable {
    /// `provenance.model`: the model whose whole games the table was fitted from, by the name a task's
    /// `arrivals_from` gives it.
    pub model: Option<String>,
    pub doors: HashMap<String, DoorArrivals>,
}

impl ArrivalTable {
    /// Parses a table of format 2 (`rel` names the file in errors); refuses another format, a door key that is no
    /// start state's stem, and a door whose hearts and bombs are not one of each an arrival.
    pub fn parse(value: serde_json::Value, rel: &str) -> Result<ArrivalTable, ConfigError> {
        #[derive(Deserialize)]
        struct Raw {
            format: u32,
            #[serde(default)]
            provenance: serde_json::Value,
            doors: HashMap<String, DoorArrivals>,
        }
        let raw: Raw = serde_json::from_value(value).map_err(|e| ConfigError(format!("{rel}: {e}")))?;
        if raw.format != 2 {
            return err(format!("{rel}: format {} is not one this code reads (2: arrivals by door)", raw.format));
        }
        let mut doors = raw.doors;
        for (door, arrivals) in &mut doors {
            let Some(named) = crate::start_states::StateName::parse(&format!("{door}_0")).filter(|n| n.stem() == *door)
            else {
                return err(format!("{rel}: doors: {door:?} is no door (a start state's name without its chain: '7_1cw')"));
            };
            if arrivals.hearts.len() != arrivals.bombs.len() {
                return err(format!(
                    "{rel}: doors: {door}: {} hearts and {} bombs: one of each an arrival",
                    arrivals.hearts.len(),
                    arrivals.bombs.len()
                ));
            }
            arrivals.location = named.location;
        }
        let model = raw.provenance.get("model").and_then(|m| m.as_str()).map(str::to_owned);
        Ok(ArrivalTable { model, doors })
    }
}

/// `specialists/`, `triforce/game.yaml`, `triforce/routes.yaml`, `triforce/chain_hp.json`,
/// `triforce/heart_value.json`, states and trajectories, loaded once and cross-checked.
#[derive(Clone, Debug)]
pub struct GameData {
    pub root: PathBuf,
    pub map: Arc<GameMap>,
    /// routes.yaml `families`: specialist -> rooms, in file order.
    pub families: IndexMap<String, Vec<MapLocation>>,
    /// Room key ('1:0x44', '0:0x77:cave') -> hearts chain runs entered it with; phase X: a route namespace's profiles
    /// (`triforce/chain_hp.<ns>.json`) under `<ns>:<room key>` ([`chain_key`]). The tables of the old format; one
    /// keyed by door is in `arrival_tables`.
    pub chain_hp: HashMap<String, Vec<f64>>,
    /// Per route state namespace ("" for bare names) its fitted table of the format keyed by door (2.0.3.0,
    /// [`ArrivalTable`]: the same file, `triforce/chain_hp[.<ns>].json`, once `python -m triforce.chain_hp --model`
    /// has refitted it).
    pub arrival_tables: HashMap<String, Arc<ArrivalTable>>,
    /// `triforce/heart_value.json` (None without one): what a heart is worth at each route step of a route with bare
    /// state names (`d2first`).
    pub heart_values: Option<Arc<HeartValues>>,
    /// Phase X: the table of each route state namespace (`triforce/heart_value.<ns>.json`, fitted for a route of
    /// that namespace).
    pub namespace_heart_values: HashMap<String, Arc<HeartValues>>,
    /// Every specialists/*.yaml by name (sorted).
    pub specialists: IndexMap<String, Arc<SpecialistConfig>>,
    /// Per route with tasks of its own (`specialists/<route>/<family>.yaml`), the configs a chain of the route plays
    /// each of those families with ([`GameData::chain_specialist`]).
    pub chain_specialists: HashMap<String, IndexMap<String, ChainConfigs>>,
    pub states_dir: PathBuf,
    pub trajectories_dir: PathBuf,
    /// Round 43: per route state namespace ("" for bare names) the reset rule of its doors
    /// (`triforce/entry_rule.<ns>.json`, written by `scripts/experiments/r43_seeds.py rule`): what a reset of a
    /// pre-entry start state may write there, values some play of the game can bring to the door and nothing else.
    pub entry_rules: HashMap<String, Arc<EntryRule>>,
    /// Round 43: the forced-drop counters real play held at room entries (`triforce/drop_state.json`, built by
    /// `scripts/experiments/r43_drop_state.py`), which a task's `ram_randomization.drop_state: real` draws from; None
    /// without the file (a task that names it is then refused when its env is made).
    pub drop_states: Option<Arc<crate::start_states::DropStates>>,
}

/// The repo root of this checkout (`crates/env/../..`).
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Round 43: the table `ram_randomization.drop_state: real` draws from ([`GameData::drop_states`]).
pub const DROP_STATE_FILE: &str = "triforce/drop_state.json";

/// A chain_hp key in a route state namespace: `d3first:1:0x44` (`ns` Some), else the room key.
pub fn chain_key(ns: Option<&str>, location: MapLocation) -> String {
    match ns {
        Some(ns) => format!("{ns}:{}", room_key(location)),
        None => room_key(location),
    }
}

/// The file of a per-namespace data table: `triforce/<base>.json` for bare names, `triforce/<base>.<ns>.json`.
pub fn namespace_file(base: &str, ns: Option<&str>) -> String {
    match ns {
        Some(ns) => format!("triforce/{base}.{ns}.json"),
        None => format!("triforce/{base}.json"),
    }
}

/// '1:0x44', '0:0x77:cave': the `triforce/chain_hp.json` key format (`triforce.chain_hp.build_profile` writes it).
pub fn room_key(location: MapLocation) -> String {
    format!(
        "{}:0x{:02x}{}",
        location.level,
        location.value,
        if location.in_cave { ":cave" } else { "" }
    )
}

/// The keys of a route's task (`specialists/<route>/<family>.yaml`) a chain of that route takes over the family's
/// own task in **every** slot ([`GameData::chain_specialist`]; round 40, the fresh generation): only the observation
/// switches. Older networks read neither generation block, so those switches leave them as they were; every rule of
/// play stays the family's own task's, as today's teams are chained. One switch changes columns every network reads:
/// `ganon_masked` (2.0.4.0, `specialists/d3first/ganon.yaml`), so on a d3first chain any network in Ganon's slot sees
/// invisible Ganon masked; one trained with it off (no schema 12 network loads on schema 13's code: none today) needs
/// its own config (`--specialist-config`) to be chained as it trained.
pub const CHAIN_FROM_ROUTE_TASK: [&str; 1] = ["obs"];

/// The keys a chain takes from the route's task in a slot whose network was **trained on it** (round 40: a network
/// that reads the generation's switched blocks, `runner.switched_reads`): every key the chain reads from the acting
/// family's config, so play matches training. `obs`: the inputs. `items`: the masks (BOMB's mode and `bomb_catch`,
/// CANDLE, every kind's switch), set every step. `clips`: `enabled` offers CLIP in the session every step (its
/// `off_share` is training's alone). `reward`: its terms only score a chain that records rewards, but its target
/// switches (`item_targets`, `heal_targets`, `drops_first`...) shape the `target` observation's wavefront, the
/// ledger's wall-grant rule and the aimless score. `max_steps` and `no_progress_steps`: the room's step budget and its
/// quiet-step cutoff, as the episode had them. `one_room`: a fresh observation (history reset) on every room entry.
/// The rest stays the family's own and is never read by a chain: `rooms` (only a reward track's), `success`,
/// `endings`, `drops_left_narrow`, `drops_left_bag`, `drops_left_far`, `drops_left_price`, `no_damage_steps`, `no_damage_frames` (the chain has its own stall rule), `start_states`,
/// `state_routes`, `route`, `ram_randomization`, `curriculum`, `harvested_*`, `demos`, `warm_start`, `notes`.
pub const TRAINED_FROM_ROUTE_TASK: [&str; 7] =
    ["obs", "items", "clips", "reward", "max_steps", "no_progress_steps", "one_room"];

/// A family's chain configs on a route with a task for it ([`GameData::chain_specialist`]).
#[derive(Clone, Debug)]
pub struct ChainConfigs {
    /// Its own task with the route task's [`CHAIN_FROM_ROUTE_TASK`] keys: any slot.
    pub every: Arc<SpecialistConfig>,
    /// Its own task with the route task's [`TRAINED_FROM_ROUTE_TASK`] keys: a slot whose network trained on it.
    pub trained: Arc<SpecialistConfig>,
    /// The route task's `rooms:` (the family's own where it names none). A route's task may list rooms beyond the
    /// family's: the rooms only that route's own game.yaml entries tag with the family (`hundred`'s 2:0x4f), so the
    /// family's file, which every other route's task reads, stays as it is ([`GameData::cross_check`]).
    pub rooms: Vec<MapLocation>,
}

/// `own` with `keys` taken from `task` (the route's task, merged; a key the task leaves out: its default).
fn overlay(
    own: &Arc<SpecialistConfig>,
    task: &serde_yaml_ng::Value,
    keys: &[&str],
    path: &Path,
    map: &GameMap,
) -> Result<Arc<SpecialistConfig>, ConfigError> {
    let mut value = own.to_json();
    let fields = value.as_object_mut().expect("a config is an object");
    for key in keys {
        match task.get(key) {
            Some(v) => {
                let v = serde_json::to_value(v).map_err(|e| ConfigError(format!("{}: {key}: {e}", path.display())))?;
                fields.insert((*key).to_owned(), v);
            }
            None => {
                fields.remove(*key);
            }
        }
    }
    let chained =
        SpecialistConfig::from_json(value, Some(map)).map_err(|e| ConfigError(format!("{}: {}", path.display(), e.0)))?;
    Ok(if chained == **own { own.clone() } else { Arc::new(chained) })
}

/// [`GameData::chain_specialists`]: per route with a folder of tasks under `specialists/`, each of its families'
/// [`ChainConfigs`].
fn chain_specialists(
    root: &Path,
    map: &GameMap,
    specialists: &IndexMap<String, Arc<SpecialistConfig>>,
) -> Result<HashMap<String, IndexMap<String, ChainConfigs>>, ConfigError> {
    let mut out = HashMap::new();
    for route in map.routes.keys() {
        let mut configs = IndexMap::new();
        for (family, own) in specialists {
            let path = root.join("specialists").join(route).join(format!("{family}.yaml"));
            if !path.is_file() {
                continue;
            }
            let task = task_value(&path, &mut Vec::new())?;
            let every = overlay(own, &task, &CHAIN_FROM_ROUTE_TASK, &path, map)?;
            let trained = overlay(own, &task, &TRAINED_FROM_ROUTE_TASK, &path, map)?;
            let rooms = match task.get("rooms") {
                Some(_) => overlay(own, &task, &["rooms"], &path, map)?.rooms.clone(),
                None => own.rooms.clone(),
            };
            configs.insert(family.clone(), ChainConfigs { every, trained, rooms });
        }
        if !configs.is_empty() {
            out.insert(route.clone(), configs);
        }
    }
    Ok(out)
}

/// `triforce/entry_rule.<ns>.json`: `{"doors": [{"level", "room", "facing", "inside", "planned", "others": [...],
/// "edge_cells": [...], "chase_targets": [[x, y], ...], "chase_timers": [...]}, ...]}` (`inside`: up a stair or out of
/// a cave, `zelda::room_entry::enters_inside`; other keys say where each value came from).
fn parse_entry_rule(text: &str, rel: &str) -> Result<EntryRule, ConfigError> {
    let bad = |what: &str| ConfigError(format!("{rel}: {what}"));
    let value: serde_json::Value = serde_json::from_str(text).map_err(|e| bad(&e.to_string()))?;
    let byte = |v: &serde_json::Value, what: &str| -> Result<u8, ConfigError> {
        v.as_u64().and_then(|n| u8::try_from(n).ok()).ok_or_else(|| bad(&format!("{what}: not a byte: {v}")))
    };
    let bytes = |v: &serde_json::Value, what: &str| -> Result<Vec<u8>, ConfigError> {
        v.as_array().map_or(Ok(Vec::new()), |a| a.iter().map(|b| byte(b, what)).collect())
    };
    let mut out = Vec::new();
    for door in value.get("doors").and_then(|d| d.as_array()).ok_or_else(|| bad("no doors list"))? {
        let key = (
            byte(&door["level"], "level")?,
            byte(&door["room"], "room")?,
            byte(&door["facing"], "facing")?,
            door["inside"].as_bool().unwrap_or(false),
        );
        let rule = DoorRule {
            planned: byte(&door["planned"], "planned")?,
            others: bytes(&door["others"], "others")?,
            edge_cells: bytes(&door["edge_cells"], "edge_cells")?,
            chase_targets: door["chase_targets"]
                .as_array()
                .map_or(Ok(Vec::new()), |a| {
                    a.iter()
                        .map(|t| match bytes(t, "chase_targets")?.as_slice() {
                            &[x, y] => Ok((x, y)),
                            _ => Err(bad(&format!("a chase target is [x, y]: {t}"))),
                        })
                        .collect()
                })?,
            chase_timers: bytes(&door["chase_timers"], "chase_timers")?,
        };
        let cycles: Vec<u8> = std::iter::once(rule.planned).chain(rule.others.iter().copied()).collect();
        if cycles.iter().any(|&c| c >= zelda::room_entry::SPAWN_CYCLE_LENGTH)
            || rule.others.contains(&rule.planned)
            || rule.chase_timers.iter().any(|&t| t > 7)
        {
            return Err(bad(&format!("not a value the game holds at {key:?}: {door}")));
        }
        out.push((key, rule));
    }
    Ok(EntryRule::new(out))
}

impl GameData {
    /// Loads everything under `root` and validates it.
    pub fn load(root: &Path) -> Result<Arc<GameData>, ConfigError> {
        let read = |rel: &str| {
            std::fs::read_to_string(root.join(rel))
                .map_err(|e| ConfigError(format!("{}: {e}", root.join(rel).display())))
        };
        let routes_text = read("triforce/routes.yaml")?;
        let map = GameMap::from_yaml(&read("triforce/game.yaml")?, &routes_text)
            .map_err(|e| ConfigError(format!("triforce/game.yaml / routes.yaml: {e}")))?;
        let families = parse_families(&routes_text)?;
        let mut namespaces: Vec<&str> = map.namespaces.values().map(String::as_str).collect();
        namespaces.sort_unstable();
        namespaces.dedup();
        let mut chain_hp: HashMap<String, Vec<f64>> = HashMap::new();
        let mut arrival_tables = HashMap::new();
        for ns in std::iter::once(None).chain(namespaces.iter().copied().map(Some)) {
            let rel = namespace_file("chain_hp", ns);
            if !root.join(&rel).exists() {
                continue;
            }
            let text = read(&rel)?;
            let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| ConfigError(format!("{rel}: {e}")))?;
            if value.get("doors").is_some() {
                arrival_tables.insert(ns.unwrap_or("").to_owned(), Arc::new(ArrivalTable::parse(value, &rel)?));
                continue;
            }
            let profile: HashMap<String, Vec<f64>> =
                serde_json::from_value(value).map_err(|e| ConfigError(format!("{rel}: {e}")))?;
            chain_hp.extend(profile.into_iter().map(|(k, v)| match ns {
                Some(ns) => (format!("{ns}:{k}"), v),
                None => (k, v),
            }));
        }
        let mut heart_values = None;
        let mut namespace_heart_values = HashMap::new();
        for ns in std::iter::once(None).chain(namespaces.iter().copied().map(Some)) {
            let rel = namespace_file("heart_value", ns);
            if !root.join(&rel).exists() {
                continue;
            }
            let mut values = HeartValues::parse(&read(&rel)?)?;
            if map.routes.contains_key(&values.route) && map.namespace(&values.route) != ns {
                return err(format!(
                    "{rel}: fitted for route {:?}, whose start states are not in this file's namespace",
                    values.route
                ));
            }
            values.routes = values.prices(&map);
            match ns {
                None => heart_values = Some(Arc::new(values)),
                Some(ns) => {
                    namespace_heart_values.insert(ns.to_owned(), Arc::new(values));
                }
            }
        }
        let mut names: Vec<String> = std::fs::read_dir(root.join("specialists"))
            .map_err(|e| ConfigError(format!("specialists/: {e}")))?
            .filter_map(Result::ok)
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                n.strip_suffix(".yaml").map(str::to_owned)
            })
            .collect();
        names.sort();
        let mut specialists = IndexMap::new();
        for name in names {
            let rel = format!("specialists/{name}.yaml");
            let config = SpecialistConfig::from_yaml(&read(&rel)?, &rel, Some(&map))?;
            if config.name != name {
                return err(format!("{rel}: name: declares name {:?}", config.name));
            }
            specialists.insert(name, Arc::new(config));
        }
        let chain_specialists = chain_specialists(root, &map, &specialists)?;
        let mut entry_rules = HashMap::new();
        for ns in std::iter::once(None).chain(namespaces.iter().copied().map(Some)) {
            let rel = namespace_file("entry_rule", ns);
            if root.join(&rel).exists() {
                entry_rules.insert(ns.unwrap_or("").to_owned(), Arc::new(parse_entry_rule(&read(&rel)?, &rel)?));
            }
        }
        let drop_states = if root.join(DROP_STATE_FILE).exists() {
            Some(Arc::new(crate::start_states::DropStates::parse(&read(DROP_STATE_FILE)?, DROP_STATE_FILE)?))
        } else {
            None
        };
        let data = GameData {
            root: root.to_path_buf(),
            map: Arc::new(map),
            families,
            chain_hp,
            arrival_tables,
            heart_values,
            namespace_heart_values,
            specialists,
            chain_specialists,
            states_dir: root.join(STATES_DIR),
            trajectories_dir: paths::data_dir("trajectories", &root.join("trajectories")),
            entry_rules,
            drop_states,
        };
        data.cross_check()?;
        Ok(Arc::new(data))
    }

    /// Configs == game.yaml tags == routes.yaml families; every route step's room is tagged with its specialist.
    /// A route whose own task for a family lists rooms beyond the family's ([`ChainConfigs::rooms`]) keeps the rooms
    /// only its own game.yaml entries tag: that task lists the family's rooms and the route's, and the family's file
    /// does not list them (so no other route's task changes when one route adds a room).
    /// `triforce/heart_value.json` is not checked here but where a specialist is handed out ([`Self::specialist`]):
    /// after a route change the data, the route and the fitter (`python -m triforce.heart_value`, which reads the
    /// route through this) must still load to refit it (round 26).
    fn cross_check(&self) -> Result<(), ConfigError> {
        let mut families: Vec<&String> = self.families.keys().collect();
        families.sort();
        let configs: Vec<&String> = self.specialists.keys().collect();
        if families != configs {
            return err(format!(
                "routes.yaml: families: {families:?} != specialists/*.yaml {configs:?}"
            ));
        }
        for (name, config) in &self.specialists {
            self.chain_hp_in(config, false)?;
            let rooms: BTreeSet<MapLocation> = config.rooms.iter().copied().collect();
            // The rooms any route plays with the tag (a route's own game.yaml rooms included, phase X), but the
            // rooms a route tags that its own task lists beyond the family's: those are that task's to list. (A
            // route's task is not otherwise held to its rooms, as it never was: `d3first`'s files are read as before.)
            let shared: BTreeSet<MapLocation> = self.map.rooms_for_specialist(name).into_iter().collect();
            let mut tagged = shared.clone();
            // What to say of a room only one route tags that no file lists: where it belongs, and whether the route's
            // own task is there at all (a copy of the data with the families' files alone lacks it).
            let mut unlisted = String::new();
            for route in self.map.routes.keys() {
                let task = self.chain_specialists.get(route).and_then(|tasks| tasks.get(name));
                let own: &[MapLocation] = task.map_or(&[], |task| &task.rooms);
                for room in self.map.for_route(route).rooms_for_specialist(name) {
                    if !rooms.contains(&room) && own.contains(&room) {
                        continue;
                    }
                    if !rooms.contains(&room) && !shared.contains(&room) && tagged.insert(room) {
                        let file = format!("specialists/{route}/{name}.yaml");
                        let state = if task.is_some() { "does not list it" } else { "is missing" };
                        unlisted.push_str(&format!(
                            "; {room} is tagged only in {route}'s own game.yaml rooms: it belongs in that route's own \
                             task, {file} (the family's rooms and this one), which {state}"
                        ));
                    }
                    tagged.insert(room);
                }
            }
            if rooms != tagged {
                return err(format!(
                    "specialists/{name}.yaml: rooms: {} != game.yaml rooms tagged `specialist: {name}` {}{unlisted}",
                    fmt_rooms(&rooms),
                    fmt_rooms(&tagged)
                ));
            }
            let family: BTreeSet<MapLocation> = self.families[name].iter().copied().collect();
            if rooms != family {
                return err(format!(
                    "specialists/{name}.yaml: rooms: {} != routes.yaml families.{name} {}",
                    fmt_rooms(&rooms),
                    fmt_rooms(&family)
                ));
            }
        }
        for (route, steps) in &self.map.routes {
            // A `terminal` step's room is only entered (the run ends there): it needs no family yet.
            for (i, step) in steps.iter().enumerate().filter(|(_, s)| s.exit != "terminal") {
                let location = step.location();
                let tag = self.map.for_route(route).get(location).and_then(|r| r.specialist.as_deref());
                let Some(tag) = tag else {
                    return err(format!(
                        "routes.yaml: {route}[{i}]: room {location} has no specialist: tag in game.yaml"
                    ));
                };
                if let Some(named) = &step.specialist
                    && named != tag
                {
                    return err(format!(
                        "routes.yaml: {route}[{i}]: specialist {named:?} but game.yaml tags {location} {tag:?}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// The bundled checkout's data (`repo_root()`).
    pub fn load_default() -> Result<Arc<GameData>, ConfigError> {
        GameData::load(&repo_root())
    }

    /// A specialist by name, or a config loaded from a `.yaml` path ([`Self::check_config`]: the tables of the bare
    /// names it draws; a route namespace's are checked where its states are drawn, [`Self::check_draws`]).
    pub fn specialist(&self, name_or_path: &str) -> Result<Arc<SpecialistConfig>, ConfigError> {
        if let Some(config) = self.specialists.get(name_or_path) {
            self.check_config(config)?;
            return Ok(config.clone());
        }
        if name_or_path.ends_with(".yaml") && Path::new(name_or_path).exists() {
            let config = SpecialistConfig::from_file(Path::new(name_or_path), Some(&self.map))?;
            self.check_config(&config)?;
            return Ok(Arc::new(config));
        }
        let known: Vec<&String> = self.specialists.keys().collect();
        err(format!(
            "No specialist config specialists/{name_or_path}.yaml; known: {known:?}"
        ))
    }

    /// The config a chain of `route` plays `family` with (round 40, the fresh generation): the family's own task
    /// (`specialists/<family>.yaml`: its items and masks, rewards, clips and budgets, every rule of play, as today's
    /// teams were chained with) with, where the route has a task for the family (`specialists/<route>/<family>.yaml`),
    /// that task's [`CHAIN_FROM_ROUTE_TASK`] keys (the observation switches), or with `trained` (a slot whose network
    /// trained on the route's task) its [`TRAINED_FROM_ROUTE_TASK`] keys: the inputs and every rule the chain applies.
    pub fn chain_specialist(
        &self,
        family: &str,
        route: &str,
        trained: bool,
    ) -> Result<Arc<SpecialistConfig>, ConfigError> {
        match self.chain_specialists.get(route).and_then(|configs| configs.get(family)) {
            Some(configs) => {
                let config = if trained { &configs.trained } else { &configs.every };
                self.check_config(config)?;
                Ok(config.clone())
            }
            None => self.specialist(family),
        }
    }

    /// Hearts chain runs entered `location` with on the routes of state namespace `ns` (None: bare names; empty
    /// when unknown), in a table of the old format (by room).
    pub fn chain_profile(&self, ns: Option<&str>, location: MapLocation) -> Option<&[f64]> {
        self.chain_hp.get(&chain_key(ns, location)).map(Vec::as_slice)
    }

    /// What a seed reset from the start state `name` (namespace `ns`, room `location`) may draw from the fitted
    /// table: the arrivals of the state's door (its room, side and route visit) where the namespace's table is keyed
    /// by door ([`ArrivalTable`]; None for a door it lacks, or a name that is no door's: the game start), else an old
    /// table's hearts for the room. A task that names the model its arrivals come from (`from`, its `arrivals_from`)
    /// draws only from a table fitted from that model: before the refit (no table keyed by door in the namespace)
    /// it draws nothing from the table, and its `hp` and `bombs` draws stand ([`Self::check_chain_hp`]).
    pub fn arrivals(
        &self,
        ns: Option<&str>,
        name: &str,
        location: MapLocation,
        from: Option<&str>,
    ) -> Option<crate::start_states::Arrivals<'_>> {
        use crate::start_states::{Arrivals, StateName};
        match self.arrival_tables.get(ns.unwrap_or("")) {
            Some(table) if from.is_none_or(|model| table.model.as_deref() == Some(model)) => {
                let door = table.doors.get(&StateName::parse(name)?.stem())?;
                Some(Arrivals { hearts: &door.hearts, bombs: Some(&door.bombs) })
            }
            Some(_) => None,
            None if from.is_some() => None,
            None => self.chain_profile(ns, location).map(|hearts| Arrivals { hearts, bombs: None }),
        }
    }

    /// The reset rule of starts in namespace `ns` (None: bare names; None when the namespace has no `entry_rule`
    /// file: its starts keep the uniform spawn draw).
    pub fn entry_rule(&self, ns: Option<&str>) -> Option<Arc<EntryRule>> {
        self.entry_rules.get(ns.unwrap_or("")).cloned()
    }

    /// The route a start state in namespace `ns` plays for `config` (phase X): the family's `route:` when its states
    /// are in that namespace, else (a namespace) its first route; for bare names the family's `route:` (None: any
    /// route with bare names, `zelda::objectives::start_route`).
    pub fn state_route<'a>(&'a self, config: &'a SpecialistConfig, ns: Option<&str>) -> Option<&'a str> {
        match config.route.as_deref() {
            Some(route) if self.map.namespace(route) == ns => Some(route),
            _ if ns.is_none() => None,
            _ => self.map.namespace_routes(ns).first().copied(),
        }
    }

    /// The state namespaces the family draws states from that need their tables: bare names when it draws them (as
    /// before phase X, whether or not states exist), with `spaced` a route's namespace once it holds states of the
    /// family.
    fn drawn_namespaces<'a>(&self, config: &'a SpecialistConfig, spaced: bool) -> Vec<Option<&'a str>> {
        let wanted = config.namespaces();
        let mut namespaces: Vec<Option<&str>> = wanted.iter().copied().filter(Option::is_none).collect();
        let spaced: Vec<&str> = if spaced { wanted.iter().copied().flatten().collect() } else { Vec::new() };
        if !spaced.is_empty() {
            let found: Vec<PathBuf> = config
                .resolve_start_states(&self.states_dir)
                .into_iter()
                .chain(config.resolve_harvested_states(&self.states_dir))
                .collect();
            for ns in spaced {
                if found.iter().any(|p| zelda::game_map::state_namespace(&p.to_string_lossy()) == Some(ns)) {
                    namespaces.push(Some(ns));
                }
            }
        }
        namespaces
    }

    /// The checks of a config as it is loaded or built (the data, a family handed out, `SpecialistConfig(...)`): the
    /// chain profile and heart table of the bare names it draws ([`Self::check_chain_hp`],
    /// [`Self::check_heart_values`]). A route namespace's tables are the draws' ([`Self::check_draws`]): phase X, a
    /// route's start states are built, explored and chained before its chains can fit them, and the family keeps
    /// loading for every other use meanwhile (the state builder, the runner, the chain, d2first's evaluations).
    pub fn check_config(&self, config: &SpecialistConfig) -> Result<(), ConfigError> {
        self.chain_hp_in(config, false)?;
        self.heart_values_in(config, false)
    }

    /// The checks of an env that draws the family's start states (training, a family evaluation): the tables of
    /// every namespace it draws from, a route's namespace's included once it holds states of the family.
    pub fn check_draws(&self, config: &SpecialistConfig) -> Result<(), ConfigError> {
        self.chain_hp_in(config, true)?;
        self.heart_values_in(config, true)
    }

    /// A config that draws from the fitted table (`ram_randomization.chain_hp` or `chain_bombs` above 0) needs, in
    /// every state namespace it draws states from (`triforce/chain_hp.json`, phase X `triforce/chain_hp.<ns>.json`), a
    /// table with at least [`MIN_CHAIN_SAMPLES`] arrivals for one of its rooms: without one every reset would
    /// silently fall back to the `hp` draw (`start_states::ram_randomization_values`). `chain_bombs` needs the table
    /// keyed by door, which holds bombs. A config that names the model its arrivals come from (`arrivals_from`)
    /// draws only from a table keyed by door that says it was fitted from that model (2.0.3.0; M22: both generations
    /// drew a table fitted from older play, and nothing said so): one of another model, or that does not say, is
    /// refused; where the namespace has no table keyed by door (before the refit: the old format, or none) nothing
    /// is drawn from it ([`Self::arrivals`]) and nothing is asked of it.
    pub fn check_chain_hp(&self, config: &SpecialistConfig) -> Result<(), ConfigError> {
        self.chain_hp_in(config, true)
    }

    fn chain_hp_in(&self, config: &SpecialistConfig, spaced: bool) -> Result<(), ConfigError> {
        let spec = &config.ram_randomization;
        let bombs = spec.chain_bombs.is_some_and(|p| p > 0.0);
        if !spec.chain_hp.is_some_and(|p| p > 0.0) && !bombs {
            return Ok(());
        }
        for ns in self.drawn_namespaces(config, spaced) {
            let file = namespace_file("chain_hp", ns);
            let table = self.arrival_tables.get(ns.unwrap_or(""));
            if let Some(named) = &config.arrivals_from {
                let Some(fitted) = table else { continue };
                if fitted.model.as_deref() != Some(named.as_str()) {
                    return err(format!(
                        "{}: arrivals_from names {named:?} as the model its arrivals come from, and {file} {}: refit it \
                         with `python -m triforce.chain_hp --model {named} ...`",
                        config.name,
                        fitted.model.as_deref().map_or_else(
                            || "does not say what it was fitted from".to_owned(),
                            |model| format!("was fitted from {model:?}")
                        )
                    ));
                }
            }
            let profiled = match table {
                Some(table) => table
                    .doors
                    .values()
                    .any(|door| door.hearts.len() >= MIN_CHAIN_SAMPLES && config.rooms.contains(&door.location)),
                None => config
                    .rooms
                    .iter()
                    .any(|room| self.chain_profile(ns, *room).is_some_and(|s| s.len() >= MIN_CHAIN_SAMPLES)),
            };
            if !profiled {
                return err(format!(
                    "{}: ram_randomization.chain_hp needs {file} profiles with at least {MIN_CHAIN_SAMPLES} arrivals for \
                     one of its rooms {} (build them with `python -m triforce.chain_hp <chain jsonl>`{}){}",
                    config.name,
                    fmt_rooms(&config.rooms.iter().copied().collect()),
                    ns.map_or(String::new(), |ns| format!(
                        " of a route of namespace {ns} that run through these rooms, `--out {}`: a route's table must \
                         cover the rooms of the states a family draws there, and one fitted from chains that end \
                         earlier on the route has none of them",
                        namespace_file("chain_hp", Some(ns))
                    )),
                    ns.map_or(String::new(), |_| " or train on the other routes' states only (`state_routes:`)".into())
                ));
            }
            if bombs && table.is_none() {
                return err(format!(
                    "{}: ram_randomization.chain_bombs needs {file} keyed by door with each arrival's bombs; it is of \
                     the old format (hearts by room): refit it with `python -m triforce.chain_hp --model NAME ...`",
                    config.name
                ));
            }
        }
        Ok(())
    }

    /// A config whose `reward.heart_value` reads the table needs, for every state namespace it draws states from
    /// (phase X), that namespace's table (`triforce/heart_value.json`, `triforce/heart_value.<ns>.json`) fitted for
    /// the route it names as that route stands now ([`HeartValues::check`]), and that route the one the family's
    /// states there play ([`Self::state_route`]; bare names: the family's `route:` or the default) or one extending
    /// it ([`HeartValues::prices`]).
    pub fn check_heart_values(&self, config: &SpecialistConfig) -> Result<(), ConfigError> {
        self.heart_values_in(config, true)
    }

    fn heart_values_in(&self, config: &SpecialistConfig, spaced: bool) -> Result<(), ConfigError> {
        if !config.reward.heart_value.uses_table() {
            return Ok(());
        }
        for ns in self.drawn_namespaces(config, spaced) {
            let route = self.state_route(config, ns).unwrap_or(zelda::game_map::DEFAULT_ROUTE);
            let file = namespace_file("heart_value", ns);
            let values = match ns {
                None => self.heart_values.as_ref(),
                Some(ns) => self.namespace_heart_values.get(ns),
            };
            let Some(values) = values else {
                return err(format!(
                    "{}: reward.heart_value needs {file} (fit it with `python -m triforce.heart_value <chain jsonl>... \
                     --route {route}`{})",
                    config.name,
                    ns.map_or(String::new(), |_| ", or train on the other routes' states only: `state_routes:`".into())
                ));
            };
            let Some(fitted) = self.map.routes.get(&values.route) else {
                return err(format!(
                    "{}: reward.heart_value: {file} is fitted for route {:?}, which routes.yaml lacks: refit it with \
                     `python -m triforce.heart_value <chain jsonl>... --route <route>`",
                    config.name, values.route
                ));
            };
            values.check(fitted, &self.map.visits[&values.route])?;
            if !values.routes.iter().any(|r| r == route) {
                return err(format!(
                    "{}: reward.heart_value: {file} is fitted for route {:?}, which neither is nor extends the \
                     family's {route:?}",
                    config.name, values.route
                ));
            }
        }
        Ok(())
    }

    /// The table that prices hearts for `config` on `route` (the table of the route's state namespace; None when
    /// its `reward.heart_value` reads no table or the table prices another route: [`HeartValues::prices`]).
    pub fn heart_values_for(&self, config: &SpecialistConfig, route: &str) -> Option<&HeartValues> {
        let values = match self.map.namespace(route) {
            None => self.heart_values.as_deref()?,
            Some(ns) => self.namespace_heart_values.get(ns)?.as_ref(),
        };
        (config.reward.heart_value.uses_table() && values.routes.iter().any(|r| r == route)).then_some(values)
    }

    /// The specialist tagged on a room (the game.yaml rooms every route plays alike).
    pub fn specialist_for(&self, location: MapLocation) -> Option<&str> {
        self.map.get(location)?.specialist.as_deref()
    }

    /// The specialist tagged on a room as `route` plays it (its own game.yaml rooms over the others, phase X).
    pub fn route_specialist_for(&self, route: &str, location: MapLocation) -> Option<&str> {
        self.map.for_route(route).get(location)?.specialist.as_deref()
    }
}

fn fmt_rooms(rooms: &BTreeSet<MapLocation>) -> String {
    let v: Vec<String> = rooms.iter().map(|r| format_room(*r)).collect();
    format!("[{}]", v.join(", "))
}

fn parse_families(routes_text: &str) -> Result<IndexMap<String, Vec<MapLocation>>, ConfigError> {
    #[derive(Deserialize)]
    struct Doc {
        #[serde(default)]
        families: IndexMap<String, Vec<RoomSpec>>,
    }
    let doc: Doc = serde_yaml_ng::from_str(routes_text)
        .map_err(|e| ConfigError(format!("triforce/routes.yaml: {e}")))?;
    doc.families
        .into_iter()
        .map(|(name, rooms)| {
            let rooms = rooms
                .iter()
                .map(|r| {
                    r.parse()
                        .map_err(|e| ConfigError(format!("routes.yaml: families.{name}: {e}")))
                })
                .collect::<Result<_, _>>()?;
            Ok((name, rooms))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal(extra: &str) -> Result<SpecialistConfig, ConfigError> {
        let text = format!("name: t\nrooms: ['(1, 0x73)']\nsuccess: [exit-correct]\n{extra}");
        SpecialistConfig::from_yaml(&text, "t.yaml", Some(&GameMap::builtin()))
    }

    /// `harvested_snapshot` (2.0.3.0): a snapshot's name reads `<store>/data/harvested/<name>/<family>`; a path is
    /// `harvested_states`, not with it; `current` (the pointer file), `.`, `..`, a path or an empty name is refused.
    #[test]
    fn harvested_snapshot_names_a_store_snapshot() {
        let states = Path::new("/nowhere/states");
        let named = minimal("harvested_snapshot: 261207-gen3t\n").unwrap();
        assert_eq!(named.harvested_dir(states), paths::snapshot_dir("harvested", "261207-gen3t").join("t"));
        assert_eq!(minimal("harvested_states: /h/t\n").unwrap().harvested_dir(states), PathBuf::from("/h/t"));
        for bad in ["current", "'.'", "'..'", "a/b", "''", "'a b'"] {
            let error = minimal(&format!("harvested_snapshot: {bad}\n")).err();
            assert!(error.is_some_and(|e| e.to_string().contains("harvested_snapshot")), "{bad} should be refused");
        }
        let both = minimal("harvested_snapshot: s\nharvested_states: /h/t\n").err().map(|e| e.to_string());
        assert!(both.is_some_and(|e| e.contains("not with harvested_states")));
    }

    /// `ram_randomization.room_kills` (round 24): dungeon rooms only, a range 0-14, a share in [0, 1].
    #[test]
    fn room_kills_parse_and_reject_bad_rooms() {
        let c = minimal("ram_randomization: {room_kills: {'(5, 0x05)': [1, 5]}, room_kills_share: 0.5}\n").unwrap();
        assert_eq!(c.ram_randomization.staged_rooms(None), [((5, 0x05), (1, 5))]);
        assert_eq!(c.ram_randomization.staged_rooms(Some("E")), [((5, 0x05), (1, 5))], "a key without a side: every entry");
        for (bad, why) in [
            ("{room_kills: {'(0, 0x77)': [1, 2]}}", "dungeon rooms"),
            ("{room_kills: {'(5, 0x05)': [3, 2]}}", "0 <= lo <= hi <= 14"),
            ("{room_kills: {'(5, 0x05)': [1, 15]}}", "0 <= lo <= hi <= 14"),
            ("{room_kills: {'5:0x05': [1, 2]}}", "Bad room"),
            ("{room_kills_share: 2}", "probability"),
            ("{drop_bombs: 2}", "probability"),
        ] {
            let e = minimal(&format!("ram_randomization: {bad}\n")).unwrap_err().0;
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    /// 2.0.3.0 (the owner, Dec 4): `ram_randomization.planted_clock` lists dungeon rooms without a side, its share a
    /// probability; a room not listed plants nothing.
    #[test]
    fn planted_clock_parses_and_refuses_bad_rooms() {
        let c = minimal("ram_randomization: {planted_clock: {share: 0.075, rooms: ['(6, 0x38)', '(7, 0x0d)']}}\n")
            .unwrap();
        let at = |level, room| MapLocation::new(level, room, false);
        assert_eq!(c.ram_randomization.planted_clock_at(at(6, 0x38)), Some(0.075));
        assert_eq!(c.ram_randomization.planted_clock_at(at(7, 0x0d)), Some(0.075));
        assert_eq!(c.ram_randomization.planted_clock_at(at(6, 0x3a)), None);
        assert_eq!(minimal("").unwrap().ram_randomization.planted_clock_at(at(6, 0x38)), None);
        for (bad, why) in [
            ("{share: 2, rooms: ['(6, 0x38)']}", "probability"),
            ("{share: 0.1, rooms: ['(0, 0x77)']}", "dungeon room"),
            ("{share: 0.1, rooms: ['(6, 0x38, W)']}", "without a side"),
            ("{share: 0.1, rooms: ['6:0x38']}", "Bad room"),
            ("{share: 0.1, rooms: [], when: 3}", "unknown field"),
        ] {
            let e = minimal(&format!("ram_randomization: {{planted_clock: {bad}}}\n")).unwrap_err().0;
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    /// 2.0.3.0 (the owner, Dec 3: "staged kills are off by default, kept only where a from-scratch teacher can't learn
    /// the room otherwise, with the evidence written down"): under `room_kills_need_evidence` a staged room is refused
    /// without a `room_kills_evidence` entry of its key, and the entry must cite the run or job that showed it; a
    /// family's own file, not held to the switch, loads as it always did.
    #[test]
    fn staged_kills_need_their_evidence_where_the_generation_says_so() {
        let staged = "room_kills: {'(7, 0x49)': [1, 5], '(7, 0x1a)': [1, 5]}";
        assert!(minimal(&format!("ram_randomization: {{{staged}}}\n")).is_ok(), "no switch: the families' files");
        let need = |rest: &str| {
            minimal(&format!("ram_randomization: {{room_kills_need_evidence: true, {staged}{rest}}}\n"))
        };
        let e = need("").unwrap_err().0;
        assert!(e.contains("room_kills") && e.contains("room_kills_evidence") && e.contains("off by default"), "{e}");
        let one = ", room_kills_evidence: {'(7, 0x49)': 'gen3-goriya/s1 ended 7x49 at 0.02 after 20M steps'}";
        let e = need(one).unwrap_err().0;
        assert!(e.contains("(7, 0x1a)"), "the other room has none: {e}");
        let both = ", room_kills_evidence: {'(7, 0x49)': 'gen3-goriya/s1 ended 7x49 at 0.02', '(7, 0x1a)': 'job #4012'}";
        let c = need(both).unwrap();
        assert_eq!(c.ram_randomization.staged_rooms(None).len(), 2);
        for (bad, why) in [
            (", room_kills_evidence: {'(7, 0x49)': 'the room is hard', '(7, 0x1a)': 'job #4012'}", "name the run"),
            (", room_kills_evidence: {'(7, 0x49)': 'see docs/lab.md', '(7, 0x1a)': 'job #4012'}", "name the run"),
            (
                ", room_kills_evidence: {'(7, 0x49)': 'a/b', '(7, 0x1a)': '#1', '(7, 0x1b)': 'a/b'}",
                "no `room_kills` entry",
            ),
        ] {
            let e = need(bad).unwrap_err().0;
            assert!(e.contains(why), "{bad}: {e}");
        }
        // The switch alone refuses nothing; a config without staged rooms serializes without the new keys.
        let off = minimal("ram_randomization: {room_kills_need_evidence: true}\n").unwrap();
        assert!(off.ram_randomization.room_kills.is_empty());
        let plain = minimal("ram_randomization: {hp: [0.15, max]}\n").unwrap().to_json();
        for key in ["room_kills_need_evidence", "room_kills_evidence", "reasons", "chain_bombs", "fallback_doors"] {
            assert!(plain["ram_randomization"].get(key).is_none(), "{key} is written only when set");
        }
        assert!(plain.get("arrivals_from").is_none());
        // A declared fallback door says why it keeps the old draws.
        let declared = minimal("ram_randomization: {fallback_doors: {'9_*': 'Dungeon 9: another route there'}}\n");
        assert_eq!(declared.unwrap().ram_randomization.fallback_doors.len(), 1);
        let e = minimal("ram_randomization: {fallback_doors: {'9_*': ' '}}\n").unwrap_err().0;
        assert!(e.contains("fallback_doors"), "{e}");
    }

    #[test]
    fn a_measurement_is_a_run_or_a_job() {
        let cited =
            ["gen3-goriya/s1: 7x49 0.02", "(gen2-walkers/s1-it000250)", "queue job #3378, 300 runs", "`gen1-one/c1-768`."];
        for text in cited {
            assert!(cites_measurement(text), "{text}");
        }
        let not_cited =
            ["", "hard room", "round26.md", "docs/experiments/round26.md", "docs/lab.md", "# 12", "7/8 runs", "#"];
        for text in not_cited {
            assert!(!cites_measurement(text), "{text}");
        }
    }

    /// `room_kills: null` in a file that extends another takes the base's staged rooms away (a mapping would be
    /// merged key by key and keep them); the file's own entries, set after it, stand.
    #[test]
    fn a_null_clears_the_staged_rooms_of_the_files_before_it() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.path().join(name), text).unwrap();
        write(
            "family.yaml",
            "name: t\nrooms: ['(1, 0x73)']\nsuccess: [exit-correct]\n\
             ram_randomization: {hp: [0.15, max], room_kills: {'(7, 0x49)': [1, 5]}, room_kills_share: 0.5}\n",
        );
        write(
            "_generation.yaml",
            "ram_randomization: {room_kills: null, room_kills_share: null, room_kills_need_evidence: true}\n",
        );
        write("off.yaml", "extends: [family.yaml, _generation.yaml]\n");
        write("merged.yaml", "extends: family.yaml\nram_randomization: {room_kills: {}}\n");
        write(
            "kept.yaml",
            "extends: [family.yaml, _generation.yaml]\n\
             ram_randomization: {room_kills: {'(7, 0x1a)': [1, 2]}, room_kills_evidence: {'(7, 0x1a)': 'job #7'}}\n",
        );
        let load = |name: &str| SpecialistConfig::from_file(&dir.path().join(name), Some(&GameMap::builtin())).unwrap();
        let off = load("off.yaml").ram_randomization;
        assert!(off.room_kills.is_empty() && off.room_kills_share.is_none() && off.room_kills_need_evidence);
        assert!(off.hp.is_some(), "the rest of the family's draws stay");
        assert_eq!(load("merged.yaml").ram_randomization.room_kills.len(), 1, "an empty mapping keeps the base's");
        let kept = load("kept.yaml").ram_randomization;
        assert_eq!(kept.staged_rooms(None), [((7, 0x1a), (1, 2))]);
    }

    /// `drops_left_narrow` (Dec 25, the narrowed `drops-left`): off unless named and absent from the JSON (the pinned
    /// task hashes) while off; on, only beside a `drops-left` ending, and written. A per-task overlay over a family
    /// that names no `drops-left` (goriya, boss-digdogger) turns both on in one file, its `endings` merged with the
    /// family's own.
    #[test]
    fn drops_left_narrow_is_off_unless_named_and_needs_the_ending() {
        let off = minimal("").unwrap();
        assert!(!off.drops_left_narrow && off.to_json().get("drops_left_narrow").is_none());
        assert!(!minimal("drops_left_narrow: false").unwrap().drops_left_narrow);
        let e = minimal("drops_left_narrow: true").unwrap_err().0;
        assert!(e.contains("drops_left_narrow") && e.contains("drops-left"), "{e}");
        assert!(minimal("drops_left_narrow: maybe\nendings: {drops-left: soft-failure}").is_err());
        let on = minimal("drops_left_narrow: true\nendings: {drops-left: soft-failure}").unwrap();
        assert!(on.drops_left_narrow);
        assert_eq!(on.to_json()["drops_left_narrow"], serde_json::json!(true));
        // Its number and the price one bomb above it: absent at their defaults, refused without the narrowed ending.
        assert_eq!(on.narrow_drops(), Some(NarrowDrops { bag: 4, far: None }));
        assert!(on.to_json().get("drops_left_bag").is_none() && on.to_json().get("drops_left_far").is_none() && on.to_json().get("drops_left_price").is_none());
        let to_5 = "drops_left_narrow: true\nendings: {drops-left: soft-failure}\ndrops_left_bag: 5\ndrops_left_far: 12\ndrops_left_price: 3";
        let to_5 = minimal(to_5).unwrap();
        assert_eq!((to_5.narrow_drops(), to_5.drops_left_price), (Some(NarrowDrops { bag: 5, far: Some(12) }), 3.0));
        assert_eq!((off.narrow_drops(), off.drops_left_bag), (None, 4));
        for (bad, key) in [
            ("drops_left_bag: 5", "drops_left_bag"),
            ("drops_left_narrow: true\nendings: {drops-left: soft-failure}\ndrops_left_bag: 16", "drops_left_bag"),
            ("drops_left_price: 3", "drops_left_price"),
            ("drops_left_far: 12", "drops_left_far"),
        ] {
            assert!(minimal(bad).unwrap_err().0.contains(key), "{bad}");
        }
        assert_eq!(SpecialistConfig::from_json(on.to_json(), Some(&GameMap::builtin())).unwrap(), on);

        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.path().join(name), text).unwrap();
        write("family.yaml", "name: t\nrooms: ['(1, 0x73)']\nsuccess: [exit-correct]\nendings: {exit-wrong: hard-failure}\n");
        let family = dir.path().join("family.yaml");
        // As `ppo_tasks.py --set 'goriya={"endings": {"drops-left": "soft-failure"}, "drops_left_narrow": true}'`
        // writes it (yaml.safe_dump, the family's file by its absolute path).
        write(
            "overlay.yaml",
            &format!(
                "drops_left_narrow: true\nendings:\n  drops-left: soft-failure\nextends: {}\n",
                family.display()
            ),
        );
        write("narrow-only.yaml", &format!("drops_left_narrow: true\nextends: {}\n", family.display()));
        let load = |name: &str| SpecialistConfig::from_file(&dir.path().join(name), Some(&GameMap::builtin()));
        let task = load("overlay.yaml").unwrap();
        assert!(task.drops_left_narrow);
        assert_eq!(task.endings.get(DROPS_LEFT).map(String::as_str), Some(SOFT_FAILURE));
        assert_eq!(task.endings.get("exit-wrong").map(String::as_str), Some(HARD_FAILURE), "the family's own stays");
        assert!(load("narrow-only.yaml").is_err(), "the ending must be named too");
        assert!(!load("family.yaml").unwrap().drops_left_narrow);
    }

    /// `ram_randomization.reasons` names hearts and bombs draw settings only, and says something.
    #[test]
    fn reasons_name_draw_settings() {
        let c = minimal("ram_randomization: {full_hp: 0.25, reasons: {full_hp: 'Teach61: M18'}}\n").unwrap();
        assert_eq!(c.ram_randomization.reasons["full_hp"], "Teach61: M18");
        for (bad, why) in [
            ("{reasons: {help_count: 'x'}}", "no hearts or bombs draw setting"),
            ("{reasons: {hp: ' '}}", "says nothing"),
        ] {
            let e = minimal(&format!("ram_randomization: {bad}\n")).unwrap_err().0;
            assert!(e.contains(why), "{bad}: {e}");
        }
        let e = minimal("ram_randomization: {chain_bombs: 2}\n").unwrap_err().0;
        assert!(e.contains("chain_bombs") && e.contains("probability"), "{e}");
    }

    /// `ram_randomization.room_bombs` (round 39): any room, a bombs range, a share in [0, 1].
    #[test]
    fn room_bombs_parse_and_reject_bad_ranges() {
        let c = minimal("ram_randomization: {room_bombs: {'(3, 0x5b)': [8, 8]}, room_bombs_share: 0.5}\n").unwrap();
        assert_eq!(c.ram_randomization.room_bombs_at(MapLocation::new(3, 0x5b, false), None), Some((8, 8)));
        assert_eq!(c.ram_randomization.room_bombs_at(MapLocation::new(3, 0x5b, false), Some("W")), Some((8, 8)));
        assert_eq!(c.ram_randomization.room_bombs_at(MapLocation::new(3, 0x5c, false), None), None);
        for (bad, why) in [
            ("{room_bombs: {'(3, 0x5b)': [3, 2]}}", "0 <= lo <= hi <= 255"),
            ("{room_bombs: {'3:0x5b': [8, 8]}}", "Bad room"),
            ("{room_bombs_share: 2}", "probability"),
        ] {
            let e = minimal(&format!("ram_randomization: {bad}\n")).unwrap_err().0;
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    /// `ram_randomization.room_low_hearts` (2.0.3.0): a room key, a share in [0, 1], hearts in half hearts from 0.5 up,
    /// bombs 0-255; a key naming a side holds for that entry only.
    #[test]
    fn room_low_hearts_parse_and_reject_bad_entries() {
        let c = minimal("ram_randomization: {room_low_hearts: {'(7, 0x2a, W)': {share: 0.2, hearts: [0.5, 1.0], bombs: 0}}}\n")
            .unwrap();
        let at = MapLocation::new(7, 0x2a, false);
        let low = LowHearts { share: 0.2, hearts: (0.5, 1.0), bombs: 0 };
        assert_eq!(c.ram_randomization.room_low_hearts_at(at, Some("W")), Some(&low));
        assert_eq!(c.ram_randomization.room_low_hearts_at(at, Some("N")), None);
        for (bad, why) in [
            ("{'(7, 0x2a)': {share: 1.5, hearts: [0.5, 1.0], bombs: 0}}", "probability"),
            ("{'(7, 0x2a)': {share: 0.2, hearts: [0, 1.0], bombs: 0}}", "half hearts"),
            ("{'(7, 0x2a)': {share: 0.2, hearts: [0.5, 0.75], bombs: 0}}", "half hearts"),
            ("{'(7, 0x2a)': {share: 0.2, hearts: [1.0, 0.5], bombs: 0}}", "half hearts"),
            ("{'(7, 0x2a)': {share: 0.2, hearts: [0.5, 1.0], bombs: 300}}", "0-255"),
            ("{'7:0x2a': {share: 0.2, hearts: [0.5, 1.0], bombs: 0}}", "Bad room"),
        ] {
            let e = minimal(&format!("ram_randomization: {{room_low_hearts: {bad}}}\n")).unwrap_err().0;
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    /// `demos` (round 40): file names relative to the demos data folder, a weight above 0, and optionally one group
    /// name per file; absent by default, and no `groups` key in the serialized task without one.
    #[test]
    fn demos_parse_and_reject_bad_entries() {
        assert_eq!(minimal("").unwrap().demos, None);
        let c = minimal("demos: {files: [r40-d3-69-line.npz, sub/b.npz], coeff: 0.05}\n").unwrap();
        let demos = c.demos.unwrap();
        assert_eq!(demos.files, ["r40-d3-69-line.npz", "sub/b.npz"]);
        assert_eq!(demos.coeff, 0.05);
        assert_eq!(demos.groups, None);
        assert!(!serde_json::to_string(&demos).unwrap().contains("groups"));
        let c = minimal("demos: {files: [a.npz, b.npz, c.npz], coeff: 0.05, groups: [x, y, y]}\n").unwrap();
        assert_eq!(c.demos.unwrap().groups.unwrap(), ["x", "y", "y"]);
        for (bad, why) in [
            ("{files: [], coeff: 0.05}", "at least one"),
            ("{files: [/tmp/a.npz], coeff: 0.05}", "relative"),
            ("{files: [../a.npz], coeff: 0.05}", "relative"),
            ("{files: [a.npz], coeff: 0}", "above 0"),
            ("{files: [a.npz], coeff: .nan}", "above 0"),
            ("{files: [a.npz]}", "coeff"),
            ("{files: [a.npz], coeff: 0.1, weight: 2}", "unknown field"),
            ("{files: [a.npz, b.npz], coeff: 0.1, groups: [x]}", "one a file"),
            ("{files: [a.npz], coeff: 0.1, groups: ['']}", "empty"),
        ] {
            let e = minimal(&format!("demos: {bad}\n")).unwrap_err().0;
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    /// Round 40: a room key may name the side its starts enter by ('(3, 0x5b, S)': the first pass, '(3, 0x5b, W)' the
    /// last); `room_kills`, `room_bombs`, `room_bomb_counts` and `room_kill_cycle` read it, a key naming the side
    /// before one naming the room alone.
    #[test]
    fn room_keys_name_a_side() {
        assert_eq!(parse_room_key("(3, 0x5b, S)").unwrap(), (MapLocation::new(3, 0x5b, false), Some("S")));
        assert_eq!(parse_room_key("(3, 0x5b)").unwrap(), (MapLocation::new(3, 0x5b, false), None));
        assert_eq!(parse_room_key("(0, 0x77, cave)").unwrap(), (MapLocation::new(0, 0x77, true), None));
        assert!(parse_room_key("(3, 0x5b, s)").is_err() && parse_room_key("(3, 0x5b, NE)").is_err());
        let text = "ram_randomization: {room_kills: {'(3, 0x5b, W)': [2, 3], '(5, 0x05)': [1, 5]}, \
                    room_bombs: {'(3, 0x5b, W)': [8, 8], '(3, 0x5b)': [0, 1]}, \
                    room_bomb_counts: {'(3, 0x59, N)': [4, 8]}, room_kill_cycle: {'(3, 0x5b, S)': [0, 1]}}\n";
        let r = minimal(text).unwrap().ram_randomization;
        let (r5b, r59) = (MapLocation::new(3, 0x5b, false), MapLocation::new(3, 0x59, false));
        assert_eq!(r.staged_rooms(Some("W")), [((3, 0x5b), (2, 3)), ((5, 0x05), (1, 5))]);
        assert_eq!(r.staged_rooms(Some("S")), [((5, 0x05), (1, 5))], "the first pass stays full");
        assert_eq!((r.room_bombs_at(r5b, Some("W")), r.room_bombs_at(r5b, Some("S"))), (Some((8, 8)), Some((0, 1))));
        assert_eq!(r.room_bomb_counts_at(r59, Some("N")), Some(&[4, 8][..]));
        assert_eq!((r.room_bomb_counts_at(r59, Some("S")), r.room_bomb_counts_at(r59, None)), (None, None));
        assert_eq!(r.room_kill_cycle_at(r5b, Some("S")), Some(&[0, 1][..]));
        assert_eq!(r.room_kill_cycle_at(r5b, Some("W")), None);
        for (bad, why) in [
            ("{room_bomb_counts: {'(3, 0x59, N)': []}}", "non-empty"),
            ("{room_bomb_counts: {'(3, 0x59, N)': [4, 256]}}", "0-255"),
            ("{room_kill_cycle: {'(3, 0x5b, S)': [10]}}", "0-9"),
            ("{room_kill_cycle: {'(3, 0x5b, X)': [0]}}", "Bad room"),
            ("{room_kills: {'(0, 0x77, S)': [1, 2]}}", "dungeon rooms"),
        ] {
            let e = minimal(&format!("ram_randomization: {bad}\n")).unwrap_err().0;
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    #[test]
    fn parse_room_forms() {
        assert_eq!(
            parse_room("(1, 0x73)").unwrap(),
            MapLocation::new(1, 0x73, false)
        );
        assert_eq!(
            parse_room("(0, 0x77, cave)").unwrap(),
            MapLocation::new(0, 0x77, true)
        );
        assert!(parse_room("(1; 0x73)").is_err());
        assert!(parse_room("(1, 0x73, inside)").is_err());
        let c = minimal("").unwrap();
        assert_eq!(c.rooms, vec![MapLocation::new(1, 0x73, false)]);
        let text = "name: t\nrooms: [[2, '0x0e']]\nsuccess: exit-correct\n";
        let c = SpecialistConfig::from_yaml(text, "t.yaml", None).unwrap();
        assert_eq!(c.rooms, vec![MapLocation::new(2, 0x0e, false)]);
        assert_eq!(c.success, vec!["exit-correct"]);
        assert_eq!(
            format_room(MapLocation::new(0, 0x77, true)),
            "(0, 0x77, cave)"
        );
    }

    #[test]
    fn invalid_configs_are_rejected() {
        for extra in [
            "endings: {exit-wrong: meh}",
            "ram_randomization: {hp: [0.0, max]}",
            "ram_randomization: {hp: [0.9, 0.5]}",
            "ram_randomization: {keys: [3, 1]}",
            "ram_randomization: {rupees: [0, 1]}",
            "ram_randomization: {full_hp: 1.5}",
            "max_steps: 0",
            "no_progress_steps: 0",
            "colour: blue",
            "reward: {pbrs: true, colour: 1}",
            "reward: {block_reward: -1}",
            "reward: {shaping_scale: 1.5}",
            "reward: {frame_penalty: -0.1}",
            "reward: {exit_health_weight: 1.5}",
            "reward: {exit_health_weight: -0.1}",
            "curriculum: {fraction: 1.5}",
            "curriculum: {threshold: -0.1}",
            "curriculum: {phase_starts: 1.5}",
            "curriculum: {phase_starts: -0.1}",
            "curriculum: {phase_starts: 0.2}",
            "curriculum: {enabled: true, fraction: 0.9, phase_starts: 0.2}",
            "curriculum: {stuck: {episodes: 0, success: 0.05}}",
            "curriculum: {stuck: {episodes: 300, success: 1.5}}",
            "curriculum: {stuck: {episodes: 300}}",
            "curriculum: {stuck: {episodes: 300, success: 0.05, window: 3}}",
            "harvested_fraction: 2",
            "route: nowhere",
            // review F085
            "reward: {block_reward: .nan}",
            "reward: {quiet_enemy_penalty: .nan}",
            "reward: {boss_ate_bomb_penalty: .nan}",
            "reward: {aimless_penalty: -0.001}",
            "reward: {aimless_penalty: .nan}",
            "reward: {chase_penalty: -0.001}",
            "reward: {chase_penalty: .nan}",
            "reward: {exposed_attack_penalty: -0.1}",
            "reward: {exposed_attack_penalty: .nan}",
            "reward: {clump_spot: {pull: -0.05}}",
            "reward: {clump_spot: {kill: .nan}}",
            "reward: {clump_spot: {pull: 0.05, radius: 24}}",
            "reward: {wall_bomb_kill: -0.5}",
            "reward: {wall_bomb_kill: .nan}",
            "reward: {block_own_decay: 2}",
            "obs: {shooter: true}", // schema 11: entity_shooter is always filled, no switch
            "reward: {bomb_catch_min: -1}",
            "items: {bomb_catch: 256}",
            "reward: {sword_blocked_penalty: -0.25}",
            "reward: {sword_blocked_penalty: .nan}",
            "reward: {beam_kill_reward: -0.5}",
            "reward: {beam_timed_reward: .nan}",
            "reward: {beam_unfired_penalty: -0.02}",
            "reward: {frame_penalty: .inf}",
            "reward: {block_reward: .inf}",
            "reward_profile: nonsense",
            "endings: {exit-wrnog: hard-failure}",
            "endings: {exit-correct: hard-failure}",
            "endings: {max-steps: neutral}",
            "endings: {no-damage: success}",
            "endings: {no-room-progress: neutral}",
            "endings: {'enter-room:1:0x7A': hard-failure}",
            "endings: {'enter-room:1:72': hard-failure}",
            "no_damage_steps: 4294967297",
            "no_progress_steps: 4294967296",
            "max_steps: 4294967296",
            // Switched on by naming them, as failures only.
            "endings: {drops-left: neutral}",
            "endings: {whirlwind-missed: neutral}",
            "endings: {clock-out: neutral}",
            "endings: {whirlwind-missed: success}",
        ] {
            assert!(minimal(extra).is_err(), "{extra} should be rejected");
        }
        for ok in [
            "endings: {exit-wrong: hard-failure, retreat: soft-failure, death: neutral}",
            "endings: {'enter-room:1:0x72': hard-failure, triforce-collected: soft-failure}",
            "max_steps: 4294967295",
            "endings: {max-steps: hard-failure, no-damage: hard-failure, no-room-progress: soft-failure}",
            "endings: {drops-left: soft-failure, whirlwind-missed: soft-failure}",
            "endings: {whirlwind-missed: hard-failure}",
            "endings: {clock-out: success}",
            "reward: {sword_blocked_penalty: 0}",
            "reward: {aimless_penalty: 0.001}",
            "reward: {chase_penalty: 0.002, bomb_catch_min: 2}",
            "reward: {exposed_attack_penalty: 0.1, block_reward: 1.5, block_own_decay: true}",
            "items: {bombs: free, bomb_catch: 2}",
            "reward: {clump_spot: {pull: 0.1, kill: 0.5}}",
            "reward: {clump_spot: {kill: 0.5}}",
        ] {
            assert!(minimal(ok).is_ok(), "{ok} should load: {:?}", minimal(ok).err());
        }
        // Round 38: every family pays a Bubble's touch unless its yaml says otherwise.
        assert_eq!(minimal("").unwrap().reward.sword_blocked_penalty, SWORD_BLOCKED_PENALTY);
        assert_eq!(minimal("reward: {sword_blocked_penalty: 0}").unwrap().reward.sword_blocked_penalty, 0.0);
        // Clump58: off unless named, and absent from the JSON (the pinned task hashes) while off.
        let off = minimal("").unwrap();
        assert!(off.reward.clump_spot.is_off() && off.to_json()["reward"].get("clump_spot").is_none());
        let on = minimal("reward: {clump_spot: {pull: 0.1, kill: 0.5}}").unwrap();
        assert_eq!(on.reward.clump_spot, ClumpSpotConfig { pull: 0.1, kill: 0.5 });
        assert_eq!(on.to_json()["reward"]["clump_spot"], serde_json::json!({"pull": 0.1, "kill": 0.5}));
        // 2.0.3.0: the wall bomb's kill term is off unless named, and absent from the JSON while off. Named, it loads
        // (the look-ahead's take-back landed: arm B).
        assert!(off.reward.wall_bomb_kill == 0.0 && off.to_json()["reward"].get("wall_bomb_kill").is_none());
        assert_eq!(minimal("reward: {wall_bomb_kill: 0.5}").unwrap().reward.wall_bomb_kill, 0.5);
        let mut on = off.clone();
        on.reward.wall_bomb_kill = 0.5;
        assert_eq!(on.to_json()["reward"]["wall_bomb_kill"], serde_json::json!(0.5));
        let bad = |text: &str| SpecialistConfig::from_yaml(text, "t.yaml", None).is_err();
        assert!(bad(
            "name: t\nrooms: ['(1, 0x73)']\nsuccess: [exit-sideways]\n"
        ));
        assert!(bad("name: t\nrooms: ['(1, 0x73)']\nsuccess: []\n"));
        assert!(bad("name: t\nrooms: []\nsuccess: [exit-correct]\n"));
        let e = minimal("max_steps: 0").unwrap_err();
        assert!(e.0.contains("t.yaml") && e.0.contains("max_steps"), "{e}");
    }

    #[test]
    fn the_orbiter_hit_is_off_unless_named() {
        // 2.0.4.0 (W2): absent from the JSON while off (the pinned task hashes); named, it loads; never negative.
        let off = minimal("").unwrap();
        assert!(off.reward.orbiter_hit == 0.0 && off.to_json()["reward"].get("orbiter_hit").is_none());
        let on = minimal("reward: {orbiter_hit: 0.5}").unwrap();
        assert_eq!(on.reward.orbiter_hit, 0.5);
        assert_eq!(on.to_json()["reward"]["orbiter_hit"], serde_json::json!(0.5));
        for bad in ["reward: {orbiter_hit: -0.5}", "reward: {orbiter_hit: .nan}"] {
            assert!(minimal(bad).is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn the_split_swings_price_defaults_to_todays_and_loads() {
        // 2.0.5.1: absent from the JSON at today's 0.85 / 1.7 (the pinned task hashes); named, it loads; the two-sided
        // total is never below the one-sided share, and neither is negative.
        let off = minimal("").unwrap();
        assert!(off.reward.split_one_side == 0.85 && off.reward.split_both == 1.7);
        let json = off.to_json();
        assert!(json["reward"].get("split_one_side").is_none() && json["reward"].get("split_both").is_none());
        let on = minimal("reward: {split_one_side: 0.6, split_both: 2.0}").unwrap();
        assert!(on.reward.split_one_side == 0.6 && on.reward.split_both == 2.0);
        assert_eq!(on.to_json()["reward"]["split_both"], serde_json::json!(2.0));
        // One key named: the other keeps its default, and the JSON round trip keeps both.
        let one = minimal("reward: {split_one_side: 0.6}").unwrap();
        let again = SpecialistConfig::from_json(one.to_json(), Some(&GameMap::builtin())).unwrap();
        assert!(again.reward.split_one_side == 0.6 && again.reward.split_both == 1.7);
        assert!(minimal("reward: {split_one_side: 0.6, split_both: 0.6}").is_ok(), "equal is allowed");
        for bad in [
            "reward: {split_one_side: -0.6}",
            "reward: {split_both: .nan}",
            "reward: {split_one_side: .inf}",
            "reward: {split_both: .inf}",
            "reward: {split_one_side: 1.8}",
            "reward: {split_one_side: 0.6, split_both: 0.5}",
        ] {
            assert!(minimal(bad).is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn swings_by_damage_are_off_unless_named_and_pay_alone() {
        // docs/wand-swing-study.md 5: absent from the JSON while off (the pinned task hashes); named, it loads with the
        // terms that would pay a swing's hit twice at 0, and is refused with any of them on, or with the price of a burn
        // left unsaid.
        let json = minimal("").unwrap().to_json();
        assert!(json["reward"].get("swing_damage").is_none() && json["reward"].get("burn_in_reach").is_none());
        let alone = "beam_kill_reward: 0, beam_timed_reward: 0, beam_unfired_penalty: 0";
        for burn in ["0", "0.5", "1"] {
            let on = minimal(&format!("reward: {{swing_damage: 0.0625, burn_in_reach: {burn}, {alone}}}")).unwrap();
            let again = SpecialistConfig::from_json(on.to_json(), Some(&GameMap::builtin())).unwrap();
            assert!(again.reward == on.reward && on.reward.swing_damage == 0.0625, "{burn}");
        }
        for bad in [
            "reward: {swing_damage: 0.0625, burn_in_reach: 1}".to_owned(),
            format!("reward: {{swing_damage: 0.0625, {alone}}}"),
            format!("reward: {{swing_damage: 0.0625, burn_in_reach: 1, {alone}, orbiter_hit: 0.5}}"),
            format!("reward: {{swing_damage: 0.0625, burn_in_reach: 1, {alone}, clump_spot: {{kill: 0.5}}}}"),
            format!("reward: {{swing_damage: -1, burn_in_reach: 1, {alone}}}"),
            format!("reward: {{swing_damage: 0.0625, {alone}, burn_in_reach: .nan}}"),
        ] {
            assert!(minimal(&bad).is_err(), "{bad} should be rejected");
        }
        // With the rod alone: the hit terms may stay on for the doors before it.
        let both = "swing_damage: 0.0625, burn_in_reach: 1, swing_damage_with_rod: true, orbiter_hit: 0.5";
        let both = minimal(&format!("reward: {{{both}}}")).unwrap();
        assert!(both.reward.swing_damage_with_rod && both.reward.beam_kill_reward > 0.0);
        assert!(json["reward"].get("swing_damage_with_rod").is_none());
        assert!(minimal("reward: {swing_damage_with_rod: true}").is_err());
    }

    #[test]
    fn the_range_prices_and_the_reward_faults_are_as_before_unless_named() {
        // Absent from the JSON at their defaults (the pinned task hashes); named, each loads, is written and comes back;
        // a price is never negative.
        let off = minimal("").unwrap();
        let keys = ["beam_hit_reward", "beam_distance_reward", "beam_first_frame", "weapon_hits_only", "overworld_walls"];
        assert!(keys.iter().all(|key| off.to_json()["reward"].get(key).is_none()));
        assert!(off.reward.beam_hit_reward == 0.5 && off.reward.beam_distance_reward == 0.05);
        for (key, value) in keys.iter().zip(["0.25", "0", "true", "true", "true"]) {
            let on = minimal(&format!("reward: {{{key}: {value}}}")).unwrap();
            let json = on.to_json();
            assert!(json["reward"].get(key).is_some() && on.reward != off.reward, "{key}");
            assert_eq!(SpecialistConfig::from_json(json, Some(&GameMap::builtin())).unwrap().reward, on.reward, "{key}");
        }
        for bad in ["beam_hit_reward: -0.25", "beam_distance_reward: .nan"] {
            assert!(minimal(&format!("reward: {{{bad}}}")).is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn the_key_waste_is_off_unless_named() {
        // 2.0.4.0 (KeyWaste): absent from the JSON while off (the pinned task hashes); named, it loads; never negative.
        let off = minimal("").unwrap();
        assert!(off.reward.key_waste == 0.0 && off.to_json()["reward"].get("key_waste").is_none());
        let on = minimal("reward: {key_waste: 1.5}").unwrap();
        assert_eq!(on.reward.key_waste, 1.5);
        assert_eq!(on.to_json()["reward"]["key_waste"], serde_json::json!(1.5));
        for bad in ["reward: {key_waste: -1.5}", "reward: {key_waste: .nan}", "reward: {key_waste: .inf}"] {
            assert!(minimal(bad).is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn the_decay_beyond_health_is_off_unless_named() {
        // docs/wand-swing-study.md 6.4: absent from the JSON while off (the pinned task hashes); named, it loads.
        let off = minimal("").unwrap();
        assert!(!off.reward.decay_beyond_health && off.to_json()["reward"].get("decay_beyond_health").is_none());
        let on = minimal("reward: {decay_beyond_health: true}").unwrap();
        assert!(on.reward.decay_beyond_health && on.to_json()["reward"]["decay_beyond_health"] == serde_json::json!(true));
    }

    #[test]
    fn defaults_bools_and_max_parse() {
        let c = minimal(
            "reward: {pbrs: false}\nobs: {objective: true}\nram_randomization: {hp: [0.5, max], bombs: [0, 4]}\n\
             route: d2first\nendings: {exit-wrong: hard-failure, retreat: soft-failure}\n",
        )
        .unwrap();
        assert!(!c.reward.pbrs && c.obs.objective);
        assert_eq!(
            c.ram_randomization.hp,
            Some((HpBound::Fraction(0.5), HpBound::Max))
        );
        assert_eq!(c.max_steps, 2000);
        assert!(c.fresh_rooms && c.trainable && !c.one_room);
        assert_eq!(c.harvested_fraction, 0.0); // harvested starts are opt-in (review F069)
        assert_eq!(c.curriculum, CurriculumConfig::default());
        // With the map, as every caller validates: the namespaces come from the routes. A task naming no
        // `state_routes` draws the bare names and the routes marked `default_states` (`d3first`'s, since phase X); the
        // 100% route's `hundred` (Dec 22) is drawn only by a task that names the route.
        let again = SpecialistConfig::from_json(c.to_json(), Some(&GameMap::builtin())).unwrap();
        assert_eq!(again, c);
        assert_eq!(c.namespaces(), [None, Some("d3first")]);
        assert_eq!(GameMap::builtin().default_state_routes(), ["d2first", "d3first", "clips-gauntlet"]);
        let named = minimal("state_routes: [hundred]\n").unwrap();
        assert_eq!(named.namespaces(), [Some("hundred")]);
    }

    #[test]
    fn the_curriculum_switches_parse_and_stay_out_of_the_json_while_off() {
        // 2.0.4.0 (T4): `stuck` and `phase_starts`, off unless set; a task without them reads (and writes) as before.
        let c = minimal("").unwrap();
        let json = c.to_json();
        assert!(json["curriculum"].get("stuck").is_none() && json["curriculum"].get("phase_starts").is_none());
        let c = minimal("curriculum: {enabled: true, stuck: {episodes: 300, success: 0.05}, phase_starts: 0.2}\n")
            .unwrap();
        assert_eq!(
            c.curriculum.stuck,
            Some(StuckRule {
                episodes: 300,
                success: 0.05
            })
        );
        assert_eq!(c.curriculum.phase_starts, 0.2);
        let again = SpecialistConfig::from_json(c.to_json(), Some(&GameMap::builtin())).unwrap();
        assert_eq!(again, c);
        assert!(c.to_json()["curriculum"].get("phase_kinds").is_none());
        let c = minimal("curriculum: {enabled: true, phase_starts: 0.15, phase_kinds: [open-wall]}\n").unwrap();
        assert_eq!(c.curriculum.phase_kinds, ["open-wall"]);
        assert_eq!(SpecialistConfig::from_json(c.to_json(), Some(&GameMap::builtin())).unwrap(), c);
        for bad in ["phase_starts: 0.15, phase_kinds: [open-door]", "phase_kinds: [open-wall]"] {
            assert!(minimal(&format!("curriculum: {{enabled: true, {bad}}}\n")).is_err(), "{bad} should be rejected");
        }
    }

    /// Bombs by mode: `never` never; the 10th kill (`$50` = 9) in every other mode; `required` in requires_bombs
    /// rooms; `free` there always and elsewhere above the reserve.  The owner, Nov 28: where the route's `tenth_off`
    /// takes the 10th kill's bomb away (`tenth` false), a streak of 9 offers nothing the mode doesn't, and the mask
    /// says `tenth-off`.
    #[test]
    fn bomb_use_modes() {
        use zelda::{GameView, Var, tables::RAM_SIZE};
        let map = std::sync::Arc::new(zelda::GameMap::builtin());
        let view = |room: u8, bombs: u8, help: u8| {
            let mut ram = [0u8; RAM_SIZE];
            ram[Var::Mode.addr() as usize] = 5;
            ram[Var::Location.addr() as usize] = room;
            ram[Var::Bombs.addr() as usize] = bombs;
            ram[Var::HelpDropCount.addr() as usize] = help;
            GameView::new(&ram, 0, false, map.clone())
        };
        let (wall, field) = (0x2c, 0x2b);
        assert!(map.requires_bombs(view(wall, 0, 0).full_location()));
        assert!(!map.requires_bombs(view(field, 0, 0).full_location()));
        let allows =
            |mode: BombUse, room, bombs, help, reserve| mode.allows(&map, &view(room, bombs, help), reserve, true, true);
        for help in [0, 8, 10] {
            assert!(!allows(BombUse::Tenth, field, 4, help, 0));
            assert!(allows(BombUse::Required, wall, 4, help, 3) && !allows(BombUse::Required, field, 4, help, 0));
            assert!(allows(BombUse::Free, wall, 2, help, 5) && allows(BombUse::Free, field, 4, help, 3));
            assert!(!allows(BombUse::Free, field, 3, help, 3), "at the reserve");
        }
        for mode in [BombUse::Tenth, BombUse::Required, BombUse::Free] {
            assert!(allows(mode, field, 1, 9, 5), "{mode:?}: the 10th kill's bomb goes below the reserve");
        }
        assert!(!allows(BombUse::Never, wall, 4, 9, 0));
        let tenth_off =
            |mode: BombUse, room, bombs, reserve| mode.allows(&map, &view(room, bombs, 9), reserve, false, true);
        assert!(!tenth_off(BombUse::Tenth, field, 4, 0) && !tenth_off(BombUse::Required, field, 4, 0));
        assert!(!tenth_off(BombUse::Free, field, 3, 3) && tenth_off(BombUse::Free, field, 4, 3), "the reserve stands");
        assert!(tenth_off(BombUse::Required, wall, 4, 0), "the wall stands");
        let required = ItemsConfig { bombs: BombUse::Required, ..Default::default() };
        // A Red Octorok in slot 1: a monster the bomb hurts, so the efficacy mask (2.0.4.0) leaves BOMB to the mode.
        let fought = |help| {
            let mut ram = *view(field, 4, help).ram();
            ram[zelda::tables::OBJ_ID.0 + 1] = zelda::enums::enemy::RED_OCTOROK;
            GameView::new(&ram, 0, false, map.clone())
        };
        let rules = |items: &ItemsConfig, help| items.mask_rules(&map, &fought(help), 0, 0, &[]);
        assert!(!rules(&required, 9).iter().any(|&(kind, _)| kind == ActionKind::Bomb));
        let off = required.on_step(None, true, false);
        assert!(rules(&off, 9).contains(&(ActionKind::Bomb, "tenth-off")), "{:?}", rules(&off, 9));
        assert!(rules(&off, 8).contains(&(ActionKind::Bomb, "required")), "below 9 the mode's own reason");
        let items = ItemsConfig { bombs: BombUse::Tenth, arrows: false, recorder: true, ..Default::default() };
        let (food, candle) = (ActionKind::Food, ActionKind::Candle);
        assert_eq!(items.fixed_disabled_kinds(), vec![ActionKind::Arrow, food, candle]);
        assert_eq!(items.disabled_kinds(&map, &view(field, 4, 0), 0, 0), vec![ActionKind::Bomb, ActionKind::Arrow, food, candle]);
        assert_eq!(items.disabled_kinds(&map, &view(field, 4, 9), 0, 0), vec![ActionKind::Arrow, food, candle]);
        // The round 24 kinds are off by default, and (round 26) the arrows; a family's yaml turns them on.
        let default: ItemsConfig = serde_yaml_ng::from_str("{}").unwrap();
        assert!(!(default.arrows || default.recorder || default.food || default.candle));
        assert_eq!(default, ItemsConfig::default());
        let on: ItemsConfig = serde_yaml_ng::from_str("{arrows: true, recorder: true, food: true, candle: true}").unwrap();
        assert_eq!(on.fixed_disabled_kinds(), vec![]);
    }

    /// The split swing's switch (action schema 5): off by default and then not written, so a family's YAML and JSON
    /// round trip as before it; `split_swing: true` turns it on.
    #[test]
    fn the_split_swing_switch_parses_and_defaults_off() {
        let default: ItemsConfig = serde_yaml_ng::from_str("{}").unwrap();
        assert!(!default.split_swing && !ItemsConfig::default().split_swing);
        let json = serde_json::to_value(&default).unwrap();
        assert!(json.get("split_swing").is_none(), "{json}");
        let on: ItemsConfig = serde_yaml_ng::from_str("{split_swing: true}").unwrap();
        assert!(on.split_swing);
        assert_eq!(on, ItemsConfig { split_swing: true, ..ItemsConfig::default() });
        let back: ItemsConfig = serde_json::from_value(serde_json::to_value(&on).unwrap()).unwrap();
        assert_eq!(back, on);
    }

    /// 2.0.4.0's efficacy mask (O4, `zelda::efficacy`): a `free` family with bombs to spare is offered BOMB only while
    /// a live monster the bomb hurts is in the room, BOOMERANG only while one it hurts or stuns is or a drop lies; a
    /// kill streak of 9 brings no BOMB back against bomb-proof monsters (a bomb that hurts nothing makes no kill); a
    /// `bomb_weapon` room and a bomb offered on demand keep BOMB; a kind another rule masks keeps that rule's reason.
    #[test]
    fn the_efficacy_mask_by_monster_and_room() {
        use zelda::enums::{enemy, object};
        use zelda::{GameView, Var, tables::RAM_SIZE};
        let map = std::sync::Arc::new(zelda::GameMap::builtin());
        let view = |level: u8, room: u8, help: u8, slots: &[u8]| {
            let mut ram = [0u8; RAM_SIZE];
            ram[Var::Mode.addr() as usize] = 5;
            ram[Var::Level.addr() as usize] = level;
            ram[Var::Location.addr() as usize] = room;
            ram[Var::Bombs.addr() as usize] = 8;
            ram[Var::HelpDropCount.addr() as usize] = help;
            ram[Var::RegularBoomerang.addr() as usize] = 1;
            for (i, &id) in slots.iter().enumerate() {
                ram[zelda::tables::OBJ_ID.0 + 1 + i] = id;
            }
            GameView::new(&ram, 0, false, map.clone())
        };
        let free = ItemsConfig { bombs: BombUse::Free, ..Default::default() };
        let efficacy = |items: &ItemsConfig, v: &GameView| -> Vec<ActionKind> {
            items.mask_rules(&map, v, 0, 0, &[]).into_iter().filter(|&(_, why)| why == "efficacy").map(|(k, _)| k).collect()
        };
        let (bomb, boomerang) = (ActionKind::Bomb, ActionKind::Boomerang);
        let plain = |slots: &[u8]| view(1, 0x35, 0, slots);
        assert!(!map.requires_bombs(plain(&[]).full_location()) && !map.bomb_weapon(plain(&[]).full_location()));
        assert_eq!(efficacy(&free, &plain(&[])), vec![bomb, boomerang], "an empty room");
        assert_eq!(efficacy(&free, &plain(&[enemy::POLS_VOICE])), vec![bomb, boomerang]);
        assert_eq!(efficacy(&free, &plain(&[enemy::BLUE_DARKNUT])), vec![boomerang]);
        assert_eq!(efficacy(&free, &plain(&[enemy::RED_WIZZROBE, enemy::POLS_VOICE])), vec![boomerang]);
        assert_eq!(efficacy(&free, &plain(&[enemy::POLS_VOICE, enemy::STALFOS])), vec![]);
        assert_eq!(efficacy(&free, &plain(&[enemy::POLS_VOICE, object::DROPPED_ITEM])), vec![bomb], "a drop to fetch");
        assert_eq!(efficacy(&free, &plain(&[enemy::DIGDOGGER2])), vec![boomerang], "the big Digdogger takes the bomb");
        // Spawning (metastate 1): no monster yet, but the big Digdogger counts from Link's entry.
        let mut spawning = *plain(&[enemy::DIGDOGGER2, enemy::STALFOS]).ram();
        spawning[zelda::tables::OBJ_SPAWN_STATE.0 + 1] = 1;
        spawning[zelda::tables::OBJ_SPAWN_STATE.0 + 2] = 1;
        assert_eq!(efficacy(&free, &GameView::new(&spawning, 0, false, map.clone())), vec![boomerang]);
        // Ganon: neither, on a streak of 9 too.
        assert_eq!(efficacy(&free, &view(9, 0x42, 9, &[enemy::GANON])), vec![bomb, boomerang]);
        assert_eq!(efficacy(&free, &view(1, 0x35, 9, &[enemy::POLS_VOICE, enemy::BLUE_KEESE])), vec![]);
        // Dodongo's room keeps BOMB (`bomb_weapon`); a bomb offered on demand is kept.
        assert_eq!(efficacy(&free, &view(2, 0x0e, 0, &[])), vec![boomerang]);
        let demand = free.clone().in_room(true, zelda::cheats::OnDemand { bomb: true, ..zelda::cheats::OnDemand::NONE });
        assert_eq!(efficacy(&demand, &plain(&[enemy::POLS_VOICE])), vec![boomerang]);
        // Another rule's reason stands: `tenth` masks BOMB first, `boomerang: false` BOOMERANG.
        let tenth = ItemsConfig { bombs: BombUse::Tenth, boomerang: false, ..Default::default() };
        assert_eq!(efficacy(&tenth, &plain(&[enemy::POLS_VOICE])), vec![]);
        assert!(tenth.mask_rules(&map, &plain(&[enemy::POLS_VOICE]), 0, 0, &[]).contains(&(bomb, "tenth")));
        // An item Link doesn't hold is the game's refusal: no rule named.
        let mut empty = *plain(&[enemy::POLS_VOICE]).ram();
        empty[Var::Bombs.addr() as usize] = 0;
        empty[Var::RegularBoomerang.addr() as usize] = 0;
        assert_eq!(efficacy(&free, &GameView::new(&empty, 0, false, map.clone())), vec![]);
        // The task switch: `efficacy: false` names no rule (the mask as before 2.0.4.0); on by default and not written.
        let off: ItemsConfig = serde_yaml_ng::from_str("{bombs: free, efficacy: false}").unwrap();
        assert!(!off.efficacy && ItemsConfig::default().efficacy);
        assert_eq!(efficacy(&off, &plain(&[enemy::POLS_VOICE])), vec![]);
        assert!(!serde_json::to_string(&free).unwrap().contains("efficacy"));
    }

    /// 2.0.2.0, a room's bomb budget (`bomb_rules: {bomb_budgets}`): once its cap of weapon bombs is laid
    /// (`weapon_left` false) a `free` family's weapon BOMB is masked and the mask says `bomb-cap`; the 10th kill's
    /// bomb is still offered, the wall's too (in a room whose bomb opens something BOMB is then kept to the wall);
    /// below the floor the reserve's own reason stands.
    #[test]
    fn a_spent_bomb_budget_holds_back_the_weapon_bombs_only() {
        use zelda::{GameView, Var, tables::RAM_SIZE};
        let map = std::sync::Arc::new(zelda::GameMap::builtin());
        let view = |level: u8, room: u8, bombs: u8, help: u8| {
            let mut ram = [0u8; RAM_SIZE];
            ram[Var::Mode.addr() as usize] = 5;
            ram[Var::Level.addr() as usize] = level;
            ram[Var::Location.addr() as usize] = room;
            ram[Var::Bombs.addr() as usize] = bombs;
            ram[Var::HelpDropCount.addr() as usize] = help;
            GameView::new(&ram, 0, false, map.clone())
        };
        let free = ItemsConfig { bombs: BombUse::Free, ..Default::default() };
        let spent = free.clone().in_room(false, zelda::cheats::OnDemand::NONE);
        let aquamentus = view(1, 0x35, 6, 0);
        let bomb_off =
            |items: &ItemsConfig, v: &GameView, reserve| items.disabled_kinds(&map, v, reserve, 0).contains(&ActionKind::Bomb);
        assert!(!bomb_off(&free, &aquamentus, 3), "6 bombs over the floor of 3, the cap not reached");
        assert!(bomb_off(&spent, &aquamentus, 3), "the cap reached");
        assert!(spent.mask_rules(&map, &aquamentus, 3, 0, &[]).contains(&(ActionKind::Bomb, "bomb-cap")));
        assert!(!bomb_off(&spent, &view(1, 0x35, 6, 9), 3), "the 10th kill's bomb is never capped");
        assert!(free.mask_rules(&map, &view(1, 0x35, 3, 0), 3, 0, &[]).contains(&(ActionKind::Bomb, "reserve")), "the floor");
        // 3:0x5b, whose E wall the last pass bombs: with the cap reached BOMB is kept to the route's wall.
        let first_factor = view(3, 0x5b, 6, 0);
        assert!(!bomb_off(&spent, &first_factor, 2), "a requires_bombs room: the wall's bomb stands");
        assert!(free.bomb_targets(&map, &first_factor, None, 2, 0).is_none(), "under the budget: a weapon anywhere");
        assert_eq!(spent.bomb_targets(&map, &first_factor, None, 2, 0), Some(Vec::new()), "spent: the wall only");
        assert!(spent.bomb_targets(&map, &view(3, 0x5b, 6, 9), None, 2, 0).is_none(), "the 10th kill's");
    }

    /// 2.0.2.0: what the cheat ledger offers on demand lifts the env's own blocks of the same kind: ARROW at or
    /// below the rupee reserve (Gohma's 1), and keeps an on-demand BOMB to the route's wall in a room whose bomb opens
    /// something (it opens the wall and does nothing else).
    #[test]
    fn on_demand_lifts_the_reserve_and_keeps_the_bomb_to_the_wall() {
        use zelda::cheats::OnDemand;
        use zelda::{GameView, Var, tables::RAM_SIZE};
        let map = std::sync::Arc::new(zelda::GameMap::builtin());
        let view = |level: u8, room: u8, bombs: u8, rupees: u8| {
            let mut ram = [0u8; RAM_SIZE];
            ram[Var::Mode.addr() as usize] = 5;
            ram[Var::Level.addr() as usize] = level;
            ram[Var::Location.addr() as usize] = room;
            ram[Var::Bombs.addr() as usize] = bombs;
            ram[Var::Rupees.addr() as usize] = rupees;
            GameView::new(&ram, 0, false, map.clone())
        };
        let arrows = ItemsConfig { bombs: BombUse::Tenth, arrows: true, ..Default::default() };
        let gohma = view(6, 0x1c, 0, 1);
        let arrow_off = |items: &ItemsConfig| items.disabled_kinds(&map, &gohma, 0, 1).contains(&ActionKind::Arrow);
        assert!(arrow_off(&arrows), "the reserve of 1 masks ARROW");
        assert!(!arrow_off(&arrows.clone().in_room(true, OnDemand { arrow: true, ..OnDemand::NONE })), "on demand");
        let free = ItemsConfig { bombs: BombUse::Free, ..Default::default() };
        let demand = free.clone().in_room(true, OnDemand { bomb: true, ..OnDemand::NONE });
        assert_eq!(demand.bomb_targets(&map, &view(3, 0x5b, 0, 0), None, 0, 0), Some(Vec::new()), "the wall only");
        let rules = |o: OnDemand| {
            let mut rules = Vec::new();
            route_mask_rules(&mut rules, false, false, false, false, 0, o);
            rules
        };
        assert_eq!(
            rules(OnDemand { bomb: true, arrow: true, candle: true }),
            [(ActionKind::Bomb, "on-demand"), (ActionKind::Arrow, "on-demand"), (ActionKind::Candle, "on-demand")]
        );
        assert!(rules(OnDemand::NONE).is_empty());
    }

    /// Round 26: a family with arrows shoots only above the route's rupee reserve (`rupee_reserve`); without arrows
    /// never; the game's own refusal at 0 rupees is the inventory's (`GameView::available_actions`).  The owner, Nov
    /// 28: the reserve is judged on Link's purse (`InvRupees` + `InvRupeesToAdd` - `InvRupeesToSubtract`): while
    /// 0x0f's 100 rupees count in, ARROW is offered (the game's own check is `InvRupees` > 0), and an arrow's rupee
    /// still to be counted off is spent.
    #[test]
    fn arrows_wait_above_the_rupee_reserve() {
        use zelda::{GameView, Var, tables::RAM_SIZE};
        let map = std::sync::Arc::new(zelda::GameMap::builtin());
        let view = |rupees: u8, add: u8, subtract: u8| {
            let mut ram = [0u8; RAM_SIZE];
            ram[Var::Mode.addr() as usize] = 5;
            ram[Var::Location.addr() as usize] = 0x44;
            ram[Var::Rupees.addr() as usize] = rupees;
            ram[Var::RupeesToAdd.addr() as usize] = add;
            ram[Var::RupeesToSubtract.addr() as usize] = subtract;
            ram[Var::Arrows.addr() as usize] = 1;
            ram[Var::Bow.addr() as usize] = 1;
            GameView::new(&ram, 0, false, map.clone())
        };
        let arrows = ItemsConfig { arrows: true, ..Default::default() };
        let off = |items: &ItemsConfig, rupees, reserve| {
            items.disabled_kinds(&map, &view(rupees, 0, 0), 0, reserve).contains(&ActionKind::Arrow)
        };
        assert!(!off(&arrows, 3, 2) && off(&arrows, 2, 2) && off(&arrows, 0, 0));
        assert!(!off(&arrows, 1, 0), "no reserve: down to the game's own limit");
        assert!(off(&ItemsConfig::default(), 200, 0), "arrows off by default");
        assert!(view(1, 0, 0).available_actions()[ActionKind::Arrow.index()]);
        assert!(!view(0, 0, 0).available_actions()[ActionKind::Arrow.index()], "the game refuses an arrow at 0 rupees");
        let purse = |rupees, add, subtract, reserve| {
            let v = view(rupees, add, subtract);
            !arrows.disabled_kinds(&map, &v, 0, reserve).contains(&ActionKind::Arrow)
                && v.available_actions()[ActionKind::Arrow.index()]
        };
        assert!(purse(3, 97, 0, 8), "counting in: the purse is 100");
        assert!(!purse(9, 0, 1, 8), "an arrow's rupee to be counted off is spent: the purse is 8");
        assert!(!purse(0, 100, 0, 8), "the game's own refusal at an InvRupees of 0 stands");
    }

    /// Round 28: a route step's own bomb mode replaces the family's on that step (`ItemsConfig::on_step`): a `free`
    /// family on a `bombs: required` step is kept to the bomb targets in a `requires_bombs` room, as a `required`
    /// family is; no step mode, or an unknown name, leaves the family's.  Round 37: where the route's bomb rules take
    /// BOMB as a weapon off (`weapon` false), `free` becomes `required` (the step's mode too) and the others stay.
    #[test]
    fn a_step_names_its_own_bomb_mode() {
        let free = ItemsConfig { bombs: BombUse::Free, arrows: true, ..Default::default() };
        assert_eq!(free.on_step(None, true, true), free);
        assert_eq!(free.on_step(Some("sometimes"), true, true), free);
        let step = free.on_step(Some("required"), true, true);
        assert_eq!(step, ItemsConfig { bombs: BombUse::Required, ..free.clone() });
        assert_eq!(free.on_step(None, false, true), step, "no weapon: free is required");
        assert_eq!(free.on_step(Some("free"), false, true), step, "the step's free too");
        assert_eq!(free.on_step(None, true, false), ItemsConfig { tenth: false, ..free.clone() }, "a tenth_off room");
        for mode in [BombUse::Never, BombUse::Tenth, BombUse::Required] {
            assert_eq!(mode.without_weapon(), mode);
            assert_eq!(free.on_step(Some(&format!("{mode:?}").to_lowercase()), false, true).bombs, mode);
        }
        for (name, mode) in [("never", BombUse::Never), ("tenth", BombUse::Tenth), ("free", BombUse::Free)] {
            assert_eq!(BombUse::named(name), Some(mode));
        }
        assert_eq!(zelda::game_map::STEP_BOMBS.map(|n| BombUse::named(n).is_some()), [true; 4]);
        use zelda::{GameView, Var, tables::RAM_SIZE};
        let map = std::sync::Arc::new(zelda::GameMap::builtin());
        let mut ram = [0u8; RAM_SIZE];
        ram[Var::Mode.addr() as usize] = 5;
        ram[Var::Level.addr() as usize] = 8;
        ram[Var::Location.addr() as usize] = 0x6e;
        ram[Var::Bombs.addr() as usize] = 4;
        let view = GameView::new(&ram, 0, false, map.clone());
        assert!(map.requires_bombs(view.full_location()));
        assert!(free.bomb_targets(&map, &view, None, 0, 0).is_none(), "free: wherever the game places a bomb");
        assert_eq!(step.bomb_targets(&map, &view, None, 0, 0), Some(Vec::new()), "required: only the route's wall");
    }

    #[test]
    fn fnmatch_patterns() {
        assert!(fnmatch(b"1_35*_[0-9].state", b"1_35w_2.state"));
        assert!(!fnmatch(b"1_35*_[0-9].state", b"1_35w.state"));
        assert!(fnmatch(b"a?c", b"abc"));
        assert!(fnmatch(b"[!x]b", b"ab"));
        assert!(!fnmatch(b"[!a]b", b"ab"));
    }

    /// A name without a wildcard is looked up, not matched against its folder: the same files either way.
    #[test]
    fn glob_finds_a_named_file_as_a_pattern_would() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["5_05e_0.state", "5_05e_h1_2.state", "5_06w_0.state", ".hidden.state"] {
            std::fs::write(dir.path().join(name), b"").unwrap();
        }
        let found = |pattern: &str| -> Vec<String> {
            glob(&dir.path().join(pattern)).iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect()
        };
        assert_eq!(found("5_05e_0.state"), ["5_05e_0.state"]);
        assert_eq!(glob(&dir.path().join("5_05e_0.state")), glob(&dir.path().join("5_05e_[0].state")));
        assert_eq!(found("5_05e_*.state"), ["5_05e_0.state", "5_05e_h1_2.state"]);
        assert!(found("5_05w_0.state").is_empty());
        assert!(found(".hidden.state").is_empty(), "a hidden file is no state, named or not");
        assert!(glob(&dir.path().join("missing").join("5_05e_0.state")).is_empty());
    }

    #[test]
    fn repo_data_loads_and_agrees() {
        let data = GameData::load_default().expect("repo data");
        assert_eq!(data.families.len(), data.specialists.len());
        for (name, config) in &data.specialists {
            assert_eq!(&config.name, name);
            // A family's room is tagged with it on some route's map (phase X: d3first's own rooms on its map only).
            for room in &config.rooms {
                let tags: Vec<_> = data.map.played_maps().map(|m| m.get(*room).and_then(|r| r.specialist.as_deref())).collect();
                assert!(tags.contains(&Some(name.as_str())), "{name} {room:?}: {tags:?}");
            }
        }
        for step in &data.map.routes[zelda::game_map::DEFAULT_ROUTE] {
            let name = step.specialist.as_deref().unwrap();
            assert!(data.specialists[name].rooms.contains(&step.location()));
        }
    }

    /// F042/F133: a config drawing chain health needs a profile for one of its rooms (MIN_CHAIN_SAMPLES arrivals),
    /// in every state namespace it draws (phase X: goriya holds `d3first_*` states beside its bare ones).
    #[test]
    fn chain_hp_needs_a_profile_for_one_of_its_rooms() {
        let data = GameData::load_default().expect("repo data");
        let mut both = (*data.specialists["goriya"]).clone();
        both.ram_randomization.chain_hp = Some(0.5);
        // d2first's states only (bare names): `triforce/chain_hp.json`'s profile.
        let mut config = SpecialistConfig { state_routes: Some(vec!["d2first".into()]), ..both.clone() }
            .validated("goriya", Some(data.map.as_ref()))
            .unwrap();
        assert_eq!(config.namespaces(), [None]);
        let mut empty = (*data).clone();
        empty.chain_hp.clear();
        // The profiles by room alone: since refit77, `triforce/chain_hp.d3first.json` is a table keyed by door
        // (`arrival_tables`), which covers goriya's d3first rooms and would answer for the namespace below.
        empty.arrival_tables.clear();
        let e = empty.check_chain_hp(&config).unwrap_err().0;
        assert!(e.contains("goriya") && e.contains("chain_hp"), "{e}");
        let room = room_key(config.rooms[0]);
        let mut few = empty.clone();
        few.chain_hp.insert(room.clone(), vec![1.0; MIN_CHAIN_SAMPLES - 1]);
        assert!(few.check_chain_hp(&config).is_err(), "too few arrivals");
        let mut enough = empty.clone();
        enough.chain_hp.insert(room, vec![1.0; MIN_CHAIN_SAMPLES]);
        assert!(enough.check_chain_hp(&config).is_ok());
        // Every route's states: d3first's need a profile of their own namespace (`triforce/chain_hp.d3first.json`).
        assert!(both.namespaces().contains(&Some("d3first")), "{:?}", both.namespaces());
        let e = enough.check_chain_hp(&both).unwrap_err().0;
        assert!(e.contains("triforce/chain_hp.d3first.json") && e.contains("state_routes"), "{e}");
        let mut spaced = enough.clone();
        spaced.chain_hp.insert(chain_key(Some("d3first"), both.rooms[0]), vec![1.0; MIN_CHAIN_SAMPLES]);
        assert!(spaced.check_chain_hp(&both).is_ok());
        config.ram_randomization.chain_hp = Some(0.0);
        assert!(empty.check_chain_hp(&config).is_ok(), "chain_hp 0 needs nothing");
    }
}

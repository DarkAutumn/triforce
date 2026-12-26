//! Structured (no-pixel) observations, schema v2 (`triforce/observation.py`, docs/architecture.md).
//!
//! Categorical values are integer ids (`room_id`, `entity_types`, `grid`) or one-hots; magnitudes are scaled to
//! [0, 1] (signed deltas to [-1, 1]).  Feature names, in order, come from [`feature_names`]; `OBS_SPEC` lists
//! every key's shape, vocabulary and dtype.  Scalars are computed in f64 and rounded to f32 as numpy assigns
//! them; entity positions and velocities use f32 arithmetic as numpy's float32 arrays do.

use crate::config::HiddenPositions;
use crate::wand_obs::{WandBlock, wand_block};
use std::sync::LazyLock;
use zelda::actions::{
    ActionMask, DIRECTIONS, DURATIONS, MASK_SIZE, direction_index, duration_index, is_directional,
    is_timed,
};
use zelda::enums::{ActionKind, Direction, GAMEPLAY_START_Y, ObjectClass, enemy, object};
use zelda::executor::Interrupt;
use zelda::game::GameView;
use zelda::objectives::{Objective, ObjectiveKind};
use zelda::object_rules::{HIDDEN_POSITION_TYPES, Legacy, Rules, hides_heading, in_line, object_rules, touch_damage};
use zelda::room::Wavefront;
use zelda::room_state::{
    DOOR_DIRECTIONS, DOOR_KINDS, ITEM_COMPASS, ITEM_HEART_CONTAINER, ITEM_KEY, ITEM_MAP,
    ITEM_TRIFORCE, NUM_ITEM_IDS, PUSH_BLOCK_STATES, RoomState, decode_room_state,
};
use zelda::contact;
use zelda::threat;
use zelda::tiles::{Grid, NUM_TILE_CLASSES, build_grid};
use zelda::watch::Watch;
use zelda::{Action, Change, Form};

/// 4: the CLIP kind in `history` (8 kinds) and `link` `clip_usable_{N,S,W,E}` (round 21). 5: RECORDER, FOOD and
/// CANDLE in `history` (11 kinds, after CLIP) and `link` `recorder_usable`, `food_usable`, `candle_usable` (at its end;
/// round 24), and `room_state` `maze_step` (at its end; round 24). 6 (round 26, the one change for the rest of the
/// game): 8 entity features after the 33 (`touch_harms` .. `ringleader`), 6 at `link`'s end (`sword_blocked` ..
/// `rupees_few`), 4 at `room_state`'s end (`frame_phase_32` .. `wallmaster_lure`); no existing column changes
/// meaning. A schema 5 checkpoint is widened by `triforce convert-model` (zero weights on the new columns).
/// 7 (round 36, "Observation v7 and the hit network"): two NEW keys, `entity_rel` and `entity_contact` (per entity
/// slot, Link-relative pixels on the touch test's scale and the touch rule extrapolated: `danger_blocks`); every
/// schema 6 key is unchanged, and a network that does not read the new keys plays exactly as before.
/// 8 (round 40, "Observation v7's danger block"): one NEW key, `entity_threat` (per entity slot, range-aware: frames to
/// contact within a horizon, the shooter's threat lane, the bomb carrier: `threat_block`), filled only with
/// `obs.threat` (zeros otherwise, as `target`); no schema 7 key or column changes.
/// 9 (round 40, "The chase target"): two NEW keys, `chase` (where the monsters are sent: the flip, the target relative
/// to Link, the frames to the next flip, Link's offset from the mirror's fixed point) and `entity_chase` (per entity
/// slot, what a grid-point walker may do at its next grid point), filled only with `obs.chase` (zeros otherwise:
/// `chase_blocks`); no schema 8 key or column changes.
/// 10 (round 40, "The Goriya teacher"; the owner's three columns, Nov 26): one NEW key, `entity_shooter` (per entity
/// slot, when a shooter fires next: `loaded`, `throw_time`, `will_throw`; the Goriyas first, every shooter
/// `zelda::shooter::throw` covers since "Every shooter": `shooter_block`), filled only with `obs.shooter` (zeros
/// otherwise); no schema 9 key or column changes.
/// 11 (2.0.2.0, the owner's rule for inputs, Nov 28: "as much info as possible, but don't cheat";
/// docs/observation-2.0.2.0.md): `link` `rupees`, `rupees_spare` and `rupees_few` read the purse (`InvRupees` +
/// `InvRupeesToAdd` − `InvRupeesToSubtract`), and 3 columns at `link`'s end, where a running shove lands
/// (`shove_land_dx`, `shove_land_dy`, `shove_frames`); `entity_shooter` is always filled (no switch), its Goriya and
/// Aquamentus timers read as a player could know them (`zelda::watch`), with 2 columns at its end (`may_throw`,
/// `heat`); one NEW key, `entity_wizzrobe` (per entity slot, a blue Wizzrobe's movement as a player could learn it:
/// `wizzrobe_block`); `chase` `flip_time`, `entity_chase` `timer_turn` and entity `phase_time` (a walking blue
/// Wizzrobe's, Gohma's closed eye) no longer read a timer a random byte drew. Existing columns change meaning: no
/// older schema is read.
/// 12 (2.0.3.0, the owner's rulings on the hidden-knowledge audit, Dec 3, and on the slot-1 carrier, Nov 30;
/// docs/observation-2.0.2.0.md "2.0.3.0 (schema 12)"), every change:
/// - the entity column `ringleader` is gone (41 → 40: which monster holds slot 1 is nothing a player sees);
/// - a Leever under ground and the Zora before its mound are hidden-position objects like the Red Wizzrobe, their
///   `visible` 1 from the mound on; a hidden-position object that is not drawn, Ganon aside, has no `facing_*`, no
///   `entity_contact` velocity and no touch forecast (`entity_contact`, `entity_threat`, `entity_chase`);
/// - `room_state` `frame_phase_32` and `frame_phase_64` are filled only in Ganon's room, and 2 columns at its end give
///   the Blue Wizzrobes' shot beat as the watch saw it (`shot_beat_known`, `shot_beat_time`); `entity_wizzrobe`
///   `turn_time` counts in 2-frame steps (the frame counter's lowest bit no longer shows);
/// - `entity_threat` `bomb_carrier` no longer leaves out the Gibdo in object slot 1 (which the game gives no drop,
///   asm:Drop_SetUpItem) unless the room's treasure was seen on it in this visit
///   (`zelda::watch::Watch::treasure_carrier_seen`); in a room entered with no treasure on it every Gibdo is lit alike
///   (the owner, Nov 30: the slot-1 non-carrier is "hidden knowledge to the player and should be hidden knowledge to
///   the agent").
///
/// Existing columns change meaning: no older schema is read.
/// 13 (2.0.4.0, docs/observation-2.0.4.0.md), every change:
/// - `entity_threat` `lane_ready`, `lane_wait`, `lane_in`, `lane_soon` are filled for the blue Wizzrobe with the game's
///   cast test (`zelda::threat::wizzrobe_lane`; O1);
/// - a fireball's velocity is its own X/Y pair after its hold, 0 through it (`zelda::contact::fireball_velocity`; O2),
///   in `entity_contact` `vx`, `vy` and every touch forecast;
/// - a monster flashing from a weapon hit does not harm on touch unless its touch test ignores the timer
///   (`zelda::contact::touches_while_flashing`; O3), in `entity_contact` `harms` and every touch forecast;
/// - Patra's orbiters `$25/$26` move on their orbit (`zelda::threat::orbit_path`) in `entity_contact` `vx`, `vy` and
///   every touch forecast;
/// - one column at `room_state`'s end, `wallmaster_flush` (T2's input).
///
/// Existing columns change meaning: no older schema is read.
/// 14 (2.0.6.0, the owner's bomb proximity, Dec 12 and 19; `docs/bomb-proximity.md`): one entity column at its end,
/// `bomb_proximity` (41 wide: 0 to 1 as a monster nears a live bomb's blast box, 1 inside, 0 for an object the blast
/// can't hurt by rule or a Darknut that parries it now; `zelda::bombs::blast_proximity`), and eight columns at `link`'s
/// end, the fusing and the blasting bomb's place and clock (`bomb_fuse_live` .. `bomb_blast_frames`, 104 wide;
/// `zelda::bombs::live_blasts`).
pub const OBS_SCHEMA_VERSION: u32 = 14;

/// The oldest observation schema whose checkpoints still load as they are (AGENTS.md "Versioning": compatibility is
/// decided by the schema numbers, not the repo version): their `model_config.obs_spec` a subset of `OBS_SPEC` (same
/// shapes and vocabularies), every column they read meaning what it meant. A change that only adds keys, or columns
/// at a block's end, leaves it; one that changes what an existing column means raises it to the new
/// `OBS_SCHEMA_VERSION` (older models are then widened by `triforce convert-model` or retrained). 11: schema 11
/// changed what the rupee columns and `entity_shooter`'s `throw_time`/`will_throw` mean (2.0.2.0, a fresh generation:
/// every 2.0.1.x network is refused). 12: schema 12 removed an entity column and changed what the positions, facings
/// and forecasts of objects not drawn, the frame phase columns and `entity_threat`'s `bomb_carrier` mean (2.0.3.0, a
/// fresh generation: every 2.0.2.x network is refused). 13: schema 13 changed what the blue Wizzrobe's lane columns,
/// the fireballs' and Patra's orbiters' velocities and the flashing monsters' `harms` and forecasts mean (2.0.4.0, a
/// fresh generation: every 2.0.3.x network is refused). 14: schema 14 widened `entity_features` and `link`, so no
/// schema 13 layout is a subset of it (2.0.6.0, a fresh generation that retrains every network: every 2.0.4.x and
/// 2.0.5.x network is refused, and `convert-model` is not widened for it).
pub const OLDEST_OBS_SCHEMA: u32 = 14;

/// NES object slots 1-$B, then the room item ("treasure").
pub const NUM_ENTITY_SLOTS: usize = 12;
pub const TREASURE_SLOT: usize = 11;
pub const NUM_LEVELS: usize = 10;
/// (level, in_cave, room) embedding size.
pub const ROOM_VOCAB: usize = NUM_LEVELS * 2 * 128;
/// Entity type of item id i is 0x80 + i.
pub const ITEM_TYPE_BASE: i64 = 0x80;
/// 0 = empty, 1-$7F = ObjType, $80+ = item kinds.
pub const ENTITY_VOCAB: usize = ITEM_TYPE_BASE as usize + NUM_ITEM_IDS as usize;

pub const ROOM_STATE_SIZE: usize = 92;
pub const LINK_SIZE: usize = 104;
pub const ENTITY_FEATURE_SIZE: usize = 41;
pub const HISTORY_SIZE: usize = 38;
pub const OBJECTIVE_SIZE: usize = 10;
pub const TARGET_SIZE: usize = 8;
pub const GRID_ROWS: usize = 22;
pub const GRID_COLS: usize = 32;
/// Schema 7: `entity_rel` columns a slot (`danger_blocks`).
pub const ENTITY_REL_SIZE: usize = 10;
/// Schema 7: `entity_contact` columns a slot (`danger_blocks`).
pub const ENTITY_CONTACT_SIZE: usize = 23;
/// Schema 8: `entity_threat` columns a slot (`threat_block`).
pub const ENTITY_THREAT_SIZE: usize = 15;
/// Schema 9: `chase` columns (`chase_blocks`; schema 11: 8).
pub const CHASE_SIZE: usize = 8;
/// Schema 9: `entity_chase` columns a slot (`chase_blocks`).
pub const ENTITY_CHASE_SIZE: usize = 12;
/// Schema 10: `entity_shooter` columns a slot (`shooter_block`; schema 11: 5).
pub const ENTITY_SHOOTER_SIZE: usize = 5;
/// Schema 11: `entity_wizzrobe` columns a slot (`wizzrobe_block`).
pub const ENTITY_WIZZROBE_SIZE: usize = 16;

const PLAY_Y0: f64 = 64.0;
const PLAY_H: f64 = 176.0;
/// Wavefront tiles that map `target_distance` to 1.
const TARGET_DISTANCE_SCALE: f64 = 32.0;
/// The longest descent `target` follows toward a target tile.
const TARGET_WALK_CAP: usize = 512;
const VELOCITY_SCALE: f32 = 4.0;
const HISTORY_FRAMES_SCALE: f64 = 64.0;

// RAM
const OBJ_TYPE: usize = 0x34F;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
const OBJ_DIR: usize = 0x98;
const OBJ_STATE: usize = 0xAC;
const OBJ_STUN: usize = 0x3D;
const OBJ_METASTATE: usize = 0x405;
const OBJ_HP: usize = 0x485;
const OBJ_LIFETIME: usize = 0x3A8;
const OBJ_INVINCIBILITY_TIMER: usize = 0x4F0;
const OBJ_INVINCIBILITY_MASK: usize = 0x4B2;
/// ObjAttr; bit 5 = always invincible (such a monster still hurts Link while its invincibility timer runs).
const OBJ_ATTR: usize = 0x4BF;
const OBJ_SHOVE_DIR: usize = 0xC0;
const OBJ_SHOVE_DISTANCE: usize = 0xD3;
const LINK_GRID_OFFSET: usize = 0x394;
const DOORWAY_DIR: usize = 0x53;
const LINK_PARALYZED: usize = 0x512;
const SLOT_SWORD: usize = 0xB9;
const SLOT_BEAM: usize = 0xBA;
const SLOT_BOOMERANG: usize = 0xBB;
const SLOT_BOMB1: usize = 0xBC;
const SLOT_BOMB2: usize = 0xBD;
const SLOT_ARROW: usize = 0xBE;
const OBJ_DROPPED_ITEM: u8 = 0x60;
const CAVE_FLAG_PAY: u8 = 0x02;
const FRAME_COUNTER: usize = 0x15;
/// SwordBlockedLongTimer: $10 on a Bubble's touch, one down every 10 frames (asm:Bubble_Update, asm:Nmi_Isr).
const SWORD_BLOCKED_LONG_TIMER: usize = 0x4C;
/// ObjTimer of NES slot 1: every Wallmaster waits for it (one hand per $60 frames, asm:Wallmaster_Update).
const WALLMASTER_TIMER: usize = 0x29;
const WALLMASTER_SPACING: f64 = 96.0;
/// `shove_land_dx`, `shove_land_dy`: Link's shove (`$20` pixels, asm:Shove_Begin) maps to 1; `shove_frames`: its 10
/// frames (the first, 8 of 4 pixels, the last) map to 1.
const SHOVE_SCALE: f64 = 32.0;
const SHOVE_FRAMES_SCALE: f64 = 10.0;
/// `rupee_reserve`, `rupees_spare`, `rupees_few`: rupees that map to 1.
const RUPEE_SCALE: f64 = 16.0;

/// (direction, bit) in feature order.
const DIR_BITS: [(Direction, u8); 4] = [
    (Direction::N, 8),
    (Direction::S, 4),
    (Direction::W, 2),
    (Direction::E, 1),
];

/// `objectives.ObjectiveKind` names in index order.
pub const OBJECTIVE_KINDS: [&str; 6] = ["NONE", "MOVE", "CAVE", "TREASURE", "FIGHT", "ITEM"];
const TRIGGER_NAMES: [&str; 8] = [
    "none",
    "all_dead",
    "ringleader",
    "last_boss",
    "block_door",
    "block_stairs",
    "money_or_life",
    "all_dead_item",
];

// room_state offsets
mod r {
    pub const IN_CAVE: usize = 0;
    pub const IN_CELLAR: usize = 1;
    pub const OVERWORLD: usize = 2;
    pub const DARK_ROOM: usize = 3;
    /// door_<dir>_<kind> at DOORS + 6 * dir + kind; is_open at + 5.
    pub const DOORS: usize = 4;
    pub const DOOR_ANIMATING: usize = 28;
    pub const SHUTTER_TRIGGERED: usize = 29;
    pub const VISITED: usize = 30;
    pub const KILL_STATE: usize = 31;
    pub const OW_KILL_COUNT: usize = 35;
    pub const OW_SECRET_FOUND: usize = 36;
    pub const ITEM_TAKEN: usize = 37;
    pub const HAS_ITEM: usize = 38;
    pub const ITEM_VISIBLE: usize = 39;
    pub const ITEM_HIDDEN: usize = 40;
    pub const ITEM_CARRIED: usize = 41;
    pub const ITEM_X: usize = 42;
    pub const ITEM_Y: usize = 43;
    /// key, map, compass, heart_container, triforce, other
    pub const ITEM_IS: usize = 44;
    pub const CAVE_WARE: usize = 50;
    pub const CAVE_PRICE: usize = 53;
    pub const CAVE_PAY: usize = 56;
    pub const TRIGGER: usize = 57;
    pub const PUSH_BLOCK_PRESENT: usize = 65;
    pub const PUSH_BLOCK: usize = 66;
    pub const BLOCK_PUSH_COMPLETE: usize = 70;
    pub const ENEMIES_REMAINING: usize = 73;
    pub const ENEMIES_UNSPAWNED: usize = 74;
    pub const ENEMIES_DYING: usize = 75;
    pub const ALL_DEAD: usize = 76;
    pub const ROOM_OBJ_COUNT: usize = 77;
    pub const CLOCK_ACTIVE: usize = 78;
    pub const HAS_MAP: usize = 79;
    pub const HAS_COMPASS: usize = 80;
    pub const IS_START_ROOM: usize = 81;
    pub const IS_BOSS_ROOM: usize = 82;
    pub const IS_TRIFORCE_ROOM: usize = 83;
    /// `MazeStep` / the sequence's length in a maze room (0, 1/4, 2/4, 3/4 through the Lost Hills), 0 elsewhere.
    pub const MAZE_STEP: usize = 84;
    /// Schema 6 (round 26): (FrameCounter & $1F) / 32 and (& $3F) / 64. Schema 12: only with Ganon in the room (his
    /// fight keeps the game's frame phase: his fireball's beat, and with `phase_time` the side he jumps to; the owner,
    /// Dec 3); 0 in every other room, where [`SHOT_BEAT_KNOWN`] and [`SHOT_BEAT_TIME`] give what a player has.
    pub const FRAME_PHASE_32: usize = 85;
    pub const FRAME_PHASE_64: usize = 86;
    /// With a Wallmaster in the room: slot 1's ObjTimer / $60 (the next hand waits for 0), and Link standing where
    /// one comes out (asm:Wallmaster_Update@CheckLinkAtWall) with one waiting in the wall.
    pub const WALLMASTER_COOLDOWN: usize = 87;
    pub const WALLMASTER_LURE: usize = 88;
    /// Schema 12, with a Blue Wizzrobe in the room: a Blue Wizzrobe's shot was seen leaving in this visit
    /// (`zelda::watch::Watch::beat`), and then the frames to the next frame one can shoot on / 32, in 2-frame steps
    /// (1 on the beat and the frame after, 2/32 on the two frames before the next).
    pub const SHOT_BEAT_KNOWN: usize = 89;
    pub const SHOT_BEAT_TIME: usize = 90;
    /// Schema 13 (2.0.4.0, T2's input), with a Wallmaster in the room: Link's corner on a pixel a hand comes out at
    /// (`zelda::object_rules::wallmaster_lets_one_out`: X `$20`/`$D0` or Y `$5D`/`$BD`, not in a corner square;
    /// asm:Wallmaster_Update), whether or not one waits in the wall; [`WALLMASTER_LURE`] adds the waiting hand.
    pub const WALLMASTER_FLUSH: usize = 91;
}

// link offsets
mod l {
    pub const X: usize = 0;
    pub const Y: usize = 1;
    pub const GRID_OFFSET: usize = 2;
    pub const SUB_X: usize = 3;
    pub const SUB_Y: usize = 4;
    pub const FACING: usize = 5;
    pub const HP_FRACTION: usize = 9;
    pub const HP: usize = 10;
    pub const MAX_HP: usize = 11;
    pub const HP_LOW: usize = 12;
    pub const HP_FULL: usize = 13;
    pub const INVINCIBILITY: usize = 14;
    pub const SHOVE: usize = 15;
    pub const SHOVE_DISTANCE: usize = 19;
    pub const PARALYZED: usize = 20;
    pub const HALTED: usize = 21;
    pub const DOORWAY: usize = 22;
    pub const SWORD: usize = 26;
    pub const BEAMS_READY: usize = 30;
    pub const SWORD_ACTIVE: usize = 31;
    pub const BEAM_ACTIVE: usize = 32;
    pub const BOMB_ACTIVE: usize = 33;
    pub const BOMB_EXPLODING: usize = 34;
    pub const FIRE_ACTIVE: usize = 35;
    pub const BOOMERANG_ACTIVE: usize = 36;
    pub const ARROW_ACTIVE: usize = 37;
    pub const BOMBS: usize = 38;
    pub const HAS_BOMBS: usize = 39;
    pub const KEYS: usize = 40;
    pub const HAS_KEY: usize = 41;
    pub const RUPEES: usize = 42;
    pub const TRIFORCE: usize = 43;
    pub const ARROW_WOOD: usize = 51;
    pub const ARROW_SILVER: usize = 52;
    pub const BOW: usize = 53;
    pub const CANDLE_BLUE: usize = 54;
    pub const CANDLE_RED: usize = 55;
    pub const WHISTLE: usize = 56;
    pub const FOOD: usize = 57;
    pub const POTION_BLUE: usize = 58;
    pub const POTION_RED: usize = 59;
    pub const ROD: usize = 60;
    pub const RAFT: usize = 61;
    pub const BOOK: usize = 62;
    pub const RING_BLUE: usize = 63;
    pub const RING_RED: usize = 64;
    pub const LADDER: usize = 65;
    pub const MAGIC_KEY: usize = 66;
    pub const BRACELET: usize = 67;
    pub const LETTER: usize = 68;
    pub const BOOMERANG: usize = 69;
    pub const MAGIC_BOOMERANG: usize = 70;
    pub const MAGIC_SHIELD: usize = 71;
    /// Bombs and the forced drop (schema 3, the owner Nov 11; replaced the always-zero `selected_*` slice).
    pub const BOMB_USABLE: usize = 72;
    pub const BOMB_RESERVE: usize = 73;
    pub const BOMBS_SPARE: usize = 74;
    pub const HELP_COUNT: usize = 75;
    pub const NEXT_KILL_ARMS: usize = 76;
    pub const DROP_ARMED: usize = 77;
    pub const DROP_IS_BOMBS: usize = 78;
    pub const FAIRY_NEXT: usize = 79;
    /// CLIP is offered in this direction: the skip is available, the specialist has `clips: true` and the run-time
    /// switch is on, and it is no vetoed wrap (round 21; round 22: the switch and the veto; N, S, W, E).
    pub const CLIP_USABLE: usize = 80;
    /// RECORDER, FOOD and CANDLE are offered (round 24): what makes them legal is partly hidden from the rest of the
    /// observation (the room has heard the recorder, a blue candle's fire was used in this room, the family's switch).
    pub const RECORDER_USABLE: usize = 84;
    pub const FOOD_USABLE: usize = 85;
    pub const CANDLE_USABLE: usize = 86;
    /// Schema 6 (round 26): a Bubble's touch blocks the sword (`GameView::is_sword_blocked`), for
    /// SwordBlockedLongTimer / 16 (1 = 151-160 frames).
    pub const SWORD_BLOCKED: usize = 87;
    pub const SWORD_BLOCKED_TIME: usize = 88;
    /// The mask's ARROW bit; the route's rupee reserve / 16, the purse above it / 16, min(purse, 16) / 16.
    pub const ARROW_USABLE: usize = 89;
    pub const RUPEE_RESERVE: usize = 90;
    pub const RUPEES_SPARE: usize = 91;
    pub const RUPEES_FEW: usize = 92;
    /// Schema 11: where a running shove leaves Link, minus where he is, / 32, and its frames left / 10.
    pub const SHOVE_LAND_DX: usize = 93;
    pub const SHOVE_LAND_DY: usize = 94;
    pub const SHOVE_FRAMES: usize = 95;
    /// Schema 14: the bomb in its fuse, then the one blasting (`zelda::bombs::live_blasts`; at most one of each), four
    /// columns each: `live`, `dx`, `dy` (bomb − Link, the entity scale), `frames` (the fuse's frames to the blast / 48;
    /// the blast's hurting frames left / 23).
    pub const BOMB_FUSE: usize = 96;
    pub const BOMB_BLAST: usize = 100;
    pub const BOMB_LIVE: usize = 0;
    pub const BOMB_DX: usize = 1;
    pub const BOMB_DY: usize = 2;
    pub const BOMB_FRAMES: usize = 3;
}

// entity offsets
mod e {
    pub const PRESENCE: usize = 0;
    pub const X: usize = 1;
    pub const Y: usize = 2;
    pub const DX: usize = 3;
    pub const DY: usize = 4;
    pub const VX: usize = 5;
    pub const VY: usize = 6;
    pub const HP: usize = 7;
    pub const STUN: usize = 8;
    pub const INVINCIBILITY: usize = 9;
    pub const FACING: usize = 10;
    pub const HURTS_ON_TOUCH: usize = 14;
    pub const KILLABLE: usize = 15;
    pub const PROJECTILE: usize = 16;
    pub const BLOCKABLE: usize = 17;
    pub const SPAWNING: usize = 18;
    pub const DYING: usize = 19;
    pub const ACTIVE: usize = 20;
    pub const IS_ITEM: usize = 21;
    pub const ITEM_LIFETIME: usize = 22;
    pub const IS_TREASURE: usize = 23;
    pub const HIDDEN: usize = 24;
    pub const CARRIED: usize = 25;
    pub const IS_TILE_OBJECT: usize = 26;
    pub const IMMUNE: usize = 27;
    /// Schema 6 (round 26): `zelda::object_rules` (the per-type rules), the touch's hearts after the ring / 4, Link
    /// in its line of fire. (Schema 6-11 had `ringleader` after them, NES slot 1's living monster in a ringleader
    /// room: removed in schema 12.)
    pub const TOUCH_HARMS: usize = 33;
    pub const WEAPON_TARGET: usize = 34;
    pub const TOUCH_DAMAGE: usize = 35;
    pub const VISIBLE: usize = 36;
    pub const PHASE: usize = 37;
    pub const PHASE_TIME: usize = 38;
    pub const IN_LINE: usize = 39;
    /// Schema 14: `zelda::bombs::blast_proximity`, the larger over the live bombs; 0 on a row shown hidden.
    pub const BOMB_PROXIMITY: usize = 40;
}

// history offsets
mod h {
    pub const HAS_LAST_ACTION: usize = 0;
    pub const KIND: usize = 1;
    pub const DIR: usize = 12;
    pub const DURATION: usize = 20;
    pub const FRAMES: usize = 24;
    pub const INTERRUPT: usize = 25;
    pub const ROOM_CHANGED: usize = 33;
    pub const ENTERED_FROM: usize = 34;
}

/// Feature names of every vector key, in order.
#[derive(Debug)]
pub struct FeatureNames {
    pub room_state: Vec<String>,
    pub link: Vec<String>,
    pub entity: Vec<String>,
    pub history: Vec<String>,
    pub objective: Vec<String>,
    /// Schema 7: `entity_rel` and `entity_contact` columns.
    pub entity_rel: Vec<String>,
    pub entity_contact: Vec<String>,
    /// Schema 8: `entity_threat` columns.
    pub entity_threat: Vec<String>,
    /// Schema 9: `chase` and `entity_chase` columns.
    pub chase: Vec<String>,
    pub entity_chase: Vec<String>,
    /// Schema 10: `entity_shooter` columns.
    pub entity_shooter: Vec<String>,
    /// Schema 11: `entity_wizzrobe` columns.
    pub entity_wizzrobe: Vec<String>,
    pub target: Vec<String>,
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

/// `ROOM_STATE_FEATURES`, `LINK_FEATURES`, `ENTITY_FEATURES`, `HISTORY_FEATURES`, `OBJECTIVE_FEATURES`,
/// `TARGET_FEATURES`.
pub static FEATURE_NAMES: LazyLock<FeatureNames> = LazyLock::new(build_feature_names);

pub fn feature_names() -> &'static FeatureNames {
    &FEATURE_NAMES
}

fn build_feature_names() -> FeatureNames {
    let mut rs = s(&["in_cave", "in_cellar", "overworld", "dark_room"]);
    for d in DOOR_DIRECTIONS {
        for k in DOOR_KINDS.iter().chain(&["is_open"]) {
            rs.push(format!("door_{}_{k}", d.name()));
        }
    }
    rs.extend(s(&["door_animating", "shutter_triggered", "visited"]));
    rs.extend((0..4).map(|i| format!("kill_state_{i}")));
    rs.extend(s(&["ow_kill_count", "ow_secret_found"]));
    rs.extend(s(&[
        "item_taken",
        "has_item",
        "item_visible",
        "item_hidden_until_clear",
        "item_carried",
        "item_x",
        "item_y",
        "item_is_key",
        "item_is_map",
        "item_is_compass",
        "item_is_heart_container",
        "item_is_triforce",
        "item_is_other",
    ]));
    rs.extend((0..3).map(|i| format!("cave_ware_{i}")));
    rs.extend((0..3).map(|i| format!("cave_price_{i}")));
    rs.push("cave_pay".into());
    rs.extend(TRIGGER_NAMES.iter().map(|t| format!("trigger_{t}")));
    rs.push("push_block_present".into());
    rs.extend(PUSH_BLOCK_STATES.iter().map(|p| format!("push_block_{p}")));
    rs.extend((0..3).map(|i| format!("block_push_complete_{i}")));
    rs.extend(s(&[
        "enemies_remaining",
        "enemies_unspawned",
        "enemies_dying",
        "all_dead",
        "room_obj_count",
        "clock_active",
        "has_map",
        "has_compass",
        "is_start_room",
        "is_boss_room",
        "is_triforce_room",
        "maze_step",
        "frame_phase_32",
        "frame_phase_64",
        "wallmaster_cooldown",
        "wallmaster_lure",
        "shot_beat_known",
        "shot_beat_time",
        "wallmaster_flush",
    ]));

    let mut link = s(&["x", "y", "grid_offset", "sub_x", "sub_y"]);
    link.extend(DIR_BITS.iter().map(|(d, _)| format!("facing_{}", d.name())));
    link.extend(s(&[
        "hp_fraction",
        "hp",
        "max_hp",
        "hp_low",
        "hp_full",
        "invincibility",
    ]));
    link.extend(DIR_BITS.iter().map(|(d, _)| format!("shove_{}", d.name())));
    link.extend(s(&["shove_distance", "paralyzed", "halted"]));
    link.extend(
        DIR_BITS
            .iter()
            .map(|(d, _)| format!("doorway_{}", d.name())),
    );
    link.extend((0..4).map(|i| format!("sword_{i}")));
    link.extend(s(&[
        "beams_ready",
        "sword_active",
        "beam_active",
        "bomb_active",
        "bomb_exploding",
        "fire_active",
        "boomerang_active",
        "arrow_active",
        "bombs",
        "has_bombs",
        "keys",
        "has_key",
        "rupees",
    ]));
    link.extend((1..9).map(|i| format!("triforce_{i}")));
    link.extend(s(&[
        "arrow_wood",
        "arrow_silver",
        "bow",
        "candle_blue",
        "candle_red",
        "whistle",
        "food",
        "potion_blue",
        "potion_red",
        "rod",
        "raft",
        "book",
        "ring_blue",
        "ring_red",
        "ladder",
        "magic_key",
        "bracelet",
        "letter",
        "boomerang",
        "magic_boomerang",
        "magic_shield",
    ]));
    link.extend(s(&[
        "bomb_usable",
        "bomb_reserve",
        "bombs_spare",
        "help_count",
        "next_kill_arms",
        "drop_armed",
        "drop_is_bombs",
        "fairy_next",
    ]));
    link.extend(DIR_BITS.iter().map(|(d, _)| format!("clip_usable_{}", d.name())));
    link.extend(s(&["recorder_usable", "food_usable", "candle_usable"]));
    link.extend(s(&[
        "sword_blocked",
        "sword_blocked_time",
        "arrow_usable",
        "rupee_reserve",
        "rupees_spare",
        "rupees_few",
    ]));
    link.extend(s(&["shove_land_dx", "shove_land_dy", "shove_frames"]));
    for bomb in ["bomb_fuse", "bomb_blast"] {
        link.extend(["live", "dx", "dy", "frames"].iter().map(|c| format!("{bomb}_{c}")));
    }

    let entity = s(&[
        "presence",
        "x",
        "y",
        "dx",
        "dy",
        "vx",
        "vy",
        "hp",
        "stun",
        "invincibility",
        "facing_N",
        "facing_S",
        "facing_W",
        "facing_E",
        "hurts_on_touch",
        "killable",
        "projectile",
        "blockable",
        "spawning",
        "dying",
        "active",
        "is_item",
        "item_lifetime",
        "is_treasure",
        "hidden",
        "carried",
        "is_tile_object",
        "immune_sword",
        "immune_boomerang",
        "immune_arrow",
        "immune_bomb",
        "immune_rod",
        "immune_fire",
        "touch_harms",
        "weapon_target",
        "touch_damage",
        "visible",
        "phase",
        "phase_time",
        "in_line",
        "bomb_proximity",
    ]);

    let mut history = vec!["has_last_action".to_string()];
    history.extend(ActionKind::ALL.iter().map(|k| format!("kind_{}", k.name())));
    history.extend(DIRECTIONS.iter().map(|d| format!("dir_{}", d.name())));
    // By the duration head's slot: a slot's length depends on the action kind (schema 11).
    history.extend((0..DURATIONS.len()).map(|i| format!("duration_{i}")));
    history.push("frames".into());
    history.extend(
        Interrupt::ALL
            .iter()
            .map(|i| format!("interrupt_{}", i.name())),
    );
    history.push("room_changed".into());
    history.extend(
        DIR_BITS
            .iter()
            .map(|(d, _)| format!("entered_from_{}", d.name())),
    );

    let mut objective: Vec<String> = DIR_BITS
        .iter()
        .map(|(d, _)| format!("next_room_{}", d.name()))
        .collect();
    objective.extend(OBJECTIVE_KINDS.iter().map(|k| format!("objective_{k}")));

    let mut target: Vec<String> = DIR_BITS
        .iter()
        .map(|(d, _)| format!("target_{}", d.name()))
        .collect();
    target.extend(s(&[
        "target_distance",
        "target_dx",
        "target_dy",
        "target_is_item",
    ]));

    let entity_rel = s(&[
        "dx", "dy", "gap_x", "gap_y", "gap", "touching", "in_row", "in_column", "dx_coarse", "dy_coarse",
    ]);
    let mut entity_contact = s(&["vx", "vy", "harms"]);
    for group in ["contact", "closest", "wall_contact", "wall_closest"] {
        entity_contact.extend(["stand", "N", "S", "W", "E"].iter().map(|m| format!("{group}_{m}")));
    }
    let mut entity_threat = Vec::with_capacity(ENTITY_THREAT_SIZE);
    for group in ["soon", "near"] {
        entity_threat.extend(["stand", "N", "S", "W", "E"].iter().map(|m| format!("{group}_{m}")));
    }
    entity_threat.extend(s(&["lane_ready", "lane_wait", "lane_in", "lane_soon", "bomb_carrier"]));
    let chase = s(&[
        "other", "target_dx", "target_dy", "flip_time", "hotspot_dx", "hotspot_dy", "mirror_gap", "target_belief",
    ]);
    let entity_chase = s(&[
        "turns", "grid_time", "toward", "toward_N", "toward_S", "toward_W", "toward_E", "chance", "reverse",
        "timer_turn", "toward_link", "reverse_link",
    ]);
    let entity_shooter = s(&["loaded", "throw_time", "will_throw", "may_throw", "heat"]);
    let entity_wizzrobe = s(&[
        "blue", "walking", "walked", "stop_soon", "standing", "try_time", "land_NW", "land_NE", "land_SW", "land_SE",
        "teleporting", "land_dx", "land_dy", "turn_known", "turn_time", "turn_vertical",
    ]);

    FeatureNames {
        room_state: rs,
        link,
        entity,
        history,
        objective,
        target,
        entity_rel,
        entity_contact,
        entity_threat,
        chase,
        entity_chase,
        entity_shooter,
        entity_wizzrobe,
    }
}

/// One observation key: shape, integer vocabulary (int keys), dtype and bounds (`observation_space`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObsKeySpec {
    pub key: &'static str,
    pub shape: &'static [usize],
    /// Number of ids for integer keys (embedding size), None for float/bool keys.
    pub vocab: Option<usize>,
    /// numpy dtype name: "int64", "float32" or "bool".
    pub dtype: &'static str,
    pub low: f64,
    pub high: f64,
}

/// Every observation key, in `observation_space` order.
pub const OBS_SPEC: [ObsKeySpec; 17] = [
    ObsKeySpec {
        key: "room_id",
        shape: &[1],
        vocab: Some(ROOM_VOCAB),
        dtype: "int64",
        low: 0.0,
        high: (ROOM_VOCAB - 1) as f64,
    },
    ObsKeySpec {
        key: "room_state",
        shape: &[ROOM_STATE_SIZE],
        vocab: None,
        dtype: "float32",
        low: 0.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "link",
        shape: &[LINK_SIZE],
        vocab: None,
        dtype: "float32",
        low: -1.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "entity_types",
        shape: &[NUM_ENTITY_SLOTS],
        vocab: Some(ENTITY_VOCAB),
        dtype: "int64",
        low: 0.0,
        high: (ENTITY_VOCAB - 1) as f64,
    },
    ObsKeySpec {
        key: "entity_features",
        shape: &[NUM_ENTITY_SLOTS, ENTITY_FEATURE_SIZE],
        vocab: None,
        dtype: "float32",
        low: -1.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "grid",
        shape: &[GRID_ROWS, GRID_COLS],
        vocab: Some(NUM_TILE_CLASSES),
        dtype: "int64",
        low: 0.0,
        high: (NUM_TILE_CLASSES - 1) as f64,
    },
    ObsKeySpec {
        key: "history",
        shape: &[HISTORY_SIZE],
        vocab: None,
        dtype: "float32",
        low: 0.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "objective",
        shape: &[OBJECTIVE_SIZE],
        vocab: None,
        dtype: "float32",
        low: 0.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "target",
        shape: &[TARGET_SIZE],
        vocab: None,
        dtype: "float32",
        low: -1.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "action_mask",
        shape: &[MASK_SIZE],
        vocab: None,
        dtype: "bool",
        low: 0.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "entity_rel",
        shape: &[NUM_ENTITY_SLOTS, ENTITY_REL_SIZE],
        vocab: None,
        dtype: "float32",
        low: -12.0,
        high: 12.0,
    },
    ObsKeySpec {
        key: "entity_contact",
        shape: &[NUM_ENTITY_SLOTS, ENTITY_CONTACT_SIZE],
        vocab: None,
        dtype: "float32",
        low: -4.0,
        high: 4.0,
    },
    ObsKeySpec {
        key: "entity_threat",
        shape: &[NUM_ENTITY_SLOTS, ENTITY_THREAT_SIZE],
        vocab: None,
        dtype: "float32",
        low: 0.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "chase",
        shape: &[CHASE_SIZE],
        vocab: None,
        dtype: "float32",
        low: -1.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "entity_chase",
        shape: &[NUM_ENTITY_SLOTS, ENTITY_CHASE_SIZE],
        vocab: None,
        dtype: "float32",
        low: 0.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "entity_shooter",
        shape: &[NUM_ENTITY_SLOTS, ENTITY_SHOOTER_SIZE],
        vocab: None,
        dtype: "float32",
        low: 0.0,
        high: 1.0,
    },
    ObsKeySpec {
        key: "entity_wizzrobe",
        shape: &[NUM_ENTITY_SLOTS, ENTITY_WIZZROBE_SIZE],
        vocab: None,
        dtype: "float32",
        low: -1.0,
        high: 1.0,
    },
];

/// One observation (every key of `OBS_SPEC`, and the wand's two where the task has them).
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub room_id: i64,
    pub room_state: [f32; ROOM_STATE_SIZE],
    pub link: [f32; LINK_SIZE],
    pub entity_types: [i64; NUM_ENTITY_SLOTS],
    pub entity_features: [[f32; ENTITY_FEATURE_SIZE]; NUM_ENTITY_SLOTS],
    /// Tile classes, `[row][col]` (int64 in the Python-facing spec).
    pub grid: Grid,
    pub history: [f32; HISTORY_SIZE],
    pub objective: [f32; OBJECTIVE_SIZE],
    /// The walk to the nearest PBRS wavefront target (all zero with `obs.target` off).
    pub target: [f32; TARGET_SIZE],
    pub action_mask: [bool; MASK_SIZE],
    /// Schema 7: per entity slot, Link-relative geometry on the touch test's scale (`danger_blocks`).
    pub entity_rel: [[f32; ENTITY_REL_SIZE]; NUM_ENTITY_SLOTS],
    /// Schema 7: per entity slot, velocity, the touch rule and its extrapolation (`danger_blocks`).
    pub entity_contact: [[f32; ENTITY_CONTACT_SIZE]; NUM_ENTITY_SLOTS],
    /// Schema 8: per entity slot, range-aware contact, the shooter's lane, the bomb carrier (`threat_block`; all
    /// zero with `obs.threat` off).
    pub entity_threat: [[f32; ENTITY_THREAT_SIZE]; NUM_ENTITY_SLOTS],
    /// Schema 9: where the monsters are sent (`chase_blocks`; all zero with `obs.chase` off).
    pub chase: [f32; CHASE_SIZE],
    /// Schema 9: per entity slot, what a grid-point walker may do at its next grid point (`chase_blocks`; all zero
    /// with `obs.chase` off).
    pub entity_chase: [[f32; ENTITY_CHASE_SIZE]; NUM_ENTITY_SLOTS],
    /// Schema 10: per entity slot, when a shooter fires next (`shooter_block`).
    pub entity_shooter: [[f32; ENTITY_SHOOTER_SIZE]; NUM_ENTITY_SLOTS],
    /// Schema 11: per entity slot, a blue Wizzrobe's movement as a player could learn it (`wizzrobe_block`).
    pub entity_wizzrobe: [[f32; ENTITY_WIZZROBE_SIZE]; NUM_ENTITY_SLOTS],
    /// Schema 15, a task with `items: {wand}` alone: the wand's two keys (`crate::wand_obs`).
    pub wand: Option<WandBlock>,
}

/// `room_id` embedding index for (level, in_cave, room).
pub fn room_index(level: u8, in_cave: bool, room: u8) -> i64 {
    ((level as i64).min(NUM_LEVELS as i64 - 1) * 2 + in_cave as i64) * 128 + (room & 0x7F) as i64
}

/// Entity embedding id: ObjType, except dropped items ($60) use their item kind.
pub fn entity_type_id(obj_type: u8, obj_state: u8) -> i64 {
    if obj_type == OBJ_DROPPED_ITEM && obj_state < NUM_ITEM_IDS {
        return ITEM_TYPE_BASE + obj_state as i64;
    }
    (obj_type as i64).min(ITEM_TYPE_BASE - 1)
}

fn norm_x(x: f64) -> f64 {
    (x / 255.0).clamp(0.0, 1.0)
}

fn norm_y(y: f64) -> f64 {
    ((y - PLAY_Y0) / PLAY_H).clamp(0.0, 1.0)
}

fn b(v: bool) -> f32 {
    v as u8 as f32
}

/// The schema 6 per-type rules into an entity's features.
fn set_rules(f: &mut [f32; ENTITY_FEATURE_SIZE], rules: Rules) {
    f[e::TOUCH_HARMS] = rules.touch_harms;
    f[e::WEAPON_TARGET] = rules.weapon_target;
    f[e::VISIBLE] = rules.visible;
    f[e::PHASE] = rules.phase;
    f[e::PHASE_TIME] = rules.phase_time;
}

/// `touch_damage`: the hearts a touch of `obj_type` costs with ring grade `ring`, / 4, clamped.
fn touch_damage_feature(obj_type: u8, ring: u8) -> f32 {
    (touch_damage(obj_type, ring) / 4.0).min(1.0)
}

/// Which room edge Link stands at (seeds `entered_from` on reset).
fn entry_side_from_position(level: u8, x: i32, y: i32) -> Option<Direction> {
    let (up, down, left, right) = if level == 0 {
        (0x45, 0xD5, 0x08, 0xE8)
    } else {
        (0x5D, 0xBD, 0x20, 0xD0)
    };
    if y <= up {
        Some(Direction::N)
    } else if y >= down {
        Some(Direction::S)
    } else if x <= left {
        Some(Direction::W)
    } else if x >= right {
        Some(Direction::E)
    } else {
        None
    }
}

/// Schema 7's two per-entity blocks (`entity_rel` `[12, 10]`, `entity_contact` `[12, 23]`) from the RAM, the tile
/// grid and the entity features already built (round36.md "Observation v7 and the hit network"). Arithmetic on the
/// current state only: no emulator step, nothing looked ahead. Observation slot `i` is RAM object slot `i + 1`
/// (`backed` when that slot holds an object); the treasure slot and Gleeok's heads have only the observation's
/// position and `touch_harms`. Positions are the observation's (`x`, `y` back in pixels), Link's his RAM corner.
///
/// `entity_rel`: the middle-to-middle offset (asm:Obj_GetMiddle: x + 8, or + 4 for ObjAttr bit $40; y + 8) / 8 on
/// each axis, clipped to ±12 (the 9-pixel touch test is about one step); the gap on each axis before the test passes,
/// max(|d| - 8, 0) / 8, and the larger of the two (clipped to 0-12); touching (both under 9), in his row (|dy| under
/// 9), in his column (|dx| under 9); the offset / 64.
///
/// `entity_contact`: the velocity in pixels a frame (ObjDir, ObjQSpeedFrac / 64; `zelda::contact::velocity`); whether
/// it harms on touch now (asm:Link_CheckMonsterTouch: no clock, then live, ObjMetastate 0, ObjStunTimer 0, a shot
/// only in ObjState $10-$1F); then
/// for Link standing or walking N, S, W, E at 1.5 px a frame with the object moving straight on: how soon they touch
/// within 32 frames ((33 - t) / 33, 0 never) and how close they come (the gap / 32), once in straight lines and once
/// with both stopped at walls (Link where his lower half meets a tile he cannot cross; a walking monster likewise;
/// shots and fliers never). A slot that does not harm reads 0 and 2 (no contact, far); an empty slot all 0.
/// Schema 12: an object that hides its heading and is not drawn (`visible` 0 of a Red Wizzrobe, a Leever, the Zora:
/// `zelda::object_rules::hides_heading`; Ganon too under `obs.ganon_masked`, `ganon_masked`) has velocity 0 and does
/// not harm (it is not tested against Link while not drawn; Ganon's touch is, but from no place a player sees), so its
/// `entity_contact` row is 0, 0, 0 and then 0 and 2; `entity_rel` is geometry from where the observation shows it.
/// The clock (2.0.3.0, the owner, Dec 4; `InvClock` `$66C` held, `~/zelda/2.0.3.0-clocks.md` §1A): nothing harms on
/// touch and a monster the clock stops has velocity 0 (`zelda::contact::frozen`: not a shot in flight, nor Gohma,
/// Manhandla, Gleeok, Patra, Ganon or a blade trap, which move on), so every row reads standing and harmless: 0 and 2.
/// Schema 13 (2.0.4.0, docs/observation-2.0.4.0.md): a fireball's velocity is its own pair after its hold
/// (`zelda::contact::fireball_velocity`); a monster flashing from a weapon hit does not harm unless it tests its own
/// touch (`zelda::contact::touches_while_flashing`), nor a Patra child before every child is out; a Patra child moves
/// on its orbit (`zelda::threat::orbit_path`: velocity its next frame's move, both forecasts along the path, no wall
/// stop). Every other value equals `scripts/experiments/r36_hit_bench.py`'s `rel`, `ramvel`, `contact`, `wall`
/// (harms once), the clock, fireball and flashing rules too; the bench does not model the orbit.
pub fn danger_blocks(
    ram: &[u8],
    grid: &Grid,
    feats: &[[f32; ENTITY_FEATURE_SIZE]; NUM_ENTITY_SLOTS],
    ganon_masked: bool,
) -> (
    [[f32; ENTITY_REL_SIZE]; NUM_ENTITY_SLOTS],
    [[f32; ENTITY_CONTACT_SIZE]; NUM_ENTITY_SLOTS],
) {
    let mut rel = [[0f32; ENTITY_REL_SIZE]; NUM_ENTITY_SLOTS];
    let mut con = [[0f32; ENTITY_CONTACT_SIZE]; NUM_ENTITY_SLOTS];
    let link_travel = link_travel(ram, grid);
    for i in 0..NUM_ENTITY_SLOTS {
        let Some(m) = EntityMotion::new(ram, grid, &feats[i], i, ganon_masked) else {
            continue;
        };
        let (dx, dy) = (m.dx, m.dy);
        let (gx, gy) = ((dx.abs() - 8.0).max(0.0), (dy.abs() - 8.0).max(0.0));
        let near = |d: f32| b(d.abs() < contact::TOUCH);
        rel[i] = [
            (dx / 8.0).clamp(-12.0, 12.0),
            (dy / 8.0).clamp(-12.0, 12.0),
            (gx / 8.0).clamp(0.0, 12.0),
            (gy / 8.0).clamp(0.0, 12.0),
            (gx.max(gy) / 8.0).clamp(0.0, 12.0),
            near(dx) * near(dy),
            near(dy),
            near(dx),
            dx / 64.0,
            dy / 64.0,
        ];

        let c = &mut con[i];
        (c[0], c[1], c[2]) = (m.vx, m.vy, b(m.harms));
        for k in 0..contact::MOTIONS.len() {
            let (straight, walled) = if m.harms {
                let straight = contact::approach(|t| m.straight(k, t));
                let walled = contact::approach(|t| m.walled(&link_travel, k, t));
                (straight, walled)
            } else {
                ((0.0, 2.0), (0.0, 2.0))
            };
            (c[3 + k], c[8 + k], c[13 + k], c[18 + k]) = (straight.0, straight.1, walled.0, walled.1);
        }
    }
    (rel, con)
}

/// Pixels Link can walk N, S, W, E before a wall stops him ([`contact::travel`] from his RAM corner).
fn link_travel(ram: &[u8], grid: &Grid) -> [f32; 4] {
    let (lx, ly) = (ram[OBJ_X] as f32, ram[OBJ_Y] as f32);
    TARGET_STEPS.map(|(ux, uy)| contact::travel(lx, ly, ux as f32, uy as f32, grid))
}

/// Frames of a Patra child's orbit [`EntityMotion`] keeps: the longer of the contact and threat horizons.
const ORBIT_FRAMES: usize = if contact::HORIZON > threat::HORIZON { contact::HORIZON } else { threat::HORIZON };

/// What the touch rule's extrapolation needs of one present entity slot (`danger_blocks`, `threat_block`): its
/// RAM slot when it has one, the middle-to-middle offset from Link, its RAM velocity, whether it harms on touch, and
/// how far a wall lets it walk on; for a Patra child (schema 13) its orbit instead of a straight line.
struct EntityMotion {
    slot: Option<usize>,
    backed: bool,
    dx: f32,
    dy: f32,
    vx: f32,
    vy: f32,
    harms: bool,
    speed: f32,
    ux: f32,
    uy: f32,
    mob_travel: f32,
    /// A Patra child's displacement from where it stands after `t` frames, `t` in `0..=ORBIT_FRAMES`
    /// (`zelda::threat::orbit_path`; later frames hold the last).
    orbit: Option<[(f32, f32); ORBIT_FRAMES + 1]>,
}

/// An object of `obj_type` hides its heading while it is not drawn: `zelda::object_rules::hides_heading`, and Ganon
/// under `obs.ganon_masked` (GanonScout, Dec 8: the MASK arm).
fn hides(obj_type: u8, ganon_masked: bool) -> bool {
    hides_heading(obj_type) || (ganon_masked && obj_type == enemy::GANON)
}

impl EntityMotion {
    /// Observation slot `i` (RAM slot `i + 1`), None when empty; `ganon_masked`: `obs.ganon_masked` ([`hides`]).
    fn new(
        ram: &[u8],
        grid: &Grid,
        f: &[f32; ENTITY_FEATURE_SIZE],
        i: usize,
        ganon_masked: bool,
    ) -> Option<EntityMotion> {
        if f[e::PRESENCE] <= 0.0 {
            return None;
        }
        let (lx, ly) = (ram[OBJ_X] as f32, ram[OBJ_Y] as f32);
        let slot = (i < TREASURE_SLOT).then_some(i + 1);
        let (obj_type, attr) = slot.map_or((0, 0), |s| contact::slot_type(ram, s));
        let backed = obj_type != 0;
        let x = (f[e::X] * 255.0).round_ties_even();
        let y = (f[e::Y] * 176.0).round_ties_even() + 64.0;
        let dx = x + if backed { contact::middle_x(attr) } else { 8.0 } - (lx + 8.0);
        let dy = y + 8.0 - (ly + 8.0);
        // Schema 12: an object that hides its heading (`zelda::object_rules::hides_heading`; Ganon only under
        // `obs.ganon_masked`) and is not drawn has no velocity a player sees and, in the game, no touch: its update
        // returns before the test (asm:Wizzrobe_Red_State0Hidden, asm:Burrower_AnimateDrawAndCheckCollisions in state
        // 0, asm:Zora_Update under the clock; invisible Ganon's touch is tested, from a place no player sees). Its row
        // reads as any slot that does not harm: no contact, far. The position it is shown at (where it was last drawn)
        // is no place it can touch from.
        let unseen = backed && f[e::VISIBLE] == 0.0 && hides(obj_type, ganon_masked);
        // Schema 13: a Patra child moves on its orbit (its ObjDir `$80` reads as standing to `contact::velocity`).
        let orbit = slot.filter(|_| backed && !unseen).and_then(|s| threat::orbit_path(ram, s)).map(|path| {
            let (ox, oy) = (ram[OBJ_X + i + 1] as f32, ram[OBJ_Y + i + 1] as f32);
            let mut disp = [(0.0f32, 0.0f32); ORBIT_FRAMES + 1];
            for (d, (px, py)) in disp[1..].iter_mut().zip(path) {
                *d = (px - ox, py - oy);
            }
            disp
        });
        let (vx, vy) = match (slot, &orbit) {
            (_, Some(disp)) => disp[1],
            (Some(s), None) if !unseen => contact::velocity(ram, s),
            _ => (0.0, 0.0),
        };
        let harms = match slot {
            Some(s) if backed => !unseen && contact::harms_on_touch(ram, s),
            _ => f[e::TOUCH_HARMS] > 0.0,
        };
        let speed = vx.hypot(vy);
        let walker = harms
            && backed
            && orbit.is_none()
            && (vx != 0.0 || vy != 0.0)
            && slot.is_some_and(|s| contact::walks(ram, s));
        let mob_travel = if walker {
            contact::travel(x, y, vx / speed, vy / speed, grid)
        } else {
            contact::UNSTOPPED
        };
        let (ux, uy) = if speed > 0.0 { (vx / speed.max(1e-6), vy / speed.max(1e-6)) } else { (0.0, 0.0) };
        Some(EntityMotion { slot, backed, dx, dy, vx, vy, harms, speed, ux, uy, mob_travel, orbit })
    }

    /// The middles' offset after `t` frames in straight lines, Link in motion `k` of `contact::MOTIONS` (a Patra child
    /// on its orbit).
    fn straight(&self, k: usize, t: f32) -> (f32, f32) {
        let (mx, my) = contact::MOTIONS[k];
        if let Some(disp) = &self.orbit {
            let (ox, oy) = disp[(t as usize).min(ORBIT_FRAMES)];
            let link = contact::LINK_SPEED * t;
            return (self.dx + ox - mx * link, self.dy + oy - my * link);
        }
        let (svx, svy) = (self.vx - mx * contact::LINK_SPEED, self.vy - my * contact::LINK_SPEED);
        (self.dx + svx * t, self.dy + svy * t)
    }

    /// The middles' offset after `t` frames with both stopped at walls, Link in motion `k` of `contact::MOTIONS` (a
    /// Patra child flies its orbit over every tile).
    fn walled(&self, link_travel: &[f32; 4], k: usize, t: f32) -> (f32, f32) {
        let (mx, my) = contact::MOTIONS[k];
        let link = if k == 0 { 0.0 } else { (contact::LINK_SPEED * t).min(link_travel[k - 1]) };
        let (ox, oy) = match &self.orbit {
            Some(disp) => disp[(t as usize).min(ORBIT_FRAMES)],
            None => {
                let mob = (self.speed * t).min(self.mob_travel);
                (self.ux * mob, self.uy * mob)
            }
        };
        ((self.dx + ox) - mx * link, (self.dy + oy) - my * link)
    }
}

/// The choices `threat_block` makes (the hit bench screens them, round40.md; the observation uses the default).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreatParams {
    /// Frames ahead the contact and lane columns look; beyond it a touch is "not soon" (0).
    pub horizon: usize,
    /// Frames past the time Link needs to leave a lane during which a shot's arrival still counts.
    pub lane_slack: f32,
    /// No touch counts while Link's invincibility timer (`$4F0`) runs, as in the game.
    pub invincibility: bool,
}

impl Default for ThreatParams {
    fn default() -> Self {
        ThreatParams { horizon: threat::HORIZON, lane_slack: threat::LANE_SLACK, invincibility: true }
    }
}

/// The fresh generation's per-entity danger block (`entity_threat` `[12, 15]`; round40.md "Observation v7's danger
/// block"), range-aware: what can touch Link within `params.horizon` frames, and the owner's shooter's threat lane.
/// Arithmetic on the current state only, like `danger_blocks` (the same positions, velocities, touch rule and wall
/// stops). Columns:
/// - 0-4 `soon_{stand,N,S,W,E}`: Link standing or walking that way at 1.5 px a frame, the object moving on at its
///   velocity, both stopped at walls: the first frame `t` from Link's invincibility timer on (no touch harms him
///   before it ends) at which the touch test passes, `(H + 1 - t) / (H + 1)`; 0 when none by the horizon `H` or the
///   object does not harm.
/// - 5-9 `near_{stand,N,S,W,E}`: the smallest gap before the test passes over frames `0..=H`, / 16, at most 1 (1:
///   never within 16 px in the horizon, or it does not harm).
/// - 10-13 `lane_ready`, `lane_wait`, `lane_in`, `lane_soon` (shooters and, schema 13, the blue Wizzrobe:
///   `zelda::threat::lane`): it can fire (its shot not flying, no clock held; a blue Wizzrobe not teleporting); the
///   frames until its next shot can leave / 32, at most 1 (a Goriya's timer as `watch` lets a player know it, schema
///   11; a blue Wizzrobe's beat as the watch counts it, 0 before a shot was seen); Link's middle in the lane its
///   shot would fly (within the shot's reach and, for a rock, before a wall; a blue Wizzrobe's own cast test:
///   `zelda::threat::wizzrobe_lane`); the shot's arrival `t` as `soon`, kept only while `t` is at most the horizon and
///   at most the frames Link needs to step out of the lane (sideways where a wall lets him; out of a blue Wizzrobe's
///   cast lane when he can by its beat) plus `params.lane_slack`: off where he can still leave.
/// - 14 `bomb_carrier`: `carriers[i]` (the builder's: this monster's death may drop bombs, as far as a player can
///   tell: `bomb_carriers`).
///
/// An empty slot is all 0; the treasure slot and Gleeok's heads have no RAM slot and no lane. Schema 12: an object
/// that hides its heading and is not drawn (`danger_blocks`) does not harm: `soon_*` 0, `near_*` 1. Under the clock
/// (2.0.3.0) nothing harms and no lane is ready: `soon_*` 0, `near_*` 1, `lane_*` 0.
pub fn threat_block(
    ram: &[u8],
    grid: &Grid,
    feats: &[[f32; ENTITY_FEATURE_SIZE]; NUM_ENTITY_SLOTS],
    carriers: &[bool; NUM_ENTITY_SLOTS],
    watch: &Watch,
    params: ThreatParams,
    ganon_masked: bool,
) -> [[f32; ENTITY_THREAT_SIZE]; NUM_ENTITY_SLOTS] {
    let mut out = [[0f32; ENTITY_THREAT_SIZE]; NUM_ENTITY_SLOTS];
    let link_travel = link_travel(ram, grid);
    let h = params.horizon;
    let from = if params.invincibility { ram[threat::OBJ_INVINCIBILITY_TIMER] as usize } else { 0 };
    for i in 0..NUM_ENTITY_SLOTS {
        let Some(m) = EntityMotion::new(ram, grid, &feats[i], i, ganon_masked) else {
            continue;
        };
        let c = &mut out[i];
        for k in 0..contact::MOTIONS.len() {
            (c[k], c[5 + k]) = if m.harms {
                let (first, closest) = threat::first_touch(|t| m.walled(&link_travel, k, t), from, h);
                (threat::soon(first, h), (closest / threat::NEAR_SCALE).min(1.0))
            } else {
                (0.0, 1.0)
            };
        }
        if let Some(lane) = m.slot.filter(|_| m.backed).and_then(|s| threat::lane(ram, s, grid, watch)) {
            c[10] = b(lane.ready);
            c[11] = if lane.ready { (lane.wait / 32.0).min(1.0) } else { 0.0 };
            c[12] = b(lane.inside);
            c[13] = match lane.arrival {
                Some(t) if t <= h as f32 && t <= lane.leave + params.lane_slack => {
                    threat::soon(Some(t.ceil() as usize), h)
                }
                _ => 0.0,
            };
        }
        c[14] = b(carriers[i]);
    }
    out
}

/// Schema 9's two blocks (round40.md "The chase target"; `zelda::chase`): where the monsters are sent and what each
/// grid-point walker may do at its next grid point. Arithmetic on the current RAM and `watch` (no emulator step, no
/// random byte, no timer a random byte drew, and since schema 11 none of the chase flag's bytes `$4A`, `$60-$62`: the
/// target is the watch's belief, `zelda::belief`, updated only by the monsters' decisions a player sees). Observation
/// slot `i` is RAM object slot `i + 1`; the treasure slot is all 0.
///
/// `chase` (`[8]`): `other` (the chance the monsters are sent to the stored point, not Link); `target_dx`,
/// `target_dy` (the target the belief favours minus Link's corner, / 255: 0 while it is Link); `flip_time` (the
/// expected frames to the next flip of the flag over the belief, / 70); `hotspot_dx`, `hotspot_dy` (Link's corner
/// minus the mirror's fixed point 127.5, / 128, clipped); `mirror_gap` (the larger axis gap between Link and his
/// mirror, |2v - 255|, / 255); `target_belief` (the belief's weight on the favoured target).
///
/// `entity_chase` (`[12, 12]`), for a monster `zelda::chase::turn_toward` covers (the wanderers and the Goriya rule; a
/// live one that is not knocked back, stunned or frozen by the clock; schema 12: not a Blue Leever under ground, whose
/// place and heading there are hidden, `zelda::object_rules::unseen`) against the favoured target, else all 0: `turns`
/// 1; `grid_time` (frames to the frame it decides at its next grid point, / 64, at most 1); `toward` (the target is
/// within its turn window there: 8 px on an axis for a wanderer, $51 on the longer axis for the Goriya rule);
/// `toward_{N,S,W,E}` (the direction of that turn); `chance` (the chance it is taken there: (rate + 1) / 256 a decision
/// over the decisions it makes at the point, 1 for the Goriya rule; 0 without `toward`); `reverse` (that turn is a
/// reversal: the target behind it on its line); `timer_turn` (a wanderer: the chance its turn timer is out by then,
/// over the reloads still possible since the turn watched last, `zelda::chase::timer_turn_chance`; schema 9-10 read
/// the drawn timer); `toward_link`, `reverse_link` (the same test with Link's own corner as the target: a turn at him,
/// and whether it reverses onto him: the owner's "don't chase").
pub fn chase_blocks(ram: &[u8], watch: &Watch) -> ([f32; CHASE_SIZE], [[f32; ENTITY_CHASE_SIZE]; NUM_ENTITY_SLOTS]) {
    use zelda::chase;
    let belief = watch.belief(ram);
    let ((tx, ty), sure) = belief.favoured(Watch::link_target(ram));
    let (lx, ly) = (ram[OBJ_X] as f32, ram[OBJ_Y] as f32);
    let gap = |v: f32| (2.0 * v - 255.0).abs();
    let global = [
        belief.other().clamp(0.0, 1.0),
        ((tx as f32 - lx) / 255.0).clamp(-1.0, 1.0),
        ((ty as f32 - ly) / 255.0).clamp(-1.0, 1.0),
        (belief.flip_expected(ram[chase::LONG_TIMER_CYCLE]) / chase::FLIP_MAX as f32).min(1.0),
        ((lx - chase::HOTSPOT) / 128.0).clamp(-1.0, 1.0),
        ((ly - chase::HOTSPOT) / 128.0).clamp(-1.0, 1.0),
        gap(lx).max(gap(ly)) / 255.0,
        sure.clamp(0.0, 1.0),
    ];
    let mut per = [[0f32; ENTITY_CHASE_SIZE]; NUM_ENTITY_SLOTS];
    for (i, row) in per.iter_mut().enumerate().take(TREASURE_SLOT) {
        if zelda::object_rules::unseen(ram, i + 1) {
            continue;
        }
        let Some(t) = chase::turn_toward(ram, i + 1, (tx, ty)) else {
            continue;
        };
        let timer_turn = match t.rule {
            chase::Rule::Wanderer(_) => {
                let memory = watch.slot(i + 1);
                let turn = if memory.kind == ram[OBJ_TYPE + i + 1] { memory.turn } else { Default::default() };
                chase::timer_turn_chance(&turn, t.point.frames)
            }
            chase::Rule::Goriya => 0.0,
        };
        let dir = t.toward.unwrap_or(0);
        *row = [
            1.0,
            (t.point.frames as f32 / chase::MAX_FRAMES as f32).min(1.0),
            b(t.toward.is_some()),
            b(dir == 8),
            b(dir == 4),
            b(dir == 2),
            b(dir == 1),
            t.chance,
            b(t.reverse()),
            timer_turn,
            b(t.toward_link.is_some()),
            b(t.reverse_link()),
        ];
    }
    (global, per)
}

/// Schema 10's block, a full member since schema 11 (round40.md "The Goriya teacher", "Every shooter";
/// docs/observation-2.0.2.0.md; `zelda::shooter`): when each shooter fires next, from the current RAM and `watch`, the
/// frames a player watched (`zelda::watch`; no emulator step, no random byte read, no timer a random byte drew).
/// Observation slot `i` is RAM object slot `i + 1`; the treasure slot and any object `zelda::shooter::throw` does not
/// cover are all 0. Covered: the Goriyas `$05/$06`, Lynels `$01/$02`, Moblins `$03/$04`, Octoroks `$07-$0A`, the Zora
/// `$11`, Aquamentus `$3D`, Gohma `$33/$34`, the red Wizzrobe `$24`.
///
/// `entity_shooter` (`[12, 5]`): `loaded` (it holds its next shot and can act: a Goriya live, not waiting for its
/// boomerang, not stunned, no clock; each type's reading in `zelda::shooter`); `throw_time` (1 − the frames until its
/// timer lets it shoot / 112 while loaded, at least 0: a walking shooter's stand, the Zora's surfacing, ...; a
/// Goriya's and Aquamentus's hidden draw as its expectation; 0 otherwise); `will_throw` (the chance it shoots within
/// the next 16 frames, the room as it stands); `may_throw` (the chance every condition of its shot but a red Goriya's
/// random byte holds on the next frame); `heat` (a red Goriya or red walking shooter: 1 − the chance the game's
/// register holds no pass of its gate over the frames in a row it could have acted and did not, reaching 1 at the
/// longest wait the register allows).
pub fn shooter_block(ram: &[u8], watch: &Watch) -> [[f32; ENTITY_SHOOTER_SIZE]; NUM_ENTITY_SLOTS] {
    let mut out = [[0f32; ENTITY_SHOOTER_SIZE]; NUM_ENTITY_SLOTS];
    for (i, row) in out.iter_mut().enumerate().take(TREASURE_SLOT) {
        if let Some(t) = zelda::shooter::throw(ram, i + 1, watch) {
            *row = [b(t.loaded), t.throw_time, t.will_throw, t.may_throw, t.heat];
        }
    }
    out
}

/// Walking frames that map `walked` to 1 (the longest phase walks 240).
const WIZZROBE_WALK_SCALE: f32 = 256.0;
/// Frames of the stand before a teleport try.
const WIZZROBE_STAND: f32 = 14.0;
/// Walking frames between two turns toward Link.
const WIZZROBE_TURN_PERIOD: f32 = 128.0;

/// Schema 11's block (docs/observation-2.0.2.0.md "Blue Wizzrobe"; `zelda::wizzrobe`): each blue Wizzrobe's movement
/// as a player could learn it, from the RAM image (`image`: CPU RAM then PRG-RAM, the room's tiles) and `watch`.
/// Observation slot `i` is RAM object slot `i + 1`; any other object, and the treasure slot, is all 0.
///
/// `entity_wizzrobe` (`[12, 16]`): `blue` 1; `walking`; `walked` (frames since its walking phase began / 256, at most
/// 1); `stop_soon` (while walking, the chance its stand begins within the next 16 frames over the phase lengths still
/// possible); `standing`; `try_time` (while standing, frames to its teleport try / 14); `land_{NW,NE,SW,SE}` (that
/// diagonal's landing tile is walkable); `teleporting`; `land_dx`, `land_dy` (while teleporting, its landing corner
/// minus Link's / 128, clipped); `turn_known` (a turn toward Link has been seen); `turn_time` (then, walking frames to
/// the next / 128, at most 1); `turn_vertical` (then, that turn's axis). Under the clock (2.0.3.0, the owner, Dec 4: "a
/// frozen Wizzrobe's timer held") it neither walks, stands nor teleports (`walking`, `stop_soon`, `standing`,
/// `try_time`, `teleporting`, `land_dx/dy` 0) and `walked` holds what the watch had when the clock came.
pub fn wizzrobe_block(image: &[u8], watch: &Watch) -> [[f32; ENTITY_WIZZROBE_SIZE]; NUM_ENTITY_SLOTS] {
    let mut out = [[0f32; ENTITY_WIZZROBE_SIZE]; NUM_ENTITY_SLOTS];
    let (lx, ly) = (image[OBJ_X] as f32, image[OBJ_Y] as f32);
    for (i, row) in out.iter_mut().enumerate().take(TREASURE_SLOT) {
        let Some(w) = zelda::wizzrobe::blue(image, i + 1, &watch.slot(i + 1), threat::HORIZON as u32) else {
            continue;
        };
        let (land_dx, land_dy) = match w.landing {
            Some((x, y)) => (((x as f32 - lx) / 128.0).clamp(-1.0, 1.0), ((y as f32 - ly) / 128.0).clamp(-1.0, 1.0)),
            None => (0.0, 0.0),
        };
        *row = [
            1.0,
            b(w.walking),
            (w.walked as f32 / WIZZROBE_WALK_SCALE).min(1.0),
            w.stop_soon,
            b(w.standing),
            w.try_frames as f32 / WIZZROBE_STAND,
            b(w.landings[0]),
            b(w.landings[1]),
            b(w.landings[2]),
            b(w.landings[3]),
            b(w.teleporting),
            land_dx,
            land_dy,
            b(w.turn_known),
            (w.turn_frames as f32 / WIZZROBE_TURN_PERIOD).min(1.0),
            b(w.turn_vertical),
        ];
    }
    out
}

/// `entity_threat`'s `bomb_carrier` per observation slot: the monsters whose death may drop bombs now, by the owner's
/// Metric B, so the metric and the flag are one definition (`zelda::bomb_windows::bomb_carriers`: while
/// `bomb_carrier_window` is open, each monster `is_bomb_carrier` says is one; the route's carrier targets are the same
/// list until the step's goal is met, `zelda::objectives::GameCompletion::step_goal_met`, after which the column
/// still names them and the objective does not). Schema 12: the Gibdo in object slot 1, which the game gives no drop,
/// is left out only where the room's treasure was seen on it in this visit (`state`'s watch); otherwise it is lit like
/// the others, as a player could not tell it apart. Link's own bombs are the objective's (`Objective::own_bombs`: the
/// bag less the cheated bombs in it, round 40, so a cheated wall bomb never closes the window; the observation's
/// `bombs` still reads the bag), the bomb rule is the mask's BOMB, and every monster must die when the objective is
/// FIGHT. RAM object slot `e.index` (1-11) is observation slot `e.index - 1`.
fn bomb_carriers(state: &GameView, objective: &Objective, mask: &ActionMask) -> [bool; NUM_ENTITY_SLOTS] {
    let mut out = [false; NUM_ENTITY_SLOTS];
    let bomb_rule = mask.kind[ActionKind::Bomb.index()];
    let kill_all = objective.kind == ObjectiveKind::Fight;
    for e in zelda::bomb_windows::bomb_carriers(state, objective.own_bombs, bomb_rule, kill_all) {
        let slot = e.index as usize;
        if (1..=TREASURE_SLOT).contains(&slot) {
            out[slot - 1] = true;
        }
    }
    out
}

/// Builds observations, keeping the memory velocities and history need: one per environment, `reset` at every
/// episode start (or chain specialist switch).
#[derive(Clone, Debug)]
pub struct ObservationBuilder {
    pub objective: bool,
    /// Fill the `target` block (`obs.target`).
    pub target: bool,
    /// The route's bomb reserve at the step Link plays (`GameCompletion::bomb_reserve`), for the `link` block;
    /// the env sets it before every observation.
    pub bomb_reserve: u8,
    /// The route's rupee reserve at the step Link plays (`GameCompletion::rupee_reserve`), for the `link` block;
    /// the env sets it before every observation (0 until the route carries one).
    pub rupee_reserve: u8,
    /// What positions show for a hidden object of a `zelda::object_rules::HIDDEN_POSITION_TYPES` type
    /// (`obs.hidden_positions`).
    pub hidden_positions: HiddenPositions,
    /// Fill the `entity_threat` block (`obs.threat`; zeros otherwise).
    pub threat: bool,
    /// Fill the `chase` and `entity_chase` blocks (`obs.chase`; zeros otherwise).
    pub chase: bool,
    /// Ganon while invisible shows no facing, RAM velocity or touch forecast (`obs.ganon_masked`; the env hands the
    /// builder the objective as a player can know it, `crate::objective::observed`).
    pub ganon_masked: bool,
    /// Build the wand's two keys (`items: {wand}`; `crate::wand_obs`).
    pub wand: bool,
    prev_room: Option<(u8, bool, u8)>,
    prev_types: [i64; NUM_ENTITY_SLOTS],
    prev_xy: [[f32; 2]; NUM_ENTITY_SLOTS],
    /// `last_seen`: where each slot's object was at its last visible observation in this room, if ever. Handed to the
    /// session after every observation the env builds (`ObservationBuilder::last_seen`, `zelda::watch::LastSeen`) so a
    /// state saved with the watch carries it, and taken back by `reset` in the same room.
    last_seen: [Option<[f32; 2]>; NUM_ENTITY_SLOTS],
    /// The slot's object was shown hidden (not at its RAM position) in the previous observation.
    was_hidden: [bool; NUM_ENTITY_SLOTS],
    entered_from: Option<Direction>,
}

impl ObservationBuilder {
    pub fn new(objective: bool, target: bool) -> ObservationBuilder {
        ObservationBuilder {
            objective,
            target,
            bomb_reserve: 0,
            rupee_reserve: 0,
            hidden_positions: HiddenPositions::LastSeen,
            threat: false,
            chase: false,
            ganon_masked: false,
            wand: false,
            prev_room: None,
            prev_types: [0; NUM_ENTITY_SLOTS],
            prev_xy: [[0.0; 2]; NUM_ENTITY_SLOTS],
            last_seen: [None; NUM_ENTITY_SLOTS],
            was_hidden: [false; NUM_ENTITY_SLOTS],
            entered_from: None,
        }
    }

    /// The builder with `obs.hidden_positions` = `mode`.
    pub fn with_hidden_positions(mut self, mode: HiddenPositions) -> ObservationBuilder {
        self.hidden_positions = mode;
        self
    }

    /// The builder with `obs.threat` = `on`.
    pub fn with_threat(mut self, on: bool) -> ObservationBuilder {
        self.threat = on;
        self
    }

    /// The builder with `obs.chase` = `on`.
    pub fn with_chase(mut self, on: bool) -> ObservationBuilder {
        self.chase = on;
        self
    }

    /// The builder with `obs.ganon_masked` = `on`.
    pub fn with_ganon_masked(mut self, on: bool) -> ObservationBuilder {
        self.ganon_masked = on;
        self
    }

    /// The builder with the wand's keys (`items: {wand}`, a 100% task's; `crate::wand_obs`) when `on`.
    pub fn with_wand(mut self, on: bool) -> ObservationBuilder {
        self.wand = on;
        self
    }

    /// The first observation of an episode (no previous action; velocities zero).  `wavefront` is the PBRS
    /// wavefront of `state` (the `target` block's source).
    ///
    /// What the observations before remembered of hidden-position objects comes back from the watch
    /// (`zelda::watch::LastSeen`, the owner's E1: a state saved inside a room carries it in its file) when it is of
    /// this room: each row whose object is of the same type is shown where it was last drawn, as the play that saved
    /// the state showed it. Velocities stay zero (no frames since) and nothing else is carried: whether a row was
    /// hidden the observation before matters only to the next velocity, which this observation's own rows decide.
    pub fn reset(
        &mut self,
        state: &GameView,
        objective: &Objective,
        wavefront: Option<&Wavefront>,
        mask: &ActionMask,
    ) -> Observation {
        let rs = decode_room_state(state.ram());
        let saved = state.watch().last_seen();
        if saved.room == Some((rs.level, rs.in_cave, rs.room)) {
            (self.prev_room, self.prev_types, self.last_seen) = (saved.room, saved.types, saved.at);
        } else {
            (self.prev_room, self.prev_types) = (None, [0; NUM_ENTITY_SLOTS]);
        }
        self.was_hidden = [false; NUM_ENTITY_SLOTS];
        let p = state.link.position;
        self.entered_from = entry_side_from_position(state.level(), p.x, p.y);
        self.build_state(state, objective, wavefront, mask, None, 0, None, false)
    }

    /// What this builder remembers of hidden-position objects after its last observation, for the session's watch
    /// (`zelda::Session::set_last_seen`): saved with it in a state file.
    pub fn last_seen(&self) -> zelda::watch::LastSeen {
        zelda::watch::LastSeen { room: self.prev_room, types: self.prev_types, at: self.last_seen }
    }

    /// The observation after a step to `state`: `change.state`, or the state a RAM fix-up after the action rebuilt
    /// (the cheated items, `zelda::cheats`); `objective` and `wavefront` belong to `state`.  A maze loop
    /// (`Change::maze_loop`) is a room change: `room_changed`, `entered_from` the edge Link stands at, fresh velocities.
    pub fn build(
        &mut self,
        change: &Change,
        state: &GameView,
        objective: &Objective,
        wavefront: Option<&Wavefront>,
        mask: &ActionMask,
    ) -> Observation {
        self.build_state(
            state,
            objective,
            wavefront,
            mask,
            Some(&change.action),
            change.frames,
            change.interrupt,
            change.maze_loop().is_some(),
        )
    }

    /// The first observation of a run that goes on in a new builder (`crate::kept`), as the builder of the run it
    /// continues would have built it on entering a room of the same policy: what that builder remembered of the room
    /// before is in the watch (`zelda::watch::LastSeen`), and of the last action the observation holds only what is
    /// given. The room is another than that memory's, so no velocity comes from it.
    #[allow(clippy::too_many_arguments)]
    pub fn resume(
        &mut self,
        state: &GameView,
        objective: &Objective,
        wavefront: Option<&Wavefront>,
        mask: &ActionMask,
        action: &Action,
        frames: u32,
        interrupt: Option<Interrupt>,
    ) -> Observation {
        let saved = state.watch().last_seen();
        (self.prev_room, self.prev_types, self.last_seen) = (saved.room, saved.types, saved.at);
        self.build_state(state, objective, wavefront, mask, Some(action), frames, interrupt, false)
    }

    /// The observation `frames` frames after the builder's last one with no action between, for a caller that runs the
    /// frames itself (`Session::press`: probes, and tests that watch a room frame by frame): the measured velocities
    /// and what the builder remembers of hidden objects move on as after a step.
    pub fn after_frames(
        &mut self,
        state: &GameView,
        objective: &Objective,
        wavefront: Option<&Wavefront>,
        mask: &ActionMask,
        frames: u32,
    ) -> Observation {
        self.build_state(state, objective, wavefront, mask, None, frames, None, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_state(
        &mut self,
        state: &GameView,
        objective: &Objective,
        wavefront: Option<&Wavefront>,
        mask: &ActionMask,
        action: Option<&Action>,
        frames: u32,
        interrupt: Option<Interrupt>,
        looped: bool,
    ) -> Observation {
        let rs = decode_room_state(state.ram());
        let key = (rs.level, rs.in_cave, rs.room);
        let room_changed = looped || self.prev_room.is_some_and(|p| p != key);
        if looped {
            let p = state.link.position;
            self.entered_from = entry_side_from_position(state.level(), p.x, p.y);
        } else if room_changed {
            self.entered_from = direction_back(state, self.prev_room.unwrap());
        }
        let same_room = !looped && self.prev_room == Some(key);
        let (entity_types, entity_features) = self.entities(state, &rs, frames, same_room);
        self.prev_room = Some(key);
        let grid = build_grid(state, &rs);
        let (entity_rel, entity_contact) = danger_blocks(state.ram(), &grid, &entity_features, self.ganon_masked);
        let entity_threat = if self.threat {
            let carriers = bomb_carriers(state, objective, mask);
            let params = ThreatParams::default();
            threat_block(state.ram(), &grid, &entity_features, &carriers, state.watch(), params, self.ganon_masked)
        } else {
            [[0.0; ENTITY_THREAT_SIZE]; NUM_ENTITY_SLOTS]
        };
        let wand = self.wand.then(|| {
            // The monsters a player sees: one that isn't drawn has no columns and no shot is said to meet it.
            wand_block(state, &grid, |slot| entity_features[usize::from(slot) - 1][e::VISIBLE] > 0.0)
        });
        let (chase, entity_chase) = if self.chase {
            chase_blocks(state.ram(), state.watch())
        } else {
            ([0.0; CHASE_SIZE], [[0.0; ENTITY_CHASE_SIZE]; NUM_ENTITY_SLOTS])
        };
        let entity_shooter = shooter_block(state.ram(), state.watch());
        let entity_wizzrobe = wizzrobe_block(state.ram(), state.watch());
        Observation {
            room_id: room_index(rs.level, rs.in_cave, rs.room),
            room_state: room_state(&rs, state),
            link: link(state, mask, self.bomb_reserve, self.rupee_reserve),
            entity_types,
            entity_features,
            grid,
            history: self.history(action, frames, interrupt, room_changed),
            objective: self.objective_features(state, objective),
            target: if self.target {
                target_features(state, wavefront)
            } else {
                [0.0; TARGET_SIZE]
            },
            action_mask: mask.to_flat(),
            entity_rel,
            entity_contact,
            entity_threat,
            chase,
            entity_chase,
            entity_shooter,
            entity_wizzrobe,
            wand,
        }
    }

    fn entities(
        &mut self,
        state: &GameView,
        rs: &RoomState,
        frames: u32,
        same_room: bool,
    ) -> (
        [i64; NUM_ENTITY_SLOTS],
        [[f32; ENTITY_FEATURE_SIZE]; NUM_ENTITY_SLOTS],
    ) {
        let ram = state.ram();
        let at = |base: usize, i: usize| ram[base + i + 1];
        let (link_x, link_y) = (ram[OBJ_X] as f32, ram[OBJ_Y] as f32);
        let clock = rs.clock_active;
        let ring = state.var(zelda::Var::Ring).clamp(0, 2) as u8;
        let mut types = [0i64; NUM_ENTITY_SLOTS];
        let mut feats = [[0f32; ENTITY_FEATURE_SIZE]; NUM_ENTITY_SLOTS];
        let mut xy = [[0f32; 2]; NUM_ENTITY_SLOTS];
        let bombs = zelda::bombs::live_blasts(ram);

        for i in 0..NUM_ENTITY_SLOTS - 1 {
            let t = at(OBJ_TYPE, i);
            if t == 0 {
                continue;
            }
            let f = &mut feats[i];
            types[i] = entity_type_id(t, at(OBJ_STATE, i));
            xy[i] = [at(OBJ_X, i) as f32, at(OBJ_Y, i) as f32];
            f[e::PRESENCE] = 1.0;
            let meta = at(OBJ_METASTATE, i);
            let obj_state = at(OBJ_STATE, i);
            let spawning = (1..=4).contains(&meta);
            let dying = (0x10..=0x13).contains(&meta);
            let active = match t {
                0x0F | 0x10 => obj_state == 3,
                0x11 => (2..=4).contains(&obj_state),
                0x27 => obj_state == 1,
                _ => meta == 0,
            };
            let class = ObjectClass::of(t);
            // Gleeok's neck base (slot 1) takes hits but never dies (zelda-asm `enemies.md` `# Gleeok`): only his
            // heads (added below) are killable.
            let gleeok_base = i == 0 && (enemy::GLEEOK..=enemy::GLEEOK4).contains(&t);
            let monster = class == ObjectClass::Monster;
            f[e::HP] = if monster && !gleeok_base {
                ((at(OBJ_HP, i) >> 4) as f64 / 15.0) as f32
            } else {
                0.0
            };
            f[e::STUN] = if clock && monster {
                1.0
            } else {
                (at(OBJ_STUN, i) as f64 / 16.0).min(1.0) as f32
            };
            f[e::INVINCIBILITY] = (at(OBJ_INVINCIBILITY_TIMER, i) as f64 / 32.0).min(1.0) as f32;
            let d = at(OBJ_DIR, i);
            f[e::FACING] = b(d & 8 != 0);
            f[e::FACING + 1] = b(d & 4 != 0);
            f[e::FACING + 2] = b(d & 2 != 0);
            f[e::FACING + 3] = b(d & 1 != 0);
            let projectile = class == ObjectClass::Shot;
            let harmful = ObjectClass::can_hurt(t);
            // A stunned Dodongo (ObjState 2, the bomb smoke) can't hurt Link: that's when to stab him.
            let stunned_dodongo = matches!(t, 0x31 | 0x32) && obj_state == 2;
            // asm:Collision_CheckMonsterVsWeaponsAndLink / asm:Link_CheckMonsterTouch: a monster whose stun timer
            // runs, or that was just hit (invincibility timer, unless it is always invincible), skips the collision
            // with Link: Link can walk through it (round 13: hit a Lynel once, then pass him while he flashes).
            let flashing = at(OBJ_INVINCIBILITY_TIMER, i) > 0 && at(OBJ_ATTR, i) & 0x20 == 0;
            let harmless = monster && (at(OBJ_STUN, i) > 0 || flashing);
            f[e::HURTS_ON_TOUCH] =
                b(harmful && active && !dying && !clock && !stunned_dodongo && !harmless);
            // The big Digdogger ($38, $39 before its init): no weapon touches it until the recorder splits it (its
            // type tells the model, as its 32x32 size: zelda::game::Enemy::is_big_digdogger).
            let big_digdogger = matches!(t, enemy::DIGDOGGER2 | enemy::DIGDOGGER3);
            f[e::KILLABLE] = b(monster && !gleeok_base && !big_digdogger && t != object::GUARD_FIRE);
            f[e::PROJECTILE] = b(projectile);
            f[e::BLOCKABLE] = b(matches!(t, 0x53 | 0x5B | 0x5C));
            f[e::SPAWNING] = b(spawning);
            f[e::DYING] = b(dying);
            f[e::ACTIVE] = b(active && !dying);
            if t == OBJ_DROPPED_ITEM {
                f[e::IS_ITEM] = 1.0;
                f[e::ITEM_LIFETIME] = (at(OBJ_LIFETIME, i) as f64 / 255.0) as f32;
            }
            f[e::IS_TILE_OBJECT] = b((0x61..=0x68).contains(&t));
            let m = at(OBJ_INVINCIBILITY_MASK, i);
            for bit in 0..6 {
                f[e::IMMUNE + bit] = b(m & (1 << bit) != 0);
            }
            // Schema 6: the per-type rules over the frozen schema 5 answers.
            let legacy = Legacy {
                touch: f[e::HURTS_ON_TOUCH] != 0.0,
                target: f[e::KILLABLE] != 0.0 && active && !dying && !spawning,
                active: active && !dying,
                settled: !dying && !spawning,
            };
            let rules = object_rules(ram, i + 1, clock, legacy, &state.watch().slot(i + 1));
            set_rules(f, rules);
            f[e::TOUCH_DAMAGE] = touch_damage_feature(t, ring);
            f[e::IN_LINE] = b(rules.visible > 0.0 && in_line(ram, i + 1));
            // Schema 12: an object that hides its heading (`zelda::object_rules::hides_heading`: a Red Wizzrobe, a
            // Leever, the Zora; Ganon only under `obs.ganon_masked`) shows no facing while nothing of it is drawn.
            if rules.visible == 0.0 && hides(t, self.ganon_masked) {
                f[e::FACING..e::FACING + 4].fill(0.0);
            }
            // Schema 14: the owner's bomb proximity, the larger over the live bombs (`docs/bomb-proximity.md` §2-§3).
            f[e::BOMB_PROXIMITY] =
                bombs.iter().map(|bomb| zelda::bombs::blast_proximity(ram, i + 1, bomb)).fold(0.0, f32::max);
        }
        // Gleeok's attached heads have no object slot of their own (slots 2-6 are type 0): one entity per living
        // neck in slot 2 + neck, at its head, with the HP byte and invincibility timer they share (slot 5's).
        for (neck, (x, y)) in zelda::game::gleeok_heads(ram).into_iter().map(|(n, p)| (n, (p.x, p.y))) {
            let i = 1 + neck;
            let timer = ram[OBJ_INVINCIBILITY_TIMER + zelda::game::GLEEOK_HEAD_SLOT];
            let mut f = [0f32; ENTITY_FEATURE_SIZE];
            types[i] = enemy::GLEEOK_NECK_HEAD as i64;
            xy[i] = [x as f32, y as f32];
            f[e::PRESENCE] = 1.0;
            f[e::HP] = ((ram[OBJ_HP + zelda::game::GLEEOK_HEAD_SLOT] >> 4) as f64 / 15.0) as f32;
            f[e::INVINCIBILITY] = (timer as f64 / 32.0).min(1.0) as f32;
            f[e::HURTS_ON_TOUCH] = b(timer == 0 && !clock);
            f[e::KILLABLE] = 1.0;
            f[e::ACTIVE] = 1.0;
            set_rules(&mut f, Rules::gleeok_head(timer == 0 && !clock));
            f[e::TOUCH_DAMAGE] = touch_damage_feature(0, ring);
            feats[i] = f;
        }

        if rs.has_item {
            let f = &mut feats[TREASURE_SLOT];
            types[TREASURE_SLOT] = ITEM_TYPE_BASE + rs.item_id.unwrap_or(0) as i64;
            let (x, y) = rs.item_position.unwrap_or((0, 0));
            xy[TREASURE_SLOT] = [x as f32, y as f32];
            f[e::PRESENCE] = 1.0;
            f[e::IS_ITEM] = 1.0;
            f[e::IS_TREASURE] = 1.0;
            f[e::ACTIVE] = b(rs.item_visible);
            f[e::HIDDEN] = b(!rs.item_visible);
            f[e::CARRIED] = b(rs.item_carried);
            set_rules(f, Rules::treasure(rs.item_visible));
        }

        let track = same_room && frames > 0;
        let scale = frames as f32 * VELOCITY_SCALE;
        for i in 0..NUM_ENTITY_SLOTS {
            if !same_room || types[i] != self.prev_types[i] {
                (self.last_seen[i], self.was_hidden[i]) = (None, false);
            }
            if types[i] == 0 {
                continue;
            }
            let f = &mut feats[i];
            // `obs.hidden_positions` (default `last_seen` since 2.0.2.0; `ram` every position as RAM holds it): an
            // object of a hidden-position type that is not drawn (a Red Wizzrobe between appearances, Ganon invisible;
            // schema 12: a Leever under ground, the Zora before its mound) shows where it was last drawn, or nowhere
            // before its first appearance; its velocity is 0 while hidden and on its first visible observation after.
            if self.hidden_positions != HiddenPositions::Ram
                && f[e::VISIBLE] == 0.0
                && HIDDEN_POSITION_TYPES.iter().any(|&t| i64::from(t) == types[i])
            {
                if let (HiddenPositions::LastSeen, Some([x, y])) = (self.hidden_positions, self.last_seen[i]) {
                    f[e::X] = (x / 255.0).clamp(0.0, 1.0);
                    f[e::Y] = ((y - PLAY_Y0 as f32) / PLAY_H as f32).clamp(0.0, 1.0);
                    f[e::DX] = ((x - link_x) / 255.0).clamp(-1.0, 1.0);
                    f[e::DY] = ((y - link_y) / PLAY_H as f32).clamp(-1.0, 1.0);
                }
                // Schema 14: nor how near it stands to a bomb (`docs/bomb-proximity.md` §2.1).
                f[e::BOMB_PROXIMITY] = 0.0;
                self.was_hidden[i] = true;
                continue;
            }
            let [x, y] = xy[i];
            f[e::X] = (x / 255.0).clamp(0.0, 1.0);
            f[e::Y] = ((y - PLAY_Y0 as f32) / PLAY_H as f32).clamp(0.0, 1.0);
            f[e::DX] = ((x - link_x) / 255.0).clamp(-1.0, 1.0);
            f[e::DY] = ((y - link_y) / PLAY_H as f32).clamp(-1.0, 1.0);
            if track && types[i] == self.prev_types[i] && !self.was_hidden[i] {
                f[e::VX] = ((x - self.prev_xy[i][0]) / scale).clamp(-1.0, 1.0);
                f[e::VY] = ((y - self.prev_xy[i][1]) / scale).clamp(-1.0, 1.0);
            }
            self.was_hidden[i] = false;
            if f[e::VISIBLE] > 0.0 {
                self.last_seen[i] = Some([x, y]);
            }
        }
        self.prev_types = types;
        self.prev_xy = xy;
        (types, feats)
    }

    fn history(
        &self,
        action: Option<&Action>,
        frames: u32,
        interrupt: Option<Interrupt>,
        room_changed: bool,
    ) -> [f32; HISTORY_SIZE] {
        let mut v = [0f32; HISTORY_SIZE];
        if let Some(a) = action {
            v[h::HAS_LAST_ACTION] = 1.0;
            v[h::KIND + a.kind.index()] = 1.0;
            if is_directional(a.kind)
                && let Some(i) = direction_index(a.direction)
            {
                v[h::DIR + i] = 1.0;
            }
            if is_timed(a.kind)
                && let Some(i) = duration_index(a.kind, a.duration)
            {
                v[h::DURATION + i] = 1.0;
            }
            // A swing's form (action schema 5) on the same third-head columns: a split sets SPLIT's index, a plain swing
            // nothing, so every action of schema 4 encodes as it did. With the wand in it (schema 6) it reads as the
            // sword's own: slots 2 and 3 have only ever meant a length here, and the `wand` key shows the rest.
            if a.form.is_split() {
                v[h::DURATION + Form::Split.index()] = 1.0;
            }
            v[h::FRAMES] = (frames as f64 / HISTORY_FRAMES_SCALE).min(1.0) as f32;
        }
        if let Some(i) = interrupt {
            v[h::INTERRUPT + i.index()] = 1.0;
        }
        v[h::ROOM_CHANGED] = b(room_changed);
        if let Some(d) = self.entered_from
            && let Some(i) = DIR_BITS.iter().position(|(x, _)| *x == d)
        {
            v[h::ENTERED_FROM + i] = 1.0;
        }
        v
    }

    fn objective_features(&self, state: &GameView, objective: &Objective) -> [f32; OBJECTIVE_SIZE] {
        let mut v = [0f32; OBJECTIVE_SIZE];
        if !self.objective {
            return v;
        }
        v[4 + objective_kind_index(objective.kind)] = 1.0;
        let bits = crate::objective::exit_bits(state, objective);
        for (i, (_, bit)) in DIR_BITS.iter().enumerate() {
            v[i] = b(bits & bit != 0);
        }
        v
    }
}

fn objective_kind_index(kind: ObjectiveKind) -> usize {
    kind as usize
}

/// Neighbour tile deltas in `DIR_BITS` order (N, S, W, E).
const TARGET_STEPS: [(i32, i32); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
const TARGET_DIRECTIONS: [Direction; 4] = [Direction::N, Direction::S, Direction::W, Direction::E];

/// The next step from `tile` down `wavefront` (`legal` by direction index for a walk): the walking neighbour
/// (`Wavefront::step`: in a room whose out-of-bounds band the route plays, the band's own geometry) or the jump (a
/// grid-point skip the search knew, `Wavefront::jumps_from`) whose distance plus its cost is lowest and no more than
/// `distance` (ties: walks in N, S, W, E order, then jumps): (direction index, tile, distance).  A step's cost is 1 for
/// a walk or the jump's, plus `onto` of the tile it lands on (game.yaml `path_costs`, `zelda::room::Room::path_cost`),
/// as the search counted it.
fn descend(
    wavefront: &Wavefront,
    tile: (i32, i32),
    distance: i32,
    legal: impl Fn(usize) -> bool,
    onto: impl Fn((i32, i32)) -> i32,
) -> Option<(usize, (i32, i32), i32)> {
    let mut best: Option<(usize, (i32, i32), i32, i32)> = None;
    let walks = TARGET_DIRECTIONS.into_iter().enumerate().filter_map(|(i, direction)| {
        let next = wavefront.step(tile, direction);
        Some((i, next, wavefront.get(next)?, 1 + onto(next), true))
    });
    let jumps = wavefront.jumps_from(tile).filter_map(|j| {
        let i = TARGET_DIRECTIONS.iter().position(|&d| d == j.direction)?;
        Some((i, j.to, wavefront.get(j.to)?, j.cost + onto(j.to), false))
    });
    for (i, next, d, cost, walk) in walks.chain(jumps) {
        if d + cost <= distance && best.is_none_or(|b| d + cost < b.2 + b.3) && (!walk || legal(i)) {
            best = Some((i, next, d, cost));
        }
    }
    best.map(|(i, next, d, _)| (i, next, d))
}

/// The `target` block: the first step of the walk down `wavefront` from Link's tile (one-hot N, S, W, E; a skip's
/// heading where the search jumps), the walking distance / 32, the pixel offset from Link to the target tile the
/// descent reaches (/256, /176) and whether that tile is one of a dropped item's.  Off the grid the walk starts at
/// the tile of the grid point a press across his line takes him to (`GameView::press_tile`, 2.0.2.0: the mask judges
/// that press there, and from his own tile its lowest step is often the press it refuses), or from his own tile where
/// it takes no step from there (that tile the target, or nothing lower legal); the distance stays his own tile's.
/// Without a wavefront, or with that tile unreachable, only the distance is set (to 1).
fn target_features(state: &GameView, wavefront: Option<&Wavefront>) -> [f32; TARGET_SIZE] {
    let mut v = [0f32; TARGET_SIZE];
    v[4] = 1.0;
    let Some(wavefront) = wavefront else {
        return v;
    };
    let (own, press) = (state.path_tile(), state.press_tile());
    // The distance is Link's own tile's (what the reward's shaping and the aimless count read), the press point's
    // where his own is off the wavefront.
    let Some(distance) = wavefront.get(own).or_else(|| wavefront.get(press)) else {
        return v;
    };
    v[4] = (distance as f64 / TARGET_DISTANCE_SCALE).min(1.0) as f32;
    // From the press point's tile where it takes a first step; where it takes none (it is the target, or nothing
    // lower is legal from it), from his own tile, along his line to it.
    let from_press = target_descent(state, wavefront, press);
    let walked = from_press
        .filter(|(first, _, _)| first.is_some())
        .or_else(|| (press != own).then(|| target_descent(state, wavefront, own)).flatten())
        .or(from_press);
    let Some((first, tile, d)) = walked else {
        return v;
    };
    if let Some(i) = first {
        v[i] = 1.0;
    }
    if d != 0 {
        return v;
    }
    let p = state.link.position;
    // A band tile (a route's out-of-bounds band, `zelda::room::BAND_ROW`: the exit over the status bar) at its row's
    // screen position, its top as a play-area tile's (Link's Y on it less 5).
    let (x, y) = match zelda::room::Room::band_position(tile) {
        Some((x, y)) => (x, y - 5),
        None => (tile.0 * 8, tile.1 * 8 + GAMEPLAY_START_Y),
    };
    v[5] = ((x - p.x) as f64 / 256.0).clamp(-1.0, 1.0) as f32;
    v[6] = ((y - p.y) as f64 / PLAY_H).clamp(-1.0, 1.0) as f32;
    v[7] = b(state
        .items
        .iter()
        .any(|it| it.id >= 0 && it.take_tiles(state.link_bounds()).contains(&tile)));
    v
}

/// The target walk's steepest descent down `wavefront` from `start`: its first step's direction index (None: no legal
/// lower step), the tile it ends on and that tile's distance; None with `start` off the wavefront. Only steps Link can
/// take: from where he stands the mask's rule (doorways, room bounds, an idle push block is no step; off the grid a
/// press across his line as judged at the grid point it takes him to) bar a MOVE onto a ladder that leads nowhere
/// (`GameView::ladder_dead_end`: on it Link can't turn, so the walk the wavefront goes on with from the next tile is
/// not his; 1x33, Dec 8) unless a target lies out on that ladder (an item or a monster over the water: the reason the
/// mask keeps such a MOVE, the owner, Dec 8), further on the room's tile rule; the wavefront also holds tiles he
/// can't step into.
fn target_descent(
    state: &GameView,
    wavefront: &Wavefront,
    start: (i32, i32),
) -> Option<(Option<usize>, (i32, i32), i32)> {
    let mut d = wavefront.get(start)?;
    let (mut tile, mut first) = (start, None);
    let room = state.room();
    let onto = |t: (i32, i32)| room.path_cost(t.0, t.1);
    for _ in 0..TARGET_WALK_CAP {
        if d == 0 {
            break;
        }
        let step = if tile == start {
            let first = |i: usize| {
                let way = TARGET_DIRECTIONS[i];
                state.can_link_move(way)
                    && (!state.ladder_dead_end(way) || target_out_on_ladder(room, wavefront, start, i))
            };
            descend(wavefront, tile, d, first, onto)
        } else {
            descend(wavefront, tile, d, |i| room.can_move(tile.0, tile.1, TARGET_DIRECTIONS[i]), onto)
        };
        let Some((i, next, next_d)) = step else {
            break;
        };
        if tile == start {
            first = Some(i);
        }
        (tile, d) = (next, next_d);
    }
    Some((first, tile, d))
}

/// A target lies on a tile a ladder laid from `tile` the way of direction index `i` carries Link onto: a
/// `zelda::room::Room::ladder_stand` tile with the wavefront's 0 whose banks (`Room::ladder_banks`, which know a
/// ladder laid up reaches one tile) include `tile`.
fn target_out_on_ladder(room: &zelda::room::Room, wavefront: &Wavefront, tile: (i32, i32), i: usize) -> bool {
    let (dx, dy) = TARGET_STEPS[i];
    (1..=2)
        .map(|s| (tile.0 + dx * s, tile.1 + dy * s))
        .take_while(|&(c, r)| room.ladder_stand(c, r))
        .any(|t| wavefront.get(t) == Some(0) && room.ladder_banks(t).any(|(bank, _)| bank == tile))
}

/// Side of the current room that leads back to the previous room.
fn direction_back(state: &GameView, prev: (u8, bool, u8)) -> Option<Direction> {
    let (level, in_cave, room) = prev;
    let p = state.link.position;
    if in_cave && !state.in_cave() {
        return Some(Direction::S);
    }
    if state.in_cave() || level != state.level() {
        return entry_side_from_position(state.level(), p.x, p.y);
    }
    let location = state.location() as i32;
    let dx = (room & 0x0F) as i32 - (location & 0x0F);
    let dy = (room >> 4) as i32 - (location >> 4);
    if dx.abs() + dy.abs() != 1 {
        return entry_side_from_position(state.level(), p.x, p.y);
    }
    Some(if dx > 0 {
        Direction::E
    } else if dx < 0 {
        Direction::W
    } else if dy > 0 {
        Direction::S
    } else {
        Direction::N
    })
}

fn room_state(rs: &RoomState, state: &GameView) -> [f32; ROOM_STATE_SIZE] {
    let mut v = [0f32; ROOM_STATE_SIZE];
    v[r::IN_CAVE] = b(rs.in_cave);
    v[r::IN_CELLAR] = b(rs.in_cellar);
    v[r::OVERWORLD] = b(rs.is_overworld());
    v[r::DARK_ROOM] = b(rs.dark_room);
    for (direction, door) in &rs.doors {
        let d = DOOR_DIRECTIONS.iter().position(|x| x == direction).unwrap();
        let k = DOOR_KINDS.iter().position(|x| *x == door.kind()).unwrap();
        v[r::DOORS + 6 * d + k] = 1.0;
        v[r::DOORS + 6 * d + 5] = b(door.is_open);
    }
    v[r::DOOR_ANIMATING] = b(rs.door_animating);
    v[r::SHUTTER_TRIGGERED] = b(rs.shutter_triggered);
    v[r::VISITED] = b(rs.visited);
    if !rs.is_overworld() {
        v[r::KILL_STATE + rs.kill_state as usize] = 1.0;
    }
    v[r::OW_KILL_COUNT] = (rs.ow_kill_count as f64 / 7.0) as f32;
    v[r::OW_SECRET_FOUND] = b(rs.ow_secret_found);
    v[r::ITEM_TAKEN] = b(rs.item_taken);
    if rs.has_item {
        v[r::HAS_ITEM] = 1.0;
        v[r::ITEM_VISIBLE] = b(rs.item_visible);
        v[r::ITEM_HIDDEN] = b(rs.item_hidden_until_clear);
        v[r::ITEM_CARRIED] = b(rs.item_carried);
        let (x, y) = rs.item_position.unwrap_or((0, 0));
        v[r::ITEM_X] = norm_x(x as f64) as f32;
        v[r::ITEM_Y] = norm_y(y as f64) as f32;
        let kind = match rs.item_id {
            Some(ITEM_KEY) => 0,
            Some(ITEM_MAP) => 1,
            Some(ITEM_COMPASS) => 2,
            Some(ITEM_HEART_CONTAINER) => 3,
            Some(ITEM_TRIFORCE) => 4,
            _ => 5,
        };
        v[r::ITEM_IS + kind] = 1.0;
    }
    for ware in &rs.cave_wares {
        v[r::CAVE_WARE + ware.index] = 1.0;
        v[r::CAVE_PRICE + ware.index] = (ware.price as f64 / 255.0).min(1.0) as f32;
    }
    v[r::CAVE_PAY] = b(rs.cave_flags & CAVE_FLAG_PAY != 0);
    v[r::TRIGGER + rs.secret_trigger as usize] = 1.0;
    v[r::PUSH_BLOCK_PRESENT] = b(rs.has_push_block);
    v[r::PUSH_BLOCK + rs.push_block_state as usize] = 1.0;
    v[r::BLOCK_PUSH_COMPLETE + (rs.block_push_complete as usize).min(2)] = 1.0;
    v[r::ENEMIES_REMAINING] = (rs.enemies_remaining as f64 / 8.0).min(1.0) as f32;
    v[r::ENEMIES_UNSPAWNED] = (rs.enemies_unspawned as f64 / 8.0).min(1.0) as f32;
    v[r::ENEMIES_DYING] = (rs.enemies_dying as f64 / 8.0).min(1.0) as f32;
    v[r::ALL_DEAD] = b(rs.all_dead());
    v[r::ROOM_OBJ_COUNT] = (rs.room_obj_count as f64 / 8.0).min(1.0) as f32;
    v[r::CLOCK_ACTIVE] = b(rs.clock_active);
    v[r::HAS_MAP] = b(rs.has_map);
    v[r::HAS_COMPASS] = b(rs.has_compass);
    v[r::IS_START_ROOM] = b(rs.is_start_room);
    v[r::IS_BOSS_ROOM] = b(rs.is_boss_room);
    v[r::IS_TRIFORCE_ROOM] = b(rs.is_triforce_room);
    // Round 24: how far the maze's sequence is matched, which nothing else shows (each loop looks like the 1st).
    if let Some(maze) = zelda::game_map::Maze::at(state.full_location()) {
        v[r::MAZE_STEP] = (state.peek(zelda::game_map::MAZE_STEP) as f64 / maze.sequence.len() as f64) as f32;
    }
    // Schema 6 (round 26): the frame counter's beats. Schema 12 (the owner, Dec 3): the counter is the game's internal
    // value, so only Ganon's room (9:0x42) still reads it (his fight keeps what it had, bit for bit: the whole room,
    // before he is made, through the scene and after his ashes); elsewhere the columns are 0.
    let ram = state.ram();
    if zelda::objectives::is_ganons_room(state.game_map(), state.full_location()) {
        let frame = ram[FRAME_COUNTER];
        v[r::FRAME_PHASE_32] = (f64::from(frame & 0x1F) / 32.0) as f32;
        v[r::FRAME_PHASE_64] = (f64::from(frame & 0x3F) / 64.0) as f32;
    }
    // Schema 12: what a player has of the counter where it matters, a room with a Blue Wizzrobe (it shoots only on
    // frames whose counter is a multiple of 32, asm:Wizzrobe_Blue_TryShooting): the frames since he saw a shot leave
    // (the watch's count), as the frames to the next beat in 2-frame steps, so the counter's lowest bit stays hidden.
    if let Some(since) = state.watch().beat()
        && (1..0xC).any(|s| ram[OBJ_TYPE + s] == enemy::BLUE_WIZZROBE)
    {
        let beat = zelda::watch::SHOT_BEAT;
        v[r::SHOT_BEAT_KNOWN] = 1.0;
        v[r::SHOT_BEAT_TIME] = f32::from(beat - (since % beat & !1)) / f32::from(beat);
    }
    // Schema 6: the Wallmasters' shared wait and lure; schema 13: the flush pixel alone.
    let (mut hands, mut waiting) = (false, false);
    for s in (1..0xC).filter(|&s| ram[OBJ_TYPE + s] == enemy::WALLMASTER) {
        hands = true;
        waiting |= ram[OBJ_STATE + s] == 0;
    }
    if hands {
        let flush = zelda::object_rules::wallmaster_lets_one_out(ram[OBJ_X], ram[OBJ_Y]);
        v[r::WALLMASTER_COOLDOWN] = (f64::from(ram[WALLMASTER_TIMER]) / WALLMASTER_SPACING).min(1.0) as f32;
        v[r::WALLMASTER_LURE] = b(waiting && flush);
        v[r::WALLMASTER_FLUSH] = b(flush);
    }
    v
}

fn link(state: &GameView, mask: &ActionMask, bomb_reserve: u8, rupee_reserve: u8) -> [f32; LINK_SIZE] {
    use zelda::Var;
    let ram = state.ram();
    let info = |v: Var| state.var(v);
    let mut v = [0f32; LINK_SIZE];
    let (x, y) = (ram[OBJ_X] as i32, ram[OBJ_Y] as i32);
    v[l::X] = norm_x(x as f64) as f32;
    v[l::Y] = norm_y(y as f64) as f32;
    let offset = ram[LINK_GRID_OFFSET] as i8 as f64;
    v[l::GRID_OFFSET] = (offset / 8.0).clamp(-1.0, 1.0) as f32;
    v[l::SUB_X] = ((x & 7) as f64 / 8.0) as f32;
    v[l::SUB_Y] = (((y - 0x3D) & 7) as f64 / 8.0) as f32;
    let (facing, shove, doorway) = (ram[OBJ_DIR], ram[OBJ_SHOVE_DIR], ram[DOORWAY_DIR]);
    for (i, (_, bit)) in DIR_BITS.iter().enumerate() {
        v[l::FACING + i] = b(facing & bit != 0);
        v[l::SHOVE + i] = b(shove & bit != 0);
        v[l::DOORWAY + i] = b(doorway & bit != 0);
    }
    let (hp, max_hp) = (state.health(), state.max_health() as f64);
    v[l::HP_FRACTION] = if max_hp != 0.0 {
        (hp / max_hp) as f32
    } else {
        0.0
    };
    v[l::HP] = (hp / 16.0) as f32;
    v[l::MAX_HP] = (max_hp / 16.0) as f32;
    v[l::HP_LOW] = b(hp <= 1.0);
    v[l::HP_FULL] = b(state.is_health_full());
    v[l::INVINCIBILITY] = (ram[OBJ_INVINCIBILITY_TIMER] as f64 / 32.0).min(1.0) as f32;
    v[l::SHOVE_DISTANCE] = (ram[OBJ_SHOVE_DISTANCE] as f64 / 32.0).min(1.0) as f32;
    v[l::PARALYZED] = b(ram[LINK_PARALYZED] != 0);
    v[l::HALTED] = b(ram[OBJ_STATE] & 0xC0 == 0x40);

    v[l::SWORD + (info(Var::Sword) as usize).min(3)] = 1.0;
    v[l::BEAMS_READY] = b(state.are_beams_available());
    let bombs = [ram[SLOT_BOMB1], ram[SLOT_BOMB2]];
    v[l::SWORD_ACTIVE] = b(ram[SLOT_SWORD] != 0);
    v[l::BEAM_ACTIVE] = b(ram[SLOT_BEAM] != 0);
    v[l::BOMB_ACTIVE] = b(bombs.iter().any(|b| (0x12..=0x14).contains(b)));
    v[l::BOMB_EXPLODING] = b(bombs.iter().any(|b| matches!(b, 0x13 | 0x14)));
    v[l::FIRE_ACTIVE] = b(bombs.iter().any(|b| matches!(b, 0x21 | 0x22)));
    v[l::BOOMERANG_ACTIVE] = b(ram[SLOT_BOOMERANG] != 0);
    v[l::ARROW_ACTIVE] = b(ram[SLOT_ARROW] != 0);

    let bomb_max = match info(Var::BombMax) {
        0 => 8,
        m => m,
    };
    let bomb_count = info(Var::Bombs);
    let keys = info(Var::Keys);
    v[l::BOMBS] = (bomb_count as f64 / bomb_max as f64).min(1.0) as f32;
    v[l::HAS_BOMBS] = b(bomb_count > 0);
    v[l::KEYS] = (keys as f64 / 8.0).min(1.0) as f32;
    v[l::HAS_KEY] = b(keys > 0 || info(Var::MagicKey) != 0);
    // Schema 11 (2.0.2.0): the purse (`GameView::purse`, what Link holds once a count settles), not `InvRupees`, which
    // climbs one at a time while a count runs; the game's own tests of `InvRupees` (a purchase, an arrow's refusal at 0)
    // are the mask's. The game holds at most 255.
    let purse = state.purse().clamp(0, 255);
    v[l::RUPEES] = (purse as f64 / 255.0) as f32;
    let triforce = info(Var::Triforce);
    for level in 1..9 {
        v[l::TRIFORCE + level - 1] = b(triforce & (1 << (level - 1)) != 0);
    }
    let (arrows, candle, potion, ring) = (
        info(Var::Arrows),
        info(Var::Candle),
        info(Var::Potion),
        info(Var::Ring),
    );
    v[l::ARROW_WOOD] = b(arrows == 1);
    v[l::ARROW_SILVER] = b(arrows == 2);
    v[l::BOW] = b(info(Var::Bow) != 0);
    v[l::CANDLE_BLUE] = b(candle == 1);
    v[l::CANDLE_RED] = b(candle == 2);
    v[l::WHISTLE] = b(info(Var::Whistle) != 0);
    v[l::FOOD] = b(info(Var::Food) != 0);
    v[l::POTION_BLUE] = b(potion == 1);
    v[l::POTION_RED] = b(potion == 2);
    v[l::ROD] = b(info(Var::MagicRod) != 0);
    v[l::RAFT] = b(info(Var::Raft) != 0);
    v[l::BOOK] = b(info(Var::Book) != 0);
    v[l::RING_BLUE] = b(ring == 1);
    v[l::RING_RED] = b(ring == 2);
    v[l::LADDER] = b(info(Var::StepLadder) != 0);
    v[l::MAGIC_KEY] = b(info(Var::MagicKey) != 0);
    v[l::BRACELET] = b(info(Var::PowerBracelet) != 0);
    v[l::LETTER] = b(info(Var::Letter) != 0);
    v[l::BOOMERANG] = b(info(Var::RegularBoomerang) != 0);
    v[l::MAGIC_BOOMERANG] = b(info(Var::MagicBoomerang) != 0);
    v[l::MAGIC_SHIELD] = b(info(Var::MagicShield) != 0);
    // Bombs and the forced drop (asm:Damage_KillMonster, asm:Drop_SetUpItem).  The mask is no network input,
    // so whether BOMB is legal now (the specialist's bomb rule, the reserve, the 10th kill) is spelled out.
    v[l::BOMB_USABLE] = b(mask.kind[ActionKind::Bomb.index()]);
    v[l::BOMB_RESERVE] = (f64::from(bomb_reserve) / bomb_max as f64).min(1.0) as f32;
    v[l::BOMBS_SPARE] = ((bomb_count - i32::from(bomb_reserve)).max(0) as f64 / bomb_max as f64).min(1.0) as f32;
    let help = state.help_drop_count();
    v[l::HELP_COUNT] = (help.min(10) as f64 / 10.0) as f32;
    v[l::NEXT_KILL_ARMS] = b(state.next_kill_arms_drop());
    v[l::DROP_ARMED] = b(help >= 10);
    v[l::DROP_IS_BOMBS] = b(state.help_drop_is_bombs());
    v[l::FAIRY_NEXT] = b(state.kill_streak() == 15);
    // The skip (`zelda::clips`): where CLIP's mask allows it, spelled out (the mask is no network input). The mask
    // offers it with the family's `clips: true` and the run-time switch on, minus vetoed wraps (round 22).
    for (i, (d, _)) in DIR_BITS.iter().enumerate() {
        v[l::CLIP_USABLE + i] = b(zelda::Action::new(ActionKind::Clip, *d, 0).is_ok_and(|a| mask.is_allowed(&a)));
    }
    v[l::RECORDER_USABLE] = b(mask.kind[ActionKind::Recorder.index()]);
    v[l::FOOD_USABLE] = b(mask.kind[ActionKind::Food.index()]);
    v[l::CANDLE_USABLE] = b(mask.kind[ActionKind::Candle.index()]);
    // Schema 6 (round 26): the Bubbles' sword block, ARROW and the rupees it costs (rupees/255 can't tell 1 from 0).
    v[l::SWORD_BLOCKED] = b(state.is_sword_blocked());
    v[l::SWORD_BLOCKED_TIME] = (f64::from(ram[SWORD_BLOCKED_LONG_TIMER]) / 16.0).min(1.0) as f32;
    v[l::ARROW_USABLE] = b(mask.kind[ActionKind::Arrow.index()]);
    v[l::RUPEE_RESERVE] = (f64::from(rupee_reserve) / RUPEE_SCALE).min(1.0) as f32;
    v[l::RUPEES_SPARE] = ((purse - i32::from(rupee_reserve)).max(0) as f64 / RUPEE_SCALE).min(1.0) as f32;
    v[l::RUPEES_FEW] = (purse.min(16) as f64 / RUPEE_SCALE) as f32;
    // Schema 11: where a running shove leaves Link and when (`GameView::link_shove_landing`): a player sees the shove.
    if let Some(s) = state.link_shove_landing() {
        v[l::SHOVE_LAND_DX] = ((s.x - x) as f64 / SHOVE_SCALE).clamp(-1.0, 1.0) as f32;
        v[l::SHOVE_LAND_DY] = ((s.y - y) as f64 / SHOVE_SCALE).clamp(-1.0, 1.0) as f32;
        v[l::SHOVE_FRAMES] = (s.frames as f64 / SHOVE_FRAMES_SCALE).min(1.0) as f32;
    }
    // Schema 14 (`docs/bomb-proximity.md` §4): the live bombs' place and clock, as a player sees and counts them.
    let (link_x, link_y) = (ram[OBJ_X] as f32, ram[OBJ_Y] as f32);
    let bombs = zelda::bombs::live_blasts(ram);
    let frames = |b: &zelda::bombs::LiveBomb| {
        if b.blasting() {
            f32::from(b.blast_left()) / f32::from(zelda::bombs::BLAST_FRAMES - 1)
        } else {
            f32::from(b.fuse_left()) / f32::from(zelda::bombs::FUSE_FRAMES)
        }
    };
    for (at, bomb) in [(l::BOMB_FUSE, bombs.fuse), (l::BOMB_BLAST, bombs.blast)] {
        let Some(bomb) = bomb else { continue };
        v[at + l::BOMB_LIVE] = 1.0;
        v[at + l::BOMB_DX] = ((bomb.x as f32 - link_x) / 255.0).clamp(-1.0, 1.0);
        v[at + l::BOMB_DY] = ((bomb.y as f32 - link_y) / PLAY_H as f32).clamp(-1.0, 1.0);
        v[at + l::BOMB_FRAMES] = frames(&bomb).min(1.0);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_offsets_match_names() {
        let n = feature_names();
        assert_eq!(n.room_state.len(), ROOM_STATE_SIZE);
        assert_eq!(n.link.len(), LINK_SIZE);
        assert_eq!(n.entity.len(), ENTITY_FEATURE_SIZE);
        assert_eq!(n.history.len(), HISTORY_SIZE);
        assert_eq!(n.objective.len(), OBJECTIVE_SIZE);
        assert_eq!(n.target.len(), TARGET_SIZE);
        for (offset, name) in [
            (r::DOOR_ANIMATING, "door_animating"),
            (r::KILL_STATE, "kill_state_0"),
            (r::ITEM_IS, "item_is_key"),
            (r::CAVE_WARE, "cave_ware_0"),
            (r::TRIGGER, "trigger_none"),
            (r::PUSH_BLOCK, "push_block_none"),
            (r::BLOCK_PUSH_COMPLETE, "block_push_complete_0"),
            (r::ENEMIES_REMAINING, "enemies_remaining"),
            (r::IS_TRIFORCE_ROOM, "is_triforce_room"),
            (r::MAZE_STEP, "maze_step"),
            (r::FRAME_PHASE_32, "frame_phase_32"),
            (r::FRAME_PHASE_64, "frame_phase_64"),
            (r::WALLMASTER_COOLDOWN, "wallmaster_cooldown"),
            (r::WALLMASTER_LURE, "wallmaster_lure"),
            (r::SHOT_BEAT_KNOWN, "shot_beat_known"),
            (r::SHOT_BEAT_TIME, "shot_beat_time"),
            (r::WALLMASTER_FLUSH, "wallmaster_flush"),
        ] {
            assert_eq!(n.room_state[offset], name);
        }
        for (offset, name) in [
            (l::HP_FRACTION, "hp_fraction"),
            (l::SHOVE, "shove_N"),
            (l::DOORWAY, "doorway_N"),
            (l::SWORD, "sword_0"),
            (l::BOMBS, "bombs"),
            (l::TRIFORCE, "triforce_1"),
            (l::ARROW_WOOD, "arrow_wood"),
            (l::MAGIC_SHIELD, "magic_shield"),
            (l::BOMB_USABLE, "bomb_usable"),
            (l::FAIRY_NEXT, "fairy_next"),
            (l::CLIP_USABLE, "clip_usable_N"),
            (l::RECORDER_USABLE, "recorder_usable"),
            (l::CANDLE_USABLE, "candle_usable"),
            (l::SWORD_BLOCKED, "sword_blocked"),
            (l::SWORD_BLOCKED_TIME, "sword_blocked_time"),
            (l::ARROW_USABLE, "arrow_usable"),
            (l::RUPEE_RESERVE, "rupee_reserve"),
            (l::RUPEES_SPARE, "rupees_spare"),
            (l::RUPEES_FEW, "rupees_few"),
            (l::SHOVE_LAND_DX, "shove_land_dx"),
            (l::SHOVE_LAND_DY, "shove_land_dy"),
            (l::SHOVE_FRAMES, "shove_frames"),
            (l::BOMB_FUSE + l::BOMB_LIVE, "bomb_fuse_live"),
            (l::BOMB_FUSE + l::BOMB_FRAMES, "bomb_fuse_frames"),
            (l::BOMB_BLAST + l::BOMB_DX, "bomb_blast_dx"),
            (l::BOMB_BLAST + l::BOMB_FRAMES, "bomb_blast_frames"),
        ] {
            assert_eq!(n.link[offset], name);
        }
        assert_eq!(n.entity_shooter.len(), ENTITY_SHOOTER_SIZE);
        assert_eq!(n.entity_wizzrobe.len(), ENTITY_WIZZROBE_SIZE);
        assert_eq!(n.entity[e::IMMUNE], "immune_sword");
        assert_eq!(n.entity[e::IS_TILE_OBJECT], "is_tile_object");
        for (offset, name) in [
            (e::TOUCH_HARMS, "touch_harms"),
            (e::WEAPON_TARGET, "weapon_target"),
            (e::TOUCH_DAMAGE, "touch_damage"),
            (e::VISIBLE, "visible"),
            (e::PHASE, "phase"),
            (e::PHASE_TIME, "phase_time"),
            (e::IN_LINE, "in_line"),
            (e::BOMB_PROXIMITY, "bomb_proximity"),
        ] {
            assert_eq!(n.entity[offset], name);
        }
        assert_eq!(n.history[h::KIND + 7], "kind_CLIP");
        assert_eq!(n.history[h::KIND + 8], "kind_RECORDER");
        assert_eq!(n.history[h::DIR - 1], "kind_CANDLE");
        assert_eq!(n.history[h::DIR], "dir_N");
        assert_eq!(n.history[h::INTERRUPT], "interrupt_damage");
        assert_eq!(n.history[h::ENTERED_FROM], "entered_from_N");
        assert_eq!(n.objective[4], "objective_NONE");
        assert_eq!(
            n.target,
            [
                "target_N",
                "target_S",
                "target_W",
                "target_E",
                "target_distance",
                "target_dx",
                "target_dy",
                "target_is_item"
            ]
        );
        assert_eq!(ENTITY_VOCAB, 164);
        assert_eq!(ROOM_VOCAB, 2560);
    }

    /// Action schema 5: a SPLIT swing sets its form's third-head column (`duration_1`) beside its kind; a PLAIN swing,
    /// as every schema 4 action, sets none, so the two differ in that column alone.
    #[test]
    fn a_split_swing_sets_its_form_in_history() {
        let builder = ObservationBuilder::new(false, false);
        let history = |text: &str| builder.history(Some(&Action::parse(text).unwrap()), 13, None, false);
        let third = |text: &str| {
            let v = history(text);
            (0..DURATIONS.len()).filter(|&i| v[h::DURATION + i] == 1.0).collect::<Vec<_>>()
        };
        assert_eq!(third("SWORD E SPLIT"), [1]);
        assert_eq!(third("BEAMS W SPLIT"), [1]);
        assert!(third("SWORD E").is_empty() && third("BEAMS W").is_empty());
        let (split, plain) = (history("SWORD E SPLIT"), history("SWORD E"));
        assert_eq!(split[h::KIND + ActionKind::Sword.index()], 1.0);
        let differ: Vec<usize> = (0..HISTORY_SIZE).filter(|&i| split[i] != plain[i]).collect();
        assert_eq!(differ, [h::DURATION + 1]);
        // With the wand in it (schema 6, a 100% task's) a swing reads as the sword's own.
        assert_eq!(history("SWORD E WAND"), plain);
        assert_eq!(history("SWORD E WAND-SPLIT"), split);
    }

    #[test]
    fn descent_takes_the_lowest_neighbour_n_s_w_e_first() {
        let flat = |_: (i32, i32)| 0;
        // (5, 5) at 4: N and E both at 3 → N; W at 2 → W.
        let w = Wavefront::from_distances([((5, 5), 4), ((5, 4), 3), ((6, 5), 3), ((5, 6), 5)]);
        assert_eq!(descend(&w, (5, 5), 4, |_| true, flat), Some((0, (5, 4), 3)));
        // F132: only legal steps: with N illegal, E (also 3) is the step.
        assert_eq!(descend(&w, (5, 5), 4, |i| i != 0, flat), Some((3, (6, 5), 3)));
        // A path cost on N's tile (round 25, game.yaml `path_costs`): 3 + 2 > 4, so E is the step the search took.
        assert_eq!(descend(&w, (5, 5), 4, |_| true, |t| i32::from(t == (5, 4))), Some((3, (6, 5), 3)));
        let w = Wavefront::from_distances([((5, 5), 4), ((5, 4), 3), ((4, 5), 2)]);
        assert_eq!(descend(&w, (5, 5), 4, |_| true, flat), Some((2, (4, 5), 2)));
        // Nothing lower (or nothing legal): no step.
        assert_eq!(descend(&w, (5, 5), 4, |_| false, flat), None);
        let w = Wavefront::from_distances([((5, 5), 0), ((5, 4), 1)]);
        assert_eq!(descend(&w, (5, 5), 0, |_| true, flat), None);
    }

    #[test]
    fn ids() {
        assert_eq!(room_index(1, false, 0x73), 2 * 128 + 0x73);
        assert_eq!(room_index(12, true, 0xFF), (9 * 2 + 1) * 128 + 0x7F);
        assert_eq!(entity_type_id(0x60, 0x22), 0x80 + 0x22);
        assert_eq!(entity_type_id(0x60, 0x30), 0x60);
        assert_eq!(entity_type_id(0x90, 0), 0x7F);
    }

    // --- schema 6 (round 26): the new columns on RAM fixtures ---

    use std::sync::Arc;
    use zelda::GameMap;
    use zelda::tables::{RAM_SIZE, SRAM_OFFSET};

    const LEVEL: usize = 0x10;
    const ROOM_ID: usize = 0xEB;
    const GAME_MODE: usize = 0x12;
    /// LevelBlockAttrsF: the secret trigger in bits 0-2.
    const ATTRS_F: usize = 0x6AFE;
    const IS_SWORD_BLOCKED: usize = 0x52E;

    static MAP: LazyLock<Arc<GameMap>> = LazyLock::new(|| Arc::new(GameMap::builtin()));

    /// A playable dungeon room (6:0x78, five Red Wizzrobes in the game) with Link at (`x`, `y`) and nothing else.
    fn room(x: u8, y: u8) -> [u8; RAM_SIZE] {
        let mut ram = [0u8; RAM_SIZE];
        (ram[LEVEL], ram[ROOM_ID], ram[GAME_MODE]) = (6, 0x78, 5);
        (ram[OBJ_X], ram[OBJ_Y]) = (x, y);
        ram
    }

    fn put(ram: &mut [u8; RAM_SIZE], slot: usize, t: u8, s: u8, (x, y): (u8, u8)) {
        (ram[OBJ_TYPE + slot], ram[OBJ_STATE + slot], ram[OBJ_X + slot], ram[OBJ_Y + slot]) = (t, s, x, y);
    }

    fn view(ram: &[u8; RAM_SIZE]) -> GameView {
        GameView::new(ram, 0, false, MAP.clone())
    }

    /// No objective; no cheat ledger, so the bag is Link's own.
    fn none(state: &GameView) -> Objective {
        Objective {
            kind: ObjectiveKind::None,
            targets: Default::default(),
            next_rooms: Default::default(),
            pbrs_targets: Default::default(),
            retreats: Default::default(),
            clips: false,
            wrap_ways: false,
            treasure_refused: false,
            drops_first: false,
            bag_drops: false,
            own_bombs: state.bombs(),
            bombs_ahead: 0,
            route_exit: None,
            labels: Vec::new(),
        }
    }

    /// The first observation of `ram`, then one per later image, each `frames` = 4 after the one before.
    fn observe(builder: &mut ObservationBuilder, rams: &[[u8; RAM_SIZE]]) -> Vec<Observation> {
        let mask = ActionMask::default();
        rams.iter()
            .enumerate()
            .map(|(i, ram)| {
                let state = view(ram);
                match i {
                    0 => builder.reset(&state, &none(&state), None, &mask),
                    _ => builder.build_state(&state, &none(&state), None, &mask, None, 4, None, false),
                }
            })
            .collect()
    }

    fn once(ram: &[u8; RAM_SIZE]) -> Observation {
        observe(&mut ObservationBuilder::new(false, false), std::slice::from_ref(ram)).remove(0)
    }

    /// `obs.hidden_positions` on a Red Wizzrobe (slot 1): solid at (112,109), hidden ($20, $1F) with RAM at (120,101)
    /// for two observations, fading in ($C0) there, then solid at (122,101). A Wallmaster in the wall (slot 3,
    /// `visible` 0, not a hidden-position type) keeps its RAM position in every mode.
    #[test]
    fn hidden_positions_ram_last_seen_zero() {
        let mut rams = Vec::new();
        for (s, xy) in [(0xBF, (112, 109)), (0x20, (120, 101)), (0x1F, (120, 101)), (0xC0, (120, 101)), (0xBF, (122, 101))] {
            let mut ram = room(120, 141);
            put(&mut ram, 1, enemy::RED_WIZZROBE, s, xy);
            put(&mut ram, 3, enemy::WALLMASTER, 0, (0, 177));
            rams.push(ram);
        }
        let run = |mode| observe(&mut ObservationBuilder::new(false, false).with_hidden_positions(mode), &rams);
        let (ram, last, zero) = (run(HiddenPositions::Ram), run(HiddenPositions::LastSeen), run(HiddenPositions::Zero));
        let pos = |o: &Observation| {
            let f = &o.entity_features[0];
            [f[e::X], f[e::Y], f[e::DX], f[e::DY], f[e::VX], f[e::VY]]
        };
        let at = |x: f32, y: f32| [x / 255.0, (y - 64.0) / 176.0, (x - 120.0) / 255.0, (y - 141.0) / 176.0];
        let with_v = |p: [f32; 4], vx: f32, vy: f32| [p[0], p[1], p[2], p[3], vx, vy];
        let v = |d: f32| d / (4.0 * VELOCITY_SCALE);
        // `ram`: today's values, the RAM position whether drawn or not.
        assert_eq!(pos(&ram[0]), with_v(at(112.0, 109.0), 0.0, 0.0));
        assert_eq!(pos(&ram[1]), with_v(at(120.0, 101.0), v(8.0), v(-8.0)));
        assert_eq!(pos(&ram[2]), with_v(at(120.0, 101.0), 0.0, 0.0));
        assert_eq!(pos(&ram[4]), with_v(at(122.0, 101.0), v(2.0), 0.0));
        // `last_seen`: the last visible spot, relative to Link now, velocity 0 while hidden and on the first visible
        // observation after; `zero`: nowhere.
        for i in 1..3 {
            assert_eq!(pos(&last[i]), with_v(at(112.0, 109.0), 0.0, 0.0), "last_seen {i}");
            assert_eq!(pos(&zero[i]), [0.0; 6], "zero {i}");
        }
        for o in [&last, &zero] {
            assert_eq!(pos(&o[0]), pos(&ram[0]));
            assert_eq!(pos(&o[3]), with_v(at(120.0, 101.0), 0.0, 0.0), "fading in: visible 0.5, velocity 0");
            assert_eq!(pos(&o[4]), pos(&ram[4]));
        }
        // Everything else is the same in every mode: the Wizzrobe's other columns, the Wallmaster, the other blocks.
        for i in 0..rams.len() {
            for o in [&last[i], &zero[i]] {
                assert_eq!(o.entity_features[2], ram[i].entity_features[2], "the Wallmaster, {i}");
                assert_eq!(o.entity_features[0][e::HP..], ram[i].entity_features[0][e::HP..]);
                assert_eq!(o.entity_features[0][e::PRESENCE], 1.0);
                assert_eq!((o.link, o.room_state, o.entity_types), (ram[i].link, ram[i].room_state, ram[i].entity_types));
            }
        }
        assert_eq!([1, 2, 3].map(|i| ram[i].entity_features[0][e::VISIBLE]), [0.0, 0.0, 0.5]);
        assert_eq!(ram[1].entity_features[2][e::VISIBLE], 0.0);
        assert_eq!(ram[1].entity_features[2][e::X], 0.0);
        assert_eq!(ram[1].entity_features[2][e::Y], (177.0 - 64.0) / 176.0);
    }

    /// Schema 12: nothing tells which monster holds NES slot 1 of a ringleader room (secret trigger 2: once slot 1 is
    /// empty every other monster dies, asm:Secret_Trigger2Ringleader). The room says it is one
    /// (`trigger_ringleader`); two Red Wizzrobes there with their slots exchanged read as the same rows exchanged, in
    /// every per-entity block.
    #[test]
    fn no_column_tells_slot_one_in_a_ringleader_room() {
        assert!(feature_names().entity.iter().all(|n| n != "ringleader"));
        let wizzrobes = |first: (u8, (u8, u8), u8), second: (u8, (u8, u8), u8)| {
            let mut ram = room(120, 141);
            ram[ATTRS_F + 0x78 - SRAM_OFFSET] = 2;
            for (slot, (state, xy, dir)) in [(1, first), (2, second)] {
                put(&mut ram, slot, enemy::RED_WIZZROBE, state, xy);
                ram[OBJ_DIR + slot] = dir;
            }
            let mut builder = ObservationBuilder::new(false, false).with_threat(true).with_chase(true);
            observe(&mut builder, std::slice::from_ref(&ram)).remove(0)
        };
        let (near, far) = ((0xBF, (120, 109), 4), (0xA0, (180, 132), 8));
        let (a, b) = (wizzrobes(near, far), wizzrobes(far, near));
        assert_eq!(a.room_state[r::TRIGGER + 2], 1.0, "trigger_ringleader");
        assert_eq!((a.room_state, a.link, a.chase), (b.room_state, b.link, b.chase));
        for (i, j) in [(0, 1), (1, 0)] {
            assert_eq!(a.entity_types[i], b.entity_types[j]);
            assert_eq!(a.entity_features[i], b.entity_features[j]);
            assert_eq!((a.entity_rel[i], a.entity_contact[i]), (b.entity_rel[j], b.entity_contact[j]));
            assert_eq!((a.entity_threat[i], a.entity_chase[i]), (b.entity_threat[j], b.entity_chase[j]));
            assert_eq!((a.entity_shooter[i], a.entity_wizzrobe[i]), (b.entity_shooter[j], b.entity_wizzrobe[j]));
        }
        assert_ne!(a.entity_features[0], a.entity_features[1], "the two rows differ, so the exchange shows");
        assert_ne!(a.entity_contact[0], a.entity_contact[1]);
    }

    /// Schema 12: an object of a type that hides its heading and is not drawn (a hidden Red Wizzrobe, a Leever under
    /// ground, the Zora before its mound) shows no facing, no RAM velocity and no touch forecast, from where it was
    /// last drawn; drawn, it shows them. Ganon, invisible, keeps all of his with `obs.ganon_masked` off (the owner, Dec
    /// 3; 2.0.3.0's tasks and every family but 2.0.4.0's d3first ganon).
    #[test]
    fn an_object_not_drawn_has_no_heading_and_ganon_keeps_his() {
        const OBJ_QSPEED: usize = 0x3BC;
        const GANON_SCENE_PHASE: usize = 0x445;
        const OBJ_TIMER: usize = 0x28;
        // Each 20 pixels above Link, walking down at him a pixel a frame: (slot, type, its state drawn, hidden).
        let cast = [
            (1, enemy::RED_WIZZROBE, 0xBF, 0x20),
            (2, enemy::BLUE_LEEVER, 3, 0),
            (3, enemy::ZORA, 3, 0),
            (4, enemy::RED_LEEVER, 3, 0),
            (5, enemy::GANON, 0, 0),
        ];
        let mut drawn = room(100, 150);
        drawn[GANON_SCENE_PHASE] = 2;
        for (slot, t, s, _) in cast {
            put(&mut drawn, slot, t, s, (100, 130));
            (drawn[OBJ_DIR + slot], drawn[OBJ_QSPEED + slot]) = (4, 0x40);
        }
        // Ganon is drawn while his timer runs after a sword hit.
        drawn[OBJ_TIMER + 5] = 0x30;
        // Hidden, each has moved on in RAM (a Blue Leever walks under ground, Ganon unseen).
        let mut hidden = drawn;
        for (slot, t, _, s) in cast {
            put(&mut hidden, slot, t, s, (140, 100));
        }
        hidden[OBJ_TIMER + 5] = 0;
        let mut builder = ObservationBuilder::new(false, false).with_threat(true);
        let o = observe(&mut builder, &[drawn, hidden]);
        let facing = |o: &Observation, i: usize| o.entity_features[i][e::FACING..e::FACING + 4].to_vec();
        // `entity_contact`: vx, vy, harms; contact_* 3-7, closest_* 8-12 (straight lines). `entity_threat`: soon_*
        // 0-4, near_* 5-9.
        let heading = |o: &Observation, i: usize| {
            let (c, t) = (&o.entity_contact[i], &o.entity_threat[i]);
            (facing(o, i), [c[0], c[1], c[2]], c[3] > 0.0, t[0] > 0.0)
        };
        let down = vec![0.0, 1.0, 0.0, 0.0];
        for (slot, t, _, _) in cast {
            let i = slot - 1;
            assert_eq!(o[0].entity_features[i][e::VISIBLE], 1.0, "${t:02X} drawn");
            assert_eq!(heading(&o[0], i), (down.clone(), [0.0, 1.0, 1.0], true, true), "${t:02X} drawn");
            assert_eq!(o[1].entity_features[i][e::VISIBLE], 0.0, "${t:02X} hidden");
            // Shown where it was last drawn, whatever RAM holds.
            assert_eq!(o[1].entity_features[i][e::X..=e::DY], o[0].entity_features[i][e::X..=e::DY], "${t:02X}");
            assert_eq!(o[1].entity_rel[i], o[0].entity_rel[i], "${t:02X}: geometry from the shown position");
            if t == enemy::GANON {
                assert_eq!(heading(&o[1], i), (down.clone(), [0.0, 1.0, 1.0], true, true), "Ganon keeps his heading");
                continue;
            }
            assert_eq!(facing(&o[1], i), [0.0; 4], "${t:02X} hidden");
            let mut contact = [0f32; ENTITY_CONTACT_SIZE];
            for k in [8, 18] {
                contact[k..k + 5].fill(2.0);
            }
            assert_eq!(o[1].entity_contact[i], contact, "${t:02X}: as a slot that does not harm");
            assert_eq!(o[1].entity_threat[i][..10], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], "${t:02X}");
        }
        // `obs.hidden_positions: ram` gives the RAM position; the heading stays hidden.
        let mut builder = ObservationBuilder::new(false, false).with_hidden_positions(HiddenPositions::Ram);
        let ram = observe(&mut builder, &[drawn, hidden]).remove(1);
        assert_eq!(facing(&ram, 0), [0.0; 4]);
        assert_eq!(ram.entity_contact[0][..3], [0.0; 3]);
    }

    /// `touch_damage` per type and ring, and `in_line` on the observation (a hidden shooter has no line).
    #[test]
    fn touch_damage_and_in_line_in_the_observation() {
        let mut ram = room(100, 150);
        put(&mut ram, 1, enemy::BLUE_GORIYA, 0, (100, 100));
        ram[OBJ_DIR + 1] = 4;
        put(&mut ram, 2, enemy::RED_WIZZROBE, 0x20, (100, 200));
        ram[OBJ_DIR + 2] = 8;
        put(&mut ram, 3, enemy::GANON, 0, (30, 100));
        for (ring, goriya, ganon) in [(0, 0.25, 1.0), (1, 0.125, 0.5), (2, 0.0625, 0.25)] {
            ram[zelda::Var::Ring.addr() as usize] = ring;
            let f = once(&ram).entity_features;
            assert_eq!((f[0][e::TOUCH_DAMAGE], f[2][e::TOUCH_DAMAGE]), (goriya, ganon), "ring {ring}");
        }
        let f = once(&ram).entity_features;
        assert_eq!(f[0][e::IN_LINE], 1.0, "the Goriya faces down at Link");
        assert_eq!(f[1][e::IN_LINE], 0.0, "the Wizzrobe faces up at Link, hidden");
        ram[OBJ_STATE + 2] = 0xBF;
        assert_eq!(once(&ram).entity_features[1][e::IN_LINE], 1.0, "solid");
        ram[OBJ_DIR + 1] = 8;
        assert_eq!(once(&ram).entity_features[0][e::IN_LINE], 0.0, "facing away");
    }

    /// The `link` block's schema 6 columns: the Bubbles' sword block, ARROW, the rupees and the route's reserve.
    #[test]
    fn link_schema6_columns() {
        let link_of = |ram: &[u8; RAM_SIZE], reserve: u8, mask: &ActionMask| {
            let mut builder = ObservationBuilder::new(false, false);
            builder.rupee_reserve = reserve;
            let state = view(ram);
            let v = builder.reset(&state, &none(&state), None, mask).link;
            [l::SWORD_BLOCKED, l::SWORD_BLOCKED_TIME, l::ARROW_USABLE, l::RUPEE_RESERVE, l::RUPEES_SPARE, l::RUPEES_FEW]
                .map(|i| v[i])
        };
        let none_mask = ActionMask::default();
        let mut ram = room(120, 141);
        assert_eq!(link_of(&ram, 0, &none_mask), [0.0; 6]);
        ram[SWORD_BLOCKED_LONG_TIMER] = 0x10;
        assert_eq!(link_of(&ram, 0, &none_mask)[..2], [1.0, 1.0]);
        ram[SWORD_BLOCKED_LONG_TIMER] = 0x0F;
        assert_eq!(link_of(&ram, 0, &none_mask)[..2], [1.0, 0.9375]);
        (ram[SWORD_BLOCKED_LONG_TIMER], ram[IS_SWORD_BLOCKED]) = (0, 1);
        assert_eq!(link_of(&ram, 0, &none_mask)[..2], [1.0, 0.0], "the Q2 Bubble's block has no timer");
        ram[IS_SWORD_BLOCKED] = 0;
        let mut arrow = ActionMask::default();
        arrow.kind[ActionKind::Arrow.index()] = true;
        assert_eq!(link_of(&ram, 0, &arrow)[2], 1.0);
        let rupees = zelda::Var::Rupees.addr() as usize;
        ram[rupees] = 3;
        assert_eq!(link_of(&ram, 5, &none_mask)[3..], [5.0 / 16.0, 0.0, 3.0 / 16.0]);
        ram[rupees] = 12;
        assert_eq!(link_of(&ram, 5, &none_mask)[3..], [5.0 / 16.0, 7.0 / 16.0, 12.0 / 16.0]);
        ram[rupees] = 200;
        assert_eq!(link_of(&ram, 40, &none_mask)[3..], [1.0, 1.0, 1.0]);
    }

    /// The `link` block's inventory columns for the items a 100% run holds and `d3first` never does (AGENTS.md "A
    /// feature switched off for the route stays working"): each reads its own inventory byte and no other, the
    /// two-grade items (candle, arrow, ring, potion) one column a grade; `has_key` holds with the magic key and no
    /// key; the bag's columns divide by the bag (8, 12 and 16: the bomb upgrades of 5x17 and 7x48); the purse stops
    /// at the game's 255.
    #[test]
    fn link_inventory_columns_of_the_hundred_items() {
        use zelda::Var;
        let link = |ram: &[u8; RAM_SIZE]| once(ram).link;
        let at = |var: Var| var.addr() as usize;
        let base = room(120, 141);
        let held = [
            (Var::MagicRod, 1, l::ROD),
            (Var::Book, 1, l::BOOK),
            (Var::MagicKey, 1, l::MAGIC_KEY),
            (Var::PowerBracelet, 1, l::BRACELET),
            (Var::Letter, 1, l::LETTER),
            (Var::Letter, 2, l::LETTER),
            (Var::RegularBoomerang, 1, l::BOOMERANG),
            (Var::MagicBoomerang, 1, l::MAGIC_BOOMERANG),
            (Var::MagicShield, 1, l::MAGIC_SHIELD),
            (Var::Ring, 1, l::RING_BLUE),
            (Var::Ring, 2, l::RING_RED),
            (Var::Candle, 1, l::CANDLE_BLUE),
            (Var::Candle, 2, l::CANDLE_RED),
            (Var::Arrows, 1, l::ARROW_WOOD),
            (Var::Arrows, 2, l::ARROW_SILVER),
            (Var::Potion, 1, l::POTION_BLUE),
            (Var::Potion, 2, l::POTION_RED),
            (Var::Bow, 1, l::BOW),
            (Var::Whistle, 1, l::WHISTLE),
            (Var::Food, 1, l::FOOD),
            (Var::Raft, 1, l::RAFT),
            (Var::StepLadder, 1, l::LADDER),
        ];
        let columns: Vec<usize> = {
            let mut c: Vec<usize> = held.iter().map(|&(_, _, column)| column).collect();
            c.push(l::HAS_KEY);
            c.sort_unstable();
            c.dedup();
            c
        };
        let empty = link(&base);
        for &column in &columns {
            assert_eq!(empty[column], 0.0, "column {column}: nothing held");
        }
        for (var, value, column) in held {
            let mut ram = base;
            ram[at(var)] = value;
            let v = link(&ram);
            for &other in &columns {
                // The magic key is a key to every door: `has_key` holds with it.
                let want = other == column || (var == Var::MagicKey && other == l::HAS_KEY);
                assert_eq!(v[other], f32::from(u8::from(want)), "{var:?} = {value}: column {other}");
            }
        }
        // Keys: the count over 8, `has_key` from one key on, and with the magic key at none.
        let mut ram = base;
        ram[at(Var::Keys)] = 2;
        assert_eq!((link(&ram)[l::KEYS], link(&ram)[l::HAS_KEY]), (0.25, 1.0));
        (ram[at(Var::Keys)], ram[at(Var::MagicKey)]) = (0, 1);
        assert_eq!((link(&ram)[l::KEYS], link(&ram)[l::HAS_KEY]), (0.0, 1.0));
        // The bag: 8 where the game holds no maximum yet, then the upgrades' 12 and 16.
        let bag = |max: u8, bombs: u8, reserve: u8| {
            let mut ram = base;
            (ram[at(Var::BombMax)], ram[at(Var::Bombs)]) = (max, bombs);
            let mut builder = ObservationBuilder::new(false, false);
            builder.bomb_reserve = reserve;
            let state = view(&ram);
            let v = builder.reset(&state, &none(&state), None, &ActionMask::default()).link;
            [v[l::BOMBS], v[l::HAS_BOMBS], v[l::BOMB_RESERVE], v[l::BOMBS_SPARE]]
        };
        let part = |n: f64, of: f64| (n / of) as f32;
        assert_eq!(bag(0, 4, 2), [0.5, 1.0, 0.25, 0.25], "no maximum in RAM reads as 8");
        assert_eq!(bag(8, 8, 8), [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(bag(12, 6, 3), [0.5, 1.0, 0.25, 0.25]);
        assert_eq!(bag(12, 12, 8), [1.0, 1.0, part(8.0, 12.0), part(4.0, 12.0)]);
        assert_eq!(bag(16, 4, 8), [0.25, 1.0, 0.5, 0.0]);
        assert_eq!(bag(16, 16, 0), [1.0, 1.0, 0.0, 1.0]);
        assert_eq!(bag(16, 0, 0), [0.0, 0.0, 0.0, 0.0]);
        // The purse: what Link holds once a count settles, never past the game's 255.
        let purse = |rupees: u8, adding: u8| {
            let mut ram = base;
            (ram[at(Var::Rupees)], ram[at(Var::RupeesToAdd)]) = (rupees, adding);
            link(&ram)[l::RUPEES]
        };
        assert_eq!(purse(255, 0), 1.0);
        assert_eq!(purse(200, 100), 1.0, "a count that would pass the cap: the column stops at 255");
        assert_eq!(purse(51, 0), part(51.0, 255.0));
    }

    /// The `room_state` block's schema 6 columns: the frame counter's beats (schema 12: in Ganon's room 9:0x42 only),
    /// the Wallmasters' wait and lure.
    #[test]
    fn room_state_schema6_columns() {
        let cols = |ram: &[u8; RAM_SIZE]| {
            let v = once(ram).room_state;
            [r::FRAME_PHASE_32, r::FRAME_PHASE_64, r::WALLMASTER_COOLDOWN, r::WALLMASTER_LURE].map(|i| v[i])
        };
        let mut ram = room(0x20, 0x8D);
        ram[FRAME_COUNTER] = 0x47;
        ram[WALLMASTER_TIMER] = 0x30;
        assert_eq!(cols(&ram), [0.0; 4], "not Ganon's room: the counter is not read; no Wallmaster: no wait, no lure");
        put(&mut ram, 1, enemy::BLUE_WIZZROBE, 0, (60, 100));
        assert_eq!(cols(&ram), [0.0; 4], "a Blue Wizzrobe: the counter is still not read");
        ram[OBJ_TYPE + 1] = 0;
        (ram[LEVEL], ram[ROOM_ID]) = (9, 0x42);
        assert_eq!(cols(&ram), [7.0 / 32.0, 7.0 / 64.0, 0.0, 0.0], "Ganon's room before he is made: as schema 11");
        put(&mut ram, 1, enemy::GANON, 0, (0x50, 0x5D));
        assert_eq!(cols(&ram), [7.0 / 32.0, 7.0 / 64.0, 0.0, 0.0], "Ganon's room: as schema 11");
        ram[OBJ_TYPE + 1] = 0;
        assert_eq!(cols(&ram), [7.0 / 32.0, 7.0 / 64.0, 0.0, 0.0], "after his ashes: still his room");
        ram[ROOM_ID] = 0x32;
        assert_eq!(cols(&ram), [0.0; 4], "the room north of his: not read");
        (ram[LEVEL], ram[ROOM_ID]) = (6, 0x78);
        put(&mut ram, 4, enemy::WALLMASTER, 0, (0, 177));
        assert_eq!(cols(&ram)[2..], [0.5, 1.0]);
        ram[WALLMASTER_TIMER] = 0xC0;
        assert_eq!(cols(&ram)[2], 1.0, "clamped");
        ram[OBJ_X] = 0x21;
        assert_eq!(cols(&ram)[3], 0.0, "one pixel off the wall (walked: no hand comes out)");
        ram[OBJ_X] = 0x20;
        ram[OBJ_STATE + 4] = 1;
        assert_eq!(cols(&ram)[3], 0.0, "every hand out of the wall");
    }

    /// Schema 13 (T2's input): `wallmaster_flush` is Link on a pixel a hand comes out at with a Wallmaster in the room,
    /// whether or not one waits in the wall (P93: hands came only at X `$20`/`$D0`, Y `$5D`/`$BD`; never half a square
    /// off, never in a corner square).
    #[test]
    fn room_state_wallmaster_flush() {
        let cols = |ram: &[u8; RAM_SIZE]| {
            let v = once(ram).room_state;
            [r::WALLMASTER_LURE, r::WALLMASTER_FLUSH].map(|i| v[i])
        };
        let mut ram = room(0x20, 0x8D);
        assert_eq!(cols(&ram), [0.0, 0.0], "no Wallmaster");
        put(&mut ram, 4, enemy::WALLMASTER, 0, (0, 177));
        for ((x, y), flush) in [
            ((0x20, 0x8D), 1.0),
            ((0xD0, 0x75), 1.0),
            ((0x60, 0x5D), 1.0),
            ((0x60, 0xBD), 1.0),
            ((0x28, 0x75), 0.0),
            ((0x60, 0x65), 0.0),
            ((0x21, 0x8D), 0.0),
            ((0x20, 0x5D), 0.0),
            ((0xD0, 0xBD), 0.0),
        ] {
            (ram[OBJ_X], ram[OBJ_Y]) = (x, y);
            assert_eq!(cols(&ram), [flush, flush], "Link at (${x:02X}, ${y:02X}), a hand waiting");
        }
        (ram[OBJ_X], ram[OBJ_Y], ram[OBJ_STATE + 4]) = (0x20, 0x8D, 1);
        assert_eq!(cols(&ram), [0.0, 1.0], "every hand out of the wall: flush, no lure");
    }

    /// Schema 12: `shot_beat_known` and `shot_beat_time` are the watch's count since a Blue Wizzrobe's shot was seen
    /// leaving, never the frame counter: 0 until a shot is seen, then the frames to the next frame one can shoot on, in
    /// 2-frame steps; 0 again once no Blue Wizzrobe is left.
    #[test]
    fn the_shot_beat_columns_are_the_watchs_count() {
        let cols = |ram: &[u8; RAM_SIZE], watch: &Watch| {
            let state = GameView::watched(ram, 0, false, MAP.clone(), watch.clone());
            let v = ObservationBuilder::new(false, false).reset(&state, &none(&state), None, &ActionMask::default());
            [r::FRAME_PHASE_32, r::FRAME_PHASE_64, r::SHOT_BEAT_KNOWN, r::SHOT_BEAT_TIME].map(|i| v.room_state[i])
        };
        let frame = |ram: &mut [u8; RAM_SIZE], watch: &mut Watch| {
            ram[FRAME_COUNTER] = ram[FRAME_COUNTER].wrapping_add(1);
            watch.frame(&ram[..]);
        };
        let mut ram = room(120, 141);
        put(&mut ram, 1, enemy::BLUE_WIZZROBE, 0, (60, 100));
        ram[FRAME_COUNTER] = 0x1D;
        let mut watch = Watch::default();
        for _ in 0..2 {
            frame(&mut ram, &mut watch);
            assert_eq!(cols(&ram, &watch), [0.0; 4], "no shot seen: nothing of the counter");
        }
        // Its shot ($58) leaves on the frame the counter reads $20.
        put(&mut ram, 11, 0x58, 0x10, (76, 100));
        frame(&mut ram, &mut watch);
        assert_eq!((ram[FRAME_COUNTER], cols(&ram, &watch)), (0x20, [0.0, 0.0, 1.0, 1.0]));
        for _ in 0..80 {
            frame(&mut ram, &mut watch);
            let to_beat = 32 - (ram[FRAME_COUNTER] & 0x1E);
            assert_eq!(cols(&ram, &watch), [0.0, 0.0, 1.0, f32::from(to_beat) / 32.0], "${:02X}", ram[FRAME_COUNTER]);
        }
        // Two frames alike: the counter's lowest bit is not told.
        let even = cols(&ram, &watch);
        frame(&mut ram, &mut watch);
        assert_eq!((ram[FRAME_COUNTER] & 1, cols(&ram, &watch)), (1, even));
        // No Blue Wizzrobe left: nothing to tell.
        ram[OBJ_TYPE + 1] = 0;
        assert_eq!(cols(&ram, &watch), [0.0; 4]);
    }

    /// Schema 11: the rupee columns read the purse (`InvRupees` + to add − to subtract), so a count in progress reads
    /// as it will settle: 0x0f's 100 rupees read 100 from the first frame of its 200, an arrow's rupee is gone at once.
    #[test]
    fn the_rupee_columns_read_the_purse_while_a_count_runs() {
        let cols = |ram: &[u8; RAM_SIZE]| {
            let mut builder = ObservationBuilder::new(false, false);
            builder.rupee_reserve = 5;
            let state = view(ram);
            let v = builder.reset(&state, &none(&state), None, &ActionMask::default()).link;
            [l::RUPEES, l::RUPEES_SPARE, l::RUPEES_FEW].map(|i| v[i])
        };
        let [rupees, add, sub] = [zelda::Var::Rupees, zelda::Var::RupeesToAdd, zelda::Var::RupeesToSubtract]
            .map(|v| v.addr() as usize);
        let mut ram = room(120, 141);
        (ram[rupees], ram[add]) = (0, 100);
        let settled = cols(&ram);
        assert_eq!(settled, [(100.0f64 / 255.0) as f32, 1.0, 1.0]);
        (ram[rupees], ram[add]) = (40, 60);
        assert_eq!(cols(&ram), settled, "mid-count: the same purse");
        (ram[rupees], ram[add]) = (100, 0);
        assert_eq!(cols(&ram), settled);
        // An arrow shot with 10: 9 at once, though InvRupees still reads 10 until the count takes it.
        (ram[rupees], ram[add], ram[sub]) = (10, 0, 1);
        assert_eq!(cols(&ram), [(9.0f64 / 255.0) as f32, 4.0 / 16.0, 9.0 / 16.0]);
        // The game holds at most 255.
        (ram[rupees], ram[add], ram[sub]) = (250, 20, 0);
        assert_eq!(cols(&ram)[0], 1.0);
    }

    /// Schema 11: where Link's shove lands and the frames it has left, cut on the grid at a wall (asm:Shove_MovePixels).
    #[test]
    fn the_shove_landing_is_cut_at_a_wall() {
        const LINK_SHOVE_DISTANCE: usize = 0xD3;
        let cols = |ram: &[u8; RAM_SIZE]| {
            let v = once(ram).link;
            [l::SHOVE_LAND_DX, l::SHOVE_LAND_DY, l::SHOVE_FRAMES].map(|i| v[i])
        };
        let (tiles, _) = zelda::tables::TILE_LAYOUT;
        let mut base = room(0x78, 0x6D);
        // The room's bounds (asm:Room_BoundDirA) out of the way; a wall in the four leftmost tile columns.
        base[0x346..0x34A].copy_from_slice(&[0x00, 0xF0, 0x00, 0xDD]);
        base[0x34A] = 0x78;
        for column in 0..4 {
            base[tiles + column * 22..tiles + column * 22 + 22].fill(0xF0);
        }
        assert_eq!(cols(&base), [0.0; 3], "no shove");
        // Mid-room, shoved E the full $20 pixels, already moving: 8 frames of 4 pixels and the one that clears it.
        let mut ram = base;
        (ram[OBJ_SHOVE_DIR], ram[LINK_SHOVE_DISTANCE], ram[LINK_GRID_OFFSET]) = (0x01, 0x20, 0);
        assert_eq!(cols(&ram), [1.0, 0.0, 0.9]);
        // 8 pixels from the wall, shoved W on its first frame: the grid point at the wall stops it after 8 pixels
        // (the first frame, 2 of 4 pixels, the frame whose first pixel is blocked).
        let mut ram = base;
        (ram[OBJ_X], ram[OBJ_DIR]) = (0x28, 2);
        (ram[OBJ_SHOVE_DIR], ram[LINK_SHOVE_DISTANCE], ram[LINK_GRID_OFFSET]) = (0x82, 0x20, 0);
        assert_eq!(cols(&ram), [-8.0 / 32.0, 0.0, 0.4]);
        // Already against it: nothing left to carry, one frame to clear it.
        ram[OBJ_X] = 0x20;
        ram[OBJ_SHOVE_DIR] = 0x02;
        assert_eq!(cols(&ram), [0.0, 0.0, 0.1]);
    }

    // --- schema 14 (2.0.6.0): the bomb proximity and the bomb block (docs/bomb-proximity.md) ---

    const OBJ_TIMER: usize = 0x28;

    /// A bomb of Link's in object slot `slot` (`$10`/`$11`): state, timer, corner, laid facing `dir`.
    fn bomb(ram: &mut [u8; RAM_SIZE], slot: usize, state: u8, timer: u8, (x, y): (u8, u8), dir: u8) {
        (ram[OBJ_STATE + slot], ram[OBJ_TIMER + slot], ram[OBJ_X + slot], ram[OBJ_Y + slot], ram[OBJ_DIR + slot]) =
            (state, timer, x, y, dir);
    }

    fn link_bombs(o: &Observation) -> [f32; 8] {
        o.link[l::BOMB_FUSE..l::BOMB_FUSE + 8].try_into().unwrap()
    }

    /// The proximity at known distances from one fusing bomb laid facing E at (100, 100): `$17` px inside, 48 px of
    /// range, Manhattan outside the box; a Gel's half-width middle; the bomb bit of the mask, a shot, a dying monster
    /// and a Dodongo read 0; a flashing monster its geometric value; the Darknut's parry with both facings read now; a
    /// hidden Red Wizzrobe 0 (its RAM value under `hidden_positions: ram`); a monster across the screen 0.
    #[test]
    fn the_proximity_at_known_distances() {
        let mut ram = room(100, 150);
        bomb(&mut ram, 0x10, 0x12, 0x30, (100, 100), 1);
        put(&mut ram, 1, enemy::STALFOS, 0, (100, 100)); // on the bomb
        ram[OBJ_INVINCIBILITY_TIMER + 1] = 0x10; // flashing: still its geometric value
        put(&mut ram, 2, enemy::STALFOS, 0, (123, 100)); // dx 23: the box's last pixel
        put(&mut ram, 3, enemy::STALFOS, 0, (147, 100)); // gx 24
        put(&mut ram, 4, enemy::STALFOS, 0, (171, 100)); // gx 48: the range
        put(&mut ram, 5, enemy::STALFOS, 0, (135, 135)); // gx 12, gy 12
        put(&mut ram, 6, enemy::STALFOS, 0, (100, 52)); // dy −48 (above): gy 25
        put(&mut ram, 7, enemy::BLUE_GEL, 0, (151, 100)); // half width: its middle x + 4, dx 47
        ram[OBJ_ATTR + 7] = 0x43;
        put(&mut ram, 8, enemy::STALFOS, 0, (100, 100));
        ram[OBJ_INVINCIBILITY_MASK + 8] = 0x08; // immune to bombs
        put(&mut ram, 9, 0x5B, 0, (100, 100)); // a shot is no monster
        put(&mut ram, 10, enemy::STALFOS, 0, (100, 100));
        ram[OBJ_METASTATE + 10] = 0x10; // dying
        put(&mut ram, 11, enemy::DODONGO, 0, (100, 100)); // its own bomb rules, mask or not
        let f = once(&ram).entity_features;
        let p: Vec<f32> = f.iter().map(|r| r[e::BOMB_PROXIMITY]).collect();
        assert_eq!(p, [1.0, 1.0, 0.5, 0.0, 0.5, 1.0 - 25.0 / 48.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]);

        // Across the screen: 192 px is far (the game's 8-bit difference would read 64).
        let mut ram = room(100, 150);
        bomb(&mut ram, 0x10, 0x12, 0x30, (16, 100), 2);
        put(&mut ram, 1, enemy::STALFOS, 0, (208, 100));
        put(&mut ram, 2, enemy::STALFOS, 0, (224, 100));
        assert_eq!(once(&ram).entity_features[..2].iter().map(|r| r[e::BOMB_PROXIMITY]).collect::<Vec<_>>(), [0.0, 0.0]);

        // The Darknut parries facing exactly against the bomb's direction (E | W = 3), read now; along or across, its
        // geometric value. A bomb laid facing N is parried by one facing S (8 | 4 = $0C).
        let mut ram = room(100, 150);
        bomb(&mut ram, 0x10, 0x12, 0x20, (100, 100), 1);
        put(&mut ram, 1, enemy::BLUE_DARKNUT, 0, (110, 100));
        let at = |ram: &[u8; RAM_SIZE], dir: u8| {
            let mut ram = *ram;
            ram[OBJ_DIR + 1] = dir;
            once(&ram).entity_features[0][e::BOMB_PROXIMITY]
        };
        assert_eq!([at(&ram, 2), at(&ram, 1), at(&ram, 8), at(&ram, 4)], [0.0, 1.0, 1.0, 1.0]);
        ram[OBJ_DIR + 0x10] = 8;
        assert_eq!([at(&ram, 4), at(&ram, 8), at(&ram, 2)], [0.0, 1.0, 1.0]);
        ram[OBJ_TYPE + 1] = enemy::RED_DARKNUT;
        assert_eq!(at(&ram, 4), 0.0, "the red Darknut parries alike");

        // A Red Wizzrobe between appearances is shown hidden: no proximity; drawn, its value; under `ram`, its RAM one.
        let mut ram = room(100, 150);
        bomb(&mut ram, 0x10, 0x13, 0x10, (100, 100), 1);
        put(&mut ram, 1, enemy::RED_WIZZROBE, 0x20, (100, 100));
        assert_eq!(once(&ram).entity_features[0][e::BOMB_PROXIMITY], 0.0);
        let mut builder = ObservationBuilder::new(false, false).with_hidden_positions(HiddenPositions::Ram);
        assert_eq!(observe(&mut builder, std::slice::from_ref(&ram))[0].entity_features[0][e::BOMB_PROXIMITY], 1.0);
        ram[OBJ_STATE + 1] = 0xBF;
        assert_eq!(once(&ram).entity_features[0][e::BOMB_PROXIMITY], 1.0);
    }

    /// No bomb, a bomb in its clouds and a fire read empty; a fusing bomb its place and fuse in the fuse columns,
    /// whatever its slot; with a second bomb laid while the first blasts, the blasting one in the blast columns and
    /// each monster the larger of its two proximities.
    #[test]
    fn the_bomb_block_and_two_bombs() {
        let mut ram = room(100, 150);
        put(&mut ram, 1, enemy::STALFOS, 0, (40, 100));
        let empty = |ram: &[u8; RAM_SIZE]| {
            let o = once(ram);
            assert_eq!(link_bombs(&o), [0.0; 8]);
            assert!(o.entity_features.iter().all(|f| f[e::BOMB_PROXIMITY] == 0.0));
        };
        empty(&ram);
        bomb(&mut ram, 0x10, 0x14, 0x06, (40, 100), 1);
        empty(&ram);
        bomb(&mut ram, 0x10, 0x21, 0x10, (40, 100), 1);
        empty(&ram);

        bomb(&mut ram, 0x11, 0x12, 0x18, (164, 194), 1);
        let o = once(&ram);
        let fusing = [1.0, 64.0 / 255.0, 44.0 / 176.0, 0.5];
        assert_eq!(link_bombs(&o), [fusing, [0.0; 4]].concat()[..], "slot $11's fuse in the fuse columns");
        assert_eq!(o.entity_features[0][e::BOMB_PROXIMITY], 0.0, "the Stalfos is far from it");

        // Slot $10 blasting, 12 frames on its timer: 11 hurting frames left after this one.
        bomb(&mut ram, 0x10, 0x13, 0x0C, (40, 100), 1);
        let o = once(&ram);
        assert_eq!(link_bombs(&o), [fusing, [1.0, -60.0 / 255.0, -50.0 / 176.0, 11.0 / 23.0]].concat()[..]);
        assert_eq!(o.entity_features[0][e::BOMB_PROXIMITY], 1.0, "the larger: in the blasting one's box");
        let mut swapped = room(100, 150);
        put(&mut swapped, 1, enemy::STALFOS, 0, (40, 100));
        bomb(&mut swapped, 0x11, 0x13, 0x0C, (40, 100), 1);
        bomb(&mut swapped, 0x10, 0x12, 0x18, (164, 194), 1);
        assert_eq!(link_bombs(&once(&swapped)), link_bombs(&o), "the columns are by state, not slot");
        // The blast's first frame reads 1, its last 0.
        bomb(&mut swapped, 0x11, 0x13, 0x18, (40, 100), 1);
        assert_eq!(link_bombs(&once(&swapped))[l::BOMB_BLAST - l::BOMB_FUSE + l::BOMB_FRAMES], 1.0);
        bomb(&mut swapped, 0x11, 0x13, 0x01, (40, 100), 1);
        assert_eq!(link_bombs(&once(&swapped))[l::BOMB_BLAST - l::BOMB_FUSE + l::BOMB_FRAMES], 0.0);
    }

    /// The swing-step charge's gate (`zelda::bombs::bomb_live`): the bomb in that slot in its fuse or its blast; not the
    /// other slot's, not once the bomb is in its clouds.
    #[test]
    fn a_live_bomb_is_in_its_fuse_or_its_blast() {
        use zelda::bombs::bomb_live;
        let mut ram = room(100, 150);
        bomb(&mut ram, 0x10, 0x12, 0x20, (100, 100), 1);
        assert!(bomb_live(&ram, 0x10) && !bomb_live(&ram, 0x11));
        ram[OBJ_STATE + 0x10] = 0x13;
        assert!(bomb_live(&ram, 0x10));
        ram[OBJ_STATE + 0x10] = 0x14;
        assert!(!bomb_live(&ram, 0x10), "the clouds hurt nothing");
        // A bomb in its fuse beside one blasting: both live.
        bomb(&mut ram, 0x10, 0x12, 0x30, (100, 100), 1);
        bomb(&mut ram, 0x11, 0x13, 0x10, (60, 100), 1);
        assert!(bomb_live(&ram, 0x10) && bomb_live(&ram, 0x11));
    }
}

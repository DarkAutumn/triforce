//! Zelda game model and session, emulator-agnostic over [`Nes`].
//!
//! Ported from the old Python game stack (removed; history in docs/decisions.md 2026-11-05).

pub mod actions;
pub mod aimless;
pub mod attack;
pub mod beams;
pub mod blocks;
pub mod bomb_windows;
pub mod bombs;
pub mod belief;
pub mod chase;
pub mod cheats;
pub mod clips;
pub mod clump;
pub mod contact;
pub mod change;
pub mod darknut_rules;
pub mod decisions;
pub mod drops;
pub mod efficacy;
pub mod enums;
pub mod executor;
pub mod exposed;
pub mod game;
pub mod game_map;
pub mod goals;
pub mod graphics;
pub mod hands;
pub mod hearts;
pub mod ledger;
pub mod linger;
pub mod nes;
pub mod objectives;
pub mod object_rules;
pub mod power_on;
pub mod rng;
pub mod room;
pub mod room_entry;
pub mod room_state;
pub mod screen;
pub mod session;
pub mod shooter;
pub mod split;
#[cfg(feature = "zcore")]
pub mod state_file;
pub mod submenu;
pub mod supply;
pub mod swing_check;
pub mod tables;
pub mod tiles;
pub mod threat;
pub mod vars;
pub mod visits;
pub mod watch;
pub mod wall_fights;
pub mod whirlwind;
pub mod wizzrobe;

pub use actions::{Action, ActionMask, Form, MASK_SIZE, compute_action_mask};
pub use change::{Change, LookAhead, MazeLoop, Observed};
pub use enums::{ActionKind, Direction, MapLocation, Position, Tile};
pub use executor::{Interrupt, OptionResult, ZeldaError};
pub use game::GameView;
pub use game_map::GameMap;
pub use nes::Nes;
pub use session::{LoadOptions, Session, SessionCheckpoint, SessionSnapshot, TrialOutcome};
pub use vars::Var;

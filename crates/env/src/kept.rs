//! A chain run handed on to another process: on its way the run leaves, at every route step, its whole machine and
//! what the chain knows about it ([`ChainEnv::set_keep`](crate::ChainEnv::set_keep)), and another run goes on from
//! there ([`crate::chain::RunStart::Relay`]; `triforce/relay.py` plays a route so, leg by leg).
//!
//! Two files: `<step>/<seed>.state`, the machine with the session's watch (`zelda::state_file`), and
//! `<step>/<seed>.json`, a [`Kept`]: everything above the machine that the rest of the run depends on. The cut is on
//! entering the step's room, before the first decision there, where the trackers of a room visit start afresh anyway, so
//! none of them is here. With the random register left alone and the same seed, the run that goes on is the unbroken
//! run, byte for byte (`crates/env/tests/kept.rs`; `python -m triforce.relay prove` plays the real network both ways).

use crate::error::EnvError;
use serde::{Deserialize, Serialize};
use std::path::Path;
use zelda::MapLocation;
use zelda::cheats::LedgerMemory;
use zelda::objectives::RouteMemory;

/// The version of [`Kept`] this build writes, and the only one it reads.
pub const VERSION: u32 = 1;

/// A room visit of the run so far, as the rules that end a run look back at it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Visited {
    pub location: MapLocation,
    pub outcome: String,
    pub step: Option<usize>,
}

/// The last action, as far as the next observation's history holds it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LastAction {
    /// Its head indices (`Action::to_indices`).
    pub action: [usize; 3],
    pub frames: u32,
    /// The index in `Interrupt::ALL` of what ended it early.
    pub interrupt: Option<usize>,
}

/// A run on entering a route step's room, beside its machine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Kept {
    pub version: u32,
    pub route: String,
    /// The route step whose room Link just entered.
    pub step: usize,
    /// The session's counts, which its state file leaves out.
    pub session_frames: u64,
    pub session_steps: u64,
    /// The run's totals (`RunResult`): its caps count on from them.
    pub steps: u64,
    pub frames: u64,
    pub retreats: u32,
    #[serde(default)]
    pub clock_retreats: u32,
    pub wrong_exits: u32,
    /// Every room visited, the one just entered left out.
    pub rooms: Vec<Visited>,
    pub completion: RouteMemory,
    pub cheats: LedgerMemory,
    pub clips_allowed: bool,
    pub clips_flipped: bool,
    /// The policy that acted last: where it plays the next room too, its observation goes on instead of starting over.
    pub acting: String,
    pub last: LastAction,
}

impl Kept {
    /// The file beside the state file `state`.
    pub fn read(state: &Path) -> Result<Kept, EnvError> {
        let path = state.with_extension("json");
        let bad = |e: &dyn std::fmt::Display| EnvError::State(format!("{}: {e}", path.display()));
        let kept: Kept = serde_json::from_slice(&std::fs::read(&path).map_err(|e| bad(&e))?).map_err(|e| bad(&e))?;
        if kept.version != VERSION {
            return Err(bad(&format!("a kept run of version {}, this build reads {VERSION}", kept.version)));
        }
        Ok(kept)
    }

    /// Written before the state file, which is what a reader looks for.
    pub fn write(&self, state: &Path) -> Result<(), EnvError> {
        let path = state.with_extension("json");
        let bad = |e: &dyn std::fmt::Display| EnvError::State(format!("{}: {e}", path.display()));
        std::fs::write(&path, serde_json::to_vec(self).map_err(|e| bad(&e))?).map_err(|e| bad(&e))
    }
}

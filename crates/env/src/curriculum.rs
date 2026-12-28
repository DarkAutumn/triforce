//! Backward curriculum over explored trajectories (Salimans & Chen 2018).
//!
//! `Explorer::write` stores one successful path per seed state as `<dir>/<state>/NNNN.state` plus
//! `trajectory.json`; more paths from the same seed state (other explore seeds, so other RNG draws: Dodongo's
//! patterns) live beside it as `<dir>/<state>~s<seed>/` and are tracks of their own, keyed by directory name.
//! Each trajectory has a start *point*: episodes start uniformly in `[point, point + stride)`,
//! `stride = ceil(length / stages)`; the point starts one stride before the end.  Once `window` episodes of the
//! current stage finish, the point moves a stride earlier if at least `threshold` of them succeeded, else the
//! stage's counters restart.  A trajectory whose point reaches 0 is complete and no longer sampled.
//!
//! A training's curriculum ([`Curriculum::of_seeds`]) keeps only the tracks explored from one of its task's seed
//! states that the task does not declare to train without a track (`curriculum.untracked`): 2.0.3.0, the owner, Dec
//! 4: "tracks that are no seed of the task are filtered out". A family's folder also holds other routes' tracks and
//! the retired doors' (Dungeon 9's red-ring stretch), which a training on the folder drew from before.
//!
//! **Two switches, each off unless a task turns it on** (2.0.4.0, T4; docs/decisions.md 2026-12-07 "7x0d's lessons
//! made standing"):
//!
//! - **The stuck rule** (`curriculum.stuck: {episodes, success}`, [`StuckRule`]): a track whose point has not moved
//!   over a block of `episodes` starts of its current stage, won at a share under `success`, is retired as stuck
//!   (`stuck` in its progress): no longer drawn, so its door trains from its seed states alone and its share of the
//!   curriculum's resets goes to the other tracks. 2.0.3.0's lesson: a curriculum stuck on one room holds back the
//!   family's other rooms (7x0d turned right after 1x45's track, at 0.00-0.01 success for 600 iterations, finally
//!   moved).
//! - **Phase starts** (`curriculum.phase_starts: SHARE`): one-point *phase tracks*, a `trajectory.json` with a
//!   `phase` (its kind: `"clear"`, the room's clear, `scripts/phase_starts.py`; `"flush"`, 7x0d's hands; `"dock"`,
//!   Link on a dock warp's water spot at a moment of the Zora's cycle, `scripts/dock_starts.py`), whose
//!   `0000.state` is a moment inside the room. A reset draws one with probability SHARE: a kind alike, then a door
//!   of it alike, then one of that door's tracks; it starts as a track point inside the room
//!   does (the env's `track_point_values`), with its own bag, and is never retired. Loaded only when SHARE is above 0 (else the folder's
//!   phase tracks are left out, as other routes' tracks are), and kept for every seed state of the task, those it
//!   declares `untracked` too (`untracked` names the doors without a backward track). They have no progress.
//!
//! Progress lives in memory, shared by every env of a run through [`SharedCurriculum`], and is rewritten
//! atomically to `state_path` (`<run dir>/curriculum.json`, the Python schema) on every change.

use crate::config::{ConfigError, fnmatch, glob};
use crate::error::EnvError;
use crate::start_states::state_label;
use indexmap::IndexMap;
use parking_lot::Mutex;
use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const TRAJECTORY_FILE: &str = "trajectory.json";

/// `curriculum.stuck` (2.0.4.0, T4): the starts of a track's current stage since its point last moved are judged in
/// blocks of `episodes`; a block won at a share under `success` retires the track, any other block starts the next.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StuckRule {
    pub episodes: u32,
    pub success: f64,
}

impl StuckRule {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.episodes == 0 || !(0.0..=1.0).contains(&self.success) {
            return Err(ConfigError(format!(
                "curriculum stuck: episodes ({}) must be at least 1 and success ({}) in [0, 1]",
                self.episodes, self.success
            )));
        }
        Ok(())
    }
}

/// Curriculum settings.
#[derive(Clone, Debug, PartialEq)]
pub struct CurriculumSpec {
    /// Directory written by the explorer for one specialist.
    pub trajectories: PathBuf,
    /// Progress file (one per training run).
    pub state_path: PathBuf,
    /// Share of resets that start from a trajectory while any is incomplete.
    pub fraction: f64,
    pub stages: usize,
    pub window: u32,
    pub threshold: f64,
    /// The stuck rule (None: off).
    pub stuck: Option<StuckRule>,
    /// Share of resets drawn from the phase tracks (0: off, none loaded).
    pub phase_fraction: f64,
    /// The kinds drawn ([`PHASE_KINDS`]; empty: every kind the folder holds).
    pub phase_kinds: Vec<String>,
}

impl CurriculumSpec {
    pub fn new(trajectories: PathBuf, state_path: PathBuf, fraction: f64, threshold: f64) -> Self {
        CurriculumSpec {
            trajectories,
            state_path,
            fraction,
            stages: 10,
            window: 10,
            threshold,
            stuck: None,
            phase_fraction: 0.0,
            phase_kinds: Vec::new(),
        }
    }

    /// The rule `curriculum` in a specialist yaml follows, for every way a spec is built (CLI overrides too):
    /// `stages` and `window` at least 1, `fraction`, `threshold` and `phase_fraction` in [0, 1] ([`check_shares`]),
    /// the stuck rule's own.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.stages == 0 || self.window == 0 {
            return Err(ConfigError(format!(
                "curriculum stages ({}) and window ({}) must be at least 1",
                self.stages, self.window
            )));
        }
        for (name, value) in [
            ("fraction", self.fraction),
            ("threshold", self.threshold),
            ("phase_starts", self.phase_fraction),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(ConfigError(format!("curriculum {name} {value} is not in [0, 1]")));
            }
        }
        check_shares(self.fraction, self.phase_fraction).map_err(|e| ConfigError(format!("curriculum {e}")))?;
        check_kinds(&self.phase_kinds, self.phase_fraction).map_err(|e| ConfigError(format!("curriculum {e}")))?;
        if let Some(rule) = &self.stuck {
            rule.validate()?;
        }
        Ok(())
    }
}

/// A curriculum's draw of the phase starts and then the backward tracks fits in one reset: their shares sum to 1 at
/// most (above it, the backward tracks would get less than their `fraction`).
pub fn check_shares(fraction: f64, phase_fraction: f64) -> Result<(), String> {
    if phase_fraction + fraction > 1.0 {
        return Err(format!(
            "phase_starts {phase_fraction} and fraction {fraction} pass 1: the backward tracks would get less than \
             their fraction"
        ));
    }
    Ok(())
}

/// The kinds a task names are kinds a phase track may be of, and it draws phase starts.
pub fn check_kinds(kinds: &[String], phase_fraction: f64) -> Result<(), String> {
    if let Some(other) = kinds.iter().find(|kind| !PHASE_KINDS.contains(&kind.as_str())) {
        return Err(format!("phase_kinds {other:?} is no phase kind ({PHASE_KINDS:?})"));
    }
    if !kinds.is_empty() && phase_fraction <= 0.0 {
        return Err("phase_kinds names the phase starts drawn: it needs phase_starts above 0".into());
    }
    Ok(())
}

/// One trajectory's progress (`curriculum.json` value). The stuck rule's fields are written only once they are set
/// (a run without the rule writes the file it always wrote).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Track {
    pub length: usize,
    pub point: usize,
    pub attempts: u32,
    pub successes: u32,
    pub stages_passed: u32,
    /// Starts of the current stage finished since the point last moved, and their successes (counted under the
    /// stuck rule only).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub since_moved: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub since_moved_successes: u32,
    /// Retired by the stuck rule: never drawn again in this run (a resumed run keeps it so).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stuck: bool,
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}

impl Track {
    fn fresh(length: usize, stages: usize) -> Track {
        Track {
            length,
            point: length.saturating_sub(stride_for(length, stages)),
            attempts: 0,
            successes: 0,
            stages_passed: 0,
            since_moved: 0,
            since_moved_successes: 0,
            stuck: false,
        }
    }
}

/// A curriculum start: (track name, index into its states).
pub type CurriculumTag = (String, usize);

/// The curriculum part of a terminal info.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CurriculumInfo {
    pub track: String,
    pub index: usize,
    pub length: usize,
    pub point: usize,
    /// A phase start's kind (its track's `phase`); absent for a backward track's start.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    /// This episode's record retired its track under the stuck rule.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub stuck: bool,
}

/// Track name (its directory: the seed state, or `<state>~s<seed>` for a variant) -> savestate paths along its
/// successful path (index 0 = room entry). Phase tracks are no trajectories and are left out.
pub fn load_trajectories(directory: &Path) -> Result<IndexMap<String, Vec<PathBuf>>, EnvError> {
    Ok(load_tracks(directory)?
        .into_iter()
        .filter(|(_, track)| track.phase.is_none())
        .map(|(name, track)| (name, track.paths))
        .collect())
}

/// A successful track of a folder.
struct Loaded {
    /// Its trajectory.json `start_state`: the seed state the track was explored from.
    start: String,
    paths: Vec<PathBuf>,
    /// Its trajectory.json `phase` (a phase track: a start inside the room, its first point alone is drawn).
    phase: Option<String>,
    /// A phase track's `entry.state` (its path's first point, the room's entry: the entry facts a start inside the
    /// room reads, as a track's first point gives them), when it has one.
    entry: Option<PathBuf>,
}

/// The phase kinds a phase track may name (one stratum of the draw each): `clear`, a room's clear
/// (`scripts/phase_starts.py`); `flush`, Link at a Wallmaster's flush spot in 7x0d (T1); `dock` (2.0.5.1), Link in
/// the water on a dock warp's spot, RECORDER offered, at a moment spread over the Zora's cycle
/// (`scripts/dock_starts.py`); `open-wall`, 8x3e with its N bomb wall open and Link in the N half, from real games
/// (`scripts/open_wall_starts.py`); `wrap`, 0x31's W side on the way to its screen wrap, and `push`, 9x10 after its last
/// kill with the block unpushed (`scripts/taught_ways.py`); `clock`, 7x0d under the clock with Wallmasters left
/// (`scripts/clock_starts.py`). A misspelt kind would take a stratum of its own, so any
/// other is refused.
pub const PHASE_KINDS: [&str; 7] = ["clear", "flush", "dock", "open-wall", "wrap", "push", "clock"];

/// A phase track's file beside its `0000.state`: the room's entry its path started from.
pub const PHASE_ENTRY_FILE: &str = "entry.state";

/// Track name -> its seed state, paths and phase.
fn load_tracks(directory: &Path) -> Result<IndexMap<String, Loaded>, EnvError> {
    let mut tracks = IndexMap::new();
    let mut metas: Vec<PathBuf> = std::fs::read_dir(directory)
        .map(|it| {
            it.filter_map(Result::ok)
                .map(|e| e.path().join(TRAJECTORY_FILE))
                .filter(|p| p.is_file())
                .collect()
        })
        .unwrap_or_default();
    metas.sort();
    for meta_path in metas {
        let text = std::fs::read_to_string(&meta_path)?;
        let meta: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| EnvError::State(format!("{}: {e}", meta_path.display())))?;
        let paths = glob(&meta_path.with_file_name("[0-9]*.state"));
        if meta
            .get("success")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            && !paths.is_empty()
        {
            let Some(start_state) = meta.get("start_state").and_then(|v| v.as_str()) else {
                return Err(EnvError::State(format!("{}: no start_state", meta_path.display())));
            };
            let phase = match meta.get("phase") {
                None | Some(serde_json::Value::Null) => None,
                Some(serde_json::Value::String(kind)) if PHASE_KINDS.contains(&kind.as_str()) => Some(kind.clone()),
                Some(other) => {
                    return Err(EnvError::State(format!(
                        "{}: phase {other} is no phase kind ({PHASE_KINDS:?})",
                        meta_path.display()
                    )));
                }
            };
            let entry = meta_path.with_file_name(PHASE_ENTRY_FILE);
            let entry = (phase.is_some() && entry.is_file()).then_some(entry);
            let name = meta_path
                .parent()
                .and_then(Path::file_name)
                .map(|n| n.to_string_lossy().into_owned())
                .expect("a trajectory file lives in a track directory");
            tracks.insert(
                name,
                Loaded {
                    start: start_state.to_owned(),
                    paths,
                    phase,
                    entry,
                },
            );
        }
    }
    Ok(tracks)
}

/// Steps the start point moves per stage.
pub fn stride_for(length: usize, stages: usize) -> usize {
    length.div_ceil(stages).max(1)
}

/// The shared curriculum of a training run.
#[derive(Debug)]
pub struct Curriculum {
    pub spec: CurriculumSpec,
    pub tracks: IndexMap<String, Vec<PathBuf>>,
    /// Track name -> the seed state it was explored from (its episodes take that state's route step); phase tracks
    /// too.
    starts: IndexMap<String, String>,
    progress: IndexMap<String, Track>,
    /// Phase track name -> (its one start, its kind, its `entry.state` when it has one); empty unless
    /// `spec.phase_fraction` is above 0.
    phases: IndexMap<String, (PathBuf, String, Option<PathBuf>)>,
    /// The phase tracks by kind, then by seed state (indices into `phases`): a draw takes a kind alike, then a door
    /// alike, then one of its tracks, so 300 starts of one kind at a door do not drown 1 of another.
    phase_strata: IndexMap<String, IndexMap<String, Vec<usize>>>,
}

/// Every env of a run holds one of these.
pub type SharedCurriculum = Arc<Mutex<Curriculum>>;

impl Curriculum {
    /// Loads the trajectories and the progress file, merged: a track keeps its saved progress when the file has
    /// it with the same length, any other track (new, or re-explored to another length) starts fresh, and saved
    /// tracks that are gone are dropped.  The merged progress is written back.
    pub fn new(spec: CurriculumSpec) -> Result<Curriculum, EnvError> {
        Self::load(spec, |_, _| true)
    }

    /// [`Self::new`] on the tracks explored from one of `seeds` (the task's seed states, by [`state_label`]) that
    /// `untracked` (the task's `curriculum.untracked` globs) does not declare to train without a track; the folder's
    /// other tracks are left out, an error when none is left (2.0.3.0, the owner, Dec 4: "tracks that are no seed
    /// of the task are filtered out"; goriya's staged-kill track of 7x49 from S, `d3first_7_49s_0~k4`, is a seed's
    /// track the task declares untracked). A phase track of a seed is kept whatever `untracked` says (2.0.4.0:
    /// 7x0d trains without a backward track and from its clear).
    pub fn of_seeds(
        spec: CurriculumSpec,
        seeds: &[String],
        untracked: &[String],
    ) -> Result<Curriculum, EnvError> {
        Self::load(spec, |start, phase| {
            let label = state_label(start);
            seeds.iter().any(|seed| seed == label)
                && (phase
                    || !untracked
                        .iter()
                        .any(|pattern| fnmatch(pattern.as_bytes(), label.as_bytes())))
        })
    }

    /// The tracks whose seed state (trajectory.json `start_state`) `keep` accepts (with whether the track is a
    /// phase track), merged with the progress file; the phase tracks only when the spec draws them, and then those of
    /// its kinds.
    fn load(spec: CurriculumSpec, keep: impl Fn(&str, bool) -> bool) -> Result<Curriculum, EnvError> {
        spec.validate()?;
        let draws_phases = spec.phase_fraction > 0.0;
        let drawn = |kind: &String| draws_phases && (spec.phase_kinds.is_empty() || spec.phase_kinds.contains(kind));
        let loaded: IndexMap<String, Loaded> = load_tracks(&spec.trajectories)?
            .into_iter()
            .filter(|(_, t)| t.phase.as_ref().is_none_or(drawn) && keep(&t.start, t.phase.is_some()))
            .collect();
        let starts = loaded.iter().map(|(name, t)| (name.clone(), t.start.clone())).collect();
        let mut tracks: IndexMap<String, Vec<PathBuf>> = IndexMap::new();
        let mut phases = IndexMap::new();
        let mut phase_strata: IndexMap<String, IndexMap<String, Vec<usize>>> = IndexMap::new();
        for (name, t) in loaded {
            match t.phase {
                Some(kind) => {
                    let first = t.paths.into_iter().next().expect("a loaded track has a point");
                    phase_strata
                        .entry(kind.clone())
                        .or_default()
                        .entry(state_label(&t.start).to_owned())
                        .or_default()
                        .push(phases.len());
                    phases.insert(name, (first, kind, t.entry));
                }
                None => {
                    tracks.insert(name, t.paths);
                }
            }
        }
        if tracks.is_empty() && phases.is_empty() {
            return Err(EnvError::State(format!(
                "No successful trajectories under {} (of the task's seed states, for a training)",
                spec.trajectories.display()
            )));
        }
        // Missing is never none (round 40): a share of phase starts with no phase track to draw is an error.
        if draws_phases && phases.is_empty() {
            return Err(EnvError::State(format!(
                "curriculum phase_starts {} and no phase track under {} (of the task's seed states and phase_kinds)",
                spec.phase_fraction,
                spec.trajectories.display()
            )));
        }
        let saved: IndexMap<String, Track> = if spec.state_path.exists() {
            let text = std::fs::read_to_string(&spec.state_path)?;
            serde_json::from_str(&text)
                .map_err(|e| EnvError::State(format!("{}: {e}", spec.state_path.display())))?
        } else {
            IndexMap::new()
        };
        let progress = tracks
            .iter()
            .map(|(name, paths)| {
                let length = paths.len();
                let mut track = match saved.get(name) {
                    Some(track) if track.length == length && track.point < length => track.clone(),
                    _ => Track::fresh(length, spec.stages),
                };
                // A run without the stuck rule (a continuation that turned it off) draws every track as before it.
                if spec.stuck.is_none() {
                    (track.since_moved, track.since_moved_successes, track.stuck) = (0, 0, false);
                }
                (name.clone(), track)
            })
            .collect();
        let curriculum = Curriculum {
            spec,
            tracks,
            starts,
            progress,
            phases,
            phase_strata,
        };
        curriculum.write()?;
        Ok(curriculum)
    }

    pub fn shared(self) -> SharedCurriculum {
        Arc::new(Mutex::new(self))
    }

    /// Name -> progress.
    pub fn progress(&self) -> &IndexMap<String, Track> {
        &self.progress
    }

    /// The seed state `track` was explored from (trajectory.json `start_state`).
    pub fn start_state(&self, track: &str) -> Option<&str> {
        self.starts.get(track).map(String::as_str)
    }

    /// The savestate of `track`'s first point (the room's entry); a phase track's `entry.state` when it has one.
    pub fn first_point(&self, track: &str) -> Option<&Path> {
        match self.tracks.get(track) {
            Some(paths) => paths.first().map(PathBuf::as_path),
            None => self.phases.get(track)?.2.as_deref(),
        }
    }

    /// `track` is a phase track this curriculum draws (its start is a moment inside the room).
    pub fn is_phase(&self, track: &str) -> bool {
        self.phases.contains_key(track)
    }

    /// The phase tracks this curriculum draws, by name.
    pub fn phases(&self) -> impl Iterator<Item = &str> {
        self.phases.keys().map(String::as_str)
    }

    fn write(&self) -> Result<(), EnvError> {
        let path = &self.spec.state_path;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut out = Vec::new();
        let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
        let mut ser = serde_json::Serializer::with_formatter(&mut out, formatter);
        self.progress
            .serialize(&mut ser)
            .map_err(|e| EnvError::State(e.to_string()))?;
        let tmp = PathBuf::from(format!("{}.{}.tmp", path.display(), std::process::id()));
        std::fs::write(&tmp, out)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// (savestate path, tag) for a curriculum start, or None (not this reset, or every track complete or stuck).
    /// One draw decides: below the phase share (0 without phase tracks) a phase track's start (a kind alike, then a
    /// door of it alike, then one of its tracks: `phase_strata`); then the next `fraction` of the draw a backward
    /// track's (what is left of it when the two pass 1). Without phase tracks the draws are the ones this made before
    /// them.
    pub fn next<R: Rng + ?Sized>(&self, rng: &mut R) -> Option<(PathBuf, CurriculumTag)> {
        let phase_share = if self.phases.is_empty() { 0.0 } else { self.spec.phase_fraction };
        let draw = rng.random::<f64>();
        if draw < phase_share {
            let doors = &self.phase_strata[rng.random_range(0..self.phase_strata.len())];
            let starts = &doors[rng.random_range(0..doors.len())];
            let (name, (path, _, _)) = self
                .phases
                .get_index(starts[rng.random_range(0..starts.len())])
                .expect("a stratum holds indices of phase tracks");
            return Some((path.clone(), (name.clone(), 0)));
        }
        if draw >= phase_share + self.spec.fraction {
            return None;
        }
        let active: Vec<&String> = self
            .progress
            .iter()
            .filter(|(name, t)| t.point > 0 && !t.stuck && self.tracks.contains_key(*name))
            .map(|(name, _)| name)
            .collect();
        if active.is_empty() {
            return None;
        }
        let name = active[rng.random_range(0..active.len())];
        let track = &self.progress[name];
        let stride = stride_for(track.length, self.spec.stages);
        let index = rng.random_range(track.point..track.length.min(track.point + stride));
        Some((self.tracks[name][index].clone(), (name.clone(), index)))
    }

    /// Counts an episode started from `tag`; advances the stage when the window is full, and under the stuck rule
    /// judges the current stage by blocks of the rule's `episodes` starts since its point last moved: a block won
    /// under the rule's share retires the track, any other block starts the next one. A retired track counts nothing
    /// more (an episode still in flight when it retired moves no point). A phase start counts nothing (its info says
    /// its kind).
    pub fn record(
        &mut self,
        tag: &CurriculumTag,
        success: bool,
    ) -> Result<CurriculumInfo, EnvError> {
        let (name, index) = (&tag.0, tag.1);
        if let Some((_, kind, _)) = self.phases.get(name) {
            return Ok(CurriculumInfo {
                track: name.clone(),
                index,
                length: 1,
                point: 0,
                phase: Some(kind.clone()),
                stuck: false,
            });
        }
        let (window, threshold, stages, rule) =
            (self.spec.window, self.spec.threshold, self.spec.stages, self.spec.stuck);
        let track = self
            .progress
            .get_mut(name)
            .ok_or_else(|| EnvError::State(format!("unknown curriculum track {name:?}")))?;
        let stride = stride_for(track.length, stages);
        let mut changed = false;
        let mut retired = false;
        if !track.stuck && track.point <= index && index < track.point + stride {
            track.attempts += 1;
            track.successes += success as u32;
            if rule.is_some() {
                track.since_moved += 1;
                track.since_moved_successes += success as u32;
            }
            if track.attempts >= window {
                if track.successes as f64 >= threshold * track.attempts as f64 {
                    track.point = track.point.saturating_sub(stride);
                    track.stages_passed += 1;
                    track.since_moved = 0;
                    track.since_moved_successes = 0;
                }
                track.attempts = 0;
                track.successes = 0;
            }
            if let Some(rule) = rule
                && track.since_moved >= rule.episodes
            {
                if track.point > 0
                    && (track.since_moved_successes as f64) < rule.success * track.since_moved as f64
                {
                    track.stuck = true;
                    retired = true;
                }
                track.since_moved = 0;
                track.since_moved_successes = 0;
            }
            changed = true;
        }
        let info = CurriculumInfo {
            track: name.clone(),
            index,
            length: track.length,
            point: track.point,
            phase: None,
            stuck: retired,
        };
        if changed {
            self.write()?;
        }
        Ok(info)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn make_track(root: &Path, name: &str, length: usize, success: bool) {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..length {
            std::fs::write(dir.join(format!("{i:04}.state")), b"x").unwrap();
        }
        let meta = serde_json::json!({"start_state": name, "success": success});
        std::fs::write(dir.join(TRAJECTORY_FILE), meta.to_string()).unwrap();
    }

    fn spec(root: &Path, run: &Path) -> CurriculumSpec {
        let mut s = CurriculumSpec::new(root.to_path_buf(), run.join("curriculum.json"), 1.0, 0.6);
        s.stages = 4;
        s.window = 2;
        s
    }

    #[test]
    fn out_of_range_settings_are_config_errors_not_panics() {
        let tmp = tempfile::tempdir().unwrap();
        make_track(tmp.path(), "1_44w_0", 7, true);
        let edits: [fn(&mut CurriculumSpec); 9] = [
            |s| s.stages = 0,
            |s| s.window = 0,
            |s| s.fraction = 2.0,
            |s| s.fraction = f64::NAN,
            |s| s.threshold = -0.1,
            |s| s.threshold = 5.0,
            |s| s.phase_fraction = 0.5, // with fraction 1.0: past 1 (a CLI --curriculum-fraction too)
            |s| s.phase_fraction = -0.5,
            |s| {
                s.stuck = Some(StuckRule {
                    episodes: 10,
                    success: 2.0,
                })
            },
        ];
        for edit in edits {
            let mut s = spec(tmp.path(), tmp.path());
            edit(&mut s);
            assert!(matches!(Curriculum::new(s), Err(EnvError::Config(_))));
        }
        assert!(Curriculum::new(spec(tmp.path(), tmp.path())).is_ok());
    }

    #[test]
    fn loads_only_successful_tracks() {
        let tmp = tempfile::tempdir().unwrap();
        make_track(tmp.path(), "1_44w_0", 7, true);
        make_track(tmp.path(), "bad", 5, false);
        let tracks = load_trajectories(tmp.path()).unwrap();
        assert_eq!(tracks.keys().collect::<Vec<_>>(), ["1_44w_0"]);
        assert_eq!(tracks["1_44w_0"].len(), 7);
        assert!(tracks["1_44w_0"][0].ends_with("0000.state"));
    }

    #[test]
    fn variant_tracks_of_one_state_are_separate() {
        let tmp = tempfile::tempdir().unwrap();
        make_track(tmp.path(), "2_0es_0", 4, true);
        let variant = tmp.path().join("2_0es_0~s3");
        std::fs::create_dir_all(&variant).unwrap();
        for i in 0..6 {
            std::fs::write(variant.join(format!("{i:04}.state")), b"x").unwrap();
        }
        let meta = serde_json::json!({"start_state": "2_0es_0", "success": true});
        std::fs::write(variant.join(TRAJECTORY_FILE), meta.to_string()).unwrap();
        let tracks = load_trajectories(tmp.path()).unwrap();
        assert_eq!(tracks.keys().collect::<Vec<_>>(), ["2_0es_0", "2_0es_0~s3"]);
        assert_eq!((tracks["2_0es_0"].len(), tracks["2_0es_0~s3"].len()), (4, 6));
    }

    #[test]
    fn stage_advances_backward_and_completes() {
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        make_track(&trajectories, "s", 8, true);
        let mut c = Curriculum::new(spec(&trajectories, &tmp.path().join("run"))).unwrap();
        assert_eq!(stride_for(8, 4), 2);
        assert_eq!(c.progress()["s"].point, 6);
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        for expected in [4, 2, 0] {
            let (path, tag) = c.next(&mut rng).unwrap();
            assert!(tag.1 >= c.progress()["s"].point && tag.1 < c.progress()["s"].point + 2);
            assert!(path.ends_with(format!("{:04}.state", tag.1)));
            c.record(&tag, true).unwrap();
            let info = c.record(&tag, true).unwrap();
            assert_eq!(info.point, expected);
        }
        assert!(c.next(&mut rng).is_none());
        let saved: IndexMap<String, Track> =
            serde_json::from_str(&std::fs::read_to_string(&c.spec.state_path).unwrap()).unwrap();
        assert_eq!(saved["s"].stages_passed, 3);
        // A run that resumes reads the progress file.
        let again = Curriculum::new(c.spec.clone()).unwrap();
        assert_eq!(again.progress()["s"].point, 0);
    }

    #[test]
    fn a_resumed_progress_file_is_merged_with_the_tracks() {
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        for name in ["kept", "changed", "gone"] {
            make_track(&trajectories, name, 8, true);
        }
        let run = tmp.path().join("run");
        let spec = spec(&trajectories, &run);
        let done = Track {
            length: 8,
            point: 0,
            attempts: 0,
            successes: 0,
            stages_passed: 3,
            ..Default::default()
        };
        let saved: IndexMap<String, Track> = ["kept", "changed", "gone"]
            .into_iter()
            .map(|name| (name.to_owned(), done.clone()))
            .collect();
        std::fs::create_dir_all(&run).unwrap();
        std::fs::write(&spec.state_path, serde_json::to_string(&saved).unwrap()).unwrap();
        // A re-explore: "changed" is now 6 states long, "gone" was dropped, "new" appeared.
        std::fs::remove_dir_all(trajectories.join("changed")).unwrap();
        std::fs::remove_dir_all(trajectories.join("gone")).unwrap();
        make_track(&trajectories, "changed", 6, true);
        make_track(&trajectories, "new", 4, true);
        let c = Curriculum::new(spec).unwrap();
        let points: Vec<(&str, usize)> = c
            .progress()
            .iter()
            .map(|(name, t)| (name.as_str(), t.point))
            .collect();
        assert_eq!(points, [("changed", 4), ("kept", 0), ("new", 3)]);
        assert_eq!(c.progress()["kept"], done);
        assert!(c.next(&mut ChaCha8Rng::seed_from_u64(0)).is_some());
    }

    #[test]
    fn a_saved_point_past_the_track_end_starts_fresh() {
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        make_track(&trajectories, "s", 8, true);
        let spec = spec(&trajectories, &tmp.path().join("run"));
        let broken = Track {
            length: 8,
            point: 8,
            attempts: 1,
            successes: 1,
            stages_passed: 0,
            ..Default::default()
        };
        std::fs::create_dir_all(spec.state_path.parent().unwrap()).unwrap();
        let saved: IndexMap<String, Track> = [("s".to_owned(), broken)].into_iter().collect();
        std::fs::write(&spec.state_path, serde_json::to_string(&saved).unwrap()).unwrap();
        let c = Curriculum::new(spec).unwrap();
        assert_eq!((c.progress()["s"].point, c.progress()["s"].attempts), (6, 0));
        assert!(c.next(&mut ChaCha8Rng::seed_from_u64(0)).is_some());
    }

    #[test]
    fn failures_restart_the_stage_and_old_stages_dont_count() {
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        make_track(&trajectories, "s", 8, true);
        let mut c = Curriculum::new(spec(&trajectories, &tmp.path().join("run"))).unwrap();
        let tag = ("s".to_owned(), 6);
        c.record(&tag, false).unwrap();
        let info = c.record(&tag, false).unwrap();
        assert_eq!(info.point, 6);
        assert_eq!(c.progress()["s"].attempts, 0);
        c.record(&("s".to_owned(), 2), true).unwrap();
        assert_eq!(c.progress()["s"].attempts, 0);
        assert!(c.next(&mut ChaCha8Rng::seed_from_u64(1)).is_some());
        let mut none = spec(&trajectories, &tmp.path().join("run2"));
        none.fraction = 0.0;
        let c = Curriculum::new(none).unwrap();
        assert!(c.next(&mut ChaCha8Rng::seed_from_u64(1)).is_none());
    }

    #[test]
    fn a_training_keeps_only_its_seeds_tracks_and_not_the_untracked_ones() {
        // 2.0.3.0 (the owner, Dec 4): "tracks that are no seed of the task are filtered out". The folder holds a
        // seed's track and its variant, another route's track of the same door, a retired door's track and the
        // staged-kill track of a seed the task declares untracked (goriya's 7x49 from S).
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        for (track, start) in [
            ("d3first_7_79s_0", "d3first_7_79s_0.state"),
            ("d3first_7_79s_0~s3", "d3first_7_79s_0.state"),
            ("7_79s_0", "7_79s_0.state"),
            ("d3first_9_27w_0", "d3first_9_27w_0.state"),
            ("d3first_7_49s_0~k4", "d3first_7_49s_0.state"),
        ] {
            let dir = trajectories.join(track);
            std::fs::create_dir_all(&dir).unwrap();
            for i in 0..4 {
                std::fs::write(dir.join(format!("{i:04}.state")), b"x").unwrap();
            }
            let meta = serde_json::json!({"start_state": start, "success": true});
            std::fs::write(dir.join(TRAJECTORY_FILE), meta.to_string()).unwrap();
        }
        let seeds = ["d3first_7_79s_0", "d3first_7_49s_0", "d3first_7_69s_0"].map(str::to_owned);
        let untracked = ["d3first_7_49s_[0-9]".to_owned()];
        let run = tmp.path().join("run");
        let c = Curriculum::of_seeds(spec(&trajectories, &run), &seeds, &untracked).unwrap();
        assert_eq!(c.tracks.keys().collect::<Vec<_>>(), ["d3first_7_79s_0", "d3first_7_79s_0~s3"]);
        assert_eq!(c.start_state("d3first_7_79s_0~s3"), Some("d3first_7_79s_0.state"));
        assert_eq!(c.start_state("7_79s_0"), None);
        let saved: IndexMap<String, Track> =
            serde_json::from_str(&std::fs::read_to_string(&c.spec.state_path).unwrap()).unwrap();
        assert_eq!(saved.keys().collect::<Vec<_>>(), ["d3first_7_79s_0", "d3first_7_79s_0~s3"]);
        // Every track of the folder without the filter; none of the seeds' tracks: an error.
        assert_eq!(Curriculum::new(spec(&trajectories, &run)).unwrap().tracks.len(), 5);
        let other = ["d3first_7_69s_0".to_owned()];
        assert!(matches!(
            Curriculum::of_seeds(spec(&trajectories, &run), &other, &[]),
            Err(EnvError::State(_))
        ));
    }

    fn make_phase(root: &Path, name: &str, start: &str, phase: serde_json::Value) {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("0000.state"), b"x").unwrap();
        let meta = serde_json::json!({"start_state": start, "success": true, "phase": phase, "steps": 1});
        std::fs::write(dir.join(TRAJECTORY_FILE), meta.to_string()).unwrap();
    }

    fn stuck_spec(root: &Path, run: &Path) -> CurriculumSpec {
        let mut s = spec(root, run);
        s.stuck = Some(StuckRule {
            episodes: 4,
            success: 0.3,
        });
        s
    }

    #[test]
    fn the_stuck_rule_retires_a_track_whose_point_does_not_move() {
        // 2.0.4.0 (T4): stages of 2 (length 8, 4 stages), windows of 2, threshold 0.6; stuck after 4 starts of the
        // stage since the point last moved at a success share under 0.3.
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        make_track(&trajectories, "a", 8, true);
        make_track(&trajectories, "b", 8, true);
        let mut c = Curriculum::new(stuck_spec(&trajectories, &tmp.path().join("run"))).unwrap();
        let a = ("a".to_owned(), 6);
        for _ in 0..3 {
            assert!(!c.record(&a, false).unwrap().stuck);
        }
        assert_eq!((c.progress()["a"].since_moved, c.progress()["a"].stuck), (3, false));
        // A start of another stage counts nothing.
        assert!(!c.record(&("a".to_owned(), 2), false).unwrap().stuck);
        let info = c.record(&a, false).unwrap();
        assert!(info.stuck && c.progress()["a"].stuck && info.point == 6);
        // Retired once: the next record says nothing more, an episode in flight moves no point (a full window of
        // wins), and the track is never drawn again.
        assert!(!c.record(&a, false).unwrap().stuck);
        c.record(&a, true).unwrap();
        c.record(&a, true).unwrap();
        assert_eq!((c.progress()["a"].point, c.progress()["a"].attempts), (6, 0));
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        for _ in 0..200 {
            let (_, tag) = c.next(&mut rng).unwrap();
            assert_eq!(tag.0, "b");
        }
        // One success in four (0.25) under 0.3 is stuck; 2 of 4 is not: that block is over and the next begins, and a
        // moved point starts the count again.
        let b = ("b".to_owned(), 6);
        for success in [true, false, true, false] {
            c.record(&b, success).unwrap();
        }
        assert!(!c.progress()["b"].stuck && c.progress()["b"].since_moved == 0);
        c.record(&b, false).unwrap();
        assert_eq!(c.progress()["b"].since_moved, 1);
        c.record(&b, true).unwrap();
        c.record(&b, true).unwrap();
        c.record(&b, true).unwrap(); // the window F, T fails; T, T passes
        assert_eq!((c.progress()["b"].point, c.progress()["b"].since_moved), (4, 0));
        // The progress file keeps the retirement: a resumed run draws "b" alone too.
        let text = std::fs::read_to_string(&c.spec.state_path).unwrap();
        let saved: IndexMap<String, serde_json::Value> = serde_json::from_str(&text).unwrap();
        assert_eq!(saved["a"]["stuck"], true);
        assert!(saved["b"].get("stuck").is_none() && saved["b"].get("since_moved").is_none());
        let again = Curriculum::new(c.spec.clone()).unwrap();
        assert!(again.progress()["a"].stuck);
        // A continuation without the rule draws it again (and writes the file without the rule's fields).
        let mut off = c.spec.clone();
        off.stuck = None;
        assert!(!Curriculum::new(off).unwrap().progress()["a"].stuck);
        assert!(!std::fs::read_to_string(&c.spec.state_path).unwrap().contains("stuck"));
        // Every track stuck or complete: no curriculum start.
        let mut all = Curriculum::new(stuck_spec(&trajectories, &tmp.path().join("run2"))).unwrap();
        for name in ["a", "b"] {
            for _ in 0..4 {
                all.record(&(name.to_owned(), 6), false).unwrap();
            }
        }
        assert!(all.next(&mut rng).is_none());
    }

    #[test]
    fn without_the_stuck_rule_nothing_retires_and_the_file_is_as_before() {
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        make_track(&trajectories, "a", 8, true);
        let mut c = Curriculum::new(spec(&trajectories, &tmp.path().join("run"))).unwrap();
        for _ in 0..50 {
            assert!(!c.record(&("a".to_owned(), 6), false).unwrap().stuck);
        }
        assert!(!c.progress()["a"].stuck && c.progress()["a"].since_moved == 0);
        let text = std::fs::read_to_string(&c.spec.state_path).unwrap();
        let saved: IndexMap<String, serde_json::Value> = serde_json::from_str(&text).unwrap();
        let keys: Vec<&String> = saved["a"].as_object().unwrap().keys().collect();
        assert_eq!(keys, ["length", "point", "attempts", "successes", "stages_passed"]);
        let mut bad = stuck_spec(&trajectories, &tmp.path().join("run"));
        bad.stuck = Some(StuckRule {
            episodes: 0,
            success: 0.1,
        });
        assert!(matches!(Curriculum::new(bad), Err(EnvError::Config(_))));
    }

    #[test]
    fn phase_tracks_are_drawn_at_their_share_only_when_on_and_whatever_untracked_says() {
        // 2.0.4.0 (T4): 7x0d trains without a backward track (untracked) and from its clear.
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        make_track(&trajectories, "d3first_7_0dw_0", 8, true);
        make_track(&trajectories, "d3first_1_45w_0", 8, true);
        let clear = "d3first_7_0dw_0~phase-clear0";
        make_phase(&trajectories, clear, "d3first_7_0dw_0", "clear".into());
        make_phase(&trajectories, "d3first_9_27w_0~phase-clear0", "d3first_9_27w_0", "clear".into());
        let seeds = ["d3first_7_0dw_0", "d3first_1_45w_0"].map(str::to_owned);
        let untracked = ["d3first_7_0dw_[0-9]".to_owned()];
        let run = tmp.path().join("run");
        // Off (the default): no phase track, and the folder reads as it did.
        let off = Curriculum::of_seeds(spec(&trajectories, &run), &seeds, &untracked).unwrap();
        assert_eq!(off.tracks.keys().collect::<Vec<_>>(), ["d3first_1_45w_0"]);
        assert_eq!(off.phases().count(), 0);
        assert!(!off.is_phase(clear));
        assert_eq!(load_trajectories(&trajectories).unwrap().len(), 2);
        assert_eq!(Curriculum::new(spec(&trajectories, &run)).unwrap().tracks.len(), 2);
        // On: the untracked door's phase track is kept, the phase track of no seed is not.
        let mut on_spec = spec(&trajectories, &run);
        on_spec.phase_fraction = 0.25;
        on_spec.fraction = 0.5;
        let mut on = Curriculum::of_seeds(on_spec, &seeds, &untracked).unwrap();
        assert_eq!(on.phases().collect::<Vec<_>>(), [clear]);
        assert!(on.is_phase(clear) && on.start_state(clear) == Some("d3first_7_0dw_0"));
        assert_eq!(on.tracks.keys().collect::<Vec<_>>(), ["d3first_1_45w_0"]);
        assert!(on.first_point(clear).is_none());
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let (mut phases, mut backward, mut none) = (0, 0, 0);
        for _ in 0..4000 {
            match on.next(&mut rng) {
                Some((path, (name, index))) if name == clear => {
                    assert!(index == 0 && path.ends_with(format!("{clear}/0000.state")));
                    phases += 1;
                }
                Some(_) => backward += 1,
                None => none += 1,
            }
        }
        assert!((900..1100).contains(&phases), "{phases}");
        assert!((1900..2100).contains(&backward), "{backward}");
        assert!((900..1100).contains(&none), "{none}");
        // A phase start counts nothing and is never retired; its info says its kind.
        let info = on.record(&(clear.to_owned(), 0), false).unwrap();
        assert_eq!((info.phase.as_deref(), info.length, info.point, info.stuck), (Some("clear"), 1, 0, false));
        let saved: IndexMap<String, Track> =
            serde_json::from_str(&std::fs::read_to_string(&on.spec.state_path).unwrap()).unwrap();
        assert_eq!(saved.keys().collect::<Vec<_>>(), ["d3first_1_45w_0"]);
        // A task whose only door is untracked trains from its phase starts alone; with them off it has no curriculum.
        let only = ["d3first_7_0dw_0".to_owned()];
        let mut alone = spec(&trajectories, &run);
        (alone.fraction, alone.phase_fraction) = (0.5, 0.5);
        let alone = Curriculum::of_seeds(alone, &only, &untracked).unwrap();
        assert!(alone.tracks.is_empty() && alone.phases().count() == 1);
        assert!(matches!(
            Curriculum::of_seeds(spec(&trajectories, &run), &only, &untracked),
            Err(EnvError::State(_))
        ));
    }

    #[test]
    fn without_phase_tracks_the_draws_are_the_ones_before_them() {
        // Phase tracks in the folder and the share 0: the draws of a folder without them. A share with none: an error.
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        let bare = tmp.path().join("bare");
        make_track(&trajectories, "a", 8, true);
        make_track(&bare, "a", 8, true);
        make_phase(&trajectories, "a~phase-clear0", "a", "clear".into());
        let mut plain = spec(&bare, &tmp.path().join("run"));
        plain.fraction = 0.5;
        let mut off = spec(&trajectories, &tmp.path().join("run2"));
        off.fraction = 0.5;
        let (plain, off) = (Curriculum::new(plain).unwrap(), Curriculum::new(off).unwrap());
        let (mut r1, mut r2) = (ChaCha8Rng::seed_from_u64(11), ChaCha8Rng::seed_from_u64(11));
        for _ in 0..500 {
            let (x, y) = (plain.next(&mut r1), off.next(&mut r2));
            assert_eq!(x.map(|(_, tag)| tag), y.map(|(_, tag)| tag));
        }
        let mut asked = spec(&bare, &tmp.path().join("run3"));
        (asked.fraction, asked.phase_fraction) = (0.5, 0.3);
        assert!(matches!(Curriculum::new(asked), Err(EnvError::State(_))));
        for kind in [serde_json::Value::from(3), "Clear".into(), "".into()] {
            make_phase(&bare, "bad", "a", kind);
            assert!(matches!(Curriculum::new(spec(&bare, &tmp.path().join("run4"))), Err(EnvError::State(_))));
            std::fs::remove_dir_all(bare.join("bad")).unwrap();
        }
    }

    #[test]
    fn a_phase_draw_takes_a_kind_then_a_door_then_a_track() {
        // Wall7x0d's 7x0d flush starts (many) beside one clear start, and a second door's clear: each kind half the
        // phase draws, the clear kind's two doors a quarter each.
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        for k in 0..30 {
            make_phase(&trajectories, &format!("d3first_7_0dw_0~phase-flush{k:03}"), "d3first_7_0dw_0", "flush".into());
        }
        make_phase(&trajectories, "d3first_7_0dw_0~phase-clear0", "d3first_7_0dw_0", "clear".into());
        make_phase(&trajectories, "d3first_1_45w_0~phase-clear0", "d3first_1_45w_0.state", "clear".into());
        let mut s = spec(&trajectories, &tmp.path().join("run"));
        (s.fraction, s.phase_fraction) = (0.0, 1.0);
        let c = Curriculum::new(s).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let mut by: IndexMap<String, u32> = IndexMap::new();
        for _ in 0..4000 {
            let (_, (name, index)) = c.next(&mut rng).unwrap();
            assert_eq!(index, 0);
            let key = if name.contains("flush") { "flush".to_owned() } else { name };
            *by.entry(key).or_default() += 1;
        }
        assert!((1900..2100).contains(&by["flush"]), "{by:?}");
        assert!((900..1100).contains(&by["d3first_7_0dw_0~phase-clear0"]), "{by:?}");
        assert!((900..1100).contains(&by["d3first_1_45w_0~phase-clear0"]), "{by:?}");
    }

    #[test]
    fn a_task_that_names_its_phase_kinds_draws_no_other() {
        // darknut's folder holds the walk's `clear` starts beside 8x3e's `open-wall` ones: unnamed, each kind would take
        // half the share.
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        let wall = "d3first_8_3es_0~phase-wall0007v221";
        make_phase(&trajectories, "d3first_8_3es_0~phase-clear0", "d3first_8_3es_0", "clear".into());
        make_phase(&trajectories, wall, "d3first_8_3es_0", "open-wall".into());
        let mut s = spec(&trajectories, &tmp.path().join("run"));
        (s.fraction, s.phase_fraction) = (0.0, 1.0);
        assert_eq!(Curriculum::new(s.clone()).unwrap().phases().count(), 2);
        s.phase_kinds = vec!["open-wall".into()];
        assert_eq!(Curriculum::new(s.clone()).unwrap().phases().collect::<Vec<_>>(), [wall]);
        s.phase_kinds = vec!["flush".into()];
        assert!(matches!(Curriculum::new(s.clone()), Err(EnvError::State(_))), "no track of the kind named");
        s.phase_kinds = vec!["open-door".into()];
        assert!(s.validate().is_err());
    }

    #[test]
    fn a_phase_tracks_entry_file_is_its_first_point() {
        // The room's entry facts of a start inside the room come from its path's first point (`entry.state`, which
        // the `[0-9]*.state` glob leaves out); without the file the start's own.
        let tmp = tempfile::tempdir().unwrap();
        let trajectories = tmp.path().join("t");
        make_phase(&trajectories, "a~phase-clear0", "a", "clear".into());
        make_phase(&trajectories, "a~phase-flush000", "a", "flush".into());
        std::fs::write(trajectories.join("a~phase-clear0").join(PHASE_ENTRY_FILE), b"x").unwrap();
        let mut s = spec(&trajectories, &tmp.path().join("run"));
        (s.fraction, s.phase_fraction) = (0.0, 1.0);
        let c = Curriculum::new(s).unwrap();
        assert!(c.first_point("a~phase-clear0").unwrap().ends_with(format!("a~phase-clear0/{PHASE_ENTRY_FILE}")));
        assert!(c.first_point("a~phase-flush000").is_none());
        assert_eq!(load_trajectories(&trajectories).unwrap().len(), 0);
    }
}
